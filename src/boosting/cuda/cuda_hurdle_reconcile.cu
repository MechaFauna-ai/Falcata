/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_utils.hu>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

#include <Falcata/cuda/cuda_driver_shim.hpp>

#include "../hurdle_reconcile.hpp"

namespace Falcata {
void CheckCUDADeviceSupportsThisBuild(int device_id);
namespace {

constexpr int kBlockThreads = 256;
constexpr int64_t kMaxBlocks = 4096;

using ull = unsigned long long;  // NOLINT(runtime/int): the type of CUDA's 64-bit atomics

/*! \brief Device-side accumulators; the excess maximum is kept as the bits of a non-negative double. */
struct DeviceStats {
  ull invalid[4];
  ull first_row;
  ull excess_count;
  ull excess_max_bits;
};

struct ScopedDevice {
  int previous = -1;
  explicit ScopedDevice(int target) {
    CUDASUCCESS_OR_FATAL(cudaGetDevice(&previous));
    CUDASUCCESS_OR_FATAL(cudaSetDevice(target));
  }
  ~ScopedDevice() { (void)cudaSetDevice(previous); }
  ScopedDevice(const ScopedDevice&) = delete;
  ScopedDevice& operator=(const ScopedDevice&) = delete;
};

struct ScopedStats {
  DeviceStats* ptr = nullptr;
  ScopedStats() { CUDASUCCESS_OR_FATAL(cudaMalloc(&ptr, sizeof(DeviceStats))); }
  ~ScopedStats() { (void)cudaFree(ptr); }
  ScopedStats(const ScopedStats&) = delete;
  ScopedStats& operator=(const ScopedStats&) = delete;
};

template <typename T>
__global__ void ValidateKernel(HurdleInputs in, DeviceStats* stats) {
  const T* const probs[2] = {static_cast<const T*>(in.p_pos), static_cast<const T*>(in.p_neg)};
  const T* const mags[2] = {static_cast<const T*>(in.mag_pos), static_cast<const T*>(in.mag_neg)};
  const double max_magnitude = HurdleMaxMagnitude(in.num_seeds);
  ull invalid[4] = {0, 0, 0, 0};
  int64_t first_row = INT64_MAX;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < in.nrow; i += step) {
    for (int32_t s = 0; s < in.num_seeds; ++s) {
      const int64_t at = i * in.row_stride + static_cast<int64_t>(s) * in.seed_stride;
      for (int side = 0; side < 2; ++side) {
        const int p = HurdleClassifyProb(static_cast<double>(probs[side][at]));
        const int m = HurdleClassifyMagnitude(static_cast<double>(mags[side][at]), max_magnitude);
        if (p != 0) {
          ++invalid[p - 1];
        }
        if (m != 0) {
          ++invalid[1 + m];
        }
        if ((p != 0 || m != 0) && i < first_row) {
          first_row = i;
        }
      }
    }
  }
  if (first_row != INT64_MAX) {
    for (int k = 0; k < 4; ++k) {
      if (invalid[k] != 0) {
        atomicAdd(&stats->invalid[k], invalid[k]);
      }
    }
    atomicMin(&stats->first_row, static_cast<ull>(first_row));
  }
}

template <typename T>
__global__ void ReconcileKernel(HurdleInputs in, int policy, HurdleOutputs out, DeviceStats* stats) {
  const T* p_pos = static_cast<const T*>(in.p_pos);
  const T* p_neg = static_cast<const T*>(in.p_neg);
  const T* mag_pos = static_cast<const T*>(in.mag_pos);
  const T* mag_neg = static_cast<const T*>(in.mag_neg);
  ull count = 0;
  double max_excess = 0.0;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < in.nrow; i += step) {
    const HurdleRow r = HurdleReconcileRow(p_pos, p_neg, mag_pos, mag_neg, i * in.row_stride, in.num_seeds,
                                           in.seed_stride, policy);
    HurdleStoreRow(r, i, out);
    count += (r.excess > 0.0);
    max_excess = HurdleMax(max_excess, r.excess);
  }
  if (count != 0) {
    atomicAdd(&stats->excess_count, count);
    atomicMax(&stats->excess_max_bits, static_cast<ull>(__double_as_longlong(max_excess)));
  }
}

int ResolveDevice(const HurdleInputs& in, const HurdleOutputs& out, int requested) {
  int device = requested;
  auto check = [&](const void* p, const char* name) {
    cudaPointerAttributes attr;
    const cudaError_t err = cudaPointerGetAttributes(&attr, p);
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      Log::Fatal("FLC_HurdleReconcile: %s is not a valid CUDA pointer (%s)", name, cudaGetErrorString(err));
    }
    if (attr.type == cudaMemoryTypeManaged) {
      return;
    }
    if (attr.type != cudaMemoryTypeDevice) {
      Log::Fatal("FLC_HurdleReconcile: %s must be in CUDA device or managed memory when is_device is 1", name);
    }
    if (device >= 0 && attr.device != device) {
      Log::Fatal("FLC_HurdleReconcile: %s is on CUDA device %d, expected device %d", name, attr.device, device);
    }
    device = attr.device;
  };
  check(in.p_pos, "p_pos");
  check(in.p_neg, "p_neg");
  check(in.mag_pos, "mag_pos");
  check(in.mag_neg, "mag_neg");
  if (out.masses != nullptr) check(out.masses, "out_masses");
  if (out.cond_means != nullptr) check(out.cond_means, "out_cond_means");
  if (out.signed_mean != nullptr) check(out.signed_mean, "out_signed_mean");
  if (device < 0) {
    CUDASUCCESS_OR_FATAL(cudaGetDevice(&device));
  }
  return device;
}

template <typename T>
HurdleExcessStats Run(const HurdleInputs& in, int policy, cudaStream_t stream, const HurdleOutputs& out) {
  const int blocks = static_cast<int>(std::min<int64_t>((in.nrow + kBlockThreads - 1) / kBlockThreads, kMaxBlocks));
  DeviceStats host;
  std::memset(&host, 0, sizeof(host));
  host.first_row = static_cast<ull>(INT64_MAX);
  ScopedStats device;
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(device.ptr, &host, sizeof(host), cudaMemcpyHostToDevice, stream));

  // Validation finishes before anything is written, so rejected inputs leave the outputs untouched.
  ValidateKernel<T><<<blocks, kBlockThreads, 0, stream>>>(in, device.ptr);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(&host, device.ptr, sizeof(host), cudaMemcpyDeviceToHost, stream));
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
  HurdleInvalidCounts bad;
  bad.prob_non_finite = static_cast<int64_t>(host.invalid[0]);
  bad.prob_out_of_range = static_cast<int64_t>(host.invalid[1]);
  bad.mag_non_finite = static_cast<int64_t>(host.invalid[2]);
  bad.mag_negative = static_cast<int64_t>(host.invalid[3]);
  bad.first_row = static_cast<int64_t>(host.first_row);
  HurdleRejectInvalid(bad);

  ReconcileKernel<T><<<blocks, kBlockThreads, 0, stream>>>(in, policy, out, device.ptr);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(&host, device.ptr, sizeof(host), cudaMemcpyDeviceToHost, stream));
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
  HurdleExcessStats stats;
  stats.count = static_cast<int64_t>(host.excess_count);
  std::memcpy(&stats.max, &host.excess_max_bits, sizeof(stats.max));
  return stats;
}

}  // namespace

HurdleExcessStats HurdleReconcileCUDA(const HurdleInputs& in, int policy, int device_id, void* cuda_stream,
                                      const HurdleOutputs& out) {
  if (const char* missing_driver = CudaDriverShim::MissingDriverMessage()) {
    Log::Fatal("%s", missing_driver);
  }
  const int device = ResolveDevice(in, out, device_id);
  ScopedDevice guard(device);
  CheckCUDADeviceSupportsThisBuild(device);
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
  return in.data_type == C_API_DTYPE_FLOAT32 ? Run<float>(in, policy, stream, out)
                                             : Run<double>(in, policy, stream, out);
}

}  // namespace Falcata

#endif  // USE_CUDA
