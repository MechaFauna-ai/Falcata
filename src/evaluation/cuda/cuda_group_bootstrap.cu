/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include <Falcata/cuda/cuda_utils.hu>

#include <algorithm>
#include <memory>
#include <vector>

#include "../group_bootstrap.hpp"

namespace Falcata {
namespace group_bootstrap {
namespace {

constexpr int kBlockSize = 256;
constexpr int kDrawsPerBlock = kBlockSize * 64;
constexpr int64_t kMaxBlocksPerLaunch = 1 << 18;

/*! \brief One block sums one fixed range of one replicate's draws, always in the same order. */
template <typename GROUP>
__global__ void SumDrawsKernel(const GROUP* __restrict__ groups, const int32_t num_groups, const uint64_t seed,
                               const int32_t* __restrict__ ids, const Centers* __restrict__ centers,
                               const int parts_per_replicate, double* __restrict__ part_sums) {
  constexpr int kSums = GROUP::kNumSums;
  __shared__ double shared[kSums][kBlockSize];
  const int tid = static_cast<int>(threadIdx.x);
  const uint32_t k = blockIdx.x / parts_per_replicate;
  const int64_t begin = static_cast<int64_t>(blockIdx.x % parts_per_replicate) * kDrawsPerBlock;
  const int64_t end = min(begin + kDrawsPerBlock, static_cast<int64_t>(num_groups));
  const uint64_t key = ReplicateKey(seed, ids[k]);
  const Centers center = centers[k];
  double sums[kSums] = {};
  for (int64_t i = begin + tid; i < end; i += kBlockSize) {
    groups[DrawGroup(key, static_cast<int32_t>(i), num_groups)].AddTo(center, sums);
  }
  for (int s = 0; s < kSums; ++s) {
    shared[s][tid] = sums[s];
  }
  for (int offset = kBlockSize / 2; offset > 0; offset /= 2) {
    __syncthreads();
    if (tid < offset) {
      for (int s = 0; s < kSums; ++s) {
        shared[s][tid] += shared[s][tid + offset];
      }
    }
  }
  __syncthreads();
  if (tid < kSums) {
    part_sums[static_cast<size_t>(blockIdx.x) * kSums + tid] = shared[tid][0];
  }
}

/*! \brief Adds up the parts of each replicate, one thread per output. */
__global__ void SumPartsKernel(const double* __restrict__ part_sums, const int num_sums, const int parts_per_replicate,
                               const int64_t num_outputs, double* __restrict__ out) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < num_outputs) {
    const int64_t replicate = index / num_sums, which = index % num_sums;
    double sum = 0.0;
    for (int64_t part = 0; part < parts_per_replicate; ++part) {
      sum += part_sums[(replicate * parts_per_replicate + part) * num_sums + which];
    }
    out[index] = sum;
  }
}

/*! \brief Selects a device and restores the caller's on scope exit. */
class DeviceScope {
 public:
  explicit DeviceScope(int gpu_device_id) : previous_(GetCUDADevice(__FILE__, __LINE__)) {
    SetCUDADevice(gpu_device_id, __FILE__, __LINE__);
  }
  ~DeviceScope() { (void)cudaSetDevice(previous_); }
  DeviceScope(const DeviceScope&) = delete;
  DeviceScope& operator=(const DeviceScope&) = delete;

 private:
  const int previous_;
};

template <typename GROUP>
class DrawSummerCUDA : public DrawSummer<GROUP> {
 public:
  DrawSummerCUDA(const std::vector<GROUP>& groups, uint64_t seed, int gpu_device_id)
      : scope_(gpu_device_id), num_groups_(static_cast<int32_t>(groups.size())), seed_(seed) {
    groups_.InitFromHostVector(groups);
  }

  void Sum(const std::vector<int32_t>& ids, const std::vector<Centers>& centers, double* sums) override {
    constexpr int kSums = GROUP::kNumSums;
    const int64_t count = static_cast<int64_t>(ids.size());
    const int parts = static_cast<int>((static_cast<int64_t>(num_groups_) + kDrawsPerBlock - 1) / kDrawsPerBlock);
    const int64_t batch = std::min(count, std::max<int64_t>(1, kMaxBlocksPerLaunch / parts));
    ids_.InitFromHostVector(ids);
    centers_.InitFromHostVector(centers);
    part_sums_.ResizeDiscard(static_cast<size_t>(batch) * parts * kSums);
    sums_.ResizeDiscard(static_cast<size_t>(count) * kSums);
    for (int64_t begin = 0; begin < count; begin += batch) {
      const int64_t size = std::min(batch, count - begin), outputs = size * kSums;
      double* out = sums_.RawData() + begin * kSums;
      SumDrawsKernel<GROUP><<<static_cast<unsigned int>(size * parts), kBlockSize>>>(
          groups_.RawDataReadOnly(), num_groups_, seed_, ids_.RawDataReadOnly() + begin,
          centers_.RawDataReadOnly() + begin, parts, parts == 1 ? out : part_sums_.RawData());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      if (parts > 1) {
        SumPartsKernel<<<static_cast<unsigned int>((outputs + kBlockSize - 1) / kBlockSize), kBlockSize>>>(
            part_sums_.RawDataReadOnly(), kSums, parts, outputs, out);
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
      }
    }
    CopyFromCUDADeviceToHost<double>(sums, sums_.RawDataReadOnly(), static_cast<size_t>(count) * kSums, __FILE__,
                                     __LINE__);
  }

 private:
  DeviceScope scope_;  // first, so that the buffers are freed while the device is still selected
  const int32_t num_groups_;
  const uint64_t seed_;
  CUDAVector<GROUP> groups_;
  CUDAVector<int32_t> ids_;
  CUDAVector<Centers> centers_;
  CUDAVector<double> part_sums_;
  CUDAVector<double> sums_;
};

}  // namespace

template <typename GROUP>
std::unique_ptr<DrawSummer<GROUP>> CreateDrawSummerCUDA(const std::vector<GROUP>& groups, uint64_t seed,
                                                        int gpu_device_id) {
  return std::unique_ptr<DrawSummer<GROUP>>(new DrawSummerCUDA<GROUP>(groups, seed, gpu_device_id));
}

template std::unique_ptr<DrawSummer<ErrorGroup>> CreateDrawSummerCUDA(const std::vector<ErrorGroup>&, uint64_t, int);
template std::unique_ptr<DrawSummer<MomentGroup>> CreateDrawSummerCUDA(const std::vector<MomentGroup>&, uint64_t, int);

}  // namespace group_bootstrap
}  // namespace Falcata

#endif  // USE_CUDA
