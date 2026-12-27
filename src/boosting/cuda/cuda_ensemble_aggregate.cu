/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_utils.hu>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_segmented_radix_sort.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include <Falcata/cuda/cuda_driver_shim.hpp>

#include "../ensemble_aggregate.hpp"

namespace Falcata {
void CheckCUDADeviceSupportsThisBuild(int device_id);
namespace {

constexpr int kAggBlockThreads = 256;

struct ScopedCudaDevice {
  int previous = -1;
  bool active = false;

  explicit ScopedCudaDevice(int target_device) {
    CUDASUCCESS_OR_FATAL(cudaGetDevice(&previous));
    if (previous != target_device) {
      CUDASUCCESS_OR_FATAL(cudaSetDevice(target_device));
      active = true;
    }
  }

  ~ScopedCudaDevice() {
    if (active && previous >= 0) {
      (void)cudaSetDevice(previous);
    }
  }

  ScopedCudaDevice(const ScopedCudaDevice&) = delete;
  ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
};

struct ScopedDeviceBuf {
  void* ptr = nullptr;
  ~ScopedDeviceBuf() {
    if (ptr != nullptr) {
      (void)cudaFree(ptr);
    }
  }
  void Allocate(size_t bytes) {
    if (bytes > 0) {
      CUDASUCCESS_OR_FATAL(cudaMalloc(&ptr, bytes));
    }
  }
  ScopedDeviceBuf() = default;
  ScopedDeviceBuf(const ScopedDeviceBuf&) = delete;
  ScopedDeviceBuf& operator=(const ScopedDeviceBuf&) = delete;
};

int ResolveDevicePtrs(const char* api_name,
                      const void* raw_margins,
                      const void* out,
                      int requested_device) {
  int inferred = -1;
  auto check = [&](const void* p, const char* name) {
    cudaPointerAttributes attr;
    const cudaError_t err = cudaPointerGetAttributes(&attr, p);
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      Log::Fatal("%s: %s is not a valid CUDA pointer (%s)", api_name, name, cudaGetErrorString(err));
    }
    if (attr.type != cudaMemoryTypeDevice && attr.type != cudaMemoryTypeManaged) {
      Log::Fatal("%s: %s must reside in CUDA device or managed memory (got pointer type %d)",
                 api_name, name, static_cast<int>(attr.type));
    }
    if (attr.type == cudaMemoryTypeDevice) {
      if (requested_device >= 0 && attr.device != requested_device) {
        Log::Fatal("%s: %s is on CUDA device %d, expected device %d",
                   api_name, name, attr.device, requested_device);
      }
      if (inferred >= 0 && attr.device != inferred) {
        Log::Fatal("%s: input and output pointers reside on different CUDA devices (%d vs %d)",
                   api_name, inferred, attr.device);
      }
      inferred = attr.device;
    }
  };
  check(raw_margins, "raw_margins");
  check(out, "out");
  if (requested_device >= 0) {
    return requested_device;
  }
  if (inferred >= 0) {
    return inferred;
  }
  int cur = 0;
  CUDASUCCESS_OR_FATAL(cudaGetDevice(&cur));
  return cur;
}

__device__ __forceinline__ double StableSigmoidDev(double x) {
  if (x >= 0.0) {
    return 1.0 / (1.0 + exp(-x));
  }
  const double ex = exp(x);
  return ex / (1.0 + ex);
}

__global__ void EnsembleMarginOrProbKernel(const double* __restrict__ raw_margins,
                                           int64_t nrow,
                                           int32_t K,
                                           int agg_mode,
                                           int is_binary,
                                           int raw_score,
                                           const double* __restrict__ weights,
                                           const double* __restrict__ deltas,
                                           const double* __restrict__ sigmoids,
                                           const double* __restrict__ scales,
                                           double* __restrict__ out) {
  const int64_t step = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  const bool prob_sig = (agg_mode == kEnsembleAggProbMean && is_binary != 0);
  const bool margin_sig = (agg_mode == kEnsembleAggMarginMean && is_binary != 0 && raw_score == 0);
  const double sig0 = sigmoids[0];
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                   static_cast<int64_t>(threadIdx.x);
       i < nrow;
       i += step) {
    const double* row = raw_margins + i * static_cast<int64_t>(K);
    double acc = 0.0;
    for (int32_t k = 0; k < K; ++k) {
      const double v = __dadd_rn(__dmul_rn(row[k], scales[k]), deltas[k]);
      const double term = prob_sig ? StableSigmoidDev(sigmoids[k] * v) : v;
      acc += term * weights[k];
    }
    out[i] = margin_sig ? StableSigmoidDev(sig0 * acc) : acc;
  }
}

__global__ void EnsembleMembersKernel(const double* __restrict__ raw_margins,
                                      int64_t nrow,
                                      int32_t K,
                                      int is_binary,
                                      int raw_score,
                                      const double* __restrict__ deltas,
                                      const double* __restrict__ sigmoids,
                                      const double* __restrict__ scales,
                                      double* __restrict__ out) {
  const int64_t total = nrow * static_cast<int64_t>(K);
  const int64_t step = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  const bool apply_sig = (is_binary != 0 && raw_score == 0);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                     static_cast<int64_t>(threadIdx.x);
       idx < total;
       idx += step) {
    const int32_t k = static_cast<int32_t>(idx % static_cast<int64_t>(K));
    const double v = __dadd_rn(__dmul_rn(raw_margins[idx], scales[k]), deltas[k]);
    out[idx] = apply_sig ? StableSigmoidDev(sigmoids[k] * v) : v;
  }
}

// Transpose (N, K) row-major into (K, N) column-major keys + row indices [0..N-1].
// Canonicalizes -0.0 to +0.0 so radix sort places -0.0 and +0.0 together as equal ties.
__global__ void TransposeToRankKeysKernel(const double* __restrict__ raw_margins,
                                          int64_t nrow,
                                          int32_t K,
                                          const double* __restrict__ deltas,
                                          const double* __restrict__ scales,
                                          double* __restrict__ keys_kn,
                                          int32_t* __restrict__ rows_kn) {
  const int64_t total = nrow * static_cast<int64_t>(K);
  const int64_t step = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                     static_cast<int64_t>(threadIdx.x);
       idx < total;
       idx += step) {
    const int32_t k = static_cast<int32_t>(idx / nrow);
    const int64_t r = idx - static_cast<int64_t>(k) * nrow;
    double v = __dadd_rn(__dmul_rn(raw_margins[r * static_cast<int64_t>(K) + static_cast<int64_t>(k)], scales[k]),
                         deltas[k]);
    if (isnan(v)) {
      // Canonicalize all NaNs (including negative x86 qNaN 0xFFF8...) to positive quiet NaN
      // so CUB IEEE radix sort places every NaN strictly after +Inf, matching CPU/NumPy.
      v = __longlong_as_double(0x7ff8000000000000LL);
    } else if (v == 0.0) {
      v = 0.0;  // eliminate -0.0 sign bit for IEEE radix sort parity
    }
    keys_kn[idx] = v;
    rows_kn[idx] = static_cast<int32_t>(r);
  }
}

struct SegPos {
  int32_t seg;
  int32_t pos;
};

struct SegMaxOp {
  __device__ __forceinline__ SegPos operator()(const SegPos& a, const SegPos& b) const {
    return (a.seg == b.seg) ? SegPos{b.seg, a.pos > b.pos ? a.pos : b.pos} : b;
  }
};

struct SegMinOp {
  __device__ __forceinline__ SegPos operator()(const SegPos& a, const SegPos& b) const {
    return (a.seg == b.seg) ? SegPos{b.seg, a.pos < b.pos ? a.pos : b.pos} : b;
  }
};

// Build forward start markers and reversed end markers for segmented inclusive scan.
__global__ void BuildTieMarkersKernel(const double* __restrict__ sorted_keys,
                                      int64_t nrow,
                                      int32_t K,
                                      SegPos* __restrict__ start_markers,
                                      SegPos* __restrict__ rev_end_markers) {
  const int64_t total = nrow * static_cast<int64_t>(K);
  const int64_t step = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t g = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                   static_cast<int64_t>(threadIdx.x);
       g < total;
       g += step) {
    const int32_t k = static_cast<int32_t>(g / nrow);
    const int32_t t = static_cast<int32_t>(g - static_cast<int64_t>(k) * nrow);
    const double cur = sorted_keys[g];
    const bool is_start = (t == 0) || !(cur == sorted_keys[g - 1]);
    const bool is_end = (t == static_cast<int32_t>(nrow - 1)) || !(cur == sorted_keys[g + 1]);
    start_markers[g] = SegPos{k, is_start ? t : -1};
    // Reverse order within the global array so a forward scan computes suffix min within each segment.
    const int64_t rev_g = (total - 1) - g;
    rev_end_markers[rev_g] = SegPos{k, is_end ? t : static_cast<int32_t>(nrow)};
  }
}

__global__ void ScatterNormalizedRanksKernel(const SegPos* __restrict__ run_starts,
                                             const SegPos* __restrict__ rev_run_ends,
                                             const int32_t* __restrict__ sorted_rows,
                                             int64_t nrow,
                                             int32_t K,
                                             double* __restrict__ ranks_kn) {
  const int64_t total = nrow * static_cast<int64_t>(K);
  const double inv_denom = 1.0 / static_cast<double>(nrow - 1);
  const int64_t step = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t g = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                   static_cast<int64_t>(threadIdx.x);
       g < total;
       g += step) {
    const int32_t k = static_cast<int32_t>(g / nrow);
    const int32_t r = sorted_rows[g];
    const int64_t rev_g = (total - 1) - g;
    const int32_t lo = run_starts[g].pos;
    const int32_t hi = rev_run_ends[rev_g].pos;
    ranks_kn[static_cast<int64_t>(k) * nrow + static_cast<int64_t>(r)] =
        0.5 * static_cast<double>(lo + hi) * inv_denom;
  }
}

__global__ void WeightedSumKNKernel(const double* __restrict__ ranks_kn,
                                    int64_t nrow,
                                    int32_t K,
                                    const double* __restrict__ weights,
                                    double* __restrict__ out) {
  const int64_t step = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                   static_cast<int64_t>(threadIdx.x);
       i < nrow;
       i += step) {
    double acc = 0.0;
    for (int32_t k = 0; k < K; ++k) {
      acc += ranks_kn[static_cast<int64_t>(k) * nrow + i] * weights[k];
    }
    out[i] = acc;
  }
}

}  // namespace

void EnsembleAggregatePredictionsCUDA(const double* raw_margins,
                                      int64_t nrow,
                                      int32_t num_members,
                                      int agg_mode,
                                      int is_binary,
                                      int raw_score,
                                      const double* weights,
                                      const double* prior_deltas,
                                      const double* sigmoids,
                                      int device_id,
                                      void* cuda_stream,
                                      double* out,
                                      const double* member_scales,
                                      const char* api_name) {
  if (nrow == 0) {
    return;
  }
  if (const char* missing_driver = CudaDriverShim::MissingDriverMessage()) {
    Log::Fatal("%s", missing_driver);
  }
  const int resolved_dev = ResolveDevicePtrs(api_name, raw_margins, out, device_id);
  ScopedCudaDevice dev_guard(resolved_dev);
  CheckCUDADeviceSupportsThisBuild(resolved_dev);
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);

  const int32_t K = num_members;
  // Pack host metadata [weights (K), deltas (K), sigmoids (K), scales (K)] into one upload.
  std::vector<double> h_meta(static_cast<size_t>(K) * 4u);
  for (int32_t k = 0; k < K; ++k) {
    h_meta[static_cast<size_t>(k)] = (weights != nullptr) ? weights[k] : (1.0 / static_cast<double>(K));
    h_meta[static_cast<size_t>(K + k)] = (prior_deltas != nullptr) ? prior_deltas[k] : 0.0;
    h_meta[static_cast<size_t>(2 * K + k)] = (sigmoids != nullptr) ? sigmoids[k] : 1.0;
    h_meta[static_cast<size_t>(3 * K + k)] = (member_scales != nullptr) ? member_scales[k] : 1.0;
  }

  ScopedDeviceBuf d_meta_buf;
  const size_t meta_bytes = h_meta.size() * sizeof(double);
  d_meta_buf.Allocate(meta_bytes);
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_meta_buf.ptr, h_meta.data(), meta_bytes, cudaMemcpyHostToDevice, stream));
  const double* d_weights = reinterpret_cast<const double*>(d_meta_buf.ptr);
  const double* d_deltas = d_weights + K;
  const double* d_sigmoids = d_deltas + K;
  const double* d_scales = d_sigmoids + K;

  if (agg_mode == kEnsembleAggMarginMean || agg_mode == kEnsembleAggProbMean) {
    const unsigned int grid = static_cast<unsigned int>(
        std::min<int64_t>((nrow + kAggBlockThreads - 1) / kAggBlockThreads, 262144LL));
    EnsembleMarginOrProbKernel<<<grid, kAggBlockThreads, 0, stream>>>(
        raw_margins, nrow, K, agg_mode, is_binary, raw_score, d_weights, d_deltas, d_sigmoids, d_scales, out);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    // Sync before freeing temporary d_meta_buf (and ensures h_meta lifetime is complete).
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
    return;
  }

  if (agg_mode == kEnsembleAggMembers) {
    const int64_t total = nrow * static_cast<int64_t>(K);
    const unsigned int grid = static_cast<unsigned int>(
        std::min<int64_t>((total + kAggBlockThreads - 1) / kAggBlockThreads, 262144LL));
    EnsembleMembersKernel<<<grid, kAggBlockThreads, 0, stream>>>(
        raw_margins, nrow, K, is_binary, raw_score, d_deltas, d_sigmoids, d_scales, out);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
    return;
  }

  // agg_mode == kEnsembleAggRankMean
  if (nrow <= 1) {
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(out, 0, static_cast<size_t>(nrow) * sizeof(double), stream));
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
    return;
  }
  const int64_t total = nrow * static_cast<int64_t>(K);
  if (total > static_cast<int64_t>(INT32_MAX)) {
    Log::Fatal("%s: rank_mean total elements (%" PRId64 ") exceeds int32 limit on CUDA",
               api_name, total);
  }
  const int num_items = static_cast<int>(total);
  const unsigned int grid_total = static_cast<unsigned int>(
      std::min<int64_t>((total + kAggBlockThreads - 1) / kAggBlockThreads, 262144LL));

  ScopedDeviceBuf d_keys_in, d_keys_out, d_rows_in, d_rows_out, d_offsets;
  d_keys_in.Allocate(static_cast<size_t>(total) * sizeof(double));
  d_keys_out.Allocate(static_cast<size_t>(total) * sizeof(double));
  d_rows_in.Allocate(static_cast<size_t>(total) * sizeof(int32_t));
  d_rows_out.Allocate(static_cast<size_t>(total) * sizeof(int32_t));
  d_offsets.Allocate(static_cast<size_t>(K + 1) * sizeof(int32_t));

  std::vector<int32_t> h_offsets(static_cast<size_t>(K + 1));
  for (int32_t k = 0; k <= K; ++k) {
    h_offsets[static_cast<size_t>(k)] = static_cast<int32_t>(static_cast<int64_t>(k) * nrow);
  }
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
      d_offsets.ptr, h_offsets.data(), h_offsets.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

  TransposeToRankKeysKernel<<<grid_total, kAggBlockThreads, 0, stream>>>(
      raw_margins, nrow, K, d_deltas, d_scales,
      reinterpret_cast<double*>(d_keys_in.ptr),
      reinterpret_cast<int32_t*>(d_rows_in.ptr));
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  // 1. Radix sort across all K members:
  //    - For large nrow (>= 16384), launch DeviceRadixSort per member so all SMs participate in each sort.
  //    - For small nrow, use a single DeviceSegmentedRadixSort across all K segments to minimize launch overhead.
  const bool use_per_member_sort = (nrow >= 16384);
  size_t sort_temp_bytes = 0;
  if (use_per_member_sort) {
    CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
        nullptr, sort_temp_bytes,
        reinterpret_cast<const double*>(d_keys_in.ptr),
        reinterpret_cast<double*>(d_keys_out.ptr),
        reinterpret_cast<const int32_t*>(d_rows_in.ptr),
        reinterpret_cast<int32_t*>(d_rows_out.ptr),
        static_cast<int>(nrow), 0, static_cast<int>(sizeof(double) * 8), stream));
  } else {
    CUDASUCCESS_OR_FATAL(cub::DeviceSegmentedRadixSort::SortPairs(
        nullptr, sort_temp_bytes,
        reinterpret_cast<const double*>(d_keys_in.ptr),
        reinterpret_cast<double*>(d_keys_out.ptr),
        reinterpret_cast<const int32_t*>(d_rows_in.ptr),
        reinterpret_cast<int32_t*>(d_rows_out.ptr),
        num_items, K,
        reinterpret_cast<const int32_t*>(d_offsets.ptr),
        reinterpret_cast<const int32_t*>(d_offsets.ptr) + 1,
        0, static_cast<int>(sizeof(double) * 8), stream));
  }

  // 2. Query scan temp storage for tie-start & tie-end segmented scans.
  ScopedDeviceBuf d_start_in, d_start_out, d_rev_end_in, d_rev_end_out;
  d_start_in.Allocate(static_cast<size_t>(total) * sizeof(SegPos));
  d_start_out.Allocate(static_cast<size_t>(total) * sizeof(SegPos));
  d_rev_end_in.Allocate(static_cast<size_t>(total) * sizeof(SegPos));
  d_rev_end_out.Allocate(static_cast<size_t>(total) * sizeof(SegPos));

  size_t scan1_bytes = 0;
  CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveScan(
      nullptr, scan1_bytes,
      reinterpret_cast<const SegPos*>(d_start_in.ptr),
      reinterpret_cast<SegPos*>(d_start_out.ptr),
      SegMaxOp{}, num_items, stream));
  size_t scan2_bytes = 0;
  CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveScan(
      nullptr, scan2_bytes,
      reinterpret_cast<const SegPos*>(d_rev_end_in.ptr),
      reinterpret_cast<SegPos*>(d_rev_end_out.ptr),
      SegMinOp{}, num_items, stream));

  ScopedDeviceBuf d_temp;
  const size_t temp_bytes = std::max({sort_temp_bytes, scan1_bytes, scan2_bytes, size_t{1}});
  d_temp.Allocate(temp_bytes);

  if (use_per_member_sort) {
    const double* keys_in_base = reinterpret_cast<const double*>(d_keys_in.ptr);
    double* keys_out_base = reinterpret_cast<double*>(d_keys_out.ptr);
    const int32_t* rows_in_base = reinterpret_cast<const int32_t*>(d_rows_in.ptr);
    int32_t* rows_out_base = reinterpret_cast<int32_t*>(d_rows_out.ptr);
    for (int32_t k = 0; k < K; ++k) {
      const int64_t off = static_cast<int64_t>(k) * nrow;
      CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
          d_temp.ptr, sort_temp_bytes,
          keys_in_base + off, keys_out_base + off,
          rows_in_base + off, rows_out_base + off,
          static_cast<int>(nrow), 0, static_cast<int>(sizeof(double) * 8), stream));
    }
  } else {
    CUDASUCCESS_OR_FATAL(cub::DeviceSegmentedRadixSort::SortPairs(
        d_temp.ptr, sort_temp_bytes,
        reinterpret_cast<const double*>(d_keys_in.ptr),
        reinterpret_cast<double*>(d_keys_out.ptr),
        reinterpret_cast<const int32_t*>(d_rows_in.ptr),
        reinterpret_cast<int32_t*>(d_rows_out.ptr),
        num_items, K,
        reinterpret_cast<const int32_t*>(d_offsets.ptr),
        reinterpret_cast<const int32_t*>(d_offsets.ptr) + 1,
        0, static_cast<int>(sizeof(double) * 8), stream));
  }

  BuildTieMarkersKernel<<<grid_total, kAggBlockThreads, 0, stream>>>(
      reinterpret_cast<const double*>(d_keys_out.ptr), nrow, K,
      reinterpret_cast<SegPos*>(d_start_in.ptr),
      reinterpret_cast<SegPos*>(d_rev_end_in.ptr));
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveScan(
      d_temp.ptr, scan1_bytes,
      reinterpret_cast<const SegPos*>(d_start_in.ptr),
      reinterpret_cast<SegPos*>(d_start_out.ptr),
      SegMaxOp{}, num_items, stream));
  CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveScan(
      d_temp.ptr, scan2_bytes,
      reinterpret_cast<const SegPos*>(d_rev_end_in.ptr),
      reinterpret_cast<SegPos*>(d_rev_end_out.ptr),
      SegMinOp{}, num_items, stream));

  // Reuse d_keys_in as ranks_kn (K * nrow doubles) for deterministic weighted reduction.
  ScatterNormalizedRanksKernel<<<grid_total, kAggBlockThreads, 0, stream>>>(
      reinterpret_cast<const SegPos*>(d_start_out.ptr),
      reinterpret_cast<const SegPos*>(d_rev_end_out.ptr),
      reinterpret_cast<const int32_t*>(d_rows_out.ptr),
      nrow, K, reinterpret_cast<double*>(d_keys_in.ptr));
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  const unsigned int grid_rows = static_cast<unsigned int>(
      std::min<int64_t>((nrow + kAggBlockThreads - 1) / kAggBlockThreads, 262144LL));
  WeightedSumKNKernel<<<grid_rows, kAggBlockThreads, 0, stream>>>(
      reinterpret_cast<const double*>(d_keys_in.ptr), nrow, K, d_weights, out);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
}

}  // namespace Falcata

#endif  // USE_CUDA
