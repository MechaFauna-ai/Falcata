/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_histogram_constructor_kernels.cuh"

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace Falcata {

namespace {

template <bool USE_INDICES>
__global__ void NonquantFixedAbsMaxVectorKernel(
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    const data_size_t* __restrict__ indices,
    const data_size_t num_used,
    const data_size_t n,
    const int num_planes,
    uint32_t* __restrict__ absmax_bits) {
  const int plane = static_cast<int>(blockIdx.y);
  const score_t* g_ptr = gradients + static_cast<size_t>(plane) * static_cast<size_t>(n);
  float mg = 0.0f;
  float mh = 0.0f;
  const int64_t n64 = static_cast<int64_t>(num_used);
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t i = static_cast<int64_t>(threadIdx.x) + static_cast<int64_t>(blockIdx.x) * blockDim.x;
       i < n64; i += stride) {
    const data_size_t row = USE_INDICES ? __ldg(indices + i) : static_cast<data_size_t>(i);
    mg = fmaxf(mg, fabsf(static_cast<float>(g_ptr[row])));
    if (plane == 0) {
      mh = fmaxf(mh, fabsf(static_cast<float>(hessians[row])));
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    mg = fmaxf(mg, __shfl_xor_sync(0xffffffffu, mg, off));
    if (plane == 0) {
      mh = fmaxf(mh, __shfl_xor_sync(0xffffffffu, mh, off));
    }
  }
  if ((threadIdx.x & 31) == 0) {
    atomicMax(absmax_bits + plane, __float_as_uint(mg));
    if (plane == 0) {
      atomicMax(absmax_bits + num_planes, __float_as_uint(mh));
    }
  }
}

__global__ void NonquantFixedScaleVectorKernel(
    const uint32_t* __restrict__ absmax_bits,
    const int count,
    const int lg_n,
    int* __restrict__ scale,
    double* __restrict__ inv_scale) {
  const int k = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x);
  if (k < count) {
    const int e = NonquantFixedExponent(absmax_bits[k], lg_n);
    scale[k] = e;
    inv_scale[k] = ldexp(1.0, -e);
  }
}

template <bool USE_INDICES>
__global__ void PrescaleNonquantFixedVectorKernel(
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    const data_size_t* __restrict__ indices,
    const int* __restrict__ scales,
    const data_size_t num_used,
    const data_size_t n,
    const int num_planes,
    int64_t* __restrict__ fixed_planes) {
  const int plane = static_cast<int>(blockIdx.y);
  const int scale = scales[plane];
  const score_t* src = (plane < num_planes)
      ? (gradients + static_cast<size_t>(plane) * static_cast<size_t>(n))
      : hessians;
  int64_t* dst = fixed_planes + static_cast<size_t>(plane) * static_cast<size_t>(n);
  const int64_t n64 = static_cast<int64_t>(num_used);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n64; i += stride) {
    const data_size_t row = USE_INDICES ? __ldg(indices + i) : static_cast<data_size_t>(i);
    dst[row] = NonquantFixedAddend(static_cast<float>(src[row]), scale);
  }
}

// Split lo/hi 32-bit shared atomicAdd for M pre-loaded grad-only 64-bit fixed-point values.
template <int M>
__device__ __forceinline__ void HistSharedAddFixedGradOnlyBatch(
    uint32_t* shared_words,
    const uint32_t* bins,
    const int64_t (&g)[M]) {
  uint32_t old_g[M];
#pragma unroll
  for (int j = 0; j < M; ++j) {
    old_g[j] = atomicAdd_block(shared_words + (bins[j] << 1),
                               static_cast<uint32_t>(static_cast<nq_fixed_t>(g[j])));
  }
#pragma unroll
  for (int j = 0; j < M; ++j) {
    const nq_fixed_t gx = static_cast<nq_fixed_t>(g[j]);
    const uint32_t hi_g = HistSharedAddFixedCarryHi(
        old_g[j], static_cast<uint32_t>(gx), static_cast<uint32_t>(gx >> 32));
    atomicAdd_block(shared_words + (bins[j] << 1) + 1, hi_g);
  }
}

template <int N, bool PREFETCH, bool IS_4BIT, typename BIN_TYPE>
__device__ __forceinline__ void ConstructNonquantFixedGradOnlyRowBatch(
    data_size_t (&idx)[N],
    const int64_t* fixed_g,
    const BIN_TYPE* data_ptr,
    const int row_stride,
    uint32_t* column_hist_words,
    const data_size_t* next_src = nullptr,
    const data_size_t next_step = 0) {
  uint32_t bins[N];
#pragma unroll
  for (int j = 0; j < N; ++j) {
    bins[j] = ReadDenseBin<IS_4BIT>(data_ptr + static_cast<size_t>(idx[j]) * row_stride, threadIdx.x);
  }
  if constexpr (N == 8) {
    int64_t g0[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) g0[j] = __ldg(fixed_g + idx[j]);
    if constexpr (PREFETCH) {
#pragma unroll
      for (int j = 0; j < 4; ++j) idx[j] = __ldg(next_src + j * next_step);
    }
    HistSharedAddFixedGradOnlyBatch<4>(column_hist_words, bins, g0);
    int64_t g1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) g1[j] = __ldg(fixed_g + idx[j + 4]);
    if constexpr (PREFETCH) {
#pragma unroll
      for (int j = 4; j < 8; ++j) idx[j] = __ldg(next_src + j * next_step);
    }
    HistSharedAddFixedGradOnlyBatch<4>(column_hist_words, bins + 4, g1);
  } else {
    int64_t g[N];
#pragma unroll
    for (int j = 0; j < N; ++j) g[j] = __ldg(fixed_g + idx[j]);
    if constexpr (PREFETCH) {
#pragma unroll
      for (int j = 0; j < N; ++j) idx[j] = __ldg(next_src + j * next_step);
    }
    HistSharedAddFixedGradOnlyBatch<N>(column_hist_words, bins, g);
  }
}

template <int M>
__device__ __forceinline__ void HistSharedAddFixedPairBatch(
    uint32_t* shared_words,
    const uint32_t* bins,
    const int64_t (&g)[M],
    const int64_t (&h)[M]) {
  uint32_t old_g[M];
  uint32_t old_h[M];
#pragma unroll
  for (int j = 0; j < M; ++j) {
    const uint32_t base = bins[j] << 2;
    old_g[j] = atomicAdd_block(shared_words + base, static_cast<uint32_t>(static_cast<nq_fixed_t>(g[j])));
    old_h[j] = atomicAdd_block(shared_words + base + 2, static_cast<uint32_t>(static_cast<nq_fixed_t>(h[j])));
  }
#pragma unroll
  for (int j = 0; j < M; ++j) {
    const uint32_t base = bins[j] << 2;
    const nq_fixed_t gx = static_cast<nq_fixed_t>(g[j]);
    const nq_fixed_t hy = static_cast<nq_fixed_t>(h[j]);
    const uint32_t hi_g = HistSharedAddFixedCarryHi(
        old_g[j], static_cast<uint32_t>(gx), static_cast<uint32_t>(gx >> 32));
    const uint32_t hi_h = HistSharedAddFixedCarryHi(
        old_h[j], static_cast<uint32_t>(hy), static_cast<uint32_t>(hy >> 32));
    atomicAdd_block(shared_words + base + 1, hi_g);
    atomicAdd_block(shared_words + base + 3, hi_h);
  }
}

template <int N, bool PREFETCH, bool IS_4BIT, typename BIN_TYPE>
__device__ __forceinline__ void ConstructNonquantFixedPairRowBatch(
    data_size_t (&idx)[N],
    const int64_t* fixed_g,
    const int64_t* fixed_h,
    const BIN_TYPE* data_ptr,
    const int row_stride,
    uint32_t* column_hist_words,
    const data_size_t* next_src = nullptr,
    const data_size_t next_step = 0) {
  uint32_t bins[N];
#pragma unroll
  for (int j = 0; j < N; ++j) {
    bins[j] = ReadDenseBin<IS_4BIT>(data_ptr + static_cast<size_t>(idx[j]) * row_stride, threadIdx.x);
  }
  if constexpr (N == 8) {
    int64_t g0[4], h0[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      g0[j] = __ldg(fixed_g + idx[j]);
      h0[j] = __ldg(fixed_h + idx[j]);
    }
    if constexpr (PREFETCH) {
#pragma unroll
      for (int j = 0; j < 4; ++j) idx[j] = __ldg(next_src + j * next_step);
    }
    HistSharedAddFixedPairBatch<4>(column_hist_words, bins, g0, h0);
    int64_t g1[4], h1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      g1[j] = __ldg(fixed_g + idx[j + 4]);
      h1[j] = __ldg(fixed_h + idx[j + 4]);
    }
    if constexpr (PREFETCH) {
#pragma unroll
      for (int j = 4; j < 8; ++j) idx[j] = __ldg(next_src + j * next_step);
    }
    HistSharedAddFixedPairBatch<4>(column_hist_words, bins + 4, g1, h1);
  } else {
    int64_t g[N], h[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
      g[j] = __ldg(fixed_g + idx[j]);
      h[j] = __ldg(fixed_h + idx[j]);
    }
    if constexpr (PREFETCH) {
#pragma unroll
      for (int j = 0; j < N; ++j) idx[j] = __ldg(next_src + j * next_step);
    }
    HistSharedAddFixedPairBatch<N>(column_hist_words, bins, g, h);
  }
}

// Batched multi-plane dense construct for non-quantized vector leaves:
//   blockIdx.x = feature partition
//   blockIdx.y = row tile
//   blockIdx.z = (plane - plane_start) * num_pairs + pair
// Plane 0 (GRAD_ONLY=false) accumulates (grad, hess); planes 1..T-1 (GRAD_ONLY=true)
// accumulate only grad in a half-size shared-memory histogram and flush only even slots.
template <typename BIN_TYPE, typename HIST_TYPE, bool IS_4BIT, bool GRAD_ONLY, bool PRESCALE>
__global__ void __launch_bounds__(std::is_same<HIST_TYPE, nq_fixed_t>::value ? (2 * NUM_THREADS_PER_BLOCK) : NUM_THREADS_PER_BLOCK)
ConstructHistogramDenseVectorBatchedKernel(
    const CUDAHybridPairDescriptor* __restrict__ pair_descs,
    const int num_pairs,
    const int plane_start,
    const int num_planes,
    const score_t* __restrict__ cuda_gradients,
    const score_t* __restrict__ cuda_hessians,
    const int64_t* __restrict__ cuda_fixed_planes,
    const int* __restrict__ fixed_scales,
    const BIN_TYPE* __restrict__ data,
    const uint32_t* __restrict__ column_hist_offsets,
    const uint32_t* __restrict__ column_hist_offsets_full,
    const int* __restrict__ feature_partition_column_index_offsets,
    const int* __restrict__ packed_partition_byte_offsets,
    const int8_t* __restrict__ is_feature_used_bytree,
    const data_size_t num_data,
    const data_size_t min_data_in_leaf,
    const double min_sum_hessian_in_leaf,
    const uint8_t* __restrict__ bin_used) {
  constexpr bool kFixed = std::is_same<HIST_TYPE, nq_fixed_t>::value;
  constexpr bool kPrescale = kFixed && PRESCALE;
  extern __shared__ __align__(16) unsigned char hist_dyn_smem[];
  HIST_TYPE* shared_hist = reinterpret_cast<HIST_TYPE*>(hist_dyn_smem);

  const int item = static_cast<int>(blockIdx.z);
  const int plane = plane_start + item / num_pairs;
  const int pair = item - (plane - plane_start) * num_pairs;
  const CUDAHybridPairDescriptor* desc = pair_descs + static_cast<size_t>(plane) * static_cast<size_t>(num_pairs) + pair;
  if (HybridPairConstructSkipped(desc, min_data_in_leaf, min_sum_hessian_in_leaf)) {
    return;
  }

  const CUDALeafSplitsStruct* smaller_leaf_splits = desc->smaller_struct;
  const data_size_t num_data_in_smaller_leaf = smaller_leaf_splits->num_data_in_leaf;
  const int dim_y = static_cast<int>(gridDim.y * blockDim.y);
  const data_size_t num_data_per_thread = (num_data_in_smaller_leaf + dim_y - 1) / dim_y;
  const data_size_t block_start = (static_cast<size_t>(blockIdx.y) * blockDim.y) * num_data_per_thread;
  if (block_start >= num_data_in_smaller_leaf) {
    return;
  }

  const data_size_t* data_indices_ref = smaller_leaf_splits->data_indices_in_leaf;
  const unsigned int num_threads_per_block = blockDim.x * blockDim.y;
  const int partition_column_start = feature_partition_column_index_offsets[blockIdx.x];
  const int partition_column_end = feature_partition_column_index_offsets[blockIdx.x + 1];
  const int num_columns_in_partition = partition_column_end - partition_column_start;
  int row_stride = num_columns_in_partition;
  const BIN_TYPE* data_ptr = data + (IS_4BIT
      ? PackedPartitionRows(packed_partition_byte_offsets, blockIdx.x, num_data, &row_stride)
      : static_cast<size_t>(partition_column_start) * static_cast<size_t>(num_data));
  const uint32_t partition_hist_start = column_hist_offsets_full[blockIdx.x];
  const uint32_t partition_hist_end = column_hist_offsets_full[blockIdx.x + 1];
  const uint32_t num_bins_in_partition = partition_hist_end - partition_hist_start;
  const uint32_t num_items_in_partition = GRAD_ONLY ? num_bins_in_partition : (num_bins_in_partition << 1);
  const unsigned int thread_idx = threadIdx.x + threadIdx.y * blockDim.x;

  for (unsigned int i = thread_idx; i < num_items_in_partition; i += num_threads_per_block) {
    const uint32_t b = GRAD_ONLY ? i : (i >> 1);
    if (bin_used == nullptr || bin_used[partition_hist_start + b]) {
      shared_hist[i] = static_cast<HIST_TYPE>(0);
    }
  }
  __syncthreads();

  const data_size_t* data_indices_ref_this_block = data_indices_ref + block_start;
  const data_size_t block_num_data = max(
      0, min(num_data_in_smaller_leaf - block_start, num_data_per_thread * static_cast<data_size_t>(blockDim.y)));
  const int column_index = static_cast<int>(threadIdx.x) + partition_column_start;
  const bool feat_used = (threadIdx.x < static_cast<unsigned int>(num_columns_in_partition)) &&
      (is_feature_used_bytree == nullptr || is_feature_used_bytree[column_index]);

  const size_t plane_row_offset = static_cast<size_t>(plane) * static_cast<size_t>(num_data);
  if (feat_used) {
    const uint32_t col_bin_offset = column_hist_offsets[column_index];
    if constexpr (kPrescale) {
      const data_size_t by = static_cast<data_size_t>(blockDim.y);
      const data_size_t num_iteration_total = (block_num_data + by - 1) / by;
      const data_size_t remainder = block_num_data % by;
      const data_size_t num_iteration_this =
          remainder == 0 ? num_iteration_total
                         : num_iteration_total -
                               static_cast<data_size_t>(static_cast<data_size_t>(threadIdx.y) >= remainder);
      data_size_t inner_data_index = static_cast<data_size_t>(threadIdx.y);
      const int64_t* fixed_g = cuda_fixed_planes + plane_row_offset;
      if constexpr (GRAD_ONLY) {
        uint32_t* column_words = reinterpret_cast<uint32_t*>(shared_hist + col_bin_offset);
        data_size_t i = 0;
        if (i + 8 <= num_iteration_this) {
          data_size_t idx[8];
#pragma unroll
          for (int j = 0; j < 8; ++j) idx[j] = __ldg(data_indices_ref_this_block + inner_data_index + j * by);
          for (; i + 8 <= num_iteration_this; i += 8) {
            const bool has_next = i + 16 <= num_iteration_this;
            const data_size_t* next_src = data_indices_ref_this_block + inner_data_index + (has_next ? 8 * by : 0);
            ConstructNonquantFixedGradOnlyRowBatch<8, true, IS_4BIT>(
                idx, fixed_g, data_ptr, row_stride, column_words, next_src, has_next ? by : 0);
            inner_data_index += 8 * by;
          }
        }
        if (i + 4 <= num_iteration_this) {
          data_size_t idx[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) idx[j] = __ldg(data_indices_ref_this_block + inner_data_index + j * by);
          ConstructNonquantFixedGradOnlyRowBatch<4, false, IS_4BIT>(
              idx, fixed_g, data_ptr, row_stride, column_words);
          inner_data_index += 4 * by;
          i += 4;
        }
        for (; i < num_iteration_this; ++i) {
          data_size_t idx[1] = {__ldg(data_indices_ref_this_block + inner_data_index)};
          ConstructNonquantFixedGradOnlyRowBatch<1, false, IS_4BIT>(
              idx, fixed_g, data_ptr, row_stride, column_words);
          inner_data_index += by;
        }
      } else {
        const int64_t* fixed_h = cuda_fixed_planes + static_cast<size_t>(num_planes) * static_cast<size_t>(num_data);
        uint32_t* column_words = reinterpret_cast<uint32_t*>(shared_hist + (col_bin_offset << 1));
        data_size_t i = 0;
        if (i + 8 <= num_iteration_this) {
          data_size_t idx[8];
#pragma unroll
          for (int j = 0; j < 8; ++j) idx[j] = __ldg(data_indices_ref_this_block + inner_data_index + j * by);
          for (; i + 8 <= num_iteration_this; i += 8) {
            const bool has_next = i + 16 <= num_iteration_this;
            const data_size_t* next_src = data_indices_ref_this_block + inner_data_index + (has_next ? 8 * by : 0);
            ConstructNonquantFixedPairRowBatch<8, true, IS_4BIT>(
                idx, fixed_g, fixed_h, data_ptr, row_stride, column_words, next_src, has_next ? by : 0);
            inner_data_index += 8 * by;
          }
        }
        if (i + 4 <= num_iteration_this) {
          data_size_t idx[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) idx[j] = __ldg(data_indices_ref_this_block + inner_data_index + j * by);
          ConstructNonquantFixedPairRowBatch<4, false, IS_4BIT>(
              idx, fixed_g, fixed_h, data_ptr, row_stride, column_words);
          inner_data_index += 4 * by;
          i += 4;
        }
        for (; i < num_iteration_this; ++i) {
          data_size_t idx[1] = {__ldg(data_indices_ref_this_block + inner_data_index)};
          ConstructNonquantFixedPairRowBatch<1, false, IS_4BIT>(
              idx, fixed_g, fixed_h, data_ptr, row_stride, column_words);
          inner_data_index += by;
        }
      }
    } else if constexpr (kFixed) {
      const score_t* grad_ptr = cuda_gradients + plane_row_offset;
      const int scale_g = fixed_scales[plane];
      const int scale_h = GRAD_ONLY ? 0 : fixed_scales[num_planes];
      HIST_TYPE* shared_hist_ptr = GRAD_ONLY ? (shared_hist + col_bin_offset) : (shared_hist + (col_bin_offset << 1));
      for (data_size_t inner = static_cast<data_size_t>(threadIdx.y); inner < block_num_data; inner += blockDim.y) {
        const data_size_t idx = __ldg(data_indices_ref_this_block + inner);
        const uint32_t bin = ReadDenseBin<IS_4BIT>(data_ptr + static_cast<size_t>(idx) * row_stride, threadIdx.x);
        const nq_fixed_t g_add = static_cast<nq_fixed_t>(NonquantFixedAddend(static_cast<float>(__ldg(grad_ptr + idx)), scale_g));
        if constexpr (GRAD_ONLY) {
          HistSharedAddFixed<true>(shared_hist_ptr + bin, g_add);
        } else {
          const nq_fixed_t h_add = static_cast<nq_fixed_t>(NonquantFixedAddend(static_cast<float>(__ldg(cuda_hessians + idx)), scale_h));
          HistSharedAddFixed<true>(shared_hist_ptr + (bin << 1), g_add);
          HistSharedAddFixed<true>(shared_hist_ptr + (bin << 1) + 1, h_add);
        }
      }
    } else {
      // float (hist_fp32)
      const score_t* grad_ptr = cuda_gradients + plane_row_offset;
      HIST_TYPE* shared_hist_ptr = GRAD_ONLY ? (shared_hist + col_bin_offset) : (shared_hist + (col_bin_offset << 1));
      for (data_size_t inner = static_cast<data_size_t>(threadIdx.y); inner < block_num_data; inner += blockDim.y) {
        const data_size_t idx = __ldg(data_indices_ref_this_block + inner);
        const uint32_t bin = ReadDenseBin<IS_4BIT>(data_ptr + static_cast<size_t>(idx) * row_stride, threadIdx.x);
        const float g_val = static_cast<float>(__ldg(grad_ptr + idx));
        if constexpr (GRAD_ONLY) {
          atomicAdd_block(shared_hist_ptr + bin, g_val);
        } else {
          const float h_val = static_cast<float>(__ldg(cuda_hessians + idx));
          atomicAdd_block(shared_hist_ptr + (bin << 1), g_val);
          atomicAdd_block(shared_hist_ptr + (bin << 1) + 1, h_val);
        }
      }
    }
  }
  __syncthreads();

  if constexpr (kFixed) {
    hist_t* hist_ptr = smaller_leaf_splits->hist_in_leaf + (partition_hist_start << 1);
    if constexpr (GRAD_ONLY) {
      for (unsigned int b = thread_idx; b < num_bins_in_partition; b += num_threads_per_block) {
        if (bin_used == nullptr || bin_used[partition_hist_start + b]) {
          const nq_fixed_t v = shared_hist[b];
          if (v != 0) {
            atomicAdd(reinterpret_cast<nq_fixed_t*>(hist_ptr + (b << 1)), v);
          }
        }
      }
    } else {
      for (unsigned int i = thread_idx; i < num_items_in_partition; i += num_threads_per_block) {
        if (bin_used == nullptr || bin_used[partition_hist_start + (i >> 1)]) {
          const nq_fixed_t v = shared_hist[i];
          if (v != 0) {
            atomicAdd(reinterpret_cast<nq_fixed_t*>(hist_ptr + i), v);
          }
        }
      }
    }
  } else {
    float* hist_ptr32 = reinterpret_cast<float*>(smaller_leaf_splits->hist_in_leaf) + (partition_hist_start << 1);
    if constexpr (GRAD_ONLY) {
      for (unsigned int b = thread_idx; b < num_bins_in_partition; b += num_threads_per_block) {
        if (bin_used == nullptr || bin_used[partition_hist_start + b]) {
          const float v = shared_hist[b];
          if (v != 0.0f) {
            atomicAdd(hist_ptr32 + (b << 1), v);
          }
        }
      }
    } else {
      for (unsigned int i = thread_idx; i < num_items_in_partition; i += num_threads_per_block) {
        if (bin_used == nullptr || bin_used[partition_hist_start + (i >> 1)]) {
          const float v = shared_hist[i];
          if (v != 0.0f) {
            atomicAdd(hist_ptr32 + i, v);
          }
        }
      }
    }
  }
}

__global__ void ConvertFixedHistVectorBatchedKernel(
    const CUDAHybridPairDescriptor* __restrict__ pair_descs,
    const int num_pairs,
    const int plane_start,
    const int num_planes,
    const int num_total_bin,
    const double* __restrict__ inv_scales,
    const uint8_t* __restrict__ bin_used,
    const data_size_t min_data_in_leaf,
    const double min_sum_hessian_in_leaf) {
  const int item = static_cast<int>(blockIdx.y);
  const int plane = plane_start + item / num_pairs;
  const int pair = item - (plane - plane_start) * num_pairs;
  const CUDAHybridPairDescriptor* desc = pair_descs + static_cast<size_t>(plane) * static_cast<size_t>(num_pairs) + pair;
  if (HybridPairConstructSkipped(desc, min_data_in_leaf, min_sum_hessian_in_leaf)) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x);
  hist_t* hist = desc->smaller_struct->hist_in_leaf;
  if (plane == 0) {
    const int num_items = 2 * num_total_bin;
    if (tid >= num_items || (bin_used != nullptr && !bin_used[tid >> 1])) {
      return;
    }
    const int64_t word = reinterpret_cast<const int64_t*>(hist)[tid];
    const double s = (tid & 1) ? inv_scales[num_planes] : inv_scales[0];
    hist[tid] = static_cast<hist_t>(word) * s;
  } else {
    if (tid >= num_total_bin || (bin_used != nullptr && !bin_used[tid])) {
      return;
    }
    const int idx = tid << 1;
    const int64_t word = reinterpret_cast<const int64_t*>(hist)[idx];
    hist[idx] = static_cast<hist_t>(word) * inv_scales[plane];
  }
}

}  // namespace

size_t CUDAHistogramConstructor::NqVecBatchedSmem(const void* kernel, const size_t elem_bytes, const bool grad_only) {
  if (nq_max_partition_bins_ == 0) {
    const std::vector<uint32_t>& offsets = cuda_row_data_->host_partition_hist_offsets();
    uint32_t max_bins = 1;
    for (size_t p = 1; p < offsets.size(); ++p) {
      max_bins = std::max(max_bins, offsets[p] - offsets[p - 1]);
    }
    nq_max_partition_bins_ = max_bins;
  }
  const size_t multiplier = grad_only ? 1u : 2u;
  const size_t smem_bytes =
      ((static_cast<size_t>(nq_max_partition_bins_) * multiplier * elem_bytes) + 15) & ~static_cast<size_t>(15);
  if (smem_bytes > 48 * 1024) {
    bool already_set = false;
    for (const auto& entry : nq_smem_set_) {
      if (entry.first == kernel && entry.second >= smem_bytes) {
        already_set = true;
        break;
      }
    }
    if (!already_set) {
      CUDASUCCESS_OR_FATAL(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                static_cast<int>(smem_bytes)));
      nq_smem_set_.emplace_back(kernel, smem_bytes);
    }
  }
  return smem_bytes;
}

void CUDAHistogramConstructor::PrepareNonquantFixedVector(
    const score_t* gradients,
    const score_t* hessians,
    const data_size_t* used_indices,
    const data_size_t num_used,
    cudaStream_t stream) {
  nq_vec_fixed_valid_ = false;
  nq_vec_prescale_valid_ = false;
  if (use_quantized_grad_ || num_hist_planes_ <= 1 || hist_fp32_ || !nq_fixed_supported_ ||
      gradients == nullptr || hessians == nullptr || num_data_ <= 0) {
    return;
  }
  const int T = num_hist_planes_;
  const size_t scale_count = static_cast<size_t>(T + 1);
  if (nq_vec_absmax_bits_.Size() < scale_count) {
    nq_vec_absmax_bits_.Resize(scale_count);
    nq_vec_scale_.Resize(scale_count);
    nq_vec_inv_scale_.Resize(scale_count);
  }
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(nq_vec_absmax_bits_.RawData(), 0,
                                       scale_count * sizeof(uint32_t), stream));
  const data_size_t effective_n = (used_indices != nullptr) ? num_used : num_data_;
  int lg_n = 0;
  while (lg_n < 62 && (static_cast<int64_t>(1) << lg_n) < static_cast<int64_t>(std::max<data_size_t>(effective_n, 1))) {
    ++lg_n;
  }
  constexpr int kThreads = 256;
  if (effective_n > 0) {
    const int blocks_x = static_cast<int>(
        std::min<int64_t>(1024, (static_cast<int64_t>(effective_n) + kThreads - 1) / kThreads));
    if (used_indices != nullptr) {
      NonquantFixedAbsMaxVectorKernel<true>
          <<<dim3(std::max(blocks_x, 1), static_cast<unsigned int>(T)), kThreads, 0, stream>>>(
              gradients, hessians, used_indices, effective_n, num_data_, T, nq_vec_absmax_bits_.RawData());
    } else {
      NonquantFixedAbsMaxVectorKernel<false>
          <<<dim3(std::max(blocks_x, 1), static_cast<unsigned int>(T)), kThreads, 0, stream>>>(
              gradients, hessians, nullptr, effective_n, num_data_, T, nq_vec_absmax_bits_.RawData());
    }
  }
  const int scale_blocks = (static_cast<int>(scale_count) + 31) / 32;
  NonquantFixedScaleVectorKernel<<<scale_blocks, 32, 0, stream>>>(
      nq_vec_absmax_bits_.RawDataReadOnly(), static_cast<int>(scale_count), lg_n,
      nq_vec_scale_.RawData(), nq_vec_inv_scale_.RawData());
  nq_vec_fixed_valid_ = true;

  if (FalcataPlan::Get().nonquant_fixed_prescale && effective_n > 0) {
    const size_t total_elems = scale_count * static_cast<size_t>(num_data_);
    // Cap prescale buffer at 256 MiB to avoid inflating VRAM on huge multi-target shapes;
    // falls back cleanly to on-the-fly fixed-point scaling if above cap or OOM.
    constexpr size_t kMaxPrescaleBytes = static_cast<size_t>(256) << 20;
    if (total_elems <= kMaxPrescaleBytes / sizeof(int64_t)) {
      bool ok = true;
      if (cuda_nq_vec_fixed_g_.Size() < total_elems) {
        ok = cuda_nq_vec_fixed_g_.TryResizeDiscard(total_elems);
      }
      if (ok) {
        const int p_blocks = static_cast<int>(
            std::min<int64_t>(65535, (static_cast<int64_t>(effective_n) + kThreads - 1) / kThreads));
        if (used_indices != nullptr) {
          PrescaleNonquantFixedVectorKernel<true>
              <<<dim3(std::max(p_blocks, 1), static_cast<unsigned int>(scale_count)), kThreads, 0, stream>>>(
                  gradients, hessians, used_indices, nq_vec_scale_.RawDataReadOnly(),
                  effective_n, num_data_, T, cuda_nq_vec_fixed_g_.RawData());
        } else {
          PrescaleNonquantFixedVectorKernel<false>
              <<<dim3(std::max(p_blocks, 1), static_cast<unsigned int>(scale_count)), kThreads, 0, stream>>>(
                  gradients, hessians, nullptr, nq_vec_scale_.RawDataReadOnly(),
                  effective_n, num_data_, T, cuda_nq_vec_fixed_g_.RawData());
        }
        nq_vec_prescale_valid_ = true;
      }
    } else if (cuda_nq_vec_fixed_g_.Size() > 0) {
      cuda_nq_vec_fixed_g_.Clear();
    }
  } else if (cuda_nq_vec_fixed_g_.Size() > 0) {
    cuda_nq_vec_fixed_g_.Clear();
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void CUDAHistogramConstructor::ConstructHistogramsForLevelVector(
    const CUDAHybridPairDescriptor* pair_descs,
    const int num_pairs,
    const int num_planes,
    const data_size_t max_num_data_in_smaller_leaf,
    const score_t* gradients,
    const score_t* hessians,
    const data_size_t* root_used_indices,
    const data_size_t root_num_data) {
  if (num_pairs <= 0 || num_planes <= 0) {
    return;
  }
  if (max_num_data_in_smaller_leaf <= 0) {
    CUDASUCCESS_OR_FATAL(cudaEventRecord(subtract_done_events_[0], cuda_stream_));
    return;
  }
  if (colmajor_direct_ && !use_compact_view_) {
    EnsureFullView("the batched vector construct");
  }
  const bool use_fixed = !hist_fp32_;
  if (use_fixed && !nq_vec_fixed_valid_) {
    PrepareNonquantFixedVector(gradients, hessians, root_used_indices, root_num_data, cuda_stream_);
  }
  CHECK(!use_fixed || nq_vec_fixed_valid_);

  const int grid_dim_x = cuda_row_data_->num_feature_partitions();
  const int cols = use_compact_view_ ? std::max(1, max_num_compact_cols_per_partition_)
                                     : cuda_row_data_->max_num_column_per_partition();
  CHECK_LE(cols, NUM_THREADS_PER_BLOCK);
  const int block_dim_x = std::max(1, cols);
  const bool is_4bit = use_compact_view_ ? compact_is_4bit_ : cuda_row_data_->is_4bit_packed();

  const uint8_t* bin_used = any_feature_unused_bytree_ ? cuda_bin_used_bytree_.RawDataReadOnly() : nullptr;
  const int8_t* feat_used_arg = use_compact_view_ ? nullptr : column_used_bytree_device();
  const uint32_t* col_off = use_compact_view_ ? compact_column_hist_offsets_.RawData()
                                              : cuda_row_data_->cuda_column_hist_offsets();
  const int* part_col_off = use_compact_view_ ? compact_feature_partition_column_index_offsets_.RawData()
                                              : cuda_row_data_->cuda_feature_partition_column_index_offsets();
  const int* packed_off = use_compact_view_
      ? (compact_is_4bit_ ? compact_packed_partition_byte_offsets_.RawData() : nullptr)
      : (is_4bit ? cuda_row_data_->cuda_packed_partition_byte_offsets() : nullptr);

  auto launch_range = [&](auto bin_tag, auto hist_tag, auto is4_tag, auto grad_only_tag, auto prescale_tag,
                          const int plane_start, const int chunk_planes) {
    using BIN_TYPE = decltype(bin_tag);
    using HIST_TYPE = decltype(hist_tag);
    constexpr bool kIs4 = decltype(is4_tag)::value;
    constexpr bool kGradOnly = decltype(grad_only_tag)::value;
    constexpr bool kPrescale = decltype(prescale_tag)::value;
    auto kernel = &ConstructHistogramDenseVectorBatchedKernel<BIN_TYPE, HIST_TYPE, kIs4, kGradOnly, kPrescale>;
    const size_t smem_bytes = NqVecBatchedSmem(reinterpret_cast<const void*>(kernel), sizeof(HIST_TYPE), kGradOnly);
    const int threads_budget = (std::is_same<HIST_TYPE, nq_fixed_t>::value && smem_bytes > 48 * 1024)
        ? 2 * NUM_THREADS_PER_BLOCK
        : NUM_THREADS_PER_BLOCK;
    const int block_dim_y = std::max(1, threads_budget / block_dim_x);
    const int total_z = num_pairs * chunk_planes;
    const int grid_dim_y = std::max(1, std::min(65535, HybridBatchedConstructGridDimYQuant(
        max_num_data_in_smaller_leaf, total_z, block_dim_y, min_grid_dim_y_,
        BatchConstructMinRowsPerThread(), BatchConstructSaturationFloor(), 0)));
    const dim3 grid_dim(static_cast<unsigned int>(grid_dim_x),
                        static_cast<unsigned int>(grid_dim_y),
                        static_cast<unsigned int>(total_z));
    const dim3 block_dim(static_cast<unsigned int>(block_dim_x), static_cast<unsigned int>(block_dim_y));
    const BIN_TYPE* data_arg = nullptr;
    if constexpr (std::is_same<BIN_TYPE, uint8_t>::value) {
      data_arg = use_compact_view_ ? reinterpret_cast<const BIN_TYPE*>(NibbleViewData()) : RowMajorBin<BIN_TYPE>();
    } else {
      data_arg = RowMajorBin<BIN_TYPE>();
    }
    kernel<<<grid_dim, block_dim, smem_bytes, cuda_stream_>>>(
        pair_descs, num_pairs, plane_start, num_planes,
        gradients, hessians,
        kPrescale ? cuda_nq_vec_fixed_g_.RawDataReadOnly() : nullptr,
        std::is_same<HIST_TYPE, nq_fixed_t>::value ? nq_vec_scale_.RawDataReadOnly() : nullptr,
        data_arg, col_off, cuda_row_data_->cuda_partition_hist_offsets(),
        part_col_off, packed_off, feat_used_arg,
        num_data_, static_cast<data_size_t>(min_data_in_leaf_), min_sum_hessian_in_leaf_,
        bin_used);
  };

  auto dispatch_hist = [&](auto bin_tag, auto is4_tag, const int plane_start, const int chunk_planes,
                           const bool grad_only) {
    if (use_fixed) {
      if (nq_vec_prescale_valid_) {
        if (grad_only) {
          launch_range(bin_tag, nq_fixed_t{}, is4_tag, std::true_type{}, std::true_type{}, plane_start, chunk_planes);
        } else {
          launch_range(bin_tag, nq_fixed_t{}, is4_tag, std::false_type{}, std::true_type{}, plane_start, chunk_planes);
        }
      } else {
        if (grad_only) {
          launch_range(bin_tag, nq_fixed_t{}, is4_tag, std::true_type{}, std::false_type{}, plane_start, chunk_planes);
        } else {
          launch_range(bin_tag, nq_fixed_t{}, is4_tag, std::false_type{}, std::false_type{}, plane_start, chunk_planes);
        }
      }
    } else {
      if (grad_only) {
        launch_range(bin_tag, float{}, is4_tag, std::true_type{}, std::false_type{}, plane_start, chunk_planes);
      } else {
        launch_range(bin_tag, float{}, is4_tag, std::false_type{}, std::false_type{}, plane_start, chunk_planes);
      }
    }
  };

  auto dispatch_planes = [&](const int plane_start, const int chunk_planes, const bool grad_only) {
    const int bit_type = use_compact_view_ ? 8 : cuda_row_data_->bit_type();
    if (bit_type == 8) {
      if (is_4bit) {
        dispatch_hist(uint8_t{}, std::true_type{}, plane_start, chunk_planes, grad_only);
      } else {
        dispatch_hist(uint8_t{}, std::false_type{}, plane_start, chunk_planes, grad_only);
      }
    } else if (bit_type == 16) {
      dispatch_hist(uint16_t{}, std::false_type{}, plane_start, chunk_planes, grad_only);
    } else if (bit_type == 32) {
      dispatch_hist(uint32_t{}, std::false_type{}, plane_start, chunk_planes, grad_only);
    } else {
      Log::Fatal("Unknown bit_type = %d in ConstructHistogramsForLevelVector", bit_type);
    }
  };

  // 1. Construct plane 0 (grad + hess), then chunk planes 1..T-1 (grad-only) within CUDA gridDim.z <= 65535.
  dispatch_planes(0, 1, /*grad_only=*/false);
  const int max_planes_per_launch = std::max(1, 65535 / num_pairs);
  for (int p = 1; p < num_planes; p += max_planes_per_launch) {
    const int chunk = std::min(num_planes - p, max_planes_per_launch);
    dispatch_planes(p, chunk, /*grad_only=*/true);
  }

  // 2. For fixed-point FP64, convert int64 sums in-place to double across all (pair, plane) items.
  if (use_fixed) {
    constexpr int kThreads = 256;
    const int blocks_x = (2 * num_total_bin_ + kThreads - 1) / kThreads;
    for (int p = 0; p < num_planes; p += max_planes_per_launch) {
      const int chunk = std::min(num_planes - p, max_planes_per_launch);
      ConvertFixedHistVectorBatchedKernel<<<dim3(static_cast<unsigned int>(blocks_x),
                                                 static_cast<unsigned int>(num_pairs * chunk)),
                                            kThreads, 0, cuda_stream_>>>(
          pair_descs, num_pairs, p, num_planes, num_total_bin_,
          nq_vec_inv_scale_.RawDataReadOnly(), bin_used,
          static_cast<data_size_t>(min_data_in_leaf_), min_sum_hessian_in_leaf_);
    }
  }

  // 3. Fused MFB fix + parent-minus-smaller subtract across all (pair, plane) items.
  for (int p = 0; p < num_planes; p += max_planes_per_launch) {
    const int chunk = std::min(num_planes - p, max_planes_per_launch);
    SubtractHistogramsForLevel(pair_descs + static_cast<size_t>(p) * static_cast<size_t>(num_pairs),
                               num_pairs * chunk, /*any_pair_needs_bit_change_copy=*/false);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

}  // namespace Falcata

#endif  // USE_CUDA
