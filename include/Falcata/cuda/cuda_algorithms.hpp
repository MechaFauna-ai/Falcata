/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 * Modifications Copyright(C) 2023 Advanced Micro Devices, Inc. All rights reserved.
 */

#ifndef FALCATA_INCLUDE_FALCATA_CUDA_CUDA_ALGORITHMS_HPP_
#define FALCATA_INCLUDE_FALCATA_CUDA_CUDA_ALGORITHMS_HPP_

#ifdef USE_CUDA

#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>

#include <Falcata/bin.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#define GLOBAL_PREFIX_SUM_BLOCK_SIZE (1024)
#define BITONIC_SORT_NUM_ELEMENTS (1024)
#define BITONIC_SORT_DEPTH (11)
#define BITONIC_SORT_QUERY_ITEM_BLOCK_SIZE (10)

namespace Falcata {

template <typename T>
__device__ __forceinline__ T ShufflePrefixSum(T value, T* shared_mem_buffer) {
  const uint32_t mask = 0xffffffff;
  const uint32_t warpLane = threadIdx.x % warpSize;
  const uint32_t warpID = threadIdx.x / warpSize;
  const uint32_t num_warp = blockDim.x / warpSize;
  // A previous Shuffle*Sum call on the same scratch ends with late readers of
  // shared_mem_buffer[warpID - 1]; this call's first scratch write must not
  // overtake them. The barrier is legal because every call site is
  // block-uniform (the mid-function barriers already require that).
  __syncthreads();
  for (uint32_t offset = 1; offset < warpSize; offset <<= 1) {
    const T other_value = __shfl_up_sync(mask, value, offset);
    if (warpLane >= offset) {
      value += other_value;
    }
  }
  if (warpLane == warpSize - 1) {
    shared_mem_buffer[warpID] = value;
  }
  __syncthreads();
  if (warpID == 0) {
    T warp_sum = (warpLane < num_warp ? shared_mem_buffer[warpLane] : 0);
    for (uint32_t offset = 1; offset < warpSize; offset <<= 1) {
      const T other_warp_sum = __shfl_up_sync(mask, warp_sum, offset);
      if (warpLane >= offset) {
        warp_sum += other_warp_sum;
      }
    }
    shared_mem_buffer[warpLane] = warp_sum;
  }
  __syncthreads();
  const T warp_base = warpID == 0 ? 0 : shared_mem_buffer[warpID - 1];
  return warp_base + value;
}

template <typename T>
__device__ __forceinline__ T ShufflePrefixSumExclusive(T value, T* shared_mem_buffer) {
  const uint32_t mask = 0xffffffff;
  const uint32_t warpLane = threadIdx.x % warpSize;
  const uint32_t warpID = threadIdx.x / warpSize;
  const uint32_t num_warp = blockDim.x / warpSize;
  // see ShufflePrefixSum: late readers of a previous call's scratch must finish before this call's first write
  __syncthreads();
  for (uint32_t offset = 1; offset < warpSize; offset <<= 1) {
    const T other_value = __shfl_up_sync(mask, value, offset);
    if (warpLane >= offset) {
      value += other_value;
    }
  }
  if (warpLane == warpSize - 1) {
    shared_mem_buffer[warpID] = value;
  }
  __syncthreads();
  if (warpID == 0) {
    T warp_sum = (warpLane < num_warp ? shared_mem_buffer[warpLane] : 0);
    for (uint32_t offset = 1; offset < warpSize; offset <<= 1) {
      const T other_warp_sum = __shfl_up_sync(mask, warp_sum, offset);
      if (warpLane >= offset) {
        warp_sum += other_warp_sum;
      }
    }
    shared_mem_buffer[warpLane] = warp_sum;
  }
  __syncthreads();
  const T warp_base = warpID == 0 ? 0 : shared_mem_buffer[warpID - 1];
  const T inclusive_result = warp_base + value;
  // every warp has read its base before any warp overwrites its slot with the hand-off below: warp w + 1 reads
  // slot w, which warp w rewrites, and for floating types the two values can differ in the last bits
  __syncthreads();
  // Hand-off of each warp's total to the next warp's lane 0. The buffer must be
  // indexed by warpID: for a last-lane thread warpLane is always warpSize-1, so
  // indexing by warpLane made every warp overwrite one slot, and lane 0's read
  // at warpLane-1 underflowed to an out-of-bounds shared address.
  if (warpLane == warpSize - 1) {
    shared_mem_buffer[warpID] = inclusive_result;
  }
  __syncthreads();
  T exclusive_result = __shfl_up_sync(mask, inclusive_result, 1);
  if (threadIdx.x == 0) {
    exclusive_result = 0;
  } else if (warpLane == 0) {
    exclusive_result = shared_mem_buffer[warpID - 1];
  }
  return exclusive_result;
}

template <typename T>
void ShufflePrefixSumGlobal(T* values, size_t len, T* block_prefix_sum_buffer);

template <typename VAL_T, typename REDUCE_T, typename INDEX_T>
void GlobalInclusiveArgPrefixSum(const INDEX_T* sorted_indices, const VAL_T* in_values, REDUCE_T* out_values, REDUCE_T* block_buffer, size_t n);

template <typename T>
__device__ __forceinline__ T ShuffleReduceSumWarp(T value, const data_size_t len) {
  if (len > 0) {
    const uint32_t mask = 0xffffffff;
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
      value += __shfl_down_sync(mask, value, offset);
    }
  }
  return value;
}

// reduce values from an 1-dimensional block (block size must be no greater than 1024)
template <typename T>
__device__ __forceinline__ T ShuffleReduceSum(T value, T* shared_mem_buffer, const size_t len) {
  const uint32_t warpLane = threadIdx.x % warpSize;
  const uint32_t warpID = threadIdx.x / warpSize;
  // See ShufflePrefixSum: late readers of the previous call must finish
  // before this call's first scratch write.
  __syncthreads();
  const data_size_t warp_len = min(static_cast<data_size_t>(warpSize), static_cast<data_size_t>(len) - static_cast<data_size_t>(warpID * warpSize));
  value = ShuffleReduceSumWarp<T>(value, warp_len);
  if (warpLane == 0) {
    shared_mem_buffer[warpID] = value;
  }
  __syncthreads();
  const data_size_t num_warp = static_cast<data_size_t>((len + warpSize - 1) / warpSize);
  if (warpID == 0) {
    value = (warpLane < num_warp ? shared_mem_buffer[warpLane] : 0);
    value = ShuffleReduceSumWarp<T>(value, num_warp);
  }
  return value;
}

template <typename T>
__device__ __forceinline__ T ShuffleReduceMaxWarp(T value, const data_size_t len) {
  if (len > 0) {
    const uint32_t mask = 0xffffffff;
    const data_size_t lane = static_cast<data_size_t>(threadIdx.x % warpSize);
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
      const T other_value = __shfl_down_sync(mask, value, offset);
      if (lane + offset < len) {
        // max() drops a NaN operand; `other_value > value` would keep a NaN and lose the larger values it meets.
        value = max(value, other_value);
      }
    }
  }
  return value;
}

// reduce values from an 1-dimensional block (block size must be no greater than 1024)
template <typename T>
__device__ __forceinline__ T ShuffleReduceMax(T value, T* shared_mem_buffer, const size_t len) {
  const uint32_t warpLane = threadIdx.x % warpSize;
  const uint32_t warpID = threadIdx.x / warpSize;
  // As in ShuffleReduceSum: warp 0 of the previous call may still be reading
  // the scratch slots this call's first writes overwrite.
  __syncthreads();
  const data_size_t warp_len = min(static_cast<data_size_t>(warpSize), static_cast<data_size_t>(len) - static_cast<data_size_t>(warpID * warpSize));
  value = ShuffleReduceMaxWarp<T>(value, warp_len);
  if (warpLane == 0) {
    shared_mem_buffer[warpID] = value;
  }
  __syncthreads();
  const data_size_t num_warp = static_cast<data_size_t>((len + warpSize - 1) / warpSize);
  if (warpID == 0) {
    value = (warpLane < num_warp ? shared_mem_buffer[warpLane] : shared_mem_buffer[0]);
    value = ShuffleReduceMaxWarp<T>(value, num_warp);
  }
  return value;
}

// calculate prefix sum values within an 1-dimensional block in global memory, exclusively
template <typename T>
__device__ __forceinline__ void GlobalMemoryPrefixSum(T* array, const size_t len) {
  const size_t num_values_per_thread = (len + blockDim.x - 1) / blockDim.x;
  const size_t start = threadIdx.x * num_values_per_thread;
  const size_t end = min(start + num_values_per_thread, len);
  T thread_sum = 0;
  for (size_t index = start; index < end; ++index) {
    thread_sum += array[index];
  }
  __shared__ T shared_mem[WARPSIZE];
  const T thread_base = ShufflePrefixSumExclusive<T>(thread_sum, shared_mem);
  if (start < end) {
    array[start] += thread_base;
  }
  for (size_t index = start + 1; index < end; ++index) {
    array[index] += array[index - 1];
  }
  // Callers read the scanned array with a DIFFERENT thread->element mapping
  // (strided) than the contiguous per-thread chunks written above; without a
  // barrier they observe pre-scan values from other threads' chunks.
  __syncthreads();
}

// Every lane of the warp must call this (as for ShuffleReduceSumWarp/ShuffleReduceMaxWarp). The shuffles use the
// full mask: a mask of only the first len lanes, while all 32 lanes execute the shuffle, is undefined behaviour for
// the lanes outside it, and lanes inside it would read values from lanes outside it. Lane 0 returns the minimum over
// lanes [0, len): a value shuffled down from a lane at or past len is ignored.
template <typename T>
__device__ __forceinline__ T ShuffleReduceMinWarp(T value, const data_size_t len) {
  if (len > 0) {
    const uint32_t mask = 0xffffffff;
    const data_size_t lane = static_cast<data_size_t>(threadIdx.x % warpSize);
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
      const T other_value = __shfl_down_sync(mask, value, offset);
      if (lane + offset < len) {
        value = (other_value < value) ? other_value : value;
      }
    }
  }
  return value;
}

// reduce values from an 1-dimensional block (block size must be no greater than 1024)
template <typename T>
__device__ __forceinline__ T ShuffleReduceMin(T value, T* shared_mem_buffer, const size_t len) {
  const uint32_t warpLane = threadIdx.x % warpSize;
  const uint32_t warpID = threadIdx.x / warpSize;
  // As in ShuffleReduceSum: warp 0 of the previous call may still be reading
  // the scratch slots this call's first writes overwrite.
  __syncthreads();
  const data_size_t warp_len = min(static_cast<data_size_t>(warpSize), static_cast<data_size_t>(len) - static_cast<data_size_t>(warpID * warpSize));
  value = ShuffleReduceMinWarp<T>(value, warp_len);
  if (warpLane == 0) {
    shared_mem_buffer[warpID] = value;
  }
  __syncthreads();
  const data_size_t num_warp = static_cast<data_size_t>((len + warpSize - 1) / warpSize);
  if (warpID == 0) {
    value = (warpLane < num_warp ? shared_mem_buffer[warpLane] : shared_mem_buffer[0]);
    value = ShuffleReduceMinWarp<T>(value, num_warp);
  }
  return value;
}

template <typename VAL_T, typename REDUCE_T>
void ShuffleReduceMinGlobal(const VAL_T* values, size_t n, REDUCE_T* block_buffer);

// SelectMin compares as ShuffleReduceMinWarp does, NaN handling included. SelectMax ignores a NaN b but keeps a NaN a,
// unlike the max() of ShuffleReduceMaxWarp, which drops either: callers must not pass a NaN a to SelectMax.
template <typename T>
__device__ __forceinline__ T SelectMin(const T a, const T b) {
  return (b < a) ? b : a;
}

template <typename T>
__device__ __forceinline__ T SelectMax(const T a, const T b) {
  return (b > a) ? b : a;
}

// Block-wide min/max reduction over 1024 threads matching ReduceMinMaxKernel's exact
// warp-tree and cross-warp-tree operand order (ShuffleReduceMinWarp / ShuffleReduceMaxWarp).
__device__ __forceinline__ void ReduceBlockGradHessMinMax(
    score_t g_min, score_t g_max, score_t h_min, score_t h_max,
    score_t* s_gmin, score_t* s_gmax, score_t* s_hmin, score_t* s_hmax,
    score_t* out_gmin, score_t* out_gmax, score_t* out_hmin, score_t* out_hmax,
    const int block_slot) {
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t warp_id = threadIdx.x / warpSize;
  const data_size_t warp_len = min(static_cast<data_size_t>(warpSize),
                                   static_cast<data_size_t>(blockDim.x) - static_cast<data_size_t>(warp_id * warpSize));
  g_min = ShuffleReduceMinWarp<score_t>(g_min, warp_len);
  g_max = ShuffleReduceMaxWarp<score_t>(g_max, warp_len);
  h_min = ShuffleReduceMinWarp<score_t>(h_min, warp_len);
  h_max = ShuffleReduceMaxWarp<score_t>(h_max, warp_len);
  if (lane == 0) {
    s_gmin[warp_id] = g_min;
    s_gmax[warp_id] = g_max;
    s_hmin[warp_id] = h_min;
    s_hmax[warp_id] = h_max;
  }
  __syncthreads();
  const data_size_t num_warps = static_cast<data_size_t>((blockDim.x + warpSize - 1) / warpSize);
  if (warp_id == 0) {
    g_min = static_cast<data_size_t>(lane) < num_warps ? s_gmin[lane] : s_gmin[0];
    g_max = static_cast<data_size_t>(lane) < num_warps ? s_gmax[lane] : static_cast<score_t>(0);
    h_min = static_cast<data_size_t>(lane) < num_warps ? s_hmin[lane] : s_hmin[0];
    h_max = static_cast<data_size_t>(lane) < num_warps ? s_hmax[lane] : static_cast<score_t>(0);
    g_min = ShuffleReduceMinWarp<score_t>(g_min, num_warps);
    g_max = ShuffleReduceMaxWarp<score_t>(g_max, num_warps);
    h_min = ShuffleReduceMinWarp<score_t>(h_min, num_warps);
    h_max = ShuffleReduceMaxWarp<score_t>(h_max, num_warps);
    if (lane == 0) {
      out_gmin[block_slot] = g_min;
      out_gmax[block_slot] = g_max;
      out_hmin[block_slot] = h_min;
      out_hmax[block_slot] = h_max;
    }
  }
}

// Constant-hessian specialization of ReduceBlockGradHessMinMax: reduces gradients only and writes
// the known finite constant hessian (e.g. 1.0f) directly to both hessian block partials.
__device__ __forceinline__ void ReduceBlockGradMinMaxConstHess(
    score_t g_min, score_t g_max, const score_t const_h,
    score_t* s_gmin, score_t* s_gmax,
    score_t* out_gmin, score_t* out_gmax, score_t* out_hmin, score_t* out_hmax,
    const int block_slot) {
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t warp_id = threadIdx.x / warpSize;
  const data_size_t warp_len = min(static_cast<data_size_t>(warpSize),
                                   static_cast<data_size_t>(blockDim.x) - static_cast<data_size_t>(warp_id * warpSize));
  g_min = ShuffleReduceMinWarp<score_t>(g_min, warp_len);
  g_max = ShuffleReduceMaxWarp<score_t>(g_max, warp_len);
  if (lane == 0) {
    s_gmin[warp_id] = g_min;
    s_gmax[warp_id] = g_max;
  }
  __syncthreads();
  const data_size_t num_warps = static_cast<data_size_t>((blockDim.x + warpSize - 1) / warpSize);
  if (warp_id == 0) {
    g_min = static_cast<data_size_t>(lane) < num_warps ? s_gmin[lane] : s_gmin[0];
    g_max = static_cast<data_size_t>(lane) < num_warps ? s_gmax[lane] : static_cast<score_t>(0);
    g_min = ShuffleReduceMinWarp<score_t>(g_min, num_warps);
    g_max = ShuffleReduceMaxWarp<score_t>(g_max, num_warps);
    if (lane == 0) {
      out_gmin[block_slot] = g_min;
      out_gmax[block_slot] = g_max;
      out_hmin[block_slot] = const_h;
      out_hmax[block_slot] = const_h;
    }
  }
}

// Test IEEE-754 double bit pattern for NaN using integer ops only (no FP64 pipe).
__device__ __forceinline__ bool DoubleBitsIsNaN(const uint64_t bits) {
  return (bits & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL;
}

// Map a non-NaN IEEE-754 double bit pattern to an order-preserving uint64_t:
// larger double -> larger key; -0.0 and +0.0 map to the same key so `>` and `==`
// match IEEE-754 double comparisons bit-identically on all non-NaN values (including +-inf).
__device__ __forceinline__ uint64_t DoubleBitsToOrderedUint64(uint64_t bits) {
  bits = (bits << 1) == 0ULL ? 0ULL : bits;
  return (bits >> 63) ? ~bits : (bits | (1ULL << 63));
}

// Strict total-order keys for categorical bin sorting when ratios may be NaN or +-Inf
// (e.g. cat_smooth == 0 on empty bins, or extreme custom-objective gradients/hessians):
//   -Inf (0x000F...) < neg finite < +-0.0 (0x8000...) < pos finite < +Inf (0xFFF0...)
//   < kOrderedUint64NaN (0xFFF8...) < kOrderedUint64Invalid (0xFFFF...).
// On all finite non-NaN inputs, keys and comparisons match DoubleBitsToOrderedUint64
// bit-identically, while invalid/filtered/padding bins can never tie with +Inf or fail
// to swap past NaN inside bitonic sort.
constexpr uint64_t kOrderedUint64NaN = 0xfff8000000000000ULL;
constexpr uint64_t kOrderedUint64Invalid = 0xffffffffffffffffULL;

__device__ __forceinline__ uint64_t DoubleBitsToOrderedUint64WithNaN(uint64_t bits) {
  if (DoubleBitsIsNaN(bits)) {
    return kOrderedUint64NaN;
  }
  return DoubleBitsToOrderedUint64(bits);
}

template <typename KEY_T, typename INDEX_T, bool ASCENDING, bool STABLE = false>
__device__ __forceinline__ bool BitonicKeyValGreater(
    const KEY_T ka, const INDEX_T ia, const KEY_T kb, const INDEX_T ib) {
  return ka > kb || (STABLE && ka == kb && (ASCENDING ? ia > ib : ia < ib));
}

// Warp-shuffle + coalesced-SMEM key-value bitonic arg-sort for up to 1024 items
// (blockDim.x must be a multiple of warpSize and >= next_pow2(num_items)).
// Performs the exact same sequence of comparisons and swaps as BitonicArgSort_1024
// with the same ASCENDING / STABLE semantics, keeping all warp-local stages
// (half_segment_length < warpSize) in registers via __shfl_xor_sync without
// __syncthreads(), and swapping (key, index) directly in SMEM on cross-warp stages
// to avoid indirect scores[indices[...]] bank conflicts.
// On return, shared_indices[0 .. blockDim.x - 1] contains the sorted indices
// (visible to all threads after the trailing __syncthreads()).
template <typename KEY_T, typename INDEX_T, bool ASCENDING, bool STABLE = false>
__device__ __forceinline__ void BitonicArgSortKeyVal_1024(
    KEY_T my_key, INDEX_T my_idx, KEY_T* shared_keys, INDEX_T* shared_indices, const INDEX_T num_items) {
  static_assert(sizeof(INDEX_T) <= sizeof(int), "BitonicArgSortKeyVal_1024 index must fit in 32-bit shuffle");
  const unsigned int tid = threadIdx.x;
  unsigned int num_items_aligned = 1u;
  if (num_items > 1) {
    unsigned int ref = static_cast<unsigned int>(num_items - 1);
    while (ref > 0u) {
      ref >>= 1;
      num_items_aligned <<= 1;
    }
  }
  const bool active = tid < num_items_aligned;
  // Phase 1: all outer_seg <= warpSize (2, 4, 8, 16, 32) stay purely in registers.
  const unsigned int warp_outer_limit = num_items_aligned < static_cast<unsigned int>(warpSize)
      ? num_items_aligned : static_cast<unsigned int>(warpSize);
  for (unsigned int outer_seg = 2u; outer_seg <= warp_outer_limit; outer_seg <<= 1) {
    const bool ascending = ASCENDING ? ((tid & outer_seg) == 0u) : ((tid & outer_seg) != 0u);
    for (unsigned int stride = outer_seg >> 1; stride > 0u; stride >>= 1) {
      const KEY_T other_key = __shfl_xor_sync(0xffffffffu, my_key, static_cast<int>(stride));
      const INDEX_T other_idx = static_cast<INDEX_T>(
          __shfl_xor_sync(0xffffffffu, static_cast<int>(my_idx), static_cast<int>(stride)));
      if (active) {
        const bool is_lo = (tid & stride) == 0u;
        const KEY_T ka = is_lo ? my_key : other_key;
        const INDEX_T ia = is_lo ? my_idx : other_idx;
        const KEY_T kb = is_lo ? other_key : my_key;
        const INDEX_T ib = is_lo ? other_idx : my_idx;
        const bool need_swap = ascending
            ? BitonicKeyValGreater<KEY_T, INDEX_T, ASCENDING, STABLE>(ka, ia, kb, ib)
            : BitonicKeyValGreater<KEY_T, INDEX_T, ASCENDING, STABLE>(kb, ib, ka, ia);
        if (need_swap) {
          my_key = other_key;
          my_idx = other_idx;
        }
      }
    }
  }
  // Phase 2: outer_seg > warpSize (64, 128, ..., num_items_aligned):
  // cross-warp stages in SMEM, followed by warp-local merge stages in registers.
  for (unsigned int outer_seg = static_cast<unsigned int>(warpSize) << 1;
       outer_seg <= num_items_aligned; outer_seg <<= 1) {
    const bool ascending = ASCENDING ? ((tid & outer_seg) == 0u) : ((tid & outer_seg) != 0u);
    if (active) {
      shared_keys[tid] = my_key;
      shared_indices[tid] = my_idx;
    }
    __syncthreads();
    for (unsigned int stride = outer_seg >> 1; stride >= static_cast<unsigned int>(warpSize); stride >>= 1) {
      if (active && (tid & stride) == 0u) {
        const unsigned int partner = tid + stride;
        const KEY_T ka = shared_keys[tid];
        const INDEX_T ia = shared_indices[tid];
        const KEY_T kb = shared_keys[partner];
        const INDEX_T ib = shared_indices[partner];
        const bool need_swap = ascending
            ? BitonicKeyValGreater<KEY_T, INDEX_T, ASCENDING, STABLE>(ka, ia, kb, ib)
            : BitonicKeyValGreater<KEY_T, INDEX_T, ASCENDING, STABLE>(kb, ib, ka, ia);
        if (need_swap) {
          shared_keys[tid] = kb;
          shared_indices[tid] = ib;
          shared_keys[partner] = ka;
          shared_indices[partner] = ia;
        }
      }
      __syncthreads();
    }
    if (active) {
      my_key = shared_keys[tid];
      my_idx = shared_indices[tid];
    }
    for (unsigned int stride = static_cast<unsigned int>(warpSize) >> 1; stride > 0u; stride >>= 1) {
      const KEY_T other_key = __shfl_xor_sync(0xffffffffu, my_key, static_cast<int>(stride));
      const INDEX_T other_idx = static_cast<INDEX_T>(
          __shfl_xor_sync(0xffffffffu, static_cast<int>(my_idx), static_cast<int>(stride)));
      if (active) {
        const bool is_lo = (tid & stride) == 0u;
        const KEY_T ka = is_lo ? my_key : other_key;
        const INDEX_T ia = is_lo ? my_idx : other_idx;
        const KEY_T kb = is_lo ? other_key : my_key;
        const INDEX_T ib = is_lo ? other_idx : my_idx;
        const bool need_swap = ascending
            ? BitonicKeyValGreater<KEY_T, INDEX_T, ASCENDING, STABLE>(ka, ia, kb, ib)
            : BitonicKeyValGreater<KEY_T, INDEX_T, ASCENDING, STABLE>(kb, ib, ka, ia);
        if (need_swap) {
          my_key = other_key;
          my_idx = other_idx;
        }
      }
    }
  }
  shared_indices[tid] = my_idx;
  __syncthreads();
}

// Whether data index a precedes data index b in the total order the bitonic arg sorts build when STABLE: by value
// in the final direction (ASCENDING), ties by ascending data index -- the order std::stable_sort produces. Without
// STABLE it is the plain value comparison the sorts always used.
template <typename VAL_T, typename INDEX_T, bool ASCENDING, bool STABLE>
__device__ __forceinline__ bool BitonicArgSortGreater(const VAL_T* scores, const INDEX_T a, const INDEX_T b) {
  // "greater" in the order of a descending sort: a larger value, or (STABLE) an equal value at the data index the
  // final order puts first
  return scores[a] > scores[b] || (STABLE && scores[a] == scores[b] && (ASCENDING ? a > b : a < b));
}

// STABLE: break ties by ascending data index in the final order (see BitonicArgSortGreater), as std::stable_sort
// does. Off, tied values are never swapped, which keeps an all-tied input in place but is not a stable sort.
template <typename VAL_T, typename INDEX_T, bool ASCENDING, bool STABLE = false>
__device__ __forceinline__ void BitonicArgSort_1024(const VAL_T* scores, INDEX_T* indices, const INDEX_T num_items) {
  INDEX_T depth = 1;
  INDEX_T num_items_aligend = 1;
  INDEX_T num_items_ref = num_items - 1;
  while (num_items_ref > 0) {
    num_items_ref >>= 1;
    num_items_aligend <<= 1;
    ++depth;
  }
  for (INDEX_T outer_depth = depth - 1; outer_depth >= 1; --outer_depth) {
    const INDEX_T outer_segment_length = 1 << (depth - outer_depth);
    const INDEX_T outer_segment_index = threadIdx.x / outer_segment_length;
    const bool ascending = ASCENDING ? (outer_segment_index % 2 == 0) : (outer_segment_index % 2 > 0);
    for (INDEX_T inner_depth = outer_depth; inner_depth < depth; ++inner_depth) {
      const INDEX_T segment_length = 1 << (depth - inner_depth);
      const INDEX_T half_segment_length = segment_length >> 1;
      const INDEX_T half_segment_index = threadIdx.x / half_segment_length;
      if (threadIdx.x < num_items_aligend) {
        if (half_segment_index % 2 == 0) {
          const INDEX_T index_to_compare = threadIdx.x + half_segment_length;
          // Use strict comparison so ties (equal scores) are not swapped.
          // The original `(a > b) == ascending` swapped for `a == b` when
          // ascending=false (because false == false), so descending sort was
          // not stable and reordered tied items. CPU's std::stable_sort never
          // swaps ties; matching that here keeps LambdaRank gradients
          // bit-identical with CPU on round 1 (where all scores are zero).
          // Use the per-pass `ascending` local (which alternates by outer
          // segment index) -- not the template parameter `ASCENDING` -- so
          // the bitonic merge still pulls a bitonic sequence into a monotone
          // one for inputs with non-tied values.
          const bool need_swap = ascending
              ? BitonicArgSortGreater<VAL_T, INDEX_T, ASCENDING, STABLE>(scores, indices[threadIdx.x], indices[index_to_compare])
              : BitonicArgSortGreater<VAL_T, INDEX_T, ASCENDING, STABLE>(scores, indices[index_to_compare], indices[threadIdx.x]);
          if (need_swap) {
            const INDEX_T index = indices[threadIdx.x];
            indices[threadIdx.x] = indices[index_to_compare];
            indices[index_to_compare] = index;
          }
        }
      }
      __syncthreads();
    }
  }
}

template <typename VAL_T, typename INDEX_T, bool ASCENDING, bool STABLE = false>
__device__ __forceinline__ void BitonicArgSort_2048(const VAL_T* scores, INDEX_T* indices) {
  for (INDEX_T base = 0; base < 2048; base += 1024) {
    for (INDEX_T outer_depth = 10; outer_depth >= 1; --outer_depth) {
      const INDEX_T outer_segment_length = 1 << (11 - outer_depth);
      const INDEX_T outer_segment_index = threadIdx.x / outer_segment_length;
      const bool ascending = ((base == 0) ^ ASCENDING) ? (outer_segment_index % 2 > 0) : (outer_segment_index % 2 == 0);
      for (INDEX_T inner_depth = outer_depth; inner_depth < 11; ++inner_depth) {
        const INDEX_T segment_length = 1 << (11 - inner_depth);
        const INDEX_T half_segment_length = segment_length >> 1;
        const INDEX_T half_segment_index = threadIdx.x / half_segment_length;
        if (half_segment_index % 2 == 0) {
          const INDEX_T index_to_compare = threadIdx.x + half_segment_length + base;
          // Strict comparison so ties are not swapped (see BitonicArgSort_1024).
          const bool need_swap = ascending
              ? BitonicArgSortGreater<VAL_T, INDEX_T, ASCENDING, STABLE>(scores, indices[threadIdx.x + base], indices[index_to_compare])
              : BitonicArgSortGreater<VAL_T, INDEX_T, ASCENDING, STABLE>(scores, indices[index_to_compare], indices[threadIdx.x + base]);
          if (need_swap) {
            const INDEX_T index = indices[threadIdx.x + base];
            indices[threadIdx.x + base] = indices[index_to_compare];
            indices[index_to_compare] = index;
          }
        }
        __syncthreads();
      }
    }
  }
  const unsigned int index_to_compare = threadIdx.x + 1024;
  if (BitonicArgSortGreater<VAL_T, INDEX_T, ASCENDING, STABLE>(scores, indices[index_to_compare], indices[threadIdx.x])) {
    const INDEX_T temp_index = indices[index_to_compare];
    indices[index_to_compare] = indices[threadIdx.x];
    indices[threadIdx.x] = temp_index;
  }
  __syncthreads();
  for (INDEX_T base = 0; base < 2048; base += 1024) {
    for (INDEX_T inner_depth = 1; inner_depth < 11; ++inner_depth) {
      const INDEX_T segment_length = 1 << (11 - inner_depth);
      const INDEX_T half_segment_length = segment_length >> 1;
      const INDEX_T half_segment_index = threadIdx.x / half_segment_length;
      if (half_segment_index % 2 == 0) {
        const INDEX_T index_to_compare = threadIdx.x + half_segment_length + base;
        if (BitonicArgSortGreater<VAL_T, INDEX_T, ASCENDING, STABLE>(scores, indices[index_to_compare], indices[threadIdx.x + base])) {
          const INDEX_T index = indices[threadIdx.x + base];
          indices[threadIdx.x + base] = indices[index_to_compare];
          indices[index_to_compare] = index;
        }
      }
      __syncthreads();
    }
  }
}

// STABLE: when true, ties (equal values) are broken by ascending original data
// index in the final order (for an ascending or a descending sort alike), reproducing std::stable_sort. Callers that must match a CPU stable_sort
// (e.g. the categorical split finder, which sorts categories by gradient/hessian
// ratio and where tied ratios otherwise get an arbitrary, non-CPU order) pass true.
// It is compile-time, so non-stable callers are unaffected.
template <typename VAL_T, typename INDEX_T, bool ASCENDING, uint32_t BLOCK_DIM, uint32_t MAX_DEPTH, bool STABLE = false>
__device__ void BitonicArgSortDevice(const VAL_T* values, INDEX_T* indices, const int len) {
  __shared__ VAL_T shared_values[BLOCK_DIM];
  __shared__ INDEX_T shared_indices[BLOCK_DIM];
  int len_to_shift = len - 1;
  int max_depth = 1;
  while (len_to_shift > 0) {
    len_to_shift >>= 1;
    ++max_depth;
  }
  const int num_blocks = (len + static_cast<int>(BLOCK_DIM) - 1) / static_cast<int>(BLOCK_DIM);
  for (int block_index = 0; block_index < num_blocks; ++block_index) {
    const int this_index = block_index * static_cast<int>(BLOCK_DIM) + static_cast<int>(threadIdx.x);
    if (this_index < len) {
      shared_values[threadIdx.x] = values[this_index];
      shared_indices[threadIdx.x] = this_index;
    } else {
      shared_indices[threadIdx.x] = len;
    }
    __syncthreads();
    for (int depth = max_depth - 1; depth > max_depth - static_cast<int>(MAX_DEPTH); --depth) {
      const int segment_length = (1 << (max_depth - depth));
      const int segment_index = this_index / segment_length;
      const bool ascending = ASCENDING ? (segment_index % 2 == 0) : (segment_index % 2 == 1);
      {
        const int half_segment_length = (segment_length >> 1);
        const int half_segment_index = this_index / half_segment_length;
        const int num_total_segment = (len + segment_length - 1) / segment_length;
        const int offset = (segment_index == num_total_segment - 1 && ascending == ASCENDING) ?
          (num_total_segment * segment_length - len) : 0;
        if (half_segment_index % 2 == 0) {
          const int segment_start = segment_index * segment_length;
          if (this_index >= offset + segment_start) {
            const int other_index = static_cast<int>(threadIdx.x) + half_segment_length - offset;
            const INDEX_T this_data_index = shared_indices[threadIdx.x];
            const INDEX_T other_data_index = shared_indices[other_index];
            const VAL_T this_value = shared_values[threadIdx.x];
            const VAL_T other_value = shared_values[other_index];
            // unlike the global-memory phase below, no this_index < len check is needed: a padding lane
            // (this_index >= len) passes the guards above only when its partner is padding too,
            // which other_data_index < len rejects
            if (other_data_index < len && (this_value > other_value || (STABLE && this_value == other_value && (ASCENDING ? this_data_index > other_data_index : this_data_index < other_data_index))) == ascending) {
              shared_indices[threadIdx.x] = other_data_index;
              shared_indices[other_index] = this_data_index;
              shared_values[threadIdx.x] = other_value;
              shared_values[other_index] = this_value;
            }
          }
        }
        __syncthreads();
      }
      for (int inner_depth = depth + 1; inner_depth < max_depth; ++inner_depth) {
        const int half_segment_length = (1 << (max_depth - inner_depth - 1));
        const int half_segment_index = this_index / half_segment_length;
        if (half_segment_index % 2 == 0) {
          const int other_index = static_cast<int>(threadIdx.x) + half_segment_length;
          const INDEX_T this_data_index = shared_indices[threadIdx.x];
          const INDEX_T other_data_index = shared_indices[other_index];
          const VAL_T this_value = shared_values[threadIdx.x];
          const VAL_T other_value = shared_values[other_index];
          if (other_data_index < len && (this_value > other_value || (STABLE && this_value == other_value && (ASCENDING ? this_data_index > other_data_index : this_data_index < other_data_index))) == ascending) {
            shared_indices[threadIdx.x] = other_data_index;
            shared_indices[other_index] = this_data_index;
            shared_values[threadIdx.x] = other_value;
            shared_values[other_index] = this_value;
          }
        }
        __syncthreads();
      }
    }
    if (this_index < len) {
      indices[this_index] = shared_indices[threadIdx.x];
    }
    __syncthreads();
  }
  for (int depth = max_depth - static_cast<int>(MAX_DEPTH); depth >= 1; --depth) {
    const int segment_length = (1 << (max_depth - depth));
    {
      const int num_total_segment = (len + segment_length - 1) / segment_length;
      const int half_segment_length = (segment_length >> 1);
      for (int block_index = 0; block_index < num_blocks; ++block_index) {
        const int this_index = block_index * static_cast<int>(BLOCK_DIM) + static_cast<int>(threadIdx.x);
        const int segment_index = this_index / segment_length;
        const int half_segment_index = this_index / half_segment_length;
        const bool ascending = ASCENDING ? (segment_index % 2 == 0) : (segment_index % 2 == 1);
        const int offset = (segment_index == num_total_segment - 1 && ascending == ASCENDING) ?
          (num_total_segment * segment_length - len) : 0;
        if (half_segment_index % 2 == 0) {
          const int segment_start = segment_index * segment_length;
          if (this_index >= offset + segment_start) {
            const int other_index = this_index + half_segment_length - offset;
            // Both endpoints must be real data positions. With a non-zero offset
            // (the last, partial segment) other_index can be smaller than
            // this_index, so other_index < len does NOT imply this_index < len.
            // Without the this_index < len guard, padding lanes (this_index >= len)
            // read indices[this_index], which was never written back in the load
            // phase (only this_index < len is stored), yielding a garbage data index
            // that both corrupts the merge and can index values[] out of bounds.
            if (this_index < len && other_index < len) {
              const INDEX_T this_data_index = indices[this_index];
              const INDEX_T other_data_index = indices[other_index];
              const VAL_T this_value = values[this_data_index];
              const VAL_T other_value = values[other_data_index];
              if ((this_value > other_value || (STABLE && this_value == other_value && (ASCENDING ? this_data_index > other_data_index : this_data_index < other_data_index))) == ascending) {
                indices[this_index] = other_data_index;
                indices[other_index] = this_data_index;
              }
            }
          }
        }
      }
      __syncthreads();
    }
    for (int inner_depth = depth + 1; inner_depth <= max_depth - static_cast<int>(MAX_DEPTH); ++inner_depth) {
      const int half_segment_length = (1 << (max_depth - inner_depth - 1));
      for (int block_index = 0; block_index < num_blocks; ++block_index) {
        const int this_index = block_index * static_cast<int>(BLOCK_DIM) + static_cast<int>(threadIdx.x);
        const int segment_index = this_index / segment_length;
        const int half_segment_index = this_index / half_segment_length;
        const bool ascending = ASCENDING ? (segment_index % 2 == 0) : (segment_index % 2 == 1);
        if (half_segment_index % 2 == 0) {
          const int other_index = this_index + half_segment_length;
          if (other_index < len) {
            const INDEX_T this_data_index = indices[this_index];
            const INDEX_T other_data_index = indices[other_index];
            const VAL_T this_value = values[this_data_index];
            const VAL_T other_value = values[other_data_index];
            if ((this_value > other_value || (STABLE && this_value == other_value && (ASCENDING ? this_data_index > other_data_index : this_data_index < other_data_index))) == ascending) {
              indices[this_index] = other_data_index;
              indices[other_index] = this_data_index;
            }
          }
        }
        __syncthreads();
      }
    }
    for (int block_index = 0; block_index < num_blocks; ++block_index) {
      const int this_index = block_index * static_cast<int>(BLOCK_DIM) + static_cast<int>(threadIdx.x);
      const int segment_index = this_index / segment_length;
      const bool ascending = ASCENDING ? (segment_index % 2 == 0) : (segment_index % 2 == 1);
      if (this_index < len) {
        const INDEX_T index = indices[this_index];
        shared_values[threadIdx.x] = values[index];
        shared_indices[threadIdx.x] = index;
      } else {
        shared_indices[threadIdx.x] = len;
      }
      __syncthreads();
      for (int inner_depth = max_depth - static_cast<int>(MAX_DEPTH) + 1; inner_depth < max_depth; ++inner_depth) {
        const int half_segment_length = (1 << (max_depth - inner_depth - 1));
        const int half_segment_index = this_index / half_segment_length;
        if (half_segment_index % 2 == 0) {
          const int other_index = static_cast<int>(threadIdx.x) + half_segment_length;
          const INDEX_T this_data_index = shared_indices[threadIdx.x];
          const INDEX_T other_data_index = shared_indices[other_index];
          const VAL_T this_value = shared_values[threadIdx.x];
          const VAL_T other_value = shared_values[other_index];
          if (other_data_index < len && (this_value > other_value || (STABLE && this_value == other_value && (ASCENDING ? this_data_index > other_data_index : this_data_index < other_data_index))) == ascending) {
            shared_indices[threadIdx.x] = other_data_index;
            shared_indices[other_index] = this_data_index;
            shared_values[threadIdx.x] = other_value;
            shared_values[other_index] = this_value;
          }
        }
        __syncthreads();
      }
      if (this_index < len) {
        indices[this_index] = shared_indices[threadIdx.x];
      }
      __syncthreads();
    }
  }
}

void BitonicArgSortItemsGlobal(
  const double* scores,
  const int num_queries,
  const data_size_t* cuda_query_boundaries,
  data_size_t* out_indices,
  cudaStream_t stream = nullptr);

template <typename VAL_T, typename INDEX_T, bool ASCENDING, bool STABLE = false>
void BitonicArgSortGlobal(const VAL_T* values, INDEX_T* indices, const size_t len);

template <typename VAL_T, typename REDUCE_T>
void ShuffleReduceSumGlobal(const VAL_T* values, size_t n, REDUCE_T* block_buffer);

template <typename VAL_T, typename REDUCE_T>
void ShuffleReduceDotProdGlobal(const VAL_T* values1, const VAL_T* values2, size_t n, REDUCE_T* block_buffer);

template <typename VAL_T, typename REDUCE_VAL_T, typename INDEX_T>
__device__ void ShuffleSortedPrefixSumDevice(const VAL_T* in_values,
                                const INDEX_T* sorted_indices,
                                REDUCE_VAL_T* out_values,
                                const INDEX_T num_data) {
  __shared__ REDUCE_VAL_T shared_buffer[WARPSIZE];
  const INDEX_T num_data_per_thread = (num_data + static_cast<INDEX_T>(blockDim.x) - 1) / static_cast<INDEX_T>(blockDim.x);
  const INDEX_T start = num_data_per_thread * static_cast<INDEX_T>(threadIdx.x);
  const INDEX_T end = min(start + num_data_per_thread, num_data);
  REDUCE_VAL_T thread_sum = 0;
  for (INDEX_T index = start; index < end; ++index) {
    thread_sum += static_cast<REDUCE_VAL_T>(in_values[sorted_indices[index]]);
  }
  __syncthreads();
  thread_sum = ShufflePrefixSumExclusive<REDUCE_VAL_T>(thread_sum, shared_buffer);
  // Use the per-thread exclusive prefix sum returned above. The previous
  // shared_buffer[threadIdx.x] read was OOB whenever blockDim.x > WARPSIZE
  // (the shared_buffer is sized WARPSIZE) and produced an illegal-memory
  // access on weighted L1/quantile renewal kernels with blockDim.x = 256.
  REDUCE_VAL_T running = thread_sum;
  for (INDEX_T index = start; index < end; ++index) {
    running += static_cast<REDUCE_VAL_T>(in_values[sorted_indices[index]]);
    out_values[index] = running;
  }
  __syncthreads();
}

template <typename VAL_T, typename INDEX_T, typename WEIGHT_T, typename WEIGHT_REDUCE_T, bool ASCENDING, bool USE_WEIGHT>
__global__ void PercentileGlobalKernel(const VAL_T* values,
                                       const WEIGHT_T* weights,
                                       const INDEX_T* sorted_indices,
                                       const WEIGHT_REDUCE_T* weights_prefix_sum,
                                       const double alpha,
                                       const INDEX_T len,
                                       VAL_T* out_value) {
  if (!USE_WEIGHT) {
    const double float_pos = (1.0 - alpha) * static_cast<double>(len - 1);
    const INDEX_T pos = static_cast<INDEX_T>(float_pos) + 1;
    if (pos < 1) {
      *out_value = values[sorted_indices[0]];
    } else if (pos >= len) {
      *out_value = values[sorted_indices[len - 1]];
    } else {
      const double bias = float_pos - static_cast<double>(pos - 1);
      const VAL_T v1 = values[sorted_indices[pos - 1]];
      const VAL_T v2 = values[sorted_indices[pos]];
      *out_value = static_cast<VAL_T>(v1 - (v1 - v2) * bias);
    }
  } else {
    // alpha, not 1-alpha: the weighted branch runs on an ASCENDING sort so it
    // is a direct port of WeightedPercentileFun. Mirroring the threshold onto a
    // descending sort does not give the same answer, because the interpolation
    // segment is not symmetric under reversal -- for y=[2,3,4,5] w=[4,3,2,1] it
    // interpolated between 4 and 3 (3.333) instead of 2 and 3 (2.333).
    const WEIGHT_REDUCE_T threshold = weights_prefix_sum[len - 1] * alpha;
    __shared__ INDEX_T found_pos;
    if (threadIdx.x == 0) {
      found_pos = len;
    }
    __syncthreads();
    for (INDEX_T index = static_cast<INDEX_T>(threadIdx.x); index < len; index += static_cast<INDEX_T>(blockDim.x)) {
      if (weights_prefix_sum[index] > threshold && (index == 0 || weights_prefix_sum[index - 1] <= threshold)) {
        found_pos = index;
      }
    }
    __syncthreads();
    // a per-thread copy: every thread writing the shared value back while others read it raced (benign, but
    // racecheck-visible)
    const INDEX_T pos = min(found_pos, len - 1);
    if (pos == 0 || pos == len - 1) {
      // Two bugs lived here: the value was read as values[pos], skipping the
      // sort permutation every other access applies, and there was no return,
      // so the interpolation below ran anyway and at pos == 0 indexed
      // sorted_indices[-1]. For y=[2,3,4,5] w=[4,3,2,1] the weighted median
      // came out as 3.333 against CPU's correct 2.333.
      *out_value = values[sorted_indices[pos]];
      return;
    }
    const VAL_T v1 = values[sorted_indices[pos - 1]];
    const VAL_T v2 = values[sorted_indices[pos]];
    const WEIGHT_REDUCE_T cdf_gap = weights_prefix_sum[pos] - weights_prefix_sum[pos - 1];
    // Matches WeightedPercentileFun: a gap below 1 leaves the lower value
    // rather than interpolating across it.
    if (cdf_gap >= 1.0) {
      *out_value = static_cast<VAL_T>((threshold - weights_prefix_sum[pos - 1]) / cdf_gap * (v2 - v1) + v1);
    } else {
      *out_value = v1;
    }
  }
}

namespace detail {

template <typename VAL_T>
struct RadixKeyTraits {
  static constexpr bool kSupported = false;
};

template <>
struct RadixKeyTraits<float> {
  static constexpr bool kSupported = true;
  using KeyT = uint32_t;
  static constexpr int kNumPasses = 4;
  static constexpr KeyT kMinKey = 0U;
  static constexpr KeyT kMaxKey = 0xFFFFFFFFU;
  static constexpr KeyT kNegZeroKey = 0x7FFFFFFFU;
  static constexpr KeyT kPosZeroKey = 0x80000000U;

  __device__ __forceinline__ static bool IsNaN(const float x) {
    const uint32_t b = static_cast<uint32_t>(__float_as_int(x));
    return (b & 0x7FFFFFFFU) > 0x7F800000U;
  }

  __device__ __forceinline__ static KeyT Encode(const float x) {
    const uint32_t b = static_cast<uint32_t>(__float_as_int(x));
    const uint32_t mask = (0U - (b >> 31)) | (1U << 31);
    return b ^ mask;
  }

  __device__ __forceinline__ static float Decode(const KeyT k) {
    const uint32_t mask = ((k >> 31) - 1U) | (1U << 31);
    return __int_as_float(static_cast<int>(k ^ mask));
  }
};

template <>
struct RadixKeyTraits<double> {
  static constexpr bool kSupported = true;
  using KeyT = uint64_t;
  static constexpr int kNumPasses = 8;
  static constexpr KeyT kMinKey = 0ULL;
  static constexpr KeyT kMaxKey = 0xFFFFFFFFFFFFFFFFULL;
  static constexpr KeyT kNegZeroKey = 0x7FFFFFFFFFFFFFFFULL;
  static constexpr KeyT kPosZeroKey = 0x8000000000000000ULL;

  __device__ __forceinline__ static bool IsNaN(const double x) {
    const uint64_t b = static_cast<uint64_t>(__double_as_longlong(x));
    return (b & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL;
  }

  __device__ __forceinline__ static KeyT Encode(const double x) {
    const uint64_t b = static_cast<uint64_t>(__double_as_longlong(x));
    const uint64_t mask = (0ULL - (b >> 63)) | (1ULL << 63);
    return b ^ mask;
  }

  __device__ __forceinline__ static double Decode(const KeyT k) {
    const uint64_t mask = ((k >> 63) - 1ULL) | (1ULL << 63);
    return __longlong_as_double(static_cast<long long>(k ^ mask));  // NOLINT(runtime/int)
  }
};

__device__ __forceinline__ void AtomicMinKey(uint32_t* addr, const uint32_t val) {
  atomicMin(reinterpret_cast<unsigned int*>(addr), static_cast<unsigned int>(val));
}

__device__ __forceinline__ void AtomicMaxKey(uint32_t* addr, const uint32_t val) {
  atomicMax(reinterpret_cast<unsigned int*>(addr), static_cast<unsigned int>(val));
}

__device__ __forceinline__ void AtomicMinKey(uint64_t* addr, const uint64_t val) {
  atomicMin(reinterpret_cast<unsigned long long*>(addr), static_cast<unsigned long long>(val));  // NOLINT(runtime/int)
}

__device__ __forceinline__ void AtomicMaxKey(uint64_t* addr, const uint64_t val) {
  atomicMax(reinterpret_cast<unsigned long long*>(addr), static_cast<unsigned long long>(val));  // NOLINT(runtime/int)
}

template <typename KeyT>
__device__ __forceinline__ void BlockReduceMinMaxKey(
    KeyT thread_min, KeyT thread_max,
    const KeyT min_identity, const KeyT max_identity,
    KeyT* s_min_buf, KeyT* s_max_buf,
    KeyT* out_min, KeyT* out_max) {
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t warp_id = threadIdx.x / warpSize;
  const uint32_t num_warps = (blockDim.x + warpSize - 1) / warpSize;
  const uint32_t mask = 0xffffffffU;
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    const KeyT other_min = __shfl_down_sync(mask, thread_min, offset);
    const KeyT other_max = __shfl_down_sync(mask, thread_max, offset);
    if (other_min < thread_min) {
      thread_min = other_min;
    }
    if (other_max > thread_max) {
      thread_max = other_max;
    }
  }
  __syncthreads();
  if (lane == 0) {
    s_min_buf[warp_id] = thread_min;
    s_max_buf[warp_id] = thread_max;
  }
  __syncthreads();
  if (warp_id == 0) {
    KeyT w_min = (lane < num_warps) ? s_min_buf[lane] : min_identity;
    KeyT w_max = (lane < num_warps) ? s_max_buf[lane] : max_identity;
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
      const KeyT other_min = __shfl_down_sync(mask, w_min, offset);
      const KeyT other_max = __shfl_down_sync(mask, w_max, offset);
      if (other_min < w_min) {
        w_min = other_min;
      }
      if (other_max > w_max) {
        w_max = other_max;
      }
    }
    if (lane == 0) {
      s_min_buf[0] = w_min;
      s_max_buf[0] = w_max;
    }
  }
  __syncthreads();
  *out_min = s_min_buf[0];
  *out_max = s_max_buf[0];
}

__device__ __forceinline__ void WarpScan256InPlace(uint32_t* s_cdf) {
  if (threadIdx.x < static_cast<unsigned int>(warpSize)) {
    const int lane = static_cast<int>(threadIdx.x);
    const int elems_per_lane = 256 / warpSize;
    const int base = lane * elems_per_lane;
    uint32_t local_sum = 0U;
    for (int j = 0; j < elems_per_lane; ++j) {
      local_sum += s_cdf[base + j];
      s_cdf[base + j] = local_sum;
    }
    uint32_t warp_incl = local_sum;
    for (int offset = 1; offset < warpSize; offset <<= 1) {
      const uint32_t other = __shfl_up_sync(0xffffffffU, warp_incl, offset);
      if (lane >= offset) {
        warp_incl += other;
      }
    }
    const uint32_t warp_excl = warp_incl - local_sum;
    for (int j = 0; j < elems_per_lane; ++j) {
      s_cdf[base + j] += warp_excl;
    }
  }
}

__device__ __forceinline__ void AccumulateHistogramBin(uint32_t* hist_bank, const uint32_t bucket) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  const uint32_t active_mask = __activemask();
  const uint32_t peers = __match_any_sync(active_mask, bucket);
  const int leader = __ffs(static_cast<int>(peers)) - 1;
  if ((static_cast<int>(threadIdx.x) & 31) == leader) {
    atomicAdd(&hist_bank[bucket], static_cast<uint32_t>(__popc(peers)));
  }
#else
  atomicAdd(&hist_bank[bucket], 1U);
#endif
}

// Block-wide O(N) MSB 8-bit radix-select for 1 or 2 adjacent ascending order statistics
// (ranks r_lo and optionally r_lo + 1) over values[0..len-1] without mutating values or indices.
// If any NaN is encountered on the first pass, sets *out_has_nan = true and returns early so the
// caller can fall back to BitonicArgSortDevice.
template <typename VAL_T, typename INDEX_T>
__device__ void RadixSelectDevice(const VAL_T* values,
                                  const INDEX_T len,
                                  const bool need_two,
                                  const INDEX_T r_lo,
                                  bool* out_has_nan,
                                  VAL_T* out_lo,
                                  VAL_T* out_hi) {
  using Traits = RadixKeyTraits<VAL_T>;
  using KeyT = typename Traits::KeyT;
  static constexpr int kRadixBins = 256;
  static constexpr int kHistBanks = 4;
  static constexpr uint32_t kCompactCapacity = 512U;
  static constexpr int kMaxWarps = 32;

  __shared__ uint32_t s_hist[kHistBanks][kRadixBins];
  __shared__ uint32_t s_cdf[kRadixBins];
  __shared__ KeyT s_compact[kCompactCapacity];
  __shared__ uint32_t s_compact_count;
  __shared__ KeyT s_min_buf[kMaxWarps];
  __shared__ KeyT s_max_buf[kMaxWarps];
  __shared__ int s_bucket_lo;
  __shared__ int s_bucket_hi;

  const size_t n = static_cast<size_t>(len);
  const size_t stride = static_cast<size_t>(blockDim.x);

  // Fast 1-pass path for exact min or max (e.g. alpha == 0.0 or out-of-range alpha).
  if (!need_two && (r_lo == 0 || r_lo == len - 1)) {
    KeyT thread_min = Traits::kMaxKey;
    KeyT thread_max = Traits::kMinKey;
    int thread_has_nan = 0;
    int thread_has_neg_zero = 0;
    int thread_has_pos_zero = 0;
    for (size_t i = static_cast<size_t>(threadIdx.x); i < n; i += stride) {
      const VAL_T v = values[i];
      if (Traits::IsNaN(v)) {
        thread_has_nan = 1;
      } else {
        const KeyT k = Traits::Encode(v);
        if (k == Traits::kNegZeroKey) {
          thread_has_neg_zero = 1;
        } else if (k == Traits::kPosZeroKey) {
          thread_has_pos_zero = 1;
        }
        if (k < thread_min) {
          thread_min = k;
        }
        if (k > thread_max) {
          thread_max = k;
        }
      }
    }
    const int any_nan = __syncthreads_or(thread_has_nan);
    const int any_neg_zero = __syncthreads_or(thread_has_neg_zero);
    const int any_pos_zero = __syncthreads_or(thread_has_pos_zero);
    if (any_nan || (any_neg_zero && any_pos_zero)) {
      *out_has_nan = true;
      return;
    }
    KeyT blk_min = Traits::kMaxKey;
    KeyT blk_max = Traits::kMinKey;
    BlockReduceMinMaxKey<KeyT>(thread_min, thread_max, Traits::kMaxKey, Traits::kMinKey,
                               s_min_buf, s_max_buf, &blk_min, &blk_max);
    const VAL_T ans = Traits::Decode((r_lo == 0) ? blk_min : blk_max);
    *out_has_nan = false;
    *out_lo = ans;
    *out_hi = ans;
    return;
  }

  KeyT prefix = 0;
  KeyT prefix_mask = 0;
  uint32_t rem_lo = static_cast<uint32_t>(r_lo);
  uint32_t active_count = static_cast<uint32_t>(len);
  uint32_t compacted_len = 0U;
  bool compacted = false;
  const int bank = static_cast<int>((threadIdx.x / warpSize) & (kHistBanks - 1));

  for (int pass = Traits::kNumPasses - 1; pass >= 0; --pass) {
    const int shift = pass * 8;
    const bool is_first_pass = (pass == Traits::kNumPasses - 1);
    const bool compact_now = (!compacted && active_count <= kCompactCapacity);

    for (int idx = static_cast<int>(threadIdx.x); idx < kHistBanks * kRadixBins; idx += static_cast<int>(blockDim.x)) {
      s_hist[idx >> 8][idx & 255] = 0U;
    }
    if (compact_now && !is_first_pass && threadIdx.x == 0) {
      s_compact_count = 0U;
    }
    __syncthreads();

    KeyT thread_min = Traits::kMaxKey;
    KeyT thread_max = Traits::kMinKey;
    int thread_has_nan = 0;
    int thread_has_neg_zero = 0;
    int thread_has_pos_zero = 0;

    if (is_first_pass) {
      for (size_t i = static_cast<size_t>(threadIdx.x); i < n; i += stride) {
        const VAL_T v = values[i];
        if (Traits::IsNaN(v)) {
          thread_has_nan = 1;
        } else {
          const KeyT k = Traits::Encode(v);
          if (k == Traits::kNegZeroKey) {
            thread_has_neg_zero = 1;
          } else if (k == Traits::kPosZeroKey) {
            thread_has_pos_zero = 1;
          }
          if (compact_now) {
            s_compact[i] = k;
          }
          if (k < thread_min) {
            thread_min = k;
          }
          if (k > thread_max) {
            thread_max = k;
          }
          const uint32_t bucket = static_cast<uint32_t>((k >> shift) & 0xFFU);
          AccumulateHistogramBin(s_hist[bank], bucket);
        }
      }
      const int any_nan = __syncthreads_or(thread_has_nan);
      const int any_neg_zero = __syncthreads_or(thread_has_neg_zero);
      const int any_pos_zero = __syncthreads_or(thread_has_pos_zero);
      if (any_nan || (any_neg_zero && any_pos_zero)) {
        *out_has_nan = true;
        return;
      }
      if (compact_now) {
        compacted_len = static_cast<uint32_t>(len);
        compacted = true;
      }
    } else if (compacted) {
      for (uint32_t i = static_cast<uint32_t>(threadIdx.x); i < compacted_len; i += static_cast<uint32_t>(blockDim.x)) {
        const KeyT k = s_compact[i];
        if ((k & prefix_mask) == prefix) {
          if (k < thread_min) {
            thread_min = k;
          }
          if (k > thread_max) {
            thread_max = k;
          }
          const uint32_t bucket = static_cast<uint32_t>((k >> shift) & 0xFFU);
          AccumulateHistogramBin(s_hist[bank], bucket);
        }
      }
      __syncthreads();
    } else {
      for (size_t i = static_cast<size_t>(threadIdx.x); i < n; i += stride) {
        const KeyT k = Traits::Encode(values[i]);
        if ((k & prefix_mask) == prefix) {
          if (compact_now) {
            const uint32_t slot = atomicAdd(&s_compact_count, 1U);
            if (slot < kCompactCapacity) {
              s_compact[slot] = k;
            }
          }
          if (k < thread_min) {
            thread_min = k;
          }
          if (k > thread_max) {
            thread_max = k;
          }
          const uint32_t bucket = static_cast<uint32_t>((k >> shift) & 0xFFU);
          AccumulateHistogramBin(s_hist[bank], bucket);
        }
      }
      __syncthreads();
      if (compact_now) {
        compacted_len = s_compact_count;
        compacted = (compacted_len <= kCompactCapacity);
      }
    }

    KeyT blk_min = Traits::kMaxKey;
    KeyT blk_max = Traits::kMinKey;
    BlockReduceMinMaxKey<KeyT>(thread_min, thread_max, Traits::kMaxKey, Traits::kMinKey,
                               s_min_buf, s_max_buf, &blk_min, &blk_max);
    if (blk_min == blk_max) {
      const VAL_T ans = Traits::Decode(blk_min);
      *out_has_nan = false;
      *out_lo = ans;
      *out_hi = ans;
      return;
    }
    if (!need_two) {
      if (rem_lo == 0U || rem_lo == active_count - 1U) {
        const VAL_T ans = Traits::Decode((rem_lo == 0U) ? blk_min : blk_max);
        *out_has_nan = false;
        *out_lo = ans;
        *out_hi = ans;
        return;
      }
    } else if (active_count == 2U) {
      *out_has_nan = false;
      *out_lo = Traits::Decode(blk_min);
      *out_hi = Traits::Decode(blk_max);
      return;
    }

    // Reduce histogram banks into s_cdf[0..255] and compute inclusive prefix sum.
    for (int b = static_cast<int>(threadIdx.x); b < kRadixBins; b += static_cast<int>(blockDim.x)) {
      uint32_t sum = 0U;
      #pragma unroll
      for (int bk = 0; bk < kHistBanks; ++bk) {
        sum += s_hist[bk][b];
      }
      s_cdf[b] = sum;
    }
    __syncthreads();
    WarpScan256InPlace(s_cdf);
    __syncthreads();

    for (int b = static_cast<int>(threadIdx.x); b < kRadixBins; b += static_cast<int>(blockDim.x)) {
      const uint32_t excl = (b == 0) ? 0U : s_cdf[b - 1];
      const uint32_t incl = s_cdf[b];
      if (excl <= rem_lo && rem_lo < incl) {
        s_bucket_lo = b;
      }
      if (need_two && excl <= rem_lo + 1U && rem_lo + 1U < incl) {
        s_bucket_hi = b;
      }
    }
    __syncthreads();

    const int b_lo = s_bucket_lo;
    const int b_hi = need_two ? s_bucket_hi : b_lo;
    const KeyT new_mask = prefix_mask | (static_cast<KeyT>(0xFFU) << shift);
    const KeyT prefix_lo = prefix | (static_cast<KeyT>(static_cast<uint32_t>(b_lo)) << shift);

    if (b_lo != b_hi) {
      const KeyT prefix_hi = prefix | (static_cast<KeyT>(static_cast<uint32_t>(b_hi)) << shift);
      if (pass == 0) {
        *out_has_nan = false;
        *out_lo = Traits::Decode(prefix_lo);
        *out_hi = Traits::Decode(prefix_hi);
        return;
      }
      // rem_lo is the maximum element in bucket b_lo; rem_lo + 1 is the minimum element in bucket b_hi.
      KeyT t_max_lo = Traits::kMinKey;
      KeyT t_min_hi = Traits::kMaxKey;
      if (compacted) {
        for (uint32_t i = static_cast<uint32_t>(threadIdx.x); i < compacted_len; i += static_cast<uint32_t>(blockDim.x)) {
          const KeyT k = s_compact[i];
          const KeyT masked = k & new_mask;
          if (masked == prefix_lo && k > t_max_lo) {
            t_max_lo = k;
          }
          if (masked == prefix_hi && k < t_min_hi) {
            t_min_hi = k;
          }
        }
      } else {
        for (size_t i = static_cast<size_t>(threadIdx.x); i < n; i += stride) {
          const KeyT k = Traits::Encode(values[i]);
          const KeyT masked = k & new_mask;
          if (masked == prefix_lo && k > t_max_lo) {
            t_max_lo = k;
          }
          if (masked == prefix_hi && k < t_min_hi) {
            t_min_hi = k;
          }
        }
      }
      KeyT blk_min_hi = Traits::kMaxKey;
      KeyT blk_max_lo = Traits::kMinKey;
      BlockReduceMinMaxKey<KeyT>(t_min_hi, t_max_lo, Traits::kMaxKey, Traits::kMinKey,
                                 s_min_buf, s_max_buf, &blk_min_hi, &blk_max_lo);
      *out_has_nan = false;
      *out_lo = Traits::Decode(blk_max_lo);
      *out_hi = Traits::Decode(blk_min_hi);
      return;
    }

    const uint32_t excl_lo = (b_lo == 0) ? 0U : s_cdf[b_lo - 1];
    const uint32_t count_lo = s_cdf[b_lo] - excl_lo;
    prefix = prefix_lo;
    prefix_mask = new_mask;
    rem_lo -= excl_lo;
    active_count = count_lo;

    if (pass == 0) {
      const VAL_T ans = Traits::Decode(prefix);
      *out_has_nan = false;
      *out_lo = ans;
      *out_hi = ans;
      return;
    }
  }
}

template <typename KeyT>
struct alignas(8) RadixGlobalState {
  uint32_t hist[256];
  uint32_t has_nan;     // non-zero triggers fallback to BitonicArgSortGlobal (NaN, non-finite pos, or mixed -0/+0)
  uint32_t done;        // 0 = active, 2 = split needing min/max pass, 3 = final keys in prefix_lo/prefix_hi
  uint32_t rem_lo;
  uint32_t active_count;
  uint32_t need_two;
  uint32_t zero_mask;   // bit 0 = -0.0 seen, bit 1 = +0.0 seen (3 => mixed signed zeros -> fallback)
  KeyT prefix;
  KeyT prefix_mask;
  KeyT prefix_lo;
  KeyT prefix_hi;
  KeyT min_key;
  KeyT max_key;
};

template <typename VAL_T, typename INDEX_T, bool ASCENDING>
__global__ void RadixGlobalInitKernel(RadixGlobalState<typename RadixKeyTraits<VAL_T>::KeyT>* state,
                                      const double alpha,
                                      const INDEX_T len) {
  using Traits = RadixKeyTraits<VAL_T>;
  state->hist[threadIdx.x] = 0U;
  if (threadIdx.x == 0) {
    const double float_pos = (1.0 - alpha) * static_cast<double>(len - 1);
    if (!isfinite(float_pos)) {
      state->has_nan = 1U;
      state->done = 3U;
      state->zero_mask = 0U;
      return;
    }
    const INDEX_T pos = static_cast<INDEX_T>(float_pos) + 1;
    bool need_two = false;
    INDEX_T r_lo = 0;
    if (pos < 1) {
      r_lo = ASCENDING ? static_cast<INDEX_T>(0) : (len - 1);
    } else if (pos >= len) {
      r_lo = ASCENDING ? (len - 1) : static_cast<INDEX_T>(0);
    } else {
      need_two = true;
      r_lo = ASCENDING ? (pos - 1) : (len - 1 - pos);
    }
    state->has_nan = 0U;
    state->done = 0U;
    state->rem_lo = static_cast<uint32_t>(r_lo);
    state->active_count = static_cast<uint32_t>(len);
    state->need_two = need_two ? 1U : 0U;
    state->zero_mask = 0U;
    state->prefix = 0;
    state->prefix_mask = 0;
    state->prefix_lo = 0;
    state->prefix_hi = 0;
    state->min_key = Traits::kMaxKey;
    state->max_key = Traits::kMinKey;
  }
}

template <typename VAL_T, typename INDEX_T>
__global__ void RadixGlobalHistPassKernel(const VAL_T* values,
                                          const INDEX_T len,
                                          RadixGlobalState<typename RadixKeyTraits<VAL_T>::KeyT>* state,
                                          const int pass) {
  using Traits = RadixKeyTraits<VAL_T>;
  using KeyT = typename Traits::KeyT;
  const bool is_first_pass = (pass == Traits::kNumPasses - 1);
  // On the first pass (pass == kNumPasses - 1), other blocks in this launch may set state->has_nan
  // concurrently via atomicOr, so never read state->has_nan on the first pass (state->done is
  // immutable during the first pass and already non-zero if InitKernel flagged non-finite float_pos).
  if (state->done != 0U || (!is_first_pass && state->has_nan != 0U)) {
    return;
  }
  __shared__ uint32_t s_hist[256];
  __shared__ KeyT s_min_buf[32];
  __shared__ KeyT s_max_buf[32];

  s_hist[threadIdx.x] = 0U;
  __syncthreads();

  const KeyT prefix = state->prefix;
  const KeyT prefix_mask = state->prefix_mask;
  const int shift = pass * 8;
  const size_t n = static_cast<size_t>(len);
  const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  const size_t start = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + static_cast<size_t>(threadIdx.x);

  KeyT thread_min = Traits::kMaxKey;
  KeyT thread_max = Traits::kMinKey;
  int thread_has_nan = 0;
  int thread_has_neg_zero = 0;
  int thread_has_pos_zero = 0;

  if (is_first_pass) {
    for (size_t i = start; i < n; i += stride) {
      const VAL_T v = values[i];
      if (Traits::IsNaN(v)) {
        thread_has_nan = 1;
      } else {
        const KeyT k = Traits::Encode(v);
        if (k == Traits::kNegZeroKey) {
          thread_has_neg_zero = 1;
        } else if (k == Traits::kPosZeroKey) {
          thread_has_pos_zero = 1;
        }
        if (k < thread_min) {
          thread_min = k;
        }
        if (k > thread_max) {
          thread_max = k;
        }
        const uint32_t bucket = static_cast<uint32_t>((k >> shift) & 0xFFU);
        AccumulateHistogramBin(s_hist, bucket);
      }
    }
    const int any_nan = __syncthreads_or(thread_has_nan);
    const int any_neg_zero = __syncthreads_or(thread_has_neg_zero);
    const int any_pos_zero = __syncthreads_or(thread_has_pos_zero);
    if (any_nan) {
      if (threadIdx.x == 0) {
        atomicOr(&state->has_nan, 1U);
      }
      return;
    }
    if (threadIdx.x == 0) {
      const uint32_t zmask = (any_neg_zero ? 1U : 0U) | (any_pos_zero ? 2U : 0U);
      if (zmask != 0U) {
        atomicOr(&state->zero_mask, zmask);
      }
    }
  } else {
    for (size_t i = start; i < n; i += stride) {
      const KeyT k = Traits::Encode(values[i]);
      if ((k & prefix_mask) == prefix) {
        if (k < thread_min) {
          thread_min = k;
        }
        if (k > thread_max) {
          thread_max = k;
        }
        const uint32_t bucket = static_cast<uint32_t>((k >> shift) & 0xFFU);
        AccumulateHistogramBin(s_hist, bucket);
      }
    }
    __syncthreads();
  }

  const uint32_t count = s_hist[threadIdx.x];
  if (count > 0U) {
    atomicAdd(&state->hist[threadIdx.x], count);
  }
  KeyT blk_min = Traits::kMaxKey;
  KeyT blk_max = Traits::kMinKey;
  BlockReduceMinMaxKey<KeyT>(thread_min, thread_max, Traits::kMaxKey, Traits::kMinKey,
                             s_min_buf, s_max_buf, &blk_min, &blk_max);
  if (threadIdx.x == 0 && blk_min <= blk_max) {
    AtomicMinKey(&state->min_key, blk_min);
    AtomicMaxKey(&state->max_key, blk_max);
  }
}

template <typename VAL_T>
__global__ void RadixGlobalSelectBucketKernel(RadixGlobalState<typename RadixKeyTraits<VAL_T>::KeyT>* state,
                                              const int pass) {
  using Traits = RadixKeyTraits<VAL_T>;
  using KeyT = typename Traits::KeyT;
  if (state->done != 0U || state->has_nan != 0U) {
    return;
  }
  if (state->zero_mask == 3U) {
    if (threadIdx.x == 0) {
      state->has_nan = 1U;
      state->done = 3U;
    }
    return;
  }
  const KeyT min_key = state->min_key;
  const KeyT max_key = state->max_key;
  const uint32_t rem_lo = state->rem_lo;
  const uint32_t active_count = state->active_count;
  const bool need_two = (state->need_two != 0U);

  if (min_key == max_key) {
    if (threadIdx.x == 0) {
      state->prefix_lo = min_key;
      state->prefix_hi = min_key;
      state->done = 3U;
    }
    return;
  }
  if (!need_two && (rem_lo == 0U || rem_lo == active_count - 1U)) {
    if (threadIdx.x == 0) {
      const KeyT ans = (rem_lo == 0U) ? min_key : max_key;
      state->prefix_lo = ans;
      state->prefix_hi = ans;
      state->done = 3U;
    }
    return;
  }
  if (need_two && active_count == 2U) {
    if (threadIdx.x == 0) {
      state->prefix_lo = min_key;
      state->prefix_hi = max_key;
      state->done = 3U;
    }
    return;
  }

  __shared__ uint32_t s_cdf[256];
  __shared__ int s_bucket_lo;
  __shared__ int s_bucket_hi;

  s_cdf[threadIdx.x] = state->hist[threadIdx.x];
  state->hist[threadIdx.x] = 0U;
  __syncthreads();

  WarpScan256InPlace(s_cdf);
  __syncthreads();

  const int b = static_cast<int>(threadIdx.x);
  const uint32_t excl = (b == 0) ? 0U : s_cdf[b - 1];
  const uint32_t incl = s_cdf[b];
  if (excl <= rem_lo && rem_lo < incl) {
    s_bucket_lo = b;
  }
  if (need_two && excl <= rem_lo + 1U && rem_lo + 1U < incl) {
    s_bucket_hi = b;
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    const int b_lo = s_bucket_lo;
    const int b_hi = need_two ? s_bucket_hi : b_lo;
    const int shift = pass * 8;
    const KeyT new_mask = state->prefix_mask | (static_cast<KeyT>(0xFFU) << shift);
    const KeyT prefix_lo = state->prefix | (static_cast<KeyT>(static_cast<uint32_t>(b_lo)) << shift);

    if (b_lo != b_hi) {
      const KeyT prefix_hi = state->prefix | (static_cast<KeyT>(static_cast<uint32_t>(b_hi)) << shift);
      state->prefix_lo = prefix_lo;
      state->prefix_hi = prefix_hi;
      if (pass == 0) {
        state->done = 3U;
      } else {
        state->prefix_mask = new_mask;
        state->min_key = Traits::kMaxKey;
        state->max_key = Traits::kMinKey;
        state->done = 2U;
      }
    } else {
      const uint32_t excl_lo = (b_lo == 0) ? 0U : s_cdf[b_lo - 1];
      const uint32_t count_lo = s_cdf[b_lo] - excl_lo;
      state->prefix = prefix_lo;
      state->prefix_mask = new_mask;
      state->rem_lo = rem_lo - excl_lo;
      state->active_count = count_lo;
      if (pass == 0) {
        state->prefix_lo = prefix_lo;
        state->prefix_hi = prefix_lo;
        state->done = 3U;
      } else {
        state->min_key = Traits::kMaxKey;
        state->max_key = Traits::kMinKey;
      }
    }
  }
}

template <typename VAL_T, typename INDEX_T>
__global__ void RadixGlobalSplitMinMaxKernel(const VAL_T* values,
                                             const INDEX_T len,
                                             RadixGlobalState<typename RadixKeyTraits<VAL_T>::KeyT>* state) {
  using Traits = RadixKeyTraits<VAL_T>;
  using KeyT = typename Traits::KeyT;
  if (state->done != 2U || state->has_nan != 0U) {
    return;
  }
  __shared__ KeyT s_min_buf[32];
  __shared__ KeyT s_max_buf[32];

  const KeyT prefix_lo = state->prefix_lo;
  const KeyT prefix_hi = state->prefix_hi;
  const KeyT new_mask = state->prefix_mask;
  const size_t n = static_cast<size_t>(len);
  const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  const size_t start = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + static_cast<size_t>(threadIdx.x);

  KeyT t_max_lo = Traits::kMinKey;
  KeyT t_min_hi = Traits::kMaxKey;
  for (size_t i = start; i < n; i += stride) {
    const KeyT k = Traits::Encode(values[i]);
    const KeyT masked = k & new_mask;
    if (masked == prefix_lo && k > t_max_lo) {
      t_max_lo = k;
    }
    if (masked == prefix_hi && k < t_min_hi) {
      t_min_hi = k;
    }
  }
  KeyT blk_min_hi = Traits::kMaxKey;
  KeyT blk_max_lo = Traits::kMinKey;
  BlockReduceMinMaxKey<KeyT>(t_min_hi, t_max_lo, Traits::kMaxKey, Traits::kMinKey,
                             s_min_buf, s_max_buf, &blk_min_hi, &blk_max_lo);
  if (threadIdx.x == 0) {
    if (blk_max_lo > Traits::kMinKey) {
      AtomicMaxKey(&state->max_key, blk_max_lo);
    }
    if (blk_min_hi < Traits::kMaxKey) {
      AtomicMinKey(&state->min_key, blk_min_hi);
    }
  }
}

template <typename VAL_T, typename INDEX_T, bool ASCENDING>
__global__ void RadixGlobalFinalizeKernel(const RadixGlobalState<typename RadixKeyTraits<VAL_T>::KeyT>* state,
                                          const double alpha,
                                          const INDEX_T len,
                                          VAL_T* out_value) {
  using Traits = RadixKeyTraits<VAL_T>;
  using KeyT = typename Traits::KeyT;
  if (state->has_nan != 0U) {
    return;
  }
  const KeyT key_lo = (state->done == 2U) ? state->max_key : state->prefix_lo;
  const KeyT key_hi = (state->done == 2U) ? state->min_key : state->prefix_hi;
  const VAL_T val_lo = Traits::Decode(key_lo);
  if (state->need_two == 0U) {
    *out_value = val_lo;
    return;
  }
  const VAL_T val_hi = Traits::Decode(key_hi);
  const double float_pos = (1.0 - alpha) * static_cast<double>(len - 1);
  const INDEX_T pos = static_cast<INDEX_T>(float_pos) + 1;
  const double bias = float_pos - static_cast<double>(pos - 1);
  const VAL_T v1 = ASCENDING ? val_lo : val_hi;
  const VAL_T v2 = ASCENDING ? val_hi : val_lo;
  *out_value = static_cast<VAL_T>(v1 - (v1 - v2) * bias);
}

}  // namespace detail

template <typename VAL_T, typename INDEX_T, typename WEIGHT_T, typename REDUCE_WEIGHT_T, bool ASCENDING, bool USE_WEIGHT>
__device__ VAL_T PercentileDevice(const VAL_T* values,
                                  const WEIGHT_T* weights,
                                  INDEX_T* indices,
                                  REDUCE_WEIGHT_T* weights_prefix_sum,
                                  const double alpha,
                                  const INDEX_T len) {
  if (len <= 0) {
    return static_cast<VAL_T>(0);
  }
  if (len == 1) {
    if constexpr (USE_WEIGHT) {
      return (weights[0] > static_cast<WEIGHT_T>(0)) ? values[0] : static_cast<VAL_T>(0);
    }
    return values[0];
  }
  if constexpr (!USE_WEIGHT) {
    const double float_pos = (1.0 - alpha) * static_cast<double>(len - 1);
    const INDEX_T pos = static_cast<INDEX_T>(float_pos) + 1;
    if constexpr (detail::RadixKeyTraits<VAL_T>::kSupported) {
      if (isfinite(float_pos) && static_cast<uint64_t>(len) <= 0x7FFFFFFFULL) {
        bool need_two = false;
        INDEX_T r_lo = 0;
        if (pos < 1) {
          r_lo = ASCENDING ? static_cast<INDEX_T>(0) : (len - 1);
        } else if (pos >= len) {
          r_lo = ASCENDING ? (len - 1) : static_cast<INDEX_T>(0);
        } else {
          need_two = true;
          r_lo = ASCENDING ? (pos - 1) : (len - 1 - pos);
        }
        bool has_nan = false;
        VAL_T val_lo = static_cast<VAL_T>(0);
        VAL_T val_hi = static_cast<VAL_T>(0);
        detail::RadixSelectDevice<VAL_T, INDEX_T>(values, len, need_two, r_lo, &has_nan, &val_lo, &val_hi);
        if (!has_nan) {
          if (!need_two) {
            return val_lo;
          }
          const double bias = float_pos - static_cast<double>(pos - 1);
          const VAL_T v1 = ASCENDING ? val_lo : val_hi;
          const VAL_T v2 = ASCENDING ? val_hi : val_lo;
          return static_cast<VAL_T>(v1 - (v1 - v2) * bias);
        }
      }
    }
    BitonicArgSortDevice<VAL_T, INDEX_T, ASCENDING, BITONIC_SORT_NUM_ELEMENTS / 2, 10>(values, indices, len);
    if (pos < 1) {
      return values[indices[0]];
    } else if (pos >= len) {
      return values[indices[len - 1]];
    } else {
      const double bias = float_pos - static_cast<double>(pos - 1);
      const VAL_T v1 = values[indices[pos - 1]];
      const VAL_T v2 = values[indices[pos]];
      return static_cast<VAL_T>(v1 - (v1 - v2) * bias);
    }
  } else {
    BitonicArgSortDevice<VAL_T, INDEX_T, ASCENDING, BITONIC_SORT_NUM_ELEMENTS / 4, 9, /*STABLE=*/true>(values, indices, len);
    ShuffleSortedPrefixSumDevice<WEIGHT_T, REDUCE_WEIGHT_T, INDEX_T>(weights, indices, weights_prefix_sum, len);
    // see PercentileGlobalKernel: ascending sort, so the CPU threshold applies
    const REDUCE_WEIGHT_T threshold = weights_prefix_sum[len - 1] * alpha;
    __shared__ INDEX_T found_pos;
    if (threadIdx.x == 0) {
      found_pos = len;
    }
    __syncthreads();
    for (INDEX_T index = static_cast<INDEX_T>(threadIdx.x); index < len; index += static_cast<INDEX_T>(blockDim.x)) {
      if (weights_prefix_sum[index] > threshold && (index == 0 || weights_prefix_sum[index - 1] <= threshold)) {
        found_pos = index;
      }
    }
    __syncthreads();
    // a per-thread copy: every thread writing the shared value back while others read it raced (benign, but
    // racecheck-visible)
    const INDEX_T pos = min(found_pos, len - 1);
    if (pos == 0 || pos == len - 1) {
      // indices[pos], not pos: values is in input order and the sort lives in
      // the permutation, which every other read here applies.
      return values[indices[pos]];
    }
    const VAL_T v1 = values[indices[pos - 1]];
    const VAL_T v2 = values[indices[pos]];
    const REDUCE_WEIGHT_T cdf_gap = weights_prefix_sum[pos] - weights_prefix_sum[pos - 1];
    // Matches WeightedPercentileFun: a gap below 1 leaves the lower value
    // rather than interpolating across it.
    if (cdf_gap >= 1.0) {
      return static_cast<VAL_T>((threshold - weights_prefix_sum[pos - 1]) / cdf_gap * (v2 - v1) + v1);
    }
    return v1;
  }
}

namespace detail {

template <typename VAL_T, typename INDEX_T, bool ASCENDING>
__global__ void PercentileSingleBlockRadixKernel(const VAL_T* values,
                                                 const double alpha,
                                                 const INDEX_T len,
                                                 VAL_T* out_value,
                                                 INDEX_T* fallback_flag) {
  const double float_pos = (1.0 - alpha) * static_cast<double>(len - 1);
  if (!isfinite(float_pos)) {
    if (threadIdx.x == 0) {
      *fallback_flag = static_cast<INDEX_T>(1);
    }
    return;
  }
  const INDEX_T pos = static_cast<INDEX_T>(float_pos) + 1;
  bool need_two = false;
  INDEX_T r_lo = 0;
  if (pos < 1) {
    r_lo = ASCENDING ? static_cast<INDEX_T>(0) : (len - 1);
  } else if (pos >= len) {
    r_lo = ASCENDING ? (len - 1) : static_cast<INDEX_T>(0);
  } else {
    need_two = true;
    r_lo = ASCENDING ? (pos - 1) : (len - 1 - pos);
  }
  bool needs_fallback = false;
  VAL_T val_lo = static_cast<VAL_T>(0);
  VAL_T val_hi = static_cast<VAL_T>(0);
  RadixSelectDevice<VAL_T, INDEX_T>(values, len, need_two, r_lo, &needs_fallback, &val_lo, &val_hi);
  if (threadIdx.x == 0) {
    *fallback_flag = needs_fallback ? static_cast<INDEX_T>(1) : static_cast<INDEX_T>(0);
    if (!needs_fallback) {
      if (!need_two) {
        *out_value = val_lo;
      } else {
        const double bias = float_pos - static_cast<double>(pos - 1);
        const VAL_T v1 = ASCENDING ? val_lo : val_hi;
        const VAL_T v2 = ASCENDING ? val_hi : val_lo;
        *out_value = static_cast<VAL_T>(v1 - (v1 - v2) * bias);
      }
    }
  }
}

template <typename WEIGHT_T, typename INDEX_T>
__global__ void CountPositiveWeightTilesKernel(const WEIGHT_T* __restrict__ weights,
                                               const INDEX_T len,
                                               const int num_blocks,
                                               INDEX_T* __restrict__ block_counts) {
  constexpr int kThreads = 256;
  __shared__ INDEX_T s_warp[kThreads / 32];
  const int b = static_cast<int>(blockIdx.x);
  const int64_t tile_start = (static_cast<int64_t>(b) * static_cast<int64_t>(len)) / num_blocks;
  const int64_t tile_end = (static_cast<int64_t>(b + 1) * static_cast<int64_t>(len)) / num_blocks;
  INDEX_T local_cnt = 0;
  for (int64_t idx = tile_start + static_cast<int64_t>(threadIdx.x); idx < tile_end; idx += kThreads) {
    if (weights[static_cast<INDEX_T>(idx)] > static_cast<WEIGHT_T>(0)) {
      ++local_cnt;
    }
  }
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_cnt += __shfl_down_sync(0xffffffffu, local_cnt, off);
  }
  if (lane == 0) {
    s_warp[warp] = local_cnt;
  }
  __syncthreads();
  if (warp == 0) {
    constexpr int kWarps = kThreads / 32;
    INDEX_T v = (lane < kWarps) ? s_warp[lane] : 0;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0) {
      block_counts[b] = v;
    }
  }
}

template <typename INDEX_T>
__global__ void ScanPositiveWeightTilesKernel(const INDEX_T* __restrict__ block_counts,
                                              const int num_blocks,
                                              INDEX_T* __restrict__ block_offsets) {
  if (blockIdx.x == 0u && threadIdx.x == 0u) {
    INDEX_T running = 0;
    for (int b = 0; b < num_blocks; ++b) {
      block_offsets[b] = running;
      running += block_counts[b];
    }
    block_offsets[num_blocks] = running;
  }
}

template <typename VAL_T, typename WEIGHT_T, typename INDEX_T>
__global__ void CompactPositiveWeightTilesKernel(const VAL_T* __restrict__ values,
                                                 const WEIGHT_T* __restrict__ weights,
                                                 const INDEX_T len,
                                                 const int num_blocks,
                                                 const INDEX_T* __restrict__ block_offsets,
                                                 VAL_T* __restrict__ out_values,
                                                 WEIGHT_T* __restrict__ out_weights) {
  constexpr int kThreads = 256;
  static_assert(kThreads <= 1024, "Warp counts must fit inside one warp.");
  __shared__ INDEX_T s_warp_cnt[kThreads / 32];
  __shared__ INDEX_T s_chunk_total;
  const int b = static_cast<int>(blockIdx.x);
  const int64_t tile_start = (static_cast<int64_t>(b) * static_cast<int64_t>(len)) / num_blocks;
  const int64_t tile_end = (static_cast<int64_t>(b + 1) * static_cast<int64_t>(len)) / num_blocks;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  INDEX_T write_base = block_offsets[b];
  for (int64_t chunk_start = tile_start; chunk_start < tile_end; chunk_start += kThreads) {
    const int64_t idx = chunk_start + static_cast<int64_t>(threadIdx.x);
    bool keep = false;
    VAL_T val = static_cast<VAL_T>(0);
    WEIGHT_T w = static_cast<WEIGHT_T>(0);
    if (idx < tile_end) {
      w = weights[static_cast<INDEX_T>(idx)];
      if (w > static_cast<WEIGHT_T>(0)) {
        keep = true;
        val = values[static_cast<INDEX_T>(idx)];
      }
    }
    const unsigned int ballot = __ballot_sync(0xffffffffu, keep);
    const INDEX_T lane_off = static_cast<INDEX_T>(__popc(ballot & ((1u << lane) - 1u)));
    if (lane == 0) {
      s_warp_cnt[warp] = static_cast<INDEX_T>(__popc(ballot));
    }
    __syncthreads();
    if (warp == 0) {
      INDEX_T v = (lane < (kThreads / 32)) ? s_warp_cnt[lane] : 0;
      #pragma unroll
      for (int off = 1; off < (kThreads / 32); off <<= 1) {
        const INDEX_T prev = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) {
          v += prev;
        }
      }
      if (lane < (kThreads / 32)) {
        s_warp_cnt[lane] = v;
      }
      if (lane == (kThreads / 32) - 1) {
        s_chunk_total = v;
      }
    }
    __syncthreads();
    if (keep) {
      const INDEX_T warp_off = (warp > 0) ? s_warp_cnt[warp - 1] : 0;
      const INDEX_T dst = write_base + warp_off + lane_off;
      out_values[dst] = val;
      out_weights[dst] = w;
    }
    write_base += s_chunk_total;
    __syncthreads();
  }
}

}  // namespace detail

template <typename VAL_T, typename INDEX_T, typename WEIGHT_T, typename WEIGHT_REDUCE_T, bool ASCENDING, bool USE_WEIGHT>
void PercentileGlobal(const VAL_T* values,
                      const WEIGHT_T* weights,
                      INDEX_T* indices,
                      WEIGHT_REDUCE_T* weights_prefix_sum,
                      WEIGHT_REDUCE_T* weights_prefix_sum_buffer,
                      const double alpha,
                      const INDEX_T len,
                      VAL_T* cuda_out_value,
                      VAL_T* compact_values_buf = nullptr,
                      WEIGHT_T* compact_weights_buf = nullptr) {
  if (len <= 0) {
    SetCUDAMemory<VAL_T>(cuda_out_value, 0, 1, __FILE__, __LINE__);
    return;
  }
  const VAL_T* eff_values = values;
  const WEIGHT_T* eff_weights = weights;
  INDEX_T eff_len = len;
  CUDAVector<VAL_T> compact_values;
  CUDAVector<WEIGHT_T> compact_weights;
  if constexpr (USE_WEIGHT) {
    // Deterministically compact strictly positive-weight rows before sorting so zero-weight rows
    // never influence weighted CDF interpolation or stable tie-break order (matching CPU WeightedPercentileFun).
    constexpr int kThreads = 256;
    const int num_blocks = std::min(1024, std::max(1, CUDABlockCount(static_cast<int64_t>(len), kThreads)));
    CUDAVector<INDEX_T> block_counts(static_cast<size_t>(num_blocks));
    CUDAVector<INDEX_T> block_offsets(static_cast<size_t>(num_blocks) + 1u);
    detail::CountPositiveWeightTilesKernel<WEIGHT_T, INDEX_T><<<num_blocks, kThreads>>>(
        weights, len, num_blocks, block_counts.RawData());
    detail::ScanPositiveWeightTilesKernel<INDEX_T><<<1, 1>>>(
        block_counts.RawDataReadOnly(), num_blocks, block_offsets.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    INDEX_T active_len = 0;
    CopyFromCUDADeviceToHost<INDEX_T>(&active_len, block_offsets.RawDataReadOnly() + num_blocks, 1, __FILE__, __LINE__);
    if (active_len <= 0) {
      SetCUDAMemory<VAL_T>(cuda_out_value, 0, 1, __FILE__, __LINE__);
      return;
    }
    if (active_len < len) {
      VAL_T* out_vals = compact_values_buf;
      if (out_vals == nullptr) {
        compact_values.Resize(static_cast<size_t>(active_len));
        out_vals = compact_values.RawData();
      }
      WEIGHT_T* out_ws = compact_weights_buf;
      if (out_ws == nullptr) {
        compact_weights.Resize(static_cast<size_t>(active_len));
        out_ws = compact_weights.RawData();
      }
      detail::CompactPositiveWeightTilesKernel<VAL_T, WEIGHT_T, INDEX_T><<<num_blocks, kThreads>>>(
          values, weights, len, num_blocks, block_offsets.RawDataReadOnly(),
          out_vals, out_ws);
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      eff_values = out_vals;
      eff_weights = out_ws;
      eff_len = active_len;
    }
  }
  if (eff_len == 1) {
    CopyFromCUDADeviceToCUDADevice<VAL_T>(cuda_out_value, eff_values, 1, __FILE__, __LINE__);
    return;
  }
  if constexpr (!USE_WEIGHT && detail::RadixKeyTraits<VAL_T>::kSupported) {
    using Traits = detail::RadixKeyTraits<VAL_T>;
    using KeyT = typename Traits::KeyT;
    using StateT = detail::RadixGlobalState<KeyT>;
    constexpr INDEX_T kSingleBlockLimit = 4096;
    if (eff_len <= kSingleBlockLimit && indices != nullptr) {
      detail::PercentileSingleBlockRadixKernel<VAL_T, INDEX_T, ASCENDING><<<1, BITONIC_SORT_NUM_ELEMENTS / 2>>>(
        eff_values, alpha, eff_len, cuda_out_value, indices);
      INDEX_T host_fallback = 0;
      CopyFromCUDADeviceToHost<INDEX_T>(&host_fallback, indices, 1, __FILE__, __LINE__);
      if (host_fallback == 0) {
        return;
      }
      // NaN, non-finite float_pos, or mixed -0/+0: fall back to BitonicArgSortGlobal + PercentileGlobalKernel.
    } else if (indices != nullptr &&
               static_cast<uint64_t>(eff_len) <= 0x7FFFFFFFULL &&
               static_cast<size_t>(eff_len) * sizeof(INDEX_T) >= sizeof(StateT) + alignof(StateT)) {
      const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(indices);
      const uintptr_t aligned_addr = (raw_addr + alignof(StateT) - 1) & ~(alignof(StateT) - 1);
      StateT* state = reinterpret_cast<StateT*>(aligned_addr);
      constexpr int kBlockSize = 256;
      const int num_blocks = std::min(CUDABlockCount(static_cast<int64_t>(eff_len), kBlockSize), 512);
      detail::RadixGlobalInitKernel<VAL_T, INDEX_T, ASCENDING><<<1, 256>>>(state, alpha, eff_len);
      for (int pass = Traits::kNumPasses - 1; pass >= 0; --pass) {
        detail::RadixGlobalHistPassKernel<VAL_T, INDEX_T><<<num_blocks, kBlockSize>>>(eff_values, eff_len, state, pass);
        detail::RadixGlobalSelectBucketKernel<VAL_T><<<1, 256>>>(state, pass);
      }
      detail::RadixGlobalSplitMinMaxKernel<VAL_T, INDEX_T><<<num_blocks, kBlockSize>>>(eff_values, eff_len, state);
      detail::RadixGlobalFinalizeKernel<VAL_T, INDEX_T, ASCENDING><<<1, 1>>>(state, alpha, eff_len, cuda_out_value);
      uint32_t host_has_nan = 0U;
      CopyFromCUDADeviceToHost<uint32_t>(&host_has_nan, &state->has_nan, 1, __FILE__, __LINE__);
      if (host_has_nan == 0U) {
        return;
      }
      // NaN, non-finite float_pos, or mixed -0/+0: fall back to BitonicArgSortGlobal + PercentileGlobalKernel.
    }
  }
  BitonicArgSortGlobal<VAL_T, INDEX_T, ASCENDING, /*STABLE=*/USE_WEIGHT>(eff_values, indices, eff_len);
  SynchronizeCUDADevice(__FILE__, __LINE__);
  if (USE_WEIGHT) {
    GlobalInclusiveArgPrefixSum<WEIGHT_T, WEIGHT_REDUCE_T, INDEX_T>(indices, eff_weights, weights_prefix_sum, weights_prefix_sum_buffer, static_cast<size_t>(eff_len));
  }
  SynchronizeCUDADevice(__FILE__, __LINE__);
  PercentileGlobalKernel<VAL_T, INDEX_T, WEIGHT_T, WEIGHT_REDUCE_T, ASCENDING, USE_WEIGHT><<<1, GLOBAL_PREFIX_SUM_BLOCK_SIZE>>>(eff_values, eff_weights, indices, weights_prefix_sum, alpha, eff_len, cuda_out_value);
  SynchronizeCUDADevice(__FILE__, __LINE__);
}

}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_INCLUDE_FALCATA_CUDA_CUDA_ALGORITHMS_HPP_
