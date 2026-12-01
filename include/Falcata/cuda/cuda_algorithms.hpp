/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 * Modifications Copyright(C) 2023 Advanced Micro Devices, Inc. All rights reserved.
 */

#ifndef FALCATA_INCLUDE_FALCATA_CUDA_CUDA_ALGORITHMS_HPP_
#define FALCATA_INCLUDE_FALCATA_CUDA_CUDA_ALGORITHMS_HPP_

#ifdef USE_CUDA

#ifndef USE_ROCM
#include <cuda.h>
#include <cuda_runtime.h>
#endif
#include <stdio.h>

#include <Falcata/bin.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/cuda/cuda_rocm_interop.h>
#include <Falcata/utils/log.h>

#include <algorithm>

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
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
      value = max(value, __shfl_down_sync(mask, value, offset));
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
    value = (warpLane < num_warp ? shared_mem_buffer[warpLane] : 0);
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

// Match ShuffleReduceMinWarp / ShuffleReduceMaxWarp comparison semantics (including NaN handling).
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
  data_size_t* out_indices);

template <typename VAL_T, typename INDEX_T, bool ASCENDING>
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

template <typename VAL_T, typename INDEX_T, typename WEIGHT_T, typename WEIGHT_REDUCE_T, bool ASCENDING, bool USE_WEIGHT>
void PercentileGlobal(const VAL_T* values,
                      const WEIGHT_T* weights,
                      INDEX_T* indices,
                      WEIGHT_REDUCE_T* weights_prefix_sum,
                      WEIGHT_REDUCE_T* weights_prefix_sum_buffer,
                      const double alpha,
                      const INDEX_T len,
                      VAL_T* cuda_out_value) {
  if (len <= 1) {
    CopyFromCUDADeviceToCUDADevice<VAL_T>(cuda_out_value, values, 1, __FILE__, __LINE__);
    return;
  }
  BitonicArgSortGlobal<VAL_T, INDEX_T, ASCENDING>(values, indices, len);
  SynchronizeCUDADevice(__FILE__, __LINE__);
  if (USE_WEIGHT) {
    GlobalInclusiveArgPrefixSum<WEIGHT_T, WEIGHT_REDUCE_T, INDEX_T>(indices, weights, weights_prefix_sum, weights_prefix_sum_buffer, static_cast<size_t>(len));
  }
  SynchronizeCUDADevice(__FILE__, __LINE__);
  PercentileGlobalKernel<VAL_T, INDEX_T, WEIGHT_T, WEIGHT_REDUCE_T, ASCENDING, USE_WEIGHT><<<1, GLOBAL_PREFIX_SUM_BLOCK_SIZE>>>(values, weights, indices, weights_prefix_sum, alpha, len, cuda_out_value);
  SynchronizeCUDADevice(__FILE__, __LINE__);
}

template <typename VAL_T, typename INDEX_T, typename WEIGHT_T, typename REDUCE_WEIGHT_T, bool ASCENDING, bool USE_WEIGHT>
__device__ VAL_T PercentileDevice(const VAL_T* values,
                                  const WEIGHT_T* weights,
                                  INDEX_T* indices,
                                  REDUCE_WEIGHT_T* weights_prefix_sum,
                                  const double alpha,
                                  const INDEX_T len) {
  if (len <= 1) {
    return values[0];
  }
  if (!USE_WEIGHT) {
    BitonicArgSortDevice<VAL_T, INDEX_T, ASCENDING, BITONIC_SORT_NUM_ELEMENTS / 2, 10>(values, indices, len);
    const double float_pos = (1.0 - alpha) * static_cast<double>(len - 1);
    const INDEX_T pos = static_cast<INDEX_T>(float_pos) + 1;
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
    BitonicArgSortDevice<VAL_T, INDEX_T, ASCENDING, BITONIC_SORT_NUM_ELEMENTS / 4, 9>(values, indices, len);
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

}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_INCLUDE_FALCATA_CUDA_CUDA_ALGORITHMS_HPP_
