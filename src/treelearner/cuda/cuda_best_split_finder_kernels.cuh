/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_TREELEARNER_CUDA_CUDA_BEST_SPLIT_FINDER_KERNELS_CUH_
#define FALCATA_TREELEARNER_CUDA_CUDA_BEST_SPLIT_FINDER_KERNELS_CUH_

#ifdef USE_CUDA

#include "cuda_best_split_finder.hpp"
#include "cuda_best_split_finder_common.cuh"

#include <algorithm>
#include <cfloat>
#include <cstring>
#include <type_traits>
#include <vector>

#include <Falcata/cuda/cuda_algorithms.hpp>

#include "cuda_pdl_launch.hpp"
#include "cuda_round_int.cuh"

namespace Falcata {

/*! \brief histogram entry read of the non-quantized find kernels: the storage
 *  is float pairs in the fp32 histogram mode (FALCATA_FP32_HIST) and hist_t
 *  (double) pairs otherwise; the pointer is pre-offset in the right units by
 *  the caller. */
template <typename GAIN_T>
__device__ __forceinline__ GAIN_T ReadHistEntry(const hist_t* ptr, const unsigned int index, const bool fp32_hist) {
  return fp32_hist ? static_cast<GAIN_T>(reinterpret_cast<const float*>(ptr)[index]) :
    static_cast<GAIN_T>(ptr[index]);
}

/*! \brief per-task feature histogram pointer: hist_in_leaf is the leaf slot
 *  base in either layout; the task offset advances in the storage's own
 *  element width. */
__device__ __forceinline__ const hist_t* FeatureHistPtr(const hist_t* hist_in_leaf, const uint32_t hist_offset, const bool fp32_hist) {
  return fp32_hist ?
    reinterpret_cast<const hist_t*>(reinterpret_cast<const float*>(hist_in_leaf) + (hist_offset << 1)) :
    hist_in_leaf + (hist_offset << 1);
}

// Single-pass bitmask version of SequentialCategoricalGroupAccepted for
// num_thresholds <= 64: run once in lane 0 so every thread reads bit `i`
// instead of replaying the O(K) loop K times in parallel. Bit j is 1 iff
// SequentialCategoricalGroupAccepted(..., j, ...) returns true.
template <typename PREFIX_PTR_T>
__device__ __forceinline__ uint64_t ComputeCategoricalGroupAcceptedMask(
  const PREFIX_PTR_T sum_left_hessian_prefix,
  const data_size_t* left_count_prefix,
  const int num_thresholds,
  const data_size_t num_data,
  const double sum_hessians,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const int min_data_per_group,
  const int hess_stride = 1,
  const int cnt_stride = 1) {
  uint64_t mask = 0ull;
  data_size_t last_accepted_left_count = 0;
  for (int j = 0; j < num_thresholds; ++j) {
    const double sum_left_hessian = sum_left_hessian_prefix[j * hess_stride];
    const data_size_t left_count = left_count_prefix[j * cnt_stride];
    if (left_count < min_data_in_leaf || sum_left_hessian < min_sum_hessian_in_leaf) {
      continue;
    }
    const data_size_t right_count = num_data - left_count;
    if (right_count < min_data_in_leaf || right_count < min_data_per_group) {
      break;
    }
    const double sum_right_hessian = sum_hessians - sum_left_hessian;
    if (sum_right_hessian < min_sum_hessian_in_leaf) {
      break;
    }
    if (left_count - last_accepted_left_count < min_data_per_group) {
      continue;
    }
    last_accepted_left_count = left_count;
    mask |= (1ull << j);
  }
  return mask;
}

// ----- RANDOM categorical search (cat_random_search) -------------------------
// Draws for the RANDOM search come from a SplitMix64 stream, not from
// CUDARandom: CUDARandom is an LCG whose low bits carry short periods, and the
// trials run one per thread, so a single shared LCG could not feed them
// independently. The block's CUDARandom is drawn ONCE, by thread 0, to seed the
// node; every trial stream is then mixed from that seed and its own trial
// index, which makes a trial's subset a pure function of (node seed, trial) and
// so re-drawable by the winning thread at write-out.
__device__ __forceinline__ uint64_t CatSplitMix64(uint64_t* state) {
  uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t CatTrialSeed(const unsigned int node_seed, const int trial) {
  return (static_cast<uint64_t>(node_seed) << 32) ^
         (static_cast<uint64_t>(static_cast<uint32_t>(trial)) * 0x9E3779B97F4A7C15ULL);
}

// Subset size, uniform over [1, max_num_cat] -- max_num_cat is the same cap the
// exact search puts on its prefix length. Including each category with
// probability 1/2 instead would put every subset of a high-cardinality feature
// over that cap, and the feature would never split at all.
__device__ __forceinline__ int CatTrialSubsetSize(uint64_t* state, const int max_num_cat) {
  return 1 + static_cast<int>(CatSplitMix64(state) % static_cast<uint64_t>(max_num_cat));
}

// One step of Knuth's selection sampling (Algorithm S): take the next candidate
// with probability remaining_needed / remaining_cand. A whole pass draws a
// uniformly random subset of exactly the requested size -- the same
// distribution as CPU's partial Fisher-Yates -- in ascending candidate order
// and with no per-thread scratch, which a shuffled pool copy would need (the
// candidate list runs to thousands of categories, far past a thread's budget).
__device__ __forceinline__ bool CatCandidateSelected(uint64_t* state,
                                                     const int remaining_cand,
                                                     const int remaining_needed) {
  return CatSplitMix64(state) % static_cast<uint64_t>(remaining_cand) <
         static_cast<uint64_t>(remaining_needed);
}

// CPU-order inclusive prefix sum: one thread accumulates lanes 0..i
// sequentially, bit-matching the CPU finder's threshold scan. The shuffle
// scan's tree-shaped addition order is not bit-equal to sequential
// accumulation, and on plateau (cancellation-noise) gains those low bits
// decide the argmax -- device-vs-host parity needs the same bits, not the
// same tolerance class. Serving the fp64 gain path only: quantized prefixes
// are integer (order-invariant) and fp32 gain mode holds no parity contract,
// so both keep the parallel scan.
template <typename T>
__device__ __forceinline__ T SequentialPrefixSum(T value, T* row_buffer) {
  __syncthreads();  // previous users of row_buffer may still be reading
  row_buffer[threadIdx.x] = value;
  __syncthreads();
  if (threadIdx.x == 0) {
    T acc = row_buffer[0];
    for (unsigned int i = 1; i < blockDim.x; ++i) {
      acc += row_buffer[i];
      row_buffer[i] = acc;
    }
  }
  __syncthreads();
  return row_buffer[threadIdx.x];
}

// Two CPU-order scans in one pass, one chain per lane: lane 0 folds a and
// lane 1 folds b, so every fold step is ONE warp instruction serving both
// chains. A reduced-rate fp64 pipe (1/64 of fp32 on consumer parts) charges a
// warp instruction its full issue cost however few lanes are active, so the
// pair costs what one chain does. The staging interleaves the chains (a at
// [2i], b at [2i + 1]) so the two lanes' accesses of a step fall in distinct
// banks. len bounds the fold at the lanes the caller actually reads (trailing
// lanes then keep their own deposit, which the callers' bin-range guards
// never read); row_buffer holds 2 * blockDim.x elements.
template <typename T>
__device__ __forceinline__ void SequentialPrefixSumPair(
    T* value_a, T* value_b, T* row_buffer, const unsigned int len) {
  __syncthreads();  // previous users of row_buffer may still be reading
  row_buffer[2 * threadIdx.x] = *value_a;
  row_buffer[2 * threadIdx.x + 1] = *value_b;
  __syncthreads();
  if (threadIdx.x < 2) {
    T* chain = row_buffer + threadIdx.x;
    T acc = chain[0];
    const unsigned int bound = len < blockDim.x ? len : blockDim.x;
    #pragma unroll 4
    for (unsigned int i = 1; i < bound; ++i) {
      acc += chain[2 * i];
      chain[2 * i] = acc;
    }
  }
  __syncthreads();
  *value_a = row_buffer[2 * threadIdx.x];
  *value_b = row_buffer[2 * threadIdx.x + 1];
}

// CPU-order in-place inclusive scan over a global-memory row (the
// GlobalMemory finder's fp64 buffers, features wider than one block): chunks
// are staged through shared memory (coalesced), one thread folds each chunk
// carrying the running sum, so the fold order is exactly CPU's sequential
// accumulation at staging speed. Integer count prefixes stay on the parallel
// GlobalMemoryPrefixSum (order-invariant).
template <typename T>
__device__ __forceinline__ void GlobalMemorySequentialPrefixSum(T* array, const size_t len) {
  constexpr unsigned int kSeqScanChunk = 256;
  __shared__ T seq_scan_stage[kSeqScanChunk];
  __shared__ T seq_scan_carry;
  if (threadIdx.x == 0) {
    seq_scan_carry = 0;
  }
  for (size_t chunk_start = 0; chunk_start < len; chunk_start += kSeqScanChunk) {
    const unsigned int chunk = static_cast<unsigned int>(
      min(static_cast<size_t>(kSeqScanChunk), len - chunk_start));
    __syncthreads();
    for (unsigned int i = threadIdx.x; i < chunk; i += blockDim.x) {
      seq_scan_stage[i] = array[chunk_start + i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      T acc = seq_scan_carry;
      for (unsigned int i = 0; i < chunk; ++i) {
        acc += seq_scan_stage[i];
        seq_scan_stage[i] = acc;
      }
      seq_scan_carry = acc;
    }
    __syncthreads();
    for (unsigned int i = threadIdx.x; i < chunk; i += blockDim.x) {
      array[chunk_start + i] = seq_scan_stage[i];
    }
  }
  __syncthreads();
}

// CPU-order sequential subtraction of a feature's raw histogram out of the
// leaf totals (the GlobalMemory finder's NA_AS_MISSING head). CPU seeds the
// "missing" pseudo-bin with the totals and subtracts every real bin in
// ASCENDING bin order (feature_histogram.hpp, NA_AS_MISSING && offset == 1),
// so a tree-shaped reduce of the bins followed by one subtraction lands on
// different low bits. Chunks are staged through shared memory (coalesced) and
// one thread folds each chunk, the same shape as
// GlobalMemorySequentialPrefixSum.
__device__ __forceinline__ void GlobalMemorySequentialSubtractPair(
    const hist_t* hist, const uint32_t num_bins, double* grad, double* hess) {
  constexpr unsigned int kSeqSubChunk = 256;
  __shared__ double seq_sub_stage[2 * kSeqSubChunk];
  __shared__ double seq_sub_acc_grad;
  __shared__ double seq_sub_acc_hess;
  if (threadIdx.x == 0) {
    seq_sub_acc_grad = *grad;
    seq_sub_acc_hess = *hess;
  }
  for (uint32_t chunk_start = 0; chunk_start < num_bins; chunk_start += kSeqSubChunk) {
    const unsigned int chunk = static_cast<unsigned int>(
      min(static_cast<uint32_t>(kSeqSubChunk), num_bins - chunk_start));
    __syncthreads();
    for (unsigned int i = threadIdx.x; i < chunk; i += blockDim.x) {
      const unsigned int bin_offset = (chunk_start + i) << 1;
      seq_sub_stage[i] = hist[bin_offset];
      seq_sub_stage[kSeqSubChunk + i] = hist[bin_offset + 1];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      double acc_g = seq_sub_acc_grad;
      double acc_h = seq_sub_acc_hess;
      for (unsigned int i = 0; i < chunk; ++i) {
        acc_g -= seq_sub_stage[i];
        acc_h -= seq_sub_stage[kSeqSubChunk + i];
      }
      seq_sub_acc_grad = acc_g;
      seq_sub_acc_hess = acc_h;
    }
  }
  __syncthreads();
  *grad = seq_sub_acc_grad;
  *hess = seq_sub_acc_hess;
}

// ReduceBestGain for the numerical threshold scan. A found gain there is
// current_gain - min_gain_shift with current_gain > min_gain_shift, so it is
// positive. When every found gain of the block is also finite, the fp64
// reduction's zero tie tolerance makes its result the exact maximum of (found,
// gain, then lower thread index), and positive finite doubles order as their
// bit patterns: the fp64 specialization reduces 64-bit integer keys of the same
// order instead of issuing fp64 compares, fmax and the tolerance multiply at
// every shuffle step (fp64 pipe work on parts with 1/64-rate fp64). A block
// holding a non-finite found gain keeps the fp64 reduction and its NaN-tolerance
// semantics. The fp32 gain mode keeps its tolerance band through ReduceBestGain.
// Like ReduceBestGain, the result is valid in thread 0; the caller keeps the
// leading barrier.
template <typename GAIN_T>
__device__ __forceinline__ uint32_t ReduceBestThresholdGain(GAIN_T gain, bool found, uint32_t thread_index,
    GAIN_T* shared_gain_buffer, bool* shared_found_buffer, uint32_t* shared_thread_index_buffer) {
  return ReduceBestGain(gain, found, thread_index, shared_gain_buffer, shared_found_buffer, shared_thread_index_buffer);
}

template <>
__device__ __forceinline__ uint32_t ReduceBestThresholdGain<double>(double gain, bool found, uint32_t thread_index,
    double* shared_gain_buffer, bool* shared_found_buffer, uint32_t* shared_thread_index_buffer) {
  constexpr uint64_t kExponentMask = 0x7ff0000000000000ULL;
  const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(gain));
  if (__syncthreads_or(found && (bits & kExponentMask) == kExponentMask)) {
    return ReduceBestGain(gain, found, thread_index, shared_gain_buffer, shared_found_buffer,
                          shared_thread_index_buffer);
  }
  // not found -> key 0, below every positive gain's bit pattern
  uint64_t key = found ? bits : 0ULL;
  uint32_t index = thread_index;
  const uint32_t mask = 0xffffffff;
  for (uint32_t offset = warpSize / 2; offset > 0; offset >>= 1) {
    const uint64_t other_key = __shfl_down_sync(mask, key, offset);
    const uint32_t other_index = __shfl_down_sync(mask, index, offset);
    if (other_key > key || (other_key == key && other_index < index)) {
      key = other_key;
      index = other_index;
    }
  }
  const uint32_t warpID = threadIdx.x / warpSize;
  const uint32_t warpLane = threadIdx.x % warpSize;
  uint64_t* shared_key_buffer = reinterpret_cast<uint64_t*>(shared_gain_buffer);
  if (warpLane == 0) {
    shared_key_buffer[warpID] = key;
    shared_thread_index_buffer[warpID] = index;
  }
  __syncthreads();
  if (warpID == 0) {
    const uint32_t num_warp = blockDim.x / warpSize;
    key = warpLane < num_warp ? shared_key_buffer[warpLane] : 0ULL;
    index = warpLane < num_warp ? shared_thread_index_buffer[warpLane] : 0;
    for (uint32_t offset = warpSize / 2; offset > 0; offset >>= 1) {
      const uint64_t other_key = __shfl_down_sync(mask, key, offset);
      const uint32_t other_index = __shfl_down_sync(mask, index, offset);
      if (other_key > key || (other_key == key && other_index < index)) {
        key = other_key;
        index = other_index;
      }
    }
  }
  return index;
}

// Certified fp32 bounds of the fp64 split gain GetSplitGainsReg<USE_REG, double>:
// guarantees lo <= exact fp64 gain <= hi (or leaves *lo = -INFINITY, *hi = INFINITY outside
// the guarded normal range, so out-of-range candidates are never pruned and never raise best_lo).
//
// 1. !use_smoothing (plain, L1, and/or max_delta_step > 0):
//    g_eff = use_l1 ? ThresholdL1(g, l1) : g (exact fp64 -- zero L1 cancellation before rounding
//    to fp32), d = h + l2 > 0, M = max_delta_step.
//    - Uncapped (M <= 0 or |g_eff| <= M * d): leaf gain = g_eff^2 / d >= 0.
//    - Capped (M > 0 and |g_eff| > M * d): leaf gain = 2 * M * |g_eff| - M^2 * d >= M * |g_eff|
//      (C^1 continuous at |g_eff| = M * d; subtraction cancellation bounded by 2x).
//    Within [2^-40, 2^40] (or exact 0 for g_eff), every intermediate is strictly normal fp32 and
//    both leaf gains are non-negative, so fp32 relative error is < 2^-19 and fp64 error < 2^-50;
//    kRelMargin = 2^-16 certifies [lo, hi].
//
// 2. use_smoothing (path_smooth > 0, with optional L1 and/or max_delta_step > 0):
//    w = alpha * w_raw + (1 - alpha) * parent_output, alpha = r / (r + 1), r = count / path_smooth,
//    w_raw = clamp(-g_eff / d, -M, M), leaf gain L = -(2 * g_eff * w + d * w^2).
//    Because w and L can cancel arbitrarily (and L can be negative), error is bounded relative to
//    the triangle-inequality envelope M_leaf = 2 * |g_eff| * W_abs + d * W_abs^2 where
//    W_abs = |alpha * w_raw| + |(1 - alpha) * parent_output|. Within the guarded ranges every
//    intermediate is strictly normal fp32, so |L_32 - L_64| < 2^-18 * M_leaf;
//    margin = 2^-14 * (M_left + M_right) + 2^-30 certifies [lo, hi] across all signs.
__device__ __forceinline__ bool GainBoundOperandF32(const double g, float* g32) {
  const uint64_t magnitude = static_cast<uint64_t>(__double_as_longlong(g)) & 0x7fffffffffffffffULL;
  *g32 = __double2float_rn(g);
  const float a = fabsf(*g32);
  return magnitude == 0 || (a >= 0x1p-40f && a <= 0x1p40f);
}

__device__ __forceinline__ bool GainBoundDenominatorF32(const double h, const float l2, float* d32) {
  const float h32 = __double2float_rn(h);
  *d32 = __fadd_rn(h32, l2);
  return h32 >= 0x1p-40f && h32 <= 0x1p40f && *d32 <= 0x1p40f;
}

__device__ __forceinline__ float LeafGainF32NoSmooth(
    const float g, const float d, const bool has_cap, const float m32) {
  if (has_cap) {
    const float ag = fabsf(g);
    const float md = __fmul_rn(m32, d);
    if (ag > md) {
      return __fsub_rn(__fmul_rn(2.0f, __fmul_rn(m32, ag)), __fmul_rn(m32, md));
    }
  }
  return __fdiv_rn(__fmul_rn(g, g), d);
}

__device__ __forceinline__ bool LeafGainF32Smooth(
    const double g_in, const double h_in, const double l1, const float l2_32,
    const float ps32, const bool has_cap, const float m32,
    const data_size_t count, const float p32,
    float* gain_out, float* mag_out) {
  if (count <= 0 || count > (1 << 30)) {
    return false;
  }
  const double g_eff = (l1 > 0.0) ? SplitGainMath::ThresholdL1(g_in, l1) : g_in;
  const uint64_t g_mag = static_cast<uint64_t>(__double_as_longlong(g_eff)) & 0x7fffffffffffffffULL;
  const float g32 = __double2float_rn(g_eff);
  const float ag = fabsf(g32);
  if (g_mag != 0 && !(ag >= 0x1p-30f && ag <= 0x1p30f)) {
    return false;
  }
  const float h32 = __double2float_rn(h_in);
  const float d32 = __fadd_rn(h32, l2_32);
  if (!(h32 >= 0x1p-30f && h32 <= 0x1p30f && d32 <= 0x1p30f)) {
    return false;
  }
  float w_raw = __fdiv_rn(-g32, d32);
  if (has_cap && fabsf(w_raw) > m32) {
    w_raw = w_raw >= 0.0f ? m32 : -m32;
  }
  const float r = __fdiv_rn(static_cast<float>(count), ps32);
  const float rp1 = __fadd_rn(r, 1.0f);
  const float term1 = __fdiv_rn(__fmul_rn(w_raw, r), rp1);
  const float term2 = __fdiv_rn(p32, rp1);
  const float w = __fadd_rn(term1, term2);
  const float w_abs = __fadd_rn(fabsf(term1), fabsf(term2));
  if (w_abs != 0.0f && !(w_abs >= 0x1p-35f && w_abs <= 0x1p35f)) {
    return false;
  }
  const float t_lin = __fmul_rn(__fmul_rn(2.0f, g32), w);
  const float t_quad = __fmul_rn(__fmul_rn(d32, w), w);
  const float leaf_gain = -__fadd_rn(t_lin, t_quad);
  const float leaf_mag = __fadd_rn(__fmul_rn(__fmul_rn(2.0f, ag), w_abs),
                                   __fmul_rn(__fmul_rn(d32, w_abs), w_abs));
  if (!isfinite(leaf_gain) || !isfinite(leaf_mag)) {
    return false;
  }
  *gain_out = leaf_gain;
  *mag_out = leaf_mag;
  return true;
}

template <bool USE_REG>
__device__ __forceinline__ bool CanPruneSplitGainF32(
    const double lambda_l2, const double max_delta_step, const double path_smooth,
    const double parent_output, const double min_gain_shift, float* mg_out) {
  if (!(lambda_l2 >= 0.0)) {
    return false;
  }
  const bool has_cap = max_delta_step > 0.0;
  const float m32 = has_cap ? __double2float_rn(max_delta_step) : 0.0f;
  const bool use_smoothing = USE_REG && (path_smooth > 0.0);
  if (!use_smoothing) {
    if (!(min_gain_shift >= 0.0)) {
      return false;
    }
    if (has_cap && !(m32 >= 0x1p-40f && m32 <= 0x1p40f)) {
      return false;
    }
    const float l2_32 = __double2float_rn(lambda_l2);
    if (!(l2_32 <= 0x1p40f)) {
      return false;
    }
    *mg_out = (min_gain_shift >= 0x1p-40 && min_gain_shift <= 0x1p100) ?
      __double2float_rn(min_gain_shift) : 0.0f;
    return true;
  } else {
    if (!(min_gain_shift >= -0x1p60 && min_gain_shift <= 0x1p60)) {
      return false;
    }
    const float l2_32 = __double2float_rn(lambda_l2);
    if (!(l2_32 <= 0x1p30f)) {
      return false;
    }
    const float ps32 = __double2float_rn(path_smooth);
    if (!(ps32 >= 0x1p-20f && ps32 <= 0x1p20f)) {
      return false;
    }
    if (has_cap && !(m32 >= 0x1p-30f && m32 <= 0x1p30f)) {
      return false;
    }
    const uint64_t p_mag = static_cast<uint64_t>(__double_as_longlong(parent_output)) & 0x7fffffffffffffffULL;
    const float p32 = __double2float_rn(parent_output);
    const float ap = fabsf(p32);
    if (p_mag != 0 && !(ap >= 0x1p-30f && ap <= 0x1p30f)) {
      return false;
    }
    *mg_out = __double2float_rn(min_gain_shift);
    return true;
  }
}

// Relative cut below the best lower bound: a pruned threshold's fp64 gain is
// below (1 - 2^-20) times the maximum's, which keeps the two distinct after
// both subtract min_gain_shift (each subtraction rounds by at most 2^-53 of
// the maximum).
constexpr float kSplitGainCutMargin = 0x1p-20f;

template <bool USE_REG>
__device__ __forceinline__ float InitBestLoF32(
    const bool can_prune, const double path_smooth, const double min_gain_shift, const float mg_f) {
  if (!can_prune) {
    return -INFINITY;
  }
  if constexpr (!USE_REG) {
    (void)path_smooth;
    return (min_gain_shift >= 0x1p-40 && min_gain_shift <= 0x1p100) ? mg_f : -INFINITY;
  } else {
    if (!(path_smooth > 0.0)) {
      return (min_gain_shift >= 0x1p-40 && min_gain_shift <= 0x1p100) ? mg_f : -INFINITY;
    }
    return __fsub_rn(__fsub_rn(mg_f, __fmul_rn(fabsf(mg_f), 0x1p-18f)), 0x1p-30f);
  }
}

template <bool USE_REG>
__device__ __forceinline__ bool IsGainBoundPruned(
    const float bound_hi, const float best_lo, const float mg_f, const double path_smooth) {
  if constexpr (!USE_REG) {
    (void)mg_f;
    (void)path_smooth;
    return best_lo > 0.0f && bound_hi < __fsub_rn(best_lo, __fmul_rn(best_lo, kSplitGainCutMargin));
  } else {
    if (!(path_smooth > 0.0)) {
      return best_lo > 0.0f && bound_hi < __fsub_rn(best_lo, __fmul_rn(best_lo, kSplitGainCutMargin));
    }
    if (!(best_lo > -INFINITY)) {
      return false;
    }
    const float cut = __fsub_rn(
        __fsub_rn(best_lo, __fmul_rn(__fadd_rn(fabsf(best_lo), fabsf(mg_f)), kSplitGainCutMargin)),
        0x1p-28f);
    return bound_hi < cut;
  }
}

template <bool USE_REG = false>
__device__ __forceinline__ void SplitGainBoundsF32(
    const double sl_g, const double sl_h, const double sr_g, const double sr_h,
    const double l1, const float l2_32, const float ps32, const bool has_cap, const float m32,
    const data_size_t lc, const data_size_t rc, const float p32, const double path_smooth,
    float* lo, float* hi) {
  const bool use_smoothing = USE_REG && (path_smooth > 0.0);
  if (!use_smoothing) {
    constexpr float kRelMargin = 0x1p-16f;
    const double gl_eff = (USE_REG && l1 > 0.0) ? SplitGainMath::ThresholdL1(sl_g, l1) : sl_g;
    const double gr_eff = (USE_REG && l1 > 0.0) ? SplitGainMath::ThresholdL1(sr_g, l1) : sr_g;
    float gl, gr, dl, dr;
    if (!GainBoundOperandF32(gl_eff, &gl) || !GainBoundOperandF32(gr_eff, &gr) ||
        !GainBoundDenominatorF32(sl_h, l2_32, &dl) || !GainBoundDenominatorF32(sr_h, l2_32, &dr)) {
      return;
    }
    const float gain = __fadd_rn(LeafGainF32NoSmooth(gl, dl, has_cap, m32),
                                 LeafGainF32NoSmooth(gr, dr, has_cap, m32));
    const float margin = __fmul_rn(gain, kRelMargin);
    *lo = __fsub_rn(gain, margin);
    *hi = __fadd_rn(gain, margin);
  } else {
    constexpr float kSmoothRelMargin = 0x1p-14f;
    constexpr float kSmoothAbsMargin = 0x1p-30f;
    float gl_gain = 0.0f, gl_mag = 0.0f;
    float gr_gain = 0.0f, gr_mag = 0.0f;
    if (!LeafGainF32Smooth(sl_g, sl_h, l1, l2_32, ps32, has_cap, m32, lc, p32, &gl_gain, &gl_mag) ||
        !LeafGainF32Smooth(sr_g, sr_h, l1, l2_32, ps32, has_cap, m32, rc, p32, &gr_gain, &gr_mag)) {
      return;
    }
    const float gain = __fadd_rn(gl_gain, gr_gain);
    const float margin = __fadd_rn(__fmul_rn(__fadd_rn(gl_mag, gr_mag), kSmoothRelMargin), kSmoothAbsMargin);
    if (isfinite(gain) && isfinite(margin)) {
      *lo = __fsub_rn(gain, margin);
      *hi = __fadd_rn(gain, margin);
    }
  }
}

// Categorical split finders' FP32 gain bounds on SplitGainBoundsF32: their can_prune already excludes L1, smoothing,
// max_delta_step, RAND and MC, so those arguments are constants. l2 is the lambda_l2 of the path in use (the sorted
// path adds cat_l2) and l2_32 its fp32 rounding; outside l2 >= 0 and l2_32 <= 2^40 the bounds stay -inf / +inf, so
// nothing is pruned.
__device__ __forceinline__ void CatSplitGainBoundsF32(
    const double sl_g, const double sl_h, const double sr_g, const double sr_h,
    const double l2, const float l2_32, float* lo, float* hi) {
  if (!(l2 >= 0.0) || !(l2_32 <= 0x1p40f)) {
    return;
  }
  SplitGainBoundsF32<false>(sl_g, sl_h, sr_g, sr_h, /*l1=*/0.0, l2_32, /*ps32=*/0.0f, /*has_cap=*/false,
                            /*m32=*/0.0f, /*lc=*/0, /*rc=*/0, /*p32=*/0.0f, /*path_smooth=*/0.0, lo, hi);
}

// One-thread-per-(task, leaf) non-quantized fp64 numerical task scan shared by
// FindBestSplitsForLevelThreadKernel and FindBestSplitsForLeafThreadKernel.
// Keeps all 32 lanes of every warp executing independent CPU-order fp64 scans in
// lockstep (16x higher fp64 lane utilization than SequentialPrefixSumPair, zero
// per-bin shared memory, zero cross-warp barriers), while using certified fp32
// SplitGainBoundsF32 bounds to skip fp64 divisions on provably non-winning thresholds.
// Every arithmetic expression, scan order, tie-break (strict '>' in ascending
// position order), and child write-out matches FindBestSplitsForLeafKernelInner bit-for-bit.
__device__ __forceinline__ void ReadHistPairF64(
    const hist_t* ptr, const unsigned int bin_index, const bool fp32_hist,
    double* grad, double* hess) {
  if (fp32_hist) {
    const float2 gh = reinterpret_cast<const float2*>(ptr)[bin_index];
    *grad = static_cast<double>(gh.x);
    *hess = static_cast<double>(gh.y);
  } else {
    const double2 gh = reinterpret_cast<const double2*>(ptr)[bin_index];
    *grad = gh.x;
    *hess = gh.y;
  }
}

struct PendingCandidateF64 {
  bool active;
  float bound_hi;
  uint32_t threshold;
  double acc_grad;
  double acc_hess;
  data_size_t acc_cnt;
};

template <bool USE_REG>
__device__ __forceinline__ void FlushPendingCandidateF64(
    const bool reverse,
    const double sum_gradients, const double sum_hessians, const data_size_t num_data,
    const double lambda_l1, const double lambda_l2, const double path_smooth,
    const double max_delta_step, const double parent_output,
    const double min_gain_shift, const bool can_prune, const float mg_f,
    const float best_lo, PendingCandidateF64* pend,
    bool* best_found, double* best_gain, uint32_t* best_threshold,
    double* best_local_grad, double* best_local_hess, data_size_t* best_local_cnt) {
  if (!pend->active) {
    return;
  }
  pend->active = false;
  if (can_prune && IsGainBoundPruned<USE_REG>(pend->bound_hi, best_lo, mg_f, path_smooth)) {
    return;
  }
  const double sl_g = reverse ? (sum_gradients - pend->acc_grad) : pend->acc_grad;
  const double sl_h = reverse ? (sum_hessians - pend->acc_hess) : pend->acc_hess;
  const data_size_t lc = reverse ? (num_data - pend->acc_cnt) : pend->acc_cnt;
  const double sr_g = reverse ? pend->acc_grad : (sum_gradients - pend->acc_grad);
  const double sr_h = reverse ? pend->acc_hess : (sum_hessians - pend->acc_hess);
  const data_size_t rc = reverse ? pend->acc_cnt : (num_data - pend->acc_cnt);
  const double current_gain = CUDALeafSplits::GetSplitGainsReg<USE_REG, double>(
      sl_g, sl_h, sr_g, sr_h, lambda_l1, lambda_l2, path_smooth, max_delta_step,
      lc, rc, parent_output);
  if (current_gain > min_gain_shift) {
    const double gain = current_gain - min_gain_shift;
    if (!(*best_found) || gain > *best_gain) {
      *best_found = true;
      *best_gain = gain;
      *best_threshold = pend->threshold;
      *best_local_grad = pend->acc_grad;
      *best_local_hess = pend->acc_hess;
      *best_local_cnt = pend->acc_cnt;
    }
  }
}

template <bool USE_REG>
__device__ __forceinline__ void StepCandidateBufferedF64(
    const bool valid_cand, const bool reverse,
    const double sl_g, const double sl_h, const double sr_g, const double sr_h,
    const data_size_t lc, const data_size_t rc,
    const data_size_t min_data_in_leaf, const double min_sum_hessian_in_leaf,
    const double sum_gradients, const double sum_hessians, const data_size_t num_data,
    const double lambda_l1, const double lambda_l2, const double path_smooth,
    const double max_delta_step, const double parent_output,
    const double min_gain_shift, const bool can_prune, const float mg_f,
    const float l2_32, const float ps32, const bool has_cap, const float m32, const float p32,
    const uint32_t threshold, const double acc_grad, const double acc_hess,
    const data_size_t acc_cnt, float* best_lo, PendingCandidateF64* pend,
    bool* best_found, double* best_gain, uint32_t* best_threshold,
    double* best_local_grad, double* best_local_hess, data_size_t* best_local_cnt) {
  bool cand_survives = false;
  float bound_hi = INFINITY;
  if (valid_cand &&
      sl_h >= min_sum_hessian_in_leaf && lc >= min_data_in_leaf &&
      sr_h >= min_sum_hessian_in_leaf && rc >= min_data_in_leaf) {
    if (can_prune) {
      float bound_lo = -INFINITY;
      SplitGainBoundsF32<USE_REG>(
          sl_g, sl_h, sr_g, sr_h, lambda_l1, l2_32, ps32, has_cap, m32,
          lc, rc, p32, path_smooth, &bound_lo, &bound_hi);
      const bool pruned = IsGainBoundPruned<USE_REG>(bound_hi, *best_lo, mg_f, path_smooth);
      if (bound_lo > *best_lo) {
        *best_lo = bound_lo;
      }
      cand_survives = !pruned;
    } else {
      cand_survives = true;
    }
  }
  // Retroactive discard: if a newer bin raised best_lo above the buffered candidate's certified
  // upper bound, the buffered candidate can neither win nor tie, so drop it without ever issuing
  // an fp64 division. Along rising gain slopes this collapses the entire ramp to zero fp64 calls.
  if (can_prune && pend->active && IsGainBoundPruned<USE_REG>(pend->bound_hi, *best_lo, mg_f, path_smooth)) {
    pend->active = false;
  }
  // Warp-coalesced flush: when any active lane's 1-slot buffer is full and receives a second
  // surviving candidate, all lanes holding a buffered survivor evaluate fp64 GetSplitGains
  // together in lockstep (turning 1-lane-active fp64 warp instructions into full-warp work)
  // while strictly preserving each lane's ascending scan order.
  const bool need_flush = pend->active && cand_survives;
  const bool do_flush = can_prune ? __any_sync(__activemask(), need_flush) : need_flush;
  if (do_flush) {
    FlushPendingCandidateF64<USE_REG>(
        reverse, sum_gradients, sum_hessians, num_data,
        lambda_l1, lambda_l2, path_smooth, max_delta_step, parent_output,
        min_gain_shift, can_prune, mg_f, *best_lo, pend,
        best_found, best_gain, best_threshold,
        best_local_grad, best_local_hess, best_local_cnt);
  }
  if (cand_survives) {
    pend->active = true;
    pend->bound_hi = bound_hi;
    pend->threshold = threshold;
    pend->acc_grad = acc_grad;
    pend->acc_hess = acc_hess;
    pend->acc_cnt = acc_cnt;
  }
}

template <bool USE_REG>
__device__ __forceinline__ void ScanNumericalTaskF64(
    const hist_t* feature_hist_ptr,
    const bool fp32_hist,
    const SplitFindTask* task,
    const data_size_t min_data_in_leaf,
    const double min_sum_hessian_in_leaf,
    const double lambda_l1,
    const double lambda_l2,
    const double path_smooth,
    const double max_delta_step,
    const double sum_gradients,
    const double sum_hessians,
    const data_size_t num_data,
    const double parent_output,
    const double min_gain_shift,
    const double cnt_factor,
    CUDASplitInfo* out) {
  const bool reverse = task->reverse;
  const bool skip_default = task->skip_default_bin;
  const int default_bin = static_cast<int>(task->default_bin);
  const uint32_t num_bin = task->num_bin;
  const uint32_t mfb_offset = static_cast<uint32_t>(task->mfb_offset);
  const uint32_t fnb = num_bin - mfb_offset;
  const bool na_as_missing = task->na_as_missing;
  const bool na_missing_head = (!reverse && na_as_missing && mfb_offset == 1u);
  const bool use_l1 = USE_REG && (lambda_l1 > 0.0);
  const bool use_smoothing = USE_REG && (path_smooth > 0.0);
  float mg_f = 0.0f;
  const bool has_cap = max_delta_step > 0.0;
  // When max_delta_step caps the parent leaf itself, same-sign capped children form a flat
  // plateau at parent_gain where fp32 bounds prune ~0% of bins, while CalculateLeafOutput's
  // capped fast-path already computes exact gain with zero fp64 divisions.
  const double parent_g_eff = use_l1 ? SplitGainMath::ThresholdL1(sum_gradients, lambda_l1) : sum_gradients;
  const bool parent_capped = !use_smoothing && has_cap &&
      fabs(parent_g_eff) > (sum_hessians + lambda_l2) * max_delta_step;
  const bool can_prune = !parent_capped && CanPruneSplitGainF32<USE_REG>(
      lambda_l2, max_delta_step, path_smooth, parent_output, min_gain_shift, &mg_f);
  const float l2_32 = __double2float_rn(lambda_l2);
  const float m32 = has_cap ? __double2float_rn(max_delta_step) : 0.0f;
  const float ps32 = use_smoothing ? __double2float_rn(path_smooth) : 0.0f;
  const float p32 = use_smoothing ? __double2float_rn(parent_output) : 0.0f;
  float best_lo = InitBestLoF32<USE_REG>(can_prune, path_smooth, min_gain_shift, mg_f);

  bool best_found = false;
  double best_gain = kMinScore;
  uint32_t best_threshold = 0;
  double best_local_grad = 0.0;
  double best_local_hess = 0.0;
  data_size_t best_local_cnt = 0;
  PendingCandidateF64 pend{};
  pend.active = false;
  pend.bound_hi = INFINITY;

  if (reverse) {
    if (num_bin >= 2u) {
      double acc_grad = 0.0;
      double acc_hess = kEpsilon;
      data_size_t acc_cnt = 0;
      bool prev_evaluated = false;
      const uint32_t start_pos = na_as_missing ? 1u : 0u;
      const uint32_t end_pos = num_bin - 2u;
      for (uint32_t pos = start_pos; pos <= end_pos; ++pos) {
        const bool skip = skip_default && (static_cast<int>(num_bin - 1u - pos) == default_bin);
        bool zero_bin = false;
        if (!skip && pos < fnb) {
          double g, h;
          ReadHistPairF64(feature_hist_ptr, fnb - 1u - pos, fp32_hist, &g, &h);
          zero_bin = (g == 0.0 && h == 0.0);
          if (pos == 0u) {
            acc_grad = g;
            acc_hess = h + kEpsilon;
            acc_cnt = zero_bin ? 0 : static_cast<data_size_t>(CUDARoundInt(h * cnt_factor));
          } else if (!zero_bin) {
            acc_grad += g;
            acc_hess += h;
            acc_cnt += static_cast<data_size_t>(CUDARoundInt(h * cnt_factor));
          } else {
            acc_grad += g;
          }
        } else if (!skip) {
          zero_bin = true;
        }
        const bool eval_pos = !skip && !(zero_bin && prev_evaluated);
        if (eval_pos) {
          prev_evaluated = true;
        }
        const double sr_g = acc_grad;
        const double sr_h = acc_hess;
        const data_size_t rc = acc_cnt;
        const double sl_g = sum_gradients - sr_g;
        const double sl_h = sum_hessians - sr_h;
        const data_size_t lc = num_data - rc;
        StepCandidateBufferedF64<USE_REG>(
            eval_pos, true, sl_g, sl_h, sr_g, sr_h, lc, rc,
            min_data_in_leaf, min_sum_hessian_in_leaf,
            sum_gradients, sum_hessians, num_data,
            lambda_l1, lambda_l2, path_smooth, max_delta_step, parent_output,
            min_gain_shift, can_prune, mg_f, l2_32, ps32, has_cap, m32, p32,
            num_bin - 2u - pos, acc_grad, acc_hess, acc_cnt, &best_lo, &pend,
            &best_found, &best_gain, &best_threshold,
            &best_local_grad, &best_local_hess, &best_local_cnt);
      }
    }
  } else if (na_missing_head) {
    if (num_bin >= 2u) {
      double acc_grad = sum_gradients;
      double acc_hess = sum_hessians - kEpsilon;
      data_size_t cnt_non_default = 0;
      uint32_t i = 1u;
      // Prefetch 4 bins at a time for higher memory-level parallelism at low occupancy while
      // strictly preserving exact sequential i = 1..num_bin-1 subtraction order for bit-identity.
      for (; i + 3u < num_bin; i += 4u) {
        double g0, h0, g1, h1, g2, h2, g3, h3;
        ReadHistPairF64(feature_hist_ptr, i - 1u, fp32_hist, &g0, &h0);
        ReadHistPairF64(feature_hist_ptr, i,      fp32_hist, &g1, &h1);
        ReadHistPairF64(feature_hist_ptr, i + 1u, fp32_hist, &g2, &h2);
        ReadHistPairF64(feature_hist_ptr, i + 2u, fp32_hist, &g3, &h3);
        acc_grad -= g0;
        acc_hess -= h0;
        if (h0 != 0.0) cnt_non_default += static_cast<data_size_t>(CUDARoundInt(h0 * cnt_factor));
        acc_grad -= g1;
        acc_hess -= h1;
        if (h1 != 0.0) cnt_non_default += static_cast<data_size_t>(CUDARoundInt(h1 * cnt_factor));
        acc_grad -= g2;
        acc_hess -= h2;
        if (h2 != 0.0) cnt_non_default += static_cast<data_size_t>(CUDARoundInt(h2 * cnt_factor));
        acc_grad -= g3;
        acc_hess -= h3;
        if (h3 != 0.0) cnt_non_default += static_cast<data_size_t>(CUDARoundInt(h3 * cnt_factor));
      }
      for (; i < num_bin; ++i) {
        double g, h;
        ReadHistPairF64(feature_hist_ptr, i - 1u, fp32_hist, &g, &h);
        acc_grad -= g;
        acc_hess -= h;
        if (h != 0.0) {
          cnt_non_default += static_cast<data_size_t>(CUDARoundInt(h * cnt_factor));
        }
      }
      data_size_t acc_cnt = num_data - cnt_non_default;
      bool prev_evaluated = false;
      const uint32_t end_pos = num_bin - 2u;
      for (uint32_t pos = 0u; pos <= end_pos; ++pos) {
        bool zero_bin = false;
        if (pos > 0u) {
          double g, h;
          ReadHistPairF64(feature_hist_ptr, pos - 1u, fp32_hist, &g, &h);
          zero_bin = (g == 0.0 && h == 0.0);
          if (!zero_bin) {
            acc_grad += g;
            acc_hess += h;
            acc_cnt += static_cast<data_size_t>(CUDARoundInt(h * cnt_factor));
          } else {
            acc_grad += g;
          }
        }
        const bool skip = skip_default && (static_cast<int>(pos + mfb_offset) == default_bin);
        const bool eval_pos = !skip && !(zero_bin && prev_evaluated);
        if (skip) {
          prev_evaluated = false;
        } else if (eval_pos) {
          prev_evaluated = true;
        }
        const double sl_g = acc_grad;
        const double sl_h = acc_hess;
        const data_size_t lc = acc_cnt;
        const double sr_g = sum_gradients - sl_g;
        const double sr_h = sum_hessians - sl_h;
        const data_size_t rc = num_data - lc;
        StepCandidateBufferedF64<USE_REG>(
            eval_pos, false, sl_g, sl_h, sr_g, sr_h, lc, rc,
            min_data_in_leaf, min_sum_hessian_in_leaf,
            sum_gradients, sum_hessians, num_data,
            lambda_l1, lambda_l2, path_smooth, max_delta_step, parent_output,
            min_gain_shift, can_prune, mg_f, l2_32, ps32, has_cap, m32, p32,
            pos, acc_grad, acc_hess, acc_cnt, &best_lo, &pend,
            &best_found, &best_gain, &best_threshold,
            &best_local_grad, &best_local_hess, &best_local_cnt);
      }
    }
  } else {
    if (fnb >= 2u) {
      double acc_grad = 0.0;
      double acc_hess = kEpsilon;
      data_size_t acc_cnt = 0;
      bool prev_evaluated = false;
      const uint32_t end_pos = fnb - 2u;
      for (uint32_t pos = 0u; pos <= end_pos; ++pos) {
        const bool skip = skip_default && (static_cast<int>(pos + mfb_offset) == default_bin);
        bool zero_bin = false;
        if (!skip) {
          double g, h;
          ReadHistPairF64(feature_hist_ptr, pos, fp32_hist, &g, &h);
          zero_bin = (g == 0.0 && h == 0.0);
          if (pos == 0u) {
            acc_grad = g;
            acc_hess = h + kEpsilon;
            acc_cnt = zero_bin ? 0 : static_cast<data_size_t>(CUDARoundInt(h * cnt_factor));
          } else if (!zero_bin) {
            acc_grad += g;
            acc_hess += h;
            acc_cnt += static_cast<data_size_t>(CUDARoundInt(h * cnt_factor));
          } else {
            acc_grad += g;
          }
        }
        const bool eval_pos = !skip && !(zero_bin && prev_evaluated);
        if (eval_pos) {
          prev_evaluated = true;
        }
        const double sl_g = acc_grad;
        const double sl_h = acc_hess;
        const data_size_t lc = acc_cnt;
        const double sr_g = sum_gradients - sl_g;
        const double sr_h = sum_hessians - sl_h;
        const data_size_t rc = num_data - lc;
        StepCandidateBufferedF64<USE_REG>(
            eval_pos, false, sl_g, sl_h, sr_g, sr_h, lc, rc,
            min_data_in_leaf, min_sum_hessian_in_leaf,
            sum_gradients, sum_hessians, num_data,
            lambda_l1, lambda_l2, path_smooth, max_delta_step, parent_output,
            min_gain_shift, can_prune, mg_f, l2_32, ps32, has_cap, m32, p32,
            pos + mfb_offset, acc_grad, acc_hess, acc_cnt, &best_lo, &pend,
            &best_found, &best_gain, &best_threshold,
            &best_local_grad, &best_local_hess, &best_local_cnt);
      }
    }
  }

  FlushPendingCandidateF64<USE_REG>(
      reverse, sum_gradients, sum_hessians, num_data,
      lambda_l1, lambda_l2, path_smooth, max_delta_step, parent_output,
      min_gain_shift, can_prune, mg_f, best_lo, &pend,
      &best_found, &best_gain, &best_threshold,
      &best_local_grad, &best_local_hess, &best_local_cnt);

  if (!best_found) {
    out->is_valid = false;
    return;
  }

  out->is_valid = true;
  out->threshold = best_threshold;
  out->gain = best_gain * task->penalty;
  out->default_left = task->assume_out_default_left;
  const double best_sum_left_gradient = reverse ? (sum_gradients - best_local_grad) : best_local_grad;
  const double best_sum_left_hessian = reverse ? (sum_hessians - best_local_hess) : best_local_hess;
  const data_size_t left_count = reverse ? (num_data - best_local_cnt) : best_local_cnt;
  const double sum_left_gradient = best_sum_left_gradient;
  const double sum_left_hessian = best_sum_left_hessian;
  const double sum_right_gradient = sum_gradients - best_sum_left_gradient;
  const double sum_right_hessian = sum_hessians - best_sum_left_hessian;
  const data_size_t right_count = num_data - left_count;
  const double left_output = CUDALeafSplits::CalculateSplittedLeafOutputReg<USE_REG>(
      sum_left_gradient, sum_left_hessian, lambda_l1, lambda_l2, path_smooth,
      max_delta_step, left_count, parent_output);
  const double right_output = CUDALeafSplits::CalculateSplittedLeafOutputReg<USE_REG>(
      sum_right_gradient, sum_right_hessian, lambda_l1, lambda_l2, path_smooth,
      max_delta_step, right_count, parent_output);
  out->left_sum_gradients = sum_left_gradient;
  out->left_sum_hessians = sum_left_hessian - kEpsilon;
  out->left_count = left_count;
  out->right_sum_gradients = sum_right_gradient;
  out->right_sum_hessians = sum_hessians - sum_left_hessian - kEpsilon;
  out->right_count = right_count;
  out->left_value = left_output;
  out->left_gain = CUDALeafSplits::GetLeafGainGivenOutputReg<USE_REG>(
      sum_left_gradient, sum_left_hessian, lambda_l1, lambda_l2, left_output);
  out->right_value = right_output;
  out->right_gain = CUDALeafSplits::GetLeafGainGivenOutputReg<USE_REG>(
      sum_right_gradient, sum_right_hessian, lambda_l1, lambda_l2, right_output);
}

// Block-wide fp32 maximum, broadcast to every thread; block-uniform call.
__device__ __forceinline__ float BlockMaxF32(float value, float* shared_buffer) {
  const uint32_t mask = 0xffffffff;
  for (uint32_t offset = warpSize / 2; offset > 0; offset >>= 1) {
    value = fmaxf(value, __shfl_xor_sync(mask, value, offset));
  }
  const uint32_t warpID = threadIdx.x / warpSize;
  const uint32_t warpLane = threadIdx.x % warpSize;
  __syncthreads();  // previous readers of shared_buffer
  if (warpLane == 0) {
    shared_buffer[warpID] = value;
  }
  __syncthreads();
  const uint32_t num_warp = blockDim.x / warpSize;
  value = warpLane < num_warp ? shared_buffer[warpLane] : -INFINITY;
  for (uint32_t offset = warpSize / 2; offset > 0; offset >>= 1) {
    value = fmaxf(value, __shfl_xor_sync(mask, value, offset));
  }
  return value;
}

// Warp-or-block maximum for fp32 pruning bounds: when all possible candidates live in
// warp 0 (max_active_threads <= warpSize, e.g. max_cat_threshold <= 32 or one-hot <= 32),
// reduces within warp 0 with zero __syncthreads() and zero shared memory. Otherwise falls
// back to BlockMaxF32 (block-uniform call).
__device__ __forceinline__ float CategoricalMaxBoundF32(
    const float value, const int max_active_threads, float* shared_buffer) {
  if (max_active_threads <= warpSize) {
    if (threadIdx.x < static_cast<unsigned int>(warpSize)) {
      float v = value;
      const uint32_t mask = 0xffffffffu;
      for (uint32_t offset = warpSize / 2; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(mask, v, offset));
      }
      return v;
    }
    return -INFINITY;
  }
  return BlockMaxF32(value, shared_buffer);
}

// Certified fp32 prune test: returns true iff a candidate whose exact fp64 gain is
// bounded above by `bound_hi` cannot beat either the best candidate lower bound `best_lo`
// (with margin preserving strict order after subtracting min_gain_shift) or `min_shift_lo`
// (exact round-down of min_gain_shift).
__device__ __forceinline__ bool PrunedByGainBoundsF32(
    const float bound_hi, const float best_lo, const float min_shift_lo) {
  return (best_lo > 0.0f && bound_hi < best_lo - best_lo * kSplitGainCutMargin) ||
         (min_shift_lo > 0.0f && bound_hi < min_shift_lo);
}

// Disjoint-lifetime shared scratch for fp32 pruning bounds and fp64 ReduceBestGain.
union CatReduceScratch {
  double gain[WARPSIZE];
  float prune[WARPSIZE];
};

// Shared-memory chunked prefix scan restricted to the first `len` elements
// (0 < len <= blockDim.x <= orig_len). Uses chunk size K = ceil(orig_len / blockDim.x)
// and ShufflePrefixSumExclusive to eliminate global memory traffic.
template <typename T>
__device__ __forceinline__ void SharedChunkedPrefixSumMatchGlobal(
    T* s_array, const int len, const size_t orig_len, T* warp_scratch) {
  const size_t k = (orig_len + blockDim.x - 1) / blockDim.x;
  const size_t start = static_cast<size_t>(threadIdx.x) * k;
  const size_t len_sz = static_cast<size_t>(len);
  const size_t end = start < len_sz ? min(start + k, len_sz) : start;
  T thread_sum = static_cast<T>(0);
  for (size_t i = start; i < end; ++i) {
    thread_sum += s_array[i];
  }
  const size_t active_threads = (len_sz + k - 1) / k;
  T thread_base;
  if (active_threads <= static_cast<size_t>(warpSize)) {
    if (threadIdx.x < static_cast<unsigned int>(warpSize)) {
      const uint32_t mask = 0xffffffffu;
      const uint32_t lane = threadIdx.x;
      T val = thread_sum;
      for (uint32_t offset = 1; offset < static_cast<uint32_t>(warpSize); offset <<= 1) {
        const T other = __shfl_up_sync(mask, val, offset);
        if (lane >= offset) {
          val += other;
        }
      }
      // Match ShufflePrefixSumExclusive's `warp_base + value` (0 + val normalizes -0.0 -> +0.0).
      const T incl = static_cast<T>(0) + val;
      const T excl = __shfl_up_sync(mask, incl, 1);
      thread_base = (lane == 0u) ? static_cast<T>(0) : excl;
    } else {
      thread_base = static_cast<T>(0);
    }
  } else {
    thread_base = ShufflePrefixSumExclusive<T>(thread_sum, warp_scratch);
  }
  if (start < end) {
    s_array[start] += thread_base;
  }
  for (size_t i = start + 1; i < end; ++i) {
    s_array[i] += s_array[i - 1];
  }
}

__device__ __forceinline__ CUDAAdvancedMonotoneBounds GetMonotoneBoundsForThreshold(
    const CUDAAdvancedMonotoneBoundsView& adv,
    const uint32_t task_index,
    const uint32_t threshold,
    const double leaf_min,
    const double leaf_max) {
  if (adv.task_const_bounds == nullptr) {
    return CUDAAdvancedMonotoneBounds{leaf_min, leaf_max, leaf_min, leaf_max, -DBL_MAX, DBL_MAX};
  }
  const int off = adv.task_bin_offset[task_index];
  if (off >= 0) {
    return adv.bin_bounds[static_cast<size_t>(off) + static_cast<size_t>(threshold)];
  }
  return adv.task_const_bounds[task_index];
}

template <bool USE_SPECIAL, bool REVERSE, typename GAIN_T, bool USE_MC>
__device__ void FindBestSplitsForLeafKernelInner(
  // input feature information
  const hist_t* feature_hist_ptr,
  const bool fp32_hist,
  // input task information
  const SplitFindTask* task,
  CUDARandom* cuda_random,
  const bool use_rand_arg,
  // input config parameter values
  const double lambda_l1,
  const double lambda_l2,
  const double path_smooth,
  const double max_delta_step,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  // input parent node information
  const double parent_gain,
  const double sum_gradients,
  const double sum_hessians,
  const data_size_t num_data,
  const double parent_output,
  // monotone constraint information for this leaf
  const double leaf_constraint_min,
  const double leaf_constraint_max,
  // output parameters
  CUDASplitInfo* cuda_best_split_info,
  const CUDAAdvancedMonotoneBoundsView adv_bounds = CUDAAdvancedMonotoneBoundsView{},
  const uint32_t task_index = 0) {
  const bool use_rand = USE_SPECIAL && use_rand_arg;
  // leaf-level inputs stay double; GAIN_T = float (FALCATA_FP32_GAIN) converts
  // them ONCE per task here, so all per-bin arithmetic below runs in fp32
  const int8_t monotone_constraint = task->monotone_type;
  const GAIN_T cnt_factor = static_cast<GAIN_T>(num_data / sum_hessians);
  const GAIN_T min_gain_shift = static_cast<GAIN_T>(parent_gain + min_gain_to_split);
  const GAIN_T sum_gradients_acc = static_cast<GAIN_T>(sum_gradients);
  const GAIN_T sum_hessians_acc = static_cast<GAIN_T>(sum_hessians);
  const GAIN_T min_sum_hessian_acc = static_cast<GAIN_T>(min_sum_hessian_in_leaf);
  const GAIN_T lambda_l1_acc = static_cast<GAIN_T>(lambda_l1);
  const GAIN_T lambda_l2_acc = static_cast<GAIN_T>(lambda_l2);
  const GAIN_T path_smooth_acc = static_cast<GAIN_T>(path_smooth);
  const GAIN_T parent_output_acc = static_cast<GAIN_T>(parent_output);

  cuda_best_split_info->is_valid = false;

  GAIN_T local_grad_hist = 0.0f;
  GAIN_T local_hess_hist = 0.0f;
  GAIN_T local_gain = 0.0f;
  bool threshold_found = false;
  uint32_t threshold_value = 0;
  __shared__ int rand_threshold;
  if (use_rand && threadIdx.x == 0) {
    // a feature of two bins has the one threshold 0 (the CPU's default); left unset, the shared value was whatever
    // the slot held before, so extra_trees trees on such features changed from run to run
    rand_threshold = 0;
    if (task->num_bin - 2 > 0) {
      rand_threshold = cuda_random->NextInt(0, task->num_bin - 2);
    }
  }
  __shared__ uint32_t best_thread_index;
  __shared__ GAIN_T shared_gain_buffer[WARPSIZE];
  __shared__ bool shared_bool_buffer[WARPSIZE];
  __shared__ uint32_t shared_int_buffer[WARPSIZE];
  __shared__ float shared_prune_buffer[WARPSIZE];
  __shared__ GAIN_T seq_prefix_buffer[
    sizeof(GAIN_T) == sizeof(double) ? (2 * NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER) : 1];
  __shared__ GAIN_T shared_carry_grad;
  __shared__ GAIN_T shared_carry_hess;
  __shared__ data_size_t shared_carry_cnt;
  const unsigned int threadIdx_x = threadIdx.x;
  const uint32_t num_bin = static_cast<uint32_t>(task->num_bin);
  const uint32_t feature_num_bin_minus_offset = num_bin - static_cast<uint32_t>(task->mfb_offset);
  const bool na_missing_head = (!REVERSE && task->na_as_missing && task->mfb_offset == 1);
  local_gain = kMinScore;
  data_size_t local_cnt_prefix = 0;
  uint32_t winner_key = threadIdx_x;

  if (num_bin > blockDim.x) {
    // Multi-chunk shared-memory scan for numerical features with > 256 bins (e.g. max_bin=511/1023).
    // Chunks of blockDim.x (256) bins carry the exact prefix state across chunks, so fp64 accumulation order matches
    // CPU and the earliest scan position wins a tie within one scan. A tie between the reverse and forward scans is
    // resolved by the cross-task sync and can differ from CPU.
    const uint32_t scan_len = REVERSE ? (num_bin - 1u) :
      (na_missing_head ? (num_bin - 1u) : (feature_num_bin_minus_offset - 1u));
    if (na_missing_head) {
      if (sizeof(GAIN_T) == sizeof(double)) {
        data_size_t cnt_non_default = 0;
        GAIN_T acc_g = static_cast<GAIN_T>(sum_gradients);
        GAIN_T acc_h = static_cast<GAIN_T>(sum_hessians) - static_cast<GAIN_T>(kEpsilon);
        for (uint32_t base = 0; base < num_bin; base += blockDim.x) {
          const uint32_t p = base + threadIdx_x;
          GAIN_T g = 0.0;
          GAIN_T h = 0.0;
          if (p > 0u && p < num_bin) {
            const unsigned int bin_offset = (p - 1u) << 1;
            g = ReadHistEntry<GAIN_T>(feature_hist_ptr, bin_offset, fp32_hist);
            h = ReadHistEntry<GAIN_T>(feature_hist_ptr, bin_offset + 1u, fp32_hist);
          }
          const data_size_t bcnt = static_cast<data_size_t>(
            CUDARoundInt(static_cast<double>(h) * static_cast<double>(cnt_factor)));
          const data_size_t chunk_cnt = ShuffleReduceSum<data_size_t>(
            bcnt, reinterpret_cast<data_size_t*>(shared_gain_buffer), blockDim.x);
          if (threadIdx_x == 0) {
            cnt_non_default += chunk_cnt;
          }
          seq_prefix_buffer[2 * threadIdx_x] = g;
          seq_prefix_buffer[2 * threadIdx_x + 1] = h;
          __syncthreads();
          if (threadIdx_x < 2) {
            GAIN_T acc = (threadIdx_x == 0) ? acc_g : acc_h;
            const uint32_t start_i = (base == 0u) ? 1u : 0u;
            const uint32_t rem = num_bin - base;
            const uint32_t bound = rem < blockDim.x ? rem : blockDim.x;
            for (uint32_t i = start_i; i < bound; ++i) {
              acc -= seq_prefix_buffer[2 * i + threadIdx_x];
            }
            if (threadIdx_x == 0) {
              acc_g = acc;
            } else {
              acc_h = acc;
            }
          }
          __syncthreads();
        }
        if (threadIdx_x < 2) {
          const GAIN_T acc_h_shfl = __shfl_down_sync(0x3u, acc_h, 1);
          if (threadIdx_x == 0) {
            shared_carry_grad = acc_g;
            shared_carry_hess = acc_h_shfl;
            shared_carry_cnt = num_data - cnt_non_default;
          }
        }
        __syncthreads();
      } else {
        GAIN_T g_acc = 0.0f;
        GAIN_T h_acc = 0.0f;
        for (uint32_t p = threadIdx_x; p < num_bin; p += blockDim.x) {
          if (p > 0u) {
            const unsigned int bin_offset = (p - 1u) << 1;
            g_acc += ReadHistEntry<GAIN_T>(feature_hist_ptr, bin_offset, fp32_hist);
            h_acc += ReadHistEntry<GAIN_T>(feature_hist_ptr, bin_offset + 1u, fp32_hist);
          }
        }
        const GAIN_T sum_g_non_default = ShuffleReduceSum<GAIN_T>(g_acc, shared_gain_buffer, blockDim.x);
        __syncthreads();
        const GAIN_T sum_h_non_default = ShuffleReduceSum<GAIN_T>(h_acc, shared_gain_buffer, blockDim.x);
        if (threadIdx_x == 0) {
          shared_carry_grad = sum_gradients_acc - sum_g_non_default;
          shared_carry_hess = (sum_hessians_acc - sum_h_non_default) + static_cast<GAIN_T>(kEpsilon);
        }
        __syncthreads();
      }
    }

    float mg_f = 0.0f;
    bool can_prune_f32 = false;
    float running_best_lo = -INFINITY;
    const bool use_l1_mc = USE_SPECIAL && (lambda_l1 > 0.0);
    const bool use_smoothing_mc = USE_SPECIAL && (path_smooth > 0.0);
    if constexpr (sizeof(GAIN_T) == sizeof(double) && !USE_MC) {
      if (!use_rand) {
        const double parent_g_eff = use_l1_mc ? SplitGainMath::ThresholdL1(sum_gradients, lambda_l1) : sum_gradients;
        const bool parent_capped = !use_smoothing_mc && max_delta_step > 0.0 &&
            fabs(parent_g_eff) > (sum_hessians + lambda_l2) * max_delta_step;
        if (!parent_capped && CanPruneSplitGainF32<USE_SPECIAL>(
                lambda_l2, max_delta_step, path_smooth, parent_output,
                static_cast<double>(min_gain_shift), &mg_f)) {
          can_prune_f32 = true;
          running_best_lo = InitBestLoF32<USE_SPECIAL>(
              true, path_smooth, static_cast<double>(min_gain_shift), mg_f);
        }
      }
    }

    winner_key = 0xffffffffu;
    GAIN_T best_grad_hist = 0.0f;
    GAIN_T best_hess_hist = 0.0f;
    data_size_t best_cnt_prefix = 0;

    for (uint32_t chunk_base = 0; chunk_base < scan_len; chunk_base += blockDim.x) {
      const uint32_t pos = chunk_base + threadIdx_x;
      const bool skip_sum = REVERSE ?
        (task->skip_default_bin && pos < num_bin && (num_bin - 1u - pos) == task->default_bin) :
        (task->skip_default_bin && (pos + static_cast<uint32_t>(task->mfb_offset)) == task->default_bin);
      GAIN_T chunk_grad = 0.0f;
      GAIN_T chunk_hess = 0.0f;
      if (!REVERSE) {
        if (na_missing_head) {
          if (pos == 0u) {
            chunk_grad = shared_carry_grad;
            chunk_hess = shared_carry_hess;
          } else if (pos < num_bin) {
            const unsigned int bin_offset = (pos - 1u) << 1;
            chunk_grad = ReadHistEntry<GAIN_T>(feature_hist_ptr, bin_offset, fp32_hist);
            chunk_hess = ReadHistEntry<GAIN_T>(feature_hist_ptr, bin_offset + 1u, fp32_hist);
          }
        } else if (pos < feature_num_bin_minus_offset && !skip_sum) {
          const unsigned int bin_offset = pos << 1;
          chunk_grad = ReadHistEntry<GAIN_T>(feature_hist_ptr, bin_offset, fp32_hist);
          chunk_hess = ReadHistEntry<GAIN_T>(feature_hist_ptr, bin_offset + 1u, fp32_hist);
        }
      } else {
        if (pos >= static_cast<uint32_t>(task->na_as_missing) &&
            pos < feature_num_bin_minus_offset && !skip_sum) {
          const unsigned int read_index = feature_num_bin_minus_offset - 1u - pos;
          const unsigned int bin_offset = read_index << 1;
          chunk_grad = ReadHistEntry<GAIN_T>(feature_hist_ptr, bin_offset, fp32_hist);
          chunk_hess = ReadHistEntry<GAIN_T>(feature_hist_ptr, bin_offset + 1u, fp32_hist);
        }
      }

      data_size_t chunk_cnt_prefix = 0;
      if (sizeof(GAIN_T) == sizeof(double)) {
        data_size_t chunk_bin_cnt = (na_missing_head && pos == 0u) ? shared_carry_cnt :
          static_cast<data_size_t>(
            CUDARoundInt(static_cast<double>(chunk_hess) * static_cast<double>(cnt_factor)));
        if (chunk_base == 0u) {
          if (!na_missing_head && threadIdx_x == 0) {
            chunk_hess += kEpsilon;
          }
        } else if (threadIdx_x == 0) {
          chunk_grad = shared_carry_grad + chunk_grad;
          chunk_hess = shared_carry_hess + chunk_hess;
          chunk_bin_cnt += shared_carry_cnt;
        }
        const uint32_t rem = scan_len - chunk_base;
        const uint32_t chunk_len = rem < blockDim.x ? rem : blockDim.x;
        chunk_cnt_prefix = ShufflePrefixSum<data_size_t>(
          chunk_bin_cnt, reinterpret_cast<data_size_t*>(shared_gain_buffer));
        SequentialPrefixSumPair<GAIN_T>(&chunk_grad, &chunk_hess, seq_prefix_buffer, chunk_len);
      } else {
        if (chunk_base == 0u) {
          if (!na_missing_head && threadIdx_x == 0) {
            chunk_hess += static_cast<GAIN_T>(kEpsilon);
          }
        } else if (threadIdx_x == 0) {
          chunk_grad = shared_carry_grad + chunk_grad;
          chunk_hess = shared_carry_hess + chunk_hess;
        }
        chunk_grad = ShufflePrefixSum(chunk_grad, shared_gain_buffer);
        __syncthreads();
        chunk_hess = ShufflePrefixSum(chunk_hess, shared_gain_buffer);
      }

      if (chunk_base + blockDim.x < scan_len && threadIdx_x == blockDim.x - 1) {
        shared_carry_grad = chunk_grad;
        shared_carry_hess = chunk_hess;
        shared_carry_cnt = chunk_cnt_prefix;
      }

      bool candidate = false;
      GAIN_T cand_sum_left_gradient = 0.0f;
      GAIN_T cand_sum_left_hessian = 0.0f;
      GAIN_T cand_sum_right_gradient = 0.0f;
      GAIN_T cand_sum_right_hessian = 0.0f;
      data_size_t cand_left_count = 0;
      data_size_t cand_right_count = 0;
      uint32_t candidate_threshold = 0;
      if (REVERSE) {
        if (pos >= static_cast<uint32_t>(task->na_as_missing) && pos <= num_bin - 2u && !skip_sum) {
          cand_sum_right_gradient = chunk_grad;
          cand_sum_right_hessian = chunk_hess;
          cand_right_count = sizeof(GAIN_T) == sizeof(double) ?
            chunk_cnt_prefix :
            static_cast<data_size_t>(CUDARoundInt(cand_sum_right_hessian * cnt_factor));
          cand_sum_left_gradient = sum_gradients_acc - cand_sum_right_gradient;
          cand_sum_left_hessian = sum_hessians_acc - cand_sum_right_hessian;
          cand_left_count = num_data - cand_right_count;
          candidate_threshold = num_bin - 2u - pos;
          candidate = cand_sum_left_hessian >= min_sum_hessian_acc && cand_left_count >= min_data_in_leaf &&
            cand_sum_right_hessian >= min_sum_hessian_acc && cand_right_count >= min_data_in_leaf &&
            (!use_rand || static_cast<int>(candidate_threshold) == rand_threshold);
        }
      } else {
        const uint32_t end = na_missing_head ? (num_bin - 2u) : (feature_num_bin_minus_offset - 2u);
        if (pos <= end && !skip_sum) {
          cand_sum_left_gradient = chunk_grad;
          cand_sum_left_hessian = chunk_hess;
          cand_left_count = sizeof(GAIN_T) == sizeof(double) ?
            chunk_cnt_prefix :
            static_cast<data_size_t>(CUDARoundInt(cand_sum_left_hessian * cnt_factor));
          cand_sum_right_gradient = sum_gradients_acc - cand_sum_left_gradient;
          cand_sum_right_hessian = sum_hessians_acc - cand_sum_left_hessian;
          cand_right_count = num_data - cand_left_count;
          candidate_threshold = na_missing_head ? pos : (pos + static_cast<uint32_t>(task->mfb_offset));
          candidate = cand_sum_left_hessian >= min_sum_hessian_acc && cand_left_count >= min_data_in_leaf &&
            cand_sum_right_hessian >= min_sum_hessian_acc && cand_right_count >= min_data_in_leaf &&
            (!use_rand || static_cast<int>(candidate_threshold) == rand_threshold);
        }
      }
      if constexpr (sizeof(GAIN_T) == sizeof(double) && !USE_MC) {
        if (can_prune_f32) {
          float bound_lo = -INFINITY;
          float bound_hi = INFINITY;
          if (candidate) {
            const float l2_32 = __double2float_rn(lambda_l2);
            const bool has_cap = max_delta_step > 0.0;
            const float m32 = has_cap ? __double2float_rn(max_delta_step) : 0.0f;
            const float ps32 = use_smoothing_mc ? __double2float_rn(path_smooth) : 0.0f;
            const float p32 = use_smoothing_mc ? __double2float_rn(parent_output) : 0.0f;
            SplitGainBoundsF32<USE_SPECIAL>(
                static_cast<double>(cand_sum_left_gradient), static_cast<double>(cand_sum_left_hessian),
                static_cast<double>(cand_sum_right_gradient), static_cast<double>(cand_sum_right_hessian),
                lambda_l1, l2_32, ps32, has_cap, m32,
                cand_left_count, cand_right_count, p32, path_smooth, &bound_lo, &bound_hi);
          }
          running_best_lo = fmaxf(running_best_lo, BlockMaxF32(candidate ? bound_lo : -INFINITY, shared_prune_buffer));
          if (IsGainBoundPruned<USE_SPECIAL>(bound_hi, running_best_lo, mg_f, path_smooth)) {
            candidate = false;
          }
        }
      }
      if (candidate) {
        GAIN_T current_gain;
        if constexpr (USE_MC) {
          const CUDAAdvancedMonotoneBounds b = GetMonotoneBoundsForThreshold(
              adv_bounds, task_index, candidate_threshold, leaf_constraint_min, leaf_constraint_max);
          current_gain = static_cast<GAIN_T>(CUDALeafSplits::GetSplitGainsMCBoundsReg<USE_SPECIAL>(
            cand_sum_left_gradient, cand_sum_left_hessian, cand_sum_right_gradient,
            cand_sum_right_hessian, lambda_l1_acc,
            lambda_l2_acc, path_smooth_acc, static_cast<double>(max_delta_step), cand_left_count, cand_right_count, parent_output_acc,
            b.left_min, b.left_max, b.right_min, b.right_max, monotone_constraint));
        } else {
          current_gain = CUDALeafSplits::GetSplitGainsReg<USE_SPECIAL, GAIN_T>(
            cand_sum_left_gradient, cand_sum_left_hessian, cand_sum_right_gradient,
            cand_sum_right_hessian, lambda_l1_acc,
            lambda_l2_acc, path_smooth_acc, static_cast<GAIN_T>(max_delta_step), cand_left_count, cand_right_count, parent_output_acc);
        }
        if (current_gain > min_gain_shift) {
          const GAIN_T cand_gain = current_gain - min_gain_shift;
          if (!threshold_found || OtherIsBetterWithTieBreak(cand_gain, local_gain, pos, winner_key)) {
            local_gain = cand_gain;
            threshold_value = candidate_threshold;
            threshold_found = true;
            winner_key = pos;
            best_grad_hist = chunk_grad;
            best_hess_hist = chunk_hess;
            best_cnt_prefix = chunk_cnt_prefix;
          }
        }
      }
      __syncthreads();
    }
    local_grad_hist = best_grad_hist;
    local_hess_hist = best_hess_hist;
    local_cnt_prefix = best_cnt_prefix;
  } else {
  const bool skip_sum = REVERSE ?
    (task->skip_default_bin && (task->num_bin - 1 - threadIdx_x) == static_cast<int>(task->default_bin)) :
    (task->skip_default_bin && (threadIdx_x + task->mfb_offset) == static_cast<int>(task->default_bin));
  if (!REVERSE) {
    if (task->na_as_missing && task->mfb_offset == 1) {
      if (threadIdx_x < static_cast<uint32_t>(task->num_bin) && threadIdx_x > 0) {
        const unsigned int bin_offset = (threadIdx_x - 1) << 1;
        local_grad_hist = ReadHistEntry<GAIN_T>(feature_hist_ptr, bin_offset, fp32_hist);
        local_hess_hist = ReadHistEntry<GAIN_T>(feature_hist_ptr, bin_offset + 1, fp32_hist);
      }
    } else {
      if (threadIdx_x < feature_num_bin_minus_offset && !skip_sum) {
        const unsigned int bin_offset = threadIdx_x << 1;
        local_grad_hist = ReadHistEntry<GAIN_T>(feature_hist_ptr, bin_offset, fp32_hist);
        local_hess_hist = ReadHistEntry<GAIN_T>(feature_hist_ptr, bin_offset + 1, fp32_hist);
      }
    }
  } else {
    if (threadIdx_x >= static_cast<unsigned int>(task->na_as_missing) &&
      threadIdx_x < feature_num_bin_minus_offset && !skip_sum) {
      const unsigned int read_index = feature_num_bin_minus_offset - 1 - threadIdx_x;
      const unsigned int bin_offset = read_index << 1;
      local_grad_hist = ReadHistEntry<GAIN_T>(feature_hist_ptr, bin_offset, fp32_hist);
      local_hess_hist = ReadHistEntry<GAIN_T>(feature_hist_ptr, bin_offset + 1, fp32_hist);
    }
  }
  __syncthreads();
  if (sizeof(GAIN_T) == sizeof(double)) {
    // fp64 gains: CPU-order scans (see SequentialPrefixSum) -- plateau
    // (cancellation-noise) gains rank by their low bits, so the prefix must
    // carry CPU's exact fold order. The count prefix sums PER-BIN roundings
    // like CPU's scan (right_count += RoundInt(hess * cnt_factor) each bin,
    // feature_histogram.hpp) -- rounding the summed hessian instead can
    // differ by a count, and the count feeds min_data_in_leaf gating and the
    // stored child counts; integer addends are order-invariant, so the
    // shuffle scan serves them bit-exactly. (Bin 0's kEpsilon shifts its
    // product by ~1e-15, which never moves RoundInt in practice.)
    data_size_t local_bin_cnt = static_cast<data_size_t>(
      CUDARoundInt(static_cast<double>(local_hess_hist) * static_cast<double>(cnt_factor)));
    if (na_missing_head) {
      // CPU's NaN-missing head (feature_histogram.hpp NA_AS_MISSING,
      // offset == 1): the lane-0 "missing" mass is the totals with every bin
      // SUBTRACTED in scan order -- gradient seeded from the total, hessian
      // from total - kEpsilon (no bin-0 epsilon add in this mode) -- and its
      // count is num_data minus the sum of per-bin roundings.
      const data_size_t cnt_non_default = ShuffleReduceSum<data_size_t>(
        local_bin_cnt, reinterpret_cast<data_size_t*>(shared_gain_buffer), blockDim.x);
      if (threadIdx_x == 0) {
        local_bin_cnt = num_data - cnt_non_default;
      }
      // one chain per lane, interleaved staging (see SequentialPrefixSumPair):
      // lane 0 folds the gradient, lane 1 the hessian
      seq_prefix_buffer[2 * threadIdx_x] = local_grad_hist;
      seq_prefix_buffer[2 * threadIdx_x + 1] = local_hess_hist;
      __syncthreads();
      if (threadIdx_x < 2) {
        GAIN_T acc = threadIdx_x == 0 ?
          static_cast<GAIN_T>(sum_gradients) :
          static_cast<GAIN_T>(sum_hessians) - static_cast<GAIN_T>(kEpsilon);
        const unsigned int len = static_cast<unsigned int>(task->num_bin);
        const unsigned int bound = len < blockDim.x ? len : blockDim.x;
        for (unsigned int i = 1; i < bound; ++i) {
          acc -= seq_prefix_buffer[2 * i + threadIdx_x];
        }
        const GAIN_T acc_h = __shfl_down_sync(0x3u, acc, 1);
        if (threadIdx_x == 0) {
          local_grad_hist = acc;
          local_hess_hist = acc_h;
        }
      }
    } else if (threadIdx_x == 0) {
      local_hess_hist += kEpsilon;
    }
    local_cnt_prefix = ShufflePrefixSum<data_size_t>(
      local_bin_cnt, reinterpret_cast<data_size_t*>(shared_gain_buffer));
    SequentialPrefixSumPair<GAIN_T>(&local_grad_hist, &local_hess_hist,
      seq_prefix_buffer, static_cast<unsigned int>(task->num_bin));
  } else {
    // fp32 gain mode: the parallel missing-mass reduce and shuffle scans
    // (no bit-parity contract).
    if (na_missing_head) {
      const GAIN_T sum_gradients_non_default = ShuffleReduceSum<GAIN_T>(local_grad_hist, shared_gain_buffer, blockDim.x);
      __syncthreads();
      const GAIN_T sum_hessians_non_default = ShuffleReduceSum<GAIN_T>(local_hess_hist, shared_gain_buffer, blockDim.x);
      if (threadIdx_x == 0) {
        local_grad_hist += (sum_gradients_acc - sum_gradients_non_default);
        local_hess_hist += (sum_hessians_acc - sum_hessians_non_default);
      }
    }
    if (threadIdx_x == 0) {
      local_hess_hist += kEpsilon;
    }
    local_grad_hist = ShufflePrefixSum(local_grad_hist, shared_gain_buffer);
    __syncthreads();
    local_hess_hist = ShufflePrefixSum(local_hess_hist, shared_gain_buffer);
  }
  // Each thread's threshold: its child sums and counts and whether it passes
  // the split gates (min_sum_hessian, min_data, the extra_trees draw).
  bool candidate = false;
  GAIN_T cand_sum_left_gradient = 0.0f;
  GAIN_T cand_sum_left_hessian = 0.0f;
  GAIN_T cand_sum_right_gradient = 0.0f;
  GAIN_T cand_sum_right_hessian = 0.0f;
  data_size_t cand_left_count = 0;
  data_size_t cand_right_count = 0;
  uint32_t candidate_threshold = 0;
  if (REVERSE) {
    if (threadIdx_x >= static_cast<unsigned int>(task->na_as_missing) && threadIdx_x <= task->num_bin - 2 && !skip_sum) {
      cand_sum_right_gradient = local_grad_hist;
      cand_sum_right_hessian = local_hess_hist;
      cand_right_count = sizeof(GAIN_T) == sizeof(double) ?
        local_cnt_prefix :
        static_cast<data_size_t>(CUDARoundInt(cand_sum_right_hessian * cnt_factor));
      cand_sum_left_gradient = sum_gradients_acc - cand_sum_right_gradient;
      cand_sum_left_hessian = sum_hessians_acc - cand_sum_right_hessian;
      cand_left_count = num_data - cand_right_count;
      candidate = cand_sum_left_hessian >= min_sum_hessian_acc && cand_left_count >= min_data_in_leaf &&
        cand_sum_right_hessian >= min_sum_hessian_acc && cand_right_count >= min_data_in_leaf &&
        (!use_rand || static_cast<int>(task->num_bin - 2 - threadIdx_x) == rand_threshold);
      candidate_threshold = static_cast<uint32_t>(task->num_bin - 2 - threadIdx_x);
    }
  } else {
    const uint32_t end = (task->na_as_missing && task->mfb_offset == 1) ? static_cast<uint32_t>(task->num_bin - 2) : feature_num_bin_minus_offset - 2;
    if (threadIdx_x <= end && !skip_sum) {
      cand_sum_left_gradient = local_grad_hist;
      cand_sum_left_hessian = local_hess_hist;
      cand_left_count = sizeof(GAIN_T) == sizeof(double) ?
        local_cnt_prefix :
        static_cast<data_size_t>(CUDARoundInt(cand_sum_left_hessian * cnt_factor));
      cand_sum_right_gradient = sum_gradients_acc - cand_sum_left_gradient;
      cand_sum_right_hessian = sum_hessians_acc - cand_sum_left_hessian;
      cand_right_count = num_data - cand_left_count;
      candidate_threshold = (task->na_as_missing && task->mfb_offset == 1) ?
        static_cast<uint32_t>(threadIdx_x) :
        static_cast<uint32_t>(threadIdx_x + task->mfb_offset);
      candidate = cand_sum_left_hessian >= min_sum_hessian_acc && cand_left_count >= min_data_in_leaf &&
        cand_sum_right_hessian >= min_sum_hessian_acc && cand_right_count >= min_data_in_leaf &&
        (!use_rand || static_cast<int>(candidate_threshold) == rand_threshold);
    }
  }
  if constexpr (sizeof(GAIN_T) == sizeof(double) && !USE_MC) {
    if (!use_rand) {
      float mg_f = 0.0f;
      const bool use_l1 = USE_SPECIAL && (lambda_l1 > 0.0);
      const bool use_smoothing = USE_SPECIAL && (path_smooth > 0.0);
      const double parent_g_eff = use_l1 ? SplitGainMath::ThresholdL1(sum_gradients, lambda_l1) : sum_gradients;
      const bool parent_capped = !use_smoothing && max_delta_step > 0.0 &&
          fabs(parent_g_eff) > (sum_hessians + lambda_l2) * max_delta_step;
      if (!parent_capped && CanPruneSplitGainF32<USE_SPECIAL>(
              lambda_l2, max_delta_step, path_smooth, parent_output,
              static_cast<double>(min_gain_shift), &mg_f)) {
        // The fp64 gain below costs dozens of fp64 instructions per threshold
        // (two or more divisions), issued by every warp that holds a candidate.
        // Certified fp32 bounds rule out thresholds that cannot be the block's
        // winner (or beat min_gain_shift), so exact fp64 gain runs only for the
        // rest. Same survivors' expressions, same winner: bit-identical.
        float bound_lo = -INFINITY;
        float bound_hi = INFINITY;
        if (candidate) {
          const float l2_32 = __double2float_rn(lambda_l2);
          const bool has_cap = max_delta_step > 0.0;
          const float m32 = has_cap ? __double2float_rn(max_delta_step) : 0.0f;
          const float ps32 = use_smoothing ? __double2float_rn(path_smooth) : 0.0f;
          const float p32 = use_smoothing ? __double2float_rn(parent_output) : 0.0f;
          SplitGainBoundsF32<USE_SPECIAL>(
              static_cast<double>(cand_sum_left_gradient), static_cast<double>(cand_sum_left_hessian),
              static_cast<double>(cand_sum_right_gradient), static_cast<double>(cand_sum_right_hessian),
              lambda_l1, l2_32, ps32, has_cap, m32,
              cand_left_count, cand_right_count, p32, path_smooth, &bound_lo, &bound_hi);
        }
        const float init_lo = InitBestLoF32<USE_SPECIAL>(true, path_smooth, static_cast<double>(min_gain_shift), mg_f);
        const float best_lo = fmaxf(init_lo, BlockMaxF32(candidate ? bound_lo : -INFINITY, shared_prune_buffer));
        if (IsGainBoundPruned<USE_SPECIAL>(bound_hi, best_lo, mg_f, path_smooth)) {
          candidate = false;
        }
      }
    }
  }
  if (candidate) {
    GAIN_T current_gain;
    if constexpr (USE_MC) {
      const CUDAAdvancedMonotoneBounds b = GetMonotoneBoundsForThreshold(
          adv_bounds, task_index, candidate_threshold, leaf_constraint_min, leaf_constraint_max);
      current_gain = static_cast<GAIN_T>(CUDALeafSplits::GetSplitGainsMCBoundsReg<USE_SPECIAL>(
        cand_sum_left_gradient, cand_sum_left_hessian, cand_sum_right_gradient,
        cand_sum_right_hessian, lambda_l1_acc,
        lambda_l2_acc, path_smooth_acc, static_cast<double>(max_delta_step), cand_left_count, cand_right_count, parent_output_acc,
        b.left_min, b.left_max, b.right_min, b.right_max, monotone_constraint));
    } else {
      current_gain = CUDALeafSplits::GetSplitGainsReg<USE_SPECIAL, GAIN_T>(
        cand_sum_left_gradient, cand_sum_left_hessian, cand_sum_right_gradient,
        cand_sum_right_hessian, lambda_l1_acc,
        lambda_l2_acc, path_smooth_acc, static_cast<GAIN_T>(max_delta_step), cand_left_count, cand_right_count, parent_output_acc);
    }
    // gain with split is worse than without split
    if (current_gain > min_gain_shift) {
      local_gain = current_gain - min_gain_shift;
      threshold_value = candidate_threshold;
      threshold_found = true;
    }
  }
  }  // end single-chunk <= blockDim.x branch
  __syncthreads();
  const uint32_t result = ReduceBestThresholdGain(local_gain, threshold_found, winner_key, shared_gain_buffer, shared_bool_buffer, shared_int_buffer);
  if (threadIdx_x == 0) {
    best_thread_index = result;
  }
  __syncthreads();
  if (threshold_found && winner_key == best_thread_index) {
    cuda_best_split_info->is_valid = true;
    cuda_best_split_info->threshold = threshold_value;
    cuda_best_split_info->gain = local_gain * task->penalty;
    cuda_best_split_info->default_left = task->assume_out_default_left;
    // the once-per-task output block stays in double (negligible cost)
    if (REVERSE) {
      // CPU's output chain (feature_histogram.hpp ~1015): left-basis sums
      // carry the kEpsilon seed; the stored fields subtract kEpsilon through
      // EXACTLY the CPU expression sequence, because a different rounding
      // chain leaves ulp differences in the child sums that snowball into
      // divergent trees. In fp64 the count is the per-bin-rounding prefix.
      const double best_sum_left_gradient = sum_gradients - static_cast<double>(local_grad_hist);
      const double best_sum_left_hessian = sum_hessians - static_cast<double>(local_hess_hist);
      const data_size_t left_count = sizeof(GAIN_T) == sizeof(double) ?
        (num_data - local_cnt_prefix) :
        (num_data - static_cast<data_size_t>(CUDARoundInt(
          (static_cast<double>(local_hess_hist) - kEpsilon) * static_cast<double>(cnt_factor))));
      const double sum_left_gradient = best_sum_left_gradient;
      const double sum_left_hessian = best_sum_left_hessian;
      const double sum_right_gradient = sum_gradients - best_sum_left_gradient;
      const double sum_right_hessian = sum_hessians - best_sum_left_hessian;
      const data_size_t right_count = num_data - left_count;
      // Unconstrained outputs first (max_delta_step cap included). The leaf VALUE
      // is clamped into the constraint range (MC), but the leaf GAIN stored for
      // future splits must stay unconstrained: it becomes the child's parent_gain
      // / min_gain_shift baseline, and the CPU reference (BeforeNumerical)
      // recomputes that baseline as the unconstrained GetLeafGain of the leaf's
      // sums. The max_delta_step cap is part of the analytic (unconstrained)
      // output, applied before the MC clamp, matching the CPU ordering.
      const double left_output_unconstrained =
        CUDALeafSplits::CalculateSplittedLeafOutputReg<USE_SPECIAL>(sum_left_gradient,
          sum_left_hessian, lambda_l1, lambda_l2, path_smooth, max_delta_step, left_count, parent_output);
      const double right_output_unconstrained =
        CUDALeafSplits::CalculateSplittedLeafOutputReg<USE_SPECIAL>(sum_right_gradient,
          sum_right_hessian, lambda_l1, lambda_l2, path_smooth, max_delta_step, right_count, parent_output);
      const CUDAAdvancedMonotoneBounds out_b = USE_MC ?
        GetMonotoneBoundsForThreshold(adv_bounds, task_index, threshold_value, leaf_constraint_min, leaf_constraint_max) :
        CUDAAdvancedMonotoneBounds{-DBL_MAX, DBL_MAX, -DBL_MAX, DBL_MAX};
      const double left_output = USE_MC ?
        (left_output_unconstrained < out_b.left_min ? out_b.left_min :
          (left_output_unconstrained > out_b.left_max ? out_b.left_max : left_output_unconstrained)) :
        left_output_unconstrained;
      const double right_output = USE_MC ?
        (right_output_unconstrained < out_b.right_min ? out_b.right_min :
          (right_output_unconstrained > out_b.right_max ? out_b.right_max : right_output_unconstrained)) :
        right_output_unconstrained;
      cuda_best_split_info->left_sum_gradients = sum_left_gradient;
      cuda_best_split_info->left_sum_hessians = sum_left_hessian - kEpsilon;
      cuda_best_split_info->left_count = left_count;
      cuda_best_split_info->right_sum_gradients = sum_right_gradient;
      cuda_best_split_info->right_sum_hessians = sum_hessians - sum_left_hessian - kEpsilon;
      cuda_best_split_info->right_count = right_count;
      cuda_best_split_info->left_value = left_output;
      cuda_best_split_info->left_gain = CUDALeafSplits::GetLeafGainGivenOutputReg<USE_SPECIAL>(sum_left_gradient,
        sum_left_hessian, lambda_l1, lambda_l2, left_output_unconstrained);
      cuda_best_split_info->right_value = right_output;
      cuda_best_split_info->right_gain = CUDALeafSplits::GetLeafGainGivenOutputReg<USE_SPECIAL>(sum_right_gradient,
        sum_right_hessian, lambda_l1, lambda_l2, right_output_unconstrained);
    } else {
      // CPU's output chain; see the REVERSE branch.
      const double best_sum_left_gradient = static_cast<double>(local_grad_hist);
      const double best_sum_left_hessian = static_cast<double>(local_hess_hist);
      const data_size_t left_count = sizeof(GAIN_T) == sizeof(double) ?
        local_cnt_prefix :
        static_cast<data_size_t>(CUDARoundInt(
          (static_cast<double>(local_hess_hist) - kEpsilon) * static_cast<double>(cnt_factor)));
      const double sum_left_gradient = best_sum_left_gradient;
      const double sum_left_hessian = best_sum_left_hessian;
      const double sum_right_gradient = sum_gradients - best_sum_left_gradient;
      const double sum_right_hessian = sum_hessians - best_sum_left_hessian;
      const data_size_t right_count = num_data - left_count;
      // Unconstrained outputs first (max_delta_step cap included). The leaf VALUE
      // is clamped into the constraint range (MC), but the leaf GAIN stored for
      // future splits must stay unconstrained: it becomes the child's parent_gain
      // / min_gain_shift baseline, and the CPU reference (BeforeNumerical)
      // recomputes that baseline as the unconstrained GetLeafGain of the leaf's
      // sums. The max_delta_step cap is part of the analytic (unconstrained)
      // output, applied before the MC clamp, matching the CPU ordering.
      const double left_output_unconstrained =
        CUDALeafSplits::CalculateSplittedLeafOutputReg<USE_SPECIAL>(sum_left_gradient,
          sum_left_hessian, lambda_l1, lambda_l2, path_smooth, max_delta_step, left_count, parent_output);
      const double right_output_unconstrained =
        CUDALeafSplits::CalculateSplittedLeafOutputReg<USE_SPECIAL>(sum_right_gradient,
          sum_right_hessian, lambda_l1, lambda_l2, path_smooth, max_delta_step, right_count, parent_output);
      const CUDAAdvancedMonotoneBounds out_b = USE_MC ?
        GetMonotoneBoundsForThreshold(adv_bounds, task_index, threshold_value, leaf_constraint_min, leaf_constraint_max) :
        CUDAAdvancedMonotoneBounds{-DBL_MAX, DBL_MAX, -DBL_MAX, DBL_MAX};
      const double left_output = USE_MC ?
        (left_output_unconstrained < out_b.left_min ? out_b.left_min :
          (left_output_unconstrained > out_b.left_max ? out_b.left_max : left_output_unconstrained)) :
        left_output_unconstrained;
      const double right_output = USE_MC ?
        (right_output_unconstrained < out_b.right_min ? out_b.right_min :
          (right_output_unconstrained > out_b.right_max ? out_b.right_max : right_output_unconstrained)) :
        right_output_unconstrained;
      cuda_best_split_info->left_sum_gradients = sum_left_gradient;
      cuda_best_split_info->left_sum_hessians = sum_left_hessian - kEpsilon;
      cuda_best_split_info->left_count = left_count;
      cuda_best_split_info->right_sum_gradients = sum_right_gradient;
      cuda_best_split_info->right_sum_hessians = sum_hessians - sum_left_hessian - kEpsilon;
      cuda_best_split_info->right_count = right_count;
      cuda_best_split_info->left_value = left_output;
      cuda_best_split_info->left_gain = CUDALeafSplits::GetLeafGainGivenOutputReg<USE_SPECIAL>(sum_left_gradient,
        sum_left_hessian, lambda_l1, lambda_l2, left_output_unconstrained);
      cuda_best_split_info->right_value = right_output;
      cuda_best_split_info->right_gain = CUDALeafSplits::GetLeafGainGivenOutputReg<USE_SPECIAL>(sum_right_gradient,
        sum_right_hessian, lambda_l1, lambda_l2, right_output_unconstrained);
    }
  }
}

// Warp-partial scratch for the discretized split kernels. One block-wide scan
// over packed ACC_HIST_TYPE accumulators and one best-gain reduction over
// uint32_t thread indices run at disjoint times, so they share the storage. The
// union is what makes the sharing legal: it carries the size AND the alignment
// of the widest member, whereas a uint32_t array over-sized to the right byte
// count still only guarantees 4-byte alignment, which an 8-byte ACC_HIST_TYPE
// store may not use.
template <typename ACC_HIST_TYPE>
union DiscretizedScanScratch {
  ACC_HIST_TYPE acc[WARPSIZE];
  uint32_t thread_index[WARPSIZE];
};

template <bool USE_SPECIAL, bool REVERSE, typename BIN_HIST_TYPE, typename ACC_HIST_TYPE, bool USE_16BIT_BIN_HIST, bool USE_16BIT_ACC_HIST, typename GAIN_T, bool USE_MC = false>
__device__ void FindBestSplitsDiscretizedForLeafKernelInner(
  // input feature information
  const BIN_HIST_TYPE* feature_hist_ptr,
  // input task information
  const SplitFindTask* task,
  CUDARandom* cuda_random,
  const bool use_rand_arg,
  // input config parameter values
  const double lambda_l1,
  const double lambda_l2,
  const double path_smooth,
  const double max_delta_step,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  // input parent node information
  const double parent_gain,
  const int64_t sum_gradients_hessians,
  const data_size_t num_data,
  const double parent_output,
  // gradient scale
  const double grad_scale,
  const double hess_scale,
  // output parameters
  CUDASplitInfo* cuda_best_split_info,
  // monotone constraint bounds
  const double leaf_constraint_min = -DBL_MAX,
  const double leaf_constraint_max = DBL_MAX,
  const CUDAAdvancedMonotoneBoundsView adv_bounds = CUDAAdvancedMonotoneBoundsView{},
  const uint32_t task_index = 0) {
  const bool use_rand = USE_SPECIAL && use_rand_arg;
  const bool use_per_bin_cnt = USE_SPECIAL && (path_smooth > 0.0);
  const double sum_hessians = static_cast<double>(sum_gradients_hessians & 0x00000000ffffffff) * hess_scale;
  // leaf-level inputs converted once per task; per-bin math below runs in
  // GAIN_T (float under FALCATA_FP32_GAIN, double otherwise)
  const GAIN_T cnt_factor = static_cast<GAIN_T>(num_data / sum_hessians);
  // When path_smooth > 0 (where warp-find is ineligible), match CPU
  // FeatureHistogram::FindBestThresholdSequentially (LightGBM's rule):
  // cnt_factor uses sum_hessians + 2 * kEpsilon, and child row counts are the sum of
  // per-bin rounded counts rather than a single rounding of the child's total Hessian.
  const double cnt_factor_d = use_per_bin_cnt ? (static_cast<double>(num_data) / (sum_hessians + 2 * kEpsilon)) : 0.0;
  const GAIN_T min_gain_shift = static_cast<GAIN_T>(parent_gain + min_gain_to_split);
  const GAIN_T grad_scale_acc = static_cast<GAIN_T>(grad_scale);
  const GAIN_T hess_scale_acc = static_cast<GAIN_T>(hess_scale);
  const GAIN_T min_sum_hessian_acc = static_cast<GAIN_T>(min_sum_hessian_in_leaf);
  const GAIN_T lambda_l1_acc = static_cast<GAIN_T>(lambda_l1);
  const GAIN_T lambda_l2_acc = static_cast<GAIN_T>(lambda_l2);
  const GAIN_T path_smooth_acc = static_cast<GAIN_T>(path_smooth);
  const GAIN_T parent_output_acc = static_cast<GAIN_T>(parent_output);
  const auto bin_cnt_of = [hess_scale, cnt_factor_d](const ACC_HIST_TYPE raw_gh) -> data_size_t {
    const uint32_t bh = USE_16BIT_ACC_HIST
        ? static_cast<uint32_t>(raw_gh & 0x0000ffff)
        : static_cast<uint32_t>(raw_gh & 0x00000000ffffffffLL);
    return static_cast<data_size_t>(
        CUDARoundInt(static_cast<double>(bh) * hess_scale * cnt_factor_d));
  };

  cuda_best_split_info->is_valid = false;

  ACC_HIST_TYPE local_grad_hess_hist = 0;
  GAIN_T local_gain = 0.0f;
  bool threshold_found = false;
  uint32_t threshold_value = 0;
  __shared__ int rand_threshold;
  if (use_rand && threadIdx.x == 0) {
    // a feature of two bins has the one threshold 0 (the CPU's default); left unset, the shared value was whatever
    // the slot held before, so extra_trees trees on such features changed from run to run
    rand_threshold = 0;
    if (task->num_bin - 2 > 0) {
      rand_threshold = cuda_random->NextInt(0, task->num_bin - 2);
    }
  }
  __shared__ uint32_t best_thread_index;
  __shared__ GAIN_T shared_gain_buffer[WARPSIZE];
  __shared__ bool shared_bool_buffer[WARPSIZE];
  __shared__ DiscretizedScanScratch<ACC_HIST_TYPE> shared_scan_scratch;
  __shared__ data_size_t shared_cnt_buffer[WARPSIZE];
  __shared__ ACC_HIST_TYPE shared_carry_gh;
  __shared__ data_size_t shared_carry_cnt;
  const unsigned int threadIdx_x = threadIdx.x;
  const uint32_t num_bin = static_cast<uint32_t>(task->num_bin);
  const uint32_t feature_num_bin_minus_offset = num_bin - static_cast<uint32_t>(task->mfb_offset);
  const bool na_missing_head = (!REVERSE && task->na_as_missing && task->mfb_offset == 1);
  local_gain = kMinScore;
  GAIN_T sum_left_gradient = 0.0f;
  GAIN_T sum_left_hessian = 0.0f;
  GAIN_T sum_right_gradient = 0.0f;
  GAIN_T sum_right_hessian = 0.0f;
  data_size_t left_count = 0;
  data_size_t right_count = 0;
  int64_t sum_left_gradient_hessian = 0;
  int64_t sum_right_gradient_hessian = 0;
  uint32_t winner_key = threadIdx_x;

  if (num_bin > blockDim.x) {
    // Multi-chunk shared-memory quantized scan for numerical features with > 256 bins.
    const uint32_t scan_len = REVERSE ? (num_bin - 1u) :
      (na_missing_head ? (num_bin - 1u) : (feature_num_bin_minus_offset - 1u));
    if (na_missing_head) {
      ACC_HIST_TYPE acc_non_default = 0;
      data_size_t acc_cnt_non_default = 0;
      for (uint32_t p = threadIdx_x; p < num_bin; p += blockDim.x) {
        if (p > 0u) {
          const unsigned int bin_offset = p - 1u;
          ACC_HIST_TYPE v = 0;
          if (USE_16BIT_BIN_HIST && !USE_16BIT_ACC_HIST) {
            const int32_t raw32 = feature_hist_ptr[bin_offset];
            v = (static_cast<int64_t>(static_cast<int16_t>(raw32 >> 16)) << 32) |
                static_cast<int64_t>(raw32 & 0x0000ffff);
          } else {
            v = feature_hist_ptr[bin_offset];
          }
          acc_non_default += v;
          if (use_per_bin_cnt) {
            acc_cnt_non_default += bin_cnt_of(v);
          }
        }
      }
      const ACC_HIST_TYPE sum_non_default = ShuffleReduceSum<ACC_HIST_TYPE>(
        acc_non_default, shared_scan_scratch.acc, blockDim.x);
      const data_size_t cnt_non_default = use_per_bin_cnt
          ? ShuffleReduceSum<data_size_t>(acc_cnt_non_default, shared_cnt_buffer, blockDim.x)
          : 0;
      if (threadIdx_x == 0) {
        const int64_t non_default_packed = USE_16BIT_ACC_HIST ?
          ((static_cast<int64_t>(static_cast<int16_t>(sum_non_default >> 16)) << 32) |
           static_cast<int64_t>(sum_non_default & 0x0000ffff)) :
          static_cast<int64_t>(sum_non_default);
        const int64_t default_bin_packed = sum_gradients_hessians - non_default_packed;
        shared_carry_gh = USE_16BIT_ACC_HIST ?
          static_cast<ACC_HIST_TYPE>(static_cast<int32_t>(
            (static_cast<uint32_t>(static_cast<int32_t>(default_bin_packed >> 32)) << 16) |
            (static_cast<uint32_t>(default_bin_packed) & 0x0000ffffu))) :
          static_cast<ACC_HIST_TYPE>(default_bin_packed);
        if (use_per_bin_cnt) {
          shared_carry_cnt = num_data - cnt_non_default;
        }
      }
      __syncthreads();
    }

    winner_key = 0xffffffffu;
    for (uint32_t chunk_base = 0; chunk_base < scan_len; chunk_base += blockDim.x) {
      const uint32_t pos = chunk_base + threadIdx_x;
      const bool skip_sum = REVERSE ?
        (task->skip_default_bin && pos < num_bin && (num_bin - 1u - pos) == task->default_bin) :
        (task->skip_default_bin && (pos + static_cast<uint32_t>(task->mfb_offset)) == task->default_bin);
      ACC_HIST_TYPE chunk_gh = 0;
      if (!REVERSE) {
        if (na_missing_head) {
          if (pos == 0u) {
            chunk_gh = shared_carry_gh;
          } else if (pos < num_bin) {
            const unsigned int bin_offset = pos - 1u;
            if (USE_16BIT_BIN_HIST && !USE_16BIT_ACC_HIST) {
              const int32_t raw32 = feature_hist_ptr[bin_offset];
              chunk_gh = (static_cast<int64_t>(static_cast<int16_t>(raw32 >> 16)) << 32) |
                         static_cast<int64_t>(raw32 & 0x0000ffff);
            } else {
              chunk_gh = feature_hist_ptr[bin_offset];
            }
          }
        } else if (pos < feature_num_bin_minus_offset && !skip_sum) {
          const unsigned int bin_offset = pos;
          if (USE_16BIT_BIN_HIST && !USE_16BIT_ACC_HIST) {
            const int32_t raw32 = feature_hist_ptr[bin_offset];
            chunk_gh = (static_cast<int64_t>(static_cast<int16_t>(raw32 >> 16)) << 32) |
                       static_cast<int64_t>(raw32 & 0x0000ffff);
          } else {
            chunk_gh = feature_hist_ptr[bin_offset];
          }
        }
      } else {
        if (pos >= static_cast<uint32_t>(task->na_as_missing) &&
            pos < feature_num_bin_minus_offset && !skip_sum) {
          const unsigned int read_index = feature_num_bin_minus_offset - 1u - pos;
          if (USE_16BIT_BIN_HIST && !USE_16BIT_ACC_HIST) {
            const int32_t raw32 = feature_hist_ptr[read_index];
            chunk_gh = (static_cast<int64_t>(static_cast<int16_t>(raw32 >> 16)) << 32) |
                       static_cast<int64_t>(raw32 & 0x0000ffff);
          } else {
            chunk_gh = feature_hist_ptr[read_index];
          }
        }
      }
      data_size_t chunk_bin_cnt = 0;
      if (use_per_bin_cnt) {
        chunk_bin_cnt = (na_missing_head && pos == 0u) ? shared_carry_cnt : bin_cnt_of(chunk_gh);
      }
      if (chunk_base > 0u && threadIdx_x == 0) {
        chunk_gh += shared_carry_gh;
        if (use_per_bin_cnt) {
          chunk_bin_cnt += shared_carry_cnt;
        }
      }
      chunk_gh = ShufflePrefixSum<ACC_HIST_TYPE>(chunk_gh, shared_scan_scratch.acc);
      const data_size_t chunk_cnt_prefix = use_per_bin_cnt
          ? ShufflePrefixSum<data_size_t>(chunk_bin_cnt, shared_cnt_buffer)
          : 0;
      if (chunk_base + blockDim.x < scan_len && threadIdx_x == blockDim.x - 1) {
        shared_carry_gh = chunk_gh;
        if (use_per_bin_cnt) {
          shared_carry_cnt = chunk_cnt_prefix;
        }
      }

      if (REVERSE) {
        if (pos >= static_cast<uint32_t>(task->na_as_missing) && pos <= num_bin - 2u && !skip_sum) {
          const int64_t c_sr_gh = USE_16BIT_ACC_HIST ?
            (static_cast<int64_t>(static_cast<int16_t>(chunk_gh >> 16)) << 32) | static_cast<int64_t>(chunk_gh & 0x0000ffff) :
            chunk_gh;
          const GAIN_T c_sr_g = static_cast<GAIN_T>(static_cast<int32_t>((c_sr_gh & 0xffffffff00000000) >> 32)) * grad_scale_acc;
          const GAIN_T c_sr_h = static_cast<GAIN_T>(static_cast<int32_t>(c_sr_gh & 0x00000000ffffffff)) * hess_scale_acc;
          const data_size_t c_rc = use_per_bin_cnt
              ? chunk_cnt_prefix
              : static_cast<data_size_t>(CUDARoundInt(c_sr_h * cnt_factor));
          const int64_t c_sl_gh = sum_gradients_hessians - c_sr_gh;
          const GAIN_T c_sl_g = static_cast<GAIN_T>(static_cast<int32_t>((c_sl_gh & 0xffffffff00000000) >> 32)) * grad_scale_acc;
          const GAIN_T c_sl_h = static_cast<GAIN_T>(static_cast<int32_t>(c_sl_gh & 0x00000000ffffffff)) * hess_scale_acc;
          const data_size_t c_lc = num_data - c_rc;
          const uint32_t cand_thr = num_bin - 2u - pos;
          if (c_sl_h >= min_sum_hessian_acc && c_lc >= min_data_in_leaf &&
              c_sr_h >= min_sum_hessian_acc && c_rc >= min_data_in_leaf &&
              (!use_rand || static_cast<int>(cand_thr) == rand_threshold)) {
            GAIN_T current_gain;
            if constexpr (USE_MC) {
              const CUDAAdvancedMonotoneBounds b = GetMonotoneBoundsForThreshold(
                  adv_bounds, task_index, cand_thr, leaf_constraint_min, leaf_constraint_max);
              current_gain = static_cast<GAIN_T>(CUDALeafSplits::GetSplitGainsMCBoundsReg<USE_SPECIAL>(
                static_cast<double>(c_sl_g), static_cast<double>(c_sl_h) + kEpsilon,
                static_cast<double>(c_sr_g), static_cast<double>(c_sr_h) + kEpsilon,
                lambda_l1, lambda_l2, path_smooth, max_delta_step, c_lc, c_rc, parent_output,
                b.left_min, b.left_max, b.right_min, b.right_max, task->monotone_type));
            } else {
              current_gain = CUDALeafSplits::GetSplitGainsReg<USE_SPECIAL, GAIN_T>(
                c_sl_g, c_sl_h + kEpsilon, c_sr_g,
                c_sr_h + kEpsilon, lambda_l1_acc,
                lambda_l2_acc, path_smooth_acc, static_cast<GAIN_T>(max_delta_step), c_lc, c_rc, parent_output_acc);
            }
            if (current_gain > min_gain_shift) {
              const GAIN_T cand_gain = current_gain - min_gain_shift;
              if (!threshold_found || OtherIsBetterWithTieBreak(cand_gain, local_gain, pos, winner_key)) {
                local_gain = cand_gain;
                threshold_value = cand_thr;
                threshold_found = true;
                winner_key = pos;
                sum_left_gradient = c_sl_g;
                sum_left_hessian = c_sl_h;
                sum_right_gradient = c_sr_g;
                sum_right_hessian = c_sr_h;
                left_count = c_lc;
                right_count = c_rc;
                sum_left_gradient_hessian = c_sl_gh;
                sum_right_gradient_hessian = c_sr_gh;
              }
            }
          }
        }
      } else {
        const uint32_t end = na_missing_head ? (num_bin - 2u) : (feature_num_bin_minus_offset - 2u);
        if (pos <= end && !skip_sum) {
          const int64_t c_sl_gh = USE_16BIT_ACC_HIST ?
            (static_cast<int64_t>(static_cast<int16_t>(chunk_gh >> 16)) << 32) | static_cast<int64_t>(chunk_gh & 0x0000ffff) :
            chunk_gh;
          const GAIN_T c_sl_g = static_cast<GAIN_T>(static_cast<int32_t>((c_sl_gh & 0xffffffff00000000) >> 32)) * grad_scale_acc;
          const GAIN_T c_sl_h = static_cast<GAIN_T>(static_cast<int32_t>(c_sl_gh & 0x00000000ffffffff)) * hess_scale_acc;
          const data_size_t c_lc = use_per_bin_cnt
              ? chunk_cnt_prefix
              : static_cast<data_size_t>(CUDARoundInt(c_sl_h * cnt_factor));
          const int64_t c_sr_gh = sum_gradients_hessians - c_sl_gh;
          const GAIN_T c_sr_g = static_cast<GAIN_T>(static_cast<int32_t>((c_sr_gh & 0xffffffff00000000) >> 32)) * grad_scale_acc;
          const GAIN_T c_sr_h = static_cast<GAIN_T>(static_cast<int32_t>(c_sr_gh & 0x00000000ffffffff)) * hess_scale_acc;
          const data_size_t c_rc = num_data - c_lc;
          const uint32_t cand_thr = na_missing_head ? pos : (pos + static_cast<uint32_t>(task->mfb_offset));
          if (c_sl_h >= min_sum_hessian_acc && c_lc >= min_data_in_leaf &&
              c_sr_h >= min_sum_hessian_acc && c_rc >= min_data_in_leaf &&
              (!use_rand || static_cast<int>(cand_thr) == rand_threshold)) {
            GAIN_T current_gain;
            if constexpr (USE_MC) {
              const CUDAAdvancedMonotoneBounds b = GetMonotoneBoundsForThreshold(
                  adv_bounds, task_index, cand_thr, leaf_constraint_min, leaf_constraint_max);
              current_gain = static_cast<GAIN_T>(CUDALeafSplits::GetSplitGainsMCBoundsReg<USE_SPECIAL>(
                static_cast<double>(c_sl_g), static_cast<double>(c_sl_h) + kEpsilon,
                static_cast<double>(c_sr_g), static_cast<double>(c_sr_h) + kEpsilon,
                lambda_l1, lambda_l2, path_smooth, max_delta_step, c_lc, c_rc, parent_output,
                b.left_min, b.left_max, b.right_min, b.right_max, task->monotone_type));
            } else {
              current_gain = CUDALeafSplits::GetSplitGainsReg<USE_SPECIAL, GAIN_T>(
                c_sl_g, c_sl_h + kEpsilon, c_sr_g,
                c_sr_h + kEpsilon, lambda_l1_acc,
                lambda_l2_acc, path_smooth_acc, static_cast<GAIN_T>(max_delta_step), c_lc, c_rc, parent_output_acc);
            }
            if (current_gain > min_gain_shift) {
              const GAIN_T cand_gain = current_gain - min_gain_shift;
              if (!threshold_found || OtherIsBetterWithTieBreak(cand_gain, local_gain, pos, winner_key)) {
                local_gain = cand_gain;
                threshold_value = cand_thr;
                threshold_found = true;
                winner_key = pos;
                sum_left_gradient = c_sl_g;
                sum_left_hessian = c_sl_h;
                sum_right_gradient = c_sr_g;
                sum_right_hessian = c_sr_h;
                left_count = c_lc;
                right_count = c_rc;
                sum_left_gradient_hessian = c_sl_gh;
                sum_right_gradient_hessian = c_sr_gh;
              }
            }
          }
        }
      }
      __syncthreads();
    }
  } else {
  const bool skip_sum = REVERSE ?
    (task->skip_default_bin && (task->num_bin - 1 - threadIdx_x) == static_cast<int>(task->default_bin)) :
    (task->skip_default_bin && (threadIdx_x + task->mfb_offset) == static_cast<int>(task->default_bin));
  if (!REVERSE) {
    if (task->na_as_missing && task->mfb_offset == 1) {
      // NaN is its own bin AND the most-frequent bin 0 is not stored in the
      // histogram, so the forward scan must read shifted by one and synthesise
      // bin 0 from the leaf total (done right after the sync below) -- exactly
      // what the non-quantized kernel does. Without this the quantized scan
      // drops every most-frequent-bin row from the left sums and reports
      // thresholds one bin off from what the partitioner then applies.
      if (threadIdx_x < static_cast<uint32_t>(task->num_bin) && threadIdx_x > 0) {
        const unsigned int bin_offset = threadIdx_x - 1;
        if (USE_16BIT_BIN_HIST && !USE_16BIT_ACC_HIST) {
          const int32_t local_grad_hess_hist_int32 = feature_hist_ptr[bin_offset];
          local_grad_hess_hist = (static_cast<int64_t>(static_cast<int16_t>(local_grad_hess_hist_int32 >> 16)) << 32) | (static_cast<int64_t>(local_grad_hess_hist_int32 & 0x0000ffff));
        } else {
          local_grad_hess_hist = feature_hist_ptr[bin_offset];
        }
      }
    } else if (threadIdx_x < feature_num_bin_minus_offset && !skip_sum) {
      const unsigned int bin_offset = threadIdx_x;
      if (USE_16BIT_BIN_HIST && !USE_16BIT_ACC_HIST) {
        const int32_t local_grad_hess_hist_int32 = feature_hist_ptr[bin_offset];
        local_grad_hess_hist = (static_cast<int64_t>(static_cast<int16_t>(local_grad_hess_hist_int32 >> 16)) << 32) | (static_cast<int64_t>(local_grad_hess_hist_int32 & 0x0000ffff));
      } else {
        local_grad_hess_hist = feature_hist_ptr[bin_offset];
      }
    }
  } else {
    if (threadIdx_x >= static_cast<unsigned int>(task->na_as_missing) &&
      threadIdx_x < feature_num_bin_minus_offset && !skip_sum) {
      const unsigned int read_index = feature_num_bin_minus_offset - 1 - threadIdx_x;
      if (USE_16BIT_BIN_HIST && !USE_16BIT_ACC_HIST) {
        const int32_t local_grad_hess_hist_int32 = feature_hist_ptr[read_index];
        local_grad_hess_hist = (static_cast<int64_t>(static_cast<int16_t>(local_grad_hess_hist_int32 >> 16)) << 32) | (static_cast<int64_t>(local_grad_hess_hist_int32 & 0x0000ffff));
      } else {
        local_grad_hess_hist = feature_hist_ptr[read_index];
      }
    }
  }
  __syncthreads();
  data_size_t local_bin_cnt = use_per_bin_cnt ? bin_cnt_of(local_grad_hess_hist) : 0;
  if (!REVERSE && task->na_as_missing && task->mfb_offset == 1) {
    // bin 0 (the unstored most-frequent bin) = leaf total - sum of stored bins.
    // Packed accumulators add field-wise, so the reduction works directly on the
    // packed representation; the int64 detour below is only to reuse the leaf
    // total, which is always packed grad32<<32 | hess32.
    const ACC_HIST_TYPE sum_non_default = ShuffleReduceSum<ACC_HIST_TYPE>(
      local_grad_hess_hist, shared_scan_scratch.acc, blockDim.x);
    const data_size_t cnt_non_default = use_per_bin_cnt
        ? ShuffleReduceSum<data_size_t>(local_bin_cnt, shared_cnt_buffer, blockDim.x)
        : 0;
    if (threadIdx_x == 0) {
      const int64_t non_default_packed = USE_16BIT_ACC_HIST ?
        ((static_cast<int64_t>(static_cast<int16_t>(sum_non_default >> 16)) << 32) |
         static_cast<int64_t>(sum_non_default & 0x0000ffff)) :
        static_cast<int64_t>(sum_non_default);
      const int64_t default_bin_packed = sum_gradients_hessians - non_default_packed;
      local_grad_hess_hist = USE_16BIT_ACC_HIST ?
        static_cast<ACC_HIST_TYPE>(static_cast<int32_t>(
          (static_cast<uint32_t>(static_cast<int32_t>(default_bin_packed >> 32)) << 16) |
          (static_cast<uint32_t>(default_bin_packed) & 0x0000ffffu))) :
        static_cast<ACC_HIST_TYPE>(default_bin_packed);
      if (use_per_bin_cnt) {
        local_bin_cnt = num_data - cnt_non_default;
      }
    }
    __syncthreads();
  }
  local_grad_hess_hist = ShufflePrefixSum<ACC_HIST_TYPE>(local_grad_hess_hist, shared_scan_scratch.acc);
  const data_size_t local_cnt_prefix = use_per_bin_cnt
      ? ShufflePrefixSum<data_size_t>(local_bin_cnt, shared_cnt_buffer)
      : 0;
  if (REVERSE) {
    if (threadIdx_x >= static_cast<unsigned int>(task->na_as_missing) && threadIdx_x <= task->num_bin - 2 && !skip_sum) {
      sum_right_gradient_hessian = USE_16BIT_ACC_HIST ?
        (static_cast<int64_t>(static_cast<int16_t>(local_grad_hess_hist >> 16)) << 32) | static_cast<int64_t>(local_grad_hess_hist & 0x0000ffff) :
        local_grad_hess_hist;
      sum_right_gradient = static_cast<GAIN_T>(static_cast<int32_t>((sum_right_gradient_hessian & 0xffffffff00000000) >> 32)) * grad_scale_acc;
      sum_right_hessian = static_cast<GAIN_T>(static_cast<int32_t>(sum_right_gradient_hessian & 0x00000000ffffffff)) * hess_scale_acc;
      right_count = use_per_bin_cnt
          ? local_cnt_prefix
          : static_cast<data_size_t>(CUDARoundInt(sum_right_hessian * cnt_factor));
      sum_left_gradient_hessian = sum_gradients_hessians - sum_right_gradient_hessian;
      sum_left_gradient = static_cast<GAIN_T>(static_cast<int32_t>((sum_left_gradient_hessian & 0xffffffff00000000)>> 32)) * grad_scale_acc;
      sum_left_hessian = static_cast<GAIN_T>(static_cast<int32_t>(sum_left_gradient_hessian & 0x00000000ffffffff)) * hess_scale_acc;
      left_count = num_data - right_count;
      if (sum_left_hessian >= min_sum_hessian_acc && left_count >= min_data_in_leaf &&
        sum_right_hessian >= min_sum_hessian_acc && right_count >= min_data_in_leaf &&
        (!use_rand || static_cast<int>(task->num_bin - 2 - threadIdx_x) == rand_threshold)) {
        GAIN_T current_gain;
        if constexpr (USE_MC) {
          const uint32_t cand_thr = static_cast<uint32_t>(task->num_bin - 2 - threadIdx_x);
          const CUDAAdvancedMonotoneBounds b = GetMonotoneBoundsForThreshold(
              adv_bounds, task_index, cand_thr, leaf_constraint_min, leaf_constraint_max);
          current_gain = static_cast<GAIN_T>(CUDALeafSplits::GetSplitGainsMCBoundsReg<USE_SPECIAL>(
            static_cast<double>(sum_left_gradient), static_cast<double>(sum_left_hessian) + kEpsilon,
            static_cast<double>(sum_right_gradient), static_cast<double>(sum_right_hessian) + kEpsilon,
            lambda_l1, lambda_l2, path_smooth, max_delta_step, left_count, right_count, parent_output,
            b.left_min, b.left_max, b.right_min, b.right_max, task->monotone_type));
        } else {
          current_gain = CUDALeafSplits::GetSplitGainsReg<USE_SPECIAL, GAIN_T>(
            sum_left_gradient, sum_left_hessian + kEpsilon, sum_right_gradient,
            sum_right_hessian + kEpsilon, lambda_l1_acc,
            lambda_l2_acc, path_smooth_acc, static_cast<GAIN_T>(max_delta_step), left_count, right_count, parent_output_acc);
        }
        // gain with split is worse than without split
        if (current_gain > min_gain_shift) {
          local_gain = current_gain - min_gain_shift;
          threshold_value = static_cast<uint32_t>(task->num_bin - 2 - threadIdx_x);
          threshold_found = true;
        }
      }
    }
  } else {
    const uint32_t end = (task->na_as_missing && task->mfb_offset == 1) ?
      static_cast<uint32_t>(task->num_bin - 2) : feature_num_bin_minus_offset - 2;
    if (threadIdx_x <= end && !skip_sum) {
      sum_left_gradient_hessian = USE_16BIT_ACC_HIST ?
        (static_cast<int64_t>(static_cast<int16_t>(local_grad_hess_hist >> 16)) << 32) | static_cast<int64_t>(local_grad_hess_hist & 0x0000ffff) :
        local_grad_hess_hist;
      sum_left_gradient = static_cast<GAIN_T>(static_cast<int32_t>((sum_left_gradient_hessian & 0xffffffff00000000) >> 32)) * grad_scale_acc;
      sum_left_hessian = static_cast<GAIN_T>(static_cast<int32_t>(sum_left_gradient_hessian & 0x00000000ffffffff)) * hess_scale_acc;
      left_count = use_per_bin_cnt
          ? local_cnt_prefix
          : static_cast<data_size_t>(CUDARoundInt(sum_left_hessian * cnt_factor));
      sum_right_gradient_hessian = sum_gradients_hessians - sum_left_gradient_hessian;
      sum_right_gradient = static_cast<GAIN_T>(static_cast<int32_t>((sum_right_gradient_hessian & 0xffffffff00000000) >> 32)) * grad_scale_acc;
      sum_right_hessian = static_cast<GAIN_T>(static_cast<int32_t>(sum_right_gradient_hessian & 0x00000000ffffffff)) * hess_scale_acc;
      right_count = num_data - left_count;
      const uint32_t candidate_threshold = (task->na_as_missing && task->mfb_offset == 1) ?
        static_cast<uint32_t>(threadIdx_x) :
        static_cast<uint32_t>(threadIdx_x + task->mfb_offset);
      if (sum_left_hessian >= min_sum_hessian_acc && left_count >= min_data_in_leaf &&
        sum_right_hessian >= min_sum_hessian_acc && right_count >= min_data_in_leaf &&
        (!use_rand || static_cast<int>(candidate_threshold) == rand_threshold)) {
        GAIN_T current_gain;
        if constexpr (USE_MC) {
          const CUDAAdvancedMonotoneBounds b = GetMonotoneBoundsForThreshold(
              adv_bounds, task_index, candidate_threshold, leaf_constraint_min, leaf_constraint_max);
          current_gain = static_cast<GAIN_T>(CUDALeafSplits::GetSplitGainsMCBoundsReg<USE_SPECIAL>(
            static_cast<double>(sum_left_gradient), static_cast<double>(sum_left_hessian) + kEpsilon,
            static_cast<double>(sum_right_gradient), static_cast<double>(sum_right_hessian) + kEpsilon,
            lambda_l1, lambda_l2, path_smooth, max_delta_step, left_count, right_count, parent_output,
            b.left_min, b.left_max, b.right_min, b.right_max, task->monotone_type));
        } else {
          current_gain = CUDALeafSplits::GetSplitGainsReg<USE_SPECIAL, GAIN_T>(
            sum_left_gradient, sum_left_hessian + kEpsilon, sum_right_gradient,
            sum_right_hessian + kEpsilon, lambda_l1_acc,
            lambda_l2_acc, path_smooth_acc, static_cast<GAIN_T>(max_delta_step), left_count, right_count, parent_output_acc);
        }
        // gain with split is worse than without split
        if (current_gain > min_gain_shift) {
          local_gain = current_gain - min_gain_shift;
          threshold_value = candidate_threshold;
          threshold_found = true;
        }
      }
    }
  }
  }  // end single-chunk <= blockDim.x branch
  __syncthreads();
  const uint32_t result = ReduceBestGain(local_gain, threshold_found, winner_key, shared_gain_buffer, shared_bool_buffer, shared_scan_scratch.thread_index);
  if (threadIdx_x == 0) {
    best_thread_index = result;
  }
  __syncthreads();
  if (threshold_found && winner_key == best_thread_index) {
    cuda_best_split_info->is_valid = true;
    cuda_best_split_info->threshold = threshold_value;
    cuda_best_split_info->gain = local_gain * task->penalty;
    cuda_best_split_info->default_left = task->assume_out_default_left;
    // the once-per-task output block stays in double (negligible cost)
    const double sum_left_gradient_dbl = static_cast<double>(sum_left_gradient);
    const double sum_left_hessian_dbl = static_cast<double>(sum_left_hessian);
    const double sum_right_gradient_dbl = static_cast<double>(sum_right_gradient);
    const double sum_right_hessian_dbl = static_cast<double>(sum_right_hessian);
    const double left_output_unconstrained =
      CUDALeafSplits::CalculateSplittedLeafOutputReg<USE_SPECIAL>(sum_left_gradient_dbl,
        sum_left_hessian_dbl, lambda_l1, lambda_l2, path_smooth, max_delta_step, left_count, parent_output);
    const double right_output_unconstrained =
      CUDALeafSplits::CalculateSplittedLeafOutputReg<USE_SPECIAL>(sum_right_gradient_dbl,
        sum_right_hessian_dbl, lambda_l1, lambda_l2, path_smooth, max_delta_step, right_count, parent_output);
    const CUDAAdvancedMonotoneBounds out_b = USE_MC ?
      GetMonotoneBoundsForThreshold(adv_bounds, task_index, threshold_value, leaf_constraint_min, leaf_constraint_max) :
      CUDAAdvancedMonotoneBounds{-DBL_MAX, DBL_MAX, -DBL_MAX, DBL_MAX};
    const double left_output = USE_MC ?
      (left_output_unconstrained < out_b.left_min ? out_b.left_min :
        (left_output_unconstrained > out_b.left_max ? out_b.left_max : left_output_unconstrained)) :
      left_output_unconstrained;
    const double right_output = USE_MC ?
      (right_output_unconstrained < out_b.right_min ? out_b.right_min :
        (right_output_unconstrained > out_b.right_max ? out_b.right_max : right_output_unconstrained)) :
      right_output_unconstrained;
    cuda_best_split_info->left_sum_gradients = sum_left_gradient_dbl;
    cuda_best_split_info->left_sum_hessians = sum_left_hessian_dbl;
    cuda_best_split_info->left_sum_of_gradients_hessians = sum_left_gradient_hessian;
    cuda_best_split_info->left_count = left_count;
    cuda_best_split_info->right_sum_gradients = sum_right_gradient_dbl;
    cuda_best_split_info->right_sum_hessians = sum_right_hessian_dbl;
    cuda_best_split_info->right_sum_of_gradients_hessians = sum_right_gradient_hessian;
    cuda_best_split_info->right_count = right_count;
    cuda_best_split_info->left_value = left_output;
    cuda_best_split_info->left_gain = CUDALeafSplits::GetLeafGainGivenOutputReg<USE_SPECIAL>(sum_left_gradient_dbl,
      sum_left_hessian_dbl, lambda_l1, lambda_l2, left_output_unconstrained);
    cuda_best_split_info->right_value = right_output;
    cuda_best_split_info->right_gain = CUDALeafSplits::GetLeafGainGivenOutputReg<USE_SPECIAL>(sum_right_gradient_dbl,
      sum_right_hessian_dbl, lambda_l1, lambda_l2, right_output_unconstrained);
  }
}

// Histogram readers for the categorical finder: the categorical search runs
// its per-bin math in double either way, so quantized histograms are unpacked
// per bin (exact integer sums times the scales) and the one body serves both
// pipelines. Packed() returns the canonical int64 (grad32 << 32 | hess32)
// accumulator the quantized pipeline needs for child-leaf seeding.
struct CatHistReaderF64 {
  static constexpr bool kQuant = false;
  const hist_t* p;
  __device__ __forceinline__ double Grad(int bin) const { return p[bin << 1]; }
  __device__ __forceinline__ double Hess(int bin) const { return p[(bin << 1) + 1]; }
  __device__ __forceinline__ int64_t Packed(int) const { return 0; }
};
struct CatHistReaderQuant16 {
  static constexpr bool kQuant = true;
  const int32_t* p;
  double grad_scale;
  double hess_scale;
  __device__ __forceinline__ int64_t Packed(int bin) const {
    const int32_t v = p[bin];
    return (static_cast<int64_t>(static_cast<int16_t>(v >> 16)) << 32) |
           static_cast<int64_t>(v & 0x0000ffff);
  }
  __device__ __forceinline__ double Grad(int bin) const {
    return static_cast<double>(static_cast<int16_t>(p[bin] >> 16)) * grad_scale;
  }
  __device__ __forceinline__ double Hess(int bin) const {
    return static_cast<double>(p[bin] & 0x0000ffff) * hess_scale;
  }
};
struct CatHistReaderQuant32 {
  static constexpr bool kQuant = true;
  const int64_t* p;
  double grad_scale;
  double hess_scale;
  __device__ __forceinline__ int64_t Packed(int bin) const { return p[bin]; }
  __device__ __forceinline__ double Grad(int bin) const {
    return static_cast<double>(static_cast<int32_t>((p[bin] & 0xffffffff00000000) >> 32)) * grad_scale;
  }
  __device__ __forceinline__ double Hess(int bin) const {
    return static_cast<double>(static_cast<int32_t>(p[bin] & 0x00000000ffffffff)) * hess_scale;
  }
};

struct NumHistReaderF32F64 {
  static constexpr bool kQuant = false;
  const hist_t* p;
  bool fp32_hist;
  __device__ __forceinline__ double Grad(int bin) const {
    double g, h;
    ReadHistPairF64(p, static_cast<uint32_t>(bin), fp32_hist, &g, &h);
    return g;
  }
  __device__ __forceinline__ double Hess(int bin) const {
    double g, h;
    ReadHistPairF64(p, static_cast<uint32_t>(bin), fp32_hist, &g, &h);
    return h;
  }
  __device__ __forceinline__ int64_t Packed(int) const { return 0; }
};

template <bool USE_REG, typename HIST_READER, bool USE_MC = false>
__device__ void FindBestSplitsNumericalLocalImputation(
    const HIST_READER hist_reader,
    const SplitFindTask* task,
    const int missing_value_policy,
    const uint32_t missing_imputation_seed,
    const uint32_t tree_id,
    const int leaf_id,
    const bool use_rand,
    CUDARandom* cuda_random,
    const double lambda_l1,
    const double lambda_l2,
    const double path_smooth,
    const double max_delta_step,
    const data_size_t min_data_in_leaf,
    const double min_sum_hessian_in_leaf,
    const double min_gain_to_split,
    const double parent_gain,
    const double sum_gradients,
    const double sum_hessians,
    const data_size_t num_data,
    const double parent_output,
    const int64_t sum_gradients_hessians_total,
    const double leaf_constraint_min,
    const double leaf_constraint_max,
    CUDASplitInfo* out,
    const CUDAAdvancedMonotoneBoundsView adv_bounds = CUDAAdvancedMonotoneBoundsView{},
    const uint32_t task_index = 0) {
  if (threadIdx.x != 0) {
    return;
  }
  out->is_valid = false;
  const int num_bin = static_cast<int>(task->num_bin);
  const int offset = static_cast<int>(task->mfb_offset);
  if (num_bin <= 2) {
    return;
  }
  const int mbin = task->skip_default_bin ? static_cast<int>(task->default_bin) : (num_bin - 1);
  const double total_g = sum_gradients;
  const double total_h_raw = sum_hessians - 2.0 * kEpsilon;
  const double total_h = sum_hessians;

  double stored_g = 0.0;
  double stored_h = 0.0;
  int64_t stored_packed = 0;
  for (int b = offset; b < num_bin; ++b) {
    stored_g += hist_reader.Grad(b - offset);
    stored_h += hist_reader.Hess(b - offset);
    if constexpr (HIST_READER::kQuant) {
      stored_packed += hist_reader.Packed(b - offset);
    }
  }
  const double g0 = (offset == 1) ? (total_g - stored_g) : hist_reader.Grad(0);
  const double h0 = (offset == 1) ? max(0.0, total_h_raw - stored_h) : hist_reader.Hess(0);
  const int64_t p0 = HIST_READER::kQuant
                         ? ((offset == 1) ? (sum_gradients_hessians_total - stored_packed) : hist_reader.Packed(0))
                         : 0;

  auto get_g = [&](int b) -> double { return (b == 0) ? g0 : hist_reader.Grad(b - offset); };
  auto get_h = [&](int b) -> double { return (b == 0) ? h0 : hist_reader.Hess(b - offset); };
  auto get_p = [&](int b) -> int64_t {
    if constexpr (HIST_READER::kQuant) {
      return (b == 0) ? p0 : hist_reader.Packed(b - offset);
    } else {
      return 0;
    }
  };

  const double mg = get_g(mbin);
  const double mh = get_h(mbin);
  const int64_t mp = get_p(mbin);

  // For non-quantized histograms, FixHistogram / offset==1 reconstruction and parent-minus-child
  // subtraction can leave O(ulp * total_h) positive rounding residue in empty bins, which exceeds
  // absolute kEpsilon (1e-15) when total_h is large or weights vary widely. Scale the empty-bin
  // floor with total_h_raw while keeping quantized integer histograms on exact kEpsilon.
  const double empty_h = HIST_READER::kQuant
                             ? static_cast<double>(kEpsilon)
                             : max(static_cast<double>(kEpsilon), total_h_raw * 1e-11);

  double obs_h = 0.0;
  double weighted_bin_sum = 0.0;
  int first_obs_bin = -1;
  int last_obs_bin = -1;
  for (int b = 0; b < num_bin; ++b) {
    if (b == mbin) continue;
    const double hb = get_h(b);
    if (hb > empty_h) {
      if (first_obs_bin < 0) first_obs_bin = b;
      last_obs_bin = b;
      obs_h += hb;
      weighted_bin_sum += static_cast<double>(b) * hb;
    }
  }
  if (!(obs_h > empty_h)) {
    return;
  }

  double imp_bin = 0.0;
  if (missing_value_policy == 1) {
    imp_bin = weighted_bin_sum / obs_h;
  } else {
    (void)leaf_id;
    const uint64_t node_sig =
        (static_cast<uint64_t>(static_cast<uint32_t>(num_data)) << 20) ^
        (static_cast<uint64_t>(static_cast<uint32_t>(first_obs_bin + 1)) << 10) ^
        static_cast<uint64_t>(static_cast<uint32_t>(last_obs_bin + 1));
    uint64_t x = (static_cast<uint64_t>(missing_imputation_seed) << 32) ^
                 (static_cast<uint64_t>(tree_id) * 0x9e3779b97f4a7c15ULL) ^
                 (node_sig * 0x517cc1b727220a95ULL) ^
                 static_cast<uint64_t>(static_cast<uint32_t>(task->real_feature_index));
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= (x >> 31);
    const double u = static_cast<double>((x >> 11) & ((1ULL << 53) - 1)) * (1.0 / static_cast<double>(1ULL << 53));
    const double target = u * obs_h;
    double cdf = 0.0;
    int chosen = first_obs_bin;
    for (int b = first_obs_bin; b <= last_obs_bin; ++b) {
      if (b == mbin) continue;
      const double hb = get_h(b);
      if (!(hb > empty_h)) continue;
      cdf += hb;
      chosen = b;
      if (cdf >= target) {
        break;
      }
    }
    imp_bin = static_cast<double>(chosen);
  }

  const double cnt_factor = static_cast<double>(num_data) / total_h;
  const double min_gain_shift = parent_gain + min_gain_to_split;
  double best_gain = min_gain_shift;
  int best_thr = -1;
  bool best_default_left = true;
  double best_lg = 0.0, best_lh = 0.0, best_rg = 0.0, best_rh = 0.0;
  data_size_t best_lc = 0, best_rc = 0;
  double best_lout = 0.0, best_rout = 0.0;
  int64_t best_left_packed = 0;

  double obs_lg = 0.0;
  double obs_lh = 0.0;
  double occ_lh = 0.0;
  int64_t obs_lp = 0;
  const int last_thr = task->na_as_missing ? (num_bin - 3) : (num_bin - 2);
  if (last_thr < 0) {
    return;
  }
  int rand_thr = 0;
  if (use_rand && cuda_random != nullptr && last_thr > 0) {
    rand_thr = cuda_random->NextInt(0, last_thr + 1);
  }
  for (int t = 0; t <= last_thr; ++t) {
    if (t != mbin) {
      const double ht = get_h(t);
      obs_lg += get_g(t);
      obs_lh += ht;
      if constexpr (HIST_READER::kQuant) {
        obs_lp += get_p(t);
      }
      if (ht > empty_h) {
        occ_lh += ht;
      }
    }
    if (use_rand && t != rand_thr) {
      continue;
    }
    const double occ_rh = obs_h - occ_lh;
    if (!(occ_lh > empty_h) || !(occ_rh > empty_h)) {
      continue;
    }
    const bool go_left = (static_cast<double>(t) >= imp_bin);
    const double lg = go_left ? (obs_lg + mg) : obs_lg;
    const double lh = (go_left ? (obs_lh + mh) : obs_lh) + kEpsilon;
    const double rg = total_g - lg;
    const double rh = total_h - lh;
    const data_size_t lc = static_cast<data_size_t>(CUDARoundInt(lh * cnt_factor));
    const data_size_t rc = num_data - lc;
    if (lc < min_data_in_leaf || rc < min_data_in_leaf ||
        lh < min_sum_hessian_in_leaf || rh < min_sum_hessian_in_leaf) {
      continue;
    }
    double gain = 0.0;
    double lout = 0.0;
    double rout = 0.0;
    if constexpr (USE_MC) {
      const CUDAAdvancedMonotoneBounds b = GetMonotoneBoundsForThreshold(
          adv_bounds, task_index, static_cast<uint32_t>(t), leaf_constraint_min, leaf_constraint_max);
      const double lmin = go_left ? fmax(b.left_min, b.missing_min) : b.left_min;
      const double lmax = go_left ? fmin(b.left_max, b.missing_max) : b.left_max;
      const double rmin = go_left ? b.right_min : fmax(b.right_min, b.missing_min);
      const double rmax = go_left ? b.right_max : fmin(b.right_max, b.missing_max);
      gain = CUDALeafSplits::GetSplitGainsMCBoundsReg<USE_REG>(
          lg, lh, rg, rh, lambda_l1, lambda_l2, path_smooth, max_delta_step,
          lc, rc, parent_output, lmin, lmax, rmin, rmax, task->monotone_type);
      lout = CUDALeafSplits::CalculateSplittedLeafOutputMCReg<USE_REG>(
          lg, lh, lambda_l1, lambda_l2, path_smooth, max_delta_step, lc, parent_output,
          lmin, lmax);
      rout = CUDALeafSplits::CalculateSplittedLeafOutputMCReg<USE_REG>(
          rg, rh, lambda_l1, lambda_l2, path_smooth, max_delta_step, rc, parent_output,
          rmin, rmax);
    } else {
      gain = CUDALeafSplits::GetSplitGainsReg<USE_REG>(
          lg, lh, rg, rh, lambda_l1, lambda_l2, path_smooth, max_delta_step, lc, rc, parent_output);
      lout = CUDALeafSplits::CalculateSplittedLeafOutputReg<USE_REG>(
          lg, lh, lambda_l1, lambda_l2, path_smooth, max_delta_step, lc, parent_output);
      rout = CUDALeafSplits::CalculateSplittedLeafOutputReg<USE_REG>(
          rg, rh, lambda_l1, lambda_l2, path_smooth, max_delta_step, rc, parent_output);
    }
    if (gain > best_gain) {
      best_gain = gain;
      best_thr = t;
      best_default_left = go_left;
      best_lg = lg;
      best_lh = lh;
      best_rg = rg;
      best_rh = rh;
      best_lc = lc;
      best_rc = rc;
      best_lout = lout;
      best_rout = rout;
      if constexpr (HIST_READER::kQuant) {
        best_left_packed = go_left ? (obs_lp + mp) : obs_lp;
      }
    }
  }
  if (best_thr >= 0) {
    out->is_valid = true;
    out->inner_feature_index = task->inner_feature_index;
    out->threshold = static_cast<uint32_t>(best_thr);
    out->default_left = best_default_left;
    out->gain = (best_gain - min_gain_shift) * task->penalty;
    out->left_sum_gradients = best_lg;
    out->left_sum_hessians = best_lh - kEpsilon;
    out->left_count = best_lc;
    out->left_value = best_lout;
    out->left_gain = CUDALeafSplits::GetLeafGainGivenOutputReg<USE_REG>(
        best_lg, best_lh, lambda_l1, lambda_l2, best_lout);
    out->right_sum_gradients = best_rg;
    out->right_sum_hessians = best_rh - kEpsilon;
    out->right_count = best_rc;
    out->right_value = best_rout;
    out->right_gain = CUDALeafSplits::GetLeafGainGivenOutputReg<USE_REG>(
        best_rg, best_rh, lambda_l1, lambda_l2, best_rout);
    out->num_cat_threshold = 0;
    if constexpr (HIST_READER::kQuant) {
      out->left_sum_of_gradients_hessians = best_left_packed;
      out->right_sum_of_gradients_hessians = sum_gradients_hessians_total - best_left_packed;
    }
  }
}

// RANDOM categorical search (YDF's categorical_algorithm=RANDOM, Breiman 2001
// 5.1), the cat_random_search > 0 replacement for the sorted exact search. The
// reference implementation is FeatureHistogram::FindBestThresholdCategoricalInner
// in src/treelearner/feature_histogram.cpp; the constraint set and the gain
// formula are the exact search's.
//
// The parallel mapping INVERTS: the exact search puts one thread on each
// candidate THRESHOLD, which only works because the thresholds are prefixes of
// one sorted order and so share a prefix scan. Random subsets have no such
// structure, so a thread owns a whole TRIAL -- it draws its own subset and sums
// it serially -- and the sort, the prefix scans and the group-acceptance replay
// all drop out. Trials beyond blockDim.x are grid-strided.
//
// `candidate_bins` is the ascending, compacted list of the bins that pass
// cat_smooth (CPU's sorted_idx before its sort); both callers build it from
// their own scratch, so the search itself needs no scratch beyond the reduce.
// `l2` already carries cat_l2, and `min_gain_shift` the parent gain, as in the
// callers' exact branches.
// The leaf's monotone bounds for a categorical split (CPU FindBestThresholdCategoricalInner with USE_MC): a categorical
// feature carries no monotone direction of its own, but the leaf it splits may sit below a monotone split, and both
// child outputs must stay inside that leaf's [min, max]. The gain is measured at the clamped outputs, as on the CPU.
struct CatMonotoneBounds {
  double min;
  double max;
};

template <bool USE_REG, bool USE_MC>
__device__ __forceinline__ double CategoricalSplitGain(
  const double sum_left_gradient, const double sum_left_hessian, const double sum_right_gradient,
  const double sum_right_hessian, const double lambda_l1, const double l2, const double path_smooth,
  const double max_delta_step, const data_size_t left_count, const data_size_t right_count, const double parent_output,
  const CatMonotoneBounds bounds) {
  if (USE_MC) {
    return CUDALeafSplits::GetSplitGainsMCReg<USE_REG>(
      sum_left_gradient, sum_left_hessian, sum_right_gradient, sum_right_hessian, lambda_l1, l2, path_smooth,
      max_delta_step, left_count, right_count, parent_output, bounds.min, bounds.max, 0);
  }
  return CUDALeafSplits::GetSplitGainsReg<USE_REG>(
    sum_left_gradient, sum_left_hessian, sum_right_gradient, sum_right_hessian, lambda_l1, l2, path_smooth,
    max_delta_step, left_count, right_count, parent_output);
}

template <bool USE_REG, bool USE_MC>
__device__ __forceinline__ double CategoricalLeafOutput(
  const double sum_gradient, const double sum_hessian, const double lambda_l1, const double l2,
  const double path_smooth, const double max_delta_step, const data_size_t count, const double parent_output,
  const CatMonotoneBounds bounds) {
  if (USE_MC) {
    return CUDALeafSplits::CalculateSplittedLeafOutputMCReg<USE_REG>(
      sum_gradient, sum_hessian, lambda_l1, l2, path_smooth, max_delta_step, count, parent_output, bounds.min,
      bounds.max);
  }
  return CUDALeafSplits::CalculateSplittedLeafOutputReg<USE_REG>(
    sum_gradient, sum_hessian, lambda_l1, l2, path_smooth, max_delta_step, count, parent_output);
}

// Stored child leaf gain after a categorical split, consumed as parent_gain by
// quantized split finders on the child leaf (non-quantized finders recompute it
// with lambda_l2 directly). Matches CPU's FeatureHistogram::FindBestThresholdCategoricalInner:
//  - without path_smooth, uses unconstrained GetLeafGain with lambda_l2
//    (without cat_l2 or monotone clamping);
//  - with path_smooth > 0, evaluates GetLeafGainGivenOutput with lambda_l2 at
//    the stored child_output (preserving cat_l2 and monotone clamping).
// Quantized numerical finders separately recompute BeforeNumerical's smoothed
// baseline when path_smooth > 0.
template <bool USE_REG>
__device__ __forceinline__ double CategoricalChildLeafGain(
  const double sum_gradient, const double sum_hessian,
  const double lambda_l1, const double lambda_l2,
  const double path_smooth, const double max_delta_step,
  const data_size_t count, const double child_output) {
  if constexpr (USE_REG) {
    if (path_smooth > 0.0) {
      return CUDALeafSplits::GetLeafGainGivenOutputReg<true>(
        sum_gradient, sum_hessian, lambda_l1, lambda_l2, child_output);
    }
  }
  return CUDALeafSplits::GetLeafGainReg<USE_REG>(
    sum_gradient, sum_hessian, lambda_l1, lambda_l2,
    0.0, max_delta_step, count, 0.0);
}

template <bool USE_REG, typename HIST_READER, typename INDEX_T, bool USE_MC = false>
__device__ void FindBestSplitsForLeafKernelCategoricalRandom(
  const HIST_READER hist_reader,
  const SplitFindTask* task,
  CUDARandom* cuda_random,
  const INDEX_T* candidate_bins,
  const int num_cand,
  // input config parameter values
  const int cat_random_search,
  const double lambda_l1,
  const double lambda_l2,
  const double l2,
  const double path_smooth,
  const double max_delta_step,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const int max_cat_threshold,
  const int min_data_per_group,
  // input parent node information
  const double min_gain_shift,
  const double cnt_factor,
  const double sum_gradients,
  const double sum_hessians,
  const data_size_t num_data,
  const double parent_output,
  // canonical int64 leaf total (quant readers only; 0 for f64)
  const int64_t sum_gradients_hessians_total,
  // output parameters
  CUDASplitInfo* cuda_best_split_info,
  // the leaf's monotone bounds (USE_MC only)
  const CatMonotoneBounds bounds = CatMonotoneBounds{-DBL_MAX, DBL_MAX}) {
  __shared__ double shared_rand_gain_buffer[WARPSIZE];
  __shared__ bool shared_rand_found_buffer[WARPSIZE];
  __shared__ uint32_t shared_rand_trial_buffer[WARPSIZE];
  __shared__ uint32_t best_trial;
  __shared__ unsigned int node_seed;
  // One draw off the block's CUDARandom per node evaluation: the trial streams
  // fan out from it, so the shared LCG advances exactly once and its state
  // stays a function of how many nodes this task has been evaluated for.
  if (threadIdx.x == 0) {
    node_seed = static_cast<unsigned int>(cuda_random->NextInt(0, 0x7FFFFFFF));
  }
  __syncthreads();

  const int max_num_cat = min(max_cat_threshold, (num_cand + 1) / 2);
  double local_gain = min_gain_shift;
  bool trial_found = false;
  uint32_t local_best_trial = 0;
  double best_sum_left_gradient = 0.0;
  double best_sum_left_hessian = 0.0;
  data_size_t best_left_count = 0;
  int best_subset_size = 0;

  for (int trial = static_cast<int>(threadIdx.x);
       trial < cat_random_search && max_num_cat > 0;
       trial += static_cast<int>(blockDim.x)) {
    uint64_t state = CatTrialSeed(node_seed, trial);
    const int subset_size = CatTrialSubsetSize(&state, max_num_cat);
    double sum_left_gradient = 0.0;
    double sum_left_hessian = kEpsilon;
    data_size_t left_count = 0;
    int remaining_needed = subset_size;
    for (int k = 0; k < num_cand && remaining_needed > 0; ++k) {
      if (!CatCandidateSelected(&state, num_cand - k, remaining_needed)) {
        continue;
      }
      --remaining_needed;
      const int bin = static_cast<int>(candidate_bins[k]);
      const double hess = hist_reader.Hess(bin);
      sum_left_gradient += hist_reader.Grad(bin);
      sum_left_hessian += hess;
      // CPU rounds each category's count separately and sums the roundings.
      left_count += static_cast<data_size_t>(CUDARoundInt(hess * cnt_factor));
    }
    // categories filtered by cat_smooth, and categories unseen in this node,
    // always go right
    const data_size_t right_count = num_data - left_count;
    if (left_count < min_data_in_leaf || left_count < min_data_per_group ||
        sum_left_hessian < min_sum_hessian_in_leaf) {
      continue;
    }
    if (right_count < min_data_in_leaf || right_count < min_data_per_group) {
      continue;
    }
    const double sum_right_hessian = sum_hessians - sum_left_hessian;
    if (sum_right_hessian < min_sum_hessian_in_leaf) {
      continue;
    }
    const double sum_right_gradient = sum_gradients - sum_left_gradient;
    const double current_gain = CategoricalSplitGain<USE_REG, USE_MC>(
      sum_left_gradient, sum_left_hessian, sum_right_gradient, sum_right_hessian,
      lambda_l1, l2, path_smooth, max_delta_step, left_count, right_count, parent_output, bounds);
    // Running MAXIMUM over the grid-stride trials this thread owns; strict '>'
    // keeps the lowest trial index on an exact tie, matching CPU's scan over
    // its trial sequence.
    if (current_gain > local_gain) {
      local_gain = current_gain;
      trial_found = true;
      local_best_trial = static_cast<uint32_t>(trial);
      best_sum_left_gradient = sum_left_gradient;
      best_sum_left_hessian = sum_left_hessian;
      best_left_count = left_count;
      best_subset_size = subset_size;
    }
  }
  __syncthreads();
  // Reduce on the TRIAL index, not the thread index: above blockDim.x trials a
  // thread owns several, and trials across the stride boundary do not order
  // like thread indices. Trials are disjoint across threads (trial mod
  // blockDim.x == threadIdx.x), so exactly one writer matches below.
  const uint32_t result = ReduceBestGain(local_gain, trial_found, local_best_trial,
    shared_rand_gain_buffer, shared_rand_found_buffer, shared_rand_trial_buffer);
  if (threadIdx.x == 0) {
    best_trial = result;
  }
  __syncthreads();
  if (trial_found && local_best_trial == best_trial) {
    cuda_best_split_info->is_valid = true;
    cuda_best_split_info->num_cat_threshold = best_subset_size;
    cuda_best_split_info->gain = (local_gain - min_gain_shift) * task->penalty;
    cuda_best_split_info->default_left = false;
    // The winning subset is a draw, not a function of the thread index, so the
    // winner re-runs its own trial stream to emit it (one pass over the
    // candidates by one thread). Caching every trial's mask in shared memory
    // instead would cost blockDim.x * max_cat_threshold slots. Candidates are
    // ascending, so the emitted set is ascending, like CPU's sorted left set.
    uint64_t state = CatTrialSeed(node_seed, static_cast<int>(local_best_trial));
    const int subset_size = CatTrialSubsetSize(&state, max_num_cat);
    int remaining_needed = subset_size;
    int num_emitted = 0;
    int64_t left_packed = 0;
    for (int k = 0; k < num_cand && remaining_needed > 0; ++k) {
      if (!CatCandidateSelected(&state, num_cand - k, remaining_needed)) {
        continue;
      }
      --remaining_needed;
      const int bin = static_cast<int>(candidate_bins[k]);
      // slab slot pre-assigned by AllocateCatVectorsKernel; capacity is
      // max_num_categories_in_split, which bounds subset_size <= max_num_cat
      // exactly as it bounds the exact search's threshold + 1
      (cuda_best_split_info->cat_threshold)[num_emitted] =
        static_cast<uint32_t>(bin + task->mfb_offset);
      ++num_emitted;
      if (HIST_READER::kQuant) {
        left_packed += hist_reader.Packed(bin);
      }
    }
    if (HIST_READER::kQuant) {
      // exact int64 left sums over the selected categories: the quantized
      // pipeline seeds the child leaf structs from these packed fields
      cuda_best_split_info->left_sum_of_gradients_hessians = left_packed;
      cuda_best_split_info->right_sum_of_gradients_hessians =
        sum_gradients_hessians_total - left_packed;
    }
    const double sum_left_gradient = best_sum_left_gradient;
    const double sum_left_hessian = best_sum_left_hessian;
    // CPU stores the sum of per-category roundings; the child leaf inherits
    // this count, so rounding the summed hessian here would diverge by a
    // category and shift every child decision.
    const data_size_t left_count = best_left_count;
    const double sum_right_gradient = sum_gradients - sum_left_gradient;
    const double sum_right_hessian = sum_hessians - sum_left_hessian;
    const data_size_t right_count = static_cast<data_size_t>(CUDARoundInt(sum_right_hessian * cnt_factor));
    const double left_output = CategoricalLeafOutput<USE_REG, USE_MC>(sum_left_gradient,
      sum_left_hessian, lambda_l1, l2, path_smooth, max_delta_step, left_count, parent_output, bounds);
    const double right_output = CategoricalLeafOutput<USE_REG, USE_MC>(sum_right_gradient,
      sum_right_hessian, lambda_l1, l2, path_smooth, max_delta_step, right_count, parent_output, bounds);
    cuda_best_split_info->left_sum_gradients = sum_left_gradient;
    cuda_best_split_info->left_sum_hessians = sum_left_hessian;
    cuda_best_split_info->left_count = left_count;
    cuda_best_split_info->right_sum_gradients = sum_right_gradient;
    cuda_best_split_info->right_sum_hessians = sum_right_hessian;
    cuda_best_split_info->right_count = right_count;
    cuda_best_split_info->left_value = left_output;
    cuda_best_split_info->left_gain = CategoricalChildLeafGain<USE_REG>(
      sum_left_gradient, sum_left_hessian, lambda_l1, lambda_l2,
      path_smooth, max_delta_step, left_count, left_output);
    cuda_best_split_info->right_value = right_output;
    cuda_best_split_info->right_gain = CategoricalChildLeafGain<USE_REG>(
      sum_right_gradient, sum_right_hessian, lambda_l1, lambda_l2,
      path_smooth, max_delta_step, right_count, right_output);
  }
}

template <bool USE_SPECIAL, typename HIST_READER, bool USE_MC = false>
__device__ void FindBestSplitsForLeafKernelCategoricalInner(
  // input feature information
  const HIST_READER hist_reader,
  // input task information
  const SplitFindTask* task,
  CUDARandom* cuda_random,
  const bool use_rand_arg,
  // input config parameter values
  const double lambda_l1,
  const double lambda_l2,
  const double path_smooth,
  const double max_delta_step,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  const double cat_smooth,
  const double cat_l2,
  const int max_cat_threshold,
  const int min_data_per_group,
  const int cat_random_search,
  // input parent node information
  const double parent_gain,
  const double sum_gradients,
  const double sum_hessians,
  const data_size_t num_data,
  const double parent_output,
  // canonical int64 leaf total (quant readers only; 0 for f64)
  const int64_t sum_gradients_hessians_total,
  // output parameters
  CUDASplitInfo* cuda_best_split_info,
  // the leaf's monotone bounds (USE_MC only)
  const CatMonotoneBounds bounds = CatMonotoneBounds{-DBL_MAX, DBL_MAX},
  // paired bounded prefix scan + lane-0 group-acceptance bitmask (warp_find_mixed_cat)
  const bool cat_prefix_fast = true) {
  const bool use_rand = USE_SPECIAL && use_rand_arg;
  const bool use_l1 = USE_SPECIAL && (lambda_l1 > 0.0);
  const bool use_smoothing = USE_SPECIAL && (path_smooth > 0.0);
  __shared__ CatReduceScratch shared_reduce_scratch;
  __shared__ bool shared_found_buffer[WARPSIZE];
  __shared__ uint32_t shared_thread_index_buffer[WARPSIZE];
  __shared__ uint32_t best_thread_index;
  const double cnt_factor = num_data / sum_hessians;
  const double min_gain_shift = parent_gain + min_gain_to_split;
  double l2 = lambda_l2;
  const bool can_prune = !use_rand && !USE_MC && !use_l1 && !use_smoothing &&
      !(max_delta_step > 0.0) && min_gain_shift >= 0.0;
  const float min_shift_lo = (can_prune && isfinite(min_gain_shift)) ?
      __double2float_rd(min_gain_shift) : -INFINITY;

  double local_gain = min_gain_shift;
  bool threshold_found = false;

  cuda_best_split_info->is_valid = false;

  const int bin_start = 1 - task->mfb_offset;
  const int bin_end = task->num_bin - task->mfb_offset;
  const int threadIdx_x = static_cast<int>(threadIdx.x);

  __shared__ int rand_threshold;

  if (task->is_one_hot) {
    const float l2_32 = __double2float_rn(l2);
    if (use_rand && threadIdx.x == 0) {
      rand_threshold = 0;
      if (bin_end > bin_start) {
        rand_threshold = cuda_random->NextInt(bin_start, bin_end);
      }
    }
    __syncthreads();
    bool candidate = false;
    double cand_grad = 0.0;
    double cand_hess = 0.0;
    data_size_t cand_cnt = 0;
    if (threadIdx_x >= bin_start && threadIdx_x < bin_end) {
      const double grad = hist_reader.Grad(threadIdx_x);
      const double hess = hist_reader.Hess(threadIdx_x);
      const data_size_t cnt =
            static_cast<data_size_t>(CUDARoundInt(hess * cnt_factor));
      if (cnt >= min_data_in_leaf && hess >= min_sum_hessian_in_leaf) {
        const data_size_t other_count = num_data - cnt;
        if (other_count >= min_data_in_leaf) {
          const double sum_other_hessian = sum_hessians - hess - kEpsilon;
          if (sum_other_hessian >= min_sum_hessian_in_leaf && (!use_rand || static_cast<int>(threadIdx_x) == rand_threshold)) {
            candidate = true;
            cand_grad = grad;
            cand_hess = hess;
            cand_cnt = cnt;
          }
        }
      }
    }
    if (can_prune) {
      float bound_lo = -INFINITY;
      float bound_hi = INFINITY;
      if (candidate) {
        CatSplitGainBoundsF32(sum_gradients - cand_grad, sum_hessians - cand_hess - kEpsilon,
                           cand_grad, cand_hess + kEpsilon,
                           l2, l2_32, &bound_lo, &bound_hi);
      }
      const float best_lo = CategoricalMaxBoundF32(
          candidate ? bound_lo : -INFINITY, bin_end, shared_reduce_scratch.prune);
      if (candidate && PrunedByGainBoundsF32(bound_hi, best_lo, min_shift_lo)) {
        candidate = false;
      }
    }
    if (candidate) {
      const double current_gain = CategoricalSplitGain<USE_SPECIAL, USE_MC>(
        sum_gradients - cand_grad, sum_hessians - cand_hess - kEpsilon, cand_grad,
        cand_hess + kEpsilon, lambda_l1,
        l2, path_smooth, max_delta_step, num_data - cand_cnt, cand_cnt, parent_output, bounds);
      if (current_gain > min_gain_shift) {
        local_gain = current_gain;
        threshold_found = true;
      }
    }
    __syncthreads();
    const uint32_t result = ReduceBestGain(local_gain, threshold_found, threadIdx_x, shared_reduce_scratch.gain, shared_found_buffer, shared_thread_index_buffer);
    if (threadIdx_x == 0) {
      best_thread_index = result;
    }
    __syncthreads();
    if (threshold_found && threadIdx_x == best_thread_index) {
      cuda_best_split_info->is_valid = true;
      cuda_best_split_info->num_cat_threshold = 1;
      cuda_best_split_info->gain = (local_gain - min_gain_shift) * task->penalty;
      *(cuda_best_split_info->cat_threshold) = static_cast<uint32_t>(threadIdx_x + task->mfb_offset);
      cuda_best_split_info->default_left = false;
      if (HIST_READER::kQuant) {
        const int64_t left_packed = hist_reader.Packed(threadIdx_x);
        cuda_best_split_info->left_sum_of_gradients_hessians = left_packed;
        cuda_best_split_info->right_sum_of_gradients_hessians =
          sum_gradients_hessians_total - left_packed;
      }
      const double sum_left_gradient = hist_reader.Grad(threadIdx_x);
      const double sum_left_hessian = hist_reader.Hess(threadIdx_x);
      const data_size_t left_count = static_cast<data_size_t>(CUDARoundInt(sum_left_hessian * cnt_factor));
      const double sum_right_gradient = sum_gradients - sum_left_gradient;
      const double sum_right_hessian = sum_hessians - sum_left_hessian;
      const data_size_t right_count = static_cast<data_size_t>(CUDARoundInt(sum_right_hessian * cnt_factor));
      const double left_output = CategoricalLeafOutput<USE_SPECIAL, USE_MC>(sum_left_gradient,
        sum_left_hessian, lambda_l1, l2, path_smooth, max_delta_step, left_count, parent_output, bounds);
      const double right_output = CategoricalLeafOutput<USE_SPECIAL, USE_MC>(sum_right_gradient,
        sum_right_hessian, lambda_l1, l2, path_smooth, max_delta_step, right_count, parent_output, bounds);
      cuda_best_split_info->left_sum_gradients = sum_left_gradient;
      cuda_best_split_info->left_sum_hessians = sum_left_hessian;
      cuda_best_split_info->left_count = left_count;
      cuda_best_split_info->right_sum_gradients = sum_right_gradient;
      cuda_best_split_info->right_sum_hessians = sum_right_hessian;
      cuda_best_split_info->right_count = right_count;
      cuda_best_split_info->left_value = left_output;
      cuda_best_split_info->left_gain = CategoricalChildLeafGain<USE_SPECIAL>(
        sum_left_gradient, sum_left_hessian, lambda_l1, lambda_l2,
        path_smooth, max_delta_step, left_count, left_output);
      cuda_best_split_info->right_value = right_output;
      cuda_best_split_info->right_gain = CategoricalChildLeafGain<USE_SPECIAL>(
        sum_right_gradient, sum_right_hessian, lambda_l1, lambda_l2,
        path_smooth, max_delta_step, right_count, right_output);
    }
  } else {
    // 2x blockDim.x so SequentialPrefixSumPair can interleave grad/hess chains
    // while BitonicArgSortKeyVal_1024 uses the first blockDim.x uint64_t slots.
    union CatSharedValueBuffer {
      double f64[2 * NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER];
      uint64_t u64[2 * NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER];
    };
    __shared__ CatSharedValueBuffer shared_value_buf;
    __shared__ int16_t shared_index_buffer[NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER];
    __shared__ uint16_t shared_mem_buffer_uint16[WARPSIZE];
    __shared__ data_size_t shared_mem_buffer_cnt[WARPSIZE];
    __shared__ data_size_t shared_count_buffer[NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER];
    __shared__ uint64_t shared_accepted_mask;
    __shared__ int used_bin;
    l2 += cat_l2;
    const float l2_32 = __double2float_rn(l2);
    uint16_t is_valid_bin = 0;
    int best_dir = 0;
    double best_sum_left_gradient = 0.0f;
    double best_sum_left_hessian = 0.0f;
    // Registered per thread: the count buffers hold only the LAST pass's
    // prefixes at write-out time, so the winning pass's count must ride along
    // with the other best_* registers.
    data_size_t best_left_count = 0;
    if (cat_random_search > 0) {
      // Compact the cat_smooth-passing bins into shared_index_buffer -- the
      // RANDOM search needs the candidate list, not the sorted order, so the
      // bitonic sort below is skipped entirely. Same candidate rule and same
      // <= blockDim.x bin window as the exact branch.
      if (threadIdx_x >= bin_start && threadIdx_x < bin_end &&
          CUDARoundInt(hist_reader.Hess(threadIdx_x) * cnt_factor) >= cat_smooth) {
        is_valid_bin = 1;
      }
      const data_size_t candidate_prefix =
        ShufflePrefixSum<data_size_t>(static_cast<data_size_t>(is_valid_bin), shared_mem_buffer_cnt);
      if (threadIdx.x == blockDim.x - 1) {
        used_bin = static_cast<int>(candidate_prefix);
      }
      if (is_valid_bin) {
        shared_index_buffer[candidate_prefix - 1] = static_cast<int16_t>(threadIdx_x);
      }
      __syncthreads();
      FindBestSplitsForLeafKernelCategoricalRandom<USE_SPECIAL, HIST_READER, int16_t, USE_MC>(
        hist_reader, task, cuda_random, shared_index_buffer, used_bin,
        cat_random_search, lambda_l1, lambda_l2, l2, path_smooth, max_delta_step,
        min_data_in_leaf, min_sum_hessian_in_leaf, max_cat_threshold, min_data_per_group,
        min_gain_shift, cnt_factor, sum_gradients, sum_hessians, num_data, parent_output,
        sum_gradients_hessians_total, cuda_best_split_info, bounds);
      return;
    }
    uint64_t sort_key = kOrderedUint64Invalid;
    if (threadIdx_x >= bin_start && threadIdx_x < bin_end) {
      const double hess = hist_reader.Hess(threadIdx_x);
      if (CUDARoundInt(hess * cnt_factor) >= cat_smooth) {
        const double grad = hist_reader.Grad(threadIdx_x);
        const double sort_val = grad / (hess + cat_smooth);
        const uint64_t raw_bits = static_cast<uint64_t>(__double_as_longlong(sort_val));
        sort_key = DoubleBitsToOrderedUint64WithNaN(raw_bits);
        is_valid_bin = 1;
      }
    }
    const int local_used_bin = ShuffleReduceSum<uint16_t>(is_valid_bin, shared_mem_buffer_uint16, blockDim.x);
    if (threadIdx_x == 0) {
      used_bin = local_used_bin;
    }
    __syncthreads();
    if (used_bin == 0) {
      return;
    }
    // Precondition: !use_global_memory_ guarantees every categorical feature has
    // bin_end <= blockDim.x (features with >256 stored categorical bins route to
    // FindBestSplitsForLeafKernelCategoricalInner_GlobalMemory).
    const int sortable_bin_end = min(bin_end, static_cast<int>(blockDim.x));
    // Order-preserving uint64_t bit-key sort in warp-shuffle + coalesced SMEM:
    // strict total order across all IEEE-754 doubles (including +-0.0, +-inf, NaN)
    // with kOrderedUint64Invalid strictly above every valid key, so bin 0,
    // filtered bins, and power-of-2 padding can never leak into [0, used_bin).
    BitonicArgSortKeyVal_1024<uint64_t, int16_t, true>(
      sort_key, static_cast<int16_t>(threadIdx_x),
      shared_value_buf.u64, shared_index_buffer, static_cast<int16_t>(sortable_bin_end));
    const int max_num_cat = min(max_cat_threshold, (used_bin + 1) / 2);
    // Number of candidate thresholds CPU would walk in each direction.
    const int num_cat_thresholds = min(used_bin, max_num_cat);
    // shared_value_buf held the sort keys; the sort is done with it, so both
    // passes below reuse shared_value_buf.f64 to publish their prefix-hessian scan.

    uint32_t winner_thread_index = 0;
    if (cat_prefix_fast && num_cat_thresholds <= warpSize) {
      // Warp-0 simultaneous 2-direction fast path (covers default max_cat_threshold=32):
      // all <= 32 candidate thresholds of both scan directions live inside warp 0.
      // Runs all 4 FP64 prefix chains in 4 warp lanes simultaneously (2x fewer FP64
      // warp instructions), both group-acceptance masks in 2 lanes simultaneously,
      // joint FP32 pruning across both directions, and warp-only reduction with
      // zero __syncthreads() barriers.
      if (threadIdx_x < warpSize) {
        const unsigned int lane = threadIdx.x;
        const uint32_t mask = 0xffffffffu;
        int rand_thr = 0;
        if (use_rand) {
          if (lane == 0u) {
            const int max_threshold = max(num_cat_thresholds - 1, 0);
            if (max_threshold > 0) {
              rand_thr = cuda_random->NextInt(0, max_threshold);
            }
          }
          rand_thr = __shfl_sync(mask, rand_thr, 0);
        }
        double g1 = 0.0;
        double h1 = 0.0;
        double g2 = 0.0;
        double h2 = 0.0;
        data_size_t c1 = 0;
        data_size_t c2 = 0;
        if (threadIdx_x < num_cat_thresholds) {
          const int bin1 = shared_index_buffer[threadIdx_x];
          g1 = hist_reader.Grad(bin1);
          h1 = hist_reader.Hess(bin1);
          c1 = static_cast<data_size_t>(CUDARoundInt(h1 * cnt_factor));
          const int bin2 = shared_index_buffer[used_bin - 1 - threadIdx_x];
          g2 = hist_reader.Grad(bin2);
          h2 = hist_reader.Hess(bin2);
          c2 = static_cast<data_size_t>(CUDARoundInt(h2 * cnt_factor));
        }
        if (lane == 0u) {
          h1 += kEpsilon;
          h2 += kEpsilon;
        }
        shared_value_buf.f64[4u * lane + 0u] = g1;
        shared_value_buf.f64[4u * lane + 1u] = h1;
        shared_value_buf.f64[4u * lane + 2u] = g2;
        shared_value_buf.f64[4u * lane + 3u] = h2;
        for (uint32_t offset = 1u; offset < static_cast<uint32_t>(warpSize); offset <<= 1) {
          const data_size_t o1 = __shfl_up_sync(mask, c1, offset);
          const data_size_t o2 = __shfl_up_sync(mask, c2, offset);
          if (lane >= offset) {
            c1 += o1;
            c2 += o2;
          }
        }
        shared_count_buffer[2u * lane + 0u] = c1;
        shared_count_buffer[2u * lane + 1u] = c2;
        __syncwarp(mask);
        if (lane < 4u) {
          double* chain = shared_value_buf.f64 + lane;
          double acc = chain[0];
          #pragma unroll 4
          for (int i = 1; i < num_cat_thresholds; ++i) {
            acc += chain[4 * i];
            chain[4 * i] = acc;
          }
        }
        __syncwarp(mask);
        uint64_t lane_mask = 0ull;
        if (lane < 2u) {
          lane_mask = ComputeCategoricalGroupAcceptedMask(
              shared_value_buf.f64 + (lane == 0u ? 1 : 3),
              shared_count_buffer + lane,
              num_cat_thresholds, num_data, sum_hessians,
              min_data_in_leaf, min_sum_hessian_in_leaf, min_data_per_group, 4, 2);
        }
        const uint64_t mask1 = __shfl_sync(mask, lane_mask, 0);
        const uint64_t mask2 = __shfl_sync(mask, lane_mask, 1);
        bool cand1 = threadIdx_x < num_cat_thresholds &&
            (((mask1 >> lane) & 1ull) != 0ull) &&
            (!use_rand || threadIdx_x == rand_thr);
        bool cand2 = threadIdx_x < num_cat_thresholds &&
            (((mask2 >> lane) & 1ull) != 0ull) &&
            (!use_rand || threadIdx_x == rand_thr);
        if (can_prune) {
          float lo1 = -INFINITY;
          float hi1 = INFINITY;
          float lo2 = -INFINITY;
          float hi2 = INFINITY;
          if (cand1) {
            const double slg = shared_value_buf.f64[4u * lane + 0u];
            const double slh = shared_value_buf.f64[4u * lane + 1u];
            CatSplitGainBoundsF32(slg, slh, sum_gradients - slg, sum_hessians - slh,
                               l2, l2_32, &lo1, &hi1);
          }
          if (cand2) {
            const double slg = shared_value_buf.f64[4u * lane + 2u];
            const double slh = shared_value_buf.f64[4u * lane + 3u];
            CatSplitGainBoundsF32(slg, slh, sum_gradients - slg, sum_hessians - slh,
                               l2, l2_32, &lo2, &hi2);
          }
          float best_lo = fmaxf(lo1, lo2);
          for (uint32_t offset = static_cast<uint32_t>(warpSize) / 2u; offset > 0u; offset >>= 1) {
            best_lo = fmaxf(best_lo, __shfl_xor_sync(mask, best_lo, offset));
          }
          if (cand1 && PrunedByGainBoundsF32(hi1, best_lo, min_shift_lo)) {
            cand1 = false;
          }
          if (cand2 && PrunedByGainBoundsF32(hi2, best_lo, min_shift_lo)) {
            cand2 = false;
          }
        }
        if (cand1) {
          const double slg = shared_value_buf.f64[4u * lane + 0u];
          const double slh = shared_value_buf.f64[4u * lane + 1u];
          const double current_gain = CategoricalSplitGain<USE_SPECIAL, USE_MC>(
              slg, slh, sum_gradients - slg, sum_hessians - slh,
              lambda_l1, l2, path_smooth, max_delta_step, c1, num_data - c1,
              parent_output, bounds);
          if (current_gain > local_gain) {
            local_gain = current_gain;
            threshold_found = true;
            best_dir = 1;
            best_sum_left_gradient = slg;
            best_sum_left_hessian = slh;
            best_left_count = c1;
          }
        }
        if (cand2) {
          const double slg = shared_value_buf.f64[4u * lane + 2u];
          const double slh = shared_value_buf.f64[4u * lane + 3u];
          const double current_gain = CategoricalSplitGain<USE_SPECIAL, USE_MC>(
              slg, slh, sum_gradients - slg, sum_hessians - slh,
              lambda_l1, l2, path_smooth, max_delta_step, c2, num_data - c2,
              parent_output, bounds);
          if (current_gain > local_gain) {
            local_gain = current_gain;
            threshold_found = true;
            best_dir = -1;
            best_sum_left_gradient = slg;
            best_sum_left_hessian = slh;
            best_left_count = c2;
          }
        }
        winner_thread_index = __shfl_sync(
            mask, ReduceBestGainBlock(local_gain, threshold_found, lane), 0);
      }
    } else {
      if (use_rand && threadIdx_x == 0) {
        rand_threshold = 0;
        const int max_threshold = max(min(max_num_cat, used_bin) - 1, 0);
        if (max_threshold > 0) {
          rand_threshold = cuda_random->NextInt(0, max_threshold);
        }
      }

      // left to right
      double grad = 0.0f;
      double hess = 0.0f;
      data_size_t cat_cnt = 0;
      if (threadIdx_x < used_bin && threadIdx_x < max_num_cat) {
        const int sorted_bin = shared_index_buffer[threadIdx_x];
        grad = hist_reader.Grad(sorted_bin);
        hess = hist_reader.Hess(sorted_bin);
        // CPU rounds each category's count separately and sums the roundings;
        // rounding the summed hessian disagrees with that by a category
        // whenever the two roundings differ.
        cat_cnt = static_cast<data_size_t>(CUDARoundInt(hess * cnt_factor));
      }
      if (threadIdx_x == 0) {
        hess += kEpsilon;
      }
      __syncthreads();
      // CPU-order scans (see SequentialPrefixSum / SequentialPrefixSumPair);
      // shared_value_buf.f64 is free scratch here -- its prefix contents are
      // (re)stored right below. The count prefix stays a shuffle scan: integer
      // sums are order-invariant.
      double sum_left_gradient = grad;
      double sum_left_hessian = hess;
      if (cat_prefix_fast) {
        SequentialPrefixSumPair<double>(&sum_left_gradient, &sum_left_hessian,
          shared_value_buf.f64, static_cast<unsigned int>(num_cat_thresholds));
      } else {
        sum_left_gradient = SequentialPrefixSum<double>(grad, shared_value_buf.f64);
        sum_left_hessian = SequentialPrefixSum<double>(hess, shared_value_buf.f64);
      }
      data_size_t left_count_prefix =
        ShufflePrefixSum<data_size_t>(cat_cnt, shared_mem_buffer_cnt);
      __syncthreads();
      if (threadIdx_x < num_cat_thresholds) {
        shared_value_buf.f64[threadIdx_x] = sum_left_hessian;
        shared_count_buffer[threadIdx_x] = left_count_prefix;
      }
      __syncthreads();
      const bool use_accepted_mask = cat_prefix_fast && num_cat_thresholds <= 64;
      if (use_accepted_mask) {
        if (threadIdx_x == 0) {
          shared_accepted_mask = ComputeCategoricalGroupAcceptedMask(
            shared_value_buf.f64, shared_count_buffer, num_cat_thresholds,
            num_data, sum_hessians, min_data_in_leaf, min_sum_hessian_in_leaf,
            min_data_per_group);
        }
        __syncthreads();
      }
      float pass1_best_lo = -INFINITY;
      {
        bool candidate = false;
        if (threadIdx_x < num_cat_thresholds) {
          const bool group_accepted = use_accepted_mask ?
            (((shared_accepted_mask >> threadIdx_x) & 1ull) != 0ull) :
            SequentialCategoricalGroupAccepted(shared_value_buf.f64, shared_count_buffer,
              threadIdx_x, num_cat_thresholds,
              num_data, sum_hessians, min_data_in_leaf, min_sum_hessian_in_leaf,
              min_data_per_group);
          candidate = group_accepted &&
            (!use_rand || threadIdx_x == static_cast<int>(rand_threshold));
        }
        if (can_prune) {
          float bound_lo = -INFINITY;
          float bound_hi = INFINITY;
          if (candidate) {
            CatSplitGainBoundsF32(sum_left_gradient, sum_left_hessian,
                               sum_gradients - sum_left_gradient, sum_hessians - sum_left_hessian,
                               l2, l2_32, &bound_lo, &bound_hi);
          }
          pass1_best_lo = CategoricalMaxBoundF32(
              candidate ? bound_lo : -INFINITY, num_cat_thresholds, shared_reduce_scratch.prune);
          if (candidate && PrunedByGainBoundsF32(bound_hi, pass1_best_lo, min_shift_lo)) {
            candidate = false;
          }
        }
        if (candidate) {
          const data_size_t left_count = left_count_prefix;
          const double current_gain = CategoricalSplitGain<USE_SPECIAL, USE_MC>(
            sum_left_gradient, sum_left_hessian,
            sum_gradients - sum_left_gradient, sum_hessians - sum_left_hessian, lambda_l1,
            l2, path_smooth, max_delta_step, left_count, num_data - left_count, parent_output, bounds);
          // gain with split is worse than without split
          if (current_gain > local_gain) {
            local_gain = current_gain;
            threshold_found = true;
            best_dir = 1;
            best_sum_left_gradient = sum_left_gradient;
            best_sum_left_hessian = sum_left_hessian;
            best_left_count = left_count;
          }
        }
      }
      __syncthreads();

      // right to left
      grad = 0.0f;
      hess = 0.0f;
      cat_cnt = 0;
      if (threadIdx_x < used_bin && threadIdx_x < max_num_cat) {
        const int sorted_bin = shared_index_buffer[used_bin - 1 - threadIdx_x];
        grad = hist_reader.Grad(sorted_bin);
        hess = hist_reader.Hess(sorted_bin);
        cat_cnt = static_cast<data_size_t>(CUDARoundInt(hess * cnt_factor));
      }
      if (threadIdx_x == 0) {
        hess += kEpsilon;
      }
      __syncthreads();
      sum_left_gradient = grad;
      sum_left_hessian = hess;
      if (cat_prefix_fast) {
        SequentialPrefixSumPair<double>(&sum_left_gradient, &sum_left_hessian,
          shared_value_buf.f64, static_cast<unsigned int>(num_cat_thresholds));
      } else {
        sum_left_gradient = SequentialPrefixSum<double>(grad, shared_value_buf.f64);
        sum_left_hessian = SequentialPrefixSum<double>(hess, shared_value_buf.f64);
      }
      left_count_prefix = ShufflePrefixSum<data_size_t>(cat_cnt, shared_mem_buffer_cnt);
      __syncthreads();
      if (threadIdx_x < num_cat_thresholds) {
        shared_value_buf.f64[threadIdx_x] = sum_left_hessian;
        shared_count_buffer[threadIdx_x] = left_count_prefix;
      }
      __syncthreads();
      if (use_accepted_mask) {
        if (threadIdx_x == 0) {
          shared_accepted_mask = ComputeCategoricalGroupAcceptedMask(
            shared_value_buf.f64, shared_count_buffer, num_cat_thresholds,
            num_data, sum_hessians, min_data_in_leaf, min_sum_hessian_in_leaf,
            min_data_per_group);
        }
        __syncthreads();
      }
      {
        bool candidate = false;
        if (threadIdx_x < num_cat_thresholds) {
          const bool group_accepted = use_accepted_mask ?
            (((shared_accepted_mask >> threadIdx_x) & 1ull) != 0ull) :
            SequentialCategoricalGroupAccepted(shared_value_buf.f64, shared_count_buffer,
              threadIdx_x, num_cat_thresholds,
              num_data, sum_hessians, min_data_in_leaf, min_sum_hessian_in_leaf,
              min_data_per_group);
          candidate = group_accepted &&
            (!use_rand || threadIdx_x == static_cast<int>(rand_threshold));
        }
        if (can_prune) {
          float bound_lo = -INFINITY;
          float bound_hi = INFINITY;
          if (candidate) {
            CatSplitGainBoundsF32(sum_left_gradient, sum_left_hessian,
                               sum_gradients - sum_left_gradient, sum_hessians - sum_left_hessian,
                               l2, l2_32, &bound_lo, &bound_hi);
          }
          const float pass2_best_lo = CategoricalMaxBoundF32(
              candidate ? bound_lo : -INFINITY, num_cat_thresholds, shared_reduce_scratch.prune);
          const float best_lo = fmaxf(pass1_best_lo, pass2_best_lo);
          if (candidate && PrunedByGainBoundsF32(bound_hi, best_lo, min_shift_lo)) {
            candidate = false;
          }
        }
        if (candidate) {
          const data_size_t left_count = left_count_prefix;
          const double current_gain = CategoricalSplitGain<USE_SPECIAL, USE_MC>(
            sum_left_gradient, sum_left_hessian,
            sum_gradients - sum_left_gradient, sum_hessians - sum_left_hessian, lambda_l1,
            l2, path_smooth, max_delta_step, left_count, num_data - left_count, parent_output, bounds);
          // gain with split is worse than without split
          if (current_gain > local_gain) {
            local_gain = current_gain;
            threshold_found = true;
            best_dir = -1;
            best_sum_left_gradient = sum_left_gradient;
            best_sum_left_hessian = sum_left_hessian;
            best_left_count = left_count;
          }
        }
      }
      __syncthreads();

      const uint32_t result = ReduceBestGain(local_gain, threshold_found, threadIdx_x, shared_reduce_scratch.gain, shared_found_buffer, shared_thread_index_buffer);
      if (threadIdx_x == 0) {
        best_thread_index = result;
      }
      __syncthreads();
      winner_thread_index = best_thread_index;
    }
    if (threshold_found && threadIdx.x == winner_thread_index) {
      cuda_best_split_info->is_valid = true;
      cuda_best_split_info->num_cat_threshold = threadIdx_x + 1;
      cuda_best_split_info->gain = (local_gain - min_gain_shift) * task->penalty;
      if (best_dir == 1) {
        for (int i = 0; i < threadIdx_x + 1; ++i) {
          (cuda_best_split_info->cat_threshold)[i] = shared_index_buffer[i] + task->mfb_offset;
        }
      } else {
        for (int i = 0; i < threadIdx_x + 1; ++i) {
          (cuda_best_split_info->cat_threshold)[i] = shared_index_buffer[used_bin - 1 - i] + task->mfb_offset;
        }
      }
      if (HIST_READER::kQuant) {
        // exact int64 left sums over the selected categories (<= max_cat_threshold
        // iterations by one thread): the quantized pipeline seeds the child leaf
        // structs from these packed fields
        int64_t left_packed = 0;
        if (best_dir == 1) {
          for (int i = 0; i < threadIdx_x + 1; ++i) {
            left_packed += hist_reader.Packed(shared_index_buffer[i]);
          }
        } else {
          for (int i = 0; i < threadIdx_x + 1; ++i) {
            left_packed += hist_reader.Packed(shared_index_buffer[used_bin - 1 - i]);
          }
        }
        cuda_best_split_info->left_sum_of_gradients_hessians = left_packed;
        cuda_best_split_info->right_sum_of_gradients_hessians =
          sum_gradients_hessians_total - left_packed;
      }
      cuda_best_split_info->default_left = false;
      const double sum_left_gradient = best_sum_left_gradient;
      const double sum_left_hessian = best_sum_left_hessian;
      // CPU stores the sum of per-category roundings; the child leaf inherits
      // this count, so rounding the summed hessian here diverges from CPU by
      // a category and shifts every child decision. The count comes from the
      // winning pass's register: shared_count_buffer holds only the
      // right-to-left prefixes by now.
      const data_size_t left_count = best_left_count;
      const double sum_right_gradient = sum_gradients - sum_left_gradient;
      const double sum_right_hessian = sum_hessians - sum_left_hessian;
      const data_size_t right_count = static_cast<data_size_t>(CUDARoundInt(sum_right_hessian * cnt_factor));
      const double left_output = CategoricalLeafOutput<USE_SPECIAL, USE_MC>(sum_left_gradient,
        sum_left_hessian, lambda_l1, l2, path_smooth, max_delta_step, left_count, parent_output, bounds);
      const double right_output = CategoricalLeafOutput<USE_SPECIAL, USE_MC>(sum_right_gradient,
        sum_right_hessian, lambda_l1, l2, path_smooth, max_delta_step, right_count, parent_output, bounds);
      cuda_best_split_info->left_sum_gradients = sum_left_gradient;
      cuda_best_split_info->left_sum_hessians = sum_left_hessian;
      cuda_best_split_info->left_count = left_count;
      cuda_best_split_info->right_sum_gradients = sum_right_gradient;
      cuda_best_split_info->right_sum_hessians = sum_right_hessian;
      cuda_best_split_info->right_count = right_count;
      cuda_best_split_info->left_value = left_output;
      cuda_best_split_info->left_gain = CategoricalChildLeafGain<USE_SPECIAL>(
        sum_left_gradient, sum_left_hessian, lambda_l1, lambda_l2,
        path_smooth, max_delta_step, left_count, left_output);
      cuda_best_split_info->right_value = right_output;
      cuda_best_split_info->right_gain = CategoricalChildLeafGain<USE_SPECIAL>(
        sum_right_gradient, sum_right_hessian, lambda_l1, lambda_l2,
        path_smooth, max_delta_step, right_count, right_output);
    }
  }
}

template <bool USE_SPECIAL, typename GAIN_T, bool USE_MC>
__global__ void FindBestSplitsForLeafKernel(
  // input feature information
  const int8_t* is_feature_used_bytree,
  const bool fp32_hist,
  // input task information
  const SplitFindTask* tasks,
  CUDARandom* cuda_randoms,
  const int random_slot_offset,
  const bool use_rand_arg,
  // input leaf information
  const CUDALeafSplitsStruct* leaf_splits,
  // input config parameter values
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  const double lambda_l1,
  const double lambda_l2,
  const double path_smooth,
  const double max_delta_step,
  const double cat_smooth,
  const double cat_l2,
  const int max_cat_threshold,
  const int min_data_per_group,
  const int cat_random_search,
  // output (already offset to this leaf's task region)
  CUDASplitInfo* cuda_best_split_info,
  // global num data in leaf
  const data_size_t global_num_data_in_leaf,
  // CEGB
  const double* cuda_task_cegb_penalty,
  const double* cuda_feature_cegb_lazy_cost,
  const double cegb_tradeoff_times_penalty_split,
  // monotone leaf constraints
  const double leaf_constraint_min,
  const double leaf_constraint_max,
  const double monotone_penalty_factor,
  const bool cat_prefix_fast,
  const int* task_indices = nullptr,
  const uint32_t extra_seed = 0,
  const uint32_t extra_tree_counter = 0,
  const int node_leaf = 0,
  const int pair_split_id = 0,
  const int missing_value_policy = 0,
  const uint32_t missing_imputation_seed = 29,
  const CUDAAdvancedMonotoneBoundsView adv_bounds = CUDAAdvancedMonotoneBoundsView{}) {
  const bool use_rand = USE_SPECIAL && use_rand_arg;
  const unsigned int task_index = task_indices == nullptr ?
    blockIdx.x : static_cast<unsigned int>(task_indices[blockIdx.x]);
  const SplitFindTask* task = tasks + task_index;
  const int inner_feature_index = task->inner_feature_index;
  const double sum_gradients = leaf_splits->sum_of_gradients;
  const double sum_hessians = leaf_splits->sum_of_hessians + 2 * kEpsilon;
  const data_size_t num_data = global_num_data_in_leaf;
  const double parent_output = leaf_splits->leaf_value;
  // CPU recomputes the parent's gain from the leaf sums at find time
  // (feature_histogram.hpp gain_shift); the leaf struct's stored gain is the
  // same quantity through GetLeafGainGivenOutput, whose low bits differ -- and
  // a min_gain_shift off by one noise quantum flips split VALIDITY and
  // ranking on plateau gains. Same formula from the same sums, same bits.
  // (The discretized kernels keep the stored gain: the quantized flow has its
  // own shift semantics and no CPU bit-parity contract.)
  const double parent_gain = CUDALeafSplits::GetLeafGainReg<USE_SPECIAL>(
      sum_gradients, sum_hessians, lambda_l1, lambda_l2, path_smooth,
      max_delta_step, num_data, parent_output);
  CUDASplitInfo* out = cuda_best_split_info + task_index;
  // Stateless Philox seeding for extra_trees and cat_random_search (matching the level-batched
  // finders bit-for-bit across root, leaf-wise tail, forest_batched, multiclass_concurrent, and
  // ResetConfig).
  const bool use_stateless_rand = use_rand || (cat_random_search > 0 && task->is_categorical);
  CUDARandom local_random;
  if constexpr (USE_SPECIAL) {
    if (use_stateless_rand && threadIdx.x == 0) {
      const uint32_t seed = ExtraTreesPhiloxHash(
        extra_seed, extra_tree_counter, node_leaf, pair_split_id, task_index);
      local_random.SetSeed(static_cast<int>(seed));
    }
  } else {
    (void)extra_seed;
    (void)extra_tree_counter;
    (void)node_leaf;
    (void)pair_split_id;
  }
  CUDARandom* cuda_random = use_stateless_rand ? &local_random :
    ((use_rand || cat_random_search > 0) ?
      (cuda_randoms + task_index * 2 + random_slot_offset) : nullptr);
  if (is_feature_used_bytree[inner_feature_index]) {
    const hist_t* hist_ptr = FeatureHistPtr(leaf_splits->hist_in_leaf, task->hist_offset, fp32_hist);
    if (task->is_categorical) {
      // fp32_hist is globally disabled for datasets with categorical features
      const CatHistReaderF64 hist_reader{hist_ptr};
      const CUDAAdvancedMonotoneBounds cat_b = USE_MC ?
        GetMonotoneBoundsForThreshold(adv_bounds, task_index, 0u, leaf_constraint_min, leaf_constraint_max) :
        CUDAAdvancedMonotoneBounds{-DBL_MAX, DBL_MAX, -DBL_MAX, DBL_MAX};
      FindBestSplitsForLeafKernelCategoricalInner<USE_SPECIAL, CatHistReaderF64, USE_MC>(
        // input feature information
        hist_reader,
        // input task information
        task,
        cuda_random,
        use_rand,
        // input config parameter values
        lambda_l1,
        lambda_l2,
        path_smooth,
        max_delta_step,
        min_data_in_leaf,
        min_sum_hessian_in_leaf,
        min_gain_to_split,
        cat_smooth,
        cat_l2,
        max_cat_threshold,
        min_data_per_group,
        cat_random_search,
        // input parent node information
        parent_gain,
        sum_gradients,
        sum_hessians,
        num_data,
        parent_output,
        /*sum_gradients_hessians_total=*/0,
        // output parameters
        out,
        CatMonotoneBounds{cat_b.left_min, cat_b.left_max},
        cat_prefix_fast);
    } else if (USE_SPECIAL && missing_value_policy > 0 && (task->skip_default_bin || task->na_as_missing || task->has_missing)) {
      if (task->reverse) {
        if (threadIdx.x == 0) out->is_valid = false;
      } else {
        const NumHistReaderF32F64 hist_reader{hist_ptr, fp32_hist};
        FindBestSplitsNumericalLocalImputation<USE_SPECIAL, NumHistReaderF32F64, USE_MC>(
            hist_reader, task, missing_value_policy, missing_imputation_seed, extra_tree_counter, node_leaf,
            use_rand, cuda_random,
            lambda_l1, lambda_l2, path_smooth, max_delta_step, min_data_in_leaf, min_sum_hessian_in_leaf,
            min_gain_to_split, parent_gain, sum_gradients, sum_hessians, num_data, parent_output,
            /*sum_gradients_hessians_total=*/0, leaf_constraint_min, leaf_constraint_max, out,
            adv_bounds, task_index);
      }
    } else {
      if (!task->reverse) {
        FindBestSplitsForLeafKernelInner<USE_SPECIAL, false, GAIN_T, USE_MC>(
          // input feature information
          hist_ptr,
          fp32_hist,
          // input task information
          task,
          cuda_random,
          use_rand,
          // input config parameter values
          lambda_l1,
          lambda_l2,
          path_smooth,
          max_delta_step,
          min_data_in_leaf,
          min_sum_hessian_in_leaf,
          min_gain_to_split,
          // input parent node information
          parent_gain,
          sum_gradients,
          sum_hessians,
          num_data,
          parent_output,
          // monotone constraint information
          leaf_constraint_min,
          leaf_constraint_max,
          // output parameters
          out,
          adv_bounds,
          task_index);
      } else {
        FindBestSplitsForLeafKernelInner<USE_SPECIAL, true, GAIN_T, USE_MC>(
          // input feature information
          hist_ptr,
          fp32_hist,
          // input task information
          task,
          cuda_random,
          use_rand,
          // input config parameter values
          lambda_l1,
          lambda_l2,
          path_smooth,
          max_delta_step,
          min_data_in_leaf,
          min_sum_hessian_in_leaf,
          min_gain_to_split,
          // input parent node information
          parent_gain,
          sum_gradients,
          sum_hessians,
          num_data,
          parent_output,
          // monotone constraint information
          leaf_constraint_min,
          leaf_constraint_max,
          // output parameters
          out,
          adv_bounds,
          task_index);
      }
    }
    // CEGB: subtract the cost penalty from this task's gain (block-leader only).
    // Matches the CPU path: new_split.gain -= DeltaGain(...). is_valid is NOT
    // modified, so a split made negative by the penalty stays "valid" and simply
    // loses the cross-feature / cross-leaf gain comparison, exactly as on CPU.
    // The inner kernel finalizes `out` from a single (not necessarily thread 0)
    // thread and does not sync afterwards, so sync before reading it here.
    __syncthreads();
    if (threadIdx.x == 0 && out->is_valid) {
      double delta = cegb_tradeoff_times_penalty_split * static_cast<double>(num_data);
      if (cuda_task_cegb_penalty != nullptr) {
        delta += cuda_task_cegb_penalty[task_index];
      }
      if (cuda_feature_cegb_lazy_cost != nullptr) {
        delta += cuda_feature_cegb_lazy_cost[inner_feature_index];
      }
      out->gain -= delta;
      if constexpr (USE_MC) {
        if (task->monotone_type != 0 && monotone_penalty_factor != 1.0) {
          out->gain *= monotone_penalty_factor;
        }
      }
    }
  } else {
    out->is_valid = false;
  }
}

template <bool USE_REG>
__global__ void __launch_bounds__(64) FindBestSplitsForLeafThreadKernel(
  const int8_t* is_feature_used_bytree,
  const bool fp32_hist,
  const int num_active_slots,
  const SplitFindTask* tasks,
  const int* task_indices,
  const CUDALeafSplitsStruct* leaf_splits,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  const double lambda_l1,
  const double lambda_l2,
  const double path_smooth,
  const double max_delta_step,
  CUDASplitInfo* cuda_best_split_info,
  const data_size_t global_num_data_in_leaf,
  const double* cuda_task_cegb_penalty,
  const double* cuda_feature_cegb_lazy_cost,
  const double cegb_tradeoff_times_penalty_split) {
  const double sum_gradients = leaf_splits->sum_of_gradients;
  const double sum_hessians = leaf_splits->sum_of_hessians + 2 * kEpsilon;
  const data_size_t num_data = global_num_data_in_leaf;
  const double parent_output = leaf_splits->leaf_value;

  __shared__ double s_min_gain_shift;
  __shared__ double s_cnt_factor;
  if (threadIdx.x == 0) {
    const double parent_gain = CUDALeafSplits::GetLeafGainReg<USE_REG>(
        sum_gradients, sum_hessians, lambda_l1, lambda_l2, path_smooth,
        max_delta_step, num_data, parent_output);
    s_min_gain_shift = parent_gain + min_gain_to_split;
    s_cnt_factor = num_data / sum_hessians;
  }
  __syncthreads();

  const unsigned int slot_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (static_cast<int>(slot_index) >= num_active_slots) {
    return;
  }
  const int raw_task = task_indices == nullptr ?
    static_cast<int>(slot_index) : task_indices[slot_index];
  if (raw_task < 0) {
    return;  // warp-padding sentinel between direction buckets
  }
  const unsigned int task_index = static_cast<unsigned int>(raw_task);
  const SplitFindTask* task = tasks + task_index;
  CUDASplitInfo* out = cuda_best_split_info + task_index;
  if (!is_feature_used_bytree[task->inner_feature_index]) {
    out->is_valid = false;
    return;
  }

  const hist_t* feature_hist_ptr = FeatureHistPtr(leaf_splits->hist_in_leaf, task->hist_offset, fp32_hist);
  ScanNumericalTaskF64<USE_REG>(
      feature_hist_ptr, fp32_hist, task,
      min_data_in_leaf, min_sum_hessian_in_leaf,
      lambda_l1, lambda_l2, path_smooth, max_delta_step,
      sum_gradients, sum_hessians, num_data, parent_output,
      s_min_gain_shift, s_cnt_factor, out);

  if (out->is_valid && (cegb_tradeoff_times_penalty_split != 0.0 ||
                        cuda_task_cegb_penalty != nullptr ||
                        cuda_feature_cegb_lazy_cost != nullptr)) {
    double delta = cegb_tradeoff_times_penalty_split * static_cast<double>(num_data);
    if (cuda_task_cegb_penalty != nullptr) {
      delta += cuda_task_cegb_penalty[task_index];
    }
    if (cuda_feature_cegb_lazy_cost != nullptr) {
      delta += cuda_feature_cegb_lazy_cost[task->inner_feature_index];
    }
    out->gain -= delta;
  }
}


template <bool USE_SPECIAL, typename GAIN_T, bool USE_MC = false>
__global__ void FindBestSplitsDiscretizedForLeafKernel(
  // input feature information
  const int8_t* is_feature_used_bytree,
  // input task information
  const SplitFindTask* tasks,
  CUDARandom* cuda_randoms,
  const int random_slot_offset,
  const bool use_rand_arg,
  // input leaf information
  const CUDALeafSplitsStruct* leaf_splits,
  const uint8_t leaf_num_bits_in_histogram_bin,
  // input config parameter values
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  const double lambda_l1,
  const double lambda_l2_in,
  const double path_smooth,
  const double max_delta_step,
  const double cat_smooth,
  const double cat_l2,
  const int max_cat_threshold,
  const int min_data_per_group,
  const int cat_random_search,
  const int max_cat_to_onehot,
  // gradient scale
  const score_t* grad_scale,
  const score_t* hess_scale,
  const double hessian_ridge_quanta,
  // output (already offset to this leaf's task region)
  CUDASplitInfo* cuda_best_split_info,
  // global num data in leaf
  const data_size_t global_num_data_in_leaf,
  // CEGB
  const double* cuda_task_cegb_penalty,
  const double* cuda_feature_cegb_lazy_cost,
  const double cegb_tradeoff_times_penalty_split,
  // monotone leaf constraints
  const double leaf_constraint_min,
  const double leaf_constraint_max,
  const double monotone_penalty_factor,
  const bool cat_prefix_fast,
  const uint32_t extra_seed = 0,
  const uint32_t extra_tree_counter = 0,
  const int node_leaf = 0,
  const int pair_split_id = 0,
  const int missing_value_policy = 0,
  const uint32_t missing_imputation_seed = 29,
  const CUDAAdvancedMonotoneBoundsView adv_bounds = CUDAAdvancedMonotoneBoundsView{}) {
  const bool use_rand = USE_SPECIAL && use_rand_arg;
  // Hessian-quantum ridge. A child's integer hessian sum is known only to O(1)
  // quanta: a row whose hessian is a fraction of one quantum contributes it as
  // an occasional whole quantum (fixedpoint error feedback, stochastic
  // rounding) or as nothing at all (round to nearest), so a child made of
  // such rows -- well-fit rows, and softmax/logistic rows saturated on the
  // wrong side, whose |g| is near 1 while h is near 0 -- can record a few
  // quanta of H against many quanta of true hessian mass. The gain argmax
  // harvests exactly those children, and with lambda_l2 == 0 their gains and
  // Newton outputs -G/H explode far beyond what the leaf's true gradient mass
  // supports; the overshoot saturates more rows and the run collapses. A
  // ridge of a few hessian quanta bounds 1/H by the hessian's resolution. The
  // tree learner sizes it (CUDASingleGPUTreeLearner::BeforeTrain): fixedpoint
  // training whose hessians vary per row, bagged training, or none -- a
  // constant hessian quantizes exactly and unbagged stochastic training keeps
  // the unridged math, so both stay bit-identical.
  const double lambda_l2 = hessian_ridge_quanta > 0.0 ?
    lambda_l2_in + hessian_ridge_quanta * static_cast<double>(*hess_scale) : lambda_l2_in;
  const unsigned int task_index = blockIdx.x;
  const SplitFindTask* task = tasks + task_index;
  const int inner_feature_index = task->inner_feature_index;
  double parent_gain = leaf_splits->gain;
  const int64_t sum_gradients_hessians = leaf_splits->sum_of_gradients_hessians;
  const data_size_t num_data = global_num_data_in_leaf;
  const double parent_output = leaf_splits->leaf_value;
  if constexpr (USE_SPECIAL) {
    if (path_smooth > 0.0 && !task->is_categorical) {
      const double parent_sum_grad = static_cast<double>(
        static_cast<int32_t>((sum_gradients_hessians & 0xffffffff00000000) >> 32)) * (*grad_scale);
      const double parent_sum_hess = static_cast<double>(
        static_cast<int32_t>(sum_gradients_hessians & 0x00000000ffffffff)) * (*hess_scale) + 2 * kEpsilon;
      parent_gain = CUDALeafSplits::GetLeafGainReg<true>(
        parent_sum_grad, parent_sum_hess, lambda_l1, lambda_l2, path_smooth,
        max_delta_step, num_data, parent_output);
    }
  }
  CUDASplitInfo* out = cuda_best_split_info + task_index;
  const bool use_stateless_rand = use_rand || (cat_random_search > 0 && task->is_categorical);
  CUDARandom local_random;
  if constexpr (USE_SPECIAL) {
    if (use_stateless_rand && threadIdx.x == 0) {
      const uint32_t seed = ExtraTreesPhiloxHash(
        extra_seed, extra_tree_counter, node_leaf, pair_split_id, task_index);
      local_random.SetSeed(static_cast<int>(seed));
    }
  } else {
    (void)extra_seed;
    (void)extra_tree_counter;
    (void)node_leaf;
    (void)pair_split_id;
  }
  CUDARandom* cuda_random = use_stateless_rand ? &local_random :
    ((use_rand || cat_random_search > 0) ?
      (cuda_randoms + task_index * 2 + random_slot_offset) : nullptr);
  const bool use_16bit_bin = (leaf_num_bits_in_histogram_bin <= 16);
  if (is_feature_used_bytree[inner_feature_index]) {
    if (task->is_categorical) {
      // categorical search: per-bin math runs in double either way, so the
      // quantized histogram is unpacked per bin through a reader and the
      // shared categorical body serves both pipelines; the packed int64 leaf
      // totals seed the child leaf structs (writer blocks)
      const double sum_gradients = static_cast<double>(
        static_cast<int32_t>((sum_gradients_hessians & 0xffffffff00000000) >> 32)) * (*grad_scale);
      const double sum_hessians = static_cast<double>(
        static_cast<int32_t>(sum_gradients_hessians & 0x00000000ffffffff)) * (*hess_scale) + 2 * kEpsilon;
      const int8_t* hist_base = reinterpret_cast<const int8_t*>(leaf_splits->hist_in_leaf);
      const CUDAAdvancedMonotoneBounds cat_b = USE_MC ?
        GetMonotoneBoundsForThreshold(adv_bounds, task_index, 0u, leaf_constraint_min, leaf_constraint_max) :
        CUDAAdvancedMonotoneBounds{-DBL_MAX, DBL_MAX, -DBL_MAX, DBL_MAX};
      if (use_16bit_bin) {
        const CatHistReaderQuant16 hist_reader{
          reinterpret_cast<const int32_t*>(hist_base) + task->hist_offset,
          static_cast<double>(*grad_scale), static_cast<double>(*hess_scale)};
        FindBestSplitsForLeafKernelCategoricalInner<USE_SPECIAL, CatHistReaderQuant16, USE_MC>(
          hist_reader, task, cuda_random, use_rand,
          lambda_l1, lambda_l2, path_smooth, max_delta_step,
          min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_to_split,
          cat_smooth, cat_l2, max_cat_threshold, min_data_per_group, cat_random_search,
          parent_gain, sum_gradients, sum_hessians, num_data, parent_output,
          sum_gradients_hessians, out,
          CatMonotoneBounds{cat_b.left_min, cat_b.left_max},
          cat_prefix_fast);
      } else {
        const CatHistReaderQuant32 hist_reader{
          reinterpret_cast<const int64_t*>(hist_base) + task->hist_offset,
          static_cast<double>(*grad_scale), static_cast<double>(*hess_scale)};
        FindBestSplitsForLeafKernelCategoricalInner<USE_SPECIAL, CatHistReaderQuant32, USE_MC>(
          hist_reader, task, cuda_random, use_rand,
          lambda_l1, lambda_l2, path_smooth, max_delta_step,
          min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_to_split,
          cat_smooth, cat_l2, max_cat_threshold, min_data_per_group, cat_random_search,
          parent_gain, sum_gradients, sum_hessians, num_data, parent_output,
          sum_gradients_hessians, out,
          CatMonotoneBounds{cat_b.left_min, cat_b.left_max},
          cat_prefix_fast);
      }
    } else if (USE_SPECIAL && missing_value_policy > 0 && (task->skip_default_bin || task->na_as_missing || task->has_missing)) {
      if (task->reverse) {
        if (threadIdx.x == 0) out->is_valid = false;
      } else {
        const double sum_gradients = static_cast<double>(
            static_cast<int32_t>((sum_gradients_hessians & 0xffffffff00000000) >> 32)) * (*grad_scale);
        const double sum_hessians = static_cast<double>(
            static_cast<int32_t>(sum_gradients_hessians & 0x00000000ffffffff)) * (*hess_scale) + 2 * kEpsilon;
        const int8_t* hist_base = reinterpret_cast<const int8_t*>(leaf_splits->hist_in_leaf);
        if (use_16bit_bin) {
          const CatHistReaderQuant16 hist_reader{
              reinterpret_cast<const int32_t*>(hist_base) + task->hist_offset,
              static_cast<double>(*grad_scale), static_cast<double>(*hess_scale)};
          FindBestSplitsNumericalLocalImputation<USE_SPECIAL, CatHistReaderQuant16, USE_MC>(
              hist_reader, task, missing_value_policy, missing_imputation_seed, extra_tree_counter, node_leaf,
              use_rand, cuda_random,
              lambda_l1, lambda_l2, path_smooth, max_delta_step, min_data_in_leaf, min_sum_hessian_in_leaf,
              min_gain_to_split, parent_gain, sum_gradients, sum_hessians, num_data, parent_output,
              sum_gradients_hessians, leaf_constraint_min, leaf_constraint_max, out,
              adv_bounds, task_index);
        } else {
          const CatHistReaderQuant32 hist_reader{
              reinterpret_cast<const int64_t*>(hist_base) + task->hist_offset,
              static_cast<double>(*grad_scale), static_cast<double>(*hess_scale)};
          FindBestSplitsNumericalLocalImputation<USE_SPECIAL, CatHistReaderQuant32, USE_MC>(
              hist_reader, task, missing_value_policy, missing_imputation_seed, extra_tree_counter, node_leaf,
              use_rand, cuda_random,
              lambda_l1, lambda_l2, path_smooth, max_delta_step, min_data_in_leaf, min_sum_hessian_in_leaf,
              min_gain_to_split, parent_gain, sum_gradients, sum_hessians, num_data, parent_output,
              sum_gradients_hessians, leaf_constraint_min, leaf_constraint_max, out,
              adv_bounds, task_index);
        }
      }
    } else {
      if (!task->reverse) {
        if (use_16bit_bin) {
          const int32_t* hist_ptr =
            reinterpret_cast<const int32_t*>(leaf_splits->hist_in_leaf) + task->hist_offset;
          FindBestSplitsDiscretizedForLeafKernelInner<USE_SPECIAL, false, int32_t, int32_t, true, true, GAIN_T, USE_MC>(
            // input feature information
            hist_ptr,
            // input task information
            task,
            cuda_random,
            use_rand,
            // input config parameter values
            lambda_l1,
            lambda_l2,
            path_smooth,
            max_delta_step,
            min_data_in_leaf,
            min_sum_hessian_in_leaf,
            min_gain_to_split,
            // input parent node information
            parent_gain,
            sum_gradients_hessians,
            num_data,
            parent_output,
            // gradient scale
            *grad_scale,
            *hess_scale,
            // output parameters
            out,
            // monotone constraint bounds
            leaf_constraint_min,
            leaf_constraint_max,
            adv_bounds,
            task_index);
        } else {
          // 32-bit histogram: each bin is an int64 (grad32 << 32 | hess32), written by
          // the construct kernel via int64 atomics. It must be read as int64 (offset in
          // bin units). Reading it as int32 read 4-byte half-bins at the wrong stride and
          // produced garbage splits whenever a leaf needed 32-bit bins (large leaves).
          const int64_t* hist_ptr =
            reinterpret_cast<const int64_t*>(leaf_splits->hist_in_leaf) + task->hist_offset;
          FindBestSplitsDiscretizedForLeafKernelInner<USE_SPECIAL, false, int64_t, int64_t, false, false, GAIN_T, USE_MC>(
            // input feature information
            hist_ptr,
            // input task information
            task,
            cuda_random,
            use_rand,
            // input config parameter values
            lambda_l1,
            lambda_l2,
            path_smooth,
            max_delta_step,
            min_data_in_leaf,
            min_sum_hessian_in_leaf,
            min_gain_to_split,
            // input parent node information
            parent_gain,
            sum_gradients_hessians,
            num_data,
            parent_output,
            // gradient scale
            *grad_scale,
            *hess_scale,
            // output parameters
            out,
            // monotone constraint bounds
            leaf_constraint_min,
            leaf_constraint_max,
            adv_bounds,
            task_index);
        }
      } else {
        if (use_16bit_bin) {
          const int32_t* hist_ptr =
            reinterpret_cast<const int32_t*>(leaf_splits->hist_in_leaf) + task->hist_offset;
          FindBestSplitsDiscretizedForLeafKernelInner<USE_SPECIAL, true, int32_t, int32_t, true, true, GAIN_T, USE_MC>(
            // input feature information
            hist_ptr,
            // input task information
            task,
            cuda_random,
            use_rand,
            // input config parameter values
            lambda_l1,
            lambda_l2,
            path_smooth,
            max_delta_step,
            min_data_in_leaf,
            min_sum_hessian_in_leaf,
            min_gain_to_split,
            // input parent node information
            parent_gain,
            sum_gradients_hessians,
            num_data,
            parent_output,
            // gradient scale
            *grad_scale,
            *hess_scale,
            // output parameters
            out,
            // monotone constraint bounds
            leaf_constraint_min,
            leaf_constraint_max,
            adv_bounds,
            task_index);
        } else {
          // 32-bit histogram is int64-per-bin; read as int64 (see forward branch above).
          const int64_t* hist_ptr =
            reinterpret_cast<const int64_t*>(leaf_splits->hist_in_leaf) + task->hist_offset;
          FindBestSplitsDiscretizedForLeafKernelInner<USE_SPECIAL, true, int64_t, int64_t, false, false, GAIN_T, USE_MC>(
            // input feature information
            hist_ptr,
            // input task information
            task,
            cuda_random,
            use_rand,
            // input config parameter values
            lambda_l1,
            lambda_l2,
            path_smooth,
            max_delta_step,
            min_data_in_leaf,
            min_sum_hessian_in_leaf,
            min_gain_to_split,
            // input parent node information
            parent_gain,
            sum_gradients_hessians,
            num_data,
            parent_output,
            // gradient scale
            *grad_scale,
            *hess_scale,
            // output parameters
            out,
            // monotone constraint bounds
            leaf_constraint_min,
            leaf_constraint_max,
            adv_bounds,
            task_index);
        }
      }
    }
    // CEGB: subtract cost penalty (see numerical kernel for rationale).
    __syncthreads();
    if (threadIdx.x == 0 && out->is_valid) {
      double delta = cegb_tradeoff_times_penalty_split * static_cast<double>(num_data);
      if (cuda_task_cegb_penalty != nullptr) {
        delta += cuda_task_cegb_penalty[task_index];
      }
      if (cuda_feature_cegb_lazy_cost != nullptr) {
        delta += cuda_feature_cegb_lazy_cost[inner_feature_index];
      }
      out->gain -= delta;
      if constexpr (USE_MC) {
        if (task->monotone_type != 0 && monotone_penalty_factor != 1.0) {
          out->gain *= monotone_penalty_factor;
        }
      }
    }
  } else {
    out->is_valid = false;
  }
}

template <bool USE_SPECIAL, bool REVERSE, bool USE_MC>
__device__ void FindBestSplitsForLeafKernelInner_GlobalMemory(
  // input feature information
  const hist_t* feature_hist_ptr,
  // input task information
  const SplitFindTask* task,
  CUDARandom* cuda_random,
  const bool use_rand_arg,
  // input config parameter values
  const double lambda_l1,
  const double lambda_l2,
  const double path_smooth,
  const double max_delta_step,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  // input parent node information
  const double parent_gain,
  const double sum_gradients,
  const double sum_hessians,
  const data_size_t num_data,
  const double parent_output,
  // monotone constraint information for this leaf
  const double leaf_constraint_min,
  const double leaf_constraint_max,
  // output parameters
  CUDASplitInfo* cuda_best_split_info,
  // buffer
  hist_t* hist_grad_buffer_ptr,
  hist_t* hist_hess_buffer_ptr,
  data_size_t* hist_cnt_buffer_ptr,
  const CUDAAdvancedMonotoneBoundsView adv_bounds = CUDAAdvancedMonotoneBoundsView{},
  const uint32_t task_index = 0) {
  const bool use_rand = USE_SPECIAL && use_rand_arg;
  const int8_t monotone_constraint = task->monotone_type;
  const double cnt_factor = num_data / sum_hessians;
  const double min_gain_shift = parent_gain + min_gain_to_split;

  cuda_best_split_info->is_valid = false;
  double local_gain = 0.0f;
  bool threshold_found = false;
  uint32_t threshold_value = 0;
  // Scan position (the shared-memory kernel's threadIdx_x) of this thread's
  // best candidate. Above blockDim.x bins a thread owns SEVERAL positions
  // (bin, bin + blockDim.x, ...), so the block reduce must tie-break on the
  // position, not the thread index: CPU's strict-'>' scan keeps the EARLIEST
  // position on an exact gain tie, and positions congruent mod blockDim.x
  // do not order like thread indices across the stride boundary.
  uint32_t local_best_pos = 0;
  __shared__ int rand_threshold;
  if (use_rand && threadIdx.x == 0) {
    // a feature of two bins has the one threshold 0 (the CPU's default); left unset, the shared value was whatever
    // the slot held before, so extra_trees trees on such features changed from run to run
    rand_threshold = 0;
    if (task->num_bin - 2 > 0) {
      rand_threshold = cuda_random->NextInt(0, task->num_bin - 2);
    }
  }
  __shared__ uint32_t best_thread_index;
  __shared__ double shared_double_buffer[WARPSIZE];
  __shared__ bool shared_found_buffer[WARPSIZE];
  __shared__ uint32_t shared_thread_index_buffer[WARPSIZE];
  const unsigned int threadIdx_x = threadIdx.x;
  const uint32_t feature_num_bin_minus_offset = task->num_bin - task->mfb_offset;
  // NA_AS_MISSING head (CPU: feature_histogram.hpp, offset == 1): slot 0 is a
  // "missing" pseudo-bin holding the leaf totals minus every real bin, and its
  // COUNT is num_data minus the sum of the per-bin roundings -- not a rounding
  // of the pseudo-bin's own hessian, which differs by whole rows and so flips
  // min_data_in_leaf gating. Carried out of the staging branch because the
  // count fix-up lands after the shared per-bin count loop below.
  const bool na_missing_head = (!REVERSE && task->na_as_missing && task->mfb_offset == 1);
  data_size_t na_cnt_non_default = 0;
  if (!REVERSE) {
    if (na_missing_head) {
      uint32_t bin_start = threadIdx_x > 0 ? threadIdx_x : blockDim.x;
      data_size_t thread_cnt = 0;
      for (unsigned int bin = bin_start; bin < static_cast<uint32_t>(task->num_bin); bin += blockDim.x) {
        const unsigned int bin_offset = (bin - 1) << 1;
        const hist_t grad = feature_hist_ptr[bin_offset];
        const hist_t hess = feature_hist_ptr[bin_offset + 1];
        // This feature's scratch region holds num_bin - 1 slots (mfb_offset
        // == 1 here); bin == num_bin - 1 is only ever summed, never scanned
        // (the scan stops at num_bin - 2), and storing it would land one past
        // the region -- in the NEXT feature's slot 0, which another block of
        // this launch stages and scans concurrently.
        if (bin + 1 < static_cast<uint32_t>(task->num_bin)) {
          hist_grad_buffer_ptr[bin] = grad;
          hist_hess_buffer_ptr[bin] = hess;
        }
        // Per-bin rounding, summed over every real bin (the last one has no
        // scratch slot but still belongs to the non-default mass). Integer
        // addends are order-invariant, so the parallel reduce is exact.
        thread_cnt += static_cast<data_size_t>(CUDARoundInt(hess * cnt_factor));
      }
      na_cnt_non_default = ShuffleReduceSum<data_size_t>(
        thread_cnt, reinterpret_cast<data_size_t*>(shared_double_buffer), blockDim.x);
      // Totals minus every real bin, subtracted in CPU's ascending bin order.
      // The hessian seed is sum_hessians - kEpsilon (CPU's), which is why the
      // generic bin-0 kEpsilon ADD below is skipped for this head.
      double missing_grad = sum_gradients;
      double missing_hess = sum_hessians - kEpsilon;
      GlobalMemorySequentialSubtractPair(feature_hist_ptr, feature_num_bin_minus_offset,
                                         &missing_grad, &missing_hess);
      if (threadIdx_x == 0) {
        hist_grad_buffer_ptr[0] = missing_grad;
        hist_hess_buffer_ptr[0] = missing_hess;
      }
    } else {
      for (unsigned int bin = threadIdx_x; bin < feature_num_bin_minus_offset; bin += blockDim.x) {
        const bool skip_sum =
          (task->skip_default_bin && (bin + task->mfb_offset) == static_cast<int>(task->default_bin));
        if (!skip_sum) {
          const unsigned int bin_offset = bin << 1;
          hist_grad_buffer_ptr[bin] = feature_hist_ptr[bin_offset];
          hist_hess_buffer_ptr[bin] = feature_hist_ptr[bin_offset + 1];
        } else {
          hist_grad_buffer_ptr[bin] = 0.0f;
          hist_hess_buffer_ptr[bin] = 0.0f;
        }
      }
    }
  } else {
    for (unsigned int bin = threadIdx_x; bin < feature_num_bin_minus_offset; bin += blockDim.x) {
      // The na_as_missing gate is INDEPENDENT of skip_default_bin (see the
      // shared-memory kernel): a NaN feature's reverse scan leaves position 0
      // empty because that slot is the missing mass, which the reverse
      // direction assigns to the left side wholesale. Folding the gate into
      // skip_sum -- `bin >= na_as_missing && (skip_default_bin && ...)` --
      // made it dead, because NaN tasks carry skip_default_bin == false: the
      // scan then staged and scored a bin the CPU never considers.
      const bool skip_sum =
        (task->skip_default_bin && (task->num_bin - 1 - bin) == static_cast<int>(task->default_bin));
      if (bin >= static_cast<unsigned int>(task->na_as_missing) && !skip_sum) {
        const unsigned int read_index = feature_num_bin_minus_offset - 1 - bin;
        const unsigned int bin_offset = read_index << 1;
        hist_grad_buffer_ptr[bin] = feature_hist_ptr[bin_offset];
        hist_hess_buffer_ptr[bin] = feature_hist_ptr[bin_offset + 1];
      } else {
        hist_grad_buffer_ptr[bin] = 0.0f;
        hist_hess_buffer_ptr[bin] = 0.0f;
      }
    }
  }
  __syncthreads();
  // Per-bin count roundings summed in scan order, like CPU's
  // right_count += RoundInt(hess * cnt_factor) per bin (see the shared-memory
  // variant); rounding the summed hessian instead can differ by a count.
  // Bin 0's kEpsilon (added below, after this loop reads raw values) shifts
  // nothing at RoundInt granularity.
  for (unsigned int bin = threadIdx_x; bin < feature_num_bin_minus_offset; bin += blockDim.x) {
    hist_cnt_buffer_ptr[bin] = static_cast<data_size_t>(
      CUDARoundInt(hist_hess_buffer_ptr[bin] * cnt_factor));
  }
  __syncthreads();
  if (threadIdx_x == 0) {
    if (na_missing_head) {
      // CPU's left_count seed for the missing pseudo-bin; the loop above
      // rounded the pseudo-bin's own hessian instead, which is a different
      // integer. The hessian already carries CPU's -kEpsilon seed.
      hist_cnt_buffer_ptr[0] = num_data - na_cnt_non_default;
    } else {
      hist_hess_buffer_ptr[0] += kEpsilon;
    }
  }
  local_gain = kMinScore;
  // CPU-order fp64 scans; the integer count prefix is order-invariant and
  // keeps the parallel scan.
  GlobalMemorySequentialPrefixSum(hist_grad_buffer_ptr, static_cast<size_t>(feature_num_bin_minus_offset));
  GlobalMemorySequentialPrefixSum(hist_hess_buffer_ptr, static_cast<size_t>(feature_num_bin_minus_offset));
  GlobalMemoryPrefixSum<data_size_t>(hist_cnt_buffer_ptr, static_cast<size_t>(feature_num_bin_minus_offset));
  if (REVERSE) {
    for (unsigned int bin = threadIdx_x; bin < feature_num_bin_minus_offset; bin += blockDim.x) {
      // na_as_missing gates the candidate independently of skip_default_bin;
      // see the staging loop above for why conflating the two made it dead.
      const bool skip_sum =
        (task->skip_default_bin && (task->num_bin - 1 - bin) == static_cast<int>(task->default_bin));
      // bin == num_bin - 1 (reachable when mfb_offset == 0) would encode
      // threshold = num_bin - 2 - bin = -1, a split the CPU reverse scan never
      // considers; without this bound it escaped as threshold 0xFFFFFFFF and the
      // host indexed bin_upper_bound with it. The shared-memory kernel has the
      // same bound (threadIdx_x <= task->num_bin - 2).
      if (bin >= static_cast<unsigned int>(task->na_as_missing) &&
          !skip_sum && static_cast<int>(bin) <= task->num_bin - 2) {
        const double sum_right_gradient = hist_grad_buffer_ptr[bin];
        const double sum_right_hessian = hist_hess_buffer_ptr[bin];
        const data_size_t right_count = hist_cnt_buffer_ptr[bin];
        const double sum_left_gradient = sum_gradients - sum_right_gradient;
        const double sum_left_hessian = sum_hessians - sum_right_hessian;
        const data_size_t left_count = num_data - right_count;
        if (sum_left_hessian >= min_sum_hessian_in_leaf && left_count >= min_data_in_leaf &&
          sum_right_hessian >= min_sum_hessian_in_leaf && right_count >= min_data_in_leaf &&
          (!use_rand || static_cast<int>(task->num_bin - 2 - bin) == rand_threshold)) {
          const uint32_t candidate_threshold = static_cast<uint32_t>(task->num_bin - 2 - bin);
          double current_gain;
          if constexpr (USE_MC) {
            const CUDAAdvancedMonotoneBounds b = GetMonotoneBoundsForThreshold(
                adv_bounds, task_index, candidate_threshold, leaf_constraint_min, leaf_constraint_max);
            current_gain = CUDALeafSplits::GetSplitGainsMCBoundsReg<USE_SPECIAL>(
              sum_left_gradient, sum_left_hessian, sum_right_gradient,
              sum_right_hessian, lambda_l1,
              lambda_l2, path_smooth, max_delta_step, left_count, right_count, parent_output,
              b.left_min, b.left_max, b.right_min, b.right_max, monotone_constraint);
          } else {
            current_gain = CUDALeafSplits::GetSplitGainsReg<USE_SPECIAL>(
              sum_left_gradient, sum_left_hessian, sum_right_gradient,
              sum_right_hessian, lambda_l1,
              lambda_l2, path_smooth, max_delta_step, left_count, right_count, parent_output);
          }
          // gain with split is worse than without split. Running MAXIMUM over
          // the grid-stride bins this thread owns (strict '>' keeps the
          // earliest scan position on an exact tie, like CPU's sequential
          // scan): a bare `> min_gain_shift` overwrite let a later, worse bin
          // clobber the thread's best candidate whenever the feature has more
          // than blockDim.x bins.
          if (current_gain > min_gain_shift &&
              current_gain - min_gain_shift > local_gain) {
            local_gain = current_gain - min_gain_shift;
            threshold_value = static_cast<uint32_t>(task->num_bin - 2 - bin);
            local_best_pos = bin;
            threshold_found = true;
          }
        }
      }
    }
  } else {
    const uint32_t end = (task->na_as_missing && task->mfb_offset == 1) ? static_cast<uint32_t>(task->num_bin - 2) : feature_num_bin_minus_offset - 2;
    for (unsigned int bin = threadIdx_x; bin <= end; bin += blockDim.x) {
      const bool skip_sum =
        (task->skip_default_bin && (bin + task->mfb_offset) == static_cast<int>(task->default_bin));
      if (!skip_sum) {
        const double sum_left_gradient = hist_grad_buffer_ptr[bin];
        const double sum_left_hessian = hist_hess_buffer_ptr[bin];
        const data_size_t left_count = hist_cnt_buffer_ptr[bin];
        const double sum_right_gradient = sum_gradients - sum_left_gradient;
        const double sum_right_hessian = sum_hessians - sum_left_hessian;
        const data_size_t right_count = num_data - left_count;
        const uint32_t candidate_threshold = (task->na_as_missing && task->mfb_offset == 1) ?
          bin : static_cast<uint32_t>(bin + task->mfb_offset);
        if (sum_left_hessian >= min_sum_hessian_in_leaf && left_count >= min_data_in_leaf &&
          sum_right_hessian >= min_sum_hessian_in_leaf && right_count >= min_data_in_leaf &&
          (!use_rand || static_cast<int>(candidate_threshold) == rand_threshold)) {
          double current_gain;
          if constexpr (USE_MC) {
            const CUDAAdvancedMonotoneBounds b = GetMonotoneBoundsForThreshold(
                adv_bounds, task_index, candidate_threshold, leaf_constraint_min, leaf_constraint_max);
            current_gain = CUDALeafSplits::GetSplitGainsMCBoundsReg<USE_SPECIAL>(
              sum_left_gradient, sum_left_hessian, sum_right_gradient,
              sum_right_hessian, lambda_l1,
              lambda_l2, path_smooth, max_delta_step, left_count, right_count, parent_output,
              b.left_min, b.left_max, b.right_min, b.right_max, monotone_constraint);
          } else {
            current_gain = CUDALeafSplits::GetSplitGainsReg<USE_SPECIAL>(
              sum_left_gradient, sum_left_hessian, sum_right_gradient,
              sum_right_hessian, lambda_l1,
              lambda_l2, path_smooth, max_delta_step, left_count, right_count, parent_output);
          }
          // gain with split is worse than without split. Running MAXIMUM over
          // the thread's grid-stride bins; see the REVERSE branch.
          if (current_gain > min_gain_shift &&
              current_gain - min_gain_shift > local_gain) {
            local_gain = current_gain - min_gain_shift;
            threshold_value = candidate_threshold;
            local_best_pos = bin;
            threshold_found = true;
          }
        }
      }
    }
  }
  __syncthreads();
  // Reduce on the scan POSITION of each thread's best candidate, not the
  // thread index: with more bins than threads the earliest tied position is
  // what CPU's strict-'>' scan keeps, and positions across the stride
  // boundary do not order like thread indices. Positions are disjoint across
  // threads (position mod blockDim.x == threadIdx.x), so the winner check
  // below selects exactly one writer.
  const uint32_t result = ReduceBestGain(local_gain, threshold_found, local_best_pos, shared_double_buffer, shared_found_buffer, shared_thread_index_buffer);
  if (threadIdx_x == 0) {
    best_thread_index = result;
  }
  __syncthreads();
  if (threshold_found && local_best_pos == best_thread_index) {
    cuda_best_split_info->is_valid = true;
    cuda_best_split_info->threshold = threshold_value;
    cuda_best_split_info->gain = local_gain * task->penalty;
    cuda_best_split_info->default_left = task->assume_out_default_left;
    if (REVERSE) {
      // CPU's output chain (see the shared-memory variant): left-basis sums
      // carry the kEpsilon seed; stored fields subtract kEpsilon through
      // EXACTLY the CPU expression sequence; the count is the per-bin-
      // rounding prefix.
      const unsigned int best_bin = static_cast<uint32_t>(task->num_bin - 2 - threshold_value);
      const double sum_left_gradient = sum_gradients - hist_grad_buffer_ptr[best_bin];
      const double sum_left_hessian = sum_hessians - hist_hess_buffer_ptr[best_bin];
      const data_size_t left_count = num_data - hist_cnt_buffer_ptr[best_bin];
      const double sum_right_gradient = sum_gradients - sum_left_gradient;
      const double sum_right_hessian = sum_hessians - sum_left_hessian;
      const data_size_t right_count = num_data - left_count;
      // Unconstrained outputs first (max_delta_step cap included). The leaf VALUE
      // is clamped into the constraint range (MC), but the leaf GAIN stored for
      // future splits must stay unconstrained: it becomes the child's parent_gain
      // / min_gain_shift baseline, and the CPU reference (BeforeNumerical)
      // recomputes that baseline as the unconstrained GetLeafGain of the leaf's
      // sums. The max_delta_step cap is part of the analytic (unconstrained)
      // output, applied before the MC clamp, matching the CPU ordering.
      const double left_output_unconstrained =
        CUDALeafSplits::CalculateSplittedLeafOutputReg<USE_SPECIAL>(sum_left_gradient,
          sum_left_hessian, lambda_l1, lambda_l2, path_smooth, max_delta_step, left_count, parent_output);
      const double right_output_unconstrained =
        CUDALeafSplits::CalculateSplittedLeafOutputReg<USE_SPECIAL>(sum_right_gradient,
          sum_right_hessian, lambda_l1, lambda_l2, path_smooth, max_delta_step, right_count, parent_output);
      const CUDAAdvancedMonotoneBounds out_b = USE_MC ?
        GetMonotoneBoundsForThreshold(adv_bounds, task_index, threshold_value, leaf_constraint_min, leaf_constraint_max) :
        CUDAAdvancedMonotoneBounds{-DBL_MAX, DBL_MAX, -DBL_MAX, DBL_MAX};
      const double left_output = USE_MC ?
        (left_output_unconstrained < out_b.left_min ? out_b.left_min :
          (left_output_unconstrained > out_b.left_max ? out_b.left_max : left_output_unconstrained)) :
        left_output_unconstrained;
      const double right_output = USE_MC ?
        (right_output_unconstrained < out_b.right_min ? out_b.right_min :
          (right_output_unconstrained > out_b.right_max ? out_b.right_max : right_output_unconstrained)) :
        right_output_unconstrained;
      cuda_best_split_info->left_sum_gradients = sum_left_gradient;
      cuda_best_split_info->left_sum_hessians = sum_left_hessian - kEpsilon;
      cuda_best_split_info->left_count = left_count;
      cuda_best_split_info->right_sum_gradients = sum_right_gradient;
      cuda_best_split_info->right_sum_hessians = sum_hessians - sum_left_hessian - kEpsilon;
      cuda_best_split_info->right_count = right_count;
      cuda_best_split_info->left_value = left_output;
      cuda_best_split_info->left_gain = CUDALeafSplits::GetLeafGainGivenOutputReg<USE_SPECIAL>(sum_left_gradient,
        sum_left_hessian, lambda_l1, lambda_l2, left_output_unconstrained);
      cuda_best_split_info->right_value = right_output;
      cuda_best_split_info->right_gain = CUDALeafSplits::GetLeafGainGivenOutputReg<USE_SPECIAL>(sum_right_gradient,
        sum_right_hessian, lambda_l1, lambda_l2, right_output_unconstrained);
    } else {
      // CPU's output chain; see the REVERSE branch.
      const unsigned int best_bin = (task->na_as_missing && task->mfb_offset == 1) ?
        threshold_value : static_cast<uint32_t>(threshold_value - task->mfb_offset);
      const double sum_left_gradient = hist_grad_buffer_ptr[best_bin];
      const double sum_left_hessian = hist_hess_buffer_ptr[best_bin];
      const data_size_t left_count = hist_cnt_buffer_ptr[best_bin];
      const double sum_right_gradient = sum_gradients - sum_left_gradient;
      const double sum_right_hessian = sum_hessians - sum_left_hessian;
      const data_size_t right_count = num_data - left_count;
      // Unconstrained outputs first (max_delta_step cap included). The leaf VALUE
      // is clamped into the constraint range (MC), but the leaf GAIN stored for
      // future splits must stay unconstrained: it becomes the child's parent_gain
      // / min_gain_shift baseline, and the CPU reference (BeforeNumerical)
      // recomputes that baseline as the unconstrained GetLeafGain of the leaf's
      // sums. The max_delta_step cap is part of the analytic (unconstrained)
      // output, applied before the MC clamp, matching the CPU ordering.
      const double left_output_unconstrained =
        CUDALeafSplits::CalculateSplittedLeafOutputReg<USE_SPECIAL>(sum_left_gradient,
          sum_left_hessian, lambda_l1, lambda_l2, path_smooth, max_delta_step, left_count, parent_output);
      const double right_output_unconstrained =
        CUDALeafSplits::CalculateSplittedLeafOutputReg<USE_SPECIAL>(sum_right_gradient,
          sum_right_hessian, lambda_l1, lambda_l2, path_smooth, max_delta_step, right_count, parent_output);
      const CUDAAdvancedMonotoneBounds out_b = USE_MC ?
        GetMonotoneBoundsForThreshold(adv_bounds, task_index, threshold_value, leaf_constraint_min, leaf_constraint_max) :
        CUDAAdvancedMonotoneBounds{-DBL_MAX, DBL_MAX, -DBL_MAX, DBL_MAX};
      const double left_output = USE_MC ?
        (left_output_unconstrained < out_b.left_min ? out_b.left_min :
          (left_output_unconstrained > out_b.left_max ? out_b.left_max : left_output_unconstrained)) :
        left_output_unconstrained;
      const double right_output = USE_MC ?
        (right_output_unconstrained < out_b.right_min ? out_b.right_min :
          (right_output_unconstrained > out_b.right_max ? out_b.right_max : right_output_unconstrained)) :
        right_output_unconstrained;
      cuda_best_split_info->left_sum_gradients = sum_left_gradient;
      cuda_best_split_info->left_sum_hessians = sum_left_hessian;
      cuda_best_split_info->left_count = left_count;
      cuda_best_split_info->right_sum_gradients = sum_right_gradient;
      cuda_best_split_info->right_sum_hessians = sum_right_hessian;
      cuda_best_split_info->right_count = right_count;
      cuda_best_split_info->left_value = left_output;
      cuda_best_split_info->left_gain = CUDALeafSplits::GetLeafGainGivenOutputReg<USE_SPECIAL>(sum_left_gradient,
        sum_left_hessian, lambda_l1, lambda_l2, left_output_unconstrained);
      cuda_best_split_info->right_value = right_output;
      cuda_best_split_info->right_gain = CUDALeafSplits::GetLeafGainGivenOutputReg<USE_SPECIAL>(sum_right_gradient,
        sum_right_hessian, lambda_l1, lambda_l2, right_output_unconstrained);
    }
  }
}

template <bool USE_SPECIAL, typename HIST_READER, bool USE_MC = false>
__device__ void FindBestSplitsForLeafKernelCategoricalInner_GlobalMemory(
  // input feature information
  const HIST_READER hist_reader,
  // input task information
  const SplitFindTask* task,
  CUDARandom* cuda_random,
  const bool use_rand_arg,
  // input config parameter values
  const double lambda_l1,
  const double lambda_l2,
  const double path_smooth,
  const double max_delta_step,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  const double cat_smooth,
  const double cat_l2,
  const int max_cat_threshold,
  const int min_data_per_group,
  const int cat_random_search,
  // input parent node information
  const double parent_gain,
  const double sum_gradients,
  const double sum_hessians,
  const data_size_t num_data,
  const double parent_output,
  const int64_t sum_gradients_hessians_total,
  // buffer
  hist_t* hist_grad_buffer_ptr,
  hist_t* hist_hess_buffer_ptr,
  hist_t* hist_stat_buffer_ptr,
  data_size_t* hist_index_buffer_ptr,
  data_size_t* hist_cnt_buffer_ptr,
  // output parameters
  CUDASplitInfo* cuda_best_split_info,
  // the leaf's monotone bounds (USE_MC only)
  const CatMonotoneBounds bounds = CatMonotoneBounds{-DBL_MAX, DBL_MAX}) {
  const bool use_rand = USE_SPECIAL && use_rand_arg;
  const bool use_l1 = USE_SPECIAL && (lambda_l1 > 0.0);
  const bool use_smoothing = USE_SPECIAL && (path_smooth > 0.0);
  __shared__ CatReduceScratch shared_reduce_scratch;
  __shared__ bool shared_found_buffer[WARPSIZE];
  __shared__ uint32_t shared_thread_index_buffer[WARPSIZE];
  __shared__ uint32_t best_thread_index;
  const double cnt_factor = num_data / sum_hessians;
  const double min_gain_shift = parent_gain + min_gain_to_split;
  double l2 = lambda_l2;
  const bool can_prune = !use_rand && !USE_MC && !use_l1 && !use_smoothing &&
      !(max_delta_step > 0.0) && min_gain_shift >= 0.0;
  const float min_shift_lo = (can_prune && isfinite(min_gain_shift)) ?
      __double2float_rd(min_gain_shift) : -INFINITY;

  double local_gain = kMinScore;
  bool threshold_found = false;

  cuda_best_split_info->is_valid = false;

  __shared__ int rand_threshold;

  const int bin_start = 1 - task->mfb_offset;
  const int bin_end = task->num_bin - task->mfb_offset;
  int best_threshold = -1;
  const int threadIdx_x = static_cast<int>(threadIdx.x);
  if (task->is_one_hot) {
    const float l2_32 = __double2float_rn(l2);
    if (use_rand && threadIdx.x == 0) {
      rand_threshold = 0;
      if (bin_end > bin_start) {
        rand_threshold = cuda_random->NextInt(bin_start, bin_end);
      }
    }
    __syncthreads();
    float thread_best_lo = -INFINITY;
    for (int bin = bin_start + threadIdx_x; bin < bin_end; bin += static_cast<int>(blockDim.x)) {
      const double grad = hist_reader.Grad(bin);
      const double hess = hist_reader.Hess(bin);
      data_size_t cnt =
            static_cast<data_size_t>(CUDARoundInt(hess * cnt_factor));
      if (cnt >= min_data_in_leaf && hess >= min_sum_hessian_in_leaf) {
        const data_size_t other_count = num_data - cnt;
        if (other_count >= min_data_in_leaf) {
          const double sum_other_hessian = sum_hessians - hess - kEpsilon;
          if (sum_other_hessian >= min_sum_hessian_in_leaf && (!use_rand || bin == rand_threshold)) {
            const double sum_other_gradient = sum_gradients - grad;
            if (can_prune) {
              float bound_lo = -INFINITY;
              float bound_hi = INFINITY;
              CatSplitGainBoundsF32(sum_other_gradient, sum_other_hessian, grad,
                                 hess + kEpsilon, l2, l2_32, &bound_lo, &bound_hi);
              const bool pruned = PrunedByGainBoundsF32(bound_hi, thread_best_lo, min_shift_lo);
              if (bound_lo > thread_best_lo) {
                thread_best_lo = bound_lo;
              }
              if (pruned) {
                continue;
              }
            }
            double current_gain = CategoricalSplitGain<USE_SPECIAL, USE_MC>(
              sum_other_gradient, sum_other_hessian, grad,
              hess + kEpsilon, lambda_l1,
              l2, path_smooth, max_delta_step, other_count, cnt, parent_output, bounds);
            if (current_gain > min_gain_shift && current_gain - min_gain_shift > local_gain) {
              best_threshold = bin;
              local_gain = current_gain - min_gain_shift;
              threshold_found = true;
            }
          }
        }
      }
    }
    __syncthreads();
    const uint32_t result = ReduceBestGain(local_gain, threshold_found, threadIdx_x, shared_reduce_scratch.gain, shared_found_buffer, shared_thread_index_buffer);
    if (threadIdx_x == 0) {
      best_thread_index = result;
    }
    __syncthreads();
    if (threshold_found && threadIdx_x == best_thread_index) {
      cuda_best_split_info->is_valid = true;
      cuda_best_split_info->num_cat_threshold = 1;
      cuda_best_split_info->gain = local_gain * task->penalty;
      // write into the slab slot pre-assigned by AllocateCatVectorsKernel;
      // the kernel must never allocate (the slab is the only storage whose
      // lifetime the host controls)
      *(cuda_best_split_info->cat_threshold) = static_cast<uint32_t>(best_threshold + task->mfb_offset);
      cuda_best_split_info->default_left = false;
      if (HIST_READER::kQuant) {
        const int64_t left_packed = hist_reader.Packed(best_threshold);
        cuda_best_split_info->left_sum_of_gradients_hessians = left_packed;
        cuda_best_split_info->right_sum_of_gradients_hessians =
          sum_gradients_hessians_total - left_packed;
      }
      const double sum_left_gradient = hist_reader.Grad(best_threshold);
      const double sum_left_hessian = hist_reader.Hess(best_threshold);
      const data_size_t left_count = static_cast<data_size_t>(CUDARoundInt(sum_left_hessian * cnt_factor));
      const double sum_right_gradient = sum_gradients - sum_left_gradient;
      const double sum_right_hessian = sum_hessians - sum_left_hessian;
      const data_size_t right_count = static_cast<data_size_t>(CUDARoundInt(sum_right_hessian * cnt_factor));
      const double left_output = CategoricalLeafOutput<USE_SPECIAL, USE_MC>(sum_left_gradient,
        sum_left_hessian, lambda_l1, l2, path_smooth, max_delta_step, left_count, parent_output, bounds);
      const double right_output = CategoricalLeafOutput<USE_SPECIAL, USE_MC>(sum_right_gradient,
        sum_right_hessian, lambda_l1, l2, path_smooth, max_delta_step, right_count, parent_output, bounds);
      cuda_best_split_info->left_sum_gradients = sum_left_gradient;
      cuda_best_split_info->left_sum_hessians = sum_left_hessian;
      cuda_best_split_info->left_count = left_count;
      cuda_best_split_info->right_sum_gradients = sum_right_gradient;
      cuda_best_split_info->right_sum_hessians = sum_right_hessian;
      cuda_best_split_info->right_count = right_count;
      cuda_best_split_info->left_value = left_output;
      cuda_best_split_info->left_gain = CategoricalChildLeafGain<USE_SPECIAL>(
        sum_left_gradient, sum_left_hessian, lambda_l1, lambda_l2,
        path_smooth, max_delta_step, left_count, left_output);
      cuda_best_split_info->right_value = right_output;
      cuda_best_split_info->right_gain = CategoricalChildLeafGain<USE_SPECIAL>(
        sum_right_gradient, sum_right_hessian, lambda_l1, lambda_l2,
        path_smooth, max_delta_step, right_count, right_output);
    }
  } else {
    union GlobalCatSharedBuf {
      struct {
        uint64_t keys[NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER];
        data_size_t idx[NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER];
      } sort;
      struct {
        double grad[NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER];
        double hess[NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER];
        data_size_t cnt[NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER];
      } scan;
    };
    __shared__ GlobalCatSharedBuf gcat_shared;
    __shared__ int s_warp_counts[WARPSIZE + 1];
    l2 += cat_l2;
    const float l2_32 = __double2float_rn(l2);
    int best_dir = 0;
    double best_sum_left_gradient = 0.0f;
    double best_sum_left_hessian = 0.0f;
    // Registered per thread: the count buffer holds only the LAST pass's
    // prefixes at write-out time, so the winning pass's count must ride along
    // with the other best_* registers.
    data_size_t best_left_count = 0;
    if (cat_random_search > 0) {
      // Compact the cat_smooth-passing bins into hist_index_buffer_ptr -- the
      // RANDOM search needs the candidate list, not the sorted order, so the
      // bitonic sort and the prefix scans below are skipped entirely. The count
      // buffer carries the compaction scan; the index buffer's -1 sentinel for
      // filtered bins has no reader on this path.
      for (int bin = threadIdx_x; bin < bin_end; bin += static_cast<int>(blockDim.x)) {
        data_size_t is_candidate = 0;
        if (bin >= bin_start &&
            CUDARoundInt(hist_reader.Hess(bin) * cnt_factor) >= cat_smooth) {
          is_candidate = 1;
        }
        hist_cnt_buffer_ptr[bin] = is_candidate;
      }
      __syncthreads();
      GlobalMemoryPrefixSum<data_size_t>(hist_cnt_buffer_ptr, static_cast<size_t>(bin_end));
      const int num_cand = bin_end > 0 ? static_cast<int>(hist_cnt_buffer_ptr[bin_end - 1]) : 0;
      for (int bin = threadIdx_x; bin < bin_end; bin += static_cast<int>(blockDim.x)) {
        const data_size_t inclusive = hist_cnt_buffer_ptr[bin];
        const data_size_t exclusive = bin > 0 ? hist_cnt_buffer_ptr[bin - 1] : 0;
        if (inclusive > exclusive) {
          hist_index_buffer_ptr[inclusive - 1] = bin;
        }
      }
      __syncthreads();
      FindBestSplitsForLeafKernelCategoricalRandom<USE_SPECIAL, HIST_READER, data_size_t, USE_MC>(
        hist_reader, task, cuda_random, hist_index_buffer_ptr, num_cand,
        cat_random_search, lambda_l1, lambda_l2, l2, path_smooth, max_delta_step,
        min_data_in_leaf, min_sum_hessian_in_leaf, max_cat_threshold, min_data_per_group,
        min_gain_shift, cnt_factor, sum_gradients, sum_hessians, num_data, parent_output,
        sum_gradients_hessians_total, cuda_best_split_info, bounds);
      return;
    }
    // Single-pass chunked scan over all bins: writes uint64_t order-preserving keys
    // for the global fallback while compacting up to blockDim.x (256) valid bins into
    // shared memory in ascending bin order. When used_bin <= 256 (common in deeper leaves
    // of high-cardinality categorical trees) we sort purely in warp-shuffles + SMEM
    // with STABLE=true, matching the global sort's strict total order bit-identically.
    static_assert(sizeof(hist_t) == sizeof(uint64_t), "hist_t must be 64-bit double");
    uint64_t* stat_keys = reinterpret_cast<uint64_t*>(hist_stat_buffer_ptr);
    int compact_count = 0;
    const unsigned int lane = threadIdx.x % warpSize;
    const unsigned int warp_id = threadIdx.x / warpSize;
    const unsigned int num_warps = blockDim.x / warpSize;
    for (int base = 0; base < bin_end; base += static_cast<int>(blockDim.x)) {
      const int bin = base + threadIdx_x;
      bool valid = false;
      uint64_t key = kOrderedUint64Invalid;
      if (bin < bin_end) {
        if (bin >= bin_start) {
          const double hess = hist_reader.Hess(bin);
          if (CUDARoundInt(hess * cnt_factor) >= cat_smooth) {
            const double grad = hist_reader.Grad(bin);
            const double sort_val = grad / (hess + cat_smooth);
            const uint64_t raw_bits = static_cast<uint64_t>(__double_as_longlong(sort_val));
            key = DoubleBitsToOrderedUint64WithNaN(raw_bits);
            hist_index_buffer_ptr[bin] = bin;
            valid = true;
          } else {
            hist_index_buffer_ptr[bin] = -1;
          }
        } else {
          hist_index_buffer_ptr[bin] = -1;
        }
        stat_keys[bin] = key;
      }
      const uint32_t ballot = __ballot_sync(0xffffffffu, valid);
      if (lane == 0u) {
        s_warp_counts[warp_id] = __popc(ballot);
      }
      __syncthreads();
      if (threadIdx.x == 0u) {
        int acc = 0;
        for (unsigned int w = 0u; w < num_warps; ++w) {
          const int c = s_warp_counts[w];
          s_warp_counts[w] = acc;
          acc += c;
        }
        s_warp_counts[num_warps] = acc;
      }
      __syncthreads();
      if (valid) {
        const int rank = compact_count + s_warp_counts[warp_id] +
            __popc(ballot & ((1u << lane) - 1u));
        if (rank < static_cast<int>(blockDim.x)) {
          gcat_shared.sort.keys[rank] = key;
          gcat_shared.sort.idx[rank] = bin;
        }
      }
      compact_count += s_warp_counts[num_warps];
      __syncthreads();
    }
    const int used_bin = compact_count;
    if (used_bin == 0) {
      return;
    }
    if (used_bin <= static_cast<int>(blockDim.x)) {
      const uint64_t my_key = threadIdx_x < used_bin ? gcat_shared.sort.keys[threadIdx_x] : kOrderedUint64Invalid;
      const data_size_t my_idx = threadIdx_x < used_bin ? gcat_shared.sort.idx[threadIdx_x] : bin_end;
      __syncthreads();
      BitonicArgSortKeyVal_1024<uint64_t, data_size_t, true, /*STABLE=*/true>(
          my_key, my_idx, gcat_shared.sort.keys, gcat_shared.sort.idx, used_bin);
      if (threadIdx_x < used_bin) {
        hist_index_buffer_ptr[threadIdx_x] = gcat_shared.sort.idx[threadIdx_x];
      }
      __syncthreads();
    } else {
      BitonicArgSortDevice<uint64_t, data_size_t, true, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 9, /*STABLE=*/true>(
        stat_keys, hist_index_buffer_ptr, task->num_bin - task->mfb_offset);
    }
    const int max_num_cat = min(max_cat_threshold, (used_bin + 1) / 2);
    // Number of candidate thresholds CPU would walk in each direction.
    const int num_cat_thresholds = min(used_bin, max_num_cat);
    if (use_rand && threadIdx_x == 0) {
      rand_threshold = 0;
      const int max_threshold = max(min(max_num_cat, used_bin) - 1, 0);
      if (max_threshold > 0) {
        rand_threshold = cuda_random->NextInt(0, max_threshold);
      }
    }
    __syncthreads();

    if (num_cat_thresholds <= static_cast<int>(blockDim.x)) {
      if (num_cat_thresholds > 0) {
        // Fast shared-memory prefix scan for num_cat_thresholds <= 256 (default
        // max_cat_threshold = 32): eliminates 6 GlobalMemoryPrefixSum passes over
        // global memory while keeping deterministic chunked FP64 reduction order.
        double* s_grad = gcat_shared.scan.grad;
        double* s_hess = gcat_shared.scan.hess;
        data_size_t* s_cnt = gcat_shared.scan.cnt;
        __shared__ double s_warp_double[WARPSIZE];
        __shared__ data_size_t s_warp_cnt[WARPSIZE];
        __shared__ uint64_t s_accepted_mask;
        const bool use_accepted_mask = num_cat_thresholds <= 64;
        float pass1_best_lo = -INFINITY;

        // left to right
        if (threadIdx_x < num_cat_thresholds) {
          const int sorted_bin = hist_index_buffer_ptr[threadIdx_x];
          const double g = hist_reader.Grad(sorted_bin);
          const double h = hist_reader.Hess(sorted_bin);
          s_grad[threadIdx_x] = g;
          s_hess[threadIdx_x] = threadIdx_x == 0 ? (h + kEpsilon) : h;
          s_cnt[threadIdx_x] = static_cast<data_size_t>(CUDARoundInt(h * cnt_factor));
        }
        __syncthreads();
        SharedChunkedPrefixSumMatchGlobal<double>(
            s_grad, num_cat_thresholds, static_cast<size_t>(bin_end), s_warp_double);
        SharedChunkedPrefixSumMatchGlobal<double>(
            s_hess, num_cat_thresholds, static_cast<size_t>(bin_end), s_warp_double);
        SharedChunkedPrefixSumMatchGlobal<data_size_t>(
            s_cnt, num_cat_thresholds, static_cast<size_t>(bin_end), s_warp_cnt);
        __syncthreads();
        if (use_accepted_mask) {
          if (threadIdx_x == 0) {
            s_accepted_mask = ComputeCategoricalGroupAcceptedMask(
              s_hess, s_cnt, num_cat_thresholds,
              num_data, sum_hessians, min_data_in_leaf, min_sum_hessian_in_leaf,
              min_data_per_group);
          }
          __syncthreads();
        }
        {
          bool candidate = false;
          if (threadIdx_x < num_cat_thresholds) {
            const bool group_accepted = use_accepted_mask ?
              (((s_accepted_mask >> threadIdx_x) & 1ull) != 0ull) :
              SequentialCategoricalGroupAccepted(s_hess, s_cnt, threadIdx_x, num_cat_thresholds,
                num_data, sum_hessians, min_data_in_leaf, min_sum_hessian_in_leaf,
                min_data_per_group);
            candidate = group_accepted && (!use_rand || threadIdx_x == rand_threshold);
          }
          if (can_prune) {
            float bound_lo = -INFINITY;
            float bound_hi = INFINITY;
            if (candidate) {
              const double slg = s_grad[threadIdx_x];
              const double slh = s_hess[threadIdx_x];
              CatSplitGainBoundsF32(slg, slh, sum_gradients - slg, sum_hessians - slh,
                                 l2, l2_32, &bound_lo, &bound_hi);
            }
            pass1_best_lo = CategoricalMaxBoundF32(
                candidate ? bound_lo : -INFINITY, num_cat_thresholds, shared_reduce_scratch.prune);
            if (candidate && PrunedByGainBoundsF32(bound_hi, pass1_best_lo, min_shift_lo)) {
              candidate = false;
            }
          }
          if (candidate) {
            const double sum_left_gradient = s_grad[threadIdx_x];
            const double sum_left_hessian = s_hess[threadIdx_x];
            const data_size_t left_count = s_cnt[threadIdx_x];
            const double current_gain = CategoricalSplitGain<USE_SPECIAL, USE_MC>(
              sum_left_gradient, sum_left_hessian,
              sum_gradients - sum_left_gradient, sum_hessians - sum_left_hessian, lambda_l1,
              l2, path_smooth, max_delta_step, left_count, num_data - left_count, parent_output, bounds);
            if (current_gain > min_gain_shift && current_gain - min_gain_shift > local_gain) {
              local_gain = current_gain - min_gain_shift;
              threshold_found = true;
              best_dir = 1;
              best_sum_left_gradient = sum_left_gradient;
              best_sum_left_hessian = sum_left_hessian;
              best_threshold = threadIdx_x;
              best_left_count = left_count;
            }
          }
        }
        __syncthreads();

        // right to left
        if (threadIdx_x < num_cat_thresholds) {
          const int sorted_bin = hist_index_buffer_ptr[used_bin - 1 - threadIdx_x];
          const double g = hist_reader.Grad(sorted_bin);
          const double h = hist_reader.Hess(sorted_bin);
          s_grad[threadIdx_x] = g;
          s_hess[threadIdx_x] = threadIdx_x == 0 ? (h + kEpsilon) : h;
          s_cnt[threadIdx_x] = static_cast<data_size_t>(CUDARoundInt(h * cnt_factor));
        }
        __syncthreads();
        SharedChunkedPrefixSumMatchGlobal<double>(
            s_grad, num_cat_thresholds, static_cast<size_t>(bin_end), s_warp_double);
        SharedChunkedPrefixSumMatchGlobal<double>(
            s_hess, num_cat_thresholds, static_cast<size_t>(bin_end), s_warp_double);
        SharedChunkedPrefixSumMatchGlobal<data_size_t>(
            s_cnt, num_cat_thresholds, static_cast<size_t>(bin_end), s_warp_cnt);
        __syncthreads();
        if (use_accepted_mask) {
          if (threadIdx_x == 0) {
            s_accepted_mask = ComputeCategoricalGroupAcceptedMask(
              s_hess, s_cnt, num_cat_thresholds,
              num_data, sum_hessians, min_data_in_leaf, min_sum_hessian_in_leaf,
              min_data_per_group);
          }
          __syncthreads();
        }
        {
          bool candidate = false;
          if (threadIdx_x < num_cat_thresholds) {
            const bool group_accepted = use_accepted_mask ?
              (((s_accepted_mask >> threadIdx_x) & 1ull) != 0ull) :
              SequentialCategoricalGroupAccepted(s_hess, s_cnt, threadIdx_x, num_cat_thresholds,
                num_data, sum_hessians, min_data_in_leaf, min_sum_hessian_in_leaf,
                min_data_per_group);
            candidate = group_accepted && (!use_rand || threadIdx_x == rand_threshold);
          }
          if (can_prune) {
            float bound_lo = -INFINITY;
            float bound_hi = INFINITY;
            if (candidate) {
              const double slg = s_grad[threadIdx_x];
              const double slh = s_hess[threadIdx_x];
              CatSplitGainBoundsF32(slg, slh, sum_gradients - slg, sum_hessians - slh,
                                 l2, l2_32, &bound_lo, &bound_hi);
            }
            const float pass2_best_lo = CategoricalMaxBoundF32(
                candidate ? bound_lo : -INFINITY, num_cat_thresholds, shared_reduce_scratch.prune);
            const float best_lo = fmaxf(pass1_best_lo, pass2_best_lo);
            if (candidate && PrunedByGainBoundsF32(bound_hi, best_lo, min_shift_lo)) {
              candidate = false;
            }
          }
          if (candidate) {
            const double sum_left_gradient = s_grad[threadIdx_x];
            const double sum_left_hessian = s_hess[threadIdx_x];
            const data_size_t left_count = s_cnt[threadIdx_x];
            const double current_gain = CategoricalSplitGain<USE_SPECIAL, USE_MC>(
              sum_left_gradient, sum_left_hessian,
              sum_gradients - sum_left_gradient, sum_hessians - sum_left_hessian, lambda_l1,
              l2, path_smooth, max_delta_step, left_count, num_data - left_count, parent_output, bounds);
            if (current_gain > min_gain_shift && current_gain - min_gain_shift > local_gain) {
              local_gain = current_gain - min_gain_shift;
              threshold_found = true;
              best_dir = -1;
              best_sum_left_gradient = sum_left_gradient;
              best_sum_left_hessian = sum_left_hessian;
              best_threshold = threadIdx_x;
              best_left_count = left_count;
            }
          }
        }
        __syncthreads();
      }
    } else {
      float thread_best_lo = -INFINITY;
      // left to right
      for (int bin = static_cast<int>(threadIdx_x); bin < num_cat_thresholds; bin += static_cast<int>(blockDim.x)) {
        const int sorted_bin = hist_index_buffer_ptr[bin];
        const double g = hist_reader.Grad(sorted_bin);
        const double h = hist_reader.Hess(sorted_bin);
        hist_grad_buffer_ptr[bin] = g;
        hist_hess_buffer_ptr[bin] = h;
        // CPU rounds each category's count separately and sums the roundings.
        hist_cnt_buffer_ptr[bin] = static_cast<data_size_t>(CUDARoundInt(h * cnt_factor));
      }
      if (threadIdx_x == 0) {
        hist_hess_buffer_ptr[0] += kEpsilon;
      }
      __syncthreads();
      GlobalMemoryPrefixSum<double>(hist_grad_buffer_ptr, static_cast<size_t>(num_cat_thresholds));
      __syncthreads();
      GlobalMemoryPrefixSum<double>(hist_hess_buffer_ptr, static_cast<size_t>(num_cat_thresholds));
      __syncthreads();
      GlobalMemoryPrefixSum<data_size_t>(hist_cnt_buffer_ptr, static_cast<size_t>(num_cat_thresholds));
      for (int bin = static_cast<int>(threadIdx_x); bin < used_bin && bin < max_num_cat; bin += static_cast<int>(blockDim.x)) {
        const double sum_left_gradient = hist_grad_buffer_ptr[bin];
        const double sum_left_hessian = hist_hess_buffer_ptr[bin];
        const data_size_t left_count = hist_cnt_buffer_ptr[bin];
        const double sum_right_gradient = sum_gradients - sum_left_gradient;
        const double sum_right_hessian = sum_hessians - sum_left_hessian;
        const data_size_t right_count = num_data - left_count;
        if (SequentialCategoricalGroupAccepted(hist_hess_buffer_ptr, hist_cnt_buffer_ptr, bin, num_cat_thresholds,
            num_data, sum_hessians, min_data_in_leaf, min_sum_hessian_in_leaf,
            min_data_per_group) &&
          (!use_rand || bin == rand_threshold)) {
          if (can_prune) {
            float bound_lo = -INFINITY;
            float bound_hi = INFINITY;
            CatSplitGainBoundsF32(sum_left_gradient, sum_left_hessian,
                               sum_right_gradient, sum_right_hessian,
                               l2, l2_32, &bound_lo, &bound_hi);
            const bool pruned = PrunedByGainBoundsF32(bound_hi, thread_best_lo, min_shift_lo);
            if (bound_lo > thread_best_lo) {
              thread_best_lo = bound_lo;
            }
            if (pruned) {
              continue;
            }
          }
          double current_gain = CategoricalSplitGain<USE_SPECIAL, USE_MC>(
            sum_left_gradient, sum_left_hessian, sum_right_gradient,
            sum_right_hessian, lambda_l1,
            l2, path_smooth, max_delta_step, left_count, right_count, parent_output, bounds);
          // Keep the RUNNING MAXIMUM across BOTH the left-to-right and
          // right-to-left passes (and, above 256 bins, across the grid-stride
          // bins a thread owns): a bare `> min_gain_shift` test would overwrite
          // local_gain on every qualifying threshold, letting the right-to-left
          // pass clobber a better left-to-right split.
          if (current_gain > min_gain_shift && current_gain - min_gain_shift > local_gain) {
            local_gain = current_gain - min_gain_shift;
            threshold_found = true;
            best_dir = 1;
            best_sum_left_gradient = sum_left_gradient;
            best_sum_left_hessian = sum_left_hessian;
            best_threshold = bin;
            best_left_count = left_count;
          }
        }
      }
      __syncthreads();

      // right to left
      for (int bin = static_cast<int>(threadIdx_x); bin < num_cat_thresholds; bin += static_cast<int>(blockDim.x)) {
        const int sorted_bin = hist_index_buffer_ptr[used_bin - 1 - bin];
        const double g = hist_reader.Grad(sorted_bin);
        const double h = hist_reader.Hess(sorted_bin);
        hist_grad_buffer_ptr[bin] = g;
        hist_hess_buffer_ptr[bin] = h;
        hist_cnt_buffer_ptr[bin] = static_cast<data_size_t>(CUDARoundInt(h * cnt_factor));
      }
      if (threadIdx_x == 0) {
        hist_hess_buffer_ptr[0] += kEpsilon;
      }
      __syncthreads();
      GlobalMemoryPrefixSum<double>(hist_grad_buffer_ptr, static_cast<size_t>(num_cat_thresholds));
      __syncthreads();
      GlobalMemoryPrefixSum<double>(hist_hess_buffer_ptr, static_cast<size_t>(num_cat_thresholds));
      __syncthreads();
      GlobalMemoryPrefixSum<data_size_t>(hist_cnt_buffer_ptr, static_cast<size_t>(num_cat_thresholds));
      for (int bin = static_cast<int>(threadIdx_x); bin < used_bin && bin < max_num_cat; bin += static_cast<int>(blockDim.x)) {
        const double sum_left_gradient = hist_grad_buffer_ptr[bin];
        const double sum_left_hessian = hist_hess_buffer_ptr[bin];
        const data_size_t left_count = hist_cnt_buffer_ptr[bin];
        const double sum_right_gradient = sum_gradients - sum_left_gradient;
        const double sum_right_hessian = sum_hessians - sum_left_hessian;
        const data_size_t right_count = num_data - left_count;
        if (SequentialCategoricalGroupAccepted(hist_hess_buffer_ptr, hist_cnt_buffer_ptr, bin, num_cat_thresholds,
            num_data, sum_hessians, min_data_in_leaf, min_sum_hessian_in_leaf,
            min_data_per_group) &&
          (!use_rand || bin == rand_threshold)) {
          if (can_prune) {
            float bound_lo = -INFINITY;
            float bound_hi = INFINITY;
            CatSplitGainBoundsF32(sum_left_gradient, sum_left_hessian,
                               sum_right_gradient, sum_right_hessian,
                               l2, l2_32, &bound_lo, &bound_hi);
            const bool pruned = PrunedByGainBoundsF32(bound_hi, thread_best_lo, min_shift_lo);
            if (bound_lo > thread_best_lo) {
              thread_best_lo = bound_lo;
            }
            if (pruned) {
              continue;
            }
          }
          double current_gain = CategoricalSplitGain<USE_SPECIAL, USE_MC>(
            sum_left_gradient, sum_left_hessian, sum_right_gradient,
            sum_right_hessian, lambda_l1,
            l2, path_smooth, max_delta_step, left_count, right_count, parent_output, bounds);
          // Keep the RUNNING MAXIMUM across BOTH the left-to-right and
          // right-to-left passes (and, above 256 bins, across the grid-stride
          // bins a thread owns): a bare `> min_gain_shift` test would overwrite
          // local_gain on every qualifying threshold, letting the right-to-left
          // pass clobber a better left-to-right split.
          if (current_gain > min_gain_shift && current_gain - min_gain_shift > local_gain) {
            local_gain = current_gain - min_gain_shift;
            threshold_found = true;
            best_dir = -1;
            best_sum_left_gradient = sum_left_gradient;
            best_sum_left_hessian = sum_left_hessian;
            best_threshold = bin;
            best_left_count = left_count;
          }
        }
      }
      __syncthreads();
    }

    const uint32_t result = ReduceBestGain(local_gain, threshold_found, threadIdx_x, shared_reduce_scratch.gain, shared_found_buffer, shared_thread_index_buffer);
    if (threadIdx_x == 0) {
      best_thread_index = result;
    }
    __syncthreads();
    if (threshold_found && threadIdx_x == best_thread_index) {
      cuda_best_split_info->is_valid = true;
      cuda_best_split_info->num_cat_threshold = best_threshold + 1;
      // slab slot pre-assigned by AllocateCatVectorsKernel; capacity is
      // max_num_categories_in_split, which bounds best_threshold + 1 exactly
      // as it bounds the shared-memory twin's threadIdx_x + 1
      cuda_best_split_info->gain = local_gain * task->penalty;
      if (best_dir == 1) {
        for (int i = 0; i < best_threshold + 1; ++i) {
          (cuda_best_split_info->cat_threshold)[i] = hist_index_buffer_ptr[i] + task->mfb_offset;
        }
      } else {
        for (int i = 0; i < best_threshold + 1; ++i) {
          (cuda_best_split_info->cat_threshold)[i] = hist_index_buffer_ptr[used_bin - 1 - i] + task->mfb_offset;
        }
      }
      if (HIST_READER::kQuant) {
        int64_t left_packed = 0;
        if (best_dir == 1) {
          for (int i = 0; i < best_threshold + 1; ++i) {
            left_packed += hist_reader.Packed(hist_index_buffer_ptr[i]);
          }
        } else {
          for (int i = 0; i < best_threshold + 1; ++i) {
            left_packed += hist_reader.Packed(hist_index_buffer_ptr[used_bin - 1 - i]);
          }
        }
        cuda_best_split_info->left_sum_of_gradients_hessians = left_packed;
        cuda_best_split_info->right_sum_of_gradients_hessians =
          sum_gradients_hessians_total - left_packed;
      }
      cuda_best_split_info->default_left = false;
      const hist_t sum_left_gradient = best_sum_left_gradient;
      const hist_t sum_left_hessian = best_sum_left_hessian;
      // CPU stores the sum of per-category roundings (see the shared variant).
      // The count comes from the winning pass's register: the cnt buffer holds
      // only the right-to-left prefixes by now.
      const data_size_t left_count = best_left_count;
      const double sum_right_gradient = sum_gradients - sum_left_gradient;
      const double sum_right_hessian = sum_hessians - sum_left_hessian;
      const data_size_t right_count = static_cast<data_size_t>(CUDARoundInt(sum_right_hessian * cnt_factor));
      const double left_output = CategoricalLeafOutput<USE_SPECIAL, USE_MC>(sum_left_gradient,
        sum_left_hessian, lambda_l1, l2, path_smooth, max_delta_step, left_count, parent_output, bounds);
      const double right_output = CategoricalLeafOutput<USE_SPECIAL, USE_MC>(sum_right_gradient,
        sum_right_hessian, lambda_l1, l2, path_smooth, max_delta_step, right_count, parent_output, bounds);
      cuda_best_split_info->left_sum_gradients = sum_left_gradient;
      cuda_best_split_info->left_sum_hessians = sum_left_hessian;
      cuda_best_split_info->left_count = left_count;
      cuda_best_split_info->right_sum_gradients = sum_right_gradient;
      cuda_best_split_info->right_sum_hessians = sum_right_hessian;
      cuda_best_split_info->right_count = right_count;
      cuda_best_split_info->left_value = left_output;
      cuda_best_split_info->left_gain = CategoricalChildLeafGain<USE_SPECIAL>(
        sum_left_gradient, sum_left_hessian, lambda_l1, lambda_l2,
        path_smooth, max_delta_step, left_count, left_output);
      cuda_best_split_info->right_value = right_output;
      cuda_best_split_info->right_gain = CategoricalChildLeafGain<USE_SPECIAL>(
        sum_right_gradient, sum_right_hessian, lambda_l1, lambda_l2,
        path_smooth, max_delta_step, right_count, right_output);
    }
  }
}

template <bool USE_SPECIAL, bool USE_MC>
__global__ void FindBestSplitsForLeafKernel_GlobalMemory(
  // input feature information
  const int8_t* is_feature_used_bytree,
  // input task information
  const SplitFindTask* tasks,
  CUDARandom* cuda_randoms,
  const int random_slot_offset,
  const bool use_rand_arg,
  // input leaf information
  const CUDALeafSplitsStruct* leaf_splits,
  // input config parameter values
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  const double lambda_l1,
  const double lambda_l2,
  const double path_smooth,
  const double max_delta_step,
  const double cat_smooth,
  const double cat_l2,
  const int max_cat_threshold,
  const int min_data_per_group,
  const int cat_random_search,
  // output (already offset to this leaf's task region)
  CUDASplitInfo* cuda_best_split_info,
  // global num data in leaf
  const data_size_t global_num_data_in_leaf,
  // CEGB
  const double* cuda_task_cegb_penalty,
  const double* cuda_feature_cegb_lazy_cost,
  const double cegb_tradeoff_times_penalty_split,
  // monotone leaf constraints
  const double leaf_constraint_min,
  const double leaf_constraint_max,
  const double monotone_penalty_factor,
  // buffer
  hist_t* feature_hist_grad_buffer,
  hist_t* feature_hist_hess_buffer,
  hist_t* feature_hist_stat_buffer,
  data_size_t* feature_hist_index_buffer,
  data_size_t* feature_hist_cnt_buffer,
  const uint32_t hist_buffer_stride,
  const uint32_t extra_seed = 0,
  const uint32_t extra_tree_counter = 0,
  const int node_leaf = 0,
  const int pair_split_id = 0,
  const int missing_value_policy = 0,
  const uint32_t missing_imputation_seed = 29,
  const CUDAAdvancedMonotoneBoundsView adv_bounds = CUDAAdvancedMonotoneBoundsView{}) {
  const bool use_rand = USE_SPECIAL && use_rand_arg;
  const unsigned int task_index = blockIdx.x;
  const SplitFindTask* task = tasks + task_index;
  const double sum_gradients = leaf_splits->sum_of_gradients;
  const double sum_hessians = leaf_splits->sum_of_hessians + 2 * kEpsilon;
  const data_size_t num_data = global_num_data_in_leaf;
  const double parent_output = leaf_splits->leaf_value;
  // CPU recomputes the parent's gain from the leaf sums at find time
  // (feature_histogram.hpp gain_shift); the leaf struct's stored gain is the
  // same quantity through GetLeafGainGivenOutput, whose low bits differ -- and
  // a min_gain_shift off by one noise quantum flips split VALIDITY and
  // ranking on plateau gains. Same formula from the same sums, same bits.
  // (The discretized kernels keep the stored gain: the quantized flow has its
  // own shift semantics and no CPU bit-parity contract.)
  const double parent_gain = CUDALeafSplits::GetLeafGainReg<USE_SPECIAL>(
      sum_gradients, sum_hessians, lambda_l1, lambda_l2, path_smooth,
      max_delta_step, num_data, parent_output);
  CUDASplitInfo* out = cuda_best_split_info + task_index;
  const bool use_stateless_rand = use_rand || (cat_random_search > 0 && task->is_categorical);
  CUDARandom local_random;
  if constexpr (USE_SPECIAL) {
    if (use_stateless_rand && threadIdx.x == 0) {
      const uint32_t seed = ExtraTreesPhiloxHash(
        extra_seed, extra_tree_counter, node_leaf, pair_split_id, task_index);
      local_random.SetSeed(static_cast<int>(seed));
    }
  } else {
    (void)extra_seed;
    (void)extra_tree_counter;
    (void)node_leaf;
    (void)pair_split_id;
  }
  CUDARandom* cuda_random = use_stateless_rand ? &local_random :
    ((use_rand || cat_random_search > 0) ?
      (cuda_randoms + task_index * 2 + random_slot_offset) : nullptr);
  if (is_feature_used_bytree[task->inner_feature_index]) {
    const uint32_t hist_offset = task->hist_offset;
    const hist_t* hist_ptr = leaf_splits->hist_in_leaf + hist_offset * 2;
    // The scratch buffers below hold one element per histogram bin and are sized
    // num_total_bin_ (= feature_hist_offsets.back()), so a feature's region begins
    // at its bin offset hist_offset -- NOT hist_offset * 2. The * 2 is correct only
    // for hist_ptr above, whose entries are (grad, hess) pairs. With * 2 the sort and
    // the prefix scans ran off the end of these buffers for any feature with
    // hist_offset >= 1, reading adjacent (stale) memory and producing data-dependent
    // wrong splits.
    // The forward and reverse tasks of one numerical feature share the same
    // hist_offset but run as DIFFERENT BLOCKS of this launch: without a
    // per-direction region they race on the staging buffers, silently
    // corrupting every split decision (any run with a >256-bin feature took
    // this path and trained garbage). Reverse tasks use the second half.
    const uint32_t dir_offset = task->reverse ? hist_buffer_stride : 0;
    hist_t* hist_grad_buffer_ptr = feature_hist_grad_buffer + dir_offset + hist_offset;
    hist_t* hist_hess_buffer_ptr = feature_hist_hess_buffer + dir_offset + hist_offset;
    hist_t* hist_stat_buffer_ptr = feature_hist_stat_buffer + hist_offset;
    data_size_t* hist_index_buffer_ptr = feature_hist_index_buffer + hist_offset;
    data_size_t* hist_cnt_buffer_ptr = feature_hist_cnt_buffer + dir_offset + hist_offset;
    if (task->is_categorical) {
      const CatHistReaderF64 hist_reader{hist_ptr};
      const CUDAAdvancedMonotoneBounds cat_b = USE_MC ?
        GetMonotoneBoundsForThreshold(adv_bounds, task_index, 0u, leaf_constraint_min, leaf_constraint_max) :
        CUDAAdvancedMonotoneBounds{-DBL_MAX, DBL_MAX, -DBL_MAX, DBL_MAX};
      FindBestSplitsForLeafKernelCategoricalInner_GlobalMemory<USE_SPECIAL, CatHistReaderF64, USE_MC>(
        // input feature information
        hist_reader,
        // input task information
        task,
        cuda_random,
        use_rand,
        // input config parameter values
        lambda_l1,
        lambda_l2,
        path_smooth,
        max_delta_step,
        min_data_in_leaf,
        min_sum_hessian_in_leaf,
        min_gain_to_split,
        cat_smooth,
        cat_l2,
        max_cat_threshold,
        min_data_per_group,
        cat_random_search,
        // input parent node information
        parent_gain,
        sum_gradients,
        sum_hessians,
        num_data,
        parent_output,
        /*sum_gradients_hessians_total=*/0,
        // buffer
        hist_grad_buffer_ptr,
        hist_hess_buffer_ptr,
        hist_stat_buffer_ptr,
        hist_index_buffer_ptr,
        hist_cnt_buffer_ptr,
        // output parameters
        out,
        CatMonotoneBounds{cat_b.left_min, cat_b.left_max});
    } else if (USE_SPECIAL && missing_value_policy > 0 && (task->skip_default_bin || task->na_as_missing || task->has_missing)) {
      if (task->reverse) {
        if (threadIdx.x == 0) out->is_valid = false;
      } else {
        const NumHistReaderF32F64 hist_reader{hist_ptr, false};
        FindBestSplitsNumericalLocalImputation<USE_SPECIAL, NumHistReaderF32F64, USE_MC>(
            hist_reader, task, missing_value_policy, missing_imputation_seed, extra_tree_counter, node_leaf,
            use_rand, cuda_random,
            lambda_l1, lambda_l2, path_smooth, max_delta_step, min_data_in_leaf, min_sum_hessian_in_leaf,
            min_gain_to_split, parent_gain, sum_gradients, sum_hessians, num_data, parent_output,
            /*sum_gradients_hessians_total=*/0, leaf_constraint_min, leaf_constraint_max, out,
            adv_bounds, task_index);
      }
    } else {
      if (!task->reverse) {
        FindBestSplitsForLeafKernelInner_GlobalMemory<USE_SPECIAL, false, USE_MC>(
          // input feature information
          hist_ptr,
          // input task information
          task,
          cuda_random,
          use_rand,
          // input config parameter values
          lambda_l1,
          lambda_l2,
          path_smooth,
          max_delta_step,
          min_data_in_leaf,
          min_sum_hessian_in_leaf,
          min_gain_to_split,
          // input parent node information
          parent_gain,
          sum_gradients,
          sum_hessians,
          num_data,
          parent_output,
          // monotone constraint information
          leaf_constraint_min,
          leaf_constraint_max,
          // output parameters
          out,
          // buffer
          hist_grad_buffer_ptr,
          hist_hess_buffer_ptr,
          hist_cnt_buffer_ptr,
          adv_bounds,
          task_index);
      } else {
        FindBestSplitsForLeafKernelInner_GlobalMemory<USE_SPECIAL, true, USE_MC>(
          // input feature information
          hist_ptr,
          // input task information
          task,
          cuda_random,
          use_rand,
          // input config parameter values
          lambda_l1,
          lambda_l2,
          path_smooth,
          max_delta_step,
          min_data_in_leaf,
          min_sum_hessian_in_leaf,
          min_gain_to_split,
          // input parent node information
          parent_gain,
          sum_gradients,
          sum_hessians,
          num_data,
          parent_output,
          // monotone constraint information
          leaf_constraint_min,
          leaf_constraint_max,
          // output parameters
          out,
          // buffer
          hist_grad_buffer_ptr,
          hist_hess_buffer_ptr,
          hist_cnt_buffer_ptr,
          adv_bounds,
          task_index);
      }
    }
    // CEGB: subtract cost penalty (see numerical kernel for rationale).
    __syncthreads();
    if (threadIdx.x == 0 && out->is_valid) {
      double delta = cegb_tradeoff_times_penalty_split * static_cast<double>(num_data);
      if (cuda_task_cegb_penalty != nullptr) {
        delta += cuda_task_cegb_penalty[task_index];
      }
      if (cuda_feature_cegb_lazy_cost != nullptr) {
        delta += cuda_feature_cegb_lazy_cost[task->inner_feature_index];
      }
      out->gain -= delta;
      if constexpr (USE_MC) {
        if (task->monotone_type != 0 && monotone_penalty_factor != 1.0) {
          out->gain *= monotone_penalty_factor;
        }
      }
    }
  } else {
    out->is_valid = false;
  }
}

#define LaunchFindBestSplitsForLeafKernel_PARAMS \
  const CUDALeafSplitsStruct* smaller_leaf_splits, \
  const CUDALeafSplitsStruct* larger_leaf_splits, \
  const int smaller_leaf_index, \
  const int larger_leaf_index, \
  const bool is_smaller_leaf_valid, \
  const bool is_larger_leaf_valid, \
  const data_size_t global_num_data_in_smaller_leaf, \
  const data_size_t global_num_data_in_larger_leaf, \
  const double smaller_leaf_constraint_min, \
  const double smaller_leaf_constraint_max, \
  const double larger_leaf_constraint_min, \
  const double larger_leaf_constraint_max, \
  const double smaller_monotone_penalty_factor, \
  const double larger_monotone_penalty_factor

#define LaunchFindBestSplitsForLeafKernel_ARGS \
  smaller_leaf_splits, \
  larger_leaf_splits, \
  smaller_leaf_index, \
  larger_leaf_index, \
  is_smaller_leaf_valid, \
  is_larger_leaf_valid, \
  global_num_data_in_smaller_leaf, \
  global_num_data_in_larger_leaf, \
  smaller_leaf_constraint_min, \
  smaller_leaf_constraint_max, \
  larger_leaf_constraint_min, \
  larger_leaf_constraint_max, \
  smaller_monotone_penalty_factor, \
  larger_monotone_penalty_factor

#define FindBestSplitsForLeafKernel_ARGS(leaf_splits_arg, out_arg, global_n_arg, rand_slot_arg, use_rand_arg, lazy_cost_arg, cmin_arg, cmax_arg, mpen_arg) \
    cuda_split_find_tasks_.RawData(), \
    cuda_randoms_.RawData(), \
    (rand_slot_arg), \
    (use_rand_arg), \
    (leaf_splits_arg), \
    min_data_in_leaf_, \
    min_sum_hessian_in_leaf_, \
    min_gain_to_split_, \
    lambda_l1_, \
    lambda_l2_, \
    path_smooth_, \
    max_delta_step_, \
    cat_smooth_, \
    cat_l2_, \
    max_cat_threshold_, \
    min_data_per_group_, \
    cat_random_search_, \
    (out_arg), \
    (global_n_arg), \
    cegb_use_ ? cuda_task_cegb_penalty_.RawData() : nullptr, \
    (lazy_cost_arg), \
    cegb_tradeoff_times_penalty_split_, \
    (cmin_arg), \
    (cmax_arg), \
    (mpen_arg)

#define GlobalMemory_Buffer_ARGS \
  cuda_feature_hist_grad_buffer_.RawData(), \
  cuda_feature_hist_hess_buffer_.RawData(), \
  cuda_feature_hist_stat_buffer_.RawData(), \
  cuda_feature_hist_index_buffer_.RawData(), \
  cuda_feature_hist_cnt_buffer_.RawData(), \
  static_cast<uint32_t>(feature_hist_offsets_.empty() ? num_total_bin_ : static_cast<int>(feature_hist_offsets_.back()))

template <bool USE_SPECIAL, typename GAIN_T>
void CUDABestSplitFinder::LaunchFindBestSplitsForLeafKernelInner(LaunchFindBestSplitsForLeafKernel_PARAMS) {
  const bool use_rand = USE_SPECIAL && extra_trees_;
  const int8_t* is_feature_used_by_smaller_node = cuda_is_feature_used_bytree_.RawData();
  const int8_t* is_feature_used_by_larger_node = cuda_is_feature_used_bytree_.RawData();
  if (select_features_by_node_) {
    is_feature_used_by_smaller_node = is_feature_used_by_smaller_node_.RawData();
    is_feature_used_by_larger_node = is_feature_used_by_larger_node_.RawData();
  }
  // Order each leaf's FindBestSplits after the histogram it reads, on its own stream,
  // instead of a device-wide sync: cudaStreamWaitEvent keeps the host from stalling and
  // lets the two leaves run concurrently. BOTH leaves wait on the subtract-done event
  // (recorded after fix + subtract on the constructor's stream): the smaller leaf's
  // histogram is only complete after FixHistogramKernel writes its most-frequent bin,
  // and that runs AFTER the construct-done event is recorded, so waiting on
  // construct_done alone raced with the fix kernel (nondeterministic splits when the
  // per-pair pipelines overlap).
  if (is_smaller_leaf_valid) {
    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(cuda_streams_[0], hist_subtract_done_events_[active_hist_pipeline_], 0));
  }
  if (is_larger_leaf_valid) {
    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(cuda_streams_[1], hist_subtract_done_events_[active_hist_pipeline_], 0));
  }
  CUDASplitInfo* smaller_out = cuda_best_split_info_.RawData();
  CUDASplitInfo* larger_out = cuda_best_split_info_.RawData() + num_tasks_;
  if (!use_global_memory_) {
    const bool cat_prefix_fast = FalcataPlan::Get().warp_find_mixed_cat;
    const int pair_split_id = std::max(smaller_leaf_index, larger_leaf_index);
    if constexpr (std::is_same<GAIN_T, double>::value) {
      if (!use_rand && missing_value_policy_ == 0) {
        const bool use_split_order = has_categorical_feature_ || nonquant_has_mixed_direction_;
        const int num_slots = use_split_order ? nonquant_all_num_order_len_ : nonquant_num_numerical_tasks_;
        const bool has_split_lists = !use_split_order ||
          (cuda_nonquant_all_num_task_indices_.Size() == static_cast<size_t>(nonquant_all_num_order_len_) &&
           (!has_categorical_feature_ ||
            cuda_nonquant_all_cat_task_indices_.Size() == static_cast<size_t>(nonquant_num_cat_tasks_)));
        constexpr int kThreadFindBlockSize = WARPSIZE;
        const int x_blocks = (num_slots + kThreadFindBlockSize - 1) / kThreadFindBlockSize;
        const int64_t active_leaves = static_cast<int64_t>(is_smaller_leaf_valid) +
                                      static_cast<int64_t>(is_larger_leaf_valid);
        const int64_t total_blocks = static_cast<int64_t>(x_blocks) * active_leaves;
        if (!use_monotone_constraints_ && FalcataPlan::Get().find_nonquant_thread &&
            num_slots > 0 && has_split_lists &&
            total_blocks >= static_cast<int64_t>(NonquantThreadMinBlocks())) {
          const int* num_task_indices = use_split_order ?
            cuda_nonquant_all_num_task_indices_.RawDataReadOnly() : nullptr;
          const int* cat_task_indices = has_categorical_feature_ ?
            cuda_nonquant_all_cat_task_indices_.RawDataReadOnly() : nullptr;
          const double* smaller_lazy_cost = cegb_has_lazy_ ? cuda_cegb_lazy_cost_smaller_.RawDataReadOnly() : nullptr;
          const double* larger_lazy_cost = cegb_has_lazy_ ? cuda_cegb_lazy_cost_larger_.RawDataReadOnly() : nullptr;
          if (is_smaller_leaf_valid) {
            FindBestSplitsForLeafThreadKernel<USE_SPECIAL>
              <<<x_blocks, kThreadFindBlockSize, 0, cuda_streams_[0]>>>(
                is_feature_used_by_smaller_node, hist_fp32_, num_slots,
                cuda_split_find_tasks_.RawData(), num_task_indices, smaller_leaf_splits,
                min_data_in_leaf_, min_sum_hessian_in_leaf_, min_gain_to_split_,
                lambda_l1_, lambda_l2_, path_smooth_, max_delta_step_,
                smaller_out, global_num_data_in_smaller_leaf,
                cegb_use_ ? cuda_task_cegb_penalty_.RawData() : nullptr,
                smaller_lazy_cost,
                cegb_tradeoff_times_penalty_split_);
            if (nonquant_num_cat_tasks_ > 0) {
              FindBestSplitsForLeafKernel<USE_SPECIAL, double, false>
                <<<nonquant_num_cat_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[0]>>>(
                  is_feature_used_by_smaller_node, hist_fp32_,
                  FindBestSplitsForLeafKernel_ARGS(smaller_leaf_splits, smaller_out, global_num_data_in_smaller_leaf,
                                                   0, false, smaller_lazy_cost, smaller_leaf_constraint_min, smaller_leaf_constraint_max,
                                                   smaller_monotone_penalty_factor),
                  cat_prefix_fast, cat_task_indices, static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_,
                  smaller_leaf_index, pair_split_id);
            }
          }
          if (is_larger_leaf_valid) {
            FindBestSplitsForLeafThreadKernel<USE_SPECIAL>
              <<<x_blocks, kThreadFindBlockSize, 0, cuda_streams_[1]>>>(
                is_feature_used_by_larger_node, hist_fp32_, num_slots,
                cuda_split_find_tasks_.RawData(), num_task_indices, larger_leaf_splits,
                min_data_in_leaf_, min_sum_hessian_in_leaf_, min_gain_to_split_,
                lambda_l1_, lambda_l2_, path_smooth_, max_delta_step_,
                larger_out, global_num_data_in_larger_leaf,
                cegb_use_ ? cuda_task_cegb_penalty_.RawData() : nullptr,
                larger_lazy_cost,
                cegb_tradeoff_times_penalty_split_);
            if (nonquant_num_cat_tasks_ > 0) {
              FindBestSplitsForLeafKernel<USE_SPECIAL, double, false>
                <<<nonquant_num_cat_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[1]>>>(
                  is_feature_used_by_larger_node, hist_fp32_,
                  FindBestSplitsForLeafKernel_ARGS(larger_leaf_splits, larger_out, global_num_data_in_larger_leaf,
                                                   1, false, larger_lazy_cost, larger_leaf_constraint_min, larger_leaf_constraint_max,
                                                   larger_monotone_penalty_factor),
                  cat_prefix_fast, cat_task_indices, static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_,
                  larger_leaf_index, pair_split_id);
            }
          }
          return;
        }
      }
    }
    const double* smaller_lazy_cost = cegb_has_lazy_ ? cuda_cegb_lazy_cost_smaller_.RawDataReadOnly() : nullptr;
    const double* larger_lazy_cost = cegb_has_lazy_ ? cuda_cegb_lazy_cost_larger_.RawDataReadOnly() : nullptr;
    const CUDAAdvancedMonotoneBoundsView smaller_adv_bounds = GetAdvancedMonotoneBoundsView(0);
    const CUDAAdvancedMonotoneBoundsView larger_adv_bounds = GetAdvancedMonotoneBoundsView(1);
    if (is_smaller_leaf_valid) {
      if constexpr (USE_SPECIAL) {
        if (use_monotone_constraints_) {
          FindBestSplitsForLeafKernel<USE_SPECIAL, GAIN_T, true>
            <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[0]>>>
            (is_feature_used_by_smaller_node, hist_fp32_,
             FindBestSplitsForLeafKernel_ARGS(smaller_leaf_splits, smaller_out, global_num_data_in_smaller_leaf,
                                              0, use_rand, smaller_lazy_cost, smaller_leaf_constraint_min, smaller_leaf_constraint_max,
                                              smaller_monotone_penalty_factor),
             cat_prefix_fast, nullptr, static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_,
             smaller_leaf_index, pair_split_id, missing_value_policy_, static_cast<uint32_t>(missing_imputation_seed_),
             smaller_adv_bounds);
        } else {
          FindBestSplitsForLeafKernel<USE_SPECIAL, GAIN_T, false>
            <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[0]>>>
            (is_feature_used_by_smaller_node, hist_fp32_,
             FindBestSplitsForLeafKernel_ARGS(smaller_leaf_splits, smaller_out, global_num_data_in_smaller_leaf,
                                              0, use_rand, smaller_lazy_cost, smaller_leaf_constraint_min, smaller_leaf_constraint_max,
                                              smaller_monotone_penalty_factor),
             cat_prefix_fast, nullptr, static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_,
             smaller_leaf_index, pair_split_id, missing_value_policy_, static_cast<uint32_t>(missing_imputation_seed_));
        }
      } else {
        CHECK(!use_monotone_constraints_);
        FindBestSplitsForLeafKernel<false, GAIN_T, false>
          <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[0]>>>
          (is_feature_used_by_smaller_node, hist_fp32_,
           FindBestSplitsForLeafKernel_ARGS(smaller_leaf_splits, smaller_out, global_num_data_in_smaller_leaf,
                                            0, use_rand, smaller_lazy_cost, smaller_leaf_constraint_min, smaller_leaf_constraint_max,
                                            smaller_monotone_penalty_factor),
           cat_prefix_fast, nullptr, static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_,
           smaller_leaf_index, pair_split_id, missing_value_policy_, static_cast<uint32_t>(missing_imputation_seed_));
      }
    }
    // No device sync here: the larger-leaf launch below waits on subtract_done_event via
    // its stream, and the smaller/larger leaves write disjoint cuda_best_split_info_ slots.
    if (is_larger_leaf_valid) {
      if constexpr (USE_SPECIAL) {
        if (use_monotone_constraints_) {
          FindBestSplitsForLeafKernel<USE_SPECIAL, GAIN_T, true>
            <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[1]>>>
            (is_feature_used_by_larger_node, hist_fp32_,
             FindBestSplitsForLeafKernel_ARGS(larger_leaf_splits, larger_out, global_num_data_in_larger_leaf,
                                              1, use_rand, larger_lazy_cost, larger_leaf_constraint_min, larger_leaf_constraint_max,
                                              larger_monotone_penalty_factor),
             cat_prefix_fast, nullptr, static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_,
             larger_leaf_index, pair_split_id, missing_value_policy_, static_cast<uint32_t>(missing_imputation_seed_),
             larger_adv_bounds);
        } else {
          FindBestSplitsForLeafKernel<USE_SPECIAL, GAIN_T, false>
            <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[1]>>>
            (is_feature_used_by_larger_node, hist_fp32_,
             FindBestSplitsForLeafKernel_ARGS(larger_leaf_splits, larger_out, global_num_data_in_larger_leaf,
                                              1, use_rand, larger_lazy_cost, larger_leaf_constraint_min, larger_leaf_constraint_max,
                                              larger_monotone_penalty_factor),
             cat_prefix_fast, nullptr, static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_,
             larger_leaf_index, pair_split_id, missing_value_policy_, static_cast<uint32_t>(missing_imputation_seed_));
        }
      } else {
        CHECK(!use_monotone_constraints_);
        FindBestSplitsForLeafKernel<false, GAIN_T, false>
          <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[1]>>>
          (is_feature_used_by_larger_node, hist_fp32_,
           FindBestSplitsForLeafKernel_ARGS(larger_leaf_splits, larger_out, global_num_data_in_larger_leaf,
                                            1, use_rand, larger_lazy_cost, larger_leaf_constraint_min, larger_leaf_constraint_max,
                                            larger_monotone_penalty_factor),
           cat_prefix_fast, nullptr, static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_,
           larger_leaf_index, pair_split_id, missing_value_policy_, static_cast<uint32_t>(missing_imputation_seed_));
      }
    }
  } else {
    // Global-memory path stays fp64 (the dispatcher routes use_global_memory_ to GAIN_T=double),
    // so GlobalMemory kernels are compiled only in the fp64 TUs and never duplicated in fp32 TUs.
    if constexpr (std::is_same<GAIN_T, double>::value) {
      // Global-memory path (large-dataset fallback, not covered by the shared-memory
      // benchmarks): the construct/subtract waits above provide histogram visibility, but
      // keep the device sync because the smaller and larger launches share
      // cuda_feature_hist_grad/hess_buffer_ and must not run concurrently.
      const int pair_split_id = std::max(smaller_leaf_index, larger_leaf_index);
      const double* smaller_lazy_cost = cegb_has_lazy_ ? cuda_cegb_lazy_cost_smaller_.RawDataReadOnly() : nullptr;
      const double* larger_lazy_cost = cegb_has_lazy_ ? cuda_cegb_lazy_cost_larger_.RawDataReadOnly() : nullptr;
      const CUDAAdvancedMonotoneBoundsView smaller_adv_bounds = GetAdvancedMonotoneBoundsView(0);
      const CUDAAdvancedMonotoneBoundsView larger_adv_bounds = GetAdvancedMonotoneBoundsView(1);
      if (is_smaller_leaf_valid) {
        if constexpr (USE_SPECIAL) {
          if (use_monotone_constraints_) {
            FindBestSplitsForLeafKernel_GlobalMemory<USE_SPECIAL, true>
              <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[0]>>>
              (is_feature_used_by_smaller_node,
               FindBestSplitsForLeafKernel_ARGS(smaller_leaf_splits, smaller_out, global_num_data_in_smaller_leaf,
                                                0, use_rand, smaller_lazy_cost, smaller_leaf_constraint_min, smaller_leaf_constraint_max,
                                                smaller_monotone_penalty_factor),
               GlobalMemory_Buffer_ARGS, static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_,
               smaller_leaf_index, pair_split_id, missing_value_policy_, static_cast<uint32_t>(missing_imputation_seed_),
               smaller_adv_bounds);
          } else {
            FindBestSplitsForLeafKernel_GlobalMemory<USE_SPECIAL, false>
              <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[0]>>>
              (is_feature_used_by_smaller_node,
               FindBestSplitsForLeafKernel_ARGS(smaller_leaf_splits, smaller_out, global_num_data_in_smaller_leaf,
                                                0, use_rand, smaller_lazy_cost, smaller_leaf_constraint_min, smaller_leaf_constraint_max,
                                                smaller_monotone_penalty_factor),
               GlobalMemory_Buffer_ARGS, static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_,
               smaller_leaf_index, pair_split_id, missing_value_policy_, static_cast<uint32_t>(missing_imputation_seed_));
          }
        } else {
          CHECK(!use_monotone_constraints_);
          FindBestSplitsForLeafKernel_GlobalMemory<false, false>
            <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[0]>>>
            (is_feature_used_by_smaller_node,
             FindBestSplitsForLeafKernel_ARGS(smaller_leaf_splits, smaller_out, global_num_data_in_smaller_leaf,
                                              0, use_rand, smaller_lazy_cost, smaller_leaf_constraint_min, smaller_leaf_constraint_max,
                                              smaller_monotone_penalty_factor),
             GlobalMemory_Buffer_ARGS, static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_,
             smaller_leaf_index, pair_split_id, missing_value_policy_, static_cast<uint32_t>(missing_imputation_seed_));
        }
      }
      SynchronizeCUDADevice(__FILE__, __LINE__);
      if (is_larger_leaf_valid) {
        if constexpr (USE_SPECIAL) {
          if (use_monotone_constraints_) {
            FindBestSplitsForLeafKernel_GlobalMemory<USE_SPECIAL, true>
              <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[1]>>>
              (is_feature_used_by_larger_node,
               FindBestSplitsForLeafKernel_ARGS(larger_leaf_splits, larger_out, global_num_data_in_larger_leaf,
                                                1, use_rand, larger_lazy_cost, larger_leaf_constraint_min, larger_leaf_constraint_max,
                                                larger_monotone_penalty_factor),
               GlobalMemory_Buffer_ARGS, static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_,
               larger_leaf_index, pair_split_id, missing_value_policy_, static_cast<uint32_t>(missing_imputation_seed_),
               larger_adv_bounds);
          } else {
            FindBestSplitsForLeafKernel_GlobalMemory<USE_SPECIAL, false>
              <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[1]>>>
              (is_feature_used_by_larger_node,
               FindBestSplitsForLeafKernel_ARGS(larger_leaf_splits, larger_out, global_num_data_in_larger_leaf,
                                                1, use_rand, larger_lazy_cost, larger_leaf_constraint_min, larger_leaf_constraint_max,
                                                larger_monotone_penalty_factor),
               GlobalMemory_Buffer_ARGS, static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_,
               larger_leaf_index, pair_split_id, missing_value_policy_, static_cast<uint32_t>(missing_imputation_seed_));
          }
        } else {
          CHECK(!use_monotone_constraints_);
          FindBestSplitsForLeafKernel_GlobalMemory<false, false>
            <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[1]>>>
            (is_feature_used_by_larger_node,
             FindBestSplitsForLeafKernel_ARGS(larger_leaf_splits, larger_out, global_num_data_in_larger_leaf,
                                              1, use_rand, larger_lazy_cost, larger_leaf_constraint_min, larger_leaf_constraint_max,
                                              larger_monotone_penalty_factor),
             GlobalMemory_Buffer_ARGS, static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_,
             larger_leaf_index, pair_split_id, missing_value_policy_, static_cast<uint32_t>(missing_imputation_seed_));
        }
      }
    } else {
      CHECK(!use_global_memory_);
    }
  }
}

template <bool USE_SPECIAL, bool USE_MC>
__global__ void FindBestSplitsDiscretizedForLeafKernel_GlobalMemory(
  // input feature information
  const int8_t* is_feature_used_bytree,
  // input task information
  const SplitFindTask* tasks,
  CUDARandom* cuda_randoms,
  const int random_slot_offset,
  const bool use_rand_arg,
  // input leaf information
  const CUDALeafSplitsStruct* leaf_splits,
  const uint8_t leaf_num_bits_in_histogram_bin,
  // input config parameter values
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  const double lambda_l1,
  const double lambda_l2_in,
  const double path_smooth,
  const double max_delta_step,
  const double cat_smooth,
  const double cat_l2,
  const int max_cat_threshold,
  const int min_data_per_group,
  const int cat_random_search,
  const int max_cat_to_onehot,
  // gradient scale
  const score_t* grad_scale,
  const score_t* hess_scale,
  const double hessian_ridge_quanta,
  // output (already offset to this leaf's task region)
  CUDASplitInfo* cuda_best_split_info,
  // global num data in leaf
  const data_size_t global_num_data_in_leaf,
  // CEGB
  const double* cuda_task_cegb_penalty,
  const double* cuda_feature_cegb_lazy_cost,
  const double cegb_tradeoff_times_penalty_split,
  // monotone leaf constraints
  const double leaf_constraint_min,
  const double leaf_constraint_max,
  const double monotone_penalty_factor,
  const bool /*cat_prefix_fast*/,
  // global staging buffers (for >256-bin categorical sort / prefix scan)
  hist_t* feature_hist_grad_buffer,
  hist_t* feature_hist_hess_buffer,
  hist_t* feature_hist_stat_buffer,
  data_size_t* feature_hist_index_buffer,
  data_size_t* feature_hist_cnt_buffer,
  const uint32_t hist_buffer_stride,
  const uint32_t extra_seed = 0,
  const uint32_t extra_tree_counter = 0,
  const int node_leaf = 0,
  const int pair_split_id = 0,
  const int missing_value_policy = 0,
  const uint32_t missing_imputation_seed = 29,
  const CUDAAdvancedMonotoneBoundsView adv_bounds = CUDAAdvancedMonotoneBoundsView{}) {
  (void)max_cat_to_onehot;
  const bool use_rand = USE_SPECIAL && use_rand_arg;
  const double lambda_l2 = hessian_ridge_quanta > 0.0 ?
    lambda_l2_in + hessian_ridge_quanta * static_cast<double>(*hess_scale) : lambda_l2_in;
  const unsigned int task_index = blockIdx.x;
  const SplitFindTask* task = tasks + task_index;
  const int inner_feature_index = task->inner_feature_index;
  double parent_gain = leaf_splits->gain;
  const int64_t sum_gradients_hessians = leaf_splits->sum_of_gradients_hessians;
  const data_size_t num_data = global_num_data_in_leaf;
  const double parent_output = leaf_splits->leaf_value;
  if constexpr (USE_SPECIAL) {
    if (path_smooth > 0.0 && !task->is_categorical) {
      const double parent_sum_grad = static_cast<double>(
        static_cast<int32_t>((sum_gradients_hessians & 0xffffffff00000000) >> 32)) * (*grad_scale);
      const double parent_sum_hess = static_cast<double>(
        static_cast<int32_t>(sum_gradients_hessians & 0x00000000ffffffff)) * (*hess_scale) + 2 * kEpsilon;
      parent_gain = CUDALeafSplits::GetLeafGainReg<true>(
        parent_sum_grad, parent_sum_hess, lambda_l1, lambda_l2, path_smooth,
        max_delta_step, num_data, parent_output);
    }
  }
  CUDASplitInfo* out = cuda_best_split_info + task_index;
  const bool use_stateless_rand = use_rand || (cat_random_search > 0 && task->is_categorical);
  CUDARandom local_random;
  if constexpr (USE_SPECIAL) {
    if (use_stateless_rand && threadIdx.x == 0) {
      const uint32_t seed = ExtraTreesPhiloxHash(
        extra_seed, extra_tree_counter, node_leaf, pair_split_id, task_index);
      local_random.SetSeed(static_cast<int>(seed));
    }
  } else {
    (void)extra_seed;
    (void)extra_tree_counter;
    (void)node_leaf;
    (void)pair_split_id;
  }
  CUDARandom* cuda_random = use_stateless_rand ? &local_random :
    ((use_rand || cat_random_search > 0) ?
      (cuda_randoms + task_index * 2 + random_slot_offset) : nullptr);
  const bool use_16bit_bin = (leaf_num_bits_in_histogram_bin <= 16);
  if (is_feature_used_bytree[inner_feature_index]) {
    if (task->is_categorical) {
      const uint32_t hist_offset = task->hist_offset;
      const uint32_t dir_offset = task->reverse ? hist_buffer_stride : 0;
      hist_t* hist_grad_buffer_ptr = feature_hist_grad_buffer + dir_offset + hist_offset;
      hist_t* hist_hess_buffer_ptr = feature_hist_hess_buffer + dir_offset + hist_offset;
      hist_t* hist_stat_buffer_ptr = feature_hist_stat_buffer + hist_offset;
      data_size_t* hist_index_buffer_ptr = feature_hist_index_buffer + hist_offset;
      data_size_t* hist_cnt_buffer_ptr = feature_hist_cnt_buffer + dir_offset + hist_offset;
      const double sum_gradients = static_cast<double>(
        static_cast<int32_t>((sum_gradients_hessians & 0xffffffff00000000) >> 32)) * (*grad_scale);
      const double sum_hessians = static_cast<double>(
        static_cast<int32_t>(sum_gradients_hessians & 0x00000000ffffffff)) * (*hess_scale) + 2 * kEpsilon;
      const int8_t* hist_base = reinterpret_cast<const int8_t*>(leaf_splits->hist_in_leaf);
      const CUDAAdvancedMonotoneBounds cat_b = USE_MC ?
        GetMonotoneBoundsForThreshold(adv_bounds, task_index, 0u, leaf_constraint_min, leaf_constraint_max) :
        CUDAAdvancedMonotoneBounds{-DBL_MAX, DBL_MAX, -DBL_MAX, DBL_MAX};
      if (use_16bit_bin) {
        const CatHistReaderQuant16 hist_reader{
          reinterpret_cast<const int32_t*>(hist_base) + task->hist_offset,
          static_cast<double>(*grad_scale), static_cast<double>(*hess_scale)};
        FindBestSplitsForLeafKernelCategoricalInner_GlobalMemory<USE_SPECIAL, CatHistReaderQuant16, USE_MC>(
          hist_reader, task, cuda_random, use_rand,
          lambda_l1, lambda_l2, path_smooth, max_delta_step,
          min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_to_split,
          cat_smooth, cat_l2, max_cat_threshold, min_data_per_group, cat_random_search,
          parent_gain, sum_gradients, sum_hessians, num_data, parent_output,
          sum_gradients_hessians,
          hist_grad_buffer_ptr, hist_hess_buffer_ptr, hist_stat_buffer_ptr,
          hist_index_buffer_ptr, hist_cnt_buffer_ptr,
          out, CatMonotoneBounds{cat_b.left_min, cat_b.left_max});
      } else {
        const CatHistReaderQuant32 hist_reader{
          reinterpret_cast<const int64_t*>(hist_base) + task->hist_offset,
          static_cast<double>(*grad_scale), static_cast<double>(*hess_scale)};
        FindBestSplitsForLeafKernelCategoricalInner_GlobalMemory<USE_SPECIAL, CatHistReaderQuant32, USE_MC>(
          hist_reader, task, cuda_random, use_rand,
          lambda_l1, lambda_l2, path_smooth, max_delta_step,
          min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_to_split,
          cat_smooth, cat_l2, max_cat_threshold, min_data_per_group, cat_random_search,
          parent_gain, sum_gradients, sum_hessians, num_data, parent_output,
          sum_gradients_hessians,
          hist_grad_buffer_ptr, hist_hess_buffer_ptr, hist_stat_buffer_ptr,
          hist_index_buffer_ptr, hist_cnt_buffer_ptr,
          out, CatMonotoneBounds{cat_b.left_min, cat_b.left_max});
      }
    } else if (USE_SPECIAL && missing_value_policy > 0 && (task->skip_default_bin || task->na_as_missing || task->has_missing)) {
      if (task->reverse) {
        if (threadIdx.x == 0) out->is_valid = false;
      } else {
        const double sum_gradients = static_cast<double>(
            static_cast<int32_t>((sum_gradients_hessians & 0xffffffff00000000) >> 32)) * (*grad_scale);
        const double sum_hessians = static_cast<double>(
            static_cast<int32_t>(sum_gradients_hessians & 0x00000000ffffffff)) * (*hess_scale) + 2 * kEpsilon;
        const int8_t* hist_base = reinterpret_cast<const int8_t*>(leaf_splits->hist_in_leaf);
        if (use_16bit_bin) {
          const CatHistReaderQuant16 hist_reader{
              reinterpret_cast<const int32_t*>(hist_base) + task->hist_offset,
              static_cast<double>(*grad_scale), static_cast<double>(*hess_scale)};
          FindBestSplitsNumericalLocalImputation<USE_SPECIAL, CatHistReaderQuant16, USE_MC>(
              hist_reader, task, missing_value_policy, missing_imputation_seed, extra_tree_counter, node_leaf,
              use_rand, cuda_random,
              lambda_l1, lambda_l2, path_smooth, max_delta_step, min_data_in_leaf, min_sum_hessian_in_leaf,
              min_gain_to_split, parent_gain, sum_gradients, sum_hessians, num_data, parent_output,
              sum_gradients_hessians, leaf_constraint_min, leaf_constraint_max, out,
              adv_bounds, task_index);
        } else {
          const CatHistReaderQuant32 hist_reader{
              reinterpret_cast<const int64_t*>(hist_base) + task->hist_offset,
              static_cast<double>(*grad_scale), static_cast<double>(*hess_scale)};
          FindBestSplitsNumericalLocalImputation<USE_SPECIAL, CatHistReaderQuant32, USE_MC>(
              hist_reader, task, missing_value_policy, missing_imputation_seed, extra_tree_counter, node_leaf,
              use_rand, cuda_random,
              lambda_l1, lambda_l2, path_smooth, max_delta_step, min_data_in_leaf, min_sum_hessian_in_leaf,
              min_gain_to_split, parent_gain, sum_gradients, sum_hessians, num_data, parent_output,
              sum_gradients_hessians, leaf_constraint_min, leaf_constraint_max, out,
              adv_bounds, task_index);
        }
      }
    } else {
      if (!task->reverse) {
        if (use_16bit_bin) {
          const int32_t* hist_ptr =
            reinterpret_cast<const int32_t*>(leaf_splits->hist_in_leaf) + task->hist_offset;
          FindBestSplitsDiscretizedForLeafKernelInner<USE_SPECIAL, false, int32_t, int32_t, true, true, double, USE_MC>(
            hist_ptr, task, cuda_random, use_rand,
            lambda_l1, lambda_l2, path_smooth, max_delta_step,
            min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_to_split,
            parent_gain, sum_gradients_hessians, num_data, parent_output,
            *grad_scale, *hess_scale, out,
            leaf_constraint_min, leaf_constraint_max, adv_bounds, task_index);
        } else {
          const int64_t* hist_ptr =
            reinterpret_cast<const int64_t*>(leaf_splits->hist_in_leaf) + task->hist_offset;
          FindBestSplitsDiscretizedForLeafKernelInner<USE_SPECIAL, false, int64_t, int64_t, false, false, double, USE_MC>(
            hist_ptr, task, cuda_random, use_rand,
            lambda_l1, lambda_l2, path_smooth, max_delta_step,
            min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_to_split,
            parent_gain, sum_gradients_hessians, num_data, parent_output,
            *grad_scale, *hess_scale, out,
            leaf_constraint_min, leaf_constraint_max, adv_bounds, task_index);
        }
      } else {
        if (use_16bit_bin) {
          const int32_t* hist_ptr =
            reinterpret_cast<const int32_t*>(leaf_splits->hist_in_leaf) + task->hist_offset;
          FindBestSplitsDiscretizedForLeafKernelInner<USE_SPECIAL, true, int32_t, int32_t, true, true, double, USE_MC>(
            hist_ptr, task, cuda_random, use_rand,
            lambda_l1, lambda_l2, path_smooth, max_delta_step,
            min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_to_split,
            parent_gain, sum_gradients_hessians, num_data, parent_output,
            *grad_scale, *hess_scale, out,
            leaf_constraint_min, leaf_constraint_max, adv_bounds, task_index);
        } else {
          const int64_t* hist_ptr =
            reinterpret_cast<const int64_t*>(leaf_splits->hist_in_leaf) + task->hist_offset;
          FindBestSplitsDiscretizedForLeafKernelInner<USE_SPECIAL, true, int64_t, int64_t, false, false, double, USE_MC>(
            hist_ptr, task, cuda_random, use_rand,
            lambda_l1, lambda_l2, path_smooth, max_delta_step,
            min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_to_split,
            parent_gain, sum_gradients_hessians, num_data, parent_output,
            *grad_scale, *hess_scale, out,
            leaf_constraint_min, leaf_constraint_max, adv_bounds, task_index);
        }
      }
    }
    __syncthreads();
    if (threadIdx.x == 0 && out->is_valid) {
      double delta = cegb_tradeoff_times_penalty_split * static_cast<double>(num_data);
      if (cuda_task_cegb_penalty != nullptr) {
        delta += cuda_task_cegb_penalty[task_index];
      }
      if (cuda_feature_cegb_lazy_cost != nullptr) {
        delta += cuda_feature_cegb_lazy_cost[inner_feature_index];
      }
      out->gain -= delta;
      if constexpr (USE_MC) {
        if (task->monotone_type != 0 && monotone_penalty_factor != 1.0) {
          out->gain *= monotone_penalty_factor;
        }
      }
    }
  } else {
    out->is_valid = false;
  }
}

#define LaunchFindBestSplitsDiscretizedForLeafKernel_PARAMS \
  const CUDALeafSplitsStruct* smaller_leaf_splits, \
  const CUDALeafSplitsStruct* larger_leaf_splits, \
  const int smaller_leaf_index, \
  const int larger_leaf_index, \
  const bool is_smaller_leaf_valid, \
  const bool is_larger_leaf_valid, \
  const score_t* grad_scale, \
  const score_t* hess_scale, \
  const uint8_t smaller_num_bits_in_histogram_bins, \
  const uint8_t larger_num_bits_in_histogram_bins, \
  const data_size_t global_num_data_in_smaller_leaf, \
  const data_size_t global_num_data_in_larger_leaf, \
  const double smaller_leaf_constraint_min, \
  const double smaller_leaf_constraint_max, \
  const double larger_leaf_constraint_min, \
  const double larger_leaf_constraint_max, \
  const double smaller_monotone_penalty_factor, \
  const double larger_monotone_penalty_factor

#define LaunchFindBestSplitsDiscretizedForLeafKernel_ARGS \
  smaller_leaf_splits, \
  larger_leaf_splits, \
  smaller_leaf_index, \
  larger_leaf_index, \
  is_smaller_leaf_valid, \
  is_larger_leaf_valid, \
  grad_scale, \
  hess_scale, \
  smaller_num_bits_in_histogram_bins, \
  larger_num_bits_in_histogram_bins, \
  global_num_data_in_smaller_leaf, \
  global_num_data_in_larger_leaf, \
  smaller_leaf_constraint_min, \
  smaller_leaf_constraint_max, \
  larger_leaf_constraint_min, \
  larger_leaf_constraint_max, \
  smaller_monotone_penalty_factor, \
  larger_monotone_penalty_factor

#define FindBestSplitsDiscretizedForLeafKernel_ARGS(leaf_splits_arg, bits_arg, out_arg, global_n_arg, rand_slot_arg, use_rand_arg, lazy_cost_arg, cmin_arg, cmax_arg, mpen_arg) \
    cuda_split_find_tasks_.RawData(), \
    cuda_randoms_.RawData(), \
    (rand_slot_arg), \
    (use_rand_arg), \
    (leaf_splits_arg), \
    (bits_arg), \
    min_data_in_leaf_, \
    min_sum_hessian_in_leaf_, \
    min_gain_to_split_, \
    lambda_l1_, \
    lambda_l2_, \
    path_smooth_, \
    max_delta_step_, \
    cat_smooth_, \
    cat_l2_, \
    max_cat_threshold_, \
    min_data_per_group_, \
    cat_random_search_, \
    max_cat_to_onehot_, \
    grad_scale, \
    hess_scale, \
    hessian_ridge_quanta_, \
    (out_arg), \
    (global_n_arg), \
    cegb_use_ ? cuda_task_cegb_penalty_.RawData() : nullptr, \
    (lazy_cost_arg), \
    cegb_tradeoff_times_penalty_split_, \
    (cmin_arg), \
    (cmax_arg), \
    (mpen_arg), \
    FalcataPlan::Get().warp_find_mixed_cat

template <bool USE_SPECIAL>
void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLeafKernelInner(LaunchFindBestSplitsDiscretizedForLeafKernel_PARAMS) {
  if (!use_global_memory_ && FalcataFP32GainEnabled()) {
    LaunchFindBestSplitsDiscretizedForLeafKernelInner2<USE_SPECIAL, float>(LaunchFindBestSplitsDiscretizedForLeafKernel_ARGS);
  } else {
    LaunchFindBestSplitsDiscretizedForLeafKernelInner2<USE_SPECIAL, double>(LaunchFindBestSplitsDiscretizedForLeafKernel_ARGS);
  }
}

template <bool USE_SPECIAL, typename GAIN_T>
void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLeafKernelInner2(LaunchFindBestSplitsDiscretizedForLeafKernel_PARAMS) {
  const bool use_rand = USE_SPECIAL && extra_trees_;
  // Per-node feature masks (feature_fraction_bynode < 1 or interaction
  // constraints): the same selection as the non-discretized path. Without
  // select_features_by_node_ both leaves read the per-tree mask, as before.
  const int8_t* is_feature_used_by_smaller_node = cuda_is_feature_used_bytree_.RawData();
  const int8_t* is_feature_used_by_larger_node = cuda_is_feature_used_bytree_.RawData();
  if (select_features_by_node_) {
    is_feature_used_by_smaller_node = is_feature_used_by_smaller_node_.RawData();
    is_feature_used_by_larger_node = is_feature_used_by_larger_node_.RawData();
  }
  CUDASplitInfo* smaller_out = cuda_best_split_info_.RawData();
  CUDASplitInfo* larger_out = cuda_best_split_info_.RawData() + num_tasks_;
  const int pair_split_id = std::max(smaller_leaf_index, larger_leaf_index);
  const double* smaller_lazy_cost = cegb_has_lazy_ ? cuda_cegb_lazy_cost_smaller_.RawDataReadOnly() : nullptr;
  const double* larger_lazy_cost = cegb_has_lazy_ ? cuda_cegb_lazy_cost_larger_.RawDataReadOnly() : nullptr;
  const CUDAAdvancedMonotoneBoundsView smaller_adv_bounds = GetAdvancedMonotoneBoundsView(0);
  const CUDAAdvancedMonotoneBoundsView larger_adv_bounds = GetAdvancedMonotoneBoundsView(1);
  if (!use_global_memory_) {
    // Order each leaf after the histogram it reads via its own stream (see the
    // non-discretized path for the rationale — both leaves wait on subtract_done,
    // which is recorded after the fix kernel completes the smaller histogram);
    // no device sync between the two leaves.
    if (is_smaller_leaf_valid) {
      CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(cuda_streams_[0], hist_subtract_done_events_[active_hist_pipeline_], 0));
      if constexpr (USE_SPECIAL) {
        if (use_monotone_constraints_) {
          FindBestSplitsDiscretizedForLeafKernel<USE_SPECIAL, GAIN_T, true>
            <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[0]>>>
            (is_feature_used_by_smaller_node,
             FindBestSplitsDiscretizedForLeafKernel_ARGS(smaller_leaf_splits, smaller_num_bits_in_histogram_bins,
                                                         smaller_out, global_num_data_in_smaller_leaf, 0, use_rand,
                                                         smaller_lazy_cost, smaller_leaf_constraint_min, smaller_leaf_constraint_max,
                                                         smaller_monotone_penalty_factor),
             static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_, smaller_leaf_index, pair_split_id,
             missing_value_policy_, static_cast<uint32_t>(missing_imputation_seed_), smaller_adv_bounds);
        } else {
          FindBestSplitsDiscretizedForLeafKernel<USE_SPECIAL, GAIN_T, false>
            <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[0]>>>
            (is_feature_used_by_smaller_node,
             FindBestSplitsDiscretizedForLeafKernel_ARGS(smaller_leaf_splits, smaller_num_bits_in_histogram_bins,
                                                         smaller_out, global_num_data_in_smaller_leaf, 0, use_rand,
                                                         smaller_lazy_cost, smaller_leaf_constraint_min, smaller_leaf_constraint_max,
                                                         smaller_monotone_penalty_factor),
             static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_, smaller_leaf_index, pair_split_id,
             missing_value_policy_, static_cast<uint32_t>(missing_imputation_seed_));
        }
      } else {
        CHECK(!use_monotone_constraints_);
        FindBestSplitsDiscretizedForLeafKernel<false, GAIN_T, false>
          <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[0]>>>
          (is_feature_used_by_smaller_node,
           FindBestSplitsDiscretizedForLeafKernel_ARGS(smaller_leaf_splits, smaller_num_bits_in_histogram_bins,
                                                       smaller_out, global_num_data_in_smaller_leaf, 0, use_rand,
                                                       smaller_lazy_cost, smaller_leaf_constraint_min, smaller_leaf_constraint_max,
                                                       smaller_monotone_penalty_factor),
           static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_, smaller_leaf_index, pair_split_id,
           missing_value_policy_, static_cast<uint32_t>(missing_imputation_seed_));
      }
    }
    if (is_larger_leaf_valid) {
      CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(cuda_streams_[1], hist_subtract_done_events_[active_hist_pipeline_], 0));
      if constexpr (USE_SPECIAL) {
        if (use_monotone_constraints_) {
          FindBestSplitsDiscretizedForLeafKernel<USE_SPECIAL, GAIN_T, true>
            <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[1]>>>
            (is_feature_used_by_larger_node,
             FindBestSplitsDiscretizedForLeafKernel_ARGS(larger_leaf_splits, larger_num_bits_in_histogram_bins,
                                                         larger_out, global_num_data_in_larger_leaf, 1, use_rand,
                                                         larger_lazy_cost, larger_leaf_constraint_min, larger_leaf_constraint_max,
                                                         larger_monotone_penalty_factor),
             static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_, larger_leaf_index, pair_split_id,
             missing_value_policy_, static_cast<uint32_t>(missing_imputation_seed_), larger_adv_bounds);
        } else {
          FindBestSplitsDiscretizedForLeafKernel<USE_SPECIAL, GAIN_T, false>
            <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[1]>>>
            (is_feature_used_by_larger_node,
             FindBestSplitsDiscretizedForLeafKernel_ARGS(larger_leaf_splits, larger_num_bits_in_histogram_bins,
                                                         larger_out, global_num_data_in_larger_leaf, 1, use_rand,
                                                         larger_lazy_cost, larger_leaf_constraint_min, larger_leaf_constraint_max,
                                                         larger_monotone_penalty_factor),
             static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_, larger_leaf_index, pair_split_id,
             missing_value_policy_, static_cast<uint32_t>(missing_imputation_seed_));
        }
      } else {
        CHECK(!use_monotone_constraints_);
        FindBestSplitsDiscretizedForLeafKernel<false, GAIN_T, false>
          <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[1]>>>
          (is_feature_used_by_larger_node,
           FindBestSplitsDiscretizedForLeafKernel_ARGS(larger_leaf_splits, larger_num_bits_in_histogram_bins,
                                                       larger_out, global_num_data_in_larger_leaf, 1, use_rand,
                                                       larger_lazy_cost, larger_leaf_constraint_min, larger_leaf_constraint_max,
                                                       larger_monotone_penalty_factor),
           static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_, larger_leaf_index, pair_split_id,
           missing_value_policy_, static_cast<uint32_t>(missing_imputation_seed_));
      }
    }
  } else {
    if constexpr (std::is_same<GAIN_T, double>::value) {
      // Global-memory staging buffers are shared between smaller and larger launches, so serialize them.
      if (is_smaller_leaf_valid) {
        CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(cuda_streams_[0], hist_subtract_done_events_[active_hist_pipeline_], 0));
        if constexpr (USE_SPECIAL) {
          if (use_monotone_constraints_) {
            FindBestSplitsDiscretizedForLeafKernel_GlobalMemory<USE_SPECIAL, true>
              <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[0]>>>
              (is_feature_used_by_smaller_node,
               FindBestSplitsDiscretizedForLeafKernel_ARGS(smaller_leaf_splits, smaller_num_bits_in_histogram_bins,
                                                           smaller_out, global_num_data_in_smaller_leaf, 0, use_rand,
                                                           smaller_lazy_cost, smaller_leaf_constraint_min, smaller_leaf_constraint_max,
                                                           smaller_monotone_penalty_factor),
               GlobalMemory_Buffer_ARGS, static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_,
               smaller_leaf_index, pair_split_id, missing_value_policy_, static_cast<uint32_t>(missing_imputation_seed_),
               smaller_adv_bounds);
          } else {
            FindBestSplitsDiscretizedForLeafKernel_GlobalMemory<USE_SPECIAL, false>
              <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[0]>>>
              (is_feature_used_by_smaller_node,
               FindBestSplitsDiscretizedForLeafKernel_ARGS(smaller_leaf_splits, smaller_num_bits_in_histogram_bins,
                                                           smaller_out, global_num_data_in_smaller_leaf, 0, use_rand,
                                                           smaller_lazy_cost, smaller_leaf_constraint_min, smaller_leaf_constraint_max,
                                                           smaller_monotone_penalty_factor),
               GlobalMemory_Buffer_ARGS, static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_,
               smaller_leaf_index, pair_split_id, missing_value_policy_, static_cast<uint32_t>(missing_imputation_seed_));
          }
        } else {
          CHECK(!use_monotone_constraints_);
          FindBestSplitsDiscretizedForLeafKernel_GlobalMemory<false, false>
            <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[0]>>>
            (is_feature_used_by_smaller_node,
             FindBestSplitsDiscretizedForLeafKernel_ARGS(smaller_leaf_splits, smaller_num_bits_in_histogram_bins,
                                                         smaller_out, global_num_data_in_smaller_leaf, 0, use_rand,
                                                         smaller_lazy_cost, smaller_leaf_constraint_min, smaller_leaf_constraint_max,
                                                         smaller_monotone_penalty_factor),
             GlobalMemory_Buffer_ARGS, static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_,
             smaller_leaf_index, pair_split_id, missing_value_policy_, static_cast<uint32_t>(missing_imputation_seed_));
        }
      }
      SynchronizeCUDADevice(__FILE__, __LINE__);
      if (is_larger_leaf_valid) {
        CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(cuda_streams_[1], hist_subtract_done_events_[active_hist_pipeline_], 0));
        if constexpr (USE_SPECIAL) {
          if (use_monotone_constraints_) {
            FindBestSplitsDiscretizedForLeafKernel_GlobalMemory<USE_SPECIAL, true>
              <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[1]>>>
              (is_feature_used_by_larger_node,
               FindBestSplitsDiscretizedForLeafKernel_ARGS(larger_leaf_splits, larger_num_bits_in_histogram_bins,
                                                           larger_out, global_num_data_in_larger_leaf, 1, use_rand,
                                                           larger_lazy_cost, larger_leaf_constraint_min, larger_leaf_constraint_max,
                                                           larger_monotone_penalty_factor),
               GlobalMemory_Buffer_ARGS, static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_,
               larger_leaf_index, pair_split_id, missing_value_policy_, static_cast<uint32_t>(missing_imputation_seed_),
               larger_adv_bounds);
          } else {
            FindBestSplitsDiscretizedForLeafKernel_GlobalMemory<USE_SPECIAL, false>
              <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[1]>>>
              (is_feature_used_by_larger_node,
               FindBestSplitsDiscretizedForLeafKernel_ARGS(larger_leaf_splits, larger_num_bits_in_histogram_bins,
                                                           larger_out, global_num_data_in_larger_leaf, 1, use_rand,
                                                           larger_lazy_cost, larger_leaf_constraint_min, larger_leaf_constraint_max,
                                                           larger_monotone_penalty_factor),
               GlobalMemory_Buffer_ARGS, static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_,
               larger_leaf_index, pair_split_id, missing_value_policy_, static_cast<uint32_t>(missing_imputation_seed_));
          }
        } else {
          CHECK(!use_monotone_constraints_);
          FindBestSplitsDiscretizedForLeafKernel_GlobalMemory<false, false>
            <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[1]>>>
            (is_feature_used_by_larger_node,
             FindBestSplitsDiscretizedForLeafKernel_ARGS(larger_leaf_splits, larger_num_bits_in_histogram_bins,
                                                         larger_out, global_num_data_in_larger_leaf, 1, use_rand,
                                                         larger_lazy_cost, larger_leaf_constraint_min, larger_leaf_constraint_max,
                                                         larger_monotone_penalty_factor),
             GlobalMemory_Buffer_ARGS, static_cast<uint32_t>(extra_seed_), active_extra_tree_counter_,
             larger_leaf_index, pair_split_id, missing_value_policy_, static_cast<uint32_t>(missing_imputation_seed_));
        }
      }
    } else {
      CHECK(!use_global_memory_);
    }
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_TREELEARNER_CUDA_CUDA_BEST_SPLIT_FINDER_KERNELS_CUH_
