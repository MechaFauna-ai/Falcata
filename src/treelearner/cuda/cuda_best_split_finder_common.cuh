/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
// Lightweight shared device helpers (rounding, tie-break, gain reductions) used across
// the split-finder TUs without pulling in the full 3,600-line block/leaf kernel header.
#ifndef FALCATA_TREELEARNER_CUDA_CUDA_BEST_SPLIT_FINDER_COMMON_CUH_
#define FALCATA_TREELEARNER_CUDA_CUDA_BEST_SPLIT_FINDER_COMMON_CUH_

#ifdef USE_CUDA

#include "cuda_best_split_finder.hpp"

#include <Falcata/cuda/cuda_rocm_interop.h>

#include <cfloat>
#include <cstdint>

namespace Falcata {

// Match CPU's Common::RoundInt(x) = static_cast<int>(x + 0.5f) (round half up) for
// the histogram-count estimate count = round(hessian * cnt_factor). CUDA previously
// used __double2int_rn (round half to even), which disagrees with CPU at exact .5
// ties (e.g. 2.5 -> CPU 3, __double2int_rn 2), flipping per-leaf counts and
// min_data_in_leaf / cat_smooth validity for non-constant-hessian objectives and
// causing CPU/CUDA split divergence. (L2 is unaffected: cnt_factor == 1 so the
// product is an exact integer.)
//
// Negative values round half away from zero like Common::RoundInt (https://github.com/MechaFauna-ai/Falcata/pull/322):
// x + 0.5 truncated toward zero gave -2.5 -> -2 and -0.75 -> 0 where the CPU gives -3 and -1, so a negative hessian
// sum (custom objectives) estimated different counts on the two devices. The device float-to-int conversion saturates
// out-of-range values as the CPU version does explicitly; NaN gives 0 on both (the double conversion would give
// INT_MIN). Non-negative values are unchanged. Sign and NaN go through bit operations (copysign, an integer test of
// the bits) rather than floating compares: this runs on every scan position of the fp64-bound find kernels.
__device__ __forceinline__ int CUDARoundInt(double x) {
  if ((__double_as_longlong(x) & 0x7fffffffffffffffLL) > 0x7ff0000000000000LL) {
    return 0;
  }
  return static_cast<int>(x + copysign(0.5, x));
}

__device__ __forceinline__ int CUDARoundInt(float x) {
  if ((__float_as_int(x) & 0x7fffffff) > 0x7f800000) {
    return 0;
  }
  return static_cast<int>(x + copysignf(0.5f, x));
}

// Definition of CPU's sequential categorical-threshold acceptance rule. The
// reference implementation is FeatureHistogram::FindBestThresholdCategoricalInner
// in src/treelearner/feature_histogram.cpp; this replays it for a single
// threshold index `i` and returns whether CPU would evaluate a split there.
//
// Rule. Categories are sorted by their gradient/hessian ratio and scanned in
// that fixed order. Groups form *sequentially* over the scan: a running counter
// accumulates category counts, a threshold is a candidate iff its accumulated
// group has reached `min_data_per_group`, and the counter resets to zero at
// every accepted candidate. Acceptance therefore depends on which earlier
// thresholds were accepted, so it cannot be expressed as an independent
// per-thread predicate -- hence the O(i) replay (i < max_cat_threshold, default
// 32, so this is cheaper than materialising a mask in shared memory).
//
// This rule *is* the specification: min_data_per_group has no external canon
// (the sorted-category scan is Fisher-1958-canonical, but the per-group minimum
// is Falcata's own regularization heuristic), so the CPU routine above is the
// reference, not merely "whatever CPU happens to do". The previous CUDA
// approximation `left_count >= min_data_per_group && right_count >=
// min_data_per_group` is a different rule and picked a different categorical
// split than CPU whenever min_data_per_group landed near the per-category counts.
//
// Preconditions, each matching the CPU scan exactly:
//  * `sum_left_hessian_prefix` is the inclusive prefix sum of the sorted
//    per-category hessians with kEpsilon folded into element 0 -- CPU starts
//    `sum_left_hessian = kEpsilon`. Both call sites satisfy this by construction:
//    they add kEpsilon to the first entry before the prefix scan and hand this
//    routine the very same prefix buffer the gain computation reads.
//  * Residual count-rounding caveat: CPU accumulates left_count as the sum of
//    per-category roundings (`left_count += RoundInt(hess * cnt_factor)`), while
//    here -- as everywhere else in the CUDA finder -- left_count is the rounding
//    of the summed hessian (`RoundInt(sum_left_hessian * cnt_factor)`). The two
//    agree for unit-hessian objectives and can differ by a category otherwise.
//    This is pre-existing CUDA behaviour, not introduced by the group check.
template <typename PREFIX_PTR_T>
__device__ __forceinline__ bool SequentialCategoricalGroupAccepted(
  const PREFIX_PTR_T sum_left_hessian_prefix,
  const data_size_t* left_count_prefix,
  const int i,
  const int num_thresholds,
  const data_size_t num_data,
  const double sum_hessians,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const int min_data_per_group) {
  data_size_t last_accepted_left_count = 0;
  for (int j = 0; j < num_thresholds; ++j) {
    const double sum_left_hessian = sum_left_hessian_prefix[j];
    const data_size_t left_count = left_count_prefix[j];
    // CPU: `continue` -- the group counter keeps accumulating across skipped
    // thresholds, which the left_count difference below accounts for.
    if (left_count < min_data_in_leaf || sum_left_hessian < min_sum_hessian_in_leaf) {
      continue;
    }
    const data_size_t right_count = num_data - left_count;
    // CPU: `break` -- every threshold from here on is rejected, including i.
    if (right_count < min_data_in_leaf || right_count < min_data_per_group) {
      return false;
    }
    const double sum_right_hessian = sum_hessians - sum_left_hessian;
    if (sum_right_hessian < min_sum_hessian_in_leaf) {
      return false;
    }
    // CPU: cnt_cur_group == left_count - (left_count at last accepted threshold).
    if (left_count - last_accepted_left_count < min_data_per_group) {
      continue;
    }
    last_accepted_left_count = left_count;
    if (j == i) {
      return true;
    }
  }
  return false;
}

// Per-type machine epsilon used to size the gain-tie tolerance. Spelled out as
// device-safe constants (rather than std::numeric_limits, which is awkward in
// device code) so the reductions can run in either fp64 (default) or fp32
// (FALCATA_FP32_GAIN) gain arithmetic.
template <typename GAIN_T>
__device__ __forceinline__ constexpr GAIN_T GainTieEpsilon();
template <>
__device__ __forceinline__ constexpr double GainTieEpsilon<double>() { return 2.2204460492503131e-16; }
template <>
__device__ __forceinline__ constexpr float GainTieEpsilon<float>() { return 1.19209290e-07f; }

// Gain-tie handling in the best-split reductions: ties break to the lower
// thread index, which corresponds to the lower bin index (for REVERSE tasks,
// lower thread index is earlier in CPU's reverse scan) -- matching CPU's
// "first candidate in scan order wins" on a strict-'>' scan.
//
// In fp64 gain arithmetic the tie test is EXACT equality: the deterministic
// constructs make both devices' histogram sums bit-equal, so equal candidates
// produce bit-equal gains and (gain desc, index asc) is a TOTAL ORDER -- the
// tree reduction is pairing-independent and lands on the same candidate CPU's
// sequential scan does. A tolerance band here would break transitivity: a
// chain of near-ties spanning more than one band lets a higher-index
// candidate win without ever comparing against the true (lower-index) winner
// -- observed as the #308-class plateau divergence, where a 2^-42 noise-gain
// tie went to feature 2 while CPU took feature 0.
//
// Under FALCATA_FP32_GAIN the gains themselves are float-noisy, so exact
// equality would degenerate to "never ties" and re-expose the plateau bug;
// the fp32 specialization keeps a ~5000-epsilon band (~6e-4 relative) --
// non-transitive in theory, but fp32 gain mode holds no bit-parity contract.
//
// The same helper flows through ReduceBestGain (warp + block reductions) into
// every path -- the classic per-leaf kernels, the batched level kernels, the
// graph-captured level bodies, and the cross-task SyncBestSplitForLeaf/Level
// reductions -- so one definition fixes all of them. In the cross-task reduction
// "lower thread index" is the lower TASK index; tasks are built feature-major /
// direction-minor (InitCUDAFeatureMetaInfo), so a cross-feature plateau
// tie-breaks to the lower feature index, matching the order CPU scans features.
template <typename GAIN_T>
__device__ __forceinline__ constexpr GAIN_T GainTieRelTol();
template <>
__device__ __forceinline__ constexpr double GainTieRelTol<double>() { return 0.0; }
template <>
__device__ __forceinline__ constexpr float GainTieRelTol<float>() {
  return 5.0e3f * GainTieEpsilon<float>();
}

template <typename GAIN_T>
__device__ __forceinline__ bool OtherIsBetterWithTieBreak(
    GAIN_T other_gain, GAIN_T gain, uint32_t other_thread_index, uint32_t thread_index) {
  const GAIN_T tol = fmax(fabs(gain), fabs(other_gain)) * GainTieRelTol<GAIN_T>();
  if (other_gain > gain + tol) {
    return true;
  }
  if (fabs(other_gain - gain) <= tol && other_thread_index < thread_index) {
    return true;
  }
  return false;
}

template <typename GAIN_T>
__device__ void ReduceBestGainWarp(GAIN_T gain, bool found, uint32_t thread_index, GAIN_T* out_gain, bool* out_found, uint32_t* out_thread_index) {
  const uint32_t mask = 0xffffffff;
  const uint32_t warpLane = threadIdx.x % warpSize;
  for (uint32_t offset = warpSize / 2; offset > 0; offset >>= 1) {
    const bool other_found = __shfl_down_sync(mask, found, offset);
    const GAIN_T other_gain = __shfl_down_sync(mask, gain, offset);
    const uint32_t other_thread_index = __shfl_down_sync(mask, thread_index, offset);
    const bool other_better = OtherIsBetterWithTieBreak(other_gain, gain, other_thread_index, thread_index);
    if ((other_found && found && other_better) || (!found && other_found)) {
      found = other_found;
      gain = other_gain;
      thread_index = other_thread_index;
    }
  }
  if (warpLane == 0) {
    *out_gain = gain;
    *out_found = found;
    *out_thread_index = thread_index;
  }
}

template <typename GAIN_T>
__device__ uint32_t ReduceBestGainBlock(GAIN_T gain, bool found, uint32_t thread_index) {
  const uint32_t mask = 0xffffffff;
  for (uint32_t offset = warpSize / 2; offset > 0; offset >>= 1) {
    const bool other_found = __shfl_down_sync(mask, found, offset);
    const GAIN_T other_gain = __shfl_down_sync(mask, gain, offset);
    const uint32_t other_thread_index = __shfl_down_sync(mask, thread_index, offset);
    const bool other_better = OtherIsBetterWithTieBreak(other_gain, gain, other_thread_index, thread_index);
    if ((other_found && found && other_better) || (!found && other_found)) {
      found = other_found;
      gain = other_gain;
      thread_index = other_thread_index;
    }
  }
  return thread_index;
}

template <typename GAIN_T>
__device__ uint32_t ReduceBestGain(GAIN_T gain, bool found, uint32_t thread_index,
    GAIN_T* shared_gain_buffer, bool* shared_found_buffer, uint32_t* shared_thread_index_buffer) {
  const uint32_t warpID = threadIdx.x / warpSize;
  const uint32_t warpLane = threadIdx.x % warpSize;
  const uint32_t num_warp = blockDim.x / warpSize;
  ReduceBestGainWarp(gain, found, thread_index, shared_gain_buffer + warpID, shared_found_buffer + warpID, shared_thread_index_buffer + warpID);
  __syncthreads();
  if (warpID == 0) {
    gain = warpLane < num_warp ? shared_gain_buffer[warpLane] : static_cast<GAIN_T>(kMinScore);
    found = warpLane < num_warp ? shared_found_buffer[warpLane] : false;
    thread_index = warpLane < num_warp ? shared_thread_index_buffer[warpLane] : 0;
    thread_index = ReduceBestGainBlock(gain, found, thread_index);
  }
  return thread_index;
}

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_TREELEARNER_CUDA_CUDA_BEST_SPLIT_FINDER_COMMON_CUH_
