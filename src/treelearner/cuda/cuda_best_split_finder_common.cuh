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
#include "cuda_round_int.cuh"

#include <cfloat>
#include <cstdint>

namespace Falcata {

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
// Strip the 2 * kEpsilon padding added to sum_hessians only when it was not absorbed by
// IEEE-754 rounding (so exact powers of 2 >= 32 do not drop 1 ULP).
__device__ __forceinline__ double CUDAUnpadParentHessian(const double padded_sum_hessians) {
  return ((padded_sum_hessians + 2.0 * kEpsilon) != padded_sum_hessians)
             ? (padded_sum_hessians - 2.0 * kEpsilon)
             : padded_sum_hessians;
}

// Denominator for round-once split count estimation: keep the 2 * kEpsilon floor when the
// true parent Hessian is <= kEpsilon, otherwise use the unpadded parent Hessian.
__device__ __forceinline__ double CUDACountDenominator(const double padded_sum_hessians) {
  return (padded_sum_hessians > 3.0 * kEpsilon) ? CUDAUnpadParentHessian(padded_sum_hessians)
                                                : padded_sum_hessians;
}

// The same for the vector-leaf scans, whose CPU version has the parent Hessian without the padding.
__device__ __forceinline__ double CUDAVectorCountDenominator(const double parent_hessian) {
  return (parent_hessian > kEpsilon) ? parent_hessian : (parent_hessian + 2.0 * kEpsilon);
}

// Preconditions, each matching the CPU scan exactly:
//  * `sum_left_hessian_prefix` holds `raw_prefix + kEpsilon` for each threshold,
//    matching CPU's `sum_left_hessian = sum_left_hessian_raw + kEpsilon`.
//  * Both CPU and CUDA compute `left_count` by rounding the cumulative unseeded
//    raw hessian once (`RoundInt(raw_prefix * cnt_factor)`).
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

// Stateless Philox-style 4x32-10 draw for extra_trees threshold selection across level-batched, warp, and per-pair kernels.
// Keyed purely on (extra_seed, tree_id, node_leaf, pair_split_id, task_index):
// - (node_leaf, pair_split_id) is globally unique for every leaf creation in a tree even though left children reuse
//   their parent's leaf_index (pair_split_id = max(smaller_leaf_index, larger_leaf_index) is the split's fresh leaf ID).
// - Thread-order independent, zero mutable shared RNG state, CUDA-graph capture safe, deterministic across streams.
__device__ __forceinline__ uint32_t ExtraTreesPhiloxHash(
    const uint32_t extra_seed,
    const uint32_t tree_id,
    const int node_leaf,
    const int pair_split_id,
    const uint32_t task_index) {
  uint32_t c0 = static_cast<uint32_t>(node_leaf);
  uint32_t c1 = task_index;
  uint32_t c2 = tree_id;
  uint32_t c3 = static_cast<uint32_t>(pair_split_id) ^ 0x9E3779B9u;
  uint32_t k0 = extra_seed ^ 0xA511E9B3u;
  uint32_t k1 = (extra_seed * 2654435761u) ^ 0x63D83595u;
  constexpr uint32_t kM0 = 0xD2511F53u;
  constexpr uint32_t kM1 = 0xCD9E8D57u;
  constexpr uint32_t kW0 = 0x9E3779B9u;
  constexpr uint32_t kW1 = 0xBB67AE85u;
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    const uint64_t p0 = static_cast<uint64_t>(kM0) * c0;
    const uint64_t p1 = static_cast<uint64_t>(kM1) * c2;
    const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
    const uint32_t lo0 = static_cast<uint32_t>(p0);
    const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
    const uint32_t lo1 = static_cast<uint32_t>(p1);
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
    k0 += kW0;
    k1 += kW1;
  }
  return c0;
}

__device__ __forceinline__ int ExtraTreesDrawThreshold(
    const uint32_t extra_seed,
    const uint32_t tree_id,
    const int node_leaf,
    const int pair_split_id,
    const uint32_t task_index,
    const uint32_t num_bin) {
  if (num_bin <= 2u) {
    return 0;
  }
  const uint32_t span = num_bin - 2u;
  // Match CUDARandom::NextInt(0, num_bin - 2) when seeded with ExtraTreesPhiloxHash so warp and block level finders
  // draw the exact same threshold bit-for-bit (preserving warp_find_mixed_cat:on == warp_find_mixed_cat:off).
  const uint32_t seed = ExtraTreesPhiloxHash(extra_seed, tree_id, node_leaf, pair_split_id, task_index);
  const uint32_t draw = (214013u * seed + 2531011u) & 0x7FFFFFFFu;
  return static_cast<int>(draw % span);
}

// Map an extra_trees drawn threshold into the warp finder's scan position `t` (0xfffffffeu = out-of-range/no-match;
// caller uses 0xffffffffu = disabled / exhaustive search).
__device__ __forceinline__ uint32_t ExtraTreesWarpTargetT(
    const uint32_t extra_seed,
    const uint32_t tree_id,
    const int node_leaf,
    const int pair_split_id,
    const uint32_t task_index,
    const SplitFindTask* task) {
  constexpr uint32_t kNoMatch = 0xfffffffeu;
  const int rt = ExtraTreesDrawThreshold(extra_seed, tree_id, node_leaf, pair_split_id, task_index, task->num_bin);
  if (task->reverse) {
    if (task->num_bin < 2u || static_cast<uint32_t>(rt) > task->num_bin - 2u) {
      return kNoMatch;
    }
    return task->num_bin - 2u - static_cast<uint32_t>(rt);
  }
  const uint32_t shift = (task->na_as_missing && task->mfb_offset == 1) ? 1u : 0u;
  const uint32_t eff_offset = (shift != 0u) ? 0u : static_cast<uint32_t>(task->mfb_offset);
  if (static_cast<uint32_t>(rt) < eff_offset) {
    return kNoMatch;
  }
  return static_cast<uint32_t>(rt) - eff_offset;
}

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_TREELEARNER_CUDA_CUDA_BEST_SPLIT_FINDER_COMMON_CUH_
