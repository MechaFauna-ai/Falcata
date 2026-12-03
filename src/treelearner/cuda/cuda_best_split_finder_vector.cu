/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_best_split_finder.hpp"
#include "cuda_best_split_finder_common.cuh"
// the vector-leaf FP32 pruning (#731) shares kSplitGainCutMargin, BlockMaxF32 and ReduceBestThresholdGain with
// the scalar finders
#include "cuda_best_split_finder_kernels.cuh"

#include <Falcata/cuda/cuda_algorithms.hpp>
#include <Falcata/cuda/cuda_rocm_interop.h>

#include <algorithm>
#include <cfloat>
#include <type_traits>

namespace Falcata {

// ---- vector-leaf (multi-target) per-pair find -------------------------------
//
// One block per task, one leaf role per launch (mirroring the scalar
// FindBestSplitsForLeafKernel). The leaf is described by num_targets contiguous
// CUDALeafSplitsStructs: plane t carries the target-t gradient sums and the
// target-t histogram plane pointer; the hessian stream (and the row counts
// derived from it) is plane 0's, shared by every target. Split gain is the sum
// of the per-target gains, all arithmetic fp64 with the scalar kernel's exact
// CPU-order prefix folds, so a duplicated-target problem reproduces the scalar
// scan's candidate ranking. Supported task shapes are numerical only, with
// L1 / path smoothing / max_delta_step / extra_trees / monotone constraints /
// CEGB all gated off by the tree learner. The winner records target-0 values in
// the scalar fields (leaf_value_ mirrors target 0 everywhere in vector mode)
// and every target's child sums/outputs in the slot's vector payload.

/*! \brief hard cap on vector-leaf targets.
 *
 *  Three constraints bind kMaxVectorTargets on CUDA:
 *  1. The fp64 block kernel's (T+1)-row dynamic shared prefix buffer is
 *     (T+1) * 257 * 8B (~34.9KB at T=16), plus up to ~4.6KB static shared for
 *     categorical sorting, fitting within the default 48KB per-block limit.
 *  2. The 1-warp-per-task narrow fp64 kernel (PPL=2, 4 warps/block) uses
 *     4 * (T+1) * 65 * 8B (~35.4KB at T=16), and the 1-warp-per-task quantized
 *     kernel (PPL=8, 2 warps/block for T>8) uses 2 * (T+1) * 257 * 4B (~35.0KB
 *     at T=16) to cache per-target integer prefixes in shared memory for
 *     zero-replay winner write-out and survivor evaluation.
 *  3. Warp-level folds, parallel-across-targets survivor evaluation, and
 *     parallel winner payload write-out map streams 0..T onto lanes of a single
 *     32-thread warp, requiring T + 1 <= 32. */
static constexpr int kMaxVectorTargets = 16;
static_assert(kMaxVectorTargets + 1 <= 32,
              "vector-leaf warp kernels require T + 1 <= 32 lanes per warp");
static_assert(2 * (kMaxVectorTargets + 1) * (32 * 8 + 1) * sizeof(int32_t) <= 40 * 1024,
              "quantized vector warp kernel dynamic shared memory must fit within default 48KB limit");
static_assert(4 * (kMaxVectorTargets + 1) * (32 * 2 + 1) * sizeof(double) <= 40 * 1024,
              "non-quantized narrow vector warp kernel dynamic shared memory must fit within default 48KB limit");
// Row stride for the fp64 dynamic shared prefix buffer: +1 double pads each
// row by 2 banks (8B) so warp-0 parallel row scans over rows 0..T avoid
// 32-way shared-memory bank conflicts.
static constexpr unsigned int kVecPrefixStride = NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER + 1;

// Normal-range guard for exact IEEE-754 RN shared-denominator division:
// 2^-400 .. 2^400 keeps inv_d, q0, r0, and r0 * inv_d strictly normal with no
// overflow or subnormal underflow.
static constexpr double kVecDivMinSafe = 3.87259191484931827e-121;
static constexpr double kVecDivMaxSafe = 2.58224987808690859e+120;

// Exact IEEE-754 round-to-nearest-even quotient a / d using a precomputed
// reciprocal inv_d = __ddiv_rn(1.0, d) (Markstein 2000, Theorem 5.2):
// for normal finite d, a in [2^-400, 2^400], the first refinement q1 satisfies
// |q1 - a/d| <= 1 ulp (< 0.51 ulp), so the second refinement q2 is
// unconditionally bit-identical to __ddiv_rn(a, d) using 5 FP64 ops instead of
// a full division sequence (~25 FP64 ops + slow-path CALL) per target plane.
// Zero numerators preserve sign via `return a` (valid for d > 0); extreme
// magnitudes outside the normal guard fall back to exact a / d.
__device__ __forceinline__ void VectorPrepareRecip(
    const double denom, double* inv_denom, bool* safe) {
#if defined(__HIP_PLATFORM_AMD__)
  (void)denom;
  *inv_denom = 0.0;
  *safe = false;
#else
  const bool ok = denom >= kVecDivMinSafe && denom <= kVecDivMaxSafe;
  *safe = ok;
  *inv_denom = ok ? __ddiv_rn(1.0, denom) : 0.0;
#endif
}

__device__ __forceinline__ double VectorExactDivWithRecip(
    const double a, const double d, const double inv_d, const bool denom_safe) {
#if defined(__HIP_PLATFORM_AMD__)
  (void)inv_d;
  (void)denom_safe;
  return a / d;
#else
  if (denom_safe) {
    if (a == 0.0) {
      return a;
    }
    if (a >= kVecDivMinSafe && a <= kVecDivMaxSafe) {
      const double q0 = __dmul_rn(a, inv_d);
      const double r0 = __fma_rn(-q0, d, a);
      const double q1 = __fma_rn(r0, inv_d, q0);
      const double r1 = __fma_rn(-q1, d, a);
      return __fma_rn(r1, inv_d, q1);
    }
  }
  return a / d;
#endif
}

__device__ __forceinline__ double VectorSplitGainWithRecip(
    const double sum_left_gradient, const double left_denom,
    const double inv_left_denom, const bool left_denom_safe,
    const double sum_right_gradient, const double right_denom,
    const double inv_right_denom, const bool right_denom_safe) {
  const double left_gain = VectorExactDivWithRecip(
    sum_left_gradient * sum_left_gradient, left_denom, inv_left_denom, left_denom_safe);
  const double right_gain = VectorExactDivWithRecip(
    sum_right_gradient * sum_right_gradient, right_denom, inv_right_denom, right_denom_safe);
  return left_gain + right_gain;
}

// Certified FP32 gain-bound pruning constants for T-target vector-leaf split
// finding (T <= kMaxVectorTargets = 16; no L1, path_smooth, or max_delta_step,
// all gated off by Config for vector_leaf).
//
// Because every per-target gain term G_{L,t}^2 / D_L and G_{R,t}^2 / D_R is
// non-negative (D_L, D_R > 0), there is zero cancellation across targets, so
//   gain32 = (sum_t fl32(gl_t^2)) / dl32 + (sum_t fl32(gr_t^2)) / dr32
// needs only 2 FP32 divisions regardless of T. Within the guarded normal range:
//   - dl32, dr32 in [2^-40, 2^40] (rel error <= u32 = 2^-24)
//   - |gl_t|, |gr_t| <= 2^39 (so sum_t gl_t^2 <= 16 * 2^78 = 2^82 and
//     gain32 <= 2 * 2^82 / 2^-40 = 2^123 < FLT_MAX, strictly finite)
//   - Any target with |gl_t| < 2^-62 has exact G_{L,t}^2 < 2^-122 and
//     fl32(gl_t^2) < 2^-122, contributing <= 16 * 2^-122 / 2^-40 = 2^-78
//     absolute error across all T targets; normal terms have <= 5*u32 rel
//     error each plus <= 15*u32 from T-1 additions plus <= 5*u32 from the
//     division and final sum (<= 26*u32 total, plus <= 2^-126 if subnormal).
//   - With kVecBoundRel = 2^-15 (> 20x worst-case 26*2^-24) and
//     kVecBoundAbs = 2^-70 (> 256x worst-case 2^-78),
//       lo = gain32 - (gain32 * kVecBoundRel + kVecBoundAbs) <= exact_fp64
//       hi = gain32 + (gain32 * kVecBoundRel + kVecBoundAbs) >= exact_fp64
//     holds unconditionally; out-of-range or non-finite inputs keep (-inf, +inf)
//     so they are never pruned and never raise the pruning threshold.
static constexpr float kVecBoundMaxGrad = 0x1p39f;
static constexpr float kVecBoundMinDenom = 0x1p-40f;
static constexpr float kVecBoundMaxDenom = 0x1p40f;
static constexpr float kVecBoundRel = 0x1p-15f;
static constexpr float kVecBoundAbs = 0x1p-70f;
static constexpr float kVecPruneMinLo = 0x1p-60f;
static constexpr int kVecMaxParallelTargetSurv = 8;

__device__ __forceinline__ void VectorGainBoundsFromSqF32(
    const float sum_gl2, const float sum_gr2, const float dl32, const float dr32,
    float* lo, float* hi) {
  const float gain32 = __fadd_rn(__fdiv_rn(sum_gl2, dl32), __fdiv_rn(sum_gr2, dr32));
  const float margin = __fadd_rn(__fmul_rn(gain32, kVecBoundRel), kVecBoundAbs);
  *lo = __fsub_rn(gain32, margin);
  *hi = __fadd_rn(gain32, margin);
}

__device__ __forceinline__ float VectorPruneCutoffF32(
    const double min_gain_shift, const float best_lo) {
  float cut = -INFINITY;
  if (min_gain_shift >= 0.0 && isfinite(min_gain_shift)) {
    cut = __double2float_rd(min_gain_shift);
    if (best_lo >= kVecPruneMinLo && isfinite(best_lo)) {
      const float lo_cut = __fsub_rn(best_lo, __fmul_rn(best_lo, kSplitGainCutMargin));
      cut = fmaxf(cut, lo_cut);
    }
  }
  return cut;
}

template <int PPL>
__device__ __forceinline__ uint32_t VecWarpSlotIdx(const uint32_t pos) {
  if constexpr (PPL == 1) {
    return pos;
  } else {
    constexpr uint32_t kMask = static_cast<uint32_t>(PPL - 1);
    constexpr uint32_t kShift = (PPL == 2) ? 1u : ((PPL == 4) ? 2u : 3u);
    return ((pos & kMask) << 5) | (pos >> kShift);
  }
}

__device__ __forceinline__ uint32_t VecThresholdFromPos(
    const SplitFindTask* task, const bool reverse, const bool na_missing_head,
    const uint32_t pos) {
  return reverse ?
    static_cast<uint32_t>(task->num_bin - 2u - pos) :
    (na_missing_head ? pos : static_cast<uint32_t>(pos + task->mfb_offset));
}

// Warp-wide best-(gain, pos) reduction for numerical threshold scans.
// Every found gain is current_gain - min_gain_shift > 0; when all found gains
// in the warp are finite, positive finite doubles order identically to their
// uint64_t bit patterns, avoiding FP64 compares on 1/64-rate FP64 parts.
// Broadcasts the winning (found, gain, pos) to all 32 lanes of the warp.
__device__ __forceinline__ void VecWarpReduceBestThreshold(
    bool* found, double* gain, uint32_t* pos) {
  constexpr uint64_t kExponentMask = 0x7ff0000000000000ULL;
  const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(*gain));
  const bool is_nonfinite = (*found) && ((bits & kExponentMask) == kExponentMask);
  if (!__any_sync(0xffffffffu, is_nonfinite)) {
    uint64_t key = (*found) ? bits : 0ULL;
    uint32_t idx = *pos;
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1) {
      const uint64_t other_key = __shfl_xor_sync(0xffffffffu, key, off);
      const uint32_t other_idx = __shfl_xor_sync(0xffffffffu, idx, off);
      if (other_key > key || (other_key == key && other_idx < idx)) {
        key = other_key;
        idx = other_idx;
      }
    }
    *found = (key != 0ULL);
    *gain = (*found) ? __longlong_as_double(static_cast<long long>(key))  // NOLINT(runtime/int)
                     : static_cast<double>(kMinScore);
    *pos = idx;
    return;
  }
  bool f = *found;
  double g = *gain;
  uint32_t idx = *pos;
  #pragma unroll
  for (uint32_t off = 16u; off > 0u; off >>= 1) {
    const bool other_f = __shfl_down_sync(0xffffffffu, f, off);
    const double other_g = __shfl_down_sync(0xffffffffu, g, off);
    const uint32_t other_idx = __shfl_down_sync(0xffffffffu, idx, off);
    const bool other_better = OtherIsBetterWithTieBreak<double>(other_g, g, other_idx, idx);
    if ((other_f && f && other_better) || (!f && other_f)) {
      f = other_f;
      g = other_g;
      idx = other_idx;
    }
  }
  *found = (__shfl_sync(0xffffffffu, static_cast<int>(f), 0) != 0);
  *gain = __shfl_sync(0xffffffffu, g, 0);
  *pos = __shfl_sync(0xffffffffu, idx, 0);
}

// Vector-leaf categorical split search: the scalar categorical inner
// (one-hot + max_cat_threshold-sorted many-vs-many) over T gradient streams
// with the shared plane-0 hessian stream. Gains sum the per-target gains.
// The many-vs-many sort key is the summed-over-targets gradient over the
// shared smoothed hessian, (sum_t g_t) / (h + cat_smooth) -- the 1-D
// output-ordering heuristic applied to the summed objective; for duplicated
// targets it is a positive multiple of the scalar key, so the sorted order
// (and hence the greedy structure) matches scalar training exactly.
// USE_RAND (extra_trees) and cat_random_search are fenced off in vector mode.
// Reuses the caller's dynamic vec_prefix_rows and shared plane metadata so
// zero per-thread target arrays spill to local memory.
__device__ void FindBestSplitsForLeafKernelVectorCategoricalInner(
  const int num_targets,
  const SplitFindTask* task,
  const double lambda_l2,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double cat_smooth,
  const double cat_l2,
  const int max_cat_threshold,
  const int min_data_per_group,
  const double min_gain_shift,
  const double cnt_factor,
  const double sum_hessians,
  const data_size_t num_data,
  const double* shared_parent_grad,
  const hist_t* const* shared_plane_hist,
  double* vec_prefix_rows,
  double* shared_gain_buffer,
  bool* shared_found_buffer,
  uint32_t* shared_thread_index_buffer,
  CUDASplitInfo* out) {
  __shared__ uint32_t best_thread_index;
  __shared__ bool best_found_shared;
  __shared__ int best_dir_shared;
  __shared__ double best_sum_left_hessian_shared;
  __shared__ data_size_t best_left_count_shared;
  const int threadIdx_x = static_cast<int>(threadIdx.x);
  const int bin_start = 1 - task->mfb_offset;
  const int bin_end = task->num_bin - task->mfb_offset;
  const unsigned int feat_base = task->hist_offset << 1;

  double local_gain = min_gain_shift;
  bool threshold_found = false;

  if (threadIdx_x == 0) {
    out->is_valid = false;
    best_found_shared = false;
  }

  if (task->is_one_hot) {
    if (threadIdx_x >= bin_start && threadIdx_x < bin_end) {
      const unsigned int bin_elem = feat_base + (static_cast<unsigned int>(threadIdx_x) << 1);
      const double hess = shared_plane_hist[0][bin_elem + 1];
      const data_size_t cnt = static_cast<data_size_t>(CUDARoundInt(hess * cnt_factor));
      if (cnt >= min_data_in_leaf && hess >= min_sum_hessian_in_leaf) {
        const data_size_t other_count = num_data - cnt;
        if (other_count >= min_data_in_leaf) {
          const double sum_other_hessian = sum_hessians - hess - kEpsilon;
          if (sum_other_hessian >= min_sum_hessian_in_leaf) {
            const double other_denom = sum_other_hessian + lambda_l2;
            const double bin_denom = (hess + kEpsilon) + lambda_l2;
            double inv_other_denom = 0.0;
            double inv_bin_denom = 0.0;
            bool other_denom_safe = false;
            bool bin_denom_safe = false;
            VectorPrepareRecip(other_denom, &inv_other_denom, &other_denom_safe);
            VectorPrepareRecip(bin_denom, &inv_bin_denom, &bin_denom_safe);
            double current_gain = 0.0;
            #pragma unroll 1
            for (int t = 0; t < num_targets; ++t) {
              const double grad = shared_plane_hist[t][bin_elem];
              const double sum_other_gradient = shared_parent_grad[t] - grad;
              current_gain += VectorSplitGainWithRecip(
                sum_other_gradient, other_denom, inv_other_denom, other_denom_safe,
                grad, bin_denom, inv_bin_denom, bin_denom_safe);
            }
            if (current_gain > min_gain_shift) {
              local_gain = current_gain;
              threshold_found = true;
            }
          }
        }
      }
    }
    __syncthreads();
    const uint32_t result = ReduceBestGain(local_gain, threshold_found, threadIdx_x,
      shared_gain_buffer, shared_found_buffer, shared_thread_index_buffer);
    if (threadIdx_x == 0) {
      best_thread_index = result;
    }
    __syncthreads();
    if (threshold_found && threadIdx_x == static_cast<int>(best_thread_index)) {
      out->is_valid = true;
      out->num_cat_threshold = 1;
      out->gain = (local_gain - min_gain_shift) * task->penalty;
      *(out->cat_threshold) = static_cast<uint32_t>(threadIdx_x + task->mfb_offset);
      out->default_left = false;
      out->num_vec_targets = num_targets;
      const double sum_left_hessian =
        shared_plane_hist[0][feat_base + (static_cast<unsigned int>(threadIdx_x) << 1) + 1];
      const data_size_t left_count = static_cast<data_size_t>(CUDARoundInt(sum_left_hessian * cnt_factor));
      const double sum_right_hessian = sum_hessians - sum_left_hessian;
      const data_size_t right_count = static_cast<data_size_t>(CUDARoundInt(sum_right_hessian * cnt_factor));
      out->left_sum_hessians = sum_left_hessian;
      out->right_sum_hessians = sum_right_hessian;
      out->left_count = left_count;
      out->right_count = right_count;
      best_sum_left_hessian_shared = sum_left_hessian;
      best_left_count_shared = left_count;
      best_found_shared = true;
    }
    __syncthreads();
    if (best_found_shared && threadIdx_x < num_targets) {
      const int t = threadIdx_x;
      const unsigned int best_bin_elem = feat_base + (best_thread_index << 1);
      const double sum_left_hessian = best_sum_left_hessian_shared;
      const data_size_t left_count = best_left_count_shared;
      const double sum_right_hessian = sum_hessians - sum_left_hessian;
      const data_size_t right_count = static_cast<data_size_t>(CUDARoundInt(sum_right_hessian * cnt_factor));
      const double sum_left_gradient = shared_plane_hist[t][best_bin_elem];
      const double sum_right_gradient = shared_parent_grad[t] - sum_left_gradient;
      const double left_output = CUDALeafSplits::CalculateSplittedLeafOutput<false, false>(
        sum_left_gradient, sum_left_hessian, 0.0, lambda_l2, 0.0, 0.0, left_count, 0.0);
      const double right_output = CUDALeafSplits::CalculateSplittedLeafOutput<false, false>(
        sum_right_gradient, sum_right_hessian, 0.0, lambda_l2, 0.0, 0.0, right_count, 0.0);
      double* payload = out->vec_payload;
      payload[kVecLeftSumGradients * num_targets + t] = sum_left_gradient;
      payload[kVecRightSumGradients * num_targets + t] = sum_right_gradient;
      payload[kVecLeftValue * num_targets + t] = left_output;
      payload[kVecRightValue * num_targets + t] = right_output;
      if (t == 0) {
        out->left_sum_gradients = sum_left_gradient;
        out->right_sum_gradients = sum_right_gradient;
        out->left_value = left_output;
        out->right_value = right_output;
        out->left_gain = CUDALeafSplits::GetLeafGainGivenOutput<false>(
          sum_left_gradient, sum_left_hessian, 0.0, lambda_l2, left_output);
        out->right_gain = CUDALeafSplits::GetLeafGainGivenOutput<false>(
          sum_right_gradient, sum_right_hessian, 0.0, lambda_l2, right_output);
      }
    }
    return;
  }

  // many-vs-many over the sorted categories, mirroring the scalar inner.
  // Row 0 of vec_prefix_rows serves as shared sort key scratch (as uint64_t,
  // then as double hessian prefix); rows 1..T hold the per-target gradient prefixes.
  static_assert(sizeof(double) == sizeof(uint64_t), "vec_prefix_rows must hold 64-bit sort keys");
  double* shared_value_buffer = vec_prefix_rows;
  uint64_t* shared_key_buffer = reinterpret_cast<uint64_t*>(vec_prefix_rows);
  __shared__ int16_t shared_index_buffer[NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER];
  __shared__ uint16_t shared_mem_buffer_uint16[WARPSIZE];
  __shared__ data_size_t shared_mem_buffer_cnt[WARPSIZE];
  __shared__ data_size_t shared_count_buffer[NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER];
  __shared__ int used_bin;
  const double l2 = lambda_l2 + cat_l2;
  uint16_t is_valid_bin = 0;
  int best_dir = 0;
  double best_sum_left_hessian = 0.0;
  data_size_t best_left_count = 0;
  uint64_t sort_key = kOrderedUint64Invalid;
  if (threadIdx_x >= bin_start && threadIdx_x < bin_end) {
    const unsigned int bin_elem = feat_base + (static_cast<unsigned int>(threadIdx_x) << 1);
    const double hess = shared_plane_hist[0][bin_elem + 1];
    if (CUDARoundInt(hess * cnt_factor) >= cat_smooth) {
      double grad_sum = 0.0;
      #pragma unroll 1
      for (int t = 0; t < num_targets; ++t) {
        grad_sum += shared_plane_hist[t][bin_elem];
      }
      const double sort_val = grad_sum / (hess + cat_smooth);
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
  // bins beyond the block are excluded, as in the scalar inner (rarest
  // categories; their mass routes to the right child)
  const int sortable_bin_end = min(bin_end, static_cast<int>(blockDim.x));
  BitonicArgSortKeyVal_1024<uint64_t, int16_t, true>(
    sort_key, static_cast<int16_t>(threadIdx_x),
    shared_key_buffer, shared_index_buffer, static_cast<int16_t>(sortable_bin_end));
  const int max_num_cat = min(max_cat_threshold, (used_bin + 1) / 2);
  const int num_cat_thresholds = min(used_bin, max_num_cat);

  for (int dir = 0; dir < 2; ++dir) {
    double hess = 0.0;
    data_size_t cat_cnt = 0;
    if (threadIdx_x < used_bin && threadIdx_x < max_num_cat) {
      const int sorted_bin = dir == 0 ?
        shared_index_buffer[threadIdx_x] :
        shared_index_buffer[used_bin - 1 - threadIdx_x];
      const unsigned int sorted_elem = feat_base + (static_cast<unsigned int>(sorted_bin) << 1);
      #pragma unroll 1
      for (int t = 0; t < num_targets; ++t) {
        vec_prefix_rows[(1 + t) * kVecPrefixStride + threadIdx_x] =
          shared_plane_hist[t][sorted_elem];
      }
      hess = shared_plane_hist[0][sorted_elem + 1];
      cat_cnt = static_cast<data_size_t>(CUDARoundInt(hess * cnt_factor));
    } else {
      #pragma unroll 1
      for (int t = 0; t < num_targets; ++t) {
        vec_prefix_rows[(1 + t) * kVecPrefixStride + threadIdx_x] = 0.0;
      }
    }
    if (threadIdx_x == 0) {
      hess += kEpsilon;
    }
    vec_prefix_rows[threadIdx_x] = hess;
    const data_size_t left_count_prefix =
      ShufflePrefixSum<data_size_t>(cat_cnt, shared_mem_buffer_cnt);
    __syncthreads();
    // Parallel CPU-order inclusive prefix over row 0 (hessian) and rows 1..T
    // (gradients), one warp-0 lane per stream.
    if (threadIdx_x <= num_targets) {
      double* row_buffer = vec_prefix_rows + threadIdx_x * kVecPrefixStride;
      double acc = row_buffer[0];
      for (int i = 1; i < num_cat_thresholds; ++i) {
        acc += row_buffer[i];
        row_buffer[i] = acc;
      }
    }
    if (threadIdx_x < num_cat_thresholds) {
      shared_count_buffer[threadIdx_x] = left_count_prefix;
    }
    __syncthreads();
    if (threadIdx_x < num_cat_thresholds) {
      const double sum_left_hessian = shared_value_buffer[threadIdx_x];
      const data_size_t left_count = left_count_prefix;
      const double sum_right_hessian = sum_hessians - sum_left_hessian;
      if (SequentialCategoricalGroupAccepted(shared_value_buffer, shared_count_buffer,
          threadIdx_x, num_cat_thresholds,
          num_data, sum_hessians, min_data_in_leaf, min_sum_hessian_in_leaf,
          min_data_per_group)) {
        const double left_denom = sum_left_hessian + l2;
        const double right_denom = sum_right_hessian + l2;
        double inv_left_denom = 0.0;
        double inv_right_denom = 0.0;
        bool left_denom_safe = false;
        bool right_denom_safe = false;
        VectorPrepareRecip(left_denom, &inv_left_denom, &left_denom_safe);
        VectorPrepareRecip(right_denom, &inv_right_denom, &right_denom_safe);
        double current_gain = 0.0;
        #pragma unroll 1
        for (int t = 0; t < num_targets; ++t) {
          const double sum_left_grad_t = vec_prefix_rows[(1 + t) * kVecPrefixStride + threadIdx_x];
          const double sum_right_gradient = shared_parent_grad[t] - sum_left_grad_t;
          current_gain += VectorSplitGainWithRecip(
            sum_left_grad_t, left_denom, inv_left_denom, left_denom_safe,
            sum_right_gradient, right_denom, inv_right_denom, right_denom_safe);
        }
        if (current_gain > local_gain) {
          local_gain = current_gain;
          threshold_found = true;
          best_dir = dir == 0 ? 1 : -1;
          best_sum_left_hessian = sum_left_hessian;
          best_left_count = left_count;
        }
      }
    }
    __syncthreads();
  }

  const uint32_t result = ReduceBestGain(local_gain, threshold_found, threadIdx_x,
    shared_gain_buffer, shared_found_buffer, shared_thread_index_buffer);
  if (threadIdx_x == 0) {
    best_thread_index = result;
  }
  __syncthreads();
  if (threshold_found && threadIdx_x == static_cast<int>(best_thread_index)) {
    out->is_valid = true;
    out->num_cat_threshold = threadIdx_x + 1;
    out->gain = (local_gain - min_gain_shift) * task->penalty;
    if (best_dir == 1) {
      for (int i = 0; i < threadIdx_x + 1; ++i) {
        (out->cat_threshold)[i] = shared_index_buffer[i] + task->mfb_offset;
      }
    } else {
      for (int i = 0; i < threadIdx_x + 1; ++i) {
        (out->cat_threshold)[i] = shared_index_buffer[used_bin - 1 - i] + task->mfb_offset;
      }
    }
    out->default_left = false;
    out->num_vec_targets = num_targets;
    const double sum_left_hessian = best_sum_left_hessian;
    const data_size_t left_count = best_left_count;
    const double sum_right_hessian = sum_hessians - sum_left_hessian;
    const data_size_t right_count = static_cast<data_size_t>(CUDARoundInt(sum_right_hessian * cnt_factor));
    out->left_sum_hessians = sum_left_hessian;
    out->right_sum_hessians = sum_right_hessian;
    out->left_count = left_count;
    out->right_count = right_count;
    best_dir_shared = best_dir;
    best_sum_left_hessian_shared = sum_left_hessian;
    best_left_count_shared = left_count;
    best_found_shared = true;
  }
  __syncthreads();
  if (best_found_shared && threadIdx_x < num_targets) {
    const int t = threadIdx_x;
    const int best_idx = static_cast<int>(best_thread_index);
    const hist_t* plane_t = shared_plane_hist[t];
    // Replay the exact sequential prefix fold 0..best_idx for target t in
    // parallel across lanes 0..T-1 so no per-thread best_sum_left_gradient[T]
    // stack array is needed.
    double sum_left_gradient = 0.0;
    for (int i = 0; i <= best_idx; ++i) {
      const int sorted_bin = best_dir_shared == 1 ?
        shared_index_buffer[i] :
        shared_index_buffer[used_bin - 1 - i];
      const double g_i = plane_t[feat_base + (static_cast<unsigned int>(sorted_bin) << 1)];
      sum_left_gradient = (i == 0) ? g_i : (sum_left_gradient + g_i);
    }
    const double sum_left_hessian = best_sum_left_hessian_shared;
    const data_size_t left_count = best_left_count_shared;
    const double sum_right_hessian = sum_hessians - sum_left_hessian;
    const data_size_t right_count = static_cast<data_size_t>(CUDARoundInt(sum_right_hessian * cnt_factor));
    const double sum_right_gradient = shared_parent_grad[t] - sum_left_gradient;
    const double left_output = CUDALeafSplits::CalculateSplittedLeafOutput<false, false>(
      sum_left_gradient, sum_left_hessian, 0.0, l2, 0.0, 0.0, left_count, 0.0);
    const double right_output = CUDALeafSplits::CalculateSplittedLeafOutput<false, false>(
      sum_right_gradient, sum_right_hessian, 0.0, l2, 0.0, 0.0, right_count, 0.0);
    double* payload = out->vec_payload;
    payload[kVecLeftSumGradients * num_targets + t] = sum_left_gradient;
    payload[kVecRightSumGradients * num_targets + t] = sum_right_gradient;
    payload[kVecLeftValue * num_targets + t] = left_output;
    payload[kVecRightValue * num_targets + t] = right_output;
    if (t == 0) {
      out->left_sum_gradients = sum_left_gradient;
      out->right_sum_gradients = sum_right_gradient;
      out->left_value = left_output;
      out->right_value = right_output;
      out->left_gain = CUDALeafSplits::GetLeafGainGivenOutput<false>(
        sum_left_gradient, sum_left_hessian, 0.0, l2, left_output);
      out->right_gain = CUDALeafSplits::GetLeafGainGivenOutput<false>(
        sum_right_gradient, sum_right_hessian, 0.0, l2, right_output);
    }
  }
}

// One (leaf, feature task) vector-leaf best-split search over T histogram
// planes. Shared by the per-pair kernel and the batched per-level kernel: both
// resolve their own leaf planes / output slot and then run this body, so the
// two flows produce identical split decisions.
// HAS_CAT=false omits categorical code and its static shared buffers for
// numerical-only datasets.
template <bool HAS_CAT>
__device__ void FindBestSplitsVectorInner(
  const CUDALeafSplitsStruct* leaf_splits_planes,
  const int num_targets,
  const SplitFindTask* task,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  const double lambda_l2,
  const double cat_smooth,
  const double cat_l2,
  const int max_cat_threshold,
  const int min_data_per_group,
  const data_size_t num_data_in_leaf,
  CUDASplitInfo* out) {
  // dynamic shared prefix rows: row 0 = hessian stream, rows 1..T = per-target
  // gradient streams; kVecPrefixStride lanes per row.
  extern __shared__ double vec_prefix_rows[];
  __shared__ double shared_gain_buffer[WARPSIZE];
  __shared__ bool shared_bool_buffer[WARPSIZE];
  __shared__ uint32_t shared_int_buffer[WARPSIZE];
  __shared__ double shared_parent_grad[kMaxVectorTargets];
  __shared__ const hist_t* shared_plane_hist[kMaxVectorTargets];
  __shared__ double shared_parent_terms[kMaxVectorTargets];
  __shared__ double shared_min_gain_shift;
  __shared__ uint32_t best_thread_index;
  __shared__ bool best_found;
  __shared__ double best_local_hess;
  __shared__ data_size_t best_cnt_prefix;

  const unsigned int threadIdx_x = threadIdx.x;
  const double sum_hessians = leaf_splits_planes[0].sum_of_hessians + 2 * kEpsilon;
  const data_size_t num_data = num_data_in_leaf;
  const double cnt_factor = static_cast<double>(num_data) / sum_hessians;

  // Load block-uniform per-plane metadata and evaluate per-target parent gain
  // terms in parallel in warp 0, then fold in exact t = 0..T-1 order.
  if (threadIdx_x < static_cast<unsigned int>(num_targets)) {
    const double sg = leaf_splits_planes[threadIdx_x].sum_of_gradients;
    shared_parent_grad[threadIdx_x] = sg;
    shared_plane_hist[threadIdx_x] = leaf_splits_planes[threadIdx_x].hist_in_leaf;
    shared_parent_terms[threadIdx_x] = CUDALeafSplits::GetLeafGain<false, false>(
      sg, sum_hessians, 0.0, lambda_l2, 0.0, 0.0, num_data, 0.0);
  }
  __syncthreads();
  if (threadIdx_x == 0) {
    double parent_gain = 0.0;
    for (int t = 0; t < num_targets; ++t) {
      parent_gain += shared_parent_terms[t];
    }
    shared_min_gain_shift = parent_gain + min_gain_to_split;
    out->is_valid = false;
    best_found = false;
  }
  __syncthreads();
  const double min_gain_shift = shared_min_gain_shift;

  if (HAS_CAT && task->is_categorical) {
    FindBestSplitsForLeafKernelVectorCategoricalInner(
      num_targets, task,
      lambda_l2, min_data_in_leaf, min_sum_hessian_in_leaf,
      cat_smooth, cat_l2, max_cat_threshold, min_data_per_group,
      min_gain_shift, cnt_factor, sum_hessians, num_data,
      shared_parent_grad, shared_plane_hist, vec_prefix_rows,
      shared_gain_buffer, shared_bool_buffer, shared_int_buffer, out);
    return;
  }

  double local_hess = 0.0;
  double local_gain = kMinScore;
  bool threshold_found = false;
  uint32_t threshold_value = 0;
  const bool reverse = task->reverse;
  const bool skip_sum = reverse ?
    (task->skip_default_bin && (task->num_bin - 1 - threadIdx_x) == static_cast<int>(task->default_bin)) :
    (task->skip_default_bin && (threadIdx_x + task->mfb_offset) == static_cast<int>(task->default_bin));
  const uint32_t feature_num_bin_minus_offset = task->num_bin - task->mfb_offset;
  const bool na_missing_head = (!reverse && task->na_as_missing && task->mfb_offset == 1);
  int read_bin = -1;
  if (!reverse) {
    if (na_missing_head) {
      if (threadIdx_x < static_cast<uint32_t>(task->num_bin) && threadIdx_x > 0) {
        read_bin = static_cast<int>(threadIdx_x) - 1;
      }
    } else if (threadIdx_x < feature_num_bin_minus_offset && !skip_sum) {
      read_bin = static_cast<int>(threadIdx_x);
    }
  } else {
    if (threadIdx_x >= static_cast<unsigned int>(task->na_as_missing) &&
        threadIdx_x < feature_num_bin_minus_offset && !skip_sum) {
      read_bin = static_cast<int>(feature_num_bin_minus_offset - 1 - threadIdx_x);
    }
  }
  if (read_bin >= 0) {
    const unsigned int elem_offset =
      (task->hist_offset << 1) + (static_cast<unsigned int>(read_bin) << 1);
    local_hess = shared_plane_hist[0][elem_offset + 1];
    #pragma unroll 1
    for (int t = 0; t < num_targets; ++t) {
      vec_prefix_rows[(1 + t) * kVecPrefixStride + threadIdx_x] =
        shared_plane_hist[t][elem_offset];
    }
  } else {
    #pragma unroll 1
    for (int t = 0; t < num_targets; ++t) {
      vec_prefix_rows[(1 + t) * kVecPrefixStride + threadIdx_x] = 0.0;
    }
  }
  vec_prefix_rows[threadIdx_x] = local_hess;

  // fp64 CPU-order scans (see the scalar kernel's fp64 branch): the count
  // prefix sums per-bin roundings; the T+1 value rows fold sequentially in
  // parallel across lanes 0..T of warp 0.
  data_size_t local_bin_cnt = static_cast<data_size_t>(
    CUDARoundInt(local_hess * cnt_factor));
  if (na_missing_head) {
    const data_size_t cnt_non_default = ShuffleReduceSum<data_size_t>(
      local_bin_cnt, reinterpret_cast<data_size_t*>(shared_gain_buffer), blockDim.x);
    if (threadIdx_x == 0) {
      local_bin_cnt = num_data - cnt_non_default;
    }
  }
  data_size_t local_cnt_prefix = ShufflePrefixSum<data_size_t>(
    local_bin_cnt, reinterpret_cast<data_size_t*>(shared_gain_buffer));
  __syncthreads();
  if (threadIdx_x <= static_cast<unsigned int>(num_targets)) {
    const int row = static_cast<int>(threadIdx_x);
    double* row_buffer = vec_prefix_rows + row * kVecPrefixStride;
    const unsigned int len = static_cast<unsigned int>(task->num_bin);
    const unsigned int bound = len < blockDim.x ? len : blockDim.x;
    if (na_missing_head) {
      // the lane-0 "missing" mass: totals with every bin SUBTRACTED in scan
      // order (gradient seeded from the plane total, hessian from
      // total - kEpsilon), matching the scalar kernel's chain per stream
      double acc0 = (row == 0) ? (sum_hessians - kEpsilon) : shared_parent_grad[row - 1];
      for (unsigned int i = 1; i < bound; ++i) {
        acc0 -= row_buffer[i];
      }
      row_buffer[0] = acc0;
    } else if (row == 0) {
      row_buffer[0] += kEpsilon;
    }
    double acc = row_buffer[0];
    for (unsigned int i = 1; i < bound; ++i) {
      acc += row_buffer[i];
      row_buffer[i] = acc;
    }
  }
  __syncthreads();
  local_hess = vec_prefix_rows[threadIdx_x];

  const bool in_range = reverse ?
    (threadIdx_x >= static_cast<unsigned int>(task->na_as_missing) &&
     threadIdx_x + 2u <= static_cast<uint32_t>(task->num_bin) && !skip_sum) :
    (threadIdx_x + 2u <= (na_missing_head ? static_cast<uint32_t>(task->num_bin)
                                          : feature_num_bin_minus_offset) && !skip_sum);
  bool candidate = false;
  double cand_sl_h = 0.0;
  double cand_sr_h = 0.0;
  if (in_range) {
    cand_sl_h = reverse ? (sum_hessians - local_hess) : local_hess;
    cand_sr_h = reverse ? local_hess : (sum_hessians - local_hess);
    const data_size_t left_count = reverse ? (num_data - local_cnt_prefix) : local_cnt_prefix;
    const data_size_t right_count = reverse ? local_cnt_prefix : (num_data - local_cnt_prefix);
    candidate = (cand_sl_h >= min_sum_hessian_in_leaf && left_count >= min_data_in_leaf &&
                 cand_sr_h >= min_sum_hessian_in_leaf && right_count >= min_data_in_leaf);
  }

  // Certified FP32 gain-bound pruning: rule out every candidate bin whose FP32
  // upper bound lies strictly below min_gain_shift or below the best valid
  // bin's FP32 lower bound (with cut margin), skipping 1/64-rate FP64 divides
  // and per-target gain evaluations on provably non-winning bins.
  if (lambda_l2 >= 0.0 && min_gain_shift >= 0.0 && isfinite(min_gain_shift)) {
    float bound_lo = -INFINITY;
    float bound_hi = INFINITY;
    if (candidate) {
      const double left_denom = cand_sl_h + lambda_l2;
      const double right_denom = cand_sr_h + lambda_l2;
      const float dl32 = __double2float_rn(left_denom);
      const float dr32 = __double2float_rn(right_denom);
      bool ok = (dl32 >= kVecBoundMinDenom && dl32 <= kVecBoundMaxDenom &&
                 dr32 >= kVecBoundMinDenom && dr32 <= kVecBoundMaxDenom);
      float sum_gl2 = 0.0f;
      float sum_gr2 = 0.0f;
      if (ok) {
        #pragma unroll 1
        for (int t = 0; t < num_targets; ++t) {
          const double scan_grad = vec_prefix_rows[(1 + t) * kVecPrefixStride + threadIdx_x];
          const double other_grad = shared_parent_grad[t] - scan_grad;
          const float sg32 = __double2float_rn(scan_grad);
          const float og32 = __double2float_rn(other_grad);
          const float gl = reverse ? og32 : sg32;
          const float gr = reverse ? sg32 : og32;
          if (!(fabsf(gl) <= kVecBoundMaxGrad && fabsf(gr) <= kVecBoundMaxGrad)) {
            ok = false;
            break;
          }
          sum_gl2 = __fmaf_rn(gl, gl, sum_gl2);
          sum_gr2 = __fmaf_rn(gr, gr, sum_gr2);
        }
        if (ok) {
          VectorGainBoundsFromSqF32(sum_gl2, sum_gr2, dl32, dr32, &bound_lo, &bound_hi);
        }
      }
    }
    const float best_lo = BlockMaxF32(candidate ? bound_lo : -INFINITY,
                                      reinterpret_cast<float*>(shared_gain_buffer));
    const float cut = VectorPruneCutoffF32(min_gain_shift, best_lo);
    if (candidate && bound_hi < cut) {
      candidate = false;
    }
  }

  const int num_surv = __syncthreads_count(candidate);
  if (num_surv == 0) {
    return;
  }

#if !defined(__HIP_PLATFORM_AMD__)
  if (num_surv <= kVecMaxParallelTargetSurv) {
    constexpr int kNumWarps = NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER / 32;
    __shared__ uint32_t shared_surv_mask[kNumWarps];
    __shared__ data_size_t shared_cnt_prefix[NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER];
    const uint32_t warp_id = threadIdx_x >> 5;
    const uint32_t lane = threadIdx_x & 31u;
    const uint32_t wmask = __ballot_sync(0xffffffffu, candidate);
    if (lane == 0u) {
      shared_surv_mask[warp_id] = wmask;
    }
    if (candidate) {
      shared_cnt_prefix[threadIdx_x] = local_cnt_prefix;
    }
    __syncthreads();
    if (warp_id != 0u) {
      return;
    }
    // Warp 0 evaluates each of the <= 8 surviving bins in strictly ascending
    // thread-index order, computing all T targets in parallel across lanes 0..T-1.
    bool w_found = false;
    double w_best_gain = kMinScore;
    uint32_t w_best_tid = 0u;
    const bool lane_is_target = lane < static_cast<uint32_t>(num_targets);
    const double my_parent_grad = lane_is_target ? shared_parent_grad[lane] : 0.0;
    for (int w = 0; w < kNumWarps; ++w) {
      uint32_t rem = shared_surv_mask[w];
      while (rem != 0u) {
        const uint32_t bit = static_cast<uint32_t>(__ffs(rem) - 1);
        rem &= rem - 1u;
        const uint32_t tid = static_cast<uint32_t>(w) * 32u + bit;
        double left_denom = 0.0;
        double right_denom = 0.0;
        double inv_left_denom = 0.0;
        double inv_right_denom = 0.0;
        int left_safe_i = 0;
        int right_safe_i = 0;
        if (lane == 0u) {
          const double lh = vec_prefix_rows[tid];
          const double sl_h = reverse ? (sum_hessians - lh) : lh;
          const double sr_h = reverse ? lh : (sum_hessians - lh);
          left_denom = sl_h + lambda_l2;
          right_denom = sr_h + lambda_l2;
          bool ls = false;
          bool rs = false;
          VectorPrepareRecip(left_denom, &inv_left_denom, &ls);
          VectorPrepareRecip(right_denom, &inv_right_denom, &rs);
          left_safe_i = ls ? 1 : 0;
          right_safe_i = rs ? 1 : 0;
        }
        left_denom = __shfl_sync(0xffffffffu, left_denom, 0);
        right_denom = __shfl_sync(0xffffffffu, right_denom, 0);
        inv_left_denom = __shfl_sync(0xffffffffu, inv_left_denom, 0);
        inv_right_denom = __shfl_sync(0xffffffffu, inv_right_denom, 0);
        const bool left_denom_safe = (__shfl_sync(0xffffffffu, left_safe_i, 0) != 0);
        const bool right_denom_safe = (__shfl_sync(0xffffffffu, right_safe_i, 0) != 0);
        double target_gain = 0.0;
        if (lane_is_target) {
          const double scan_grad = vec_prefix_rows[(1 + static_cast<int>(lane)) * kVecPrefixStride + tid];
          const double other_grad = my_parent_grad - scan_grad;
          const double sum_left_gradient = reverse ? other_grad : scan_grad;
          const double sum_right_gradient = reverse ? scan_grad : other_grad;
          target_gain = VectorSplitGainWithRecip(
            sum_left_gradient, left_denom, inv_left_denom, left_denom_safe,
            sum_right_gradient, right_denom, inv_right_denom, right_denom_safe);
        }
        double current_gain = 0.0;
        #pragma unroll 1
        for (int t = 0; t < num_targets; ++t) {
          current_gain += __shfl_sync(0xffffffffu, target_gain, t);
        }
        if (lane == 0u && current_gain > min_gain_shift) {
          const double gain = current_gain - min_gain_shift;
          if (!w_found || gain > w_best_gain) {
            w_found = true;
            w_best_gain = gain;
            w_best_tid = tid;
          }
        }
      }
    }
    const bool any_found = (__shfl_sync(0xffffffffu, static_cast<int>(w_found), 0) != 0);
    if (!any_found) {
      return;
    }
    const uint32_t win_tid = __shfl_sync(0xffffffffu, w_best_tid, 0);
    const double win_gain = __shfl_sync(0xffffffffu, w_best_gain, 0);
    const double win_lh = vec_prefix_rows[win_tid];
    const data_size_t win_cnt_prefix = shared_cnt_prefix[win_tid];
    const double sum_left_hessian = reverse ? (sum_hessians - win_lh) : win_lh;
    const double sum_right_hessian = sum_hessians - sum_left_hessian;
    const data_size_t left_count = reverse ? (num_data - win_cnt_prefix) : win_cnt_prefix;
    const data_size_t right_count = num_data - left_count;
    if (lane == 0u) {
      out->is_valid = true;
      out->threshold = VecThresholdFromPos(task, reverse, na_missing_head, win_tid);
      out->gain = win_gain * task->penalty;
      out->default_left = task->assume_out_default_left;
      out->num_vec_targets = num_targets;
      out->left_sum_hessians = sum_left_hessian - kEpsilon;
      out->right_sum_hessians = sum_hessians - sum_left_hessian - kEpsilon;
      out->left_count = left_count;
      out->right_count = right_count;
    }
    if (lane_is_target) {
      const int t = static_cast<int>(lane);
      const double g_prefix = vec_prefix_rows[(1 + t) * kVecPrefixStride + win_tid];
      const double sum_left_gradient = reverse ? (my_parent_grad - g_prefix) : g_prefix;
      const double sum_right_gradient = my_parent_grad - sum_left_gradient;
      const double left_output = CUDALeafSplits::CalculateSplittedLeafOutput<false, false>(
        sum_left_gradient, sum_left_hessian, 0.0, lambda_l2, 0.0, 0.0, left_count, 0.0);
      const double right_output = CUDALeafSplits::CalculateSplittedLeafOutput<false, false>(
        sum_right_gradient, sum_right_hessian, 0.0, lambda_l2, 0.0, 0.0, right_count, 0.0);
      double* payload = out->vec_payload;
      payload[kVecLeftSumGradients * num_targets + t] = sum_left_gradient;
      payload[kVecRightSumGradients * num_targets + t] = sum_right_gradient;
      payload[kVecLeftValue * num_targets + t] = left_output;
      payload[kVecRightValue * num_targets + t] = right_output;
      if (t == 0) {
        out->left_sum_gradients = sum_left_gradient;
        out->right_sum_gradients = sum_right_gradient;
        out->left_value = left_output;
        out->right_value = right_output;
        out->left_gain = CUDALeafSplits::GetLeafGainGivenOutput<false>(
          sum_left_gradient, sum_left_hessian, 0.0, lambda_l2, left_output);
        out->right_gain = CUDALeafSplits::GetLeafGainGivenOutput<false>(
          sum_right_gradient, sum_right_hessian, 0.0, lambda_l2, right_output);
      }
    }
    return;
  }
#endif

  if (candidate) {
    const double left_denom = cand_sl_h + lambda_l2;
    const double right_denom = cand_sr_h + lambda_l2;
    double inv_left_denom = 0.0;
    double inv_right_denom = 0.0;
    bool left_denom_safe = false;
    bool right_denom_safe = false;
    VectorPrepareRecip(left_denom, &inv_left_denom, &left_denom_safe);
    VectorPrepareRecip(right_denom, &inv_right_denom, &right_denom_safe);
    double current_gain = 0.0;
    #pragma unroll 1
    for (int t = 0; t < num_targets; ++t) {
      const double scan_grad = vec_prefix_rows[(1 + t) * kVecPrefixStride + threadIdx_x];
      const double other_grad = shared_parent_grad[t] - scan_grad;
      const double sum_left_gradient = reverse ? other_grad : scan_grad;
      const double sum_right_gradient = reverse ? scan_grad : other_grad;
      current_gain += VectorSplitGainWithRecip(
        sum_left_gradient, left_denom, inv_left_denom, left_denom_safe,
        sum_right_gradient, right_denom, inv_right_denom, right_denom_safe);
    }
    if (current_gain > min_gain_shift) {
      local_gain = current_gain - min_gain_shift;
      threshold_value = VecThresholdFromPos(task, reverse, na_missing_head, threadIdx_x);
      threshold_found = true;
    }
  }
  __syncthreads();
  const uint32_t result = ReduceBestThresholdGain<double>(local_gain, threshold_found, threadIdx_x,
    shared_gain_buffer, shared_bool_buffer, shared_int_buffer);
  if (threadIdx_x == 0) {
    best_thread_index = result;
  }
  __syncthreads();
  if (threshold_found && threadIdx_x == best_thread_index) {
    out->is_valid = true;
    out->threshold = threshold_value;
    out->gain = local_gain * task->penalty;
    out->default_left = task->assume_out_default_left;
    out->num_vec_targets = num_targets;
    const double sum_left_hessian = reverse ? (sum_hessians - local_hess) : local_hess;
    const data_size_t left_count = reverse ? (num_data - local_cnt_prefix) : local_cnt_prefix;
    const data_size_t right_count = num_data - left_count;
    out->left_sum_hessians = sum_left_hessian - kEpsilon;
    out->right_sum_hessians = sum_hessians - sum_left_hessian - kEpsilon;
    out->left_count = left_count;
    out->right_count = right_count;
    best_local_hess = local_hess;
    best_cnt_prefix = local_cnt_prefix;
    best_found = true;
  }
  __syncthreads();
  if (best_found && threadIdx_x < static_cast<unsigned int>(num_targets)) {
    const int t = static_cast<int>(threadIdx_x);
    const double sum_left_hessian = reverse ? (sum_hessians - best_local_hess) : best_local_hess;
    const double sum_right_hessian = sum_hessians - sum_left_hessian;
    const data_size_t left_count = reverse ? (num_data - best_cnt_prefix) : best_cnt_prefix;
    const data_size_t right_count = num_data - left_count;
    const double sum_gradients_t = shared_parent_grad[t];
    const double g_prefix = vec_prefix_rows[(1 + t) * kVecPrefixStride + best_thread_index];
    const double sum_left_gradient = reverse ? (sum_gradients_t - g_prefix) : g_prefix;
    const double sum_right_gradient = sum_gradients_t - sum_left_gradient;
    const double left_output = CUDALeafSplits::CalculateSplittedLeafOutput<false, false>(
      sum_left_gradient, sum_left_hessian, 0.0, lambda_l2, 0.0, 0.0, left_count, 0.0);
    const double right_output = CUDALeafSplits::CalculateSplittedLeafOutput<false, false>(
      sum_right_gradient, sum_right_hessian, 0.0, lambda_l2, 0.0, 0.0, right_count, 0.0);
    double* payload = out->vec_payload;
    payload[kVecLeftSumGradients * num_targets + t] = sum_left_gradient;
    payload[kVecRightSumGradients * num_targets + t] = sum_right_gradient;
    payload[kVecLeftValue * num_targets + t] = left_output;
    payload[kVecRightValue * num_targets + t] = right_output;
    if (t == 0) {
      out->left_sum_gradients = sum_left_gradient;
      out->right_sum_gradients = sum_right_gradient;
      out->left_value = left_output;
      out->right_value = right_output;
      out->left_gain = CUDALeafSplits::GetLeafGainGivenOutput<false>(
        sum_left_gradient, sum_left_hessian, 0.0, lambda_l2, left_output);
      out->right_gain = CUDALeafSplits::GetLeafGainGivenOutput<false>(
        sum_right_gradient, sum_right_hessian, 0.0, lambda_l2, right_output);
    }
  }
}

// ---- vector-leaf x quantized (discretized) find ------------------------------
//
// The quantized twin of FindBestSplitsVectorInner. Plane t's histogram holds
// target t's gradients packed against the SHARED hessian stream, at target t's
// own gradient scale (CUDAGradientDiscretizer::DiscretizeGradientsForPlane).
// Every scan therefore runs in exact packed integers -- one ShufflePrefixSum
// per plane, no fp64 slab -- and only the gain evaluation dequantizes, with
// grad_scales[t] for target t and the one hess_scale for the hessian every
// target shares. Numerical tasks only; categorical is fenced off for the
// quantized vector configuration.
//
// Block-uniform plane metadata (parent_gh, grad_scale, plane_hist) lives in
// shared memory rather than per-thread stack arrays, and planes 1..T-1 stream
// through a single scalar register so local-memory spills stay at zero. When a
// winning split is found, 16-lane half-warps replay the exact integer prefix
// for planes 1..T-1 in parallel to populate the split's vector payload.
template <bool USE_16BIT_ACC_HIST, typename ACC_HIST_TYPE>
__device__ __forceinline__ int64_t VectorUnpackAcc(const ACC_HIST_TYPE v) {
  return USE_16BIT_ACC_HIST ?
    ((static_cast<int64_t>(static_cast<int16_t>(v >> 16)) << 32) |
      static_cast<int64_t>(v & 0x0000ffff)) :
    static_cast<int64_t>(v);
}

template <bool USE_16BIT_ACC_HIST, typename ACC_HIST_TYPE>
__device__ __forceinline__ ACC_HIST_TYPE VectorPackAcc(const int64_t v) {
  return USE_16BIT_ACC_HIST ?
    static_cast<ACC_HIST_TYPE>(static_cast<int32_t>(
      (static_cast<uint32_t>(static_cast<int32_t>(v >> 32)) << 16) |
      (static_cast<uint32_t>(v) & 0x0000ffffu))) :
    static_cast<ACC_HIST_TYPE>(v);
}

template <bool USE_16BIT_ACC_HIST, typename ACC_HIST_TYPE>
__device__ __forceinline__ int32_t VecExtractGradInt(const ACC_HIST_TYPE v) {
  return USE_16BIT_ACC_HIST ?
    static_cast<int32_t>(static_cast<int16_t>(static_cast<uint32_t>(v) >> 16)) :
    static_cast<int32_t>(static_cast<uint64_t>(v) >> 32);
}

template <bool USE_16BIT_ACC_HIST, typename ACC_HIST_TYPE>
__device__ __forceinline__ uint32_t VecExtractHessUint(const ACC_HIST_TYPE v) {
  return USE_16BIT_ACC_HIST ?
    (static_cast<uint32_t>(v) & 0x0000ffffu) :
    static_cast<uint32_t>(static_cast<uint64_t>(v) & 0x00000000ffffffffULL);
}

__device__ __forceinline__ int64_t VecPackGradHess64(const int32_t grad_int, const uint32_t hess_uint) {
  return static_cast<int64_t>(
    (static_cast<uint64_t>(static_cast<uint32_t>(grad_int)) << 32) |
    static_cast<uint64_t>(hess_uint));
}

#if defined(__HIP_PLATFORM_AMD__)
struct DiscretizedVectorShared {
  double gain_buffer[WARPSIZE];
  bool bool_buffer[WARPSIZE];
  union {
    int64_t acc64[WARPSIZE];
    uint32_t thread_index[WARPSIZE];
  } scan_scratch;
  int64_t parent_gh[kMaxVectorTargets];
  double grad_scale[kMaxVectorTargets];
  const hist_t* plane_hist[kMaxVectorTargets];
  double parent_terms[kMaxVectorTargets];
  double min_gain_shift;
  double best_sum_left_hessian;
  double best_sum_right_hessian;
  data_size_t best_left_count;
  data_size_t best_right_count;
  uint32_t best_thread_index;
  bool best_found;
};

template <typename ACC_HIST_TYPE, bool USE_16BIT_ACC_HIST>
__device__ void FindBestSplitsDiscretizedVectorInner(
  const CUDALeafSplitsStruct* leaf_splits_planes,
  const int num_targets,
  const SplitFindTask* task,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  const double lambda_l2_in,
  const data_size_t num_data,
  const score_t* grad_scales,
  const score_t* hess_scale_ptr,
  const double hessian_ridge_quanta,
  DiscretizedVectorShared* smem,
  CUDASplitInfo* out) {
  const unsigned int threadIdx_x = threadIdx.x;
  const double hess_scale = static_cast<double>(*hess_scale_ptr);
  // the tree learner's hessian-quantum ridge (see the per-leaf discretized
  // kernel for the noise argument). Vector mode sums T such gains, so the same
  // noise enters T times over.
  const double lambda_l2 =
    hessian_ridge_quanta > 0.0 ? lambda_l2_in + hessian_ridge_quanta * hess_scale : lambda_l2_in;
  const int64_t parent_gh_hess = leaf_splits_planes[0].sum_of_gradients_hessians;
  const double sum_hessians =
    static_cast<double>(static_cast<int32_t>(parent_gh_hess & 0x00000000ffffffff)) * hess_scale;
  const double cnt_factor = static_cast<double>(num_data) / sum_hessians;

  if (threadIdx_x < static_cast<unsigned int>(num_targets)) {
    const int64_t pgh = leaf_splits_planes[threadIdx_x].sum_of_gradients_hessians;
    const double gs = static_cast<double>(grad_scales[threadIdx_x]);
    smem->parent_gh[threadIdx_x] = pgh;
    smem->grad_scale[threadIdx_x] = gs;
    smem->plane_hist[threadIdx_x] = leaf_splits_planes[threadIdx_x].hist_in_leaf;
    const double sum_gradients_t = static_cast<double>(
      static_cast<int32_t>((pgh & 0xffffffff00000000) >> 32)) * gs;
    smem->parent_terms[threadIdx_x] = CUDALeafSplits::GetLeafGain<false, false>(
      sum_gradients_t, sum_hessians, 0.0, lambda_l2, 0.0, 0.0, num_data, 0.0);
  }
  __syncthreads();
  if (threadIdx_x == 0) {
    double parent_gain = 0.0;
    for (int t = 0; t < num_targets; ++t) {
      parent_gain += smem->parent_terms[t];
    }
    smem->min_gain_shift = parent_gain + min_gain_to_split;
    out->is_valid = false;
    smem->best_found = false;
  }
  __syncthreads();
  const double min_gain_shift = smem->min_gain_shift;

  const bool reverse = task->reverse;
  const bool skip_sum = reverse ?
    (task->skip_default_bin && (task->num_bin - 1 - threadIdx_x) == static_cast<int>(task->default_bin)) :
    (task->skip_default_bin && (threadIdx_x + task->mfb_offset) == static_cast<int>(task->default_bin));
  const uint32_t feature_num_bin_minus_offset = task->num_bin - task->mfb_offset;
  const bool na_missing_head = (!reverse && task->na_as_missing && task->mfb_offset == 1);
  int read_bin = -1;
  if (!reverse) {
    if (na_missing_head) {
      if (threadIdx_x < static_cast<uint32_t>(task->num_bin) && threadIdx_x > 0) {
        read_bin = static_cast<int>(threadIdx_x) - 1;
      }
    } else if (threadIdx_x < feature_num_bin_minus_offset && !skip_sum) {
      read_bin = static_cast<int>(threadIdx_x);
    }
  } else {
    if (threadIdx_x >= static_cast<unsigned int>(task->na_as_missing) &&
        threadIdx_x < feature_num_bin_minus_offset && !skip_sum) {
      read_bin = static_cast<int>(feature_num_bin_minus_offset - 1 - threadIdx_x);
    }
  }

  ACC_HIST_TYPE* acc_scratch = reinterpret_cast<ACC_HIST_TYPE*>(smem->scan_scratch.acc64);

  // Plane 0: scan carries the shared hessian stream and target-0 gradients.
  ACC_HIST_TYPE hist_0 = 0;
  if (read_bin >= 0) {
    hist_0 = reinterpret_cast<const ACC_HIST_TYPE*>(
      smem->plane_hist[0])[task->hist_offset + read_bin];
  }
  if (na_missing_head) {
    const ACC_HIST_TYPE sum_non_default = ShuffleReduceSum<ACC_HIST_TYPE>(
      hist_0, acc_scratch, blockDim.x);
    if (threadIdx_x == 0) {
      const int64_t default_bin_packed = parent_gh_hess -
        VectorUnpackAcc<USE_16BIT_ACC_HIST, ACC_HIST_TYPE>(sum_non_default);
      hist_0 = VectorPackAcc<USE_16BIT_ACC_HIST, ACC_HIST_TYPE>(default_bin_packed);
    }
    __syncthreads();
  }
  hist_0 = ShufflePrefixSum<ACC_HIST_TYPE>(hist_0, acc_scratch);
  const int64_t scan_gh0 = VectorUnpackAcc<USE_16BIT_ACC_HIST, ACC_HIST_TYPE>(hist_0);

  double sum_left_hessian = 0.0;
  double sum_right_hessian = 0.0;
  double left_denom = 0.0;
  double right_denom = 0.0;
  double inv_left_denom = 0.0;
  double inv_right_denom = 0.0;
  bool left_denom_safe = false;
  bool right_denom_safe = false;
  data_size_t left_count = 0;
  data_size_t right_count = 0;
  bool valid_split = false;
  double current_gain = 0.0;
  const bool in_range = reverse ?
    (threadIdx_x >= static_cast<unsigned int>(task->na_as_missing) &&
     threadIdx_x <= static_cast<unsigned int>(task->num_bin - 2) && !skip_sum) :
    (threadIdx_x <= (na_missing_head ? static_cast<uint32_t>(task->num_bin - 2)
                                     : feature_num_bin_minus_offset - 2) && !skip_sum);
  if (in_range) {
    if (reverse) {
      sum_right_hessian =
        static_cast<double>(static_cast<int32_t>(scan_gh0 & 0x00000000ffffffff)) * hess_scale;
      right_count = static_cast<data_size_t>(CUDARoundInt(sum_right_hessian * cnt_factor));
      const int64_t left_gh0 = parent_gh_hess - scan_gh0;
      sum_left_hessian =
        static_cast<double>(static_cast<int32_t>(left_gh0 & 0x00000000ffffffff)) * hess_scale;
      left_count = num_data - right_count;
    } else {
      sum_left_hessian =
        static_cast<double>(static_cast<int32_t>(scan_gh0 & 0x00000000ffffffff)) * hess_scale;
      left_count = static_cast<data_size_t>(CUDARoundInt(sum_left_hessian * cnt_factor));
      const int64_t right_gh0 = parent_gh_hess - scan_gh0;
      sum_right_hessian =
        static_cast<double>(static_cast<int32_t>(right_gh0 & 0x00000000ffffffff)) * hess_scale;
      right_count = num_data - left_count;
    }
    if (sum_left_hessian >= min_sum_hessian_in_leaf && left_count >= min_data_in_leaf &&
        sum_right_hessian >= min_sum_hessian_in_leaf && right_count >= min_data_in_leaf) {
      valid_split = true;
      left_denom = (sum_left_hessian + kEpsilon) + lambda_l2;
      right_denom = (sum_right_hessian + kEpsilon) + lambda_l2;
      VectorPrepareRecip(left_denom, &inv_left_denom, &left_denom_safe);
      VectorPrepareRecip(right_denom, &inv_right_denom, &right_denom_safe);
      const int64_t other_gh0 = parent_gh_hess - scan_gh0;
      const double gs0 = smem->grad_scale[0];
      const double scan_grad = static_cast<double>(
        static_cast<int32_t>((scan_gh0 & 0xffffffff00000000) >> 32)) * gs0;
      const double other_grad = static_cast<double>(
        static_cast<int32_t>((other_gh0 & 0xffffffff00000000) >> 32)) * gs0;
      const double sum_left_gradient = reverse ? other_grad : scan_grad;
      const double sum_right_gradient = reverse ? scan_grad : other_grad;
      current_gain = VectorSplitGainWithRecip(
        sum_left_gradient, left_denom, inv_left_denom, left_denom_safe,
        sum_right_gradient, right_denom, inv_right_denom, right_denom_safe);
    }
  }

  // Planes 1..T-1: stream one plane at a time in a scalar register.
  #pragma unroll 1
  for (int t = 1; t < num_targets; ++t) {
    ACC_HIST_TYPE hist_t = 0;
    if (read_bin >= 0) {
      hist_t = reinterpret_cast<const ACC_HIST_TYPE*>(
        smem->plane_hist[t])[task->hist_offset + read_bin];
    }
    if (na_missing_head) {
      const ACC_HIST_TYPE sum_non_default = ShuffleReduceSum<ACC_HIST_TYPE>(
        hist_t, acc_scratch, blockDim.x);
      if (threadIdx_x == 0) {
        const int64_t default_bin_packed = smem->parent_gh[t] -
          VectorUnpackAcc<USE_16BIT_ACC_HIST, ACC_HIST_TYPE>(sum_non_default);
        hist_t = VectorPackAcc<USE_16BIT_ACC_HIST, ACC_HIST_TYPE>(default_bin_packed);
      }
      __syncthreads();
    }
    hist_t = ShufflePrefixSum<ACC_HIST_TYPE>(hist_t, acc_scratch);
    if (valid_split) {
      const int64_t scan_gh_t =
        VectorUnpackAcc<USE_16BIT_ACC_HIST, ACC_HIST_TYPE>(hist_t);
      const int64_t other_gh_t = smem->parent_gh[t] - scan_gh_t;
      const double gs_t = smem->grad_scale[t];
      const double scan_grad = static_cast<double>(
        static_cast<int32_t>((scan_gh_t & 0xffffffff00000000) >> 32)) * gs_t;
      const double other_grad = static_cast<double>(
        static_cast<int32_t>((other_gh_t & 0xffffffff00000000) >> 32)) * gs_t;
      const double sum_left_gradient = reverse ? other_grad : scan_grad;
      const double sum_right_gradient = reverse ? scan_grad : other_grad;
      current_gain += VectorSplitGainWithRecip(
        sum_left_gradient, left_denom, inv_left_denom, left_denom_safe,
        sum_right_gradient, right_denom, inv_right_denom, right_denom_safe);
    }
  }

  double local_gain = kMinScore;
  bool threshold_found = false;
  uint32_t threshold_value = 0;
  if (valid_split && current_gain > min_gain_shift) {
    local_gain = current_gain - min_gain_shift;
    threshold_value = reverse ?
      static_cast<uint32_t>(task->num_bin - 2 - threadIdx_x) :
      (na_missing_head ? static_cast<uint32_t>(threadIdx_x) :
                         static_cast<uint32_t>(threadIdx_x + task->mfb_offset));
    threshold_found = true;
  }

  __syncthreads();
  const uint32_t result = ReduceBestGain(local_gain, threshold_found, threadIdx_x,
    smem->gain_buffer, smem->bool_buffer, smem->scan_scratch.thread_index);
  if (threadIdx_x == 0) {
    smem->best_thread_index = result;
  }
  __syncthreads();
  if (threshold_found && threadIdx_x == smem->best_thread_index) {
    out->is_valid = true;
    out->threshold = threshold_value;
    out->gain = local_gain * task->penalty;
    out->default_left = task->assume_out_default_left;
    out->num_vec_targets = num_targets;
    const int64_t left_gh0 = reverse ? (parent_gh_hess - scan_gh0) : scan_gh0;
    const int64_t right_gh0 = parent_gh_hess - left_gh0;
    out->left_sum_hessians = sum_left_hessian;
    out->right_sum_hessians = sum_right_hessian;
    out->left_count = left_count;
    out->right_count = right_count;
    out->left_sum_of_gradients_hessians = left_gh0;
    out->right_sum_of_gradients_hessians = right_gh0;
    const int32_t left_grad_int0 = static_cast<int32_t>((left_gh0 & 0xffffffff00000000) >> 32);
    const int32_t right_grad_int0 = static_cast<int32_t>((right_gh0 & 0xffffffff00000000) >> 32);
    const double gs0 = smem->grad_scale[0];
    const double sum_left_gradient0 = static_cast<double>(left_grad_int0) * gs0;
    const double sum_right_gradient0 = static_cast<double>(right_grad_int0) * gs0;
    const double left_output0 = CUDALeafSplits::CalculateSplittedLeafOutput<false, false>(
      sum_left_gradient0, sum_left_hessian, 0.0, lambda_l2, 0.0, 0.0, left_count, 0.0);
    const double right_output0 = CUDALeafSplits::CalculateSplittedLeafOutput<false, false>(
      sum_right_gradient0, sum_right_hessian, 0.0, lambda_l2, 0.0, 0.0, right_count, 0.0);
    double* payload = out->vec_payload;
    payload[kVecLeftSumGradients * num_targets] = sum_left_gradient0;
    payload[kVecRightSumGradients * num_targets] = sum_right_gradient0;
    payload[kVecLeftValue * num_targets] = left_output0;
    payload[kVecRightValue * num_targets] = right_output0;
    payload[kVecLeftGradInt * num_targets] = static_cast<double>(left_grad_int0);
    payload[kVecRightGradInt * num_targets] = static_cast<double>(right_grad_int0);
    out->left_sum_gradients = sum_left_gradient0;
    out->right_sum_gradients = sum_right_gradient0;
    out->left_value = left_output0;
    out->right_value = right_output0;
    out->left_gain = CUDALeafSplits::GetLeafGainGivenOutput<false>(
      sum_left_gradient0, sum_left_hessian, 0.0, lambda_l2, left_output0);
    out->right_gain = CUDALeafSplits::GetLeafGainGivenOutput<false>(
      sum_right_gradient0, sum_right_hessian, 0.0, lambda_l2, right_output0);
    smem->best_sum_left_hessian = sum_left_hessian;
    smem->best_sum_right_hessian = sum_right_hessian;
    smem->best_left_count = left_count;
    smem->best_right_count = right_count;
    smem->best_found = true;
  }
  __syncthreads();
  if (smem->best_found) {
    // 16 half-warps of 16 lanes cover all targets t in 1..num_targets-1 in
    // parallel (256 threads / 16 = kMaxVectorTargets). Every thread executes
    // the full-warp shuffles with 0xffffffff so all lanes stay converged; lane
    // 0 of each half-warp holds the exact reduced prefix for target t.
    static_assert(NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER / 16 >= kMaxVectorTargets,
                  "half-warp replay requires at least kMaxVectorTargets half-warps per block");
    const int t = static_cast<int>(threadIdx_x >> 4);
    const unsigned int lane = threadIdx_x & 15u;
    const uint32_t best_idx = smem->best_thread_index;
    ACC_HIST_TYPE sum_pre = 0;
    ACC_HIST_TYPE sum_all = 0;
    if (t >= 1 && t < num_targets) {
      const ACC_HIST_TYPE* hist_ptr =
        reinterpret_cast<const ACC_HIST_TYPE*>(smem->plane_hist[t]) + task->hist_offset;
      if (na_missing_head) {
        // Bound the replay to the exact lanes [1, min(num_bin, blockDim.x))
        // scanned by the block (critical when num_bin == blockDim.x + 1 = 257
        // with mfb_offset == 1, where lane 0 holds the synthesized MFB and
        // stored bin 255 is outside the 256-thread scan).
        const uint32_t num_bin = static_cast<uint32_t>(task->num_bin);
        const uint32_t scan_end = num_bin < blockDim.x ? num_bin : blockDim.x;
        for (uint32_t i = 1 + lane; i < scan_end; i += 16u) {
          const ACC_HIST_TYPE v = hist_ptr[i - 1];
          sum_all += v;
          if (i <= best_idx) {
            sum_pre += v;
          }
        }
      } else if (!reverse) {
        const uint32_t max_bin = feature_num_bin_minus_offset < blockDim.x ?
          feature_num_bin_minus_offset : blockDim.x;
        const uint32_t limit = best_idx + 1 < max_bin ? best_idx + 1 : max_bin;
        for (uint32_t i = lane; i < limit; i += 16u) {
          if (!task->skip_default_bin ||
              static_cast<int>(i + task->mfb_offset) != static_cast<int>(task->default_bin)) {
            sum_pre += hist_ptr[i];
          }
        }
      } else {
        const uint32_t start = static_cast<uint32_t>(task->na_as_missing);
        const uint32_t max_bin = feature_num_bin_minus_offset < blockDim.x ?
          feature_num_bin_minus_offset : blockDim.x;
        const uint32_t limit = best_idx + 1 < max_bin ? best_idx + 1 : max_bin;
        for (uint32_t i = start + lane; i < limit; i += 16u) {
          if (!task->skip_default_bin ||
              static_cast<int>(task->num_bin - 1 - i) != static_cast<int>(task->default_bin)) {
            sum_pre += hist_ptr[feature_num_bin_minus_offset - 1 - i];
          }
        }
      }
    }
    for (uint32_t delta = 8u; delta >= 1u; delta >>= 1) {
      sum_pre += __shfl_down_sync(0xffffffffu, sum_pre, delta);
      if (na_missing_head) {
        sum_all += __shfl_down_sync(0xffffffffu, sum_all, delta);
      }
    }
    if (t >= 1 && t < num_targets && lane == 0u) {
      const int64_t parent_gh_t = smem->parent_gh[t];
      ACC_HIST_TYPE prefix_acc = sum_pre;
      if (na_missing_head) {
        const int64_t default_bin_packed = parent_gh_t -
          VectorUnpackAcc<USE_16BIT_ACC_HIST, ACC_HIST_TYPE>(sum_all);
        prefix_acc = static_cast<ACC_HIST_TYPE>(
          VectorPackAcc<USE_16BIT_ACC_HIST, ACC_HIST_TYPE>(default_bin_packed) + sum_pre);
      }
      const int64_t scan_gh_t =
        VectorUnpackAcc<USE_16BIT_ACC_HIST, ACC_HIST_TYPE>(prefix_acc);
      const int64_t left_gh_t = reverse ? (parent_gh_t - scan_gh_t) : scan_gh_t;
      const int32_t left_grad_int = static_cast<int32_t>((left_gh_t & 0xffffffff00000000) >> 32);
      const int32_t right_grad_int = static_cast<int32_t>(
        ((parent_gh_t - left_gh_t) & 0xffffffff00000000) >> 32);
      const double gs_t = smem->grad_scale[t];
      const double sum_left_gradient = static_cast<double>(left_grad_int) * gs_t;
      const double sum_right_gradient = static_cast<double>(right_grad_int) * gs_t;
      const double best_lh = smem->best_sum_left_hessian;
      const double best_rh = smem->best_sum_right_hessian;
      const data_size_t best_lc = smem->best_left_count;
      const data_size_t best_rc = smem->best_right_count;
      const double left_output = CUDALeafSplits::CalculateSplittedLeafOutput<false, false>(
        sum_left_gradient, best_lh, 0.0, lambda_l2, 0.0, 0.0, best_lc, 0.0);
      const double right_output = CUDALeafSplits::CalculateSplittedLeafOutput<false, false>(
        sum_right_gradient, best_rh, 0.0, lambda_l2, 0.0, 0.0, best_rc, 0.0);
      double* payload = out->vec_payload;
      payload[kVecLeftSumGradients * num_targets + t] = sum_left_gradient;
      payload[kVecRightSumGradients * num_targets + t] = sum_right_gradient;
      payload[kVecLeftValue * num_targets + t] = left_output;
      payload[kVecRightValue * num_targets + t] = right_output;
      payload[kVecLeftGradInt * num_targets + t] = static_cast<double>(left_grad_int);
      payload[kVecRightGradInt * num_targets + t] = static_cast<double>(right_grad_int);
    }
  }
}

template <bool USE_16BIT_ACC_HIST>
__global__ void FindBestSplitsDiscretizedForLeafKernelVector(
  const int8_t* is_feature_used_bytree,
  const int num_tasks,
  const SplitFindTask* tasks,
  const CUDALeafSplitsStruct* leaf_splits_planes,
  const int num_targets,
  const bool is_larger,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  const double lambda_l2,
  const score_t* grad_scales,
  const score_t* hess_scale,
  const double hessian_ridge_quanta,
  CUDASplitInfo* cuda_best_split_info,
  const data_size_t global_num_data_in_leaf) {
  __shared__ DiscretizedVectorShared smem;
  const unsigned int task_index = blockIdx.x;
  const SplitFindTask* task = tasks + task_index;
  const unsigned int output_offset = is_larger ? (task_index + num_tasks) : task_index;
  CUDASplitInfo* out = cuda_best_split_info + output_offset;
  if (!is_feature_used_bytree[task->inner_feature_index]) {
    if (threadIdx.x == 0) {
      out->is_valid = false;
    }
    return;
  }
  using AccType = typename std::conditional<USE_16BIT_ACC_HIST, int32_t, int64_t>::type;
  FindBestSplitsDiscretizedVectorInner<AccType, USE_16BIT_ACC_HIST>(
    leaf_splits_planes, num_targets, task, min_data_in_leaf, min_sum_hessian_in_leaf,
    min_gain_to_split, lambda_l2, global_num_data_in_leaf, grad_scales, hess_scale,
    hessian_ridge_quanta, &smem, out);
}

// Batched per-level quantized vector find: grid and output layout mirror
// FindBestSplitsForLevelKernelVector.
__global__ void __launch_bounds__(NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 4)
FindBestSplitsDiscretizedForLevelKernelVector(
  const int8_t* is_feature_used_bytree,
  const int num_tasks,
  const SplitFindTask* tasks,
  const int* used_task_indices,
  const CUDAHybridPairDescriptor* pair_descs,
  const CUDALeafSplitsStruct* plane_slab,
  const int num_targets,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  const double lambda_l2,
  const score_t* grad_scales,
  const score_t* hess_scale,
  const double hessian_ridge_quanta,
  CUDASplitInfo* cuda_best_split_info) {
  __shared__ DiscretizedVectorShared smem;
  const unsigned int pair_index = blockIdx.y;
  const bool is_larger = (blockIdx.z == 1);
  const CUDAHybridPairDescriptor* desc = pair_descs + pair_index;
  if (is_larger ? !desc->larger_valid : !desc->smaller_valid) {
    return;
  }
  const CUDALeafSplitsStruct* leaf_splits_planes = plane_slab +
    (static_cast<size_t>(2 * pair_index) + (is_larger ? 1 : 0)) * static_cast<size_t>(num_targets);
  const data_size_t num_data = leaf_splits_planes[0].num_data_in_leaf;
  if (leaf_splits_planes[0].leaf_index < 0 || num_data <= min_data_in_leaf ||
      leaf_splits_planes[0].sum_of_hessians <= min_sum_hessian_in_leaf) {
    return;
  }
  const unsigned int task_index = used_task_indices == nullptr ?
    blockIdx.x : static_cast<unsigned int>(used_task_indices[blockIdx.x]);
  const SplitFindTask* task = tasks + task_index;
  CUDASplitInfo* out = cuda_best_split_info +
    pair_index * (2 * static_cast<unsigned int>(num_tasks)) +
    (is_larger ? task_index + num_tasks : task_index);
  if (!is_feature_used_bytree[task->inner_feature_index]) {
    if (threadIdx.x == 0) {
      out->is_valid = false;
    }
    return;
  }
  const uint8_t num_bits = is_larger ? desc->larger_num_bits : desc->smaller_num_bits;
  if (num_bits <= 16) {
    FindBestSplitsDiscretizedVectorInner<int32_t, true>(
      leaf_splits_planes, num_targets, task, min_data_in_leaf, min_sum_hessian_in_leaf,
      min_gain_to_split, lambda_l2, num_data, grad_scales, hess_scale,
      hessian_ridge_quanta, &smem, out);
  } else {
    FindBestSplitsDiscretizedVectorInner<int64_t, false>(
      leaf_splits_planes, num_targets, task, min_data_in_leaf, min_sum_hessian_in_leaf,
      min_gain_to_split, lambda_l2, num_data, grad_scales, hess_scale,
      hessian_ridge_quanta, &smem, out);
  }
}
#else  // !__HIP_PLATFORM_AMD__

// 1-warp-per-task quantized vector-leaf split finder (CUDA 32-lane warps).
// Zero __syncthreads(): every warp owns one independent (leaf, task) and runs
// pure warp-shuffle integer prefix scans across PPL bins/lane (PPL in {1,2,4,8}
// covering scan lengths up to 32, 64, 128, 256/257). During Pass 1, planes
// 0..T-1 accumulate certified FP32 squared-gradient sums and cache exact integer
// prefixes in zero-bank-conflict per-warp shared memory (with zero FP64 divides
// or per-target FP64 gain ops). After warp-wide FP32 gain-bound pruning, only
// surviving bins execute exact FP64 VectorPrepareRecip + VectorSplitGainWithRecip
// (for <= 8 survivors, all T targets run in parallel across lanes 0..T-1), and
// the winning split's vector payload is written directly from the cached prefix
// with zero global-memory replay.
template <typename ACC_HIST_TYPE, bool USE_16BIT_ACC_HIST, int PPL>
__device__ void FindBestSplitsDiscretizedVectorWarpInner(
  const CUDALeafSplitsStruct* leaf_splits_planes,
  const int num_targets,
  const SplitFindTask* task,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  const double lambda_l2_in,
  const data_size_t num_data,
  const score_t* grad_scales,
  const score_t* hess_scale_ptr,
  const double hessian_ridge_quanta,
  int64_t* s_pgh,
  double* s_gs,
  const hist_t** s_hist,
  typename std::conditional<USE_16BIT_ACC_HIST, int16_t, int32_t>::type* warp_prefix,
  CUDASplitInfo* out) {
  using UT = typename std::make_unsigned<ACC_HIST_TYPE>::type;
  using StoreElem = typename std::conditional<USE_16BIT_ACC_HIST, int16_t, int32_t>::type;
  using HessLoadT = typename std::conditional<USE_16BIT_ACC_HIST, uint16_t, uint32_t>::type;
  constexpr uint32_t kScanCap = static_cast<uint32_t>(32 * PPL);
  constexpr uint32_t kRowStride = kScanCap + 1u;

  const uint32_t lane = threadIdx.x & 31u;
  const double hess_scale = static_cast<double>(*hess_scale_ptr);
  const double lambda_l2 =
    hessian_ridge_quanta > 0.0 ? lambda_l2_in + hessian_ridge_quanta * hess_scale : lambda_l2_in;
  const int64_t parent_gh_hess = leaf_splits_planes[0].sum_of_gradients_hessians;
  const double sum_hessians =
    static_cast<double>(static_cast<int32_t>(parent_gh_hess & 0x00000000ffffffffLL)) * hess_scale;
  const double cnt_factor = static_cast<double>(num_data) / sum_hessians;

  const bool lane_is_target = lane < static_cast<uint32_t>(num_targets);
  double my_parent_term = 0.0;
  if (lane_is_target) {
    const int64_t pgh = leaf_splits_planes[lane].sum_of_gradients_hessians;
    const double gs = static_cast<double>(grad_scales[lane]);
    s_pgh[lane] = pgh;
    s_gs[lane] = gs;
    s_hist[lane] = leaf_splits_planes[lane].hist_in_leaf;
    const double sum_gradients_t =
      static_cast<double>(static_cast<int32_t>(static_cast<uint64_t>(pgh) >> 32)) * gs;
    my_parent_term = CUDALeafSplits::GetLeafGain<false, false>(
      sum_gradients_t, sum_hessians, 0.0, lambda_l2, 0.0, 0.0, num_data, 0.0);
  }
  __syncwarp(0xffffffffu);
  double parent_gain = 0.0;
  #pragma unroll 1
  for (int t = 0; t < num_targets; ++t) {
    parent_gain += __shfl_sync(0xffffffffu, my_parent_term, t);
  }
  const double min_gain_shift = parent_gain + min_gain_to_split;

  const bool reverse = task->reverse;
  const uint32_t num_bin = static_cast<uint32_t>(task->num_bin);
  const uint32_t mfb_offset = static_cast<uint32_t>(task->mfb_offset);
  const uint32_t fnb = num_bin - mfb_offset;
  const uint32_t na = static_cast<uint32_t>(task->na_as_missing);
  const bool na_missing_head = (!reverse && task->na_as_missing && mfb_offset == 1u);
  const bool skip_default = task->skip_default_bin;
  const int default_bin = static_cast<int>(task->default_bin);
  const uint32_t base_pos = lane * static_cast<uint32_t>(PPL);
  const uint32_t hist_offset = task->hist_offset;

  // Helper to scan one plane across the warp (pure __shfl_up_sync, zero __syncthreads).
  auto scan_plane = [&](const ACC_HIST_TYPE* hist_ptr, const int64_t pgh_t, UT (&acc_out)[PPL]) {
    UT run = 0;
    #pragma unroll
    for (int i = 0; i < PPL; ++i) {
      const uint32_t pos = base_pos + static_cast<uint32_t>(i);
      const bool skip_sum = skip_default && (reverse
        ? (static_cast<int>(num_bin) - 1 - static_cast<int>(pos) == default_bin)
        : (static_cast<int>(pos + mfb_offset) == default_bin));
      int read_bin = -1;
      if (!reverse) {
        if (na_missing_head) {
          if (pos < num_bin && pos > 0u) {
            read_bin = static_cast<int>(pos) - 1;
          }
        } else if (pos < fnb && !skip_sum) {
          read_bin = static_cast<int>(pos);
        }
      } else {
        if (pos >= na && pos < fnb && !skip_sum) {
          read_bin = static_cast<int>(fnb - 1u - pos);
        }
      }
      const UT val = (read_bin >= 0) ? static_cast<UT>(hist_ptr[hist_offset + static_cast<uint32_t>(read_bin)]) : static_cast<UT>(0);
      run += val;
      acc_out[i] = run;
    }
    UT incl = run;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1) {
      const UT y = __shfl_up_sync(0xffffffffu, incl, d);
      if (lane >= d) {
        incl += y;
      }
    }
    UT excl = incl - run;
    if (na_missing_head) {
      const UT sum_non_default = __shfl_sync(0xffffffffu, incl, 31);
      const int64_t default_bin_packed = pgh_t -
        VectorUnpackAcc<USE_16BIT_ACC_HIST, ACC_HIST_TYPE>(static_cast<ACC_HIST_TYPE>(sum_non_default));
      const UT bin0 = static_cast<UT>(
        VectorPackAcc<USE_16BIT_ACC_HIST, ACC_HIST_TYPE>(default_bin_packed));
      excl += bin0;
    }
    #pragma unroll
    for (int i = 0; i < PPL; ++i) {
      acc_out[i] += excl;
    }
  };

  // Pass 1, Plane 0: shared hessian + target 0 gradient.
  UT v0[PPL];
  scan_plane(reinterpret_cast<const ACC_HIST_TYPE*>(s_hist[0]), parent_gh_hess, v0);

  uint32_t valid_mask = 0u;
  uint32_t bounds_ok_mask = 0u;
  float dl32[PPL];
  float dr32[PPL];
  float sum_gl2[PPL];
  float sum_gr2[PPL];
  const float gs0_f = __double2float_rn(s_gs[0]);
  const bool prune_cfg_ok = (lambda_l2 >= 0.0 && min_gain_shift >= 0.0 && isfinite(min_gain_shift));

  #pragma unroll
  for (int i = 0; i < PPL; ++i) {
    dl32[i] = 1.0f;
    dr32[i] = 1.0f;
    sum_gl2[i] = 0.0f;
    sum_gr2[i] = 0.0f;
    const ACC_HIST_TYPE acc_0 = static_cast<ACC_HIST_TYPE>(v0[i]);
    const uint32_t scan_hess_u32 = VecExtractHessUint<USE_16BIT_ACC_HIST, ACC_HIST_TYPE>(acc_0);
    const int32_t scan_grad_0 = VecExtractGradInt<USE_16BIT_ACC_HIST, ACC_HIST_TYPE>(acc_0);
    const uint32_t slot = static_cast<uint32_t>(i) * 32u + lane;
    warp_prefix[slot] = static_cast<StoreElem>(scan_hess_u32);
    warp_prefix[kRowStride + slot] = static_cast<StoreElem>(scan_grad_0);

    const uint32_t pos = base_pos + static_cast<uint32_t>(i);
    const bool skip_sum = skip_default && (reverse
      ? (static_cast<int>(num_bin) - 1 - static_cast<int>(pos) == default_bin)
      : (static_cast<int>(pos + mfb_offset) == default_bin));
    const bool in_range = reverse
      ? (pos >= na && pos + 2u <= num_bin && !skip_sum)
      : (pos + 2u <= (na_missing_head ? num_bin : fnb) && !skip_sum);
    if (in_range) {
      const int64_t scan_gh0 = VecPackGradHess64(scan_grad_0, scan_hess_u32);
      const int64_t other_gh0 = parent_gh_hess - scan_gh0;
      double sum_left_hessian = 0.0;
      double sum_right_hessian = 0.0;
      data_size_t left_count = 0;
      data_size_t right_count = 0;
      if (reverse) {
        sum_right_hessian =
          static_cast<double>(static_cast<int32_t>(scan_gh0 & 0x00000000ffffffffLL)) * hess_scale;
        right_count = static_cast<data_size_t>(CUDARoundInt(sum_right_hessian * cnt_factor));
        sum_left_hessian =
          static_cast<double>(static_cast<int32_t>(other_gh0 & 0x00000000ffffffffLL)) * hess_scale;
        left_count = num_data - right_count;
      } else {
        sum_left_hessian =
          static_cast<double>(static_cast<int32_t>(scan_gh0 & 0x00000000ffffffffLL)) * hess_scale;
        left_count = static_cast<data_size_t>(CUDARoundInt(sum_left_hessian * cnt_factor));
        sum_right_hessian =
          static_cast<double>(static_cast<int32_t>(other_gh0 & 0x00000000ffffffffLL)) * hess_scale;
        right_count = num_data - left_count;
      }
      if (sum_left_hessian >= min_sum_hessian_in_leaf && left_count >= min_data_in_leaf &&
          sum_right_hessian >= min_sum_hessian_in_leaf && right_count >= min_data_in_leaf) {
        valid_mask |= (1u << i);
        if (prune_cfg_ok) {
          const double left_denom = (sum_left_hessian + kEpsilon) + lambda_l2;
          const double right_denom = (sum_right_hessian + kEpsilon) + lambda_l2;
          const float dl = __double2float_rn(left_denom);
          const float dr = __double2float_rn(right_denom);
          dl32[i] = dl;
          dr32[i] = dr;
          const int32_t other_grad_0 = static_cast<int32_t>(static_cast<uint64_t>(other_gh0) >> 32);
          const float sg0 = __fmul_rn(__int2float_rn(scan_grad_0), gs0_f);
          const float og0 = __fmul_rn(__int2float_rn(other_grad_0), gs0_f);
          const float gl = reverse ? og0 : sg0;
          const float gr = reverse ? sg0 : og0;
          if (dl >= kVecBoundMinDenom && dl <= kVecBoundMaxDenom &&
              dr >= kVecBoundMinDenom && dr <= kVecBoundMaxDenom &&
              fabsf(gl) <= kVecBoundMaxGrad && fabsf(gr) <= kVecBoundMaxGrad) {
            bounds_ok_mask |= (1u << i);
            sum_gl2[i] = __fmul_rn(gl, gl);
            sum_gr2[i] = __fmul_rn(gr, gr);
          }
        }
      }
    }
  }

  // If no bin in the entire task passes min_data/min_hessian gates, exit early
  // before scanning planes 1..T-1!
  if (!__any_sync(0xffffffffu, valid_mask != 0u)) {
    if (lane == 0u) {
      out->is_valid = false;
    }
    return;
  }

  // Pass 1, Planes 1..T-1: pure integer warp scan + FP32 squared-gradient sum.
  // Zero FP64 operations and zero __syncthreads() in this loop.
  #pragma unroll 1
  for (int t = 1; t < num_targets; ++t) {
    const int64_t pgh_t = s_pgh[t];
    const float gs_t_f = __double2float_rn(s_gs[t]);
    UT vt[PPL];
    scan_plane(reinterpret_cast<const ACC_HIST_TYPE*>(s_hist[t]), pgh_t, vt);
    StoreElem* row_t = warp_prefix + static_cast<uint32_t>(1 + t) * kRowStride;
    #pragma unroll
    for (int i = 0; i < PPL; ++i) {
      const ACC_HIST_TYPE acc_t = static_cast<ACC_HIST_TYPE>(vt[i]);
      const int32_t scan_grad_t = VecExtractGradInt<USE_16BIT_ACC_HIST, ACC_HIST_TYPE>(acc_t);
      const uint32_t slot = static_cast<uint32_t>(i) * 32u + lane;
      row_t[slot] = static_cast<StoreElem>(scan_grad_t);
      if ((bounds_ok_mask >> i) & 1u) {
        const uint32_t scan_hess_u32 = VecExtractHessUint<USE_16BIT_ACC_HIST, ACC_HIST_TYPE>(acc_t);
        const int64_t scan_gh_t = VecPackGradHess64(scan_grad_t, scan_hess_u32);
        const int64_t other_gh_t = pgh_t - scan_gh_t;
        const int32_t other_grad_t = static_cast<int32_t>(static_cast<uint64_t>(other_gh_t) >> 32);
        const float sgt = __fmul_rn(__int2float_rn(scan_grad_t), gs_t_f);
        const float ogt = __fmul_rn(__int2float_rn(other_grad_t), gs_t_f);
        const float gl = reverse ? ogt : sgt;
        const float gr = reverse ? sgt : ogt;
        if (fabsf(gl) <= kVecBoundMaxGrad && fabsf(gr) <= kVecBoundMaxGrad) {
          sum_gl2[i] = __fmaf_rn(gl, gl, sum_gl2[i]);
          sum_gr2[i] = __fmaf_rn(gr, gr, sum_gr2[i]);
        } else {
          bounds_ok_mask &= ~(1u << i);
        }
      }
    }
  }

  // Certified FP32 gain-bound pruning across the warp.
  uint32_t surv_mask = valid_mask;
  if (prune_cfg_ok) {
    float lane_best_lo = -INFINITY;
    float up[PPL];
    #pragma unroll
    for (int i = 0; i < PPL; ++i) {
      up[i] = INFINITY;
      if ((bounds_ok_mask >> i) & 1u) {
        float lo = -INFINITY;
        float hi = INFINITY;
        VectorGainBoundsFromSqF32(sum_gl2[i], sum_gr2[i], dl32[i], dr32[i], &lo, &hi);
        up[i] = hi;
        lane_best_lo = fmaxf(lane_best_lo, lo);
      }
    }
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1) {
      lane_best_lo = fmaxf(lane_best_lo, __shfl_xor_sync(0xffffffffu, lane_best_lo, off));
    }
    const float cut = VectorPruneCutoffF32(min_gain_shift, lane_best_lo);
    #pragma unroll
    for (int i = 0; i < PPL; ++i) {
      if (((surv_mask >> i) & 1u) && up[i] < cut) {
        surv_mask &= ~(1u << i);
      }
    }
  }

  // Count total surviving candidate bins across the warp.
  int total_surv = __popc(surv_mask);
  #pragma unroll
  for (uint32_t off = 16u; off > 0u; off >>= 1) {
    total_surv += __shfl_xor_sync(0xffffffffu, total_surv, off);
  }
  if (total_surv == 0) {
    if (lane == 0u) {
      out->is_valid = false;
    }
    return;
  }
  __syncwarp(0xffffffffu);

  // Pass 2: exact FP64 split-gain evaluation on surviving bins only.
  bool best_found = false;
  double best_gain = kMinScore;
  uint32_t best_pos = 0u;

  if (total_surv <= kVecMaxParallelTargetSurv) {
    // Common case (1..8 survivors): iterate surviving positions in strictly
    // ascending order, evaluating all T targets in parallel across lanes 0..T-1.
    const int64_t my_pgh = lane_is_target ? s_pgh[lane] : 0LL;
    const double my_gs = lane_is_target ? static_cast<double>(s_gs[lane]) : 0.0;
    uint32_t active_lanes = __ballot_sync(0xffffffffu, surv_mask != 0u);
    while (active_lanes != 0u) {
      const uint32_t owner_lane = static_cast<uint32_t>(__ffs(active_lanes) - 1);
      active_lanes &= active_lanes - 1u;
      uint32_t owner_mask = __shfl_sync(0xffffffffu, surv_mask, owner_lane);
      while (owner_mask != 0u) {
        const uint32_t slot_i = static_cast<uint32_t>(__ffs(owner_mask) - 1);
        owner_mask &= owner_mask - 1u;
        const uint32_t pos = owner_lane * static_cast<uint32_t>(PPL) + slot_i;
        const uint32_t sidx = slot_i * 32u + owner_lane;
        const uint32_t scan_hess_u32 = static_cast<uint32_t>(static_cast<HessLoadT>(warp_prefix[sidx]));
        double left_denom = 0.0;
        double right_denom = 0.0;
        double inv_left_denom = 0.0;
        double inv_right_denom = 0.0;
        int left_safe_i = 0;
        int right_safe_i = 0;
        if (lane == 0u) {
          const int64_t scan_gh0 = VecPackGradHess64(
            static_cast<int32_t>(warp_prefix[kRowStride + sidx]), scan_hess_u32);
          const int64_t other_gh0 = parent_gh_hess - scan_gh0;
          const double scan_h =
            static_cast<double>(static_cast<int32_t>(scan_gh0 & 0x00000000ffffffffLL)) * hess_scale;
          const double other_h =
            static_cast<double>(static_cast<int32_t>(other_gh0 & 0x00000000ffffffffLL)) * hess_scale;
          const double sl_h = reverse ? other_h : scan_h;
          const double sr_h = reverse ? scan_h : other_h;
          left_denom = (sl_h + kEpsilon) + lambda_l2;
          right_denom = (sr_h + kEpsilon) + lambda_l2;
          bool ls = false;
          bool rs = false;
          VectorPrepareRecip(left_denom, &inv_left_denom, &ls);
          VectorPrepareRecip(right_denom, &inv_right_denom, &rs);
          left_safe_i = ls ? 1 : 0;
          right_safe_i = rs ? 1 : 0;
        }
        left_denom = __shfl_sync(0xffffffffu, left_denom, 0);
        right_denom = __shfl_sync(0xffffffffu, right_denom, 0);
        inv_left_denom = __shfl_sync(0xffffffffu, inv_left_denom, 0);
        inv_right_denom = __shfl_sync(0xffffffffu, inv_right_denom, 0);
        const bool left_denom_safe = (__shfl_sync(0xffffffffu, left_safe_i, 0) != 0);
        const bool right_denom_safe = (__shfl_sync(0xffffffffu, right_safe_i, 0) != 0);
        double target_gain = 0.0;
        if (lane_is_target) {
          const int32_t scan_grad_t = static_cast<int32_t>(
            warp_prefix[(1u + lane) * kRowStride + sidx]);
          const int64_t scan_gh_t = VecPackGradHess64(scan_grad_t, scan_hess_u32);
          const int64_t other_gh_t = my_pgh - scan_gh_t;
          const double scan_grad = static_cast<double>(scan_grad_t) * my_gs;
          const double other_grad =
            static_cast<double>(static_cast<int32_t>(static_cast<uint64_t>(other_gh_t) >> 32)) * my_gs;
          const double sl_g = reverse ? other_grad : scan_grad;
          const double sr_g = reverse ? scan_grad : other_grad;
          target_gain = VectorSplitGainWithRecip(
            sl_g, left_denom, inv_left_denom, left_denom_safe,
            sr_g, right_denom, inv_right_denom, right_denom_safe);
        }
        double current_gain = 0.0;
        #pragma unroll 1
        for (int t = 0; t < num_targets; ++t) {
          current_gain += __shfl_sync(0xffffffffu, target_gain, t);
        }
        if (lane == 0u && current_gain > min_gain_shift) {
          const double gain = current_gain - min_gain_shift;
          if (!best_found || gain > best_gain) {
            best_found = true;
            best_gain = gain;
            best_pos = pos;
          }
        }
      }
    }
    best_found = (__shfl_sync(0xffffffffu, static_cast<int>(best_found), 0) != 0);
    best_gain = __shfl_sync(0xffffffffu, best_gain, 0);
    best_pos = __shfl_sync(0xffffffffu, best_pos, 0);
  } else {
    // Rare plateau/tie fallback (> 8 survivors): each lane evaluates its own
    // surviving slots in ascending position order, then warp-reduces.
    uint32_t rem = surv_mask;
    while (rem != 0u) {
      const uint32_t slot_i = static_cast<uint32_t>(__ffs(rem) - 1);
      rem &= rem - 1u;
      const uint32_t pos = base_pos + slot_i;
      const uint32_t sidx = slot_i * 32u + lane;
      const uint32_t scan_hess_u32 = static_cast<uint32_t>(static_cast<HessLoadT>(warp_prefix[sidx]));
      const int64_t scan_gh0 = VecPackGradHess64(
        static_cast<int32_t>(warp_prefix[kRowStride + sidx]), scan_hess_u32);
      const int64_t other_gh0 = parent_gh_hess - scan_gh0;
      const double scan_h =
        static_cast<double>(static_cast<int32_t>(scan_gh0 & 0x00000000ffffffffLL)) * hess_scale;
      const double other_h =
        static_cast<double>(static_cast<int32_t>(other_gh0 & 0x00000000ffffffffLL)) * hess_scale;
      const double sl_h = reverse ? other_h : scan_h;
      const double sr_h = reverse ? scan_h : other_h;
      const double left_denom = (sl_h + kEpsilon) + lambda_l2;
      const double right_denom = (sr_h + kEpsilon) + lambda_l2;
      double inv_left_denom = 0.0;
      double inv_right_denom = 0.0;
      bool left_denom_safe = false;
      bool right_denom_safe = false;
      VectorPrepareRecip(left_denom, &inv_left_denom, &left_denom_safe);
      VectorPrepareRecip(right_denom, &inv_right_denom, &right_denom_safe);
      double current_gain = 0.0;
      #pragma unroll 1
      for (int t = 0; t < num_targets; ++t) {
        const int32_t scan_grad_t = static_cast<int32_t>(
          warp_prefix[static_cast<uint32_t>(1 + t) * kRowStride + sidx]);
        const int64_t scan_gh_t = VecPackGradHess64(scan_grad_t, scan_hess_u32);
        const int64_t other_gh_t = s_pgh[t] - scan_gh_t;
        const double gs_t = static_cast<double>(s_gs[t]);
        const double scan_grad = static_cast<double>(scan_grad_t) * gs_t;
        const double other_grad =
          static_cast<double>(static_cast<int32_t>(static_cast<uint64_t>(other_gh_t) >> 32)) * gs_t;
        const double sl_g = reverse ? other_grad : scan_grad;
        const double sr_g = reverse ? scan_grad : other_grad;
        current_gain += VectorSplitGainWithRecip(
          sl_g, left_denom, inv_left_denom, left_denom_safe,
          sr_g, right_denom, inv_right_denom, right_denom_safe);
      }
      if (current_gain > min_gain_shift) {
        const double gain = current_gain - min_gain_shift;
        if (!best_found || gain > best_gain) {
          best_found = true;
          best_gain = gain;
          best_pos = pos;
        }
      }
    }
    VecWarpReduceBestThreshold(&best_found, &best_gain, &best_pos);
  }

  if (!best_found) {
    if (lane == 0u) {
      out->is_valid = false;
    }
    return;
  }

  // Pass 3: parallel winner write-out across lanes 0..T-1 directly from the
  // cached shared prefix (zero global-memory replay!).
  if (lane_is_target) {
    const int t = static_cast<int>(lane);
    const uint32_t best_sidx = VecWarpSlotIdx<PPL>(best_pos);
    const uint32_t scan_hess_u32 = static_cast<uint32_t>(static_cast<HessLoadT>(warp_prefix[best_sidx]));
    const int32_t scan_grad_t = static_cast<int32_t>(warp_prefix[(1u + lane) * kRowStride + best_sidx]);
    const int64_t scan_gh_t = VecPackGradHess64(scan_grad_t, scan_hess_u32);
    const int64_t parent_gh_t = s_pgh[t];
    const int64_t left_gh_t = reverse ? (parent_gh_t - scan_gh_t) : scan_gh_t;
    const int64_t right_gh_t = parent_gh_t - left_gh_t;
    double best_lh = 0.0;
    double best_rh = 0.0;
    data_size_t best_lc = 0;
    data_size_t best_rc = 0;
    if (reverse) {
      best_rh = static_cast<double>(static_cast<int32_t>(scan_gh_t & 0x00000000ffffffffLL)) * hess_scale;
      best_rc = static_cast<data_size_t>(CUDARoundInt(best_rh * cnt_factor));
      best_lh = static_cast<double>(static_cast<int32_t>(left_gh_t & 0x00000000ffffffffLL)) * hess_scale;
      best_lc = num_data - best_rc;
    } else {
      best_lh = static_cast<double>(static_cast<int32_t>(scan_gh_t & 0x00000000ffffffffLL)) * hess_scale;
      best_lc = static_cast<data_size_t>(CUDARoundInt(best_lh * cnt_factor));
      best_rh = static_cast<double>(static_cast<int32_t>(right_gh_t & 0x00000000ffffffffLL)) * hess_scale;
      best_rc = num_data - best_lc;
    }
    const int32_t left_grad_int = static_cast<int32_t>(static_cast<uint64_t>(left_gh_t) >> 32);
    const int32_t right_grad_int = static_cast<int32_t>(static_cast<uint64_t>(right_gh_t) >> 32);
    const double gs_t = static_cast<double>(s_gs[t]);
    const double sum_left_gradient = static_cast<double>(left_grad_int) * gs_t;
    const double sum_right_gradient = static_cast<double>(right_grad_int) * gs_t;
    const double left_output = CUDALeafSplits::CalculateSplittedLeafOutput<false, false>(
      sum_left_gradient, best_lh, 0.0, lambda_l2, 0.0, 0.0, best_lc, 0.0);
    const double right_output = CUDALeafSplits::CalculateSplittedLeafOutput<false, false>(
      sum_right_gradient, best_rh, 0.0, lambda_l2, 0.0, 0.0, best_rc, 0.0);
    double* payload = out->vec_payload;
    payload[kVecLeftSumGradients * num_targets + t] = sum_left_gradient;
    payload[kVecRightSumGradients * num_targets + t] = sum_right_gradient;
    payload[kVecLeftValue * num_targets + t] = left_output;
    payload[kVecRightValue * num_targets + t] = right_output;
    payload[kVecLeftGradInt * num_targets + t] = static_cast<double>(left_grad_int);
    payload[kVecRightGradInt * num_targets + t] = static_cast<double>(right_grad_int);
    if (t == 0) {
      out->is_valid = true;
      out->threshold = VecThresholdFromPos(task, reverse, na_missing_head, best_pos);
      out->gain = best_gain * task->penalty;
      out->default_left = task->assume_out_default_left;
      out->num_vec_targets = num_targets;
      out->left_sum_hessians = best_lh;
      out->right_sum_hessians = best_rh;
      out->left_count = best_lc;
      out->right_count = best_rc;
      out->left_sum_of_gradients_hessians = left_gh_t;
      out->right_sum_of_gradients_hessians = right_gh_t;
      out->left_sum_gradients = sum_left_gradient;
      out->right_sum_gradients = sum_right_gradient;
      out->left_value = left_output;
      out->right_value = right_output;
      out->left_gain = CUDALeafSplits::GetLeafGainGivenOutput<false>(
        sum_left_gradient, best_lh, 0.0, lambda_l2, left_output);
      out->right_gain = CUDALeafSplits::GetLeafGainGivenOutput<false>(
        sum_right_gradient, best_rh, 0.0, lambda_l2, right_output);
    }
  }
}

template <bool USE_16BIT_ACC_HIST, int PPL>
__global__ void __launch_bounds__((PPL == 1 ? 256 : 128), (PPL <= 2 ? 4 : 2))
FindBestSplitsDiscretizedForLeafKernelVectorWarp(
  const int8_t* is_feature_used_bytree,
  const int num_tasks,
  const SplitFindTask* tasks,
  const CUDALeafSplitsStruct* leaf_splits_planes,
  const int num_targets,
  const bool is_larger,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  const double lambda_l2,
  const score_t* grad_scales,
  const score_t* hess_scale,
  const double hessian_ridge_quanta,
  CUDASplitInfo* cuda_best_split_info,
  const data_size_t global_num_data_in_leaf) {
  constexpr int kMaxWarps = (PPL == 1) ? 8 : 4;
  constexpr uint32_t kRowStride = static_cast<uint32_t>(32 * PPL) + 1u;
  extern __shared__ int32_t dyn_smem[];
  __shared__ int64_t s_pgh[kMaxWarps][kMaxVectorTargets];
  __shared__ double s_gs[kMaxWarps][kMaxVectorTargets];
  __shared__ const hist_t* s_hist[kMaxWarps][kMaxVectorTargets];

  const uint32_t warp_id = threadIdx.x >> 5;
  const uint32_t num_warps = blockDim.x >> 5;
  const uint32_t task_index = blockIdx.x * num_warps + warp_id;
  if (task_index >= static_cast<uint32_t>(num_tasks)) {
    return;
  }
  const SplitFindTask* task = tasks + task_index;
  const unsigned int output_offset = is_larger ? (task_index + static_cast<uint32_t>(num_tasks)) : task_index;
  CUDASplitInfo* out = cuda_best_split_info + output_offset;
  if (!is_feature_used_bytree[task->inner_feature_index]) {
    if ((threadIdx.x & 31u) == 0u) {
      out->is_valid = false;
    }
    return;
  }
  using AccType = typename std::conditional<USE_16BIT_ACC_HIST, int32_t, int64_t>::type;
  using StoreElem = typename std::conditional<USE_16BIT_ACC_HIST, int16_t, int32_t>::type;
  const size_t warp_elems = static_cast<size_t>(num_targets + 1) * kRowStride;
  StoreElem* warp_prefix = reinterpret_cast<StoreElem*>(dyn_smem) + warp_id * warp_elems;
  FindBestSplitsDiscretizedVectorWarpInner<AccType, USE_16BIT_ACC_HIST, PPL>(
    leaf_splits_planes, num_targets, task, min_data_in_leaf, min_sum_hessian_in_leaf,
    min_gain_to_split, lambda_l2, global_num_data_in_leaf, grad_scales, hess_scale,
    hessian_ridge_quanta, s_pgh[warp_id], s_gs[warp_id], s_hist[warp_id], warp_prefix, out);
}

template <int PPL>
__global__ void __launch_bounds__((PPL == 1 ? 256 : 128), (PPL <= 2 ? 4 : 2))
FindBestSplitsDiscretizedForLevelKernelVectorWarp(
  const int8_t* is_feature_used_bytree,
  const int num_tasks,
  const int num_active_tasks,
  const SplitFindTask* tasks,
  const int* used_task_indices,
  const CUDAHybridPairDescriptor* pair_descs,
  const CUDALeafSplitsStruct* plane_slab,
  const int num_targets,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  const double lambda_l2,
  const score_t* grad_scales,
  const score_t* hess_scale,
  const double hessian_ridge_quanta,
  CUDASplitInfo* cuda_best_split_info) {
  constexpr int kMaxWarps = (PPL == 1) ? 8 : 4;
  constexpr uint32_t kRowStride = static_cast<uint32_t>(32 * PPL) + 1u;
  extern __shared__ int32_t dyn_smem[];
  __shared__ int64_t s_pgh[kMaxWarps][kMaxVectorTargets];
  __shared__ double s_gs[kMaxWarps][kMaxVectorTargets];
  __shared__ const hist_t* s_hist[kMaxWarps][kMaxVectorTargets];

  const unsigned int pair_index = blockIdx.y;
  const bool is_larger = (blockIdx.z == 1);
  const CUDAHybridPairDescriptor* desc = pair_descs + pair_index;
  if (is_larger ? !desc->larger_valid : !desc->smaller_valid) {
    return;
  }
  const CUDALeafSplitsStruct* leaf_splits_planes = plane_slab +
    (static_cast<size_t>(2 * pair_index) + (is_larger ? 1 : 0)) * static_cast<size_t>(num_targets);
  const data_size_t num_data = leaf_splits_planes[0].num_data_in_leaf;
  if (leaf_splits_planes[0].leaf_index < 0 || num_data <= min_data_in_leaf ||
      leaf_splits_planes[0].sum_of_hessians <= min_sum_hessian_in_leaf) {
    return;
  }
  const uint32_t warp_id = threadIdx.x >> 5;
  const uint32_t num_warps = blockDim.x >> 5;
  const uint32_t task_slot = blockIdx.x * num_warps + warp_id;
  if (task_slot >= static_cast<uint32_t>(num_active_tasks)) {
    return;
  }
  const unsigned int task_index = used_task_indices == nullptr ?
    task_slot : static_cast<unsigned int>(used_task_indices[task_slot]);
  const SplitFindTask* task = tasks + task_index;
  CUDASplitInfo* out = cuda_best_split_info +
    pair_index * (2 * static_cast<unsigned int>(num_tasks)) +
    (is_larger ? task_index + static_cast<unsigned int>(num_tasks) : task_index);
  if (!is_feature_used_bytree[task->inner_feature_index]) {
    if ((threadIdx.x & 31u) == 0u) {
      out->is_valid = false;
    }
    return;
  }
  const size_t warp_elems = static_cast<size_t>(num_targets + 1) * kRowStride;
  const uint8_t num_bits = is_larger ? desc->larger_num_bits : desc->smaller_num_bits;
  if (num_bits <= 16) {
    int16_t* warp_prefix = reinterpret_cast<int16_t*>(dyn_smem) + warp_id * warp_elems;
    FindBestSplitsDiscretizedVectorWarpInner<int32_t, true, PPL>(
      leaf_splits_planes, num_targets, task, min_data_in_leaf, min_sum_hessian_in_leaf,
      min_gain_to_split, lambda_l2, num_data, grad_scales, hess_scale,
      hessian_ridge_quanta, s_pgh[warp_id], s_gs[warp_id], s_hist[warp_id], warp_prefix, out);
  } else {
    int32_t* warp_prefix = dyn_smem + warp_id * warp_elems;
    FindBestSplitsDiscretizedVectorWarpInner<int64_t, false, PPL>(
      leaf_splits_planes, num_targets, task, min_data_in_leaf, min_sum_hessian_in_leaf,
      min_gain_to_split, lambda_l2, num_data, grad_scales, hess_scale,
      hessian_ridge_quanta, s_pgh[warp_id], s_gs[warp_id], s_hist[warp_id], warp_prefix, out);
  }
}

// 1-warp-per-task non-quantized vector-leaf split finder for narrow numerical
// features (scan_len <= 32 -> PPL=1, scan_len <= 64 -> PPL=2). Preserves the
// exact CPU-order sequential fp64 prefix folds (lanes 0..T fold rows 0..T in
// parallel inside the warp) with zero __syncthreads(), certified FP32 gain-
// bound pruning, and parallel-across-targets survivor evaluation.
template <int PPL>
__device__ void FindBestSplitsVectorWarpInner(
  const CUDALeafSplitsStruct* leaf_splits_planes,
  const int num_targets,
  const SplitFindTask* task,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  const double lambda_l2,
  const data_size_t num_data,
  double* s_parent_grad,
  const hist_t** s_hist,
  double* warp_rows,
  CUDASplitInfo* out) {
  constexpr uint32_t kScanCap = static_cast<uint32_t>(32 * PPL);
  constexpr uint32_t kRowStride = kScanCap + 1u;
  const uint32_t lane = threadIdx.x & 31u;
  const double sum_hessians = leaf_splits_planes[0].sum_of_hessians + 2 * kEpsilon;
  const double cnt_factor = static_cast<double>(num_data) / sum_hessians;

  const bool lane_is_target = lane < static_cast<uint32_t>(num_targets);
  double my_parent_term = 0.0;
  double my_parent_grad = 0.0;
  if (lane_is_target) {
    my_parent_grad = leaf_splits_planes[lane].sum_of_gradients;
    s_parent_grad[lane] = my_parent_grad;
    s_hist[lane] = leaf_splits_planes[lane].hist_in_leaf;
    my_parent_term = CUDALeafSplits::GetLeafGain<false, false>(
      my_parent_grad, sum_hessians, 0.0, lambda_l2, 0.0, 0.0, num_data, 0.0);
  }
  __syncwarp(0xffffffffu);
  double parent_gain = 0.0;
  #pragma unroll 1
  for (int t = 0; t < num_targets; ++t) {
    parent_gain += __shfl_sync(0xffffffffu, my_parent_term, t);
  }
  const double min_gain_shift = parent_gain + min_gain_to_split;

  const bool reverse = task->reverse;
  const uint32_t num_bin = static_cast<uint32_t>(task->num_bin);
  const uint32_t mfb_offset = static_cast<uint32_t>(task->mfb_offset);
  const uint32_t fnb = num_bin - mfb_offset;
  const uint32_t na = static_cast<uint32_t>(task->na_as_missing);
  const bool na_missing_head = (!reverse && task->na_as_missing && mfb_offset == 1u);
  const bool skip_default = task->skip_default_bin;
  const int default_bin = static_cast<int>(task->default_bin);
  const uint32_t base_pos = lane * static_cast<uint32_t>(PPL);
  const uint32_t feat_base = task->hist_offset << 1;

  data_size_t cnt_prefix[PPL];
  data_size_t run_c = 0;
  #pragma unroll
  for (int i = 0; i < PPL; ++i) {
    const uint32_t pos = base_pos + static_cast<uint32_t>(i);
    const bool skip_sum = skip_default && (reverse
      ? (static_cast<int>(num_bin) - 1 - static_cast<int>(pos) == default_bin)
      : (static_cast<int>(pos + mfb_offset) == default_bin));
    int read_bin = -1;
    if (!reverse) {
      if (na_missing_head) {
        if (pos < num_bin && pos > 0u) {
          read_bin = static_cast<int>(pos) - 1;
        }
      } else if (pos < fnb && !skip_sum) {
        read_bin = static_cast<int>(pos);
      }
    } else {
      if (pos >= na && pos < fnb && !skip_sum) {
        read_bin = static_cast<int>(fnb - 1u - pos);
      }
    }
    double h_val = 0.0;
    if (read_bin >= 0) {
      const uint32_t elem_offset = feat_base + (static_cast<uint32_t>(read_bin) << 1);
      h_val = s_hist[0][elem_offset + 1u];
      #pragma unroll 1
      for (int t = 0; t < num_targets; ++t) {
        warp_rows[static_cast<uint32_t>(1 + t) * kRowStride + pos] = s_hist[t][elem_offset];
      }
    } else {
      #pragma unroll 1
      for (int t = 0; t < num_targets; ++t) {
        warp_rows[static_cast<uint32_t>(1 + t) * kRowStride + pos] = 0.0;
      }
    }
    warp_rows[pos] = h_val;
    const data_size_t c = static_cast<data_size_t>(CUDARoundInt(h_val * cnt_factor));
    run_c += c;
    cnt_prefix[i] = run_c;
  }

  data_size_t incl_c = run_c;
  #pragma unroll
  for (uint32_t d = 1u; d < 32u; d <<= 1) {
    const data_size_t y = __shfl_up_sync(0xffffffffu, incl_c, d);
    if (lane >= d) {
      incl_c += y;
    }
  }
  data_size_t excl_c = incl_c - run_c;
  if (na_missing_head) {
    const data_size_t cnt_non_default = __shfl_sync(0xffffffffu, incl_c, 31);
    excl_c += (num_data - cnt_non_default);
  }
  #pragma unroll
  for (int i = 0; i < PPL; ++i) {
    cnt_prefix[i] += excl_c;
  }
  __syncwarp(0xffffffffu);

  // Exact CPU-order sequential prefix fold over row 0 (hessian) and rows 1..T
  // (per-target gradients), one warp lane per stream.
  if (lane <= static_cast<uint32_t>(num_targets)) {
    const int row = static_cast<int>(lane);
    double* row_buffer = warp_rows + static_cast<uint32_t>(row) * kRowStride;
    const uint32_t bound = num_bin < kScanCap ? num_bin : kScanCap;
    if (na_missing_head) {
      double acc0 = (row == 0) ? (sum_hessians - kEpsilon) : s_parent_grad[row - 1];
      for (uint32_t i = 1u; i < bound; ++i) {
        acc0 -= row_buffer[i];
      }
      row_buffer[0] = acc0;
    } else if (row == 0) {
      row_buffer[0] += kEpsilon;
    }
    double acc = row_buffer[0];
    for (uint32_t i = 1u; i < bound; ++i) {
      acc += row_buffer[i];
      row_buffer[i] = acc;
    }
  }
  __syncwarp(0xffffffffu);

  // Candidate gate + Certified FP32 gain-bound pruning.
  uint32_t valid_mask = 0u;
  float up[PPL];
  float lane_best_lo = -INFINITY;
  const bool prune_cfg_ok = (lambda_l2 >= 0.0 && min_gain_shift >= 0.0 && isfinite(min_gain_shift));

  #pragma unroll
  for (int i = 0; i < PPL; ++i) {
    up[i] = INFINITY;
    const uint32_t pos = base_pos + static_cast<uint32_t>(i);
    const bool skip_sum = skip_default && (reverse
      ? (static_cast<int>(num_bin) - 1 - static_cast<int>(pos) == default_bin)
      : (static_cast<int>(pos + mfb_offset) == default_bin));
    const bool in_range = reverse
      ? (pos >= na && pos + 2u <= num_bin && !skip_sum)
      : (pos + 2u <= (na_missing_head ? num_bin : fnb) && !skip_sum);
    if (in_range) {
      const double lh = warp_rows[pos];
      const double sl_h = reverse ? (sum_hessians - lh) : lh;
      const double sr_h = reverse ? lh : (sum_hessians - lh);
      const data_size_t lc = reverse ? (num_data - cnt_prefix[i]) : cnt_prefix[i];
      const data_size_t rc = reverse ? cnt_prefix[i] : (num_data - cnt_prefix[i]);
      if (sl_h >= min_sum_hessian_in_leaf && lc >= min_data_in_leaf &&
          sr_h >= min_sum_hessian_in_leaf && rc >= min_data_in_leaf) {
        valid_mask |= (1u << i);
        if (prune_cfg_ok) {
          const float dl32 = __double2float_rn(sl_h + lambda_l2);
          const float dr32 = __double2float_rn(sr_h + lambda_l2);
          bool ok = (dl32 >= kVecBoundMinDenom && dl32 <= kVecBoundMaxDenom &&
                     dr32 >= kVecBoundMinDenom && dr32 <= kVecBoundMaxDenom);
          float sum_gl2 = 0.0f;
          float sum_gr2 = 0.0f;
          if (ok) {
            #pragma unroll 1
            for (int t = 0; t < num_targets; ++t) {
              const double scan_grad = warp_rows[static_cast<uint32_t>(1 + t) * kRowStride + pos];
              const double other_grad = s_parent_grad[t] - scan_grad;
              const float sg32 = __double2float_rn(scan_grad);
              const float og32 = __double2float_rn(other_grad);
              const float gl = reverse ? og32 : sg32;
              const float gr = reverse ? sg32 : og32;
              if (!(fabsf(gl) <= kVecBoundMaxGrad && fabsf(gr) <= kVecBoundMaxGrad)) {
                ok = false;
                break;
              }
              sum_gl2 = __fmaf_rn(gl, gl, sum_gl2);
              sum_gr2 = __fmaf_rn(gr, gr, sum_gr2);
            }
            if (ok) {
              float lo = -INFINITY;
              float hi = INFINITY;
              VectorGainBoundsFromSqF32(sum_gl2, sum_gr2, dl32, dr32, &lo, &hi);
              up[i] = hi;
              lane_best_lo = fmaxf(lane_best_lo, lo);
            }
          }
        }
      }
    }
  }

  uint32_t surv_mask = valid_mask;
  if (prune_cfg_ok) {
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1) {
      lane_best_lo = fmaxf(lane_best_lo, __shfl_xor_sync(0xffffffffu, lane_best_lo, off));
    }
    const float cut = VectorPruneCutoffF32(min_gain_shift, lane_best_lo);
    #pragma unroll
    for (int i = 0; i < PPL; ++i) {
      if (((surv_mask >> i) & 1u) && up[i] < cut) {
        surv_mask &= ~(1u << i);
      }
    }
  }

  int total_surv = __popc(surv_mask);
  #pragma unroll
  for (uint32_t off = 16u; off > 0u; off >>= 1) {
    total_surv += __shfl_xor_sync(0xffffffffu, total_surv, off);
  }
  if (total_surv == 0) {
    if (lane == 0u) {
      out->is_valid = false;
    }
    return;
  }

  bool best_found = false;
  double best_gain = kMinScore;
  uint32_t best_pos = 0u;

  if (total_surv <= kVecMaxParallelTargetSurv) {
    uint32_t active_lanes = __ballot_sync(0xffffffffu, surv_mask != 0u);
    while (active_lanes != 0u) {
      const uint32_t owner_lane = static_cast<uint32_t>(__ffs(active_lanes) - 1);
      active_lanes &= active_lanes - 1u;
      uint32_t owner_mask = __shfl_sync(0xffffffffu, surv_mask, owner_lane);
      while (owner_mask != 0u) {
        const uint32_t slot_i = static_cast<uint32_t>(__ffs(owner_mask) - 1);
        owner_mask &= owner_mask - 1u;
        const uint32_t pos = owner_lane * static_cast<uint32_t>(PPL) + slot_i;
        double left_denom = 0.0;
        double right_denom = 0.0;
        double inv_left_denom = 0.0;
        double inv_right_denom = 0.0;
        int left_safe_i = 0;
        int right_safe_i = 0;
        if (lane == 0u) {
          const double lh = warp_rows[pos];
          const double sl_h = reverse ? (sum_hessians - lh) : lh;
          const double sr_h = reverse ? lh : (sum_hessians - lh);
          left_denom = sl_h + lambda_l2;
          right_denom = sr_h + lambda_l2;
          bool ls = false;
          bool rs = false;
          VectorPrepareRecip(left_denom, &inv_left_denom, &ls);
          VectorPrepareRecip(right_denom, &inv_right_denom, &rs);
          left_safe_i = ls ? 1 : 0;
          right_safe_i = rs ? 1 : 0;
        }
        left_denom = __shfl_sync(0xffffffffu, left_denom, 0);
        right_denom = __shfl_sync(0xffffffffu, right_denom, 0);
        inv_left_denom = __shfl_sync(0xffffffffu, inv_left_denom, 0);
        inv_right_denom = __shfl_sync(0xffffffffu, inv_right_denom, 0);
        const bool left_denom_safe = (__shfl_sync(0xffffffffu, left_safe_i, 0) != 0);
        const bool right_denom_safe = (__shfl_sync(0xffffffffu, right_safe_i, 0) != 0);
        double target_gain = 0.0;
        if (lane_is_target) {
          const double scan_grad = warp_rows[(1u + lane) * kRowStride + pos];
          const double other_grad = my_parent_grad - scan_grad;
          const double sl_g = reverse ? other_grad : scan_grad;
          const double sr_g = reverse ? scan_grad : other_grad;
          target_gain = VectorSplitGainWithRecip(
            sl_g, left_denom, inv_left_denom, left_denom_safe,
            sr_g, right_denom, inv_right_denom, right_denom_safe);
        }
        double current_gain = 0.0;
        #pragma unroll 1
        for (int t = 0; t < num_targets; ++t) {
          current_gain += __shfl_sync(0xffffffffu, target_gain, t);
        }
        if (lane == 0u && current_gain > min_gain_shift) {
          const double gain = current_gain - min_gain_shift;
          if (!best_found || gain > best_gain) {
            best_found = true;
            best_gain = gain;
            best_pos = pos;
          }
        }
      }
    }
    best_found = (__shfl_sync(0xffffffffu, static_cast<int>(best_found), 0) != 0);
    best_gain = __shfl_sync(0xffffffffu, best_gain, 0);
    best_pos = __shfl_sync(0xffffffffu, best_pos, 0);
  } else {
    uint32_t rem = surv_mask;
    while (rem != 0u) {
      const uint32_t slot_i = static_cast<uint32_t>(__ffs(rem) - 1);
      rem &= rem - 1u;
      const uint32_t pos = base_pos + slot_i;
      const double lh = warp_rows[pos];
      const double sl_h = reverse ? (sum_hessians - lh) : lh;
      const double sr_h = reverse ? lh : (sum_hessians - lh);
      const double left_denom = sl_h + lambda_l2;
      const double right_denom = sr_h + lambda_l2;
      double inv_left_denom = 0.0;
      double inv_right_denom = 0.0;
      bool left_denom_safe = false;
      bool right_denom_safe = false;
      VectorPrepareRecip(left_denom, &inv_left_denom, &left_denom_safe);
      VectorPrepareRecip(right_denom, &inv_right_denom, &right_denom_safe);
      double current_gain = 0.0;
      #pragma unroll 1
      for (int t = 0; t < num_targets; ++t) {
        const double scan_grad = warp_rows[static_cast<uint32_t>(1 + t) * kRowStride + pos];
        const double other_grad = s_parent_grad[t] - scan_grad;
        const double sl_g = reverse ? other_grad : scan_grad;
        const double sr_g = reverse ? scan_grad : other_grad;
        current_gain += VectorSplitGainWithRecip(
          sl_g, left_denom, inv_left_denom, left_denom_safe,
          sr_g, right_denom, inv_right_denom, right_denom_safe);
      }
      if (current_gain > min_gain_shift) {
        const double gain = current_gain - min_gain_shift;
        if (!best_found || gain > best_gain) {
          best_found = true;
          best_gain = gain;
          best_pos = pos;
        }
      }
    }
    VecWarpReduceBestThreshold(&best_found, &best_gain, &best_pos);
  }

  if (!best_found) {
    if (lane == 0u) {
      out->is_valid = false;
    }
    return;
  }

  // Broadcast best_cnt_prefix from the lane owning best_pos.
  const uint32_t best_owner = best_pos / static_cast<uint32_t>(PPL);
  const uint32_t best_slot = best_pos % static_cast<uint32_t>(PPL);
  data_size_t my_cnt = cnt_prefix[0];
  if constexpr (PPL > 1) {
    #pragma unroll
    for (int j = 1; j < PPL; ++j) {
      if (best_slot == static_cast<uint32_t>(j)) {
        my_cnt = cnt_prefix[j];
      }
    }
  }
  const data_size_t best_cnt_prefix = __shfl_sync(0xffffffffu, my_cnt, best_owner);

  if (lane_is_target) {
    const int t = static_cast<int>(lane);
    const double win_lh = warp_rows[best_pos];
    const double sum_left_hessian = reverse ? (sum_hessians - win_lh) : win_lh;
    const double sum_right_hessian = sum_hessians - sum_left_hessian;
    const data_size_t left_count = reverse ? (num_data - best_cnt_prefix) : best_cnt_prefix;
    const data_size_t right_count = num_data - left_count;
    const double g_prefix = warp_rows[(1u + lane) * kRowStride + best_pos];
    const double sum_left_gradient = reverse ? (my_parent_grad - g_prefix) : g_prefix;
    const double sum_right_gradient = my_parent_grad - sum_left_gradient;
    const double left_output = CUDALeafSplits::CalculateSplittedLeafOutput<false, false>(
      sum_left_gradient, sum_left_hessian, 0.0, lambda_l2, 0.0, 0.0, left_count, 0.0);
    const double right_output = CUDALeafSplits::CalculateSplittedLeafOutput<false, false>(
      sum_right_gradient, sum_right_hessian, 0.0, lambda_l2, 0.0, 0.0, right_count, 0.0);
    double* payload = out->vec_payload;
    payload[kVecLeftSumGradients * num_targets + t] = sum_left_gradient;
    payload[kVecRightSumGradients * num_targets + t] = sum_right_gradient;
    payload[kVecLeftValue * num_targets + t] = left_output;
    payload[kVecRightValue * num_targets + t] = right_output;
    if (t == 0) {
      out->is_valid = true;
      out->threshold = VecThresholdFromPos(task, reverse, na_missing_head, best_pos);
      out->gain = best_gain * task->penalty;
      out->default_left = task->assume_out_default_left;
      out->num_vec_targets = num_targets;
      out->left_sum_hessians = sum_left_hessian - kEpsilon;
      out->right_sum_hessians = sum_hessians - sum_left_hessian - kEpsilon;
      out->left_count = left_count;
      out->right_count = right_count;
      out->left_sum_gradients = sum_left_gradient;
      out->right_sum_gradients = sum_right_gradient;
      out->left_value = left_output;
      out->right_value = right_output;
      out->left_gain = CUDALeafSplits::GetLeafGainGivenOutput<false>(
        sum_left_gradient, sum_left_hessian, 0.0, lambda_l2, left_output);
      out->right_gain = CUDALeafSplits::GetLeafGainGivenOutput<false>(
        sum_right_gradient, sum_right_hessian, 0.0, lambda_l2, right_output);
    }
  }
}

template <int PPL>
__global__ void __launch_bounds__(128, (PPL == 1 ? 4 : 2))
FindBestSplitsForLeafKernelVectorWarp(
  const int8_t* is_feature_used_bytree,
  const int num_tasks,
  const SplitFindTask* tasks,
  const CUDALeafSplitsStruct* leaf_splits_planes,
  const int num_targets,
  const bool is_larger,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  const double lambda_l2,
  CUDASplitInfo* cuda_best_split_info,
  const data_size_t global_num_data_in_leaf) {
  constexpr int kWarpsPerBlock = 4;
  constexpr uint32_t kRowStride = static_cast<uint32_t>(32 * PPL) + 1u;
  extern __shared__ double vec_warp_rows[];
  __shared__ double s_parent_grad[kWarpsPerBlock][kMaxVectorTargets];
  __shared__ const hist_t* s_hist[kWarpsPerBlock][kMaxVectorTargets];

  const uint32_t warp_id = threadIdx.x >> 5;
  const uint32_t task_index = blockIdx.x * kWarpsPerBlock + warp_id;
  if (task_index >= static_cast<uint32_t>(num_tasks)) {
    return;
  }
  const SplitFindTask* task = tasks + task_index;
  const unsigned int output_offset = is_larger ? (task_index + static_cast<uint32_t>(num_tasks)) : task_index;
  CUDASplitInfo* out = cuda_best_split_info + output_offset;
  if (!is_feature_used_bytree[task->inner_feature_index]) {
    if ((threadIdx.x & 31u) == 0u) {
      out->is_valid = false;
    }
    return;
  }
  double* warp_rows = vec_warp_rows +
    static_cast<size_t>(warp_id) * static_cast<size_t>(num_targets + 1) * kRowStride;
  FindBestSplitsVectorWarpInner<PPL>(
    leaf_splits_planes, num_targets, task, min_data_in_leaf, min_sum_hessian_in_leaf,
    min_gain_to_split, lambda_l2, global_num_data_in_leaf,
    s_parent_grad[warp_id], s_hist[warp_id], warp_rows, out);
}

template <int PPL>
__global__ void __launch_bounds__(128, (PPL == 1 ? 4 : 2))
FindBestSplitsForLevelKernelVectorWarp(
  const int8_t* is_feature_used_bytree,
  const int num_tasks,
  const int num_active_tasks,
  const SplitFindTask* tasks,
  const int* used_task_indices,
  const CUDAHybridPairDescriptor* pair_descs,
  const CUDALeafSplitsStruct* plane_slab,
  const int num_targets,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  const double lambda_l2,
  CUDASplitInfo* cuda_best_split_info) {
  constexpr int kWarpsPerBlock = 4;
  constexpr uint32_t kRowStride = static_cast<uint32_t>(32 * PPL) + 1u;
  extern __shared__ double vec_warp_rows[];
  __shared__ double s_parent_grad[kWarpsPerBlock][kMaxVectorTargets];
  __shared__ const hist_t* s_hist[kWarpsPerBlock][kMaxVectorTargets];

  const unsigned int pair_index = blockIdx.y;
  const bool is_larger = (blockIdx.z == 1);
  const CUDAHybridPairDescriptor* desc = pair_descs + pair_index;
  if (is_larger ? !desc->larger_valid : !desc->smaller_valid) {
    return;
  }
  const CUDALeafSplitsStruct* leaf_splits_planes = plane_slab +
    (static_cast<size_t>(2 * pair_index) + (is_larger ? 1 : 0)) * static_cast<size_t>(num_targets);
  const data_size_t num_data = leaf_splits_planes[0].num_data_in_leaf;
  if (leaf_splits_planes[0].leaf_index < 0 || num_data <= min_data_in_leaf ||
      leaf_splits_planes[0].sum_of_hessians <= min_sum_hessian_in_leaf) {
    return;
  }
  const uint32_t warp_id = threadIdx.x >> 5;
  const uint32_t task_slot = blockIdx.x * kWarpsPerBlock + warp_id;
  if (task_slot >= static_cast<uint32_t>(num_active_tasks)) {
    return;
  }
  const unsigned int task_index = used_task_indices == nullptr ?
    task_slot : static_cast<unsigned int>(used_task_indices[task_slot]);
  const SplitFindTask* task = tasks + task_index;
  CUDASplitInfo* out = cuda_best_split_info +
    pair_index * (2 * static_cast<unsigned int>(num_tasks)) +
    (is_larger ? task_index + static_cast<unsigned int>(num_tasks) : task_index);
  if (!is_feature_used_bytree[task->inner_feature_index]) {
    if ((threadIdx.x & 31u) == 0u) {
      out->is_valid = false;
    }
    return;
  }
  double* warp_rows = vec_warp_rows +
    static_cast<size_t>(warp_id) * static_cast<size_t>(num_targets + 1) * kRowStride;
  FindBestSplitsVectorWarpInner<PPL>(
    leaf_splits_planes, num_targets, task, min_data_in_leaf, min_sum_hessian_in_leaf,
    min_gain_to_split, lambda_l2, num_data,
    s_parent_grad[warp_id], s_hist[warp_id], warp_rows, out);
}
#endif  // __HIP_PLATFORM_AMD__

template <bool HAS_CAT>
__global__ void FindBestSplitsForLeafKernelVector(
  const int8_t* is_feature_used_bytree,
  const int num_tasks,
  const SplitFindTask* tasks,
  const CUDALeafSplitsStruct* leaf_splits_planes,
  const int num_targets,
  const bool is_larger,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  const double lambda_l2,
  const double cat_smooth,
  const double cat_l2,
  const int max_cat_threshold,
  const int min_data_per_group,
  CUDASplitInfo* cuda_best_split_info,
  const data_size_t global_num_data_in_leaf) {
  const unsigned int task_index = blockIdx.x;
  const SplitFindTask* task = tasks + task_index;
  const unsigned int output_offset = is_larger ? (task_index + num_tasks) : task_index;
  CUDASplitInfo* out = cuda_best_split_info + output_offset;
  if (!is_feature_used_bytree[task->inner_feature_index]) {
    if (threadIdx.x == 0) {
      out->is_valid = false;
    }
    return;
  }
  FindBestSplitsVectorInner<HAS_CAT>(leaf_splits_planes, num_targets, task,
    min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_to_split, lambda_l2,
    cat_smooth, cat_l2, max_cat_threshold, min_data_per_group,
    global_num_data_in_leaf, out);
}

// Batched per-level vector-leaf find: blockIdx.x = task, blockIdx.y = pair,
// blockIdx.z = 0 (smaller leaf) / 1 (larger leaf), mirroring the scalar level
// kernel's grid and output layout. Each (pair, role) reads its own T
// contiguous leaf-splits planes from the level plane slab
// (slab[(2 * pair + role) * T + t] carries target t's gradient sums and
// histogram plane) and writes its own region of the task output buffer.
template <bool HAS_CAT>
__global__ void FindBestSplitsForLevelKernelVector(
  const int8_t* is_feature_used_bytree,
  const int num_tasks,
  const SplitFindTask* tasks,
  const int* used_task_indices,
  const CUDAHybridPairDescriptor* pair_descs,
  const CUDALeafSplitsStruct* plane_slab,
  const int num_targets,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  const double lambda_l2,
  const double cat_smooth,
  const double cat_l2,
  const int max_cat_threshold,
  const int min_data_per_group,
  CUDASplitInfo* cuda_best_split_info) {
  const unsigned int pair_index = blockIdx.y;
  const bool is_larger = (blockIdx.z == 1);
  const CUDAHybridPairDescriptor* desc = pair_descs + pair_index;
  if (is_larger ? !desc->larger_valid : !desc->smaller_valid) {
    return;
  }
  const CUDALeafSplitsStruct* leaf_splits_planes = plane_slab +
    (static_cast<size_t>(2 * pair_index) + (is_larger ? 1 : 0)) * static_cast<size_t>(num_targets);
  // plane 0 mirrors the primary leaf-splits struct of this role (leaf index,
  // row count and the shared hessian sum), so the gates read it
  const data_size_t num_data = leaf_splits_planes[0].num_data_in_leaf;
  if (leaf_splits_planes[0].leaf_index < 0 || num_data <= min_data_in_leaf ||
      leaf_splits_planes[0].sum_of_hessians <= min_sum_hessian_in_leaf) {
    return;
  }
  // feature-sampled trees launch one block per USED task only; the output slot
  // keeps the ORIGINAL task index (unused slots are masked out by the sync)
  const unsigned int task_index = used_task_indices == nullptr ?
    blockIdx.x : static_cast<unsigned int>(used_task_indices[blockIdx.x]);
  const SplitFindTask* task = tasks + task_index;
  CUDASplitInfo* out = cuda_best_split_info +
    pair_index * (2 * static_cast<unsigned int>(num_tasks)) +
    (is_larger ? task_index + num_tasks : task_index);
  if (!is_feature_used_bytree[task->inner_feature_index]) {
    if (threadIdx.x == 0) {
      out->is_valid = false;
    }
    return;
  }
  FindBestSplitsVectorInner<HAS_CAT>(leaf_splits_planes, num_targets, task,
    min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_to_split, lambda_l2,
    cat_smooth, cat_l2, max_cat_threshold, min_data_per_group,
    num_data, out);
}

void CUDABestSplitFinder::LaunchFindBestSplitsForLevelKernelVector(
  const CUDAHybridPairDescriptor* pair_descs,
  const int num_pairs,
  const CUDALeafSplitsStruct* plane_slab,
  const VectorQuantArgs& quant) {
  const bool compact_tasks = num_used_tasks_ > 0 && num_used_tasks_ < num_tasks_;
  if (num_used_tasks_ == 0) {
    return;  // no usable feature this tree; the sync masks every lane not-found
  }
  const int num_active_tasks = compact_tasks ? num_used_tasks_ : num_tasks_;
  const dim3 grid_dim(num_active_tasks, num_pairs, 2);
  if (quant.active()) {
#if defined(__HIP_PLATFORM_AMD__)
    FindBestSplitsDiscretizedForLevelKernelVector
      <<<grid_dim, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[0]>>>(
        cuda_is_feature_used_bytree_.RawData(),
        num_tasks_,
        cuda_split_find_tasks_.RawData(),
        compact_tasks ? cuda_used_task_indices_.RawDataReadOnly() : nullptr,
        pair_descs,
        plane_slab,
        vec_num_targets_,
        min_data_in_leaf_,
        min_sum_hessian_in_leaf_,
        min_gain_to_split_,
        lambda_l2_,
        quant.grad_scales,
        quant.hess_scale,
        hessian_ridge_quanta_,
        cuda_best_split_info_.RawData());
#else
    auto launch_quant_warp = [&](auto ppl_tag) {
      constexpr int kPpl = decltype(ppl_tag)::value;
      const int warps_per_block = (kPpl == 1) ? 8 : ((kPpl == 8 && vec_num_targets_ > 8) ? 2 : 4);
      const dim3 wgrid((num_active_tasks + warps_per_block - 1) / warps_per_block, num_pairs, 2);
      const size_t smem_bytes = static_cast<size_t>(warps_per_block) *
        static_cast<size_t>(vec_num_targets_ + 1) * static_cast<size_t>(32 * kPpl + 1) * sizeof(int32_t);
      FindBestSplitsDiscretizedForLevelKernelVectorWarp<kPpl>
        <<<wgrid, warps_per_block * 32, smem_bytes, cuda_streams_[0]>>>(
          cuda_is_feature_used_bytree_.RawData(),
          num_tasks_,
          num_active_tasks,
          cuda_split_find_tasks_.RawData(),
          compact_tasks ? cuda_used_task_indices_.RawDataReadOnly() : nullptr,
          pair_descs,
          plane_slab,
          vec_num_targets_,
          min_data_in_leaf_,
          min_sum_hessian_in_leaf_,
          min_gain_to_split_,
          lambda_l2_,
          quant.grad_scales,
          quant.hess_scale,
          hessian_ridge_quanta_,
          cuda_best_split_info_.RawData());
    };
    if (vec_max_scan_len_ <= 32) {
      launch_quant_warp(std::integral_constant<int, 1>{});
    } else if (vec_max_scan_len_ <= 64) {
      launch_quant_warp(std::integral_constant<int, 2>{});
    } else if (vec_max_scan_len_ <= 128) {
      launch_quant_warp(std::integral_constant<int, 4>{});
    } else {
      launch_quant_warp(std::integral_constant<int, 8>{});
    }
#endif
    return;
  }
#if !defined(__HIP_PLATFORM_AMD__)
  if (!has_categorical_feature_ && vec_max_scan_len_ <= 64) {
    auto launch_fp64_warp = [&](auto ppl_tag) {
      constexpr int kPpl = decltype(ppl_tag)::value;
      constexpr int kWarpsPerBlock = 4;
      const dim3 wgrid((num_active_tasks + kWarpsPerBlock - 1) / kWarpsPerBlock, num_pairs, 2);
      const size_t smem_bytes = static_cast<size_t>(kWarpsPerBlock) *
        static_cast<size_t>(vec_num_targets_ + 1) * static_cast<size_t>(32 * kPpl + 1) * sizeof(double);
      FindBestSplitsForLevelKernelVectorWarp<kPpl>
        <<<wgrid, kWarpsPerBlock * 32, smem_bytes, cuda_streams_[0]>>>(
          cuda_is_feature_used_bytree_.RawData(),
          num_tasks_,
          num_active_tasks,
          cuda_split_find_tasks_.RawData(),
          compact_tasks ? cuda_used_task_indices_.RawDataReadOnly() : nullptr,
          pair_descs,
          plane_slab,
          vec_num_targets_,
          min_data_in_leaf_,
          min_sum_hessian_in_leaf_,
          min_gain_to_split_,
          lambda_l2_,
          cuda_best_split_info_.RawData());
    };
    if (vec_max_scan_len_ <= 32) {
      launch_fp64_warp(std::integral_constant<int, 1>{});
    } else {
      launch_fp64_warp(std::integral_constant<int, 2>{});
    }
    return;
  }
#endif
  const size_t shared_bytes = static_cast<size_t>(vec_num_targets_ + 1) *
    kVecPrefixStride * sizeof(double);
  auto launch_fp64 = [&](auto tag) {
    constexpr bool kHasCat = decltype(tag)::value;
    FindBestSplitsForLevelKernelVector<kHasCat>
      <<<grid_dim, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, shared_bytes, cuda_streams_[0]>>>(
        cuda_is_feature_used_bytree_.RawData(),
        num_tasks_,
        cuda_split_find_tasks_.RawData(),
        compact_tasks ? cuda_used_task_indices_.RawDataReadOnly() : nullptr,
        pair_descs,
        plane_slab,
        vec_num_targets_,
        min_data_in_leaf_,
        min_sum_hessian_in_leaf_,
        min_gain_to_split_,
        lambda_l2_,
        cat_smooth_,
        cat_l2_,
        max_cat_threshold_,
        min_data_per_group_,
        cuda_best_split_info_.RawData());
  };
  if (has_categorical_feature_) {
    launch_fp64(std::true_type{});
  } else {
    launch_fp64(std::false_type{});
  }
}

void CUDABestSplitFinder::LaunchFindBestSplitsForLeafKernelVector(
  const CUDALeafSplitsStruct* smaller_leaf_splits_planes,
  const CUDALeafSplitsStruct* larger_leaf_splits_planes,
  const bool is_smaller_leaf_valid,
  const bool is_larger_leaf_valid,
  const data_size_t global_num_data_in_smaller_leaf,
  const data_size_t global_num_data_in_larger_leaf,
  const VectorQuantArgs& quant) {
  if ((!is_smaller_leaf_valid && !is_larger_leaf_valid) || num_tasks_ <= 0) {
    return;
  }
  if (quant.active()) {
    auto launch_quant_leaf = [&](const CUDALeafSplitsStruct* planes, const bool is_larger,
                                 const uint8_t num_bits, const data_size_t leaf_num_data,
                                 cudaStream_t stream) {
#if defined(__HIP_PLATFORM_AMD__)
      if (num_bits <= 16) {
        FindBestSplitsDiscretizedForLeafKernelVector<true>
          <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, stream>>>(
          cuda_is_feature_used_bytree_.RawData(), num_tasks_, cuda_split_find_tasks_.RawData(),
          planes, vec_num_targets_, is_larger,
          min_data_in_leaf_, min_sum_hessian_in_leaf_, min_gain_to_split_, lambda_l2_,
          quant.grad_scales, quant.hess_scale, hessian_ridge_quanta_,
          cuda_best_split_info_.RawData(), leaf_num_data);
      } else {
        FindBestSplitsDiscretizedForLeafKernelVector<false>
          <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, stream>>>(
          cuda_is_feature_used_bytree_.RawData(), num_tasks_, cuda_split_find_tasks_.RawData(),
          planes, vec_num_targets_, is_larger,
          min_data_in_leaf_, min_sum_hessian_in_leaf_, min_gain_to_split_, lambda_l2_,
          quant.grad_scales, quant.hess_scale, hessian_ridge_quanta_,
          cuda_best_split_info_.RawData(), leaf_num_data);
      }
#else
      auto dispatch_ppl = [&](auto ppl_tag) {
        constexpr int kPpl = decltype(ppl_tag)::value;
        const bool use_16 = (num_bits <= 16);
        const int warps_per_block = (kPpl == 1) ? 8 : ((kPpl == 8 && !use_16 && vec_num_targets_ > 8) ? 2 : 4);
        const int blocks = (num_tasks_ + warps_per_block - 1) / warps_per_block;
        const size_t elem_bytes = use_16 ? sizeof(int16_t) : sizeof(int32_t);
        const size_t smem_bytes = static_cast<size_t>(warps_per_block) *
          static_cast<size_t>(vec_num_targets_ + 1) * static_cast<size_t>(32 * kPpl + 1) * elem_bytes;
        if (use_16) {
          FindBestSplitsDiscretizedForLeafKernelVectorWarp<true, kPpl>
            <<<blocks, warps_per_block * 32, smem_bytes, stream>>>(
              cuda_is_feature_used_bytree_.RawData(), num_tasks_, cuda_split_find_tasks_.RawData(),
              planes, vec_num_targets_, is_larger,
              min_data_in_leaf_, min_sum_hessian_in_leaf_, min_gain_to_split_, lambda_l2_,
              quant.grad_scales, quant.hess_scale, hessian_ridge_quanta_,
              cuda_best_split_info_.RawData(), leaf_num_data);
        } else {
          FindBestSplitsDiscretizedForLeafKernelVectorWarp<false, kPpl>
            <<<blocks, warps_per_block * 32, smem_bytes, stream>>>(
              cuda_is_feature_used_bytree_.RawData(), num_tasks_, cuda_split_find_tasks_.RawData(),
              planes, vec_num_targets_, is_larger,
              min_data_in_leaf_, min_sum_hessian_in_leaf_, min_gain_to_split_, lambda_l2_,
              quant.grad_scales, quant.hess_scale, hessian_ridge_quanta_,
              cuda_best_split_info_.RawData(), leaf_num_data);
        }
      };
      if (vec_max_scan_len_ <= 32) {
        dispatch_ppl(std::integral_constant<int, 1>{});
      } else if (vec_max_scan_len_ <= 64) {
        dispatch_ppl(std::integral_constant<int, 2>{});
      } else if (vec_max_scan_len_ <= 128) {
        dispatch_ppl(std::integral_constant<int, 4>{});
      } else {
        dispatch_ppl(std::integral_constant<int, 8>{});
      }
#endif
    };
    if (is_smaller_leaf_valid) {
      CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(cuda_streams_[0], hist_subtract_done_events_[active_hist_pipeline_], 0));
      launch_quant_leaf(smaller_leaf_splits_planes, false, quant.smaller_num_bits,
                        global_num_data_in_smaller_leaf, cuda_streams_[0]);
    }
    if (is_larger_leaf_valid) {
      CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(cuda_streams_[1], hist_subtract_done_events_[active_hist_pipeline_], 0));
      launch_quant_leaf(larger_leaf_splits_planes, true, quant.larger_num_bits,
                        global_num_data_in_larger_leaf, cuda_streams_[1]);
    }
    return;
  }
  const size_t shared_bytes = static_cast<size_t>(vec_num_targets_ + 1) *
    kVecPrefixStride * sizeof(double);
  auto launch_fp64_leaf = [&](const CUDALeafSplitsStruct* planes, const bool is_larger,
                              const data_size_t leaf_num_data, cudaStream_t stream) {
#if !defined(__HIP_PLATFORM_AMD__)
    if (!has_categorical_feature_ && vec_max_scan_len_ <= 64) {
      auto dispatch_fp64_warp = [&](auto ppl_tag) {
        constexpr int kPpl = decltype(ppl_tag)::value;
        constexpr int kWarpsPerBlock = 4;
        const int blocks = (num_tasks_ + kWarpsPerBlock - 1) / kWarpsPerBlock;
        const size_t smem_bytes = static_cast<size_t>(kWarpsPerBlock) *
          static_cast<size_t>(vec_num_targets_ + 1) * static_cast<size_t>(32 * kPpl + 1) * sizeof(double);
        FindBestSplitsForLeafKernelVectorWarp<kPpl>
          <<<blocks, kWarpsPerBlock * 32, smem_bytes, stream>>>(
            cuda_is_feature_used_bytree_.RawData(), num_tasks_, cuda_split_find_tasks_.RawData(),
            planes, vec_num_targets_, is_larger,
            min_data_in_leaf_, min_sum_hessian_in_leaf_, min_gain_to_split_, lambda_l2_,
            cuda_best_split_info_.RawData(), leaf_num_data);
      };
      if (vec_max_scan_len_ <= 32) {
        dispatch_fp64_warp(std::integral_constant<int, 1>{});
      } else {
        dispatch_fp64_warp(std::integral_constant<int, 2>{});
      }
      return;
    }
#endif
    if (has_categorical_feature_) {
      FindBestSplitsForLeafKernelVector<true>
        <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, shared_bytes, stream>>>(
        cuda_is_feature_used_bytree_.RawData(), num_tasks_, cuda_split_find_tasks_.RawData(),
        planes, vec_num_targets_, is_larger,
        min_data_in_leaf_, min_sum_hessian_in_leaf_, min_gain_to_split_, lambda_l2_,
        cat_smooth_, cat_l2_, max_cat_threshold_, min_data_per_group_,
        cuda_best_split_info_.RawData(), leaf_num_data);
    } else {
      FindBestSplitsForLeafKernelVector<false>
        <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, shared_bytes, stream>>>(
        cuda_is_feature_used_bytree_.RawData(), num_tasks_, cuda_split_find_tasks_.RawData(),
        planes, vec_num_targets_, is_larger,
        min_data_in_leaf_, min_sum_hessian_in_leaf_, min_gain_to_split_, lambda_l2_,
        cat_smooth_, cat_l2_, max_cat_threshold_, min_data_per_group_,
        cuda_best_split_info_.RawData(), leaf_num_data);
    }
  };
  if (is_smaller_leaf_valid) {
    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(cuda_streams_[0], hist_subtract_done_events_[active_hist_pipeline_], 0));
    launch_fp64_leaf(smaller_leaf_splits_planes, false, global_num_data_in_smaller_leaf, cuda_streams_[0]);
  }
  if (is_larger_leaf_valid) {
    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(cuda_streams_[1], hist_subtract_done_events_[active_hist_pipeline_], 0));
    launch_fp64_leaf(larger_leaf_splits_planes, true, global_num_data_in_larger_leaf, cuda_streams_[1]);
  }
}

__global__ void AssignVecPayloadKernel(
  CUDASplitInfo* cuda_split_infos, size_t len,
  const int num_targets, double* payload_slab) {
  const size_t i = threadIdx.x + blockIdx.x * blockDim.x;
  if (i < len) {
    cuda_split_infos[i].vec_payload =
      payload_slab + i * static_cast<size_t>(kNumVecPayloadFields) * num_targets;
    cuda_split_infos[i].num_vec_targets = 0;
  }
}

void CUDABestSplitFinder::LaunchAssignVecPayloadKernel(
  CUDASplitInfo* cuda_split_infos, double* payload_slab, size_t len) {
  if (len == 0) {
    return;
  }
  const int num_blocks = static_cast<int>((len + NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER - 1) / NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER);
  AssignVecPayloadKernel<<<num_blocks, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER>>>(
    cuda_split_infos, len, vec_num_targets_, payload_slab);
  SynchronizeCUDADevice(__FILE__, __LINE__);
}

}  // namespace Falcata

#endif  // USE_CUDA
