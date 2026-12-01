/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_best_split_finder.hpp"
#include "cuda_best_split_finder_common.cuh"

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
 *  The binding constraint is the fp64 kernel's (T+1)-row dynamic shared prefix
 *  buffer: (T+1) * 256 lanes * 8B, which at T=16 is 34.8KB. A block also carries
 *  ~4.6KB of static shared (the categorical inner's sort scratch dominates), and
 *  a kernel that never calls cudaFuncSetAttribute is capped at 48KB of
 *  static+dynamic together -- so the fp64 kernels stop working at T = 21, and 16
 *  is the round number below that. Raising the cap therefore means opting the
 *  fp64 vector kernels into the larger per-block shared limit
 *  (cudaFuncAttributeMaxDynamicSharedMemorySize, ~99KB on sm_120, good to about
 *  T = 47) or restructuring the prefix to scan targets in chunks.
 *
 *  The quantized vector kernels need no prefix slab at all -- integer scans are
 *  exact and associative, so they reuse one warp-shuffle scratch per plane --
 *  and are bounded only by the per-thread arrays below (T int64 + T doubles),
 *  which spill to local memory and cost bandwidth rather than correctness. */
static constexpr int kMaxVectorTargets = 16;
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
  // Row 0 of vec_prefix_rows serves as shared_value_buffer (sort keys, then
  // hessian prefix); rows 1..T hold the per-target gradient prefixes.
  double* shared_value_buffer = vec_prefix_rows;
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
  if (threadIdx_x >= bin_start && threadIdx_x < bin_end) {
    const unsigned int bin_elem = feat_base + (static_cast<unsigned int>(threadIdx_x) << 1);
    const double hess = shared_plane_hist[0][bin_elem + 1];
    if (CUDARoundInt(hess * cnt_factor) >= cat_smooth) {
      double grad_sum = 0.0;
      #pragma unroll 1
      for (int t = 0; t < num_targets; ++t) {
        grad_sum += shared_plane_hist[t][bin_elem];
      }
      shared_value_buffer[threadIdx_x] = grad_sum / (hess + cat_smooth);
      is_valid_bin = 1;
    } else {
      shared_value_buffer[threadIdx_x] = kMaxScore;
    }
  } else {
    shared_value_buffer[threadIdx_x] = kMaxScore;
  }
  shared_index_buffer[threadIdx_x] = threadIdx_x;
  __syncthreads();
  const int local_used_bin = ShuffleReduceSum<uint16_t>(is_valid_bin, shared_mem_buffer_uint16, blockDim.x);
  if (threadIdx_x == 0) {
    used_bin = local_used_bin;
  }
  __syncthreads();
  // bins beyond the block are excluded, as in the scalar inner (rarest
  // categories; their mass routes to the right child)
  const int sortable_bin_end = min(bin_end, static_cast<int>(blockDim.x));
  BitonicArgSort_1024<double, int16_t, true>(shared_value_buffer, shared_index_buffer, static_cast<int16_t>(sortable_bin_end));
  __syncthreads();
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
     threadIdx_x <= task->num_bin - 2 && !skip_sum) :
    (threadIdx_x <= (na_missing_head ? static_cast<uint32_t>(task->num_bin - 2)
                                     : feature_num_bin_minus_offset - 2) && !skip_sum);
  if (in_range) {
    const double sum_left_hessian = reverse ? (sum_hessians - local_hess) : local_hess;
    const double sum_right_hessian = reverse ? local_hess : (sum_hessians - local_hess);
    const data_size_t left_count = reverse ? (num_data - local_cnt_prefix) : local_cnt_prefix;
    const data_size_t right_count = reverse ? local_cnt_prefix : (num_data - local_cnt_prefix);
    if (sum_left_hessian >= min_sum_hessian_in_leaf && left_count >= min_data_in_leaf &&
        sum_right_hessian >= min_sum_hessian_in_leaf && right_count >= min_data_in_leaf) {
      const double left_denom = sum_left_hessian + lambda_l2;
      const double right_denom = sum_right_hessian + lambda_l2;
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
        threshold_value = reverse ?
          static_cast<uint32_t>(task->num_bin - 2 - threadIdx_x) :
          (na_missing_head ? static_cast<uint32_t>(threadIdx_x)
                           : static_cast<uint32_t>(threadIdx_x + task->mfb_offset));
        threshold_found = true;
      }
    }
  }
  __syncthreads();
  const uint32_t result = ReduceBestGain(local_gain, threshold_found, threadIdx_x,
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
  const dim3 grid_dim(compact_tasks ? num_used_tasks_ : num_tasks_, num_pairs, 2);
  if (quant.active()) {
    // integer prefix scans are exact and associative, so the quantized vector
    // kernel needs no fp64 prefix slab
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
    return;
  }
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
  if (!is_smaller_leaf_valid && !is_larger_leaf_valid) {
    return;
  }
  if (quant.active()) {
    auto launch_quant_leaf = [&](const CUDALeafSplitsStruct* planes, const bool is_larger,
                                 const uint8_t num_bits, const data_size_t leaf_num_data,
                                 cudaStream_t stream) {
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
