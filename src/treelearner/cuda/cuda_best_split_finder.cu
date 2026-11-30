/*!
 * Copyright (c) 2021 Microsoft Corporation. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 * Modifications Copyright(C) 2023 Advanced Micro Devices, Inc. All rights reserved.
 */

#ifdef USE_CUDA

#include "cuda_best_split_finder.hpp"
#include "cuda_device_levels.hpp"
#include "cuda_device_levels.cuh"

#include <Falcata/cuda/cuda_device_sm.hpp>
#include <Falcata/cuda/cuda_rocm_interop.h>

#include <algorithm>
#include <cfloat>
#include <cstring>
#include <type_traits>
#include <vector>

#include <Falcata/cuda/cuda_algorithms.hpp>

#include "cuda_pdl_launch.hpp"
#include "cuda_best_split_finder_kernels.cuh"
#include "cuda_best_split_finder_level.cuh"

namespace Falcata {

// compiled in cuda_best_split_finder_level_l1_smoothing.cu (see LaunchFindBestSplitsDiscretizedForLevelKernel)
extern template void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLevelKernelInner<true, false>(
  dim3, const int*, const int*, const CUDAHybridPairDescriptor*, const score_t*, const score_t*, bool);
extern template void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLevelKernelInner<false, true>(
  dim3, const int*, const int*, const CUDAHybridPairDescriptor*, const score_t*, const score_t*, bool);
extern template void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLevelKernelInner<true, true>(
  dim3, const int*, const int*, const CUDAHybridPairDescriptor*, const score_t*, const score_t*, bool);

// Instantiated in cuda_best_split_finder_leaf_*.cu.
extern template void CUDABestSplitFinder::LaunchFindBestSplitsForLeafKernelInner2<false, false, false>(LaunchFindBestSplitsForLeafKernel_PARAMS);
extern template void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLeafKernelInner2<false, false, false>(LaunchFindBestSplitsDiscretizedForLeafKernel_PARAMS);
extern template void CUDABestSplitFinder::LaunchFindBestSplitsForLeafKernelInner2<false, false, true>(LaunchFindBestSplitsForLeafKernel_PARAMS);
extern template void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLeafKernelInner2<false, false, true>(LaunchFindBestSplitsDiscretizedForLeafKernel_PARAMS);
extern template void CUDABestSplitFinder::LaunchFindBestSplitsForLeafKernelInner2<false, true, false>(LaunchFindBestSplitsForLeafKernel_PARAMS);
extern template void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLeafKernelInner2<false, true, false>(LaunchFindBestSplitsDiscretizedForLeafKernel_PARAMS);
extern template void CUDABestSplitFinder::LaunchFindBestSplitsForLeafKernelInner2<false, true, true>(LaunchFindBestSplitsForLeafKernel_PARAMS);
extern template void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLeafKernelInner2<false, true, true>(LaunchFindBestSplitsDiscretizedForLeafKernel_PARAMS);
extern template void CUDABestSplitFinder::LaunchFindBestSplitsForLeafKernelInner2<true, false, false>(LaunchFindBestSplitsForLeafKernel_PARAMS);
extern template void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLeafKernelInner2<true, false, false>(LaunchFindBestSplitsDiscretizedForLeafKernel_PARAMS);
extern template void CUDABestSplitFinder::LaunchFindBestSplitsForLeafKernelInner2<true, false, true>(LaunchFindBestSplitsForLeafKernel_PARAMS);
extern template void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLeafKernelInner2<true, false, true>(LaunchFindBestSplitsDiscretizedForLeafKernel_PARAMS);
extern template void CUDABestSplitFinder::LaunchFindBestSplitsForLeafKernelInner2<true, true, false>(LaunchFindBestSplitsForLeafKernel_PARAMS);
extern template void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLeafKernelInner2<true, true, false>(LaunchFindBestSplitsDiscretizedForLeafKernel_PARAMS);
extern template void CUDABestSplitFinder::LaunchFindBestSplitsForLeafKernelInner2<true, true, true>(LaunchFindBestSplitsForLeafKernel_PARAMS);
extern template void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLeafKernelInner2<true, true, true>(LaunchFindBestSplitsDiscretizedForLeafKernel_PARAMS);

// Both histogram representations select the same eight instantiated variants.
#define DEFINE_LEAF_SPLIT_DISPATCH(NAME, PARAMS, ARGS) \
void CUDABestSplitFinder::NAME(PARAMS) { \
  if (!is_smaller_leaf_valid && !is_larger_leaf_valid) { \
    return; \
  } \
  if (!extra_trees_) { \
    NAME##Inner0<false>(ARGS); \
  } else { \
    NAME##Inner0<true>(ARGS); \
  } \
} \
template <bool USE_RAND> \
void CUDABestSplitFinder::NAME##Inner0(PARAMS) { \
  if (lambda_l1_ <= 0.0f) { \
    NAME##Inner1<USE_RAND, false>(ARGS); \
  } else { \
    NAME##Inner1<USE_RAND, true>(ARGS); \
  } \
} \
template <bool USE_RAND, bool USE_L1> \
void CUDABestSplitFinder::NAME##Inner1(PARAMS) { \
  if (!use_smoothing_) { \
    NAME##Inner2<USE_RAND, USE_L1, false>(ARGS); \
  } else { \
    NAME##Inner2<USE_RAND, USE_L1, true>(ARGS); \
  } \
}

DEFINE_LEAF_SPLIT_DISPATCH(LaunchFindBestSplitsForLeafKernel,
  LaunchFindBestSplitsForLeafKernel_PARAMS, LaunchFindBestSplitsForLeafKernel_ARGS)

#undef LaunchFindBestSplitsForLeafKernel_PARAMS
#undef FindBestSplitsForLeafKernel_ARGS
#undef GlobalMemory_Buffer_ARGS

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


DEFINE_LEAF_SPLIT_DISPATCH(LaunchFindBestSplitsDiscretizedForLeafKernel,
  LaunchFindBestSplitsDiscretizedForLeafKernel_PARAMS, LaunchFindBestSplitsDiscretizedForLeafKernel_ARGS)

#undef DEFINE_LEAF_SPLIT_DISPATCH

#undef LaunchFindBestSplitsDiscretizedForLeafKernel_PARAMS
#undef LaunchFindBestSplitsDiscretizedForLeafKernel_ARGS
#undef FindBestSplitsDiscretizedForLeafKernel_ARGS


// ----- Batched per-level find + sync (hybrid growth) -------------------------------
// One find launch covers every (pair, leaf, task) of a level: blockIdx.x = task,
// blockIdx.y = pair, blockIdx.z = 0 (smaller leaf) / 1 (larger leaf). Each pair
// writes its own region of cuda_best_split_info (2 * num_tasks slots at offset
// pair * 2 * num_tasks) so pairs never conflict. The quantized (discretized) level kernel's L1 / path-smoothing
// combinations are instantiated as the per-pair search's are (DEFINE_LEAF_SPLIT_DISPATCH, DispatchLevelL1Smoothing
// below): each block runs the per-pair kernel's own inner search on the same histogram, so a level's candidates are
// the per-pair search's. The non-quantized level kernel launches the plain variant only: non-quantized L1 and path
// smoothing keep the per-pair search (BatchedLevelRefusal). Not USE_RAND:
// extra_trees keeps the per-pair path (SupportsBatchedLevel; the level's blocks would share the per-task draws).

template <bool USE_RAND, bool USE_L1, bool USE_SMOOTHING, typename GAIN_T>
__global__ void FindBestSplitsForLevelKernel(
  const int8_t* is_feature_used_bytree,
  const int8_t* const* node_masks,
  const int* node_tasks,
  const bool fp32_hist,
  const int num_tasks,
  const SplitFindTask* tasks,
  const int* used_task_indices,
  CUDARandom* cuda_randoms,
  const CUDAHybridPairDescriptor* pair_descs,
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
  CUDASplitInfo* cuda_best_split_info,
  const bool use_desc_counts,
  const CUDADeviceLevelState* dls,
  const bool cat_prefix_fast,
  const CUDADeviceTreeGraphParams* graph_params = nullptr) {
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next level-chain kernel may get resident
  // cuda_plan key device_levels: a worst-case launch's pair past the level's live pairs exits before any read
  // (stale descriptors)
  if (DeviceLevelBeyondLivePairs(dls, blockIdx.y)) {
    return;
  }
  if (graph_params != nullptr && node_tasks == nullptr && used_task_indices != nullptr &&
      static_cast<int>(blockIdx.x) >= graph_params->num_used_tasks) {
    return;
  }
  const unsigned int pair_index = blockIdx.y;
  const bool is_larger = (blockIdx.z == 1);
  const CUDAHybridPairDescriptor* desc = pair_descs + pair_index;
  // desc->{smaller,larger}_valid carries the HOST-known gates (max_depth); the
  // min_data/min_hessian gates are evaluated on-device from the leaf struct so
  // the speculative single-sync flow can enqueue this kernel before the child
  // statistics are read back. In the classic flow the host flags already include
  // the identical data/hessian conditions, so the device check is a no-op.
  if (is_larger ? !desc->larger_valid : !desc->smaller_valid) {
    return;
  }
  const CUDALeafSplitsStruct* leaf_splits = is_larger ? desc->larger_struct : desc->smaller_struct;
  // Under NCCL (use_desc_counts) the struct count is the rank-LOCAL row count
  // while every histogram sum is GLOBAL: deriving cnt_factor from it halves
  // every split's left/right counts (min_data gates then reject globally
  // splittable leaves, and the halved counts poison slots 16/17 -> the next
  // level's global bookkeeping). The descriptor counts are host-written GLOBAL
  // counts there, mirroring the discretized level kernel's host-launched path.
  const data_size_t num_data = use_desc_counts ?
    (is_larger ? desc->num_data_in_larger_leaf : desc->num_data_in_smaller_leaf) :
    leaf_splits->num_data_in_leaf;
  const double leaf_sum_hessians = leaf_splits->sum_of_hessians;
  if (leaf_splits->leaf_index < 0 || num_data <= min_data_in_leaf ||
      leaf_sum_hessians <= min_sum_hessian_in_leaf) {
    return;
  }
  // feature-sampled trees launch one block per USED task only; the output slot
  // keeps the ORIGINAL task index (unused slots are masked out by the sync)
  unsigned int task_index;
  if (node_tasks != nullptr) {
    // cuda_plan key level_bynode_masks: the leaf's own task list (the tasks of its node sample; grid.x is the
    // level's longest list); the sync reads only these slots
    const int* range = node_tasks + 2 * leaf_splits->leaf_index;
    if (static_cast<int>(blockIdx.x) >= range[1]) {
      return;
    }
    task_index = static_cast<unsigned int>(node_tasks[range[0] + static_cast<int>(blockIdx.x)]);
  } else {
    task_index = used_task_indices == nullptr ? blockIdx.x : static_cast<unsigned int>(used_task_indices[blockIdx.x]);
  }
  const SplitFindTask* task = tasks + task_index;
  const double sum_gradients = leaf_splits->sum_of_gradients;
  const double sum_hessians = leaf_sum_hessians + 2 * kEpsilon;
  const double parent_output = leaf_splits->leaf_value;
  // Recompute the parent's gain from the leaf sums, matching CPU's gain_shift
  // (see FindBestSplitsForLeafKernel for the full rationale).
  const double parent_gain = CUDALeafSplits::GetLeafGain<USE_L1, USE_SMOOTHING>(
      sum_gradients, sum_hessians, lambda_l1, lambda_l2, path_smooth,
      max_delta_step, num_data, parent_output);
  const unsigned int output_offset = pair_index * (2 * static_cast<unsigned int>(num_tasks)) +
    (is_larger ? task_index + num_tasks : task_index);
  CUDASplitInfo* out = cuda_best_split_info + output_offset;
  CUDARandom* cuda_random = USE_RAND ?
    (is_larger ? cuda_randoms + task_index * 2 + 1 : cuda_randoms + task_index * 2) : nullptr;
  // cuda_plan key level_bynode_masks: the leaf's own per-node mask row (a subset of the tree's); null otherwise
  const int8_t* is_feature_used = node_masks == nullptr ? is_feature_used_bytree : node_masks[leaf_splits->leaf_index];
  if (is_feature_used[task->inner_feature_index]) {
    const hist_t* hist_ptr = FeatureHistPtr(leaf_splits->hist_in_leaf, task->hist_offset, fp32_hist);
    if (task->is_categorical) {
      // fp32_hist is globally disabled for datasets with categorical features
      const CatHistReaderF64 hist_reader{hist_ptr};
      FindBestSplitsForLeafKernelCategoricalInner<USE_RAND, USE_L1, USE_SMOOTHING, CatHistReaderF64>(
        hist_reader, task, cuda_random,
        lambda_l1, lambda_l2, path_smooth, max_delta_step,
        min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_to_split,
        cat_smooth, cat_l2, max_cat_threshold, min_data_per_group,
        // SupportsBatchedLevel excludes cat_random_search: this launch covers
        // every sibling pair of the level, so its blocks would share (and race
        // on) the per-task CUDARandom the RANDOM search draws from.
        /*cat_random_search=*/0,
        parent_gain, sum_gradients, sum_hessians, num_data, parent_output,
        /*sum_gradients_hessians_total=*/0, out, CatMonotoneBounds{-DBL_MAX, DBL_MAX}, cat_prefix_fast);
    } else if (!task->reverse) {
      FindBestSplitsForLeafKernelInner<USE_RAND, USE_L1, USE_SMOOTHING, false, GAIN_T, /*USE_MC=*/false>(
        hist_ptr, fp32_hist, task, cuda_random,
        lambda_l1, lambda_l2, path_smooth, max_delta_step,
        min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_to_split,
        parent_gain, sum_gradients, sum_hessians, num_data, parent_output,
        // hybrid growth is gated off whenever monotone_constraints is set, so the
        // batched path never sees a binding constraint: pass identity bounds.
        -DBL_MAX, DBL_MAX,
        out);
    } else {
      FindBestSplitsForLeafKernelInner<USE_RAND, USE_L1, USE_SMOOTHING, true, GAIN_T, /*USE_MC=*/false>(
        hist_ptr, fp32_hist, task, cuda_random,
        lambda_l1, lambda_l2, path_smooth, max_delta_step,
        min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_to_split,
        parent_gain, sum_gradients, sum_hessians, num_data, parent_output,
        // hybrid growth is gated off whenever monotone_constraints is set, so the
        // batched path never sees a binding constraint: pass identity bounds.
        -DBL_MAX, DBL_MAX,
        out);
    }
  } else {
    out->is_valid = false;
  }
}

// FindBestSplitsDiscretizedForLevelKernel: cuda_best_split_finder_level.cuh

// CUDASplitInfo::operator= with every field it copies unconditionally loaded before the first store (cuda_plan key
// sync_copy_batched). The operator's field-by-field order compiles to load, store, load, store, ...: a store to dst
// may alias the next field of src, so each load waits for the previous store's data, one global round trip per
// field (~23 in a row). Here the fields are loaded into registers first (one round trip), then stored; the
// categorical and vector-leaf slab copies run exactly as operator= runs them, from the same counts. Callers pass
// structs of two distinct split-info arrays (no overlap), so the stored values are operator='s.
struct SplitInfoFields {
  bool is_valid;
  int leaf_index;
  double gain;
  int inner_feature_index;
  uint32_t threshold;
  bool default_left;
  double left_sum_gradients;
  double left_sum_hessians;
  int64_t left_sum_of_gradients_hessians;
  data_size_t left_count;
  double left_gain;
  double left_value;
  double right_sum_gradients;
  double right_sum_hessians;
  int64_t right_sum_of_gradients_hessians;
  data_size_t right_count;
  double right_gain;
  double right_value;
  int num_cat_threshold;
  int num_vec_targets;
};

__device__ __forceinline__ SplitInfoFields LoadSplitInfoFields(const CUDASplitInfo* src) {
  SplitInfoFields f;
  f.is_valid = src->is_valid;
  f.leaf_index = src->leaf_index;
  f.gain = src->gain;
  f.inner_feature_index = src->inner_feature_index;
  f.threshold = src->threshold;
  f.default_left = src->default_left;
  f.left_sum_gradients = src->left_sum_gradients;
  f.left_sum_hessians = src->left_sum_hessians;
  f.left_sum_of_gradients_hessians = src->left_sum_of_gradients_hessians;
  f.left_count = src->left_count;
  f.left_gain = src->left_gain;
  f.left_value = src->left_value;
  f.right_sum_gradients = src->right_sum_gradients;
  f.right_sum_hessians = src->right_sum_hessians;
  f.right_sum_of_gradients_hessians = src->right_sum_of_gradients_hessians;
  f.right_count = src->right_count;
  f.right_gain = src->right_gain;
  f.right_value = src->right_value;
  f.num_cat_threshold = src->num_cat_threshold;
  f.num_vec_targets = src->num_vec_targets;
  return f;
}

// *dst = *src given f = LoadSplitInfoFields(src)
__device__ __forceinline__ void StoreSplitInfoFields(CUDASplitInfo* dst, const SplitInfoFields& f,
                                                     const CUDASplitInfo* src) {
  dst->is_valid = f.is_valid;
  dst->leaf_index = f.leaf_index;
  dst->gain = f.gain;
  dst->inner_feature_index = f.inner_feature_index;
  dst->threshold = f.threshold;
  dst->default_left = f.default_left;
  dst->left_sum_gradients = f.left_sum_gradients;
  dst->left_sum_hessians = f.left_sum_hessians;
  dst->left_sum_of_gradients_hessians = f.left_sum_of_gradients_hessians;
  dst->left_count = f.left_count;
  dst->left_gain = f.left_gain;
  dst->left_value = f.left_value;
  dst->right_sum_gradients = f.right_sum_gradients;
  dst->right_sum_hessians = f.right_sum_hessians;
  dst->right_sum_of_gradients_hessians = f.right_sum_of_gradients_hessians;
  dst->right_count = f.right_count;
  dst->right_gain = f.right_gain;
  dst->right_value = f.right_value;
  dst->num_cat_threshold = f.num_cat_threshold;
  if (f.num_cat_threshold > 0 && dst->cat_threshold != nullptr) {
    if (src->cat_threshold != nullptr) {
      for (int i = 0; i < f.num_cat_threshold; ++i) {
        dst->cat_threshold[i] = src->cat_threshold[i];
      }
      if (dst->cat_threshold_real != nullptr && src->cat_threshold_real != nullptr) {
        for (int i = 0; i < f.num_cat_threshold; ++i) {
          dst->cat_threshold_real[i] = src->cat_threshold_real[i];
        }
      }
    } else {
      dst->num_cat_threshold = 0;
    }
  }
  dst->num_vec_targets = f.num_vec_targets;
  if (f.num_vec_targets > 0 && dst->vec_payload != nullptr) {
    if (src->vec_payload != nullptr) {
      for (int i = 0; i < kNumVecPayloadFields * f.num_vec_targets; ++i) {
        dst->vec_payload[i] = src->vec_payload[i];
      }
    } else {
      dst->num_vec_targets = 0;
    }
  }
}

// sync_copy_batched's block reduction for the used-task sync when every found gain is finite: there
// OtherIsBetterWithTieBreak<double> (tolerance fmax(|a|, |b|) * 0 = 0) is "higher gain, or equal gain and lower
// index", and found beats not found. The key maps a finite gain to an unsigned integer of the same order (-0 shares
// +0's key: they compare equal), not found to 0, below every finite gain's key; the reduction is the maximum of
// (key, then lower index) in integer compares instead of a chain of fp64 compares. Found entries have distinct
// indices (distinct tasks), so the order is strict and the maximum is the original's winner; not-found entries
// all carry the same index (position 0's slot), as in the original.
__device__ __forceinline__ uint64_t FiniteGainOrderKey(const bool found, const double gain) {
  uint64_t bits = static_cast<uint64_t>(__double_as_longlong(gain));
  if (bits == 0x8000000000000000ull) bits = 0;
  const uint64_t key = (bits >> 63) != 0 ? ~bits : (bits | 0x8000000000000000ull);
  return found ? key : 0ull;
}

// blockDim.x a multiple of 32, at most 32 warps; the result is valid in thread 0
__device__ __forceinline__ uint32_t ReduceBestKeyBlock(uint64_t key, uint32_t index, uint64_t* shared_key,
                                                       uint32_t* shared_index) {
  const uint32_t lane = threadIdx.x % WARPSIZE;
  const uint32_t warp_id = threadIdx.x / WARPSIZE;
  const uint32_t num_warps = blockDim.x / WARPSIZE;
#pragma unroll
  for (uint32_t offset = WARPSIZE / 2; offset > 0; offset >>= 1) {
    const uint64_t other_key = __shfl_down_sync(0xffffffffu, key, offset);
    const uint32_t other_index = __shfl_down_sync(0xffffffffu, index, offset);
    if (other_key > key || (other_key == key && other_index < index)) {
      key = other_key;
      index = other_index;
    }
  }
  if (lane == 0) {
    shared_key[warp_id] = key;
    shared_index[warp_id] = index;
  }
  __syncthreads();
  if (warp_id == 0) {
    key = lane < num_warps ? shared_key[lane] : 0ull;
    index = lane < num_warps ? shared_index[lane] : 0xffffffffu;
#pragma unroll
    for (uint32_t offset = WARPSIZE / 2; offset > 0; offset >>= 1) {
      const uint64_t other_key = __shfl_down_sync(0xffffffffu, key, offset);
      const uint32_t other_index = __shfl_down_sync(0xffffffffu, index, offset);
      if (other_key > key || (other_key == key && other_index < index)) {
        key = other_key;
        index = other_index;
      }
    }
  }
  return index;
}

// Batched reduction over the per-pair task regions: blockIdx.x = 0 (smaller) / 1
// (larger), blockIdx.y = pair, blockIdx.z = task block (num_tasks may exceed one
// sync block for wide datasets). Each block reduces its slice of one leaf's
// 2 * num_tasks region exactly like SyncBestSplitForLeafKernel (same block size,
// same task slicing, same reduction order, hence bit-identical results) and
// writes that leaf's slot of the per-leaf best-split cache (block z writes slot
// leaf + z * num_leaves, exactly like the per-pair kernel); leaves of different
// pairs are disjoint, so no conflicts. Multi-block leaves are merged afterwards
// by SyncBestSplitForLevelKernelAllBlocks (the per-pair AllBlocks replica).
// BATCHED (cuda_plan key sync_copy_batched, host-launched flow): when every found gain of the block is finite, the
// block reduction is ReduceBestKeyBlock (the same winner: found entries have distinct slots; not-found entries tie on
// key 0 and the lowest index, thread 0's own slot, as ReduceBestGain keeps it) and thread 0 copies the winner with
// LoadSplitInfoFields / StoreSplitInfoFields; otherwise ReduceBestGain as before.
template <bool BATCHED = false>
__global__ void SyncBestSplitForLevelKernel(
  const CUDAHybridPairDescriptor* pair_descs,
  CUDASplitInfo* cuda_leaf_best_split_info,
  const SplitFindTask* tasks,
  const int8_t* is_feature_used_bytree_arg,
  const int8_t* const* node_masks,
  const CUDASplitInfo* cuda_best_split_info,
  const int num_tasks,
  const int num_leaves,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const bool gate_on_desc_counts,
  const CUDADeviceLevelState* dls) {
  // cuda_plan key device_levels: a worst-case launch's pair past the level's live pairs
  if (DeviceLevelBeyondLivePairs(dls, blockIdx.y)) {
    return;
  }
  __shared__ double shared_gain_buffer[WARPSIZE];
  __shared__ bool shared_found_buffer[WARPSIZE];
  __shared__ uint32_t shared_thread_index_buffer[WARPSIZE];
  const unsigned int pair_index = blockIdx.y;
  const bool is_larger = (blockIdx.x == 1);
  const unsigned int leaf_block_index = blockIdx.z;
  const CUDAHybridPairDescriptor* desc = pair_descs + pair_index;
  // leaf index and validity mirror the find kernel: the leaf index comes from
  // the struct (written by the batched apply kernels; equal to the host value in
  // the classic flow) and the host validity flags are combined (bitwise AND) with the on-device
  // min_data/min_hessian gates so the speculative single-sync flow needs no
  // host-side child statistics.
  const CUDALeafSplitsStruct* leaf_splits = is_larger ? desc->larger_struct : desc->smaller_struct;
  const int leaf_index = leaf_splits->leaf_index;
  if (leaf_index < 0) {
    return;
  }
  bool leaf_valid = is_larger ? (desc->larger_valid != 0) : (desc->smaller_valid != 0);
  // Under NCCL (gate_on_desc_counts) the struct's num_data_in_leaf is the
  // rank-LOCAL row count -- gating on it re-imposes min_data_in_leaf per rank
  // and silently prunes leaves that are globally splittable (a 2-rank run cut
  // trees at half size). The descriptor counts are host-written GLOBAL counts
  // there; the struct hessian sums are global either way.
  const data_size_t gate_num_data = gate_on_desc_counts ?
    (is_larger ? desc->num_data_in_larger_leaf : desc->num_data_in_smaller_leaf) :
    leaf_splits->num_data_in_leaf;
  leaf_valid = leaf_valid && gate_num_data > min_data_in_leaf &&
    leaf_splits->sum_of_hessians > min_sum_hessian_in_leaf;
  if (!leaf_valid) {
    // mirror SetInvalidLeafSplitInfoKernel of the per-pair path (block-slot
    // copies for z >= 1 stay stale, so the AllBlocks merge skips invalid leaves)
    if (threadIdx.x == 0 && leaf_block_index == 0) {
      cuda_leaf_best_split_info[leaf_index].is_valid = false;
    }
    return;
  }
  const uint32_t threadIdx_x = threadIdx.x;
  const CUDASplitInfo* pair_split_info = cuda_best_split_info +
    static_cast<size_t>(pair_index) * (2 * static_cast<size_t>(num_tasks));
  bool best_found = false;
  double best_gain = kMinScore;
  const int task_index = static_cast<int>(leaf_block_index * blockDim.x + threadIdx_x);
  const uint32_t read_index = is_larger ? static_cast<uint32_t>(task_index + num_tasks) : static_cast<uint32_t>(task_index);
  // The nothing-found default MUST name a slot of THIS role (in bounds).
  // It used to be plain 0 == (smaller role, task 0): when this role's fresh
  // search found no valid split, thread 0 then consulted the SMALLER role's
  // task-0 slot -- which is stale whenever the smaller sibling was skipped
  // (e.g. it sits at exactly min_data_in_leaf), because the find kernel
  // early-returns for invalid roles and never rewrites their slots. The
  // is_valid flag left there by an EARLIER level passed the final guard, and
  // an ancestor's candidate (tagged with tasks[0]'s feature, the lowest real
  // feature index) was resurrected as this leaf's best split: min_data
  // violations, leaf_weight != leaf_count, and unreachable leaves in the
  // serialized model. An own-role default is always safe: the slot is fresh
  // whenever this (valid) role was searched, and the mask re-check below
  // rejects tasks the compacted find skipped.
  const int safe_task_index = task_index < num_tasks ? task_index : num_tasks - 1;
  uint32_t shared_read_index = is_larger ? static_cast<uint32_t>(safe_task_index + num_tasks)
                                         : static_cast<uint32_t>(safe_task_index);
  // cuda_plan key level_bynode_masks: the find launched the leaf's own task list, so its node mask names the slots
  // written for it
  const int8_t* is_feature_used_bytree = node_masks != nullptr ? node_masks[leaf_index] : is_feature_used_bytree_arg;
  // Feature-sampled trees launch the batched find over USED tasks only, leaving
  // unused tasks' output slots stale; mask them to not-found here. This is
  // bit-identical to the per-pair reduction, where those lanes hold the
  // is_valid=false slots the (full-grid) find would have written: a not-found
  // lane never propagates its gain/read-index through ReduceBestGain.
  if (task_index < num_tasks &&
      (is_feature_used_bytree == nullptr ||
       is_feature_used_bytree[tasks[task_index].inner_feature_index])) {
    best_found = pair_split_info[read_index].is_valid;
    best_gain = pair_split_info[read_index].gain;
    shared_read_index = read_index;
  }
  bool finite_keys = false;
  if (BATCHED) {
    finite_keys = !__syncthreads_or(best_found && !isfinite(best_gain));
  } else {
    __syncthreads();
  }
  uint32_t best_read_index;
  if (BATCHED && finite_keys) {
    __shared__ uint64_t shared_key_buffer[BATCHED ? WARPSIZE : 1];
    best_read_index = ReduceBestKeyBlock(FiniteGainOrderKey(best_found, best_gain), shared_read_index,
                                         shared_key_buffer, shared_thread_index_buffer);
  } else {
    best_read_index = ReduceBestGain(best_gain, best_found, shared_read_index,
        shared_gain_buffer, shared_found_buffer, shared_thread_index_buffer);
  }
  if (threadIdx.x == 0) {
    CUDASplitInfo* cuda_split_info = cuda_leaf_best_split_info +
      static_cast<unsigned int>(leaf_index) + leaf_block_index * static_cast<unsigned int>(num_leaves);
    const int best_task_index = best_read_index >= static_cast<uint32_t>(num_tasks) ?
      static_cast<int>(best_read_index) - num_tasks : static_cast<int>(best_read_index);
    // when nothing was found the reduction returns thread 0's own lane, whose
    // slot may be stale under task compaction: re-apply the mask before reading
    const bool best_task_used = is_feature_used_bytree == nullptr ||
      is_feature_used_bytree[tasks[best_task_index].inner_feature_index];
    const CUDASplitInfo* best_split_info = pair_split_info + best_read_index;
    if (BATCHED) {
      // best_task_index is a task index whatever the slot holds: both loads in bounds
      const int best_feature = tasks[best_task_index].inner_feature_index;
      const SplitInfoFields best = LoadSplitInfoFields(best_split_info);
      if (best_task_used && best.is_valid) {
        StoreSplitInfoFields(cuda_split_info, best, best_split_info);
        cuda_split_info->inner_feature_index = best_feature;
        cuda_split_info->is_valid = true;
      } else {
        cuda_split_info->gain = kMinScore;
        cuda_split_info->is_valid = false;
      }
    } else if (best_task_used && best_split_info->is_valid) {
      *cuda_split_info = *best_split_info;
      cuda_split_info->inner_feature_index = tasks[best_task_index].inner_feature_index;
      cuda_split_info->is_valid = true;
    } else {
      cuda_split_info->gain = kMinScore;
      cuda_split_info->is_valid = false;
    }
  }
}

// Cross-block merge for wide datasets (num_tasks > one sync block): one block per
// (leaf role, pair) sequentially folds block slots 1..num_blocks_per_leaf-1 into
// slot 0 with the exact comparison (and hence tie-break order: the LOWEST task
// block wins ties) of the per-pair SyncBestSplitForLeafKernelAllBlocks.
__global__ void SyncBestSplitForLevelKernelAllBlocks(
  const CUDAHybridPairDescriptor* pair_descs,
  CUDASplitInfo* cuda_leaf_best_split_info,
  const unsigned int num_blocks_per_leaf,
  const int num_leaves,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const bool gate_on_desc_counts,
  const CUDADeviceLevelState* dls) {
  // cuda_plan key device_levels: a worst-case launch's pair past the level's live pairs
  if (DeviceLevelBeyondLivePairs(dls, blockIdx.y)) {
    return;
  }
  const unsigned int pair_index = blockIdx.y;
  const bool is_larger = (blockIdx.x == 1);
  const CUDAHybridPairDescriptor* desc = pair_descs + pair_index;
  const CUDALeafSplitsStruct* leaf_splits = is_larger ? desc->larger_struct : desc->smaller_struct;
  const int leaf_index = leaf_splits->leaf_index;
  if (leaf_index < 0) {
    return;
  }
  bool leaf_valid = is_larger ? (desc->larger_valid != 0) : (desc->smaller_valid != 0);
  // same NCCL local-vs-global count distinction as SyncBestSplitForLevelKernel
  const data_size_t gate_num_data = gate_on_desc_counts ?
    (is_larger ? desc->num_data_in_larger_leaf : desc->num_data_in_smaller_leaf) :
    leaf_splits->num_data_in_leaf;
  leaf_valid = leaf_valid && gate_num_data > min_data_in_leaf &&
    leaf_splits->sum_of_hessians > min_sum_hessian_in_leaf;
  if (!leaf_valid) {
    // the sync kernel's block-slot copies were skipped for this leaf
    return;
  }
  CUDASplitInfo* leaf_split_info = cuda_leaf_best_split_info + leaf_index;
  for (unsigned int block_index = 1; block_index < num_blocks_per_leaf; ++block_index) {
    const unsigned int leaf_read_pos = static_cast<unsigned int>(leaf_index) +
      block_index * static_cast<unsigned int>(num_leaves);
    const CUDASplitInfo* other_split_info = cuda_leaf_best_split_info + leaf_read_pos;
    if ((other_split_info->is_valid && leaf_split_info->is_valid &&
      other_split_info->gain > leaf_split_info->gain) ||
        (!leaf_split_info->is_valid && other_split_info->is_valid)) {
      *leaf_split_info = *other_split_info;
    }
  }
}

// Used-task level sync (cuda_plan key sync_used_tasks): one block per (leaf role, pair) replaces
// SyncBestSplitForLevelKernel's blocks of NUM_TASKS_PER_SYNC_BLOCK tasks over every task plus the AllBlocks merge.
// Each thread folds the used tasks at positions threadIdx.x, threadIdx.x + blockDim.x, ... (ascending task order;
// used_task_indices == nullptr means every task) keeping the first strict maximum, then the block reduces through
// ReduceBestGain. With finite gains, OtherIsBetterWithTieBreak (fp64: no tolerance) and the merge's strict ">"
// with the lower block holding both order (gain, then lower task) strictly, and unused or not-found lanes never
// win, so the original's winner is the unique maximum of the found used tasks, which any fold order returns. A
// non-finite found gain breaks the total order, so then the block replays the original exactly: every
// 1024-task block's 32 warps (run as virtual warps, same lanes, same shuffle tree), its 32-warp reduction and
// mask, then the merge's sequential fold over blocks. Only slot leaf_index is written, with the value the
// original leaves there; the per-block slots leaf + z * num_leaves are scratch of the merge.
// The used-task reads do not depend on the leaf, so they are issued before the leaf's validity loads.
// BATCHED (cuda_plan key sync_copy_batched): the winner's slot, its validity and its task's feature index are
// loaded in one batch before any store (LoadSplitInfoFields / StoreSplitInfoFields), the same values written.
// blockDim.x: a multiple of 32, at most NUM_TASKS_PER_SYNC_BLOCK.
// cuda_plan key readback_fused: warp 0 of the block copies the leaf entry its thread 0 has just written (the whole
// struct, exactly the bytes a copy of the device array would carry) into the mapped host staging; the caller is the
// whole block, after thread 0's stores (no-op without a staging pointer)
__device__ __forceinline__ void MirrorLeafBestSplitEntry(const CUDASplitInfo* entry, CUDASplitInfo* mirror_entry) {
  static_assert(sizeof(CUDASplitInfo) % sizeof(uint64_t) == 0, "CUDASplitInfo is copied in 8-byte words");
  constexpr int kWords = static_cast<int>(sizeof(CUDASplitInfo) / sizeof(uint64_t));
  if (mirror_entry == nullptr || threadIdx.x >= WARPSIZE) {
    return;
  }
  // thread 0's stores to the entry are visible to its warp after the warp barrier
  __syncwarp();
  const volatile uint64_t* src = reinterpret_cast<const volatile uint64_t*>(entry);
  uint64_t* dst = reinterpret_cast<uint64_t*>(mirror_entry);
  for (int w = static_cast<int>(threadIdx.x); w < kWords; w += WARPSIZE) {
    dst[w] = src[w];
  }
}

template <bool BATCHED>
__device__ __forceinline__ void SyncBestSplitForLevelUsedTasksBody(
  const CUDAHybridPairDescriptor* pair_descs,
  CUDASplitInfo* cuda_leaf_best_split_info,
  const SplitFindTask* tasks,
  const int8_t* is_feature_used_bytree_arg,
  const int* used_task_indices_arg,
  const int num_used_tasks_arg,
  const int8_t* const* node_masks,
  const int* node_tasks,
  const CUDASplitInfo* cuda_best_split_info,
  const int num_tasks,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const bool gate_on_desc_counts,
  CUDASplitInfo* leaf_best_split_mirror) {
  constexpr int kReplayWarps = NUM_TASKS_PER_SYNC_BLOCK / WARPSIZE;
  __shared__ double shared_gain_buffer[kReplayWarps];
  __shared__ bool shared_found_buffer[kReplayWarps];
  __shared__ uint32_t shared_thread_index_buffer[kReplayWarps];
  const unsigned int pair_index = blockIdx.y;
  const bool is_larger = (blockIdx.x == 1);
  const CUDASplitInfo* pair_split_info = cuda_best_split_info +
    static_cast<size_t>(pair_index) * (2 * static_cast<size_t>(num_tasks));
  const uint32_t role_offset = is_larger ? static_cast<uint32_t>(num_tasks) : 0u;
  const int8_t* is_feature_used_bytree = is_feature_used_bytree_arg;
  const int* used_task_indices = used_task_indices_arg;
  int num_used_tasks = num_used_tasks_arg;
  bool node_list_empty = false;
  if (node_tasks != nullptr) {
    // cuda_plan key level_bynode_masks: the find launched each leaf's own task list (unlisted slots are stale), so
    // the fold runs over that list and the exact replay masks with the leaf's node mask; a leaf with an empty list
    // (or an invalid role, whose table entries are stale) folds nothing and is written invalid below
    const CUDAHybridPairDescriptor* node_desc = pair_descs + pair_index;
    const CUDALeafSplitsStruct* node_leaf = is_larger ? node_desc->larger_struct : node_desc->smaller_struct;
    const int node_leaf_index = node_leaf->leaf_index;
    const bool role_valid = is_larger ? (node_desc->larger_valid != 0) : (node_desc->smaller_valid != 0);
    num_used_tasks = 0;
    if (node_leaf_index >= 0 && role_valid) {
      const int* range = node_tasks + 2 * node_leaf_index;
      used_task_indices = node_tasks + range[0];
      num_used_tasks = range[1];
      is_feature_used_bytree = node_masks[node_leaf_index];
    }
    node_list_empty = num_used_tasks == 0;
  }
  bool found = false;
  bool non_finite = false;
  double gain = kMinScore;
  // a thread that finds nothing keeps the slot of position 0, which thread 0 reads and finds invalid, so a
  // reduction that finds nothing returns an invalid slot
  uint32_t read_index = role_offset +
    static_cast<uint32_t>(used_task_indices != nullptr && num_used_tasks > 0 ? used_task_indices[0] : 0);
  const CUDAHybridPairDescriptor* desc = pair_descs + pair_index;
  const CUDALeafSplitsStruct* leaf_splits;
  int leaf_index;
  bool leaf_valid;
  if (BATCHED) {
    // the fold in chunks of kFold positions per thread (pos, pos + blockDim.x, ...: the same ascending order):
    // a chunk's task-index loads, then its validity and gain loads (the gain is loaded whatever the validity, so it
    // does not wait for it), then its compares; the leaf descriptor's loads go out with the first chunk's
    constexpr int kFold = 4;
    const int stride = static_cast<int>(blockDim.x);
    uint32_t idx[kFold];
    bool valid[kFold];
    double task_gain[kFold];
    auto load_indices = [&](const int first) {
#pragma unroll
      for (int k = 0; k < kFold; ++k) {
        const int pos = first + k * stride;
        idx[k] = role_offset + static_cast<uint32_t>(
          pos < num_used_tasks ? (used_task_indices != nullptr ? used_task_indices[pos] : pos) : 0);
      }
    };
    // a leaf the descriptor marks invalid is written invalid below whatever the fold finds: its slots are not read
    // (the flag arrives with the task indices, so the slot loads wait no longer)
    bool fold_slots = true;
    auto load_slots = [&](const int first) {
#pragma unroll
      for (int k = 0; k < kFold; ++k) {
        valid[k] = false;
        task_gain[k] = 0.0;
        if (fold_slots && first + k * stride < num_used_tasks) {
          valid[k] = pair_split_info[idx[k]].is_valid;
          task_gain[k] = pair_split_info[idx[k]].gain;
        }
      }
    };
    auto fold = [&]() {
#pragma unroll
      for (int k = 0; k < kFold; ++k) {
        if (valid[k]) {
          non_finite = non_finite || !isfinite(task_gain[k]);
          if (!found || task_gain[k] > gain) {
            found = true;
            gain = task_gain[k];
            read_index = idx[k];
          }
        }
      }
    };
    const int first = static_cast<int>(threadIdx.x);
    load_indices(first);
    leaf_splits = is_larger ? desc->larger_struct : desc->smaller_struct;
    const bool desc_valid = is_larger ? (desc->larger_valid != 0) : (desc->smaller_valid != 0);
    const data_size_t desc_num_data = is_larger ? desc->num_data_in_larger_leaf : desc->num_data_in_smaller_leaf;
    fold_slots = desc_valid;
    load_slots(first);
    leaf_index = leaf_splits->leaf_index;
    // same NCCL local-vs-global count distinction as SyncBestSplitForLevelKernel
    const data_size_t gate_num_data = gate_on_desc_counts ? desc_num_data : leaf_splits->num_data_in_leaf;
    const double leaf_sum_hessians = leaf_splits->sum_of_hessians;
    fold();
    for (int next = first + kFold * stride; next < num_used_tasks; next += kFold * stride) {
      load_indices(next);
      load_slots(next);
      fold();
    }
    if (leaf_index < 0) {
      return;
    }
    leaf_valid = desc_valid && gate_num_data > min_data_in_leaf && leaf_sum_hessians > min_sum_hessian_in_leaf &&
      !node_list_empty;
  } else {
    for (int pos = static_cast<int>(threadIdx.x); pos < num_used_tasks; pos += static_cast<int>(blockDim.x)) {
      const uint32_t task_read_index = role_offset +
        static_cast<uint32_t>(used_task_indices != nullptr ? used_task_indices[pos] : pos);
      if (pair_split_info[task_read_index].is_valid) {
        const double task_gain = pair_split_info[task_read_index].gain;
        non_finite = non_finite || !isfinite(task_gain);
        if (!found || task_gain > gain) {
          found = true;
          gain = task_gain;
          read_index = task_read_index;
        }
      }
    }
    leaf_splits = is_larger ? desc->larger_struct : desc->smaller_struct;
    leaf_index = leaf_splits->leaf_index;
    if (leaf_index < 0) {
      return;
    }
    leaf_valid = is_larger ? (desc->larger_valid != 0) : (desc->smaller_valid != 0);
    // same NCCL local-vs-global count distinction as SyncBestSplitForLevelKernel
    const data_size_t gate_num_data = gate_on_desc_counts ?
      (is_larger ? desc->num_data_in_larger_leaf : desc->num_data_in_smaller_leaf) :
      leaf_splits->num_data_in_leaf;
    leaf_valid = leaf_valid && gate_num_data > min_data_in_leaf &&
      leaf_splits->sum_of_hessians > min_sum_hessian_in_leaf && !node_list_empty;
  }
  CUDASplitInfo* cuda_split_info = cuda_leaf_best_split_info + leaf_index;
  CUDASplitInfo* mirror_entry = leaf_best_split_mirror != nullptr ? leaf_best_split_mirror + leaf_index : nullptr;
  if (!leaf_valid) {
    if (threadIdx.x == 0) {
      cuda_split_info->is_valid = false;
    }
    MirrorLeafBestSplitEntry(cuda_split_info, mirror_entry);
    return;
  }
  if (!__syncthreads_or(non_finite)) {
    __shared__ uint64_t shared_key_buffer[BATCHED ? kReplayWarps : 1];
    const uint32_t best_read_index = BATCHED ?
      ReduceBestKeyBlock(FiniteGainOrderKey(found, gain), read_index, shared_key_buffer, shared_thread_index_buffer) :
      ReduceBestGain(gain, found, read_index, shared_gain_buffer, shared_found_buffer, shared_thread_index_buffer);
    if (threadIdx.x == 0) {
      const CUDASplitInfo* best_split_info = pair_split_info + best_read_index;
      if (BATCHED) {
        // best_read_index - role_offset is always a task index (a used task, or position 0's), so both loads are
        // in bounds whatever the slot holds
        const int best_feature = tasks[best_read_index - role_offset].inner_feature_index;
        const SplitInfoFields best = LoadSplitInfoFields(best_split_info);
        if (best.is_valid) {
          StoreSplitInfoFields(cuda_split_info, best, best_split_info);
          cuda_split_info->inner_feature_index = best_feature;
          cuda_split_info->is_valid = true;
        } else {
          cuda_split_info->gain = kMinScore;
          cuda_split_info->is_valid = false;
        }
      } else if (best_split_info->is_valid) {
        *cuda_split_info = *best_split_info;
        cuda_split_info->inner_feature_index = tasks[best_read_index - role_offset].inner_feature_index;
        cuda_split_info->is_valid = true;
      } else {
        cuda_split_info->gain = kMinScore;
        cuda_split_info->is_valid = false;
      }
    }
    MirrorLeafBestSplitEntry(cuda_split_info, mirror_entry);
    return;
  }
  // exact replay of SyncBestSplitForLevelKernel (blocks of NUM_TASKS_PER_SYNC_BLOCK threads: warp w, lane l holds
  // task z * NUM_TASKS_PER_SYNC_BLOCK + 32 w + l) and the AllBlocks merge; only thread 0's merge state is used
  const uint32_t lane = threadIdx.x % WARPSIZE;
  const int warp_id = static_cast<int>(threadIdx.x / WARPSIZE);
  const int num_warps = static_cast<int>(blockDim.x / WARPSIZE);
  bool merged_valid = false;
  double merged_gain = kMinScore;
  uint32_t merged_read_index = 0;
  const int num_blocks_per_leaf = (num_tasks + NUM_TASKS_PER_SYNC_BLOCK - 1) / NUM_TASKS_PER_SYNC_BLOCK;
  for (int block_index = 0; block_index < num_blocks_per_leaf; ++block_index) {
    for (int virtual_warp = warp_id; virtual_warp < kReplayWarps; virtual_warp += num_warps) {
      const int task_index = block_index * NUM_TASKS_PER_SYNC_BLOCK + virtual_warp * WARPSIZE + static_cast<int>(lane);
      const int safe_task_index = task_index < num_tasks ? task_index : num_tasks - 1;
      bool best_found = false;
      double best_gain = kMinScore;
      uint32_t shared_read_index = role_offset + static_cast<uint32_t>(safe_task_index);
      if (task_index < num_tasks &&
          (is_feature_used_bytree == nullptr ||
           is_feature_used_bytree[tasks[task_index].inner_feature_index])) {
        shared_read_index = role_offset + static_cast<uint32_t>(task_index);
        best_found = pair_split_info[shared_read_index].is_valid;
        best_gain = pair_split_info[shared_read_index].gain;
      }
      ReduceBestGainWarp(best_gain, best_found, shared_read_index, shared_gain_buffer + virtual_warp,
                         shared_found_buffer + virtual_warp, shared_thread_index_buffer + virtual_warp);
    }
    __syncthreads();
    if (warp_id == 0) {
      // ReduceBestGain's second stage with its block of kReplayWarps warps
      const bool has_warp = lane < static_cast<uint32_t>(kReplayWarps);
      const uint32_t best_read_index = ReduceBestGainBlock(
        has_warp ? shared_gain_buffer[lane] : static_cast<double>(kMinScore),
        has_warp ? shared_found_buffer[lane] : false,
        has_warp ? shared_thread_index_buffer[lane] : 0u);
      if (lane == 0) {
        const int best_task_index = static_cast<int>(best_read_index - role_offset);
        const bool best_task_used = is_feature_used_bytree == nullptr ||
          is_feature_used_bytree[tasks[best_task_index].inner_feature_index];
        const CUDASplitInfo* best_split_info = pair_split_info + best_read_index;
        const bool block_valid = best_task_used && best_split_info->is_valid;
        const double block_gain = block_valid ? best_split_info->gain : static_cast<double>(kMinScore);
        if (block_index == 0 || (block_valid && merged_valid && block_gain > merged_gain) ||
            (!merged_valid && block_valid)) {
          merged_valid = block_valid;
          merged_gain = block_gain;
          merged_read_index = best_read_index;
        }
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    if (merged_valid) {
      *cuda_split_info = pair_split_info[merged_read_index];
      cuda_split_info->inner_feature_index = tasks[merged_read_index - role_offset].inner_feature_index;
      cuda_split_info->is_valid = true;
    } else {
      cuda_split_info->gain = kMinScore;
      cuda_split_info->is_valid = false;
    }
  }
  MirrorLeafBestSplitEntry(cuda_split_info, mirror_entry);
}

// DL (cuda_plan key device_levels): the last block runs the next prefix level's select (DeviceLevelSelectBlockFast,
// the config staged in shared memory)
template <bool BATCHED, bool DL = false>
__global__ void SyncBestSplitForLevelUsedTasksKernel(
  const CUDAHybridPairDescriptor* pair_descs,
  CUDASplitInfo* cuda_leaf_best_split_info,
  const SplitFindTask* tasks,
  const int8_t* is_feature_used_bytree_arg,
  const int* used_task_indices_arg,
  const int num_used_tasks_arg,
  const int8_t* const* node_masks,
  const int* node_tasks,
  const CUDASplitInfo* cuda_best_split_info,
  const int num_tasks,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const bool gate_on_desc_counts,
  CUDASplitInfo* leaf_best_split_mirror,
  const CUDADeviceLevelState* dls,
  const CUDADeviceLevelConfig* select_cfg,
  const CUDADeviceTreeGraphParams* graph_params = nullptr) {
  PdlWaitForProducer();  // cuda_plan key pdl_level_chain: the find kernel's slots are complete and visible
  if (DeviceLevelBeyondLivePairs(dls, blockIdx.y)) {
    return;  // cuda_plan key device_levels: a worst-case launch's pair past the level's live pairs
  }
  const int eff_num_used_tasks = (graph_params != nullptr && used_task_indices_arg != nullptr) ?
    graph_params->num_used_tasks : num_used_tasks_arg;
  SyncBestSplitForLevelUsedTasksBody<BATCHED>(pair_descs, cuda_leaf_best_split_info, tasks, is_feature_used_bytree_arg, used_task_indices_arg, eff_num_used_tasks, node_masks, node_tasks, cuda_best_split_info, num_tasks, min_data_in_leaf, min_sum_hessian_in_leaf, gate_on_desc_counts, leaf_best_split_mirror);
  if constexpr (DL) {
    // cuda_plan key device_levels: the last block of the level's live pairs to write its leaf entry runs the next
    // level's select (DeviceLevelSelectBlock) on every leaf's entry; each block's writes are fenced before it counts
    __shared__ int s_last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      const unsigned int expected = 2u * static_cast<unsigned int>(dls->live_pairs);
      CUDADeviceLevelState* st = select_cfg->state;
      s_last = atomicAdd(&st->sync_blocks_done, 1u) + 1u == expected ? 1 : 0;
    }
    __syncthreads();
    if (s_last != 0) {
      __threadfence();
      // read through the global pointer, every field access after a store is a reload (the compiler cannot rule
      // out aliasing); one shared copy of the config serves the whole select
      __shared__ CUDADeviceLevelConfig s_cfg;
      static_assert(sizeof(CUDADeviceLevelConfig) % sizeof(uint64_t) == 0, "the config is copied as 8-byte words");
      constexpr int kCfgWords = static_cast<int>(sizeof(CUDADeviceLevelConfig) / sizeof(uint64_t));
      for (int w = static_cast<int>(threadIdx.x); w < kCfgWords; w += static_cast<int>(blockDim.x)) {
        reinterpret_cast<uint64_t*>(&s_cfg)[w] = reinterpret_cast<const uint64_t*>(select_cfg)[w];
      }
      __syncthreads();
      DeviceLevelSelectBlockFast<kDeviceLevelMaxPairs>(s_cfg, dls->levels_applied);
      if (threadIdx.x == 0) {
        s_cfg.state->sync_blocks_done = 0;
      }
    }
  }
}

// The level find kernels' L1 / path-smoothing instantiation for this finder's config, chosen by the per-pair search's
// predicates (DEFINE_LEAF_SPLIT_DISPATCH: lambda_l1 > 0, path_smooth > 0).
template <typename LAUNCH>
void DispatchLevelL1Smoothing(const bool use_l1, const bool use_smoothing, LAUNCH&& launch) {
  if (!use_l1) {
    if (!use_smoothing) {
      launch(std::false_type{}, std::false_type{});
    } else {
      launch(std::false_type{}, std::true_type{});
    }
  } else {
    if (!use_smoothing) {
      launch(std::true_type{}, std::false_type{});
    } else {
      launch(std::true_type{}, std::true_type{});
    }
  }
}

// One-thread-per-(task, leaf) non-quantized fp64 level split finder.
// The block-per-task kernel (FindBestSplitsForLevelKernel) launches 256 threads per task while
// SequentialPrefixSumPair executes on only 2 lanes, leaving 254/256 threads idle and capping SM
// occupancy to ~6 concurrent serial fp64 chains. Running one thread per task across 32-thread blocks
// keeps all 32 lanes of every warp executing independent CPU-order fp64 scans in lockstep (16x
// higher fp64 lane utilization, zero per-bin shared memory, and zero cross-warp barriers), while
// maintaining an exact running fp32 SplitGainBoundsF32 upper-bound filter to skip fp64 divisions on
// provably non-winning thresholds. Every arithmetic expression, scan order, tie-break (strict '>' in
// ascending position order), and child write-out matches FindBestSplitsForLeafKernelInner bit-for-bit.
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

__device__ __forceinline__ void EvalNumericalCandidateF64(
    const double sl_g, const double sl_h, const double sr_g, const double sr_h,
    const data_size_t lc, const data_size_t rc,
    const data_size_t min_data_in_leaf, const double min_sum_hessian_in_leaf,
    const double lambda_l1, const double lambda_l2, const double path_smooth,
    const double max_delta_step, const double parent_output,
    const double min_gain_shift, const bool can_prune,
    const uint32_t threshold, const double acc_grad, const double acc_hess,
    const data_size_t acc_cnt, float* best_lo, bool* best_found,
    double* best_gain, uint32_t* best_threshold,
    double* best_local_grad, double* best_local_hess, data_size_t* best_local_cnt) {
  if (!(sl_h >= min_sum_hessian_in_leaf && lc >= min_data_in_leaf &&
        sr_h >= min_sum_hessian_in_leaf && rc >= min_data_in_leaf)) {
    return;
  }
  if (can_prune) {
    float bound_lo = -INFINITY;
    float bound_hi = INFINITY;
    SplitGainBoundsF32(sl_g, sl_h, sr_g, sr_h, lambda_l2, &bound_lo, &bound_hi);
    const bool pruned = (*best_lo > 0.0f && bound_hi < *best_lo - *best_lo * kSplitGainCutMargin);
    if (bound_lo > *best_lo) {
      *best_lo = bound_lo;
    }
    if (pruned) {
      return;
    }
  }
  const double current_gain = CUDALeafSplits::GetSplitGains<false, false, double>(
      sl_g, sl_h, sr_g, sr_h, lambda_l1, lambda_l2, path_smooth, max_delta_step,
      lc, rc, parent_output);
  if (current_gain > min_gain_shift) {
    const double gain = current_gain - min_gain_shift;
    if (!(*best_found) || gain > *best_gain) {
      *best_found = true;
      *best_gain = gain;
      *best_threshold = threshold;
      *best_local_grad = acc_grad;
      *best_local_hess = acc_hess;
      *best_local_cnt = acc_cnt;
    }
  }
}

__global__ void __launch_bounds__(64) FindBestSplitsForLevelThreadKernel(
  const int8_t* is_feature_used_bytree,
  const int8_t* const* node_masks,
  const int* node_tasks,
  const bool fp32_hist,
  const int num_tasks,
  const int num_active_slots,
  const SplitFindTask* tasks,
  const int* used_task_indices,
  const CUDAHybridPairDescriptor* pair_descs,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  const double lambda_l1,
  const double lambda_l2,
  const double path_smooth,
  const double max_delta_step,
  CUDASplitInfo* cuda_best_split_info,
  const bool use_desc_counts,
  const CUDADeviceLevelState* dls) {
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain
  if (DeviceLevelBeyondLivePairs(dls, blockIdx.y)) {
    return;
  }
  const unsigned int pair_index = blockIdx.y;
  const bool is_larger = (blockIdx.z == 1);
  const CUDAHybridPairDescriptor* desc = pair_descs + pair_index;
  if (is_larger ? !desc->larger_valid : !desc->smaller_valid) {
    return;
  }
  const CUDALeafSplitsStruct* leaf_splits = is_larger ? desc->larger_struct : desc->smaller_struct;
  const data_size_t num_data = use_desc_counts ?
    (is_larger ? desc->num_data_in_larger_leaf : desc->num_data_in_smaller_leaf) :
    leaf_splits->num_data_in_leaf;
  const double leaf_sum_hessians = leaf_splits->sum_of_hessians;
  if (leaf_splits->leaf_index < 0 || num_data <= min_data_in_leaf ||
      leaf_sum_hessians <= min_sum_hessian_in_leaf) {
    return;
  }
  const double sum_gradients = leaf_splits->sum_of_gradients;
  const double sum_hessians = leaf_sum_hessians + 2 * kEpsilon;
  const double parent_output = leaf_splits->leaf_value;

  __shared__ double s_min_gain_shift;
  __shared__ double s_cnt_factor;
  if (threadIdx.x == 0) {
    const double parent_gain = CUDALeafSplits::GetLeafGain<false, false>(
        sum_gradients, sum_hessians, lambda_l1, lambda_l2, path_smooth,
        max_delta_step, num_data, parent_output);
    s_min_gain_shift = parent_gain + min_gain_to_split;
    s_cnt_factor = num_data / sum_hessians;
  }
  __syncthreads();

  const unsigned int slot_index = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned int task_index;
  if (node_tasks != nullptr) {
    const int* range = node_tasks + 2 * leaf_splits->leaf_index;
    if (static_cast<int>(slot_index) >= range[1]) {
      return;
    }
    task_index = static_cast<unsigned int>(node_tasks[range[0] + static_cast<int>(slot_index)]);
  } else {
    if (static_cast<int>(slot_index) >= num_active_slots) {
      return;
    }
    task_index = used_task_indices == nullptr ?
      slot_index : static_cast<unsigned int>(used_task_indices[slot_index]);
  }
  const SplitFindTask* task = tasks + task_index;
  const unsigned int output_offset = pair_index * (2 * static_cast<unsigned int>(num_tasks)) +
    (is_larger ? task_index + num_tasks : task_index);
  CUDASplitInfo* out = cuda_best_split_info + output_offset;
  const int8_t* is_feature_used = node_masks == nullptr ?
    is_feature_used_bytree : node_masks[leaf_splits->leaf_index];
  if (!is_feature_used[task->inner_feature_index]) {
    out->is_valid = false;
    return;
  }

  const hist_t* feature_hist_ptr = FeatureHistPtr(leaf_splits->hist_in_leaf, task->hist_offset, fp32_hist);
  const bool reverse = task->reverse;
  const bool skip_default = task->skip_default_bin;
  const int default_bin = static_cast<int>(task->default_bin);
  const uint32_t num_bin = task->num_bin;
  const uint32_t mfb_offset = static_cast<uint32_t>(task->mfb_offset);
  const uint32_t fnb = num_bin - mfb_offset;
  const bool na_as_missing = task->na_as_missing;
  const bool na_missing_head = (!reverse && na_as_missing && mfb_offset == 1u);
  const double min_gain_shift = s_min_gain_shift;
  const double cnt_factor = s_cnt_factor;
  const bool can_prune = !(max_delta_step > 0.0) && min_gain_shift >= 0.0;
  float best_lo = (can_prune && min_gain_shift >= 0x1p-40 && min_gain_shift <= 0x1p100) ?
    __double2float_rn(min_gain_shift) : -INFINITY;

  bool best_found = false;
  double best_gain = kMinScore;
  uint32_t best_threshold = 0;
  double best_local_grad = 0.0;
  double best_local_hess = 0.0;
  data_size_t best_local_cnt = 0;

  if (reverse) {
    if (num_bin >= 2u) {
      double acc_grad = 0.0;
      double acc_hess = kEpsilon;
      data_size_t acc_cnt = 0;
      const uint32_t start_pos = na_as_missing ? 1u : 0u;
      const uint32_t end_pos = num_bin - 2u;
      for (uint32_t pos = start_pos; pos <= end_pos; ++pos) {
        const bool skip = skip_default && (static_cast<int>(num_bin - 1u - pos) == default_bin);
        if (!skip && pos < fnb) {
          double g, h;
          ReadHistPairF64(feature_hist_ptr, fnb - 1u - pos, fp32_hist, &g, &h);
          const data_size_t c = static_cast<data_size_t>(CUDARoundInt(h * cnt_factor));
          if (pos == 0u) {
            acc_grad = g;
            acc_hess = h + kEpsilon;
            acc_cnt = c;
          } else {
            acc_grad += g;
            acc_hess += h;
            acc_cnt += c;
          }
        }
        if (!skip) {
          const double sr_g = acc_grad;
          const double sr_h = acc_hess;
          const data_size_t rc = acc_cnt;
          const double sl_g = sum_gradients - sr_g;
          const double sl_h = sum_hessians - sr_h;
          const data_size_t lc = num_data - rc;
          EvalNumericalCandidateF64(
              sl_g, sl_h, sr_g, sr_h, lc, rc, min_data_in_leaf, min_sum_hessian_in_leaf,
              lambda_l1, lambda_l2, path_smooth, max_delta_step, parent_output,
              min_gain_shift, can_prune, num_bin - 2u - pos, acc_grad, acc_hess, acc_cnt,
              &best_lo, &best_found, &best_gain, &best_threshold,
              &best_local_grad, &best_local_hess, &best_local_cnt);
        }
      }
    }
  } else if (na_missing_head) {
    if (num_bin >= 2u) {
      double acc_grad = sum_gradients;
      double acc_hess = sum_hessians - kEpsilon;
      data_size_t cnt_non_default = 0;
      for (uint32_t i = 1u; i < num_bin; ++i) {
        double g, h;
        ReadHistPairF64(feature_hist_ptr, i - 1u, fp32_hist, &g, &h);
        acc_grad -= g;
        acc_hess -= h;
        cnt_non_default += static_cast<data_size_t>(CUDARoundInt(h * cnt_factor));
      }
      data_size_t acc_cnt = num_data - cnt_non_default;
      const uint32_t end_pos = num_bin - 2u;
      for (uint32_t pos = 0u; pos <= end_pos; ++pos) {
        if (pos > 0u) {
          double g, h;
          ReadHistPairF64(feature_hist_ptr, pos - 1u, fp32_hist, &g, &h);
          acc_grad += g;
          acc_hess += h;
          acc_cnt += static_cast<data_size_t>(CUDARoundInt(h * cnt_factor));
        }
        const bool skip = skip_default && (static_cast<int>(pos + mfb_offset) == default_bin);
        if (!skip) {
          const double sl_g = acc_grad;
          const double sl_h = acc_hess;
          const data_size_t lc = acc_cnt;
          const double sr_g = sum_gradients - sl_g;
          const double sr_h = sum_hessians - sl_h;
          const data_size_t rc = num_data - lc;
          EvalNumericalCandidateF64(
              sl_g, sl_h, sr_g, sr_h, lc, rc, min_data_in_leaf, min_sum_hessian_in_leaf,
              lambda_l1, lambda_l2, path_smooth, max_delta_step, parent_output,
              min_gain_shift, can_prune, pos, acc_grad, acc_hess, acc_cnt,
              &best_lo, &best_found, &best_gain, &best_threshold,
              &best_local_grad, &best_local_hess, &best_local_cnt);
        }
      }
    }
  } else {
    if (fnb >= 2u) {
      double acc_grad = 0.0;
      double acc_hess = kEpsilon;
      data_size_t acc_cnt = 0;
      const uint32_t end_pos = fnb - 2u;
      for (uint32_t pos = 0u; pos <= end_pos; ++pos) {
        const bool skip = skip_default && (static_cast<int>(pos + mfb_offset) == default_bin);
        if (!skip) {
          double g, h;
          ReadHistPairF64(feature_hist_ptr, pos, fp32_hist, &g, &h);
          const data_size_t c = static_cast<data_size_t>(CUDARoundInt(h * cnt_factor));
          if (pos == 0u) {
            acc_grad = g;
            acc_hess = h + kEpsilon;
            acc_cnt = c;
          } else {
            acc_grad += g;
            acc_hess += h;
            acc_cnt += c;
          }
          const double sl_g = acc_grad;
          const double sl_h = acc_hess;
          const data_size_t lc = acc_cnt;
          const double sr_g = sum_gradients - sl_g;
          const double sr_h = sum_hessians - sl_h;
          const data_size_t rc = num_data - lc;
          EvalNumericalCandidateF64(
              sl_g, sl_h, sr_g, sr_h, lc, rc, min_data_in_leaf, min_sum_hessian_in_leaf,
              lambda_l1, lambda_l2, path_smooth, max_delta_step, parent_output,
              min_gain_shift, can_prune, pos + mfb_offset, acc_grad, acc_hess, acc_cnt,
              &best_lo, &best_found, &best_gain, &best_threshold,
              &best_local_grad, &best_local_hess, &best_local_cnt);
        }
      }
    }
  }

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
  const double left_output = CUDALeafSplits::CalculateSplittedLeafOutput<false, false>(
      sum_left_gradient, sum_left_hessian, lambda_l1, lambda_l2, path_smooth,
      max_delta_step, left_count, parent_output);
  const double right_output = CUDALeafSplits::CalculateSplittedLeafOutput<false, false>(
      sum_right_gradient, sum_right_hessian, lambda_l1, lambda_l2, path_smooth,
      max_delta_step, right_count, parent_output);
  out->left_sum_gradients = sum_left_gradient;
  out->left_sum_hessians = sum_left_hessian - kEpsilon;
  out->left_count = left_count;
  out->right_sum_gradients = sum_right_gradient;
  out->right_sum_hessians = sum_hessians - sum_left_hessian - kEpsilon;
  out->right_count = right_count;
  out->left_value = left_output;
  out->left_gain = CUDALeafSplits::GetLeafGainGivenOutput<false>(
      sum_left_gradient, sum_left_hessian, lambda_l1, lambda_l2, left_output);
  out->right_value = right_output;
  out->right_gain = CUDALeafSplits::GetLeafGainGivenOutput<false>(
      sum_right_gradient, sum_right_hessian, lambda_l1, lambda_l2, right_output);
}

void CUDABestSplitFinder::LaunchFindBestSplitsForLevelKernel(
  const CUDAHybridPairDescriptor* pair_descs,
  const int num_pairs,
  const bool use_desc_counts) {
  const bool compact_tasks = num_used_tasks_ > 0 && num_used_tasks_ < num_tasks_;
  if (num_used_tasks_ == 0) {
    return;  // no usable feature this tree; the sync masks every lane not-found
  }
  const bool indirect = device_level_state_ != nullptr && device_tree_graph_params_ != nullptr;
  const int num_slots = LevelNodeTaskLists() != nullptr ? LevelNodeGridX() :
                        compact_tasks ? (indirect ? BucketBlockTasks(num_used_tasks_, num_tasks_) : num_used_tasks_) :
                        num_tasks_;
  if (num_slots == 0) {
    return;  // no leaf of the level has a task: the sync writes every leaf not-found
  }
  // non-quantized L1 / path smoothing keep the per-pair search (BatchedLevelRefusal): only the plain variant exists
  CHECK(lambda_l1_ <= 0.0f && !use_smoothing_);
  if (!indirect && FalcataPlan::Get().find_nonquant_thread && !has_categorical_feature_ && !FalcataFP32GainEnabled()) {
    constexpr int kThreadFindBlockSize = WARPSIZE;
    if (nonquant_thread_min_blocks_ < 0) {
      int device = 0;
      CUDASUCCESS_OR_FATAL(cudaGetDevice(&device));
      nonquant_thread_min_blocks_ = std::max(1, FalcataDeviceSMCount(device, kSMSiteFindSplitCap));
    }
    const int x_blocks = (num_slots + kThreadFindBlockSize - 1) / kThreadFindBlockSize;
    const int64_t total_blocks = static_cast<int64_t>(x_blocks) * static_cast<int64_t>(num_pairs) * 2;
    if (total_blocks >= static_cast<int64_t>(nonquant_thread_min_blocks_)) {
      const dim3 thread_grid(x_blocks, num_pairs, 2);
      const int* task_indices = LevelNodeTaskLists() != nullptr ? nullptr :
        nonquant_task_order_used_ ? cuda_nonquant_task_order_.RawDataReadOnly() :
        compact_tasks ? cuda_used_task_indices_.RawDataReadOnly() : nullptr;
      FindBestSplitsForLevelThreadKernel<<<thread_grid, kThreadFindBlockSize, 0, cuda_streams_[0]>>>(
        cuda_is_feature_used_bytree_.RawData(),
        LevelNodeMaskTable(),
        LevelNodeTaskLists(),
        hist_fp32_,
        num_tasks_,
        num_slots,
        cuda_split_find_tasks_.RawData(),
        task_indices,
        pair_descs,
        min_data_in_leaf_,
        min_sum_hessian_in_leaf_,
        min_gain_to_split_,
        lambda_l1_,
        lambda_l2_,
        path_smooth_,
        max_delta_step_,
        cuda_best_split_info_.RawData(),
        use_desc_counts,
        device_level_state_);
      return;
    }
  }
  dim3 grid_dim(num_slots, num_pairs, 2);
  const bool cat_prefix_fast = FalcataPlan::Get().warp_find_mixed_cat;
  #define FindBestSplitsForLevelKernel_ARGS \
      cuda_is_feature_used_bytree_.RawData(), \
      LevelNodeMaskTable(), \
      LevelNodeTaskLists(), \
      hist_fp32_, \
      num_tasks_, \
      cuda_split_find_tasks_.RawData(), \
      compact_tasks ? cuda_used_task_indices_.RawDataReadOnly() : nullptr, \
      cuda_randoms_.RawData(), \
      pair_descs, \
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
      cuda_best_split_info_.RawData(), \
      use_desc_counts, \
      \
      device_level_state_, \
      cat_prefix_fast, \
      indirect ? device_tree_graph_params_ : nullptr
  if (FalcataFP32GainEnabled()) {
    FindBestSplitsForLevelKernel<false, false, false, float>
      <<<grid_dim, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[0]>>>(
        FindBestSplitsForLevelKernel_ARGS);
  } else {
    FindBestSplitsForLevelKernel<false, false, false, double>
      <<<grid_dim, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[0]>>>(
        FindBestSplitsForLevelKernel_ARGS);
  }
  #undef FindBestSplitsForLevelKernel_ARGS
}

#if !defined(__HIP_PLATFORM_AMD__)
// Warp-per-task quantized level finder (cuda_plan key warp_find; fp32 under cuda_precision=fp32 with warp_find_fp32).
// CUDA only: it assumes 32-lane warps.
template <typename GAIN_T = double>
struct WarpFindCandidate {
  GAIN_T sl_g, sl_h, sr_g, sr_h, gain;
  data_size_t lc, rc;
  int64_t slgh, srgh;
};

// One group of G lanes scans one (task, leaf), PPL positions per lane, in two tiers chosen per task by its scan width
// (positions 0 .. num_bin - mfb_offset + shift - 1; the level launch sorts the tasks into them):
//  - few-position tier (G = 4, PPL = 2): a task of at most 8 positions, eight per warp. Lane l's slot i holds
//    position i * 4 + l (strided), so the (at most 4) candidates of a 5-bin task all sit in slot 0 and a warp whose
//    items all fit skips slot 1's work. Each slot's positions are scanned across the group and offset by the
//    earlier slots' totals.
//  - wide tier (G = 32, PPL = 2, 4 or 8: warp_find_mid_ppl's power-of-two slots, else 8): one warp per task, lane l's
//    slots hold positions l * PPL .. l * PPL + PPL - 1 (blocked): a per-lane register scan plus a warp shuffle scan
//    of the lane totals.
// Both are the block kernel's wrapping packed-integer prefixes; the per-threshold unpack, gates and gain are the
// block kernel's expressions. In fp64 (GAIN_T = double), the reference result is the 8-positions-per-lane scan: a
// strict ascending scan per 8-position lane followed by a shuffle reduction through OtherIsBetterWithTieBreak, and
// fp32 bounds prune positions that can neither win nor tie. In fp32 (GAIN_T = float, cuda_precision=fp32 with
// warp_find_fp32), every valid position is evaluated directly in fp32 with zero fp64 survivor rounds, zero shared-
// memory survivor compaction, 32-bit reduction, and fp32 child outputs/gains (avoiding 1/64-rate fp64 divisions).
// SPLIT (cuda_plan key find_split_small, G = 32 only): the task's positions are spread over the four warps of the
// block, this warp's range starting at pos0 (lane l's slots hold positions pos0 + l * PPL ..); the sum of the
// positions before pos0 is the warp's carry-in and the four partial winners are merged through s_merge_bits /
// s_merge_t (4 entries each) after a block barrier, which every warp of the block must reach (the block's warps
// share the task and the leaf, so every earlier return is block-uniform).
template <bool REVERSE, bool B16, typename ACC_T, int PPL, int G, bool SPLIT = false, int S = 4, typename GAIN_T = double>
__device__ __forceinline__ void WarpFindBest(
    const ACC_T* hist, const SplitFindTask* task,
    const GAIN_T lambda_l2, const GAIN_T max_delta_step, const data_size_t min_data_in_leaf,
    const GAIN_T min_sum_hessian_in_leaf, const GAIN_T min_gain_shift,
    const int64_t sum_gradients_hessians, const data_size_t num_data,
    const GAIN_T parent_output, const GAIN_T grad_scale, const GAIN_T hess_scale,
    const bool prune_fp32, const bool select_int, const bool compact, const bool prune_sure, unsigned char* s_compact,
    CUDASplitInfo* out, const uint32_t pos0 = 0,
    std::conditional_t<std::is_same<GAIN_T, float>::value, uint32_t, uint64_t>* s_merge_bits = nullptr,
    uint32_t* s_merge_t = nullptr, float* s_merge_thr = nullptr,
    const hist_t* parent_hist_base = nullptr, const hist_t* smaller_hist_base = nullptr, const int sub_mode = 0) {
  constexpr bool kFP32 = std::is_same<GAIN_T, float>::value;
  using UT = std::make_unsigned_t<ACC_T>;
  constexpr uint32_t kNoThreshold = 0xffffffffu;
  static_assert((G == 32 && PPL >= 2) || (G == 4 && PPL == 2),
                "a warp owns at least 2 positions per lane, a 4-lane group 2");
  static_assert(!SPLIT || (G == 32 && S == 4 && PPL * 32 * S == 256), "a split task runs on the block's 4 warps");
  // the 4-lane groups' positions are strided over the lanes (see above), a warp's are blocked
  constexpr bool STRIDED = G == 4;
  const uint32_t lane = threadIdx.x & static_cast<uint32_t>(G - 1);
  const unsigned int mask = G == 32 ? 0xffffffffu : (((1u << G) - 1u) << ((threadIdx.x & 31u) & ~(G - 1u)));
  // the warp level kernel only runs without L1 and path smoothing (UpdateWarpFindEligibility)
  const GAIN_T lambda_l1 = static_cast<GAIN_T>(0);
  const GAIN_T path_smooth = static_cast<GAIN_T>(0);
  // keep the division in GAIN_T so the fp32 kernel issues zero 1/64-rate fp64 divides; non-divide leaf setup
  // (lambda_l2 + ridge, parent_gain + min_gain_to_split) was computed in double before casting to GAIN_T
  const GAIN_T sum_hessians = static_cast<GAIN_T>(static_cast<uint32_t>(sum_gradients_hessians)) * hess_scale;
  const GAIN_T cnt_factor = static_cast<GAIN_T>(num_data) / sum_hessians;

  const uint32_t fnb = task->num_bin - task->mfb_offset;
  const uint32_t na = static_cast<uint32_t>(task->na_as_missing);
  const uint32_t base = (SPLIT ? pos0 : 0u) + lane * static_cast<uint32_t>(PPL);
  // scan position of the lane's slot i
  auto position = [&](const int i) -> uint32_t {
    return STRIDED ? static_cast<uint32_t>(i) * static_cast<uint32_t>(G) + lane : base + static_cast<uint32_t>(i);
  };
  // Forward scan with a NaN bin AND an unstored most-frequent bin 0 (the block kernel's na_as_missing &&
  // mfb_offset == 1 case): position t holds bin t, read from hist[t - 1] for t >= 1, and bin 0 is synthesised
  // from the leaf total below.
  const uint32_t shift = (!REVERSE && task->na_as_missing && task->mfb_offset == 1) ? 1u : 0u;
  // Zero-as-missing (skip_default_bin): position of the default bin to exclude from both the prefix sum and
  // candidate evaluation, matching FindBestSplitsDiscretizedForLeafKernelInner bit-for-bit.
  const uint32_t skip_t = !task->skip_default_bin ? kNoThreshold :
    REVERSE ? (task->default_bin < task->num_bin ? task->num_bin - 1u - task->default_bin : kNoThreshold) :
              (task->default_bin >= task->mfb_offset ? task->default_bin - task->mfb_offset : kNoThreshold);

  // cuda_plan key final_level_sub_in_find: when subtract_on_fly is active on the larger child, read parent_hist and
  // smaller_hist and compute parent - smaller directly in registers (matching SubtractHistogramDiscretizedInner
  // bit-for-bit across all 4 bit-width combinations). sub_mode is warp-uniform (kept runtime rather than templated
  // to avoid doubling the ~1.5 MB warp kernel cubin and paying ~20 ms extra CUDA module load time): 0 = direct read,
  // 1 = same-width parent - smaller, 2 = 64-bit parent minus unpacked 16-bit smaller (packed to 16-bit if B16).
  const ACC_T* sub_same = nullptr;
  const int64_t* parent64 = nullptr;
  const int32_t* smaller32 = nullptr;
  if (sub_mode == 1) {
    sub_same = reinterpret_cast<const ACC_T*>(smaller_hist_base) + task->hist_offset;
  } else if (sub_mode == 2) {
    parent64 = reinterpret_cast<const int64_t*>(parent_hist_base) + task->hist_offset;
    smaller32 = reinterpret_cast<const int32_t*>(smaller_hist_base) + task->hist_offset;
  }
  auto load_bin = [&](const uint32_t idx) -> UT {
    if (sub_mode == 0) {
      return static_cast<UT>(hist[idx]);
    }
    if (sub_mode == 1) {
      return static_cast<UT>(hist[idx]) - static_cast<UT>(sub_same[idx]);
    }
    const int64_t p = parent64[idx];
    const int32_t s32 = smaller32[idx];
    const int64_t s64 = static_cast<int64_t>(
        (static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(s32 >> 16))) << 32) |
        static_cast<uint64_t>(s32 & 0x0000ffff));
    const int64_t diff = p - s64;
    if (B16) {
      return static_cast<UT>(
          (static_cast<uint32_t>(static_cast<uint16_t>(diff >> 32)) << 16) |
          static_cast<uint32_t>(static_cast<uint16_t>(diff)));
    }
    return static_cast<UT>(diff);
  };

  UT v[PPL];
#pragma unroll
  for (int i = 0; i < PPL; ++i) {
    const uint32_t t = position(i);
    UT x = 0;
    if (t != skip_t && (REVERSE ? (t >= na && t < fnb) : (t >= shift && t - shift < fnb))) {
      x = load_bin(REVERSE ? (fnb - 1 - t) : (t - shift));
    }
    v[i] = x;
  }
  UT excl = 0;
  UT total = 0;  // sum of every position of the group
  if (SPLIT) {
    // the sum of the positions before this warp's range (its carry-in) and of every position of the task (bin 0 of
    // the shifted forward scan): wrapping integer sums, the same whatever the order
    UT carry = 0;
    UT all = 0;
    for (uint32_t t = lane; t < fnb + shift; t += 32u) {
      UT x = 0;
      if (t != skip_t && (REVERSE ? (t >= na && t < fnb) : (t >= shift && t - shift < fnb))) {
        x = load_bin(REVERSE ? (fnb - 1 - t) : (t - shift));
      }
      if (t < pos0) carry += x;
      all += x;
    }
#pragma unroll
    for (uint32_t off = 16; off > 0; off >>= 1) {
      carry += __shfl_xor_sync(mask, carry, off);
      all += __shfl_xor_sync(mask, all, off);
    }
    excl = carry;
    total = all;
  }
  if (STRIDED) {
    // slot i: inclusive scan of positions i * G .. i * G + G - 1 across the group, plus every earlier slot's total
#pragma unroll
    for (int i = 0; i < PPL; ++i) {
      UT incl_i = v[i];
#pragma unroll
      for (uint32_t d = 1; d < static_cast<uint32_t>(G); d <<= 1) {
        const UT y = __shfl_up_sync(mask, incl_i, d, G);
        if (lane >= d) incl_i += y;
      }
      v[i] = total + incl_i;
      total += __shfl_sync(mask, incl_i, G - 1, G);
    }
  } else {
    UT run = 0;
#pragma unroll
    for (int i = 0; i < PPL; ++i) {
      run += v[i];
      v[i] = run;
    }
    UT incl = run;
#pragma unroll
    for (uint32_t d = 1; d < static_cast<uint32_t>(G); d <<= 1) {
      const UT y = __shfl_up_sync(mask, incl, d, G);
      if (lane >= d) incl += y;
    }
    excl += incl - run;
    if (shift != 0 && !SPLIT) total = __shfl_sync(mask, incl, G - 1, G);
  }
  if (shift != 0) {
    // bin 0 = leaf total - sum of the stored bins, through the block kernel's packed conversions; it sits at
    // position 0, so it adds to every prefix
    const ACC_T sum_non_default = static_cast<ACC_T>(total);
    const int64_t non_default_packed = B16 ?
      ((static_cast<int64_t>(static_cast<int16_t>(sum_non_default >> 16)) << 32) |
       static_cast<int64_t>(sum_non_default & 0x0000ffff)) :
      static_cast<int64_t>(sum_non_default);
    const int64_t default_bin_packed = sum_gradients_hessians - non_default_packed;
    const ACC_T bin0 = B16 ?
      static_cast<ACC_T>(static_cast<int32_t>(
        (static_cast<uint32_t>(static_cast<int32_t>(default_bin_packed >> 32)) << 16) |
        (static_cast<uint32_t>(default_bin_packed) & 0x0000ffffu))) :
      static_cast<ACC_T>(default_bin_packed);
    excl += static_cast<UT>(bin0);
  }

  // the block kernel's unpack and validity gates for one threshold
  auto prep = [&](UT accu, WarpFindCandidate<GAIN_T>& o) -> bool {
    const ACC_T acc = static_cast<ACC_T>(accu);
    const int64_t packed = B16 ?
      ((static_cast<int64_t>(static_cast<int16_t>(acc >> 16)) << 32) | static_cast<int64_t>(acc & 0x0000ffff)) :
      static_cast<int64_t>(acc);
    if (REVERSE) {
      o.srgh = packed;
      o.sr_g = static_cast<GAIN_T>(static_cast<int32_t>((o.srgh & 0xffffffff00000000) >> 32)) * grad_scale;
      o.sr_h = static_cast<GAIN_T>(static_cast<int32_t>(o.srgh & 0x00000000ffffffff)) * hess_scale;
      o.rc = static_cast<data_size_t>(CUDARoundInt(o.sr_h * cnt_factor));
      o.slgh = sum_gradients_hessians - o.srgh;
      o.sl_g = static_cast<GAIN_T>(static_cast<int32_t>((o.slgh & 0xffffffff00000000) >> 32)) * grad_scale;
      o.sl_h = static_cast<GAIN_T>(static_cast<int32_t>(o.slgh & 0x00000000ffffffff)) * hess_scale;
      o.lc = num_data - o.rc;
    } else {
      o.slgh = packed;
      o.sl_g = static_cast<GAIN_T>(static_cast<int32_t>((o.slgh & 0xffffffff00000000) >> 32)) * grad_scale;
      o.sl_h = static_cast<GAIN_T>(static_cast<int32_t>(o.slgh & 0x00000000ffffffff)) * hess_scale;
      o.lc = static_cast<data_size_t>(CUDARoundInt(o.sl_h * cnt_factor));
      o.srgh = sum_gradients_hessians - o.slgh;
      o.sr_g = static_cast<GAIN_T>(static_cast<int32_t>((o.srgh & 0xffffffff00000000) >> 32)) * grad_scale;
      o.sr_h = static_cast<GAIN_T>(static_cast<int32_t>(o.srgh & 0x00000000ffffffff)) * hess_scale;
      o.rc = num_data - o.lc;
    }
    return o.sl_h >= min_sum_hessian_in_leaf && o.lc >= min_data_in_leaf &&
           o.sr_h >= min_sum_hessian_in_leaf && o.rc >= min_data_in_leaf;
  };

  GAIN_T best_gain = static_cast<GAIN_T>(kMinScore);
  uint32_t best_t = kNoThreshold;
  WarpFindCandidate<GAIN_T> best{};
  // the gain of one valid candidate at position t; a lane's candidates arrive in ascending position order, so
  // the strict > keeps the lowest position among equal gains
  auto consider = [&](const WarpFindCandidate<GAIN_T>& o, const uint32_t t) {
    const GAIN_T current_gain = CUDALeafSplits::GetSplitGains<false, false, GAIN_T>(
        o.sl_g, o.sl_h + kEpsilon, o.sr_g, o.sr_h + kEpsilon, lambda_l1,
        lambda_l2, path_smooth, max_delta_step, o.lc, o.rc, parent_output);
    if (current_gain > min_gain_shift && (best_t == kNoThreshold || current_gain - min_gain_shift > best_gain)) {
      best_gain = current_gain - min_gain_shift;
      best_t = t;
      best = o;
    }
  };

  uint32_t local_best_t = kNoThreshold;
  bool compacted = false;

  if constexpr (kFP32) {
    // Direct all-FP32 split gain evaluation: zero FP64 survivor rounds, zero shared-memory survivor compaction,
    // and zero prune barrier in SPLIT.
    uint32_t vmask = 0;
#pragma unroll
    for (int i = 0; i < PPL; ++i) {
      const uint32_t t = position(i);
      // (t != skip_t: zero_as_missing's default-bin position is no threshold, as in the fp64 mask below)
      const bool candidate = (t != skip_t) &&
        (REVERSE ? (t >= na && t <= task->num_bin - 2) : (t + 2 <= fnb + shift));
      if (candidate) vmask |= (1u << i);
    }
    if constexpr (!STRIDED) {
      // Exact dominance within a lane: an empty bin repeats the previous position's prefix and loses the tie.
      const uint32_t cand_mask = vmask;
#pragma unroll
      for (int i = 1; i < PPL; ++i) {
        if (((cand_mask >> (i - 1)) & 1u) && v[i] == v[i - 1]) vmask &= ~(1u << i);
      }
    }
    if (max_delta_step <= 0.0f) {
      // Closed-form fast path (hoists max_delta_step check once outside the unrolled bin loop)
#pragma unroll
      for (int i = 0; i < PPL; ++i) {
        if ((vmask >> i) & 1u) {
          WarpFindCandidate<float> o;
          if (prep(v[i] + excl, o)) {
            const float current_gain =
              SplitGainMath::LeafGain<false, false, false, float>(
                  o.sl_g, o.sl_h + kEpsilon, 0.0f, lambda_l2, 0.0f, 0.0f, o.lc, 0.0f) +
              SplitGainMath::LeafGain<false, false, false, float>(
                  o.sr_g, o.sr_h + kEpsilon, 0.0f, lambda_l2, 0.0f, 0.0f, o.rc, 0.0f);
            if (current_gain > min_gain_shift &&
                (best_t == kNoThreshold || current_gain - min_gain_shift > best_gain)) {
              best_gain = current_gain - min_gain_shift;
              best_t = position(i);
              best = o;
            }
          }
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < PPL; ++i) {
        if ((vmask >> i) & 1u) {
          WarpFindCandidate<float> o;
          if (prep(v[i] + excl, o)) consider(o, position(i));
        }
      }
    }
    local_best_t = best_t;
    // Direct 32-bit uint32 warp reduction: every valid best_gain = current_gain - min_gain_shift with
    // current_gain > min_gain_shift is non-negative and non-NaN, so its IEEE-754 uint32 bit pattern orders
    // identically to float. Exact (gain desc, lowest position asc) is a strict total order across tiers and SPLIT.
    uint32_t best_bits = __float_as_uint(best_gain);
#pragma unroll
    for (uint32_t off = G / 2; off > 0; off >>= 1) {
      const uint32_t other_t = __shfl_xor_sync(mask, best_t, off);
      const uint32_t other_bits = __shfl_xor_sync(mask, best_bits, off);
      if (other_t != kNoThreshold &&
          (best_t == kNoThreshold || (other_bits > best_bits || (other_bits == best_bits && other_t < best_t)))) {
        best_bits = other_bits;
        best_t = other_t;
      }
    }
    best_gain = __uint_as_float(best_bits);
    if constexpr (SPLIT) {
      const uint32_t sub = (threadIdx.x >> 5) & 3u;
      if (lane == 0) {
        s_merge_bits[sub] = best_bits;
        s_merge_t[sub] = best_t;
      }
      __syncthreads();
      uint32_t m_t = kNoThreshold;
      uint32_t m_bits = 0;
      uint32_t m_sub = 0;
      const uint32_t group = sub & ~static_cast<uint32_t>(S - 1);
#pragma unroll
      for (uint32_t w = group; w < group + static_cast<uint32_t>(S); ++w) {
        const uint32_t o_t = s_merge_t[w];
        const uint32_t o_bits = s_merge_bits[w];
        const bool better = o_t != kNoThreshold &&
          (m_t == kNoThreshold || (o_bits > m_bits || (o_bits == m_bits && o_t < m_t)));
        if (better) {
          m_t = o_t;
          m_bits = o_bits;
          m_sub = w;
        }
      }
      if (m_t == kNoThreshold) {
        if (sub == group && lane == 0) out->is_valid = false;
        return;
      }
      if (sub != m_sub) return;
    } else if (best_t == kNoThreshold) {
      if (lane == 0) out->is_valid = false;
      return;
    }
  } else {
  // Pruning (both uncapped g^2/(h+eps+l2) and max_delta_step-capped
  // 2*M*|g| - M^2*(h+eps+l2) when |g| > M*(h+eps+l2)): an fp32 estimate widened
  // by 2e-4 relative plus 1e-30 absolute bounds each candidate. The piecewise
  // gain is C^1-continuous at |g| = M*d and satisfies 2*M*|g| - M^2*d >= M*|g|
  // whenever |g| > M*d, so cancellation in the subtraction is bounded by 2x
  // and rounding error stays well under 1e-6 relative (<< kRel = 2e-4).
  // A candidate is skipped only when its upper bound is below another valid
  // candidate's lower bound or below the min-gain cutoff, so it can neither
  // win nor tie. Candidates whose intermediates risk fp32 underflow/overflow
  // are never pruned and set no lower bound.
  const bool has_cap = max_delta_step > 0.0;
  const float m_f = has_cap ? __double2float_rn(max_delta_step) : 0.0f;
  const bool prune = lambda_l2 >= 0.0 && (!has_cap || (m_f >= 0x1p-40f && m_f <= 0x1p40f));
  auto warp_leaf_gain_f32 = [has_cap, m_f](const float g, const float d, bool* ok) -> float {
    if (has_cap) {
      const float ag = fabsf(g);
      if (ag < 0x1p-40f || ag > 0x1p40f || d < 0x1p-40f || d > 0x1p40f) {
        *ok = false;
        return 0.0f;
      }
      const float md = __fmul_rn(m_f, d);
      if (ag > md) {
        return __fsub_rn(__fmul_rn(2.0f, __fmul_rn(m_f, ag)), __fmul_rn(m_f, md));
      }
      return __fdiv_rn(__fmul_rn(g, g), d);
    }
    const float g2 = g * g;
    if (g2 < FLT_MIN) {
      *ok = false;
      return 0.0f;
    }
    return g2 / d;
  };
  constexpr float kRel = 2.0e-4f;
  constexpr float kAbs = 1.0e-30f;
  float up[PPL];
  // STRIDED: the prune's unpack of each slot, reused by the gain loop (prep is a pure function of the prefix)
  WarpFindCandidate<GAIN_T> pre[STRIDED ? PPL : 1];  // NOLINT(runtime/arrays): a compile-time size
  uint32_t vmask = 0;
#pragma unroll
  for (int i = 0; i < PPL; ++i) {
    const uint32_t t = position(i);
    const bool candidate = (t != skip_t) &&
      (REVERSE ? (t >= na && t <= task->num_bin - 2) : (t + 2 <= fnb + shift));
    if (candidate) vmask |= (1u << i);
    up[i] = INFINITY;
  }
  if (prune) {
    const float l2e = static_cast<float>(lambda_l2 + kEpsilon);
    const float mg = static_cast<float>(min_gain_shift);
    float threshold = mg - fabsf(mg) * kRel - kAbs;
    // (float)hess_scale normal and |int32| * it finite in fp32, so every fp32 hessian below is within a few 1e-7
    // relative of prep's (a too-small or too-large scale keeps the exact per-position prune below)
    const float hs_f32 = static_cast<float>(hess_scale);
    if (G == 32 && prune_fp32 && min_sum_hessian_in_leaf > 0.0 && hs_f32 >= FLT_MIN &&
        hs_f32 <= FLT_MAX / 4.3e9f) {
      // cuda_plan key find_prune_fp32: the bounds from the int32 halves in fp32 (the int->float converts and the
      // product round three times instead of once: a few 1e-7 relative, far inside kRel; a valid side's hessian
      // is >= min_sum_hessian_in_leaf > 0, so both denominators are positive and the terms do not cancel). A
      // position failing the exact gates keeps its bound here and is rejected by the gain loop's exact prep; the
      // lower bound must come from a valid position, so each lane offers one: the largest lower bound among its
      // positions passing approximate gates (a choice only), verified with the exact prep.
      const float gs_f = static_cast<float>(grad_scale);
      const float hs_f = hs_f32;
      const float cf_f = static_cast<float>(cnt_factor);
      const float msh_f = static_cast<float>(min_sum_hessian_in_leaf);
      const float md_f = static_cast<float>(min_data_in_leaf) - 0.5f;
      // Exact-safe screen: a position whose fp32 sums miss a gate by more than 1e-5 relative (the fp32 values are
      // within ~3e-7 relative of prep's fp64 ones when every factor is a positive normal float) fails prep's gate
      // too, and leaves vmask here instead of costing the gain loop an exact prep. The gates are
      // sl_h, sr_h >= min_sum_hessian_in_leaf and, with x = (rounded side's hessian) * cnt_factor and that side's
      // count (int)(x + 0.5): x >= min_data - 0.5 and x < num_data - min_data + 0.5 (the other side's count is
      // num_data minus it); both count bounds are positive where the screen is on, so the margins point inward.
      const bool screen = msh_f >= 1.0e-30f;  // hess_scale > 0: (float) of it >= FLT_MIN above
      const float scr_h = msh_f * (1.0f - 1.0e-5f);
      const bool screen_cnt = screen && min_data_in_leaf >= 1 && num_data - min_data_in_leaf >= min_data_in_leaf &&
                              cf_f >= FLT_MIN && cf_f <= FLT_MAX;
      const float scr_lo = md_f * (1.0f - 1.0e-5f);
      const float scr_hi = (static_cast<float>(num_data - min_data_in_leaf) + 0.5f) * (1.0f + 1.0e-5f);
      // cuda_plan key find_prune_sure: every position whose fp32 sums pass prep's gates with a margin sets a lower
      // bound, so the prune issues no fp64 at all (instead of one verifying prep per lane). The fp32 hessians and
      // the rounded side's x are within 2^-22 relative of prep's doubles (one rounding per convert and product,
      // the scales score_t-exact in float, every factor a positive normal float or x's error absolute and tiny),
      // so 2^-20 relative (plus 2^-8 absolute on the counts, covering the float constants' own rounding) on each
      // compare makes the decision sure: x >= m - 0.5 + d gives (int)(x + 0.5) >= m, x < K + 0.5 - d gives
      // (int)(x + 0.5) <= K with K = num_data - min_data_in_leaf (the other side's count >= m), and the hessians
      // clear min_sum_hessian_in_leaf; m and K + 1 are exact doubles and fl is monotone. A position that is not
      // sure keeps its upper bound and sets none; the gain loop's exact prep decides it.
      constexpr float kGateRel = 9.5367431640625e-7f;  // 2^-20
      constexpr float kGateAbs = 0.00390625f;           // 2^-8
      const int64_t k64 = static_cast<int64_t>(num_data) - static_cast<int64_t>(min_data_in_leaf);
      // msh_f must be a normal float too: below FLT_MIN it is subnormal or 0 and sure_h no longer bounds
      // min_sum_hessian_in_leaf with the margin (config.cpp's min_data_in_leaf >= 1 rule for a tiny
      // min_sum_hessian_in_leaf made that case safe through the count gate; this keeps the proof local).
      const bool sure = prune_sure && k64 >= 0 && cf_f >= FLT_MIN && cf_f <= FLT_MAX && msh_f >= FLT_MIN;
      const float sure_h = msh_f + msh_f * kGateRel;
      const float sure_c_lo = md_f + fabsf(md_f) * kGateRel + kGateAbs;
      const float k_half = static_cast<float>(k64) + 0.5f;
      const float sure_c_hi = k_half - fabsf(k_half) * kGateRel - kGateAbs;
      // Exact dominance: a position whose prefix equals the previous position's (an empty bin) has the same sums,
      // gates and gain, and loses the exact (gain, then lower position) order to it whenever that position is a
      // candidate too (a pruned one implies this one's identical bound is pruned as well).
      const uint32_t cand_mask = vmask;
#pragma unroll
      for (int i = 1; i < PPL; ++i) {
        if (((cand_mask >> (i - 1)) & 1u) && v[i] == v[i - 1]) vmask &= ~(1u << i);
      }
      float lane_lo = -INFINITY;
      UT lane_v = 0;
#pragma unroll
      for (int i = 0; i < PPL; ++i) {
        if ((vmask >> i) & 1u) {
          // prep's packed sums, left = prefix (forward) or leaf total - prefix (reverse)
          const ACC_T acc = static_cast<ACC_T>(v[i] + excl);
          const int64_t packed = B16 ?
            ((static_cast<int64_t>(static_cast<int16_t>(acc >> 16)) << 32) | static_cast<int64_t>(acc & 0x0000ffff)) :
            static_cast<int64_t>(acc);
          const int64_t other = sum_gradients_hessians - packed;
          const int64_t left = REVERSE ? other : packed;
          const int64_t right = REVERSE ? packed : other;
          const float gl = static_cast<float>(static_cast<int32_t>(left >> 32)) * gs_f;
          const float hl = static_cast<float>(static_cast<int32_t>(left & 0x00000000ffffffff)) * hs_f;
          const float gr = static_cast<float>(static_cast<int32_t>(right >> 32)) * gs_f;
          const float hr = static_cast<float>(static_cast<int32_t>(right & 0x00000000ffffffff)) * hs_f;
          const float xc = (REVERSE ? hr : hl) * cf_f;
          if ((screen && (hl < scr_h || hr < scr_h)) || (screen_cnt && (xc < scr_lo || xc > scr_hi))) {
            vmask &= ~(1u << i);
            continue;
          }
          bool ok_l = true, ok_r = true;
          const float al = warp_leaf_gain_f32(gl, hl + l2e, &ok_l);
          const float ar = warp_leaf_gain_f32(gr, hr + l2e, &ok_r);
          if (!ok_l || !ok_r) continue;  // underflow/range guard: keep, set no lower bound
          const float a = al + ar;
          up[i] = a * (1.0f + kRel) + kAbs;
          const float lo = a * (1.0f - kRel) - kAbs;
          if (sure) {
            const float x_m = fabsf(xc) * kGateRel;
            if (lo < 1.0e30f && hl - fabsf(hl) * kGateRel >= sure_h && hr - fabsf(hr) * kGateRel >= sure_h &&
                xc - x_m >= sure_c_lo && xc + x_m < sure_c_hi) {
              threshold = fmaxf(threshold, lo);
            }
          } else if (lo < 1.0e30f && lo > lane_lo && hl >= msh_f && hr >= msh_f && hl * cf_f >= md_f &&
                     hr * cf_f >= md_f) {
            lane_lo = lo;
            lane_v = v[i];
          }
        }
      }
      if (lane_lo > threshold) {
        WarpFindCandidate<GAIN_T> o;
        if (prep(lane_v + excl, o)) threshold = lane_lo;
      }
    } else {
#pragma unroll
    for (int i = 0; i < PPL; ++i) {
      if ((vmask >> i) & 1u) {
        WarpFindCandidate<GAIN_T> o_local;
        WarpFindCandidate<GAIN_T>& o = STRIDED ? pre[STRIDED ? i : 0] : o_local;
        if (!prep(v[i] + excl, o)) {
          vmask &= ~(1u << i);
          continue;
        }
        const float gl = static_cast<float>(o.sl_g);
        const float gr = static_cast<float>(o.sr_g);
        bool ok_l = true, ok_r = true;
        const float al = warp_leaf_gain_f32(gl, static_cast<float>(o.sl_h) + l2e, &ok_l);
        const float ar = warp_leaf_gain_f32(gr, static_cast<float>(o.sr_h) + l2e, &ok_r);
        if (!ok_l || !ok_r) continue;  // underflow/range guard: keep, set no lower bound
        const float a = al + ar;
        up[i] = a * (1.0f + kRel) + kAbs;
        const float lo = a * (1.0f - kRel) - kAbs;
        if (lo < 1.0e30f) threshold = fmaxf(threshold, lo);
      }
    }
    }
#pragma unroll
    for (uint32_t off = G / 2; off > 0; off >>= 1) {
      threshold = fmaxf(threshold, __shfl_xor_sync(mask, threshold, off));
    }
    if (SPLIT) {
      // the task's prune bound is the largest valid lower bound over ALL its positions, as on one warp: a warp
      // pruning against its own range alone keeps every position near its local best, up to S times the
      // survivors' fp64 rounds (a block barrier: every warp of the block runs this branch, prune is task-uniform)
      const uint32_t sub = (threadIdx.x >> 5) & 3u;
      if (lane == 0) s_merge_thr[sub] = threshold;
      __syncthreads();
      const uint32_t group = sub & ~static_cast<uint32_t>(S - 1);
#pragma unroll
      for (uint32_t w = 0; w < static_cast<uint32_t>(S); ++w) {
        threshold = fmaxf(threshold, s_merge_thr[group + w]);
      }
    }
#pragma unroll
    for (int i = 0; i < PPL; ++i) {
      if (up[i] < threshold) vmask &= ~(1u << i);
    }
  }

  // slot i's prefix for a runtime i (the survivor walks below): a select over the unrolled slots
  auto value_at = [&](const int i) -> UT {
    UT val = v[0];
#pragma unroll
    for (int j = 1; j < PPL; ++j) {
      if (i == j) val = v[j];
    }
    return val;
  };
  // find_compact_survivors: the lane that processed best_t is found by ballot (any lane may hold any position)
  compacted = G == 32 && prune_fp32 && compact;
  if (compacted) {
    // cuda_plan key find_compact_survivors: the warp's survivors in one list, in ascending position order (lane
    // by lane, each lane's slots ascending), and round r hands survivor r * 32 + lane to each lane: a lane's
    // positions still arrive in ascending order, so the strict > below keeps the lowest position among equal
    // gains within a lane, and the cross-lane reduction's exact (gain, then lowest position) first maximum does
    // not depend on which lane computed which position (for finite gradients every gain is finite: |g| <= 2^31 *
    // grad_scale with a finite float scale, and the denominator is at least kEpsilon, so no +inf reaches the
    // reduction's inf rule; see the reduction below)
    UT* s_val = reinterpret_cast<UT*>(s_compact);
    uint8_t* s_pos = reinterpret_cast<uint8_t*>(s_val + 32 * PPL);
    const int cnt = __popc(vmask);
    int incl = cnt;
#pragma unroll
    for (uint32_t d = 1; d < 32u; d <<= 1) {
      const int y = __shfl_up_sync(mask, incl, d);
      if (lane >= d) incl += y;
    }
    const int total = __shfl_sync(mask, incl, 31);
    int w = incl - cnt;
    uint32_t rem = vmask;
    while (rem != 0u) {
      const int i = __ffs(rem) - 1;
      rem &= rem - 1u;
      s_val[w] = value_at(i) + excl;  // the owner lane's prefix: the consuming lane adds nothing
      s_pos[w] = static_cast<uint8_t>(base + static_cast<uint32_t>(i));  // positions < 256
      ++w;
    }
    __syncwarp(mask);
    for (int r = 0; r < total; r += 32) {
      const int idx = r + static_cast<int>(lane);
      if (idx < total) {
        const UT val = s_val[idx];
        const uint32_t t = s_pos[idx];
        WarpFindCandidate<GAIN_T> o;
        if (prep(val, o)) consider(o, t);
      }
    }
  } else if (G == 32 && prune_fp32) {
    // find_prune_fp32: the lane's surviving positions in ascending order as a work list, so the warp runs as many
    // exact prep + gain rounds as its busiest lane has survivors instead of one per slot any lane holds
    uint32_t rem = vmask;
    while (rem != 0u) {
      const int i = __ffs(rem) - 1;
      rem &= rem - 1u;
      WarpFindCandidate<GAIN_T> o;
      if (prep(value_at(i) + excl, o)) consider(o, base + static_cast<uint32_t>(i));
    }
  } else {
#pragma unroll
  for (int i = 0; i < PPL; ++i) {
    if ((vmask >> i) & 1u) {
      WarpFindCandidate<GAIN_T> o;
      if (STRIDED && prune) {
        o = pre[STRIDED ? i : 0];  // passed prep in the prune (a failing slot left vmask there)
      } else if (!prep(v[i] + excl, o)) {
        continue;
      }
      consider(o, position(i));
    }
  }
  }
  local_best_t = best_t;
  // Cross-lane selection over the group's lanes (offsets G/2 .. 1). A 4-lane group's positions are one 8-position
  // lane of the reference scan: the exact first maximum of (gain, then lower position). A warp's lanes are the
  // reference's 8-position lanes, compared through OtherIsBetterWithTieBreak in the same pairing order. In integer
  // compares (the 4-lane groups always, the warp with cuda_plan key find_select_int): a lane holding a threshold has
  // best_gain = current_gain - min_gain_shift with current_gain > min_gain_shift, so best_gain > 0 and not NaN
  // (x > y gives x - y > 0 with gradual underflow; +inf only from overflow), and positive doubles order and compare
  // equal exactly as their bit patterns do as unsigned integers; lanes without one are excluded by kNoThreshold.
  // OtherIsBetterWithTieBreak's tolerance is fmax(|a|, |b|) * 0, NaN when either gain is +inf, which makes it
  // return false: kept as the kInfBits test on the warp.
  // For finite gradients no gain that reaches this reduction is +inf (or NaN), so that rule never decides, and the
  // result is the same whatever the lane grouping (PPL, 4-lane groups or a warp): every gradient sum is an int32 times
  // grad_scale, a finite float (the discretizer derives it from the max |gradient|; an objective that returns an inf
  // gradient makes it inf, and the gains inf or NaN, a garbage model on every build), so |g| <= 2^31 * FLT_MAX, about
  // 7.3e47, and g^2 about 5.3e95; consider() only sees positions that
  // passed prep, whose hessian sums are >= min_sum_hessian_in_leaf >= 0 (config: check >= 0, as lambda_l2 >= 0), so
  // each denominator (h + kEpsilon + lambda_l2) is >= kEpsilon = 1e-15 and each side's term is at most about 5.3e110
  // (with max_delta_step the output is clamped only where |g| / (h + l2) exceeds it, which keeps the term below the
  // same bound), far below DBL_MAX. A +inf gain would need a negative hessian floor, which the config rejects.
  const bool int_keys = STRIDED || select_int;
  constexpr uint64_t kInfBits = 0x7ff0000000000000ull;
  uint64_t best_bits = static_cast<uint64_t>(__double_as_longlong(best_gain));
#pragma unroll
  for (uint32_t off = G / 2; off > 0; off >>= 1) {
    const uint32_t other_t = __shfl_xor_sync(mask, best_t, off);
    if (int_keys) {
      const uint64_t other_bits = __shfl_xor_sync(mask, best_bits, off);
      if (other_t != kNoThreshold &&
          (best_t == kNoThreshold || ((G < 32 || (other_bits != kInfBits && best_bits != kInfBits)) &&
                                      (other_bits > best_bits || (other_bits == best_bits && other_t < best_t))))) {
        best_bits = other_bits;
        best_t = other_t;
      }
    } else {
      const double other_gain = __shfl_xor_sync(mask, best_gain, off);
      if (other_t != kNoThreshold &&
          (best_t == kNoThreshold || OtherIsBetterWithTieBreak<double>(other_gain, best_gain, other_t, best_t))) {
        best_gain = other_gain;
        best_t = other_t;
      }
    }
  }
  if (int_keys) best_gain = __longlong_as_double(static_cast<long long>(best_bits));  // NOLINT(runtime/int)
  if (SPLIT) {
    // cuda_plan key find_split_small: the block's four partial winners, merged in warp order with the reduction's
    // predicate (a strict total order on (gain, then lowest position) for finite gains, so the unique maximum
    // whatever the grouping); the warp holding it writes the record below, the others are done
    const uint32_t sub = (threadIdx.x >> 5) & 3u;
    if (lane == 0) {
      s_merge_bits[sub] = static_cast<uint64_t>(__double_as_longlong(best_gain));
      s_merge_t[sub] = best_t;
    }
    __syncthreads();
    uint32_t m_t = kNoThreshold;
    uint64_t m_bits = 0;
    uint32_t m_sub = 0;
    const uint32_t group = sub & ~static_cast<uint32_t>(S - 1);  // the task's S warps
#pragma unroll
    for (uint32_t w = group; w < group + static_cast<uint32_t>(S); ++w) {
      const uint32_t o_t = s_merge_t[w];
      const uint64_t o_bits = s_merge_bits[w];
      bool better;
      if (int_keys) {
        better = o_t != kNoThreshold &&
          (m_t == kNoThreshold || ((o_bits != kInfBits && m_bits != kInfBits) &&
                                   (o_bits > m_bits || (o_bits == m_bits && o_t < m_t))));
      } else {
        better = o_t != kNoThreshold &&
          (m_t == kNoThreshold ||
           OtherIsBetterWithTieBreak<double>(__longlong_as_double(static_cast<long long>(o_bits)),  // NOLINT(runtime/int)
                                             __longlong_as_double(static_cast<long long>(m_bits)),  // NOLINT(runtime/int)
                                             o_t, m_t));
      }
      if (better) {
        m_t = o_t;
        m_bits = o_bits;
        m_sub = w;
      }
    }
    if (m_t == kNoThreshold) {
      if (sub == group && lane == 0) out->is_valid = false;
      return;
    }
    if (sub != m_sub) return;
  } else if (best_t == kNoThreshold) {
    if (lane == 0) out->is_valid = false;
    return;
  }
  }  // if constexpr (kFP32) ... else
  // The output record: the winner lane (the one holding best_t's slot: position % G strided, position / PPL
  // blocked, or the compaction's ballot) computes the left child's output and leaf gain and its partner lane
  // winner ^ 1 (G even, so in the group) the right child's from the winner's candidate values: the same expressions
  // on the same inputs, issued once for both children instead of one after the other in one lane.
  const uint32_t winner = STRIDED ? best_t % static_cast<uint32_t>(G) :
    (!kFP32 && compacted) ? static_cast<uint32_t>(__ffs(__ballot_sync(mask, local_best_t == best_t)) - 1) :
    (best_t - (SPLIT ? pos0 : 0u)) / static_cast<uint32_t>(PPL);
  const GAIN_T right_g = __shfl_sync(mask, best.sr_g, winner, G);
  const GAIN_T right_h = __shfl_sync(mask, best.sr_h, winner, G);
  const data_size_t right_c = __shfl_sync(mask, best.rc, winner, G);
  const bool is_winner = lane == winner;
  if (is_winner || lane == (winner ^ 1u)) {
    // compute child output/gain in GAIN_T so the fp32 kernel avoids 1/64-rate fp64 divisions
    const GAIN_T child_g = is_winner ? best.sl_g : right_g;
    const GAIN_T child_h = is_winner ? best.sl_h : right_h;
    const data_size_t child_c = is_winner ? best.lc : right_c;
    const GAIN_T child_output = CUDALeafSplits::CalculateSplittedLeafOutput<false, false, GAIN_T>(child_g,
      child_h, lambda_l1, lambda_l2, path_smooth, max_delta_step, child_c, parent_output);
    const GAIN_T child_gain = CUDALeafSplits::GetLeafGainGivenOutput<false, GAIN_T>(child_g, child_h, lambda_l1,
                                                                                   lambda_l2, child_output);
    if (is_winner) {
      out->is_valid = true;
      out->threshold = REVERSE ? static_cast<uint32_t>(task->num_bin - 2 - best_t) :
                                 static_cast<uint32_t>(best_t + task->mfb_offset - shift);
      out->gain = static_cast<double>(best_gain) * task->penalty;
      out->default_left = task->assume_out_default_left;
      out->left_sum_gradients = static_cast<double>(best.sl_g);
      out->left_sum_hessians = static_cast<double>(best.sl_h);
      out->left_sum_of_gradients_hessians = best.slgh;
      out->left_count = best.lc;
      out->right_sum_gradients = static_cast<double>(best.sr_g);
      out->right_sum_hessians = static_cast<double>(best.sr_h);
      out->right_sum_of_gradients_hessians = best.srgh;
      out->right_count = best.rc;
      out->left_value = static_cast<double>(child_output);
      out->left_gain = static_cast<double>(child_gain);
    } else {
      out->right_value = static_cast<double>(child_output);
      out->right_gain = static_cast<double>(child_gain);
    }
  }
}

// The level launch: one warp per (unit, leaf). The tree's used tasks run in launch order (task_order, or the task
// indices 0.. themselves): first the num_narrow tasks of at most 8 scan positions, eight per unit as 4-lane groups
// (G = 4, positions strided over the lanes), then the num_wide wider ones, one per unit on the whole warp (G = 32).
// WIDE: the launch has wide units (instantiated without them for datasets whose tasks all fit 8 positions, so that
// tier carries neither the G = 32 code's registers nor its shared memory).
// GAIN_T: double (default) or float (cuda_precision=fp32 with warp_find_fp32: zero survivor compaction shared memory,
// zero fp64 survivor rounds, zero fp64 divisions, direct fp32 gains/reduction/child outputs).
template <bool WIDE, typename GAIN_T = double>
__global__ void __launch_bounds__(128) FindBestSplitsDiscretizedForLevelWarpKernel(
  const int8_t* is_feature_used_bytree,
  const int8_t* const* node_masks,
  const int num_tasks,
  const int num_narrow,
  const int num_wide,
  const int split,
  const SplitFindTask* tasks,
  const int* task_order,
  const CUDAHybridPairDescriptor* pair_descs,
  const int num_pairs,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const double min_gain_to_split,
  const double lambda_l2_in,
  const double max_delta_step,
  const score_t* grad_scale,
  const score_t* hess_scale,
  const double hessian_ridge_quanta,
  const bool mid_ppl,
  const bool prune_fp32,
  const bool select_int,
  const bool compact_survivors,
  const bool prune_sure,
  const bool subtract_on_fly,
  CUDASplitInfo* cuda_best_split_info,
  const CUDADeviceLevelState* dls,
  const CUDADeviceTreeGraphParams* graph_params = nullptr) {
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next level-chain kernel may get resident
  constexpr bool kFP32 = std::is_same<GAIN_T, float>::value;
  using BitsT = std::conditional_t<kFP32, uint32_t, uint64_t>;
  // find_compact_survivors (fp64 wide units only): each warp's survivor list, at most 256 prefix values (8 bytes each at
  // most) and their positions (one byte each). Unused in fp32 mode (no survivor compaction).
  constexpr int kCompactBytesPerWarp = 256 * 8 + 256;
  __shared__ __align__(16) unsigned char s_compact[(WIDE && !kFP32) ? (128 / 32) * kCompactBytesPerWarp : 16];
  // find_split_small (wide units only): the block's four partial winners
  __shared__ BitsT s_merge_bits[4];
  __shared__ uint32_t s_merge_t[4];
  __shared__ float s_merge_thr[4];
  unsigned char* s_compact_warp = s_compact + ((WIDE && !kFP32) ? (threadIdx.x / 32u) * kCompactBytesPerWarp : 0u);
  const int active_narrow = graph_params != nullptr ? graph_params->warp_num_narrow : num_narrow;
  const int active_wide = graph_params != nullptr ? graph_params->warp_num_wide : num_wide;
  const double active_ridge = graph_params != nullptr ? graph_params->hessian_ridge_quanta : hessian_ridge_quanta;
  const unsigned int narrow_units = (static_cast<unsigned int>(active_narrow) + 7u) / 8u;
  // cuda_plan key find_split_small (split, wide launches): per (pair, side) the narrow units padded to whole
  // blocks, then four warps (one block) per wide task, so a task's four warps share a block; otherwise the narrow
  // units then one warp per wide task
  // split: the warps per wide task (4 = the block's warps, 1 = one warp per task)
  int active_split = split;
  if (WIDE && graph_params != nullptr) {
    const uint64_t warps_plain = (static_cast<uint64_t>(narrow_units) + static_cast<uint64_t>(active_wide)) *
                                 (static_cast<uint64_t>(num_pairs) * 2u);
    const uint64_t blocks_plain = (warps_plain + 3u) >> 2;
    active_split = (active_wide > 0 && blocks_plain <= graph_params->warp_split_max_blocks) ? 4 : 1;
  }
  const bool split_wide = WIDE && active_split > 1;
  const unsigned int split_u = split_wide ? 4u : 1u;
  const unsigned int narrow_pad = split_wide ? (narrow_units + 3u) & ~3u : narrow_units;
  const unsigned int nu = narrow_pad + (WIDE ? static_cast<unsigned int>(active_wide) * split_u : 0u);
  const unsigned int warp = blockIdx.x * 4u + threadIdx.x / 32u;
  if (warp >= nu * static_cast<unsigned int>(num_pairs) * 2u) return;
  const unsigned int unit = warp % nu;
  const unsigned int rest = warp / nu;
  const unsigned int pair_index = rest >> 1;
  if (DeviceLevelBeyondLivePairs(dls, pair_index)) {
    return;  // cuda_plan key device_levels: a worst-case launch's pair past the level's live pairs
  }
  const bool is_larger = (rest & 1u) != 0;
  const bool narrow = !WIDE || unit < narrow_pad;
  if (narrow && unit >= narrow_units) return;  // a padding warp of the split layout
  const unsigned int wide_unit = narrow ? 0u : unit - narrow_pad;
  // the wide task's index and, split, this warp's quarter of its positions
  const unsigned int wide_idx = wide_unit / split_u;
  const unsigned int sub = wide_unit % split_u;
  const unsigned int slot = narrow ? unit * 8u + ((threadIdx.x & 31u) >> 2) :
                                     static_cast<unsigned int>(active_narrow) + wide_idx;
  if (narrow && slot >= static_cast<unsigned int>(active_narrow)) return;  // an empty group of the last narrow unit
  // lanes of this item's group
  const unsigned int gl = narrow ? 4u : 32u;
  const GAIN_T lambda_l2 = static_cast<GAIN_T>(active_ridge > 0.0 ?
    lambda_l2_in + active_ridge * static_cast<double>(*hess_scale) : lambda_l2_in);
  const GAIN_T min_sum_hessian_acc = static_cast<GAIN_T>(min_sum_hessian_in_leaf);
  // hoist the double->GAIN_T check once per kernel so nvcc does not emit per-slot DSETP in the fp32 loop
  const GAIN_T max_delta_step_acc = max_delta_step > 0.0 ? static_cast<GAIN_T>(max_delta_step) : static_cast<GAIN_T>(0);
  const CUDAHybridPairDescriptor* desc = pair_descs + pair_index;
  const CUDALeafSplitsStruct* leaf_splits;
  data_size_t num_data;
  unsigned int task_index;
  const SplitFindTask* task;
  CUDASplitInfo* out;
  GAIN_T min_gain_shift;
  int64_t sum_gradients_hessians;
  GAIN_T parent_output;
  uint8_t leaf_num_bits;
  GAIN_T gscale;
  GAIN_T hscale;
  const hist_t* hist_in_leaf;
  if (is_larger ? !desc->larger_valid : !desc->smaller_valid) {
    return;
  }
  leaf_splits = is_larger ? desc->larger_struct : desc->smaller_struct;
  num_data = is_larger ? desc->num_data_in_larger_leaf : desc->num_data_in_smaller_leaf;
  {
    const int ordered = task_order == nullptr ? static_cast<int>(slot) : task_order[slot];
    if (ordered < 0) return;  // find_group_direction: a padding slot of the narrow order
    task_index = static_cast<unsigned int>(ordered);
  }
  task = tasks + task_index;
  const unsigned int output_offset = pair_index * (2 * static_cast<unsigned int>(num_tasks)) +
    (is_larger ? task_index + num_tasks : task_index);
  out = cuda_best_split_info + output_offset;
  {
    // cuda_plan key level_bynode_masks: the leaf's own per-node mask row (a subset of the tree's); null otherwise
    const int8_t* is_feature_used = node_masks == nullptr ? is_feature_used_bytree :
      (leaf_splits->leaf_index < 0 ? nullptr : node_masks[leaf_splits->leaf_index]);
    if (is_feature_used == nullptr || !is_feature_used[task->inner_feature_index]) {
      if ((threadIdx.x & (gl - 1u)) == 0 && sub == 0u) out->is_valid = false;
      return;
    }
  }
  min_gain_shift = static_cast<GAIN_T>(leaf_splits->gain + min_gain_to_split);
  sum_gradients_hessians = leaf_splits->sum_of_gradients_hessians;
  parent_output = static_cast<GAIN_T>(leaf_splits->leaf_value);
  leaf_num_bits = is_larger ? desc->larger_num_bits : desc->smaller_num_bits;
  gscale = static_cast<GAIN_T>(*grad_scale);
  hscale = static_cast<GAIN_T>(*hess_scale);
  hist_in_leaf = leaf_splits->hist_in_leaf;
  int sub_mode = 0;
  const hist_t* sub_hist_base = nullptr;
  if (subtract_on_fly && is_larger) {
    sub_hist_base = desc->smaller_struct->hist_in_leaf;
    if (leaf_num_bits <= 16) {
      sub_mode = desc->parent_num_bits <= 16 ? 1 : 2;
    } else {
      sub_mode = desc->smaller_num_bits > 16 ? 1 : 2;
    }
  }
  // scan positions 0 .. fnb + shift - 1 (see WarpFindBest)
  const uint32_t num_positions = static_cast<uint32_t>(task->num_bin - task->mfb_offset) +
    ((!task->reverse && task->na_as_missing && task->mfb_offset == 1) ? 1u : 0u);
  // warp_find_mid_ppl (wide units only): a task does not need the full 8-slot unrolled loop PPL=8 reaches for every
  // width up to 256: 2 slots up to 64 positions, 4 up to 128, else 8 (num_bin <= 256). Powers of two rather than one
  // tier per 32 positions: a launch mixing widths runs fewer distinct WarpFindBest bodies at once.
  const uint32_t mid_ppl_slots = !mid_ppl ? 8u : num_positions <= 64u ? 2u : num_positions <= 128u ? 4u : 8u;
#define FALCATA_WARP_FIND_PPL(REV, B16, ACC_T, PPL, G) \
  WarpFindBest<REV, B16, ACC_T, PPL, G, false, 4, GAIN_T>( \
    reinterpret_cast<const ACC_T*>(hist_in_leaf) + task->hist_offset, \
    task, lambda_l2, max_delta_step_acc, min_data_in_leaf, min_sum_hessian_acc, min_gain_shift, \
    sum_gradients_hessians, num_data, parent_output, gscale, hscale, prune_fp32, select_int, compact_survivors, \
    prune_sure, s_compact_warp, out, 0u, nullptr, nullptr, nullptr, hist_in_leaf, sub_hist_base, sub_mode)
#define FALCATA_WARP_FIND(REV, B16, ACC_T) \
  if (!WIDE || narrow) { \
    FALCATA_WARP_FIND_PPL(REV, B16, ACC_T, 2, 4); \
  } else if (split_wide) { \
    /* find_split_small: this warp's 64 positions of the task (2 per lane), merged over the block's 4 warps */ \
    WarpFindBest<REV, B16, ACC_T, 2, 32, true, 4, GAIN_T>( \
      reinterpret_cast<const ACC_T*>(hist_in_leaf) + task->hist_offset, \
      task, lambda_l2, max_delta_step_acc, min_data_in_leaf, min_sum_hessian_acc, min_gain_shift, \
      sum_gradients_hessians, num_data, parent_output, gscale, hscale, prune_fp32, select_int, compact_survivors, \
      prune_sure, s_compact_warp, out, sub * 64u, s_merge_bits, s_merge_t, s_merge_thr, \
      hist_in_leaf, sub_hist_base, sub_mode); \
  } else if (mid_ppl_slots == 2u) { \
    FALCATA_WARP_FIND_PPL(REV, B16, ACC_T, 2, 32); \
  } else if (mid_ppl_slots == 4u) { \
    FALCATA_WARP_FIND_PPL(REV, B16, ACC_T, 4, 32); \
  } else { \
    FALCATA_WARP_FIND_PPL(REV, B16, ACC_T, 8, 32); \
  }
  if (leaf_num_bits <= 16) {
    if (task->reverse) {
      FALCATA_WARP_FIND(true, true, int32_t);
    } else {
      FALCATA_WARP_FIND(false, true, int32_t);
    }
  } else {
    if (task->reverse) {
      FALCATA_WARP_FIND(true, false, int64_t);
    } else {
      FALCATA_WARP_FIND(false, false, int64_t);
    }
  }
#undef FALCATA_WARP_FIND
#undef FALCATA_WARP_FIND_PPL
}
#endif  // !defined(__HIP_PLATFORM_AMD__)

void CUDABestSplitFinder::FillDeviceTreeGraphParams(CUDADeviceTreeGraphParams* params) {
  // the warp launch's counts exactly as LaunchFindBestSplitsDiscretizedForLevelKernel takes them: 0 / 0 without a
  // warp launch, the fp32 instantiation's under cuda_plan key warp_find_fp32, block-only tasks never counted wide
  int num_narrow = 0;
  int num_wide = 0;
  ComputeWarpFindCounts(&num_narrow, &num_wide);
  const bool fp32_gain = FalcataFP32GainEnabled();
  int& split_block_cap = fp32_gain ? warp_find_split_block_cap_fp32_ : warp_find_split_block_cap_;
#if !defined(__HIP_PLATFORM_AMD__)
  if (split_block_cap < 0 && num_wide > 0) {
    int device = 0;
    int blocks_per_sm = 0;
    CUDASUCCESS_OR_FATAL(cudaGetDevice(&device));
    const int num_sms = FalcataDeviceSMCount(device, kSMSiteFindSplitCap);
    if (fp32_gain) {
      CUDASUCCESS_OR_FATAL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, FindBestSplitsDiscretizedForLevelWarpKernel<true, float>, 128, 0));
    } else {
      CUDASUCCESS_OR_FATAL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, FindBestSplitsDiscretizedForLevelWarpKernel<true, double>, 128, 0));
    }
    split_block_cap = std::max(1, num_sms) * std::max(1, blocks_per_sm);
  }
#endif
  params->num_used_tasks = num_used_tasks_;
  params->warp_num_narrow = num_narrow;
  params->warp_num_wide = num_wide;
  // cuda_plan key warp_find_mixed: the block launch beside the warp one bounds its bucketed grid by this count
  params->num_block_only_tasks = MixedBlockOnlyTasks();
  const double cap = static_cast<double>(split_block_cap) * FalcataPlan::Get().find_split_waves;
  params->warp_split_max_blocks = (FalcataPlan::Get().find_split_small && cap >= 4.0) ?
    static_cast<uint64_t>(std::floor(cap / 4.0)) : 0u;
  params->hessian_ridge_quanta = hessian_ridge_quanta_;
}

void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLevelKernel(
  const CUDAHybridPairDescriptor* pair_descs,
  const int num_pairs,
  const score_t* grad_scale,
  const score_t* hess_scale,
  const bool subtract_on_fly) {
  const bool compact_tasks = num_used_tasks_ > 0 && num_used_tasks_ < num_tasks_;
  if (num_used_tasks_ == 0) {
    return;  // no usable feature this tree; the sync masks every lane not-found
  }
  const bool fp32_gain = FalcataFP32GainEnabled();
  const bool use_warp = WarpFindDiscretizedActive();
  const bool indirect = device_level_state_ != nullptr && device_tree_graph_params_ != nullptr;
  // the warp launch's order (BeforeTrain): the narrow tasks first, eight per warp, then the wide ones, one per warp
  // (find_group_direction: the order's narrow part may carry padding slots, which are not tasks)
  const int num_narrow = use_warp ? warp_find_num_narrow_used_ : 0;
  const int num_wide = use_warp ? warp_find_num_wide_used_ : 0;
  const bool run_warp = use_warp && (num_narrow > 0 || num_wide > 0);
  const bool run_block_mixed = use_warp && num_block_only_used_ > 0;
  // cuda_plan key final_level_sub_in_find: the larger children's histograms were not subtracted, so every task must
  // run in the warp kernel (FinalLevelSubInFindActive); the block kernel reads them as stored
  CHECK(!subtract_on_fly || (run_warp && !run_block_mixed));
  if (FalcataDebug().diag && num_pairs == 1) {
    // single-pair levels: each tree logs at least its root, and the warp kernel's tiers this tree
    const char* kind = !run_warp ? "block" : run_block_mixed ? "warp+block" : "warp";
    const char* tier = !run_warp ? "" : num_wide == 0 ? " (tier: few-position)" :
      num_narrow == 0 ? " (tier: wide)" : " (tier: few-position + wide)";
    Log::Info("split finder: %s kernel for this tree's quantized levels%s", kind, tier);
  }
#if !defined(__HIP_PLATFORM_AMD__)
  if (run_warp) {
    const int* task_order = warp_find_order_used_ ? cuda_warp_find_order_.RawDataReadOnly() :
                            compact_tasks ? cuda_used_task_indices_.RawDataReadOnly() : nullptr;
    const uint64_t narrow_units = static_cast<uint64_t>((num_narrow + 7) / 8);
    const uint64_t sides = static_cast<uint64_t>(num_pairs) * 2;
    const uint64_t warps_plain = (narrow_units + static_cast<uint64_t>(num_wide)) * sides;
    // cuda_plan key find_split_small: a small wide launch (its blocks times four within the device's resident
    // block capacity) runs each wide task on the four warps of one block (see the kernel's layout)
    int& split_block_cap = fp32_gain ? warp_find_split_block_cap_fp32_ : warp_find_split_block_cap_;
    if (split_block_cap < 0 && num_wide > 0) {
      int device = 0;
      int blocks_per_sm = 0;
      CUDASUCCESS_OR_FATAL(cudaGetDevice(&device));
      const int num_sms = FalcataDeviceSMCount(device, kSMSiteFindSplitCap);
      if (fp32_gain) {
        CUDASUCCESS_OR_FATAL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks_per_sm, FindBestSplitsDiscretizedForLevelWarpKernel<true, float>, 128, 0));
      } else {
        CUDASUCCESS_OR_FATAL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks_per_sm, FindBestSplitsDiscretizedForLevelWarpKernel<true, double>, 128, 0));
      }
      split_block_cap = std::max(1, num_sms) * std::max(1, blocks_per_sm);
    }
    // 4 warps per wide task while the split launch (4x the blocks) fits find_split_waves waves of the capacity,
    // else one warp per task (a 2-warp tier for the launches just past that gate measured neutral: not kept)
    const double cap = static_cast<double>(split_block_cap) * FalcataPlan::Get().find_split_waves;
    const double blocks_plain = static_cast<double>((warps_plain + 3) / 4);
    const int split = FalcataPlan::Get().find_split_small && num_wide > 0 && blocks_plain * 4.0 <= cap ? 4 : 1;
    const uint64_t warps = split > 1 ? (((narrow_units + 3) & ~static_cast<uint64_t>(3)) +
                                        static_cast<uint64_t>(split) * static_cast<uint64_t>(num_wide)) * sides :
                                       warps_plain;
    uint64_t launch_warps = warps;
    if (indirect) {
      int bucket_nu = 0;
      int min_nu = 0;
      int bucket_w = 0;
      int min_w = 0;
      BucketWarpUnits(static_cast<int>(narrow_units), (num_tasks_ + 15) / 8, &bucket_nu, &min_nu);
      BucketWarpUnits(num_wide, num_tasks_, &bucket_w, &min_w);
      const uint64_t min_warps_plain = (static_cast<uint64_t>(min_nu) + static_cast<uint64_t>(min_w)) * sides;
      const double min_blocks_plain = static_cast<double>((min_warps_plain + 3) / 4);
      const bool may_split = FalcataPlan::Get().find_split_small && num_wide > 0 && min_blocks_plain * 4.0 <= cap;
      launch_warps = may_split ?
        (((static_cast<uint64_t>(bucket_nu) + 3) & ~static_cast<uint64_t>(3)) +
         4u * static_cast<uint64_t>(bucket_w)) * sides :
        (static_cast<uint64_t>(bucket_nu) + static_cast<uint64_t>(bucket_w)) * sides;
      CHECK_GE(launch_warps, warps);
    }
    const bool mid_ppl = FalcataPlan::Get().warp_find_mid_ppl;
    const bool prune_fp32 = FalcataPlan::Get().find_prune_fp32;
    const bool select_int = FalcataPlan::Get().find_select_int;
    const bool compact_survivors = FalcataPlan::Get().find_compact_survivors;
    const bool prune_sure = FalcataPlan::Get().find_prune_sure;
    const unsigned int blocks = static_cast<unsigned int>((launch_warps + 3) / 4);
    #define FindBestSplitsDiscretizedForLevelWarpKernel_ARGS \
      cuda_is_feature_used_bytree_.RawData(), LevelNodeMaskTable(), num_tasks_, \
      indirect ? 0 : num_narrow, indirect ? 0 : num_wide, indirect ? 1 : split, cuda_split_find_tasks_.RawData(), \
      task_order, pair_descs, num_pairs, min_data_in_leaf_, min_sum_hessian_in_leaf_, min_gain_to_split_, lambda_l2_, \
      max_delta_step_, grad_scale, hess_scale, indirect ? 0.0 : hessian_ridge_quanta_, mid_ppl, prune_fp32, select_int, \
      compact_survivors, prune_sure, subtract_on_fly, cuda_best_split_info_.RawData(), device_level_state_, \
      indirect ? device_tree_graph_params_ : nullptr
    if (fp32_gain) {
      if (num_wide == 0) {
        FindBestSplitsDiscretizedForLevelWarpKernel<false, float><<<blocks, 128, 0, cuda_streams_[0]>>>(
          FindBestSplitsDiscretizedForLevelWarpKernel_ARGS);
      } else {
        FindBestSplitsDiscretizedForLevelWarpKernel<true, float><<<blocks, 128, 0, cuda_streams_[0]>>>(
          FindBestSplitsDiscretizedForLevelWarpKernel_ARGS);
      }
    } else {
      if (num_wide == 0) {
        FindBestSplitsDiscretizedForLevelWarpKernel<false, double><<<blocks, 128, 0, cuda_streams_[0]>>>(
          FindBestSplitsDiscretizedForLevelWarpKernel_ARGS);
      } else {
        FindBestSplitsDiscretizedForLevelWarpKernel<true, double><<<blocks, 128, 0, cuda_streams_[0]>>>(
          FindBestSplitsDiscretizedForLevelWarpKernel_ARGS);
      }
    }
    #undef FindBestSplitsDiscretizedForLevelWarpKernel_ARGS
    if (!run_block_mixed) {
      return;
    }
  }
  if (run_block_mixed) {
    // Mixed warp+block dispatch: launch the block kernel ONLY over the compact list of ineligible (e.g. categorical)
    // tasks used this tree. Both kernels write disjoint slots in cuda_best_split_info_ on cuda_streams_[0]; passing
    // node_tasks = nullptr keeps per-node masking via LevelNodeMaskTable() without re-running warp-handled tasks.
    // cuda_plan key device_graph_indirect: the count changes with every feature sample, so a captured launch takes
    // its bucket (the graph key's) as the grid and the kernel bounds its blocks by the tree's own count from the graph
    // params; the list (rewritten per tree, its buffer sized for every block-only task) is read below that count only
    const dim3 block_grid(indirect ? BucketBlockTasks(num_block_only_used_, warp_find_num_block_tasks_) :
                                     num_block_only_used_, num_pairs, 2);
    CHECK_GE(static_cast<int>(block_grid.x), num_block_only_used_);
    LaunchFindBestSplitsDiscretizedForLevelKernelInner<false, false>(
      block_grid, cuda_block_only_task_indices_.RawDataReadOnly(), nullptr, pair_descs, grad_scale, hess_scale,
      /*block_only_list=*/true);
    return;
  }
#endif
  const int grid_x = LevelNodeTaskLists() != nullptr ? LevelNodeGridX() :
                     compact_tasks ? (indirect ? BucketBlockTasks(num_used_tasks_, num_tasks_) : num_used_tasks_) :
                     num_tasks_;
  dim3 grid_dim(grid_x, num_pairs, 2);
  if (grid_dim.x == 0) {
    return;  // no leaf of the level has a task: the sync writes every leaf not-found
  }
  // the L1 / path-smoothing variants are compiled in their own translation unit (cuda_best_split_finder_level_l1_
  // smoothing.cu), so a run without them never loads their code: CUDA loads a module whole, about 3.5 ms per MB of
  // code on an RTX 5090, and #182's six extra variants made this module 1.6x larger
  const int* task_indices = compact_tasks ? cuda_used_task_indices_.RawDataReadOnly() : nullptr;
  const int* node_tasks = LevelNodeTaskLists();
  DispatchLevelL1Smoothing(!(lambda_l1_ <= 0.0f), use_smoothing_, [&](auto l1, auto smoothing) {
    LaunchFindBestSplitsDiscretizedForLevelKernelInner<decltype(l1)::value, decltype(smoothing)::value>(
      grid_dim, task_indices, node_tasks, pair_descs, grad_scale, hess_scale, /*block_only_list=*/false);
  });
}

void CUDABestSplitFinder::LaunchSyncBestSplitForLevelKernel(
  const CUDAHybridPairDescriptor* pair_descs,
  const int num_pairs,
  const bool gate_on_desc_counts) {
  const int num_blocks_per_leaf = (num_tasks_ + NUM_TASKS_PER_SYNC_BLOCK - 1) / NUM_TASKS_PER_SYNC_BLOCK;
  const bool compact_tasks = num_used_tasks_ < num_tasks_;
  // sync_used_tasks: a feature-sampled tree (the used-task list is on the device) or a task list wider than one
  // sync block takes one block per leaf over the used tasks only, with no merge kernel
  const bool used_list = compact_tasks && num_used_tasks_ > 0;
  // cuda_plan key readback_fused: only the used-task kernel mirrors, and only into staging already allocated at its
  // full size (never reallocated after, so entries mirrored by earlier levels stay in place)
  const bool mirror_requested = leaf_mirror_requested_;
  leaf_mirror_requested_ = false;
  leaf_mirror_written_ = false;
  // cuda_plan key sync_used_narrow: a task list that fits one sync block (few features) takes the same kernel, which
  // is the only one that mirrors the leaf entries into the readback staging (readback_fused): the separate copy
  // kernel and its cross-stream hand-off of every level go
  const bool all_tasks_one_block = !compact_tasks && num_blocks_per_leaf == 1 && FalcataPlan::Get().sync_used_narrow;
  if (FalcataPlan::Get().sync_used_tasks && (used_list || all_tasks_one_block || (!compact_tasks && num_blocks_per_leaf > 1))) {
    CUDASplitInfo* leaf_mirror = nullptr;
    if (mirror_requested && pinned_leaf_best_split_info_device_ != nullptr &&
        pinned_leaf_best_split_info_size_ >= static_cast<size_t>(num_leaves_)) {
      leaf_mirror = pinned_leaf_best_split_info_device_;
    }
    leaf_mirror_written_ = leaf_mirror != nullptr;
    dim3 used_grid_dim(2, num_pairs);
    // a few hundred used tasks per leaf: 256 threads fold about two each (measured 10 us vs 14 us at 1024)
    constexpr int kSyncUsedTasksThreads = 256;
    const bool indirect = device_level_state_ != nullptr && device_tree_graph_params_ != nullptr;
    #define SyncBestSplitForLevelUsedTasksKernel_ARGS \
      pair_descs, cuda_leaf_best_split_info_.RawData(), cuda_split_find_tasks_.RawData(), \
      compact_tasks ? cuda_is_feature_used_bytree_.RawDataReadOnly() : nullptr, \
      used_list ? cuda_used_task_indices_.RawDataReadOnly() : nullptr, \
      used_list ? (indirect ? 0 : num_used_tasks_) : num_tasks_, \
      LevelNodeMaskTable(), LevelNodeTaskLists(), \
      cuda_best_split_info_.RawData(), num_tasks_, min_data_in_leaf_, min_sum_hessian_in_leaf_, gate_on_desc_counts, \
      leaf_mirror, device_level_state_, device_level_select_cfg_, \
      indirect ? device_tree_graph_params_ : nullptr
#if !defined(__HIP_PLATFORM_AMD__)
    const bool sync_copy_batched = FalcataPlan::Get().sync_copy_batched;
#else
    const bool sync_copy_batched = false;  // the integer-key reduction assumes 32-lane warps
#endif
    // cuda_plan key pdl_level_chain: a programmatic dependent of the find kernel launched just before on this stream
    LaunchLevelChainKernel(PdlLevelChainEnabled(),
      device_level_select_cfg_ != nullptr ?
        (sync_copy_batched ? SyncBestSplitForLevelUsedTasksKernel<true, true> :
                             SyncBestSplitForLevelUsedTasksKernel<false, true>) :
        (sync_copy_batched ? SyncBestSplitForLevelUsedTasksKernel<true, false> :
                             SyncBestSplitForLevelUsedTasksKernel<false, false>),
      used_grid_dim, dim3(kSyncUsedTasksThreads), 0, cuda_streams_[0], SyncBestSplitForLevelUsedTasksKernel_ARGS);
    #undef SyncBestSplitForLevelUsedTasksKernel_ARGS
    last_sync_ran_select_ = device_level_select_cfg_ != nullptr;
    return;
  }
  last_sync_ran_select_ = false;
  dim3 grid_dim(2, num_pairs, num_blocks_per_leaf);
#if !defined(__HIP_PLATFORM_AMD__)
  const bool sync_copy_batched = FalcataPlan::Get().sync_copy_batched;
#else
  const bool sync_copy_batched = false;  // the integer-key reduction assumes 32-lane warps
#endif
  if (sync_copy_batched) {
    SyncBestSplitForLevelKernel<true><<<grid_dim, NUM_TASKS_PER_SYNC_BLOCK, 0, cuda_streams_[0]>>>(
      pair_descs, cuda_leaf_best_split_info_.RawData(), cuda_split_find_tasks_.RawData(),
      compact_tasks ? cuda_is_feature_used_bytree_.RawDataReadOnly() : nullptr, LevelNodeMaskTable(),
      cuda_best_split_info_.RawData(),
      num_tasks_, num_leaves_, min_data_in_leaf_, min_sum_hessian_in_leaf_, gate_on_desc_counts,
      device_level_state_);
  } else {
    SyncBestSplitForLevelKernel<<<grid_dim, NUM_TASKS_PER_SYNC_BLOCK, 0, cuda_streams_[0]>>>(
      pair_descs, cuda_leaf_best_split_info_.RawData(), cuda_split_find_tasks_.RawData(),
      compact_tasks ? cuda_is_feature_used_bytree_.RawDataReadOnly() : nullptr, LevelNodeMaskTable(),
      cuda_best_split_info_.RawData(),
      num_tasks_, num_leaves_, min_data_in_leaf_, min_sum_hessian_in_leaf_, gate_on_desc_counts,
      device_level_state_);
  }
  if (num_blocks_per_leaf > 1) {
    // stream-ordered after the sync kernel above; same stream as the batched
    // find, so no extra synchronization is needed
    dim3 merge_grid_dim(2, num_pairs);
    SyncBestSplitForLevelKernelAllBlocks<<<merge_grid_dim, 1, 0, cuda_streams_[0]>>>(
      pair_descs,
      cuda_leaf_best_split_info_.RawData(),
      static_cast<unsigned int>(num_blocks_per_leaf),
      num_leaves_,
      min_data_in_leaf_,
      min_sum_hessian_in_leaf_,
      gate_on_desc_counts,
      device_level_state_);
  }
}


// ----- Forced-split support -------------------------------------------------------
// Mirrors FeatureHistogram::GatherInfoForThresholdNumericalInner. Single-threaded so
// the bin accumulation order matches the CPU loop and results are bit-identical.
__global__ void ComputeForcedSplitKernel(
  const CUDALeafSplitsStruct* leaf_splits,
  const SplitFindTask* task,
  const uint32_t threshold,
  const data_size_t num_data,
  const double lambda_l1,
  const double lambda_l2,
  const double path_smooth,
  const double max_delta_step,
  const double min_gain_to_split,
  CUDASplitInfo* out) {
  const double sum_gradients = leaf_splits->sum_of_gradients;
  const double sum_hessians = leaf_splits->sum_of_hessians + 2 * kEpsilon;
  const double parent_output = leaf_splits->leaf_value;
  const hist_t* feature_hist_ptr = leaf_splits->hist_in_leaf + task->hist_offset * 2;
  out->num_cat_threshold = 0;
  const double gain_shift = CUDALeafSplits::GetLeafGainGivenOutput<true>(
      sum_gradients, sum_hessians, lambda_l1, lambda_l2, parent_output);
  const double min_gain_shift = gain_shift + min_gain_to_split;
  const int8_t offset = static_cast<int8_t>(task->mfb_offset);
  const bool use_na_as_missing = task->na_as_missing;
  const bool skip_default_bin = task->skip_default_bin;

  double sum_right_gradient = 0.0f;
  double sum_right_hessian = kEpsilon;
  data_size_t right_count = 0;
  int t = task->num_bin - 1 - offset - (use_na_as_missing ? 1 : 0);
  const int t_end = 1 - offset;
  const double cnt_factor = num_data / sum_hessians;
  for (; t >= t_end; --t) {
    if (static_cast<uint32_t>(t + offset) <= threshold) {
      break;
    }
    if (skip_default_bin && (t + offset) == static_cast<int>(task->default_bin)) {
      continue;
    }
    const unsigned int bin_offset = static_cast<unsigned int>(t) << 1;
    const double grad = feature_hist_ptr[bin_offset];
    const double hess = feature_hist_ptr[bin_offset + 1];
    const data_size_t cnt = static_cast<data_size_t>(CUDARoundInt(hess * cnt_factor));
    sum_right_gradient += grad;
    sum_right_hessian += hess;
    right_count += cnt;
  }
  const double sum_left_gradient = sum_gradients - sum_right_gradient;
  const double sum_left_hessian = sum_hessians - sum_right_hessian;
  const data_size_t left_count = num_data - right_count;
  const double current_gain =
    CUDALeafSplits::GetLeafGain<true, false>(sum_left_gradient, sum_left_hessian,
      lambda_l1, lambda_l2, path_smooth, max_delta_step, left_count, parent_output) +
    CUDALeafSplits::GetLeafGain<true, false>(sum_right_gradient, sum_right_hessian,
      lambda_l1, lambda_l2, path_smooth, max_delta_step, right_count, parent_output);
  if (isnan(current_gain) || current_gain <= min_gain_shift) {
    out->is_valid = false;
    out->gain = kMinScore;
    return;
  }
  out->is_valid = true;
  out->threshold = threshold;
  out->default_left = true;
  out->gain = current_gain - min_gain_shift;
  out->left_sum_gradients = sum_left_gradient;
  out->left_sum_hessians = sum_left_hessian - kEpsilon;
  out->left_count = left_count;
  out->right_sum_gradients = sum_right_gradient;
  out->right_sum_hessians = sum_right_hessian - kEpsilon;
  out->right_count = num_data - left_count;
  const double left_output = CUDALeafSplits::CalculateSplittedLeafOutput<true, false>(
      sum_left_gradient, sum_left_hessian, lambda_l1, lambda_l2, path_smooth, max_delta_step,
      left_count, parent_output);
  const double right_output = CUDALeafSplits::CalculateSplittedLeafOutput<true, false>(
      sum_right_gradient, sum_right_hessian, lambda_l1, lambda_l2, path_smooth, max_delta_step,
      right_count, parent_output);
  out->left_value = left_output;
  out->left_gain = CUDALeafSplits::GetLeafGainGivenOutput<true>(
      sum_left_gradient, sum_left_hessian - kEpsilon, lambda_l1, lambda_l2, left_output);
  out->right_value = right_output;
  out->right_gain = CUDALeafSplits::GetLeafGainGivenOutput<true>(
      sum_right_gradient, sum_right_hessian - kEpsilon, lambda_l1, lambda_l2, right_output);
}

__global__ void InvalidateLeafBestSplitKernel(
  const int left_leaf_index, const int right_leaf_index,
  CUDASplitInfo* cuda_leaf_best_split_info) {
  if (threadIdx.x == 0) {
    if (left_leaf_index >= 0) {
      cuda_leaf_best_split_info[left_leaf_index].is_valid = false;
    }
    if (right_leaf_index >= 0) {
      cuda_leaf_best_split_info[right_leaf_index].is_valid = false;
    }
  }
}

void CUDABestSplitFinder::LaunchComputeForcedSplitKernel(
  const CUDALeafSplitsStruct* leaf_splits,
  const SplitFindTask* device_task,
  const uint32_t threshold,
  const data_size_t num_data_in_leaf,
  CUDASplitInfo* out) {
  ComputeForcedSplitKernel<<<1, 1>>>(
    leaf_splits, device_task, threshold, num_data_in_leaf,
    lambda_l1_, lambda_l2_, path_smooth_, max_delta_step_, min_gain_to_split_, out);
}

void CUDABestSplitFinder::LaunchInvalidateLeafBestSplitKernel(const int left_leaf_index, const int right_leaf_index) {
  InvalidateLeafBestSplitKernel<<<1, 1>>>(left_leaf_index, right_leaf_index, cuda_leaf_best_split_info_.RawData());
}

__global__ void SyncBestSplitForLeafKernel(const int smaller_leaf_index, const int larger_leaf_index,
  CUDASplitInfo* cuda_leaf_best_split_info,
  // input parameters
  const SplitFindTask* tasks,
  const CUDASplitInfo* cuda_best_split_info,
  const int num_tasks,
  const int num_tasks_aligned,
  const int num_blocks_per_leaf,
  const bool larger_only,
  const int num_leaves) {
  __shared__ double shared_gain_buffer[WARPSIZE];
  __shared__ bool shared_found_buffer[WARPSIZE];
  __shared__ uint32_t shared_thread_index_buffer[WARPSIZE];
  const uint32_t threadIdx_x = threadIdx.x;
  const uint32_t blockIdx_x = blockIdx.x;

  bool best_found = false;
  double best_gain = kMinScore;

  const bool is_smaller = (blockIdx_x < static_cast<unsigned int>(num_blocks_per_leaf) && !larger_only);
  const uint32_t leaf_block_index = (is_smaller || larger_only) ? blockIdx_x : (blockIdx_x - static_cast<unsigned int>(num_blocks_per_leaf));
  const int task_index = static_cast<int>(leaf_block_index * blockDim.x + threadIdx_x);
  const uint32_t read_index = is_smaller ? static_cast<uint32_t>(task_index) : static_cast<uint32_t>(task_index + num_tasks);
  // Same stale-slot hazard as SyncBestSplitForLevelKernel (see the comment
  // there): the nothing-found default used to be plain 0 == (smaller role,
  // task 0). When this kernel syncs the LARGER leaf and its search found no
  // valid split, a stale-valid smaller-role task-0 slot from an earlier
  // search was resurrected as the larger leaf's best split. Default to the
  // lane's OWN role and block instead: those slots are always freshly
  // written when this role was searched, and this kernel is only launched
  // over searched roles.
  const int safe_task_index = task_index < num_tasks ? task_index : num_tasks - 1;
  uint32_t shared_read_index = is_smaller ? static_cast<uint32_t>(safe_task_index)
                                          : static_cast<uint32_t>(safe_task_index + num_tasks);
  if (task_index < num_tasks) {
    best_found = cuda_best_split_info[read_index].is_valid;
    best_gain = cuda_best_split_info[read_index].gain;
    shared_read_index = read_index;
  } else {
    best_found = false;
  }

  __syncthreads();
  const uint32_t best_read_index = ReduceBestGain(best_gain, best_found, shared_read_index,
      shared_gain_buffer, shared_found_buffer, shared_thread_index_buffer);
  if (threadIdx.x == 0) {
    const int leaf_index_ref = is_smaller ? smaller_leaf_index : larger_leaf_index;
    const unsigned buffer_write_pos = static_cast<unsigned int>(leaf_index_ref) + leaf_block_index * num_leaves;
    CUDASplitInfo* cuda_split_info = cuda_leaf_best_split_info + buffer_write_pos;
    const CUDASplitInfo* best_split_info = cuda_best_split_info + best_read_index;
    if (best_split_info->is_valid) {
      *cuda_split_info = *best_split_info;
      cuda_split_info->inner_feature_index = is_smaller ? tasks[best_read_index].inner_feature_index :
        tasks[static_cast<int>(best_read_index) - num_tasks].inner_feature_index;
      cuda_split_info->is_valid = true;
    } else {
      cuda_split_info->gain = kMinScore;
      cuda_split_info->is_valid = false;
    }
  }
}

__global__ void SyncBestSplitForLeafKernelAllBlocks(
  const int smaller_leaf_index,
  const int larger_leaf_index,
  const unsigned int num_blocks_per_leaf,
  const int num_leaves,
  CUDASplitInfo* cuda_leaf_best_split_info,
  const bool larger_only) {
  if (!larger_only) {
    if (blockIdx.x == 0) {
      CUDASplitInfo* smaller_leaf_split_info = cuda_leaf_best_split_info + smaller_leaf_index;
      for (unsigned int block_index = 1; block_index < num_blocks_per_leaf; ++block_index) {
        const unsigned int leaf_read_pos = static_cast<unsigned int>(smaller_leaf_index) + block_index * static_cast<unsigned int>(num_leaves);
        const CUDASplitInfo* other_split_info = cuda_leaf_best_split_info + leaf_read_pos;
        if ((other_split_info->is_valid && smaller_leaf_split_info->is_valid &&
          other_split_info->gain > smaller_leaf_split_info->gain) ||
            (!smaller_leaf_split_info->is_valid && other_split_info->is_valid)) {
          *smaller_leaf_split_info = *other_split_info;
        }
      }
    }
  }
  if (larger_leaf_index >= 0) {
    if (blockIdx.x == 1 || larger_only) {
      CUDASplitInfo* larger_leaf_split_info = cuda_leaf_best_split_info + larger_leaf_index;
      for (unsigned int block_index = 1; block_index < num_blocks_per_leaf; ++block_index) {
        const unsigned int leaf_read_pos = static_cast<unsigned int>(larger_leaf_index) + block_index * static_cast<unsigned int>(num_leaves);
        const CUDASplitInfo* other_split_info = cuda_leaf_best_split_info + leaf_read_pos;
        if ((other_split_info->is_valid && larger_leaf_split_info->is_valid &&
          other_split_info->gain > larger_leaf_split_info->gain) ||
            (!larger_leaf_split_info->is_valid && other_split_info->is_valid)) {
            *larger_leaf_split_info = *other_split_info;
        }
      }
    }
  }
}

__global__ void SetInvalidLeafSplitInfoKernel(
  CUDASplitInfo* cuda_leaf_best_split_info,
  const bool is_smaller_leaf_valid,
  const bool is_larger_leaf_valid,
  const int smaller_leaf_index,
  const int larger_leaf_index) {
  if (!is_smaller_leaf_valid) {
    cuda_leaf_best_split_info[smaller_leaf_index].is_valid = false;
  }
  if (!is_larger_leaf_valid && larger_leaf_index >= 0) {
    cuda_leaf_best_split_info[larger_leaf_index].is_valid = false;
  }
}

void CUDABestSplitFinder::LaunchSyncBestSplitForLeafKernel(
  const int host_smaller_leaf_index,
  const int host_larger_leaf_index,
  const bool is_smaller_leaf_valid,
  const bool is_larger_leaf_valid) {
  if (!is_smaller_leaf_valid || !is_larger_leaf_valid) {
    SetInvalidLeafSplitInfoKernel<<<1, 1>>>(
      cuda_leaf_best_split_info_.RawData(),
      is_smaller_leaf_valid, is_larger_leaf_valid,
      host_smaller_leaf_index, host_larger_leaf_index);
  }
  if (!is_smaller_leaf_valid && !is_larger_leaf_valid) {
    return;
  }
  int num_tasks = num_tasks_;
  int num_tasks_aligned = 1;
  num_tasks -= 1;
  while (num_tasks > 0) {
    num_tasks_aligned <<= 1;
    num_tasks >>= 1;
  }
  const int num_blocks_per_leaf = (num_tasks_ + NUM_TASKS_PER_SYNC_BLOCK - 1) / NUM_TASKS_PER_SYNC_BLOCK;
  if (host_larger_leaf_index >= 0 && is_smaller_leaf_valid && is_larger_leaf_valid) {
    // Reduce the two child leaves concurrently on separate streams. The smaller leaf
    // is reduced on stream 0 and the larger on stream 1; each reads only the region of
    // cuda_best_split_info_ that FindBestSplitsForLeafKernel wrote on that same stream,
    // so per-stream ordering guarantees correctness with no device sync between them.
    // This drops the full SynchronizeCUDADevice that previously separated the two
    // launches (a host<->GPU round trip per split that also serialized the two leaves
    // onto a single SM at a time). SyncBestSplitForLeafKernel was ~19% of training GPU
    // time. Output is bit-identical to the synced version (verified vs the deterministic
    // quantized path). NOTE: a single merged launch over 2*num_blocks_per_leaf blocks on
    // the default stream is NOT equivalent here -- it races with the stream-0/1 writes of
    // FindBestSplits and yields non-deterministic trees; keep the two leaves stream-local.
    SyncBestSplitForLeafKernel<<<num_blocks_per_leaf, NUM_TASKS_PER_SYNC_BLOCK, 0, cuda_streams_[0]>>>(
      host_smaller_leaf_index,
      host_larger_leaf_index,
      cuda_leaf_best_split_info_.RawData(),
      cuda_split_find_tasks_.RawData(),
      cuda_best_split_info_.RawData(),
      num_tasks_,
      num_tasks_aligned,
      num_blocks_per_leaf,
      false,
      num_leaves_);
    if (num_blocks_per_leaf > 1) {
      SyncBestSplitForLeafKernelAllBlocks<<<1, 1, 0, cuda_streams_[0]>>>(
        host_smaller_leaf_index, host_larger_leaf_index,
        num_blocks_per_leaf, num_leaves_, cuda_leaf_best_split_info_.RawData(), false);
    }
    SyncBestSplitForLeafKernel<<<num_blocks_per_leaf, NUM_TASKS_PER_SYNC_BLOCK, 0, cuda_streams_[1]>>>(
      host_smaller_leaf_index,
      host_larger_leaf_index,
      cuda_leaf_best_split_info_.RawData(),
      cuda_split_find_tasks_.RawData(),
      cuda_best_split_info_.RawData(),
      num_tasks_,
      num_tasks_aligned,
      num_blocks_per_leaf,
      true,
      num_leaves_);
    if (num_blocks_per_leaf > 1) {
      SyncBestSplitForLeafKernelAllBlocks<<<1, 1, 0, cuda_streams_[1]>>>(
        host_smaller_leaf_index, host_larger_leaf_index,
        num_blocks_per_leaf, num_leaves_, cuda_leaf_best_split_info_.RawData(), true);
    }
  } else {
    const bool larger_only = (!is_smaller_leaf_valid && is_larger_leaf_valid);
    SyncBestSplitForLeafKernel<<<num_blocks_per_leaf, NUM_TASKS_PER_SYNC_BLOCK>>>(
      host_smaller_leaf_index,
      host_larger_leaf_index,
      cuda_leaf_best_split_info_.RawData(),
      cuda_split_find_tasks_.RawData(),
      cuda_best_split_info_.RawData(),
      num_tasks_,
      num_tasks_aligned,
      num_blocks_per_leaf,
      larger_only,
      num_leaves_);
    if (num_blocks_per_leaf > 1) {
      SynchronizeCUDADevice(__FILE__, __LINE__);
      SyncBestSplitForLeafKernelAllBlocks<<<1, 1>>>(
        host_smaller_leaf_index,
        host_larger_leaf_index,
        num_blocks_per_leaf,
        num_leaves_,
        cuda_leaf_best_split_info_.RawData(),
        larger_only);
    }
  }
}

__global__ void InvalidateLeafCandidatesKernel(
  const int* leaves, const int num, CUDASplitInfo* cuda_leaf_best_split_info) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < num) {
    cuda_leaf_best_split_info[leaves[i]].is_valid = false;
    cuda_leaf_best_split_info[leaves[i]].gain = kMinScore;
  }
}

void CUDABestSplitFinder::InvalidateLeafCandidates(const std::vector<int>& leaves) {
  if (leaves.empty()) {
    return;
  }
  if (cuda_invalidate_leaves_.Size() < leaves.size()) {
    cuda_invalidate_leaves_.Resize(leaves.size());
  }
  // cuda_plan key invalidate_async: no host wait (see the key); the upload and the kernel stay on the default stream
  const bool async = FalcataPlan::Get().invalidate_async && AsyncTreeStart();
  if (async) {
    // the caller's list is local to it, and a pageable source is promised to be staged on return only by the
    // synchronous cudaMemcpy: the copy reads a member instead, next rewritten at the next tree's final level, after
    // Train()'s tree-end device sync
    invalidate_leaves_host_.assign(leaves.begin(), leaves.end());
    CopyFromHostToCUDADeviceAsync<int>(cuda_invalidate_leaves_.RawData(), invalidate_leaves_host_.data(),
                                       invalidate_leaves_host_.size(), 0, __FILE__, __LINE__);
  } else {
    CopyFromHostToCUDADevice<int>(cuda_invalidate_leaves_.RawData(), leaves.data(),
                                  leaves.size(), __FILE__, __LINE__);
  }
  const int num = static_cast<int>(leaves.size());
  InvalidateLeafCandidatesKernel<<<(num + 255) / 256, 256>>>(
    cuda_invalidate_leaves_.RawDataReadOnly(), num, cuda_leaf_best_split_info_.RawData());
  if (async) {
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  } else {
    SynchronizeCUDADevice(__FILE__, __LINE__);
  }
}

__global__ void FindBestFromAllSplitsKernel(const int cur_num_leaves,
  CUDASplitInfo* cuda_leaf_best_split_info,
  int* cuda_best_split_info_buffer) {
  __shared__ double gain_shared_buffer[WARPSIZE];
  __shared__ int leaf_index_shared_buffer[WARPSIZE];
  double thread_best_gain = kMinScore;
  int thread_best_leaf_index = -1;
  const int threadIdx_x = static_cast<int>(threadIdx.x);
  for (int leaf_index = threadIdx_x; leaf_index < cur_num_leaves; leaf_index += static_cast<int>(blockDim.x)) {
    const double leaf_best_gain = cuda_leaf_best_split_info[leaf_index].gain;
    // leaf_best_gain > 0.0 mirrors the CPU stop condition (serial_tree_learner.cpp:
    // "if (best_leaf_SplitInfo.gain <= 0.0) break"). Without CEGB this is a no-op
    // (valid splits always have positive gain); with CEGB the cost penalty can push
    // gains negative and such splits must not be taken.
    if (cuda_leaf_best_split_info[leaf_index].is_valid && leaf_best_gain > 0.0 && leaf_best_gain > thread_best_gain) {
      thread_best_gain = leaf_best_gain;
      thread_best_leaf_index = leaf_index;
    }
  }
  const int best_leaf_index = ReduceBestGainForLeaves(thread_best_gain, thread_best_leaf_index, gain_shared_buffer, leaf_index_shared_buffer);
  if (threadIdx_x == 0) {
    cuda_best_split_info_buffer[6] = best_leaf_index;
    if (best_leaf_index != -1) {
      cuda_leaf_best_split_info[best_leaf_index].is_valid = false;
      cuda_leaf_best_split_info[cur_num_leaves].is_valid = false;
      cuda_best_split_info_buffer[7] = cuda_leaf_best_split_info[best_leaf_index].num_cat_threshold;
    }
  }
}

__global__ void PrepareLeafBestSplitInfo(const int smaller_leaf_index, const int larger_leaf_index,
  int* cuda_best_split_info_buffer,
  const CUDASplitInfo* cuda_leaf_best_split_info) {
  const unsigned int threadIdx_x = blockIdx.x;
  if (threadIdx_x == 0) {
    cuda_best_split_info_buffer[0] = cuda_leaf_best_split_info[smaller_leaf_index].inner_feature_index;
  } else if (threadIdx_x == 1) {
    cuda_best_split_info_buffer[1] = cuda_leaf_best_split_info[smaller_leaf_index].threshold;
  } else if (threadIdx_x == 2) {
    cuda_best_split_info_buffer[2] = cuda_leaf_best_split_info[smaller_leaf_index].default_left;
  }
  if (larger_leaf_index >= 0) {
    if (threadIdx_x == 3) {
      cuda_best_split_info_buffer[3] = cuda_leaf_best_split_info[larger_leaf_index].inner_feature_index;
    } else if (threadIdx_x == 4) {
      cuda_best_split_info_buffer[4] = cuda_leaf_best_split_info[larger_leaf_index].threshold;
    } else if (threadIdx_x == 5) {
      cuda_best_split_info_buffer[5] = cuda_leaf_best_split_info[larger_leaf_index].default_left;
    }
  }
}

void CUDABestSplitFinder::SyncLeafBestSplitToHost(
  const int smaller_leaf_index,
  const int larger_leaf_index,
  int* smaller_leaf_best_split_feature,
  uint32_t* smaller_leaf_best_split_threshold,
  uint8_t* smaller_leaf_best_split_default_left,
  int* larger_leaf_best_split_feature,
  uint32_t* larger_leaf_best_split_threshold,
  uint8_t* larger_leaf_best_split_default_left) {
  PrepareLeafBestSplitInfo<<<6, 1, 0, cuda_streams_[0]>>>(smaller_leaf_index, larger_leaf_index,
    cuda_best_split_info_buffer_.RawData(),
    cuda_leaf_best_split_info_.RawData());
  std::vector<int> host_leaf_best_split_info_buffer(8, 0);
  SynchronizeCUDADevice(__FILE__, __LINE__);
  CopyFromCUDADeviceToHost<int>(host_leaf_best_split_info_buffer.data(), cuda_best_split_info_buffer_.RawData(), 8, __FILE__, __LINE__);
  *smaller_leaf_best_split_feature = host_leaf_best_split_info_buffer[0];
  *smaller_leaf_best_split_threshold = static_cast<uint32_t>(host_leaf_best_split_info_buffer[1]);
  *smaller_leaf_best_split_default_left = static_cast<uint8_t>(host_leaf_best_split_info_buffer[2]);
  if (larger_leaf_index >= 0) {
    *larger_leaf_best_split_feature = host_leaf_best_split_info_buffer[3];
    *larger_leaf_best_split_threshold = static_cast<uint32_t>(host_leaf_best_split_info_buffer[4]);
    *larger_leaf_best_split_default_left = static_cast<uint8_t>(host_leaf_best_split_info_buffer[5]);
  }
}

void CUDABestSplitFinder::EnsurePinnedLeafBestSplitCapacity(const int num_leaves) const {
  if (pinned_leaf_best_split_info_size_ >= static_cast<size_t>(num_leaves)) {
    return;
  }
  if (pinned_leaf_best_split_info_ != nullptr) {
    CUDASUCCESS_OR_FATAL(cudaFreeHost(pinned_leaf_best_split_info_));
  }
  pinned_leaf_best_split_info_size_ = static_cast<size_t>(num_leaves_ > num_leaves ? num_leaves_ : num_leaves);
  AllocatePinnedMappedHost(reinterpret_cast<void**>(&pinned_leaf_best_split_info_),
    pinned_leaf_best_split_info_size_ * sizeof(CUDASplitInfo), __FILE__, __LINE__);
  pinned_leaf_best_split_info_device_ =
    static_cast<CUDASplitInfo*>(MappedHostDevicePointer(pinned_leaf_best_split_info_));
}

void CUDABestSplitFinder::ReadPrefetchedLeafBestSplits(const int num_leaves, std::vector<CUDASplitInfo>* out) const {
  out->resize(static_cast<size_t>(num_leaves));
  std::memcpy(reinterpret_cast<void*>(out->data()), pinned_leaf_best_split_info_,
    static_cast<size_t>(num_leaves) * sizeof(CUDASplitInfo));
  // the raw copy brings over device categorical-threshold pointers; scrub the
  // POINTERS so the host-side destructor never frees device memory, but KEEP
  // num_cat_threshold: the hybrid categorical apply uses the
  // count to route splits, and both ~CUDASplitInfo and operator= are
  // null-pointer-safe with a positive count
  for (CUDASplitInfo& info : *out) {
    info.cat_threshold = nullptr;
    info.cat_threshold_real = nullptr;
    info.vec_payload = nullptr;
  }
}

void CUDABestSplitFinder::PrefetchLeafBestSplitsAsync(const int num_leaves, cudaStream_t stream) const {
  EnsurePinnedLeafBestSplitCapacity(num_leaves);
  CopyFromCUDADeviceToHostAsync<CUDASplitInfo>(pinned_leaf_best_split_info_,
    cuda_leaf_best_split_info_.RawDataReadOnly(), static_cast<size_t>(num_leaves),
    stream, __FILE__, __LINE__);
}

void CUDABestSplitFinder::SyncAllLeafBestSplitsToHost(const int num_leaves, std::vector<CUDASplitInfo>* out) const {
  // synchronous D2H on the legacy default stream: implicitly waits for all
  // preceding work on the (blocking) streams, so no explicit device sync needed.
  // Staged through a PINNED buffer: this copy runs once per level on the
  // hybrid critical path, and a pageable sync D2H pays an extra driver staging
  // round trip; the host-to-host memcpy of a few KB afterwards is negligible.
  EnsurePinnedLeafBestSplitCapacity(num_leaves);
  if (FalcataPlan::Get().readback_kernel && pinned_leaf_best_split_info_device_ != nullptr) {
    // cuda_plan key readback_kernel: a copy kernel on the same default stream, then that stream's sync (see the key)
    CopyFromCUDADeviceToMappedHost(pinned_leaf_best_split_info_device_, pinned_leaf_best_split_info_,
                                   cuda_leaf_best_split_info_.RawDataReadOnly(),
                                   static_cast<size_t>(num_leaves) * sizeof(CUDASplitInfo), __FILE__, __LINE__);
  } else {
    CopyFromCUDADeviceToHost<CUDASplitInfo>(pinned_leaf_best_split_info_, cuda_leaf_best_split_info_.RawDataReadOnly(),
      static_cast<size_t>(num_leaves), __FILE__, __LINE__);
  }
  ReadPrefetchedLeafBestSplits(num_leaves, out);
}

void CUDABestSplitFinder::SyncLevelLeafBestSplitsToHost(const int num_leaves, const bool staging_coherent,
                                                        std::vector<CUDASplitInfo>* out) {
  const bool mirrored = leaf_mirror_written_;
  leaf_mirror_requested_ = false;
  leaf_mirror_written_ = false;
  if (!mirrored || !staging_coherent) {
    // the full copy also overwrites the entries the sync kernel mirrored, with the same bytes
    SyncAllLeafBestSplitsToHost(num_leaves, out);
    return;
  }
  // cuda_plan key readback_fused: the staging already holds every leaf's entry; one device synchronize covers the
  // sync kernel's mapped stores and every stream the default-stream copy would have waited for
  CHECK_GE(pinned_leaf_best_split_info_size_, static_cast<size_t>(num_leaves));
  SynchronizeCUDADevice(__FILE__, __LINE__);
  ReadPrefetchedLeafBestSplits(num_leaves, out);
}

void CUDABestSplitFinder::LaunchFindBestFromAllSplitsKernel(
  const int cur_num_leaves,
  const int smaller_leaf_index, const int larger_leaf_index,
  int* smaller_leaf_best_split_feature,
  uint32_t* smaller_leaf_best_split_threshold,
  uint8_t* smaller_leaf_best_split_default_left,
  int* larger_leaf_best_split_feature,
  uint32_t* larger_leaf_best_split_threshold,
  uint8_t* larger_leaf_best_split_default_left,
  int* best_leaf_index,
  int* num_cat_threshold) {
  FindBestFromAllSplitsKernel<<<1, NUM_THREADS_FIND_BEST_LEAF, 0, cuda_streams_[1]>>>(cur_num_leaves,
    cuda_leaf_best_split_info_.RawData(),
    cuda_best_split_info_buffer_.RawData());
  PrepareLeafBestSplitInfo<<<6, 1, 0, cuda_streams_[0]>>>(smaller_leaf_index, larger_leaf_index,
    cuda_best_split_info_buffer_.RawData(),
    cuda_leaf_best_split_info_.RawData());
  std::vector<int> host_leaf_best_split_info_buffer(8, 0);
  // the synchronous copy runs on the legacy default stream, which waits for both kernels above on the blocking
  // cuda_streams_
  CopyFromCUDADeviceToHost<int>(host_leaf_best_split_info_buffer.data(), cuda_best_split_info_buffer_.RawData(), 8, __FILE__, __LINE__);
  *smaller_leaf_best_split_feature = host_leaf_best_split_info_buffer[0];
  *smaller_leaf_best_split_threshold = static_cast<uint32_t>(host_leaf_best_split_info_buffer[1]);
  *smaller_leaf_best_split_default_left = static_cast<uint8_t>(host_leaf_best_split_info_buffer[2]);
  if (larger_leaf_index >= 0) {
    *larger_leaf_best_split_feature = host_leaf_best_split_info_buffer[3];
    *larger_leaf_best_split_threshold = static_cast<uint32_t>(host_leaf_best_split_info_buffer[4]);
    *larger_leaf_best_split_default_left = static_cast<uint8_t>(host_leaf_best_split_info_buffer[5]);
  }
  *best_leaf_index = host_leaf_best_split_info_buffer[6];
  *num_cat_threshold = host_leaf_best_split_info_buffer[7];
}

__global__ void AllocateCatVectorsKernel(
  CUDASplitInfo* cuda_split_infos, size_t len,
  const int max_num_categories_in_split,
  const bool has_categorical_feature,
  uint32_t* cat_threshold_vec,
  int* cat_threshold_real_vec) {
  const size_t i = threadIdx.x + blockIdx.x * blockDim.x;
  if (i < len) {
    if (has_categorical_feature) {
      cuda_split_infos[i].cat_threshold = cat_threshold_vec + i * max_num_categories_in_split;
      cuda_split_infos[i].cat_threshold_real = cat_threshold_real_vec + i * max_num_categories_in_split;
      cuda_split_infos[i].num_cat_threshold = 0;
    } else {
      cuda_split_infos[i].cat_threshold = nullptr;
      cuda_split_infos[i].cat_threshold_real = nullptr;
      cuda_split_infos[i].num_cat_threshold = 0;
    }
    // the vector-leaf payload fields must never be garbage: the sync kernels'
    // wholesale struct copies read them in every mode. Vector mode reassigns
    // real slab pointers afterwards (AssignVecPayloadKernel).
    cuda_split_infos[i].vec_payload = nullptr;
    cuda_split_infos[i].num_vec_targets = 0;
  }
}

void CUDABestSplitFinder::LaunchAllocateCatVectorsKernel(
  CUDASplitInfo* cuda_split_infos, uint32_t* cat_threshold_vec, int* cat_threshold_real_vec, size_t len) {
  // A dataset whose features are all constant has no split-find tasks, so len
  // is 0 and the grid would be too. CUDA rejects a 0-block launch outright,
  // and the resulting error is sticky: it surfaces at whatever unrelated call
  // reads it next, which makes it look like that caller's bug.
  if (len == 0) {
    return;
  }
  const int num_blocks = (static_cast<int>(len) + NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER - 1) / NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER;
  AllocateCatVectorsKernel<<<num_blocks, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER>>>(
    cuda_split_infos, len, max_num_categories_in_split_, has_categorical_feature_, cat_threshold_vec, cat_threshold_real_vec);
}

__global__ void InitCUDARandomKernel(
  const int seed,
  const int num_tasks,
  CUDARandom* cuda_randoms) {
  const int task_index = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x);
  if (task_index < num_tasks) {
    cuda_randoms[task_index].SetSeed(seed + task_index);
  }
}

void CUDABestSplitFinder::LaunchInitCUDARandomKernel() {
  // no split-find tasks means no per-task RNG state; see
  // LaunchAllocateCatVectorsKernel for why a 0-block launch must not happen
  if (cuda_randoms_.Size() == 0) {
    return;
  }
  const int num_blocks = (static_cast<int>(cuda_randoms_.Size()) +
    NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER - 1) / NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER;
  InitCUDARandomKernel<<<num_blocks, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER>>>(extra_seed_,
    static_cast<int>(cuda_randoms_.Size()), cuda_randoms_.RawData());
}

}  // namespace Falcata

#endif  // USE_CUDA
