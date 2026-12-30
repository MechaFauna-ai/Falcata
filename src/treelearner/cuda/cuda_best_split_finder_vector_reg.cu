/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * The CUDA vector-leaf split search with lambda_l1, max_delta_step, path_smooth, extra_trees, monotone constraints or
 * missing labels (which give the targets Hessian planes of their own, see VectorLeafPlan::hessian_group): one block per
 * (leaf role, feature task), for the per-pair and the per-level flows, over fp64, fp32 or quantized histograms. The tuned
 * kernels of cuda_best_split_finder_vector.cu, whose pruning bounds hold only for g^2 / (h + lambda_l2), stay the
 * search when none of these options is set. The scans, gates and numbering of candidates are theirs; the per-target
 * gain and output are VectorLeafReg's, which the CPU search uses too.
 */
#ifdef USE_CUDA

#include <Falcata/cuda/cuda_algorithms.hpp>

#include <algorithm>
#include <type_traits>

#include "cuda_best_split_finder.hpp"
#include "cuda_best_split_finder_common.cuh"
#include "cuda_best_split_finder_kernels.cuh"
#include "../vector_leaf_cat_sort.hpp"
#include "cuda_histogram_constructor.hpp"
#include "../vector_leaf_reg.hpp"

namespace Falcata {

namespace {

constexpr int kMaxVectorTargets = 16;
constexpr int kMaxVectorPlanes = 2 * kMaxVectorTargets;  // with a Hessian plane for every target
constexpr unsigned int kRowStride = NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER + 1;

/*! \brief how a histogram bin stores its gradient and hessian */
enum VectorRegHist : int {
  kHistFP64 = 0,     // two doubles
  kHistPacked16 = 1,  // int16 gradient, uint16 hessian in an int32
  kHistPacked32 = 2,  // int32 gradient, uint32 hessian in an int64
  kHistFP32 = 3,      // two floats (cuda_precision=fp32)
};

template <int HIST>
constexpr bool kIsQuantizedHist = HIST == kHistPacked16 || HIST == kHistPacked32;

/*! \brief the search's block-uniform settings, passed to the kernels by value */
struct VectorRegArgs {
  int num_targets;  // scored gradient planes
  int num_planes;   // num_targets, plus the planes that hold Hessians of single targets
  data_size_t min_data_in_leaf;
  double min_sum_hessian_in_leaf;
  double min_gain_to_split;
  double lambda_l2;
  double cat_smooth;
  double cat_l2;
  int max_cat_threshold;
  int min_data_per_group;
  VectorLeafReg reg;
  bool extra_trees;
  uint64_t extra_seed_key;
  int cat_random_search;
  int missing_policy;  // VectorMissingPolicy
  int missing_imputation_seed;
  uint64_t tree_id;    // trees grown before this one
  const score_t* grad_scales;     // quantized only
  const score_t* hess_scale;
  double hessian_ridge_quanta;
  const VectorLeafBounds* leaf_bounds;  // [leaf][plane], monotone constraints only
  double monotone_gain_factor;          // the leaf's monotone_penalty
  double plane_scale[kMaxVectorTargets];  // target_weights' factor on each plane's gradients
  int8_t plane_hessian[kMaxVectorTargets];  // the plane with target t's own Hessian, or -1: the shared one

  __device__ __forceinline__ VectorLeafReg PlaneReg(const int t) const { return reg.ForPlane(plane_scale[t]); }
};

// A bin's sums in the histogram's own units: the values themselves (fp64) or the integers, which doubles hold and add
// exactly.
template <int HIST>
__device__ __forceinline__ double BinGrad(const hist_t* hist, const unsigned int bin) {
  if constexpr (HIST == kHistFP64) {
    return hist[bin << 1];
  } else if constexpr (HIST == kHistFP32) {
    return reinterpret_cast<const float*>(hist)[bin << 1];
  } else if constexpr (HIST == kHistPacked16) {
    return static_cast<double>(static_cast<int16_t>(
      static_cast<uint32_t>(reinterpret_cast<const int32_t*>(hist)[bin]) >> 16));
  } else {
    return static_cast<double>(static_cast<int32_t>(
      static_cast<uint64_t>(reinterpret_cast<const int64_t*>(hist)[bin]) >> 32));
  }
}

template <int HIST>
__device__ __forceinline__ double BinHess(const hist_t* hist, const unsigned int bin) {
  if constexpr (HIST == kHistFP64) {
    return hist[(bin << 1) + 1];
  } else if constexpr (HIST == kHistFP32) {
    return reinterpret_cast<const float*>(hist)[(bin << 1) + 1];
  } else if constexpr (HIST == kHistPacked16) {
    return static_cast<double>(static_cast<uint32_t>(reinterpret_cast<const int32_t*>(hist)[bin]) & 0xffffu);
  } else {
    return static_cast<double>(static_cast<uint32_t>(
      static_cast<uint64_t>(reinterpret_cast<const int64_t*>(hist)[bin]) & 0xffffffffULL));
  }
}

/*! \brief the node, shared by the block's threads */
struct NodeShared {
  double parent_grad[kMaxVectorPlanes];  // histogram units
  double grad_scale[kMaxVectorPlanes];
  double winner_side[kMaxVectorPlanes];  // the winner's sums on the scanned side, histogram units
  double parent_output[kMaxVectorTargets];
  double parent_gain[kMaxVectorTargets];
  const hist_t* hist[kMaxVectorPlanes];
  double unlabelled;  // VectorLeafReg::UnlabelledHessian
  VectorLeafBounds bounds[kMaxVectorTargets];  // monotone constraints only
  double min_gain_shift;
  bool outputs_differ;  // the winner's children, for any target
};

/*! \brief one candidate's two children as the gain sees them (hessians include kEpsilon) */
struct Children {
  double side_hess;
  double other_hess;
  data_size_t side_count;
  data_size_t other_count;
};

template <bool MONOTONE>
__device__ __forceinline__ double CandidateGain(
    const VectorRegArgs& args, const NodeShared& node, const double* rows, const unsigned int pos,
    const Children& c, const double l2, const bool side_is_left, const int monotone_type) {
  double gain = 0.0;
  if constexpr (MONOTONE) {
    bool any_free = false;
    #pragma unroll 1
    for (int t = 0; t < args.num_targets; ++t) {
      const double side_units = rows[(1 + t) * kRowStride + pos];
      const double side = side_units * node.grad_scale[t];
      const double other = (node.parent_grad[t] - side_units) * node.grad_scale[t];
      const int h = args.plane_hessian[t];
      double side_hess = c.side_hess;
      double other_hess = c.other_hess;
      if (h >= 0) {
        const double units = rows[(1 + h) * kRowStride + pos];
        side_hess = units * node.grad_scale[h];
        other_hess = (node.parent_grad[h] - units) * node.grad_scale[h];
      }
      gain += args.PlaneReg(t).ConstrainedGain(
        side_is_left ? side : other, side_is_left ? side_hess : other_hess,
        side_is_left ? c.side_count : c.other_count,
        side_is_left ? other : side, side_is_left ? other_hess : side_hess,
        side_is_left ? c.other_count : c.side_count,
        l2, node.parent_output[t], node.parent_gain[t], h >= 0 ? node.unlabelled : -1.0, node.bounds[t], monotone_type,
        &any_free);
    }
    return any_free ? gain : kMinScore;
  } else {
    #pragma unroll 1
    for (int t = 0; t < args.num_targets; ++t) {
      const double side = rows[(1 + t) * kRowStride + pos];
      const VectorLeafReg reg = args.PlaneReg(t);
      const int h = args.plane_hessian[t];
      if (h >= 0) {
        const double side_hess = rows[(1 + h) * kRowStride + pos];
        gain += reg.GainOrUnlabelled(side * node.grad_scale[t], side_hess * node.grad_scale[h], node.unlabelled, l2,
                                     c.side_count, node.parent_output[t]) +
                reg.GainOrUnlabelled((node.parent_grad[t] - side) * node.grad_scale[t],
                                     (node.parent_grad[h] - side_hess) * node.grad_scale[h], node.unlabelled, l2,
                                     c.other_count, node.parent_output[t]);
        continue;
      }
      gain += reg.Gain(side * node.grad_scale[t], c.side_hess, l2, c.side_count, node.parent_output[t]) +
              reg.Gain((node.parent_grad[t] - side) * node.grad_scale[t], c.other_hess, l2, c.other_count,
                       node.parent_output[t]);
    }
    return gain;
  }
}

/*! \brief after WriteWinner, every lane: with all outputs at the max_delta_step cap or at a monotone bound a split
 *  changes nothing, and only rounding made its gain positive */
template <bool MONOTONE>
__device__ __forceinline__ void DropUnchangedWinner(
    const VectorRegArgs& args, const NodeShared& node, const bool any_found, CUDASplitInfo* out) {
  __syncthreads();
  if (threadIdx.x == 0 && any_found && (MONOTONE || args.reg.max_delta_step > 0.0) && !node.outputs_differ) {
    out->is_valid = false;
  }
}

/*! \brief lane t < num_planes writes plane t of the winner, whose sums are in node.winner_side; lane 0 also the split's
 *  shared fields */
template <int HIST, bool MONOTONE>
__device__ void WriteWinner(
    const VectorRegArgs& args, NodeShared& node, const double side_hess_units,
    const double total_hess_units, const Children& c, const bool side_is_left, const double l2, const double gain,
    const int monotone_type, CUDASplitInfo* out) {
  const int t = static_cast<int>(threadIdx.x);
  const int T = args.num_planes;
  const bool is_target = t < args.num_targets;
  const VectorLeafReg reg = args.PlaneReg(is_target ? t : 0);
  const double side_grad = node.winner_side[t];
  const double other_grad = node.parent_grad[t] - side_grad;
  const double left_units = side_is_left ? side_grad : other_grad;
  const double right_units = side_is_left ? other_grad : side_grad;
  const double left_grad = left_units * node.grad_scale[t];
  const double right_grad = right_units * node.grad_scale[t];
  const double left_hess = side_is_left ? c.side_hess : c.other_hess;
  const double right_hess = side_is_left ? c.other_hess : c.side_hess;
  const data_size_t left_count = side_is_left ? c.side_count : c.other_count;
  const data_size_t right_count = side_is_left ? c.other_count : c.side_count;
  double left_output = 0.0;
  double right_output = 0.0;
  const int own = is_target ? args.plane_hessian[t] : -1;
  bool one_unlabelled = false;
  if (own >= 0) {
    const double side = node.winner_side[own] * node.grad_scale[own];
    const double other = (node.parent_grad[own] - node.winner_side[own]) * node.grad_scale[own];
    one_unlabelled = (side <= node.unlabelled) != (other <= node.unlabelled);
    left_output = reg.OutputOrUnlabelled(left_grad, side_is_left ? side : other, node.unlabelled, l2, left_count,
                                         node.parent_output[t]);
    right_output = reg.OutputOrUnlabelled(right_grad, side_is_left ? other : side, node.unlabelled, l2, right_count,
                                          node.parent_output[t]);
  } else if (is_target) {
    left_output = reg.Output(left_grad, left_hess, l2, left_count, node.parent_output[t]);
    right_output = reg.Output(right_grad, right_hess, l2, right_count, node.parent_output[t]);
  }
  if constexpr (MONOTONE) {
    if (is_target) {
      node.bounds[t].Constrain(one_unlabelled ? 0 : monotone_type, node.parent_output[t], &left_output, &right_output);
    }
  }
  // under a constraint, a child without labels takes its output from the other one
  if (!(MONOTONE && one_unlabelled && monotone_type != 0) &&
      OutputsDiffer(left_output, right_output)) {
    node.outputs_differ = true;
  }
  double* payload = out->vec_payload;
  payload[kVecLeftSumGradients * T + t] = left_grad;
  payload[kVecRightSumGradients * T + t] = right_grad;
  payload[kVecLeftValue * T + t] = left_output;
  payload[kVecRightValue * T + t] = right_output;
  if (kIsQuantizedHist<HIST>) {
    payload[kVecLeftGradInt * T + t] = left_units;
    payload[kVecRightGradInt * T + t] = right_units;
  }
  if (t != 0) {
    return;
  }
  out->is_valid = true;
  out->gain = gain;
  out->num_vec_targets = T;
  out->left_sum_hessians = fmax(0.0, left_hess - kEpsilon);
  out->right_sum_hessians = fmax(0.0, right_hess - kEpsilon);
  out->left_count = left_count;
  out->right_count = right_count;
  out->left_sum_gradients = left_grad;
  out->right_sum_gradients = right_grad;
  out->left_value = left_output;
  out->right_value = right_output;
  out->left_gain = SplitGainMath::LeafGainGivenOutput<true, double>(
    left_grad, left_hess, reg.lambda_l1, l2, left_output);
  out->right_gain = SplitGainMath::LeafGainGivenOutput<true, double>(
    right_grad, right_hess, reg.lambda_l1, l2, right_output);
  if (kIsQuantizedHist<HIST>) {
    const double left_hess_units = side_is_left ? side_hess_units : total_hess_units - side_hess_units;
    const double right_hess_units = total_hess_units - left_hess_units;
    const auto pack = [](const double g, const double h) {
      return static_cast<int64_t>(
        (static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(g))) << 32) |
        static_cast<uint64_t>(static_cast<uint32_t>(h)));
    };
    out->left_sum_of_gradients_hessians = pack(left_units, left_hess_units);
    out->right_sum_of_gradients_hessians = pack(right_units, right_hess_units);
  }
}

// Categorical tasks: one-hot, or many-vs-many over the bins sorted by the summed gradient over the smoothed hessian.
// The gradients stay in histogram units, the hessians are scaled. sum_hessians holds 2 * kEpsilon for every histogram.
template <int HIST, bool MONOTONE>
__device__ void FindCategorical(
    const VectorRegArgs& args, NodeShared& node, const SplitFindTask* task, const uint64_t node_key,
    const double sum_hessians, const double total_hess_units, const double hess_scale, const data_size_t num_data,
    double* rows, double* gain_buffer, bool* found_buffer, uint32_t* index_buffer, CUDASplitInfo* out) {
  __shared__ uint32_t best_thread;
  __shared__ bool any_found;
  __shared__ int best_dir;
  __shared__ double best_gain;
  __shared__ double best_side_hess;
  __shared__ double best_side_hess_units;
  __shared__ data_size_t best_side_count;
  const int tid = static_cast<int>(threadIdx.x);
  const int T = args.num_planes;
  constexpr bool kQuantized = kIsQuantizedHist<HIST>;
  const double cnt_denom = CUDACountDenominator(sum_hessians);
  const double cnt_factor = kQuantized
      ? (total_hess_units > 0.0 ? static_cast<double>(num_data) / total_hess_units : 0.0)
      : (static_cast<double>(num_data) / cnt_denom);
  const double min_gain_shift = node.min_gain_shift;
  const int bin_start = 1 - task->mfb_offset;
  const int bin_end = task->num_bin - task->mfb_offset;
  const unsigned int hist_base = task->hist_offset;
  const int real_feature = args.extra_trees || args.cat_random_search > 0 ? task->real_feature_index : 0;
  if (tid == 0) {
    any_found = false;
  }
  bool found = false;
  double gain = min_gain_shift;
  Children c{0.0, 0.0, 0, 0};

  if (task->is_one_hot) {
    const int rand_bin = args.extra_trees ?
      1 + vector_leaf_key::Draw(args.extra_seed_key, node_key, real_feature, static_cast<int>(task->num_bin) - 1) : -1;
    if (tid >= bin_start && tid < bin_end && (!args.extra_trees || tid + task->mfb_offset == rand_bin)) {
      const unsigned int bin = hist_base + static_cast<unsigned int>(tid);
      const double hess_units = BinHess<HIST>(node.hist[0], bin);
      const double hess = hess_units * hess_scale;
      const data_size_t cnt = static_cast<data_size_t>(CUDARoundInt((kQuantized ? hess_units : hess) * cnt_factor));
      c = Children{hess + kEpsilon, sum_hessians - hess - kEpsilon, cnt, num_data - cnt};
      #pragma unroll 1
      for (int t = 0; t < T; ++t) {
        rows[(1 + t) * kRowStride + tid] = BinGrad<HIST>(node.hist[t], bin);
      }
      if (cnt >= args.min_data_in_leaf && hess >= args.min_sum_hessian_in_leaf &&
          c.other_count >= args.min_data_in_leaf && c.other_hess >= args.min_sum_hessian_in_leaf) {
        gain = CandidateGain<MONOTONE>(args, node, rows, static_cast<unsigned int>(tid), c, args.lambda_l2, true, 0);
        found = gain > min_gain_shift;
      }
    }
    __syncthreads();
    const uint32_t winner = ReduceBestGain(found ? gain : min_gain_shift, found, tid,
                                           gain_buffer, found_buffer, index_buffer);
    if (tid == 0) {
      best_thread = winner;
    }
    __syncthreads();
    if (found && tid == static_cast<int>(best_thread)) {
      out->num_cat_threshold = 1;
      *(out->cat_threshold) = static_cast<uint32_t>(tid + task->mfb_offset);
      out->default_left = false;
      best_gain = (gain - min_gain_shift) * task->penalty;
      best_side_hess = c.side_hess;
      best_side_count = c.side_count;
      any_found = true;
    }
    __syncthreads();
    if (any_found && tid < T) {
      node.winner_side[tid] = rows[(1 + tid) * kRowStride + best_thread];
    }
    __syncthreads();
    if (any_found && tid < T) {
      const Children best{best_side_hess, sum_hessians - best_side_hess, best_side_count,
                          num_data - best_side_count};
      WriteWinner<HIST, MONOTONE>(args, node, BinHess<HIST>(node.hist[0], hist_base + best_thread), total_hess_units,
                                  best, /*side_is_left=*/true, args.lambda_l2, best_gain, 0, out);
    }
    DropUnchangedWinner<MONOTONE>(args, node, any_found, out);
    return;
  }

  // Row 0 holds the sort keys, then the hessian prefix; rows 1..T hold regularized
  // mean gradients during sort-key computation, then the gradient prefixes.
  uint64_t* key_buffer = reinterpret_cast<uint64_t*>(rows);
  __shared__ int16_t sorted_bins[NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER];
  __shared__ union {
    data_size_t count[NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER];
    double cov[kVectorCatSortMaxTargets * kVectorCatSortMaxTargets];
  } count_cov_union;
  data_size_t* count_prefix = count_cov_union.count;
  __shared__ double cat_u[kVectorCatSortMaxTargets];
  __shared__ double cat_max_abs[kVectorCatSortMaxTargets];
  __shared__ double cat_global_max_abs;
  __shared__ uint16_t used_buffer[WARPSIZE];
  __shared__ int used_bin;
  __shared__ int finite_used_bin;
  const double l2 = args.lambda_l2 + args.cat_l2;
  uint16_t is_used = 0;
  uint16_t is_finite = 0;
  uint64_t sort_key = kOrderedUint64Invalid;
  const int sortable_bin_end = min(bin_end, static_cast<int>(blockDim.x));
  if (tid >= bin_start && tid < sortable_bin_end) {
    const unsigned int bin = hist_base + static_cast<unsigned int>(tid);
    const double hess_units = BinHess<HIST>(node.hist[0], bin);
    const double hess = hess_units * hess_scale;
    if (CUDARoundInt((kQuantized ? hess_units : hess) * cnt_factor) >= args.cat_smooth && hess + args.cat_smooth > 0.0) {
      is_used = 1;
    }
  }
  const int num_used = ShuffleReduceSum<uint16_t>(is_used, used_buffer, blockDim.x);
  if (tid == 0) {
    used_bin = num_used;
  }
  __syncthreads();
  if (used_bin == 0) {
    return;
  }
  if (args.cat_random_search > 0) {
    // the candidates in bin order; is_used is still in the lanes
    rows[tid] = is_used ? 1.0 : 0.0;
    __syncthreads();
    if (tid == 0) {
      int n = 0;
      for (int i = bin_start; i < min(bin_end, static_cast<int>(blockDim.x)); ++i) {
        if (rows[i] != 0.0) {
          sorted_bins[n++] = static_cast<int16_t>(i);
        }
      }
    }
    __syncthreads();
    const int num_candidates = used_bin;
    const int max_size = min(args.max_cat_threshold, (num_candidates + 1) / 2);
    const data_size_t min_count = max(args.min_data_in_leaf, static_cast<data_size_t>(args.min_data_per_group));
    const auto subset_of = [&](const int trial) {
      return vector_leaf_key::CategorySubset(args.extra_seed_key, node_key, real_feature, trial, num_candidates,
                                             max_size);
    };
    int trial_of_gain = 0;
    double trial_hess = 0.0;
    data_size_t trial_count = 0;
    for (int trial = tid; max_size > 0 && trial < args.cat_random_search; trial += static_cast<int>(blockDim.x)) {
      auto subset = subset_of(trial);
      double hess_raw = 0.0;
      double hess_units_sum = 0.0;
      #pragma unroll 1
      for (int t = 0; t < T; ++t) {
        rows[(1 + t) * kRowStride + tid] = 0.0;
      }
      for (int i = 0; !subset.Done(); ++i) {
        if (!subset.Take()) {
          continue;
        }
        const unsigned int bin = hist_base + static_cast<unsigned int>(sorted_bins[i]);
        const double bin_hess_units = BinHess<HIST>(node.hist[0], bin);
        const double bin_hess = bin_hess_units * hess_scale;
        hess_units_sum += bin_hess_units;
        hess_raw += bin_hess;
        #pragma unroll 1
        for (int t = 0; t < T; ++t) {
          rows[(1 + t) * kRowStride + tid] += BinGrad<HIST>(node.hist[t], bin);
        }
      }
      const double hess = hess_raw + kEpsilon;
      const data_size_t cnt = static_cast<data_size_t>(
          CUDARoundInt((kQuantized ? hess_units_sum : hess_raw) * cnt_factor));
      const Children cand{hess, sum_hessians - hess, cnt, num_data - cnt};
      if (cnt < min_count || cand.other_count < min_count || hess < args.min_sum_hessian_in_leaf ||
          cand.other_hess < args.min_sum_hessian_in_leaf) {
        continue;
      }
      const double cand_gain =
        CandidateGain<MONOTONE>(args, node, rows, static_cast<unsigned int>(tid), cand, l2, true, 0);
      if (cand_gain > gain) {
        gain = cand_gain;
        found = true;
        trial_of_gain = trial;
        trial_hess = hess;
        trial_count = cnt;
      }
    }
    __syncthreads();
    // equal gains: the first trial, as on the CPU
    const uint32_t winner = ReduceBestGain(gain, found, static_cast<uint32_t>(trial_of_gain), gain_buffer,
                                           found_buffer, index_buffer);
    if (tid == 0) {
      best_thread = winner;
    }
    __syncthreads();
    if (found && trial_of_gain == static_cast<int>(best_thread)) {
      auto subset = subset_of(trial_of_gain);
      int n = 0;
      for (int i = 0; !subset.Done(); ++i) {
        if (subset.Take()) {
          (out->cat_threshold)[n++] = sorted_bins[i] + task->mfb_offset;
        }
      }
      out->num_cat_threshold = n;
      out->default_left = false;
      best_gain = (gain - min_gain_shift) * task->penalty;
      best_side_hess = trial_hess;
      best_side_count = trial_count;
      any_found = true;
    }
    __syncthreads();
    if (any_found && tid < T) {
      double side_grad = 0.0;
      double side_hess_units = 0.0;
      auto subset = subset_of(static_cast<int>(best_thread));
      for (int i = 0; !subset.Done(); ++i) {
        if (subset.Take()) {
          const unsigned int bin = hist_base + static_cast<unsigned int>(sorted_bins[i]);
          side_grad += BinGrad<HIST>(node.hist[tid], bin);
          side_hess_units += BinHess<HIST>(node.hist[0], bin);
        }
      }
      node.winner_side[tid] = side_grad;
      if (tid == 0) {
        best_side_hess_units = side_hess_units;
      }
    }
    __syncthreads();
    if (any_found && tid < T) {
      const Children best{best_side_hess, sum_hessians - best_side_hess, best_side_count, num_data - best_side_count};
      WriteWinner<HIST, MONOTONE>(args, node, best_side_hess_units, total_hess_units, best,
                                  /*side_is_left=*/true, l2, best_gain, 0, out);
    }
    DropUnchangedWinner<MONOTONE>(args, node, any_found, out);
    return;
  }
  if (is_used) {
    const unsigned int bin = hist_base + static_cast<unsigned int>(tid);
    const double hess = BinHess<HIST>(node.hist[0], bin) * hess_scale;
    const double shared_denom = hess + args.cat_smooth;
    if (args.num_targets <= 1) {
      const double grad = BinGrad<HIST>(node.hist[0], bin) * node.grad_scale[0];
      const int h = args.plane_hessian[0];
      double sort_val = 0.0;
      if (h >= 0) {
        const double own_hess = BinGrad<HIST>(node.hist[h], bin) * node.grad_scale[h];
        sort_val = grad / (fmax(own_hess, 0.0) + args.cat_smooth + kEpsilon);
      } else {
        sort_val = grad / shared_denom;
      }
      sort_key = DoubleBitsToOrderedUint64WithNaN(static_cast<uint64_t>(__double_as_longlong(sort_val)));
    } else {
      bool all_finite = true;
      #pragma unroll 1
      for (int t = 0; t < args.num_targets; ++t) {
        const double grad = BinGrad<HIST>(node.hist[t], bin) * node.grad_scale[t];
        const int h = args.plane_hessian[t];
        double v = 0.0;
        if (h >= 0) {
          const double own_hess = BinGrad<HIST>(node.hist[h], bin) * node.grad_scale[h];
          v = grad / (fmax(own_hess, 0.0) + args.cat_smooth + kEpsilon);
        } else {
          v = grad / shared_denom;
        }
        rows[(1 + t) * kRowStride + tid] = v;
        if (!isfinite(v)) {
          all_finite = false;
        }
      }
      is_finite = all_finite ? 1 : 0;
    }
  }
  if (args.num_targets > 1) {
    sorted_bins[tid] = static_cast<int16_t>(is_finite);
    const int local_finite = ShuffleReduceSum<uint16_t>(is_finite, used_buffer, blockDim.x);
    if (tid == 0) {
      finite_used_bin = local_finite;
    }
    __syncthreads();
    if (finite_used_bin <= 1) {
      if (is_used) {
        const double sort_val = is_finite ? 0.0 : nan("");
        sort_key = DoubleBitsToOrderedUint64WithNaN(static_cast<uint64_t>(__double_as_longlong(sort_val)));
      }
    } else {
      if (tid < args.num_targets) {
        double* row_t = rows + (1 + tid) * kRowStride;
        double sum = 0.0;
        for (int b = bin_start; b < sortable_bin_end; ++b) {
          if (sorted_bins[b] != 0) {
            sum += row_t[b];
          }
        }
        const double mk = sum / static_cast<double>(finite_used_bin);
        double local_max = 0.0;
        for (int b = bin_start; b < sortable_bin_end; ++b) {
          if (sorted_bins[b] != 0) {
            const double d = row_t[b] - mk;
            row_t[b] = d;
            const double a = fabs(d);
            if (a > local_max) {
              local_max = a;
            }
          }
        }
        cat_max_abs[tid] = local_max;
      }
      __syncthreads();
      if (tid == 0) {
        double gmax = 0.0;
        for (int t = 0; t < args.num_targets; ++t) {
          if (cat_max_abs[t] > gmax) {
            gmax = cat_max_abs[t];
          }
        }
        cat_global_max_abs = gmax;
      }
      __syncthreads();
      if (!(cat_global_max_abs > 0.0) || !isfinite(cat_global_max_abs)) {
        if (is_used) {
          const double sort_val = is_finite ? 0.0 : nan("");
          sort_key = DoubleBitsToOrderedUint64WithNaN(static_cast<uint64_t>(__double_as_longlong(sort_val)));
        }
      } else {
        if (tid < args.num_targets) {
          const double inv_max = 1.0 / cat_global_max_abs;
          const int a = tid;
          const double* row_a = rows + (1 + a) * kRowStride;
          for (int col = a; col < args.num_targets; ++col) {
            const double* row_col = rows + (1 + col) * kRowStride;
            double acc = 0.0;
            for (int b = bin_start; b < sortable_bin_end; ++b) {
              if (sorted_bins[b] != 0) {
                acc += VecCatMul(VecCatMul(row_a[b], inv_max), VecCatMul(row_col[b], inv_max));
              }
            }
            count_cov_union.cov[a * args.num_targets + col] = acc;
            count_cov_union.cov[col * args.num_targets + a] = acc;
          }
        }
        __syncthreads();
        if (tid == 0) {
          ComputeVectorCatSortDirection(count_cov_union.cov, args.num_targets, cat_u);
        }
        __syncthreads();
        if (is_used) {
          double sort_val = nan("");
          if (is_finite) {
            sort_val = 0.0;
            #pragma unroll 1
            for (int t = 0; t < args.num_targets; ++t) {
              sort_val += VecCatMul(rows[(1 + t) * kRowStride + tid], cat_u[t]);
            }
          }
          sort_key = DoubleBitsToOrderedUint64WithNaN(static_cast<uint64_t>(__double_as_longlong(sort_val)));
        }
      }
    }
    __syncthreads();
  }
  // stable, as the CPU search: equal keys do not mean equal gradients per target
  BitonicArgSortKeyVal_1024<uint64_t, int16_t, true, true>(
    sort_key, static_cast<int16_t>(tid), key_buffer, sorted_bins, static_cast<int16_t>(sortable_bin_end));
  const int num_thresholds = min(used_bin, min(args.max_cat_threshold, (used_bin + 1) / 2));
  const int rand_index = args.extra_trees ?
    vector_leaf_key::Draw(args.extra_seed_key, node_key, real_feature, num_thresholds - 1) : -1;

  int dir_of_gain = 0;
  double side_hess = 0.0;
  data_size_t side_count = 0;
  for (int dir = 0; dir < 2; ++dir) {
    double hess_units_val = 0.0;
    const bool in_scan = tid < num_thresholds;
    unsigned int bin = 0;
    if (in_scan) {
      bin = hist_base + static_cast<unsigned int>(sorted_bins[dir == 0 ? tid : used_bin - 1 - tid]);
      hess_units_val = BinHess<HIST>(node.hist[0], bin);
    }
    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
      rows[(1 + t) * kRowStride + tid] = in_scan ? BinGrad<HIST>(node.hist[t], bin) : 0.0;
    }
    rows[tid] = hess_units_val;
    __syncthreads();
    if (tid <= T) {
      double* row = rows + tid * kRowStride;
      double acc = row[0];
      for (int i = 1; i < num_thresholds; ++i) {
        acc += row[i];
        row[i] = acc;
      }
    }
    __syncthreads();
    data_size_t left_count = 0;
    if (in_scan) {
      const double side_units = rows[tid];
      left_count = static_cast<data_size_t>(CUDARoundInt(side_units * cnt_factor));
      count_prefix[tid] = left_count;
      rows[tid] = side_units * hess_scale + kEpsilon;
    }
    __syncthreads();
    // the group rule is evaluated for every prefix; extra_trees then scores only its one
    if (in_scan && (!args.extra_trees || tid == rand_index) &&
        SequentialCategoricalGroupAccepted(rows, count_prefix, tid, num_thresholds, num_data, sum_hessians,
                                           args.min_data_in_leaf, args.min_sum_hessian_in_leaf,
                                           args.min_data_per_group)) {
      const Children cand{rows[tid], sum_hessians - rows[tid], left_count, num_data - left_count};
      const double cand_gain = CandidateGain<MONOTONE>(args, node, rows, static_cast<unsigned int>(tid), cand, l2, true, 0);
      if (cand_gain > gain) {
        gain = cand_gain;
        found = true;
        dir_of_gain = dir;
        side_hess = cand.side_hess;
        side_count = left_count;
      }
    }
    __syncthreads();
  }
  // equal gains: the CPU search tries every prefix of the first direction before the second direction's
  const uint32_t scan_position = static_cast<uint32_t>(dir_of_gain) * blockDim.x + static_cast<uint32_t>(tid);
  const uint32_t winner = ReduceBestGain(gain, found, scan_position, gain_buffer, found_buffer, index_buffer);
  if (tid == 0) {
    best_thread = winner % blockDim.x;
  }
  __syncthreads();
  if (found && tid == static_cast<int>(best_thread)) {
    out->num_cat_threshold = tid + 1;
    for (int i = 0; i <= tid; ++i) {
      (out->cat_threshold)[i] = sorted_bins[dir_of_gain == 0 ? i : used_bin - 1 - i] + task->mfb_offset;
    }
    out->default_left = false;
    best_dir = dir_of_gain;
    best_gain = (gain - min_gain_shift) * task->penalty;
    best_side_hess = side_hess;
    best_side_count = side_count;
    any_found = true;
  }
  __syncthreads();
  if (any_found && tid < T) {
    // the rows hold the second direction's prefixes: refold the winner's
    double side_grad = 0.0;
    double side_hess_units = 0.0;
    for (int i = 0; i <= static_cast<int>(best_thread); ++i) {
      const int b = sorted_bins[best_dir == 0 ? i : used_bin - 1 - i];
      side_grad += BinGrad<HIST>(node.hist[tid], hist_base + static_cast<unsigned int>(b));
      side_hess_units += BinHess<HIST>(node.hist[0], hist_base + static_cast<unsigned int>(b));
    }
    node.winner_side[tid] = side_grad;
    if (tid == 0) {
      best_side_hess_units = side_hess_units;
    }
  }
  __syncthreads();
  if (any_found && tid < T) {
    const Children best{best_side_hess, sum_hessians - best_side_hess, best_side_count, num_data - best_side_count};
    WriteWinner<HIST, MONOTONE>(args, node, best_side_hess_units, total_hess_units, best, /*side_is_left=*/true, l2,
                                best_gain, 0, out);
  }
  DropUnchangedWinner<MONOTONE>(args, node, any_found, out);
}

// missing_value_policy: one task per feature searches every threshold, with the node's missing values on the side of the
// bin that stands for them (ImputedBin). sum_hessians holds 2 * kEpsilon for every histogram.
template <int HIST, bool MONOTONE>
__device__ void FindLocalImputation(
    const VectorRegArgs& args, NodeShared& node, const SplitFindTask* task, const uint64_t node_key,
    const double sum_hessians, const double total_hess_units, const double hess_scale, const data_size_t num_data,
    double* rows, double* gain_buffer, bool* found_buffer, uint32_t* index_buffer, CUDASplitInfo* out) {
  __shared__ double missing[1 + kMaxVectorPlanes];  // the missing bin of each row
  __shared__ double imputed_bin;
  __shared__ double observed_hess;
  __shared__ bool any_observed;
  __shared__ bool any_found;
  __shared__ uint32_t best_thread;
  __shared__ double best_gain;
  __shared__ data_size_t best_count;
  const int tid = static_cast<int>(threadIdx.x);
  const int T = args.num_planes;
  const int num_bin = static_cast<int>(task->num_bin);
  const int offset = static_cast<int>(task->mfb_offset);
  if (tid == 0) {
    any_observed = false;
    any_found = false;
  }
  if (num_bin <= 2) {
    return;
  }
  const bool zero_missing = task->skip_default_bin;
  const int missing_bin = zero_missing ? static_cast<int>(task->default_bin) : num_bin - 1;
  // a full-width feature has one bin more than the block has lanes
  for (int b = tid; b < num_bin; b += static_cast<int>(blockDim.x)) {
    const unsigned int bin = task->hist_offset + static_cast<unsigned int>(max(b - offset, 0));
    rows[b] = b >= offset ? BinHess<HIST>(node.hist[0], bin) : 0.0;
    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
      rows[(1 + t) * kRowStride + b] = b >= offset ? BinGrad<HIST>(node.hist[t], bin) : 0.0;
    }
  }
  __syncthreads();
  if (tid <= T) {
    double* row = rows + tid * kRowStride;
    if (offset == 1) {
      double rest = tid == 0 ? (kIsQuantizedHist<HIST> ? total_hess_units : total_hess_units - 2 * kEpsilon) :
        node.parent_grad[tid - 1];
      for (int b = 1; b < num_bin; ++b) {
        rest -= row[b];
      }
      row[0] = tid == 0 ? fmax(0.0, rest) : rest;
    }
    missing[tid] = row[missing_bin];
    if (tid == 0) {
      double bin = 0.0;
      double observed = 0.0;
      any_observed = ImputedBin([row, hess_scale](const int b) { return row[b] * hess_scale; }, num_bin, missing_bin,
                                args.missing_policy, args.missing_imputation_seed, args.tree_id, num_data,
                                task->real_feature_index, kIsQuantizedHist<HIST>, &bin, &observed);
      imputed_bin = bin;
      observed_hess = observed;
    }
    double acc = 0.0;
    for (int b = 0; b < num_bin; ++b) {
      acc += b == missing_bin ? 0.0 : row[b];
      row[b] = acc;
    }
  }
  __syncthreads();
  if (!any_observed) {
    return;
  }
  constexpr bool kQuantized = kIsQuantizedHist<HIST>;
  const int num_thresholds = num_bin - (zero_missing ? 1 : 2);
  const double cnt_denom = CUDACountDenominator(sum_hessians);
  const double cnt_factor = kQuantized
      ? (total_hess_units > 0.0 ? static_cast<double>(num_data) / total_hess_units : 0.0)
      : (static_cast<double>(num_data) / cnt_denom);
  const bool missing_left = static_cast<double>(tid) >= imputed_bin;
  bool found = false;
  double gain = node.min_gain_shift;
  data_size_t left_count = 0;
  const auto children = [&](const double left_units, const data_size_t count) {
    const double left_hess = left_units * hess_scale + kEpsilon;
    return Children{left_hess, sum_hessians - left_hess, count, num_data - count};
  };
  if (tid < num_thresholds &&
      (!args.extra_trees || tid == vector_leaf_key::Draw(args.extra_seed_key, node_key, task->real_feature_index,
                                                         num_thresholds))) {
    const double left_observed = rows[tid] * hess_scale;
    if (left_observed > kEpsilon && observed_hess - left_observed > kEpsilon) {
      if (missing_left) {
        #pragma unroll 1
        for (int r = 0; r <= T; ++r) {
          rows[r * kRowStride + tid] += missing[r];
        }
      }
      left_count = static_cast<data_size_t>(CUDARoundInt(rows[tid] * cnt_factor));
      const Children c = children(rows[tid], left_count);
      if (left_count >= args.min_data_in_leaf && c.other_count >= args.min_data_in_leaf &&
          c.side_hess >= args.min_sum_hessian_in_leaf && c.other_hess >= args.min_sum_hessian_in_leaf) {
        gain = CandidateGain<MONOTONE>(args, node, rows, static_cast<unsigned int>(tid), c, args.lambda_l2, true,
                                       task->monotone_type);
        found = gain > node.min_gain_shift;
      }
    }
  }
  __syncthreads();
  const uint32_t winner = ReduceBestGain(found ? gain : node.min_gain_shift, found, static_cast<uint32_t>(tid),
                                         gain_buffer, found_buffer, index_buffer);
  if (tid == 0) {
    best_thread = winner;
  }
  __syncthreads();
  if (found && tid == static_cast<int>(best_thread)) {
    out->threshold = static_cast<uint32_t>(tid);
    out->default_left = missing_left;
    out->num_cat_threshold = 0;
    best_gain = (gain - node.min_gain_shift) * task->penalty;
    if (MONOTONE && task->monotone_type != 0) {
      best_gain *= args.monotone_gain_factor;
    }
    best_count = left_count;
    any_found = true;
  }
  __syncthreads();
  if (any_found && tid < T) {
    node.winner_side[tid] = rows[(1 + tid) * kRowStride + best_thread];
  }
  __syncthreads();
  if (any_found && tid < T) {
    const double side_units = rows[best_thread];
    WriteWinner<HIST, MONOTONE>(args, node, side_units, total_hess_units,
                                children(side_units, best_count), /*side_is_left=*/true, args.lambda_l2, best_gain,
                                task->monotone_type, out);
  }
  DropUnchangedWinner<MONOTONE>(args, node, any_found, out);
}

// One (leaf, feature task). leaf_planes: the leaf's num_planes structs (target t's gradient sum, output and histogram
// plane; plane 0's hessian is the shared one; the planes after the targets hold single targets' hessians as gradients).
template <int HIST, bool HAS_CAT, bool MONOTONE>
__device__ void FindBestSplitVectorReg(
    const VectorRegArgs& args_in, const CUDALeafSplitsStruct* leaf_planes, const SplitFindTask* task,
    const uint64_t node_key, const data_size_t num_data, CUDASplitInfo* out) {
  constexpr bool kQuantized = kIsQuantizedHist<HIST>;
  // row 0: hessian prefix, rows 1..T: gradient prefixes, in histogram units; row T+1: see seeded_row
  extern __shared__ double rows[];
  __shared__ NodeShared node;
  __shared__ double gain_buffer[WARPSIZE];
  __shared__ bool found_buffer[WARPSIZE];
  __shared__ uint32_t index_buffer[WARPSIZE];
  __shared__ uint32_t best_thread;
  __shared__ bool any_found;
  __shared__ double best_gain;
  __shared__ data_size_t best_count;
  VectorRegArgs args = args_in;
  const int T = args.num_planes;
  const unsigned int tid = threadIdx.x;
  const double hess_scale = kQuantized ? static_cast<double>(*args.hess_scale) : 1.0;
  if (kQuantized && args.hessian_ridge_quanta > 0.0) {
    args.lambda_l2 += args.hessian_ridge_quanta * hess_scale;
  }
  const double total_hess = kQuantized ?
    static_cast<double>(static_cast<int32_t>(leaf_planes[0].sum_of_gradients_hessians & 0xffffffffLL)) :
    leaf_planes[0].sum_of_hessians + 2 * kEpsilon;
  const double sum_hessians = total_hess * hess_scale;
  const double cnt_denom = CUDAVectorCountDenominator(leaf_planes[0].sum_of_hessians);
  const double cnt_factor = kQuantized
      ? (total_hess > 0.0 ? static_cast<double>(num_data) / total_hess : 0.0)
      : (static_cast<double>(num_data) / cnt_denom);

  if (tid < static_cast<unsigned int>(T)) {
    const CUDALeafSplitsStruct& plane = leaf_planes[tid];
    const double grad_scale = kQuantized ? static_cast<double>(args.grad_scales[tid]) : 1.0;
    const double grad = kQuantized ?
      static_cast<double>(static_cast<int32_t>(static_cast<uint64_t>(plane.sum_of_gradients_hessians) >> 32)) :
      plane.sum_of_gradients;
    node.parent_grad[tid] = grad;
    node.grad_scale[tid] = grad_scale;
    node.hist[tid] = plane.hist_in_leaf;
    if (tid < static_cast<unsigned int>(args.num_targets)) {
      node.parent_output[tid] = plane.leaf_value;
      if constexpr (MONOTONE) {
        node.bounds[tid] = args.leaf_bounds[static_cast<size_t>(leaf_planes[0].leaf_index) * T + tid];
      }
    }
  }
  if (tid == 0) {
    node.unlabelled = VectorLeafReg::UnlabelledHessian(sum_hessians);
  }
  __syncthreads();
  if (tid < static_cast<unsigned int>(args.num_targets)) {
    const VectorLeafReg reg = args.PlaneReg(static_cast<int>(tid));
    const double grad = node.parent_grad[tid] * node.grad_scale[tid];
    const int own = args.plane_hessian[tid];
    const double hess = own >= 0 ? node.parent_grad[own] * node.grad_scale[own] : sum_hessians;
    if (own >= 0 && hess <= node.unlabelled) {
      node.parent_gain[tid] = 0.0;
    } else {
      node.parent_gain[tid] = (HAS_CAT && task->is_categorical) ?
        reg.CategoricalParentGain(grad, hess, args.lambda_l2, num_data, node.parent_output[tid]) :
        reg.Gain(grad, hess, args.lambda_l2, num_data, node.parent_output[tid]);
    }
  }
  __syncthreads();
  if (tid == 0) {
    double shift = args.min_gain_to_split;
    for (int t = 0; t < args.num_targets; ++t) {
      shift += node.parent_gain[t];
    }
    node.min_gain_shift = shift;
    node.outputs_differ = false;
    out->is_valid = false;
    any_found = false;
  }
  __syncthreads();
  if constexpr (HAS_CAT) {
    if (task->is_categorical) {
      FindCategorical<HIST, MONOTONE>(args, node, task, node_key,
                                      kQuantized ? sum_hessians + 2 * kEpsilon : sum_hessians, total_hess, hess_scale,
                                      num_data, rows, gain_buffer, found_buffer, index_buffer, out);
      return;
    }
  }

  if (args.missing_policy != kMissingDefaultDirection &&
      (task->skip_default_bin || task->na_as_missing || task->has_missing)) {
    if (!task->reverse) {  // the feature's other task finds nothing
      FindLocalImputation<HIST, MONOTONE>(args, node, task, node_key,
                                          kQuantized ? sum_hessians + 2 * kEpsilon : sum_hessians, total_hess,
                                          hess_scale, num_data, rows, gain_buffer, found_buffer, index_buffer, out);
    }
    return;
  }

  // the numerical scan: position tid of the task's direction (see FindBestSplitsVectorInner)
  const bool reverse = task->reverse;
  const unsigned int num_bin = task->num_bin;
  const unsigned int mfb_offset = task->mfb_offset;
  const unsigned int num_stored = num_bin - mfb_offset;
  const unsigned int na = task->na_as_missing ? 1u : 0u;
  // Bin 0 is not stored when it is the most frequent one; a forward scan needs it, unless it holds the missing values
  // (zero_as_missing), which the scan leaves out. Lane i then stands for bin i.
  const bool restore_head = !reverse && mfb_offset == 1u && (na != 0u || (task->skip_default_bin && task->default_bin != 0u));
  const bool skip_sum = task->skip_default_bin &&
    (reverse ? static_cast<int>(num_bin - 1 - tid) : static_cast<int>(restore_head ? tid : tid + mfb_offset)) ==
      static_cast<int>(task->default_bin);
  int read_bin = -1;
  if (reverse) {
    if (tid >= na && tid < num_stored && !skip_sum) {
      read_bin = static_cast<int>(num_stored - 1 - tid);
    }
  } else if (restore_head) {
    if (tid > 0 && tid < num_bin) {  // the skipped bin too: bin 0 is the total minus every stored bin
      read_bin = static_cast<int>(tid) - 1;
    }
  } else if (tid < num_stored && !skip_sum) {
    read_bin = static_cast<int>(tid);
  }
  const unsigned int bin = task->hist_offset + static_cast<unsigned int>(max(read_bin, 0));
  const double bin_hess = read_bin >= 0 ? BinHess<HIST>(node.hist[0], bin) : 0.0;
  #pragma unroll 1
  for (int t = 0; t < T; ++t) {
    rows[(1 + t) * kRowStride + tid] = read_bin >= 0 ? BinGrad<HIST>(node.hist[t], bin) : 0.0;
  }
  rows[tid] = bin_hess;
  // The hessian prefix from kEpsilon, for the gains; row 0 starts from 0, for the row counts (see
  // serial_vector_leaf_reg.hpp). Quantized sums are exact and use row 0 for both.
  const unsigned int seeded_row = static_cast<unsigned int>(T) + 1u;
  if (!kQuantized) {
    rows[seeded_row * kRowStride + tid] = bin_hess;
  }
  // the last stored bin of a full-width feature does not fit the block's lanes
  const bool has_tail = restore_head && num_bin > blockDim.x;
  const unsigned int tail_bin = task->hist_offset + num_bin - 2u;
  __syncthreads();
  if (tid <= (kQuantized ? static_cast<unsigned int>(T) : seeded_row)) {
    const bool is_hess_row = tid == 0 || tid == seeded_row;
    double* row = rows + tid * kRowStride;
    const unsigned int bound = min(num_bin, blockDim.x);
    if (restore_head) {
      double missing = 0.0;
      if (!is_hess_row) {
        missing = node.parent_grad[tid - 1];
      } else if (kQuantized) {
        missing = total_hess;
      } else {
        missing = leaf_planes[0].sum_of_hessians;
      }
      for (unsigned int i = 1; i < bound; ++i) {
        missing -= row[i];
      }
      if (has_tail) {
        missing -= is_hess_row ? BinHess<HIST>(node.hist[0], tail_bin) : BinGrad<HIST>(node.hist[tid - 1], tail_bin);
      }
      row[0] = missing;
    }
    if (tid == seeded_row) {
      row[0] += kEpsilon;
    }
    double acc = row[0];
    const unsigned int skipped = restore_head && task->skip_default_bin ? task->default_bin : 0u;
    for (unsigned int i = 1; i < bound; ++i) {
      if (i != skipped) {
        acc += row[i];
      }
      row[i] = acc;
    }
  }
  __syncthreads();
  const data_size_t count_prefix = static_cast<data_size_t>(
      CUDARoundInt(rows[tid] * cnt_factor));

  // the children of the candidate at scan position pos
  const auto children = [&](const unsigned int pos, const data_size_t side_count) {
    Children c;
    const double side = kQuantized ? (rows[pos] * hess_scale) : rows[seeded_row * kRowStride + pos];
    const double other = kQuantized ? ((total_hess - rows[pos]) * hess_scale) : (sum_hessians - side);
    c.side_count = side_count;
    c.other_count = num_data - c.side_count;
    c.side_hess = side;
    c.other_hess = other;
    return c;
  };
  // quantized sums carry no kEpsilon: the gates see them as they are, the gain and the outputs add it
  const auto with_epsilon = [](Children c) {
    if (kQuantized) {
      c.side_hess += kEpsilon;
      c.other_hess += kEpsilon;
    }
    return c;
  };
  const bool in_range = !skip_sum &&
    (reverse ? (tid >= na && tid + 2u <= num_bin) : (tid + 2u <= (restore_head ? num_bin : num_stored)));
  bool found = false;
  double gain = kMinScore;
  const uint32_t threshold = reverse ? num_bin - 2u - tid : (restore_head ? tid : tid + mfb_offset);
  if (in_range) {
    const Children c = children(tid, count_prefix);
    bool candidate = c.side_hess >= args.min_sum_hessian_in_leaf && c.other_hess >= args.min_sum_hessian_in_leaf &&
      c.side_count >= args.min_data_in_leaf && c.other_count >= args.min_data_in_leaf;
    if (candidate && args.extra_trees) {
      candidate = static_cast<int>(threshold) == vector_leaf_key::Draw(
        args.extra_seed_key, node_key, task->real_feature_index,
        static_cast<int>(num_bin) - 2);
    }
    if (candidate) {
      const double current = CandidateGain<MONOTONE>(args, node, rows, tid, with_epsilon(c), args.lambda_l2, !reverse,
                                                    task->monotone_type);
      if (current > node.min_gain_shift) {
        found = true;
        gain = current - node.min_gain_shift;
      }
    }
  }
  __syncthreads();
  const uint32_t winner = ReduceBestThresholdGain<double>(gain, found, tid, gain_buffer, found_buffer, index_buffer);
  if (tid == 0) {
    best_thread = winner;
  }
  __syncthreads();
  if (found && tid == best_thread) {
    out->threshold = threshold;
    out->default_left = task->assume_out_default_left;
    out->num_cat_threshold = 0;
    best_gain = gain * task->penalty;
    if (MONOTONE && task->monotone_type != 0) {
      best_gain *= args.monotone_gain_factor;
    }
    best_count = count_prefix;
    any_found = true;
  }
  __syncthreads();
  if (any_found && tid < static_cast<unsigned int>(T)) {
    node.winner_side[tid] = rows[(1 + tid) * kRowStride + best_thread];
  }
  __syncthreads();
  if (any_found && tid < static_cast<unsigned int>(T)) {
    const double side_units = rows[best_thread];
    WriteWinner<HIST, MONOTONE>(args, node, side_units, total_hess,
                      with_epsilon(children(best_thread, best_count)), /*side_is_left=*/!reverse, args.lambda_l2,
                      best_gain, task->monotone_type, out);
  }
  DropUnchangedWinner<MONOTONE>(args, node, any_found, out);
}

// blockIdx.x = task, .y = pair, .z = role (0 smaller, 1 larger leaf); the grid, gates and output slots of
// FindBestSplitsForLevelKernelVector. node_keys: per pair and role (extra_trees, cat_random_search). Trees with monotone constraints grow
// split by split, so they never get here.
template <bool QUANTIZED, bool HAS_CAT, bool FP32>
__global__ void FindBestSplitsForLevelKernelVectorReg(
    const VectorRegArgs args,
    const int8_t* is_feature_used_bytree,
    const int8_t* const* node_masks,
    const uint64_t* node_keys,
    const int num_tasks,
    const SplitFindTask* tasks,
    const int* used_task_indices,
    const CUDAHybridPairDescriptor* pair_descs,
    const CUDALeafSplitsStruct* plane_slab,
    CUDASplitInfo* cuda_best_split_info) {
  const unsigned int pair_index = blockIdx.y;
  const bool is_larger = blockIdx.z == 1;
  const CUDAHybridPairDescriptor* desc = pair_descs + pair_index;
  if (is_larger ? !desc->larger_valid : !desc->smaller_valid) {
    return;
  }
  const unsigned int slot = 2 * pair_index + (is_larger ? 1u : 0u);
  const CUDALeafSplitsStruct* leaf_planes = plane_slab + static_cast<size_t>(slot) * args.num_planes;
  const data_size_t num_data = is_larger ? desc->num_data_in_larger_leaf : desc->num_data_in_smaller_leaf;
  if (leaf_planes[0].leaf_index < 0 || num_data <= args.min_data_in_leaf ||
      leaf_planes[0].sum_of_hessians <= args.min_sum_hessian_in_leaf) {
    return;
  }
  const unsigned int task_index = used_task_indices == nullptr ?
    blockIdx.x : static_cast<unsigned int>(used_task_indices[blockIdx.x]);
  const SplitFindTask* task = tasks + task_index;
  CUDASplitInfo* out = cuda_best_split_info + pair_index * (2 * static_cast<unsigned int>(num_tasks)) +
    (is_larger ? task_index + num_tasks : task_index);
  const int8_t* is_feature_used = node_masks == nullptr ?
    is_feature_used_bytree : node_masks[leaf_planes[0].leaf_index];
  if (!is_feature_used[task->inner_feature_index]) {
    if (threadIdx.x == 0) {
      out->is_valid = false;
    }
    return;
  }
  const uint64_t node_key = node_keys == nullptr ? 0 : node_keys[slot];
  if constexpr (QUANTIZED) {
    if ((is_larger ? desc->larger_num_bits : desc->smaller_num_bits) <= 16) {
      FindBestSplitVectorReg<kHistPacked16, HAS_CAT, false>(args, leaf_planes, task, node_key, num_data, out);
    } else {
      FindBestSplitVectorReg<kHistPacked32, HAS_CAT, false>(args, leaf_planes, task, node_key, num_data, out);
    }
  } else {
    FindBestSplitVectorReg<FP32 ? kHistFP32 : kHistFP64, HAS_CAT, false>(args, leaf_planes, task, node_key, num_data, out);
  }
}

template <int HIST, bool HAS_CAT, bool MONOTONE>
__global__ void FindBestSplitsForLeafKernelVectorReg(
    const VectorRegArgs args,
    const int8_t* is_feature_used,
    const uint64_t node_key,
    const int num_tasks,
    const SplitFindTask* tasks,
    const CUDALeafSplitsStruct* leaf_planes,
    const bool is_larger,
    const data_size_t num_data,
    CUDASplitInfo* cuda_best_split_info) {
  const unsigned int task_index = blockIdx.x;
  const SplitFindTask* task = tasks + task_index;
  CUDASplitInfo* out = cuda_best_split_info + (is_larger ? task_index + num_tasks : task_index);
  if (!is_feature_used[task->inner_feature_index]) {
    if (threadIdx.x == 0) {
      out->is_valid = false;
    }
    return;
  }
  FindBestSplitVectorReg<HIST, HAS_CAT, MONOTONE>(args, leaf_planes, task, node_key, num_data, out);
}

}  // namespace

/*! \brief The search's dynamic shared memory. More than about 20 planes need more than the default 48 KB per block. */
static size_t VectorRegSharedBytes(const int num_planes, const bool quantized) {
  return static_cast<size_t>(num_planes + (quantized ? 1 : 2)) * kRowStride * sizeof(double);
}

/*! \brief Let a kernel of the search use that much, besides its fixed shared memory */
template <typename KERNEL>
static void AllowVectorRegSharedMemory(KERNEL* kernel, const size_t shared_bytes) {
  constexpr size_t kFixedBytes = 8192;
  if (!TryEnsureKernelMaxDynamicSharedMemory(reinterpret_cast<const void*>(kernel), shared_bytes + kFixedBytes)) {
    Log::Fatal("This GPU has too little shared memory per block to search the splits of this many targets with missing "
               "labels. Set sketch_method=top_k with sketch_outputs=8.");
  }
}

bool CUDABestSplitFinder::VectorUsesRegSearch() const {
  return vec_num_targets_ > vec_search_targets_ || lambda_l1_ > 0.0 || vec_search_max_delta_step_ > 0.0 ||
         path_smooth_ > static_cast<double>(kEpsilon) || extra_trees_ || vec_leaf_bounds_ != nullptr ||
         // Complementary category sets tie, and the per-node feature draws depend on which child is the left one: this
         // search breaks such ties as the CPU search does.
         (select_features_by_node_ && has_categorical_feature_) ||
         (cat_random_search_ > 0 && has_categorical_feature_) || missing_value_policy_ != 0 ||
         // the tuned quantized kernels scan numerical features only
         (use_quantized_grad_ && has_categorical_feature_);
}

// Takes the rows without a label for any target (shared Hessian 0) off the row counts of the descriptors.
// Grid: pairs x roles x kCountBlocks blocks per leaf.
__global__ void CountLabelledRowsKernel(CUDAHybridPairDescriptor* pair_descs, const score_t* __restrict__ row_hessians) {
  __shared__ data_size_t shared_count[WARPSIZE];
  CUDAHybridPairDescriptor* desc = pair_descs + blockIdx.x;
  const bool is_larger = blockIdx.y == 1;
  if (is_larger && desc->larger_leaf_index < 0) {
    return;
  }
  const CUDALeafSplitsStruct* leaf = is_larger ? desc->larger_struct : desc->smaller_struct;
  const data_size_t* rows = leaf->data_indices_in_leaf;
  const int64_t num_rows = leaf->num_data_in_leaf;
  const int64_t stride = static_cast<int64_t>(gridDim.z) * blockDim.x;
  data_size_t unlabelled = 0;
  for (int64_t i = static_cast<int64_t>(blockIdx.z) * blockDim.x + threadIdx.x; i < num_rows; i += stride) {
    unlabelled += row_hessians[rows[i]] == 0.0f ? 1 : 0;
  }
  unlabelled = ShuffleReduceSum<data_size_t>(unlabelled, shared_count, blockDim.x);
  if (threadIdx.x == 0 && unlabelled > 0) {
    atomicSub(is_larger ? &desc->num_data_in_larger_leaf : &desc->num_data_in_smaller_leaf, unlabelled);
  }
}

void CUDABestSplitFinder::LaunchCountLabelledRowsKernel(CUDAHybridPairDescriptor* pair_descs, const int num_pairs,
                                                        cudaStream_t stream) {
  constexpr unsigned int kCountBlocks = 32;
  CountLabelledRowsKernel<<<dim3(static_cast<unsigned int>(num_pairs), 2, kCountBlocks), 256, 0, stream>>>(
    pair_descs, vec_row_hessians_);
}

void CUDABestSplitFinder::LaunchFindBestSplitsForLevelKernelVectorReg(
    const CUDAHybridPairDescriptor* pair_descs, const int num_pairs, const CUDALeafSplitsStruct* plane_slab,
    const VectorQuantArgs& quant) {
  CHECK(vec_leaf_bounds_ == nullptr);
  const bool compact_tasks = num_used_tasks_ > 0 && num_used_tasks_ < num_tasks_;
  VectorRegArgs args{
    vec_search_targets_, vec_num_targets_, min_data_in_leaf_, min_sum_hessian_in_leaf_, min_gain_to_split_, lambda_l2_, cat_smooth_,
    cat_l2_, max_cat_threshold_, min_data_per_group_,
    VectorLeafReg{lambda_l1_, vec_search_max_delta_step_, path_smooth_},
    extra_trees_, vector_leaf_key::ExtraSeed(extra_seed_),
    cat_random_search_, missing_value_policy_, missing_imputation_seed_, vec_tree_id_,
    quant.grad_scales, quant.hess_scale, hessian_ridge_quanta_, nullptr, 1.0, {}, {}};
  std::copy(vec_plane_scales_.begin(), vec_plane_scales_.end(), args.plane_scale);
  std::copy(vec_plane_hessian_.begin(), vec_plane_hessian_.end(), args.plane_hessian);
  const dim3 grid(compact_tasks ? num_used_tasks_ : num_tasks_, num_pairs, 2);
  const size_t shared_bytes = VectorRegSharedBytes(vec_num_targets_, quant.active());
  const auto launch = [&](auto quantized, auto has_cat, auto fp32) {
    AllowVectorRegSharedMemory(
      &FindBestSplitsForLevelKernelVectorReg<decltype(quantized)::value, decltype(has_cat)::value,
                                             decltype(fp32)::value>, shared_bytes);
    FindBestSplitsForLevelKernelVectorReg<decltype(quantized)::value, decltype(has_cat)::value, decltype(fp32)::value>
      <<<grid, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, shared_bytes, cuda_streams_[0]>>>(
        args, cuda_is_feature_used_bytree_.RawDataReadOnly(), LevelNodeMaskTable(),
        (extra_trees_ || cat_random_search_ > 0) ? cuda_vec_level_node_keys_.RawDataReadOnly() : nullptr, num_tasks_,
        cuda_split_find_tasks_.RawDataReadOnly(),
        compact_tasks ? cuda_used_task_indices_.RawDataReadOnly() : nullptr, pair_descs, plane_slab,
        cuda_best_split_info_.RawData());
  };
  const auto launch_hist = [&](auto quantized) {
    if (has_categorical_feature_) {
      launch(quantized, std::true_type{}, std::false_type{});
    } else {
      launch(quantized, std::false_type{}, std::false_type{});
    }
  };
  if (quant.active()) {
    launch_hist(std::true_type{});
  } else if (hist_fp32_) {  // numerical data only
    launch(std::false_type{}, std::false_type{}, std::true_type{});
  } else {
    launch_hist(std::false_type{});
  }
}

void CUDABestSplitFinder::LaunchFindBestSplitsForLeafKernelVectorReg(
    const CUDALeafSplitsStruct* leaf_planes, const bool is_larger, const data_size_t num_data,
    const VectorQuantArgs& quant, cudaStream_t stream) {
  VectorRegArgs args{
    vec_search_targets_, vec_num_targets_, min_data_in_leaf_, min_sum_hessian_in_leaf_, min_gain_to_split_, lambda_l2_, cat_smooth_,
    cat_l2_, max_cat_threshold_, min_data_per_group_,
    VectorLeafReg{lambda_l1_, vec_search_max_delta_step_, path_smooth_},
    extra_trees_, vector_leaf_key::ExtraSeed(extra_seed_),
    cat_random_search_, missing_value_policy_, missing_imputation_seed_, vec_tree_id_,
    quant.grad_scales, quant.hess_scale, hessian_ridge_quanta_,
    vec_leaf_bounds_, vec_pair_monotone_factor_[is_larger ? 1 : 0], {}, {}};
  std::copy(vec_plane_scales_.begin(), vec_plane_scales_.end(), args.plane_scale);
  std::copy(vec_plane_hessian_.begin(), vec_plane_hessian_.end(), args.plane_hessian);
  const size_t shared_bytes = VectorRegSharedBytes(vec_num_targets_, quant.active());
  const auto launch_as = [&](auto hist, auto has_cat, auto monotone) {
    AllowVectorRegSharedMemory(
      &FindBestSplitsForLeafKernelVectorReg<decltype(hist)::value, decltype(has_cat)::value,
                                            decltype(monotone)::value>, shared_bytes);
    FindBestSplitsForLeafKernelVectorReg<decltype(hist)::value, decltype(has_cat)::value, decltype(monotone)::value>
      <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, shared_bytes, stream>>>(
        args, VectorLeafFeatureMask(is_larger), vec_pair_node_keys_[is_larger ? 1 : 0], num_tasks_,
        cuda_split_find_tasks_.RawDataReadOnly(), leaf_planes, is_larger, num_data, cuda_best_split_info_.RawData());
  };
  const auto launch_monotone = [&](auto hist, auto has_cat) {
    if (vec_leaf_bounds_ != nullptr) {
      launch_as(hist, has_cat, std::true_type{});
    } else {
      launch_as(hist, has_cat, std::false_type{});
    }
  };
  const auto launch = [&](auto hist) {
    if (has_categorical_feature_) {
      launch_monotone(hist, std::true_type{});
    } else {
      launch_monotone(hist, std::false_type{});
    }
  };
  if (hist_fp32_ && !quant.active()) {  // numerical data only
    launch_monotone(std::integral_constant<int, kHistFP32>{}, std::false_type{});
  } else if (!quant.active()) {
    launch(std::integral_constant<int, kHistFP64>{});
  } else if ((is_larger ? quant.larger_num_bits : quant.smaller_num_bits) <= 16) {
    launch(std::integral_constant<int, kHistPacked16>{});
  } else {
    launch(std::integral_constant<int, kHistPacked32>{});
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
