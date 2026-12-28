/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * The CUDA vector-leaf split search with lambda_l1, max_delta_step, path_smooth and extra_trees: one block per
 * (leaf role, feature task), for the per-pair and the per-level flows, over fp64 or quantized histograms. The tuned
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
#include "../vector_leaf_reg.hpp"

namespace Falcata {

namespace {

constexpr int kMaxVectorTargets = 16;
constexpr unsigned int kRowStride = NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER + 1;

/*! \brief how a histogram bin stores its gradient and hessian */
enum VectorRegHist : int {
  kHistFP64 = 0,     // two doubles
  kHistPacked16 = 1,  // int16 gradient, uint16 hessian in an int32
  kHistPacked32 = 2,  // int32 gradient, uint32 hessian in an int64
};

/*! \brief the search's block-uniform settings, passed to the kernels by value */
struct VectorRegArgs {
  int num_targets;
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
  const score_t* grad_scales;     // quantized only
  const score_t* hess_scale;
  double hessian_ridge_quanta;
};

// A bin's sums in the histogram's own units: the values themselves (fp64) or the integers, which doubles hold and add
// exactly.
template <int HIST>
__device__ __forceinline__ double BinGrad(const hist_t* hist, const unsigned int bin) {
  if constexpr (HIST == kHistFP64) {
    return hist[bin << 1];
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
  } else if constexpr (HIST == kHistPacked16) {
    return static_cast<double>(static_cast<uint32_t>(reinterpret_cast<const int32_t*>(hist)[bin]) & 0xffffu);
  } else {
    return static_cast<double>(static_cast<uint32_t>(
      static_cast<uint64_t>(reinterpret_cast<const int64_t*>(hist)[bin]) & 0xffffffffULL));
  }
}

/*! \brief the node, shared by the block's threads */
struct NodeShared {
  double parent_grad[kMaxVectorTargets];  // histogram units
  double grad_scale[kMaxVectorTargets];
  double parent_output[kMaxVectorTargets];
  double parent_gain[kMaxVectorTargets];
  const hist_t* hist[kMaxVectorTargets];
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

__device__ __forceinline__ double CandidateGain(
    const VectorRegArgs& args, const NodeShared& node, const double* rows, const unsigned int pos,
    const Children& c, const double l2) {
  double gain = 0.0;
  #pragma unroll 1
  for (int t = 0; t < args.num_targets; ++t) {
    const double side = rows[(1 + t) * kRowStride + pos];
    gain += args.reg.Gain(side * node.grad_scale[t], c.side_hess, l2, c.side_count, node.parent_output[t]) +
            args.reg.Gain((node.parent_grad[t] - side) * node.grad_scale[t], c.other_hess, l2, c.other_count,
                          node.parent_output[t]);
  }
  return gain;
}

/*! \brief after WriteWinner, every lane: with all outputs at the max_delta_step cap a split changes nothing, and only
 *  rounding made its gain positive */
__device__ __forceinline__ void DropUnchangedWinner(
    const VectorRegArgs& args, const NodeShared& node, const bool any_found, CUDASplitInfo* out) {
  __syncthreads();
  if (threadIdx.x == 0 && any_found && args.reg.max_delta_step > 0.0 && !node.outputs_differ) {
    out->is_valid = false;
  }
}

/*! \brief lane t < num_targets writes target t of the winner; lane 0 also the split's shared fields */
template <int HIST>
__device__ void WriteWinner(
    const VectorRegArgs& args, NodeShared& node, const double side_grad, const double side_hess_units,
    const double total_hess_units, const Children& c, const bool side_is_left, const double l2, const double gain,
    CUDASplitInfo* out) {
  const int t = static_cast<int>(threadIdx.x);
  const int T = args.num_targets;
  const double other_grad = node.parent_grad[t] - side_grad;
  const double left_units = side_is_left ? side_grad : other_grad;
  const double right_units = side_is_left ? other_grad : side_grad;
  const double left_grad = left_units * node.grad_scale[t];
  const double right_grad = right_units * node.grad_scale[t];
  const double left_hess = side_is_left ? c.side_hess : c.other_hess;
  const double right_hess = side_is_left ? c.other_hess : c.side_hess;
  const data_size_t left_count = side_is_left ? c.side_count : c.other_count;
  const data_size_t right_count = side_is_left ? c.other_count : c.side_count;
  const double left_output = args.reg.Output(left_grad, left_hess, l2, left_count, node.parent_output[t]);
  const double right_output = args.reg.Output(right_grad, right_hess, l2, right_count, node.parent_output[t]);
  if (VectorLeafReg::OutputsDiffer(left_output, right_output)) {
    node.outputs_differ = true;
  }
  double* payload = out->vec_payload;
  payload[kVecLeftSumGradients * T + t] = left_grad;
  payload[kVecRightSumGradients * T + t] = right_grad;
  payload[kVecLeftValue * T + t] = left_output;
  payload[kVecRightValue * T + t] = right_output;
  if (HIST != kHistFP64) {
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
    left_grad, left_hess, args.reg.lambda_l1, l2, left_output);
  out->right_gain = SplitGainMath::LeafGainGivenOutput<true, double>(
    right_grad, right_hess, args.reg.lambda_l1, l2, right_output);
  if (HIST != kHistFP64) {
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

// Categorical tasks (fp64 histograms only): one-hot, or many-vs-many over the bins sorted by the summed gradient over
// the smoothed hessian.
__device__ void FindCategorical(
    const VectorRegArgs& args, NodeShared& node, const SplitFindTask* task, const uint64_t node_key,
    const double sum_hessians, const data_size_t num_data, double* rows,
    double* gain_buffer, bool* found_buffer, uint32_t* index_buffer, CUDASplitInfo* out) {
  __shared__ uint32_t best_thread;
  __shared__ bool any_found;
  __shared__ int best_dir;
  __shared__ double best_gain;
  __shared__ double best_side_hess;
  __shared__ data_size_t best_side_count;
  const int tid = static_cast<int>(threadIdx.x);
  const int T = args.num_targets;
  const double cnt_factor = static_cast<double>(num_data) / sum_hessians;
  const double min_gain_shift = node.min_gain_shift;
  const int bin_start = 1 - task->mfb_offset;
  const int bin_end = task->num_bin - task->mfb_offset;
  const unsigned int hist_base = task->hist_offset;
  const int real_feature = args.extra_trees ? task->real_feature_index : 0;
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
      const double hess = BinHess<kHistFP64>(node.hist[0], bin);
      const data_size_t cnt = static_cast<data_size_t>(CUDARoundInt(hess * cnt_factor));
      c = Children{hess + kEpsilon, sum_hessians - hess - kEpsilon, cnt, num_data - cnt};
      #pragma unroll 1
      for (int t = 0; t < T; ++t) {
        rows[(1 + t) * kRowStride + tid] = BinGrad<kHistFP64>(node.hist[t], bin);
      }
      if (cnt >= args.min_data_in_leaf && hess >= args.min_sum_hessian_in_leaf &&
          c.other_count >= args.min_data_in_leaf && c.other_hess >= args.min_sum_hessian_in_leaf) {
        gain = CandidateGain(args, node, rows, static_cast<unsigned int>(tid), c, args.lambda_l2);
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
      const Children best{best_side_hess, sum_hessians - best_side_hess, best_side_count,
                          num_data - best_side_count};
      WriteWinner<kHistFP64>(args, node, rows[(1 + tid) * kRowStride + best_thread], 0.0, 0.0, best,
                             /*side_is_left=*/true, args.lambda_l2, best_gain, out);
    }
    DropUnchangedWinner(args, node, any_found, out);
    return;
  }

  // Row 0 holds the sort keys, then the hessian prefix; rows 1..T the gradient prefixes.
  uint64_t* key_buffer = reinterpret_cast<uint64_t*>(rows);
  __shared__ int16_t sorted_bins[NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER];
  __shared__ data_size_t count_prefix[NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER];
  __shared__ uint16_t used_buffer[WARPSIZE];
  __shared__ data_size_t count_buffer[WARPSIZE];
  __shared__ int used_bin;
  const double l2 = args.lambda_l2 + args.cat_l2;
  uint16_t is_used = 0;
  uint64_t sort_key = kOrderedUint64Invalid;
  if (tid >= bin_start && tid < bin_end) {
    const unsigned int bin = hist_base + static_cast<unsigned int>(tid);
    const double hess = BinHess<kHistFP64>(node.hist[0], bin);
    if (CUDARoundInt(hess * cnt_factor) >= args.cat_smooth && hess + args.cat_smooth > 0.0) {
      double grad_sum = 0.0;
      #pragma unroll 1
      for (int t = 0; t < T; ++t) {
        grad_sum += BinGrad<kHistFP64>(node.hist[t], bin);
      }
      sort_key = DoubleBitsToOrderedUint64WithNaN(
        static_cast<uint64_t>(__double_as_longlong(grad_sum / (hess + args.cat_smooth))));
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
  const int sortable_bin_end = min(bin_end, static_cast<int>(blockDim.x));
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
    double hess = 0.0;
    data_size_t cnt = 0;
    const bool in_scan = tid < num_thresholds;
    unsigned int bin = 0;
    if (in_scan) {
      bin = hist_base + static_cast<unsigned int>(sorted_bins[dir == 0 ? tid : used_bin - 1 - tid]);
      hess = BinHess<kHistFP64>(node.hist[0], bin);
      cnt = static_cast<data_size_t>(CUDARoundInt(hess * cnt_factor));
    }
    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
      rows[(1 + t) * kRowStride + tid] = in_scan ? BinGrad<kHistFP64>(node.hist[t], bin) : 0.0;
    }
    rows[tid] = tid == 0 ? hess + kEpsilon : hess;
    const data_size_t left_count = ShufflePrefixSum<data_size_t>(cnt, count_buffer);
    __syncthreads();
    if (tid <= T) {
      double* row = rows + tid * kRowStride;
      double acc = row[0];
      for (int i = 1; i < num_thresholds; ++i) {
        acc += row[i];
        row[i] = acc;
      }
    }
    if (in_scan) {
      count_prefix[tid] = left_count;
    }
    __syncthreads();
    // the group rule is evaluated for every prefix; extra_trees then scores only its one
    if (in_scan && (!args.extra_trees || tid == rand_index) &&
        SequentialCategoricalGroupAccepted(rows, count_prefix, tid, num_thresholds, num_data, sum_hessians,
                                           args.min_data_in_leaf, args.min_sum_hessian_in_leaf,
                                           args.min_data_per_group)) {
      const Children cand{rows[tid], sum_hessians - rows[tid], left_count, num_data - left_count};
      const double cand_gain = CandidateGain(args, node, rows, static_cast<unsigned int>(tid), cand, l2);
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
    for (int i = 0; i <= static_cast<int>(best_thread); ++i) {
      const int b = sorted_bins[best_dir == 0 ? i : used_bin - 1 - i];
      side_grad += BinGrad<kHistFP64>(node.hist[tid], hist_base + static_cast<unsigned int>(b));
    }
    const Children best{best_side_hess, sum_hessians - best_side_hess, best_side_count, num_data - best_side_count};
    WriteWinner<kHistFP64>(args, node, side_grad, 0.0, 0.0, best, /*side_is_left=*/true, l2, best_gain, out);
  }
  DropUnchangedWinner(args, node, any_found, out);
}

// One (leaf, feature task). leaf_planes: the leaf's T structs (target t's gradient sum, output and histogram plane;
// plane 0's hessian is every target's).
template <int HIST, bool HAS_CAT>
__device__ void FindBestSplitVectorReg(
    const VectorRegArgs& args_in, const CUDALeafSplitsStruct* leaf_planes, const SplitFindTask* task,
    const uint64_t node_key, const data_size_t num_data, CUDASplitInfo* out) {
  constexpr bool kQuantized = HIST != kHistFP64;
  extern __shared__ double rows[];  // row 0: hessian prefix, rows 1..T: gradient prefixes, in histogram units
  __shared__ NodeShared node;
  __shared__ double gain_buffer[WARPSIZE];
  __shared__ bool found_buffer[WARPSIZE];
  __shared__ uint32_t index_buffer[WARPSIZE];
  __shared__ uint32_t best_thread;
  __shared__ bool any_found;
  __shared__ double best_gain;
  __shared__ data_size_t best_count;
  VectorRegArgs args = args_in;
  const int T = args.num_targets;
  const unsigned int tid = threadIdx.x;
  const double hess_scale = kQuantized ? static_cast<double>(*args.hess_scale) : 1.0;
  if (kQuantized && args.hessian_ridge_quanta > 0.0) {
    args.lambda_l2 += args.hessian_ridge_quanta * hess_scale;
  }
  const double total_hess = kQuantized ?
    static_cast<double>(static_cast<int32_t>(leaf_planes[0].sum_of_gradients_hessians & 0xffffffffLL)) :
    leaf_planes[0].sum_of_hessians + 2 * kEpsilon;
  const double sum_hessians = total_hess * hess_scale;
  const double cnt_factor = static_cast<double>(num_data) / sum_hessians;

  if (tid < static_cast<unsigned int>(T)) {
    const CUDALeafSplitsStruct& plane = leaf_planes[tid];
    const double grad_scale = kQuantized ? static_cast<double>(args.grad_scales[tid]) : 1.0;
    const double grad = kQuantized ?
      static_cast<double>(static_cast<int32_t>(static_cast<uint64_t>(plane.sum_of_gradients_hessians) >> 32)) :
      plane.sum_of_gradients;
    node.parent_grad[tid] = grad;
    node.grad_scale[tid] = grad_scale;
    node.parent_output[tid] = plane.leaf_value;
    node.hist[tid] = plane.hist_in_leaf;
    node.parent_gain[tid] = (HAS_CAT && task->is_categorical) ?
      args.reg.CategoricalParentGain(grad * grad_scale, sum_hessians, args.lambda_l2, num_data, plane.leaf_value) :
      args.reg.Gain(grad * grad_scale, sum_hessians, args.lambda_l2, num_data, plane.leaf_value);
  }
  __syncthreads();
  if (tid == 0) {
    double shift = args.min_gain_to_split;
    for (int t = 0; t < T; ++t) {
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
      FindCategorical(args, node, task, node_key, sum_hessians, num_data, rows, gain_buffer, found_buffer,
                      index_buffer, out);
      return;
    }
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
  // the last stored bin of a full-width feature does not fit the block's lanes
  const bool has_tail = restore_head && num_bin > blockDim.x;
  const unsigned int tail_bin = task->hist_offset + num_bin - 2u;
  // a side's count is the sum of its bins' rounded counts, as in the CPU search
  data_size_t bin_count = static_cast<data_size_t>(CUDARoundInt(bin_hess * hess_scale * cnt_factor));
  if (restore_head) {
    __syncthreads();
    if (tid == 0) {
      double head_hess = kQuantized ? total_hess : total_hess - 2 * kEpsilon;
      for (unsigned int i = 1; i < min(num_bin, blockDim.x); ++i) {
        head_hess -= rows[i];
      }
      if (has_tail) {
        head_hess -= BinHess<HIST>(node.hist[0], tail_bin);
      }
      bin_count = static_cast<data_size_t>(CUDARoundInt(head_hess * hess_scale * cnt_factor));
    } else if (skip_sum) {
      bin_count = 0;
    }
  }
  const data_size_t count_prefix = ShufflePrefixSum<data_size_t>(bin_count, reinterpret_cast<data_size_t*>(gain_buffer));
  __syncthreads();
  if (tid <= static_cast<unsigned int>(T)) {
    double* row = rows + tid * kRowStride;
    const unsigned int bound = min(num_bin, blockDim.x);
    if (restore_head) {
      double missing = tid == 0 ? (kQuantized ? total_hess : total_hess - kEpsilon) : node.parent_grad[tid - 1];
      for (unsigned int i = 1; i < bound; ++i) {
        missing -= row[i];
      }
      if (has_tail) {
        missing -= tid == 0 ? BinHess<HIST>(node.hist[0], tail_bin) : BinGrad<HIST>(node.hist[tid - 1], tail_bin);
      }
      row[0] = missing;
    } else if (tid == 0 && !kQuantized) {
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

  // the children of the candidate at scan position pos
  const auto children = [&](const double side_units, const data_size_t side_count) {
    Children c;
    const double side = side_units * hess_scale;
    const double other = (total_hess - side_units) * hess_scale;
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
    const Children c = children(rows[tid], count_prefix);
    bool candidate = c.side_hess >= args.min_sum_hessian_in_leaf && c.other_hess >= args.min_sum_hessian_in_leaf &&
      c.side_count >= args.min_data_in_leaf && c.other_count >= args.min_data_in_leaf;
    if (candidate && args.extra_trees) {
      candidate = static_cast<int>(threshold) == vector_leaf_key::Draw(
        args.extra_seed_key, node_key, task->real_feature_index,
        static_cast<int>(num_bin) - 2);
    }
    if (candidate) {
      const double current = CandidateGain(args, node, rows, tid, with_epsilon(c), args.lambda_l2);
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
    best_count = count_prefix;
    any_found = true;
  }
  __syncthreads();
  if (any_found && tid < static_cast<unsigned int>(T)) {
    const double side_units = rows[best_thread];
    WriteWinner<HIST>(args, node, rows[(1 + tid) * kRowStride + best_thread], side_units, total_hess,
                      with_epsilon(children(side_units, best_count)), /*side_is_left=*/!reverse, args.lambda_l2,
                      best_gain, out);
  }
  DropUnchangedWinner(args, node, any_found, out);
}

// blockIdx.x = task, .y = pair, .z = role (0 smaller, 1 larger leaf); the grid, gates and output slots of
// FindBestSplitsForLevelKernelVector. node_keys: per pair and role (extra_trees).
template <bool QUANTIZED, bool HAS_CAT>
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
  const CUDALeafSplitsStruct* leaf_planes = plane_slab + static_cast<size_t>(slot) * args.num_targets;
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
      FindBestSplitVectorReg<kHistPacked16, false>(args, leaf_planes, task, node_key, num_data, out);
    } else {
      FindBestSplitVectorReg<kHistPacked32, false>(args, leaf_planes, task, node_key, num_data, out);
    }
  } else {
    FindBestSplitVectorReg<kHistFP64, HAS_CAT>(args, leaf_planes, task, node_key, num_data, out);
  }
}

template <int HIST, bool HAS_CAT>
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
  FindBestSplitVectorReg<HIST, HAS_CAT>(args, leaf_planes, task, node_key, num_data, out);
}

}  // namespace

bool CUDABestSplitFinder::VectorUsesRegSearch() const {
  return lambda_l1_ > 0.0 || vec_search_max_delta_step_ > 0.0 ||
         path_smooth_ > static_cast<double>(kEpsilon) || extra_trees_ ||
         // Complementary category sets tie, and the per-node feature draws depend on which child is the left one: this
         // search breaks such ties as the CPU search does.
         (select_features_by_node_ && has_categorical_feature_);
}

void CUDABestSplitFinder::LaunchFindBestSplitsForLevelKernelVectorReg(
    const CUDAHybridPairDescriptor* pair_descs, const int num_pairs, const CUDALeafSplitsStruct* plane_slab,
    const VectorQuantArgs& quant) {
  const bool compact_tasks = num_used_tasks_ > 0 && num_used_tasks_ < num_tasks_;
  const VectorRegArgs args{
    vec_num_targets_, min_data_in_leaf_, min_sum_hessian_in_leaf_, min_gain_to_split_, lambda_l2_, cat_smooth_,
    cat_l2_, max_cat_threshold_, min_data_per_group_,
    VectorLeafReg{lambda_l1_, vec_search_max_delta_step_, path_smooth_},
    extra_trees_, vector_leaf_key::ExtraSeed(extra_seed_),
    quant.grad_scales, quant.hess_scale, hessian_ridge_quanta_};
  const dim3 grid(compact_tasks ? num_used_tasks_ : num_tasks_, num_pairs, 2);
  const size_t shared_bytes = static_cast<size_t>(vec_num_targets_ + 1) * kRowStride * sizeof(double);
  const auto launch = [&](auto quantized, auto has_cat) {
    FindBestSplitsForLevelKernelVectorReg<decltype(quantized)::value, decltype(has_cat)::value>
      <<<grid, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, shared_bytes, cuda_streams_[0]>>>(
        args, cuda_is_feature_used_bytree_.RawDataReadOnly(), LevelNodeMaskTable(),
        extra_trees_ ? cuda_vec_level_node_keys_.RawDataReadOnly() : nullptr, num_tasks_,
        cuda_split_find_tasks_.RawDataReadOnly(),
        compact_tasks ? cuda_used_task_indices_.RawDataReadOnly() : nullptr, pair_descs, plane_slab,
        cuda_best_split_info_.RawData());
  };
  if (quant.active()) {
    launch(std::true_type{}, std::false_type{});
  } else if (has_categorical_feature_) {
    launch(std::false_type{}, std::true_type{});
  } else {
    launch(std::false_type{}, std::false_type{});
  }
}

void CUDABestSplitFinder::LaunchFindBestSplitsForLeafKernelVectorReg(
    const CUDALeafSplitsStruct* leaf_planes, const bool is_larger, const data_size_t num_data,
    const VectorQuantArgs& quant, cudaStream_t stream) {
  const VectorRegArgs args{
    vec_num_targets_, min_data_in_leaf_, min_sum_hessian_in_leaf_, min_gain_to_split_, lambda_l2_, cat_smooth_,
    cat_l2_, max_cat_threshold_, min_data_per_group_,
    VectorLeafReg{lambda_l1_, vec_search_max_delta_step_, path_smooth_},
    extra_trees_, vector_leaf_key::ExtraSeed(extra_seed_),
    quant.grad_scales, quant.hess_scale, hessian_ridge_quanta_};
  const size_t shared_bytes = static_cast<size_t>(vec_num_targets_ + 1) * kRowStride * sizeof(double);
  const auto launch = [&](auto hist, auto has_cat) {
    FindBestSplitsForLeafKernelVectorReg<decltype(hist)::value, decltype(has_cat)::value>
      <<<num_tasks_, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, shared_bytes, stream>>>(
        args, VectorLeafFeatureMask(is_larger), vec_pair_node_keys_[is_larger ? 1 : 0], num_tasks_,
        cuda_split_find_tasks_.RawDataReadOnly(), leaf_planes, is_larger, num_data, cuda_best_split_info_.RawData());
  };
  if (quant.active()) {
    if ((is_larger ? quant.larger_num_bits : quant.smaller_num_bits) <= 16) {
      launch(std::integral_constant<int, kHistPacked16>{}, std::false_type{});
    } else {
      launch(std::integral_constant<int, kHistPacked32>{}, std::false_type{});
    }
  } else if (has_categorical_feature_) {
    launch(std::integral_constant<int, kHistFP64>{}, std::true_type{});
  } else {
    launch(std::integral_constant<int, kHistFP64>{}, std::false_type{});
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
