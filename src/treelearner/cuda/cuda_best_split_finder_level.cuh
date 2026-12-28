/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
// The batched per-level quantized split finder and its launcher, shared by
// cuda_best_split_finder_level_fast.cu (USE_REG=false: the default fast path without L1 or path smoothing)
// and cuda_best_split_finder_level_reg.cu (USE_REG=true: L1 and/or path smoothing): each module holds only
// the variant it instantiates, so a run loads only the code it uses.
#ifndef FALCATA_TREELEARNER_CUDA_CUDA_BEST_SPLIT_FINDER_LEVEL_CUH_
#define FALCATA_TREELEARNER_CUDA_CUDA_BEST_SPLIT_FINDER_LEVEL_CUH_

#ifdef USE_CUDA

#include <algorithm>

#include "cuda_best_split_finder_kernels.cuh"
#include "cuda_device_levels.hpp"

namespace Falcata {

template <bool USE_REG, typename GAIN_T>
__global__ void FindBestSplitsDiscretizedForLevelKernel(
  const int8_t* is_feature_used_bytree,
  const int8_t* const* node_masks,
  const int* node_tasks,
  const int num_tasks,
  const SplitFindTask* tasks,
  const int* used_task_indices,
  CUDARandom* cuda_randoms,
  const CUDAHybridPairDescriptor* pair_descs,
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
  const score_t* grad_scale,
  const score_t* hess_scale,
  const double hessian_ridge_quanta,
  CUDASplitInfo* cuda_best_split_info,
  const CUDADeviceLevelState* dls,
  const bool cat_prefix_fast,
  const CUDADeviceTreeGraphParams* graph_params = nullptr,
  const bool block_only_list = false,
  const bool extra_trees = false,
  const uint32_t extra_seed = 0,
  const uint32_t extra_tree_counter = 0,
  const int cat_random_search = 0,
  const int missing_value_policy = 0,
  const uint32_t missing_imputation_seed = 29) {
  // cuda_plan key device_levels: a worst-case launch's pair past the level's live pairs exits before any read
  // (stale descriptors)
  if (DeviceLevelBeyondLivePairs(dls, blockIdx.y)) {
    return;
  }
  // cuda_plan key device_graph_indirect: a bucketed launch's block past this tree's own task count exits before it
  // reads the list (block_only_list: the launch over the block-only tasks beside the warp launch, cuda_plan key
  // warp_find_mixed; else the launch over the used tasks)
  if (graph_params != nullptr && node_tasks == nullptr && used_task_indices != nullptr &&
      static_cast<int>(blockIdx.x) >=
        (block_only_list ? graph_params->num_block_only_tasks : graph_params->num_used_tasks)) {
    return;
  }
  // the tree learner's hessian-quantum ridge (see the per-leaf discretized
  // kernel for the noise argument)
  const double active_ridge = graph_params != nullptr ? graph_params->hessian_ridge_quanta : hessian_ridge_quanta;
  const double lambda_l2 = active_ridge > 0.0 ?
    lambda_l2_in + active_ridge * static_cast<double>(*hess_scale) : lambda_l2_in;
  const unsigned int pair_index = blockIdx.y;
  const bool is_larger = (blockIdx.z == 1);
  const CUDAHybridPairDescriptor* desc = pair_descs + pair_index;
  if (is_larger ? !desc->larger_valid : !desc->smaller_valid) {
    return;
  }
  const CUDALeafSplitsStruct* leaf_splits = is_larger ? desc->larger_struct : desc->smaller_struct;
  // the descriptor (host-written or the device level's) carries the exact leaf size, and the validity flags
  // already include the min_data / min_hessian gates
  const data_size_t num_data = is_larger ? desc->num_data_in_larger_leaf : desc->num_data_in_smaller_leaf;
  unsigned int task_index;
  if (node_tasks != nullptr) {
    // cuda_plan key level_bynode_masks: the leaf's own task list (see the non-quantized level kernel)
    if (leaf_splits->leaf_index < 0) {
      return;
    }
    const int* range = node_tasks + 2 * leaf_splits->leaf_index;
    if (static_cast<int>(blockIdx.x) >= range[1]) {
      return;
    }
    task_index = static_cast<unsigned int>(node_tasks[range[0] + static_cast<int>(blockIdx.x)]);
  } else {
    task_index = used_task_indices == nullptr ? blockIdx.x : static_cast<unsigned int>(used_task_indices[blockIdx.x]);
  }
  const SplitFindTask* task = tasks + task_index;
  double parent_gain = leaf_splits->gain;
  const int64_t sum_gradients_hessians = leaf_splits->sum_of_gradients_hessians;
  const double parent_output = leaf_splits->leaf_value;
  if constexpr (USE_REG) {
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
  const unsigned int output_offset = pair_index * (2 * static_cast<unsigned int>(num_tasks)) +
    (is_larger ? task_index + num_tasks : task_index);
  CUDASplitInfo* out = cuda_best_split_info + output_offset;
  (void)cuda_randoms;
  const bool use_rand = USE_REG && extra_trees;
  const bool use_cat_rand = USE_REG && (cat_random_search > 0) && task->is_categorical;
  const bool need_stateless_rng = use_rand || use_cat_rand;
  CUDARandom local_random;
  if constexpr (USE_REG) {
    if (need_stateless_rng && threadIdx.x == 0) {
      const uint32_t active_tree_id = (graph_params != nullptr) ? graph_params->extra_tree_counter : extra_tree_counter;
      const int node_leaf = is_larger ? desc->larger_leaf_index : desc->smaller_leaf_index;
      const int pair_split_id = max(desc->smaller_leaf_index, desc->larger_leaf_index);
      const uint32_t seed = ExtraTreesPhiloxHash(extra_seed, active_tree_id, node_leaf, pair_split_id, task_index);
      local_random.SetSeed(static_cast<int>(seed));
    }
  } else {
    (void)extra_trees;
    (void)extra_seed;
    (void)extra_tree_counter;
    (void)cat_random_search;
  }
  CUDARandom* cuda_random = need_stateless_rng ? &local_random : nullptr;
  // per-leaf histogram bit width (the descriptor's)
  const uint8_t leaf_num_bits = (is_larger ? desc->larger_num_bits : desc->smaller_num_bits);
  const bool use_16bit_bin = leaf_num_bits <= 16;
  // cuda_plan key level_bynode_masks: the leaf's own per-node mask row (a subset of the tree's); null otherwise
  const int8_t* is_feature_used = node_masks == nullptr ? is_feature_used_bytree :
    (leaf_splits->leaf_index < 0 ? nullptr : node_masks[leaf_splits->leaf_index]);
  if (is_feature_used != nullptr && is_feature_used[task->inner_feature_index]) {
    if (task->is_categorical) {
      // mirror of the per-pair discretized categorical dispatch: unpack the
      // integer bins per bin through a reader; the shared categorical body
      // serves both pipelines
      const double sum_gradients = static_cast<double>(
        static_cast<int32_t>((sum_gradients_hessians & 0xffffffff00000000) >> 32)) * (*grad_scale);
      const double sum_hessians = static_cast<double>(
        static_cast<int32_t>(sum_gradients_hessians & 0x00000000ffffffff)) * (*hess_scale) + 2 * kEpsilon;
      const int8_t* hist_base = reinterpret_cast<const int8_t*>(leaf_splits->hist_in_leaf);
      if (use_16bit_bin) {
        const CatHistReaderQuant16 hist_reader{
          reinterpret_cast<const int32_t*>(hist_base) + task->hist_offset,
          static_cast<double>(*grad_scale), static_cast<double>(*hess_scale)};
        FindBestSplitsForLeafKernelCategoricalInner<USE_REG, CatHistReaderQuant16>(
          hist_reader, task, cuda_random, use_rand,
          lambda_l1, lambda_l2, path_smooth, max_delta_step,
          min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_to_split,
          cat_smooth, cat_l2, max_cat_threshold, min_data_per_group,
          USE_REG ? cat_random_search : 0,
          parent_gain, sum_gradients, sum_hessians, num_data, parent_output,
          sum_gradients_hessians, out, CatMonotoneBounds{-DBL_MAX, DBL_MAX}, cat_prefix_fast);
      } else {
        const CatHistReaderQuant32 hist_reader{
          reinterpret_cast<const int64_t*>(hist_base) + task->hist_offset,
          static_cast<double>(*grad_scale), static_cast<double>(*hess_scale)};
        FindBestSplitsForLeafKernelCategoricalInner<USE_REG, CatHistReaderQuant32>(
          hist_reader, task, cuda_random, use_rand,
          lambda_l1, lambda_l2, path_smooth, max_delta_step,
          min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_to_split,
          cat_smooth, cat_l2, max_cat_threshold, min_data_per_group,
          USE_REG ? cat_random_search : 0,
          parent_gain, sum_gradients, sum_hessians, num_data, parent_output,
          sum_gradients_hessians, out, CatMonotoneBounds{-DBL_MAX, DBL_MAX}, cat_prefix_fast);
      }
    } else if (USE_REG && missing_value_policy > 0 && (task->skip_default_bin || task->na_as_missing || task->has_missing)) {
      if (task->reverse) {
        if (threadIdx.x == 0) out->is_valid = false;
      } else {
        const uint32_t active_tree_id = (graph_params != nullptr) ? graph_params->extra_tree_counter : extra_tree_counter;
        const int node_leaf = is_larger ? desc->larger_leaf_index : desc->smaller_leaf_index;
        const double sum_gradients = static_cast<double>(
            static_cast<int32_t>((sum_gradients_hessians & 0xffffffff00000000) >> 32)) * (*grad_scale);
        const double sum_hessians = static_cast<double>(
            static_cast<int32_t>(sum_gradients_hessians & 0x00000000ffffffff)) * (*hess_scale) + 2 * kEpsilon;
        const int8_t* hist_base = reinterpret_cast<const int8_t*>(leaf_splits->hist_in_leaf);
        if (use_16bit_bin) {
          const CatHistReaderQuant16 hist_reader{
              reinterpret_cast<const int32_t*>(hist_base) + task->hist_offset,
              static_cast<double>(*grad_scale), static_cast<double>(*hess_scale)};
          FindBestSplitsNumericalLocalImputation<USE_REG, CatHistReaderQuant16, false>(
              hist_reader, task, missing_value_policy, missing_imputation_seed, active_tree_id, node_leaf,
              use_rand, cuda_random,
              lambda_l1, lambda_l2, path_smooth, max_delta_step, min_data_in_leaf, min_sum_hessian_in_leaf,
              min_gain_to_split, parent_gain, sum_gradients, sum_hessians, num_data, parent_output,
              sum_gradients_hessians, -DBL_MAX, DBL_MAX, out);
        } else {
          const CatHistReaderQuant32 hist_reader{
              reinterpret_cast<const int64_t*>(hist_base) + task->hist_offset,
              static_cast<double>(*grad_scale), static_cast<double>(*hess_scale)};
          FindBestSplitsNumericalLocalImputation<USE_REG, CatHistReaderQuant32, false>(
              hist_reader, task, missing_value_policy, missing_imputation_seed, active_tree_id, node_leaf,
              use_rand, cuda_random,
              lambda_l1, lambda_l2, path_smooth, max_delta_step, min_data_in_leaf, min_sum_hessian_in_leaf,
              min_gain_to_split, parent_gain, sum_gradients, sum_hessians, num_data, parent_output,
              sum_gradients_hessians, -DBL_MAX, DBL_MAX, out);
        }
      }
    } else if (!task->reverse) {
      if (use_16bit_bin) {
        const int32_t* hist_ptr =
          reinterpret_cast<const int32_t*>(leaf_splits->hist_in_leaf) + task->hist_offset;
        FindBestSplitsDiscretizedForLeafKernelInner<USE_REG, false, int32_t, int32_t, true, true, GAIN_T>(
          hist_ptr, task, cuda_random, use_rand,
          lambda_l1, lambda_l2, path_smooth, max_delta_step,
          min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_to_split,
          parent_gain, sum_gradients_hessians, num_data, parent_output,
          *grad_scale, *hess_scale, out);
      } else {
        // 32-bit histogram is int64-per-bin; read as int64 (see the per-pair kernel)
        const int64_t* hist_ptr =
          reinterpret_cast<const int64_t*>(leaf_splits->hist_in_leaf) + task->hist_offset;
        FindBestSplitsDiscretizedForLeafKernelInner<USE_REG, false, int64_t, int64_t, false, false, GAIN_T>(
          hist_ptr, task, cuda_random, use_rand,
          lambda_l1, lambda_l2, path_smooth, max_delta_step,
          min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_to_split,
          parent_gain, sum_gradients_hessians, num_data, parent_output,
          *grad_scale, *hess_scale, out);
      }
    } else {
      if (use_16bit_bin) {
        const int32_t* hist_ptr =
          reinterpret_cast<const int32_t*>(leaf_splits->hist_in_leaf) + task->hist_offset;
        FindBestSplitsDiscretizedForLeafKernelInner<USE_REG, true, int32_t, int32_t, true, true, GAIN_T>(
          hist_ptr, task, cuda_random, use_rand,
          lambda_l1, lambda_l2, path_smooth, max_delta_step,
          min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_to_split,
          parent_gain, sum_gradients_hessians, num_data, parent_output,
          *grad_scale, *hess_scale, out);
      } else {
        const int64_t* hist_ptr =
          reinterpret_cast<const int64_t*>(leaf_splits->hist_in_leaf) + task->hist_offset;
        FindBestSplitsDiscretizedForLeafKernelInner<USE_REG, true, int64_t, int64_t, false, false, GAIN_T>(
          hist_ptr, task, cuda_random, use_rand,
          lambda_l1, lambda_l2, path_smooth, max_delta_step,
          min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_to_split,
          parent_gain, sum_gradients_hessians, num_data, parent_output,
          *grad_scale, *hess_scale, out);
      }
    }
  } else {
    out->is_valid = false;
  }
}

template <bool USE_REG>
void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLevelKernelInner(
  const dim3 grid_dim, const int* task_indices, const int* node_tasks,
  const CUDAHybridPairDescriptor* pair_descs,
  const score_t* grad_scale, const score_t* hess_scale, const bool block_only_list) {
  const bool cat_prefix_fast = FalcataPlan::Get().warp_find_mixed_cat;
  const bool indirect = device_level_state_ != nullptr && device_tree_graph_params_ != nullptr;
  #define FindBestSplitsDiscretizedForLevelKernel_ARGS \
      cuda_is_feature_used_bytree_.RawData(), \
      LevelNodeMaskTable(), \
      node_tasks, \
      num_tasks_, \
      cuda_split_find_tasks_.RawData(), \
      task_indices, \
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
      grad_scale, \
      hess_scale, \
      indirect ? 0.0 : hessian_ridge_quanta_, \
      cuda_best_split_info_.RawData(), \
      \
      device_level_state_, \
      cat_prefix_fast, \
      indirect ? device_tree_graph_params_ : nullptr, \
      block_only_list, \
      extra_trees_, \
      static_cast<uint32_t>(extra_seed_), \
      indirect ? 0u : active_extra_tree_counter_, \
      cat_random_search_, \
      missing_value_policy_, \
      static_cast<uint32_t>(missing_imputation_seed_)
  if (FalcataFP32GainEnabled()) {
    FindBestSplitsDiscretizedForLevelKernel<USE_REG, float>
      <<<grid_dim, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[0]>>>(
        FindBestSplitsDiscretizedForLevelKernel_ARGS);
  } else {
    FindBestSplitsDiscretizedForLevelKernel<USE_REG, double>
      <<<grid_dim, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[0]>>>(
        FindBestSplitsDiscretizedForLevelKernel_ARGS);
  }
  #undef FindBestSplitsDiscretizedForLevelKernel_ARGS
}

}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_TREELEARNER_CUDA_CUDA_BEST_SPLIT_FINDER_LEVEL_CUH_
