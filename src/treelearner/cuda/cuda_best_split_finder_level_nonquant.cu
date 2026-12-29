/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
// Batched per-level non-quantized split finders (block and 1-thread-per-task) and launcher.
// L1 and path smoothing dispatch USE_REG=true on the 1-thread-per-task finder and USE_SPECIAL=true
// on the block finder; extra_trees and cat_random_search also take USE_SPECIAL=true (stateless
// Philox seeding) on the block finder, while default non-quantized runs stay on USE_REG=false /
// USE_SPECIAL=false.
#ifdef USE_CUDA

#include "cuda_best_split_finder_kernels.cuh"
#include "cuda_device_levels.hpp"
#include "cuda_device_levels.cuh"

#include <algorithm>
#include <cfloat>

namespace Falcata {

template <bool USE_SPECIAL, typename GAIN_T>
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
  const CUDADeviceTreeGraphParams* graph_params = nullptr,
  const bool block_only_list = false,
  const bool extra_trees = false,
  const uint32_t extra_seed = 0,
  const uint32_t extra_tree_counter = 0,
  const int cat_random_search = 0,
  const int missing_value_policy = 0,
  const uint32_t missing_imputation_seed = 29) {
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next level-chain kernel may get resident
  // cuda_plan key device_levels: a worst-case launch's pair past the level's live pairs exits before any read
  // (stale descriptors)
  if (DeviceLevelBeyondLivePairs(dls, blockIdx.y)) {
    return;
  }
  if (graph_params != nullptr && node_tasks == nullptr && used_task_indices != nullptr &&
      static_cast<int>(blockIdx.x) >=
        (block_only_list ? graph_params->num_block_only_tasks : graph_params->num_used_tasks)) {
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
  const double parent_gain = CUDALeafSplits::GetLeafGainReg<USE_SPECIAL>(
      sum_gradients, sum_hessians, lambda_l1, lambda_l2, path_smooth,
      max_delta_step, num_data, parent_output);
  const unsigned int output_offset = pair_index * (2 * static_cast<unsigned int>(num_tasks)) +
    (is_larger ? task_index + num_tasks : task_index);
  CUDASplitInfo* out = cuda_best_split_info + output_offset;
  (void)cuda_randoms;
  const bool use_rand = USE_SPECIAL && extra_trees;
  const bool use_cat_rand = USE_SPECIAL && (cat_random_search > 0) && task->is_categorical;
  const bool need_stateless_rng = use_rand || use_cat_rand;
  CUDARandom local_random;
  if constexpr (USE_SPECIAL) {
    if (need_stateless_rng && threadIdx.x == 0) {
      const uint32_t active_tree_id = (graph_params != nullptr) ? graph_params->extra_tree_counter : extra_tree_counter;
      const int node_leaf = leaf_splits->leaf_index;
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
  // cuda_plan key level_bynode_masks: the leaf's own per-node mask row (a subset of the tree's); null otherwise
  const int8_t* is_feature_used = node_masks == nullptr ? is_feature_used_bytree : node_masks[leaf_splits->leaf_index];
  if (is_feature_used[task->inner_feature_index]) {
    const hist_t* hist_ptr = FeatureHistPtr(leaf_splits->hist_in_leaf, task->hist_offset, fp32_hist);
    if (task->is_categorical) {
      // fp32_hist is globally disabled for datasets with categorical features
      const CatHistReaderF64 hist_reader{hist_ptr};
      FindBestSplitsForLeafKernelCategoricalInner<USE_SPECIAL, CatHistReaderF64>(
        hist_reader, task, cuda_random, use_rand,
        lambda_l1, lambda_l2, path_smooth, max_delta_step,
        min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_to_split,
        cat_smooth, cat_l2, max_cat_threshold, min_data_per_group,
        USE_SPECIAL ? cat_random_search : 0,
        parent_gain, sum_gradients, sum_hessians, num_data, parent_output,
        /*sum_gradients_hessians_total=*/0, out, CatMonotoneBounds{-DBL_MAX, DBL_MAX}, cat_prefix_fast);
    } else if (USE_SPECIAL && missing_value_policy > 0 && (task->skip_default_bin || task->na_as_missing || task->has_missing)) {
      if (task->reverse) {
        if (threadIdx.x == 0) out->is_valid = false;
      } else {
        const uint32_t active_tree_id = (graph_params != nullptr) ? graph_params->extra_tree_counter : extra_tree_counter;
        const int node_leaf = leaf_splits->leaf_index;
        const NumHistReaderF32F64 hist_reader{hist_ptr, fp32_hist};
        FindBestSplitsNumericalLocalImputation<USE_SPECIAL, NumHistReaderF32F64, false>(
            hist_reader, task, missing_value_policy, missing_imputation_seed, active_tree_id, node_leaf,
            use_rand, cuda_random,
            lambda_l1, lambda_l2, path_smooth, max_delta_step, min_data_in_leaf, min_sum_hessian_in_leaf,
            min_gain_to_split, parent_gain, sum_gradients, sum_hessians, num_data, parent_output,
            /*sum_gradients_hessians_total=*/0, -DBL_MAX, DBL_MAX, out);
      }
    } else if (!task->reverse) {
      FindBestSplitsForLeafKernelInner<USE_SPECIAL, false, GAIN_T, /*USE_MC=*/false>(
        hist_ptr, fp32_hist, task, cuda_random, use_rand,
        lambda_l1, lambda_l2, path_smooth, max_delta_step,
        min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_to_split,
        parent_gain, sum_gradients, sum_hessians, num_data, parent_output,
        // hybrid growth is gated off whenever monotone_constraints is set, so the
        // batched path never sees a binding constraint: pass identity bounds.
        -DBL_MAX, DBL_MAX,
        out);
    } else {
      FindBestSplitsForLeafKernelInner<USE_SPECIAL, true, GAIN_T, /*USE_MC=*/false>(
        hist_ptr, fp32_hist, task, cuda_random, use_rand,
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

template <bool USE_REG>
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
  const CUDADeviceLevelState* dls,
  const CUDADeviceTreeGraphParams* graph_params = nullptr) {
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
    const double parent_gain = CUDALeafSplits::GetLeafGainReg<USE_REG>(
        sum_gradients, sum_hessians, lambda_l1, lambda_l2, path_smooth,
        max_delta_step, num_data, parent_output);
    s_min_gain_shift = parent_gain + min_gain_to_split;
    const double cnt_denom = CUDACountDenominator(sum_hessians);
    s_cnt_factor = num_data / cnt_denom;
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
    const int eff_num_slots = (graph_params != nullptr && used_task_indices != nullptr) ?
      graph_params->warp_num_narrow : num_active_slots;
    if (static_cast<int>(slot_index) >= eff_num_slots) {
      return;
    }
    const int raw_task = used_task_indices == nullptr ?
      static_cast<int>(slot_index) : used_task_indices[slot_index];
    if (raw_task < 0) {
      return;  // warp-padding sentinel between direction buckets
    }
    task_index = static_cast<unsigned int>(raw_task);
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
  ScanNumericalTaskF64<USE_REG>(
      feature_hist_ptr, fp32_hist, task,
      min_data_in_leaf, min_sum_hessian_in_leaf,
      lambda_l1, lambda_l2, path_smooth, max_delta_step,
      sum_gradients, sum_hessians, num_data, parent_output,
      s_min_gain_shift, s_cnt_factor, out);
}

void CUDABestSplitFinder::LaunchFindBestSplitsForLevelKernel(
  const CUDAHybridPairDescriptor* pair_descs,
  const int num_pairs,
  const bool use_desc_counts) {
  const bool use_reg = !(lambda_l1_ <= 0.0f) || use_smoothing_;
  const bool use_special = use_reg || extra_trees_;
  const bool compact_tasks = num_used_tasks_ > 0 && num_used_tasks_ < num_tasks_;
  if (num_used_tasks_ == 0) {
    return;  // no usable feature this tree; the sync masks every lane not-found
  }
  const bool indirect = device_level_state_ != nullptr && device_tree_graph_params_ != nullptr;
  const bool use_node_tasks = LevelNodeTaskLists() != nullptr;
  if (use_node_tasks && LevelNodeGridX() == 0) {
    return;  // no leaf of the level has a task: the sync writes every leaf not-found
  }
  const bool cat_prefix_fast = FalcataPlan::Get().warp_find_mixed_cat;
  if (!extra_trees_ && missing_value_policy_ == 0 && FalcataPlan::Get().find_nonquant_thread && !fp32_gain_enabled_) {
    constexpr int kThreadFindBlockSize = WARPSIZE;
    const int min_blocks = NonquantThreadMinBlocks();
    if (!has_categorical_feature_) {
      const int nq_num_max = nonquant_num_numerical_tasks_ +
        (nonquant_has_mixed_direction_ ? 2 * WARPSIZE : 0);
      const int num_slots = use_node_tasks ? LevelNodeGridX() :
                            nonquant_task_order_used_ ? (indirect ? BucketBlockTasks(nonquant_task_order_len_, nq_num_max) : nonquant_task_order_len_) :
                            compact_tasks ? (indirect ? BucketBlockTasks(num_used_tasks_, num_tasks_) : num_used_tasks_) :
                            num_tasks_;
      if (num_slots == 0) {
        return;
      }
      const int x_blocks = (num_slots + kThreadFindBlockSize - 1) / kThreadFindBlockSize;
      const int64_t total_blocks = static_cast<int64_t>(x_blocks) * static_cast<int64_t>(num_pairs) * 2;
      if (total_blocks >= static_cast<int64_t>(min_blocks)) {
        const dim3 thread_grid(x_blocks, num_pairs, 2);
        const int* task_indices = use_node_tasks ? nullptr :
          nonquant_task_order_used_ ? cuda_nonquant_task_order_.RawDataReadOnly() :
          compact_tasks ? cuda_used_task_indices_.RawDataReadOnly() : nullptr;
        #define FindBestSplitsForLevelThreadKernel_NUM_ARGS \
            cuda_is_feature_used_bytree_.RawData(), \
            LevelNodeMaskTable(), \
            LevelNodeTaskLists(), \
            hist_fp32_, \
            num_tasks_, \
            num_slots, \
            cuda_split_find_tasks_.RawData(), \
            task_indices, \
            pair_descs, \
            min_data_in_leaf_, \
            min_sum_hessian_in_leaf_, \
            min_gain_to_split_, \
            lambda_l1_, \
            lambda_l2_, \
            path_smooth_, \
            max_delta_step_, \
            cuda_best_split_info_.RawData(), \
            use_desc_counts, \
            device_level_state_, \
            indirect ? device_tree_graph_params_ : nullptr
        if (use_reg) {
          FindBestSplitsForLevelThreadKernel<true>
            <<<thread_grid, kThreadFindBlockSize, 0, cuda_streams_[0]>>>(
              FindBestSplitsForLevelThreadKernel_NUM_ARGS);
        } else {
          FindBestSplitsForLevelThreadKernel<false>
            <<<thread_grid, kThreadFindBlockSize, 0, cuda_streams_[0]>>>(
              FindBestSplitsForLevelThreadKernel_NUM_ARGS);
        }
        #undef FindBestSplitsForLevelThreadKernel_NUM_ARGS
        return;
      }
    } else if (nonquant_num_numerical_used_ > 0) {
      // Mixed numerical + categorical dispatch (mirrors warp_find_mixed): run numerical tasks on the
      // 1-thread-per-task kernel and only the compact categorical list on the block kernel. Both write
      // disjoint task slots on cuda_streams_[0]; node_tasks = nullptr keeps per-node masking via
      // LevelNodeMaskTable() without re-running numerical tasks in the block kernel.
      const int nq_num_max = nonquant_num_numerical_tasks_ +
        (nonquant_has_mixed_direction_ ? 2 * WARPSIZE : 0);
      const int nq_num_slots = nonquant_task_order_used_ ? nonquant_task_order_len_ : nonquant_num_numerical_used_;
      const int num_slots = indirect ? BucketBlockTasks(nq_num_slots, nq_num_max) : nq_num_slots;
      const int x_blocks = (num_slots + kThreadFindBlockSize - 1) / kThreadFindBlockSize;
      const int64_t total_blocks = static_cast<int64_t>(x_blocks) * static_cast<int64_t>(num_pairs) * 2;
      if (num_slots > 0 && total_blocks >= static_cast<int64_t>(min_blocks)) {
        const dim3 thread_grid(x_blocks, num_pairs, 2);
        const int* num_task_indices = nonquant_task_order_used_ ?
          cuda_nonquant_task_order_.RawDataReadOnly() :
          (compact_tasks ? cuda_used_task_indices_.RawDataReadOnly() : nullptr);
        #define FindBestSplitsForLevelThreadKernel_MIXED_ARGS \
            cuda_is_feature_used_bytree_.RawData(), \
            LevelNodeMaskTable(), \
            nullptr, \
            hist_fp32_, \
            num_tasks_, \
            num_slots, \
            cuda_split_find_tasks_.RawData(), \
            num_task_indices, \
            pair_descs, \
            min_data_in_leaf_, \
            min_sum_hessian_in_leaf_, \
            min_gain_to_split_, \
            lambda_l1_, \
            lambda_l2_, \
            path_smooth_, \
            max_delta_step_, \
            cuda_best_split_info_.RawData(), \
            use_desc_counts, \
            device_level_state_, \
            indirect ? device_tree_graph_params_ : nullptr
        if (use_reg) {
          FindBestSplitsForLevelThreadKernel<true>
            <<<thread_grid, kThreadFindBlockSize, 0, cuda_streams_[0]>>>(
              FindBestSplitsForLevelThreadKernel_MIXED_ARGS);
        } else {
          FindBestSplitsForLevelThreadKernel<false>
            <<<thread_grid, kThreadFindBlockSize, 0, cuda_streams_[0]>>>(
              FindBestSplitsForLevelThreadKernel_MIXED_ARGS);
        }
        #undef FindBestSplitsForLevelThreadKernel_MIXED_ARGS
        if (nonquant_num_cat_used_ > 0) {
          const int cat_slots = indirect ?
            BucketBlockTasks(nonquant_num_cat_used_, nonquant_num_cat_tasks_) :
            nonquant_num_cat_used_;
          const dim3 cat_grid(cat_slots, num_pairs, 2);
          #define FindBestSplitsForLevelKernel_CAT_ARGS \
              cuda_is_feature_used_bytree_.RawData(), \
              LevelNodeMaskTable(), \
              nullptr, \
              hist_fp32_, \
              num_tasks_, \
              cuda_split_find_tasks_.RawData(), \
              cuda_nonquant_cat_task_indices_.RawDataReadOnly(), \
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
              device_level_state_, \
              cat_prefix_fast, \
              indirect ? device_tree_graph_params_ : nullptr, \
              /*block_only_list=*/true, \
              extra_trees_, \
              static_cast<uint32_t>(extra_seed_), \
              indirect ? 0u : active_extra_tree_counter_, \
              cat_random_search_
          if (use_reg || cat_random_search_ > 0) {
            FindBestSplitsForLevelKernel<true, double>
              <<<cat_grid, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[0]>>>(
                FindBestSplitsForLevelKernel_CAT_ARGS);
          } else {
            FindBestSplitsForLevelKernel<false, double>
              <<<cat_grid, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[0]>>>(
                FindBestSplitsForLevelKernel_CAT_ARGS);
          }
          #undef FindBestSplitsForLevelKernel_CAT_ARGS
        }
        return;
      }
    }
  }
  const int num_slots = use_node_tasks ? LevelNodeGridX() :
                        compact_tasks ? (indirect ? BucketBlockTasks(num_used_tasks_, num_tasks_) : num_used_tasks_) :
                        num_tasks_;
  if (num_slots == 0) {
    return;  // no leaf of the level has a task: the sync writes every leaf not-found
  }
  dim3 grid_dim(num_slots, num_pairs, 2);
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
      device_level_state_, \
      cat_prefix_fast, \
      indirect ? device_tree_graph_params_ : nullptr, \
      false, \
      extra_trees_, \
      static_cast<uint32_t>(extra_seed_), \
      indirect ? 0u : active_extra_tree_counter_, \
      cat_random_search_, \
      missing_value_policy_, \
      static_cast<uint32_t>(missing_imputation_seed_)
  if (use_special || cat_random_search_ > 0 || missing_value_policy_ != 0) {
    if (fp32_gain_enabled_) {
      FindBestSplitsForLevelKernel<true, float>
        <<<grid_dim, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[0]>>>(
          FindBestSplitsForLevelKernel_ARGS);
    } else {
      FindBestSplitsForLevelKernel<true, double>
        <<<grid_dim, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[0]>>>(
          FindBestSplitsForLevelKernel_ARGS);
    }
  } else if (fp32_gain_enabled_) {
    FindBestSplitsForLevelKernel<false, float>
      <<<grid_dim, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[0]>>>(
        FindBestSplitsForLevelKernel_ARGS);
  } else {
    FindBestSplitsForLevelKernel<false, double>
      <<<grid_dim, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, cuda_streams_[0]>>>(
        FindBestSplitsForLevelKernel_ARGS);
  }
  #undef FindBestSplitsForLevelKernel_ARGS
}

}  // namespace Falcata

#endif  // USE_CUDA
