/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/falcata_plan.h>
#include <Falcata/feature_group.h>
#include <Falcata/network.h>
#include <Falcata/objective_function.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <cstring>
#include <limits>
#include <memory>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Falcata/cuda/cuda_device_sm.hpp>
#include <Falcata/cuda/cuda_tree.hpp>

#include "cuda_single_gpu_tree_learner.hpp"
#include "cuda_selective_r3.hpp"
#include "../../boosting/predict_device_router.hpp"
#include "../categorical_leaf_l2.hpp"
#include "../cost_effective_gradient_boosting.hpp"
#include "../linear_leaf_solver.h"
#include "../quantized_rare_class.hpp"
#include "../serial_vector_leaf_reg.hpp"
#include "../vector_leaf_oblivious.hpp"
#ifdef FALCATA_WHOLE_MAP_ONLY_FAULT_TEST
#include "../../../tests/cpp_tests/whole_map_only_fault_test.hpp"
#endif

namespace Falcata {
#ifdef FALCATA_WHOLE_MAP_ONLY_FAULT_TEST
namespace {
thread_local WholeMapOnlyFaultCallback whole_map_only_fault_callback = nullptr;
}
void SetWholeMapOnlyFaultCallback(WholeMapOnlyFaultCallback callback) {
  whole_map_only_fault_callback = callback;
}
void WholeMapOnlyFaultCheckpoint(CUDASingleGPUTreeLearner* learner, WholeMapOnlyFaultPoint point) {
  if (whole_map_only_fault_callback != nullptr) whole_map_only_fault_callback(learner, point);
}
#endif

CUDASingleGPUTreeLearner::CUDASingleGPUTreeLearner(const Config* config, const bool boosting_on_cuda): SerialTreeLearner(config), boosting_on_cuda_(boosting_on_cuda) {}

CUDASingleGPUTreeLearner::~CUDASingleGPUTreeLearner() {
  if (nccl_communicator_ != nullptr && nccl_trees_trained_ > 0 && nccl_gpu_rank_ == 0 &&
      (FalcataDebug().diag || std::getenv("FALCATA_NCCL_STATS") != nullptr)) {
    const uint64_t total_bytes = nccl_hist_bytes_sent_ + nccl_split_bytes_sent_ + nccl_meta_bytes_sent_;
    const double ring_factor = (nccl_num_ranks_ > 1)
        ? (static_cast<double>(nccl_num_ranks_ - 1) / static_cast<double>(nccl_num_ranks_))
        : 0.0;
    const double wire_bytes = ring_factor * (2.0 * static_cast<double>(nccl_allreduce_bytes_) +
                                             static_cast<double>(nccl_rs_ag_bytes_));
    fprintf(stderr,
            "[nccl-traffic] ranks=%d trees=%" PRIu64 " collectives=%" PRIu64
            " hist_bytes=%" PRIu64 " split_bytes=%" PRIu64 " meta_bytes=%" PRIu64
            " payload_MB=%.3f wire_MB=%.3f wire_KB_per_tree=%.2f\n",
            nccl_num_ranks_, nccl_trees_trained_, nccl_collectives_count_,
            nccl_hist_bytes_sent_, nccl_split_bytes_sent_, nccl_meta_bytes_sent_,
            static_cast<double>(total_bytes) / (1024.0 * 1024.0),
            wire_bytes / (1024.0 * 1024.0),
            wire_bytes / (1024.0 * static_cast<double>(nccl_trees_trained_)));
  }
  if (nccl_reduce_done_event_ != nullptr) {
    (void)cudaEventDestroy(nccl_reduce_done_event_);
  }
  if (nccl_caller_ready_event_ != nullptr) {
    (void)cudaEventDestroy(nccl_caller_ready_event_);
  }
  if (nccl_splits_done_event_ != nullptr) {
    (void)cudaEventDestroy(nccl_splits_done_event_);
  }
  if (nccl_stream_ != nullptr) {
    (void)cudaStreamDestroy(nccl_stream_);
  }
  if (readback_staging_ != nullptr) {
    FreePinnedHost(readback_staging_);
  }
  if (tree_record_done_event_ != nullptr) {
    cudaEventDestroy(tree_record_done_event_);
  }
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  device_level_graphs_.clear();
  if (pinned_device_level_journal_ != nullptr) {
    FreePinnedHost(pinned_device_level_journal_);
  }
  if (pinned_selective_prefix_split_infos_ != nullptr) {
    FreePinnedHost(pinned_selective_prefix_split_infos_);
  }
  if (pinned_selective_prefix_cat_inner_ != nullptr) {
    FreePinnedHost(pinned_selective_prefix_cat_inner_);
  }
  if (pinned_device_level_flag_ != nullptr) {
    FreePinnedHost(pinned_device_level_flag_);
  }
  ReleaseSelectiveR3LiveBuffers();
  if (r3_live_flag_pinned_ != nullptr) {
    FreePinnedHost(r3_live_flag_pinned_);
  }
  if (device_level_select_event_ != nullptr) {
    cudaEventDestroy(device_level_select_event_);
  }
  if (bynode_fork_event_ != nullptr) {
    cudaEventDestroy(bynode_fork_event_);
  }
  if (bynode_join_event_ != nullptr) {
    cudaEventDestroy(bynode_join_event_);
  }
  if (bynode_stream_ != nullptr) {
    cudaStreamDestroy(bynode_stream_);
  }
  if (device_level_capture_tree_stream_ != nullptr) {
    CUDA_CLEANUP_NOTHROW(cudaStreamDestroy(device_level_capture_tree_stream_));
    device_level_capture_tree_stream_ = nullptr;
  }
  if (device_level_capture_stream_ != nullptr) {
    CUDA_CLEANUP_NOTHROW(cudaStreamDestroy(device_level_capture_stream_));
    device_level_capture_stream_ = nullptr;
  }
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
  if (cuda_tree_stream_ != nullptr) {
    cudaStreamDestroy(cuda_tree_stream_);
  }
  if (r3_stat_levels_ > 0) {
    fprintf(stderr, "[hybrid-diag] r3_shadow: end of training levels=%" PRId64 " mismatches=%" PRId64 "\n",
            r3_stat_levels_, r3_stat_mismatches_);
  }
  for (cudaEvent_t e : r3_events_) {
    cudaEventDestroy(e);
  }
  for (int path = 0; path < 2; ++path) {
    if (r3_device_blob_[path] != nullptr) {
      cudaFree(r3_device_blob_[path]);
    }
    if (r3_pinned_blob_[path] != nullptr) {
      FreePinnedHost(r3_pinned_blob_[path]);
    }
  }
  if (r3_par_state_ != nullptr) {
    cudaFree(r3_par_state_);
  }
  if (r3_stream_ != nullptr) {
    cudaStreamDestroy(r3_stream_);
  }
  if (multiclass_done_event_ != nullptr) {
    cudaEventDestroy(multiclass_done_event_);
  }
  if (multiclass_tree_stream_ != nullptr) {
    cudaStreamDestroy(multiclass_tree_stream_);
  }
  if (multiclass_exec_stream_ != nullptr) {
    cudaStreamDestroy(multiclass_exec_stream_);
  }
  if (pinned_multiclass_root_sums_ != nullptr) {
    FreePinnedHost(pinned_multiclass_root_sums_);
  }
  if (pinned_post_prune_leaf_val_ != nullptr) {
    FreePinnedHost(pinned_post_prune_leaf_val_);
  }
}

void CUDASingleGPUTreeLearner::Init(const Dataset* train_data, bool is_constant_hessian) {
  const bool multi_gpu_worker = (nccl_communicator_ != nullptr || fp_merge_state_ != nullptr);
  const bool skip_global_plan = (multi_gpu_worker || multigpu_ensemble_shard_);
  // Resolve the CUDA execution plan for the training phase before any
  // component reads it (ingestion resolved the same string earlier).
  // Under multi-GPU (NCCL, feature-parallel, or ensemble sharding), the
  // caller thread resolves the shared plan once before dispatching workers.
  if (!skip_global_plan) {
    FalcataPlan::ResolveFromConfig(*config_);
  }
  wide_mode_requested_ = !multi_gpu_worker && !forest_slot_ &&
                         CUDAWideTreeLearner::CanUse(train_data, config_, col_sampler_);
  if (!wide_mode_requested_ && !forest_slot_ &&
      (!config_->split_select_weights.empty() || !config_->always_split_variables.empty() ||
       !config_->feature_groups.empty() || !config_->feature_group_weights.empty())) {
    Log::Fatal("split_select_weights, always_split_variables, feature_groups and feature_group_weights on CUDA need a "
               "single GPU, numerical features with at most 256 bins, and none of the special tree modes or L1-type "
               "objectives; use device_type=cpu.");
  }
  SerialTreeLearner::Init(train_data, is_constant_hessian);
  num_threads_ = OMP_NUM_THREADS();
  // use the first gpu by default (preserve rank-assigned device under NCCL or feature-parallel multi-GPU)
  if (!multi_gpu_worker) {
    gpu_device_id_ = config_->gpu_device_id >= 0 ? config_->gpu_device_id : 0;
  }
  SetCUDADevice(gpu_device_id_, __FILE__, __LINE__);
  // On Tegra, the load time the prediction router counts is CUDA's start and the library's; training has paid both,
  // and the first GPU prediction after it takes about 2 ms (measured on Thor; on a discrete GPU the router still
  // counts it). Requests without a device run on device 0 unless the caller chose another.
  CudaPredictorLoadedTracker::Instance().MarkLoadedIfTegra(gpu_device_id_);
  if (wide_mode_requested_) {
    bynode_keyed_ = FalcataPlan::FromConfig(*config_).level_bynode_masks &&
      SamplesNodeFeatures(*config_) && config_->interaction_constraints_vector.empty();
    bynode_level_masks_ = bynode_keyed_;
    bynode_tree_count_ = 0;
    tree_count_ = 0;
    cuda_wide_tree_learner_.reset(new CUDAWideTreeLearner(config_, gpu_device_id_));
    cuda_wide_tree_learner_->Init(train_data_, config_, col_sampler_, is_constant_hessian);
    return;
  }
  if (cuda_tree_stream_ == nullptr) {
    CUDASUCCESS_OR_FATAL(cudaStreamCreate(&cuda_tree_stream_));
  }
  {
    int l2 = 0;
    if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, gpu_device_id_ < 0 ? 0 : gpu_device_id_) == cudaSuccess) {
      l2_cache_bytes_ = static_cast<size_t>(std::max(l2, 0));
    }
  }
  // quant_mode=fixedpoint: xgboost-inspired near-lossless deterministic
  // quantization. Non-stochastic round-to-nearest over a high bin count fills
  // the int16 gradient range, and the existing packed-histogram path already
  // auto-promotes to exact int32/int64 accumulation as num_data*bins grows --
  // so no rounding noise accumulates and results are run-to-run identical.
  // The same bin count (config quant_bins, auto=64 for fixedpoint) must reach
  // BOTH the histogram constructor (its 65534/bins per-block row cap guards
  // packed-hist overflow) and the discretizer (dequant scale), so it is
  // resolved once in Config::ResolveFalcataParams.
  //
  // The outlier-robust gradient scale is an unconditional part of fixedpoint
  // mode: it is gap-gated (see ComputeRobustGradScaleKernel), so balanced
  // gradient distributions keep the exact global-max scale bit-for-bit, and
  // only a genuinely imbalanced distribution (rare-class outliers separated
  // from the bulk by an empty magnitude gap) gets the bulk re-anchored while
  // the outliers clamp to +/-(bins/2) -- exactly the magnitude bound the
  // global-max path guarantees, so SetNumBitsInHistogramBin's num_data*bins
  // promotion stays valid. Users unhappy with fixedpoint quality should step
  // down to quant_mode=stochastic or none, not tune the scale.
  const QuantMode quant_mode = config_->ResolvedQuantMode();
  fixedpoint_quant_ = (quant_mode == QuantMode::kFixedPoint);
  RefreshRareBinaryClassCache();
  ResolveQuantBins(is_constant_hessian);
  SyncRareBinaryStepLimitConfig(rare_binary_override_active_, /*refresh_subcomponents=*/false);
  construct_saturation_floor_ = 0;
  // The batched construct's saturation floor (FalcataPlan::batch_construct_saturation_floor): 160 was tuned on the
  // RTX 5090's 170 SMs and scales with the device's SM count, clamped to [10, 5120] -- for both quantized and
  // non-quantized batched construct. A 170-SM device keeps 160; a 20-SM Jetson Thor scales to 19 instead of 8x
  // oversubscribing partial-histogram blocks. Order-invariant for quantized and deterministic histograms; default
  // float-atomic histograms may differ in the last bits across grid shapes. Set again at every tree (Train), since
  // a Dataset constructed after this Init re-resolves the plan.
  int sm_count = 0;
  if (FalcataTryDeviceSMCount(gpu_device_id_ < 0 ? 0 : gpu_device_id_, kSMSiteSaturationFloor, &sm_count)) {
    construct_saturation_floor_ = std::max(10, std::min(5120, static_cast<int>(160.0 * sm_count / 170.0 + 0.5)));
    if (!skip_global_plan) {
      FalcataPlan::Mutable().batch_construct_saturation_floor = construct_saturation_floor_;
    }
  }
  // cuda_precision=fp32 engages both fp32 switches (histogram storage + gain
  // math) per learner (stored on CUDAHistogramConstructor and
  // CUDABestSplitFinder so multiple boosters in one process stay isolated).
  const bool fp32_precision = (config_->ResolvedCudaPrecision() == CudaPrecision::kFP32);
  // vector-leaf (multi-target) mode: T = num_class when tree_mode=vector_leaf,
  // with SketchBoost gradient sketching reducing T -> K <= 16 for split scoring
  // and exact full-T GPU leaf refit when K < T or Hessians vary across targets.
  ResolveVectorSketchConfig();
  vec_num_targets_ = vec_sketch_targets_ + vec_hessian_planes_;
  cuda_smaller_leaf_splits_.reset(new CUDALeafSplits(num_data_));
  cuda_smaller_leaf_splits_->SetNCCLInfo(nccl_communicator_, nccl_gpu_rank_, local_gpu_rank_, gpu_device_id_, global_num_data_);
  cuda_smaller_leaf_splits_->Init(config_->use_quantized_grad);
  cuda_larger_leaf_splits_.reset(new CUDALeafSplits(num_data_));
  cuda_larger_leaf_splits_->SetNCCLInfo(nccl_communicator_, nccl_gpu_rank_, local_gpu_rank_, gpu_device_id_, global_num_data_);
  cuda_larger_leaf_splits_->Init(config_->use_quantized_grad);

  cuda_histogram_constructor_.reset(new CUDAHistogramConstructor(train_data_, config_->num_leaves, num_threads_,
    share_state_->feature_hist_offsets(),
    config_->min_data_in_leaf, config_->min_sum_hessian_in_leaf, gpu_device_id_, config_->gpu_use_dp,
    config_->use_quantized_grad, effective_quant_bins_, config_->feature_fraction, fp32_precision));
  if (vec_num_targets_ > 1) {
    // one (grad, hess)-pair histogram plane per target within each leaf slot
    cuda_histogram_constructor_->SetNumHistPlanes(vec_num_targets_);
  }
  cuda_histogram_constructor_->SetKeepsLeafHistograms(!GrowsObliviousVectorTrees());
  // levels per tree for cuda_plan key nonquant_hist_cost (the non-quantized construct by measured cost)
  cuda_histogram_constructor_->SetMaxDepth(config_->max_depth);
  cuda_histogram_constructor_->SetMissingValueImputation(
      config_->missing_value_policy != std::string("default_direction"));
  if (forest_row_data_source_ != nullptr) {
    // cuda_plan key forest_batched: a slot reads the booster learner's bin matrix (same data, read-only after Init)
    cuda_histogram_constructor_->ShareRowData(forest_row_data_source_->cuda_histogram_constructor_->row_data_shared());
    if (forest_slot_) {
      // and, with colmajor_direct, its one device copy of the bin matrix (read-only while the group trains)
      cuda_histogram_constructor_->ShareViews(forest_row_data_source_->cuda_histogram_constructor_.get());
    }
  }
  cuda_histogram_constructor_->SetNCCLActive(nccl_communicator_ != nullptr);
  cuda_histogram_constructor_->Init(train_data_, share_state_.get());
  if (nccl_communicator_ != nullptr && train_data_->num_features() > 0) {
    std::vector<int> inner_to_real(static_cast<size_t>(train_data_->num_features()));
    for (int f = 0; f < train_data_->num_features(); ++f) {
      inner_to_real[static_cast<size_t>(f)] = train_data_->RealFeatureIndex(f);
    }
    cuda_nccl_inner_to_real_feature_.InitFromHostVector(inner_to_real);
  }
  if (fp_merge_state_ != nullptr && train_data_->num_features() > 0) {
    fp_inner_to_real_feature_.resize(static_cast<size_t>(train_data_->num_features()));
    for (int f = 0; f < train_data_->num_features(); ++f) {
      fp_inner_to_real_feature_[static_cast<size_t>(f)] = train_data_->RealFeatureIndex(f);
    }
  }
  // cuda_plan key forest_count_hist: a forest slot shares the booster learner's codes (same gradient arrays)
  count_hist_cache_ = forest_row_data_source_ != nullptr && forest_row_data_source_->count_hist_cache_ != nullptr ?
    forest_row_data_source_->count_hist_cache_ : std::make_shared<CUDACountHistCache>();

  const auto& feature_hist_offsets = share_state_->feature_hist_offsets();
  num_total_bin_ = feature_hist_offsets.empty() ? 0 : static_cast<int>(feature_hist_offsets.back());
  // the partition's bin count is ONLY used for leaf histogram slot arithmetic
  // (cuda_hist + 2 * leaf * num_total_bin); vector mode widens each slot to T
  // contiguous planes, so hand it the per-slot width
  cuda_data_partition_.reset(new CUDADataPartition(
    train_data_, num_total_bin_ * std::max(1, vec_num_targets_), config_->num_leaves,
    num_threads_, config_->use_quantized_grad,
    cuda_histogram_constructor_->cuda_hist_pointer()));
  cuda_data_partition_->SetNCCLInfo(nccl_communicator_, nccl_gpu_rank_, local_gpu_rank_, gpu_device_id_, global_num_data_);
  if (forest_private_column_view_) {
    // cuda_plan key forest_batched: this slot's per-tree views go to a view of its own (the dataset's is the
    // booster learner's, and the other slots install theirs concurrently)
    private_column_view_.reset(new CUDAColumnData(num_data_, gpu_device_id_));
    private_column_view_->InitViewOf(train_data_->cuda_column_data());
    cuda_data_partition_->SetColumnData(private_column_view_.get());
  }
  cuda_data_partition_->Init();

  select_features_by_node_ = !config_->interaction_constraints_vector.empty() || SamplesNodeFeatures(*config_);
  // hybrid level-batched growth is on by default; cuda_plan=auto,hybrid:off
  // falls back to the classic one-split-at-a-time leaf-wise loop everywhere
  use_hybrid_growth_ = FalcataPlan::Get().hybrid;
  // Monotone constraints are inherited down the tree: a leaf's [min, max] bounds
  // come from the splits already applied above it. Level-batched growth scores a
  // whole level before applying any of it, so the children of a level's splits
  // would be searched against their parents' stale bounds. Fall back to the
  // classic leaf-wise loop, the same way the batched path is gated off for
  // categorical features.
  if (!config_->monotone_constraints.empty()) {
    use_hybrid_growth_ = false;
  }
  // CEGB is order-dependent: cegb_penalty_feature_coupled is charged the first
  // time a feature is used, so a split's gain depends on which splits were
  // already applied. Level-batched growth scores a whole level before applying
  // any of it, so the coupled penalty would be charged to every leaf in the
  // level instead of just the first -- CPU (leaf-wise, best-first) and CUDA then
  // grow different trees. Fall back to the classic leaf-wise loop, the same way
  // the batched path is gated off for categorical features.
  if (CostEfficientGradientBoosting::IsEnable(config_)) {
    use_hybrid_growth_ = false;
  }
  // single-sync (speculative) level pipeline for the hybrid prefix: each level's
  // apply and the children's search are enqueued back to back and read back with
  // ONE device synchronization per level; "0" keeps the classic two-sync flow
  use_hybrid_one_sync_ = FalcataPlan::Get().one_sync;
  // vector-leaf training rides the hybrid TWO-SYNC level flows: the exact-fit
  // prefix in depth-limited configs and the SELECTIVE (grow-then-prune) prefix
  // in budget-limited ones, both on the per-plane histogram loop and the
  // batched vector find. The speculative (one-sync) flow derives its child
  // gates from device structs the plane fan-out has not refreshed yet, so it
  // falls back to the classic per-split loop here, as does the complete
  // non-quantized device tree (NonquantDeviceTreeShape).
  if (vec_num_targets_ > 1) {
    use_hybrid_one_sync_ = false;
  }
  cuda_best_split_finder_.reset(new CUDABestSplitFinder(cuda_histogram_constructor_->cuda_hist(),
    train_data_, this->share_state_->feature_hist_offsets(), select_features_by_node_, config_));
  cuda_best_split_finder_->Init();
  if (nccl_communicator_ != nullptr) {
    cuda_best_split_finder_->SetNCCLInfo(nccl_communicator_, nccl_stream_);
  }
  // cuda_plan key level_bynode_masks: feature_fraction_bynode < 1 without interaction constraints draws keyed
  // per-node masks in every flow, and the level flows take them (LevelFlowsTakeNodeMasks); interaction constraints
  // keep the shared-stream draws and the per-split loop
  bynode_keyed_ = FalcataPlan::Get().level_bynode_masks && SamplesNodeFeatures(*config_) &&
    config_->interaction_constraints_vector.empty();
  bynode_level_masks_ = bynode_keyed_;
  cuda_best_split_finder_->EnableLevelNodeMasks(bynode_level_masks_);
  bynode_tree_count_ = 0;
  tree_count_ = 0;
  // Wire the histogram subtraction completion events into the best split finder so
  // per-leaf FindBestSplits kernels are ordered after histogram subtraction
  // via cudaStreamWaitEvent instead of per-split device syncs.
  cuda_best_split_finder_->SetHistogramEvents(
    cuda_histogram_constructor_->subtract_done_events());
  SyncHistFP32();
  if (cuda_histogram_constructor_->fp32_hist_requested() && !config_->use_quantized_grad) {
    Log::Debug("CUDAHistogramConstructor: fp32 histogram mode %s",
               cuda_histogram_constructor_->hist_fp32() ? "engaged" : "unsupported for this training, using fp64");
  }
  if (config_->tree_growth == std::string("oblivious")) {
    cuda_best_split_finder_->SetCEGB({}, {}, 0.0, 0.0, train_data_);
    if (ObliviousCEGBState::HasPenaltyConfig(config_)) {
      if (cuda_oblivious_trainer_ == nullptr) {
        cuda_oblivious_trainer_.reset(new CUDAObliviousTreeTrainer());
      }
      cuda_oblivious_trainer_->SetCEGB(config_, train_data_, /*preserve_history=*/false);
    } else if (cuda_oblivious_trainer_ != nullptr) {
      cuda_oblivious_trainer_->SetCEGB(config_, train_data_, /*preserve_history=*/false);
    }
  } else {
    cuda_best_split_finder_->SetCEGB(config_->cegb_penalty_feature_coupled,
                                     config_->cegb_penalty_feature_lazy,
                                     config_->cegb_tradeoff,
                                     config_->cegb_penalty_split,
                                     train_data_);
    if (cuda_oblivious_trainer_ != nullptr) {
      cuda_oblivious_trainer_->SetCEGB(config_, train_data_, /*preserve_history=*/false);
    }
  }

  leaf_best_split_feature_.resize(config_->num_leaves, -1);
  leaf_best_split_threshold_.resize(config_->num_leaves, 0);
  leaf_best_split_default_left_.resize(config_->num_leaves, 0);
  leaf_num_data_.resize(config_->num_leaves, 0);
  leaf_data_start_.resize(config_->num_leaves, 0);
  leaf_sum_gradients_.resize(config_->num_leaves, 0.0f);
  leaf_sum_hessians_.resize(config_->num_leaves, 0.0f);

  use_monotone_constraints_ = !config_->monotone_constraints.empty();
  use_monotone_intermediate_ = use_monotone_constraints_ &&
    (config_->monotone_constraints_method == std::string("intermediate"));
  use_monotone_advanced_ = use_monotone_constraints_ &&
    (config_->monotone_constraints_method == std::string("advanced"));
  if (use_monotone_constraints_) {
    leaf_constraint_min_.resize(config_->num_leaves, -std::numeric_limits<double>::max());
    leaf_constraint_max_.resize(config_->num_leaves, std::numeric_limits<double>::max());
    // config_->monotone_constraints is real-indexed; map to inner feature index.
    monotone_constraints_.resize(train_data_->num_features(), 0);
    for (int inner_feature_index = 0; inner_feature_index < train_data_->num_features(); ++inner_feature_index) {
      const int real_feature_index = train_data_->RealFeatureIndex(inner_feature_index);
      monotone_constraints_[inner_feature_index] =
        config_->monotone_constraints[real_feature_index];
    }
    if (UseShadowMonotoneTree()) {
      cuda_leaf_constraints_.reset(
        LeafConstraintsBase::Create(base_config_, config_->num_leaves, train_data_->num_features()));
      cuda_leaf_constraints_->SetFeatureMeta(train_data_);
      monotone_leaf_splits_cache_.Resize(static_cast<size_t>(config_->num_leaves));
      monotone_best_splits_.resize(static_cast<size_t>(config_->num_leaves));
    }
  }

  if (!boosting_on_cuda_) {
    const size_t grad_planes = static_cast<size_t>(std::max(1, vec_full_targets_ > 1 ? vec_full_targets_ : vec_num_targets_));
    cuda_gradients_.Resize(static_cast<size_t>(num_data_) * grad_planes);
    cuda_hessians_.Resize(static_cast<size_t>(num_data_) * grad_planes);
  }
  AllocateBitset();

  // vector-leaf gates read has_categorical_feature_, which AllocateBitset
  // just derived from the dataset
  if (vec_num_targets_ > 1) {
    CheckVectorLeafSupported();
    cuda_best_split_finder_->InitVectorMode(vec_num_targets_);
    vec_plane_structs_.Resize(2 * static_cast<size_t>(vec_num_targets_));
    vec_root_sum_gradients_.resize(vec_num_targets_, 0.0);
    vec_root_sum_hessians_.resize(vec_num_targets_, 0.0);
  }

  num_cat_threshold_ = 0;

  if (config_->use_quantized_grad) {
    cuda_leaf_gradient_stat_buffer_.Resize(config_->num_leaves);
    cuda_leaf_hessian_stat_buffer_.Resize(config_->num_leaves);
    // effective_quant_bins_ / fixedpoint_quant_ were resolved at the top of Init
    // so the histogram constructor and the discretizer agree on the bin count.
    const bool fp_stochastic = fixedpoint_quant_ ? false : config_->stochastic_rounding;
    // one random-offset slot per TREE: multiclass trains num_class trees per
    // iteration, and the discretizer's iter_ counter advances once per tree
    cuda_gradient_discretizer_.reset(new CUDAGradientDiscretizer(
      effective_quant_bins_, config_->num_iterations * std::max(config_->num_class, 1), config_->seed, is_constant_hessian, fp_stochastic));
    // vector-leaf mode discretizes one plane per target, each at its own
    // gradient scale; scalar training is the single-plane case
    cuda_gradient_discretizer_->SetNumPlanes(std::max(1, vec_num_targets_));
    cuda_gradient_discretizer_->SetRobustScale(fixedpoint_robust_scale_);
    // error feedback debiases fixedpoint's deterministic rounding; stochastic
    // rounding is already unbiased and never gets it; SketchBoost rotates the
    // gradient projection basis every round, so EF is disabled while sketching
    const bool enable_ef = fixedpoint_quant_ && FalcataPlan::Get().quant_ef &&
                           vec_sketch_method_ == VecSketchMethod::kNone;
    cuda_gradient_discretizer_->SetErrorFeedback(
        enable_ef,
        std::max(vec_num_targets_ > 1 ? vec_num_targets_ : config_->num_class, 1));
    if (multiclass_ef_source_ != nullptr && multiclass_ef_source_->cuda_gradient_discretizer_ != nullptr) {
      CUDAGradientDiscretizer* src_disc = multiclass_ef_source_->cuda_gradient_discretizer_.get();
      cuda_gradient_discretizer_->SetSharedErrorFeedbackBuffer(src_disc->ef_residuals_data(),
                                                               src_disc->ef_residuals_size());
    }
    cuda_gradient_discretizer_->SetNCCLInfo(nccl_communicator_, nccl_gpu_rank_, local_gpu_rank_, gpu_device_id_, global_num_data_);
    cuda_gradient_discretizer_->SetGlobalDataStartIndex(global_data_start_index_);
    cuda_gradient_discretizer_->Init(num_data_, config_->num_leaves, train_data_->num_features(), train_data_);
  } else {
    cuda_gradient_discretizer_.reset(nullptr);
  }

  #ifdef DEBUG
  host_gradients_.resize(num_data_, 0.0f);
  host_hessians_.resize(num_data_, 0.0f);
  #endif  // DEBUG

  if (config_->linear_tree) {
    InitLinearTreeCUDA(train_data_);
  } else if (config_->split_axis == std::string("sparse_oblique")) {
    InitRawDataCUDA(train_data_);
  }
  colmajor_fill_pending_ = cuda_histogram_constructor_->ColMajorFillApplicable();
  colmajor_fill_trees_seen_ = 0;
  // colmajor_direct: the bin matrix has no row-major copy yet; its view is chosen now that the split finder, the
  // data partition and the histograms are allocated, so free memory already accounts for them
  InitViewRegime("train()");
}

// colmajor_direct: what training can still allocate once the regime's view exists, the compact regime's memory
// check (CUDAHistogramConstructor::ChooseViewRegime). As colmajor_fill's reserve, without the compact-view growth
// (the check counts the whole compact view), plus the booster's per-row state allocated after this learner's Init
// (scores, gradients and hessians per output; already allocated, and so counted twice, at a later re-choice):
//  - the split finder's per-level output and the quantized bit-change scratch for up to num_leaves / 2 + 2 pairs,
//    and with NCCL the level reduce buffer;
//  - 256 MiB for everything smaller.
size_t CUDASingleGPUTreeLearner::DirectViewReserveBytes() const {
  constexpr size_t kHeadroom = 256ULL << 20;
  const int max_pairs = config_->num_leaves / 2 + 2;
  size_t reserve = kHeadroom + cuda_best_split_finder_->HybridLevelGrowthBytes(max_pairs) +
                   cuda_histogram_constructor_->BitChangeScratchGrowthBytes(max_pairs);
  if (nccl_communicator_ != nullptr) {
    const size_t elems = static_cast<size_t>(max_pairs) * static_cast<size_t>(num_total_bin_) * 2;
    reserve += cuda_nccl_reduce_buf_.Size() >= elems ? 0 : elems * sizeof(double);
  }
  const size_t outputs = static_cast<size_t>(std::max(1, config_->num_class));
  reserve += static_cast<size_t>(num_data_) * outputs * (sizeof(double) + 2 * sizeof(score_t));
  return reserve;
}

void CUDASingleGPUTreeLearner::InitViewRegime(const char* why) {
  RefreshSeqEvalRowDataCompatible();
  if (!cuda_histogram_constructor_->colmajor_direct()) {
    return;
  }
  view_decided_ff_ = config_->feature_fraction;
  cuda_histogram_constructor_->ChooseViewRegime(DirectViewReserveBytes(), BuildsOneByteSplitView(),
                                                TreesReadFullMatrix(), why);
}

// colmajor_fill sizing. The column-major copy of the 4-bit row matrix is the largest optional allocation training
// makes (as large as the row data itself) and, being optional, must never be what runs the device out of memory.
// It is therefore made before the SECOND tree, not at Init: by then the booster's scores, gradients and bag
// indices, the training and validation sets' device columns, the data partition, the gradient discretizer,
// linear-tree data and the first tree's compact views and level buffers all exist, so free device memory already
// accounts for them, multiclass and vector-leaf per-row state included. This returns what can still be allocated
// after that point, as an upper bound computed from the shape:
//  - the split finder's per-level output for up to num_leaves / 2 + 2 pairs (the graph loop's worst case) with its
//    categorical and vector-payload slabs, the quantized bit-change histogram scratch (pairs x total bins) and,
//    with NCCL, the level reduce buffer, each counted in full while short of that bound, since a growing Resize
//    holds the old block until the new one is allocated;
//  - the compact views growing as later trees' samples fall differently into the feature partitions;
//  - 256 MiB (the same headroom EnsureCompactColumnBuffer keeps) for everything smaller: per-level metadata, tree
//    buffers, allocator granularity.
// Nothing is reserved for the classic per-column split view (one byte per sampled value): the flows without the
// packed split read build it with each tree's compact view (BuildsOneByteSplitView), and the flows with it build it
// only in a leaf-wise tail (ApplySplit -> EnsureClassicColumnView), which they reach only when the batched root
// search found no split and the classic one did (the device tree's root tail): depth-limited growth (num_leaves + 1 >=
// 2^max_depth) cannot bind the budget before its last level, whose children all sit at max_depth and are applied as
// one batched partial level (ArbitrateLevelBudget), and selective growth builds the complete tree.
// Not covered: device memory taken outside this booster's training once the copy exists, e.g. a validation set
// added after the first tree, GPU prediction from a callback, or a ResetConfig that raises num_leaves or
// feature_fraction; colmajor_fill:off leaves that memory free.
size_t CUDASingleGPUTreeLearner::ColMajorFillReserveBytes() const {
  constexpr size_t kHeadroom = 256ULL << 20;
  const int max_pairs = config_->num_leaves / 2 + 2;
  size_t reserve = kHeadroom + cuda_best_split_finder_->HybridLevelGrowthBytes(max_pairs) +
                   cuda_histogram_constructor_->BitChangeScratchGrowthBytes(max_pairs) +
                   cuda_histogram_constructor_->CompactViewGrowthBytes();
  if (nccl_communicator_ != nullptr) {
    const size_t elems = static_cast<size_t>(max_pairs) * static_cast<size_t>(num_total_bin_) * 2;
    reserve += cuda_nccl_reduce_buf_.Size() >= elems ? 0 : elems * sizeof(double);
  }
  return reserve;
}

void CUDASingleGPUTreeLearner::MaybeInitColMajorFill() {
  if (!colmajor_fill_pending_ || colmajor_fill_trees_seen_++ == 0) {
    return;
  }
  colmajor_fill_pending_ = false;
  cuda_histogram_constructor_->InitColMajorFill(ColMajorFillReserveBytes());
}

// cuda_precision=fp32: the split search of vector leaves takes the rounding errors of histogram subtraction for
// real sums when they exceed its fp64 tolerances: a target without labels in a node has Hessian 0 there, the imputed
// bin depends on which bins are empty, and a monotone split on whether the outputs of the children differ.
const char* CUDASingleGPUTreeLearner::VectorHistFP64Reason() const {
  if (nccl_communicator_ != nullptr || fp_merge_state_ != nullptr || multigpu_ensemble_shard_) {
    return "training on several GPUs";
  }
  if (config_->era_split_mode != std::string("none")) {
    return "era_split_mode";
  }
  if (vec_hessian_planes_ > 0) {
    return LabelMetadata().label_missing() != nullptr ? "missing labels" : "an objective with a Hessian per target";
  }
  if (config_->missing_value_policy != std::string("default_direction")) {
    return "missing_value_policy";
  }
  if (!config_->monotone_constraints.empty()) {
    return "monotone_constraints";
  }
  return nullptr;
}

const char* CUDASingleGPUTreeLearner::VectorHistFP64Cause() const {
  if (config_->gpu_use_dp) {
    return "gpu_use_dp=true";
  }
  if (FalcataPlan::Get().nonquant_deterministic) {
    return "deterministic histograms (deterministic=true or cuda_plan key nonquant_deterministic)";
  }
  if (cuda_histogram_constructor_->sparse_row_data()) {
    return "sparse histograms";
  }
  if (cuda_histogram_constructor_->has_categorical_feature()) {
    return "categorical features";
  }
  return "histograms that were set up in double precision";  // e.g. a changed parameter
}

// The fp32 histogram layout does not cover the large-bin global-memory find
// path or forced splits (their gather kernel reads hist_t): fall back to fp64
// there, take cross-rank consensus under NCCL so every rank uses the same
// collective element type, then hand the resolved mode to the best split finder.
void CUDASingleGPUTreeLearner::SyncHistFP32() {
  if (vec_num_targets_ > 1 && !GrowsObliviousVectorTrees() && !config_->use_quantized_grad) {
    const bool requested = config_->ResolvedCudaPrecision() == CudaPrecision::kFP32;
    const char* reason = VectorHistFP64Reason();
    if (!requested || reason != nullptr) {
      cuda_histogram_constructor_->DisableHistFP32();
    }
    if (requested && !cuda_histogram_constructor_->hist_fp32()) {
      reason = reason != nullptr ? reason : VectorHistFP64Cause();
      if (warned_fp32_reason_ != reason && forest_row_data_source_ == nullptr && nccl_gpu_rank_ <= 0 && fp_rank_ <= 0) {
        warned_fp32_reason_ = reason;
        Log::Warning("cuda_precision=fp32 has no effect on multi-target vector leaves with %s: they use double "
                     "precision.", reason);
      }
    }
  }
  if (cuda_histogram_constructor_->hist_fp32() &&
      (cuda_best_split_finder_->use_global_memory() ||
       !config_->forcedsplits_filename.empty() ||
       (config_->missing_value_policy != std::string("default_direction") &&
        cuda_histogram_constructor_->has_missing_numerical_feature()))) {
    cuda_histogram_constructor_->DisableHistFP32();
  }
  if (nccl_communicator_ != nullptr) {
    // Keep fp32 histograms under NCCL opt-in (FALCATA_NCCL_FP32_HIST=1) until
    // 2xGPU hardware parity verification completes; default stays on verified fp64.
    // Always run the cross-rank ncclMin consensus so mismatched per-node env vars
    // cannot diverge or hang in multi-machine runs.
    const char* nccl_fp32_env = std::getenv("FALCATA_NCCL_FP32_HIST");
    const bool allow_nccl_fp32 =
        nccl_fp32_env != nullptr && nccl_fp32_env[0] == '1' && nccl_fp32_env[1] == '\0';
    int32_t local_flags[2] = {
        (allow_nccl_fp32 && cuda_histogram_constructor_->hist_fp32()) ? 1 : 0,
        cuda_histogram_constructor_->NonquantClassicFallback() ? 0 : 1,
    };
    int32_t global_flags[2] = {local_flags[0], local_flags[1]};
    if (cuda_nccl_scalar_i32_buf_.Size() < 2) {
      cuda_nccl_scalar_i32_buf_.Resize(2);
    }
    CopyFromHostToCUDADeviceAsync<int32_t>(
        cuda_nccl_scalar_i32_buf_.RawData(), local_flags, 2, nccl_stream_, __FILE__, __LINE__);
    NCCLAllReduce<int32_t>(
        cuda_nccl_scalar_i32_buf_.RawDataReadOnly(),
        cuda_nccl_scalar_i32_buf_.RawData(),
        2, ncclInt32, ncclMin, nccl_communicator_, nccl_stream_);
    RecordNCCLTraffic(&nccl_meta_bytes_sent_, 2 * sizeof(int32_t), /*is_allreduce=*/true);
    CopyFromCUDADeviceToHostAsync<int32_t>(
        global_flags, cuda_nccl_scalar_i32_buf_.RawDataReadOnly(), 2, nccl_stream_, __FILE__, __LINE__);
    SynchronizeCUDAStream(nccl_stream_, __FILE__, __LINE__);
    if (global_flags[0] == 0 && cuda_histogram_constructor_->hist_fp32()) {
      cuda_histogram_constructor_->DisableHistFP32();
    }
    if (global_flags[1] == 0) {
      cuda_histogram_constructor_->ForceNonquantClassicFallback();
    }
  }
  cuda_best_split_finder_->SetHistFP32(cuda_histogram_constructor_->hist_fp32());
}

void CUDASingleGPUTreeLearner::BeforeTrain() {
  if (cuda_wide_tree_learner_ != nullptr) return;
#ifdef FALCATA_WHOLE_MAP_ONLY_FAULT_TEST
  WholeMapOnlyFaultCheckpoint(this, WholeMapOnlyFaultPoint::BeforeRootReuse);
#endif
  prefill_launched_this_tree_ = false;
  // Asked anew for every tree: weights can be set or cleared on the same Dataset, and a feature view's gradients come
  // from the labels and weights of the training data.
  cuda_best_split_finder_->SetWeightedRows(LabelMetadata().weights() != nullptr);
  {
    const FalcataPlan& plan = FalcataPlan::Get();
    if (cuda_histogram_constructor_->compact_view_active() &&
        (plan.compact_prefill ||
         (plan.compact_prefill_dt && cuda_histogram_constructor_->has_alt_compact_buffer()))) {
      // Record an event on stream 0 after the previous tree's UpdateScore / OOB / GetGradients so
      // the next tree's prefill into *_alt_ buffers waits on the GPU without a host sync.
      cuda_histogram_constructor_->RecordPrevTreeDone();
    }
  }
  const data_size_t root_num_data = cuda_data_partition_->root_num_data();
  if (!boosting_on_cuda_) {
    const size_t grad_count = static_cast<size_t>(num_data_) *
      static_cast<size_t>(std::max(1, vec_full_targets_ > 1 ? vec_full_targets_ : vec_num_targets_));
    CopyFromHostToCUDADevice<score_t>(cuda_gradients_.RawData(), gradients_, grad_count, __FILE__, __LINE__);
    CopyFromHostToCUDADevice<score_t>(cuda_hessians_.RawData(), hessians_, grad_count, __FILE__, __LINE__);
    gradients_ = cuda_gradients_.RawData();
    hessians_ = cuda_hessians_.RawData();
  }

  const data_size_t* leaf_splits_init_indices =
    cuda_data_partition_->use_bagging() ? cuda_data_partition_->cuda_data_indices() : nullptr;
  cuda_data_partition_->BeforeTrain();
  if (vec_full_targets_ > 1) {
    vector_leaf_cpu::CheckObliviousHessians(config_, LabelMetadata());
  }
  ResolveVectorHessianMode();  // the labels, and whether some are missing, may have been replaced
  if (vec_needs_full_refit_) {
    vec_full_gradients_ = gradients_;
    vec_full_hessians_ = hessians_;
    PrepareVectorSketchBeforeTrain(leaf_splits_init_indices, root_num_data);
  } else {
    vec_full_gradients_ = nullptr;
    vec_full_hessians_ = nullptr;
    vec_plane_scales_.assign(static_cast<size_t>(vec_sketch_targets_), 1.0);
    vec_plane_hessian_.assign(static_cast<size_t>(vec_sketch_targets_), -1);
  }
  if (vec_num_targets_ > 1) {
    CHECK_EQ(vec_num_targets_, vec_sketch_targets_ + vec_hessian_planes_);
    if (vec_labels_differ_) {
      ReportSketchWithMissingLabels(vec_sketch_method_ == VecSketchMethod::kRandomProj);
    }
    cuda_best_split_finder_->SetVectorTargets(vec_plane_scales_, vec_plane_hessian_);
    cuda_best_split_finder_->SetVectorRowHessians(LabelMetadata().label_missing() != nullptr ? hessians_ : nullptr);
  }

  #ifdef DEBUG
  CopyFromCUDADeviceToHost<score_t>(host_gradients_.data(), gradients_, static_cast<size_t>(num_data_), __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<score_t>(host_hessians_.data(), hessians_, static_cast<size_t>(num_data_), __FILE__, __LINE__);
  #endif  // DEBUG
#ifdef FALCATA_WHOLE_MAP_ONLY_FAULT_TEST
  WholeMapOnlyFaultCheckpoint(this, WholeMapOnlyFaultPoint::AfterRootInit);
#endif
  if (config_->linear_tree && config_->linear_split_gain && vec_num_targets_ <= 1) {
    // GBDT-PL uses full-precision FP64 normal equations directly from gradients_/hessians_,
    // so skip gradient discretization, leaf-wise histogram zeroing, and root-sum readbacks.
    cuda_data_partition_->SetQuantizedGradHess(nullptr);
    root_sums_deferred_ = false;
    leaf_num_data_[0] = root_num_data;
    if (forest_next_sample_ready_) {
      col_sampler_.SetByTreeSample(forest_next_sample_);
      forest_next_sample_ready_ = false;
    } else {
      col_sampler_.ResetByTree();
    }
    CUDAColumnData* col_data = ColumnView();
    if (!(FalcataPlan::Get().orig_split_view && col_data != nullptr && col_data->has_original_column_view())) {
      const std::vector<int8_t>& bytree_mask = col_sampler_.is_feature_used_bytree();
      cuda_histogram_constructor_->SetFeatureUsedBytree(bytree_mask);
      cuda_histogram_constructor_->RequestFusedRootHist(false, false);
      cuda_histogram_constructor_->AllowCode5View(!BuildsOneByteSplitView());
      cuda_histogram_constructor_->BuildCompactView(bytree_mask);
    }
    BuildCompactColumnView();
    leaf_data_start_[0] = 0;
    smaller_leaf_index_ = 0;
    larger_leaf_index_ = -1;
    whole_host_leaf_cache_stale_ = false;
    return;
  }
  if ((config_->tree_growth == std::string("oblivious") ||
       config_->era_split_mode != std::string("none") ||
       config_->split_axis == std::string("sparse_oblique")) &&
      (vec_num_targets_ <= 1 || config_->era_split_mode != std::string("none") || GrowsObliviousVectorTrees()) &&
      nccl_communicator_ == nullptr && fp_merge_state_ == nullptr) {
    if (config_->use_quantized_grad) {
      constexpr double kFixedpointHessianRidgeQuanta = 4.0;
      constexpr double kBaggedHessianRidgeQuanta = 1.0;
      const bool hessians_exact = share_state_->is_constant_hessian &&
                                  train_data_->metadata().weights() == nullptr;
      oblivious_hessian_ridge_quanta_ =
          fixedpoint_quant_ && quant_hessian_ridge_off_ ? 0.0 :
          fixedpoint_quant_ && !hessians_exact ? kFixedpointHessianRidgeQuanta :
          cuda_data_partition_->use_bagging() ? kBaggedHessianRidgeQuanta : 0.0;
      quant_hessian_ridge_active_ = fixedpoint_quant_ && oblivious_hessian_ridge_quanta_ > 0.0;
      if (cuda_data_partition_->use_bagging()) {
        cuda_gradient_discretizer_->SetBagForThisTree(
            cuda_data_partition_->cuda_data_indices(), cuda_data_partition_->root_num_data());
      } else {
        cuda_gradient_discretizer_->SetBagForThisTree(nullptr, 0);
      }
      cuda_gradient_discretizer_->SetHessiansConstant(share_state_->is_constant_hessian &&
                                                      train_data_->metadata().weights() == nullptr &&
                                                      vec_num_targets_ <= 1);
      cuda_gradient_discretizer_->SetNextEfSlot(next_quant_ef_slot_);
      next_quant_ef_slot_ = -1;
      cuda_gradient_discretizer_->DiscretizeGradients(num_data_, gradients_, hessians_);
      for (int k = 1; k < vec_num_targets_; ++k) {
        cuda_gradient_discretizer_->DiscretizeGradientsForPlane(
            k, num_data_, gradients_ + static_cast<size_t>(k) * num_data_, hessians_);
      }
    }
    cuda_data_partition_->SetQuantizedGradHess(nullptr);
    root_sums_deferred_ = true;
    leaf_num_data_[0] = root_num_data;
    if (forest_next_sample_ready_) {
      col_sampler_.SetByTreeSample(forest_next_sample_);
      forest_next_sample_ready_ = false;
    } else {
      col_sampler_.ResetByTree();
    }
    // Skip dead leaf-wise histogram zeroing, root-sum readback, and compact row-major view rebuild
    // when original per-column GPU buffers are already resident (all datasets <= 8 GiB), or for
    // oblivious vector trees which read column_data directly.
    CUDAColumnData* col_data = ColumnView();
    if (!GrowsObliviousVectorTrees() &&
        !(FalcataPlan::Get().orig_split_view && col_data != nullptr && col_data->has_original_column_view())) {
      const std::vector<int8_t>& bytree_mask = col_sampler_.is_feature_used_bytree();
      cuda_histogram_constructor_->SetFeatureUsedBytree(bytree_mask);
      cuda_histogram_constructor_->RequestFusedRootHist(false, false);
      cuda_histogram_constructor_->AllowCode5View(!BuildsOneByteSplitView());
      cuda_histogram_constructor_->BuildCompactView(bytree_mask);
    }
    BuildCompactColumnView();
    leaf_data_start_[0] = 0;
    smaller_leaf_index_ = 0;
    larger_leaf_index_ = -1;
    whole_host_leaf_cache_stale_ = false;
    return;
  }
  bool larger_leaf_initialized = false;
  if (config_->use_quantized_grad) {
    // l2 ridge in hessian quanta in every discretized find kernel -- scalar
    // (FindBestSplitsDiscretizedForLeafKernel,
    // FindBestSplitsDiscretizedForLevelKernel) and vector
    // (FindBestSplitsDiscretizedVectorInner) alike -- wherever a child's
    // quantized hessian sum can fall far below its true hessian mass:
    //  - fixedpoint training whose hessians vary per row (softmax, logistic,
    //    weighted rows), bagged or not: kFixedpointHessianRidgeQuanta. Each
    //    subquantum hessian arrives as error-feedback quanta that are off by
    //    up to one quantum apiece, so a child's recorded H is uncertain by
    //    several quanta, not one; four is the size that keeps lambda_l2 = 0
    //    softmax training with saturating rare classes out of the collapse
    //    (tests/gates/canonical.py covtype-fixedpoint holds it);
    //  - other bagged training: one quantum, against the per-bag redraw of
    //    the rounding noise;
    //  - otherwise none: a constant unweighted hessian quantizes to exactly
    //    quant_bins per row, and unbagged stochastic training keeps the
    //    unridged math, so those models are bit-identical.
    constexpr double kFixedpointHessianRidgeQuanta = 4.0;
    constexpr double kBaggedHessianRidgeQuanta = 1.0;
    const bool hessians_exact = share_state_->is_constant_hessian &&
                                train_data_->metadata().weights() == nullptr;
    const double hessian_ridge_quanta =
        fixedpoint_quant_ && quant_hessian_ridge_off_ ? 0.0 :
        fixedpoint_quant_ && !hessians_exact ? kFixedpointHessianRidgeQuanta :
        cuda_data_partition_->use_bagging() ? kBaggedHessianRidgeQuanta : 0.0;
    quant_hessian_ridge_active_ = fixedpoint_quant_ && hessian_ridge_quanta > 0.0;
    oblivious_hessian_ridge_quanta_ = hessian_ridge_quanta;
    cuda_best_split_finder_->SetHessianRidgeQuanta(hessian_ridge_quanta);
    if (cuda_data_partition_->use_bagging()) {
      cuda_gradient_discretizer_->SetBagForThisTree(
          cuda_data_partition_->cuda_data_indices(), cuda_data_partition_->root_num_data());
    } else {
      cuda_gradient_discretizer_->SetBagForThisTree(nullptr, 0);
    }
    // cuda_plan key const_hess_reads: the objective's IsConstantHessian (false under GOSS, which rescales
    // hessians) promises one hessian value for every row; dataset weights would scale it per row (MAPE reports a
    // constant hessian even then), and vector leaves share the array across planes
    cuda_gradient_discretizer_->SetHessiansConstant(share_state_->is_constant_hessian &&
                                                    train_data_->metadata().weights() == nullptr &&
                                                    vec_num_targets_ <= 1);
    // cuda_plan key partition_pack_gh: decided per tree right before the histogram constructor's BeforeTrain, in
    // both the fused (discretize_root_sums) and the unfused discretize branch below
    const auto set_partition_pack_gh = [this]() {
      const FalcataPlan& pack_plan = FalcataPlan::Get();
      const size_t gh_bytes = static_cast<size_t>(num_data_) * sizeof(int32_t);
      const size_t l2_budget = cuda_histogram_constructor_->l2_persist_budget();
      // Auto-gate: engage only when the construct kernel family actually reads leaf_gh_in_leaf (dense shared-memory
      // batched or 4-bit pair-joint; exclude sparse, global-memory, and non-pair 4-bit from auto so L2 pinning is
      // never skipped for kernels that still gather randomly) AND packing pays. Explicit :on forces all hybrid shapes.
      const bool construct_reads_packed_gh = cuda_histogram_constructor_->SupportsBatchedLevel() &&
        (!cuda_histogram_constructor_->is_4bit_rowdata() || cuda_histogram_constructor_->PairJointServesView());
      const bool pack_gh_pays = pack_plan.partition_pack_gh_forced ||
        (construct_reads_packed_gh &&
         ((l2_budget == 0 || gh_bytes > l2_budget) ||
          (!cuda_histogram_constructor_->is_4bit_rowdata() &&
           cuda_histogram_constructor_->num_feature_partitions() >= 4)));
      const bool pack_gh_want = pack_plan.partition_pack_gh && pack_gh_pays && use_hybrid_growth_ &&
        vec_num_targets_ <= 1 && fp_merge_state_ == nullptr && !config_->linear_tree;
      const bool pack_gh_active = cuda_data_partition_->SetQuantizedGradHess(
        pack_gh_want ? reinterpret_cast<const int32_t*>(cuda_gradient_discretizer_->discretized_gradients_and_hessians())
                     : nullptr);
      if (FalcataDebug().diag && pack_gh_active && !partition_pack_gh_diag_logged_) {
        partition_pack_gh_diag_logged_ = true;
        fprintf(stderr, "[hybrid-diag] partition_pack_gh: active (rows=%d, gh_bytes=%zu, l2_budget=%zu, forced=%d)\n",
                num_data_, gh_bytes, l2_budget, pack_plan.partition_pack_gh_forced ? 1 : 0);
      }
      cuda_histogram_constructor_->SetSkipGradL2Pin(pack_gh_active);
    };
    // cuda_plan key async_tree_start: the root sums are first needed by the level prefix
    // (TrainLevelWisePrefix's EnsureRootSumsReadBack; Train reads them back itself before any other flow), so
    // the synchronous readback -- which waits for the histogram zeroing and the root sum kernels -- moves behind
    // the column sample, the metadata uploads and the fill launch instead of holding them back
    bool selective_multiclass_defer = false;
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
    selective_multiclass_defer = multiclass_stream_active_ && SelectiveDeviceTree();
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
    root_sums_deferred_ = AsyncTreeStart() && vec_num_targets_ <= 1 && nccl_communicator_ == nullptr &&
                          fp_merge_state_ == nullptr && HybridGrowthUsable() &&
                          (!UseSelectiveGrowth() || selective_multiclass_defer);
    // cuda_plan key discretize_root_sums: fuse the per-1024-row chunk root sums (and plane scale snapshot) into
    // DiscretizeGradientsKernel on unbagged scalar trees (both single-GPU and data-parallel NCCL), skipping
    // CUDAInitValuesChunkWarpKernel (single-GPU PDL-chains into CUDAInitValuesKernel4; NCCL feeds ReduceGradKernel
    // -> grouped AllReduce -> CUDAInitSetValuesKernel)
    const bool fuse_root_sums =
        FalcataPlan::Get().discretize_root_sums &&
        leaf_splits_init_indices == nullptr &&
        root_num_data == num_data_ &&
        vec_num_targets_ <= 1 &&
        num_data_ > 0 &&
        cuda_gradient_discretizer_->num_reduce_blocks() ==
            cuda_smaller_leaf_splits_->num_blocks_init_from_gradients();
    const int cur_ef_slot = next_quant_ef_slot_;
    next_quant_ef_slot_ = -1;
    const bool reuse_discretized = reuse_discretized_gradients_once_;
    reuse_discretized_gradients_once_ = false;
    if (force_classic_growth_once_) {
      root_sums_deferred_ = false;
    }
    if (reuse_discretized) {
      set_partition_pack_gh();
      cuda_histogram_constructor_->BeforeTrain(
        reinterpret_cast<const score_t*>(cuda_gradient_discretizer_->discretized_gradients_and_hessians()), nullptr);
      cuda_smaller_leaf_splits_->InitValues(
        RootReg(0).lambda_l1,
        config_->lambda_l2,
        RootReg(0).max_delta_step,
        reinterpret_cast<const int16_t*>(cuda_gradient_discretizer_->discretized_gradients_and_hessians()),
        leaf_splits_init_indices,
        cuda_data_partition_->cuda_data_indices(),
        root_num_data,
        cuda_histogram_constructor_->cuda_hist_pointer(),
        &leaf_sum_gradients_[0],
        &leaf_sum_hessians_[0],
        cuda_gradient_discretizer_->grad_scale_ptr(),
        cuda_gradient_discretizer_->hess_scale_ptr(),
        root_sums_deferred_);
    } else if (fuse_root_sums) {
      cuda_gradient_discretizer_->SetNextEfSlot(cur_ef_slot);
      cuda_gradient_discretizer_->DiscretizeGradientsWithRootSums(
        num_data_, gradients_, hessians_,
        cuda_smaller_leaf_splits_->cuda_sum_of_gradients_buffer(),
        cuda_smaller_leaf_splits_->cuda_sum_of_hessians_buffer(),
        cuda_smaller_leaf_splits_->cuda_sum_of_gradients_hessians_buffer());
      cuda_smaller_leaf_splits_->InitValues(
        RootReg(0).lambda_l1,
        config_->lambda_l2,
        RootReg(0).max_delta_step,
        reinterpret_cast<const int16_t*>(cuda_gradient_discretizer_->discretized_gradients_and_hessians()),
        leaf_splits_init_indices,
        cuda_data_partition_->cuda_data_indices(),
        root_num_data,
        cuda_histogram_constructor_->cuda_hist_pointer(),
        &leaf_sum_gradients_[0],
        &leaf_sum_hessians_[0],
        cuda_gradient_discretizer_->grad_scale_ptr(),
        cuda_gradient_discretizer_->hess_scale_ptr(),
        root_sums_deferred_,
        /*precomputed_chunk_sums=*/true);
      cuda_larger_leaf_splits_->InitValues();
      larger_leaf_initialized = true;
      set_partition_pack_gh();
      cuda_histogram_constructor_->BeforeTrain(
        reinterpret_cast<const score_t*>(cuda_gradient_discretizer_->discretized_gradients_and_hessians()), nullptr);
    } else {
      cuda_gradient_discretizer_->SetNextEfSlot(cur_ef_slot);
      cuda_gradient_discretizer_->DiscretizeGradients(num_data_, gradients_, hessians_);
      for (int t = 1; t < vec_num_targets_; ++t) {
        // plane t: target t's gradients at their own scale, plane 0's hessians. The planes after the scored targets
        // hold hessians, which must not be clipped as outliers.
        cuda_gradient_discretizer_->SetRobustScale(fixedpoint_robust_scale_ && t < vec_sketch_targets_);
        cuda_gradient_discretizer_->DiscretizeGradientsForPlane(
          t, num_data_, gradients_ + static_cast<size_t>(t) * num_data_, hessians_);
      }
      cuda_gradient_discretizer_->SetRobustScale(fixedpoint_robust_scale_);
      set_partition_pack_gh();
      cuda_histogram_constructor_->BeforeTrain(
        reinterpret_cast<const score_t*>(cuda_gradient_discretizer_->discretized_gradients_and_hessians()), nullptr);
      cuda_smaller_leaf_splits_->InitValues(
        RootReg(0).lambda_l1,
        config_->lambda_l2,
        RootReg(0).max_delta_step,
        reinterpret_cast<const int16_t*>(cuda_gradient_discretizer_->discretized_gradients_and_hessians()),
        leaf_splits_init_indices,
        cuda_data_partition_->cuda_data_indices(),
        root_num_data,
        cuda_histogram_constructor_->cuda_hist_pointer(),
        &leaf_sum_gradients_[0],
        &leaf_sum_hessians_[0],
        cuda_gradient_discretizer_->grad_scale_ptr(),
        cuda_gradient_discretizer_->hess_scale_ptr(),
        root_sums_deferred_);
    }
    cuda_gradient_discretizer_->SetNumBitsInHistogramBin<false>(0, -1, root_num_data, 0);
    if (nccl_communicator_ != nullptr) {
      const data_size_t global_root_num_data =
          (cuda_data_partition_->use_bagging() && nccl_global_bag_cnt_ >= 0) ? nccl_global_bag_cnt_ : global_num_data_;
      cuda_gradient_discretizer_->SetNumBitsInHistogramBin<true>(0, -1, global_root_num_data, 0);
    }
  } else {
    cuda_data_partition_->SetQuantizedGradHess(nullptr);
    cuda_histogram_constructor_->SetSkipGradL2Pin(false);
    cuda_histogram_constructor_->BeforeTrain(gradients_, hessians_);
    // The single-sync hybrid prefix derives every root gate on-device, so the
    // synchronous root-sum readback (which would block on the histogram-buffer
    // zeroing above) is deferred; EnsureRootSumsReadBack performs it lazily on
    // the paths that do need host root sums. Optimistic: SupportsBatchedLevel
    // may flip once BuildCompactView below runs, which the classic prefix
    // handles by reading the sums back at its start.
    root_sums_deferred_ = !force_classic_growth_once_ && HybridGrowthUsable() && UseOneSyncPrefix();
    // One ownership model of the histogram storage per run (see DetDenseBatchedEligible): a configuration the
    // complete device tree takes never runs the host batched deterministic construct, on any of its trees (the
    // root level and trees the one-sync flow grows build in fixed point, like the device levels)
    cuda_histogram_constructor_->SetDetBatchedAllowed(!NonquantDeviceTreeShape());
    cuda_histogram_constructor_->SetCountCodes(CountHistCodesForTree());
    cuda_smaller_leaf_splits_->InitValues(
      RootReg(0).lambda_l1,
      config_->lambda_l2,
      RootReg(0).max_delta_step,
      gradients_,
      hessians_,
      leaf_splits_init_indices,
      cuda_data_partition_->cuda_data_indices(),
      root_num_data,
      cuda_histogram_constructor_->cuda_hist_pointer(),
      &leaf_sum_gradients_[0],
      &leaf_sum_hessians_[0],
      root_sums_deferred_);
  }
  leaf_num_data_[0] = root_num_data;
  if (!larger_leaf_initialized) {
    cuda_larger_leaf_splits_->InitValues();
  }
  if (vec_num_targets_ > 1) {
    VectorInitRootPlanes(leaf_splits_init_indices, root_num_data);
  }
  if (forest_next_sample_ready_) {
    // cuda_plan key forest_batched: the forest trainer drew this tree's sample in tree order
    col_sampler_.SetByTreeSample(forest_next_sample_);
    forest_next_sample_ready_ = false;
  } else {
    col_sampler_.ResetByTree();
  }
  auto collect_forced_inner_features = [&](std::vector<int>* out_inner) {
    if (forced_split_json_ == nullptr || forced_split_json_->is_null()) {
      return;
    }
    std::queue<Json> fq;
    fq.push(*forced_split_json_);
    while (!fq.empty()) {
      const Json node = fq.front();
      fq.pop();
      if (node.is_null()) {
        continue;
      }
      const auto& items = node.object_items();
      if (items.count("feature") > 0) {
        const int inner = train_data_->InnerFeatureIndex(node["feature"].int_value());
        if (inner >= 0) {
          out_inner->push_back(inner);
        }
      }
      if (items.count("left") > 0) {
        fq.push(node["left"]);
      }
      if (items.count("right") > 0) {
        fq.push(node["right"]);
      }
    }
  };
  if (fp_merge_state_ != nullptr) {
    // feature-parallel: every rank draws the IDENTICAL per-tree sample (same
    // seed, same RNG call sequence) and keeps its stripe of it. The union of
    // the ranks' masks is exactly the sample, so the merged search space
    // matches single-GPU training.
    const std::vector<int8_t>& sample = col_sampler_.is_feature_used_bytree();
    fp_feature_mask_.assign(sample.begin(), sample.end());
    for (int i = 0; i < static_cast<int>(fp_feature_mask_.size()); ++i) {
      if (i % fp_num_ranks_ != fp_rank_) {
        fp_feature_mask_[i] = 0;
      }
    }
    cuda_best_split_finder_->BeforeTrain(fp_feature_mask_);
    std::vector<int> forced_inner;
    collect_forced_inner_features(&forced_inner);
    if (!forced_inner.empty()) {
      std::vector<int8_t> fp_hist_mask = fp_feature_mask_;
      for (const int f : forced_inner) {
        if (f < static_cast<int>(fp_hist_mask.size()) && (f % fp_num_ranks_ == fp_rank_)) {
          fp_hist_mask[static_cast<size_t>(f)] = 1;
        }
      }
      cuda_histogram_constructor_->SetFeatureUsedBytree(fp_hist_mask);
      cuda_histogram_constructor_->BuildCompactView(fp_hist_mask);
    } else {
      cuda_histogram_constructor_->SetFeatureUsedBytree(fp_feature_mask_);
      cuda_histogram_constructor_->BuildCompactView(fp_feature_mask_);
    }
  } else {
    // fused root histogram: the fill sees every row, which is the root leaf only without bagging; the root level
    // of the batched host flow consumes it (EnqueueLevelBestSplitSearch)
    // cuda_plan key bagged_code_view: under bagging the root is the bag, so the fill's histogram of every row is
    // discarded, but the fused fill still runs for the pair-joint code view it writes (pair_code5), which the bagged
    // levels' gathering construct reads like the unbagged ones
    const bool fused_root_shape = FalcataPlan::Get().fused_root_hist && config_->use_quantized_grad &&
      use_hybrid_growth_ && vec_num_targets_ <= 1;
    const bool root_is_every_row = !cuda_data_partition_->use_bagging() && root_num_data == num_data_;
    const bool bagged_code_view = FalcataPlan::Get().bagged_code_view && cuda_data_partition_->use_bagging();
    const bool allow_code5 = !BuildsOneByteSplitView();
    const std::vector<int8_t>& bytree_mask = col_sampler_.is_feature_used_bytree();
    std::vector<int> forced_inner;
    collect_forced_inner_features(&forced_inner);
    std::vector<int8_t> forced_hist_mask;
    const std::vector<int8_t>* hist_mask_ptr = &bytree_mask;
    if (!forced_inner.empty()) {
      forced_hist_mask = bytree_mask;
      for (const int f : forced_inner) {
        if (f < static_cast<int>(forced_hist_mask.size())) {
          forced_hist_mask[static_cast<size_t>(f)] = 1;
        }
      }
      hist_mask_ptr = &forced_hist_mask;
    }
    nccl_rs_active_this_tree_ = false;
    if (nccl_communicator_ != nullptr) {
      PrepareNCCLReduceScatterPlan(bytree_mask);
    }
    const std::vector<int8_t>& finder_mask =
        nccl_rs_active_this_tree_ ? nccl_rs_finder_mask_ : bytree_mask;
    const bool use_prefill_meta = prefill_meta_ready_ && !multiclass_stream_active_ &&
      FalcataPlan::Get().compact_prefill_dt && AsyncTreeStart() &&
      !cuda_histogram_constructor_->view_mask_regime() &&
      nccl_communicator_ == nullptr && forced_inner.empty() &&
      prefill_meta_bitmap_ == bytree_mask;
    prefill_meta_ready_ = false;
    if (use_prefill_meta) {
      // Cross-tree overlapped metadata hit: H2D already completed on prefetch_stream_ during the previous tree.
      // Wait on GPU event + run ONE vectorized MetaBatchScatter into fixed device pointers (zero host loops,
      // zero PCIe wait, zero CUDA graph misses).
      prefill_meta_batch_.ConsumeOnDefaultStream();
      cuda_best_split_finder_->ApplyPrecomputedBeforeTrain(&prefill_finder_state_);
      cuda_histogram_constructor_->ApplyPrecomputedSetFeatureUsedBytree(prefill_hist_feature_state_);
      cuda_histogram_constructor_->RequestFusedRootHist(
        fused_root_shape && (root_is_every_row || bagged_code_view),
        config_->use_quantized_grad && cuda_gradient_discretizer_->GetHistBitsInLeaf<false>(0) <= 16,
        !root_is_every_row);
      cuda_histogram_constructor_->AllowCode5View(allow_code5);
      cuda_histogram_constructor_->BuildCompactView(*hist_mask_ptr);
      cuda_histogram_constructor_->RequestFusedRootHist(false, false);
    } else {
      // cuda_plan key tree_meta_batch: the uploads from here to the compact fill go out as one copy and one scatter
      // (flushed before the fill and any other GPU operation in between, and at the end of this block)
      TreeStartMetaBatchScope meta_batch_scope(
        FalcataPlan::Get().tree_meta_batch && AsyncTreeStart() ?
          &tree_meta_batch_ : nullptr);
      cuda_best_split_finder_->BeforeTrain(finder_mask);
      cuda_histogram_constructor_->SetFeatureUsedBytree(*hist_mask_ptr);
      const bool root_hist_16bit = config_->use_quantized_grad &&
          (nccl_communicator_ != nullptr
               ? cuda_gradient_discretizer_->GetHistBitsInLeaf<true>(0) <= 16
               : cuda_gradient_discretizer_->GetHistBitsInLeaf<false>(0) <= 16);
      cuda_histogram_constructor_->RequestFusedRootHist(
        fused_root_shape && (root_is_every_row || bagged_code_view),
        root_hist_16bit,
        !root_is_every_row);
      // cuda_plan key pair_code5: no code view for a tree whose split path reads the nibble view anyway
      cuda_histogram_constructor_->AllowCode5View(allow_code5);
      cuda_histogram_constructor_->BuildCompactView(*hist_mask_ptr);
      cuda_histogram_constructor_->RequestFusedRootHist(false, false);
      meta_batch_scope.End();
    }
  }
  if (nccl_communicator_ != nullptr) {
    // Always refresh the compacted AllReduce bin index on every NCCL tree (even when
    // ReduceScatter is active for levels) so any non-quantized leaf-wise tail never reads
    // a stale bin index from a previous tree.
    BuildNCCLReduceBinIndex();
    ++nccl_trees_trained_;
  }
  // Build per-tree compact column data for the partition kernels.
  BuildCompactColumnView();
  leaf_data_start_[0] = 0;
  smaller_leaf_index_ = 0;
  larger_leaf_index_ = -1;
  // Only leaf 0 is active now. Its count/start and quantized bit width were reset above; its sums retain
  // the existing root_sums_deferred_ contract. Old nonroot entries stay dead until an ordinary split writes them.
  whole_host_leaf_cache_stale_ = false;

  if (use_monotone_constraints_) {
    std::fill(leaf_constraint_min_.begin(), leaf_constraint_min_.end(),
              -std::numeric_limits<double>::max());
    std::fill(leaf_constraint_max_.begin(), leaf_constraint_max_.end(),
              std::numeric_limits<double>::max());
    if (UseShadowMonotoneTree()) {
      monotone_shadow_tree_.reset(new Tree(config_->num_leaves, false, false));
      cuda_leaf_constraints_->Reset();
      cuda_leaf_constraints_->ShareTreePointer(monotone_shadow_tree_.get());
      for (auto& si : monotone_best_splits_) {
        si.Reset();
      }
    }
  }
  if (!use_monotone_advanced_) {
    cuda_best_split_finder_->ClearAdvancedMonotoneBounds();
  }

  if (nccl_communicator_ != nullptr) {
    leaf_to_hist_index_map_.resize(config_->num_leaves, -1);
    leaf_to_hist_index_map_[0] = 0;
    if (cuda_honest_struct_active_ && cuda_honest_helper_ != nullptr) {
      global_num_data_in_leaf_[0] = cuda_honest_helper_->global_num_structure();
    } else {
      global_num_data_in_leaf_[0] =
          (cuda_data_partition_->use_bagging() && nccl_global_bag_cnt_ >= 0) ? nccl_global_bag_cnt_ : global_num_data_;
    }
  }

  // Legacy compact_prefill (without compact_prefill_dt): launch prefill here at BeforeTrain end.
  // Modern compact_prefill_dt defers prefill until after this tree's root/device_tree launches are
  // submitted so host metadata staging overlaps GPU execution with zero launch delay.
  if (FalcataPlan::Get().compact_prefill && !FalcataPlan::Get().compact_prefill_dt) {
    MaybePrefillNextCompactView();
  }
}

void CUDASingleGPUTreeLearner::InvalidatePrefillMeta() {
  prefill_meta_ready_ = false;
  prefill_meta_batch_.Drain();
  col_sampler_.InvalidatePeek();
  static_packed_view_active_ = false;
  static_packed_view_sig_ = 0;
  static_packed_view_k_ = -1;
  device_level_feature_source_valid_ = false;
  device_level_feature_source_col_data_ = nullptr;
  device_level_feature_source_gen_ = 0;
  if (cuda_histogram_constructor_ != nullptr) {
    cuda_histogram_constructor_->InvalidateCompactPrefill();
  }
}

void CUDASingleGPUTreeLearner::MaybePrefillNextCompactView() {
  if (prefill_launched_this_tree_) {
    return;
  }
  const FalcataPlan& plan = FalcataPlan::Get();
  if (!plan.compact_prefill_dt && !plan.compact_prefill) {
    return;
  }
  // Shared-stream by-node sampling mutates col_sampler_.random_ per node, so peeking next tree's
  // by-tree draw before splits complete would mismatch; keyed by-node masks never touch random_.
  if ((select_features_by_node_ && !bynode_keyed_) || forest_slot_ || forest_next_sample_ready_ ||
      multiclass_stream_active_ ||
      nccl_communicator_ != nullptr || fp_merge_state_ != nullptr || colmajor_fill_pending_ ||
      cuda_histogram_constructor_->view_mask_regime()) {
    return;
  }
  const bool fused_root_shape = plan.fused_root_hist && config_->use_quantized_grad &&
    use_hybrid_growth_ && vec_num_targets_ <= 1;
  const bool root_is_every_row = !cuda_data_partition_->use_bagging();
  const bool bagged_code_view = plan.bagged_code_view && cuda_data_partition_->use_bagging();
  const bool allow_code5 = !BuildsOneByteSplitView();
  const bool do_gpu_data_prefill =
    cuda_histogram_constructor_->compact_view_active() &&
    cuda_histogram_constructor_->ShouldPrefillCompactData(root_is_every_row, fused_root_shape);
  if (!do_gpu_data_prefill) {
    // Keep zero cross-stream event overhead on unbagged single-pass fused_root_hist trees and
    // non-compact trees (e.g. unbagged numerai_v6, year_deep_fixed, epsilon ff=0.5).
    return;
  }
  // Non-mutating RNG peek (cached for O(1) consumption in next tree's ResetByTree; zero RNG corruption on early stop).
  if (!col_sampler_.PeekNextByTree(&prefill_next_mask_)) {
    return;
  }

  // Overlap next tree's host metadata computation + async pinned H2D staging on low-priority prefetch_stream_
  // alongside the GPU compact data prefill.
  prefill_meta_ready_ = false;
  if (plan.compact_prefill_dt && AsyncTreeStart()) {
    prefill_meta_batch_.BeginPrepare();
    const bool ok = cuda_best_split_finder_->PrecomputeBeforeTrain(
                      prefill_next_mask_, &prefill_meta_batch_, &prefill_finder_state_) &&
                    cuda_histogram_constructor_->PrecomputeSetFeatureUsedBytree(
                      prefill_next_mask_, &prefill_meta_batch_, &prefill_hist_feature_state_);
    if (ok && prefill_meta_batch_.SubmitAsync(cuda_histogram_constructor_->prefetch_stream())) {
      prefill_meta_ready_ = true;
      prefill_meta_bitmap_ = prefill_next_mask_;
    } else {
      prefill_meta_batch_.AbortPrepare();
    }
  }

  const bool prefill_code5 = allow_code5 && fused_root_shape && (root_is_every_row || bagged_code_view);
  cuda_histogram_constructor_->PrefillNextCompactView(prefill_next_mask_, prefill_code5);
  prefill_launched_this_tree_ = true;
}

namespace {

// Split kernels read the 4-bit packed compact matrix directly (bit_type 4
// descriptors) instead of materializing the per-tree column-major buffer
// (~1.5GB write per tree on numerai-shaped data); the scattered packed reads
// cost one 32B sector per row but only the split columns are ever touched.
// FalcataPlan::split_packed_read=false restores the column-major gather.
bool SplitPackedReadEnabled() {
  return FalcataPlan::Get().split_packed_read;
}

}  // anonymous namespace

// Forward decl: defined in cuda_histogram_constructor.cu.
extern void LaunchRowToColCompactKernel(
    cudaStream_t stream,
    const uint8_t* src_data,
    uint8_t* compact_col_buf,
    const size_t* slot_p_byte,
    const int* slot_p_stride,
    const int* slot_col_in_p,
    int num_compact_cols,
    data_size_t num_data,
    bool src_is_4bit);

bool CUDASingleGPUTreeLearner::PackedSplitReadUsable() const {
  return SplitPackedReadEnabled() && HybridGrowthUsable() && !has_categorical_feature_;
}

// The one-byte split view (sampled columns x rows) is built by BuildCompactColumnView's gather whenever the packed
// read does not apply (otherwise a leaf-wise tail's first classic split builds it lazily, EnsureClassicColumnView;
// see ColMajorFillReserveBytes for when one runs). Forced splits switch the hybrid flow off but reach this learner after
// its Init (GBDT::SetForcedSplit), where HybridGrowthUsable cannot see them yet, so they count directly.
bool CUDASingleGPUTreeLearner::BuildsOneByteSplitView() const {
  if (FalcataPlan::Get().orig_split_view) {
    const CUDAColumnData* col_data = ColumnView();
    if (col_data != nullptr && col_data->has_original_column_view()) {
      return false;
    }
  }
  return !PackedSplitReadUsable() || !config_->forcedsplits_filename.empty();
}

// Quantized training outside the hybrid level flow (the classic loop: per-node sampling, forced splits,
// monotone constraints, CEGB, ...) builds every histogram with the per-leaf construct, which reads the whole matrix
// row-major and has no compact-view branch; colmajor_direct then takes the mask regime.
bool CUDASingleGPUTreeLearner::TreesReadFullMatrix() const {
  return config_->use_quantized_grad && (!HybridGrowthUsable() || !config_->forcedsplits_filename.empty());
}

// Whether a feature-sampled tree over 8-bit rows should read each split column strided from the row matrix
// (split_packed_read8, #613) rather than gather its sampled columns into a column-major copy first. Bytes moved per
// row and tree:
//   gather:  the source row once (row_bytes) + the k sampled columns written + one contiguous byte per level;
//   strided: one 32-byte sector per level (a byte every row_bytes; row_bytes itself when narrower than a sector).
// While the whole row matrix fits in the L2 cache every strided level after the first reads the cache, so the strided
// read is taken there regardless (it also saves the gather's device synchronisation). Levels: max_depth when set,
// else the depth of a balanced tree with num_leaves leaves. Higgs (28 columns, 25 sampled, depth 10, 10.5M rows,
// 294 MB): 280 against 63 bytes, gather (the strided read made its trees 1.36x slower); the 2,568-column fit of #613
// (1,525 sampled, 6 leaves): 96 against 4,100 bytes, strided (3.5x faster than the gather).
bool CUDASingleGPUTreeLearner::SplitPackedRead8Pays(const data_size_t num_rows, const int row_bytes, const int k,
                                                     const int max_depth, const int num_leaves, const size_t l2_bytes) {
  if (l2_bytes > 0 && static_cast<double>(num_rows) * row_bytes <= static_cast<double>(l2_bytes)) {
    return true;
  }
  int levels = 1;
  while ((1 << levels) < num_leaves && levels < 30) ++levels;
  if (max_depth > 0) levels = std::min(levels, max_depth);
  const double strided = static_cast<double>(levels) * std::min(row_bytes, 32);
  const double gather = static_cast<double>(row_bytes) + k + levels;
  return strided < gather;
}

void CUDASingleGPUTreeLearner::BuildCompactColumnView() {
  const auto* row_data = cuda_histogram_constructor_->cuda_row_data_internal();
  if (row_data == nullptr || train_data_->num_features() == 0) return;  // no row data was built
  if (row_data->bit_type() != 8 || row_data->is_sparse()) return;  // only dense uint8 path supported
  // When original per-column GPU buffers were materialized (datasets <= 8 GB),
  // every column already lives contiguously in VRAM at its native bit width.
  // Reusing them directly avoids duplicating VRAM, transposing rows into
  // compact_column_buffer_, blocking on cudaDeviceSynchronize(), and striding
  // 8-bit rows under split_packed_read8.
  CUDAColumnData* col_data = ColumnView();
  if (row_data->subbyte_columns_only() ||
      (FalcataPlan::Get().orig_split_view && col_data->has_original_column_view())) {
    col_data->RestoreOriginalColumnView();
    compact_packed_view_active_ = false;
    static_packed_view_active_ = false;
    column_view_reads_full_view_ = false;
    compact_col_signature_ = 0;
    col_view_generation_seen_ = col_data->column_view_generation();
    return;
  }
  // The whole matrix in the row-major layout is read below only when the compact matrix cannot serve this tree's
  // columns: the row data's matrix, or under colmajor_direct the full view (EnsureFullView there, not here).

  const auto& bytree_mask = col_sampler_.is_feature_used_bytree();
  // Static all-columns packed view fast path (cuda_plan key compact_prefill_dt):
  // When packed splits read solely from invariant storage (colmajor_bin_ for 4-bit colmajor_split, or
  // full_view / row_data for 8-bit non-compact split_packed_read8), every column's split source pointer is
  // independent of this tree's feature sample. Install all columns once and hit O(1) across trees, which
  // also keeps column_view_generation_ stable so TrainDeviceLevels skips its per-tree 48 KB H2D upload!
  if (FalcataPlan::Get().compact_prefill_dt && PackedSplitReadUsable()) {
    const bool is_4bit = row_data->is_4bit_packed();
    const bool can_static_colmajor = is_4bit && FalcataPlan::Get().colmajor_split &&
      cuda_histogram_constructor_->colmajor_bin() != nullptr;
    const bool can_static_packed8 = !is_4bit && !cuda_histogram_constructor_->CompactViewSourceAvailable() &&
      FalcataPlan::Get().split_packed_read8 && cuda_histogram_constructor_->any_feature_unused_bytree();
    if (can_static_colmajor || can_static_packed8) {
      const uint8_t* full_or_row = can_static_packed8 ?
        cuda_histogram_constructor_->EnsureFullView("a split view the compact matrix cannot serve") : nullptr;
      uint64_t ssig = can_static_packed8 ? 0x8888888888888888ULL : 0x4444444444444444ULL;
      ssig = ssig * 1099511628211ULL ^ static_cast<uint64_t>(reinterpret_cast<uintptr_t>(row_data));
      ssig = ssig * 1099511628211ULL ^
             static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cuda_histogram_constructor_->colmajor_bin()));
      ssig = ssig * 1099511628211ULL ^ static_cast<uint64_t>(cuda_histogram_constructor_->colmajor_pad());
      ssig = ssig * 1099511628211ULL ^ static_cast<uint64_t>(reinterpret_cast<uintptr_t>(full_or_row));
      if (static_packed_view_active_ && ssig == static_packed_view_sig_ &&
          col_view_generation_seen_ == col_data->column_view_generation()) {
        if (can_static_colmajor) {
          // Preserve column_view_reads_full_view_ semantics if full view was needed.
          if (column_view_reads_full_view_) {
            cuda_histogram_constructor_->EnsureFullView("a split view the compact matrix cannot serve");
          }
          return;
        }
        // For 8-bit static packed_read8, verify feature_fraction count matches the cached SplitPackedRead8Pays verdict.
        const int num_total_cols = static_cast<int>(row_data->host_feature_partition_column_index_offsets().back());
        const int sampled_feats = col_sampler_.need_reset_bytree() ?
          static_cast<int>(col_sampler_.used_feature_indices().size()) : -1;
        if (sampled_feats > 0 && sampled_feats == static_packed_view_k_ &&
            static_cast<int>(bytree_mask.size()) == num_total_cols) {
          return;
        }
      }
      if (can_static_colmajor) {
        const int num_total_cols = static_cast<int>(row_data->host_feature_partition_column_index_offsets().back());
        std::vector<int> all_slots(num_total_cols);
        std::iota(all_slots.begin(), all_slots.end(), 0);
        std::vector<size_t> dummy_base(num_total_cols, 0);
        std::vector<int> dummy_stride(num_total_cols, 0);
        std::vector<uint8_t> dummy_shift(num_total_cols, 0);
        const bool compact_src =
          cuda_histogram_constructor_->CompactViewSourceAvailable() &&
          cuda_histogram_constructor_->compact_codec() == PackCodecId::kNibble4;
        column_view_reads_full_view_ = !compact_src;
        if (column_view_reads_full_view_) {
          cuda_histogram_constructor_->EnsureFullView("a split view the compact matrix cannot serve");
        }
        col_data->SetCompactPackedColumnView(all_slots, nullptr, dummy_base, dummy_stride, dummy_shift,
                                             cuda_histogram_constructor_->colmajor_bin(),
                                             cuda_histogram_constructor_->colmajor_pad(),
                                             /*source_is_8bit=*/false);
        compact_packed_view_active_ = true;
        static_packed_view_active_ = true;
        static_packed_view_sig_ = ssig;
        static_packed_view_k_ = -1;
        compact_col_signature_ = 0;
        col_view_generation_seen_ = col_data->column_view_generation();
        return;
      } else if (can_static_packed8 && full_or_row != nullptr) {
        const auto& src_part_col_offsets_h = row_data->host_feature_partition_column_index_offsets();
        const int num_total_cols = static_cast<int>(src_part_col_offsets_h.back());
        const int num_features = static_cast<int>(bytree_mask.size());
        const int sampled_feats = col_sampler_.need_reset_bytree() ?
          static_cast<int>(col_sampler_.used_feature_indices().size()) : -1;
        if (sampled_feats > 0 && sampled_feats < num_total_cols && num_features == num_total_cols) {
          const data_size_t num_data = row_data->num_data();
          const bool pays = !FalcataPlan::Get().split_packed_read8_cost ||
            SplitPackedRead8Pays(num_data, num_total_cols, sampled_feats, config_->max_depth,
                                 config_->num_leaves, l2_cache_bytes_);
          if (pays) {
            std::vector<int> all_slots(num_total_cols);
            std::vector<size_t> col_base_byte_h(num_total_cols);
            std::vector<int> col_stride_h(num_total_cols);
            std::vector<uint8_t> col_shift_h(num_total_cols, 0);
            const int num_parts = static_cast<int>(src_part_col_offsets_h.size()) - 1;
            for (int p = 0; p < num_parts; ++p) {
              const int p_start = src_part_col_offsets_h[p];
              const int p_end = src_part_col_offsets_h[p + 1];
              const size_t p_base = static_cast<size_t>(p_start) * static_cast<size_t>(num_data);
              // (the row matrix's stride: wider than the partition's columns under dense_vec_narrow's row padding)
              const int p_stride = row_data->dense_partition_row_stride(p);
              for (int c = p_start; c < p_end; ++c) {
                all_slots[c] = c;
                col_base_byte_h[c] = p_base + static_cast<size_t>(c - p_start);
                col_stride_h[c] = p_stride;
              }
            }
            column_view_reads_full_view_ = true;
            col_data->SetCompactPackedColumnView(all_slots, full_or_row, col_base_byte_h, col_stride_h, col_shift_h,
                                                 nullptr, 0, /*source_is_8bit=*/true);
            compact_packed_view_active_ = true;
            static_packed_view_active_ = true;
            static_packed_view_sig_ = ssig;
            static_packed_view_k_ = sampled_feats;
            compact_col_signature_ = 0;
            col_view_generation_seen_ = col_data->column_view_generation();
            return;
          }
        }
      }
    }
  }
  static_packed_view_active_ = false;

  uint64_t sig = 0;
  for (size_t i = 0; i < bytree_mask.size(); ++i) {
    if (bytree_mask[i]) sig = sig * 1099511628211ULL ^ static_cast<uint64_t>(i + 1);
  }
  // The published view is made of DEVICE POINTERS into the histogram
  // constructor's compact buffer (SetCompactPackedColumnView bakes
  // packed_buf + per-column offset, which the split kernels dereference), so
  // an unchanged column set does NOT by itself mean the cached pointers are
  // still valid: compact_prefill swaps the compact buffer between trees, and
  // a stale base silently routes splits through the previous tree's bytes.
  // Fold the source addresses into the key so any swap forces a rebuild.
  sig = sig * 1099511628211ULL ^
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(
            cuda_histogram_constructor_->compact_data_device()));
  // ... the row data itself (ResetTrainingData replaces it, and the matrix a view may point into) and colmajor_direct's
  // full view (released and refilled at another address when trees stop and resume needing it, or on a regime change)
  sig = sig * 1099511628211ULL ^ static_cast<uint64_t>(reinterpret_cast<uintptr_t>(row_data));
  sig = sig * 1099511628211ULL ^
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cuda_histogram_constructor_->full_view_device()));
  // ... and the column-major store colmajor_split points the packed view into (released on a switch to the mask
  // regime and re-uploaded, possibly elsewhere, on the way back)
  sig = sig * 1099511628211ULL ^
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cuda_histogram_constructor_->colmajor_bin()));
  // Someone else may have replaced the published table since we installed ours
  // -- tree traversal restores the original per-column view (see
  // CUDATree::LaunchAddPredictionToScoreKernel) -- and then an unchanged layout
  // no longer means our view is the one in force.
  if (sig == compact_col_signature_ && !compact_column_to_orig_.empty() &&
      col_view_generation_seen_ == col_data->column_view_generation()) {
    // Cache hit: layout, source pointers AND published view unchanged.
    if (column_view_reads_full_view_) {
      cuda_histogram_constructor_->EnsureFullView("a split view the compact matrix cannot serve");  // still in use
    }
    return;
  }

  // Build column->slot mapping. CUDAColumnData uses column index, not feature index.
  // For dense single-feature groups (Numerai), feature_to_column[f] returns the column index.
  const int num_features = static_cast<int>(bytree_mask.size());
  const int num_total_cols = static_cast<int>(row_data->host_feature_partition_column_index_offsets().back());

  orig_column_to_compact_slot_.assign(num_total_cols, -1);
  compact_column_to_orig_.clear();
  for (int f = 0; f < num_features; ++f) {
    if (!bytree_mask[f]) continue;
    int c = col_data->feature_to_column(f);
    if (c < 0 || c >= num_total_cols) continue;
    if (orig_column_to_compact_slot_[c] < 0) {
      orig_column_to_compact_slot_[c] = static_cast<int>(compact_column_to_orig_.size());
      compact_column_to_orig_.push_back(c);
    }
  }
  const int num_compact_cols = static_cast<int>(compact_column_to_orig_.size());
  if (num_compact_cols == 0) return;

  const data_size_t num_data = row_data->num_data();
  const size_t needed_bytes = static_cast<size_t>(num_compact_cols) * static_cast<size_t>(num_data);

  // NOT allocated here. Two of the three paths below return before the gather
  // and never read compact_column_buffer_: the fused-second-output path points
  // CUDAColumnData straight at the histogram constructor's column-major view,
  // and the packed-split-read path only rewrites a pointer table. Allocating up
  // front therefore reserved one byte per (sampled feature x row) — 10.69 GiB
  // at 3555 features and 6.3M rows — that nothing ever touched, and it was the
  // single largest contributor to the colsample OOM ceiling. The gather path
  // allocates it at its own call site below; EnsureClassicColumnView, the only
  // other consumer, already calls this itself.

  // Build per-slot source-frame metadata host-side (one entry per compact slot).
  // When the histogram constructor already gathered this tree's sampled columns
  // into its compact matrix (same column set, row-major-in-partition), gather
  // from THAT instead of the full bin matrix: the transpose then reads
  // ~fraction of the bytes (the full-matrix gather effectively streams the
  // whole dataset through L2 once per tree).
  const auto& src_part_col_offsets_h = row_data->host_feature_partition_column_index_offsets();
  const bool compact_src = fp_merge_state_ == nullptr &&
    cuda_histogram_constructor_->CompactViewSourceAvailable() &&
    // codec-packed compact views (pack_bit3/pack_radix*) are unreadable by the
    // split gather/packed readers; fall back to the original row data
    cuda_histogram_constructor_->compact_codec() == PackCodecId::kNibble4 &&
    cuda_histogram_constructor_->compact_src_cols() == compact_column_to_orig_;
  column_view_reads_full_view_ = !compact_src;
  // the gather (and the packed split view, and the out-of-bag pass that traverses it) reads every column in the
  // row-major layout unless the compact matrix serves: the row data's matrix, or colmajor_direct's full view
  const uint8_t* gather_src = compact_src ? cuda_histogram_constructor_->compact_data_device() :
    cuda_histogram_constructor_->EnsureFullView("a split view the compact matrix cannot serve");
  if (gather_src == nullptr) {
    Log::Fatal("BuildCompactColumnView: the row-major bin matrix has no device pointer");
  }
  const bool gather_src_is_4bit = compact_src ?
    cuda_histogram_constructor_->compact_src_is_4bit() : row_data->is_4bit_packed();
  slot_p_byte_host_.resize(num_compact_cols);
  slot_p_stride_host_.resize(num_compact_cols);
  slot_col_in_p_host_.resize(num_compact_cols);
  slot_p_device_uploaded_ = false;
  if (compact_src) {
    // 8-bit: slot byte offsets already include the column-in-partition offset
    // (col entries are 0); 4-bit: byte offsets are the packed partition bases
    // and the logical column-in-partition rides in compact_slot_cols()
    slot_p_byte_host_ = cuda_histogram_constructor_->compact_slot_bytes();
    slot_p_stride_host_ = cuda_histogram_constructor_->compact_slot_strides();
    slot_col_in_p_host_ = cuda_histogram_constructor_->compact_slot_cols();
  } else {
    const std::vector<int>& packed_offsets_h = row_data->host_packed_partition_byte_offsets();
    for (int s = 0; s < num_compact_cols; ++s) {
      const int orig_col = compact_column_to_orig_[s];
      int p = 0;
      while (p + 1 < static_cast<int>(src_part_col_offsets_h.size()) &&
             orig_col >= src_part_col_offsets_h[p + 1]) ++p;
      const int p_start = src_part_col_offsets_h[p];
      if (gather_src_is_4bit) {
        slot_p_byte_host_[s] = static_cast<size_t>(packed_offsets_h[p]) * static_cast<size_t>(num_data);
        slot_p_stride_host_[s] = packed_offsets_h[p + 1] - packed_offsets_h[p];
      } else {
        slot_p_byte_host_[s] = static_cast<size_t>(p_start) * static_cast<size_t>(num_data);
        slot_p_stride_host_[s] = row_data->dense_partition_row_stride(p);
      }
      slot_col_in_p_host_[s] = orig_col - p_start;
    }
  }
  compact_packed_view_active_ = false;
  // cuda_plan key split_packed_read8 (#613) serves feature-sampled trees: there the per-tree gather of every sampled
  // column costs more than reading each split column strided from the 8-bit rows. A tree that holds every column
  // gathers them once and then reads them contiguously on every level, which wins on deep trees over narrow rows
  // (higgs, 28 columns, 1023 leaves / depth 10: trees 1.50x slower with the strided read on an RTX 5090), so the
  // strided read is kept for sampled trees only. Bit-identical either way.
  const bool tree_is_sampled = num_compact_cols < num_total_cols;
  bool packed_read8 = !gather_src_is_4bit && FalcataPlan::Get().split_packed_read8 && tree_is_sampled;
  if (packed_read8 && FalcataPlan::Get().split_packed_read8_cost) {
    // the gather source's row width: the compact matrix holds the sampled columns, the full matrix every column
    const int src_row_bytes = compact_src ? num_compact_cols :
      (row_data->dense_row_stride() > 0 ? row_data->dense_row_stride() : num_total_cols);
    packed_read8 = SplitPackedRead8Pays(num_data, src_row_bytes, num_compact_cols, config_->max_depth,
                                        config_->num_leaves, l2_cache_bytes_);
  }
  if ((gather_src_is_4bit || packed_read8) && PackedSplitReadUsable()) {
    // categorical batched-apply descriptors need the plain per-column view
    // (SplitLevelBatched CHECK-enforces it); numerical-only datasets keep the packed read
    // packed split read: skip the column-major gather AND defer uploading cuda_slot_p_*
    // unless EnsureClassicColumnView() is actually triggered later!
    std::vector<size_t> col_base_byte_h(num_compact_cols);
    std::vector<uint8_t> col_shift_h(num_compact_cols);
    for (int s = 0; s < num_compact_cols; ++s) {
      if (packed_read8) {
        // one byte per value: the slot's byte of row 0 is its partition base plus its column in the partition
        // (0 for a compact source, whose slot bytes already include it), rows slot_p_stride bytes apart
        col_base_byte_h[s] = slot_p_byte_host_[s] + static_cast<size_t>(slot_col_in_p_host_[s]);
        col_shift_h[s] = 0;
      } else {
        col_base_byte_h[s] = slot_p_byte_host_[s] + static_cast<size_t>(slot_col_in_p_host_[s] >> 1);
        col_shift_h[s] = static_cast<uint8_t>((slot_col_in_p_host_[s] & 1) << 2);
      }
    }
    // the column-major store holds nibbles: only a 4-bit source can be served from it
    const bool colmajor_split = !packed_read8 &&
      FalcataPlan::Get().colmajor_split && cuda_histogram_constructor_->colmajor_bin() != nullptr;
    col_data->SetCompactPackedColumnView(orig_column_to_compact_slot_, gather_src,
                                         col_base_byte_h, slot_p_stride_host_, col_shift_h,
                                         colmajor_split ? cuda_histogram_constructor_->colmajor_bin() : nullptr,
                                         colmajor_split ? cuda_histogram_constructor_->colmajor_pad() : 0,
                                         packed_read8);
    compact_packed_view_active_ = true;
    compact_gather_src_ = gather_src;
    compact_gather_src_is_4bit_ = gather_src_is_4bit;
    compact_col_signature_ = sig;
    col_view_generation_seen_ = col_data->column_view_generation();
    return;
  }

  // The gather is the buffer's only consumer on this path, so this is where it
  // gets allocated (moved down from the top of the function).
  EnsureCompactColumnBuffer(needed_bytes, num_compact_cols, num_data);
  UploadCompactSlotMetadataIfNeeded();
  if (compact_src) {
    // cuda_plan key pair_code5: the compact view's nibbles may not be written yet
    cuda_histogram_constructor_->EnsureNibbleView();
    // cuda_plan key compact_prefill_dt: order stream 0 after the prefill fill event before gathering
    cuda_histogram_constructor_->WaitForCompactPrefillOnStream(0);
  }

  cudaStream_t gather_stream = multiclass_exec_stream();
  LaunchRowToColCompactKernel(
      gather_stream,
      gather_src,
      compact_column_buffer_.RawData(),
      cuda_slot_p_byte_.RawData(),
      cuda_slot_p_stride_.RawData(),
      cuda_slot_col_in_p_.RawData(),
      num_compact_cols,
      num_data,
      gather_src_is_4bit);
  if (gather_stream == nullptr) {
    SynchronizeCUDADevice(__FILE__, __LINE__);
  }

  // Update CUDAColumnData's data_by_column_ pointers to slots in compact buffer.
  col_data->SetCompactColumnView(orig_column_to_compact_slot_,
                                 compact_column_buffer_.RawData(),
                                 static_cast<size_t>(num_data),
                                 gather_stream);
  compact_col_signature_ = sig;
  col_view_generation_seen_ = col_data->column_view_generation();
}

void CUDASingleGPUTreeLearner::UploadCompactSlotMetadataIfNeeded() {
  if (slot_p_device_uploaded_) {
    return;
  }
  const size_t num_compact_cols = slot_p_byte_host_.size();
  if (num_compact_cols == 0) {
    slot_p_device_uploaded_ = true;
    return;
  }
  if (cuda_slot_p_byte_.Size() < num_compact_cols) {
    cuda_slot_p_byte_.Resize(num_compact_cols);
    cuda_slot_p_stride_.Resize(num_compact_cols);
    cuda_slot_col_in_p_.Resize(num_compact_cols);
  }
  tree_start_uploads_.Upload<size_t>(cuda_slot_p_byte_.RawData(), slot_p_byte_host_.data(), num_compact_cols);
  tree_start_uploads_.Upload<int>(cuda_slot_p_stride_.RawData(), slot_p_stride_host_.data(), num_compact_cols);
  tree_start_uploads_.Upload<int>(cuda_slot_col_in_p_.RawData(), slot_col_in_p_host_.data(), num_compact_cols);
  slot_p_device_uploaded_ = true;
}

void CUDASingleGPUTreeLearner::EnsureCompactColumnBuffer(
    const size_t needed_bytes, const int num_compact_cols, const data_size_t num_data) {
  if (compact_column_buffer_.Size() >= needed_bytes) {
    return;
  }
  // Resize allocates the new block before releasing the old one, so the peak is
  // the sum. Check before asking: this buffer is the largest single allocation
  // training makes on a wide dataset, and cudaMalloc failing here reports only
  // "[CUDA] out of memory" with no indication of what wanted the memory or how
  // much. Note the one byte per value: a 4-bit dataset is NOT packed here, so
  // this view costs twice what the dataset itself does.
  size_t free_bytes = 0, total_bytes = 0;
  cudaMemGetInfo(&free_bytes, &total_bytes);
  const size_t peak_bytes = needed_bytes + compact_column_buffer_.Size();
  const size_t headroom = 256ULL << 20;
  if (free_bytes < peak_bytes + headroom) {
    Log::Fatal(
      "Not enough GPU memory for the per-tree column view: %.2f GiB needed "
      "(%d features x %d rows, one byte per value), %.2f GiB free of %.2f GiB. "
      "This view is not bit-packed, so it costs one byte per value even when the "
      "dataset itself is 4-bit. Lower feature_fraction to shrink it, train on "
      "fewer rows, or use a card with more memory.",
      peak_bytes / static_cast<double>(1ULL << 30), num_compact_cols,
      static_cast<int>(num_data), free_bytes / static_cast<double>(1ULL << 30),
      total_bytes / static_cast<double>(1ULL << 30));
  }
  compact_column_buffer_.Resize(needed_bytes);
}

void CUDASingleGPUTreeLearner::EnsureClassicColumnView() {
  if (!compact_packed_view_active_) {
    return;
  }
  const auto* row_data = cuda_histogram_constructor_->cuda_row_data_internal();
  const data_size_t num_data = row_data->num_data();
  CUDAColumnData* col_data = ColumnView();
  if (static_packed_view_active_) {
    // Lazily populate per-tree gather metadata that the static all-columns packed view skipped.
    static_packed_view_active_ = false;
    compact_col_signature_ = 0;
    const auto& bytree_mask = col_sampler_.is_feature_used_bytree();
    const auto& src_part_col_offsets_h = row_data->host_feature_partition_column_index_offsets();
    const int num_total_cols = static_cast<int>(src_part_col_offsets_h.back());
    const int num_features = static_cast<int>(bytree_mask.size());
    orig_column_to_compact_slot_.assign(num_total_cols, -1);
    compact_column_to_orig_.clear();
    for (int f = 0; f < num_features; ++f) {
      if (!bytree_mask[f]) continue;
      int c = col_data->feature_to_column(f);
      if (c < 0 || c >= num_total_cols) continue;
      if (orig_column_to_compact_slot_[c] < 0) {
        orig_column_to_compact_slot_[c] = static_cast<int>(compact_column_to_orig_.size());
        compact_column_to_orig_.push_back(c);
      }
    }
    const int num_compact_cols = static_cast<int>(compact_column_to_orig_.size());
    const bool compact_src = cuda_histogram_constructor_->CompactViewSourceAvailable() &&
      cuda_histogram_constructor_->compact_codec() == PackCodecId::kNibble4 &&
      cuda_histogram_constructor_->compact_src_cols() == compact_column_to_orig_;
    compact_gather_src_ = compact_src ? cuda_histogram_constructor_->compact_data_device() :
      cuda_histogram_constructor_->EnsureFullView("a split view the compact matrix cannot serve");
    compact_gather_src_is_4bit_ = compact_src ?
      cuda_histogram_constructor_->compact_src_is_4bit() : row_data->is_4bit_packed();
    slot_p_byte_host_.resize(num_compact_cols);
    slot_p_stride_host_.resize(num_compact_cols);
    slot_col_in_p_host_.resize(num_compact_cols);
    slot_p_device_uploaded_ = false;
    if (compact_src) {
      slot_p_byte_host_ = cuda_histogram_constructor_->compact_slot_bytes();
      slot_p_stride_host_ = cuda_histogram_constructor_->compact_slot_strides();
      slot_col_in_p_host_ = cuda_histogram_constructor_->compact_slot_cols();
    } else {
      const std::vector<int>& packed_offsets_h = row_data->host_packed_partition_byte_offsets();
      for (int s = 0; s < num_compact_cols; ++s) {
        const int orig_col = compact_column_to_orig_[s];
        int p = 0;
        while (p + 1 < static_cast<int>(src_part_col_offsets_h.size()) &&
               orig_col >= src_part_col_offsets_h[p + 1]) ++p;
        const int p_start = src_part_col_offsets_h[p];
        if (compact_gather_src_is_4bit_) {
          slot_p_byte_host_[s] = static_cast<size_t>(packed_offsets_h[p]) * static_cast<size_t>(num_data);
          slot_p_stride_host_[s] = packed_offsets_h[p + 1] - packed_offsets_h[p];
        } else {
          slot_p_byte_host_[s] = static_cast<size_t>(p_start) * static_cast<size_t>(num_data);
          slot_p_stride_host_[s] = row_data->dense_partition_row_stride(p);
        }
        slot_col_in_p_host_[s] = orig_col - p_start;
      }
    }
  }
  // run the gather that BuildCompactColumnView skipped for the packed split
  // read; once per tree at most (the classic view stays registered after)
  const int num_compact_cols = static_cast<int>(compact_column_to_orig_.size());
  const size_t needed_bytes = static_cast<size_t>(num_compact_cols) * static_cast<size_t>(num_data);
  EnsureCompactColumnBuffer(needed_bytes, num_compact_cols, num_data);
  UploadCompactSlotMetadataIfNeeded();
  if (compact_gather_src_ == cuda_histogram_constructor_->compact_data_device()) {
    // cuda_plan key pair_code5: the compact view's nibbles may not be written yet
    cuda_histogram_constructor_->EnsureNibbleView();
    cuda_histogram_constructor_->WaitForCompactPrefillOnStream(0);
  }
  LaunchRowToColCompactKernel(
      0,
      compact_gather_src_,
      compact_column_buffer_.RawData(),
      cuda_slot_p_byte_.RawData(),
      cuda_slot_p_stride_.RawData(),
      cuda_slot_col_in_p_.RawData(),
      num_compact_cols,
      num_data,
      compact_gather_src_is_4bit_);
  SynchronizeCUDADevice(__FILE__, __LINE__);
  col_data->SetCompactColumnView(orig_column_to_compact_slot_,
                                 compact_column_buffer_.RawData(),
                                 static_cast<size_t>(num_data));
  compact_packed_view_active_ = false;
}

void CUDASingleGPUTreeLearner::AddPredictionToScore(const Tree* tree, double* out_score) const {
  if (cuda_wide_tree_learner_ != nullptr) {
    cuda_wide_tree_learner_->AddPredictionToScore(tree, out_score, boosting_on_cuda_);
    return;
  }
  if (config_->linear_tree && last_tree_is_linear_ && tree->is_linear()) {
    EnsureLeafMapMaterialized();
    // Linear tree: score += leaf_const + sum(coeff * raw_feat), NaN -> leaf_output.
    // Build the device model from the tree's current (post-shrinkage) coeffs, then
    // reuse the just-trained tree's per-data leaf assignment held by the data partition.
    BuildAndUploadLinearScoreModel(tree);
    LaunchLinearAddScoreKernel(
      cuda_data_partition_->cuda_data_index_to_leaf_index(),
      cuda_linear_leaf_const_.RawData(),
      cuda_linear_leaf_coeff_.RawData(),
      cuda_linear_leaf_coeff_offset_.RawData(),
      cuda_linear_leaf_coeff_col_.RawData(),
      cuda_linear_leaf_num_coeff_.RawData(),
      cuda_linear_leaf_output_.RawData(),
      out_score);
    cuda_data_partition_->RestoreBagOrder();
    return;
  }
  auto add_honest_est = [&]() {
    if (cuda_honest_est_active_ && cuda_honest_helper_ != nullptr && tree->is_cuda_tree()) {
      cudaStream_t exec_stream = multiclass_stream_active_ ? multiclass_exec_stream_ : nullptr;
      const CUDATree* cuda_tree = reinterpret_cast<const CUDATree*>(tree);
      cuda_honest_helper_->AddEstimationPredictionToScore(
          cuda_tree->cuda_leaf_value(), out_score, exec_stream);
    }
  };
  if (seq_eval_deferred_leaf_map_) {
    if (cuda_data_partition_->UpdateTrainScoreSeqEval(
            tree, cuda_histogram_constructor_->cuda_row_data_internal(),
            train_data_->cuda_column_data(), out_score)) {
      add_honest_est();
      return;
    }
    EnsureLeafMapMaterialized();
  }
  cuda_data_partition_->UpdateTrainScore(tree, out_score);
  add_honest_est();
}

void CUDASingleGPUTreeLearner::RestoreBagOrder() {
  if (cuda_wide_tree_learner_ != nullptr) return;
  cuda_data_partition_->RestoreBagOrder();
}

const int* CUDASingleGPUTreeLearner::CUDATrainingLeafMap() const {
  if (cuda_wide_tree_learner_ != nullptr) {
    return cuda_wide_tree_learner_->device_leaf_map();
  }
  // Post-pruning merges leaves after partition; honest mode only partitions
  // structure rows in cuda_data_partition_ (estimation rows are routed
  // separately), so DART's training leaf cache must route all rows via the tree.
  if (config_->post_prune_gamma > 0.0 || config_->honest) {
    return nullptr;
  }
  if (seq_eval_deferred_leaf_map_) {
    EnsureLeafMapMaterialized();
  }
  return cuda_data_partition_->cuda_data_index_to_leaf_index();
}

bool CUDASingleGPUTreeLearner::HybridGrowthUsable() const {
  if (config_->tree_growth == std::string("oblivious") ||
      config_->split_axis == std::string("sparse_oblique")) {
    return false;
  }
  // Insufficient fixed shared memory: the existing classic per-pair kernels are deterministic for every layout.
  if (cuda_histogram_constructor_ != nullptr && cuda_histogram_constructor_->NonquantClassicFallback()) {
    return false;
  }
  // Plain level batching is exactly leaf-wise-equivalent only in the
  // depth-limited regime (2^max_depth <= num_leaves + 1): there the budget can
  // only bind at the final (max-depth) level, where the batched top-K-by-gain
  // selection is optimal because no deeper candidates can exist. In
  // budget-limited configs (num_leaves << 2^max_depth) the SELECTIVE
  // grow-then-prune mode (UseSelectiveGrowth) provides exact leaf-wise
  // equivalence; where it does not apply, the classic one-split-at-a-time loop
  // runs.
  const bool depth_limited = GrowthMaxDepth() > 0 && GrowthMaxDepth() < 31 &&
      (1LL << GrowthMaxDepth()) <= static_cast<int64_t>(config_->num_leaves) + 1;
  // Categorical datasets ride the level flows: the batched apply routes
  // categorical splits through the per-level bitset arena and the tree
  // records each level with CUDATree::SplitLevel (one kernel for its
  // categorical splits); quantized depth-limited trees take the complete
  // device tree, whose select lists the level's categorical splits.
  // The global-memory finder stages per-feature scratch in buffers shared by
  // every in-flight launch; the classic loop serializes those launches with a
  // device sync per split, but the hybrid per-pair fallback overlaps pairs and
  // trampled the staging (>256-bin features trained garbage). The batched
  // level kernels are excluded for global memory anyway, so hybrid offers no
  // upside on these shapes: route them to the classic flow.
  // Multi-GPU rides the hybrid TWO-SYNC batched flows (the exact-fit prefix and
  // selective grow-then-prune): their per-level structure allows ONE grouped
  // all-reduce per level instead of one per split, which is the dominant
  // multi-GPU cost, and every host decision reads values all ranks share. The
  // one-sync flow and the selective device levels derive leaf counts on-device,
  // so they stay single-GPU (see UseOneSyncPrefix / SelectiveDeviceTree).
  const bool nccl_ok = nccl_communicator_ == nullptr ||
      (cuda_histogram_constructor_ != nullptr && cuda_best_split_finder_ != nullptr &&
       cuda_histogram_constructor_->SupportsBatchedLevel() &&
       cuda_best_split_finder_->SupportsBatchedLevel());
  // Vector-leaf mode rides the two-sync level flows (exact-fit prefix and
  // selective grow-then-prune) with the batched level kernels (per-plane
  // construct/fix/subtract + the batched vector find) and the batched apply,
  // which is where the per-level plane fan-out lives.
  const bool vec_ok = vec_num_targets_ <= 1 ||
      (cuda_histogram_constructor_ != nullptr && cuda_best_split_finder_ != nullptr &&
       cuda_histogram_constructor_->SupportsBatchedLevel() &&
       cuda_best_split_finder_->SupportsBatchedLevel());
  const bool base = use_hybrid_growth_ &&
         nccl_ok &&
         vec_ok &&
         (!select_features_by_node_ || LevelFlowsTakeNodeMasks()) &&
         (cuda_best_split_finder_ == nullptr || !cuda_best_split_finder_->use_global_memory()) &&
         (forced_split_json_ == nullptr || forced_split_json_->is_null()) &&
         (config_->num_leaves > 2 || QuantizedStump()) &&
         // a level's batched kernels put its split pairs on grid y (at most 65535 blocks): a budget of more than
         // 2 * 65535 leaves can reach a level of 65536 pairs, so such trees take the per-split loop
         config_->num_leaves <= 2 * 65535;
  if (!base) {
    return false;
  }
  return depth_limited || UseSelectiveGrowth();
}

void CUDASingleGPUTreeLearner::CheckMultiGPUFlowUsable(int /*num_splits_done*/) const {}

bool CUDASingleGPUTreeLearner::UseSelectiveGrowth() const {
  // Insufficient fixed shared memory: the existing classic per-pair kernels are deterministic for every layout.
  if (cuda_histogram_constructor_ != nullptr && cuda_histogram_constructor_->NonquantClassicFallback()) {
    return false;
  }
  // Multi-GPU: the greedy simulation reads only the best splits, which every rank holds alike (data-parallel: found
  // on globally reduced histograms; feature-parallel: merged per level), so all ranks select, prune and number leaves
  // identically. Each rank keeps its own row windows; the global row counts travel with them.
  const bool depth_limited = GrowthMaxDepth() > 0 && GrowthMaxDepth() < 31 &&
      (1LL << GrowthMaxDepth()) <= static_cast<int64_t>(config_->num_leaves) + 1;
  if (depth_limited) {
    // depth-limited configs keep the (bit-exact-locked) exact-fit prefix
    return false;
  }
  // Selective growth runs on the batched apply phase (host-assigned, recyclable right-child leaf indices). Linear
  // trees renumber leaves through their own device paths, so they keep the classic loop.
  return !config_->linear_tree &&
         (!select_features_by_node_ || LevelFlowsTakeNodeMasks()) &&
         (forced_split_json_ == nullptr || forced_split_json_->is_null()) &&
         config_->num_leaves > 2;
}

bool CUDASingleGPUTreeLearner::LevelFlowsTakeNodeMasks() const {
  // the per-pair search fallback of the level loops keeps one mask pair on the device (the per-split loop's), so
  // per-node masks ride the level flows only with the batched level kernels. Both data-parallel NCCL and
  // feature-parallel share identical keyed node masks (feature-parallel intersects them with fp_feature_mask_ in
  // UploadLevelNodeMasks).
  return bynode_level_masks_ &&
         cuda_histogram_constructor_ != nullptr && cuda_best_split_finder_ != nullptr &&
         cuda_histogram_constructor_->SupportsBatchedLevel() && cuda_best_split_finder_->SupportsBatchedLevel();
}

// cuda_plan key leaf_map_no_zero: the flows whose tree end writes every in-bag row's leaf before the map's first
// reader: Train's two-sync level prefix (no forced splits, so the prefix starts at the root; not the selective flow)
// with its batched apply, whose tree end materializes the map from the final windows (every leaf: the final level's
// split-inner and the residual pass; a leaf-wise tail's classic splits write their rows inline, its leaves' windows
// are rewritten by the residual pass), or, when the prefix splits nothing, the stump pass in Train. Single GPU,
// quantized training, no linear trees (the full-precision flows' and linear trees' models differ run to run with or
// without the key, so no md5 check can confirm them; they keep the zero store).
bool CUDASingleGPUTreeLearner::LeafMapZeroDead() const {
  return FalcataPlan::Get().leaf_map_no_zero && config_->use_quantized_grad && !config_->linear_tree &&
         nccl_communicator_ == nullptr &&
         fp_merge_state_ == nullptr && (forced_split_json_ == nullptr || forced_split_json_->is_null()) &&
         HybridGrowthUsable() && !UseSelectiveGrowth();
}

void CUDASingleGPUTreeLearner::RefreshSeqEvalRowDataCompatible() {
  seq_eval_row_data_compatible_ = false;
  seq_eval_deferred_leaf_map_ = false;
  seq_eval_deferred_num_leaves_ = 0;
  oblivious_partition_deferred_ = false;
  oblivious_partition_num_leaves_ = 0;
  if (train_data_ == nullptr || train_data_->num_features() <= 0) {
    return;
  }
  const CUDARowData* row_data = cuda_histogram_constructor_ != nullptr
                                    ? cuda_histogram_constructor_->cuda_row_data_internal()
                                    : nullptr;
  const CUDAColumnData* col_data = train_data_->cuda_column_data();
  if (row_data == nullptr || col_data == nullptr) {
    return;
  }
  if (row_data->is_sparse() || row_data->is_4bit_packed() || row_data->subbyte_columns_only() ||
      row_data->bit_type() != 8 ||
      row_data->num_feature_partitions() != 1 || row_data->NumLargeBinPartition() != 0) {
    return;
  }
  const int num_groups = train_data_->num_feature_groups();
  const auto& part_offsets = row_data->host_feature_partition_column_index_offsets();
  if (part_offsets.size() != 2 || part_offsets[0] != 0 || part_offsets[1] != num_groups ||
      col_data->num_columns() != num_groups) {
    return;
  }
  const int row_stride = row_data->dense_partition_row_stride(0);
  if (row_stride <= 0 || row_stride > 32 || num_groups > row_stride) {
    return;
  }
  for (int g = 0; g < num_groups; ++g) {
    if (train_data_->IsMultiGroup(g) || col_data->column_is_sparse(g)) {
      return;
    }
  }
  seq_eval_row_data_compatible_ = true;
}

bool CUDASingleGPUTreeLearner::SeqEvalScoreUsable() const {
  if (config_->tree_growth == std::string("oblivious") ||
      config_->split_axis == std::string("sparse_oblique")) {
    return false;
  }
  if (!FalcataPlan::Get().seq_eval_score || !seq_eval_row_data_compatible_ || num_data_ <= 0) {
    return false;
  }
  if (nccl_communicator_ != nullptr || fp_merge_state_ != nullptr || has_categorical_feature_ ||
      vec_num_targets_ > 1 || config_->linear_tree ||
      (config_->use_quantized_grad && effective_quant_train_renew_leaf_) ||
      config_->num_leaves > 32768 ||
      (forced_split_json_ != nullptr && !forced_split_json_->is_null()) ||
      cuda_data_partition_ == nullptr || cuda_data_partition_->use_bagging() ||
      !HybridGrowthUsable()) {
    return false;
  }
  const char* force_env = std::getenv("FALCATA_TEST_FORCE_SEQ_EVAL_SCORE");
  const bool forced = force_env != nullptr && force_env[0] != '\0' && force_env[0] != '0';
  const size_t leaf_map_bytes = static_cast<size_t>(num_data_) * sizeof(int);
  const size_t l2_threshold = l2_cache_bytes_ > 0 ? l2_cache_bytes_ : (static_cast<size_t>(32) << 20);
  return forced || leaf_map_bytes > l2_threshold;
}

void CUDASingleGPUTreeLearner::EnsureLeafMapMaterialized() const {
  if (seq_eval_deferred_leaf_map_) {
    if (seq_eval_deferred_num_leaves_ > 0 && cuda_data_partition_ != nullptr) {
      cuda_data_partition_->MaterializeHybridLeafMap(seq_eval_deferred_num_leaves_);
    }
    seq_eval_deferred_leaf_map_ = false;
  }
}

void CUDASingleGPUTreeLearner::LogSeqEvalScoreDiagOnce() {
  if (FalcataDebug().diag && seq_eval_score_active_ && !seq_eval_score_diag_logged_) {
    seq_eval_score_diag_logged_ = true;
    const char* force_env = std::getenv("FALCATA_TEST_FORCE_SEQ_EVAL_SCORE");
    const bool forced = force_env != nullptr && force_env[0] != '\0' && force_env[0] != '0';
    fprintf(stderr,
            "[hybrid-diag] seq_eval_score: active (rows=%d, row_stride=%d, leaf_map_bytes=%zu, l2_bytes=%zu, forced=%d)\n",
            num_data_, cuda_histogram_constructor_->cuda_row_data_internal()->dense_partition_row_stride(0),
            static_cast<size_t>(num_data_) * sizeof(int), l2_cache_bytes_, forced ? 1 : 0);
  }
}

bool CUDASingleGPUTreeLearner::UseOneSyncPrefix() const {
  // multi-GPU: the one-sync flow derives leaf counts on-device, so ranks cannot agree host-side
  if (nccl_communicator_ != nullptr) {
    return false;
  }
  // feature-parallel: the host merge needs the two-sync readback each level
  if (fp_merge_state_ != nullptr) {
    return false;
  }
  // categorical datasets ride the one-sync flow: the apply
  // runs AFTER the level's single readback (host split infos, including
  // num_cat_threshold, are available -- the phase-1b operator= fix keeps the
  // count through host copies), and the speculative children's search uses the
  // batched level finder, categorical-capable since phase 2b. The graph loop
  // keeps its categorical exclusion (arena build is host-driven).
  return use_hybrid_one_sync_ &&
         !config_->use_quantized_grad &&
         cuda_histogram_constructor_->SupportsBatchedLevel() &&
         cuda_best_split_finder_->SupportsBatchedLevel();
}

bool CUDASingleGPUTreeLearner::NonquantDeviceTreeShape() const {
  // depth-limited non-quantized complete device tree (the device select applies a binding final level's top-K in the
  // host arbitration order): scalar leaves, no debug hooks, not a forest slot; categorical features and
  // keyed per-node masks are gated in DeviceLevelsToRun / PlanDeviceTreeChunks, as for quantized complete trees, and
  // any depth supported by DeviceTreeRequested() uses global bitonic select past depth 12 and pair chunking under
  // tight VRAM. Supported on both single GPU and NCCL data-parallel multi-GPU.
  if (config_->use_quantized_grad || fp_merge_state_ != nullptr ||
      vec_num_targets_ > 1 || ForestSlotShared() || forest_slot_ ||
      FalcataDebug().debug || FalcataDebug().dump) {
    return false;
  }
  // insufficient shared memory for the fixed-point table: the classic loop's deterministic per-pair kernels
  if (cuda_histogram_constructor_ != nullptr && cuda_histogram_constructor_->NonquantClassicFallback()) {
    return false;
  }
  // If imputation needs double-precision batched shared histograms on a GPU without enough opt-in shared memory,
  // keep det_batched (double global slab) eligible instead of falling back to float32 shared accumulators.
  if (cuda_histogram_constructor_ != nullptr &&
      config_->missing_value_policy != std::string("default_direction") &&
      cuda_histogram_constructor_->has_missing_numerical_feature() &&
      !config_->gpu_use_dp && !cuda_histogram_constructor_->nq_fixed_supported()) {
    return false;
  }
  const FalcataPlan& plan = FalcataPlan::Get();
  const int depth = GrowthMaxDepth();
  return plan.device_levels && plan.device_tree && depth >= 1 && depth < 31 &&
    (1LL << depth) <= static_cast<int64_t>(config_->num_leaves) + 1;
}

bool CUDASingleGPUTreeLearner::NonquantDeviceTreeUsable() const {
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  const bool batched_ok = UseOneSyncPrefix() ||
      (nccl_communicator_ != nullptr &&
       cuda_histogram_constructor_->SupportsBatchedLevel() &&
       cuda_best_split_finder_->SupportsBatchedLevel());
  return NonquantDeviceTreeShape() && batched_ok && DeviceTreeRequested() && !device_levels_disabled_ &&
    !device_tree_scratch_refused_ &&
    cuda_best_split_finder_->num_used_tasks() > 0;
#else
  return false;
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
}

bool CUDASingleGPUTreeLearner::EnsureReadbackStaging(const size_t bytes) {
  if (!FalcataPlan::Get().readback_kernel) {
    return false;
  }
  if (readback_staging_bytes_ < bytes) {
    // sized for the largest tree-end readback up front (the tree's pooled slab), so it is allocated once
    const size_t capacity = std::max(bytes, CUDATree::PooledDeviceBufferSize(config_->num_leaves));
    if (readback_staging_ != nullptr) {
      CUDASUCCESS_OR_FATAL(FreePinnedHost(readback_staging_));
      readback_staging_ = nullptr;
      readback_staging_device_ = nullptr;
      readback_staging_bytes_ = 0;
    }
    AllocatePinnedMappedHost(&readback_staging_, capacity, __FILE__, __LINE__);
    readback_staging_device_ = MappedHostDevicePointer(readback_staging_);
    readback_staging_bytes_ = capacity;
  }
  return readback_staging_device_ != nullptr;
}

void CUDASingleGPUTreeLearner::EnsureRootSumsReadBack(CUDATree* tree) {
  if (!root_sums_deferred_) {
    return;
  }
  root_sums_deferred_ = false;
  if (EnsureReadbackStaging(2 * sizeof(double))) {
    // cuda_plan key readback_kernel: both sums through the mapped pinned staging, one synchronize
    cuda_smaller_leaf_splits_->CopyRootSumsToHost(&leaf_sum_gradients_[0], &leaf_sum_hessians_[0],
                                                  readback_staging_, readback_staging_device_);
  } else {
    cuda_smaller_leaf_splits_->CopyRootSumsToHost(&leaf_sum_gradients_[0], &leaf_sum_hessians_[0]);
  }
  // the deferred half of Train()'s root initialization (see there)
  const data_size_t root_count =
      nccl_communicator_ != nullptr ? global_num_data_in_leaf_[0] : static_cast<data_size_t>(num_data_);
  tree->SetLeafOutput(0, CUDALeafSplits::CalculateSplittedLeafOutput<true, false>(
    leaf_sum_gradients_[0], leaf_sum_hessians_[0],
    config_->lambda_l1, config_->lambda_l2, config_->path_smooth, config_->max_delta_step,
    root_count, 0.0));
  tree->SyncLeafOutputFromHostToCUDA(multiclass_exec_stream());
}

void CUDASingleGPUTreeLearner::EnqueuePairBestSplitSearch(const CUDATree* tree,
    const CUDALeafSplitsStruct* smaller_struct, const CUDALeafSplitsStruct* larger_struct,
    const int smaller_leaf_index, const int larger_leaf_index, const bool synchronize,
    const int pipeline, const int parent_leaf_index_arg) {
  CHECK(!whole_host_leaf_cache_stale_);
  cuda_histogram_constructor_->SetActivePipeline(pipeline);
  cuda_best_split_finder_->SetActiveHistPipeline(pipeline);
  global_timer.Start("CUDASingleGPUTreeLearner::ConstructHistogramForLeaf");
  const data_size_t global_num_data_in_smaller_leaf = nccl_communicator_ != nullptr ?
    global_num_data_in_leaf_[smaller_leaf_index] :
    leaf_num_data_[smaller_leaf_index];
  const data_size_t global_num_data_in_larger_leaf = nccl_communicator_ != nullptr ?
    (larger_leaf_index < 0 ? 0 : global_num_data_in_leaf_[larger_leaf_index]) :
    (larger_leaf_index < 0 ? 0 : leaf_num_data_[larger_leaf_index]);
  const data_size_t num_data_in_smaller_leaf = leaf_num_data_[smaller_leaf_index];
  const data_size_t num_data_in_larger_leaf = larger_leaf_index < 0 ? 0 : leaf_num_data_[larger_leaf_index];
  const double sum_hessians_in_smaller_leaf = leaf_sum_hessians_[smaller_leaf_index];
  const double sum_hessians_in_larger_leaf = larger_leaf_index < 0 ? 0 : leaf_sum_hessians_[larger_leaf_index];
  const uint8_t num_bits_in_histogram_bins = config_->use_quantized_grad ? (nccl_communicator_ != nullptr ?
      cuda_gradient_discretizer_->GetHistBitsInLeaf<true>(smaller_leaf_index) :
      cuda_gradient_discretizer_->GetHistBitsInLeaf<false>(smaller_leaf_index)) : 0;
  cuda_histogram_constructor_->ConstructHistogramForLeaf(
    smaller_struct,
    larger_struct,
    global_num_data_in_smaller_leaf,
    global_num_data_in_larger_leaf,
    num_data_in_smaller_leaf,
    num_data_in_larger_leaf,
    sum_hessians_in_smaller_leaf,
    sum_hessians_in_larger_leaf,
    num_bits_in_histogram_bins);
  global_timer.Stop("CUDASingleGPUTreeLearner::ConstructHistogramForLeaf");

  global_timer.Start("CUDASingleGPUTreeLearner::NCCLReduceHistogram");
  const bool construct_ran =
      !((global_num_data_in_smaller_leaf <= config_->min_data_in_leaf ||
         sum_hessians_in_smaller_leaf <= config_->min_sum_hessian_in_leaf) &&
        (global_num_data_in_larger_leaf <= config_->min_data_in_leaf ||
         sum_hessians_in_larger_leaf <= config_->min_sum_hessian_in_leaf));
  if (nccl_communicator_ != nullptr && construct_ran) {
    NCCLReduceHistogram(pipeline, smaller_leaf_index);
  }
  global_timer.Stop("CUDASingleGPUTreeLearner::NCCLReduceHistogram");

  global_timer.Start("CUDASingleGPUTreeLearner::FindBestSplitsForLeaf");
  uint8_t parent_num_bits_bin = 0;
  uint8_t smaller_num_bits_bin = 0;
  uint8_t larger_num_bits_bin = 0;
  if (config_->use_quantized_grad) {
    if (larger_leaf_index != -1) {
      const int parent_leaf_index = parent_leaf_index_arg >= 0 ?
        parent_leaf_index_arg : std::min(smaller_leaf_index, larger_leaf_index);
      if (nccl_communicator_ != nullptr) {
        parent_num_bits_bin = cuda_gradient_discretizer_->GetHistBitsInNode<true>(parent_leaf_index);
        smaller_num_bits_bin = cuda_gradient_discretizer_->GetHistBitsInLeaf<true>(smaller_leaf_index);
        larger_num_bits_bin = cuda_gradient_discretizer_->GetHistBitsInLeaf<true>(larger_leaf_index);
      } else {
        parent_num_bits_bin = cuda_gradient_discretizer_->GetHistBitsInNode<false>(parent_leaf_index);
        smaller_num_bits_bin = cuda_gradient_discretizer_->GetHistBitsInLeaf<false>(smaller_leaf_index);
        larger_num_bits_bin = cuda_gradient_discretizer_->GetHistBitsInLeaf<false>(larger_leaf_index);
      }
    } else {
      if (nccl_communicator_ != nullptr) {
        parent_num_bits_bin = cuda_gradient_discretizer_->GetHistBitsInLeaf<true>(0);
        smaller_num_bits_bin = cuda_gradient_discretizer_->GetHistBitsInLeaf<true>(0);
        larger_num_bits_bin = cuda_gradient_discretizer_->GetHistBitsInLeaf<true>(0);
      } else {
        parent_num_bits_bin = cuda_gradient_discretizer_->GetHistBitsInLeaf<false>(0);
        smaller_num_bits_bin = cuda_gradient_discretizer_->GetHistBitsInLeaf<false>(0);
        larger_num_bits_bin = cuda_gradient_discretizer_->GetHistBitsInLeaf<false>(0);
      }
    }
  }
  cuda_histogram_constructor_->SubtractHistogramForLeaf(
    smaller_struct,
    larger_struct,
    config_->use_quantized_grad,
    parent_num_bits_bin,
    smaller_num_bits_bin,
    larger_num_bits_bin);

  SelectFeatureByNode(tree, smaller_leaf_index, larger_leaf_index);
  if (UseShadowMonotoneTree()) {
    if (smaller_leaf_index >= 0) {
      CopyFromCUDADeviceToCUDADevice<CUDALeafSplitsStruct>(
        monotone_leaf_splits_cache_.RawData() + smaller_leaf_index,
        smaller_struct, 1, __FILE__, __LINE__);
    }
    if (larger_leaf_index >= 0) {
      CopyFromCUDADeviceToCUDADevice<CUDALeafSplitsStruct>(
        monotone_leaf_splits_cache_.RawData() + larger_leaf_index,
        larger_struct, 1, __FILE__, __LINE__);
    }
  }
  if (use_monotone_advanced_) {
    if (smaller_leaf_index >= 0) {
      PrepareAdvancedMonotoneBounds(0, smaller_leaf_index);
    }
    if (larger_leaf_index >= 0) {
      PrepareAdvancedMonotoneBounds(1, larger_leaf_index);
    }
  }
  // monotone constraints for this pair (identity bounds when unused)
  const double smaller_leaf_constraint_min = use_monotone_constraints_ ?
    leaf_constraint_min_[smaller_leaf_index] : -std::numeric_limits<double>::max();
  const double smaller_leaf_constraint_max = use_monotone_constraints_ ?
    leaf_constraint_max_[smaller_leaf_index] : std::numeric_limits<double>::max();
  const double larger_leaf_constraint_min = (use_monotone_constraints_ && larger_leaf_index >= 0) ?
    leaf_constraint_min_[larger_leaf_index] : -std::numeric_limits<double>::max();
  const double larger_leaf_constraint_max = (use_monotone_constraints_ && larger_leaf_index >= 0) ?
    leaf_constraint_max_[larger_leaf_index] : std::numeric_limits<double>::max();
  const double smaller_monotone_penalty_factor = use_monotone_constraints_ ?
    ComputeMonotonePenaltyFactor(tree, smaller_leaf_index) : 1.0;
  const double larger_monotone_penalty_factor = (use_monotone_constraints_ && larger_leaf_index >= 0) ?
    ComputeMonotonePenaltyFactor(tree, larger_leaf_index) : 1.0;

  if (config_->use_quantized_grad) {
    const uint8_t smaller_leaf_num_bits_bin = nccl_communicator_ == nullptr ?
      cuda_gradient_discretizer_->GetHistBitsInLeaf<false>(smaller_leaf_index) :
      cuda_gradient_discretizer_->GetHistBitsInLeaf<true>(smaller_leaf_index);
    const uint8_t larger_leaf_num_bits_bin = larger_leaf_index < 0 ? 32 : (nccl_communicator_ == nullptr ?
      cuda_gradient_discretizer_->GetHistBitsInLeaf<false>(larger_leaf_index) :
      cuda_gradient_discretizer_->GetHistBitsInLeaf<true>(larger_leaf_index));
    cuda_best_split_finder_->FindBestSplitsForLeaf(
      smaller_struct,
      larger_struct,
      smaller_leaf_index, larger_leaf_index,
      global_num_data_in_smaller_leaf, global_num_data_in_larger_leaf,
      sum_hessians_in_smaller_leaf, sum_hessians_in_larger_leaf,
      cuda_gradient_discretizer_->grad_scale_ptr(),
      cuda_gradient_discretizer_->hess_scale_ptr(),
      smaller_leaf_num_bits_bin,
      larger_leaf_num_bits_bin,
      GrowthMaxDepth() <= 0 || GrowthLeafDepth(tree, smaller_leaf_index) < GrowthMaxDepth(),
      larger_leaf_index < 0 || GrowthMaxDepth() <= 0 ||
        GrowthLeafDepth(tree, larger_leaf_index) < GrowthMaxDepth(),
      smaller_leaf_constraint_min, smaller_leaf_constraint_max,
      larger_leaf_constraint_min, larger_leaf_constraint_max,
      synchronize,
      smaller_monotone_penalty_factor, larger_monotone_penalty_factor);
  } else {
    cuda_best_split_finder_->FindBestSplitsForLeaf(
      smaller_struct,
      larger_struct,
      smaller_leaf_index, larger_leaf_index,
      global_num_data_in_smaller_leaf, global_num_data_in_larger_leaf,
      sum_hessians_in_smaller_leaf, sum_hessians_in_larger_leaf,
      nullptr, nullptr, 0, 0,
      GrowthMaxDepth() <= 0 || GrowthLeafDepth(tree, smaller_leaf_index) < GrowthMaxDepth(),
      larger_leaf_index < 0 || GrowthMaxDepth() <= 0 ||
        GrowthLeafDepth(tree, larger_leaf_index) < GrowthMaxDepth(),
      smaller_leaf_constraint_min, smaller_leaf_constraint_max,
      larger_leaf_constraint_min, larger_leaf_constraint_max,
      synchronize,
      smaller_monotone_penalty_factor, larger_monotone_penalty_factor);
  }
  if (nccl_rs_active_this_tree_) {
    NCCLAllGatherPairBestSplitsDevice(smaller_leaf_index, larger_leaf_index,
                                      cuda_best_split_finder_->find_stream());
    if (synchronize) {
      SynchronizeCUDAStream(cuda_best_split_finder_->find_stream(), __FILE__, __LINE__);
    }
  }
  global_timer.Stop("CUDASingleGPUTreeLearner::FindBestSplitsForLeaf");
  cuda_histogram_constructor_->SetActivePipeline(0);
  cuda_best_split_finder_->SetActiveHistPipeline(0);
}

void CUDASingleGPUTreeLearner::ResolveVectorSketchConfig() {
  vec_full_targets_ = (config_->tree_mode == std::string("vector_leaf") &&
                       config_->num_class > 1) ? config_->num_class : 0;
  vec_sketch_targets_ = 0;
  vec_sketch_method_ = VecSketchMethod::kNone;
  vec_varying_hessian_ = false;
  vec_needs_full_refit_ = false;
  vec_single_plane_hess_ = false;
  vec_hessian_group_.clear();
  vec_hessian_planes_ = 0;
  vec_target_weights_.clear();
  if (vec_full_targets_ <= 1) {
    return;
  }
  const std::string sm = config_->ResolvedSketchMethod();
  if (sm == std::string("none")) {
    vec_sketch_method_ = VecSketchMethod::kNone;
    vec_sketch_targets_ = vec_full_targets_;
  } else if (sm == std::string("top_k")) {
    vec_sketch_method_ = VecSketchMethod::kTopK;
    vec_sketch_targets_ = (config_->sketch_outputs > 0) ? config_->sketch_outputs : std::min(vec_full_targets_, 16);
  } else if (sm == std::string("random_proj")) {
    vec_sketch_method_ = VecSketchMethod::kRandomProj;
    vec_sketch_targets_ = (config_->sketch_outputs > 0) ? config_->sketch_outputs : std::min(vec_full_targets_, 16);
  } else if (sm == std::string("random_sample")) {
    vec_sketch_method_ = VecSketchMethod::kRandomSample;
    vec_sketch_targets_ = (config_->sketch_outputs > 0) ? config_->sketch_outputs : std::min(vec_full_targets_, 16);
  } else {
    Log::Fatal("Unknown sketch_method=%s.", sm.c_str());
  }
  vec_target_weights_ = vector_leaf_cpu::ActiveTargetWeights(config_);
  vec_hessian_weights_uploaded_ = false;
  ResolveVectorHessianMode();
}

void CUDASingleGPUTreeLearner::ResolveVectorHessianMode() {
  if (vec_full_targets_ <= 1) {
    return;
  }
  const std::string& obj = config_->objective;
  vec_hessian_group_ =
    vector_leaf_cpu::TargetHessianGroups(config_, LabelMetadata(), vec_full_targets_, vec_target_weights_);
  vec_labels_differ_ = !vec_hessian_group_.empty();
  if (config_->sketch_method == std::string("auto") && vec_sketch_method_ != VecSketchMethod::kNone) {
    const std::string method = config_->ResolvedSketchMethod(vec_labels_differ_);
    vec_sketch_method_ = method == std::string("top_k") ? VecSketchMethod::kTopK :
      (method == std::string("random_sample") ? VecSketchMethod::kRandomSample : VecSketchMethod::kRandomProj);
  }
  if (vec_sketch_method_ == VecSketchMethod::kRandomProj) {
    vec_hessian_group_.clear();
  }
  vec_hessian_planes_ = vector_leaf_cpu::NumHessianPlanes(vec_hessian_group_, vec_sketch_targets_);
  // missing labels have Hessian 0, so the targets of a row no longer share one Hessian
  vec_varying_hessian_ = (obj == std::string("multiclass") ||
                          obj == std::string("multiclassova") ||
                          obj == std::string("multi_label") ||
                          obj == std::string("ordinal_cdf") ||
                          obj == std::string("distributional") ||
                          obj == std::string("era_corr") ||
                          obj == std::string("era_sharpe") ||
                          (obj == std::string("multi_regression") &&
                           LabelMetadata().label_missing() != nullptr));
  // quant_train_renew_leaf: the refit takes the leaves from the full-precision gradients, as on the CPU
  vec_needs_full_refit_ = (vec_sketch_method_ != VecSketchMethod::kNone) || vec_varying_hessian_ ||
                          !vec_target_weights_.empty() || config_->era_split_mode != std::string("none") ||
                          (config_->use_quantized_grad && config_->quant_train_renew_leaf);
  vec_single_plane_hess_ = vec_varying_hessian_;
}

bool CUDASingleGPUTreeLearner::LabelsChangeHistogramLayout() {
  if (cuda_wide_tree_learner_ != nullptr || vec_full_targets_ <= 1) {
    return false;
  }
  ResolveVectorHessianMode();
  return vec_num_targets_ != vec_sketch_targets_ + vec_hessian_planes_;
}

void CUDASingleGPUTreeLearner::ResizeVectorPlanes() {
  vec_num_targets_ = vec_sketch_targets_ + vec_hessian_planes_;
  cuda_histogram_constructor_->SetNumHistPlanes(vec_num_targets_);
  vec_plane_structs_.Resize(2 * static_cast<size_t>(vec_num_targets_));
  vec_root_sum_gradients_.assign(vec_num_targets_, 0.0);
  vec_root_sum_hessians_.assign(vec_num_targets_, 0.0);
  if (cuda_gradient_discretizer_ != nullptr) {
    cuda_gradient_discretizer_->SetNumPlanes(vec_num_targets_);
    cuda_gradient_discretizer_->SetErrorFeedback(
      fixedpoint_quant_ && FalcataPlan::Get().quant_ef && vec_sketch_method_ == VecSketchMethod::kNone,
      vec_num_targets_);
  }
}

void CUDASingleGPUTreeLearner::PrepareVectorSketchBeforeTrain(
    const data_size_t* bag_indices, const data_size_t root_num_data) {
  const int T = vec_full_targets_;
  const int K = vec_sketch_targets_;
  CHECK_GT(T, 1);
  CHECK_GE(K, 2);
  CHECK_LE(K, 16);
  CHECK_NOTNULL(vec_full_gradients_);
  CHECK_NOTNULL(vec_full_hessians_);

  vec_plane_scales_.assign(static_cast<size_t>(K), 1.0);
  vec_plane_hessian_.assign(static_cast<size_t>(K), -1);

  // 1. Shared Hessian plane for split scoring:
  //    - For varying-Hessian objectives (multiclass, multiclassova, multi_label), compute
  //      the per-row mean Hessian across all T outputs into a single [num_data] plane.
  //    - For shared-Hessian objectives (multi_regression, multi_quantile), plane 0 already
  //      holds the exact shared Hessian; reuse vec_full_hessians_ with zero copy.
  if (vec_varying_hessian_) {
    if (cuda_vec_sketch_hessians_.Size() < static_cast<size_t>(num_data_)) {
      cuda_vec_sketch_hessians_.ResizeDiscard(static_cast<size_t>(num_data_));
    }
    const double* hessian_weights = nullptr;
    if (!vec_target_weights_.empty()) {
      if (!vec_hessian_weights_uploaded_) {
        double weight_sum = 0.0;
        for (const double w : vec_target_weights_) {
          weight_sum += w;
        }
        std::vector<double> normalized(vec_target_weights_);
        for (double& w : normalized) {
          w /= weight_sum;
        }
        cuda_vec_hessian_weights_.InitFromHostVector(normalized);
        vec_hessian_weights_uploaded_ = true;
      }
      hessian_weights = cuda_vec_hessian_weights_.RawDataReadOnly();
    }
    LaunchVectorMeanHessianKernel(vec_full_hessians_, hessian_weights, cuda_vec_sketch_hessians_.RawData(),
                                  num_data_, T);
    hessians_ = cuda_vec_sketch_hessians_.RawData();
  } else {
    hessians_ = vec_full_hessians_;
  }

  // 2. Gradient sketching (T -> K <= 16):
  if (vec_sketch_method_ == VecSketchMethod::kNone && vec_target_weights_.empty() && vec_hessian_planes_ == 0) {
    gradients_ = vec_full_gradients_;
    return;
  }

  const size_t sketch_grad_elems = static_cast<size_t>(K + vec_hessian_planes_) * static_cast<size_t>(num_data_);
  if (cuda_vec_sketch_gradients_.Size() < sketch_grad_elems) {
    cuda_vec_sketch_gradients_.ResizeDiscard(sketch_grad_elems);
  }

  // Gather the targets in vec_sketch_host_selected_ into the K planes, times sqrt(target_weights) if there are any.
  // With missing labels, the targets' own Hessians follow (VectorLeafPlan::hessian_group).
  const auto gather_selected = [this, K]() {
    if (cuda_vec_selected_targets_.Size() < static_cast<size_t>(K)) {
      cuda_vec_selected_targets_.ResizeDiscard(static_cast<size_t>(K));
    }
    CopyFromHostToCUDADeviceAsync<int>(cuda_vec_selected_targets_.RawData(),
                                       vec_sketch_host_selected_.data(),
                                       static_cast<size_t>(K), nullptr, __FILE__, __LINE__);
    const float* plane_scales = nullptr;
    if (!vec_target_weights_.empty()) {
      vec_host_plane_scales_.resize(static_cast<size_t>(K));
      for (int k = 0; k < K; ++k) {
        const int t = vec_sketch_host_selected_[static_cast<size_t>(k)];
        vec_host_plane_scales_[static_cast<size_t>(k)] =
            static_cast<float>(std::sqrt(vec_target_weights_[static_cast<size_t>(t)]));
      }
      if (cuda_vec_plane_scales_.Size() < static_cast<size_t>(K)) {
        cuda_vec_plane_scales_.ResizeDiscard(static_cast<size_t>(K));
      }
      CopyFromHostToCUDADeviceAsync<float>(cuda_vec_plane_scales_.RawData(), vec_host_plane_scales_.data(),
                                           static_cast<size_t>(K), nullptr, __FILE__, __LINE__);
      plane_scales = cuda_vec_plane_scales_.RawDataReadOnly();
      vec_plane_scales_.assign(vec_host_plane_scales_.begin(), vec_host_plane_scales_.end());
    }
    LaunchSketchGatherTargetsKernel(vec_full_gradients_, cuda_vec_selected_targets_.RawData(), plane_scales,
                                    num_data_, K, cuda_vec_sketch_gradients_.RawData());
    if (vec_hessian_planes_ > 0) {
      vec_plane_hessian_ = vector_leaf_cpu::AssignHessianPlanes(vec_hessian_group_, vec_hessian_planes_,
                                                                vec_sketch_host_selected_, &vec_host_hessian_sources_);
      for (int& plane : vec_plane_hessian_) {
        plane = plane < 0 ? -1 : K + plane;
      }
      for (int& target : vec_host_hessian_sources_) {
        target = std::max(target, 0);  // nobody reads an unused plane
      }
      if (cuda_vec_hessian_sources_.Size() < vec_host_hessian_sources_.size()) {
        cuda_vec_hessian_sources_.ResizeDiscard(vec_host_hessian_sources_.size());
      }
      CopyFromHostToCUDADeviceAsync<int>(cuda_vec_hessian_sources_.RawData(), vec_host_hessian_sources_.data(),
                                         vec_host_hessian_sources_.size(), nullptr, __FILE__, __LINE__);
      LaunchSketchGatherTargetsKernel(vec_full_hessians_, cuda_vec_hessian_sources_.RawData(), nullptr, num_data_,
                                      vec_hessian_planes_,
                                      cuda_vec_sketch_gradients_.RawData() + static_cast<size_t>(K) * num_data_);
    }
  };
  if (vec_sketch_method_ == VecSketchMethod::kNone) {
    vec_sketch_host_selected_.resize(static_cast<size_t>(K));
    for (int t = 0; t < K; ++t) {
      vec_sketch_host_selected_[static_cast<size_t>(t)] = t;
    }
    gather_selected();
    gradients_ = cuda_vec_sketch_gradients_.RawData();
    return;
  }

  const auto splitmix64 = [](uint64_t* state) -> uint64_t {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  };
  uint64_t rng_state = (static_cast<uint64_t>(static_cast<uint32_t>(config_->seed)) << 32) ^
                       (vec_sketch_iter_ * 0x9E3779B97F4A7C15ULL) ^ 0xD1B54A32D192ED03ULL;
  ++vec_sketch_iter_;

  if (vec_sketch_method_ == VecSketchMethod::kTopK) {
    if (cuda_vec_target_energy_.Size() < static_cast<size_t>(T)) {
      cuda_vec_target_energy_.ResizeDiscard(static_cast<size_t>(T));
    }
    LaunchSketchTargetEnergyKernel(vec_full_gradients_, bag_indices, root_num_data, num_data_, T,
                                   cuda_vec_target_energy_.RawData());
#ifdef USE_NCCL
    if (nccl_communicator_ != nullptr) {
      NCCLAllReduce<double>(cuda_vec_target_energy_.RawDataReadOnly(),
                            cuda_vec_target_energy_.RawData(),
                            static_cast<size_t>(T), ncclFloat64, ncclSum, nccl_communicator_, nullptr);
    }
#endif
    std::vector<double> energies(static_cast<size_t>(T), 0.0);
    CopyFromCUDADeviceToHost<double>(energies.data(), cuda_vec_target_energy_.RawData(),
                                     static_cast<size_t>(T), __FILE__, __LINE__);
    for (size_t t = 0; t < vec_target_weights_.size(); ++t) {
      energies[t] *= vec_target_weights_[t];
    }
    vec_sketch_host_selected_.resize(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) {
      vec_sketch_host_selected_[static_cast<size_t>(t)] = t;
    }
    std::partial_sort(vec_sketch_host_selected_.begin(), vec_sketch_host_selected_.begin() + K,
                      vec_sketch_host_selected_.end(),
                      [&energies](int a, int b) {
                        const double ea = energies[static_cast<size_t>(a)];
                        const double eb = energies[static_cast<size_t>(b)];
                        return (ea != eb) ? (ea > eb) : (a < b);
                      });
    vec_sketch_host_selected_.resize(static_cast<size_t>(K));
    std::sort(vec_sketch_host_selected_.begin(), vec_sketch_host_selected_.end());
    gather_selected();
  } else if (vec_sketch_method_ == VecSketchMethod::kRandomSample) {
    const std::vector<double> sampling_weights =
        vector_leaf_cpu::SamplingWeights(vec_target_weights_, trainable_targets_);
    vec_sketch_host_selected_ = vector_leaf_cpu::SampleSketchTargets(T, K, sampling_weights, &rng_state);
    gather_selected();
  } else {
    // SketchBoost RandomProjection: Rademacher (+/- 1 / sqrt(K)) T x K matrix.
    // For T >= 2, ensure no column is all-same-sign (which would identically cancel
    // zero-sum multiclass softmax gradients, e.g. 50% of columns when T == 2).
    const size_t proj_elems = static_cast<size_t>(T) * static_cast<size_t>(K);
    vec_sketch_host_proj_.resize(proj_elems);
    const float scale = 1.0f / std::sqrt(static_cast<float>(K));
    uint64_t bits = 0;
    int bits_left = 0;
    for (size_t idx = 0; idx < proj_elems; ++idx) {
      if (bits_left == 0) {
        bits = splitmix64(&rng_state);
        bits_left = 64;
      }
      vec_sketch_host_proj_[idx] = (bits & 1ULL) ? scale : -scale;
      bits >>= 1;
      --bits_left;
    }
    if (T >= 2) {
      for (int k = 0; k < K; ++k) {
        const float first = vec_sketch_host_proj_[static_cast<size_t>(k)];
        bool all_same = true;
        for (int t = 1; t < T; ++t) {
          if (vec_sketch_host_proj_[static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(k)] != first) {
            all_same = false;
            break;
          }
        }
        if (all_same) {
          const int flip_t = static_cast<int>(splitmix64(&rng_state) % static_cast<uint64_t>(T));
          vec_sketch_host_proj_[static_cast<size_t>(flip_t) * static_cast<size_t>(K) + static_cast<size_t>(k)] = -first;
        }
      }
    }
    if (!vec_target_weights_.empty()) {
      for (size_t idx = 0; idx < proj_elems; ++idx) {
        vec_sketch_host_proj_[idx] *=
            static_cast<float>(std::sqrt(vec_target_weights_[idx / static_cast<size_t>(K)]));
      }
    }
    if (cuda_vec_proj_matrix_.Size() < proj_elems) {
      cuda_vec_proj_matrix_.ResizeDiscard(proj_elems);
    }
    CopyFromHostToCUDADeviceAsync<float>(cuda_vec_proj_matrix_.RawData(),
                                         vec_sketch_host_proj_.data(),
                                         proj_elems, nullptr, __FILE__, __LINE__);
    LaunchSketchRandomProjKernel(vec_full_gradients_, cuda_vec_proj_matrix_.RawData(),
                                 num_data_, T, K, cuda_vec_sketch_gradients_.RawData());
  }
  gradients_ = cuda_vec_sketch_gradients_.RawData();
}

void CUDASingleGPUTreeLearner::RefitFullVectorLeavesCUDA(CUDATree* tree) {
  CHECK_NOTNULL(tree);
  CHECK_GT(vec_full_targets_, 1);
  CHECK_EQ(tree->leaf_value_dim(), vec_full_targets_);
  CHECK_NOTNULL(vec_full_gradients_);
  CHECK_NOTNULL(vec_full_hessians_);
  const double refit_min_sum_hessian =
      vector_leaf_cpu::RefitMinSumHessian(config_, LabelMetadata().label_missing() != nullptr);
  cuda_data_partition_->EnsureLevelPartitioned();
  if (vector_leaf_cpu::UsesRefitWalk(config_)) {
    RefitFullVectorLeavesSmoothCUDA(tree, refit_min_sum_hessian);
    return;
  }
#ifdef USE_NCCL
  if (nccl_communicator_ != nullptr) {
    const int n_leaves = tree->num_leaves();
    const size_t gh_elems = static_cast<size_t>(n_leaves) * static_cast<size_t>(vec_full_targets_) * 2;
    if (cuda_vec_refit_gh_.Size() < gh_elems) {
      cuda_vec_refit_gh_.ResizeDiscard(gh_elems);
    }
    if (cuda_vec_refit_global_cnt_.Size() < static_cast<size_t>(n_leaves)) {
      cuda_vec_refit_global_cnt_.ResizeDiscard(static_cast<size_t>(n_leaves));
    }
    CopyFromHostToCUDADevice<data_size_t>(
        cuda_vec_refit_global_cnt_.RawData(), global_num_data_in_leaf_.data(),
        static_cast<size_t>(n_leaves), __FILE__, __LINE__);
    LaunchVectorRefitFullLeafSumsKernel(
        vec_full_gradients_, vec_full_hessians_,
        cuda_data_partition_->cuda_data_indices(),
        cuda_data_partition_->cuda_leaf_data_start(),
        cuda_data_partition_->cuda_leaf_num_data(),
        num_data_, n_leaves, vec_full_targets_,
        cuda_vec_refit_gh_.RawData());
    NCCLAllReduce<double>(cuda_vec_refit_gh_.RawDataReadOnly(), cuda_vec_refit_gh_.RawData(),
                          gh_elems, ncclFloat64, ncclSum, nccl_communicator_, nullptr);
    LaunchVectorRefitApplyLeafValuesKernel(
        cuda_vec_refit_gh_.RawDataReadOnly(),
        cuda_vec_refit_global_cnt_.RawDataReadOnly(),
        n_leaves, vec_full_targets_,
        config_->lambda_l1, config_->lambda_l2, config_->max_delta_step,
        refit_min_sum_hessian,
        tree->cuda_leaf_values_vec_ref(),
        tree->cuda_leaf_value_ref());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    return;
  }
#endif
  LaunchVectorRefitFullLeafValuesKernel(
      vec_full_gradients_,
      vec_full_hessians_,
      cuda_data_partition_->cuda_data_indices(),
      cuda_data_partition_->cuda_leaf_data_start(),
      cuda_data_partition_->cuda_leaf_num_data(),
      num_data_,
      tree->num_leaves(),
      vec_full_targets_,
      config_->lambda_l1,
      config_->lambda_l2,
      config_->max_delta_step,
      refit_min_sum_hessian,
      tree->cuda_leaf_values_vec_ref(),
      tree->cuda_leaf_value_ref());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

bool CUDASingleGPUTreeLearner::GrowsObliviousVectorTrees() const {
  return config_->tree_growth == std::string("oblivious") && vec_num_targets_ > 1;
}

void CUDASingleGPUTreeLearner::TrainObliviousVectorTree(CUDATree* tree) {
  if (nccl_communicator_ != nullptr || fp_merge_state_ != nullptr) {
    Log::Fatal("tree_growth=oblivious with tree_mode=vector_leaf needs num_gpu=1.");
  }
  if (cuda_oblivious_vector_trainer_ == nullptr) {
    cuda_oblivious_vector_trainer_.reset(new CUDAObliviousVectorTrainer());
  }
  const CUDAColumnData* column_data = cuda_data_partition_->cuda_column_data();
  if (column_data == nullptr) {
    column_data = train_data_->cuda_column_data();
  }
  // TracksNodeKeys() is always true for vector leaves, so Train() already incremented bynode_tree_count_ for this tree
  // (matching CPU vec_tree_count_ across leaf_wise <-> oblivious switches).
  CHECK_GT(bynode_tree_count_, static_cast<uint64_t>(0));
  const uint64_t tree_index = bynode_tree_count_ - 1;
  CUDAObliviousVectorInput input;
  input.gradients = gradients_;
  input.hessians = hessians_;
  if (config_->use_quantized_grad) {
    for (int plane = 0; plane < vec_num_targets_; ++plane) {
      input.quantized_planes.push_back(reinterpret_cast<const uint32_t*>(
          cuda_gradient_discretizer_->discretized_gradients_and_hessians(plane)));
    }
    input.gradient_scales = cuda_gradient_discretizer_->grad_scale_ptr();
    input.hessian_scale = cuda_gradient_discretizer_->hess_scale_ptr();
    input.hessian_ridge_quanta = oblivious_hessian_ridge_quanta_;
  }
  input.num_planes = vec_num_targets_;
  input.plane_scales = vec_plane_scales_.empty() ? nullptr : vec_plane_scales_.data();
  input.used_indices = cuda_data_partition_->use_bagging() ? cuda_data_partition_->cuda_data_indices() : nullptr;
  input.num_used = cuda_data_partition_->root_num_data();
  input.set_outputs = !vec_needs_full_refit_;
  input.tree_index = tree_index;
  input.root_key = vector_leaf_key::Root(tree_index);
  cuda_oblivious_vector_trainer_->Train(train_data_, column_data, config_, &col_sampler_, input, tree,
                                        cuda_data_partition_->mutable_cuda_data_index_to_leaf_index());
  if (!vec_needs_full_refit_) {
    // the rows of each leaf are gathered only if a leaf renewal asks for them
    oblivious_partition_deferred_ = true;
    oblivious_partition_num_leaves_ = tree->num_leaves();
    return;
  }
  // the refit sums doubles, so the rows of a leaf must come in the same order in every run
  cuda_data_partition_->PartitionFromLeafMap(tree->num_leaves(), nullptr, &leaf_num_data_, &leaf_data_start_,
                                             /*keep_row_order=*/true);
  if (tree->num_leaves() == 1) {
    tree->SyncNodeCountsFromPartition(leaf_num_data_);  // a tree without a split has no count yet; path_smooth needs it
  }
  bool has_empty_leaf = false;
  for (int leaf = 0; leaf < tree->num_leaves(); ++leaf) {
    has_empty_leaf |= tree->data_count(~leaf) == 0 && tree->num_leaves() > 1;
  }
  if (has_empty_leaf) {
    // such a leaf takes its parent's output, which only the walk down the tree knows
    RefitFullVectorLeavesSmoothCUDA(
        tree, vector_leaf_cpu::RefitMinSumHessian(config_, LabelMetadata().label_missing() != nullptr));
  } else {
    RefitFullVectorLeavesCUDA(tree);
  }
  tree->SyncLeafOutputFromCUDAToHost();
  if (tree->num_leaves() > 1) {
    tree->RecomputeInternalValuesFromLeaves();
  }
}

void CUDASingleGPUTreeLearner::RefitFullVectorLeavesSmoothCUDA(CUDATree* tree, const double min_sum_hessian) {
  // path_smooth pulls every node's output toward its parent's and monotone constraints bound it by the splits above, so
  // the leaves need the outputs of the nodes above them.
  // The sums and the walk stay on the device; the host tree, which the caller has completed (exact counts included),
  // supplies the final structure.
  const int num_leaves = tree->num_leaves();
  const size_t elems = static_cast<size_t>(num_leaves) * static_cast<size_t>(vec_full_targets_) * 2;
  if (cuda_vec_refit_gh_.Size() < elems) {
    cuda_vec_refit_gh_.ResizeDiscard(elems);
  }
  LaunchVectorRefitFullLeafSumsKernel(
      vec_full_gradients_, vec_full_hessians_,
      cuda_data_partition_->cuda_data_indices(),
      cuda_data_partition_->cuda_leaf_data_start(),
      cuda_data_partition_->cuda_leaf_num_data(),
      num_data_, num_leaves, vec_full_targets_,
      cuda_vec_refit_gh_.RawData());
#ifdef USE_NCCL
  if (nccl_communicator_ != nullptr) {
    NCCLAllReduce<double>(cuda_vec_refit_gh_.RawDataReadOnly(), cuda_vec_refit_gh_.RawData(),
                          elems, ncclFloat64, ncclSum, nccl_communicator_, nullptr);
  }
#endif  // USE_NCCL
  std::vector<data_size_t> leaf_count(static_cast<size_t>(num_leaves));
  for (int leaf = 0; leaf < num_leaves; ++leaf) {
    leaf_count[static_cast<size_t>(leaf)] = tree->data_count(~leaf);
  }
  const std::vector<int> structure = vector_leaf_cpu::SmoothRefitStructure(*tree, leaf_count, train_data_, config_);
  if (cuda_vec_smooth_structure_.Size() < structure.size()) {
    cuda_vec_smooth_structure_.ResizeDiscard(structure.size());
  }
  CopyFromHostToCUDADevice<int>(cuda_vec_smooth_structure_.RawData(), structure.data(), structure.size(),
                                __FILE__, __LINE__);
  // with missing labels every target is smoothed by its own labelled rows (num_gpu > 1 refuses missing labels)
  const data_size_t* label_count = nullptr;
  if (vector_leaf_cpu::HasLabelMaskPerTarget(LabelMetadata(), vec_full_targets_, num_data_)) {
    const size_t num_counts = static_cast<size_t>(num_leaves) * static_cast<size_t>(vec_full_targets_);
    if (cuda_vec_label_count_.Size() < num_counts) {
      cuda_vec_label_count_.ResizeDiscard(num_counts);
    }
    LaunchVectorLeafLabelCountKernel(LabelMetadata().cuda_metadata()->cuda_label_missing(), num_leaves,
                                     cuda_vec_label_count_.RawData());
    label_count = cuda_vec_label_count_.RawDataReadOnly();
  }
  const size_t scratch_size =
    std::max<size_t>(vector_leaf_cpu::SmoothRefitScratchSize(config_, num_leaves, vec_full_targets_), 1);
  if (cuda_vec_smooth_scratch_.Size() < scratch_size) {
    cuda_vec_smooth_scratch_.ResizeDiscard(scratch_size);
  }
  LaunchVectorSmoothRefitKernel(
    vector_leaf_cpu::MakeSmoothRefit(config_, num_leaves, vec_full_targets_, cuda_vec_smooth_structure_.RawDataReadOnly(),
                                     cuda_vec_refit_gh_.RawDataReadOnly(), label_count,
                                     cuda_vec_smooth_scratch_.RawData(), tree->cuda_leaf_values_vec_ref(),
                                     min_sum_hessian),
    tree->cuda_leaf_value_ref());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void CUDASingleGPUTreeLearner::CheckVectorLeafSupported() const {
  if (vec_sketch_targets_ > 16) {
    Log::Fatal("tree_mode=vector_leaf supports at most 16 split-finding planes "
               "(got %d).", vec_sketch_targets_);
  }
  if (cuda_best_split_finder_->use_global_memory() ||
      cuda_best_split_finder_->max_num_bin_in_feature() > NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER) {
    Log::Fatal("tree_mode=vector_leaf multi-target training requires every "
               "feature to fit %d histogram bins (reduce max_bin).",
               NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER);
  }
  if (col_sampler_.has_custom_bynode_sampling()) {
    // Init refuses these already; a parameter reset must not get past it
    Log::Fatal("tree_mode=vector_leaf multi-target training does not support split_select_weights, "
               "always_split_variables, feature_groups or feature_group_weights on CUDA yet; use device_type=cpu.");
  }
  if (config_->feature_fraction_bylevel < 1.0) {
    Log::Fatal("tree_mode=vector_leaf multi-target training does not support feature_fraction_bylevel yet.");
  }
  if (!config_->forcedsplits_filename.empty() ||
      (forced_split_json_ != nullptr && !forced_split_json_->is_null())) {
    Log::Fatal("tree_mode=vector_leaf multi-target training does not support "
               "forcedsplits_filename yet.");
  }
}

VectorLeafReg CUDASingleGPUTreeLearner::RootReg(const int plane) const {
  if (vec_num_targets_ <= 1) {
    return VectorLeafReg{config_->lambda_l1, config_->max_delta_step, config_->path_smooth};
  }
  if (plane >= vec_sketch_targets_) {
    return VectorLeafReg{0.0, 0.0, 0.0};  // a Hessian plane has no output
  }
  return VectorLeafReg{config_->lambda_l1, VectorSearchMaxDeltaStep(config_), config_->path_smooth}.ForPlane(
    vec_plane_scales_[static_cast<size_t>(plane)]);
}

void CUDASingleGPUTreeLearner::VectorInitRootPlanes(
    const data_size_t* leaf_splits_init_indices, const data_size_t root_num_data) {
  const int num_targets = vec_num_targets_;
  CUDALeafSplitsStruct* planes = vec_plane_structs_.RawData();
  vec_root_sum_gradients_[0] = leaf_sum_gradients_[0];
  vec_root_sum_hessians_[0] = leaf_sum_hessians_[0];
  // When full refit runs after tree growth (SketchBoost or varying-Hessian vector leaves),
  // RefitFullVectorLeavesCUDA computes exact T-dim leaf outputs directly on device (even
  // for a 1-leaf stump), so planes 1..K-1 never need synchronous host readbacks here.
  const bool defer_plane_readback = vec_needs_full_refit_;
  if (!config_->use_quantized_grad && nccl_communicator_ == nullptr) {
    // Batched non-quantized single-GPU / feature-parallel root init: 2 kernels fill all 2*T
    // structs directly on device with zero D2D memcpys and at most one batched D2H readback.
    // Multi-GPU NCCL keeps the InitValues loop below so each plane's root sum is all-reduced.
    LaunchVectorInitRootPlanesKernel(leaf_splits_init_indices, root_num_data, !defer_plane_readback);
    if (vec_hessian_planes_ > 0 && vector_leaf_cpu::UsesRefitWalk(config_)) {
      LaunchVectorRootOutputKernel(planes);
    }
    if (config_->HasMonotoneConstraint()) {
      const std::vector<VectorLeafBounds> root_bounds(static_cast<size_t>(num_targets), VectorLeafBounds::Unbounded());
      const size_t size = static_cast<size_t>(config_->num_leaves) * static_cast<size_t>(num_targets);
      if (cuda_vec_leaf_bounds_.Size() < size) {
        cuda_vec_leaf_bounds_.ResizeDiscard(size);
      }
      CopyFromHostToCUDADevice<VectorLeafBounds>(cuda_vec_leaf_bounds_.RawData(), root_bounds.data(), root_bounds.size(),
                                                 __FILE__, __LINE__);
    }
    return;
  }
  // plane 0 is exactly the primary init BeforeTrain just ran
  CopyFromCUDADeviceToCUDADeviceAsync<CUDALeafSplitsStruct>(
    planes, cuda_smaller_leaf_splits_->GetCUDAStruct(), 1, __FILE__, __LINE__);
  // planes 1..T-1: rerun the root reduction on each target's gradient slice
  // into the primary struct, snapshot it into the plane slab, then restore
  // plane 0 as the primary contents
  for (int t = 1; t < num_targets; ++t) {
    if (config_->use_quantized_grad) {
      cuda_smaller_leaf_splits_->InitValues(
        RootReg(t).lambda_l1,
        config_->lambda_l2,
        RootReg(t).max_delta_step,
        reinterpret_cast<const int16_t*>(
          cuda_gradient_discretizer_->discretized_gradients_and_hessians(t)),
        leaf_splits_init_indices,
        cuda_data_partition_->cuda_data_indices(),
        root_num_data,
        cuda_histogram_constructor_->cuda_hist_pointer() +
          static_cast<size_t>(t) * 2 * num_total_bin_,
        &vec_root_sum_gradients_[t],
        &vec_root_sum_hessians_[t],
        cuda_gradient_discretizer_->grad_scale_ptr(t),
        cuda_gradient_discretizer_->hess_scale_ptr(),
        defer_plane_readback);
    } else {
      cuda_smaller_leaf_splits_->InitValues(
        RootReg(t).lambda_l1,
        config_->lambda_l2,
        RootReg(t).max_delta_step,
        gradients_ + static_cast<size_t>(t) * num_data_,
        VectorPlaneHessianPtr(t),
        leaf_splits_init_indices,
        cuda_data_partition_->cuda_data_indices(),
        root_num_data,
        cuda_histogram_constructor_->cuda_hist_pointer() +
          static_cast<size_t>(t) * 2 * num_total_bin_,
        &vec_root_sum_gradients_[t],
        &vec_root_sum_hessians_[t],
        defer_plane_readback);
    }
    CopyFromCUDADeviceToCUDADeviceAsync<CUDALeafSplitsStruct>(
      planes + t, cuda_smaller_leaf_splits_->GetCUDAStruct(), 1, __FILE__, __LINE__);
  }
  if (vec_hessian_planes_ > 0 && vector_leaf_cpu::UsesRefitWalk(config_)) {
    // InitValues took the shared Hessian; path_smooth pulls the root's children toward these outputs, and a target that
    // a monotone constraint keeps from changing stays at its own
    LaunchVectorRootOutputKernel(planes);
  }
  if (num_targets > 1) {
    CopyFromCUDADeviceToCUDADeviceAsync<CUDALeafSplitsStruct>(
      cuda_smaller_leaf_splits_->GetCUDAStructRef(), planes, 1, __FILE__, __LINE__);
  }
  if (config_->HasMonotoneConstraint()) {
    const std::vector<VectorLeafBounds> root_bounds(static_cast<size_t>(num_targets), VectorLeafBounds::Unbounded());
    const size_t size = static_cast<size_t>(config_->num_leaves) * static_cast<size_t>(num_targets);
    if (cuda_vec_leaf_bounds_.Size() < size) {
      cuda_vec_leaf_bounds_.ResizeDiscard(size);
    }
    CopyFromHostToCUDADevice<VectorLeafBounds>(cuda_vec_leaf_bounds_.RawData(), root_bounds.data(), root_bounds.size(),
                                               __FILE__, __LINE__);
  }
  // larger-leaf planes start empty, like the primary larger struct
  for (int t = 0; t < num_targets; ++t) {
    CopyFromCUDADeviceToCUDADeviceAsync<CUDALeafSplitsStruct>(
      planes + num_targets + t, cuda_larger_leaf_splits_->GetCUDAStruct(), 1, __FILE__, __LINE__);
  }
}

void CUDASingleGPUTreeLearner::EnqueuePairBestSplitSearchVector(const CUDATree* tree,
    const int smaller_leaf_index, const int larger_leaf_index) {
  const int num_targets = vec_num_targets_;
  CUDALeafSplitsStruct* planes = vec_plane_structs_.RawData();
  SelectFeatureByNode(tree, smaller_leaf_index, larger_leaf_index);
  cuda_best_split_finder_->SetVectorPairNodeKeys(
    bynode_node_key_[smaller_leaf_index], larger_leaf_index < 0 ? 0 : bynode_node_key_[larger_leaf_index]);
  cuda_best_split_finder_->SetVectorPairMonotone(
    config_->HasMonotoneConstraint() ? cuda_vec_leaf_bounds_.RawDataReadOnly() : nullptr,
    ComputeMonotonePenaltyFactor(tree, smaller_leaf_index),
    larger_leaf_index < 0 ? 1.0 : ComputeMonotonePenaltyFactor(tree, larger_leaf_index));
  const data_size_t global_num_data_in_smaller_leaf = nccl_communicator_ != nullptr ?
    global_num_data_in_leaf_[smaller_leaf_index] : leaf_num_data_[smaller_leaf_index];
  const data_size_t global_num_data_in_larger_leaf = nccl_communicator_ != nullptr ?
    (larger_leaf_index < 0 ? 0 : global_num_data_in_leaf_[larger_leaf_index]) :
    (larger_leaf_index < 0 ? 0 : leaf_num_data_[larger_leaf_index]);
  const data_size_t num_data_in_smaller_leaf = leaf_num_data_[smaller_leaf_index];
  const data_size_t num_data_in_larger_leaf =
    larger_leaf_index < 0 ? 0 : leaf_num_data_[larger_leaf_index];
  const double sum_hessians_in_smaller_leaf = leaf_sum_hessians_[smaller_leaf_index];
  const double sum_hessians_in_larger_leaf =
    larger_leaf_index < 0 ? 0 : leaf_sum_hessians_[larger_leaf_index];
  CUDABestSplitFinder::VectorQuantArgs quant;
  uint8_t parent_num_bits = 0, smaller_num_bits = 0, larger_num_bits = 0;
  if (config_->use_quantized_grad) {
    quant.grad_scales = cuda_gradient_discretizer_->grad_scale_ptr(0);
    quant.hess_scale = cuda_gradient_discretizer_->hess_scale_ptr();
    if (larger_leaf_index >= 0) {
      const int parent_leaf_index = std::min(smaller_leaf_index, larger_leaf_index);
      if (nccl_communicator_ != nullptr) {
        parent_num_bits = cuda_gradient_discretizer_->GetHistBitsInNode<true>(parent_leaf_index);
        smaller_num_bits = cuda_gradient_discretizer_->GetHistBitsInLeaf<true>(smaller_leaf_index);
        larger_num_bits = cuda_gradient_discretizer_->GetHistBitsInLeaf<true>(larger_leaf_index);
      } else {
        parent_num_bits = cuda_gradient_discretizer_->GetHistBitsInNode<false>(parent_leaf_index);
        smaller_num_bits = cuda_gradient_discretizer_->GetHistBitsInLeaf<false>(smaller_leaf_index);
        larger_num_bits = cuda_gradient_discretizer_->GetHistBitsInLeaf<false>(larger_leaf_index);
      }
    } else {
      parent_num_bits = nccl_communicator_ != nullptr ?
        cuda_gradient_discretizer_->GetHistBitsInLeaf<true>(0) :
        cuda_gradient_discretizer_->GetHistBitsInLeaf<false>(0);
      smaller_num_bits = parent_num_bits;
      larger_num_bits = parent_num_bits;
    }
    quant.smaller_num_bits = smaller_num_bits;
    quant.larger_num_bits = larger_num_bits;
  }
  global_timer.Start("CUDASingleGPUTreeLearner::ConstructHistogramForLeaf");
  const bool use_pipelines = num_targets > 1 && nccl_communicator_ == nullptr &&
                             cuda_histogram_constructor_->CanPipelineVectorConstruct();
  if (use_pipelines) {
    cuda_histogram_constructor_->FanOutPipelinesFromPrimary();
  }
  if (nccl_communicator_ != nullptr) {
    // Under NCCL: construct all T planes' smaller histograms first, all-reduce them across
    // ranks, and then run SubtractHistogramForLeaf (which also fixes MFB against global totals).
    for (int t = 0; t < num_targets; ++t) {
      if (config_->use_quantized_grad) {
        cuda_histogram_constructor_->SelectGradientPlane(
          reinterpret_cast<const score_t*>(
            cuda_gradient_discretizer_->discretized_gradients_and_hessians(t)),
          nullptr, /*grad_only=*/t > 0);
      } else {
        cuda_histogram_constructor_->SelectGradientPlane(
          gradients_ + static_cast<size_t>(t) * num_data_,
          VectorPlaneHessianPtr(t),
          /*grad_only=*/t > 0);
      }
      cuda_histogram_constructor_->ConstructHistogramForLeaf(
        planes + t,
        planes + num_targets + t,
        global_num_data_in_smaller_leaf,
        global_num_data_in_larger_leaf,
        num_data_in_smaller_leaf,
        num_data_in_larger_leaf,
        sum_hessians_in_smaller_leaf,
        sum_hessians_in_larger_leaf,
        smaller_num_bits);
    }
    const bool construct_ran =
        !((global_num_data_in_smaller_leaf <= config_->min_data_in_leaf ||
           sum_hessians_in_smaller_leaf <= config_->min_sum_hessian_in_leaf) &&
          (global_num_data_in_larger_leaf <= config_->min_data_in_leaf ||
           sum_hessians_in_larger_leaf <= config_->min_sum_hessian_in_leaf));
    if (construct_ran) {
      NCCLReduceVectorPairHistograms(smaller_leaf_index, num_targets, smaller_num_bits);
    }
    for (int t = 0; t < num_targets; ++t) {
      if (config_->use_quantized_grad) {
        cuda_histogram_constructor_->SelectGradientPlane(
          reinterpret_cast<const score_t*>(
            cuda_gradient_discretizer_->discretized_gradients_and_hessians(t)),
          nullptr, /*grad_only=*/t > 0);
      } else {
        cuda_histogram_constructor_->SelectGradientPlane(
          gradients_ + static_cast<size_t>(t) * num_data_,
          VectorPlaneHessianPtr(t),
          /*grad_only=*/t > 0);
      }
      cuda_histogram_constructor_->SubtractHistogramForLeaf(
        planes + t,
        planes + num_targets + t,
        config_->use_quantized_grad, parent_num_bits, smaller_num_bits, larger_num_bits);
    }
  } else {
    for (int t = 0; t < num_targets; ++t) {
      if (use_pipelines) {
        cuda_histogram_constructor_->SetActivePipeline(t % CUDAHistogramConstructor::kNumHistPipelines);
      }
      if (config_->use_quantized_grad) {
        cuda_histogram_constructor_->SelectGradientPlane(
          reinterpret_cast<const score_t*>(
            cuda_gradient_discretizer_->discretized_gradients_and_hessians(t)),
          nullptr, /*grad_only=*/t > 0);
      } else {
        cuda_histogram_constructor_->SelectGradientPlane(
          gradients_ + static_cast<size_t>(t) * num_data_,
          VectorPlaneHessianPtr(t),
          /*grad_only=*/t > 0);
      }
      cuda_histogram_constructor_->ConstructHistogramForLeaf(
        planes + t,
        planes + num_targets + t,
        num_data_in_smaller_leaf,
        num_data_in_larger_leaf,
        num_data_in_smaller_leaf,
        num_data_in_larger_leaf,
        sum_hessians_in_smaller_leaf,
        sum_hessians_in_larger_leaf,
        smaller_num_bits);
      cuda_histogram_constructor_->SubtractHistogramForLeaf(
        planes + t,
        planes + num_targets + t,
        config_->use_quantized_grad, parent_num_bits, smaller_num_bits, larger_num_bits);
    }
  }
  if (use_pipelines) {
    cuda_histogram_constructor_->JoinPipelinesToPrimary(num_targets);
  }
  if (config_->use_quantized_grad) {
    cuda_histogram_constructor_->SelectGradientPlane(
      reinterpret_cast<const score_t*>(
        cuda_gradient_discretizer_->discretized_gradients_and_hessians(0)),
      nullptr);
  } else {
    cuda_histogram_constructor_->SelectGradientPlane(gradients_, hessians_);
  }
  global_timer.Stop("CUDASingleGPUTreeLearner::ConstructHistogramForLeaf");
  global_timer.Start("CUDASingleGPUTreeLearner::FindBestSplitsForLeaf");
  cuda_best_split_finder_->FindBestSplitsForLeafVector(
    planes,
    planes + num_targets,
    smaller_leaf_index, larger_leaf_index,
    global_num_data_in_smaller_leaf, global_num_data_in_larger_leaf,
    sum_hessians_in_smaller_leaf, sum_hessians_in_larger_leaf,
    GrowthMaxDepth() <= 0 || tree->leaf_depth(smaller_leaf_index) < GrowthMaxDepth(),
    larger_leaf_index < 0 || GrowthMaxDepth() <= 0 ||
      tree->leaf_depth(larger_leaf_index) < GrowthMaxDepth(),
    quant,
    /*synchronize=*/true);
  global_timer.Stop("CUDASingleGPUTreeLearner::FindBestSplitsForLeaf");
}

void CUDASingleGPUTreeLearner::VectorLevelPlaneFanOut(
    const std::vector<HybridAppliedSplit>& applied) {
  const int num_pairs = static_cast<int>(applied.size());
  if (num_pairs <= 0) {
    return;
  }
  // Ensure hist_stream() waits for any in-flight partition apply kernels before reading
  // primary split structs written on partition streams (e.g. if split_counts_early is enabled).
  WaitForInFlightApply();
  host_vec_fanout_infos_.resize(static_cast<size_t>(num_pairs));
  host_vec_fanout_left_leaves_.resize(static_cast<size_t>(num_pairs));
  for (int k = 0; k < num_pairs; ++k) {
    // the fan-out kernel addresses the pair's two primary slots as
    // hybrid_pair_slots_[2k, 2k + 1], the layout ApplyLevelBatched assigns
    CHECK_EQ(applied[k].smaller_slot, hybrid_pair_slots_.RawData() + 2 * k);
    host_vec_fanout_infos_[k] =
      cuda_best_split_finder_->leaf_best_split_info_ptr(applied[k].left);
    host_vec_fanout_left_leaves_[k] = applied[k].left;
  }
  if (cuda_vec_fanout_infos_.Size() < static_cast<size_t>(num_pairs)) {
    const size_t capacity = static_cast<size_t>(
      std::max(num_pairs, config_->num_leaves / 2 + 2));
    cuda_vec_fanout_infos_.Resize(capacity);
    cuda_vec_fanout_left_leaves_.Resize(capacity);
  }
  const cudaStream_t stream = cuda_histogram_constructor_->hist_stream();
  CopyFromHostToCUDADeviceAsync<const CUDASplitInfo*>(cuda_vec_fanout_infos_.RawData(),
    host_vec_fanout_infos_.data(), static_cast<size_t>(num_pairs), stream, __FILE__, __LINE__);
  CopyFromHostToCUDADeviceAsync<int>(cuda_vec_fanout_left_leaves_.RawData(),
    host_vec_fanout_left_leaves_.data(), static_cast<size_t>(num_pairs), stream, __FILE__, __LINE__);
  LaunchVectorLevelPlaneFanOutKernel(num_pairs);
}

void CUDASingleGPUTreeLearner::EnqueueLevelHistogramsAndFindVector(
    const int num_pairs,
    const data_size_t max_num_data_in_smaller_leaf,
    const bool any_bit_change_copy,
    CUDALeafSplitsStruct* plane_slab) {
  const int num_targets = vec_num_targets_;
  auto upload_plane_descs = [&]() {
    const size_t total_descs = static_cast<size_t>(num_targets) * static_cast<size_t>(num_pairs);
    host_vec_plane_pair_descs_.resize(total_descs);
    for (int t = 0; t < num_targets; ++t) {
      CUDAHybridPairDescriptor* dst = host_vec_plane_pair_descs_.data() + static_cast<size_t>(t) * num_pairs;
      for (int i = 0; i < num_pairs; ++i) {
        CUDAHybridPairDescriptor d = host_hybrid_pair_descs_[i];
        d.smaller_struct = plane_slab + static_cast<size_t>(2 * i) * num_targets + t;
        d.larger_struct = plane_slab + (static_cast<size_t>(2 * i) + 1) * num_targets + t;
        dst[i] = d;
      }
    }
    if (cuda_vec_plane_pair_descs_.Size() < total_descs) {
      const size_t cap_pairs = static_cast<size_t>(std::max(num_pairs, config_->num_leaves / 2 + 2));
      cuda_vec_plane_pair_descs_.Resize(cap_pairs * static_cast<size_t>(num_targets));
    }
    CopyFromHostToCUDADeviceAsync<CUDAHybridPairDescriptor>(
      cuda_vec_plane_pair_descs_.RawData(), host_vec_plane_pair_descs_.data(),
      total_descs, cuda_histogram_constructor_->hist_stream(), __FILE__, __LINE__);
  };
  if (config_->use_quantized_grad) {
    upload_plane_descs();
    for (int t = 0; t < num_targets; ++t) {
      const size_t offset = static_cast<size_t>(t) * static_cast<size_t>(num_pairs);
      const CUDAHybridPairDescriptor* dev_descs = cuda_vec_plane_pair_descs_.RawDataReadOnly() + offset;
      cuda_histogram_constructor_->SelectGradientPlane(
        reinterpret_cast<const score_t*>(
          cuda_gradient_discretizer_->discretized_gradients_and_hessians(t)),
        nullptr, /*grad_only=*/t > 0);
      cuda_histogram_constructor_->SetLevelHostPairDescs(
        nccl_communicator_ == nullptr ? (host_vec_plane_pair_descs_.data() + offset) : nullptr, num_pairs);
      cuda_histogram_constructor_->ConstructHistogramsForLevel(
        dev_descs,
        num_pairs,
        max_num_data_in_smaller_leaf,
        any_bit_change_copy,
        /*level_smaller_num_data=*/nullptr,
        /*defer_subtract=*/nccl_communicator_ != nullptr);
      cuda_histogram_constructor_->SetLevelHostPairDescs(nullptr, 0);
      if (nccl_communicator_ != nullptr) {
        NCCLReduceLevelHistograms(num_pairs, dev_descs, /*wait_construct_event=*/true);
        cuda_histogram_constructor_->SubtractHistogramsForLevel(
          dev_descs, num_pairs, any_bit_change_copy);
      }
    }
  } else if (nccl_communicator_ != nullptr) {
    upload_plane_descs();
    int launched = 0;
    for (int i = 0; i < num_pairs; ++i) {
      const CUDAHybridPairDescriptor& desc = host_hybrid_pair_descs_[i];
      if (desc.construct_valid == 0) {
        continue;
      }
      const data_size_t local_smaller = leaf_num_data_[desc.smaller_leaf_index];
      const data_size_t local_larger = desc.larger_leaf_index < 0 ? 0 : leaf_num_data_[desc.larger_leaf_index];
      const double sum_hessians_in_smaller_leaf = leaf_sum_hessians_[desc.smaller_leaf_index];
      const double sum_hessians_in_larger_leaf = desc.larger_leaf_index < 0 ?
        0.0 : leaf_sum_hessians_[desc.larger_leaf_index];
      CUDALeafSplitsStruct* smaller_planes = plane_slab + static_cast<size_t>(2 * i) * num_targets;
      CUDALeafSplitsStruct* larger_planes = plane_slab + (static_cast<size_t>(2 * i) + 1) * num_targets;
      for (int t = 0; t < num_targets; ++t) {
        ++launched;
        cuda_histogram_constructor_->SelectGradientPlane(
          gradients_ + static_cast<size_t>(t) * num_data_,
          VectorPlaneHessianPtr(t),
          /*grad_only=*/t > 0);
        cuda_histogram_constructor_->ConstructHistogramForLeaf(
          smaller_planes + t, larger_planes + t,
          desc.num_data_in_smaller_leaf, desc.num_data_in_larger_leaf,
          local_smaller, local_larger,
          sum_hessians_in_smaller_leaf, sum_hessians_in_larger_leaf,
          desc.smaller_num_bits);
      }
    }
    if (launched > 0) {
      CUDASUCCESS_OR_FATAL(cudaEventRecord(nccl_caller_ready_event_, cuda_histogram_constructor_->hist_stream()));
      CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(nccl_stream_, nccl_caller_ready_event_, 0));
      for (int t = 0; t < num_targets; ++t) {
        const size_t offset = static_cast<size_t>(t) * static_cast<size_t>(num_pairs);
        NCCLReduceLevelHistograms(num_pairs, cuda_vec_plane_pair_descs_.RawDataReadOnly() + offset,
                                  /*wait_construct_event=*/false);
      }
      for (int i = 0; i < num_pairs; ++i) {
        const CUDAHybridPairDescriptor& desc = host_hybrid_pair_descs_[i];
        if (desc.construct_valid == 0) {
          continue;
        }
        CUDALeafSplitsStruct* smaller_planes = plane_slab + static_cast<size_t>(2 * i) * num_targets;
        CUDALeafSplitsStruct* larger_planes = plane_slab + (static_cast<size_t>(2 * i) + 1) * num_targets;
        for (int t = 0; t < num_targets; ++t) {
          cuda_histogram_constructor_->SelectGradientPlane(
            gradients_ + static_cast<size_t>(t) * num_data_,
            VectorPlaneHessianPtr(t),
            /*grad_only=*/t > 0);
          cuda_histogram_constructor_->SubtractHistogramForLeaf(
            smaller_planes + t, larger_planes + t, /*use_quantized_grad=*/false,
            desc.parent_num_bits, desc.smaller_num_bits, desc.larger_num_bits);
        }
      }
    } else {
      cuda_histogram_constructor_->JoinPipelinesToPrimary(0);
    }
  } else if (cuda_histogram_constructor_->SupportsVectorBatchedLevel()) {
    bool any_valid = false;
    for (int i = 0; i < num_pairs; ++i) {
      if (host_hybrid_pair_descs_[i].construct_valid != 0) {
        any_valid = true;
        break;
      }
    }
    if (!any_valid) {
      cuda_histogram_constructor_->RecordSubtractDone();
    } else {
      upload_plane_descs();
      const data_size_t* root_used_indices =
          cuda_data_partition_->use_bagging() ? cuda_data_partition_->cuda_data_indices() : nullptr;
      cuda_histogram_constructor_->ConstructHistogramsForLevelVector(
          cuda_vec_plane_pair_descs_.RawDataReadOnly(),
          num_pairs, num_targets, max_num_data_in_smaller_leaf,
          gradients_, hessians_,
          root_used_indices, cuda_data_partition_->root_num_data());
    }
  } else {
    // Non-quantized single-GPU / feature-parallel fallback (sparse, large-bin, or low-SMEM GPUs):
    // keep all T planes of each pair back-to-back on the primary stream.
    int launched = 0;
    for (int i = 0; i < num_pairs; ++i) {
      const CUDAHybridPairDescriptor& desc = host_hybrid_pair_descs_[i];
      if (desc.construct_valid == 0) {
        continue;
      }
      const double sum_hessians_in_smaller_leaf =
        leaf_sum_hessians_[desc.smaller_leaf_index];
      const double sum_hessians_in_larger_leaf = desc.larger_leaf_index < 0 ?
        0.0 : leaf_sum_hessians_[desc.larger_leaf_index];
      CUDALeafSplitsStruct* smaller_planes =
        plane_slab + static_cast<size_t>(2 * i) * num_targets;
      CUDALeafSplitsStruct* larger_planes =
        plane_slab + (static_cast<size_t>(2 * i) + 1) * num_targets;
      for (int t = 0; t < num_targets; ++t) {
        ++launched;
        cuda_histogram_constructor_->SelectGradientPlane(
          gradients_ + static_cast<size_t>(t) * num_data_,
          VectorPlaneHessianPtr(t),
          /*grad_only=*/t > 0);
        cuda_histogram_constructor_->ConstructHistogramForLeaf(
          smaller_planes + t, larger_planes + t,
          desc.num_data_in_smaller_leaf, desc.num_data_in_larger_leaf,
          desc.num_data_in_smaller_leaf, desc.num_data_in_larger_leaf,
          sum_hessians_in_smaller_leaf, sum_hessians_in_larger_leaf,
          desc.smaller_num_bits);
        cuda_histogram_constructor_->SubtractHistogramForLeaf(
          smaller_planes + t, larger_planes + t, /*use_quantized_grad=*/false,
          desc.parent_num_bits, desc.smaller_num_bits, desc.larger_num_bits);
      }
    }
    if (launched == 0) {
      cuda_histogram_constructor_->JoinPipelinesToPrimary(0);
    }
  }
  CUDABestSplitFinder::VectorQuantArgs quant;
  if (config_->use_quantized_grad) {
    quant.grad_scales = cuda_gradient_discretizer_->grad_scale_ptr(0);
    quant.hess_scale = cuda_gradient_discretizer_->hess_scale_ptr();
    cuda_histogram_constructor_->SelectGradientPlane(
      reinterpret_cast<const score_t*>(
        cuda_gradient_discretizer_->discretized_gradients_and_hessians(0)),
      nullptr);
  } else {
    cuda_histogram_constructor_->SelectGradientPlane(gradients_, hessians_);
  }
  cuda_best_split_finder_->FindBestSplitsForLevelVector(
    cuda_hybrid_pair_descs_.RawData(), num_pairs, plane_slab, quant,
    /*gate_on_desc_counts=*/nccl_communicator_ != nullptr);
}

void CUDASingleGPUTreeLearner::WaitForInFlightApply() {
  if (!cuda_data_partition_->ApplyInFlight()) {
    return;
  }
  // cuda_plan key split_counts_early: the previous level's readback waited only for its aggregate kernel, so two
  // orderings its device synchronize gave are restored by events here. (1) The histogram stream (construct, fix,
  // subtract; the level's find and sync kernels wait on its subtract_done event) waits for the partition kernels
  // (apply_done_event, recorded after the level's last apply kernel). (2) The best-split finder's stream waits for the
  // previous level's tree record (tree_record_done_event_, recorded on the tree stream after its last SplitBatch /
  // SplitCategorical): the record reads the split leaves' cuda_leaf_best_split_info_ entries, which this level's
  // sync kernel overwrites for the same left-child leaf indices.
  CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(cuda_histogram_constructor_->hist_stream(),
                                           cuda_data_partition_->apply_done_event(), 0));
  CHECK(tree_record_done_event_ != nullptr);
  cuda_best_split_finder_->WaitOnCatSlabConsumers(nullptr, tree_record_done_event_);
  cuda_data_partition_->ClearApplyInFlight();
}

void CUDASingleGPUTreeLearner::RecordTreeRecordDone(const CUDATree* tree) {
  if (tree_record_done_event_ == nullptr) {
    CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&tree_record_done_event_, cudaEventDisableTiming));
  }
  CUDASUCCESS_OR_FATAL(cudaEventRecord(tree_record_done_event_, tree->tree_stream()));
}

void CUDASingleGPUTreeLearner::EnqueueLevelBestSplitSearch(const CUDATree* tree,
    const std::vector<HybridPendingPair>& pairs,
    CUDALeafSplitsStruct* vec_plane_slab) {
  CHECK(!whole_host_leaf_cache_stale_);
  const int num_pairs = static_cast<int>(pairs.size());
  if (num_pairs <= 0) {
    // nothing to search, but an in-flight apply is still consumed here (a non-final level always yields pairs today,
    // so this only keeps apply_in_flight_ from outliving the level if that changes)
    WaitForInFlightApply();
    return;
  }
  global_timer.Start("CUDASingleGPUTreeLearner::EnqueueLevelBestSplitSearch");
  host_hybrid_pair_descs_.resize(static_cast<size_t>(num_pairs));
  data_size_t max_local_num_data_in_smaller_leaf = 0;
  bool any_bit_change_copy = false;
  const bool skip_unsplittable = FalcataPlan::Get().skip_unsplittable && config_->forcedsplits_filename.empty() &&
    (forced_split_json_ == nullptr || forced_split_json_->is_null());
  for (int i = 0; i < num_pairs; ++i) {
    const HybridPendingPair& pair = pairs[i];
    CUDAHybridPairDescriptor& desc = host_hybrid_pair_descs_[i];
    desc.smaller_struct = pair.smaller_struct;
    desc.larger_struct = pair.larger_struct;
    desc.smaller_leaf_index = pair.smaller;
    desc.larger_leaf_index = pair.larger;
    // Under NCCL every rank must reach the SAME validity verdict, so these
    // gates read the global counts; the local ones would differ per rank and
    // desynchronise the collectives (that is how the classic path deadlocked).
    const data_size_t num_data_in_smaller_leaf = nccl_communicator_ != nullptr ?
        global_num_data_in_leaf_[pair.smaller] : leaf_num_data_[pair.smaller];
    const data_size_t num_data_in_larger_leaf = pair.larger < 0 ? 0 :
        (nccl_communicator_ != nullptr ? global_num_data_in_leaf_[pair.larger]
                                       : leaf_num_data_[pair.larger]);
    const double sum_hessians_in_smaller_leaf = leaf_sum_hessians_[pair.smaller];
    const double sum_hessians_in_larger_leaf = pair.larger < 0 ? 0.0 : leaf_sum_hessians_[pair.larger];
    desc.num_data_in_smaller_leaf = num_data_in_smaller_leaf;
    desc.num_data_in_larger_leaf = num_data_in_larger_leaf;
    if (nccl_communicator_ != nullptr && FalcataDebug().dump) {
      Log::Warning("[enq rank%d] pair s=%d l=%d desc_n=(%d,%d) local=(%d,%d) gN=%d",
                   nccl_gpu_rank_, pair.smaller, pair.larger,
                   num_data_in_smaller_leaf, num_data_in_larger_leaf,
                   leaf_num_data_[pair.smaller],
                   pair.larger < 0 ? 0 : leaf_num_data_[pair.larger],
                   global_num_data_);
    }
    // cuda_plan key skip_unsplittable: a leaf of n rows cannot be split when n + 2 + n / 2^20 < 2 * min_data_in_leaf:
    // both children need min_data_in_leaf rows, and a threshold's left and right counts sum to n (one is n minus the
    // other) or, rounded separately from hessian sums, to at most n + 1 plus the floating-point error of those sums
    // (the n / 2^20 margin covers fp32 gains). Such a leaf gets no split search and, when its partner is also
    // unsplittable, no histogram.
    const auto unsplittable_by_count = [&](const data_size_t n) {
      const int64_t n64 = static_cast<int64_t>(n);
      return skip_unsplittable && n64 + 2 + (n64 >> 20) < 2 * static_cast<int64_t>(config_->min_data_in_leaf);
    };
    const bool smaller_unsplittable = unsplittable_by_count(num_data_in_smaller_leaf);
    const bool larger_unsplittable = unsplittable_by_count(num_data_in_larger_leaf);
    // mirror of ConstructHistogramForLeaf's min_data/min_hessian early return
    desc.construct_valid =
      ((num_data_in_smaller_leaf <= config_->min_data_in_leaf || smaller_unsplittable ||
        sum_hessians_in_smaller_leaf <= config_->min_sum_hessian_in_leaf) &&
       (num_data_in_larger_leaf <= config_->min_data_in_leaf || larger_unsplittable ||
        sum_hessians_in_larger_leaf <= config_->min_sum_hessian_in_leaf)) ? 0 : 1;
    // mirror of CUDABestSplitFinder::FindBestSplitsForLeaf's leaf validity checks
    const bool smaller_below_max_depth =
      GrowthMaxDepth() <= 0 || GrowthLeafDepth(tree, pair.smaller) < GrowthMaxDepth();
    const bool larger_below_max_depth = pair.larger < 0 ||
      GrowthMaxDepth() <= 0 || GrowthLeafDepth(tree, pair.larger) < GrowthMaxDepth();
    desc.smaller_valid = (num_data_in_smaller_leaf > config_->min_data_in_leaf && !smaller_unsplittable &&
                          sum_hessians_in_smaller_leaf > config_->min_sum_hessian_in_leaf &&
                          smaller_below_max_depth) ? 1 : 0;
    desc.larger_valid = (pair.larger >= 0 &&
                         num_data_in_larger_leaf > config_->min_data_in_leaf && !larger_unsplittable &&
                         sum_hessians_in_larger_leaf > config_->min_sum_hessian_in_leaf &&
                         larger_below_max_depth) ? 1 : 0;
    if (config_->use_quantized_grad) {
      if (pair.larger >= 0) {
        // pair.parent == the split's left leaf == min(smaller, larger) unless
        // selective growth recycled the right-child index
        const int parent_leaf_index = pair.parent >= 0 ?
          pair.parent : std::min(pair.smaller, pair.larger);
        // Under NCCL the bit widths must come from the GLOBAL counts: they
        // select the all-reduce element type AND must guarantee the summed
        // (global) histogram fits the chosen width -- the local table would
        // pick 16-bit where the global sum needs 32 and differ per rank.
        if (nccl_communicator_ != nullptr) {
          desc.parent_num_bits = cuda_gradient_discretizer_->GetHistBitsInNode<true>(parent_leaf_index);
          desc.smaller_num_bits = cuda_gradient_discretizer_->GetHistBitsInLeaf<true>(pair.smaller);
          desc.larger_num_bits = cuda_gradient_discretizer_->GetHistBitsInLeaf<true>(pair.larger);
        } else {
          desc.parent_num_bits = cuda_gradient_discretizer_->GetHistBitsInNode<false>(parent_leaf_index);
          desc.smaller_num_bits = cuda_gradient_discretizer_->GetHistBitsInLeaf<false>(pair.smaller);
          desc.larger_num_bits = cuda_gradient_discretizer_->GetHistBitsInLeaf<false>(pair.larger);
        }
        if (desc.parent_num_bits > 16 && desc.larger_num_bits <= 16) {
          any_bit_change_copy = true;
        }
      } else {
        desc.parent_num_bits = nccl_communicator_ != nullptr ?
          cuda_gradient_discretizer_->GetHistBitsInLeaf<true>(0) :
          cuda_gradient_discretizer_->GetHistBitsInLeaf<false>(0);
        desc.smaller_num_bits = desc.parent_num_bits;
        desc.larger_num_bits = desc.parent_num_bits;
      }
    } else {
      desc.parent_num_bits = 0;
      desc.smaller_num_bits = 0;
      desc.larger_num_bits = 0;
    }
    const data_size_t local_num_data_in_smaller_leaf = leaf_num_data_[pair.smaller];
    if (local_num_data_in_smaller_leaf > max_local_num_data_in_smaller_leaf) {
      max_local_num_data_in_smaller_leaf = local_num_data_in_smaller_leaf;
    }
  }
  if (cuda_hybrid_pair_descs_.Size() < static_cast<size_t>(num_pairs)) {
    // preallocate for the deepest possible level so this resizes at most once
    cuda_hybrid_pair_descs_.Resize(static_cast<size_t>(
      std::max(num_pairs, config_->num_leaves / 2 + 2)));
  }
  // single async H2D per level on the histogram stream: ordered before the
  // construct kernel on the same stream, and before the find/sync kernels via
  // subtract_done_events_[0]. Reusing host_hybrid_pair_descs_ next level is
  // safe because it is a pageable std::vector: a pageable async H2D copies it
  // into the driver's staging before it returns. No full sync is needed for
  // that (under split_counts_early a non-final level's FinishSplitBatch waits
  // for the aggregate kernel only, with the partition still in flight); moving
  // this buffer to pinned memory would need an event wait before the rewrite.
  CopyFromHostToCUDADeviceAsync<CUDAHybridPairDescriptor>(
    cuda_hybrid_pair_descs_.RawData(), host_hybrid_pair_descs_.data(),
    static_cast<size_t>(num_pairs), cuda_histogram_constructor_->hist_stream(),
    __FILE__, __LINE__);
  if (bynode_level_masks_ && !device_bynode_active_) {
    // cuda_plan key level_bynode_masks: one mask row per leaf the level searches (the host-valid roles; the finder
    // returns before the mask for the others), in pair order, smaller role first
    level_search_leaves_.clear();
    for (const CUDAHybridPairDescriptor& desc : host_hybrid_pair_descs_) {
      if (desc.smaller_valid) {
        level_search_leaves_.push_back(desc.smaller_leaf_index);
      }
      if (desc.larger_valid) {
        level_search_leaves_.push_back(desc.larger_leaf_index);
      }
    }
    UploadLevelNodeMasks(level_search_leaves_);
  }
  // the previous level's partition and tree record, where its readback did not wait for them (split_counts_early);
  // after the descriptor upload above, which reads no partition output and so goes ahead of the wait
  WaitForInFlightApply();
  if (vec_num_targets_ > 1) {
    CHECK(vec_plane_slab != nullptr);
    if (config_->extra_trees || config_->cat_random_search > 0) {
      level_node_keys_.clear();
      for (const CUDAHybridPairDescriptor& desc : host_hybrid_pair_descs_) {
        level_node_keys_.push_back(bynode_node_key_[desc.smaller_leaf_index]);
        level_node_keys_.push_back(desc.larger_leaf_index < 0 ? 0 : bynode_node_key_[desc.larger_leaf_index]);
      }
      cuda_best_split_finder_->SetVectorLevelNodeKeys(level_node_keys_, cuda_histogram_constructor_->hist_stream());
    }
    EnqueueLevelHistogramsAndFindVector(num_pairs, max_local_num_data_in_smaller_leaf,
                                        any_bit_change_copy, vec_plane_slab);
    global_timer.Stop("CUDASingleGPUTreeLearner::EnqueueLevelBestSplitSearch");
    return;
  }
  // Multi-GPU defers the fix+subtract tail: the mfb fix writes
  // leaf_total - sum(other bins) with leaf-struct totals that are GLOBAL under
  // NCCL, and the subtract derives the larger child from the (global) parent,
  // so both must run on globally reduced smaller histograms. Order mirrors the
  // classic flow: construct -> reduce -> fix/subtract -> find.
  // the root level reuses the root histogram this tree's compact fill accumulated, if it did
  const bool use_fused_root = num_pairs == 1 && pairs[0].smaller == 0 && pairs[0].larger < 0 &&
    config_->use_quantized_grad &&
    !cuda_data_partition_->use_bagging() && leaf_num_data_[0] == num_data_ &&
    cuda_histogram_constructor_->ConsumeFusedRootHist(host_hybrid_pair_descs_[0].smaller_num_bits <= 16);
  // cuda_plan key pair_block_map: the host leaf counts are the device structs' (under NCCL the descriptors hold
  // global counts, so the constructor gets none). Construct grid geometry is sized to THIS rank's local smaller-leaf
  // rows (max_local_num_data_in_smaller_leaf) so 8-GPU root/host levels do not launch 8x excess blocks.
  cuda_histogram_constructor_->SetLevelHostPairDescs(
    nccl_communicator_ == nullptr ? host_hybrid_pair_descs_.data() : nullptr, num_pairs);
  cuda_histogram_constructor_->ConstructHistogramsForLevel(
    cuda_hybrid_pair_descs_.RawDataReadOnly(), num_pairs,
    max_local_num_data_in_smaller_leaf, any_bit_change_copy,
    /*level_smaller_num_data=*/nullptr,
    /*defer_subtract=*/nccl_communicator_ != nullptr,
    use_fused_root);
  cuda_histogram_constructor_->SetLevelHostPairDescs(nullptr, 0);
  if (nccl_communicator_ != nullptr) {
    // ONE collective for the level instead of one per split
    NCCLReduceLevelHistograms(num_pairs);
    cuda_histogram_constructor_->SubtractHistogramsForLevel(
      cuda_hybrid_pair_descs_.RawDataReadOnly(), num_pairs, any_bit_change_copy);
    if (FalcataDebug().dump) {
      // larger-side diagnostics: after the deferred subtract, each pair's
      // larger hist must total (parent - smaller) with GLOBAL sums
      SynchronizeCUDADevice(__FILE__, __LINE__);
      const bool hist_fp32 = cuda_histogram_constructor_->hist_fp32();
      std::vector<double> hist_host(hist_fp32 ? 0 : static_cast<size_t>(num_total_bin_) * 2);
      std::vector<float> hist_host32(hist_fp32 ? static_cast<size_t>(num_total_bin_) * 2 : 0);
      for (int i = 0; i < num_pairs; ++i) {
        const CUDAHybridPairDescriptor& d = host_hybrid_pair_descs_[i];
        if (d.larger_leaf_index < 0) continue;
        CUDALeafSplitsStruct s{};
        CopyFromCUDADeviceToHost<CUDALeafSplitsStruct>(&s, d.larger_struct, 1, __FILE__, __LINE__);
        double hess_total = 0.0;
        if (s.hist_in_leaf != nullptr) {
          if (hist_fp32) {
            CopyFromCUDADeviceToHost<float>(hist_host32.data(), reinterpret_cast<const float*>(s.hist_in_leaf),
                                            hist_host32.size(), __FILE__, __LINE__);
            for (int b = 0; b < num_total_bin_; ++b) hess_total += hist_host32[2 * b + 1];
          } else {
            CopyFromCUDADeviceToHost<double>(hist_host.data(), reinterpret_cast<const double*>(s.hist_in_leaf),
                                             hist_host.size(), __FILE__, __LINE__);
            for (int b = 0; b < num_total_bin_; ++b) hess_total += hist_host[2 * b + 1];
          }
        }
        Log::Warning("[nccl-lvl-L rank%d] pair%d Lleaf=%d desc_n=%d struct_n=%d struct_hess=%.2f hist_hess=%.2f valid=%d",
                     nccl_gpu_rank_, i, d.larger_leaf_index, d.num_data_in_larger_leaf,
                     s.num_data_in_leaf, s.sum_of_hessians, hess_total,
                     static_cast<int>(d.larger_valid));
      }
    }
  }
  cuda_best_split_finder_->WaitOnCatSlabConsumers(cat_consumed_default_event_, cat_consumed_tree_event_);
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  JoinDeviceBynode();  // cuda_plan key device_bynode_masks: the root's mask on selective device trees
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
  cuda_best_split_finder_->FindBestSplitsForLevel(
    cuda_hybrid_pair_descs_.RawDataReadOnly(), num_pairs,
    config_->use_quantized_grad ? cuda_gradient_discretizer_->grad_scale_ptr() : nullptr,
    config_->use_quantized_grad ? cuda_gradient_discretizer_->hess_scale_ptr() : nullptr,
    /*gate_on_desc_counts=*/nccl_communicator_ != nullptr);
  if (nccl_rs_active_this_tree_) {
    NCCLAllGatherLevelBestSplitsDevice(cuda_hybrid_pair_descs_.RawDataReadOnly(),
                                       /*dls=*/nullptr, num_pairs,
                                       cuda_best_split_finder_->find_stream());
  }
      if (FalcataDebug().dump) {
        SynchronizeCUDADevice(__FILE__, __LINE__);
        Log::Warning("[stage] find-sync clean");
      }
  global_timer.Stop("CUDASingleGPUTreeLearner::EnqueueLevelBestSplitSearch");
}

void CUDASingleGPUTreeLearner::EnqueueLevelBestSplitSearchSpeculative(const CUDATree* tree,
    const std::vector<HybridAppliedSplit>& applied, cudaEvent_t tree_record_done) {
  CHECK(!whole_host_leaf_cache_stale_);
  const int num_pairs = static_cast<int>(applied.size());
  if (num_pairs <= 0) {
    return;
  }
  global_timer.Start("CUDASingleGPUTreeLearner::EnqueueLevelBestSplitSearch");
  host_hybrid_pair_descs_.resize(static_cast<size_t>(num_pairs));
  // the level's exact smaller-child sizes are not host-known yet (the apply's
  // readback is deferred); bound the construct grid by the parents' sizes
  // (smaller child <= floor(parent / 2)) -- the kernel restores the exact row
  // grouping from the device-side actual sizes written by the apply kernels
  data_size_t max_smaller_leaf_bound = 0;
  for (int i = 0; i < num_pairs; ++i) {
    const HybridAppliedSplit& a = applied[i];
    CUDAHybridPairDescriptor& desc = host_hybrid_pair_descs_[i];
    desc.smaller_struct = a.smaller_slot;
    desc.larger_struct = a.larger_slot;
    // informational only: the batched kernels read the leaf indices from the
    // structs (the smaller/larger designation is decided on-device)
    desc.smaller_leaf_index = a.left;
    desc.larger_leaf_index = a.right;
    // derived on-device from the child structs
    desc.num_data_in_smaller_leaf = 0;
    desc.num_data_in_larger_leaf = 0;
    desc.construct_valid = 1;
    // both children of a split are siblings at the same (host-known) depth; the
    // min_data/min_hessian gates are evaluated on-device
    const uint8_t below_max_depth = (GrowthMaxDepth() <= 0 ||
      GrowthLeafDepth(tree, a.left) < GrowthMaxDepth()) ? 1 : 0;
    desc.smaller_valid = below_max_depth;
    desc.larger_valid = below_max_depth;
    // single-sync flow is non-quantized only
    desc.parent_num_bits = 0;
    desc.smaller_num_bits = 0;
    desc.larger_num_bits = 0;
    // leaf_num_data_[a.left] still holds the PARENT's size (its readback-based
    // update is deferred to the next level's combined readback)
    const data_size_t smaller_child_bound = leaf_num_data_[a.left] / 2;
    if (smaller_child_bound > max_smaller_leaf_bound) {
      max_smaller_leaf_bound = smaller_child_bound;
    }
  }
  if (cuda_hybrid_pair_descs_.Size() < static_cast<size_t>(num_pairs)) {
    cuda_hybrid_pair_descs_.Resize(static_cast<size_t>(
      std::max(num_pairs, config_->num_leaves / 2 + 2)));
  }
  CopyFromHostToCUDADeviceAsync<CUDAHybridPairDescriptor>(
    cuda_hybrid_pair_descs_.RawData(), host_hybrid_pair_descs_.data(),
    static_cast<size_t>(num_pairs), cuda_histogram_constructor_->hist_stream(),
    __FILE__, __LINE__);
  if (bynode_level_masks_) {
    // cuda_plan key level_bynode_masks: both children of every applied split (the smaller/larger roles are decided
    // on the device; the finder reads the row of the leaf index the apply wrote into the struct)
    level_search_leaves_.clear();
    for (int i = 0; i < num_pairs; ++i) {
      if (host_hybrid_pair_descs_[i].smaller_valid) {
        level_search_leaves_.push_back(applied[i].left);
        level_search_leaves_.push_back(applied[i].right);
      }
    }
    UploadLevelNodeMasks(level_search_leaves_);
  }
  // order the whole speculative search phase after this level's batched apply
  // kernels: they write the child structs (and the smaller-count array) the
  // construct/fix/subtract/find/sync kernels read. Everything enqueued before
  // the previous level's combined readback has already completed.
  CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(
    cuda_histogram_constructor_->hist_stream(),
    cuda_data_partition_->apply_done_event(), 0));
  cuda_histogram_constructor_->ConstructHistogramsForLevel(
    cuda_hybrid_pair_descs_.RawDataReadOnly(), num_pairs,
    max_smaller_leaf_bound, /*any_pair_needs_bit_change_copy=*/false,
    cuda_data_partition_->level_smaller_leaf_counts());
  cuda_best_split_finder_->WaitOnCatSlabConsumers(cat_consumed_default_event_, cat_consumed_tree_event_);
  // the level's tree record (SplitBatchKernel on the tree stream) reads cuda_leaf_best_split_info_[parent], and the
  // sync kernel FindBestSplitsForLevel launches on the finder's stream overwrites that entry for the left child (the
  // parent's index); the cat_consumed_* events above are re-recorded only on categorical levels, and no device
  // synchronize separates the two in this flow, so the finder's stream waits for the record here
  cuda_best_split_finder_->WaitOnCatSlabConsumers(nullptr, tree_record_done);
  cuda_best_split_finder_->FindBestSplitsForLevel(
    cuda_hybrid_pair_descs_.RawDataReadOnly(), num_pairs, nullptr, nullptr);
  global_timer.Stop("CUDASingleGPUTreeLearner::EnqueueLevelBestSplitSearch");
}

void CUDASingleGPUTreeLearner::CollectSplittableLeaves(const CUDATree* tree,
    std::vector<int>* splittable) {
  splittable->clear();
  for (int leaf = 0; leaf < tree->num_leaves(); ++leaf) {
    const CUDASplitInfo& info = host_leaf_best_splits_[leaf];
    if (info.is_valid) {
      // keep the host-side split arrays consistent with the device cache for
      // every candidate leaf: the leaf-wise tail may apply any of them later
      leaf_best_split_feature_[leaf] = info.inner_feature_index;
      leaf_best_split_threshold_[leaf] = info.threshold;
      leaf_best_split_default_left_[leaf] = static_cast<uint8_t>(info.default_left);
      splittable->push_back(leaf);
    }
  }
  const bool hybrid_debug = FalcataDebug().debug;
  if (hybrid_debug) {
    double max_gain = -1e300, min_gain = 1e300;
    for (const int leaf : *splittable) {
      max_gain = std::max(max_gain, host_leaf_best_splits_[leaf].gain);
      min_gain = std::min(min_gain, host_leaf_best_splits_[leaf].gain);
    }
    Log::Warning("[hybrid] leaves=%d splittable=%d gain=[%g, %g]",
                 tree->num_leaves(), static_cast<int>(splittable->size()), min_gain, max_gain);
  }
  if (FalcataDebug().dump) {
    for (int leaf = 0; leaf < tree->num_leaves(); ++leaf) {
      const CUDASplitInfo& info = host_leaf_best_splits_[leaf];
      Log::Warning("[leafcache rank%d] leaf=%d valid=%d gain=%.4f feat=%d thr=%u lc=%d rc=%d",
                   nccl_gpu_rank_, leaf, static_cast<int>(info.is_valid), info.gain,
                   info.inner_feature_index, info.threshold,
                   info.left_count, info.right_count);
    }
    // categorical candidate validation: every cached cat threshold must be a
    // REAL bin of its feature (inner bins live in [mfb_offset, num_bin));
    // dumps the first corruption the moment it enters the cache
    for (int leaf = 0; leaf < tree->num_leaves(); ++leaf) {
      const CUDASplitInfo& info = host_leaf_best_splits_[leaf];
      if (!info.is_valid || info.num_cat_threshold <= 0) continue;
      const int feat = info.inner_feature_index;
      if (feat < 0 || feat >= train_data_->num_features()) {
        Log::Warning("[catcheck] BAD-FEAT leaf=%d feat=%d nct=%d gain=%.4f",
                     leaf, feat, info.num_cat_threshold, info.gain);
        continue;
      }
      if (train_data_->FeatureBinMapper(feat)->bin_type() != BinType::CategoricalBin) {
        Log::Warning("[catcheck] NUMFEAT-WITH-CATCOUNT leaf=%d feat=%d nct=%d thr=%u gain=%.4f",
                     leaf, feat, info.num_cat_threshold, info.threshold, info.gain);
        continue;
      }
      const int nb = static_cast<int>(train_data_->FeatureBinMapper(feat)->num_bin());
      std::vector<uint32_t> bins;
      cuda_best_split_finder_->CopyLeafCatThresholdToHost(leaf, info.num_cat_threshold, &bins);
      for (int i = 0; i < info.num_cat_threshold; ++i) {
        if (static_cast<int>(bins[i]) >= nb) {
          Log::Warning("[catcheck] CORRUPT leaf=%d feat=%d nct=%d idx=%d bin=%u (num_bin=%d) gain=%.4f",
                       leaf, feat, info.num_cat_threshold, i, bins[i], nb, info.gain);
        }
      }
    }
  }
}

bool CUDASingleGPUTreeLearner::ArbitrateLevelBudget(const CUDATree* tree,
    std::vector<int>* splittable, bool* final_partial_level) {
  // batch the level whenever it fits in the leaf budget. If the finished tree
  // never exhausts num_leaves the result is exactly the leaf-wise tree (split
  // decisions are node-local). When the budget binds, the level is applied as
  // a final partial level if every child it creates sits at max_depth (below);
  // otherwise it defers to the leaf-wise tail. Depth-limited configs (the only
  // ones this loop grows without selective growth, HybridGrowthUsable) bind
  // only on such a level, so no leaf-wise tail split follows a level's
  // categorical record (CUDATree::SplitCategorical checks it).
  *final_partial_level = false;
  level_completes_tree_ = false;
  bool all_children_depth_capped = GrowthMaxDepth() > 0 && !splittable->empty();
  if (all_children_depth_capped) {
    for (const int leaf : *splittable) {
      if (tree->leaf_depth(leaf) + 1 < GrowthMaxDepth()) {
        all_children_depth_capped = false;
        break;
      }
    }
  }
  if (tree->num_leaves() + static_cast<int>(splittable->size()) <= config_->num_leaves) {
    // Budget does not bind. When every child this level creates sits at
    // max_depth the level is still FINAL: no child can become a candidate, so
    // flagging it skips a whole wasted next-level search AND lets the apply
    // write the leaf map inline (see ApplyLevelBatched).
    *final_partial_level = all_children_depth_capped;
    level_completes_tree_ = all_children_depth_capped;  // every candidate leaf is split (cuda_plan key skip_empty_tail)
    return true;
  }
  {
    // The budget binds. In general the leaf-wise tail must arbitrate between
    // this level's candidates and their future children, so defer to it. But
    // when every child this level could create would sit at max_depth, no
    // child can ever become a candidate itself (FindBestSplitsForLeaf marks
    // leaves at max_depth invalid) and splitting one frontier leaf leaves the
    // cached best splits of the other candidates untouched: the tail would
    // simply apply the top-(remaining budget) candidates in descending gain
    // order, one full search-partition-sync round trip per split. Reproduce
    // exactly that as one final batched partial level.
    const int remaining_budget = config_->num_leaves - tree->num_leaves();
    if (!all_children_depth_capped || remaining_budget <= 0) {
      return false;
    }
    // descending gain; ties go to the lower leaf index (splittable is leaf-
    // ascending and the sort is stable), matching FindBestFromAllSplitsKernel's
    // strict-greater selection. Applying in this order reassigns right-child
    // leaf indices exactly as the tail's sequential splits would.
    std::stable_sort(splittable->begin(), splittable->end(),
      [this](const int a, const int b) {
        return host_leaf_best_splits_[a].gain > host_leaf_best_splits_[b].gain;
      });
    splittable->resize(static_cast<size_t>(remaining_budget));
    *final_partial_level = true;
  }
  return true;
}

void CUDASingleGPUTreeLearner::ApplyLevelBatched(CUDATree* tree,
    const std::vector<int>& splittable, std::vector<HybridAppliedSplit>* applied,
    const bool final_level) {
  CHECK(!whole_host_leaf_cache_stale_);
  // one launch per kernel family for the whole level: batched tree-structure
  // update (CUDATree::SplitBatch) + batched partition (SplitLevelBatched);
  // right children take consecutive leaf indices exactly as the per-split
  // loop would assign them
  applied->clear();
  applied->reserve(splittable.size());
  const int base_num_leaves = tree->num_leaves();
  MaybeInjectTreeFailure(base_num_leaves);
  host_tree_batch_splits_.clear();
  host_apply_split_inputs_.clear();
  // cuda_plan key level_apply_first: without categorical splits or vector leaves the partition's apply goes out
  // before the tree's record (disjoint buffers, separate streams; see the key), and the record's entries (real
  // feature index and threshold, missing type: per-feature lookups only the record reads) are built after it
  bool apply_first = FalcataPlan::Get().level_apply_first && vec_num_targets_ <= 1;
  for (const int leaf : splittable) {
    if (host_leaf_best_splits_[leaf].num_cat_threshold > 0) {
      apply_first = false;
      break;
    }
  }
  // cuda_plan key final_map_only: a final level that completes the tree (the tail is known empty) with no reader of
  // its children's windows after it: the apply writes the map and leaves the windows unpartitioned (any reader
  // that turns up after all, e.g. an objective's leaf renewal, completes the partition first)
  const FalcataPlan& map_plan = FalcataPlan::Get();
  const bool map_only = final_level && level_completes_tree_ && map_plan.final_map_only && map_plan.skip_empty_tail &&
    !cuda_data_partition_->use_bagging() && !config_->linear_tree &&
    !(config_->use_quantized_grad && effective_quant_train_renew_leaf_) && nccl_communicator_ == nullptr &&
    fp_merge_state_ == nullptr && vec_num_targets_ <= 1 && !UseSelectiveGrowth();
  size_t slot_id = 0;
  for (const int leaf : splittable) {
    CUDALeafSplitsStruct* smaller_slot = hybrid_pair_slots_.RawData() + slot_id;
    CUDALeafSplitsStruct* larger_slot = hybrid_pair_slots_.RawData() + slot_id + 1;
    const int right_leaf_index = base_num_leaves + static_cast<int>(applied->size());
    const CUDASplitInfo* best_split_info = cuda_best_split_finder_->leaf_best_split_info_ptr(leaf);
    const int inner_feature_index = leaf_best_split_feature_[leaf];
    // The batched apply path does not go through ApplySplit(), so it marks the
    // feature itself -- otherwise CEGB would charge cegb_penalty_feature_coupled
    // again for a feature this tree already used. This is currently DEAD CODE:
    // CEGB forces use_hybrid_growth_ = false in Init(), so ApplyLevelBatched never
    // runs while CEGB is active. Kept as a defensive guard in case that gating is
    // ever relaxed. No-op unless CEGB is configured.
    cuda_best_split_finder_->MarkFeatureUsedInSplit(inner_feature_index);
    // Categorical splits: the entry's real_threshold is never read (SplitLevel
    // reads the rest of the entry but not the threshold), and RealThreshold()
    // would OOB-index the bin-upper-bound array with the categorical threshold
    // payload -- do not call it.
    const bool is_cat_split = host_leaf_best_splits_[leaf].num_cat_threshold > 0;
    if (!apply_first) {
      host_tree_batch_splits_.push_back({
        leaf,
        right_leaf_index,  // == tree num_leaves at the time of this split
        train_data_->RealFeatureIndex(inner_feature_index),
        is_cat_split ? 0.0 :
          train_data_->RealThreshold(inner_feature_index, leaf_best_split_threshold_[leaf]),
        static_cast<int>(train_data_->FeatureBinMapper(inner_feature_index)->missing_type()),
        best_split_info});
    }
    host_apply_split_inputs_.push_back({
      best_split_info,
      leaf,
      right_leaf_index,
      inner_feature_index,
      leaf_best_split_threshold_[leaf],
      leaf_best_split_default_left_[leaf],
      host_leaf_best_splits_[leaf].num_cat_threshold,
      leaf_num_data_[leaf],
      leaf_data_start_[leaf],
      smaller_slot,
      larger_slot});
    applied->push_back({leaf, right_leaf_index, smaller_slot, larger_slot});
    slot_id += 2;
    DebugPrintBynodeSplit(leaf, inner_feature_index);
    BynodeKeySplit(leaf, right_leaf_index);
  }
  // ZeroHistForLeaf is a no-op (BeforeTrain zeroes the full histogram
  // buffer), so the batched path skips the per-split calls entirely.
  //
  // Tree recording: one SplitBatch launch for a level of numerical splits;
  // a level with categorical splits records them with SplitLevel (the
  // numerical ones by SplitBatchKernel, the categorical ones by one kernel at
  // device-summed bitset offsets), right children numbered consecutively in
  // level order either way. The data partition applies EVERYTHING through the
  // batched arena path below.
  const bool write_leaf_map = final_level && !seq_eval_score_active_;
  if (apply_first) {
    cuda_data_partition_->SplitLevelBatched(host_apply_split_inputs_, write_leaf_map, map_only, final_level);
    // the tree record's entries, in level order with the values the loop above would have given them (no split of
    // this level is categorical)
    for (const CUDAHybridApplySplitInput& in : host_apply_split_inputs_) {
      host_tree_batch_splits_.push_back({
        in.left_leaf_index,
        in.right_leaf_index,
        train_data_->RealFeatureIndex(in.split_feature),
        train_data_->RealThreshold(in.split_feature, in.split_threshold),
        static_cast<int>(train_data_->FeatureBinMapper(in.split_feature)->missing_type()),
        in.best_split_info});
    }
  }
  {
    // Level-batched categorical bitset construction: build every categorical
    // split's bitsets + lengths with ONE kernel, then record the level with
    // SplitLevel, which reads the lengths on the device (the per-split
    // construction did ~6 launches and 2 blocking readbacks per categorical
    // split -- hundreds per deep tree).
    host_batch_cat_infos_.clear();
    host_batch_cat_feats_.clear();
    for (size_t k = 0; k < host_apply_split_inputs_.size(); ++k) {
      const CUDAHybridApplySplitInput& in = host_apply_split_inputs_[k];
      if (in.num_cat_threshold > 0) {
        host_batch_cat_infos_.push_back(in.best_split_info);
        host_batch_cat_feats_.push_back(in.split_feature);
      }
    }
    const int num_cat_splits = static_cast<int>(host_batch_cat_infos_.size());
    if (num_cat_splits > 0) {
      const size_t needed_real = static_cast<size_t>(num_cat_splits) * batch_cat_bitset_stride_;
      const size_t needed_inner = static_cast<size_t>(num_cat_splits) * batch_cat_bitset_inner_stride_;
      const size_t needed_lens = 2 * static_cast<size_t>(num_cat_splits);
      const cudaStream_t exec_stream = multiclass_exec_stream();
      if (cuda_batch_cat_bitset_.Size() < needed_real || cuda_batch_cat_bitset_inner_.Size() < needed_inner ||
          cuda_batch_cat_infos_.Size() < static_cast<size_t>(num_cat_splits) ||
          cuda_batch_cat_feats_.Size() < static_cast<size_t>(num_cat_splits) ||
          cuda_batch_cat_lens_.Size() < needed_lens) {
        if (exec_stream != nullptr) {
          SynchronizeCUDAStream(exec_stream, __FILE__, __LINE__);
        }
        if (cuda_batch_cat_bitset_.Size() < needed_real) {
          cuda_batch_cat_bitset_.Resize(needed_real);
        }
        if (cuda_batch_cat_bitset_inner_.Size() < needed_inner) {
          cuda_batch_cat_bitset_inner_.Resize(needed_inner);
        }
        if (cuda_batch_cat_infos_.Size() < static_cast<size_t>(num_cat_splits)) {
          cuda_batch_cat_infos_.Resize(num_cat_splits);
        }
        if (cuda_batch_cat_feats_.Size() < static_cast<size_t>(num_cat_splits)) {
          cuda_batch_cat_feats_.Resize(num_cat_splits);
        }
        if (cuda_batch_cat_lens_.Size() < needed_lens) {
          cuda_batch_cat_lens_.Resize(needed_lens);
        }
      }
      if (exec_stream != nullptr) {
        CopyFromHostToCUDADeviceAsync<const CUDASplitInfo*>(cuda_batch_cat_infos_.RawData(),
          host_batch_cat_infos_.data(), num_cat_splits, exec_stream, __FILE__, __LINE__);
        CopyFromHostToCUDADeviceAsync<int>(cuda_batch_cat_feats_.RawData(),
          host_batch_cat_feats_.data(), num_cat_splits, exec_stream, __FILE__, __LINE__);
      } else {
        CopyFromHostToCUDADevice<const CUDASplitInfo*>(cuda_batch_cat_infos_.RawData(),
          host_batch_cat_infos_.data(), num_cat_splits, __FILE__, __LINE__);
        CopyFromHostToCUDADevice<int>(cuda_batch_cat_feats_.RawData(),
          host_batch_cat_feats_.data(), num_cat_splits, __FILE__, __LINE__);
      }
      if (FalcataDebug().dump) {
        // second checkpoint: validate the exact entries the bitset kernel is
        // about to consume (the sync-time check passed; a diff here pins the
        // corruption to the window between sync readback and apply)
        for (int c = 0; c < num_cat_splits; ++c) {
          // host_batch_cat_infos_ holds leaf_best_split_info_ptr(leaf); find leaf
          for (size_t k2 = 0; k2 < host_apply_split_inputs_.size(); ++k2) {
            const CUDAHybridApplySplitInput& in2 = host_apply_split_inputs_[k2];
            if (in2.best_split_info != host_batch_cat_infos_[c]) continue;
            const int leaf2 = in2.left_leaf_index;
            const int feat2 = in2.split_feature;
            const int nct2 = in2.num_cat_threshold;
            const bool is_cat2 = train_data_->FeatureBinMapper(feat2)->bin_type() == BinType::CategoricalBin;
            const int nb2 = static_cast<int>(train_data_->FeatureBinMapper(feat2)->num_bin());
            std::vector<uint32_t> bins2;
            if (nct2 > 0) {
              cuda_best_split_finder_->CopyLeafCatThresholdToHost(leaf2, nct2, &bins2);
            }
            uint32_t mx = 0;
            for (int i2 = 0; i2 < nct2; ++i2) mx = std::max(mx, bins2[i2]);
            // pointer-integrity probe: the cache entry's device cat_threshold
            // must aim at ITS per-leaf slab; anything else means a raw struct
            // copy clobbered it and the bitset kernel reads foreign memory
            // raw byte read: a real host CUDASplitInfo would run its dtor on
            // the DEVICE pointers it copies
            alignas(alignof(CUDASplitInfo)) unsigned char probe_bytes[sizeof(CUDASplitInfo)];
            CopyFromCUDADeviceToHost<unsigned char>(probe_bytes,
                reinterpret_cast<const unsigned char*>(in2.best_split_info),
                sizeof(CUDASplitInfo), __FILE__, __LINE__);
            const CUDASplitInfo& probe = *reinterpret_cast<const CUDASplitInfo*>(probe_bytes);
            const uint32_t* expect = cuda_best_split_finder_->ExpectedLeafCatThresholdPtr(leaf2);
            const int* expect_real = cuda_best_split_finder_->ExpectedLeafCatThresholdRealPtr(leaf2);
            if (probe.cat_threshold_real != expect_real) {
              Log::Warning("[applycheck] c=%d leaf=%d REAL-PTR-CLOBBERED real=%p expect=%p",
                           c, leaf2, static_cast<const void*>(probe.cat_threshold_real),
                           static_cast<const void*>(expect_real));
            }
            Log::Warning("[applycheck] c=%d leaf=%d feat=%d cat=%d nct=%d dev_nct=%d dev_feat=%d maxbin=%u num_bin=%d ptr=%p expect=%p%s%s%s",
                         c, leaf2, feat2, static_cast<int>(is_cat2), nct2,
                         probe.num_cat_threshold, probe.inner_feature_index, mx, nb2,
                         static_cast<const void*>(probe.cat_threshold),
                         static_cast<const void*>(expect),
                         probe.cat_threshold != expect ? " <-- PTR-CLOBBERED" : "",
                         probe.num_cat_threshold != nct2 ? " <-- NCT-MISMATCH" : "",
                         (!is_cat2 || static_cast<int>(mx) >= nb2) ? " <-- CORRUPT" : "");
          }
        }
      }
      LaunchBatchConstructCatBitsetsKernel(num_cat_splits);
      if (FalcataDebug().dump) {
        // surface the bitset kernel's own fault AT ITS LEVEL instead of one
        // level later through the sticky-error fog
        SynchronizeCUDADevice(__FILE__, __LINE__);
        Log::Warning("[applycheck] bitset kernel of this level completed clean");
      }
      if (cat_consumed_default_event_ == nullptr) {
        CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&cat_consumed_default_event_, cudaEventDisableTiming));
        CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&cat_consumed_tree_event_, cudaEventDisableTiming));
      }
      // the bitset kernel has consumed every candidate's per-leaf thresholds once this event completes
      CUDASUCCESS_OR_FATAL(cudaEventRecord(cat_consumed_default_event_, exec_stream));
    }
    if (num_cat_splits > 0) {
      // ensure the tree stream observes the bitset slab written by BatchConstructCatBitsetsKernel
      if (tree->tree_stream() != multiclass_exec_stream() && cat_consumed_default_event_ != nullptr) {
        CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(tree->tree_stream(), cat_consumed_default_event_, 0));
      }
      host_level_is_cat_.resize(host_tree_batch_splits_.size());
      for (size_t k = 0; k < host_tree_batch_splits_.size(); ++k) {
        host_level_is_cat_[k] = host_apply_split_inputs_[k].num_cat_threshold > 0 ? 1 : 0;
      }
      CUDATreeCatLevel cat_level;
      cat_level.bitset_slab = cuda_batch_cat_bitset_.RawDataReadOnly();
      cat_level.bitset_stride = batch_cat_bitset_stride_;
      cat_level.bitset_inner_slab = cuda_batch_cat_bitset_inner_.RawDataReadOnly();
      cat_level.bitset_inner_stride = batch_cat_bitset_inner_stride_;
      cat_level.lens = cuda_batch_cat_lens_.RawDataReadOnly();
      tree->SplitLevel(host_tree_batch_splits_, host_level_is_cat_, cat_level);
    } else {
      tree->SplitBatch(host_tree_batch_splits_);
    }
    if (vec_num_targets_ > 1 && !vec_needs_full_refit_) {
      // the split kernels wrote the target-0 (mirror) outputs; record every target's child outputs from the winning
      // splits' vector payloads (the batch descriptors in their launch order: one entry per split of the level)
      tree->SetVectorLeafValuesFromSplitBatch(static_cast<int>(host_tree_batch_splits_.size()));
    }
    if (num_cat_splits > 0 && cat_consumed_tree_event_ != nullptr) {
      // the categorical record (tree stream) also reads the split leaves'
      // best-split entries
      CUDASUCCESS_OR_FATAL(cudaEventRecord(cat_consumed_tree_event_, tree->tree_stream()));
    }
      if (FalcataDebug().dump) {
        SynchronizeCUDADevice(__FILE__, __LINE__);
        Log::Warning("[stage] tree-record clean");
      }
  }
  if (!apply_first) {
    cuda_data_partition_->SplitLevelBatched(host_apply_split_inputs_, write_leaf_map, map_only, final_level);
  }
      if (FalcataDebug().dump) {
        SynchronizeCUDADevice(__FILE__, __LINE__);
        Log::Warning("[stage] partition-apply clean");
      }

  if (final_level) {
    // this level's children are never searched (the level is known final), so
    // their device leaf-cache slots still hold stale entries from earlier
    // occupants of the same indices; invalidate them so the leaf-wise tail's
    // FindBestFromAllSplits cannot resurrect a stale candidate
    std::vector<int> children;
    children.reserve(2 * host_apply_split_inputs_.size());
    for (const CUDAHybridApplySplitInput& in : host_apply_split_inputs_) {
      children.push_back(in.left_leaf_index);
      children.push_back(in.right_leaf_index);
    }
    cuda_best_split_finder_->InvalidateLeafCandidates(children);
    // the final level's split-inner wrote the map for every row it moved;
    // the tree-end materialize only needs the leaves NOT split at this level
    if (!seq_eval_score_active_) {
      hybrid_map_final_written_ = true;
      hybrid_map_residual_leaves_.clear();
      std::vector<bool> covered(tree->num_leaves(), false);
      for (const CUDAHybridApplySplitInput& in : host_apply_split_inputs_) {
        covered[in.left_leaf_index] = true;
        covered[in.right_leaf_index] = true;
      }
      for (int leaf = 0; leaf < tree->num_leaves(); ++leaf) {
        if (!covered[leaf]) {
          hybrid_map_residual_leaves_.push_back(leaf);
        }
      }
      // cuda_plan key early_leaf_map: the residual leaves' windows (in the main index array the apply kernels above
      // finalize, ordered before this default-stream launch) and their leaf indices are final now, and nothing up
      // to the tree end writes the map or those windows, so the map pass goes out here and runs while the host
      // reads the level back and finalizes the tree, instead of after those readbacks
      hybrid_map_early_written_ = false;
      hybrid_map_early_pending_ = false;
      if (FalcataPlan::Get().early_leaf_map && AsyncTreeStart()) {
        if (FalcataPlan::Get().final_readback_first) {
          // cuda_plan key final_readback_first: launched at the tree end right after the tree's device copy
          // (FlushEarlyLeafMap): here it would sit ahead of this level's split batch readback and the tree-end
          // readbacks on the default stream, each of which would wait for it
          hybrid_map_early_pending_ = true;
        } else {
          cuda_data_partition_->MaterializeHybridLeafMapSubset(hybrid_map_residual_leaves_);
          hybrid_map_early_written_ = true;
          hybrid_map_early_num_leaves_ = tree->num_leaves();
        }
      }
    }
    if (FalcataPlan::Get().tree_end_prealloc && vec_num_targets_ <= 1) {
      // cuda_plan key tree_end_prealloc: the tree's leaf count after its final level; the allocation runs while
      // the GPU applies the level
      tree->PrepareRetainedLeafValues(tree->num_leaves());
    }
  }
}

void CUDASingleGPUTreeLearner::PrefetchTreeReadback(const CUDATree* tree) {
  // cuda_plan key final_readback_first: after a final level that completes the tree (every candidate split, the
  // leaf budget not binding, every child at max_depth; skip_empty_tail then runs no leaf-wise tail), nothing writes
  // the tree's arrays or the partition's leaf counts before the tree end reads them back (Train's early_to_host),
  // so those two copy kernels go out here, behind the level's apply and tree record and ahead of the level's own
  // split batch readback, whose default-stream synchronize then covers all three: one host round trip, not two
  prefetched_tree_num_leaves_ = 0;
  prefetched_tree_counts_ = false;
  if (!FalcataPlan::Get().final_readback_first || !FalcataPlan::Get().skip_empty_tail || !level_completes_tree_ ||
      !AsyncTreeStart() || (config_->use_quantized_grad && effective_quant_train_renew_leaf_) ||
      config_->linear_tree || tree->num_leaves() <= 0) {
    return;
  }
  const size_t slab_bytes = CUDATree::PooledDeviceBufferSize(config_->num_leaves);
  const size_t counts_offset = (slab_bytes + 255) / 256 * 256;
  const size_t count_bytes = static_cast<size_t>(tree->num_leaves()) * sizeof(data_size_t);
  const cudaStream_t exec_stream = multiclass_exec_stream();
  if (!EnsureReadbackStaging(counts_offset + count_bytes) ||
      !tree->LaunchSlabReadback(readback_staging_device_, readback_staging_bytes_, exec_stream)) {
    return;
  }
  prefetched_tree_num_leaves_ = tree->num_leaves();
  if (nccl_communicator_ == nullptr) {
    LaunchCopyToMappedHost(static_cast<uint8_t*>(readback_staging_device_) + counts_offset,
                           cuda_data_partition_->cuda_leaf_num_data(), count_bytes, __FILE__, __LINE__, exec_stream);
    prefetched_tree_counts_ = true;
  }
}

void CUDASingleGPUTreeLearner::FlushEarlyLeafMap(const CUDATree* tree) {
  // cuda_plan key final_readback_first: called at the tree end, after its last split, between the tree's device
  // copy and the host-side finish of ToHost: the residual leaves' windows and leaf indices are final (a leaf-wise
  // tail split since the final level updated them on the device, as the tree-end pass reads them), and the pass
  // reads none of the tree's arrays, so it writes what the tree-end pass would write while the host finishes
  if (!hybrid_map_early_pending_) {
    return;
  }
  hybrid_map_early_pending_ = false;
  cuda_data_partition_->MaterializeHybridLeafMapSubset(hybrid_map_residual_leaves_);
  hybrid_map_early_written_ = true;
  hybrid_map_early_num_leaves_ = tree->num_leaves();
}

void CUDASingleGPUTreeLearner::FinishLevelBookkeeping(
    const std::vector<HybridAppliedSplit>& applied,
    const std::vector<int>& batch_info,
    std::vector<HybridPendingPair>* next_pairs,
    int* num_splits) {
  CHECK_GE(batch_info.size(), 18 * applied.size());
  FinishLevelBookkeeping(applied, batch_info.data(), next_pairs, num_splits);
}

void CUDASingleGPUTreeLearner::SyncNCCLGlobalLeafCounts(const std::vector<data_size_t>& local_counts,
                                                        std::vector<data_size_t>* global_counts) {
  const size_t n = local_counts.size();
  global_counts->resize(n);
  if (n == 0) {
    return;
  }
  if (nccl_communicator_ == nullptr) {
    *global_counts = local_counts;
    return;
  }
  if (cuda_nccl_leaf_counts_buf_.Size() < n) {
    cuda_nccl_leaf_counts_buf_.ResizeDiscard(n);
  }
  // Order H2D -> NCCLAllReduce -> D2H strictly on nccl_stream_ so the non-blocking
  // NCCL stream can never race a pageable host copy on stream 0.
  CopyFromHostToCUDADeviceAsync<data_size_t>(cuda_nccl_leaf_counts_buf_.RawData(), local_counts.data(), n,
                                             nccl_stream_, __FILE__, __LINE__);
  NCCLAllReduce<data_size_t>(cuda_nccl_leaf_counts_buf_.RawDataReadOnly(),
                             cuda_nccl_leaf_counts_buf_.RawData(),
                             n, ncclInt32, ncclSum, nccl_communicator_, nccl_stream_);
  RecordNCCLTraffic(&nccl_meta_bytes_sent_, static_cast<uint64_t>(n) * sizeof(data_size_t), /*is_allreduce=*/true);
  CopyFromCUDADeviceToHostAsync<data_size_t>(global_counts->data(), cuda_nccl_leaf_counts_buf_.RawDataReadOnly(), n,
                                             nccl_stream_, __FILE__, __LINE__);
  SynchronizeCUDAStream(nccl_stream_, __FILE__, __LINE__);
}

void CUDASingleGPUTreeLearner::FinishLevelBookkeeping(
    const std::vector<HybridAppliedSplit>& applied,
    const int* batch_info,
    std::vector<HybridPendingPair>* next_pairs,
    int* num_splits,
    const data_size_t* precomputed_global_counts) {
  CHECK(!whole_host_leaf_cache_stale_);
  std::vector<data_size_t> exact_global_counts;
  const data_size_t* global_counts_ptr = precomputed_global_counts;
  if (nccl_communicator_ != nullptr && !applied.empty() && global_counts_ptr == nullptr) {
    std::vector<data_size_t> local_counts(2 * applied.size());
    for (size_t k = 0; k < applied.size(); ++k) {
      const int* info = batch_info + 18 * k;
      local_counts[2 * k] = info[1];
      local_counts[2 * k + 1] = info[4];
    }
    SyncNCCLGlobalLeafCounts(local_counts, &exact_global_counts);
    global_counts_ptr = exact_global_counts.data();
  }
  for (size_t k = 0; k < applied.size(); ++k) {
    const HybridAppliedSplit& a = applied[k];
    const int* info = batch_info + 18 * k;
    const double* dinfo = reinterpret_cast<const double*>(info + 8);
    leaf_num_data_[a.left] = info[1];
    leaf_data_start_[a.left] = info[2];
    leaf_num_data_[a.right] = info[4];
    leaf_data_start_[a.right] = info[5];
    leaf_sum_hessians_[a.left] = dinfo[0];
    leaf_sum_hessians_[a.right] = dinfo[1];
    leaf_sum_gradients_[a.left] = dinfo[2];
    leaf_sum_gradients_[a.right] = dinfo[3];
    // Under NCCL, smaller/larger must match the device kernel's cuda_hist_pool
    // assignment (which compared best_split_info->left_count vs right_count,
    // slots 16/17), while global_num_data_in_leaf_ uses the exact all-reduced
    // partitioned row counts so min_data_in_leaf and quantized bit widths stay
    // exact even for non-constant-Hessian objectives (e.g. survival_cox) and bagging.
    int smaller, larger;
    if (nccl_communicator_ != nullptr) {
      global_num_data_in_leaf_[a.left] = global_counts_ptr[2 * k];
      global_num_data_in_leaf_[a.right] = global_counts_ptr[2 * k + 1];
      smaller = info[16] < info[17] ? a.left : a.right;
      larger = smaller == a.left ? a.right : a.left;
      if (FalcataDebug().dump) {
        Log::Warning("[bookkeep rank%d] L=%d R=%d local(%d,%d) global(%d,%d) est(%d,%d)",
                     nccl_gpu_rank_, a.left, a.right,
                     leaf_num_data_[a.left], leaf_num_data_[a.right],
                     global_num_data_in_leaf_[a.left], global_num_data_in_leaf_[a.right],
                     info[16], info[17]);
      }
    } else {
      smaller = leaf_num_data_[a.left] < leaf_num_data_[a.right] ? a.left : a.right;
      larger = smaller == a.left ? a.right : a.left;
    }
    if (config_->use_quantized_grad) {
      cuda_gradient_discretizer_->SetNumBitsInHistogramBin<false>(
        a.left, a.right, leaf_num_data_[a.left], leaf_num_data_[a.right]);
      const int8_t sb = cuda_gradient_discretizer_->GetHistBitsInLeaf<false>(smaller);
      const int8_t lb = cuda_gradient_discretizer_->GetHistBitsInLeaf<false>(larger);
      if (lb < sb) {
        cuda_gradient_discretizer_->SetHistBitsInLeaf<false>(larger, sb);
      }
      if (nccl_communicator_ != nullptr) {
        cuda_gradient_discretizer_->SetNumBitsInHistogramBin<true>(
          a.left, a.right, global_num_data_in_leaf_[a.left], global_num_data_in_leaf_[a.right]);
        const int8_t gsb = cuda_gradient_discretizer_->GetHistBitsInLeaf<true>(smaller);
        const int8_t glb = cuda_gradient_discretizer_->GetHistBitsInLeaf<true>(larger);
        if (glb < gsb) {
          cuda_gradient_discretizer_->SetHistBitsInLeaf<true>(larger, gsb);
        }
      }
    }
    if (next_pairs != nullptr) {
      next_pairs->push_back({smaller, larger, a.left, a.smaller_slot, a.larger_slot});
    }
    smaller_leaf_index_ = smaller;
    larger_leaf_index_ = larger;
    ++(*num_splits);
  }
}

void CUDASingleGPUTreeLearner::FeatureParallelMergeLevel(const int num_leaves) {
  global_timer.Start("CUDASingleGPUTreeLearner::FeatureParallelMergeLevel");
  FeatureParallelMergeState* st = fp_merge_state_;
  const size_t n_leaves = static_cast<size_t>(num_leaves);
  const bool has_vec = (vec_num_targets_ > 1);
  const size_t vec_stride = has_vec
      ? static_cast<size_t>(kNumVecPayloadFields) * static_cast<size_t>(vec_num_targets_)
      : 0;
  if (has_categorical_feature_) {
    fp_cat_inner_local_.resize(n_leaves);
    fp_cat_real_local_.resize(n_leaves);
    for (int leaf = 0; leaf < num_leaves; ++leaf) {
      const CUDASplitInfo& info = host_leaf_best_splits_[static_cast<size_t>(leaf)];
      if (info.is_valid && info.num_cat_threshold > 0) {
        cuda_best_split_finder_->CopyLeafCatThresholdToHost(
            leaf, info.num_cat_threshold, &fp_cat_inner_local_[static_cast<size_t>(leaf)]);
        cuda_best_split_finder_->CopyLeafCatThresholdRealToHost(
            leaf, info.num_cat_threshold, &fp_cat_real_local_[static_cast<size_t>(leaf)]);
      } else {
        fp_cat_inner_local_[static_cast<size_t>(leaf)].clear();
        fp_cat_real_local_[static_cast<size_t>(leaf)].clear();
      }
    }
  }
  if (has_vec) {
    cuda_best_split_finder_->CopyLeafVecPayloadsToHost(num_leaves, &fp_vec_payload_local_);
  }
  st->Publish(fp_rank_, &host_leaf_best_splits_,
              has_categorical_feature_ ? &fp_cat_inner_local_ : nullptr,
              has_categorical_feature_ ? &fp_cat_real_local_ : nullptr,
              has_vec ? &fp_vec_payload_local_ : nullptr);
  st->Arrive(/*phase=*/1, num_leaves, 0);  // every rank's host buffer is published and final
  // deterministic winner per leaf, computed identically on every rank using canonical real-feature order
  fp_merge_tmp_.resize(n_leaves);
  if (has_categorical_feature_) {
    fp_cat_inner_tmp_.resize(n_leaves);
    fp_cat_real_tmp_.resize(n_leaves);
  }
  if (has_vec) {
    fp_vec_payload_tmp_.assign(n_leaves * vec_stride, 0.0);
  }
  for (int leaf = 0; leaf < num_leaves; ++leaf) {
    int best_r = 0;
    const CUDASplitInfo* best = &(*st->rank_buf(0))[static_cast<size_t>(leaf)];
    for (int r = 1; r < st->num_ranks(); ++r) {
      const CUDASplitInfo* cand = &(*st->rank_buf(r))[static_cast<size_t>(leaf)];
      if (FeatureParallelMergeState::FirstBeatsSecond(*cand, *best, &fp_inner_to_real_feature_)) {
        best = cand;
        best_r = r;
      }
    }
    fp_merge_tmp_[static_cast<size_t>(leaf)] = *best;
    fp_merge_tmp_[static_cast<size_t>(leaf)].ScrubDevicePointers();
    if (has_categorical_feature_) {
      if (best->is_valid && best->num_cat_threshold > 0 &&
          st->rank_cat_inner(best_r) != nullptr && st->rank_cat_real(best_r) != nullptr) {
        fp_cat_inner_tmp_[static_cast<size_t>(leaf)] =
            (*st->rank_cat_inner(best_r))[static_cast<size_t>(leaf)];
        fp_cat_real_tmp_[static_cast<size_t>(leaf)] =
            (*st->rank_cat_real(best_r))[static_cast<size_t>(leaf)];
      } else {
        fp_cat_inner_tmp_[static_cast<size_t>(leaf)].clear();
        fp_cat_real_tmp_[static_cast<size_t>(leaf)].clear();
      }
    }
    if (has_vec && best->is_valid && st->rank_vec_payload(best_r) != nullptr) {
      const auto& src_vec = *st->rank_vec_payload(best_r);
      const size_t off = static_cast<size_t>(leaf) * vec_stride;
      if (off + vec_stride <= src_vec.size()) {
        std::copy(src_vec.begin() + off, src_vec.begin() + off + vec_stride,
                  fp_vec_payload_tmp_.begin() + off);
      }
    }
  }
  st->Arrive(/*phase=*/2, num_leaves, 0);  // all ranks done READING each other's buffers
  for (size_t l = 0; l < n_leaves; ++l) {
    host_leaf_best_splits_[l] = fp_merge_tmp_[l];
    host_leaf_best_splits_[l].ScrubDevicePointers();
  }
  cuda_best_split_finder_->UploadLeafBestSplits(
      fp_merge_tmp_.data(), num_leaves,
      has_categorical_feature_ ? &fp_cat_inner_tmp_ : nullptr,
      has_categorical_feature_ ? &fp_cat_real_tmp_ : nullptr,
      has_vec ? &fp_vec_payload_tmp_ : nullptr);
  global_timer.Stop("CUDASingleGPUTreeLearner::FeatureParallelMergeLevel");
}

void CUDASingleGPUTreeLearner::FeatureParallelMergePair(const int smaller_leaf, const int larger_leaf) {
  global_timer.Start("CUDASingleGPUTreeLearner::FeatureParallelMergePair");
  FeatureParallelMergeState* st = fp_merge_state_;
  const int leaves[2] = {smaller_leaf, larger_leaf};
  const int max_leaf = std::max(smaller_leaf, larger_leaf);
  if (max_leaf < 0) {
    global_timer.Stop("CUDASingleGPUTreeLearner::FeatureParallelMergePair");
    return;
  }
  const size_t need = static_cast<size_t>(max_leaf + 1);
  const bool has_vec = (vec_num_targets_ > 1);
  const size_t vec_stride = has_vec
      ? static_cast<size_t>(kNumVecPayloadFields) * static_cast<size_t>(vec_num_targets_)
      : 0;
  if (host_leaf_best_splits_.size() < need) {
    host_leaf_best_splits_.resize(need);
  }
  if (has_categorical_feature_) {
    if (fp_cat_inner_local_.size() < need) fp_cat_inner_local_.resize(need);
    if (fp_cat_real_local_.size() < need) fp_cat_real_local_.resize(need);
  }
  if (has_vec && fp_vec_payload_local_.size() < need * vec_stride) {
    fp_vec_payload_local_.resize(need * vec_stride, 0.0);
  }
  std::vector<double> tmp_leaf_vec;
  for (int idx = 0; idx < 2; ++idx) {
    const int leaf = leaves[idx];
    if (leaf < 0) continue;
    cuda_best_split_finder_->DownloadLeafBestSplit(leaf, &host_leaf_best_splits_[static_cast<size_t>(leaf)]);
    if (has_categorical_feature_) {
      const CUDASplitInfo& info = host_leaf_best_splits_[static_cast<size_t>(leaf)];
      if (info.is_valid && info.num_cat_threshold > 0) {
        cuda_best_split_finder_->CopyLeafCatThresholdToHost(
            leaf, info.num_cat_threshold, &fp_cat_inner_local_[static_cast<size_t>(leaf)]);
        cuda_best_split_finder_->CopyLeafCatThresholdRealToHost(
            leaf, info.num_cat_threshold, &fp_cat_real_local_[static_cast<size_t>(leaf)]);
      } else {
        fp_cat_inner_local_[static_cast<size_t>(leaf)].clear();
        fp_cat_real_local_[static_cast<size_t>(leaf)].clear();
      }
    }
    if (has_vec && host_leaf_best_splits_[static_cast<size_t>(leaf)].is_valid &&
        host_leaf_best_splits_[static_cast<size_t>(leaf)].num_vec_targets == vec_num_targets_) {
      cuda_best_split_finder_->CopyLeafVecPayloadToHost(leaf, &tmp_leaf_vec);
      std::copy(tmp_leaf_vec.begin(), tmp_leaf_vec.end(),
                fp_vec_payload_local_.begin() + static_cast<size_t>(leaf) * vec_stride);
    }
  }
  st->Publish(fp_rank_, &host_leaf_best_splits_,
              has_categorical_feature_ ? &fp_cat_inner_local_ : nullptr,
              has_categorical_feature_ ? &fp_cat_real_local_ : nullptr,
              has_vec ? &fp_vec_payload_local_ : nullptr);
  st->Arrive(/*phase=*/3, smaller_leaf, larger_leaf);
  CUDASplitInfo winners[2];
  std::vector<uint32_t> win_cat_inner[2];
  std::vector<int> win_cat_real[2];
  std::vector<double> win_vec[2];
  for (int idx = 0; idx < 2; ++idx) {
    const int leaf = leaves[idx];
    if (leaf < 0) continue;
    int best_r = 0;
    const CUDASplitInfo* best = &(*st->rank_buf(0))[static_cast<size_t>(leaf)];
    for (int r = 1; r < st->num_ranks(); ++r) {
      const CUDASplitInfo* cand = &(*st->rank_buf(r))[static_cast<size_t>(leaf)];
      if (FeatureParallelMergeState::FirstBeatsSecond(*cand, *best, &fp_inner_to_real_feature_)) {
        best = cand;
        best_r = r;
      }
    }
    winners[idx] = *best;
    winners[idx].ScrubDevicePointers();
    if (has_categorical_feature_ && best->is_valid && best->num_cat_threshold > 0 &&
        st->rank_cat_inner(best_r) != nullptr && st->rank_cat_real(best_r) != nullptr) {
      win_cat_inner[idx] = (*st->rank_cat_inner(best_r))[static_cast<size_t>(leaf)];
      win_cat_real[idx] = (*st->rank_cat_real(best_r))[static_cast<size_t>(leaf)];
    }
    if (has_vec && best->is_valid && st->rank_vec_payload(best_r) != nullptr) {
      const auto& src_vec = *st->rank_vec_payload(best_r);
      const size_t off = static_cast<size_t>(leaf) * vec_stride;
      if (off + vec_stride <= src_vec.size()) {
        win_vec[idx].assign(src_vec.begin() + off, src_vec.begin() + off + vec_stride);
      }
    }
  }
  st->Arrive(/*phase=*/4, smaller_leaf, larger_leaf);
  for (int idx = 0; idx < 2; ++idx) {
    const int leaf = leaves[idx];
    if (leaf < 0) continue;
    host_leaf_best_splits_[static_cast<size_t>(leaf)] = winners[idx];
    host_leaf_best_splits_[static_cast<size_t>(leaf)].ScrubDevicePointers();
    cuda_best_split_finder_->UploadLeafBestSplit(
        leaf, winners[idx],
        has_categorical_feature_ ? &win_cat_inner[idx] : nullptr,
        has_categorical_feature_ ? &win_cat_real[idx] : nullptr,
        has_vec ? &win_vec[idx] : nullptr);
  }
  global_timer.Stop("CUDASingleGPUTreeLearner::FeatureParallelMergePair");
}

int CUDASingleGPUTreeLearner::TrainLevelWisePrefix(CUDATree* tree) {
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  // before SetupDeviceLevels sizes a complete tree's search scratch: its pair chunk
  PlanDeviceTreeChunks(tree);
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
  // two struct slots per split of a level, reused across levels; one device
  // slab, sized once (the kernels initialize every slot they use before any
  // read, exactly as with the previous individually-allocated structs)
  const size_t max_slots = static_cast<size_t>(config_->num_leaves) + 2;
  if (hybrid_pair_slots_.Size() < max_slots) {
    hybrid_pair_slots_.Resize(max_slots);
  }
  // vector mode: T plane structs per slot, in the slot order the fan-out and
  // the batched vector find share
  if (vec_num_targets_ > 1 &&
      vec_level_plane_slots_.Size() < max_slots * static_cast<size_t>(vec_num_targets_)) {
    vec_level_plane_slots_.Resize(max_slots * static_cast<size_t>(vec_num_targets_));
  }
  // batched per-level kernels: one construct/fix/subtract/find/sync launch covers
  // all pairs of a level. Falls back to the per-pair loop when the data layout or
  // config is outside the batched kernels' support.
  const bool use_batched_level_kernels =
    cuda_histogram_constructor_->SupportsBatchedLevel() &&
    cuda_best_split_finder_->SupportsBatchedLevel();
  const bool hybrid_diag = FalcataDebug().diag;
  if (hybrid_diag) {
    static std::atomic<bool> diag_logged{false};
    if (!diag_logged.exchange(true, std::memory_order_relaxed)) {
      fprintf(stderr, "[hybrid-diag] prefix: batched_level_kernels=%d one_sync=%d\n",
                   static_cast<int>(use_batched_level_kernels),
                   static_cast<int>(UseOneSyncPrefix()));
      fprintf(stderr, "[hybrid-diag] %s\n", cuda_histogram_constructor_->BatchedLevelGateDiag().c_str());
      fprintf(stderr, "[hybrid-diag] %s\n", cuda_best_split_finder_->BatchedLevelGateDiag().c_str());
    }
  }
  // batched apply: all tree-structure + partition updates of a level in one
  // launch per kernel family with zero per-split host syncs (ApplyLevelBatched).
  // vector mode reaches the prefix only through the batched level kernels
  // (HybridGrowthUsable): the per-pair search fallback below is scalar-only
  CHECK(vec_num_targets_ <= 1 || use_batched_level_kernels);
  // single-sync (speculative) level pipeline: requires both batched phases and
  // non-quantized training (the quantized HOST path selects histogram kernels
  // host-side from per-leaf bit widths, which needs the classic readback
  // ordering).
  // (cuda_plan key device_tree: depth-limited non-quantized trees take the complete device tree)
  if (UseOneSyncPrefix() && !NonquantDeviceTreeUsable()) {
    growth_route_ = GrowthRoute::kOneSync;
    return TrainLevelWisePrefixOneSync(tree);
  }
  // The complete device path evaluates root validity from the device root struct. Keep root sums deferred there;
  // the classic host flow still needs them for its root descriptor. Capacity setup precedes all root enqueues.
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  const int device_levels = DeviceLevelsToRun(use_batched_level_kernels, /*batched_level_apply=*/true);
  if (device_levels > 0 && !device_levels_ready_ && !SetupDeviceLevels(device_levels, /*record_tree=*/true)) {
    device_levels_disabled_ = true;
  }
  if (nccl_communicator_ != nullptr && device_levels > 0) {
    // Communicator-wide setup readiness vote: if any rank failed SetupDeviceLevels (e.g. cudaHostAlloc),
    // all ranks disable device levels together so collective sequences can never diverge.
    int32_t local_disabled = (device_levels_disabled_ || !device_levels_ready_) ? 1 : 0;
    int32_t global_disabled = local_disabled;
    if (cuda_nccl_scalar_i32_buf_.Size() < 1) {
      SynchronizeCUDAStream(nccl_stream_, __FILE__, __LINE__);
      cuda_nccl_scalar_i32_buf_.Resize(1);
    }
    CopyFromHostToCUDADeviceAsync<int32_t>(
        cuda_nccl_scalar_i32_buf_.RawData(), &local_disabled, 1, nccl_stream_, __FILE__, __LINE__);
    NCCLAllReduce<int32_t>(
        cuda_nccl_scalar_i32_buf_.RawDataReadOnly(), cuda_nccl_scalar_i32_buf_.RawData(),
        1, ncclInt32, ncclMax, nccl_communicator_, nccl_stream_);
    RecordNCCLTraffic(&nccl_meta_bytes_sent_, sizeof(int32_t), /*is_allreduce=*/true);
    CopyFromCUDADeviceToHostAsync<int32_t>(
        &global_disabled, cuda_nccl_scalar_i32_buf_.RawDataReadOnly(), 1, nccl_stream_, __FILE__, __LINE__);
    SynchronizeCUDAStream(nccl_stream_, __FILE__, __LINE__);
    if (global_disabled != 0) {
      device_levels_disabled_ = true;
      device_levels_ready_ = false;
    }
  }
  const bool whole_device_tree = DeviceTreeRequested() && device_levels > 0 && device_levels_ready_;
  if (UseOneSyncPrefix() && !whole_device_tree) {
    // a non-quantized device tree whose setup failed: the one-sync flow grows it
    growth_route_ = GrowthRoute::kOneSync;
    return TrainLevelWisePrefixOneSync(tree);
  }
  if (!whole_device_tree || nccl_communicator_ != nullptr) {
    EnsureRootSumsReadBack(tree);
  }
#else
  EnsureRootSumsReadBack(tree);
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
  // the root "pair" lives in the fixed pair structs, initialized by BeforeTrain
  std::vector<HybridPendingPair> pairs;
  pairs.push_back({smaller_leaf_index_, larger_leaf_index_, /*parent=*/-1,
                   cuda_smaller_leaf_splits_->GetCUDAStruct(),
                   cuda_larger_leaf_splits_->GetCUDAStruct()});
  // vector mode: the ROOT level's planes are the fixed slab BeforeTrain filled
  // (pair 0's smaller role at [0, T), larger at [T, 2T)); every later level
  // reads the per-slot slab the plane fan-out writes
  CUDALeafSplitsStruct* vec_plane_slab =
    vec_num_targets_ > 1 ? vec_plane_structs_.RawData() : nullptr;
  // cuda_plan key readback_fused: the level's two readbacks written by their producing kernels into the mapped
  // staging (single GPU: the host reads its own device; no feature-parallel merge rewriting the device cache; scalar
  // leaves; no compact prefill on the non-blocking side stream, which the device synchronize would wait for)
  const FalcataPlan& readback_plan = FalcataPlan::Get();
  const bool readback_fused = readback_plan.readback_fused && readback_plan.readback_kernel &&
    !(readback_plan.compact_prefill && !readback_plan.compact_prefill_dt) && nccl_communicator_ == nullptr &&
    fp_merge_state_ == nullptr && vec_num_targets_ <= 1 && use_batched_level_kernels;
  // per leaf of this tree: the best-split staging holds the device cache's bytes (written by a mirrored level sync
  // kernel or a full copy of this tree's loop; nothing else writes those entries inside the loop)
  std::vector<char> leaf_staging_coherent;
  int num_splits = 0;
  // cuda_plan key device_levels: the levels whose decisions are all "split every valid leaf" run device-driven
  // after the root's search; their one readback leaves the host where its own readback of the next level would
  bool search_read_back = false;
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  if (device_levels > 0 && device_levels_ready_) {
    if (FalcataDebug().diag) {
      if (!device_levels_logged_) {
        device_levels_logged_ = true;
        fprintf(stderr, "[hybrid-diag] device_levels: %d device-driven levels per tree\n", device_levels);
      }
    }
    if (whole_device_tree) {
      // Prepare required descendant nibbles before the root completion event: their fill stays on the original
      // histogram stream, while device levels exchange that stream for the find stream. Fused root scratch is
      // independent; descendants that can read the code view keep it.
      if (!cuda_histogram_constructor_->DeviceLevelGraphCapturable()) {
        cuda_histogram_constructor_->EnsureNibbleView();
      }
      if (select_features_by_node_) {
        // cuda_plan key device_bynode_masks (DeviceLevelsToRun admitted the per-node masks only for it)
        BeginDeviceBynode();
      }
      if (nccl_communicator_ != nullptr) {
        // Multi-GPU root search runs the batched level search (construct -> NCCL reduce ->
        // fix/subtract -> find -> optional ReduceScatter SplitInfo AllGather) into leaf_best_split_info[0].
        EnqueueLevelBestSplitSearch(tree, pairs, vec_plane_slab);
      } else {
        EnqueueRootLevelSearchOneSync(/*reuse_fused_root=*/true);
      }
    } else {
      EnqueueLevelBestSplitSearch(tree, pairs, vec_plane_slab);
    }
    num_splits = TrainDeviceLevels(tree, device_levels, &pairs);
    search_read_back = true;
    growth_route_ = device_tree_completed_ ? GrowthRoute::kDeviceTree : GrowthRoute::kPrefix;
    if (device_tree_completed_) {
      return num_splits;
    }
  }
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
  if (growth_route_ != GrowthRoute::kPrefix) {
    growth_route_ = GrowthRoute::kHostTwoSync;
  }
  while (true) {
    if (!search_read_back) {
      // enqueue histogram + best-split search for every pair of this level; device
      // work only, ordered per pair by the histogram-completion events
      if (readback_fused) {
        cuda_best_split_finder_->RequestLeafBestSplitMirror();
      }
      if (use_batched_level_kernels) {
        EnqueueLevelBestSplitSearch(tree, pairs, vec_plane_slab);
      } else {
        int pair_counter = 0;
        for (const HybridPendingPair& pair : pairs) {
          EnqueuePairBestSplitSearch(tree, pair.smaller_struct, pair.larger_struct,
                                     pair.smaller, pair.larger, /*synchronize=*/false,
                                     pair_counter % CUDAHistogramConstructor::kNumHistPipelines);
          ++pair_counter;
        }
      }
      // one device synchronization + one transfer for the whole level
      MaybePrefillNextCompactView();
      if (readback_fused) {
        const int level_num_leaves = tree->num_leaves();
        if (leaf_staging_coherent.size() < static_cast<size_t>(level_num_leaves)) {
          leaf_staging_coherent.resize(static_cast<size_t>(level_num_leaves), 0);
        }
        bool staging_coherent = cuda_best_split_finder_->LeafBestSplitMirrorWritten();
        if (staging_coherent) {
          // the level sync kernel wrote (and mirrored) both leaves of every pair
          for (const HybridPendingPair& pair : pairs) {
            leaf_staging_coherent[pair.smaller] = 1;
            if (pair.larger >= 0) {
              leaf_staging_coherent[pair.larger] = 1;
            }
          }
          for (int leaf = 0; staging_coherent && leaf < level_num_leaves; ++leaf) {
            staging_coherent = leaf_staging_coherent[leaf] != 0;
          }
        }
        cuda_best_split_finder_->SyncLevelLeafBestSplitsToHost(level_num_leaves, staging_coherent,
                                                               &host_leaf_best_splits_);
        // either way the staging now holds the device entries of leaves [0, level_num_leaves)
        std::fill(leaf_staging_coherent.begin(), leaf_staging_coherent.begin() + level_num_leaves, 1);
      } else {
        cuda_best_split_finder_->SyncAllLeafBestSplitsToHost(tree->num_leaves(), &host_leaf_best_splits_);
      }
    }
    search_read_back = false;
    if (fp_merge_state_ != nullptr) {
      FeatureParallelMergeLevel(tree->num_leaves());
    }
    std::vector<int> splittable;
    CollectSplittableLeaves(tree, &splittable);
    if (splittable.empty()) {
      break;
    }
    bool final_partial_level = false;
    if (!ArbitrateLevelBudget(tree, &splittable, &final_partial_level)) {
      break;
    }
    pairs.clear();
    const int leaves_before_level = tree->num_leaves();
    // apply the whole level without any device synchronization: every launch
    // parameter is host-known from the previous level, and split info is read
    // back once for the whole level below (FinishSplitBatch waits for it: a device
    // synchronize or the copy's stream sync, or, for a non-final level under
    // split_counts_early, only the aggregate kernel's event)
    std::vector<HybridAppliedSplit> applied;
    if (readback_fused) {
      // cuda_plan key split_counts_early: a level followed by another level's search (the readback's only consumer
      // before the next device synchronize is EnqueueLevelBestSplitSearch, which orders the histogram stream
      // behind the partition); the final level keeps the full synchronize (its tree readback prefetch and the
      // tree end rely on it)
      if (readback_plan.split_counts_early && !final_partial_level) {
        cuda_data_partition_->RequestSplitInfoEarly();
      } else {
        cuda_data_partition_->RequestSplitInfoMirror();
      }
    }
    ApplyLevelBatched(tree, splittable, &applied, final_partial_level);
    if (readback_fused && readback_plan.split_counts_early && !final_partial_level) {
      // cuda_plan key split_counts_early: every record kernel of the level is on the tree stream by now; the next
      // level's search orders the finder's stream behind this (EnqueueLevelBestSplitSearch)
      RecordTreeRecordDone(tree);
    }
    std::vector<int> batch_info;
    if (final_partial_level) {
      PrefetchTreeReadback(tree);
    }
    cuda_data_partition_->FinishSplitBatch(static_cast<int>(applied.size()), &batch_info);
    FinishLevelBookkeeping(applied, batch_info, &pairs, &num_splits);
    if (vec_num_targets_ > 1) {
      // the partition seeded the primary child structs (target-0 sums, plane-0
      // histogram pointers); fan them out into this level's plane structs with
      // per-target sums/values from each parent split's vector payload
      VectorLevelPlaneFanOut(applied);
      vec_plane_slab = vec_level_plane_slots_.RawData();
    }
    if (final_partial_level) {
      // the tree is full and every child sits at max_depth: nothing is left
      // for the leaf-wise tail to search or split
      prefix_completes_tree_ = level_completes_tree_;
      prefix_final_leaves_before_ = leaves_before_level;
      break;
    }
  }
  return num_splits;
}

void CUDASingleGPUTreeLearner::EnqueueRootLevelSearchOneSync(const bool reuse_fused_root) {
  // Root level of the single-sync flow: device-derived gating like every later
  // level, so the root-sum readback of InitValues stays deferred and the
  // level-0 search enqueue overlaps the per-tree histogram-buffer zeroing. The
  // construct grid is exact (the root size is host-known), matching the
  // classic sizing bit-for-bit.
  host_hybrid_pair_descs_.resize(1);
  CUDAHybridPairDescriptor& desc = host_hybrid_pair_descs_[0];
  desc.smaller_struct = cuda_smaller_leaf_splits_->GetCUDAStruct();
  desc.larger_struct = cuda_larger_leaf_splits_->GetCUDAStruct();
  desc.smaller_leaf_index = 0;
  desc.larger_leaf_index = -1;
  desc.num_data_in_smaller_leaf = leaf_num_data_[0];
  desc.num_data_in_larger_leaf = 0;
  desc.construct_valid = 1;  // min_data/min_hessian evaluated on-device
  // Root sits at depth 0, so it is always depth-eligible (GrowthMaxDepth() <= 0 is unlimited, >= 1 allows depth 0).
  desc.smaller_valid = 1;
  desc.larger_valid = 0;
  if (config_->use_quantized_grad) {
    // mirror of EnqueueLevelBestSplitSearch's root (larger < 0) branch: the
    // root's bit width is host-known (BeforeTrain's SetNumBitsInHistogramBin)
    const uint8_t root_num_bits = cuda_gradient_discretizer_->GetHistBitsInLeaf<false>(0);
    desc.parent_num_bits = root_num_bits;
    desc.smaller_num_bits = root_num_bits;
    desc.larger_num_bits = root_num_bits;
  } else {
    desc.parent_num_bits = 0;
    desc.smaller_num_bits = 0;
    desc.larger_num_bits = 0;
  }
  if (cuda_hybrid_pair_descs_.Size() < 1) {
    cuda_hybrid_pair_descs_.Resize(static_cast<size_t>(config_->num_leaves / 2 + 2));
  }
  CopyFromHostToCUDADeviceAsync<CUDAHybridPairDescriptor>(
    cuda_hybrid_pair_descs_.RawData(), host_hybrid_pair_descs_.data(), 1,
    cuda_histogram_constructor_->hist_stream(), __FILE__, __LINE__);
  if (bynode_level_masks_ && desc.smaller_valid && !device_bynode_active_) {
    // cuda_plan key level_bynode_masks: the root's mask row (device_bynode_masks: drawn on the device instead)
    level_search_leaves_.assign(1, 0);
    UploadLevelNodeMasks(level_search_leaves_);
  }
  // The complete quantized path can consume the fill's root histogram just like the classic host root. Besides
  // avoiding a redundant construct, this preserves the code view that the device levels will capture/read.
  const bool use_fused_root = reuse_fused_root && config_->use_quantized_grad && leaf_num_data_[0] == num_data_ &&
    cuda_histogram_constructor_->ConsumeFusedRootHist(desc.smaller_num_bits <= 16);
  cuda_histogram_constructor_->ConstructHistogramsForLevel(
    cuda_hybrid_pair_descs_.RawDataReadOnly(), 1, leaf_num_data_[0],
    /*any_pair_needs_bit_change_copy=*/false, /*level_smaller_num_data=*/nullptr,
    /*defer_subtract=*/false, use_fused_root);
  cuda_best_split_finder_->WaitOnCatSlabConsumers(cat_consumed_default_event_, cat_consumed_tree_event_);
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  JoinDeviceBynode();  // cuda_plan key device_bynode_masks: the root's mask
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
  cuda_best_split_finder_->FindBestSplitsForLevel(
    cuda_hybrid_pair_descs_.RawDataReadOnly(), 1,
    config_->use_quantized_grad ? cuda_gradient_discretizer_->grad_scale_ptr() : nullptr,
    config_->use_quantized_grad ? cuda_gradient_discretizer_->hess_scale_ptr() : nullptr);
}

int CUDASingleGPUTreeLearner::TrainLevelWisePrefixOneSync(CUDATree* tree) {
  // Single-sync level pipeline: the level's APPLY and the children's SEARCH are
  // enqueued back to back; the search kernels derive per-child validity, sizes
  // and hessian sums from the child structs the apply kernels write, so no host
  // value is needed in between. Each iteration then reads back the level's
  // deferred split info AND the children's best splits with ONE device
  // synchronization (the second, deferred-info copy finds the device idle).
  EnqueueRootLevelSearchOneSync();
  int num_splits = 0;
  std::vector<HybridAppliedSplit> pending;  // applied splits awaiting readback
  std::vector<HybridAppliedSplit> applied;
  std::vector<int> batch_info;
  std::vector<int> splittable;
  while (true) {
    // the ONE device synchronization of the level: the synchronous best-split
    // readback drains the previous apply and its children's search
    MaybePrefillNextCompactView();
    cuda_best_split_finder_->SyncAllLeafBestSplitsToHost(tree->num_leaves(), &host_leaf_best_splits_);
    if (!pending.empty()) {
      cuda_data_partition_->FinishSplitBatch(static_cast<int>(pending.size()), &batch_info);
      FinishLevelBookkeeping(pending, batch_info, nullptr, &num_splits);
      pending.clear();
    }
    CollectSplittableLeaves(tree, &splittable);
    if (splittable.empty()) {
      break;
    }
    bool final_partial_level = false;
    if (!ArbitrateLevelBudget(tree, &splittable, &final_partial_level)) {
      // leave the budget-bound level to the leaf-wise tail; every current leaf
      // already has a valid cached best-split candidate
      break;
    }
    const int leaves_before_level = tree->num_leaves();
    ApplyLevelBatched(tree, splittable, &applied, final_partial_level);
    if (final_partial_level) {
      // the tree is full and every child sits at max_depth: nothing is left to
      // search, so read the apply info back immediately and stop
      cuda_data_partition_->FinishSplitBatch(static_cast<int>(applied.size()), &batch_info);
      FinishLevelBookkeeping(applied, batch_info, nullptr, &num_splits);
      prefix_completes_tree_ = level_completes_tree_;
      prefix_final_leaves_before_ = leaves_before_level;
      break;
    }
    // every record kernel of the level (SplitBatch, SplitCategorical) is on the
    // tree stream by now: the children's sync kernel waits for them
    RecordTreeRecordDone(tree);
    // speculative: the children's search goes out before their statistics are
    // host-known; the next iteration's readback collects both
    EnqueueLevelBestSplitSearchSpeculative(tree, applied, tree_record_done_event_);
    pending.swap(applied);
  }
  if (num_splits == 0) {
    // the root has no valid split: the leaf-wise tail (and a possible stump)
    // needs the host root sums after all
    EnsureRootSumsReadBack(tree);
  }
  return num_splits;
}

#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED

void CUDASingleGPUTreeLearner::EnsureDeviceLevelCaptureStreams() {
  if (device_level_capture_stream_ == nullptr) {
    device_level_capture_stream_ = CUDACreateStreamWithFlagsOrFatal(cudaStreamNonBlocking, __FILE__, __LINE__);
  }
  if (device_level_capture_tree_stream_ == nullptr) {
    device_level_capture_tree_stream_ = CUDACreateStreamWithFlagsOrFatal(cudaStreamNonBlocking, __FILE__, __LINE__);
  }
}

void CUDASingleGPUTreeLearner::ReleaseDeviceLevelGraphs() {
  // ResetConfig / ResetTrainingData can replace every pointer and static feature table captured by the prefix.
  device_level_graphs_.clear();
  selective_graph_candidates_.clear();
  device_level_feature_source_valid_ = false;
  device_levels_ready_ = false;
  device_levels_disabled_ = false;
  selective_prefix_logged_ = false;  // a new config reports its levels again
  selective_device_boundary_ = false;
  r3_live_oom_ = false;
  device_tree_cat_gate_ = -1;
  device_tree_chunk_pairs_ = -1;
  device_tree_scratch_refused_ = false;
  device_level_graph_disabled_ = disable_device_level_graph_;
  device_level_graph_hits_ = 0;
  device_level_graph_misses_ = 0;
  device_level_graph_update_failed_ = false;
  device_level_graph_update_hits_ = 0;
  device_level_graph_update_misses_ = 0;
  device_level_graph_update_last_refusal_ = -1;
}

void CUDASingleGPUTreeLearner::LogDeviceLevelsFallback(const DeviceTreeReason reason) {
  device_levels_refusal_ = reason;
  // a refused complete device tree reports on its reason line (LogDeviceTreeFallback)
  if (FalcataDebug().diag && !device_levels_fallback_logged_ && !DeviceTreeRequested()) {
    device_levels_fallback_logged_ = true;
    fprintf(stderr, "[hybrid-diag] device_levels: host fallback (%s)\n", DeviceTreeReasonToken(reason));
  }
}

DeviceTreeReason CUDASingleGPUTreeLearner::DeviceTreeRefusal() const {
  // The order of FALCATA_DEVICE_TREE_REASONS: the first refusal that holds names the tree's fallback. Each test is a
  // sufficient condition for the routing predicates (HybridGrowthUsable, DeviceTreeRequested, DeviceLevelsToRun) to
  // refuse the complete device tree; a tree none of them explains reports kUnclassified.
  using R = DeviceTreeReason;
  const FalcataPlan& plan = FalcataPlan::Get();
  const FalcataDebugOptions& debug = FalcataDebug();
  if (debug.debug || debug.dump || (debug.bynode && select_features_by_node_)) {
    return R::kDebugHook;
  }
  const bool bynode_unkeyed_by_key = SamplesNodeFeatures(*config_) &&
    config_->interaction_constraints_vector.empty() && !plan.level_bynode_masks;
  if (!plan.hybrid || !plan.device_levels || !plan.device_tree || bynode_unkeyed_by_key ||
      (bynode_keyed_ && !plan.device_bynode_masks) || (!config_->use_quantized_grad && !use_hybrid_one_sync_)) {
    return R::kPlanOff;
  }
  if (nccl_communicator_ != nullptr) {
    return R::kMultiGpu;
  }
  if (fp_merge_state_ != nullptr) {
    return R::kFeatureParallel;
  }
  if (vec_num_targets_ > 1) {
    return R::kVectorLeaves;
  }
  if (ForestSlotShared()) {
    return R::kForestSlots;
  }
  const R layout = cuda_histogram_constructor_->BatchedLevelRefusal();
  const R finder = cuda_best_split_finder_->BatchedLevelRefusal();
  if (layout == R::kNoSharedMemory) {
    return R::kNoSharedMemory;
  }
  if (finder == R::kNonquantGt256Bins || layout == R::kNonquantGt256Bins) {
    return R::kNonquantGt256Bins;
  }
  if (layout == R::kSparseLayout || layout == R::kEmptyTaskList) {
    return layout;
  }
  if (finder == R::kCatRandomSearch) {
    return finder;
  }
  if (!config_->interaction_constraints_vector.empty()) {
    return R::kInteractionConstraints;
  }
  const int depth = GrowthMaxDepth();
  const bool depth_limited = depth > 0 && depth < 31 && (1LL << depth) <= static_cast<int64_t>(config_->num_leaves) + 1;
  if (!config_->monotone_constraints.empty()) {
    return R::kMonotone;
  }
  if (CostEfficientGradientBoosting::IsEnable(config_)) {
    return R::kCegb;
  }
  if ((forced_split_json_ != nullptr && !forced_split_json_->is_null()) || !config_->forcedsplits_filename.empty()) {
    return R::kForcedSplits;
  }
  if (config_->linear_tree && !depth_limited) {
    return R::kLinearBudget;
  }
  if (config_->num_leaves <= 2 && !QuantizedStump()) {
    return R::kNumLeavesLe2;  // non-quantized stumps (GrowthMaxDepth)
  }
  if (!config_->use_quantized_grad) {
    if (!depth_limited) {
      return R::kNonquantSelective;
    }
  }
  if (finder != R::kNone) {
    return finder;  // bynode_host_masks (shared-stream per-node draws)
  }
  // categorical datasets: complete device tree presizes its record per tree as fixed scratch of PlanDeviceTreeChunks
  // (over the budget: scratch_too_large); a feature whose bin-range cap passes the inner bitset stride keeps the host
  // level loop
  if (has_categorical_feature_ && device_tree_cat_gate_ == 0) {
    return R::kCategorical;
  }
  if (!config_->use_quantized_grad) {
    // NonquantDeviceTreeShape's own refusal: a forest slot's tree
    if (forest_slot_) {
      return R::kForestSlots;
    }
  }
  if (select_features_by_node_ && !DeviceBynodeMasksUsable()) {
    return R::kBynodeHostMasks;
  }
  if (select_features_by_node_ && !depth_limited && !SelectiveDeviceTree()) {
    return R::kBynodeOutsideBound;
  }
  if (depth <= 0) {
    return R::kSelectiveUnbounded;
  }
  if (!depth_limited) {
    return R::kSelectiveBudget;
  }
  if (device_tree_scratch_refused_) {
    return R::kScratchTooLarge;
  }
  if (device_levels_disabled_) {
    return R::kSetupFailed;
  }
  if (cuda_best_split_finder_->num_used_tasks() == 0) {
    return R::kEmptyTaskList;
  }
  return R::kUnclassified;
}

void CUDASingleGPUTreeLearner::LogDeviceTreeFallback() {
  if (device_tree_completed_ || growth_route_ == GrowthRoute::kSelectiveDevice) {
    return;  // its `device_tree: complete` line, or a selective tree's `device_tree: selective hand-off` line
  }
  const DeviceTreeReason reason = DeviceTreeRefusal();
  const GrowthRoute route = ForestSlotShared() ? GrowthRoute::kForestSlots : growth_route_;
  std::string line = std::string("[hybrid-diag] device_tree: fallback (") + DeviceTreeReasonToken(reason) +
    ") route=" + GrowthRouteToken(route);
  if ((route == GrowthRoute::kHostTwoSync || route == GrowthRoute::kSelectiveTwoSync) &&
      device_levels_refusal_ != DeviceTreeReason::kNone && device_levels_refusal_ != reason) {
    line += std::string(" prefix=") + DeviceTreeReasonToken(device_levels_refusal_);
  }
  if (line != last_device_tree_fallback_line_) {
    fprintf(stderr, "%s\n", line.c_str());
    last_device_tree_fallback_line_ = line;
  }
}

// ---- cuda_plan key device_bynode_masks (see CUDADeviceBynodeConfig) ----

bool CUDASingleGPUTreeLearner::DeviceBynodeMasksUsable() const {
  // a forest slot beside other slot threads keeps the host draw; a group's only tree (forest_single_job_device) runs
  // alone and takes the device masks (same keys: the trainer gives it the sequential tree counters).
  // Data-parallel NCCL and feature-parallel keep host UploadLevelNodeMasks (NCCL runs the host level flow, not
  // device_levels; feature-parallel intersects masks with fp_feature_mask_).
  if (col_sampler_.level_sampling() && !DeviceTreeRequested()) {
    // Avoid pre-sampling and uploading huge depth tables per tree on unbounded deep selective budgets with
    // feature_fraction_bylevel < 1; cap the per-tree candidate table at 1 MiB.
    const int max_tree_depth = GrowthMaxDepth() > 0 ? std::min(GrowthMaxDepth(), config_->num_leaves - 1)
                                                    : std::max(config_->num_leaves - 1, 1);
    const size_t table_bytes = static_cast<size_t>(max_tree_depth + 1) *
                               static_cast<size_t>(std::max(1, train_data_->num_features())) * sizeof(int);
    if (table_bytes > (size_t{1} << 20)) {
      return false;
    }
  }
  return FalcataPlan::Get().device_bynode_masks && bynode_keyed_ && LevelFlowsTakeNodeMasks() &&
    nccl_communicator_ == nullptr && fp_merge_state_ == nullptr && !ForestSlotShared() &&
    !FalcataDebug().bynode &&
    // the kernels' static shared memory (the block scan's ~132 bytes) beside the dynamic bitmap: a 1 KB margin
    DeviceBynodeSharedBytes(train_data_->num_features()) + 1024 <= 48 * 1024;
}

void CUDASingleGPUTreeLearner::BeginDeviceBynode() {
  CHECK(!device_bynode_active_);
  const int num_features = train_data_->num_features();
  const bool whole = DeviceTreeRequested();
  int slots = 0;
  int max_tree_depth = 0;
  if (whole) {
    // a complete tree's leaf indices stay below 2^max_depth (DeviceTreeRequested: max_depth >= 1)
    CHECK_GE(GrowthMaxDepth(), 1);
    CHECK_LE(GrowthMaxDepth(), 30);
    slots = static_cast<int>(std::min<int64_t>(config_->num_leaves, int64_t{1} << GrowthMaxDepth())) + 2;
    max_tree_depth = GrowthMaxDepth();
  } else {
    CHECK(SelectiveDeviceTree());
    slots = config_->num_leaves + 2;
    max_tree_depth = GrowthMaxDepth() > 0 ? std::min(GrowthMaxDepth(), config_->num_leaves - 1)
                                          : std::max(config_->num_leaves - 1, 1);
  }
  // feature_fraction_bylevel: every depth a node of the tree can have brings its own candidates, as many each
  const int num_depths = col_sampler_.level_sampling() ? max_tree_depth + 1 : 1;
  const ColSampler::KeyedNodeSample shape = col_sampler_.GetByNodeKeyedShape(&bynode_candidates_scratch_);
  CHECK_LE(shape.num_candidates, num_features);
  std::vector<int>& sample = bynode_sample_scratch_;
  sample.assign({shape.num_candidates, shape.num_sampled, shape.mode,
                 static_cast<int>(static_cast<uint32_t>(shape.seed_mix)),
                 static_cast<int>(static_cast<uint32_t>(shape.seed_mix >> 32))});
  sample.insert(sample.end(), bynode_candidates_scratch_.begin(), bynode_candidates_scratch_.end());
  for (int depth = 1; depth < num_depths; ++depth) {
    CHECK_EQ(col_sampler_.GetByNodeKeyedShape(&bynode_candidates_scratch_, depth).num_candidates, shape.num_candidates);
    sample.insert(sample.end(), bynode_candidates_scratch_.begin(), bynode_candidates_scratch_.end());
  }
  const int depth_stride = num_depths > 1 ? shape.num_candidates : 0;
  cudaStream_t find_stream = cuda_best_split_finder_->find_stream();
  CUDADeviceBynodeConfig& cfg = device_bynode_cfg_;
  const int num_tasks = cuda_best_split_finder_->num_tasks();
  // pair chunking (PlanDeviceTreeChunks): rows and task lists for one chunk's children (row slot 0 the root, then
  // 1 + 2 k + side), the mask kernels pointing each leaf's table entry and list range at its slot
  const bool chunked = DeviceTreeChunks(device_level_max_pairs_) > 1;
  const int row_slots = chunked ? 1 + 2 * device_tree_chunk_pairs_ : slots;
  // host_bynode_sample_ holds the sample size the static tables were built for (its [1]) until a rebuild clears it
  const bool rebuild = cfg.rows == nullptr || cfg.num_slots != slots || cfg.num_features != num_features ||
    cfg.num_tasks != num_tasks || host_bynode_sample_.size() < 5 || host_bynode_sample_[1] != shape.num_sampled ||
    cfg.depth_stride != depth_stride || cuda_bynode_sample_.Size() < sample.size() ||
    bynode_row_slots_ != row_slots || (cfg.table != nullptr) != chunked;
  if (rebuild) {
    std::vector<int> task_inner;
    int max_tasks = 0;
    cuda_best_split_finder_->NodeTaskTables(shape.num_sampled, &task_inner, &max_tasks);
    CHECK_LE(2 * static_cast<int64_t>(slots) + static_cast<int64_t>(row_slots) * std::max(1, max_tasks),
             static_cast<int64_t>(std::numeric_limits<int>::max()));
    // every buffer at its training-long size: the level kernels and the finder's captured launches keep them
    bynode_table_bytes_ = (static_cast<size_t>(slots) * sizeof(int8_t*) + 255) / 256 * 256;
    bynode_row_slots_ = row_slots;
    cuda_bynode_rows_.Resize(bynode_table_bytes_ + static_cast<size_t>(row_slots) * static_cast<size_t>(num_features));
    std::vector<int8_t> table(bynode_table_bytes_, 0);
    int8_t* rows = cuda_bynode_rows_.RawData() + bynode_table_bytes_;
    for (int leaf = 0; leaf < slots; ++leaf) {
      // chunked: every entry starts at the root's slot; the mask kernels repoint the leaves they draw
      int8_t* row = rows + static_cast<size_t>(chunked ? 0 : leaf) * static_cast<size_t>(num_features);
      std::memcpy(table.data() + static_cast<size_t>(leaf) * sizeof(int8_t*), &row, sizeof(int8_t*));
    }
    if (multiclass_stream_active_) {
      CopyFromHostToCUDADeviceAsync<int8_t>(cuda_bynode_rows_.RawData(), table.data(), table.size(),
                                            find_stream, __FILE__, __LINE__);
    } else {
      CopyFromHostToCUDADevice<int8_t>(cuda_bynode_rows_.RawData(), table.data(), table.size(), __FILE__, __LINE__);
    }
    const size_t task_ints = 2 * static_cast<size_t>(slots) + static_cast<size_t>(row_slots) * std::max(1, max_tasks);
    cuda_bynode_tasks_.Resize(task_ints);
    std::vector<int> ranges(2 * static_cast<size_t>(slots), 0);
    for (int leaf = 0; leaf < slots; ++leaf) {
      // in int range: PlanDeviceTreeChunks caps the chunk (DeviceTreeBynodeChunkCap)
      const int64_t offset = 2 * static_cast<int64_t>(slots) + static_cast<int64_t>(chunked ? 0 : leaf) * max_tasks;
      CHECK_LE(offset, static_cast<int64_t>(std::numeric_limits<int>::max()));
      ranges[2 * leaf] = static_cast<int>(offset);
    }
    if (multiclass_stream_active_) {
      CopyFromHostToCUDADeviceAsync<int>(cuda_bynode_tasks_.RawData(), ranges.data(), ranges.size(),
                                         find_stream, __FILE__, __LINE__);
    } else {
      CopyFromHostToCUDADevice<int>(cuda_bynode_tasks_.RawData(), ranges.data(), ranges.size(), __FILE__, __LINE__);
    }
    cuda_bynode_keys_.Resize(2 * static_cast<size_t>(slots));
    if (multiclass_stream_active_) {
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(cuda_bynode_keys_.RawData(), 0,
                                           2 * static_cast<size_t>(slots) * sizeof(uint64_t), find_stream));
    } else {
      SetCUDAMemory<uint64_t>(cuda_bynode_keys_.RawData(), 0, 2 * static_cast<size_t>(slots), __FILE__, __LINE__);
    }
    cuda_bynode_sample_.Resize(std::max(sample.size(), 5 + static_cast<size_t>(num_features)));
    cfg.depth_stride = depth_stride;
    cuda_bynode_task_inner_.Resize(static_cast<size_t>(std::max(1, num_tasks)));
    if (num_tasks > 0) {
      if (multiclass_stream_active_) {
        CopyFromHostToCUDADeviceAsync<int>(cuda_bynode_task_inner_.RawData(), task_inner.data(), task_inner.size(),
                                           find_stream, __FILE__, __LINE__);
      } else {
        CopyFromHostToCUDADevice<int>(cuda_bynode_task_inner_.RawData(), task_inner.data(), task_inner.size(),
                                      __FILE__, __LINE__);
      }
    }
    cfg.sample = cuda_bynode_sample_.RawDataReadOnly();
    cfg.task_inner_feature = cuda_bynode_task_inner_.RawDataReadOnly();
    cfg.num_tasks = num_tasks;
    cfg.num_features = num_features;
    cfg.num_slots = slots;
    cfg.max_tasks = max_tasks;
    cfg.rows = rows;
    cfg.tasks = cuda_bynode_tasks_.RawData();
    cfg.keys = cuda_bynode_keys_.RawData();
    cfg.table = chunked ? reinterpret_cast<int8_t**>(cuda_bynode_rows_.RawData()) : nullptr;
    host_bynode_sample_.clear();
    if (bynode_stream_ == nullptr) {
      CUDASUCCESS_OR_FATAL(cudaStreamCreateWithFlags(&bynode_stream_, cudaStreamNonBlocking));
      CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&bynode_fork_event_, cudaEventDisableTiming));
      CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&bynode_join_event_, cudaEventDisableTiming));
    }
    if (FalcataDebug().diag) {
      fprintf(stderr, "[bynode-diag] device masks: candidates=%d sampled=%d mode=%d tasks=%d max_tasks=%d slots=%d "
              "row_slots=%d\n", shape.num_candidates, shape.num_sampled, shape.mode, num_tasks, max_tasks, slots,
              row_slots);
    }
  }
  // the tree's candidates (a feature_fraction sample changes them every tree), ahead of the root's mask kernel
  if (sample != host_bynode_sample_) {
    host_bynode_sample_ = sample;
    CopyFromHostToCUDADeviceAsync<int>(cuda_bynode_sample_.RawData(), host_bynode_sample_.data(),
                                       host_bynode_sample_.size(), find_stream, __FILE__, __LINE__);
  }
  cuda_best_split_finder_->SetDeviceNodeMasks(
    reinterpret_cast<const int8_t* const*>(cuda_bynode_rows_.RawDataReadOnly()), cuda_bynode_tasks_.RawDataReadOnly(),
    cfg.max_tasks);
  device_bynode_active_ = true;
  EnqueueDeviceBynodeRootMask(find_stream);
}

void CUDASingleGPUTreeLearner::EndDeviceBynode() {
  cuda_best_split_finder_->ClearDeviceNodeMasks();
  device_bynode_active_ = false;
  bynode_join_pending_ = false;
}

void CUDASingleGPUTreeLearner::EnqueueDeviceBynodeRootMask(cudaStream_t stream) {
  CHECK(!bynode_join_pending_);
  CUDASUCCESS_OR_FATAL(cudaEventRecord(bynode_fork_event_, stream));
  CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(bynode_stream_, bynode_fork_event_, 0));
  LaunchDeviceBynodeRootMask(device_bynode_cfg_, bynode_node_key_[0], bynode_stream_);
  CUDASUCCESS_OR_FATAL(cudaEventRecord(bynode_join_event_, bynode_stream_));
  bynode_join_pending_ = true;
}

void CUDASingleGPUTreeLearner::EnqueueDeviceBynodeMasks(cudaStream_t stream, const int level, const int max_splits) {
  CHECK(!bynode_join_pending_);
  CUDASUCCESS_OR_FATAL(cudaEventRecord(bynode_fork_event_, stream));
  CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(bynode_stream_, bynode_fork_event_, 0));
  LaunchDeviceBynodeLevelMasks(device_bynode_cfg_, cuda_device_level_state_.RawDataReadOnly(),
                               cuda_data_partition_->device_level_apply_descs(), level, max_splits,
                               /*chunk_base=*/0, bynode_stream_);
  CUDASUCCESS_OR_FATAL(cudaEventRecord(bynode_join_event_, bynode_stream_));
  bynode_join_pending_ = true;
}

void CUDASingleGPUTreeLearner::EnqueueDeviceBynodeChunkMasks(cudaStream_t stream, const int level,
                                                            const int chunk_base, const int count) {
  CHECK(!bynode_join_pending_);
  CHECK(device_bynode_cfg_.table != nullptr);
  LaunchDeviceBynodeLevelMasks(device_bynode_cfg_, cuda_device_level_state_.RawDataReadOnly(),
                               cuda_data_partition_->device_level_apply_descs(), level, count, chunk_base, stream);
}

void CUDASingleGPUTreeLearner::JoinDeviceBynode() {
  if (bynode_join_pending_) {
    cuda_best_split_finder_->WaitOnCatSlabConsumers(bynode_join_event_, nullptr);
    bynode_join_pending_ = false;
  }
}

// ---- cuda_plan key device_levels (see cuda_device_levels.hpp) ----

bool CUDASingleGPUTreeLearner::DeviceTreeRequested() const {
  // cuda_plan key device_tree (default on, with device_levels): only where the complete tree's depth bound holds, so
  // no other shape loses the device_levels prefix or the host flow. Match HybridGrowthUsable's depth-limited regime:
  // only the final depth-capped level can bind, and the device select applies its top-K candidates in the host
  // arbitration order. Earlier levels still split leaf-ascending. Any depth: a level wider than the shared select
  // selects over global scratch, and a search whose scratch does not fit the memory budget runs in pair chunks
  // (PlanDeviceTreeChunks).
  const FalcataPlan& plan = FalcataPlan::Get();
  const int depth = GrowthMaxDepth();
  return plan.device_tree && plan.device_levels && depth >= 1 && depth < 31 &&
    (1LL << depth) <= static_cast<int64_t>(config_->num_leaves) + 1;
}

int CUDASingleGPUTreeLearner::DeviceLevelsToRun(const bool batched_level_kernels, const bool batched_level_apply) {
  const FalcataPlan& plan = FalcataPlan::Get();
  const bool device_tree = DeviceTreeRequested();
  if (!plan.device_levels || device_levels_disabled_) {
    return 0;
  }
  // Slot workers use thread-local stream ownership. Neither capture nor the plain device enqueue is supported here.
  // A group's only tree (cuda_plan key forest_single_job_device) runs alone, as the sequential learner's trees do.
  if (ForestSlotShared()) {
    LogDeviceLevelsFallback(DeviceTreeReason::kForestSlots);
    return 0;
  }
  // When sampled layouts keep missing the graph cache, use the existing host loop on subsequent trees.
  if (!device_tree && plan.device_level_graph && device_level_graph_disabled_) {
    LogDeviceLevelsFallback(DeviceTreeReason::kPrefixGraphChurn);
    return 0;
  }
  const bool selective = SelectiveDeviceTree();
  // the flow this replaces: the classic quantized prefix with both batched phases, single GPU, scalar leaves, no
  // per-node masks (drawn on the host per level), no debug hooks (they steer the host loop's decisions); the device
  // counts reach only the fused tree-structure + gap apply ids and the dense construct's block map. Categorical
  // splits and device-drawn keyed per-node masks run on both complete and selective device trees (their selects list
  // categorical splits for the level's bitset kernel, and selective trees snapshot inner thresholds for
  // SelectiveFinalize; a static prefix hands its tree to the host loop with no record of them).
  const bool device_bynode = (device_tree || selective) && DeviceBynodeMasksUsable();
  const bool node_masks_on_host = select_features_by_node_ && !device_bynode;
  DeviceTreeReason refusal = DeviceTreeReason::kNone;
  if (FalcataDebug().debug || FalcataDebug().dump) {
    refusal = DeviceTreeReason::kDebugHook;
  } else if (nccl_communicator_ != nullptr && !device_tree) {
    // Multi-GPU admits complete depth-limited device trees; partial prefixes and selective
    // device trees keep the host level loop (which already uses ReduceScatter + SplitInfo AllGather).
    refusal = DeviceTreeReason::kMultiGpu;
  } else if (fp_merge_state_ != nullptr) {
    refusal = DeviceTreeReason::kFeatureParallel;
  } else if (vec_num_targets_ > 1) {
    refusal = DeviceTreeReason::kVectorLeaves;
  } else if (!config_->use_quantized_grad && !NonquantDeviceTreeUsable()) {
    refusal = DeviceTreeRefusal();  // the non-quantized flavour
  } else if (!batched_level_kernels || !batched_level_apply ||
             !cuda_histogram_constructor_->DeviceLevelConstructSupported()) {
    refusal = DeviceTreeRefusal();  // which layout or finder option keeps the batched level kernels off
  } else if (has_categorical_feature_ && !((device_tree || selective) && device_tree_cat_gate_ == 1)) {
    refusal = DeviceTreeReason::kCategorical;
  } else if (node_masks_on_host) {
    refusal = (device_tree || selective) ? DeviceTreeReason::kBynodeHostMasks : DeviceTreeReason::kBynodeOutsideBound;
  } else if (cuda_best_split_finder_->num_used_tasks() == 0) {
    refusal = DeviceTreeReason::kEmptyTaskList;
  }
  if (refusal != DeviceTreeReason::kNone) {
    LogDeviceLevelsFallback(refusal);
    return 0;
  }
  if ((device_tree || selective) && device_tree_scratch_refused_) {
    // PlanDeviceTreeChunks: not even one searched pair per chunk fits: the host level loop, not the prefix
    LogDeviceLevelsFallback(DeviceTreeReason::kScratchTooLarge);
    return 0;
  }
  if (device_tree) {
    return GrowthMaxDepth();
  }
  if (selective) {
    return SelectiveUnrolledLevels();
  }
  // levels L with 2^(L + 1) <= num_leaves and L + 1 < max_depth: every valid leaf splits and every child is searched
  int levels = 0;
  while ((2LL << levels) <= static_cast<int64_t>(config_->num_leaves)) {
    ++levels;
  }
  if (GrowthMaxDepth() > 0) {
    levels = std::min(levels, GrowthMaxDepth() - 1);
  }
  // the select / pairs kernels' block covers a level of at most kDeviceLevelMaxPairs splits
  int max_levels = 0;
  while ((1 << max_levels) < kDeviceLevelMaxPairs) {
    ++max_levels;
  }
  levels = std::min(levels, max_levels + 1);
  return levels >= 2 ? levels : 0;
}

bool CUDASingleGPUTreeLearner::SelectiveDeviceTree() const {
  const FalcataPlan& plan = FalcataPlan::Get();
  // Randomized per-leaf split finders (extra_trees, cat_random_search, random missing_value_policy) key their
  // stateless Philox draws on physical hybrid leaf indices. The device selective prefix numbers right children in
  // leaf-ascending order within a level whereas the host selective loop numbers them in greedy gain order, so keeping
  // those configs on the host selective loop preserves exact seeded parity across host/device and forest_batched vs
  // sequential routes.
  const bool leaf_id_seeded_rng = config_->extra_trees || config_->cat_random_search > 0 ||
                                  config_->missing_value_policy == std::string("random");
  // multi-GPU: the host's selective loop, whose level search does the exchange between the ranks
  return nccl_communicator_ == nullptr && fp_merge_state_ == nullptr &&
    plan.device_tree && plan.device_levels && !DeviceTreeRequested() && config_->use_quantized_grad &&
    UseSelectiveGrowth() && !UseOneSyncPrefix() && !leaf_id_seeded_rng;
}

int CUDASingleGPUTreeLearner::SelectiveUnrolledLevels() const {
  // floor(log2 num_leaves): the levels k with 2^(k+1) <= num_leaves, on which R1 always holds (at most 2^k leaves, so
  // A + S <= 2^(k+1) - 1 <= num_leaves - 1),
  // each at its own worst case of 2^k <= num_leaves / 2 splits; every later level holds at most num_leaves / 2
  // (SelectiveLevelMaxSplits) and runs in the relaunched body. A depth limit (2^max_depth > num_leaves + 1 here)
  // bounds the levels too: depth-max_depth leaves get no valid split, so the select after level max_depth - 1 finds
  // none
  int levels = 0;
  while ((int64_t{2} << levels) <= static_cast<int64_t>(config_->num_leaves)) {
    ++levels;
  }
  return config_->max_depth > 0 ? std::min(levels, config_->max_depth) : levels;
}

int CUDASingleGPUTreeLearner::SelectiveCapacityLevels() const {
  // ceil(log2 num_leaves): 2^levels >= num_leaves leaves and 2^(levels - 1) >= num_leaves / 2 pairs, the most any
  // selective level holds (SetupDeviceLevels, PlanDeviceTreeChunks and the select's global scratch size from it)
  int levels = 0;
  while ((int64_t{1} << levels) < static_cast<int64_t>(config_->num_leaves)) {
    ++levels;
  }
  return levels;
}

bool CUDASingleGPUTreeLearner::SetupSelectiveFlag() {
  if (pinned_device_level_flag_ == nullptr) {
    AllocatePinnedMappedHost(reinterpret_cast<void**>(&pinned_device_level_flag_), 4 * sizeof(int), __FILE__,
                             __LINE__);
    device_level_flag_device_ = static_cast<int*>(MappedHostDevicePointer(pinned_device_level_flag_));
  }
  return device_level_flag_device_ != nullptr;
}

// The whole tree's searched pairs: its final level (2^(max_depth - 1) splits) is applied without a child search
// (EnqueueDeviceLevels breaks after the final apply; DeviceLevelPairsBlock writes no descriptors there), so the
// widest search is the children of level max_depth - 2: 2^(max_depth - 2) pairs. The prefix searches the children of
// each of its levels, the last one included: 2^(num_levels - 1) pairs.
int CUDASingleGPUTreeLearner::DeviceLevelSearchPairs(const int num_levels) const {
  return DeviceTreeRequested() ? std::max(1, (1 << num_levels) / 4) : (1 << num_levels) / 2;
}

// cuda_plan key device_tree: the pair chunk of a whole tree of max_depth num_levels, against free device memory
// (FALCATA_DEBUG=vramfree=N caps it, as ChooseViewRegime's), before the first tree's level flow; ReleaseDeviceLevelGraphs
// (ResetConfig, ResetTrainingData) clears it, so the next tree plans again. The measure is the bytes SetupDeviceLevels
// and BeginDeviceBynode still have to allocate (a growing Resize holds the old block until the new one exists): the
// tree's fixed scratch (per-split descriptors, slots and journal, the block map, the select's global scratch, the
// bynode keys and tables) plus, for a chunk of P pairs, the split finder's output (2 * num_tasks * P CUDASplitInfo),
// the quantized bit-change scratch (P * total bins int32), the bynode rows and task lists of 1 + 2 P row slots and the
// chunk states. The widest search's pairs when that fits half of the free memory; otherwise the most pairs that do
// (at least one). Chunking changes no float result: a pair's fix/subtract and find read and write only its own
// histograms, scratch region and leaf entries, and the select reads the level's leaf entries after every chunk.
void CUDASingleGPUTreeLearner::PlanDeviceTreeChunks(const CUDATree* tree) {
  const bool whole = DeviceTreeRequested();
  const bool selective = !whole && SelectiveDeviceTree();
  if (device_tree_chunk_pairs_ >= 0 || (!whole && !selective)) {
    return;
  }
  // selective trees: the unrolled levels' capacities, num_leaves leaves and num_leaves / 2 searched pairs at most
  const int num_levels = whole ? GrowthMaxDepth() : SelectiveCapacityLevels();
  const int pairs = DeviceLevelSearchPairs(num_levels);
  const size_t leaves = static_cast<size_t>(1) << num_levels;
  const size_t final_splits = leaves / 2;
  const size_t select_bytes = final_splits > static_cast<size_t>(kDeviceTreeSharedSplits) ?
    final_splits * (sizeof(int) + sizeof(double)) + leaves / 32 * sizeof(unsigned int) + leaves * sizeof(int2) : 0;
  const size_t other_bytes =
    (static_cast<size_t>(kDeviceLevelJournalHeader) + kDeviceLevelJournalRecord * leaves) * sizeof(int) +
    (leaves + 2) * sizeof(CUDALeafSplitsStruct) + (leaves + 4) * sizeof(CUDAHybridApplyDescriptor) +
    static_cast<size_t>(pairs) * sizeof(CUDAHybridPairDescriptor) + (static_cast<size_t>(pairs) + 1) * sizeof(int) +
    select_bytes + (whole ? 0 : leaves * sizeof(CUDASplitInfo));
  // cuda_plan key device_bynode_masks: BeginDeviceBynode's table, ranges, keys and sample (per leaf slot) and its rows
  // and task lists (per row slot: one per leaf slot unchunked, 1 + 2 P chunked; slots x (num_features + 4 x max_tasks)
  // bytes dominate: hundreds of MB at depth 12 with ~10k features)
  const bool bynode = (whole || selective) && select_features_by_node_ && DeviceBynodeMasksUsable();
  const size_t slots = (whole ? std::min(static_cast<size_t>(config_->num_leaves), leaves)
                              : static_cast<size_t>(config_->num_leaves)) + 2;
  const int max_tree_depth = whole ? GrowthMaxDepth()
                                   : (GrowthMaxDepth() > 0 ? std::min(GrowthMaxDepth(), config_->num_leaves - 1)
                                                           : std::max(config_->num_leaves - 1, 1));
  const size_t num_features = static_cast<size_t>(train_data_->num_features());
  size_t bynode_fixed = 0;
  size_t bynode_per_slot = 0;
  // the most pairs per chunk whose per-node task-list offsets stay in int range (depth 17 unchunked: 131074 slots)
  int bynode_cap = pairs;
  if (bynode) {
    std::vector<int> candidates;
    std::vector<int> task_inner;
    int max_tasks = 0;
    const ColSampler::KeyedNodeSample shape = col_sampler_.GetByNodeKeyedShape(&candidates);
    cuda_best_split_finder_->NodeTaskTables(shape.num_sampled, &task_inner, &max_tasks);
    // feature_fraction_bylevel: one candidate list per depth
    const size_t num_candidates = !col_sampler_.level_sampling() ? num_features :
      std::max(num_features, static_cast<size_t>(max_tree_depth + 1) * static_cast<size_t>(shape.num_candidates));
    bynode_fixed = (slots * sizeof(int8_t*) + 255) / 256 * 256 + 2 * slots * sizeof(int) +
      2 * slots * sizeof(uint64_t) + (5 + num_candidates + task_inner.size()) * sizeof(int);
    bynode_per_slot = num_features + static_cast<size_t>(std::max(1, max_tasks)) * sizeof(int);
    bynode_cap = DeviceTreeBynodeChunkCap(static_cast<int64_t>(slots), max_tasks, pairs);
  }
  // categorical datasets: complete trees presize the device tree record (CUDATree::ReserveCategoricalRecord) and
  // per-level slabs; selective trees skip the real-value bitset/record and instead snapshot inner threshold bins per
  // record for host SelectiveFinalize. Each buffer counts in full where it still has to grow.
  size_t cat_bytes = 0;
  size_t cat_growth_bytes = 0;
  bool cat_caps_fit = true;
  bool cat_record_fits_int = true;
  if ((whole || selective) && has_categorical_feature_) {
    // the device select's categorical descriptor reads the split's inner bitset in the slab over the feature's
    // bin-range cap (SplitLevelBatched's region length): the slab's stride has to cover every cap
    std::vector<CUDAHybridGraphFeatureMeta> meta;
    cuda_data_partition_->BuildDeviceLevelFeatureMeta(&meta);
    for (const CUDAHybridGraphFeatureMeta& m : meta) {
      if (m.is_categorical &&
          static_cast<size_t>((m.max_bin - m.min_bin + (m.most_freq_bin == 0 ? 1u : 0u)) / 32 + 1) >
            batch_cat_bitset_inner_stride_) {
        cat_caps_fit = false;
      }
    }
    size_t record_splits = 0;
    size_t level_splits = 0;
    DeviceTreeCatWorstCase(&record_splits, &level_splits);
    const auto count = [&](const size_t need, const size_t have, const size_t unit) {
      cat_bytes += need * unit;
      cat_growth_bytes += need > have ? need * unit : 0;
    };
    if (whole) {
      // the record buffers are the learner's arena's, held by the tree being grown from its constructor to its ToHost
      // (the plan runs from TrainLevelWisePrefix, after the constructor): their capacity is wherever they are now, so
      // a re-plan (ResetConfig) does not count an allocated record again
      size_t record_words = cuda_tree_cat_arena_.bitset.Capacity();
      size_t record_words_inner = cuda_tree_cat_arena_.bitset_inner.Capacity();
      if (tree != nullptr) {
        record_words = std::max(record_words, tree->CategoricalRecordCapacity(false));
        record_words_inner = std::max(record_words_inner, tree->CategoricalRecordCapacity(true));
      }
      count(record_splits * batch_cat_bitset_stride_, record_words, sizeof(uint32_t));
      count(record_splits * batch_cat_bitset_inner_stride_, record_words_inner, sizeof(uint32_t));
      // the record's word offsets are int (the boundary arrays, SplitCategoricalLevelKernel)
      cat_record_fits_int = DeviceTreeCatRecordFitsInt(record_splits, batch_cat_bitset_stride_,
                                                       batch_cat_bitset_inner_stride_);
      count(level_splits * batch_cat_bitset_stride_, cuda_batch_cat_bitset_.Size(), sizeof(uint32_t));
      count(2 * level_splits, cuda_batch_cat_lens_.Size(), sizeof(uint64_t));
    } else {
      const size_t cat_stride = static_cast<size_t>(std::max(0, cuda_best_split_finder_->max_num_categories_in_split()));
      count(level_splits, cuda_device_tree_cat_record_index_.Size(), sizeof(int));
      if (cat_stride > 0) {
        count(record_splits * cat_stride, cuda_selective_prefix_cat_inner_.Size(), sizeof(uint32_t));
        if (SelectiveR3DeviceUsable()) {
          const size_t r3_cap = static_cast<size_t>(std::max(8 * config_->num_leaves, 256));
          count(r3_cap * cat_stride, r3_live_rec_cat_inner_.Size(), sizeof(uint32_t));
          const size_t final_pack_words = record_splits * cat_stride;
          count(final_pack_words, r3_live_final_device_ != nullptr ? final_pack_words : size_t{0}, sizeof(uint32_t));
        }
      }
    }
    count(level_splits * batch_cat_bitset_inner_stride_, cuda_batch_cat_bitset_inner_.Size(), sizeof(uint32_t));
    count(level_splits, cuda_batch_cat_infos_.Size(), sizeof(const CUDASplitInfo*));
    count(level_splits, cuda_batch_cat_feats_.Size(), sizeof(int));
    count(level_splits, cuda_device_tree_cat_split_index_.Size(), sizeof(int));
  }
  const auto bynode_bytes = [&](const int chunk) {
    return bynode ? bynode_fixed + (chunk < pairs ? 1 + 2 * static_cast<size_t>(chunk) : slots) * bynode_per_slot : 0;
  };
  size_t nccl_staging_growth_bytes = 0;
  if (nccl_communicator_ != nullptr) {
    // Include full-level NCCL collective staging growth (reduce_buf, split send/recv, child counts)
    // so the VRAM budget consensus reflects all device-tree buffers before any collective runs.
    const size_t bins_unit = nccl_rs_active_this_tree_
        ? static_cast<size_t>(nccl_num_ranks_) * static_cast<size_t>(nccl_rs_slice_bins_)
        : static_cast<size_t>(num_total_bin_);
    const size_t max_total_bins = static_cast<size_t>(pairs) * bins_unit;
    const size_t req_doubles = config_->use_quantized_grad ? max_total_bins : (max_total_bins * 2);
    if (req_doubles > cuda_nccl_reduce_buf_.Size()) {
      nccl_staging_growth_bytes += req_doubles * sizeof(double);
    }
    if (nccl_rs_active_this_tree_) {
      const size_t send_slots = static_cast<size_t>(2) * static_cast<size_t>(pairs);
      const size_t recv_slots = send_slots * static_cast<size_t>(nccl_num_ranks_);
      if (send_slots > cuda_nccl_split_send_buf_.Size()) {
        nccl_staging_growth_bytes += send_slots * sizeof(NCCLCompactSplitInfo);
      }
      if (recv_slots > cuda_nccl_split_recv_buf_.Size()) {
        nccl_staging_growth_bytes += recv_slots * sizeof(NCCLCompactSplitInfo);
      }
    }
    const size_t child_cnt_need = static_cast<size_t>(2) * static_cast<size_t>(pairs);
    if (child_cnt_need > cuda_nccl_child_counts_buf_.Size()) {
      nccl_staging_growth_bytes += child_cnt_need * sizeof(data_size_t);
    }
  }
  const auto growth_bytes = [&](const int chunk) {
    const size_t chunks = static_cast<size_t>((pairs + chunk - 1) / chunk);
    return cuda_best_split_finder_->HybridLevelGrowthBytes(chunk) +
      cuda_histogram_constructor_->BitChangeScratchGrowthBytes(chunk) + other_bytes + bynode_bytes(chunk) +
      (chunks > 1 ? chunks * sizeof(CUDADeviceLevelState) : 0) + cat_growth_bytes + nccl_staging_growth_bytes;
  };
  size_t free_bytes = 0;
  size_t device_bytes = 0;
  CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&free_bytes, &device_bytes));
  const int64_t cap_mib = FalcataDebug().vramfree_mib;
  if (cap_mib >= 0) {
    free_bytes = std::min(free_bytes, static_cast<size_t>(cap_mib) << 20);
  }
  const size_t budget = free_bytes / 2;
  int chunk = pairs;
  // Pair chunking serves both quantized and non-quantized complete device trees so deep/wide levels
  // fit inside the free-memory budget instead of falling back to the host level loop.
  if (growth_bytes(pairs) > budget || bynode_cap < pairs) {
    // the most pairs within the budget (growth_bytes rises with the chunk) and the bynode offset cap, at least one
    chunk = 1;
    int lo = 2;
    int hi = std::min(pairs - 1, bynode_cap);
    while (lo <= hi) {
      const int mid = lo + (hi - lo) / 2;
      if (growth_bytes(mid) <= budget) {
        chunk = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
  }
  device_tree_chunk_pairs_ = chunk;
  // even one pair per chunk exceeds the budget (half of the free memory; vramfree caps it), or the bynode task offsets
  // overflow (at one pair, or unchunked when pair chunking is off), or the categorical record's word offsets would
  // pass int: the host level loop grows this learner's trees (reason scratch_too_large), no CUDA Fatal
  device_tree_scratch_refused_ = growth_bytes(chunk) > budget || bynode_cap < 1 || chunk > bynode_cap ||
    !cat_record_fits_int;
  if (nccl_communicator_ != nullptr) {
    // Consensus across ranks so heterogeneous free VRAM can never send one GPU down the device-tree
    // route and another down the host level loop (or split levels into different chunk counts).
    int32_t local_plan[2] = {device_tree_scratch_refused_ ? 1 : 0, device_tree_chunk_pairs_};
    int32_t global_plan[2] = {0, 0};
    if (cuda_nccl_scalar_i32_buf_.Size() < 2) {
      SynchronizeCUDAStream(nccl_stream_, __FILE__, __LINE__);
      cuda_nccl_scalar_i32_buf_.Resize(2);
    }
    CopyFromHostToCUDADeviceAsync<int32_t>(
        cuda_nccl_scalar_i32_buf_.RawData(), local_plan, 2, nccl_stream_, __FILE__, __LINE__);
    NCCLGroupStart();
    NCCLAllReduce<int32_t>(cuda_nccl_scalar_i32_buf_.RawDataReadOnly(),
                           cuda_nccl_scalar_i32_buf_.RawData(),
                           1, ncclInt32, ncclMax, nccl_communicator_, nccl_stream_);
    NCCLAllReduce<int32_t>(cuda_nccl_scalar_i32_buf_.RawDataReadOnly() + 1,
                           cuda_nccl_scalar_i32_buf_.RawData() + 1,
                           1, ncclInt32, ncclMin, nccl_communicator_, nccl_stream_);
    NCCLGroupEnd();
    RecordNCCLTraffic(&nccl_meta_bytes_sent_, sizeof(int32_t), /*is_allreduce=*/true);
    RecordNCCLTraffic(&nccl_meta_bytes_sent_, sizeof(int32_t), /*is_allreduce=*/true);
    CopyFromCUDADeviceToHostAsync<int32_t>(
        global_plan, cuda_nccl_scalar_i32_buf_.RawDataReadOnly(), 2, nccl_stream_, __FILE__, __LINE__);
    SynchronizeCUDAStream(nccl_stream_, __FILE__, __LINE__);
    device_tree_scratch_refused_ = global_plan[0] != 0;
    device_tree_chunk_pairs_ = global_plan[1];
    chunk = device_tree_chunk_pairs_;
  }
  if (device_tree_scratch_refused_ && FalcataDebug().diag) {
    // (selective trees: the capacity levels, ceil(log2 num_leaves), not a depth)
    fprintf(stderr, "[hybrid-diag] device_tree: scratch too large: %s %d needs %.1f MiB at one searched pair "
            "per chunk, %.1f MiB free (budget half): host level loop\n", whole ? "max_depth" : "capacity levels",
            num_levels,
            growth_bytes(chunk) / (1024.0 * 1024.0), free_bytes / (1024.0 * 1024.0));
    if (!cat_record_fits_int) {
      fprintf(stderr, "[hybrid-diag] device_tree: categorical record past int word offsets (stride %zu words)\n",
              batch_cat_bitset_stride_);
    }
  }
  // categorical datasets: the device select reads each categorical feature's bin-range cap within the slab's stride
  // (else the host level loop with reason categorical; the record's/journal's bytes are part of the fixed scratch above)
  if (whole || selective) {
    device_tree_cat_gate_ = cat_caps_fit ? 1 : 0;
  }
  if (FalcataDebug().diag) {
    constexpr double kMiB = 1024.0 * 1024.0;
    const size_t finder_bytes = 2 * static_cast<size_t>(cuda_best_split_finder_->num_tasks()) *
      static_cast<size_t>(chunk) * sizeof(CUDASplitInfo);
    const size_t bit_change_bytes = config_->use_quantized_grad ?
      cuda_histogram_constructor_->BitChangeScratchEntries(chunk) * sizeof(hist_t) : 0;
    fprintf(stderr, "[hybrid-diag] device_tree: scratch estimate %.1f MiB (finder %.1f, bit-change %.1f, other %.1f, "
            "bynode %.1f; to allocate %.1f) for %s %d, %d searched pairs, %d chunks of %d pairs, %d tasks, %d "
            "total bins; free %.1f of %.1f MiB\n", (finder_bytes + bit_change_bytes + other_bytes +
            bynode_bytes(chunk)) / kMiB, finder_bytes / kMiB, bit_change_bytes / kMiB, other_bytes / kMiB,
            bynode_bytes(chunk) / kMiB, growth_bytes(chunk) / kMiB, whole ? "max_depth" : "capacity levels", num_levels,
            pairs, DeviceTreeChunks(pairs),
            chunk, cuda_best_split_finder_->num_tasks(), num_total_bin_, free_bytes / kMiB, device_bytes / kMiB);
    if ((whole || selective) && has_categorical_feature_) {
      fprintf(stderr, "[hybrid-diag] device_tree: categorical record estimate %.1f MiB (to allocate %.1f, strides "
              "%zu / %zu words)%s\n", cat_bytes / kMiB, cat_growth_bytes / kMiB, batch_cat_bitset_stride_,
              batch_cat_bitset_inner_stride_, cat_caps_fit ? "" : ": a feature's cap is over the inner stride");
    }
  }
}

void CUDASingleGPUTreeLearner::DeviceTreeCatWorstCase(size_t* record_splits, size_t* level_splits) const {
  if (DeviceTreeRequested()) {
    // a complete tree of max_depth levels applies at most min(num_leaves, 2^max_depth) - 1 splits, at most
    // 2^(max_depth - 1) of them in one level
    const size_t full = static_cast<size_t>(1) << GrowthMaxDepth();
    *record_splits = std::min(static_cast<size_t>(config_->num_leaves), full) - 1;
    *level_splits = std::min(full / 2, *record_splits);
  } else {
    // selective tree: at most num_leaves - 1 splits in a tree, at most num_leaves / 2 in one level
    *record_splits = static_cast<size_t>(std::max(config_->num_leaves - 1, 0));
    *level_splits = static_cast<size_t>(std::max(config_->num_leaves / 2, 1));
  }
}

bool CUDASingleGPUTreeLearner::SetupDeviceLevels(const int num_levels, const bool record_tree) {
  // The select kernel always needs the bin metadata to partition rows. Only device tree records need real thresholds.
  std::vector<CUDAHybridGraphFeatureMeta> meta;
  cuda_data_partition_->BuildDeviceLevelFeatureMeta(&meta);
  CHECK_EQ(static_cast<int>(meta.size()), train_data_->num_features());
  if (record_tree) {
    std::vector<double> real_thresholds;
    uint32_t threshold_offset = 0;
    for (int feature_index = 0; feature_index < train_data_->num_features(); ++feature_index) {
      meta[feature_index].real_feature_index = train_data_->RealFeatureIndex(feature_index);
      meta[feature_index].missing_type = static_cast<int>(train_data_->FeatureBinMapper(feature_index)->missing_type());
      meta[feature_index].real_threshold_offset = threshold_offset;
      const int num_bin = train_data_->FeatureBinMapper(feature_index)->num_bin();
      for (int bin = 0; bin < num_bin; ++bin) {
        real_thresholds.push_back(train_data_->RealThreshold(feature_index, static_cast<uint32_t>(bin)));
      }
      threshold_offset += static_cast<uint32_t>(num_bin);
    }
    cuda_device_level_real_thresholds_.InitFromHostVector(real_thresholds);
  }
  cuda_device_level_feature_meta_.InitFromHostVector(meta);
  cuda_device_level_feature_source_.Resize(static_cast<size_t>(train_data_->num_features()));
  device_level_feature_source_valid_ = false;
  cuda_device_level_state_.Resize(1);
  cuda_device_level_config_.Resize(1);
  const int max_prefix_leaves = 1 << num_levels;
  device_level_journal_size_ = static_cast<size_t>(kDeviceLevelJournalHeader) +
    kDeviceLevelJournalRecord * static_cast<size_t>(max_prefix_leaves);
  cuda_device_level_journal_.ResizeDiscard(device_level_journal_size_);
  SetCUDAMemory<int>(cuda_device_level_journal_.RawData(), 0, device_level_journal_size_, __FILE__, __LINE__);
  if (pinned_device_level_journal_ != nullptr) {
    FreePinnedHost(pinned_device_level_journal_);
    pinned_device_level_journal_ = nullptr;
  }
  if (AllocatePinnedHost(reinterpret_cast<void**>(&pinned_device_level_journal_),
                    device_level_journal_size_ * sizeof(int)) != cudaSuccess) {
    return false;
  }
  if (device_level_select_event_ == nullptr) {
    CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&device_level_select_event_, cudaEventDisableTiming));
  }
  if (tree_record_done_event_ == nullptr) {
    CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&tree_record_done_event_, cudaEventDisableTiming));
  }
  // every buffer a device level writes, at its worst case: a growth is a device synchronize the enqueue cannot
  // pay mid-level (it would also reallocate under in-flight kernels' pointers)
  const int max_pairs = DeviceLevelSearchPairs(num_levels);
  device_level_max_pairs_ = max_pairs;
  // the per-pair search scratch holds one pair chunk of a complete or selective device tree (PlanDeviceTreeChunks), the
  // widest search otherwise
  const bool whole_tree = DeviceTreeRequested() || SelectiveDeviceTree();
  const int scratch_pairs = whole_tree && device_tree_chunk_pairs_ > 0 ? std::min(device_tree_chunk_pairs_, max_pairs) :
    max_pairs;
  device_level_scratch_pairs_ = scratch_pairs;
  const size_t max_slots = static_cast<size_t>(max_prefix_leaves) + 2;
  if (hybrid_pair_slots_.Size() < max_slots) {
    hybrid_pair_slots_.ResizeDiscard(max_slots);
  }
  if (cuda_hybrid_pair_descs_.Size() < static_cast<size_t>(max_pairs)) {
    cuda_hybrid_pair_descs_.ResizeDiscard(static_cast<size_t>(max_pairs));
  }
  if (cuda_device_level_block_start_.Size() < static_cast<size_t>(max_pairs) + 1) {
    cuda_device_level_block_start_.ResizeDiscard(static_cast<size_t>(max_pairs) + 1);
  }
  // a complete tree's levels wider than the shared select: its arrays in global scratch (the final level's splits)
  const size_t final_splits = static_cast<size_t>(max_prefix_leaves) / 2;
  if (whole_tree && final_splits > static_cast<size_t>(kDeviceTreeSharedSplits) &&
      cuda_device_level_select_leaves_.Size() < final_splits) {
    cuda_device_level_select_leaves_.ResizeDiscard(final_splits);
    cuda_device_level_select_gains_.ResizeDiscard(final_splits);
    cuda_device_level_select_bits_.ResizeDiscard(2 * final_splits / 32);
    cuda_device_level_select_gaps_.ResizeDiscard(2 * final_splits);
  }
  const int chunks = whole_tree ? DeviceTreeChunks(max_pairs) : 1;
  if (chunks > 1 && cuda_device_level_chunk_states_.Size() < static_cast<size_t>(chunks)) {
    cuda_device_level_chunk_states_.ResizeDiscard(static_cast<size_t>(chunks));
  }
  cuda_data_partition_->EnsureDeviceLevelCapacity(max_prefix_leaves);
  cuda_best_split_finder_->EnsureDeviceLevelCapacity(scratch_pairs);
  cuda_histogram_constructor_->EnsureDeviceLevelCapacity(scratch_pairs);
  if (has_categorical_feature_ && (DeviceTreeRequested() || SelectiveDeviceTree())) {
    // the categorical list, slab and lengths of the widest level (PlanDeviceTreeChunks counted them); the
    // host level loop grows the same buffers only past these sizes
    size_t record_splits = 0;
    size_t level_splits = 0;
    DeviceTreeCatWorstCase(&record_splits, &level_splits);
    if (DeviceTreeRequested()) {
      if (cuda_batch_cat_bitset_.Size() < level_splits * batch_cat_bitset_stride_) {
        cuda_batch_cat_bitset_.ResizeDiscard(level_splits * batch_cat_bitset_stride_);
      }
      if (cuda_batch_cat_lens_.Size() < 2 * level_splits) {
        cuda_batch_cat_lens_.ResizeDiscard(2 * level_splits);
      }
    } else if (cuda_device_tree_cat_record_index_.Size() < level_splits) {
      cuda_device_tree_cat_record_index_.ResizeDiscard(level_splits);
    }
    if (cuda_batch_cat_bitset_inner_.Size() < level_splits * batch_cat_bitset_inner_stride_) {
      cuda_batch_cat_bitset_inner_.ResizeDiscard(level_splits * batch_cat_bitset_inner_stride_);
    }
    if (cuda_batch_cat_infos_.Size() < level_splits) {
      cuda_batch_cat_infos_.ResizeDiscard(level_splits);
      cuda_batch_cat_feats_.ResizeDiscard(level_splits);
    }
    if (cuda_device_tree_cat_split_index_.Size() < level_splits) {
      cuda_device_tree_cat_split_index_.ResizeDiscard(level_splits);
    }
  }
  device_levels_ready_ = true;
  return true;
}

void CUDASingleGPUTreeLearner::EnqueueDeviceLevels(CUDATree* tree, const CUDADeviceLevelConfig& cfg,
                                                   const int num_levels, const bool inline_all_map,
                                                   const bool final_map_only, const bool body,
                                                   const bool skip_final_leaf_map) {
  CHECK(!inline_all_map || cfg.whole_tree);
  CHECK(!body || cfg.r1_binding != 0);
  CHECK(!final_map_only || (cfg.whole_tree && inline_all_map));
  // one stream for the levels' chain (select, apply, pairs, construct, fix/subtract, find, sync): every launch
  // depends on the one before it, and a cross-stream hand-off costs a few microseconds per edge; the tree record
  // stays on the tree stream beside it
  cudaStream_t find_stream = cuda_best_split_finder_->find_stream();
  cudaStream_t apply_stream_saved = cuda_data_partition_->ExchangeApplyStream(find_stream);
  cudaStream_t hist_stream_saved = cuda_histogram_constructor_->ExchangeHistStream(find_stream);
  struct RestoreDeviceLevelStreams {
    CUDADataPartition* partition;
    CUDAHistogramConstructor* histogram;
    CUDABestSplitFinder* finder;
    cudaStream_t apply;
    cudaStream_t hist;
    ~RestoreDeviceLevelStreams() {
      histogram->SetDeviceLevelState(nullptr);
      histogram->SetDeviceTreeGraphParams(nullptr);
      finder->SetDeviceLevelState(nullptr);
      finder->SetDeviceTreeGraphParams(nullptr);
      finder->SetDeviceLevelSelect(nullptr);
      partition->ExchangeApplyStream(apply);
      histogram->ExchangeHistStream(hist);
    }
  } restore{cuda_data_partition_.get(), cuda_histogram_constructor_.get(), cuda_best_split_finder_.get(),
            apply_stream_saved, hist_stream_saved};
  const CUDADeviceLevelConfig* cfg_device = cuda_device_level_config_.RawDataReadOnly();
  const bool hist_indirect = cuda_histogram_constructor_->UseDeviceGraphIndirect();
  const bool finder_indirect = cuda_best_split_finder_->UseDeviceGraphIndirect(hist_indirect);
  const CUDADeviceLevelConfig* indirect_cfg = (hist_indirect || finder_indirect) ? cfg_device : nullptr;
  const CUDADeviceTreeGraphParams* graph_params = &cfg_device->tree_params;
  cuda_histogram_constructor_->SetDeviceTreeGraphParams(hist_indirect ? graph_params : nullptr);
  cuda_best_split_finder_->SetDeviceTreeGraphParams(finder_indirect ? graph_params : nullptr);
  if (cfg.r1_binding != 0) {
    EnqueueSelectiveDeviceLevels(cfg, body ? -1 : 0, num_levels);
    return;
  }
  CHECK_EQ(cfg.skip_tree_record, 0);
  cudaStream_t tree_stream = tree->tree_stream();
  CUDADeviceLevelState* dls = cfg.state;
  // ordered after the root level's search (its sync kernel ran on the find stream)
  LaunchDeviceLevelReset(cfg, 1, find_stream, indirect_cfg);
  cuda_histogram_constructor_->SetDeviceLevelState(dls, cfg.whole_tree != 0);
  cuda_best_split_finder_->SetDeviceLevelState(dls);
  // (non-quantized training: the level finder on hist_t histograms)
  const score_t* grad_scale = config_->use_quantized_grad ? cuda_gradient_discretizer_->grad_scale_ptr() : nullptr;
  const score_t* hess_scale = config_->use_quantized_grad ? cuda_gradient_discretizer_->hess_scale_ptr() : nullptr;
  // The prefix can select in the previous sync's last block; whole trees select in a standalone launch.
  bool select_ran = false;
  // the selective prefix records no tree on the device (nothing reads it;
  // the selective flow rebuilds the tree from its own records), so the tree stream never joins the levels
  const bool record_tree = cfg.skip_tree_record == 0;
  CHECK(record_tree || (!cfg.whole_tree && cfg.split_info_journal != nullptr));
  // categorical datasets (complete device tree): ApplyLevelBatched's per-level categorical work on the device. The
  // select lists the level's categorical splits; one kernel builds their bitsets into the slab and patches their
  // apply descriptors' default directions; the apply reads the inner bitsets there; the tree record appends both
  // bitsets by level (CUDATree::SplitLevel's kernel) at offsets summed on the device. The next level's bitset kernel
  // rewrites the slab after this level's record: it runs behind the next level's find, which waits for the record.
  const bool cat_levels = cfg.cat.infos != nullptr;
  CHECK(!cat_levels || (cfg.whole_tree && record_tree));
  CUDATreeCatLevel cat_level = {};
  if (cat_levels) {
    cat_level.bitset_slab = cfg.cat.bitset_slab;
    cat_level.bitset_stride = static_cast<size_t>(cfg.cat.bitset_stride);
    cat_level.bitset_inner_slab = cfg.cat.bitset_inner_slab;
    cat_level.bitset_inner_stride = static_cast<size_t>(cfg.cat.bitset_inner_stride);
    cat_level.lens = cfg.cat.lens;
  }
  for (int level = 0; level < num_levels; ++level) {
    const int max_splits = 1 << level;
    // the level's host decisions (after its search on this stream), then the apply and the tree record behind them
    if (!select_ran) {
      LaunchDeviceLevelSelect(cfg, level, max_splits, find_stream, 0, indirect_cfg);
    }
    if (cat_levels) {
      LaunchDeviceLevelCatBitsets(cfg, max_splits, find_stream, indirect_cfg);
    }
    if (record_tree) {
      CUDASUCCESS_OR_FATAL(cudaEventRecord(device_level_select_event_, find_stream));
      CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(tree_stream, device_level_select_event_, 0));
    }
    // (the apply's last block writes the children's descriptors and block map: DeviceLevelPairsBlock)
    cuda_data_partition_->LaunchDeviceLevelApply(max_splits, dls, cfg_device,
      !skip_final_leaf_map && inline_all_map && cfg.whole_tree && level + 1 == num_levels,
      final_map_only && level + 1 == num_levels, cfg.whole_tree != 0, /*joint_leaves=*/0,
      /*skip_gh_scatter=*/cfg.whole_tree && level + 1 == num_levels);
    if (record_tree) {
      tree->LaunchSplitLevelKernelsDevice(max_splits, &dls->live_num_splits, cat_levels ? &cat_level : nullptr);
      CUDASUCCESS_OR_FATAL(cudaEventRecord(tree_record_done_event_, tree_stream));
    }
    if (cfg.whole_tree && level + 1 == num_levels) {
      // The apply has produced the final partition and tree records. No final child histogram or best-split
      // search can affect a depth-bounded tree. Join the record stream before the single end-of-tree journal.
      CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(find_stream, tree_record_done_event_, 0));
      if (nccl_communicator_ != nullptr && cfg.global_leaf_num_data != nullptr &&
          cfg.nccl_sync_final_leaf_counts != 0) {
        // Reduce the final per-leaf row counts once on device (only when skip_host_cache is active;
        // when !skip_host_cache, SyncNCCLGlobalLeafCounts reduces exact counts from the split batch).
        const int max_final_leaves = std::min(1 << num_levels, config_->num_leaves);
        CUDASUCCESS_OR_FATAL(cudaEventRecord(nccl_caller_ready_event_, find_stream));
        CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(nccl_stream_, nccl_caller_ready_event_, 0));
        NCCLAllReduce<data_size_t>(
            cuda_data_partition_->cuda_leaf_num_data(),
            cfg.global_leaf_num_data,
            static_cast<size_t>(max_final_leaves),
            ncclInt32, ncclSum, nccl_communicator_, nccl_stream_);
        RecordNCCLTraffic(&nccl_meta_bytes_sent_,
                          static_cast<uint64_t>(max_final_leaves) * sizeof(data_size_t),
                          /*is_allreduce=*/true);
        CUDASUCCESS_OR_FATAL(cudaEventRecord(nccl_reduce_done_event_, nccl_stream_));
        CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(find_stream, nccl_reduce_done_event_, 0));
      }
      break;
    }
    if (nccl_communicator_ != nullptr && cfg.nccl_child_counts != nullptr) {
      // Non-constant-Hessian or weighted objectives: sync exact global child counts (2 * max_splits
      // ints) on nccl_stream_ before building pair descriptors and quantized bit widths.
      NCCLSyncDeviceLevelChildCounts(cfg.apply_descs, dls, max_splits, find_stream);
      LaunchDeviceLevelPairs(cfg, level, max_splits, find_stream, indirect_cfg);
    }
    // the children's search behind the apply, inside the scratch SetupDeviceLevels presized (a growth here would
    // reallocate under in-flight or captured kernels)
    CHECK_LE(max_splits, device_level_max_pairs_);
    const bool nccl_all_16bit = config_->use_quantized_grad &&
        (static_cast<uint64_t>(cfg.global_root_num_data) *
         static_cast<uint64_t>(cfg.num_grad_quant_bins) < 65536ULL);
    // cuda_plan key final_level_sub_in_find: on the final searched level of a complete quantized device_tree (no
    // descendant level reads the larger children's histograms), skip SubtractHistogram and CopyChangedNumBitHistogram
    // (only running FixHistogram on the smaller child when need-fix features exist) and compute parent - smaller on
    // the fly inside WarpFindBest
    // (FinalLevelSubInFindActive: only where no task of this tree runs in the block finder)
    const bool sub_in_find = cfg.whole_tree != 0 && level == num_levels - 2 && config_->use_quantized_grad &&
      cuda_best_split_finder_->FinalLevelSubInFindActive();
    const int chunks = cfg.num_chunks > 1 ? DeviceTreeChunks(max_splits) : 1;
    if (chunks > 1) {
      // pair chunking: the level's construct over all its pairs (no per-pair scratch), then per chunk of
      // cfg.chunk_pairs pairs the fix/subtract and the find, each reading the chunk's state (the pairs block wrote
      // its live pairs) and descriptors and reusing one chunk of scratch; the select reads every chunk's leaf entries
      CHECK_EQ(cfg.chunk_pairs, device_tree_chunk_pairs_);
      CHECK_LE(cfg.chunk_pairs, device_level_scratch_pairs_);
      CHECK_LE(chunks, cfg.num_chunks);
      cuda_histogram_constructor_->ConstructHistogramsForLevelOnly(cuda_hybrid_pair_descs_.RawDataReadOnly(),
                                                                   max_splits);
      if (nccl_communicator_ != nullptr) {
        NCCLReduceLevelHistogramsDevice(cuda_hybrid_pair_descs_.RawDataReadOnly(), dls,
                                        max_splits, nccl_all_16bit, find_stream);
      }
      // (the record reads the split leaves' best-split entries, which the first chunk's sync starts overwriting)
      cuda_best_split_finder_->WaitOnCatSlabConsumers(nullptr, tree_record_done_event_);
      for (int c = 0; c < chunks; ++c) {
        const int base = c * cfg.chunk_pairs;
        const int count = std::min(cfg.chunk_pairs, max_splits - base);
        const CUDADeviceLevelState* chunk_state = cfg.chunk_states + c;
        const CUDAHybridPairDescriptor* chunk_descs = cuda_hybrid_pair_descs_.RawDataReadOnly() + base;
        cuda_histogram_constructor_->SetDeviceLevelState(chunk_state, /*whole_tree=*/true);
        cuda_best_split_finder_->SetDeviceLevelState(chunk_state);
        if (device_bynode_active_) {
          // cuda_plan key device_bynode_masks: the chunk's children's masks into the chunk's row slots
          EnqueueDeviceBynodeChunkMasks(find_stream, level, base, count);
        }
        if (sub_in_find) {
          cuda_histogram_constructor_->FixOnlyHistogramsForLevel(chunk_descs, count);
        } else {
          cuda_histogram_constructor_->SubtractHistogramsForLevel(chunk_descs, count,
                                                                  /*any_pair_needs_bit_change_copy=*/true);
        }
        cuda_best_split_finder_->FindBestSplitsForLevel(chunk_descs, count, grad_scale, hess_scale,
                                                        /*gate_on_desc_counts=*/nccl_communicator_ != nullptr,
                                                        sub_in_find);
      }
      cuda_histogram_constructor_->SetDeviceLevelState(dls, /*whole_tree=*/true);
      cuda_best_split_finder_->SetDeviceLevelState(dls);
      if (nccl_communicator_ != nullptr && nccl_rs_active_this_tree_) {
        NCCLAllGatherLevelBestSplitsDevice(cuda_hybrid_pair_descs_.RawDataReadOnly(), dls,
                                           max_splits, find_stream);
      }
      select_ran = false;
      continue;
    }
    // cuda_plan key device_bynode_masks: the children's masks on the side stream, beside their construct
    if (device_bynode_active_) {
      EnqueueDeviceBynodeMasks(find_stream, level, max_splits);
    }
    if (nccl_communicator_ != nullptr) {
      cuda_histogram_constructor_->ConstructHistogramsForLevelOnly(
        cuda_hybrid_pair_descs_.RawDataReadOnly(), max_splits);
      NCCLReduceLevelHistogramsDevice(cuda_hybrid_pair_descs_.RawDataReadOnly(), dls,
                                      max_splits, nccl_all_16bit, find_stream);
      if (sub_in_find) {
        cuda_histogram_constructor_->FixOnlyHistogramsForLevel(
          cuda_hybrid_pair_descs_.RawDataReadOnly(), max_splits);
      } else {
        cuda_histogram_constructor_->SubtractHistogramsForLevel(
          cuda_hybrid_pair_descs_.RawDataReadOnly(), max_splits,
          /*any_pair_needs_bit_change_copy=*/true);
      }
    } else if (sub_in_find) {
      cuda_histogram_constructor_->ConstructHistogramsForLevelOnly(
        cuda_hybrid_pair_descs_.RawDataReadOnly(), max_splits);
      cuda_histogram_constructor_->FixOnlyHistogramsForLevel(
        cuda_hybrid_pair_descs_.RawDataReadOnly(), max_splits);
    } else {
      cuda_histogram_constructor_->ConstructHistogramsForLevel(
        cuda_hybrid_pair_descs_.RawDataReadOnly(), max_splits, /*max_num_data_in_smaller_leaf=*/0,
        /*any_pair_needs_bit_change_copy=*/true);
    }
    // (the record reads the split leaves' best-split entries, which this level's sync overwrites)
    cuda_best_split_finder_->WaitOnCatSlabConsumers(nullptr, tree_record_done_event_);
    JoinDeviceBynode();
    cuda_best_split_finder_->SetDeviceLevelSelect(!cfg.whole_tree && level + 1 < num_levels ? cfg_device : nullptr);
    cuda_best_split_finder_->FindBestSplitsForLevel(
      cuda_hybrid_pair_descs_.RawDataReadOnly(), max_splits, grad_scale, hess_scale,
      /*gate_on_desc_counts=*/nccl_communicator_ != nullptr, sub_in_find);
    if (nccl_communicator_ != nullptr && nccl_rs_active_this_tree_) {
      NCCLAllGatherLevelBestSplitsDevice(cuda_hybrid_pair_descs_.RawDataReadOnly(), dls,
                                         max_splits, find_stream);
    }
    select_ran = cuda_best_split_finder_->LastSyncRanSelect();
    cuda_best_split_finder_->SetDeviceLevelSelect(nullptr);
  }
}

// Selective trees. The unrolled levels (first_level 0, levels k < floor(log2 num_leaves), on which R1 cannot fail) are
// the former static prefix: the reset, the root's select, then per level its apply, its children's search and the next
// level's select (fused into the level's sync where the next level's leaves and splits fit its register-batched block,
// else a standalone launch). After the last one: nothing (the host tests R1 for the next level on the readback,
// TrainDeviceLevels), or, after a tree that went past the unrolled levels (selective_device_boundary_), the next
// level's select and the flag. A relaunched body (first_level < 0) starts with the apply of the level selected before
// it, reads its levels from the state, ends every level with the next level's select and the body with its flag
// (whether that select applied splits); its levels, at num_leaves / 2 worst-case pairs, take the live-pair
// fix/subtract launches (cuda_plan key device_tree_live_grid) where they pay. No level records a device tree.
void CUDASingleGPUTreeLearner::EnqueueSelectiveDeviceLevels(const CUDADeviceLevelConfig& cfg, const int first_level,
                                                            const int count) {
  cudaStream_t find_stream = cuda_best_split_finder_->find_stream();
  CUDADeviceLevelState* dls = cfg.state;
  const bool body = first_level < 0;
  CHECK(config_->use_quantized_grad);
  CHECK_EQ(cfg.whole_tree, 0);
  const CUDADeviceLevelConfig* cfg_device = cuda_device_level_config_.RawDataReadOnly();
  const bool hist_indirect = cuda_histogram_constructor_->UseDeviceGraphIndirect();
  const CUDADeviceLevelConfig* indirect_cfg =
    (hist_indirect || cuda_best_split_finder_->UseDeviceGraphIndirect(hist_indirect)) ? cfg_device : nullptr;
  if (!body) {
    // ordered after the root level's search (its sync kernel ran on the find stream)
    LaunchDeviceLevelReset(cfg, 1, find_stream, indirect_cfg);
  }
  // (a body's levels, num_leaves / 2 worst-case pairs, take the live-pair fix/subtract launches where they pay; the
  // unrolled levels keep the former prefix's launches)
  cuda_histogram_constructor_->SetDeviceLevelState(dls, /*whole_tree=*/body);
  cuda_best_split_finder_->SetDeviceLevelState(dls);
  const score_t* grad_scale = cuda_gradient_discretizer_->grad_scale_ptr();
  const score_t* hess_scale = cuda_gradient_discretizer_->hess_scale_ptr();
  const CUDAHybridPairDescriptor* descs = cuda_hybrid_pair_descs_.RawDataReadOnly();
  const int num_leaves = config_->num_leaves;
  if (!body) {
    LaunchDeviceLevelSelect(cfg, 0, 1, find_stream, 1, indirect_cfg);
  }
  for (int i = 0; i < count; ++i) {
    const int level = body ? -1 : first_level + i;
    const int max_splits = body ? num_leaves / 2 : SelectiveLevelMaxSplits(level);
    const int max_leaves = body ? num_leaves : SelectiveLevelMaxLeaves(level);
    const int next_splits = body ? num_leaves / 2 : SelectiveLevelMaxSplits(level + 1);
    const int next_leaves = body ? num_leaves : SelectiveLevelMaxLeaves(level + 1);
    // (the unrolled levels' last one has no select after it unless the boundary is tested on the device)
    const bool last_select = body || i + 1 < count || selective_device_boundary_;
    CHECK_LE(max_splits, device_level_max_pairs_);
    if (cfg.cat.infos != nullptr) {
      LaunchDeviceLevelCatBitsets(cfg, max_splits, find_stream, indirect_cfg);
    }
    // (the apply's first block writes the children's descriptors and block map: DeviceLevelPairsBlock); the partition
    // launch takes the joint worker bound of a root-start level (splits + gaps <= its leaves)
    cuda_data_partition_->LaunchDeviceLevelApply(max_splits, dls, cfg_device, /*write_leaf_map=*/false,
                                                 /*dl_map_only=*/false, /*whole_joint_grid_bound=*/true, max_leaves);
    const int chunks = cfg.num_chunks > 1 ? DeviceTreeChunks(max_splits) : 1;
    bool select_ran = false;
    if (chunks > 1) {
      // pair chunking (as EnqueueDeviceLevels): the construct over all pairs, then per chunk fix/subtract and find
      CHECK_EQ(cfg.chunk_pairs, device_tree_chunk_pairs_);
      CHECK_LE(cfg.chunk_pairs, device_level_scratch_pairs_);
      CHECK_LE(chunks, cfg.num_chunks);
      cuda_histogram_constructor_->ConstructHistogramsForLevelOnly(descs, max_splits);
      for (int c = 0; c < chunks; ++c) {
        const int base = c * cfg.chunk_pairs;
        const int pairs = std::min(cfg.chunk_pairs, max_splits - base);
        const CUDADeviceLevelState* chunk_state = cfg.chunk_states + c;
        cuda_histogram_constructor_->SetDeviceLevelState(chunk_state, /*whole_tree=*/body);
        cuda_best_split_finder_->SetDeviceLevelState(chunk_state);
        if (device_bynode_active_) {
          EnqueueDeviceBynodeChunkMasks(find_stream, level, base, pairs);
        }
        cuda_histogram_constructor_->SubtractHistogramsForLevel(descs + base, pairs,
                                                                /*any_pair_needs_bit_change_copy=*/true);
        cuda_best_split_finder_->FindBestSplitsForLevel(descs + base, pairs, grad_scale, hess_scale);
      }
      cuda_histogram_constructor_->SetDeviceLevelState(dls, /*whole_tree=*/body);
      cuda_best_split_finder_->SetDeviceLevelState(dls);
    } else {
      if (device_bynode_active_) {
        EnqueueDeviceBynodeMasks(find_stream, level, max_splits);
      }
      cuda_histogram_constructor_->ConstructHistogramsForLevel(descs, max_splits, /*max_num_data_in_smaller_leaf=*/0,
                                                               /*any_pair_needs_bit_change_copy=*/true);
      JoinDeviceBynode();
      // (the fused copy is the register-batched block: kDeviceLevelMaxPairs splits of 2 * kDeviceLevelMaxPairs leaves;
      // categorical levels use DeviceLevelSelectBlock in a standalone launch)
      const bool fuse = last_select && cfg.cat.infos == nullptr &&
        next_leaves <= 2 * kDeviceLevelMaxPairs && next_splits <= kDeviceLevelMaxPairs;
      cuda_best_split_finder_->SetDeviceLevelSelect(fuse ? cfg_device : nullptr);
      cuda_best_split_finder_->FindBestSplitsForLevel(descs, max_splits, grad_scale, hess_scale);
      select_ran = cuda_best_split_finder_->LastSyncRanSelect();
      cuda_best_split_finder_->SetDeviceLevelSelect(nullptr);
    }
    if (last_select && !select_ran) {
      LaunchDeviceLevelSelect(cfg, body ? -1 : level + 1, next_splits, find_stream, next_leaves, indirect_cfg);
    }
  }
  if (body || selective_device_boundary_) {
    LaunchDeviceLevelSegmentEnd(cfg, device_level_flag_device_, find_stream, indirect_cfg);
  }
}

bool CUDASingleGPUTreeLearner::LaunchDeviceLevelGraph(CUDATree* tree, const CUDADeviceLevelConfig& cfg,
                                                      const int num_levels, const bool inline_all_map,
                                                      const bool final_map_only, const bool body,
                                                      const bool skip_final_leaf_map) {
  // the pointers and per-tree launch shapes the captured launches bake in
  const bool hist_indirect = cuda_histogram_constructor_->UseDeviceGraphIndirect();
  const bool finder_indirect = cuda_best_split_finder_->UseDeviceGraphIndirect(hist_indirect);
  const bool indirect = hist_indirect || finder_indirect;
  std::vector<const void*> key;
  key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(num_levels)));
  key.push_back(static_cast<const void*>(tree->hybrid_graph_batch_splits()));
  key.push_back(indirect ? static_cast<const void*>(cuda_device_level_config_.RawDataReadOnly()) :
                           static_cast<const void*>(cfg.root_struct));
  key.push_back(indirect ? reinterpret_cast<const void*>(static_cast<uintptr_t>(1)) :
                           static_cast<const void*>(cfg.tree_leaf_value));
  key.push_back(static_cast<const void*>(cuda_hybrid_pair_descs_.RawDataReadOnly()));
  key.push_back(static_cast<const void*>(hybrid_pair_slots_.RawDataReadOnly()));
  // Sampled compact views may select a different decoder while retaining the same allocation and padded shape.
  key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(cuda_histogram_constructor_->compact_codec())));
  cuda_histogram_constructor_->DeviceLevelGraphKey(&key, (cfg.whole_tree || hist_indirect) ? &cfg.shape : nullptr);
  cuda_best_split_finder_->DeviceLevelGraphKey(&key, hist_indirect);
  cuda_data_partition_->DeviceLevelGraphKey(&key);
  if (cfg.r1_binding != 0) {
    // selective trees: the select captures cfg by value (the journal pointers, the chunks and the global select's
    // scratch), the body's end its mapped flag; the unrolled levels and the relaunched body are two graphs
    key.push_back(static_cast<const void*>(cfg.split_info_journal));
    key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(body ? 1 : 0)));
    key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(selective_device_boundary_ ? 1 : 0)));
    key.push_back(static_cast<const void*>(cfg.construct_block_start));
    key.push_back(static_cast<const void*>(cfg.select_leaves));
    key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(cfg.select_capacity)));
    key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(cfg.num_chunks)));
    key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(cfg.chunk_pairs)));
    key.push_back(static_cast<const void*>(cfg.chunk_states));
    key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(cfg.num_leaves_budget)));
    key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(cfg.max_depth)));
    key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(cfg.gap_block_dim)));
    key.push_back(static_cast<const void*>(device_level_flag_device_));
    key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(device_bynode_active_ ? 1 : 0)));
    if (cfg.cat.infos != nullptr) {
      key.push_back(static_cast<const void*>(cfg.cat.infos));
      key.push_back(static_cast<const void*>(cfg.cat.inner_features));
      key.push_back(static_cast<const void*>(cfg.cat.split_index));
      key.push_back(static_cast<const void*>(cfg.cat.record_index));
      key.push_back(static_cast<const void*>(cfg.cat.bitset_inner_slab));
      key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(cfg.cat.bitset_inner_stride)));
      key.push_back(static_cast<const void*>(cfg.cat.cat_inner_journal));
      key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(cfg.cat.cat_inner_stride)));
    }
    if (device_bynode_active_) {
      key.push_back(static_cast<const void*>(device_bynode_cfg_.sample));
      key.push_back(static_cast<const void*>(device_bynode_cfg_.task_inner_feature));
      key.push_back(static_cast<const void*>(device_bynode_cfg_.rows));
      key.push_back(static_cast<const void*>(device_bynode_cfg_.tasks));
      key.push_back(static_cast<const void*>(device_bynode_cfg_.keys));
      key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(device_bynode_cfg_.num_slots)));
      key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(device_bynode_cfg_.num_tasks)));
      key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(device_bynode_cfg_.max_tasks)));
      key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(device_bynode_cfg_.depth_stride)));
      key.push_back(static_cast<const void*>(device_bynode_cfg_.table));
    }
  }
  if (cfg.whole_tree) {
    // Append only: leave prefix keys and old field indices unchanged; map allocation is independent.
    key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(inline_all_map)));
    key.push_back(static_cast<const void*>(cuda_data_partition_->cuda_data_index_to_leaf_index()));
    // The final warm clear AND whole joint worker grid capture the real row extent, even on retained allocations.
    key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(num_data_)));
    // Append only for whole trees: preserve every old field index and the exact prefix tuple.
    key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(final_map_only)));
    // Select captures cfg BY VALUE; keep descriptor units identical to the new host receipt after a plan change.
    key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(cfg.gap_block_dim)));
    // The select kernel captures this value too, including when reset/reuse retains the same allocations.
    key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(cfg.num_leaves_budget)));
    // cuda_device_levels: the block map, the select's global scratch and the pair chunks (the chunk loop's
    // launches and the states the pairs block writes)
    key.push_back(static_cast<const void*>(cfg.construct_block_start));
    key.push_back(static_cast<const void*>(cfg.select_leaves));
    key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(cfg.num_chunks)));
    key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(cfg.chunk_pairs)));
    key.push_back(static_cast<const void*>(cfg.chunk_states));
    // cuda_plan key device_bynode_masks: the mask kernels and the buffers they capture
    key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(device_bynode_active_ ? 1 : 0)));
    if (!config_->use_quantized_grad) {
      // non-quantized training: the construct's instantiation (fixed point or float atomics, interleaved pairs)
      key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(
        cuda_histogram_constructor_->NonquantDeviceLevelKey())));
    }
    if (cfg.cat.infos != nullptr) {
      // categorical datasets: the list, slab and lengths the select and the bitset kernel capture, and the tree's
      // record buffers (the learner's arena: stable once presized)
      key.push_back(static_cast<const void*>(cfg.cat.infos));
      key.push_back(static_cast<const void*>(cfg.cat.inner_features));
      key.push_back(static_cast<const void*>(cfg.cat.split_index));
      key.push_back(static_cast<const void*>(cfg.cat.bitset_slab));
      key.push_back(static_cast<const void*>(cfg.cat.bitset_inner_slab));
      key.push_back(static_cast<const void*>(cfg.cat.lens));
      key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(cfg.cat.bitset_stride)));
      key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(cfg.cat.bitset_inner_stride)));
      key.push_back(static_cast<const void*>(cfg.cat.bin_to_value));
      key.push_back(static_cast<const void*>(cfg.cat.bin_offsets));
      tree->CategoricalRecordKey(&key);
    }
    if (device_bynode_active_) {
      key.push_back(static_cast<const void*>(device_bynode_cfg_.sample));
      key.push_back(static_cast<const void*>(device_bynode_cfg_.task_inner_feature));
      key.push_back(static_cast<const void*>(device_bynode_cfg_.rows));
      key.push_back(static_cast<const void*>(device_bynode_cfg_.keys));
      key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(device_bynode_cfg_.num_slots)));
      key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(device_bynode_cfg_.num_tasks)));
      key.push_back(static_cast<const void*>(device_bynode_cfg_.table));
    }
    // Append only: cuda_plan key seq_eval_score final-level map skip
    key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(skip_final_leaf_map)));
  }
  key.push_back(static_cast<const void*>(cfg.tree_leaf_value_zero));
  key.push_back(static_cast<const void*>(cfg.tree_leaf_weight));
  key.push_back(static_cast<const void*>(cfg.tree_leaf_parent));
  key.push_back(static_cast<const void*>(cfg.tree_leaf_depth));
  key.push_back(static_cast<const void*>(cfg.tree_leaf_count));
  if (!cuda_histogram_constructor_->DeviceLevelGraphCapturable()) {
    return false;  // the construct would rewrite this tree's compact view first (a per-tree state, not a launch)
  }
  cudaStream_t find_stream = cuda_best_split_finder_->find_stream();
  for (size_t i = 0; i < device_level_graphs_.size(); ++i) {
    if (device_level_graphs_[i]->key == key) {
      if (i + 1 != device_level_graphs_.size()) {
        std::rotate(device_level_graphs_.begin() + i, device_level_graphs_.begin() + i + 1, device_level_graphs_.end());
      }
      CUDASUCCESS_OR_FATAL(cudaGraphLaunch(device_level_graphs_.back()->exec, find_stream));
      // the host halves of the captured enqueue: the index buffers swap once per level
      cuda_data_partition_->SwapIndexBuffers(num_levels, /*end_gh_valid=*/!cfg.whole_tree);
      ++device_level_graph_hits_;
      if (FalcataDebug().diag && device_level_graph_hits_ + device_level_graph_misses_ == 64) {
        fprintf(stderr, "[hybrid-diag] device_level_graph: %d hits, %d misses in the first 64 trees (%d cached)\n",
                device_level_graph_hits_, device_level_graph_misses_, static_cast<int>(device_level_graphs_.size()));
      }
      return true;
    }
  }
  // Diagnostic-only evidence of which exact launch-key fields changed; never printed during timings.
  if (FalcataDebug().diag && cfg.whole_tree && !device_level_graphs_.empty()) {
    const auto& previous = device_level_graphs_.back()->key;
    for (size_t i = 0; i < std::min(key.size(), previous.size()); ++i) {
      if (key[i] != previous[i]) {
        fprintf(stderr, "[hybrid-diag] device_tree: graph key[%zu] %p -> %p\n", i, previous[i], key[i]);
      }
    }
  }
  // A selective prefix can enqueue directly. Only capture a key after seeing it recur, since sampled layouts can
  // change on every tree and would otherwise spend the miss budget capturing graphs that never replay.
  const size_t cache_limit = cfg.whole_tree ? 256 : 32;
  const bool selective = cfg.r1_binding != 0;
  auto candidate = selective_graph_candidates_.end();
  if (selective) {
    candidate = std::find(selective_graph_candidates_.begin(), selective_graph_candidates_.end(), key);
  }
  const bool new_key = candidate == selective_graph_candidates_.end();
  if (new_key) {
    ++device_level_graph_misses_;
  }
  const bool churning = device_level_graph_misses_ > 8 && device_level_graph_misses_ > device_level_graph_hits_;
  const bool update = FalcataPlan::Get().device_level_graph_update && !device_level_graph_update_failed_;
  if (!cfg.whole_tree && new_key && churning) {
    // per-tree keys keep changing (e.g. a sampled feature set every tree): the plain enqueue from here on
    device_level_graph_disabled_ = true;
    selective_graph_candidates_.clear();
    if (FalcataDebug().diag) {
      fprintf(stderr, "[hybrid-diag] device_level_graph: %d misses, %d hits: graphs off\n",
              device_level_graph_misses_, device_level_graph_hits_);
    }
    return false;
  }
  if (selective && new_key) {
    if (selective_graph_candidates_.size() >= cache_limit) {
      selective_graph_candidates_.erase(selective_graph_candidates_.begin());
    }
    selective_graph_candidates_.push_back(std::move(key));
    return false;
  }
  // Capture this tree's enqueue on dedicated non-blocking streams with thread-local capture mode so
  // sibling threads submitting work to the legacy default stream 0 never trigger
  // cudaErrorStreamCaptureImplicit ("operation would make the legacy stream depend on a capturing
  // blocking stream", #1534). The instantiated graph is uploaded and launched on find_stream below.
  EnsureDeviceLevelCaptureStreams();
  std::unique_ptr<DeviceLevelGraph> graph(new DeviceLevelGraph());
  graph->key = key;
  {
    cudaStream_t capture_stream = device_level_capture_stream_;
    cudaStream_t capture_tree_stream = device_level_capture_tree_stream_;
    cudaStream_t saved_find_stream = cuda_best_split_finder_->ExchangeFindStream(capture_stream);
    cudaStream_t saved_tree_stream = tree->ExchangeTreeStream(capture_tree_stream);
    struct RestoreCaptureStreams {
      CUDABestSplitFinder* finder;
      CUDATree* tree_ptr;
      cudaStream_t find;
      cudaStream_t tree_s;
      ~RestoreCaptureStreams() {
        finder->ExchangeFindStream(find);
        tree_ptr->ExchangeTreeStream(tree_s);
      }
    } restore_capture{cuda_best_split_finder_.get(), tree, saved_find_stream, saved_tree_stream};
    ScopedCUDAGraphCaptureLock capture_lock(gpu_device_id_);
    CUDASUCCESS_OR_FATAL(cudaStreamBeginCapture(capture_stream, cudaStreamCaptureModeThreadLocal));
    try {
      EnqueueDeviceLevels(tree, cfg, num_levels, inline_all_map, final_map_only, body, skip_final_leaf_map);
    } catch (...) {
      // End even an invalidated capture before the next tree can use these streams.
      cudaGraph_t abandoned = nullptr;
      (void)cudaStreamEndCapture(capture_stream, &abandoned);
      if (abandoned != nullptr) {
        (void)cudaGraphDestroy(abandoned);
      }
      throw;
    }
    CUDASUCCESS_OR_FATAL(cudaStreamEndCapture(capture_stream, &graph->graph));
  }
  if (FalcataDebug().diag && cfg.whole_tree && inline_all_map && !skip_final_leaf_map) {
    // Validate the actual captured memset extent and FULL-completion edges, including with PDL enabled.
    // Graph support already requires CUDA>=12.4, including the edge-data query API (no lossy legacy query).
#if CUDART_VERSION >= 13000
    const auto get_edges = cudaGraphGetEdges;
#else
    const auto get_edges = cudaGraphGetEdges_v2;
#endif
    size_t node_count = 0;
    size_t edge_count = 0;
    CUDASUCCESS_OR_FATAL(cudaGraphGetNodes(graph->graph, nullptr, &node_count));
    CUDASUCCESS_OR_FATAL(get_edges(graph->graph, nullptr, nullptr, nullptr, &edge_count));
    std::vector<cudaGraphNode_t> nodes(node_count), from(edge_count), to(edge_count);
    std::vector<cudaGraphEdgeData> edges(edge_count);
    CUDASUCCESS_OR_FATAL(cudaGraphGetNodes(graph->graph, nodes.data(), &node_count));
    CUDASUCCESS_OR_FATAL(get_edges(graph->graph, from.data(), to.data(), edges.data(), &edge_count));
    int clears = 0;
    for (const cudaGraphNode_t node : nodes) {
      cudaGraphNodeType type;
      CUDASUCCESS_OR_FATAL(cudaGraphNodeGetType(node, &type));
      if (type != cudaGraphNodeTypeMemset) {
        continue;
      }
      cudaMemsetParams params = {};
      CUDASUCCESS_OR_FATAL(cudaGraphMemsetNodeGetParams(node, &params));
      if (params.dst != cuda_data_partition_->cuda_data_index_to_leaf_index()) {
        continue;
      }
      const size_t bytes = params.width * params.height * params.elementSize;
      CHECK_EQ(bytes, static_cast<size_t>(num_data_) * sizeof(int));
      CHECK_EQ(params.value, 0u);
      int incoming = 0;
      int outgoing = 0;
      for (size_t i = 0; i < edge_count; ++i) {
        if (from[i] == node || to[i] == node) {
          CHECK_EQ(static_cast<int>(edges[i].type), static_cast<int>(cudaGraphDependencyTypeDefault));
          CHECK_EQ(static_cast<int>(edges[i].from_port), 0);
          CHECK_EQ(static_cast<int>(edges[i].to_port), 0);
          incoming += to[i] == node ? 1 : 0;
          outgoing += from[i] == node ? 1 : 0;
        }
      }
      CHECK_GT(incoming, 0);
      CHECK_GT(outgoing, 0);
      ++clears;
      fprintf(stderr, "[hybrid-diag] device_tree_warm_clear_graph: bytes=%zu incoming_full=%d outgoing_full=%d\n",
              bytes, incoming, outgoing);
    }
    CHECK_EQ(clears, 1);
  }
  // cuda_plan key device_level_graph_update: whole-tree keys that keep changing (a sampled feature set every tree)
  // retarget the least recently used exec to this capture in place: the same launches and parameters as a new
  // instantiation, without its instantiate, upload and destroy. A topology change fails the update: instantiate.
  if (cfg.whole_tree && update && churning && !device_level_graphs_.empty()) {
    DeviceLevelGraph* lru = device_level_graphs_.front().get();
    cudaGraphExecUpdateResultInfo info = {};
    const cudaError_t updated = cudaGraphExecUpdate(lru->exec, graph->graph, &info);
    if (updated == cudaSuccess) {
      ++device_level_graph_update_hits_;
      std::swap(lru->graph, graph->graph);
      lru->key.swap(graph->key);
      std::rotate(device_level_graphs_.begin(), device_level_graphs_.begin() + 1, device_level_graphs_.end());
      CUDASUCCESS_OR_FATAL(cudaGraphLaunch(lru->exec, find_stream));
      return true;  // graph (the old capture) is destroyed here
    }
    // only a refused update (cudaErrorGraphExecUpdateFailure: the capture's topology or node parameters do not fit
    // this exec) falls back to a new instantiation; any other error (an invalid argument, a fault from earlier queued
    // work) is fatal
    if (updated != cudaErrorGraphExecUpdateFailure) {
      CUDASUCCESS_OR_FATAL(updated);
    }
    cudaGetLastError();  // clear the refusal: instantiate below
    device_level_graph_update_last_refusal_ = static_cast<int>(info.result);
    if (FalcataDebug().diag) {
      fprintf(stderr, "[hybrid-diag] device_level_graph_update: refused result=%d (cudaGraphExecUpdateResult)\n",
              static_cast<int>(info.result));
    }
    // topologies that keep changing: no more update attempts
    ++device_level_graph_update_misses_;
    device_level_graph_update_failed_ = device_level_graph_update_misses_ > 8 &&
      device_level_graph_update_misses_ > device_level_graph_update_hits_;
  }
  CUDASUCCESS_OR_FATAL(cudaGraphInstantiate(&graph->exec, graph->graph, 0));
  CUDASUCCESS_OR_FATAL(cudaGraphUpload(graph->exec, find_stream));
  CUDASUCCESS_OR_FATAL(cudaGraphLaunch(graph->exec, find_stream));
  if (selective) {
    // A recurring key would have replayed under eager capture. Count it toward the same churn budget.
    ++device_level_graph_hits_;
    selective_graph_candidates_.erase(candidate);
  }
  if (device_level_graphs_.size() >= cache_limit) {
    device_level_graphs_.erase(device_level_graphs_.begin());
  }
  device_level_graphs_.push_back(std::move(graph));
  return true;
}

CUDASingleGPUTreeLearner::DeviceLevelGraph::~DeviceLevelGraph() {
  if (exec != nullptr) {
    cudaGraphExecDestroy(exec);
  }
  if (graph != nullptr) {
    cudaGraphDestroy(graph);
  }
}

int CUDASingleGPUTreeLearner::TrainDeviceLevels(CUDATree* tree, const int num_levels,
                                                std::vector<HybridPendingPair>* pairs, const bool record_split_infos) {
  global_timer.Start("CUDASingleGPUTreeLearner::TrainDeviceLevels");
  struct EndDeviceBynodeGuard {
    CUDASingleGPUTreeLearner* self;
    ~EndDeviceBynodeGuard() {
      if (self->device_bynode_active_) {
        // every mask kernel joined the find stream inside the levels (unrolled, R1 bodies and R3 bodies);
        // any host tail or next tree's fallback draws on the host
        self->EndDeviceBynode();
      }
    }
  } bynode_guard{this};
  cudaStream_t find_stream = cuda_best_split_finder_->find_stream();
  // the tree's column sources (the per-tree compact or packed view), as SplitLevelBatched reads them per split.
  // Cache across trees when the active CUDAColumnData view generation is unchanged (e.g. feature_fraction == 1.0).
  const CUDAColumnData* active_col_data = cuda_data_partition_->cuda_column_data();
  const uint64_t col_gen = active_col_data != nullptr ? active_col_data->column_view_generation() : 0;
  if (!device_level_feature_source_valid_ ||
      device_level_feature_source_col_data_ != active_col_data ||
      device_level_feature_source_gen_ != col_gen) {
    cuda_data_partition_->BuildDeviceLevelFeatureSource(&host_device_level_feature_source_);
    CopyFromHostToCUDADeviceAsync<CUDAHybridGraphFeatureSource>(
      cuda_device_level_feature_source_.RawData(), host_device_level_feature_source_.data(),
      host_device_level_feature_source_.size(), find_stream, __FILE__, __LINE__);
    device_level_feature_source_col_data_ = active_col_data;
    device_level_feature_source_gen_ = col_gen;
    device_level_feature_source_valid_ = true;
  }
  CUDADeviceLevelState* dls = cuda_device_level_state_.RawData();
  CUDADeviceLevelConfig& cfg = host_device_level_config_;
  std::memset(&cfg, 0, sizeof(cfg));
  cfg.state = dls;
  cfg.leaf_best_split_info = cuda_best_split_finder_->leaf_best_split_info_ptr(0);
  cfg.root_struct = cuda_smaller_leaf_splits_->GetCUDAStruct();
  cfg.whole_tree = DeviceTreeRequested() ? 1 : 0;
  // (non-quantized trees keep the root output of the one-sync flow, which reads the root sums back only for a stump:
  // the first split records internal_value[0] = 0, as that flow and the graph loop it replaced wrote it)
  // Only pass root-init pointers to DeviceLevelResetKernel when the tree deferred root initialization, so
  // an already-initialized root is never overwritten even if deferred root init is decoupled from DeviceTreeRequested.
  const bool reset_root = cfg.whole_tree && !record_split_infos && !tree->root_initialized();
  cfg.tree_leaf_value = (config_->use_quantized_grad && nccl_communicator_ == nullptr)
                            ? tree->cuda_leaf_value_ref()
                            : nullptr;
  cfg.tree_leaf_value_zero = (reset_root && !config_->use_quantized_grad) ? tree->cuda_leaf_value_ref() : nullptr;
  cfg.tree_leaf_weight = reset_root ? tree->cuda_leaf_weight_ref() : nullptr;
  cfg.tree_leaf_parent = reset_root ? tree->cuda_leaf_parent_ref() : nullptr;
  cfg.tree_leaf_depth = reset_root ? tree->cuda_leaf_depth_ref() : nullptr;
  cfg.tree_leaf_count = reset_root ? tree->cuda_leaf_count_ref() : nullptr;
  cfg.leaf_num_data = cuda_data_partition_->cuda_leaf_num_data();
  cfg.leaf_data_start = cuda_data_partition_->cuda_leaf_data_start();
  cfg.tree_batch_splits = tree->hybrid_graph_batch_splits();
  cfg.apply_descs = cuda_data_partition_->device_level_apply_descs();
  cfg.pair_descs = cuda_hybrid_pair_descs_.RawData();
  cfg.pair_slots = hybrid_pair_slots_.RawData();
  cfg.feature_meta = cuda_device_level_feature_meta_.RawDataReadOnly();
  cfg.feature_source = cuda_device_level_feature_source_.RawDataReadOnly();
  CHECK(record_split_infos || cuda_device_level_real_thresholds_.Size() > 0);
  cfg.real_thresholds = record_split_infos ? nullptr : cuda_device_level_real_thresholds_.RawDataReadOnly();
  cfg.journal = cuda_device_level_journal_.RawData();
  cfg.max_depth = GrowthMaxDepth();
  cfg.num_leaves_budget = config_->num_leaves;
  cfg.construct_block_start = cuda_device_level_block_start_.RawData();
  // selective trees (record_split_infos): the levels up to the first binding level, R1 tested on the device;
  // num_levels unrolled, the buffers sized for capacity_levels (any level of the tree)
  const bool selective = record_split_infos;
  const int capacity_levels = selective ? SelectiveCapacityLevels() : num_levels;
  if ((cfg.whole_tree || selective) && (1 << (capacity_levels - 1)) > kDeviceTreeSharedSplits) {
    // the levels wider than the shared select (SetupDeviceLevels sized the scratch for the final level; a selective
    // tree's levels hold at most num_leaves <= 2^num_levels leaves)
    CHECK_GE(cuda_device_level_select_leaves_.Size(), static_cast<size_t>(1) << (capacity_levels - 1));
    cfg.select_leaves = cuda_device_level_select_leaves_.RawData();
    cfg.select_gains = cuda_device_level_select_gains_.RawData();
    cfg.select_split_bits = cuda_device_level_select_bits_.RawData();
    cfg.select_gaps = cuda_device_level_select_gaps_.RawData();
    cfg.select_capacity = 1 << (capacity_levels - 1);
  }
  // pair chunking (PlanDeviceTreeChunks): the chunks of the widest search; narrower levels use the first ones
  cfg.num_chunks = cfg.whole_tree || selective ? DeviceTreeChunks(device_level_max_pairs_) : 1;
  if (cfg.num_chunks > 1) {
    CHECK_GE(cuda_device_level_chunk_states_.Size(), static_cast<size_t>(cfg.num_chunks));
    cfg.chunk_states = cuda_device_level_chunk_states_.RawData();
    cfg.chunk_pairs = device_tree_chunk_pairs_;
  }
  // selective trees: the applied splits' best-split records, for the selective records (TrainSelectiveDevicePrefix
  // sized them for num_leaves - 1 splits before the root search). Under selective_r3_device, R1 journals split infos
  // (and categorical inner thresholds) straight into R3's record buffers so the R1 -> R3 handoff needs zero copy.
  const int max_prefix_splits = std::min((1 << capacity_levels) - 1, config_->num_leaves - 1);
  const int cat_inner_stride = has_categorical_feature_ ? cuda_best_split_finder_->max_num_categories_in_split() : 0;
  const bool r3_device = selective && SelectiveR3DeviceUsable() && r3_live_flag_device_ != nullptr &&
                         r3_live_rec_info_.Size() >= static_cast<size_t>(max_prefix_splits) &&
                         (cat_inner_stride <= 0 ||
                          r3_live_rec_cat_inner_.Size() >=
                              static_cast<size_t>(max_prefix_splits) * static_cast<size_t>(cat_inner_stride));
  // categorical datasets: complete device trees presize the device tree record and real+inner slabs; selective device
  // trees skip the device tree record / real-value bitset and instead snapshot inner thresholds per record for
  // host SelectiveFinalize.
  const bool cat_tree = has_categorical_feature_;
  if (cat_tree) {
    CHECK(cfg.whole_tree || selective);
    CHECK_EQ(device_tree_cat_gate_, 1);
    size_t record_splits = 0;
    size_t level_splits = 0;
    DeviceTreeCatWorstCase(&record_splits, &level_splits);
    CHECK_GE(cuda_batch_cat_infos_.Size(), level_splits);
    CHECK_GE(cuda_device_tree_cat_split_index_.Size(), level_splits);
    CHECK_GE(cuda_batch_cat_bitset_inner_.Size(), level_splits * batch_cat_bitset_inner_stride_);
    cfg.cat.infos = cuda_batch_cat_infos_.RawData();
    cfg.cat.inner_features = cuda_batch_cat_feats_.RawData();
    cfg.cat.split_index = cuda_device_tree_cat_split_index_.RawData();
    cfg.cat.bitset_inner_slab = cuda_batch_cat_bitset_inner_.RawData();
    cfg.cat.bitset_inner_stride = static_cast<int>(batch_cat_bitset_inner_stride_);
    if (cfg.whole_tree) {
      CHECK_GE(cuda_batch_cat_lens_.Size(), 2 * level_splits);
      CHECK_GE(cuda_batch_cat_bitset_.Size(), level_splits * batch_cat_bitset_stride_);
      tree->ReserveCategoricalRecord(record_splits * batch_cat_bitset_stride_,
                                     record_splits * batch_cat_bitset_inner_stride_);
      cfg.cat.bitset_slab = cuda_batch_cat_bitset_.RawData();
      cfg.cat.lens = cuda_batch_cat_lens_.RawData();
      cfg.cat.bitset_stride = static_cast<int>(batch_cat_bitset_stride_);
      cfg.cat.bin_to_value = cuda_categorical_bin_to_value_.RawDataReadOnly();
      cfg.cat.bin_offsets = cuda_categorical_bin_offsets_.RawDataReadOnly();
    } else {
      CHECK_GE(cuda_device_tree_cat_record_index_.Size(), level_splits);
      cfg.cat.record_index = cuda_device_tree_cat_record_index_.RawData();
      if (cat_inner_stride > 0) {
        const size_t need_cat = static_cast<size_t>(max_prefix_splits) * static_cast<size_t>(cat_inner_stride);
        CHECK_GE(cuda_selective_prefix_cat_inner_.Size(), need_cat);
        CHECK_GE(pinned_selective_prefix_cat_inner_count_, need_cat);
        cfg.cat.cat_inner_journal = r3_device ? r3_live_rec_cat_inner_.RawData()
                                              : cuda_selective_prefix_cat_inner_.RawData();
        cfg.cat.cat_inner_stride = cat_inner_stride;
      }
    }
  }
  if (selective) {
    CHECK(!cfg.whole_tree);
    CHECK_EQ(max_prefix_splits, config_->num_leaves - 1);
    CHECK_GE(cuda_selective_prefix_split_infos_.Size(), static_cast<size_t>(max_prefix_splits));
    CHECK_GE(pinned_selective_prefix_split_infos_count_, static_cast<size_t>(max_prefix_splits));
    cfg.split_info_journal = r3_device ? r3_live_rec_info_.RawData() : cuda_selective_prefix_split_infos_.RawData();
    cfg.r1_binding = 1;
    // no device tree record (the selective flow rebuilds the tree from its own records)
    cfg.skip_tree_record = 1;
    if (r3_device) {
      // always test level U's boundary on device so binding trees hand off to R3 with zero speculative readback
      selective_device_boundary_ = true;
    }
  }
  // No current-tree host tail exists for a completed whole tree. Plain unweighted L2 never renews its
  // outputs, and its next BeforeTrain rebuilds root counts/start/bits before any host search. All other
  // modes retain full child statistics; GPU split-info storage/production and full journal replay stay intact.
  // cuda_plan key device_tree_lean_end: every objective boosted on the device, not only constant-hessian L2 (the
  // skipped cache is read only by host searches/tails and the host RenewTreeOutput, which CHECK it; the device renewal
  // of L1 / quantile / MAPE reads the device leaf windows), with weights and under row bagging. Trees of two or more
  // levels only: a one-level tree (a stump shape, max_depth 1) measured slower on the lean end (fraud stumps, binary:
  // 0.090 -> 0.094 ms per tree, same binary, 1000 rounds); it keeps the full tree end (constant-hessian L2 as before).
  // Categorical trees too (P5): their record is the device tree's own (ReplayDeviceCategoricalRecord, ToHost), and
  // without the lean end they would also lose the final level's inline leaf map (a full map pass per tree instead).
  const bool lean_end = FalcataPlan::Get().device_tree_lean_end && num_levels >= 2;
  bool skip_host_cache = cfg.whole_tree && config_->boosting == "gbdt" &&
    (lean_end || (config_->objective == "regression" && share_state_->is_constant_hessian)) &&
    boosting_on_cuda_ && (lean_end || train_data_->metadata().weights() == nullptr) &&
    config_->use_quantized_grad && vec_num_targets_ <= 1 &&
    fp_merge_state_ == nullptr && !forest_slot_ &&
    config_->data_sample_strategy == "bagging" && !config_->bagging_by_query &&
    // device_tree_lean_end: under row bagging too (the bag is partitioned on the device; the cache is not read)
    (lean_end ||
     (config_->bagging_freq == 0 && config_->bagging_fraction == 1.0 && config_->pos_bagging_fraction == 1.0 &&
      config_->neg_bagging_fraction == 1.0 && !cuda_data_partition_->use_bagging())) &&
    !effective_quant_train_renew_leaf_ && !config_->linear_tree &&
    (!select_features_by_node_ || device_bynode_active_) &&
    config_->interaction_constraints_vector.empty() && config_->monotone_constraints.empty() &&
    !use_monotone_constraints_ && config_->monotone_penalty == 0.0 && config_->feature_contri.empty() &&
    config_->cegb_penalty_split == 0.0 && config_->cegb_penalty_feature_lazy.empty() &&
    config_->cegb_penalty_feature_coupled.empty() && config_->forcedsplits_filename.empty() &&
    (forced_split_json_ == nullptr || forced_split_json_->is_null()) &&
    !FalcataDebug().debug && !FalcataDebug().dump;
#ifdef DEBUG
  skip_host_cache = false;  // CheckSplitValid consumes the host statistics/windows.
#endif  // DEBUG
  // Same conservative whole-L2 subset as V10; one mode feeds capture identity and both enqueue routes.
  // cuda_plan key device_tree_lean_end: a row bag's windows too (the tree-end full pass writes the same in-bag rows)
  const bool all_rows_root = cuda_data_partition_->root_num_data() == num_data_;
  const bool inline_all_map = skip_host_cache && nccl_communicator_ == nullptr &&
    (all_rows_root || lean_end) &&
    cuda_data_partition_->cuda_data_index_to_leaf_index() != nullptr;
  cfg.gap_block_dim = CUDADataPartition::DeviceLevelGapBlockDim();
  cfg.min_data_in_leaf = static_cast<data_size_t>(config_->min_data_in_leaf);
  cfg.min_sum_hessian_in_leaf = config_->min_sum_hessian_in_leaf;
  // EnqueueLevelBestSplitSearch's skip_unsplittable gate (no forced splits reach the prefix)
  cfg.skip_unsplittable = (FalcataPlan::Get().skip_unsplittable && config_->forcedsplits_filename.empty() &&
    (forced_split_json_ == nullptr || forced_split_json_->is_null())) ? 1 : 0;
  cfg.num_grad_quant_bins = cuda_histogram_constructor_->DeviceLevelNumGradQuantBins();
  cfg.construct_min_grid_dim_y = cuda_histogram_constructor_->DeviceLevelConstructMinGridDimY();
  cfg.construct_min_rows_per_thread = CUDAHistogramConstructor::BatchConstructMinRowsPerThread();
  cfg.construct_saturation_floor = CUDAHistogramConstructor::BatchConstructSaturationFloor();
  cuda_histogram_constructor_->DeviceLevelConstructShape(&cfg.shape);
  // (the non-quantized dense kernel has no rows-per-thread floor: each block row takes its pair's grid share)
  cfg.level_row_blocks = config_->use_quantized_grad && (cfg.shape.pair_mode == 0 ?
    FalcataPlan::Get().dense_level_row_blocks : FalcataPlan::Get().level_row_blocks) ? 1 : 0;
  // Multi-GPU (NCCL) device-driven tree state: pre-allocate all collective staging buffers
  // for the widest level before enqueueing so no level ever reallocates or stalls mid-tree.
  const int max_final_leaves = std::min(1 << num_levels, config_->num_leaves);
  if (nccl_communicator_ != nullptr) {
    cfg.is_nccl = 1;
    cfg.nccl_sync_final_leaf_counts = skip_host_cache ? 1 : 0;
    cfg.global_root_num_data = global_num_data_in_leaf_[0];
    if (cuda_nccl_global_leaf_counts_.Size() < static_cast<size_t>(max_final_leaves)) {
      SynchronizeCUDAStream(nccl_stream_, __FILE__, __LINE__);
      cuda_nccl_global_leaf_counts_.Resize(static_cast<size_t>(max_final_leaves));
    }
    cfg.global_leaf_num_data = cuda_nccl_global_leaf_counts_.RawData();
    const bool need_exact_child_counts =
        !(share_state_->is_constant_hessian && train_data_->metadata().weights() == nullptr);
    if (need_exact_child_counts) {
      const size_t child_cnt_need = static_cast<size_t>(2) * static_cast<size_t>(device_level_max_pairs_);
      if (cuda_nccl_child_counts_buf_.Size() < child_cnt_need) {
        SynchronizeCUDAStream(nccl_stream_, __FILE__, __LINE__);
        cuda_nccl_child_counts_buf_.Resize(child_cnt_need);
      }
      cfg.nccl_child_counts = cuda_nccl_child_counts_buf_.RawData();
    }
    const bool hist_fp32 = !config_->use_quantized_grad && cuda_histogram_constructor_->hist_fp32();
    const bool nccl_all_16bit = config_->use_quantized_grad &&
        (static_cast<uint64_t>(cfg.global_root_num_data) *
         static_cast<uint64_t>(cfg.num_grad_quant_bins) < 65536ULL);
    const size_t bins_unit = nccl_rs_active_this_tree_
        ? static_cast<size_t>(nccl_num_ranks_) * static_cast<size_t>(nccl_rs_slice_bins_)
        : static_cast<size_t>(nccl_reduce_num_bins_ > 0 ? nccl_reduce_num_bins_ : num_total_bin_);
    const size_t max_total_bins = static_cast<size_t>(device_level_max_pairs_) * bins_unit;
    const size_t required_doubles =
        config_->use_quantized_grad
            ? (nccl_all_16bit ? (max_total_bins + 1) / 2 : max_total_bins)
            : (hist_fp32 ? max_total_bins : max_total_bins * 2);
    if (cuda_nccl_reduce_buf_.Size() < required_doubles) {
      SynchronizeCUDAStream(nccl_stream_, __FILE__, __LINE__);
      cuda_nccl_reduce_buf_.Resize(required_doubles);
    }
    if (nccl_rs_active_this_tree_) {
      const size_t send_slots = static_cast<size_t>(2) * static_cast<size_t>(device_level_max_pairs_);
      const size_t recv_slots = send_slots * static_cast<size_t>(nccl_num_ranks_);
      if (cuda_nccl_split_send_buf_.Size() < send_slots ||
          cuda_nccl_split_recv_buf_.Size() < recv_slots) {
        SynchronizeCUDAStream(nccl_stream_, __FILE__, __LINE__);
        if (cuda_nccl_split_send_buf_.Size() < send_slots) {
          cuda_nccl_split_send_buf_.Resize(send_slots);
        }
        if (cuda_nccl_split_recv_buf_.Size() < recv_slots) {
          cuda_nccl_split_recv_buf_.Resize(recv_slots);
        }
      }
    }
  }
  // cuda_plan key device_graph_indirect: populate per-tree runtime scalars uploaded with cfg
  cuda_histogram_constructor_->FillDeviceTreeGraphParams(&cfg.tree_params, cfg.shape);
  cuda_best_split_finder_->FillDeviceTreeGraphParams(&cfg.tree_params);
  // the apply's pairs block reads the config from device memory (stream-ordered before the levels; the host copy
  // stays alive in the learner)
  CopyFromHostToCUDADeviceAsync<CUDADeviceLevelConfig>(cuda_device_level_config_.RawData(), &cfg, 1, find_stream,
                                                       __FILE__, __LINE__);
  // Reserve the whole tree's final slab and maximum count prefix before growth can be in flight. These bytes
  // are copied outside capture; the pooled slab is stable through ToHost, and the growth fence covers the DMA.
  size_t end_slab_bytes = 0;
  size_t end_counts_offset = 0;
  bool prefetch_tree_end = false;
  const FalcataPlan& end_plan = FalcataPlan::Get();
  if (cfg.whole_tree && end_plan.final_readback_first && end_plan.readback_kernel && AsyncTreeStart() &&
      nccl_communicator_ == nullptr && vec_num_targets_ <= 1 && !config_->linear_tree &&
      !(config_->use_quantized_grad && effective_quant_train_renew_leaf_)) {
    end_slab_bytes = CUDATree::PooledDeviceBufferSize(config_->num_leaves);
    end_counts_offset = (end_slab_bytes + 255) / 256 * 256;
    const size_t max_count_bytes = static_cast<size_t>(config_->num_leaves) * sizeof(data_size_t);
    if (cuda_tree_pool_buffer_.Size() >= end_slab_bytes &&
        tree->cuda_threshold() == reinterpret_cast<const double*>(cuda_tree_pool_buffer_.RawDataReadOnly())) {
      prefetch_tree_end = EnsureReadbackStaging(end_counts_offset + max_count_bytes);
    }
  }
  // Count staging must already be reserved: the validated journal + exact final counts own all repair metadata.
  // No intermediate readback, new DMA/kernel, plan key or speculative host readiness is introduced.
  const bool final_map_only = inline_all_map && all_rows_root && prefetch_tree_end && end_plan.final_map_only &&
    end_plan.skip_empty_tail;
  const bool skip_final_leaf_map = seq_eval_score_active_ && cfg.whole_tree;
  // cuda_plan key device_level_graph: capture or replay the levels as one cached CUDA graph when the layout pays;
  // otherwise enqueue the levels directly.
  bool launched = false;
  if (FalcataPlan::Get().device_level_graph && !ForestSlotShared() && !device_level_graph_disabled_ &&
      nccl_communicator_ == nullptr) {
    launched = LaunchDeviceLevelGraph(tree, cfg, num_levels, inline_all_map, final_map_only,
                                      /*body=*/false, skip_final_leaf_map);
  }
  if (!launched) {
    EnqueueDeviceLevels(tree, cfg, num_levels, inline_all_map, final_map_only,
                        /*body=*/false, skip_final_leaf_map);
  }
  if (reset_root) {
    // DeviceLevelResetKernel wrote leaf_value[0], leaf_weight[0], and leaf_parent[0]
    // inside the device-level launch/graph.
    tree->MarkRootInitializedOnDevice();
  }
  const int max_total_splits = max_prefix_splits;
  bool active_prefix_readback = false;
  if (prefetch_tree_end) {
    // Same canonical whole/full-root subset; keep every V9 staging/producer/fence guard.
    // Launch OUTSIDE capture, behind its final apply/record join, on the existing find stream.
    if (inline_all_map) {
      active_prefix_readback = tree->LaunchActiveSlabReadback(readback_staging_device_, readback_staging_bytes_,
        cuda_data_partition_->cuda_leaf_num_data(), cuda_device_level_journal_.RawDataReadOnly(),
        max_total_splits, find_stream);
    }
    if (!active_prefix_readback) {
      // Unchanged DMA fallback uses the PINNED HOST pointer, not its mapped device alias.
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(readback_staging_, tree->cuda_threshold(), end_slab_bytes,
                                           cudaMemcpyDeviceToHost, find_stream));
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(static_cast<uint8_t*>(readback_staging_) + end_counts_offset,
        cuda_data_partition_->cuda_leaf_num_data(), static_cast<size_t>(config_->num_leaves) * sizeof(data_size_t),
        cudaMemcpyDeviceToHost, find_stream));
    }
  }
  // ---- the one growth readback: journal and applied split infos; the prefix also reads leaf-best entries.
  // Whole-tree slab/count copies, when requested, are covered by this same fence. ----
  const auto read_back = [&](const int splits) {
    CopyFromCUDADeviceToHostAsync<int>(pinned_device_level_journal_, cuda_device_level_journal_.RawData(),
      static_cast<size_t>(kDeviceLevelJournalHeader) + kDeviceLevelJournalRecord * static_cast<size_t>(splits),
      find_stream, __FILE__, __LINE__);
    if (nccl_communicator_ != nullptr && cfg.whole_tree && cfg.global_leaf_num_data != nullptr &&
        cfg.nccl_sync_final_leaf_counts != 0) {
      if (global_num_data_in_leaf_.size() < static_cast<size_t>(max_final_leaves)) {
        global_num_data_in_leaf_.resize(static_cast<size_t>(max_final_leaves), 0);
      }
      CopyFromCUDADeviceToHostAsync<data_size_t>(
        global_num_data_in_leaf_.data(), cfg.global_leaf_num_data,
        static_cast<size_t>(max_final_leaves), find_stream, __FILE__, __LINE__);
    }
    if (!skip_host_cache) {
      cuda_data_partition_->PrefetchSplitBatchAsync(splits, find_stream);
    }
    if (!cfg.whole_tree) {
      cuda_best_split_finder_->PrefetchLeafBestSplitsAsync(splits + 1, find_stream);
    }
    if (record_split_infos && splits > 0) {
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(pinned_selective_prefix_split_infos_, cfg.split_info_journal,
                                           static_cast<size_t>(splits) * sizeof(CUDASplitInfo),
                                           cudaMemcpyDeviceToHost, find_stream));
      if (cfg.cat.cat_inner_journal != nullptr && cfg.cat.cat_inner_stride > 0) {
        CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
            pinned_selective_prefix_cat_inner_, cfg.cat.cat_inner_journal,
            static_cast<size_t>(splits) * static_cast<size_t>(cfg.cat.cat_inner_stride) * sizeof(uint32_t),
            cudaMemcpyDeviceToHost, find_stream));
      }
    }
    // Overlap next tree's host metadata preparation + low-priority GPU compact/code5 prefill
    // while the GPU executes this tree's device levels (before sleeping in cudaStreamSynchronize)!
    MaybePrefillNextCompactView();
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(find_stream));
  };
  // ---- selective trees: past the unrolled levels while R1 holds. Level U's leaves are the applied splits + 1 and
  // its valid leaves the valid leaf entries (the leaves no level split kept their invalid entries). Where the test
  // holds, the device continues: level U's select, then relaunched two-level bodies, each ending with the next level's
  // select and the flag the host reads; once a select stopped, the exact readback. Level U's test runs on the host
  // from the speculative readback (the same test on the same bytes; a tree handed over at U then costs nothing beyond
  // the former static prefix) or, after a tree that went past U, as the select after the unrolled levels. ----
  int levels_enqueued = num_levels;
  selective_bodies_ = 0;
  selective_binding_ = false;
  bool continues = false;
  // the host boundary test reads the leaf entries through host_leaf_best_splits_ (the readback the host loop reads
  // anyway): where the tree stops there, that copy is the final one
  bool leaf_entries_read = false;
  const bool device_boundary = selective && selective_device_boundary_;
  if (device_boundary) {
    MaybePrefillNextCompactView();
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(find_stream));
    continues = pinned_device_level_flag_[0] != 0;
    if (!continues) {
      selective_binding_ = pinned_device_level_flag_[3] != 0;
      if (r3_device && selective_binding_ &&
          TrainSelectiveDeviceR3(cfg, levels_enqueued, pinned_device_level_flag_[1], pinned_device_level_flag_[2])) {
        global_timer.Stop("CUDASingleGPUTreeLearner::TrainDeviceLevels");
        return sel_num_splits_;
      }
      read_back(pinned_device_level_flag_[2]);
    }
  } else {
    // (the unrolled levels apply at most 2^num_levels - 1 splits)
    read_back(std::min((1 << num_levels) - 1, max_total_splits));
    if (selective && pinned_device_level_journal_[2] == 0) {
      const int splits = pinned_device_level_journal_[1];
      int valid = 0;
      if (pinned_device_level_journal_[0] == num_levels) {
        cuda_best_split_finder_->ReadPrefetchedLeafBestSplits(splits + 1, &host_leaf_best_splits_);
        leaf_entries_read = true;
        for (int leaf = 0; leaf <= splits; ++leaf) {
          valid += host_leaf_best_splits_[leaf].is_valid ? 1 : 0;
        }
      }
      selective_binding_ = valid > 0 && splits + 1 + valid > config_->num_leaves;
      continues = valid > 0 && !selective_binding_;
      if (continues) {
        LaunchDeviceLevelSelect(cfg, num_levels, SelectiveLevelMaxSplits(num_levels), find_stream,
                                SelectiveLevelMaxLeaves(num_levels));
      }
    }
  }
  if (continues) {
    const bool graph = FalcataPlan::Get().device_level_graph && !ForestSlotShared();
    const volatile int* flag = pinned_device_level_flag_;
    do {
      // each body level the flag continues on applies at least one split, so the levels end
      CHECK_LE(levels_enqueued, config_->num_leaves);
      if (!(graph && !device_level_graph_disabled_ &&
            LaunchDeviceLevelGraph(tree, cfg, 2, false, false, /*body=*/true))) {
        EnqueueDeviceLevels(tree, cfg, 2, false, false, /*body=*/true);
      }
      levels_enqueued += 2;
      ++selective_bodies_;
      CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(find_stream));
    } while (flag[0] != 0);
    CHECK_LE(flag[2], max_total_splits);
    selective_binding_ = flag[3] != 0;
    if (r3_device && selective_binding_ &&
        TrainSelectiveDeviceR3(cfg, levels_enqueued, flag[1], flag[2])) {
      global_timer.Stop("CUDASingleGPUTreeLearner::TrainDeviceLevels");
      return sel_num_splits_;
    }
    read_back(flag[2]);
    CHECK_EQ(pinned_device_level_journal_[1], flag[2]);
  }
  if (selective) {
    // the next tree tests its boundary where this one went
    selective_device_boundary_ = continues || r3_device;
  }
  const int* journal = pinned_device_level_journal_;
  if (journal[2] != 0) {
    // 1: a level outside the gated regime; 2: a categorical split whose thresholds and feature type disagree
    Log::Fatal("device_levels: a device level left the gated regime (flags 0x%x)", journal[2]);
  }
  const int levels_applied = journal[0];
  const int total_splits = journal[1];
  CHECK_GE(levels_applied, 0);
  CHECK_LE(levels_applied, levels_enqueued);
  CHECK_GE(total_splits, 0);
  CHECK_LE(total_splits, max_total_splits);
  if (selective_bodies_ > 0 || device_boundary) {
    CHECK_EQ(pinned_device_level_flag_[1], levels_applied);
    CHECK_EQ(pinned_device_level_flag_[2], total_splits);
  }
  // the splits of each level, from the records' level tags
  std::vector<int>& level_counts = device_level_journal_counts_;
  level_counts.resize(static_cast<size_t>(levels_enqueued));
  CHECK(DeviceLevelJournalCounts(journal, total_splits, levels_enqueued, level_counts.data()));
  for (int level = levels_applied; level < levels_enqueued; ++level) {
    CHECK_EQ(level_counts[level], 0);
  }
  cuda_data_partition_->FinishDeviceLevels(levels_enqueued, levels_applied, total_splits);
  if (!skip_host_cache) {
    cuda_data_partition_->ReadPrefetchedSplitBatch(total_splits, &device_level_batch_info_);
  }
  std::vector<data_size_t> batched_nccl_global_counts;
  if (!skip_host_cache && nccl_communicator_ != nullptr && total_splits > 0) {
    std::vector<data_size_t> all_local_counts(2 * static_cast<size_t>(total_splits));
    for (int s = 0; s < total_splits; ++s) {
      const int* info = device_level_batch_info_.data() + 18 * static_cast<size_t>(s);
      all_local_counts[2 * static_cast<size_t>(s)] = info[1];
      all_local_counts[2 * static_cast<size_t>(s) + 1] = info[4];
    }
    SyncNCCLGlobalLeafCounts(all_local_counts, &batched_nccl_global_counts);
  }
  // ---- the host bookkeeping of every applied level, in level order (ApplyLevelBatched's tree mirrors,
  // FinishLevelBookkeeping's leaf arrays, bit widths and pairs) ----
  int num_splits = 0;
  int cursor = 0;
  pairs->clear();
  // the selective prefix: no device record to mirror (the selective flow starts its tree from the
  // constructor state; before, the mirrors replayed here were undone right after)
  const bool replay_mirrors = cfg.skip_tree_record == 0;
  // the selective prefix: the level bookkeeping reads the split-batch readback in place
  const bool lean_batch = record_split_infos;
  // categorical datasets: the device recorded the tree's categorical splits by level (the select's test: the split
  // has categorical thresholds, equal to its feature's type, error flag 2 otherwise)
  int cat_splits = 0;
  int cat_levels_recorded = 0;
  if (replay_mirrors && total_splits > 0) {
    tree->ReserveLeafDepth(total_splits + 1);
  }
  for (int level = 0; level < levels_applied; ++level) {
    const int level_splits = level_counts[level];
    CHECK_GE(level_splits, 1);
    CHECK_LE(cursor + level_splits, total_splits);
    int level_cat_splits = 0;
    if (cfg.whole_tree && level + 1 == num_levels) {
      prefix_final_leaves_before_ = tree->num_leaves();
    }
    if (!skip_host_cache) {
      device_level_applied_.clear();
    }
    for (int k = 0; k < level_splits; ++k) {
      const int* record = journal + kDeviceLevelJournalHeader + kDeviceLevelJournalRecord * (cursor + k);
      const int left_leaf = record[0];
      const int inner_feature = record[1];
      // the device numbers the level's right children after the leaves before it, in split order
      const int right_leaf = cursor + k + 1;
      if (cat_tree && train_data_->FeatureBinMapper(inner_feature)->bin_type() == BinType::CategoricalBin) {
        ++level_cat_splits;
      }
      if (replay_mirrors) {
        CHECK_EQ(tree->num_leaves(), right_leaf);
        tree->ReplaySplitHostMirrors(left_leaf, train_data_->RealFeatureIndex(inner_feature));
      }
      // the host's node keys follow the device's (a no-op without keyed per-node masks)
      BynodeKeySplit(left_leaf, right_leaf);
      if (!skip_host_cache) {
        device_level_applied_.push_back({left_leaf, right_leaf, hybrid_pair_slots_.RawData() + 2 * k,
                                         hybrid_pair_slots_.RawData() + 2 * k + 1});
      }
    }
    if (!skip_host_cache) {
      pairs->clear();
      const data_size_t* pre_global = !batched_nccl_global_counts.empty()
          ? batched_nccl_global_counts.data() + 2 * static_cast<size_t>(cursor)
          : nullptr;
      if (lean_batch) {
        FinishLevelBookkeeping(device_level_applied_, device_level_batch_info_.data() + 18 * static_cast<size_t>(cursor),
                               pairs, &num_splits, pre_global);
      } else {
        device_level_batch_slice_.assign(device_level_batch_info_.begin() + 18 * static_cast<size_t>(cursor),
                                         device_level_batch_info_.begin() + 18 * static_cast<size_t>(cursor + level_splits));
        FinishLevelBookkeeping(device_level_applied_, device_level_batch_slice_.data(), pairs, &num_splits, pre_global);
      }
    }
    cat_splits += level_cat_splits;
    cat_levels_recorded += level_cat_splits > 0 ? 1 : 0;
    cursor += level_splits;
  }
  CHECK_EQ(cursor, total_splits);
  CHECK_EQ(tree->num_leaves(), replay_mirrors ? total_splits + 1 : 1);
  if (cat_tree && replay_mirrors) {
    tree->ReplayDeviceCategoricalRecord(cat_levels_recorded, cat_splits, batch_cat_bitset_stride_,
                                        batch_cat_bitset_inner_stride_);
  }
  const bool all_map_complete = inline_all_map && levels_applied == num_levels && level_counts[num_levels - 1] > 0;
  const bool deferred_final = final_map_only && all_map_complete;
  int deferred_splits = 0;
  int deferred_gaps = 0;
  int deferred_max_gap_blocks = 0;
  int64_t deferred_flat_blocks = 0;
  if (deferred_final) {
    // The growth fence covers both V15 mapped-copy and unchanged DMA fallback. Four owned counts AND the creation gap width survive staging
    // reuse. Reconstruct exactly the final select's leaf-ordered split/gap descriptors, with wide count sums.
    const int actual_leaves = total_splits + 1;
    CHECK_LE(actual_leaves, config_->num_leaves);
    deferred_splits = level_counts[num_levels - 1];
    const int leaves_before = actual_leaves - deferred_splits;
    CHECK_EQ(leaves_before, prefix_final_leaves_before_);
    const auto* counts = reinterpret_cast<const data_size_t*>(
      static_cast<const uint8_t*>(readback_staging_) + end_counts_offset);
    std::vector<uint8_t> selected(static_cast<size_t>(leaves_before), 0);
    int64_t root_rows = 0;
    for (int leaf = 0; leaf < actual_leaves; ++leaf) {
      CHECK_GE(counts[leaf], 0);
      root_rows += counts[leaf];
    }
    CHECK_EQ(root_rows, static_cast<int64_t>(num_data_));
    for (int k = 0; k < deferred_splits; ++k) {
      const int left = journal[kDeviceLevelJournalHeader +
                               kDeviceLevelJournalRecord * (total_splits - deferred_splits + k)];
      CHECK_GE(left, 0);
      CHECK_LT(left, leaves_before);
      CHECK_EQ(selected[left], 0);
      selected[left] = 1;
      const int64_t parent_rows = static_cast<int64_t>(counts[left]) + counts[leaves_before + k];
      CHECK_GE(parent_rows, 0);
      if (parent_rows > 0) {
        deferred_flat_blocks += (parent_rows + SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION - 1) /
          SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION;
      }
    }
    const int gap_block = cfg.gap_block_dim;  // descriptor creation unit, snapshotted BEFORE growth
    for (int leaf = 0; leaf < leaves_before; ++leaf) {
      if (selected[leaf] == 0 && counts[leaf] > 0) {
        ++deferred_gaps;
        const int blocks = static_cast<int>((static_cast<int64_t>(counts[leaf]) + gap_block - 1) / gap_block);
        deferred_max_gap_blocks = std::max(deferred_max_gap_blocks, blocks);
      }
    }
    CHECK_LE(deferred_flat_blocks, std::numeric_limits<int>::max());
    // FinishDeviceLevels has corrected K to R. This is positive STATIC completion (R=K), so undo just the final
    // role swap. Do not statically skip a swap during enqueue/capture: early R<K needs the original correction.
#ifdef FALCATA_WHOLE_MAP_ONLY_FAULT_TEST
    // Exact test boundary: every journal/count/mirror check has passed; NONE of the receipt is published.
    WholeMapOnlyFaultCheckpoint(this, WholeMapOnlyFaultPoint::BeforePublish);
#endif
    cuda_data_partition_->DeferDeviceLevelPartition(deferred_splits, deferred_gaps, deferred_max_gap_blocks,
                                                   static_cast<int>(deferred_flat_blocks), cfg.gap_block_dim);
  }
#ifdef FALCATA_WHOLE_MAP_ONLY_FAULT_TEST
  if (all_map_complete && !deferred_final) {
    // Matched deterministic eager control: same completed journal, no deferred receipt in this arm.
    WholeMapOnlyFaultCheckpoint(this, WholeMapOnlyFaultPoint::BeforePublish);
  }
#endif
  if (all_map_complete && !skip_final_leaf_map) {
    // Split children AND terminal gaps wrote every row, from old parent IDs when final partition is deferred.
    hybrid_map_final_written_ = true;
    hybrid_map_early_written_ = true;
    hybrid_map_early_num_leaves_ = tree->num_leaves();
    hybrid_map_early_pending_ = false;
    hybrid_map_residual_leaves_.clear();  // no current-tree subset upload exists in this whole path
  }
  if (skip_host_cache) {
    num_splits = total_splits;
    whole_host_leaf_cache_stale_ = total_splits > 0;
  }
  if (cfg.whole_tree) {
    if (num_splits == 0) {
      // The root output survives only for a stump. Read its original root struct before tree-end consumers.
      // A level root search without a valid split is final, as every other level's split-less leaves are: the
      // batched root construct builds the columns of the tree's sampled features (ColumnsUsedByFeatures, the per-pair
      // construct's), and each level find block runs the per-pair kernel's inner search on them, so the classic
      // root search the host flows run before their leaf-wise tail finds no split either
      // (test_cuda_device_tree_root_tail.py).
      EnsureRootSumsReadBack(tree);
    }
    device_tree_completed_ = true;
    prefix_completes_tree_ = true;
    if (prefetch_tree_end && total_splits > 0) {
      CHECK_EQ(tree->num_leaves(), total_splits + 1);
      prefetched_tree_num_leaves_ = tree->num_leaves();
      prefetched_tree_counts_ = true;
    }
#ifdef FALCATA_WHOLE_MAP_ONLY_FAULT_TEST
    if (all_map_complete) {
      // Receipt plus map/completion/prefetch flags are ALL published; never throw half-way through a setter.
      WholeMapOnlyFaultCheckpoint(this, WholeMapOnlyFaultPoint::AfterPublish);
    }
#endif
    if (FalcataDebug().diag) {
      fprintf(stderr, "[hybrid-diag] device_tree_final_all_map: enabled=%d complete=%d "
              "final_splits=%d leaves=%d\n", inline_all_map ? 1 : 0, all_map_complete ? 1 : 0,
              all_map_complete ? level_counts[num_levels - 1] : 0,
              tree->num_leaves());
      fprintf(stderr, "[hybrid-diag] device_tree_final_map_only: enabled=%d deferred=%d "
              "splits=%d gaps=%d flat=%" PRId64 "\n", final_map_only ? 1 : 0, deferred_final ? 1 : 0,
              deferred_splits, deferred_gaps, deferred_flat_blocks);
      fprintf(stderr, "[hybrid-diag] device_tree_host_cache: skipped=%d split_info_bytes=%zu stale=%d\n",
              skip_host_cache ? 1 : 0,
              skip_host_cache ? size_t{0} : 18 * sizeof(int) * static_cast<size_t>(max_total_splits),
              whole_host_leaf_cache_stale_ ? 1 : 0);
      fprintf(stderr, "[hybrid-diag] device_tree_active_readback: queued=%d ready=%d leaves=%d\n",
              active_prefix_readback ? 1 : 0,
              active_prefix_readback && prefetched_tree_num_leaves_ > 0 ? 1 : 0, tree->num_leaves());
      // Separate line: preserve the existing completion marker and its frozen measurement parsers verbatim.
      fprintf(stderr, "[hybrid-diag] device_tree_end_readback: queued=%d ready=%d leaves=%d counts=%d\n",
              prefetch_tree_end ? 1 : 0, prefetched_tree_num_leaves_ > 0 ? 1 : 0, tree->num_leaves(),
              prefetched_tree_counts_ ? 1 : 0);
      fprintf(stderr, "[hybrid-diag] device_tree: complete depth=%d applied_levels=%d splits=%d "
              "growth_readbacks=1 host_tail=%d graph=%d hits=%d misses=%d\n", num_levels, levels_applied,
              total_splits, 0 /* host_tail: no root tail since P6, kept for the line's parsers */,
              launched ? 1 : 0, device_level_graph_hits_,
              device_level_graph_misses_);
      // cuda_plan key device_level_graph_update: in-place exec updates under key churn (separate line, see above)
      fprintf(stderr, "[hybrid-diag] device_level_graph_update: updates=%d refused=%d stopped=%d last_refusal=%d\n",
              device_level_graph_update_hits_, device_level_graph_update_misses_,
              device_level_graph_update_failed_ ? 1 : 0, device_level_graph_update_last_refusal_);
    }
  } else {
    // the last search's result, as the host loop's own readback leaves it
    if (!leaf_entries_read || continues) {
      cuda_best_split_finder_->ReadPrefetchedLeafBestSplits(total_splits + 1, &host_leaf_best_splits_);
    }
  }
  global_timer.Stop("CUDASingleGPUTreeLearner::TrainDeviceLevels");
  return num_splits;
}


#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED

// ---- selective (grow-then-prune) hybrid growth ----

void CUDASingleGPUTreeLearner::SelectiveReset() {
  // hybrid leaf indices are recycled on collapse, so live leaves never exceed
  // num_leaves (the greedy selection holds <= num_leaves - 1 splits and fresh
  // indices are only allocated when the free list is empty, i.e. when every
  // allocated index is live); +2 is head room for the CHECK below
  const size_t cap = static_cast<size_t>(config_->num_leaves) + 2;
  sel_applied_.clear();
  sel_frontier_.clear();
  sel_leaf_parent_.assign(cap, -1);
  sel_leaf_depth_.assign(cap, 0);
  sel_leaf_classic_.assign(cap, 0);
  sel_leaf_frontier_.assign(cap, -1);
  sel_leaf_live_.assign(cap, 0);
  sel_free_leaves_.clear();
  sel_order_.clear();
  sel_order_classic_leaf_.clear();
  sel_level_apply_.clear();
  sel_num_allocated_ = 1;
  sel_num_splits_ = 0;
  sel_leaf_live_[0] = 1;
}

void CUDASingleGPUTreeLearner::SelectiveDiscoverFrontier(const std::vector<int>& child_leaves) {
  for (const SelectiveFrontier& f : sel_frontier_) {
    sel_leaf_frontier_[f.leaf] = -1;
  }
  sel_frontier_.clear();
  for (const int leaf : child_leaves) {
    const CUDASplitInfo& info = host_leaf_best_splits_[leaf];
    if (!info.is_valid) {
      continue;  // permanently dormant leaf (no positive gain / gates failed)
    }
    // diag: a candidate whose finder counts cannot reproduce the leaf's
    // actual row count was not computed from this leaf's histogram -- the
    // signature of the stale-slot resurrection bug the sync kernels guard
    // against (see SyncBestSplitForLevelKernel). Kept as a canary; counts
    // are hessian-derived estimates off-L2, so this only warns.
    const data_size_t actual_num_data =
      nccl_communicator_ != nullptr ? global_num_data_in_leaf_[leaf] : leaf_num_data_[leaf];
    if (FalcataDebug().diag && info.left_count + info.right_count != actual_num_data) {
      fprintf(stderr,
              "[selective-diag] stale candidate? tree=%" PRId64 " leaf=%d "
              "actual_n=%d finder_n=%d feat=%d thr=%u gain=%.17g\n",
              static_cast<int64_t>(sel_stat_trees_), leaf,
              static_cast<int>(actual_num_data),
              static_cast<int>(info.left_count + info.right_count),
              info.inner_feature_index, info.threshold, info.gain);
    }
    sel_leaf_frontier_[leaf] = static_cast<int>(sel_frontier_.size());
    sel_frontier_.push_back({sel_leaf_parent_[leaf], leaf, info.gain});
  }
}

int CUDASingleGPUTreeLearner::SelectiveTieBreak(const std::vector<int>& tied_classic_leaves) const {
  return *std::min_element(tied_classic_leaves.begin(), tied_classic_leaves.end());
}

int CUDASingleGPUTreeLearner::RunSelectiveLevel() {
  const auto sim_t0 = std::chrono::steady_clock::now();
  const int budget = config_->num_leaves - 1;
  // ---- 1. greedy simulation over live applied splits + the current frontier.
  // Exactly the classic leaf-wise selection: repeatedly take the max-gain
  // candidate whose parent split is already selected, until the budget binds or
  // no candidate remains. Ties go to the smaller CLASSIC leaf index, matching
  // FindBestFromAllSplitsKernel's reduction (exact for <= 256 concurrent
  // leaves; equal double gains across leaves are otherwise vanishingly rare).
  // Classic leaf indices are assigned along the way: the t-th selected split
  // keeps its leaf index for the left child and hands index t + 1 to the right
  // child, exactly as the classic loop numbers them.
  for (SelectiveApplied& node : sel_applied_) {
    node.selected = false;
  }
  sel_order_.clear();
  sel_order_classic_leaf_.clear();
  sel_first_tie_ = -1;
  struct HeapEntry {
    double gain;
    int classic_leaf;
    int id;  // >= 0: applied record id; < 0: ~frontier index
  };
  const auto worse = [](const HeapEntry& a, const HeapEntry& b) {
    return a.gain < b.gain || (a.gain == b.gain && a.classic_leaf > b.classic_leaf);
  };
  std::priority_queue<HeapEntry, std::vector<HeapEntry>, decltype(worse)> heap(worse);
  sel_leaf_classic_[0] = 0;
  if (!sel_applied_.empty()) {
    // record 0 is the root split (first pop of the first simulation); the root
    // is always available first, so it can never be displaced
    heap.push({sel_applied_[0].gain, 0, 0});
  } else if (!sel_frontier_.empty()) {
    heap.push({sel_frontier_[0].gain, 0, ~0});  // the root candidate (leaf 0)
  }
  const auto push_child = [this, &heap](const SelectiveApplied& node, const bool left,
                                        const int classic_leaf) {
    const int kid = left ? node.kid_left : node.kid_right;
    if (kid >= 0) {
      heap.push({sel_applied_[kid].gain, classic_leaf, kid});
      return;
    }
    const int leaf = left ? node.left_leaf : node.right_leaf;
    const int fidx = sel_leaf_frontier_[leaf];
    if (fidx >= 0) {
      heap.push({sel_frontier_[fidx].gain, classic_leaf, ~fidx});
    }
  };
  std::vector<HeapEntry> tied;
  while (static_cast<int>(sel_order_.size()) < budget && !heap.empty()) {
    HeapEntry e = heap.top();
    heap.pop();
    if (!heap.empty() && heap.top().gain == e.gain) {
      // equal-gain candidates: resolve with the exact device tie-break
      tied.clear();
      tied.push_back(e);
      while (!heap.empty() && heap.top().gain == e.gain) {
        tied.push_back(heap.top());
        heap.pop();
      }
      std::vector<int> tied_leaves;
      tied_leaves.reserve(tied.size());
      for (const HeapEntry& c : tied) {
        tied_leaves.push_back(c.classic_leaf);
      }
      const int winner_leaf = SelectiveTieBreak(tied_leaves);
      ++sel_stat_ties_;
      sel_first_tie_ = sel_first_tie_ < 0 ? static_cast<int>(sel_order_.size()) : sel_first_tie_;
      for (const HeapEntry& c : tied) {
        if (c.classic_leaf == winner_leaf) {
          e = c;
        } else {
          heap.push(c);
        }
      }
    }
    const int t = static_cast<int>(sel_order_.size());
    sel_order_.push_back(e.id);
    sel_order_classic_leaf_.push_back(e.classic_leaf);
    if (e.id >= 0) {
      SelectiveApplied& node = sel_applied_[e.id];
      node.selected = true;
      sel_leaf_classic_[node.left_leaf] = e.classic_leaf;
      sel_leaf_classic_[node.right_leaf] = t + 1;
      push_child(node, true, e.classic_leaf);
      push_child(node, false, t + 1);
    }
    // selected frontier candidates have no discovered children yet
  }

  // ---- 2. eager collapse of displaced applied splits. By monotonicity a
  // displaced split can never re-enter the selection, and by availability
  // closure its whole subtree is displaced with it: revert the topmost
  // displaced node to a leaf (its left-child index), rewrite the window's
  // data-index-to-leaf-index entries to it, and recycle every right-child leaf
  // index (and histogram slot) of the subtree. Children ids are always larger
  // than their parent's, so the ascending scan visits topmost nodes first and
  // the dead flag skips their (already collapsed) descendants.
  sel_collapse_windows_.clear();
  sel_freed_hist_slots_.clear();
  std::vector<int> stack;
  int num_displaced = 0;
  for (int id = 0; id < static_cast<int>(sel_applied_.size()); ++id) {
    SelectiveApplied& node = sel_applied_[id];
    if (node.dead || node.selected) {
      continue;
    }
    // detach from the (still selected) parent's child slot
    if (node.parent >= 0) {
      SelectiveApplied& p = sel_applied_[node.parent];
      if (p.kid_left == id) {
        p.kid_left = -1;
      } else if (p.kid_right == id) {
        p.kid_right = -1;
      }
    }
    stack.clear();
    stack.push_back(id);
    while (!stack.empty()) {
      const int m_id = stack.back();
      stack.pop_back();
      SelectiveApplied& m = sel_applied_[m_id];
      m.dead = true;
      ++num_displaced;
      // the right-child leaf index (and its histogram slot, which is always
      // cuda_hist + 2 * right_leaf * num_total_bin) becomes reusable; the slot
      // must be re-zeroed (construct kernels accumulate into assumed-zero slots)
      sel_leaf_live_[m.right_leaf] = 0;
      sel_leaf_parent_[m.right_leaf] = -1;
      sel_free_leaves_.push_back(m.right_leaf);
      sel_freed_hist_slots_.push_back(m.right_leaf);
      if (m.kid_left >= 0) {
        stack.push_back(m.kid_left);
      }
      if (m.kid_right >= 0) {
        stack.push_back(m.kid_right);
      }
    }
    // the collapsed node reverts to a (permanently dormant) leaf at its
    // left-child index, with its pre-split window
    sel_leaf_parent_[node.left_leaf] = node.parent;
    leaf_num_data_[node.left_leaf] = node.num_data;
    leaf_data_start_[node.left_leaf] = node.data_start;
    if (nccl_communicator_ != nullptr) {
      global_num_data_in_leaf_[node.left_leaf] = node.global_num_data;
    }
    sel_collapse_windows_.push_back({node.data_start, node.num_data, node.left_leaf});
  }
  if (!sel_collapse_windows_.empty()) {
    // device work is idle here (post-readback); the rewrite goes on the apply
    // stream ahead of this level's batched apply, the slot zeroing on the
    // legacy stream ahead of the next construct
    cuda_data_partition_->CollapseLeafWindows(sel_collapse_windows_);
    cuda_histogram_constructor_->ZeroHistSlots(sel_freed_hist_slots_);
  }

  // ---- 3. create the applied records for the selected frontier candidates (in
  // greedy order; right-child indices from the free list, else fresh) ----
  sel_level_apply_.clear();
  for (size_t t = 0; t < sel_order_.size(); ++t) {
    const int id = sel_order_[t];
    if (id >= 0) {
      continue;
    }
    const SelectiveFrontier& f = sel_frontier_[~id];
    int right = -1;
    if (!sel_free_leaves_.empty()) {
      right = sel_free_leaves_.back();
      sel_free_leaves_.pop_back();
    } else {
      right = sel_num_allocated_++;
    }
    // invariant: live leaves <= num_leaves, and fresh indices are allocated
    // only when every allocated index is live, so this can never fire (the
    // host leaf arrays are sized config_->num_leaves)
    CHECK_LT(right, config_->num_leaves);
    const int new_id = static_cast<int>(sel_applied_.size());
    SelectiveApplied node;
    node.parent = f.parent;
    node.left_leaf = f.leaf;
    node.right_leaf = right;
    node.kid_left = -1;
    node.kid_right = -1;
    node.dead = false;
    node.selected = true;
    node.gain = f.gain;
    node.data_start = leaf_data_start_[f.leaf];
    node.num_data = leaf_num_data_[f.leaf];
    node.global_num_data = nccl_communicator_ != nullptr ? global_num_data_in_leaf_[f.leaf] : node.num_data;
    node.info = host_leaf_best_splits_[f.leaf];
    if (vec_num_targets_ > 1 && !vec_needs_full_refit_) {
      // snapshot the per-target child sums/outputs now, for the same reason
      // the categorical thresholds are snapshotted: the leaf's payload slot is
      // reused as soon as the (possibly recycled) leaf index is searched again.
      // When vec_needs_full_refit_ is true, RefitFullVectorLeavesCUDA writes
      // all leaf values on device and SelectiveFinalize never reads vec_payload.
      const size_t fields = static_cast<size_t>(kNumVecPayloadFields) *
        static_cast<size_t>(vec_num_targets_);
      const size_t base = static_cast<size_t>(f.leaf) * fields;
      CHECK_LE(base + fields, sel_leaf_vec_payloads_.size());
      node.vec_payload.assign(sel_leaf_vec_payloads_.begin() + base,
                              sel_leaf_vec_payloads_.begin() + base + fields);
    }
    if (node.info.num_cat_threshold > 0) {
      // snapshot the inner threshold bins now: the leaf's slab slot is reused
      // as soon as the (recycled) leaf index is searched again
      cuda_best_split_finder_->CopyLeafCatThresholdToHost(
        f.leaf, node.info.num_cat_threshold, &node.cat_inner);
    }
    sel_applied_.push_back(node);
    if (f.parent >= 0) {
      SelectiveApplied& p = sel_applied_[f.parent];
      if (p.left_leaf == f.leaf) {
        p.kid_left = new_id;
      } else {
        p.kid_right = new_id;
      }
    }
    sel_leaf_parent_[f.leaf] = new_id;
    sel_leaf_parent_[right] = new_id;
    sel_leaf_live_[right] = 1;
    sel_leaf_depth_[right] = sel_leaf_depth_[f.leaf] + 1;
    ++sel_leaf_depth_[f.leaf];
    DebugPrintBynodeSplit(f.leaf, host_leaf_best_splits_[f.leaf].inner_feature_index);
    BynodeKeySplit(f.leaf, right);
    sel_level_apply_.push_back(new_id);
  }
  sel_stat_applied_ += static_cast<int64_t>(sel_level_apply_.size());
  sel_stat_displaced_ += num_displaced;
  ++sel_stat_levels_;
  sel_stat_sim_ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now() - sim_t0).count();
  return static_cast<int>(sel_level_apply_.size());
}

namespace {
// the R3 shadow blob (device; the pinned staging has the same layout): the copied inputs and outputs first, then the
// kernel's scratch. Returns the config pointing into `base` and the size.
CUDASelectiveR3Config SelectiveR3BlobConfig(char* base, const int num_leaves, const int record_capacity, size_t* bytes,
                                            const bool parallel = false) {
  const size_t leaves = static_cast<size_t>(num_leaves) + 2;
  const size_t records = static_cast<size_t>(record_capacity);
  size_t off = 0;
  const auto take = [base, &off](const size_t count, const size_t size) {
    char* at = reinterpret_cast<char*>(reinterpret_cast<uintptr_t>(base) + off);  // base null: the size only
    off += (count * size + 255) & ~static_cast<size_t>(255);
    return at;
  };
  CUDASelectiveR3Config c;
  c.state = reinterpret_cast<CUDASelectiveR3State*>(take(1, sizeof(CUDASelectiveR3State)));
  c.records = reinterpret_cast<CUDASelectiveR3Record*>(take(records, sizeof(CUDASelectiveR3Record)));
  c.leaf_parent = reinterpret_cast<int*>(take(leaves, sizeof(int)));
  c.free_leaves = reinterpret_cast<int*>(take(leaves, sizeof(int)));
  c.order_id = reinterpret_cast<int*>(take(num_leaves, sizeof(int)));
  c.order_classic = reinterpret_cast<int*>(take(num_leaves, sizeof(int)));
  c.collapsed = reinterpret_cast<int*>(take(records, sizeof(int)));
  c.freed = reinterpret_cast<int*>(take(records, sizeof(int)));
  c.apply_right = reinterpret_cast<int*>(take(num_leaves, sizeof(int)));
  c.child_leaves = reinterpret_cast<int*>(take(2 * leaves, sizeof(int)));  // ends the copied part
  c.leaf_frontier = reinterpret_cast<int*>(take(leaves, sizeof(int)));
  c.frontier_leaf = reinterpret_cast<int*>(take(leaves, sizeof(int)));
  c.frontier_gain = reinterpret_cast<double*>(take(leaves, sizeof(double)));
  c.selected = reinterpret_cast<int*>(take(records, sizeof(int)));
  c.stack = reinterpret_cast<int*>(take(records, sizeof(int)));
  c.child_table = take(records, kSelectiveR3ChildEntryBytes);
  c.heap_global = take(num_leaves, kSelectiveR3HeapEntryBytes);
  if (parallel) {
    c.rec_pos = reinterpret_cast<int*>(take(records, sizeof(int)));
    c.rec_round = reinterpret_cast<int*>(take(records, sizeof(int)));
    c.cand = reinterpret_cast<int*>(take(14 * leaves, sizeof(int)));
    c.cand_gain = reinterpret_cast<double*>(take(3 * leaves, sizeof(double)));
    c.par_global = take(R3ParallelAreaBytes(num_leaves), 1);
  }
  c.budget = num_leaves - 1;
  c.num_leaves = num_leaves;
  c.leaf_capacity = static_cast<int>(leaves);
  c.record_capacity = record_capacity;
  *bytes = off;
  return c;
}

CUDASelectiveR3FinalPack SelectiveR3FinalPackConfig(char* base, const int num_leaves, const int cat_inner_stride,
                                                    size_t* bytes) {
  const size_t leaves = static_cast<size_t>(num_leaves) + 2;
  const size_t budget = static_cast<size_t>(std::max(1, num_leaves - 1));
  size_t off = 0;
  const auto take = [base, &off](const size_t count, const size_t size) {
    char* at = reinterpret_cast<char*>(reinterpret_cast<uintptr_t>(base) + off);
    off += (count * size + 255) & ~static_cast<size_t>(255);
    return at;
  };
  CUDASelectiveR3FinalPack p;
  p.order_classic = reinterpret_cast<int*>(take(budget, sizeof(int)));
  p.left_leaf = reinterpret_cast<int*>(take(budget, sizeof(int)));
  p.right_leaf = reinterpret_cast<int*>(take(budget, sizeof(int)));
  p.info = reinterpret_cast<CUDASplitInfo*>(take(budget, sizeof(CUDASplitInfo)));
  p.leaf_live = reinterpret_cast<int*>(take(leaves, sizeof(int)));
  p.leaf_num_data = reinterpret_cast<data_size_t*>(take(leaves, sizeof(data_size_t)));
  p.leaf_data_start = reinterpret_cast<data_size_t*>(take(leaves, sizeof(data_size_t)));
  p.cat_inner = cat_inner_stride > 0
                    ? reinterpret_cast<uint32_t*>(take(budget * static_cast<size_t>(cat_inner_stride), sizeof(uint32_t)))
                    : nullptr;
  *bytes = off;
  return p;
}

constexpr int kR3EventsPerLevel = 8;  // sequential kernel start/stop, marks 0-3, parallel kernel start/stop
}  // namespace

int CUDASingleGPUTreeLearner::RunSelectiveLevelShadowed(const std::vector<int>& child_leaves, const bool handoff) {
  if (!FalcataDebug().r3shadow) {
    return RunSelectiveLevel();
  }
  SelectiveR3ShadowLaunch(child_leaves);
  r3_levels_.back().handoff = handoff ? 1 : 0;
  const int64_t sim_ns = sel_stat_sim_ns_;
  const int64_t ties = sel_stat_ties_;
  const int selected = RunSelectiveLevel();
  r3_levels_.back().sim_us = static_cast<double>(sel_stat_sim_ns_ - sim_ns) * 1e-3;
  r3_levels_.back().ties = static_cast<int>(sel_stat_ties_ - ties);
  r3_levels_.back().tie_at = sel_first_tie_;
  SelectiveR3ShadowCheck();
  return selected;
}

void CUDASingleGPUTreeLearner::SelectiveR3ShadowMark(const int which) {
  // mark 0 opens the next level (its record is created by the launch), marks 1-3 close the last one
  if (!FalcataDebug().r3shadow || (which != 0 && r3_levels_.empty())) {
    return;
  }
  const size_t level = which == 0 ? r3_levels_.size() : r3_levels_.size() - 1;
  const size_t ev = level * kR3EventsPerLevel + 2 + static_cast<size_t>(which);
  while (r3_events_.size() < (level + 1) * kR3EventsPerLevel) {
    r3_events_.push_back(nullptr);
    CUDASUCCESS_OR_FATAL(cudaEventCreate(&r3_events_.back()));
  }
  CUDASUCCESS_OR_FATAL(cudaEventRecord(r3_events_[ev], cudaStreamLegacy));
  if (which == 0) {
    r3_pending_mark0_ = true;
  } else {
    r3_levels_.back().marks |= 1 << which;
  }
}

void CUDASingleGPUTreeLearner::SelectiveR3ShadowLaunch(const std::vector<int>& child_leaves) {
  const auto t0 = std::chrono::steady_clock::now();
  const int num_leaves = config_->num_leaves;
  const int num_records = static_cast<int>(sel_applied_.size());
  CHECK_EQ(sel_leaf_parent_.size(), static_cast<size_t>(num_leaves) + 2);
  CHECK_LE(child_leaves.size(), 2 * sel_leaf_parent_.size());
  if (r3_stream_ == nullptr) {
    CUDASUCCESS_OR_FATAL(cudaStreamCreateWithFlags(&r3_stream_, cudaStreamNonBlocking));
  }
  const bool run[2] = {FalcataDebug().r3seq, FalcataDebug().r3par};
  size_t bytes = 0;
  // the blobs' leaf arrays and the kept order are sized by num_leaves (ResetConfig can change it between trees)
  const bool resized = num_leaves != r3_blob_num_leaves_;
  if (r3_device_blob_[0] == nullptr || resized || num_records + num_leaves > r3_record_capacity_) {
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(r3_stream_));
    r3_record_capacity_ = std::max(4 * num_leaves, 2 * (num_records + num_leaves));
    for (int path = 0; path < 2; ++path) {
      CUDASUCCESS_OR_FATAL(cudaFree(r3_device_blob_[path]));
      CUDASUCCESS_OR_FATAL(FreePinnedHost(r3_pinned_blob_[path]));
      SelectiveR3BlobConfig(nullptr, num_leaves, r3_record_capacity_, &bytes, path == 1);
      CUDASUCCESS_OR_FATAL(cudaMalloc(&r3_device_blob_[path], bytes));
      CUDASUCCESS_OR_FATAL(AllocatePinnedHost(&r3_pinned_blob_[path], bytes));
    }
  }
  const size_t order_bytes = 6 * (static_cast<size_t>(num_leaves) + 2) * sizeof(int);
  if (r3_par_state_ == nullptr || resized) {
    CUDASUCCESS_OR_FATAL(cudaFree(r3_par_state_));
    r3_blob_num_leaves_ = num_leaves;
    CUDASUCCESS_OR_FATAL(cudaMalloc(&r3_par_state_, 256 + order_bytes));
    CUDASUCCESS_OR_FATAL(cudaMemset(r3_par_state_, 0, 256 + order_bytes));  // valid = 0
  }
  const size_t ev = r3_levels_.size() * kR3EventsPerLevel;
  while (r3_events_.size() < ev + kR3EventsPerLevel) {
    r3_events_.push_back(nullptr);
    CUDASUCCESS_OR_FATAL(cudaEventCreate(&r3_events_.back()));
  }
  int live = 0;
  std::vector<double> live_gains;
  for (int path = 0; path < 2; ++path) {
    if (!run[path]) {
      continue;
    }
    CUDASelectiveR3Config cfg = SelectiveR3BlobConfig(r3_device_blob_[path], num_leaves, r3_record_capacity_, &bytes,
                                                      path == 1);
    cfg.leaf_best = cuda_best_split_finder_->leaf_best_split_info_ptr(0);
    const CUDASelectiveR3Config h = SelectiveR3BlobConfig(r3_pinned_blob_[path], num_leaves, r3_record_capacity_,
                                                          &bytes, path == 1);
    // the level's pre-simulation state, staged at the device offsets
    *h.state = CUDASelectiveR3State{};
    h.state->num_records = num_records;
    h.state->num_free = static_cast<int>(sel_free_leaves_.size());
    h.state->num_allocated = sel_num_allocated_;
    h.state->num_children = static_cast<int>(child_leaves.size());
    live = 0;
    live_gains.clear();
    for (int i = 0; i < num_records; ++i) {
      const SelectiveApplied& a = sel_applied_[i];
      h.records[i] = {a.parent, a.left_leaf, a.right_leaf, a.kid_left, a.kid_right, a.dead ? 1 : 0, a.gain};
      live += a.dead ? 0 : 1;
      if (!a.dead) {
        live_gains.push_back(a.gain);
      }
    }
    std::copy(sel_leaf_parent_.begin(), sel_leaf_parent_.end(), h.leaf_parent);
    std::copy(sel_free_leaves_.begin(), sel_free_leaves_.end(), h.free_leaves);
    std::copy(child_leaves.begin(), child_leaves.end(), const_cast<int*>(h.child_leaves));
    // copies between the blobs: [p, p + bytes) of the device config's pointer p
    const auto copy = [this, path](const void* p, const size_t n, const cudaMemcpyKind kind) {
      char* dev = const_cast<char*>(static_cast<const char*>(p));
      char* host = r3_pinned_blob_[path] + (dev - r3_device_blob_[path]);
      if (n > 0) {
        CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(kind == cudaMemcpyHostToDevice ? dev : host,
                                             kind == cudaMemcpyHostToDevice ? host : dev, n, kind, r3_stream_));
      }
    };
    copy(cfg.state, sizeof(CUDASelectiveR3State), cudaMemcpyHostToDevice);
    copy(cfg.records, num_records * sizeof(CUDASelectiveR3Record), cudaMemcpyHostToDevice);
    copy(cfg.leaf_parent, sel_leaf_parent_.size() * sizeof(int), cudaMemcpyHostToDevice);
    copy(cfg.free_leaves, sel_free_leaves_.size() * sizeof(int), cudaMemcpyHostToDevice);
    copy(cfg.child_leaves, child_leaves.size() * sizeof(int), cudaMemcpyHostToDevice);
    const size_t first = ev + (path == 0 ? 0 : 6);
    CUDASUCCESS_OR_FATAL(cudaEventRecord(r3_events_[first], r3_stream_));
    if (path == 0) {
      LaunchSelectiveR3(cfg, r3_stream_);
    } else {
      cfg.persist = reinterpret_cast<CUDASelectiveR3Persist*>(r3_par_state_);
      cfg.order_buf = reinterpret_cast<int*>(r3_par_state_ + 256);
      cfg.rebuild = r3_levels_.empty() || FalcataDebug().r3rebuild ? 1 : 0;
      LaunchSelectiveR3Parallel(cfg, r3_stream_);
    }
    CUDASUCCESS_OR_FATAL(cudaEventRecord(r3_events_[first + 1], r3_stream_));
    copy(cfg.state, sizeof(CUDASelectiveR3State), cudaMemcpyDeviceToHost);
    copy(cfg.records, (num_records + num_leaves) * sizeof(CUDASelectiveR3Record), cudaMemcpyDeviceToHost);
    copy(cfg.frontier_leaf, sel_leaf_parent_.size() * sizeof(int), cudaMemcpyDeviceToHost);
    copy(cfg.frontier_gain, sel_leaf_parent_.size() * sizeof(double), cudaMemcpyDeviceToHost);
    // leaf_parent through apply_right
    copy(cfg.leaf_parent, reinterpret_cast<const char*>(cfg.child_leaves) -
         reinterpret_cast<const char*>(cfg.leaf_parent), cudaMemcpyDeviceToHost);
  }
  r3_pre_records_ = num_records;
  SelectiveR3ShadowLevel lvl{};
  lvl.level = static_cast<int>(sel_stat_levels_ - r3_tree_levels_start_);
  lvl.applied = live;
  lvl.frontier = static_cast<int>(sel_frontier_.size());
  lvl.binding = live + lvl.frontier > num_leaves - 1 ? 1 : 0;
  // equal gains among the live candidates: the levels the parallel kernel runs sequentially
  for (const SelectiveFrontier& f : sel_frontier_) {
    live_gains.push_back(f.gain);
  }
  std::sort(live_gains.begin(), live_gains.end());
  for (size_t i = 1; i < live_gains.size(); ++i) {
    lvl.eqgain += live_gains[i] == live_gains[i - 1] ? 1 : 0;
  }
  lvl.par_resumes = -1;
  lvl.ev = static_cast<int>(ev);
  lvl.marks = r3_pending_mark0_ ? 1 : 0;
  r3_pending_mark0_ = false;
  lvl.shadow_host_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  r3_levels_.push_back(lvl);
}

void CUDASingleGPUTreeLearner::SelectiveR3ShadowCheck() {
  const auto t0 = std::chrono::steady_clock::now();
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(r3_stream_));
  SelectiveR3ShadowLevel& lvl = r3_levels_.back();
  const bool seq_mismatch = FalcataDebug().r3seq && SelectiveR3ShadowCompare(0);
  const bool par_mismatch = FalcataDebug().r3par && SelectiveR3ShadowCompare(1);
  // the pops this level shares with the last one (the last level's frontier picks renamed to the records they
  // became): an incremental simulation (P8c) would re-run only the rest
  if (r3_levels_.size() > 1) {
    const int shared = static_cast<int>(std::min(r3_prev_order_.size(), sel_order_.size()));
    while (lvl.reuse < shared && r3_prev_order_[lvl.reuse] == sel_order_[lvl.reuse] &&
           r3_prev_classic_[lvl.reuse] == sel_order_classic_leaf_[lvl.reuse]) {
      ++lvl.reuse;
    }
  }
  r3_prev_order_ = sel_order_;
  r3_prev_classic_ = sel_order_classic_leaf_;
  for (int t = 0, k = 0; t < static_cast<int>(r3_prev_order_.size()); ++t) {
    r3_prev_order_[t] = r3_prev_order_[t] < 0 ? r3_pre_records_ + k++ : r3_prev_order_[t];
  }
  ++r3_stat_levels_;
  if (seq_mismatch || par_mismatch) {
    lvl.mismatch = 1;
    ++r3_stat_mismatches_;
  }
  lvl.shadow_host_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

bool CUDASingleGPUTreeLearner::SelectiveR3ShadowCompare(const int path) {
  size_t bytes = 0;
  const CUDASelectiveR3Config d = SelectiveR3BlobConfig(r3_pinned_blob_[path], config_->num_leaves,
                                                        r3_record_capacity_, &bytes, path == 1);
  const CUDASelectiveR3State& ds = *d.state;
  if (FalcataDebug().r3fault && ds.num_order > 0) {
    d.order_id[0] = ~d.order_id[0];  // test hook: the comparison must report this
  }
  // the first difference, in the order the host produces its results; a sequence's count, then its entries
  const char* field = nullptr;
  int pos = -1;
  int64_t host_value = 0;
  int64_t device_value = 0;
  const auto diff = [&](const char* name, const int at, const int64_t hv, const int64_t dv) {
    if (field == nullptr && hv != dv) {
      field = name;
      pos = at;
      host_value = hv;
      device_value = dv;
    }
  };
  const auto seq = [&](const char* name, const std::vector<int>& hv, const int* dv, const int dn) {
    diff(name, -1, static_cast<int64_t>(hv.size()), dn);
    for (int k = 0; k < std::min(static_cast<int>(hv.size()), dn) && field == nullptr; ++k) {
      diff(name, k, hv[k], dv[k]);
    }
  };
  std::vector<int> host_collapsed;
  std::vector<int> device_collapsed;
  for (const CUDACollapseWindow& w : sel_collapse_windows_) {
    host_collapsed.push_back(w.target_leaf);
  }
  for (int k = 0; k < ds.num_collapsed; ++k) {
    device_collapsed.push_back(d.records[d.collapsed[k]].left_leaf);
  }
  std::vector<int> host_created;
  for (const int id : sel_level_apply_) {
    host_created.push_back(sel_applied_[id].right_leaf);
  }
  diff("error", 0, 0, ds.error);
  // gains compared as bit patterns (the device reads them from its own best-split cache)
  const auto bits = [](const double v) {
    int64_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
  };
  diff("frontier", -1, static_cast<int64_t>(sel_frontier_.size()), ds.num_frontier);
  for (int k = 0; k < std::min(static_cast<int>(sel_frontier_.size()), ds.num_frontier) && field == nullptr; ++k) {
    diff("frontier_leaf", k, sel_frontier_[k].leaf, d.frontier_leaf[k]);
    diff("frontier_gain", k, bits(sel_frontier_[k].gain), bits(d.frontier_gain[k]));
  }
  seq("order", sel_order_, d.order_id, ds.num_order);
  seq("classic", sel_order_classic_leaf_, d.order_classic, ds.num_order);
  seq("collapse", host_collapsed, device_collapsed.data(), ds.num_collapsed);
  seq("freed", sel_freed_hist_slots_, d.freed, ds.num_freed);
  seq("created_right", host_created, d.apply_right, ds.num_apply);
  seq("free_list", sel_free_leaves_, d.free_leaves, ds.num_free);
  diff("allocated", -1, sel_num_allocated_, ds.num_allocated);
  diff("records", -1, static_cast<int64_t>(sel_applied_.size()), ds.num_records);
  for (int i = 0; i < std::min(static_cast<int>(sel_applied_.size()), ds.num_records) && field == nullptr; ++i) {
    const SelectiveApplied& a = sel_applied_[i];
    const CUDASelectiveR3Record& r = d.records[i];
    diff("record_parent", i, a.parent, r.parent);
    diff("record_left", i, a.left_leaf, r.left_leaf);
    diff("record_right", i, a.right_leaf, r.right_leaf);
    diff("record_kid_left", i, a.kid_left, r.kid_left);
    diff("record_kid_right", i, a.kid_right, r.kid_right);
    diff("record_dead", i, a.dead ? 1 : 0, r.dead);
    diff("record_gain", i, bits(a.gain), bits(r.gain));
  }
  for (int leaf = 0; leaf < sel_num_allocated_ && field == nullptr; ++leaf) {
    diff("leaf_parent", leaf, sel_leaf_parent_[leaf], d.leaf_parent[leaf]);
  }
  SelectiveR3ShadowLevel& lvl = r3_levels_.back();
  if (path == 1) {
    lvl.par_resumes = ds.resumes;
    lvl.par_resume_at = ds.resume_at;
    lvl.par_rounds = ds.rounds;
  }
  if (path == 0 || !FalcataDebug().r3seq) {
    lvl.pops = ds.num_order;
    lvl.collapsed = ds.num_collapsed;
    lvl.created = ds.num_apply;
  }
  if (field != nullptr) {
    fprintf(stderr, "[hybrid-diag] r3_shadow: MISMATCH tree=%" PRId64 " level=%d field=%s pos=%d host=%" PRId64
            " device=%" PRId64 " path=%s\n", sel_stat_trees_, lvl.level, field, pos, host_value, device_value,
            path == 0 ? "seq" : "par");
  }
  return field != nullptr;
}

void CUDASingleGPUTreeLearner::SelectiveR3ShadowTreeEnd() {
  if (FalcataDebug().r3shadow && !r3_levels_.empty()) {
    SynchronizeCUDADevice(__FILE__, __LINE__);
    const auto elapsed_us = [this](const int a, const int b) {
      float ms = 0.0f;
      CUDASUCCESS_OR_FATAL(cudaEventElapsedTime(&ms, r3_events_[a], r3_events_[b]));
      return 1e3 * static_cast<double>(ms);
    };
    int mismatches = 0;
    for (const SelectiveR3ShadowLevel& lvl : r3_levels_) {
      // the device idle time the host spends between the level's search and its apply (readback, simulation, apply
      // launch; the shadow's own host time taken out) and between the apply and the children's search (split-count
      // readback, bookkeeping); -1 where the level has no such span (the hand-off level's starts at the prefix's
      // return, so its readback is not in it)
      const double gap_readback = (lvl.marks & 3) == 3 ?
        std::max(0.0, elapsed_us(lvl.ev + 2, lvl.ev + 3) - lvl.shadow_host_us) : -1.0;
      const double gap_apply = (lvl.marks & 12) == 12 ? elapsed_us(lvl.ev + 4, lvl.ev + 5) : -1.0;
      mismatches += lvl.mismatch;
      fprintf(stderr, "[hybrid-diag] r3_shadow: tree=%" PRId64 " level=%d handoff=%d binding=%d applied=%d "
              "frontier=%d pops=%d reuse=%d collapsed=%d created=%d r3_us=%.2f sim_us=%.2f ties=%d gap_readback_us=%.2f "
              "gap_apply_us=%.2f shadow_host_us=%.2f par_us=%.2f par_resumes=%d par_resume_at=%d par_rounds=%d eqgain=%d tie_at=%d\n",
              sel_stat_trees_, lvl.level, lvl.handoff, lvl.binding, lvl.applied, lvl.frontier, lvl.pops, lvl.reuse,
              lvl.collapsed, lvl.created, FalcataDebug().r3seq ? elapsed_us(lvl.ev, lvl.ev + 1) : -1.0, lvl.sim_us,
              lvl.ties, gap_readback, gap_apply, lvl.shadow_host_us,
              FalcataDebug().r3par ? elapsed_us(lvl.ev + 6, lvl.ev + 7) : -1.0, lvl.par_resumes, lvl.par_resume_at, lvl.par_rounds,
              lvl.eqgain, lvl.tie_at);
    }
    fprintf(stderr, "[hybrid-diag] r3_shadow: tree=%" PRId64 " levels=%d mismatches=%d cumulative levels=%" PRId64
            " mismatches=%" PRId64 "\n", sel_stat_trees_, static_cast<int>(r3_levels_.size()), mismatches,
            r3_stat_levels_, r3_stat_mismatches_);
  }
  r3_levels_.clear();
  r3_pending_mark0_ = false;
}

void CUDASingleGPUTreeLearner::ApplyLevelBatchedSelective(std::vector<HybridAppliedSplit>* applied) {
  applied->clear();
  applied->reserve(sel_level_apply_.size());
  host_apply_split_inputs_.clear();
  size_t slot_id = 0;
  for (const int id : sel_level_apply_) {
    const SelectiveApplied& node = sel_applied_[id];
    CUDALeafSplitsStruct* smaller_slot = hybrid_pair_slots_.RawData() + slot_id;
    CUDALeafSplitsStruct* larger_slot = hybrid_pair_slots_.RawData() + slot_id + 1;
    host_apply_split_inputs_.push_back({
      cuda_best_split_finder_->leaf_best_split_info_ptr(node.left_leaf),
      node.left_leaf,
      node.right_leaf,
      node.info.inner_feature_index,
      node.info.threshold,
      static_cast<uint8_t>(node.info.default_left),
      node.info.num_cat_threshold,
      node.num_data,
      node.data_start,
      smaller_slot,
      larger_slot});
    applied->push_back({node.left_leaf, node.right_leaf, smaller_slot, larger_slot});
    slot_id += 2;
  }
  cuda_data_partition_->SplitLevelBatched(host_apply_split_inputs_);
}

void CUDASingleGPUTreeLearner::TrainSelectiveOneSync(CUDATree* tree) {
  // the speculative flow gates the children on device structs the vector plane
  // fan-out has not refreshed yet (UseOneSyncPrefix is forced off in Init)
  CHECK_LE(vec_num_targets_, 1);
  EnqueueRootLevelSearchOneSync();
  std::vector<HybridAppliedSplit> pending;  // applied splits awaiting readback
  std::vector<HybridAppliedSplit> applied;
  std::vector<int> batch_info;
  std::vector<int> child_leaves;
  while (true) {
    // the ONE device synchronization of the level
    cuda_best_split_finder_->SyncAllLeafBestSplitsToHost(sel_num_allocated_, &host_leaf_best_splits_);
    child_leaves.clear();
    if (!pending.empty()) {
      cuda_data_partition_->FinishSplitBatch(static_cast<int>(pending.size()), &batch_info);
      FinishLevelBookkeeping(pending, batch_info, nullptr, &sel_num_splits_);
      for (const HybridAppliedSplit& a : pending) {
        child_leaves.push_back(a.left);
        child_leaves.push_back(a.right);
      }
      pending.clear();
    } else if (sel_applied_.empty()) {
      child_leaves.push_back(0);  // the root candidate
    }
    SelectiveDiscoverFrontier(child_leaves);
    if (RunSelectiveLevelShadowed(child_leaves, /*handoff=*/false) == 0) {
      // no frontier candidate enters the greedy selection: by monotonicity the
      // live applied splits ARE the final leaf-wise selection
      break;
    }
    ApplyLevelBatchedSelective(&applied);
    // speculative: the children's search goes out before their statistics are
    // host-known; the next iteration's readback collects both. Nothing is
    // recorded on the tree stream here (SelectiveFinalize records the tree
    // after the loop), so the sync kernel has no record to wait for.
    EnqueueLevelBestSplitSearchSpeculative(tree, applied, nullptr);
    pending.swap(applied);
  }
}

void CUDASingleGPUTreeLearner::TrainSelectiveTwoSync(CUDATree* tree) {
  // the two-sync flow builds host-known pair descriptors, which need the host
  // root sums (a no-op unless BeforeTrain optimistically deferred the readback)
  EnsureRootSumsReadBack(tree);
  std::vector<HybridPendingPair> pairs;
  pairs.push_back({smaller_leaf_index_, larger_leaf_index_, /*parent=*/-1,
                   cuda_smaller_leaf_splits_->GetCUDAStruct(),
                   cuda_larger_leaf_splits_->GetCUDAStruct()});
  const bool use_batched_level_kernels =
    cuda_histogram_constructor_->SupportsBatchedLevel() &&
    cuda_best_split_finder_->SupportsBatchedLevel();
  // vector mode reaches selective growth only through the batched phases
  // (HybridGrowthUsable): the per-pair search fallback below is scalar-only
  CHECK(vec_num_targets_ <= 1 || use_batched_level_kernels);
  const bool hybrid_diag = FalcataDebug().diag;
  if (hybrid_diag) {
    static std::atomic<bool> diag_logged{false};
    if (!diag_logged.exchange(true, std::memory_order_relaxed)) {
      fprintf(stderr, "[hybrid-diag] selective-two-sync: batched_level_kernels=%d\n",
                   static_cast<int>(use_batched_level_kernels));
      fprintf(stderr, "[hybrid-diag] %s\n", cuda_histogram_constructor_->BatchedLevelGateDiag().c_str());
      fprintf(stderr, "[hybrid-diag] %s\n", cuda_best_split_finder_->BatchedLevelGateDiag().c_str());
    }
  }
  // vector mode: the ROOT level's planes are the fixed slab BeforeTrain filled
  // (pair 0's smaller role at [0, T), larger at [T, 2T)); every later level
  // reads the per-slot slab the plane fan-out writes
  CUDALeafSplitsStruct* vec_plane_slab =
    vec_num_targets_ > 1 ? vec_plane_structs_.RawData() : nullptr;
  std::vector<HybridAppliedSplit> applied;
  std::vector<int> batch_info;
  std::vector<int> child_leaves;
  // the levels up to the first binding level (on which every valid candidate is selected) ran on the device levels
  // (SelectiveDeviceTree); their readback stands in for the next level's search and readback
  bool search_read_back = false;
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  selective_r3_completed_ = false;
  if (use_batched_level_kernels) {
    search_read_back = TrainSelectiveDevicePrefix(tree, &pairs);
  }
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
  growth_route_ = search_read_back ? GrowthRoute::kSelectiveDevice : GrowthRoute::kSelectiveTwoSync;
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  if (selective_r3_completed_) {
    return;
  }
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
  while (true) {
    const bool handoff = search_read_back;
    if (search_read_back) {
      search_read_back = false;
      SelectiveR3ShadowMark(0);
    } else {
      SelectiveR3ShadowMark(3);
      if (use_batched_level_kernels) {
        EnqueueLevelBestSplitSearch(tree, pairs, vec_plane_slab);
      } else {
        int pair_counter = 0;
        for (const HybridPendingPair& pair : pairs) {
          EnqueuePairBestSplitSearch(tree, pair.smaller_struct, pair.larger_struct,
                                     pair.smaller, pair.larger, /*synchronize=*/false,
                                     pair_counter % CUDAHistogramConstructor::kNumHistPipelines,
                                     pair.parent);
          ++pair_counter;
        }
      }
      SelectiveR3ShadowMark(0);
      cuda_best_split_finder_->SyncAllLeafBestSplitsToHost(sel_num_allocated_, &host_leaf_best_splits_);
      if (fp_merge_state_ != nullptr) {
        FeatureParallelMergeLevel(sel_num_allocated_);
      }
      if (vec_num_targets_ > 1 && !vec_needs_full_refit_) {
        cuda_best_split_finder_->CopyLeafVecPayloadsToHost(sel_num_allocated_, &sel_leaf_vec_payloads_);
      }
    }
    child_leaves.clear();
    for (const HybridPendingPair& pair : pairs) {
      child_leaves.push_back(pair.smaller);
      if (pair.larger >= 0) {
        child_leaves.push_back(pair.larger);
      }
    }
    SelectiveDiscoverFrontier(child_leaves);
    if (RunSelectiveLevelShadowed(child_leaves, handoff) == 0) {
      break;
    }
    SelectiveR3ShadowMark(1);
    ApplyLevelBatchedSelective(&applied);
    SelectiveR3ShadowMark(2);
    pairs.clear();
    cuda_data_partition_->FinishSplitBatch(static_cast<int>(applied.size()), &batch_info);
    FinishLevelBookkeeping(applied, batch_info, &pairs, &sel_num_splits_);
    if (vec_num_targets_ > 1) {
      // the partition seeded the primary child structs (target-0 sums, plane-0
      // histogram pointers); fan them out into this level's plane structs with
      // per-target sums/values from each parent split's vector payload
      VectorLevelPlaneFanOut(applied);
      vec_plane_slab = vec_level_plane_slots_.RawData();
    }
  }
}

#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
bool CUDASingleGPUTreeLearner::TrainSelectiveDevicePrefix(CUDATree* tree, std::vector<HybridPendingPair>* pairs) {
  // Exactness (runs/device_default/P7_DYNAMIC_R1.md and SELECTIVE_PREFIX.md in the development notes): at level k the
  // host's greedy simulation (RunSelectiveLevel) holds the applied splits of levels < k (A, every one selected so far)
  // plus the level's valid frontier (S), all available (every frontier candidate's parent is applied and selected),
  // and pops while fewer than the budget num_leaves - 1 are selected. If A + S <= num_leaves - 1 it pops every one of
  // them: no collapse, every valid leaf split. That is the device level's "split every valid leaf" (the same is_valid
  // scan; leaves an earlier level did not split were invalid then and still are), so the device tests exactly this per
  // level (CUDADeviceLevelConfig::r1_binding) and stops at the first level where it fails, the first binding level,
  // which the host's selective loop then grows from the same state. Nothing else in the simulation reads a gain
  // threshold: the gates act through is_valid, which both read.
  if (!SelectiveDeviceTree()) {
    return false;
  }
  CHECK(!DeviceTreeRequested());
  PlanDeviceTreeChunks(tree);
  const int levels = DeviceLevelsToRun(/*batched_level_kernels=*/true, /*batched_level_apply=*/true);
  if (levels <= 0) {
    return false;
  }
  CHECK_EQ(levels, SelectiveUnrolledLevels());
  if (!device_levels_ready_ && !SetupDeviceLevels(SelectiveCapacityLevels(), /*record_tree=*/false)) {
    device_levels_disabled_ = true;
    return false;
  }
  // the applied splits' records (device journal and pinned readback) for every split the tree can apply, and the
  // bodies' flag (sized once per learner, before any level is enqueued or captured)
  const int max_splits = config_->num_leaves - 1;
  if (cuda_selective_prefix_split_infos_.Size() < static_cast<size_t>(max_splits)) {
    cuda_selective_prefix_split_infos_.ResizeDiscard(static_cast<size_t>(max_splits));
    SetCUDAMemory<CUDASplitInfo>(cuda_selective_prefix_split_infos_.RawData(), 0,
                                 static_cast<size_t>(max_splits), __FILE__, __LINE__);
  }
  if (pinned_selective_prefix_split_infos_count_ < static_cast<size_t>(max_splits)) {
    if (pinned_selective_prefix_split_infos_ != nullptr) {
      CUDASUCCESS_OR_FATAL(FreePinnedHost(pinned_selective_prefix_split_infos_));
      pinned_selective_prefix_split_infos_ = nullptr;
    }
    CUDASUCCESS_OR_FATAL(AllocatePinnedHost(&pinned_selective_prefix_split_infos_,
                                       static_cast<size_t>(max_splits) * sizeof(CUDASplitInfo)));
    pinned_selective_prefix_split_infos_count_ = static_cast<size_t>(max_splits);
  }
  const int cat_inner_stride = has_categorical_feature_ ? cuda_best_split_finder_->max_num_categories_in_split() : 0;
  if (cat_inner_stride > 0) {
    const size_t need_cat = static_cast<size_t>(max_splits) * static_cast<size_t>(cat_inner_stride);
    if (cuda_selective_prefix_cat_inner_.Size() < need_cat) {
      cuda_selective_prefix_cat_inner_.ResizeDiscard(need_cat);
    }
    if (pinned_selective_prefix_cat_inner_count_ < need_cat) {
      if (pinned_selective_prefix_cat_inner_ != nullptr) {
        CUDASUCCESS_OR_FATAL(FreePinnedHost(pinned_selective_prefix_cat_inner_));
        pinned_selective_prefix_cat_inner_ = nullptr;
      }
      CUDASUCCESS_OR_FATAL(AllocatePinnedHost(&pinned_selective_prefix_cat_inner_, need_cat * sizeof(uint32_t)));
      pinned_selective_prefix_cat_inner_count_ = need_cat;
    }
  }
  if (!SetupSelectiveFlag()) {
    // the device cannot map host memory: the host's selective loop grows the trees (reason setup_failed)
    device_levels_disabled_ = true;
    LogDeviceLevelsFallback(DeviceTreeReason::kSetupFailed);
    return false;
  }
  if (SelectiveR3DeviceUsable()) {
    EnsureSelectiveR3LiveBuffers(config_->num_leaves, std::max(8 * config_->num_leaves, 256));
  }
  if (FalcataDebug().diag && !selective_prefix_logged_) {
    selective_prefix_logged_ = true;
    fprintf(stderr, "[hybrid-diag] device_tree: selective device levels to the first binding level (dynamic R1): %d "
            "unrolled, then a two-level body of %d pairs relaunched; %d pair chunks\n", levels,
            SelectiveLevelMaxSplits(levels), DeviceTreeChunks(device_level_max_pairs_));
  }
  CHECK_EQ(static_cast<int>(pairs->size()), 1);
  const HybridPendingPair root_pair = (*pairs)[0];
  // the selective record of a split holds its parent's window, as leaf_data_start_ / leaf_num_data_ held it when
  // the host created the record; TrainDeviceLevels' bookkeeping overwrites those arrays level by level
  std::vector<data_size_t> window_start(static_cast<size_t>(config_->num_leaves) + 1, 0);
  std::vector<data_size_t> window_num(static_cast<size_t>(config_->num_leaves) + 1, 0);
  window_start[0] = leaf_data_start_[0];
  window_num[0] = leaf_num_data_[0];
  if (select_features_by_node_) {
    // cuda_plan key device_bynode_masks (DeviceLevelsToRun admitted per-node masks only when usable)
    BeginDeviceBynode();
  }
  // the root level's search, as the host loop's first iteration enqueues it
  EnqueueLevelBestSplitSearch(tree, *pairs, nullptr);
  const int num_splits = TrainDeviceLevels(tree, levels, pairs, /*record_split_infos=*/true);
  if (selective_r3_completed_) {
    return true;
  }
  const int* journal = pinned_device_level_journal_;
  const int levels_applied = journal[0];
  CHECK_EQ(journal[1], num_splits);
  // (no tree mirrors were replayed: the selective prefix records no device tree)
  CHECK_EQ(tree->num_leaves(), 1);
  // ---- the selective records, level by level as RunSelectiveLevel would have created them (every candidate
  // selected, no collapse, right-child indices fresh). Within a level the device numbers right children in
  // leaf-ascending order where the host numbers them in greedy order; which hybrid index (and histogram slot) a leaf
  // holds is read by no search, simulation or renumbering (see the notes), so the model is the same. ----
  const CUDASplitInfo* raw_infos = static_cast<const CUDASplitInfo*>(pinned_selective_prefix_split_infos_);
  int cursor = 0;
  int leaves = 1;
  const std::vector<int>& level_counts = device_level_journal_counts_;  // TrainDeviceLevels' tag counts
  CHECK_GE(static_cast<int>(level_counts.size()), levels_applied);
  for (int level = 0; level < levels_applied; ++level) {
    const int level_splits = level_counts[level];
    CHECK_GE(level_splits, 1);
    for (int k = 0; k < level_splits; ++k) {
      const int s = cursor + k;
      const int left = journal[kDeviceLevelJournalHeader + kDeviceLevelJournalRecord * s];
      const int right = leaves + k;
      const int* batch = device_level_batch_info_.data() + 18 * static_cast<size_t>(s);
      CHECK_EQ(batch[0], left);
      CHECK_EQ(batch[3], right);
      CHECK_LT(left, leaves);
      CHECK_LT(right, config_->num_leaves);
      CHECK(sel_leaf_live_[left]);
      // the children's windows tile the parent's (the left child keeps its start)
      CHECK_EQ(batch[2], window_start[left]);
      CHECK_EQ(batch[1] + batch[4], window_num[left]);
      CHECK_EQ(batch[5], batch[2] + batch[1]);
      const int new_id = static_cast<int>(sel_applied_.size());
      const int parent = sel_leaf_parent_[left];
      // the record written in place (one copy of the journaled record); CUDASplitInfo's assignment copies
      // the fields and never the device pointers (a default-constructed destination keeps them null), which is
      // what the host's own scrubbed best-split readback (ReadPrefetchedLeafBestSplits) hands over
      const CUDASplitInfo& raw = raw_infos[s];
      CHECK(raw.is_valid);
      CHECK_EQ(raw.inner_feature_index, journal[kDeviceLevelJournalHeader + kDeviceLevelJournalRecord * s + 1]);
      sel_applied_.emplace_back();
      SelectiveApplied& node = sel_applied_.back();
      node.parent = parent;
      node.left_leaf = left;
      node.right_leaf = right;
      node.kid_left = -1;
      node.kid_right = -1;
      node.dead = false;
      node.selected = true;
      node.data_start = window_start[left];
      node.num_data = window_num[left];
      node.info = raw;
      node.gain = node.info.gain;
      if (raw.num_cat_threshold > 0) {
        CHECK_GT(cat_inner_stride, 0);
        CHECK_LE(raw.num_cat_threshold, cat_inner_stride);
        CHECK(pinned_selective_prefix_cat_inner_ != nullptr);
        const uint32_t* cat_src = static_cast<const uint32_t*>(pinned_selective_prefix_cat_inner_) +
                                  static_cast<size_t>(s) * static_cast<size_t>(cat_inner_stride);
        node.cat_inner.assign(cat_src, cat_src + raw.num_cat_threshold);
      }
      if (parent >= 0) {
        SelectiveApplied& p = sel_applied_[parent];
        if (p.left_leaf == left) {
          p.kid_left = new_id;
        } else {
          CHECK_EQ(p.right_leaf, left);
          p.kid_right = new_id;
        }
      }
      sel_leaf_parent_[left] = new_id;
      sel_leaf_parent_[right] = new_id;
      sel_leaf_live_[right] = 1;
      sel_leaf_depth_[right] = sel_leaf_depth_[left] + 1;
      ++sel_leaf_depth_[left];
      window_start[left] = batch[2];
      window_num[left] = batch[1];
      window_start[right] = batch[5];
      window_num[right] = batch[4];
    }
    cursor += level_splits;
    leaves += level_splits;
  }
  CHECK_EQ(cursor, num_splits);
  sel_num_allocated_ = leaves;
  sel_num_splits_ = num_splits;
  sel_stat_applied_ += num_splits;
  sel_stat_levels_ += levels_applied;
  // the tree is rebuilt from the records (SelectiveFinalize); the prefix recorded no device tree and replayed no host
  // mirrors, so the tree is still in its constructor state
  if (levels_applied == 0) {
    // the root found no valid split: the host loop's first readback, with its root pair
    pairs->assign(1, root_pair);
  }
  if (FalcataDebug().diag) {
    int frontier = 0;
    for (const HybridPendingPair& pair : *pairs) {
      frontier += host_leaf_best_splits_[pair.smaller].is_valid ? 1 : 0;
      frontier += pair.larger >= 0 && host_leaf_best_splits_[pair.larger].is_valid ? 1 : 0;
    }
    // the level the host's selective loop takes over: the first binding level, or past the last applied level when
    // no leaf has a valid split (the loop only finalizes)
    fprintf(stderr, "[hybrid-diag] device_tree: selective hand-off at level %d (%s) splits=%d leaves=%d frontier=%d "
            "unrolled=%d bodies=%d graph_hits=%d graph_misses=%d\n", levels_applied,
            selective_binding_ ? "binding" : "complete", num_splits, leaves, frontier, levels, selective_bodies_,
            device_level_graph_hits_, device_level_graph_misses_);
  }
  return true;
}

bool CUDASingleGPUTreeLearner::SelectiveR3DeviceUsable() const {
  const FalcataPlan& plan = FalcataPlan::Get();
  return plan.selective_r3_device && !r3_live_oom_ && SelectiveDeviceTree() && !FalcataDebug().r3shadow &&
         config_->num_leaves >= 16 &&
         static_cast<size_t>(config_->num_leaves + 2) * sizeof(int) <= 47 * 1024;
}

void CUDASingleGPUTreeLearner::ReleaseSelectiveR3LiveBuffers() {
  if (r3_live_device_blob_ != nullptr) {
    cudaFree(r3_live_device_blob_);
    r3_live_device_blob_ = nullptr;
  }
  if (r3_live_par_state_ != nullptr) {
    cudaFree(r3_live_par_state_);
    r3_live_par_state_ = nullptr;
  }
  if (r3_live_final_device_ != nullptr) {
    cudaFree(r3_live_final_device_);
    r3_live_final_device_ = nullptr;
  }
  if (r3_live_final_pinned_ != nullptr) {
    FreePinnedHost(r3_live_final_pinned_);
    r3_live_final_pinned_ = nullptr;
  }
  r3_live_rec_info_.ClearNoThrow();
  r3_live_rec_cat_inner_.ClearNoThrow();
  r3_live_rec_data_start_.ClearNoThrow();
  r3_live_rec_num_data_.ClearNoThrow();
  r3_live_leaf_live_.ClearNoThrow();
  r3_live_final_bytes_ = 0;
  r3_live_num_leaves_ = 0;
  r3_live_record_capacity_ = 0;
  r3_live_cat_inner_stride_ = 0;
}

bool CUDASingleGPUTreeLearner::EnsureSelectiveR3LiveBuffers(const int num_leaves, const int min_record_capacity) {
  const auto oom = [this]() {
    cudaGetLastError();
    ReleaseSelectiveR3LiveBuffers();
    r3_live_oom_ = true;
    return false;
  };
  if (r3_live_flag_pinned_ == nullptr) {
    AllocatePinnedMappedHost(reinterpret_cast<void**>(&r3_live_flag_pinned_), 8 * sizeof(int), __FILE__, __LINE__);
    r3_live_flag_device_ = static_cast<int*>(MappedHostDevicePointer(r3_live_flag_pinned_));
  }
  if (r3_live_flag_device_ == nullptr) {
    return false;
  }
  const int cat_inner_stride = has_categorical_feature_ ? cuda_best_split_finder_->max_num_categories_in_split() : 0;
  const bool leaves_changed = num_leaves != r3_live_num_leaves_;
  const bool cat_changed = cat_inner_stride != r3_live_cat_inner_stride_;
  if (r3_live_device_blob_ == nullptr || leaves_changed || cat_changed ||
      min_record_capacity > r3_live_record_capacity_) {
    const int new_cap = std::max({8 * num_leaves, min_record_capacity, 256});
    if (r3_live_device_blob_ != nullptr) {
      CUDASUCCESS_OR_FATAL(cudaFree(r3_live_device_blob_));
      r3_live_device_blob_ = nullptr;
    }
    size_t blob_bytes = 0;
    SelectiveR3BlobConfig(nullptr, num_leaves, new_cap, &blob_bytes, /*parallel=*/true);
    const size_t cat_need = cat_inner_stride > 0
                                ? static_cast<size_t>(new_cap) * static_cast<size_t>(cat_inner_stride)
                                : 0;
    if (cudaMalloc(&r3_live_device_blob_, blob_bytes) != cudaSuccess ||
        !r3_live_rec_info_.TryResizeDiscard(static_cast<size_t>(new_cap)) ||
        (cat_need > 0 && !r3_live_rec_cat_inner_.TryResizeDiscard(cat_need)) ||
        !r3_live_rec_data_start_.TryResizeDiscard(static_cast<size_t>(new_cap)) ||
        !r3_live_rec_num_data_.TryResizeDiscard(static_cast<size_t>(new_cap))) {
      return oom();
    }
    if (cat_need == 0) {
      r3_live_rec_cat_inner_.Clear();
    }
    SetCUDAMemory<CUDASplitInfo>(r3_live_rec_info_.RawData(), 0, static_cast<size_t>(new_cap), __FILE__, __LINE__);
    r3_live_record_capacity_ = new_cap;
  }
  if (r3_live_par_state_ == nullptr || leaves_changed || cat_changed) {
    if (r3_live_par_state_ != nullptr) {
      CUDASUCCESS_OR_FATAL(cudaFree(r3_live_par_state_));
      r3_live_par_state_ = nullptr;
    }
    const size_t order_bytes = 6 * (static_cast<size_t>(num_leaves) + 2) * sizeof(int);
    if (cudaMalloc(&r3_live_par_state_, 256 + order_bytes) != cudaSuccess ||
        cudaMemset(r3_live_par_state_, 0, 256 + order_bytes) != cudaSuccess ||
        !r3_live_leaf_live_.TryResizeDiscard(static_cast<size_t>(num_leaves) + 2)) {
      return oom();
    }
    if (r3_live_final_device_ != nullptr) {
      CUDASUCCESS_OR_FATAL(cudaFree(r3_live_final_device_));
      r3_live_final_device_ = nullptr;
    }
    if (r3_live_final_pinned_ != nullptr) {
      CUDASUCCESS_OR_FATAL(FreePinnedHost(r3_live_final_pinned_));
      r3_live_final_pinned_ = nullptr;
    }
    SelectiveR3FinalPackConfig(nullptr, num_leaves, cat_inner_stride, &r3_live_final_bytes_);
    if (cudaMalloc(&r3_live_final_device_, r3_live_final_bytes_) != cudaSuccess ||
        AllocatePinnedHost(&r3_live_final_pinned_, r3_live_final_bytes_) != cudaSuccess) {
      return oom();
    }
    r3_live_num_leaves_ = num_leaves;
    r3_live_cat_inner_stride_ = cat_inner_stride;
  }
  return true;
}

void CUDASingleGPUTreeLearner::GrowSelectiveR3LiveRecords(const int new_record_capacity, const int current_num_records,
                                                          cudaStream_t stream) {
  const int num_leaves = r3_live_num_leaves_;
  const int cat_inner_stride = r3_live_cat_inner_stride_;
  const size_t leaves = static_cast<size_t>(num_leaves) + 2;
  size_t old_bytes = 0;
  size_t new_bytes = 0;
  const CUDASelectiveR3Config old_cfg =
      SelectiveR3BlobConfig(r3_live_device_blob_, num_leaves, r3_live_record_capacity_, &old_bytes, /*parallel=*/true);
  char* new_blob = nullptr;
  SelectiveR3BlobConfig(nullptr, num_leaves, new_record_capacity, &new_bytes, /*parallel=*/true);
  CUDAVector<CUDASplitInfo> new_info;
  CUDAVector<uint32_t> new_cat_inner;
  CUDAVector<data_size_t> new_start;
  CUDAVector<data_size_t> new_num;
  const size_t new_cat_need = cat_inner_stride > 0
                                  ? static_cast<size_t>(new_record_capacity) * static_cast<size_t>(cat_inner_stride)
                                  : 0;
  if (cudaMalloc(&new_blob, new_bytes) != cudaSuccess ||
      !new_info.TryResizeDiscard(static_cast<size_t>(new_record_capacity)) ||
      (new_cat_need > 0 && !new_cat_inner.TryResizeDiscard(new_cat_need)) ||
      !new_start.TryResizeDiscard(static_cast<size_t>(new_record_capacity)) ||
      !new_num.TryResizeDiscard(static_cast<size_t>(new_record_capacity))) {
    if (new_blob != nullptr) {
      cudaFree(new_blob);
    }
    cudaGetLastError();
    Log::Fatal("selective_r3_device: out of device memory growing record buffers to %d records", new_record_capacity);
  }
  const CUDASelectiveR3Config new_cfg =
      SelectiveR3BlobConfig(new_blob, num_leaves, new_record_capacity, &new_bytes, /*parallel=*/true);
  // Only persistent per-tree state in the blob needs copying; order_id, order_classic, rec_pos, rec_round, cand and
  // scratch arrays are rewritten on the next level (and persist/order_buf live in r3_live_par_state_).
  CUDASUCCESS_OR_FATAL(
      cudaMemcpyAsync(new_cfg.state, old_cfg.state, sizeof(CUDASelectiveR3State), cudaMemcpyDeviceToDevice, stream));
  if (current_num_records > 0) {
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(new_cfg.records, old_cfg.records,
                                         static_cast<size_t>(current_num_records) * sizeof(CUDASelectiveR3Record),
                                         cudaMemcpyDeviceToDevice, stream));
  }
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(new_cfg.leaf_parent, old_cfg.leaf_parent, leaves * sizeof(int),
                                       cudaMemcpyDeviceToDevice, stream));
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(new_cfg.free_leaves, old_cfg.free_leaves, leaves * sizeof(int),
                                       cudaMemcpyDeviceToDevice, stream));
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(const_cast<int*>(new_cfg.child_leaves), old_cfg.child_leaves,
                                       2 * leaves * sizeof(int), cudaMemcpyDeviceToDevice, stream));
  if (current_num_records > 0) {
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(new_info.RawData(), r3_live_rec_info_.RawDataReadOnly(),
                                         static_cast<size_t>(current_num_records) * sizeof(CUDASplitInfo),
                                         cudaMemcpyDeviceToDevice, stream));
    if (cat_inner_stride > 0) {
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
          new_cat_inner.RawData(), r3_live_rec_cat_inner_.RawDataReadOnly(),
          static_cast<size_t>(current_num_records) * static_cast<size_t>(cat_inner_stride) * sizeof(uint32_t),
          cudaMemcpyDeviceToDevice, stream));
    }
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(new_start.RawData(), r3_live_rec_data_start_.RawDataReadOnly(),
                                         static_cast<size_t>(current_num_records) * sizeof(data_size_t),
                                         cudaMemcpyDeviceToDevice, stream));
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(new_num.RawData(), r3_live_rec_num_data_.RawDataReadOnly(),
                                         static_cast<size_t>(current_num_records) * sizeof(data_size_t),
                                         cudaMemcpyDeviceToDevice, stream));
  }
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
  CUDASUCCESS_OR_FATAL(cudaFree(r3_live_device_blob_));
  r3_live_device_blob_ = new_blob;
  r3_live_rec_info_.Swap(&new_info);
  r3_live_rec_cat_inner_.Swap(&new_cat_inner);
  r3_live_rec_data_start_.Swap(&new_start);
  r3_live_rec_num_data_.Swap(&new_num);
  r3_live_record_capacity_ = new_record_capacity;
}

CUDASelectiveR3Config CUDASingleGPUTreeLearner::BuildSelectiveR3LiveConfig(
    const CUDADeviceLevelConfig* dl_cfg_device) const {
  size_t bytes = 0;
  CUDASelectiveR3Config cfg = SelectiveR3BlobConfig(r3_live_device_blob_, r3_live_num_leaves_,
                                                    r3_live_record_capacity_, &bytes, /*parallel=*/true);
  cfg.leaf_best = cuda_best_split_finder_->leaf_best_split_info_ptr(0);
  cfg.persist = reinterpret_cast<CUDASelectiveR3Persist*>(r3_live_par_state_);
  cfg.order_buf = reinterpret_cast<int*>(r3_live_par_state_ + 256);
  cfg.rebuild = 0;  // persist->valid == 0 triggers rebuild on the first level after R1 seed
  cfg.dl_cfg = dl_cfg_device;
  cfg.live_child_leaves = const_cast<int*>(cfg.child_leaves);
  cfg.leaf_data_start = cuda_data_partition_->cuda_leaf_data_start_mut();
  cfg.leaf_data_end = cuda_data_partition_->cuda_leaf_data_end_mut();
  cfg.leaf_num_data = cuda_data_partition_->cuda_leaf_num_data_mut();
  cfg.rec_data_start = const_cast<data_size_t*>(r3_live_rec_data_start_.RawDataReadOnly());
  cfg.rec_num_data = const_cast<data_size_t*>(r3_live_rec_num_data_.RawDataReadOnly());
  cfg.rec_info = const_cast<CUDASplitInfo*>(r3_live_rec_info_.RawDataReadOnly());
  cfg.rec_cat_inner = r3_live_cat_inner_stride_ > 0 ? r3_live_rec_cat_inner_.RawDataReadOnly() : nullptr;
  cfg.cat_inner_stride = r3_live_cat_inner_stride_;
  cfg.leaf_live = const_cast<int*>(r3_live_leaf_live_.RawDataReadOnly());
  cfg.gap_copy_once = (FalcataPlan::Get().gap_copy_once && !cuda_data_partition_->quant_gh_unseeded()) ? 1 : 0;
  return cfg;
}

void CUDASingleGPUTreeLearner::EnqueueSelectiveR3Body(const CUDADeviceLevelConfig& dl_cfg,
                                                      const CUDASelectiveR3Config& r3_cfg, const int body_levels) {
  cudaStream_t find_stream = cuda_best_split_finder_->find_stream();
  cudaStream_t apply_stream_saved = cuda_data_partition_->ExchangeApplyStream(find_stream);
  cudaStream_t hist_stream_saved = cuda_histogram_constructor_->ExchangeHistStream(find_stream);
  struct RestoreStreams {
    CUDADataPartition* partition;
    CUDAHistogramConstructor* histogram;
    CUDABestSplitFinder* finder;
    cudaStream_t apply;
    cudaStream_t hist;
    ~RestoreStreams() {
      histogram->SetDeviceLevelState(nullptr);
      histogram->SetDeviceTreeGraphParams(nullptr);
      finder->SetDeviceLevelState(nullptr);
      finder->SetDeviceTreeGraphParams(nullptr);
      finder->SetDeviceLevelSelect(nullptr);
      partition->ExchangeApplyStream(apply);
      histogram->ExchangeHistStream(hist);
    }
  } restore{cuda_data_partition_.get(), cuda_histogram_constructor_.get(), cuda_best_split_finder_.get(),
            apply_stream_saved, hist_stream_saved};
  CUDADeviceLevelState* dls = dl_cfg.state;
  const CUDADeviceLevelConfig* cfg_device = cuda_device_level_config_.RawDataReadOnly();
  // cuda_plan key device_graph_indirect: as EnqueueDeviceLevels. The body's construct / fix-subtract / find launches
  // read this tree's counts from the device config's tree_params (TrainDeviceLevels filled and uploaded them before
  // the tree's first device level) and take the bucketed shapes: DeviceLevelConstructShape, which the apply's pairs
  // block maps the construct with, buckets whenever the histogram side is indirect, whether or not these are set
  const bool hist_indirect = cuda_histogram_constructor_->UseDeviceGraphIndirect();
  const bool finder_indirect = cuda_best_split_finder_->UseDeviceGraphIndirect(hist_indirect);
  const CUDADeviceLevelConfig* indirect_cfg = (hist_indirect || finder_indirect) ? cfg_device : nullptr;
  const CUDADeviceTreeGraphParams* graph_params = &cfg_device->tree_params;
  cuda_histogram_constructor_->SetDeviceTreeGraphParams(hist_indirect ? graph_params : nullptr);
  cuda_best_split_finder_->SetDeviceTreeGraphParams(finder_indirect ? graph_params : nullptr);
  const CUDAHybridPairDescriptor* descs = cuda_hybrid_pair_descs_.RawDataReadOnly();
  const score_t* grad_scale = cuda_gradient_discretizer_->grad_scale_ptr();
  const score_t* hess_scale = cuda_gradient_discretizer_->hess_scale_ptr();
  const int num_leaves = config_->num_leaves;
  const int max_splits = num_leaves / 2;
  CHECK_LE(max_splits, device_level_max_pairs_);
  cuda_histogram_constructor_->SetDeviceLevelState(dls, /*whole_tree=*/true);
  cuda_best_split_finder_->SetDeviceLevelState(dls);
  cuda_best_split_finder_->SetDeviceLevelSelect(nullptr);
  const int chunks = dl_cfg.num_chunks > 1 ? DeviceTreeChunks(max_splits) : 1;
  for (int i = 0; i < body_levels; ++i) {
    // Guaranteed to succeed by SelectiveR3DeviceUsable()'s (num_leaves + 2) * sizeof(int) <= 47 KB shared-memory gate.
    CHECK(LaunchSelectiveR3Live(r3_cfg, find_stream));
    cuda_histogram_constructor_->ZeroHistSlotsDevice(r3_cfg.freed, &r3_cfg.state->num_freed, num_leaves, find_stream);
    if (dl_cfg.cat.infos != nullptr) {
      LaunchDeviceLevelCatBitsets(dl_cfg, max_splits, find_stream, indirect_cfg);
    }
    cuda_data_partition_->LaunchDeviceLevelApply(max_splits, dls, cfg_device, /*write_leaf_map=*/false,
                                                 /*dl_map_only=*/false, /*whole_joint_grid_bound=*/true, num_leaves);
    if (chunks > 1) {
      CHECK_EQ(dl_cfg.chunk_pairs, device_tree_chunk_pairs_);
      CHECK_LE(dl_cfg.chunk_pairs, device_level_scratch_pairs_);
      CHECK_LE(chunks, dl_cfg.num_chunks);
      cuda_histogram_constructor_->ConstructHistogramsForLevelOnly(descs, max_splits);
      for (int c = 0; c < chunks; ++c) {
        const int base = c * dl_cfg.chunk_pairs;
        const int pairs = std::min(dl_cfg.chunk_pairs, max_splits - base);
        const CUDADeviceLevelState* chunk_state = dl_cfg.chunk_states + c;
        cuda_histogram_constructor_->SetDeviceLevelState(chunk_state, /*whole_tree=*/true);
        cuda_best_split_finder_->SetDeviceLevelState(chunk_state);
        if (device_bynode_active_) {
          EnqueueDeviceBynodeChunkMasks(find_stream, /*level=*/-1, base, pairs);
        }
        cuda_histogram_constructor_->SubtractHistogramsForLevel(descs + base, pairs,
                                                                /*any_pair_needs_bit_change_copy=*/true);
        cuda_best_split_finder_->FindBestSplitsForLevel(descs + base, pairs, grad_scale, hess_scale);
      }
      cuda_histogram_constructor_->SetDeviceLevelState(dls, /*whole_tree=*/true);
      cuda_best_split_finder_->SetDeviceLevelState(dls);
    } else {
      if (device_bynode_active_) {
        EnqueueDeviceBynodeMasks(find_stream, /*level=*/-1, max_splits);
      }
      cuda_histogram_constructor_->ConstructHistogramsForLevel(descs, max_splits, /*max_num_data_in_smaller_leaf=*/0,
                                                               /*any_pair_needs_bit_change_copy=*/true);
      JoinDeviceBynode();
      cuda_best_split_finder_->FindBestSplitsForLevel(descs, max_splits, grad_scale, hess_scale);
    }
  }
  LaunchSelectiveR3BodyEnd(r3_cfg, cfg_device, r3_live_flag_device_, find_stream);
}

bool CUDASingleGPUTreeLearner::LaunchSelectiveR3BodyGraph(const CUDADeviceLevelConfig& dl_cfg,
                                                          const CUDASelectiveR3Config& r3_cfg, const int body_levels) {
  if (!cuda_histogram_constructor_->DeviceLevelGraphCapturable()) {
    return false;
  }
  std::vector<const void*> key;
  key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(0x52330000u + body_levels)));
  key.push_back(static_cast<const void*>(dl_cfg.root_struct));
  key.push_back(static_cast<const void*>(cuda_hybrid_pair_descs_.RawDataReadOnly()));
  key.push_back(static_cast<const void*>(hybrid_pair_slots_.RawDataReadOnly()));
  key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(cuda_histogram_constructor_->compact_codec())));
  // cuda_plan key device_graph_indirect: the same indirect decisions EnqueueSelectiveR3Body takes, so each side's key
  // has the layout (bucketed with graph params, or exact) of the launches the capture bakes in; the params pointer
  // those launches take is the device config's
  const bool hist_indirect = cuda_histogram_constructor_->UseDeviceGraphIndirect();
  const bool finder_indirect = cuda_best_split_finder_->UseDeviceGraphIndirect(hist_indirect);
  key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>((hist_indirect ? 1 : 0) |
                                                                     (finder_indirect ? 2 : 0))));
  key.push_back(static_cast<const void*>(cuda_device_level_config_.RawDataReadOnly()));
  cuda_histogram_constructor_->DeviceLevelGraphKey(&key, hist_indirect ? &dl_cfg.shape : nullptr);
  cuda_best_split_finder_->DeviceLevelGraphKey(&key, hist_indirect);
  cuda_data_partition_->DeviceLevelGraphKey(&key);
  key.push_back(static_cast<const void*>(dl_cfg.construct_block_start));
  key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(dl_cfg.num_chunks)));
  key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(dl_cfg.chunk_pairs)));
  key.push_back(static_cast<const void*>(dl_cfg.chunk_states));
  key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(dl_cfg.num_leaves_budget)));
  key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(dl_cfg.max_depth)));
  key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(dl_cfg.gap_block_dim)));
  key.push_back(static_cast<const void*>(r3_cfg.state));
  key.push_back(static_cast<const void*>(r3_cfg.records));
  key.push_back(static_cast<const void*>(r3_cfg.rec_info));
  key.push_back(static_cast<const void*>(r3_cfg.persist));
  key.push_back(static_cast<const void*>(r3_cfg.par_global));
  key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(r3_cfg.record_capacity)));
  key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(r3_cfg.gap_copy_once)));
  key.push_back(static_cast<const void*>(r3_live_flag_device_));
  key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(device_bynode_active_ ? 1 : 0)));
  if (dl_cfg.cat.infos != nullptr) {
    key.push_back(static_cast<const void*>(dl_cfg.cat.infos));
    key.push_back(static_cast<const void*>(dl_cfg.cat.inner_features));
    key.push_back(static_cast<const void*>(dl_cfg.cat.split_index));
    key.push_back(static_cast<const void*>(dl_cfg.cat.record_index));
    key.push_back(static_cast<const void*>(dl_cfg.cat.bitset_inner_slab));
    key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(dl_cfg.cat.bitset_inner_stride)));
    key.push_back(static_cast<const void*>(dl_cfg.cat.cat_inner_journal));
    key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(dl_cfg.cat.cat_inner_stride)));
  }
  if (device_bynode_active_) {
    key.push_back(static_cast<const void*>(device_bynode_cfg_.sample));
    key.push_back(static_cast<const void*>(device_bynode_cfg_.task_inner_feature));
    key.push_back(static_cast<const void*>(device_bynode_cfg_.rows));
    key.push_back(static_cast<const void*>(device_bynode_cfg_.tasks));
    key.push_back(static_cast<const void*>(device_bynode_cfg_.keys));
    key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(device_bynode_cfg_.num_slots)));
    key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(device_bynode_cfg_.num_tasks)));
    key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(device_bynode_cfg_.max_tasks)));
    key.push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(device_bynode_cfg_.depth_stride)));
    key.push_back(static_cast<const void*>(device_bynode_cfg_.table));
  }
  cudaStream_t find_stream = cuda_best_split_finder_->find_stream();
  for (size_t i = 0; i < device_level_graphs_.size(); ++i) {
    if (device_level_graphs_[i]->key == key) {
      if (i + 1 != device_level_graphs_.size()) {
        std::rotate(device_level_graphs_.begin() + i, device_level_graphs_.begin() + i + 1, device_level_graphs_.end());
      }
      CUDASUCCESS_OR_FATAL(cudaGraphLaunch(device_level_graphs_.back()->exec, find_stream));
      cuda_data_partition_->SwapIndexBuffers(body_levels);
      ++device_level_graph_hits_;
      return true;
    }
  }
  const size_t cache_limit = 32;
  auto candidate = std::find(selective_graph_candidates_.begin(), selective_graph_candidates_.end(), key);
  const bool new_key = candidate == selective_graph_candidates_.end();
  if (new_key) {
    ++device_level_graph_misses_;
  }
  const bool churning = device_level_graph_misses_ > 8 && device_level_graph_misses_ > device_level_graph_hits_;
  if (new_key && churning) {
    device_level_graph_disabled_ = true;
    selective_graph_candidates_.clear();
    return false;
  }
  if (new_key) {
    if (selective_graph_candidates_.size() >= cache_limit) {
      selective_graph_candidates_.erase(selective_graph_candidates_.begin());
    }
    selective_graph_candidates_.push_back(std::move(key));
    return false;
  }
  EnsureDeviceLevelCaptureStreams();
  std::unique_ptr<DeviceLevelGraph> graph(new DeviceLevelGraph());
  graph->key = key;
  {
    cudaStream_t capture_stream = device_level_capture_stream_;
    cudaStream_t saved_find_stream = cuda_best_split_finder_->ExchangeFindStream(capture_stream);
    struct RestoreCaptureStream {
      CUDABestSplitFinder* finder;
      cudaStream_t find;
      ~RestoreCaptureStream() {
        finder->ExchangeFindStream(find);
      }
    } restore_capture{cuda_best_split_finder_.get(), saved_find_stream};
    ScopedCUDAGraphCaptureLock capture_lock(gpu_device_id_);
    CUDASUCCESS_OR_FATAL(cudaStreamBeginCapture(capture_stream, cudaStreamCaptureModeThreadLocal));
    try {
      EnqueueSelectiveR3Body(dl_cfg, r3_cfg, body_levels);
    } catch (...) {
      cudaGraph_t abandoned = nullptr;
      (void)cudaStreamEndCapture(capture_stream, &abandoned);
      if (abandoned != nullptr) {
        (void)cudaGraphDestroy(abandoned);
      }
      throw;
    }
    CUDASUCCESS_OR_FATAL(cudaStreamEndCapture(capture_stream, &graph->graph));
  }
  CUDASUCCESS_OR_FATAL(cudaGraphInstantiate(&graph->exec, graph->graph, 0));
  CUDASUCCESS_OR_FATAL(cudaGraphUpload(graph->exec, find_stream));
  CUDASUCCESS_OR_FATAL(cudaGraphLaunch(graph->exec, find_stream));
  ++device_level_graph_hits_;
  selective_graph_candidates_.erase(candidate);
  if (device_level_graphs_.size() >= cache_limit) {
    device_level_graphs_.erase(device_level_graphs_.begin());
  }
  device_level_graphs_.push_back(std::move(graph));
  return true;
}

bool CUDASingleGPUTreeLearner::TrainSelectiveDeviceR3(CUDADeviceLevelConfig dl_cfg, const int r1_levels_enqueued,
                                                      const int r1_levels_applied, const int r1_total_splits) {
  cudaStream_t find_stream = cuda_best_split_finder_->find_stream();
  const int num_leaves = config_->num_leaves;
  CHECK_GE(r1_total_splits, 0);
  CHECK_LE(r1_total_splits, num_leaves - 1);
  // align index buffer parity after R1 before R3 begins reading cuda_data_indices_
  cuda_data_partition_->FinishDeviceLevels(r1_levels_enqueued, r1_levels_applied, r1_total_splits);
  const CUDADeviceLevelConfig* cfg_device = cuda_device_level_config_.RawDataReadOnly();
  CUDASelectiveR3Config r3_cfg = BuildSelectiveR3LiveConfig(cfg_device);
  LaunchSelectiveR3SeedFromR1(r3_cfg, cfg_device, cuda_data_partition_->cuda_split_info_buffer(), find_stream);
  const bool use_graph = FalcataPlan::Get().device_level_graph && !ForestSlotShared();
  constexpr int kR3BodyLevels = 2;
  const volatile int* r3_flag = r3_live_flag_pinned_;
  int r3_levels_enqueued = 0;
  int r3_bodies = 0;
  do {
    // By availability closure every selected split's ancestors are also selected, so depth <= num_leaves - 1.
    CHECK_LE(r1_levels_applied + r3_levels_enqueued, num_leaves);
    if (!(use_graph && !device_level_graph_disabled_ &&
          LaunchSelectiveR3BodyGraph(dl_cfg, r3_cfg, kR3BodyLevels))) {
      EnqueueSelectiveR3Body(dl_cfg, r3_cfg, kR3BodyLevels);
    }
    r3_levels_enqueued += kR3BodyLevels;
    ++r3_bodies;
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(find_stream));
    if (r3_flag[5] != 0) {
      // Errors: 1=leaf overflow, 2=record cap, 3=rebuild overflow, 4=NaN gain (quantized finders reject NaN,
      // defensive guard), 5=R1 handoff journal/bounds failure, 6=categorical split/feature type mismatch.
      Log::Fatal("selective_r3_device: device error %d", static_cast<int>(r3_flag[5]));
    }
    if (r3_flag[0] != 0 && r3_flag[2] + kR3BodyLevels * num_leaves > r3_live_record_capacity_) {
      const int new_cap = std::max(2 * r3_live_record_capacity_, r3_flag[2] + 4 * num_leaves);
      GrowSelectiveR3LiveRecords(new_cap, r3_flag[2], find_stream);
      if (dl_cfg.cat.infos != nullptr && dl_cfg.cat.cat_inner_stride > 0) {
        dl_cfg.cat.cat_inner_journal = r3_live_rec_cat_inner_.RawData();
        host_device_level_config_.cat.cat_inner_journal = dl_cfg.cat.cat_inner_journal;
        CopyFromHostToCUDADeviceAsync<CUDADeviceLevelConfig>(cuda_device_level_config_.RawData(), &dl_cfg, 1,
                                                             find_stream, __FILE__, __LINE__);
      }
      r3_cfg = BuildSelectiveR3LiveConfig(cfg_device);
    }
  } while (r3_flag[0] != 0);
  const int total_levels = r3_flag[1];
  const int num_order = r3_flag[3];
  const int num_allocated = r3_flag[4];
  const int total_resumes = r3_flag[6];
  const int total_displaced = r3_flag[7];
  const int r3_levels_applied = total_levels - r1_levels_applied;
  CHECK_GE(r3_levels_applied, 0);
  CHECK_LE(r3_levels_applied, r3_levels_enqueued);
  CHECK_LE(num_order, num_leaves - 1);
  CHECK_LE(num_allocated, num_leaves);
  // align index buffer parity after R3's last applied level
  cuda_data_partition_->FinishDeviceLevels(r3_levels_enqueued, r3_levels_applied, 0);
  size_t final_bytes = 0;
  const int cat_inner_stride = r3_live_cat_inner_stride_;
  const CUDASelectiveR3FinalPack d_pack =
      SelectiveR3FinalPackConfig(r3_live_final_device_, num_leaves, cat_inner_stride, &final_bytes);
  const CUDASelectiveR3FinalPack h_pack =
      SelectiveR3FinalPackConfig(r3_live_final_pinned_, num_leaves, cat_inner_stride, &final_bytes);
  LaunchSelectiveR3PackFinal(r3_cfg, d_pack, find_stream);
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(r3_live_final_pinned_, r3_live_final_device_, final_bytes,
                                       cudaMemcpyDeviceToHost, find_stream));
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(find_stream));
  sel_applied_.clear();
  sel_applied_.resize(static_cast<size_t>(num_order));
  sel_order_.resize(static_cast<size_t>(num_order));
  sel_order_classic_leaf_.resize(static_cast<size_t>(num_order));
  sel_leaf_classic_.assign(static_cast<size_t>(num_leaves) + 2, 0);
  sel_leaf_live_.assign(static_cast<size_t>(num_leaves) + 2, 0);
  for (int t = 0; t < num_order; ++t) {
    sel_order_[t] = t;
    const int classic = h_pack.order_classic[t];
    sel_order_classic_leaf_[t] = classic;
    const int left = h_pack.left_leaf[t];
    const int right = h_pack.right_leaf[t];
    SelectiveApplied& node = sel_applied_[t];
    node.left_leaf = left;
    node.right_leaf = right;
    node.dead = false;
    node.selected = true;
    node.info = h_pack.info[t];
    node.gain = node.info.gain;
    if (node.info.num_cat_threshold > 0) {
      CHECK_GT(cat_inner_stride, 0);
      CHECK_LE(node.info.num_cat_threshold, cat_inner_stride);
      CHECK(h_pack.cat_inner != nullptr);
      const uint32_t* cat_src = h_pack.cat_inner + static_cast<size_t>(t) * static_cast<size_t>(cat_inner_stride);
      node.cat_inner.assign(cat_src, cat_src + node.info.num_cat_threshold);
    }
    sel_leaf_classic_[left] = classic;
    sel_leaf_classic_[right] = t + 1;
  }
  for (int l = 0; l < num_allocated; ++l) {
    sel_leaf_live_[l] = h_pack.leaf_live[l] != 0 ? 1 : 0;
    leaf_num_data_[l] = h_pack.leaf_num_data[l];
    leaf_data_start_[l] = h_pack.leaf_data_start[l];
  }
  sel_num_allocated_ = num_allocated;
  sel_num_splits_ = num_order;
  sel_stat_applied_ += num_order;
  sel_stat_displaced_ += total_displaced;
  sel_stat_levels_ += total_levels;
  selective_r3_completed_ = true;
  if (FalcataDebug().diag) {
    fprintf(stderr, "[hybrid-diag] selective_r3_device: complete r1_levels=%d r3_levels=%d bodies=%d "
            "splits=%d allocated=%d records=%d displaced=%d resumes=%d graph_hits=%d graph_misses=%d\n",
            r1_levels_applied, r3_levels_applied, r3_bodies, num_order, num_allocated, r3_flag[2],
            total_displaced, total_resumes, device_level_graph_hits_, device_level_graph_misses_);
  }
  return true;
}
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED

void CUDASingleGPUTreeLearner::SelectiveFinalize(CUDATree* tree) {
  // the root output seeds the internal_value_ chain of the rebuilt tree (and is
  // the stump value); a no-op unless the one-sync flow deferred the readback
  EnsureRootSumsReadBack(tree);
  // the final greedy order is the last simulation's order: it selected no
  // frontier candidate, hence (by the eager collapse invariant) exactly the
  // live applied splits, in classic leaf-wise apply order with classic
  // node/leaf numbering
  std::vector<CUDATreeHostSplit> seq;
  seq.reserve(sel_order_.size());
  for (size_t t = 0; t < sel_order_.size(); ++t) {
    const int id = sel_order_[t];
    CHECK_GE(id, 0);
    const SelectiveApplied& node = sel_applied_[id];
    const int inner_feature = node.info.inner_feature_index;
    const bool is_cat_split = node.info.num_cat_threshold > 0;
    CUDATreeHostSplit s;
    s.leaf_index = sel_order_classic_leaf_[t];
    s.real_feature_index = train_data_->RealFeatureIndex(inner_feature);
    // categorical payloads carry no numerical threshold; RealThreshold would
    // index the bin-upper-bound array with garbage
    s.real_threshold = is_cat_split ? 0.0 :
      train_data_->RealThreshold(inner_feature, node.info.threshold);
    s.missing_type = static_cast<int>(train_data_->FeatureBinMapper(inner_feature)->missing_type());
    s.inner_feature_index = inner_feature;
    s.threshold_in_bin = is_cat_split ? 0 : node.info.threshold;
    if (is_cat_split) {
      // mirror LaunchConstructBitsetForCategoricalSplitKernel on host: the
      // inner bitset is over the snapshotted bin values, the real bitset over
      // categorical_bin_to_value_[offset + bin]
      CHECK_EQ(static_cast<int>(node.cat_inner.size()), node.info.num_cat_threshold);
      s.num_cat_threshold = node.info.num_cat_threshold;
      const int* bin_to_value = categorical_bin_to_value_.data() +
        categorical_bin_offsets_[inner_feature];
      uint32_t max_inner = 0;
      int max_real = 0;
      for (const uint32_t bin : node.cat_inner) {
        max_inner = std::max(max_inner, bin);
        max_real = std::max(max_real, bin_to_value[bin]);
      }
      s.cat_bitset_inner.assign(static_cast<size_t>(max_inner / 32 + 1), 0);
      s.cat_bitset.assign(static_cast<size_t>(max_real / 32 + 1), 0);
      for (const uint32_t bin : node.cat_inner) {
        s.cat_bitset_inner[bin / 32] |= (0x1u << (bin % 32));
        const uint32_t real = static_cast<uint32_t>(bin_to_value[bin]);
        s.cat_bitset[real / 32] |= (0x1u << (real % 32));
      }
    }
    s.gain = node.info.gain;
    s.default_left = node.info.default_left ? 1 : 0;
    s.left_sum_hessians = node.info.left_sum_hessians;
    s.right_sum_hessians = node.info.right_sum_hessians;
    s.left_count = node.info.left_count;
    s.right_count = node.info.right_count;
    s.left_value = node.info.left_value;
    s.right_value = node.info.right_value;
    if (vec_num_targets_ > 1 && !vec_needs_full_refit_) {
      // both children's per-target outputs from the snapshotted payload; the
      // scalar fields above are its target-0 entries
      const int num_targets = vec_num_targets_;
      CHECK_EQ(static_cast<int>(node.vec_payload.size()), kNumVecPayloadFields * num_targets);
      const auto left_begin = node.vec_payload.begin() + kVecLeftValue * num_targets;
      const auto right_begin = node.vec_payload.begin() + kVecRightValue * num_targets;
      s.vec_left_values.assign(left_begin, left_begin + num_targets);
      s.vec_right_values.assign(right_begin, right_begin + num_targets);
    }
    seq.push_back(s);
  }
  tree->RebuildFromHostSplits(seq, multiclass_exec_stream());
  const int final_num_leaves = tree->num_leaves();
  if (final_num_leaves < config_->num_leaves) {
    Log::Warning("No further splits with positive gain, training stopped with %d leaves.",
                 final_num_leaves);
  }
  // hybrid -> final leaf index map (pruned subtrees' rows were already rewritten
  // to their reverted dormant leaf at collapse time, so every row's entry names
  // a live hybrid leaf) + final per-leaf data layout, host and device
  std::vector<int> remap(sel_num_allocated_, 0);
  std::vector<data_size_t> final_num(final_num_leaves, 0);
  std::vector<data_size_t> final_start(final_num_leaves, 0);
  std::vector<data_size_t> final_global_num(nccl_communicator_ != nullptr ? final_num_leaves : 0, 0);
  int live_count = 0;
  for (int leaf = 0; leaf < sel_num_allocated_; ++leaf) {
    if (!sel_leaf_live_[leaf]) {
      continue;
    }
    const int classic = sel_leaf_classic_[leaf];
    remap[leaf] = classic;
    final_num[classic] = leaf_num_data_[leaf];
    final_start[classic] = leaf_data_start_[leaf];
    if (nccl_communicator_ != nullptr) {
      final_global_num[classic] = global_num_data_in_leaf_[leaf];
    }
    ++live_count;
  }
  CHECK_EQ(live_count, final_num_leaves);
  // the batched apply defers the row -> leaf map; with the final classic
  // layout installed below, one materialize pass writes classic leaf ids
  // directly from the final windows (replacing the old remap of per-level
  // hybrid entries, which are stale under deferral)
  cuda_data_partition_->SetLeafDataLayout(final_num, final_start, final_num_leaves);
  for (int i = 0; i < final_num_leaves; ++i) {
    leaf_num_data_[i] = final_num[i];
    leaf_data_start_[i] = final_start[i];
  }
  std::copy(final_global_num.begin(), final_global_num.end(), global_num_data_in_leaf_.begin());
  if (seq_eval_score_active_) {
    seq_eval_deferred_leaf_map_ = true;
    seq_eval_deferred_num_leaves_ = final_num_leaves;
  } else {
    cuda_data_partition_->MaterializeHybridLeafMap(final_num_leaves);
  }
  sel_last_peak_ = sel_num_allocated_;
  ++sel_stat_trees_;
  const bool hybrid_debug = FalcataDebug().debug;
  if (hybrid_debug) {
    // stderr (not the logger): churn statistics must be visible under verbose=-1
    fprintf(stderr, "[selective] trees=%" PRId64 " leaves=%d cumulative: applied=%" PRId64 " displaced=%" PRId64 " levels=%" PRId64 " sim_ms=%.1f\n",
            static_cast<int64_t>(sel_stat_trees_), final_num_leaves,
            static_cast<int64_t>(sel_stat_applied_),
            static_cast<int64_t>(sel_stat_displaced_),
            static_cast<int64_t>(sel_stat_levels_),
            sel_stat_sim_ns_ * 1e-6);
  }
}

void CUDASingleGPUTreeLearner::TrainSelective(CUDATree* tree) {
  CHECK(!whole_host_leaf_cache_stale_);
  global_timer.Start("CUDASingleGPUTreeLearner::TrainSelective");
  selective_active_ = true;
  SelectiveReset();
  // two struct slots per split of a level (levels hold at most (num_leaves+1)/2
  // splits: a level's splits plus their ancestor chains all fit the selection)
  const size_t max_slots = static_cast<size_t>(config_->num_leaves) + 2;
  if (hybrid_pair_slots_.Size() < max_slots) {
    hybrid_pair_slots_.Resize(max_slots);
  }
  // vector mode: T plane structs per slot, in the slot order the fan-out and
  // the batched vector find share
  if (vec_num_targets_ > 1 &&
      vec_level_plane_slots_.Size() < max_slots * static_cast<size_t>(vec_num_targets_)) {
    vec_level_plane_slots_.Resize(max_slots * static_cast<size_t>(vec_num_targets_));
  }
  r3_tree_levels_start_ = sel_stat_levels_;
  r3_levels_.clear();
  r3_pending_mark0_ = false;
  if (UseOneSyncPrefix()) {
    growth_route_ = GrowthRoute::kSelectiveOneSync;
    TrainSelectiveOneSync(tree);
  } else {
    TrainSelectiveTwoSync(tree);
  }
  SelectiveR3ShadowTreeEnd();
  SelectiveFinalize(tree);
  selective_active_ = false;
  global_timer.Stop("CUDASingleGPUTreeLearner::TrainSelective");
}

bool CUDASingleGPUTreeLearner::PrepareHonestSplitCUDA(cudaStream_t stream) {
  cuda_honest_est_active_ = false;
  cuda_honest_struct_active_ = false;
  if (!config_->honest) {
    return false;
  }
  if (cuda_honest_helper_ == nullptr) {
    cuda_honest_helper_.reset(new CUDAHonestTreeHelper());
  }
  const data_size_t active_cnt =
      (cuda_honest_orig_used_indices_ != nullptr) ? cuda_honest_orig_num_used_ : num_data_;
  const uint64_t sep_id = config_->honest_fixed_separation ? 0ULL : cuda_honest_tree_counter_;
  ++cuda_honest_tree_counter_;
  const data_size_t row_offset = (nccl_communicator_ != nullptr) ? global_data_start_index_ : 0;
  if (cuda_honest_helper_->SplitActiveIndices(
          cuda_honest_orig_used_indices_, active_cnt, config_->honest_seed, sep_id,
          config_->honest_ratio_leaf_examples, config_->honest_fixed_separation, stream,
#ifdef USE_NCCL
          row_offset, nccl_communicator_)) {
#else
          row_offset)) {
#endif
    cuda_honest_struct_active_ = true;
    cuda_data_partition_->SetUsedDataIndices(
        cuda_honest_helper_->structure_indices(), cuda_honest_helper_->num_structure());
    return true;
  }
  cuda_data_partition_->SetUsedDataIndices(cuda_honest_orig_used_indices_, cuda_honest_orig_num_used_);
  return false;
}

void CUDASingleGPUTreeLearner::ApplyHonestReestimateCUDA(CUDATree* tree, cudaStream_t stream) {
  if (cuda_honest_helper_ == nullptr || tree == nullptr) {
    return;
  }
  const CUDAColumnData* col_data = cuda_data_partition_->cuda_column_data();
  if (col_data == nullptr) {
    col_data = train_data_->cuda_column_data();
  }
  cuda_honest_helper_->ReestimateLeaves(
      tree, train_data_, col_data, config_, gradients_, hessians_,
#ifdef USE_NCCL
      /*is_constant_hessian=*/(hessians_ == nullptr), stream, nccl_communicator_);
#else
      /*is_constant_hessian=*/(hessians_ == nullptr), stream);
#endif
  cuda_honest_est_active_ = true;
}

Tree* CUDASingleGPUTreeLearner::Train(const score_t* gradients,
  const score_t* hessians, bool is_first_tree) {
  if (train_data_->num_features() == 0) {
    // no usable feature (all dropped by feature_pre_filter): nothing to split, and the device row data was never
    // built. GBDT does not call Train then; RF (and its forest trainer) does, and gets a single-leaf tree, as from
    // the CPU learner
    return new Tree(2, false, false);
  }
  if (cuda_wide_tree_learner_ != nullptr) {
    if (forest_next_sample_ready_) {
      col_sampler_.SetByTreeSample(forest_next_sample_);
      forest_next_sample_ready_ = false;
    } else {
      col_sampler_.ResetByTree();
    }
    col_sampler_.BeginTree(tree_count_++);
    const bool use_keyed_bynode = bynode_keyed_ && !col_sampler_.has_custom_bynode_sampling();
    const uint64_t bynode_tree_id = use_keyed_bynode ? bynode_tree_count_++ : 0ULL;
    return cuda_wide_tree_learner_->Train(gradients, hessians, &col_sampler_, boosting_on_cuda_,
                                          use_keyed_bynode, bynode_tree_id);
  }
  // a forest slot sharing the booster learner's views follows a regime it chose anew since (a parameter reset)
  cuda_histogram_constructor_->FollowSourceViews();
  MaybeInitColMajorFill();
  if (nccl_communicator_ == nullptr && fp_merge_state_ == nullptr &&
      !multigpu_ensemble_shard_ && construct_saturation_floor_ > 0 &&
      FalcataPlan::Get().batch_construct_saturation_floor != construct_saturation_floor_) {
    // see Init; written only on a change (forest slots train concurrently and all hold the same value)
    FalcataPlan::Mutable().batch_construct_saturation_floor = construct_saturation_floor_;
  }
  gradients_ = gradients;
  hessians_ = hessians;
  seq_eval_deferred_leaf_map_ = false;
  seq_eval_deferred_num_leaves_ = 0;
  oblivious_partition_deferred_ = false;
  oblivious_partition_num_leaves_ = 0;
  cudaStream_t honest_stream = multiclass_stream_active_ ? multiclass_exec_stream_ : nullptr;
  const bool honest_for_this_tree = PrepareHonestSplitCUDA(honest_stream);
  seq_eval_score_active_ = SeqEvalScoreUsable();
  LogSeqEvalScoreDiagOnce();
  // cuda_plan key leaf_map_no_zero: the gate is config-constant, so the bagged subset of the next round (set before
  // that round's Train) sees the same verdict
  const bool leaf_map_zero_dead = LeafMapZeroDead() || seq_eval_score_active_;
  cuda_data_partition_->SetLeafMapZeroDead(leaf_map_zero_dead);
  if (tree_in_progress_) {
    // the last tree threw mid-way (a device-memory failure, which a forest group retries, or any error a caller
    // caught): it may have written histogram slots beyond the last completed tree's count, and the accumulating
    // constructs (quantized, float atomics) would add the leftovers into this tree
    AbortedTreeReset();
  }
  tree_in_progress_ = true;
  if (forest_slot_ && !forest_private_column_view_) {
    ++forest_main_trees_started_;
  }
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  if (device_bynode_active_) {
    EndDeviceBynode();  // the last tree threw between its root search and its device levels
  }
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
  global_timer.Start("CUDASingleGPUTreeLearner::BeforeTrain");
  BeforeTrain();
  global_timer.Stop("CUDASingleGPUTreeLearner::BeforeTrain");
  col_sampler_.BeginTree(tree_count_++);
  if (TracksNodeKeys()) {
    // cuda_plan key level_bynode_masks: the root's node key names the tree (this learner's tree count); every
    // other node's key follows from its path (BynodeKeySplit)
    if (bynode_node_key_.size() < static_cast<size_t>(config_->num_leaves) + 2) {
      bynode_node_key_.resize(static_cast<size_t>(config_->num_leaves) + 2, 0);
    }
    cuda_best_split_finder_->SetVectorTreeId(bynode_tree_count_);
    bynode_node_key_[0] = col_sampler_.level_sampling() ? col_sampler_.node_key(0) :
      ColSampler::MixKey(bynode_tree_count_ ^ 0x3C6EF372FE94F82BULL);
    ++bynode_tree_count_;
  }
  hybrid_map_final_written_ = false;
  hybrid_map_early_written_ = false;
  hybrid_map_early_num_leaves_ = 0;
  hybrid_map_early_pending_ = false;  // map completion belongs only to the current tree
  prefetched_tree_num_leaves_ = 0;
  prefetched_tree_counts_ = false;
  // linear trees need per-leaf branch features to know which features each leaf's
  // linear model uses (mirrors the CPU LinearTreeLearner using new Tree(.., true, true)).
  const bool track_branch_features = !(config_->interaction_constraints_vector.empty()) || config_->linear_tree;
  // reusable slab for the per-tree device arrays: one allocation for the whole
  // training run instead of ~17 cudaMallocs + ~16 cudaFrees per tree (trees are
  // trained one at a time and release the slab in ToHost()); lazily (re)sized so
  // ResetConfig num_leaves changes are honored
  const size_t tree_pool_bytes = CUDATree::PooledDeviceBufferSize(config_->num_leaves);
  if (cuda_tree_pool_buffer_.Size() < tree_pool_bytes) {
    cuda_tree_pool_buffer_.ResizeDiscard(tree_pool_bytes);
    SetCUDAMemory<uint8_t>(cuda_tree_pool_buffer_.RawData(), 0, tree_pool_bytes, __FILE__, __LINE__);
  }
  if (cuda_tree_stream_ == nullptr) {
    CUDASUCCESS_OR_FATAL(cudaStreamCreate(&cuda_tree_stream_));
  }
  const int host_reserve_leaves =
      last_tree_num_leaves_ > 0 ? std::min(last_tree_num_leaves_, config_->num_leaves) : 0;
  const bool defer_root_init =
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
      vec_num_targets_ <= 1 && root_sums_deferred_ && DeviceTreeRequested() &&
      config_->tree_growth != std::string("oblivious");
#else
      false;
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
  const int tree_leaf_value_dim = vec_needs_full_refit_
      ? vec_full_targets_
      : std::max(1, vec_num_targets_);
  std::unique_ptr<CUDATree> tree(new CUDATree(config_->num_leaves, track_branch_features,
    config_->linear_tree, gpu_device_id_, has_categorical_feature_,
    cuda_tree_pool_buffer_.RawData(), tree_leaf_value_dim, &cuda_tree_cat_arena_,
    cuda_tree_stream_, &cuda_tree_leaf_arena_, host_reserve_leaves, defer_root_init));
  // set the root value by hand, as it is not handled by splits. When the root
  // sums were deferred (single-sync hybrid growth), this happens lazily in
  // EnsureRootSumsReadBack -- the root value only survives when the tree ends
  // up a stump (any split overwrites leaf 0's output on device). When full
  // vector-leaf refit is enabled, RefitFullVectorLeavesCUDA writes all T leaf
  // outputs (including leaf 0 of a stump) directly on device after growth.
  const data_size_t root_count =
      nccl_communicator_ != nullptr ? global_num_data_in_leaf_[0] : static_cast<data_size_t>(num_data_);
  if (GrowsObliviousVectorTrees()) {
    TrainObliviousVectorTree(tree.get());
    whole_host_leaf_cache_stale_ = false;
    last_tree_num_leaves_ = tree->num_leaves();
    tree_in_progress_ = false;
    return tree.release();
  }
  if (vec_num_targets_ > 1 && !vec_needs_full_refit_ && config_->post_prune_gamma > 0.0) {
    tree->RecordInternalValuesVec();
  }
  if (vec_num_targets_ > 1 && !vec_needs_full_refit_) {
    for (int t = 0; t < vec_num_targets_; ++t) {
      tree->SetLeafOutput(0, t, CUDALeafSplits::CalculateSplittedLeafOutput<true, false>(
        vec_root_sum_gradients_[t], vec_root_sum_hessians_[t],
        config_->lambda_l1, config_->lambda_l2, config_->path_smooth, config_->max_delta_step,
        root_count, 0.0));
    }
    tree->SyncLeafOutputFromHostToCUDA();
  } else if (vec_num_targets_ <= 1 && !root_sums_deferred_) {
    tree->SetLeafOutput(0, CUDALeafSplits::CalculateSplittedLeafOutput<true, false>(
      leaf_sum_gradients_[smaller_leaf_index_], leaf_sum_hessians_[smaller_leaf_index_],
      config_->lambda_l1, config_->lambda_l2,  config_->path_smooth, config_->max_delta_step,
      root_count, 0.0));
    tree->SyncLeafOutputFromHostToCUDA();
  }
  if (config_->tree_growth == std::string("oblivious")) {
    if (cuda_oblivious_trainer_ == nullptr) {
      cuda_oblivious_trainer_.reset(new CUDAObliviousTreeTrainer());
    }
    cudaStream_t exec_stream = multiclass_stream_active_ ? multiclass_exec_stream_ : nullptr;
    const CUDAColumnData* col_data = cuda_data_partition_->cuda_column_data();
    if (col_data == nullptr) {
      col_data = train_data_->cuda_column_data();
    }
    const data_size_t* used_idx =
        cuda_data_partition_->use_bagging() ? cuda_data_partition_->cuda_data_indices() : nullptr;
    const data_size_t num_used = cuda_data_partition_->root_num_data();
    ObliviousQuantizedGradInput quant_input;
    const ObliviousQuantizedGradInput* quant_ptr = nullptr;
    if (config_->use_quantized_grad && cuda_gradient_discretizer_ != nullptr) {
      quant_input.packed_gh = reinterpret_cast<const uint32_t*>(
          cuda_gradient_discretizer_->discretized_gradients_and_hessians());
      quant_input.grad_scale_ptr = cuda_gradient_discretizer_->grad_scale_ptr();
      quant_input.hess_scale_ptr = cuda_gradient_discretizer_->hess_scale_ptr();
      quant_input.num_grad_quant_bins = effective_quant_bins_;
      quant_input.hessian_ridge_quanta = oblivious_hessian_ridge_quanta_;
      quant_input.renew_leaf = effective_quant_train_renew_leaf_ && !honest_for_this_tree;
      quant_ptr = &quant_input;
    }
    cuda_oblivious_trainer_->Train(
        train_data_, col_data, config_, &col_sampler_,
        gradients_, hessians_, /*is_constant_hessian=*/(hessians_ == nullptr),
        used_idx, num_used, cuda_oblivious_tree_counter_++,
        tree.get(), cuda_data_partition_->mutable_cuda_data_index_to_leaf_index(), exec_stream, quant_ptr,
        /*allow_whole_device=*/(nccl_communicator_ == nullptr && fp_merge_state_ == nullptr),
#ifdef USE_NCCL
        fp_merge_state_, fp_rank_, fp_num_ranks_, nccl_communicator_);
#else
        fp_merge_state_, fp_rank_, fp_num_ranks_);
#endif
    if (honest_for_this_tree) {
      const bool det_order =
          (config_->deterministic || FalcataPlan::Get().nonquant_deterministic) &&
          tree->num_leaves() <= (1 << 16);
      cuda_data_partition_->PartitionFromLeafMap(
          tree->num_leaves(), exec_stream, &leaf_num_data_, &leaf_data_start_,
          /*keep_row_order=*/det_order);
      oblivious_partition_deferred_ = false;
      ApplyHonestReestimateCUDA(tree.get(), exec_stream);
    } else {
      // Defer PartitionFromLeafMap until a consumer actually needs per-leaf index windows
      // (RenewTreeOutput / FitByExistingTree); AddPredictionToScore reads the leaf map directly.
      oblivious_partition_deferred_ = true;
      oblivious_partition_num_leaves_ = tree->num_leaves();
    }
    whole_host_leaf_cache_stale_ = false;
    last_tree_num_leaves_ = tree->num_leaves();
    tree_in_progress_ = false;
    return tree.release();
  }
  if (config_->split_axis == std::string("sparse_oblique")) {
    if (!train_data_->has_raw()) {
      Log::Fatal("split_axis=sparse_oblique needs a Dataset constructed with split_axis=sparse_oblique "
                 "(it keeps the raw feature values that oblique projections are evaluated on).");
    }
    if (cuda_raw_data_double_.Size() < static_cast<size_t>(train_data_->num_numeric_features()) * static_cast<size_t>(num_data_)) {
      InitRawDataCUDA(train_data_);
    }
    if (cuda_sparse_oblique_trainer_ == nullptr) {
      cuda_sparse_oblique_trainer_.reset(new CUDASparseObliqueTrainer());
    }
    cudaStream_t exec_stream = multiclass_stream_active_ ? multiclass_exec_stream_ : nullptr;
    const data_size_t* used_idx =
        cuda_data_partition_->use_bagging() ? cuda_data_partition_->cuda_data_indices() : nullptr;
    const data_size_t num_used = cuda_data_partition_->root_num_data();
    std::vector<data_size_t> ob_leaf_starts;
    std::vector<data_size_t> ob_leaf_counts;
    cuda_sparse_oblique_trainer_->Train(
        train_data_, cuda_raw_data_double_.RawDataReadOnly(), inner_feature_to_numeric_col_, config_, &col_sampler_,
        gradients_, hessians_, /*is_constant_hessian=*/(hessians_ == nullptr),
        used_idx, num_used, cuda_sparse_oblique_tree_counter_++,
        tree.get(), cuda_data_partition_->mutable_cuda_data_index_to_leaf_index(),
        cuda_data_partition_->mutable_cuda_data_indices(),
        cuda_data_partition_->cuda_leaf_data_start_mut(),
        cuda_data_partition_->cuda_leaf_data_end_mut(),
        cuda_data_partition_->cuda_leaf_num_data_mut(),
        &ob_leaf_starts, &ob_leaf_counts, exec_stream,
        fp_merge_state_, fp_rank_,
#ifdef USE_NCCL
        fp_num_ranks_, nccl_communicator_);
#else
        fp_num_ranks_);
#endif
    if (static_cast<int>(leaf_data_start_.size()) < static_cast<int>(ob_leaf_starts.size())) {
      leaf_data_start_.resize(ob_leaf_starts.size(), 0);
      leaf_num_data_.resize(ob_leaf_counts.size(), 0);
    }
    for (size_t l = 0; l < ob_leaf_starts.size(); ++l) {
      leaf_data_start_[l] = ob_leaf_starts[l];
      leaf_num_data_[l] = ob_leaf_counts[l];
    }
    whole_host_leaf_cache_stale_ = false;
    if (config_->post_prune_gamma > 0.0 && tree->num_leaves() > 1) {
      ApplyPostPruneCUDA(tree.get(), exec_stream, /*force_merge_windows=*/true);
    }
    last_tree_num_leaves_ = tree->num_leaves();
    tree_in_progress_ = false;
    return tree.release();
  }
  if (config_->era_split_mode != std::string("none")) {
    if (cuda_era_trainer_ == nullptr) {
      cuda_era_trainer_.reset(new CUDAEraTreeTrainer());
    }
    cudaStream_t exec_stream = multiclass_stream_active_ ? multiclass_exec_stream_ : nullptr;
    const CUDAColumnData* col_data = cuda_data_partition_->cuda_column_data();
    if (col_data == nullptr) {
      col_data = train_data_->cuda_column_data();
    }
    const data_size_t* used_idx =
        cuda_data_partition_->use_bagging() ? cuda_data_partition_->cuda_data_indices() : nullptr;
    const data_size_t num_used = cuda_data_partition_->root_num_data();
    std::vector<data_size_t> era_leaf_starts;
    std::vector<data_size_t> era_leaf_counts;
    EraQuantizedGradInput era_quant;
    const EraQuantizedGradInput* era_quant_ptr = nullptr;
    if (config_->use_quantized_grad && cuda_gradient_discretizer_ != nullptr) {
      era_quant.packed_gh = reinterpret_cast<const uint32_t*>(
          cuda_gradient_discretizer_->discretized_gradients_and_hessians());
      era_quant.grad_scale_ptr = cuda_gradient_discretizer_->grad_scale_ptr();
      era_quant.hess_scale_ptr = cuda_gradient_discretizer_->hess_scale_ptr();
      era_quant.num_grad_quant_bins = effective_quant_bins_;
      era_quant.hessian_ridge_quanta = oblivious_hessian_ridge_quanta_;
      era_quant.renew_leaf = effective_quant_train_renew_leaf_ && !honest_for_this_tree;
      era_quant_ptr = &era_quant;
    }
    // a feature view without eras uses those of the training data
    const Metadata& era_metadata =
        (train_data_->metadata().eras() == nullptr) ? LabelMetadata() : train_data_->metadata();
    cuda_era_trainer_->Train(
        train_data_, era_metadata, col_data, config_, &col_sampler_,
        gradients_, hessians_, std::max(1, vec_num_targets_), vec_plane_hessian_,
        /*row_hessians=*/vec_num_targets_ > 1 && LabelMetadata().label_missing() != nullptr ? hessians_ : nullptr,
        /*is_constant_hessian=*/(hessians_ == nullptr),
        used_idx, num_used, tree.get(),
        cuda_data_partition_->mutable_cuda_data_index_to_leaf_index(),
        cuda_data_partition_->mutable_cuda_data_indices(),
        cuda_data_partition_->cuda_leaf_data_start_mut(),
        cuda_data_partition_->cuda_leaf_data_end_mut(),
        cuda_data_partition_->cuda_leaf_num_data_mut(),
        &era_leaf_starts, &era_leaf_counts, exec_stream, era_quant_ptr,
        global_num_eras_, fp_merge_state_, fp_rank_,
#ifdef USE_NCCL
        fp_num_ranks_, nccl_communicator_);
#else
        fp_num_ranks_);
#endif  // USE_NCCL
    if (static_cast<int>(leaf_data_start_.size()) < static_cast<int>(era_leaf_starts.size())) {
      leaf_data_start_.resize(era_leaf_starts.size(), 0);
      leaf_num_data_.resize(era_leaf_counts.size(), 0);
    }
    for (size_t l = 0; l < era_leaf_starts.size(); ++l) {
      leaf_data_start_[l] = era_leaf_starts[l];
      leaf_num_data_[l] = era_leaf_counts[l];
    }
    whole_host_leaf_cache_stale_ = false;
    if (config_->post_prune_gamma > 0.0 && tree->num_leaves() > 1) {
      ApplyPostPruneCUDA(tree.get(), exec_stream, /*force_merge_windows=*/true);
    }
    if (era_quant_ptr != nullptr && era_quant_ptr->renew_leaf && tree->num_leaves() > 1) {
      const bool has_monotone = !config_->monotone_constraints.empty();
      if (has_monotone && config_->post_prune_gamma > 0.0) {
        Log::Warning("quant_train_renew_leaf=true is skipped on CUDA era splitting when monotone "
                     "constraints are combined with post_prune_gamma > 0; retaining strictly "
                     "monotone quantized leaf values.");
      } else {
        cuda_era_trainer_->RenewLeafOutputs(
            tree.get(), config_, gradients_, hessians_,
            /*is_constant_hessian=*/(hessians_ == nullptr),
            cuda_data_partition_->cuda_data_indices(),
            cuda_data_partition_->cuda_leaf_data_start(),
            cuda_data_partition_->cuda_leaf_num_data(),
#ifdef USE_NCCL
            /*apply_monotone_bounds=*/has_monotone, exec_stream,
            nccl_communicator_);
#else
            /*apply_monotone_bounds=*/has_monotone, exec_stream);
#endif  // USE_NCCL
      }
    }
    if (honest_for_this_tree) {
      ApplyHonestReestimateCUDA(tree.get(), exec_stream);
    }
    if (vec_num_targets_ > 1) {
      RefitFullVectorLeavesCUDA(tree.get());
      tree->SyncLeafOutputFromCUDAToHost();
      if (tree->num_leaves() > 1) {
        tree->RecomputeInternalValuesFromLeaves();
      }
    }
    last_tree_num_leaves_ = tree->num_leaves();
    tree_in_progress_ = false;
    return tree.release();
  }
  // Config::CheckParamConflict rejects linear_tree=true with oblivious, sparse_oblique,
  // and era_split_mode, so reaching here guarantees no conflict with the branches above.
  if (config_->linear_tree && config_->linear_split_gain) {
    if (cuda_pl_trainer_ == nullptr) {
      cuda_pl_trainer_.reset(new CUDAPiecewiseLinearTreeTrainer());
    }
    cudaStream_t exec_stream = multiclass_stream_active_ ? multiclass_exec_stream_ : nullptr;
    const CUDAColumnData* col_data = cuda_data_partition_->cuda_column_data();
    if (col_data == nullptr) {
      col_data = train_data_->cuda_column_data();
    }
    const data_size_t* used_idx =
        cuda_data_partition_->use_bagging() ? cuda_data_partition_->cuda_data_indices() : nullptr;
    const data_size_t num_used = cuda_data_partition_->root_num_data();
    std::vector<data_size_t> pl_leaf_starts;
    std::vector<data_size_t> pl_leaf_counts;
    cuda_pl_trainer_->Train(
        train_data_, col_data, cuda_raw_data_.RawDataReadOnly(),
        inner_feature_to_numeric_col_, config_, &col_sampler_,
        gradients_, hessians_, /*is_constant_hessian=*/(hessians_ == nullptr),
        used_idx, num_used, tree.get(),
        cuda_data_partition_->mutable_cuda_data_index_to_leaf_index(),
        cuda_data_partition_->mutable_cuda_data_indices(),
        cuda_data_partition_->cuda_leaf_data_start_mut(),
        cuda_data_partition_->cuda_leaf_data_end_mut(),
        cuda_data_partition_->cuda_leaf_num_data_mut(),
        &pl_leaf_starts, &pl_leaf_counts, exec_stream,
        fp_merge_state_, fp_rank_,
#ifdef USE_NCCL
        fp_num_ranks_, nccl_communicator_);
#else
        fp_num_ranks_);
#endif
    if (static_cast<int>(leaf_data_start_.size()) < static_cast<int>(pl_leaf_starts.size())) {
      leaf_data_start_.resize(pl_leaf_starts.size(), 0);
      leaf_num_data_.resize(pl_leaf_counts.size(), 0);
    }
    for (size_t l = 0; l < pl_leaf_starts.size(); ++l) {
      leaf_data_start_[l] = pl_leaf_starts[l];
      leaf_num_data_[l] = pl_leaf_counts[l];
    }
    whole_host_leaf_cache_stale_ = false;
    if (config_->post_prune_gamma > 0.0 && tree->num_leaves() > 1) {
      ApplyPostPruneCUDA(tree.get(), exec_stream, /*force_merge_windows=*/true);
    }
    // Fit final linear leaf models from tree 0 onward when linear_split_gain=true.
    CalculateLinearCUDA(tree.get(), gradients_, hessians_, /*is_first_tree=*/false);
    last_tree_is_linear_ = true;
    last_tree_num_leaves_ = tree->num_leaves();
    tree_in_progress_ = false;
    return tree.release();
  }
  int num_splits_done = 0;
  bool pair_search_cached = false;
  ForceSplitsCUDA(tree.get(), &num_splits_done, &pair_search_cached);
  bool selective_handled = false;
  bool batched_apply_ran = false;
  CheckMultiGPUFlowUsable(num_splits_done);
  if (config_->use_quantized_grad && !(!pair_search_cached && num_splits_done == 0 && HybridGrowthUsable() && !UseSelectiveGrowth())) {
    // every quantized flow but the level prefix reads the root sums on the host: a no-op unless BeforeTrain
    // deferred them (async_tree_start; TrainLevelWisePrefix reads them back itself)
    EnsureRootSumsReadBack(tree.get());
  }
  prefix_completes_tree_ = false;
  prefix_final_leaves_before_ = -1;
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  device_tree_completed_ = false;
#ifdef FALCATA_WHOLE_MAP_ONLY_FAULT_TEST
  WholeMapOnlyFaultCheckpoint(this, WholeMapOnlyFaultPoint::AfterTrainFlagsReset);
#endif
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
  if (FalcataDebug().diag && select_features_by_node_) {
    // per-node masks: which draws and which flow (once per process; tests/python_package_test/test_cuda_bynode_level.py)
    static std::atomic<bool> bynode_diag_logged{false};
    if (!bynode_diag_logged.exchange(true, std::memory_order_relaxed)) {
      const bool level = num_splits_done == 0 && HybridGrowthUsable();
      fprintf(stderr, "[bynode-diag] masks=%s flow=%s%s\n", bynode_keyed_ ? "keyed" : "shared-stream",
              !level ? "per-split" : UseSelectiveGrowth() ? "selective" : "prefix",
              !level ? "" : UseOneSyncPrefix() ? "-one-sync" : "-two-sync");
    }
  }
  growth_route_ = GrowthRoute::kClassic;  // the controllers below name themselves
  device_levels_refusal_ = DeviceTreeReason::kNone;
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  if (FalcataDebug().diag && FalcataPlan::Get().device_levels && !DeviceTreeRequested()) {
    // the device_levels prefix's own fallbacks (a refused complete device tree reports on its reason line instead)
    if (!config_->use_quantized_grad || num_splits_done != 0 || !HybridGrowthUsable()) {
      LogDeviceLevelsFallback(DeviceTreeRefusal());
    } else if (UseSelectiveGrowth() && !FalcataPlan::Get().device_tree) {
      // (selective trees on the device levels report their own fallbacks)
      LogDeviceLevelsFallback(DeviceTreeReason::kPlanOff);
    }
    device_levels_refusal_ = DeviceTreeReason::kNone;  // only the flows' own refusals name a route's prefix
  }
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
  // a level prefix without a split leaves its batched root histogram in leaf 0's slot, which the tail's classic
  // root construct would accumulate onto
  bool level_root_hist_built = false;
  const bool skip_hybrid = force_classic_growth_once_;
  force_classic_growth_once_ = false;
  if (skip_hybrid) {
    EnsureRootSumsReadBack(tree.get());
  }
  if (!skip_hybrid && !pair_search_cached && num_splits_done == 0 && HybridGrowthUsable()) {
    if (UseSelectiveGrowth()) {
      // budget-limited exact grow-then-prune: builds the COMPLETE tree
      // (including the final pruned structure); no leaf-wise tail runs
      TrainSelective(tree.get());
      selective_handled = true;
    } else {
      global_timer.Start("CUDASingleGPUTreeLearner::TrainLevelWisePrefix");
      num_splits_done = TrainLevelWisePrefix(tree.get());
      global_timer.Stop("CUDASingleGPUTreeLearner::TrainLevelWisePrefix");
      level_root_hist_built = num_splits_done == 0;
      batched_apply_ran = num_splits_done > 0;
      // every current leaf already has a cached best-split candidate; the first
      // tail iteration must not redo the pair search
      pair_search_cached = num_splits_done > 0;
    }
    // Batched/selective/device-level paths commit splits from estimated row counts before
    // partitioning. If row weights and permissive leaf limits produced an empty child leaf,
    // reset and re-grow this tree on the classic per-split loop which undoes empty splits
    // before committing them (matching CPU SerialTreeLearner::SplitInner).
    if (HasEmptyLeafInTree(tree.get(), root_count)) {
      Log::Debug("CUDA batched/selective/device-level tree produced an empty child leaf; retrying on classic path.");
      if (!selective_handled) {
        // Return the learner's categorical arena before rebuilding the tree on the same slab.
        tree->ToHost();
      }
      tree.reset();
      tree.reset(new CUDATree(config_->num_leaves, track_branch_features,
        config_->linear_tree, gpu_device_id_, has_categorical_feature_,
        cuda_tree_pool_buffer_.RawData(), tree_leaf_value_dim, &cuda_tree_cat_arena_,
        cuda_tree_stream_, &cuda_tree_leaf_arena_, host_reserve_leaves, /*defer_root_init=*/false));
      ResetTreeStateForClassicRetry(tree.get());
      selective_handled = false;
      batched_apply_ran = false;
      level_root_hist_built = false;
      pair_search_cached = false;
      num_splits_done = 0;
      prefix_completes_tree_ = false;
      prefix_final_leaves_before_ = -1;
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
      device_tree_completed_ = false;
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
      growth_route_ = GrowthRoute::kClassic;
    }
  }
  // cuda_plan key skip_empty_tail: after a level prefix that ended on a complete final level the tail's search can
  // only find every cached candidate invalid; report the stop it would report without running it (the batched
  // apply invalidates the final level's children)
  const bool tail_known_empty =
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
    device_tree_completed_ ||
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
    (FalcataPlan::Get().skip_empty_tail && batched_apply_ran && prefix_completes_tree_);
  CHECK(!whole_host_leaf_cache_stale_ || tail_known_empty);
  if (tail_known_empty && !selective_handled && num_splits_done < config_->num_leaves - 1) {
    Log::Warning("No further splits with positive gain, training stopped with %d leaves.", (num_splits_done + 1));
  }
  for (int i = num_splits_done; !selective_handled && !tail_known_empty && i < config_->num_leaves - 1; ++i) {
    if (!pair_search_cached) {
      if (i == 0 && level_root_hist_built) {
        // the classic root construct accumulates into an assumed-zero slot: clear the batched root histogram
        cuda_histogram_constructor_->ZeroHistSlots({0});
      }
      if (vec_num_targets_ > 1) {
        EnqueuePairBestSplitSearchVector(tree.get(), smaller_leaf_index_, larger_leaf_index_);
        if (fp_merge_state_ != nullptr) {
          FeatureParallelMergePair(smaller_leaf_index_, larger_leaf_index_);
        }
      } else {
        EnqueuePairBestSplitSearch(tree.get(),
          cuda_smaller_leaf_splits_->GetCUDAStruct(),
          cuda_larger_leaf_splits_->GetCUDAStruct(),
          smaller_leaf_index_, larger_leaf_index_, /*synchronize=*/true);
        if (fp_merge_state_ != nullptr) {
          FeatureParallelMergePair(smaller_leaf_index_, larger_leaf_index_);
        }
      }
    }
    pair_search_cached = false;
    global_timer.Start("CUDASingleGPUTreeLearner::FindBestFromAllSplits");
    const CUDASplitInfo* best_split_info = nullptr;
    if (smaller_leaf_index_ >= 0 && larger_leaf_index_ >= 0) {
      best_split_info = cuda_best_split_finder_->FindBestFromAllSplits(
        tree->num_leaves(),
        smaller_leaf_index_,
        larger_leaf_index_,
        &leaf_best_split_feature_[smaller_leaf_index_],
        &leaf_best_split_threshold_[smaller_leaf_index_],
        &leaf_best_split_default_left_[smaller_leaf_index_],
        &leaf_best_split_feature_[larger_leaf_index_],
        &leaf_best_split_threshold_[larger_leaf_index_],
        &leaf_best_split_default_left_[larger_leaf_index_],
        &best_leaf_index_,
        &num_cat_threshold_);
    } else if (smaller_leaf_index_ >= 0) {
      best_split_info = cuda_best_split_finder_->FindBestFromAllSplits(
        tree->num_leaves(),
        smaller_leaf_index_,
        larger_leaf_index_,
        &leaf_best_split_feature_[smaller_leaf_index_],
        &leaf_best_split_threshold_[smaller_leaf_index_],
        &leaf_best_split_default_left_[smaller_leaf_index_],
        nullptr,
        nullptr,
        nullptr,
        &best_leaf_index_,
        &num_cat_threshold_);
    } else {
      best_split_info = cuda_best_split_finder_->FindBestFromAllSplits(
        tree->num_leaves(),
        -1,
        -1,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        &best_leaf_index_,
        &num_cat_threshold_);
    }
    global_timer.Stop("CUDASingleGPUTreeLearner::FindBestFromAllSplits");

    if (UseShadowMonotoneTree()) {
      if (smaller_leaf_index_ >= 0) {
        monotone_best_splits_[smaller_leaf_index_].gain =
          (leaf_best_split_feature_[smaller_leaf_index_] >= 0) ? 1.0 : kMinScore;
      }
      if (larger_leaf_index_ >= 0) {
        monotone_best_splits_[larger_leaf_index_].gain =
          (leaf_best_split_feature_[larger_leaf_index_] >= 0) ? 1.0 : kMinScore;
      }
    }

    if (best_leaf_index_ == -1) {
      if (std::getenv("FALCATA_DEBUG_SPLITS") != nullptr) {
        CUDALeafSplitsStruct sdbg;
        CopyFromCUDADeviceToHost<CUDALeafSplitsStruct>(&sdbg, cuda_smaller_leaf_splits_->GetCUDAStruct(), 1, __FILE__, __LINE__);
        double hist_head[16];
        CopyFromCUDADeviceToHost<double>(hist_head, cuda_histogram_constructor_->cuda_hist_pointer(), 16, __FILE__, __LINE__);
        fprintf(stderr, "CUDANOSPLIT iter=%d leaf=%d n=%d sg=%.17g sh=%.17g gain=%.17g hist0..7=", i,
                sdbg.leaf_index, sdbg.num_data_in_leaf, sdbg.sum_of_gradients, sdbg.sum_of_hessians, sdbg.gain);
        for (int hh = 0; hh < 16; ++hh) fprintf(stderr, "%.6g ", hist_head[hh]);
        fprintf(stderr, "\n");
      }
      Log::Warning("No further splits with positive gain, training stopped with %d leaves.", (i + 1));
      break;
    }
    if (std::getenv("FALCATA_DEBUG_SPLITS") != nullptr) {
      CUDASplitInfo dbg;
      CopyFromCUDADeviceToHost<CUDASplitInfo>(&dbg, best_split_info, 1, __FILE__, __LINE__);
      dbg.ScrubDevicePointers();
      fprintf(stderr, "CUDASPLIT leaf=%d feat=%d thr=%u gain=%.17g slg=%.17g slh=%.17g lc=%d rc=%d\n",
              best_leaf_index_, dbg.inner_feature_index, dbg.threshold, dbg.gain,
              dbg.left_sum_gradients, dbg.left_sum_hessians, dbg.left_count, dbg.right_count);
    }

    if (FalcataDebug().bynode && select_features_by_node_ &&
        best_leaf_index_ < static_cast<int>(debug_bynode_masks_.size())) {
      const std::vector<int8_t>& mask = debug_bynode_masks_[best_leaf_index_];
      std::string bits(mask.size(), '0');
      for (size_t f = 0; f < mask.size(); ++f) {
        bits[f] = mask[f] ? '1' : '0';
      }
      fprintf(stderr, "BYNODE leaf=%d feat=%d mask=%s\n", best_leaf_index_,
              leaf_best_split_feature_[best_leaf_index_], bits.c_str());
    }
    global_timer.Start("CUDASingleGPUTreeLearner::Split");
    if (num_cat_threshold_ > 0) {
      ConstructBitsetForCategoricalSplit(best_split_info);
    }

    CUDASplitInfo host_monotone_split;
    if (UseShadowMonotoneTree()) {
      CopyFromCUDADeviceToHost<CUDASplitInfo>(&host_monotone_split, best_split_info, 1, __FILE__, __LINE__);
      host_monotone_split.ScrubDevicePointers();
    }

    const int right_leaf_index = ApplySplit(
        tree.get(), best_split_info, best_leaf_index_,
        UseShadowMonotoneTree() ? &host_monotone_split : nullptr);
    if (right_leaf_index < 0) {
      // Split produced an empty child after partitioning and was undone before committing.
      cuda_best_split_finder_->InvalidateLeafBestSplit(best_leaf_index_, -1);
      leaf_best_split_feature_[best_leaf_index_] = -1;
      if (UseShadowMonotoneTree()) {
        monotone_best_splits_[best_leaf_index_].gain = kMinScore;
      }
      smaller_leaf_index_ = -1;
      larger_leaf_index_ = -1;
      pair_search_cached = true;
      --i;
      global_timer.Stop("CUDASingleGPUTreeLearner::Split");
      continue;
    }

    if (UseShadowMonotoneTree()) {
      const int split_inner_feature = leaf_best_split_feature_[best_leaf_index_];
      const bool is_numerical_split =
        train_data_->FeatureBinMapper(split_inner_feature)->bin_type() == BinType::NumericalBin;
      SplitInfo si;
      si.feature = train_data_->RealFeatureIndex(split_inner_feature);
      si.threshold = leaf_best_split_threshold_[best_leaf_index_];
      si.default_left = (leaf_best_split_default_left_[best_leaf_index_] != 0);
      si.left_output = host_monotone_split.left_value;
      si.right_output = host_monotone_split.right_value;
      si.monotone_type = is_numerical_split ? monotone_constraints_[split_inner_feature] : 0;
      const auto leaves_need_update = cuda_leaf_constraints_->Update(
        is_numerical_split, best_leaf_index_, right_leaf_index, si.monotone_type,
        host_monotone_split.right_value, host_monotone_split.left_value,
        split_inner_feature, si, monotone_best_splits_);
      auto sync_leaf_bounds = [&](int leaf_idx) {
        if (use_monotone_intermediate_) {
          const auto* entry = static_cast<const BasicConstraintEntry*>(cuda_leaf_constraints_->Get(leaf_idx));
          leaf_constraint_min_[leaf_idx] = entry->min;
          leaf_constraint_max_[leaf_idx] = entry->max;
        }
      };
      sync_leaf_bounds(best_leaf_index_);
      sync_leaf_bounds(right_leaf_index);
      for (const int u_leaf : leaves_need_update) {
        sync_leaf_bounds(u_leaf);
        RecomputeBestSplitForMonotoneLeaf(tree.get(), u_leaf);
      }
    } else if (use_monotone_constraints_ && vec_num_targets_ <= 1) {  // vector leaves: ApplySplit bounds the children
      const int split_inner_feature = leaf_best_split_feature_[best_leaf_index_];
      const bool is_numerical_split =
        train_data_->FeatureBinMapper(split_inner_feature)->bin_type() == BinType::NumericalBin;
      double host_left_value = 0.0;
      double host_right_value = 0.0;
      CopyFromCUDADeviceToHost<double>(&host_left_value, &best_split_info->left_value, 1, __FILE__, __LINE__);
      CopyFromCUDADeviceToHost<double>(&host_right_value, &best_split_info->right_value, 1, __FILE__, __LINE__);
      UpdateLeafConstraints(best_leaf_index_, right_leaf_index, split_inner_feature,
                            host_left_value, host_right_value, is_numerical_split);
    }

    if (nccl_communicator_ != nullptr) {
      smaller_leaf_index_ = (nccl_last_est_left_count_ < nccl_last_est_right_count_ ? best_leaf_index_ : right_leaf_index);
      larger_leaf_index_ = (smaller_leaf_index_ == best_leaf_index_ ? right_leaf_index : best_leaf_index_);
      const int best_leaf_hist_index = leaf_to_hist_index_map_[best_leaf_index_];
      leaf_to_hist_index_map_[smaller_leaf_index_] = right_leaf_index;
      leaf_to_hist_index_map_[larger_leaf_index_] = best_leaf_hist_index;
    } else {
      smaller_leaf_index_ = (leaf_num_data_[best_leaf_index_] < leaf_num_data_[right_leaf_index] ? best_leaf_index_ : right_leaf_index);
      larger_leaf_index_ = (smaller_leaf_index_ == best_leaf_index_ ? right_leaf_index : best_leaf_index_);
    }

    if (config_->use_quantized_grad) {
      cuda_gradient_discretizer_->SetNumBitsInHistogramBin<false>(
        best_leaf_index_, right_leaf_index, leaf_num_data_[best_leaf_index_], leaf_num_data_[right_leaf_index]);
      if (larger_leaf_index_ >= 0) {
        const int8_t sb = cuda_gradient_discretizer_->GetHistBitsInLeaf<false>(smaller_leaf_index_);
        const int8_t lb = cuda_gradient_discretizer_->GetHistBitsInLeaf<false>(larger_leaf_index_);
        if (lb < sb) {
          cuda_gradient_discretizer_->SetHistBitsInLeaf<false>(larger_leaf_index_, sb);
        }
      }
      if (nccl_communicator_ != nullptr) {
        cuda_gradient_discretizer_->SetNumBitsInHistogramBin<true>(
          best_leaf_index_, right_leaf_index, global_num_data_in_leaf_[best_leaf_index_], global_num_data_in_leaf_[right_leaf_index]);
        if (larger_leaf_index_ >= 0) {
          const int8_t sb = cuda_gradient_discretizer_->GetHistBitsInLeaf<true>(smaller_leaf_index_);
          const int8_t lb = cuda_gradient_discretizer_->GetHistBitsInLeaf<true>(larger_leaf_index_);
          if (lb < sb) {
            cuda_gradient_discretizer_->SetHistBitsInLeaf<true>(larger_leaf_index_, sb);
          }
        }
      }
    }
    global_timer.Stop("CUDASingleGPUTreeLearner::Split");
  }
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  // When device_tree_completed_ is true, TrainDeviceLevels already called
  // cudaStreamSynchronize(find_stream) (blocking stream), which covers stream 0
  // (tree_start_uploads_ and tree_meta_batch_), find_stream, tree_stream, and
  // bynode_stream_ (joined to find_stream). Skipping SynchronizeCUDADevice here
  // avoids a redundant device-wide sync and preserves prefetch_stream_ overlap.
  if (!device_tree_completed_) {
    SynchronizeCUDADevice(__FILE__, __LINE__);
  } else if (prefill_launched_this_tree_) {
    // cuda_plan key compact_prefill / compact_prefill_dt: this tree launched the next tree's prefill, whose
    // prefetch_stream_ work is still in flight by design.
    if (!selective_handled && !config_->linear_tree && nccl_communicator_ == nullptr &&
        FalcataPlan::Get().compact_prefill_dt) {
      // Synchronize stream 0 rather than the whole device so the low-priority non-blocking prefetch_stream_
      // continues overlapping ToHost, score update, and next-tree gradients. (The prefill itself enqueues nothing
      // on stream 0; this keeps the releases below safe should a prefill-path upload ever go through stream 0.)
      CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(0));
    } else {
      // the shapes the prefill does not narrow the sync for (selective trees, whose R3 bodies run on a
      // non-blocking stream; linear trees; NCCL; the legacy BeforeTrain-time prefill): wait for everything
      SynchronizeCUDADevice(__FILE__, __LINE__);
    }
  }
#else
  SynchronizeCUDADevice(__FILE__, __LINE__);
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
  // cuda_plan key async_tree_start: every upload this tree made from a function-local buffer has completed
  cuda_histogram_constructor_->ReleaseTreeStartUploads();
  tree_start_uploads_.Release();
  tree_meta_batch_.Release();
  // The counts the split finder recorded are estimates (see below): the data partition's exact per-leaf counts
  // cuda_plan key readback_kernel: when the exact counts were already copied into the staging buffer behind the
  // tree's slab (one stream synchronize for both, see early_to_host below), their offset there; 0 = not prefetched
  size_t prefetched_counts_offset = 0;
  const auto sync_node_counts = [&]() {
    if (tree->num_leaves() <= 0) {
      return;
    }
    if (nccl_communicator_ != nullptr) {
      tree->SyncNodeCountsFromPartition(global_num_data_in_leaf_.data(), tree->num_leaves());
      return;
    }
    if (tree->num_leaves() > 0) {
      const size_t count_bytes = static_cast<size_t>(tree->num_leaves()) * sizeof(data_size_t);
      if (prefetched_counts_offset > 0) {
        const auto* counts = reinterpret_cast<const data_size_t*>(
            static_cast<const uint8_t*>(readback_staging_) + prefetched_counts_offset);
        tree->SyncNodeCountsFromPartition(counts, tree->num_leaves());
        return;
      }
      if (EnsureReadbackStaging(count_bytes)) {
        // cuda_plan key readback_kernel: copy kernel on the default stream into the mapped pinned staging
        CopyFromCUDADeviceToMappedHost(readback_staging_device_, readback_staging_,
                                       cuda_data_partition_->cuda_leaf_num_data(), count_bytes, __FILE__, __LINE__);
        tree->SyncNodeCountsFromPartition(reinterpret_cast<const data_size_t*>(readback_staging_), tree->num_leaves());
        return;
      }
      std::vector<data_size_t> leaf_num_data(static_cast<size_t>(tree->num_leaves()));
      CopyFromCUDADeviceToHost<data_size_t>(leaf_num_data.data(),
        cuda_data_partition_->cuda_leaf_num_data(), leaf_num_data.size(), __FILE__, __LINE__);
      tree->SyncNodeCountsFromPartition(leaf_num_data);
    }
  };
  // cuda_plan key async_tree_start: the tree's host copy and the exact counts read nothing the leaf-map pass
  // writes, so they are read back first and the pass runs while the host finalizes the tree (the readbacks
  // would otherwise wait for it); not with leaf renewal or linear trees, which use the map before the copy
  const bool early_to_host = AsyncTreeStart() && batched_apply_ran && !selective_handled &&
    !(config_->use_quantized_grad && effective_quant_train_renew_leaf_) && !config_->linear_tree &&
    !vec_needs_full_refit_;
  // cuda_plan key readback_kernel: the tree's pooled slab is read back through the mapped pinned staging
  const auto tree_to_host = [&](const std::function<void()>& after_device_copy, const bool slab_in_staging) {
    const size_t slab_bytes = CUDATree::PooledDeviceBufferSize(config_->num_leaves);
    if (EnsureReadbackStaging(slab_bytes)) {
      tree->ToHost(readback_staging_, readback_staging_device_, readback_staging_bytes_, after_device_copy,
                   slab_in_staging);
    } else {
      tree->ToHost(nullptr, nullptr, 0, after_device_copy);
    }
  };
  if (early_to_host) {
    // cuda_plan key readback_kernel: the exact counts' copy kernel goes out first into the staging buffer past the
    // slab, so the slab's synchronize in ToHost covers both copies (same default stream; nothing between writes the
    // counts) and the counts need no round trip of their own
    const size_t slab_bytes = CUDATree::PooledDeviceBufferSize(config_->num_leaves);
    const size_t counts_offset = (slab_bytes + 255) / 256 * 256;
    const size_t count_bytes = static_cast<size_t>(tree->num_leaves()) * sizeof(data_size_t);
    // cuda_plan key final_readback_first: both already copied with the final level's readback (PrefetchTreeReadback)
    const bool slab_prefetched = prefetched_tree_num_leaves_ > 0 && prefetched_tree_num_leaves_ == tree->num_leaves();
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
    if (FalcataDebug().diag && device_tree_completed_) {
      fprintf(stderr, "[hybrid-diag] device_tree_end_readback: consume slab=%d counts=%d leaves=%d\n",
              slab_prefetched ? 1 : 0, slab_prefetched && prefetched_tree_counts_ ? 1 : 0, tree->num_leaves());
    }
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
    if (slab_prefetched) {
      if (prefetched_tree_counts_) {
        prefetched_counts_offset = counts_offset;
      }
    } else if (nccl_communicator_ == nullptr && tree->num_leaves() > 0 &&
        EnsureReadbackStaging(counts_offset + count_bytes)) {
      LaunchCopyToMappedHost(static_cast<uint8_t*>(readback_staging_device_) + counts_offset,
                             cuda_data_partition_->cuda_leaf_num_data(), count_bytes, __FILE__, __LINE__);
      prefetched_counts_offset = counts_offset;
    }
    // cuda_plan key final_readback_first: the final level's residual-leaf map pass goes out right after the tree's
    // device copy and runs while the host scatters and releases it; the exact counts are read before it (by the
    // slab's synchronize when prefetched above, otherwise here, applied after the copy as below)
    std::function<void()> after_device_copy;
    std::vector<data_size_t> counts_read_first;
    if (hybrid_map_early_pending_) {
      if (prefetched_counts_offset == 0 && nccl_communicator_ == nullptr && tree->num_leaves() > 0) {
        counts_read_first.resize(static_cast<size_t>(tree->num_leaves()));
        CopyFromCUDADeviceToHost<data_size_t>(counts_read_first.data(),
          cuda_data_partition_->cuda_leaf_num_data(), counts_read_first.size(), __FILE__, __LINE__);
      }
      CUDATree* const cuda_tree = tree.get();
      after_device_copy = [this, cuda_tree]() { FlushEarlyLeafMap(cuda_tree); };
    }
    tree_to_host(after_device_copy, slab_prefetched);
    if (!counts_read_first.empty()) {
      tree->SyncNodeCountsFromPartition(counts_read_first);
    } else {
      sync_node_counts();
    }
  }
  const bool device_tree_map_diag =
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
    FalcataDebug().diag && device_tree_completed_;
#else
    false;
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
  const char* device_tree_map_route = "none";
  if (seq_eval_score_active_) {
    seq_eval_deferred_leaf_map_ = true;
    seq_eval_deferred_num_leaves_ = tree->num_leaves();
    device_tree_map_route = "seq-eval";
  } else if (batched_apply_ran) {
    // the batched apply defers the per-level row -> leaf map scatter; write the
    // map once from the final leaf windows before any tree-end consumer
    // (AddPredictionToScore / refit stats / linear trees) reads it. The classic
    // tail splits above kept their inline updates, which this pass subsumes.
    // When the final level's split-inner already wrote the map inline
    // (final_partial_level), only earlier-finalized leaves remain.
    if (hybrid_map_final_written_) {
      // cuda_plan key early_leaf_map: already written with the final level, unless the leaf-wise tail split since
      // (its classic splits wrote their rows inline; the pass then runs here as without the key)
      if (!hybrid_map_early_written_ || tree->num_leaves() != hybrid_map_early_num_leaves_) {
        cuda_data_partition_->MaterializeHybridLeafMapSubset(hybrid_map_residual_leaves_);
        device_tree_map_route = "subset";
      } else {
        device_tree_map_route = "inline-all";
      }
    } else {
      cuda_data_partition_->MaterializeHybridLeafMap(tree->num_leaves());
      device_tree_map_route = "full";
    }
  } else if (leaf_map_zero_dead) {
    // cuda_plan key leaf_map_no_zero: no batched apply ran (a stump: the level prefix found no split), so the map was
    // neither zeroed nor written; the pass writes leaf 0's window, every in-bag row, as the zero store did, for the
    // tree-end readers below (GBDT adds a stump's value without the map)
    cuda_data_partition_->MaterializeHybridLeafMap(tree->num_leaves());
    device_tree_map_route = "stump";
  }
  if (device_tree_map_diag) {
    fprintf(stderr, "[hybrid-diag] device_tree_final_all_map_branch: route=%s leaves=%d\n",
            device_tree_map_route, tree->num_leaves());
  }
  hybrid_map_final_written_ = false;
  hybrid_map_early_written_ = false;
  hybrid_map_early_pending_ = false;
  prefetched_tree_num_leaves_ = 0;
  prefetched_tree_counts_ = false;
  const int pre_prune_num_leaves = tree->num_leaves();
  bool to_host_done = selective_handled || early_to_host;
  bool node_counts_synced = early_to_host;
  bool gain_offset_done = false;
  bool post_prune_done = false;
  if (config_->use_quantized_grad && effective_quant_train_renew_leaf_ && vec_full_targets_ <= 1) {
    if (config_->post_prune_gamma > 0.0) {
      if (!to_host_done) {
        tree_to_host(std::function<void()>(), false);
        to_host_done = true;
      }
      if (!node_counts_synced) {
        sync_node_counts();
        node_counts_synced = true;
      }
      if (config_->min_gain_to_split != 0.0) {
        tree->AddSplitGainOffset(config_->min_gain_to_split);
      }
      gain_offset_done = true;
      ApplyPostPruneCUDA(tree.get(), nullptr, /*force_merge_windows=*/true);
      post_prune_done = true;
      global_timer.Start("CUDASingleGPUTreeLearner::RenewDiscretizedTreeLeaves");
      RenewDiscretizedTreeLeaves(tree.get());
      tree->SyncLeafOutputFromCUDAToHost();
      global_timer.Stop("CUDASingleGPUTreeLearner::RenewDiscretizedTreeLeaves");
    } else {
      global_timer.Start("CUDASingleGPUTreeLearner::RenewDiscretizedTreeLeaves");
      RenewDiscretizedTreeLeaves(tree.get());
      if (selective_handled) {
        // the selective path already finalized the host tree (no ToHost below):
        // pull the renewed device leaf values back explicitly
        tree->SyncLeafOutputFromCUDAToHost();
      }
      global_timer.Stop("CUDASingleGPUTreeLearner::RenewDiscretizedTreeLeaves");
    }
  }
  if (vec_needs_full_refit_ && (config_->post_prune_gamma > 0.0 || vector_leaf_cpu::UsesRefitWalk(config_))) {
    // both need the host tree first: pruning decides on its gains (and the merged leaves are then refitted on all
    // their rows), the refit with path_smooth or monotone constraints walks its nodes. The per-target leaf outputs do not exist yet.
    tree->SetLeafVectorsPending(true);
    if (!to_host_done) {
      tree_to_host(std::function<void()>(), false);
      to_host_done = true;
    }
    if (!node_counts_synced) {
      sync_node_counts();
      node_counts_synced = true;
    }
    if (config_->min_gain_to_split != 0.0) {
      tree->AddSplitGainOffset(config_->min_gain_to_split);
    }
    gain_offset_done = true;
    if (config_->post_prune_gamma > 0.0) {
      tree->SetInternalValuesVec(std::vector<double>(
        static_cast<size_t>(tree->num_leaves()) * static_cast<size_t>(vec_full_targets_), 0.0));
      ApplyPostPruneCUDA(tree.get(), nullptr, /*force_merge_windows=*/true);
    }
    post_prune_done = true;
  }
  if (vec_needs_full_refit_) {
    global_timer.Start("CUDASingleGPUTreeLearner::RefitFullVectorLeavesCUDA");
    RefitFullVectorLeavesCUDA(tree.get());
    tree->SetLeafVectorsPending(false);
    if (to_host_done) {
      tree->SyncLeafOutputFromCUDAToHost();
    }
    global_timer.Stop("CUDASingleGPUTreeLearner::RefitFullVectorLeavesCUDA");
  }
  if (!to_host_done) {
    // the selective path rebuilt the host tree from captured split info and
    // released the device arrays in RebuildFromHostSplits already
    tree_to_host(std::function<void()>(), false);
  }
  if (vec_needs_full_refit_ && tree->num_leaves() > 1) {
    // Recompute host internal_value_ from refitted target-0 leaf values rather than
    // leaving plane-0 sketched split-scoring outputs in serialized internal nodes.
    tree->RecomputeInternalValuesFromLeaves();
  }
  // The counts the split finder recorded are estimates: a histogram bin holds
  // gradient and hessian but no row count, so it infers one from the hessian
  // mass. That is exact only when every hessian is 1 (l2); under binary or
  // poisson a node's recorded count disagreed with its own children's by a few
  // rows. The data partition knows the exact per-leaf counts -- take them.
  //
  // This is what the CPU learner does too: it keeps the estimate for the
  // min_data_in_leaf constraint (both devices do, by upstream design) and
  // overwrites it with data_partition_->leaf_count() before recording the
  // split, in serial_tree_learner.cpp. Same semantics, one tree later.
  //
  // Rank-local under multi-GPU, where the partition holds only this rank's
  // rows, so the estimate stays in force there.
  if (!node_counts_synced) {
    sync_node_counts();
  }
  // only the leaf histogram slots this tree used can be dirty; the next
  // BeforeTrain zeroes just that prefix (single-GPU only: the NCCL path keeps
  // the conservative full zeroing). Selective growth dirties every hybrid slot
  // it ever allocated (recycled slots are re-zeroed on the fly, but the last
  // occupants remain), so it reports its allocation peak instead.
  // cuda_plan key dirty_final_slots: when the level prefix ended on a final level that completed the tree and the
  // tail was skipped, every histogram of the tree was built before that level, into the slots of the leaves that
  // existed then (a slot is handed to a leaf at its creation, by its index); the slots the final level handed to
  // its children were never written, so the prefix of the leaves before it is all that can be dirty
  if (nccl_communicator_ == nullptr) {
    int num_dirty = selective_handled ? sel_last_peak_ : pre_prune_num_leaves;
    if (!selective_handled && tail_known_empty && prefix_final_leaves_before_ > 0 &&
        FalcataPlan::Get().dirty_final_slots) {
      num_dirty = std::min(num_dirty, prefix_final_leaves_before_);
    }
    cuda_histogram_constructor_->SetNumDirtyLeaves(num_dirty);
  }
  if (FalcataDebug().diag && tree->cat_level_launches() > 0) {
    // the categorical level record: what it saved on this tree against the per-split loop
    // (one SplitCategoricalKernel launch and two blocking 4-byte D2D copies per categorical split, one blocking
    // length readback per categorical level, four record copies in ToHost)
    const int levels = tree->cat_level_launches();
    const int splits = tree->cat_level_splits();
    fprintf(stderr, "[hybrid-diag] cat_level_record: levels=%d cat_splits=%d record_launches=%d "
            "saved_launches=%d saved_d2d=%d saved_length_readbacks=%d tohost_copies=%d overflow_readbacks=%d\n",
            levels, splits, levels, splits - levels, 2 * splits, levels, tree->cat_record_one_copy() ? 1 : 4,
            tree->cat_overflow_readbacks());
  }
  // SerialTreeLearner::Split stores a split's gain with min_gain_to_split added back; the CUDA finders report it above
  // the parent gain plus min_gain_to_split. Same model text and gain importance as the CPU learner.
  if (!gain_offset_done && config_->min_gain_to_split != 0.0) {
    tree->AddSplitGainOffset(config_->min_gain_to_split);
  }
  if (!post_prune_done && config_->post_prune_gamma > 0.0) {
    ApplyPostPruneCUDA(tree.get(), nullptr, /*force_merge_windows=*/config_->linear_tree);
  }
  if (honest_for_this_tree) {
    ApplyHonestReestimateCUDA(tree.get(), honest_stream);
  }
  last_tree_is_linear_ = false;
  if (config_->linear_tree) {
    // gradients_/hessians_ are device pointers after BeforeTrain (the Train args stay on host)
    CalculateLinearCUDA(tree.get(), gradients_, hessians_, is_first_tree);
    last_tree_is_linear_ = true;
  }
  // colmajor_direct, compact regime: the full view stays only while consecutive trees read it (decided after the
  // tree, since the per-leaf construct may first read it mid-tree)
  cuda_histogram_constructor_->ReleaseUnusedFullView();
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  if (FalcataDebug().diag) {
    LogDeviceTreeFallback();
  }
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
  last_tree_num_leaves_ = pre_prune_num_leaves;
  tree_in_progress_ = false;
  return tree.release();
}

int CUDASingleGPUTreeLearner::ApplySplit(CUDATree* tree, const CUDASplitInfo* best_split_info,
                                         const int leaf_index,
                                         const CUDASplitInfo* host_monotone_split) {
  CHECK(!whole_host_leaf_cache_stale_);
  // classic per-split path: needs the plain per-column view (only the batched
  // apply kernels understand the packed compact source)
  EnsureClassicColumnView();
  const int split_inner_feature = leaf_best_split_feature_[leaf_index];
  const int expected_right_leaf_index = tree->num_leaves();
  const data_size_t orig_num_data = leaf_num_data_[leaf_index];
  const data_size_t orig_data_start = leaf_data_start_[leaf_index];
  const double orig_sum_hessians = leaf_sum_hessians_[leaf_index];
  const double orig_sum_gradients = leaf_sum_gradients_[leaf_index];
  const data_size_t orig_global_num_data =
      nccl_communicator_ != nullptr ? global_num_data_in_leaf_[leaf_index] : 0;

  // Partition first before mutating tree, constraints, CEGB, or bynode state.
  // With row weights and permissive leaf limits, estimated child counts can be >= 1
  // even when one side has 0 real rows after partitioning; undo such splits (matching
  // CPU SerialTreeLearner::SplitInner).
  cuda_histogram_constructor_->ZeroHistForLeaf(expected_right_leaf_index);
  cuda_data_partition_->Split(best_split_info,
                              leaf_index,
                              expected_right_leaf_index,
                              split_inner_feature,
                              leaf_best_split_threshold_[leaf_index],
                              cuda_bitset_inner_.RawData(),
                              static_cast<int>(cuda_bitset_inner_len_),
                              leaf_best_split_default_left_[leaf_index],
                              orig_num_data,
                              orig_data_start,
                              cuda_smaller_leaf_splits_->GetCUDAStructRef(),
                              cuda_larger_leaf_splits_->GetCUDAStructRef(),
                              &leaf_num_data_[leaf_index],
                              &leaf_num_data_[expected_right_leaf_index],
                              &leaf_data_start_[leaf_index],
                              &leaf_data_start_[expected_right_leaf_index],
                              &leaf_sum_hessians_[leaf_index],
                              &leaf_sum_hessians_[expected_right_leaf_index],
                              &leaf_sum_gradients_[leaf_index],
                              &leaf_sum_gradients_[expected_right_leaf_index],
                              global_num_data_in_leaf_.data() + leaf_index,
                              global_num_data_in_leaf_.data() + expected_right_leaf_index);
  if (nccl_communicator_ != nullptr) {
    nccl_last_est_left_count_ = global_num_data_in_leaf_[leaf_index];
    nccl_last_est_right_count_ = global_num_data_in_leaf_[expected_right_leaf_index];
    std::vector<data_size_t> exact_counts;
    SyncNCCLGlobalLeafCounts({leaf_num_data_[leaf_index], leaf_num_data_[expected_right_leaf_index]}, &exact_counts);
    global_num_data_in_leaf_[leaf_index] = exact_counts[0];
    global_num_data_in_leaf_[expected_right_leaf_index] = exact_counts[1];
  }
  const bool empty_side = (nccl_communicator_ != nullptr)
      ? (global_num_data_in_leaf_[leaf_index] == 0 || global_num_data_in_leaf_[expected_right_leaf_index] == 0)
      : (leaf_num_data_[leaf_index] == 0 || leaf_num_data_[expected_right_leaf_index] == 0);
  if (empty_side) {
    const bool restore_hist_from_right = (nccl_communicator_ != nullptr)
        ? (nccl_last_est_left_count_ < nccl_last_est_right_count_)
        : (leaf_num_data_[leaf_index] < leaf_num_data_[expected_right_leaf_index]);
    cuda_data_partition_->UndoEmptySplit(
        leaf_index, expected_right_leaf_index, orig_num_data, orig_data_start, restore_hist_from_right);
    leaf_num_data_[leaf_index] = orig_num_data;
    leaf_data_start_[leaf_index] = orig_data_start;
    leaf_sum_hessians_[leaf_index] = orig_sum_hessians;
    leaf_sum_gradients_[leaf_index] = orig_sum_gradients;
    leaf_num_data_[expected_right_leaf_index] = 0;
    leaf_data_start_[expected_right_leaf_index] = 0;
    if (nccl_communicator_ != nullptr) {
      global_num_data_in_leaf_[leaf_index] = orig_global_num_data;
      global_num_data_in_leaf_[expected_right_leaf_index] = 0;
    }
    return -1;
  }

  const bool is_categorical_split =
      train_data_->FeatureBinMapper(split_inner_feature)->bin_type() == BinType::CategoricalBin;
  const int real_feature = train_data_->RealFeatureIndex(split_inner_feature);
  const MissingType missing_type = train_data_->FeatureBinMapper(split_inner_feature)->missing_type();

  if (host_monotone_split != nullptr && UseShadowMonotoneTree()) {
    const int8_t mc = (!is_categorical_split && use_monotone_constraints_)
        ? monotone_constraints_[split_inner_feature] : 0;
    cuda_leaf_constraints_->BeforeSplit(leaf_index, expected_right_leaf_index, mc);
    if (!is_categorical_split) {
      monotone_shadow_tree_->Split(
        leaf_index, split_inner_feature, real_feature,
        leaf_best_split_threshold_[leaf_index],
        train_data_->RealThreshold(split_inner_feature, leaf_best_split_threshold_[leaf_index]),
        host_monotone_split->left_value, host_monotone_split->right_value,
        host_monotone_split->left_count, host_monotone_split->right_count,
        host_monotone_split->left_sum_hessians, host_monotone_split->right_sum_hessians,
        static_cast<float>(host_monotone_split->gain),
        missing_type,
        leaf_best_split_default_left_[leaf_index] != 0);
    } else {
      uint32_t dummy_bitset = 0;
      monotone_shadow_tree_->SplitCategorical(
        leaf_index, split_inner_feature, real_feature,
        &dummy_bitset, 1, &dummy_bitset, 1,
        host_monotone_split->left_value, host_monotone_split->right_value,
        host_monotone_split->left_count, host_monotone_split->right_count,
        host_monotone_split->left_sum_hessians, host_monotone_split->right_sum_hessians,
        static_cast<float>(host_monotone_split->gain),
        missing_type);
    }
  }

  // CEGB charges cegb_penalty_feature_coupled the first time a feature is used in
  // the tree, and cegb_penalty_feature_lazy the first time each row uses a feature.
  cuda_best_split_finder_->MarkFeatureUsedInSplit(split_inner_feature);
  const data_size_t* lazy_leaf_indices =
    (tree->num_leaves() == 1 && !cuda_data_partition_->use_bagging()) ?
      nullptr : (cuda_data_partition_->cuda_data_indices() + orig_data_start);
  cuda_best_split_finder_->MarkCEGBLazyFeatureUsed(
    split_inner_feature, lazy_leaf_indices, orig_num_data);
  int right_leaf_index = 0;
  if (is_categorical_split) {
    right_leaf_index = tree->SplitCategorical(leaf_index,
                                     real_feature,
                                     missing_type,
                                     best_split_info,
                                     cuda_bitset_.RawData(),
                                     cuda_bitset_len_,
                                     cuda_bitset_inner_.RawData(),
                                     cuda_bitset_inner_len_);
    if (vec_num_targets_ > 1 && !vec_needs_full_refit_) {
      // same as the numerical branch: the split kernel wrote the target-0
      // (mirror) outputs; record every target's child outputs from the
      // winning split's vector payload
      tree->SetVectorLeafValuesFromSplit(leaf_index, right_leaf_index, best_split_info);
    }
  } else {
    right_leaf_index = tree->Split(leaf_index,
                                     real_feature,
                                     train_data_->RealThreshold(split_inner_feature,
                                      leaf_best_split_threshold_[leaf_index]),
                                     missing_type,
                                     best_split_info);
    if (vec_num_targets_ > 1 && !vec_needs_full_refit_) {
      // the split kernel wrote the target-0 (mirror) outputs; record every
      // target's child outputs from the winning split's vector payload
      tree->SetVectorLeafValuesFromSplit(leaf_index, right_leaf_index, best_split_info);
    }
  }
  CHECK_EQ(right_leaf_index, expected_right_leaf_index);
  // the tree kernels above read best_split_info asynchronously
  cuda_best_split_finder_->OrderSearchesAfter(tree->tree_stream());

  BynodeKeySplit(leaf_index, right_leaf_index);
  if (vec_num_targets_ > 1) {
    // the partition seeded the primary smaller/larger structs (target-0 sums,
    // plane-0 histogram pointers); fan them out into the per-plane structs
    // with per-target sums/values from the split's vector payload
    LaunchVectorPlaneFanOutKernel(best_split_info, leaf_index);
    if (config_->HasMonotoneConstraint()) {
      LaunchVectorSplitLeafBoundsKernel(best_split_info, leaf_index, right_leaf_index, vector_leaf_cpu::SplitMonotoneType(
        train_data_, config_, split_inner_feature));
    }
  }
  #ifdef DEBUG
  CheckSplitValid(leaf_index, right_leaf_index);
  #endif  // DEBUG
  return right_leaf_index;
}

bool CUDASingleGPUTreeLearner::HasEmptyLeafInTree(const CUDATree* tree, const data_size_t root_count) const {
  if (tree == nullptr || tree->num_leaves() <= 1 || root_count <= 0) {
    return false;
  }
  const int n_leaves = tree->num_leaves();
  if (nccl_communicator_ != nullptr) {
    for (int l = 0; l < n_leaves; ++l) {
      if (global_num_data_in_leaf_[l] == 0) {
        return true;
      }
    }
    return false;
  }
  if (!whole_host_leaf_cache_stale_) {
    for (int l = 0; l < n_leaves; ++l) {
      if (leaf_num_data_[l] == 0) {
        return true;
      }
    }
    return false;
  }
  if (prefetched_tree_counts_ && prefetched_tree_num_leaves_ == n_leaves && readback_staging_ != nullptr) {
    const size_t slab_bytes = CUDATree::PooledDeviceBufferSize(config_->num_leaves);
    const size_t counts_offset = (slab_bytes + 255) / 256 * 256;
    const auto* counts = reinterpret_cast<const data_size_t*>(
        static_cast<const uint8_t*>(readback_staging_) + counts_offset);
    for (int l = 0; l < n_leaves; ++l) {
      if (counts[l] == 0) {
        return true;
      }
    }
    return false;
  }
  std::vector<data_size_t> counts(static_cast<size_t>(n_leaves), 0);
  CopyFromCUDADeviceToHost<data_size_t>(
      counts.data(), cuda_data_partition_->cuda_leaf_num_data(), counts.size(), __FILE__, __LINE__);
  for (int l = 0; l < n_leaves; ++l) {
    if (counts[l] == 0) {
      return true;
    }
  }
  return false;
}

void CUDASingleGPUTreeLearner::ResetTreeStateForClassicRetry(CUDATree* tree) {
  AbortedTreeReset();
  cuda_histogram_constructor_->ReleaseTreeStartUploads();
  tree_start_uploads_.Release();
  tree_meta_batch_.Release();
  whole_host_leaf_cache_stale_ = false;
  root_sums_deferred_ = false;
  cuda_data_partition_->ResetForClassicRetry();
  EnsureClassicColumnView();
  const data_size_t root_num_data = cuda_data_partition_->root_num_data();
  // the rows of all ranks at the root, as BeforeTrain counted them
  const data_size_t global_root_num_data =
      (cuda_honest_struct_active_ && cuda_honest_helper_ != nullptr) ? cuda_honest_helper_->global_num_structure() :
      (cuda_data_partition_->use_bagging() && nccl_global_bag_cnt_ >= 0) ? nccl_global_bag_cnt_ : global_num_data_;
  const data_size_t* leaf_splits_init_indices =
      cuda_data_partition_->use_bagging() ? cuda_data_partition_->cuda_data_indices() : nullptr;
  if (config_->use_quantized_grad) {
    cuda_histogram_constructor_->BeforeTrain(
        reinterpret_cast<const score_t*>(cuda_gradient_discretizer_->discretized_gradients_and_hessians()), nullptr);
    cuda_smaller_leaf_splits_->InitValues(
        RootReg(0).lambda_l1,
        config_->lambda_l2,
        RootReg(0).max_delta_step,
        reinterpret_cast<const int16_t*>(cuda_gradient_discretizer_->discretized_gradients_and_hessians()),
        leaf_splits_init_indices,
        cuda_data_partition_->cuda_data_indices(),
        root_num_data,
        cuda_histogram_constructor_->cuda_hist_pointer(),
        &leaf_sum_gradients_[0],
        &leaf_sum_hessians_[0],
        cuda_gradient_discretizer_->grad_scale_ptr(),
        cuda_gradient_discretizer_->hess_scale_ptr(),
        /*defer_readback=*/false);
    cuda_gradient_discretizer_->SetNumBitsInHistogramBin<false>(0, -1, root_num_data, 0);
    if (nccl_communicator_ != nullptr) {
      cuda_gradient_discretizer_->SetNumBitsInHistogramBin<true>(0, -1, global_root_num_data, 0);
    }
  } else {
    cuda_histogram_constructor_->BeforeTrain(gradients_, hessians_);
    cuda_smaller_leaf_splits_->InitValues(
        RootReg(0).lambda_l1,
        config_->lambda_l2,
        RootReg(0).max_delta_step,
        gradients_,
        hessians_,
        leaf_splits_init_indices,
        cuda_data_partition_->cuda_data_indices(),
        root_num_data,
        cuda_histogram_constructor_->cuda_hist_pointer(),
        &leaf_sum_gradients_[0],
        &leaf_sum_hessians_[0],
        /*defer_readback=*/false);
  }
  cuda_larger_leaf_splits_->InitValues();
  leaf_num_data_[0] = root_num_data;
  leaf_data_start_[0] = 0;
  smaller_leaf_index_ = 0;
  larger_leaf_index_ = -1;
  if (nccl_communicator_ != nullptr) {
    global_num_data_in_leaf_[0] = global_root_num_data;
    leaf_to_hist_index_map_[0] = 0;
  }
  if (vec_num_targets_ > 1) {
    VectorInitRootPlanes(leaf_splits_init_indices, root_num_data);
  }
  if (use_monotone_constraints_) {
    std::fill(leaf_constraint_min_.begin(), leaf_constraint_min_.end(), -std::numeric_limits<double>::max());
    std::fill(leaf_constraint_max_.begin(), leaf_constraint_max_.end(), std::numeric_limits<double>::max());
  }
  if (TracksNodeKeys()) {
    if (col_sampler_.level_sampling() && tree_count_ > 0) {
      col_sampler_.BeginTree(tree_count_ - 1);
    }
    bynode_node_key_[0] = col_sampler_.level_sampling() ? col_sampler_.node_key(0) :
      ColSampler::MixKey((bynode_tree_count_ - 1) ^ 0x3C6EF372FE94F82BULL);
  }
  cuda_best_split_finder_->InvalidateLeafBestSplit(0, -1);
  const data_size_t root_count =
      nccl_communicator_ != nullptr ? global_num_data_in_leaf_[0] : static_cast<data_size_t>(num_data_);
  if (vec_num_targets_ > 1 && !vec_needs_full_refit_ && config_->post_prune_gamma > 0.0) {
    tree->RecordInternalValuesVec();
  }
  if (vec_num_targets_ > 1 && !vec_needs_full_refit_) {
    for (int t = 0; t < vec_num_targets_; ++t) {
      tree->SetLeafOutput(0, t, CUDALeafSplits::CalculateSplittedLeafOutput<true, false>(
        vec_root_sum_gradients_[t], vec_root_sum_hessians_[t],
        config_->lambda_l1, config_->lambda_l2, config_->path_smooth, config_->max_delta_step,
        root_count, 0.0));
    }
    tree->SyncLeafOutputFromHostToCUDA();
  } else if (vec_num_targets_ <= 1) {
    tree->SetLeafOutput(0, CUDALeafSplits::CalculateSplittedLeafOutput<true, false>(
      leaf_sum_gradients_[0], leaf_sum_hessians_[0],
      config_->lambda_l1, config_->lambda_l2, config_->path_smooth, config_->max_delta_step,
      root_count, 0.0));
    tree->SyncLeafOutputFromHostToCUDA();
  }
}

int CUDASingleGPUTreeLearner::ForceSplitsCUDA(CUDATree* tree, int* num_splits_done, bool* pair_search_cached) {
  *num_splits_done = 0;
  if (pair_search_cached != nullptr) {
    *pair_search_cached = false;
  }
  if (forced_split_json_ == nullptr || forced_split_json_->is_null()) {
    return 0;
  }
  if (config_->use_quantized_grad) {
    EnsureRootSumsReadBack(tree);
  }
  // BFS over the forced-split JSON, mirroring SerialTreeLearner::ForceSplits.
  // Each iteration: construct histograms + run the regular best-split search for the
  // active (smaller, larger) pair (so every forced leaf gets a valid cached best split
  // for the main loop), sync the host-side best-split arrays with the device cache,
  // compute forced split infos for pending JSON nodes whose target leaves are active,
  // then pop one entry and apply its (already computed) forced split.
  int result_count = 0;
  std::queue<std::pair<Json, int>> q;
  q.push(std::make_pair(*forced_split_json_, 0));
  struct ForcedSplitEntry {
    const CUDASplitInfo* device_info;
    CUDASplitInfo host_info;
    int inner_feature_index;
    uint32_t threshold_bin;
  };
  std::unordered_map<int, ForcedSplitEntry> force_split_map;
  while (!q.empty() && tree->num_leaves() < config_->num_leaves) {
    // Mirror SerialTreeLearner::BeforeFindBestSplit and CUDAHistogramConstructor::ConstructHistogramForLeaf:
    // if the active sibling pair is at max_depth or neither child meets min_data/min_hessian to build
    // histograms, stop forcing so we never read stale histograms or exceed max_depth.
    if (GrowthMaxDepth() > 0 && GrowthLeafDepth(tree, smaller_leaf_index_) >= GrowthMaxDepth()) {
      break;
    }
    const data_size_t smaller_n = (nccl_communicator_ != nullptr)
                                      ? global_num_data_in_leaf_[smaller_leaf_index_]
                                      : leaf_num_data_[smaller_leaf_index_];
    const double smaller_h = leaf_sum_hessians_[smaller_leaf_index_];
    const data_size_t larger_n = (larger_leaf_index_ >= 0)
                                     ? ((nccl_communicator_ != nullptr)
                                            ? global_num_data_in_leaf_[larger_leaf_index_]
                                            : leaf_num_data_[larger_leaf_index_])
                                     : 0;
    const double larger_h = (larger_leaf_index_ >= 0) ? leaf_sum_hessians_[larger_leaf_index_] : 0.0;
    const bool smaller_hist_ok =
        (smaller_n > config_->min_data_in_leaf && smaller_h > config_->min_sum_hessian_in_leaf);
    const bool larger_hist_ok =
        (larger_leaf_index_ >= 0 && larger_n > config_->min_data_in_leaf &&
         larger_h > config_->min_sum_hessian_in_leaf);
    if (!smaller_hist_ok && !larger_hist_ok) {
      break;
    }
    EnqueuePairBestSplitSearch(
      tree,
      cuda_smaller_leaf_splits_->GetCUDAStruct(),
      cuda_larger_leaf_splits_->GetCUDAStruct(),
      smaller_leaf_index_,
      larger_leaf_index_,
      /*synchronize=*/true);
    if (fp_merge_state_ != nullptr) {
      FeatureParallelMergePair(smaller_leaf_index_, larger_leaf_index_);
    }
    // sync host-side best-split arrays with the device cache for the searched pair, so
    // the main loop's FindBestFromAllSplits can pick these leaves later with consistent
    // host (feature, threshold) and device (gain, sums) information
    cuda_best_split_finder_->SyncLeafBestSplitToHost(
      smaller_leaf_index_, larger_leaf_index_,
      &leaf_best_split_feature_[smaller_leaf_index_],
      &leaf_best_split_threshold_[smaller_leaf_index_],
      &leaf_best_split_default_left_[smaller_leaf_index_],
      larger_leaf_index_ >= 0 ? &leaf_best_split_feature_[larger_leaf_index_] : nullptr,
      larger_leaf_index_ >= 0 ? &leaf_best_split_threshold_[larger_leaf_index_] : nullptr,
      larger_leaf_index_ >= 0 ? &leaf_best_split_default_left_[larger_leaf_index_] : nullptr);
    if (pair_search_cached != nullptr) {
      *pair_search_cached = true;
    }
    if (UseShadowMonotoneTree()) {
      if (smaller_leaf_index_ >= 0) {
        monotone_best_splits_[smaller_leaf_index_].gain =
          (leaf_best_split_feature_[smaller_leaf_index_] >= 0) ? 1.0 : kMinScore;
      }
      if (larger_leaf_index_ >= 0) {
        monotone_best_splits_[larger_leaf_index_].gain =
          (leaf_best_split_feature_[larger_leaf_index_] >= 0) ? 1.0 : kMinScore;
      }
    }

    // compute forced split info for every pending JSON node whose target leaf is active
    auto compute_for = [&](const Json& node_json, const int leaf_index) {
      if (node_json.is_null() ||
          node_json.object_items().count("feature") == 0 ||
          node_json.object_items().count("threshold") == 0) {
        return;
      }
      const int real_feature_index = node_json["feature"].int_value();
      const double threshold_double = node_json["threshold"].number_value();
      const int inner_feature_index = train_data_->InnerFeatureIndex(real_feature_index);
      if (inner_feature_index < 0) {
        Log::Warning("Forced split feature %d not in training data; skipping.", real_feature_index);
        return;
      }
      if (GrowthMaxDepth() > 0 && GrowthLeafDepth(tree, leaf_index) >= GrowthMaxDepth()) {
        return;
      }
      const uint32_t threshold_bin = train_data_->BinThreshold(inner_feature_index, threshold_double);
      const bool is_numerical_split =
          train_data_->FeatureBinMapper(inner_feature_index)->bin_type() == BinType::NumericalBin;
      const bool is_smaller = (leaf_index == smaller_leaf_index_);
      const CUDALeafSplitsStruct* leaf_struct = is_smaller ?
        cuda_smaller_leaf_splits_->GetCUDAStruct() : cuda_larger_leaf_splits_->GetCUDAStruct();
      const data_size_t leaf_n = (nccl_communicator_ != nullptr)
                                     ? global_num_data_in_leaf_[leaf_index]
                                     : leaf_num_data_[leaf_index];
      const score_t* grad_scale = config_->use_quantized_grad ? cuda_gradient_discretizer_->grad_scale_ptr() : nullptr;
      const score_t* hess_scale = config_->use_quantized_grad ? cuda_gradient_discretizer_->hess_scale_ptr() : nullptr;
      const uint8_t bits_bin = config_->use_quantized_grad
                                   ? (nccl_communicator_ != nullptr
                                          ? cuda_gradient_discretizer_->GetHistBitsInLeaf<true>(leaf_index)
                                          : cuda_gradient_discretizer_->GetHistBitsInLeaf<false>(leaf_index))
                                   : 0;
      double left_cmin = -std::numeric_limits<double>::max();
      double left_cmax = std::numeric_limits<double>::max();
      double right_cmin = -std::numeric_limits<double>::max();
      double right_cmax = std::numeric_limits<double>::max();
      int8_t mc = 0;
      if (use_monotone_constraints_) {
        mc = is_numerical_split ? monotone_constraints_[inner_feature_index] : 0;
        if (use_monotone_advanced_) {
          const MissingType feat_missing_type =
              train_data_->FeatureBinMapper(inner_feature_index)->missing_type();
          if (is_numerical_split) {
            cuda_leaf_constraints_->RecomputeConstraintsIfNeeded(
                cuda_leaf_constraints_.get(), inner_feature_index, ~leaf_index,
                static_cast<uint32_t>(train_data_->FeatureNumBin(inner_feature_index)),
                feat_missing_type);
          }
          FeatureConstraint* fc = cuda_leaf_constraints_->GetFeatureConstraint(leaf_index, inner_feature_index);
          const int forced_missing_dir =
              (is_numerical_split && feat_missing_type != MissingType::None) ? -1 : 0;
          fc->InitCumulativeConstraints(true, forced_missing_dir);
          const int feat_num_bin = train_data_->FeatureNumBin(inner_feature_index);
          if (is_numerical_split && fc->ConstraintDifferentDependingOnThreshold() && feat_num_bin >= 2) {
            const uint32_t clamped_thr =
                std::min<uint32_t>(threshold_bin, static_cast<uint32_t>(feat_num_bin - 2));
            fc->Update(static_cast<int>(clamped_thr) + 1);
          }
          const BasicConstraint l = fc->LeftToBasicConstraint();
          const BasicConstraint r = fc->RightToBasicConstraint();
          left_cmin = l.min;
          left_cmax = l.max;
          right_cmin = r.min;
          right_cmax = r.max;
        } else {
          left_cmin = right_cmin = leaf_constraint_min_[leaf_index];
          left_cmax = right_cmax = leaf_constraint_max_[leaf_index];
        }
      }
      ForcedSplitEntry entry;
      entry.inner_feature_index = inner_feature_index;
      entry.threshold_bin = threshold_bin;
      if (fp_merge_state_ != nullptr) {
        const bool is_owner = (inner_feature_index % fp_num_ranks_ == fp_rank_);
        entry.device_info = nullptr;
        entry.host_info.is_valid = false;
        entry.host_info.gain = kMinScore;
        if (is_owner) {
          entry.device_info = cuda_best_split_finder_->ComputeForcedSplit(
              leaf_struct, inner_feature_index, threshold_bin, leaf_n,
              leaf_index, &entry.host_info, grad_scale, hess_scale, bits_bin,
              left_cmin, left_cmax, right_cmin, right_cmax, mc);
        }
        fp_merge_state_->BroadcastForcedSplit(fp_rank_, leaf_index, is_owner, &entry.host_info);
        if (!entry.host_info.is_valid) {
          Log::Warning("'Forced Split' will be ignored since the gain getting worse.");
          return;
        }
        if (!is_owner) {
          entry.device_info = cuda_best_split_finder_->UploadForcedSplit(leaf_index, entry.host_info);
        }
      } else {
        entry.device_info = cuda_best_split_finder_->ComputeForcedSplit(
            leaf_struct, inner_feature_index, threshold_bin, leaf_n,
            leaf_index, &entry.host_info, grad_scale, hess_scale, bits_bin,
            left_cmin, left_cmax, right_cmin, right_cmax, mc);
        if (entry.device_info == nullptr || !entry.host_info.is_valid) {
          Log::Warning("'Forced Split' will be ignored since the gain getting worse.");
          return;
        }
      }
      force_split_map[leaf_index] = entry;
    };
    {
      std::queue<std::pair<Json, int>> q_copy = q;
      while (!q_copy.empty()) {
        const std::pair<Json, int>& pending = q_copy.front();
        const int leaf_index = pending.second;
        if ((leaf_index == smaller_leaf_index_ || leaf_index == larger_leaf_index_ ||
             (larger_leaf_index_ < 0 && leaf_index == 0)) &&
            force_split_map.find(leaf_index) == force_split_map.end()) {
          compute_for(pending.first, leaf_index);
        }
        q_copy.pop();
      }
    }

    std::pair<Json, int> pair = q.front();
    q.pop();
    const int current_leaf = pair.second;
    if (GrowthMaxDepth() > 0 && GrowthLeafDepth(tree, current_leaf) >= GrowthMaxDepth()) {
      break;
    }
    auto it = force_split_map.find(current_leaf);
    if (it == force_split_map.end()) {
      // forced split for this leaf was invalid / unsupported: stop forcing (mirrors CPU abort)
      break;
    }
    const ForcedSplitEntry& entry = it->second;
    const bool is_numerical_split =
      train_data_->FeatureBinMapper(entry.inner_feature_index)->bin_type() == BinType::NumericalBin;
    const int8_t forced_mc =
        (is_numerical_split && use_monotone_constraints_) ? monotone_constraints_[entry.inner_feature_index] : 0;
    const int saved_feat = leaf_best_split_feature_[current_leaf];
    const uint32_t saved_thr = leaf_best_split_threshold_[current_leaf];
    const uint8_t saved_default_left = leaf_best_split_default_left_[current_leaf];
    leaf_best_split_feature_[current_leaf] = entry.inner_feature_index;
    leaf_best_split_threshold_[current_leaf] = entry.threshold_bin;
    leaf_best_split_default_left_[current_leaf] = is_numerical_split ? 1 : 0;
    num_cat_threshold_ = is_numerical_split ? 0 : entry.host_info.num_cat_threshold;
    if (num_cat_threshold_ > 0) {
      ConstructBitsetForCategoricalSplit(entry.device_info);
    }
    const int right_leaf_index = ApplySplit(
        tree, entry.device_info, current_leaf,
        UseShadowMonotoneTree() ? &entry.host_info : nullptr);
    if (right_leaf_index < 0) {
      // Forced split produced an empty side: restore the ordinary best split on current_leaf
      // and stop forcing (matching CPU SerialTreeLearner::ForceSplits), leaving cached search
      // entries intact while preventing a re-search on stale smaller/larger split structs.
      leaf_best_split_feature_[current_leaf] = saved_feat;
      leaf_best_split_threshold_[current_leaf] = saved_thr;
      leaf_best_split_default_left_[current_leaf] = saved_default_left;
      smaller_leaf_index_ = -1;
      larger_leaf_index_ = -1;
      if (pair_search_cached != nullptr) {
        *pair_search_cached = true;
      }
      break;
    }
    if (UseShadowMonotoneTree()) {
      SplitInfo si;
      si.feature = train_data_->RealFeatureIndex(entry.inner_feature_index);
      si.threshold = entry.threshold_bin;
      si.default_left = (leaf_best_split_default_left_[current_leaf] != 0);
      si.left_output = entry.host_info.left_value;
      si.right_output = entry.host_info.right_value;
      si.monotone_type = forced_mc;
      const auto leaves_need_update = cuda_leaf_constraints_->Update(
        is_numerical_split, current_leaf, right_leaf_index, forced_mc,
        entry.host_info.right_value, entry.host_info.left_value,
        entry.inner_feature_index, si, monotone_best_splits_);
      auto sync_leaf_bounds = [&](int leaf_idx) {
        if (use_monotone_intermediate_) {
          const auto* c_entry = static_cast<const BasicConstraintEntry*>(cuda_leaf_constraints_->Get(leaf_idx));
          leaf_constraint_min_[leaf_idx] = c_entry->min;
          leaf_constraint_max_[leaf_idx] = c_entry->max;
        }
      };
      sync_leaf_bounds(current_leaf);
      sync_leaf_bounds(right_leaf_index);
      monotone_best_splits_[current_leaf].gain = kMinScore;
      monotone_best_splits_[right_leaf_index].gain = kMinScore;
      for (const int u_leaf : leaves_need_update) {
        sync_leaf_bounds(u_leaf);
        RecomputeBestSplitForMonotoneLeaf(tree, u_leaf);
      }
    } else if (use_monotone_constraints_) {
      UpdateLeafConstraints(current_leaf, right_leaf_index, entry.inner_feature_index,
                            entry.host_info.left_value, entry.host_info.right_value, is_numerical_split);
    }
    force_split_map.erase(current_leaf);
    // both children's cached entries (host + device) describe the pre-split leaf:
    // invalidate the device entries; the host arrays will be overwritten when the
    // children are next searched and synced.
    cuda_best_split_finder_->InvalidateLeafBestSplit(current_leaf, right_leaf_index);
    if (pair_search_cached != nullptr) {
      *pair_search_cached = false;
    }
    if (nccl_communicator_ != nullptr) {
      smaller_leaf_index_ = (nccl_last_est_left_count_ < nccl_last_est_right_count_ ?
        current_leaf : right_leaf_index);
      larger_leaf_index_ = (smaller_leaf_index_ == current_leaf ? right_leaf_index : current_leaf);
      const int parent_hist_index = leaf_to_hist_index_map_[current_leaf];
      leaf_to_hist_index_map_[smaller_leaf_index_] = right_leaf_index;
      leaf_to_hist_index_map_[larger_leaf_index_] = parent_hist_index;
    } else {
      smaller_leaf_index_ = (leaf_num_data_[current_leaf] < leaf_num_data_[right_leaf_index] ?
        current_leaf : right_leaf_index);
      larger_leaf_index_ = (smaller_leaf_index_ == current_leaf ? right_leaf_index : current_leaf);
    }
    if (config_->use_quantized_grad) {
      cuda_gradient_discretizer_->SetNumBitsInHistogramBin<false>(
        current_leaf, right_leaf_index, leaf_num_data_[current_leaf], leaf_num_data_[right_leaf_index]);
      const int8_t sb = cuda_gradient_discretizer_->GetHistBitsInLeaf<false>(smaller_leaf_index_);
      const int8_t lb = cuda_gradient_discretizer_->GetHistBitsInLeaf<false>(larger_leaf_index_);
      if (lb < sb) {
        cuda_gradient_discretizer_->SetHistBitsInLeaf<false>(larger_leaf_index_, sb);
      }
      if (nccl_communicator_ != nullptr) {
        cuda_gradient_discretizer_->SetNumBitsInHistogramBin<true>(
          current_leaf, right_leaf_index,
          global_num_data_in_leaf_[current_leaf], global_num_data_in_leaf_[right_leaf_index]);
        const int8_t gsb = cuda_gradient_discretizer_->GetHistBitsInLeaf<true>(smaller_leaf_index_);
        const int8_t glb = cuda_gradient_discretizer_->GetHistBitsInLeaf<true>(larger_leaf_index_);
        if (glb < gsb) {
          cuda_gradient_discretizer_->SetHistBitsInLeaf<true>(larger_leaf_index_, gsb);
        }
      }
    }
    ++result_count;
    if (pair.first.object_items().count("left") > 0) {
      const Json& left = pair.first["left"];
      if (left.object_items().count("feature") > 0 && left.object_items().count("threshold") > 0) {
        q.push(std::make_pair(left, current_leaf));
      }
    }
    if (pair.first.object_items().count("right") > 0) {
      const Json& right = pair.first["right"];
      if (right.object_items().count("feature") > 0 && right.object_items().count("threshold") > 0) {
        q.push(std::make_pair(right, right_leaf_index));
      }
    }
  }
  *num_splits_done = result_count;
  return result_count;
}

double CUDASingleGPUTreeLearner::ComputeMonotonePenaltyFactor(
    const CUDATree* tree, const int leaf_index) const {
  return VectorMonotoneGainFactor(GrowthLeafDepth(tree, leaf_index), config_->monotone_penalty);
}

void CUDASingleGPUTreeLearner::PrepareAdvancedMonotoneBounds(const int slot, const int leaf_index) {
  if (!use_monotone_advanced_ || leaf_index < 0) {
    return;
  }
  if (!cuda_leaf_constraints_->IsInMonotoneSubtree(leaf_index)) {
    cuda_best_split_finder_->ClearAdvancedMonotoneBounds(slot);
    return;
  }
  const int num_features = train_data_->num_features();
  for (int inner_f = 0; inner_f < num_features; ++inner_f) {
    if (train_data_->FeatureBinMapper(inner_f)->bin_type() == BinType::NumericalBin) {
      cuda_leaf_constraints_->RecomputeConstraintsIfNeeded(
          cuda_leaf_constraints_.get(), inner_f, ~leaf_index,
          static_cast<uint32_t>(train_data_->FeatureNumBin(inner_f)),
          train_data_->FeatureBinMapper(inner_f)->missing_type());
    }
  }
  const auto& tasks = cuda_best_split_finder_->split_find_tasks();
  const int num_tasks = static_cast<int>(tasks.size());
  const bool imputed_policy = (cuda_best_split_finder_->missing_value_policy() != 0);
  std::vector<CUDAAdvancedMonotoneBounds> task_const_bounds(static_cast<size_t>(num_tasks));
  std::vector<int> task_bin_offset(static_cast<size_t>(num_tasks), -1);
  std::vector<CUDAAdvancedMonotoneBounds> bin_bounds;
  for (int t = 0; t < num_tasks; ++t) {
    const SplitFindTask& task = tasks[t];
    FeatureConstraint* fc = cuda_leaf_constraints_->GetFeatureConstraint(leaf_index, task.inner_feature_index);
    const bool has_miss = (!task.is_categorical && task.has_missing);
    const int missing_dir =
        (!has_miss || imputed_policy) ? 0 : (task.assume_out_default_left ? -1 : 1);
    const BasicConstraint miss_c =
        (has_miss && imputed_policy) ? fc->GetMissingConstraint() : BasicConstraint();
    fc->InitCumulativeConstraints(true, missing_dir);
    if (!task.is_categorical && fc->ConstraintDifferentDependingOnThreshold() && task.num_bin >= 2) {
      const int offset = static_cast<int>(bin_bounds.size());
      task_bin_offset[t] = offset;
      bin_bounds.resize(static_cast<size_t>(offset) + static_cast<size_t>(task.num_bin));
      for (int thr = static_cast<int>(task.num_bin) - 2; thr >= 0; --thr) {
        fc->Update(thr + 1);
        const BasicConstraint l = fc->LeftToBasicConstraint();
        const BasicConstraint r = fc->RightToBasicConstraint();
        bin_bounds[static_cast<size_t>(offset) + static_cast<size_t>(thr)] =
            CUDAAdvancedMonotoneBounds{l.min, l.max, r.min, r.max, miss_c.min, miss_c.max};
      }
      bin_bounds[static_cast<size_t>(offset) + static_cast<size_t>(task.num_bin - 1)] =
          bin_bounds[static_cast<size_t>(offset) + static_cast<size_t>(task.num_bin - 2)];
      task_const_bounds[t] = bin_bounds[static_cast<size_t>(offset)];
    } else {
      const BasicConstraint l = fc->LeftToBasicConstraint();
      const BasicConstraint r = fc->RightToBasicConstraint();
      task_const_bounds[t] =
          CUDAAdvancedMonotoneBounds{l.min, l.max, r.min, r.max, miss_c.min, miss_c.max};
    }
  }
  cuda_best_split_finder_->SetAdvancedMonotoneBounds(slot, task_const_bounds, task_bin_offset, bin_bounds);
}

void CUDASingleGPUTreeLearner::RecomputeBestSplitForMonotoneLeaf(CUDATree* tree, const int leaf_index) {
  // Refresh the cached leaf descriptor's row-index pointer and count from the
  // authoritative partition arrays (classic partitioning initially pointed it
  // into scratch memory that later splits overwrite) and restore this leaf's
  // per-node feature mask (e.g. interaction_constraints) before re-searching.
  CUDALeafSplitsStruct* leaf_struct_mut = monotone_leaf_splits_cache_.RawData() + leaf_index;
  cuda_best_split_finder_->RefreshLeafSplitsDataIndices(
      leaf_struct_mut,
      cuda_data_partition_->cuda_data_indices() + leaf_data_start_[leaf_index],
      leaf_num_data_[leaf_index]);
  SelectFeatureByNode(tree, leaf_index, -1);
  if (use_monotone_advanced_) {
    PrepareAdvancedMonotoneBounds(0, leaf_index);
  }
  const CUDALeafSplitsStruct* leaf_struct = leaf_struct_mut;
  const data_size_t global_n = (nccl_communicator_ == nullptr) ? leaf_num_data_[leaf_index] : global_num_data_in_leaf_[leaf_index];
  const double sum_hess = leaf_sum_hessians_[leaf_index];
  const bool below_max_depth = (GrowthMaxDepth() <= 0 || GrowthLeafDepth(tree, leaf_index) < GrowthMaxDepth());
  const double penalty_factor = ComputeMonotonePenaltyFactor(tree, leaf_index);
  if (config_->use_quantized_grad) {
    const uint8_t bits_bin = (nccl_communicator_ == nullptr) ?
      cuda_gradient_discretizer_->GetHistBitsInLeaf<false>(leaf_index) :
      cuda_gradient_discretizer_->GetHistBitsInLeaf<true>(leaf_index);
    cuda_best_split_finder_->FindBestSplitsForLeaf(
      leaf_struct, nullptr,
      leaf_index, -1,
      global_n, 0,
      sum_hess, 0.0,
      cuda_gradient_discretizer_->grad_scale_ptr(),
      cuda_gradient_discretizer_->hess_scale_ptr(),
      bits_bin, 32,
      below_max_depth, false,
      leaf_constraint_min_[leaf_index], leaf_constraint_max_[leaf_index],
      -std::numeric_limits<double>::max(), std::numeric_limits<double>::max(),
      /*synchronize=*/true,
      penalty_factor, 1.0);
  } else {
    cuda_best_split_finder_->FindBestSplitsForLeaf(
      leaf_struct, nullptr,
      leaf_index, -1,
      global_n, 0,
      sum_hess, 0.0,
      nullptr, nullptr, 0, 0,
      below_max_depth, false,
      leaf_constraint_min_[leaf_index], leaf_constraint_max_[leaf_index],
      -std::numeric_limits<double>::max(), std::numeric_limits<double>::max(),
      /*synchronize=*/true,
      penalty_factor, 1.0);
  }
  if (fp_merge_state_ != nullptr) {
    FeatureParallelMergePair(leaf_index, -1);
  }
  CUDASplitInfo updated;
  cuda_best_split_finder_->GetLeafBestSplitInfo(leaf_index, &updated);
  if (updated.is_valid && updated.gain > kMinScore) {
    leaf_best_split_feature_[leaf_index] = updated.inner_feature_index;
    leaf_best_split_threshold_[leaf_index] = updated.threshold;
    leaf_best_split_default_left_[leaf_index] = updated.default_left ? 1 : 0;
    monotone_best_splits_[leaf_index].gain = updated.gain;
  } else {
    leaf_best_split_feature_[leaf_index] = -1;
    leaf_best_split_threshold_[leaf_index] = 0;
    leaf_best_split_default_left_[leaf_index] = 0;
    monotone_best_splits_[leaf_index].gain = kMinScore;
  }
}

void CUDASingleGPUTreeLearner::UpdateLeafConstraints(
  const int left_leaf, const int right_leaf, const int inner_feature_index,
  const double left_value, const double right_value, const bool is_numerical_split) {
  // Mirror of BasicLeafConstraints::Update (monotone_constraints.hpp). The new leaf
  // inherits the parent's [min,max], then, for a numerical split on a monotone
  // feature, the mid-point of the (clamped) child outputs becomes a min/max bound
  // for the two children.
  leaf_constraint_min_[right_leaf] = leaf_constraint_min_[left_leaf];
  leaf_constraint_max_[right_leaf] = leaf_constraint_max_[left_leaf];
  if (!is_numerical_split) {
    return;
  }
  const int8_t monotone_type = monotone_constraints_[inner_feature_index];
  if (monotone_type == 0) {
    return;
  }
  const double mid = (left_value + right_value) / 2.0;
  if (monotone_type < 0) {
    // decreasing: left child (parent leaf) gets a min bound, right child a max bound
    leaf_constraint_min_[left_leaf] = std::max(mid, leaf_constraint_min_[left_leaf]);
    leaf_constraint_max_[right_leaf] = std::min(mid, leaf_constraint_max_[right_leaf]);
  } else {
    // increasing: left child gets a max bound, right child a min bound
    leaf_constraint_max_[left_leaf] = std::min(mid, leaf_constraint_max_[left_leaf]);
    leaf_constraint_min_[right_leaf] = std::max(mid, leaf_constraint_min_[right_leaf]);
  }
}

void CUDASingleGPUTreeLearner::RefreshRareBinaryClassCache() {
  rare_binary_labels_ = -1;
  stochastic_binary_imbalanced_ = -1;
  logged_rare_distributed_ = false;
}

void CUDASingleGPUTreeLearner::InvalidateGradientCaches() {
  if (count_hist_cache_ != nullptr) {
    count_hist_cache_->Clear();  // cuda_plan key forest_count_hist: gradients may hold new values at the same address
  }
  count_hist_logged_ = false;
}

void CUDASingleGPUTreeLearner::ResetTrainFieldDependentState() {
  RefreshRareBinaryClassCache();
  InvalidateGradientCaches();
}

void CUDASingleGPUTreeLearner::SetQuantRareClassRowMult(const uint8_t* row_mult, data_size_t num_data) {
  SerialTreeLearner::SetQuantRareClassRowMult(row_mult, num_data);
  RefreshRareBinaryClassCache();
}

void CUDASingleGPUTreeLearner::SetQuantRareClassOverride(int8_t rare_override) {
  if (rare_binary_override_ != rare_override) {
    rare_binary_override_ = rare_override;
    rare_binary_labels_ = -1;
  }
}

// The gradient quantization resolution: the bin count (effective_quant_bins_),
// the outlier-robust scale, and effective leaf renewal. Uses the lazy
// rare_binary_labels_ cache so ResetConfig / ResetIsConstantHessian never rescan
// labels unless invalidated.
void CUDASingleGPUTreeLearner::ResolveQuantBins(bool is_constant_hessian) {
  effective_quant_bins_ = config_->num_grad_quant_bins;
  // Use the global row count under data-parallel NCCL so every rank resolves the
  // exact same effective_quant_bins_, histogram width, and global sum bound.
  const data_size_t guard_rows =
      (nccl_communicator_ != nullptr && global_num_data_ > 0) ? global_num_data_ : num_data_;
  const uint64_t raw_cap =
      (guard_rows > 0) ? ((1ULL << 31) / static_cast<uint64_t>(guard_rows)) : 0ULL;
  // Reserve 1-bin headroom for error-feedback / stochastic rounding so packed int32
  // histogram sums stay strictly below 2^31 even at boundary row counts.
  const uint64_t guard_cap = (raw_cap > 1ULL) ? (raw_cap - 1ULL) : 0ULL;
  if (config_->use_quantized_grad) {
    // The packed histogram accumulates quantized gradients in (at most) 32-bit
    // halves; HESSIANS bound the range, not gradients: hessians quantize to the
    // FULL bin count (gradients only to +/-bins/2), so the worst per-bin sum is
    // guard_rows * bins. Refuse loudly if it can reach 2^31.
    const uint64_t worst_per_bin = static_cast<uint64_t>(guard_rows) *
        static_cast<uint64_t>(effective_quant_bins_);
    if (worst_per_bin >= (1ULL << 31)) {
      const uint64_t safe_max =
          (guard_rows > 0) ? (((1ULL << 31) - 1ULL) / static_cast<uint64_t>(guard_rows)) : 0ULL;
      const int max_bins = static_cast<int>(safe_max);
      if (config_->quant_bins_from_auto && max_bins >= 2) {
        // the bin count was the mode's auto default, not a user choice: pick
        // the finest dataset-safe count instead of refusing (the guard exists
        // to prevent silent int32 wrap, not to make big data unusable)
        Log::Warning(
            "quant_bins auto default %d exceeds the 32-bit histogram range for "
            "%d rows; using the dataset-safe quant_bins=%d instead (set "
            "quant_bins explicitly to override).",
            effective_quant_bins_, guard_rows, max_bins);
        effective_quant_bins_ = max_bins;
      } else {
        Log::Fatal(
            "quant_bins=%d is too large for %d rows: the per-bin gradient sum can "
            "exceed the 32-bit histogram range. Use quant_bins <= %d for this dataset.",
            effective_quant_bins_, guard_rows, max_bins);
      }
    }
  }
  // Stochastic small-leaf auto-raise: with the historical 4-bin
  // auto default, deep regimes whose leaves get small fit rounding noise and
  // test quality DECLINES mid-training (measured: epsilon-deep peaks at iter
  // ~300 then loses 0.005 AUC; year-deep peaks at ~75 then loses +4.9 MSE;
  // higgs at ~10k rows/leaf is immune). The rounding scheme is innocent --
  // stochastic@64 exactly matches fixedpoint@64 quality -- the resolution is
  // just too coarse for small per-leaf sums, and renew_leaf recovers only
  // ~1/3 of the damage (split-selection noise dominates). So when the bin
  // count is the mode's auto default and the expected leaf is small, use 64
  // bins (fixedpoint's count, capped by the int32 guard ceiling). Costs +28%
  // on epsilon-deep (= fixedpoint's cost) and nothing on big-leaf shapes,
  // which keep the 4-bin speed.
  if (config_->use_quantized_grad && !fixedpoint_quant_ &&
      config_->quant_bins_from_auto) {
    const int64_t depth_leaf_cap = (GrowthMaxDepth() > 0 && GrowthMaxDepth() < 31) ?
        (1LL << GrowthMaxDepth()) : std::numeric_limits<int64_t>::max();
    const int64_t effective_leaves = std::min<int64_t>(config_->num_leaves, depth_leaf_cap);
    const bool use_rm = (!quant_row_mult_.empty() &&
                         static_cast<data_size_t>(quant_row_mult_.size()) == num_data_);
    data_size_t heuristic_rows = guard_rows;
    if (quant_global_active_rows_ >= 0) {
      heuristic_rows = quant_global_active_rows_;
    } else if (use_rm && nccl_communicator_ == nullptr) {
      data_size_t active_rows = 0;
      for (data_size_t i = 0; i < num_data_; ++i) {
        active_rows += (quant_row_mult_[static_cast<size_t>(i)] != 0u);
      }
      heuristic_rows = active_rows;
    }
    const data_size_t rows_per_leaf = static_cast<data_size_t>(
        heuristic_rows / std::max<int64_t>(1, effective_leaves));
    constexpr data_size_t kSmallLeafRows = 4096;
    // the raise needs BOTH conditions: on small datasets (gate-profile scale)
    // 4-bin stochastic noise acts as regularization and finer bins measurably
    // HURT (lattice: dense rmse +5%, unbalance AUC -0.08 even at 16); the
    // fit-the-noise drift only emerges when a big dataset drives many small
    // leaves (year/epsilon deep, >=400k rows)
    constexpr data_size_t kMinRowsForRaise = 100000;
    // extreme binary imbalance defeats finer stochastic bins outright
    // (fraud-deep 577:1 measured AUC .956@4 -> .870@16: rare-class outlier
    // gradients pin the global-max scale, the same no-robust-scale failure
    // mode fixedpoint guards against) -- keep the 4-bin default there. 50:1
    // matches the objective's imbalance-warning threshold.
    bool extreme_imbalance = false;
    if (config_->objective == std::string("binary")) {
      if (quant_global_binary_imbalanced_ >= 0) {
        extreme_imbalance = (quant_global_binary_imbalanced_ == 1);
      } else if (nccl_communicator_ == nullptr) {
        if (stochastic_binary_imbalanced_ < 0) {
          const Metadata& meta = LabelMetadata();
          const label_t* labels = meta.label();
          data_size_t pos = 0;
          data_size_t total = 0;
          if (labels != nullptr) {
            for (data_size_t i = 0; i < num_data_; ++i) {
              if (use_rm && quant_row_mult_[static_cast<size_t>(i)] == 0u) continue;
              pos += (labels[i] > 0);
              ++total;
            }
          }
          const data_size_t minority = std::min(pos, total - pos);
          stochastic_binary_imbalanced_ =
              ((minority == 0) || (static_cast<int64_t>(total - minority) >= 50LL * minority)) ? 1 : 0;
        }
        extreme_imbalance = (stochastic_binary_imbalanced_ == 1);
      }
    }
    const bool multiclass = config_->num_class > 1;
    if (heuristic_rows >= kMinRowsForRaise && rows_per_leaf < kSmallLeafRows &&
        !extreme_imbalance && !multiclass) {
      const int target = is_constant_hessian ? 64 : 16;
      const int raised = static_cast<int>(std::min<uint64_t>(target, guard_cap));
      if (raised > effective_quant_bins_) {
        effective_quant_bins_ = raised;
        Log::Info("stochastic quant_bins auto-raised to %d: ~%d rows/leaf is too "
                  "small for the 4-bin default (test quality would degrade "
                  "mid-training); set quant_bins explicitly to override.",
                  effective_quant_bins_, rows_per_leaf);
      }
    }
  }
  // The outlier-robust scale protects COARSE quantization (its measured win
  // is fraud AUC .9825-vs-.8001 at the 64-bin default): re-anchoring to the
  // bulk buys resolution at the cost of clamping outliers. At fine bin
  // counts the global-max scale already resolves the bulk, and the clamped
  // outlier mass turns into measured quality LOSS that grows with bins
  // (covtype-deep acc .945/.838/.807 at 1024/2048/4096 vs .963 without).
  // 256 keeps every historical behavior (default 64 and the 256-bin gate
  // cell inclusive) and frees fine-grained fixedpoint to behave like the
  // near-lossless mode it is.
  constexpr int kRobustScaleMaxBins = 256;
  // Multiclass is excluded. The guard looks for a SMALL cluster of outlier
  // gradients sitting above a magnitude gap, and re-anchors the quant scale to
  // the bulk below it -- the shape produced by extreme binary imbalance, which
  // is what it was built for. Softmax gradients are bounded and bimodal by
  // construction (p-1 for the true class, p for the rest), so the "outliers"
  // it finds are the most informative gradients in the problem, and clipping
  // them costs real accuracy: measured multi_logloss 1.2219 with the guard vs
  // 1.0956 without, against a 1.0954 full-precision reference (7 classes,
  // max_bin 5). It does not fire at all for binary or regression, so nothing
  // it was designed for is lost here.
  // INTERIM CLAMP (tracked): with NON-constant hessians (binary/multiclass),
  // high quant_bins corrupts training; the threshold is data-dependent
  // (covtype breaks at 2048, imbalanced fraud already at 1024 -- auc .4996;
  // constant-hessian regression is immune at any guard-passing bins).
  // 256 is the verified-safe line across every measured case; clamp there
  // until the corruption is root-caused.
  if (effective_quant_bins_ > 256 && !is_constant_hessian) {
    Log::Warning("quant_bins=%d clamped to 256 for this objective: larger "
                 "values with non-constant hessians corrupt training on "
                 "some data (under investigation); constant-hessian "
                 "regression objectives are unaffected.", effective_quant_bins_);
    effective_quant_bins_ = 256;
  }
  // deterministic=true with auto bin count (quant_bins=0): pick the finest
  // SAFE resolution instead of the historical default -- near-lossless
  // deterministic training is the stated intent. Constant-hessian
  // objectives take the finest guard-passing count up to 2048 (verified
  // lossless-equivalent on year); others stay at the 256 safety line.
  // Test quant_bins_from_auto, not quant_bins == 0: ResolveFalcataParams
  // rewrites the 0 sentinel to the mode default at parse time, so it never
  // reaches here.
  if (config_->deterministic && fixedpoint_quant_ && config_->quant_bins_from_auto) {
    const int safe_cap = static_cast<int>(std::min<uint64_t>(guard_cap, is_constant_hessian ? 2048 : 256));
    if (safe_cap > effective_quant_bins_) {
      effective_quant_bins_ = safe_cap;
      Log::Info("deterministic=true: quant_bins auto-raised to %d (near-lossless "
                "fixedpoint resolution for this dataset)", effective_quant_bins_);
    }
  }
  // Rare-class fixedpoint override (b-20261225): on single-machine binary data
  // where the rarer class has at most 10% of training rows with weight > 0 (full
  // training set, not per bag), fixedpoint defaults to robust_scale=off,
  // quant_bins=256 (still capped by guard_cap for large datasets), and
  // quant_train_renew_leaf=true unless specified explicitly. Disabled in
  // distributed training (multi-GPU / multi-machine) so workers never split on
  // local shard counts.
  const bool is_binary_single =
      config_->num_class <= 1 && config_->objective == std::string("binary");
  const bool is_distributed =
      nccl_communicator_ != nullptr || fp_merge_state_ != nullptr ||
      Network::num_machines() > 1 || config_->num_machines > 1;
  if (fixedpoint_quant_ && is_binary_single && rare_binary_labels_ < 0) {
    if (rare_binary_override_ >= 0) {
      rare_binary_labels_ = rare_binary_override_;
    } else {
      rare_binary_labels_ = IsRareBinaryLabels(
          LabelMetadata(), num_data_,
          quant_row_mult_.empty() ? nullptr : quant_row_mult_.data(),
          static_cast<data_size_t>(quant_row_mult_.size())) ? 1 : 0;
    }
  }
  if (fixedpoint_quant_ && is_binary_single && is_distributed && rare_binary_labels_ == 1 &&
      !logged_rare_distributed_) {
    Log::Info("rare binary class detected in distributed CUDA training "
              "(num_machines=%d, num_gpu=%d): automatic rare-class fixedpoint "
              "override is disabled; set quant_bins=256, quant_train_renew_leaf=true, "
              "and cuda_plan=auto,robust_scale:off explicitly if needed.",
              std::max(Network::num_machines(), config_->num_machines), config_->num_gpu);
    logged_rare_distributed_ = true;
  }
  const bool rare_binary_fixedpoint =
      fixedpoint_quant_ && is_binary_single && !is_distributed && (rare_binary_labels_ == 1);
  bool rare_bins_override = false;
  if (rare_binary_fixedpoint && config_->quant_bins_from_auto) {
    const int rare_bins = static_cast<int>(std::min<uint64_t>(guard_cap, kRareClassQuantBins));
    if (rare_bins != effective_quant_bins_) {
      effective_quant_bins_ = rare_bins;
      rare_bins_override = true;
      Log::Info("rare binary class (<=10%% of rows with weight > 0): "
                "quant_mode=fixedpoint resolved auto quant_bins to %d "
                "(set quant_bins explicitly to override).",
                effective_quant_bins_);
    }
  }
  // Evaluate robust-scale eligibility AFTER final bin resolution (clamps and
  // deterministic auto-raise) so it matches CPU (cpu_gradient_discretizer.hpp)
  // and respects kRobustScaleMaxBins on the actual bin count. Resolve from the
  // booster's own Config so unrelated Datasets cannot clobber robust_scale.
  const FalcataPlan quant_plan = FalcataPlan::FromConfig(*config_);
  const bool auto_disable_robust_scale =
      rare_binary_fixedpoint && !quant_plan.robust_scale_explicit;
  const bool rare_robust_override = auto_disable_robust_scale && quant_plan.robust_scale &&
      effective_quant_bins_ <= kRobustScaleMaxBins && config_->num_class <= 1;
  fixedpoint_robust_scale_ = fixedpoint_quant_ && quant_plan.robust_scale &&
      !auto_disable_robust_scale &&
      effective_quant_bins_ <= kRobustScaleMaxBins && config_->num_class <= 1;
  const bool rare_renew_override =
      rare_binary_fixedpoint && config_->quant_train_renew_leaf_from_auto;
  effective_quant_train_renew_leaf_ =
      config_->quant_train_renew_leaf || rare_renew_override;
  rare_binary_override_active_ =
      rare_bins_override || rare_robust_override || rare_renew_override;
  if (config_->use_quantized_grad && effective_quant_bins_ < 2) {
    Log::Fatal("quant_bins=%d is invalid for %d rows (at least 2 quantization bins are required); "
               "use quant_mode=none for datasets exceeding 1B rows.", effective_quant_bins_, guard_rows);
  }
  if (fixedpoint_quant_) {
    Log::Info("quant_mode=fixedpoint: non-stochastic quant with %d bins", effective_quant_bins_);
  }
}

void CUDASingleGPUTreeLearner::OnRareBinaryStepLimitConfigChanged(const Config* /*old_config*/) {
  if (cuda_best_split_finder_ != nullptr && cuda_histogram_constructor_ != nullptr) {
    cuda_best_split_finder_->ResetConfig(config_, cuda_histogram_constructor_->cuda_hist());
  }
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  ReleaseDeviceLevelGraphs();
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
}

void CUDASingleGPUTreeLearner::ResetTrainingData(
  const Dataset* train_data,
  bool is_constant_hessian) {
  if (cuda_wide_tree_learner_ != nullptr) {
    SerialTreeLearner::ResetTrainingData(train_data, is_constant_hessian);
    cuda_wide_tree_learner_->Init(train_data_, config_, col_sampler_, is_constant_hessian);
    return;
  }
  // cuda_plan key compact_prefill_dt: the last tree's prefill may still be running on its own stream and reading
  // the old data's buffers; it finishes before anything below resizes or frees them
  InvalidatePrefillMeta();
  nccl_rs_plan_valid_ = false;
  SerialTreeLearner::ResetTrainingData(train_data, is_constant_hessian);
  CHECK_EQ(num_features_, train_data_->num_features());
  if (cuda_leaf_constraints_ != nullptr) {
    cuda_leaf_constraints_->SetFeatureMeta(train_data_);
  }
  if (LabelsChangeHistogramLayout()) {
    ResizeVectorPlanes();
    cuda_best_split_finder_->InitVectorMode(vec_num_targets_);
  }
  if (count_hist_cache_ != nullptr) {
    count_hist_cache_->Clear();  // cuda_plan key forest_count_hist: the gradient arrays get other values
  }
  count_hist_logged_ = false;
  cuda_histogram_constructor_->ResetTrainingData(train_data, share_state_.get());
  // a dataset without a usable feature (all filtered, e.g. by feature_pre_filter) has no histogram offsets: zero
  // bins, as in Init
  const auto& feature_hist_offsets = share_state_->feature_hist_offsets();
  num_total_bin_ = feature_hist_offsets.empty() ? 0 : static_cast<int>(feature_hist_offsets.back());
  cuda_data_partition_->ResetTrainingData(train_data, num_total_bin_ * std::max(1, vec_num_targets_),
    cuda_histogram_constructor_->cuda_hist_pointer());
  cuda_best_split_finder_->ResetTrainingData(
    cuda_histogram_constructor_->cuda_hist(),
    train_data,
    share_state_->feature_hist_offsets());
  if (config_->tree_growth == std::string("oblivious")) {
    cuda_best_split_finder_->SetCEGB({}, {}, 0.0, 0.0, train_data, /*preserve_history=*/false);
    if (cuda_oblivious_trainer_ != nullptr) {
      cuda_oblivious_trainer_->SetCEGB(config_, train_data, /*preserve_history=*/false);
    } else if (ObliviousCEGBState::HasPenaltyConfig(config_)) {
      cuda_oblivious_trainer_.reset(new CUDAObliviousTreeTrainer());
      cuda_oblivious_trainer_->SetCEGB(config_, train_data, /*preserve_history=*/false);
    }
  } else {
    cuda_best_split_finder_->SetCEGB(
      config_->cegb_penalty_feature_coupled,
      config_->cegb_penalty_feature_lazy,
      config_->cegb_tradeoff,
      config_->cegb_penalty_split,
      train_data,
      /*preserve_history=*/false);
    if (cuda_oblivious_trainer_ != nullptr) {
      cuda_oblivious_trainer_->SetCEGB(config_, train_data, /*preserve_history=*/false);
    }
  }
  SyncHistFP32();
  cuda_smaller_leaf_splits_->Resize(num_data_);
  cuda_larger_leaf_splits_->Resize(num_data_);
  if (config_->linear_tree) {
    if (cuda_pl_trainer_ != nullptr) {
      cuda_pl_trainer_->InvalidateCache();
    }
    // the leaf models fit the new rows' raw values, whose NaN flags pick the complete-row rule
    InitLinearTreeCUDA(train_data_);
  } else if (config_->split_axis == std::string("sparse_oblique")) {
    InitRawDataCUDA(train_data_);
  }
  CHECK_EQ(is_constant_hessian, share_state_->is_constant_hessian);
  if (!boosting_on_cuda_) {
    const size_t grad_planes = static_cast<size_t>(std::max(1, vec_full_targets_ > 1 ? vec_full_targets_ : vec_num_targets_));
    cuda_gradients_.Resize(static_cast<size_t>(num_data_) * grad_planes);
    cuda_hessians_.Resize(static_cast<size_t>(num_data_) * grad_planes);
  }
  if (cuda_gradient_discretizer_ != nullptr) {
    // Re-scan class counts once for the new dataset and re-resolve quantization
    // policy (rare-class binary detection and large-data int32 histogram ceiling
    // depend on the data).
    RefreshRareBinaryClassCache();
    ResolveQuantBins(is_constant_hessian);
    SyncRareBinaryStepLimitConfig(rare_binary_override_active_, /*refresh_subcomponents=*/true);
    cuda_histogram_constructor_->SetNumGradQuantBins(effective_quant_bins_);
    cuda_gradient_discretizer_->SetNumGradQuantBins(effective_quant_bins_);
    cuda_gradient_discretizer_->SetRobustScale(fixedpoint_robust_scale_);
    // Row buffers, reduction geometry and error-feedback residuals belong to the old dataset. Keep the Philox
    // tree counter, but initialize new rows with no residual history.
    const int iteration = cuda_gradient_discretizer_->iteration();
    cuda_gradient_discretizer_->Init(num_data_, config_->num_leaves, train_data_->num_features(), train_data_);
    cuda_gradient_discretizer_->SetIteration(iteration);
  }
  // training data changed: the predrawn column sample and any prefilled
  // compact view belong to the old data / re-seeded sampler
  last_tree_num_leaves_ = 0;
  InvalidatePrefillMeta();
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  ReleaseDeviceLevelGraphs();  // captured buffer pointers may have changed
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
  // the histogram constructor dropped the old data's column-major copy: decide again after a tree on the new data
  colmajor_fill_pending_ = cuda_histogram_constructor_->ColMajorFillApplicable();
  colmajor_fill_trees_seen_ = 0;
  // colmajor_direct: the old data's view is gone; choose a regime for the new data and build its view
  InitViewRegime("update(train_set=...)");
  cuda_honest_orig_used_indices_ = nullptr;
  cuda_honest_orig_num_used_ = 0;
  cuda_honest_est_active_ = false;
  if (cuda_honest_helper_ != nullptr) {
    cuda_honest_helper_->InvalidateCache();
  }
}

void CUDASingleGPUTreeLearner::ResetIsConstantHessian(bool is_constant_hessian) {
  // the objective was rebuilt for the same Dataset (its weights were set or cleared after the Booster was created,
  // #533): the quantization resolution chosen at Init for the old hessians must follow, or training differs from a
  // Booster created with the new metadata (deterministic=true resolves 2048 bins for constant hessians, 256 otherwise)
  const bool changed = is_constant_hessian != share_state_->is_constant_hessian;
  const bool cache_invalid = (rare_binary_labels_ < 0);
  SerialTreeLearner::ResetIsConstantHessian(is_constant_hessian);
  if ((!changed && !cache_invalid) || cuda_gradient_discretizer_ == nullptr) {
    return;
  }
  const int old_quant_bins = effective_quant_bins_;
  const bool old_robust_scale = fixedpoint_robust_scale_;
  const bool old_renew_leaf = effective_quant_train_renew_leaf_;
  ResolveQuantBins(is_constant_hessian);
  const bool step_limit_changed =
      SyncRareBinaryStepLimitConfig(rare_binary_override_active_, /*refresh_subcomponents=*/true);
  if (effective_quant_bins_ == old_quant_bins &&
      fixedpoint_robust_scale_ == old_robust_scale &&
      effective_quant_train_renew_leaf_ == old_renew_leaf &&
      !step_limit_changed) {
    return;
  }
  if (effective_quant_bins_ != old_quant_bins ||
      fixedpoint_robust_scale_ != old_robust_scale) {
    cuda_histogram_constructor_->SetNumGradQuantBins(effective_quant_bins_);
    cuda_gradient_discretizer_->SetNumGradQuantBins(effective_quant_bins_);
    cuda_gradient_discretizer_->SetRobustScale(fixedpoint_robust_scale_);
    // the error-feedback residuals are in units of the old bins: start them again, keeping the Philox tree counter (as
    // ResetTrainingData does)
    const int iteration = cuda_gradient_discretizer_->iteration();
    cuda_gradient_discretizer_->Init(num_data_, config_->num_leaves, train_data_->num_features(), train_data_);
    cuda_gradient_discretizer_->SetIteration(iteration);
  }
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  ReleaseDeviceLevelGraphs();  // a captured level bakes in the bin count / renewal mode
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
}

void CUDASingleGPUTreeLearner::ResetConfig(const Config* config) {
  // test hook: FALCATA_TEST_LEARNER_RESET_THROW=n makes a learner fail to take a config of n leaves
  const char* fail_leaves = std::getenv("FALCATA_TEST_LEARNER_RESET_THROW");
  if (fail_leaves != nullptr && std::atoi(fail_leaves) == config->num_leaves) {
    Log::Fatal("learner reset failure (injected for a test)");
  }
  if (cuda_wide_tree_learner_ != nullptr) {
    if (!CUDAWideTreeLearner::CanUse(train_data_, config, col_sampler_)) {
      Log::Fatal("Cannot reset parameters on the wide CUDA learner to a configuration it does not support "
                 "(such as monotone_constraints, zero_as_missing, pgbm_leaf_variance, or specialized tree modes); "
                 "use device_type=cpu or construct a new Booster.");
    }
    SerialTreeLearner::ResetConfig(config);
    bynode_keyed_ = FalcataPlan::FromConfig(*config).level_bynode_masks &&
      SamplesNodeFeatures(*config) && config->interaction_constraints_vector.empty();
    bynode_level_masks_ = bynode_keyed_;
    cuda_wide_tree_learner_->ResetConfig(config, col_sampler_);
    return;
  }
  // cuda_plan key compact_prefill_dt: the last tree's prefill finishes before any buffer below is resized
  InvalidatePrefillMeta();
  nccl_rs_plan_valid_ = false;
  // Consume saved apply scratch before any config-dependent histogram/partition resize. No-op normally.
  seq_eval_deferred_leaf_map_ = false;
  seq_eval_deferred_num_leaves_ = 0;
  oblivious_partition_deferred_ = false;
  oblivious_partition_num_leaves_ = 0;
  cuda_data_partition_->EnsureLevelPartitioned();
  const int old_num_leaves = config_->num_leaves;
  const bool quant_cfg_changed =
      (config_->use_quantized_grad != config->use_quantized_grad) ||
      (config_->ResolvedQuantMode() != config->ResolvedQuantMode()) ||
      (config_->num_grad_quant_bins != config->num_grad_quant_bins) ||
      (config_->quant_bins_from_auto != config->quant_bins_from_auto) ||
      (config_->quant_train_renew_leaf != config->quant_train_renew_leaf) ||
      (config_->quant_train_renew_leaf_from_auto != config->quant_train_renew_leaf_from_auto) ||
      (config_->cuda_plan != config->cuda_plan) ||
      (config_->objective != config->objective) ||
      (config_->deterministic != config->deterministic) ||
      (config_->num_leaves != config->num_leaves) ||
      (config_->num_class != config->num_class) ||
      (config_->num_machines != config->num_machines) ||
      (config_->num_gpu != config->num_gpu);
  if (vec_full_targets_ > 1) {
    ResolveVectorHessianMode();  // of the current labels, so that only a changed parameter counts as a change below
  }
  const int old_vec_sketch_targets = vec_sketch_targets_;
  const int old_vec_full_targets = vec_full_targets_;
  const VecSketchMethod old_vec_sketch_method = vec_sketch_method_;
  const bool old_vec_varying_hessian = vec_varying_hessian_;
  const bool old_vec_needs_full_refit = vec_needs_full_refit_;
  const bool old_vec_single_plane_hess = vec_single_plane_hess_;
  const Config* old_config = config_;
  SerialTreeLearner::ResetConfig(config);
  if (old_vec_full_targets > 1 || (config_->tree_mode == std::string("vector_leaf") && config_->num_class > 1)) {
    ResolveVectorSketchConfig();
    if (vec_full_targets_ != old_vec_full_targets ||
        vec_sketch_targets_ != old_vec_sketch_targets ||
        vec_sketch_method_ != old_vec_sketch_method) {
      const int new_full = vec_full_targets_;
      const int new_planes = vec_sketch_targets_;
      // Restore prior state before throwing so GBDT::ResetConfig rollback sees consistent state.
      vec_full_targets_ = old_vec_full_targets;
      vec_sketch_targets_ = old_vec_sketch_targets;
      vec_sketch_method_ = old_vec_sketch_method;
      vec_varying_hessian_ = old_vec_varying_hessian;
      vec_needs_full_refit_ = old_vec_needs_full_refit;
      vec_single_plane_hess_ = old_vec_single_plane_hess;
      const std::string new_method = config->ResolvedSketchMethod(vec_labels_differ_);
      SerialTreeLearner::ResetConfig(old_config);
      vec_target_weights_ = vector_leaf_cpu::ActiveTargetWeights(config_);
      vec_hessian_weights_uploaded_ = false;
      Log::Fatal("Changing vector-leaf target count (%d -> %d), split-finding sketch planes (%d -> %d), "
                 "or sketch_method (%s -> %s) via reset_parameter is not supported on an initialized CUDA tree learner. "
                 "sketch_method=auto depends on lambda_l1, max_delta_step, monotone_constraints and missing labels: to "
                 "change those, set sketch_method=%s from the start.",
                 old_vec_full_targets, new_full, old_vec_sketch_targets, new_planes,
                 old_config->ResolvedSketchMethod(vec_labels_differ_).c_str(), new_method.c_str(),
                 config->boosting == std::string("rf") ? "random_sample" : "top_k");
    }
  }
  // cuda_plan key leaf_map_no_zero: the verdict is re-derived by the next Train; a bagged subset set before it zeroes
  if (cuda_data_partition_ != nullptr) {
    cuda_data_partition_->SetLeafMapZeroDead(false);
    if (!config_->honest && cuda_honest_est_active_) {
      cuda_honest_est_active_ = false;
      cuda_data_partition_->SetUsedDataIndices(cuda_honest_orig_used_indices_, cuda_honest_orig_num_used_);
    }
  }
  if (count_hist_cache_ != nullptr) {
    count_hist_cache_->Clear();  // cuda_plan key forest_count_hist: built again on the next tree
  }
  count_hist_logged_ = false;
  if (nccl_communicator_ == nullptr && fp_merge_state_ == nullptr &&
      config_->gpu_device_id >= 0 && config_->gpu_device_id != gpu_device_id_) {
    Log::Fatal("Changing gpu device ID by resetting configuration parameter is not allowed for CUDA tree learner.");
  }
  num_threads_ = OMP_NUM_THREADS();
  if (config_->num_leaves != old_num_leaves) {
    leaf_best_split_feature_.resize(config_->num_leaves, -1);
    leaf_best_split_threshold_.resize(config_->num_leaves, 0);
    leaf_best_split_default_left_.resize(config_->num_leaves, 0);
    leaf_num_data_.resize(config_->num_leaves, 0);
    leaf_data_start_.resize(config_->num_leaves, 0);
    leaf_sum_gradients_.resize(config_->num_leaves, 0.0f);
    leaf_sum_hessians_.resize(config_->num_leaves, 0.0f);
    if (nccl_communicator_ != nullptr) {
      global_num_data_in_leaf_.resize(config_->num_leaves, 0);
    }
    if (cuda_gradient_discretizer_ != nullptr) {
      // Host bookkeeping of histogram widths is leaf-indexed as well. A budget increase must not index the old
      // vectors; reinitialize only the leaf metadata, retaining the device residuals and stochastic tree counter.
      cuda_gradient_discretizer_->InitLeafMetadata(config_->num_leaves);
      cuda_leaf_gradient_stat_buffer_.Resize(config_->num_leaves);
      cuda_leaf_hessian_stat_buffer_.Resize(config_->num_leaves);
    }
  }
  // per-node feature selection was decided once in Init: a reset that adds or removes interaction constraints or
  // changes feature_fraction_bynode was ignored (the CPU learner's ColSampler takes it, #522)
  select_features_by_node_ = !config_->interaction_constraints_vector.empty() || SamplesNodeFeatures(*config_);
  use_monotone_constraints_ = !config_->monotone_constraints.empty();
  use_monotone_intermediate_ = use_monotone_constraints_ &&
    (config_->monotone_constraints_method == std::string("intermediate"));
  use_monotone_advanced_ = use_monotone_constraints_ &&
    (config_->monotone_constraints_method == std::string("advanced"));
  if (use_monotone_constraints_) {
    leaf_constraint_min_.resize(config_->num_leaves, -std::numeric_limits<double>::max());
    leaf_constraint_max_.resize(config_->num_leaves, std::numeric_limits<double>::max());
    monotone_constraints_.resize(train_data_->num_features(), 0);
    for (int inner_feature_index = 0; inner_feature_index < train_data_->num_features(); ++inner_feature_index) {
      const int real_feature_index = train_data_->RealFeatureIndex(inner_feature_index);
      monotone_constraints_[inner_feature_index] =
        config_->monotone_constraints[real_feature_index];
    }
    if (UseShadowMonotoneTree()) {
      cuda_leaf_constraints_.reset(
        LeafConstraintsBase::Create(base_config_, config_->num_leaves, train_data_->num_features()));
      cuda_leaf_constraints_->SetFeatureMeta(train_data_);
      monotone_leaf_splits_cache_.Resize(static_cast<size_t>(config_->num_leaves));
      monotone_best_splits_.resize(static_cast<size_t>(config_->num_leaves));
    } else {
      cuda_leaf_constraints_.reset();
    }
  } else {
    cuda_leaf_constraints_.reset();
  }
  if (!use_monotone_advanced_) {
    cuda_best_split_finder_->ClearAdvancedMonotoneBounds();
  }
  if (!config_->monotone_constraints.empty() || CostEfficientGradientBoosting::IsEnable(config_)) {
    use_hybrid_growth_ = false;
  }
  bynode_keyed_ = FalcataPlan::Get().level_bynode_masks && SamplesNodeFeatures(*config_) &&
    config_->interaction_constraints_vector.empty();
  bynode_level_masks_ = bynode_keyed_;
  if (vec_num_targets_ > 1) {
    CheckVectorLeafSupported();
  }
  cuda_histogram_constructor_->SetKeepsLeafHistograms(!GrowsObliviousVectorTrees());
  cuda_histogram_constructor_->ResetConfig(config);
  cuda_best_split_finder_->ResetConfig(config, cuda_histogram_constructor_->cuda_hist());
  if (cuda_oblivious_trainer_ != nullptr) {
    cuda_oblivious_trainer_->SetCEGB(config_, train_data_, /*preserve_history=*/true);
  } else if (config_->tree_growth == std::string("oblivious") && ObliviousCEGBState::HasPenaltyConfig(config_)) {
    cuda_oblivious_trainer_.reset(new CUDAObliviousTreeTrainer());
    cuda_oblivious_trainer_->SetCEGB(config_, train_data_, /*preserve_history=*/true);
  }
  cuda_best_split_finder_->SetSelectFeaturesByNode(select_features_by_node_);
  cuda_best_split_finder_->EnableLevelNodeMasks(bynode_level_masks_);
  cuda_data_partition_->ResetConfig(config, cuda_histogram_constructor_->cuda_hist_pointer());
  SyncHistFP32();
  if (cuda_gradient_discretizer_ != nullptr) {
    // Re-apply resolved quantization policy when quantization-relevant settings changed
    // or the rarity cache was invalidated (skip pure LR resets to avoid redundant work/logs).
    if (quant_cfg_changed || rare_binary_labels_ < 0 ||
        (rare_binary_override_ >= 0 && rare_binary_labels_ != rare_binary_override_)) {
      const int old_quant_bins = effective_quant_bins_;
      const bool old_robust_scale = fixedpoint_robust_scale_;
      fixedpoint_quant_ = (config_->ResolvedQuantMode() == QuantMode::kFixedPoint);
      ResolveQuantBins(share_state_->is_constant_hessian);
      if (effective_quant_bins_ != old_quant_bins ||
          fixedpoint_robust_scale_ != old_robust_scale) {
        cuda_histogram_constructor_->SetNumGradQuantBins(effective_quant_bins_);
        cuda_gradient_discretizer_->SetNumGradQuantBins(effective_quant_bins_);
        cuda_gradient_discretizer_->SetRobustScale(fixedpoint_robust_scale_);
        const int iteration = cuda_gradient_discretizer_->iteration();
        cuda_gradient_discretizer_->Init(num_data_, config_->num_leaves, train_data_->num_features(), train_data_);
        cuda_gradient_discretizer_->SetIteration(iteration);
      }
    }
    SyncRareBinaryStepLimitConfig(rare_binary_override_active_, /*refresh_subcomponents=*/true);
  } else {
    effective_quant_train_renew_leaf_ = config_->quant_train_renew_leaf;
    rare_binary_override_active_ = false;
    SyncRareBinaryStepLimitConfig(false, /*refresh_subcomponents=*/true);
  }
  // config changed: SerialTreeLearner::ResetConfig re-seeded the column
  // sampler, so the predrawn sample / prefilled view are stale
  last_tree_num_leaves_ = 0;
  InvalidatePrefillMeta();
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  ReleaseDeviceLevelGraphs();  // captured buffer pointers / budgets may have changed
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
  // colmajor_direct: a new feature_fraction may call for the other regime (other config changes keep it, so a
  // per-round reset_parameter callback does not rebuild the view)
  if (cuda_histogram_constructor_->colmajor_direct() && config_->feature_fraction != view_decided_ff_) {
    InitViewRegime("a feature_fraction change");
  }
}

void CUDASingleGPUTreeLearner::SetAllowedFeatures(const std::vector<uint8_t>& allowed_raw_mask) {
  InvalidatePrefillMeta();
  static_packed_view_active_ = false;
  compact_col_signature_ = 0;
  col_sampler_.SetAllowedFeatures(allowed_raw_mask);
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  ReleaseDeviceLevelGraphs();
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
}

void CUDASingleGPUTreeLearner::PresizeLevelBuffers() {
  size_t free_bytes = 0, total_bytes = 0;
  CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&free_bytes, &total_bytes));
  const size_t kMaxPresizeBytes = std::max<size_t>(size_t{256} << 20, total_bytes / 8);
  int max_pairs = config_->num_leaves / 2 + 2;
  if (GrowthMaxDepth() > 0 && GrowthMaxDepth() < 30) {
    // a level of a depth-limited tree has at most 2^(max_depth - 1) pairs
    max_pairs = std::min(max_pairs, (1 << (GrowthMaxDepth() - 1)) + 2);
  }
  cuda_data_partition_->PresizeLevelBuffers();
  cuda_best_split_finder_->PresizeLevelOutput(max_pairs, kMaxPresizeBytes);
  if (config_->use_quantized_grad) {
    cuda_histogram_constructor_->PresizeBitChangeScratch(max_pairs, kMaxPresizeBytes);
  }
}

CUDASingleGPUTreeLearner::TreeCounters CUDASingleGPUTreeLearner::tree_counters() const {
  TreeCounters counters;
  counters.trees = tree_count_;
  counters.bynode = bynode_tree_count_;
  counters.discretizer = cuda_gradient_discretizer_ ? cuda_gradient_discretizer_->iteration() : 0;
  counters.extra_trees = cuda_best_split_finder_ ? cuda_best_split_finder_->extra_tree_counter() : 0u;
  counters.oblivious = cuda_oblivious_tree_counter_;
  counters.honest = cuda_honest_tree_counter_;
  counters.sparse_oblique = cuda_sparse_oblique_tree_counter_;
  return counters;
}

void CUDASingleGPUTreeLearner::SetTreeCounters(const TreeCounters& counters) {
  tree_count_ = counters.trees;
  bynode_tree_count_ = counters.bynode;
  if (cuda_gradient_discretizer_) {
    cuda_gradient_discretizer_->SetIteration(counters.discretizer);
  }
  if (cuda_best_split_finder_) {
    cuda_best_split_finder_->SetExtraTreeCounter(counters.extra_trees);
  }
  cuda_oblivious_tree_counter_ = counters.oblivious;
  cuda_honest_tree_counter_ = counters.honest;
  cuda_sparse_oblique_tree_counter_ = counters.sparse_oblique;
}

std::unique_ptr<TreeLearner::DrawState> CUDASingleGPUTreeLearner::SaveDrawState() {
  std::unique_ptr<CUDADrawState> state(new CUDADrawState(col_sampler_));
  FillDrawState(state.get());
  state->counters = tree_counters();
  SaveDiscretizerErrorFeedbackDevice(&state->error_feedback);
  if (cuda_best_split_finder_ != nullptr) {
    cuda_best_split_finder_->SaveRandoms(&state->randoms);
  }
  if (HasCEGBState()) {
    SaveCEGBHistory(&state->cegb_history);
    state->has_cegb_history = true;
  }
  state->forest_sample = forest_next_sample_;
  state->forest_sample_ready = forest_next_sample_ready_;
  return state;
}

void CUDASingleGPUTreeLearner::RestoreDrawState(const DrawState* state) {
  const auto* saved = static_cast<const CUDADrawState*>(state);
  InvalidatePrefillMeta();  // a prefill for the next tree's sample is of the dropped draws
  SerialTreeLearner::RestoreDrawState(state);
  SetTreeCounters(saved->counters);
  RestoreDiscretizerErrorFeedbackDevice(saved->error_feedback);
  if (cuda_best_split_finder_ != nullptr) {
    cuda_best_split_finder_->RestoreRandoms(saved->randoms);
  }
  if (saved->has_cegb_history) {
    RestoreCEGBHistory(saved->cegb_history);
  }
  forest_next_sample_ = saved->forest_sample;
  forest_next_sample_ready_ = saved->forest_sample_ready;
}

void CUDASingleGPUTreeLearner::EnableMulticlassStream() {
  if (multiclass_stream_active_) {
    return;
  }
  SetCUDADevice(gpu_device_id_, __FILE__, __LINE__);
  if (multiclass_exec_stream_ == nullptr) {
    CUDASUCCESS_OR_FATAL(cudaStreamCreateWithFlags(&multiclass_exec_stream_, cudaStreamNonBlocking));
  }
  if (multiclass_tree_stream_ == nullptr) {
    CUDASUCCESS_OR_FATAL(cudaStreamCreateWithFlags(&multiclass_tree_stream_, cudaStreamNonBlocking));
  }
  if (multiclass_done_event_ == nullptr) {
    CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&multiclass_done_event_, cudaEventDisableTiming));
  }
  InvalidatePrefillMeta();
  cuda_smaller_leaf_splits_->SetStream(multiclass_exec_stream_);
  cuda_larger_leaf_splits_->SetStream(multiclass_exec_stream_);
  cuda_histogram_constructor_->SetExecStream(multiclass_exec_stream_);
  cuda_data_partition_->SetExecStream(multiclass_exec_stream_);
  cuda_best_split_finder_->SetExecStream(multiclass_exec_stream_);
  if (cuda_gradient_discretizer_ != nullptr) {
    cuda_gradient_discretizer_->SetStream(multiclass_exec_stream_);
  }
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  ReleaseDeviceLevelGraphs();
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
  multiclass_stream_active_ = true;
}

void CUDASingleGPUTreeLearner::DisableMulticlassStream() {
  if (!multiclass_stream_active_) {
    return;
  }
  if (multiclass_exec_stream_ != nullptr) {
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(multiclass_exec_stream_));
  }
  multiclass_stream_active_ = false;
  cuda_smaller_leaf_splits_->SetStream(nullptr);
  cuda_larger_leaf_splits_->SetStream(nullptr);
  cuda_histogram_constructor_->SetExecStream(nullptr);
  cuda_data_partition_->SetExecStream(nullptr);
  cuda_best_split_finder_->SetExecStream(nullptr);
  if (cuda_gradient_discretizer_ != nullptr) {
    cuda_gradient_discretizer_->SetStream(nullptr);
  }
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  ReleaseDeviceLevelGraphs();
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
}

void CUDASingleGPUTreeLearner::DisableMulticlassStreamNoThrow() noexcept {
  if (!multiclass_stream_active_) {
    return;
  }
  bool stream_drained = true;
  if (multiclass_exec_stream_ != nullptr) {
    const cudaError_t sync_err = cudaStreamSynchronize(multiclass_exec_stream_);
    if (sync_err != cudaSuccess) {
      stream_drained = false;
      CUDA_CLEANUP_NOTHROW(sync_err);
    }
  }
  if (!stream_drained) {
    // Quarantine pinned readback destinations that may still have async transfers in flight
    // on multiclass_exec_stream_ so neither destructors nor a surviving learner free/reuse them.
    if (cuda_data_partition_ != nullptr) {
      cuda_data_partition_->QuarantinePinnedSplitInfoNoThrow();
    }
    if (cuda_best_split_finder_ != nullptr) {
      cuda_best_split_finder_->QuarantinePinnedLeafBestSplitsNoThrow();
    }
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
    pinned_device_level_journal_ = nullptr;
    device_level_journal_size_ = 0;
    pinned_selective_prefix_split_infos_ = nullptr;
    pinned_selective_prefix_split_infos_count_ = 0;
    pinned_selective_prefix_cat_inner_ = nullptr;
    pinned_selective_prefix_cat_inner_count_ = 0;
    pinned_device_level_flag_ = nullptr;
    device_level_flag_device_ = nullptr;
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
  }
  multiclass_stream_active_ = false;
  if (cuda_smaller_leaf_splits_ != nullptr) {
    cuda_smaller_leaf_splits_->SetStream(nullptr);
  }
  if (cuda_larger_leaf_splits_ != nullptr) {
    cuda_larger_leaf_splits_->SetStream(nullptr);
  }
  if (cuda_histogram_constructor_ != nullptr) {
    cuda_histogram_constructor_->SetExecStream(nullptr);
  }
  if (cuda_data_partition_ != nullptr) {
    cuda_data_partition_->SetExecStream(nullptr);
  }
  if (cuda_best_split_finder_ != nullptr) {
    cuda_best_split_finder_->SetExecStream(nullptr);
  }
  if (cuda_gradient_discretizer_ != nullptr) {
    cuda_gradient_discretizer_->SetStream(nullptr);
  }
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  try {
    ReleaseDeviceLevelGraphs();
  } catch (...) {
  }
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
}

bool CUDASingleGPUTreeLearner::MulticlassConcurrentSupported() const {
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  if (FalcataDebug().debug || FalcataDebug().dump) {
    return false;
  }
  if (config_->era_split_mode != std::string("none")) {
    return false;
  }
  if (config_->tree_growth == std::string("oblivious")) {
    if (vec_num_targets_ > 1 || nccl_communicator_ != nullptr || fp_merge_state_ != nullptr ||
        config_->linear_tree || config_->split_axis == std::string("sparse_oblique") ||
        config_->post_prune_gamma > 0.0) {
      return false;
    }
    // Non-quantized oblivious with feature_fraction_bynode < 1 uses stateful ColSampler::GetByNode.
    if (!config_->use_quantized_grad && config_->feature_fraction_bynode < 1.0 - kEpsilon &&
        !col_sampler_.level_sampling()) {
      return false;
    }
    return train_data_->num_features() > 0;
  }
  if (!HybridGrowthUsable() || vec_num_targets_ > 1 || nccl_communicator_ != nullptr ||
      fp_merge_state_ != nullptr) {
    return false;
  }
  if (cuda_histogram_constructor_ == nullptr || cuda_best_split_finder_ == nullptr ||
      !cuda_histogram_constructor_->SupportsBatchedLevel() ||
      !cuda_best_split_finder_->SupportsBatchedLevel() ||
      !cuda_histogram_constructor_->DeviceLevelConstructSupported()) {
    return false;
  }
  if (cuda_best_split_finder_->num_used_tasks() == 0 ||
      device_levels_disabled_ || device_tree_scratch_refused_) {
    return false;
  }
  if (select_features_by_node_ && !bynode_keyed_) {
    // Non-keyed bynode uses stateful ColSampler::GetByNode; disallow concurrent slot races.
    return false;
  }
  const bool nonquant_selective_async =
      !config_->use_quantized_grad && UseSelectiveGrowth() && vec_num_targets_ <= 1 &&
      cuda_histogram_constructor_ != nullptr && cuda_best_split_finder_ != nullptr &&
      cuda_histogram_constructor_->SupportsBatchedLevel() &&
      cuda_best_split_finder_->SupportsBatchedLevel();
  const bool quant_selective_async =
      config_->use_quantized_grad && UseSelectiveGrowth() &&
      vec_num_targets_ <= 1 &&
      cuda_histogram_constructor_ != nullptr && cuda_best_split_finder_ != nullptr &&
      cuda_histogram_constructor_->SupportsBatchedLevel() &&
      cuda_best_split_finder_->SupportsBatchedLevel();
  if (nonquant_selective_async || quant_selective_async) {
    return true;
  }
  if (select_features_by_node_ && !(DeviceTreeRequested() && DeviceBynodeMasksUsable())) {
    return false;
  }
  if (has_categorical_feature_ && (!DeviceTreeRequested() || device_tree_cat_gate_ == 0)) {
    return false;
  }
  if (!(DeviceTreeRequested() || SelectiveDeviceTree())) {
    return false;
  }
  if (!config_->use_quantized_grad && !NonquantDeviceTreeShape()) {
    return false;
  }
  return true;
#else
  return false;
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
}

size_t CUDASingleGPUTreeLearner::EstimateMulticlassSlotBytes() const {
  const size_t n_data = static_cast<size_t>(std::max<data_size_t>(0, num_data_));
  const size_t n_leaves = static_cast<size_t>(std::max(1, config_->num_leaves));
  const size_t n_bins = static_cast<size_t>(std::max(0, num_total_bin_));
  // Histograms (2 * num_total_bin * num_leaves * sizeof(hist_t))
  size_t bytes = n_leaves * 2 * n_bins * sizeof(hist_t);
  // Data partition per-row arrays: data_indices, out_data_indices, data_index_to_leaf_index, block_to_left_offset
  bytes += n_data * (3 * sizeof(data_size_t) + sizeof(uint16_t));
  // Gradient discretizer per-row discretized buffer (4 B/row; quant_ef residuals are shared with slot 0)
  // or non-quantized interleaved float2 grad/hess buffer (8 B/row)
  bytes += n_data * (config_->use_quantized_grad ? size_t{4} : size_t{8});
  // Tree pool slab + level output / bit-change scratch
  bytes += CUDATree::PooledDeviceBufferSize(config_->num_leaves);
  int max_pairs = config_->num_leaves / 2 + 2;
  if (GrowthMaxDepth() > 0 && GrowthMaxDepth() < 30) {
    max_pairs = std::min(max_pairs, (1 << (GrowthMaxDepth() - 1)) + 2);
  }
  if (cuda_best_split_finder_ != nullptr) {
    bytes += 2 * static_cast<size_t>(cuda_best_split_finder_->num_tasks()) *
             static_cast<size_t>(max_pairs) * sizeof(CUDASplitInfo);
  }
  if (config_->use_quantized_grad && cuda_histogram_constructor_ != nullptr) {
    bytes += cuda_histogram_constructor_->BitChangeScratchEntries(max_pairs) * sizeof(hist_t);
  }
  if (select_features_by_node_ && cuda_best_split_finder_ != nullptr) {
    const size_t slots = n_leaves + 2;
    const size_t nf = static_cast<size_t>(std::max(1, num_features_));
    const size_t nt = static_cast<size_t>(std::max(1, cuda_best_split_finder_->num_tasks()));
    bytes += slots * (nf + nt * sizeof(int) + 2 * sizeof(uint64_t));
  }
  if (has_categorical_feature_ && cuda_best_split_finder_ != nullptr) {
    const size_t cat_stride = static_cast<size_t>(std::max(0, cuda_best_split_finder_->max_num_categories_in_split()));
    bytes += n_leaves * cat_stride * sizeof(uint32_t);
    bytes += static_cast<size_t>(max_pairs) * batch_cat_bitset_inner_stride_ * sizeof(uint32_t);
  }
  if (config_->tree_growth == std::string("oblivious")) {
    const int target_depth = std::max(1, std::min(config_->max_depth, 12));
    const size_t max_oblivious_leaves = size_t{1} << target_depth;
    const size_t max_level_leaves = size_t{1} << (target_depth - 1);
    const size_t hist_entry_bytes =
        (config_->use_quantized_grad ? (sizeof(int64_t) * 2) : (sizeof(double) * 2)) + sizeof(int32_t);
    const size_t kObliviousMaxChunkBytes = size_t{128} << 20;
    const size_t full_hist_bytes = n_bins * max_level_leaves * hist_entry_bytes;
    bytes += std::min(full_hist_bytes, kObliviousMaxChunkBytes);
    // d_leaf_ids_ (2 B/row) + per-level leaf snapshots / renewal / descriptors / feature bests
    bytes += n_data * sizeof(uint16_t);
    bytes += max_oblivious_leaves * 96 + static_cast<size_t>(std::max(1, num_features_)) *
             static_cast<size_t>(target_depth) * 96;
  }
  return bytes;
}

#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
void CUDASingleGPUTreeLearner::EnqueueSelectiveDeviceReadback(
    const CUDADeviceLevelConfig& cfg, const int splits, cudaStream_t stream) {
  CopyFromCUDADeviceToHostAsync<int>(pinned_device_level_journal_, cuda_device_level_journal_.RawData(),
    static_cast<size_t>(kDeviceLevelJournalHeader) + kDeviceLevelJournalRecord * static_cast<size_t>(splits),
    stream, __FILE__, __LINE__);
  cuda_data_partition_->PrefetchSplitBatchAsync(splits, stream);
  cuda_best_split_finder_->PrefetchLeafBestSplitsAsync(splits + 1, stream);
  if (splits > 0) {
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(pinned_selective_prefix_split_infos_, cfg.split_info_journal,
                                         static_cast<size_t>(splits) * sizeof(CUDASplitInfo),
                                         cudaMemcpyDeviceToHost, stream));
    if (cfg.cat.cat_inner_journal != nullptr && cfg.cat.cat_inner_stride > 0) {
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
          pinned_selective_prefix_cat_inner_, cfg.cat.cat_inner_journal,
          static_cast<size_t>(splits) * static_cast<size_t>(cfg.cat.cat_inner_stride) * sizeof(uint32_t),
          cudaMemcpyDeviceToHost, stream));
    }
  }
}

void CUDASingleGPUTreeLearner::FinishSelectivePrefixAndStartHostLoop(AsyncTrainState* state) {
  cudaStream_t exec_stream = multiclass_exec_stream_;
  TreeStartStreamScope stream_scope(exec_stream);
  if (device_bynode_active_) {
    EndDeviceBynode();
  }
  selective_device_boundary_ = state->sel_continues;
  const int* journal = pinned_device_level_journal_;
  if (journal[2] != 0) {
    Log::Fatal("device_levels: a device level left the gated regime (flags 0x%x)", journal[2]);
  }
  const int levels_applied = journal[0];
  const int total_splits = journal[1];
  CHECK_GE(levels_applied, 0);
  CHECK_LE(levels_applied, state->sel_levels_enqueued);
  CHECK_GE(total_splits, 0);
  CHECK_LE(total_splits, state->sel_max_total_splits);
  if (selective_bodies_ > 0 || state->sel_device_boundary) {
    CHECK_EQ(pinned_device_level_flag_[1], levels_applied);
    CHECK_EQ(pinned_device_level_flag_[2], total_splits);
  }
  std::vector<int>& level_counts = device_level_journal_counts_;
  level_counts.resize(static_cast<size_t>(state->sel_levels_enqueued));
  CHECK(DeviceLevelJournalCounts(journal, total_splits, state->sel_levels_enqueued, level_counts.data()));
  for (int level = levels_applied; level < state->sel_levels_enqueued; ++level) {
    CHECK_EQ(level_counts[level], 0);
  }
  cuda_data_partition_->FinishDeviceLevels(state->sel_levels_enqueued, levels_applied, total_splits);
  cuda_data_partition_->ReadPrefetchedSplitBatch(total_splits, &device_level_batch_info_);

  int num_splits = 0;
  int cursor = 0;
  state->sel_pairs.clear();
  for (int level = 0; level < levels_applied; ++level) {
    const int level_splits = level_counts[level];
    CHECK_GE(level_splits, 1);
    CHECK_LE(cursor + level_splits, total_splits);
    device_level_applied_.clear();
    for (int k = 0; k < level_splits; ++k) {
      const int* record = journal + kDeviceLevelJournalHeader + kDeviceLevelJournalRecord * (cursor + k);
      const int left_leaf = record[0];
      const int right_leaf = cursor + k + 1;
      BynodeKeySplit(left_leaf, right_leaf);
      device_level_applied_.push_back({left_leaf, right_leaf, hybrid_pair_slots_.RawData() + 2 * k,
                                       hybrid_pair_slots_.RawData() + 2 * k + 1});
    }
    state->sel_pairs.clear();
    FinishLevelBookkeeping(device_level_applied_, device_level_batch_info_.data() + 18 * static_cast<size_t>(cursor),
                           &state->sel_pairs, &num_splits);
    cursor += level_splits;
  }
  CHECK_EQ(cursor, total_splits);
  if (!state->sel_leaf_entries_read || state->sel_continues) {
    cuda_best_split_finder_->ReadPrefetchedLeafBestSplits(total_splits + 1, &host_leaf_best_splits_);
  }

  // Rebuild selective records from the device journal (mirror of TrainSelectiveDevicePrefix)
  const CUDASplitInfo* raw_infos = static_cast<const CUDASplitInfo*>(pinned_selective_prefix_split_infos_);
  const int cat_inner_stride = has_categorical_feature_ ? cuda_best_split_finder_->max_num_categories_in_split() : 0;
  cursor = 0;
  int leaves = 1;
  for (int level = 0; level < levels_applied; ++level) {
    const int level_splits = level_counts[level];
    for (int k = 0; k < level_splits; ++k) {
      const int s = cursor + k;
      const int left = journal[kDeviceLevelJournalHeader + kDeviceLevelJournalRecord * s];
      const int right = leaves + k;
      const int* batch = device_level_batch_info_.data() + 18 * static_cast<size_t>(s);
      CHECK_EQ(batch[0], left);
      CHECK_EQ(batch[3], right);
      CHECK_LT(left, leaves);
      CHECK_LT(right, config_->num_leaves);
      CHECK(sel_leaf_live_[left]);
      CHECK_EQ(batch[2], state->sel_window_start[left]);
      CHECK_EQ(batch[1] + batch[4], state->sel_window_num[left]);
      CHECK_EQ(batch[5], batch[2] + batch[1]);
      const int new_id = static_cast<int>(sel_applied_.size());
      const int parent = sel_leaf_parent_[left];
      const CUDASplitInfo& raw = raw_infos[s];
      CHECK(raw.is_valid);
      CHECK_EQ(raw.inner_feature_index, journal[kDeviceLevelJournalHeader + kDeviceLevelJournalRecord * s + 1]);
      sel_applied_.emplace_back();
      SelectiveApplied& node = sel_applied_.back();
      node.parent = parent;
      node.left_leaf = left;
      node.right_leaf = right;
      node.kid_left = -1;
      node.kid_right = -1;
      node.dead = false;
      node.selected = true;
      node.data_start = state->sel_window_start[left];
      node.num_data = state->sel_window_num[left];
      node.info = raw;
      node.gain = node.info.gain;
      if (raw.num_cat_threshold > 0) {
        CHECK_GT(cat_inner_stride, 0);
        CHECK_LE(raw.num_cat_threshold, cat_inner_stride);
        CHECK(pinned_selective_prefix_cat_inner_ != nullptr);
        const uint32_t* cat_src = static_cast<const uint32_t*>(pinned_selective_prefix_cat_inner_) +
                                  static_cast<size_t>(s) * static_cast<size_t>(cat_inner_stride);
        node.cat_inner.assign(cat_src, cat_src + raw.num_cat_threshold);
      }
      if (parent >= 0) {
        SelectiveApplied& p = sel_applied_[parent];
        if (p.left_leaf == left) {
          p.kid_left = new_id;
        } else {
          CHECK_EQ(p.right_leaf, left);
          p.kid_right = new_id;
        }
      }
      sel_leaf_parent_[left] = new_id;
      sel_leaf_parent_[right] = new_id;
      sel_leaf_live_[right] = 1;
      sel_leaf_depth_[right] = sel_leaf_depth_[left] + 1;
      ++sel_leaf_depth_[left];
      state->sel_window_start[left] = batch[2];
      state->sel_window_num[left] = batch[1];
      state->sel_window_start[right] = batch[5];
      state->sel_window_num[right] = batch[4];
    }
    cursor += level_splits;
    leaves += level_splits;
  }
  CHECK_EQ(cursor, num_splits);
  sel_num_allocated_ = leaves;
  sel_num_splits_ = num_splits;
  sel_stat_applied_ += num_splits;
  sel_stat_levels_ += levels_applied;
  if (levels_applied == 0) {
    state->sel_pairs.assign(1, state->sel_root_pair);
  }
  if (FalcataDebug().diag) {
    // TrainSelectiveDevicePrefix's hand-off line, so a concurrent multiclass round reports each selective tree as the
    // serial rounds do (test_cuda_selective_device_prefix.cpp counts these lines)
    int frontier = 0;
    for (const HybridPendingPair& pair : state->sel_pairs) {
      frontier += host_leaf_best_splits_[pair.smaller].is_valid ? 1 : 0;
      frontier += pair.larger >= 0 && host_leaf_best_splits_[pair.larger].is_valid ? 1 : 0;
    }
    fprintf(stderr, "[hybrid-diag] device_tree: selective hand-off at level %d (%s) splits=%d leaves=%d frontier=%d "
            "unrolled=%d bodies=%d graph_hits=%d graph_misses=%d\n", levels_applied,
            selective_binding_ ? "binding" : "complete", num_splits, leaves, frontier, state->sel_unrolled_levels,
            selective_bodies_, device_level_graph_hits_, device_level_graph_misses_);
  }
  growth_route_ = GrowthRoute::kSelectiveDevice;

  // First host selective iteration (from the readback already in host_leaf_best_splits_)
  std::vector<int> child_leaves;
  child_leaves.reserve(2 * state->sel_pairs.size());
  for (const HybridPendingPair& pair : state->sel_pairs) {
    child_leaves.push_back(pair.smaller);
    if (pair.larger >= 0) {
      child_leaves.push_back(pair.larger);
    }
  }
  SelectiveDiscoverFrontier(child_leaves);
  if (RunSelectiveLevel() == 0) {
    state->phase = AsyncTrainState::Phase::kSelectiveReadyFinalize;
    return;
  }
  ApplyLevelBatchedSelective(&state->sel_applied);
  cuda_data_partition_->PrefetchSplitBatchAsync(static_cast<int>(state->sel_applied.size()), exec_stream);
  CUDASUCCESS_OR_FATAL(cudaEventRecord(multiclass_done_event_, exec_stream));
  state->phase = AsyncTrainState::Phase::kSelectiveHostApply;
}
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED

bool CUDASingleGPUTreeLearner::SlotWillUseLegacyStream0() const {
  if (config_->tree_growth == std::string("oblivious")) {
    return false;
  }
  if (config_->use_quantized_grad && effective_quant_train_renew_leaf_ && vec_full_targets_ <= 1) {
    return true;
  }
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  const bool nonquant_selective_async =
      !config_->use_quantized_grad && UseSelectiveGrowth() && vec_num_targets_ <= 1 &&
      cuda_histogram_constructor_ != nullptr && cuda_best_split_finder_ != nullptr &&
      cuda_histogram_constructor_->SupportsBatchedLevel() &&
      cuda_best_split_finder_->SupportsBatchedLevel();
  const bool candidate_async =
      train_data_->num_features() > 0 && HybridGrowthUsable() &&
      (DeviceTreeRequested() || UseSelectiveGrowth() || nonquant_selective_async) &&
      (config_->use_quantized_grad || NonquantDeviceTreeShape() || nonquant_selective_async);
  return !candidate_async;
#else
  return true;
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
}

void CUDASingleGPUTreeLearner::StartTrainAsync(const score_t* gradients, const score_t* hessians,
                                               const bool is_first_tree, double* retained_leaf_buf,
                                               const size_t retained_leaf_size, AsyncTrainState* state) {
  CHECK(multiclass_stream_active_);
  *state = AsyncTrainState{};
  state->is_first_tree = is_first_tree;

  // Oblivious trees execute strictly on multiclass_exec_stream_ via CUDAObliviousTreeTrainer::Train
  // and PartitionFromLeafMap, so run them directly on the slot's non-blocking stream without ever
  // dropping to legacy stream 0 (which would implicitly serialize all other concurrent GPU slots).
  if (config_->tree_growth == std::string("oblivious")) {
    cudaStream_t exec_stream = multiclass_exec_stream_;
    TreeStartStreamScope stream_scope(exec_stream);
    gradients_ = gradients;
    hessians_ = hessians;
    seq_eval_deferred_leaf_map_ = false;
    seq_eval_deferred_num_leaves_ = 0;
    oblivious_partition_deferred_ = false;
    oblivious_partition_num_leaves_ = 0;
    const bool honest_for_this_tree = PrepareHonestSplitCUDA(exec_stream);
    state->honest_for_this_tree = honest_for_this_tree;
    if (tree_in_progress_) {
      AbortedTreeReset();
    }
    tree_in_progress_ = true;
    BeforeTrain();
    col_sampler_.BeginTree(tree_count_++);
    const bool track_branch_features = !(config_->interaction_constraints_vector.empty()) || config_->linear_tree;
    const size_t tree_pool_bytes = CUDATree::PooledDeviceBufferSize(config_->num_leaves);
    if (cuda_tree_pool_buffer_.Size() < tree_pool_bytes) {
      cuda_tree_pool_buffer_.ResizeDiscard(tree_pool_bytes);
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(cuda_tree_pool_buffer_.RawData(), 0, tree_pool_bytes, exec_stream));
    }
    const int host_reserve_leaves = std::max(1, config_->num_leaves);
    CUDATreeLeafArena* leaf_arena = (retained_leaf_buf == nullptr) ? &cuda_tree_leaf_arena_ : nullptr;
    state->tree.reset(new CUDATree(config_->num_leaves, track_branch_features,
      config_->linear_tree, gpu_device_id_, has_categorical_feature_,
      cuda_tree_pool_buffer_.RawData(), std::max(1, vec_num_targets_), &cuda_tree_cat_arena_,
      multiclass_tree_stream_, leaf_arena, host_reserve_leaves,
      /*defer_root_init=*/false, exec_stream));
    if (retained_leaf_buf != nullptr && retained_leaf_size > 0) {
      state->tree->AdoptPreparedRetainedLeafValues(retained_leaf_buf, retained_leaf_size);
    } else if (retained_leaf_buf != nullptr) {
      DeallocateCUDAMemory<double>(&retained_leaf_buf, __FILE__, __LINE__);
    }
    if (!root_sums_deferred_) {
      state->tree->SetLeafOutput(0, CUDALeafSplits::CalculateSplittedLeafOutput<true, false>(
        leaf_sum_gradients_[smaller_leaf_index_], leaf_sum_hessians_[smaller_leaf_index_],
        config_->lambda_l1, config_->lambda_l2, config_->path_smooth, config_->max_delta_step,
        static_cast<data_size_t>(num_data_), 0.0));
      state->tree->SyncLeafOutputFromHostToCUDA(exec_stream);
    }
    if (cuda_oblivious_trainer_ == nullptr) {
      cuda_oblivious_trainer_.reset(new CUDAObliviousTreeTrainer());
    }
    const CUDAColumnData* col_data = cuda_data_partition_->cuda_column_data();
    if (col_data == nullptr) {
      col_data = train_data_->cuda_column_data();
    }
    const data_size_t* used_idx =
        cuda_data_partition_->use_bagging() ? cuda_data_partition_->cuda_data_indices() : nullptr;
    const data_size_t num_used = cuda_data_partition_->root_num_data();
    ObliviousQuantizedGradInput quant_input;
    const ObliviousQuantizedGradInput* quant_ptr = nullptr;
    if (config_->use_quantized_grad && cuda_gradient_discretizer_ != nullptr) {
      quant_input.packed_gh = reinterpret_cast<const uint32_t*>(
          cuda_gradient_discretizer_->discretized_gradients_and_hessians());
      quant_input.grad_scale_ptr = cuda_gradient_discretizer_->grad_scale_ptr();
      quant_input.hess_scale_ptr = cuda_gradient_discretizer_->hess_scale_ptr();
      quant_input.num_grad_quant_bins = effective_quant_bins_;
      quant_input.hessian_ridge_quanta = oblivious_hessian_ridge_quanta_;
      quant_input.renew_leaf = effective_quant_train_renew_leaf_ && !honest_for_this_tree;
      quant_ptr = &quant_input;
    }
    const uint64_t tree_cnt = cuda_oblivious_tree_counter_++;
    if (cuda_oblivious_trainer_->LaunchWholeDeviceAsync(
            train_data_, col_data, config_, &col_sampler_,
            gradients_, hessians_, /*is_constant_hessian=*/(hessians_ == nullptr),
            used_idx, num_used, tree_cnt,
            cuda_data_partition_->mutable_cuda_data_index_to_leaf_index(), exec_stream, quant_ptr,
            &state->oblivious_state)) {
      CUDASUCCESS_OR_FATAL(cudaEventRecord(multiclass_done_event_, exec_stream));
      state->phase = AsyncTrainState::Phase::kWholeDeviceOblivious;
      return;
    }
    cuda_oblivious_trainer_->Train(
        train_data_, col_data, config_, &col_sampler_,
        gradients_, hessians_, /*is_constant_hessian=*/(hessians_ == nullptr),
        used_idx, num_used, tree_cnt,
        state->tree.get(), cuda_data_partition_->mutable_cuda_data_index_to_leaf_index(), exec_stream, quant_ptr,
        /*allow_whole_device=*/false);
    if (honest_for_this_tree) {
      const bool det_order =
          (config_->deterministic || FalcataPlan::Get().nonquant_deterministic) &&
          state->tree->num_leaves() <= (1 << 16);
      cuda_data_partition_->PartitionFromLeafMap(
          state->tree->num_leaves(), exec_stream, &leaf_num_data_, &leaf_data_start_,
          /*keep_row_order=*/det_order);
      oblivious_partition_deferred_ = false;
      ApplyHonestReestimateCUDA(state->tree.get(), exec_stream);
    } else {
      oblivious_partition_deferred_ = true;
      oblivious_partition_num_leaves_ = state->tree->num_leaves();
    }
    whole_host_leaf_cache_stale_ = false;
    last_tree_num_leaves_ = state->tree->num_leaves();
    tree_in_progress_ = false;
    state->phase = AsyncTrainState::Phase::kDoneSync;
    return;
  }

  // Fast check before BeforeTrain: if neither whole-device-tree nor selective (quantized or
  // non-quantized host-driven async) can apply, delegate cleanly to synchronous Train() on this
  // slot with multiclass stream routing temporarily disabled so legacy stream-0 kernels inside
  // Train() never race against multiclass_exec_stream_.
  const bool candidate_async =
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
    !SlotWillUseLegacyStream0();
#else
    false;
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
  if (!candidate_async) {
    if (retained_leaf_buf != nullptr) {
      DeallocateCUDAMemory<double>(&retained_leaf_buf, __FILE__, __LINE__);
    }
    DisableMulticlassStream();
    struct RestoreMulticlassStreamGuard {
      CUDASingleGPUTreeLearner* self;
      ~RestoreMulticlassStreamGuard() noexcept {
        try {
          self->EnableMulticlassStream();
        } catch (...) {
          // Never throw during stack unwinding.
        }
      }
    } restore_guard{this};
    Tree* t = Train(gradients, hessians, is_first_tree);
    SynchronizeCUDAStream(nullptr, __FILE__, __LINE__);
    state->tree.reset(static_cast<CUDATree*>(t));
    state->phase = AsyncTrainState::Phase::kDoneSync;
    return;
  }

  cudaStream_t exec_stream = multiclass_exec_stream_;
  TreeStartStreamScope stream_scope(exec_stream);

  if (nccl_communicator_ == nullptr && fp_merge_state_ == nullptr &&
      !multigpu_ensemble_shard_ && construct_saturation_floor_ > 0 &&
      FalcataPlan::Get().batch_construct_saturation_floor != construct_saturation_floor_) {
    FalcataPlan::Mutable().batch_construct_saturation_floor = construct_saturation_floor_;
  }
  MaybeInitColMajorFill();
  gradients_ = gradients;
  hessians_ = hessians;
  seq_eval_deferred_leaf_map_ = false;
  seq_eval_deferred_num_leaves_ = 0;
  // Snapshot entry counters BEFORE PrepareHonestSplitCUDA increments cuda_honest_tree_counter_.
  state->saved_counters = tree_counters();
  state->saved_gradients = gradients;
  state->saved_hessians = hessians;
  state->saved_quant_ef_slot = next_quant_ef_slot_;
  state->honest_for_this_tree = PrepareHonestSplitCUDA(exec_stream);
  seq_eval_score_active_ = SeqEvalScoreUsable();
  state->seq_eval_score_active = seq_eval_score_active_;
  LogSeqEvalScoreDiagOnce();
  state->leaf_map_zero_dead = LeafMapZeroDead() || seq_eval_score_active_;
  cuda_data_partition_->SetLeafMapZeroDead(state->leaf_map_zero_dead);
  if (tree_in_progress_) {
    AbortedTreeReset();
  }
  tree_in_progress_ = true;
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  if (device_bynode_active_) {
    EndDeviceBynode();
  }
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
  BeforeTrain();
  if (col_sampler_.need_reset_bytree()) {
    state->saved_has_tree_sample = true;
    state->saved_tree_sample = col_sampler_.used_feature_indices();
  }
  col_sampler_.BeginTree(tree_count_++);
  if (TracksNodeKeys()) {
    if (bynode_node_key_.size() < static_cast<size_t>(config_->num_leaves) + 2) {
      bynode_node_key_.resize(static_cast<size_t>(config_->num_leaves) + 2, 0);
    }
    bynode_node_key_[0] = col_sampler_.level_sampling() ? col_sampler_.node_key(0) :
      ColSampler::MixKey(bynode_tree_count_ ^ 0x3C6EF372FE94F82BULL);
    ++bynode_tree_count_;
  }
  hybrid_map_final_written_ = false;
  hybrid_map_early_written_ = false;
  hybrid_map_early_num_leaves_ = 0;
  hybrid_map_early_pending_ = false;
  prefetched_tree_num_leaves_ = 0;
  prefetched_tree_counts_ = false;
  prefix_completes_tree_ = false;
  prefix_final_leaves_before_ = -1;
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  device_tree_completed_ = false;
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
  growth_route_ = GrowthRoute::kClassic;
  device_levels_refusal_ = DeviceTreeReason::kNone;

  const bool track_branch_features = !(config_->interaction_constraints_vector.empty()) || config_->linear_tree;
  const size_t tree_pool_bytes = CUDATree::PooledDeviceBufferSize(config_->num_leaves);
  if (cuda_tree_pool_buffer_.Size() < tree_pool_bytes) {
    cuda_tree_pool_buffer_.ResizeDiscard(tree_pool_bytes);
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(cuda_tree_pool_buffer_.RawData(), 0, tree_pool_bytes, exec_stream));
  }
  const int host_reserve_leaves = std::max(1, config_->num_leaves);
  CUDATreeLeafArena* leaf_arena = (retained_leaf_buf == nullptr) ? &cuda_tree_leaf_arena_ : nullptr;
  state->tree.reset(new CUDATree(config_->num_leaves, track_branch_features,
    config_->linear_tree, gpu_device_id_, has_categorical_feature_,
    cuda_tree_pool_buffer_.RawData(), std::max(1, vec_num_targets_), &cuda_tree_cat_arena_,
    multiclass_tree_stream_, leaf_arena, host_reserve_leaves,
    /*defer_root_init=*/false, exec_stream));
  if (retained_leaf_buf != nullptr && retained_leaf_size > 0) {
    state->tree->AdoptPreparedRetainedLeafValues(retained_leaf_buf, retained_leaf_size);
  } else if (retained_leaf_buf != nullptr) {
    DeallocateCUDAMemory<double>(&retained_leaf_buf, __FILE__, __LINE__);
  }
  if (!root_sums_deferred_) {
    state->tree->SetLeafOutput(0, CUDALeafSplits::CalculateSplittedLeafOutput<true, false>(
      leaf_sum_gradients_[smaller_leaf_index_], leaf_sum_hessians_[smaller_leaf_index_],
      config_->lambda_l1, config_->lambda_l2, config_->path_smooth, config_->max_delta_step,
      static_cast<data_size_t>(num_data_), 0.0));
    state->tree->SyncLeafOutputFromHostToCUDA(exec_stream);
  }

#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  CUDATree* tree = state->tree.get();
  const size_t max_slots = static_cast<size_t>(config_->num_leaves) + 2;
  if (hybrid_pair_slots_.Size() < max_slots) {
    hybrid_pair_slots_.Resize(max_slots);
  }
  const bool use_batched_level_kernels =
    cuda_histogram_constructor_->SupportsBatchedLevel() &&
    cuda_best_split_finder_->SupportsBatchedLevel();

  // ---- Path A: Whole Device Tree (covtype_deep_fixed, covtype_deep_stoch, covtype_shallow_nonquant_det, etc.) ----
  if (!UseSelectiveGrowth()) {
    PlanDeviceTreeChunks(tree);
    bool whole_device_tree = false;
    int device_levels = 0;
    if (!(UseOneSyncPrefix() && !NonquantDeviceTreeUsable())) {
      device_levels = DeviceLevelsToRun(use_batched_level_kernels, /*batched_level_apply=*/true);
      if (device_levels > 0 && !device_levels_ready_ && !SetupDeviceLevels(device_levels, /*record_tree=*/true)) {
        device_levels_disabled_ = true;
      }
      whole_device_tree = DeviceTreeRequested() && device_levels > 0 && device_levels_ready_;
    }
    if (whole_device_tree) {
      if (!cuda_histogram_constructor_->DeviceLevelGraphCapturable()) {
        cuda_histogram_constructor_->EnsureNibbleView();
      }
      if (select_features_by_node_) {
        BeginDeviceBynode();
      }
      EnqueueRootLevelSearchOneSync(/*reuse_fused_root=*/true);

      cudaStream_t find_stream = cuda_best_split_finder_->find_stream();
      cuda_data_partition_->BuildDeviceLevelFeatureSource(&host_device_level_feature_source_);
      CopyFromHostToCUDADeviceAsync<CUDAHybridGraphFeatureSource>(
        cuda_device_level_feature_source_.RawData(), host_device_level_feature_source_.data(),
        host_device_level_feature_source_.size(), find_stream, __FILE__, __LINE__);
      CUDADeviceLevelState* dls = cuda_device_level_state_.RawData();
      CUDADeviceLevelConfig& cfg = host_device_level_config_;
      std::memset(&cfg, 0, sizeof(cfg));
      cfg.state = dls;
      cfg.leaf_best_split_info = cuda_best_split_finder_->leaf_best_split_info_ptr(0);
      cfg.root_struct = cuda_smaller_leaf_splits_->GetCUDAStruct();
      cfg.tree_leaf_value = config_->use_quantized_grad ? tree->cuda_leaf_value_ref() : nullptr;
      cfg.leaf_num_data = cuda_data_partition_->cuda_leaf_num_data();
      cfg.leaf_data_start = cuda_data_partition_->cuda_leaf_data_start();
      cfg.tree_batch_splits = tree->hybrid_graph_batch_splits();
      cfg.apply_descs = cuda_data_partition_->device_level_apply_descs();
      cfg.pair_descs = cuda_hybrid_pair_descs_.RawData();
      cfg.pair_slots = hybrid_pair_slots_.RawData();
      cfg.feature_meta = cuda_device_level_feature_meta_.RawDataReadOnly();
      cfg.feature_source = cuda_device_level_feature_source_.RawDataReadOnly();
      CHECK_GT(cuda_device_level_real_thresholds_.Size(), size_t{0});
      cfg.real_thresholds = cuda_device_level_real_thresholds_.RawDataReadOnly();
      cfg.journal = cuda_device_level_journal_.RawData();
      cfg.max_depth = GrowthMaxDepth();
      cfg.num_leaves_budget = config_->num_leaves;
      cfg.whole_tree = 1;
      cfg.construct_block_start = cuda_device_level_block_start_.RawData();
      if ((1 << (device_levels - 1)) > kDeviceTreeSharedSplits) {
        CHECK_GE(cuda_device_level_select_leaves_.Size(), static_cast<size_t>(1) << (device_levels - 1));
        cfg.select_leaves = cuda_device_level_select_leaves_.RawData();
        cfg.select_gains = cuda_device_level_select_gains_.RawData();
        cfg.select_split_bits = cuda_device_level_select_bits_.RawData();
        cfg.select_gaps = cuda_device_level_select_gaps_.RawData();
        cfg.select_capacity = 1 << (device_levels - 1);
      }
      cfg.num_chunks = DeviceTreeChunks(device_level_max_pairs_);
      if (cfg.num_chunks > 1) {
        CHECK_GE(cuda_device_level_chunk_states_.Size(), static_cast<size_t>(cfg.num_chunks));
        cfg.chunk_states = cuda_device_level_chunk_states_.RawData();
        cfg.chunk_pairs = device_tree_chunk_pairs_;
      }
      const bool cat_tree = has_categorical_feature_;
      if (cat_tree) {
        CHECK_EQ(device_tree_cat_gate_, 1);
        size_t record_splits = 0, level_splits = 0;
        DeviceTreeCatWorstCase(&record_splits, &level_splits);
        tree->ReserveCategoricalRecord(record_splits * batch_cat_bitset_stride_,
                                       record_splits * batch_cat_bitset_inner_stride_);
        cfg.cat.infos = cuda_batch_cat_infos_.RawData();
        cfg.cat.inner_features = cuda_batch_cat_feats_.RawData();
        cfg.cat.split_index = cuda_device_tree_cat_split_index_.RawData();
        cfg.cat.bitset_slab = cuda_batch_cat_bitset_.RawData();
        cfg.cat.bitset_inner_slab = cuda_batch_cat_bitset_inner_.RawData();
        cfg.cat.lens = cuda_batch_cat_lens_.RawData();
        cfg.cat.bitset_stride = static_cast<int>(batch_cat_bitset_stride_);
        cfg.cat.bitset_inner_stride = static_cast<int>(batch_cat_bitset_inner_stride_);
        cfg.cat.bin_to_value = cuda_categorical_bin_to_value_.RawDataReadOnly();
        cfg.cat.bin_offsets = cuda_categorical_bin_offsets_.RawDataReadOnly();
      }
      const int max_total_splits = std::min((1 << device_levels) - 1, config_->num_leaves - 1);
      const bool lean_end = FalcataPlan::Get().device_tree_lean_end && device_levels >= 2;
      bool skip_host_cache = config_->boosting == "gbdt" &&
        (lean_end || (config_->objective == "regression" && share_state_->is_constant_hessian)) &&
        boosting_on_cuda_ && (lean_end || train_data_->metadata().weights() == nullptr) &&
        config_->use_quantized_grad && vec_num_targets_ <= 1 &&
        nccl_communicator_ == nullptr && fp_merge_state_ == nullptr && !forest_slot_ &&
        config_->data_sample_strategy == "bagging" && !config_->bagging_by_query &&
        (lean_end ||
         (config_->bagging_freq == 0 && config_->bagging_fraction == 1.0 && config_->pos_bagging_fraction == 1.0 &&
          config_->neg_bagging_fraction == 1.0 && !cuda_data_partition_->use_bagging())) &&
        !effective_quant_train_renew_leaf_ && !config_->linear_tree &&
        (!select_features_by_node_ || device_bynode_active_) &&
        config_->interaction_constraints_vector.empty() && config_->monotone_constraints.empty() &&
        !use_monotone_constraints_ && config_->monotone_penalty == 0.0 && config_->feature_contri.empty() &&
        config_->cegb_penalty_split == 0.0 && config_->cegb_penalty_feature_lazy.empty() &&
        config_->cegb_penalty_feature_coupled.empty() && config_->forcedsplits_filename.empty() &&
        (forced_split_json_ == nullptr || forced_split_json_->is_null()) &&
        !FalcataDebug().debug && !FalcataDebug().dump;
#ifdef DEBUG
      skip_host_cache = false;
#endif  // DEBUG
      const bool all_rows_root = cuda_data_partition_->root_num_data() == num_data_;
      const bool inline_all_map = skip_host_cache && (all_rows_root || lean_end) &&
        cuda_data_partition_->cuda_data_index_to_leaf_index() != nullptr;
      cfg.gap_block_dim = CUDADataPartition::DeviceLevelGapBlockDim();
      cfg.min_data_in_leaf = static_cast<data_size_t>(config_->min_data_in_leaf);
      cfg.min_sum_hessian_in_leaf = config_->min_sum_hessian_in_leaf;
      cfg.skip_unsplittable = (FalcataPlan::Get().skip_unsplittable && config_->forcedsplits_filename.empty() &&
        (forced_split_json_ == nullptr || forced_split_json_->is_null())) ? 1 : 0;
      cfg.num_grad_quant_bins = cuda_histogram_constructor_->DeviceLevelNumGradQuantBins();
      cfg.construct_min_grid_dim_y = cuda_histogram_constructor_->DeviceLevelConstructMinGridDimY();
      cfg.construct_min_rows_per_thread = CUDAHistogramConstructor::BatchConstructMinRowsPerThread();
      cfg.construct_saturation_floor = CUDAHistogramConstructor::BatchConstructSaturationFloor();
      cuda_histogram_constructor_->DeviceLevelConstructShape(&cfg.shape);
      cfg.level_row_blocks = config_->use_quantized_grad && (cfg.shape.pair_mode == 0 ?
        FalcataPlan::Get().dense_level_row_blocks : FalcataPlan::Get().level_row_blocks) ? 1 : 0;
      cuda_histogram_constructor_->FillDeviceTreeGraphParams(&cfg.tree_params, cfg.shape);
      cuda_best_split_finder_->FillDeviceTreeGraphParams(&cfg.tree_params);
      CopyFromHostToCUDADeviceAsync<CUDADeviceLevelConfig>(cuda_device_level_config_.RawData(), &cfg, 1, find_stream,
                                                           __FILE__, __LINE__);
      size_t end_slab_bytes = 0;
      size_t end_counts_offset = 0;
      bool prefetch_tree_end = false;
      const FalcataPlan& end_plan = FalcataPlan::Get();
      if (end_plan.final_readback_first && end_plan.readback_kernel && AsyncTreeStart() &&
          nccl_communicator_ == nullptr && vec_num_targets_ <= 1 && !config_->linear_tree &&
          !(config_->use_quantized_grad && effective_quant_train_renew_leaf_)) {
        end_slab_bytes = CUDATree::PooledDeviceBufferSize(config_->num_leaves);
        end_counts_offset = (end_slab_bytes + 255) / 256 * 256;
        const size_t max_count_bytes = static_cast<size_t>(config_->num_leaves) * sizeof(data_size_t);
        if (cuda_tree_pool_buffer_.Size() >= end_slab_bytes &&
            tree->cuda_threshold() == reinterpret_cast<const double*>(cuda_tree_pool_buffer_.RawDataReadOnly())) {
          prefetch_tree_end = EnsureReadbackStaging(end_counts_offset + max_count_bytes);
        }
      }
      const bool final_map_only = inline_all_map && all_rows_root && prefetch_tree_end && end_plan.final_map_only &&
        end_plan.skip_empty_tail;
      const bool skip_final_leaf_map = state->seq_eval_score_active;
      bool launched = false;
      if (FalcataPlan::Get().device_level_graph && !ForestSlotShared() && !device_level_graph_disabled_) {
        launched = LaunchDeviceLevelGraph(tree, cfg, device_levels, inline_all_map, final_map_only,
                                          /*body=*/false, skip_final_leaf_map);
      }
      if (!launched) {
        EnqueueDeviceLevels(tree, cfg, device_levels, inline_all_map, final_map_only,
                            /*body=*/false, skip_final_leaf_map);
      }
      if (device_bynode_active_) {
        EndDeviceBynode();
      }
      bool active_prefix_readback = false;
      if (prefetch_tree_end) {
        if (inline_all_map) {
          active_prefix_readback = tree->LaunchActiveSlabReadback(readback_staging_device_, readback_staging_bytes_,
            cuda_data_partition_->cuda_leaf_num_data(), cuda_device_level_journal_.RawDataReadOnly(),
            max_total_splits, find_stream);
        }
        if (!active_prefix_readback) {
          CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(readback_staging_, tree->cuda_threshold(), end_slab_bytes,
                                               cudaMemcpyDeviceToHost, find_stream));
          CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(static_cast<uint8_t*>(readback_staging_) + end_counts_offset,
            cuda_data_partition_->cuda_leaf_num_data(), static_cast<size_t>(config_->num_leaves) * sizeof(data_size_t),
            cudaMemcpyDeviceToHost, find_stream));
        }
      }
      CopyFromCUDADeviceToHostAsync<int>(pinned_device_level_journal_, cuda_device_level_journal_.RawData(),
        static_cast<size_t>(kDeviceLevelJournalHeader) + kDeviceLevelJournalRecord * static_cast<size_t>(max_total_splits),
        find_stream, __FILE__, __LINE__);
      if (!skip_host_cache) {
        cuda_data_partition_->PrefetchSplitBatchAsync(max_total_splits, find_stream);
      }
      CUDASUCCESS_OR_FATAL(cudaEventRecord(multiclass_done_event_, find_stream));

      state->phase = AsyncTrainState::Phase::kWholeDeviceTree;
      state->num_levels = device_levels;
      state->skip_host_cache = skip_host_cache;
      state->inline_all_map = inline_all_map;
      state->final_map_only = final_map_only;
      state->skip_final_leaf_map = skip_final_leaf_map;
      state->prefetch_tree_end = prefetch_tree_end;
      state->active_prefix_readback = active_prefix_readback;
      state->cat_tree = cat_tree;
      state->end_counts_offset = end_counts_offset;
      state->max_total_splits = max_total_splits;
      state->graph_launched = launched;
      return;
    }

    // Fallback when whole_device_tree setup declined after BeforeTrain: run synchronously on exec_stream
    EnsureRootSumsReadBack(tree);
    const int num_splits_done = TrainLevelWisePrefix(tree);
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(multiclass_tree_stream_));
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(exec_stream));
    cuda_histogram_constructor_->ReleaseTreeStartUploads();
    tree_start_uploads_.Release();
    tree_meta_batch_.Release();
    if (state->seq_eval_score_active) {
      seq_eval_deferred_leaf_map_ = true;
      seq_eval_deferred_num_leaves_ = tree->num_leaves();
    } else if (num_splits_done > 0) {
      if (hybrid_map_final_written_) {
        if (!hybrid_map_early_written_ || tree->num_leaves() != hybrid_map_early_num_leaves_) {
          cuda_data_partition_->MaterializeHybridLeafMapSubset(hybrid_map_residual_leaves_);
        }
      } else {
        cuda_data_partition_->MaterializeHybridLeafMap(tree->num_leaves());
      }
    } else if (state->leaf_map_zero_dead) {
      cuda_data_partition_->MaterializeHybridLeafMap(tree->num_leaves());
    }
    const size_t slab_bytes = CUDATree::PooledDeviceBufferSize(config_->num_leaves);
    if (EnsureReadbackStaging(slab_bytes)) {
      tree->ToHost(readback_staging_, readback_staging_device_, readback_staging_bytes_, {}, false, exec_stream);
    } else {
      tree->ToHost(nullptr, nullptr, 0, {}, false, exec_stream);
    }
    if (tree->num_leaves() > 0) {
      std::vector<data_size_t> leaf_num_data(static_cast<size_t>(tree->num_leaves()));
      CopyFromCUDADeviceToHostAsync<data_size_t>(leaf_num_data.data(), cuda_data_partition_->cuda_leaf_num_data(),
                                                 leaf_num_data.size(), exec_stream, __FILE__, __LINE__);
      CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(exec_stream));
      const data_size_t root_count = cuda_data_partition_->root_num_data();
      if (tree->num_leaves() > 1 && root_count > 0) {
        for (int l = 0; l < tree->num_leaves(); ++l) {
          if (leaf_num_data[static_cast<size_t>(l)] == 0) {
            state->tree.reset(static_cast<CUDATree*>(RetryAsyncTreeClassic(state, /*needs_to_host=*/false)));
            state->phase = AsyncTrainState::Phase::kDoneSync;
            return;
          }
        }
      }
      tree->SyncNodeCountsFromPartition(leaf_num_data);
    }
    int num_dirty = tree->num_leaves();
    if (prefix_completes_tree_ && prefix_final_leaves_before_ > 0 && FalcataPlan::Get().dirty_final_slots) {
      num_dirty = std::min(num_dirty, prefix_final_leaves_before_);
    }
    cuda_histogram_constructor_->SetNumDirtyLeaves(num_dirty);
    cuda_histogram_constructor_->ReleaseUnusedFullView();
    if (config_->min_gain_to_split != 0.0) {
      tree->AddSplitGainOffset(config_->min_gain_to_split);
    }
    if (config_->post_prune_gamma > 0.0) {
      ApplyPostPruneCUDA(tree, exec_stream, /*force_merge_windows=*/false);
    }
    if (state->honest_for_this_tree) {
      ApplyHonestReestimateCUDA(tree, exec_stream);
    }
    tree_in_progress_ = false;
    state->phase = AsyncTrainState::Phase::kDoneSync;
    return;
  }

  // ---- Path B: Selective Device Tree (quantized) OR Non-Quantized / Categorical / Bynode Async Selective ----
  if (use_batched_level_kernels && UseSelectiveGrowth() && vec_num_targets_ <= 1) {
    bool selective_ok = false;
    int levels = 0;
    if (SelectiveDeviceTree() && !UseOneSyncPrefix()) {
      PlanDeviceTreeChunks(tree);
      levels = DeviceLevelsToRun(/*batched_level_kernels=*/true, /*batched_level_apply=*/true);
      selective_ok = levels > 0;
      if (selective_ok && !device_levels_ready_ && !SetupDeviceLevels(SelectiveCapacityLevels(), /*record_tree=*/false)) {
        device_levels_disabled_ = true;
        selective_ok = false;
      }
      if (selective_ok) {
        const int max_splits = config_->num_leaves - 1;
        if (cuda_selective_prefix_split_infos_.Size() < static_cast<size_t>(max_splits)) {
          cuda_selective_prefix_split_infos_.ResizeDiscard(static_cast<size_t>(max_splits));
          CUDASUCCESS_OR_FATAL(cudaMemsetAsync(cuda_selective_prefix_split_infos_.RawData(), 0,
                                               static_cast<size_t>(max_splits) * sizeof(CUDASplitInfo),
                                               exec_stream));
        }
        if (pinned_selective_prefix_split_infos_count_ < static_cast<size_t>(max_splits)) {
          if (pinned_selective_prefix_split_infos_ != nullptr) {
            CUDASUCCESS_OR_FATAL(FreePinnedHost(pinned_selective_prefix_split_infos_));
            pinned_selective_prefix_split_infos_ = nullptr;
          }
          CUDASUCCESS_OR_FATAL(AllocatePinnedHost(&pinned_selective_prefix_split_infos_,
                                             static_cast<size_t>(max_splits) * sizeof(CUDASplitInfo),
                                             cudaHostAllocDefault));
          pinned_selective_prefix_split_infos_count_ = static_cast<size_t>(max_splits);
        }
        const int cat_inner_stride = has_categorical_feature_ ? cuda_best_split_finder_->max_num_categories_in_split() : 0;
        if (cat_inner_stride > 0) {
          const size_t need_cat = static_cast<size_t>(max_splits) * static_cast<size_t>(cat_inner_stride);
          if (cuda_selective_prefix_cat_inner_.Size() < need_cat) {
            cuda_selective_prefix_cat_inner_.ResizeDiscard(need_cat);
          }
          if (pinned_selective_prefix_cat_inner_count_ < need_cat) {
            if (pinned_selective_prefix_cat_inner_ != nullptr) {
              CUDASUCCESS_OR_FATAL(FreePinnedHost(pinned_selective_prefix_cat_inner_));
              pinned_selective_prefix_cat_inner_ = nullptr;
            }
            CUDASUCCESS_OR_FATAL(AllocatePinnedHost(&pinned_selective_prefix_cat_inner_, need_cat * sizeof(uint32_t),
                                                    cudaHostAllocDefault));
            pinned_selective_prefix_cat_inner_count_ = need_cat;
          }
        }
        if (!SetupSelectiveFlag()) {
          device_levels_disabled_ = true;
          selective_ok = false;
        }
      }
    }
    selective_active_ = true;
    SelectiveReset();
    state->sel_unrolled_levels = selective_ok ? levels : 0;
    state->sel_max_total_splits = config_->num_leaves - 1;
    if (root_sums_deferred_) {
      if (pinned_multiclass_root_sums_ == nullptr) {
        CUDASUCCESS_OR_FATAL(AllocatePinnedHost(reinterpret_cast<void**>(&pinned_multiclass_root_sums_),
                                           2 * sizeof(double)));
      }
      cuda_smaller_leaf_splits_->PrefetchRootSumsAsync(pinned_multiclass_root_sums_, exec_stream);
      CUDASUCCESS_OR_FATAL(cudaEventRecord(multiclass_done_event_, exec_stream));
      state->phase = AsyncTrainState::Phase::kSelectiveWaitRoot;
      return;
    }
    // Root sums already read back: launch prefix wave (or host-driven async selective root search) immediately
    state->phase = AsyncTrainState::Phase::kSelectiveWaitRoot;
    StepTrainAsync(state);
    return;
  }

  // Fallback selective synchronous path
  EnsureRootSumsReadBack(tree);
  TrainSelective(tree);
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(exec_stream));
  if (tree->num_leaves() > 0) {
    std::vector<data_size_t> exact_counts(leaf_num_data_.begin(), leaf_num_data_.begin() + tree->num_leaves());
    tree->SyncNodeCountsFromPartition(exact_counts);
  }
  cuda_histogram_constructor_->ReleaseTreeStartUploads();
  tree_start_uploads_.Release();
  tree_meta_batch_.Release();
  cuda_histogram_constructor_->SetNumDirtyLeaves(sel_last_peak_);
  cuda_histogram_constructor_->ReleaseUnusedFullView();
  if (config_->min_gain_to_split != 0.0) {
    tree->AddSplitGainOffset(config_->min_gain_to_split);
  }
  if (config_->post_prune_gamma > 0.0) {
    ApplyPostPruneCUDA(tree, exec_stream, /*force_merge_windows=*/false);
  }
  if (state->honest_for_this_tree) {
    ApplyHonestReestimateCUDA(tree, exec_stream);
  }
  tree_in_progress_ = false;
  state->phase = AsyncTrainState::Phase::kDoneSync;
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
}

bool CUDASingleGPUTreeLearner::StepTrainAsync(AsyncTrainState* state) {
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  cudaStream_t exec_stream = multiclass_exec_stream_;
  TreeStartStreamScope stream_scope(exec_stream);
  CUDATree* tree = state->tree.get();
  switch (state->phase) {
    case AsyncTrainState::Phase::kSelectiveWaitRoot: {
      if (root_sums_deferred_) {
        CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(exec_stream));
        root_sums_deferred_ = false;
        leaf_sum_gradients_[0] = pinned_multiclass_root_sums_[0];
        leaf_sum_hessians_[0] = pinned_multiclass_root_sums_[1];
        tree->SetLeafOutput(0, CUDALeafSplits::CalculateSplittedLeafOutput<true, false>(
          leaf_sum_gradients_[0], leaf_sum_hessians_[0],
          config_->lambda_l1, config_->lambda_l2, config_->path_smooth, config_->max_delta_step,
          static_cast<data_size_t>(num_data_), 0.0));
        tree->SyncLeafOutputFromHostToCUDA(exec_stream);
      }
      state->sel_pairs.clear();
      state->sel_pairs.push_back({smaller_leaf_index_, larger_leaf_index_, /*parent=*/-1,
                                  cuda_smaller_leaf_splits_->GetCUDAStruct(),
                                  cuda_larger_leaf_splits_->GetCUDAStruct()});
      state->sel_root_pair = state->sel_pairs[0];
      state->sel_window_start.assign(static_cast<size_t>(config_->num_leaves) + 1, 0);
      state->sel_window_num.assign(static_cast<size_t>(config_->num_leaves) + 1, 0);
      state->sel_window_start[0] = leaf_data_start_[0];
      state->sel_window_num[0] = leaf_num_data_[0];

      if (state->sel_unrolled_levels > 0 && select_features_by_node_) {
        BeginDeviceBynode();
      }
      EnqueueLevelBestSplitSearch(tree, state->sel_pairs, nullptr);

      if (state->sel_unrolled_levels == 0) {
        // Host-driven async selective loop (non-quantized or when the selective device prefix declined):
        // bypass the device-level prefix and run the non-blocking kSelectiveHostSearch /
        // kSelectiveHostApply state machine so all concurrent ensemble slots overlap across streams.
        cuda_best_split_finder_->PrefetchLeafBestSplitsAsync(sel_num_allocated_, exec_stream);
        CUDASUCCESS_OR_FATAL(cudaEventRecord(multiclass_done_event_, exec_stream));
        state->phase = AsyncTrainState::Phase::kSelectiveHostSearch;
        return true;
      }

      cudaStream_t find_stream = cuda_best_split_finder_->find_stream();
      cuda_data_partition_->BuildDeviceLevelFeatureSource(&host_device_level_feature_source_);
      CopyFromHostToCUDADeviceAsync<CUDAHybridGraphFeatureSource>(
        cuda_device_level_feature_source_.RawData(), host_device_level_feature_source_.data(),
        host_device_level_feature_source_.size(), find_stream, __FILE__, __LINE__);
      CUDADeviceLevelState* dls = cuda_device_level_state_.RawData();
      CUDADeviceLevelConfig& cfg = host_device_level_config_;
      std::memset(&cfg, 0, sizeof(cfg));
      cfg.state = dls;
      cfg.leaf_best_split_info = cuda_best_split_finder_->leaf_best_split_info_ptr(0);
      cfg.root_struct = cuda_smaller_leaf_splits_->GetCUDAStruct();
      cfg.tree_leaf_value = tree->cuda_leaf_value_ref();
      cfg.leaf_num_data = cuda_data_partition_->cuda_leaf_num_data();
      cfg.leaf_data_start = cuda_data_partition_->cuda_leaf_data_start();
      cfg.tree_batch_splits = tree->hybrid_graph_batch_splits();
      cfg.apply_descs = cuda_data_partition_->device_level_apply_descs();
      cfg.pair_descs = cuda_hybrid_pair_descs_.RawData();
      cfg.pair_slots = hybrid_pair_slots_.RawData();
      cfg.feature_meta = cuda_device_level_feature_meta_.RawDataReadOnly();
      cfg.feature_source = cuda_device_level_feature_source_.RawDataReadOnly();
      cfg.real_thresholds = nullptr;
      cfg.journal = cuda_device_level_journal_.RawData();
      cfg.max_depth = GrowthMaxDepth();
      cfg.num_leaves_budget = config_->num_leaves;
      cfg.whole_tree = 0;
      cfg.construct_block_start = cuda_device_level_block_start_.RawData();
      const int capacity_levels = SelectiveCapacityLevels();
      if ((1 << (capacity_levels - 1)) > kDeviceTreeSharedSplits) {
        cfg.select_leaves = cuda_device_level_select_leaves_.RawData();
        cfg.select_gains = cuda_device_level_select_gains_.RawData();
        cfg.select_split_bits = cuda_device_level_select_bits_.RawData();
        cfg.select_gaps = cuda_device_level_select_gaps_.RawData();
        cfg.select_capacity = 1 << (capacity_levels - 1);
      }
      cfg.num_chunks = DeviceTreeChunks(device_level_max_pairs_);
      if (cfg.num_chunks > 1) {
        cfg.chunk_states = cuda_device_level_chunk_states_.RawData();
        cfg.chunk_pairs = device_tree_chunk_pairs_;
      }
      cfg.split_info_journal = cuda_selective_prefix_split_infos_.RawData();
      cfg.r1_binding = 1;
      cfg.skip_tree_record = 1;
      if (has_categorical_feature_) {
        CHECK_EQ(device_tree_cat_gate_, 1);
        size_t record_splits = 0;
        size_t level_splits = 0;
        DeviceTreeCatWorstCase(&record_splits, &level_splits);
        CHECK_GE(cuda_batch_cat_infos_.Size(), level_splits);
        CHECK_GE(cuda_device_tree_cat_split_index_.Size(), level_splits);
        CHECK_GE(cuda_device_tree_cat_record_index_.Size(), level_splits);
        CHECK_GE(cuda_batch_cat_bitset_inner_.Size(), level_splits * batch_cat_bitset_inner_stride_);
        cfg.cat.infos = cuda_batch_cat_infos_.RawData();
        cfg.cat.inner_features = cuda_batch_cat_feats_.RawData();
        cfg.cat.split_index = cuda_device_tree_cat_split_index_.RawData();
        cfg.cat.record_index = cuda_device_tree_cat_record_index_.RawData();
        cfg.cat.bitset_inner_slab = cuda_batch_cat_bitset_inner_.RawData();
        cfg.cat.bitset_inner_stride = static_cast<int>(batch_cat_bitset_inner_stride_);
        const int cat_inner_stride = cuda_best_split_finder_->max_num_categories_in_split();
        if (cat_inner_stride > 0) {
          cfg.cat.cat_inner_journal = cuda_selective_prefix_cat_inner_.RawData();
          cfg.cat.cat_inner_stride = cat_inner_stride;
        }
      }
      cfg.gap_block_dim = CUDADataPartition::DeviceLevelGapBlockDim();
      cfg.min_data_in_leaf = static_cast<data_size_t>(config_->min_data_in_leaf);
      cfg.min_sum_hessian_in_leaf = config_->min_sum_hessian_in_leaf;
      cfg.skip_unsplittable = (FalcataPlan::Get().skip_unsplittable && config_->forcedsplits_filename.empty() &&
        (forced_split_json_ == nullptr || forced_split_json_->is_null())) ? 1 : 0;
      cfg.num_grad_quant_bins = cuda_histogram_constructor_->DeviceLevelNumGradQuantBins();
      cfg.construct_min_grid_dim_y = cuda_histogram_constructor_->DeviceLevelConstructMinGridDimY();
      cfg.construct_min_rows_per_thread = CUDAHistogramConstructor::BatchConstructMinRowsPerThread();
      cfg.construct_saturation_floor = CUDAHistogramConstructor::BatchConstructSaturationFloor();
      cuda_histogram_constructor_->DeviceLevelConstructShape(&cfg.shape);
      cfg.level_row_blocks = (cfg.shape.pair_mode == 0 ?
        FalcataPlan::Get().dense_level_row_blocks : FalcataPlan::Get().level_row_blocks) ? 1 : 0;
      cuda_histogram_constructor_->FillDeviceTreeGraphParams(&cfg.tree_params, cfg.shape);
      cuda_best_split_finder_->FillDeviceTreeGraphParams(&cfg.tree_params);
      CopyFromHostToCUDADeviceAsync<CUDADeviceLevelConfig>(cuda_device_level_config_.RawData(), &cfg, 1, find_stream,
                                                           __FILE__, __LINE__);
      const int levels = state->sel_unrolled_levels;
      bool launched = false;
      if (FalcataPlan::Get().device_level_graph && !ForestSlotShared() && !device_level_graph_disabled_) {
        launched = LaunchDeviceLevelGraph(tree, cfg, levels, false, false);
      }
      if (!launched) {
        EnqueueDeviceLevels(tree, cfg, levels, false, false);
      }
      state->sel_levels_enqueued = levels;
      selective_bodies_ = 0;
      selective_binding_ = false;
      state->sel_continues = false;
      state->sel_leaf_entries_read = false;
      state->sel_device_boundary = selective_device_boundary_;
      if (!state->sel_device_boundary) {
        EnqueueSelectiveDeviceReadback(cfg, std::min((1 << levels) - 1, state->sel_max_total_splits), find_stream);
      }
      CUDASUCCESS_OR_FATAL(cudaEventRecord(multiclass_done_event_, find_stream));
      state->phase = AsyncTrainState::Phase::kSelectivePrefix;
      return true;
    }
    case AsyncTrainState::Phase::kSelectivePrefix: {
      CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(exec_stream));
      const CUDADeviceLevelConfig& cfg = host_device_level_config_;
      const int levels = state->sel_unrolled_levels;
      if (state->sel_device_boundary) {
        state->sel_continues = pinned_device_level_flag_[0] != 0;
        if (!state->sel_continues) {
          selective_binding_ = pinned_device_level_flag_[3] != 0;
          EnqueueSelectiveDeviceReadback(cfg, pinned_device_level_flag_[2], exec_stream);
          CUDASUCCESS_OR_FATAL(cudaEventRecord(multiclass_done_event_, exec_stream));
          state->phase = AsyncTrainState::Phase::kSelectiveFinalRead;
          return true;
        }
      } else {
        if (pinned_device_level_journal_[2] == 0) {
          const int splits = pinned_device_level_journal_[1];
          int valid = 0;
          if (pinned_device_level_journal_[0] == levels) {
            cuda_best_split_finder_->ReadPrefetchedLeafBestSplits(splits + 1, &host_leaf_best_splits_);
            state->sel_leaf_entries_read = true;
            for (int leaf = 0; leaf <= splits; ++leaf) {
              valid += host_leaf_best_splits_[leaf].is_valid ? 1 : 0;
            }
          }
          selective_binding_ = valid > 0 && splits + 1 + valid > config_->num_leaves;
          state->sel_continues = valid > 0 && !selective_binding_;
          if (state->sel_continues) {
            LaunchDeviceLevelSelect(cfg, levels, SelectiveLevelMaxSplits(levels), exec_stream,
                                    SelectiveLevelMaxLeaves(levels));
          }
        }
        if (!state->sel_continues) {
          FinishSelectivePrefixAndStartHostLoop(state);
          return state->phase != AsyncTrainState::Phase::kSelectiveReadyFinalize;
        }
      }
      // Enqueue first 2-level body
      const bool graph = FalcataPlan::Get().device_level_graph && !ForestSlotShared();
      CHECK_LE(state->sel_levels_enqueued, config_->num_leaves);
      if (!(graph && !device_level_graph_disabled_ &&
            LaunchDeviceLevelGraph(tree, cfg, 2, false, false, /*body=*/true))) {
        EnqueueDeviceLevels(tree, cfg, 2, false, false, /*body=*/true);
      }
      state->sel_levels_enqueued += 2;
      ++selective_bodies_;
      CUDASUCCESS_OR_FATAL(cudaEventRecord(multiclass_done_event_, exec_stream));
      state->phase = AsyncTrainState::Phase::kSelectiveBody;
      return true;
    }
    case AsyncTrainState::Phase::kSelectiveBody: {
      CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(exec_stream));
      const CUDADeviceLevelConfig& cfg = host_device_level_config_;
      const volatile int* flag = pinned_device_level_flag_;
      if (flag[0] != 0) {
        const bool graph = FalcataPlan::Get().device_level_graph && !ForestSlotShared();
        CHECK_LE(state->sel_levels_enqueued, config_->num_leaves);
        if (!(graph && !device_level_graph_disabled_ &&
              LaunchDeviceLevelGraph(tree, cfg, 2, false, false, /*body=*/true))) {
          EnqueueDeviceLevels(tree, cfg, 2, false, false, /*body=*/true);
        }
        state->sel_levels_enqueued += 2;
        ++selective_bodies_;
        CUDASUCCESS_OR_FATAL(cudaEventRecord(multiclass_done_event_, exec_stream));
        return true;
      }
      CHECK_LE(flag[2], state->sel_max_total_splits);
      selective_binding_ = flag[3] != 0;
      EnqueueSelectiveDeviceReadback(cfg, flag[2], exec_stream);
      CUDASUCCESS_OR_FATAL(cudaEventRecord(multiclass_done_event_, exec_stream));
      state->phase = AsyncTrainState::Phase::kSelectiveFinalRead;
      return true;
    }
    case AsyncTrainState::Phase::kSelectiveFinalRead: {
      CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(exec_stream));
      if (selective_bodies_ > 0) {
        CHECK_EQ(pinned_device_level_journal_[1], pinned_device_level_flag_[2]);
      }
      FinishSelectivePrefixAndStartHostLoop(state);
      return state->phase != AsyncTrainState::Phase::kSelectiveReadyFinalize;
    }
    case AsyncTrainState::Phase::kSelectiveHostApply: {
      CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(exec_stream));
      std::vector<int> batch_info;
      cuda_data_partition_->ReadPrefetchedSplitBatch(static_cast<int>(state->sel_applied.size()), &batch_info);
      state->sel_pairs.clear();
      FinishLevelBookkeeping(state->sel_applied, batch_info, &state->sel_pairs, &sel_num_splits_);
      EnqueueLevelBestSplitSearch(tree, state->sel_pairs, nullptr);
      cuda_best_split_finder_->PrefetchLeafBestSplitsAsync(sel_num_allocated_, exec_stream);
      CUDASUCCESS_OR_FATAL(cudaEventRecord(multiclass_done_event_, exec_stream));
      state->phase = AsyncTrainState::Phase::kSelectiveHostSearch;
      return true;
    }
    case AsyncTrainState::Phase::kSelectiveHostSearch: {
      CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(exec_stream));
      cuda_best_split_finder_->ReadPrefetchedLeafBestSplits(sel_num_allocated_, &host_leaf_best_splits_);
      std::vector<int> child_leaves;
      child_leaves.reserve(2 * state->sel_pairs.size());
      for (const HybridPendingPair& pair : state->sel_pairs) {
        child_leaves.push_back(pair.smaller);
        if (pair.larger >= 0) {
          child_leaves.push_back(pair.larger);
        }
      }
      SelectiveDiscoverFrontier(child_leaves);
      if (RunSelectiveLevel() == 0) {
        state->phase = AsyncTrainState::Phase::kSelectiveReadyFinalize;
        return false;
      }
      ApplyLevelBatchedSelective(&state->sel_applied);
      cuda_data_partition_->PrefetchSplitBatchAsync(static_cast<int>(state->sel_applied.size()), exec_stream);
      CUDASUCCESS_OR_FATAL(cudaEventRecord(multiclass_done_event_, exec_stream));
      state->phase = AsyncTrainState::Phase::kSelectiveHostApply;
      return true;
    }
    default:
      return false;
  }
#else
  (void)state;
  return false;
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
}

Tree* CUDASingleGPUTreeLearner::RetryAsyncTreeClassic(AsyncTrainState* state, const bool needs_to_host) {
  Log::Debug("CUDA async tree produced an empty child leaf; retrying on classic path.");
  selective_active_ = false;
  cuda_histogram_constructor_->ReleaseTreeStartUploads();
  tree_start_uploads_.Release();
  tree_meta_batch_.Release();
  if (needs_to_host && state->tree != nullptr) {
    state->tree->ToHost(nullptr, nullptr, 0, {}, /*slab_in_staging=*/false, multiclass_exec_stream_);
  }
  state->tree.reset();
  AbortedTreeReset();
  cuda_data_partition_->ResetForClassicRetry();
  TreeCounters retry_counters = state->saved_counters;
  // Reuse the already-discretized gradient/hessian buffer from StartTrainAsync's BeforeTrain()
  // so quant_ef residuals are not applied twice, and keep the discretizer counter aligned.
  if (config_->use_quantized_grad) {
    retry_counters.discretizer = state->saved_counters.discretizer + 1;
    reuse_discretized_gradients_once_ = true;
  }
  SetTreeCounters(retry_counters);
  next_quant_ef_slot_ = state->saved_quant_ef_slot;
  if (state->saved_has_tree_sample) {
    SetNextTreeSample(state->saved_tree_sample);
  }
  DisableMulticlassStream();
  // Override the caller's non-blocking TreeStartStreamScope so UploadTreeStartMeta and
  // metadata scatter operations run on the default stream alongside classic Train().
  TreeStartStreamScope default_stream_scope(nullptr);
  struct RestoreMulticlassStreamGuard {
    CUDASingleGPUTreeLearner* self;
    ~RestoreMulticlassStreamGuard() noexcept {
      try {
        self->EnableMulticlassStream();
      } catch (...) {
        // Never throw during stack unwinding.
      }
    }
  } restore_guard{this};
  force_classic_growth_once_ = true;
  Tree* t = Train(state->saved_gradients, state->saved_hessians, state->is_first_tree);
  SynchronizeCUDAStream(nullptr, __FILE__, __LINE__);
  state->phase = AsyncTrainState::Phase::kNone;
  return t;
}

Tree* CUDASingleGPUTreeLearner::FinalizeTrainAsync(AsyncTrainState* state) {
  cudaStream_t exec_stream = multiclass_exec_stream_;
  TreeStartStreamScope stream_scope(exec_stream);
  if (state->phase == AsyncTrainState::Phase::kDoneSync) {
    state->phase = AsyncTrainState::Phase::kNone;
    return state->tree.release();
  }
  if (state->phase == AsyncTrainState::Phase::kWholeDeviceOblivious) {
    CUDASUCCESS_OR_FATAL(cudaEventSynchronize(multiclass_done_event_));
    cuda_oblivious_trainer_->FinalizeWholeDevice(state->oblivious_state, state->tree.get(), exec_stream);
    if (state->honest_for_this_tree) {
      const bool det_order =
          (config_->deterministic || FalcataPlan::Get().nonquant_deterministic) &&
          state->tree->num_leaves() <= (1 << 16);
      cuda_data_partition_->PartitionFromLeafMap(
          state->tree->num_leaves(), exec_stream, &leaf_num_data_, &leaf_data_start_,
          /*keep_row_order=*/det_order);
      oblivious_partition_deferred_ = false;
      ApplyHonestReestimateCUDA(state->tree.get(), exec_stream);
    } else {
      oblivious_partition_deferred_ = true;
      oblivious_partition_num_leaves_ = state->tree->num_leaves();
    }
    whole_host_leaf_cache_stale_ = false;
    last_tree_num_leaves_ = state->tree->num_leaves();
    tree_in_progress_ = false;
    state->phase = AsyncTrainState::Phase::kNone;
    return state->tree.release();
  }

#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  CUDATree* tree = state->tree.get();

  if (state->phase == AsyncTrainState::Phase::kSelectiveReadyFinalize) {
    SelectiveFinalize(tree);
    selective_active_ = false;
    const data_size_t root_count = cuda_data_partition_->root_num_data();
    if (tree->num_leaves() > 1 && root_count > 0) {
      for (int l = 0; l < tree->num_leaves(); ++l) {
        if (leaf_num_data_[l] == 0) {
          return RetryAsyncTreeClassic(state, /*needs_to_host=*/false);
        }
      }
    }
    if (tree->num_leaves() > 0) {
      std::vector<data_size_t> exact_counts(leaf_num_data_.begin(), leaf_num_data_.begin() + tree->num_leaves());
      tree->SyncNodeCountsFromPartition(exact_counts);
    }
    cuda_histogram_constructor_->ReleaseTreeStartUploads();
    tree_start_uploads_.Release();
    tree_meta_batch_.Release();
    cuda_histogram_constructor_->SetNumDirtyLeaves(sel_last_peak_);
    cuda_histogram_constructor_->ReleaseUnusedFullView();
    if (config_->min_gain_to_split != 0.0) {
      tree->AddSplitGainOffset(config_->min_gain_to_split);
    }
    if (config_->post_prune_gamma > 0.0) {
      ApplyPostPruneCUDA(tree, exec_stream, /*force_merge_windows=*/false);
    }
    if (state->honest_for_this_tree) {
      ApplyHonestReestimateCUDA(tree, exec_stream);
    }
    tree_in_progress_ = false;
    state->phase = AsyncTrainState::Phase::kNone;
    return state->tree.release();
  }

  CHECK(state->phase == AsyncTrainState::Phase::kWholeDeviceTree);
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(exec_stream));
  cuda_histogram_constructor_->ReleaseTreeStartUploads();
  tree_start_uploads_.Release();
  tree_meta_batch_.Release();

  const int num_levels = state->num_levels;
  const bool skip_host_cache = state->skip_host_cache;
  const bool inline_all_map = state->inline_all_map;
  const bool final_map_only = state->final_map_only;
  const bool prefetch_tree_end = state->prefetch_tree_end;
  const bool cat_tree = state->cat_tree;
  const size_t end_counts_offset = state->end_counts_offset;
  const int max_total_splits = state->max_total_splits;
  const CUDADeviceLevelConfig& cfg = host_device_level_config_;

  const int* journal = pinned_device_level_journal_;
  if (journal[2] != 0) {
    Log::Fatal("device_levels: a device level left the gated regime (flags 0x%x)", journal[2]);
  }
  const int levels_applied = journal[0];
  const int total_splits = journal[1];
  CHECK_GE(levels_applied, 0);
  CHECK_LE(levels_applied, num_levels);
  CHECK_GE(total_splits, 0);
  CHECK_LE(total_splits, max_total_splits);

  std::vector<int>& level_counts = device_level_journal_counts_;
  level_counts.resize(static_cast<size_t>(num_levels));
  CHECK(DeviceLevelJournalCounts(journal, total_splits, num_levels, level_counts.data()));
  for (int level = levels_applied; level < num_levels; ++level) {
    CHECK_EQ(level_counts[level], 0);
  }
  cuda_data_partition_->FinishDeviceLevels(num_levels, levels_applied, total_splits);
  if (!skip_host_cache) {
    cuda_data_partition_->ReadPrefetchedSplitBatch(total_splits, &device_level_batch_info_);
  }

  int num_splits = 0;
  int cursor = 0;
  int cat_splits = 0;
  int cat_levels_recorded = 0;
  std::vector<HybridPendingPair> unused_pairs;
  for (int level = 0; level < levels_applied; ++level) {
    const int level_splits = level_counts[level];
    CHECK_GE(level_splits, 1);
    CHECK_LE(cursor + level_splits, total_splits);
    int level_cat_splits = 0;
    if (level + 1 == num_levels) {
      prefix_final_leaves_before_ = tree->num_leaves();
    }
    if (!skip_host_cache) {
      device_level_applied_.clear();
    }
    for (int k = 0; k < level_splits; ++k) {
      const int* record = journal + kDeviceLevelJournalHeader + kDeviceLevelJournalRecord * (cursor + k);
      const int left_leaf = record[0];
      const int inner_feature = record[1];
      const int right_leaf = cursor + k + 1;
      if (cat_tree && train_data_->FeatureBinMapper(inner_feature)->bin_type() == BinType::CategoricalBin) {
        ++level_cat_splits;
      }
      CHECK_EQ(tree->num_leaves(), right_leaf);
      tree->ReplaySplitHostMirrors(left_leaf, train_data_->RealFeatureIndex(inner_feature));
      BynodeKeySplit(left_leaf, right_leaf);
      if (!skip_host_cache) {
        device_level_applied_.push_back({left_leaf, right_leaf, hybrid_pair_slots_.RawData() + 2 * k,
                                         hybrid_pair_slots_.RawData() + 2 * k + 1});
      }
    }
    if (!skip_host_cache) {
      unused_pairs.clear();
      device_level_batch_slice_.assign(device_level_batch_info_.begin() + 18 * static_cast<size_t>(cursor),
                                       device_level_batch_info_.begin() + 18 * static_cast<size_t>(cursor + level_splits));
      FinishLevelBookkeeping(device_level_applied_, device_level_batch_slice_, &unused_pairs, &num_splits);
    }
    cat_splits += level_cat_splits;
    cat_levels_recorded += level_cat_splits > 0 ? 1 : 0;
    cursor += level_splits;
  }
  CHECK_EQ(cursor, total_splits);
  CHECK_EQ(tree->num_leaves(), total_splits + 1);
  if (cat_tree) {
    tree->ReplayDeviceCategoricalRecord(cat_levels_recorded, cat_splits, batch_cat_bitset_stride_,
                                        batch_cat_bitset_inner_stride_);
  }

  const bool all_map_complete = inline_all_map && levels_applied == num_levels && level_counts[num_levels - 1] > 0;
  const bool deferred_final = final_map_only && all_map_complete;
  int deferred_splits = 0;
  int deferred_gaps = 0;
  int64_t deferred_flat_blocks = 0;
  if (deferred_final) {
    const int actual_leaves = total_splits + 1;
    CHECK_LE(actual_leaves, config_->num_leaves);
    deferred_splits = level_counts[num_levels - 1];
    const int leaves_before = actual_leaves - deferred_splits;
    CHECK_EQ(leaves_before, prefix_final_leaves_before_);
    const auto* counts = reinterpret_cast<const data_size_t*>(
      static_cast<const uint8_t*>(readback_staging_) + end_counts_offset);
    std::vector<uint8_t> selected(static_cast<size_t>(leaves_before), 0);
    int64_t root_rows = 0;
    bool has_empty_deferred = false;
    for (int leaf = 0; leaf < actual_leaves; ++leaf) {
      CHECK_GE(counts[leaf], 0);
      if (counts[leaf] == 0) {
        has_empty_deferred = true;
      }
      root_rows += counts[leaf];
    }
    CHECK_EQ(root_rows, static_cast<int64_t>(num_data_));
    if (has_empty_deferred && actual_leaves > 1 && root_rows > 0) {
      return RetryAsyncTreeClassic(state, /*needs_to_host=*/true);
    }
    for (int k = 0; k < deferred_splits; ++k) {
      const int left = journal[kDeviceLevelJournalHeader +
                               kDeviceLevelJournalRecord * (total_splits - deferred_splits + k)];
      CHECK_GE(left, 0);
      CHECK_LT(left, leaves_before);
      CHECK_EQ(selected[left], 0);
      selected[left] = 1;
      const int64_t parent_rows = static_cast<int64_t>(counts[left]) + counts[leaves_before + k];
      CHECK_GE(parent_rows, 0);
      if (parent_rows > 0) {
        deferred_flat_blocks += (parent_rows + SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION - 1) /
          SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION;
      }
    }
    int deferred_max_gap_blocks = 0;
    const int gap_block = cfg.gap_block_dim;
    for (int leaf = 0; leaf < leaves_before; ++leaf) {
      if (selected[leaf] == 0 && counts[leaf] > 0) {
        ++deferred_gaps;
        const int blocks = static_cast<int>((static_cast<int64_t>(counts[leaf]) + gap_block - 1) / gap_block);
        deferred_max_gap_blocks = std::max(deferred_max_gap_blocks, blocks);
      }
    }
    CHECK_LE(deferred_flat_blocks, std::numeric_limits<int>::max());
    cuda_data_partition_->DeferDeviceLevelPartition(deferred_splits, deferred_gaps, deferred_max_gap_blocks,
                                                    static_cast<int>(deferred_flat_blocks), cfg.gap_block_dim);
  }
  if (all_map_complete && !state->skip_final_leaf_map) {
    hybrid_map_final_written_ = true;
    hybrid_map_early_written_ = true;
    hybrid_map_early_num_leaves_ = tree->num_leaves();
    hybrid_map_early_pending_ = false;
    hybrid_map_residual_leaves_.clear();
  }
  if (skip_host_cache) {
    num_splits = total_splits;
    whole_host_leaf_cache_stale_ = total_splits > 0;
  }
  if (num_splits == 0) {
    EnsureRootSumsReadBack(tree);
  }
  device_tree_completed_ = true;
  prefix_completes_tree_ = true;
  growth_route_ = GrowthRoute::kDeviceTree;
  if (prefetch_tree_end && total_splits > 0) {
    CHECK_EQ(tree->num_leaves(), total_splits + 1);
    prefetched_tree_num_leaves_ = tree->num_leaves();
    prefetched_tree_counts_ = true;
  }
  if (FalcataDebug().diag) {
    // the per-tree lines TrainDeviceLevels prints for a complete device tree, so a concurrent multiclass round reports
    // every device tree as the serial rounds do (test_cuda_device_tree_root_tail.py counts the completion marker)
    fprintf(stderr, "[hybrid-diag] device_tree_final_all_map: enabled=%d complete=%d "
            "final_splits=%d leaves=%d\n", inline_all_map ? 1 : 0, all_map_complete ? 1 : 0,
            all_map_complete ? level_counts[num_levels - 1] : 0,
            tree->num_leaves());
    fprintf(stderr, "[hybrid-diag] device_tree_final_map_only: enabled=%d deferred=%d "
            "splits=%d gaps=%d flat=%" PRId64 "\n", final_map_only ? 1 : 0, deferred_final ? 1 : 0,
            deferred_splits, deferred_gaps, deferred_flat_blocks);
    fprintf(stderr, "[hybrid-diag] device_tree_host_cache: skipped=%d split_info_bytes=%zu stale=%d\n",
            skip_host_cache ? 1 : 0,
            skip_host_cache ? size_t{0} : 18 * sizeof(int) * static_cast<size_t>(max_total_splits),
            whole_host_leaf_cache_stale_ ? 1 : 0);
    fprintf(stderr, "[hybrid-diag] device_tree_active_readback: queued=%d ready=%d leaves=%d\n",
            state->active_prefix_readback ? 1 : 0,
            state->active_prefix_readback && prefetched_tree_num_leaves_ > 0 ? 1 : 0, tree->num_leaves());
    fprintf(stderr, "[hybrid-diag] device_tree_end_readback: queued=%d ready=%d leaves=%d counts=%d\n",
            prefetch_tree_end ? 1 : 0, prefetched_tree_num_leaves_ > 0 ? 1 : 0, tree->num_leaves(),
            prefetched_tree_counts_ ? 1 : 0);
    fprintf(stderr, "[hybrid-diag] device_tree: complete depth=%d applied_levels=%d splits=%d "
            "growth_readbacks=1 host_tail=%d graph=%d hits=%d misses=%d\n", num_levels, levels_applied,
            total_splits, 0 /* host_tail: no root tail since P6, kept for the line's parsers */,
            state->graph_launched ? 1 : 0, device_level_graph_hits_, device_level_graph_misses_);
    fprintf(stderr, "[hybrid-diag] device_level_graph_update: updates=%d refused=%d stopped=%d last_refusal=%d\n",
            device_level_graph_update_hits_, device_level_graph_update_misses_,
            device_level_graph_update_failed_ ? 1 : 0, device_level_graph_update_last_refusal_);
  }
  if (total_splits < config_->num_leaves - 1) {
    Log::Warning("No further splits with positive gain, training stopped with %d leaves.", total_splits + 1);
  }

  // Host tree extraction + exact leaf counts on exec_stream (zero stream-0 traffic)
  const size_t slab_bytes = CUDATree::PooledDeviceBufferSize(config_->num_leaves);
  const size_t counts_offset = (slab_bytes + 255) / 256 * 256;
  const size_t count_bytes = static_cast<size_t>(tree->num_leaves()) * sizeof(data_size_t);
  const bool slab_prefetched = prefetched_tree_num_leaves_ > 0 && prefetched_tree_num_leaves_ == tree->num_leaves();
  std::vector<data_size_t> leaf_num_data(static_cast<size_t>(tree->num_leaves()));
  if (slab_prefetched) {
    tree->ToHost(readback_staging_, readback_staging_device_, readback_staging_bytes_, {},
                 /*slab_in_staging=*/true, exec_stream);
    if (tree->num_leaves() > 0) {
      std::memcpy(leaf_num_data.data(), static_cast<const uint8_t*>(readback_staging_) + counts_offset, count_bytes);
      tree->SyncNodeCountsFromPartition(leaf_num_data);
    }
  } else if (tree->num_leaves() > 0 && EnsureReadbackStaging(counts_offset + count_bytes)) {
    LaunchCopyToMappedHost(static_cast<uint8_t*>(readback_staging_device_) + counts_offset,
                           cuda_data_partition_->cuda_leaf_num_data(), count_bytes, __FILE__, __LINE__, exec_stream);
    tree->ToHost(readback_staging_, readback_staging_device_, readback_staging_bytes_, {},
                 /*slab_in_staging=*/false, exec_stream);
    std::memcpy(leaf_num_data.data(), static_cast<const uint8_t*>(readback_staging_) + counts_offset, count_bytes);
    tree->SyncNodeCountsFromPartition(leaf_num_data);
  } else {
    tree->ToHost(nullptr, nullptr, 0, {}, /*slab_in_staging=*/false, exec_stream);
    if (tree->num_leaves() > 0) {
      CopyFromCUDADeviceToHostAsync<data_size_t>(leaf_num_data.data(), cuda_data_partition_->cuda_leaf_num_data(),
                                                 leaf_num_data.size(), exec_stream, __FILE__, __LINE__);
      CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(exec_stream));
      tree->SyncNodeCountsFromPartition(leaf_num_data);
    }
  }
  const data_size_t root_count = cuda_data_partition_->root_num_data();
  if (tree->num_leaves() > 1 && root_count > 0) {
    for (int l = 0; l < tree->num_leaves(); ++l) {
      if (leaf_num_data[static_cast<size_t>(l)] == 0) {
        return RetryAsyncTreeClassic(state, /*needs_to_host=*/false);
      }
    }
  }

  // Materialize leaf map on exec_stream when not already written inline by final level
  if (state->seq_eval_score_active) {
    seq_eval_deferred_leaf_map_ = true;
    seq_eval_deferred_num_leaves_ = tree->num_leaves();
  } else if (total_splits > 0) {
    if (!hybrid_map_final_written_ || !hybrid_map_early_written_ ||
        tree->num_leaves() != hybrid_map_early_num_leaves_) {
      cuda_data_partition_->MaterializeHybridLeafMap(tree->num_leaves());
    }
  } else if (state->leaf_map_zero_dead) {
    cuda_data_partition_->MaterializeHybridLeafMap(tree->num_leaves());
  }
  hybrid_map_final_written_ = false;
  hybrid_map_early_written_ = false;
  hybrid_map_early_pending_ = false;
  prefetched_tree_num_leaves_ = 0;
  prefetched_tree_counts_ = false;

  int num_dirty = tree->num_leaves();
  if (prefix_final_leaves_before_ > 0 && FalcataPlan::Get().dirty_final_slots) {
    num_dirty = std::min(num_dirty, prefix_final_leaves_before_);
  }
  cuda_histogram_constructor_->SetNumDirtyLeaves(num_dirty);
  cuda_histogram_constructor_->ReleaseUnusedFullView();
  if (config_->min_gain_to_split != 0.0) {
    tree->AddSplitGainOffset(config_->min_gain_to_split);
  }
  if (config_->post_prune_gamma > 0.0) {
    ApplyPostPruneCUDA(tree, exec_stream, /*force_merge_windows=*/false);
  }
  if (state->honest_for_this_tree) {
    ApplyHonestReestimateCUDA(tree, exec_stream);
  }
  tree_in_progress_ = false;
  state->phase = AsyncTrainState::Phase::kNone;
  return state->tree.release();
#else
  state->phase = AsyncTrainState::Phase::kNone;
  return state->tree.release();
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
}

void CUDASingleGPUTreeLearner::SetBaggingData(const Dataset* /*subset*/,
  const data_size_t* used_indices, data_size_t num_data) {
  if (cuda_wide_tree_learner_ != nullptr) {
    cuda_wide_tree_learner_->SetBaggingData(used_indices, num_data);
    return;
  }
  seq_eval_deferred_leaf_map_ = false;
  seq_eval_deferred_num_leaves_ = 0;
  oblivious_partition_deferred_ = false;
  oblivious_partition_num_leaves_ = 0;
  cuda_honest_orig_used_indices_ = used_indices;
  cuda_honest_orig_num_used_ = num_data;
  cuda_honest_est_active_ = false;
  cuda_data_partition_->SetUsedDataIndices(used_indices, num_data);
}

void CUDASingleGPUTreeLearner::EnsureObliviousPartitionMaterialized(bool force_row_order) const {
  if (!oblivious_partition_deferred_) {
    return;
  }
  cudaStream_t exec_stream = multiclass_stream_active_ ? multiclass_exec_stream_ : nullptr;
  const bool keep_row_order =
      GrowsObliviousVectorTrees() ||
      ((force_row_order || config_->deterministic || FalcataPlan::Get().nonquant_deterministic) &&
       oblivious_partition_num_leaves_ <= (1 << 16));
  cuda_data_partition_->PartitionFromLeafMap(
      oblivious_partition_num_leaves_, exec_stream, &leaf_num_data_, &leaf_data_start_,
      /*keep_row_order=*/keep_row_order);
  whole_host_leaf_cache_stale_ = false;
  oblivious_partition_deferred_ = false;
}

void CUDASingleGPUTreeLearner::RenewTreeOutput(Tree* tree, const ObjectiveFunction* obj, std::function<double(const label_t*, int)> residual_getter,
                                               data_size_t total_num_data, const data_size_t* bag_indices, data_size_t bag_cnt, const double* train_score) const {
  RenewTreeOutputForClass(0, tree, obj, residual_getter, total_num_data, bag_indices, bag_cnt, train_score);
}

void CUDASingleGPUTreeLearner::RenewTreeOutputForClass(
    int class_id, Tree* tree, const ObjectiveFunction* obj,
    std::function<double(const label_t*, int)> residual_getter,
    data_size_t total_num_data, const data_size_t* bag_indices,
    data_size_t bag_cnt, const double* train_score) const {
  if (tree->is_linear()) {
    CheckObjectiveFitsLinearTrees(obj);
  }
  if (cuda_wide_tree_learner_ != nullptr) return;
  CHECK(tree->is_cuda_tree());
  CUDATree* cuda_tree = reinterpret_cast<CUDATree*>(tree);
  if (obj != nullptr && obj->IsRenewTreeOutput()) {
    if (!allow_empty_leaf_renewal_) {
      CHECK_LE(cuda_tree->num_leaves(), data_partition_->num_leaves());
    }
    if (cuda_honest_est_active_ && cuda_honest_helper_ != nullptr &&
        cuda_honest_helper_->global_num_estimation() > 0) {
      const int n_leaves = cuda_tree->num_leaves();
      std::vector<data_size_t> est_sorted;
      std::vector<data_size_t> bucket_starts;
      std::vector<data_size_t> bucket_counts;
      std::vector<int> leaf_to_bucket;
      std::vector<std::vector<int>> disjoint_batches;
      // Prefer the objective's rank-local device weights (safe under multi-GPU NCCL shards and
      // rotating feature views); fall back to LabelMetadata on single-GPU host objectives (e.g. RF+GOSS).
      const label_t* cuda_weights = obj->GetCUDAWeights();
#ifdef USE_NCCL
      const bool single_rank = (nccl_communicator_ == nullptr);
#else
      const bool single_rank = true;
#endif
      if (cuda_weights == nullptr && single_rank &&
          train_data_ != nullptr && LabelMetadata().cuda_metadata() != nullptr) {
        cuda_weights = LabelMetadata().cuda_metadata()->cuda_weights();
      }
      cuda_honest_helper_->BuildEstimationRenewalWindows(
          cuda_tree, obj, total_num_data != num_data_ ? bag_indices : nullptr, nullptr, &est_sorted, &bucket_starts, &bucket_counts, &leaf_to_bucket,
          &disjoint_batches,
#ifdef USE_NCCL
          nccl_communicator_,
#endif
          cuda_weights);
      const int n_buckets = static_cast<int>(bucket_starts.size());
      if (boosting_on_cuda_) {
        if (n_buckets > 0) {
          std::vector<double> bucket_outputs(static_cast<size_t>(n_buckets), 0.0);
          std::vector<double> batch_renewed;
          for (const auto& batch : disjoint_batches) {
            const int nb = static_cast<int>(batch.size());
            if (nb <= 0) continue;
            cuda_honest_helper_->UploadRenewalBatch(batch, bucket_starts, bucket_counts, nullptr);
            obj->RenewTreeOutputCUDAForClass(
                class_id,
                train_score,
                cuda_honest_helper_->renewal_sorted_indices(),
                cuda_honest_helper_->renewal_nonempty_counts(),
                cuda_honest_helper_->renewal_nonempty_starts(),
                nb,
                cuda_honest_helper_->renewal_nonempty_values());
            batch_renewed.resize(static_cast<size_t>(nb));
            CopyFromCUDADeviceToHost<double>(
                batch_renewed.data(), cuda_honest_helper_->renewal_nonempty_values(),
                static_cast<size_t>(nb), __FILE__, __LINE__);
            for (int i = 0; i < nb; ++i) {
              bucket_outputs[static_cast<size_t>(batch[static_cast<size_t>(i)])] =
                  batch_renewed[static_cast<size_t>(i)];
            }
          }
          for (int l = 0; l < n_leaves; ++l) {
            const int b = leaf_to_bucket[static_cast<size_t>(l)];
            if (b >= 0) {
              cuda_tree->SetLeafOutput(l, bucket_outputs[static_cast<size_t>(b)]);
            }
          }
          cuda_tree->SyncLeafOutputFromHostToCUDA();
        }
      } else {
        const data_size_t* bag_mapper = nullptr;
        if (total_num_data != num_data_) {
          CHECK_EQ(bag_cnt, num_data_);
          bag_mapper = bag_indices;
        }
        std::vector<double> bucket_outputs(static_cast<size_t>(n_buckets), 0.0);
        #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
        for (int b = 0; b < n_buckets; ++b) {
          const data_size_t cnt_bucket = bucket_counts[static_cast<size_t>(b)];
          if (cnt_bucket > 0) {
            bucket_outputs[static_cast<size_t>(b)] = obj->RenewTreeOutputForClass(
                class_id, 0.0, residual_getter, est_sorted.data() + bucket_starts[static_cast<size_t>(b)],
                bag_mapper, cnt_bucket);
          }
        }
        for (int l = 0; l < n_leaves; ++l) {
          const int b = leaf_to_bucket[static_cast<size_t>(l)];
          if (b >= 0) {
            cuda_tree->SetLeafOutput(l, bucket_outputs[static_cast<size_t>(b)]);
          }
        }
        cuda_tree->SyncLeafOutputFromHostToCUDA();
      }
      return;
    }
    const bool needs_stable_leaf_order =
        (obj->GetCUDAWeights() != nullptr) ||
        (train_data_ != nullptr && LabelMetadata().weights() != nullptr) ||
        (obj->GetName() != nullptr && std::strcmp(obj->GetName(), "mape") == 0);
    EnsureObliviousPartitionMaterialized(/*force_row_order=*/needs_stable_leaf_order);
    cuda_data_partition_->EnsureLevelPartitioned();  // cuda_plan key final_map_only: reads the leaf windows
    if (boosting_on_cuda_) {
      if (renewal_cuda_row_mult_ != nullptr) {
        CUDAVector<data_size_t> masked_indices;
        CUDAVector<data_size_t> masked_counts;
        CUDAVector<data_size_t> masked_starts;
        cuda_data_partition_->FilterPartitionByRowMask(
            cuda_tree->num_leaves(), renewal_cuda_row_mult_,
            &masked_indices, &masked_counts, &masked_starts, nullptr);
        obj->RenewTreeOutputCUDAForClass(class_id, train_score, masked_indices.RawDataReadOnly(),
                                         masked_counts.RawDataReadOnly(), masked_starts.RawDataReadOnly(),
                                         cuda_tree->num_leaves(), cuda_tree->cuda_leaf_value_ref());
        SynchronizeCUDADevice(__FILE__, __LINE__);
      } else {
        obj->RenewTreeOutputCUDAForClass(class_id, train_score, cuda_data_partition_->cuda_data_indices(),
                                         cuda_data_partition_->cuda_leaf_num_data(),
                                         cuda_data_partition_->cuda_leaf_data_start(),
                                         cuda_tree->num_leaves(), cuda_tree->cuda_leaf_value_ref());
      }
      if (!skip_renewal_host_sync_) {
        cuda_tree->SyncLeafOutputFromCUDAToHost();
      }
    } else {
      const data_size_t* bag_mapper = nullptr;
      CHECK(!whole_host_leaf_cache_stale_);
      if (total_num_data != num_data_) {
        CHECK_EQ(bag_cnt, num_data_);
        bag_mapper = bag_indices;
      }
      std::vector<int> n_nozeroworker_perleaf(cuda_tree->num_leaves(), 1);
      int num_machines = Network::num_machines();
      const uint8_t* row_mask = renewal_host_row_mult_;
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (int i = 0; i < cuda_tree->num_leaves(); ++i) {
        const double output = static_cast<double>(cuda_tree->LeafOutput(i));
        data_size_t cnt_leaf_data = leaf_num_data_[i];
        if (cnt_leaf_data > 0) {
          std::vector<data_size_t> index_mapper(cnt_leaf_data, -1);
          CopyFromCUDADeviceToHost<data_size_t>(index_mapper.data(),
            cuda_data_partition_->cuda_data_indices() + leaf_data_start_[i],
            static_cast<size_t>(cnt_leaf_data), __FILE__, __LINE__);
          if (row_mask != nullptr) {
            std::vector<data_size_t> filtered;
            filtered.reserve(static_cast<size_t>(cnt_leaf_data));
            for (data_size_t j = 0; j < cnt_leaf_data; ++j) {
              const data_size_t row = (bag_mapper != nullptr) ? bag_mapper[index_mapper[j]] : index_mapper[j];
              if (row_mask[row] != 0u) {
                filtered.push_back(index_mapper[j]);
              }
            }
            index_mapper.swap(filtered);
            cnt_leaf_data = static_cast<data_size_t>(index_mapper.size());
          }
          if (cnt_leaf_data == 0 ||
              (allow_empty_leaf_renewal_ && !obj->HasLabelledRow(index_mapper.data(), bag_mapper, cnt_leaf_data))) {
            cuda_tree->SetLeafOutput(i, 0.0);
            n_nozeroworker_perleaf[i] = 0;
          } else {
            const double new_output = obj->RenewTreeOutputForClass(
                class_id, output, residual_getter, index_mapper.data(), bag_mapper, cnt_leaf_data);
            cuda_tree->SetLeafOutput(i, new_output);
          }
        } else if (allow_empty_leaf_renewal_) {
          cuda_tree->SetLeafOutput(i, 0.0);
          n_nozeroworker_perleaf[i] = 0;
        } else if (config_->tree_growth == std::string("oblivious")) {
          // Symmetric oblivious splits can intentionally create empty leaves; preserve inherited output.
          n_nozeroworker_perleaf[i] = 0;
        } else {
          CHECK_GT(num_machines, 1);
          cuda_tree->SetLeafOutput(i, 0.0);
          n_nozeroworker_perleaf[i] = 0;
        }
      }
      if (num_machines > 1) {
        std::vector<double> outputs(cuda_tree->num_leaves());
        for (int i = 0; i < cuda_tree->num_leaves(); ++i) {
          outputs[i] = static_cast<double>(cuda_tree->LeafOutput(i));
        }
        outputs = Network::GlobalSum(&outputs);
        n_nozeroworker_perleaf = Network::GlobalSum(&n_nozeroworker_perleaf);
        for (int i = 0; i < cuda_tree->num_leaves(); ++i) {
          if (n_nozeroworker_perleaf[i] > 0) {
            cuda_tree->SetLeafOutput(i, outputs[i] / n_nozeroworker_perleaf[i]);
          }
        }
      }
      cuda_tree->SyncLeafOutputFromHostToCUDA();
    }
  }
}

void CUDASingleGPUTreeLearner::RenewTreeOutputVector(Tree* tree, const ObjectiveFunction* obj,
                                                     const double* train_score) const {
  if (tree->is_linear()) {
    CheckObjectiveFitsLinearTrees(obj);
  }
  CHECK(tree->is_cuda_tree());
  CUDATree* cuda_tree = reinterpret_cast<CUDATree*>(tree);
  if (obj != nullptr && obj->IsRenewTreeOutput() && cuda_tree->leaf_value_dim() > 1) {
    CHECK(boosting_on_cuda_);
    CHECK_LE(cuda_tree->num_leaves(), data_partition_->num_leaves());
    const bool needs_stable_leaf_order =
        (obj->GetCUDAWeights() != nullptr) ||
        (train_data_ != nullptr && LabelMetadata().weights() != nullptr) ||
        (obj->GetName() != nullptr && std::strcmp(obj->GetName(), "mape") == 0);
    EnsureObliviousPartitionMaterialized(/*force_row_order=*/needs_stable_leaf_order);
    cuda_data_partition_->EnsureLevelPartitioned();
    obj->RenewTreeOutputVectorCUDA(train_score,
                                   cuda_data_partition_->cuda_data_indices(),
                                   cuda_data_partition_->cuda_leaf_num_data(),
                                   cuda_data_partition_->cuda_leaf_data_start(),
                                   cuda_tree->num_leaves(),
                                   cuda_tree->leaf_value_dim(),
                                   cuda_tree->cuda_leaf_values_vec_ref(),
                                   cuda_tree->cuda_leaf_value_ref());
    cuda_tree->SyncLeafOutputFromCUDAToHost();
    // Empty leaves (symmetric oblivious splits) inherit the renewed output of their nearest populated ancestor.
    const int num_leaves = cuda_tree->num_leaves();
    const int dim = cuda_tree->leaf_value_dim();
    const vector_leaf_cpu::EmptyLeafAncestors empty_ancestors =
        vector_leaf_cpu::FindEmptyLeafAncestors(cuda_tree, leaf_num_data_.data());
    if (!empty_ancestors.empty()) {
      const size_t num_ancestors = empty_ancestors.ancestor_leaves.size();
      std::vector<double> ancestor_renewed(num_ancestors * static_cast<size_t>(dim), 0.0);
      std::vector<size_t> multi_slots;
      std::vector<data_size_t> multi_counts;
      for (size_t a = 0; a < num_ancestors; ++a) {
        const auto& desc_leaves = empty_ancestors.ancestor_leaves[a];
        if (desc_leaves.size() == 1) {
          const int src = desc_leaves[0];
          for (int t = 0; t < dim; ++t) {
            ancestor_renewed[a * static_cast<size_t>(dim) + static_cast<size_t>(t)] = cuda_tree->LeafOutput(src, t);
          }
        } else {
          data_size_t total = 0;
          for (const int dl : desc_leaves) {
            total += leaf_num_data_[static_cast<size_t>(dl)];
          }
          multi_slots.push_back(a);
          multi_counts.push_back(total);
        }
      }
      if (!multi_slots.empty()) {
        // Pack multi-descendant ancestors into batches with total rows <= num_data_ (the objective's scratch capacity).
        CUDAVector<data_size_t> d_ancestor_indices;
        CUDAVector<data_size_t> d_ancestor_counts;
        CUDAVector<data_size_t> d_ancestor_starts;
        CUDAVector<double> d_ancestor_out;
        const data_size_t* src_indices = cuda_data_partition_->cuda_data_indices();
        for (size_t begin = 0; begin < multi_slots.size();) {
          size_t end = begin;
          data_size_t batch_rows = 0;
          while (end < multi_slots.size() && (end == begin || batch_rows + multi_counts[end] <= num_data_)) {
            batch_rows += multi_counts[end];
            ++end;
          }
          const int batch_n = static_cast<int>(end - begin);
          if (d_ancestor_indices.Size() < static_cast<size_t>(batch_rows)) {
            d_ancestor_indices.ResizeDiscard(static_cast<size_t>(batch_rows));
          }
          std::vector<data_size_t> h_starts(static_cast<size_t>(batch_n), 0);
          std::vector<data_size_t> h_counts(static_cast<size_t>(batch_n), 0);
          data_size_t offset = 0;
          for (int b = 0; b < batch_n; ++b) {
            const size_t slot = multi_slots[begin + static_cast<size_t>(b)];
            h_starts[static_cast<size_t>(b)] = offset;
            data_size_t written = 0;
            for (const int dl : empty_ancestors.ancestor_leaves[slot]) {
              const data_size_t cnt = leaf_num_data_[static_cast<size_t>(dl)];
              if (cnt > 0) {
                CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
                    d_ancestor_indices.RawData() + offset + written,
                    src_indices + leaf_data_start_[static_cast<size_t>(dl)],
                    static_cast<size_t>(cnt) * sizeof(data_size_t),
                    cudaMemcpyDeviceToDevice, nullptr));
                written += cnt;
              }
            }
            cuda_data_partition_->SortRowIndicesInPlace(d_ancestor_indices.RawData() + offset, written, nullptr);
            h_counts[static_cast<size_t>(b)] = written;
            offset += written;
          }
          d_ancestor_counts.InitFromHostVector(h_counts);
          d_ancestor_starts.InitFromHostVector(h_starts);
          const size_t out_elems = static_cast<size_t>(batch_n) * static_cast<size_t>(dim);
          if (d_ancestor_out.Size() < out_elems) {
            d_ancestor_out.ResizeDiscard(out_elems);
          }
          obj->RenewTreeOutputVectorCUDA(train_score,
                                         d_ancestor_indices.RawDataReadOnly(),
                                         d_ancestor_counts.RawDataReadOnly(),
                                         d_ancestor_starts.RawDataReadOnly(),
                                         batch_n, dim, d_ancestor_out.RawData(), nullptr);
          std::vector<double> h_out(out_elems);
          CopyFromCUDADeviceToHost<double>(h_out.data(), d_ancestor_out.RawDataReadOnly(), out_elems, __FILE__,
                                           __LINE__);
          for (int b = 0; b < batch_n; ++b) {
            const size_t slot = multi_slots[begin + static_cast<size_t>(b)];
            std::copy_n(h_out.data() + static_cast<size_t>(b) * static_cast<size_t>(dim), dim,
                        ancestor_renewed.data() + slot * static_cast<size_t>(dim));
          }
          begin = end;
        }
      }
      for (int leaf = 0; leaf < num_leaves; ++leaf) {
        const int slot = empty_ancestors.leaf_slot[static_cast<size_t>(leaf)];
        if (slot >= 0) {
          for (int t = 0; t < dim; ++t) {
            cuda_tree->SetLeafOutput(
                leaf, t, ancestor_renewed[static_cast<size_t>(slot) * static_cast<size_t>(dim) +
                                          static_cast<size_t>(t)]);
          }
        }
      }
      cuda_tree->SyncLeafOutputFromHostToCUDA();
    }
  }
}

void LaunchAccumulateBreimanBinaryStatsCUDA(const data_size_t* data_indices,
                                            const data_size_t* leaf_data_start,
                                            const data_size_t* leaf_num_data,
                                            const label_t* labels,
                                            const label_t* weights,
                                            const uint8_t* row_mult,
                                            int num_leaves,
                                            double label_w_neg,
                                            double label_w_pos,
                                            cudaStream_t stream,
                                            double* out_stats);

void LaunchFinalizeBreimanBinaryLeavesCUDA(const double* stats,
                                           int num_leaves,
                                           double safe_prior,
                                           double safe_alpha,
                                           double inv_sig,
                                           cudaStream_t stream,
                                           double* out_leaf_values);

void LaunchRenewTreeOutputBreimanBinaryCUDA(const data_size_t* data_indices,
                                            const data_size_t* leaf_data_start,
                                            const data_size_t* leaf_num_data,
                                            const label_t* labels,
                                            const label_t* weights,
                                            const uint8_t* row_mult,
                                            int num_leaves,
                                            double safe_prior,
                                            double safe_alpha,
                                            double inv_sig,
                                            double label_w_neg,
                                            double label_w_pos,
                                            cudaStream_t stream,
                                            double* out_leaf_values);

void CUDASingleGPUTreeLearner::RenewTreeOutputBreimanBinary(Tree* tree,
                                                            const label_t* labels,
                                                            const label_t* weights,
                                                            const uint8_t* row_mult,
                                                            const double prior,
                                                            const double alpha,
                                                            const double sigmoid,
                                                            const double label_w_neg,
                                                            const double label_w_pos,
                                                            const data_size_t total_num_data,
                                                            const data_size_t* bag_indices,
                                                            const data_size_t bag_cnt,
                                                            const uint8_t* cuda_row_mult,
                                                            const Metadata* label_meta_override) const {
  if (tree == nullptr || labels == nullptr || tree->num_leaves() <= 0) {
    return;
  }
  auto matches_meta = [labels, weights](const Metadata* meta) -> bool {
    return meta != nullptr && labels == meta->label() &&
           (weights == nullptr || weights == meta->weights());
  };
  const Metadata* train_meta = (train_data_ != nullptr) ? &train_data_->metadata() : nullptr;
  const Metadata* label_meta = nullptr;
  if (matches_meta(label_meta_override)) {
    label_meta = label_meta_override;
  } else if (matches_meta(train_meta)) {
    label_meta = train_meta;
  } else if (matches_meta(label_metadata_)) {
    label_meta = label_metadata_;
  }
  if (cuda_wide_tree_learner_ != nullptr) {
    cuda_wide_tree_learner_->RenewTreeOutputBreimanBinary(
        tree, labels, weights, row_mult, prior, alpha, sigmoid,
        label_w_neg, label_w_pos, total_num_data, bag_indices, bag_cnt, cuda_row_mult, label_meta);
    return;
  }
  EnsureObliviousPartitionMaterialized();
  CHECK(tree->is_cuda_tree());
  CUDATree* cuda_tree = reinterpret_cast<CUDATree*>(tree);
  const int n_leaves = cuda_tree->num_leaves();
  const double safe_prior = std::min(1.0 - 1e-6, std::max(1e-6, prior));
  const double safe_alpha = std::max(0.0, alpha);
  const double inv_sig = (std::fabs(sigmoid) > kEpsilon) ? (1.0 / sigmoid) : 1.0;

  cuda_data_partition_->EnsureLevelPartitioned();

  const CUDAMetadata* cuda_meta =
      (label_meta != nullptr) ? label_meta->cuda_metadata() : nullptr;
  const label_t* d_labels = (cuda_meta != nullptr) ? cuda_meta->cuda_label() : nullptr;
  const label_t* d_weights =
      (weights != nullptr && cuda_meta != nullptr) ? cuda_meta->cuda_weights() : nullptr;
  const bool weights_ready = (weights == nullptr || d_weights != nullptr);
  const bool row_mult_ready = (row_mult == nullptr || cuda_row_mult != nullptr);
  if (d_labels != nullptr && weights_ready && row_mult_ready &&
      total_num_data == num_data_ && Network::num_machines() <= 1 &&
      cuda_tree->cuda_leaf_value_ref() != nullptr) {
    const cudaStream_t stream = multiclass_exec_stream();
#ifdef USE_NCCL
    if (nccl_communicator_ != nullptr) {
      CUDAVector<double> d_stats(static_cast<size_t>(2 * n_leaves));
      LaunchAccumulateBreimanBinaryStatsCUDA(
          cuda_data_partition_->cuda_data_indices(),
          cuda_data_partition_->cuda_leaf_data_start(),
          cuda_data_partition_->cuda_leaf_num_data(),
          d_labels, d_weights, cuda_row_mult, n_leaves,
          label_w_neg, label_w_pos, stream, d_stats.RawData());
      NCCLAllReduce<double>(d_stats.RawDataReadOnly(), d_stats.RawData(),
                            static_cast<size_t>(2 * n_leaves), ncclFloat64, ncclSum,
                            nccl_communicator_, stream);
      LaunchFinalizeBreimanBinaryLeavesCUDA(
          d_stats.RawDataReadOnly(), n_leaves, safe_prior, safe_alpha, inv_sig,
          stream, cuda_tree->cuda_leaf_value_ref());
      if (stream != nullptr) {
        cuda_tree->SyncLeafValuesToHostOnStream(stream);
        SynchronizeCUDAStream(stream, __FILE__, __LINE__);
      } else {
        cuda_tree->SyncLeafOutputFromCUDAToHost();
      }
      return;
    }
#endif  // USE_NCCL
    if (nccl_communicator_ == nullptr) {
      LaunchRenewTreeOutputBreimanBinaryCUDA(
          cuda_data_partition_->cuda_data_indices(),
          cuda_data_partition_->cuda_leaf_data_start(),
          cuda_data_partition_->cuda_leaf_num_data(),
          d_labels, d_weights, cuda_row_mult, n_leaves,
          safe_prior, safe_alpha, inv_sig, label_w_neg, label_w_pos,
          stream, cuda_tree->cuda_leaf_value_ref());
      if (stream != nullptr) {
        cuda_tree->SyncLeafValuesToHostOnStream(stream);
        SynchronizeCUDAStream(stream, __FILE__, __LINE__);
      } else {
        cuda_tree->SyncLeafOutputFromCUDAToHost();
      }
      return;
    }
  }

  std::vector<uint8_t> h_row_mult_fallback;
  if (row_mult == nullptr && cuda_row_mult != nullptr && total_num_data > 0) {
    h_row_mult_fallback.resize(static_cast<size_t>(total_num_data));
    CopyFromCUDADeviceToHost<uint8_t>(h_row_mult_fallback.data(), cuda_row_mult,
                                      static_cast<size_t>(total_num_data), __FILE__, __LINE__);
    row_mult = h_row_mult_fallback.data();
  }

  std::vector<data_size_t> h_starts(static_cast<size_t>(n_leaves), 0);
  std::vector<data_size_t> h_counts(static_cast<size_t>(n_leaves), 0);
  CopyFromCUDADeviceToHost<data_size_t>(h_starts.data(), cuda_data_partition_->cuda_leaf_data_start(),
                                        static_cast<size_t>(n_leaves), __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<data_size_t>(h_counts.data(), cuda_data_partition_->cuda_leaf_num_data(),
                                        static_cast<size_t>(n_leaves), __FILE__, __LINE__);
  data_size_t part_cnt = 0;
  for (int l = 0; l < n_leaves; ++l) {
    part_cnt = std::max(part_cnt, h_starts[static_cast<size_t>(l)] + h_counts[static_cast<size_t>(l)]);
  }
  std::vector<data_size_t> h_indices(static_cast<size_t>(std::max<data_size_t>(0, part_cnt)));
  if (part_cnt > 0) {
    CopyFromCUDADeviceToHost<data_size_t>(h_indices.data(), cuda_data_partition_->cuda_data_indices(),
                                          h_indices.size(), __FILE__, __LINE__);
  }

  const data_size_t* bag_mapper = nullptr;
  if (total_num_data != num_data_ && bag_indices != nullptr) {
    CHECK_EQ(bag_cnt, num_data_);
    bag_mapper = bag_indices;
  }

  std::vector<double> sum_wy(static_cast<size_t>(n_leaves), 0.0);
  std::vector<double> sum_w(static_cast<size_t>(n_leaves), 0.0);
  for (int l = 0; l < n_leaves; ++l) {
    const data_size_t start = h_starts[static_cast<size_t>(l)];
    const data_size_t cnt = h_counts[static_cast<size_t>(l)];
    double l_wy = 0.0;
    double l_w = 0.0;
    for (data_size_t j = 0; j < cnt; ++j) {
      const data_size_t raw_idx = h_indices[static_cast<size_t>(start + j)];
      const data_size_t r = (bag_mapper != nullptr) ? bag_mapper[raw_idx] : raw_idx;
      const uint8_t rm = (row_mult != nullptr) ? row_mult[r] : 1u;
      if (rm == 0u) {
        continue;
      }
      const bool is_pos = (labels[r] > 0);
      double w = (weights != nullptr) ? static_cast<double>(weights[r]) : 1.0;
      if (rm > 1u) {
        w *= static_cast<double>(rm);
      }
      w *= is_pos ? label_w_pos : label_w_neg;
      if (w <= 0.0) {
        continue;
      }
      l_w += w;
      if (is_pos) {
        l_wy += w;
      }
    }
    sum_wy[static_cast<size_t>(l)] = l_wy;
    sum_w[static_cast<size_t>(l)] = l_w;
  }
#ifdef USE_NCCL
  if (nccl_communicator_ != nullptr) {
    std::vector<double> packed(static_cast<size_t>(2 * n_leaves), 0.0);
    for (int l = 0; l < n_leaves; ++l) {
      packed[static_cast<size_t>(l)] = sum_wy[static_cast<size_t>(l)];
      packed[static_cast<size_t>(n_leaves + l)] = sum_w[static_cast<size_t>(l)];
    }
    CUDAVector<double> d_packed(packed.size());
    CopyFromHostToCUDADevice<double>(d_packed.RawData(), packed.data(), packed.size(), __FILE__, __LINE__);
    NCCLAllReduce<double>(d_packed.RawDataReadOnly(), d_packed.RawData(), packed.size(), ncclFloat64, ncclSum, nccl_communicator_, nullptr);
    CopyFromCUDADeviceToHost<double>(packed.data(), d_packed.RawDataReadOnly(), packed.size(), __FILE__, __LINE__);
    for (int l = 0; l < n_leaves; ++l) {
      sum_wy[static_cast<size_t>(l)] = packed[static_cast<size_t>(l)];
      sum_w[static_cast<size_t>(l)] = packed[static_cast<size_t>(n_leaves + l)];
    }
  }
#endif  // USE_NCCL
  if (Network::num_machines() > 1) {
    sum_wy = Network::GlobalSum(&sum_wy);
    sum_w = Network::GlobalSum(&sum_w);
  }
  for (int l = 0; l < n_leaves; ++l) {
    const double denom = sum_w[static_cast<size_t>(l)] + safe_alpha;
    const double p_hat = (denom > 0.0) ? ((sum_wy[static_cast<size_t>(l)] + safe_alpha * safe_prior) / denom) : safe_prior;
    const double p_clamped = std::min(1.0 - 1e-6, std::max(1e-6, p_hat));
    cuda_tree->SetLeafOutput(l, std::log(p_clamped / (1.0 - p_clamped)) * inv_sig);
  }
  cuda_tree->SyncLeafOutputFromHostToCUDA();
}

void LaunchComputePGBMLeafVarianceCUDA(const score_t* gradients,
                                       const score_t* hessians,
                                       const label_t* weights,
                                       const data_size_t* data_indices,
                                       const data_size_t* leaf_data_start,
                                       const data_size_t* leaf_num_data,
                                       int num_leaves,
                                       double lambda_l2,
                                       cudaStream_t stream,
#ifdef USE_NCCL
                                       double* out_host_leaf_var,
                                       ncclComm_t nccl_comm = nullptr);
#else
                                       double* out_host_leaf_var);
#endif  // USE_NCCL

void CUDASingleGPUTreeLearner::ComputePGBMLeafVariance(Tree* tree) const {
  if (tree == nullptr || tree->num_leaves() <= 0 || gradients_ == nullptr || hessians_ == nullptr) {
    return;
  }
  const int n_leaves = tree->num_leaves();
  std::vector<double> leaf_var(static_cast<size_t>(n_leaves), 0.0);
  if (n_leaves <= 0 || cuda_data_partition_ == nullptr) {
    tree->SetLeafVar(std::move(leaf_var));
    return;
  }
  EnsureObliviousPartitionMaterialized();
  cuda_data_partition_->EnsureLevelPartitioned();
  const label_t* cuda_weights = nullptr;
  if (train_data_ != nullptr && train_data_->metadata().weights() != nullptr &&
      train_data_->metadata().cuda_metadata() != nullptr) {
    cuda_weights = train_data_->metadata().cuda_metadata()->cuda_weights();
  }
  cudaStream_t stream = multiclass_exec_stream();
  LaunchComputePGBMLeafVarianceCUDA(
      gradients_, hessians_, cuda_weights,
      cuda_data_partition_->cuda_data_indices(),
      cuda_data_partition_->cuda_leaf_data_start(),
      cuda_data_partition_->cuda_leaf_num_data(),
#ifdef USE_NCCL
      n_leaves, config_->lambda_l2, stream, leaf_var.data(), nccl_communicator_);
#else
      n_leaves, config_->lambda_l2, stream, leaf_var.data());
#endif  // USE_NCCL
  tree->SetLeafVar(std::move(leaf_var));
}

Tree* CUDASingleGPUTreeLearner::FitByExistingTree(const Tree* old_tree, const score_t* gradients, const score_t* hessians) const {
  EnsureObliviousPartitionMaterialized();
  std::unique_ptr<CUDATree> cuda_tree(new CUDATree(old_tree));
  const int num_leaves = cuda_tree->num_leaves();
  const cudaStream_t exec_stream = multiclass_exec_stream();
  const size_t num_leaves_sz = static_cast<size_t>(std::max(0, num_leaves));
  size_t required_buffer_size = num_leaves_sz;
  if (!config_->deterministic && num_leaves > 2048 && refit_num_data_ > 0) {
    const int num_block =
        (refit_num_data_ + CUDA_SINGLE_GPU_TREE_LEARNER_BLOCK_SIZE - 1) / CUDA_SINGLE_GPU_TREE_LEARNER_BLOCK_SIZE;
    required_buffer_size *= static_cast<size_t>(num_block + 1);
  }
  if (required_buffer_size > cuda_leaf_gradient_stat_buffer_.Size()) {
    cuda_leaf_gradient_stat_buffer_.ResizeDiscard(required_buffer_size);
  }
  if (required_buffer_size > cuda_leaf_hessian_stat_buffer_.Size()) {
    cuda_leaf_hessian_stat_buffer_.ResizeDiscard(required_buffer_size);
  }
  if (num_leaves_sz > cuda_leaf_count_stat_buffer_.Size()) {
    cuda_leaf_count_stat_buffer_.ResizeDiscard(num_leaves_sz);
  }
  if (config_->deterministic && num_leaves > 0) {
    const size_t exact_needed = 2 * num_leaves_sz * static_cast<size_t>(ExactSumTraits<score_t>::kDigits);
    const size_t nonfin_needed = 2 * num_leaves_sz;
    if (exact_needed > cuda_refit_exact_buffer_.Size()) {
      cuda_refit_exact_buffer_.ResizeDiscard(exact_needed);
    }
    if (nonfin_needed > cuda_refit_nonfin_buffer_.Size()) {
      cuda_refit_nonfin_buffer_.ResizeDiscard(nonfin_needed);
    }
    if (exec_stream != nullptr) {
      SetCUDAMemoryAsync<ExactSumDigit>(cuda_refit_exact_buffer_.RawData(), 0, exact_needed,
                                        exec_stream, __FILE__, __LINE__);
      SetCUDAMemoryAsync<unsigned int>(cuda_refit_nonfin_buffer_.RawData(), 0, nonfin_needed,
                                       exec_stream, __FILE__, __LINE__);
      SetCUDAMemoryAsync<data_size_t>(cuda_leaf_count_stat_buffer_.RawData(), 0, num_leaves_sz,
                                      exec_stream, __FILE__, __LINE__);
      if (refit_num_data_ <= 0) {
        SetCUDAMemoryAsync<double>(cuda_leaf_gradient_stat_buffer_.RawData(), 0, num_leaves_sz,
                                   exec_stream, __FILE__, __LINE__);
        SetCUDAMemoryAsync<double>(cuda_leaf_hessian_stat_buffer_.RawData(), 0, num_leaves_sz,
                                   exec_stream, __FILE__, __LINE__);
      }
    } else {
      SetCUDAMemory<ExactSumDigit>(cuda_refit_exact_buffer_.RawData(), 0, exact_needed, __FILE__, __LINE__);
      SetCUDAMemory<unsigned int>(cuda_refit_nonfin_buffer_.RawData(), 0, nonfin_needed, __FILE__, __LINE__);
      SetCUDAMemory<data_size_t>(cuda_leaf_count_stat_buffer_.RawData(), 0, num_leaves_sz, __FILE__, __LINE__);
      if (refit_num_data_ <= 0) {
        SetCUDAMemory<double>(cuda_leaf_gradient_stat_buffer_.RawData(), 0, num_leaves_sz, __FILE__, __LINE__);
        SetCUDAMemory<double>(cuda_leaf_hessian_stat_buffer_.RawData(), 0, num_leaves_sz, __FILE__, __LINE__);
      }
    }
  } else if (num_leaves > 0) {
    if (exec_stream != nullptr) {
      SetCUDAMemoryAsync<double>(cuda_leaf_gradient_stat_buffer_.RawData(), 0,
                                 static_cast<size_t>(num_leaves), exec_stream, __FILE__, __LINE__);
      SetCUDAMemoryAsync<double>(cuda_leaf_hessian_stat_buffer_.RawData(), 0,
                                 static_cast<size_t>(num_leaves), exec_stream, __FILE__, __LINE__);
      SetCUDAMemoryAsync<data_size_t>(cuda_leaf_count_stat_buffer_.RawData(), 0,
                                      static_cast<size_t>(num_leaves), exec_stream, __FILE__, __LINE__);
    } else {
      SetCUDAMemory<double>(cuda_leaf_gradient_stat_buffer_.RawData(), 0,
                            static_cast<size_t>(num_leaves), __FILE__, __LINE__);
      SetCUDAMemory<double>(cuda_leaf_hessian_stat_buffer_.RawData(), 0,
                            static_cast<size_t>(num_leaves), __FILE__, __LINE__);
      SetCUDAMemory<data_size_t>(cuda_leaf_count_stat_buffer_.RawData(), 0,
                                 static_cast<size_t>(num_leaves), __FILE__, __LINE__);
    }
  }
  cuda_data_partition_->EnsureLevelPartitioned();  // cuda_plan key final_map_only: reads the leaf windows
  EnsureLeafMapMaterialized();
  // the device reduces the per-leaf gradient/hessian sums and row counts of the refit rows; the leaf outputs (L1,
  // max_delta_step, path smoothing toward the parent node's output, decay) are the CPU learner's, on the host
  LaunchReduceLeafStatKernel(gradients, hessians, num_leaves, refit_num_data_);
#ifdef USE_NCCL
  if (nccl_communicator_ != nullptr && num_leaves > 0) {
    NCCLAllReduce<double>(cuda_leaf_gradient_stat_buffer_.RawDataReadOnly(),
                          cuda_leaf_gradient_stat_buffer_.RawData(),
                          static_cast<size_t>(num_leaves), ncclFloat64, ncclSum, nccl_communicator_, exec_stream);
    NCCLAllReduce<double>(cuda_leaf_hessian_stat_buffer_.RawDataReadOnly(),
                          cuda_leaf_hessian_stat_buffer_.RawData(),
                          static_cast<size_t>(num_leaves), ncclFloat64, ncclSum, nccl_communicator_, exec_stream);
    const ncclDataType_t ds_type = (sizeof(data_size_t) == 4) ? ncclInt32 : ncclInt64;
    NCCLAllReduce<data_size_t>(cuda_leaf_count_stat_buffer_.RawDataReadOnly(),
                               cuda_leaf_count_stat_buffer_.RawData(),
                               static_cast<size_t>(num_leaves), ds_type, ncclSum, nccl_communicator_, exec_stream);
  }
#endif  // USE_NCCL
  std::vector<double> leaf_sum_grad(num_leaves, 0.0);
  std::vector<double> leaf_sum_hess(num_leaves, 0.0);
  std::vector<data_size_t> leaf_cnt(num_leaves, 0);
  if (num_leaves > 0) {
    if (exec_stream != nullptr) {
      CopyFromCUDADeviceToHostAsync<double>(leaf_sum_grad.data(), cuda_leaf_gradient_stat_buffer_.RawData(),
                                            static_cast<size_t>(num_leaves), exec_stream, __FILE__, __LINE__);
      CopyFromCUDADeviceToHostAsync<double>(leaf_sum_hess.data(), cuda_leaf_hessian_stat_buffer_.RawData(),
                                            static_cast<size_t>(num_leaves), exec_stream, __FILE__, __LINE__);
      CopyFromCUDADeviceToHostAsync<data_size_t>(leaf_cnt.data(), cuda_leaf_count_stat_buffer_.RawData(),
                                                 static_cast<size_t>(num_leaves), exec_stream, __FILE__, __LINE__);
      SynchronizeCUDAStream(exec_stream, __FILE__, __LINE__);
    } else {
      CopyFromCUDADeviceToHost<double>(leaf_sum_grad.data(), cuda_leaf_gradient_stat_buffer_.RawData(),
                                       static_cast<size_t>(num_leaves), __FILE__, __LINE__);
      CopyFromCUDADeviceToHost<double>(leaf_sum_hess.data(), cuda_leaf_hessian_stat_buffer_.RawData(),
                                       static_cast<size_t>(num_leaves), __FILE__, __LINE__);
      CopyFromCUDADeviceToHost<data_size_t>(leaf_cnt.data(), cuda_leaf_count_stat_buffer_.RawData(),
                                            static_cast<size_t>(num_leaves), __FILE__, __LINE__);
    }
  }
  for (double& h : leaf_sum_hess) {
    h += kEpsilon;  // the CPU refit's hessian sums start at kEpsilon
  }
  SetRefitLeafOutputs(cuda_tree.get(), leaf_sum_grad, leaf_sum_hess, leaf_cnt);
  cuda_tree->SyncLeafOutputFromHostToCUDA();
  return cuda_tree.release();
}

Tree* CUDASingleGPUTreeLearner::FitByExistingTree(const Tree* old_tree, const std::vector<int>& leaf_pred,
                                                  const score_t* gradients, const score_t* hessians) const {
  PrepareResetByLeafPred();
  cuda_data_partition_->ResetByLeafPred(leaf_pred, old_tree->num_leaves());
  refit_num_data_ = static_cast<data_size_t>(leaf_pred.size());
  return FitByPartition(old_tree, &leaf_pred, gradients, hessians);
}

bool RefitLeavesFitOnDevice(size_t num_values) {
  size_t free_bytes = 0, total_bytes = 0;
  CUDASUCCESS_OR_FATAL(QueryAvailableGPUMemory(&free_bytes, &total_bytes));
  const int64_t cap_mib = FalcataDebug().vramfree_mib;
  if (cap_mib >= 0) {
    free_bytes = std::min(free_bytes, static_cast<size_t>(cap_mib) << 20);
  }
  const bool fits = num_values * sizeof(int) <= free_bytes / 2;
  Log::Debug("Refit leaves (%zu MiB, %zu MiB of device memory free): %s", (num_values * sizeof(int)) >> 20,
             free_bytes >> 20, fits ? "kept on the device" : "read from the host");
  return fits;
}

Tree* CUDASingleGPUTreeLearner::FitBySharedLeaves(const Tree* old_tree, RefitLeaves* leaves, int tree_index,
                                                  const score_t* gradients, const score_t* hessians) const {
  const std::vector<int>* column = leaves->columns.empty() ? nullptr : &leaves->columns[tree_index];
  if (leaves->device_leaves == nullptr && !leaves->device_decided) {
    // upload each tree's leaves once for all targets, if they fit well: the refit itself needs little more memory
    leaves->device_decided = true;
    const size_t num_values = leaves->num_data * leaves->num_trees;
    if (RefitLeavesFitOnDevice(num_values)) {
      auto device_leaves = std::make_shared<CUDAVector<int>>();
      device_leaves->Resize(num_values);
      leaves->device_leaves = device_leaves->RawData();
      leaves->device_owner = device_leaves;
      leaves->device_tree_stride = leaves->num_data;
      leaves->device_row_stride = 1;
      leaves->uploaded.assign(leaves->num_trees, 0);
    }
  }
  if (leaves->device_leaves == nullptr) {
    CHECK(column != nullptr);
    return FitByExistingTree(old_tree, *column, gradients, hessians);
  }
  int* device_leaves = leaves->device_leaves + static_cast<size_t>(tree_index) * leaves->device_tree_stride;
  if (!leaves->uploaded.empty() && !leaves->uploaded[tree_index]) {
    CopyFromHostToCUDADevice<int>(device_leaves, column->data(), column->size(), __FILE__, __LINE__);
    leaves->uploaded[tree_index] = 1;
  }
  PrepareResetByLeafPred();
  cuda_data_partition_->ResetByDeviceLeafPred(device_leaves, leaves->device_row_stride,
                                              static_cast<data_size_t>(leaves->num_data), old_tree->num_leaves());
  refit_num_data_ = static_cast<data_size_t>(leaves->num_data);
  return FitByPartition(old_tree, column, gradients, hessians);
}

void CUDASingleGPUTreeLearner::PrepareResetByLeafPred() const {
  if (cuda_data_partition_ == nullptr) {
    Log::Fatal("The wide CUDA learner (split_select_weights, always_split_variables, feature_groups or "
               "wide_bynode_histograms) does not support refitting; refit without these parameters or use device_type=cpu");
  }
  // ResetByLeafPred replaces only the map; smoothed refit can still read the prior index bytes.
  cuda_honest_est_active_ = false;
  seq_eval_deferred_leaf_map_ = false;
  seq_eval_deferred_num_leaves_ = 0;
  oblivious_partition_deferred_ = false;
  oblivious_partition_num_leaves_ = 0;
  cuda_data_partition_->EnsureLevelPartitioned();
}

Tree* CUDASingleGPUTreeLearner::FitByPartition(const Tree* old_tree, const std::vector<int>* leaf_pred,
                                               const score_t* gradients, const score_t* hessians) const {
  Tree* tree = FitByExistingTree(old_tree, gradients, hessians);
  // a linear tree's prediction is its leaf model, so the refit replaces that too (as the CPU LinearTreeLearner)
  last_tree_is_linear_ = false;
  if (config_->linear_tree && old_tree->is_linear()) {
    CHECK(leaf_pred != nullptr);
    RefitLinearCUDA(static_cast<CUDATree*>(tree), *old_tree, *leaf_pred, gradients, hessians);
    last_tree_is_linear_ = true;
  }
  // ResetByLeafPred / ResetByDeviceLeafPred only populated the row -> leaf map; defer per-leaf index window
  // materialization so post-refit consumers (e.g. RenewTreeOutputBreimanBinary) get exact leaf windows on demand
  // while ordinary refits pay zero PartitionFromLeafMap overhead.
  oblivious_partition_deferred_ = true;
  oblivious_partition_num_leaves_ = tree->num_leaves();
  return tree;
}


void CUDASingleGPUTreeLearner::ConstructBitsetForCategoricalSplit(
  const CUDASplitInfo* best_split_info) {
  LaunchConstructBitsetForCategoricalSplitKernel(best_split_info);
}

void CUDASingleGPUTreeLearner::AllocateBitset() {
  has_categorical_feature_ = false;
  categorical_bin_offsets_.clear();
  categorical_bin_offsets_.push_back(0);
  categorical_bin_to_value_.clear();
  for (int i = 0; i < train_data_->num_features(); ++i) {
    const BinMapper* bin_mapper = train_data_->FeatureBinMapper(i);
    if (bin_mapper->bin_type() == BinType::CategoricalBin) {
      has_categorical_feature_ = true;
      break;
    }
  }
  if (has_categorical_feature_) {
    int max_cat_value = 0;
    int max_cat_num_bin = 0;
    for (int i = 0; i < train_data_->num_features(); ++i) {
      const BinMapper* bin_mapper = train_data_->FeatureBinMapper(i);
      if (bin_mapper->bin_type() == BinType::CategoricalBin) {
        max_cat_value = std::max(bin_mapper->MaxCatValue(), max_cat_value);
        max_cat_num_bin = std::max(bin_mapper->num_bin(), max_cat_num_bin);
      }
    }
    // at least one word, also when there are NaN's in the categorical values; a split holding the value max_cat_value needs word max_cat_value / 32, so max_cat_value / 32 + 1 words: the
    // former (max_cat_value + 31) / 32 was one word short when max_cat_value is a positive multiple of 32, and the
    // level bitset kernel then wrote that word into the next split's slab region (or past the slab)
    const size_t cuda_bitset_max_size = static_cast<size_t>(std::max(max_cat_value, 0)) / 32 + 1;
    const size_t cuda_bitset_inner_max_size = std::max(static_cast<size_t>((max_cat_num_bin + 31) / 32), static_cast<size_t>(1));
    batch_cat_bitset_stride_ = cuda_bitset_max_size;
    batch_cat_bitset_inner_stride_ = cuda_bitset_inner_max_size;
    cuda_bitset_.ResizeDiscard(cuda_bitset_max_size);
    cuda_bitset_inner_.ResizeDiscard(cuda_bitset_inner_max_size);
    // presize the trees' categorical record buffers to the per-tree bound (num_leaves - 1 categorical splits of
    // at most the per-split bitset words), capped at 1 MiB each; past the cap they grow by doubling
    const size_t max_cat_splits = static_cast<size_t>(std::max(config_->num_leaves - 1, 1));
    const size_t kCatArenaReserveCapWords = static_cast<size_t>(1) << 18;
    cuda_tree_cat_arena_.bitset.Reserve(std::min(max_cat_splits * cuda_bitset_max_size, kCatArenaReserveCapWords));
    cuda_tree_cat_arena_.bitset_inner.Reserve(
      std::min(max_cat_splits * cuda_bitset_inner_max_size, kCatArenaReserveCapWords));
    const int max_cat_in_split = std::max(1, max_cat_num_bin / 2);
    const int num_blocks = (max_cat_in_split + CUDA_SINGLE_GPU_TREE_LEARNER_BLOCK_SIZE - 1) / CUDA_SINGLE_GPU_TREE_LEARNER_BLOCK_SIZE;
    cuda_block_bitset_len_buffer_.ResizeDiscard(static_cast<size_t>(num_blocks));

    for (int i = 0; i < train_data_->num_features(); ++i) {
      const BinMapper* bin_mapper = train_data_->FeatureBinMapper(i);
      if (bin_mapper->bin_type() == BinType::CategoricalBin) {
        categorical_bin_offsets_.push_back(bin_mapper->num_bin());
      } else {
        categorical_bin_offsets_.push_back(0);
      }
    }
    for (size_t i = 1; i < categorical_bin_offsets_.size(); ++i) {
      categorical_bin_offsets_[i] += categorical_bin_offsets_[i - 1];
    }
    categorical_bin_to_value_.resize(categorical_bin_offsets_.back(), 0);
    for (int i = 0; i < train_data_->num_features(); ++i) {
      const BinMapper* bin_mapper = train_data_->FeatureBinMapper(i);
      if (bin_mapper->bin_type() == BinType::CategoricalBin) {
        const int offset = categorical_bin_offsets_[i];
        for (int bin = 0; bin < bin_mapper->num_bin(); ++bin) {
          categorical_bin_to_value_[offset + bin] = static_cast<int>(bin_mapper->BinToValue(bin));
        }
      }
    }
    cuda_categorical_bin_offsets_.InitFromHostVector(categorical_bin_offsets_);
    cuda_categorical_bin_to_value_.InitFromHostVector(categorical_bin_to_value_);
  } else {
    cuda_bitset_.Clear();
    cuda_bitset_inner_.Clear();
    cuda_block_bitset_len_buffer_.Clear();
    cuda_categorical_bin_offsets_.Clear();
    cuda_categorical_bin_to_value_.Clear();
  }
  cuda_bitset_len_ = 0;
  cuda_bitset_inner_len_ = 0;
}

void CUDASingleGPUTreeLearner::ResetAfterFailedFirstIter() {
  SerialTreeLearner::ResetAfterFailedFirstIter();
  if (cuda_gradient_discretizer_ != nullptr) {
    cuda_gradient_discretizer_->ResetState();
  }
  if (cuda_best_split_finder_ != nullptr) {
    cuda_best_split_finder_->SetExtraTreeCounter(0);
  }
  tree_count_ = 0;
  bynode_tree_count_ = 0;
  vec_sketch_iter_ = 0;
  cuda_oblivious_tree_counter_ = 0;
  cuda_sparse_oblique_tree_counter_ = 0;
  cuda_honest_tree_counter_ = 0;
  has_next_tree_feature_sample_ = false;
  InvalidatePrefillMeta();
  force_classic_growth_once_ = false;
  reuse_discretized_gradients_once_ = false;
}

void CUDASingleGPUTreeLearner::AbortedTreeReset() {
  // what the next tree would otherwise take from the last completed one: every histogram slot zeroed (as after
  // Init), the count scratch zeroed, no selective-growth peak or pending readback carried over
  SynchronizeCUDADevice(__FILE__, __LINE__);  // the aborted tree's kernels finish before the next tree's zeroing
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  if (device_bynode_active_) {
    EndDeviceBynode();
  }
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
  InvalidatePrefillMeta();
  // If a validated completion was published before a later error, consume it before scratch is reused.
  // Failures before publication never create a pending receipt; BeforeTrain replaces the root assignment.
#ifdef FALCATA_WHOLE_MAP_ONLY_FAULT_TEST
  WholeMapOnlyFaultCheckpoint(this, WholeMapOnlyFaultPoint::BeforeRecoveryRepair);
#endif
  cuda_data_partition_->EnsureLevelPartitioned();
#ifdef FALCATA_WHOLE_MAP_ONLY_FAULT_TEST
  WholeMapOnlyFaultCheckpoint(this, WholeMapOnlyFaultPoint::AfterRecoveryRepair);
#endif
  cuda_histogram_constructor_->SetNumDirtyLeaves(-1);
  cuda_histogram_constructor_->MarkCountScratchDirty();
  sel_last_peak_ = 0;
  hybrid_map_final_written_ = false;
  hybrid_map_early_written_ = false;
  hybrid_map_early_num_leaves_ = 0;
  hybrid_map_early_pending_ = false;
  prefetched_tree_num_leaves_ = 0;
  prefetched_tree_counts_ = false;
#ifdef FALCATA_WHOLE_MAP_ONLY_FAULT_TEST
  WholeMapOnlyFaultCheckpoint(this, WholeMapOnlyFaultPoint::RecoveryCleared);
#endif
}

void CUDASingleGPUTreeLearner::MaybeInjectTreeFailure(const int num_leaves) {
  // test hook (FALCATA_TEST_FOREST_ABORT_TREE=n): the n-th tree (0-based) the booster's learner grows in forest
  // mode fails once it has at least 4 leaves, as a device-memory failure inside a tree would
  static const int inject_tree = [] {
    const char* v = std::getenv("FALCATA_TEST_FOREST_ABORT_TREE");
    return v != nullptr ? std::atoi(v) : -1;
  }();
  if (inject_tree < 0 || !forest_slot_ || forest_private_column_view_ || num_leaves < 4 || injected_tree_failure_ ||
      forest_main_trees_started_ - 1 != inject_tree) {
    return;
  }
  injected_tree_failure_ = true;
  throw std::runtime_error("[CUDA] out of memory allocating 0.00 GiB (injected inside a tree for a test)");
}

const CUDACountHistCodes* CUDASingleGPUTreeLearner::CountHistCodesForTree() {
  // cuda_plan key forest_count_hist (docs/design/forest-count-histograms.md): a random forest's constant gradient
  // array of a qualifying objective, on the deterministic construct's path, whose values pass the exactness check
  if (!FalcataPlan::Get().forest_count_hist || count_hist_cache_ == nullptr ||
      config_->boosting != std::string("rf")) {
    return nullptr;
  }
  const std::string& objective = config_->objective;
  std::string why;
  if (objective != "binary" && objective != "multiclass" && objective != "multiclassova" && objective != "regression") {
    why = "objective " + objective;
  } else if (!boosting_on_cuda_) {
    why = "host objective";
  } else if (config_->use_quantized_grad) {
    why = "quantized gradients";
  } else if (config_->data_sample_strategy == std::string("goss") ||
             config_->data_sample_strategy == std::string("mvs")) {
    why = config_->data_sample_strategy;
  } else if (train_data_->metadata().weights() != nullptr) {
    why = "weights";
  } else if (nccl_communicator_ != nullptr || vec_num_targets_ > 1) {
    why = "multi-GPU or vector leaves";
  } else if (NonquantDeviceTreeShape()) {
    why = "device tree";
  } else if (!cuda_histogram_constructor_->CountConstructSupported()) {
    why = "construct (sparse, large-bin partition, fp32 histograms or the shared table)";
  }
  const CUDACountHistCodes* codes = nullptr;
  if (why.empty()) {
    codes = count_hist_cache_->Get(gradients_, hessians_, num_data_, &why);
  }
  if (FalcataDebug().diag && !count_hist_logged_) {
    count_hist_logged_ = true;
    fprintf(stderr, "[count-hist-diag] %s%s\n", codes != nullptr ? "count construct" : "deterministic construct: ",
            codes != nullptr ? "" : why.c_str());
  }
  return codes;
}

void CUDASingleGPUTreeLearner::ResetBoostingOnGPU(const bool boosting_on_cuda) {
  boosting_on_cuda_ = boosting_on_cuda;
  if (cuda_wide_tree_learner_ != nullptr) return;
  cuda_gradients_.Clear();
  cuda_hessians_.Clear();
  if (!boosting_on_cuda_) {
    const size_t grad_planes = static_cast<size_t>(
        std::max(1, vec_full_targets_ > 1 ? vec_full_targets_ : vec_num_targets_));
    cuda_gradients_.Resize(static_cast<size_t>(num_data_) * grad_planes);
    cuda_hessians_.Resize(static_cast<size_t>(num_data_) * grad_planes);
  }
}

void CUDASingleGPUTreeLearner::DrawKeyedNodeMask(const int leaf, int8_t* out, std::vector<int>* inner_features) {
  col_sampler_.GetByNodeKeyed(bynode_node_key_[leaf], out, inner_features,
                              col_sampler_.level_sampling() ? col_sampler_.node_depth(leaf) : 0);
  if (FalcataDebug().bynode) {
    if (static_cast<int>(debug_bynode_masks_.size()) < config_->num_leaves + 2) {
      debug_bynode_masks_.resize(static_cast<size_t>(config_->num_leaves) + 2);
    }
    debug_bynode_masks_[leaf].assign(out, out + train_data_->num_features());
  }
}

void CUDASingleGPUTreeLearner::UploadLevelNodeMasks(const std::vector<int>& leaves) {
  if (!bynode_level_masks_) {
    return;
  }
  bynode_level_leaves_.clear();
  for (const int leaf : leaves) {
    if (leaf >= 0) {
      bynode_level_leaves_.push_back(leaf);
    }
  }
  if (bynode_level_leaves_.empty()) {
    return;
  }
  const size_t num_features = static_cast<size_t>(train_data_->num_features());
  int8_t* rows = cuda_best_split_finder_->LevelNodeMaskRows(static_cast<int>(bynode_level_leaves_.size()));
  bynode_row_feature_begin_.assign(1, 0);
  bynode_row_features_.clear();
  for (size_t i = 0; i < bynode_level_leaves_.size(); ++i) {
    int8_t* row_ptr = rows + i * num_features;
    DrawKeyedNodeMask(bynode_level_leaves_[i], row_ptr, &bynode_one_row_features_);
    if (fp_merge_state_ != nullptr) {
      size_t out_idx = 0;
      for (const int f : bynode_one_row_features_) {
        if (static_cast<size_t>(f) < fp_feature_mask_.size() && fp_feature_mask_[static_cast<size_t>(f)] != 0) {
          bynode_one_row_features_[out_idx++] = f;
        } else {
          row_ptr[f] = 0;
        }
      }
      bynode_one_row_features_.resize(out_idx);
    }
    bynode_row_features_.insert(bynode_row_features_.end(), bynode_one_row_features_.begin(),
                                bynode_one_row_features_.end());
    bynode_row_feature_begin_.push_back(static_cast<int>(bynode_row_features_.size()));
  }
  cuda_best_split_finder_->CommitLevelNodeMasks(bynode_level_leaves_, bynode_row_feature_begin_, bynode_row_features_,
                                                cuda_histogram_constructor_->hist_stream());
}

void CUDASingleGPUTreeLearner::DebugPrintBynodeSplit(const int leaf, const int inner_feature) const {
  if (!FalcataDebug().bynode || !select_features_by_node_ || leaf >= static_cast<int>(debug_bynode_masks_.size())) {
    return;
  }
  const std::vector<int8_t>& mask = debug_bynode_masks_[leaf];
  std::string bits(mask.size(), '0');
  for (size_t f = 0; f < mask.size(); ++f) {
    bits[f] = mask[f] ? '1' : '0';
  }
  fprintf(stderr, "BYNODE leaf=%d feat=%d mask=%s\n", leaf, inner_feature, bits.c_str());
}

void CUDASingleGPUTreeLearner::SelectFeatureByNode(const Tree* tree, const int smaller_leaf_index,
                                                   const int larger_leaf_index) {
  if (vec_num_targets_ > 1 && !config_->interaction_constraints_vector.empty()) {
    // the CPU vector learner's masks: keyed by the node, so the order of the searches does not matter
    for (int role = 0; role < 2; ++role) {
      const int leaf = role == 0 ? smaller_leaf_index : larger_leaf_index;
      std::vector<int8_t>& mask = bynode_pair_masks_[role];
      mask.clear();
      if (leaf < 0) {
        continue;
      }
      mask.resize(static_cast<size_t>(train_data_->num_features()));
      col_sampler_.GetByNodeKeyed(bynode_node_key_[leaf], tree->branch_features(leaf), mask.data());
      if (fp_merge_state_ != nullptr) {
        for (size_t f = 0; f < mask.size() && f < fp_feature_mask_.size(); ++f) {
          mask[f] = mask[f] && fp_feature_mask_[f] ? 1 : 0;
        }
      }
    }
    cuda_best_split_finder_->SetUsedFeatureByNode(bynode_pair_masks_[0], bynode_pair_masks_[1]);
  } else if (select_features_by_node_ && bynode_keyed_) {
    // cuda_plan key level_bynode_masks: the same keyed masks the level flows draw
    const size_t num_features = static_cast<size_t>(train_data_->num_features());
    bynode_pair_masks_[0].resize(num_features);
    DrawKeyedNodeMask(smaller_leaf_index, bynode_pair_masks_[0].data());
    bynode_pair_masks_[1].clear();
    if (larger_leaf_index >= 0) {
      bynode_pair_masks_[1].resize(num_features);
      DrawKeyedNodeMask(larger_leaf_index, bynode_pair_masks_[1].data());
    }
    if (fp_merge_state_ != nullptr) {
      for (size_t f = 0; f < num_features && f < fp_feature_mask_.size(); ++f) {
        bynode_pair_masks_[0][f] = bynode_pair_masks_[0][f] && fp_feature_mask_[f] ? 1 : 0;
        if (!bynode_pair_masks_[1].empty()) {
          bynode_pair_masks_[1][f] = bynode_pair_masks_[1][f] && fp_feature_mask_[f] ? 1 : 0;
        }
      }
    }
    cuda_best_split_finder_->SetUsedFeatureByNode(bynode_pair_masks_[0], bynode_pair_masks_[1]);
  } else if (select_features_by_node_) {
    // use feature interaction constraint or sample features by node
    std::vector<int8_t> is_feature_used_by_smaller_node = col_sampler_.GetByNode(tree, smaller_leaf_index);
    std::vector<int8_t> is_feature_used_by_larger_node;
    if (larger_leaf_index >= 0) {
      is_feature_used_by_larger_node = col_sampler_.GetByNode(tree, larger_leaf_index);
    }
    if (col_sampler_.need_reset_bytree()) {
      const auto& bytree = col_sampler_.is_feature_used_bytree();
      for (size_t f = 0; f < is_feature_used_by_smaller_node.size() && f < bytree.size(); ++f) {
        is_feature_used_by_smaller_node[f] = is_feature_used_by_smaller_node[f] && bytree[f] ? 1 : 0;
        if (!is_feature_used_by_larger_node.empty()) {
          is_feature_used_by_larger_node[f] = is_feature_used_by_larger_node[f] && bytree[f] ? 1 : 0;
        }
      }
    }
    if (fp_merge_state_ != nullptr) {
      for (size_t f = 0; f < is_feature_used_by_smaller_node.size() && f < fp_feature_mask_.size(); ++f) {
        is_feature_used_by_smaller_node[f] = is_feature_used_by_smaller_node[f] && fp_feature_mask_[f] ? 1 : 0;
        if (!is_feature_used_by_larger_node.empty()) {
          is_feature_used_by_larger_node[f] = is_feature_used_by_larger_node[f] && fp_feature_mask_[f] ? 1 : 0;
        }
      }
    }
    cuda_best_split_finder_->SetUsedFeatureByNode(is_feature_used_by_smaller_node, is_feature_used_by_larger_node);
    if (FalcataDebug().bynode) {
      if (static_cast<int>(debug_bynode_masks_.size()) < config_->num_leaves) {
        debug_bynode_masks_.resize(config_->num_leaves);
      }
      debug_bynode_masks_[smaller_leaf_index] = is_feature_used_by_smaller_node;
      if (larger_leaf_index >= 0) {
        debug_bynode_masks_[larger_leaf_index] = is_feature_used_by_larger_node;
      }
    }
  }
}

#ifdef DEBUG
void CUDASingleGPUTreeLearner::CheckSplitValid(
  const int left_leaf,
  const int right_leaf) {
  CHECK(!whole_host_leaf_cache_stale_);
  std::vector<data_size_t> left_data_indices(leaf_num_data_[left_leaf]);
  std::vector<data_size_t> right_data_indices(leaf_num_data_[right_leaf]);
  CopyFromCUDADeviceToHost<data_size_t>(left_data_indices.data(),
    cuda_data_partition_->cuda_data_indices() + leaf_data_start_[left_leaf],
    leaf_num_data_[left_leaf], __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<data_size_t>(right_data_indices.data(),
    cuda_data_partition_->cuda_data_indices() + leaf_data_start_[right_leaf],
    leaf_num_data_[right_leaf], __FILE__, __LINE__);
  double sum_left_gradients = 0.0f, sum_left_hessians = 0.0f;
  double sum_right_gradients = 0.0f, sum_right_hessians = 0.0f;
  for (size_t i = 0; i < left_data_indices.size(); ++i) {
    const data_size_t index = left_data_indices[i];
    sum_left_gradients += host_gradients_[index];
    sum_left_hessians += host_hessians_[index];
  }
  for (size_t i = 0; i < right_data_indices.size(); ++i) {
    const data_size_t index = right_data_indices[i];
    sum_right_gradients += host_gradients_[index];
    sum_right_hessians += host_hessians_[index];
  }
  if (nccl_communicator_ != nullptr) {
    sum_left_gradients = NCCLAllReduce<double>(sum_left_gradients, ncclFloat64, ncclSum, nccl_communicator_);
    sum_left_hessians = NCCLAllReduce<double>(sum_left_hessians, ncclFloat64, ncclSum, nccl_communicator_);
    sum_right_gradients = NCCLAllReduce<double>(sum_right_gradients, ncclFloat64, ncclSum, nccl_communicator_);
    sum_right_hessians = NCCLAllReduce<double>(sum_right_hessians, ncclFloat64, ncclSum, nccl_communicator_);
  }
  CHECK_LE(std::fabs(sum_left_gradients - leaf_sum_gradients_[left_leaf]), 1e-6f);
  CHECK_LE(std::fabs(sum_left_hessians - leaf_sum_hessians_[left_leaf]), 1e-6f);
  CHECK_LE(std::fabs(sum_right_gradients - leaf_sum_gradients_[right_leaf]), 1e-6f);
  CHECK_LE(std::fabs(sum_right_hessians - leaf_sum_hessians_[right_leaf]), 1e-6f);
}
#endif  // DEBUG

void CUDASingleGPUTreeLearner::RenewDiscretizedTreeLeaves(CUDATree* cuda_tree) {
  if (UseShadowMonotoneTree() || (use_monotone_constraints_ && config_->post_prune_gamma > 0.0)) {
    // Keep the strictly monotone quantized leaf values when intermediate/advanced bounds
    // or post-pruning remapped leaves are active.
    Log::Warning("quant_train_renew_leaf=true is skipped on CUDA when using intermediate/advanced monotone constraints "
                 "or monotone constraints with post_prune_gamma > 0; retaining strictly monotone quantized leaf values.");
    return;
  }
  cuda_data_partition_->ReduceLeafGradStat(
    gradients_, hessians_, cuda_tree,
    cuda_leaf_gradient_stat_buffer_.RawData(),
    cuda_leaf_hessian_stat_buffer_.RawData(),
    config_->deterministic);
  if (nccl_communicator_ != nullptr && cuda_tree->num_leaves() > 0) {
    // ReduceLeafGradStat sums rank-local rows only; all-reduce the exact leaf
    // gradient and hessian sums across ranks so every GPU computes identical global
    // renewed leaf values (matching single-GPU training up to FP64 summation order).
    const size_t n_leaves = static_cast<size_t>(cuda_tree->num_leaves());
    const size_t needed = 2 * n_leaves;
    if (cuda_nccl_reduce_buf_.Size() < needed) {
      SynchronizeCUDAStream(nccl_stream_, __FILE__, __LINE__);
      cuda_nccl_reduce_buf_.ResizeDiscard(needed);
    }
    const cudaStream_t caller_stream = multiclass_stream_active_ ? multiclass_exec_stream_ : nullptr;
    CUDASUCCESS_OR_FATAL(cudaEventRecord(nccl_caller_ready_event_, caller_stream));
    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(nccl_stream_, nccl_caller_ready_event_, 0));
    double* rbuf = cuda_nccl_reduce_buf_.RawData();
    CopyFromCUDADeviceToCUDADeviceAsync<double>(
        rbuf, cuda_leaf_gradient_stat_buffer_.RawDataReadOnly(), n_leaves, nccl_stream_, __FILE__, __LINE__);
    CopyFromCUDADeviceToCUDADeviceAsync<double>(
        rbuf + n_leaves, cuda_leaf_hessian_stat_buffer_.RawDataReadOnly(), n_leaves, nccl_stream_, __FILE__, __LINE__);
    NCCLAllReduce<double>(rbuf, rbuf, needed, ncclFloat64, ncclSum, nccl_communicator_, nccl_stream_);
    RecordNCCLTraffic(&nccl_meta_bytes_sent_, static_cast<uint64_t>(needed) * sizeof(double), /*is_allreduce=*/true);
    CopyFromCUDADeviceToCUDADeviceAsync<double>(
        cuda_leaf_gradient_stat_buffer_.RawData(), rbuf, n_leaves, nccl_stream_, __FILE__, __LINE__);
    CopyFromCUDADeviceToCUDADeviceAsync<double>(
        cuda_leaf_hessian_stat_buffer_.RawData(), rbuf + n_leaves, n_leaves, nccl_stream_, __FILE__, __LINE__);
    CUDASUCCESS_OR_FATAL(cudaEventRecord(nccl_reduce_done_event_, nccl_stream_));
    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(caller_stream, nccl_reduce_done_event_, 0));
  }
  const cudaStream_t exec_stream = multiclass_stream_active_ ? multiclass_exec_stream_ : nullptr;
  const double* leaf_cat_l2 = nullptr;
  if (has_categorical_feature_ && config_->cat_l2 != 0.0 && cuda_tree->num_leaves() > 1) {
    const std::vector<int> features = cuda_tree->LeafParentFeatures(exec_stream);
    std::vector<double> host_cat_l2(features.size());
    for (size_t leaf = 0; leaf < features.size(); ++leaf) {
      host_cat_l2[leaf] = CategoricalSplitL2(train_data_, config_, features[leaf]);
    }
    if (cuda_renew_leaf_cat_l2_.Size() < host_cat_l2.size()) {
      cuda_renew_leaf_cat_l2_.ResizeDiscard(static_cast<size_t>(config_->num_leaves));
    }
    CopyFromHostToCUDADeviceAsync<double>(cuda_renew_leaf_cat_l2_.RawData(), host_cat_l2.data(), host_cat_l2.size(),
                                          exec_stream, __FILE__, __LINE__);
    SynchronizeCUDAStream(exec_stream, __FILE__, __LINE__);  // host_cat_l2 ends here
    leaf_cat_l2 = cuda_renew_leaf_cat_l2_.RawDataReadOnly();
  }
  LaunchCalcLeafValuesGivenGradStat(cuda_tree, leaf_cat_l2);
  if (exec_stream != nullptr) {
    SynchronizeCUDAStream(exec_stream, __FILE__, __LINE__);
  } else {
    SynchronizeCUDADevice(__FILE__, __LINE__);
  }
  if (use_monotone_constraints_) {
    const int n_leaves = cuda_tree->num_leaves();
    std::vector<double> host_leaves(static_cast<size_t>(n_leaves), 0.0);
    if (exec_stream != nullptr) {
      CopyFromCUDADeviceToHostAsync<double>(host_leaves.data(), cuda_tree->cuda_leaf_value_ref(),
                                            static_cast<size_t>(n_leaves), exec_stream, __FILE__, __LINE__);
      SynchronizeCUDAStream(exec_stream, __FILE__, __LINE__);
    } else {
      CopyFromCUDADeviceToHost<double>(host_leaves.data(), cuda_tree->cuda_leaf_value_ref(),
                                       static_cast<size_t>(n_leaves), __FILE__, __LINE__);
    }
    bool changed = false;
    for (int l = 0; l < n_leaves; ++l) {
      const double clamped = std::min(std::max(host_leaves[l], leaf_constraint_min_[l]), leaf_constraint_max_[l]);
      if (clamped != host_leaves[l]) {
        host_leaves[l] = clamped;
        changed = true;
      }
    }
    if (changed) {
      if (exec_stream != nullptr) {
        CopyFromHostToCUDADeviceAsync<double>(cuda_tree->cuda_leaf_value_ref(), host_leaves.data(),
                                              static_cast<size_t>(n_leaves), exec_stream, __FILE__, __LINE__);
        SynchronizeCUDAStream(exec_stream, __FILE__, __LINE__);
      } else {
        CopyFromHostToCUDADevice<double>(cuda_tree->cuda_leaf_value_ref(), host_leaves.data(),
                                         static_cast<size_t>(n_leaves), __FILE__, __LINE__);
      }
    }
  }
}

void CUDASingleGPUTreeLearner::ApplyPostPruneCUDA(CUDATree* tree, cudaStream_t stream, bool force_merge_windows) {
  if (config_->post_prune_gamma <= 0.0 || tree == nullptr || tree->num_leaves() <= 1) {
    return;
  }
  const int orig_num_leaves = tree->num_leaves();
  const int orig_num_cat = tree->num_cat();
  std::vector<int> old_to_new_leaf;
  const int pruned = tree->PostPrune(config_->post_prune_gamma, &old_to_new_leaf);
  if (pruned <= 0) {
    return;
  }
  const int new_num_leaves = tree->num_leaves();
  if (pinned_post_prune_leaf_val_cap_ < static_cast<size_t>(new_num_leaves)) {
    if (pinned_post_prune_leaf_val_ != nullptr) {
      if (stream != nullptr) {
        CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
      } else {
        SynchronizeCUDADevice(__FILE__, __LINE__);
      }
      CUDASUCCESS_OR_FATAL(FreePinnedHost(pinned_post_prune_leaf_val_));
      pinned_post_prune_leaf_val_ = nullptr;
      pinned_post_prune_leaf_val_cap_ = 0;
    }
    const size_t cap = std::max<size_t>(static_cast<size_t>(new_num_leaves),
                                        std::max<size_t>(static_cast<size_t>(config_->num_leaves), 256));
    CUDASUCCESS_OR_FATAL(AllocatePinnedHost(reinterpret_cast<void**>(&pinned_post_prune_leaf_val_),
                                       cap * sizeof(double)));
    pinned_post_prune_leaf_val_cap_ = cap;
  }
  tree->SyncPostPrunedToCUDA(orig_num_cat, stream, pinned_post_prune_leaf_val_);
  if (seq_eval_deferred_leaf_map_) {
    seq_eval_deferred_num_leaves_ = new_num_leaves;
    cuda_data_partition_->RemapPostPrunedLeaves(
        old_to_new_leaf, new_num_leaves, /*remap_leaf_map=*/false, force_merge_windows, /*eager_remap_leaf_map=*/false);
  } else {
    cuda_data_partition_->RemapPostPrunedLeaves(
        old_to_new_leaf, new_num_leaves, /*remap_leaf_map=*/true, force_merge_windows,
        /*eager_remap_leaf_map=*/config_->linear_tree);
  }
  if (nccl_communicator_ != nullptr && static_cast<int>(global_num_data_in_leaf_.size()) >= orig_num_leaves) {
    // the vector-leaf refit that follows a prune reads the merged leaves' global counts
    std::vector<data_size_t> merged(static_cast<size_t>(orig_num_leaves), 0);
    for (int old_l = 0; old_l < orig_num_leaves; ++old_l) {
      merged[static_cast<size_t>(old_to_new_leaf[old_l])] += global_num_data_in_leaf_[old_l];
    }
    std::copy(merged.begin(), merged.end(), global_num_data_in_leaf_.begin());
  }
  if (!whole_host_leaf_cache_stale_ &&
      static_cast<int>(leaf_num_data_.size()) >= orig_num_leaves &&
      static_cast<int>(leaf_data_start_.size()) >= orig_num_leaves) {
    std::vector<data_size_t> new_start(static_cast<size_t>(new_num_leaves), std::numeric_limits<data_size_t>::max());
    std::vector<data_size_t> new_count(static_cast<size_t>(new_num_leaves), 0);
    for (int old_l = 0; old_l < orig_num_leaves; ++old_l) {
      const int nl = old_to_new_leaf[old_l];
      const data_size_t cnt = leaf_num_data_[old_l];
      if (cnt > 0) {
        if (leaf_data_start_[old_l] < new_start[nl]) {
          new_start[nl] = leaf_data_start_[old_l];
        }
        new_count[nl] += cnt;
      }
    }
    for (int nl = 0; nl < new_num_leaves; ++nl) {
      leaf_data_start_[nl] = new_count[nl] > 0 ? new_start[nl] : 0;
      leaf_num_data_[nl] = new_count[nl];
    }
    for (int l = new_num_leaves; l < orig_num_leaves; ++l) {
      leaf_data_start_[l] = 0;
      leaf_num_data_[l] = 0;
    }
  }
}

void CUDASingleGPUTreeLearner::SetNCCLInfo(
  ncclComm_t nccl_communicator,
  int nccl_gpu_rank,
  int local_gpu_rank,
  int gpu_device_id,
  data_size_t global_num_data) {
  NCCLInfo::SetNCCLInfo(nccl_communicator, nccl_gpu_rank, local_gpu_rank, gpu_device_id, global_num_data);
  nccl_num_ranks_ = NCCLCommCount(nccl_communicator);
  leaf_to_hist_index_map_.resize(config_->num_leaves - 1);
  global_num_data_in_leaf_.resize(config_->num_leaves, 0);
  nccl_stream_ = CUDAStreamCreateNonBlocking();
  CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&nccl_reduce_done_event_, cudaEventDisableTiming));
  CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&nccl_caller_ready_event_, cudaEventDisableTiming));
  CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&nccl_splits_done_event_, cudaEventDisableTiming));
}

void CUDASingleGPUTreeLearner::PrepareNCCLReduceScatterPlan(const std::vector<int8_t>& bytree_mask) {
  nccl_rs_active_this_tree_ = false;
  if (nccl_communicator_ == nullptr || nccl_num_ranks_ < 2) {
    return;
  }
  const char* rs_env = std::getenv("FALCATA_NCCL_REDUCE_SCATTER");
  if (rs_env != nullptr && std::strcmp(rs_env, "0") == 0) {
    return;
  }
  if (nccl_gpu_rank_ < 0 || nccl_gpu_rank_ >= nccl_num_ranks_ ||
      !HybridGrowthUsable() ||
      !cuda_histogram_constructor_->SupportsBatchedLevel() ||
      !cuda_best_split_finder_->SupportsBatchedLevel() ||
      has_categorical_feature_ || vec_num_targets_ > 1 ||
      select_features_by_node_ || use_monotone_constraints_ ||
      config_->extra_trees ||
      fp_merge_state_ != nullptr ||
      !config_->forcedsplits_filename.empty() ||
      (forced_split_json_ != nullptr && !forced_split_json_->is_null()) ||
      FalcataDebug().dump) {
    return;
  }
  const int num_feat = static_cast<int>(bytree_mask.size());
  if (num_feat < nccl_num_ranks_ || num_total_bin_ <= 0) {
    return;
  }
  if (nccl_rs_plan_valid_ && nccl_rs_cached_bytree_mask_ == bytree_mask) {
    nccl_rs_active_this_tree_ = true;
    return;
  }
  const auto& offsets = share_state_->feature_hist_offsets();
  if (static_cast<int>(offsets.size()) < num_feat) {
    return;
  }
  std::vector<int> active_feats;
  active_feats.reserve(static_cast<size_t>(num_feat));
  int64_t total_active_bins = 0;
  for (int f = 0; f < num_feat; ++f) {
    if (bytree_mask[f]) {
      const int f_begin = static_cast<int>(offsets[f]);
      const int f_end = (f + 1 < num_feat) ? static_cast<int>(offsets[f + 1]) : num_total_bin_;
      if (f_end > f_begin) {
        active_feats.push_back(f);
        total_active_bins += static_cast<int64_t>(f_end - f_begin);
      }
    }
  }
  const int n_active = static_cast<int>(active_feats.size());
  if (n_active < nccl_num_ranks_ || total_active_bins <= 0) {
    return;
  }
  // Contiguous bin-balanced partition of active_feats across nccl_num_ranks_ ranks,
  // deterministic from bytree_mask (identical on every rank).
  std::vector<std::vector<int>> rank_bins(static_cast<size_t>(nccl_num_ranks_));
  std::vector<int8_t> candidate_finder_mask(static_cast<size_t>(num_feat), 0);
  int feat_cursor = 0;
  int64_t rem_bins = total_active_bins;
  int slice_bins = 0;
  for (int r = 0; r < nccl_num_ranks_; ++r) {
    const int rem_ranks = nccl_num_ranks_ - r;
    const int max_end = n_active - (rem_ranks - 1);
    const int64_t target = (rem_bins + rem_ranks - 1) / rem_ranks;
    int64_t acc = 0;
    int end = feat_cursor;
    while (end < max_end) {
      const int f = active_feats[end];
      const int f_bins = ((f + 1 < num_feat) ? static_cast<int>(offsets[f + 1]) : num_total_bin_) -
                         static_cast<int>(offsets[f]);
      if (end > feat_cursor && acc >= target) {
        break;
      }
      acc += f_bins;
      ++end;
      if (r == nccl_num_ranks_ - 1) {
        continue;
      }
      if (acc >= target) {
        break;
      }
    }
    if (r == nccl_num_ranks_ - 1) {
      end = n_active;
    }
    auto& rb = rank_bins[static_cast<size_t>(r)];
    for (int idx_f = feat_cursor; idx_f < end; ++idx_f) {
      const int f = active_feats[idx_f];
      const int f_begin = static_cast<int>(offsets[f]);
      const int f_end = (f + 1 < num_feat) ? static_cast<int>(offsets[f + 1]) : num_total_bin_;
      for (int b = f_begin; b < f_end; ++b) {
        rb.push_back(b);
      }
      if (r == nccl_gpu_rank_) {
        candidate_finder_mask[f] = 1;
      }
    }
    rem_bins -= static_cast<int64_t>(rb.size());
    slice_bins = std::max(slice_bins, static_cast<int>(rb.size()));
    feat_cursor = end;
  }
  const int my_bins = static_cast<int>(rank_bins[static_cast<size_t>(nccl_gpu_rank_)].size());
  // Profitability guard: ring ReduceScatter wire cost is (P-1)/P * (P * slice_bins), whereas
  // compact AllReduce wire cost is 2 * (P-1)/P * total_active_bins. Only enable ReduceScatter
  // when padded slicing strictly reduces wire traffic (e.g. avoid padding blowup on 1 dominant feature).
  if (slice_bins <= 0 || my_bins <= 0 ||
      static_cast<int64_t>(slice_bins) * static_cast<int64_t>(nccl_num_ranks_) >= 2 * total_active_bins) {
    return;
  }
  const size_t table_size = static_cast<size_t>(nccl_num_ranks_) * static_cast<size_t>(slice_bins);
  host_nccl_rs_gather_idx_.assign(table_size, -1);
  for (int r = 0; r < nccl_num_ranks_; ++r) {
    const auto& rb = rank_bins[static_cast<size_t>(r)];
    std::copy(rb.begin(), rb.end(),
              host_nccl_rs_gather_idx_.begin() + static_cast<size_t>(r) * static_cast<size_t>(slice_bins));
  }
  if (cuda_nccl_rs_gather_idx_.Size() < table_size) {
    SynchronizeCUDAStream(nccl_stream_, __FILE__, __LINE__);
    cuda_nccl_rs_gather_idx_.Resize(table_size);
  }
  CopyFromHostToCUDADeviceAsync<int>(
      cuda_nccl_rs_gather_idx_.RawData(), host_nccl_rs_gather_idx_.data(),
      table_size, nccl_stream_, __FILE__, __LINE__);
  nccl_rs_finder_mask_ = std::move(candidate_finder_mask);
  nccl_rs_slice_bins_ = slice_bins;
  nccl_rs_my_bins_ = my_bins;
  nccl_rs_cached_bytree_mask_ = bytree_mask;
  nccl_rs_plan_valid_ = true;
  nccl_rs_active_this_tree_ = true;
}

void CUDASingleGPUTreeLearner::NCCLReduceLevelHistograms(
    const int num_pairs,
    const CUDAHybridPairDescriptor* custom_descs,
    const bool wait_construct_event) {
  if (num_pairs <= 0) return;
  global_timer.Start("CUDASingleGPUTreeLearner::NCCLReduceLevelHistograms");
  // Compact only pairs with construct_valid == 1. construct_valid and
  // smaller_num_bits are derived from global leaf counts / global hessian sums
  // (see EnqueueLevelBestSplitSearch), so every rank computes the identical
  // valid_pairs list and quantized lane width.
  host_nccl_valid_pairs_.clear();
  bool all_valid_16bit = true;
  for (int p = 0; p < num_pairs; ++p) {
    const CUDAHybridPairDescriptor& d = host_hybrid_pair_descs_[p];
    if (d.construct_valid) {
      host_nccl_valid_pairs_.push_back(p);
      if (d.smaller_num_bits > 16) {
        all_valid_16bit = false;
      }
    }
  }
  const int valid_pairs = static_cast<int>(host_nccl_valid_pairs_.size());
  if (FalcataDebug().diag) {
    int32_t local_meta[4] = {valid_pairs, all_valid_16bit ? 1 : 0, valid_pairs, all_valid_16bit ? 1 : 0};
    int32_t global_meta[4] = {0, 0, 0, 0};
    if (cuda_nccl_scalar_i32_buf_.Size() < 4) {
      SynchronizeCUDAStream(nccl_stream_, __FILE__, __LINE__);
      cuda_nccl_scalar_i32_buf_.Resize(4);
    }
    CopyFromHostToCUDADeviceAsync<int32_t>(
        cuda_nccl_scalar_i32_buf_.RawData(), local_meta, 4, nccl_stream_, __FILE__, __LINE__);
    NCCLGroupStart();
    NCCLAllReduce<int32_t>(
        cuda_nccl_scalar_i32_buf_.RawDataReadOnly(), cuda_nccl_scalar_i32_buf_.RawData(),
        2, ncclInt32, ncclMin, nccl_communicator_, nccl_stream_);
    NCCLAllReduce<int32_t>(
        cuda_nccl_scalar_i32_buf_.RawDataReadOnly() + 2, cuda_nccl_scalar_i32_buf_.RawData() + 2,
        2, ncclInt32, ncclMax, nccl_communicator_, nccl_stream_);
    NCCLGroupEnd();
    CopyFromCUDADeviceToHostAsync<int32_t>(
        global_meta, cuda_nccl_scalar_i32_buf_.RawDataReadOnly(), 4, nccl_stream_, __FILE__, __LINE__);
    SynchronizeCUDAStream(nccl_stream_, __FILE__, __LINE__);
    if (global_meta[0] != global_meta[2] || global_meta[1] != global_meta[3]) {
      Log::Fatal("NCCLReduceLevelHistograms: cross-rank compaction mismatch "
                 "(valid_pairs min=%d max=%d, all_valid_16bit min=%d max=%d)",
                 global_meta[0], global_meta[2], global_meta[1], global_meta[3]);
    }
  }
  if (valid_pairs == 0) {
    global_timer.Stop("CUDASingleGPUTreeLearner::NCCLReduceLevelHistograms");
    return;
  }
  // Prepare valid_pair_idx upload and staging-buffer sizing BEFORE waiting on
  // construct_done_events_[0] so neither the pageable async H2D nor rare
  // high-water buffer resizes can stall the host on the current level's
  // ConstructHistogramsForLevel kernels.
  const int* valid_pair_idx = nullptr;
  if (valid_pairs < num_pairs) {
    if (cuda_nccl_valid_pairs_.Size() < static_cast<size_t>(valid_pairs)) {
      SynchronizeCUDAStream(nccl_stream_, __FILE__, __LINE__);
      cuda_nccl_valid_pairs_.Resize(static_cast<size_t>(
          std::max(valid_pairs, config_->num_leaves / 2 + 2)));
    }
    CopyFromHostToCUDADeviceAsync<int>(
        cuda_nccl_valid_pairs_.RawData(), host_nccl_valid_pairs_.data(),
        static_cast<size_t>(valid_pairs), nccl_stream_, __FILE__, __LINE__);
    valid_pair_idx = cuda_nccl_valid_pairs_.RawDataReadOnly();
  }
  const bool hist_fp32 = !config_->use_quantized_grad && cuda_histogram_constructor_->hist_fp32();
  const size_t total_bins = nccl_rs_active_this_tree_
      ? static_cast<size_t>(nccl_num_ranks_) * static_cast<size_t>(valid_pairs) *
            static_cast<size_t>(nccl_rs_slice_bins_)
      : static_cast<size_t>(valid_pairs) *
            static_cast<size_t>(nccl_reduce_num_bins_ > 0 ? nccl_reduce_num_bins_ : num_total_bin_);
  const size_t required_doubles =
      config_->use_quantized_grad
          ? (all_valid_16bit ? (total_bins + 1) / 2 : total_bins)
          : (hist_fp32 ? total_bins : total_bins * 2);
  if (cuda_nccl_reduce_buf_.Size() < required_doubles) {
    SynchronizeCUDAStream(nccl_stream_, __FILE__, __LINE__);
    cuda_nccl_reduce_buf_.Resize(required_doubles);
  }
  if (wait_construct_event) {
    // ConstructHistogramsForLevel(defer_subtract=true) recorded this event on
    // its stream right after the batched construct launch
    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(
        nccl_stream_, cuda_histogram_constructor_->construct_done_events()[0], 0));
  }
  const CUDAHybridPairDescriptor* descs =
      (custom_descs != nullptr) ? custom_descs : cuda_hybrid_pair_descs_.RawDataReadOnly();
  if (nccl_rs_active_this_tree_) {
    const int slice_bins = nccl_rs_slice_bins_;
    const int my_bins = nccl_rs_my_bins_;
    const int num_ranks = nccl_num_ranks_;
    const size_t recv_bins = static_cast<size_t>(valid_pairs) * static_cast<size_t>(slice_bins);
    const size_t elem_bytes = config_->use_quantized_grad
        ? (all_valid_16bit ? sizeof(int32_t) : sizeof(int64_t))
        : (hist_fp32 ? 2 * sizeof(float) : 2 * sizeof(double));
    RecordNCCLTraffic(&nccl_hist_bytes_sent_,
                      static_cast<uint64_t>(recv_bins) * static_cast<uint64_t>(num_ranks) * elem_bytes,
                      /*is_allreduce=*/false);
    const int* gather_idx = cuda_nccl_rs_gather_idx_.RawDataReadOnly();
    const int* my_idx = gather_idx + static_cast<size_t>(nccl_gpu_rank_) * static_cast<size_t>(slice_bins);
    if (config_->use_quantized_grad) {
      if (all_valid_16bit) {
        int32_t* ibuf32 = reinterpret_cast<int32_t*>(cuda_nccl_reduce_buf_.RawData());
        int32_t* recv32 = ibuf32 + static_cast<size_t>(nccl_gpu_rank_) * recv_bins;
        LaunchNCCLGatherLevelRSQuant16(descs, valid_pair_idx, gather_idx, ibuf32,
                                       slice_bins, valid_pairs, num_ranks, nccl_stream_);
        NCCLReduceScatter<int32_t>(ibuf32, recv32, recv_bins,
                                   ncclInt32, ncclSum, nccl_communicator_, nccl_stream_);
        LaunchNCCLScatterLevelRSQuant16(recv32, valid_pair_idx, my_idx, descs,
                                        slice_bins, my_bins, valid_pairs, nccl_stream_);
      } else {
        int64_t* ibuf = reinterpret_cast<int64_t*>(cuda_nccl_reduce_buf_.RawData());
        int64_t* recv64 = ibuf + static_cast<size_t>(nccl_gpu_rank_) * recv_bins;
        LaunchNCCLGatherLevelRSQuant(descs, valid_pair_idx, gather_idx, ibuf,
                                     slice_bins, valid_pairs, num_ranks, nccl_stream_);
        NCCLReduceScatter<int64_t>(ibuf, recv64, recv_bins,
                                   ncclInt64, ncclSum, nccl_communicator_, nccl_stream_);
        LaunchNCCLScatterLevelRSQuant(recv64, valid_pair_idx, my_idx, descs,
                                      slice_bins, my_bins, valid_pairs, nccl_stream_);
      }
    } else if (hist_fp32) {
      float* fbuf = reinterpret_cast<float*>(cuda_nccl_reduce_buf_.RawData());
      float* recvf = fbuf + static_cast<size_t>(nccl_gpu_rank_) * recv_bins * 2;
      LaunchNCCLGatherLevelRSFP32(descs, valid_pair_idx, gather_idx, fbuf,
                                  slice_bins, valid_pairs, num_ranks, nccl_stream_);
      NCCLReduceScatter<float>(fbuf, recvf, recv_bins * 2,
                               ncclFloat32, ncclSum, nccl_communicator_, nccl_stream_);
      LaunchNCCLScatterLevelRSFP32(recvf, valid_pair_idx, my_idx, descs,
                                   slice_bins, my_bins, valid_pairs, nccl_stream_);
    } else {
      double* dbuf = cuda_nccl_reduce_buf_.RawData();
      double* recvd = dbuf + static_cast<size_t>(nccl_gpu_rank_) * recv_bins * 2;
      LaunchNCCLGatherLevelRS(descs, valid_pair_idx, gather_idx, dbuf,
                              slice_bins, valid_pairs, num_ranks, nccl_stream_);
      NCCLReduceScatter<double>(dbuf, recvd, recv_bins * 2,
                                ncclFloat64, ncclSum, nccl_communicator_, nccl_stream_);
      LaunchNCCLScatterLevelRS(recvd, valid_pair_idx, my_idx, descs,
                               slice_bins, my_bins, valid_pairs, nccl_stream_);
    }
    CUDASUCCESS_OR_FATAL(cudaEventRecord(nccl_reduce_done_event_, nccl_stream_));
    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(
        cuda_histogram_constructor_->hist_stream(), nccl_reduce_done_event_, 0));
    global_timer.Stop("CUDASingleGPUTreeLearner::NCCLReduceLevelHistograms");
    return;
  }
  const int num_bins = nccl_reduce_num_bins_ > 0 ? nccl_reduce_num_bins_ : num_total_bin_;
  const int* idx = nccl_reduce_num_bins_ > 0 ? cuda_nccl_reduce_bin_idx_.RawDataReadOnly() : nullptr;
  {
    const size_t elem_bytes = config_->use_quantized_grad
        ? (all_valid_16bit ? sizeof(int32_t) : sizeof(int64_t))
        : (hist_fp32 ? 2 * sizeof(float) : 2 * sizeof(double));
    RecordNCCLTraffic(&nccl_hist_bytes_sent_,
                      static_cast<uint64_t>(total_bins) * elem_bytes,
                      /*is_allreduce=*/true);
  }
  if (config_->use_quantized_grad) {
    if (all_valid_16bit) {
      int32_t* ibuf32 = reinterpret_cast<int32_t*>(cuda_nccl_reduce_buf_.RawData());
      LaunchNCCLGatherLevelQuant16(descs, valid_pair_idx, idx, ibuf32, num_bins, valid_pairs, nccl_stream_);
      NCCLAllReduce<int32_t>(ibuf32, ibuf32, total_bins,
                             ncclInt32, ncclSum, nccl_communicator_, nccl_stream_);
      LaunchNCCLScatterLevelQuant16(ibuf32, valid_pair_idx, idx, descs, num_bins, valid_pairs, nccl_stream_);
    } else {
      int64_t* ibuf = reinterpret_cast<int64_t*>(cuda_nccl_reduce_buf_.RawData());
      LaunchNCCLGatherLevelQuant(descs, valid_pair_idx, idx, ibuf, num_bins, valid_pairs, nccl_stream_);
      NCCLAllReduce<int64_t>(ibuf, ibuf, total_bins,
                             ncclInt64, ncclSum, nccl_communicator_, nccl_stream_);
      LaunchNCCLScatterLevelQuant(ibuf, valid_pair_idx, idx, descs, num_bins, valid_pairs, nccl_stream_);
    }
  } else if (hist_fp32) {
    float* fbuf = reinterpret_cast<float*>(cuda_nccl_reduce_buf_.RawData());
    LaunchNCCLGatherLevelFP32(descs, valid_pair_idx, idx, fbuf, num_bins, valid_pairs, nccl_stream_);
    NCCLAllReduce<float>(fbuf, fbuf, total_bins * 2,
                         ncclFloat32, ncclSum, nccl_communicator_, nccl_stream_);
    LaunchNCCLScatterLevelFP32(fbuf, valid_pair_idx, idx, descs, num_bins, valid_pairs, nccl_stream_);
  } else {
    LaunchNCCLGatherLevel(descs, valid_pair_idx, idx, cuda_nccl_reduce_buf_.RawData(),
                          num_bins, valid_pairs, nccl_stream_);
    NCCLAllReduce<double>(cuda_nccl_reduce_buf_.RawData(), cuda_nccl_reduce_buf_.RawData(),
                          total_bins * 2, ncclFloat64, ncclSum, nccl_communicator_, nccl_stream_);
    LaunchNCCLScatterLevel(cuda_nccl_reduce_buf_.RawDataReadOnly(), valid_pair_idx, idx, descs,
                           num_bins, valid_pairs, nccl_stream_);
  }
  // The deferred SubtractHistogramsForLevel launches next on the histogram
  // stream and must see the globally reduced smaller histograms: order it
  // with a cross-stream event instead of a host-blocking sync (the collective
  // itself synchronizes the ranks; the host has no reason to wait with it).
  CUDASUCCESS_OR_FATAL(cudaEventRecord(nccl_reduce_done_event_, nccl_stream_));
  CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(
      cuda_histogram_constructor_->hist_stream(), nccl_reduce_done_event_, 0));
  if (FalcataDebug().dump && !config_->use_quantized_grad) {
    // per-pair reduce diagnostics: the hessian total of the reduced smaller
    // histogram must match the (global) struct sum the finder will gate on
    SynchronizeCUDAStream(nccl_stream_, __FILE__, __LINE__);
    std::vector<double> buf(hist_fp32 ? 0 : total_bins * 2);
    std::vector<float> buf32(hist_fp32 ? total_bins * 2 : 0);
    if (hist_fp32) {
      CopyFromCUDADeviceToHost<float>(buf32.data(),
                                      reinterpret_cast<const float*>(cuda_nccl_reduce_buf_.RawDataReadOnly()),
                                      buf32.size(), __FILE__, __LINE__);
    } else {
      CopyFromCUDADeviceToHost<double>(buf.data(), cuda_nccl_reduce_buf_.RawDataReadOnly(),
                                       buf.size(), __FILE__, __LINE__);
    }
    for (int slot = 0; slot < valid_pairs; ++slot) {
      const int p = host_nccl_valid_pairs_[slot];
      double hess_total = 0.0;
      for (int b = 0; b < num_bins; ++b) {
        const size_t pos = static_cast<size_t>(slot) * num_bins * 2 + 2 * b + 1;
        hess_total += hist_fp32 ? static_cast<double>(buf32[pos]) : buf[pos];
      }
      const CUDAHybridPairDescriptor& d = host_hybrid_pair_descs_[p];
      CUDALeafSplitsStruct s{};
      CopyFromCUDADeviceToHost<CUDALeafSplitsStruct>(&s, d.smaller_struct, 1, __FILE__, __LINE__);
      Log::Warning("[nccl-lvl rank%d] pair%d leaf=%d desc_n=%d struct_n=%d struct_hess=%.2f hist_hess=%.2f cvalid=%d",
                   nccl_gpu_rank_, p, d.smaller_leaf_index, d.num_data_in_smaller_leaf,
                   s.num_data_in_leaf, s.sum_of_hessians, hess_total,
                   static_cast<int>(d.construct_valid));
    }
  }
  global_timer.Stop("CUDASingleGPUTreeLearner::NCCLReduceLevelHistograms");
}

void CUDASingleGPUTreeLearner::NCCLReduceLevelHistogramsDevice(
    const CUDAHybridPairDescriptor* descs,
    const CUDADeviceLevelState* dls,
    const int max_splits,
    const bool all_16bit,
    cudaStream_t caller_stream) {
  if (max_splits <= 0) return;
  const bool hist_fp32 = !config_->use_quantized_grad && cuda_histogram_constructor_->hist_fp32();
  // Hand off from blocking caller_stream (find_stream) to non-blocking nccl_stream_.
  CUDASUCCESS_OR_FATAL(cudaEventRecord(nccl_caller_ready_event_, caller_stream));
  CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(nccl_stream_, nccl_caller_ready_event_, 0));
  if (nccl_rs_active_this_tree_) {
    const int slice_bins = nccl_rs_slice_bins_;
    const int my_bins = nccl_rs_my_bins_;
    const int num_ranks = nccl_num_ranks_;
    const size_t recv_bins = static_cast<size_t>(max_splits) * static_cast<size_t>(slice_bins);
    const size_t elem_bytes = config_->use_quantized_grad
        ? (all_16bit ? sizeof(int32_t) : sizeof(int64_t))
        : (hist_fp32 ? 2 * sizeof(float) : 2 * sizeof(double));
    RecordNCCLTraffic(&nccl_hist_bytes_sent_,
                      static_cast<uint64_t>(recv_bins) * static_cast<uint64_t>(num_ranks) * elem_bytes,
                      /*is_allreduce=*/false);
    const int* gather_idx = cuda_nccl_rs_gather_idx_.RawDataReadOnly();
    const int* my_idx = gather_idx + static_cast<size_t>(nccl_gpu_rank_) * static_cast<size_t>(slice_bins);
    if (config_->use_quantized_grad) {
      if (all_16bit) {
        int32_t* ibuf32 = reinterpret_cast<int32_t*>(cuda_nccl_reduce_buf_.RawData());
        int32_t* recv32 = ibuf32 + static_cast<size_t>(nccl_gpu_rank_) * recv_bins;
        LaunchNCCLGatherLevelRSQuant16(descs, nullptr, gather_idx, ibuf32,
                                       slice_bins, max_splits, num_ranks, nccl_stream_, dls);
        NCCLReduceScatter<int32_t>(ibuf32, recv32, recv_bins,
                                   ncclInt32, ncclSum, nccl_communicator_, nccl_stream_);
        LaunchNCCLScatterLevelRSQuant16(recv32, nullptr, my_idx, descs,
                                        slice_bins, my_bins, max_splits, nccl_stream_, dls);
      } else {
        int64_t* ibuf = reinterpret_cast<int64_t*>(cuda_nccl_reduce_buf_.RawData());
        int64_t* recv64 = ibuf + static_cast<size_t>(nccl_gpu_rank_) * recv_bins;
        LaunchNCCLGatherLevelRSQuant(descs, nullptr, gather_idx, ibuf,
                                     slice_bins, max_splits, num_ranks, nccl_stream_, dls);
        NCCLReduceScatter<int64_t>(ibuf, recv64, recv_bins,
                                   ncclInt64, ncclSum, nccl_communicator_, nccl_stream_);
        LaunchNCCLScatterLevelRSQuant(recv64, nullptr, my_idx, descs,
                                      slice_bins, my_bins, max_splits, nccl_stream_, dls);
      }
    } else if (hist_fp32) {
      float* fbuf = reinterpret_cast<float*>(cuda_nccl_reduce_buf_.RawData());
      float* recvf = fbuf + static_cast<size_t>(nccl_gpu_rank_) * recv_bins * 2;
      LaunchNCCLGatherLevelRSFP32(descs, nullptr, gather_idx, fbuf,
                                  slice_bins, max_splits, num_ranks, nccl_stream_, dls);
      NCCLReduceScatter<float>(fbuf, recvf, recv_bins * 2,
                               ncclFloat32, ncclSum, nccl_communicator_, nccl_stream_);
      LaunchNCCLScatterLevelRSFP32(recvf, nullptr, my_idx, descs,
                                   slice_bins, my_bins, max_splits, nccl_stream_, dls);
    } else {
      double* dbuf = cuda_nccl_reduce_buf_.RawData();
      double* recvd = dbuf + static_cast<size_t>(nccl_gpu_rank_) * recv_bins * 2;
      LaunchNCCLGatherLevelRS(descs, nullptr, gather_idx, dbuf,
                              slice_bins, max_splits, num_ranks, nccl_stream_, dls);
      NCCLReduceScatter<double>(dbuf, recvd, recv_bins * 2,
                                ncclFloat64, ncclSum, nccl_communicator_, nccl_stream_);
      LaunchNCCLScatterLevelRS(recvd, nullptr, my_idx, descs,
                               slice_bins, my_bins, max_splits, nccl_stream_, dls);
    }
  } else {
    const int num_bins = nccl_reduce_num_bins_ > 0 ? nccl_reduce_num_bins_ : num_total_bin_;
    const int* idx = nccl_reduce_num_bins_ > 0 ? cuda_nccl_reduce_bin_idx_.RawDataReadOnly() : nullptr;
    const size_t total_bins = static_cast<size_t>(max_splits) * static_cast<size_t>(num_bins);
    const size_t elem_bytes = config_->use_quantized_grad
        ? (all_16bit ? sizeof(int32_t) : sizeof(int64_t))
        : (hist_fp32 ? 2 * sizeof(float) : 2 * sizeof(double));
    RecordNCCLTraffic(&nccl_hist_bytes_sent_,
                      static_cast<uint64_t>(total_bins) * elem_bytes,
                      /*is_allreduce=*/true);
    if (config_->use_quantized_grad) {
      if (all_16bit) {
        int32_t* ibuf32 = reinterpret_cast<int32_t*>(cuda_nccl_reduce_buf_.RawData());
        LaunchNCCLGatherLevelQuant16(descs, nullptr, idx, ibuf32, num_bins, max_splits, nccl_stream_, dls);
        NCCLAllReduce<int32_t>(ibuf32, ibuf32, total_bins,
                               ncclInt32, ncclSum, nccl_communicator_, nccl_stream_);
        LaunchNCCLScatterLevelQuant16(ibuf32, nullptr, idx, descs, num_bins, max_splits, nccl_stream_, dls);
      } else {
        int64_t* ibuf = reinterpret_cast<int64_t*>(cuda_nccl_reduce_buf_.RawData());
        LaunchNCCLGatherLevelQuant(descs, nullptr, idx, ibuf, num_bins, max_splits, nccl_stream_, dls);
        NCCLAllReduce<int64_t>(ibuf, ibuf, total_bins,
                               ncclInt64, ncclSum, nccl_communicator_, nccl_stream_);
        LaunchNCCLScatterLevelQuant(ibuf, nullptr, idx, descs, num_bins, max_splits, nccl_stream_, dls);
      }
    } else if (hist_fp32) {
      float* fbuf = reinterpret_cast<float*>(cuda_nccl_reduce_buf_.RawData());
      LaunchNCCLGatherLevelFP32(descs, nullptr, idx, fbuf, num_bins, max_splits, nccl_stream_, dls);
      NCCLAllReduce<float>(fbuf, fbuf, total_bins * 2,
                           ncclFloat32, ncclSum, nccl_communicator_, nccl_stream_);
      LaunchNCCLScatterLevelFP32(fbuf, nullptr, idx, descs, num_bins, max_splits, nccl_stream_, dls);
    } else {
      LaunchNCCLGatherLevel(descs, nullptr, idx, cuda_nccl_reduce_buf_.RawData(),
                            num_bins, max_splits, nccl_stream_, dls);
      NCCLAllReduce<double>(cuda_nccl_reduce_buf_.RawData(), cuda_nccl_reduce_buf_.RawData(),
                            total_bins * 2, ncclFloat64, ncclSum, nccl_communicator_, nccl_stream_);
      LaunchNCCLScatterLevel(cuda_nccl_reduce_buf_.RawDataReadOnly(), nullptr, idx, descs,
                             num_bins, max_splits, nccl_stream_, dls);
    }
  }
  CUDASUCCESS_OR_FATAL(cudaEventRecord(nccl_reduce_done_event_, nccl_stream_));
  CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(caller_stream, nccl_reduce_done_event_, 0));
}

void CUDASingleGPUTreeLearner::NCCLAllGatherLevelBestSplitsDevice(
    const CUDAHybridPairDescriptor* descs,
    const CUDADeviceLevelState* dls,
    const int num_pairs,
    cudaStream_t caller_stream) {
  if (num_pairs <= 0 || nccl_num_ranks_ < 2) return;
  const size_t send_slots = static_cast<size_t>(2) * static_cast<size_t>(num_pairs);
  const size_t recv_slots = send_slots * static_cast<size_t>(nccl_num_ranks_);
  if (cuda_nccl_split_send_buf_.Size() < send_slots ||
      cuda_nccl_split_recv_buf_.Size() < recv_slots) {
    SynchronizeCUDAStream(nccl_stream_, __FILE__, __LINE__);
    if (cuda_nccl_split_send_buf_.Size() < send_slots) {
      cuda_nccl_split_send_buf_.Resize(send_slots);
    }
    if (cuda_nccl_split_recv_buf_.Size() < recv_slots) {
      cuda_nccl_split_recv_buf_.Resize(recv_slots);
    }
  }
  CUDASUCCESS_OR_FATAL(cudaEventRecord(nccl_caller_ready_event_, caller_stream));
  CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(nccl_stream_, nccl_caller_ready_event_, 0));
  CUDASplitInfo* leaf_splits = cuda_best_split_finder_->mutable_leaf_best_split_info_ptr(0);
  const int* inner_to_real = cuda_nccl_inner_to_real_feature_.Size() == 0
                                 ? nullptr
                                 : cuda_nccl_inner_to_real_feature_.RawDataReadOnly();
  LaunchNCCLPackLevelBestSplits(descs, dls, leaf_splits, inner_to_real,
                                cuda_nccl_split_send_buf_.RawData(), num_pairs, nccl_stream_);
  NCCLAllGather<uint8_t>(
      reinterpret_cast<const uint8_t*>(cuda_nccl_split_send_buf_.RawDataReadOnly()),
      reinterpret_cast<uint8_t*>(cuda_nccl_split_recv_buf_.RawData()),
      send_slots * sizeof(NCCLCompactSplitInfo), ncclUint8, nccl_communicator_, nccl_stream_);
  RecordNCCLTraffic(&nccl_split_bytes_sent_,
                    static_cast<uint64_t>(send_slots) * sizeof(NCCLCompactSplitInfo) *
                        static_cast<uint64_t>(nccl_num_ranks_),
                    /*is_allreduce=*/false);
  LaunchNCCLReduceLevelBestSplits(descs, dls, cuda_nccl_split_recv_buf_.RawDataReadOnly(),
                                  nccl_num_ranks_, num_pairs, leaf_splits, nccl_stream_);
  CUDASUCCESS_OR_FATAL(cudaEventRecord(nccl_splits_done_event_, nccl_stream_));
  CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(caller_stream, nccl_splits_done_event_, 0));
}

void CUDASingleGPUTreeLearner::NCCLAllGatherPairBestSplitsDevice(
    const int smaller_leaf,
    const int larger_leaf,
    cudaStream_t caller_stream) {
  if (nccl_num_ranks_ < 2) return;
  const size_t send_slots = 2;
  const size_t recv_slots = send_slots * static_cast<size_t>(nccl_num_ranks_);
  if (cuda_nccl_split_send_buf_.Size() < send_slots ||
      cuda_nccl_split_recv_buf_.Size() < recv_slots) {
    SynchronizeCUDAStream(nccl_stream_, __FILE__, __LINE__);
    if (cuda_nccl_split_send_buf_.Size() < send_slots) {
      cuda_nccl_split_send_buf_.Resize(send_slots);
    }
    if (cuda_nccl_split_recv_buf_.Size() < recv_slots) {
      cuda_nccl_split_recv_buf_.Resize(recv_slots);
    }
  }
  CUDASUCCESS_OR_FATAL(cudaEventRecord(nccl_caller_ready_event_, caller_stream));
  CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(nccl_stream_, nccl_caller_ready_event_, 0));
  CUDASplitInfo* leaf_splits = cuda_best_split_finder_->mutable_leaf_best_split_info_ptr(0);
  const int* inner_to_real = cuda_nccl_inner_to_real_feature_.Size() == 0
                                 ? nullptr
                                 : cuda_nccl_inner_to_real_feature_.RawDataReadOnly();
  LaunchNCCLPackPairBestSplits(smaller_leaf, larger_leaf, leaf_splits, inner_to_real,
                               cuda_nccl_split_send_buf_.RawData(), nccl_stream_);
  NCCLAllGather<uint8_t>(
      reinterpret_cast<const uint8_t*>(cuda_nccl_split_send_buf_.RawDataReadOnly()),
      reinterpret_cast<uint8_t*>(cuda_nccl_split_recv_buf_.RawData()),
      send_slots * sizeof(NCCLCompactSplitInfo), ncclUint8, nccl_communicator_, nccl_stream_);
  RecordNCCLTraffic(&nccl_split_bytes_sent_,
                    static_cast<uint64_t>(send_slots) * sizeof(NCCLCompactSplitInfo) *
                        static_cast<uint64_t>(nccl_num_ranks_),
                    /*is_allreduce=*/false);
  LaunchNCCLReducePairBestSplits(smaller_leaf, larger_leaf,
                                 cuda_nccl_split_recv_buf_.RawDataReadOnly(),
                                 nccl_num_ranks_, leaf_splits, nccl_stream_);
  CUDASUCCESS_OR_FATAL(cudaEventRecord(nccl_splits_done_event_, nccl_stream_));
  CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(caller_stream, nccl_splits_done_event_, 0));
}

void CUDASingleGPUTreeLearner::NCCLSyncDeviceLevelChildCounts(
    const CUDAHybridApplyDescriptor* apply_descs,
    const CUDADeviceLevelState* dls,
    const int max_splits,
    cudaStream_t caller_stream) {
  if (max_splits <= 0) return;
  CUDASUCCESS_OR_FATAL(cudaEventRecord(nccl_caller_ready_event_, caller_stream));
  CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(nccl_stream_, nccl_caller_ready_event_, 0));
  LaunchNCCLGatherLevelChildCounts(apply_descs, cuda_data_partition_->cuda_leaf_num_data(),
                                   dls, cuda_nccl_child_counts_buf_.RawData(), max_splits,
                                   nccl_stream_);
  NCCLAllReduce<data_size_t>(cuda_nccl_child_counts_buf_.RawDataReadOnly(),
                             cuda_nccl_child_counts_buf_.RawData(),
                             static_cast<size_t>(2) * static_cast<size_t>(max_splits),
                             ncclInt32, ncclSum, nccl_communicator_, nccl_stream_);
  RecordNCCLTraffic(&nccl_meta_bytes_sent_,
                    static_cast<uint64_t>(2 * max_splits) * sizeof(data_size_t),
                    /*is_allreduce=*/true);
  CUDASUCCESS_OR_FATAL(cudaEventRecord(nccl_reduce_done_event_, nccl_stream_));
  CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(caller_stream, nccl_reduce_done_event_, 0));
}

bool CUDASingleGPUTreeLearner::BuildNCCLReduceBinIndex() {
  // Forced splits may reference features excluded by feature_fraction; reduce all bins so
  // every rank computes identical forced-split gains.
  if (forced_split_json_ != nullptr && !forced_split_json_->is_null()) {
    nccl_reduce_num_bins_ = 0;
    return false;
  }
  // Only worth it when feature_fraction sampling actually excludes features.
  if (!cuda_histogram_constructor_->any_feature_unused_bytree()) {
    nccl_reduce_num_bins_ = 0;
    return false;
  }
  const std::vector<uint8_t>& used = cuda_histogram_constructor_->host_bin_used_bytree();
  if (static_cast<int>(used.size()) != num_total_bin_) {
    nccl_reduce_num_bins_ = 0;
    return false;
  }
  std::vector<int> idx;
  idx.reserve(used.size());
  for (int b = 0; b < num_total_bin_; ++b) {
    if (used[b]) idx.push_back(b);
  }
  // compaction costs a gather + a scatter; only pay it when it removes real
  // traffic (the collective is latency-bound below a few tens of KB anyway)
  if (idx.empty() || static_cast<double>(idx.size()) > 0.75 * num_total_bin_) {
    nccl_reduce_num_bins_ = 0;
    return false;
  }
  nccl_reduce_num_bins_ = static_cast<int>(idx.size());
  if (cuda_nccl_reduce_bin_idx_.Size() < idx.size()) {
    cuda_nccl_reduce_bin_idx_.Resize(idx.size());
    cuda_nccl_reduce_buf_.Resize(idx.size() * 2);
  }
  CopyFromHostToCUDADevice<int>(cuda_nccl_reduce_bin_idx_.RawData(), idx.data(),
                                idx.size(), __FILE__, __LINE__);
  return true;
}

void CUDASingleGPUTreeLearner::NCCLReduceHistogram(const int pipeline, const int smaller_leaf_index) {
  // ConstructHistogramForLeaf is ASYNC: it records construct_done_events_ on
  // the construct stream rather than syncing. The all-reduce below runs on
  // nccl_stream_, a DIFFERENT stream, so without this wait it can read the
  // histogram while it is still being built -- reducing garbage, and doing so
  // nondeterministically per rank. That produced wrong gains, ranks that grew
  // different trees, and ultimately a hang when they issued different numbers
  // of collectives. (The trailing SynchronizeCUDAStream already orders the
  // finder AFTER the reduce; only this edge was missing.)
  const cudaEvent_t hist_event = cuda_histogram_constructor_->construct_done_events()[pipeline];
  CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(nccl_stream_, hist_event, 0));
  if (config_->use_quantized_grad) {
    hist_t* smaller_leaf_hist_pointer = cuda_histogram_constructor_->cuda_hist_pointer() +
      static_cast<size_t>(leaf_to_hist_index_map_[smaller_leaf_index]) * static_cast<size_t>(num_total_bin_) * 2;
    const int8_t bit_size = cuda_gradient_discretizer_->GetHistBitsInLeaf<true>(smaller_leaf_index);
    if (bit_size == 32) {
      RecordNCCLTraffic(&nccl_hist_bytes_sent_, static_cast<uint64_t>(num_total_bin_) * sizeof(int64_t), true);
      NCCLAllReduce<int64_t>(
        reinterpret_cast<const int64_t*>(smaller_leaf_hist_pointer),
        reinterpret_cast<int64_t*>(smaller_leaf_hist_pointer),
        static_cast<size_t>(num_total_bin_),
        ncclInt64,
        ncclSum,
        nccl_communicator_,
        nccl_stream_);
    } else if (bit_size <= 16) {
      RecordNCCLTraffic(&nccl_hist_bytes_sent_, static_cast<uint64_t>(num_total_bin_) * sizeof(int32_t), true);
      NCCLAllReduce<int32_t>(
        reinterpret_cast<const int32_t*>(smaller_leaf_hist_pointer),
        reinterpret_cast<int32_t*>(smaller_leaf_hist_pointer),
        static_cast<size_t>(num_total_bin_),
        ncclInt32,
        ncclSum,
        nccl_communicator_,
        nccl_stream_);
    }
  } else if (cuda_histogram_constructor_->hist_fp32()) {
    float* smaller_leaf_hist_pointer = reinterpret_cast<float*>(
        cuda_histogram_constructor_->cuda_hist_pointer() +
        leaf_to_hist_index_map_[smaller_leaf_index] * num_total_bin_ * 2);
    if (nccl_reduce_num_bins_ > 0) {
      RecordNCCLTraffic(&nccl_hist_bytes_sent_, static_cast<uint64_t>(nccl_reduce_num_bins_) * 2 * sizeof(float), true);
      float* fbuf = reinterpret_cast<float*>(cuda_nccl_reduce_buf_.RawData());
      LaunchNCCLGatherBinsFP32(smaller_leaf_hist_pointer, fbuf,
                               nccl_reduce_num_bins_, nccl_stream_);
      NCCLAllReduce<float>(
        fbuf,
        fbuf,
        static_cast<size_t>(nccl_reduce_num_bins_) * 2,
        ncclFloat32,
        ncclSum,
        nccl_communicator_,
        nccl_stream_);
      LaunchNCCLScatterBinsFP32(fbuf, smaller_leaf_hist_pointer,
                                nccl_reduce_num_bins_, nccl_stream_);
    } else {
      RecordNCCLTraffic(&nccl_hist_bytes_sent_, static_cast<uint64_t>(num_total_bin_) * 2 * sizeof(float), true);
      NCCLAllReduce<float>(
        smaller_leaf_hist_pointer,
        smaller_leaf_hist_pointer,
        static_cast<size_t>(num_total_bin_) * 2,
        ncclFloat32,
        ncclSum,
        nccl_communicator_,
        nccl_stream_);
    }
  } else {
    hist_t* smaller_leaf_hist_pointer = cuda_histogram_constructor_->cuda_hist_pointer() +
        static_cast<size_t>(leaf_to_hist_index_map_[smaller_leaf_index]) * static_cast<size_t>(num_total_bin_) * 2;
    if (nccl_reduce_num_bins_ > 0) {
      RecordNCCLTraffic(&nccl_hist_bytes_sent_, static_cast<uint64_t>(nccl_reduce_num_bins_) * 2 * sizeof(double), true);
      // ship only the bins this tree's feature sample can read
      LaunchNCCLGatherBins(smaller_leaf_hist_pointer, cuda_nccl_reduce_buf_.RawData(),
                           nccl_reduce_num_bins_, nccl_stream_);
      NCCLAllReduce<double>(
        cuda_nccl_reduce_buf_.RawData(),
        cuda_nccl_reduce_buf_.RawData(),
        static_cast<size_t>(nccl_reduce_num_bins_) * 2,
        ncclFloat64,
        ncclSum,
        nccl_communicator_,
        nccl_stream_);
      LaunchNCCLScatterBins(cuda_nccl_reduce_buf_.RawData(), smaller_leaf_hist_pointer,
                            nccl_reduce_num_bins_, nccl_stream_);
    } else {
      RecordNCCLTraffic(&nccl_hist_bytes_sent_, static_cast<uint64_t>(num_total_bin_) * 2 * sizeof(hist_t), true);
      NCCLAllReduce<hist_t>(
        smaller_leaf_hist_pointer,
        smaller_leaf_hist_pointer,
        static_cast<size_t>(num_total_bin_) * 2,
        ncclFloat64,
        ncclSum,
        nccl_communicator_,
        nccl_stream_);
    }
  }
  SynchronizeCUDAStream(nccl_stream_, __FILE__, __LINE__);
}

void CUDASingleGPUTreeLearner::NCCLReduceVectorPairHistograms(
    const int smaller_leaf_index, const int num_targets, const uint8_t smaller_num_bits) {
  if (num_targets <= 0 || num_total_bin_ <= 0) return;
  CUDASUCCESS_OR_FATAL(cudaEventRecord(nccl_caller_ready_event_, cuda_histogram_constructor_->hist_stream()));
  CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(nccl_stream_, nccl_caller_ready_event_, 0));
  // Read the exact device histogram pointer written by VectorPlaneFanOutKernel / InitValues
  // rather than relying on host leaf_to_hist_index_map_ (which is not updated during a
  // hybrid level-wise prefix).
  hist_t* base_hist = nullptr;
  CopyFromCUDADeviceToHostAsync<hist_t*>(
      &base_hist, &vec_plane_structs_.RawDataReadOnly()->hist_in_leaf, 1,
      nccl_stream_, __FILE__, __LINE__);
  SynchronizeCUDAStream(nccl_stream_, __FILE__, __LINE__);
  const size_t plane_stride = static_cast<size_t>(num_total_bin_) * 2;
  const size_t leaf_stride = plane_stride * static_cast<size_t>(num_targets);
  if (leaf_num_data_[smaller_leaf_index] == 0) {
    // Ranks with 0 local rows in the smaller leaf skipped ConstructHistogramForLeaf;
    // zero their histogram slots so NCCLAllReduce sums exact zeros from empty ranks.
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(base_hist, 0, leaf_stride * sizeof(hist_t), nccl_stream_));
  }
  if (config_->use_quantized_grad) {
    const bool use_16 = (smaller_num_bits <= 16);
    const size_t elem_bytes = use_16 ? sizeof(int32_t) : sizeof(int64_t);
    RecordNCCLTraffic(&nccl_hist_bytes_sent_,
                      static_cast<uint64_t>(num_targets) * static_cast<uint64_t>(num_total_bin_) * elem_bytes,
                      /*is_allreduce=*/true);
    NCCLGroupStart();
    for (int t = 0; t < num_targets; ++t) {
      hist_t* p_hist = base_hist + static_cast<size_t>(t) * plane_stride;
      if (use_16) {
        int32_t* p32 = reinterpret_cast<int32_t*>(p_hist);
        NCCLAllReduce<int32_t>(p32, p32, static_cast<size_t>(num_total_bin_),
                               ncclInt32, ncclSum, nccl_communicator_, nccl_stream_);
      } else {
        int64_t* p64 = reinterpret_cast<int64_t*>(p_hist);
        NCCLAllReduce<int64_t>(p64, p64, static_cast<size_t>(num_total_bin_),
                               ncclInt64, ncclSum, nccl_communicator_, nccl_stream_);
      }
    }
    NCCLGroupEnd();
  } else if (cuda_histogram_constructor_->hist_fp32()) {
    RecordNCCLTraffic(&nccl_hist_bytes_sent_,
                      static_cast<uint64_t>(num_targets) * static_cast<uint64_t>(num_total_bin_) * 2 * sizeof(float),
                      /*is_allreduce=*/true);
    NCCLGroupStart();
    for (int t = 0; t < num_targets; ++t) {
      float* pf = reinterpret_cast<float*>(base_hist + static_cast<size_t>(t) * plane_stride);
      NCCLAllReduce<float>(pf, pf, static_cast<size_t>(num_total_bin_) * 2,
                           ncclFloat32, ncclSum, nccl_communicator_, nccl_stream_);
    }
    NCCLGroupEnd();
  } else {
    RecordNCCLTraffic(&nccl_hist_bytes_sent_,
                      static_cast<uint64_t>(leaf_stride) * sizeof(hist_t),
                      /*is_allreduce=*/true);
    NCCLAllReduce<hist_t>(base_hist, base_hist, leaf_stride,
                          ncclFloat64, ncclSum, nccl_communicator_, nccl_stream_);
  }
  CUDASUCCESS_OR_FATAL(cudaEventRecord(nccl_reduce_done_event_, nccl_stream_));
  CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(cuda_histogram_constructor_->hist_stream(), nccl_reduce_done_event_, 0));
}

void CUDASingleGPUTreeLearner::InitRawDataCUDA(const Dataset* train_data) {
  if (!train_data->has_raw()) {
    Log::Fatal("split_axis=sparse_oblique needs a Dataset constructed with split_axis=sparse_oblique "
               "(it keeps the raw feature values that oblique projections are evaluated on).");
  }
  num_numeric_features_ = train_data->num_numeric_features();
  const int num_features = train_data->num_features();
  inner_feature_to_numeric_col_.assign(num_features, -1);
  int col = 0;
  for (int feat = 0; feat < num_features; ++feat) {
    if (train_data->FeatureBinMapper(feat)->bin_type() == BinType::NumericalBin) {
      inner_feature_to_numeric_col_[feat] = col;
      ++col;
    }
  }
  CHECK_EQ(col, num_numeric_features_);
  LinearLeafSolver::ComputeFeatureRobustScales(train_data, &linear_feature_scales_);
  if (num_numeric_features_ == 0) {
    return;
  }
  const size_t total = static_cast<size_t>(num_numeric_features_) * static_cast<size_t>(num_data_);
  cuda_raw_data_double_.Resize(total);
  std::vector<double> widen_buf;
  for (int feat = 0; feat < num_features; ++feat) {
    const int c = inner_feature_to_numeric_col_[feat];
    if (c < 0) {
      continue;
    }
    double* dst = cuda_raw_data_double_.RawData() + static_cast<size_t>(c) * static_cast<size_t>(num_data_);
    const double* src_d = train_data->raw_index_double(feat);
    if (src_d != nullptr) {
      CopyFromHostToCUDADevice<double>(dst, src_d, static_cast<size_t>(num_data_), __FILE__, __LINE__);
    } else {
      widen_buf.resize(static_cast<size_t>(num_data_));
      const float* src_f = train_data->raw_index(feat);
      for (data_size_t r = 0; r < num_data_; ++r) {
        widen_buf[static_cast<size_t>(r)] = static_cast<double>(src_f[r]);
      }
      CopyFromHostToCUDADevice<double>(dst, widen_buf.data(), static_cast<size_t>(num_data_), __FILE__, __LINE__);
    }
  }
}

void CUDASingleGPUTreeLearner::InitLinearTreeCUDA(const Dataset* train_data) {
  // as LinearTreeLearner::InitLinear (f91ce972): the linear models are fit on the raw feature values, which a Dataset
  // keeps only when it was constructed with linear_tree=true; raw_index() below read the empty buffer (segfault)
  if (!train_data->has_raw()) {
    Log::Fatal("linear_tree=true needs a Dataset constructed with linear_tree=true (it keeps the raw feature "
               "values the linear models are fit on)");
  }
  num_numeric_features_ = train_data->num_numeric_features();
  const int num_features = train_data->num_features();
  // Reproduce Dataset::numeric_feature_map_: numeric features numbered in feature order.
  inner_feature_to_numeric_col_.assign(num_features, -1);
  int col = 0;
  for (int feat = 0; feat < num_features; ++feat) {
    if (train_data->FeatureBinMapper(feat)->bin_type() == BinType::NumericalBin) {
      inner_feature_to_numeric_col_[feat] = col;
      ++col;
    }
  }
  CHECK_EQ(col, num_numeric_features_);
  // features whose raw values hold a NaN (CPU LinearTreeLearner::InitLinear's contains_nan_)
  linear_contains_nan_.assign(num_features, 0);
  linear_col_contains_nan_.assign(num_numeric_features_, 0);
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int feat = 0; feat < num_features; ++feat) {
    const int num_col = inner_feature_to_numeric_col_[feat];
    if (num_col >= 0) {
      const float* values = train_data->raw_index(feat);
      for (data_size_t i = 0; i < train_data->num_data(); ++i) {
        if (!std::isfinite(values[i])) {
          linear_contains_nan_[feat] = 1;
          linear_col_contains_nan_[num_col] = 1;
          break;
        }
      }
    }
  }
#ifdef USE_NCCL
  if (nccl_communicator_ != nullptr && num_features > 0) {
    std::vector<int32_t> nan_i32(static_cast<size_t>(num_features), 0);
    for (int f = 0; f < num_features; ++f) {
      nan_i32[static_cast<size_t>(f)] = linear_contains_nan_[static_cast<size_t>(f)] ? 1 : 0;
    }
    CUDAVector<int32_t> d_nan(static_cast<size_t>(num_features));
    CopyFromHostToCUDADevice<int32_t>(d_nan.RawData(), nan_i32.data(),
                                      static_cast<size_t>(num_features), __FILE__, __LINE__);
    NCCLAllReduce<int32_t>(d_nan.RawDataReadOnly(), d_nan.RawData(),
                           static_cast<size_t>(num_features), ncclInt32, ncclMax,
                           nccl_communicator_, nullptr);
    CopyFromCUDADeviceToHost<int32_t>(nan_i32.data(), d_nan.RawDataReadOnly(),
                                      static_cast<size_t>(num_features), __FILE__, __LINE__);
    for (int f = 0; f < num_features; ++f) {
      linear_contains_nan_[static_cast<size_t>(f)] = nan_i32[static_cast<size_t>(f)] != 0 ? 1 : 0;
      const int num_col = inner_feature_to_numeric_col_[static_cast<size_t>(f)];
      if (num_col >= 0) {
        linear_col_contains_nan_[static_cast<size_t>(num_col)] =
            linear_contains_nan_[static_cast<size_t>(f)];
      }
    }
  }
#endif
  LinearLeafSolver::ComputeFeatureRobustScales(train_data, &linear_feature_scales_);
  if (num_numeric_features_ == 0) {
    return;
  }
  // Upload raw (un-binned) float columns, feature-major, matching host raw_index().
  const size_t total = static_cast<size_t>(num_numeric_features_) * static_cast<size_t>(num_data_);
  cuda_raw_data_.Resize(total);
  for (int feat = 0; feat < num_features; ++feat) {
    const int c = inner_feature_to_numeric_col_[feat];
    if (c < 0) {
      continue;
    }
    CopyFromHostToCUDADevice<float>(
      cuda_raw_data_.RawData() + static_cast<size_t>(c) * static_cast<size_t>(num_data_),
      train_data->raw_index(feat), static_cast<size_t>(num_data_), __FILE__, __LINE__);
  }
}

bool CUDASingleGPUTreeLearner::LinearSplitsContainNan(const Tree* tree) const {
  for (int i = 0; i < tree->num_leaves() - 1; ++i) {
    const int inner = train_data_->InnerFeatureIndex(tree->split_feature(i));
    if (inner >= 0 && linear_contains_nan_[inner]) {
      return true;
    }
  }
  return false;
}

void CUDASingleGPUTreeLearner::CalculateLinearCUDA(
    CUDATree* tree, const score_t* gradients, const score_t* hessians, bool is_first_tree) {
  tree->SetIsLinear(true);
  const int num_leaves = tree->num_leaves();

  if (is_first_tree) {
    // First tree: leaf_const = leaf output, no coefficients (matches CPU CalculateLinear).
    for (int leaf = 0; leaf < num_leaves; ++leaf) {
      tree->SetLeafConst(leaf, tree->LeafOutput(leaf));
    }
    return;
  }

  // ---- build per-leaf numeric feature lists from branch features (non-refit path) ----
  std::vector<std::vector<int>> leaf_feat_inner(num_leaves);  // inner feature indices
  std::vector<int> host_num_feat(num_leaves, 0);
  std::vector<int> feat_offset(num_leaves + 1, 0);
  std::vector<int> feat_col_flat;
  for (int leaf = 0; leaf < num_leaves; ++leaf) {
    std::vector<int> raw_features = tree->branch_features(leaf);
    std::sort(raw_features.begin(), raw_features.end());
    raw_features.erase(std::unique(raw_features.begin(), raw_features.end()), raw_features.end());
    for (int real_feat : raw_features) {
      const int inner = train_data_->InnerFeatureIndex(real_feat);
      if (inner < 0) {
        continue;
      }
      if (train_data_->FeatureBinMapper(inner)->bin_type() == BinType::NumericalBin) {
        leaf_feat_inner[leaf].push_back(inner);
        feat_col_flat.push_back(inner_feature_to_numeric_col_[inner]);
      }
    }
    const int nf = static_cast<int>(leaf_feat_inner[leaf].size());
    // bounds the gram's entry count and the row staging of the reduction kernel
    CHECK_LE(nf, 256);
    host_num_feat[leaf] = nf;
    feat_offset[leaf + 1] = feat_offset[leaf] + nf;
  }

  // ---- per-leaf normal equations on the device (fixed-order reduction over the leaf windows) ----
  std::vector<double> h_gram;
  std::vector<int> gram_offset;
  std::vector<int> h_nonzero;
  LaunchCalcLinearGramKernel(host_num_feat, feat_offset, feat_col_flat, gradients, hessians,
                             &h_gram, &gram_offset, &h_nonzero);

  // ---- per-leaf solve (shared host LinearLeafSolver, matching CPU exactly) + store into tree ----
  // a leaf model is fitted on the leaf's complete rows; with a NaN in a split feature, a leaf without linear
  // features (only categorical ones on its path) counts none and keeps the constant (CPU CalculateLinear<true>)
  const bool has_nan = LinearSplitsContainNan(tree);
  const double lambda = config_->linear_lambda;
  const bool use_hessian_prior =
      !share_state_->is_constant_hessian &&
      !LinearLeafSolver::IsFixedHessianObjective(config_->objective);
  const double max_delta_step =
      LinearLeafSolver::EffectiveLinearMaxDeltaStep(*config_, refit_ignore_auto_max_delta_step_);
  const double min_sum_hessian = config_->min_sum_hessian_in_leaf;
  const double learning_rate = config_->learning_rate;
  const double* const feature_scales_ptr =
      linear_feature_scales_.empty() ? nullptr : linear_feature_scales_.data();
  const int num_feature_scales = static_cast<int>(linear_feature_scales_.size());
  std::vector<double> leaf_h_vec(static_cast<size_t>(num_leaves), 0.0);
  std::vector<int> leaf_c_vec(static_cast<size_t>(num_leaves), 0);
  for (int leaf = 0; leaf < num_leaves; ++leaf) {
    const int num_feat = host_num_feat[leaf];
    const int complete_rows = (has_nan && num_feat == 0) ? 0 : h_nonzero[leaf];
    leaf_c_vec[static_cast<size_t>(leaf)] = complete_rows;
    if (complete_rows <= 0) continue;
    const size_t dim = static_cast<size_t>(num_feat) + 1;
    const double* xthx = h_gram.data() + gram_offset[leaf] + dim;
    leaf_h_vec[static_cast<size_t>(leaf)] = xthx[dim * (dim + 1) / 2 - 1];
  }
  const double tree_mean_h = LinearLeafSolver::ComputeTreeMeanHessian(
      num_leaves, leaf_h_vec.data(), leaf_c_vec.data());
  for (int leaf = 0; leaf < num_leaves; ++leaf) {
    const int num_feat = host_num_feat[leaf];
    const int complete_rows = leaf_c_vec[static_cast<size_t>(leaf)];
    if (LinearLeafSolver::KeepsConstant(num_feat, complete_rows, config_->min_data_in_leaf, nullptr, leaf, false)) {
      // too few complete rows for a linear model: a constant leaf (CPU non-refit branch, #1548)
      tree->SetLeafConst(leaf, tree->LeafOutput(leaf));
      continue;
    }
    const double* xtg = h_gram.data() + gram_offset[leaf];
    const double* xthx = xtg + num_feat + 1;
    LinearLeafSolver::SolveOptions solve_opts;
    solve_opts.stabilize = true;
    solve_opts.use_hessian_prior = use_hessian_prior;
    solve_opts.leaf_count = complete_rows;
    solve_opts.tree_mean_h = tree_mean_h;
    solve_opts.max_delta_step = max_delta_step;
    solve_opts.min_sum_hessian = min_sum_hessian;
    solve_opts.learning_rate = learning_rate;
    solve_opts.feature_scales = feature_scales_ptr;
    solve_opts.num_feature_scales = num_feature_scales;
    // Device-agnostic solve + store, shared with the CPU LinearTreeLearner.
    LinearLeafSolver::SolveAndStore(
        tree, leaf, num_feat, xthx, xtg,
        leaf_feat_inner[leaf], train_data_, lambda,
        /*is_refit=*/false, /*decay_rate=*/0.0, /*shrinkage=*/0.0, /*old_coeff_idx=*/{},
        solve_opts);
  }
}

void CUDASingleGPUTreeLearner::RefitLinearCUDA(CUDATree* tree, const Tree& old_tree,
                                               const std::vector<int>& leaf_pred, const score_t* gradients,
                                               const score_t* hessians) const {
  const int num_leaves = tree->num_leaves();
  const data_size_t num_rows = static_cast<data_size_t>(leaf_pred.size());

  const bool has_nan = LinearSplitsContainNan(tree);

  // ---- per-leaf numeric features from the tree's own leaf models (refit path) ----
  std::vector<std::vector<int>> leaf_feat_inner(num_leaves);
  std::vector<std::vector<int>> leaf_old_coeff_idx(num_leaves);
  std::vector<int> host_num_feat(num_leaves, 0);
  std::vector<int> feat_offset(num_leaves + 1, 0);
  std::vector<int> feat_col_flat;
  for (int leaf = 0; leaf < num_leaves; ++leaf) {
    std::vector<int> raw_features = tree->LeafFeatures(leaf);
    std::sort(raw_features.begin(), raw_features.end());
    raw_features.erase(std::unique(raw_features.begin(), raw_features.end()), raw_features.end());
    for (size_t j = 0; j < raw_features.size(); ++j) {
      // absent from the refit dataset (e.g. filtered as constant): skipped, as on the CPU
      const int inner = train_data_->InnerFeatureIndex(raw_features[j]);
      if (inner < 0) {
        continue;
      }
      if (train_data_->FeatureBinMapper(inner)->bin_type() == BinType::NumericalBin) {
        leaf_feat_inner[leaf].push_back(inner);
        leaf_old_coeff_idx[leaf].push_back(static_cast<int>(j));
        feat_col_flat.push_back(inner_feature_to_numeric_col_[inner]);
      }
    }
    const int nf = static_cast<int>(leaf_feat_inner[leaf].size());
    CHECK_LE(nf, 256);
    host_num_feat[leaf] = nf;
    feat_offset[leaf + 1] = feat_offset[leaf] + nf;
  }

  // ---- the refit rows grouped by leaf: ResetByLeafPred replaces only the row -> leaf map, not the windows ----
  LinearGramWindows windows;
  windows.start.assign(num_leaves, 0);
  windows.num.assign(num_leaves, 0);
  for (data_size_t i = 0; i < num_rows; ++i) {
    ++windows.num[leaf_pred[i]];
  }
  for (int leaf = 1; leaf < num_leaves; ++leaf) {
    windows.start[leaf] = windows.start[leaf - 1] + windows.num[leaf - 1];
  }
  std::vector<data_size_t> next(windows.start);
  std::vector<data_size_t> indices(std::max<data_size_t>(num_rows, 1));
  for (data_size_t i = 0; i < num_rows; ++i) {
    indices[next[leaf_pred[i]]++] = i;
  }
  if (cuda_refit_linear_indices_.Size() < indices.size()) {
    cuda_refit_linear_indices_.ResizeDiscard(indices.size());
  }
  if (num_rows > 0) {
    CopyFromHostToCUDADevice<data_size_t>(cuda_refit_linear_indices_.RawData(), indices.data(),
                                          static_cast<size_t>(num_rows), __FILE__, __LINE__);
  }
  windows.cuda_indices = cuda_refit_linear_indices_.RawData();

  std::vector<double> h_gram;
  std::vector<int> gram_offset;
  std::vector<int> h_nonzero;
  LaunchCalcLinearGramKernel(host_num_feat, feat_offset, feat_col_flat, gradients, hessians,
                             &h_gram, &gram_offset, &h_nonzero, &windows);

  const double lambda = config_->linear_lambda;
  const double shrinkage = tree->shrinkage();
  const double decay_rate = config_->refit_decay_rate;
  const bool use_hessian_prior =
      !share_state_->is_constant_hessian &&
      !LinearLeafSolver::IsFixedHessianObjective(config_->objective);
  const double max_delta_step =
      LinearLeafSolver::EffectiveLinearMaxDeltaStep(*config_, refit_ignore_auto_max_delta_step_);
  const double min_sum_hessian = config_->min_sum_hessian_in_leaf;
  const double learning_rate = config_->learning_rate;
  const double* const feature_scales_ptr =
      linear_feature_scales_.empty() ? nullptr : linear_feature_scales_.data();
  const int num_feature_scales = static_cast<int>(linear_feature_scales_.size());
  std::vector<double> leaf_h_vec(static_cast<size_t>(num_leaves), 0.0);
  std::vector<int> leaf_c_vec(static_cast<size_t>(num_leaves), 0);
  for (int leaf = 0; leaf < num_leaves; ++leaf) {
    const int num_feat = host_num_feat[leaf];
    const int complete_rows = (has_nan && num_feat == 0) ? 0 : h_nonzero[leaf];
    leaf_c_vec[static_cast<size_t>(leaf)] = complete_rows;
    if (complete_rows <= 0) continue;
    const size_t dim = static_cast<size_t>(num_feat) + 1;
    const double* xthx = h_gram.data() + gram_offset[leaf] + dim;
    leaf_h_vec[static_cast<size_t>(leaf)] = xthx[dim * (dim + 1) / 2 - 1];
  }
  const double tree_mean_h = LinearLeafSolver::ComputeTreeMeanHessian(
      num_leaves, leaf_h_vec.data(), leaf_c_vec.data());
  const bool plain_leaves_constant = LinearLeafSolver::PlainLeavesKeepConstant(&old_tree, config_->lambda_l1);
  for (int leaf = 0; leaf < num_leaves; ++leaf) {
    const int num_feat = host_num_feat[leaf];
    const int complete_rows = leaf_c_vec[static_cast<size_t>(leaf)];
    if (LinearLeafSolver::KeepsConstant(num_feat, complete_rows, config_->min_data_in_leaf, &old_tree, leaf,
                                        plain_leaves_constant)) {
      // a constant leaf (CPU refit branch)
      LinearLeafSolver::StoreRefitConstant(tree, old_tree, leaf, leaf_feat_inner[leaf], leaf_old_coeff_idx[leaf],
                                           train_data_, decay_rate);
      continue;
    }
    const double* xtg = h_gram.data() + gram_offset[leaf];
    const double* xthx = xtg + num_feat + 1;
    LinearLeafSolver::SolveOptions solve_opts;
    solve_opts.stabilize = true;
    solve_opts.use_hessian_prior = use_hessian_prior;
    solve_opts.leaf_count = complete_rows;
    solve_opts.tree_mean_h = tree_mean_h;
    solve_opts.max_delta_step = max_delta_step;
    solve_opts.min_sum_hessian = min_sum_hessian;
    solve_opts.learning_rate = learning_rate;
    solve_opts.feature_scales = feature_scales_ptr;
    solve_opts.num_feature_scales = num_feature_scales;
    solve_opts.old_tree = &old_tree;
    LinearLeafSolver::SolveAndStore(
        tree, leaf, num_feat, xthx, xtg, leaf_feat_inner[leaf], train_data_, lambda,
        /*is_refit=*/true, decay_rate, shrinkage, leaf_old_coeff_idx[leaf],
        solve_opts);
  }
}

void CUDASingleGPUTreeLearner::BuildAndUploadLinearScoreModel(const Tree* tree) const {
  // Read the tree's current (already-shrunk-by-learning-rate) per-leaf linear model
  // and flatten it for the score kernel. Mirrors the CPU LinearTreeLearner reading
  // tree->LeafConst/LeafCoeffs/LeafFeaturesInner at score time.
  const int num_leaves = tree->num_leaves();
  std::vector<double> leaf_const(num_leaves), leaf_output(num_leaves);
  std::vector<int> num_coeff(num_leaves, 0), coeff_offset(num_leaves + 1, 0);
  std::vector<double> coeff_flat;
  std::vector<int> coeff_col;
  for (int leaf = 0; leaf < num_leaves; ++leaf) {
    leaf_const[leaf] = tree->LeafConst(leaf);
    leaf_output[leaf] = tree->LeafOutput(leaf);
    const std::vector<double>& c = tree->LeafCoeffs(leaf);
    const std::vector<int>& inner = tree->LeafFeaturesInner(leaf);
    for (size_t i = 0; i < c.size(); ++i) {
      coeff_flat.push_back(c[i]);
      coeff_col.push_back(inner_feature_to_numeric_col_[inner[i]]);
    }
    num_coeff[leaf] = static_cast<int>(c.size());
    coeff_offset[leaf + 1] = coeff_offset[leaf] + num_coeff[leaf];
  }
  cuda_linear_leaf_const_.InitFromHostVector(leaf_const);
  cuda_linear_leaf_output_.InitFromHostVector(leaf_output);
  cuda_linear_leaf_num_coeff_.InitFromHostVector(num_coeff);
  cuda_linear_leaf_coeff_offset_.InitFromHostVector(coeff_offset);
  if (coeff_flat.empty()) {  // CUDAVector cannot init from an empty vector
    cuda_linear_leaf_coeff_.Resize(1);
    cuda_linear_leaf_coeff_col_.Resize(1);
  } else {
    cuda_linear_leaf_coeff_.InitFromHostVector(coeff_flat);
    cuda_linear_leaf_coeff_col_.InitFromHostVector(coeff_col);
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
