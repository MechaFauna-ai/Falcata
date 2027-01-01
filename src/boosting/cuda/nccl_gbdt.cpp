/*!
 * Copyright (c) 2023-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2023-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/falcata_plan.h>
#include <Falcata/metric.h>
#include <Falcata/network.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Falcata/cuda/cuda_device_sm.hpp>
#include <Falcata/utils/row_mult.hpp>

#include "../dart.hpp"
#include "../rf.hpp"
#include "../../treelearner/vector_leaf_reg.hpp"
#include "nccl_gbdt.hpp"
#include "nccl_gbdt_component.hpp"

#ifdef USE_CUDA

namespace Falcata {

template <typename GBDT_T>
NCCLGBDT<GBDT_T>::NCCLGBDT(): GBDT_T() {}

template <typename GBDT_T>
NCCLGBDT<GBDT_T>::~NCCLGBDT() {}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::InitNCCLComponents(const Config* gbdt_config, const Dataset* train_data) {
  if (gbdt_config->num_machines > 1 ||
      (gbdt_config->tree_learner != std::string("serial") &&
       gbdt_config->tree_learner != std::string("feature"))) {
    Log::Fatal("Currently cuda version only supports training on a single machine. "
               "Supported learners: tree_learner=serial, or tree_learner=feature with num_gpu>1 "
               "(got tree_learner=%s, num_gpu=%d, num_machines=%d).",
               gbdt_config->tree_learner.c_str(), gbdt_config->num_gpu, gbdt_config->num_machines);
  }
  if (this->objective_function_ != nullptr && !this->boosting_on_gpu_) {
    Log::Fatal("Multi-GPU training (num_gpu > 1) requires a CUDA-supported objective with device-side gradients "
               "(got objective=%s; ensure rf_device_objective is not disabled).",
               gbdt_config->objective.c_str());
  }

  CHECK(this->tree_learner_ == nullptr);

  nccl_topology_.reset(new NCCLTopology(this->config_->gpu_device_id, this->config_->num_gpu,
                                        this->config_->gpu_device_id_list, train_data->num_data()));
  const int num_ranks = nccl_topology_->num_gpu();
  std::vector<NCCLRowRange> query_rank_ranges;
  const bool use_query_aligned =
      !feature_parallel_ && num_ranks > 1 && train_data->metadata().num_queries() > 0 &&
      train_data->metadata().query_boundaries() != nullptr;
  if (use_query_aligned) {
    query_rank_ranges.resize(static_cast<size_t>(num_ranks));
    for (int r = 0; r < num_ranks; ++r) {
      if (!NCCLRankRowRangeQueryAligned(train_data->num_data(),
                                        train_data->metadata().query_boundaries(),
                                        train_data->metadata().num_queries(),
                                        num_ranks, r, &query_rank_ranges[static_cast<size_t>(r)])) {
        Log::Fatal("Multi-GPU (data-parallel) training with query groups requires at least %d non-empty queries "
                   "(got %d queries over %d GPUs). Use fewer GPUs (num_gpu) or tree_learner=feature.",
                   num_ranks, train_data->metadata().num_queries(), num_ranks);
      }
    }
  } else if (!feature_parallel_ && NCCLAnyEmptyRank(train_data->num_data(), num_ranks)) {
    // data-parallel: an empty rank would divide by its zero row count (CUDAScoreUpdater) and launch empty grids
    Log::Fatal("Multi-GPU (data-parallel) training of %d rows over %d GPUs leaves a GPU without rows (each takes "
               "ceil(rows / GPUs) consecutive rows). Use fewer GPUs (num_gpu) or num_gpu=1.",
               train_data->num_data(), num_ranks);
  }

  nccl_topology_->InitNCCL();

  if (feature_parallel_) {
    fp_merge_state_.reset(new FeatureParallelMergeState(nccl_topology_->num_gpu()));
    nccl_topology_->SetErrorCallback([this]() {
      if (fp_merge_state_ != nullptr) {
        fp_merge_state_->Abort();
      }
    });
    Log::Info("feature-parallel multi-GPU: %d ranks, full rows per rank, "
              "feature stripes, host-side winner merge per level",
              nccl_topology_->num_gpu());
  }
  // cuda_plan key dense_rowdata: the ranks must lay out the same row-wise bin (the histogram all-reduce exchanges
  // num_total_bin_ values per rank, and the dense layout runs the batched level flow, the sparse one the per-leaf
  // flow, i.e. different collectives). Each rank's Dataset would otherwise decide on its own row share and its own
  // card, so decide once here: the largest rank's rows against the smallest total memory over the ranks' devices
  // (and over the machines), i.e. dense only if it fits on every rank. Total memory, never free memory. The ranks
  // and their devices are the topology's (num_gpu() ranks on gpu_list()), the same ones the rows are split over.
  int64_t max_rows_per_rank = 0;
  if (use_query_aligned) {
    for (const NCCLRowRange& rng : query_rank_ranges) {
      max_rows_per_rank = std::max<int64_t>(max_rows_per_rank, rng.num_data());
    }
  } else {
    max_rows_per_rank = NCCLGBDTComponent::MaxNumDataPerRank(train_data->num_data(), feature_parallel_,
                                                             num_ranks);
  }
  size_t min_device_memory = std::numeric_limits<size_t>::max();
  for (const int device_id : nccl_topology_->gpu_list()) {
    min_device_memory = std::min(min_device_memory, Dataset::DeviceTotalMemory(device_id));
  }
  if (Network::num_machines() > 1) {
    max_rows_per_rank = Network::GlobalSyncUpByMax(max_rows_per_rank);
    min_device_memory = Network::GlobalSyncUpByMin(min_device_memory);
  }
  const bool dense_rowdata_fits = Dataset::DenseRowDataFits(train_data->DenseRowWiseBytes(max_rows_per_rank),
                                                            min_device_memory);
  Log::Debug("dense_rowdata (multi-GPU): %s rows per rank, smallest device %zu bytes: dense row-wise bin %s",
             std::to_string(max_rows_per_rank).c_str(), min_device_memory,
             dense_rowdata_fits ? "fits" : "does not fit");

  nccl_bagging_active_ = false;
  nccl_has_row_mult_ = false;
  nccl_global_bag_cnt_ = train_data->num_data();
  nccl_grad_batch_remaining_ = 0;

  // Resolve process-global CUDA plan and saturation floor ONCE on the
  // caller thread before dispatching concurrent per-GPU rank workers (no cross-thread races).
  FalcataPlan::ResolveFromConfig(*gbdt_config);
  {
    int min_sm = std::numeric_limits<int>::max();
    for (const int dev_id : nccl_topology_->gpu_list()) {
      int sm = 0;
      if (FalcataTryDeviceSMCount(dev_id < 0 ? 0 : dev_id, kSMSiteSaturationFloor, &sm) && sm > 0) {
        min_sm = std::min(min_sm, sm);
      }
    }
    if (min_sm < std::numeric_limits<int>::max()) {
      FalcataPlan::Mutable().batch_construct_saturation_floor =
          std::max(10, std::min(5120, static_cast<int>(160.0 * min_sm / 170.0 + 0.5)));
    }
  }

  const bool component_boosting_on_gpu = (this->objective_function_ == nullptr) ? true : this->boosting_on_gpu_;
  const Json* forced_splits_ptr = this->forced_splits_json_.is_null() ? nullptr : &this->forced_splits_json_;
  const std::vector<uint8_t>* allowed_mask_ptr = this->allowed_raw_mask_.empty() ? nullptr : &this->allowed_raw_mask_;
  const int num_outputs = this->NumOutputPerIteration();
  nccl_topology_->InitPerDevice<NCCLGBDTComponent>(&nccl_gbdt_components_);
  // Dispatch Init on the dedicated 1-thread-per-GPU worker pool (not OpenMP
  // RunPerDevice) so rank-local NCCL collectives such as SyncHistFP32 cannot
  // deadlock if OpenMP supplies fewer threads than num_gpu.
  nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(&nccl_gbdt_components_, [this, gbdt_config, train_data,
                                                                                dense_rowdata_fits,
                                                                                component_boosting_on_gpu,
                                                                                forced_splits_ptr,
                                                                                allowed_mask_ptr,
                                                                                num_outputs,
                                                                                use_query_aligned,
                                                                                &query_rank_ranges]
    (NCCLGBDTComponent* nccl_gbdt_component) {
      const NCCLRowRange* explicit_range =
          use_query_aligned ? &query_rank_ranges[static_cast<size_t>(nccl_gbdt_component->local_gpu_rank())] : nullptr;
      nccl_gbdt_component->Init(
          gbdt_config, train_data, num_outputs, component_boosting_on_gpu, this->is_constant_hessian_,
          dense_rowdata_fits, nccl_topology_->num_gpu(), this->fp_merge_state_.get(), forced_splits_ptr,
          explicit_range, allowed_mask_ptr);
  });
  // Feature-parallel heterogeneous GPU consensus: if any rank fell back to classic non-quantized growth
  // due to smaller per-SM shared memory, force every rank onto classic so no rank enters a different
  // merge protocol (FeatureParallelMergeLevel vs FeatureParallelMergePair).
  if (feature_parallel_) {
    bool any_classic = false;
    for (const auto& nccl_gbdt_component : nccl_gbdt_components_) {
      if (nccl_gbdt_component->tree_learner()->NonquantClassicFallback()) {
        any_classic = true;
        break;
      }
    }
    if (any_classic) {
      for (const auto& nccl_gbdt_component : nccl_gbdt_components_) {
        nccl_gbdt_component->tree_learner()->ForceNonquantClassicFallback();
      }
    }
  }
  // the flow requirements the rank learners' Train enforces, checked up front on the caller's thread before entering
  // per-rank collectives (otherwise a failing rank aborts the NCCL communicators and propagates its exception back)
  for (const auto& nccl_gbdt_component : nccl_gbdt_components_) {
    nccl_gbdt_component->tree_learner()->CheckMultiGPUFlowUsable(0);
  }
  InitNCCLFeatureNeutralizers();
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::InitNCCLFeatureNeutralizers() {
  if (this->config_ == nullptr || this->train_data_ == nullptr || !(this->config_->feature_neutral_lambda > 0.0)) {
    global_feature_neutralizer_.reset(nullptr);
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [](NCCLGBDTComponent* thread_data) { thread_data->SetFeatureNeutralizerFromGlobal(nullptr, false); });
    return;
  }
  if (global_feature_neutralizer_ != nullptr &&
      global_feature_neutralizer_->Matches(this->train_data_, *this->config_, /*use_cuda=*/false)) {
    const double lam = this->config_->feature_neutral_lambda;
    const double lr = this->config_->learning_rate;
    global_feature_neutralizer_->SetLambda(lam, lr);
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [lam, lr](NCCLGBDTComponent* thread_data) { thread_data->SetFeatureNeutralizerLambda(lam, lr); });
    return;
  }
  global_feature_neutralizer_.reset(new FeatureNeutralizer());
  global_feature_neutralizer_->Init(this->train_data_, *this->config_, /*use_cuda=*/false);
  const FeatureNeutralizer* fn_ptr = global_feature_neutralizer_.get();
  const bool fp = feature_parallel_;
  nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
      nccl_gbdt_components_,
      [fn_ptr, fp](NCCLGBDTComponent* thread_data) {
        thread_data->SetFeatureNeutralizerFromGlobal(fn_ptr, fp);
      });
}

template <typename GBDT_T>
NCCLGBDT<GBDT_T>::ScopedNCCLFeatureViewGuard::ScopedNCCLFeatureViewGuard(
    NCCLGBDT<GBDT_T>* gbdt, int iter) : owner(gbdt) {
  if (owner == nullptr || owner->feature_view_datasets_.empty()) {
    return;
  }
  const size_t n_views = owner->feature_view_datasets_.size();
  view_idx = static_cast<size_t>(std::max(0, iter)) % n_views;
  const Dataset* target_ds = owner->feature_view_datasets_[view_idx];
  if (target_ds == nullptr) {
    return;
  }
  if (target_ds != owner->train_data_) {
    if (target_ds->num_data() != owner->num_data_ ||
        target_ds->num_features() != owner->train_data_->num_features() ||
        target_ds->num_total_features() != owner->train_data_->num_total_features()) {
      Log::Fatal("feature_views[%zu] was mutated after attachment (rows/features no longer match train_data).",
                 view_idx);
    }
    orig_train_data = owner->train_data_;
    owner->unviewed_train_data_ = orig_train_data;
    owner->train_data_ = target_ds;
    if (owner->train_score_updater_ != nullptr) {
      owner->train_score_updater_->SetData(target_ds);
    }
  }
  const size_t v = view_idx;
  owner->nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
      owner->nccl_gbdt_components_,
      [v](NCCLGBDTComponent* thread_data) { thread_data->ActivateFeatureView(v); });
  active = true;
}

template <typename GBDT_T>
NCCLGBDT<GBDT_T>::ScopedNCCLFeatureViewGuard::~ScopedNCCLFeatureViewGuard() {
  if (!active || owner == nullptr) {
    return;
  }
  owner->nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
      owner->nccl_gbdt_components_,
      [](NCCLGBDTComponent* thread_data) { thread_data->DeactivateFeatureView(); });
  owner->SyncNCCLCEGBUsedFeaturesFromModels(/*reset_existing=*/false);
  if (orig_train_data != nullptr) {
    owner->train_data_ = orig_train_data;
    owner->unviewed_train_data_ = nullptr;
    if (owner->train_score_updater_ != nullptr) {
      owner->train_score_updater_->SetData(orig_train_data);
    }
  }
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::PushDispersionToRanks() {
  if (this->objective_function_ == nullptr || !(this->objective_function_->GetNegBinDispersion() > 0.0)) {
    return;
  }
  const ObjectiveFunction* booster_objective = this->objective_function_;
  nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
      nccl_gbdt_components_,
      [booster_objective](NCCLGBDTComponent* thread_data) {
        thread_data->objective_function()->TransferStateFrom(booster_objective);
      });
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::PullStagedDispersion() {
  if (this->objective_function_ == nullptr || !(this->objective_function_->GetNegBinDispersion() > 0.0)) {
    return;
  }
  const ObjectiveFunction* booster_objective = this->objective_function_;
  nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(
      nccl_gbdt_components_,
      [booster_objective](NCCLGBDTComponent* thread_data) {
        booster_objective->TransferStateFrom(thread_data->objective_function());
      });
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::UpdateBoosterDispersion(void (ObjectiveFunction::*hook)() const, const int times) {
  if (this->objective_function_ == nullptr || !(this->objective_function_->GetNegBinDispersion() > 0.0)) {
    return;
  }
  for (int i = 0; i < times; ++i) {
    (this->objective_function_->*hook)();
  }
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::FinishObjectiveRound(const bool kept) {
  const auto hook = kept ? &ObjectiveFunction::OnCommitIter : &ObjectiveFunction::OnDiscardIter;
  nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
      nccl_gbdt_components_,
      [hook](NCCLGBDTComponent* thread_data) {
        if (thread_data->objective_function() != nullptr) {
          (thread_data->objective_function()->*hook)();
        }
      });
  UpdateBoosterDispersion(hook);
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::SyncNCCLCEGBUsedFeaturesFromModels(const bool reset_existing) {
  if (nccl_gbdt_components_.empty()) {
    return;
  }
  std::vector<int> used_feats;
  std::unordered_set<int> seen;
  for (const auto& tree : this->models_) {
    if (tree == nullptr) continue;
    const int n_splits = tree->num_leaves() - 1;
    for (int i = 0; i < n_splits; ++i) {
      const int rf = tree->split_feature(i);
      if (rf >= 0 && seen.insert(rf).second) {
        used_feats.push_back(rf);
      }
    }
  }
  nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
      nccl_gbdt_components_,
      [&used_feats, reset_existing](NCCLGBDTComponent* thread_data) {
        thread_data->SyncCEGBUsedFeatures(used_feats, reset_existing);
      });
}

template <typename GBDT_T>
int NCCLGBDT<GBDT_T>::FindFeatureViewIndex(const Dataset* ds) const {
  if (ds == nullptr) {
    return -1;
  }
  for (size_t i = 0; i < this->feature_view_datasets_.size(); ++i) {
    if (this->feature_view_datasets_[i] == ds) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::SetFeatureViews(const std::vector<const Dataset*>& views) {
  if (views.empty()) {
    this->feature_view_datasets_.clear();
    this->feature_view_learners_.clear();
    this->feature_view_configs_.clear();
    this->ridge_free_configs_.clear();
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [](NCCLGBDTComponent* thread_data) { thread_data->ClearFeatureViews(); });
    if (this->data_sample_strategy_ != nullptr) {
      this->data_sample_strategy_->SetDisableSubsetBagging(false);
    }
    return;
  }
  if (this->config_ != nullptr && this->config_->feature_neutral_lambda > 0.0) {
    Log::Fatal("Rotating feature_views cannot be combined with feature_neutral_lambda > 0.");
  }
  if (this->train_data_ == nullptr || this->config_ == nullptr || nccl_gbdt_components_.empty()) {
    Log::Fatal("Cannot set feature views on a Booster without training data");
  }
  if (this->config_->trees_per_gradient > 1) {
    Log::Fatal("feature_views is not supported with trees_per_gradient > 1");
  }
  if (this->config_->nesterov) {
    Log::Fatal("nesterov=true is not supported with rotating feature_views.");
  }
  if (Network::num_machines() > 1) {
    Log::Fatal("feature_views is not supported with distributed multi-machine training");
  }
  for (size_t i = 0; i < views.size(); ++i) {
    const Dataset* ds = views[i];
    if (ds == nullptr) {
      Log::Fatal("feature_views[%zu] is null", i);
    }
    if (ds->num_data() != this->num_data_) {
      Log::Fatal("feature_views[%zu] row count (%d) does not match training dataset (%d)",
                 i, ds->num_data(), this->num_data_);
    }
    if (ds->device_type() != std::string("cuda")) {
      Log::Fatal("feature_views[%zu] was not constructed for CUDA (device_type='%s'); pass device_type='cuda' when constructing view Datasets.",
                 i, ds->device_type().c_str());
    }
    if (ds != this->train_data_ && !this->train_data_->CheckAlign(*ds)) {
      Log::Fatal("feature_views[%zu] has incompatible bin mappers with the training dataset; "
                 "construct every view Dataset with reference=views[0]",
                 i);
    }
  }
  const Dataset* base_ds = this->train_data_;
  const Config& base_cfg = *this->config_;
  const Json* forced_ptr = this->forced_splits_json_.is_null() ? nullptr : &this->forced_splits_json_;
  const std::vector<uint8_t>& allowed_mask = this->allowed_raw_mask_;
  nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
      &nccl_gbdt_components_,
      [&views, base_ds, &base_cfg, forced_ptr, &allowed_mask](NCCLGBDTComponent* thread_data) {
        thread_data->SetFeatureViews(views, base_ds, base_cfg, forced_ptr, allowed_mask);
      });
  if (feature_parallel_) {
    bool any_classic = false;
    for (const auto& comp : nccl_gbdt_components_) {
      if (comp->AnyViewNonquantClassicFallback()) {
        any_classic = true;
        break;
      }
    }
    if (any_classic) {
      for (auto& comp : nccl_gbdt_components_) {
        comp->ForceAllViewsNonquantClassicFallback();
      }
    }
  }
  this->feature_view_datasets_ = views;
  this->feature_view_learners_.clear();
  this->feature_view_configs_.clear();
  this->ridge_free_configs_.clear();
  if (this->data_sample_strategy_ != nullptr) {
    this->data_sample_strategy_->SetDisableSubsetBagging(true);
  }
  SyncNCCLCEGBUsedFeaturesFromModels(/*reset_existing=*/false);
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::SetAllowedFeatures(const std::vector<uint8_t>& allowed_raw_mask) {
  this->allowed_raw_mask_ = allowed_raw_mask;
  nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
      nccl_gbdt_components_,
      [&allowed_raw_mask](NCCLGBDTComponent* thread_data) {
        thread_data->SetAllowedFeatures(allowed_raw_mask);
      });
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::RescoreModelsToRanksAndValid(const std::vector<double>* tree_weights,
                                                    const bool update_valid,
                                                    const bool divide_by_iter) {
  const int n_trees = this->num_tree_per_iteration_;
  const int n_outputs = this->NumOutputPerIteration();
  const bool vec_mode = (this->leaf_value_dim_ > 1);
  const data_size_t global_n = this->num_data_;
  const size_t total_size = static_cast<size_t>(global_n) * static_cast<size_t>(n_outputs);
  std::vector<double> host_scores(total_size, 0.0);
  if (this->train_data_ != nullptr) {
    const double* init_s = this->refitted_dropped_init_score_ ? nullptr : this->train_data_->metadata().init_score();
    if (init_s != nullptr && static_cast<size_t>(this->train_data_->metadata().num_init_score()) == total_size) {
      std::copy(init_s, init_s + total_size, host_scores.data());
    }
    const size_t n_models = this->models_.size();
    const size_t init_boundary = static_cast<size_t>(this->num_init_iteration_) * static_cast<size_t>(n_trees);
    const size_t start_m = this->init_iterations_need_scoring_ ? 0 : init_boundary;
    for (size_t m = start_m; m < n_models; ++m) {
      const int birth_iter = static_cast<int>(m / static_cast<size_t>(n_trees)) - this->num_init_iteration_;
      const int c = vec_mode ? 0 : static_cast<int>(m % static_cast<size_t>(n_trees));
      const double w = (tree_weights != nullptr && m < tree_weights->size()) ? (*tree_weights)[m] : 1.0;
      if (w == 0.0) continue;
      const Dataset* score_ds = (birth_iter >= 0) ? this->FeatureViewForIteration(birth_iter) : this->train_data_;
      Tree host_tree(*(this->models_[m].get()));
      if (w != 1.0) {
        host_tree.Shrinkage(w);
      }
      if (m < init_boundary || !host_tree.HasDatasetScoringMetadata()) {
        host_tree.AddPredictionToScoreByRealThreshold(score_ds, global_n,
                                                      host_scores.data() + NCCLClassMajorOffset(c, global_n));
      } else {
        host_tree.AddPredictionToScore(score_ds, global_n,
                                       host_scores.data() + NCCLClassMajorOffset(c, global_n));
      }
    }
    if (divide_by_iter && (this->iter_ + this->num_init_iteration_) > 0) {
      const double inv = 1.0 / static_cast<double>(this->iter_ + this->num_init_iteration_);
      for (double& v : host_scores) v *= inv;
    }
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [&host_scores, global_n](NCCLGBDTComponent* thread_data) {
          thread_data->UploadHostScoresSlice(host_scores.data(), global_n);
        });
  }
  if (update_valid && !this->valid_score_updater_.empty()) {
    nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [this, tree_weights, divide_by_iter, n_trees, n_outputs, vec_mode](NCCLGBDTComponent* /*thread_data*/) {
          for (size_t v = 0; v < this->valid_score_updater_.size(); ++v) {
            ScoreUpdater* su = this->valid_score_updater_[v].get();
            const Dataset* vdata = su->data();
            const data_size_t vn = vdata->num_data();
            const size_t vtotal = static_cast<size_t>(vn) * static_cast<size_t>(n_outputs);
            std::vector<double> vscores(vtotal, 0.0);
            const double* vinit = this->refitted_dropped_init_score_ ? nullptr : vdata->metadata().init_score();
            if (vinit != nullptr && static_cast<size_t>(vdata->metadata().num_init_score()) == vtotal) {
              std::copy(vinit, vinit + vtotal, vscores.data());
            }
            const size_t v_init_boundary = static_cast<size_t>(this->num_init_iteration_) * static_cast<size_t>(n_trees);
            const size_t v_start_m = this->init_iterations_need_scoring_ ? 0 : v_init_boundary;
            for (size_t m = v_start_m; m < this->models_.size(); ++m) {
              const int c = vec_mode ? 0 : static_cast<int>(m % static_cast<size_t>(n_trees));
              const double w = (tree_weights != nullptr && m < tree_weights->size()) ? (*tree_weights)[m] : 1.0;
              if (w == 0.0) continue;
              Tree host_tree(*(this->models_[m].get()));
              if (w != 1.0) host_tree.Shrinkage(w);
              if (m < v_init_boundary || !host_tree.HasDatasetScoringMetadata()) {
                host_tree.AddPredictionToScoreByRealThreshold(vdata, vn,
                                                              vscores.data() + NCCLClassMajorOffset(c, vn));
              } else {
                host_tree.AddPredictionToScore(vdata, vn, vscores.data() + NCCLClassMajorOffset(c, vn));
              }
            }
            if (divide_by_iter && (this->iter_ + this->num_init_iteration_) > 0) {
              const double inv = 1.0 / static_cast<double>(this->iter_ + this->num_init_iteration_);
              for (double& val : vscores) val *= inv;
            }
            if (auto* cuda_su = dynamic_cast<CUDAScoreUpdater*>(su)) {
              if (vtotal > 0) {
                CopyFromHostToCUDADevice<double>(cuda_su->mutable_cuda_score(), vscores.data(), vtotal, __FILE__, __LINE__);
              }
              if (!this->boosting_on_gpu_) {
                std::copy(vscores.begin(), vscores.end(), const_cast<double*>(cuda_su->score()));
              }
            } else {
              std::copy(vscores.begin(), vscores.end(), const_cast<double*>(su->score()));
            }
          }
        });
  }
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::ShuffleModels(int start_iter, int end_iter) {
  GBDT_T::ShuffleModels(start_iter, end_iter);
  if (this->config_ != nullptr && this->config_->boosting == std::string("dart")) {
    const size_t init_start = static_cast<size_t>(this->num_init_iteration_) *
                              static_cast<size_t>(this->num_tree_per_iteration_);
    nccl_topology_->RunOnNonMasterDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [this, init_start](NCCLGBDTComponent* thread_data) {
          thread_data->ResetRankModelsFromMaster(this->models_, init_start);
        });
  }
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::RefitTree(const int* tree_leaf_prediction, const size_t nrow, const size_t ncol) {
  this->CheckRefitObjectiveFitsTrees();
  this->FlushLazyShrinkage();
  if (this->nesterov_initialized_) {
    this->ResetNesterovState();
  }
  this->pgbm_init_var_ = 0.0;
  for (auto& m : this->models_) {
    if (m != nullptr) {
      m->ClearLeafVar();
    }
  }
  if (this->cat_ctr_pool_ != nullptr || this->feature_pool_ != nullptr || this->oblique_pool_ != nullptr) {
    Log::Fatal("Refitting models with an embedded CatCTR, feature, or oblique pool is not supported directly; "
               "clear the embedded pool(s), refit on transformed features, and re-attach.");
  }
  if (!this->feature_view_datasets_.empty()) {
    Log::Fatal("Refitting is not supported while rotating feature views are active; clear feature views first.");
  }
  if (this->leaf_value_dim_ > 1) {
    Log::Fatal("Refitting vector-leaf models is not supported yet (leaf_value_dim=%d).", this->leaf_value_dim_);
  }
  CHECK_GT(nrow * ncol, 0);
  CHECK_EQ(static_cast<size_t>(this->num_data_), nrow);
  CHECK_EQ(this->models_.size(), ncol);
  for (size_t i = 0; i < nrow; ++i) {
    for (size_t model_index = 0; model_index < ncol; ++model_index) {
      const int leaf = tree_leaf_prediction[i * ncol + model_index];
      if (leaf < 0 || leaf >= this->models_[model_index]->num_leaves()) {
        Log::Fatal("Leaf prediction %d (row %zu, tree %zu) is outside the tree's %d leaves", leaf, i, model_index,
                   this->models_[model_index]->num_leaves());
      }
    }
  }

  this->BeginRefitTrees();
  const bool ignore_dataset_init_score = this->continued_from_init_score_ || this->refitted_dropped_init_score_;
  const Dataset* global_train = this->train_data_;
  const bool fp_init = feature_parallel_;
  nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
      nccl_gbdt_components_,
      [global_train, fp_init, ignore_dataset_init_score](NCCLGBDTComponent* thread_data) {
        thread_data->SyncShardMetadata(global_train, fp_init);
        if (ignore_dataset_init_score) {
          thread_data->ZeroTrainScore();
        } else {
          thread_data->ResetTrainScoreToInitScore();
        }
        thread_data->ResetNesterovBuffers();
        if (thread_data->objective_function() != nullptr) {
          thread_data->objective_function()->OnResetState();
        }
      });
  UpdateBoosterDispersion(&ObjectiveFunction::OnResetState);

  if (this->linear_tree_) {
    int max_leaves = this->config_->num_leaves;
    for (const auto& model : this->models_) {
      max_leaves = std::max(max_leaves, model->num_leaves());
    }
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [max_leaves](NCCLGBDTComponent* thread_data) {
          thread_data->tree_learner()->InitLinear(thread_data->dataset(), max_leaves);
        });
  }

  // GBDT and DART refit fit leaves and initial scores over all rows (unmasked). Temporarily sync
  // full-dataset objective weights on coordinator and ranks during non-RF refit, and restore on exit.
  const bool use_full_row_gbdt_refit =
      (this->config_->boosting == std::string("gbdt") || this->config_->boosting == std::string("dart"));
  struct NCCLRefitObjectiveScope {
    NCCLGBDT<GBDT_T>* self;
    bool active;
    bool restore_rank_mask;
    void RestoreNow() {
      if (!active) return;
      active = false;
      self->in_gbdt_refit_ = false;
      if (restore_rank_mask) {
        restore_rank_mask = false;
        self->nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
            &self->nccl_gbdt_components_,
            [](NCCLGBDTComponent* thread_data) {
              thread_data->SyncObjectiveRowMultForRefit(/*use_full_dataset=*/false);
            });
      }
    }
    ~NCCLRefitObjectiveScope() noexcept {
      if (!active) return;
      self->in_gbdt_refit_ = false;
      try {
        if (restore_rank_mask) {
          self->nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
              &self->nccl_gbdt_components_,
              [](NCCLGBDTComponent* thread_data) {
                thread_data->SyncObjectiveRowMultForRefit(/*use_full_dataset=*/false);
              });
        }
      } catch (...) {
        // Never throw during stack unwinding.
      }
    }
  } nccl_refit_obj_scope{this, use_full_row_gbdt_refit, use_full_row_gbdt_refit && nccl_has_row_mult_};
  if (use_full_row_gbdt_refit) {
    this->in_gbdt_refit_ = true;
    this->SyncObjectiveRowMult();
    if (nccl_has_row_mult_) {
      nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
          &nccl_gbdt_components_,
          [](NCCLGBDTComponent* thread_data) {
            thread_data->SyncObjectiveRowMultForRefit(/*use_full_dataset=*/true);
          });
    }
  }

  const int num_iterations = static_cast<int>(this->models_.size() / static_cast<size_t>(this->num_tree_per_iteration_));
  const double d_decay = this->config_->refit_decay_rate;
  const double shrinkage = this->FirstTreeLearningRate();
  const bool fp = feature_parallel_;
  const bool use_merged_refit = this->CanRefitMergedMembers() && d_decay < 1.0;
  std::vector<double> init_scores(static_cast<size_t>(this->num_tree_per_iteration_), 0.0);
  std::vector<uint8_t> rebuild_first_tree(static_cast<size_t>(this->num_tree_per_iteration_), 0);
  const bool has_init_score = !ignore_dataset_init_score && (this->train_data_->metadata().init_score() != nullptr);
  const bool is_gbdt_or_dart_refit =
      (this->config_->boosting == std::string("gbdt") || this->config_->boosting == std::string("dart"));
  const bool is_dart_refit = (this->config_->boosting == std::string("dart"));
  if (!use_merged_refit && num_iterations > 0 && is_gbdt_or_dart_refit && this->objective_function_ != nullptr) {
    for (int tree_id = 0; tree_id < this->num_tree_per_iteration_; ++tree_id) {
      rebuild_first_tree[static_cast<size_t>(tree_id)] = this->FirstTreeRebuild(
          *this->models_[static_cast<size_t>(tree_id)], tree_id, this->config_->boost_from_average, has_init_score,
          is_dart_refit, &init_scores[static_cast<size_t>(tree_id)]);
      const double isc = init_scores[static_cast<size_t>(tree_id)];
      if (isc != 0.0 && rebuild_first_tree[static_cast<size_t>(tree_id)] != GBDT::kConstantFirstTree) {
        nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
            nccl_gbdt_components_,
            [isc, tree_id](NCCLGBDTComponent* thread_data) {
              thread_data->train_score_updater()->AddScore(isc, tree_id);
            });
      }
    }
  }

  nccl_grad_batch_remaining_ = 0;

  // Allocate one reusable O(n_loc) host staging buffer per rank (bounded memory, zero per-tree heap allocations).
  std::vector<std::vector<int>> rank_leaf_bufs(nccl_gbdt_components_.size());
  nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
      nccl_gbdt_components_,
      [&rank_leaf_bufs](NCCLGBDTComponent* thread_data) {
        rank_leaf_bufs[static_cast<size_t>(thread_data->local_gpu_rank())].resize(
            static_cast<size_t>(thread_data->num_data_in_gpu()));
      });

  struct NCCLRefitBagRestoreGuard {
    NCCLGBDT<GBDT_T>* self;
    ~NCCLRefitBagRestoreGuard() noexcept {
      try {
        self->nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
            self->nccl_gbdt_components_,
            [](NCCLGBDTComponent* thread_data) {
              thread_data->SyncBaggingToActiveLearner();
            });
      } catch (...) {
        // Never throw during stack unwinding.
      }
    }
  } nccl_bag_restore_guard{this};

  bool use_breiman_rf = false;
  bool breiman_const_class = false;
  double breiman_prior = 0.5;
  double breiman_alpha = this->config_->rf_leaf_smoothing;
  double breiman_sig = static_cast<double>(this->config_->sigmoid);
  double breiman_w_neg = 1.0;
  double breiman_w_pos = 1.0;
  if constexpr (std::is_same<GBDT_T, RF>::value) {
    this->breiman_stats_cached_ = false;
    use_breiman_rf = this->IsBreimanBinaryRF();
    if (use_breiman_rf) {
      this->EnsureBreimanStats();
      breiman_prior = this->breiman_prior_;
      breiman_w_neg = this->breiman_w_neg_;
      breiman_w_pos = this->breiman_w_pos_;
      breiman_const_class = this->breiman_const_class_;
    }
  }

  if (use_merged_refit) {
    // Per-member refit across multi-GPU ranks: each merged member refits independently
    // from init_score, then its weighted trees are accumulated into merged_scores on each rank.
    std::vector<std::unique_ptr<CUDAScoreUpdater>> merged_scores(nccl_gbdt_components_.size());
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [this, &merged_scores, ignore_dataset_init_score](NCCLGBDTComponent* thread_data) {
          const int rank = thread_data->local_gpu_rank();
          auto up = std::unique_ptr<CUDAScoreUpdater>(
              new CUDAScoreUpdater(thread_data->dataset(), this->NumOutputPerIteration(), this->boosting_on_gpu_));
          if (ignore_dataset_init_score) {
            up->ZeroScores();
          }
          merged_scores[static_cast<size_t>(rank)] = std::move(up);
        });
    bool breiman_stats_ready = false;
    double cached_breiman_prior = 0.5;
    double cached_breiman_w_neg = 1.0;
    double cached_breiman_w_pos = 1.0;
    bool cached_breiman_const = false;
    for (int span_start = 0; span_start < num_iterations;) {
      const int member_id =
          this->merged_member_trees_[static_cast<size_t>(span_start) * this->num_tree_per_iteration_].member_id;
      const auto kind =
          this->merged_member_trees_[static_cast<size_t>(span_start) * this->num_tree_per_iteration_].kind;
      int span_end = span_start + 1;
      while (span_end < num_iterations &&
             this->merged_member_trees_[static_cast<size_t>(span_end) * this->num_tree_per_iteration_].member_id ==
                 member_id) {
        ++span_end;
      }
      nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [ignore_dataset_init_score](NCCLGBDTComponent* thread_data) {
            if (ignore_dataset_init_score) {
              thread_data->ZeroTrainScore();
            } else {
              thread_data->ResetTrainScoreToInitScore();
            }
            if (thread_data->objective_function() != nullptr) {
              thread_data->objective_function()->OnResetState();
            }
          });
      UpdateBoosterDispersion(&ObjectiveFunction::OnResetState);
      if (GBDT::IsForestMemberKind(kind)) {
        const bool member_breiman =
            (kind == GBDT::MergedMemberKind::kForestBreiman) && this->num_tree_per_iteration_ == 1 &&
            (this->config_->objective == std::string("binary") ||
             this->config_->objective == std::string("binary_logloss")) &&
            this->config_->focal_gamma <= 0.0 && this->config_->focal_alpha < 0.0 &&
            this->config_->asl_gamma_neg <= 0.0 && this->config_->binary_pos_margin <= 0.0;
        if (member_breiman && !breiman_stats_ready) {
          this->ComputeBreimanStatsForRefit(&cached_breiman_prior, &cached_breiman_w_neg,
                                            &cached_breiman_w_pos, &cached_breiman_const);
          breiman_stats_ready = true;
        }
        const double m_breiman_prior = cached_breiman_prior;
        const double m_breiman_w_neg = cached_breiman_w_neg;
        const double m_breiman_w_pos = cached_breiman_w_pos;
        const bool m_breiman_const = cached_breiman_const;
        const bool member_boost_avg = (kind != GBDT::MergedMemberKind::kForestNoAvg);
        std::vector<double> rf_init(static_cast<size_t>(this->num_tree_per_iteration_), 0.0);
        if (!member_breiman && this->objective_function_ != nullptr && !has_init_score &&
            (member_boost_avg || this->train_data_->num_features() == 0)) {
          for (int tree_id = 0; tree_id < this->num_tree_per_iteration_; ++tree_id) {
            const double isc = this->objective_function_->BoostFromScore(tree_id);
            rf_init[static_cast<size_t>(tree_id)] = isc;
            if (std::fabs(isc) > kEpsilon) {
              nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
                  nccl_gbdt_components_,
                  [isc, tree_id](NCCLGBDTComponent* thread_data) {
                    thread_data->train_score_updater()->AddScore(isc, tree_id);
                  });
            }
          }
        }
        this->Boosting();
        for (int iter = span_start; iter < span_end; ++iter) {
          for (int tree_id = 0; tree_id < this->num_tree_per_iteration_; ++tree_id) {
            const int model_index = iter * this->num_tree_per_iteration_ + tree_id;
            const auto entry = this->merged_member_trees_[static_cast<size_t>(model_index)];
            const std::unique_ptr<Tree> old_tree = this->UnscaleMergedMemberTree(model_index);
            const double rf_b = rf_init[static_cast<size_t>(tree_id)];
            const bool is_const_rf =
                (static_cast<size_t>(tree_id) < this->class_need_train_.size() && !this->class_need_train_[tree_id]) ||
                (member_breiman && m_breiman_const);
            const double const_rf_val =
                (is_const_rf && this->objective_function_ != nullptr)
                    ? this->objective_function_->BoostFromScore(tree_id)
                    : 0.0;
            nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
                &nccl_gbdt_components_,
                [&merged_scores, &rank_leaf_bufs, tree_leaf_prediction, ncol, fp, model_index, tree_id, &old_tree,
                 entry, rf_b, d_decay, member_breiman, is_const_rf, const_rf_val,
                 m_breiman_prior, m_breiman_w_neg, m_breiman_w_pos, breiman_sig](NCCLGBDTComponent* thread_data) {
                  const data_size_t n_loc = thread_data->num_data_in_gpu();
                  const data_size_t start = fp ? 0 : thread_data->data_start_index();
                  auto& local_leaf_pred = rank_leaf_bufs[static_cast<size_t>(thread_data->local_gpu_rank())];
                  for (data_size_t i = 0; i < n_loc; ++i) {
                    local_leaf_pred[static_cast<size_t>(i)] =
                        tree_leaf_prediction[static_cast<size_t>(start + i) * ncol + static_cast<size_t>(model_index)];
                  }
                  const size_t offset = NCCLClassMajorOffset(tree_id, n_loc);
                  struct ForestStepLimitGuard {
                    TreeLearner* learner;
                    ~ForestStepLimitGuard() noexcept {
                      if (learner != nullptr) {
                        learner->SetRefitIgnoreAutoMaxDeltaStep(false);
                      }
                    }
                  } forest_step_guard{thread_data->tree_learner()};
                  thread_data->tree_learner()->SetRefitIgnoreAutoMaxDeltaStep(true);
                  Tree* new_tree = thread_data->tree_learner()->FitByExistingTree(
                      old_tree.get(), local_leaf_pred,
                      thread_data->gradients() + offset,
                      thread_data->hessians() + offset);
                  if (is_const_rf) {
                    for (int leaf = 0; leaf < new_tree->num_leaves(); ++leaf) {
                      new_tree->SetLeafOutput(leaf, d_decay * old_tree->LeafOutput(leaf) + (1.0 - d_decay) * const_rf_val);
                    }
                    if (new_tree->is_cuda_tree()) {
                      static_cast<CUDATree*>(new_tree)->SyncLeafOutputFromHostToCUDA();
                    }
                  } else if (member_breiman) {
                    const Metadata& meta = thread_data->dataset()->metadata();
                    thread_data->tree_learner()->RenewTreeOutputBreimanBinary(
                        new_tree, meta.label(), meta.weights(), nullptr,
                        m_breiman_prior, entry.learning_rate, breiman_sig,
                        m_breiman_w_neg, m_breiman_w_pos, n_loc, nullptr, n_loc, nullptr);
                    if (d_decay != 0.0) {
                      for (int leaf = 0; leaf < new_tree->num_leaves(); ++leaf) {
                        const double old_out = old_tree->LeafOutput(leaf);
                        const double breiman_out = new_tree->LeafOutput(leaf);
                        new_tree->SetLeafOutput(leaf, d_decay * old_out + (1.0 - d_decay) * breiman_out);
                      }
                      if (new_tree->is_cuda_tree()) {
                        static_cast<CUDATree*>(new_tree)->SyncLeafOutputFromHostToCUDA();
                      }
                    }
                  } else {
                    const double* score_ptr = thread_data->train_score_updater()->score() + offset;
                    RenewNCCLRefitTreeOutputs(thread_data, old_tree.get(), new_tree, tree_id, d_decay, score_ptr,
                                              /*use_rf_scalar_residual=*/false, 0.0, /*allow_single_leaf=*/true);
                    if (std::fabs(rf_b) > kEpsilon) {
                      new_tree->AddBiasToLeaves((1.0 - d_decay) * rf_b);
                    }
                  }
                  new_tree->Shrinkage(entry.scale);
                  if (entry.bias != 0.0) {
                    new_tree->AddBias(entry.bias);
                  }
                  merged_scores[static_cast<size_t>(thread_data->local_gpu_rank())]->AddScore(
                      thread_data->tree_learner(), new_tree, tree_id);
                  thread_data->SetTree(new_tree);
                });
            nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(
                nccl_gbdt_components_,
                [this, model_index](NCCLGBDTComponent* thread_data) {
                  this->models_[static_cast<size_t>(model_index)].reset(thread_data->release_new_tree());
                });
            nccl_topology_->RunOnNonMasterDevice<NCCLGBDTComponent, void>(
                nccl_gbdt_components_,
                [](NCCLGBDTComponent* thread_data) { thread_data->clear_new_tree(); });
          }
        }
      } else {
        std::vector<double> m_init_scores(static_cast<size_t>(this->num_tree_per_iteration_), 0.0);
        std::vector<uint8_t> m_rebuild_first(static_cast<size_t>(this->num_tree_per_iteration_), 0);
        if (this->objective_function_ != nullptr) {
          for (int tree_id = 0; tree_id < this->num_tree_per_iteration_; ++tree_id) {
            const int first_idx = span_start * this->num_tree_per_iteration_ + tree_id;
            const std::unique_ptr<Tree> first_unscaled = this->UnscaleMergedMemberTree(first_idx);
            const double member_lr = this->merged_member_trees_[static_cast<size_t>(first_idx)].learning_rate;
            m_rebuild_first[static_cast<size_t>(tree_id)] = this->FirstTreeRebuild(
                *first_unscaled, tree_id, kind != GBDT::MergedMemberKind::kGBDTNoAvg, has_init_score,
                kind == GBDT::MergedMemberKind::kDART, &m_init_scores[static_cast<size_t>(tree_id)], member_lr);
            const double isc = m_init_scores[static_cast<size_t>(tree_id)];
            if (isc != 0.0 && m_rebuild_first[static_cast<size_t>(tree_id)] != GBDT::kConstantFirstTree) {
              nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
                  nccl_gbdt_components_,
                  [isc, tree_id](NCCLGBDTComponent* thread_data) {
                    thread_data->train_score_updater()->AddScore(isc, tree_id);
                  });
            }
          }
        }
        const std::vector<double> kept_means =
            this->KeptMeansOfLaterTrees(m_rebuild_first, span_start, span_end, true);
        for (int iter = span_start; iter < span_end; ++iter) {
          this->Boosting();
          for (int tree_id = 0; tree_id < this->num_tree_per_iteration_; ++tree_id) {
            const int model_index = iter * this->num_tree_per_iteration_ + tree_id;
            const auto entry = this->merged_member_trees_[static_cast<size_t>(model_index)];
            const std::unique_ptr<Tree> old_tree = this->UnscaleMergedMemberTree(model_index);
            const uint8_t rb = (iter == span_start) ? m_rebuild_first[static_cast<size_t>(tree_id)] : 0;
            const double isc = m_init_scores[static_cast<size_t>(tree_id)];
            const double m_shrink = (entry.learning_rate > 0.0) ? entry.learning_rate : shrinkage;
            const double kept_mean_change = this->KeptMeanChange(kept_means, model_index, iter == span_start);
            nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
                &nccl_gbdt_components_,
                [&merged_scores, &rank_leaf_bufs, tree_leaf_prediction, ncol, fp, model_index, tree_id, &old_tree,
                 entry, rb, isc, m_shrink, kept_mean_change, d_decay](NCCLGBDTComponent* thread_data) {
                  const data_size_t n_loc = thread_data->num_data_in_gpu();
                  const data_size_t start = fp ? 0 : thread_data->data_start_index();
                  auto& local_leaf_pred = rank_leaf_bufs[static_cast<size_t>(thread_data->local_gpu_rank())];
                  for (data_size_t i = 0; i < n_loc; ++i) {
                    local_leaf_pred[static_cast<size_t>(i)] =
                        tree_leaf_prediction[static_cast<size_t>(start + i) * ncol + static_cast<size_t>(model_index)];
                  }
                  const size_t offset = NCCLClassMajorOffset(tree_id, n_loc);
                  Tree* new_tree = thread_data->tree_learner()->FitByExistingTree(
                      old_tree.get(), local_leaf_pred,
                      thread_data->gradients() + offset,
                      thread_data->hessians() + offset);
                  RenewNCCLRefitTreeOutputs(thread_data, old_tree.get(), new_tree, tree_id, d_decay,
                                            thread_data->train_score_updater()->score() + offset,
                                            /*use_rf_scalar_residual=*/false, 0.0, /*allow_single_leaf=*/false);
                  if (rb != 0) {
                    GBDT::RebuildFirstRefitTree(*old_tree, new_tree, isc, d_decay, rb == 1 ? m_shrink : 1.0);
                    if (new_tree->is_cuda_tree()) {
                      static_cast<CUDATree*>(new_tree)->SyncLeafOutputFromHostToCUDA();
                    }
                    if (isc != 0.0 && rb != GBDT::kConstantFirstTree) {
                      thread_data->train_score_updater()->AddScore(-isc, tree_id);
                    }
                  }
                  if (kept_mean_change != 0.0) {
                    thread_data->train_score_updater()->AddScore(kept_mean_change, tree_id);
                  }
                  thread_data->train_score_updater()->AddScore(thread_data->tree_learner(), new_tree, tree_id);
                  new_tree->Shrinkage(entry.scale);
                  if (entry.bias != 0.0) {
                    new_tree->AddBias(entry.bias);
                  }
                  merged_scores[static_cast<size_t>(thread_data->local_gpu_rank())]->AddScore(
                      thread_data->tree_learner(), new_tree, tree_id);
                  thread_data->SetTree(new_tree);
                });
            nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(
                nccl_gbdt_components_,
                [this, model_index](NCCLGBDTComponent* thread_data) {
                  this->models_[static_cast<size_t>(model_index)].reset(thread_data->release_new_tree());
                });
            nccl_topology_->RunOnNonMasterDevice<NCCLGBDTComponent, void>(
                nccl_gbdt_components_,
                [](NCCLGBDTComponent* thread_data) { thread_data->clear_new_tree(); });
          }
          nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
              nccl_gbdt_components_,
              [](NCCLGBDTComponent* thread_data) {
                if (thread_data->objective_function() != nullptr) {
                  thread_data->objective_function()->OnCommitIter();
                }
              });
          UpdateBoosterDispersion(&ObjectiveFunction::OnCommitIter);
        }
      }
      span_start = span_end;
    }
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [&merged_scores](NCCLGBDTComponent* thread_data) {
          thread_data->train_score_updater()->CopyFrom(*merged_scores[static_cast<size_t>(thread_data->local_gpu_rank())]);
        });
    this->boost_from_average_bias_.clear();
    this->boost_from_average_iter_ = 0;
  } else {
  const std::vector<double> kept_means = this->KeptMeansOfLaterTrees(rebuild_first_tree, 0, num_iterations, false);
  for (int iter = 0; iter < num_iterations; ++iter) {
    this->Boosting();
    for (int tree_id = 0; tree_id < this->num_tree_per_iteration_; ++tree_id) {
      const int model_index = iter * this->num_tree_per_iteration_ + tree_id;
      const std::unique_ptr<Tree> tree_to_refit = this->TreeToRefit(model_index);
      const Tree* old_tree =
          tree_to_refit != nullptr ? tree_to_refit.get() : this->models_[static_cast<size_t>(model_index)].get();
      const uint8_t rebuild_first = (iter == 0) ? rebuild_first_tree[static_cast<size_t>(tree_id)] : 0;
      const double init_score = init_scores[static_cast<size_t>(tree_id)];
      const double rf_bias = use_breiman_rf ? 0.0 : this->RefitTreeBias(tree_id);
      const bool is_const_class_rf =
          (std::is_same<GBDT_T, RF>::value &&
           static_cast<size_t>(tree_id) < this->class_need_train_.size() && !this->class_need_train_[tree_id]) ||
          (use_breiman_rf && breiman_const_class);
      const double const_class_val =
          (is_const_class_rf && this->objective_function_ != nullptr)
              ? this->ConstantClassScore(tree_id)
              : 0.0;

      const double kept_mean_change = this->KeptMeanChange(kept_means, model_index, iter == 0);
      nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
          &nccl_gbdt_components_,
          [this, &rank_leaf_bufs, tree_leaf_prediction, ncol, fp, model_index, tree_id, old_tree, kept_mean_change, rebuild_first,
           init_score, d_decay, shrinkage, is_gbdt_or_dart_refit, use_breiman_rf, is_const_class_rf,
           const_class_val, rf_bias,
           breiman_prior, breiman_alpha, breiman_sig, breiman_w_neg, breiman_w_pos](NCCLGBDTComponent* thread_data) {
            const data_size_t n_loc = thread_data->num_data_in_gpu();
            const data_size_t start = fp ? 0 : thread_data->data_start_index();
            auto& local_leaf_pred = rank_leaf_bufs[static_cast<size_t>(thread_data->local_gpu_rank())];
            for (data_size_t i = 0; i < n_loc; ++i) {
              local_leaf_pred[static_cast<size_t>(i)] =
                  tree_leaf_prediction[static_cast<size_t>(start + i) * ncol + static_cast<size_t>(model_index)];
            }
            const size_t offset = NCCLClassMajorOffset(tree_id, n_loc);
            Tree* new_tree = thread_data->tree_learner()->FitByExistingTree(
                old_tree, local_leaf_pred,
                thread_data->gradients() + offset,
                thread_data->hessians() + offset);
            if (is_gbdt_or_dart_refit) {
              RenewNCCLRefitTreeOutputs(thread_data, old_tree, new_tree, tree_id, d_decay,
                                        thread_data->train_score_updater()->score() + offset,
                                        /*use_rf_scalar_residual=*/false, 0.0, /*allow_single_leaf=*/false);
            }
            if (rebuild_first != 0) {
              GBDT::RebuildFirstRefitTree(*old_tree, new_tree, init_score, d_decay,
                                          rebuild_first == 1 ? shrinkage : 1.0);
              if (new_tree->is_cuda_tree()) {
                static_cast<CUDATree*>(new_tree)->SyncLeafOutputFromHostToCUDA();
              }
              if (init_score != 0.0 && rebuild_first != GBDT::kConstantFirstTree) {
                thread_data->train_score_updater()->AddScore(-init_score, tree_id);
              }
            }
            if (is_const_class_rf) {
              for (int leaf = 0; leaf < new_tree->num_leaves(); ++leaf) {
                new_tree->SetLeafOutput(leaf, d_decay * old_tree->LeafOutput(leaf) + (1.0 - d_decay) * const_class_val);
              }
              if (new_tree->is_cuda_tree()) {
                static_cast<CUDATree*>(new_tree)->SyncLeafOutputFromHostToCUDA();
              }
            } else if (use_breiman_rf) {
              const Metadata& meta = thread_data->dataset()->metadata();
              const uint8_t* h_rm = thread_data->host_row_mult();
              const uint8_t* d_rm = (h_rm != nullptr) ? thread_data->cuda_row_mult() : nullptr;
              thread_data->tree_learner()->RenewTreeOutputBreimanBinary(
                  new_tree, meta.label(), meta.weights(), (d_rm != nullptr) ? nullptr : h_rm,
                  breiman_prior, breiman_alpha, breiman_sig, breiman_w_neg, breiman_w_pos,
                  n_loc, nullptr, n_loc, d_rm);
              if (d_decay != 0.0) {
                for (int leaf = 0; leaf < new_tree->num_leaves(); ++leaf) {
                  const double old_output = old_tree->LeafOutput(leaf);
                  const double breiman_output = new_tree->LeafOutput(leaf);
                  new_tree->SetLeafOutput(leaf, d_decay * old_output + (1.0 - d_decay) * breiman_output);
                }
                if (new_tree->is_cuda_tree()) {
                  static_cast<CUDATree*>(new_tree)->SyncLeafOutputFromHostToCUDA();
                }
              }
            } else {
              if (std::is_same<GBDT_T, RF>::value) {
                const uint8_t* h_rm = thread_data->host_row_mult();
                const uint8_t* d_rm = (h_rm != nullptr) ? thread_data->cuda_row_mult() : nullptr;
                const double* rf_score_ptr =
                    (thread_data->rf_init_score_all() != nullptr)
                        ? (thread_data->rf_init_score_all() + offset)
                        : (thread_data->train_score_updater()->score() + offset);
                RenewNCCLRefitTreeOutputs(thread_data, old_tree, new_tree, tree_id, d_decay, rf_score_ptr,
                                          /*use_rf_scalar_residual=*/true, rf_bias, /*allow_single_leaf=*/true,
                                          h_rm, d_rm);
              }
              if (std::fabs(rf_bias) > kEpsilon) {
                new_tree->AddBiasToLeaves((1.0 - d_decay) * rf_bias);
              }
            }
            this->FinishRefitTree(new_tree, model_index);
            if (kept_mean_change != 0.0) {
              thread_data->train_score_updater()->AddScore(kept_mean_change, tree_id);
            }
            thread_data->train_score_updater()->AddScore(thread_data->tree_learner(), new_tree, tree_id);
            thread_data->SetTree(new_tree);
          });

      nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [this, model_index](NCCLGBDTComponent* thread_data) {
            this->models_[static_cast<size_t>(model_index)].reset(thread_data->release_new_tree());
          });
      nccl_topology_->RunOnNonMasterDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [](NCCLGBDTComponent* thread_data) { thread_data->clear_new_tree(); });
    }
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [](NCCLGBDTComponent* thread_data) {
          if (thread_data->objective_function() != nullptr) {
            thread_data->objective_function()->OnCommitIter();
          }
        });
    UpdateBoosterDispersion(&ObjectiveFunction::OnCommitIter);
  }
  if (num_iterations > 0 && is_gbdt_or_dart_refit && this->objective_function_ != nullptr) {
    std::vector<double> new_bias(static_cast<size_t>(this->num_tree_per_iteration_), 0.0);
    bool any_new_bias = false;
    for (int tree_id = 0; tree_id < this->num_tree_per_iteration_; ++tree_id) {
      const double old_b =
          (this->boost_from_average_iter_ == 0 &&
           static_cast<size_t>(tree_id) < this->boost_from_average_bias_.size())
              ? this->boost_from_average_bias_[static_cast<size_t>(tree_id)]
              : 0.0;
      const double b = d_decay * old_b + (1.0 - d_decay) * init_scores[static_cast<size_t>(tree_id)];
      new_bias[static_cast<size_t>(tree_id)] = b;
      if (std::fabs(b) > kEpsilon) {
        any_new_bias = true;
      }
    }
    if (any_new_bias) {
      this->boost_from_average_bias_ = std::move(new_bias);
    } else {
      this->boost_from_average_bias_.clear();
    }
    this->boost_from_average_iter_ = 0;
  }
  }
  if (this->num_init_iteration_ > 0) {
    this->init_iterations_need_scoring_ = true;
  }
  if (ignore_dataset_init_score) {
    this->refitted_dropped_init_score_ = true;
    this->continued_from_init_score_ = false;
  }
  for (auto& score_updater : this->valid_score_updater_) {
    if (ignore_dataset_init_score) {
      score_updater->ZeroScores();
    } else {
      score_updater->ResetToInitScore();
    }
    this->AddModelScoresToUpdater(score_updater.get(), score_updater->data(), 0, num_iterations);
  }
  if (this->average_output_ && num_iterations > 1) {
    const double scale = 1.0 / static_cast<double>(num_iterations);
    const int n_trees = this->num_tree_per_iteration_;
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [scale, n_trees](NCCLGBDTComponent* thread_data) {
          for (int tree_id = 0; tree_id < n_trees; ++tree_id) {
            thread_data->train_score_updater()->MultiplyScore(scale, tree_id);
          }
        });
    for (auto& score_updater : this->valid_score_updater_) {
      for (int tree_id = 0; tree_id < n_trees; ++tree_id) {
        score_updater->MultiplyScore(scale, tree_id);
      }
    }
  }
  if (this->config_->boosting == std::string("dart")) {
    const size_t init_start = static_cast<size_t>(this->num_init_iteration_) *
                              static_cast<size_t>(this->num_tree_per_iteration_);
    nccl_topology_->RunOnNonMasterDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [this, init_start](NCCLGBDTComponent* thread_data) {
          thread_data->ResetRankModelsFromMaster(this->models_, init_start);
        });
  }
  // Explicitly restore masked rank weights on the success path so any restoration failure propagates.
  nccl_refit_obj_scope.RestoreNow();
  if (!this->config_->cegb_penalty_feature_coupled.empty() && !this->models_.empty()) {
    SyncNCCLCEGBUsedFeaturesFromModels(/*reset_existing=*/false);
  }
  this->InvalidateFlatForest();
  this->ResetLazyShrinkage();
  this->shrink_factors_.clear();
  this->OnRefitClearHistory();
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::RollbackOneIter() {
  if (this->iter_ <= 0) {
    return;
  }
  if ((!this->completed_nesterov_phases_.empty() &&
       this->completed_nesterov_phases_.back().end_model_idx >= this->models_.size()) ||
      (this->nesterov_initialized_ && !this->nesterov_iter_betas_.empty() &&
       this->models_.size() >= this->nesterov_start_model_idx_ + static_cast<size_t>(this->num_tree_per_iteration_)) ||
      (!this->shrink_factors_.empty() && this->shrink_factors_.back() != 1.0) ||
      this->HasLastIterDartNormalization() ||
      this->HasPendingDartDrop()) {
    RollbackToIteration(this->GetCurrentIteration() - 1);
    return;
  }
  this->FlushLazyShrinkage();
  nccl_grad_batch_remaining_ = 0;

  const int n_trees = this->num_tree_per_iteration_;
  const bool nesterov_rollback =
      this->nesterov_initialized_ && !this->nesterov_iter_betas_.empty() &&
      this->models_.size() >= this->nesterov_start_model_idx_ + static_cast<size_t>(n_trees);
  const bool use_direct_subtract = !nesterov_rollback;

  // Validate required birth view(s) BEFORE mutating models_ or iter_ (strong exception safety).
  int departing_view_idx = -1;
  if (use_direct_subtract) {
    const Dataset* birth_view = this->FeatureViewForIteration(this->iter_ - 1);
    departing_view_idx = FindFeatureViewIndex(birth_view);
  } else {
    for (int k = 0; k < this->iter_ - 1; ++k) {
      (void)this->FeatureViewForIteration(k);
    }
  }
  const int old_total_iters = this->iter_ + this->num_init_iteration_;

  std::vector<std::unique_ptr<Tree>> popped_trees(static_cast<size_t>(n_trees));
  for (int c = n_trees - 1; c >= 0; --c) {
    if (!this->models_.empty()) {
      popped_trees[static_cast<size_t>(c)] = std::move(this->models_.back());
      this->PopModelTree();
      if (!this->nesterov_tree_applied_w_.empty()) {
        this->nesterov_tree_applied_w_.pop_back();
      }
    }
  }
  --this->iter_;
  if (this->iter_birth_views_.size() > static_cast<size_t>(this->iter_)) {
    this->iter_birth_views_.resize(static_cast<size_t>(this->iter_));
  }
  double applied_shrink = 1.0;
  if (!this->shrink_factors_.empty()) {
    applied_shrink = this->shrink_factors_.back();
    this->shrink_factors_.pop_back();
  }
  const bool cleared_all_models = (this->iter_ == 0 && this->models_.empty());
  const std::vector<double> prev_biases = this->boost_from_average_bias_;
  if (cleared_all_models) {
    this->boost_from_average_bias_.clear();
    this->shrink_factors_.clear();
    this->pgbm_init_var_ = 0.0;
    this->ResetLazyShrinkage();
  }
  if (this->config_->boosting == std::string("dart")) {
    const size_t init_start = static_cast<size_t>(this->num_init_iteration_) * static_cast<size_t>(n_trees);
    nccl_topology_->RunOnNonMasterDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [this, init_start](NCCLGBDTComponent* thread_data) {
          thread_data->ResetRankModelsFromMaster(this->models_, init_start);
        });
  }

  // Handle Nesterov rollback natively on rank & master buffers.
  if (nesterov_rollback) {
    this->nesterov_iter_betas_.pop_back();
    this->nesterov_iter_ks_.pop_back();
    this->nesterov_k_ = this->nesterov_iter_ks_.empty() ? 0 : this->nesterov_iter_ks_.back();
    if (this->nesterov_iter_betas_.empty()) {
      this->ResetNesterovState();
      nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [](NCCLGBDTComponent* thread_data) { thread_data->ResetNesterovBuffers(); });
      RescoreModelsToRanksAndValid(nullptr, true, this->average_output_);
    } else {
      // Reconstruct exact f (current) and g (lookahead) tree weights from nesterov_iter_betas_.
      const size_t n_m = this->models_.size();
      const size_t start_m = this->nesterov_start_model_idx_;
      std::vector<double> w_prev(n_m, 1.0);
      std::vector<double> w_curr(n_m, 1.0);
      std::vector<double> w_g(n_m, 1.0);
      const size_t n_nest_iters = this->nesterov_iter_betas_.size();
      for (size_t k = 0; k < n_nest_iters; ++k) {
        w_prev = w_curr;
        w_curr = w_g;
        const size_t iter_base = start_m + k * static_cast<size_t>(n_trees);
        for (int c = 0; c < n_trees && iter_base + static_cast<size_t>(c) < n_m; ++c) {
          w_curr[iter_base + static_cast<size_t>(c)] = 1.0;
        }
        const double beta = this->nesterov_iter_betas_[k];
        for (size_t m = 0; m < n_m; ++m) {
          w_g[m] = w_curr[m] + beta * (w_curr[m] - w_prev[m]);
        }
      }
      // 1. Score f_curr into ranks & valid.
      RescoreModelsToRanksAndValid(&w_curr, true, false);
      // 2. Score g (lookahead) into nesterov_g_train_ & nesterov_g_valid_.
      const int n_outputs = this->NumOutputPerIteration();
      const bool vec_mode = (this->leaf_value_dim_ > 1);
      const data_size_t global_n = this->num_data_;
      const size_t total_size = static_cast<size_t>(global_n) * static_cast<size_t>(n_outputs);
      auto build_weighted_host = [&](const Dataset* ds, const std::vector<double>& wvec, const bool use_views) {
        const data_size_t dn = ds->num_data();
        const size_t dtotal = static_cast<size_t>(dn) * static_cast<size_t>(n_outputs);
        std::vector<double> buf(dtotal, 0.0);
        const double* is = ds->metadata().init_score();
        if (is != nullptr && static_cast<size_t>(ds->metadata().num_init_score()) == dtotal) {
          std::copy(is, is + dtotal, buf.data());
        }
        for (size_t m = 0; m < n_m; ++m) {
          if (wvec[m] == 0.0) continue;
          const int birth_iter = static_cast<int>(m / static_cast<size_t>(n_trees)) - this->num_init_iteration_;
          const int c = vec_mode ? 0 : static_cast<int>(m % static_cast<size_t>(n_trees));
          const Dataset* mds = (use_views && birth_iter >= 0) ? this->FeatureViewForIteration(birth_iter) : ds;
          Tree ht(*(this->models_[m].get()));
          if (wvec[m] != 1.0) ht.Shrinkage(wvec[m]);
          ht.AddPredictionToScore(mds, dn, buf.data() + NCCLClassMajorOffset(c, dn));
        }
        return buf;
      };
      const std::vector<double> g_host = build_weighted_host(this->train_data_, w_g, true);
      const std::vector<double> fp_host = build_weighted_host(this->train_data_, w_prev, true);
      nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [&g_host, &fp_host, global_n, n_outputs](NCCLGBDTComponent* thread_data) {
            if (thread_data->nesterov_g_train() == nullptr) {
              thread_data->InitNesterovBuffers();
            }
            const data_size_t n_loc = thread_data->num_data_in_gpu();
            const data_size_t start = thread_data->data_start_index();
            if (n_loc > 0) {
              for (int c = 0; c < n_outputs; ++c) {
                CopyFromHostToCUDADevice<double>(
                    thread_data->nesterov_g_train()->mutable_cuda_score() + NCCLClassMajorOffset(c, n_loc),
                    g_host.data() + NCCLClassMajorOffset(c, global_n, start),
                    static_cast<size_t>(n_loc), __FILE__, __LINE__);
                CopyFromHostToCUDADevice<double>(
                    thread_data->nesterov_f_prev_train()->mutable_cuda_score() + NCCLClassMajorOffset(c, n_loc),
                    fp_host.data() + NCCLClassMajorOffset(c, global_n, start),
                    static_cast<size_t>(n_loc), __FILE__, __LINE__);
              }
            }
          });
      if (!this->valid_score_updater_.empty()) {
        nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(
            nccl_gbdt_components_,
            [this, &build_weighted_host, &w_g, &w_prev](NCCLGBDTComponent* /*thread_data*/) {
              for (size_t v = 0; v < this->valid_score_updater_.size(); ++v) {
                const Dataset* vds = this->valid_score_updater_[v]->data();
                const auto vg = build_weighted_host(vds, w_g, false);
                const auto vfp = build_weighted_host(vds, w_prev, false);
                if (v < this->nesterov_g_valid_.size() && this->nesterov_g_valid_[v] != nullptr) {
                  if (auto* csu = dynamic_cast<CUDAScoreUpdater*>(this->nesterov_g_valid_[v].get())) {
                    if (!vg.empty()) {
                      CopyFromHostToCUDADevice<double>(csu->mutable_cuda_score(), vg.data(), vg.size(), __FILE__, __LINE__);
                    }
                  }
                }
                if (v < this->nesterov_f_prev_valid_.size() && this->nesterov_f_prev_valid_[v] != nullptr) {
                  if (auto* csu = dynamic_cast<CUDAScoreUpdater*>(this->nesterov_f_prev_valid_[v].get())) {
                    if (!vfp.empty()) {
                      CopyFromHostToCUDADevice<double>(csu->mutable_cuda_score(), vfp.data(), vfp.size(), __FILE__, __LINE__);
                    }
                  }
                }
              }
            });
      }
      (void)total_size;
    }
  } else if (use_direct_subtract) {
    // Subtract only the departing iteration's trees on their birth view (matches single-GPU
    // GBDT::RollbackOneIter and allows rolling back after earlier views were detached).
    std::vector<Tree> neg_trees;
    neg_trees.reserve(static_cast<size_t>(n_trees));
    for (int c = 0; c < n_trees; ++c) {
      if (popped_trees[static_cast<size_t>(c)] != nullptr) {
        Tree nt(*(popped_trees[static_cast<size_t>(c)].get()));
        nt.Shrinkage(-1.0);
        neg_trees.push_back(std::move(nt));
      } else {
        neg_trees.emplace_back(1, false, false);
      }
    }
    const int num_outputs = this->NumOutputPerIteration();
    const bool vec_mode = this->vector_leaf_mode_;
    const bool undo_shrink = (applied_shrink != 1.0 && !this->models_.empty());
    const double inv_s = undo_shrink ? (1.0 / applied_shrink) : 1.0;
    const size_t rem_models = this->models_.size();
    if (undo_shrink) {
      for (size_t m = 0; m < rem_models; ++m) {
        if (vec_mode) {
          this->models_[m]->Shrinkage(inv_s);
          if (m == 0) {
            this->RestoreVectorLeafLazyBias(this->models_[m].get(), inv_s);
          }
          continue;
        }
        const int c = static_cast<int>(m % static_cast<size_t>(n_trees));
        const double bias = (m < static_cast<size_t>(n_trees) &&
                             static_cast<size_t>(c) < prev_biases.size())
                                ? prev_biases[static_cast<size_t>(c)]
                                : 0.0;
        if (std::fabs(bias) > kEpsilon) {
          this->models_[m]->AddBias(-bias);
          this->models_[m]->Shrinkage(inv_s);
          this->models_[m]->AddBias(bias);
        } else {
          this->models_[m]->Shrinkage(inv_s);
        }
      }
    }
    const bool has_bias = undo_shrink && !prev_biases.empty();
    const bool avg_out = this->average_output_;
    const int new_total_iters = this->iter_ + this->num_init_iteration_;
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [&neg_trees, &popped_trees, n_trees, departing_view_idx, undo_shrink, inv_s,
         num_outputs, vec_mode, has_bias, &prev_biases, rem_models,
         avg_out, old_total_iters, new_total_iters](NCCLGBDTComponent* thread_data) {
          const Dataset* orig_ds = thread_data->train_score_updater()->data();
          const Dataset* birth_shard = thread_data->DatasetForViewIndex(departing_view_idx);
          NCCLGBDTComponent::RestoreOriginalColumnViewForDataset(birth_shard != nullptr ? birth_shard : orig_ds);
          if (avg_out && old_total_iters > 0) {
            for (int cur_out = 0; cur_out < num_outputs; ++cur_out) {
              thread_data->train_score_updater()->MultiplyScore(static_cast<double>(old_total_iters), cur_out);
            }
          }
          if (birth_shard != nullptr && birth_shard != orig_ds) {
            thread_data->train_score_updater()->SetData(birth_shard);
          }
          for (int c = 0; c < n_trees; ++c) {
            if (popped_trees[static_cast<size_t>(c)] != nullptr) {
              thread_data->train_score_updater()->AddScore(&neg_trees[static_cast<size_t>(c)], c);
            }
          }
          if (birth_shard != nullptr && birth_shard != orig_ds) {
            thread_data->train_score_updater()->SetData(orig_ds);
          }
          if (avg_out && new_total_iters > 0) {
            const double inv_n = 1.0 / static_cast<double>(new_total_iters);
            for (int cur_out = 0; cur_out < num_outputs; ++cur_out) {
              thread_data->train_score_updater()->MultiplyScore(inv_n, cur_out);
            }
          }
          if (undo_shrink) {
            for (int cur_out = 0; cur_out < num_outputs; ++cur_out) {
              thread_data->train_score_updater()->MultiplyScore(inv_s, cur_out);
              if (has_bias && cur_out < static_cast<int>(prev_biases.size()) &&
                  (vec_mode ? (rem_models > 0) : (cur_out < static_cast<int>(rem_models)))) {
                const double bias = prev_biases[static_cast<size_t>(cur_out)];
                if (std::fabs(bias) > kEpsilon) {
                  thread_data->train_score_updater()->AddScore(bias * (1.0 - inv_s), cur_out);
                }
              }
            }
          }
        });
    if (!this->valid_score_updater_.empty()) {
      nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [this, &neg_trees, &popped_trees, n_trees, undo_shrink, inv_s,
           num_outputs, vec_mode, has_bias, &prev_biases, rem_models,
           avg_out, old_total_iters, new_total_iters](NCCLGBDTComponent* /*thread_data*/) {
            for (auto& score_updater : this->valid_score_updater_) {
              if (avg_out && old_total_iters > 0) {
                for (int cur_out = 0; cur_out < num_outputs; ++cur_out) {
                  score_updater->MultiplyScore(static_cast<double>(old_total_iters), cur_out);
                }
              }
              for (int c = 0; c < n_trees; ++c) {
                if (popped_trees[static_cast<size_t>(c)] != nullptr) {
                  score_updater->AddScore(&neg_trees[static_cast<size_t>(c)], c);
                }
              }
              if (avg_out && new_total_iters > 0) {
                const double inv_n = 1.0 / static_cast<double>(new_total_iters);
                for (int cur_out = 0; cur_out < num_outputs; ++cur_out) {
                  score_updater->MultiplyScore(inv_n, cur_out);
                }
              }
              if (undo_shrink) {
                for (int cur_out = 0; cur_out < num_outputs; ++cur_out) {
                  score_updater->MultiplyScore(inv_s, cur_out);
                  if (has_bias && cur_out < static_cast<int>(prev_biases.size()) &&
                      (vec_mode ? (rem_models > 0) : (cur_out < static_cast<int>(rem_models)))) {
                    const double bias = prev_biases[static_cast<size_t>(cur_out)];
                    if (std::fabs(bias) > kEpsilon) {
                      score_updater->AddScore(bias * (1.0 - inv_s), cur_out);
                    }
                  }
                }
              }
            }
          });
    }
  } else {
    // Undo any model_shrink_rate factor applied to remaining trees before rescoring.
    if (applied_shrink != 1.0 && !this->models_.empty()) {
      const double inv_s = 1.0 / applied_shrink;
      for (size_t m = 0; m < this->models_.size(); ++m) {
        if (this->vector_leaf_mode_) {
          this->models_[m]->Shrinkage(inv_s);
          if (m == 0) {
            this->RestoreVectorLeafLazyBias(this->models_[m].get(), inv_s);
          }
          continue;
        }
        const int c = static_cast<int>(m % static_cast<size_t>(n_trees));
        const double bias = (m < static_cast<size_t>(n_trees) &&
                             static_cast<size_t>(c) < prev_biases.size())
                                ? prev_biases[static_cast<size_t>(c)]
                                : 0.0;
        if (std::fabs(bias) > kEpsilon) {
          this->models_[m]->AddBias(-bias);
          this->models_[m]->Shrinkage(inv_s);
          this->models_[m]->AddBias(bias);
        } else {
          this->models_[m]->Shrinkage(inv_s);
        }
      }
    }
    // Rescore directly from init_score + remaining models on ranks & master valid sets
    // (handles RF averaging denominator changes and DART dropped-tree state).
    RescoreModelsToRanksAndValid(nullptr, true, this->average_output_);
  }

  this->ClampPredictRangeToTotalIters(this->GetCurrentIteration());
  SyncNCCLCEGBUsedFeaturesFromModels(/*reset_existing=*/true);
  nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
      nccl_gbdt_components_,
      [](NCCLGBDTComponent* thread_data) {
        if (thread_data->objective_function() != nullptr) {
          thread_data->objective_function()->OnRollbackIter();
        }
      });
  UpdateBoosterDispersion(&ObjectiveFunction::OnRollbackIter);
  this->SyncQuantRidgeAfterShrink();
  this->InvalidateFlatForest();
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::RescoreModelsOnDevices(const bool update_valid, const bool divide_by_iter) {
  const int n_trees = this->num_tree_per_iteration_;
  const int n_outputs = this->NumOutputPerIteration();
  const bool vec_mode = (this->leaf_value_dim_ > 1);
  const size_t n_models = this->models_.size();
  const size_t init_boundary = static_cast<size_t>(this->num_init_iteration_) * static_cast<size_t>(n_trees);
  const size_t start_m = this->init_iterations_need_scoring_ ? 0 : init_boundary;
  // If any refitted or foreign tree needs real-threshold scoring (e.g. categorical/linear/oblique/straddling bins),
  // delegate to RescoreModelsToRanksAndValid which handles all split types accurately.
  if (this->train_data_ != nullptr) {
    for (size_t m = start_m; m < n_models; ++m) {
      const Tree* tree = this->models_[m].get();
      if (tree->num_leaves() <= 1 && !tree->HasLinearMetadata()) {
        continue;
      }
      if (m < init_boundary || !tree->HasDatasetScoringMetadata()) {
        if (!tree->TryRebindForNumericalDataset(this->train_data_)) {
          Log::Warning("NCCL rescoring falling back to CPU host for refitted or foreign tree(s) "
                       "with categorical/oblique/linear/non-rebindable splits.");
          RescoreModelsToRanksAndValid(nullptr, update_valid, divide_by_iter);
          return;
        }
      }
    }
  }
  const int total_iters = this->iter_ + this->num_init_iteration_;
  const double inv_total = (divide_by_iter && total_iters > 0) ? (1.0 / static_cast<double>(total_iters)) : 1.0;

  std::vector<int> birth_view_indices(static_cast<size_t>(std::max(0, this->iter_)), -1);
  for (int k = 0; k < this->iter_; ++k) {
    birth_view_indices[static_cast<size_t>(k)] = FindFeatureViewIndex(this->FeatureViewForIteration(k));
  }

  const int master_device_id = this->cuda_device_id_;
  if (this->train_data_ != nullptr) {
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [this, &birth_view_indices, n_trees, n_outputs, vec_mode, n_models, start_m, init_boundary,
         divide_by_iter, total_iters, inv_total, master_device_id](NCCLGBDTComponent* thread_data) {
          if (this->refitted_dropped_init_score_) {
            thread_data->ZeroTrainScore();
          } else {
            thread_data->ResetTrainScoreToInitScore();
          }
          ScoreUpdater* su = thread_data->train_score_updater();
          const Dataset* orig_ds = su->data();
          const bool is_master = (thread_data->gpu_device_id() == master_device_id);
          for (size_t m = start_m; m < n_models; ++m) {
            const Tree* tree = this->models_[m].get();
            const int birth_iter = static_cast<int>(m / static_cast<size_t>(n_trees)) - this->num_init_iteration_;
            const int c = vec_mode ? 0 : static_cast<int>(m % static_cast<size_t>(n_trees));
            if (tree->num_leaves() <= 1 && !tree->HasLinearMetadata()) {
              const int planes = std::max(tree->leaf_value_dim(), 1);
              for (int t = 0; t < planes; ++t) {
                su->AddScore(tree->LeafOutput(0, t), c + t);
              }
              continue;
            }
            const int view_idx = (birth_iter >= 0 && static_cast<size_t>(birth_iter) < birth_view_indices.size())
                ? birth_view_indices[static_cast<size_t>(birth_iter)]
                : -1;
            const Dataset* birth_shard = thread_data->DatasetForViewIndex(view_idx);
            const Dataset* active_ds = (birth_shard != nullptr) ? birth_shard : orig_ds;
            NCCLGBDTComponent::RestoreOriginalColumnViewForDataset(active_ds);
            if (birth_shard != nullptr && birth_shard != orig_ds) {
              su->SetData(birth_shard);
            }
            if (m < init_boundary || !tree->HasDatasetScoringMetadata()) {
              auto rebound = tree->TryRebindForNumericalDataset(active_ds);
              CHECK_NOTNULL(rebound.get());
              CUDATree rank_tree(rebound.get());
              su->AddScore(&rank_tree, c);
            } else if (is_master && tree->is_cuda_tree()) {
              su->AddScore(tree, c);
            } else {
              CUDATree rank_tree(tree);
              su->AddScore(&rank_tree, c);
            }
            if (birth_shard != nullptr && birth_shard != orig_ds) {
              su->SetData(orig_ds);
            }
          }
          if (divide_by_iter && total_iters > 0) {
            for (int cur_out = 0; cur_out < n_outputs; ++cur_out) {
              su->MultiplyScore(inv_total, cur_out);
            }
          }
        });
  }

  if (update_valid && !this->valid_score_updater_.empty()) {
    nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [this, n_trees, n_outputs, vec_mode, n_models, start_m, init_boundary,
         divide_by_iter, total_iters, inv_total](NCCLGBDTComponent* /*thread_data*/) {
          for (auto& score_updater : this->valid_score_updater_) {
            if (this->refitted_dropped_init_score_) {
              score_updater->ZeroScores();
            } else {
              score_updater->ResetToInitScore();
            }
            for (size_t m = start_m; m < n_models; ++m) {
              const Tree* tree = this->models_[m].get();
              const int c = vec_mode ? 0 : static_cast<int>(m % static_cast<size_t>(n_trees));
              if (tree->num_leaves() <= 1 && !tree->HasLinearMetadata()) {
                const int planes = std::max(tree->leaf_value_dim(), 1);
                for (int t = 0; t < planes; ++t) {
                  score_updater->AddScore(tree->LeafOutput(0, t), c + t);
                }
              } else if (m < init_boundary || !tree->HasDatasetScoringMetadata()) {
                auto rebound = tree->TryRebindForNumericalDataset(score_updater->data());
                CHECK_NOTNULL(rebound.get());
                CUDATree rank_tree(rebound.get());
                score_updater->AddScore(&rank_tree, c);
              } else {
                score_updater->AddScore(tree, c);
              }
            }
            if (divide_by_iter && total_iters > 0) {
              for (int cur_out = 0; cur_out < n_outputs; ++cur_out) {
                score_updater->MultiplyScore(inv_total, cur_out);
              }
            }
          }
        });
  }
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::RescoreNesterovLookaheadOnDevices() {
  const int n_trees = this->num_tree_per_iteration_;
  const int n_outputs = this->NumOutputPerIteration();
  const bool vec_mode = (this->leaf_value_dim_ > 1);
  const size_t n_m = this->models_.size();

  struct DeltaTreeEntry {
    size_t model_idx = 0;
    int birth_view_idx = -1;
    int col = 0;
    std::unique_ptr<Tree> delta_tree;
    double bias_scale = 0.0;
  };
  std::vector<DeltaTreeEntry> deltas;
  if (this->nesterov_tree_v_.size() == n_m && this->nesterov_tree_w_.size() == n_m) {
    for (size_t m = this->nesterov_start_model_idx_; m < n_m; ++m) {
      const double dw = this->nesterov_tree_v_[m] - this->nesterov_tree_w_[m];
      if (std::fabs(dw) <= kEpsilon) {
        continue;
      }
      DeltaTreeEntry entry;
      entry.model_idx = m;
      const int birth_iter = static_cast<int>(m / static_cast<size_t>(n_trees)) - this->num_init_iteration_;
      entry.birth_view_idx = (birth_iter >= 0) ? FindFeatureViewIndex(this->FeatureViewForIteration(birth_iter)) : -1;
      entry.col = vec_mode ? 0 : static_cast<int>(m % static_cast<size_t>(n_trees));
      std::unique_ptr<Tree> dt(new Tree(*(this->models_[m].get())));
      if (m < this->tree_unscaled_snapshots_.size() && this->tree_unscaled_snapshots_[m] != nullptr) {
        dt->RestoreScaleSnapshot(*this->tree_unscaled_snapshots_[m]);
        dt->Shrinkage(dw);
        entry.bias_scale = dw;
      } else {
        const double applied_w =
            (m < this->nesterov_tree_applied_w_.size() && this->nesterov_tree_applied_w_[m] > 0.0)
                ? this->nesterov_tree_applied_w_[m]
                : 1.0;
        const double factor = dw / applied_w;
        dt->Shrinkage(factor);
        entry.bias_scale = factor;
      }
      entry.delta_tree = std::move(dt);
      deltas.push_back(std::move(entry));
    }
  }

  nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
      nccl_gbdt_components_,
      [this, &deltas, n_outputs, vec_mode](NCCLGBDTComponent* thread_data) {
        if (thread_data->nesterov_g_train() == nullptr) {
          thread_data->InitNesterovBuffers();
        }
        thread_data->nesterov_f_prev_train()->CopyFrom(*thread_data->train_score_updater());
        thread_data->nesterov_g_train()->CopyFrom(*thread_data->train_score_updater());
        ScoreUpdater* g_up = thread_data->nesterov_g_train();
        const Dataset* orig_ds = g_up->data();
        for (const auto& entry : deltas) {
          const Tree* dt = entry.delta_tree.get();
          if (dt->num_leaves() <= 1 && !dt->HasLinearMetadata()) {
            const int planes = std::max(dt->leaf_value_dim(), 1);
            for (int t = 0; t < planes; ++t) {
              g_up->AddScore(dt->LeafOutput(0, t), entry.col + t);
            }
          } else {
            const Dataset* birth_shard = thread_data->DatasetForViewIndex(entry.birth_view_idx);
            NCCLGBDTComponent::RestoreOriginalColumnViewForDataset(birth_shard != nullptr ? birth_shard : orig_ds);
            if (birth_shard != nullptr && birth_shard != orig_ds) {
              g_up->SetData(birth_shard);
            }
            CUDATree rank_delta(dt);
            g_up->AddScore(&rank_delta, entry.col);
            if (birth_shard != nullptr && birth_shard != orig_ds) {
              g_up->SetData(orig_ds);
            }
          }
          if (vec_mode) {
            if (entry.model_idx == 0) {
              for (size_t k = 0; k < this->boost_from_average_bias_.size(); ++k) {
                const double bias = this->boost_from_average_bias_[k];
                if (std::fabs(bias) > kEpsilon) {
                  g_up->AddScore(-entry.bias_scale * bias, static_cast<int>(k));
                }
              }
            }
          } else if (entry.model_idx < static_cast<size_t>(n_outputs) &&
                     entry.model_idx < this->boost_from_average_bias_.size()) {
            const double bias = this->boost_from_average_bias_[entry.model_idx];
            if (std::fabs(bias) > kEpsilon) {
              g_up->AddScore(-entry.bias_scale * bias, entry.col);
            }
          }
        }
      });

  if (!this->valid_score_updater_.empty()) {
    nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [this, &deltas, n_outputs, vec_mode](NCCLGBDTComponent* /*thread_data*/) {
          const bool valid_on_cuda = this->objective_function_ != nullptr && this->objective_function_->IsCUDAObjective();
          if (this->nesterov_g_valid_.size() < this->valid_score_updater_.size()) {
            this->nesterov_g_valid_.resize(this->valid_score_updater_.size());
          }
          if (this->nesterov_f_prev_valid_.size() < this->valid_score_updater_.size()) {
            this->nesterov_f_prev_valid_.resize(this->valid_score_updater_.size());
          }
          for (size_t v = 0; v < this->valid_score_updater_.size(); ++v) {
            if (this->nesterov_g_valid_[v] == nullptr) {
              this->nesterov_g_valid_[v] = this->CreateScoreUpdater(this->valid_score_updater_[v]->data(), valid_on_cuda);
            }
            if (this->nesterov_f_prev_valid_[v] == nullptr) {
              this->nesterov_f_prev_valid_[v] = this->CreateScoreUpdater(this->valid_score_updater_[v]->data(), valid_on_cuda);
            }
            this->nesterov_f_prev_valid_[v]->CopyFrom(*this->valid_score_updater_[v]);
            this->nesterov_g_valid_[v]->CopyFrom(*this->valid_score_updater_[v]);
            ScoreUpdater* g_up = this->nesterov_g_valid_[v].get();
            for (const auto& entry : deltas) {
              const Tree* dt = entry.delta_tree.get();
              if (dt->num_leaves() <= 1 && !dt->HasLinearMetadata()) {
                const int planes = std::max(dt->leaf_value_dim(), 1);
                for (int t = 0; t < planes; ++t) {
                  g_up->AddScore(dt->LeafOutput(0, t), entry.col + t);
                }
              } else {
                CUDATree rank_delta(dt);
                g_up->AddScore(&rank_delta, entry.col);
              }
              if (vec_mode) {
                if (entry.model_idx == 0) {
                  for (size_t k = 0; k < this->boost_from_average_bias_.size(); ++k) {
                    const double bias = this->boost_from_average_bias_[k];
                    if (std::fabs(bias) > kEpsilon) {
                      g_up->AddScore(-entry.bias_scale * bias, static_cast<int>(k));
                    }
                  }
                }
              } else if (entry.model_idx < static_cast<size_t>(n_outputs) &&
                         entry.model_idx < this->boost_from_average_bias_.size()) {
                const double bias = this->boost_from_average_bias_[entry.model_idx];
                if (std::fabs(bias) > kEpsilon) {
                  g_up->AddScore(-entry.bias_scale * bias, entry.col);
                }
              }
            }
          }
        });
  }
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::RollbackToIteration(int target_iteration) {
  this->ValidateRollbackPrerequisites(target_iteration);
  const int cur_total_iter = this->GetCurrentIteration();
  if (target_iteration >= cur_total_iter) {
    return;
  }

  const int pop_iters = cur_total_iter - target_iteration;
  const int new_iter = target_iteration - this->num_init_iteration_;
  const int n_trees = this->num_tree_per_iteration_;
  const size_t per_iter = static_cast<size_t>(n_trees);
  const size_t target_models = static_cast<size_t>(target_iteration) * per_iter;
  nccl_grad_batch_remaining_ = 0;

  // For DART, undo any pending drop from GetTrainingScore() and reverse historical normalization BEFORE popping.
  const bool is_dart = (this->config_ != nullptr && this->config_->boosting == std::string("dart"));
  if (is_dart) {
    if (this->HasPendingDartDrop()) {
      // RestoreDroppedTrees on master models (RescoreModelsOnDevices rebuilds all rank & valid scores below).
      this->RestorePendingDartDropModels();
    }
    this->ReverseDartNormalizationForPrefix(target_iteration);
  }

  double tail_log_shrink = 0.0;
  const int pop_shrink = std::min(pop_iters, static_cast<int>(this->shrink_factors_.size()));
  for (int i = 0; i < pop_shrink; ++i) {
    const double f = this->shrink_factors_[this->shrink_factors_.size() - 1 - static_cast<size_t>(i)];
    if (f > 0.0 && f != 1.0) {
      tail_log_shrink += std::log(f);
    }
  }

  for (int i = 0; i < pop_iters * n_trees; ++i) {
    this->PopModelTree();
    if (this->nesterov_initialized_ && !this->nesterov_tree_applied_w_.empty()) {
      this->nesterov_tree_applied_w_.pop_back();
    }
  }
  this->shrink_factors_.resize(this->shrink_factors_.size() - static_cast<size_t>(pop_shrink));
  this->iter_ = new_iter;
  if (this->iter_birth_views_.size() > static_cast<size_t>(this->iter_)) {
    this->iter_birth_views_.resize(static_cast<size_t>(this->iter_));
  }
  this->ClampPredictRangeToTotalIters(target_iteration);

  if (tail_log_shrink != 0.0 && !this->models_.empty()) {
    this->lazy_log_scale_ -= tail_log_shrink;
    this->has_pending_lazy_shrink_.store(true, std::memory_order_release);
  }

  bool stay_in_active_nesterov = false;
  if (this->nesterov_initialized_) {
    if (target_models > this->nesterov_start_model_idx_ && !this->nesterov_iter_betas_.empty()) {
      const size_t new_nest_iters = (target_models - this->nesterov_start_model_idx_) / per_iter;
      this->nesterov_iter_betas_.resize(new_nest_iters);
      this->nesterov_iter_ks_.resize(new_nest_iters);
      this->nesterov_k_ = this->nesterov_iter_ks_.empty() ? 0 : this->nesterov_iter_ks_.back();
      this->RecomputeNesterovTreeWeights();
      this->has_pending_lazy_shrink_.store(true, std::memory_order_release);
      stay_in_active_nesterov = true;
    } else {
      this->ClearActiveNesterovStateNoFlush();
      nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [](NCCLGBDTComponent* thread_data) { thread_data->ResetNesterovBuffers(); });
    }
  }

  while (!this->completed_nesterov_phases_.empty() &&
         this->completed_nesterov_phases_.back().start_model_idx >= target_models) {
    this->completed_nesterov_phases_.pop_back();
  }
  if (!this->completed_nesterov_phases_.empty()) {
    auto& phase = this->completed_nesterov_phases_.back();
    const bool inside_phase = (phase.start_model_idx < target_models && target_models < phase.end_model_idx);
    const bool at_phase_end = (phase.start_model_idx < target_models && target_models == phase.end_model_idx);
    if (inside_phase) {
      const size_t new_nest_iters = (target_models - phase.start_model_idx) / per_iter;
      CHECK_LE(new_nest_iters, phase.iter_betas.size());
      std::vector<double> new_applied(target_models - phase.start_model_idx, 1.0);
      double w_next = 1.0;
      for (size_t step = new_nest_iters; step-- > 0;) {
        const double w_cur =
            (step == new_nest_iters - 1) ? 1.0 : (1.0 + phase.iter_betas[step] * w_next);
        w_next = w_cur;
        const size_t base = phase.start_model_idx + step * per_iter;
        for (size_t c = 0; c < per_iter && base + c < target_models; ++c) {
          new_applied[base + c - phase.start_model_idx] = w_cur;
        }
      }
      phase.end_model_idx = target_models;
      phase.iter_betas.resize(new_nest_iters);
      phase.iter_ks.resize(new_nest_iters);
      phase.applied_w = std::move(new_applied);
      this->has_pending_lazy_shrink_.store(true, std::memory_order_release);
    }
    if (!stay_in_active_nesterov && this->config_ != nullptr && this->config_->nesterov &&
        (inside_phase || at_phase_end)) {
      this->nesterov_initialized_ = true;
      this->nesterov_use_lookahead_for_grad_ = false;
      this->nesterov_start_model_idx_ = phase.start_model_idx;
      this->nesterov_iter_betas_ = std::move(phase.iter_betas);
      this->nesterov_iter_ks_ = std::move(phase.iter_ks);
      this->nesterov_k_ = this->nesterov_iter_ks_.empty() ? 0 : this->nesterov_iter_ks_.back();
      this->nesterov_tree_applied_w_.assign(target_models, 1.0);
      for (size_t rel = 0; rel < phase.applied_w.size() && phase.start_model_idx + rel < target_models; ++rel) {
        this->nesterov_tree_applied_w_[phase.start_model_idx + rel] = phase.applied_w[rel];
      }
      this->completed_nesterov_phases_.pop_back();
      this->RecomputeNesterovTreeWeights();
      this->has_pending_lazy_shrink_.store(true, std::memory_order_release);
      stay_in_active_nesterov = true;
    }
  }

  this->FlushLazyShrinkage();

  if (this->iter_ == 0 && this->models_.empty()) {
    this->boost_from_average_bias_.clear();
    this->shrink_factors_.clear();
    this->pgbm_init_var_ = 0.0;
    this->ResetLazyShrinkage();
  }

  if (is_dart) {
    const size_t init_start = static_cast<size_t>(this->num_init_iteration_) * per_iter;
    nccl_topology_->RunOnNonMasterDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [this, init_start](NCCLGBDTComponent* thread_data) {
          thread_data->ResetRankModelsFromMaster(this->models_, init_start);
        });
  }

  // Rescore exact materialized models_ ONCE directly on GPU devices (both ranks and master valid sets).
  RescoreModelsOnDevices(/*update_valid=*/true, /*divide_by_iter=*/this->average_output_);

  if (stay_in_active_nesterov) {
    RescoreNesterovLookaheadOnDevices();
  }

  SyncNCCLCEGBUsedFeaturesFromModels(/*reset_existing=*/true);
  nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
      nccl_gbdt_components_,
      [pop_iters](NCCLGBDTComponent* thread_data) {
        if (thread_data->objective_function() != nullptr) {
          for (int i = 0; i < pop_iters; ++i) {
            thread_data->objective_function()->OnRollbackIter();
          }
        }
      });
  UpdateBoosterDispersion(&ObjectiveFunction::OnRollbackIter, pop_iters);
  this->RollbackOOBEarlyStopping();
  this->InvalidateFlatForest();
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::Init(
  const Config* gbdt_config, const Dataset* train_data,
  const ObjectiveFunction* objective_function,
  const std::vector<const Metric*>& training_metrics) {
  feature_parallel_ = gbdt_config->tree_learner == std::string("feature");
  GBDT::Init(gbdt_config, train_data, objective_function, training_metrics);
  InitNCCLComponents(gbdt_config, train_data);
}

template <>
void NCCLGBDT<RF>::Boosting();

template <>
void NCCLGBDT<RF>::Init(
  const Config* gbdt_config, const Dataset* train_data,
  const ObjectiveFunction* objective_function,
  const std::vector<const Metric*>& training_metrics) {
  feature_parallel_ = gbdt_config->tree_learner == std::string("feature");
  RF::CheckSamplingConfig(*gbdt_config, train_data->num_features());
  RF::CheckBreimanConfig(*gbdt_config);
  if (objective_function == nullptr) {
    Log::Fatal("RF mode do not support custom objective function, please use built-in objectives.");
  }
  GBDT::Init(gbdt_config, train_data, objective_function, training_metrics);
  if (this->num_init_iteration_ <= 0 && train_data->metadata().init_score() != nullptr) {
    Log::Fatal("boosting=rf does not support init_score: a random forest averages its trees, so a "
               "per-row starting score cannot be carried into the average. Train without init_score, "
               "or use boosting=gbdt.");
  }
  CHECK_EQ(this->num_tree_per_iteration_, this->num_class_);
  this->shrinkage_rate_ = 1.0f;
  InitNCCLComponents(gbdt_config, train_data);
  if (this->average_output_ && this->num_init_iteration_ > 0) {
    // Loaded RF trees are already reflected in train_data init_score (via DatasetLoader) and
    // copied into each rank's CUDAScoreUpdater during InitNCCLComponents; divide by
    // num_init_iteration_ to match single-GPU RF::Init averaging.
    const int n_init = this->num_init_iteration_;
    const int n_outputs = this->NumOutputPerIteration();
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [n_init, n_outputs](NCCLGBDTComponent* thread_data) {
          for (int cur_tree_id = 0; cur_tree_id < n_outputs; ++cur_tree_id) {
            thread_data->train_score_updater()->MultiplyScore(1.0 / static_cast<double>(n_init), cur_tree_id);
          }
        });
    for (int cur_tree_id = 0; cur_tree_id < n_outputs; ++cur_tree_id) {
      for (auto& score_updater : this->valid_score_updater_) {
        score_updater->MultiplyScore(1.0 / static_cast<double>(n_init), cur_tree_id);
      }
    }
  }
  // RF computes its static per-row gradients once from the constant init_scores_.
  this->Boosting();
}

template <>
void NCCLGBDT<DART>::Init(
  const Config* gbdt_config, const Dataset* train_data,
  const ObjectiveFunction* objective_function,
  const std::vector<const Metric*>& training_metrics) {
  feature_parallel_ = gbdt_config->tree_learner == std::string("feature");
  GBDT::Init(gbdt_config, train_data, objective_function, training_metrics);
  this->random_for_drop_ = Random(this->config_->drop_seed);
  this->sum_weight_ = 0.0;
  InitNCCLComponents(gbdt_config, train_data);
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::GatherTrainingScoreToHost() const {
  const size_t total_size = static_cast<size_t>(this->num_data_) * static_cast<size_t>(this->num_class_);
  gathered_train_score_.assign(total_size, 0.0);
  std::vector<double>& tmp_score = gathered_train_score_;
  if (feature_parallel_) {
    nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [this, &tmp_score](NCCLGBDTComponent* thread_data) {
          const data_size_t num_data_in_gpu = thread_data->num_data_in_gpu();
          for (int class_id = 0; class_id < this->num_class_; ++class_id) {
            CopyFromCUDADeviceToHost<double>(
                tmp_score.data() + NCCLClassMajorOffset(class_id, this->num_data_, 0),
                thread_data->train_score_updater()->score() + NCCLClassMajorOffset(class_id, num_data_in_gpu),
                static_cast<size_t>(num_data_in_gpu), __FILE__, __LINE__);
          }
        });
  } else {
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [this, &tmp_score](NCCLGBDTComponent* thread_data) {
          const data_size_t data_start = thread_data->data_start_index();
          const data_size_t num_data_in_gpu = thread_data->num_data_in_gpu();
          for (int class_id = 0; class_id < this->num_class_; ++class_id) {
            CopyFromCUDADeviceToHost<double>(
                tmp_score.data() + NCCLClassMajorOffset(class_id, this->num_data_, data_start),
                thread_data->train_score_updater()->score() + NCCLClassMajorOffset(class_id, num_data_in_gpu),
                static_cast<size_t>(num_data_in_gpu), __FILE__, __LINE__);
          }
        });
  }
}

template <typename GBDT_T>
const double* NCCLGBDT<GBDT_T>::GetTrainingScore(int64_t* out_len) {
  GatherTrainingScoreToHost();
  *out_len = static_cast<int64_t>(gathered_train_score_.size());
  return gathered_train_score_.data();
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::GetPredictAt(int data_idx, double* out_result, int64_t* out_len) {
  CHECK(data_idx >= 0 && data_idx <= static_cast<int>(this->valid_score_updater_.size()));
  if (data_idx != 0) {
    GBDT_T::GetPredictAt(data_idx, out_result, out_len);
    return;
  }
  // GetTrainingScore() gathers per-rank device scores into host gathered_train_score_;
  // never pass it through GBDT::GetPredictAt's CUDA device-to-host memcpy.
  const double* raw_scores = this->GetTrainingScore(out_len);
  const data_size_t num_data = this->num_data_;
  const int num_score_planes = this->NumOutputPerIteration();
  if (this->objective_function_ != nullptr) {
    std::vector<double> tree_pred(static_cast<size_t>(num_score_planes));
    std::vector<double> tmp_result(static_cast<size_t>(this->num_class_));
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) firstprivate(tree_pred, tmp_result)
    for (data_size_t i = 0; i < num_data; ++i) {
      for (int j = 0; j < num_score_planes; ++j) {
        tree_pred[static_cast<size_t>(j)] = raw_scores[static_cast<size_t>(j) * static_cast<size_t>(num_data) + i];
      }
      this->objective_function_->ConvertOutput(tree_pred.data(), tmp_result.data());
      for (int j = 0; j < this->num_class_; ++j) {
        out_result[static_cast<size_t>(j) * static_cast<size_t>(num_data) + i] = tmp_result[static_cast<size_t>(j)];
      }
    }
  } else {
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (data_size_t i = 0; i < num_data; ++i) {
      for (int j = 0; j < num_score_planes; ++j) {
        out_result[static_cast<size_t>(j) * static_cast<size_t>(num_data) + i] =
            raw_scores[static_cast<size_t>(j) * static_cast<size_t>(num_data) + i];
      }
    }
  }
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::OnPostResetConfig(const int /*old_drop_seed*/) {}

template <>
void NCCLGBDT<RF>::OnPostResetConfig(const int /*old_drop_seed*/) {
  RF::CheckSamplingConfig(*this->config_, this->train_data_->num_features());
  RF::CheckBreimanConfig(*this->config_);
  this->shrinkage_rate_ = 1.0;
  this->breiman_stats_cached_ = false;
  if (this->objective_function_ != nullptr) {
    this->Boosting();
  }
}

template <>
void NCCLGBDT<DART>::OnPostResetConfig(const int old_drop_seed) {
  if (this->config_->drop_seed != old_drop_seed) {
    this->random_for_drop_ = Random(this->config_->drop_seed);
  }
  if (this->is_update_score_cur_iter_) {
    // Preserve DART's active dropped-tree shrinkage scaling when ResetConfig runs between
    // GetTrainingScore() (which already dropped k trees) and TrainOneIter().
    const double k = static_cast<double>(this->drop_index_.size());
    if (!this->config_->xgboost_dart_mode) {
      this->shrinkage_rate_ = this->config_->learning_rate / (k + 1.0);
    } else {
      this->shrinkage_rate_ = this->config_->learning_rate / (k + this->config_->learning_rate);
    }
  }
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::CheckCustomQuantizedHessians(const score_t* hessians) const {
  if (!this->config_->use_quantized_grad) {
    return;
  }
  const int64_t total_size = static_cast<int64_t>(this->num_data_) * this->NumOutputPerIteration();
  int64_t num_negative = 0;
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) reduction(+:num_negative)
  for (int64_t i = 0; i < total_size; ++i) {
    num_negative += hessians[i] < 0.0f ? 1 : 0;
  }
  if (num_negative > 0) {
    Log::Fatal("The custom objective returned %s negative hessians; quantized gradients (quant_mode=%s) need "
               "non-negative hessians. Return non-negative hessians or set quant_mode=none.",
               std::to_string(num_negative).c_str(), this->config_->quant_mode.c_str());
  }
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::ResetTrainingData(const Dataset* train_data, const ObjectiveFunction* objective_function,
                                         const std::vector<const Metric*>& training_metrics) {
  // Validate objective / row_mult / pgbm / feature_neutral preconditions before mutating state
  // (matching GBDT::ResetTrainingData).
  this->CheckResetObjectiveFitsTrees(objective_function);
  if (std::is_same<GBDT_T, RF>::value && objective_function == nullptr) {
    Log::Fatal("RF mode do not support custom objective function, please use built-in objectives.");
  }
  GBDT::ValidateSingleTargetLabels(objective_function, train_data, "training");
  this->CheckResetObliviousHessians(train_data);
  if (objective_function != nullptr) {
    CHECK_EQ(this->NumOutputPerIteration(), objective_function->NumModelPerIteration());
    if (objective_function->IsRenewTreeOutput() && this->config_->HasMonotoneConstraint()) {
      Log::Fatal("Cannot use ``monotone_constraints`` in %s objective, please disable it.",
                 objective_function->GetName());
    }
    if (!this->models_.empty() && this->objective_function_ != nullptr &&
        !this->objective_function_->HasSameOutputs(*objective_function)) {
      Log::Fatal("Cannot switch to or from objective=ordinal_cdf, or change its ordinal_thresholds, on a model that "
                 "already has trees");
    }
    if (!this->models_.empty() && this->objective_function_ != nullptr) {
      this->ValidateResetOutputTransformCompatibility(objective_function);
    }
    const std::string obj_name(objective_function->GetName());
    if (train_data == this->train_data_ && nccl_has_row_mult_) {
      if (obj_name == std::string("survival_cox") || obj_name == std::string("fairgbm") ||
          obj_name == std::string("era_corr") || obj_name == std::string("era_sharpe") ||
          obj_name == std::string("ordinal_cdf")) {
        Log::Fatal("Cannot switch to objective '%s' while row_mult is active; clear row_mult first",
                   obj_name.c_str());
      }
      if (this->config_->pgbm_leaf_variance) {
        Log::Fatal("Cannot use pgbm_leaf_variance=true while row_mult is active; clear row_mult first");
      }
      if (objective_function->IsRenewTreeOutput() &&
          this->data_sample_strategy_ != nullptr && this->data_sample_strategy_->RowMultHasGt1()) {
        Log::Fatal("Cannot switch to objective '%s' while row_mult has entries > 1; clear row_mult first",
                   obj_name.c_str());
      }
    }
    if (this->config_->pgbm_leaf_variance && objective_function->IsRenewTreeOutput()) {
      Log::Fatal("Cannot switch to renewed-leaf objective '%s' while pgbm_leaf_variance=true.",
                 obj_name.c_str());
    }
    if (this->config_->feature_neutral_lambda > 0.0 && objective_function->IsRenewTreeOutput()) {
      Log::Fatal("Cannot switch to renewed-leaf objective '%s' while feature_neutral_lambda > 0.",
                 obj_name.c_str());
    }
  }

  if (train_data != this->train_data_) {
    if (this->leaf_value_dim_ > 1) {
      Log::Fatal("Continuing training from a vector-leaf model is not supported by the T=1 plumbing milestone.");
    }
    if (train_data == nullptr || train_data->metadata().cuda_metadata() == nullptr) {
      Log::Fatal("ResetTrainingData on multi-GPU CUDA requires a CUDA Dataset.");
    }
    if (this->train_data_ != nullptr && !this->train_data_->CheckAlign(*train_data)) {
      Log::Fatal("Cannot reset training data, since new training data has different bin mappers");
    }
    if (objective_function != nullptr && !objective_function->IsCUDAObjective()) {
      Log::Fatal("Multi-GPU training (num_gpu > 1) requires a CUDA-supported objective with device-side gradients "
                 "(got objective='%s').",
                 this->config_->objective.c_str());
    }
    this->FlushLazyShrinkage();
    // Save old components and sampling state so an exception during rebuild leaves booster intact.
    auto old_components = std::move(nccl_gbdt_components_);
    auto old_fp_state = std::move(fp_merge_state_);
    auto old_topology = std::move(nccl_topology_);
    const Dataset* old_train_data = this->train_data_;
    const data_size_t old_num_data = this->num_data_;
    const ObjectiveFunction* old_obj = this->objective_function_;
    const bool old_const_hess = this->is_constant_hessian_;
    const bool old_boosting_on_gpu = this->boosting_on_gpu_;
    auto old_train_score_updater = std::move(this->train_score_updater_);
    auto old_sample_strategy = std::move(this->data_sample_strategy_);
    auto old_feature_view_datasets = this->feature_view_datasets_;
    auto old_iter_birth_views = this->iter_birth_views_;
    auto old_global_neutralizer = std::move(global_feature_neutralizer_);
    const bool old_bagging_active = nccl_bagging_active_;
    const bool old_need_rebag = nccl_need_rebag_;
    const bool old_has_row_mult = nccl_has_row_mult_;
    const data_size_t old_global_bag_cnt = nccl_global_bag_cnt_;
    const int old_grad_batch_remaining = nccl_grad_batch_remaining_;
    try {
      this->train_data_ = train_data;
      this->num_data_ = train_data->num_data();
      this->objective_function_ = objective_function;
      this->boosting_on_gpu_ = (objective_function != nullptr && objective_function->IsCUDAObjective());
      this->train_score_updater_.reset(
          new CUDAScoreUpdater(train_data, this->NumOutputPerIteration(), this->boosting_on_gpu_));
      this->data_sample_strategy_.reset(
          SampleStrategy::CreateSampleStrategy(this->config_.get(), train_data, objective_function,
                                               this->num_tree_per_iteration_));
      this->data_sample_strategy_->ResetSampleConfig(this->config_.get(), true);
      // Compute after creating replacement sampler (GetIsConstHessian inspects data_sample_strategy_).
      this->is_constant_hessian_ = this->GetIsConstHessian(objective_function);
      this->feature_view_datasets_.clear();
      this->feature_view_learners_.clear();
      this->feature_view_configs_.clear();
      this->iter_birth_views_.assign(static_cast<size_t>(std::max(0, this->iter_)), train_data);
      global_feature_neutralizer_.reset(nullptr);
      InitNCCLComponents(this->config_.get(), train_data);
      RescoreModelsToRanksAndValid(nullptr, /*update_valid=*/false, this->average_output_);
    } catch (...) {
      this->train_data_ = old_train_data;
      this->num_data_ = old_num_data;
      this->objective_function_ = old_obj;
      this->is_constant_hessian_ = old_const_hess;
      this->boosting_on_gpu_ = old_boosting_on_gpu;
      this->train_score_updater_ = std::move(old_train_score_updater);
      this->data_sample_strategy_ = std::move(old_sample_strategy);
      this->feature_view_datasets_ = std::move(old_feature_view_datasets);
      this->iter_birth_views_ = std::move(old_iter_birth_views);
      global_feature_neutralizer_ = std::move(old_global_neutralizer);
      nccl_bagging_active_ = old_bagging_active;
      nccl_need_rebag_ = old_need_rebag;
      nccl_has_row_mult_ = old_has_row_mult;
      nccl_global_bag_cnt_ = old_global_bag_cnt;
      nccl_grad_batch_remaining_ = old_grad_batch_remaining;
      nccl_gbdt_components_ = std::move(old_components);
      fp_merge_state_ = std::move(old_fp_state);
      nccl_topology_ = std::move(old_topology);
      throw;
    }

    if (!this->vector_leaf_mode_ && this->objective_function_ != nullptr &&
        this->objective_function_->SkipEmptyClass()) {
      CHECK_EQ(this->num_tree_per_iteration_, this->num_class_);
      for (int i = 0; i < this->num_class_; ++i) {
        this->class_need_train_[i] = this->objective_function_->ClassNeedTrainWithRowMult(i, nullptr);
      }
    } else {
      this->class_need_train_.assign(static_cast<size_t>(this->num_tree_per_iteration_), true);
    }
    this->training_metrics_.clear();
    for (const auto& metric : training_metrics) {
      this->training_metrics_.push_back(metric);
    }
    this->training_metrics_.shrink_to_fit();
    if (this->nesterov_initialized_) {
      this->ArchiveAndResetNesterovState();
    }
    nccl_bagging_active_ = false;
    nccl_need_rebag_ = false;
    nccl_has_row_mult_ = false;
    this->row_mult_version_ = 0;
    this->divergence_grad_floor_ = 0.0;
    this->InvalidateConstClassCache();
    nccl_global_bag_cnt_ = 0;
    nccl_grad_batch_remaining_ = 0;
    if (this->config_->boosting == std::string("dart")) {
      const size_t init_start = static_cast<size_t>(this->num_init_iteration_) *
                                static_cast<size_t>(this->num_tree_per_iteration_);
      nccl_topology_->RunOnNonMasterDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [this, init_start](NCCLGBDTComponent* thread_data) {
            thread_data->ResetRankModelsFromMaster(this->models_, init_start);
          });
    }
    if (this->config_->boosting == std::string("rf") && this->objective_function_ != nullptr) {
      this->Boosting();
    }
    if (!this->config_->cegb_penalty_feature_coupled.empty() && !this->models_.empty()) {
      SyncNCCLCEGBUsedFeaturesFromModels(/*reset_existing=*/false);
    }
    this->ridge_free_configs_.clear();
    this->InvalidateFlatForest();
    return;
  }
  this->objective_function_ = objective_function;
  this->InvalidateConstClassCache();
  this->data_sample_strategy_->UpdateObjectiveFunction(objective_function);
  if (this->objective_function_ != nullptr) {
    int prev_dev = -1;
    int coord_dev = nccl_topology_->master_gpu_device_id();
    if (this->train_data_ != nullptr && this->train_data_->metadata().cuda_metadata() != nullptr &&
        this->train_data_->metadata().cuda_metadata()->cuda_label() != nullptr) {
      cudaPointerAttributes attr;
      if (cudaPointerGetAttributes(&attr, this->train_data_->metadata().cuda_metadata()->cuda_label()) == cudaSuccess &&
          attr.device >= 0) {
        coord_dev = attr.device;
      } else {
        cudaGetLastError();
      }
    }
    const bool switched = (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != coord_dev);
    if (switched) {
      (void)cudaSetDevice(coord_dev);
    }
    try {
      this->SyncObjectiveRowMult(/*allow_cuda_row_mult=*/true);
    } catch (...) {
      if (switched) {
        (void)cudaSetDevice(prev_dev);
      }
      throw;
    }
    if (switched) {
      (void)cudaSetDevice(prev_dev);
    }
  }
  if (!this->vector_leaf_mode_ && this->objective_function_ != nullptr &&
      this->objective_function_->SkipEmptyClass()) {
    CHECK_EQ(this->num_tree_per_iteration_, this->num_class_);
    const uint8_t* eff_mult = this->data_sample_strategy_->host_row_mult();
    for (int i = 0; i < this->num_class_; ++i) {
      this->class_need_train_[i] = this->objective_function_->ClassNeedTrainWithRowMult(i, eff_mult);
    }
  } else {
    this->class_need_train_.assign(static_cast<size_t>(this->num_tree_per_iteration_), true);
  }
  this->is_constant_hessian_ = this->GetIsConstHessian(objective_function);

  this->training_metrics_.clear();
  for (const auto& metric : training_metrics) {
    this->training_metrics_.push_back(metric);
  }
  this->training_metrics_.shrink_to_fit();

  const bool objective_on_cuda = objective_function != nullptr && objective_function->IsCUDAObjective();
  this->boosting_on_gpu_ = objective_on_cuda;
  for (auto& score_updater : this->valid_score_updater_) {
    if (auto* cuda_updater = dynamic_cast<CUDAScoreUpdater*>(score_updater.get())) {
      cuda_updater->SetBoostingOnCUDA(objective_on_cuda);
    }
  }
  for (auto& score_updater : this->nesterov_f0_valid_) {
    if (auto* cuda_updater = dynamic_cast<CUDAScoreUpdater*>(score_updater.get())) {
      cuda_updater->SetBoostingOnCUDA(objective_on_cuda);
    }
  }
  for (auto& score_updater : this->nesterov_g_valid_) {
    if (auto* cuda_updater = dynamic_cast<CUDAScoreUpdater*>(score_updater.get())) {
      cuda_updater->SetBoostingOnCUDA(objective_on_cuda);
    }
  }
  for (auto& score_updater : this->nesterov_f_prev_valid_) {
    if (auto* cuda_updater = dynamic_cast<CUDAScoreUpdater*>(score_updater.get())) {
      cuda_updater->SetBoostingOnCUDA(objective_on_cuda);
    }
  }

  const bool is_const_hess = this->is_constant_hessian_;
  Config none_cfg;
  none_cfg.objective = "none";
  const bool clear_obj = (objective_function == nullptr);
  std::atomic<bool> fields_changed(false);
  std::atomic<bool>* const fields_changed_ptr = &fields_changed;
  const Config* cfg = this->config_.get();
  const Dataset* global_train = this->train_data_;
  const bool fp = feature_parallel_;
  nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
      nccl_gbdt_components_,
      [global_train, fp, fields_changed_ptr](NCCLGBDTComponent* thread_data) {
        if (thread_data->SyncShardMetadata(global_train, fp)) {
          *fields_changed_ptr = true;
        }
      });
  bool any_shard_missing_obj = false;
  if (!clear_obj) {
    for (const auto& comp : nccl_gbdt_components_) {
      if (comp->objective_function() == nullptr) {
        any_shard_missing_obj = true;
        break;
      }
    }
  }
  // a changed field on one shard also changes what the objectives of the others derive from all rows;
  // also restore shard objectives after rolling back a failed custom-objective reset
  bool reset_obj = clear_obj || fields_changed || any_shard_missing_obj;
  if (Network::num_machines() > 1) {
    reset_obj = Network::GlobalSyncUpBySum(reset_obj ? 1.0 : 0.0) > 0.0;
  }
  nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
      &nccl_gbdt_components_,
      [is_const_hess, clear_obj, reset_obj, &none_cfg, cfg, global_train, fp](NCCLGBDTComponent* thread_data) {
        if (reset_obj) {
          thread_data->ResetObjective(clear_obj ? &none_cfg : cfg, global_train, fp);
        }
        thread_data->ResetIsConstantHessian(is_const_hess);
      });
  if (std::is_same<GBDT_T, RF>::value && reset_obj && this->config_->data_sample_strategy != std::string("goss")) {
    // a forest keeps its gradients for all trees: compute them again now that the GPUs hold the new labels. With GOSS
    // every round computes its own, and more calls here would advance the random numbers of the objective
    this->Boosting();
  }
  InitNCCLFeatureNeutralizers();
  nccl_grad_batch_remaining_ = 0;
  this->InvalidateFlatForest();
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::ResetConfig(const Config* gbdt_config) {
  auto new_config = std::unique_ptr<Config>(new Config(*gbdt_config));
  new_config->CheckMultiGPUBoostingSupport();
  if (new_config->device_type != std::string("cuda") || new_config->num_gpu != this->config_->num_gpu) {
    Log::Fatal("Cannot change device_type or num_gpu via ResetConfig for NCCLGBDT.");
  }
  if (new_config->tree_learner != this->config_->tree_learner) {
    Log::Fatal("Cannot change tree_learner via ResetConfig for NCCLGBDT.");
  }
  if (new_config->boosting != this->config_->boosting) {
    Log::Fatal("Cannot change boosting type via ResetConfig for NCCLGBDT.");
  }
  if (new_config->feature_neutral_lambda > 0.0 && !this->feature_view_datasets_.empty()) {
    Log::Fatal("Cannot enable feature_neutral_lambda > 0 while rotating feature_views are attached.");
  }
  if (new_config->trees_per_gradient > 1 && !this->feature_view_datasets_.empty()) {
    Log::Fatal("trees_per_gradient > 1 is not supported while rotating feature_views are attached.");
  }
  if (new_config->nesterov && !this->feature_view_datasets_.empty()) {
    Log::Fatal("nesterov=true is not supported with rotating feature_views.");
  }
  for (size_t i = 0; i < this->feature_view_datasets_.size(); ++i) {
    const Dataset* vds = this->feature_view_datasets_[i];
    if (vds != nullptr && vds != this->train_data_ &&
        (vds->num_data() != this->num_data_ ||
         vds->num_features() != this->train_data_->num_features() ||
         vds->num_total_features() != this->train_data_->num_total_features())) {
      Log::Fatal("feature_views[%zu] was mutated after attachment (rows/features no longer match train_data).", i);
    }
  }
  if (this->leaf_value_dim_ > 1) {
    if (new_config->tree_mode != std::string("vector_leaf")) {
      Log::Fatal("Cannot disable tree_mode=vector_leaf after multi-target vector-leaf training has started.");
    }
    if (new_config->num_class != this->leaf_value_dim_) {
      Log::Fatal("Cannot change num_class in ResetConfig for vector-leaf training.");
    }
  } else if (new_config->tree_mode == std::string("vector_leaf") && this->num_tree_per_iteration_ != 1) {
    Log::Fatal("Cannot enable tree_mode=vector_leaf for a model with num_tree_per_iteration=%d; "
               "the T=1 plumbing milestone requires 1.",
               this->num_tree_per_iteration_);
  }
  if (this->train_data_ != nullptr) {
    GBDT::CheckPerFeatureParameters(*new_config, *this->train_data_);
  } else if (!new_config->monotone_constraints.empty() && this->max_feature_idx_ >= 0 &&
             new_config->monotone_constraints.size() != static_cast<size_t>(this->max_feature_idx_ + 1)) {
    Log::Fatal("monotone_constraints has %zu values, but the model has %d features; give one per feature",
               new_config->monotone_constraints.size(), this->max_feature_idx_ + 1);
  }
  if (this->objective_function_ != nullptr && this->objective_function_->IsRenewTreeOutput() &&
      new_config->HasMonotoneConstraint()) {
    Log::Fatal("Cannot use ``monotone_constraints`` in %s objective, please disable it.",
               this->objective_function_->GetName());
  }
  GBDT::CheckMonotoneConstraintsForExistingTrees(
      this->models_, this->monotone_constraints_, new_config->monotone_constraints);
  this->ValidateModelShrinkPreconditions(*new_config);
  this->CheckTreesPerGradientForTraining(*new_config);
  const int old_drop_seed = this->config_->drop_seed;
  const bool reset_nesterov = this->nesterov_initialized_ &&
      (!new_config->nesterov || new_config->objective != this->config_->objective);
  // Keep old_config alive until every holder (sample strategy, per-rank tree learners)
  // has switched to new_config, preventing use-after-free on old config pointers.
  std::unique_ptr<Config> old_config = std::move(this->config_);
  this->config_ = std::move(new_config);
  const Config* cfg_ptr = this->config_.get();
  const Config* old_cfg_ptr = old_config.get();
  const Dataset* global_train = this->train_data_;
  const bool fp = feature_parallel_;
  const bool has_obj = (this->objective_function_ != nullptr);
  this->RefreshFeatureNeutralizer();
  const bool is_const_hess = this->GetIsConstHessian(this->objective_function_);
  try {
    this->data_sample_strategy_->ResetSampleConfig(cfg_ptr, false);
    nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
        &nccl_gbdt_components_,
        [cfg_ptr, old_cfg_ptr, global_train, fp, has_obj, is_const_hess](NCCLGBDTComponent* thread_data) {
          thread_data->SyncShardMetadata(global_train, fp);
          if (has_obj) {
            thread_data->ResetObjective(cfg_ptr, global_train, fp);
          }
          thread_data->ResetConfig(cfg_ptr, old_cfg_ptr);
          thread_data->ResetIsConstantHessian(is_const_hess);
        });
  } catch (...) {
    // Restore sampler and all rank learners back to old_cfg_ptr before destroying failed config_.
    const bool prev_const_hess = this->is_constant_hessian_;
    try {
      this->data_sample_strategy_->ResetSampleConfig(old_cfg_ptr, false);
    } catch (...) {}
    try {
      // Worker exceptions in DispatchPerDevice above abort the topology dispatcher, so rollback
      // must restore rank-local config pointers via RunPerDevice without running NCCL collectives.
      nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [old_cfg_ptr, global_train, fp, has_obj, prev_const_hess](NCCLGBDTComponent* thread_data) {
            if (has_obj) {
              thread_data->ResetObjective(old_cfg_ptr, global_train, fp, /*sync_nccl_weights=*/false);
            }
            thread_data->ResetConfig(old_cfg_ptr);
            thread_data->ResetIsConstantHessian(prev_const_hess);
          });
      // If the exception happened before DispatchPerDevice (e.g. ResetSampleConfig threw), the
      // topology is still healthy; resync rank objective class weights so training can continue safely.
      if (has_obj && !nccl_topology_->nccl_aborted()) {
        nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
            &nccl_gbdt_components_,
            [](NCCLGBDTComponent* thread_data) {
              thread_data->SyncObjectiveRowMultForRefit(/*use_full_dataset=*/false);
            });
      }
    } catch (...) {}
    this->ridge_free_configs_.clear();
    this->config_ = std::move(old_config);
    this->RefreshFeatureNeutralizer();
    throw;
  }
  this->ridge_free_configs_.clear();
  if (this->leaf_value_dim_ <= 1) {
    this->vector_leaf_mode_ = (this->config_->tree_mode == std::string("vector_leaf"));
  }
  if (feature_parallel_) {
    bool any_classic = false;
    for (const auto& comp : nccl_gbdt_components_) {
      if (comp->AnyViewNonquantClassicFallback()) {
        any_classic = true;
        break;
      }
    }
    if (any_classic) {
      for (auto& comp : nccl_gbdt_components_) {
        comp->ForceAllViewsNonquantClassicFallback();
      }
    }
  }
  this->shrinkage_rate_ = this->config_->learning_rate;
  this->monotone_constraints_ = this->config_->monotone_constraints;
  this->is_constant_hessian_ = is_const_hess;
  this->pgbm_tree_correlation_ = this->config_->pgbm_tree_correlation;
  InitNCCLFeatureNeutralizers();
  if (!this->config_->cegb_penalty_feature_coupled.empty() && !this->models_.empty()) {
    SyncNCCLCEGBUsedFeaturesFromModels(/*reset_existing=*/false);
  }
  if (reset_nesterov) {
    this->ArchiveAndResetNesterovState();
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [](NCCLGBDTComponent* thread_data) { thread_data->ResetNesterovBuffers(); });
  }
  nccl_grad_batch_remaining_ = 0;
  nccl_need_rebag_ = true;
  OnPostResetConfig(old_drop_seed);
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::ScaleExistingModel(const double factor) {
  CHECK_GT(factor, 0.0);
  const int num_outputs = this->NumOutputPerIteration();
  const bool vec_mode = this->vector_leaf_mode_;
  const bool has_bias = !this->models_.empty() && !this->boost_from_average_bias_.empty();
  const std::vector<double> biases = this->boost_from_average_bias_;
  const size_t n_models = this->models_.size();
  nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
      nccl_gbdt_components_,
      [factor, num_outputs, vec_mode, has_bias, &biases, n_models](NCCLGBDTComponent* thread_data) {
        for (int cur_tree_id = 0; cur_tree_id < num_outputs; ++cur_tree_id) {
          thread_data->train_score_updater()->MultiplyScore(factor, cur_tree_id);
          if (has_bias && cur_tree_id < static_cast<int>(biases.size()) &&
              (vec_mode ? (n_models > 0) : (cur_tree_id < static_cast<int>(n_models)))) {
            const double bias = biases[static_cast<size_t>(cur_tree_id)];
            if (std::fabs(bias) > kEpsilon) {
              thread_data->train_score_updater()->AddScore(bias * (1.0 - factor), cur_tree_id);
            }
          }
        }
      });
  for (int cur_tree_id = 0; cur_tree_id < num_outputs; ++cur_tree_id) {
    for (auto& score_updater : this->valid_score_updater_) {
      score_updater->MultiplyScore(factor, cur_tree_id);
    }
    if (has_bias && cur_tree_id < static_cast<int>(biases.size()) &&
        (vec_mode ? (n_models > 0) : (cur_tree_id < static_cast<int>(n_models)))) {
      const double bias = biases[static_cast<size_t>(cur_tree_id)];
      if (std::fabs(bias) > kEpsilon) {
        const double delta_bias = bias * (1.0 - factor);
        for (auto& score_updater : this->valid_score_updater_) {
          score_updater->AddScore(delta_bias, cur_tree_id);
        }
      }
    }
  }
  if (!this->models_.empty() && factor != 1.0) {
    CHECK_EQ(this->tree_birth_log_scale_.size(), this->models_.size());
    this->lazy_log_scale_ += std::log(factor);
    this->has_pending_lazy_shrink_.store(true, std::memory_order_release);
  }
  this->InvalidateFlatForest();
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::InitNCCLNesterovBuffers() {
  this->FlushLazyShrinkage();
  nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
      nccl_gbdt_components_,
      [](NCCLGBDTComponent* thread_data) { thread_data->InitNesterovBuffers(); });
  const bool valid_on_cuda = this->objective_function_ != nullptr && this->objective_function_->IsCUDAObjective();
  this->nesterov_f0_valid_.clear();
  this->nesterov_g_valid_.clear();
  this->nesterov_f_prev_valid_.clear();
  this->nesterov_f0_valid_.reserve(this->valid_score_updater_.size());
  this->nesterov_g_valid_.reserve(this->valid_score_updater_.size());
  this->nesterov_f_prev_valid_.reserve(this->valid_score_updater_.size());
  for (const auto& valid_updater : this->valid_score_updater_) {
    auto f0_val = this->CreateScoreUpdater(valid_updater->data(), valid_on_cuda);
    auto g_val = this->CreateScoreUpdater(valid_updater->data(), valid_on_cuda);
    auto f_prev_val = this->CreateScoreUpdater(valid_updater->data(), valid_on_cuda);
    if (!this->models_.empty()) {
      f0_val->CopyFrom(*valid_updater);
    }
    g_val->CopyFrom(*valid_updater);
    f_prev_val->CopyFrom(*valid_updater);
    this->nesterov_f0_valid_.push_back(std::move(f0_val));
    this->nesterov_g_valid_.push_back(std::move(g_val));
    this->nesterov_f_prev_valid_.push_back(std::move(f_prev_val));
  }
  this->nesterov_start_model_idx_ = this->models_.size();
  this->nesterov_k_ = 0;
  this->nesterov_iter_betas_.clear();
  this->nesterov_iter_ks_.clear();
  this->nesterov_tree_applied_w_.assign(this->models_.size(), 1.0);
  this->nesterov_tree_w_.assign(this->models_.size(), 1.0);
  this->nesterov_tree_v_.assign(this->models_.size(), 1.0);
  this->nesterov_initialized_ = true;
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::SetRowMult(const uint8_t* row_mult, data_size_t num_data) {
  if (this->train_data_ == nullptr || this->data_sample_strategy_ == nullptr) {
    Log::Fatal("Cannot set row_mult on a Booster without training data");
  }
  if (row_mult != nullptr && num_data != this->num_data_) {
    Log::Fatal("row_mult length (%d) does not match training dataset size (%d)", num_data, this->num_data_);
  }
  if (this->vector_leaf_mode_) {
    Log::Fatal("row_mult is not supported with tree_mode=vector_leaf");
  }
  if (row_mult != nullptr && this->objective_function_ != nullptr &&
      std::string(this->objective_function_->GetName()) == std::string("survival_cox")) {
    Log::Fatal("row_mult is not supported with objective=survival_cox (partial-likelihood risk sets depend on active rows)");
  }
  if (row_mult != nullptr && this->objective_function_ != nullptr &&
      std::string(this->objective_function_->GetName()) == std::string("fairgbm")) {
    Log::Fatal("row_mult is not supported with objective=fairgbm (group fairness dual rates depend on active rows); "
               "use Dataset.subset(...) or Dataset weights instead");
  }
  if (row_mult != nullptr && this->objective_function_ != nullptr &&
      std::string(this->objective_function_->GetName()) == std::string("ordinal_cdf")) {
    Log::Fatal("row_mult is not supported with objective=ordinal_cdf (its thresholds and interval widths come from the "
               "labels of all rows); use Dataset.subset(...) or Dataset weights instead");
  }
  if (row_mult != nullptr && this->objective_function_ != nullptr &&
      (std::string(this->objective_function_->GetName()) == std::string("era_corr") ||
       std::string(this->objective_function_->GetName()) == std::string("era_sharpe"))) {
    Log::Fatal("row_mult is not supported with objective=%s (per-era correlation/Sharpe depend on active rows); "
               "use Dataset.subset(...) or Dataset weights instead",
               this->objective_function_->GetName());
  }
  if (row_mult != nullptr && this->objective_function_ != nullptr &&
      this->objective_function_->IsRenewTreeOutput()) {
    bool has_gt1 = false;
    InspectRowMultCPU(row_mult, num_data, nullptr, nullptr, &has_gt1);
    if (has_gt1) {
      Log::Fatal("row_mult entries > 1 are not supported for objective '%s' (leaf outputs are renewed "
                 "from unweighted residuals); use {0, 1} masks or Dataset weights instead",
                 this->objective_function_->GetName());
    }
  }
  if (row_mult != nullptr && this->config_ != nullptr && this->config_->trees_per_gradient > 1) {
    Log::Fatal("trees_per_gradient > 1 is not supported with row_mult");
  }
  if (row_mult != nullptr && this->config_ != nullptr && this->config_->feature_neutral_lambda > 0.0) {
    Log::Fatal("row_mult is not supported with feature_neutral_lambda > 0 (feature exposure projection depends on active rows)");
  }
  if (row_mult != nullptr && this->config_ != nullptr && this->config_->pgbm_leaf_variance) {
    Log::Fatal("row_mult is not supported with pgbm_leaf_variance=true (row multiplicities distort leaf variance)");
  }
  nccl_grad_batch_remaining_ = 0;
  const uint8_t* prev_rm = this->data_sample_strategy_->host_row_mult();
  const bool mask_changed =
      ((prev_rm == nullptr) != (row_mult == nullptr)) ||
      (row_mult != nullptr && num_data > 0 &&
       std::memcmp(prev_rm, row_mult, static_cast<size_t>(num_data)) != 0);
  bool active_set_changed = false;
  if (prev_rm != nullptr || row_mult != nullptr) {
    for (data_size_t i = 0; i < this->num_data_; ++i) {
      const bool prev_act = (prev_rm == nullptr) || (prev_rm[i] != 0u);
      const bool next_act = (row_mult == nullptr) || (row_mult[i] != 0u);
      if (prev_act != next_act) {
        active_set_changed = true;
        break;
      }
    }
  }
  data_size_t global_active_rows = -1;
  int8_t global_binary_imbalanced = -1;
  if (row_mult != nullptr) {
    global_active_rows = 0;
    const bool check_bin =
        (this->config_ != nullptr && this->config_->objective == std::string("binary") &&
         this->train_data_ != nullptr && this->train_data_->metadata().label() != nullptr);
    const label_t* labels = check_bin ? this->train_data_->metadata().label() : nullptr;
    data_size_t pos = 0;
    for (data_size_t i = 0; i < num_data; ++i) {
      if (row_mult[i] == 0u) continue;
      ++global_active_rows;
      if (labels != nullptr && labels[i] > 0) {
        ++pos;
      }
    }
    if (labels != nullptr) {
      const data_size_t minority = std::min(pos, global_active_rows - pos);
      global_binary_imbalanced =
          ((minority == 0) || (static_cast<int64_t>(global_active_rows - minority) >= 50LL * minority)) ? 1 : 0;
    }
  }
  {
    int prev_dev = -1;
    int coord_dev = nccl_topology_->master_gpu_device_id();
    if (this->train_data_ != nullptr && this->train_data_->metadata().cuda_metadata() != nullptr &&
        this->train_data_->metadata().cuda_metadata()->cuda_label() != nullptr) {
      cudaPointerAttributes attr;
      if (cudaPointerGetAttributes(&attr, this->train_data_->metadata().cuda_metadata()->cuda_label()) == cudaSuccess &&
          attr.device >= 0) {
        coord_dev = attr.device;
      } else {
        cudaGetLastError();
      }
    }
    const bool switched = (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != coord_dev);
    if (switched) {
      (void)cudaSetDevice(coord_dev);
    }
    try {
      this->data_sample_strategy_->SetRowMult(row_mult, num_data);
      if (mask_changed) {
        this->row_mult_version_ = (row_mult != nullptr) ? GBDT::NextRowMultVersion() : 0;
      } else if (row_mult != nullptr && Network::num_machines() > 1) {
        this->row_mult_version_ = GBDT::NextRowMultVersion();
      }
      if (active_set_changed) {
        this->divergence_grad_floor_ = 0.0;
      }
      if (this->objective_function_ != nullptr) {
        this->objective_function_->InvalidateConstHessCache();
        this->SyncObjectiveRowMult(/*allow_cuda_row_mult=*/true);
      }
    } catch (...) {
      if (switched) {
        (void)cudaSetDevice(prev_dev);
      }
      throw;
    }
    if (switched) {
      (void)cudaSetDevice(prev_dev);
    }
  }
  nccl_has_row_mult_ = (row_mult != nullptr);
  nccl_need_rebag_ = true;
  const bool new_const_hess = this->GetIsConstHessian(this->objective_function_);
  const bool const_hess_changed = (new_const_hess != this->is_constant_hessian_);
  const bool refresh_quant = (this->config_ != nullptr && this->config_->use_quantized_grad);
  this->is_constant_hessian_ = new_const_hess;
  nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
      &nccl_gbdt_components_,
      [row_mult, global_active_rows, global_binary_imbalanced, new_const_hess, const_hess_changed,
       refresh_quant](NCCLGBDTComponent* thread_data) {
        const uint8_t* local_ptr =
            (row_mult != nullptr) ? (row_mult + thread_data->data_start_index()) : nullptr;
        thread_data->SetRowMult(local_ptr, global_active_rows, global_binary_imbalanced);
        thread_data->InvalidateConstHessCache();
        if (const_hess_changed || refresh_quant) {
          thread_data->ResetIsConstantHessian(new_const_hess);
        }
      });
  if (!this->vector_leaf_mode_ && this->objective_function_ != nullptr &&
      this->objective_function_->SkipEmptyClass()) {
    CHECK_EQ(this->num_tree_per_iteration_, this->num_class_);
    const uint8_t* eff_mult = this->data_sample_strategy_->host_row_mult();
    for (int i = 0; i < this->num_class_; ++i) {
      this->class_need_train_[i] = this->objective_function_->ClassNeedTrainWithRowMult(i, eff_mult);
    }
  }
}

template <>
void NCCLGBDT<RF>::SetRowMult(const uint8_t* row_mult, data_size_t num_data) {
  if (!this->models_.empty()) {
    Log::Fatal("Cannot change row_mult on boosting=rf after trees have already been trained");
  }
  if (this->train_data_ == nullptr || this->data_sample_strategy_ == nullptr) {
    Log::Fatal("Cannot set row_mult on a Booster without training data");
  }
  if (row_mult != nullptr && num_data != this->num_data_) {
    Log::Fatal("row_mult length (%d) does not match training dataset size (%d)", num_data, this->num_data_);
  }
  if (this->vector_leaf_mode_) {
    Log::Fatal("row_mult is not supported with tree_mode=vector_leaf");
  }
  if (row_mult != nullptr && this->objective_function_ != nullptr &&
      std::string(this->objective_function_->GetName()) == std::string("survival_cox")) {
    Log::Fatal("row_mult is not supported with objective=survival_cox (partial-likelihood risk sets depend on active rows)");
  }
  if (row_mult != nullptr && this->objective_function_ != nullptr &&
      std::string(this->objective_function_->GetName()) == std::string("fairgbm")) {
    Log::Fatal("row_mult is not supported with objective=fairgbm (group fairness dual rates depend on active rows); "
               "use Dataset.subset(...) or Dataset weights instead");
  }
  if (row_mult != nullptr && this->objective_function_ != nullptr &&
      std::string(this->objective_function_->GetName()) == std::string("ordinal_cdf")) {
    Log::Fatal("row_mult is not supported with objective=ordinal_cdf (its thresholds and interval widths come from the "
               "labels of all rows); use Dataset.subset(...) or Dataset weights instead");
  }
  if (row_mult != nullptr && this->objective_function_ != nullptr &&
      (std::string(this->objective_function_->GetName()) == std::string("era_corr") ||
       std::string(this->objective_function_->GetName()) == std::string("era_sharpe"))) {
    Log::Fatal("row_mult is not supported with objective=%s (per-era correlation/Sharpe depend on active rows); "
               "use Dataset.subset(...) or Dataset weights instead",
               this->objective_function_->GetName());
  }
  if (row_mult != nullptr && this->objective_function_ != nullptr &&
      this->objective_function_->IsRenewTreeOutput()) {
    bool has_gt1 = false;
    InspectRowMultCPU(row_mult, num_data, nullptr, nullptr, &has_gt1);
    if (has_gt1) {
      Log::Fatal("row_mult entries > 1 are not supported for objective '%s' (leaf outputs are renewed "
                 "from unweighted residuals); use {0, 1} masks or Dataset weights instead",
                 this->objective_function_->GetName());
    }
  }
  if (row_mult != nullptr && this->config_ != nullptr && this->config_->trees_per_gradient > 1) {
    Log::Fatal("trees_per_gradient > 1 is not supported with row_mult");
  }
  const uint8_t* prev_rm = this->data_sample_strategy_->host_row_mult();
  const bool mask_changed =
      ((prev_rm == nullptr) != (row_mult == nullptr)) ||
      (row_mult != nullptr && num_data > 0 &&
       std::memcmp(prev_rm, row_mult, static_cast<size_t>(num_data)) != 0);
  bool active_set_changed = false;
  if (prev_rm != nullptr || row_mult != nullptr) {
    for (data_size_t i = 0; i < this->num_data_; ++i) {
      const bool prev_act = (prev_rm == nullptr) || (prev_rm[i] != 0u);
      const bool next_act = (row_mult == nullptr) || (row_mult[i] != 0u);
      if (prev_act != next_act) {
        active_set_changed = true;
        break;
      }
    }
  }
  data_size_t global_active_rows = -1;
  int8_t global_binary_imbalanced = -1;
  if (row_mult != nullptr) {
    global_active_rows = 0;
    const bool check_bin =
        (this->config_ != nullptr && this->config_->objective == std::string("binary") &&
         this->train_data_ != nullptr && this->train_data_->metadata().label() != nullptr);
    const label_t* labels = check_bin ? this->train_data_->metadata().label() : nullptr;
    data_size_t pos = 0;
    for (data_size_t i = 0; i < num_data; ++i) {
      if (row_mult[i] == 0u) continue;
      ++global_active_rows;
      if (labels != nullptr && labels[i] > 0) {
        ++pos;
      }
    }
    if (labels != nullptr) {
      const data_size_t minority = std::min(pos, global_active_rows - pos);
      global_binary_imbalanced =
          ((minority == 0) || (static_cast<int64_t>(global_active_rows - minority) >= 50LL * minority)) ? 1 : 0;
    }
  }
  {
    int prev_dev = -1;
    int coord_dev = nccl_topology_->master_gpu_device_id();
    if (this->train_data_ != nullptr && this->train_data_->metadata().cuda_metadata() != nullptr &&
        this->train_data_->metadata().cuda_metadata()->cuda_label() != nullptr) {
      cudaPointerAttributes attr;
      if (cudaPointerGetAttributes(&attr, this->train_data_->metadata().cuda_metadata()->cuda_label()) == cudaSuccess &&
          attr.device >= 0) {
        coord_dev = attr.device;
      } else {
        cudaGetLastError();
      }
    }
    const bool switched = (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != coord_dev);
    if (switched) {
      (void)cudaSetDevice(coord_dev);
    }
    try {
      this->data_sample_strategy_->SetRowMult(row_mult, num_data);
      if (mask_changed) {
        this->row_mult_version_ = (row_mult != nullptr) ? GBDT::NextRowMultVersion() : 0;
      } else if (row_mult != nullptr && Network::num_machines() > 1) {
        this->row_mult_version_ = GBDT::NextRowMultVersion();
      }
      if (active_set_changed) {
        this->divergence_grad_floor_ = 0.0;
      }
      this->InvalidateConstClassCache();
      if (this->objective_function_ != nullptr) {
        this->objective_function_->InvalidateConstHessCache();
        this->SyncObjectiveRowMult(/*allow_cuda_row_mult=*/true);
      }
    } catch (...) {
      if (switched) {
        (void)cudaSetDevice(prev_dev);
      }
      throw;
    }
    if (switched) {
      (void)cudaSetDevice(prev_dev);
    }
  }
  nccl_has_row_mult_ = (row_mult != nullptr);
  nccl_need_rebag_ = true;
  nccl_grad_batch_remaining_ = 0;
  const bool new_const_hess = this->GetIsConstHessian(this->objective_function_);
  const bool const_hess_changed = (new_const_hess != this->is_constant_hessian_);
  const bool refresh_quant = (this->config_ != nullptr && this->config_->use_quantized_grad);
  this->is_constant_hessian_ = new_const_hess;
  nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
      &nccl_gbdt_components_,
      [row_mult, global_active_rows, global_binary_imbalanced, new_const_hess, const_hess_changed,
       refresh_quant](NCCLGBDTComponent* thread_data) {
        const uint8_t* local_ptr =
            (row_mult != nullptr) ? (row_mult + thread_data->data_start_index()) : nullptr;
        thread_data->SetRowMult(local_ptr, global_active_rows, global_binary_imbalanced);
        thread_data->InvalidateConstHessCache();
        if (const_hess_changed || refresh_quant) {
          thread_data->ResetIsConstantHessian(new_const_hess);
        }
      });
  if (!this->vector_leaf_mode_ && this->objective_function_ != nullptr &&
      this->objective_function_->SkipEmptyClass()) {
    CHECK_EQ(this->num_tree_per_iteration_, this->num_class_);
    const uint8_t* eff_mult = this->data_sample_strategy_->host_row_mult();
    for (int i = 0; i < this->num_class_; ++i) {
      this->class_need_train_[i] = this->objective_function_->ClassNeedTrainWithRowMult(i, eff_mult);
    }
  }
  if (this->objective_function_ != nullptr) {
    this->Boosting();
  }
}

template <typename GBDT_T>
data_size_t NCCLGBDT<GBDT_T>::ApplyNCCLBagging(const int iter) {
  if (this->config_->data_sample_strategy == std::string("mvs")) {
    if (this->num_data_ <= 0 || this->config_->bagging_fraction >= 1.0) {
      if (nccl_bagging_active_) {
        nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
            nccl_gbdt_components_,
            [](NCCLGBDTComponent* thread_data) { thread_data->ClearBagging(); });
        nccl_bagging_active_ = false;
      }
      nccl_need_rebag_ = false;
      nccl_global_bag_cnt_ = this->num_data_;
      return nccl_global_bag_cnt_;
    }
    std::vector<data_size_t> rank_cnts(static_cast<size_t>(nccl_topology_->num_gpu()), 0);
    const double frac = this->config_->bagging_fraction;
    const double mvs_reg = this->config_->mvs_reg;
    const int seed = this->config_->bagging_seed;
    const data_size_t global_n = this->num_data_;
    const bool fp = feature_parallel_;
    const bool det = this->config_->deterministic || FalcataPlan::Get().nonquant_deterministic;
    auto run_mvs = [&rank_cnts, frac, mvs_reg, iter, seed, global_n, fp, det](NCCLGBDTComponent* thread_data) {
      rank_cnts[static_cast<size_t>(thread_data->local_gpu_rank())] =
          thread_data->DrawMVSBag(frac, mvs_reg, iter, seed, global_n, fp, det);
    };
    if (fp) {
      nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(nccl_gbdt_components_, run_mvs);
      nccl_global_bag_cnt_ = rank_cnts[0];
    } else {
      nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(&nccl_gbdt_components_, run_mvs);
      data_size_t total = 0;
      for (const data_size_t c : rank_cnts) total += c;
      nccl_global_bag_cnt_ = total;
    }
    nccl_bagging_active_ = true;
    nccl_need_rebag_ = false;
    const data_size_t g_cnt = nccl_global_bag_cnt_;
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [g_cnt](NCCLGBDTComponent* thread_data) { thread_data->SetGlobalBagCount(g_cnt); });
    return nccl_global_bag_cnt_;
  }
  if (this->config_->data_sample_strategy == std::string("goss")) {
    const data_size_t top_k = std::max<data_size_t>(1, static_cast<data_size_t>(this->num_data_ * this->config_->top_rate));
    const data_size_t other_k = static_cast<data_size_t>(this->num_data_ * this->config_->other_rate);
    const bool skip_goss = (this->num_data_ <= 0) ||
        (iter < std::floor(1.0 / this->config_->learning_rate)) ||
        (top_k >= this->num_data_) ||
        (other_k >= this->num_data_ - top_k);
    if (skip_goss) {
      if (nccl_bagging_active_) {
        nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
            nccl_gbdt_components_,
            [](NCCLGBDTComponent* thread_data) { thread_data->ClearBagging(); });
        nccl_bagging_active_ = false;
      }
      nccl_need_rebag_ = false;
      nccl_global_bag_cnt_ = this->num_data_;
      return nccl_global_bag_cnt_;
    }
    std::vector<data_size_t> rank_cnts(static_cast<size_t>(nccl_topology_->num_gpu()), 0);
    const double top_rate = this->config_->top_rate;
    const double other_rate = this->config_->other_rate;
    const int seed = this->config_->bagging_seed;
    const data_size_t global_n = this->num_data_;
    const bool fp = feature_parallel_;
    auto run_goss = [&rank_cnts, top_rate, other_rate, iter, seed, global_n, fp](NCCLGBDTComponent* thread_data) {
      rank_cnts[static_cast<size_t>(thread_data->local_gpu_rank())] =
          thread_data->DrawGOSSBag(top_rate, other_rate, iter, seed, global_n, fp);
    };
    if (fp) {
      nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(nccl_gbdt_components_, run_goss);
      nccl_global_bag_cnt_ = rank_cnts[0];
    } else {
      nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(&nccl_gbdt_components_, run_goss);
      data_size_t total = 0;
      for (const data_size_t c : rank_cnts) total += c;
      nccl_global_bag_cnt_ = total;
    }
    nccl_bagging_active_ = true;
    nccl_need_rebag_ = false;
    const data_size_t g_cnt = nccl_global_bag_cnt_;
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [g_cnt](NCCLGBDTComponent* thread_data) { thread_data->SetGlobalBagCount(g_cnt); });
    return nccl_global_bag_cnt_;
  }
  const data_size_t num_pos_data = (this->objective_function_ != nullptr)
                                       ? this->objective_function_->NumPositiveData()
                                       : 0;
  const bool balanced = (this->config_->pos_bagging_fraction < 1.0 ||
                         this->config_->neg_bagging_fraction < 1.0) &&
                        (num_pos_data > 0);
  const bool has_bagging = (this->config_->bagging_fraction < 1.0 || balanced) &&
                           this->config_->bagging_freq > 0;
  if (!has_bagging && !nccl_has_row_mult_) {
    if (nccl_bagging_active_) {
      nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [](NCCLGBDTComponent* thread_data) { thread_data->ClearBagging(); });
      nccl_bagging_active_ = false;
    }
    nccl_need_rebag_ = false;
    nccl_global_bag_cnt_ = this->num_data_;
    return nccl_global_bag_cnt_;
  }
  // Redraw on first bagged iteration, after config/row_mult changes, and every bagging_freq iterations
  // (do not skip redraw if a small-N draw kept all rows; matches BaggingSampleStrategy::Bagging).
  const bool should_redraw = !nccl_bagging_active_ || nccl_need_rebag_ ||
      (has_bagging && (iter % this->config_->bagging_freq == 0));
  if (should_redraw) {
    if (!balanced && !this->config_->bagging_by_query && !nccl_has_row_mult_) {
      // Safe via RunPerDevice (OpenMP): DrawPhiloxBag does not call NCCL and host-syncs its count readback.
      std::vector<data_size_t> rank_cnts(static_cast<size_t>(nccl_topology_->num_gpu()), 0);
      const double frac = this->config_->bagging_fraction;
      const int seed = this->config_->bagging_seed;
      const bool fp = feature_parallel_;
      nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [&rank_cnts, frac, iter, seed, fp](NCCLGBDTComponent* thread_data) {
            rank_cnts[static_cast<size_t>(thread_data->local_gpu_rank())] =
                thread_data->DrawPhiloxBag(frac, iter, seed, fp);
          });
      if (feature_parallel_) {
        nccl_global_bag_cnt_ = rank_cnts[0];
      } else {
        data_size_t total = 0;
        for (const data_size_t c : rank_cnts) {
          total += c;
        }
        nccl_global_bag_cnt_ = total;
      }
    } else {
      // Balanced bagging, query bagging, or row_mult: run host sampler once and partition [in-bag | OOB] per rank.
      this->data_sample_strategy_->Bagging(iter, nullptr, nullptr, nullptr);
      const auto& global_indices = this->data_sample_strategy_->bag_data_indices();
      const data_size_t global_cnt = this->data_sample_strategy_->bag_data_cnt();
      const uint8_t* eff_host_mult = nccl_has_row_mult_ ? this->data_sample_strategy_->effective_host_row_mult() : nullptr;
      nccl_global_bag_cnt_ = global_cnt;
      if (feature_parallel_) {
        std::vector<data_size_t> full_indices(global_indices.begin(), global_indices.end());
        std::vector<uint8_t> full_eff;
        data_size_t first_act = 0;
        if (eff_host_mult != nullptr) {
          full_eff.assign(eff_host_mult, eff_host_mult + this->num_data_);
          first_act = this->data_sample_strategy_->effective_first_active();
        }
        nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
            nccl_gbdt_components_,
            [&full_indices, global_cnt, &full_eff, first_act](NCCLGBDTComponent* thread_data) {
              thread_data->SetHostBag(full_indices, global_cnt);
              if (!full_eff.empty()) {
                thread_data->SetEffectiveRowMult(full_eff, first_act);
              }
            });
      } else {
        const int num_ranks = nccl_topology_->num_gpu();
        std::vector<std::vector<data_size_t>> per_rank_in(static_cast<size_t>(num_ranks));
        std::vector<std::vector<data_size_t>> per_rank_oob(static_cast<size_t>(num_ranks));
        std::vector<data_size_t> rank_starts(static_cast<size_t>(num_ranks));
        std::vector<data_size_t> rank_ends(static_cast<size_t>(num_ranks));
        for (int r = 0; r < num_ranks; ++r) {
          const auto& comp = nccl_gbdt_components_[static_cast<size_t>(r)];
          rank_starts[static_cast<size_t>(r)] = comp->data_start_index();
          rank_ends[static_cast<size_t>(r)] = comp->data_end_index();
          per_rank_in[static_cast<size_t>(r)].reserve(static_cast<size_t>(comp->num_data_in_gpu()));
          per_rank_oob[static_cast<size_t>(r)].reserve(static_cast<size_t>(comp->num_data_in_gpu()));
        }
        const auto find_rank = [&](const data_size_t g) -> int {
          for (int r = 0; r < num_ranks; ++r) {
            if (g < rank_ends[static_cast<size_t>(r)]) {
              return r;
            }
          }
          return num_ranks - 1;
        };
        for (data_size_t k = 0; k < global_cnt; ++k) {
          const data_size_t g = global_indices[static_cast<size_t>(k)];
          const int r = find_rank(g);
          per_rank_in[static_cast<size_t>(r)].push_back(g - rank_starts[static_cast<size_t>(r)]);
        }
        for (data_size_t k = global_cnt; k < this->num_data_; ++k) {
          const data_size_t g = global_indices[static_cast<size_t>(k)];
          const int r = find_rank(g);
          per_rank_oob[static_cast<size_t>(r)].push_back(g - rank_starts[static_cast<size_t>(r)]);
        }
        std::vector<data_size_t> per_rank_cnt(static_cast<size_t>(num_ranks), 0);
        std::vector<std::vector<uint8_t>> per_rank_eff(static_cast<size_t>(num_ranks));
        std::vector<data_size_t> per_rank_first_active(static_cast<size_t>(num_ranks), 0);
        for (int r = 0; r < num_ranks; ++r) {
          per_rank_cnt[static_cast<size_t>(r)] =
              static_cast<data_size_t>(per_rank_in[static_cast<size_t>(r)].size());
          per_rank_in[static_cast<size_t>(r)].insert(
              per_rank_in[static_cast<size_t>(r)].end(),
              per_rank_oob[static_cast<size_t>(r)].begin(),
              per_rank_oob[static_cast<size_t>(r)].end());
          if (eff_host_mult != nullptr) {
            const data_size_t r_start = rank_starts[static_cast<size_t>(r)];
            const data_size_t r_len = rank_ends[static_cast<size_t>(r)] - r_start;
            per_rank_eff[static_cast<size_t>(r)].assign(eff_host_mult + r_start, eff_host_mult + r_start + r_len);
            for (data_size_t i = 0; i < r_len; ++i) {
              if (per_rank_eff[static_cast<size_t>(r)][static_cast<size_t>(i)] > 0) {
                per_rank_first_active[static_cast<size_t>(r)] = i;
                break;
              }
            }
          }
        }
        nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
            nccl_gbdt_components_,
            [&per_rank_in, &per_rank_cnt, &per_rank_eff, &per_rank_first_active](NCCLGBDTComponent* thread_data) {
              const size_t r = static_cast<size_t>(thread_data->local_gpu_rank());
              thread_data->SetHostBag(per_rank_in[r], per_rank_cnt[r]);
              if (!per_rank_eff[r].empty()) {
                thread_data->SetEffectiveRowMult(per_rank_eff[r], per_rank_first_active[r]);
              }
            });
      }
    }
    nccl_bagging_active_ = true;
    nccl_need_rebag_ = false;
    const data_size_t g_cnt = nccl_global_bag_cnt_;
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [g_cnt](NCCLGBDTComponent* thread_data) { thread_data->SetGlobalBagCount(g_cnt); });
  }
  return nccl_global_bag_cnt_;
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::BoostingThread(NCCLGBDTComponent* thread_data) {
  // In-place row_mult / MVS / GOSS scaling overwrites constant hessians each iteration; invalidate
  // the constant-hessian cache so GetGradients always restores unit hessians first.
  if (thread_data->has_row_mult() || thread_data->hessian_modified_in_place() ||
      thread_data->is_feature_neutral_active()) {
    thread_data->InvalidateConstHessCache();
  }
  const ObjectiveFunction* objective_function = thread_data->objective_function();
  score_t* gradients = thread_data->gradients();
  score_t* hessians = thread_data->hessians();
  const double* score = thread_data->train_score_updater()->score();
  objective_function->GetGradients(score, gradients, hessians);
  thread_data->ApplyFeatureNeutralizer(score);
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::BoostingLookaheadThread(NCCLGBDTComponent* thread_data) {
  if (thread_data->has_row_mult() || thread_data->hessian_modified_in_place() ||
      thread_data->is_feature_neutral_active()) {
    thread_data->InvalidateConstHessCache();
  }
  const ObjectiveFunction* objective_function = thread_data->objective_function();
  score_t* gradients = thread_data->gradients();
  score_t* hessians = thread_data->hessians();
  const double* score = thread_data->nesterov_g_train()->score();
  objective_function->GetGradients(score, gradients, hessians);
  thread_data->ApplyFeatureNeutralizer(score);
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::Boosting() {
  Common::FunctionTimer fun_timer("NCCLGBDT::Boosting", global_timer);
  if (this->objective_function_ == nullptr) {
    Log::Fatal("No object function provided");
  }
  PushDispersionToRanks();
  nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(&nccl_gbdt_components_, BoostingThread);
  PullStagedDispersion();
}

template <>
void NCCLGBDT<RF>::Boosting() {
  Common::FunctionTimer fun_timer("NCCLGBDT<RF>::Boosting", global_timer);
  if (this->objective_function_ == nullptr) {
    Log::Fatal("RF mode do not support custom objective function, please use built-in objectives.");
  }
  const Config* active_config = this->ActiveResetConfig();
  const int num_outputs = this->NumOutputPerIteration();
  this->init_scores_.assign(static_cast<size_t>(num_outputs), 0.0);
  for (int cur_tree_id = 0; cur_tree_id < num_outputs; ++cur_tree_id) {
    this->init_scores_[static_cast<size_t>(cur_tree_id)] = this->RFInitScore(cur_tree_id);
  }
  this->has_boosting_state_ = true;
  this->last_boosting_boost_from_average_ =
      (active_config != nullptr) ? active_config->boost_from_average : false;
  this->last_boosting_field_version_ =
      (this->train_data_ != nullptr) ? this->train_data_->field_version() : 0;
  const std::vector<double> init_scores = this->init_scores_;
  const bool need_keep_init = this->objective_function_->IsRenewTreeOutput();
  const bool has_rm = nccl_has_row_mult_;
  PushDispersionToRanks();
  nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
      &nccl_gbdt_components_,
      [num_outputs, init_scores, need_keep_init, has_rm](NCCLGBDTComponent* thread_data) {
        const double* score_ptr = nullptr;
        CUDAVector<double> tmp_scores;
        if (need_keep_init) {
          thread_data->SetRFInitScores(init_scores);
          score_ptr = thread_data->rf_init_score_all();
        } else {
          const data_size_t n = thread_data->num_data_in_gpu();
          tmp_scores.Resize(static_cast<size_t>(n) * static_cast<size_t>(num_outputs));
          for (int j = 0; j < num_outputs; ++j) {
            LaunchFillDoubleKernel(tmp_scores.RawData() + static_cast<size_t>(j) * static_cast<size_t>(n),
                                   init_scores[static_cast<size_t>(j)], static_cast<size_t>(n));
          }
          SynchronizeCUDADevice(__FILE__, __LINE__);
          score_ptr = tmp_scores.RawDataReadOnly();
        }
        if (has_rm || thread_data->hessian_modified_in_place()) {
          thread_data->InvalidateConstHessCache();
        }
        thread_data->InvalidateGradientCaches();
        thread_data->objective_function()->GetGradients(
            score_ptr, thread_data->gradients(), thread_data->hessians());
        if (has_rm) {
          thread_data->ApplyRowMultToGradients(/*current_bag=*/false);
        }
        SynchronizeCUDADevice(__FILE__, __LINE__);
      });
  PullStagedDispersion();
}

template <typename GBDT_T>
double NCCLGBDT<GBDT_T>::BoostFromAverage(int class_id, bool update_scorer) {
  double init_score = GBDT_T::BoostFromAverage(class_id, update_scorer);

  if (update_scorer && init_score != 0.0) {
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(nccl_gbdt_components_, [init_score, class_id] (NCCLGBDTComponent* thread_data) {
      thread_data->train_score_updater()->AddScore(init_score, class_id);
    });
  }

  return init_score;
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::TrainTreeLearnerThread(NCCLGBDTComponent* thread_data, const int class_id, const bool is_first_tree) {
  const data_size_t num_data_in_gpu = thread_data->num_data_in_gpu();
  const score_t* gradients = thread_data->gradients() + NCCLClassMajorOffset(class_id, num_data_in_gpu);
  const score_t* hessians = thread_data->hessians() + NCCLClassMajorOffset(class_id, num_data_in_gpu);
  thread_data->tree_learner()->SetNextQuantEfSlot(class_id);
  thread_data->tree_learner()->SetTrainableTargets(thread_data->trainable_targets());
  thread_data->SetTree(thread_data->tree_learner()->Train(gradients, hessians, is_first_tree));
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::SetRidgeFreeNCCL(const bool ridge_free) {
  const size_t n_comp = nccl_gbdt_components_.size();
  std::vector<const Config*> target_cfgs(n_comp, nullptr);
  bool any_reset = false;
  for (size_t i = 0; i < n_comp; ++i) {
    CUDASingleGPUTreeLearner* tl = nccl_gbdt_components_[i]->tree_learner();
    const Config* base = nccl_gbdt_components_[i]->ActiveTreeConfig(this->config_.get());
    const double limit = ridge_free && base->max_delta_step_from_auto ? base->AutoStepLimit() : 0.0;
    const auto on = this->ridge_free_configs_.find(tl);
    if (limit > 0.0) {
      if (on == this->ridge_free_configs_.end() || on->second->max_delta_step != limit) {
        std::unique_ptr<Config> limited(new Config(*base));
        limited->max_delta_step = limit;
        target_cfgs[i] = limited.get();
        this->ridge_free_configs_[tl] = std::move(limited);
        any_reset = true;
      } else {
        target_cfgs[i] = on->second.get();
      }
    } else {
      target_cfgs[i] = base;
      if (on != this->ridge_free_configs_.end()) {
        any_reset = true;
      }
    }
  }
  nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
      &nccl_gbdt_components_,
      [&](NCCLGBDTComponent* thread_data) {
        for (size_t i = 0; i < n_comp; ++i) {
          if (nccl_gbdt_components_[i].get() == thread_data) {
            if (any_reset) {
              thread_data->tree_learner()->ResetConfig(target_cfgs[i]);
            }
            thread_data->tree_learner()->SetQuantHessianRidgeOff(ridge_free);
            break;
          }
        }
      });
  if (any_reset) {
    for (size_t i = 0; i < n_comp; ++i) {
      if (target_cfgs[i] == nccl_gbdt_components_[i]->ActiveTreeConfig(this->config_.get())) {
        this->ridge_free_configs_.erase(nccl_gbdt_components_[i]->tree_learner());
      }
    }
  }
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::TrainTreeRidgeFallbackNCCL(const int cur_tree_id, const bool is_first_tree) {
  if (this->quant_ridge_off_from_tree_ >= static_cast<int>(this->models_.size())) {
    this->quant_ridge_off_from_tree_ = -1;
  }
  if (this->models_.empty()) {
    this->no_split_ridge_warned_ = false;
  }
  SetRidgeFreeNCCL(this->QuantRidgeOff());
  const int retries = this->RidgeRetryBudget();
  const int used_before = this->RidgeRetriesUsed();
  const bool retry_left = used_before < retries;
  if (this->QuantRidgeOff() || this->config_->ResolvedQuantMode() != QuantMode::kFixedPoint ||
      this->NumOutputPerIteration() != 1 || (!retry_left && this->no_split_ridge_warned_) || this->ModelHasSplit()) {
    nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
        &nccl_gbdt_components_,
        [is_first_tree, cur_tree_id](NCCLGBDTComponent* thread_data) {
          TrainTreeLearnerThread(thread_data, cur_tree_id, is_first_tree);
        });
    bool any_active = false;
    for (const auto& comp : nccl_gbdt_components_) {
      if (comp->tree_learner()->QuantHessianRidgeActive()) {
        any_active = true;
        break;
      }
    }
    this->last_tree_ridge_active_ = any_active;
    return;
  }
  const size_t n_comp = nccl_gbdt_components_.size();
  std::vector<std::unique_ptr<TreeLearner::DrawState>> before(n_comp);
  if (retry_left) {
    nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
        &nccl_gbdt_components_,
        [&](NCCLGBDTComponent* thread_data) {
          for (size_t i = 0; i < n_comp; ++i) {
            if (nccl_gbdt_components_[i].get() == thread_data) {
              before[i] = thread_data->tree_learner()->SaveDrawState();
              break;
            }
          }
        });
  }
  nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
      &nccl_gbdt_components_,
      [is_first_tree, cur_tree_id](NCCLGBDTComponent* thread_data) {
        TrainTreeLearnerThread(thread_data, cur_tree_id, is_first_tree);
      });
  int master_leaves = 0;
  nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(
      nccl_gbdt_components_,
      [&master_leaves](NCCLGBDTComponent* thread_data) {
        master_leaves = (thread_data->new_tree() != nullptr) ? thread_data->new_tree()->num_leaves() : 0;
      });
  bool any_ridge_active = false;
  for (size_t i = 0; i < n_comp; ++i) {
    if (nccl_gbdt_components_[i]->tree_learner()->QuantHessianRidgeActive()) {
      any_ridge_active = true;
      break;
    }
  }
  this->last_tree_ridge_active_ = any_ridge_active;
  if (master_leaves > 1 || !any_ridge_active) {
    return;
  }
  if (retry_left) {
    std::vector<std::unique_ptr<TreeLearner::DrawState>> after(n_comp);
    std::vector<std::unique_ptr<Tree>> first_trees(n_comp);
    nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
        &nccl_gbdt_components_,
        [&](NCCLGBDTComponent* thread_data) {
          for (size_t i = 0; i < n_comp; ++i) {
            if (nccl_gbdt_components_[i].get() == thread_data) {
              after[i] = thread_data->tree_learner()->SaveDrawState();
              first_trees[i].reset(thread_data->release_new_tree());
              break;
            }
          }
        });
    SetRidgeFreeNCCL(true);
    nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
        &nccl_gbdt_components_,
        [&](NCCLGBDTComponent* thread_data) {
          for (size_t i = 0; i < n_comp; ++i) {
            if (nccl_gbdt_components_[i].get() == thread_data) {
              thread_data->tree_learner()->RestoreDrawState(before[i].get());
              break;
            }
          }
        });
    nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
        &nccl_gbdt_components_,
        [is_first_tree, cur_tree_id](NCCLGBDTComponent* thread_data) {
          TrainTreeLearnerThread(thread_data, cur_tree_id, is_first_tree);
        });
    int retry_leaves = 0;
    nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [&retry_leaves](NCCLGBDTComponent* thread_data) {
          retry_leaves = (thread_data->new_tree() != nullptr) ? thread_data->new_tree()->num_leaves() : 0;
        });
    if (retry_leaves > 1) {
      this->quant_ridge_off_from_tree_ = static_cast<int>(this->models_.size());
      const TreeLearner* master_tl = nccl_gbdt_components_[0]->tree_learner();
      const auto on = this->ridge_free_configs_.find(master_tl);
      Log::Info("No split was worth more than the safety term of fixed-point quantized training; "
                "this model is grown without the term, with max_delta_step=%g",
                on != this->ridge_free_configs_.end()
                    ? on->second->max_delta_step
                    : nccl_gbdt_components_[0]->ActiveTreeConfig(this->config_.get())->max_delta_step);
      return;
    }
    this->quant_ridge_retry_attempts_ = used_before + 1;
    SetRidgeFreeNCCL(false);
    nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
        &nccl_gbdt_components_,
        [&](NCCLGBDTComponent* thread_data) {
          for (size_t i = 0; i < n_comp; ++i) {
            if (nccl_gbdt_components_[i].get() == thread_data) {
              thread_data->tree_learner()->RestoreDrawState(after[i].get());
              thread_data->SetTree(first_trees[i].release());
              break;
            }
          }
        });
  }
  const int used_now = this->RidgeRetriesUsed();
  if (!this->no_split_ridge_warned_ && retries > 0 && used_now >= retries) {
    this->no_split_ridge_warned_ = true;
    Log::Warning("No split in %d trees. Fixed-point quantized training (quant_mode=fixedpoint, also chosen by "
                 "deterministic=true on cuda) charges every split a safety term; only the first %d trees of a model "
                 "without a split are also tried without it. quant_mode=none trains without it",
                 used_now, retries);
  }
}

template <typename GBDT_T>
bool NCCLGBDT<GBDT_T>::TrainOneIter(const score_t* gradients, const score_t* hessians) {
  Common::FunctionTimer fun_timer("NCCLGBDT::TrainOneIter", global_timer);
  for (auto& component : nccl_gbdt_components_) {
    component->SetTrainableTargets(this->TrainableTargets(this->objective_function_, this->leaf_value_dim_));
  }
  if (this->leaf_value_dim_ > 1 && (gradients != nullptr || hessians != nullptr)) {
    Log::Fatal("Custom objectives are not supported with vector-leaf multi-target training.");
  }
  const bool use_nesterov = this->config_->nesterov;
  const bool custom_objective = (gradients != nullptr && hessians != nullptr);
  if (use_nesterov && custom_objective) {
    Log::Fatal("nesterov=true is not supported with custom objectives (objective=none).");
  }
  if (use_nesterov && !this->feature_view_datasets_.empty()) {
    Log::Fatal("nesterov=true is not supported with rotating feature_views.");
  }
  if (custom_objective) {
    CheckCustomQuantizedHessians(hessians);
  }
  struct ScopedNCCLFirstIterRollback {
    NCCLGBDT<GBDT_T>* owner = nullptr;
    bool armed = false;
    bool nesterov_was_uninit = false;
    explicit ScopedNCCLFirstIterRollback(NCCLGBDT<GBDT_T>* o) : owner(o) {}
    void Arm() {
      if (!armed && owner != nullptr && owner->models_.empty()) {
        armed = true;
        nesterov_was_uninit = !owner->nesterov_initialized_;
      }
    }
    void Dismiss() { armed = false; }
    ~ScopedNCCLFirstIterRollback() {
      if (!armed || owner == nullptr) return;
      try {
        while (!owner->models_.empty()) {
          owner->PopModelTree();
        }
        owner->InvalidateFlatForest();
        owner->nccl_topology_->template RunPerDevice<NCCLGBDTComponent, void>(
            owner->nccl_gbdt_components_,
            [](NCCLGBDTComponent* td) {
              if (td->train_score_updater() != nullptr) {
                td->train_score_updater()->ResetToInitScore();
              }
              if (td->objective_function() != nullptr) {
                td->objective_function()->OnDiscardIter();
              }
              if (td->tree_learner() != nullptr) {
                td->tree_learner()->ResetAfterFailedFirstIter();
              }
            });
        for (auto& score_updater : owner->valid_score_updater_) {
          if (score_updater != nullptr) {
            score_updater->ResetToInitScore();
          }
        }
        owner->boost_from_average_bias_.clear();
        owner->boost_from_average_iter_ = 0;
        owner->nccl_grad_batch_remaining_ = 0;
        if (owner->data_sample_strategy_ != nullptr) {
          owner->data_sample_strategy_->ResetAfterFailedFirstIter();
        }
        owner->OnFirstIterRollback();
        if (nesterov_was_uninit && owner->nesterov_initialized_) {
          owner->ResetNesterovState();
          owner->nccl_topology_->template RunPerDevice<NCCLGBDTComponent, void>(
              owner->nccl_gbdt_components_,
              [](NCCLGBDTComponent* td) { td->ResetNesterovBuffers(); });
        }
      } catch (const std::exception& e) {
        Log::Warning("Failed to complete NCCL first-iteration rollback cleanly: %s", e.what());
      } catch (...) {
        Log::Warning("Failed to complete NCCL first-iteration rollback cleanly (unknown exception).");
      }
    }
  } nccl_first_iter_guard(this);
  ScopedNCCLFeatureViewGuard view_guard(this, this->iter_);
  const Dataset* birth_view = this->train_data_;
  const double applied_shrink_factor = this->ApplyModelShrinkage();
  const int num_outputs = this->NumOutputPerIteration();
  const bool vec_mode = (this->leaf_value_dim_ > 1);
  std::vector<double> init_scores(static_cast<size_t>(num_outputs), 0.0);

  if (custom_objective) {
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(nccl_gbdt_components_, [this, gradients, hessians, num_outputs] (NCCLGBDTComponent* thread_data) {
      const data_size_t data_start_index = thread_data->data_start_index();
      const data_size_t num_data_in_gpu = thread_data->num_data_in_gpu();

      for (int class_id = 0; class_id < num_outputs; ++class_id) {
        CopyFromHostToCUDADevice<score_t>(
          thread_data->gradients() + NCCLClassMajorOffset(class_id, num_data_in_gpu),
          gradients + NCCLClassMajorOffset(class_id, this->num_data_, data_start_index), num_data_in_gpu, __FILE__, __LINE__);
        CopyFromHostToCUDADevice<score_t>(
          thread_data->hessians() + NCCLClassMajorOffset(class_id, num_data_in_gpu),
          hessians + NCCLClassMajorOffset(class_id, this->num_data_, data_start_index), num_data_in_gpu, __FILE__, __LINE__);
      }
    });
    nccl_grad_batch_remaining_ = 0;
    nccl_first_iter_guard.Arm();
  } else {
    nccl_first_iter_guard.Arm();
    for (int cur_out_id = 0; cur_out_id < num_outputs; ++cur_out_id) {
      init_scores[static_cast<size_t>(cur_out_id)] = BoostFromAverage(cur_out_id, true);
    }
    if (this->models_.empty()) {
      this->boost_from_average_bias_ = init_scores;
    }
    if (use_nesterov && !this->nesterov_initialized_) {
      InitNCCLNesterovBuffers();
    }
    const bool need_fresh_grad = (this->config_->trees_per_gradient <= 1) || (nccl_grad_batch_remaining_ <= 0);
    if (need_fresh_grad) {
      if (use_nesterov) {
        PushDispersionToRanks();
        nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(&nccl_gbdt_components_, BoostingLookaheadThread);
        PullStagedDispersion();
      } else {
        Boosting();
      }
      nccl_grad_batch_remaining_ = std::max(0, this->config_->trees_per_gradient - 1);
    } else {
      --nccl_grad_batch_remaining_;
    }
  }

  const bool need_grad_postprocess =
      custom_objective || (this->config_->trees_per_gradient <= 1) ||
      (nccl_grad_batch_remaining_ == std::max(0, this->config_->trees_per_gradient - 1));
  const bool hess_sampling = this->data_sample_strategy_->IsHessianChange();
  const bool need_nesterov_snapshot =
      use_nesterov && this->config_->nesterov_restart && this->nesterov_k_ > 0 &&
      (this->config_->langevin || nccl_has_row_mult_ || hess_sampling);
  if (need_nesterov_snapshot) {
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [](NCCLGBDTComponent* thread_data) { thread_data->SnapshotNesterovRawGrad(); });
  }
  if (need_grad_postprocess && this->config_->langevin) {
    const double noise_std = std::sqrt(2.0 / (this->config_->learning_rate * this->config_->diffusion_temperature));
    const int cur_iter = this->iter_;
    const int seed = this->config_->seed;
    const bool fp = feature_parallel_;
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [noise_std, cur_iter, seed, fp](NCCLGBDTComponent* thread_data) {
          thread_data->ApplyLangevinNoise(noise_std, cur_iter, seed, fp);
        });
  }

  const data_size_t global_bag_cnt = ApplyNCCLBagging(this->iter_);

  if (need_grad_postprocess && nccl_has_row_mult_) {
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [](NCCLGBDTComponent* thread_data) { thread_data->ApplyRowMultToGradients(); });
  }

  if (use_nesterov) {
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [](NCCLGBDTComponent* thread_data) {
          thread_data->nesterov_f_prev_train()->CopyFrom(*thread_data->train_score_updater());
          thread_data->train_score_updater()->CopyFrom(*thread_data->nesterov_g_train());
        });
    for (size_t v = 0; v < this->valid_score_updater_.size(); ++v) {
      this->nesterov_f_prev_valid_[v]->CopyFrom(*this->valid_score_updater_[v]);
      this->valid_score_updater_[v]->CopyFrom(*this->nesterov_g_valid_[v]);
    }
  }

  const double tree_shrinkage = this->TreeShrinkage();
  bool should_continue = false;
  for (int cur_tree_id = 0; cur_tree_id < this->num_tree_per_iteration_; ++cur_tree_id) {
    const bool is_first_tree = this->models_.size() < static_cast<size_t>(this->num_tree_per_iteration_);
    const bool grown = this->class_need_train_[cur_tree_id] && this->train_data_->num_features() > 0 && global_bag_cnt > 0;
    if (grown) {
      TrainTreeRidgeFallbackNCCL(cur_tree_id, is_first_tree);
    } else {
      const int leaf_dim = this->leaf_value_dim_;
      nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [leaf_dim](NCCLGBDTComponent* thread_data) {
            thread_data->SetTree(new Tree(2, false, false, leaf_dim));
          });
    }

    const bool pgbm_var = this->config_->pgbm_leaf_variance;
    nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(&nccl_gbdt_components_, [cur_tree_id, this, tree_shrinkage, pgbm_var] (NCCLGBDTComponent* thread_data) -> void {
      this->UpdateScoreThread(thread_data, cur_tree_id, tree_shrinkage, pgbm_var);
    });

    const double cur_init_score = init_scores[static_cast<size_t>(cur_tree_id)];
    bool need_mq_stump_init = false;
    nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [&should_continue, &need_mq_stump_init, &init_scores, this, cur_tree_id, is_first_tree,
         cur_init_score, pgbm_var, vec_mode](NCCLGBDTComponent* thread_data) -> void {
      if (thread_data->new_tree()->num_leaves() > 1) {
        should_continue = true;
        // Score validation sets BEFORE AddBias: BoostFromAverage already added init_scores.
        for (auto& score_updater : this->valid_score_updater_) {
          score_updater->AddScore(thread_data->new_tree(), cur_tree_id);
        }
        if (vec_mode) {
          bool has_init_bias = false;
          for (double b : init_scores) {
            if (std::fabs(b) > kEpsilon) {
              has_init_bias = true;
              break;
            }
          }
          if (has_init_bias) {
            thread_data->new_tree()->AddBiasVec(init_scores);
          }
        } else if (std::fabs(cur_init_score) > kEpsilon) {
          thread_data->new_tree()->AddBias(cur_init_score);
        }
      } else if (vec_mode) {
        if (this->models_.empty() &&
            !this->config_->boost_from_average &&
            this->train_data_->num_features() > 0 &&
            !this->train_score_updater_->has_init_score() &&
            this->objective_function_ != nullptr &&
            (std::string(this->objective_function_->GetName()) == std::string("multi_quantile") ||
             VectorLeafStumpStartsFromAverage(this->config_.get()))) {
          need_mq_stump_init = true;
        } else {
          std::vector<double> const_vec(static_cast<size_t>(this->leaf_value_dim_), 0.0);
          if (is_first_tree) {
            const_vec = init_scores;
          }
          thread_data->new_tree()->AsConstantTreeVec(const_vec, this->num_data_);
        }
      } else {
        const double const_val = (is_first_tree && std::fabs(cur_init_score) > kEpsilon) ? cur_init_score : 0.0;
        thread_data->new_tree()->AsConstantTree(const_val, this->num_data_);
        if (pgbm_var) {
          thread_data->new_tree()->SetLeafVar(
              std::vector<double>(static_cast<size_t>(thread_data->new_tree()->num_leaves()), 0.0));
        }
      }
    });
    if (need_mq_stump_init) {
      this->boost_from_average_bias_.assign(static_cast<size_t>(this->leaf_value_dim_), 0.0);
      for (int k = 0; k < this->leaf_value_dim_; ++k) {
        double b = (this->objective_function_ != nullptr)
            ? this->objective_function_->BoostFromScore(k)
            : 0.0;
        if (Network::num_machines() > 1) {
          b = Network::GlobalSyncUpByMean(b);
        }
        init_scores[static_cast<size_t>(k)] = b;
        this->boost_from_average_bias_[static_cast<size_t>(k)] = b;
        if (std::fabs(b) > kEpsilon) {
          nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
              nccl_gbdt_components_,
              [b, k](NCCLGBDTComponent* thread_data) {
                thread_data->train_score_updater()->AddScore(b, k);
              });
          for (auto& score_updater : this->valid_score_updater_) {
            score_updater->AddScore(b, k);
          }
        }
      }
      nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [this, &init_scores](NCCLGBDTComponent* thread_data) {
            thread_data->new_tree()->AsConstantTreeVec(init_scores, this->num_data_);
          });
    }

    if (!should_continue) {
      if (this->models_.size() < static_cast<size_t>(this->num_tree_per_iteration_)) {
        Log::Warning("Training stopped with no splits.");
      }
    }

    // add model
    nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(nccl_gbdt_components_, [this] (NCCLGBDTComponent* thread_data) -> void {
      this->PushModelTree(std::unique_ptr<Tree>(thread_data->release_new_tree()));
    });

    nccl_topology_->RunOnNonMasterDevice<NCCLGBDTComponent, void>(nccl_gbdt_components_, [] (NCCLGBDTComponent* thread_data) -> void {
      thread_data->clear_new_tree();
    });
  }
  this->InvalidateFlatForest();

  if (!should_continue) {
    nccl_grad_batch_remaining_ = 0;
    this->WarnNoSplit();
    const bool round_kept = this->models_.size() <= static_cast<size_t>(this->num_tree_per_iteration_);
    if (!round_kept) {
      for (int cur_tree_id = 0; cur_tree_id < this->num_tree_per_iteration_; ++cur_tree_id) {
        this->PopModelTree();
      }
      if (applied_shrink_factor != 1.0) {
        ScaleExistingModel(1.0 / applied_shrink_factor);
      }
      if (use_nesterov) {
        nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
            nccl_gbdt_components_,
            [](NCCLGBDTComponent* thread_data) {
              thread_data->train_score_updater()->CopyFrom(*thread_data->nesterov_f_prev_train());
            });
        for (size_t v = 0; v < this->valid_score_updater_.size(); ++v) {
          this->valid_score_updater_[v]->CopyFrom(*this->nesterov_f_prev_valid_[v]);
        }
      }
    } else {
      if (use_nesterov) {
        this->ResetNesterovState();
        nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
            nccl_gbdt_components_,
            [](NCCLGBDTComponent* thread_data) { thread_data->ResetNesterovBuffers(); });
      }
      this->shrink_factors_.push_back(applied_shrink_factor);
      this->iter_birth_views_.push_back(birth_view);
      ++this->iter_;
    }
    // (the first round's constant trees stay in the model: a round like any other)
    FinishObjectiveRound(round_kept);
    nccl_first_iter_guard.Dismiss();
    return true;
  }

  if (use_nesterov) {
    if (this->config_->nesterov_restart && this->nesterov_k_ > 0) {
      const bool used_snapshot = this->config_->langevin || nccl_has_row_mult_ ||
          this->data_sample_strategy_->IsHessianChange();
      std::vector<double> rank_dots(static_cast<size_t>(nccl_topology_->num_gpu()), 0.0);
      nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [&rank_dots, used_snapshot](NCCLGBDTComponent* thread_data) {
            const score_t* raw_g = used_snapshot ? thread_data->nesterov_raw_grad() : thread_data->gradients();
            const uint8_t* rm = thread_data->has_row_mult() ? thread_data->cuda_row_mult() : nullptr;
            rank_dots[static_cast<size_t>(thread_data->local_gpu_rank())] =
                thread_data->train_score_updater()->NesterovGradDot(*thread_data->nesterov_f_prev_train(), raw_g, rm);
          });
      double grad_dot = 0.0;
      if (feature_parallel_) {
        grad_dot = rank_dots[0];
      } else {
        for (const double d : rank_dots) {
          grad_dot += d;
        }
      }
      if (!std::isfinite(grad_dot) || grad_dot > 0.0) {
        this->nesterov_k_ = 0;
      }
    }
    ++this->nesterov_k_;
    double beta_t = 0.0;
    if (this->nesterov_k_ > 1) {
      if (this->config_->nesterov_schedule == std::string("constant")) {
        beta_t = this->config_->nesterov_max_momentum;
      } else {
        const double sched = static_cast<double>(this->nesterov_k_ - 1) / static_cast<double>(this->nesterov_k_ + 2);
        beta_t = std::min(this->config_->nesterov_max_momentum, sched);
      }
    }
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [beta_t](NCCLGBDTComponent* thread_data) {
          thread_data->nesterov_g_train()->NesterovUpdateLookahead(
              *thread_data->train_score_updater(), *thread_data->nesterov_f_prev_train(), beta_t);
        });
    for (size_t v = 0; v < this->valid_score_updater_.size(); ++v) {
      this->nesterov_g_valid_[v]->NesterovUpdateLookahead(
          *this->valid_score_updater_[v], *this->nesterov_f_prev_valid_[v], beta_t);
    }
    const bool prev_had_momentum = !this->nesterov_iter_betas_.empty() && this->nesterov_iter_betas_.back() > 0.0;
    this->nesterov_iter_betas_.push_back(beta_t);
    this->nesterov_iter_ks_.push_back(this->nesterov_k_);
    for (int c = 0; c < this->num_tree_per_iteration_; ++c) {
      this->nesterov_tree_applied_w_.push_back(1.0);
    }
    if (prev_had_momentum) {
      this->has_pending_lazy_shrink_.store(true, std::memory_order_release);
    }
  }

  this->shrink_factors_.push_back(applied_shrink_factor);
  this->iter_birth_views_.push_back(birth_view);
  FinishObjectiveRound(/*kept=*/true);
  ++this->iter_;
  nccl_first_iter_guard.Dismiss();
  return false;
}

template <>
bool NCCLGBDT<RF>::TrainOneIter(const score_t* gradients, const score_t* hessians) {
  Common::FunctionTimer fun_timer("NCCLGBDT<RF>::TrainOneIter", global_timer);
  for (auto& component : nccl_gbdt_components_) {
    component->SetTrainableTargets(this->TrainableTargets(this->objective_function_, this->leaf_value_dim_));
  }
  CHECK_EQ(gradients, nullptr);
  CHECK_EQ(hessians, nullptr);
  this->CheckCanAddTrees();

  ScopedNCCLFeatureViewGuard view_guard(this, this->iter_);
  const Dataset* birth_view = this->train_data_;
  const bool vec_mode = (this->leaf_value_dim_ > 1);
  const int num_outputs = this->NumOutputPerIteration();

  if (this->config_->data_sample_strategy == std::string("goss")) {
    // GOSS rescales small-gradient rows in place; refresh base RF gradients each iteration.
    this->Boosting();
  }
  const data_size_t global_bag_cnt = ApplyNCCLBagging(this->iter_);
  const int num_averaged = this->iter_ + this->num_init_iteration_;
  const bool use_breiman = this->IsBreimanBinaryRF();
  if (use_breiman) {
    this->EnsureBreimanStats();
  }
  const double breiman_prior = this->breiman_prior_;
  const double breiman_alpha = this->config_->rf_leaf_smoothing;
  const double breiman_sig = static_cast<double>(this->config_->sigmoid);
  const double breiman_w_neg = this->breiman_w_neg_;
  const double breiman_w_pos = this->breiman_w_pos_;

  for (int cur_tree_id = 0; cur_tree_id < this->num_tree_per_iteration_; ++cur_tree_id) {
    const bool grown = this->class_need_train_[cur_tree_id] && this->train_data_->num_features() > 0 && global_bag_cnt > 0;
    if (this->class_need_train_[cur_tree_id]) {
      if (grown) {
        TrainTreeRidgeFallbackNCCL(cur_tree_id, false);
      } else {
        const int leaf_dim = this->leaf_value_dim_;
        nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
            nccl_gbdt_components_,
            [leaf_dim](NCCLGBDTComponent* thread_data) {
              thread_data->SetTree(new Tree(2, false, false, leaf_dim));
            });
      }
      const double bias = this->init_scores_[static_cast<size_t>(cur_tree_id)];
      const std::vector<double> vec_init_scores = this->init_scores_;
      const bool renew_leaf = this->objective_function_->IsRenewTreeOutput();
      nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
          &nccl_gbdt_components_,
          [cur_tree_id, grown, bias, vec_init_scores, vec_mode, num_outputs, num_averaged, renew_leaf, use_breiman,
           breiman_prior, breiman_alpha, breiman_sig, breiman_w_neg, breiman_w_pos](NCCLGBDTComponent* thread_data) {
            Tree* tree = thread_data->new_tree();
            if (use_breiman) {
              if (!grown) {
                const double bp = std::min(1.0 - 1e-6, std::max(1e-6, breiman_prior));
                const double inv_sig = (std::fabs(breiman_sig) > kEpsilon) ? (1.0 / breiman_sig) : 1.0;
                tree->SetLeafOutput(0, std::log(bp / (1.0 - bp)) * inv_sig);
                if (tree->is_cuda_tree()) {
                  static_cast<CUDATree*>(tree)->SyncLeafOutputFromHostToCUDA();
                }
              } else {
                const Metadata& meta = thread_data->base_dataset()->metadata();
                const uint8_t* h_rm = thread_data->host_effective_row_mult();
                const uint8_t* d_rm = (h_rm != nullptr) ? thread_data->cuda_effective_row_mult() : nullptr;
                thread_data->tree_learner()->RenewTreeOutputBreimanBinary(
                    tree, meta.label(), meta.weights(), (d_rm != nullptr) ? nullptr : h_rm,
                    breiman_prior, breiman_alpha, breiman_sig, breiman_w_neg, breiman_w_pos,
                    thread_data->num_data_in_gpu(), nullptr, thread_data->local_bag_cnt(), d_rm, &meta);
                tree->RecomputeInternalValuesFromLeaves();
              }
            } else {
              if (grown && renew_leaf && thread_data->objective_function() != nullptr) {
                if (vec_mode) {
                  thread_data->tree_learner()->RenewTreeOutputVector(
                      tree, thread_data->objective_function(), thread_data->rf_init_score_all());
                } else {
                  thread_data->tree_learner()->RenewTreeOutputForClass(
                      cur_tree_id, tree, thread_data->objective_function(), nullptr,
                      thread_data->num_data_in_gpu(), nullptr, thread_data->local_bag_cnt(),
                      thread_data->rf_init_score(cur_tree_id));
                }
              }
              if (vec_mode) {
                bool has_bias = false;
                for (double b : vec_init_scores) {
                  if (std::fabs(b) > kEpsilon) {
                    has_bias = true;
                    break;
                  }
                }
                if (has_bias) {
                  tree->AddBiasVec(vec_init_scores);
                }
              } else {
                if (tree->num_leaves() == 1 && !std::isfinite(tree->LeafOutput(0))) {
                  tree->SetLeafOutput(0, 0.0);
                  if (tree->is_cuda_tree()) {
                    static_cast<CUDATree*>(tree)->SyncLeafOutputFromHostToCUDA();
                  }
                }
                if (std::fabs(bias) > kEpsilon) {
                  tree->AddBias(bias);
                }
              }
            }
            if (vec_mode) {
              for (int k = 0; k < num_outputs; ++k) {
                thread_data->train_score_updater()->MultiplyScore(num_averaged, k);
              }
            } else {
              thread_data->train_score_updater()->MultiplyScore(num_averaged, cur_tree_id);
            }
            if (grown && tree->num_leaves() > 1) {
              if (thread_data->local_bag_cnt() > 0) {
                thread_data->train_score_updater()->AddScore(thread_data->tree_learner(), tree, cur_tree_id);
              }
              if (thread_data->num_oob() > 0) {
                thread_data->train_score_updater()->AddScore(
                    tree, thread_data->cuda_oob_indices(), thread_data->num_oob(), cur_tree_id);
              }
            } else if (vec_mode) {
              thread_data->train_score_updater()->AddScore(tree, cur_tree_id);
            } else {
              const bool constant = tree->num_leaves() == 1 && !tree->HasLinearMetadata();
              if (constant) {
                thread_data->train_score_updater()->AddScore(tree->LeafOutput(0), cur_tree_id);
              } else {
                thread_data->train_score_updater()->AddScore(tree, cur_tree_id);
              }
            }
            if (vec_mode) {
              for (int k = 0; k < num_outputs; ++k) {
                thread_data->train_score_updater()->MultiplyScore(1.0 / (num_averaged + 1), k);
              }
            } else {
              thread_data->train_score_updater()->MultiplyScore(1.0 / (num_averaged + 1), cur_tree_id);
            }
          });
      nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [this, cur_tree_id, num_averaged, vec_mode, num_outputs](NCCLGBDTComponent* thread_data) {
            Tree* tree = thread_data->new_tree();
            this->CheckTreeOutputsAreFinite(tree, this->iter_, cur_tree_id);
            const bool constant = !vec_mode && tree->num_leaves() == 1 && !tree->HasLinearMetadata();
            for (auto& score_updater : this->valid_score_updater_) {
              if (vec_mode) {
                for (int k = 0; k < num_outputs; ++k) {
                  score_updater->MultiplyScore(num_averaged, k);
                }
                score_updater->AddScore(tree, cur_tree_id);
                for (int k = 0; k < num_outputs; ++k) {
                  score_updater->MultiplyScore(1.0 / (num_averaged + 1), k);
                }
              } else {
                score_updater->MultiplyScore(num_averaged, cur_tree_id);
                if (constant) {
                  score_updater->AddScore(tree->LeafOutput(0), cur_tree_id);
                } else {
                  score_updater->AddScore(tree, cur_tree_id);
                }
                score_updater->MultiplyScore(1.0 / (num_averaged + 1), cur_tree_id);
              }
            }
            this->PushModelTree(std::unique_ptr<Tree>(thread_data->release_new_tree()));
          });
      nccl_topology_->RunOnNonMasterDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [](NCCLGBDTComponent* thread_data) { thread_data->clear_new_tree(); });
    } else {
      const double c_val = this->ConstantClassScore(cur_tree_id);
      std::unique_ptr<Tree> new_tree(new Tree(2, false, false));
      new_tree->AsConstantTree(c_val, this->num_data_);
      this->CheckTreeOutputsAreFinite(new_tree.get(), this->iter_, cur_tree_id);
      nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [cur_tree_id, c_val, num_averaged](NCCLGBDTComponent* thread_data) {
            thread_data->train_score_updater()->MultiplyScore(num_averaged, cur_tree_id);
            thread_data->train_score_updater()->AddScore(c_val, cur_tree_id);
            thread_data->train_score_updater()->MultiplyScore(1.0 / (num_averaged + 1), cur_tree_id);
          });
      nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [this, cur_tree_id, c_val, num_averaged](NCCLGBDTComponent* /*thread_data*/) {
            for (auto& score_updater : this->valid_score_updater_) {
              score_updater->MultiplyScore(num_averaged, cur_tree_id);
              score_updater->AddScore(c_val, cur_tree_id);
              score_updater->MultiplyScore(1.0 / (num_averaged + 1), cur_tree_id);
            }
          });
      this->PushModelTree(std::move(new_tree));
    }
  }
  this->iter_birth_views_.push_back(birth_view);
  this->InvalidateFlatForest();
  ++this->iter_;
  if (this->NumOutputPerIteration() > 1 && this->config_->ResolvedQuantMode() == QuantMode::kFixedPoint &&
      !this->no_split_ridge_warned_ && this->last_tree_ridge_active_ && !this->ModelHasSplit()) {
    this->no_split_ridge_warned_ = true;
    this->WarnNoSplitRidge();
  }
  return false;
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::RenewNCCLRefitTreeOutputs(
    NCCLGBDTComponent* thread_data, const Tree* old_tree, Tree* new_tree, int tree_id, double d_decay,
    const double* score_ptr, bool use_rf_scalar_residual, double rf_residual_base,
    bool allow_single_leaf, const uint8_t* host_row_mult, const uint8_t* cuda_row_mult) {
  const ObjectiveFunction* obj = thread_data->objective_function();
  const int min_leaves = allow_single_leaf ? 1 : 2;
  if (obj == nullptr || !obj->IsRenewTreeOutput() || new_tree == nullptr ||
      new_tree->is_linear() || new_tree->num_leaves() < min_leaves || !(d_decay < 1.0)) {
    return;
  }
  const data_size_t n_loc = thread_data->num_data_in_gpu();
  const double shrink = old_tree->shrinkage();
  std::function<double(const label_t*, int)> residual_getter;
  if (use_rf_scalar_residual) {
    residual_getter = [rf_residual_base](const label_t* lbl, int i) {
      return static_cast<double>(lbl[i]) - rf_residual_base;
    };
  } else {
    residual_getter = [score_ptr](const label_t* lbl, int i) {
      return static_cast<double>(lbl[i]) - score_ptr[i];
    };
  }
  if (new_tree->is_cuda_tree()) {
    CUDATree* cuda_new_tree = static_cast<CUDATree*>(new_tree);
    cuda_new_tree->ZeroLeafOutputsOnDevice();
    thread_data->tree_learner()->SetAllowEmptyLeafRenewal(true);
    thread_data->tree_learner()->SetRenewalRowMask(host_row_mult, cuda_row_mult);
    thread_data->tree_learner()->SetSkipRenewalHostSync(true);
    struct NCCLCUDARenewalGuard {
      TreeLearner* learner;
      ~NCCLCUDARenewalGuard() noexcept {
        learner->SetSkipRenewalHostSync(false);
        learner->SetRenewalRowMask(nullptr, nullptr);
        learner->SetAllowEmptyLeafRenewal(false);
      }
    } guard{thread_data->tree_learner()};
    thread_data->tree_learner()->RenewTreeOutputForClass(
        tree_id, new_tree, obj, residual_getter, n_loc, nullptr, n_loc, score_ptr);
    cuda_new_tree->BlendRenewedLeafOutputsOnDevice(old_tree, d_decay, shrink);
    return;
  }
  const int nl = new_tree->num_leaves();
  for (int leaf = 0; leaf < nl; ++leaf) {
    new_tree->SetLeafOutput(leaf, 0.0);
  }
  thread_data->tree_learner()->SetAllowEmptyLeafRenewal(true);
  thread_data->tree_learner()->SetRenewalRowMask(host_row_mult, cuda_row_mult);
  struct NCCLRenewalGuard {
    TreeLearner* learner;
    ~NCCLRenewalGuard() noexcept {
      learner->SetRenewalRowMask(nullptr, nullptr);
      learner->SetAllowEmptyLeafRenewal(false);
    }
  } guard{thread_data->tree_learner()};
  thread_data->tree_learner()->RenewTreeOutputForClass(
      tree_id, new_tree, obj, residual_getter, n_loc, nullptr, n_loc, score_ptr);
  for (int leaf = 0; leaf < nl; ++leaf) {
    new_tree->SetLeafOutput(
        leaf, d_decay * old_tree->LeafOutput(leaf) + (1.0 - d_decay) * (new_tree->LeafOutput(leaf) * shrink));
  }
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::ShrinkAndAddDroppedDART(const double /*scale*/, const bool /*add_to_train*/) {}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::ApplyInitBiasToDroppedDART(const double /*sign*/) {}

template <>
void NCCLGBDT<DART>::ApplyInitBiasToDroppedDART(const double sign) {
  if (this->drop_index_.empty() || this->boost_from_average_bias_.empty() || this->boost_from_average_iter_ < 0) {
    return;
  }
  const int master_dev = nccl_topology_->master_gpu_device_id();
  const int num_trees = this->num_tree_per_iteration_;
  const int init_iter = this->num_init_iteration_;
  const int bias_iter = this->boost_from_average_iter_;
  const std::vector<int>& dropped = this->drop_index_;
  bool any_bias_tree = false;
  for (int i : dropped) {
    if (i == bias_iter) {
      any_bias_tree = true;
      break;
    }
  }
  if (!any_bias_tree) {
    return;
  }
  nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
      nccl_gbdt_components_,
      [this, master_dev, sign, num_trees, init_iter, bias_iter](NCCLGBDTComponent* thread_data) {
        const bool is_master = (thread_data->gpu_device_id() == master_dev);
        for (int cur_tree_id = 0; cur_tree_id < num_trees; ++cur_tree_id) {
          const size_t curr_tree = static_cast<size_t>(bias_iter) * static_cast<size_t>(num_trees) +
                                   static_cast<size_t>(cur_tree_id);
          if (!this->TreeHasInitBias(curr_tree)) {
            continue;
          }
          if (!is_master && bias_iter < init_iter) {
            continue;
          }
          Tree* tree = is_master
                           ? this->models_[curr_tree].get()
                           : thread_data->rank_model(static_cast<size_t>(bias_iter - init_iter) * num_trees + cur_tree_id);
          const double prev_shrink = tree->shrinkage();
          if (this->vector_leaf_mode_) {
            std::vector<double> delta(this->boost_from_average_bias_.size());
            for (size_t k = 0; k < delta.size(); ++k) {
              delta[k] = sign * this->boost_from_average_bias_[k];
            }
            tree->AddBiasVec(delta);
          } else {
            tree->AddBias(sign * this->boost_from_average_bias_[static_cast<size_t>(cur_tree_id)]);
          }
          tree->SetShrinkage(prev_shrink);
        }
      });
  this->InvalidateFlatForest();
}

template <>
void NCCLGBDT<DART>::ShrinkAndAddDroppedDART(const double scale, const bool add_to_train) {
  if (this->drop_index_.empty()) {
    return;
  }
  const int master_dev = nccl_topology_->master_gpu_device_id();
  const int num_trees = this->num_tree_per_iteration_;
  const int init_iter = this->num_init_iteration_;
  const std::vector<int>& dropped = this->drop_index_;
  std::vector<int> dropped_view_indices(dropped.size(), -1);
  if (add_to_train && (!this->feature_view_datasets_.empty() || !this->iter_birth_views_.empty())) {
    for (size_t di = 0; di < dropped.size(); ++di) {
      const int birth_iter = dropped[di] - init_iter;
      const Dataset* birth_ds = (birth_iter >= 0) ? this->FeatureViewForIteration(birth_iter) : this->train_data_;
      dropped_view_indices[di] = FindFeatureViewIndex(birth_ds);
    }
  }
  nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
      nccl_gbdt_components_,
      [this, master_dev, scale, add_to_train, num_trees, init_iter, &dropped,
       &dropped_view_indices](NCCLGBDTComponent* thread_data) {
        const bool is_master = (thread_data->gpu_device_id() == master_dev);
        const Dataset* orig_ds = nullptr;
        if (add_to_train) {
          thread_data->RestoreOriginalColumnView();
          orig_ds = thread_data->train_score_updater()->data();
        }
        for (size_t di = 0; di < dropped.size(); ++di) {
          const int i = dropped[di];
          const Dataset* target_ds = add_to_train ? thread_data->DatasetForViewIndex(dropped_view_indices[di]) : nullptr;
          if (add_to_train) {
            NCCLGBDTComponent::RestoreOriginalColumnViewForDataset(target_ds != nullptr ? target_ds : orig_ds);
          }
          if (add_to_train && target_ds != nullptr && target_ds != thread_data->train_score_updater()->data()) {
            thread_data->train_score_updater()->SetData(target_ds);
          }
          for (int cur_tree_id = 0; cur_tree_id < num_trees; ++cur_tree_id) {
            Tree* tree = is_master
                             ? this->models_[static_cast<size_t>(i) * num_trees + cur_tree_id].get()
                             : thread_data->rank_model(static_cast<size_t>(i - init_iter) * num_trees + cur_tree_id);
            tree->Shrinkage(scale);
            if (add_to_train) {
              thread_data->train_score_updater()->AddScore(tree, cur_tree_id);
            }
          }
        }
        if (add_to_train && orig_ds != nullptr && orig_ds != thread_data->train_score_updater()->data()) {
          thread_data->train_score_updater()->SetData(orig_ds);
        }
      });
  this->InvalidateFlatForest();
}

template <>
const double* NCCLGBDT<DART>::GetTrainingScore(int64_t* out_len) {
  if (!this->is_update_score_cur_iter_) {
    this->SelectDroppedTrees();
    ApplyInitBiasToDroppedDART(-1.0);
    ShrinkAndAddDroppedDART(-1.0, true);
    this->is_update_score_cur_iter_ = true;
    this->has_pending_drop_ = !this->drop_index_.empty();
  }
  GatherTrainingScoreToHost();
  *out_len = static_cast<int64_t>(gathered_train_score_.size());
  return gathered_train_score_.data();
}

template <>
bool NCCLGBDT<DART>::TrainOneIter(const score_t* gradients, const score_t* hessians) {
  Common::FunctionTimer fun_timer("NCCLGBDT<DART>::TrainOneIter", global_timer);
  for (auto& component : nccl_gbdt_components_) {
    component->SetTrainableTargets(this->TrainableTargets(this->objective_function_, this->leaf_value_dim_));
  }
  const bool custom_objective = (gradients != nullptr && hessians != nullptr);
  if (custom_objective) {
    CheckCustomQuantizedHessians(hessians);
  }
  struct ScopedNCCLFirstIterRollback {
    NCCLGBDT<DART>* owner = nullptr;
    bool armed = false;
    explicit ScopedNCCLFirstIterRollback(NCCLGBDT<DART>* o) : owner(o) {}
    void Arm() {
      if (!armed && owner != nullptr && owner->models_.empty()) {
        armed = true;
      }
    }
    void Dismiss() { armed = false; }
    ~ScopedNCCLFirstIterRollback() {
      if (!armed || owner == nullptr) return;
      try {
        while (!owner->models_.empty()) {
          owner->PopModelTree();
        }
        owner->InvalidateFlatForest();
        const auto& empty_models = owner->models_;
        owner->nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
            owner->nccl_gbdt_components_,
            [&empty_models](NCCLGBDTComponent* td) {
              td->ResetRankModelsFromMaster(empty_models, 0);
              if (td->train_score_updater() != nullptr) {
                td->train_score_updater()->ResetToInitScore();
              }
              if (td->objective_function() != nullptr) {
                td->objective_function()->OnDiscardIter();
              }
              if (td->tree_learner() != nullptr) {
                td->tree_learner()->ResetAfterFailedFirstIter();
              }
            });
        for (auto& score_updater : owner->valid_score_updater_) {
          if (score_updater != nullptr) {
            score_updater->ResetToInitScore();
          }
        }
        owner->boost_from_average_bias_.clear();
        owner->boost_from_average_iter_ = 0;
        if (owner->data_sample_strategy_ != nullptr) {
          owner->data_sample_strategy_->ResetAfterFailedFirstIter();
        }
        owner->OnFirstIterRollback();
      } catch (const std::exception& e) {
        Log::Warning("Failed to complete NCCL DART first-iteration rollback cleanly: %s", e.what());
      } catch (...) {
        Log::Warning("Failed to complete NCCL DART first-iteration rollback cleanly (unknown exception).");
      }
    }
  } nccl_first_iter_guard(this);
  ScopedNCCLFeatureViewGuard view_guard(this, this->iter_);
  const Dataset* birth_view = this->train_data_;
  const bool vec_mode = (this->leaf_value_dim_ > 1);
  const int num_outputs = this->NumOutputPerIteration();

  // Step 1: drop selected trees from every rank's training score before computing gradients.
  // If GetTrainingScore() already dropped trees for this iteration (e.g. custom fobj in
  // Booster.update(fobj=...)), reuse that drop instead of double-dropping.
  nccl_first_iter_guard.Arm();
  if (!this->is_update_score_cur_iter_) {
    this->SelectDroppedTrees();
    ApplyInitBiasToDroppedDART(-1.0);
    ShrinkAndAddDroppedDART(-1.0, true);
    this->is_update_score_cur_iter_ = true;
    this->has_pending_drop_ = !this->drop_index_.empty();
  }

  // Step 2: compute gradients from dropped training scores (or scatter custom host gradients).
  std::vector<double> init_scores(static_cast<size_t>(num_outputs), 0.0);
  if (custom_objective) {
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [this, gradients, hessians, num_outputs](NCCLGBDTComponent* thread_data) {
          const data_size_t data_start_index = thread_data->data_start_index();
          const data_size_t num_data_in_gpu = thread_data->num_data_in_gpu();
          for (int class_id = 0; class_id < num_outputs; ++class_id) {
            CopyFromHostToCUDADevice<score_t>(
                thread_data->gradients() + NCCLClassMajorOffset(class_id, num_data_in_gpu),
                gradients + NCCLClassMajorOffset(class_id, this->num_data_, data_start_index),
                num_data_in_gpu, __FILE__, __LINE__);
            CopyFromHostToCUDADevice<score_t>(
                thread_data->hessians() + NCCLClassMajorOffset(class_id, num_data_in_gpu),
                hessians + NCCLClassMajorOffset(class_id, this->num_data_, data_start_index),
                num_data_in_gpu, __FILE__, __LINE__);
          }
        });
  } else {
    nccl_first_iter_guard.Arm();
    const bool capture_init_bias = this->models_.empty();
    for (int cur_out_id = 0; cur_out_id < num_outputs; ++cur_out_id) {
      init_scores[static_cast<size_t>(cur_out_id)] = BoostFromAverage(cur_out_id, true);
    }
    if (capture_init_bias) {
      this->boost_from_average_bias_ = init_scores;
      this->boost_from_average_iter_ = 0;
    }
    Boosting();
  }

  const data_size_t global_bag_cnt = ApplyNCCLBagging(this->iter_);
  if (nccl_has_row_mult_) {
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [](NCCLGBDTComponent* thread_data) { thread_data->ApplyRowMultToGradients(); });
  }

  // Step 3: grow this iteration's trees with DART shrinkage_rate_.
  bool should_continue = false;
  for (int cur_tree_id = 0; cur_tree_id < this->num_tree_per_iteration_; ++cur_tree_id) {
    const bool is_first_tree = this->models_.size() < static_cast<size_t>(this->num_tree_per_iteration_);
    const bool grown = this->class_need_train_[cur_tree_id] && this->train_data_->num_features() > 0 && global_bag_cnt > 0;
    if (grown) {
      TrainTreeRidgeFallbackNCCL(cur_tree_id, is_first_tree);
    } else {
      const int leaf_dim = this->leaf_value_dim_;
      nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [leaf_dim](NCCLGBDTComponent* thread_data) {
            thread_data->SetTree(new Tree(2, false, false, leaf_dim));
          });
    }

    const double dart_shrinkage = this->shrinkage_rate_;
    const double cur_init_score = init_scores[static_cast<size_t>(cur_tree_id)];
    const bool pgbm_var = this->config_->pgbm_leaf_variance;
    nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
        &nccl_gbdt_components_,
        [cur_tree_id, this, dart_shrinkage, pgbm_var](NCCLGBDTComponent* thread_data) {
          this->UpdateScoreThread(thread_data, cur_tree_id, dart_shrinkage, pgbm_var);
        });

    nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [&should_continue, &init_scores, this, cur_tree_id, is_first_tree, cur_init_score, pgbm_var, vec_mode](NCCLGBDTComponent* thread_data) {
          if (thread_data->new_tree()->num_leaves() > 1) {
            should_continue = true;
            // Score validation sets BEFORE AddBias: BoostFromAverage already added init_scores.
            for (auto& score_updater : this->valid_score_updater_) {
              score_updater->AddScore(thread_data->new_tree(), cur_tree_id);
            }
            if (vec_mode) {
              bool has_bias = false;
              for (double b : init_scores) {
                if (std::fabs(b) > kEpsilon) {
                  has_bias = true;
                  break;
                }
              }
              if (has_bias) {
                const double prev_shrink = thread_data->new_tree()->shrinkage();
                thread_data->new_tree()->AddBiasVec(init_scores);
                thread_data->new_tree()->SetShrinkage(prev_shrink);
              }
            } else if (std::fabs(cur_init_score) > kEpsilon) {
              const double prev_shrink = thread_data->new_tree()->shrinkage();
              thread_data->new_tree()->AddBias(cur_init_score);
              thread_data->new_tree()->SetShrinkage(prev_shrink);
            }
          } else if (vec_mode) {
            std::vector<double> const_vec(static_cast<size_t>(this->leaf_value_dim_), 0.0);
            if (is_first_tree) const_vec = init_scores;
            thread_data->new_tree()->AsConstantTreeVec(const_vec, this->num_data_);
          } else if (is_first_tree && std::fabs(cur_init_score) > kEpsilon) {
            thread_data->new_tree()->AsConstantTree(cur_init_score, this->num_data_);
            if (pgbm_var) {
              thread_data->new_tree()->SetLeafVar(
                  std::vector<double>(static_cast<size_t>(thread_data->new_tree()->num_leaves()), 0.0));
            }
          } else {
            thread_data->new_tree()->AsConstantTree(0.0, this->num_data_);
            if (pgbm_var) {
              thread_data->new_tree()->SetLeafVar(
                  std::vector<double>(static_cast<size_t>(thread_data->new_tree()->num_leaves()), 0.0));
            }
          }
          this->PushModelTree(std::unique_ptr<Tree>(thread_data->release_new_tree()));
        });

    nccl_topology_->RunOnNonMasterDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [&init_scores, this, is_first_tree, cur_init_score, vec_mode](NCCLGBDTComponent* thread_data) {
          if (thread_data->new_tree()->num_leaves() > 1) {
            if (vec_mode) {
              bool has_bias = false;
              for (double b : init_scores) {
                if (std::fabs(b) > kEpsilon) {
                  has_bias = true;
                  break;
                }
              }
              if (has_bias) {
                const double prev_shrink = thread_data->new_tree()->shrinkage();
                thread_data->new_tree()->AddBiasVec(init_scores);
                thread_data->new_tree()->SetShrinkage(prev_shrink);
              }
            } else if (std::fabs(cur_init_score) > kEpsilon) {
              const double prev_shrink = thread_data->new_tree()->shrinkage();
              thread_data->new_tree()->AddBias(cur_init_score);
              thread_data->new_tree()->SetShrinkage(prev_shrink);
            }
          } else if (vec_mode) {
            std::vector<double> const_vec(static_cast<size_t>(this->leaf_value_dim_), 0.0);
            if (is_first_tree) const_vec = init_scores;
            thread_data->new_tree()->AsConstantTreeVec(const_vec, thread_data->num_data_in_gpu());
          } else if (is_first_tree && std::fabs(cur_init_score) > kEpsilon) {
            thread_data->new_tree()->AsConstantTree(cur_init_score, thread_data->num_data_in_gpu());
          } else {
            thread_data->new_tree()->AsConstantTree(0.0, thread_data->num_data_in_gpu());
          }
          thread_data->PushRankModelTree(std::unique_ptr<Tree>(thread_data->release_new_tree()));
        });
  }
  this->InvalidateFlatForest();

  if (!should_continue) {
    this->WarnNoSplit();
    // Undo drop so previously dropped trees keep their positive weights & scores.
    ShrinkAndAddDroppedDART(-1.0, true);
    ApplyInitBiasToDroppedDART(1.0);
    this->drop_index_.clear();
    const bool round_kept = this->models_.size() <= static_cast<size_t>(this->num_tree_per_iteration_);
    if (!round_kept) {
      for (int cur_tree_id = 0; cur_tree_id < this->num_tree_per_iteration_; ++cur_tree_id) {
        this->PopModelTree();
      }
      const int num_trees = this->num_tree_per_iteration_;
      nccl_topology_->RunOnNonMasterDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [num_trees](NCCLGBDTComponent* thread_data) {
            for (int cur_tree_id = 0; cur_tree_id < num_trees; ++cur_tree_id) {
              thread_data->PopRankModelTree();
            }
          });
    } else {
      // Stump-only first iteration is kept in models_; keep iter_ and tree_weight_ aligned with DART::TrainOneIter.
      this->iter_birth_views_.push_back(birth_view);
      ++this->iter_;
      if (!this->config_->uniform_drop && static_cast<int>(this->tree_weight_.size()) < this->iter_) {
        this->tree_weight_.push_back(this->shrinkage_rate_);
        this->sum_weight_ += this->shrinkage_rate_;
      }
      if (this->dart_norm_history_base_iter_ + static_cast<int>(this->dart_norm_history_.size()) < this->iter_) {
        DART::DartNormStep step;
        step.rng_before = this->drop_rng_before_;
        step.sum_weight_before = this->sum_weight_before_;
        this->dart_norm_history_.push_back(std::move(step));
      }
    }
    FinishObjectiveRound(round_kept);
    this->is_update_score_cur_iter_ = false;
    this->has_pending_drop_ = false;
    nccl_first_iter_guard.Dismiss();
    return true;
  }

  // Step 4: DART normalize dropped trees across validation (master) and training (all ranks).
  const double sum_w_before = this->sum_weight_;
  const double k = static_cast<double>(this->drop_index_.size());
  double applied_dart_scale = 1.0;
  if (!this->drop_index_.empty()) {
    if (!this->config_->xgboost_dart_mode) {
      ShrinkAndAddDroppedDART(1.0 / (k + 1.0), false);
      nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [this](NCCLGBDTComponent* /*thread_data*/) { this->ApplyDroppedTreesToValidScores(); });
      ShrinkAndAddDroppedDART(-k, true);
      applied_dart_scale = k / (k + 1.0);
      if (!this->config_->uniform_drop) {
        for (const int i : this->drop_index_) {
          this->sum_weight_ -= this->tree_weight_[i - this->num_init_iteration_] * (1.0 / (k + 1.0));
          this->tree_weight_[i - this->num_init_iteration_] *= (k / (k + 1.0));
        }
      }
    } else {
      ShrinkAndAddDroppedDART(this->shrinkage_rate_, false);
      nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [this](NCCLGBDTComponent* /*thread_data*/) { this->ApplyDroppedTreesToValidScores(); });
      ShrinkAndAddDroppedDART(-k / this->config_->learning_rate, true);
      applied_dart_scale = k / (k + this->config_->learning_rate);
      if (!this->config_->uniform_drop) {
        for (const int i : this->drop_index_) {
          this->sum_weight_ -= this->tree_weight_[i - this->num_init_iteration_] * (1.0 / (k + this->config_->learning_rate));
          this->tree_weight_[i - this->num_init_iteration_] *= (k / (k + this->config_->learning_rate));
        }
      }
    }
    ApplyInitBiasToDroppedDART(1.0);
  }

  {
    DART::DartNormStep step;
    step.dropped_iters = this->drop_index_;
    step.scale_factor = applied_dart_scale;
    step.rng_before = this->drop_rng_before_;
    step.sum_weight_before = sum_w_before;
    this->dart_norm_history_.push_back(std::move(step));
  }
  if (!this->config_->uniform_drop) {
    this->tree_weight_.push_back(this->shrinkage_rate_);
    this->sum_weight_ += this->shrinkage_rate_;
  }
  this->iter_birth_views_.push_back(birth_view);
  ++this->iter_;
  FinishObjectiveRound(/*kept=*/true);
  this->is_update_score_cur_iter_ = false;
  this->has_pending_drop_ = false;
  nccl_first_iter_guard.Dismiss();
  return false;
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::UpdateScoreThread(NCCLGBDTComponent* thread_data, const int cur_tree_id,
                                         const double shrinkage_rate, const bool pgbm_leaf_variance) {
  if (thread_data->new_tree()->num_leaves() > 1) {
    if (thread_data->objective_function() != nullptr && thread_data->objective_function()->IsRenewTreeOutput()) {
      if (thread_data->new_tree()->leaf_value_dim() > 1) {
        thread_data->tree_learner()->RenewTreeOutputVector(
            thread_data->new_tree(), thread_data->objective_function(),
            thread_data->train_score_updater()->score());
      } else {
        const double* score_ptr = thread_data->train_score_updater()->score() +
            NCCLClassMajorOffset(cur_tree_id, thread_data->num_data_in_gpu());
        thread_data->tree_learner()->RenewTreeOutputForClass(
            cur_tree_id, thread_data->new_tree(), thread_data->objective_function(),
            nullptr, thread_data->num_data_in_gpu(), nullptr, thread_data->local_bag_cnt(), score_ptr);
      }
    }
    if (pgbm_leaf_variance) {
      thread_data->tree_learner()->ComputePGBMLeafVariance(thread_data->new_tree());
    }
    thread_data->new_tree()->Shrinkage(shrinkage_rate);
    if (thread_data->local_bag_cnt() > 0) {
      thread_data->train_score_updater()->AddScore(
        thread_data->tree_learner(),
        thread_data->new_tree(),
        cur_tree_id);
    }
    if (thread_data->num_oob() > 0) {
      thread_data->train_score_updater()->AddScore(
        thread_data->new_tree(),
        thread_data->cuda_oob_indices(),
        thread_data->num_oob(),
        cur_tree_id);
    }
  }
}

template <typename GBDT_T>
std::vector<double> NCCLGBDT<GBDT_T>::EvalOneMetric(const Metric* metric, const double* score, const data_size_t num_data) const {
  if (score == this->train_score_updater_->score()) {
    const int metric_dev = (this->config_->gpu_device_id >= 0) ? this->config_->gpu_device_id : 0;
    const int master_dev = nccl_topology_->master_gpu_device_id();
    // Feature-parallel ranks each hold the full score array: read only from master (no overlapping writes,
    // and zero host round-trip for CUDA metrics when master_dev == metric_dev).
    if (feature_parallel_ && metric->IsCUDAMetric() && master_dev == metric_dev) {
      std::vector<double> res;
      nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [this, metric, &res](NCCLGBDTComponent* thread_data) {
            res = metric->Eval(thread_data->train_score_updater()->score(), this->objective_function_);
          });
      return res;
    }

    // delegate to per gpu train score updater
    const size_t total_size = static_cast<size_t>(num_data) * static_cast<size_t>(this->num_class_);
    // GBDT::OutputMetric / GetEvalAt evaluate every training metric inside one MetricScoreTransferScope, over
    // scores that cannot change in between: gather them for the first metric only. The scope resets
    // metric_transferred_source_ on entry and exit, and the base EvalOneMetric overwrites it for any other score
    // it transfers, so the mark below holds only while gathered_train_score_ is these scores.
    const bool gathered = this->metric_transfer_scope_active_ && this->metric_transferred_source_ == score &&
                          this->metric_transferred_size_ == total_size && gathered_train_score_.size() == total_size;
    if (!gathered) {
      GatherTrainingScoreToHost();
      gathered_train_score_on_device_ = false;
      this->metric_transferred_source_ = score;
      this->metric_transferred_size_ = total_size;
    }

    if (metric->IsCUDAMetric()) {
      // CUDA metrics allocate their buffers on metric_dev (config_->gpu_device_id, defaulting to 0).
      // Use an exception-safe RAII guard so this->cuda_score_ and metric->Eval execute on metric_dev
      // even if gpu_device_id_list chose a different master device, then always restore master_dev.
      struct ScopedCUDADevice {
        int restore_dev = -1;
        ScopedCUDADevice(int target, int cur) {
          if (target != cur) {
            SetCUDADevice(target, __FILE__, __LINE__);
            restore_dev = cur;
          }
        }
        ~ScopedCUDADevice() {
          if (restore_dev >= 0) {
            (void)cudaSetDevice(restore_dev);
          }
        }
      };
      ScopedCUDADevice dev_guard(metric_dev, master_dev);
      if (!gathered_train_score_on_device_) {
        if (total_size > this->cuda_score_.Size()) {
          this->cuda_score_.Resize(total_size);
        }
        CopyFromHostToCUDADevice<double>(this->cuda_score_.RawData(), gathered_train_score_.data(), total_size,
                                         __FILE__, __LINE__);
        gathered_train_score_on_device_ = true;
      }
      return metric->Eval(this->cuda_score_.RawData(), this->objective_function_);
    }
    return metric->Eval(gathered_train_score_.data(), this->objective_function_);
  } else {
    const int metric_dev = (this->config_->gpu_device_id >= 0) ? this->config_->gpu_device_id : 0;
    const int master_dev = nccl_topology_->master_gpu_device_id();
    if (metric->IsCUDAMetric() && master_dev != metric_dev) {
      // Validation scores live on master_dev (or host when !boosting_on_gpu_), while CUDA metrics
      // own their metadata/workspaces on metric_dev. Stage to metric_dev under an exception-safe guard.
      const size_t total_size = static_cast<size_t>(num_data) * static_cast<size_t>(this->NumOutputPerIteration());
      std::vector<double> tmp_valid_score(total_size);
      if (this->boosting_on_gpu_) {
        CopyFromCUDADeviceToHost<double>(tmp_valid_score.data(), score, total_size, __FILE__, __LINE__);
      } else {
        std::copy(score, score + total_size, tmp_valid_score.data());
      }
      struct ScopedCUDADevice {
        int restore_dev = -1;
        ScopedCUDADevice(int target, int cur) {
          if (target != cur) {
            SetCUDADevice(target, __FILE__, __LINE__);
            restore_dev = cur;
          }
        }
        ~ScopedCUDADevice() {
          if (restore_dev >= 0) {
            (void)cudaSetDevice(restore_dev);
          }
        }
      };
      ScopedCUDADevice dev_guard(metric_dev, master_dev);
      if (total_size > this->cuda_score_.Size()) {
        this->cuda_score_.Resize(total_size);
      }
      CopyFromHostToCUDADevice<double>(this->cuda_score_.RawData(), tmp_valid_score.data(), total_size,
                                       __FILE__, __LINE__);
      return metric->Eval(this->cuda_score_.RawData(), this->objective_function_);
    }
    return GBDT_T::EvalOneMetric(metric, score, num_data);
  }
}

template class NCCLGBDT<GBDT>;
template class NCCLGBDT<RF>;
template class NCCLGBDT<DART>;

}  // namespace Falcata

#endif  // USE_CUDA
