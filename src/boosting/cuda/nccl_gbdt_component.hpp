/*!
 * Copyright (c) 2023-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2023-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifndef FALCATA_SRC_BOOSTING_CUDA_NCCL_GBDT_COMPONENT_HPP_
#define FALCATA_SRC_BOOSTING_CUDA_NCCL_GBDT_COMPONENT_HPP_

#ifdef USE_CUDA

#include <Falcata/objective_function.h>
#include <Falcata/tree.h>

#include <algorithm>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Falcata/cuda/cuda_bagging.hpp>
#include <Falcata/cuda/cuda_objective_function.hpp>
#include <Falcata/cuda/cuda_row_mult.hpp>
#include "cuda_score_updater.hpp"
#include "nccl_row_split.hpp"
#include "../feature_neutral.hpp"
#include "../../objective/cuda/cuda_era_objective.hpp"
#include "../../objective/cuda/cuda_fairgbm_objective.hpp"
#include "../../objective/cuda/cuda_survival_objective.hpp"
#include "../../treelearner/cuda/cuda_single_gpu_tree_learner.hpp"
#include "../../treelearner/cuda/cuda_feature_parallel.hpp"

namespace Falcata {

class NCCLGBDTComponent: public NCCLInfo {
 public:
  NCCLGBDTComponent() {}

  ~NCCLGBDTComponent() {
    if (cuda_bag_pinned_cnt_ != nullptr) {
      (void)FreePinnedHost(cuda_bag_pinned_cnt_);
      cuda_bag_pinned_cnt_ = nullptr;
      cuda_bag_mapped_cnt_device_ = nullptr;
    }
  }

  // Rows of the largest rank's share (rank 0's): the full row set for feature-parallel, else
  // ceil(rows / num_ranks), the split Init applies (NCCLRankRowRange). num_ranks is the number of ranks that train on
  // this machine (NCCLTopology::num_gpu()), not the device count. NCCLGBDT::Init sizes the dense_rowdata decision for
  // all ranks with it.
  static data_size_t MaxNumDataPerRank(const data_size_t num_data, const bool feature_parallel, const int num_ranks) {
    if (feature_parallel) {
      return num_data;
    }
    return NCCLMaxNumDataPerRank(num_data, num_ranks);
  }

  // dense_rowdata_fits: the dense_rowdata size rule decided once for the whole training by NCCLGBDT::Init; every
  // rank's Dataset gets the same value, so every rank lays out the same row-wise bin (Dataset::SetDenseRowDataFits).
  // num_ranks: the ranks that train on this machine (NCCLTopology::num_gpu()), over which the rows are split.
  void Init(const Config* config, const Dataset* train_data, const int num_output_per_iteration, const bool boosting_on_gpu, const bool is_constant_hessian,
            const bool dense_rowdata_fits, const int num_ranks, FeatureParallelMergeState* fp_state = nullptr,
            const Json* forced_splits_json = nullptr, const NCCLRowRange* explicit_range = nullptr,
            const std::vector<uint8_t>* allowed_raw_mask = nullptr) {
    dense_rowdata_fits_ = dense_rowdata_fits;
    boosting_on_gpu_ = boosting_on_gpu;
    is_constant_hessian_ = is_constant_hessian;
    fp_state_ = fp_state;
    global_num_data_ = train_data->num_data();
    if (fp_state != nullptr) {
      // feature-parallel: every rank holds the FULL row set; the parallelism
      // is over feature stripes inside the tree learner
      data_start_index_ = 0;
      data_end_index_ = train_data->num_data();
      num_data_in_gpu_ = train_data->num_data();
    } else if (explicit_range != nullptr) {
      data_start_index_ = explicit_range->start;
      data_end_index_ = explicit_range->end;
      num_data_in_gpu_ = explicit_range->num_data();
    } else {
      const NCCLRowRange rows = NCCLRankRowRange(train_data->num_data(), num_ranks, local_gpu_rank_);
      data_start_index_ = rows.start;
      data_end_index_ = rows.end;
      num_data_in_gpu_ = rows.num_data();
    }
    hessian_modified_in_place_ =
        (config->data_sample_strategy == std::string("mvs") ||
         config->data_sample_strategy == std::string("goss"));

    dataset_.reset(new Dataset(num_data_in_gpu_));
    dataset_->ReSize(num_data_in_gpu_);
    dataset_->CopyFeatureMapperFrom(train_data);
    std::vector<data_size_t> used_indices(num_data_in_gpu_);
    for (data_size_t data_index = data_start_index_; data_index < data_end_index_; ++data_index) {
      used_indices[data_index - data_start_index_] = data_index;
    }
    dataset_->CopySubrowToDevice(train_data, used_indices.data(), num_data_in_gpu_, true, gpu_device_id_);
    if (fp_state == nullptr) {
      // Preserve global era & constraint_group IDs across row shards so every rank
      // indexes identical global era / constraint-group slots in NCCL reductions.
      const Metadata& gmeta = train_data->metadata();
      if (gmeta.eras() != nullptr && gmeta.num_eras() > 0) {
        dataset_->mutable_metadata()->SetEraPreservingGlobalIds(
            gmeta.eras() + data_start_index_, num_data_in_gpu_, gmeta.num_eras());
      }
      if (gmeta.constraint_groups() != nullptr && gmeta.num_constraint_groups() > 0) {
        dataset_->mutable_metadata()->SetConstraintGroupPreservingGlobalIds(
            gmeta.constraint_groups() + data_start_index_, num_data_in_gpu_, gmeta.num_constraint_groups());
      }
    }
    // before tree_learner_->Init, whose GetShareStates lays out the row-wise bin
    dataset_->SetDenseRowDataFits(dense_rowdata_fits);

    objective_function_.reset(ObjectiveFunction::CreateObjectiveFunctionCUDA(config->objective, *config));
    if (fp_state == nullptr && objective_function_ != nullptr) {
      // data-parallel: the objective's statistics are reduced across ranks.
      // Feature-parallel ranks compute them on the FULL data (identically),
      // so a reduce would double-count; the objective stays single-GPU.
      objective_function_->SetNCCLInfo(nccl_communicator_, nccl_gpu_rank_, local_gpu_rank_, gpu_device_id_, train_data->num_data());
    }
    train_score_updater_.reset(new CUDAScoreUpdater(dataset_.get(), num_output_per_iteration, boosting_on_gpu));
    const size_t grad_elems = static_cast<size_t>(num_data_in_gpu_) * static_cast<size_t>(num_output_per_iteration);
    gradients_.reset(new CUDAVector<score_t>(grad_elems));
    hessians_.reset(new CUDAVector<score_t>(grad_elems));
    num_output_per_iteration_ = num_output_per_iteration;
    local_bag_cnt_ = num_data_in_gpu_;
    last_global_bag_cnt_ = -1;
    bagging_active_ = false;
    tree_learner_.reset(new CUDASingleGPUTreeLearner(config, boosting_on_gpu));
    // all rows, not this shard's: every rank must agree on which targets have (missing) labels
    global_metadata_ = &train_data->metadata();
    tree_learner_->SetLabelMetadata(global_metadata_);

    if (fp_state == nullptr) {
      tree_learner_->SetNCCLInfo(nccl_communicator_, nccl_gpu_rank_, local_gpu_rank_, gpu_device_id_, train_data->num_data());
      tree_learner_->SetGlobalDataStartIndex(data_start_index_);
      tree_learner_->SetGlobalNumEras(train_data->metadata().num_eras());
    } else {
      // no communicator: the learner runs the ordinary single-GPU flow on
      // its feature stripe on this rank's own GPU and merges winners host-side per level
      tree_learner_->SetFeatureParallel(local_gpu_rank_, fp_state->num_ranks(), fp_state, gpu_device_id_);
      tree_learner_->SetGlobalNumEras(train_data->metadata().num_eras());
    }

    if (objective_function_ != nullptr) {
      if (fp_state == nullptr) {
        if (auto* fair_obj = dynamic_cast<CUDAFairGBMLoss*>(objective_function_.get())) {
          fair_obj->InitGlobalGroups(train_data->metadata(), train_data->num_data(),
                                     dataset_->metadata(), data_start_index_, num_data_in_gpu_);
        } else if (auto* era_obj = dynamic_cast<CUDAEraObjective*>(objective_function_.get())) {
          era_obj->InitGlobalEras(train_data->metadata(), train_data->num_data(),
                                  dataset_->metadata(), data_start_index_, num_data_in_gpu_);
        } else {
          objective_function_->Init(dataset_->metadata(), dataset_->num_data());
          if (auto* cox_obj = dynamic_cast<CUDASurvivalCoxLoss*>(objective_function_.get())) {
            cox_obj->InitGlobalTimeGrid(train_data->metadata(), train_data->num_data(),
                                        data_start_index_, num_data_in_gpu_);
          }
          // Synchronize full-dataset is_unbalance weights globally across data-parallel shards so
          // initial weights match set_row_mult(None) and single-GPU training.
          objective_function_->UpdateRowMult(nullptr, nullptr);
        }
      } else {
        objective_function_->Init(dataset_->metadata(), dataset_->num_data());
      }
    }
    tree_learner_->Init(dataset_.get(), is_constant_hessian);
    if (forced_splits_json != nullptr && !forced_splits_json->is_null()) {
      tree_learner_->SetForcedSplit(forced_splits_json);
    }
    if (allowed_raw_mask != nullptr && !allowed_raw_mask->empty()) {
      tree_learner_->SetAllowedFeatures(*allowed_raw_mask);
    }
  }

  data_size_t DrawPhiloxBag(const double bagging_fraction, const int iter, const int seed,
                            const bool feature_parallel) {
    if (cuda_bag_indices_.Size() < static_cast<size_t>(num_data_in_gpu_)) {
      cuda_bag_indices_.Resize(static_cast<size_t>(num_data_in_gpu_));
    }
    if (cuda_bag_pinned_cnt_ == nullptr) {
      AllocatePinnedMappedHost(reinterpret_cast<void**>(&cuda_bag_pinned_cnt_),
                               sizeof(data_size_t), __FILE__, __LINE__);
      cuda_bag_mapped_cnt_device_ =
          static_cast<data_size_t*>(MappedHostDevicePointer(cuda_bag_pinned_cnt_));
    }
    const data_size_t row_offset = feature_parallel ? 0 : data_start_index_;
    local_bag_cnt_ = CUDABaggingSample(num_data_in_gpu_, bagging_fraction, iter, seed,
                                       &cuda_bag_scratch_, &cuda_bag_block_buffer_,
                                       cuda_bag_indices_.RawData(),
                                       cuda_bag_pinned_cnt_, cuda_bag_mapped_cnt_device_,
                                       row_offset);
    bagging_active_ = true;
    tree_learner_->SetBaggingData(nullptr, cuda_bag_indices_.RawData(), local_bag_cnt_);
    return local_bag_cnt_;
  }

  data_size_t DrawMVSBag(const double bagging_fraction, const double mvs_reg, const int iter, const int seed,
                         const data_size_t global_num_data, const bool feature_parallel,
                         const bool deterministic = false) {
    if (cuda_bag_indices_.Size() < static_cast<size_t>(num_data_in_gpu_)) {
      cuda_bag_indices_.Resize(static_cast<size_t>(num_data_in_gpu_));
    }
    if (cuda_bag_pinned_cnt_ == nullptr) {
      AllocatePinnedMappedHost(reinterpret_cast<void**>(&cuda_bag_pinned_cnt_),
                               sizeof(data_size_t), __FILE__, __LINE__);
      cuda_bag_mapped_cnt_device_ =
          static_cast<data_size_t*>(MappedHostDevicePointer(cuda_bag_pinned_cnt_));
    }
    const data_size_t row_offset = feature_parallel ? 0 : data_start_index_;
    local_bag_cnt_ = CUDAMVSSample(
        num_data_in_gpu_, num_output_per_iteration_, bagging_fraction, mvs_reg, iter, seed,
        gradients_->RawData(), hessians_->RawData(),
        &cuda_bag_scratch_, &cuda_bag_block_buffer_,
        &cuda_mvs_stats_, &cuda_mvs_hist_cnt_, &cuda_mvs_hist_sum_,
        cuda_bag_indices_.RawData(), cuda_bag_pinned_cnt_, cuda_bag_mapped_cnt_device_,
#ifdef USE_NCCL
        global_num_data, row_offset, feature_parallel ? nullptr : nccl_communicator_,
#else
        global_num_data, row_offset,
#endif
        deterministic, &cuda_mvs_hist_exact_sum_);
    bagging_active_ = true;
    tree_learner_->SetBaggingData(nullptr, cuda_bag_indices_.RawData(), local_bag_cnt_);
    return local_bag_cnt_;
  }

  data_size_t DrawGOSSBag(const double top_rate, const double other_rate, const int iter, const int seed,
                          const data_size_t global_num_data, const bool feature_parallel) {
    if (cuda_bag_indices_.Size() < static_cast<size_t>(num_data_in_gpu_)) {
      cuda_bag_indices_.Resize(static_cast<size_t>(num_data_in_gpu_));
    }
    if (cuda_bag_pinned_cnt_ == nullptr) {
      AllocatePinnedMappedHost(reinterpret_cast<void**>(&cuda_bag_pinned_cnt_),
                               sizeof(data_size_t), __FILE__, __LINE__);
      cuda_bag_mapped_cnt_device_ =
          static_cast<data_size_t*>(MappedHostDevicePointer(cuda_bag_pinned_cnt_));
    }
    const data_size_t row_offset = feature_parallel ? 0 : data_start_index_;
    local_bag_cnt_ = CUDAGOSSSample(
        num_data_in_gpu_, num_output_per_iteration_, top_rate, other_rate, iter, seed,
        gradients_->RawData(), hessians_->RawData(),
        &cuda_goss_keys_, &cuda_goss_hist_, &cuda_goss_meta_,
        &cuda_bag_scratch_, &cuda_bag_block_buffer_,
        cuda_bag_indices_.RawData(), cuda_bag_pinned_cnt_, cuda_bag_mapped_cnt_device_,
#ifdef USE_NCCL
        global_num_data, row_offset, feature_parallel ? nullptr : nccl_communicator_);
#else
        global_num_data, row_offset);
#endif
    bagging_active_ = true;
    tree_learner_->SetBaggingData(nullptr, cuda_bag_indices_.RawData(), local_bag_cnt_);
    return local_bag_cnt_;
  }

  void SetHostBag(const std::vector<data_size_t>& local_indices, const data_size_t local_cnt) {
    CHECK_EQ(static_cast<data_size_t>(local_indices.size()), num_data_in_gpu_);
    if (cuda_bag_indices_.Size() < static_cast<size_t>(num_data_in_gpu_)) {
      cuda_bag_indices_.Resize(static_cast<size_t>(num_data_in_gpu_));
    }
    if (num_data_in_gpu_ > 0) {
      CopyFromHostToCUDADevice<data_size_t>(cuda_bag_indices_.RawData(), local_indices.data(),
                                            static_cast<size_t>(num_data_in_gpu_), __FILE__, __LINE__);
    }
    local_bag_cnt_ = local_cnt;
    bagging_active_ = true;
    tree_learner_->SetBaggingData(nullptr, cuda_bag_indices_.RawData(), local_bag_cnt_);
  }

  void ClearBagging() {
    if (bagging_active_) {
      bagging_active_ = false;
      local_bag_cnt_ = num_data_in_gpu_;
      last_global_bag_cnt_ = -1;
      tree_learner_->SetBaggingData(nullptr, nullptr, num_data_in_gpu_);
      tree_learner_->SetNCCLGlobalBagCount(-1);
      for (auto& vl : view_tree_learners_) {
        if (vl != nullptr) {
          vl->SetBaggingData(nullptr, nullptr, num_data_in_gpu_);
          vl->SetNCCLGlobalBagCount(-1);
        }
      }
    }
  }

  void SetGlobalBagCount(const data_size_t global_bag_cnt) {
    last_global_bag_cnt_ = global_bag_cnt;
    tree_learner_->SetNCCLGlobalBagCount(global_bag_cnt);
  }

  void SyncBaggingToActiveLearner() {
    if (tree_learner_ == nullptr) return;
    if (bagging_active_) {
      tree_learner_->SetBaggingData(nullptr, cuda_bag_indices_.RawData(), local_bag_cnt_);
      tree_learner_->SetNCCLGlobalBagCount(last_global_bag_cnt_);
    } else {
      tree_learner_->SetBaggingData(nullptr, nullptr, num_data_in_gpu_);
      tree_learner_->SetNCCLGlobalBagCount(-1);
    }
  }

  static std::unique_ptr<Config> MakeSaltedViewConfig(const Config& base, const size_t view_idx) {
    auto cfg = std::unique_ptr<Config>(new Config(base));
    if (view_idx > 0) {
      const uint32_t salt = static_cast<uint32_t>(view_idx) * 2654435761u;
      cfg->feature_fraction_seed = static_cast<int>(static_cast<uint32_t>(cfg->feature_fraction_seed) + salt);
      cfg->extra_seed = static_cast<int>(static_cast<uint32_t>(cfg->extra_seed) + salt);
      if (!base.honest_fixed_separation) {
        cfg->honest_seed = static_cast<int>(static_cast<uint32_t>(cfg->honest_seed) + salt);
      }
      cfg->sparse_oblique_seed = static_cast<int>(static_cast<uint32_t>(cfg->sparse_oblique_seed) + salt);
    }
    return cfg;
  }

  void ClearFeatureViews() {
    DeactivateFeatureView();
    SyncBaggingToActiveLearner();
    view_tree_learners_.clear();
    view_configs_.clear();
    view_datasets_.clear();
  }

  void SetFeatureViews(const std::vector<const Dataset*>& views,
                       const Dataset* base_train_data,
                       const Config& base_config,
                       const Json* forced_splits_json,
                       const std::vector<uint8_t>& allowed_raw_mask) {
    DeactivateFeatureView();
    if (views.empty()) {
      SyncBaggingToActiveLearner();
      view_tree_learners_.clear();
      view_configs_.clear();
      view_datasets_.clear();
      return;
    }
    std::vector<data_size_t> used_indices(num_data_in_gpu_);
    for (data_size_t i = data_start_index_; i < data_end_index_; ++i) {
      used_indices[i - data_start_index_] = i;
    }
    std::vector<std::unique_ptr<Dataset>> new_datasets;
    std::vector<std::unique_ptr<Config>> new_configs;
    std::vector<std::unique_ptr<CUDASingleGPUTreeLearner>> new_learners;
    new_datasets.reserve(views.size());
    new_configs.reserve(views.size());
    new_learners.reserve(views.size());
    for (size_t i = 0; i < views.size(); ++i) {
      const Dataset* vds = views[i];
      if (vds == base_train_data) {
        new_datasets.push_back(nullptr);
        new_configs.push_back(nullptr);
        new_learners.push_back(nullptr);
      } else {
        auto shard = std::unique_ptr<Dataset>(new Dataset(num_data_in_gpu_));
        shard->ReSize(num_data_in_gpu_);
        shard->CopyFeatureMapperFrom(vds);
        shard->CopySubrowToDevice(vds, used_indices.data(), num_data_in_gpu_, true, gpu_device_id_);
        if (fp_state_ == nullptr) {
          const Metadata& gmeta = vds->metadata();
          // a feature view without eras uses those of the training data
          const Metadata& era_meta = (gmeta.eras() != nullptr) ? gmeta : base_train_data->metadata();
          if (era_meta.eras() != nullptr && era_meta.num_eras() > 0) {
            shard->mutable_metadata()->SetEraPreservingGlobalIds(
                era_meta.eras() + data_start_index_, num_data_in_gpu_, era_meta.num_eras());
          }
          if (gmeta.constraint_groups() != nullptr && gmeta.num_constraint_groups() > 0) {
            shard->mutable_metadata()->SetConstraintGroupPreservingGlobalIds(
                gmeta.constraint_groups() + data_start_index_, num_data_in_gpu_, gmeta.num_constraint_groups());
          }
        } else if (shard->metadata().eras() == nullptr && base_train_data->metadata().eras() != nullptr) {
          shard->mutable_metadata()->SetEraPreservingGlobalIds(
              base_train_data->metadata().eras(), num_data_in_gpu_, base_train_data->metadata().num_eras());
        }
        shard->SetDenseRowDataFits(dense_rowdata_fits_);
        auto vcfg = MakeSaltedViewConfig(base_config, i);
        auto vlearner = std::unique_ptr<CUDASingleGPUTreeLearner>(
            new CUDASingleGPUTreeLearner(vcfg.get(), boosting_on_gpu_));
        vlearner->SetLabelMetadata(global_metadata_);
        if (has_row_mult_) {
          vlearner->SetQuantRareClassRowMult(host_row_mult_.data(), num_data_in_gpu_);
          vlearner->SetQuantGlobalActiveRows(global_active_rows_, global_binary_imbalanced_);
        }
        if (fp_state_ == nullptr) {
          vlearner->SetNCCLInfo(nccl_communicator_, nccl_gpu_rank_, local_gpu_rank_, gpu_device_id_, global_num_data_);
          vlearner->SetGlobalDataStartIndex(data_start_index_);
          vlearner->SetGlobalNumEras(shard->metadata().num_eras());
        } else {
          vlearner->SetFeatureParallel(local_gpu_rank_, fp_state_->num_ranks(), fp_state_, gpu_device_id_);
          vlearner->SetGlobalNumEras(shard->metadata().num_eras());
        }
        vlearner->Init(shard.get(), is_constant_hessian_);
        if (forced_splits_json != nullptr && !forced_splits_json->is_null()) {
          vlearner->SetForcedSplit(forced_splits_json);
        }
        if (!allowed_raw_mask.empty()) {
          vlearner->SetAllowedFeatures(allowed_raw_mask);
        }
        new_datasets.push_back(std::move(shard));
        new_configs.push_back(std::move(vcfg));
        new_learners.push_back(std::move(vlearner));
      }
    }
    view_tree_learners_.clear();
    view_configs_ = std::move(new_configs);
    view_datasets_ = std::move(new_datasets);
    view_tree_learners_ = std::move(new_learners);
  }

  void ActivateFeatureView(const size_t view_idx) {
    if (view_idx >= view_tree_learners_.size() || view_tree_learners_[view_idx] == nullptr) {
      SyncBaggingToActiveLearner();
      return;
    }
    CHECK(!view_swapped_);
    std::swap(dataset_, view_datasets_[view_idx]);
    std::swap(tree_learner_, view_tree_learners_[view_idx]);
    tree_learner_->SetLabelMetadata(global_metadata_);
    if (train_score_updater_ != nullptr) {
      train_score_updater_->SetData(dataset_.get());
    }
    active_view_idx_ = view_idx;
    view_swapped_ = true;
    SyncBaggingToActiveLearner();
  }

  void DeactivateFeatureView() {
    if (!view_swapped_) {
      return;
    }
    std::swap(dataset_, view_datasets_[active_view_idx_]);
    std::swap(tree_learner_, view_tree_learners_[active_view_idx_]);
    if (train_score_updater_ != nullptr) {
      train_score_updater_->SetData(dataset_.get());
    }
    view_swapped_ = false;
  }

  void SetAllowedFeatures(const std::vector<uint8_t>& allowed_raw_mask) {
    if (tree_learner_ != nullptr) {
      tree_learner_->SetAllowedFeatures(allowed_raw_mask);
    }
    for (auto& vl : view_tree_learners_) {
      if (vl != nullptr) {
        vl->SetAllowedFeatures(allowed_raw_mask);
      }
    }
  }

  void SyncCEGBUsedFeatures(const std::vector<int>& used_feats, const bool reset_existing) {
    if (tree_learner_ != nullptr) {
      tree_learner_->SyncCEGBUsedFeatures(used_feats, reset_existing);
    }
    for (auto& vl : view_tree_learners_) {
      if (vl != nullptr) {
        vl->SyncCEGBUsedFeatures(used_feats, reset_existing);
      }
    }
  }

  const Dataset* DatasetForViewIndex(const int view_idx) const {
    if (view_idx < 0 || static_cast<size_t>(view_idx) >= view_datasets_.size()) {
      return view_swapped_ ? view_datasets_[active_view_idx_].get() : dataset_.get();
    }
    if (view_swapped_ && static_cast<size_t>(view_idx) == active_view_idx_) {
      return dataset_.get();
    }
    if (view_datasets_[static_cast<size_t>(view_idx)] != nullptr) {
      return view_datasets_[static_cast<size_t>(view_idx)].get();
    }
    return view_swapped_ ? view_datasets_[active_view_idx_].get() : dataset_.get();
  }

  bool AnyViewNonquantClassicFallback() const {
    if (tree_learner_ != nullptr && tree_learner_->NonquantClassicFallback()) {
      return true;
    }
    for (const auto& vl : view_tree_learners_) {
      if (vl != nullptr && vl->NonquantClassicFallback()) {
        return true;
      }
    }
    return false;
  }

  void ForceAllViewsNonquantClassicFallback() {
    if (tree_learner_ != nullptr) {
      tree_learner_->ForceNonquantClassicFallback();
    }
    for (auto& vl : view_tree_learners_) {
      if (vl != nullptr) {
        vl->ForceNonquantClassicFallback();
      }
    }
  }

  void SetRFInitScores(const std::vector<double>& init_scores) {
    const int num_trees = static_cast<int>(init_scores.size());
    const size_t total = static_cast<size_t>(num_data_in_gpu_) * static_cast<size_t>(num_trees);
    cuda_rf_init_score_.Resize(total);
    for (int j = 0; j < num_trees; ++j) {
      LaunchFillDoubleKernel(
          cuda_rf_init_score_.RawData() + static_cast<size_t>(j) * static_cast<size_t>(num_data_in_gpu_),
          init_scores[static_cast<size_t>(j)], static_cast<size_t>(num_data_in_gpu_));
    }
    SynchronizeCUDADevice(__FILE__, __LINE__);
  }

  const double* rf_init_score(const int class_id) const {
    return cuda_rf_init_score_.RawDataReadOnly() + NCCLClassMajorOffset(class_id, num_data_in_gpu_);
  }

  const double* rf_init_score_all() const {
    return cuda_rf_init_score_.RawDataReadOnly();
  }

  void ApplyLangevinNoise(const double noise_std, const int iter, const int seed, const bool feature_parallel) {
    const label_t* cuda_w =
        (dataset_ != nullptr && dataset_->metadata().cuda_metadata() != nullptr)
            ? dataset_->metadata().cuda_metadata()->cuda_weights()
            : nullptr;
    const data_size_t row_offset = feature_parallel ? 0 : data_start_index_;
    CUDALangevinAddNoise(num_data_in_gpu_, num_output_per_iteration_, noise_std, iter, seed,
                         cuda_w, gradients_->RawData(), row_offset);
    if (objective_function_ != nullptr) {
      objective_function_->ZeroMissingLabelNoise(gradients_->RawData());
    }
  }

  void InitNesterovBuffers() {
    nesterov_g_train_.reset(new CUDAScoreUpdater(dataset_.get(), num_output_per_iteration_, true));
    nesterov_f_prev_train_.reset(new CUDAScoreUpdater(dataset_.get(), num_output_per_iteration_, true));
    nesterov_g_train_->CopyFrom(*train_score_updater_);
    nesterov_f_prev_train_->CopyFrom(*train_score_updater_);
  }

  void ResetNesterovBuffers() {
    nesterov_g_train_.reset();
    nesterov_f_prev_train_.reset();
    nesterov_raw_grad_.Clear();
  }

  void SnapshotNesterovRawGrad() {
    const size_t n = gradients_->Size();
    if (nesterov_raw_grad_.Size() < n) {
      nesterov_raw_grad_.Resize(n);
    }
    if (n > 0) {
      CopyFromCUDADeviceToCUDADevice<score_t>(nesterov_raw_grad_.RawData(), gradients_->RawDataReadOnly(),
                                              n, __FILE__, __LINE__);
    }
  }

  CUDAScoreUpdater* nesterov_g_train() { return nesterov_g_train_.get(); }
  CUDAScoreUpdater* nesterov_f_prev_train() { return nesterov_f_prev_train_.get(); }
  const score_t* nesterov_raw_grad() const { return nesterov_raw_grad_.RawDataReadOnly(); }

  data_size_t SetRowMult(const uint8_t* local_row_mult, const data_size_t global_active_rows = -1,
                         const int8_t global_binary_imbalanced = -1) {
    if (local_row_mult == nullptr) {
      has_row_mult_ = false;
      row_mult_has_gt1_ = false;
      row_mult_first_active_ = 0;
      base_row_mult_first_active_ = 0;
      base_row_mult_active_ = 0;
      global_active_rows_ = -1;
      global_binary_imbalanced_ = -1;
      host_row_mult_.clear();
      host_row_mult_eff_.clear();
      cuda_row_mult_.Clear();
      cuda_row_mult_eff_.Clear();
      if (objective_function_ != nullptr) {
        objective_function_->InvalidateConstHessCache();
        objective_function_->UpdateRowMult(nullptr, nullptr);
      }
      PropagateQuantRowMultToLearners(nullptr, 0, -1, -1);
      return num_data_in_gpu_;
    }
    has_row_mult_ = true;
    row_mult_has_gt1_ = false;
    row_mult_first_active_ = 0;
    global_active_rows_ = global_active_rows;
    global_binary_imbalanced_ = global_binary_imbalanced;
    host_row_mult_.assign(local_row_mult, local_row_mult + num_data_in_gpu_);
    host_row_mult_eff_.clear();
    data_size_t active = 0;
    bool found_first = false;
    for (data_size_t i = 0; i < num_data_in_gpu_; ++i) {
      if (local_row_mult[i] > 0) {
        if (!found_first) {
          row_mult_first_active_ = i;
          found_first = true;
        }
        if (local_row_mult[i] > 1) {
          row_mult_has_gt1_ = true;
        }
        ++active;
      }
    }
    base_row_mult_first_active_ = row_mult_first_active_;
    base_row_mult_active_ = active;
    cuda_row_mult_.Resize(static_cast<size_t>(num_data_in_gpu_));
    if (num_data_in_gpu_ > 0) {
      CopyFromHostToCUDADevice<uint8_t>(cuda_row_mult_.RawData(), local_row_mult,
                                        static_cast<size_t>(num_data_in_gpu_), __FILE__, __LINE__);
    }
    if (objective_function_ != nullptr) {
      objective_function_->InvalidateConstHessCache();
      objective_function_->UpdateRowMult(host_row_mult_.data(), cuda_row_mult_.RawDataReadOnly());
    }
    PropagateQuantRowMultToLearners(host_row_mult_.data(), num_data_in_gpu_,
                                    global_active_rows_, global_binary_imbalanced_);
    return active;
  }

  void PropagateQuantRowMultToLearners(const uint8_t* host_rm, const data_size_t len,
                                       const data_size_t global_active_rows,
                                       const int8_t global_binary_imbalanced) {
    if (tree_learner_ != nullptr) {
      tree_learner_->SetQuantGlobalActiveRows(global_active_rows, global_binary_imbalanced);
      tree_learner_->SetQuantRareClassRowMult(host_rm, len);
    }
    for (auto& vl : view_tree_learners_) {
      if (vl != nullptr) {
        vl->SetQuantGlobalActiveRows(global_active_rows, global_binary_imbalanced);
        vl->SetQuantRareClassRowMult(host_rm, len);
      }
    }
  }

  void SyncObjectiveRowMultForRefit(const bool use_full_dataset) {
    if (objective_function_ == nullptr) {
      return;
    }
    if (use_full_dataset || !has_row_mult_) {
      objective_function_->UpdateRowMult(nullptr, nullptr);
    } else {
      objective_function_->UpdateRowMult(host_row_mult_.data(), cuda_row_mult_.RawDataReadOnly());
    }
  }

  void SetEffectiveRowMult(const std::vector<uint8_t>& eff_mult, const data_size_t first_active) {
    row_mult_first_active_ = first_active;
    host_row_mult_eff_ = eff_mult;
    cuda_row_mult_eff_.Resize(static_cast<size_t>(num_data_in_gpu_));
    if (num_data_in_gpu_ > 0) {
      CopyFromHostToCUDADevice<uint8_t>(cuda_row_mult_eff_.RawData(), eff_mult.data(),
                                        static_cast<size_t>(num_data_in_gpu_), __FILE__, __LINE__);
    }
  }

  const uint8_t* host_row_mult() const {
    if (!has_row_mult_ || host_row_mult_.empty()) {
      return nullptr;
    }
    return host_row_mult_.data();
  }

  const uint8_t* host_effective_row_mult() const {
    if (!has_row_mult_) {
      return nullptr;
    }
    return !host_row_mult_eff_.empty() ? host_row_mult_eff_.data()
                                       : (!host_row_mult_.empty() ? host_row_mult_.data() : nullptr);
  }

  const Dataset* dataset() const { return dataset_.get(); }
  const Dataset* base_dataset() const {
    return (view_swapped_ && active_view_idx_ < view_datasets_.size() &&
            view_datasets_[active_view_idx_] != nullptr)
               ? view_datasets_[active_view_idx_].get()
               : dataset_.get();
  }
  bool hessian_modified_in_place() const { return hessian_modified_in_place_; }

  // current_bag: see GBDT::ApplyRowMultToGradients
  void ApplyRowMultToGradients(bool current_bag = true) {
    if (!has_row_mult_) {
      return;
    }
    if ((current_bag ? local_bag_cnt_ : base_row_mult_active_) <= 0) {
      // Zero excluded rank's gradients/hessians so cross-rank quantization max(|g|)/max(|h|)
      // AllReduce is unaffected by excluded rows on an empty shard.
      const size_t total = static_cast<size_t>(num_data_in_gpu_) * static_cast<size_t>(num_output_per_iteration_);
      if (total > 0) {
        SetCUDAMemory<score_t>(gradients_->RawData(), 0, total, __FILE__, __LINE__);
        SetCUDAMemory<score_t>(hessians_->RawData(), 0, total, __FILE__, __LINE__);
      }
      return;
    }
    const uint8_t* mult_ptr =
        (current_bag && cuda_row_mult_eff_.Size() == static_cast<size_t>(num_data_in_gpu_))
            ? cuda_row_mult_eff_.RawDataReadOnly()
            : cuda_row_mult_.RawDataReadOnly();
    CUDAApplyRowMultToGradHess(mult_ptr, num_data_in_gpu_,
                               current_bag ? row_mult_first_active_ : base_row_mult_first_active_,
                               num_output_per_iteration_, gradients_->RawData(), hessians_->RawData(),
                               &cuda_row_mult_fill_scratch_);
  }

  bool has_row_mult() const { return has_row_mult_; }
  bool row_mult_has_gt1() const { return row_mult_has_gt1_; }
  const uint8_t* cuda_row_mult() const { return cuda_row_mult_.RawDataReadOnly(); }
  const uint8_t* cuda_effective_row_mult() const {
    if (!has_row_mult_) {
      return nullptr;
    }
    return (cuda_row_mult_eff_.Size() == static_cast<size_t>(num_data_in_gpu_))
               ? cuda_row_mult_eff_.RawDataReadOnly()
               : cuda_row_mult_.RawDataReadOnly();
  }

  static void RestoreOriginalColumnViewForDataset(const Dataset* ds) {
    if (ds != nullptr && ds->has_cuda_column_data()) {
      CUDAColumnData* columns = const_cast<CUDAColumnData*>(ds->cuda_column_data());
      if (columns->packed_column_view_active() && columns->has_original_column_view()) {
        columns->RestoreOriginalColumnView();
      }
    }
  }

  void RestoreOriginalColumnView() const {
    RestoreOriginalColumnViewForDataset(dataset_.get());
  }

  bool bagging_active() const { return bagging_active_; }
  data_size_t local_bag_cnt() const { return local_bag_cnt_; }
  data_size_t num_oob() const { return bagging_active_ ? (num_data_in_gpu_ - local_bag_cnt_) : 0; }
  const data_size_t* cuda_oob_indices() const {
    return cuda_bag_indices_.RawDataReadOnly() + local_bag_cnt_;
  }
  data_size_t data_end_index() const { return data_end_index_; }
  int local_gpu_rank() const { return local_gpu_rank_; }
  int gpu_device_id() const { return gpu_device_id_; }

  void PushRankModelTree(std::unique_ptr<Tree> tree) { rank_models_.push_back(std::move(tree)); }
  void PopRankModelTree() {
    if (!rank_models_.empty()) {
      rank_models_.pop_back();
    }
  }
  void ResetRankModelsFromMaster(const std::vector<std::unique_ptr<Tree>>& master_models, const size_t start_idx) {
    rank_models_.clear();
    if (start_idx < master_models.size()) {
      rank_models_.reserve(master_models.size() - start_idx);
      for (size_t i = start_idx; i < master_models.size(); ++i) {
        rank_models_.push_back(std::unique_ptr<Tree>(new Tree(*(master_models[i].get()))));
      }
    }
  }
  Tree* rank_model(const size_t idx) { return rank_models_[idx].get(); }
  size_t num_rank_models() const { return rank_models_.size(); }

  /*! \brief Refresh this shard from the training data. True if labels or weights changed: reset the objective then. */
  bool SyncShardMetadata(const Dataset* global_train_data, const bool feature_parallel) {
    if (global_train_data == nullptr || dataset_ == nullptr) {
      return false;
    }
    const Metadata& gmeta = global_train_data->metadata();
    const data_size_t start = feature_parallel ? 0 : data_start_index_;
    const data_size_t n_loc = num_data_in_gpu_;
    if (gmeta.eras() != nullptr && gmeta.num_eras() > 0) {
      dataset_->mutable_metadata()->SetEraPreservingGlobalIds(gmeta.eras() + start, n_loc, gmeta.num_eras());
    } else if (dataset_->metadata().eras() != nullptr) {
      dataset_->mutable_metadata()->SetEra(nullptr, 0);
    }
    if (gmeta.constraint_groups() != nullptr && gmeta.num_constraint_groups() > 0) {
      dataset_->mutable_metadata()->SetConstraintGroupPreservingGlobalIds(
          gmeta.constraint_groups() + start, n_loc, gmeta.num_constraint_groups());
    } else if (dataset_->metadata().constraint_groups() != nullptr) {
      dataset_->mutable_metadata()->SetConstraintGroup(nullptr, 0);
    }
    const label_t* old_weights = dataset_->metadata().weights();
    const bool weights_changed =
        (gmeta.weights() == nullptr) != (old_weights == nullptr) ||
        (old_weights != nullptr && !std::equal(old_weights, old_weights + n_loc, gmeta.weights() + start));
    if (gmeta.weights() != nullptr) {
      dataset_->mutable_metadata()->SetWeights(gmeta.weights() + start, n_loc);
    } else if (dataset_->metadata().weights() != nullptr) {
      dataset_->mutable_metadata()->SetWeights(nullptr, 0);
    }
    if (tree_learner_ != nullptr) {
      tree_learner_->SetGlobalNumEras(gmeta.num_eras());
      global_metadata_ = &gmeta;
      tree_learner_->SetLabelMetadata(global_metadata_);
    }
    return dataset_->mutable_metadata()->SyncLabels(gmeta, start) || weights_changed;
  }

  void ResetTrainScoreToInitScore() {
    if (train_score_updater_ == nullptr) {
      return;
    }
    auto* cuda_updater = dynamic_cast<CUDAScoreUpdater*>(train_score_updater_.get());
    CHECK_NOTNULL(cuda_updater);
    const size_t total = static_cast<size_t>(num_data_in_gpu_) * static_cast<size_t>(num_output_per_iteration_);
    const double* init_s = dataset_->metadata().init_score();
    if (init_s != nullptr && static_cast<size_t>(dataset_->metadata().num_init_score()) == total) {
      CopyFromHostToCUDADevice<double>(cuda_updater->mutable_cuda_score(), init_s, total, __FILE__, __LINE__);
    } else if (total > 0) {
      SetCUDAMemory<double>(cuda_updater->mutable_cuda_score(), 0, total, __FILE__, __LINE__);
    }
  }

  void ZeroTrainScore() {
    if (train_score_updater_ == nullptr) {
      return;
    }
    train_score_updater_->ZeroScores();
  }

  void ResetObjective(const Config* config, const Dataset* global_train_data, const bool feature_parallel,
                      const bool sync_nccl_weights = true) {
    if (config->objective == std::string("none") || config->objective == std::string("custom")) {
      objective_function_.reset(nullptr);
      return;
    }
    std::unique_ptr<ObjectiveFunction> prev_obj = std::move(objective_function_);
    objective_function_.reset(ObjectiveFunction::CreateObjectiveFunctionCUDA(config->objective, *config));
    if (objective_function_ != nullptr) {
      if (!feature_parallel) {
        objective_function_->SetNCCLInfo(nccl_communicator_, nccl_gpu_rank_, local_gpu_rank_, gpu_device_id_,
                                         global_train_data->num_data());
        if (auto* fair_obj = dynamic_cast<CUDAFairGBMLoss*>(objective_function_.get())) {
          fair_obj->InitGlobalGroups(global_train_data->metadata(), global_train_data->num_data(),
                                     dataset_->metadata(), data_start_index_, num_data_in_gpu_);
        } else if (auto* era_obj = dynamic_cast<CUDAEraObjective*>(objective_function_.get())) {
          era_obj->InitGlobalEras(global_train_data->metadata(), global_train_data->num_data(),
                                  dataset_->metadata(), data_start_index_, num_data_in_gpu_);
        } else {
          objective_function_->Init(dataset_->metadata(), dataset_->num_data());
          if (auto* cox_obj = dynamic_cast<CUDASurvivalCoxLoss*>(objective_function_.get())) {
            cox_obj->InitGlobalTimeGrid(global_train_data->metadata(), global_train_data->num_data(),
                                        data_start_index_, num_data_in_gpu_);
          }
        }
      } else {
        objective_function_->Init(dataset_->metadata(), dataset_->num_data());
      }
      if (prev_obj != nullptr) {
        objective_function_->TransferStateFrom(prev_obj.get());
      }
      if (sync_nccl_weights) {
        if (has_row_mult_) {
          objective_function_->UpdateRowMult(host_row_mult_.data(), cuda_row_mult_.RawDataReadOnly());
        } else if (!feature_parallel) {
          objective_function_->UpdateRowMult(nullptr, nullptr);
        }
      }
    }
  }

  void SetFeatureNeutralizerFromGlobal(const FeatureNeutralizer* global_fn, const bool feature_parallel) {
    if (global_fn == nullptr || !global_fn->active()) {
      feature_neutralizer_.reset(nullptr);
      return;
    }
    feature_neutralizer_.reset(new FeatureNeutralizer());
    feature_neutralizer_->InitShardFromGlobal(
        *global_fn, dataset_.get(), data_start_index_,
#ifdef USE_NCCL
        num_data_in_gpu_, feature_parallel ? nullptr : nccl_communicator_);
#else
        num_data_in_gpu_);
#endif  // USE_NCCL
  }

  bool is_feature_neutral_active() const {
    return feature_neutralizer_ != nullptr && feature_neutralizer_->active();
  }

  void SetFeatureNeutralizerLambda(const double lambda, const double learning_rate) {
    if (feature_neutralizer_ != nullptr) {
      feature_neutralizer_->SetLambda(lambda, learning_rate);
    }
  }

  void ApplyFeatureNeutralizer(const double* scores) {
    if (feature_neutralizer_ != nullptr && feature_neutralizer_->active()) {
      feature_neutralizer_->ApplyCUDA(scores, gradients_->RawData(), hessians_->RawData());
      if (objective_function_ != nullptr) {
        objective_function_->InvalidateConstHessCache();
      }
    }
  }

  void UploadHostScoresSlice(const double* full_host_scores, const data_size_t global_num_data) {
    if (train_score_updater_ == nullptr || full_host_scores == nullptr) {
      return;
    }
    auto* cuda_updater = dynamic_cast<CUDAScoreUpdater*>(train_score_updater_.get());
    CHECK_NOTNULL(cuda_updater);
    double* dst = cuda_updater->mutable_cuda_score();
    for (int c = 0; c < num_output_per_iteration_; ++c) {
      const double* src = full_host_scores + NCCLClassMajorOffset(c, global_num_data, data_start_index_);
      if (num_data_in_gpu_ > 0) {
        CopyFromHostToCUDADevice<double>(
            dst + NCCLClassMajorOffset(c, num_data_in_gpu_), src,
            static_cast<size_t>(num_data_in_gpu_), __FILE__, __LINE__);
      }
    }
  }

  void ResetConfig(const Config* config, const Config* rollback_config = nullptr) {
    const bool prev_hess_mod = hessian_modified_in_place_;
    std::vector<std::unique_ptr<Config>> new_view_configs(view_tree_learners_.size());
    for (size_t i = 0; i < view_tree_learners_.size(); ++i) {
      if (view_tree_learners_[i] != nullptr) {
        new_view_configs[i] = MakeSaltedViewConfig(*config, i);
      }
    }
    try {
      hessian_modified_in_place_ =
          (config->data_sample_strategy == std::string("mvs") ||
           config->data_sample_strategy == std::string("goss"));
      if (tree_learner_ != nullptr) {
        tree_learner_->ResetConfig(config);
      }
      for (size_t i = 0; i < view_tree_learners_.size(); ++i) {
        if (view_tree_learners_[i] != nullptr) {
          view_tree_learners_[i]->ResetConfig(new_view_configs[i].get());
        }
      }
    } catch (...) {
      hessian_modified_in_place_ = prev_hess_mod;
      if (rollback_config != nullptr) {
        if (tree_learner_ != nullptr) {
          tree_learner_->ResetConfig(rollback_config);
        }
        for (size_t i = 0; i < view_tree_learners_.size(); ++i) {
          if (view_tree_learners_[i] != nullptr) {
            const Config* old_vcfg =
                (i < view_configs_.size() && view_configs_[i] != nullptr)
                    ? view_configs_[i].get()
                    : rollback_config;
            view_tree_learners_[i]->ResetConfig(old_vcfg);
          }
        }
      }
      throw;
    }
    for (size_t i = 0; i < view_tree_learners_.size(); ++i) {
      if (new_view_configs[i] != nullptr) {
        view_configs_[i] = std::move(new_view_configs[i]);
      }
    }
  }

  /*! \brief The gradient buffers get new values: caches found by their address are stale */
  void InvalidateGradientCaches() {
    if (tree_learner_ != nullptr) {
      tree_learner_->InvalidateGradientCaches();
    }
    for (auto& view_learner : view_tree_learners_) {
      if (view_learner != nullptr) {
        view_learner->InvalidateGradientCaches();
      }
    }
  }

  void ResetIsConstantHessian(const bool is_constant_hessian) {
    is_constant_hessian_ = is_constant_hessian;
    if (tree_learner_ != nullptr) {
      tree_learner_->ResetIsConstantHessian(is_constant_hessian);
    }
    for (auto& vl : view_tree_learners_) {
      if (vl != nullptr) {
        vl->ResetIsConstantHessian(is_constant_hessian);
      }
    }
  }

  void InvalidateConstHessCache() {
    if (objective_function_ != nullptr) {
      objective_function_->InvalidateConstHessCache();
    }
  }

  void SetTrainableTargets(const std::vector<bool>& trainable_targets) { trainable_targets_ = trainable_targets; }

  const std::vector<bool>& trainable_targets() const { return trainable_targets_; }

  ObjectiveFunction* objective_function() { return objective_function_.get(); }

  ScoreUpdater* train_score_updater() { return train_score_updater_.get(); }

  score_t* gradients() { return gradients_->RawData(); }

  score_t* hessians() { return hessians_->RawData(); }

  data_size_t num_data_in_gpu() const { return num_data_in_gpu_; }

  CUDASingleGPUTreeLearner* tree_learner() { return tree_learner_.get(); }

  const Config* ActiveTreeConfig(const Config* fallback) const {
    if (view_swapped_ && active_view_idx_ < view_configs_.size() && view_configs_[active_view_idx_] != nullptr) {
      return view_configs_[active_view_idx_].get();
    }
    return fallback;
  }

  void SetTree(Tree* tree) {
    new_tree_.reset(tree);
  }

  data_size_t data_start_index() const { return data_start_index_; }

  Tree* new_tree() { return new_tree_.get(); }

  Tree* release_new_tree() { return new_tree_.release(); }

  void clear_new_tree() { new_tree_.reset(nullptr); }

 private:
  std::unique_ptr<ObjectiveFunction> objective_function_;
  std::unique_ptr<ScoreUpdater> train_score_updater_;
  std::unique_ptr<CUDAScoreUpdater> nesterov_g_train_;
  std::unique_ptr<CUDAScoreUpdater> nesterov_f_prev_train_;
  CUDAVector<score_t> nesterov_raw_grad_;
  CUDAVector<double> cuda_rf_init_score_;
  std::unique_ptr<CUDAVector<score_t>> gradients_;
  std::unique_ptr<CUDAVector<score_t>> hessians_;
  CUDAVector<uint8_t> cuda_row_mult_;
  CUDAVector<uint8_t> cuda_row_mult_eff_;
  CUDAVector<score_t> cuda_row_mult_fill_scratch_;
  std::vector<uint8_t> host_row_mult_;
  std::vector<uint8_t> host_row_mult_eff_;
  data_size_t global_active_rows_ = -1;
  int8_t global_binary_imbalanced_ = -1;
  bool has_row_mult_ = false;
  bool row_mult_has_gt1_ = false;
  bool hessian_modified_in_place_ = false;
  data_size_t row_mult_first_active_ = 0;
  data_size_t base_row_mult_first_active_ = 0;
  data_size_t base_row_mult_active_ = 0;
  int num_output_per_iteration_ = 1;
  /*! \brief Metadata of the whole training data, of which this shard holds some rows */
  const Metadata* global_metadata_ = nullptr;
  /*! \brief TreeLearner::SetTrainableTargets, from the objective over all rows */
  std::vector<bool> trainable_targets_;
  bool dense_rowdata_fits_ = false;
  bool boosting_on_gpu_ = true;
  bool is_constant_hessian_ = false;
  FeatureParallelMergeState* fp_state_ = nullptr;
  data_size_t global_num_data_ = 0;
  data_size_t last_global_bag_cnt_ = -1;
  std::unique_ptr<Dataset> dataset_;
  std::unique_ptr<CUDASingleGPUTreeLearner> tree_learner_;
  std::vector<std::unique_ptr<Dataset>> view_datasets_;
  std::vector<std::unique_ptr<Config>> view_configs_;
  std::vector<std::unique_ptr<CUDASingleGPUTreeLearner>> view_tree_learners_;
  size_t active_view_idx_ = 0;
  bool view_swapped_ = false;
  std::unique_ptr<FeatureNeutralizer> feature_neutralizer_;
  std::unique_ptr<Tree> new_tree_;
  std::vector<std::unique_ptr<Tree>> rank_models_;

  CUDAVector<data_size_t> cuda_bag_indices_;
  CUDAVector<data_size_t> cuda_bag_scratch_;
  CUDAVector<data_size_t> cuda_bag_block_buffer_;
  CUDAVector<double> cuda_mvs_stats_;
  CUDAVector<uint32_t> cuda_mvs_hist_cnt_;
  CUDAVector<double> cuda_mvs_hist_sum_;
  CUDAVector<ExactSumDigit> cuda_mvs_hist_exact_sum_;
  CUDAVector<uint32_t> cuda_goss_keys_;
  CUDAVector<uint32_t> cuda_goss_hist_;
  CUDAVector<uint32_t> cuda_goss_meta_;
  data_size_t* cuda_bag_pinned_cnt_ = nullptr;
  data_size_t* cuda_bag_mapped_cnt_device_ = nullptr;
  data_size_t local_bag_cnt_ = 0;
  bool bagging_active_ = false;

  data_size_t data_start_index_;
  data_size_t data_end_index_;
  data_size_t num_data_in_gpu_;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_BOOSTING_CUDA_NCCL_GBDT_COMPONENT_HPP_
