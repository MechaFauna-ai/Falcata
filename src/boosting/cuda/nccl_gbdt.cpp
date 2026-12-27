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
#include <cmath>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <Falcata/cuda/cuda_device_sm.hpp>
#include <Falcata/utils/row_mult.hpp>

#include "../dart.hpp"
#include "../rf.hpp"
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

  // Resolve process-global CUDA plan, FP32 flags, and quantized saturation floor ONCE on the
  // caller thread before dispatching concurrent per-GPU rank workers (no cross-thread races).
  FalcataPlan::ResolveFromConfig(*gbdt_config);
  {
    const bool fp32 = (gbdt_config->ResolvedCudaPrecision() == CudaPrecision::kFP32);
    FalcataFP32HistRequestedFlag() = fp32;
    FalcataFP32GainEnabledFlag() = fp32;
    if (gbdt_config->use_quantized_grad) {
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
  }

  const bool component_boosting_on_gpu = (this->objective_function_ == nullptr) ? true : this->boosting_on_gpu_;
  const Json* forced_splits_ptr = this->forced_splits_json_.is_null() ? nullptr : &this->forced_splits_json_;
  nccl_topology_->InitPerDevice<NCCLGBDTComponent>(&nccl_gbdt_components_);
  // Dispatch Init on the dedicated 1-thread-per-GPU worker pool (not OpenMP
  // RunPerDevice) so rank-local NCCL collectives such as SyncHistFP32 cannot
  // deadlock if OpenMP supplies fewer threads than num_gpu.
  nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(&nccl_gbdt_components_, [this, gbdt_config, train_data,
                                                                                dense_rowdata_fits,
                                                                                component_boosting_on_gpu,
                                                                                forced_splits_ptr,
                                                                                use_query_aligned,
                                                                                &query_rank_ranges]
    (NCCLGBDTComponent* nccl_gbdt_component) {
      const NCCLRowRange* explicit_range =
          use_query_aligned ? &query_rank_ranges[static_cast<size_t>(nccl_gbdt_component->local_gpu_rank())] : nullptr;
      nccl_gbdt_component->Init(
          gbdt_config, train_data, this->num_tree_per_iteration_, component_boosting_on_gpu, this->is_constant_hessian_,
          dense_rowdata_fits, nccl_topology_->num_gpu(), this->fp_merge_state_.get(), forced_splits_ptr,
          explicit_range);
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
  RF::CheckSamplingConfig(*gbdt_config);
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
  this->average_output_ = true;
  this->shrinkage_rate_ = 1.0f;
  InitNCCLComponents(gbdt_config, train_data);
  if (this->num_init_iteration_ > 0) {
    // Loaded RF trees are already reflected in train_data init_score (via DatasetLoader) and
    // copied into each rank's CUDAScoreUpdater during InitNCCLComponents; divide by
    // num_init_iteration_ to match single-GPU RF::Init averaging.
    const int n_init = this->num_init_iteration_;
    const int n_trees = this->num_tree_per_iteration_;
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [n_init, n_trees](NCCLGBDTComponent* thread_data) {
          for (int cur_tree_id = 0; cur_tree_id < n_trees; ++cur_tree_id) {
            thread_data->train_score_updater()->MultiplyScore(1.0 / static_cast<double>(n_init), cur_tree_id);
          }
        });
    for (int cur_tree_id = 0; cur_tree_id < n_trees; ++cur_tree_id) {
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
  RF::CheckSamplingConfig(*this->config_);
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
  const int64_t total_size = static_cast<int64_t>(this->num_data_) * this->num_tree_per_iteration_;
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
  if (train_data != this->train_data_) {
    Log::Fatal("ResetTrainingData with a different Dataset is not supported for NCCLGBDT.");
  }
  this->objective_function_ = objective_function;
  this->data_sample_strategy_->UpdateObjectiveFunction(objective_function);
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
  const Dataset* global_train = this->train_data_;
  const bool fp = feature_parallel_;
  nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
      nccl_gbdt_components_,
      [is_const_hess, clear_obj, &none_cfg, global_train, fp](NCCLGBDTComponent* thread_data) {
        if (clear_obj) {
          thread_data->ResetObjective(&none_cfg, global_train, fp);
        }
        thread_data->ResetIsConstantHessian(is_const_hess);
      });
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
  this->ValidateModelShrinkPreconditions(*new_config);
  const int old_drop_seed = this->config_->drop_seed;
  const bool reset_nesterov = this->nesterov_initialized_ &&
      (!new_config->nesterov || new_config->objective != this->config_->objective);
  // Keep old_config alive until every holder (sample strategy, per-rank tree learners)
  // has switched to new_config, preventing use-after-free on old config pointers.
  std::unique_ptr<Config> old_config = std::move(this->config_);
  this->config_ = std::move(new_config);
  const Config* cfg_ptr = this->config_.get();
  const Dataset* global_train = this->train_data_;
  const bool fp = feature_parallel_;
  const bool has_obj = (this->objective_function_ != nullptr);
  const bool is_const_hess = this->GetIsConstHessian(this->objective_function_);
  try {
    this->data_sample_strategy_->ResetSampleConfig(cfg_ptr, false);
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [cfg_ptr, global_train, fp, has_obj, is_const_hess](NCCLGBDTComponent* thread_data) {
          if (has_obj) {
            thread_data->ResetObjective(cfg_ptr, global_train, fp);
          }
          thread_data->ResetConfig(cfg_ptr);
          thread_data->ResetIsConstantHessian(is_const_hess);
        });
  } catch (...) {
    this->config_ = std::move(old_config);
    throw;
  }
  this->shrinkage_rate_ = this->config_->learning_rate;
  this->is_constant_hessian_ = is_const_hess;
  if (reset_nesterov) {
    this->ResetNesterovState();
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
  const bool has_bias = !this->models_.empty() && !this->boost_from_average_bias_.empty();
  const std::vector<double> biases = this->boost_from_average_bias_;
  const size_t n_models = this->models_.size();
  nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
      nccl_gbdt_components_,
      [factor, num_outputs, has_bias, &biases, n_models](NCCLGBDTComponent* thread_data) {
        for (int cur_tree_id = 0; cur_tree_id < num_outputs; ++cur_tree_id) {
          thread_data->train_score_updater()->MultiplyScore(factor, cur_tree_id);
          if (has_bias && cur_tree_id < static_cast<int>(biases.size()) &&
              cur_tree_id < static_cast<int>(n_models)) {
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
        cur_tree_id < static_cast<int>(n_models)) {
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
  nccl_grad_batch_remaining_ = 0;
  this->data_sample_strategy_->SetRowMult(row_mult, num_data);
  if (this->objective_function_ != nullptr) {
    this->objective_function_->InvalidateConstHessCache();
  }
  nccl_has_row_mult_ = (row_mult != nullptr);
  nccl_need_rebag_ = true;
  const bool new_const_hess = this->GetIsConstHessian(this->objective_function_);
  const bool const_hess_changed = (new_const_hess != this->is_constant_hessian_);
  this->is_constant_hessian_ = new_const_hess;
  nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
      nccl_gbdt_components_,
      [row_mult, new_const_hess, const_hess_changed](NCCLGBDTComponent* thread_data) {
        const uint8_t* local_ptr =
            (row_mult != nullptr) ? (row_mult + thread_data->data_start_index()) : nullptr;
        thread_data->SetRowMult(local_ptr);
        thread_data->InvalidateConstHessCache();
        if (const_hess_changed) {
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
  this->data_sample_strategy_->SetRowMult(row_mult, num_data);
  if (this->objective_function_ != nullptr) {
    this->objective_function_->InvalidateConstHessCache();
  }
  nccl_has_row_mult_ = (row_mult != nullptr);
  nccl_need_rebag_ = true;
  nccl_grad_batch_remaining_ = 0;
  const bool new_const_hess = this->GetIsConstHessian(this->objective_function_);
  const bool const_hess_changed = (new_const_hess != this->is_constant_hessian_);
  this->is_constant_hessian_ = new_const_hess;
  nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
      nccl_gbdt_components_,
      [row_mult, new_const_hess, const_hess_changed](NCCLGBDTComponent* thread_data) {
        const uint8_t* local_ptr =
            (row_mult != nullptr) ? (row_mult + thread_data->data_start_index()) : nullptr;
        thread_data->SetRowMult(local_ptr);
        thread_data->InvalidateConstHessCache();
        if (const_hess_changed) {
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
    auto run_mvs = [&rank_cnts, frac, mvs_reg, iter, seed, global_n, fp](NCCLGBDTComponent* thread_data) {
      rank_cnts[static_cast<size_t>(thread_data->local_gpu_rank())] =
          thread_data->DrawMVSBag(frac, mvs_reg, iter, seed, global_n, fp);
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
  if (thread_data->has_row_mult() || thread_data->hessian_modified_in_place()) {
    thread_data->InvalidateConstHessCache();
  }
  const ObjectiveFunction* objective_function = thread_data->objective_function();
  score_t* gradients = thread_data->gradients();
  score_t* hessians = thread_data->hessians();
  const double* score = thread_data->train_score_updater()->score();
  objective_function->GetGradients(score, gradients, hessians);
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::BoostingLookaheadThread(NCCLGBDTComponent* thread_data) {
  if (thread_data->has_row_mult() || thread_data->hessian_modified_in_place()) {
    thread_data->InvalidateConstHessCache();
  }
  const ObjectiveFunction* objective_function = thread_data->objective_function();
  score_t* gradients = thread_data->gradients();
  score_t* hessians = thread_data->hessians();
  const double* score = thread_data->nesterov_g_train()->score();
  objective_function->GetGradients(score, gradients, hessians);
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::Boosting() {
  Common::FunctionTimer fun_timer("NCCLGBDT::Boosting", global_timer);
  if (this->objective_function_ == nullptr) {
    Log::Fatal("No object function provided");
  }
  nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(&nccl_gbdt_components_, BoostingThread);
}

template <>
void NCCLGBDT<RF>::Boosting() {
  Common::FunctionTimer fun_timer("NCCLGBDT<RF>::Boosting", global_timer);
  if (this->objective_function_ == nullptr) {
    Log::Fatal("RF mode do not support custom objective function, please use built-in objectives.");
  }
  this->init_scores_.assign(static_cast<size_t>(this->num_tree_per_iteration_), 0.0);
  for (int cur_tree_id = 0; cur_tree_id < this->num_tree_per_iteration_; ++cur_tree_id) {
    this->init_scores_[static_cast<size_t>(cur_tree_id)] = this->BoostFromAverage(cur_tree_id, false);
  }
  const int num_trees = this->num_tree_per_iteration_;
  const std::vector<double> init_scores = this->init_scores_;
  const bool need_keep_init = this->objective_function_->IsRenewTreeOutput();
  const bool has_rm = nccl_has_row_mult_;
  nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
      &nccl_gbdt_components_,
      [num_trees, init_scores, need_keep_init, has_rm](NCCLGBDTComponent* thread_data) {
        const double* score_ptr = nullptr;
        CUDAVector<double> tmp_scores;
        if (need_keep_init) {
          thread_data->SetRFInitScores(init_scores);
          score_ptr = thread_data->rf_init_score_all();
        } else {
          const data_size_t n = thread_data->num_data_in_gpu();
          tmp_scores.Resize(static_cast<size_t>(n) * static_cast<size_t>(num_trees));
          for (int j = 0; j < num_trees; ++j) {
            LaunchFillDoubleKernel(tmp_scores.RawData() + static_cast<size_t>(j) * static_cast<size_t>(n),
                                   init_scores[static_cast<size_t>(j)], static_cast<size_t>(n));
          }
          SynchronizeCUDADevice(__FILE__, __LINE__);
          score_ptr = tmp_scores.RawDataReadOnly();
        }
        if (has_rm || thread_data->hessian_modified_in_place()) {
          thread_data->InvalidateConstHessCache();
        }
        thread_data->objective_function()->GetGradients(
            score_ptr, thread_data->gradients(), thread_data->hessians());
        if (has_rm) {
          thread_data->ApplyRowMultToGradients();
        }
        SynchronizeCUDADevice(__FILE__, __LINE__);
      });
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
  thread_data->SetTree(thread_data->tree_learner()->Train(gradients, hessians, is_first_tree));
}

template <typename GBDT_T>
bool NCCLGBDT<GBDT_T>::TrainOneIter(const score_t* gradients, const score_t* hessians) {
  Common::FunctionTimer fun_timer("NCCLGBDT::TrainOneIter", global_timer);
  const bool use_nesterov = this->config_->nesterov;
  const bool custom_objective = (gradients != nullptr && hessians != nullptr);
  if (use_nesterov && custom_objective) {
    Log::Fatal("nesterov=true is not supported with custom objectives (objective=none).");
  }
  if (custom_objective) {
    CheckCustomQuantizedHessians(hessians);
  }
  const double applied_shrink_factor = this->ApplyModelShrinkage();
  std::vector<double> init_scores(this->num_tree_per_iteration_, 0.0);

  if (custom_objective) {
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(nccl_gbdt_components_, [this, gradients, hessians] (NCCLGBDTComponent* thread_data) {
      const data_size_t data_start_index = thread_data->data_start_index();
      const data_size_t num_data_in_gpu = thread_data->num_data_in_gpu();

      for (int class_id = 0; class_id < this->num_class_; ++class_id) {
        CopyFromHostToCUDADevice<score_t>(
          thread_data->gradients() + NCCLClassMajorOffset(class_id, num_data_in_gpu),
          gradients + NCCLClassMajorOffset(class_id, this->num_data_, data_start_index), num_data_in_gpu, __FILE__, __LINE__);
        CopyFromHostToCUDADevice<score_t>(
          thread_data->hessians() + NCCLClassMajorOffset(class_id, num_data_in_gpu),
          hessians + NCCLClassMajorOffset(class_id, this->num_data_, data_start_index), num_data_in_gpu, __FILE__, __LINE__);
      }
    });
    nccl_grad_batch_remaining_ = 0;
  } else {
    for (int cur_tree_id = 0; cur_tree_id < this->num_tree_per_iteration_; ++cur_tree_id) {
      init_scores[cur_tree_id] = BoostFromAverage(cur_tree_id, true);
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
        nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(&nccl_gbdt_components_, BoostingLookaheadThread);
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
      nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(&nccl_gbdt_components_,
        [is_first_tree, cur_tree_id] (NCCLGBDTComponent* thread_data) -> void {
          TrainTreeLearnerThread(thread_data, cur_tree_id, is_first_tree);
      });
    } else {
      nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [](NCCLGBDTComponent* thread_data) {
            thread_data->SetTree(new Tree(2, false, false));
          });
    }

    nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(&nccl_gbdt_components_, [cur_tree_id, this, tree_shrinkage] (NCCLGBDTComponent* thread_data) -> void {
      this->UpdateScoreThread(thread_data, cur_tree_id, tree_shrinkage);
    });

    const double cur_init_score = init_scores[cur_tree_id];
    nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(nccl_gbdt_components_, [&should_continue, this, cur_tree_id, is_first_tree, cur_init_score] (NCCLGBDTComponent* thread_data) -> void {
      if (thread_data->new_tree()->num_leaves() > 1) {
        should_continue = true;
        // Score validation sets BEFORE AddBias: BoostFromAverage(cur_tree_id, true) already added cur_init_score.
        for (auto& score_updater : this->valid_score_updater_) {
          score_updater->AddScore(thread_data->new_tree(), cur_tree_id);
        }
        if (std::fabs(cur_init_score) > kEpsilon) {
          thread_data->new_tree()->AddBias(cur_init_score);
        }
      } else {
        const double const_val = (is_first_tree && std::fabs(cur_init_score) > kEpsilon) ? cur_init_score : 0.0;
        thread_data->new_tree()->AsConstantTree(const_val, this->num_data_);
      }
    });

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
    Log::Warning("Stopped training because there are no more leaves that meet the split requirements");
    if (this->models_.size() > static_cast<size_t>(this->num_tree_per_iteration_)) {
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
      this->iter_birth_views_.push_back(this->train_data_);
      ++this->iter_;
    }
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
            rank_dots[static_cast<size_t>(thread_data->local_gpu_rank())] =
                thread_data->train_score_updater()->NesterovGradDot(*thread_data->nesterov_f_prev_train(), raw_g);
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
  this->iter_birth_views_.push_back(this->train_data_);
  ++this->iter_;
  return false;
}

template <>
bool NCCLGBDT<RF>::TrainOneIter(const score_t* gradients, const score_t* hessians) {
  Common::FunctionTimer fun_timer("NCCLGBDT<RF>::TrainOneIter", global_timer);
  CHECK_EQ(gradients, nullptr);
  CHECK_EQ(hessians, nullptr);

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
        nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
            &nccl_gbdt_components_,
            [cur_tree_id](NCCLGBDTComponent* thread_data) {
              TrainTreeLearnerThread(thread_data, cur_tree_id, false);
            });
      } else {
        nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
            nccl_gbdt_components_,
            [](NCCLGBDTComponent* thread_data) {
              thread_data->SetTree(new Tree(2, false, false));
            });
      }
      const double bias = this->init_scores_[static_cast<size_t>(cur_tree_id)];
      const bool renew_leaf = this->objective_function_->IsRenewTreeOutput();
      nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
          &nccl_gbdt_components_,
          [cur_tree_id, grown, bias, num_averaged, renew_leaf, use_breiman,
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
                const Metadata& meta = thread_data->dataset()->metadata();
                thread_data->tree_learner()->RenewTreeOutputBreimanBinary(
                    tree, meta.label(), meta.weights(), thread_data->host_effective_row_mult(),
                    breiman_prior, breiman_alpha, breiman_sig, breiman_w_neg, breiman_w_pos,
                    thread_data->num_data_in_gpu(), nullptr, thread_data->local_bag_cnt());
              }
            } else {
              if (grown && renew_leaf && thread_data->objective_function() != nullptr) {
                thread_data->tree_learner()->RenewTreeOutputForClass(
                    cur_tree_id, tree, thread_data->objective_function(), nullptr,
                    thread_data->num_data_in_gpu(), nullptr, thread_data->local_bag_cnt(),
                    thread_data->rf_init_score(cur_tree_id));
              }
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
            thread_data->train_score_updater()->MultiplyScore(num_averaged, cur_tree_id);
            if (grown && tree->num_leaves() > 1) {
              if (thread_data->local_bag_cnt() > 0) {
                thread_data->train_score_updater()->AddScore(thread_data->tree_learner(), tree, cur_tree_id);
              }
              if (thread_data->num_oob() > 0) {
                thread_data->train_score_updater()->AddScore(
                    tree, thread_data->cuda_oob_indices(), thread_data->num_oob(), cur_tree_id);
              }
            } else {
              const bool constant = tree->num_leaves() == 1 && !tree->HasLinearMetadata();
              if (constant) {
                thread_data->train_score_updater()->AddScore(tree->LeafOutput(0), cur_tree_id);
              } else {
                thread_data->train_score_updater()->AddScore(tree, cur_tree_id);
              }
            }
            thread_data->train_score_updater()->MultiplyScore(1.0 / (num_averaged + 1), cur_tree_id);
          });
      nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [this, cur_tree_id, num_averaged](NCCLGBDTComponent* thread_data) {
            Tree* tree = thread_data->new_tree();
            this->CheckTreeOutputsAreFinite(tree, this->iter_, cur_tree_id);
            const bool constant = tree->num_leaves() == 1 && !tree->HasLinearMetadata();
            for (auto& score_updater : this->valid_score_updater_) {
              score_updater->MultiplyScore(num_averaged, cur_tree_id);
              if (constant) {
                score_updater->AddScore(tree->LeafOutput(0), cur_tree_id);
              } else {
                score_updater->AddScore(tree, cur_tree_id);
              }
              score_updater->MultiplyScore(1.0 / (num_averaged + 1), cur_tree_id);
            }
            this->PushModelTree(std::unique_ptr<Tree>(thread_data->release_new_tree()));
          });
      nccl_topology_->RunOnNonMasterDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [](NCCLGBDTComponent* thread_data) { thread_data->clear_new_tree(); });
    } else {
      const double c_val = this->objective_function_->BoostFromScore(cur_tree_id);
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
  this->InvalidateFlatForest();
  ++this->iter_;
  return false;
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::ShrinkAndAddDroppedDART(const double /*scale*/, const bool /*add_to_train*/) {}

template <>
void NCCLGBDT<DART>::ShrinkAndAddDroppedDART(const double scale, const bool add_to_train) {
  if (this->drop_index_.empty()) {
    return;
  }
  const int master_dev = nccl_topology_->master_gpu_device_id();
  const int num_trees = this->num_tree_per_iteration_;
  const int init_iter = this->num_init_iteration_;
  const std::vector<int>& dropped = this->drop_index_;
  nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
      nccl_gbdt_components_,
      [this, master_dev, scale, add_to_train, num_trees, init_iter, &dropped](NCCLGBDTComponent* thread_data) {
        const bool is_master = (thread_data->gpu_device_id() == master_dev);
        if (add_to_train) {
          thread_data->RestoreOriginalColumnView();
        }
        for (const int i : dropped) {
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
      });
  this->InvalidateFlatForest();
}

template <>
const double* NCCLGBDT<DART>::GetTrainingScore(int64_t* out_len) {
  if (!this->is_update_score_cur_iter_) {
    this->SelectDroppedTrees();
    ShrinkAndAddDroppedDART(-1.0, true);
    this->is_update_score_cur_iter_ = true;
  }
  GatherTrainingScoreToHost();
  *out_len = static_cast<int64_t>(gathered_train_score_.size());
  return gathered_train_score_.data();
}

template <>
bool NCCLGBDT<DART>::TrainOneIter(const score_t* gradients, const score_t* hessians) {
  Common::FunctionTimer fun_timer("NCCLGBDT<DART>::TrainOneIter", global_timer);
  const bool custom_objective = (gradients != nullptr && hessians != nullptr);
  if (custom_objective) {
    CheckCustomQuantizedHessians(hessians);
  }

  // Step 1: drop selected trees from every rank's training score before computing gradients.
  // If GetTrainingScore() already dropped trees for this iteration (e.g. custom fobj in
  // Booster.update(fobj=...)), reuse that drop instead of double-dropping.
  if (!this->is_update_score_cur_iter_) {
    this->SelectDroppedTrees();
    ShrinkAndAddDroppedDART(-1.0, true);
    this->is_update_score_cur_iter_ = true;
  }

  // Step 2: compute gradients from dropped training scores (or scatter custom host gradients).
  std::vector<double> init_scores(this->num_tree_per_iteration_, 0.0);
  if (custom_objective) {
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [this, gradients, hessians](NCCLGBDTComponent* thread_data) {
          const data_size_t data_start_index = thread_data->data_start_index();
          const data_size_t num_data_in_gpu = thread_data->num_data_in_gpu();
          for (int class_id = 0; class_id < this->num_class_; ++class_id) {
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
    for (int cur_tree_id = 0; cur_tree_id < this->num_tree_per_iteration_; ++cur_tree_id) {
      init_scores[cur_tree_id] = BoostFromAverage(cur_tree_id, true);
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
      nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
          &nccl_gbdt_components_,
          [is_first_tree, cur_tree_id](NCCLGBDTComponent* thread_data) {
            TrainTreeLearnerThread(thread_data, cur_tree_id, is_first_tree);
          });
    } else {
      nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [](NCCLGBDTComponent* thread_data) {
            thread_data->SetTree(new Tree(2, false, false));
          });
    }

    const double dart_shrinkage = this->shrinkage_rate_;
    const double cur_init_score = init_scores[cur_tree_id];
    nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
        &nccl_gbdt_components_,
        [cur_tree_id, this, dart_shrinkage](NCCLGBDTComponent* thread_data) {
          this->UpdateScoreThread(thread_data, cur_tree_id, dart_shrinkage);
        });

    nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [&should_continue, this, cur_tree_id, is_first_tree, cur_init_score](NCCLGBDTComponent* thread_data) {
          if (thread_data->new_tree()->num_leaves() > 1) {
            should_continue = true;
            // Score validation sets BEFORE AddBias: BoostFromAverage(cur_tree_id, true) already added cur_init_score.
            for (auto& score_updater : this->valid_score_updater_) {
              score_updater->AddScore(thread_data->new_tree(), cur_tree_id);
            }
            if (std::fabs(cur_init_score) > kEpsilon) {
              thread_data->new_tree()->AddBias(cur_init_score);
            }
          } else if (is_first_tree && std::fabs(cur_init_score) > kEpsilon) {
            thread_data->new_tree()->AsConstantTree(cur_init_score, this->num_data_);
          } else {
            thread_data->new_tree()->AsConstantTree(0.0, this->num_data_);
          }
          this->PushModelTree(std::unique_ptr<Tree>(thread_data->release_new_tree()));
        });

    nccl_topology_->RunOnNonMasterDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [is_first_tree, cur_init_score](NCCLGBDTComponent* thread_data) {
          if (thread_data->new_tree()->num_leaves() > 1) {
            if (std::fabs(cur_init_score) > kEpsilon) {
              thread_data->new_tree()->AddBias(cur_init_score);
            }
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
    Log::Warning("Stopped training because there are no more leaves that meet the split requirements");
    // Undo drop so previously dropped trees keep their positive weights & scores.
    ShrinkAndAddDroppedDART(-1.0, true);
    this->drop_index_.clear();
    if (this->models_.size() > static_cast<size_t>(this->num_tree_per_iteration_)) {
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
      ++this->iter_;
      if (!this->config_->uniform_drop && static_cast<int>(this->tree_weight_.size()) < this->iter_) {
        this->tree_weight_.push_back(this->shrinkage_rate_);
        this->sum_weight_ += this->shrinkage_rate_;
      }
    }
    this->is_update_score_cur_iter_ = false;
    return true;
  }

  // Step 4: DART normalize dropped trees across validation (master) and training (all ranks).
  const double k = static_cast<double>(this->drop_index_.size());
  if (!this->drop_index_.empty()) {
    if (!this->config_->xgboost_dart_mode) {
      ShrinkAndAddDroppedDART(1.0 / (k + 1.0), false);
      nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [this](NCCLGBDTComponent* /*thread_data*/) { this->ApplyDroppedTreesToValidScores(); });
      ShrinkAndAddDroppedDART(-k, true);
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
      if (!this->config_->uniform_drop) {
        for (const int i : this->drop_index_) {
          this->sum_weight_ -= this->tree_weight_[i - this->num_init_iteration_] * (1.0 / (k + this->config_->learning_rate));
          this->tree_weight_[i - this->num_init_iteration_] *= (k / (k + this->config_->learning_rate));
        }
      }
    }
  }

  if (!this->config_->uniform_drop) {
    this->tree_weight_.push_back(this->shrinkage_rate_);
    this->sum_weight_ += this->shrinkage_rate_;
  }
  ++this->iter_;
  this->is_update_score_cur_iter_ = false;
  return false;
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::UpdateScoreThread(NCCLGBDTComponent* thread_data, const int cur_tree_id, const double shrinkage_rate) {
  if (thread_data->new_tree()->num_leaves() > 1) {
    if (thread_data->objective_function() != nullptr && thread_data->objective_function()->IsRenewTreeOutput()) {
      const double* score_ptr = thread_data->train_score_updater()->score() +
          NCCLClassMajorOffset(cur_tree_id, thread_data->num_data_in_gpu());
      thread_data->tree_learner()->RenewTreeOutputForClass(
          cur_tree_id, thread_data->new_tree(), thread_data->objective_function(),
          nullptr, thread_data->num_data_in_gpu(), nullptr, thread_data->local_bag_cnt(), score_ptr);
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
