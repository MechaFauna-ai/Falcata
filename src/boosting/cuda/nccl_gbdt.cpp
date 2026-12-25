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
  if (gbdt_config->trees_per_gradient > 1) {
    Log::Fatal("trees_per_gradient > 1 is not supported with num_gpu > 1");
  }
  if (this->objective_function_ == nullptr) {
    Log::Fatal("Custom objective function is not supported with multi-GPU training (num_gpu > 1).");
  }
  if (!this->boosting_on_gpu_) {
    Log::Fatal("Multi-GPU training (num_gpu > 1) requires a CUDA-supported objective with device-side gradients "
               "(got objective=%s; ensure rf_device_objective is not disabled).",
               gbdt_config->objective.c_str());
  }
  if (this->objective_function_->IsRenewTreeOutput()) {
    Log::Fatal("Multi-GPU training (num_gpu > 1) does not support objectives requiring leaf output renewal (%s); "
               "set num_gpu=1.",
               this->objective_function_->GetName());
  }

  CHECK(this->tree_learner_ == nullptr);

  nccl_topology_.reset(new NCCLTopology(this->config_->gpu_device_id, this->config_->num_gpu,
                                        this->config_->gpu_device_id_list, train_data->num_data()));
  if (!feature_parallel_ && NCCLAnyEmptyRank(train_data->num_data(), nccl_topology_->num_gpu())) {
    // data-parallel: an empty rank would divide by its zero row count (CUDAScoreUpdater) and launch empty grids
    Log::Fatal("Multi-GPU (data-parallel) training of %d rows over %d GPUs leaves a GPU without rows (each takes "
               "ceil(rows / GPUs) consecutive rows). Use fewer GPUs (num_gpu) or num_gpu=1.",
               train_data->num_data(), nccl_topology_->num_gpu());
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
  int64_t max_rows_per_rank = NCCLGBDTComponent::MaxNumDataPerRank(train_data->num_data(), feature_parallel_,
                                                                   nccl_topology_->num_gpu());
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
  nccl_global_bag_cnt_ = train_data->num_data();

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

  nccl_topology_->InitPerDevice<NCCLGBDTComponent>(&nccl_gbdt_components_);
  // Dispatch Init on the dedicated 1-thread-per-GPU worker pool (not OpenMP
  // RunPerDevice) so rank-local NCCL collectives such as SyncHistFP32 cannot
  // deadlock if OpenMP supplies fewer threads than num_gpu.
  nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(&nccl_gbdt_components_, [this, gbdt_config, train_data,
                                                                                dense_rowdata_fits]
    (NCCLGBDTComponent* nccl_gbdt_component) { nccl_gbdt_component->Init(
      gbdt_config, train_data, this->num_tree_per_iteration_, this->boosting_on_gpu_, this->is_constant_hessian_,
      dense_rowdata_fits, nccl_topology_->num_gpu(), this->fp_merge_state_.get());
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
  if (gbdt_config->use_quantized_grad && !feature_parallel_) {
    Log::Warning(
        "multi-GPU + quantized gradients is newly enabled and rides the "
        "hybrid level flow; report divergence against a single-GPU run.");
  }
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
  if (gbdt_config->use_quantized_grad && !feature_parallel_) {
    Log::Warning(
        "multi-GPU + quantized gradients is newly enabled and rides the "
        "hybrid level flow; report divergence against a single-GPU run.");
  }
  RF::CheckSamplingConfig(*gbdt_config);
  RF::CheckBreimanConfig(*gbdt_config);
  if (objective_function == nullptr) {
    Log::Fatal("RF mode do not support custom objective function, please use built-in objectives.");
  }
  if (objective_function->IsRenewTreeOutput()) {
    Log::Fatal("Multi-GPU boosting=rf does not support objectives requiring leaf output renewal (%s); set num_gpu=1.",
               objective_function->GetName());
  }
  GBDT::Init(gbdt_config, train_data, objective_function, training_metrics);
  if (this->num_init_iteration_ > 0) {
    Log::Fatal("Continuing training an RF model from init_model is not supported with multi-GPU (num_gpu > 1).");
  } else if (train_data->metadata().init_score() != nullptr) {
    Log::Fatal("boosting=rf does not support init_score: a random forest averages its trees, so a "
               "per-row starting score cannot be carried into the average. Train without init_score, "
               "or use boosting=gbdt.");
  }
  CHECK_EQ(this->num_tree_per_iteration_, this->num_class_);
  this->average_output_ = true;
  this->shrinkage_rate_ = 1.0f;
  InitNCCLComponents(gbdt_config, train_data);
  // RF computes its static per-row gradients once from the constant init_scores_.
  this->Boosting();
}

template <>
void NCCLGBDT<DART>::Init(
  const Config* gbdt_config, const Dataset* train_data,
  const ObjectiveFunction* objective_function,
  const std::vector<const Metric*>& training_metrics) {
  feature_parallel_ = gbdt_config->tree_learner == std::string("feature");
  if (gbdt_config->use_quantized_grad && !feature_parallel_) {
    Log::Warning(
        "multi-GPU + quantized gradients is newly enabled and rides the "
        "hybrid level flow; report divergence against a single-GPU run.");
  }
  if (objective_function == nullptr) {
    Log::Fatal("Custom objective is not supported with boosting=dart and num_gpu > 1.");
  }
  if (objective_function->IsRenewTreeOutput()) {
    Log::Fatal("Multi-GPU boosting=dart does not support objectives requiring leaf output renewal (%s); set num_gpu=1.",
               objective_function->GetName());
  }
  GBDT::Init(gbdt_config, train_data, objective_function, training_metrics);
  this->random_for_drop_ = Random(this->config_->drop_seed);
  this->sum_weight_ = 0.0;
  InitNCCLComponents(gbdt_config, train_data);
}

template <typename GBDT_T>
data_size_t NCCLGBDT<GBDT_T>::ApplyNCCLBagging(const int iter) {
  const data_size_t num_pos_data = (this->objective_function_ != nullptr)
                                       ? this->objective_function_->NumPositiveData()
                                       : 0;
  const bool balanced = (this->config_->pos_bagging_fraction < 1.0 ||
                         this->config_->neg_bagging_fraction < 1.0) &&
                        (num_pos_data > 0);
  const bool has_bagging = (this->config_->bagging_fraction < 1.0 || balanced) &&
                           this->config_->bagging_freq > 0;
  if (!has_bagging) {
    if (nccl_bagging_active_) {
      nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [](NCCLGBDTComponent* thread_data) { thread_data->ClearBagging(); });
      nccl_bagging_active_ = false;
    }
    nccl_global_bag_cnt_ = this->num_data_;
    return nccl_global_bag_cnt_;
  }
  // Redraw on first bagged iteration and every bagging_freq iterations (do not skip redraw if a
  // small-N draw kept all rows; matches BaggingSampleStrategy::Bagging).
  if (!nccl_bagging_active_ || (iter % this->config_->bagging_freq == 0)) {
    if (!balanced && !this->config_->bagging_by_query) {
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
      // Balanced bagging or query bagging: run host sampler once and partition [in-bag | OOB] per rank.
      this->data_sample_strategy_->Bagging(iter, nullptr, nullptr, nullptr);
      const auto& global_indices = this->data_sample_strategy_->bag_data_indices();
      const data_size_t global_cnt = this->data_sample_strategy_->bag_data_cnt();
      nccl_global_bag_cnt_ = global_cnt;
      if (feature_parallel_) {
        std::vector<data_size_t> full_indices(global_indices.begin(), global_indices.end());
        nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
            nccl_gbdt_components_,
            [&full_indices, global_cnt](NCCLGBDTComponent* thread_data) {
              thread_data->SetHostBag(full_indices, global_cnt);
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
          // rank_ends is strictly increasing across contiguous shards.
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
        for (int r = 0; r < num_ranks; ++r) {
          per_rank_cnt[static_cast<size_t>(r)] =
              static_cast<data_size_t>(per_rank_in[static_cast<size_t>(r)].size());
          per_rank_in[static_cast<size_t>(r)].insert(
              per_rank_in[static_cast<size_t>(r)].end(),
              per_rank_oob[static_cast<size_t>(r)].begin(),
              per_rank_oob[static_cast<size_t>(r)].end());
        }
        nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
            nccl_gbdt_components_,
            [&per_rank_in, &per_rank_cnt](NCCLGBDTComponent* thread_data) {
              const size_t r = static_cast<size_t>(thread_data->local_gpu_rank());
              thread_data->SetHostBag(per_rank_in[r], per_rank_cnt[r]);
            });
      }
    }
    nccl_bagging_active_ = true;
    const data_size_t g_cnt = nccl_global_bag_cnt_;
    nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(
        nccl_gbdt_components_,
        [g_cnt](NCCLGBDTComponent* thread_data) { thread_data->SetGlobalBagCount(g_cnt); });
  }
  return nccl_global_bag_cnt_;
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::BoostingThread(NCCLGBDTComponent* thread_data) {
  const ObjectiveFunction* objective_function = thread_data->objective_function();
  score_t* gradients = thread_data->gradients();
  score_t* hessians = thread_data->hessians();
  const double* score = thread_data->train_score_updater()->score();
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
  nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
      &nccl_gbdt_components_,
      [num_trees, init_scores](NCCLGBDTComponent* thread_data) {
        const data_size_t n = thread_data->num_data_in_gpu();
        CUDAVector<double> tmp_scores(static_cast<size_t>(n) * static_cast<size_t>(num_trees));
        for (int j = 0; j < num_trees; ++j) {
          LaunchFillDoubleKernel(tmp_scores.RawData() + static_cast<size_t>(j) * static_cast<size_t>(n),
                                 init_scores[static_cast<size_t>(j)], static_cast<size_t>(n));
        }
        SynchronizeCUDADevice(__FILE__, __LINE__);
        thread_data->objective_function()->GetGradients(
            tmp_scores.RawData(), thread_data->gradients(), thread_data->hessians());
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
  std::vector<double> init_scores(this->num_tree_per_iteration_, 0.0);
  // boosting first
  if (gradients == nullptr || hessians == nullptr) {
    for (int cur_tree_id = 0; cur_tree_id < this->num_tree_per_iteration_; ++cur_tree_id) {
      init_scores[cur_tree_id] = BoostFromAverage(cur_tree_id, true);
    }
    Boosting();
  } else {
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
  }

  const data_size_t global_bag_cnt = ApplyNCCLBagging(this->iter_);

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

    nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(&nccl_gbdt_components_, [cur_tree_id, this] (NCCLGBDTComponent* thread_data) -> void {
      this->UpdateScoreThread(thread_data, cur_tree_id, this->shrinkage_rate_);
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
      } else if (is_first_tree && std::fabs(cur_init_score) > kEpsilon) {
        thread_data->new_tree()->AsConstantTree(cur_init_score, this->num_data_);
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
    Log::Warning("Stopped training because there are no more leaves that meet the split requirements");
    if (this->models_.size() > static_cast<size_t>(this->num_tree_per_iteration_)) {
      for (int cur_tree_id = 0; cur_tree_id < this->num_tree_per_iteration_; ++cur_tree_id) {
        this->PopModelTree();
      }
    }
    return true;
  }

  ++this->iter_;
  return false;
}

template <>
bool NCCLGBDT<RF>::TrainOneIter(const score_t* gradients, const score_t* hessians) {
  Common::FunctionTimer fun_timer("NCCLGBDT<RF>::TrainOneIter", global_timer);
  CHECK_EQ(gradients, nullptr);
  CHECK_EQ(hessians, nullptr);

  const data_size_t global_bag_cnt = ApplyNCCLBagging(this->iter_);
  const int num_averaged = this->iter_ + this->num_init_iteration_;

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
      nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(
          &nccl_gbdt_components_,
          [cur_tree_id, grown, bias, num_averaged](NCCLGBDTComponent* thread_data) {
            Tree* tree = thread_data->new_tree();
            if (tree->num_leaves() == 1 && !std::isfinite(tree->LeafOutput(0))) {
              tree->SetLeafOutput(0, 0.0);
              if (tree->is_cuda_tree()) {
                static_cast<CUDATree*>(tree)->SyncLeafOutputFromHostToCUDA();
              }
            }
            if (std::fabs(bias) > kEpsilon) {
              tree->AddBias(bias);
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

template <>
bool NCCLGBDT<DART>::TrainOneIter(const score_t* gradients, const score_t* hessians) {
  Common::FunctionTimer fun_timer("NCCLGBDT<DART>::TrainOneIter", global_timer);
  if (gradients != nullptr || hessians != nullptr) {
    Log::Fatal("Custom objective is not supported with boosting=dart and num_gpu > 1.");
  }

  this->is_update_score_cur_iter_ = false;
  this->SelectDroppedTrees();

  const int master_dev = nccl_topology_->master_gpu_device_id();
  const auto shrink_and_add_dropped = [this, master_dev](const double scale, const bool add_to_train) {
    if (this->drop_index_.empty()) {
      return;
    }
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
  };

  // Step 1: drop selected trees from every rank's training score before computing gradients.
  shrink_and_add_dropped(-1.0, true);
  this->is_update_score_cur_iter_ = true;

  // Step 2: compute gradients from dropped training scores.
  std::vector<double> init_scores(this->num_tree_per_iteration_, 0.0);
  for (int cur_tree_id = 0; cur_tree_id < this->num_tree_per_iteration_; ++cur_tree_id) {
    init_scores[cur_tree_id] = BoostFromAverage(cur_tree_id, true);
  }
  Boosting();

  const data_size_t global_bag_cnt = ApplyNCCLBagging(this->iter_);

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
    shrink_and_add_dropped(-1.0, true);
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
    return true;
  }

  // Step 4: DART normalize dropped trees across validation (master) and training (all ranks).
  const double k = static_cast<double>(this->drop_index_.size());
  if (!this->drop_index_.empty()) {
    if (!this->config_->xgboost_dart_mode) {
      shrink_and_add_dropped(1.0 / (k + 1.0), false);
      nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [this](NCCLGBDTComponent* /*thread_data*/) { this->ApplyDroppedTreesToValidScores(); });
      shrink_and_add_dropped(-k, true);
      if (!this->config_->uniform_drop) {
        for (const int i : this->drop_index_) {
          this->sum_weight_ -= this->tree_weight_[i - this->num_init_iteration_] * (1.0 / (k + 1.0));
          this->tree_weight_[i - this->num_init_iteration_] *= (k / (k + 1.0));
        }
      }
    } else {
      shrink_and_add_dropped(this->shrinkage_rate_, false);
      nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(
          nccl_gbdt_components_,
          [this](NCCLGBDTComponent* /*thread_data*/) { this->ApplyDroppedTreesToValidScores(); });
      shrink_and_add_dropped(-k / this->config_->learning_rate, true);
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
  return false;
}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::UpdateScoreThread(NCCLGBDTComponent* thread_data, const int cur_tree_id, const double shrinkage_rate) {
  if (thread_data->new_tree()->num_leaves() > 1) {
    if (thread_data->objective_function() != nullptr && thread_data->objective_function()->IsRenewTreeOutput()) {
      // TODO(shiyu1994): implement cross-rank leaf output renewing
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
        nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(nccl_gbdt_components_, [this, &tmp_score] (NCCLGBDTComponent* thread_data) {
          const data_size_t data_start = thread_data->data_start_index();
          const data_size_t num_data_in_gpu = thread_data->num_data_in_gpu();
          for (int class_id = 0; class_id < this->num_class_; ++class_id) {
            CopyFromCUDADeviceToHost<double>(tmp_score.data() + NCCLClassMajorOffset(class_id, this->num_data_, data_start),
              thread_data->train_score_updater()->score() + NCCLClassMajorOffset(class_id, num_data_in_gpu),
              static_cast<size_t>(num_data_in_gpu), __FILE__, __LINE__);
          }
        });
      }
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
