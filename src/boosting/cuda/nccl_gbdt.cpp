/*!
 * Copyright (c) 2023-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2023-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <Falcata/metric.h>
#include <Falcata/network.h>

#include <algorithm>
#include <limits>
#include <set>
#include <string>
#include <vector>

#include "nccl_gbdt.hpp"
#include "nccl_gbdt_component.hpp"

#ifdef USE_CUDA

namespace Falcata {

template <typename GBDT_T>
NCCLGBDT<GBDT_T>::NCCLGBDT(): GBDT_T() {}

template <typename GBDT_T>
NCCLGBDT<GBDT_T>::~NCCLGBDT() {}

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::Init(
  const Config* gbdt_config, const Dataset* train_data,
  const ObjectiveFunction* objective_function,
  const std::vector<const Metric*>& training_metrics) {
  feature_parallel_ = gbdt_config->tree_learner == std::string("feature");
  if (gbdt_config->use_quantized_grad && !feature_parallel_) {
    // Quantized multi-GPU rides the hybrid two-sync level flow
    // with an integer level all-reduce (per-pair 16/32-bit histograms widened
    // to uniform int64 lanes; bit widths from the GLOBAL count table so every
    // rank picks the same lane format and the summed histograms fit). The
    // former hang was a rank-local count table plus missing global bit-width
    // maintenance, both now handled in the level flow. The CLASSIC (hybrid:off) quantized path stays unverified.
    Log::Warning(
        "multi-GPU + quantized gradients is newly enabled and rides the "
        "hybrid level flow; report divergence against a single-GPU run.");
  }
  GBDT_T::Init(gbdt_config, train_data, objective_function, training_metrics);
  if (gbdt_config->trees_per_gradient > 1) {
    Log::Fatal("trees_per_gradient > 1 is not supported with num_gpu > 1");
  }

  this->tree_learner_.reset();

  nccl_topology_.reset(new NCCLTopology(this->config_->gpu_device_id, this->config_->num_gpu, this->config_->gpu_device_id_list, train_data->num_data()));
  if (!feature_parallel_ && NCCLAnyEmptyRank(train_data->num_data(), nccl_topology_->num_gpu())) {
    // data-parallel: an empty rank would divide by its zero row count (CUDAScoreUpdater) and launch empty grids
    Log::Fatal("Multi-GPU (data-parallel) training of %d rows over %d GPUs leaves a GPU without rows (each takes "
               "ceil(rows / GPUs) consecutive rows). Use fewer GPUs (num_gpu) or num_gpu=1.",
               train_data->num_data(), nccl_topology_->num_gpu());
  }

  nccl_topology_->InitNCCL();

  if (feature_parallel_) {
    fp_merge_state_.reset(new FeatureParallelMergeState(nccl_topology_->num_gpu()));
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
  // the flow requirements the rank learners' Train enforces, checked up front on the caller's thread before entering
  // per-rank collectives (otherwise a failing rank aborts the NCCL communicators and propagates its exception back)
  for (const auto& nccl_gbdt_component : nccl_gbdt_components_) {
    nccl_gbdt_component->tree_learner()->CheckMultiGPUFlowUsable(0);
  }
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

template <typename GBDT_T>
double NCCLGBDT<GBDT_T>::BoostFromAverage(int class_id, bool update_scorer) {
  double init_score = GBDT_T::BoostFromAverage(class_id, update_scorer);

  if (init_score != 0.0) {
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

  bool should_continue = false;
  for (int cur_tree_id = 0; cur_tree_id < this->num_tree_per_iteration_; ++cur_tree_id) {
    if (this->class_need_train_[cur_tree_id] && this->train_data_->num_features() > 0) {
      if (this->data_sample_strategy_->is_use_subset() && this->data_sample_strategy_->bag_data_cnt() < this->num_data_) {
        Log::Fatal("Bagging is not supported for NCCLGBDT");
      }
      bool is_first_tree = this->models_.size() < static_cast<size_t>(this->num_tree_per_iteration_);
      nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(&nccl_gbdt_components_,
        [is_first_tree, cur_tree_id] (NCCLGBDTComponent* thread_data) -> void {
          TrainTreeLearnerThread(thread_data, cur_tree_id, is_first_tree);
      });
    }

    nccl_topology_->DispatchPerDevice<NCCLGBDTComponent>(&nccl_gbdt_components_, [cur_tree_id, this, init_scores] (NCCLGBDTComponent* thread_data) -> void {
      this->UpdateScoreThread(thread_data, cur_tree_id, this->config_->learning_rate, init_scores[cur_tree_id]);
    });

    nccl_topology_->RunOnMasterDevice<NCCLGBDTComponent, void>(nccl_gbdt_components_, [&should_continue, this, cur_tree_id] (NCCLGBDTComponent* thread_data) -> void {
      if (thread_data->new_tree()->num_leaves() > 1) {
        should_continue = true;
      }
      for (auto& score_updater : this->valid_score_updater_) {
        score_updater->AddScore(thread_data->new_tree(), cur_tree_id);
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

    nccl_topology_->RunOnNonMasterDevice<NCCLGBDTComponent, void>(nccl_gbdt_components_, [this] (NCCLGBDTComponent* thread_data) -> void {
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

template <typename GBDT_T>
void NCCLGBDT<GBDT_T>::UpdateScoreThread(NCCLGBDTComponent* thread_data, const int cur_tree_id, const double shrinkage_rate, const double init_score) {
  if (thread_data->new_tree()->num_leaves() > 1) {
    // TODO(shiyu1994): implement bagging
    if (thread_data->objective_function() != nullptr && thread_data->objective_function()->IsRenewTreeOutput()) {
      // TODO(shiyu1994): implement renewing
    }
    thread_data->new_tree()->Shrinkage(shrinkage_rate);
    thread_data->train_score_updater()->AddScore(
      thread_data->tree_learner(),
      thread_data->new_tree(),
      cur_tree_id);
    if (std::fabs(init_score) > kEpsilon) {
      thread_data->new_tree()->AddBias(init_score);
    }
  }
}

template <typename GBDT_T>
std::vector<double> NCCLGBDT<GBDT_T>::EvalOneMetric(const Metric* metric, const double* score, const data_size_t num_data) const {
  if (score == this->train_score_updater_->score()) {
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
      nccl_topology_->RunPerDevice<NCCLGBDTComponent, void>(nccl_gbdt_components_, [this, &tmp_score] (NCCLGBDTComponent* thread_data) {
        const data_size_t data_start = thread_data->data_start_index();
        const data_size_t num_data_in_gpu = thread_data->num_data_in_gpu();
        for (int class_id = 0; class_id < this->num_class_; ++class_id) {
          CopyFromCUDADeviceToHost<double>(tmp_score.data() + NCCLClassMajorOffset(class_id, this->num_data_, data_start),
            thread_data->train_score_updater()->score() + NCCLClassMajorOffset(class_id, num_data_in_gpu),
            static_cast<size_t>(num_data_in_gpu), __FILE__, __LINE__);
        }
      });
      gathered_train_score_on_device_ = false;
      this->metric_transferred_source_ = score;
      this->metric_transferred_size_ = total_size;
    }

    if (metric->IsCUDAMetric()) {
      // a CUDA metric reads device memory: hand it a device copy of the gathered score (GBDT::EvalOneMetric's
      // host-to-device branch). The copy is made on the caller's device, the master device after RunPerDevice /
      // DispatchPerDevice. That is the device the metric was initialized on only when gpu_device_id is one of the
      // ranks' devices; with a gpu_device_id_list that does not contain it (or gpu_device_id -1 with a list), the
      // metric's own buffers may live on another device than this copy.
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
    return GBDT_T::EvalOneMetric(metric, score, num_data);
  }
}

template class NCCLGBDT<GBDT>;

}  // namespace Falcata

#endif  // USE_CUDA
