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
#include <utility>
#include <vector>

#include <Falcata/cuda/cuda_bagging.hpp>
#include <Falcata/cuda/cuda_objective_function.hpp>
#include "cuda_score_updater.hpp"
#include "nccl_row_split.hpp"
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
  void Init(const Config* config, const Dataset* train_data, const int num_tree_per_iteration, const bool boosting_on_gpu, const bool is_constant_hessian,
            const bool dense_rowdata_fits, const int num_ranks, FeatureParallelMergeState* fp_state = nullptr) {
    if (fp_state != nullptr) {
      // feature-parallel: every rank holds the FULL row set; the parallelism
      // is over feature stripes inside the tree learner
      data_start_index_ = 0;
      data_end_index_ = train_data->num_data();
      num_data_in_gpu_ = train_data->num_data();
    } else {
      const NCCLRowRange rows = NCCLRankRowRange(train_data->num_data(), num_ranks, local_gpu_rank_);
      data_start_index_ = rows.start;
      data_end_index_ = rows.end;
      num_data_in_gpu_ = rows.num_data();
    }

    dataset_.reset(new Dataset(num_data_in_gpu_));
    dataset_->ReSize(num_data_in_gpu_);
    dataset_->CopyFeatureMapperFrom(train_data);
    std::vector<data_size_t> used_indices(num_data_in_gpu_);
    for (data_size_t data_index = data_start_index_; data_index < data_end_index_; ++data_index) {
      used_indices[data_index - data_start_index_] = data_index;
    }
    dataset_->CopySubrowToDevice(train_data, used_indices.data(), num_data_in_gpu_, true, gpu_device_id_);
    // before tree_learner_->Init, whose GetShareStates lays out the row-wise bin
    dataset_->SetDenseRowDataFits(dense_rowdata_fits);

    objective_function_.reset(ObjectiveFunction::CreateObjectiveFunctionCUDA(config->objective, *config));
    if (fp_state == nullptr && objective_function_ != nullptr) {
      // data-parallel: the objective's statistics are reduced across ranks.
      // Feature-parallel ranks compute them on the FULL data (identically),
      // so a reduce would double-count; the objective stays single-GPU.
      objective_function_->SetNCCLInfo(nccl_communicator_, nccl_gpu_rank_, local_gpu_rank_, gpu_device_id_, train_data->num_data());
    }
    train_score_updater_.reset(new CUDAScoreUpdater(dataset_.get(), num_tree_per_iteration, boosting_on_gpu));
    const size_t grad_elems = static_cast<size_t>(num_data_in_gpu_) * static_cast<size_t>(num_tree_per_iteration);
    gradients_.reset(new CUDAVector<score_t>(grad_elems));
    hessians_.reset(new CUDAVector<score_t>(grad_elems));
    local_bag_cnt_ = num_data_in_gpu_;
    bagging_active_ = false;
    tree_learner_.reset(new CUDASingleGPUTreeLearner(config, boosting_on_gpu));

    if (fp_state == nullptr) {
      tree_learner_->SetNCCLInfo(nccl_communicator_, nccl_gpu_rank_, local_gpu_rank_, gpu_device_id_, train_data->num_data());
      tree_learner_->SetGlobalDataStartIndex(data_start_index_);
    } else {
      // no communicator: the learner runs the ordinary single-GPU flow on
      // its feature stripe on this rank's own GPU and merges winners host-side per level
      tree_learner_->SetFeatureParallel(local_gpu_rank_, fp_state->num_ranks(), fp_state, gpu_device_id_);
    }

    if (objective_function_ != nullptr) {
      objective_function_->Init(dataset_->metadata(), dataset_->num_data());
      if (fp_state == nullptr) {
        if (auto* cox_obj = dynamic_cast<CUDASurvivalCoxLoss*>(objective_function_.get())) {
          cox_obj->InitGlobalTimeGrid(train_data->metadata(), train_data->num_data(),
                                      data_start_index_, num_data_in_gpu_);
        }
      }
    }
    tree_learner_->Init(dataset_.get(), is_constant_hessian);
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
      tree_learner_->SetBaggingData(nullptr, nullptr, num_data_in_gpu_);
      tree_learner_->SetNCCLGlobalBagCount(-1);
    }
  }

  void SetGlobalBagCount(const data_size_t global_bag_cnt) {
    tree_learner_->SetNCCLGlobalBagCount(global_bag_cnt);
  }

  void RestoreOriginalColumnView() const {
    if (dataset_ != nullptr && dataset_->has_cuda_column_data()) {
      CUDAColumnData* columns = const_cast<CUDAColumnData*>(dataset_->cuda_column_data());
      if (columns->packed_column_view_active() && columns->has_original_column_view()) {
        columns->RestoreOriginalColumnView();
      }
    }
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
  Tree* rank_model(const size_t idx) { return rank_models_[idx].get(); }
  size_t num_rank_models() const { return rank_models_.size(); }

  ObjectiveFunction* objective_function() { return objective_function_.get(); }

  ScoreUpdater* train_score_updater() { return train_score_updater_.get(); }

  score_t* gradients() { return gradients_->RawData(); }

  score_t* hessians() { return hessians_->RawData(); }

  data_size_t num_data_in_gpu() const { return num_data_in_gpu_; }

  CUDASingleGPUTreeLearner* tree_learner() { return tree_learner_.get(); }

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
  std::unique_ptr<CUDAVector<score_t>> gradients_;
  std::unique_ptr<CUDAVector<score_t>> hessians_;
  std::unique_ptr<Dataset> dataset_;
  std::unique_ptr<CUDASingleGPUTreeLearner> tree_learner_;
  std::unique_ptr<Tree> new_tree_;
  std::vector<std::unique_ptr<Tree>> rank_models_;

  CUDAVector<data_size_t> cuda_bag_indices_;
  CUDAVector<data_size_t> cuda_bag_scratch_;
  CUDAVector<data_size_t> cuda_bag_block_buffer_;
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
