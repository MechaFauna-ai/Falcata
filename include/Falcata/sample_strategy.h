/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifndef FALCATA_INCLUDE_FALCATA_SAMPLE_STRATEGY_H_
#define FALCATA_INCLUDE_FALCATA_SAMPLE_STRATEGY_H_

#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/utils/random.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/threading.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/tree_learner.h>
#include <Falcata/objective_function.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace Falcata {

class SampleStrategy {
 public:
  SampleStrategy() : balanced_bagging_(false), bagging_runner_(0, bagging_rand_block_), need_resize_gradients_(false) {}

  SampleStrategy(const SampleStrategy&) = delete;
  SampleStrategy& operator=(const SampleStrategy&) = delete;

  virtual ~SampleStrategy() {
    #ifdef USE_CUDA
    if (cuda_bag_pinned_cnt_ != nullptr) {
      (void)cudaFreeHost(cuda_bag_pinned_cnt_);
      cuda_bag_pinned_cnt_ = nullptr;
      cuda_bag_mapped_cnt_device_ = nullptr;
    }
    #endif  // USE_CUDA
  }

  static SampleStrategy* CreateSampleStrategy(const Config* config, const Dataset* train_data, const ObjectiveFunction* objective_function, int num_tree_per_iteration);

  virtual void Bagging(int iter, TreeLearner* tree_learner, score_t* gradients, score_t* hessians) = 0;

  virtual void ResetSampleConfig(const Config* config, bool is_change_dataset) = 0;

  bool is_use_subset() const { return is_use_subset_; }

  data_size_t bag_data_cnt() const { return bag_data_cnt_; }

  std::vector<data_size_t, Common::AlignmentAllocator<data_size_t, kAlignedSize>>& bag_data_indices() { return bag_data_indices_; }

  #ifdef USE_CUDA
  CUDAVector<data_size_t>& cuda_bag_data_indices() { return cuda_bag_data_indices_; }
  #endif  // USE_CUDA

  void UpdateObjectiveFunction(const ObjectiveFunction* objective_function) {
    objective_function_ = objective_function;
  }

  void UpdateTrainingData(const Dataset* train_data) {
    train_data_ = train_data;
    num_data_ = train_data->num_data();
  }

  virtual bool IsHessianChange() const = 0;

  bool NeedResizeGradients() const { return need_resize_gradients_; }

  virtual data_size_t num_sampled_queries() const { return 0; }

  virtual const data_size_t* sampled_query_indices() const { return nullptr; }

 protected:
  /*!
  * \brief Build the per-block row sampling generators from config_->bagging_seed.
  *
  * A parameter reset that keeps bagging_seed and the row count continues the current streams: restarting them made
  * the iterations after any reset (even one that changes nothing) redraw the samples of the first iterations. A new
  * bagging_seed, a new dataset (force) or a first call builds them afresh.
  */
  void ResetBaggingRands(bool force, data_size_t sample_count = -1) {
    const data_size_t count = sample_count >= 0 ? sample_count : num_data_;
    const size_t num_blocks = static_cast<size_t>((count + bagging_rand_block_ - 1) / bagging_rand_block_);
    if (!force && bagging_rands_.size() == num_blocks && bagging_rands_seed_ == config_->bagging_seed) {
      return;
    }
    bagging_rands_.clear();
    bagging_rands_.reserve(num_blocks);
    for (size_t i = 0; i < num_blocks; ++i) {
      // wrap in unsigned arithmetic: bagging_seed + i overflowed int for seeds near INT_MAX (UB)
      bagging_rands_.emplace_back(static_cast<int>(static_cast<uint32_t>(config_->bagging_seed) + static_cast<uint32_t>(i)));
    }
    bagging_rands_seed_ = config_->bagging_seed;
  }

  const Config* config_;
  const Dataset* train_data_;
  const ObjectiveFunction* objective_function_;
  std::vector<data_size_t, Common::AlignmentAllocator<data_size_t, kAlignedSize>> bag_data_indices_;
  data_size_t bag_data_cnt_;
  data_size_t num_data_;
  int num_tree_per_iteration_;
  std::unique_ptr<Dataset> tmp_subset_;
  bool is_use_subset_;
  bool balanced_bagging_;
  const int bagging_rand_block_ = 1024;
  std::vector<Random> bagging_rands_;
  /*! \brief bagging_seed that bagging_rands_ was built from */
  int bagging_rands_seed_ = 0;
  ParallelPartitionRunner<data_size_t, false> bagging_runner_;
  /*! \brief whether need to resize the gradient vectors */
  bool need_resize_gradients_;

  #ifdef USE_CUDA
  /*! \brief Buffer for bag_data_indices_ on GPU, used only with cuda */
  CUDAVector<data_size_t> cuda_bag_data_indices_;
  /*! \brief device scratch for the on-device sampler (keep bitmask or flags + prefix scan) */
  CUDAVector<data_size_t> cuda_bag_scratch_;
  CUDAVector<data_size_t> cuda_bag_block_buffer_;
  /*! \brief reusable pinned (and mapped when supported) host scalar for the 4-byte in-bag count readback */
  data_size_t* cuda_bag_pinned_cnt_ = nullptr;
  data_size_t* cuda_bag_mapped_cnt_device_ = nullptr;
  #endif  // USE_CUDA
};

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_SAMPLE_STRATEGY_H_
