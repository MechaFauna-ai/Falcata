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
      (void)FreePinnedHost(cuda_bag_pinned_cnt_);
      cuda_bag_pinned_cnt_ = nullptr;
      cuda_bag_mapped_cnt_device_ = nullptr;
    }
    if (cuda_row_mult_pinned_meta_ != nullptr) {
      (void)FreePinnedHost(cuda_row_mult_pinned_meta_);
      cuda_row_mult_pinned_meta_ = nullptr;
      cuda_row_mult_mapped_meta_device_ = nullptr;
    }
    #endif  // USE_CUDA
  }

  static SampleStrategy* CreateSampleStrategy(const Config* config, const Dataset* train_data, const ObjectiveFunction* objective_function, int num_tree_per_iteration);

  virtual void Bagging(int iter, TreeLearner* tree_learner, score_t* gradients, score_t* hessians) = 0;

  /*! \brief How a device backend draws the rows of a boosting round without the host */
  struct DeviceSampleSpec {
    enum class Kind { kAllRows, kBagging, kGOSS };
    Kind kind = Kind::kAllRows;
    /*! \brief kBagging: a row stays if its draw is below the fraction, here of rows with label > 0 and of the others */
    double positive_fraction = 1.0;
    double negative_fraction = 1.0;
    bool by_label = false;
    int freq = 1;
    /*! \brief kGOSS: rows with the largest gradients that stay, and how many of the others are drawn */
    data_size_t top_k = 0;
    data_size_t other_k = 0;
    int first_iter = 0;
    int seed = 0;
  };

  /*! \brief Describe the sampling from iteration iter on. false: only the host can draw these rows, or must do so now */
  virtual bool GetDeviceSampleSpec(int /*iter*/, DeviceSampleSpec* /*out*/) const { return false; }

  /*! \brief A device trained iteration iter on rows that it drew itself, count of them: take over its state */
  virtual void OnDeviceSample(int /*iter*/, data_size_t /*count*/) {}

  /*! \brief The labels that the current bag was drawn by if they have been set anew since, else nullptr */
  virtual const label_t* ReplacedDrawLabels() const { return nullptr; }

  const std::vector<Random>& bagging_rands() const { return bagging_rands_; }

  int bagging_rand_block() const { return bagging_rand_block_; }

  virtual void SetDisableSubsetBagging(bool disable) {
    disable_subset_bagging_ = disable;
    if (disable && is_use_subset_) {
      is_use_subset_ = false;
      tmp_subset_.reset();
    }
  }

  virtual void ResetSampleConfig(const Config* config, bool is_change_dataset) = 0;

  /*! \brief Restore row-sampling RNG streams after a failed first iteration before any trees are committed. */
  virtual void ResetAfterFailedFirstIter() {
    if (config_ != nullptr && !bagging_rands_.empty()) {
      const data_size_t sample_count =
          (config_->bagging_by_query && train_data_ != nullptr && train_data_->metadata().num_queries() > 0)
              ? train_data_->metadata().num_queries()
              : num_data_;
      ResetBaggingRands(/*force=*/true, sample_count);
    }
  }

  struct BaggingStateSnapshot {
    std::vector<Random> bagging_rands;
    int bagging_rands_seed = 0;
    std::vector<data_size_t, Common::AlignmentAllocator<data_size_t, kAlignedSize>> bag_data_indices;
    data_size_t bag_data_cnt = 0;
    bool need_re_bagging = false;
    bool need_release_bag = false;
  };

  virtual bool SnapshotBaggingState(BaggingStateSnapshot* /*out*/) const { return false; }

  virtual bool SnapshotBaggingMeta(std::vector<Random>* /*out_rands*/,
                                   int* /*out_seed*/,
                                   data_size_t* /*out_bag_cnt*/,
                                   bool* /*out_need_re_bagging*/,
                                   bool* /*out_need_release_bag*/) const {
    return false;
  }

  virtual void RestoreBaggingState(const BaggingStateSnapshot& /*snap*/, TreeLearner* /*tree_learner*/) {}

  /*! \brief Whether bag_data_cnt() and the index buffers describe a drawn bag. After a (re)configuration they are
   *         only sized for the next one: the count is an estimate and the device buffer is uninitialized memory. */
  virtual bool HasDrawnBag() const { return true; }

  /*! \brief Sync host bag indices (or subset) into a CPU/Metal tree learner.
   *         CUDA learners use GBDT::HandBagToTreeLearner() with device indices instead. */
  virtual void SyncLearnerBag(TreeLearner* tree_learner) {
    if (tree_learner == nullptr) {
      return;
    }
    if (!HasDrawnBag()) {
      tree_learner->SetBaggingData(nullptr, nullptr, num_data_);  // the next Bagging call hands over its bag
      return;
    }
    EnsureHostBag();
    if (!is_use_subset_) {
      const data_size_t* ptr = (!bag_data_indices_.empty() && bag_data_cnt_ < num_data_)
                                   ? bag_data_indices_.data()
                                   : nullptr;
      const data_size_t cnt = (ptr != nullptr) ? bag_data_cnt_ : num_data_;
      tree_learner->SetBaggingData(nullptr, ptr, cnt);
    } else if (tmp_subset_ != nullptr && bag_data_cnt_ > 0 && bag_data_cnt_ < num_data_ &&
               tmp_subset_->num_data() == bag_data_cnt_ &&
               bag_data_indices_.size() >= static_cast<size_t>(bag_data_cnt_)) {
      tree_learner->SetBaggingData(tmp_subset_.get(), bag_data_indices_.data(), bag_data_cnt_);
    }
  }

  bool is_use_subset() const { return is_use_subset_; }

  data_size_t bag_data_cnt() const { return bag_data_cnt_; }

  std::vector<data_size_t, Common::AlignmentAllocator<data_size_t, kAlignedSize>>& bag_data_indices() {
    EnsureHostBag();
    return bag_data_indices_;
  }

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

  /*!
  * \brief Returns true if Bagging() runs directly on device gradient/hessian buffers
  *        when boosting_on_gpu_ is enabled (even when IsHessianChange() is true).
  */
  virtual bool SupportsCUDABagging() const { return false; }

  bool NeedResizeGradients() const { return need_resize_gradients_; }

  virtual data_size_t num_sampled_queries() const { return 0; }

  virtual const data_size_t* sampled_query_indices() const { return nullptr; }

  /*!
  * \brief Set a unified 1-byte-per-row sample multiplicity vector row_mult[0..num_data-1].
  *        Pass nullptr to clear.
  */
  virtual void SetRowMult(const uint8_t* /*row_mult*/, data_size_t /*num_data*/) {
    Log::Fatal("row_mult is only supported with data_sample_strategy=bagging");
  }

  virtual void ClearRowMult() {}

  bool HasRowMult() const { return row_mult_active_; }

  bool RowMultHasGt1() const { return row_mult_has_gt1_; }

  data_size_t effective_first_active() const { return effective_first_active_; }

  /*! \brief First row with a non-zero entry in host_row_mult(), whatever the current bag holds */
  data_size_t first_active() const { return first_active_; }

  const uint8_t* host_row_mult() const {
    return row_mult_active_ ? host_row_mult_.data() : nullptr;
  }

  #ifdef USE_CUDA
  const uint8_t* cuda_row_mult() const {
    return row_mult_active_ ? cuda_row_mult_.RawDataReadOnly() : nullptr;
  }
  #endif  // USE_CUDA

  const uint8_t* effective_host_row_mult() const {
    if (!row_mult_active_) {
      return nullptr;
    }
    if (!row_mult_using_effective_buf_) {
      return host_row_mult_.data();
    }
    #ifdef USE_CUDA
    if (cuda_effective_row_mult_dirty_host_) {
      host_effective_row_mult_.resize(static_cast<size_t>(num_data_));
      CopyFromCUDADeviceToHost<uint8_t>(host_effective_row_mult_.data(),
                                        cuda_effective_row_mult_.RawDataReadOnly(),
                                        static_cast<size_t>(num_data_), __FILE__, __LINE__);
      cuda_effective_row_mult_dirty_host_ = false;
    }
    #endif  // USE_CUDA
    return host_effective_row_mult_.data();
  }

  #ifdef USE_CUDA
  const uint8_t* effective_cuda_row_mult() const {
    if (!row_mult_active_) {
      return nullptr;
    }
    return row_mult_using_effective_buf_ ? cuda_effective_row_mult_.RawDataReadOnly()
                                         : cuda_row_mult_.RawDataReadOnly();
  }
  #endif  // USE_CUDA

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
  /*! \brief Draw the current bag again on the host, if a device drew it (bag_on_device_) */
  virtual void EnsureHostBag() {}

  const ObjectiveFunction* objective_function_;
  std::vector<data_size_t, Common::AlignmentAllocator<data_size_t, kAlignedSize>> bag_data_indices_;
  /*! \brief The current bag was drawn by a device: bag_data_indices_ holds an older one */
  bool bag_on_device_ = false;
  data_size_t bag_data_cnt_;
  data_size_t num_data_;
  int num_tree_per_iteration_;
  std::unique_ptr<Dataset> tmp_subset_;
  bool is_use_subset_ = false;
  bool disable_subset_bagging_ = false;
  bool balanced_bagging_ = false;
  const int bagging_rand_block_ = 1024;
  std::vector<Random> bagging_rands_;
  /*! \brief bagging_seed that bagging_rands_ was built from */
  int bagging_rands_seed_ = 0;
  ParallelPartitionRunner<data_size_t, false> bagging_runner_;
  /*! \brief whether need to resize the gradient vectors */
  bool need_resize_gradients_ = false;
  /*! \brief unified uint8_t row_mult state */
  bool row_mult_active_ = false;
  bool row_mult_has_gt1_ = false;
  bool row_mult_using_effective_buf_ = false;
  data_size_t effective_first_active_ = 0;
  data_size_t first_active_ = 0;
  std::vector<uint8_t> host_row_mult_;
  mutable std::vector<uint8_t> host_effective_row_mult_;

  #ifdef USE_CUDA
  /*! \brief Buffer for bag_data_indices_ on GPU, used only with cuda */
  CUDAVector<data_size_t> cuda_bag_data_indices_;
  /*! \brief device scratch for the on-device sampler (keep bitmask or flags + prefix scan) */
  CUDAVector<data_size_t> cuda_bag_scratch_;
  CUDAVector<data_size_t> cuda_bag_block_buffer_;
  /*! \brief reusable pinned (and mapped when supported) host scalar for the 4-byte in-bag count readback */
  data_size_t* cuda_bag_pinned_cnt_ = nullptr;
  data_size_t* cuda_bag_mapped_cnt_device_ = nullptr;
  /*! \brief device buffers for unified uint8_t row_mult */
  CUDAVector<uint8_t> cuda_row_mult_;
  CUDAVector<uint8_t> cuda_effective_row_mult_;
  mutable bool cuda_effective_row_mult_dirty_host_ = false;
  /*! \brief reusable pinned 2-entry metadata buffer ([0]=active_cnt, [1]=first_active) */
  data_size_t* cuda_row_mult_pinned_meta_ = nullptr;
  data_size_t* cuda_row_mult_mapped_meta_device_ = nullptr;
  #endif  // USE_CUDA
};

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_SAMPLE_STRATEGY_H_
