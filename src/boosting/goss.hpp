/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifndef FALCATA_SRC_BOOSTING_GOSS_HPP_
#define FALCATA_SRC_BOOSTING_GOSS_HPP_

#include <Falcata/utils/array_args.h>
#include <Falcata/sample_strategy.h>
#if defined(USE_CUDA) && !defined(SCORE_T_USE_DOUBLE)
#include <Falcata/cuda/cuda_bagging.hpp>
#endif  // USE_CUDA && !SCORE_T_USE_DOUBLE

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace Falcata {

class GOSSStrategy : public SampleStrategy {
 public:
  GOSSStrategy(const Config* config, const Dataset* train_data,
               const ObjectiveFunction* objective_function, int num_tree_per_iteration) {
    config_ = config;
    train_data_ = train_data;
    objective_function_ = objective_function;
    num_tree_per_iteration_ = num_tree_per_iteration;
    num_data_ = train_data->num_data();
  }

  ~GOSSStrategy() {
  }

  void Bagging(int iter, TreeLearner* tree_learner, score_t* gradients, score_t* hessians) override {
    bag_data_cnt_ = num_data_;
    // not subsample for first iterations
    // the same truncated 1 / learning_rate, compared in double: it exceeds INT_MAX for learning_rate < ~4.7e-10, where the
    // cast to int was undefined behaviour (on x86 it gave INT_MIN, so GOSS sampled from the first iteration, not never)
    if (iter < std::floor(1.0 / config_->learning_rate)) {
      // Always release any active bag on the current learner (important when rotating
      // feature views switch between separate tree learners after a learning_rate reset).
      tree_learner->SetBaggingData(nullptr, nullptr, num_data_);
      return;
    }
    #if defined(USE_CUDA) && !defined(SCORE_T_USE_DOUBLE)
    const bool gradients_on_cuda =
        config_->device_type == std::string("cuda") &&
        objective_function_ != nullptr &&
        objective_function_->IsCUDAObjective() &&
        config_->boosting != std::string("rf");
    if (gradients_on_cuda) {
      const data_size_t top_k = std::max<data_size_t>(1, static_cast<data_size_t>(num_data_ * config_->top_rate));
      const data_size_t other_k = static_cast<data_size_t>(num_data_ * config_->other_rate);
      if (num_data_ <= 0 || top_k >= num_data_ || other_k >= num_data_ - top_k) {
        bag_data_cnt_ = num_data_;
        tree_learner->SetBaggingData(nullptr, nullptr, num_data_);
        return;
      }
      if (cuda_bag_data_indices_.Size() < static_cast<size_t>(num_data_)) {
        cuda_bag_data_indices_.ResizeDiscard(static_cast<size_t>(num_data_));
      }
      if (cuda_bag_pinned_cnt_ == nullptr) {
        AllocatePinnedMappedHost(reinterpret_cast<void**>(&cuda_bag_pinned_cnt_),
                                 sizeof(data_size_t), __FILE__, __LINE__);
        cuda_bag_mapped_cnt_device_ = static_cast<data_size_t*>(MappedHostDevicePointer(cuda_bag_pinned_cnt_));
      }
      bag_data_cnt_ = CUDAGOSSSample(
          num_data_, num_tree_per_iteration_, config_->top_rate, config_->other_rate,
          iter, config_->bagging_seed, gradients, hessians,
          &cuda_goss_keys_, &cuda_goss_hist_, &cuda_goss_meta_,
          &cuda_bag_scratch_, &cuda_bag_block_buffer_,
          cuda_bag_data_indices_.RawData(),
          cuda_bag_pinned_cnt_, cuda_bag_mapped_cnt_device_);
      tree_learner->SetBaggingData(
          nullptr,
          (bag_data_cnt_ < num_data_) ? cuda_bag_data_indices_.RawData() : nullptr,
          bag_data_cnt_);
      return;
    }
    #endif  // USE_CUDA && !SCORE_T_USE_DOUBLE
    data_size_t left_cnt = 0;
    if (config_->deterministic) {
      // Helper picks the top_rate threshold and draws the other rows per block, and the
      // parallel runner's blocks follow the thread count: with deterministic=true the
      // sample must not depend on num_threads, so it is drawn in one block (the in-bag
      // rows first, then the out-of-bag rows in ascending order, as the runner leaves them)
      left_cnt = Helper(0, num_data_, bag_data_indices_.data(), gradients, hessians);
      std::reverse(bag_data_indices_.data() + left_cnt, bag_data_indices_.data() + num_data_);
    } else {
      left_cnt = bagging_runner_.Run<true>(
          num_data_,
          [=](int, data_size_t cur_start, data_size_t cur_cnt, data_size_t* left,
              data_size_t*) {
            data_size_t cur_left_count = 0;
            cur_left_count = Helper(cur_start, cur_cnt, left, gradients, hessians);
            return cur_left_count;
          },
          bag_data_indices_.data());
    }
    bag_data_cnt_ = left_cnt;
    #ifdef USE_CUDA
    // GOSS builds its index list on the host and ships it down, so the device
    // buffer has to exist before either branch copies into it. Bagging sizes
    // this in its own sampling path; GOSS never goes through that path.
    if (config_->device_type == std::string("cuda") &&
        cuda_bag_data_indices_.Size() < static_cast<size_t>(num_data_)) {
      cuda_bag_data_indices_.Resize(static_cast<size_t>(num_data_));
    }
    #endif  // USE_CUDA
    // set bagging data to tree learner
    if (!is_use_subset_) {
      #ifdef USE_CUDA
      if (config_->device_type == std::string("cuda")) {
        CopyFromHostToCUDADevice<data_size_t>(cuda_bag_data_indices_.RawData(), bag_data_indices_.data(), static_cast<size_t>(num_data_), __FILE__, __LINE__);
        tree_learner->SetBaggingData(
          nullptr,
          (bag_data_cnt_ < num_data_) ? cuda_bag_data_indices_.RawData() : nullptr,
          bag_data_cnt_);
      } else {
      #endif  // USE_CUDA
        tree_learner->SetBaggingData(nullptr, bag_data_indices_.data(), bag_data_cnt_);
      #ifdef USE_CUDA
      }
      #endif  // USE_CUDA
    } else {
      // get subset
      tmp_subset_->ReSize(bag_data_cnt_);
      tmp_subset_->CopySubrow(train_data_, bag_data_indices_.data(),
                              bag_data_cnt_, false);
      #ifdef USE_CUDA
      if (config_->device_type == std::string("cuda")) {
        CopyFromHostToCUDADevice<data_size_t>(cuda_bag_data_indices_.RawData(), bag_data_indices_.data(), static_cast<size_t>(num_data_), __FILE__, __LINE__);
        tree_learner->SetBaggingData(tmp_subset_.get(), cuda_bag_data_indices_.RawData(),
                                      bag_data_cnt_);
      } else {
      #endif  // USE_CUDA
        tree_learner->SetBaggingData(tmp_subset_.get(), bag_data_indices_.data(),
                                     bag_data_cnt_);
      #ifdef USE_CUDA
      }
      #endif  // USE_CUDA
    }
  }

  void ResetSampleConfig(const Config* config, bool is_change_dataset) override {
    // Cannot use bagging in GOSS
    config_ = config;
    need_resize_gradients_ = false;
    if (objective_function_ == nullptr) {
      // resize gradient vectors to copy the customized gradients for goss
      need_resize_gradients_ = true;
    }

    CHECK_LE(config_->top_rate + config_->other_rate, 1.0f);
    CHECK(config_->top_rate > 0.0f && config_->other_rate > 0.0f);
    if (config_->bagging_freq > 0 && config_->bagging_fraction != 1.0f) {
      Log::Fatal("Cannot use bagging in GOSS");
    }
    Log::Info("Using GOSS");
    balanced_bagging_ = false;
    bag_data_indices_.resize(num_data_);
    bagging_runner_.ReSize(num_data_);
    ResetBaggingRands(is_change_dataset);
    const bool was_use_subset = is_use_subset_;
    is_use_subset_ = false;
    const bool need_no_subset =
        disable_subset_bagging_ ||
        config_->device_type == std::string("cuda") ||
        config_->device_type == std::string("metal") ||
        config_->era_split_mode != std::string("none") ||
        !config_->cegb_penalty_feature_lazy.empty() ||
        !config_->cegb_penalty_feature_coupled.empty();
    if (!need_no_subset &&
        config_->top_rate + config_->other_rate <= 0.5) {
      auto bag_data_cnt = static_cast<data_size_t>((config_->top_rate + config_->other_rate) * num_data_);
      bag_data_cnt = std::max(1, bag_data_cnt);
      // Keep an existing subset across a parameter reset, as bagging does: once GOSS has
      // sampled, the tree learner holds it as its training data, and replacing it here
      // left the learner on a freed Dataset until the next Bagging call (a second reset in
      // between read freed memory). Each Bagging call resizes it to the drawn count.
      if (tmp_subset_ == nullptr || is_change_dataset) {
        tmp_subset_.reset(new Dataset(bag_data_cnt));
        tmp_subset_->CopyFeatureMapperFrom(train_data_);
      }
      is_use_subset_ = true;
    } else if (was_use_subset) {
      tmp_subset_.reset();
    }
    // flag to not bagging first
    bag_data_cnt_ = num_data_;
  }

  bool IsHessianChange() const override {
    return true;
  }

  /*! \brief As on CUDA: the threshold is that of all rows, where the host takes one per thread's share of them. The
   *         device keeps nothing between rounds, so that there is no state to take over. */
  bool GetDeviceSampleSpec(int /*iter*/, DeviceSampleSpec* out) const override {
    if (is_use_subset_) {
      return false;
    }
    *out = DeviceSampleSpec();
    const double first_iter = std::floor(1.0 / config_->learning_rate);
    out->top_k = std::max<data_size_t>(1, static_cast<data_size_t>(num_data_ * config_->top_rate));
    out->other_k = static_cast<data_size_t>(num_data_ * config_->other_rate);
    if (first_iter > static_cast<double>(std::numeric_limits<int>::max()) || out->top_k >= num_data_ ||
        out->other_k >= num_data_ - out->top_k) {
      return false;
    }
    out->kind = DeviceSampleSpec::Kind::kGOSS;
    out->first_iter = static_cast<int>(first_iter);
    out->seed = config_->bagging_seed;
    return true;
  }

  void OnDeviceSample(int /*iter*/, data_size_t /*count*/) override {
    bag_data_cnt_ = num_data_;  // the host's last sample is not in use any more
  }

  bool SupportsCUDABagging() const override {
    #ifdef SCORE_T_USE_DOUBLE
    return false;
    #else
    return true;
    #endif  // SCORE_T_USE_DOUBLE
  }

 private:
#if defined(USE_CUDA) && !defined(SCORE_T_USE_DOUBLE)
  CUDAVector<uint32_t> cuda_goss_keys_;
  CUDAVector<uint32_t> cuda_goss_hist_;
  CUDAVector<uint32_t> cuda_goss_meta_;
#endif  // USE_CUDA && !SCORE_T_USE_DOUBLE
  data_size_t Helper(data_size_t start, data_size_t cnt, data_size_t* buffer, score_t* gradients, score_t* hessians) {
    if (cnt <= 0) {
      return 0;
    }
    std::vector<score_t> tmp_gradients(cnt, 0.0f);
    for (data_size_t i = 0; i < cnt; ++i) {
      for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
        size_t idx = static_cast<size_t>(cur_tree_id) * num_data_ + start + i;
        tmp_gradients[i] += std::fabs(gradients[idx] * hessians[idx]);
      }
    }
    // top_k/other_k are per partition (cnt rows), not global, matching LightGBM's GOSS.
    data_size_t top_k = static_cast<data_size_t>(cnt * config_->top_rate);
    data_size_t other_k = static_cast<data_size_t>(cnt * config_->other_rate);
    top_k = std::max(1, top_k);
    ArrayArgs<score_t>::ArgMaxAtK(&tmp_gradients, 0, static_cast<int>(tmp_gradients.size()), top_k - 1);
    score_t threshold = tmp_gradients[top_k - 1];

    score_t multiply = static_cast<score_t>(cnt - top_k) / other_k;
    data_size_t cur_left_cnt = 0;
    data_size_t cur_right_pos = cnt;
    data_size_t big_weight_cnt = 0;
    for (data_size_t i = 0; i < cnt; ++i) {
      auto cur_idx = start + i;
      // Recompute the row's weight: ArgMaxAtK reordered tmp_gradients, so
      // tmp_gradients[i] no longer belongs to row start + i.
      score_t grad = 0.0f;
      for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
        size_t idx = static_cast<size_t>(cur_tree_id) * num_data_ + cur_idx;
        grad += std::fabs(gradients[idx] * hessians[idx]);
      }
      if (grad >= threshold) {
        buffer[cur_left_cnt++] = cur_idx;
        ++big_weight_cnt;
      } else {
        data_size_t sampled = cur_left_cnt - big_weight_cnt;
        data_size_t rest_need = other_k - sampled;
        data_size_t rest_all = (cnt - i) - (top_k - big_weight_cnt);
        double prob = (rest_need) / static_cast<double>(rest_all);
        if (bagging_rands_[cur_idx / bagging_rand_block_].NextFloat() < prob) {
          buffer[cur_left_cnt++] = cur_idx;
          for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
            size_t idx = static_cast<size_t>(cur_tree_id) * num_data_ + cur_idx;
            gradients[idx] *= multiply;
            hessians[idx] *= multiply;
          }
        } else {
          buffer[--cur_right_pos] = cur_idx;
        }
      }
    }
    return cur_left_cnt;
  }
};

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_GOSS_HPP_
