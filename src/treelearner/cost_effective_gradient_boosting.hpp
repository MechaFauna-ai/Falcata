/*!
 * Copyright (c) 2019-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2019-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_COST_EFFECTIVE_GRADIENT_BOOSTING_HPP_
#define FALCATA_SRC_TREELEARNER_COST_EFFECTIVE_GRADIENT_BOOSTING_HPP_

#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/threading.h>

#include <vector>

#include "data_partition.hpp"
#include "serial_tree_learner.h"
#include "split_info.hpp"

namespace Falcata {

class CostEfficientGradientBoosting {
 public:
  explicit CostEfficientGradientBoosting(const SerialTreeLearner* tree_learner)
      : init_(false), num_data_(0), num_features_(0), tree_learner_(tree_learner) {}
  static bool IsEnable(const Config* config) {
    if (config == nullptr || config->cegb_tradeoff <= 0.0) {
      return false;
    }
    if (config->cegb_tradeoff >= 1.0f && config->cegb_penalty_split <= 0.0f &&
        config->cegb_penalty_feature_coupled.empty() &&
        config->cegb_penalty_feature_lazy.empty()) {
      return false;
    } else {
      return true;
    }
  }

  void SyncUsedFeatures(const std::vector<int>& used_real_features, bool reset_existing) {
    auto train_data = tree_learner_->train_data_;
    if (train_data == nullptr || !init_) {
      return;
    }
    if (reset_existing ||
        static_cast<int>(is_feature_used_in_split_.size()) != train_data->num_features()) {
      is_feature_used_in_split_.assign(train_data->num_features(), false);
    }
    for (int rf : used_real_features) {
      const int inner = train_data->InnerFeatureIndex(rf);
      if (inner >= 0 && inner < static_cast<int>(is_feature_used_in_split_.size())) {
        is_feature_used_in_split_[inner] = true;
      }
    }
  }

  void SaveHistory(std::vector<bool>* used_in_split, std::vector<uint32_t>* used_in_data) const {
    *used_in_split = is_feature_used_in_split_;
    *used_in_data = feature_used_in_data_;
  }

  void RestoreHistory(const std::vector<bool>& used_in_split, const std::vector<uint32_t>& used_in_data) {
    is_feature_used_in_split_ = used_in_split;
    feature_used_in_data_ = used_in_data;
  }

  void ResetForNewData() {
    init_ = false;
    num_data_ = 0;
    num_features_ = 0;
    feature_used_in_data_.clear();
    is_feature_used_in_split_.clear();
    cached_features_per_leaf_.clear();
    leaf_has_full_cache_.clear();
    Init();
  }

  void Init() {
    auto train_data = tree_learner_->train_data_;
    const size_t num_leaves = static_cast<size_t>(tree_learner_->config_->num_leaves);
    const size_t num_splits = num_leaves * train_data->num_features();
    const bool data_shape_changed =
        !init_ || num_data_ != tree_learner_->num_data_ || num_features_ != train_data->num_features();
    if (data_shape_changed) {
      splits_per_leaf_.resize(num_splits);
      is_feature_used_in_split_.assign(train_data->num_features(), false);
      cached_features_per_leaf_.assign(num_leaves, std::vector<int>());
      leaf_has_full_cache_.assign(num_leaves, 0);
    } else if (splits_per_leaf_.size() < num_splits) {
      // a reset_parameter that raised num_leaves calls Init() again: the per-leaf split cache must cover the new
      // leaves, which DeltaGain indexes by leaf (heap-buffer-overflow)
      splits_per_leaf_.resize(num_splits);
      if (cached_features_per_leaf_.size() < num_leaves) {
        cached_features_per_leaf_.resize(num_leaves);
      }
      if (leaf_has_full_cache_.size() < num_leaves) {
        leaf_has_full_cache_.resize(num_leaves, 0);
      }
    }

    if (!tree_learner_->config_->cegb_penalty_feature_coupled.empty() &&
        tree_learner_->config_->cegb_penalty_feature_coupled.size() !=
            static_cast<size_t>(train_data->num_total_features())) {
      Log::Fatal(
          "cegb_penalty_feature_coupled should be the same size as feature "
          "number.");
    }
    if (!tree_learner_->config_->cegb_penalty_feature_lazy.empty()) {
      if (tree_learner_->config_->cegb_penalty_feature_lazy.size() !=
          static_cast<size_t>(train_data->num_total_features())) {
        Log::Fatal(
            "cegb_penalty_feature_lazy should be the same size as feature "
            "number.");
      }
      if (data_shape_changed || feature_used_in_data_.empty()) {
        feature_used_in_data_ = Common::EmptyBitset(static_cast<size_t>(train_data->num_features()) *
                                                    static_cast<size_t>(tree_learner_->num_data_));
      }
    }
    num_data_ = tree_learner_->num_data_;
    num_features_ = train_data->num_features();
    init_ = true;
  }

  void BeforeTrain() {
    // clear the splits in splits_per_leaf_
    Threading::For<size_t>(0, splits_per_leaf_.size(), 1024,
      [this] (int /*thread_index*/, size_t start, size_t end) {
      for (size_t i = start; i < end; ++i) {
        splits_per_leaf_[i].Reset();
      }
    });
    for (auto& feats : cached_features_per_leaf_) {
      feats.clear();
    }
    std::fill(leaf_has_full_cache_.begin(), leaf_has_full_cache_.end(), 0);
  }

  void ClearLeafSplits(int leaf_index) {
    if (leaf_index < 0 || static_cast<size_t>(leaf_index) >= cached_features_per_leaf_.size()) {
      return;
    }
    const size_t leaf = static_cast<size_t>(leaf_index);
    const size_t base = leaf * static_cast<size_t>(num_features_);
    if (leaf_has_full_cache_[leaf] != 0) {
      for (int f = 0; f < num_features_; ++f) {
        splits_per_leaf_[base + static_cast<size_t>(f)].Reset();
      }
      leaf_has_full_cache_[leaf] = 0;
      cached_features_per_leaf_[leaf].clear();
    } else if (!cached_features_per_leaf_[leaf].empty()) {
      for (int f : cached_features_per_leaf_[leaf]) {
        splits_per_leaf_[base + static_cast<size_t>(f)].Reset();
      }
      cached_features_per_leaf_[leaf].clear();
    }
  }

  void PrepareLeafFeatureList(int leaf_index, const std::vector<int>& features) {
    ClearLeafSplits(leaf_index);
    if (leaf_index >= 0 && static_cast<size_t>(leaf_index) < cached_features_per_leaf_.size()) {
      cached_features_per_leaf_[static_cast<size_t>(leaf_index)] = features;
    }
  }

  void MarkLeafFullCache(int leaf_index) {
    if (leaf_index >= 0 && static_cast<size_t>(leaf_index) < leaf_has_full_cache_.size()) {
      leaf_has_full_cache_[static_cast<size_t>(leaf_index)] = 1;
      cached_features_per_leaf_[static_cast<size_t>(leaf_index)].clear();
    }
  }

  double DeltaGain(int feature_index, int real_fidx, int leaf_index,
                   int num_data_in_leaf) const {
    auto config = tree_learner_->config_;
    if (config->cegb_tradeoff <= 0.0) {
      return 0.0;
    }
    double delta = 0.0;
    if (config->cegb_penalty_split > 0.0) {
      delta += config->cegb_tradeoff * config->cegb_penalty_split * num_data_in_leaf;
    }
    if (!config->cegb_penalty_feature_coupled.empty() &&
        !is_feature_used_in_split_[feature_index] &&
        config->cegb_penalty_feature_coupled[real_fidx] > 0.0) {
      delta += config->cegb_tradeoff *
               config->cegb_penalty_feature_coupled[real_fidx];
    }
    if (!config->cegb_penalty_feature_lazy.empty() &&
        config->cegb_penalty_feature_lazy[real_fidx] > 0.0) {
      delta += config->cegb_tradeoff *
               CalculateOndemandCosts(feature_index, real_fidx, leaf_index);
    }
    return delta;
  }

  void CacheSplitForLeaf(int feature_index, int leaf_index,
                         const SplitInfo& adjusted_split, bool is_feature_used) {
    auto& slot = splits_per_leaf_[static_cast<size_t>(leaf_index) *
                                      tree_learner_->train_data_->num_features() +
                                  feature_index];
    if (is_feature_used) {
      slot = adjusted_split;
    } else {
      slot.Reset();
    }
  }

  void UpdateLeafBestSplits(Tree* tree, int best_leaf,
                            const SplitInfo* best_split_info,
                            std::vector<SplitInfo>* best_split_per_leaf, int right_leaf) {
    auto config = tree_learner_->config_;
    auto train_data = tree_learner_->train_data_;
    const int inner_feature_index =
        train_data->InnerFeatureIndex(best_split_info->feature);
    auto& ref_best_split_per_leaf = *best_split_per_leaf;
    if (!config->cegb_penalty_feature_coupled.empty() &&
        !is_feature_used_in_split_[inner_feature_index]) {
      is_feature_used_in_split_[inner_feature_index] = true;
      const double coupled_restore =
          config->cegb_tradeoff *
          config->cegb_penalty_feature_coupled[best_split_info->feature];
      if (coupled_restore > 0.0) {
        for (int i = 0; i < tree->num_leaves(); ++i) {
          if (i == best_leaf) continue;
          auto split = &splits_per_leaf_[static_cast<size_t>(i) *
                                             train_data->num_features() +
                                         inner_feature_index];
          if (split->gain <= kMinScore) continue;
          split->gain += coupled_restore;
          // Avoid to update the leaf that cannot split
          if (ref_best_split_per_leaf[i].gain > kMinScore &&
              *split > ref_best_split_per_leaf[i]) {
            ref_best_split_per_leaf[i] = *split;
          }
        }
      }
    }
    if (best_leaf >= 0 &&
        static_cast<size_t>(best_leaf) < leaf_has_full_cache_.size() &&
        leaf_has_full_cache_[static_cast<size_t>(best_leaf)] == 0) {
      // By-node-only histogram search caches only the leaf's sampled mtry features; drop the
      // split parent's entries in O(mtry) so the reused left-child leaf index never retains
      // stale ancestor candidates if a coupled feature is later unlocked.
      ClearLeafSplits(best_leaf);
    }
    if (!config->cegb_penalty_feature_lazy.empty()) {
      // The proposed split has already partitioned the parent. Charge the
      // feature to both children, covering exactly the original parent rows.
      for (int leaf : {best_leaf, right_leaf}) {
        data_size_t cnt_leaf_data = 0;
        auto tmp_idx = tree_learner_->GetLeafDataIndices(
            leaf, &cnt_leaf_data);
        for (data_size_t i_input = 0; i_input < cnt_leaf_data; ++i_input) {
          int real_idx = tmp_idx[i_input];
          Common::InsertBitset(
              &feature_used_in_data_,
              static_cast<size_t>(train_data->num_data()) * inner_feature_index + real_idx);
        }
      }
    }
  }

 private:
  double CalculateOndemandCosts(int feature_index, int real_fidx,
                                int leaf_index) const {
    if (tree_learner_->config_->cegb_penalty_feature_lazy.empty()) {
      return 0.0f;
    }
    auto train_data = tree_learner_->train_data_;
    double penalty =
        tree_learner_->config_->cegb_penalty_feature_lazy[real_fidx];

    double total = 0.0f;
    data_size_t cnt_leaf_data = 0;
    auto tmp_idx = tree_learner_->GetLeafDataIndices(
        leaf_index, &cnt_leaf_data);

    for (data_size_t i_input = 0; i_input < cnt_leaf_data; ++i_input) {
      int real_idx = tmp_idx[i_input];
      if (Common::FindInBitset(
              feature_used_in_data_.data(), feature_used_in_data_.size(),
              static_cast<size_t>(train_data->num_data()) * feature_index + real_idx)) {
        continue;
      }
      total += penalty;
    }
    return total;
  }
  bool init_;
  data_size_t num_data_;
  int num_features_;
  const SerialTreeLearner* tree_learner_;
  std::vector<SplitInfo> splits_per_leaf_;
  std::vector<std::vector<int>> cached_features_per_leaf_;
  std::vector<uint8_t> leaf_has_full_cache_;
  std::vector<bool> is_feature_used_in_split_;
  std::vector<uint32_t> feature_used_in_data_;
};

}  // namespace Falcata

#endif  // FALCATA_SRC_TREELEARNER_COST_EFFECTIVE_GRADIENT_BOOSTING_HPP_
