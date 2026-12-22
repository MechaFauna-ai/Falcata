/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_OBLIVIOUS_CEGB_HPP_
#define FALCATA_SRC_TREELEARNER_OBLIVIOUS_CEGB_HPP_

#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace Falcata {

/*!
 * \brief Shared CPU/CUDA CEGB & CatBoost-style feature penalty state for oblivious trees.
 *
 * Tracks:
 *  - \c cegb_penalty_feature_coupled (\c first_feature_use_penalties): paid once per forest
 *    on the first level split using a given real feature.
 *  - \c cegb_penalty_feature_lazy (\c per_object_feature_penalties): paid per active training
 *    object that has not yet paid for that real feature in any earlier tree or level.
 *  - \c cegb_penalty_split: paid per active training object for each level split.
 * All three terms are scaled by \c cegb_tradeoff (\c penalties_coefficient).
 */
class ObliviousCEGBState {
 public:
  ObliviousCEGBState() = default;

  static bool IsEnabled(const Config* config) {
    if (config == nullptr) return false;
    return config->cegb_penalty_split > 0.0 ||
           !config->cegb_penalty_feature_coupled.empty() ||
           !config->cegb_penalty_feature_lazy.empty();
  }

  bool IsActive() const { return active_; }
  bool HasLazy() const { return active_ && !lazy_.empty(); }
  bool IsConfiguredFor(const Dataset* ds, const Config* cfg) const {
    return configured_ && configured_ds_ == ds && configured_cfg_ == cfg &&
           num_data_ == (ds != nullptr ? ds->num_data() : 0) &&
           num_total_features_ == (ds != nullptr ? ds->num_total_features() : 0);
  }

  void Reset() {
    configured_ = false;
    active_ = false;
    configured_ds_ = nullptr;
    configured_cfg_ = nullptr;
    num_data_ = 0;
    num_total_features_ = 0;
    used_globally_.clear();
    lazy_feat_to_slot_.clear();
    lazy_row_used_.clear();
    lazy_total_unused_.clear();
    cur_tree_unused_.clear();
    cur_feature_penalty_.clear();
  }

  void Configure(const Config* config, const Dataset* train_data, bool preserve_history) {
    CHECK_NOTNULL(config);
    CHECK_NOTNULL(train_data);
    const int n_total_feats = train_data->num_total_features();
    const data_size_t n_data = train_data->num_data();
    const bool shape_changed =
        !configured_ || num_total_features_ != n_total_feats || num_data_ != n_data;

    if (!config->cegb_penalty_feature_coupled.empty() &&
        config->cegb_penalty_feature_coupled.size() != static_cast<size_t>(n_total_feats)) {
      Log::Fatal("cegb_penalty_feature_coupled should be the same size as feature number.");
    }
    if (!config->cegb_penalty_feature_lazy.empty() &&
        config->cegb_penalty_feature_lazy.size() != static_cast<size_t>(n_total_feats)) {
      Log::Fatal("cegb_penalty_feature_lazy should be the same size as feature number.");
    }

    tradeoff_ = config->cegb_tradeoff;
    penalty_split_ = config->cegb_penalty_split;
    coupled_ = config->cegb_penalty_feature_coupled;
    lazy_ = config->cegb_penalty_feature_lazy;
    active_ = IsEnabled(config);

    if (!preserve_history || shape_changed ||
        static_cast<int>(used_globally_.size()) != n_total_feats) {
      used_globally_.assign(static_cast<size_t>(std::max(0, n_total_feats)), 0u);
    }

    if (!active_ || lazy_.empty()) {
      lazy_feat_to_slot_.clear();
      lazy_row_used_.clear();
      lazy_total_unused_.clear();
      bitset_words_ = 0;
    } else {
      const size_t new_words = (static_cast<size_t>(std::max<data_size_t>(0, n_data)) + 63u) >> 6;
      const bool need_rebuild_lazy =
          !preserve_history || shape_changed || lazy_feat_to_slot_.size() != static_cast<size_t>(n_total_feats);
      if (need_rebuild_lazy) {
        lazy_feat_to_slot_.assign(static_cast<size_t>(n_total_feats), -1);
        int num_slots = 0;
        for (int rf = 0; rf < n_total_feats; ++rf) {
          if (lazy_[static_cast<size_t>(rf)] > 0.0) {
            lazy_feat_to_slot_[static_cast<size_t>(rf)] = num_slots++;
          }
        }
        bitset_words_ = new_words;
        lazy_row_used_.assign(static_cast<size_t>(num_slots) * bitset_words_, 0ULL);
        lazy_total_unused_.assign(static_cast<size_t>(num_slots), n_data);
      } else {
        // Preserve existing bitsets for previously positive lazy features; allocate new slots if any were enabled.
        int existing_slots = static_cast<int>(lazy_total_unused_.size());
        std::vector<int> new_slots(static_cast<size_t>(n_total_feats), -1);
        int next_slot = existing_slots;
        for (int rf = 0; rf < n_total_feats; ++rf) {
          if (lazy_[static_cast<size_t>(rf)] > 0.0) {
            if (lazy_feat_to_slot_[static_cast<size_t>(rf)] >= 0) {
              new_slots[static_cast<size_t>(rf)] = lazy_feat_to_slot_[static_cast<size_t>(rf)];
            } else {
              new_slots[static_cast<size_t>(rf)] = next_slot++;
            }
          }
        }
        if (next_slot > existing_slots) {
          lazy_row_used_.resize(static_cast<size_t>(next_slot) * bitset_words_, 0ULL);
          lazy_total_unused_.resize(static_cast<size_t>(next_slot), n_data);
        }
        lazy_feat_to_slot_ = std::move(new_slots);
      }
    }

    cur_tree_unused_.assign(static_cast<size_t>(std::max(0, n_total_feats)), 0);
    cur_feature_penalty_.assign(static_cast<size_t>(std::max(0, n_total_feats)), 0.0);
    num_data_ = n_data;
    num_total_features_ = n_total_feats;
    configured_ds_ = train_data;
    configured_cfg_ = config;
    configured_ = true;
  }

  void BeginTree(const data_size_t* host_used_indices, data_size_t num_used_data) {
    if (!active_) return;
    cur_tree_num_used_ = num_used_data;
    const double split_pen = penalty_split_ * static_cast<double>(num_used_data);

    for (int rf = 0; rf < num_total_features_; ++rf) {
      data_size_t unused_cnt = 0;
      if (!lazy_feat_to_slot_.empty()) {
        const int slot = lazy_feat_to_slot_[static_cast<size_t>(rf)];
        if (slot >= 0) {
          const data_size_t tot_unused = lazy_total_unused_[static_cast<size_t>(slot)];
          if (tot_unused == 0) {
            unused_cnt = 0;
          } else if (host_used_indices == nullptr) {
            unused_cnt = tot_unused;
          } else {
            const uint64_t* bits =
                lazy_row_used_.data() + static_cast<size_t>(slot) * bitset_words_;
            for (data_size_t i = 0; i < num_used_data; ++i) {
              const data_size_t r = host_used_indices[i];
              if (r >= 0 && r < num_data_) {
                const uint64_t mask = 1ULL << (static_cast<uint32_t>(r) & 63u);
                if ((bits[static_cast<size_t>(r) >> 6] & mask) == 0ULL) {
                  ++unused_cnt;
                }
              }
            }
          }
        }
      }
      cur_tree_unused_[static_cast<size_t>(rf)] = unused_cnt;

      double p = split_pen;
      if (!coupled_.empty() && used_globally_[static_cast<size_t>(rf)] == 0u) {
        p += coupled_[static_cast<size_t>(rf)];
      }
      if (!lazy_.empty() && unused_cnt > 0) {
        p += lazy_[static_cast<size_t>(rf)] * static_cast<double>(unused_cnt);
      }
      cur_feature_penalty_[static_cast<size_t>(rf)] = tradeoff_ * p;
    }
  }

  inline double PenaltyForFeature(int real_feature) const {
    if (!active_ || real_feature < 0 || real_feature >= num_total_features_) {
      return 0.0;
    }
    return cur_feature_penalty_[static_cast<size_t>(real_feature)];
  }

  void OnSplitSelected(int real_feature, const data_size_t* host_used_indices, data_size_t num_used_data) {
    if (!active_ || real_feature < 0 || real_feature >= num_total_features_) {
      return;
    }
    used_globally_[static_cast<size_t>(real_feature)] = 1u;
    if (!lazy_feat_to_slot_.empty()) {
      const int slot = lazy_feat_to_slot_[static_cast<size_t>(real_feature)];
      if (slot >= 0 && cur_tree_unused_[static_cast<size_t>(real_feature)] > 0) {
        uint64_t* bits = lazy_row_used_.data() + static_cast<size_t>(slot) * bitset_words_;
        if (host_used_indices == nullptr) {
          std::fill(bits, bits + bitset_words_, ~0ULL);
          lazy_total_unused_[static_cast<size_t>(slot)] = 0;
        } else {
          data_size_t newly_marked = 0;
          for (data_size_t i = 0; i < num_used_data; ++i) {
            const data_size_t r = host_used_indices[i];
            if (r >= 0 && r < num_data_) {
              const size_t w = static_cast<size_t>(r) >> 6;
              const uint64_t mask = 1ULL << (static_cast<uint32_t>(r) & 63u);
              if ((bits[w] & mask) == 0ULL) {
                bits[w] |= mask;
                ++newly_marked;
              }
            }
          }
          lazy_total_unused_[static_cast<size_t>(slot)] =
              std::max<data_size_t>(0, lazy_total_unused_[static_cast<size_t>(slot)] - newly_marked);
        }
        cur_tree_unused_[static_cast<size_t>(real_feature)] = 0;
      }
    }
    // Subsequent levels in the same tree have already paid first-use and per-object costs for real_feature.
    cur_feature_penalty_[static_cast<size_t>(real_feature)] =
        tradeoff_ * penalty_split_ * static_cast<double>(cur_tree_num_used_);
  }

 private:
  bool configured_ = false;
  bool active_ = false;
  const Dataset* configured_ds_ = nullptr;
  const Config* configured_cfg_ = nullptr;
  double tradeoff_ = 1.0;
  double penalty_split_ = 0.0;
  data_size_t num_data_ = 0;
  data_size_t cur_tree_num_used_ = 0;
  int num_total_features_ = 0;
  size_t bitset_words_ = 0;

  std::vector<double> coupled_;
  std::vector<double> lazy_;
  std::vector<uint8_t> used_globally_;
  std::vector<int> lazy_feat_to_slot_;
  std::vector<uint64_t> lazy_row_used_;
  std::vector<data_size_t> lazy_total_unused_;
  std::vector<data_size_t> cur_tree_unused_;
  std::vector<double> cur_feature_penalty_;
};

}  // namespace Falcata

#endif  // FALCATA_SRC_TREELEARNER_OBLIVIOUS_CEGB_HPP_
