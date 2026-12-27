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
 *
 * Per-object row usage uses a 3-state representation per real feature:
 *  - \c kNeverUsed (-1): zero rows have paid for this feature (O(1) count = num_used_data, 0 bytes).
 *  - \c kAllUsed   (-2): all training rows have paid for this feature (O(1) count = 0, 0 bytes).
 *  - \c slot >= 0:       bitset index allocated lazily on first bagged split for that feature.
 * This keeps unbagged training at 0 bytes and bagged training proportional only to features
 * actually selected in splits, while preserving usage across \c reset_parameter transitions.
 */
class ObliviousCEGBState {
 public:
  static constexpr int kNeverUsed = -1;
  static constexpr int kAllUsed = -2;

  struct Snapshot {
    bool valid = false;
    data_size_t num_data = 0;
    int num_total_features = 0;
    size_t bitset_words = 0;
    std::vector<uint8_t> used_globally;
    std::vector<int> lazy_state;
    std::vector<uint64_t> lazy_row_used;
    std::vector<data_size_t> lazy_total_unused;
  };

  ObliviousCEGBState() = default;

  static bool IsEnabled(const Config* config) {
    if (config == nullptr || config->cegb_tradeoff <= 0.0) {
      return false;
    }
    if (config->cegb_penalty_split > 0.0) {
      return true;
    }
    for (double v : config->cegb_penalty_feature_coupled) {
      if (v > 0.0) return true;
    }
    for (double v : config->cegb_penalty_feature_lazy) {
      if (v > 0.0) return true;
    }
    return false;
  }

  static bool HasPenaltyConfig(const Config* config) {
    if (config == nullptr) return false;
    return config->cegb_penalty_split > 0.0 ||
           !config->cegb_penalty_feature_coupled.empty() ||
           !config->cegb_penalty_feature_lazy.empty();
  }

  bool IsActive() const { return active_; }
  bool HasLazy() const { return active_ && !lazy_.empty(); }
  bool TrackLazyHistory() const { return track_lazy_history_; }
  bool NeedsUsedIndicesForTree() const { return active_ && track_lazy_history_; }
  bool IsConfiguredFor(const Dataset* ds, const Config* cfg) const {
    return configured_ && configured_ds_ == ds && configured_cfg_ == cfg &&
           num_data_ == (ds != nullptr ? ds->num_data() : 0) &&
           num_total_features_ == (ds != nullptr ? ds->num_total_features() : 0);
  }

  void Reset() {
    configured_ = false;
    active_ = false;
    track_lazy_history_ = false;
    configured_ds_ = nullptr;
    configured_cfg_ = nullptr;
    num_data_ = 0;
    num_total_features_ = 0;
    bitset_words_ = 0;
    coupled_.clear();
    lazy_.clear();
    used_globally_.clear();
    lazy_state_.clear();
    lazy_row_used_.clear();
    lazy_total_unused_.clear();
    cur_tree_unused_.clear();
    cur_feature_penalty_.clear();
  }

  void ClearHistory() {
    if (num_total_features_ > 0) {
      used_globally_.assign(static_cast<size_t>(num_total_features_), 0u);
      lazy_state_.assign(static_cast<size_t>(num_total_features_), kNeverUsed);
    } else {
      used_globally_.clear();
      lazy_state_.clear();
    }
    lazy_row_used_.clear();
    lazy_total_unused_.clear();
    cur_tree_unused_.assign(static_cast<size_t>(std::max(0, num_total_features_)), 0);
    cur_feature_penalty_.assign(static_cast<size_t>(std::max(0, num_total_features_)), 0.0);
  }

  Snapshot SaveSnapshot() const {
    Snapshot snap;
    if (!configured_ || num_total_features_ <= 0) {
      return snap;
    }
    snap.valid = true;
    snap.num_data = num_data_;
    snap.num_total_features = num_total_features_;
    snap.bitset_words = bitset_words_;
    snap.used_globally = used_globally_;
    snap.lazy_state = lazy_state_;
    snap.lazy_row_used = lazy_row_used_;
    snap.lazy_total_unused = lazy_total_unused_;
    return snap;
  }

  void RestoreSnapshot(const Snapshot& snap) {
    if (!snap.valid || !configured_ ||
        snap.num_data != num_data_ || snap.num_total_features != num_total_features_) {
      ClearHistory();
      return;
    }
    bitset_words_ = snap.bitset_words;
    used_globally_ = snap.used_globally;
    lazy_state_ = snap.lazy_state;
    lazy_row_used_ = snap.lazy_row_used;
    lazy_total_unused_ = snap.lazy_total_unused;
  }

  void SyncUsedFeatures(const std::vector<int>& used_real_features, bool reset_existing) {
    if (!configured_ || num_total_features_ <= 0) {
      return;
    }
    if (reset_existing || static_cast<int>(used_globally_.size()) != num_total_features_) {
      used_globally_.assign(static_cast<size_t>(num_total_features_), 0u);
    }
    for (int rf : used_real_features) {
      if (rf >= 0 && rf < num_total_features_) {
        used_globally_[static_cast<size_t>(rf)] = 1u;
      }
    }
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
    const size_t new_words = (static_cast<size_t>(std::max<data_size_t>(0, n_data)) + 63u) >> 6;

    if (!preserve_history || shape_changed ||
        static_cast<int>(used_globally_.size()) != n_total_feats) {
      used_globally_.assign(static_cast<size_t>(std::max(0, n_total_feats)), 0u);
    }

    const bool had_lazy_history =
        preserve_history && !shape_changed &&
        static_cast<int>(lazy_state_.size()) == n_total_feats &&
        bitset_words_ == new_words;
    track_lazy_history_ = !lazy_.empty() || (had_lazy_history && track_lazy_history_);

    if (!had_lazy_history) {
      lazy_state_.assign(static_cast<size_t>(std::max(0, n_total_feats)), kNeverUsed);
      lazy_row_used_.clear();
      lazy_total_unused_.clear();
      bitset_words_ = new_words;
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
    if (!active_ || tradeoff_ <= 0.0) {
      if (!cur_feature_penalty_.empty()) {
        std::fill(cur_feature_penalty_.begin(), cur_feature_penalty_.end(), 0.0);
      }
      return;
    }
    cur_tree_num_used_ = num_used_data;
    const double scaled_split_pen =
        (penalty_split_ > 0.0) ? (tradeoff_ * penalty_split_ * static_cast<double>(num_used_data)) : 0.0;

    for (int rf = 0; rf < num_total_features_; ++rf) {
      const size_t rf_u = static_cast<size_t>(rf);
      data_size_t unused_cnt = 0;
      const double lazy_pen_rf = (!lazy_.empty()) ? lazy_[rf_u] : 0.0;
      if (lazy_pen_rf > 0.0) {
        const int st = (rf_u < lazy_state_.size()) ? lazy_state_[rf_u] : kNeverUsed;
        if (st == kNeverUsed) {
          unused_cnt = num_used_data;
        } else if (st == kAllUsed) {
          unused_cnt = 0;
        } else if (st >= 0) {
          const data_size_t tot_unused = lazy_total_unused_[static_cast<size_t>(st)];
          if (tot_unused == 0) {
            unused_cnt = 0;
          } else if (host_used_indices == nullptr) {
            unused_cnt = tot_unused;
          } else {
            const uint64_t* bits =
                lazy_row_used_.data() + static_cast<size_t>(st) * bitset_words_;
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
      cur_tree_unused_[rf_u] = unused_cnt;

      double total_pen = scaled_split_pen;
      if (!coupled_.empty() && used_globally_[rf_u] == 0u && coupled_[rf_u] > 0.0) {
        total_pen += tradeoff_ * coupled_[rf_u];
      }
      if (lazy_pen_rf > 0.0 && unused_cnt > 0) {
        total_pen += tradeoff_ * lazy_pen_rf * static_cast<double>(unused_cnt);
      }
      cur_feature_penalty_[rf_u] = total_pen;
    }
  }

  const std::vector<data_size_t>& cur_tree_unused() const { return cur_tree_unused_; }

  void SyncGlobalCounts(data_size_t global_num_used, const data_size_t* global_unused) {
    if (!active_ || tradeoff_ <= 0.0) {
      return;
    }
    cur_tree_num_used_ = global_num_used;
    const double scaled_split_pen =
        (penalty_split_ > 0.0) ? (tradeoff_ * penalty_split_ * static_cast<double>(global_num_used)) : 0.0;
    for (int rf = 0; rf < num_total_features_; ++rf) {
      const size_t rf_u = static_cast<size_t>(rf);
      const data_size_t unused_cnt = (global_unused != nullptr) ? global_unused[rf_u] : cur_tree_unused_[rf_u];
      cur_tree_unused_[rf_u] = unused_cnt;
      double total_pen = scaled_split_pen;
      if (!coupled_.empty() && used_globally_[rf_u] == 0u && coupled_[rf_u] > 0.0) {
        total_pen += tradeoff_ * coupled_[rf_u];
      }
      const double lazy_pen_rf = (!lazy_.empty()) ? lazy_[rf_u] : 0.0;
      if (lazy_pen_rf > 0.0 && unused_cnt > 0) {
        total_pen += tradeoff_ * lazy_pen_rf * static_cast<double>(unused_cnt);
      }
      cur_feature_penalty_[rf_u] = total_pen;
    }
  }

  inline double PenaltyForFeature(int real_feature) const {
    if (!active_ || tradeoff_ <= 0.0 || real_feature < 0 || real_feature >= num_total_features_) {
      return 0.0;
    }
    return cur_feature_penalty_[static_cast<size_t>(real_feature)];
  }

  void OnSplitSelected(int real_feature, const data_size_t* host_used_indices, data_size_t num_used_data) {
    if (!configured_ || real_feature < 0 || real_feature >= num_total_features_) {
      return;
    }
    const size_t rf_u = static_cast<size_t>(real_feature);
    used_globally_[rf_u] = 1u;

    if (track_lazy_history_ && rf_u < lazy_state_.size()) {
      int st = lazy_state_[rf_u];
      if (st != kAllUsed) {
        if (host_used_indices == nullptr) {
          // Full dataset used in this tree: all rows have now paid for this feature.
          if (st >= 0) {
            uint64_t* bits = lazy_row_used_.data() + static_cast<size_t>(st) * bitset_words_;
            std::fill(bits, bits + bitset_words_, ~0ULL);
            lazy_total_unused_[static_cast<size_t>(st)] = 0;
          }
          lazy_state_[rf_u] = kAllUsed;
        } else {
          if (st == kNeverUsed) {
            st = static_cast<int>(lazy_total_unused_.size());
            lazy_state_[rf_u] = st;
            lazy_row_used_.resize(static_cast<size_t>(st + 1) * bitset_words_, 0ULL);
            lazy_total_unused_.push_back(num_data_);
          }
          uint64_t* bits = lazy_row_used_.data() + static_cast<size_t>(st) * bitset_words_;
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
          const data_size_t remaining =
              std::max<data_size_t>(0, lazy_total_unused_[static_cast<size_t>(st)] - newly_marked);
          lazy_total_unused_[static_cast<size_t>(st)] = remaining;
          if (remaining == 0) {
            lazy_state_[rf_u] = kAllUsed;
          }
        }
      }
      if (rf_u < cur_tree_unused_.size()) {
        cur_tree_unused_[rf_u] = 0;
      }
    }

    if (active_ && rf_u < cur_feature_penalty_.size()) {
      // Subsequent levels in the same tree have already paid first-use and per-object costs for real_feature.
      cur_feature_penalty_[rf_u] =
          (tradeoff_ > 0.0 && penalty_split_ > 0.0)
              ? (tradeoff_ * penalty_split_ * static_cast<double>(cur_tree_num_used_))
              : 0.0;
    }
  }

 private:
  bool configured_ = false;
  bool active_ = false;
  bool track_lazy_history_ = false;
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
  std::vector<int> lazy_state_;
  std::vector<uint64_t> lazy_row_used_;
  std::vector<data_size_t> lazy_total_unused_;
  std::vector<data_size_t> cur_tree_unused_;
  std::vector<double> cur_feature_penalty_;
};

}  // namespace Falcata

#endif  // FALCATA_SRC_TREELEARNER_OBLIVIOUS_CEGB_HPP_
