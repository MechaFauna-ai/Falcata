/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_INPUT_CONTRIB_HPP_
#define FALCATA_SRC_BOOSTING_INPUT_CONTRIB_HPP_

#include <Falcata/boosting.h>
#include <Falcata/cat_ctr_pool.h>
#include <Falcata/feature_pool.h>
#include <Falcata/oblique_pool.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace Falcata {

/*!
 * \brief Folds the feature contributions of a model with embedded pools back onto the columns the caller passes in.
 *
 * The trees of such a model split on the input columns and on features the pools compute from them (target
 * statistics, pairwise interactions, group-by and row statistics, SVD components, oblique projections, missing-value
 * counts). TreeSHAP gives every one of those features a contribution. A computed feature's contribution is divided
 * over the columns it is computed from, with fixed shares that add up to 1, so the row's total does not change:
 *  - an oblique projection: in proportion to the absolute weight of each (standardized) column;
 *  - an SVD component: in proportion to the sum of |term weight * loading| over each column's indicator terms;
 *  - everything else: equal shares.
 * Pools chain (CatCTR -> FeaturePool -> ObliquePool), so a share of a computed feature is divided further.
 */
class InputContribMap {
 public:
  /*!
   * \param sources Optional: the caller computed the model's input columns itself, and input column c comes from columns
   *        sources[2c] and sources[2c + 1] (each gets half; the same column twice when there is one). The result is
   *        then over those columns.
   * \param num_sources Number of columns ``sources`` refers to
   */
  explicit InputContribMap(const Boosting* boosting, const int32_t* sources = nullptr, int32_t num_sources = 0) {
    const EmbeddedCatCTRPool* ctr = boosting->GetCatCTRPool();
    const EmbeddedFeaturePool* fp = boosting->GetFeaturePool();
    const EmbeddedObliquePool* ob = boosting->GetObliquePool();
    num_model_features_ = boosting->MaxFeatureIdx() + 1;
    num_input_features_ = boosting->ExpectedInputNumFeatures();
    num_model_inputs_ = num_input_features_;
    offsets_.push_back(0);
    for (int32_t c = 0; c < num_model_inputs_; ++c) {
      if (sources == nullptr) {
        Append({{c, 1.0}});
        continue;
      }
      const int32_t first = sources[2 * static_cast<size_t>(c)];
      const int32_t second = sources[2 * static_cast<size_t>(c) + 1];
      if (first < 0 || first >= num_sources || second < 0 || second >= num_sources) {
        Log::Fatal("Feature contributions: input column %d comes from columns %d and %d, expected values in [0, %d)", c,
                   first, second, num_sources);
      }
      Append({{first, 1.0}, {second, 1.0}});
    }
    if (sources != nullptr) {
      num_input_features_ = num_sources;
    }
    if (ctr != nullptr) {
      AddCatCTR(*ctr);
    }
    if (fp != nullptr) {
      AddFeaturePool(*fp);
    }
    if (ob != nullptr) {
      AddObliquePool(*ob);
    }
    if (static_cast<int32_t>(offsets_.size()) - 1 != num_model_features_) {
      Log::Fatal("Feature contributions: the embedded pools describe %d features, the model has %d",
                 static_cast<int32_t>(offsets_.size()) - 1, num_model_features_);
    }
  }

  int32_t num_model_features() const { return num_model_features_; }
  int32_t num_input_features() const { return num_input_features_; }
  /*! \brief the shares of model feature f are entries [offsets()[f], offsets()[f + 1]) of cols() and shares() */
  const std::vector<int64_t>& offsets() const { return offsets_; }
  const std::vector<int32_t>& cols() const { return cols_; }
  const std::vector<double>& shares() const { return shares_; }

  /*!
   * \brief out[0..num_input_features] += scale * (one output's contributions, folded); the last value of both is the
   *        expected value. FoldContribKernel (cuda_predictor.cu) does the same operations in the same order.
   * \param contrib num_model_features() + 1 contributions of one row and output
   */
  void AddFolded(const double* contrib, double scale, double* out) const {
    for (int32_t f = 0; f < num_model_features_; ++f) {
      const double v = contrib[f];
      if (v == 0.0) {
        continue;
      }
      for (int64_t t = offsets_[f]; t < offsets_[f + 1]; ++t) {
        out[cols_[t]] += scale * (v * shares_[t]);
      }
    }
    out[num_input_features_] += scale * contrib[num_model_features_];
  }

 private:
  using Terms = std::vector<std::pair<int32_t, double>>;

  /*! \brief append one feature as non-negative weights over earlier features (equal shares when they are all zero) */
  void Append(const Terms& sources) {
    double total = 0.0;
    for (const auto& s : sources) {
      total += s.second;
    }
    const bool equal = !(total > 0.0) || !std::isfinite(total);
    std::vector<std::pair<int32_t, double>> merged;
    const bool identity = static_cast<int32_t>(offsets_.size()) - 1 < num_model_inputs_;
    for (const auto& s : sources) {
      const double share = equal ? 1.0 / static_cast<double>(sources.size()) : s.second / total;
      if (identity) {
        merged.emplace_back(s.first, share);
      } else if (share > 0.0) {
        for (int64_t t = offsets_[s.first]; t < offsets_[s.first + 1]; ++t) {
          merged.emplace_back(cols_[t], share * shares_[t]);
        }
      }
    }
    std::sort(merged.begin(), merged.end());
    for (size_t i = 0; i < merged.size(); ++i) {
      if (i > 0 && merged[i].first == merged[i - 1].first) {
        shares_.back() += merged[i].second;
      } else {
        cols_.push_back(merged[i].first);
        shares_.push_back(merged[i].second);
      }
    }
    offsets_.push_back(static_cast<int64_t>(cols_.size()));
  }

  void AppendEqual(const std::vector<int32_t>& columns, int count) {
    Terms sources;
    for (const int32_t c : columns) {
      sources.emplace_back(c, 1.0);
    }
    for (int i = 0; i < count; ++i) {
      Append(sources);
    }
  }

  void AddCatCTR(const EmbeddedCatCTRPool& pool) {
    for (int32_t s = 0; s < pool.num_specs; ++s) {
      std::vector<int32_t> columns;
      if (pool.rsfc_spec_offsets.size() == static_cast<size_t>(pool.num_specs) + 1) {
        columns.assign(pool.rsfc_spec_cols.begin() + pool.rsfc_spec_offsets[s],
                       pool.rsfc_spec_cols.begin() + pool.rsfc_spec_offsets[s + 1]);
      }
      if (columns.empty()) {
        columns.push_back(pool.spec_col0[s]);
        if (pool.spec_col1[s] >= 0) {
          columns.push_back(pool.spec_col1[s]);
        }
      }
      AppendEqual(columns, pool.FeaturesPerSpec());
    }
  }

  void AddFeaturePool(const EmbeddedFeaturePool& pool) {
    for (int32_t k = 0; k < pool.num_interactions; ++k) {
      AppendEqual({pool.inter_col0[k], pool.inter_col1[k]}, 1);
    }
    for (int32_t g = 0; g < pool.num_groupby; ++g) {
      // the group's mean and standard deviation depend on the group column alone
      AppendEqual({pool.gb_cat_col[g]}, 2);
      AppendEqual({pool.gb_cat_col[g], pool.gb_num_col[g]}, pool.gb_features_per_spec - 2);
    }
    for (int32_t f = 0; f < pool.num_freq; ++f) {
      AppendEqual({pool.freq_col[f]}, 1);
    }
    if (!pool.row_bin_cols.empty()) {
      AppendEqual(pool.row_bin_cols, EmbeddedFeaturePool::kRowBinFeatures);
    }
    if (!pool.row_num_cols.empty()) {
      AppendEqual(pool.row_num_cols, EmbeddedFeaturePool::kRowNumFeatures);
    }
    for (int32_t r = 0; r < pool.svd_rank; ++r) {
      Terms sources;
      auto add_term = [&](int32_t column, size_t term) {
        sources.emplace_back(column, std::fabs(pool.svd_weights[term] *
                                               pool.svd_V[term * static_cast<size_t>(pool.svd_rank) + r]));
      };
      const size_t num_na = pool.svd_na_cols.size();
      for (size_t j = 0; j < num_na; ++j) {
        add_term(pool.svd_na_cols[j], j);
      }
      for (size_t j = 0; j < pool.svd_bin_cols.size(); ++j) {
        add_term(pool.svd_bin_cols[j], num_na + j);
      }
      for (size_t c = 0; c < pool.svd_cat_cols.size(); ++c) {
        for (int64_t t = pool.svd_cat_offsets[c]; t < pool.svd_cat_offsets[c + 1]; ++t) {
          add_term(pool.svd_cat_cols[c], static_cast<size_t>(pool.svd_cat_term_ids[t]));
        }
      }
      Append(sources);
    }
  }

  void AddObliquePool(const EmbeddedObliquePool& pool) {
    for (int32_t j = 0; j < pool.num_proj; ++j) {
      Terms sources;
      for (int64_t t = pool.proj_offsets[j]; t < pool.proj_offsets[j + 1]; ++t) {
        sources.emplace_back(pool.proj_cols[t], std::fabs(pool.proj_weights[t]));
      }
      if (sources.empty()) {
        sources.emplace_back(0, 1.0);  // a constant: no tree splits on it, so its contribution is 0
      }
      Append(sources);
    }
    if (pool.na_summary_blocks > 0) {
      const int32_t limit = pool.EffectiveNaRawLimit();
      std::vector<int32_t> all;
      std::vector<std::vector<int32_t>> blocks(static_cast<size_t>(pool.na_summary_blocks));
      for (int32_t c = 0; c < limit; ++c) {
        all.push_back(c);
        blocks[static_cast<size_t>((static_cast<int64_t>(c) * pool.na_summary_blocks) / limit)].push_back(c);
      }
      AppendEqual(all, 1);
      for (const auto& block : blocks) {
        AppendEqual(block.empty() ? all : block, 1);  // the count of an empty block is constant
      }
    }
  }

  int32_t num_model_features_ = 0;
  int32_t num_model_inputs_ = 0;    // the columns the model reads
  int32_t num_input_features_ = 0;  // the columns the contributions are folded onto
  std::vector<int64_t> offsets_;
  std::vector<int32_t> cols_;
  std::vector<double> shares_;
};

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_INPUT_CONTRIB_HPP_
