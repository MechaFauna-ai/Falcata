/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_METRIC_FAIRNESS_METRIC_HPP_
#define FALCATA_SRC_METRIC_FAIRNESS_METRIC_HPP_

#include <Falcata/metric.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace Falcata {

/*!
 * \brief Group fairness disparity metrics evaluated across Dataset constraint_group strata
 *        at probability threshold fairness_threshold (lower is better; 0 = exact parity).
 */
class FairnessDisparityMetric : public Metric {
 public:
  enum class MetricKind : int {
    kFPRDiff = 0,
    kFNRDiff = 1,
    kEqualizedOddsDiff = 2,
    kDemographicParityDiff = 3,
  };

  explicit FairnessDisparityMetric(const Config& config,
                                   MetricKind kind = MetricKind::kFPRDiff,
                                   const char* name = "fpr_diff")
      : kind_(kind), threshold_(config.fairness_threshold) {
    name_.emplace_back(name);
  }

  ~FairnessDisparityMetric() override {}

  const std::vector<std::string>& GetName() const override { return name_; }

  double factor_to_bigger_better() const override { return -1.0; }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    metadata.CheckNoNaNLabels("metric", name_[0].c_str());
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();
    constraint_groups_ = metadata.constraint_groups();
    num_groups_ = metadata.num_constraint_groups();
    if (constraint_groups_ == nullptr || num_groups_ < 2) {
      Log::Fatal(
          "Fairness metric '%s' requires Dataset constraint_group metadata with at least 2 distinct groups "
          "(got %d).",
          name_[0].c_str(), num_groups_);
    }

    group_pos_mass_.assign(static_cast<size_t>(num_groups_), 0.0);
    group_neg_mass_.assign(static_cast<size_t>(num_groups_), 0.0);
    group_all_mass_.assign(static_cast<size_t>(num_groups_), 0.0);
    std::vector<data_size_t> counts(static_cast<size_t>(num_groups_), 0);
    for (data_size_t i = 0; i < num_data_; ++i) {
      const int32_t g = constraint_groups_[i];
      if (g < 0 || g >= num_groups_) {
        Log::Fatal("FairnessDisparityMetric: constraint_group[%d]=%d out of [0, %d)", i, g, num_groups_);
      }
      const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
      if (!std::isfinite(w) || w < 0.0) {
        Log::Fatal("FairnessDisparityMetric '%s': sample weight[%d]=%g must be finite and non-negative.",
                   name_[0].c_str(), i, w);
      }
      if (label_[i] > 0) {
        group_pos_mass_[static_cast<size_t>(g)] += w;
      } else {
        group_neg_mass_[static_cast<size_t>(g)] += w;
      }
      group_all_mass_[static_cast<size_t>(g)] += w;
      ++counts[static_cast<size_t>(g)];
    }
    group_offsets_.assign(static_cast<size_t>(num_groups_) + 1, 0);
    for (int32_t g = 0; g < num_groups_; ++g) {
      group_offsets_[static_cast<size_t>(g) + 1] =
          group_offsets_[static_cast<size_t>(g)] + counts[static_cast<size_t>(g)];
    }
    group_rows_.resize(static_cast<size_t>(num_data_));
    std::vector<data_size_t> cursor = group_offsets_;
    for (data_size_t i = 0; i < num_data_; ++i) {
      const size_t g = static_cast<size_t>(constraint_groups_[i]);
      group_rows_[static_cast<size_t>(cursor[g]++)] = i;
    }
  }

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override {
    std::vector<double> group_stats(static_cast<size_t>(num_groups_) * 3, 0.0);
    for (int32_t g = 0; g < num_groups_; ++g) {
      const data_size_t beg = group_offsets_[static_cast<size_t>(g)];
      const data_size_t end = group_offsets_[static_cast<size_t>(g) + 1];
      double neg_hit = 0.0;
      double pos_miss = 0.0;
      double all_hit = 0.0;
      for (data_size_t p = beg; p < end; ++p) {
        const data_size_t i = group_rows_[static_cast<size_t>(p)];
        double prob = score[i];
        if (objective != nullptr) {
          objective->ConvertOutput(&score[i], &prob);
        }
        const double pred = (prob >= threshold_) ? 1.0 : 0.0;
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
        if (label_[i] > 0) {
          pos_miss += w * (1.0 - pred);
        } else {
          neg_hit += w * pred;
        }
        all_hit += w * pred;
      }
      group_stats[static_cast<size_t>(g) * 3 + 0] = neg_hit;
      group_stats[static_cast<size_t>(g) * 3 + 1] = pos_miss;
      group_stats[static_cast<size_t>(g) * 3 + 2] = all_hit;
    }
    return {ComputeDisparityFromStats(group_stats)};
  }

 protected:
  double ComputeDisparityFromStats(const std::vector<double>& group_stats) const {
    auto max_min_diff = [&](int slot, const std::vector<double>& denom) -> double {
      double lo = std::numeric_limits<double>::infinity();
      double hi = -std::numeric_limits<double>::infinity();
      int active = 0;
      for (int32_t g = 0; g < num_groups_; ++g) {
        const double d = denom[static_cast<size_t>(g)];
        if (d > 0.0) {
          const double rate = group_stats[static_cast<size_t>(g) * 3 + static_cast<size_t>(slot)] / d;
          lo = std::min(lo, rate);
          hi = std::max(hi, rate);
          ++active;
        }
      }
      return (active >= 2) ? (hi - lo) : 0.0;
    };

    switch (kind_) {
      case MetricKind::kFPRDiff:
        return max_min_diff(0, group_neg_mass_);
      case MetricKind::kFNRDiff:
        return max_min_diff(1, group_pos_mass_);
      case MetricKind::kEqualizedOddsDiff:
        return std::max(max_min_diff(0, group_neg_mass_), max_min_diff(1, group_pos_mass_));
      case MetricKind::kDemographicParityDiff:
        return max_min_diff(2, group_all_mass_);
    }
    return 0.0;
  }

  MetricKind kind_;
  double threshold_ = 0.5;
  std::vector<std::string> name_;
  data_size_t num_data_ = 0;
  const label_t* label_ = nullptr;
  const label_t* weights_ = nullptr;
  const data_size_t* constraint_groups_ = nullptr;
  int32_t num_groups_ = 0;
  std::vector<double> group_pos_mass_;
  std::vector<double> group_neg_mass_;
  std::vector<double> group_all_mass_;
  std::vector<data_size_t> group_offsets_;
  std::vector<data_size_t> group_rows_;
};

class FPRDiffMetric : public FairnessDisparityMetric {
 public:
  explicit FPRDiffMetric(const Config& config)
      : FairnessDisparityMetric(config, MetricKind::kFPRDiff, "fpr_diff") {}
};

class FNRDiffMetric : public FairnessDisparityMetric {
 public:
  explicit FNRDiffMetric(const Config& config)
      : FairnessDisparityMetric(config, MetricKind::kFNRDiff, "fnr_diff") {}
};

class EqualizedOddsDiffMetric : public FairnessDisparityMetric {
 public:
  explicit EqualizedOddsDiffMetric(const Config& config)
      : FairnessDisparityMetric(config, MetricKind::kEqualizedOddsDiff, "equalized_odds_diff") {}
};

class DemographicParityDiffMetric : public FairnessDisparityMetric {
 public:
  explicit DemographicParityDiffMetric(const Config& config)
      : FairnessDisparityMetric(config, MetricKind::kDemographicParityDiff, "demographic_parity_diff") {}
};

}  // namespace Falcata

#endif  // FALCATA_SRC_METRIC_FAIRNESS_METRIC_HPP_
