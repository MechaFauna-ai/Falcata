/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_METRIC_DISTRIBUTIONAL_METRIC_HPP_
#define FALCATA_SRC_METRIC_DISTRIBUTIONAL_METRIC_HPP_

#include <Falcata/metric.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/threading.h>

#include <atomic>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "../objective/distributional_math.hpp"

namespace Falcata {

/*!
 * \brief Distributional NLL or CRPS evaluation metric for objective=distributional.
 */
class DistributionalMetric : public Metric {
 public:
  explicit DistributionalMetric(const Config& config, DistScoringRule rule = DistScoringRule::kNLL)
      : scoring_rule_(rule), deterministic_(config.deterministic) {
    if (!TryParseDistFamily(config.dist_family, &family_)) {
      Log::Fatal("Unknown dist_family '%s' for distributional metric.", config.dist_family.c_str());
    }
    if (scoring_rule_ == DistScoringRule::kCRPS && !DistFamilySupportsCRPS(family_)) {
      Log::Fatal("dist_crps metric is only supported for dist_family=normal or laplace (got %s).",
                 DistFamilyToString(family_));
    }
    num_params_ = DistFamilyNumParams(family_);
    name_.emplace_back((scoring_rule_ == DistScoringRule::kCRPS) ? "dist_crps" : "dist_nll");
  }

  void SetScoringRule(DistScoringRule rule) {
    scoring_rule_ = rule;
    if (scoring_rule_ == DistScoringRule::kCRPS && !DistFamilySupportsCRPS(family_)) {
      Log::Fatal("dist_crps metric is only supported for dist_family=normal or laplace (got %s).",
                 DistFamilyToString(family_));
    }
    name_.clear();
    name_.emplace_back((scoring_rule_ == DistScoringRule::kCRPS) ? "dist_crps" : "dist_nll");
  }

  ~DistributionalMetric() override {}

  const std::vector<std::string>& GetName() const override { return name_; }

  double factor_to_bigger_better() const override { return -1.0; }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();
    if (metadata.has_non_finite_label()) {
      Log::Fatal("distributional metric requires finite labels (NaN or +/-inf detected).");
    }
    if (metadata.has_non_finite_weight()) {
      Log::Fatal("distributional metric requires finite sample weights (NaN or +/-inf detected).");
    }
    if (weights_ == nullptr) {
      sum_weights_ = static_cast<double>(num_data_);
    } else {
      sum_weights_ = 0.0;
      for (data_size_t i = 0; i < num_data_; ++i) {
        if (!std::isfinite(weights_[i]) || weights_[i] < 0.0) {
          Log::Fatal("distributional metric requires finite non-negative sample weights.");
        }
        sum_weights_ += static_cast<double>(weights_[i]);
      }
    }
    for (data_size_t i = 0; i < num_data_; ++i) {
      const double y = static_cast<double>(label_[i]);
      if (!std::isfinite(y)) {
        Log::Fatal("distributional metric requires finite labels.");
      }
      if ((family_ == DistFamily::kLogNormal || family_ == DistFamily::kGamma) && !(y > 0.0)) {
        Log::Fatal("distributional metric with dist_family=%s requires strictly positive labels y > 0 (got %g).",
                   DistFamilyToString(family_), y);
      }
      if (family_ == DistFamily::kNegBin && (y < 0.0 || std::floor(y) != y)) {
        Log::Fatal("distributional metric with dist_family=negbin requires non-negative integer labels (got %g).", y);
      }
    }
  }

  std::vector<double> Eval(const double* score, const ObjectiveFunction*) const override {
    if (num_data_ <= 0 || sum_weights_ <= 0.0) {
      return std::vector<double>(1, std::numeric_limits<double>::quiet_NaN());
    }
    const size_t n = static_cast<size_t>(num_data_);
    const int k = num_params_;
    std::atomic<int> any_non_finite{0};
    double sum_loss = Threading::ParallelSum<data_size_t>(
        num_data_, deterministic_, [this, score, n, k, &any_non_finite](data_size_t i) {
          const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
          if (w == 0.0) {
            return 0.0;
          }
          double raw[3] = {0.0, 0.0, 0.0};
          for (int c = 0; c < k; ++c) {
            raw[c] = score[static_cast<size_t>(c) * n + static_cast<size_t>(i)];
          }
          const double y = static_cast<double>(label_[i]);
          const double loss = (scoring_rule_ == DistScoringRule::kCRPS)
                                  ? DistCRPSPointwise(family_, y, raw)
                                  : DistNLLPointwise(family_, y, raw);
          const double wl = w * loss;
          if (!std::isfinite(wl)) {
            any_non_finite.store(1, std::memory_order_relaxed);
            return 0.0;
          }
          return wl;
        });
    if (any_non_finite.load(std::memory_order_relaxed) != 0 || !std::isfinite(sum_loss)) {
      return std::vector<double>(1, std::numeric_limits<double>::quiet_NaN());
    }
    return std::vector<double>(1, sum_loss / sum_weights_);
  }

 protected:
  DistFamily family_ = DistFamily::kNormal;
  DistScoringRule scoring_rule_ = DistScoringRule::kNLL;
  int num_params_ = 2;
  data_size_t num_data_ = 0;
  const label_t* label_ = nullptr;
  const label_t* weights_ = nullptr;
  double sum_weights_ = 0.0;
  bool deterministic_ = false;
  std::vector<std::string> name_;
};

}  // namespace Falcata

#endif  // FALCATA_SRC_METRIC_DISTRIBUTIONAL_METRIC_HPP_
