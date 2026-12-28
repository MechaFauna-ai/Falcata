/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_METRIC_RMSE_WITH_UNCERTAINTY_METRIC_HPP_
#define FALCATA_SRC_METRIC_RMSE_WITH_UNCERTAINTY_METRIC_HPP_

#include <Falcata/metric.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/threading.h>

#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "../objective/rmse_with_uncertainty_math.hpp"

namespace Falcata {

/*!
 * \brief Gaussian negative log-likelihood metric for rmse_with_uncertainty.
 *
 * Expects raw column-major score layout [0..num_data-1] = mu,
 * [num_data..2*num_data-1] = log_std, and evaluates weighted mean:
 *   0.5 * (y - mu)^2 * exp(-2 * clamp(log_std)) + clamp(log_std) + 0.5 * log(2*pi)
 */
class RMSEWithUncertaintyMetric : public Metric {
 public:
  explicit RMSEWithUncertaintyMetric(const Config& config)
      : deterministic_(config.deterministic) {
    name_.emplace_back("rmse_with_uncertainty");
  }

  ~RMSEWithUncertaintyMetric() override {}

  const std::vector<std::string>& GetName() const override { return name_; }

  double factor_to_bigger_better() const override { return -1.0; }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    metadata.CheckNoNaNLabels("metric", "rmse_with_uncertainty");
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();
    if (weights_ == nullptr) {
      sum_weights_ = static_cast<double>(num_data_);
    } else {
      sum_weights_ = 0.0;
      for (data_size_t i = 0; i < num_data_; ++i) {
        if (!std::isfinite(weights_[i]) || weights_[i] < 0.0) {
          Log::Fatal("rmse_with_uncertainty metric requires finite non-negative sample weights.");
        }
        sum_weights_ += static_cast<double>(weights_[i]);
      }
    }
  }

  std::vector<double> Eval(const double* score, const ObjectiveFunction*) const override {
    if (num_data_ <= 0 || sum_weights_ <= 0.0) {
      return std::vector<double>(1, std::numeric_limits<double>::quiet_NaN());
    }
    const size_t n = static_cast<size_t>(num_data_);
    const double* mu_score = score;
    const double* s_score = score + n;
    const double sum_loss = Threading::ParallelSum<data_size_t>(
        num_data_, deterministic_, [this, mu_score, s_score](data_size_t i) {
          const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
          if (w == 0.0) {
            return 0.0;
          }
          return w * GaussianNLLPointwise(static_cast<double>(label_[i]), mu_score[i], s_score[i]);
        });
    return std::vector<double>(1, sum_loss / sum_weights_);
  }

 protected:
  data_size_t num_data_ = 0;
  const label_t* label_ = nullptr;
  const label_t* weights_ = nullptr;
  double sum_weights_ = 0.0;
  bool deterministic_ = false;
  std::vector<std::string> name_;
};

}  // namespace Falcata

#endif  // FALCATA_SRC_METRIC_RMSE_WITH_UNCERTAINTY_METRIC_HPP_
