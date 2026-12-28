/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_METRIC_MULTI_QUANTILE_METRIC_HPP_
#define FALCATA_SRC_METRIC_MULTI_QUANTILE_METRIC_HPP_

#include <Falcata/metric.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/label_mask.h>
#include <Falcata/utils/threading.h>

#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "../objective/label_mask_stats.hpp"
#include "../objective/multi_quantile_math.hpp"

namespace Falcata {

/*!
 * \brief Mean pinball (quantile) loss across all quantile levels for multi_quantile.
 *
 * Evaluates raw column-major score layout score[k * num_data + i] against scalar labels y_i:
 *   (1 / (K * sum_w)) * sum_i w_i * sum_k rho_{alpha_k}(y_i - score_{k, i})
 */
class MultiQuantileMetric : public Metric {
 public:
  explicit MultiQuantileMetric(const Config& config)
      : alphas_(config.quantile_alpha),
        deterministic_(config.deterministic) {
    if (alphas_.size() < 2) {
      Log::Fatal("metric=multi_quantile requires quantile_alpha with at least 2 levels in (0, 1).");
    }
    for (size_t k = 0; k < alphas_.size(); ++k) {
      if (!std::isfinite(alphas_[k]) || !(alphas_[k] > 0.0 && alphas_[k] < 1.0)) {
        Log::Fatal("metric=multi_quantile requires every quantile_alpha in (0, 1), got %g", alphas_[k]);
      }
    }
    name_.emplace_back("multi_quantile");
  }

  ~MultiQuantileMetric() override {}

  const std::vector<std::string>& GetName() const override { return name_; }

  double factor_to_bigger_better() const override { return -1.0; }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();
    if (weights_ == nullptr) {
      sum_weights_ = static_cast<double>(num_data_);
    } else {
      sum_weights_ = 0.0;
      for (data_size_t i = 0; i < num_data_; ++i) {
        if (!std::isfinite(weights_[i]) || weights_[i] < 0.0) {
          Log::Fatal("multi_quantile metric requires finite non-negative sample weights.");
        }
        sum_weights_ += static_cast<double>(weights_[i]);
      }
    }
    missing_ = metadata.label_missing();
    if (missing_ != nullptr) {
      sum_weights_ = SumLabelledWeights(missing_, weights_, 1, num_data_);
    }
  }

  std::vector<double> Eval(const double* score, const ObjectiveFunction*) const override {
    if (num_data_ <= 0 || sum_weights_ <= 0.0) {
      return std::vector<double>(1, std::numeric_limits<double>::quiet_NaN());
    }
    const int K = static_cast<int>(alphas_.size());
    const size_t n = static_cast<size_t>(num_data_);
    const double sum_loss = Threading::ParallelSum<data_size_t>(
        num_data_, deterministic_, [this, score, K, n](data_size_t i) {
          const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
          if (w == 0.0 || IsLabelMissing(missing_, static_cast<size_t>(i))) {
            return 0.0;
          }
          const double y = static_cast<double>(label_[i]);
          double row_loss = 0.0;
          for (int k = 0; k < K; ++k) {
            row_loss += PinballLossPointwise(y, score[static_cast<size_t>(k) * n + static_cast<size_t>(i)],
                                             alphas_[static_cast<size_t>(k)]);
          }
          return w * row_loss;
        });
    return std::vector<double>(1, sum_loss / (sum_weights_ * static_cast<double>(K)));
  }

 protected:
  data_size_t num_data_ = 0;
  const label_t* label_ = nullptr;
  const label_t* weights_ = nullptr;
  /*! \brief Bitmask of the rows whose label is NaN (left out), or nullptr */
  const uint32_t* missing_ = nullptr;
  double sum_weights_ = 0.0;
  std::vector<double> alphas_;
  bool deterministic_ = false;
  std::vector<std::string> name_;
};

}  // namespace Falcata

#endif  // FALCATA_SRC_METRIC_MULTI_QUANTILE_METRIC_HPP_
