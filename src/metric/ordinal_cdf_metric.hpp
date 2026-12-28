/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_METRIC_ORDINAL_CDF_METRIC_HPP_
#define FALCATA_SRC_METRIC_ORDINAL_CDF_METRIC_HPP_

#include <Falcata/metric.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/threading.h>

#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "../objective/ordinal_cdf_objective.hpp"

namespace Falcata {

/*!
 * \brief Metrics of objective=ordinal_cdf on raw column-major scores.
 *
 * ordinal_cdf: weighted mean over rows and thresholds of the binary log loss, the training loss.
 * ordinal_rmse: root of the weighted mean squared error of the expected value.
 * The interval widths come from the objective, so a validation set is scored with the widths of the training labels.
 */
template <bool IS_RMSE>
class OrdinalCDFMetric : public Metric {
 public:
  explicit OrdinalCDFMetric(const Config& config)
      : thresholds_(config.ordinal_thresholds), deterministic_(config.deterministic) {
    ValidateOrdinalThresholds(thresholds_);
    name_.emplace_back(IS_RMSE ? "ordinal_rmse" : "ordinal_cdf");
  }

  ~OrdinalCDFMetric() override {}

  const std::vector<std::string>& GetName() const override { return name_; }

  double factor_to_bigger_better() const override { return -1.0; }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();
    sum_weights_ = weights_ == nullptr ? static_cast<double>(num_data_) : 0.0;
    CheckOrdinalLabels(("metric=" + name_[0]).c_str(), metadata, num_data);
    for (data_size_t i = 0; weights_ != nullptr && i < num_data_; ++i) {
      sum_weights_ += static_cast<double>(weights_[i]);
    }
  }

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override {
    if (num_data_ <= 0 || sum_weights_ <= 0.0) {
      return std::vector<double>(1, std::numeric_limits<double>::quiet_NaN());
    }
    const OrdinalCDFLoss* ordinal = RequireObjective(objective);
    const int num_outputs = static_cast<int>(thresholds_.size());
    const size_t n = static_cast<size_t>(num_data_);
    const double sum = Threading::ParallelSum<data_size_t>(
        num_data_, deterministic_, [this, score, ordinal, num_outputs, n](data_size_t i) {
          const double w = weights_ != nullptr ? static_cast<double>(weights_[i]) : 1.0;
          const double y = static_cast<double>(label_[i]);
          if (!IS_RMSE) {
            double loss = 0.0;
            for (int k = 0; k < num_outputs; ++k) {
              loss += OrdinalLogLoss(score[static_cast<size_t>(k) * n + i], OrdinalTarget(y, thresholds_[k]));
            }
            return w * loss;
          }
          thread_local std::vector<double> row;
          row.resize(static_cast<size_t>(num_outputs));
          OrdinalConvertRow(score + i, n, row.data(), 1, num_outputs, ordinal->num_lower());
          const double diff = ordinal->ExpectedValue(row.data(), 1) - y;
          return w * diff * diff;
        });
    return std::vector<double>(1, Finish(sum));
  }

 protected:
  /*! \brief The objective, whose thresholds must be the metric's */
  const OrdinalCDFLoss* RequireObjective(const ObjectiveFunction* objective) const {
    const auto* ordinal = dynamic_cast<const OrdinalCDFLoss*>(objective);
    if (IS_RMSE && ordinal == nullptr) {
      Log::Fatal("metric=ordinal_rmse requires objective=ordinal_cdf");
    }
    if (ordinal != nullptr && ordinal->thresholds() != thresholds_) {
      Log::Fatal("metric=%s and the objective have different ordinal_thresholds", name_[0].c_str());
    }
    return ordinal;
  }

  double Finish(double sum) const {
    return IS_RMSE ? std::sqrt(sum / sum_weights_)
                    : sum / (sum_weights_ * static_cast<double>(thresholds_.size()));
  }

  data_size_t num_data_ = 0;
  const label_t* label_ = nullptr;
  const label_t* weights_ = nullptr;
  double sum_weights_ = 0.0;
  std::vector<double> thresholds_;
  bool deterministic_ = false;
  std::vector<std::string> name_;
};

using OrdinalLogLossMetric = OrdinalCDFMetric<false>;  // ordinal_cdf
using OrdinalRMSEMetric = OrdinalCDFMetric<true>;      // ordinal_rmse

}  // namespace Falcata

#endif  // FALCATA_SRC_METRIC_ORDINAL_CDF_METRIC_HPP_
