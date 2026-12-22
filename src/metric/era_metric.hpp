/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_METRIC_ERA_METRIC_HPP_
#define FALCATA_SRC_METRIC_ERA_METRIC_HPP_

#include <Falcata/metric.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace Falcata {

/*!
 * \brief Per-era Pearson correlation (``era_corr``) and per-era correlation Sharpe ratio
 *        (``era_sharpe``) evaluation metrics across ``Dataset.era`` strata (higher is better).
 */
class EraMetricBase : public Metric {
 public:
  enum class Kind : int {
    kEraCorr = 0,
    kEraSharpe = 1,
  };

  explicit EraMetricBase(const Config&, Kind kind = Kind::kEraCorr, const char* name = "era_corr") : kind_(kind) {
    name_.emplace_back(name);
  }

  ~EraMetricBase() override {}

  const std::vector<std::string>& GetName() const override { return name_; }

  double factor_to_bigger_better() const override { return 1.0; }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();
    eras_ = metadata.eras();
    num_eras_ = metadata.num_eras();

    if (eras_ == nullptr || num_eras_ < 1) {
      Log::Fatal("Metric '%s' requires Dataset era metadata (got %d eras).",
                 name_[0].c_str(), num_eras_);
    }

    std::vector<data_size_t> counts(static_cast<size_t>(num_eras_), 0);
    era_wsum_.assign(static_cast<size_t>(num_eras_), 0.0);
    std::vector<double> era_wy(static_cast<size_t>(num_eras_), 0.0);
    for (data_size_t i = 0; i < num_data_; ++i) {
      const int32_t e = eras_[i];
      if (e < 0 || e >= num_eras_) {
        Log::Fatal("EraMetric '%s': era[%d]=%d out of [0, %d).", name_[0].c_str(), i, e, num_eras_);
      }
      const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
      if (!std::isfinite(w) || w < 0.0) {
        Log::Fatal("EraMetric '%s': invalid sample weight %g at row %d.", name_[0].c_str(), w, i);
      }
      ++counts[static_cast<size_t>(e)];
      era_wsum_[static_cast<size_t>(e)] += w;
      era_wy[static_cast<size_t>(e)] += w * static_cast<double>(label_[i]);
    }

    era_offsets_.assign(static_cast<size_t>(num_eras_) + 1, 0);
    for (int32_t e = 0; e < num_eras_; ++e) {
      era_offsets_[static_cast<size_t>(e) + 1] =
          era_offsets_[static_cast<size_t>(e)] + counts[static_cast<size_t>(e)];
    }
    era_rows_.resize(static_cast<size_t>(num_data_));
    std::vector<data_size_t> cursor = era_offsets_;
    for (data_size_t i = 0; i < num_data_; ++i) {
      const size_t e = static_cast<size_t>(eras_[i]);
      era_rows_[static_cast<size_t>(cursor[e]++)] = i;
    }

    era_valid_.assign(static_cast<size_t>(num_eras_), 0u);
    y_hat_.assign(static_cast<size_t>(num_data_), 0.0);
    for (int32_t e = 0; e < num_eras_; ++e) {
      const double we = era_wsum_[static_cast<size_t>(e)];
      if (counts[static_cast<size_t>(e)] < 2 || !(we > 0.0)) continue;
      const double ym = era_wy[static_cast<size_t>(e)] / we;
      const data_size_t beg = era_offsets_[static_cast<size_t>(e)];
      const data_size_t end = era_offsets_[static_cast<size_t>(e) + 1];
      double var_acc = 0.0;
      for (data_size_t p = beg; p < end; ++p) {
        const data_size_t row = era_rows_[static_cast<size_t>(p)];
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[row]) : 1.0;
        const double dy = static_cast<double>(label_[row]) - ym;
        var_acc += w * dy * dy;
      }
      const double ystd = std::sqrt(std::max<double>(0.0, var_acc / we));
      if (ystd > 1e-12 && std::isfinite(ystd)) {
        era_valid_[static_cast<size_t>(e)] = 1u;
        const double inv_ystd = 1.0 / ystd;
        for (data_size_t p = beg; p < end; ++p) {
          const data_size_t row = era_rows_[static_cast<size_t>(p)];
          y_hat_[static_cast<size_t>(row)] = (static_cast<double>(label_[row]) - ym) * inv_ystd;
        }
      }
    }
  }

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override {
    std::vector<double> corrs;
    corrs.reserve(static_cast<size_t>(num_eras_));
    for (int32_t e = 0; e < num_eras_; ++e) {
      if (era_valid_[static_cast<size_t>(e)] == 0u) continue;
      const data_size_t beg = era_offsets_[static_cast<size_t>(e)];
      const data_size_t end = era_offsets_[static_cast<size_t>(e) + 1];
      const double inv_we = 1.0 / era_wsum_[static_cast<size_t>(e)];
      double sum_ws = 0.0;
      for (data_size_t p = beg; p < end; ++p) {
        const data_size_t row = era_rows_[static_cast<size_t>(p)];
        double val = score[row];
        if (objective != nullptr) objective->ConvertOutput(&score[row], &val);
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[row]) : 1.0;
        sum_ws += w * val;
      }
      const double sm = sum_ws * inv_we;
      double sum_ds2 = 0.0;
      double sum_dsy = 0.0;
      for (data_size_t p = beg; p < end; ++p) {
        const data_size_t row = era_rows_[static_cast<size_t>(p)];
        double val = score[row];
        if (objective != nullptr) objective->ConvertOutput(&score[row], &val);
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[row]) : 1.0;
        const double ds = val - sm;
        sum_ds2 += w * ds * ds;
        sum_dsy += w * ds * y_hat_[static_cast<size_t>(row)];
      }
      const double sstd = std::sqrt(std::max<double>(0.0, sum_ds2 * inv_we));
      const double r = (sstd > 1e-12) ? std::max<double>(-1.0, std::min<double>(1.0, (sum_dsy * inv_we) / sstd))
                                      : 0.0;
      corrs.push_back(r);
    }

    if (corrs.empty()) return {0.0};
    double sum_r = 0.0;
    for (double r : corrs) sum_r += r;
    const double mean_r = sum_r / static_cast<double>(corrs.size());
    if (kind_ == Kind::kEraCorr) return {mean_r};

    if (corrs.size() < 2) return {0.0};
    double var_r = 0.0;
    for (double r : corrs) {
      const double dr = r - mean_r;
      var_r += dr * dr;
    }
    const double std_r = std::sqrt(var_r / static_cast<double>(corrs.size() - 1));
    if (!(std_r > 1e-12)) return {0.0};
    return {mean_r / std_r};
  }

 protected:
  double ComputeScoreFromEraCorrs(const std::vector<double>& corrs) const {
    if (corrs.empty()) return 0.0;
    double sum_r = 0.0;
    for (double r : corrs) sum_r += r;
    const double mean_r = sum_r / static_cast<double>(corrs.size());
    if (kind_ == Kind::kEraCorr) return mean_r;
    if (corrs.size() < 2) return 0.0;
    double var_r = 0.0;
    for (double r : corrs) {
      const double dr = r - mean_r;
      var_r += dr * dr;
    }
    const double std_r = std::sqrt(var_r / static_cast<double>(corrs.size() - 1));
    if (!(std_r > 1e-12)) return 0.0;
    return mean_r / std_r;
  }

  Kind kind_;
  std::vector<std::string> name_;
  data_size_t num_data_ = 0;
  const label_t* label_ = nullptr;
  const label_t* weights_ = nullptr;
  const data_size_t* eras_ = nullptr;
  int32_t num_eras_ = 0;
  std::vector<data_size_t> era_offsets_;
  std::vector<data_size_t> era_rows_;
  std::vector<double> era_wsum_;
  std::vector<uint8_t> era_valid_;
  std::vector<double> y_hat_;
};

class EraCorrMetric : public EraMetricBase {
 public:
  explicit EraCorrMetric(const Config& config) : EraMetricBase(config, Kind::kEraCorr, "era_corr") {}
};

class EraSharpeMetric : public EraMetricBase {
 public:
  explicit EraSharpeMetric(const Config& config) : EraMetricBase(config, Kind::kEraSharpe, "era_sharpe") {}
};

}  // namespace Falcata

#endif  // FALCATA_SRC_METRIC_ERA_METRIC_HPP_
