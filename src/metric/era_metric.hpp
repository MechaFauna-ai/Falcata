/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_METRIC_ERA_METRIC_HPP_
#define FALCATA_SRC_METRIC_ERA_METRIC_HPP_

#include <Falcata/metric.h>
#include <Falcata/utils/label_mask.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace Falcata {

/*!
 * \brief Per-era Pearson correlation (``era_corr``) and per-era correlation Sharpe ratio
 *        (``era_sharpe``, using sample standard deviation ddof=1 per Numerai convention)
 *        evaluation metrics across ``Dataset.era`` strata (higher is better).
 *
 * Degeneracy policy:
 * - Eras with fewer than 2 rows, zero total weight, or constant labels over positive-weight
 *   rows are excluded from evaluation.
 * - Within any valid era, constant predictions (zero shifted std_e(score)) receive correlation 0.0.
 * - ``era_sharpe`` returns 0.0 when fewer than 2 valid eras exist or cross-era correlation
 *   sample standard deviation is <= 1e-12.
 */
class EraMetricBase : public Metric {
 public:
  enum class Kind : int {
    kEraCorr = 0,
    kEraSharpe = 1,
  };

  explicit EraMetricBase(const Config& config, Kind kind = Kind::kEraCorr, const char* name = "era_corr")
      : kind_(kind), num_target_(std::max(1, config.num_class)) {
    name_.emplace_back(name);
  }

  ~EraMetricBase() override {}

  const std::vector<std::string>& GetName() const override { return name_; }

  double factor_to_bigger_better() const override { return 1.0; }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    targets_.clear();
    if (num_target_ <= 1) {
      InitTarget(metadata, num_data, 0, false, nullptr);
      return;
    }
    num_data_ = num_data;
    if (metadata.label_size() != static_cast<size_t>(num_data) * static_cast<size_t>(num_target_)) {
      Log::Fatal("Metric '%s' with num_class=%d expects %zu label values (num_data * num_class), but got %zu.",
                 name_[0].c_str(), num_target_, static_cast<size_t>(num_data) * static_cast<size_t>(num_target_),
                 metadata.label_size());
    }
    for (int k = 0; k < num_target_; ++k) {
      targets_.push_back(NewTarget());
      targets_.back()->InitTarget(metadata, num_data, k, true, k > 0 ? targets_[0].get() : nullptr);
    }
    if (std::none_of(targets_.begin(), targets_.end(),
                     [](const std::unique_ptr<EraMetricBase>& target) { return target->HasValidEra(); })) {
      Log::Warning("Metric '%s': no target has an era with at least 2 labelled rows and non-constant labels, so its value "
                   "on this dataset is NaN, which early stopping ignores.", name_[0].c_str());
    }
  }

  /*!
   * \brief Per-era statistics of label column ``target``
   * \param allow_missing Rows without a label (NaN) count as rows of weight 0; otherwise NaN labels are rejected
   * \param first Another target of the same data, whose order of the rows by era is shared, or nullptr
   */
  virtual void InitTarget(const Metadata& metadata, data_size_t num_data, int target, bool allow_missing,
                          const EraMetricBase* first) {
    num_data_ = num_data;
    const size_t label_offset = static_cast<size_t>(target) * static_cast<size_t>(num_data);
    label_ = metadata.label() + label_offset;
    weights_ = metadata.weights();
    masked_weights_.clear();
    const uint32_t* missing = allow_missing ? metadata.label_missing() : nullptr;
    if (missing != nullptr) {
      masked_weights_.resize(static_cast<size_t>(num_data));
      for (data_size_t i = 0; i < num_data; ++i) {
        const label_t w = (weights_ != nullptr) ? weights_[i] : 1.0f;
        const bool is_missing = IsLabelMissing(missing, label_offset + static_cast<size_t>(i));
        if (!is_missing && !std::isfinite(label_[i])) {
          Log::Fatal("Metric '%s' requires finite labels (+/-inf detected).", name_[0].c_str());
        }
        masked_weights_[static_cast<size_t>(i)] = is_missing ? 0.0f : w;
      }
      weights_ = masked_weights_.data();
    }
    eras_ = metadata.eras();
    num_eras_ = metadata.num_eras();

    if (missing == nullptr && metadata.has_non_finite_label()) {
      Log::Fatal("Metric '%s' requires finite labels (NaN or +/-inf detected).", name_[0].c_str());
    }
    if (metadata.has_non_finite_weight()) {
      Log::Fatal("Metric '%s' requires finite sample weights (NaN or +/-inf detected).", name_[0].c_str());
    }
    if (eras_ == nullptr || num_eras_ < 1) {
      Log::Fatal("Metric '%s' requires Dataset era metadata (got %d eras).",
                 name_[0].c_str(), num_eras_);
    }

    std::vector<data_size_t> counts(static_cast<size_t>(num_eras_), 0);
    era_wsum_.assign(static_cast<size_t>(num_eras_), 0.0);
    for (data_size_t i = 0; i < num_data_; ++i) {
      const int32_t e = eras_[i];
      if (e < 0 || e >= num_eras_) {
        Log::Fatal("EraMetric '%s': era[%d]=%d out of [0, %d).", name_[0].c_str(), i, e, num_eras_);
      }
      // the Dataset stores an infinite label as +/-1e38
      if (missing != nullptr && std::fabs(label_[i]) >= 1e38f) {
        Log::Fatal("Metric '%s' requires finite labels (+/-inf at row %d).", name_[0].c_str(), i);
      }
      const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
      if (!std::isfinite(w) || w < 0.0) {
        Log::Fatal("EraMetric '%s': invalid sample weight %g at row %d.", name_[0].c_str(), w, i);
      }
      ++counts[static_cast<size_t>(e)];
      era_wsum_[static_cast<size_t>(e)] += w;
    }

    era_offsets_.assign(static_cast<size_t>(num_eras_) + 1, 0);
    for (int32_t e = 0; e < num_eras_; ++e) {
      era_offsets_[static_cast<size_t>(e) + 1] =
          era_offsets_[static_cast<size_t>(e)] + counts[static_cast<size_t>(e)];
    }
    if (first != nullptr) {
      era_rows_ = first->era_rows_;
    } else {
      auto era_rows = std::make_shared<std::vector<data_size_t>>(static_cast<size_t>(num_data_));
      std::vector<data_size_t> cursor = era_offsets_;
      for (data_size_t i = 0; i < num_data_; ++i) {
        const size_t e = static_cast<size_t>(eras_[i]);
        (*era_rows)[static_cast<size_t>(cursor[e]++)] = i;
      }
      era_rows_ = era_rows;
    }

    era_valid_.assign(static_cast<size_t>(num_eras_), 0u);
    era_ref_row_.assign(static_cast<size_t>(num_eras_), 0);
    y_hat_.assign(static_cast<size_t>(num_data_), 0.0);
    for (int32_t e = 0; e < num_eras_; ++e) {
      const double we = era_wsum_[static_cast<size_t>(e)];
      if (counts[static_cast<size_t>(e)] < 2 || !(we > 0.0)) continue;
      const data_size_t beg = era_offsets_[static_cast<size_t>(e)];
      const data_size_t end = era_offsets_[static_cast<size_t>(e) + 1];

      double y_min = std::numeric_limits<double>::infinity();
      double y_max = -std::numeric_limits<double>::infinity();
      double y_ref = 0.0;
      bool has_pos_w = false;
      for (data_size_t p = beg; p < end; ++p) {
        const data_size_t row = (*era_rows_)[static_cast<size_t>(p)];
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[row]) : 1.0;
        if (!(w > 0.0)) continue;
        const double y = static_cast<double>(label_[row]);
        if (!has_pos_w) {
          y_ref = y;
          era_ref_row_[static_cast<size_t>(e)] = row;
          has_pos_w = true;
        }
        if (y < y_min) y_min = y;
        if (y > y_max) y_max = y;
      }
      const double y_scale = std::max<double>(1.0, std::max<double>(std::fabs(y_min), std::fabs(y_max)));
      if (!has_pos_w || !(y_max - y_min > 1e-12 * y_scale)) continue;

      double sum_wdy_ref = 0.0;
      for (data_size_t p = beg; p < end; ++p) {
        const data_size_t row = (*era_rows_)[static_cast<size_t>(p)];
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[row]) : 1.0;
        if (!(w > 0.0)) continue;
        sum_wdy_ref += w * (static_cast<double>(label_[row]) - y_ref);
      }
      const double ym = y_ref + sum_wdy_ref / we;

      double var_acc = 0.0;
      for (data_size_t p = beg; p < end; ++p) {
        const data_size_t row = (*era_rows_)[static_cast<size_t>(p)];
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[row]) : 1.0;
        if (!(w > 0.0)) continue;
        const double dy = static_cast<double>(label_[row]) - ym;
        var_acc += w * dy * dy;
      }
      const double ystd = std::sqrt(std::max<double>(0.0, var_acc / we));
      if (ystd > 1e-12 * y_scale && std::isfinite(ystd)) {
        era_valid_[static_cast<size_t>(e)] = 1u;
        const double inv_ystd = 1.0 / ystd;
        for (data_size_t p = beg; p < end; ++p) {
          const data_size_t row = (*era_rows_)[static_cast<size_t>(p)];
          y_hat_[static_cast<size_t>(row)] = (static_cast<double>(label_[row]) - ym) * inv_ystd;
        }
      }
    }
  }

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override {
    if (num_target_ > 1) {
      return EvalTargets(score);
    }
    std::vector<double> corrs;
    corrs.reserve(static_cast<size_t>(num_eras_));
    for (int32_t e = 0; e < num_eras_; ++e) {
      if (era_valid_[static_cast<size_t>(e)] == 0u) continue;
      const data_size_t beg = era_offsets_[static_cast<size_t>(e)];
      const data_size_t end = era_offsets_[static_cast<size_t>(e) + 1];
      const double we = era_wsum_[static_cast<size_t>(e)];
      const double inv_we = 1.0 / we;
      const data_size_t ref_row = era_ref_row_[static_cast<size_t>(e)];
      double s_ref = score[ref_row];
      if (objective != nullptr) objective->ConvertOutput(&score[ref_row], &s_ref);
      double sum_wds_ref = 0.0;
      for (data_size_t p = beg; p < end; ++p) {
        const data_size_t row = (*era_rows_)[static_cast<size_t>(p)];
        double val = score[row];
        if (objective != nullptr) objective->ConvertOutput(&score[row], &val);
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[row]) : 1.0;
        sum_wds_ref += w * (val - s_ref);
      }
      const double dsm = sum_wds_ref / we;
      double sum_ds2 = 0.0;
      double sum_dsy = 0.0;
      for (data_size_t p = beg; p < end; ++p) {
        const data_size_t row = (*era_rows_)[static_cast<size_t>(p)];
        double val = score[row];
        if (objective != nullptr) objective->ConvertOutput(&score[row], &val);
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[row]) : 1.0;
        const double ds = (val - s_ref) - dsm;
        sum_ds2 += w * ds * ds;
        sum_dsy += w * ds * y_hat_[static_cast<size_t>(row)];
      }
      const double sstd = std::sqrt(std::max<double>(0.0, sum_ds2 * inv_we));
      const double r = (sstd > 0.0 && std::isfinite(sstd))
                           ? std::max<double>(-1.0, std::min<double>(1.0, (sum_dsy * inv_we) / sstd))
                           : 0.0;
      corrs.push_back(r);
    }

    return {ComputeScoreFromEraCorrs(corrs)};
  }

  /*! \brief At least one era has 2 labelled rows and non-constant labels */
  bool HasValidEra() const {
    return std::any_of(era_valid_.begin(), era_valid_.end(), [](uint8_t valid) { return valid != 0u; });
  }

 protected:
  /*! \brief A new metric of the same kind for a single label column */
  virtual std::unique_ptr<EraMetricBase> NewTarget() const {
    return std::unique_ptr<EraMetricBase>(new EraMetricBase(Config(), kind_, name_[0].c_str()));
  }

  /*!
   * \brief Multi-target training: the unweighted mean over the targets that have a valid era, NaN when none has.
   *        Config allows this for objectives without an output transform only.
   */
  std::vector<double> EvalTargets(const double* score) const {
    double sum = 0.0;
    int count = 0;
    for (int k = 0; k < num_target_; ++k) {
      const EraMetricBase* target = targets_[static_cast<size_t>(k)].get();
      if (target->HasValidEra()) {
        sum += target->Eval(score + static_cast<size_t>(k) * static_cast<size_t>(num_data_), nullptr)[0];
        ++count;
      }
    }
    return {count > 0 ? sum / count : std::numeric_limits<double>::quiet_NaN()};
  }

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
  /*! \brief Number of label columns; with more than one, ``targets_`` holds one metric per column */
  int num_target_ = 1;
  std::vector<std::unique_ptr<EraMetricBase>> targets_;
  /*! \brief Row weights with 0 where the label is missing; empty when no label is */
  std::vector<label_t> masked_weights_;
  std::vector<std::string> name_;
  data_size_t num_data_ = 0;
  const label_t* label_ = nullptr;
  const label_t* weights_ = nullptr;
  const data_size_t* eras_ = nullptr;
  int32_t num_eras_ = 0;
  std::vector<data_size_t> era_offsets_;
  /*! \brief The rows ordered by era, shared by the targets */
  std::shared_ptr<const std::vector<data_size_t>> era_rows_;
  std::vector<double> era_wsum_;
  std::vector<uint8_t> era_valid_;
  std::vector<data_size_t> era_ref_row_;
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
