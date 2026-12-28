/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_METRIC_SURVIVAL_METRIC_HPP_
#define FALCATA_SRC_METRIC_SURVIVAL_METRIC_HPP_

#include <Falcata/metric.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "../objective/survival_aft_math.hpp"
#include "../objective/survival_objective.hpp"

#ifdef USE_METAL
#include "../boosting/metal/metal_boosting_ops.hpp"
#endif  // USE_METAL

namespace Falcata {

/*!
 * \brief Negative log-likelihood metric for Accelerated Failure Time (survival_aft).
 */
class AFTNLLMetric : public Metric {
 public:
  explicit AFTNLLMetric(const Config& config)
      : dist_(ParseAFTDist(config.aft_loss_distribution)),
        scale_(config.aft_loss_distribution_scale) {
    #ifdef USE_METAL
    use_metal_ = (config.device_type == std::string("metal"));
    #endif  // USE_METAL
    ValidateAFTScale(scale_);
    name_.push_back("aft_nll");
  }

  ~AFTNLLMetric() override {}

  const std::vector<std::string>& GetName() const override { return name_; }

  double factor_to_bigger_better() const override { return -1.0; }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    metadata.CheckNoNaNLabels("metric", "aft_nll");
    num_data_ = num_data;
    label_ = metadata.label();
    label_upper_bound_ = metadata.label_upper_bound();
    weights_ = metadata.weights();
    ValidateAFTLabels(label_, label_upper_bound_, num_data_, "aft_nll");
    ValidateSurvivalWeights(weights_, num_data_, "aft_nll");
    if (weights_ == nullptr) {
      sum_weights_ = static_cast<double>(num_data_);
    } else {
      sum_weights_ = 0.0;
      for (data_size_t i = 0; i < num_data_; ++i) {
        sum_weights_ += static_cast<double>(weights_[i]);
      }
    }
  }

  std::vector<double> Eval(const double* score, const ObjectiveFunction*) const override {
    if (num_data_ <= 0 || sum_weights_ <= 0.0) {
      return {0.0};
    }
    #ifdef USE_METAL
    if (use_metal_) {
      double metal_sum_loss = 0.0;
      bool metal_has_nf = false;
      if (metal::MetalSurvivalAFTNLL(num_data_, static_cast<int>(dist_), scale_, score,
                                     label_, label_upper_bound_, weights_,
                                     &metal_sum_loss, &metal_has_nf)) {
        if (metal_has_nf) {
          return {std::numeric_limits<double>::quiet_NaN()};
        }
        return {metal_sum_loss / sum_weights_};
      }
    }
    #endif  // USE_METAL
    double sum_loss = 0.0;
    int has_nonfinite = 0;
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) reduction(+:sum_loss) reduction(|:has_nonfinite)
    for (data_size_t i = 0; i < num_data_; ++i) {
      const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
      if (w == 0.0) {
        continue;
      }
      const double s = score[i];
      if (!std::isfinite(s)) {
        has_nonfinite = 1;
        continue;
      }
      double y_lo = 0.0;
      double y_hi = 0.0;
      ResolveAFTBounds(label_, label_upper_bound_, i, &y_lo, &y_hi);
      const double loss = AFTLossValue(dist_, scale_, y_lo, y_hi, s);
      sum_loss += w * loss;
    }
    if (has_nonfinite) {
      return {std::numeric_limits<double>::quiet_NaN()};
    }
    return {sum_loss / sum_weights_};
  }

 protected:
  data_size_t num_data_ = 0;
  const label_t* label_ = nullptr;
  const label_t* label_upper_bound_ = nullptr;
  const label_t* weights_ = nullptr;
  double sum_weights_ = 0.0;
  AFTDistType dist_;
  double scale_;
  std::vector<std::string> name_;
  #ifdef USE_METAL
  bool use_metal_ = false;
  #endif  // USE_METAL
};

/*!
 * \brief Breslow negative partial log-likelihood metric for survival_cox.
 */
class CoxNLLMetric : public Metric {
 public:
  explicit CoxNLLMetric(const Config& config) {
    #ifdef USE_METAL
    use_metal_ = (config.device_type == std::string("metal"));
    #else
    (void)config;
    #endif  // USE_METAL
    name_.push_back("cox_nll");
  }

  ~CoxNLLMetric() override {
    #ifdef USE_METAL
    if (metal_cox_cache_id_ != 0) {
      metal::MetalCoxReleaseCache(metal_cox_cache_id_);
      metal_cox_cache_id_ = 0;
    }
    #endif  // USE_METAL
  }

  const std::vector<std::string>& GetName() const override { return name_; }

  double factor_to_bigger_better() const override { return -1.0; }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    #ifdef USE_METAL
    if (metal_cox_cache_id_ != 0) {
      metal::MetalCoxReleaseCache(metal_cox_cache_id_);
      metal_cox_cache_id_ = 0;
    }
    #endif  // USE_METAL
    metadata.CheckNoNaNLabels("metric", "cox_nll");
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();
    ValidateCoxLabels(label_, metadata.label_upper_bound(), num_data_, "cox_nll");
    ValidateSurvivalWeights(weights_, num_data_, "cox_nll");
    sort_order_.resize(static_cast<size_t>(num_data_));
    tie_first_.resize(static_cast<size_t>(num_data_));
    sorted_w_.resize(static_cast<size_t>(num_data_));
    sorted_event_w_.resize(static_cast<size_t>(num_data_));
    sum_event_w_ = 0.0;

    for (data_size_t i = 0; i < num_data_; ++i) {
      sort_order_[static_cast<size_t>(i)] = i;
    }
    std::stable_sort(sort_order_.begin(), sort_order_.end(), [this](data_size_t a, data_size_t b) {
      return std::fabs(static_cast<double>(label_[a])) < std::fabs(static_cast<double>(label_[b]));
    });
    for (data_size_t r = 0; r < num_data_; ++r) {
      const data_size_t row = sort_order_[static_cast<size_t>(r)];
      const double w = (weights_ != nullptr) ? static_cast<double>(weights_[row]) : 1.0;
      sorted_w_[static_cast<size_t>(r)] = w;
      const double ev_w = (label_[row] > 0.0f) ? w : 0.0;
      sorted_event_w_[static_cast<size_t>(r)] = ev_w;
      sum_event_w_ += ev_w;
    }
    data_size_t r = 0;
    while (r < num_data_) {
      const double t = std::fabs(static_cast<double>(label_[sort_order_[static_cast<size_t>(r)]]));
      data_size_t end = r;
      while (end + 1 < num_data_ &&
             std::fabs(static_cast<double>(label_[sort_order_[static_cast<size_t>(end + 1)]])) == t) {
        ++end;
      }
      for (data_size_t k = r; k <= end; ++k) {
        tie_first_[static_cast<size_t>(k)] = r;
      }
      r = end + 1;
    }
    #ifdef USE_METAL
    if (use_metal_) {
      metal_cox_cache_id_ = metal::MetalCoxAllocateCacheId();
    }
    #endif  // USE_METAL
  }

  std::vector<double> Eval(const double* score, const ObjectiveFunction*) const override {
    if (num_data_ <= 0 || sum_event_w_ <= 0.0) {
      return {0.0};
    }
    #ifdef USE_METAL
    if (use_metal_) {
      double metal_nll = 0.0;
      bool metal_has_nf = false;
      if (metal::MetalSurvivalCoxNLL(metal_cox_cache_id_, num_data_, score, weights_,
                                     sort_order_.data(), tie_first_.data(), sorted_w_.data(),
                                     sorted_event_w_.data(), &metal_nll, &metal_has_nf)) {
        if (metal_has_nf) {
          return {std::numeric_limits<double>::quiet_NaN()};
        }
        return {metal_nll / sum_event_w_};
      }
    }
    #endif  // USE_METAL
    double s_max = -std::numeric_limits<double>::infinity();
    for (data_size_t i = 0; i < num_data_; ++i) {
      const double s = score[i];
      if (!std::isfinite(s)) {
        return {std::numeric_limits<double>::quiet_NaN()};
      }
      const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
      if (w > 0.0 && s > s_max) {
        s_max = s;
      }
    }
    if (!std::isfinite(s_max)) {
      s_max = 0.0;
    }
    std::vector<double> risk_sum(static_cast<size_t>(num_data_), 0.0);
    double running = 0.0;
    for (data_size_t r = num_data_ - 1; r >= 0; --r) {
      const double w = sorted_w_[static_cast<size_t>(r)];
      double es = 0.0;
      if (w > 0.0) {
        const data_size_t row = sort_order_[static_cast<size_t>(r)];
        const double shifted = score[row] - s_max;
        es = (shifted < -745.0) ? 0.0 : (w * std::exp(shifted));
      }
      running += es;
      risk_sum[static_cast<size_t>(r)] = running;
    }
    double nll = 0.0;
    for (data_size_t r = 0; r < num_data_; ++r) {
      const double ev_w = sorted_event_w_[static_cast<size_t>(r)];
      if (ev_w > 0.0) {
        const data_size_t row = sort_order_[static_cast<size_t>(r)];
        const double s = score[row];
        const double risk = risk_sum[static_cast<size_t>(tie_first_[static_cast<size_t>(r)])];
        const double denom = (risk > 1e-300) ? risk : 1e-300;
        nll += ev_w * (std::log(denom) + s_max - s);
      }
    }
    return {nll / sum_event_w_};
  }

 protected:
  data_size_t num_data_ = 0;
  const label_t* label_ = nullptr;
  const label_t* weights_ = nullptr;
  double sum_event_w_ = 0.0;
  std::vector<data_size_t> sort_order_;
  std::vector<data_size_t> tie_first_;
  std::vector<double> sorted_w_;
  std::vector<double> sorted_event_w_;
  std::vector<std::string> name_;
  #ifdef USE_METAL
  bool use_metal_ = false;
  uint64_t metal_cox_cache_id_ = 0;
  #endif  // USE_METAL
};

/*!
 * \brief Unweighted Harrell's Concordance Index (C-index) in O(N log N) via Fenwick tree.
 *
 * Supports both signed survival labels (>0 event, <0 right-censored) and
 * label_upper_bound (y_lower == y_upper uncensored event, y_upper == +inf right-censored).
 * Automatically interprets survival_cox scores as hazard (higher = shorter survival)
 * and survival_aft / regression scores as log-time / time (higher = longer survival).
 *
 * Conventions:
 * - Unweighted Harrell's concordance (Dataset case weights are not applied).
 * - Equal-time pairs (including event and right-censored observations at the same time)
 *   are not counted as comparable; only pairs with an event at t_i and another observation
 *   known to survive past t_i (t_j > t_i) are compared.
 * - Left-censored rows (y_lower == 0, finite y_upper) have unknown lower survival bound and
 *   are excluded from both events and known-longer comparisons.
 * - Returns 0.5 when no comparable pairs exist; returns NaN if any score is non-finite.
 */
class CIndexMetric : public Metric {
 public:
  explicit CIndexMetric(const Config& config)
      : higher_score_is_higher_risk_(config.objective == std::string("survival_cox")) {
    name_.push_back("c_index");
  }

  ~CIndexMetric() override {}

  const std::vector<std::string>& GetName() const override { return name_; }

  double factor_to_bigger_better() const override { return 1.0; }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    metadata.CheckNoNaNLabels("metric", "c_index");
    num_data_ = num_data;
    label_ = metadata.label();
    label_upper_bound_ = metadata.label_upper_bound();
    if (higher_score_is_higher_risk_) {
      ValidateCoxLabels(label_, label_upper_bound_, num_data_, "c_index");
    } else {
      ValidateAFTLabels(label_, label_upper_bound_, num_data_, "c_index");
    }
    ValidateSurvivalWeights(metadata.weights(), num_data_, "c_index");

    time_.resize(static_cast<size_t>(num_data_));
    event_.resize(static_cast<size_t>(num_data_));
    can_be_longer_.resize(static_cast<size_t>(num_data_));
    desc_order_.resize(static_cast<size_t>(num_data_));

    for (data_size_t i = 0; i < num_data_; ++i) {
      double y_lo = 0.0;
      double y_hi = 0.0;
      ResolveAFTBounds(label_, label_upper_bound_, i, &y_lo, &y_hi);
      const bool is_event = (y_lo > 0.0 && std::isfinite(y_hi) && y_lo == y_hi);
      // Only observations with a positive lower bound (exact, right-censored, or positive
      // interval-censored) are known to survive past any event at t_i < y_lo.
      const bool has_lower = (y_lo > 0.0);
      time_[static_cast<size_t>(i)] = has_lower ? y_lo : 0.0;
      event_[static_cast<size_t>(i)] = is_event ? 1 : 0;
      can_be_longer_[static_cast<size_t>(i)] = has_lower ? 1 : 0;
      desc_order_[static_cast<size_t>(i)] = i;
    }
    // Sort by descending survival lower bound so when processing an event at time t_i,
    // all observations with t_j > t_i are already inserted into the Fenwick tree.
    std::stable_sort(desc_order_.begin(), desc_order_.end(), [this](data_size_t a, data_size_t b) {
      return time_[static_cast<size_t>(a)] > time_[static_cast<size_t>(b)];
    });
  }

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override {
    if (num_data_ <= 1) {
      return {0.5};
    }
    const bool is_risk = (objective != nullptr)
        ? (std::string(objective->GetName()) == std::string("survival_cox"))
        : higher_score_is_higher_risk_;

    // Coordinate-compress risk scores into 1..M for the Fenwick tree.
    // Reject non-finite scores before std::sort to preserve strict weak ordering.
    std::vector<double> risk(static_cast<size_t>(num_data_));
    std::vector<double> uniq_risk(static_cast<size_t>(num_data_));
    for (data_size_t i = 0; i < num_data_; ++i) {
      const double s = score[i];
      if (!std::isfinite(s)) {
        return {std::numeric_limits<double>::quiet_NaN()};
      }
      const double r = is_risk ? s : -s;
      risk[static_cast<size_t>(i)] = r;
      uniq_risk[static_cast<size_t>(i)] = r;
    }
    std::sort(uniq_risk.begin(), uniq_risk.end());
    uniq_risk.erase(std::unique(uniq_risk.begin(), uniq_risk.end()), uniq_risk.end());
    const size_t m = uniq_risk.size();

    std::vector<size_t> rank(static_cast<size_t>(num_data_));
    for (data_size_t i = 0; i < num_data_; ++i) {
      const size_t rk =
          static_cast<size_t>(std::lower_bound(uniq_risk.begin(), uniq_risk.end(), risk[static_cast<size_t>(i)]) -
                              uniq_risk.begin()) +
          static_cast<size_t>(1);
      CHECK_LE(rk, m);
      rank[static_cast<size_t>(i)] = rk;
    }

    std::vector<int64_t> bit(m + static_cast<size_t>(1), 0);
    auto bit_add = [&](size_t idx, int64_t delta) {
      while (idx <= m) {
        bit[idx] += delta;
        const size_t step = idx & (~idx + static_cast<size_t>(1));
        if (step > m - idx) {
          break;
        }
        idx += step;
      }
    };
    auto bit_sum = [&](size_t idx) -> int64_t {
      int64_t s = 0;
      while (idx > 0) {
        s += bit[idx];
        idx -= idx & (~idx + static_cast<size_t>(1));
      }
      return s;
    };

    double concordant = 0.0;
    double tied_risk = 0.0;
    double comparable = 0.0;
    int64_t inserted = 0;

    data_size_t idx = 0;
    while (idx < num_data_) {
      const double cur_t = time_[static_cast<size_t>(desc_order_[static_cast<size_t>(idx)])];
      data_size_t end = idx;
      while (end < num_data_ && time_[static_cast<size_t>(desc_order_[static_cast<size_t>(end)])] == cur_t) {
        ++end;
      }
      // Query all events in this equal-time group against observations with strictly larger time t_j > cur_t.
      for (data_size_t k = idx; k < end; ++k) {
        const data_size_t i = desc_order_[static_cast<size_t>(k)];
        if (event_[static_cast<size_t>(i)] == 0) {
          continue;
        }
        const size_t rk = rank[static_cast<size_t>(i)];
        const int64_t strictly_lower_risk = bit_sum(rk - static_cast<size_t>(1));
        const int64_t le_risk = bit_sum(rk);
        const int64_t equal_risk = le_risk - strictly_lower_risk;
        comparable += static_cast<double>(inserted);
        concordant += static_cast<double>(strictly_lower_risk);
        tied_risk += static_cast<double>(equal_risk);
      }
      // Insert observations with a positive lower bound into the Fenwick tree for smaller-time events.
      for (data_size_t k = idx; k < end; ++k) {
        const data_size_t i = desc_order_[static_cast<size_t>(k)];
        if (can_be_longer_[static_cast<size_t>(i)] != 0) {
          bit_add(rank[static_cast<size_t>(i)], 1);
          ++inserted;
        }
      }
      idx = end;
    }
    return {(comparable > 0.0) ? ((concordant + 0.5 * tied_risk) / comparable) : 0.5};
  }

 protected:
  data_size_t num_data_ = 0;
  const label_t* label_ = nullptr;
  const label_t* label_upper_bound_ = nullptr;
  bool higher_score_is_higher_risk_ = false;
  std::vector<double> time_;
  std::vector<uint8_t> event_;
  std::vector<uint8_t> can_be_longer_;
  std::vector<data_size_t> desc_order_;
  std::vector<std::string> name_;
};

}  // namespace Falcata

#endif  // FALCATA_SRC_METRIC_SURVIVAL_METRIC_HPP_
