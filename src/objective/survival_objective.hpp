/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_SURVIVAL_OBJECTIVE_HPP_
#define FALCATA_SRC_OBJECTIVE_SURVIVAL_OBJECTIVE_HPP_

#include <Falcata/meta.h>
#include <Falcata/objective_function.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "survival_aft_math.hpp"

#ifdef USE_METAL
#include "../boosting/metal/metal_boosting_ops.hpp"
#endif  // USE_METAL

namespace Falcata {

inline AFTDistType ParseAFTDist(const std::string& name) {
  if (name == std::string("normal")) {
    return AFTDistType::kNormal;
  } else if (name == std::string("logistic")) {
    return AFTDistType::kLogistic;
  } else if (name == std::string("extreme")) {
    return AFTDistType::kExtreme;
  }
  Log::Fatal("Unknown aft_loss_distribution '%s'; expected 'normal', 'logistic', or 'extreme'.", name.c_str());
  return AFTDistType::kNormal;
}

inline const char* AFTDistName(AFTDistType dist) {
  switch (dist) {
    case AFTDistType::kNormal:
      return "normal";
    case AFTDistType::kLogistic:
      return "logistic";
    case AFTDistType::kExtreme:
      return "extreme";
  }
  return "normal";
}

inline void ValidateAFTScale(double scale) {
  if (!std::isfinite(scale) || scale <= 0.0 || !std::isfinite(1.0 / (scale * scale))) {
    Log::Fatal("Invalid aft_loss_distribution_scale=%g (must be finite, positive, and have finite 1/scale^2)",
               scale);
  }
}

inline void ValidateSurvivalWeights(const label_t* weights, data_size_t num_data, const char* caller) {
  if (weights == nullptr || num_data <= 0) {
    return;
  }
  for (data_size_t i = 0; i < num_data; ++i) {
    const double w = static_cast<double>(weights[i]);
    if (!std::isfinite(w) || w < 0.0) {
      Log::Fatal("Invalid %s weight at row %d: %g (weights must be finite and non-negative)", caller, i, w);
    }
  }
}

inline void ValidateAFTLabels(const label_t* labels,
                              const label_t* label_upper_bound,
                              data_size_t num_data,
                              const char* caller) {
  if (num_data <= 0) {
    return;
  }
  CHECK_NOTNULL(labels);
  for (data_size_t i = 0; i < num_data; ++i) {
    if (label_upper_bound != nullptr) {
      const double lo = static_cast<double>(labels[i]);
      const double hi = static_cast<double>(label_upper_bound[i]);
      if (std::isnan(lo) || std::isnan(hi) || lo < 0.0 || !std::isfinite(lo) || hi < lo ||
          (lo == 0.0 && (!std::isfinite(hi) || hi == 0.0))) {
        Log::Fatal("Invalid %s bounds at row %d: label_lower=%g, label_upper=%g", caller, i, lo, hi);
      }
    } else {
      const double v = static_cast<double>(labels[i]);
      if (!std::isfinite(v) || v == 0.0) {
        Log::Fatal("Invalid %s signed label at row %d: %g (must be finite and non-zero, "
                   "or supply label_upper_bound)", caller, i, v);
      }
    }
  }
}

inline void ValidateCoxLabels(const label_t* labels,
                              const label_t* label_upper_bound,
                              data_size_t num_data,
                              const char* caller) {
  if (label_upper_bound != nullptr) {
    Log::Fatal("%s does not accept label_upper_bound; use signed labels (>0 event time, <0 right-censored time)",
               caller);
  }
  if (num_data <= 0) {
    return;
  }
  CHECK_NOTNULL(labels);
  for (data_size_t i = 0; i < num_data; ++i) {
    const double v = static_cast<double>(labels[i]);
    if (!std::isfinite(v) || v == 0.0) {
      Log::Fatal("Invalid %s label at row %d: %g (must be finite and non-zero: "
                 ">0 event time, <0 right-censored time)", caller, i, v);
    }
  }
}

/*!
 * \brief Accelerated Failure Time (AFT) survival regression objective.
 *
 * Supports uncensored, right-, left-, and interval-censored observations via
 * Metadata::label_upper_bound() (or signed labels >0 event / <0 right-censored
 * when label_upper_bound is omitted). Predicts survival time exp(F(x)).
 */
class SurvivalAFTLoss : public ObjectiveFunction {
 public:
  explicit SurvivalAFTLoss(const Config& config)
      : dist_(ParseAFTDist(config.aft_loss_distribution)),
        scale_(config.aft_loss_distribution_scale) {
    #ifdef USE_METAL
    use_metal_ = (config.device_type == std::string("metal"));
    #endif  // USE_METAL
    ValidateAFTScale(scale_);
  }

  explicit SurvivalAFTLoss(const std::vector<std::string>& strs)
      : dist_(AFTDistType::kNormal), scale_(1.0) {
    for (size_t i = 1; i < strs.size(); ++i) {
      auto kv = Common::Split(strs[i].c_str(), ':');
      if (kv.size() == 2) {
        if (kv[0] == std::string("aft_loss_distribution")) {
          dist_ = ParseAFTDist(kv[1]);
        } else if (kv[0] == std::string("aft_loss_distribution_scale")) {
          const char* end = Common::Atof(kv[1].c_str(), &scale_);
          if (end == kv[1].c_str() || *end != '\0') {
            Log::Fatal("Malformed aft_loss_distribution_scale in model string: '%s'", kv[1].c_str());
          }
        }
      }
    }
    ValidateAFTScale(scale_);
  }

  ~SurvivalAFTLoss() override {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    metadata.CheckNoNaNLabels("objective", GetName());
    num_data_ = num_data;
    label_ = metadata.label();
    label_upper_bound_ = metadata.label_upper_bound();
    weights_ = metadata.weights();
    ValidateAFTLabels(label_, label_upper_bound_, num_data_, "survival_aft");
    ValidateSurvivalWeights(weights_, num_data_, "survival_aft");
  }

  void GetGradients(const double* score, score_t* gradients, score_t* hessians) const override {
    #ifdef USE_METAL
    if (use_metal_ &&
        metal::MetalSurvivalAFTGetGradients(num_data_, static_cast<int>(dist_), scale_, score,
                                            label_, label_upper_bound_, weights_, gradients, hessians)) {
      return;
    }
    #endif  // USE_METAL
    if (weights_ == nullptr) {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        double y_lo = 0.0;
        double y_hi = 0.0;
        ResolveAFTBounds(label_, label_upper_bound_, i, &y_lo, &y_hi);
        double g = 0.0;
        double h = 0.0;
        AFTGradHess(dist_, scale_, y_lo, y_hi, score[i], &g, &h);
        gradients[i] = static_cast<score_t>(g);
        hessians[i] = static_cast<score_t>(h);
      }
    } else {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double w = static_cast<double>(weights_[i]);
        if (w == 0.0) {
          gradients[i] = 0.0f;
          hessians[i] = 0.0f;
          continue;
        }
        double y_lo = 0.0;
        double y_hi = 0.0;
        ResolveAFTBounds(label_, label_upper_bound_, i, &y_lo, &y_hi);
        double g = 0.0;
        double h = 0.0;
        AFTGradHess(dist_, scale_, y_lo, y_hi, score[i], &g, &h);
        gradients[i] = static_cast<score_t>(g * w);
        hessians[i] = static_cast<score_t>(h * w);
      }
    }
  }

  double BoostFromScoreWithRowMult(int, const uint8_t* row_mult) const override {
    return ComputeBoostFromScore(row_mult);
  }

  double BoostFromScore(int) const override {
    return ComputeBoostFromScore(nullptr);
  }

  void ConvertOutput(const double* input, double* output) const override {
    output[0] = std::exp(input[0]);
  }

  OutputTransform DescribeOutputTransform() const override {
    return OutputTransform{OutputTransformKind::kExp, 1.0};
  }

  bool IsConstantHessian() const override { return false; }

  const char* GetName() const override { return "survival_aft"; }

  std::string ToString() const override {
    std::stringstream ss;
    ss << GetName()
       << " aft_loss_distribution:" << AFTDistName(dist_)
       << " aft_loss_distribution_scale:" << std::setprecision(17) << scale_;
    return ss.str();
  }

 protected:
  double ComputeBoostFromScore(const uint8_t* row_mult) const {
    double sum_log_t = 0.0;
    double sum_w = 0.0;
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) reduction(+:sum_log_t, sum_w)
    for (data_size_t i = 0; i < num_data_; ++i) {
      const double mult = (row_mult != nullptr) ? static_cast<double>(row_mult[i]) : 1.0;
      if (mult == 0.0) {
        continue;
      }
      double y_lo = 0.0;
      double y_hi = 0.0;
      ResolveAFTBounds(label_, label_upper_bound_, i, &y_lo, &y_hi);
      double t_rep = 0.0;
      if (y_lo > 0.0 && std::isfinite(y_hi)) {
        t_rep = 0.5 * (y_lo + y_hi);
      } else if (y_lo > 0.0) {
        t_rep = y_lo;
      } else if (std::isfinite(y_hi) && y_hi > 0.0) {
        t_rep = y_hi;
      }
      if (t_rep > 0.0) {
        const double w = mult * ((weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0);
        if (w > 0.0) {
          sum_log_t += w * std::log(t_rep);
          sum_w += w;
        }
      }
    }
    return (sum_w > 0.0) ? (sum_log_t / sum_w) : 0.0;
  }
  data_size_t num_data_ = 0;
  const label_t* label_ = nullptr;
  const label_t* label_upper_bound_ = nullptr;
  const label_t* weights_ = nullptr;
  AFTDistType dist_;
  double scale_;
  #ifdef USE_METAL
  bool use_metal_ = false;
  #endif  // USE_METAL
};

/*!
 * \brief Cox Proportional Hazards partial likelihood objective (Breslow ties).
 *
 * Uses signed survival times: label > 0 denotes an uncensored event at time +label,
 * label < 0 denotes right-censoring at time -label (matching XGBoost survival:cox).
 * Case weights scale both event counts and risk-set contributions (weighted Breslow).
 * Predicts relative hazard ratio exp(F(x)).
 *
 * Note: GetGradients() mutates internal scratch buffers and is not re-entrant for
 * concurrent calls on the same objective instance.
 */
class SurvivalCoxLoss : public ObjectiveFunction {
 public:
  explicit SurvivalCoxLoss(const Config& config) {
    #ifdef USE_METAL
    use_metal_ = (config.device_type == std::string("metal"));
    #else
    (void)config;
    #endif  // USE_METAL
  }

  explicit SurvivalCoxLoss(const std::vector<std::string>&) {}

  ~SurvivalCoxLoss() override {
    #ifdef USE_METAL
    if (metal_cox_cache_id_ != 0) {
      metal::MetalCoxReleaseCache(metal_cox_cache_id_);
      metal_cox_cache_id_ = 0;
    }
    #endif  // USE_METAL
  }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    #ifdef USE_METAL
    if (metal_cox_cache_id_ != 0) {
      metal::MetalCoxReleaseCache(metal_cox_cache_id_);
      metal_cox_cache_id_ = 0;
    }
    #endif  // USE_METAL
    InitCoxTables(metadata, num_data);
    #ifdef USE_METAL
    if (use_metal_) {
      metal_cox_cache_id_ = metal::MetalCoxAllocateCacheId();
    }
    #endif  // USE_METAL
    exp_s_.resize(static_cast<size_t>(num_data_));
    risk_sum_.resize(static_cast<size_t>(num_data_));
    cum_h1_.resize(static_cast<size_t>(num_data_));
    cum_h2_.resize(static_cast<size_t>(num_data_));
  }

  void GetGradients(const double* score, score_t* gradients, score_t* hessians) const override {
    if (num_data_ <= 0) {
      return;
    }
    #ifdef USE_METAL
    if (use_metal_) {
      bool has_nf = false;
      if (metal::MetalSurvivalCoxGetGradients(metal_cox_cache_id_, num_data_, score, weights_,
                                              sort_order_.data(), tie_first_.data(), tie_last_.data(),
                                              sorted_w_.data(), sorted_event_w_.data(),
                                              gradients, hessians, &has_nf)) {
        if (has_nf) {
          Log::Fatal("Non-finite prediction score encountered in survival_cox");
        }
        return;
      }
    }
    #endif  // USE_METAL
    // Shift-invariant stabilization: subtract global max finite score over positive-weight rows
    // so exp(s - s_max) <= 1 and zero-weight rows cannot distort risk-set scaling.
    double s_max = -std::numeric_limits<double>::infinity();
    bool has_nonfinite = false;
    for (data_size_t i = 0; i < num_data_; ++i) {
      const double s = score[i];
      if (!std::isfinite(s)) {
        has_nonfinite = true;
      } else {
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
        if (w > 0.0 && s > s_max) {
          s_max = s;
        }
      }
    }
    if (has_nonfinite) {
      Log::Fatal("Non-finite prediction score encountered in survival_cox");
    }
    if (!std::isfinite(s_max)) {
      s_max = 0.0;
    }

    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (data_size_t r = 0; r < num_data_; ++r) {
      const double w = sorted_w_[static_cast<size_t>(r)];
      if (w == 0.0) {
        exp_s_[static_cast<size_t>(r)] = 0.0;
        continue;
      }
      const data_size_t row = sort_order_[static_cast<size_t>(r)];
      const double shifted = score[row] - s_max;
      const double es = (shifted < -745.0) ? 0.0 : (w * std::exp(shifted));
      exp_s_[static_cast<size_t>(r)] = es;
    }

    // Suffix risk sum R(t_r) = sum_{j >= r} w_j exp(s_j - s_max).
    double running = 0.0;
    for (data_size_t r = num_data_ - 1; r >= 0; --r) {
      running += exp_s_[static_cast<size_t>(r)];
      risk_sum_[static_cast<size_t>(r)] = running;
    }

    // Prefix cumulative hazard sums C1, C2 over uncensored events with Breslow tie handling.
    double c1 = 0.0;
    double c2 = 0.0;
    for (data_size_t r = 0; r < num_data_; ++r) {
      const double ev_w = sorted_event_w_[static_cast<size_t>(r)];
      if (ev_w > 0.0) {
        const double risk = risk_sum_[static_cast<size_t>(tie_first_[static_cast<size_t>(r)])];
        if (risk > 0.0) {
          const double inv = 1.0 / risk;
          c1 += ev_w * inv;
          c2 += ev_w * inv * inv;
        }
      }
      cum_h1_[static_cast<size_t>(r)] = c1;
      cum_h2_[static_cast<size_t>(r)] = c2;
    }

    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (data_size_t r = 0; r < num_data_; ++r) {
      const data_size_t row = sort_order_[static_cast<size_t>(r)];
      if (sorted_w_[static_cast<size_t>(r)] == 0.0) {
        gradients[row] = 0.0f;
        hessians[row] = 0.0f;
        continue;
      }
      const data_size_t last = tie_last_[static_cast<size_t>(r)];
      const double es = exp_s_[static_cast<size_t>(r)];
      const double h1 = cum_h1_[static_cast<size_t>(last)];
      const double h2 = cum_h2_[static_cast<size_t>(last)];
      const double g = es * h1 - sorted_event_w_[static_cast<size_t>(r)];
      const double raw_h = es * h1 - es * es * h2;
      const double h = (raw_h > 1e-16) ? raw_h : 1e-16;
      gradients[row] = static_cast<score_t>(g);
      hessians[row] = static_cast<score_t>(h);
    }
  }

  double BoostFromScore(int) const override {
    // Cox partial likelihood is invariant to additive constant shifts in log-hazard.
    return 0.0;
  }

  void ConvertOutput(const double* input, double* output) const override {
    output[0] = std::exp(input[0]);
  }

  OutputTransform DescribeOutputTransform() const override {
    return OutputTransform{OutputTransformKind::kExp, 1.0};
  }

  bool IsConstantHessian() const override { return false; }

  const char* GetName() const override { return "survival_cox"; }

  std::string ToString() const override { return GetName(); }

 protected:
  void InitCoxTables(const Metadata& metadata, data_size_t num_data) {
    metadata.CheckNoNaNLabels("objective", GetName());
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();
    ValidateCoxLabels(label_, metadata.label_upper_bound(), num_data_, "survival_cox");
    ValidateSurvivalWeights(weights_, num_data_, "survival_cox");

    sort_order_.resize(static_cast<size_t>(num_data_));
    tie_first_.resize(static_cast<size_t>(num_data_));
    tie_last_.resize(static_cast<size_t>(num_data_));
    sorted_w_.resize(static_cast<size_t>(num_data_));
    sorted_event_w_.resize(static_cast<size_t>(num_data_));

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
      sorted_event_w_[static_cast<size_t>(r)] = (label_[row] > 0.0f) ? w : 0.0;
    }

    // Build Breslow tie groups [first, last] for identical |label| values.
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
        tie_last_[static_cast<size_t>(k)] = end;
      }
      r = end + 1;
    }
  }

  data_size_t num_data_ = 0;
  const label_t* label_ = nullptr;
  const label_t* weights_ = nullptr;
  std::vector<data_size_t> sort_order_;
  std::vector<data_size_t> tie_first_;
  std::vector<data_size_t> tie_last_;
  std::vector<double> sorted_w_;
  std::vector<double> sorted_event_w_;
  mutable std::vector<double> exp_s_;
  mutable std::vector<double> risk_sum_;
  mutable std::vector<double> cum_h1_;
  mutable std::vector<double> cum_h2_;
  #ifdef USE_METAL
  bool use_metal_ = false;
  uint64_t metal_cox_cache_id_ = 0;
  #endif  // USE_METAL
};

}  // namespace Falcata

#endif  // FALCATA_SRC_OBJECTIVE_SURVIVAL_OBJECTIVE_HPP_
