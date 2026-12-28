/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_DISTRIBUTIONAL_OBJECTIVE_HPP_
#define FALCATA_SRC_OBJECTIVE_DISTRIBUTIONAL_OBJECTIVE_HPP_

#include <Falcata/network.h>
#include <Falcata/objective_function.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/threading.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "distributional_math.hpp"

namespace Falcata {

/*!
 * \brief Multi-parameter distributional gradient boosting (NGBoost / XGBoostLSS style).
 *
 * Supports Normal, Student-t, Laplace, LogNormal, Gamma, and Negative Binomial families
 * with diagonal Fisher-information natural gradients (exact for Normal, Laplace, LogNormal,
 * Gamma, and NegBin; diagonal approximation omitting the sigma-nu cross term for Student-t;
 * expected diagonal curvature for CRPS) or observed Hessians with relative Fisher fallback.
 * Supports scalar-leaf training (K trees/round) on CPU & CUDA and vector-leaf training
 * (1 shared-structure tree/round) on CUDA.
 */
class DistributionalLoss : public ObjectiveFunction {
 public:
  explicit DistributionalLoss(const Config& config)
      : deterministic_(config.deterministic),
        natural_grad_(config.dist_natural_gradient) {
    if (!TryParseDistFamily(config.dist_family, &family_)) {
      Log::Fatal("Unknown dist_family '%s'; expected one of normal, student_t, laplace, lognormal, gamma, negbin.",
                 config.dist_family.c_str());
    }
    if (!TryParseDistScoringRule(config.dist_scoring_rule, &scoring_rule_)) {
      Log::Fatal("Unknown dist_scoring_rule '%s'; expected nll or crps.", config.dist_scoring_rule.c_str());
    }
    if (scoring_rule_ == DistScoringRule::kCRPS && !DistFamilySupportsCRPS(family_)) {
      Log::Fatal("dist_scoring_rule=crps is only supported for dist_family=normal or laplace (got %s).",
                 DistFamilyToString(family_));
    }
    num_params_ = DistFamilyNumParams(family_);
  }

  explicit DistributionalLoss(const std::vector<std::string>& strs)
      : deterministic_(false), natural_grad_(true) {
    family_ = DistFamily::kNormal;
    scoring_rule_ = DistScoringRule::kNLL;
    bool seen_family = false;
    bool seen_scoring = false;
    bool seen_natural_grad = false;
    for (size_t i = 1; i < strs.size(); ++i) {
      if (strs[i].empty()) {
        continue;
      }
      const size_t colon = strs[i].find(':');
      if (colon == std::string::npos || colon == 0 || colon + 1 >= strs[i].size() ||
          strs[i].find(':', colon + 1) != std::string::npos) {
        Log::Fatal("Model format error: malformed distributional objective token '%s'.", strs[i].c_str());
      }
      const std::string key = strs[i].substr(0, colon);
      const std::string val = strs[i].substr(colon + 1);
      if (key == "family") {
        if (seen_family) {
          Log::Fatal("Model format error: duplicate distributional 'family' token.");
        }
        seen_family = true;
        if (!TryParseDistFamily(val, &family_)) {
          Log::Fatal("Model format error: unknown distributional family '%s'.", val.c_str());
        }
      } else if (key == "scoring") {
        if (seen_scoring) {
          Log::Fatal("Model format error: duplicate distributional 'scoring' token.");
        }
        seen_scoring = true;
        if (!TryParseDistScoringRule(val, &scoring_rule_)) {
          Log::Fatal("Model format error: unknown distributional scoring '%s'.", val.c_str());
        }
      } else if (key == "natural_grad") {
        if (seen_natural_grad) {
          Log::Fatal("Model format error: duplicate distributional 'natural_grad' token.");
        }
        seen_natural_grad = true;
        if (val == "0") {
          natural_grad_ = false;
        } else if (val == "1") {
          natural_grad_ = true;
        } else {
          Log::Fatal("Model format error: invalid distributional natural_grad '%s' (expected 0 or 1).", val.c_str());
        }
      } else {
        Log::Fatal("Model format error: unknown distributional objective token '%s'.", strs[i].c_str());
      }
    }
    if (scoring_rule_ == DistScoringRule::kCRPS && !DistFamilySupportsCRPS(family_)) {
      Log::Fatal("Model format error: distributional scoring=crps is incompatible with family=%s.",
                 DistFamilyToString(family_));
    }
    num_params_ = DistFamilyNumParams(family_);
  }

  ~DistributionalLoss() override {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();
    if (metadata.has_nan_label() && metadata.first_nan_label_row() >= 0) {
      Log::Fatal("distributional objective requires finite labels (NaN at row %d).",
                 metadata.first_nan_label_row());
    }
    if (metadata.has_non_finite_label()) {
      Log::Fatal("distributional objective requires finite labels (NaN or +/-inf detected).");
    }
    if (metadata.has_non_finite_weight()) {
      Log::Fatal("distributional objective requires finite sample weights (NaN or +/-inf detected).");
    }
    if (weights_ != nullptr) {
      for (data_size_t i = 0; i < num_data_; ++i) {
        if (!std::isfinite(weights_[i]) || weights_[i] < 0.0) {
          Log::Fatal("distributional objective requires finite non-negative sample weights.");
        }
      }
    }
    for (data_size_t i = 0; i < num_data_; ++i) {
      const double y = static_cast<double>(label_[i]);
      if (!std::isfinite(y)) {
        Log::Fatal("distributional objective requires finite labels.");
      }
      if ((family_ == DistFamily::kLogNormal || family_ == DistFamily::kGamma) && !(y > 0.0)) {
        Log::Fatal("distributional objective with dist_family=%s requires strictly positive labels y > 0 (got %g).",
                   DistFamilyToString(family_), y);
      }
      if (family_ == DistFamily::kNegBin && (y < 0.0 || std::floor(y) != y)) {
        Log::Fatal("distributional objective with dist_family=negbin requires non-negative integer labels (got %g).", y);
      }
    }
    ComputeInitParams(nullptr, init_params_);
  }

  void GetGradients(const double* score, score_t* gradients, score_t* hessians) const override {
    if (num_data_ <= 0) {
      return;
    }
    const size_t n = static_cast<size_t>(num_data_);
    const int k = num_params_;
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (data_size_t i = 0; i < num_data_; ++i) {
      double raw[3] = {0.0, 0.0, 0.0};
      for (int c = 0; c < k; ++c) {
        raw[c] = score[static_cast<size_t>(c) * n + static_cast<size_t>(i)];
      }
      score_t g_loc[3] = {0.0f, 0.0f, 0.0f};
      score_t h_loc[3] = {0.0f, 0.0f, 0.0f};
      const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
      DistGradHess(family_, scoring_rule_, natural_grad_, static_cast<double>(label_[i]), raw, w, g_loc, h_loc);
      for (int c = 0; c < k; ++c) {
        gradients[static_cast<size_t>(c) * n + static_cast<size_t>(i)] = g_loc[c];
        hessians[static_cast<size_t>(c) * n + static_cast<size_t>(i)] = h_loc[c];
      }
    }
  }

  void ConvertOutput(const double* input, double* output) const override {
    DistConvertOutput(family_, input, output);
  }

  OutputTransform DescribeOutputTransform() const override {
    return OutputTransform{OutputTransformKind::kDistributional, static_cast<double>(static_cast<int>(family_))};
  }

  const char* GetName() const override { return "distributional"; }

  std::string ToString() const override {
    std::string s = "distributional";
    s += " family:";
    s += DistFamilyToString(family_);
    s += " scoring:";
    s += DistScoringRuleToString(scoring_rule_);
    s += " natural_grad:";
    s += natural_grad_ ? "1" : "0";
    return s;
  }

  int NumModelPerIteration() const override { return num_params_; }

  int NumPredictOneRow() const override { return num_params_; }

  bool IsConstantHessian() const override { return false; }

  double BoostFromScore(int class_id) const override {
    if (class_id < 0 || class_id >= num_params_) {
      return 0.0;
    }
    return init_params_[class_id];
  }

  double BoostFromScoreWithRowMult(int class_id, const uint8_t* row_mult) const override {
    if (row_mult == nullptr) {
      return BoostFromScore(class_id);
    }
    double p[3] = {0.0, 0.0, 0.0};
    ComputeInitParams(row_mult, p);
    return (class_id >= 0 && class_id < num_params_) ? p[class_id] : 0.0;
  }

  bool ClassNeedTrain(int) const override { return true; }

  DistFamily family() const { return family_; }
  DistScoringRule scoring_rule() const { return scoring_rule_; }
  bool natural_grad() const { return natural_grad_; }

 protected:
  void ComputeInitParams(const uint8_t* row_mult, double out_params[3]) const {
    out_params[0] = 0.0;
    out_params[1] = 0.0;
    out_params[2] = 0.0;
    const bool use_log_y = (family_ == DistFamily::kLogNormal);
    double sum_l = 0.0;
    double sum_w = 0.0;
    if (num_data_ > 0) {
      auto sum_lw = Threading::ParallelSum2<data_size_t>(
          num_data_, deterministic_, [this, row_mult, use_log_y](data_size_t i, double* sl, double* sw) {
            const double mult = (row_mult != nullptr) ? static_cast<double>(row_mult[i]) : 1.0;
            if (mult == 0.0) return;
            const double w = (weights_ != nullptr) ? (static_cast<double>(weights_[i]) * mult) : mult;
            if (w <= 0.0) return;
            const double y = static_cast<double>(label_[i]);
            *sl += (use_log_y ? std::log(y) : y) * w;
            *sw += w;
          });
      sum_l = sum_lw.first;
      sum_w = sum_lw.second;
    }
    if (Network::num_machines() > 1) {
      sum_l = Network::GlobalSyncUpBySum(sum_l);
      sum_w = Network::GlobalSyncUpBySum(sum_w);
    }
    if (!(sum_w > 0.0)) {
      return;
    }
    const double mean = sum_l / sum_w;
    double sum_sq = 0.0;
    if (num_data_ > 0) {
      sum_sq = Threading::ParallelSum<data_size_t>(
          num_data_, deterministic_, [this, row_mult, use_log_y, mean](data_size_t i) {
            const double mult = (row_mult != nullptr) ? static_cast<double>(row_mult[i]) : 1.0;
            if (mult == 0.0) return 0.0;
            const double w = (weights_ != nullptr) ? (static_cast<double>(weights_[i]) * mult) : mult;
            if (w <= 0.0) return 0.0;
            const double y = static_cast<double>(label_[i]);
            const double d = (use_log_y ? std::log(y) : y) - mean;
            return w * d * d;
          });
    }
    if (Network::num_machines() > 1) {
      sum_sq = Network::GlobalSyncUpBySum(sum_sq);
    }
    const double var = std::max(sum_sq / sum_w, kDistInitVarFloor);

    auto clamp_with_warn = [](double val, double lo, double hi, const char* name) {
      if (val < lo || val > hi) {
        Log::Warning("distributional init parameter %s (%g) was clamped to [%g, %g].", name, val, lo, hi);
      }
      return DistClamp(val, lo, hi);
    };

    switch (family_) {
      case DistFamily::kNormal:
      case DistFamily::kLogNormal: {
        out_params[0] = mean;
        out_params[1] = clamp_with_warn(0.5 * std::log(var), kDistLogScaleMin, kDistLogScaleMax, "log_scale");
        break;
      }
      case DistFamily::kLaplace: {
        double loc_init = mean;
        if (Network::num_machines() <= 1 && num_data_ > 0) {
          // Single-machine exact weighted median for MLE Laplace location initialization.
          std::vector<std::pair<double, double>> yw;
          yw.reserve(static_cast<size_t>(num_data_));
          for (data_size_t i = 0; i < num_data_; ++i) {
            const double mult = (row_mult != nullptr) ? static_cast<double>(row_mult[i]) : 1.0;
            if (mult == 0.0) continue;
            const double w = (weights_ != nullptr) ? (static_cast<double>(weights_[i]) * mult) : mult;
            if (w <= 0.0) continue;
            yw.emplace_back(static_cast<double>(label_[i]), w);
          }
          if (!yw.empty()) {
            std::sort(yw.begin(), yw.end(),
                      [](const std::pair<double, double>& a, const std::pair<double, double>& b) {
                        return a.first < b.first;
                      });
            const double half_w = 0.5 * sum_w;
            double cum = 0.0;
            for (const auto& kv : yw) {
              cum += kv.second;
              if (cum >= half_w) {
                loc_init = kv.first;
                break;
              }
            }
          }
        }
        double sum_abs = 0.0;
        if (num_data_ > 0) {
          sum_abs = Threading::ParallelSum<data_size_t>(
              num_data_, deterministic_, [this, row_mult, loc_init](data_size_t i) {
                const double mult = (row_mult != nullptr) ? static_cast<double>(row_mult[i]) : 1.0;
                if (mult == 0.0) return 0.0;
                const double w = (weights_ != nullptr) ? (static_cast<double>(weights_[i]) * mult) : mult;
                if (w <= 0.0) return 0.0;
                return w * std::fabs(static_cast<double>(label_[i]) - loc_init);
              });
        }
        if (Network::num_machines() > 1) {
          sum_abs = Network::GlobalSyncUpBySum(sum_abs);
        }
        const double b_init = std::max(sum_abs / sum_w, std::sqrt(kDistInitVarFloor));
        out_params[0] = loc_init;
        out_params[1] = clamp_with_warn(std::log(b_init), kDistLogScaleMin, kDistLogScaleMax, "log_scale");
        break;
      }
      case DistFamily::kStudentT: {
        // Initialize df = 6.0 (eta = log(4.0)) and scale = sqrt(var * (df - 2) / df).
        constexpr double kInitDf = 6.0;
        const double scale_sq = std::max(var * (kInitDf - 2.0) / kInitDf, kDistInitVarFloor);
        out_params[0] = mean;
        out_params[1] = clamp_with_warn(0.5 * std::log(scale_sq), kDistLogScaleMin, kDistLogScaleMax, "log_scale");
        out_params[2] = clamp_with_warn(std::log(kInitDf - 2.0), kDistLogDfMin, kDistLogDfMax, "log_df");
        break;
      }
      case DistFamily::kGamma: {
        const double mu = std::max(mean, 1e-6);
        const double alpha = std::min(1e2, std::max(1e-2, (mu * mu) / var));
        out_params[0] = clamp_with_warn(std::log(mu), kDistLogScaleMin, kDistLogScaleMax, "log_mean");
        out_params[1] = clamp_with_warn(std::log(alpha), kDistLogShapeMin, kDistLogShapeMax, "log_shape");
        break;
      }
      case DistFamily::kNegBin: {
        const double mu = std::max(mean, 1e-6);
        const double overdisp = var - mu;
        const double r_init = (overdisp > 1e-4) ? std::min(1e2, std::max(1e-2, (mu * mu) / overdisp)) : 10.0;
        out_params[0] = clamp_with_warn(std::log(mu), kDistLogScaleMin, kDistLogScaleMax, "log_mean");
        out_params[1] = clamp_with_warn(std::log(r_init), kDistLogShapeMin, kDistLogShapeMax, "log_dispersion");
        break;
      }
      default:
        break;
    }
  }

  DistFamily family_ = DistFamily::kNormal;
  DistScoringRule scoring_rule_ = DistScoringRule::kNLL;
  int num_params_ = 2;
  bool deterministic_ = false;
  bool natural_grad_ = true;
  data_size_t num_data_ = 0;
  const label_t* label_ = nullptr;
  const label_t* weights_ = nullptr;
  double init_params_[3] = {0.0, 0.0, 0.0};
};

}  // namespace Falcata

#endif  // FALCATA_SRC_OBJECTIVE_DISTRIBUTIONAL_OBJECTIVE_HPP_
