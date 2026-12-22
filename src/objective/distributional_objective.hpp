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
#include <vector>

#include "distributional_math.hpp"

namespace Falcata {

/*!
 * \brief Multi-parameter distributional gradient boosting (NGBoost / XGBoostLSS style).
 *
 * Supports Normal, Student-t, Laplace, LogNormal, Gamma, and Negative Binomial families
 * with exact Fisher-information natural gradients (or observed Hessians) under NLL or
 * closed-form CRPS scoring rules. Compatible with both scalar-leaf (K trees/round) and
 * vector-leaf (1 shared-structure tree/round) boosting on CPU and CUDA.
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
    for (size_t i = 1; i < strs.size(); ++i) {
      const auto kv = Common::Split(strs[i].c_str(), ':');
      if (kv.size() != 2) continue;
      if (kv[0] == "family") {
        if (!TryParseDistFamily(kv[1], &family_)) {
          Log::Fatal("Model format error: unknown distributional family '%s'.", kv[1].c_str());
        }
      } else if (kv[0] == "scoring") {
        if (!TryParseDistScoringRule(kv[1], &scoring_rule_)) {
          Log::Fatal("Model format error: unknown distributional scoring '%s'.", kv[1].c_str());
        }
      } else if (kv[0] == "natural_grad") {
        natural_grad_ = (kv[1] != "0");
      }
    }
    num_params_ = DistFamilyNumParams(family_);
  }

  ~DistributionalLoss() override {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();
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
      if (family_ == DistFamily::kNegBin && y < 0.0) {
        Log::Fatal("distributional objective with dist_family=negbin requires non-negative labels y >= 0 (got %g).", y);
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
    if (num_data_ <= 0) {
      return;
    }
    const bool use_log_y = (family_ == DistFamily::kLogNormal);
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
    double sum_l = sum_lw.first;
    double sum_w = sum_lw.second;
    if (Network::num_machines() > 1) {
      sum_l = Network::GlobalSyncUpBySum(sum_l);
      sum_w = Network::GlobalSyncUpBySum(sum_w);
    }
    if (!(sum_w > 0.0)) {
      return;
    }
    const double mean = sum_l / sum_w;
    double sum_sq = Threading::ParallelSum<data_size_t>(
        num_data_, deterministic_, [this, row_mult, use_log_y, mean](data_size_t i) {
          const double mult = (row_mult != nullptr) ? static_cast<double>(row_mult[i]) : 1.0;
          if (mult == 0.0) return 0.0;
          const double w = (weights_ != nullptr) ? (static_cast<double>(weights_[i]) * mult) : mult;
          if (w <= 0.0) return 0.0;
          const double y = static_cast<double>(label_[i]);
          const double d = (use_log_y ? std::log(y) : y) - mean;
          return w * d * d;
        });
    if (Network::num_machines() > 1) {
      sum_sq = Network::GlobalSyncUpBySum(sum_sq);
    }
    const double var = std::max(sum_sq / sum_w, kDistInitVarFloor);

    switch (family_) {
      case DistFamily::kNormal:
      case DistFamily::kLogNormal: {
        out_params[0] = mean;
        out_params[1] = DistClamp(0.5 * std::log(var), kDistLogScaleMin, kDistLogScaleMax);
        break;
      }
      case DistFamily::kLaplace: {
        double sum_abs = Threading::ParallelSum<data_size_t>(
            num_data_, deterministic_, [this, row_mult, mean](data_size_t i) {
              const double mult = (row_mult != nullptr) ? static_cast<double>(row_mult[i]) : 1.0;
              if (mult == 0.0) return 0.0;
              const double w = (weights_ != nullptr) ? (static_cast<double>(weights_[i]) * mult) : mult;
              if (w <= 0.0) return 0.0;
              return w * std::fabs(static_cast<double>(label_[i]) - mean);
            });
        if (Network::num_machines() > 1) {
          sum_abs = Network::GlobalSyncUpBySum(sum_abs);
        }
        const double b_init = std::max(sum_abs / sum_w, std::sqrt(kDistInitVarFloor));
        out_params[0] = mean;
        out_params[1] = DistClamp(std::log(b_init), kDistLogScaleMin, kDistLogScaleMax);
        break;
      }
      case DistFamily::kStudentT: {
        // Initialize df = 6.0 (eta = log(4.0)) and scale = sqrt(var * (df - 2) / df).
        constexpr double kInitDf = 6.0;
        const double scale_sq = std::max(var * (kInitDf - 2.0) / kInitDf, kDistInitVarFloor);
        out_params[0] = mean;
        out_params[1] = DistClamp(0.5 * std::log(scale_sq), kDistLogScaleMin, kDistLogScaleMax);
        out_params[2] = DistClamp(std::log(kInitDf - 2.0), kDistLogDfMin, kDistLogDfMax);
        break;
      }
      case DistFamily::kGamma: {
        const double mu = std::max(mean, 1e-6);
        const double alpha = std::min(1e2, std::max(1e-2, (mu * mu) / var));
        out_params[0] = DistClamp(std::log(mu), kDistLogScaleMin, kDistLogScaleMax);
        out_params[1] = DistClamp(std::log(alpha), kDistLogShapeMin, kDistLogShapeMax);
        break;
      }
      case DistFamily::kNegBin: {
        const double mu = std::max(mean, 1e-6);
        const double overdisp = var - mu;
        const double r_init = (overdisp > 1e-4) ? std::min(1e2, std::max(1e-2, (mu * mu) / overdisp)) : 10.0;
        out_params[0] = DistClamp(std::log(mu), kDistLogScaleMin, kDistLogScaleMax);
        out_params[1] = DistClamp(std::log(r_init), kDistLogShapeMin, kDistLogShapeMax);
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
