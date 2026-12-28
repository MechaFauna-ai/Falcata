/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_RMSE_WITH_UNCERTAINTY_OBJECTIVE_HPP_
#define FALCATA_SRC_OBJECTIVE_RMSE_WITH_UNCERTAINTY_OBJECTIVE_HPP_

#include <Falcata/network.h>
#include <Falcata/objective_function.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/threading.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "rmse_with_uncertainty_math.hpp"

namespace Falcata {

/*!
 * \brief Gaussian negative log-likelihood regression predicting both mean and
 *        aleatoric variance (CatBoost RMSEWithUncertainty / Malinin et al. ICLR 2021).
 *
 * Raw model outputs per row are [mu, log_std] (2 channels stored column-major
 * in score[0..num_data-1] and score[num_data..2*num_data-1]).
 * ConvertOutput maps raw [mu, log_std] -> [mu, exp(2 * clamp(log_std, -15, 15))],
 * i.e. [mean, variance].
 *
 * Uses natural-gradient / Fisher-information Hessians (h_mu = exp(-2*s), h_s = 2)
 * so leaf updates are precision-weighted for the mean and strictly positive and
 * scale-invariant for log-standard-deviation.
 */
class RMSEWithUncertaintyLoss : public ObjectiveFunction {
 public:
  explicit RMSEWithUncertaintyLoss(const Config& config)
      : deterministic_(config.deterministic) {}

  explicit RMSEWithUncertaintyLoss(const std::vector<std::string>&)
      : deterministic_(false) {}

  ~RMSEWithUncertaintyLoss() override {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    metadata.CheckNoNaNLabels("objective", GetName());
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();
    if (weights_ != nullptr) {
      for (data_size_t i = 0; i < num_data_; ++i) {
        if (!std::isfinite(weights_[i]) || weights_[i] < 0.0) {
          Log::Fatal("rmse_with_uncertainty requires finite non-negative sample weights.");
        }
      }
    }
    for (data_size_t i = 0; i < num_data_; ++i) {
      if (!std::isfinite(label_[i])) {
        Log::Fatal("rmse_with_uncertainty requires finite regression labels.");
      }
    }
    ComputeInitStats(nullptr, &init_mean_, &init_log_std_);
  }

  void GetGradients(const double* score, score_t* gradients, score_t* hessians) const override {
    if (num_data_ <= 0) {
      return;
    }
    const size_t n = static_cast<size_t>(num_data_);
    const double* mu_score = score;
    const double* s_score = score + n;
    score_t* g_mu = gradients;
    score_t* g_s = gradients + n;
    score_t* h_mu = hessians;
    score_t* h_s = hessians + n;
    if (weights_ == nullptr) {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        GaussianNLLGradHess(static_cast<double>(label_[i]),
                            mu_score[i],
                            s_score[i],
                            1.0,
                            g_mu + i,
                            h_mu + i,
                            g_s + i,
                            h_s + i);
      }
    } else {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        GaussianNLLGradHess(static_cast<double>(label_[i]),
                            mu_score[i],
                            s_score[i],
                            static_cast<double>(weights_[i]),
                            g_mu + i,
                            h_mu + i,
                            g_s + i,
                            h_s + i);
      }
    }
  }

  void ConvertOutput(const double* input, double* output) const override {
    const double mu = input[0];
    const double log_std = input[1];
    output[0] = mu;
    output[1] = UncertaintyLogStdToVariance(log_std);
  }

  OutputTransform DescribeOutputTransform() const override {
    return OutputTransform{OutputTransformKind::kMeanVariance, 1.0};
  }

  const char* GetName() const override { return "rmse_with_uncertainty"; }

  std::string ToString() const override { return std::string(GetName()); }

  int NumModelPerIteration() const override { return 2; }

  int NumPredictOneRow() const override { return 2; }

  bool IsConstantHessian() const override { return false; }

  double BoostFromScore(int class_id) const override {
    return (class_id == 0) ? init_mean_ : init_log_std_;
  }

  double BoostFromScoreWithRowMult(int class_id, const uint8_t* row_mult) const override {
    if (row_mult == nullptr) {
      return BoostFromScore(class_id);
    }
    double mean = 0.0;
    double log_std = 0.0;
    ComputeInitStats(row_mult, &mean, &log_std);
    return (class_id == 0) ? mean : log_std;
  }

  bool ClassNeedTrain(int) const override { return true; }

 protected:
  void ComputeInitStats(const uint8_t* row_mult, double* out_mean, double* out_log_std) const {
    if (num_data_ <= 0) {
      *out_mean = 0.0;
      *out_log_std = 0.0;
      return;
    }
    auto sum_lw = Threading::ParallelSum2<data_size_t>(
        num_data_, deterministic_, [this, row_mult](data_size_t i, double* sl, double* sw) {
          const double mult = (row_mult != nullptr) ? static_cast<double>(row_mult[i]) : 1.0;
          if (mult == 0.0) {
            return;
          }
          const double w = (weights_ != nullptr) ? (static_cast<double>(weights_[i]) * mult) : mult;
          *sl += static_cast<double>(label_[i]) * w;
          *sw += w;
        });
    double sum_l = sum_lw.first;
    double sum_w = sum_lw.second;
    if (Network::num_machines() > 1) {
      sum_l = Network::GlobalSyncUpBySum(sum_l);
      sum_w = Network::GlobalSyncUpBySum(sum_w);
    }
    if (sum_w <= 0.0) {
      *out_mean = 0.0;
      *out_log_std = 0.0;
      return;
    }
    const double mean = sum_l / sum_w;
    double sum_sq = Threading::ParallelSum<data_size_t>(
        num_data_, deterministic_, [this, row_mult, mean](data_size_t i) {
          const double mult = (row_mult != nullptr) ? static_cast<double>(row_mult[i]) : 1.0;
          if (mult == 0.0) {
            return 0.0;
          }
          const double w = (weights_ != nullptr) ? (static_cast<double>(weights_[i]) * mult) : mult;
          const double d = static_cast<double>(label_[i]) - mean;
          return w * d * d;
        });
    if (Network::num_machines() > 1) {
      sum_sq = Network::GlobalSyncUpBySum(sum_sq);
    }
    const double var = std::max(sum_sq / sum_w, kUncertaintyInitVarFloor);
    const double raw_log_std = 0.5 * std::log(var);
    if (raw_log_std < kUncertaintyLogStdMin || raw_log_std > kUncertaintyLogStdMax) {
      Log::Warning("rmse_with_uncertainty initial log-std (%.3f) exceeds clamp [%.1f, %.1f]; "
                   "consider rescaling targets to a moderate magnitude.",
                   raw_log_std, kUncertaintyLogStdMin, kUncertaintyLogStdMax);
    }
    *out_mean = mean;
    *out_log_std = ClampUncertaintyLogStd(raw_log_std);
  }

  data_size_t num_data_ = 0;
  const label_t* label_ = nullptr;
  const label_t* weights_ = nullptr;
  bool deterministic_ = false;
  double init_mean_ = 0.0;
  double init_log_std_ = 0.0;
};

}  // namespace Falcata

#endif  // FALCATA_SRC_OBJECTIVE_RMSE_WITH_UNCERTAINTY_OBJECTIVE_HPP_
