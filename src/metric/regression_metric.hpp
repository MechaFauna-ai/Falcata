/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_METRIC_REGRESSION_METRIC_HPP_
#define FALCATA_SRC_METRIC_REGRESSION_METRIC_HPP_

#include <Falcata/metric.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/threading.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "../objective/distributional_math.hpp"

#ifdef USE_METAL
#include "../boosting/metal/metal_boosting_ops.hpp"
#endif  // USE_METAL

namespace Falcata {

#ifdef USE_METAL
inline bool TryMetalCountDevianceEval(metal::MetalCountMetricKind kind,
                                      const Config& config,
                                      data_size_t num_data,
                                      const double* score,
                                      const label_t* label,
                                      const label_t* weights,
                                      const ObjectiveFunction* objective,
                                      double param,
                                      double* out_sum_loss) {
  if (config.device_type != std::string("metal")) {
    return false;
  }
  metal::MetalScoreTransformKind tx = metal::MetalScoreTransformKind::kIdentity;
  if (objective != nullptr) {
    const auto desc = objective->DescribeOutputTransform();
    if (desc.kind == ObjectiveFunction::OutputTransformKind::kNone) {
      tx = metal::MetalScoreTransformKind::kIdentity;
    } else if (desc.kind == ObjectiveFunction::OutputTransformKind::kExp) {
      tx = metal::MetalScoreTransformKind::kExp;
    } else {
      return false;
    }
  }
  return metal::MetalCountDevianceReduce(kind, num_data, score, label, weights, tx, param, out_sum_loss);
}
#endif  // USE_METAL
/*!
* \brief Metric for regression task.
* Use static class "PointWiseLossCalculator" to calculate loss point-wise
*/
template<typename PointWiseLossCalculator>
class RegressionMetric: public Metric {
 public:
  explicit RegressionMetric(const Config& config) :config_(config) {
  }

  virtual ~RegressionMetric() {
  }

  const std::vector<std::string>& GetName() const override {
    return name_;
  }

  double factor_to_bigger_better() const override {
    return -1.0f;
  }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    name_.emplace_back(PointWiseLossCalculator::Name());
    metadata.CheckNoNaNLabels("metric", name_.back().c_str());
    num_data_ = num_data;
    // get label
    label_ = metadata.label();
    // get weights
    weights_ = metadata.weights();
    if (weights_ == nullptr) {
      sum_weights_ = static_cast<double>(num_data_);
    } else {
      sum_weights_ = 0.0f;
      for (data_size_t i = 0; i < num_data_; ++i) {
        sum_weights_ += weights_[i];
      }
    }
    for (data_size_t i = 0; i < num_data_; ++i) {
      PointWiseLossCalculator::CheckLabel(label_[i]);
    }
  }

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override {
    double sum_loss = 0.0;
    if (objective == nullptr) {
      if (weights_ == nullptr) {
        sum_loss = Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, score](data_size_t i) {
              return PointWiseLossCalculator::LossOnPoint(label_[i], score[i], config_);
            });
      } else {
        sum_loss = Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, score](data_size_t i) {
              return PointWiseLossCalculator::LossOnPoint(label_[i], score[i], config_) * weights_[i];
            });
      }
    } else {
      if (weights_ == nullptr) {
        sum_loss = Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, score, objective](data_size_t i) {
              double t = 0;
              objective->ConvertOutput(&score[i], &t);
              return PointWiseLossCalculator::LossOnPoint(label_[i], t, config_);
            });
      } else {
        sum_loss = Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, score, objective](data_size_t i) {
              double t = 0;
              objective->ConvertOutput(&score[i], &t);
              return PointWiseLossCalculator::LossOnPoint(label_[i], t, config_) * weights_[i];
            });
      }
    }
    double loss = PointWiseLossCalculator::AverageLoss(sum_loss, sum_weights_);
    return std::vector<double>(1, loss);
  }

  inline static double AverageLoss(double sum_loss, double sum_weights) {
    return sum_loss / sum_weights;
  }

  inline static void CheckLabel(label_t) {
  }

 protected:
  /*! \brief Number of data */
  data_size_t num_data_;
  /*! \brief Pointer of label */
  const label_t* label_;
  /*! \brief Pointer of weighs */
  const label_t* weights_;
  /*! \brief Sum weights */
  double sum_weights_;
  /*! \brief Name of this test set */
  Config config_;
  std::vector<std::string> name_;
};

/*! \brief RMSE loss for regression task */
class RMSEMetric: public RegressionMetric<RMSEMetric> {
 public:
  explicit RMSEMetric(const Config& config) :RegressionMetric<RMSEMetric>(config) {}

  inline static double LossOnPoint(label_t label, double score, const Config&) {
    return (score - label)*(score - label);
  }

  inline static double AverageLoss(double sum_loss, double sum_weights) {
    // need sqrt the result for RMSE loss
    return std::sqrt(sum_loss / sum_weights);
  }

  inline static const char* Name() {
    return "rmse";
  }
};

/*! \brief L2 loss for regression task */
class L2Metric: public RegressionMetric<L2Metric> {
 public:
  explicit L2Metric(const Config& config) :RegressionMetric<L2Metric>(config) {}

  inline static double LossOnPoint(label_t label, double score, const Config&) {
    return (score - label)*(score - label);
  }

  inline static const char* Name() {
    return "l2";
  }
};

/*! \brief Quantile loss for regression task */
class QuantileMetric : public RegressionMetric<QuantileMetric> {
 public:
  explicit QuantileMetric(const Config& config) :RegressionMetric<QuantileMetric>(config) {
  }

  inline static double LossOnPoint(label_t label, double score, const Config& config) {
    double delta = label - score;
    if (delta < 0) {
      return (config.alpha - 1.0f) * delta;
    } else {
      return config.alpha * delta;
    }
  }

  inline static const char* Name() {
    return "quantile";
  }
};


/*! \brief L1 loss for regression task */
class L1Metric: public RegressionMetric<L1Metric> {
 public:
  explicit L1Metric(const Config& config) :RegressionMetric<L1Metric>(config) {}

  inline static double LossOnPoint(label_t label, double score, const Config&) {
    return std::fabs(score - label);
  }
  inline static const char* Name() {
    return "l1";
  }
};

/*! \brief Huber loss for regression task */
class HuberLossMetric: public RegressionMetric<HuberLossMetric> {
 public:
  explicit HuberLossMetric(const Config& config) :RegressionMetric<HuberLossMetric>(config) {
  }

  inline static double LossOnPoint(label_t label, double score, const Config& config) {
    const double diff = score - label;
    if (std::abs(diff) <= config.alpha) {
      return 0.5f * diff * diff;
    } else {
      return config.alpha * (std::abs(diff) - 0.5f * config.alpha);
    }
  }

  inline static const char* Name() {
    return "huber";
  }
};

/*! \brief Fair loss for regression task */
// http://research.microsoft.com/en-us/um/people/zhang/INRIA/Publis/Tutorial-Estim/node24.html
class FairLossMetric: public RegressionMetric<FairLossMetric> {
 public:
  explicit FairLossMetric(const Config& config) :RegressionMetric<FairLossMetric>(config) {
  }

  inline static double LossOnPoint(label_t label, double score, const Config& config) {
    const double x = std::fabs(score - label);
    const double c = config.fair_c;
    return c * x - c * c * std::log1p(x / c);
  }

  inline static const char* Name() {
    return "fair";
  }
};

/*! \brief Poisson regression loss for regression task */
class PoissonMetric: public RegressionMetric<PoissonMetric> {
 public:
  explicit PoissonMetric(const Config& config) :RegressionMetric<PoissonMetric>(config) {
  }

  inline static double LossOnPoint(label_t label, double score, const Config&) {
    const double eps = 1e-10f;
    if (score < eps) {
      score = eps;
    }
    return score - label * std::log(score);
  }
  inline static const char* Name() {
    return "poisson";
  }
};


/*! \brief MAPE regression loss for regression task */
class MAPEMetric : public RegressionMetric<MAPEMetric> {
 public:
  explicit MAPEMetric(const Config& config) :RegressionMetric<MAPEMetric>(config) {
  }

  inline static double LossOnPoint(label_t label, double score, const Config&) {
    return std::fabs((label - score)) / std::max(1.0f, std::fabs(label));
  }
  inline static const char* Name() {
    return "mape";
  }
};

class GammaMetric : public RegressionMetric<GammaMetric> {
 public:
  explicit GammaMetric(const Config& config) :RegressionMetric<GammaMetric>(config) {
  }

  inline static double LossOnPoint(label_t label, double score, const Config&) {
    const double psi = 1.0;
    const double theta = -1.0 / score;
    const double a = psi;
    const double b = -Common::SafeLog(-theta);
    const double c = 1. / psi * Common::SafeLog(label / psi) - Common::SafeLog(label) - 0;  // 0 = std::lgamma(1.0 / psi) = std::lgamma(1.0);
    return -((label * theta - b) / a + c);
  }
  inline static const char* Name() {
    return "gamma";
  }

  inline static void CheckLabel(label_t label) {
    if (!(label > 0)) {
      Log::Fatal("Metric %s requires positive labels, but found %g", Name(), static_cast<double>(label));
    }
  }
};


class GammaDevianceMetric : public RegressionMetric<GammaDevianceMetric> {
 public:
  explicit GammaDevianceMetric(const Config& config) :RegressionMetric<GammaDevianceMetric>(config) {
  }

  inline static double LossOnPoint(label_t label, double score, const Config&) {
    const double epsilon = 1.0e-9;
    const double tmp = label / (score + epsilon);
    return tmp - Common::SafeLog(tmp) - 1;
  }
  inline static const char* Name() {
    return "gamma_deviance";
  }
  // total (not weight-averaged) deviance on purpose, matching LightGBM's gamma_deviance
  inline static double AverageLoss(double sum_loss, double) {
    return sum_loss * 2;
  }
  #ifdef USE_METAL
  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override {
    double sum_loss = 0.0;
    if (TryMetalCountDevianceEval(metal::MetalCountMetricKind::kGammaDeviance, config_, num_data_,
                                  score, label_, weights_, objective, 0.0, &sum_loss)) {
      return std::vector<double>(1, AverageLoss(sum_loss, sum_weights_));
    }
    return RegressionMetric<GammaDevianceMetric>::Eval(score, objective);
  }
  #endif  // USE_METAL
  inline static void CheckLabel(label_t label) {
    if (!(label > 0)) {
      Log::Fatal("Metric %s requires positive labels, but found %g", Name(), static_cast<double>(label));
    }
  }
};

class TweedieMetric : public RegressionMetric<TweedieMetric> {
 public:
  explicit TweedieMetric(const Config& config) :RegressionMetric<TweedieMetric>(config) {
  }

  inline static double LossOnPoint(label_t label, double score, const Config& config) {
    const double rho = config.tweedie_variance_power;
    const double eps = 1e-10f;
    if (score < eps) {
      score = eps;
    }
    const double a = label * std::exp((1 - rho) * std::log(score)) / (1 - rho);
    const double b = std::exp((2 - rho) * std::log(score)) / (2 - rho);
    return -a + b;
  }
  inline static const char* Name() {
    return "tweedie";
  }
};

/*! \brief Mean Poisson residual deviance: mean(2 * (y * log(y / mu) - (y - mu))) */
class PoissonDevianceMetric : public RegressionMetric<PoissonDevianceMetric> {
 public:
  explicit PoissonDevianceMetric(const Config& config) : RegressionMetric<PoissonDevianceMetric>(config) {
  }

  inline static double LossOnPoint(label_t label, double score, const Config&) {
    const double eps = 1e-10;
    const double mu = score < eps ? eps : score;
    const double y = static_cast<double>(label);
    const double log_term = (y > 0.0) ? y * std::log(y / mu) : 0.0;
    const double dev = 2.0 * (log_term - (y - mu));
    return dev > 0.0 ? dev : 0.0;
  }

  inline static const char* Name() {
    return "poisson_deviance";
  }

  #ifdef USE_METAL
  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override {
    double sum_loss = 0.0;
    if (TryMetalCountDevianceEval(metal::MetalCountMetricKind::kPoissonDeviance, config_, num_data_,
                                  score, label_, weights_, objective, 0.0, &sum_loss)) {
      return std::vector<double>(1, AverageLoss(sum_loss, sum_weights_));
    }
    return RegressionMetric<PoissonDevianceMetric>::Eval(score, objective);
  }
  #endif  // USE_METAL

  inline static void CheckLabel(label_t label) {
    if (label < 0) {
      Log::Fatal("Metric %s requires non-negative labels, but found %g", Name(), static_cast<double>(label));
    }
  }
};

/*! \brief Mean Gamma residual deviance: mean(2 * (log(mu / y) + y / mu - 1)) */
class MeanGammaDevianceMetric : public RegressionMetric<MeanGammaDevianceMetric> {
 public:
  explicit MeanGammaDevianceMetric(const Config& config) : RegressionMetric<MeanGammaDevianceMetric>(config) {
  }

  inline static double LossOnPoint(label_t label, double score, const Config&) {
    const double eps = 1e-10;
    const double mu = score < eps ? eps : score;
    const double y = static_cast<double>(label);
    const double ratio = y / mu;
    const double dev = 2.0 * (ratio - std::log(ratio) - 1.0);
    return dev > 0.0 ? dev : 0.0;
  }

  inline static const char* Name() {
    return "mean_gamma_deviance";
  }

  #ifdef USE_METAL
  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override {
    double sum_loss = 0.0;
    if (TryMetalCountDevianceEval(metal::MetalCountMetricKind::kMeanGammaDeviance, config_, num_data_,
                                  score, label_, weights_, objective, 0.0, &sum_loss)) {
      return std::vector<double>(1, AverageLoss(sum_loss, sum_weights_));
    }
    return RegressionMetric<MeanGammaDevianceMetric>::Eval(score, objective);
  }
  #endif  // USE_METAL

  inline static void CheckLabel(label_t label) {
    if (!(label > 0)) {
      Log::Fatal("Metric %s requires positive labels, but found %g", Name(), static_cast<double>(label));
    }
  }
};

/*! \brief Mean Tweedie residual deviance matching sklearn.metrics.mean_tweedie_deviance */
class TweedieDevianceMetric : public RegressionMetric<TweedieDevianceMetric> {
 public:
  explicit TweedieDevianceMetric(const Config& config) : RegressionMetric<TweedieDevianceMetric>(config) {
  }

  inline static double LossOnPoint(label_t label, double score, const Config& config) {
    const double p = config.tweedie_variance_power;
    const double eps = 1e-10;
    const double mu = score < eps ? eps : score;
    const double y = static_cast<double>(label);
    if (std::fabs(p - 1.0) < 1e-12) {
      const double log_term = (y > 0.0) ? y * std::log(y / mu) : 0.0;
      const double dev = 2.0 * (log_term - (y - mu));
      return dev > 0.0 ? dev : 0.0;
    }
    const double term1 = (y > 0.0) ? (std::pow(y, 2.0 - p) / ((1.0 - p) * (2.0 - p))) : 0.0;
    const double term2 = (y * std::pow(mu, 1.0 - p)) / (1.0 - p);
    const double term3 = std::pow(mu, 2.0 - p) / (2.0 - p);
    const double dev = 2.0 * (term1 - term2 + term3);
    return dev > 0.0 ? dev : 0.0;
  }

  inline static const char* Name() {
    return "tweedie_deviance";
  }

  #ifdef USE_METAL
  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override {
    double sum_loss = 0.0;
    if (TryMetalCountDevianceEval(metal::MetalCountMetricKind::kTweedieDeviance, config_, num_data_,
                                  score, label_, weights_, objective, config_.tweedie_variance_power, &sum_loss)) {
      return std::vector<double>(1, AverageLoss(sum_loss, sum_weights_));
    }
    return RegressionMetric<TweedieDevianceMetric>::Eval(score, objective);
  }
  #endif  // USE_METAL

  inline static void CheckLabel(label_t label) {
    if (label < 0) {
      Log::Fatal("Metric %s requires non-negative labels, but found %g", Name(), static_cast<double>(label));
    }
  }
};

/*! \brief Negative Binomial negative log-likelihood (mean per sample) */
class NegBinMetric : public RegressionMetric<NegBinMetric> {
 public:
  explicit NegBinMetric(const Config& config) : RegressionMetric<NegBinMetric>(config) {
  }

  inline static double LossOnPointWithDispersion(label_t label, double score, double r) {
    const double eps = 1e-10;
    const double mu = score < eps ? eps : score;
    const double y = static_cast<double>(label);
    const double log_mu_r = std::log(mu + r);
    double nll = DistLgamma(r) + DistLgamma(y + 1.0) - DistLgamma(y + r) + r * (log_mu_r - std::log(r));
    if (y > 0.0) {
      nll += y * (log_mu_r - std::log(mu));
    }
    return nll;
  }

  inline static double LossOnPoint(label_t label, double score, const Config& config) {
    return LossOnPointWithDispersion(label, score, config.negbin_dispersion);
  }

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override {
    const double r = (objective != nullptr && objective->GetNegBinDispersion() > 0.0)
                         ? objective->GetNegBinDispersion()
                         : config_.negbin_dispersion;
    double sum_loss = 0.0;
    #ifdef USE_METAL
    if (TryMetalCountDevianceEval(metal::MetalCountMetricKind::kNegBinNLL, config_, num_data_,
                                  score, label_, weights_, objective, r, &sum_loss)) {
      return std::vector<double>(1, AverageLoss(sum_loss, sum_weights_));
    }
    #endif  // USE_METAL
    if (objective == nullptr) {
      if (weights_ == nullptr) {
        sum_loss = Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, score, r](data_size_t i) {
              return LossOnPointWithDispersion(label_[i], score[i], r);
            });
      } else {
        sum_loss = Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, score, r](data_size_t i) {
              return LossOnPointWithDispersion(label_[i], score[i], r) * weights_[i];
            });
      }
    } else {
      if (weights_ == nullptr) {
        sum_loss = Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, score, objective, r](data_size_t i) {
              double t = 0.0;
              objective->ConvertOutput(&score[i], &t);
              return LossOnPointWithDispersion(label_[i], t, r);
            });
      } else {
        sum_loss = Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, score, objective, r](data_size_t i) {
              double t = 0.0;
              objective->ConvertOutput(&score[i], &t);
              return LossOnPointWithDispersion(label_[i], t, r) * weights_[i];
            });
      }
    }
    return std::vector<double>(1, AverageLoss(sum_loss, sum_weights_));
  }

  inline static const char* Name() {
    return "negbin";
  }

  inline static void CheckLabel(label_t label) {
    if (label < 0) {
      Log::Fatal("Metric %s requires non-negative labels, but found %g", Name(), static_cast<double>(label));
    }
  }
};

/*! \brief Mean Negative Binomial residual deviance: mean(2 * (y*log(y/mu) - (y+r)*log((y+r)/(mu+r)))) */
class NegBinDevianceMetric : public RegressionMetric<NegBinDevianceMetric> {
 public:
  explicit NegBinDevianceMetric(const Config& config) : RegressionMetric<NegBinDevianceMetric>(config) {
  }

  inline static double LossOnPointWithDispersion(label_t label, double score, double r) {
    const double eps = 1e-10;
    const double mu = score < eps ? eps : score;
    const double y = static_cast<double>(label);
    const double t1 = (y > 0.0) ? y * std::log(y / mu) : 0.0;
    const double t2 = (y + r) * std::log((y + r) / (mu + r));
    const double dev = 2.0 * (t1 - t2);
    return dev > 0.0 ? dev : 0.0;
  }

  inline static double LossOnPoint(label_t label, double score, const Config& config) {
    return LossOnPointWithDispersion(label, score, config.negbin_dispersion);
  }

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override {
    const double r = (objective != nullptr && objective->GetNegBinDispersion() > 0.0)
                         ? objective->GetNegBinDispersion()
                         : config_.negbin_dispersion;
    double sum_loss = 0.0;
    #ifdef USE_METAL
    if (TryMetalCountDevianceEval(metal::MetalCountMetricKind::kNegBinDeviance, config_, num_data_,
                                  score, label_, weights_, objective, r, &sum_loss)) {
      return std::vector<double>(1, AverageLoss(sum_loss, sum_weights_));
    }
    #endif  // USE_METAL
    if (objective == nullptr) {
      if (weights_ == nullptr) {
        sum_loss = Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, score, r](data_size_t i) {
              return LossOnPointWithDispersion(label_[i], score[i], r);
            });
      } else {
        sum_loss = Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, score, r](data_size_t i) {
              return LossOnPointWithDispersion(label_[i], score[i], r) * weights_[i];
            });
      }
    } else {
      if (weights_ == nullptr) {
        sum_loss = Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, score, objective, r](data_size_t i) {
              double t = 0.0;
              objective->ConvertOutput(&score[i], &t);
              return LossOnPointWithDispersion(label_[i], t, r);
            });
      } else {
        sum_loss = Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, score, objective, r](data_size_t i) {
              double t = 0.0;
              objective->ConvertOutput(&score[i], &t);
              return LossOnPointWithDispersion(label_[i], t, r) * weights_[i];
            });
      }
    }
    return std::vector<double>(1, AverageLoss(sum_loss, sum_weights_));
  }

  inline static const char* Name() {
    return "negbin_deviance";
  }

  inline static void CheckLabel(label_t label) {
    if (label < 0) {
      Log::Fatal("Metric %s requires non-negative labels, but found %g", Name(), static_cast<double>(label));
    }
  }
};


class R2Metric: public Metric {
 public:
  explicit R2Metric(const Config& config) :config_(config) {}
  const std::vector<std::string>& GetName() const override {
    return name_;
  }

  double factor_to_bigger_better() const override {
    return 1.0f;
  }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    name_.emplace_back("r2");
    metadata.CheckNoNaNLabels("metric", name_.back().c_str());
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();

    double sum_label = 0.0;
    if (weights_ == nullptr) {
      sum_weights_ = static_cast<double>(num_data_);
      sum_label = Threading::ParallelSumFixedChunks<data_size_t>(
          num_data_, [this](data_size_t i) {
            return static_cast<double>(label_[i]);
          });
    } else {
      auto sums = Threading::ParallelSum2FixedChunks<data_size_t>(
          num_data_, [this](data_size_t i, double* sw, double* sl) {
            *sw += weights_[i];
            *sl += static_cast<double>(label_[i]) * weights_[i];
          });
      sum_weights_ = sums.first;
      sum_label = sums.second;
    }
    label_mean_ = sum_label / sum_weights_;

    if (weights_ == nullptr) {
      total_sum_squares_ = Threading::ParallelSumFixedChunks<data_size_t>(
          num_data_, [this](data_size_t i) {
            double diff = label_[i] - label_mean_;
            return diff * diff;
          });
    } else {
      total_sum_squares_ = Threading::ParallelSumFixedChunks<data_size_t>(
          num_data_, [this](data_size_t i) {
            double diff = label_[i] - label_mean_;
            return diff * diff * weights_[i];
          });
    }
  }

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override {
    double residual_sum_squares = 0.0;
    if (objective == nullptr) {
      if (weights_ == nullptr) {
        residual_sum_squares = Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, score](data_size_t i) {
              double diff = label_[i] - score[i];
              return diff * diff;
            });
      } else {
        residual_sum_squares = Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, score](data_size_t i) {
              double diff = label_[i] - score[i];
              return diff * diff * weights_[i];
            });
      }
    } else {
      if (weights_ == nullptr) {
        residual_sum_squares = Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, score, objective](data_size_t i) {
              double t = 0;
              objective->ConvertOutput(&score[i], &t);
              double diff = label_[i] - t;
              return diff * diff;
            });
      } else {
        residual_sum_squares = Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, score, objective](data_size_t i) {
              double t = 0;
              objective->ConvertOutput(&score[i], &t);
              double diff = label_[i] - t;
              return diff * diff * weights_[i];
            });
      }
    }

    double r2 = 1.0 - (residual_sum_squares / total_sum_squares_);
    if (std::fabs(total_sum_squares_) < kZeroThreshold) {
      return std::vector<double>(1, std::fabs(residual_sum_squares) < kZeroThreshold ? 1.0 : 0.0);
    }
    return std::vector<double>(1, r2);
  }

 protected:
  data_size_t num_data_;
  const label_t* label_;
  const label_t* weights_;
  double sum_weights_;
  Config config_;
  std::vector<std::string> name_;

  // Custom members for R2 calculation
  double label_mean_;
  double total_sum_squares_;
};


}  // namespace Falcata
#endif   // FALCATA_SRC_METRIC_REGRESSION_METRIC_HPP_
