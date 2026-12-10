/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_BINARY_OBJECTIVE_HPP_
#define FALCATA_SRC_OBJECTIVE_BINARY_OBJECTIVE_HPP_

#include <Falcata/network.h>
#include <Falcata/objective_function.h>
#include <Falcata/utils/threading.h>

#include <string>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace Falcata {
/*!
* \brief Objective function for binary classification
*/
class BinaryLogloss: public ObjectiveFunction {
 public:
  explicit BinaryLogloss(const Config& config,
                         std::function<bool(label_t)> is_pos = nullptr)
      : deterministic_(config.deterministic) {
    sigmoid_ = static_cast<double>(config.sigmoid);
    if (sigmoid_ <= 0.0) {
      Log::Fatal("Sigmoid parameter %f should be greater than zero", sigmoid_);
    }
    is_unbalance_ = config.is_unbalance;
    scale_pos_weight_ = static_cast<double>(config.scale_pos_weight);
    focal_gamma_ = static_cast<double>(config.focal_gamma);
    focal_alpha_ = static_cast<double>(config.focal_alpha);
    max_delta_step_zero_ = config.max_delta_step <= 0.0;
    if (focal_gamma_ < 0.0) {
      Log::Fatal("focal_gamma %f should be non-negative", focal_gamma_);
    }
    if (focal_alpha_ >= 0.0 && (focal_alpha_ <= 0.0 || focal_alpha_ >= 1.0)) {
      Log::Fatal("focal_alpha %f should be in (0, 1) when enabled (or negative to disable)", focal_alpha_);
    }
    if (is_unbalance_ && std::fabs(scale_pos_weight_ - 1.0f) > 1e-6) {
      Log::Fatal("Cannot set is_unbalance and scale_pos_weight at the same time");
    }
    if (focal_alpha_ >= 0.0 && (is_unbalance_ || std::fabs(scale_pos_weight_ - 1.0f) > 1e-6)) {
      Log::Fatal("Cannot set focal_alpha at the same time with is_unbalance or scale_pos_weight");
    }
    is_pos_ = is_pos;
    if (is_pos_ == nullptr) {
      is_pos_ = DefaultLabelPredicate();
    }
  }

  explicit BinaryLogloss(const std::vector<std::string>& strs)
      : BinaryLogloss(Config()) {
    sigmoid_ = -1;
    for (auto str : strs) {
      auto tokens = Common::Split(str.c_str(), ':');
      if (tokens.size() == 2) {
        if (tokens[0] == std::string("sigmoid")) {
          Common::Atof(tokens[1].c_str(), &sigmoid_);
        }
      }
    }
    if (sigmoid_ <= 0.0) {
      Log::Fatal("Sigmoid parameter %f should be greater than zero", sigmoid_);
    }
  }

  ~BinaryLogloss() {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();
    data_size_t cnt_positive = 0;
    data_size_t cnt_negative = 0;
    // count for positive and negative samples
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) reduction(+:cnt_positive, cnt_negative)
    for (data_size_t i = 0; i < num_data_; ++i) {
      if (is_pos_(label_[i])) {
        ++cnt_positive;
      } else {
        ++cnt_negative;
      }
    }
    num_pos_data_ = cnt_positive;
    if (Network::num_machines() > 1) {
      cnt_positive = Network::GlobalSyncUpBySum(cnt_positive);
      cnt_negative = Network::GlobalSyncUpBySum(cnt_negative);
    }
    need_train_ = true;
    if (cnt_negative == 0 || cnt_positive == 0) {
      Log::Warning("Contains only one class");
      // not need to boost.
      need_train_ = false;
    }
    Log::Info("Number of positive: %d, number of negative: %d", cnt_positive, cnt_negative);
    // Extreme class imbalance destabilizes plain logloss boosting: near-pure
    // leaves get huge outputs, raw scores run away (measured |raw| ~1e6 on
    // 580:1 fraud data across seeds and devices, upstream alike) and the
    // model degrades as training continues. Capping the per-leaf output is
    // the standard remedy (XGBoost documents max_delta_step=1 for exactly
    // this); measured here it repairs fraud from collapsing runs to AUC
    // ~0.978. Automatic classification step limits guard new training by
    // default; keep this warning for training that remains unconstrained.
    if (max_delta_step_zero_ && cnt_positive > 0 && cnt_negative > 0) {
      const double imbalance = cnt_positive > cnt_negative ?
          static_cast<double>(cnt_positive) / cnt_negative :
          static_cast<double>(cnt_negative) / cnt_positive;
      if (imbalance >= 50.0) {
        Log::Warning("Extreme class imbalance (%.0f:1). Binary logloss can "
                     "diverge in this regime (raw scores run away); setting "
                     "max_delta_step=1 is the standard stabilization.",
                     imbalance);
      }
    }
    // use -1 for negative class, and 1 for positive class
    label_val_[0] = -1;
    label_val_[1] = 1;
    // weight for label
    label_weights_[0] = 1.0f;
    label_weights_[1] = 1.0f;
    // if using unbalance, change the labels weight
    if (is_unbalance_ && cnt_positive > 0 && cnt_negative > 0) {
      if (cnt_positive > cnt_negative) {
        label_weights_[1] = 1.0f;
        label_weights_[0] = static_cast<double>(cnt_positive) / cnt_negative;
      } else {
        label_weights_[1] = static_cast<double>(cnt_negative) / cnt_positive;
        label_weights_[0] = 1.0f;
      }
    }
    label_weights_[1] *= scale_pos_weight_;
    if (focal_alpha_ >= 0.0) {
      label_weights_[1] = focal_alpha_;
      label_weights_[0] = 1.0 - focal_alpha_;
    }
  }

  // Exact analytical first derivative and convex-floored second derivative of Focal Loss
  // L(z) = -(1 - p_t)^gamma * log(p_t), where p_t = sigmoid(label * s * z), q_t = 1 - p_t.
  // For x << 0, L(x) is mildly concave; flooring h at the focal-weighted BCE curvature
  // s^2 * p_t * q_t^(gamma + 1) keeps h strictly positive while remaining exact everywhere L is convex.
  inline static void FocalGradHess(const double score, const int label, const double sigmoid,
                                   const double gamma, double* out_g, double* out_h) {
    const double x = static_cast<double>(label) * sigmoid * score;
    double pt, qt, log_pt;
    if (x >= 0.0) {
      const double emx = std::exp(-x);
      const double inv = 1.0 / (1.0 + emx);
      pt = inv;
      qt = emx * inv;
      log_pt = -std::log1p(emx);
    } else {
      const double ex = std::exp(x);
      const double inv = 1.0 / (1.0 + ex);
      pt = ex * inv;
      qt = inv;
      log_pt = x - std::log1p(ex);
    }
    const double qg = (gamma == 1.0) ? qt : (gamma == 2.0 ? qt * qt : std::pow(qt, gamma));
    *out_g = static_cast<double>(label) * sigmoid * qg * (gamma * pt * log_pt - qt);
    const double h_exact = sigmoid * sigmoid * pt * qg *
        (gamma * (qt - gamma * pt) * log_pt + (2.0 * gamma + 1.0) * qt);
    const double h_gn = sigmoid * sigmoid * pt * qg * qt;
    *out_h = (h_exact > h_gn) ? h_exact : h_gn;
  }

  // Solve sum_pos * w_pos * g+(u) + sum_neg * w_neg * g-(u) = 0 for u = sigmoid * z via bisection.
  inline static double SolveFocalInitScore(const double sum_pos, const double sum_neg,
                                           const double w_pos, const double w_neg,
                                           const double sigmoid, const double gamma) {
    const double pos_mass = std::max<double>(sum_pos, kEpsilon) * w_pos;
    const double neg_mass = std::max<double>(sum_neg, kEpsilon) * w_neg;
    if (gamma == 0.0) {
      return std::log(pos_mass / neg_mass) / sigmoid;
    }
    auto eval_deriv = [pos_mass, neg_mass, gamma](const double u) -> double {
      double p, q, log_p, log_q;
      if (u >= 0.0) {
        const double emu = std::exp(-u);
        const double inv = 1.0 / (1.0 + emu);
        p = inv;
        q = emu * inv;
        log_p = -std::log1p(emu);
        log_q = -u - std::log1p(emu);
      } else {
        const double eu = std::exp(u);
        const double inv = 1.0 / (1.0 + eu);
        p = eu * inv;
        q = inv;
        log_p = u - std::log1p(eu);
        log_q = -std::log1p(eu);
      }
      const double qg = (gamma == 1.0) ? q : (gamma == 2.0 ? q * q : std::pow(q, gamma));
      const double pg = (gamma == 1.0) ? p : (gamma == 2.0 ? p * p : std::pow(p, gamma));
      const double gp = qg * (gamma * p * log_p - q);
      const double gn = -pg * (gamma * q * log_q - p);
      return pos_mass * gp + neg_mass * gn;
    };
    double lo = -20.0;
    double hi = 20.0;
    // Dynamically expand bounds until the strictly increasing derivative changes sign.
    for (int expand = 0; expand < 6 && eval_deriv(lo) > 0.0; ++expand) {
      lo *= 2.0;
    }
    for (int expand = 0; expand < 6 && eval_deriv(hi) < 0.0; ++expand) {
      hi *= 2.0;
    }
    for (int iter = 0; iter < 64; ++iter) {
      const double u = 0.5 * (lo + hi);
      if (eval_deriv(u) < 0.0) {
        lo = u;
      } else {
        hi = u;
      }
    }
    return 0.5 * (lo + hi) / sigmoid;
  }

  void GetGradients(const double* score, score_t* gradients, score_t* hessians) const override {
    if (!need_train_) {
      return;
    }
    const bool use_default_label = is_pos_.target<DefaultLabelPredicate>() != nullptr;
    if (focal_gamma_ > 0.0) {
      if (weights_ == nullptr) {
        #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
        for (data_size_t i = 0; i < num_data_; ++i) {
          const int is_pos = use_default_label ? label_[i] > 0 : is_pos_(label_[i]);
          const int label = label_val_[is_pos];
          const double label_weight = label_weights_[is_pos];
          double g = 0.0, h = 0.0;
          FocalGradHess(score[i], label, sigmoid_, focal_gamma_, &g, &h);
          gradients[i] = static_cast<score_t>(g * label_weight);
          hessians[i] = static_cast<score_t>(h * label_weight);
        }
      } else {
        #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
        for (data_size_t i = 0; i < num_data_; ++i) {
          const int is_pos = use_default_label ? label_[i] > 0 : is_pos_(label_[i]);
          const int label = label_val_[is_pos];
          const double label_weight = label_weights_[is_pos] * weights_[i];
          double g = 0.0, h = 0.0;
          FocalGradHess(score[i], label, sigmoid_, focal_gamma_, &g, &h);
          gradients[i] = static_cast<score_t>(g * label_weight);
          hessians[i] = static_cast<score_t>(h * label_weight);
        }
      }
      return;
    }
    if (weights_ == nullptr) {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        // get label and label weights
        const int is_pos = use_default_label ? label_[i] > 0 : is_pos_(label_[i]);
        const int label = label_val_[is_pos];
        const double label_weight = label_weights_[is_pos];
        // calculate gradients and hessians
        const double response = -label * sigmoid_ / (1.0f + std::exp(label * sigmoid_ * score[i]));
        const double abs_response = fabs(response);
        gradients[i] = static_cast<score_t>(response * label_weight);
        hessians[i] = static_cast<score_t>(abs_response * (sigmoid_ - abs_response) * label_weight);
      }
    } else {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        // get label and label weights
        const int is_pos = use_default_label ? label_[i] > 0 : is_pos_(label_[i]);
        const int label = label_val_[is_pos];
        const double label_weight = label_weights_[is_pos];
        // calculate gradients and hessians
        const double response = -label * sigmoid_ / (1.0f + std::exp(label * sigmoid_ * score[i]));
        const double abs_response = fabs(response);
        gradients[i] = static_cast<score_t>(response * label_weight * weights_[i]);
        hessians[i] = static_cast<score_t>(abs_response * (sigmoid_ - abs_response) * label_weight * weights_[i]);
      }
    }
  }

  // implement custom average to boost from (if enabled among options)
  double BoostFromScore(int) const override {
    double suml = 0.0;
    double sumw = 0.0;
    if (weights_ != nullptr) {
      auto sums = Threading::ParallelSum2<data_size_t>(
          num_data_, deterministic_, [this](data_size_t i, double* sl, double* sw) {
            *sl += is_pos_(label_[i]) * weights_[i];
            *sw += weights_[i];
          });
      suml = sums.first;
      sumw = sums.second;
    } else {
      sumw = static_cast<double>(num_data_);
      suml = Threading::ParallelSum<data_size_t>(
          num_data_, deterministic_, [this](data_size_t i) {
            return static_cast<double>(is_pos_(label_[i]));
          });
    }
    if (Network::num_machines() > 1) {
      suml = Network::GlobalSyncUpBySum(suml);
      sumw = Network::GlobalSyncUpBySum(sumw);
    }
    double pavg = suml / sumw;
    pavg = std::min(pavg, 1.0 - kEpsilon);
    pavg = std::max<double>(pavg, kEpsilon);
    double initscore = (focal_gamma_ > 0.0 || focal_alpha_ >= 0.0) ?
        SolveFocalInitScore(pavg, 1.0 - pavg, label_weights_[1], label_weights_[0], sigmoid_, focal_gamma_) :
        std::log(pavg / (1.0f - pavg)) / sigmoid_;
    Log::Info("[%s:%s]: pavg=%f -> initscore=%f", GetName(), __func__, pavg, initscore);
    return initscore;
  }

  double BoostFromScoreWithRowMult(int class_id, const uint8_t* row_mult) const override {
    if (row_mult == nullptr) {
      return BoostFromScore(class_id);
    }
    auto sums = Threading::ParallelSum2<data_size_t>(
        num_data_, deterministic_, [this, row_mult](data_size_t i, double* sl, double* sw) {
          const uint8_t m = row_mult[i];
          if (m == 0u) return;
          const double w = (weights_ != nullptr) ? (static_cast<double>(weights_[i]) * static_cast<double>(m))
                                                 : static_cast<double>(m);
          *sl += static_cast<double>(is_pos_(label_[i])) * w;
          *sw += w;
        });
    double suml = sums.first;
    double sumw = sums.second;
    if (Network::num_machines() > 1) {
      suml = Network::GlobalSyncUpBySum(suml);
      sumw = Network::GlobalSyncUpBySum(sumw);
    }
    if (sumw <= 0.0) {
      return 0.0;
    }
    double pavg = suml / sumw;
    pavg = std::min(pavg, 1.0 - kEpsilon);
    pavg = std::max<double>(pavg, kEpsilon);
    double initscore = (focal_gamma_ > 0.0 || focal_alpha_ >= 0.0) ?
        SolveFocalInitScore(pavg, 1.0 - pavg, label_weights_[1], label_weights_[0], sigmoid_, focal_gamma_) :
        std::log(pavg / (1.0f - pavg)) / sigmoid_;
    Log::Info("[%s:%s]: pavg=%f -> initscore=%f", GetName(), __func__, pavg, initscore);
    return initscore;
  }

  bool ClassNeedTrain(int /*class_id*/) const override {
    return need_train_;
  }

  bool ClassNeedTrainWithRowMult(int class_id, const uint8_t* row_mult) const override {
    if (row_mult == nullptr) {
      return ClassNeedTrain(class_id);
    }
    data_size_t cnt_positive = 0;
    data_size_t cnt_negative = 0;
    for (data_size_t i = 0; i < num_data_; ++i) {
      if (row_mult[i] == 0u) continue;
      if (is_pos_(label_[i])) {
        ++cnt_positive;
      } else {
        ++cnt_negative;
      }
    }
    if (Network::num_machines() > 1) {
      cnt_positive = Network::GlobalSyncUpBySum(cnt_positive);
      cnt_negative = Network::GlobalSyncUpBySum(cnt_negative);
    }
    return cnt_positive > 0 && cnt_negative > 0;
  }

  const char* GetName() const override {
    return "binary";
  }

  void ConvertOutput(const double* input, double* output) const override {
    output[0] = 1.0f / (1.0f + std::exp(-sigmoid_ * input[0]));
  }

  OutputTransform DescribeOutputTransform() const override {
    return OutputTransform{OutputTransformKind::kSigmoid, sigmoid_};
  }

  std::string ToString() const override {
    std::stringstream str_buf;
    str_buf << GetName() << " ";
    str_buf << "sigmoid:" << sigmoid_;
    return str_buf.str();
  }

  bool SkipEmptyClass() const override { return true; }

  bool NeedAccuratePrediction() const override { return false; }

  data_size_t NumPositiveData() const override { return num_pos_data_; }

 protected:
  struct DefaultLabelPredicate {
    bool operator()(label_t label) const { return label > 0; }
  };

  /*! \brief Number of data */
  data_size_t num_data_;
  /*! \brief Number of positive samples */
  data_size_t num_pos_data_;
  /*! \brief Pointer of label */
  const label_t* label_;
  /*! \brief True if using unbalance training */
  bool is_unbalance_;
  /*! \brief true when max_delta_step is unconstrained (imbalance warning) */
  bool max_delta_step_zero_ = true;
  /*! \brief Sigmoid parameter */
  double sigmoid_;
  /*! \brief Values for positive and negative labels */
  int label_val_[2];
  /*! \brief Weights for positive and negative labels */
  double label_weights_[2];
  /*! \brief Weights for data */
  const label_t* weights_;
  double scale_pos_weight_;
  double focal_gamma_ = 0.0;
  double focal_alpha_ = -1.0;
  std::function<bool(label_t)> is_pos_;
  bool need_train_;
  const bool deterministic_;
};

}  // namespace Falcata
#endif   // FALCATA_SRC_OBJECTIVE_BINARY_OBJECTIVE_HPP_
