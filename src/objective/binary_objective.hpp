/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_BINARY_OBJECTIVE_HPP_
#define FALCATA_SRC_OBJECTIVE_BINARY_OBJECTIVE_HPP_

#include <Falcata/network.h>
#include <Falcata/objective_function.h>
#include <Falcata/utils/exact_sum.h>
#include <Falcata/utils/threading.h>

#include <string>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <typeinfo>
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
    if (!std::isfinite(sigmoid_) || sigmoid_ <= 0.0) {
      Log::Fatal("Sigmoid parameter %f should be greater than zero", sigmoid_);
    }
    is_unbalance_ = config.is_unbalance;
    scale_pos_weight_ = static_cast<double>(config.scale_pos_weight);
    focal_gamma_ = static_cast<double>(config.focal_gamma);
    focal_alpha_ = static_cast<double>(config.focal_alpha);
    asl_gamma_neg_ = static_cast<double>(config.asl_gamma_neg);
    binary_pos_margin_ = static_cast<double>(config.binary_pos_margin);
    max_delta_step_zero_ =
        config.max_delta_step <= 0.0 && !(config.boosting == std::string("rf") && config.rf_breiman_leaves);
    if (!std::isfinite(focal_gamma_) || focal_gamma_ < 0.0 || focal_gamma_ > 50.0) {
      Log::Fatal("focal_gamma %f should be finite and in [0, 50]", focal_gamma_);
    }
    if (!std::isfinite(asl_gamma_neg_) || asl_gamma_neg_ < 0.0 || asl_gamma_neg_ > 50.0) {
      Log::Fatal("asl_gamma_neg %f should be finite and in [0, 50]", asl_gamma_neg_);
    }
    if (!std::isfinite(binary_pos_margin_) || binary_pos_margin_ < 0.0 || binary_pos_margin_ > 50.0) {
      Log::Fatal("binary_pos_margin %f should be finite and in [0, 50]", binary_pos_margin_);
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
      warn_soft_labels_ = true;
    }
  }

  explicit BinaryLogloss(const std::vector<std::string>& strs)
      : BinaryLogloss(Config()) {
    sigmoid_ = -1;
    for (auto str : strs) {
      auto tokens = Common::Split(str.c_str(), ':');
      if (tokens.size() == 2) {
        if (tokens[0] == std::string("sigmoid")) {
          Common::AtofPrecise(tokens[1].c_str(), &sigmoid_);
        }
      }
    }
    if (!std::isfinite(sigmoid_) || sigmoid_ <= 0.0) {
      Log::Fatal("Sigmoid parameter %f should be greater than zero", sigmoid_);
    }
  }

  ~BinaryLogloss() {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    metadata.CheckNoNaNLabels("objective", GetName());
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();
    data_size_t cnt_positive = 0;
    data_size_t cnt_negative = 0;
    data_size_t cnt_soft = 0;
    // count for positive and negative samples (and labels strictly inside (0, 1), which are probably soft labels)
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) \
      reduction(+:cnt_positive, cnt_negative, cnt_soft)
    for (data_size_t i = 0; i < num_data_; ++i) {
      if (is_pos_(label_[i])) {
        ++cnt_positive;
      } else {
        ++cnt_negative;
      }
      cnt_soft += static_cast<data_size_t>(label_[i] > 0.0f && label_[i] < 1.0f);
    }
    if (warn_soft_labels_ && cnt_soft > 0) {
      Log::Warning("objective=binary needs hard labels, but %d of %d labels lie strictly between 0 and 1, and they "
                   "are not used as probabilities. To train on soft labels (probabilities in [0, 1]), use "
                   "objective=cross_entropy, or soft_labels=True in the Python FalcataClassifier and DiverseEnsemble.",
                   cnt_soft, num_data_);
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
    RecomputeLabelWeights(static_cast<int64_t>(cnt_positive), static_cast<int64_t>(cnt_negative));
    init_label_weights_[0] = label_weights_[0];
    init_label_weights_[1] = label_weights_[1];
    rm_is_full_dataset_ = true;
    last_rm_owner_ = nullptr;
    last_rm_version_ = 0;
  }

  bool is_unbalance() const { return is_unbalance_; }

  void RestoreInitLabelWeights() const {
    label_weights_[0] = init_label_weights_[0];
    label_weights_[1] = init_label_weights_[1];
    rm_is_full_dataset_ = true;
    last_rm_owner_ = nullptr;
    last_rm_version_ = 0;
  }

  void ApplyCountedLabelWeights(int64_t cnt_positive, int64_t cnt_negative,
                                bool is_full_init, const void* owner, uint64_t version) const {
    RecomputeLabelWeights(cnt_positive, cnt_negative);
    if (is_full_init) {
      init_label_weights_[0] = label_weights_[0];
      init_label_weights_[1] = label_weights_[1];
      rm_is_full_dataset_ = true;
      last_rm_owner_ = nullptr;
      last_rm_version_ = 0;
    } else {
      rm_is_full_dataset_ = false;
      last_rm_owner_ = owner;
      last_rm_version_ = version;
    }
  }

  void UpdateRowMult(const uint8_t* host_row_mult,
                     const uint8_t* /*cuda_row_mult*/ = nullptr,
                     const void* owner = nullptr,
                     uint64_t version = 0) const override {
    if (!is_unbalance_) {
      return;
    }
    if (host_row_mult == nullptr) {
      if (!rm_is_full_dataset_) {
        RestoreInitLabelWeights();
      }
      return;
    }
    if (owner != nullptr && !rm_is_full_dataset_ &&
        last_rm_owner_ == owner && last_rm_version_ == version) {
      return;
    }
    int64_t cnt_positive = 0;
    int64_t cnt_negative = 0;
    CountPosNegWithRowMult(host_row_mult, &cnt_positive, &cnt_negative);
    if (Network::num_machines() > 1) {
      std::vector<int64_t> counts = {cnt_positive, cnt_negative};
      counts = Network::GlobalSum(&counts);
      cnt_positive = counts[0];
      cnt_negative = counts[1];
    }
    ApplyCountedLabelWeights(cnt_positive, cnt_negative, /*is_full_init=*/false, owner, version);
  }

  // Exact analytical first derivative and convex-floored second derivative of Asymmetric Focal / LDAM Binary Loss.
  // For positive samples (label > 0): margin x = s * z - pos_margin, focal exponent = gamma_pos.
  // For negative samples (label < 0): margin x = -s * z, focal exponent = (gamma_neg > 0 ? gamma_neg : gamma_pos).
  inline static void AsymFocalGradHess(const double score, const int label, const double sigmoid,
                                       const double gamma_pos, const double gamma_neg,
                                       const double pos_margin, double* out_g, double* out_h) {
    const bool is_pos = (label > 0);
    const double gamma = is_pos ? gamma_pos : ((gamma_neg > 0.0) ? gamma_neg : gamma_pos);
    const double x = is_pos ? (sigmoid * score - pos_margin) : (-sigmoid * score);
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
    if (gamma == 0.0) {
      *out_g = -static_cast<double>(label) * sigmoid * qt;
      *out_h = sigmoid * sigmoid * pt * qt;
      return;
    }
    const double qg = (gamma == 1.0) ? qt : (gamma == 2.0 ? qt * qt : std::pow(qt, gamma));
    *out_g = static_cast<double>(label) * sigmoid * qg * (gamma * pt * log_pt - qt);
    const double h_exact = sigmoid * sigmoid * pt * qg *
        (gamma * (qt - gamma * pt) * log_pt + (2.0 * gamma + 1.0) * qt);
    const double h_gn = sigmoid * sigmoid * pt * qg * qt;
    *out_h = (h_exact > h_gn) ? h_exact : h_gn;
  }

  inline static void FocalGradHess(const double score, const int label, const double sigmoid,
                                   const double gamma, double* out_g, double* out_h) {
    AsymFocalGradHess(score, label, sigmoid, gamma, 0.0, 0.0, out_g, out_h);
  }

  // Solve sum_pos * w_pos * g+(u - pos_margin, gamma_pos) + sum_neg * w_neg * g-(u, eff_gamma_neg) = 0
  // for u = sigmoid * z via cancellation-free log-space bisection:
  // since pos_mass * gp < 0 and neg_mass * gn > 0 everywhere, the sum is < 0 iff
  // log(neg_mass) + log(|gn(u)|) < log(pos_mass) + log(|gp(u - pos_margin)|).
  inline static double SolveAsymmetricInitScore(const double sum_pos, const double sum_neg,
                                                const double w_pos, const double w_neg,
                                                const double sigmoid, const double gamma_pos,
                                                const double gamma_neg, const double pos_margin) {
    const double pos_mass = std::max<double>(sum_pos, kEpsilon) * w_pos;
    const double neg_mass = std::max<double>(sum_neg, kEpsilon) * w_neg;
    const double eff_g_neg = (gamma_neg > 0.0) ? gamma_neg : gamma_pos;
    if (gamma_pos == 0.0 && eff_g_neg == 0.0 && pos_margin == 0.0) {
      return std::log(pos_mass / neg_mass) / sigmoid;
    }
    auto softplus = [](const double x) -> double {
      return (x >= 0.0) ? (x + std::log1p(std::exp(-x))) : std::log1p(std::exp(x));
    };
    const double log_ratio = std::log(neg_mass) - std::log(pos_mass);
    // Returns log(neg_mass * |gn(u)|) - log(pos_mass * |gp(u - pos_margin)|), which is strictly
    // increasing from -inf to +inf with zero cancellation even at arbitrarily large margins.
    auto eval_log_diff = [log_ratio, gamma_pos, eff_g_neg, pos_margin, &softplus](const double u) -> double {
      // Positive term at up = u - pos_margin:
      // |gp| = qp^g_pos * (qp + g_pos * pp * (-log pp))
      //      = qp^(g_pos + 1) * (1 + g_pos * exp(up) * softplus(-up))
      // Note log(qp) = -softplus(up).
      const double up = u - pos_margin;
      const double log_qp = -softplus(up);
      double log_abs_gp = (gamma_pos + 1.0) * log_qp;
      if (gamma_pos > 0.0) {
        // Compute log(1 + gamma_pos * (pp / qp) * (-log_pp)) = log(1 + gamma_pos * exp(up) * softplus(-up))
        // stably for all up (including up >> 0 where exp(up) * exp(-up) == 1 -> gamma_pos!).
        double ratio_term;
        if (up > 30.0) {
          // For up > 30, softplus(-up) = exp(-up) * (1 - 0.5*exp(-up) + ...), so exp(up)*softplus(-up) -> 1.
          ratio_term = 1.0;
        } else {
          ratio_term = std::exp(up) * softplus(-up);
        }
        log_abs_gp += std::log1p(gamma_pos * ratio_term);
      }

      // Negative term at u:
      // |gn| = p_neg^(g_neg + 1) * (1 + g_neg * exp(-u) * softplus(u)), where log(p_neg) = -softplus(-u).
      const double log_p_neg = -softplus(-u);
      double log_abs_gn = (eff_g_neg + 1.0) * log_p_neg;
      if (eff_g_neg > 0.0) {
        double ratio_term;
        if (u < -30.0) {
          ratio_term = 1.0;
        } else {
          ratio_term = std::exp(-u) * softplus(u);
        }
        log_abs_gn += std::log1p(eff_g_neg * ratio_term);
      }
      return log_ratio + log_abs_gn - log_abs_gp;
    };
    double lo = -20.0;
    double hi = 20.0 + pos_margin;
    for (int expand = 0; expand < 16 && eval_log_diff(lo) > 0.0; ++expand) {
      lo *= 2.0;
    }
    for (int expand = 0; expand < 16 && eval_log_diff(hi) < 0.0; ++expand) {
      hi *= 2.0;
    }
    for (int iter = 0; iter < 80; ++iter) {
      const double u = lo + 0.5 * (hi - lo);
      if (eval_log_diff(u) < 0.0) {
        lo = u;
      } else {
        hi = u;
      }
    }
    return (lo + 0.5 * (hi - lo)) / sigmoid;
  }

  inline static double SolveFocalInitScore(const double sum_pos, const double sum_neg,
                                           const double w_pos, const double w_neg,
                                           const double sigmoid, const double gamma) {
    return SolveAsymmetricInitScore(sum_pos, sum_neg, w_pos, w_neg, sigmoid, gamma, 0.0, 0.0);
  }

  bool GetDeviceGradientSpec(DeviceGradientSpec* out) const override {
    return is_pos_.target<DefaultLabelPredicate>() != nullptr && GetLogisticSpec(out);
  }

  /*! \brief GetDeviceGradientSpec for any rule of which rows are positive */
  bool GetLogisticSpec(DeviceGradientSpec* out) const {
    if (typeid(*this) != typeid(BinaryLogloss) || !need_train_ ||
        focal_gamma_ > 0.0 || asl_gamma_neg_ > 0.0 || binary_pos_margin_ > 0.0) {
      return false;
    }
    *out = DeviceGradientSpec();
    out->kind = DeviceGradientSpec::Kind::kLogistic;
    out->label = label_;
    out->weights = weights_;
    out->sigmoid = sigmoid_;
    out->negative_weight = label_weights_[0];
    out->positive_weight = label_weights_[1];
    return true;
  }

  void GetGradients(const double* score, score_t* gradients, score_t* hessians) const override {
    if (!need_train_) {
      return;
    }
    const bool use_default_label = is_pos_.target<DefaultLabelPredicate>() != nullptr;
    if (focal_gamma_ > 0.0 || asl_gamma_neg_ > 0.0 || binary_pos_margin_ > 0.0) {
      if (weights_ == nullptr) {
        #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
        for (data_size_t i = 0; i < num_data_; ++i) {
          const int is_pos = use_default_label ? label_[i] > 0 : is_pos_(label_[i]);
          const int label = label_val_[is_pos];
          const double label_weight = label_weights_[is_pos];
          double g = 0.0, h = 0.0;
          AsymFocalGradHess(score[i], label, sigmoid_, focal_gamma_, asl_gamma_neg_, binary_pos_margin_, &g, &h);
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
          AsymFocalGradHess(score[i], label, sigmoid_, focal_gamma_, asl_gamma_neg_, binary_pos_margin_, &g, &h);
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
      auto sums = ParallelExactDoubleSum2<data_size_t>(
          num_data_, [this](data_size_t i, double* sl, double* sw) {
            const double w = static_cast<double>(weights_[i]);
            if (is_pos_(label_[i])) {
              *sl = w;
            }
            *sw = w;
          });
      suml = sums.first;
      sumw = sums.second;
    } else {
      sumw = static_cast<double>(num_data_);
      suml = static_cast<double>(num_pos_data_);
    }
    if (Network::num_machines() > 1) {
      suml = Network::GlobalSyncUpBySum(suml);
      sumw = Network::GlobalSyncUpBySum(sumw);
    }
    if (!(sumw > 0.0)) {
      return 0.0;
    }
    double pavg = suml / sumw;
    pavg = std::min(pavg, 1.0 - kEpsilon);
    pavg = std::max<double>(pavg, kEpsilon);
    double initscore =
        (focal_gamma_ > 0.0 || focal_alpha_ >= 0.0 || asl_gamma_neg_ > 0.0 || binary_pos_margin_ > 0.0)
            ? SolveAsymmetricInitScore(pavg, 1.0 - pavg, label_weights_[1], label_weights_[0], sigmoid_,
                                       focal_gamma_, asl_gamma_neg_, binary_pos_margin_)
            : std::log(pavg / (1.0f - pavg)) / sigmoid_;
    Log::Info("[%s:%s]: pavg=%f -> initscore=%f", GetName(), __func__, pavg, initscore);
    return initscore;
  }

  double BoostFromScoreWithRowMult(int class_id, const uint8_t* row_mult) const override {
    if (row_mult == nullptr) {
      return BoostFromScore(class_id);
    }
    auto sums = ParallelExactDoubleSum2<data_size_t>(
        num_data_, [this, row_mult](data_size_t i, double* sl, double* sw) {
          const uint8_t m = row_mult[i];
          if (m == 0u) return;
          const double w = (weights_ != nullptr) ? (static_cast<double>(weights_[i]) * static_cast<double>(m))
                                                 : static_cast<double>(m);
          if (is_pos_(label_[i])) {
            *sl = w;
          }
          *sw = w;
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
    double initscore =
        (focal_gamma_ > 0.0 || focal_alpha_ >= 0.0 || asl_gamma_neg_ > 0.0 || binary_pos_margin_ > 0.0)
            ? SolveAsymmetricInitScore(pavg, 1.0 - pavg, label_weights_[1], label_weights_[0], sigmoid_,
                                       focal_gamma_, asl_gamma_neg_, binary_pos_margin_)
            : std::log(pavg / (1.0f - pavg)) / sigmoid_;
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

  bool GetPointwiseLoss(PointwiseLoss* out) const override {
    *out = PointwiseLoss();
    out->kind = PointwiseLoss::Kind::kBinary;
    out->param = sigmoid_;
    out->param2 = focal_gamma_;
    out->param3 = asl_gamma_neg_ > 0.0 ? asl_gamma_neg_ : focal_gamma_;
    out->margin = binary_pos_margin_;
    out->positive_weight = label_weights_[1];
    out->negative_weight = label_weights_[0];
    return true;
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
    str_buf << "sigmoid:" << CommonC::DoubleToRoundTripString(sigmoid_);
    return str_buf.str();
  }

  bool SkipEmptyClass() const override { return true; }

  bool NeedAccuratePrediction() const override { return false; }

  data_size_t NumPositiveData() const override { return num_pos_data_; }

 protected:
  struct DefaultLabelPredicate {
    bool operator()(label_t label) const { return label > 0; }
  };

  void CountPosNegWithRowMult(const uint8_t* row_mult, int64_t* out_pos, int64_t* out_neg) const {
    int64_t cnt_positive = 0;
    int64_t cnt_negative = 0;
    if (label_ != nullptr && num_data_ > 0) {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) \
        reduction(+:cnt_positive, cnt_negative)
      for (data_size_t i = 0; i < num_data_; ++i) {
        if (row_mult != nullptr && row_mult[i] == 0u) {
          continue;
        }
        if (is_pos_(label_[i])) {
          ++cnt_positive;
        } else {
          ++cnt_negative;
        }
      }
    }
    *out_pos = cnt_positive;
    *out_neg = cnt_negative;
  }

  void RecomputeLabelWeights(int64_t cnt_positive, int64_t cnt_negative) const {
    label_weights_[0] = 1.0f;
    label_weights_[1] = 1.0f;
    if (is_unbalance_ && cnt_positive > 0 && cnt_negative > 0) {
      if (cnt_positive > cnt_negative) {
        label_weights_[1] = 1.0f;
        label_weights_[0] = static_cast<double>(cnt_positive) / static_cast<double>(cnt_negative);
      } else {
        label_weights_[1] = static_cast<double>(cnt_negative) / static_cast<double>(cnt_positive);
        label_weights_[0] = 1.0f;
      }
    }
    label_weights_[1] *= scale_pos_weight_;
    if (focal_alpha_ >= 0.0) {
      label_weights_[1] = focal_alpha_;
      label_weights_[0] = 1.0 - focal_alpha_;
    }
  }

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
  mutable double label_weights_[2];
  /*! \brief Unmasked full-dataset weights cached at Init (or global NCCL sync) for O(1) restore */
  mutable double init_label_weights_[2] = {1.0, 1.0};
  mutable bool rm_is_full_dataset_ = true;
  mutable const void* last_rm_owner_ = nullptr;
  mutable uint64_t last_rm_version_ = 0;
  /*! \brief Weights for data */
  const label_t* weights_;
  double scale_pos_weight_;
  double focal_gamma_ = 0.0;
  double focal_alpha_ = -1.0;
  double asl_gamma_neg_ = 0.0;
  double binary_pos_margin_ = 0.0;
  std::function<bool(label_t)> is_pos_;
  /*! \brief Warn about labels strictly inside (0, 1); off for one-vs-all, whose labels are class ids */
  bool warn_soft_labels_ = false;
  bool need_train_;
  const bool deterministic_;
};

}  // namespace Falcata
#endif   // FALCATA_SRC_OBJECTIVE_BINARY_OBJECTIVE_HPP_
