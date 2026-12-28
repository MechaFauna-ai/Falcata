/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_FAIRGBM_OBJECTIVE_HPP_
#define FALCATA_SRC_OBJECTIVE_FAIRGBM_OBJECTIVE_HPP_

#include <Falcata/network.h>
#include <Falcata/objective_function.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/threading.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace Falcata {

/*!
 * \brief Proxy-Lagrangian fairness-constrained binary classification objective (FairGBM
 *        non-degrading one-sided cross-entropy variant inspired by Cruz et al., ICLR 2023,
 *        arXiv:2209.07850).
 *
 * Enforces group fairness constraints across sensitive groups s_i in {0, ..., G-1}
 * (provided via Dataset.constraint_group):
 *  - equalized_odds:     simultaneous FPR parity and FNR parity across groups
 *  - fpr_parity:         False Positive Rate parity (predictive equality)
 *  - fnr_parity:         False Negative Rate parity (equal opportunity)
 *  - demographic_parity: Positive Prediction Rate parity (statistical parity)
 *
 * Dual player evaluates true thresholded rates I[p_i >= fairness_threshold] (hard mode)
 * or expected probabilities p_i (soft mode) against the exact max-min midpoint
 * mid = 0.5 * (max_g r_g + min_g r_g), so dual activation is mathematically equivalent
 * to max_g r_g - min_g r_g > fairness_slack for any G >= 2. Projected dual ascent updates
 * nonnegative per-group multipliers lambda_g in [0, fairness_multiplier_max] transactionally
 * on committed iterations (primal gradients for round t use committed lambda^(t), while
 * lambda^(t+1) is staged and committed only if tree t is kept).
 *
 * Primal player minimizes a dataset-average-normalized convex combination of cross-entropy
 * surrogates with cancellation-free sigmoid tails, guaranteeing nonnegative Hessians
 * everywhere and preserving baseline average Hessian scale across arbitrary group counts.
 */
class FairGBMLoss : public ObjectiveFunction {
 public:
  static constexpr int32_t kMaxConstraintGroups = 4096;
  // Retain full per-iteration dual history so RollbackToIteration stays exact at any depth.

  enum class ConstraintKind : int {
    kEqualizedOdds = 0,
    kFPRParity = 1,
    kFNRParity = 2,
    kDemographicParity = 3,
  };

  explicit FairGBMLoss(const Config& config) {
    sigmoid_ = static_cast<double>(config.sigmoid);
    if (!std::isfinite(sigmoid_) || sigmoid_ <= 0.0) {
      Log::Fatal("Sigmoid parameter %f should be greater than zero", sigmoid_);
    }
    scale_pos_weight_ = static_cast<double>(config.scale_pos_weight);
    if (!std::isfinite(scale_pos_weight_) || scale_pos_weight_ <= 0.0) {
      Log::Fatal("scale_pos_weight %f should be finite and greater than zero", scale_pos_weight_);
    }
    multiplier_lr_ = config.fairness_multiplier_lr;
    threshold_ = config.fairness_threshold;
    slack_ = config.fairness_slack;
    multiplier_max_ = config.fairness_multiplier_max;
    use_hard_dual_ = (config.fairness_dual_mode != std::string("soft"));
    if (config.fairness_constraint == std::string("fpr_parity")) {
      constraint_kind_ = ConstraintKind::kFPRParity;
    } else if (config.fairness_constraint == std::string("fnr_parity")) {
      constraint_kind_ = ConstraintKind::kFNRParity;
    } else if (config.fairness_constraint == std::string("demographic_parity")) {
      constraint_kind_ = ConstraintKind::kDemographicParity;
    } else {
      constraint_kind_ = ConstraintKind::kEqualizedOdds;
    }
  }

  explicit FairGBMLoss(const std::vector<std::string>& strs)
      : FairGBMLoss(Config()) {
    sigmoid_ = -1.0;
    for (const auto& str : strs) {
      auto tokens = Common::Split(str.c_str(), ':');
      if (tokens.size() == 2 && tokens[0] == std::string("sigmoid")) {
        Common::Atof(tokens[1].c_str(), &sigmoid_);
      }
    }
    if (!std::isfinite(sigmoid_) || sigmoid_ <= 0.0) {
      Log::Fatal("Sigmoid parameter %f should be greater than zero", sigmoid_);
    }
  }

  ~FairGBMLoss() override {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    metadata.CheckNoNaNLabels("objective", GetName());
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();
    constraint_groups_ = metadata.constraint_groups();
    num_groups_ = metadata.num_constraint_groups();

    if (constraint_groups_ == nullptr || num_groups_ < 2) {
      Log::Fatal(
          "objective=fairgbm requires Dataset constraint_group metadata with at least 2 distinct groups "
          "(got %d). Pass constraint_group=... to Dataset or call dataset.set_constraint_group(...).",
          num_groups_);
    }
    if (num_groups_ > kMaxConstraintGroups) {
      Log::Fatal("objective=fairgbm supports at most %d distinct constraint groups (got %d).",
                 kMaxConstraintGroups, num_groups_);
    }

    data_size_t cnt_positive = 0;
    data_size_t cnt_negative = 0;
    group_pos_mass_.assign(static_cast<size_t>(num_groups_), 0.0);
    group_neg_mass_.assign(static_cast<size_t>(num_groups_), 0.0);
    group_all_mass_.assign(static_cast<size_t>(num_groups_), 0.0);
    group_counts_.assign(static_cast<size_t>(num_groups_), 0);
    total_mass_ = 0.0;
    base_weighted_mass_ = 0.0;

    for (data_size_t i = 0; i < num_data_; ++i) {
      const int32_t g = constraint_groups_[i];
      if (g < 0 || g >= num_groups_) {
        Log::Fatal("FairGBMLoss: constraint_group[%d]=%d out of [0, %d)", i, g, num_groups_);
      }
      const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
      if (!std::isfinite(w) || w < 0.0) {
        Log::Fatal("FairGBMLoss: sample weight[%d]=%g must be finite and non-negative.", i, w);
      }
      const bool is_pos = label_[i] > 0;
      if (is_pos) {
        ++cnt_positive;
        group_pos_mass_[static_cast<size_t>(g)] += w;
        base_weighted_mass_ += w * scale_pos_weight_;
      } else {
        ++cnt_negative;
        group_neg_mass_[static_cast<size_t>(g)] += w;
        base_weighted_mass_ += w;
      }
      group_all_mass_[static_cast<size_t>(g)] += w;
      ++group_counts_[static_cast<size_t>(g)];
      total_mass_ += w;
    }

    num_pos_data_ = cnt_positive;
    need_train_ = (cnt_positive > 0 && cnt_negative > 0 && total_mass_ > 0.0);
    if (!need_train_) {
      Log::Warning("Contains only one class or zero total weight");
    }
    Log::Info("FairGBM: %d positive, %d negative, %d constraint groups",
              cnt_positive, cnt_negative, num_groups_);

    // Build deterministic CSR mapping group -> sorted row indices (reused on both CPU and CUDA).
    group_offsets_.assign(static_cast<size_t>(num_groups_) + 1, 0);
    for (int32_t g = 0; g < num_groups_; ++g) {
      group_offsets_[static_cast<size_t>(g) + 1] =
          group_offsets_[static_cast<size_t>(g)] + group_counts_[static_cast<size_t>(g)];
    }
    group_rows_.resize(static_cast<size_t>(num_data_));
    std::vector<data_size_t> cursor = group_offsets_;
    for (data_size_t i = 0; i < num_data_; ++i) {
      const size_t g = static_cast<size_t>(constraint_groups_[i]);
      group_rows_[static_cast<size_t>(cursor[g]++)] = i;
    }

    int32_t active_neg = 0;
    int32_t active_pos = 0;
    int32_t active_all = 0;
    for (int32_t g = 0; g < num_groups_; ++g) {
      if (group_neg_mass_[static_cast<size_t>(g)] > 0.0) ++active_neg;
      if (group_pos_mass_[static_cast<size_t>(g)] > 0.0) ++active_pos;
      if (group_all_mass_[static_cast<size_t>(g)] > 0.0) ++active_all;
    }
    if ((constraint_kind_ == ConstraintKind::kFPRParity ||
         constraint_kind_ == ConstraintKind::kEqualizedOdds) && active_neg < 2) {
      Log::Warning("FairGBM: fewer than 2 constraint groups contain negative samples; FPR parity constraint is inactive.");
    }
    if ((constraint_kind_ == ConstraintKind::kFNRParity ||
         constraint_kind_ == ConstraintKind::kEqualizedOdds) && active_pos < 2) {
      Log::Warning("FairGBM: fewer than 2 constraint groups contain positive samples; FNR parity constraint is inactive.");
    }
    if (constraint_kind_ == ConstraintKind::kDemographicParity && active_all < 2) {
      Log::Warning("FairGBM: fewer than 2 constraint groups have positive weight; demographic parity constraint is inactive.");
    }

    ResetDualBuffers();
  }

  void InitFromGlobalMetadata(const Metadata& global_metadata,
                              const data_size_t global_num_data,
                              const Metadata& local_metadata,
                              const data_size_t local_start,
                              const data_size_t local_num_data) {
    CHECK_GE(local_start, 0);
    CHECK_GE(local_num_data, 0);
    CHECK_LE(local_start + local_num_data, global_num_data);
    // Compute exact global group masses and validation on the full dataset.
    Init(global_metadata, global_num_data);

    // Replace row-level pointers & CSR schedule with this rank's local shard while
    // keeping global num_groups_, group_*_mass_, total_mass_, base_weighted_mass_, need_train_.
    num_data_ = local_num_data;
    label_ = local_metadata.label();
    weights_ = local_metadata.weights();
    constraint_groups_ = local_metadata.constraint_groups();
    if (local_num_data > 0 && constraint_groups_ == nullptr) {
      Log::Fatal("FairGBMLoss::InitFromGlobalMetadata requires local constraint_group metadata.");
    }
    group_counts_.assign(static_cast<size_t>(num_groups_), 0);
    for (data_size_t i = 0; i < num_data_; ++i) {
      const int32_t g = constraint_groups_[i];
      if (g < 0 || g >= num_groups_) {
        Log::Fatal("FairGBMLoss: local constraint_group[%d]=%d out of [0, %d)", i, g, num_groups_);
      }
      ++group_counts_[static_cast<size_t>(g)];
    }
    group_offsets_.assign(static_cast<size_t>(num_groups_) + 1, 0);
    for (int32_t g = 0; g < num_groups_; ++g) {
      group_offsets_[static_cast<size_t>(g) + 1] =
          group_offsets_[static_cast<size_t>(g)] + group_counts_[static_cast<size_t>(g)];
    }
    group_rows_.resize(static_cast<size_t>(num_data_));
    std::vector<data_size_t> cursor = group_offsets_;
    for (data_size_t i = 0; i < num_data_; ++i) {
      const size_t g = static_cast<size_t>(constraint_groups_[i]);
      group_rows_[static_cast<size_t>(cursor[g]++)] = i;
    }
  }

  void GetGradients(const double* score, score_t* gradients, score_t* hessians) const override {
    if (!need_train_) {
      return;
    }
    // 1. Compute primal gradients & Hessians using the CURRENT COMMITTED multipliers lambda^(t)
    //    (Algorithm 1 order: iteration 0 uses lambda^(0)=0 even with non-constant init_score).
    const double s = sigmoid_;
    const double s2 = s * s;
    const double* coeffs = primal_coeffs_.data();
    if (weights_ == nullptr) {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        double prob = 0.0, q = 0.0;
        StableSigmoidPair(s * score[i], &prob, &q);
        const int is_pos = (label_[i] > 0) ? 1 : 0;
        const size_t base = static_cast<size_t>(constraint_groups_[i]) * 4 + static_cast<size_t>(is_pos) * 2;
        const double a = coeffs[base];
        const double b = coeffs[base + 1];
        gradients[i] = static_cast<score_t>(s * (a * prob - b * q));
        hessians[i] = static_cast<score_t>(s2 * (a + b) * prob * q);
      }
    } else {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        double prob = 0.0, q = 0.0;
        StableSigmoidPair(s * score[i], &prob, &q);
        const int is_pos = (label_[i] > 0) ? 1 : 0;
        const size_t base = static_cast<size_t>(constraint_groups_[i]) * 4 + static_cast<size_t>(is_pos) * 2;
        const double a = coeffs[base];
        const double b = coeffs[base + 1];
        const double w = static_cast<double>(weights_[i]);
        gradients[i] = static_cast<score_t>(w * s * (a * prob - b * q));
        hessians[i] = static_cast<score_t>(w * s2 * (a + b) * prob * q);
      }
    }

    // 2. Stage dual ascent update lambda^(t+1) from current scores z^(t).
    //    Committed only when GBDT calls OnCommitIter() after keeping the tree.
    if (multiplier_lr_ <= 0.0) {
      has_staged_dual_ = false;
      return;
    }
    std::vector<double> group_stats(static_cast<size_t>(num_groups_) * 3, 0.0);
    for (int32_t g = 0; g < num_groups_; ++g) {
      const data_size_t beg = group_offsets_[static_cast<size_t>(g)];
      const data_size_t end = group_offsets_[static_cast<size_t>(g) + 1];
      double neg_hit = 0.0;
      double pos_miss = 0.0;
      double all_hit = 0.0;
      for (data_size_t p = beg; p < end; ++p) {
        const data_size_t i = group_rows_[static_cast<size_t>(p)];
        const double prob = StableSigmoid(s * score[i]);
        const double r = use_hard_dual_ ? (prob >= threshold_ ? 1.0 : 0.0) : prob;
        const double w = (weights_ != nullptr) ? static_cast<double>(weights_[i]) : 1.0;
        if (label_[i] > 0) {
          pos_miss += w * (1.0 - r);
        } else {
          neg_hit += w * r;
        }
        all_hit += w * r;
      }
      group_stats[static_cast<size_t>(g) * 3 + 0] = neg_hit;
      group_stats[static_cast<size_t>(g) * 3 + 1] = pos_miss;
      group_stats[static_cast<size_t>(g) * 3 + 2] = all_hit;
    }
    StageDualUpdate(group_stats);
  }

  void OnCommitIter() const override {
    if (!has_staged_dual_) {
      return;
    }
    dual_history_.push_back(std::move(dual_state_));
    dual_state_ = std::move(staged_dual_state_);
    has_staged_dual_ = false;
    ComputePrimalCoeffs();
    SyncPrimalCoeffsToDevice();
  }

  void OnDiscardIter() const override {
    has_staged_dual_ = false;
  }

  void OnRollbackIter() const override {
    has_staged_dual_ = false;
    if (!dual_history_.empty()) {
      dual_state_ = std::move(dual_history_.back());
      dual_history_.pop_back();
      ComputePrimalCoeffs();
      SyncPrimalCoeffsToDevice();
    }
  }

  void OnResetState() const override {
    ResetDualBuffers();
    SyncPrimalCoeffsToDevice();
  }

  bool HasStatefulIterHistory() const override { return true; }

  void TransferStateFrom(const ObjectiveFunction* prev) const override {
    const auto* prev_fair = dynamic_cast<const FairGBMLoss*>(prev);
    if (prev_fair != nullptr &&
        prev_fair->constraint_kind_ == constraint_kind_ &&
        prev_fair->num_groups_ == num_groups_) {
      dual_state_ = prev_fair->dual_state_;
      // Re-clamp multipliers in case fairness_multiplier_max was lowered in reset_parameter.
      for (double& v : dual_state_.lambda_fpr) v = ClampMultiplier(v, multiplier_max_);
      for (double& v : dual_state_.lambda_fnr) v = ClampMultiplier(v, multiplier_max_);
      for (double& v : dual_state_.lambda_dp_pos) v = ClampMultiplier(v, multiplier_max_);
      for (double& v : dual_state_.lambda_dp_neg) v = ClampMultiplier(v, multiplier_max_);
      dual_history_ = prev_fair->dual_history_;
      has_staged_dual_ = false;
      ComputePrimalCoeffs();
      SyncPrimalCoeffsToDevice();
    }
  }

  double BoostFromScore(int /*class_id*/) const override {
    double suml = 0.0;
    double sumw = 0.0;
    if (weights_ != nullptr) {
      for (data_size_t i = 0; i < num_data_; ++i) {
        const double w = static_cast<double>(weights_[i]);
        suml += (label_[i] > 0 ? 1.0 : 0.0) * w;
        sumw += w;
      }
    } else {
      sumw = static_cast<double>(num_data_);
      for (data_size_t i = 0; i < num_data_; ++i) {
        suml += (label_[i] > 0 ? 1.0 : 0.0);
      }
    }
    if (sumw <= 0.0) {
      return 0.0;
    }
    double pavg = suml / sumw;
    pavg = std::min(pavg, 1.0 - static_cast<double>(kEpsilon));
    pavg = std::max(pavg, static_cast<double>(kEpsilon));
    const double initscore = std::log(pavg / (1.0 - pavg)) / sigmoid_;
    Log::Info("[%s:%s]: pavg=%f -> initscore=%f", GetName(), __func__, pavg, initscore);
    return initscore;
  }

  bool ClassNeedTrain(int /*class_id*/) const override {
    return need_train_;
  }

  const char* GetName() const override {
    return "fairgbm";
  }

  void ConvertOutput(const double* input, double* output) const override {
    output[0] = StableSigmoid(sigmoid_ * input[0]);
  }

  OutputTransform DescribeOutputTransform() const override {
    return OutputTransform{OutputTransformKind::kSigmoid, sigmoid_};
  }

  std::string ToString() const override {
    std::stringstream str_buf;
    str_buf << std::setprecision(std::numeric_limits<double>::max_digits10);
    str_buf << GetName() << " sigmoid:" << sigmoid_;
    return str_buf.str();
  }

  bool SkipEmptyClass() const override { return true; }

  bool NeedAccuratePrediction() const override { return false; }

  data_size_t NumPositiveData() const override { return num_pos_data_; }

 protected:
  struct DualState {
    std::vector<double> lambda_fpr;
    std::vector<double> lambda_fnr;
    std::vector<double> lambda_dp_pos;
    std::vector<double> lambda_dp_neg;
  };

  virtual void SyncPrimalCoeffsToDevice() const {}

  static inline double StableSigmoid(const double x) {
    if (x >= 0.0) {
      const double emx = std::exp(-x);
      return 1.0 / (1.0 + emx);
    } else {
      const double ex = std::exp(x);
      return ex / (1.0 + ex);
    }
  }

  // Cancellation-free evaluation of p = sigmoid(x) and q = 1 - p = sigmoid(-x).
  static inline void StableSigmoidPair(const double x, double* out_p, double* out_q) {
    if (x >= 0.0) {
      const double emx = std::exp(-x);
      const double inv = 1.0 / (1.0 + emx);
      *out_p = inv;
      *out_q = emx * inv;
    } else {
      const double ex = std::exp(x);
      const double inv = 1.0 / (1.0 + ex);
      *out_p = ex * inv;
      *out_q = inv;
    }
  }

  static inline double ClampMultiplier(const double val, const double max_val) {
    if (!std::isfinite(val) || val <= 0.0) return 0.0;
    return (val < max_val) ? val : max_val;
  }

  bool UsesFPR() const {
    return constraint_kind_ == ConstraintKind::kFPRParity ||
           constraint_kind_ == ConstraintKind::kEqualizedOdds;
  }

  bool UsesFNR() const {
    return constraint_kind_ == ConstraintKind::kFNRParity ||
           constraint_kind_ == ConstraintKind::kEqualizedOdds;
  }

  bool UsesDP() const {
    return constraint_kind_ == ConstraintKind::kDemographicParity;
  }

  void ResetDualBuffers() const {
    const size_t G = static_cast<size_t>(std::max<int32_t>(0, num_groups_));
    dual_state_.lambda_fpr.assign(UsesFPR() ? G : 0, 0.0);
    dual_state_.lambda_fnr.assign(UsesFNR() ? G : 0, 0.0);
    dual_state_.lambda_dp_pos.assign(UsesDP() ? G : 0, 0.0);
    dual_state_.lambda_dp_neg.assign(UsesDP() ? G : 0, 0.0);
    dual_history_.clear();
    has_staged_dual_ = false;
    primal_coeffs_.assign(G * 4, 0.0);
    ComputePrimalCoeffs();
  }

  // Constant-scale dataset-average normalization:
  // Preserves exact baseline average Hessian scale regardless of group count G or lambda_max,
  // and matches BinaryLogloss bit-for-bit when all multipliers are zero.
  void ComputePrimalCoeffs() const {
    const size_t G = static_cast<size_t>(std::max<int32_t>(0, num_groups_));
    if (G == 0) {
      return;
    }
    double cur_weighted_mass = 0.0;
    for (size_t g = 0; g < G; ++g) {
      const double alpha_neg = (group_neg_mass_[g] > 0.0) ? (total_mass_ / group_neg_mass_[g]) : 0.0;
      const double alpha_pos = (group_pos_mass_[g] > 0.0) ? (total_mass_ / group_pos_mass_[g]) : 0.0;
      const double alpha_all = (group_all_mass_[g] > 0.0) ? (total_mass_ / group_all_mass_[g]) : 0.0;
      const double l_fpr = (g < dual_state_.lambda_fpr.size()) ? dual_state_.lambda_fpr[g] : 0.0;
      const double l_fnr = (g < dual_state_.lambda_fnr.size()) ? dual_state_.lambda_fnr[g] : 0.0;
      const double l_dpp = (g < dual_state_.lambda_dp_pos.size()) ? dual_state_.lambda_dp_pos[g] : 0.0;
      const double l_dpn = (g < dual_state_.lambda_dp_neg.size()) ? dual_state_.lambda_dp_neg[g] : 0.0;

      const double a0 = 1.0 + l_fpr * alpha_neg + l_dpp * alpha_all;
      const double b0 = l_dpn * alpha_all;
      const double a1 = l_dpp * alpha_all;
      const double b1 = scale_pos_weight_ + l_fnr * alpha_pos + l_dpn * alpha_all;

      primal_coeffs_[g * 4 + 0] = a0;
      primal_coeffs_[g * 4 + 1] = b0;
      primal_coeffs_[g * 4 + 2] = a1;
      primal_coeffs_[g * 4 + 3] = b1;
      cur_weighted_mass += group_neg_mass_[g] * (a0 + b0) + group_pos_mass_[g] * (a1 + b1);
    }
    const double scale =
        (cur_weighted_mass > 0.0 && base_weighted_mass_ > 0.0) ? (base_weighted_mass_ / cur_weighted_mass) : 1.0;
    if (std::fabs(scale - 1.0) > 0.0) {
      for (double& c : primal_coeffs_) {
        c *= scale;
      }
    }
  }

  // Shared deterministic dual update staged into staged_dual_state_ (committed by OnCommitIter).
  // Uses the exact max-min midpoint mid = 0.5 * (max_r + min_r) across active groups, so
  // max_g (r_g - mid) - slack/2 > 0  <=>  (max_g r_g - min_g r_g) > slack  for all G >= 2.
  void StageDualUpdate(const std::vector<double>& group_stats) const {
    staged_dual_state_ = dual_state_;
    has_staged_dual_ = true;
    if (multiplier_lr_ <= 0.0) {
      return;
    }
    const size_t G = static_cast<size_t>(num_groups_);
    const double half_slack = 0.5 * slack_;

    if (UsesFPR()) {
      double lo = std::numeric_limits<double>::infinity();
      double hi = -std::numeric_limits<double>::infinity();
      int active = 0;
      std::vector<double> fpr(G, 0.0);
      for (size_t g = 0; g < G; ++g) {
        if (group_neg_mass_[g] > 0.0) {
          fpr[g] = group_stats[g * 3 + 0] / group_neg_mass_[g];
          lo = std::min(lo, fpr[g]);
          hi = std::max(hi, fpr[g]);
          ++active;
        }
      }
      if (active >= 2) {
        const double mid = 0.5 * (lo + hi);
        for (size_t g = 0; g < G; ++g) {
          if (group_neg_mass_[g] > 0.0) {
            const double viol = (fpr[g] - mid) - half_slack;
            staged_dual_state_.lambda_fpr[g] =
                ClampMultiplier(staged_dual_state_.lambda_fpr[g] + multiplier_lr_ * viol, multiplier_max_);
          }
        }
      }
    }

    if (UsesFNR()) {
      double lo = std::numeric_limits<double>::infinity();
      double hi = -std::numeric_limits<double>::infinity();
      int active = 0;
      std::vector<double> fnr(G, 0.0);
      for (size_t g = 0; g < G; ++g) {
        if (group_pos_mass_[g] > 0.0) {
          fnr[g] = group_stats[g * 3 + 1] / group_pos_mass_[g];
          lo = std::min(lo, fnr[g]);
          hi = std::max(hi, fnr[g]);
          ++active;
        }
      }
      if (active >= 2) {
        const double mid = 0.5 * (lo + hi);
        for (size_t g = 0; g < G; ++g) {
          if (group_pos_mass_[g] > 0.0) {
            const double viol = (fnr[g] - mid) - half_slack;
            staged_dual_state_.lambda_fnr[g] =
                ClampMultiplier(staged_dual_state_.lambda_fnr[g] + multiplier_lr_ * viol, multiplier_max_);
          }
        }
      }
    }

    if (UsesDP()) {
      double lo = std::numeric_limits<double>::infinity();
      double hi = -std::numeric_limits<double>::infinity();
      int active = 0;
      std::vector<double> ppr(G, 0.0);
      for (size_t g = 0; g < G; ++g) {
        if (group_all_mass_[g] > 0.0) {
          ppr[g] = group_stats[g * 3 + 2] / group_all_mass_[g];
          lo = std::min(lo, ppr[g]);
          hi = std::max(hi, ppr[g]);
          ++active;
        }
      }
      if (active >= 2) {
        const double mid = 0.5 * (lo + hi);
        for (size_t g = 0; g < G; ++g) {
          if (group_all_mass_[g] > 0.0) {
            const double viol_pos = (ppr[g] - mid) - half_slack;
            const double viol_neg = (mid - ppr[g]) - half_slack;
            staged_dual_state_.lambda_dp_pos[g] =
                ClampMultiplier(staged_dual_state_.lambda_dp_pos[g] + multiplier_lr_ * viol_pos, multiplier_max_);
            staged_dual_state_.lambda_dp_neg[g] =
                ClampMultiplier(staged_dual_state_.lambda_dp_neg[g] + multiplier_lr_ * viol_neg, multiplier_max_);
          }
        }
      }
    }
  }

  data_size_t num_data_ = 0;
  data_size_t num_pos_data_ = 0;
  const label_t* label_ = nullptr;
  const label_t* weights_ = nullptr;
  const data_size_t* constraint_groups_ = nullptr;
  int32_t num_groups_ = 0;
  bool need_train_ = false;

  double sigmoid_ = 1.0;
  double scale_pos_weight_ = 1.0;
  double multiplier_lr_ = 0.1;
  double threshold_ = 0.5;
  double slack_ = 0.0;
  double multiplier_max_ = 100.0;
  bool use_hard_dual_ = true;
  ConstraintKind constraint_kind_ = ConstraintKind::kEqualizedOdds;

  std::vector<double> group_pos_mass_;
  std::vector<double> group_neg_mass_;
  std::vector<double> group_all_mass_;
  std::vector<data_size_t> group_counts_;
  std::vector<data_size_t> group_offsets_;
  std::vector<data_size_t> group_rows_;
  double total_mass_ = 0.0;
  double base_weighted_mass_ = 0.0;

  mutable DualState dual_state_;
  mutable DualState staged_dual_state_;
  mutable bool has_staged_dual_ = false;
  mutable std::deque<DualState> dual_history_;
  mutable std::vector<double> primal_coeffs_;
};

}  // namespace Falcata

#endif  // FALCATA_SRC_OBJECTIVE_FAIRGBM_OBJECTIVE_HPP_
