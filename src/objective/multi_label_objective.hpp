/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_MULTI_LABEL_OBJECTIVE_HPP_
#define FALCATA_SRC_OBJECTIVE_MULTI_LABEL_OBJECTIVE_HPP_

#include <Falcata/network.h>
#include <Falcata/objective_function.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/label_mask.h>
#include <Falcata/utils/threading.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "active_targets.hpp"
#include "label_mask_stats.hpp"

namespace Falcata {

/*!
 * \brief Independent multi-label binary logloss over a 2D [num_data, num_class] target matrix.
 *
 * Labels are column-major [target * num_data + i] with finite values in [0, 1] (hard {0, 1}
 * or soft probabilities). Works in both tree_mode="scalar" (T trees/round, CPU & CUDA) and
 * tree_mode="vector_leaf" (one shared-structure T-output tree/round on CUDA, with SketchBoost
 * gradient sketching when T > 16 or sketch_method != "none"). A NaN label is missing: its gradient
 * and Hessian are 0, and the initial scores leave it out.
 */
class MultiLabelBinaryLogloss : public ObjectiveFunction {
 public:
  explicit MultiLabelBinaryLogloss(const Config& config)
      : sigmoid_(config.sigmoid),
        deterministic_(config.deterministic) {
    num_target_ = config.num_class;
    if (num_target_ <= 1) {
      Log::Fatal("multi_label requires num_class > 1 (num_class carries the number of labels)");
    }
    ValidateSigmoid();
  }

  explicit MultiLabelBinaryLogloss(const std::vector<std::string>& strs)
      : sigmoid_(1.0), deterministic_(false) {
    num_target_ = -1;
    for (const auto& str : strs) {
      auto tokens = Common::Split(str.c_str(), ':');
      if (tokens.size() == 2) {
        if (tokens[0] == std::string("num_class")) {
          if (!Common::AtoiAndCheck(tokens[1].c_str(), &num_target_)) {
            Log::Fatal("multi_label: invalid num_class token '%s'", str.c_str());
          }
        } else if (tokens[0] == std::string("sigmoid")) {
          if (!Common::AtofAndCheck(tokens[1].c_str(), &sigmoid_)) {
            Log::Fatal("multi_label: invalid sigmoid token '%s'", str.c_str());
          }
        }
      }
    }
    if (num_target_ <= 1) {
      Log::Fatal("Objective multi_label should contain num_class > 1");
    }
    ValidateSigmoid();
  }

  ~MultiLabelBinaryLogloss() override {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();
    if (metadata.label_size() !=
        static_cast<size_t>(num_data_) * static_cast<size_t>(num_target_)) {
      Log::Fatal("multi_label with num_class=%d expects %zu label values "
                 "(num_data * num_class, column-major), but got %zu. Pass y as "
                 "a 2D array of shape [num_data, num_class].",
                 num_target_,
                 static_cast<size_t>(num_data_) * static_cast<size_t>(num_target_),
                 metadata.label_size());
    }
    const size_t total = static_cast<size_t>(num_data_) * static_cast<size_t>(num_target_);
    for (size_t idx = 0; idx < total; ++idx) {
      const double y = static_cast<double>(label_[idx]);
      if (!std::isfinite(y) || y < 0.0 || y > 1.0) {
        Log::Fatal("multi_label requires finite labels in [0, 1], got %g at flat index %zu.", y, idx);
      }
    }
    if (weights_ != nullptr) {
      for (data_size_t i = 0; i < num_data_; ++i) {
        if (!std::isfinite(weights_[i]) || weights_[i] < 0.0f) {
          Log::Fatal("multi_label requires finite non-negative sample weights, got %g at row %d.",
                     static_cast<double>(weights_[i]), i);
        }
      }
    }
    missing_ = metadata.label_missing();
    any_missing_ = AnyMachineHasMissingLabels(missing_);
    target_has_label_.clear();
    target_has_gradients_.clear();
    if (any_missing_) {
      target_has_label_ = FindLabelledTargets(missing_, num_data_, num_target_, GetName(), IsDataShard());
      target_has_gradients_ = FindTargetsWithGradients(missing_, weights_, num_data_, num_target_);
    }
    target_init_scores_.assign(static_cast<size_t>(num_target_), 0.0);
    double sum_weights = 0.0;
    if (weights_ == nullptr) {
      sum_weights = static_cast<double>(num_data_);
    } else {
      sum_weights = Threading::ParallelSum<data_size_t>(
          num_data_, deterministic_, [this](data_size_t i) {
            return static_cast<double>(weights_[i]);
          });
    }
    if (Network::num_machines() > 1) {
      sum_weights = Network::GlobalSyncUpBySum(sum_weights);
    }
    for (int k = 0; k < num_target_; ++k) {
      const label_t* target_label = label_ + static_cast<size_t>(k) * static_cast<size_t>(num_data_);
      double sum_y = 0.0;
      if (weights_ == nullptr) {
        sum_y = Threading::ParallelSum<data_size_t>(
            num_data_, deterministic_, [target_label](data_size_t i) {
              return static_cast<double>(target_label[i]);
            });
      } else {
        sum_y = Threading::ParallelSum<data_size_t>(
            num_data_, deterministic_, [this, target_label](data_size_t i) {
              return static_cast<double>(target_label[i]) * static_cast<double>(weights_[i]);
            });
      }
      if (Network::num_machines() > 1) {
        sum_y = Network::GlobalSyncUpBySum(sum_y);
      }
      double target_weight = sum_weights;
      if (any_missing_) {
        // a missing label is stored as 0, so only the weight sum depends on the mask
        target_weight = LabelledWeight(missing_, weights_, k, num_data_, deterministic_);
        if (Network::num_machines() > 1) {
          target_weight = Network::GlobalSyncUpBySum(target_weight);
        }
      }
      target_init_scores_[static_cast<size_t>(k)] = ComputeInitLogOdds(sum_y, target_weight);
    }
  }

  void GetGradients(const double* score, score_t* gradients,
                    score_t* hessians) const override {
    if (num_data_ <= 0 || num_target_ <= 0) {
      return;
    }
    const double sig = sigmoid_;
    const double sig2 = sig * sig;
    for (int k = 0; k < num_target_; ++k) {
      if (!active_targets_(k)) {
        continue;
      }
      const size_t offset = static_cast<size_t>(k) * static_cast<size_t>(num_data_);
      const label_t* target_label = label_ + offset;
      const double* target_score = score + offset;
      score_t* target_grad = gradients + offset;
      score_t* target_hess = hessians + offset;
      if (weights_ == nullptr) {
        #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
        for (data_size_t i = 0; i < num_data_; ++i) {
          const double x = sig * target_score[i];
          const double abs_x = std::fabs(x);
          const double em = std::exp(-abs_x);
          const double denom = 1.0 + em;
          const double p = (x >= 0.0) ? (1.0 / denom) : (em / denom);
          const double cur = em / (denom * denom);
          target_grad[i] = static_cast<score_t>(sig * (p - static_cast<double>(target_label[i])));
          target_hess[i] = static_cast<score_t>(std::max<double>(kEpsilon, sig2 * cur));
        }
      } else {
        #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
        for (data_size_t i = 0; i < num_data_; ++i) {
          const double w = static_cast<double>(weights_[i]);
          const double x = sig * target_score[i];
          const double abs_x = std::fabs(x);
          const double em = std::exp(-abs_x);
          const double denom = 1.0 + em;
          const double p = (x >= 0.0) ? (1.0 / denom) : (em / denom);
          const double cur = em / (denom * denom);
          target_grad[i] = static_cast<score_t>(sig * (p - static_cast<double>(target_label[i])) * w);
          target_hess[i] = static_cast<score_t>(std::max<double>(kEpsilon, sig2 * cur) * w);
        }
      }
    }
    ZeroMissingLabelGradients(missing_, 0, static_cast<size_t>(num_target_) * static_cast<size_t>(num_data_),
                              gradients, hessians);
  }

  void ConvertOutput(const double* input, double* output) const override {
    for (int k = 0; k < num_target_; ++k) {
      const double x = sigmoid_ * input[k];
      if (x >= 0.0) {
        output[k] = 1.0 / (1.0 + std::exp(-x));
      } else {
        const double ex = std::exp(x);
        output[k] = ex / (1.0 + ex);
      }
    }
  }

  OutputTransform DescribeOutputTransform() const override {
    return OutputTransform{OutputTransformKind::kSigmoid, sigmoid_};
  }

  bool GetPointwiseLoss(PointwiseLoss* out) const override {
    *out = PointwiseLoss();
    out->kind = PointwiseLoss::Kind::kCrossEntropy;
    out->param = sigmoid_;
    return true;
  }

  void SetActiveTargets(const std::vector<bool>& active) const override {
    if (active_targets_.Set(active)) {
      // the constant hessians of a target that trains again may never have been written
      InvalidateConstHessCache();
    }
  }

  const char* GetName() const override { return "multi_label"; }

  std::string ToString() const override {
    std::stringstream str_buf;
    str_buf << GetName() << " num_class:" << num_target_
            << " sigmoid:" << std::setprecision(std::numeric_limits<double>::max_digits10) << sigmoid_;
    return str_buf.str();
  }

  int NumModelPerIteration() const override { return num_target_; }

  int NumPredictOneRow() const override { return num_target_; }

  bool IsConstantHessian() const override { return false; }

  void ZeroMissingLabelNoise(score_t* gradients) const override {
    ZeroMissingLabelGradients(missing_, 0, static_cast<size_t>(num_target_) * static_cast<size_t>(num_data_),
                              gradients, gradients);
  }

  bool SkipEmptyClass() const override { return any_missing_; }

  bool ClassNeedTrain(int class_id) const override {
    return target_has_label_.empty() || target_has_label_[static_cast<size_t>(class_id)];
  }

  bool TargetHasGradients(int target) const override {
    return target_has_gradients_.empty() || target_has_gradients_[static_cast<size_t>(target)];
  }

  double BoostFromScore(int class_id) const override {
    return target_init_scores_[static_cast<size_t>(class_id)];
  }

  double BoostFromScoreWithRowMult(int class_id, const uint8_t* row_mult) const override {
    if (row_mult == nullptr) {
      return BoostFromScore(class_id);
    }
    const size_t label_offset = static_cast<size_t>(class_id) * static_cast<size_t>(num_data_);
    const label_t* target_label = label_ + label_offset;
    auto sums = Threading::ParallelSum2<data_size_t>(
        num_data_, deterministic_, [this, target_label, label_offset, row_mult](data_size_t i, double* sl, double* sw) {
          const uint8_t m = row_mult[i];
          if (m == 0u || IsLabelMissing(missing_, label_offset + static_cast<size_t>(i))) return;
          const double w = (weights_ != nullptr) ? (static_cast<double>(weights_[i]) * static_cast<double>(m))
                                                 : static_cast<double>(m);
          *sl += static_cast<double>(target_label[i]) * w;
          *sw += w;
        });
    double suml = sums.first;
    double sumw = sums.second;
    if (Network::num_machines() > 1) {
      suml = Network::GlobalSyncUpBySum(suml);
      sumw = Network::GlobalSyncUpBySum(sumw);
    }
    return ComputeInitLogOdds(suml, sumw);
  }

 protected:
  /*! \brief SetActiveTargets */
  mutable ActiveTargets active_targets_;
  void ValidateSigmoid() const {
    if (!std::isfinite(sigmoid_) || sigmoid_ <= 0.0 ||
        !std::isfinite(static_cast<score_t>(sigmoid_ * sigmoid_))) {
      Log::Fatal("multi_label: sigmoid must be finite, > 0, and have finite squared scale in score_t, got %g",
                 sigmoid_);
    }
  }

  double ComputeInitLogOdds(double sum_y, double sum_w) const {
    if (!(sum_w > 0.0)) {
      return 0.0;
    }
    double p = sum_y / sum_w;
    if (p <= kEpsilon) {
      p = kEpsilon;
    } else if (p >= 1.0 - kEpsilon) {
      p = 1.0 - kEpsilon;
    }
    return std::log(p / (1.0 - p)) / sigmoid_;
  }

  int num_target_ = 0;
  double sigmoid_ = 1.0;
  data_size_t num_data_ = 0;
  const label_t* label_ = nullptr;
  /*! \brief Bitmask of missing (NaN) labels, or nullptr if every target is observed in every row */
  const uint32_t* missing_ = nullptr;
  /*! \brief True if any machine has missing labels */
  bool any_missing_ = false;
  /*! \brief Whether each target has a label at all (empty without a mask) */
  std::vector<bool> target_has_label_;
  /*! \brief See TargetHasGradients; empty when no label is missing */
  std::vector<bool> target_has_gradients_;
  const label_t* weights_ = nullptr;
  std::vector<double> target_init_scores_;
  bool deterministic_ = false;
};

}  // namespace Falcata
#endif  // FALCATA_SRC_OBJECTIVE_MULTI_LABEL_OBJECTIVE_HPP_
