/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_MULTI_REGRESSION_OBJECTIVE_HPP_
#define FALCATA_SRC_OBJECTIVE_MULTI_REGRESSION_OBJECTIVE_HPP_

#include <Falcata/network.h>
#include <Falcata/objective_function.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/exact_sum.h>
#include <Falcata/utils/label_mask.h>
#include <Falcata/utils/threading.h>

#include <string>
#include <sstream>
#include <vector>

#include "active_targets.hpp"
#include "label_mask_stats.hpp"

namespace Falcata {

/*!
 * \brief Round-robin multi-target squared-error regression: one tree per
 * target per iteration (the multiclass machinery minus the softmax coupling),
 * so every iteration produces num_target independent single-target trees and
 * the models are identical to training each target separately -- while paying
 * dataset construction, binning and the boosting loop once.
 *
 * num_class carries the target count, reusing the multiclass plumbing end to
 * end: the [target * num_data + i] score layout, per-class boost-from-average,
 * the interleaved tree storage and the [n, num_class] predict reshape.
 *
 * Labels are column-major [target * num_data + i]; the Python package
 * flattens a 2D y of shape [num_data, num_target] accordingly (Fortran order)
 * and the Metadata layer accepts label vectors whose length is an exact
 * multiple of num_data.
 *
 * A NaN label is missing: its gradient and Hessian are 0, and the target means
 * leave it out.
 */
class MultiRegressionL2 : public ObjectiveFunction {
 public:
  explicit MultiRegressionL2(const Config& config)
      : deterministic_(config.deterministic) {
    num_target_ = config.num_class;
    if (num_target_ <= 1) {
      Log::Fatal("multi_regression requires num_class > 1 "
                 "(num_class carries the number of targets)");
    }
  }

  explicit MultiRegressionL2(const std::vector<std::string>& strs)
      : deterministic_(false) {
    num_target_ = -1;
    for (auto str : strs) {
      auto tokens = Common::Split(str.c_str(), ':');
      if (tokens.size() == 2 && tokens[0] == std::string("num_class")) {
        Common::Atoi(tokens[1].c_str(), &num_target_);
      }
    }
    if (num_target_ < 0) {
      Log::Fatal("Objective multi_regression should contain num_class field");
    }
  }

  ~MultiRegressionL2() {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();
    if (metadata.label_size() !=
        static_cast<size_t>(num_data_) * static_cast<size_t>(num_target_)) {
      Log::Fatal("multi_regression with num_class=%d expects %zu label values "
                 "(num_data * num_class, column-major), but got %zu. Pass y as "
                 "a 2D array of shape [num_data, num_class].",
                 num_target_,
                 static_cast<size_t>(num_data_) * num_target_,
                 metadata.label_size());
    }
    missing_ = metadata.label_missing();
    any_missing_ = AnyMachineHasMissingLabels(missing_);
    target_has_label_.clear();
    target_has_gradients_.clear();
    if (any_missing_) {
      target_has_label_ = FindLabelledTargets(missing_, num_data_, num_target_, GetName(), IsDataShard());
      target_has_gradients_ = FindTargetsWithGradients(missing_, weights_, num_data_, num_target_);
    }
    target_means_.resize(num_target_, 0.0);
    double sum_weights = 0.0;
    if (weights_ == nullptr) {
      sum_weights = static_cast<double>(num_data_);
    } else {
      sum_weights = ParallelExactDoubleSum<data_size_t>(
          num_data_, [this](data_size_t i) { return static_cast<double>(weights_[i]); });
    }
    if (Network::num_machines() > 1) {
      sum_weights = Network::GlobalSyncUpBySum(sum_weights);
    }
    for (int k = 0; k < num_target_; ++k) {
      const label_t* target_label = label_ + static_cast<size_t>(k) * num_data_;
      double sum = 0.0;
      if (weights_ == nullptr) {
        sum = ParallelExactDoubleSum<data_size_t>(
            num_data_, [target_label](data_size_t i) {
              return static_cast<double>(target_label[i]);
            });
      } else {
        sum = ParallelExactDoubleSum<data_size_t>(
            num_data_, [this, target_label](data_size_t i) {
              return static_cast<double>(target_label[i]) * static_cast<double>(weights_[i]);
            });
      }
      if (Network::num_machines() > 1) {
        sum = Network::GlobalSyncUpBySum(sum);
      }
      if (!any_missing_) {
        target_means_[k] = sum / sum_weights;
      } else {
        // a missing label is stored as 0, so only the weight sum depends on the mask
        double target_weight = LabelledWeight(missing_, weights_, k, num_data_, deterministic_);
        if (Network::num_machines() > 1) {
          target_weight = Network::GlobalSyncUpBySum(target_weight);
        }
        target_means_[k] = (target_weight > 0.0) ? (sum / target_weight) : 0.0;
      }
    }
  }

  void GetGradients(const double* score, score_t* gradients,
                    score_t* hessians) const override {
    for (int k = 0; k < num_target_; ++k) {
      if (!active_targets_(k)) {
        continue;
      }
      const size_t offset = static_cast<size_t>(k) * num_data_;
      const label_t* target_label = label_ + offset;
      const double* target_score = score + offset;
      score_t* target_grad = gradients + offset;
      score_t* target_hess = hessians + offset;
      if (weights_ == nullptr) {
        #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
        for (data_size_t i = 0; i < num_data_; ++i) {
          target_grad[i] = static_cast<score_t>(target_score[i] - target_label[i]);
          target_hess[i] = 1.0f;
        }
      } else {
        #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
        for (data_size_t i = 0; i < num_data_; ++i) {
          target_grad[i] = static_cast<score_t>(
            (target_score[i] - target_label[i]) * weights_[i]);
          target_hess[i] = static_cast<score_t>(weights_[i]);
        }
      }
    }
    ZeroMissingLabelGradients(missing_, 0, static_cast<size_t>(num_target_) * static_cast<size_t>(num_data_),
                              gradients, hessians);
  }

  void ConvertOutput(const double* input, double* output) const override {
    for (int k = 0; k < num_target_; ++k) {
      output[k] = input[k];
    }
  }

  OutputTransform DescribeOutputTransform() const override {
    return OutputTransform{OutputTransformKind::kNone, 1.0};
  }

  bool GetPointwiseLoss(PointwiseLoss* out) const override {
    *out = PointwiseLoss();
    out->kind = PointwiseLoss::Kind::kL2;
    return true;
  }

  void SetActiveTargets(const std::vector<bool>& active) const override {
    if (active_targets_.Set(active)) {
      // the constant hessians of a target that trains again may never have been written
      InvalidateConstHessCache();
    }
  }

  const char* GetName() const override { return "multi_regression"; }

  std::string ToString() const override {
    std::stringstream str_buf;
    str_buf << GetName() << " ";
    str_buf << "num_class:" << num_target_;
    return str_buf.str();
  }

  int NumModelPerIteration() const override { return num_target_; }

  int NumPredictOneRow() const override { return num_target_; }

  bool IsConstantHessian() const override { return weights_ == nullptr && !any_missing_; }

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
    return target_means_[class_id];
  }

  double BoostFromScoreWithRowMult(int class_id, const uint8_t* row_mult) const override {
    if (row_mult == nullptr) {
      return BoostFromScore(class_id);
    }
    const size_t label_offset = static_cast<size_t>(class_id) * static_cast<size_t>(num_data_);
    const label_t* target_label = label_ + label_offset;
    auto sums = ParallelExactDoubleSum2<data_size_t>(
        num_data_, [this, target_label, label_offset, row_mult](data_size_t i, double* sl, double* sw) {
          const uint8_t m = row_mult[i];
          if (m == 0u || IsLabelMissing(missing_, label_offset + static_cast<size_t>(i))) return;
          const double w = (weights_ != nullptr) ? (static_cast<double>(weights_[i]) * static_cast<double>(m))
                                                 : static_cast<double>(m);
          *sl = static_cast<double>(target_label[i]) * w;
          *sw = w;
        });
    double suml = sums.first;
    double sumw = sums.second;
    if (Network::num_machines() > 1) {
      suml = Network::GlobalSyncUpBySum(suml);
      sumw = Network::GlobalSyncUpBySum(sumw);
    }
    return (sumw > 0.0) ? (suml / sumw) : 0.0;
  }

 protected:
  /*! \brief SetActiveTargets */
  mutable ActiveTargets active_targets_;
  /*! \brief Number of targets (carried by num_class) */
  int num_target_;
  /*! \brief Number of data rows */
  data_size_t num_data_;
  /*! \brief Column-major [target * num_data + i] label pointer */
  const label_t* label_;
  /*! \brief Bitmask of missing (NaN) labels, or nullptr if every target is observed in every row */
  const uint32_t* missing_ = nullptr;
  /*! \brief True if any machine has missing labels */
  bool any_missing_ = false;
  /*! \brief Whether each target has a label at all (empty without a mask) */
  std::vector<bool> target_has_label_;
  /*! \brief See TargetHasGradients; empty when no label is missing */
  std::vector<bool> target_has_gradients_;
  /*! \brief Per-row weights (broadcast over targets) */
  const label_t* weights_;
  /*! \brief Per-target weighted label means (boost-from-average seeds) */
  std::vector<double> target_means_;
  bool deterministic_;
};

}  // namespace Falcata

#endif  // FALCATA_SRC_OBJECTIVE_MULTI_REGRESSION_OBJECTIVE_HPP_
