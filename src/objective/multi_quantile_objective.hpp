/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_MULTI_QUANTILE_OBJECTIVE_HPP_
#define FALCATA_SRC_OBJECTIVE_MULTI_QUANTILE_OBJECTIVE_HPP_

#include <Falcata/network.h>
#include <Falcata/objective_function.h>
#include <Falcata/utils/array_args.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/label_mask.h>
#include <Falcata/utils/threading.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "label_mask_stats.hpp"
#include "multi_quantile_math.hpp"

namespace Falcata {

template <typename T, typename DataReader>
inline T MQPercentile(DataReader data_reader, data_size_t cnt_data, double alpha) {
  if (cnt_data <= 0) {
    return static_cast<T>(0);
  }
  if (cnt_data == 1) {
    return data_reader(0);
  }
  std::vector<T> ref_data(static_cast<size_t>(cnt_data));
  for (data_size_t i = 0; i < cnt_data; ++i) {
    ref_data[static_cast<size_t>(i)] = data_reader(i);
  }
  const double float_pos = static_cast<double>(cnt_data - 1) * (1.0 - alpha);
  const data_size_t pos = static_cast<data_size_t>(float_pos) + 1;
  if (pos < 1) {
    return ref_data[ArrayArgs<T>::ArgMax(ref_data)];
  } else if (pos >= cnt_data) {
    return ref_data[ArrayArgs<T>::ArgMin(ref_data)];
  } else {
    const double bias = float_pos - static_cast<double>(pos - 1);
    if (pos > cnt_data / 2) {
      ArrayArgs<T>::ArgMaxAtK(&ref_data, 0, cnt_data, pos - 1);
      const T v1 = ref_data[static_cast<size_t>(pos - 1)];
      const T v2 = ref_data[static_cast<size_t>(pos) +
                            ArrayArgs<T>::ArgMax(ref_data.data() + pos, cnt_data - pos)];
      return static_cast<T>(v1 - (v1 - v2) * bias);
    } else {
      ArrayArgs<T>::ArgMaxAtK(&ref_data, 0, cnt_data, pos);
      const T v2 = ref_data[static_cast<size_t>(pos)];
      const T v1 = ref_data[ArrayArgs<T>::ArgMin(ref_data.data(), pos)];
      return static_cast<T>(v1 - (v1 - v2) * bias);
    }
  }
}

template <typename T, typename DataReader, typename WeightReader>
inline T MQWeightedPercentile(DataReader data_reader, WeightReader weight_reader,
                              data_size_t cnt_data, double alpha) {
  if (cnt_data <= 0) {
    return static_cast<T>(0);
  }
  std::vector<data_size_t> sorted_idx;
  sorted_idx.reserve(static_cast<size_t>(cnt_data));
  for (data_size_t i = 0; i < cnt_data; ++i) {
    if (static_cast<double>(weight_reader(i)) > 0.0) {
      sorted_idx.push_back(i);
    }
  }
  const data_size_t active_cnt = static_cast<data_size_t>(sorted_idx.size());
  if (active_cnt == 0) {
    return static_cast<T>(0);
  }
  if (active_cnt == 1) {
    return data_reader(sorted_idx[0]);
  }
  std::stable_sort(sorted_idx.begin(), sorted_idx.end(),
                   [&](data_size_t a, data_size_t b) {
                     return data_reader(a) < data_reader(b);
                   });
  std::vector<double> weighted_cdf(static_cast<size_t>(active_cnt));
  weighted_cdf[0] = static_cast<double>(weight_reader(sorted_idx[0]));
  for (data_size_t i = 1; i < active_cnt; ++i) {
    weighted_cdf[static_cast<size_t>(i)] =
        weighted_cdf[static_cast<size_t>(i - 1)] +
        static_cast<double>(weight_reader(sorted_idx[static_cast<size_t>(i)]));
  }
  const double threshold = weighted_cdf[static_cast<size_t>(active_cnt - 1)] * alpha;
  size_t pos = static_cast<size_t>(
      std::upper_bound(weighted_cdf.begin(), weighted_cdf.end(), threshold) -
      weighted_cdf.begin());
  pos = std::min(pos, static_cast<size_t>(active_cnt - 1));
  if (pos == 0 || pos == static_cast<size_t>(active_cnt - 1)) {
    return data_reader(sorted_idx[pos]);
  }
  CHECK_GE(threshold, weighted_cdf[pos - 1]);
  CHECK_LT(threshold, weighted_cdf[pos]);
  const T v1 = data_reader(sorted_idx[pos - 1]);
  const T v2 = data_reader(sorted_idx[pos]);
  if (weighted_cdf[pos] - weighted_cdf[pos - 1] >= 1.0) {
    return static_cast<T>(
        (threshold - weighted_cdf[pos - 1]) / (weighted_cdf[pos] - weighted_cdf[pos - 1]) * (v2 - v1) + v1);
  } else {
    return static_cast<T>(v1);
  }
}

/*!
 * \brief Joint multi-quantile (pinball loss) regression over a vector of quantile levels
 *        alpha = [a_0, ..., a_{K-1}] in (0, 1).
 *
 * Works in both ``tree_mode="scalar"`` (K round-robin trees per iteration, CPU & CUDA)
 * and ``tree_mode="vector_leaf"`` (one shared-structure K-output tree per iteration on CUDA,
 * sharing identical per-row Hessians across all quantile levels). Supports exact per-leaf
 * weighted quantile renewal and optional non-crossing output rearrangement. A row whose label is
 * NaN is missing: it gets no gradient or Hessian, and every quantile (initial scores, leaf renewal)
 * is taken over the labelled rows only.
 */
class MultiQuantileLoss : public ObjectiveFunction {
 public:
  explicit MultiQuantileLoss(const Config& config)
      : alphas_(config.quantile_alpha),
        non_crossing_(config.quantile_non_crossing) {
    ValidateAlphas();
  }

  explicit MultiQuantileLoss(const std::vector<std::string>& strs) {
    for (const auto& str : strs) {
      auto tokens = Common::Split(str.c_str(), ':');
      if (tokens.size() == 2 && tokens[0] == std::string("quantile_alpha")) {
        auto vals = Common::Split(tokens[1].c_str(), ',');
        alphas_.clear();
        alphas_.reserve(vals.size());
        for (const auto& v : vals) {
          double a = 0.0;
          const char* end = Common::AtofPrecise(v.c_str(), &a);
          if (end == v.c_str() || *end != '\0') {
            Log::Fatal("Invalid quantile_alpha value '%s' in multi_quantile objective", v.c_str());
          }
          alphas_.push_back(a);
        }
      } else if (tokens.size() == 2 && tokens[0] == std::string("non_crossing")) {
        int flag = 0;
        Common::Atoi(tokens[1].c_str(), &flag);
        non_crossing_ = (flag != 0);
      }
    }
    ValidateAlphas();
  }

  ~MultiQuantileLoss() override {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();
    any_nonpositive_weight_ = false;
    if (weights_ != nullptr) {
      for (data_size_t i = 0; i < num_data_; ++i) {
        if (!std::isfinite(weights_[i]) || weights_[i] < 0.0) {
          Log::Fatal("multi_quantile requires finite non-negative sample weights.");
        }
        if (!(static_cast<double>(weights_[i]) > 0.0)) {
          any_nonpositive_weight_ = true;
        }
      }
    }
    for (data_size_t i = 0; i < num_data_; ++i) {
      if (!std::isfinite(label_[i])) {
        Log::Fatal("multi_quantile requires finite regression labels.");
      }
    }
    missing_ = metadata.label_missing();
    any_missing_ = AnyMachineHasMissingLabels(missing_);
    if (any_missing_) {
      double num_labelled = LabelledWeight(missing_, nullptr, 0, num_data_, false);
      if (Network::num_machines() > 1) {
        num_labelled = Network::GlobalSyncUpBySum(num_labelled);
      }
      if (!(num_labelled > 0.0)) {
        Log::Fatal("multi_quantile: every label is missing (NaN).");
      }
    }
  }

  void GetGradients(const double* score, score_t* gradients, score_t* hessians) const override {
    if (num_data_ <= 0) {
      return;
    }
    const int K = static_cast<int>(alphas_.size());
    const size_t n = static_cast<size_t>(num_data_);
    for (int k = 0; k < K; ++k) {
      const double alpha = alphas_[static_cast<size_t>(k)];
      const double* score_k = score + static_cast<size_t>(k) * n;
      score_t* grad_k = gradients + static_cast<size_t>(k) * n;
      score_t* hess_k = hessians + static_cast<size_t>(k) * n;
      if (weights_ == nullptr) {
        #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
        for (data_size_t i = 0; i < num_data_; ++i) {
          grad_k[i] = PinballGradPointwise(static_cast<double>(label_[i]), score_k[i], alpha, 1.0);
          hess_k[i] = 1.0f;
        }
      } else {
        #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
        for (data_size_t i = 0; i < num_data_; ++i) {
          const double w = static_cast<double>(weights_[i]);
          grad_k[i] = PinballGradPointwise(static_cast<double>(label_[i]), score_k[i], alpha, w);
          hess_k[i] = static_cast<score_t>(w);
        }
      }
      ZeroMissingLabelGradients(missing_, 0, n, grad_k, hess_k);
    }
  }

  void ConvertOutput(const double* input, double* output) const override {
    const int K = static_cast<int>(alphas_.size());
    for (int k = 0; k < K; ++k) {
      output[k] = input[k];
    }
    if (non_crossing_) {
      SortQuantilesInPlace(output, K);
    }
  }

  OutputTransform DescribeOutputTransform() const override {
    return OutputTransform{
        non_crossing_ ? OutputTransformKind::kSortQuantiles : OutputTransformKind::kNone, 1.0};
  }

  const char* GetName() const override { return "multi_quantile"; }

  std::string ToString() const override {
    std::ostringstream oss;
    oss << GetName() << " quantile_alpha:";
    oss << std::setprecision(17);
    for (size_t k = 0; k < alphas_.size(); ++k) {
      if (k > 0) {
        oss << ",";
      }
      oss << alphas_[k];
    }
    oss << " non_crossing:" << (non_crossing_ ? 1 : 0);
    return oss.str();
  }

  int NumModelPerIteration() const override { return static_cast<int>(alphas_.size()); }

  int NumPredictOneRow() const override { return static_cast<int>(alphas_.size()); }

  bool IsConstantHessian() const override { return weights_ == nullptr && !any_missing_; }

  void ZeroMissingLabelNoise(score_t* gradients) const override {
    const size_t n = static_cast<size_t>(num_data_);
    for (size_t k = 0; k < alphas_.size(); ++k) {
      ZeroMissingLabelGradients(missing_, 0, n, gradients + k * n, gradients + k * n);
    }
  }

  bool IsRenewTreeOutput() const override { return true; }

  double RenewTreeOutput(double ori_output,
                         std::function<double(const label_t*, int)> residual_getter,
                         const data_size_t* index_mapper,
                         const data_size_t* bagging_mapper,
                         data_size_t num_data_in_leaf) const override {
    return RenewTreeOutputForClass(0, ori_output, residual_getter, index_mapper, bagging_mapper, num_data_in_leaf);
  }

  bool HasMissingLabels() const override { return any_missing_; }

  bool HasRenewalRowFilter() const override { return any_missing_ || any_nonpositive_weight_; }

  bool HasLabelledRow(const data_size_t* index_mapper, const data_size_t* bagging_mapper,
                      data_size_t num_data_in_leaf) const override {
    if (!any_missing_ && weights_ == nullptr) {
      return num_data_in_leaf > 0;
    }
    for (data_size_t i = 0; i < num_data_in_leaf; ++i) {
      if (IsUsableRow((bagging_mapper == nullptr) ? index_mapper[i] : bagging_mapper[index_mapper[i]])) {
        return true;
      }
    }
    return false;
  }

  double RenewTreeOutputForClass(int class_id,
                                 double,
                                 std::function<double(const label_t*, int)> residual_getter,
                                 const data_size_t* index_mapper,
                                 const data_size_t* bagging_mapper,
                                 data_size_t num_data_in_leaf) const override {
    CHECK(class_id >= 0 && class_id < static_cast<int>(alphas_.size()));
    const double alpha = alphas_[static_cast<size_t>(class_id)];
    if (missing_ != nullptr) {
      std::vector<data_size_t> rows;
      rows.reserve(static_cast<size_t>(num_data_in_leaf));
      for (data_size_t i = 0; i < num_data_in_leaf; ++i) {
        const data_size_t row = (bagging_mapper == nullptr) ? index_mapper[i] : bagging_mapper[index_mapper[i]];
        if (!IsLabelMissing(missing_, static_cast<size_t>(row))) {
          rows.push_back(row);
        }
      }
      const auto residual = [&](data_size_t i) { return residual_getter(label_, rows[static_cast<size_t>(i)]); };
      const data_size_t num_rows = static_cast<data_size_t>(rows.size());
      if (weights_ == nullptr) {
        return MQPercentile<double>(residual, num_rows, alpha);
      }
      return MQWeightedPercentile<double>(
          residual, [&](data_size_t i) { return weights_[rows[static_cast<size_t>(i)]]; }, num_rows, alpha);
    }
    if (weights_ == nullptr) {
      if (bagging_mapper == nullptr) {
        return MQPercentile<double>(
            [&](data_size_t i) { return residual_getter(label_, index_mapper[i]); },
            num_data_in_leaf, alpha);
      } else {
        return MQPercentile<double>(
            [&](data_size_t i) { return residual_getter(label_, bagging_mapper[index_mapper[i]]); },
            num_data_in_leaf, alpha);
      }
    } else {
      if (bagging_mapper == nullptr) {
        return MQWeightedPercentile<double>(
            [&](data_size_t i) { return residual_getter(label_, index_mapper[i]); },
            [&](data_size_t i) { return weights_[index_mapper[i]]; },
            num_data_in_leaf, alpha);
      } else {
        return MQWeightedPercentile<double>(
            [&](data_size_t i) { return residual_getter(label_, bagging_mapper[index_mapper[i]]); },
            [&](data_size_t i) { return weights_[bagging_mapper[index_mapper[i]]]; },
            num_data_in_leaf, alpha);
      }
    }
  }

  double BoostFromScore(int class_id) const override {
    if (any_missing_ || Network::num_machines() > 1) {
      return BoostFromLabelledRows(class_id, nullptr);
    }
    if (num_data_ <= 0) {
      return 0.0;
    }
    CHECK(class_id >= 0 && class_id < static_cast<int>(alphas_.size()));
    const double alpha = alphas_[static_cast<size_t>(class_id)];
    if (weights_ != nullptr) {
      return static_cast<double>(MQWeightedPercentile<label_t>(
          [&](data_size_t i) { return label_[i]; },
          [&](data_size_t i) { return weights_[i]; },
          num_data_, alpha));
    } else {
      return static_cast<double>(MQPercentile<label_t>(
          [&](data_size_t i) { return label_[i]; },
          num_data_, alpha));
    }
  }

  double BoostFromScoreWithRowMult(int class_id, const uint8_t* row_mult) const override {
    if (row_mult == nullptr) {
      return BoostFromScore(class_id);
    }
    return BoostFromLabelledRows(class_id, row_mult);
  }

  bool ClassNeedTrain(int) const override { return true; }

  const std::vector<double>& alphas() const { return alphas_; }

  bool non_crossing() const { return non_crossing_; }

 protected:
  /*! \brief Whether the row counts in a quantile: it has a label, and a positive weight */
  bool IsUsableRow(data_size_t row) const {
    return !IsLabelMissing(missing_, static_cast<size_t>(row)) && (weights_ == nullptr || weights_[row] > 0.0f);
  }

  /*! \brief Label quantile over the labelled rows, with optional per-row multiplicities */
  double BoostFromLabelledRows(int class_id, const uint8_t* row_mult) const {
    bool has_label = false;
    const double score = LocalBoostFromLabelledRows(class_id, row_mult, &has_label);
    if (Network::num_machines() <= 1) {
      return score;
    }
    // the caller averages over all machines: scale so that this is the average over the machines that have labels
    const double num_labelled = Network::GlobalSyncUpBySum(has_label ? 1.0 : 0.0);
    return (has_label && num_labelled > 0.0) ? score * Network::num_machines() / num_labelled : 0.0;
  }

  double LocalBoostFromLabelledRows(int class_id, const uint8_t* row_mult, bool* has_label) const {
    CHECK(class_id >= 0 && class_id < static_cast<int>(alphas_.size()));
    const double alpha = alphas_[static_cast<size_t>(class_id)];
    std::vector<data_size_t> active;
    active.reserve(static_cast<size_t>(num_data_));
    bool has_gt1 = false;
    for (data_size_t i = 0; i < num_data_; ++i) {
      const uint8_t mult = (row_mult != nullptr) ? row_mult[i] : static_cast<uint8_t>(1);
      if (mult > 0u && IsUsableRow(i)) {
        active.push_back(i);
        if (mult > 1u) {
          has_gt1 = true;
        }
      }
    }
    *has_label = !active.empty();
    if (active.empty()) {
      return 0.0;
    }
    const data_size_t n_active = static_cast<data_size_t>(active.size());
    if (weights_ == nullptr && !has_gt1) {
      return static_cast<double>(MQPercentile<label_t>(
          [&](data_size_t k) { return label_[active[static_cast<size_t>(k)]]; },
          n_active, alpha));
    } else {
      return static_cast<double>(MQWeightedPercentile<label_t>(
          [&](data_size_t k) { return label_[active[static_cast<size_t>(k)]]; },
          [&](data_size_t k) {
            const data_size_t row = active[static_cast<size_t>(k)];
            const double mult = (row_mult != nullptr) ? static_cast<double>(row_mult[row]) : 1.0;
            return weights_ != nullptr ? static_cast<double>(weights_[row]) * mult : mult;
          },
          n_active, alpha));
    }
  }

  void ValidateAlphas() const {
    if (alphas_.size() < 2) {
      Log::Fatal("objective=multi_quantile requires quantile_alpha with at least 2 levels in (0, 1), got %zu. "
                 "For a single quantile use objective=quantile with alpha.",
                 alphas_.size());
    }
    for (size_t k = 0; k < alphas_.size(); ++k) {
      if (!std::isfinite(alphas_[k]) || !(alphas_[k] > 0.0 && alphas_[k] < 1.0)) {
        Log::Fatal("multi_quantile requires every quantile_alpha in (0, 1), got quantile_alpha[%zu]=%g",
                   k, alphas_[k]);
      }
      if (non_crossing_ && k > 0 && alphas_[k] < alphas_[k - 1]) {
        Log::Fatal("quantile_non_crossing=true requires quantile_alpha to be sorted in ascending order "
                   "(got quantile_alpha[%zu]=%g < quantile_alpha[%zu]=%g).",
                   k, alphas_[k], k - 1, alphas_[k - 1]);
      }
    }
  }

  data_size_t num_data_ = 0;
  const label_t* label_ = nullptr;
  const label_t* weights_ = nullptr;
  /*! \brief Bitmask of missing (NaN) labels, or nullptr if every row has a label */
  const uint32_t* missing_ = nullptr;
  /*! \brief True if any machine has missing labels */
  bool any_missing_ = false;
  /*! \brief True if weights_ is present and at least one row has weight <= 0 */
  bool any_nonpositive_weight_ = false;
  std::vector<double> alphas_;
  bool non_crossing_ = false;
};

}  // namespace Falcata

#endif  // FALCATA_SRC_OBJECTIVE_MULTI_QUANTILE_OBJECTIVE_HPP_
