/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_ORDINAL_CDF_OBJECTIVE_HPP_
#define FALCATA_SRC_OBJECTIVE_ORDINAL_CDF_OBJECTIVE_HPP_

#include <Falcata/boosting.h>
#include <Falcata/network.h>
#include <Falcata/objective_function.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "ordinal_cdf_math.hpp"

namespace Falcata {

/*! \brief Fatal unless thresholds holds at least 2 finite, strictly ascending values */
inline void ValidateOrdinalThresholds(const std::vector<double>& thresholds) {
  if (thresholds.size() < 2) {
    Log::Fatal("objective=ordinal_cdf requires at least 2 ordinal_thresholds, got %zu", thresholds.size());
  }
  for (size_t k = 0; k < thresholds.size(); ++k) {
    if (!std::isfinite(thresholds[k])) {
      Log::Fatal("ordinal_thresholds must be finite, got ordinal_thresholds[%zu]=%g", k, thresholds[k]);
    }
    if (k > 0 && !(thresholds[k] > thresholds[k - 1])) {
      Log::Fatal("ordinal_thresholds must be strictly ascending (got ordinal_thresholds[%zu]=%g after %g)",
                 k, thresholds[k], thresholds[k - 1]);
    }
  }
}

/*! \brief Fatal unless every label is finite and every weight finite and non-negative */
inline void CheckOrdinalLabels(const char* name, const Metadata& metadata, data_size_t num_data) {
  // the setters replaced NaN and infinity by finite values and recorded that they did
  if (metadata.has_non_finite_label()) {
    Log::Fatal("%s requires finite labels, got NaN or infinity", name);
  }
  if (metadata.has_non_finite_weight()) {
    Log::Fatal("%s requires finite weights, got NaN or infinity", name);
  }
  if (metadata.label_size() != static_cast<size_t>(num_data)) {
    Log::Fatal("%s requires one label per row, got %zu labels for %d rows", name, metadata.label_size(), num_data);
  }
  const label_t* weights = metadata.weights();
  for (data_size_t i = 0; weights != nullptr && i < num_data; ++i) {
    if (weights[i] < 0.0f) {
      Log::Fatal("%s requires non-negative weights, got %g at row %d", name, static_cast<double>(weights[i]), i);
    }
  }
}

namespace ordinal_cdf_detail {

struct DoubleDouble {
  double hi = 0.0;
  double lo = 0.0;
};

inline DoubleDouble TwoSum(double a, double b) {
  const double s = a + b;
  const double bb = s - a;
  const double e = (a - (s - bb)) + (b - bb);
  return {s, e};
}

inline DoubleDouble DDAdd(DoubleDouble a, double b) {
  const DoubleDouble s = TwoSum(a.hi, b);
  return TwoSum(s.hi, s.lo + a.lo);
}

inline DoubleDouble DDAddDD(DoubleDouble a, DoubleDouble b) {
  const DoubleDouble s = TwoSum(a.hi, b.hi);
  return TwoSum(s.hi, s.lo + a.lo + b.lo);
}

}  // namespace ordinal_cdf_detail

/*!
 * \brief Lower the weights of heavy labels until none is more than 1 / num_steps of the new total
 *
 * Without such a label the weights stay as they are. With at most num_steps labels every label is one step.
 */
inline void CapLabelWeights(std::vector<double>* weights, size_t num_steps) {
  if (weights->size() <= num_steps) {
    std::fill(weights->begin(), weights->end(), 1.0);
    return;
  }
  std::vector<double> sorted(*weights);
  std::sort(sorted.begin(), sorted.end(), std::greater<double>());
  // light_weight[i]: total weight without the i heaviest labels. Summed from the light end with compensated
  // summation so spikes with nearly all the weight do not lose light labels and CPU/CUDA match across sum orders.
  std::vector<double> light_weight(num_steps, 0.0);
  ordinal_cdf_detail::DoubleDouble sum;
  for (size_t i = sorted.size(); i > 0; --i) {
    sum = ordinal_cdf_detail::DDAdd(sum, sorted[i - 1]);
    if (i <= num_steps) {
      light_weight[i - 1] = sum.hi + sum.lo;
    }
  }
  size_t num_heavy = 0;
  while (num_heavy + 1 < num_steps &&
         sorted[num_heavy] * static_cast<double>(num_steps - num_heavy) > light_weight[num_heavy]) {
    ++num_heavy;
  }
  if (num_heavy == 0) {
    return;
  }
  const double step = light_weight[num_heavy] / static_cast<double>(num_steps - num_heavy);
  for (double& weight : *weights) {
    weight = std::min(weight, step);
  }
}

/*!
 * \brief Choose thresholds from the labels. Every threshold is the midpoint of two adjacent distinct labels, rounded
 *        to label precision.
 *
 * method=tick puts one threshold in each gap between adjacent distinct labels and fails when there are more than
 * max_thresholds gaps. method=quantile splits max_thresholds between the labels below and above zero in proportion to
 * their weight. On each side the first threshold separates zero from the smallest non-zero magnitude and the others
 * follow at equal steps of the side's weight. A label heavier than a step counts as one step (CapLabelWeights), so
 * that a spike away from zero does not use up the thresholds of the other labels.
 * method=auto is tick when the gaps fit and quantile otherwise.
 */
inline std::vector<double> ChooseOrdinalThresholds(const label_t* label, const label_t* weights, data_size_t num_data,
                                                   const std::string& method, int max_thresholds) {
  std::vector<std::pair<double, double>> values;  // (label, weight), then one entry per distinct label
  values.reserve(static_cast<size_t>(num_data));
  for (data_size_t i = 0; i < num_data; ++i) {
    const double w = weights == nullptr ? 1.0 : static_cast<double>(weights[i]);
    if (w > 0.0) {
      values.emplace_back(static_cast<double>(label[i]), w);
    }
  }
  Common::ParallelSort(values.begin(), values.end(),
                       [](const std::pair<double, double>& a, const std::pair<double, double>& b) { return a < b; });
  size_t num_values = 0;
  for (size_t i = 0; i < values.size(); ++i) {
    if (num_values > 0 && values[num_values - 1].first == values[i].first) {
      values[num_values - 1].second += values[i].second;
    } else {
      values[num_values++] = values[i];
    }
  }
  values.resize(num_values);
  if (num_values < 3) {
    Log::Fatal("objective=ordinal_cdf needs at least 3 distinct labels to choose ordinal_thresholds, got %zu. "
               "Use objective=binary for a two-valued target.", num_values);
  }
  const size_t num_gaps = num_values - 1;
  // in label precision like given thresholds, and on the side of its gap that keeps the two labels apart
  const auto midpoint = [&values](size_t gap) {
    const double lower = values[gap].first;
    const double upper = values[gap + 1].first;
    const double mid = static_cast<double>(static_cast<label_t>(lower + (upper - lower) / 2.0));
    if (mid > 0.0) {
      return mid > lower ? mid : upper;
    }
    return mid < upper ? mid : lower;
  };
  std::vector<double> thresholds;
  const size_t limit = static_cast<size_t>(max_thresholds);
  if (method == std::string("tick") || (method == std::string("auto") && num_gaps <= limit)) {
    if (num_gaps > limit) {
      Log::Fatal("ordinal_threshold_method=tick needs %zu thresholds for %zu distinct labels, more than "
                 "ordinal_num_thresholds=%d. Raise ordinal_num_thresholds or use ordinal_threshold_method=quantile.",
                 num_gaps, num_values, max_thresholds);
    }
    for (size_t gap = 0; gap < num_gaps; ++gap) {
      thresholds.push_back(midpoint(gap));
    }
    return thresholds;
  }
  size_t num_negative = 0;
  size_t first_positive = num_values;
  std::vector<double> label_weights;  // of the non-zero labels
  for (size_t i = 0; i < num_values; ++i) {
    if (values[i].first < 0.0) {
      ++num_negative;
    } else if (values[i].first > 0.0) {
      first_positive = std::min(first_positive, i);
    }
    if (values[i].first != 0.0) {
      label_weights.push_back(values[i].second);
    }
  }
  CapLabelWeights(&label_weights, limit);
  ordinal_cdf_detail::DoubleDouble neg_dd;
  ordinal_cdf_detail::DoubleDouble pos_dd;
  for (size_t i = 0; i < label_weights.size(); ++i) {
    if (i < num_negative) {
      neg_dd = ordinal_cdf_detail::DDAdd(neg_dd, label_weights[i]);
    } else {
      pos_dd = ordinal_cdf_detail::DDAdd(pos_dd, label_weights[i]);
    }
  }
  const double negative_weight = neg_dd.hi + neg_dd.lo;
  const double positive_weight = pos_dd.hi + pos_dd.lo;
  int num_lower = static_cast<int>(std::lround(
      static_cast<double>(max_thresholds) * negative_weight / (negative_weight + positive_weight)));
  if (negative_weight > 0.0 && positive_weight > 0.0) {
    num_lower = std::min(std::max(num_lower, 1), max_thresholds - 1);
  }
  const int num_upper = max_thresholds - num_lower;
  // side: indices of one side's distinct labels from zero outwards; gap_below(i) is the gap on the zero side of i
  const auto add_side = [&](int count, size_t num_side, auto index_of, auto inner_gap_of) {
    if (count <= 0 || num_side == 0) {
      return;
    }
    const bool has_inner_gap = inner_gap_of(0) < num_gaps;
    std::vector<double> side(num_side);
    for (size_t i = 0; i < num_side; ++i) {
      side[i] = values[index_of(i)].second;
    }
    CapLabelWeights(&side, static_cast<size_t>(has_inner_gap ? count : count + 1));
    ordinal_cdf_detail::DoubleDouble side_dd;
    for (const double weight : side) {
      side_dd = ordinal_cdf_detail::DDAdd(side_dd, weight);
    }
    const double side_weight = side_dd.hi + side_dd.lo;
    double seen = 0.0;  // weight between zero and the current label, exclusive
    int step = 0;
    for (size_t i = 0; i < num_side && step < count; ++i) {
      const auto target = [&](int s) {
        return side_weight * (has_inner_gap ? static_cast<double>(s) / count : (s + 1.0) / (count + 1.0));
      };
      bool take = false;
      while (step < count && seen >= target(step) * (1.0 - 1e-12)) {
        take = true;
        ++step;
      }
      if (take && inner_gap_of(i) < num_gaps) {
        thresholds.push_back(midpoint(inner_gap_of(i)));
      }
      seen += side[i];
    }
  };
  // label i sits between gaps i - 1 and i; SIZE_MAX (from 0 - 1) and num_gaps both mean "no gap"
  add_side(num_lower, num_negative,
           [num_negative](size_t i) { return num_negative - 1 - i; },
           [num_negative](size_t i) { return num_negative - 1 - i; });
  add_side(num_upper, num_values - first_positive,
           [first_positive](size_t i) { return first_positive + i; },
           [first_positive](size_t i) { return first_positive + i - 1; });
  std::sort(thresholds.begin(), thresholds.end());
  thresholds.erase(std::unique(thresholds.begin(), thresholds.end()), thresholds.end());
  while (thresholds.size() < 2) {
    // the steps fell into one gap (most of the weight on one label): add the unused gap that splits it most evenly
    double best_balance = -1.0;
    double best = 0.0;
    double below = 0.0;
    double total = 0.0;
    for (const auto& value : values) {
      total += value.second;
    }
    for (size_t gap = 0; gap < num_gaps; ++gap) {
      below += values[gap].second;
      const double balance = std::min(below, total - below);
      const double candidate = midpoint(gap);
      if (balance > best_balance && std::find(thresholds.begin(), thresholds.end(), candidate) == thresholds.end()) {
        best_balance = balance;
        best = candidate;
      }
    }
    thresholds.insert(std::upper_bound(thresholds.begin(), thresholds.end(), best), best);
  }
  return thresholds;
}

/*! \brief Set num_class to the number of ordinal_thresholds, with the checks Config could not make without them */
inline void SetOrdinalNumClass(Config* config) {
  const int num_thresholds = static_cast<int>(config->ordinal_thresholds.size());
  if (!config->ordinal_num_class_from_auto && config->num_class != num_thresholds) {
    Log::Fatal("num_class=%d does not match the %d ordinal_thresholds in use. Leave num_class unset.",
               config->num_class, num_thresholds);
  }
  config->num_class = num_thresholds;
  config->ordinal_num_class_from_auto = false;
  if (!config->target_weights.empty() && static_cast<int>(config->target_weights.size()) != num_thresholds) {
    Log::Fatal("target_weights needs one value per target: got %zu for %d ordinal_thresholds.",
               config->target_weights.size(), num_thresholds);
  }
  if (config->tree_mode == std::string("vector_leaf") && config->sketch_method == std::string("none") &&
      num_thresholds > 16) {
    Log::Fatal("tree_mode=vector_leaf with sketch_method=none supports at most 16 targets, not %d ordinal_thresholds. "
               "Lower ordinal_num_thresholds or use another sketch_method.", num_thresholds);
  }
  if (config->tree_mode == std::string("vector_leaf") && config->sketch_method == std::string("none") &&
      config->sketch_outputs > 0 && config->sketch_outputs != num_thresholds) {
    Log::Fatal("sketch_outputs=%d conflicts with sketch_method=none and %d ordinal_thresholds.",
               config->sketch_outputs, num_thresholds);
  }
  if (config->sketch_outputs > num_thresholds) {
    Log::Warning("sketch_outputs=%d is more than the %d ordinal_thresholds in use, using %d", config->sketch_outputs,
                 num_thresholds, num_thresholds);
    config->sketch_outputs = num_thresholds;
  }
}

#ifdef USE_CUDA
std::vector<double> ChooseOrdinalThresholdsCUDA(const Metadata& metadata, data_size_t num_data,
                                                const std::string& method, int max_thresholds, int gpu_device_id);
#endif  // USE_CUDA

/*!
 * \brief Fill config->ordinal_thresholds from the training labels when objective=ordinal_cdf has none.
 *
 * Call it before the objective, the metrics and the boosting are built: num_class follows the number of thresholds.
 */
inline void ResolveOrdinalThresholds(Config* config, const Metadata& metadata, data_size_t num_data) {
  if (config->objective != std::string("ordinal_cdf") || !config->ordinal_thresholds.empty()) {
    return;
  }
  if (Network::num_machines() > 1) {
    Log::Fatal("Choosing ordinal_thresholds from the labels is not supported in distributed training: "
               "every machine would see different labels. Pass ordinal_thresholds.");
  }
  if (metadata.label() == nullptr) {
    Log::Fatal("objective=ordinal_cdf needs labels to choose ordinal_thresholds");
  }
#ifdef USE_CUDA
  if (config->device_type == std::string("cuda")) {
    config->ordinal_thresholds = ChooseOrdinalThresholdsCUDA(
        metadata, num_data, config->ordinal_threshold_method, config->ordinal_num_thresholds,
        config->gpu_device_id);
    SetOrdinalNumClass(config);
    Log::Info("ordinal_cdf: chose %d thresholds between %g and %g", config->num_class,
              config->ordinal_thresholds.front(), config->ordinal_thresholds.back());
    return;
  }
#endif  // USE_CUDA
  CheckOrdinalLabels("objective=ordinal_cdf", metadata, num_data);
  config->ordinal_thresholds = ChooseOrdinalThresholds(metadata.label(), metadata.weights(), num_data,
                                                       config->ordinal_threshold_method,
                                                       config->ordinal_num_thresholds);
  SetOrdinalNumClass(config);
  Log::Info("ordinal_cdf: chose %d thresholds between %g and %g", config->num_class,
            config->ordinal_thresholds.front(), config->ordinal_thresholds.back());
}

/*!
 * \brief Ordinal regression on cumulative indicators: one binary log loss per threshold.
 *
 * The indicators are 1[y <= t] for thresholds t <= 0 and 1[y >= t] for t > 0, so every output is a tail probability
 * that shrinks away from zero. Predictions are those probabilities, made monotone on each side of zero.
 *
 * ExpectedValue sums them to E[y]. The thresholds cut the label axis into K + 1 bins; with m_b the weighted mean
 * training label of bin b, E[y] = sum_b P(bin b) * m_b. Written in tail probabilities, that is the mean of the bin
 * around zero plus, for each threshold, its tail probability times the distance between the means of the two bins it
 * separates. The interval widths are therefore measured on the labels: thresholds need no even spacing, and labels
 * beyond the last threshold count with their own mean. For labels on an even grid with one threshold per gap, the
 * widths are the grid step.
 */
class OrdinalCDFLoss : public ObjectiveFunction {
 public:
  explicit OrdinalCDFLoss(const Config& config) : thresholds_(config.ordinal_thresholds) {
    if (thresholds_.empty()) {
      Log::Fatal("objective=ordinal_cdf has no ordinal_thresholds. They are chosen from the labels when a Booster is "
                 "trained; pass ordinal_thresholds where that is not possible.");
    }
    SetThresholds();
  }

  explicit OrdinalCDFLoss(const std::vector<std::string>& strs) {
    const auto parse = [](const std::string& text) {
      std::vector<double> out;
      for (const auto& token : Common::Split(text.c_str(), ',')) {
        double value = 0.0;
        const char* end = Common::AtofPrecise(token.c_str(), &value);
        if (end == token.c_str() || *end != '\0' || !std::isfinite(value)) {
          Log::Fatal("Invalid value '%s' in the ordinal_cdf objective of the model", token.c_str());
        }
        out.push_back(value);
      }
      return out;
    };
    for (const auto& str : strs) {
      const auto tokens = Common::Split(str.c_str(), ':');
      if (tokens.size() != 2) {
        continue;
      }
      if (tokens[0] == std::string("thresholds")) {
        thresholds_ = parse(tokens[1]);
      } else if (tokens[0] == std::string("bin_means")) {
        bin_means_ = parse(tokens[1]);
      }
    }
    SetThresholds();
    if (bin_means_.size() != thresholds_.size() + 1) {
      Log::Fatal("The ordinal_cdf objective of the model has %zu bin_means for %zu thresholds",
                 bin_means_.size(), thresholds_.size());
    }
    SetCoefficients();
  }

  ~OrdinalCDFLoss() override {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();
    InitLabelsAndBinStatistics(metadata, num_data);
  }

  void GetGradients(const double* score, score_t* gradients, score_t* hessians) const override {
    for (int k = 0; k < num_outputs(); ++k) {
      const size_t offset = static_cast<size_t>(k) * static_cast<size_t>(num_data_);
      const double threshold = thresholds_[static_cast<size_t>(k)];
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_data_; ++i) {
        OrdinalGradHess(score[offset + i], OrdinalTarget(static_cast<double>(label_[i]), threshold),
                        weights_ == nullptr ? 1.0 : static_cast<double>(weights_[i]),
                        gradients + offset + i, hessians + offset + i);
      }
    }
  }

  void ConvertOutput(const double* input, double* output) const override {
    OrdinalConvertRow(input, 1, output, 1, num_outputs(), num_lower_);
  }

  OutputTransform DescribeOutputTransform() const override {
    return OutputTransform{OutputTransformKind::kOrdinalCDF, static_cast<double>(num_lower_)};
  }

  /*!
   * \brief Keep the bin means of the objective this one replaces: all of them if both saw the same labels (they may
   *        have been refitted), otherwise those of the bins without labels here
   */
  void TransferStateFrom(const ObjectiveFunction* prev) const override {
    const auto* ordinal = dynamic_cast<const OrdinalCDFLoss*>(prev);
    if (ordinal == nullptr || bin_weights_.empty() || !HasSameOutputs(*ordinal)) {
      return;
    }
    if (ordinal->bin_weights_ == bin_weights_ && ordinal->label_means_ == label_means_) {
      old_means_ = ordinal->old_means_;
      bin_means_ = ordinal->bin_means_;
      SetCoefficients();
    } else {
      ContinueFrom(ordinal);
    }
  }

  /*! \brief Continue the model of prev (may be null): bins without labels here take its means */
  void ContinueFrom(const ObjectiveFunction* prev) const {
    const auto* ordinal = dynamic_cast<const OrdinalCDFLoss*>(prev);
    if (ordinal == nullptr || bin_weights_.empty() || !HasSameOutputs(*ordinal)) {
      return;
    }
    old_means_ = ordinal->bin_means_;
    BlendBinMeans(0.0);
  }

  /*! \brief The model was trained further: a later refit starts from its current means */
  void ForgetOldMeans() { old_means_.clear(); }

  /*!
   * \brief After a refit of the leaf values: decay * old mean + (1 - decay) * mean of the new labels in each bin, and
   *        the old mean in bins without new labels
   */
  void RefitBinMeans(double decay) {
    if (bin_weights_.empty()) {
      return;
    }
    if (old_means_.empty()) {
      old_means_ = bin_means_;
    }
    BlendBinMeans(decay);
    old_means_ = bin_means_;
  }

  bool HasSameOutputs(const ObjectiveFunction& other) const override {
    const auto* ordinal = dynamic_cast<const OrdinalCDFLoss*>(&other);
    return ordinal != nullptr && ordinal->thresholds_ == thresholds_;
  }

  /*! \brief Expected value of one row of ConvertOutput probabilities, laid out stride apart */
  double ExpectedValue(const double* probabilities, size_t stride) const {
    return OrdinalExpectedValue(probabilities, stride, coefficients_.data(), num_outputs(), center_);
  }

  const char* GetName() const override { return "ordinal_cdf"; }

  std::string ToString() const override {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());  // no decimal comma: commas separate the values
    oss << GetName() << std::setprecision(17);
    const auto append = [&oss](const char* key, const std::vector<double>& values) {
      oss << ' ' << key << ':';
      for (size_t i = 0; i < values.size(); ++i) {
        oss << (i > 0 ? "," : "") << values[i];
      }
    };
    append("thresholds", thresholds_);
    append("bin_means", bin_means_);
    return oss.str();
  }

  int NumModelPerIteration() const override { return num_outputs(); }

  int NumPredictOneRow() const override { return num_outputs(); }

  bool IsConstantHessian() const override { return false; }

  bool SkipEmptyClass() const override { return true; }

  /*! \brief No trees for a threshold with all rows on one side: its output is constant, as with objective=binary */
  bool ClassNeedTrain(int class_id) const override {
    double tail = 0.0;
    double total = 0.0;
    SumTailWeights(class_id, &tail, &total);
    return tail > 0.0 && tail < total;
  }

  /*! \brief Log odds of the weighted share of rows in the tail of one threshold */
  double BoostFromScore(int class_id) const override {
    double tail = 0.0;
    double total = 0.0;
    SumTailWeights(class_id, &tail, &total);
    if (!(total > 0.0)) {
      return 0.0;
    }
    const double p = std::min(std::max(tail / total, static_cast<double>(kEpsilon)),
                              1.0 - static_cast<double>(kEpsilon));
    return std::log(p / (1.0 - p));
  }

  int num_outputs() const { return static_cast<int>(thresholds_.size()); }
  int num_lower() const { return num_lower_; }
  const std::vector<double>& thresholds() const { return thresholds_; }
  const std::vector<double>& coefficients() const { return coefficients_; }
  double center() const { return center_; }

 protected:
  void SetThresholds() {
    ValidateOrdinalThresholds(thresholds_);
    num_lower_ = static_cast<int>(
        std::upper_bound(thresholds_.begin(), thresholds_.end(), 0.0) - thresholds_.begin());
  }

  /*! \brief Weight of the rows in the tail of one threshold, and of all rows, over all machines */
  void SumTailWeights(int class_id, double* tail, double* total) const {
    double inside = 0.0;
    double outside = 0.0;
    for (int b = 0; b <= num_outputs(); ++b) {
      const bool in_tail = class_id < num_lower_ ? b <= class_id : b > class_id;
      (in_tail ? inside : outside) += bin_weights_[static_cast<size_t>(b)];
    }
    *tail = inside;
    *total = outside > 0.0 ? inside + outside : inside;
  }

  /*! \brief Bin b holds the labels between thresholds b - 1 and b, a label on a threshold going to its tail side */
  size_t BinOf(double y) const {
    size_t b = static_cast<size_t>(
        std::upper_bound(thresholds_.begin(), thresholds_.end(), y) - thresholds_.begin());
    if (b > 0 && thresholds_[b - 1] == y && y <= 0.0) {
      --b;  // y <= t belongs to the lower tail of t
    }
    return b;
  }

  /*! \brief Validate labels/weights and compute bin statistics (overridden on CUDA) */
  virtual void InitLabelsAndBinStatistics(const Metadata& metadata, data_size_t num_data) {
    CheckOrdinalLabels("objective=ordinal_cdf", metadata, num_data);
    InitBinStatistics();
  }

  /*! \brief Weight and weighted mean label of every bin, over all machines */
  void InitBinStatistics() {
    const size_t num_bins = thresholds_.size() + 1;
    // fixed blocks with compensated summation, added in order: thread-count independent and cancellation-resistant
    constexpr data_size_t kBlockRows = 1 << 16;
    const int num_blocks = static_cast<int>((static_cast<int64_t>(num_data_) + kBlockRows - 1) / kBlockRows);
    std::vector<std::vector<ordinal_cdf_detail::DoubleDouble>> block_sums(static_cast<size_t>(num_blocks));
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int block = 0; block < num_blocks; ++block) {
      std::vector<ordinal_cdf_detail::DoubleDouble> sums(2 * num_bins);
      const int64_t begin = static_cast<int64_t>(block) * kBlockRows;
      const int64_t end = std::min<int64_t>(begin + kBlockRows, num_data_);
      for (int64_t i = begin; i < end; ++i) {
        const double y = static_cast<double>(label_[i]);
        const double w = weights_ == nullptr ? 1.0 : static_cast<double>(weights_[i]);
        const size_t b = BinOf(y);
        sums[b] = ordinal_cdf_detail::DDAdd(sums[b], w * y);
        sums[num_bins + b] = ordinal_cdf_detail::DDAdd(sums[num_bins + b], w);
      }
      block_sums[static_cast<size_t>(block)] = std::move(sums);
    }
    std::vector<ordinal_cdf_detail::DoubleDouble> dd_sums(2 * num_bins);
    for (const auto& block : block_sums) {
      for (size_t i = 0; i < dd_sums.size(); ++i) {
        dd_sums[i] = ordinal_cdf_detail::DDAddDD(dd_sums[i], block[i]);
      }
    }
    std::vector<double> sums(2 * num_bins, 0.0);  // weighted labels, then weights
    for (size_t i = 0; i < sums.size(); ++i) {
      sums[i] = dd_sums[i].hi + dd_sums[i].lo;
    }
    FinalizeBinStatistics(std::move(sums));
  }

  void FinalizeBinStatistics(std::vector<double> sums) {
    const size_t num_bins = thresholds_.size() + 1;
    if (Network::num_machines() > 1) {
      sums = Network::GlobalSum(&sums);
    }
    bin_weights_.assign(sums.begin() + static_cast<std::ptrdiff_t>(num_bins), sums.end());
    label_means_.resize(num_bins);
    for (size_t b = 0; b < num_bins; ++b) {
      const double lower = b > 0 ? thresholds_[b - 1] : thresholds_[0];
      const double upper = b < thresholds_.size() ? thresholds_[b] : thresholds_.back();
      // a bin without training labels gets its midpoint, or the threshold if it is an outer one
      const double mean = sums[num_bins + b] > 0.0 ? sums[b] / sums[num_bins + b] : lower + (upper - lower) / 2.0;
      label_means_[b] = ClampToBin(b, mean);
    }
    old_means_.clear();
    bin_means_ = label_means_;
    SetCoefficients();
  }

  /*! \brief Rounding must not push a mean out of its bin: the widths have to stay non-negative */
  double ClampToBin(size_t b, double mean) const {
    if (b > 0) {
      mean = std::max(mean, thresholds_[b - 1]);
    }
    return b < thresholds_.size() ? std::min(mean, thresholds_[b]) : mean;
  }

  void BlendBinMeans(double decay) const {
    for (size_t b = 0; b < bin_means_.size(); ++b) {
      bin_means_[b] = bin_weights_[b] > 0.0
                          ? ClampToBin(b, decay * old_means_[b] + (1.0 - decay) * label_means_[b])
                          : old_means_[b];
    }
    SetCoefficients();
  }

  void SetCoefficients() const {
    center_ = bin_means_[static_cast<size_t>(num_lower_)];
    coefficients_.resize(thresholds_.size());
    for (size_t k = 0; k < thresholds_.size(); ++k) {
      const double width = bin_means_[k + 1] - bin_means_[k];
      if (!(width >= 0.0)) {
        Log::Fatal("The ordinal_cdf bin means must ascend, got %g after %g", bin_means_[k + 1], bin_means_[k]);
      }
      coefficients_[k] = static_cast<int>(k) < num_lower_ ? -width : width;
    }
  }

  data_size_t num_data_ = 0;
  const label_t* label_ = nullptr;
  const label_t* weights_ = nullptr;
  std::vector<double> thresholds_;
  std::vector<double> bin_weights_;  // empty in a loaded model, like label_means_
  std::vector<double> label_means_;  // of the labels given to Init, midpoints in bins without labels
  // mutable for TransferStateFrom
  mutable std::vector<double> old_means_;  // to refit from: those of the model given to ContinueFrom, else empty
  mutable std::vector<double> bin_means_;
  mutable std::vector<double> coefficients_;
  mutable double center_ = 0.0;
  int num_lower_ = 0;
};

/*!
 * \brief Before training continues from a model: an ordinal_cdf config without thresholds takes the model's (other
 *        labels would give others), and one with other thresholds is refused
 */
inline void AdoptOrdinalThresholds(Config* config, const Boosting& model) {
  const ObjectiveFunction* model_objective = model.GetObjectiveFunction();
  if (model_objective == nullptr) {
    if (model.NumberOfTotalModel() > 0 && config->objective == std::string("ordinal_cdf")) {
      Log::Fatal("Cannot continue a model without a stored objective using objective=ordinal_cdf");
    }
    return;
  }
  const auto* ordinal = dynamic_cast<const OrdinalCDFLoss*>(model_objective);
  if ((ordinal != nullptr) != (config->objective == std::string("ordinal_cdf"))) {
    Log::Fatal("Cannot continue a model with objective=%s using objective=%s", model_objective->GetName(),
               config->objective.c_str());
  }
  if (ordinal == nullptr) {
    return;
  }
  if ((model.LeafValueDim() > 1) != (config->tree_mode == std::string("vector_leaf"))) {
    Log::Fatal("Cannot continue an ordinal_cdf model with another tree_mode than %s",
               model.LeafValueDim() > 1 ? "vector_leaf" : "scalar");
  }
  if (config->ordinal_thresholds.empty()) {
    config->ordinal_thresholds = ordinal->thresholds();
    SetOrdinalNumClass(config);
  } else if (config->ordinal_thresholds != ordinal->thresholds()) {
    Log::Fatal("ordinal_thresholds differ from those of the model to continue. Leave them unset to use the model's.");
  }
}

}  // namespace Falcata

#endif  // FALCATA_SRC_OBJECTIVE_ORDINAL_CDF_OBJECTIVE_HPP_
