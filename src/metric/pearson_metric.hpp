/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_METRIC_PEARSON_METRIC_HPP_
#define FALCATA_SRC_METRIC_PEARSON_METRIC_HPP_

#include <Falcata/metric.h>
#include <Falcata/objective_function.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "pooled_pearson.hpp"

#ifdef __CUDACC__
#define FALCATA_PEARSON_HD __host__ __device__ inline
#else
#define FALCATA_PEARSON_HD inline
#endif

namespace Falcata {

/*!
 * \brief Moments of the predictions: sums of weight * {1, d, d^2, d * label} with d = (prediction - centre) * scale and
 * a centred label, and the largest |d|.
 */
struct PearsonSums {
  double weight, shift, squares, cross, largest;
  FALCATA_PEARSON_HD void Add(double w, double d, double label) {
    const double wd = w * d, size = d < 0.0 ? -d : d;
    weight += w;
    shift += wd;
    squares += wd * d;
    cross += wd * label;
    largest = size > largest ? size : largest;
  }
  FALCATA_PEARSON_HD void Add(const PearsonSums& other) {
    weight += other.weight;
    shift += other.shift;
    squares += other.squares;
    cross += other.cross;
    largest = other.largest > largest ? other.largest : largest;
  }
};

/*!
 * \brief Weighted Pearson correlation between predictions and labels over all rows pooled (higher is better).
 *
 * Constant predictions have no correlation and score 0, as in ``era_corr``: a model that has not split yet must not
 * stop training. With a constant label or no weight every prediction scores 0, after a warning.
 */
class PearsonMetric : public Metric {
 public:
  explicit PearsonMetric(const Config&) : name_(1, "pearson") {}

  const std::vector<std::string>& GetName() const override { return name_; }

  double factor_to_bigger_better() const override { return 1.0; }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();
    if (metadata.has_non_finite_label() || metadata.has_non_finite_weight()) {
      Log::Fatal("Metric 'pearson' requires finite labels and weights");
    }
    first_row_ = 0;
    for (data_size_t i = num_data_ - 1; i >= 0; --i) {
      if (Weight(i) < 0.0) {
        Log::Fatal("Metric 'pearson' requires nonnegative weights, row %d has %g", i, Weight(i));
      }
      if (Weight(i) > 0.0) {
        first_row_ = i;
      }
    }
    label_center_ = label_shift_ = label_squares_ = 0.0;
    if (num_data_ > 0) {
      const auto label = [this](data_size_t i) { return static_cast<double>(label_[i]); };
      // about the first label, a constant label has exactly zero moments
      label_center_ = label(first_row_);
      const PearsonSums about_first = SumRows(label, label_center_, 1.0);
      if (about_first.squares > 0.0) {
        label_center_ += about_first.shift / about_first.weight;
        const PearsonSums about_mean = SumRows(label, label_center_, 1.0);
        label_shift_ = about_mean.shift;
        label_squares_ = pooled_pearson::CenteredSum(about_mean.weight, about_mean.shift, about_mean.shift,
                                                     about_mean.squares);
      }
    }
    if (!(label_squares_ > 0.0)) {
      Log::Warning("Metric 'pearson' is undefined because the label is constant or all weights are zero; it reports 0");
    }
  }

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override {
    const auto prediction = [score, objective](data_size_t i) {
      double value = score[i];
      if (objective != nullptr) {
        objective->ConvertOutput(&score[i], &value);
      }
      return value;
    };
    if (!(label_squares_ > 0.0)) {
      return {0.0};
    }
    return EvalAbout([&](double offset, double scale) {
      return SumRows(prediction, prediction(first_row_) * scale + offset, scale);
    });
  }

 protected:
  /*!
   * \brief The correlation, given a function that sums the rows about a centre and in a unit. The centre is given as
   * an offset, in that unit, from the prediction for first_row_, so constant predictions show exactly zero moments at offset 0. Further
   * passes follow only if the squares leave the range of a double, or if that prediction is far from the bulk.
   */
  template <typename SUM>
  std::vector<double> EvalAbout(const SUM& sum) const {
    double scale = 1.0;
    PearsonSums s = sum(0.0, scale);
    if (s.largest == 0.0 && s.squares == 0.0) {
      return {0.0};
    }
    if (!(s.largest > 1e-100 && s.largest < 1e100)) {
      // a difference can overflow although both predictions are finite
      scale = std::isfinite(s.largest) ? pooled_pearson::UnitScale(s.largest) : std::ldexp(1.0, -1022);
      s = sum(0.0, scale);
    }
    if (std::isfinite(s.squares) && !pooled_pearson::WellCentered(s.weight, s.shift, s.squares)) {
      s = sum(s.shift / s.weight, scale);
    }
    const double squares = pooled_pearson::CenteredSum(s.weight, s.shift, s.shift, s.squares);
    if (!std::isfinite(squares)) {
      return {std::numeric_limits<double>::quiet_NaN()};
    }
    if (!(squares > 0.0)) {
      return {0.0};
    }
    return {pooled_pearson::Correlation(
        squares, label_squares_, pooled_pearson::CenteredSum(s.weight, s.shift, label_shift_, s.cross))};
  }

  double Weight(data_size_t i) const { return weights_ == nullptr ? 1.0 : static_cast<double>(weights_[i]); }

  /*!
   * \brief Sums about a centre given in units of 1 / scale. They run over fixed chunks added in order, so that the
   * result does not depend on the number of threads.
   */
  template <typename VALUE>
  PearsonSums SumRows(const VALUE& value, double center, double scale) const {
    constexpr data_size_t kChunk = 16384;
    const data_size_t num_chunks = num_data_ > 0 ? (num_data_ - 1) / kChunk + 1 : 0;
    std::vector<PearsonSums> chunks(static_cast<size_t>(num_chunks));
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) if (num_chunks > 1)
    for (data_size_t c = 0; c < num_chunks; ++c) {
      PearsonSums local{};
      const data_size_t begin = c * kChunk, end = begin + std::min(kChunk, num_data_ - begin);
      for (data_size_t i = begin; i < end; ++i) {
        const double w = Weight(i);
        if (w > 0.0) {  // the prediction may be infinite otherwise
          local.Add(w, value(i) * scale - center, label_[i] - label_center_);
        }
      }
      chunks[static_cast<size_t>(c)] = local;
    }
    PearsonSums total{};
    for (const PearsonSums& chunk : chunks) {
      total.Add(chunk);
    }
    return total;
  }

  std::vector<std::string> name_;
  data_size_t num_data_ = 0;
  const label_t* label_ = nullptr;
  const label_t* weights_ = nullptr;
  data_size_t first_row_ = 0;  // the first row with weight
  double label_center_ = 0.0;   // the label's mean up to rounding, which label_shift_ corrects
  double label_shift_ = 0.0;
  double label_squares_ = 0.0;  // centred sum of squares; 0 when the metric is undefined
};

}  // namespace Falcata

#endif  // FALCATA_SRC_METRIC_PEARSON_METRIC_HPP_
