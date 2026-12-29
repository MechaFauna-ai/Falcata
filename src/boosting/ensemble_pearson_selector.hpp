/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_ENSEMBLE_PEARSON_SELECTOR_HPP_
#define FALCATA_SRC_BOOSTING_ENSEMBLE_PEARSON_SELECTOR_HPP_

#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "../metric/pooled_pearson.hpp"
#include "ensemble_selector.hpp"

namespace Falcata {

/*!
 * \brief Regression ensemble weights chosen by the weighted Pearson correlation over all rows pooled.
 *
 * The rows are read twice, to get the means and the covariance matrix of the candidates and the label in every fold.
 * Everything after that, including cross-validation, works on those matrices.
 *
 * Candidates are compared and averaged as standardized columns, so their units do not matter. The final combination is
 * put on the label's scale by least squares and flattened to one weight per raw column and an intercept, neither of
 * which changes the correlation.
 */
namespace pearson_selector {

enum class Method : int { kBest = 0, kTopK = 1, kBlend = 2 };

/*!
 * \brief Weight, means and centred cross products of a set of rows. Without pairs, only the variances and the products
 * with the last column (the label) are kept, which is all that a single candidate needs.
 */
struct Moments {
  Moments(size_t size, bool pairs) : pairs(pairs), mean(size, 0.0), cross(pairs ? size * size : 2 * size, 0.0) {}
  /*! \brief Product of columns i <= j. */
  double& At(size_t i, size_t j) { return cross[Index(i, j)]; }
  double At(size_t i, size_t j) const { return cross[Index(i, j)]; }
  /*! \brief Calls visit(i, j) for every product that is kept. */
  template <typename VISIT>
  void ForEachPair(const VISIT& visit) const {
    for (size_t i = 0; i < mean.size(); ++i) {
      visit(i, i);
      for (size_t j = pairs ? i + 1 : std::max(i + 1, mean.size() - 1); j < mean.size(); ++j) {
        visit(i, j);
      }
    }
  }
  size_t Index(size_t i, size_t j) const {
    return pairs ? i * mean.size() + j : (i == j ? i : mean.size() + i);
  }
  bool pairs;
  double weight = 0.0;
  std::vector<double> mean;
  std::vector<double> cross;
};

/*!
 * \brief The moments of the union of disjoint sets of rows. Every added term is a square, so nothing cancels, and a
 * column that is constant over the union keeps a moment of exactly zero.
 */
inline Moments Merge(const std::vector<const Moments*>& parts, size_t size, bool pairs) {
  Moments out(size, pairs);
  const Moments* first = nullptr;
  for (const Moments* part : parts) {
    if (part->weight > 0.0) {
      if (first == nullptr || part->weight > first->weight) {
        first = part;
      }
    }
  }
  for (const Moments* part : parts) {
    if (part->weight > 0.0) {
      out.weight += part->weight;
      for (size_t j = 0; j < size; ++j) {
        out.mean[j] += part->weight * (part->mean[j] - first->mean[j]);
      }
    }
  }
  if (first == nullptr) {
    return out;
  }
  for (size_t j = 0; j < size; ++j) {
    out.mean[j] = first->mean[j] + out.mean[j] / out.weight;
  }
  for (const Moments* part : parts) {
    if (part->weight > 0.0) {
      out.ForEachPair([&](size_t i, size_t j) {
        out.At(i, j) += part->At(i, j) + part->weight * (part->mean[i] - out.mean[i]) * (part->mean[j] - out.mean[j]);
      });
    }
  }
  return out;
}

/*! \brief Moments per fold of the columns (value - shift) * scale. The label is the last column. */
struct FoldMoments {
  std::vector<Moments> folds;
  std::vector<double> shift;
  std::vector<double> scale;  // powers of two
};

inline FoldMoments ComputeFoldMoments(const double* X, const double* y, const double* sample_weight,
                                      const uint8_t* fold_ids, int64_t n_rows, size_t num_models, bool pairs,
                                      [[maybe_unused]] int threads) {
  const size_t size = num_models + 1;
  // rows with weight, ordered by fold
  int64_t count[257] = {};
  for (int64_t i = 0; i < n_rows; ++i) {
    count[(fold_ids == nullptr ? 0 : fold_ids[i]) + 1] += sample_weight == nullptr || sample_weight[i] > 0.0;
  }
  std::vector<int64_t> fold_begin(1, 0);
  int64_t next[256];
  for (int f = 0; f < 256; ++f) {
    next[f] = fold_begin.back();
    if (count[f + 1] > 0) {
      fold_begin.push_back(next[f] + count[f + 1]);
    }
  }
  std::vector<int64_t> rows(static_cast<size_t>(fold_begin.back()));
  for (int64_t i = 0; i < n_rows; ++i) {
    if (sample_weight == nullptr || sample_weight[i] > 0.0) {
      rows[static_cast<size_t>(next[fold_ids == nullptr ? 0 : fold_ids[i]]++)] = i;
    }
  }
  // parts of one fold each, cut the same way for every number of threads
  struct Part {
    size_t fold;
    int64_t begin, end;
  };
  std::vector<Part> parts;
  const int64_t part_rows = std::max<int64_t>(4096, (n_rows + 63) / 64);
  const size_t num_folds = fold_begin.size() - 1;
  for (size_t f = 0; f < num_folds; ++f) {
    for (int64_t begin = fold_begin[f]; begin < fold_begin[f + 1]; begin += part_rows) {
      parts.push_back({f, begin, std::min(begin + part_rows, fold_begin[f + 1])});
    }
  }
  const int num_parts = static_cast<int>(parts.size());

  // Ranges of the columns, and of the weight at the end.
  constexpr double kInf = std::numeric_limits<double>::infinity();
  std::vector<double> lowest(size + 1, kInf), highest(size + 1, -kInf);
  std::vector<std::vector<double>> part_lowest(parts.size(), lowest), part_highest(parts.size(), highest);
#pragma omp parallel for num_threads(threads) schedule(dynamic)
  for (int p = 0; p < num_parts; ++p) {
    double *lo = part_lowest[p].data(), *hi = part_highest[p].data();
    const auto add = [lo, hi](size_t j, double v) {
      lo[j] = std::min(lo[j], v);
      hi[j] = std::max(hi[j], v);
    };
    for (int64_t k = parts[p].begin; k < parts[p].end; ++k) {
      const int64_t i = rows[k];
      const double* x = X + static_cast<size_t>(i) * num_models;
      for (size_t j = 0; j < num_models; ++j) {
        add(j, x[j]);
      }
      add(num_models, y[i]);
      add(size, sample_weight == nullptr ? 1.0 : sample_weight[i]);
    }
  }
  FoldMoments out;
  out.shift.assign(size, 0.0);
  out.scale.assign(size, 1.0);
  for (size_t j = 0; j <= size; ++j) {
    for (int p = 0; p < num_parts; ++p) {
      lowest[j] = std::min(lowest[j], part_lowest[p][j]);
      highest[j] = std::max(highest[j], part_highest[p][j]);
    }
    if (j < size) {
      out.shift[j] = pooled_pearson::ExactShift(lowest[j], highest[j]);
      out.scale[j] = pooled_pearson::UnitScale(
          std::max(std::fabs(lowest[j] - out.shift[j]), std::fabs(highest[j] - out.shift[j])));
    }
  }
  const double weight_scale = pooled_pearson::UnitScale(highest[size]);
  if (!(lowest[size] * weight_scale > 0.0)) {
    Log::Fatal("FLC_EnsembleSelectPearson: the weights %g and %g are too far apart", lowest[size], highest[size]);
  }
  const auto value = [&](int64_t i, size_t j) {
    return ((j == num_models ? y[i] : X[static_cast<size_t>(i) * num_models + j]) - out.shift[j]) * out.scale[j];
  };
  const auto weight = [&](int64_t i) { return (sample_weight == nullptr ? 1.0 : sample_weight[i]) * weight_scale; };

  out.folds.assign(num_folds, Moments(size, pairs));
  // Means relative to the fold's first row, so that a constant column is reproduced exactly.
  std::vector<Moments> sums(parts.size(), Moments(0, pairs));
#pragma omp parallel for num_threads(threads) schedule(dynamic)
  for (int p = 0; p < num_parts; ++p) {
    const int64_t first = rows[fold_begin[parts[p].fold]];
    sums[p].mean.assign(size, 0.0);
    for (int64_t k = parts[p].begin; k < parts[p].end; ++k) {
      const int64_t i = rows[k];
      const double w = weight(i);
      sums[p].weight += w;
      for (size_t j = 0; j < size; ++j) {
        sums[p].mean[j] += w * (value(i, j) - value(first, j));
      }
    }
  }
  for (int p = 0; p < num_parts; ++p) {
    Moments& fold = out.folds[parts[p].fold];
    fold.weight += sums[p].weight;
    for (size_t j = 0; j < size; ++j) {
      fold.mean[j] += sums[p].mean[j];
    }
  }
  for (size_t f = 0; f < num_folds; ++f) {
    for (size_t j = 0; j < size; ++j) {
      out.folds[f].mean[j] = value(rows[fold_begin[f]], j) + out.folds[f].mean[j] / out.folds[f].weight;
    }
  }
#pragma omp parallel for num_threads(threads) schedule(dynamic)
  for (int p = 0; p < num_parts; ++p) {
    const double* mean = out.folds[parts[p].fold].mean.data();
    sums[p].cross.assign(out.folds[0].cross.size(), 0.0);
    sums[p].mean.assign(size, 0.0);
    double* cross = sums[p].cross.data();
    std::vector<double> d(size);
    for (int64_t k = parts[p].begin; k < parts[p].end; ++k) {
      const int64_t i = rows[k];
      const double w = weight(i);
      for (size_t j = 0; j < size; ++j) {
        d[j] = value(i, j) - mean[j];
      }
      for (size_t a = 0; a < size; ++a) {
        const double wd = w * d[a];
        sums[p].mean[a] += wd;
        if (pairs) {
          double* row = cross + a * size;
          for (size_t b = a; b < size; ++b) {
            row[b] += wd * d[b];
          }
        } else {
          cross[a] += wd * d[a];
          cross[size + a] += wd * d[num_models];
        }
      }
    }
  }
  std::vector<std::vector<double>> residual(num_folds, std::vector<double>(size, 0.0));
  for (int p = 0; p < num_parts; ++p) {
    std::vector<double>& cross = out.folds[parts[p].fold].cross;
    for (size_t k = 0; k < cross.size(); ++k) {
      cross[k] += sums[p].cross[k];
    }
    for (size_t j = 0; j < size; ++j) {
      residual[parts[p].fold][j] += sums[p].mean[j];
    }
  }
  for (size_t f = 0; f < num_folds; ++f) {
    Moments& fold = out.folds[f];
    // the means are rounded, so take the moments about the true ones
    fold.ForEachPair([&](size_t a, size_t b) {
      const double cross = pooled_pearson::CenteredSum(fold.weight, residual[f][a], residual[f][b], fold.At(a, b));
      fold.At(a, b) = a == b ? std::max(0.0, cross) : cross;
    });
    for (size_t j = 0; j < size; ++j) {
      fold.mean[j] += residual[f][j] / fold.weight;
    }
  }
  return out;
}

/*!
 * \brief Nonnegative least squares from normal equations by the active-set method of Lawson and Hanson: exact also for
 * candidates that nearly cancel each other, where coordinate descent stalls. A column that is numerically a combination
 * of the chosen ones is left out.
 */
inline std::vector<double> SolveNonNegative(const std::vector<double>& gram, const std::vector<double>& target) {
  constexpr double kTolerance = 1e-13;
  const size_t n = target.size();
  std::vector<double> u(n, 0.0), solution, factor;
  std::vector<size_t> chosen;
  std::vector<uint8_t> dependent(n, 0);
  // Cholesky solve on the chosen columns; false if the last one depends on the others
  const auto solve = [&]() {
    const size_t k = chosen.size();
    factor.assign(k * k, 0.0);
    solution.resize(k);
    for (size_t a = 0; a < k; ++a) {
      double rest = target[chosen[a]];
      for (size_t b = 0; b <= a; ++b) {
        double v = gram[chosen[a] * n + chosen[b]];
        for (size_t c = 0; c < b; ++c) {
          v -= factor[a * k + c] * factor[b * k + c];
        }
        if (b < a) {
          factor[a * k + b] = v / factor[b * k + b];
          rest -= factor[a * k + b] * solution[b];
        } else if (v > kTolerance) {
          factor[a * k + a] = std::sqrt(v);
        } else {
          return false;
        }
      }
      solution[a] = rest / factor[a * k + a];
    }
    for (size_t a = k; a-- > 0;) {
      for (size_t b = a + 1; b < k; ++b) {
        solution[a] -= factor[b * k + a] * solution[b];
      }
      solution[a] /= factor[a * k + a];
    }
    return true;
  };
  for (size_t step = 0; step < 10 * n + 10; ++step) {
    // the column with the steepest descent
    size_t best = n;
    double steepest = kTolerance;
    for (size_t j = 0; j < n; ++j) {
      if (u[j] == 0.0 && dependent[j] == 0) {
        double gradient = target[j];
        for (const size_t a : chosen) {
          gradient -= gram[j * n + a] * u[a];
        }
        if (gradient > steepest + (best == n ? 0.0 : kTolerance)) {
          steepest = gradient;
          best = j;
        }
      }
    }
    if (best == n) {
      break;
    }
    chosen.push_back(best);
    if (!solve() || !(solution.back() > 0.0)) {
      chosen.pop_back();
      dependent[best] = 1;
      continue;
    }
    std::fill(dependent.begin(), dependent.end(), 0);
    // walk towards the solution, dropping the columns that reach zero on the way
    while (*std::min_element(solution.begin(), solution.end()) <= 0.0) {
      double fraction = 2.0;  // above every candidate, because a step of exactly 1 also drops its column
      size_t first = 0;
      for (size_t a = 0; a < chosen.size(); ++a) {
        if (solution[a] <= 0.0) {
          const double f = u[chosen[a]] / (u[chosen[a]] - solution[a]);
          if (f < fraction) {
            fraction = f;
            first = a;
          }
        }
      }
      for (size_t a = 0; a < chosen.size(); ++a) {
        u[chosen[a]] = std::max(0.0, u[chosen[a]] + fraction * (solution[a] - u[chosen[a]]));
      }
      u[chosen[first]] = 0.0;
      chosen.erase(std::remove_if(chosen.begin(), chosen.end(), [&](size_t j) { return u[j] == 0.0; }), chosen.end());
      if (chosen.empty() || !solve()) {
        return u;
      }
    }
    for (size_t a = 0; a < chosen.size(); ++a) {
      u[chosen[a]] = solution[a];
    }
  }
  return u;
}

/*! \brief Root mean square of the largest of the weighted columns. */
inline double LargestTerm(const Moments& rows, const std::vector<double>& weights) {
  double largest = 0.0;
  for (size_t j = 0; j < weights.size(); ++j) {
    if (weights[j] != 0.0) {
      const double square = rows.mean[j] * rows.mean[j] + rows.At(j, j) / rows.weight;
      largest = std::max(largest, std::fabs(weights[j]) * std::sqrt(square));
    }
  }
  return largest;
}

/*! \brief One set of rows seen as standardized columns: the correlation matrix and the correlations with the label. */
class Standardized {
 public:
  explicit Standardized(const Moments& moments) : moments_(moments), num_models_(moments.mean.size() - 1) {
    const double label = moments.At(num_models_, num_models_);
    correlation_.assign(num_models_, std::numeric_limits<double>::quiet_NaN());
    if (!(moments.weight > 0.0) || !(label > 0.0)) {
      return;
    }
    for (size_t j = 0; j < num_models_; ++j) {
      if (moments.At(j, j) > 0.0) {
        used_.push_back(j);
        correlation_[j] = pooled_pearson::Correlation(moments.At(j, j), label, moments.At(j, num_models_));
      }
    }
    std::stable_sort(used_.begin(), used_.end(),
                     [this](size_t a, size_t b) { return correlation_[a] > correlation_[b]; });
    // Equal up to rounding is a tie, so that the units of a candidate do not decide it.
    for (auto begin = used_.begin(); begin != used_.end();) {
      const double highest = correlation_[*begin];
      const auto end = std::find_if(begin, used_.end(),
                                    [&](size_t j) { return !(correlation_[j] >= highest - kTolerance); });
      std::sort(begin, end);
      begin = end;
    }
  }

  /*! \brief False when the label or every candidate is constant. */
  bool Usable() const { return !used_.empty(); }
  /*! \brief Whether any candidate correlates positively with the label, beyond rounding. */
  bool Correlated() const { return correlation_[used_[0]] > kTolerance; }
  const std::vector<double>& correlation() const { return correlation_; }

  /*! \brief Equal weights for the k candidates with the highest correlation; ties go to the lower index. */
  std::vector<double> TopK(size_t k) const {
    std::vector<double> u(num_models_, 0.0);
    k = std::min(k, used_.size());
    for (size_t t = 0; t < k; ++t) {
      u[used_[t]] = 1.0 / static_cast<double>(k);
    }
    return u;
  }

  /*!
   * \brief The nonnegative weights with the highest correlation, summing to 1. Least squares with a free scale has the
   * same direction as long as any candidate correlates positively; otherwise this is the best single candidate.
   */
  std::vector<double> Blend() const {
    if (!Correlated()) {
      return TopK(1);
    }
    const size_t n = used_.size();
    std::vector<double> gram(n * n), target(n), solution;
    for (size_t a = 0; a < n; ++a) {
      target[a] = correlation_[used_[a]];
      for (size_t b = 0; b < n; ++b) {
        gram[a * n + b] = Between(used_[a], used_[b]);
      }
    }
    solution = SolveNonNegative(gram, target);
    const double total = std::accumulate(solution.begin(), solution.end(), 0.0);
    if (!(total > 0.0)) {
      return TopK(1);
    }
    std::vector<double> u(num_models_, 0.0);
    for (size_t a = 0; a < n; ++a) {
      u[used_[a]] = solution[a] / total;
    }
    // Candidates that cancel each other to rounding noise have no usable blend.
    return Variance(u) > kTolerance ? u : TopK(1);
  }

  struct Fit {
    double correlation = std::numeric_limits<double>::quiet_NaN();  // NaN: the combination is constant
    std::vector<double> weights;                                    // for the columns of the moments
    double intercept = 0.0;
    double magnitude = 0.0;  // of the largest term of the prediction, which its rounding error is proportional to
  };

  /*!
   * \brief Turns weights of standardized columns into weights of the columns themselves, on the label's scale. Without
   * an intercept the least-squares line goes through zero, which offset (raw zero of each column is at -offset) locates.
   */
  Fit Calibrate(const std::vector<double>& u, bool fit_intercept, const std::vector<double>& offset) const {
    const double label = moments_.At(num_models_, num_models_);
    const double variance = Variance(u);
    double with_label = 0.0;
    for (const size_t a : used_) {
      with_label += u[a] * correlation_[a];
    }
    Fit fit;
    if (!(variance > kTolerance)) {
      return fit;
    }
    fit.correlation = with_label / std::sqrt(variance);
    fit.correlation = std::max(-1.0, std::min(1.0, fit.correlation));
    fit.weights.assign(num_models_, 0.0);
    double mean = 0.0;
    for (const size_t j : used_) {
      fit.weights[j] = u[j] * std::sqrt(label / moments_.At(j, j));
      mean += fit.weights[j] * (moments_.mean[j] + (fit_intercept ? 0.0 : offset[j]));
    }
    // moments of the prediction in the label's units, before the final slope
    double cross = with_label, square = variance, noise = 0.0;
    if (!fit_intercept) {
      const double w = moments_.weight / label;
      const double from_means = w * mean * (moments_.mean[num_models_] + offset[num_models_]);
      noise = kTolerance * (std::fabs(cross) + std::fabs(from_means));
      cross += from_means;
      square += w * mean * mean;
    }
    // A slope that is not positive would turn the order of the predictions around. Match the label's variance then.
    const double slope = cross > (fit_intercept ? kTolerance * square : noise) ? cross / square : 1.0 / std::sqrt(variance);
    for (double& w : fit.weights) {
      w *= slope;
    }
    fit.intercept = fit_intercept ? moments_.mean[num_models_] - slope * mean : 0.0;
    fit.magnitude = std::max(std::fabs(moments_.mean[num_models_]), LargestTerm(moments_, fit.weights));
    return fit;
  }

 private:
  static constexpr double kTolerance = 1e-12;

  /*! \brief Variance of a combination of the standardized columns whose weights sum to 1. */
  double Variance(const std::vector<double>& u) const {
    double variance = 0.0;
    for (const size_t a : used_) {
      if (u[a] != 0.0) {
        for (const size_t b : used_) {
          if (u[b] != 0.0) {
            variance += u[a] * u[b] * Between(a, b);
          }
        }
      }
    }
    return variance;
  }

  double Between(size_t a, size_t b) const {
    return a == b ? 1.0 : pooled_pearson::Correlation(moments_.At(a, a), moments_.At(b, b),
                                                         moments_.At(std::min(a, b), std::max(a, b)));
  }

  const Moments& moments_;
  const size_t num_models_;
  std::vector<size_t> used_;  // candidates that are not constant, best first
  std::vector<double> correlation_;
};

/*!
 * \brief Moments of (prediction, label) on a set of rows, for a prediction that is linear in the columns. offset is what
 * the prediction gains from the shifts of the columns. magnitude is raised to the largest term of the prediction, which
 * its rounding error is proportional to.
 */
inline Moments PredictionMoments(const Moments& rows, const Standardized::Fit& fit, double offset,
                                 double* magnitude) {
  const size_t num_models = fit.weights.size();
  Moments out(2, true);
  out.weight = rows.weight;
  out.mean[0] = fit.intercept + offset;
  out.mean[1] = rows.mean[num_models];
  *magnitude = std::max({*magnitude, fit.magnitude, std::fabs(out.mean[0]), LargestTerm(rows, fit.weights)});
  double variance = 0.0, cross = 0.0, terms = 0.0;
  for (size_t a = 0; a < num_models; ++a) {
    if (fit.weights[a] != 0.0) {
      out.mean[0] += fit.weights[a] * rows.mean[a];
      cross += fit.weights[a] * rows.At(a, num_models);
      for (size_t b = 0; b < num_models; ++b) {
        if (fit.weights[b] != 0.0) {
          const double term = fit.weights[a] * fit.weights[b] * rows.At(std::min(a, b), std::max(a, b));
          variance += term;
          terms += std::fabs(term);
        }
      }
    }
  }
  if (variance > 1e-12 * terms) {  // otherwise the columns cancel each other and only rounding is left
    out.At(0, 0) = variance;
    out.At(0, 1) = cross;
  }
  out.At(1, 1) = rows.At(num_models, num_models);
  return out;
}

struct Selection {
  std::vector<double> weights;
  double intercept = 0.0;
  double shrinkage = 0.0;
  double correlation = 0.0;
  double heldout_correlation = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> model_correlations;
};

inline Selection SelectFromFoldMoments(const FoldMoments& rows, size_t num_models, Method method, int top_k,
                                       std::vector<double> shrinkages, bool fit_intercept) {
  const char* kName = "FLC_EnsembleSelectPearson";
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  const bool pairs = method == Method::kBlend || (method == Method::kTopK && top_k > 1);
  const size_t num_folds = rows.folds.size();
  if (shrinkages.size() > 1 && num_folds < 2) {
    Log::Fatal("%s: choosing among several shrinkages needs fold_ids with at least two folds that have weight", kName);
  }

  // weights of the standardized candidates, for every shrinkage
  const auto candidates = [&](const Standardized& data) {
    std::vector<std::vector<double>> out;
    if (method == Method::kBest) {
      out.push_back(data.TopK(1));
    } else if (method == Method::kTopK) {
      out.push_back(data.TopK(static_cast<size_t>(top_k)));
    } else {
      const std::vector<double> best = data.Blend(), equal = data.Correlated() ? data.TopK(num_models) : best;
      for (const double s : shrinkages) {
        out.push_back(best);
        for (size_t j = 0; j < num_models; ++j) {
          out.back()[j] = (1.0 - s) * best[j] + s * equal[j];
        }
      }
    }
    return out;
  };

  std::vector<double> offset(num_models + 1);  // what the shifts are in units of the scaled columns
  for (size_t j = 0; j <= num_models; ++j) {
    offset[j] = rows.shift[j] * rows.scale[j];
  }

  std::vector<const Moments*> all;
  for (const Moments& fold : rows.folds) {
    all.push_back(&fold);
  }
  const Moments total = Merge(all, num_models + 1, pairs);
  if (!(total.At(num_models, num_models) > 0.0)) {
    Log::Fatal("%s: the Pearson correlation is undefined because the label is constant", kName);
  }
  const Standardized data(total);
  if (!data.Usable()) {
    Log::Fatal("%s: the Pearson correlation is undefined because every candidate is constant", kName);
  }
  std::vector<Standardized::Fit> fits;
  bool any_defined = false;
  for (const auto& u : candidates(data)) {
    fits.push_back(data.Calibrate(u, fit_intercept, offset));
    any_defined = any_defined || !std::isnan(fits.back().correlation);
  }
  if (!any_defined) {
    Log::Fatal("%s: the selected candidates cancel each other to a constant, up to rounding", kName);
  }

  Selection result;
  size_t chosen = 0;
  if (num_folds >= 2) {
    std::vector<std::vector<Moments>> heldout(shrinkages.size());
    std::vector<uint8_t> defined(shrinkages.size(), 1);
    std::vector<double> magnitude(shrinkages.size(), 0.0);
    size_t skipped = 0;
    for (size_t f = 0; f < num_folds; ++f) {
      std::vector<const Moments*> others;
      for (size_t g = 0; g < num_folds; ++g) {
        if (g != f) {
          others.push_back(&rows.folds[g]);
        }
      }
      const Moments training = Merge(others, num_models + 1, pairs);
      const Standardized fold_data(training);
      if (!fold_data.Usable()) {
        ++skipped;
        continue;
      }
      const auto weights = candidates(fold_data);
      for (size_t s = 0; s < weights.size(); ++s) {
        const Standardized::Fit fit = fold_data.Calibrate(weights[s], fit_intercept, offset);
        if (std::isnan(fit.correlation)) {
          defined[s] = 0;
        } else {
          heldout[s].push_back(PredictionMoments(
              rows.folds[f], fit,
              fit_intercept ? 0.0 : std::inner_product(fit.weights.begin(), fit.weights.end(), offset.begin(), 0.0),
              &magnitude[s]));
        }
      }
    }
    if (skipped > 0) {
      Log::Warning("%s: %d of %d folds are left out of the held-out correlation because the label or every candidate is "
                   "constant on their training side", kName, static_cast<int>(skipped), static_cast<int>(num_folds));
    }
    double best = kNaN;
    for (size_t s = 0; s < shrinkages.size(); ++s) {
      std::vector<const Moments*> parts;
      for (const Moments& part : heldout[s]) {
        parts.push_back(&part);
      }
      const Moments pooled = Merge(parts, 2, true);
      const double noise = 1e-13 * magnitude[s];
      if (std::isnan(fits[s].correlation) || defined[s] == 0 ||
          !(pooled.At(0, 0) > noise * noise * pooled.weight) || !(pooled.At(1, 1) > 0.0)) {
        continue;
      }
      const double r = pooled_pearson::Correlation(pooled.At(0, 0), pooled.At(1, 1), pooled.At(0, 1));
      // equal up to rounding is a tie, which goes to the stronger shrinkage
      if (std::isnan(best) || r > best + 1e-12 || (r >= best - 1e-12 && shrinkages[s] > shrinkages[chosen])) {
        best = r;
        chosen = s;
      }
    }
    if (std::isnan(best) && shrinkages.size() > 1) {
      Log::Fatal("%s: no shrinkage has a defined held-out correlation", kName);
    }
    if (std::isnan(best)) {
      Log::Warning("%s: the held-out correlation is undefined because the held-out predictions or labels are constant",
                   kName);
    }
    result.heldout_correlation = best;
  }

  const Standardized::Fit& fit = fits[chosen];
  if (!(fit.correlation > 0.0)) {
    Log::Warning("%s: no selected combination correlates positively with the label (%g)", kName, fit.correlation);
  }
  result.shrinkage = shrinkages[chosen];
  result.correlation = fit.correlation;
  result.model_correlations = data.correlation();
  // back to raw columns; the scales are powers of two
  result.weights = fit.weights;
  result.intercept = fit_intercept ? rows.shift[num_models] + fit.intercept / rows.scale[num_models] : 0.0;
  for (size_t j = 0; j < num_models; ++j) {
    double& w = result.weights[j];
    if (w != 0.0) {
      w = std::ldexp(w, std::ilogb(rows.scale[j]) - std::ilogb(rows.scale[num_models]));
      result.intercept -= fit_intercept ? w * rows.shift[j] : 0.0;
      if (w == 0.0 || !std::isfinite(w) || !std::isfinite(result.intercept)) {
        Log::Fatal("%s: the weight for the raw values of candidate %d is outside the range of a double", kName,
                   static_cast<int>(j));
      }
    }
  }
  // The scaled label spans about [-1, 1], so what the raw terms round off is compared with its standard deviation.
  const double label_deviation = std::sqrt(total.At(num_models, num_models) / total.weight) / rows.scale[num_models];
  if (std::fabs(result.intercept) * std::numeric_limits<double>::epsilon() > 1e-3 * label_deviation) {
    Log::Warning("%s: the raw predictions have an offset so large that oof * weights + intercept (%g) loses most of its "
                 "precision; subtract the offset from the predictions first", kName, result.intercept);
  }
  return result;
}

inline Selection Select(const double* X, const double* y, const double* sample_weight, const uint8_t* fold_ids,
                        int64_t n_rows, int n_models, Method method, int top_k, std::vector<double> shrinkages,
                        bool fit_intercept, int num_threads) {
  const char* kName = "FLC_EnsembleSelectPearson";
  if (n_rows <= 0 || n_models <= 0) {
    Log::Fatal("%s: n_rows (%" PRId64 ") and n_models (%d) must be > 0", kName, n_rows, n_models);
  }
  if (method == Method::kTopK && top_k < 1) {
    Log::Fatal("%s: top_k must be positive, got %d", kName, top_k);
  }
  if (method != Method::kBlend && !shrinkages.empty()) {
    Log::Fatal("%s: shrinkage applies to the blend only", kName);
  }
  if (shrinkages.empty()) {
    shrinkages.push_back(0.0);
  }
  for (const double s : shrinkages) {
    if (!(s >= 0.0 && s <= 1.0)) {
      Log::Fatal("%s: shrinkage must lie in [0, 1], got %g", kName, s);
    }
  }
  const size_t num_models = static_cast<size_t>(n_models);
  const int threads = detail::EffectiveSelectorThreads(num_threads);
  detail::ValidateSelectorInputs(X, y, sample_weight, n_rows, num_models, threads, kName);

  const bool pairs = method == Method::kBlend || (method == Method::kTopK && top_k > 1);
  const FoldMoments rows =
      ComputeFoldMoments(X, y, sample_weight, fold_ids, n_rows, num_models, pairs, threads);
  return SelectFromFoldMoments(rows, num_models, method, top_k, std::move(shrinkages), fit_intercept);
}

}  // namespace pearson_selector
}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_ENSEMBLE_PEARSON_SELECTOR_HPP_
