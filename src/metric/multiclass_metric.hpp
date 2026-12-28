/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_METRIC_MULTICLASS_METRIC_HPP_
#define FALCATA_SRC_METRIC_MULTICLASS_METRIC_HPP_

#include <Falcata/metric.h>
#include <Falcata/utils/label_mask.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/threading.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "../objective/label_mask_stats.hpp"

namespace Falcata {
/*!
* \brief Fail when a label cannot index the num_class scores of a row. Multiclass metrics index the
*        per-row scores (and AUC-mu its per-class tables) by the label, and a validation set's labels
*        are not checked by the objective.
*/
inline void CheckMulticlassMetricLabels(const std::string& metric_name, const label_t* label,
                                        data_size_t num_data, int num_class) {
  for (data_size_t i = 0; i < num_data; ++i) {
    const double value = static_cast<double>(label[i]);
    if (!(value >= 0.0 && value < static_cast<double>(num_class))) {
      Log::Fatal("Metric %s: label must be in [0, %d), but found %g at row %d",
                 metric_name.c_str(), num_class, value, i);
    }
  }
}

/*!
* \brief Metric for multiclass task.
* Use static class "PointWiseLossCalculator" to calculate loss point-wise
*/
template<typename PointWiseLossCalculator>
class MulticlassMetric: public Metric {
 public:
  explicit MulticlassMetric(const Config& config) :config_(config) {
    num_class_ = config.num_class;
  }

  virtual ~MulticlassMetric() {
  }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    name_.emplace_back(PointWiseLossCalculator::Name(config_));
    metadata.CheckNoNaNLabels("metric", name_.back().c_str());
    num_data_ = num_data;
    // get label
    label_ = metadata.label();
    CheckMulticlassMetricLabels(name_.back(), label_, num_data_, num_class_);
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
  }

  const std::vector<std::string>& GetName() const override {
    return name_;
  }

  double factor_to_bigger_better() const override {
    return -1.0f;
  }

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override {
    if (num_data_ <= 0) {
      return std::vector<double>(1, 0.0 / sum_weights_);
    }
    int num_tree_per_iteration = num_class_;
    int num_pred_per_row = num_class_;
    if (objective != nullptr) {
      num_tree_per_iteration = objective->NumModelPerIteration();
      num_pred_per_row = objective->NumPredictOneRow();
    }
    double sum_loss = 0.0;
    if (objective != nullptr) {
      if (weights_ == nullptr) {
        sum_loss = EvalGenericImpl<true, false>(score, objective, num_tree_per_iteration, num_pred_per_row);
      } else {
        sum_loss = EvalGenericImpl<true, true>(score, objective, num_tree_per_iteration, num_pred_per_row);
      }
    } else {
      if (weights_ == nullptr) {
        sum_loss = EvalGenericImpl<false, false>(score, nullptr, num_tree_per_iteration, num_pred_per_row);
      } else {
        sum_loss = EvalGenericImpl<false, true>(score, nullptr, num_tree_per_iteration, num_pred_per_row);
      }
    }
    double loss = sum_loss / sum_weights_;
    return std::vector<double>(1, loss);
  }

 protected:
  static constexpr data_size_t kMaxMetricTileRows = 64;
  static constexpr int kMaxMetricTiledClasses = 4096;
  static constexpr int kMinThreadsForMetricTiles = 8;

  static inline data_size_t SelectMetricTileRows(int num_cols) {
    if (num_cols <= 0 || num_cols > kMaxMetricTiledClasses) {
      return 1;
    } else if (num_cols <= 56) {
      return 64;
    } else if (num_cols <= 112) {
      return 32;
    } else if (num_cols <= 224) {
      return 16;
    } else {
      return 8;
    }
  }

  static inline void StaticThreadRange(data_size_t num_data, int num_threads, int tid,
                                       data_size_t* out_start, data_size_t* out_end) {
    const data_size_t q = num_data / num_threads;
    const data_size_t r = num_data % num_threads;
    const data_size_t start = (tid < r) ? tid * (q + 1) : r * (q + 1) + (tid - r) * q;
    *out_start = start;
    *out_end = start + ((tid < r) ? (q + 1) : q);
  }

  template <bool HAS_OBJECTIVE, bool USE_WEIGHTS>
  double EvalGenericImpl(const double* score, const ObjectiveFunction* objective,
                         int num_tree_per_iteration, int num_pred_per_row) const {
    const int num_threads = std::max(1, OMP_NUM_THREADS());
    const data_size_t tile_rows = SelectMetricTileRows(num_tree_per_iteration);
    const size_t stride = static_cast<size_t>(num_data_);
    const size_t num_cols = num_tree_per_iteration > 0 ? static_cast<size_t>(num_tree_per_iteration) : 0;
    const size_t rec_size = HAS_OBJECTIVE
        ? (num_pred_per_row > 0 ? static_cast<size_t>(num_pred_per_row) : 0)
        : num_cols;
    // Row tiles only pay off when many threads compete for memory bandwidth (OVA logloss at
    // 23 threads: ~5% faster); with 1-4 threads they cost 13-26% (K=100/300, 100k rows).
    const bool use_tiles = num_threads >= kMinThreadsForMetricTiles;
    std::vector<double> thread_sums(static_cast<size_t>(num_threads), 0.0);

    #pragma omp parallel for num_threads(num_threads) schedule(static, 1)
    for (int tid = 0; tid < num_threads; ++tid) {
      data_size_t start = 0;
      data_size_t end = 0;
      StaticThreadRange(num_data_, num_threads, tid, &start, &end);
      if (start >= end) {
        continue;
      }
      std::vector<double> rec(rec_size);
      double thread_loss = 0.0;
      if (!use_tiles) {
        // Few threads: gather each row straight from the class-major scores, as master did. The
        // per-row ConvertOutput + LossOnPoint dominates here, and a separate transpose pass
        // cannot overlap with it. Same rows in the same order, so the sum is unchanged.
        std::vector<double> raw(num_cols);
        double* row_raw = HAS_OBJECTIVE ? raw.data() : rec.data();
        for (data_size_t i = start; i < end; ++i) {
          for (size_t k = 0; k < num_cols; ++k) {
            row_raw[k] = score[k * stride + static_cast<size_t>(i)];
          }
          if constexpr (HAS_OBJECTIVE) {
            objective->ConvertOutput(row_raw, rec.data());
          }
          const double pt_loss = PointWiseLossCalculator::LossOnPoint(label_[i], &rec, config_);
          if constexpr (USE_WEIGHTS) {
            thread_loss += pt_loss * weights_[i];
          } else {
            thread_loss += pt_loss;
          }
        }
        thread_sums[static_cast<size_t>(tid)] = thread_loss;
        continue;
      }
      const data_size_t max_b = std::min(tile_rows, end - start);
      std::vector<double> tile_raw(static_cast<size_t>(max_b) * num_cols);
      for (data_size_t i0 = start; i0 < end; ) {
        const data_size_t b = std::min(tile_rows, end - i0);
        for (int k = 0; k < num_tree_per_iteration; ++k) {
          const double* score_k = score + static_cast<size_t>(k) * stride + static_cast<size_t>(i0);
          for (data_size_t j = 0; j < b; ++j) {
            tile_raw[static_cast<size_t>(j) * num_cols + static_cast<size_t>(k)] = score_k[j];
          }
        }
        for (data_size_t j = 0; j < b; ++j) {
          const double* row_raw = tile_raw.data() + static_cast<size_t>(j) * num_cols;
          if constexpr (HAS_OBJECTIVE) {
            objective->ConvertOutput(row_raw, rec.data());
          } else {
            if (num_cols > 0) {
              std::memcpy(rec.data(), row_raw, num_cols * sizeof(double));
            }
          }
          const double pt_loss = PointWiseLossCalculator::LossOnPoint(label_[i0 + j], &rec, config_);
          if constexpr (USE_WEIGHTS) {
            thread_loss += pt_loss * weights_[i0 + j];
          } else {
            thread_loss += pt_loss;
          }
        }
        i0 += b;
      }
      thread_sums[static_cast<size_t>(tid)] = thread_loss;
    }

    double sum_loss = 0.0;
    for (int tid = 0; tid < num_threads; ++tid) {
      sum_loss += thread_sums[static_cast<size_t>(tid)];
    }
    return sum_loss;
  }

  /*! \brief Number of data */
  data_size_t num_data_;
  /*! \brief Pointer of label */
  const label_t* label_;
  /*! \brief Pointer of weighs */
  const label_t* weights_;
  /*! \brief Sum weights */
  double sum_weights_;
  /*! \brief Name of this test set */
  std::vector<std::string> name_;
  int num_class_;
  /*! \brief config parameters*/
  Config config_;
};

/*! \brief top-k error for multiclass task; if k=1 (default) this is the usual multi-error */
class MultiErrorMetric: public MulticlassMetric<MultiErrorMetric> {
 public:
  explicit MultiErrorMetric(const Config& config) :MulticlassMetric<MultiErrorMetric>(config) {}

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override {
    if (num_data_ <= 0) {
      return std::vector<double>(1, 0.0 / sum_weights_);
    }
    if (objective != nullptr &&
        objective->DescribeOutputTransform().kind == ObjectiveFunction::OutputTransformKind::kSoftmax &&
        objective->NumModelPerIteration() == num_class_ &&
        objective->NumPredictOneRow() == num_class_ &&
        num_class_ > 0 &&
        num_class_ <= kMaxMetricTiledClasses) {
      const double sum_loss = (weights_ == nullptr)
          ? EvalSoftmaxTiled<false>(score)
          : EvalSoftmaxTiled<true>(score);
      return std::vector<double>(1, sum_loss / sum_weights_);
    }
    return MulticlassMetric<MultiErrorMetric>::Eval(score, objective);
  }

  inline static double LossOnPoint(label_t label, std::vector<double>* score, const Config& config) {
    size_t k = static_cast<size_t>(label);
    auto& ref_score = *score;
    int num_larger = 0;
    for (size_t i = 0; i < score->size(); ++i) {
      if (ref_score[i] >= ref_score[k]) ++num_larger;
      if (num_larger > config.multi_error_top_k) return 1.0f;
    }
    return 0.0f;
  }

  inline static const std::string Name(const Config& config) {
    if (config.multi_error_top_k == 1) {
      return "multi_error";
    } else {
      return "multi_error@" + std::to_string(config.multi_error_top_k);
    }
  }

 private:
  template <bool USE_WEIGHTS>
  double EvalSoftmaxTiled(const double* score) const {
    const int num_threads = std::max(1, OMP_NUM_THREADS());
    const data_size_t tile_rows = (num_class_ <= 512) ? 64 : ((num_class_ <= 2048) ? 32 : 16);
    const size_t stride = static_cast<size_t>(num_data_);
    const int top_k = config_.multi_error_top_k;
    std::vector<double> thread_sums(static_cast<size_t>(num_threads), 0.0);

    #pragma omp parallel for num_threads(num_threads) schedule(static, 1)
    for (int tid = 0; tid < num_threads; ++tid) {
      data_size_t start = 0;
      data_size_t end = 0;
      StaticThreadRange(num_data_, num_threads, tid, &start, &end);
      if (start >= end) {
        continue;
      }
      double s_true[kMaxMetricTileRows];
      double s_lo[kMaxMetricTileRows];
      double s_hi[kMaxMetricTileRows];
      double max_val[kMaxMetricTileRows];
      int num_larger[kMaxMetricTileRows];
      int near_tie[kMaxMetricTileRows];
      int has_nan[kMaxMetricTileRows];
      std::vector<double> exact_rec;
      double thread_loss = 0.0;

      for (data_size_t i0 = start; i0 < end; ) {
        const data_size_t b = std::min(tile_rows, end - i0);
        for (data_size_t j = 0; j < b; ++j) {
          const size_t lbl = static_cast<size_t>(label_[i0 + j]);
          const double st = score[lbl * stride + static_cast<size_t>(i0 + j)];
          const double margin = std::max(1e-11, std::fabs(st) * 1e-11);
          s_true[j] = st;
          s_lo[j] = st - margin;
          s_hi[j] = st + margin;
          num_larger[j] = 0;
          near_tie[j] = 0;
          has_nan[j] = (st == st) ? 0 : 1;
        }
        {
          const double* score_0 = score + static_cast<size_t>(i0);
          for (data_size_t j = 0; j < b; ++j) {
            const double s = score_0[j];
            const double st = s_true[j];
            max_val[j] = s;
            num_larger[j] += static_cast<int>(s >= st);
            near_tie[j] |= static_cast<int>(s != st) & static_cast<int>(s >= s_lo[j]) & static_cast<int>(s <= s_hi[j]);
            has_nan[j] |= static_cast<int>(!(s == s));
          }
        }
        for (int k = 1; k < num_class_; ++k) {
          const double* score_k = score + static_cast<size_t>(k) * stride + static_cast<size_t>(i0);
          for (data_size_t j = 0; j < b; ++j) {
            const double s = score_k[j];
            const double st = s_true[j];
            max_val[j] = std::max(s, max_val[j]);
            num_larger[j] += static_cast<int>(s >= st);
            near_tie[j] |= static_cast<int>(s != st) & static_cast<int>(s >= s_lo[j]) & static_cast<int>(s <= s_hi[j]);
            has_nan[j] |= static_cast<int>(!(s == s));
          }
        }

        // Certified fast path: if finite, no NaNs, no near-ties within +/- 1e-11 * max(1, |s_true|), and
        // s_true - max_val >= -650 (so exp(s_true - max_val) / wsum is strictly normal and strictly ordered
        // vs exp(s - max_val) / wsum for every s outside [s_lo, s_hi] even with ~1-ulp libm exp error),
        // raw score comparison is 100% bit-identical to Common::Softmax + LossOnPoint.
        // Any uncertified row runs exact Common::Softmax + LossOnPoint.
        for (data_size_t j = 0; j < b; ++j) {
          double pt_loss = 0.0;
          const bool certified = (near_tie[j] == 0) && (has_nan[j] == 0) &&
                                 std::isfinite(s_true[j]) && std::isfinite(max_val[j]) &&
                                 ((s_true[j] - max_val[j]) >= -650.0);
          if (certified) {
            pt_loss = (num_larger[j] > top_k) ? 1.0 : 0.0;
          } else {
            if (exact_rec.empty()) {
              exact_rec.resize(static_cast<size_t>(num_class_));
            }
            for (int k = 0; k < num_class_; ++k) {
              exact_rec[static_cast<size_t>(k)] = score[static_cast<size_t>(k) * stride + static_cast<size_t>(i0 + j)];
            }
            Common::Softmax(&exact_rec);
            pt_loss = MultiErrorMetric::LossOnPoint(label_[i0 + j], &exact_rec, config_);
          }
          if constexpr (USE_WEIGHTS) {
            thread_loss += pt_loss * weights_[i0 + j];
          } else {
            thread_loss += pt_loss;
          }
        }
        i0 += b;
      }
      thread_sums[static_cast<size_t>(tid)] = thread_loss;
    }

    double sum_loss = 0.0;
    for (int tid = 0; tid < num_threads; ++tid) {
      sum_loss += thread_sums[static_cast<size_t>(tid)];
    }
    return sum_loss;
  }
};

/*! \brief Logloss for multiclass task */
class MultiSoftmaxLoglossMetric: public MulticlassMetric<MultiSoftmaxLoglossMetric> {
 public:
  explicit MultiSoftmaxLoglossMetric(const Config& config) :MulticlassMetric<MultiSoftmaxLoglossMetric>(config) {}

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override {
    if (num_data_ <= 0) {
      return std::vector<double>(1, 0.0 / sum_weights_);
    }
    if (objective == nullptr) {
      const double sum_loss = (weights_ == nullptr)
          ? EvalDirectImpl<false>(score)
          : EvalDirectImpl<true>(score);
      return std::vector<double>(1, sum_loss / sum_weights_);
    }
    if (objective->DescribeOutputTransform().kind == ObjectiveFunction::OutputTransformKind::kSoftmax &&
        objective->NumModelPerIteration() == num_class_ &&
        objective->NumPredictOneRow() == num_class_ &&
        num_class_ > 0) {
      const double sum_loss = (weights_ == nullptr)
          ? EvalSoftmaxTiled<false>(score)
          : EvalSoftmaxTiled<true>(score);
      return std::vector<double>(1, sum_loss / sum_weights_);
    }
    return MulticlassMetric<MultiSoftmaxLoglossMetric>::Eval(score, objective);
  }

  inline static double LossOnPoint(label_t label, std::vector<double>* score, const Config&) {
    size_t k = static_cast<size_t>(label);
    auto& ref_score = *score;
    if (ref_score[k] > kEpsilon) {
      return static_cast<double>(-std::log(ref_score[k]));
    } else {
      return -std::log(kEpsilon);
    }
  }

  inline static const std::string Name(const Config&) {
    return "multi_logloss";
  }

 private:
  template <bool USE_WEIGHTS>
  double EvalDirectImpl(const double* score) const {
    const int num_threads = std::max(1, OMP_NUM_THREADS());
    const size_t stride = static_cast<size_t>(num_data_);
    const double neg_log_eps = -std::log(kEpsilon);
    std::vector<double> thread_sums(static_cast<size_t>(num_threads), 0.0);

    #pragma omp parallel for num_threads(num_threads) schedule(static, 1)
    for (int tid = 0; tid < num_threads; ++tid) {
      data_size_t start = 0;
      data_size_t end = 0;
      StaticThreadRange(num_data_, num_threads, tid, &start, &end);
      double thread_loss = 0.0;
      for (data_size_t i = start; i < end; ++i) {
        const size_t k = static_cast<size_t>(label_[i]);
        const double prob = score[k * stride + static_cast<size_t>(i)];
        const double pt_loss = (prob > kEpsilon) ? static_cast<double>(-std::log(prob)) : neg_log_eps;
        if constexpr (USE_WEIGHTS) {
          thread_loss += pt_loss * weights_[i];
        } else {
          thread_loss += pt_loss;
        }
      }
      thread_sums[static_cast<size_t>(tid)] = thread_loss;
    }

    double sum_loss = 0.0;
    for (int tid = 0; tid < num_threads; ++tid) {
      sum_loss += thread_sums[static_cast<size_t>(tid)];
    }
    return sum_loss;
  }

  template <bool USE_WEIGHTS>
  double EvalSoftmaxTiled(const double* score) const {
    const int num_threads = std::max(1, OMP_NUM_THREADS());
    const data_size_t tile_rows = (num_class_ <= 512) ? 64 : ((num_class_ <= 2048) ? 32 : 16);
    const size_t stride = static_cast<size_t>(num_data_);
    const double neg_log_eps = -std::log(kEpsilon);
    std::vector<double> thread_sums(static_cast<size_t>(num_threads), 0.0);

    #pragma omp parallel for num_threads(num_threads) schedule(static, 1)
    for (int tid = 0; tid < num_threads; ++tid) {
      data_size_t start = 0;
      data_size_t end = 0;
      StaticThreadRange(num_data_, num_threads, tid, &start, &end);
      if (start >= end) {
        continue;
      }
      double max_val[kMaxMetricTileRows];
      double wsum[kMaxMetricTileRows];
      double thread_loss = 0.0;

      if (num_class_ <= 56) {
        const data_size_t max_b = std::min(tile_rows, end - start);
        std::vector<double> exp_buf(static_cast<size_t>(max_b) * static_cast<size_t>(num_class_));
        double* exp_base = exp_buf.data();
        for (data_size_t i0 = start; i0 < end; ) {
          const data_size_t b = std::min(tile_rows, end - i0);
          const size_t b_sz = static_cast<size_t>(b);

          // Pass 1: stage score tile into L1-resident buffer and compute row-wise max in exact k = 0..K-1 order.
          {
            const double* score_0 = score + static_cast<size_t>(i0);
            for (data_size_t j = 0; j < b; ++j) {
              const double s = score_0[j];
              exp_base[j] = s;
              max_val[j] = s;
            }
          }
          for (int k = 1; k < num_class_; ++k) {
            const double* score_k = score + static_cast<size_t>(k) * stride + static_cast<size_t>(i0);
            double* exp_k = exp_base + static_cast<size_t>(k) * b_sz;
            for (data_size_t j = 0; j < b; ++j) {
              const double s = score_k[j];
              exp_k[j] = s;
              max_val[j] = std::max(s, max_val[j]);
            }
          }

          // Pass 2: branchless exp(s - max_val) in-place and accumulate wsum in exact k = 0..K-1 order.
          for (data_size_t j = 0; j < b; ++j) {
            wsum[j] = 0.0;
          }
          for (int k = 0; k < num_class_; ++k) {
            double* exp_k = exp_base + static_cast<size_t>(k) * b_sz;
            #if defined(_MSC_VER)
            #pragma loop(no_vector)
            #endif
            for (data_size_t j = 0; j < b; ++j) {
              const double e = std::exp(exp_k[j] - max_val[j]);
              exp_k[j] = e;
              wsum[j] += e;
            }
          }

          // Pass 3: single exact division p_label = exp_buf[label] / wsum and logloss accumulation.
          for (data_size_t j = 0; j < b; ++j) {
            const size_t lbl = static_cast<size_t>(label_[i0 + j]);
            const double prob = exp_base[lbl * b_sz + static_cast<size_t>(j)] / wsum[j];
            const double pt_loss = (prob > kEpsilon) ? static_cast<double>(-std::log(prob)) : neg_log_eps;
            if constexpr (USE_WEIGHTS) {
              thread_loss += pt_loss * weights_[i0 + j];
            } else {
              thread_loss += pt_loss;
            }
          }
          i0 += b;
        }
      } else {
        for (data_size_t i0 = start; i0 < end; ) {
          const data_size_t b = std::min(tile_rows, end - i0);

          // Pass 1: row-wise max over contiguous class slices in exact k = 0..K-1 order.
          {
            const double* score_0 = score + static_cast<size_t>(i0);
            for (data_size_t j = 0; j < b; ++j) {
              max_val[j] = score_0[j];
            }
          }
          for (int k = 1; k < num_class_; ++k) {
            const double* score_k = score + static_cast<size_t>(k) * stride + static_cast<size_t>(i0);
            for (data_size_t j = 0; j < b; ++j) {
              max_val[j] = std::max(score_k[j], max_val[j]);
            }
          }

          // Pass 2: branchless exp(s - max_val) and accumulate wsum in exact k = 0..K-1 order.
          for (data_size_t j = 0; j < b; ++j) {
            wsum[j] = 0.0;
          }
          for (int k = 0; k < num_class_; ++k) {
            const double* score_k = score + static_cast<size_t>(k) * stride + static_cast<size_t>(i0);
            #if defined(_MSC_VER)
            #pragma loop(no_vector)
            #endif
            for (data_size_t j = 0; j < b; ++j) {
              wsum[j] += std::exp(score_k[j] - max_val[j]);
            }
          }

          // Pass 3: compute only exp_true / wsum (1 exp + 1 div per row) and accumulate logloss.
          for (data_size_t j = 0; j < b; ++j) {
            const size_t lbl = static_cast<size_t>(label_[i0 + j]);
            const double e_true = std::exp(score[lbl * stride + static_cast<size_t>(i0 + j)] - max_val[j]);
            const double prob = e_true / wsum[j];
            const double pt_loss = (prob > kEpsilon) ? static_cast<double>(-std::log(prob)) : neg_log_eps;
            if constexpr (USE_WEIGHTS) {
              thread_loss += pt_loss * weights_[i0 + j];
            } else {
              thread_loss += pt_loss;
            }
          }
          i0 += b;
        }
      }
      thread_sums[static_cast<size_t>(tid)] = thread_loss;
    }

    double sum_loss = 0.0;
    for (int tid = 0; tid < num_threads; ++tid) {
      sum_loss += thread_sums[static_cast<size_t>(tid)];
    }
    return sum_loss;
  }
};

/*! \brief AUC mu for multiclass task*/
class AucMuMetric : public Metric {
 public:
  explicit AucMuMetric(const Config& config) : config_(config) {
    num_class_ = config.num_class;
    class_weights_ = config.auc_mu_weights_matrix;
    if (class_weights_.empty() && num_class_ > 0) {
      // no auc_mu_weights: equal weights for all pairs of classes (Config leaves this matrix to the metric)
      class_weights_.assign(num_class_, std::vector<double>(num_class_, 1));
      for (int i = 0; i < num_class_; ++i) {
        class_weights_[i][i] = 0;
      }
    }
  }

  virtual ~AucMuMetric() {}

  const std::vector<std::string>& GetName() const override { return name_; }

  double factor_to_bigger_better() const override { return 1.0f; }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    name_.emplace_back("auc_mu");
    metadata.CheckNoNaNLabels("metric", name_.back().c_str());

    num_data_ = num_data;
    label_ = metadata.label();
    CheckMulticlassMetricLabels(name_.back(), label_, num_data_, num_class_);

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

    // sort the data indices by true class
    sorted_data_idx_ = std::vector<data_size_t>(num_data_, 0);
    for (data_size_t i = 0; i < num_data_; ++i) {
      sorted_data_idx_[i] = i;
    }
    Common::ParallelSort(sorted_data_idx_.begin(), sorted_data_idx_.end(),
      [this](data_size_t a, data_size_t b) { return label_[a] < label_[b]; });

    // get size of each class
    class_sizes_ = std::vector<data_size_t>(num_class_, 0);
    for (data_size_t i = 0; i < num_data_; ++i) {
      data_size_t curr_label = static_cast<data_size_t>(label_[i]);
      ++class_sizes_[curr_label];
    }

    // get total weight of data in each class
    class_data_weights_ = std::vector<double>(num_class_, 0);
    if (weights_ != nullptr) {
      for (data_size_t i = 0; i < num_data_; ++i) {
        data_size_t curr_label = static_cast<data_size_t>(label_[i]);
        class_data_weights_[curr_label] += weights_[i];
      }
    }
  }

  std::vector<double> Eval(const double* score, const ObjectiveFunction*) const override {
    // the notation follows that used in the paper introducing the auc-mu metric:
    // https://proceedings.mlr.press/v97/kleiman19a.html

    auto S = std::vector<std::vector<double>>(num_class_, std::vector<double>(num_class_, 0));
    int i_start = 0;
    for (int i = 0; i < num_class_; ++i) {
      int j_start = i_start + class_sizes_[i];
      for (int j = i + 1; j < num_class_; ++j) {
        std::vector<double> curr_v;
        for (int k = 0; k < num_class_; ++k) {
          curr_v.emplace_back(class_weights_[i][k] - class_weights_[j][k]);
        }
        double t1 = curr_v[i] - curr_v[j];
        // extract the data indices belonging to class i or j
        std::vector<data_size_t> class_i_j_indices;
        class_i_j_indices.assign(sorted_data_idx_.begin() + i_start, sorted_data_idx_.begin() + i_start + class_sizes_[i]);
        class_i_j_indices.insert(class_i_j_indices.end(),
          sorted_data_idx_.begin() + j_start, sorted_data_idx_.begin() + j_start + class_sizes_[j]);
        // sort according to distance from separating hyperplane
        std::vector<std::pair<data_size_t, double>> dist;
        for (data_size_t k = 0; static_cast<size_t>(k) < class_i_j_indices.size(); ++k) {
          data_size_t a = class_i_j_indices[k];
          double v_a = 0;
          for (int m = 0; m < num_class_; ++m) {
            v_a += curr_v[m] * score[num_data_ * m + a];
          }
          dist.push_back(std::pair<data_size_t, double>(a, t1 * v_a));
        }
        Common::ParallelSort(dist.begin(), dist.end(),
          [this](std::pair<data_size_t, double> a, std::pair<data_size_t, double> b) {
          // if scores are equal, put j class first
          if (std::fabs(a.second - b.second) < kEpsilon) {
            return label_[a.first] > label_[b.first];
          } else if (a.second < b.second) {
            return true;
          } else {
            return false;
          }
        });
        // calculate AUC
        double num_j = 0;
        double last_j_dist = 0;
        double num_current_j = 0;
        if (weights_ == nullptr) {
          for (size_t k = 0; k < dist.size(); ++k) {
            data_size_t a = dist[k].first;
            double curr_dist = dist[k].second;
            if (label_[a] == i) {
              if (std::fabs(curr_dist - last_j_dist) < kEpsilon) {
                S[i][j] += num_j - 0.5 * num_current_j;  // members of class j with same distance as a contribute 0.5
              } else {
                S[i][j] += num_j;
              }
            } else {
              ++num_j;
              if (std::fabs(curr_dist - last_j_dist) < kEpsilon) {
                ++num_current_j;
              } else {
                last_j_dist = dist[k].second;
                num_current_j = 1;
              }
            }
          }
        } else {
          for (size_t k = 0; k < dist.size(); ++k) {
            data_size_t a = dist[k].first;
            double curr_dist = dist[k].second;
            double curr_weight = weights_[a];
            if (label_[a] == i) {
              if (std::fabs(curr_dist - last_j_dist) < kEpsilon) {
                S[i][j] += curr_weight * (num_j - 0.5 * num_current_j);  // members of class j with same distance as a contribute 0.5
              } else {
                S[i][j] += curr_weight * num_j;
              }
            } else {
              num_j += curr_weight;
              if (std::fabs(curr_dist - last_j_dist) < kEpsilon) {
                num_current_j += curr_weight;
              } else {
                last_j_dist = dist[k].second;
                num_current_j = curr_weight;
              }
            }
          }
        }
        j_start += class_sizes_[j];
      }
      i_start += class_sizes_[i];
    }
    double ans = 0;
    for (int i = 0; i < num_class_; ++i) {
      for (int j = i + 1; j < num_class_; ++j) {
        if (weights_ == nullptr) {
          ans += (S[i][j] / class_sizes_[i]) / class_sizes_[j];
        } else {
          ans += (S[i][j] / class_data_weights_[i]) / class_data_weights_[j];
        }
      }
    }
    ans = (2.0 * ans / num_class_) / (num_class_ - 1);
    return std::vector<double>(1, ans);
  }

 protected:
  /*! \brief Number of data*/
  data_size_t num_data_;
  /*! \brief Pointer to label*/
  const label_t* label_;
  /*! \brief Name of this metric*/
  std::vector<std::string> name_;
  /*! \brief Number of classes*/
  int num_class_;
  /*! \brief Class auc-mu weights*/
  std::vector<std::vector<double>> class_weights_;
  /*! \brief Data weights */
  const label_t* weights_;
  /*! \brief Sum of data weights */
  double sum_weights_;
  /*! \brief Sum of data weights in each class*/
  std::vector<double> class_data_weights_;
  /*! \brief Number of data in each class*/
  std::vector<data_size_t> class_sizes_;
  /*! \brief config parameters*/
  Config config_;
  /*! \brief index to data, sorted by true class*/
  std::vector<data_size_t> sorted_data_idx_;
};


/*!
* \brief Root-mean-squared-error averaged over the targets of a
* multi_regression model. Labels are column-major [target * num_data + i]
* (see MultiRegressionL2); the reported value is the RMSE over all
* (row, target) pairs, with per-row weights broadcast across targets. Pairs
* whose label is NaN are left out; the value is NaN if no label is left.
*/
class MultiRMSEMetric : public Metric {
 public:
  explicit MultiRMSEMetric(const Config& config) : num_class_(config.num_class) {}

  ~MultiRMSEMetric() {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    name_.emplace_back("multi_rmse");
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();
    if (metadata.label_size() !=
        static_cast<size_t>(num_data_) * static_cast<size_t>(num_class_)) {
      Log::Fatal("multi_rmse with num_class=%d expects %zu label values but got %zu",
                 num_class_, static_cast<size_t>(num_data_) * num_class_,
                 metadata.label_size());
    }
    if (weights_ == nullptr) {
      sum_weights_ = static_cast<double>(num_data_) * num_class_;
    } else {
      double s = 0.0;
      for (data_size_t i = 0; i < num_data_; ++i) {
        s += weights_[i];
      }
      sum_weights_ = s * num_class_;
    }
    missing_ = metadata.label_missing();
    if (missing_ != nullptr) {
      sum_weights_ = SumLabelledWeights(missing_, weights_, num_class_, num_data_);
    }
  }

  const std::vector<std::string>& GetName() const override { return name_; }

  double factor_to_bigger_better() const override { return -1.0f; }

  std::vector<double> Eval(const double* score, const ObjectiveFunction*) const override {
    double sum_loss = 0.0;
    for (int k = 0; k < num_class_; ++k) {
      const size_t offset = static_cast<size_t>(k) * num_data_;
      const label_t* target_label = label_ + offset;
      const double* target_score = score + offset;
      if (missing_ != nullptr) {
        sum_loss += Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, offset, target_score, target_label](data_size_t i) {
              if (IsLabelMissing(missing_, offset + static_cast<size_t>(i))) {
                return 0.0;
              }
              const double d = target_score[i] - target_label[i];
              return (weights_ == nullptr) ? d * d : d * d * weights_[i];
            });
      } else if (weights_ == nullptr) {
        sum_loss += Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [target_score, target_label](data_size_t i) {
              const double d = target_score[i] - target_label[i];
              return d * d;
            });
      } else {
        sum_loss += Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, target_score, target_label](data_size_t i) {
              const double d = target_score[i] - target_label[i];
              return d * d * weights_[i];
            });
      }
    }
    return std::vector<double>(1, std::sqrt(sum_loss / sum_weights_));
  }

 protected:
  int num_class_;
  data_size_t num_data_;
  const label_t* label_;
  const label_t* weights_;
  /*! \brief Bitmask of missing (NaN) labels, or nullptr */
  const uint32_t* missing_ = nullptr;
  double sum_weights_;
  std::vector<std::string> name_;
};


/*!
 * \brief Mean binary logloss averaged over all [num_data, num_class] targets of a multi_label model. Targets whose
 *        label is NaN are left out; the value is NaN if no label is left.
 */
class MultiBinaryLoglossMetric : public Metric {
 public:
  explicit MultiBinaryLoglossMetric(const Config& config) : num_class_(config.num_class) {}

  ~MultiBinaryLoglossMetric() override {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    name_.emplace_back("multi_binary_logloss");
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();
    const size_t expected_labels =
        static_cast<size_t>(num_data_) * static_cast<size_t>(num_class_);
    if (metadata.label_size() != expected_labels) {
      Log::Fatal("multi_binary_logloss with num_class=%d expects %zu label values but got %zu",
                 num_class_, expected_labels, metadata.label_size());
    }
    for (size_t idx = 0; idx < expected_labels; ++idx) {
      const double y = static_cast<double>(label_[idx]);
      if (!std::isfinite(y) || y < 0.0 || y > 1.0) {
        Log::Fatal("Metric multi_binary_logloss: label must be finite and in [0, 1], but found %g at index %zu",
                   y, idx);
      }
    }
    if (weights_ == nullptr) {
      sum_weights_ = static_cast<double>(num_data_) * static_cast<double>(num_class_);
    } else {
      double s = 0.0;
      for (data_size_t i = 0; i < num_data_; ++i) {
        s += static_cast<double>(weights_[i]);
      }
      sum_weights_ = s * static_cast<double>(num_class_);
    }
    missing_ = metadata.label_missing();
    if (missing_ != nullptr) {
      sum_weights_ = SumLabelledWeights(missing_, weights_, num_class_, num_data_);
      no_labels_ = !(sum_weights_ > 0.0) && !(SumLabelledWeights(missing_, nullptr, num_class_, num_data_) > 0.0);
    }
  }

  const std::vector<std::string>& GetName() const override { return name_; }

  double factor_to_bigger_better() const override { return -1.0f; }

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override {
    if (num_data_ <= 0 || num_class_ <= 0 || !(sum_weights_ > 0.0)) {
      return std::vector<double>(1, EmptyValue());
    }
    double sigmoid = 1.0;
    bool use_logits = false;
    if (objective != nullptr) {
      const auto out_transform = objective->DescribeOutputTransform();
      if (out_transform.kind == ObjectiveFunction::OutputTransformKind::kSigmoid) {
        use_logits = true;
        sigmoid = out_transform.param;
      }
    }
    double sum_loss = 0.0;
    for (int k = 0; k < num_class_; ++k) {
      const size_t offset = static_cast<size_t>(k) * static_cast<size_t>(num_data_);
      const label_t* target_label = label_ + offset;
      const double* target_score = score + offset;
      if (missing_ != nullptr) {
        sum_loss += Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, offset, target_score, target_label, use_logits, sigmoid](data_size_t i) {
              if (IsLabelMissing(missing_, offset + static_cast<size_t>(i))) {
                return 0.0;
              }
              const double y = static_cast<double>(target_label[i]);
              double loss = 0.0;
              if (use_logits) {
                const double z = sigmoid * target_score[i];
                loss = std::log1p(std::exp(-std::fabs(z))) + std::max(z, 0.0) - y * z;
              } else {
                const double p = std::min(std::max(target_score[i], static_cast<double>(kEpsilon)),
                                          1.0 - static_cast<double>(kEpsilon));
                loss = -(y * std::log(p) + (1.0 - y) * std::log(1.0 - p));
              }
              return (weights_ == nullptr) ? loss : loss * static_cast<double>(weights_[i]);
            });
      } else if (use_logits) {
        if (weights_ == nullptr) {
          sum_loss += Threading::ParallelSumFixedChunks<data_size_t>(
              num_data_, [target_score, target_label, sigmoid](data_size_t i) {
                const double z = sigmoid * target_score[i];
                const double y = static_cast<double>(target_label[i]);
                return std::log1p(std::exp(-std::fabs(z))) + std::max(z, 0.0) - y * z;
              });
        } else {
          sum_loss += Threading::ParallelSumFixedChunks<data_size_t>(
              num_data_, [this, target_score, target_label, sigmoid](data_size_t i) {
                const double z = sigmoid * target_score[i];
                const double y = static_cast<double>(target_label[i]);
                const double loss = std::log1p(std::exp(-std::fabs(z))) + std::max(z, 0.0) - y * z;
                return loss * static_cast<double>(weights_[i]);
              });
        }
      } else {
        if (weights_ == nullptr) {
          sum_loss += Threading::ParallelSumFixedChunks<data_size_t>(
              num_data_, [target_score, target_label](data_size_t i) {
                const double p = std::min(std::max(target_score[i], static_cast<double>(kEpsilon)),
                                          1.0 - static_cast<double>(kEpsilon));
                const double y = static_cast<double>(target_label[i]);
                return -(y * std::log(p) + (1.0 - y) * std::log(1.0 - p));
              });
        } else {
          sum_loss += Threading::ParallelSumFixedChunks<data_size_t>(
              num_data_, [this, target_score, target_label](data_size_t i) {
                const double p = std::min(std::max(target_score[i], static_cast<double>(kEpsilon)),
                                          1.0 - static_cast<double>(kEpsilon));
                const double y = static_cast<double>(target_label[i]);
                return -(y * std::log(p) + (1.0 - y) * std::log(1.0 - p)) * static_cast<double>(weights_[i]);
              });
        }
      }
    }
    return std::vector<double>(1, sum_loss / sum_weights_);
  }

 protected:
  /*! \brief Value without any weight: NaN if that is because no label is left, 0 for all-zero weights */
  double EmptyValue() const {
    return no_labels_ ? std::numeric_limits<double>::quiet_NaN() : 0.0;
  }

  int num_class_ = 0;
  data_size_t num_data_ = 0;
  const label_t* label_ = nullptr;
  const label_t* weights_ = nullptr;
  /*! \brief Bitmask of missing (NaN) labels, or nullptr */
  const uint32_t* missing_ = nullptr;
  /*! \brief Every label is missing */
  bool no_labels_ = false;
  double sum_weights_ = 0.0;
  std::vector<std::string> name_;
};

}  // namespace Falcata
#endif   // FALCATA_SRC_METRIC_MULTICLASS_METRIC_HPP_
