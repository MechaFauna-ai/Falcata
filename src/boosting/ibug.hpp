/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_IBUG_HPP_
#define FALCATA_SRC_BOOSTING_IBUG_HPP_

#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "../objective/distributional_math.hpp"

namespace Falcata {

enum class IBUGAffinityMode : int32_t {
  kCount = 0,
  kNormalized = 1,
};

enum class IBUGIntervalMode : int32_t {
  kGaussian = 0,
  kEmpirical = 1,
};

#ifdef USE_CUDA
class CUDABufferIBUG;
struct CUDABufferIBUGDeleter {
  void operator()(CUDABufferIBUG* ptr) const;
};
#endif  // USE_CUDA

// Compute exact empirical quantile from a sorted ascending array y[0..k-1] with optional weights.
inline double IBUGEmpiricalQuantileSorted(const double* y_sorted,
                                          const double* w_sorted,
                                          int32_t k,
                                          double p) {
  if (k <= 0) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  if (k == 1) {
    return y_sorted[0];
  }
  if (w_sorted == nullptr) {
    const double pos = p * static_cast<double>(k - 1);
    const int32_t lo = static_cast<int32_t>(std::floor(pos));
    const int32_t hi = std::min(k - 1, lo + 1);
    const double frac = pos - static_cast<double>(lo);
    return y_sorted[lo] * (1.0 - frac) + y_sorted[hi] * frac;
  }
  double sum_w = 0.0;
  for (int32_t i = 0; i < k; ++i) {
    sum_w += w_sorted[i];
  }
  if (!(sum_w > 0.0)) {
    return IBUGEmpiricalQuantileSorted(y_sorted, nullptr, k, p);
  }
  // Midpoint CDF weights (symmetric between p and 1-p) with linear interpolation.
  double cum = 0.0;
  double prev_cdf = 0.0;
  double prev_y = y_sorted[0];
  for (int32_t i = 0; i < k; ++i) {
    const double wi = w_sorted[i];
    const double cdf = (cum + 0.5 * wi) / sum_w;
    if (i == 0 && p <= cdf) {
      return y_sorted[0];
    }
    if (p <= cdf) {
      const double denom = cdf - prev_cdf;
      const double frac = (denom > 0.0) ? ((p - prev_cdf) / denom) : 0.0;
      return prev_y * (1.0 - frac) + y_sorted[i] * frac;
    }
    cum += wi;
    prev_cdf = cdf;
    prev_y = y_sorted[i];
  }
  return y_sorted[k - 1];
}

// Compute two-pass FP64 mean and unbiased (or reliability-weighted) variance of k neighbor targets.
inline void IBUGComputeMoments(const double* y_vals,
                               const double* w_vals,
                               int32_t k,
                               bool weighted,
                               double* out_mean,
                               double* out_var) {
  if (k <= 0) {
    *out_mean = 0.0;
    *out_var = 0.0;
    return;
  }
  if (!weighted || w_vals == nullptr) {
    double sum = 0.0;
    for (int32_t j = 0; j < k; ++j) {
      sum += y_vals[j];
    }
    const double mean = sum / static_cast<double>(k);
    *out_mean = mean;
    if (k <= 1) {
      *out_var = 0.0;
      return;
    }
    double ss = 0.0;
    for (int32_t j = 0; j < k; ++j) {
      const double d = y_vals[j] - mean;
      ss += d * d;
    }
    *out_var = std::max(0.0, ss / static_cast<double>(k - 1));
    return;
  }
  double w1 = 0.0;
  double w2 = 0.0;
  double wy = 0.0;
  for (int32_t j = 0; j < k; ++j) {
    const double w = (w_vals[j] > 0.0) ? w_vals[j] : 0.0;
    w1 += w;
    w2 += w * w;
    wy += w * y_vals[j];
  }
  if (!(w1 > 0.0)) {
    // Fallback to uniform weights when all top-k neighbors have zero affinity (e.g. unseen leaves).
    IBUGComputeMoments(y_vals, nullptr, k, false, out_mean, out_var);
    return;
  }
  const double mean = wy / w1;
  *out_mean = mean;
  const double denom = w1 - (w2 / w1);
  if (!(denom > 1e-12 * w1)) {
    *out_var = 0.0;
    return;
  }
  double wss = 0.0;
  for (int32_t j = 0; j < k; ++j) {
    const double w = (w_vals[j] > 0.0) ? w_vals[j] : 0.0;
    const double d = y_vals[j] - mean;
    wss += w * d * d;
  }
  *out_var = std::max(0.0, wss / denom);
}

// Optimize (gamma >= 0, delta >= 0) minimizing validation Gaussian NLL
//   0.5 * mean(log(2*pi*(gamma * s_i^2 + delta)) + r_i^2 / (gamma * s_i^2 + delta))
// via exact 1D profile likelihood over rho = delta / gamma (plus homoscedastic gamma=0 limit).
inline double IBUGFitVarianceCalibration(const std::vector<double>& sq_res,
                                         const std::vector<double>& raw_var,
                                         double* out_gamma,
                                         double* out_delta) {
  const size_t n = sq_res.size();
  constexpr double kMinVar = 1e-12;
  constexpr double kHalfLog2Pi = 0.91893853320467274178;
  if (n == 0) {
    *out_gamma = 1.0;
    *out_delta = 0.0;
    return std::numeric_limits<double>::quiet_NaN();
  }
  double mean_sq_res = 0.0;
  double max_raw_var = 0.0;
  double min_pos_var = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < n; ++i) {
    mean_sq_res += sq_res[i];
    if (raw_var[i] > max_raw_var) max_raw_var = raw_var[i];
    if (raw_var[i] > 0.0 && raw_var[i] < min_pos_var) min_pos_var = raw_var[i];
  }
  mean_sq_res /= static_cast<double>(n);

  // Baseline: homoscedastic limit (gamma = 0, delta = max(mean_sq_res, kMinVar)).
  double best_gamma = 0.0;
  double best_delta = std::max(mean_sq_res, kMinVar);
  double best_nll = kHalfLog2Pi + 0.5 * (std::log(best_delta) + mean_sq_res / best_delta);

  if (!(max_raw_var > 0.0)) {
    *out_gamma = best_gamma;
    *out_delta = best_delta;
    return best_nll;
  }

  auto eval_rho = [&](double rho, double* gamma_opt, double* delta_opt) -> double {
    double sum_ratio = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const double denom = std::max(raw_var[i] + rho, kMinVar);
      sum_ratio += sq_res[i] / denom;
    }
    const double g = std::max(sum_ratio / static_cast<double>(n), 1e-12);
    const double d = std::max(g * rho, 0.0);
    double sum_nll = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const double v = std::max(g * raw_var[i] + d, kMinVar);
      sum_nll += 0.5 * (std::log(v) + sq_res[i] / v) + kHalfLog2Pi;
    }
    *gamma_opt = g;
    *delta_opt = d;
    return sum_nll / static_cast<double>(n);
  };

  // Coarse grid: rho = 0 (pure multiplicative) + 41 log-spaced rho around raw_var scale.
  const double scale_ref = std::isfinite(min_pos_var) ? std::max(min_pos_var, 1e-9 * max_raw_var) : max_raw_var;
  const double log_lo = std::log(std::max(scale_ref * 1e-4, 1e-12));
  const double log_hi = std::log(std::max(max_raw_var * 1e4, 1e-6));
  constexpr int kGrid = 41;
  double best_log_rho = log_lo;
  bool best_from_grid = false;

  {
    double g0 = 0.0;
    double d0 = 0.0;
    const double nll0 = eval_rho(0.0, &g0, &d0);
    if (nll0 < best_nll) {
      best_nll = nll0;
      best_gamma = g0;
      best_delta = d0;
    }
  }
  int best_idx = 0;
  for (int idx = 0; idx < kGrid; ++idx) {
    const double frac = static_cast<double>(idx) / static_cast<double>(kGrid - 1);
    const double lr = log_lo + frac * (log_hi - log_lo);
    double g = 0.0;
    double d = 0.0;
    const double nll = eval_rho(std::exp(lr), &g, &d);
    if (nll < best_nll) {
      best_nll = nll;
      best_gamma = g;
      best_delta = d;
      best_log_rho = lr;
      best_idx = idx;
      best_from_grid = true;
    }
  }

  // Golden-section refinement around best log_rho.
  if (best_from_grid) {
    const double step = (log_hi - log_lo) / static_cast<double>(kGrid - 1);
    double a = (best_idx > 0) ? (best_log_rho - step) : (log_lo - 2.0 * step);
    double b = (best_idx + 1 < kGrid) ? (best_log_rho + step) : (log_hi + 2.0 * step);
    constexpr double kInvPhi = 0.6180339887498948482;
    double c = b - kInvPhi * (b - a);
    double d_pt = a + kInvPhi * (b - a);
    double gc, dc, gd, dd;
    double fc = eval_rho(std::exp(c), &gc, &dc);
    double fd = eval_rho(std::exp(d_pt), &gd, &dd);
    for (int it = 0; it < 24; ++it) {
      if (fc < best_nll) {
        best_nll = fc;
        best_gamma = gc;
        best_delta = dc;
      }
      if (fd < best_nll) {
        best_nll = fd;
        best_gamma = gd;
        best_delta = dd;
      }
      if (fc < fd) {
        b = d_pt;
        d_pt = c;
        fd = fc;
        gd = gc;
        dd = dc;
        c = b - kInvPhi * (b - a);
        fc = eval_rho(std::exp(c), &gc, &dc);
      } else {
        a = c;
        c = d_pt;
        fc = fd;
        gc = gd;
        dc = dd;
        d_pt = a + kInvPhi * (b - a);
        fd = eval_rho(std::exp(d_pt), &gd, &dd);
      }
    }
  }

  *out_gamma = best_gamma;
  *out_delta = best_delta;
  return best_nll;
}

/*!
 * \brief Native CPU & CUDA Instance-Based Uncertainty for GBDT (IBUG, Brophy et al., ICML 2022).
 *
 * Stores a compact CSR inverted leaf index built from any trained tree ensemble's training leaf
 * assignments and computes exact leaf co-occurrence affinities, top-k neighbor moments, calibrated
 * Gaussian predictive intervals, and non-parametric empirical quantile intervals on CPU or CUDA.
 */
class IBUGIndex {
 public:
  IBUGIndex(const int32_t* train_leaves,
            const double* train_labels,
            int32_t num_train,
            int32_t num_trees)
      : num_train_(num_train), num_trees_(num_trees) {
    if (num_train <= 0 || num_trees <= 0) {
      Log::Fatal("IBUGIndex: num_train (%d) and num_trees (%d) must both be > 0.", num_train, num_trees);
    }
    if (train_leaves == nullptr || train_labels == nullptr) {
      Log::Fatal("IBUGIndex: train_leaves and train_labels must be non-null.");
    }
    if (static_cast<uint64_t>(num_train) >
        static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / static_cast<uint64_t>(num_trees)) {
      Log::Fatal("IBUGIndex: num_train * num_trees overflows int64.");
    }
    train_labels_.resize(static_cast<size_t>(num_train));
    for (int32_t i = 0; i < num_train; ++i) {
      if (!std::isfinite(train_labels[i])) {
        Log::Fatal("IBUGIndex: non-finite training label at index %d.", i);
      }
      train_labels_[static_cast<size_t>(i)] = train_labels[i];
    }

    // Pass 1: find max leaf id per tree and validate non-negativity.
    tree_num_leaves_.assign(static_cast<size_t>(num_trees), 0);
    for (int32_t i = 0; i < num_train; ++i) {
      const int32_t* row = train_leaves + static_cast<int64_t>(i) * num_trees;
      for (int32_t t = 0; t < num_trees; ++t) {
        const int32_t leaf = row[t];
        if (leaf < 0) {
          Log::Fatal("IBUGIndex: negative training leaf index %d at row %d, tree %d.", leaf, i, t);
        }
        if (leaf + 1 > tree_num_leaves_[static_cast<size_t>(t)]) {
          tree_num_leaves_[static_cast<size_t>(t)] = leaf + 1;
        }
      }
    }

    tree_leaf_offset_.resize(static_cast<size_t>(num_trees) + 1, 0);
    for (int32_t t = 0; t < num_trees; ++t) {
      tree_leaf_offset_[static_cast<size_t>(t) + 1] =
          tree_leaf_offset_[static_cast<size_t>(t)] + static_cast<int64_t>(tree_num_leaves_[static_cast<size_t>(t)]);
    }
    total_leaves_ = tree_leaf_offset_[static_cast<size_t>(num_trees)];

    // Pass 2: count rows per leaf to build CSR offsets.
    leaf_ptr_.assign(static_cast<size_t>(total_leaves_) + 1, 0);
    for (int32_t i = 0; i < num_train; ++i) {
      const int32_t* row = train_leaves + static_cast<int64_t>(i) * num_trees;
      for (int32_t t = 0; t < num_trees; ++t) {
        const int64_t gid = tree_leaf_offset_[static_cast<size_t>(t)] + static_cast<int64_t>(row[t]);
        leaf_ptr_[static_cast<size_t>(gid) + 1] += 1;
      }
    }
    for (int64_t l = 0; l < total_leaves_; ++l) {
      leaf_ptr_[static_cast<size_t>(l) + 1] += leaf_ptr_[static_cast<size_t>(l)];
    }

    // Pass 3: scatter training row indices in ascending row order into CSR leaf_rows.
    const int64_t total_entries = static_cast<int64_t>(num_train) * static_cast<int64_t>(num_trees);
    leaf_rows_.resize(static_cast<size_t>(total_entries));
    std::vector<int64_t> cursor(leaf_ptr_.begin(), leaf_ptr_.begin() + static_cast<size_t>(total_leaves_));
    for (int32_t i = 0; i < num_train; ++i) {
      const int32_t* row = train_leaves + static_cast<int64_t>(i) * num_trees;
      for (int32_t t = 0; t < num_trees; ++t) {
        const int64_t gid = tree_leaf_offset_[static_cast<size_t>(t)] + static_cast<int64_t>(row[t]);
        leaf_rows_[static_cast<size_t>(cursor[static_cast<size_t>(gid)]++)] = i;
      }
    }

    leaf_inv_size_.resize(static_cast<size_t>(total_leaves_), 0.0f);
    for (int64_t l = 0; l < total_leaves_; ++l) {
      const int64_t sz = leaf_ptr_[static_cast<size_t>(l) + 1] - leaf_ptr_[static_cast<size_t>(l)];
      leaf_inv_size_[static_cast<size_t>(l)] = (sz > 0) ? (1.0f / static_cast<float>(sz)) : 0.0f;
    }
  }

  ~IBUGIndex();

  int32_t num_train() const { return num_train_; }
  int32_t num_trees() const { return num_trees_; }
  int64_t total_leaves() const { return total_leaves_; }
  const std::vector<double>& train_labels() const { return train_labels_; }
  const std::vector<int32_t>& tree_num_leaves() const { return tree_num_leaves_; }
  const std::vector<int64_t>& tree_leaf_offset() const { return tree_leaf_offset_; }
  const std::vector<int64_t>& leaf_ptr() const { return leaf_ptr_; }
  const std::vector<int32_t>& leaf_rows() const { return leaf_rows_; }
  const std::vector<float>& leaf_inv_size() const { return leaf_inv_size_; }

  // Extract exact top-k neighbors sorted by (affinity DESC, row_idx ASC) for every query row.
  // Output buffers out_rows and out_affs have shape (num_query, k).
  void ComputeTopK(const int32_t* query_leaves,
                   int32_t num_query,
                   int32_t k,
                   IBUGAffinityMode affinity_mode,
                   bool use_cuda,
                   int32_t gpu_device_id,
                   int32_t* out_rows,
                   float* out_affs) const {
    ValidateQueryInputs(query_leaves, num_query, k);
    if (num_query == 0) {
      return;
    }
    if (use_cuda) {
#ifdef USE_CUDA
      ComputeTopKCUDA(query_leaves, num_query, k, affinity_mode, gpu_device_id, out_rows, out_affs);
      return;
#else
      (void)gpu_device_id;
      Log::Fatal("IBUGIndex: CUDA execution requested in a non-CUDA build.");
#endif  // USE_CUDA
    }
    ComputeTopKCPU(query_leaves, num_query, k, affinity_mode, out_rows, out_affs);
  }

  // Full prediction: computes predictive mean, calibrated variance, optional raw knn moments,
  // and optional symmetric (1 - alpha) Gaussian or empirical quantile intervals.
  void Predict(const int32_t* query_leaves,
               const double* point_preds,
               int32_t num_query,
               int32_t num_trees,
               int32_t k,
               IBUGAffinityMode affinity_mode,
               bool weighted,
               double gamma,
               double delta,
               double alpha,
               IBUGIntervalMode interval_mode,
               bool use_cuda,
               int32_t gpu_device_id,
               double* out_mean,
               double* out_var,
               double* out_knn_mean,
               double* out_knn_var,
               double* out_lower,
               double* out_upper) const {
    if (num_trees != num_trees_) {
      Log::Fatal("IBUGIndex::Predict: num_trees (%d) != fitted num_trees (%d).", num_trees, num_trees_);
    }
    if (!std::isfinite(gamma) || gamma < 0.0) {
      Log::Fatal("IBUGIndex::Predict: gamma must be finite and >= 0 (got %g).", gamma);
    }
    if (!std::isfinite(delta) || delta < 0.0) {
      Log::Fatal("IBUGIndex::Predict: delta must be finite and >= 0 (got %g).", delta);
    }
    const bool want_intervals = (out_lower != nullptr || out_upper != nullptr);
    if (want_intervals) {
      if (out_lower == nullptr || out_upper == nullptr) {
        Log::Fatal("IBUGIndex::Predict: out_lower and out_upper must both be non-null when requesting intervals.");
      }
      if (!std::isfinite(alpha) || !(alpha > 0.0 && alpha < 1.0)) {
        Log::Fatal("IBUGIndex::Predict: alpha must be finite and strictly in (0, 1), got %g.", alpha);
      }
    }
    ValidateQueryInputs(query_leaves, num_query, k);
    if (num_query == 0) {
      return;
    }
    if (point_preds != nullptr) {
      for (int32_t i = 0; i < num_query; ++i) {
        if (!std::isfinite(point_preds[i])) {
          Log::Fatal("IBUGIndex::Predict: non-finite point prediction at row %d.", i);
        }
      }
    }

    std::vector<int32_t> topk_rows(static_cast<size_t>(num_query) * static_cast<size_t>(k));
    std::vector<float> topk_affs(static_cast<size_t>(num_query) * static_cast<size_t>(k));
    ComputeTopK(query_leaves, num_query, k, affinity_mode, use_cuda, gpu_device_id,
                topk_rows.data(), topk_affs.data());

    const double z_gauss = want_intervals && interval_mode == IBUGIntervalMode::kGaussian
                               ? DistNormalInvSF(0.5 * alpha)
                               : 0.0;

    #pragma omp parallel num_threads(OMP_NUM_THREADS()) if (num_query >= 64)
    {
      std::vector<double> y_buf(static_cast<size_t>(k));
      std::vector<double> w_buf(static_cast<size_t>(k));
      std::vector<std::pair<double, double>> yw_buf;
      if (want_intervals && interval_mode == IBUGIntervalMode::kEmpirical) {
        yw_buf.resize(static_cast<size_t>(k));
      }

      #pragma omp for schedule(static)
      for (int32_t q = 0; q < num_query; ++q) {
        const size_t base = static_cast<size_t>(q) * static_cast<size_t>(k);
        for (int32_t j = 0; j < k; ++j) {
          y_buf[static_cast<size_t>(j)] = train_labels_[static_cast<size_t>(topk_rows[base + static_cast<size_t>(j)])];
          w_buf[static_cast<size_t>(j)] = static_cast<double>(topk_affs[base + static_cast<size_t>(j)]);
        }
        double km = 0.0;
        double kv = 0.0;
        IBUGComputeMoments(y_buf.data(), weighted ? w_buf.data() : nullptr, k, weighted, &km, &kv);
        const double pred_mean = (point_preds != nullptr) ? point_preds[q] : km;
        const double pred_var = std::max(0.0, gamma * kv + delta);
        if (out_mean != nullptr) out_mean[q] = pred_mean;
        if (out_var != nullptr) out_var[q] = pred_var;
        if (out_knn_mean != nullptr) out_knn_mean[q] = km;
        if (out_knn_var != nullptr) out_knn_var[q] = kv;
        if (want_intervals) {
          if (interval_mode == IBUGIntervalMode::kGaussian) {
            const double half = z_gauss * std::sqrt(pred_var);
            out_lower[q] = pred_mean - half;
            out_upper[q] = pred_mean + half;
          } else {
            for (int32_t j = 0; j < k; ++j) {
              yw_buf[static_cast<size_t>(j)] = {y_buf[static_cast<size_t>(j)], w_buf[static_cast<size_t>(j)]};
            }
            std::sort(yw_buf.begin(), yw_buf.end(),
                      [](const std::pair<double, double>& a, const std::pair<double, double>& b) {
                        return a.first < b.first;
                      });
            for (int32_t j = 0; j < k; ++j) {
              y_buf[static_cast<size_t>(j)] = yw_buf[static_cast<size_t>(j)].first;
              w_buf[static_cast<size_t>(j)] = yw_buf[static_cast<size_t>(j)].second;
            }
            out_lower[q] = IBUGEmpiricalQuantileSorted(
                y_buf.data(), weighted ? w_buf.data() : nullptr, k, 0.5 * alpha);
            out_upper[q] = IBUGEmpiricalQuantileSorted(
                y_buf.data(), weighted ? w_buf.data() : nullptr, k, 1.0 - 0.5 * alpha);
          }
        }
      }
    }
  }

  // Tune (k, gamma, delta) on validation data minimizing Gaussian NLL by computing affinities once at max(k_grid).
  void Calibrate(const int32_t* val_leaves,
                 const double* val_labels,
                 const double* val_point_preds,
                 int32_t num_val,
                 int32_t num_trees,
                 const int32_t* k_grid,
                 int32_t num_k,
                 IBUGAffinityMode affinity_mode,
                 bool weighted,
                 bool use_point_preds,
                 bool use_cuda,
                 int32_t gpu_device_id,
                 int32_t* out_best_k,
                 double* out_best_gamma,
                 double* out_best_delta,
                 double* out_best_nll) const {
    if (num_trees != num_trees_) {
      Log::Fatal("IBUGIndex::Calibrate: num_trees (%d) != fitted num_trees (%d).", num_trees, num_trees_);
    }
    if (num_val <= 0) {
      Log::Fatal("IBUGIndex::Calibrate: num_val must be > 0 (got %d).", num_val);
    }
    if (val_leaves == nullptr || val_labels == nullptr) {
      Log::Fatal("IBUGIndex::Calibrate: val_leaves and val_labels must be non-null.");
    }
    if (use_point_preds && val_point_preds == nullptr) {
      Log::Fatal("IBUGIndex::Calibrate: val_point_preds must be non-null when use_point_preds=true.");
    }
    if (k_grid == nullptr || num_k <= 0) {
      Log::Fatal("IBUGIndex::Calibrate: k_grid must be non-empty.");
    }
    if (out_best_k == nullptr || out_best_gamma == nullptr || out_best_delta == nullptr) {
      Log::Fatal("IBUGIndex::Calibrate: output pointers out_best_k/gamma/delta must be non-null.");
    }
    for (int32_t i = 0; i < num_val; ++i) {
      if (!std::isfinite(val_labels[i])) {
        Log::Fatal("IBUGIndex::Calibrate: non-finite validation label at index %d.", i);
      }
      if (use_point_preds && !std::isfinite(val_point_preds[i])) {
        Log::Fatal("IBUGIndex::Calibrate: non-finite validation point prediction at index %d.", i);
      }
    }

    int32_t k_max = 0;
    std::vector<int32_t> ks;
    ks.reserve(static_cast<size_t>(num_k));
    for (int32_t idx = 0; idx < num_k; ++idx) {
      const int32_t kc = k_grid[idx];
      if (kc < 1 || kc > num_train_) {
        Log::Fatal("IBUGIndex::Calibrate: k_grid[%d]=%d out of [1, %d].", idx, kc, num_train_);
      }
      ks.push_back(kc);
      if (kc > k_max) k_max = kc;
    }

    std::vector<int32_t> topk_rows(static_cast<size_t>(num_val) * static_cast<size_t>(k_max));
    std::vector<float> topk_affs(static_cast<size_t>(num_val) * static_cast<size_t>(k_max));
    ComputeTopK(val_leaves, num_val, k_max, affinity_mode, use_cuda, gpu_device_id,
                topk_rows.data(), topk_affs.data());

    int32_t best_k = ks[0];
    double best_gamma = 1.0;
    double best_delta = 0.0;
    double best_nll = std::numeric_limits<double>::infinity();

    std::vector<double> sq_res(static_cast<size_t>(num_val));
    std::vector<double> raw_var(static_cast<size_t>(num_val));

    for (int32_t kc : ks) {
      #pragma omp parallel num_threads(OMP_NUM_THREADS()) if (num_val >= 64)
      {
        std::vector<double> y_buf(static_cast<size_t>(kc));
        std::vector<double> w_buf(static_cast<size_t>(kc));
        #pragma omp for schedule(static)
        for (int32_t q = 0; q < num_val; ++q) {
          const size_t base = static_cast<size_t>(q) * static_cast<size_t>(k_max);
          for (int32_t j = 0; j < kc; ++j) {
            y_buf[static_cast<size_t>(j)] =
                train_labels_[static_cast<size_t>(topk_rows[base + static_cast<size_t>(j)])];
            w_buf[static_cast<size_t>(j)] = static_cast<double>(topk_affs[base + static_cast<size_t>(j)]);
          }
          double km = 0.0;
          double kv = 0.0;
          IBUGComputeMoments(y_buf.data(), weighted ? w_buf.data() : nullptr, kc, weighted, &km, &kv);
          const double mu = use_point_preds ? val_point_preds[q] : km;
          const double r = val_labels[q] - mu;
          sq_res[static_cast<size_t>(q)] = r * r;
          raw_var[static_cast<size_t>(q)] = kv;
        }
      }
      double g = 1.0;
      double d = 0.0;
      const double nll = IBUGFitVarianceCalibration(sq_res, raw_var, &g, &d);
      if (nll < best_nll) {
        best_nll = nll;
        best_k = kc;
        best_gamma = g;
        best_delta = d;
      }
    }

    *out_best_k = best_k;
    *out_best_gamma = best_gamma;
    *out_best_delta = best_delta;
    if (out_best_nll != nullptr) {
      *out_best_nll = best_nll;
    }
  }

 private:
  void ValidateQueryInputs(const int32_t* query_leaves, int32_t num_query, int32_t k) const {
    if (num_query < 0) {
      Log::Fatal("IBUGIndex: num_query must be >= 0 (got %d).", num_query);
    }
    if (k < 1 || k > num_train_) {
      Log::Fatal("IBUGIndex: k (%d) must be in [1, num_train=%d].", k, num_train_);
    }
    if (num_query > 0 && query_leaves == nullptr) {
      Log::Fatal("IBUGIndex: query_leaves must be non-null when num_query > 0.");
    }
    const int64_t total = static_cast<int64_t>(num_query) * static_cast<int64_t>(num_trees_);
    for (int64_t idx = 0; idx < total; ++idx) {
      if (query_leaves[idx] < 0) {
        Log::Fatal("IBUGIndex: negative query leaf index %d at flat offset %" PRId64 ".", query_leaves[idx], idx);
      }
    }
  }

  void ComputeTopKCPU(const int32_t* query_leaves,
                      int32_t num_query,
                      int32_t k,
                      IBUGAffinityMode affinity_mode,
                      int32_t* out_rows,
                      float* out_affs) const {
    const int32_t n_tr = num_train_;
    const int32_t n_trees = num_trees_;

    #pragma omp parallel num_threads(OMP_NUM_THREADS()) if (num_query >= 8)
    {
      std::vector<uint32_t> counts;
      std::vector<float> scores;
      std::vector<int32_t> touched;
      std::vector<int32_t> hist;
      std::vector<std::pair<float, int32_t>> cand;
      if (affinity_mode == IBUGAffinityMode::kCount) {
        counts.assign(static_cast<size_t>(n_tr), 0u);
        hist.resize(static_cast<size_t>(n_trees) + 1, 0);
      } else {
        scores.assign(static_cast<size_t>(n_tr), 0.0f);
      }
      touched.reserve(static_cast<size_t>(std::min<int32_t>(n_tr, 4096)));

      #pragma omp for schedule(dynamic, 4)
      for (int32_t q = 0; q < num_query; ++q) {
        const int32_t* q_row = query_leaves + static_cast<int64_t>(q) * n_trees;
        touched.clear();
        int32_t* dst_r = out_rows + static_cast<int64_t>(q) * k;
        float* dst_a = out_affs + static_cast<int64_t>(q) * k;

        if (affinity_mode == IBUGAffinityMode::kCount) {
          for (int32_t t = 0; t < n_trees; ++t) {
            const int32_t leaf = q_row[t];
            if (leaf >= tree_num_leaves_[static_cast<size_t>(t)]) {
              continue;
            }
            const int64_t gid = tree_leaf_offset_[static_cast<size_t>(t)] + static_cast<int64_t>(leaf);
            const int64_t start = leaf_ptr_[static_cast<size_t>(gid)];
            const int64_t end = leaf_ptr_[static_cast<size_t>(gid) + 1];
            for (int64_t p = start; p < end; ++p) {
              const int32_t r = leaf_rows_[static_cast<size_t>(p)];
              if (counts[static_cast<size_t>(r)] == 0u) {
                touched.push_back(r);
              }
              counts[static_cast<size_t>(r)] += 1u;
            }
          }

          // Counting-sort histogram over touched rows (exact O(|touched| + T)).
          const int32_t n_touched = static_cast<int32_t>(touched.size());
          int32_t out_pos = 0;
          if (n_touched >= k) {
            std::fill(hist.begin(), hist.end(), 0);
            for (int32_t r : touched) {
              hist[counts[static_cast<size_t>(r)]] += 1;
            }
            int32_t acc = 0;
            uint32_t tau = 0;
            int32_t need_eq = 0;
            for (int32_t c = n_trees; c >= 1; --c) {
              if (acc + hist[static_cast<size_t>(c)] >= k) {
                tau = static_cast<uint32_t>(c);
                need_eq = k - acc;
                break;
              }
              acc += hist[static_cast<size_t>(c)];
            }
            cand.clear();
            std::vector<int32_t> eq_rows;
            for (int32_t r : touched) {
              const uint32_t c = counts[static_cast<size_t>(r)];
              if (c > tau) {
                cand.emplace_back(static_cast<float>(c), r);
              } else if (c == tau) {
                eq_rows.push_back(r);
              }
            }
            if (static_cast<int32_t>(eq_rows.size()) > need_eq) {
              std::nth_element(eq_rows.begin(), eq_rows.begin() + need_eq, eq_rows.end());
              eq_rows.resize(static_cast<size_t>(need_eq));
            }
            for (int32_t r : eq_rows) {
              cand.emplace_back(static_cast<float>(tau), r);
            }
            std::sort(cand.begin(), cand.end(),
                      [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                        if (a.first != b.first) return a.first > b.first;
                        return a.second < b.second;
                      });
            for (int32_t j = 0; j < k; ++j) {
              dst_r[j] = cand[static_cast<size_t>(j)].second;
              dst_a[j] = cand[static_cast<size_t>(j)].first;
            }
            out_pos = k;
          } else {
            cand.clear();
            cand.reserve(static_cast<size_t>(n_touched));
            for (int32_t r : touched) {
              cand.emplace_back(static_cast<float>(counts[static_cast<size_t>(r)]), r);
            }
            std::sort(cand.begin(), cand.end(),
                      [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                        if (a.first != b.first) return a.first > b.first;
                        return a.second < b.second;
                      });
            for (const auto& pr : cand) {
              dst_r[out_pos] = pr.second;
              dst_a[out_pos] = pr.first;
              ++out_pos;
            }
            // Pad remaining slots with lowest-index zero-affinity training rows.
            for (int32_t r = 0; r < n_tr && out_pos < k; ++r) {
              if (counts[static_cast<size_t>(r)] == 0u) {
                dst_r[out_pos] = r;
                dst_a[out_pos] = 0.0f;
                ++out_pos;
              }
            }
          }
          for (int32_t r : touched) {
            counts[static_cast<size_t>(r)] = 0u;
          }
        } else {
          // Normalized proximity mode: exact tree-order float accumulation (matches GPU).
          for (int32_t t = 0; t < n_trees; ++t) {
            const int32_t leaf = q_row[t];
            if (leaf >= tree_num_leaves_[static_cast<size_t>(t)]) {
              continue;
            }
            const int64_t gid = tree_leaf_offset_[static_cast<size_t>(t)] + static_cast<int64_t>(leaf);
            const float inv_sz = leaf_inv_size_[static_cast<size_t>(gid)];
            const int64_t start = leaf_ptr_[static_cast<size_t>(gid)];
            const int64_t end = leaf_ptr_[static_cast<size_t>(gid) + 1];
            for (int64_t p = start; p < end; ++p) {
              const int32_t r = leaf_rows_[static_cast<size_t>(p)];
              if (scores[static_cast<size_t>(r)] == 0.0f) {
                touched.push_back(r);
              }
              scores[static_cast<size_t>(r)] += inv_sz;
            }
          }
          cand.clear();
          cand.reserve(touched.size());
          for (int32_t r : touched) {
            cand.emplace_back(scores[static_cast<size_t>(r)], r);
          }
          auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
          };
          int32_t out_pos = 0;
          if (static_cast<int32_t>(cand.size()) > k) {
            std::nth_element(cand.begin(), cand.begin() + k, cand.end(), cmp);
            cand.resize(static_cast<size_t>(k));
          }
          std::sort(cand.begin(), cand.end(), cmp);
          for (const auto& pr : cand) {
            dst_r[out_pos] = pr.second;
            dst_a[out_pos] = pr.first;
            ++out_pos;
          }
          for (int32_t r = 0; r < n_tr && out_pos < k; ++r) {
            if (scores[static_cast<size_t>(r)] == 0.0f) {
              dst_r[out_pos] = r;
              dst_a[out_pos] = 0.0f;
              ++out_pos;
            }
          }
          for (int32_t r : touched) {
            scores[static_cast<size_t>(r)] = 0.0f;
          }
        }
      }
    }
  }

#ifdef USE_CUDA
  void ComputeTopKCUDA(const int32_t* query_leaves,
                       int32_t num_query,
                       int32_t k,
                       IBUGAffinityMode affinity_mode,
                       int32_t gpu_device_id,
                       int32_t* out_rows,
                       float* out_affs) const;
  mutable std::mutex cuda_cache_mutex_;
  mutable std::unique_ptr<CUDABufferIBUG, CUDABufferIBUGDeleter> cuda_cache_;
#endif  // USE_CUDA

  int32_t num_train_ = 0;
  int32_t num_trees_ = 0;
  int64_t total_leaves_ = 0;
  std::vector<double> train_labels_;
  std::vector<int32_t> tree_num_leaves_;
  std::vector<int64_t> tree_leaf_offset_;
  std::vector<int64_t> leaf_ptr_;
  std::vector<int32_t> leaf_rows_;
  std::vector<float> leaf_inv_size_;
};

#ifndef USE_CUDA
inline IBUGIndex::~IBUGIndex() = default;
#endif  // !USE_CUDA

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_IBUG_HPP_
