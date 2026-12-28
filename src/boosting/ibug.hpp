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
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#ifdef USE_CUDA
#include <cuda_runtime.h>
#include <Falcata/cuda/cuda_driver_shim.hpp>
#endif  // USE_CUDA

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
#endif  // USE_CUDA
#ifdef USE_METAL
class MetalBufferIBUG;
#endif  // USE_METAL

inline uint32_t IBUGFloatToOrderedKey(float x) {
  // Normalized affinity scores are finite and >= +0.0f, so normalizing -0.0f to +0.0f
  // makes IEEE-754 bit patterns strictly order-preserving under unsigned uint32 comparison.
  const float v = (x == 0.0f) ? 0.0f : x;
  uint32_t bits = 0u;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

inline float IBUGOrderedKeyToFloat(uint32_t bits) {
  float v = 0.0f;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

// Compute exact empirical quantile from a sorted ascending array y[0..k-1] with optional weights.
// When w_sorted != nullptr:
//   - Zero/non-positive weight neighbors are excluded before CDF construction so unseen/padded
//     rows cannot distort weighted quantiles; falls back to unweighted only if all weights <= 0.
//   - Equal targets have their weights aggregated before midpoint-CDF interpolation, preserving
//     reflection symmetry regardless of tie order.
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

  // Filter positive weights and aggregate equal targets into unique sorted (y, w) pairs.
  std::vector<double> uy;
  std::vector<double> uw;
  uy.reserve(static_cast<size_t>(k));
  uw.reserve(static_cast<size_t>(k));
  double sum_w = 0.0;
  for (int32_t i = 0; i < k; ++i) {
    const double wi = w_sorted[i];
    if (!(wi > 0.0)) {
      continue;
    }
    sum_w += wi;
    if (!uy.empty() && uy.back() == y_sorted[i]) {
      uw.back() += wi;
    } else {
      uy.push_back(y_sorted[i]);
      uw.push_back(wi);
    }
  }
  if (!(sum_w > 0.0) || uy.empty()) {
    return IBUGEmpiricalQuantileSorted(y_sorted, nullptr, k, p);
  }
  if (uy.size() == 1) {
    return uy[0];
  }

  double cum = 0.0;
  double prev_cdf = 0.0;
  double prev_y = uy[0];
  const size_t m = uy.size();
  for (size_t i = 0; i < m; ++i) {
    const double wi = uw[i];
    const double cdf = (cum + 0.5 * wi) / sum_w;
    if (i == 0 && p <= cdf) {
      return uy[0];
    }
    if (p <= cdf) {
      const double denom = cdf - prev_cdf;
      const double frac = (denom > 0.0) ? ((p - prev_cdf) / denom) : 0.0;
      return prev_y * (1.0 - frac) + uy[i] * frac;
    }
    cum += wi;
    prev_cdf = cdf;
    prev_y = uy[i];
  }
  return uy.back();
}

// Compute shifted, scaled, compensated two-pass FP64 mean and unbiased (or reliability-weighted)
// variance of k neighbor targets. Exact for constant targets, large offsets (e.g. 1e16 + {0,2}),
// and overflow-free for extreme finite targets (e.g. k=1 with y=1e308).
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
  if (k == 1) {
    *out_mean = y_vals[0];
    *out_var = 0.0;
    return;
  }

  if (!weighted || w_vals == nullptr) {
    const double y0 = y_vals[0];
    double max_abs_d = 0.0;
    for (int32_t j = 1; j < k; ++j) {
      const double ad = std::fabs(y_vals[j] - y0);
      if (ad > max_abs_d) max_abs_d = ad;
    }
    if (max_abs_d == 0.0) {
      *out_mean = y0;
      *out_var = 0.0;
      return;
    }
    const double inv_s = 1.0 / max_abs_d;
    // Kahan-compensated shifted mean in dimensionless [-1, 1] units.
    double sum_u = 0.0;
    double c_u = 0.0;
    for (int32_t j = 0; j < k; ++j) {
      const double u = (y_vals[j] - y0) * inv_s;
      const double t = u - c_u;
      const double next = sum_u + t;
      c_u = (next - sum_u) - t;
      sum_u = next;
    }
    const double mean_u = sum_u / static_cast<double>(k);
    *out_mean = y0 + mean_u * max_abs_d;

    double ss_u = 0.0;
    double c_ss = 0.0;
    double corr = 0.0;
    for (int32_t j = 0; j < k; ++j) {
      const double du = (y_vals[j] - y0) * inv_s - mean_u;
      corr += du;
      const double sq = du * du;
      const double t = sq - c_ss;
      const double next = ss_u + t;
      c_ss = (next - ss_u) - t;
      ss_u = next;
    }
    ss_u = std::max(0.0, ss_u - (corr * corr) / static_cast<double>(k));
    const double var_u = ss_u / static_cast<double>(k - 1);
    *out_var = std::max(0.0, (var_u * max_abs_d) * max_abs_d);
    return;
  }

  // Weighted path: compute normalized weights first (avoids w*y overflow at y=1e308).
  double w_max = 0.0;
  int32_t first_pos = -1;
  int32_t n_pos = 0;
  for (int32_t j = 0; j < k; ++j) {
    if (w_vals[j] > 0.0) {
      if (first_pos < 0) first_pos = j;
      ++n_pos;
      if (w_vals[j] > w_max) w_max = w_vals[j];
    }
  }
  if (n_pos == 0 || !(w_max > 0.0)) {
    IBUGComputeMoments(y_vals, nullptr, k, false, out_mean, out_var);
    return;
  }
  if (n_pos == 1) {
    *out_mean = y_vals[first_pos];
    *out_var = 0.0;
    return;
  }

  const double y0 = y_vals[first_pos];
  double max_abs_d = 0.0;
  double w1 = 0.0;
  double w2 = 0.0;
  for (int32_t j = 0; j < k; ++j) {
    if (!(w_vals[j] > 0.0)) continue;
    const double wn = w_vals[j] / w_max;
    w1 += wn;
    w2 += wn * wn;
    const double ad = std::fabs(y_vals[j] - y0);
    if (ad > max_abs_d) max_abs_d = ad;
  }
  if (max_abs_d == 0.0) {
    *out_mean = y0;
    *out_var = 0.0;
    return;
  }
  const double inv_s = 1.0 / max_abs_d;
  double wu = 0.0;
  double c_wu = 0.0;
  for (int32_t j = 0; j < k; ++j) {
    if (!(w_vals[j] > 0.0)) continue;
    const double wn = w_vals[j] / w_max;
    const double term = wn * ((y_vals[j] - y0) * inv_s);
    const double t = term - c_wu;
    const double next = wu + t;
    c_wu = (next - wu) - t;
    wu = next;
  }
  const double mean_u = wu / w1;
  *out_mean = y0 + mean_u * max_abs_d;

  const double denom = w1 - (w2 / w1);
  if (!(denom > 1e-12 * w1)) {
    *out_var = 0.0;
    return;
  }
  double wss_u = 0.0;
  double c_wss = 0.0;
  for (int32_t j = 0; j < k; ++j) {
    if (!(w_vals[j] > 0.0)) continue;
    const double wn = w_vals[j] / w_max;
    const double du = (y_vals[j] - y0) * inv_s - mean_u;
    const double term = wn * du * du;
    const double t = term - c_wss;
    const double next = wss_u + t;
    c_wss = (next - wss_u) - t;
    wss_u = next;
  }
  const double var_u = std::max(0.0, wss_u / denom);
  *out_var = std::max(0.0, (var_u * max_abs_d) * max_abs_d);
}

// Scale-invariant 1D profile-likelihood solver for (gamma >= 0, delta >= 0) minimizing
//   NLL(gamma, delta) = 0.5 * mean(log(2*pi*(gamma * raw_var[i] + delta)) + r[i]^2 / (gamma * raw_var[i] + delta))
// Takes raw residuals r[i] (not pre-squared) to avoid r^2 overflow on extreme scales (|r| ~ 1e154).
// Guarantees the returned (gamma, delta) produces exact strictly positive variance gamma*s_i^2 + delta > 0
// on every validation row, so Predict() reproduces the reported NLL identically.
inline double IBUGFitVarianceCalibration(const std::vector<double>& residuals,
                                         const std::vector<double>& raw_var,
                                         double* out_gamma,
                                         double* out_delta) {
  const size_t n = residuals.size();
  constexpr double kHalfLog2Pi = 0.91893853320467274178;
  if (n == 0) {
    *out_gamma = 1.0;
    *out_delta = 0.0;
    return std::numeric_limits<double>::quiet_NaN();
  }

  // Compute max |r| safely and scaled mean squared residual (overflow-free up to |r| ~ 1e300).
  double max_abs_r = 0.0;
  double max_raw_var = 0.0;
  double min_raw_var = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < n; ++i) {
    const double ar = std::fabs(residuals[i]);
    if (!std::isfinite(ar) || !std::isfinite(raw_var[i]) || raw_var[i] < 0.0) {
      Log::Fatal("IBUGFitVarianceCalibration: non-finite or negative input encountered.");
    }
    if (ar > max_abs_r) max_abs_r = ar;
    if (raw_var[i] > max_raw_var) max_raw_var = raw_var[i];
    if (raw_var[i] < min_raw_var) min_raw_var = raw_var[i];
  }

  // Handle degenerate zero residuals cleanly with a tiny positive variance floor.
  if (max_abs_r == 0.0) {
    const double d_floor = (max_raw_var > 0.0) ? std::max(1e-12 * max_raw_var, 1e-300) : 1e-12;
    *out_gamma = 0.0;
    *out_delta = d_floor;
    return kHalfLog2Pi + 0.5 * std::log(d_floor);
  }

  // Compute normalized squared residuals nr_i = (r_i / max_abs_r)^2 in [0, 1] and mean_nr > 0.
  const double inv_r = 1.0 / max_abs_r;
  std::vector<double> nr(n);
  double mean_nr = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double u = residuals[i] * inv_r;
    nr[i] = u * u;
    mean_nr += nr[i];
  }
  mean_nr /= static_cast<double>(n);
  const double log_sr = 2.0 * std::log(max_abs_r) + std::log(mean_nr);
  const double sr = std::exp(log_sr);
  if (!std::isfinite(sr) || !(sr > 0.0)) {
    Log::Fatal("IBUGFitVarianceCalibration: mean squared residual overflows/underflows double range.");
  }

  // Rescale nr so mean(nr) == 1.0 (dimensionless).
  const double inv_mean_nr = 1.0 / mean_nr;
  for (size_t i = 0; i < n; ++i) {
    nr[i] *= inv_mean_nr;
  }

  // Homoscedastic baseline: gamma = 0, delta = sr (exact MLE when raw_var is zero or constant).
  double best_gamma = 0.0;
  double best_delta = sr;
  double best_nll = kHalfLog2Pi + 0.5 * (log_sr + 1.0);

  // If raw_var is zero or constant across validation rows, gamma and delta are unidentifiable -> return homoscedastic.
  if (!(max_raw_var > 0.0) || (max_raw_var - min_raw_var) <= 1e-12 * max_raw_var) {
    *out_gamma = best_gamma;
    *out_delta = best_delta;
    return best_nll;
  }

  // Normalize raw_var to dimensionless nv[i] in [0, 1].
  const double inv_sv = 1.0 / max_raw_var;
  std::vector<double> nv(n);
  bool any_zero_var = false;
  double min_pos_nv = 1.0;
  for (size_t i = 0; i < n; ++i) {
    nv[i] = raw_var[i] * inv_sv;
    if (nv[i] <= 0.0) {
      any_zero_var = true;
    } else if (nv[i] < min_pos_nv) {
      min_pos_nv = nv[i];
    }
  }

  // In dimensionless units: v_tilde_i = g_tilde * (nv[i] + rho_tilde),
  // with actual gamma = g_tilde * (sr / max_raw_var) and delta = g_tilde * rho_tilde * sr.
  // Exact profile MLE: g_tilde*(rho_tilde) = mean(nr[i] / (nv[i] + rho_tilde)).
  // Notice v_i = gamma * raw_var[i] + delta = sr * g_tilde * (nv[i] + rho_tilde) is strictly > 0
  // whenever (rho_tilde > 0) or (!any_zero_var && rho_tilde == 0), matching Predict() with zero clamping!
  auto eval_rho_tilde = [&](double rho_t, double* out_g, double* out_d) -> double {
    double sum_ratio = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const double denom = nv[i] + rho_t;
      if (!(denom > 0.0)) {
        return std::numeric_limits<double>::infinity();
      }
      sum_ratio += nr[i] / denom;
    }
    const double g_t = sum_ratio / static_cast<double>(n);
    if (!std::isfinite(g_t) || !(g_t > 0.0)) {
      return std::numeric_limits<double>::infinity();
    }
    const double g_real = g_t * (sr * inv_sv);
    const double d_real = (rho_t > 0.0) ? (g_t * rho_t * sr) : 0.0;
    if (!std::isfinite(g_real) || !std::isfinite(d_real)) {
      return std::numeric_limits<double>::infinity();
    }
    // Check that actual Predict variance g_real * raw_var[i] + d_real is strictly positive on every row.
    double sum_log_v = 0.0;
    double sum_res_over_v = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const double v_real = g_real * raw_var[i] + d_real;
      if (!(v_real > 0.0) || !std::isfinite(v_real)) {
        return std::numeric_limits<double>::infinity();
      }
      sum_log_v += std::log(v_real);
      sum_res_over_v += (nr[i] * sr) / v_real;
    }
    *out_g = g_real;
    *out_d = d_real;
    return kHalfLog2Pi + 0.5 * (sum_log_v + sum_res_over_v) / static_cast<double>(n);
  };

  // Pure multiplicative candidate (rho_tilde = 0) is valid only when every validation row has raw_var > 0.
  if (!any_zero_var) {
    double g0 = 0.0;
    double d0 = 0.0;
    const double nll0 = eval_rho_tilde(0.0, &g0, &d0);
    if (nll0 < best_nll) {
      best_nll = nll0;
      best_gamma = g0;
      best_delta = d0;
    }
  }

  // Wide scale-invariant log grid spanning [min(1e-16, 1e-6*min_pos_nv), 1e6] (handles tiny rho
  // when zero raw_var rows coexist with tiny residuals, as well as near-homoscedastic regimes).
  const double log_lo = std::log(std::min(1e-16, 1e-6 * min_pos_nv));
  const double log_hi = std::log(1e6);
  constexpr int kGrid = 65;
  std::vector<double> grid_lr(kGrid);
  std::vector<double> grid_nll(kGrid);
  for (int idx = 0; idx < kGrid; ++idx) {
    const double frac = static_cast<double>(idx) / static_cast<double>(kGrid - 1);
    const double lr = log_lo + frac * (log_hi - log_lo);
    grid_lr[idx] = lr;
    double g = 0.0;
    double d = 0.0;
    const double nll = eval_rho_tilde(std::exp(lr), &g, &d);
    grid_nll[idx] = nll;
    if (nll < best_nll) {
      best_nll = nll;
      best_gamma = g;
      best_delta = d;
    }
  }

  // Refine every local minimum on the grid (including boundary endpoints) via golden-section search.
  const double step = (log_hi - log_lo) / static_cast<double>(kGrid - 1);
  constexpr double kInvPhi = 0.6180339887498948482;
  for (int idx = 0; idx < kGrid; ++idx) {
    if (!std::isfinite(grid_nll[idx])) continue;
    const bool le_left = (idx == 0) || (grid_nll[idx] <= grid_nll[idx - 1]);
    const bool le_right = (idx == kGrid - 1) || (grid_nll[idx] <= grid_nll[idx + 1]);
    if (!le_left || !le_right) continue;

    double a = (idx > 0) ? grid_lr[idx - 1] : (log_lo - 4.0 * step);
    double b = (idx + 1 < kGrid) ? grid_lr[idx + 1] : (log_hi + 4.0 * step);
    double c = b - kInvPhi * (b - a);
    double d_pt = a + kInvPhi * (b - a);
    double gc = 0.0, dc = 0.0, gd = 0.0, dd = 0.0;
    double fc = eval_rho_tilde(std::exp(c), &gc, &dc);
    double fd = eval_rho_tilde(std::exp(d_pt), &gd, &dd);
    for (int it = 0; it < 40; ++it) {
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
        fc = eval_rho_tilde(std::exp(c), &gc, &dc);
      } else {
        a = c;
        c = d_pt;
        fc = fd;
        gc = gd;
        dc = dd;
        d_pt = a + kInvPhi * (b - a);
        fd = eval_rho_tilde(std::exp(d_pt), &gd, &dd);
      }
    }
  }

  if (!std::isfinite(best_nll) || !std::isfinite(best_gamma) || !std::isfinite(best_delta)) {
    Log::Fatal("IBUGFitVarianceCalibration: failed to obtain finite calibration parameters.");
  }
  *out_gamma = best_gamma;
  *out_delta = best_delta;
  return best_nll;
}

/*!
 * \brief Native CPU & CUDA Instance-Based Uncertainty for GBDT (IBUG, Brophy et al., NeurIPS 2022).
 *
 * Stores a coordinate-compressed CSR inverted leaf index built from any trained tree ensemble's
 * training leaf assignments and computes exact leaf co-occurrence affinities, top-k neighbor
 * moments, calibrated Gaussian predictive intervals, and non-parametric empirical quantile
 * intervals on CPU or CUDA.
 *
 * Thread safety: const query methods (ComputeTopK, Predict, Calibrate) are safe to call
 * concurrently on the same IBUGIndex instance from multiple threads; callers must not destroy
 * the IBUGIndex while concurrent queries are in flight.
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

    // Validate all training leaf indices are non-negative.
    const int64_t total_entries = static_cast<int64_t>(num_train) * static_cast<int64_t>(num_trees);
    for (int64_t idx = 0; idx < total_entries; ++idx) {
      if (train_leaves[idx] < 0) {
        const int32_t row = static_cast<int32_t>(idx / num_trees);
        const int32_t tree = static_cast<int32_t>(idx % num_trees);
        Log::Fatal("IBUGIndex: negative training leaf index %d at row %d, tree %d.", train_leaves[idx], row, tree);
      }
    }

    // Coordinate-compress occupied leaf IDs per tree so total_leaves_ <= num_train * num_trees
    // even when raw leaf IDs are sparse or equal to INT32_MAX.
    // Trees whose occupied leaf IDs are dense [0, L-1] get an O(1) direct-lookup fast path;
    // sparse trees use O(log L) binary search on tree_leaf_ids_.
    tree_leaf_offset_.resize(static_cast<size_t>(num_trees) + 1, 0);
    tree_is_dense_.assign(static_cast<size_t>(num_trees), 0u);
    leaf_rows_.resize(static_cast<size_t>(total_entries));
    leaf_ptr_.push_back(0);

    std::vector<std::pair<int32_t, int32_t>> tree_pairs(static_cast<size_t>(num_train));
    int64_t row_cursor = 0;
    for (int32_t t = 0; t < num_trees; ++t) {
      for (int32_t i = 0; i < num_train; ++i) {
        tree_pairs[static_cast<size_t>(i)] = {
            train_leaves[static_cast<int64_t>(i) * num_trees + t], i};
      }
      // Sort by (leaf_id ASC, row_idx ASC) so leaf_rows_ within each leaf is ascending.
      std::sort(tree_pairs.begin(), tree_pairs.end());

      const int64_t start_leaf_idx = static_cast<int64_t>(tree_leaf_ids_.size());
      bool dense = true;
      int32_t expected_dense_id = 0;
      int32_t idx = 0;
      while (idx < num_train) {
        const int32_t lid = tree_pairs[static_cast<size_t>(idx)].first;
        if (lid != expected_dense_id) {
          dense = false;
        }
        ++expected_dense_id;
        tree_leaf_ids_.push_back(lid);
        int32_t j = idx;
        while (j < num_train && tree_pairs[static_cast<size_t>(j)].first == lid) {
          leaf_rows_[static_cast<size_t>(row_cursor++)] = tree_pairs[static_cast<size_t>(j)].second;
          ++j;
        }
        const int32_t sz = j - idx;
        leaf_ptr_.push_back(row_cursor);
        leaf_inv_size_.push_back(1.0f / static_cast<float>(sz));
        idx = j;
      }
      tree_leaf_offset_[static_cast<size_t>(t)] = start_leaf_idx;
      tree_is_dense_[static_cast<size_t>(t)] = dense ? 1u : 0u;
    }
    total_leaves_ = static_cast<int64_t>(tree_leaf_ids_.size());
    tree_leaf_offset_[static_cast<size_t>(num_trees)] = total_leaves_;
  }

  ~IBUGIndex() = default;

  int32_t num_train() const { return num_train_; }
  int32_t num_trees() const { return num_trees_; }
  int64_t total_leaves() const { return total_leaves_; }
  const std::vector<double>& train_labels() const { return train_labels_; }
  const std::vector<int64_t>& tree_leaf_offset() const { return tree_leaf_offset_; }
  const std::vector<int32_t>& tree_leaf_ids() const { return tree_leaf_ids_; }
  const std::vector<uint8_t>& tree_is_dense() const { return tree_is_dense_; }
  const std::vector<int64_t>& leaf_ptr() const { return leaf_ptr_; }
  const std::vector<int32_t>& leaf_rows() const { return leaf_rows_; }
  const std::vector<float>& leaf_inv_size() const { return leaf_inv_size_; }

  // Resolve a query leaf ID for tree t to its compressed global leaf index, or -1 if unseen.
  inline int64_t LookupLeaf(int32_t t, int32_t leaf) const {
    const int64_t off = tree_leaf_offset_[static_cast<size_t>(t)];
    const int64_t end_off = tree_leaf_offset_[static_cast<size_t>(t) + 1];
    const int64_t n_leaves = end_off - off;
    if (tree_is_dense_[static_cast<size_t>(t)] != 0u) {
      return (static_cast<int64_t>(leaf) < n_leaves) ? (off + static_cast<int64_t>(leaf)) : -1;
    }
    const int32_t* begin_ptr = tree_leaf_ids_.data() + off;
    const int32_t* end_ptr = tree_leaf_ids_.data() + end_off;
    const int32_t* it = std::lower_bound(begin_ptr, end_ptr, leaf);
    if (it == end_ptr || *it != leaf) {
      return -1;
    }
    return off + static_cast<int64_t>(it - begin_ptr);
  }

  // Resolve and validate device_mode (-1=auto, 0=CPU, 1=CUDA, 2=Metal) using native availability checks.
  static int32_t ResolveDeviceMode(int32_t device_mode, int32_t gpu_device_id) {
    if (device_mode < -1 || device_mode > 2) {
      Log::Fatal("IBUGIndex: invalid device_mode %d (expected -1=auto, 0=CPU, 1=CUDA, 2=Metal).", device_mode);
    }
    int32_t eff_mode = device_mode;
    if (eff_mode == -1) {
#ifdef USE_METAL
      if (HasMetalIBUGDevice()) {
        return 2;
      }
#endif  // USE_METAL
#ifdef USE_CUDA
      if (CudaDriverShim::MissingDriverMessage() == nullptr) {
        int count = 0;
        if (cudaGetDeviceCount(&count) == cudaSuccess && gpu_device_id >= 0 && gpu_device_id < count) {
          return 1;
        }
        (void)cudaGetLastError();
      }
#else
      (void)gpu_device_id;
#endif  // USE_CUDA
      return 0;
    }
    if (eff_mode == 2) {
#ifndef USE_METAL
      (void)gpu_device_id;
      Log::Fatal("IBUGIndex: Metal execution requested in a non-Metal build.");
#endif  // USE_METAL
    } else if (eff_mode == 1) {
#ifndef USE_CUDA
      (void)gpu_device_id;
      Log::Fatal("IBUGIndex: CUDA execution requested in a non-CUDA build.");
#endif  // USE_CUDA
    }
    return eff_mode;
  }

  // Extract exact top-k neighbors sorted by (key DESC, row_idx ASC) for every query row.
  // Keys are exact uint32_t counts in kCount mode (preserving exact ordering even above 2^24 trees)
  // and order-preserving IEEE-754 float bits in kNormalized mode.
  void ComputeTopKKeys(const int32_t* query_leaves,
                       int32_t num_query,
                       int32_t k,
                       IBUGAffinityMode affinity_mode,
                       int32_t device_mode,
                       int32_t gpu_device_id,
                       int32_t* out_rows,
                       uint32_t* out_keys) const {
    ValidateQueryInputs(query_leaves, num_query, k);
    const int32_t eff_mode = ResolveDeviceMode(device_mode, gpu_device_id);
    if (num_query == 0) {
      return;
    }
    if (eff_mode == 2) {
#ifdef USE_METAL
      ComputeTopKMetal(query_leaves, num_query, k, affinity_mode, out_rows, out_keys);
      return;
#endif  // USE_METAL
    }
    if (eff_mode == 1) {
#ifdef USE_CUDA
      ComputeTopKCUDA(query_leaves, num_query, k, affinity_mode, gpu_device_id, out_rows, out_keys);
      return;
#endif  // USE_CUDA
    }
    ComputeTopKCPU(query_leaves, num_query, k, affinity_mode, out_rows, out_keys);
  }

  // Convenience wrapper converting exact uint32_t keys to float affinities.
  void ComputeTopK(const int32_t* query_leaves,
                   int32_t num_query,
                   int32_t k,
                   IBUGAffinityMode affinity_mode,
                   int32_t device_mode,
                   int32_t gpu_device_id,
                   int32_t* out_rows,
                   float* out_affs) const {
    if (num_query == 0) {
      ValidateQueryInputs(query_leaves, num_query, k);
      return;
    }
    const size_t total = static_cast<size_t>(num_query) * static_cast<size_t>(k);
    std::vector<uint32_t> keys(total);
    ComputeTopKKeys(query_leaves, num_query, k, affinity_mode, device_mode, gpu_device_id, out_rows, keys.data());
    if (affinity_mode == IBUGAffinityMode::kNormalized) {
      for (size_t i = 0; i < total; ++i) {
        out_affs[i] = IBUGOrderedKeyToFloat(keys[i]);
      }
    } else {
      for (size_t i = 0; i < total; ++i) {
        out_affs[i] = static_cast<float>(keys[i]);
      }
    }
  }

  // Full prediction: computes predictive mean, calibrated variance, optional raw knn moments,
  // and optional symmetric (1 - alpha) Gaussian or empirical quantile intervals.
  // Processes large query batches in chunks to bound peak temporary memory.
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
               int32_t device_mode,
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
      if (!std::isfinite(alpha) || !(alpha > 0.0 && alpha < 1.0) || !(0.5 * alpha > 0.0)) {
        Log::Fatal("IBUGIndex::Predict: alpha must be finite and strictly in (0, 1) with non-zero alpha/2, got %g.",
                   alpha);
      }
    }
    ValidateQueryInputs(query_leaves, num_query, k);
    const int32_t eff_mode = ResolveDeviceMode(device_mode, gpu_device_id);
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

    const double z_gauss =
        (want_intervals && interval_mode == IBUGIntervalMode::kGaussian) ? DistNormalInvSF(0.5 * alpha) : 0.0;

#ifdef USE_METAL
    if (eff_mode == 2) {
      PredictMetal(query_leaves, point_preds, num_query, k, affinity_mode, weighted, gamma, delta, alpha,
                   interval_mode, z_gauss, out_mean, out_var, out_knn_mean, out_knn_var, out_lower, out_upper);
      return;
    }
#endif  // USE_METAL

    // Bound top-k buffer to ~64 MiB per chunk (at least 1 row).
    constexpr size_t kMaxChunkBytes = 64ULL * 1024ULL * 1024ULL;
    const size_t bytes_per_row = static_cast<size_t>(k) * (sizeof(int32_t) + sizeof(uint32_t));
    const int32_t chunk_size =
        static_cast<int32_t>(std::max<size_t>(1, std::min<size_t>(static_cast<size_t>(num_query),
                                                                   kMaxChunkBytes / std::max<size_t>(1, bytes_per_row))));

    std::vector<int32_t> topk_rows(static_cast<size_t>(chunk_size) * static_cast<size_t>(k));
    std::vector<uint32_t> topk_keys(static_cast<size_t>(chunk_size) * static_cast<size_t>(k));

    for (int64_t q0 = 0; q0 < static_cast<int64_t>(num_query); q0 += chunk_size) {
      const int32_t b = static_cast<int32_t>(std::min<int64_t>(chunk_size, static_cast<int64_t>(num_query) - q0));
      ComputeTopKKeys(query_leaves + q0 * static_cast<int64_t>(num_trees_), b, k, affinity_mode,
                      eff_mode, gpu_device_id, topk_rows.data(), topk_keys.data());

      const int n_threads = std::min(OMP_NUM_THREADS(), std::max(1, b));
      (void)n_threads;
      OMP_INIT_EX();
      #pragma omp parallel num_threads(n_threads) if (b >= 64)
      {
        OMP_LOOP_EX_BEGIN();
        std::vector<double> y_buf(static_cast<size_t>(k));
        std::vector<double> w_buf(static_cast<size_t>(k));
        std::vector<std::pair<double, double>> yw_buf;
        if (want_intervals && interval_mode == IBUGIntervalMode::kEmpirical) {
          yw_buf.resize(static_cast<size_t>(k));
        }
        #pragma omp for schedule(static)
        for (int32_t qi = 0; qi < b; ++qi) {
          const int64_t q = q0 + qi;
          const size_t base = static_cast<size_t>(qi) * static_cast<size_t>(k);
          for (int32_t j = 0; j < k; ++j) {
            y_buf[static_cast<size_t>(j)] =
                train_labels_[static_cast<size_t>(topk_rows[base + static_cast<size_t>(j)])];
            const uint32_t key = topk_keys[base + static_cast<size_t>(j)];
            w_buf[static_cast<size_t>(j)] = (affinity_mode == IBUGAffinityMode::kNormalized)
                                                ? static_cast<double>(IBUGOrderedKeyToFloat(key))
                                                : static_cast<double>(key);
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
                        [](const std::pair<double, double>& a, const std::pair<double, double>& b_pair) {
                          return a.first < b_pair.first;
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
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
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
                 int32_t device_mode,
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

    const int32_t eff_mode = ResolveDeviceMode(device_mode, gpu_device_id);
    ValidateQueryInputs(val_leaves, num_val, k_max);
#ifdef USE_METAL
    if (eff_mode == 2) {
      CalibrateMetal(val_leaves, val_labels, val_point_preds, num_val, ks, k_max, affinity_mode, weighted,
                     use_point_preds, out_best_k, out_best_gamma, out_best_delta, out_best_nll);
      return;
    }
#endif  // USE_METAL

    std::vector<int32_t> topk_rows(static_cast<size_t>(num_val) * static_cast<size_t>(k_max));
    std::vector<uint32_t> topk_keys(static_cast<size_t>(num_val) * static_cast<size_t>(k_max));
    ComputeTopKKeys(val_leaves, num_val, k_max, affinity_mode, eff_mode, gpu_device_id,
                    topk_rows.data(), topk_keys.data());

    bool found_valid = false;
    int32_t best_k = ks[0];
    double best_gamma = 1.0;
    double best_delta = 0.0;
    double best_nll = std::numeric_limits<double>::infinity();

    std::vector<double> residuals(static_cast<size_t>(num_val));
    std::vector<double> raw_var(static_cast<size_t>(num_val));

    for (int32_t kc : ks) {
      const int n_threads = std::min(OMP_NUM_THREADS(), std::max(1, num_val));
      (void)n_threads;
      OMP_INIT_EX();
      #pragma omp parallel num_threads(n_threads) if (num_val >= 64)
      {
        OMP_LOOP_EX_BEGIN();
        std::vector<double> y_buf(static_cast<size_t>(kc));
        std::vector<double> w_buf(static_cast<size_t>(kc));
        #pragma omp for schedule(static)
        for (int32_t q = 0; q < num_val; ++q) {
          const size_t base = static_cast<size_t>(q) * static_cast<size_t>(k_max);
          for (int32_t j = 0; j < kc; ++j) {
            y_buf[static_cast<size_t>(j)] =
                train_labels_[static_cast<size_t>(topk_rows[base + static_cast<size_t>(j)])];
            const uint32_t key = topk_keys[base + static_cast<size_t>(j)];
            w_buf[static_cast<size_t>(j)] = (affinity_mode == IBUGAffinityMode::kNormalized)
                                                ? static_cast<double>(IBUGOrderedKeyToFloat(key))
                                                : static_cast<double>(key);
          }
          double km = 0.0;
          double kv = 0.0;
          IBUGComputeMoments(y_buf.data(), weighted ? w_buf.data() : nullptr, kc, weighted, &km, &kv);
          const double mu = use_point_preds ? val_point_preds[q] : km;
          residuals[static_cast<size_t>(q)] = val_labels[q] - mu;
          raw_var[static_cast<size_t>(q)] = kv;
        }
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();

      double g = 1.0;
      double d = 0.0;
      const double nll = IBUGFitVarianceCalibration(residuals, raw_var, &g, &d);
      if (std::isfinite(nll) && (!found_valid || nll < best_nll)) {
        found_valid = true;
        best_nll = nll;
        best_k = kc;
        best_gamma = g;
        best_delta = d;
      }
    }

    if (!found_valid) {
      Log::Fatal("IBUGIndex::Calibrate: no candidate k yielded a finite calibration NLL.");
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
                      uint32_t* out_keys) const {
    const int32_t n_tr = num_train_;
    const int32_t n_trees = num_trees_;
    const int n_threads = std::min(OMP_NUM_THREADS(), std::max(1, num_query));
    (void)n_threads;

    OMP_INIT_EX();
    #pragma omp parallel num_threads(n_threads) if (num_query >= 8)
    {
      OMP_LOOP_EX_BEGIN();
      std::vector<uint32_t> counts;
      std::vector<float> scores;
      std::vector<int32_t> touched;
      std::vector<int32_t> hist;
      std::vector<int32_t> eq_rows;
      std::vector<std::pair<uint32_t, int32_t>> cand;
      if (affinity_mode == IBUGAffinityMode::kCount) {
        counts.assign(static_cast<size_t>(n_tr), 0u);
        hist.resize(static_cast<size_t>(n_trees) + 1, 0);
      } else {
        scores.assign(static_cast<size_t>(n_tr), 0.0f);
      }
      touched.reserve(static_cast<size_t>(std::min<int32_t>(n_tr, 4096)));

      auto cmp_desc = [](const std::pair<uint32_t, int32_t>& a, const std::pair<uint32_t, int32_t>& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
      };

      #pragma omp for schedule(dynamic, 4)
      for (int32_t q = 0; q < num_query; ++q) {
        const int32_t* q_row = query_leaves + static_cast<int64_t>(q) * n_trees;
        touched.clear();
        int32_t* dst_r = out_rows + static_cast<int64_t>(q) * k;
        uint32_t* dst_k = out_keys + static_cast<int64_t>(q) * k;

        if (affinity_mode == IBUGAffinityMode::kCount) {
          for (int32_t t = 0; t < n_trees; ++t) {
            const int64_t gid = LookupLeaf(t, q_row[t]);
            if (gid < 0) {
              continue;
            }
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

          const int32_t n_touched = static_cast<int32_t>(touched.size());
          int32_t out_pos = 0;
          if (n_touched >= k) {
            std::fill(hist.begin(), hist.end(), 0);
            for (int32_t r : touched) {
              hist[counts[static_cast<size_t>(r)]] += 1;
            }
            int32_t acc = 0;
            uint32_t tau = 0u;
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
            eq_rows.clear();
            for (int32_t r : touched) {
              const uint32_t c = counts[static_cast<size_t>(r)];
              if (c > tau) {
                cand.emplace_back(c, r);
              } else if (c == tau) {
                eq_rows.push_back(r);
              }
            }
            if (static_cast<int32_t>(eq_rows.size()) > need_eq) {
              std::nth_element(eq_rows.begin(), eq_rows.begin() + need_eq, eq_rows.end());
              eq_rows.resize(static_cast<size_t>(need_eq));
            }
            for (int32_t r : eq_rows) {
              cand.emplace_back(tau, r);
            }
            std::sort(cand.begin(), cand.end(), cmp_desc);
            for (int32_t j = 0; j < k; ++j) {
              dst_r[j] = cand[static_cast<size_t>(j)].second;
              dst_k[j] = cand[static_cast<size_t>(j)].first;
            }
            out_pos = k;
          } else {
            cand.clear();
            cand.reserve(static_cast<size_t>(n_touched));
            for (int32_t r : touched) {
              cand.emplace_back(counts[static_cast<size_t>(r)], r);
            }
            std::sort(cand.begin(), cand.end(), cmp_desc);
            for (const auto& pr : cand) {
              dst_r[out_pos] = pr.second;
              dst_k[out_pos] = pr.first;
              ++out_pos;
            }
            for (int32_t r = 0; r < n_tr && out_pos < k; ++r) {
              if (counts[static_cast<size_t>(r)] == 0u) {
                dst_r[out_pos] = r;
                dst_k[out_pos] = 0u;
                ++out_pos;
              }
            }
          }
          for (int32_t r : touched) {
            counts[static_cast<size_t>(r)] = 0u;
          }
        } else {
          // Normalized proximity mode: exact tree-order float accumulation (bit-identical to GPU).
          for (int32_t t = 0; t < n_trees; ++t) {
            const int64_t gid = LookupLeaf(t, q_row[t]);
            if (gid < 0) {
              continue;
            }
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
            cand.emplace_back(IBUGFloatToOrderedKey(scores[static_cast<size_t>(r)]), r);
          }
          int32_t out_pos = 0;
          if (static_cast<int32_t>(cand.size()) > k) {
            std::nth_element(cand.begin(), cand.begin() + k, cand.end(), cmp_desc);
            cand.resize(static_cast<size_t>(k));
          }
          std::sort(cand.begin(), cand.end(), cmp_desc);
          for (const auto& pr : cand) {
            dst_r[out_pos] = pr.second;
            dst_k[out_pos] = pr.first;
            ++out_pos;
          }
          for (int32_t r = 0; r < n_tr && out_pos < k; ++r) {
            if (scores[static_cast<size_t>(r)] == 0.0f) {
              dst_r[out_pos] = r;
              dst_k[out_pos] = 0u;
              ++out_pos;
            }
          }
          for (int32_t r : touched) {
            scores[static_cast<size_t>(r)] = 0.0f;
          }
        }
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }

#ifdef USE_CUDA
  void ComputeTopKCUDA(const int32_t* query_leaves,
                       int32_t num_query,
                       int32_t k,
                       IBUGAffinityMode affinity_mode,
                       int32_t gpu_device_id,
                       int32_t* out_rows,
                       uint32_t* out_keys) const;
  mutable std::mutex cuda_cache_mutex_;
  mutable std::shared_ptr<const CUDABufferIBUG> cuda_cache_;
#endif  // USE_CUDA
#ifdef USE_METAL
  static bool HasMetalIBUGDevice();
  void ComputeTopKMetal(const int32_t* query_leaves,
                        int32_t num_query,
                        int32_t k,
                        IBUGAffinityMode affinity_mode,
                        int32_t* out_rows,
                        uint32_t* out_keys) const;
  void PredictMetal(const int32_t* query_leaves,
                    const double* point_preds,
                    int32_t num_query,
                    int32_t k,
                    IBUGAffinityMode affinity_mode,
                    bool weighted,
                    double gamma,
                    double delta,
                    double alpha,
                    IBUGIntervalMode interval_mode,
                    double z_gauss,
                    double* out_mean,
                    double* out_var,
                    double* out_knn_mean,
                    double* out_knn_var,
                    double* out_lower,
                    double* out_upper) const;
  void CalibrateMetal(const int32_t* val_leaves,
                      const double* val_labels,
                      const double* val_point_preds,
                      int32_t num_val,
                      const std::vector<int32_t>& ks,
                      int32_t k_max,
                      IBUGAffinityMode affinity_mode,
                      bool weighted,
                      bool use_point_preds,
                      int32_t* out_best_k,
                      double* out_best_gamma,
                      double* out_best_delta,
                      double* out_best_nll) const;
  mutable std::mutex metal_cache_mutex_;
  mutable std::shared_ptr<const MetalBufferIBUG> metal_cache_;
#endif  // USE_METAL

  int32_t num_train_ = 0;
  int32_t num_trees_ = 0;
  int64_t total_leaves_ = 0;
  std::vector<double> train_labels_;
  std::vector<int64_t> tree_leaf_offset_;
  std::vector<int32_t> tree_leaf_ids_;
  std::vector<uint8_t> tree_is_dense_;
  std::vector<int64_t> leaf_ptr_;
  std::vector<int32_t> leaf_rows_;
  std::vector<float> leaf_inv_size_;
};

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_IBUG_HPP_
