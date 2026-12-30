/*!
 * Copyright (c) 2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include "linear_leaf_solver.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace Falcata {

namespace LinearLeafSolver {

namespace {

constexpr int kStackMaxDim = 32;
// Weak unit-Hessian Bayesian prior strength (half of one unit-information
// observation in standardized feature units) applied only to non-fixed-Hessian
// objectives to prevent catastrophic slope blowup when Hessians collapse onto
// a few dominant rows, while vanishing as O(1/N) on large well-conditioned leaves.
constexpr double kUnitHessianPrior = 0.5;
// 2 * Phi^{-1}(0.9): converts 10th-to-90th percentile span to std for N(0, 1).
constexpr double kP10P90ToStd = 2.5631031310892007;

double ComputeRobustScale(const Dataset* train_data, int inner_feat) {
  if (train_data == nullptr || inner_feat < 0) {
    return 1.0;
  }
  const BinMapper* bm = train_data->FeatureBinMapper(inner_feat);
  if (bm == nullptr || bm->bin_type() != BinType::NumericalBin) {
    return 1.0;
  }
  const int valid_nb =
      (bm->missing_type() == MissingType::NaN) ? (bm->num_bin() - 1) : bm->num_bin();
  const auto& bounds = bm->bin_upper_bound();
  const double vmin = bm->min_val();
  const double vmax = bm->max_val();
  const bool finite_range = std::isfinite(vmin) && std::isfinite(vmax) && vmax > vmin;

  if (valid_nb >= 2) {
    // Collect representative values of populated bins within [vmin, vmax],
    // skipping any artificial zero bin created outside the observed range by
    // FindBinWithZeroAsOneBin().
    double reps_stack[256];
    std::vector<double> reps_heap;
    double* reps = reps_stack;
    if (valid_nb > 256) {
      reps_heap.resize(static_cast<size_t>(valid_nb));
      reps = reps_heap.data();
    }
    int num_reps = 0;
    for (int b = 0; b < valid_nb; ++b) {
      const double raw_lo = (b == 0) ? vmin : bounds[static_cast<size_t>(b - 1)];
      const double raw_hi = (b < static_cast<int>(bounds.size())) ? bounds[static_cast<size_t>(b)] : vmax;
      if (finite_range) {
        if (std::isfinite(raw_hi) && raw_hi < vmin) {
          continue;
        }
        if (b > 0 && std::isfinite(raw_lo) && raw_lo > vmax) {
          continue;
        }
        const double lo = std::isfinite(raw_lo) ? std::max(vmin, raw_lo) : vmin;
        const double hi = std::isfinite(raw_hi) ? std::min(vmax, raw_hi) : vmax;
        if (hi < lo) {
          continue;
        }
        reps[num_reps++] = 0.5 * (lo + hi);
      } else {
        const double v = bm->BinRepresentativeValue(static_cast<uint32_t>(b));
        if (std::isfinite(v)) {
          reps[num_reps++] = v;
        }
      }
    }
    if (num_reps >= 4) {
      const int lo_idx = num_reps / 10;
      const int hi_idx = std::min(num_reps - 1, (9 * num_reps) / 10);
      if (hi_idx > lo_idx) {
        const double span = reps[hi_idx] - reps[lo_idx];
        if (std::isfinite(span) && span > 0.0) {
          const double s = span / kP10P90ToStd;
          if (std::isfinite(s) && s > 0.0) {
            return s;
          }
        }
      }
    }
  }
  // Covers single numerical bin (e.g. max_bin=2 with NaNs) and small valid_nb.
  if (finite_range) {
    const double s = (vmax - vmin) / kP10P90ToStd;
    if (std::isfinite(s) && s > 0.0) {
      return s;
    }
  }
  if (valid_nb >= 2) {
    double lo = std::numeric_limits<double>::infinity();
    double hi = -std::numeric_limits<double>::infinity();
    for (int b = 0; b < valid_nb - 1 && b < static_cast<int>(bounds.size()); ++b) {
      const double v = bounds[static_cast<size_t>(b)];
      if (std::isfinite(v)) {
        lo = std::min(lo, v);
        hi = std::max(hi, v);
      }
    }
    if (std::isfinite(lo) && std::isfinite(hi) && hi > lo) {
      const double s = (hi - lo) / kP10P90ToStd;
      if (std::isfinite(s) && s > 0.0) {
        return s;
      }
    }
  }
  return 1.0;
}

double SafeEuclideanNorm(int n, const double* v) {
  double max_abs = 0.0;
  for (int i = 0; i < n; ++i) {
    const double a = std::abs(v[i]);
    if (!std::isfinite(a)) {
      return std::numeric_limits<double>::infinity();
    }
    if (a > max_abs) {
      max_abs = a;
    }
  }
  if (max_abs == 0.0) {
    return 0.0;
  }
  double sq = 0.0;
  for (int i = 0; i < n; ++i) {
    const double t = v[i] / max_abs;
    sq += t * t;
  }
  return max_abs * std::sqrt(sq);
}

bool SolveStabilizedNormalEquations(int num_feat,
                                    const double* xthx,
                                    const double* xtg,
                                    const std::vector<int>& features_inner,
                                    const Dataset* train_data,
                                    double lambda,
                                    bool is_refit,
                                    const SolveOptions& options,
                                    double* out_coeffs) {
  const int n = num_feat + 1;
  if (!std::isfinite(lambda) || lambda < 0.0) {
    std::fill(out_coeffs, out_coeffs + n, 0.0);
    return false;
  }
  const double max_step =
      (std::isfinite(options.max_delta_step) && options.max_delta_step > 0.0)
          ? options.max_delta_step
          : 0.0;

  // Fixed-Hessian objectives (e.g. L2 regression, even with weights or GOSS)
  // without an active step cap keep the exact unperturbed ridge equations.
  if (!options.use_hessian_prior && max_step == 0.0) {
    return SolveNormalEquations(n, xthx, xtg, lambda, out_coeffs);
  }

  auto fallback_uncentered = [&]() -> bool {
    // When a step cap is active, never return an uncapped linear fit from a
    // degenerate or indefinite fallback; returning false falls back to the
    // already-capped constant tree->LeafOutput(leaf).
    if (max_step > 0.0) {
      std::fill(out_coeffs, out_coeffs + n, 0.0);
      return false;
    }
    return SolveNormalEquations(n, xthx, xtg, lambda, out_coeffs);
  };

  const size_t dim = static_cast<size_t>(n);
  const size_t tri_len = dim * (dim + 1) / 2;
  // Validate finiteness of the full input system before forming the Schur complement.
  for (size_t k = 0; k < tri_len; ++k) {
    if (!std::isfinite(xthx[k])) {
      std::fill(out_coeffs, out_coeffs + n, 0.0);
      return false;
    }
  }
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(xtg[i])) {
      std::fill(out_coeffs, out_coeffs + n, 0.0);
      return false;
    }
  }

  const double hl = xthx[tri_len - 1];
  const double gl = xtg[num_feat];

  // An all-zero system (e.g. a zero-weight leaf on refit) has exact zero update,
  // which satisfies any step cap and avoids double-applying refit decay in the
  // failure fallback.
  if (hl == 0.0 && gl == 0.0) {
    bool all_zero = true;
    for (size_t k = 0; k < tri_len; ++k) {
      if (xthx[k] != 0.0) {
        all_zero = false;
        break;
      }
    }
    if (all_zero) {
      for (int i = 0; i < n; ++i) {
        if (xtg[i] != 0.0) {
          all_zero = false;
          break;
        }
      }
    }
    if (all_zero) {
      std::fill(out_coeffs, out_coeffs + n, 0.0);
      return true;
    }
  }

  // Non-refit leaves whose complete-row Hessian dropped below min_sum_hessian
  // (e.g. after excluding rows with NaNs in branch features) fall back to the
  // full-leaf constant output tree->LeafOutput(leaf).
  const double min_h =
      (std::isfinite(options.min_sum_hessian) && options.min_sum_hessian > 0.0)
          ? options.min_sum_hessian
          : 0.0;
  if (!is_refit && options.use_hessian_prior && min_h > 0.0 && hl < min_h) {
    std::fill(out_coeffs, out_coeffs + n, 0.0);
    return false;
  }

  if (num_feat == 0) {
    if (!SolveNormalEquations(1, xthx, xtg, lambda, out_coeffs)) {
      return false;
    }
    if (max_step > 0.0) {
      out_coeffs[0] = std::max(-max_step, std::min(max_step, out_coeffs[0]));
    }
    return true;
  }

  // Non-positive total Hessian (e.g. saturated zero-Hessian leaf with nonzero
  // gradient, or custom indefinite objective).
  if (!(hl > 0.0)) {
    return fallback_uncentered();
  }

  double mu_stack[kStackMaxDim];
  double inv_s_stack[kStackMaxDim];
  double g_tilde_stack[kStackMaxDim];
  double eq_stack[kStackMaxDim];
  double gamma_stack[kStackMaxDim];
  double s_tilde_stack[kStackMaxDim * (kStackMaxDim + 1) / 2];
  uint8_t dropped_stack[kStackMaxDim];

  std::vector<double> mu_heap;
  std::vector<double> inv_s_heap;
  std::vector<double> g_tilde_heap;
  std::vector<double> eq_heap;
  std::vector<double> gamma_heap;
  std::vector<double> s_tilde_heap;
  std::vector<uint8_t> dropped_heap;

  double* mu = mu_stack;
  double* inv_s = inv_s_stack;
  double* g_tilde = g_tilde_stack;
  double* eq = eq_stack;
  double* gamma = gamma_stack;
  double* s_tilde = s_tilde_stack;
  uint8_t* dropped = dropped_stack;
  const size_t p_dim = static_cast<size_t>(num_feat);
  const size_t p_tri = p_dim * (p_dim + 1) / 2;
  if (num_feat > kStackMaxDim) {
    mu_heap.resize(p_dim);
    inv_s_heap.resize(p_dim);
    g_tilde_heap.resize(p_dim);
    eq_heap.resize(p_dim);
    gamma_heap.resize(p_dim);
    s_tilde_heap.resize(p_tri);
    dropped_heap.resize(p_dim);
    mu = mu_heap.data();
    inv_s = inv_s_heap.data();
    g_tilde = g_tilde_heap.data();
    eq = eq_heap.data();
    gamma = gamma_heap.data();
    s_tilde = s_tilde_heap.data();
    dropped = dropped_heap.data();
  }

  // Compute Hessian-weighted feature means and robust global scales.
  for (int i = 0; i < num_feat; ++i) {
    const size_t row_off = static_cast<size_t>(i) * dim - static_cast<size_t>(i) * (i - 1) / 2;
    const double xh1 = xthx[row_off + static_cast<size_t>(num_feat - i)];
    mu[i] = xh1 / hl;
    if (!std::isfinite(mu[i])) {
      return fallback_uncentered();
    }
    const int inner_feat = features_inner[static_cast<size_t>(i)];
    const double s =
        (options.feature_scales != nullptr && inner_feat >= 0 &&
         inner_feat < options.num_feature_scales)
            ? options.feature_scales[inner_feat]
            : ComputeRobustScale(train_data, inner_feat);
    const double inv = 1.0 / s;
    const double inv_sq = inv * inv;
    if (!std::isfinite(inv) || !std::isfinite(inv_sq) || !(inv > 0.0)) {
      return fallback_uncentered();
    }
    inv_s[i] = inv;
    dropped[i] = 0;
  }

  const double eff_cnt = std::max(static_cast<double>(options.leaf_count), static_cast<double>(n));
  const double leaf_mean_h = hl / eff_cnt;
  const double tree_h =
      (std::isfinite(options.tree_mean_h) && options.tree_mean_h > 0.0) ? options.tree_mean_h : 0.0;
  const double h_unit = std::max(leaf_mean_h, tree_h);
  const double prior_ridge = options.use_hessian_prior ? (kUnitHessianPrior * h_unit) : 0.0;

  // First inspect diagonal Schur entries to distinguish:
  //   (a) genuinely negative curvature (custom indefinite Hessians) -> fallback,
  //   (b) constant-in-leaf or catastrophically cancelled variance -> drop feature slope,
  //   (c) positive curvature -> standardize & regularize.
  // Scale tolerance with eff_cnt * eps so summation rounding on 10^5-10^6 row
  // constant-in-leaf features drops only that feature rather than mimicking
  // negative curvature.
  const double rel_cancel_tol =
      std::max(1e-12, 32.0 * eff_cnt * std::numeric_limits<double>::epsilon());
  for (int i = 0; i < num_feat; ++i) {
    const size_t row_off = static_cast<size_t>(i) * dim - static_cast<size_t>(i) * (i - 1) / 2;
    const double xthx_ii = xthx[row_off];
    const double s_ii = xthx_ii - hl * mu[i] * mu[i];
    if (!std::isfinite(s_ii)) {
      return fallback_uncentered();
    }
    const double cancel_tol = rel_cancel_tol * std::abs(xthx_ii);
    if (s_ii < -cancel_tol) {
      // Materially negative curvature (custom objective with negative Hessians).
      return fallback_uncentered();
    }
    if (s_ii <= cancel_tol) {
      // Constant feature in this leaf or variance lost to large-offset cancellation.
      dropped[i] = 1;
    }
  }

  // Build standardized centered Schur complement:
  //   S_tilde[i,j] = (XtHX[i,j] - H_L * mu[i] * mu[j]) * inv_s[i] * inv_s[j]
  //   g_tilde[i]   = (Xtg[i]    - G_L * mu[i])         * inv_s[i]
  // with diagonal ridge lambda * inv_s[i]^2 + prior_ridge.
  size_t s_idx = 0;
  for (int i = 0; i < num_feat; ++i) {
    const size_t row_off = static_cast<size_t>(i) * dim - static_cast<size_t>(i) * (i - 1) / 2;
    if (dropped[i]) {
      g_tilde[i] = 0.0;
      eq[i] = 1.0;
      for (int j = i; j < num_feat; ++j) {
        s_tilde[s_idx++] = (i == j) ? 1.0 : 0.0;
      }
      continue;
    }
    const double bt = (xtg[i] - gl * mu[i]) * inv_s[i];
    if (!std::isfinite(bt)) {
      return fallback_uncentered();
    }
    g_tilde[i] = bt;
    for (int j = i; j < num_feat; ++j) {
      if (dropped[j]) {
        s_tilde[s_idx++] = 0.0;
        continue;
      }
      const double s_ij = xthx[row_off + static_cast<size_t>(j - i)] - hl * mu[i] * mu[j];
      double val = (s_ij * inv_s[i]) * inv_s[j];
      if (i == j) {
        val += lambda * (inv_s[i] * inv_s[i]) + prior_ridge;
        if (!std::isfinite(val) || !(val > 0.0)) {
          return fallback_uncentered();
        }
        eq[i] = 1.0 / std::sqrt(val);
        if (!std::isfinite(eq[i]) || !(eq[i] > 0.0)) {
          return fallback_uncentered();
        }
      }
      if (!std::isfinite(val)) {
        return fallback_uncentered();
      }
      s_tilde[s_idx++] = val;
    }
  }

  // Jacobi diagonal equilibration so every penalized diagonal is 1.0 before
  // full-pivoting LU rank detection. Prevents a large lambda * inv_s[i]^2 on a
  // tiny-scale feature from inflating max_pivot and zeroing unrelated features.
  s_idx = 0;
  for (int i = 0; i < num_feat; ++i) {
    g_tilde[i] *= eq[i];
    if (!std::isfinite(g_tilde[i])) {
      return fallback_uncentered();
    }
    for (int j = i; j < num_feat; ++j) {
      double v = (s_tilde[s_idx] * eq[i]) * eq[j];
      if (i == j) {
        v = 1.0;
      }
      if (!std::isfinite(v)) {
        return fallback_uncentered();
      }
      s_tilde[s_idx++] = v;
    }
  }

  // Pass lambda=0.0 because all diagonal ridge terms have already been added.
  if (!SolveNormalEquations(num_feat, s_tilde, g_tilde, 0.0, gamma)) {
    std::fill(out_coeffs, out_coeffs + n, 0.0);
    return false;
  }
  for (int i = 0; i < num_feat; ++i) {
    gamma[i] = dropped[i] ? 0.0 : (gamma[i] * eq[i]);
    if (!std::isfinite(gamma[i])) {
      std::fill(out_coeffs, out_coeffs + n, 0.0);
      return false;
    }
  }

  double c0 = -gl / hl;
  if (!std::isfinite(c0)) {
    std::fill(out_coeffs, out_coeffs + n, 0.0);
    return false;
  }
  if (max_step > 0.0) {
    c0 = std::max(-max_step, std::min(max_step, c0));
    const double norm_gamma = SafeEuclideanNorm(num_feat, gamma);
    if (!std::isfinite(norm_gamma)) {
      std::fill(out_coeffs, out_coeffs + n, 0.0);
      return false;
    }
    if (norm_gamma > max_step) {
      const double scale = max_step / norm_gamma;
      for (int i = 0; i < num_feat; ++i) {
        gamma[i] *= scale;
      }
    }
  }

  const double lr =
      (std::isfinite(options.learning_rate) && options.learning_rate > 0.0)
          ? options.learning_rate
          : 1.0;
  double c_raw = c0;
  for (int i = 0; i < num_feat; ++i) {
    double beta_i = gamma[i] * inv_s[i];
    if (!std::isfinite(beta_i)) {
      std::fill(out_coeffs, out_coeffs + n, 0.0);
      return false;
    }
    // Non-refit storage prunes slopes within [-kZeroThreshold, kZeroThreshold],
    // and Tree::Shrinkage(lr) subsequently rounds beta_i * lr within the same
    // threshold to zero; reconstruct the intercept using only slopes that
    // survive both so huge feature means cannot leave an uncompensated offset.
    if (!is_refit &&
        ((beta_i >= -kZeroThreshold && beta_i <= kZeroThreshold) ||
         (beta_i * lr >= -kZeroThreshold && beta_i * lr <= kZeroThreshold))) {
      beta_i = 0.0;
    }
    out_coeffs[i] = beta_i;
    if (beta_i != 0.0) {
      c_raw -= mu[i] * beta_i;
    }
  }
  if (!std::isfinite(c_raw)) {
    std::fill(out_coeffs, out_coeffs + n, 0.0);
    return false;
  }
  out_coeffs[num_feat] = c_raw;
  return true;
}

}  // namespace

double FeatureRobustScale(const Dataset* train_data, int inner_feat) {
  return ComputeRobustScale(train_data, inner_feat);
}

void ComputeFeatureRobustScales(const Dataset* train_data, std::vector<double>* out_scales) {
  if (out_scales == nullptr) {
    return;
  }
  if (train_data == nullptr) {
    out_scales->clear();
    return;
  }
  const int nf = train_data->num_features();
  out_scales->assign(static_cast<size_t>(nf), 1.0);
  for (int f = 0; f < nf; ++f) {
    (*out_scales)[static_cast<size_t>(f)] = ComputeRobustScale(train_data, f);
  }
}

bool SolveNormalEquations(int n, const double* xthx, const double* xtg,
                          double lambda, double* out_coeffs) {
  if (n <= 0) {
    return false;
  }
  if (!std::isfinite(lambda)) {
    std::fill(out_coeffs, out_coeffs + n, 0.0);
    return false;
  }

  double work_stack[kStackMaxDim * kStackMaxDim + kStackMaxDim];
  int perm_stack[2 * kStackMaxDim];
  std::vector<double> work_heap;
  std::vector<int> perm_heap;

  const size_t dim = static_cast<size_t>(n);
  double* lu = nullptr;
  double* c = nullptr;
  int* row_perm = nullptr;
  int* col_perm = nullptr;

  if (n > kStackMaxDim) {
    work_heap.resize(dim * dim + dim);
    perm_heap.resize(2 * dim);
    lu = work_heap.data();
    c = lu + dim * dim;
    row_perm = perm_heap.data();
    col_perm = row_perm + dim;
  } else {
    lu = work_stack;
    c = work_stack + dim * dim;
    row_perm = perm_stack;
    col_perm = perm_stack + dim;
  }

  // Unpack symmetric upper triangle into a dense column-major matrix
  // lu[col * dim + row] and add ridge penalty lambda to feature diagonals
  // (0 .. n-2; n-1 is the intercept). Validate finiteness of all inputs.
  size_t tri_idx = 0;
  for (int i = 0; i < n; ++i) {
    for (int j = i; j < n; ++j) {
      double val = xthx[tri_idx++];
      if (i == j && i < n - 1) {
        val += lambda;
      }
      if (!std::isfinite(val)) {
        std::fill(out_coeffs, out_coeffs + n, 0.0);
        return false;
      }
      lu[static_cast<size_t>(j) * dim + static_cast<size_t>(i)] = val;
      lu[static_cast<size_t>(i) * dim + static_cast<size_t>(j)] = val;
    }
    if (!std::isfinite(xtg[i])) {
      std::fill(out_coeffs, out_coeffs + n, 0.0);
      return false;
    }
    row_perm[i] = i;
    col_perm[i] = i;
  }

  // Full-pivoting LU factorization: P * A * Q = L * U.
  int nonzero_pivots = n;
  double max_pivot = 0.0;
  for (int k = 0; k < n; ++k) {
    // Column-major scan matches Eigen::FullPivLU tie-break order.
    int piv_r = k;
    int piv_c = k;
    double max_abs = 0.0;
    for (int j = k; j < n; ++j) {
      const double* col_j = lu + static_cast<size_t>(j) * dim;
      for (int i = k; i < n; ++i) {
        const double a = std::abs(col_j[i]);
        if (a > max_abs) {
          max_abs = a;
          piv_r = i;
          piv_c = j;
        }
      }
    }

    if (max_abs == 0.0) {
      nonzero_pivots = k;
      break;
    }
    if (!std::isfinite(max_abs)) {
      std::fill(out_coeffs, out_coeffs + n, 0.0);
      return false;
    }
    if (max_abs > max_pivot) {
      max_pivot = max_abs;
    }

    if (piv_r != k) {
      for (int j = 0; j < n; ++j) {
        double* col_j = lu + static_cast<size_t>(j) * dim;
        std::swap(col_j[k], col_j[piv_r]);
      }
      std::swap(row_perm[k], row_perm[piv_r]);
    }
    if (piv_c != k) {
      double* col_k = lu + static_cast<size_t>(k) * dim;
      double* col_p = lu + static_cast<size_t>(piv_c) * dim;
      for (int i = 0; i < n; ++i) {
        std::swap(col_k[i], col_p[i]);
      }
      std::swap(col_perm[k], col_perm[piv_c]);
    }

    double* col_k = lu + static_cast<size_t>(k) * dim;
    const double pivot = col_k[k];
    for (int i = k + 1; i < n; ++i) {
      col_k[i] /= pivot;
    }
    for (int j = k + 1; j < n; ++j) {
      double* col_j = lu + static_cast<size_t>(j) * dim;
      const double u_kj = col_j[k];
      for (int i = k + 1; i < n; ++i) {
        col_j[i] -= col_k[i] * u_kj;
      }
    }
  }

  // Numerical rank using Higham's threshold (max_pivot * eps * n). Stopping at
  // the first sub-threshold pivot ensures every diagonal used in
  // back-substitution strictly exceeds thresh (and is finite and nonzero).
  const double thresh =
      max_pivot * (std::numeric_limits<double>::epsilon() * static_cast<double>(n));
  int rank = 0;
  while (rank < nonzero_pivots &&
         std::abs(lu[static_cast<size_t>(rank) * dim + static_cast<size_t>(rank)]) > thresh) {
    ++rank;
  }

  if (rank == 0) {
    std::fill(out_coeffs, out_coeffs + n, 0.0);
    return true;
  }

  // Step 1: c = P * (-xtg). Only the top `rank` entries are read below.
  for (int i = 0; i < rank; ++i) {
    c[i] = -xtg[row_perm[i]];
  }

  // Step 2: solve L[0:rank, 0:rank] * y = c (unit lower triangular, col AXPY).
  for (int j = 0; j < rank; ++j) {
    const double* col_j = lu + static_cast<size_t>(j) * dim;
    const double cj = c[j];
    for (int i = j + 1; i < rank; ++i) {
      c[i] -= col_j[i] * cj;
    }
  }

  // Step 3: solve U[0:rank, 0:rank] * z = y (upper triangular, col AXPY).
  for (int j = rank - 1; j >= 0; --j) {
    const double* col_j = lu + static_cast<size_t>(j) * dim;
    const double zj = c[j] / col_j[j];
    if (!std::isfinite(zj)) {
      std::fill(out_coeffs, out_coeffs + n, 0.0);
      return false;
    }
    c[j] = zj;
    for (int i = 0; i < j; ++i) {
      c[i] -= col_j[i] * zj;
    }
  }

  // Step 4: scatter out_coeffs = Q * [z; 0].
  for (int i = 0; i < rank; ++i) {
    out_coeffs[col_perm[i]] = c[i];
  }
  for (int i = rank; i < n; ++i) {
    out_coeffs[col_perm[i]] = 0.0;
  }
  return true;
}

void SolveAndStore(Tree* tree, int leaf, int num_feat,
                   const double* xthx, const double* xtg,
                   const std::vector<int>& features_inner,
                   const Dataset* train_data, double lambda,
                   bool is_refit, double decay_rate, double shrinkage,
                   const std::vector<int>& old_coeff_idx,
                   const SolveOptions& options) {
  const int n = num_feat + 1;
  double coeffs_stack[kStackMaxDim];
  std::vector<double> coeffs_heap;
  double* coeffs = coeffs_stack;
  if (n > kStackMaxDim) {
    coeffs_heap.resize(static_cast<size_t>(n));
    coeffs = coeffs_heap.data();
  }
  const bool solved =
      options.stabilize
          ? SolveStabilizedNormalEquations(num_feat, xthx, xtg, features_inner,
                                           train_data, lambda, is_refit, options, coeffs)
          : SolveNormalEquations(n, xthx, xtg, lambda, coeffs);
  if (!solved) {
    // Non-finite normal equations or overflow: fall back to the constant leaf
    // output (for refit, decay existing feature coefficients toward zero).
    if (is_refit && options.old_tree != nullptr) {
      StoreRefitConstant(tree, *options.old_tree, leaf, features_inner, old_coeff_idx, train_data, decay_rate);
    } else if (is_refit) {
      const double old_const = tree->LeafConst(leaf);
      const std::vector<double> old_coeffs = tree->LeafCoeffs(leaf);
      tree->SetLeafConst(
          leaf, decay_rate * old_const + (1.0 - decay_rate) * tree->LeafOutput(leaf) * shrinkage);
      tree->SetLeafFeaturesInner(leaf, features_inner);
      std::vector<int> features_raw(features_inner.size());
      std::vector<double> decayed_coeffs(features_inner.size(), 0.0);
      for (size_t i = 0; i < features_inner.size(); ++i) {
        features_raw[i] = train_data->RealFeatureIndex(features_inner[i]);
        decayed_coeffs[i] = decay_rate * old_coeffs[old_coeff_idx[i]];
      }
      tree->SetLeafFeatures(leaf, features_raw);
      tree->SetLeafCoeffs(leaf, decayed_coeffs);
    } else {
      tree->SetLeafFeaturesInner(leaf, {});
      tree->SetLeafFeatures(leaf, {});
      tree->SetLeafCoeffs(leaf, {});
      tree->SetLeafConst(leaf, tree->LeafOutput(leaf));
    }
    return;
  }

  std::vector<double> coeffs_vec;
  std::vector<int> features_new;
  const std::vector<double> old_coeffs = tree->LeafCoeffs(leaf);
  for (int i = 0; i < num_feat; ++i) {
    if (is_refit) {
      features_new.push_back(features_inner[i]);
      // old_coeff_idx maps position i back to the original coefficient, since
      // some features may have been skipped (absent from the refit dataset).
      const int old_i = old_coeff_idx[i];
      coeffs_vec.push_back(decay_rate * old_coeffs[old_i] + (1.0 - decay_rate) * coeffs[i] * shrinkage);
    } else {
      if (coeffs[i] < -kZeroThreshold || coeffs[i] > kZeroThreshold) {
        coeffs_vec.push_back(coeffs[i]);
        features_new.push_back(features_inner[i]);
      }
    }
  }
  tree->SetLeafFeaturesInner(leaf, features_new);
  std::vector<int> features_raw(features_new.size());
  for (size_t i = 0; i < features_new.size(); ++i) {
    features_raw[i] = train_data->RealFeatureIndex(features_new[i]);
  }
  tree->SetLeafFeatures(leaf, features_raw);
  tree->SetLeafCoeffs(leaf, coeffs_vec);
  if (is_refit) {
    const double old_const = tree->LeafConst(leaf);
    tree->SetLeafConst(leaf, decay_rate * old_const + (1.0 - decay_rate) * coeffs[num_feat] * shrinkage);
  } else {
    tree->SetLeafConst(leaf, coeffs[num_feat]);
  }
}

bool KeepsConstant(int num_feat, int complete_rows, int min_rows, const Tree* old_tree, int leaf,
                   bool plain_leaves_constant) {
  if (old_tree != nullptr && old_tree->data_count(~leaf) > 0) {
    min_rows = std::min(min_rows, old_tree->data_count(~leaf));
  }
  if (complete_rows < num_feat + 1 || (num_feat > 0 && complete_rows < min_rows)) {
    return true;
  }
  return plain_leaves_constant && num_feat == 0 && old_tree->LeafFeatures(leaf).empty();
}

bool PlainLeavesKeepConstant(const Tree* old_tree, double lambda_l1) {
  if (old_tree == nullptr) {
    return false;
  }
  bool seen = false;
  bool has_slopes = false;
  for (int leaf = 0; leaf < old_tree->num_leaves(); ++leaf) {
    if (!old_tree->LeafFeatures(leaf).empty()) {
      has_slopes = true;
      continue;
    }
    const double leaf_const = old_tree->LeafConst(leaf);
    const double leaf_output = old_tree->LeafOutput(leaf);
    // a binary model can hold the outputs, but not the intercepts, as float
    if (std::fabs(leaf_const - leaf_output) > 2e-7 * std::max(std::fabs(leaf_const), std::fabs(leaf_output))) {
      return false;
    }
    seen = seen || std::fabs(leaf_output) > kZeroThreshold;  // both rules give 0 for gradients that cancel
  }
  // Only 0 in all leaves: the gradients cannot cancel in every leaf, the splits would have had no gain. The L1 penalty,
  // which intercepts do not have, set them to 0.
  return seen || (lambda_l1 > 0.0 && !has_slopes);
}

void StoreRefitConstant(Tree* tree, const Tree& old_tree, int leaf,
                        const std::vector<int>& features_inner,
                        const std::vector<int>& old_coeff_idx,
                        const Dataset* train_data, double decay_rate) {
  const std::vector<double> old_coeffs = old_tree.LeafCoeffs(leaf);
  std::vector<int> features_raw(features_inner.size());
  std::vector<double> coeffs(features_inner.size());
  for (size_t i = 0; i < features_inner.size(); ++i) {
    features_raw[i] = train_data->RealFeatureIndex(features_inner[i]);
    coeffs[i] = decay_rate * old_coeffs[old_coeff_idx[i]];
  }
  const double step = tree->LeafOutput(leaf) - decay_rate * old_tree.LeafOutput(leaf);
  tree->SetLeafConst(leaf, decay_rate * old_tree.LeafConst(leaf) + step);
  tree->SetLeafFeaturesInner(leaf, features_inner);
  tree->SetLeafFeatures(leaf, features_raw);
  tree->SetLeafCoeffs(leaf, coeffs);
}

}  // namespace LinearLeafSolver

}  // namespace Falcata
