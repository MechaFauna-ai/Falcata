/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_OBLIQUE_MHLD_MATH_HPP_
#define FALCATA_SRC_TREELEARNER_OBLIQUE_MHLD_MATH_HPP_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace Falcata {
namespace ObliqueMHLD {

constexpr int kMaxMhldFeatures = 32;
constexpr int kNumMhldStrata = 4;
constexpr double kMaxPseudoResidualAbs = 1e6;

struct MhldNodeStats {
  int K = 0;
  double total_count = 0.0;
  double strata_counts[kNumMhldStrata] = {0.0, 0.0, 0.0, 0.0};
  // Centered mean of normalized features in each stratum: (mu_c - mu_node)[c * K + j].
  double strata_means_centered[kNumMhldStrata * kMaxMhldFeatures] = {};
  // Gradient-covariance vector b_g[j] = -(1/N) * sum_i (g_i - g_mean) * (x_tilde_ij - mu_j).
  double grad_cov[kMaxMhldFeatures] = {};
  // Total centered node covariance matrix: cov_total[j * K + l].
  double cov_total[kMaxMhldFeatures * kMaxMhldFeatures] = {};
};

struct MhldDirection {
  std::vector<int32_t> col_slots;
  std::vector<double> weights_norm;
  std::vector<double> weights_eff;
};

// Bounded Newton pseudo-residual so saturated logloss samples (h -> 0) cannot
// blow up the stratum variance and collapse non-saturated rows into one stratum.
inline double ClippedPseudoResidual(double g, double h) {
  const double denom = std::max<double>(1e-12, h);
  double r = -g / denom;
  if (!std::isfinite(r)) return 0.0;
  if (r > kMaxPseudoResidualAbs) return kMaxPseudoResidualAbs;
  if (r < -kMaxPseudoResidualAbs) return -kMaxPseudoResidualAbs;
  return r;
}

// Solve symmetric positive-definite (or regularized) K x K linear system A x = b via
// Gaussian elimination with partial pivoting (K <= 32). Returns false if singular/non-finite.
inline bool SolveLinearSystemSmall(int K,
                                   const double* A_in,
                                   const double* b_in,
                                   double* x_out) {
  if (K <= 0 || K > kMaxMhldFeatures) return false;
  double M[kMaxMhldFeatures][kMaxMhldFeatures + 1];
  double max_abs_a = 0.0;
  for (int i = 0; i < K; ++i) {
    for (int j = 0; j < K; ++j) {
      const double v = A_in[i * K + j];
      if (!std::isfinite(v)) return false;
      M[i][j] = v;
      const double av = std::fabs(v);
      if (av > max_abs_a) max_abs_a = av;
    }
    if (!std::isfinite(b_in[i])) return false;
    M[i][K] = b_in[i];
  }
  if (!(max_abs_a > 0.0)) return false;
  const double piv_tol = std::max<double>(1e-300, max_abs_a * 1e-12);

  for (int col = 0; col < K; ++col) {
    int piv = col;
    double best_abs = std::fabs(M[col][col]);
    for (int row = col + 1; row < K; ++row) {
      const double av = std::fabs(M[row][col]);
      if (av > best_abs) {
        best_abs = av;
        piv = row;
      }
    }
    if (!(best_abs > piv_tol)) return false;
    if (piv != col) {
      for (int j = col; j <= K; ++j) {
        std::swap(M[col][j], M[piv][j]);
      }
    }
    const double inv_piv = 1.0 / M[col][col];
    for (int row = col + 1; row < K; ++row) {
      const double factor = M[row][col] * inv_piv;
      if (factor == 0.0) continue;
      M[row][col] = 0.0;
      for (int j = col + 1; j <= K; ++j) {
        M[row][j] -= factor * M[col][j];
      }
    }
  }

  for (int i = K - 1; i >= 0; --i) {
    double sum = M[i][K];
    for (int j = i + 1; j < K; ++j) {
      sum -= M[i][j] * x_out[j];
    }
    const double val = sum / M[i][i];
    if (!std::isfinite(val)) return false;
    x_out[i] = val;
  }
  return true;
}

// Normalize a solved direction w[0..K-1], prune negligible weights, deduplicate against
// previously emitted directions (up to sign), and emit an MhldDirection.
// Single-feature directions (nnz == 1) are preserved so wide datasets (P > 64) where
// axis-aligned sampling may skip a feature can still recover it via supervised screening.
inline void EmitDirectionIfValid(int K,
                                 const double* w_raw,
                                 const std::vector<int32_t>& selected_slots,
                                 const std::vector<double>& selected_scales,
                                 std::vector<std::vector<double>>* seen_unit_dirs,
                                 std::vector<MhldDirection>* out_dirs) {
  double norm2 = 0.0;
  for (int j = 0; j < K; ++j) {
    if (!std::isfinite(w_raw[j])) return;
    norm2 += w_raw[j] * w_raw[j];
  }
  if (!(norm2 > 0.0) || !std::isfinite(norm2)) return;
  const double inv_norm = 1.0 / std::sqrt(norm2);

  std::vector<double> u(static_cast<size_t>(K), 0.0);
  int sign_fix = 0;
  for (int j = 0; j < K; ++j) {
    const double uj = w_raw[j] * inv_norm;
    if (std::fabs(uj) >= 1e-5) {
      u[static_cast<size_t>(j)] = uj;
      if (sign_fix == 0) sign_fix = (uj >= 0.0) ? 1 : -1;
    }
  }
  if (sign_fix == 0) return;

  // Canonical sign and re-normalize after pruning tiny terms.
  double unorm2 = 0.0;
  int nnz = 0;
  for (int j = 0; j < K; ++j) {
    u[static_cast<size_t>(j)] *= static_cast<double>(sign_fix);
    if (u[static_cast<size_t>(j)] != 0.0) {
      unorm2 += u[static_cast<size_t>(j)] * u[static_cast<size_t>(j)];
      ++nnz;
    }
  }
  if (nnz < 1 || !(unorm2 > 0.0) || !std::isfinite(unorm2)) return;
  const double inv_unorm = 1.0 / std::sqrt(unorm2);
  for (int j = 0; j < K; ++j) u[static_cast<size_t>(j)] *= inv_unorm;

  // Deduplicate near-collinear directions (|dot| > 0.999).
  for (const auto& prev : *seen_unit_dirs) {
    double dot = 0.0;
    for (int j = 0; j < K; ++j) dot += prev[static_cast<size_t>(j)] * u[static_cast<size_t>(j)];
    if (std::fabs(dot) > 0.999) return;
  }

  // Build and validate effective weights BEFORE recording in seen_unit_dirs so a
  // rejected candidate never suppresses a later valid one.
  MhldDirection dir;
  dir.col_slots.reserve(static_cast<size_t>(nnz));
  dir.weights_norm.reserve(static_cast<size_t>(nnz));
  dir.weights_eff.reserve(static_cast<size_t>(nnz));
  for (int j = 0; j < K; ++j) {
    const double uj = u[static_cast<size_t>(j)];
    if (uj == 0.0) continue;
    const double eff = (nnz == 1) ? 1.0 : (uj / selected_scales[static_cast<size_t>(j)]);
    if (!std::isfinite(eff)) return;
    dir.col_slots.push_back(selected_slots[static_cast<size_t>(j)]);
    dir.weights_norm.push_back((nnz == 1) ? 1.0 : uj);
    dir.weights_eff.push_back(eff);
  }
  if (!dir.col_slots.empty()) {
    seen_unit_dirs->push_back(std::move(u));
    out_dirs->push_back(std::move(dir));
  }
}

// Given centered per-node sufficient statistics over K selected non-constant features,
// compute supervised gradient-stratum Hellinger-weighted LDA (MHLD) + gradient-weighted
// Fisher/ridge oblique directions.
inline void SolveMhldProjections(const MhldNodeStats& st,
                                 const std::vector<int32_t>& selected_slots,
                                 const std::vector<double>& selected_scales,
                                 double reg,
                                 std::vector<MhldDirection>* out_dirs) {
  out_dirs->clear();
  const int K = st.K;
  if (K < 1 || K > kMaxMhldFeatures || !(st.total_count >= 2.0)) return;
  if (K == 1) {
    const double w1[1] = {1.0};
    std::vector<std::vector<double>> seen_unit;
    EmitDirectionIfValid(1, w1, selected_slots, selected_scales, &seen_unit, out_dirs);
    return;
  }
  const double inv_n = 1.0 / st.total_count;

  // 1. Compute within-stratum covariance Sigma_W = Sigma_total - Sigma_between.
  //    Strata means are already centered by the node mean.
  double sigma_between[kMaxMhldFeatures * kMaxMhldFeatures] = {};
  double sigma_hellinger[kMaxMhldFeatures * kMaxMhldFeatures] = {};
  int active_strata[kNumMhldStrata];
  int n_active = 0;
  double p_stratum[kNumMhldStrata] = {};

  for (int c = 0; c < kNumMhldStrata; ++c) {
    if (st.strata_counts[c] > 0.0) {
      const double pc = st.strata_counts[c] * inv_n;
      p_stratum[c] = pc;
      active_strata[n_active++] = c;
      const double* mu_c = st.strata_means_centered + c * K;
      for (int i = 0; i < K; ++i) {
        const double di = mu_c[i];
        for (int j = 0; j < K; ++j) {
          sigma_between[i * K + j] += pc * di * mu_c[j];
        }
      }
    }
  }

  double cov_tot_reg[kMaxMhldFeatures * kMaxMhldFeatures];
  double cov_w_reg[kMaxMhldFeatures * kMaxMhldFeatures];
  // Scale ridge strictly relative to average diagonal variance so reg is dimensionless
  // across both tiny-scale (e.g., 1e-8) and large-scale raw features.
  double trace_tot = 0.0;
  for (int i = 0; i < K; ++i) {
    const double d = st.cov_total[i * K + i];
    if (d > 0.0 && std::isfinite(d)) trace_tot += d;
  }
  const double avg_var = trace_tot / static_cast<double>(K);
  if (!(avg_var > 0.0) || !std::isfinite(avg_var)) return;
  const double eff_reg = std::max<double>(std::numeric_limits<double>::min() * 1e6, reg * avg_var);

  for (int i = 0; i < K; ++i) {
    for (int j = 0; j < K; ++j) {
      const double ct = st.cov_total[i * K + j];
      const double cw = ct - sigma_between[i * K + j];
      cov_tot_reg[i * K + j] = ct + ((i == j) ? eff_reg : 0.0);
      cov_w_reg[i * K + j] = ((i == j) ? std::max<double>(0.0, cw) + eff_reg : cw);
    }
  }

  std::vector<std::vector<double>> seen_unit;
  double w_sol[kMaxMhldFeatures];

  // 2. Projection 1: Gradient-weighted ridge-Fisher direction (Sigma_S + reg I)^{-1} b_g.
  if (SolveLinearSystemSmall(K, cov_tot_reg, st.grad_cov, w_sol)) {
    EmitDirectionIfValid(K, w_sol, selected_slots, selected_scales, &seen_unit, out_dirs);
  }

  // 3. Multi-stratum Hellinger-weighted LDA (MHLD) directions.
  if (n_active >= 2) {
    // Accumulate Hellinger-weighted between-stratum scatter
    // Sigma_H = sum_{a<b} sqrt(p_a p_b) (mu_a - mu_b)(mu_a - mu_b)^T
    // and solve pairwise contrasts weighted by stratum-mass affinity sqrt(p_a p_b).
    for (int ia = 0; ia < n_active; ++ia) {
      const int ca = active_strata[ia];
      const double* mu_a = st.strata_means_centered + ca * K;
      for (int ib = ia + 1; ib < n_active; ++ib) {
        const int cb = active_strata[ib];
        const double* mu_b = st.strata_means_centered + cb * K;
        const double h_w = std::sqrt(p_stratum[ca] * p_stratum[cb]);
        double diff[kMaxMhldFeatures];
        for (int j = 0; j < K; ++j) diff[j] = h_w * (mu_a[j] - mu_b[j]);
        for (int i = 0; i < K; ++i) {
          for (int j = 0; j < K; ++j) {
            sigma_hellinger[i * K + j] += h_w * (mu_a[i] - mu_b[i]) * (mu_a[j] - mu_b[j]);
          }
        }
        if (SolveLinearSystemSmall(K, cov_w_reg, diff, w_sol)) {
          EmitDirectionIfValid(K, w_sol, selected_slots, selected_scales, &seen_unit, out_dirs);
        }
      }
    }

    // Top canonical MHLD discriminant via 12 power iterations of (Sigma_W + reg I)^{-1} Sigma_H.
    double v[kMaxMhldFeatures];
    double tmp[kMaxMhldFeatures];
    double max_abs_g = 0.0;
    for (int j = 0; j < K; ++j) {
      const double ag = std::fabs(st.grad_cov[j]);
      if (ag > max_abs_g) max_abs_g = ag;
    }
    double vnorm = 0.0;
    for (int j = 0; j < K; ++j) {
      v[j] = (max_abs_g > 0.0) ? (st.grad_cov[j] / max_abs_g) : (1.0 / static_cast<double>(K));
      vnorm += v[j] * v[j];
    }
    if (vnorm > 0.0 && std::isfinite(vnorm)) {
      const double inv_v = 1.0 / std::sqrt(vnorm);
      for (int j = 0; j < K; ++j) v[j] *= inv_v;
      bool conv_ok = true;
      for (int iter = 0; iter < 12; ++iter) {
        for (int i = 0; i < K; ++i) {
          double acc = 0.0;
          for (int j = 0; j < K; ++j) acc += sigma_hellinger[i * K + j] * v[j];
          tmp[i] = acc;
        }
        if (!SolveLinearSystemSmall(K, cov_w_reg, tmp, w_sol)) {
          conv_ok = false;
          break;
        }
        double n2 = 0.0;
        for (int j = 0; j < K; ++j) n2 += w_sol[j] * w_sol[j];
        if (!(n2 > 0.0) || !std::isfinite(n2)) {
          conv_ok = false;
          break;
        }
        const double inv_n2 = 1.0 / std::sqrt(n2);
        for (int j = 0; j < K; ++j) v[j] = w_sol[j] * inv_n2;
      }
      if (conv_ok) {
        EmitDirectionIfValid(K, v, selected_slots, selected_scales, &seen_unit, out_dirs);
      }
    }
  }
}

// Deterministic pseudo-residual stratum assignment [0..3] given (r, r_mean, r_std).
inline int AssignMhldStratum(double r, double r_mean, double r_std) {
  if (!(r_std > 1e-12)) {
    return (r >= r_mean) ? 2 : 1;
  }
  const double z = (r - r_mean) / r_std;
  if (z < -0.5) return 0;
  if (z < 0.0) return 1;
  if (z < 0.5) return 2;
  return 3;
}

}  // namespace ObliqueMHLD
}  // namespace Falcata

#endif  // FALCATA_SRC_TREELEARNER_OBLIQUE_MHLD_MATH_HPP_
