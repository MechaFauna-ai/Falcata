/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_PIECEWISE_LINEAR_MATH_H_
#define FALCATA_INCLUDE_FALCATA_PIECEWISE_LINEAR_MATH_H_

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define FALCATA_PL_HD __host__ __device__ __forceinline__
#else
#define FALCATA_PL_HD inline
#endif  // __CUDACC__

namespace Falcata {

FALCATA_PL_HD bool PLIsFinite(double x) {
#ifdef __CUDA_ARCH__
  return isfinite(x);
#else
  return std::isfinite(x);
#endif
}

FALCATA_PL_HD double PLSqrt(double x) {
#ifdef __CUDA_ARCH__
  return sqrt(x);
#else
  return std::sqrt(x);
#endif
}

static constexpr int kPLMaxBasisFeatures = 12;
static constexpr int kPLMaxDim = kPLMaxBasisFeatures + 1;  // 12 features + 1 intercept
static constexpr int kPLMaxTri = kPLMaxDim * (kPLMaxDim + 1) / 2;  // 91
static constexpr int kPLMaxStats = 4 + kPLMaxTri + kPLMaxDim;      // 108 doubles per bin

// Layout of a bin or leaf sufficient-statistics vector for basis dimension `dim` (1 <= dim <= kPLMaxDim):
//   [0]              = all_cnt   (total row count in bin/leaf, including rows with NaN in basis)
//   [1]              = all_g     (sum of gradients over all rows)
//   [2]              = all_h     (sum of Hessians over all rows)
//   [3]              = comp_cnt  (count of complete rows with all finite basis feature values)
//   [4 .. 4+tri-1]   = xthx      (packed upper triangle of X^T diag(h) X over complete rows,
//                                 row-major: (r, c) for 0 <= r <= c < dim; index dim-1 is intercept 1.0)
//   [4+tri .. +dim]  = xtg       (X^T g over complete rows; index dim-1 is sum_comp g_i)
FALCATA_PL_HD int PLTriSize(int dim) {
  return (dim * (dim + 1)) / 2;
}

FALCATA_PL_HD int PLStrideForDim(int dim) {
  return 4 + PLTriSize(dim) + dim;
}

FALCATA_PL_HD int PLTriIdx(int dim, int r, int c) {
  return r * dim - (r * (r - 1)) / 2 + (c - r);
}

FALCATA_PL_HD double PLConstantLeafOutput(double sum_g, double sum_h, double lambda_l2,
                                          double max_delta_step = 0.0) {
  const double denom = sum_h + lambda_l2;
  double out = (denom > 1e-12) ? (-sum_g / denom) : 0.0;
  if (max_delta_step > 0.0) {
    if (out > max_delta_step) out = max_delta_step;
    if (out < -max_delta_step) out = -max_delta_step;
  }
  return out;
}

FALCATA_PL_HD double PLConstantLeafScore(double sum_g, double sum_h, double lambda_l2) {
  const double denom = sum_h + lambda_l2;
  return (denom > 1e-12) ? ((sum_g * sum_g) / denom) : 0.0;
}

// Compute exact second-order regularized leaf score b^T (A + Lambda)^{-1} b via Cholesky
// factorization A = L L^T, forward substitution L y = b, score = ||y||_2^2.
// Basis features 0 .. dim-2 are stored in standardized coordinates z_r = (x_r - mu_r) * inv_std_r,
// so raw ridge penalty `linear_lambda` maps to `linear_lambda * inv_std_r^2` on z_r.
// Complete rows use the linear model; any rows with NaN in a basis feature contribute the
// constant-leaf fallback score on the remaining (nan_g, nan_h), matching CalculateLinear semantics.
template <bool kSubtract>
FALCATA_PL_HD double PLComputeLeafScoreImpl(int dim,
                                            const double* total_stats,
                                            const double* stats,
                                            const double* basis_inv_std,
                                            double linear_lambda,
                                            double lambda_l2) {
  auto st = [&](int idx) -> double {
    return kSubtract ? (total_stats[idx] - stats[idx]) : stats[idx];
  };
  const double all_cnt = st(0);
  const double all_g = st(1);
  const double all_h = st(2);
  const double comp_cnt = st(3);
  const double const_score = PLConstantLeafScore(all_g, all_h, lambda_l2);
  if (dim <= 1 || dim > kPLMaxDim || comp_cnt < static_cast<double>(dim)) {
    return const_score;
  }

  const int tri = PLTriSize(dim);
  const int xthx_off = 4;
  const int xtg_off = 4 + tri;

  // Lower-triangular Cholesky factor L packed row-major in fixed register-friendly array.
  // For dim <= 6 (default linear_pl_max_features=5), only 21 entries are touched.
  double L[kPLMaxTri];
  for (int i = 0; i < dim; ++i) {
    const int row_base = (i * (i + 1)) / 2;
    for (int j = 0; j <= i; ++j) {
      double sum = st(xthx_off + PLTriIdx(dim, j, i));
      if (i == j) {
        if (i < dim - 1) {
          const double inv_s = basis_inv_std[i];
          const double ridge = linear_lambda * (inv_s * inv_s) + 1e-6 * (sum > 1.0 ? sum : 1.0);
          sum += ridge;
        } else {
          sum += lambda_l2 + 1e-12;
        }
      }
      const int j_base = (j * (j + 1)) / 2;
      for (int k = 0; k < j; ++k) {
        sum -= L[row_base + k] * L[j_base + k];
      }
      if (i == j) {
        if (!(sum > 1e-15) || !PLIsFinite(sum)) {
          return const_score;
        }
        L[row_base + j] = PLSqrt(sum);
      } else {
        L[row_base + j] = sum / L[j_base + j];
      }
    }
  }

  // Forward substitution L y = xtg; score = sum_i y[i]^2.
  double y[kPLMaxDim];
  double lin_score = 0.0;
  for (int i = 0; i < dim; ++i) {
    const int row_base = (i * (i + 1)) / 2;
    double sum = st(xtg_off + i);
    for (int k = 0; k < i; ++k) {
      sum -= L[row_base + k] * y[k];
    }
    const double yi = sum / L[row_base + i];
    if (!PLIsFinite(yi)) {
      return const_score;
    }
    y[i] = yi;
    lin_score += yi * yi;
  }

  // Score rows excluded from the linear fit (NaN in basis features) under the leaf's
  // constant fallback prediction w_const = -all_g / (all_h + lambda_l2), matching
  // CalculateLinear / LinearTree predict-time semantics:
  //   score_nan = -2 * nan_g * w_const - nan_h * w_const^2.
  // Coupling NaN rows to the destination child's leaf constant breaks the degeneracy
  // between default_left=true and default_left=false and routes NaNs to the matching child.
  double nan_score = 0.0;
  if (all_cnt > comp_cnt + 0.5) {
    const double comp_g = st(xtg_off + dim - 1);
    const double comp_h = st(xthx_off + PLTriIdx(dim, dim - 1, dim - 1));
    const double nan_g = all_g - comp_g;
    const double nan_h = (all_h > comp_h) ? (all_h - comp_h) : 0.0;
    const double w_const = PLConstantLeafOutput(all_g, all_h, lambda_l2);
    nan_score = -2.0 * nan_g * w_const - nan_h * w_const * w_const;
  }

  const double total_score = lin_score + nan_score;
  if (!PLIsFinite(total_score)) {
    return const_score;
  }
  return (total_score > const_score) ? total_score : const_score;
}

FALCATA_PL_HD double PLComputeLeafScore(int dim,
                                        const double* stats,
                                        const double* basis_inv_std,
                                        double linear_lambda,
                                        double lambda_l2) {
  return PLComputeLeafScoreImpl<false>(dim, nullptr, stats, basis_inv_std, linear_lambda, lambda_l2);
}

FALCATA_PL_HD double PLComputeLeafScoreDiff(int dim,
                                            const double* total_stats,
                                            const double* left_stats,
                                            const double* basis_inv_std,
                                            double linear_lambda,
                                            double lambda_l2) {
  return PLComputeLeafScoreImpl<true>(dim, total_stats, left_stats, basis_inv_std, linear_lambda, lambda_l2);
}

// Compute the parent leaf's score on the (dim - 1)-dimensional sub-basis obtained by
// dropping index (dim - 2) (the newly added candidate numerical feature) from `total_stats`.
// Used when the ancestor basis was already full (num_ancestor == max_basis) and the candidate
// evicted the oldest ancestor so sc_l + sc_r is compared against a nested parent model.
FALCATA_PL_HD double PLComputeSubBasisParentScore(int dim,
                                                  const double* total_stats,
                                                  const double* basis_inv_std,
                                                  double linear_lambda,
                                                  double lambda_l2) {
  if (dim <= 2) {
    return PLConstantLeafScore(total_stats[1], total_stats[2], lambda_l2);
  }
  const int sub_dim = dim - 1;
  const int full_tri = PLTriSize(dim);
  const int sub_tri = PLTriSize(sub_dim);
  const double* full_xthx = total_stats + 4;
  const double* full_xtg = full_xthx + full_tri;

  double sub_stats[kPLMaxStats];
  sub_stats[0] = total_stats[0];
  sub_stats[1] = total_stats[1];
  sub_stats[2] = total_stats[2];
  sub_stats[3] = total_stats[3];
  double* sub_xthx = sub_stats + 4;
  double* sub_xtg = sub_xthx + sub_tri;

  // Map sub_idx in [0..sub_dim-2] -> full_idx = sub_idx; sub_idx = sub_dim-1 (intercept) -> dim-1.
  int out_idx = 0;
  for (int r = 0; r < sub_dim; ++r) {
    const int fr = (r < sub_dim - 1) ? r : (dim - 1);
    sub_xtg[r] = full_xtg[fr];
    for (int c = r; c < sub_dim; ++c) {
      const int fc = (c < sub_dim - 1) ? c : (dim - 1);
      sub_xthx[out_idx++] = full_xthx[PLTriIdx(dim, fr, fc)];
    }
  }
  return PLComputeLeafScore(sub_dim, sub_stats, basis_inv_std, linear_lambda, lambda_l2);
}

struct PLSplitCandidate {
  double gain = -1e30;
  double left_g = 0.0;
  double left_h = 0.0;
  double right_g = 0.0;
  double right_h = 0.0;
  double left_out = 0.0;
  double right_out = 0.0;
  double left_score = 0.0;
  double right_score = 0.0;
  int32_t left_cnt = 0;
  int32_t right_cnt = 0;
  uint32_t threshold_bin = 0;
  int32_t inner_feature = -1;
  uint8_t default_left = 1;
  uint8_t is_categorical = 0;
  uint8_t valid = 0;
  uint8_t cat_from_right = 0;
  int32_t cat_num_left = 0;
};

}  // namespace Falcata

#undef FALCATA_PL_HD

#endif  // FALCATA_INCLUDE_FALCATA_PIECEWISE_LINEAR_MATH_H_
