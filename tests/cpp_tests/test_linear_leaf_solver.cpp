/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <Falcata/c_api.h>
#include <Falcata/config.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <vector>

#include "../../src/treelearner/linear_leaf_solver.h"

namespace {

double MaxRelResidual(int n, const std::vector<double>& xthx,
                      const std::vector<double>& xtg, double lambda,
                      const std::vector<double>& x) {
  const double inf = std::numeric_limits<double>::infinity();
  for (double v : x) {
    if (!std::isfinite(v)) {
      return inf;
    }
  }
  const size_t dim = static_cast<size_t>(n);
  std::vector<double> a(dim * dim, 0.0);
  size_t idx = 0;
  for (int i = 0; i < n; ++i) {
    for (int j = i; j < n; ++j) {
      double val = xthx[idx++];
      if (i == j && i < n - 1) {
        val += lambda;
      }
      if (!std::isfinite(val)) {
        return inf;
      }
      a[static_cast<size_t>(i) * dim + static_cast<size_t>(j)] = val;
      a[static_cast<size_t>(j) * dim + static_cast<size_t>(i)] = val;
    }
  }
  double max_res = 0.0;
  double norm_a = 0.0;
  double norm_x = 0.0;
  double norm_b = 0.0;
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(xtg[i])) {
      return inf;
    }
    double s = xtg[i];
    double row_sum = 0.0;
    for (int j = 0; j < n; ++j) {
      const double aij = a[static_cast<size_t>(i) * dim + static_cast<size_t>(j)];
      s += aij * x[j];
      row_sum += std::abs(aij);
    }
    if (!std::isfinite(s) || !std::isfinite(row_sum)) {
      return inf;
    }
    max_res = std::max(max_res, std::abs(s));
    norm_a = std::max(norm_a, row_sum);
    norm_x = std::max(norm_x, std::abs(x[i]));
    norm_b = std::max(norm_b, std::abs(xtg[i]));
  }
  const double denom = norm_a * norm_x + norm_b;
  if (!std::isfinite(denom)) {
    return inf;
  }
  return denom > 0.0 ? max_res / denom : max_res;
}

}  // namespace

TEST(LinearLeafSolver, InvalidDimensionReturnsFalse) {
  const double xthx[1] = {1.0};
  const double xtg[1] = {1.0};
  double out[1] = {99.0};
  EXPECT_FALSE(Falcata::LinearLeafSolver::SolveNormalEquations(0, xthx, xtg, 0.0, out));
  EXPECT_FALSE(Falcata::LinearLeafSolver::SolveNormalEquations(-3, xthx, xtg, 0.0, out));
  EXPECT_DOUBLE_EQ(out[0], 99.0);
}

TEST(LinearLeafSolver, InterceptOnlyAndSubnormalPivot) {
  const double xthx[1] = {4.0};
  const double xtg[1] = {-10.0};
  double out[1] = {99.0};
  // Intercept is the last entry (index n - 1 == 0), so lambda must not apply.
  EXPECT_TRUE(Falcata::LinearLeafSolver::SolveNormalEquations(1, xthx, xtg, 7.5, out));
  EXPECT_DOUBLE_EQ(out[0], 2.5);

  // Finite zero matrix returns true with zero output (matching Eigen).
  const double zero_xthx[1] = {0.0};
  EXPECT_TRUE(Falcata::LinearLeafSolver::SolveNormalEquations(1, zero_xthx, xtg, 7.5, out));
  EXPECT_DOUBLE_EQ(out[0], 0.0);

  // Tiny subnormal pivot where max_pivot * eps underflows to 0.0.
  const double sub_xthx[1] = {1e-320};
  const double sub_xtg[1] = {-2e-320};
  EXPECT_TRUE(Falcata::LinearLeafSolver::SolveNormalEquations(1, sub_xthx, sub_xtg, 0.0, out));
  EXPECT_NEAR(out[0], 2.0, 1e-3);
}

TEST(LinearLeafSolver, PivotingWithZeroDiagonalAndInPlaceAliasing) {
  // [[0, 2], [2, 0]] * x = -[6, 4]  =>  x = [-2, -3]
  const double xthx[3] = {0.0, 2.0, 0.0};
  double buf[2] = {6.0, 4.0};
  // out_coeffs aliasing xtg must be safe.
  EXPECT_TRUE(Falcata::LinearLeafSolver::SolveNormalEquations(2, xthx, buf, 0.0, buf));
  EXPECT_NEAR(buf[0], -2.0, 1e-14);
  EXPECT_NEAR(buf[1], -3.0, 1e-14);
}

TEST(LinearLeafSolver, MatchesEigenReferenceFixtures) {
  // Reference outputs captured from pinned Eigen 3.4.0 (commit 3147391d9)
  // evaluating -A.fullPivLu().inverse() * b.

  // 1. Nontrivial pivoted 4x4 with ridge lambda = 0.25.
  {
    const std::vector<double> xthx = {
        1.0, 2.0, -3.0, 0.5,
             5.0,  1.0, 4.0,
                  10.0, -2.0,
                         3.0,
    };
    const std::vector<double> xtg = {1.0, -2.0, 3.0, -4.0};
    const double expected[4] = {
        -1.6292963829404354, -0.47939535720712584, -0.32751484614000381, 2.0257333093395715};
    std::vector<double> out(4, 0.0);
    EXPECT_TRUE(Falcata::LinearLeafSolver::SolveNormalEquations(4, xthx.data(), xtg.data(), 0.25, out.data()));
    for (int i = 0; i < 4; ++i) {
      EXPECT_NEAR(out[i], expected[i], 1e-13) << "i=" << i;
    }
  }

  // 2. Rank-deficient 4x4 (col 2 == 2 * col 0), lambda = 0, consistent RHS.
  // Verifies the exact same column (col 0) is zeroed as in Eigen.
  {
    const std::vector<double> xthx = {
        30.0, 9.0,  60.0, 10.0,
              6.0,  18.0,  2.0,
                   120.0, 20.0,
                           4.0,
    };
    const std::vector<double> xtg = {-60.5, -14.5, -121.0, -22.0};
    const double expected[4] = {0.0, -0.5, 0.75, 2.0};
    std::vector<double> out(4, 99.0);
    EXPECT_TRUE(Falcata::LinearLeafSolver::SolveNormalEquations(4, xthx.data(), xtg.data(), 0.0, out.data()));
    EXPECT_DOUBLE_EQ(out[0], 0.0);
    for (int i = 1; i < 4; ++i) {
      EXPECT_NEAR(out[i], expected[i], 1e-13) << "i=" << i;
    }
  }

  // 3. Same rank-deficient 4x4 with INCONSISTENT RHS outside column space.
  {
    const std::vector<double> xthx = {
        30.0, 9.0,  60.0, 10.0,
              6.0,  18.0,  2.0,
                   120.0, 20.0,
                           4.0,
    };
    const std::vector<double> xtg = {-10.0, 3.0, -5.0, 7.0};
    const double expected[4] = {
        0.0, -8.6111111111111018, 5.4444444444444384, -24.666666666666643};
    std::vector<double> out(4, 99.0);
    EXPECT_TRUE(Falcata::LinearLeafSolver::SolveNormalEquations(4, xthx.data(), xtg.data(), 0.0, out.data()));
    EXPECT_DOUBLE_EQ(out[0], 0.0);
    for (int i = 1; i < 4; ++i) {
      EXPECT_NEAR(out[i], expected[i], 1e-11) << "i=" << i;
    }
  }

  // 4. Same duplicated features regularized with lambda = 0.5 (full rank).
  {
    const std::vector<double> xthx = {
        30.0, 9.0,  60.0, 10.0,
              6.0,  18.0,  2.0,
                   120.0, 20.0,
                           4.0,
    };
    const std::vector<double> xtg = {-60.5, -14.5, -121.0, -22.0};
    const double expected[4] = {
        0.26970954356846022, -0.34439834024895788, 0.53941908713693643, 2.3008298755186729};
    std::vector<double> out(4, 0.0);
    EXPECT_TRUE(Falcata::LinearLeafSolver::SolveNormalEquations(4, xthx.data(), xtg.data(), 0.5, out.data()));
    for (int i = 0; i < 4; ++i) {
      EXPECT_NEAR(out[i], expected[i], 1e-13) << "i=" << i;
    }
  }

  // 5. Indefinite symmetric 3x3 (negative hessians).
  {
    const std::vector<double> xthx = {
        -4.0, 1.5, -2.0,
              3.0,  0.5,
                   -1.0,
    };
    const std::vector<double> xtg = {2.0, -3.0, 1.0};
    const double expected[3] = {
        -14.70588235294089, 2.9411764705881929, 31.882352941175895};
    std::vector<double> out(3, 0.0);
    EXPECT_TRUE(Falcata::LinearLeafSolver::SolveNormalEquations(3, xthx.data(), xtg.data(), 0.1, out.data()));
    for (int i = 0; i < 3; ++i) {
      EXPECT_NEAR(out[i], expected[i], 1e-11) << "i=" << i;
    }
  }
}

TEST(LinearLeafSolver, WellConditionedStackAndHeapDims) {
  std::mt19937_64 rng(12345);
  std::normal_distribution<double> normal(0.0, 1.0);

  // Covers small leaves, the 32-dim stack boundary (31, 32, 33), and wide leaves.
  const int dims[] = {2, 5, 9, 10, 16, 31, 32, 33, 64, 128};
  for (int n : dims) {
    const int m = n * 2 + 4;
    std::vector<double> x(static_cast<size_t>(m) * static_cast<size_t>(n));
    for (int r = 0; r < m; ++r) {
      for (int c = 0; c < n - 1; ++c) {
        x[static_cast<size_t>(r) * n + c] = normal(rng);
      }
      x[static_cast<size_t>(r) * n + (n - 1)] = 1.0;
    }

    std::vector<double> xthx(static_cast<size_t>(n) * (n + 1) / 2, 0.0);
    std::vector<double> xtg(static_cast<size_t>(n), 0.0);
    size_t idx = 0;
    for (int i = 0; i < n; ++i) {
      for (int j = i; j < n; ++j) {
        double s = 0.0;
        for (int r = 0; r < m; ++r) {
          s += x[static_cast<size_t>(r) * n + i] * x[static_cast<size_t>(r) * n + j];
        }
        xthx[idx++] = s;
      }
      xtg[i] = normal(rng);
    }

    for (double lambda : {0.0, 0.01, 5.0}) {
      std::vector<double> coeffs(static_cast<size_t>(n), 0.0);
      EXPECT_TRUE(Falcata::LinearLeafSolver::SolveNormalEquations(
          n, xthx.data(), xtg.data(), lambda, coeffs.data()));
      for (double v : coeffs) {
        EXPECT_TRUE(std::isfinite(v));
      }
      EXPECT_LT(MaxRelResidual(n, xthx, xtg, lambda, coeffs), 1e-12)
          << "n=" << n << " lambda=" << lambda;
    }
  }
}

TEST(LinearLeafSolver, NonFiniteAndOverflowFailCleanly) {
  const double inf = std::numeric_limits<double>::infinity();
  const double qnan = std::numeric_limits<double>::quiet_NaN();

  // All-zero finite matrix succeeds with exact zeros.
  {
    const std::vector<double> xthx(6, 0.0);
    const std::vector<double> xtg = {1.0, -2.0, 3.0};
    std::vector<double> coeffs(3, 42.0);
    EXPECT_TRUE(Falcata::LinearLeafSolver::SolveNormalEquations(3, xthx.data(), xtg.data(), 0.0, coeffs.data()));
    for (double v : coeffs) {
      EXPECT_DOUBLE_EQ(v, 0.0);
    }
  }

  // Off-diagonal NaN next to finite nonzero pivots -> rejected (false), zeroed.
  {
    const std::vector<double> xthx = {1.0, qnan, 1.0};
    const std::vector<double> xtg = {1.0, 1.0};
    std::vector<double> coeffs(2, 42.0);
    EXPECT_FALSE(Falcata::LinearLeafSolver::SolveNormalEquations(2, xthx.data(), xtg.data(), 0.0, coeffs.data()));
    EXPECT_DOUBLE_EQ(coeffs[0], 0.0);
    EXPECT_DOUBLE_EQ(coeffs[1], 0.0);
  }

  // Diagonal NaN next to finite nonzero entries -> rejected (false), zeroed.
  {
    const std::vector<double> xthx = {qnan, 1.0, 2.0};
    const std::vector<double> xtg = {1.0, 2.0};
    std::vector<double> coeffs(2, 42.0);
    EXPECT_FALSE(Falcata::LinearLeafSolver::SolveNormalEquations(2, xthx.data(), xtg.data(), 0.0, coeffs.data()));
    EXPECT_DOUBLE_EQ(coeffs[0], 0.0);
    EXPECT_DOUBLE_EQ(coeffs[1], 0.0);
  }

  // NaN / Inf in RHS xtg -> rejected (false), zeroed.
  for (double bad : {qnan, inf, -inf}) {
    const std::vector<double> xthx = {2.0, 0.0, 2.0};
    const std::vector<double> xtg = {1.0, bad};
    std::vector<double> coeffs(2, 42.0);
    EXPECT_FALSE(Falcata::LinearLeafSolver::SolveNormalEquations(2, xthx.data(), xtg.data(), 0.0, coeffs.data()));
    EXPECT_DOUBLE_EQ(coeffs[0], 0.0);
    EXPECT_DOUBLE_EQ(coeffs[1], 0.0);
  }

  // +Inf in xthx -> rejected at input validation, zeroed.
  {
    const std::vector<double> xthx = {inf, 0.0, 0.0, 1.0, 0.0, 1.0};
    const std::vector<double> xtg = {1.0, 2.0, 3.0};
    std::vector<double> coeffs(3, 42.0);
    EXPECT_FALSE(Falcata::LinearLeafSolver::SolveNormalEquations(3, xthx.data(), xtg.data(), 0.0, coeffs.data()));
    for (double v : coeffs) {
      EXPECT_DOUBLE_EQ(v, 0.0);
    }
  }

  // Non-finite lambda rejected even for intercept-only (n == 1) systems.
  for (double bad : {qnan, inf, -inf}) {
    const double xthx[1] = {4.0};
    const double xtg[1] = {-10.0};
    double out[1] = {42.0};
    EXPECT_FALSE(Falcata::LinearLeafSolver::SolveNormalEquations(1, xthx, xtg, bad, out));
    EXPECT_DOUBLE_EQ(out[0], 0.0);
  }

  // Finite inputs that overflow during back-substitution -> rejected, zeroed.
  {
    const double xthx[1] = {1e-308};
    const double xtg[1] = {-1e308};
    double out[1] = {42.0};
    EXPECT_FALSE(Falcata::LinearLeafSolver::SolveNormalEquations(1, xthx, xtg, 0.0, out));
    EXPECT_DOUBLE_EQ(out[0], 0.0);
  }
}

TEST(LinearLeafSolver, SolveAndStorePrunesRefitsAndFallsBackOnNonFinite) {
  struct DatasetGuard {
    DatasetHandle handle = nullptr;
    ~DatasetGuard() {
      if (handle != nullptr) {
        FLC_DatasetFree(handle);
      }
    }
  };

  // 2-feature dataset (4 rows x 2 cols, row-major).
  const double values[] = {
      0.0, 10.0,
      1.0, 20.0,
      2.0, 30.0,
      3.0, 40.0,
  };
  DatasetGuard guard;
  ASSERT_EQ(FLC_DatasetCreateFromMat(
      values, C_API_DTYPE_FLOAT64, 4, 2, 1,
      "linear_tree=true min_data_in_bin=1 min_data_in_leaf=1 feature_pre_filter=false verbosity=-1",
      nullptr, &guard.handle), 0);
  const auto* dataset = static_cast<const Falcata::Dataset*>(guard.handle);

  Falcata::Tree tree(2, false, true);
  tree.SetLeafOutput(0, 7.25);

  // Non-refit: diagonal A = diag(2, 2, 4), xtg = [-4, -1e-40, -12]
  // -> coeffs = [2.0, 5e-41 (pruned below kZeroThreshold), const = 3.0].
  const double xthx[6] = {
      2.0, 0.0, 0.0,
           2.0, 0.0,
                4.0,
  };
  const double xtg[3] = {-4.0, -1e-40, -12.0};
  Falcata::LinearLeafSolver::SolveAndStore(
      &tree, /*leaf=*/0, /*num_feat=*/2, xthx, xtg, {0, 1}, dataset,
      /*lambda=*/0.0, /*is_refit=*/false, /*decay_rate=*/0.0, /*shrinkage=*/0.0,
      /*old_coeff_idx=*/{});
  ASSERT_EQ(tree.LeafFeaturesInner(0).size(), 1u);
  EXPECT_EQ(tree.LeafFeaturesInner(0)[0], 0);
  ASSERT_EQ(tree.LeafFeatures(0).size(), 1u);
  EXPECT_EQ(tree.LeafFeatures(0)[0], dataset->RealFeatureIndex(0));
  ASSERT_EQ(tree.LeafCoeffs(0).size(), 1u);
  EXPECT_NEAR(tree.LeafCoeffs(0)[0], 2.0, 1e-14);
  EXPECT_NEAR(tree.LeafConst(0), 3.0, 1e-14);

  // Refit with old_coeff_idx remap: pretend leaf previously had 2 coeffs [10.0, 20.0]
  // and refit only fits feature 1 (mapped to old_coeff_idx[0] = 1).
  tree.SetLeafCoeffs(0, {10.0, 20.0});
  tree.SetLeafConst(0, 5.0);
  // 1-feature system: diag(2, 4), xtg = [-8, -12] => new coeff = 4.0, new const = 3.0
  // decay = 0.6, shrinkage = 0.5:
  //   coeff = 0.6 * 20.0 + 0.4 * 4.0 * 0.5 = 12.8
  //   const = 0.6 * 5.0  + 0.4 * 3.0 * 0.5 = 3.6
  const double refit_xthx[3] = {2.0, 0.0, 4.0};
  const double refit_xtg[2] = {-8.0, -12.0};
  Falcata::LinearLeafSolver::SolveAndStore(
      &tree, /*leaf=*/0, /*num_feat=*/1, refit_xthx, refit_xtg, {1}, dataset,
      /*lambda=*/0.0, /*is_refit=*/true, /*decay_rate=*/0.6, /*shrinkage=*/0.5,
      /*old_coeff_idx=*/{1});
  ASSERT_EQ(tree.LeafFeaturesInner(0).size(), 1u);
  EXPECT_EQ(tree.LeafFeaturesInner(0)[0], 1);
  ASSERT_EQ(tree.LeafCoeffs(0).size(), 1u);
  EXPECT_NEAR(tree.LeafCoeffs(0)[0], 12.8, 1e-14);
  EXPECT_NEAR(tree.LeafConst(0), 3.6, 1e-14);

  // Non-finite input on non-refit falls back to LeafOutput(0) = 7.25 and clears coeffs.
  const double nan_xthx[3] = {std::numeric_limits<double>::quiet_NaN(), 0.0, 4.0};
  Falcata::LinearLeafSolver::SolveAndStore(
      &tree, /*leaf=*/0, /*num_feat=*/1, nan_xthx, refit_xtg, {1}, dataset,
      /*lambda=*/0.0, /*is_refit=*/false, /*decay_rate=*/0.0, /*shrinkage=*/0.0,
      /*old_coeff_idx=*/{});
  EXPECT_TRUE(tree.LeafFeaturesInner(0).empty());
  EXPECT_TRUE(tree.LeafFeatures(0).empty());
  EXPECT_TRUE(tree.LeafCoeffs(0).empty());
  EXPECT_DOUBLE_EQ(tree.LeafConst(0), 7.25);

  // Non-finite input on refit blends LeafOutput(0) = 7.25 and decays old coeffs.
  tree.SetLeafCoeffs(0, {10.0, 20.0});
  tree.SetLeafConst(0, 5.0);
  Falcata::LinearLeafSolver::SolveAndStore(
      &tree, /*leaf=*/0, /*num_feat=*/1, nan_xthx, refit_xtg, {1}, dataset,
      /*lambda=*/0.0, /*is_refit=*/true, /*decay_rate=*/0.6, /*shrinkage=*/0.5,
      /*old_coeff_idx=*/{1});
  ASSERT_EQ(tree.LeafCoeffs(0).size(), 1u);
  EXPECT_NEAR(tree.LeafCoeffs(0)[0], 0.6 * 20.0, 1e-14);
  EXPECT_NEAR(tree.LeafConst(0), 0.6 * 5.0 + 0.4 * 7.25 * 0.5, 1e-14);
}

TEST(LinearLeafSolver, StabilizedSolveIsAffineAndWeightScaleInvariantAndBounded) {
  struct DatasetGuard {
    DatasetHandle handle = nullptr;
    ~DatasetGuard() {
      if (handle != nullptr) {
        FLC_DatasetFree(handle);
      }
    }
  };

  // Build base dataset with 200 rows x 2 features and evaluate stabilized linear fits
  // under affine feature rescaling x -> a*x + b and weight scaling (g, h) -> w*(g, h).
  constexpr int kRows = 200;
  constexpr int kCols = 2;
  std::mt19937_64 rng(2026);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::vector<double> base_x(static_cast<size_t>(kRows * kCols));
  for (int i = 0; i < kRows * kCols; ++i) {
    base_x[static_cast<size_t>(i)] = normal(rng);
  }

  // Construct an ill-conditioned small-Hessian leaf (1 dominant row + 5 tiny-Hessian rows,
  // with one tiny-Hessian row carrying an O(1) gradient, mirroring #1489 / #1490).
  const double row_h[6] = {0.25, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4};
  const double row_g[6] = {0.05, -0.95, 0.1, -0.2, 0.05, -0.1};

  auto fit_and_eval = [&](bool stabilize, double feat_scale, double feat_shift, double weight_scale,
                          double max_delta_step, double* out_pred0, double* out_pred1) {
    std::vector<double> x(static_cast<size_t>(kRows * kCols));
    for (int i = 0; i < kRows * kCols; ++i) {
      x[static_cast<size_t>(i)] = base_x[static_cast<size_t>(i)] * feat_scale + feat_shift;
    }
    DatasetGuard guard;
    ASSERT_EQ(FLC_DatasetCreateFromMat(
                  x.data(), C_API_DTYPE_FLOAT64, kRows, kCols, 1,
                  "device_type=cpu linear_tree=true min_data_in_bin=1 min_data_in_leaf=1 "
                  "feature_pre_filter=false verbosity=-1",
                  nullptr, &guard.handle),
              0);
    const auto* dataset = static_cast<const Falcata::Dataset*>(guard.handle);

    // Accumulate normal equations on rows 0..5.
    double xthx[6] = {0.0};
    double xtg[3] = {0.0};
    for (int r = 0; r < 6; ++r) {
      const double xr[3] = {x[static_cast<size_t>(r * kCols + 0)],
                            x[static_cast<size_t>(r * kCols + 1)], 1.0};
      const double g = row_g[r] * weight_scale;
      const double h = row_h[r] * weight_scale;
      int idx = 0;
      for (int a = 0; a < 3; ++a) {
        xtg[a] += xr[a] * g;
        for (int b = a; b < 3; ++b) {
          xthx[idx++] += xr[a] * xr[b] * h;
        }
      }
    }

    Falcata::Tree tree(2, false, true);
    tree.SetLeafOutput(0, 1.0);
    Falcata::LinearLeafSolver::SolveOptions opts;
    opts.stabilize = stabilize;
    opts.use_hessian_prior = stabilize;
    opts.leaf_count = 6;
    opts.tree_mean_h = 0.2 * weight_scale;
    opts.max_delta_step = max_delta_step;

    Falcata::LinearLeafSolver::SolveAndStore(
        &tree, /*leaf=*/0, /*num_feat=*/2, xthx, xtg, {0, 1}, dataset,
        /*lambda=*/0.0, /*is_refit=*/false, /*decay_rate=*/0.0, /*shrinkage=*/0.0,
        /*old_coeff_idx=*/{}, opts);

    auto eval_row = [&](int r) {
      double s = tree.LeafConst(0);
      const auto& feats = tree.LeafFeaturesInner(0);
      const auto& coeffs = tree.LeafCoeffs(0);
      for (size_t k = 0; k < feats.size(); ++k) {
        s += coeffs[k] * x[static_cast<size_t>(r * kCols + feats[k])];
      }
      return s;
    };
    *out_pred0 = eval_row(0);
    *out_pred1 = eval_row(50);
  };

  double p0_raw = 0.0, p1_raw = 0.0;
  fit_and_eval(false, 1.0, 0.0, 1.0, 0.0, &p0_raw, &p1_raw);

  double p0_ref = 0.0, p1_ref = 0.0;
  fit_and_eval(true, 1.0, 0.0, 1.0, 0.0, &p0_ref, &p1_ref);
  EXPECT_TRUE(std::isfinite(p0_ref) && std::isfinite(p1_ref));
  // Stabilized solve dramatically damps the unregularized small-Hessian blowup.
  EXPECT_LT(std::abs(p1_ref), 0.1 * std::abs(p1_raw));

  // Pure feature rescaling (x -> a*x) preserves predictions tightly.
  for (double a : {1e-3, 1e3}) {
    double p0 = 0.0, p1 = 0.0;
    fit_and_eval(true, a, 0.0, 1.0, 0.0, &p0, &p1);
    EXPECT_NEAR(p0, p0_ref, 1e-4 * std::max(1.0, std::abs(p0_ref))) << "a=" << a;
    EXPECT_NEAR(p1, p1_ref, 1e-4 * std::max(1.0, std::abs(p1_ref))) << "a=" << a;
  }
  // Affine shift (x -> x + b) stays bounded and close (within BinMapper bin-boundary discretization).
  {
    double p0 = 0.0, p1 = 0.0;
    fit_and_eval(true, 1.0, 50.0, 1.0, 0.0, &p0, &p1);
    EXPECT_NEAR(p0, p0_ref, 0.05 * std::max(1.0, std::abs(p0_ref)));
    EXPECT_NEAR(p1, p1_ref, 0.10 * std::max(1.0, std::abs(p1_ref)));
  }
  // Uniform weight scaling ((g, h) -> w*(g, h)) is exact up to floating-point rounding.
  for (double w : {1e-3, 1e3}) {
    double p0 = 0.0, p1 = 0.0;
    fit_and_eval(true, 1.0, 0.0, w, 0.0, &p0, &p1);
    EXPECT_NEAR(p0, p0_ref, 1e-11 * std::max(1.0, std::abs(p0_ref))) << "w=" << w;
    EXPECT_NEAR(p1, p1_ref, 1e-11 * std::max(1.0, std::abs(p1_ref))) << "w=" << w;
  }

  // With max_delta_step > 0, both intercept-only and linear leaves obey the step bound.
  double p0_cap = 0.0, p1_cap = 0.0;
  fit_and_eval(true, 1.0, 0.0, 1.0, 2.0, &p0_cap, &p1_cap);
  EXPECT_TRUE(std::isfinite(p0_cap) && std::isfinite(p1_cap));
  EXPECT_LT(std::abs(p0_cap), 10.0);
  EXPECT_LT(std::abs(p1_cap), 10.0);

  // Intercept-only (num_feat == 0) respects max_delta_step.
  {
    Falcata::Tree tree(2, false, true);
    tree.SetLeafOutput(0, 5.0);
    const double xthx[1] = {1e-4};
    const double xtg[1] = {-1.0};
    Falcata::LinearLeafSolver::SolveOptions opts;
    opts.stabilize = true;
    opts.use_hessian_prior = true;
    opts.leaf_count = 10;
    opts.tree_mean_h = 0.1;
    opts.max_delta_step = 3.5;
    Falcata::LinearLeafSolver::SolveAndStore(
        &tree, /*leaf=*/0, /*num_feat=*/0, xthx, xtg, {}, nullptr,
        /*lambda=*/0.0, /*is_refit=*/false, /*decay_rate=*/0.0, /*shrinkage=*/0.0,
        /*old_coeff_idx=*/{}, opts);
    EXPECT_DOUBLE_EQ(tree.LeafConst(0), 3.5);
  }

  // Config::AutoStepLimit covers survival_cox for GBDT/DART when max_delta_step < 0.
  {
    Falcata::Config cfg;
    cfg.Set({{"device_type", "cpu"}, {"objective", "survival_cox"}, {"learning_rate", "0.1"}});
    EXPECT_DOUBLE_EQ(cfg.max_delta_step, 10.0);
    Falcata::Config cfg_off;
    cfg_off.Set({{"device_type", "cpu"}, {"objective", "survival_cox"}, {"learning_rate", "0.1"},
                 {"max_delta_step", "0"}});
    EXPECT_DOUBLE_EQ(cfg_off.max_delta_step, 0.0);
  }
}

TEST(LinearLeafSolver, StabilizedEdgeCasesAndInvariants) {
  struct DatasetGuard {
    DatasetHandle handle = nullptr;
    ~DatasetGuard() {
      if (handle != nullptr) {
        FLC_DatasetFree(handle);
      }
    }
  };

  auto make_dataset = [](const std::vector<double>& x, int rows, int cols, DatasetGuard* guard) {
    ASSERT_EQ(FLC_DatasetCreateFromMat(
                  x.data(), C_API_DTYPE_FLOAT64, rows, cols, 1,
                  "device_type=cpu linear_tree=true min_data_in_bin=1 min_data_in_leaf=1 "
                  "feature_pre_filter=false verbosity=-1",
                  nullptr, &guard->handle),
              0);
  };

  auto build_normal_eq = [](const std::vector<double>& x, int rows, int cols,
                            const std::vector<double>& g, const std::vector<double>& h,
                            std::vector<double>* xthx, std::vector<double>* xtg) {
    const int dim = cols + 1;
    xthx->assign(static_cast<size_t>(dim * (dim + 1) / 2), 0.0);
    xtg->assign(static_cast<size_t>(dim), 0.0);
    std::vector<double> row(static_cast<size_t>(dim), 1.0);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; ++c) {
        row[static_cast<size_t>(c)] = x[static_cast<size_t>(r * cols + c)];
      }
      row[static_cast<size_t>(cols)] = 1.0;
      size_t idx = 0;
      for (int a = 0; a < dim; ++a) {
        (*xtg)[static_cast<size_t>(a)] += row[static_cast<size_t>(a)] * g[static_cast<size_t>(r)];
        for (int b = a; b < dim; ++b) {
          (*xthx)[idx++] +=
              row[static_cast<size_t>(a)] * row[static_cast<size_t>(b)] * h[static_cast<size_t>(r)];
        }
      }
    }
  };

  // 1. Fixed-Hessian objective (use_hessian_prior == false) with max_delta_step == 0
  // matches raw SolveNormalEquations bit-for-bit.
  {
    EXPECT_TRUE(Falcata::LinearLeafSolver::IsFixedHessianObjective("regression"));
    EXPECT_TRUE(Falcata::LinearLeafSolver::IsFixedHessianObjective("quantile"));
    EXPECT_FALSE(Falcata::LinearLeafSolver::IsFixedHessianObjective("binary"));
    EXPECT_FALSE(Falcata::LinearLeafSolver::IsFixedHessianObjective("survival_cox"));

    const std::vector<double> x = {0.0, 1.0, 1.0, 3.0, 2.0, 2.0, 3.0, 5.0};
    const std::vector<double> g = {-1.0, -3.5, -2.5, -6.0};
    const std::vector<double> h = {2.0, 2.0, 2.0, 2.0};
    DatasetGuard guard;
    make_dataset(x, 4, 2, &guard);
    const auto* ds = static_cast<const Falcata::Dataset*>(guard.handle);
    std::vector<double> xthx, xtg;
    build_normal_eq(x, 4, 2, g, h, &xthx, &xtg);

    Falcata::Tree t_raw(2, false, true);
    Falcata::Tree t_const(2, false, true);
    Falcata::LinearLeafSolver::SolveOptions raw_opts;
    raw_opts.stabilize = false;
    Falcata::LinearLeafSolver::SolveOptions const_opts;
    const_opts.stabilize = true;
    const_opts.use_hessian_prior = false;
    const_opts.leaf_count = 4;
    const_opts.tree_mean_h = 2.0;
    const_opts.max_delta_step = 0.0;

    Falcata::LinearLeafSolver::SolveAndStore(
        &t_raw, 0, 2, xthx.data(), xtg.data(), {0, 1}, ds, 0.05, false, 0.0, 0.0, {}, raw_opts);
    Falcata::LinearLeafSolver::SolveAndStore(
        &t_const, 0, 2, xthx.data(), xtg.data(), {0, 1}, ds, 0.05, false, 0.0, 0.0, {}, const_opts);
    EXPECT_EQ(t_const.LeafConst(0), t_raw.LeafConst(0));
    EXPECT_EQ(t_const.LeafCoeffs(0), t_raw.LeafCoeffs(0));
    EXPECT_EQ(t_const.LeafFeatures(0), t_raw.LeafFeatures(0));
  }

  // 2. Artificial zero-bin exclusion: strictly positive offset {2001..2004} must match {1..4}
  // (if the synthetic zero bin were included, {2001..2004} would get span ~2003 vs ~3).
  {
    const std::vector<double> x0 = {1.0, 2.0, 3.0, 4.0};
    const std::vector<double> x_shift = {2001.0, 2002.0, 2003.0, 2004.0};
    const std::vector<double> g = {-1.0, 0.2, -0.5, 1.3};
    const std::vector<double> h = {0.2, 0.01, 0.01, 0.02};
    DatasetGuard g0, gs;
    make_dataset(x0, 4, 1, &g0);
    make_dataset(x_shift, 4, 1, &gs);
    std::vector<double> xthx0, xtg0, xthxs, xtgs;
    build_normal_eq(x0, 4, 1, g, h, &xthx0, &xtg0);
    build_normal_eq(x_shift, 4, 1, g, h, &xthxs, &xtgs);

    Falcata::LinearLeafSolver::SolveOptions opts;
    opts.stabilize = true;
    opts.use_hessian_prior = true;
    opts.leaf_count = 4;
    opts.tree_mean_h = 0.06;

    std::vector<double> scales0, scaless;
    Falcata::LinearLeafSolver::ComputeFeatureRobustScales(
        static_cast<const Falcata::Dataset*>(g0.handle), &scales0);
    Falcata::LinearLeafSolver::ComputeFeatureRobustScales(
        static_cast<const Falcata::Dataset*>(gs.handle), &scaless);
    ASSERT_EQ(scales0.size(), 1u);
    ASSERT_EQ(scaless.size(), 1u);
    EXPECT_DOUBLE_EQ(scales0[0], Falcata::LinearLeafSolver::FeatureRobustScale(
        static_cast<const Falcata::Dataset*>(g0.handle), 0));
    EXPECT_NEAR(scaless[0], scales0[0], 1e-12);

    opts.feature_scales = scales0.data();
    opts.num_feature_scales = static_cast<int>(scales0.size());
    Falcata::Tree t0(2, false, true);
    Falcata::Tree ts(2, false, true);
    Falcata::LinearLeafSolver::SolveAndStore(
        &t0, 0, 1, xthx0.data(), xtg0.data(), {0},
        static_cast<const Falcata::Dataset*>(g0.handle), 0.0, false, 0.0, 0.0, {}, opts);
    opts.feature_scales = scaless.data();
    opts.num_feature_scales = static_cast<int>(scaless.size());
    Falcata::LinearLeafSolver::SolveAndStore(
        &ts, 0, 1, xthxs.data(), xtgs.data(), {0},
        static_cast<const Falcata::Dataset*>(gs.handle), 0.0, false, 0.0, 0.0, {}, opts);
    ASSERT_EQ(t0.LeafCoeffs(0).size(), 1u);
    ASSERT_EQ(ts.LeafCoeffs(0).size(), 1u);
    EXPECT_NEAR(ts.LeafCoeffs(0)[0], t0.LeafCoeffs(0)[0], 1e-6);
    const double p0 = t0.LeafConst(0) + t0.LeafCoeffs(0)[0] * 3.0;
    const double ps = ts.LeafConst(0) + ts.LeafCoeffs(0)[0] * 2003.0;
    EXPECT_NEAR(ps, p0, 1e-5);
  }

  // 3. Jacobi diagonal equilibration: a tiny-scale feature (1e-10) with lambda > 0
  // must NOT inflate max_pivot and wipe out an unrelated normal-scale feature.
  {
    const std::vector<double> x = {
        -1e-10, 0.0,
         0.0,   1.0,
         0.5e-10, 2.0,
         1e-10, 3.0,
    };
    const std::vector<double> g = {-1.0, -3.0, -5.0, -7.0};
    const std::vector<double> h = {1.0, 1.0, 1.0, 1.0};
    DatasetGuard guard;
    make_dataset(x, 4, 2, &guard);
    const auto* ds = static_cast<const Falcata::Dataset*>(guard.handle);
    std::vector<double> xthx, xtg;
    build_normal_eq(x, 4, 2, g, h, &xthx, &xtg);

    Falcata::LinearLeafSolver::SolveOptions opts;
    opts.stabilize = true;
    opts.use_hessian_prior = true;
    opts.leaf_count = 4;
    opts.tree_mean_h = 1.0;

    Falcata::Tree tree(2, false, true);
    Falcata::LinearLeafSolver::SolveAndStore(
        &tree, 0, 2, xthx.data(), xtg.data(), {0, 1}, ds, 0.05, false, 0.0, 0.0, {}, opts);
    double slope_feat1 = 0.0;
    const auto& feats = tree.LeafFeaturesInner(0);
    const auto& coeffs = tree.LeafCoeffs(0);
    for (size_t i = 0; i < feats.size(); ++i) {
      if (feats[i] == 1) slope_feat1 = coeffs[i];
    }
    EXPECT_NEAR(slope_feat1, 2.0, 0.1);
  }

  // 4. Large-offset catastrophic cancellation (x + 1e7): unidentifiable feature slope
  // is dropped cleanly rather than fitting noise against the prior.
  {
    const std::vector<double> x = {1e7, 1e7 + 1e-4, 1e7 + 2e-4, 1e7 + 3e-4};
    const std::vector<double> g = {-1.0, 1.0, -1.0, 1.0};
    const std::vector<double> h = {0.5, 0.5, 0.5, 0.5};
    DatasetGuard guard;
    make_dataset(x, 4, 1, &guard);
    const auto* ds = static_cast<const Falcata::Dataset*>(guard.handle);
    std::vector<double> xthx, xtg;
    build_normal_eq(x, 4, 1, g, h, &xthx, &xtg);

    Falcata::LinearLeafSolver::SolveOptions opts;
    opts.stabilize = true;
    opts.use_hessian_prior = true;
    opts.leaf_count = 4;
    opts.tree_mean_h = 0.5;
    opts.max_delta_step = 5.0;

    Falcata::Tree tree(2, false, true);
    tree.SetLeafOutput(0, 0.0);
    Falcata::LinearLeafSolver::SolveAndStore(
        &tree, 0, 1, xthx.data(), xtg.data(), {0}, ds, 0.0, false, 0.0, 0.0, {}, opts);
    EXPECT_TRUE(tree.LeafCoeffs(0).empty());
    EXPECT_NEAR(tree.LeafConst(0), 0.0, 1e-12);
  }

  // 5. Genuinely negative Hessian curvature (indefinite system) falls back cleanly
  // without clamping negative diagonal to 0, and respects max_delta_step > 0.
  {
    const std::vector<double> x = {0.0, 1.0, 2.0, 3.0};
    const std::vector<double> g = {-1.0, 0.5, -0.5, 1.0};
    const std::vector<double> h = {1.0, 1.0, 2.0, -1.0};
    DatasetGuard guard;
    make_dataset(x, 4, 1, &guard);
    const auto* ds = static_cast<const Falcata::Dataset*>(guard.handle);
    std::vector<double> xthx, xtg;
    build_normal_eq(x, 4, 1, g, h, &xthx, &xtg);

    Falcata::LinearLeafSolver::SolveOptions opts_cap;
    opts_cap.stabilize = true;
    opts_cap.use_hessian_prior = true;
    opts_cap.leaf_count = 4;
    opts_cap.tree_mean_h = 1.0;
    opts_cap.max_delta_step = 2.5;

    Falcata::Tree t_cap(2, false, true);
    t_cap.SetLeafOutput(0, 1.25);
    Falcata::LinearLeafSolver::SolveAndStore(
        &t_cap, 0, 1, xthx.data(), xtg.data(), {0}, ds, 0.0, false, 0.0, 0.0, {}, opts_cap);
    EXPECT_TRUE(t_cap.LeafCoeffs(0).empty());
    EXPECT_DOUBLE_EQ(t_cap.LeafConst(0), 1.25);

    // Without max_delta_step, falls back to uncentered SolveNormalEquations (no artificial clamp).
    Falcata::LinearLeafSolver::SolveOptions opts_nocap;
    opts_nocap.stabilize = true;
    opts_nocap.use_hessian_prior = true;
    opts_nocap.leaf_count = 4;
    opts_nocap.tree_mean_h = 1.0;
    opts_nocap.max_delta_step = 0.0;

    Falcata::Tree t_raw(2, false, true);
    Falcata::Tree t_nocap(2, false, true);
    Falcata::LinearLeafSolver::SolveAndStore(
        &t_raw, 0, 1, xthx.data(), xtg.data(), {0}, ds, 0.0, false, 0.0, 0.0, {});
    Falcata::LinearLeafSolver::SolveAndStore(
        &t_nocap, 0, 1, xthx.data(), xtg.data(), {0}, ds, 0.0, false, 0.0, 0.0, {}, opts_nocap);
    EXPECT_EQ(t_nocap.LeafConst(0), t_raw.LeafConst(0));
    EXPECT_EQ(t_nocap.LeafCoeffs(0), t_raw.LeafCoeffs(0));
  }

  // 6. Zero-Hessian complete rows with nonzero gradient and max_delta_step > 0 must fall back
  // to bounded LeafOutput; all-zero (xthx==0, xtg==0) refit applies decay_rate ONCE.
  {
    const std::vector<double> x = {0.0, 1.0, 2.0, 3.0};
    const std::vector<double> g = {-100.0, -200.0, -300.0, -400.0};
    const std::vector<double> h = {0.0, 0.0, 0.0, 0.0};
    DatasetGuard guard;
    make_dataset(x, 4, 1, &guard);
    const auto* ds = static_cast<const Falcata::Dataset*>(guard.handle);
    std::vector<double> xthx, xtg;
    build_normal_eq(x, 4, 1, g, h, &xthx, &xtg);

    Falcata::LinearLeafSolver::SolveOptions opts;
    opts.stabilize = true;
    opts.use_hessian_prior = true;
    opts.leaf_count = 4;
    opts.tree_mean_h = 0.1;
    opts.max_delta_step = 3.0;

    Falcata::Tree tree(2, false, true);
    tree.SetLeafOutput(0, 3.0);
    Falcata::LinearLeafSolver::SolveAndStore(
        &tree, 0, 1, xthx.data(), xtg.data(), {0}, ds, 0.1, false, 0.0, 0.0, {}, opts);
    EXPECT_TRUE(tree.LeafCoeffs(0).empty());
    EXPECT_DOUBLE_EQ(tree.LeafConst(0), 3.0);

    // Zero-weight refit (xthx == 0, xtg == 0): decays old_const and old_coeffs once.
    const std::vector<double> zero_xthx(3, 0.0);
    const std::vector<double> zero_xtg(2, 0.0);
    Falcata::Tree t_refit(2, false, true);
    t_refit.SetLeafOutput(0, 0.5);  // already decayed by SetRefitLeafOutputs
    t_refit.SetLeafConst(0, 1.0);
    t_refit.SetLeafCoeffs(0, {0.4});
    t_refit.SetLeafFeatures(0, {0});
    t_refit.SetLeafFeaturesInner(0, {0});
    Falcata::LinearLeafSolver::SolveAndStore(
        &t_refit, 0, 1, zero_xthx.data(), zero_xtg.data(), {0}, ds, 0.0, true, 0.5, 1.0, {0}, opts);
    ASSERT_EQ(t_refit.LeafCoeffs(0).size(), 1u);
    EXPECT_DOUBLE_EQ(t_refit.LeafCoeffs(0)[0], 0.2);
    EXPECT_DOUBLE_EQ(t_refit.LeafConst(0), 0.5);
  }

  // 7. Pruned tiny slope on huge-scale feature (x ~ 1e35) including post-Shrinkage pruning
  // must not corrupt LeafConst.
  {
    const std::vector<double> x = {1.5e38, 1.5e38 + 1e34, 1.5e38 + 2e34, 1.5e38 + 3e34};
    const std::vector<double> g = {-1.0, -2.0, -3.0, -4.0};
    const std::vector<double> h = {1.0, 1.0, 1.0, 1.0};
    DatasetGuard guard;
    make_dataset(x, 4, 1, &guard);
    const auto* ds = static_cast<const Falcata::Dataset*>(guard.handle);
    std::vector<double> xthx, xtg;
    build_normal_eq(x, 4, 1, g, h, &xthx, &xtg);

    Falcata::LinearLeafSolver::SolveOptions opts;
    opts.stabilize = true;
    opts.use_hessian_prior = true;
    opts.leaf_count = 4;
    opts.tree_mean_h = 1.0;
    opts.learning_rate = 0.1;

    Falcata::Tree tree(2, false, true);
    Falcata::LinearLeafSolver::SolveAndStore(
        &tree, 0, 1, xthx.data(), xtg.data(), {0}, ds, 0.0, false, 0.0, 0.0, {}, opts);
    tree.Shrinkage(0.1);
    EXPECT_TRUE(tree.LeafCoeffs(0).empty());
    EXPECT_NEAR(tree.LeafConst(0), 0.25, 1e-10);
  }

  // 8. Complete-row min_sum_hessian guard: when hl < min_sum_hessian on non-refit,
  // falls back to tree->LeafOutput(leaf) rather than fitting an ill-conditioned model.
  {
    const std::vector<double> x = {0.0, 1.0, 2.0, 3.0};
    const std::vector<double> g = {-1.0, 0.0, 0.0, 0.0};
    const std::vector<double> h = {1e-8, 1e-8, 1e-8, 1e-8};
    DatasetGuard guard;
    make_dataset(x, 4, 1, &guard);
    const auto* ds = static_cast<const Falcata::Dataset*>(guard.handle);
    std::vector<double> xthx, xtg;
    build_normal_eq(x, 4, 1, g, h, &xthx, &xtg);

    Falcata::LinearLeafSolver::SolveOptions opts;
    opts.stabilize = true;
    opts.use_hessian_prior = true;
    opts.leaf_count = 4;
    opts.tree_mean_h = 1e-4;
    opts.min_sum_hessian = 1e-3;

    Falcata::Tree tree(2, false, true);
    tree.SetLeafOutput(0, 2.5);
    Falcata::LinearLeafSolver::SolveAndStore(
        &tree, 0, 1, xthx.data(), xtg.data(), {0}, ds, 0.0, false, 0.0, 0.0, {}, opts);
    EXPECT_TRUE(tree.LeafCoeffs(0).empty());
    EXPECT_DOUBLE_EQ(tree.LeafConst(0), 2.5);
  }

  // 9. Summation rounding on a 1,000,000-row constant-in-leaf feature drops ONLY that
  // feature while keeping the linear slope on the second non-constant feature.
  {
    const std::vector<double> x = {5.0, 0.0, 5.0, 1.0, 5.0, 2.0, 5.0, 3.0};
    DatasetGuard guard;
    make_dataset(x, 4, 2, &guard);
    const auto* ds = static_cast<const Falcata::Dataset*>(guard.handle);
    // Simulate a 1,000,000-row leaf where feat 0 is constant at 5.0 with negative rounding
    // s_00 = xthx_00 - hl * mu_0^2 = -1e-11 * xthx_00, while feat 1 has genuine variance.
    const double hl = 1e6;
    const double mu0 = 5.0;
    const double mu1 = 1.5;
    const double xthx_00 = hl * mu0 * mu0 * (1.0 - 1e-11);
    const double xthx_01 = hl * mu0 * mu1;
    const double xthx_02 = hl * mu0;
    const double xthx_11 = hl * (mu1 * mu1 + 1.25);
    const double xthx_12 = hl * mu1;
    const double xthx[6] = {xthx_00, xthx_01, xthx_02, xthx_11, xthx_12, hl};
    // g = -2 * (x1 - mu1) -> xtg = [0, -2 * 1.25 * hl, 0]
    const double xtg[3] = {0.0, -2.5 * hl, 0.0};

    Falcata::LinearLeafSolver::SolveOptions opts;
    opts.stabilize = true;
    opts.use_hessian_prior = true;
    opts.leaf_count = 1000000;
    opts.tree_mean_h = 1.0;
    opts.max_delta_step = 10.0;

    Falcata::Tree tree(2, false, true);
    tree.SetLeafOutput(0, 0.0);
    Falcata::LinearLeafSolver::SolveAndStore(
        &tree, 0, 2, xthx, xtg, {0, 1}, ds, 0.0, false, 0.0, 0.0, {}, opts);
    ASSERT_EQ(tree.LeafFeaturesInner(0).size(), 1u);
    EXPECT_EQ(tree.LeafFeaturesInner(0)[0], 1);
    EXPECT_NEAR(tree.LeafCoeffs(0)[0], 2.0, 1e-4);
  }

  // 10. Heap path (num_feat = 40 > kStackMaxDim = 32) + refit path with stabilization.
  {
    constexpr int kRows = 120;
    constexpr int kCols = 40;
    std::mt19937_64 rng(99);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::vector<double> x(static_cast<size_t>(kRows * kCols));
    std::vector<double> g(static_cast<size_t>(kRows));
    std::vector<double> h(static_cast<size_t>(kRows));
    for (int r = 0; r < kRows; ++r) {
      for (int c = 0; c < kCols; ++c) {
        x[static_cast<size_t>(r * kCols + c)] = normal(rng);
      }
      g[static_cast<size_t>(r)] = -0.5 * x[static_cast<size_t>(r * kCols)] + 0.1 * normal(rng);
      h[static_cast<size_t>(r)] = (r < 5) ? 0.5 : 1e-3;
    }
    DatasetGuard guard;
    make_dataset(x, kRows, kCols, &guard);
    const auto* ds = static_cast<const Falcata::Dataset*>(guard.handle);
    std::vector<double> xthx, xtg;
    build_normal_eq(x, kRows, kCols, g, h, &xthx, &xtg);

    std::vector<int> feats(static_cast<size_t>(kCols));
    for (int c = 0; c < kCols; ++c) feats[static_cast<size_t>(c)] = c;

    Falcata::LinearLeafSolver::SolveOptions opts;
    opts.stabilize = true;
    opts.use_hessian_prior = true;
    opts.leaf_count = kRows;
    opts.tree_mean_h = 0.05;
    opts.max_delta_step = 5.0;

    Falcata::Tree tree(2, false, true);
    tree.SetLeafOutput(0, 0.0);
    Falcata::LinearLeafSolver::SolveAndStore(
        &tree, 0, kCols, xthx.data(), xtg.data(), feats, ds, 0.0, false, 0.0, 0.0, {}, opts);
    EXPECT_TRUE(std::isfinite(tree.LeafConst(0)));
    ASSERT_EQ(tree.LeafFeaturesInner(0).size(), static_cast<size_t>(kCols));
    for (double v : tree.LeafCoeffs(0)) {
      EXPECT_TRUE(std::isfinite(v));
      EXPECT_LT(std::abs(v), 50.0);
    }

    // Now refit the fitted 40-feature leaf with stabilized options.
    std::vector<int> old_idx(static_cast<size_t>(kCols));
    for (size_t i = 0; i < old_idx.size(); ++i) old_idx[i] = static_cast<int>(i);
    Falcata::LinearLeafSolver::SolveAndStore(
        &tree, 0, kCols, xthx.data(), xtg.data(), feats, ds, 0.0, true, 0.7, 0.1, old_idx, opts);
    EXPECT_TRUE(std::isfinite(tree.LeafConst(0)));
    ASSERT_EQ(tree.LeafCoeffs(0).size(), static_cast<size_t>(kCols));
    for (double v : tree.LeafCoeffs(0)) {
      EXPECT_TRUE(std::isfinite(v));
    }
  }
}
