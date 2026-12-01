/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <Falcata/c_api.h>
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
