/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "../../src/boosting/ibug.hpp"

namespace Falcata {
namespace {

TEST(IBUG, ExactCountAndNormalizedAffinityAndTieBreaking) {
  const std::vector<int32_t> tr_leaves = {
      0, 0, 0,
      0, 0, 1,
      0, 1, 1,
      1, 1, 1,
      0, 0, 0,
  };
  const std::vector<double> tr_labels = {1.0, 2.0, 3.0, 10.0, 1.5};
  IBUGIndex idx(tr_leaves.data(), tr_labels.data(), 5, 3);

  const std::vector<int32_t> q_leaves = {0, 0, 0, 9, 9, 9};
  std::vector<int32_t> top_r(6);
  std::vector<float> top_a(6);
  idx.ComputeTopK(q_leaves.data(), 2, 3, IBUGAffinityMode::kCount, false, 0, top_r.data(), top_a.data());

  EXPECT_EQ(top_r[0], 0);
  EXPECT_EQ(top_r[1], 4);
  EXPECT_EQ(top_r[2], 1);
  EXPECT_FLOAT_EQ(top_a[0], 3.0f);
  EXPECT_FLOAT_EQ(top_a[1], 3.0f);
  EXPECT_FLOAT_EQ(top_a[2], 2.0f);

  EXPECT_EQ(top_r[3], 0);
  EXPECT_EQ(top_r[4], 1);
  EXPECT_EQ(top_r[5], 2);
  EXPECT_FLOAT_EQ(top_a[3], 0.0f);

  std::vector<double> mean(2), var(2), km(2), kv(2), lo(2), hi(2);
  idx.Predict(q_leaves.data(), nullptr, 2, 3, 3, IBUGAffinityMode::kCount, false, 2.0, 0.5, 0.2,
              IBUGIntervalMode::kEmpirical, false, 0,
              mean.data(), var.data(), km.data(), kv.data(), lo.data(), hi.data());
  EXPECT_NEAR(mean[0], 1.5, 1e-12);
  EXPECT_NEAR(kv[0], 0.25, 1e-12);
  EXPECT_NEAR(var[0], 2.0 * 0.25 + 0.5, 1e-12);
  EXPECT_NEAR(lo[0], 1.1, 1e-12);
  EXPECT_NEAR(hi[0], 1.9, 1e-12);

  idx.ComputeTopK(q_leaves.data(), 1, 3, IBUGAffinityMode::kNormalized, false, 0, top_r.data(), top_a.data());
  EXPECT_EQ(top_r[0], 0);
  EXPECT_EQ(top_r[1], 4);
  EXPECT_EQ(top_r[2], 1);
  EXPECT_NEAR(top_a[0], 1.0f / 4.0f + 1.0f / 3.0f + 1.0f / 2.0f, 1e-6f);
  EXPECT_NEAR(top_a[2], 1.0f / 4.0f + 1.0f / 3.0f, 1e-6f);
}

TEST(IBUG, SparseInt32MaxLeafIDsAndZeroWeightEmpiricalQuantiles) {
  // INT32_MAX leaf ID must coordinate-compress safely without signed overflow or giant allocation.
  const int32_t kMaxLeaf = std::numeric_limits<int32_t>::max();
  const std::vector<int32_t> tr_leaves = {1, kMaxLeaf, 2};
  const std::vector<double> tr_labels = {0.0, 10.0, 20.0};
  IBUGIndex idx(tr_leaves.data(), tr_labels.data(), 3, 1);
  EXPECT_EQ(idx.total_leaves(), 3);

  // Query lands in kMaxLeaf (only row 1 has positive affinity; rows 0 and 2 have weight 0).
  // Weighted empirical interval MUST exclude zero-weight rows 0 and 2 -> [10.0, 10.0].
  const int32_t q_leaf = kMaxLeaf;
  double mean = 0.0, var = 0.0, lo = 0.0, hi = 0.0;
  idx.Predict(&q_leaf, nullptr, 1, 1, 3, IBUGAffinityMode::kCount, true, 1.0, 0.0, 0.2,
              IBUGIntervalMode::kEmpirical, false, 0, &mean, &var, nullptr, nullptr, &lo, &hi);
  EXPECT_NEAR(mean, 10.0, 1e-12);
  EXPECT_NEAR(var, 0.0, 1e-12);
  EXPECT_NEAR(lo, 10.0, 1e-12);
  EXPECT_NEAR(hi, 10.0, 1e-12);

  // Equal-target weight aggregation preserves exact reflection symmetry for [0, 0, 10] with weights [2, 1, 1].
  const double ys[3] = {0.0, 0.0, 10.0};
  const double ws[3] = {2.0, 1.0, 1.0};
  const double q1 = IBUGEmpiricalQuantileSorted(ys, ws, 3, 0.5);
  const double ys_r[3] = {-10.0, 0.0, 0.0};
  const double ws_r[3] = {1.0, 1.0, 2.0};
  const double q2 = IBUGEmpiricalQuantileSorted(ys_r, ws_r, 3, 0.5);
  EXPECT_NEAR(q1, -q2, 1e-12);
}

TEST(IBUG, NumericallyStableMomentsAtLargeOffsetsAndExtremeValues) {
  // Constant large offset 1e20 -> exact 0 variance
  std::vector<double> const_y(1000, 1e20);
  double m = 0.0, v = 0.0;
  IBUGComputeMoments(const_y.data(), nullptr, 1000, false, &m, &v);
  EXPECT_DOUBLE_EQ(m, 1e20);
  EXPECT_DOUBLE_EQ(v, 0.0);

  // Shifted pair [1e16, 1e16 + 2] -> exact sample variance 2.0
  const double shifted[2] = {1e16, 1e16 + 2.0};
  const double weights[2] = {1.0, 1.0};
  IBUGComputeMoments(shifted, nullptr, 2, false, &m, &v);
  EXPECT_NEAR(v, 2.0, 1e-12);
  IBUGComputeMoments(shifted, weights, 2, true, &m, &v);
  EXPECT_NEAR(v, 2.0, 1e-12);

  // Weighted k=1 with y=1e308 and w=2.0 must NOT overflow
  const double y_big[1] = {1e308};
  const double w_big[1] = {2.0};
  IBUGComputeMoments(y_big, w_big, 1, true, &m, &v);
  EXPECT_DOUBLE_EQ(m, 1e308);
  EXPECT_DOUBLE_EQ(v, 0.0);
}

TEST(IBUG, VarianceCalibrationScaleInvariantAndConsistentNLL) {
  std::mt19937 rng(7);
  std::normal_distribution<double> norm(0.0, 1.0);
  const int n = 4000;
  std::vector<double> raw_var(n), res(n);
  const double true_gamma = 2.5;
  const double true_delta = 0.4;
  for (int i = 0; i < n; ++i) {
    raw_var[i] = (i % 2 == 0) ? 0.1 : 2.0;
    const double v = true_gamma * raw_var[i] + true_delta;
    res[i] = std::sqrt(v) * norm(rng);
  }

  // Exact scale invariance across s in {1.0, 1e-8, 1e8}: gamma invariant, delta scales as s^2!
  double g_base = 0.0, d_base = 0.0;
  const double nll_base = IBUGFitVarianceCalibration(res, raw_var, &g_base, &d_base);
  EXPECT_TRUE(std::isfinite(nll_base));
  EXPECT_NEAR(g_base, true_gamma, 0.25);
  EXPECT_NEAR(d_base, true_delta, 0.15);

  for (double s : {1e-8, 1e8}) {
    std::vector<double> rv_s(n), r_s(n);
    for (int i = 0; i < n; ++i) {
      rv_s[i] = raw_var[i] * s * s;
      r_s[i] = res[i] * s;
    }
    double gs = 0.0, ds = 0.0;
    const double nll_s = IBUGFitVarianceCalibration(r_s, rv_s, &gs, &ds);
    EXPECT_TRUE(std::isfinite(nll_s));
    EXPECT_NEAR(nll_s - nll_base, std::log(s), 1e-11);
    EXPECT_NEAR(gs, g_base, 1e-5 * g_base);
    EXPECT_NEAR(ds / (s * s), d_base, 1e-5 * d_base);
  }

  // Zero raw_var row with tiny residual: returned (g, d) must have strictly positive variance and match NLL exactly.
  const std::vector<double> rv_zero = {0.0, 1.0};
  const std::vector<double> r_zero = {1e-5, 1.0};
  double gz = 0.0, dz = 0.0;
  const double nll_z = IBUGFitVarianceCalibration(r_zero, rv_zero, &gz, &dz);
  EXPECT_GT(dz, 0.0);
  EXPECT_NEAR(gz, 1.0, 0.05);
  EXPECT_NEAR(dz, 1e-10, 5e-11);
  // Recompute exact NLL directly from Predict variance formula gamma * rv + delta (no clamping!)
  double check_nll = 0.0;
  for (size_t i = 0; i < 2; ++i) {
    const double vi = gz * rv_zero[i] + dz;
    ASSERT_GT(vi, 0.0);
    check_nll += 0.5 * (std::log(vi) + (r_zero[i] * r_zero[i]) / vi) + 0.91893853320467274178;
  }
  EXPECT_NEAR(check_nll / 2.0, nll_z, 1e-12);

  // Constant raw_var -> deterministic homoscedastic solution (gamma == 0)
  const std::vector<double> rv_const = {1.5, 1.5, 1.5};
  const std::vector<double> r_const = {1.0, -2.0, 3.0};
  double gc = 1.0, dc = 0.0;
  IBUGFitVarianceCalibration(r_const, rv_const, &gc, &dc);
  EXPECT_DOUBLE_EQ(gc, 0.0);
  EXPECT_NEAR(dc, (1.0 + 4.0 + 9.0) / 3.0, 1e-12);
}

}  // namespace
}  // namespace Falcata
