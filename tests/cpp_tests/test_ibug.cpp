/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "../../src/boosting/ibug.hpp"

namespace Falcata {
namespace {

TEST(IBUG, ExactCountAndNormalizedAffinityAndTieBreaking) {
  // 5 train rows, 3 trees:
  // row 0: [0, 0, 0], y=1.0
  // row 1: [0, 0, 1], y=2.0
  // row 2: [0, 1, 1], y=3.0
  // row 3: [1, 1, 1], y=10.0
  // row 4: [0, 0, 0], y=1.5
  const std::vector<int32_t> tr_leaves = {
      0, 0, 0,
      0, 0, 1,
      0, 1, 1,
      1, 1, 1,
      0, 0, 0,
  };
  const std::vector<double> tr_labels = {1.0, 2.0, 3.0, 10.0, 1.5};
  IBUGIndex idx(tr_leaves.data(), tr_labels.data(), 5, 3);

  // Query 0: [0, 0, 0] -> counts: row0=3, row4=3, row1=2, row2=1, row3=0.
  // Query 1: [9, 9, 9] (all unseen leaves) -> all counts=0 -> deterministic lowest indices 0,1,2.
  const std::vector<int32_t> q_leaves = {0, 0, 0, 9, 9, 9};
  std::vector<int32_t> top_r(6);
  std::vector<float> top_a(6);
  idx.ComputeTopK(q_leaves.data(), 2, 3, IBUGAffinityMode::kCount, false, 0, top_r.data(), top_a.data());

  // Query 0: ties broken by ascending row id -> [0, 4, 1] with counts [3, 3, 2].
  EXPECT_EQ(top_r[0], 0);
  EXPECT_EQ(top_r[1], 4);
  EXPECT_EQ(top_r[2], 1);
  EXPECT_FLOAT_EQ(top_a[0], 3.0f);
  EXPECT_FLOAT_EQ(top_a[1], 3.0f);
  EXPECT_FLOAT_EQ(top_a[2], 2.0f);

  // Query 1 (unseen leaves): [0, 1, 2] with affinity 0.
  EXPECT_EQ(top_r[3], 0);
  EXPECT_EQ(top_r[4], 1);
  EXPECT_EQ(top_r[5], 2);
  EXPECT_FLOAT_EQ(top_a[3], 0.0f);

  // Check exact unweighted moments and empirical quantiles on Query 0 (y = {1.0, 1.5, 2.0}).
  std::vector<double> mean(2), var(2), km(2), kv(2), lo(2), hi(2);
  idx.Predict(q_leaves.data(), nullptr, 2, 3, 3, IBUGAffinityMode::kCount, false, 2.0, 0.5, 0.2,
              IBUGIntervalMode::kEmpirical, false, 0,
              mean.data(), var.data(), km.data(), kv.data(), lo.data(), hi.data());
  EXPECT_NEAR(mean[0], 1.5, 1e-12);
  EXPECT_NEAR(kv[0], 0.25, 1e-12);
  EXPECT_NEAR(var[0], 2.0 * 0.25 + 0.5, 1e-12);
  // Sorted y = [1.0, 1.5, 2.0], alpha=0.2 -> p=0.1 (pos=0.2 -> 1.1), p=0.9 (pos=1.8 -> 1.9).
  EXPECT_NEAR(lo[0], 1.1, 1e-12);
  EXPECT_NEAR(hi[0], 1.9, 1e-12);

  // Normalized affinity mode:
  // Tree 0 leaf 0 has size 4 (w=1/4), tree 1 leaf 0 has size 3 (w=1/3), tree 2 leaf 0 has size 2 (w=1/2).
  // Row 0 & Row 4 get 1/4 + 1/3 + 1/2 = 13/12; Row 1 gets 1/4 + 1/3 = 7/12.
  idx.ComputeTopK(q_leaves.data(), 1, 3, IBUGAffinityMode::kNormalized, false, 0, top_r.data(), top_a.data());
  EXPECT_EQ(top_r[0], 0);
  EXPECT_EQ(top_r[1], 4);
  EXPECT_EQ(top_r[2], 1);
  EXPECT_NEAR(top_a[0], 1.0f / 4.0f + 1.0f / 3.0f + 1.0f / 2.0f, 1e-6f);
  EXPECT_NEAR(top_a[2], 1.0f / 4.0f + 1.0f / 3.0f, 1e-6f);
}

TEST(IBUG, VarianceCalibrationRecoversScaleAndFloor) {
  std::mt19937 rng(7);
  std::normal_distribution<double> norm(0.0, 1.0);
  const int n = 4000;
  std::vector<double> raw_var(n), sq_res(n);
  const double true_gamma = 2.5;
  const double true_delta = 0.4;
  for (int i = 0; i < n; ++i) {
    raw_var[i] = (i % 2 == 0) ? 0.1 : 2.0;
    const double v = true_gamma * raw_var[i] + true_delta;
    const double r = std::sqrt(v) * norm(rng);
    sq_res[i] = r * r;
  }
  double g = 0.0;
  double d = 0.0;
  const double nll = IBUGFitVarianceCalibration(sq_res, raw_var, &g, &d);
  EXPECT_TRUE(std::isfinite(nll));
  EXPECT_NEAR(g, true_gamma, 0.25);
  EXPECT_NEAR(d, true_delta, 0.15);
}

}  // namespace
}  // namespace Falcata
