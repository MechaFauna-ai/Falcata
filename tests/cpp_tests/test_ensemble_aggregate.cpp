/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

double SigmoidRef(double x) {
  return x >= 0.0 ? 1.0 / (1.0 + std::exp(-x)) : std::exp(x) / (1.0 + std::exp(x));
}

TEST(EnsembleAggregate, MarginProbMembersAndRankWithTies) {
  // 5 rows, 3 members
  std::vector<double> raw = {
      1.0,  2.0,  -1.0,
      1.0,  2.0,  0.5,
      -2.0, 2.0,  0.5,
      3.0,  2.0,  0.5,
      -0.0, 2.0,  2.0,
  };
  std::vector<double> w = {0.5, 0.3, 0.2};
  std::vector<double> deltas = {0.1, -0.2, 0.0};
  std::vector<double> sigs = {1.0, 2.0, 1.5};

  // Margin mean (binary prob)
  std::vector<double> out_margin(5, 0.0);
  ASSERT_EQ(FLC_EnsembleAggregatePredictions(
                raw.data(), 5, 3, 0, 1, 0, w.data(), deltas.data(), sigs.data(),
                0, -1, nullptr, 0, out_margin.data()),
            0);
  for (int i = 0; i < 5; ++i) {
    double m = 0.0;
    for (int k = 0; k < 3; ++k) {
      m += (raw[i * 3 + k] + deltas[k]) * w[k];
    }
    EXPECT_NEAR(out_margin[i], SigmoidRef(sigs[0] * m), 1e-12);
  }

  // Prob mean (binary)
  std::vector<double> out_prob(5, 0.0);
  ASSERT_EQ(FLC_EnsembleAggregatePredictions(
                raw.data(), 5, 3, 1, 1, 0, w.data(), deltas.data(), sigs.data(),
                0, -1, nullptr, 0, out_prob.data()),
            0);
  for (int i = 0; i < 5; ++i) {
    double p = 0.0;
    for (int k = 0; k < 3; ++k) {
      p += SigmoidRef(sigs[k] * (raw[i * 3 + k] + deltas[k])) * w[k];
    }
    EXPECT_NEAR(out_prob[i], p, 1e-12);
  }

  // Rank mean with ties & constant column
  // Col 0 values: [1, 1, -2, 3, 0] -> sorted [-2 (idx2), 0 (idx4), 1 (idx0,1 avg=2.5), 3 (idx3)] / 4
  // Col 1 values: all 2.0 -> all 0.5
  // Col 2 values: [-1 (idx0), 0.5 (idx1,2,3 avg=2.0), 2.0 (idx4)] / 4
  std::vector<double> out_rank(5, 0.0);
  ASSERT_EQ(FLC_EnsembleAggregatePredictions(
                raw.data(), 5, 3, 2, 0, 1, w.data(), nullptr, nullptr,
                0, -1, nullptr, 0, out_rank.data()),
            0);
  const double r0[5] = {2.5 / 4.0, 2.5 / 4.0, 0.0, 1.0, 1.0 / 4.0};
  const double r1[5] = {0.5, 0.5, 0.5, 0.5, 0.5};
  const double r2[5] = {0.0, 0.5, 0.5, 0.5, 1.0};
  for (int i = 0; i < 5; ++i) {
    EXPECT_NEAR(out_rank[i], w[0] * r0[i] + w[1] * r1[i] + w[2] * r2[i], 1e-12);
  }

  // Members mode (binary prob)
  std::vector<double> out_mem(15, 0.0);
  ASSERT_EQ(FLC_EnsembleAggregatePredictions(
                raw.data(), 5, 3, 3, 1, 0, nullptr, deltas.data(), sigs.data(),
                0, -1, nullptr, 0, out_mem.data()),
            0);
  for (int i = 0; i < 5; ++i) {
    for (int k = 0; k < 3; ++k) {
      EXPECT_NEAR(out_mem[i * 3 + k], SigmoidRef(sigs[k] * (raw[i * 3 + k] + deltas[k])), 1e-12);
    }
  }
}

TEST(ImbalanceNativeOps, ComposeRowMultAndRecalibratePrior) {
  std::vector<uint8_t> a = {0, 1, 2, 20, 255};
  std::vector<uint8_t> b = {5, 3, 10, 20, 2};
  std::vector<uint8_t> c = {1, 2, 1, 1, 1};
  const uint8_t* ptrs[3] = {a.data(), b.data(), c.data()};
  std::vector<uint8_t> out(5, 0);
  ASSERT_EQ(FLC_ComposeRowMult(3, ptrs, 5, out.data(), 0), 0);
  EXPECT_EQ(out, (std::vector<uint8_t>{0, 6, 20, 255, 255}));

  std::vector<double> probs = {0.5, 0.2, 0.8};
  std::vector<double> rec(3, 0.0);
  ASSERT_EQ(FLC_RecalibratePrior(probs.data(), 3, 0.05, 0.5, 0, rec.data(), 0), 0);
  // At p=0.5 with train_prior=0.5, Bayes-recalibrated prob equals true_prior=0.05
  EXPECT_NEAR(rec[0], 0.05, 1e-12);
  EXPECT_LT(rec[1], rec[0]);
  EXPECT_GT(rec[2], rec[0]);

  std::vector<double> raw = {0.0, 1.5, -1.5};
  ASSERT_EQ(FLC_RecalibratePrior(raw.data(), 3, 0.1, 0.5, 1, rec.data(), 0), 0);
  const double delta = std::log((0.1 / 0.9) / (0.5 / 0.5));
  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR(rec[i], raw[i] + delta, 1e-12);
  }
}

}  // namespace
