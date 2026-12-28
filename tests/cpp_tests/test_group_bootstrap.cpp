/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>
#include <Falcata/c_api.h>

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace {

struct Problem {
  std::vector<double> y, a, b, w;
  std::vector<int64_t> group;
};

Problem MakeProblem(int32_t rows, int64_t groups) {
  std::mt19937_64 rng(7);
  std::normal_distribution<double> normal;
  Problem p;
  for (int32_t i = 0; i < rows; ++i) {
    p.y.push_back(normal(rng));
    p.a.push_back(p.y.back() + normal(rng));
    p.b.push_back(0.5 * p.y.back() + normal(rng));
    p.w.push_back(static_cast<double>(rng() % 4));
    p.group.push_back(static_cast<int64_t>(rng() % groups) * 1000000007 - 5);
  }
  return p;
}

int RunBootstrap(const Problem& p, const char* metric, int replicates, int threads, double* result, int64_t* counts,
        double* scores) {
  return FLC_PairedGroupBootstrap(p.y.data(), p.a.data(), p.b.data(), p.w.data(), p.group.data(),
                                  static_cast<int32_t>(p.y.size()), metric, replicates, 0.9, 11, 0, 0, threads, result,
                                  counts, scores);
}

}  // namespace

TEST(GroupBootstrap, SameResultForEveryThreadCount) {
  const Problem p = MakeProblem(5000, 300);
  for (const char* metric : {"rmse", "pearson"}) {
    double one[6], many[6];
    int64_t counts[6];
    std::vector<double> scores_one(400), scores_many(400);
    ASSERT_EQ(0, RunBootstrap(p, metric, 200, 1, one, counts, scores_one.data())) << FLC_GetLastError();
    ASSERT_EQ(0, RunBootstrap(p, metric, 200, 7, many, counts, scores_many.data())) << FLC_GetLastError();
    for (int i = 0; i < 6; ++i) {
      EXPECT_EQ(one[i], many[i]);
    }
    EXPECT_EQ(scores_one, scores_many);
    EXPECT_EQ(300, counts[0]);
    EXPECT_EQ(200, counts[2]);
  }
}

TEST(GroupBootstrap, RejectsBadInput) {
  Problem p = MakeProblem(50, 5);
  double result[6];
  int64_t counts[6];
  EXPECT_EQ(-1, RunBootstrap(p, "mae", 10, 1, result, counts, nullptr));
  EXPECT_EQ(-1, RunBootstrap(p, "rmse", 0, 1, result, counts, nullptr));
  Problem negative = p;
  negative.w[3] = -1.0;
  EXPECT_EQ(-1, RunBootstrap(negative, "rmse", 10, 1, result, counts, nullptr));
  Problem single = p;
  single.group.assign(50, 4);
  EXPECT_EQ(-1, RunBootstrap(single, "rmse", 10, 1, result, counts, nullptr));
  Problem missing = p;
  missing.w[3] = 1.0;
  missing.a[3] = std::nan("");
  EXPECT_EQ(-1, RunBootstrap(missing, "rmse", 10, 1, result, counts, nullptr));
  missing.w[3] = 0.0;
  EXPECT_EQ(0, RunBootstrap(missing, "rmse", 10, 1, result, counts, nullptr));
  EXPECT_TRUE(std::isfinite(result[3]));
}

TEST(GroupBootstrap, DrawsAreUniformAndDistinctPerReplicate) {
  const int32_t groups = 50, replicates = 4000;
  std::vector<int32_t> draw(groups), previous;
  std::vector<int64_t> hits(groups, 0);
  for (int32_t r = 0; r < replicates; ++r) {
    ASSERT_EQ(0, FLC_GroupBootstrapDraw(groups, 3, r, draw.data()));
    EXPECT_NE(previous, draw);
    previous = draw;
    for (const int32_t g : draw) {
      ASSERT_GE(g, 0);
      ASSERT_LT(g, groups);
      ++hits[g];
    }
  }
  double chi2 = 0.0;
  for (const int64_t h : hits) {
    chi2 += (static_cast<double>(h) - replicates) * (static_cast<double>(h) - replicates) / replicates;
  }
  EXPECT_LT(chi2, 95.0);  // 49 degrees of freedom: exceeded with probability 1e-4
}
