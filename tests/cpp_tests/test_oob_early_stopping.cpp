/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <algorithm>
#include <random>
#include <string>
#include <vector>

#include "../../src/boosting/oob_early_stopping.hpp"

namespace {

constexpr int kRows = 1200;
constexpr int kCols = 4;
constexpr int kTargets = 3;

DatasetHandle MakeData() {
  std::mt19937 rng(3);
  std::normal_distribution<double> normal;
  std::vector<double> x(kRows * kCols);
  std::vector<float> y(kRows * kTargets);
  for (int i = 0; i < kRows; ++i) {
    for (int j = 0; j < kCols; ++j) {
      x[i * kCols + j] = normal(rng);
    }
    for (int t = 0; t < kTargets; ++t) {
      y[t * kRows + i] = static_cast<float>(t * x[i * kCols] + normal(rng));
    }
  }
  DatasetHandle data = nullptr;
  EXPECT_EQ(FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, kRows, kCols, 1, "verbosity=-1", nullptr, &data), 0)
      << FLC_GetLastError();
  EXPECT_EQ(FLC_DatasetSetField(data, "label", y.data(), kRows * kTargets, C_API_DTYPE_FLOAT32), 0)
      << FLC_GetLastError();
  return data;
}

std::vector<int> StopIterations(BoosterHandle booster) {
  int len = -1;
  EXPECT_EQ(FLC_BoosterGetOOBStopIterations(booster, 0, &len, nullptr), 0) << FLC_GetLastError();
  std::vector<int> out(len, -1);
  EXPECT_EQ(FLC_BoosterGetOOBStopIterations(booster, len, &len, out.data()), 0) << FLC_GetLastError();
  return out;
}

}  // namespace

TEST(OOBEarlyStopping, WindowRule) {
  Falcata::OOBEarlyStopping rule;
  rule.Reset(3, 2);
  EXPECT_FALSE(rule.Add(0, 1, -5.0));  // the window is not full yet
  EXPECT_FALSE(rule.Add(0, 2, 3.0));
  EXPECT_FALSE(rule.Add(0, 3, 2.5));   // -5 + 3 + 2.5 > 0
  EXPECT_TRUE(rule.Add(0, 4, -5.5));   // 3 + 2.5 - 5.5 = 0: not positive
  EXPECT_FALSE(rule.Add(1, 1, 1.0));
  EXPECT_EQ(rule.stop_iterations(), (std::vector<int>{4, 0}));
  // rolling back the iteration that stopped it, target 0 trains again on the window it had
  EXPECT_EQ(rule.Truncate(3), std::vector<int>{0});
  EXPECT_EQ(rule.stop_iterations(), (std::vector<int>{0, 0}));
  EXPECT_FALSE(rule.Add(0, 4, -5.4));
  EXPECT_FALSE(rule.Add(0, 5, 0.0, false));  // nothing left out: counts as 0, stops nothing
  EXPECT_TRUE(rule.Add(0, 6, 0.0));
  EXPECT_FALSE(rule.AllStopped());
  rule.Stop(1, 6);
  EXPECT_TRUE(rule.AllStopped());
  rule.Shift(10);
  EXPECT_EQ(rule.stop_iterations(), (std::vector<int>{16, 16}));
}

TEST(OOBEarlyStopping, CApi) {
  DatasetHandle data = MakeData();
  const std::string params =
      "objective=multi_regression num_class=3 bagging_freq=1 bagging_fraction=0.7 learning_rate=0.3 num_leaves=7 "
      "num_threads=2 verbosity=-1 oob_early_stopping_window=4";
  BoosterHandle booster = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(data, params.c_str(), &booster), 0) << FLC_GetLastError();
  EXPECT_EQ(StopIterations(booster), (std::vector<int>{0, 0, 0}));
  int completed = 0;
  int produced_empty = 0;
  int finished = 0;
  int updates = 0;
  while (!finished && updates < 500) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(booster, &produced_empty), 0) << FLC_GetLastError();
    const std::vector<int> stops = StopIterations(booster);
    finished = std::all_of(stops.begin(), stops.end(), [](int stop) { return stop > 0; });
    ++updates;
  }
  ASSERT_TRUE(finished);
  const std::vector<int> stops = StopIterations(booster);
  EXPECT_EQ(*std::max_element(stops.begin(), stops.end()), updates);
  // training has ended: no update adds an iteration
  ASSERT_EQ(FLC_BoosterUpdateOneIter(booster, &produced_empty), 0) << FLC_GetLastError();
  EXPECT_EQ(produced_empty, 1);
  ASSERT_EQ(FLC_BoosterGetCurrentIteration(booster, &completed), 0);
  EXPECT_EQ(completed, updates);
  // a clone keeps the state; a buffer that is too small is not overrun
  BoosterHandle clone = nullptr;
  ASSERT_EQ(FLC_BoosterClone(booster, 0, -1, &clone), 0) << FLC_GetLastError();
  int len = 0;
  std::vector<int> two{-1, -1, -7};
  ASSERT_EQ(FLC_BoosterGetOOBStopIterations(booster, 2, &len, two.data()), 0) << FLC_GetLastError();
  EXPECT_EQ(len, 3);
  EXPECT_EQ(two, (std::vector<int>{stops[0], stops[1], -7}));
  EXPECT_EQ(StopIterations(clone), stops);
  EXPECT_NE(FLC_BoosterGetOOBStopIterations(booster, 2, &len, nullptr), 0);
  FLC_BoosterFree(clone);
  FLC_BoosterFree(booster);
  FLC_DatasetFree(data);
}
