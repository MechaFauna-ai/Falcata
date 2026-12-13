/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

TEST(EnsembleOverridePolicy, ClassifiesCanonicalAndAliases) {
  int cls = -1;
  ASSERT_EQ(FLC_EnsembleClassifyOverride("objective", &cls), 0);
  EXPECT_EQ(cls, C_API_ENSEMBLE_OVERRIDE_IMMUTABLE);
  ASSERT_EQ(FLC_EnsembleClassifyOverride("device", &cls), 0);
  EXPECT_EQ(cls, C_API_ENSEMBLE_OVERRIDE_IMMUTABLE);
  ASSERT_EQ(FLC_EnsembleClassifyOverride("num_leaves", &cls), 0);
  EXPECT_EQ(cls, C_API_ENSEMBLE_OVERRIDE_SHAPE);
  ASSERT_EQ(FLC_EnsembleClassifyOverride("n_estimators", &cls), 0);
  EXPECT_EQ(cls, C_API_ENSEMBLE_OVERRIDE_SHAPE);
  ASSERT_EQ(FLC_EnsembleClassifyOverride("colsample_bytree", &cls), 0);
  EXPECT_EQ(cls, C_API_ENSEMBLE_OVERRIDE_WORK);
  ASSERT_EQ(FLC_EnsembleClassifyOverride("subsample", &cls), 0);
  EXPECT_EQ(cls, C_API_ENSEMBLE_OVERRIDE_WORK);
  ASSERT_EQ(FLC_EnsembleClassifyOverride("learning_rate", &cls), 0);
  EXPECT_EQ(cls, C_API_ENSEMBLE_OVERRIDE_FREE);

  const char* keys[4] = {"max_bin", "max_depth", "feature_fraction", "lambda_l2"};
  int out[4] = {-1, -1, -1, -1};
  ASSERT_EQ(FLC_EnsembleClassifyOverrides(4, keys, out), 0);
  EXPECT_EQ(out[0], C_API_ENSEMBLE_OVERRIDE_IMMUTABLE);
  EXPECT_EQ(out[1], C_API_ENSEMBLE_OVERRIDE_SHAPE);
  EXPECT_EQ(out[2], C_API_ENSEMBLE_OVERRIDE_WORK);
  EXPECT_EQ(out[3], C_API_ENSEMBLE_OVERRIDE_FREE);
}

TEST(EnsembleTrainCPU, FoldCVEarlyStoppingOOFAndBootstrap) {
  constexpr int32_t kRows = 240;
  constexpr int32_t kCols = 6;
  std::vector<float> X(static_cast<size_t>(kRows) * kCols);
  std::vector<float> y(kRows);
  for (int32_t i = 0; i < kRows; ++i) {
    for (int32_t j = 0; j < kCols; ++j) {
      X[static_cast<size_t>(i) * kCols + j] = static_cast<float>(((i * 31 + j * 17) % 101) - 50) * 0.05f;
    }
    y[i] = (X[static_cast<size_t>(i) * kCols] - 0.5f * X[static_cast<size_t>(i) * kCols + 1] > 0.0f) ? 1.0f : 0.0f;
  }

  DatasetHandle ds = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1, "verbose=-1", nullptr, &ds), 0);
  ASSERT_EQ(FLC_DatasetSetField(ds, "label", y.data(), kRows, C_API_DTYPE_FLOAT32), 0);

  constexpr int kMembers = 4;
  std::vector<uint8_t> fold_ids(kRows);
  for (int32_t i = 0; i < kRows; ++i) {
    fold_ids[i] = static_cast<uint8_t>(i % kMembers);
  }
  const char* ovs[kMembers] = {"seed=1", "seed=2", "seed=3", "seed=4"};
  int policies[kMembers] = {3, 3, 3, 3};  // kFoldMask
  int m_fids[kMembers] = {0, 1, 2, 3};
  double rparams[kMembers] = {1.0, 1.0, 1.0, 1.0};
  int rstoch[kMembers] = {1, 1, 1, 1};
  uint32_t seeds[kMembers] = {10, 11, 12, 13};
  int miters[kMembers] = {-1, -1, -1, -1};

  BoosterHandle boosters[kMembers] = {};
  int best_iters[kMembers] = {};
  int global_best = 0;
  int completed = 0;
  std::vector<double> valid_metrics(12 * kMembers, 0.0);
  std::vector<double> oof(kRows, 0.0);
  double train_priors[kMembers] = {};
  int stats_i[7] = {};
  double stats_d[3] = {};

  ASSERT_EQ(FLC_EnsembleTrainCPU(
                ds, "objective=binary num_leaves=7 learning_rate=0.1 verbose=-1 num_threads=2",
                kMembers, ovs, policies, m_fids, rparams, rstoch, seeds, miters,
                fold_ids.data(), nullptr, 12, 3, 1, 1, 0, 2,
                boosters, best_iters, &global_best, &completed,
                valid_metrics.data(), oof.data(), train_priors, stats_i, stats_d),
            0);
  EXPECT_GT(completed, 0);
  EXPECT_LE(completed, 12);
  EXPECT_EQ(stats_i[0], kMembers);
  for (int m = 0; m < kMembers; ++m) {
    ASSERT_NE(boosters[m], nullptr);
    EXPECT_GE(best_iters[m], 1);
    EXPECT_GT(train_priors[m], 0.1);
    EXPECT_LT(train_priors[m], 0.9);
  }
  for (int32_t i = 0; i < kRows; ++i) {
    EXPECT_TRUE(std::isfinite(oof[i]));
    EXPECT_GE(oof[i], 0.0);
    EXPECT_LE(oof[i], 1.0);
  }

  for (int m = 0; m < kMembers; ++m) {
    ASSERT_EQ(FLC_BoosterFree(boosters[m]), 0);
  }
  ASSERT_EQ(FLC_DatasetFree(ds), 0);
}
