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

#include <Falcata/utils/row_mult.hpp>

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
  const int kFoldPolicy = static_cast<int>(Falcata::RowMultPolicy::kFoldMask);
  int policies[kMembers] = {kFoldPolicy, kFoldPolicy, kFoldPolicy, kFoldPolicy};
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

  // mode=2 is kPerFold early stopping.
  ASSERT_EQ(FLC_EnsembleTrainCPU(
                ds, "objective=binary num_leaves=7 learning_rate=0.1 verbose=-1 num_threads=2",
                kMembers, ovs, policies, m_fids, rparams, rstoch, seeds, miters,
                fold_ids.data(), nullptr, 12, 3, 2, 1, 0, 2,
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

  // Verify binary OOF probabilities match each member booster's direct predict(X_valid, raw_score=False)
  // to 1e-11 (guards against double-sigmoid and verifies returned boosters have no dangling pointers).
  std::vector<double> pred_buf(kRows, 0.0);
  for (int m = 0; m < kMembers; ++m) {
    int64_t out_len = 0;
    ASSERT_EQ(FLC_BoosterPredictForMat(boosters[m], X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                       C_API_PREDICT_NORMAL, 0, best_iters[m], "", &out_len, pred_buf.data()),
              0);
    ASSERT_EQ(out_len, kRows);
    for (int32_t i = 0; i < kRows; ++i) {
      if (static_cast<int>(fold_ids[i]) == m) {
        EXPECT_NEAR(oof[i], pred_buf[i], 1e-11) << "row=" << i << " member=" << m;
      }
    }
    int64_t n_nodes = 0, n_nb = 0, n_cb = 0;
    ASSERT_EQ(FLC_BoosterGetTreesToDataFrameSizes(boosters[m], 0, best_iters[m], &n_nodes, &n_nb, &n_cb), 0);
    EXPECT_GT(n_nodes, 0);
  }

  // Verify raw-score OOF (oof_raw_score=1) with mode=1 (kMeanAcrossFolds) matches C_API_PREDICT_RAW_SCORE.
  BoosterHandle boosters_raw[kMembers] = {};
  int best_iters_raw[kMembers] = {};
  std::vector<double> oof_raw(kRows, 0.0);
  ASSERT_EQ(FLC_EnsembleTrainCPU(
                ds, "objective=binary num_leaves=7 learning_rate=0.1 verbose=-1 num_threads=2",
                kMembers, ovs, policies, m_fids, rparams, rstoch, seeds, miters,
                fold_ids.data(), nullptr, 12, 3, 1, 1, 1, 2,
                boosters_raw, best_iters_raw, &global_best, &completed,
                valid_metrics.data(), oof_raw.data(), train_priors, stats_i, stats_d),
            0);
  EXPECT_GE(global_best, 1);
  for (int m = 0; m < kMembers; ++m) {
    int64_t out_len = 0;
    ASSERT_EQ(FLC_BoosterPredictForMat(boosters_raw[m], X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                       C_API_PREDICT_RAW_SCORE, 0, best_iters_raw[m], "", &out_len, pred_buf.data()),
              0);
    for (int32_t i = 0; i < kRows; ++i) {
      if (static_cast<int>(fold_ids[i]) == m) {
        EXPECT_NEAR(oof_raw[i], pred_buf[i], 1e-11) << "row=" << i << " member=" << m;
      }
    }
    ASSERT_EQ(FLC_BoosterFree(boosters_raw[m]), 0);
  }

  // Reject multi-output objectives and immutable overrides cleanly.
  BoosterHandle bad_boosters[kMembers] = {};
  EXPECT_EQ(FLC_EnsembleTrainCPU(
                ds, "objective=multiclass num_class=3 verbose=-1",
                kMembers, ovs, policies, m_fids, rparams, rstoch, seeds, miters,
                fold_ids.data(), nullptr, 4, 0, 0, 1, 0, 2,
                bad_boosters, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr),
            -1);
  const char* bad_ovs[kMembers] = {"objective=regression", "seed=2", "seed=3", "seed=4"};
  EXPECT_EQ(FLC_EnsembleTrainCPU(
                ds, "objective=binary verbose=-1",
                kMembers, bad_ovs, policies, m_fids, rparams, rstoch, seeds, miters,
                fold_ids.data(), nullptr, 4, 0, 0, 0, 0, 2,
                bad_boosters, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr),
            -1);

  for (int m = 0; m < kMembers; ++m) {
    ASSERT_EQ(FLC_BoosterFree(boosters[m]), 0);
  }
  ASSERT_EQ(FLC_DatasetFree(ds), 0);
}

TEST(EnsembleTrainCPU, NativeTimeLimitValidationAndEarlyStop) {
  constexpr int32_t kRows = 1200;
  constexpr int32_t kCols = 16;
  std::vector<float> X(static_cast<size_t>(kRows) * kCols);
  std::vector<float> y(kRows);
  for (int32_t i = 0; i < kRows; ++i) {
    for (int32_t j = 0; j < kCols; ++j) {
      X[static_cast<size_t>(i) * kCols + j] = static_cast<float>(((i * 37 + j * 19) % 113) - 56) * 0.05f;
    }
    y[i] = (X[static_cast<size_t>(i) * kCols] - 0.6f * X[static_cast<size_t>(i) * kCols + 1] > 0.0f) ? 1.0f : 0.0f;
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
  const int kFoldPolicy = static_cast<int>(Falcata::RowMultPolicy::kFoldMask);
  int policies[kMembers] = {kFoldPolicy, kFoldPolicy, kFoldPolicy, kFoldPolicy};
  int m_fids[kMembers] = {0, 1, 2, 3};
  double rparams[kMembers] = {1.0, 1.0, 1.0, 1.0};
  int rstoch[kMembers] = {1, 1, 1, 1};
  uint32_t seeds[kMembers] = {10, 11, 12, 13};
  int miters[kMembers] = {-1, -1, -1, -1};
  int oof_grps[kMembers] = {0, 0, 0, 0};

  BoosterHandle bad_b[kMembers] = {};
  int tl_hit = -1;
  // Negative and NaN time_limit_sec must fail cleanly.
  EXPECT_EQ(FLC_EnsembleTrainCPUEx2(
                ds, "objective=binary num_leaves=15 verbose=-1 num_threads=2",
                kMembers, ovs, policies, m_fids, rparams, rstoch, seeds, miters,
                nullptr, oof_grps, 1, nullptr, nullptr, nullptr,
                fold_ids.data(), nullptr, nullptr,
                10, 0, 0, 0, 0, 2, -1.0,
                bad_b, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &tl_hit),
            -1);
  EXPECT_EQ(FLC_EnsembleTrainCPUEx2(
                ds, "objective=binary num_leaves=15 verbose=-1 num_threads=2",
                kMembers, ovs, policies, m_fids, rparams, rstoch, seeds, miters,
                nullptr, oof_grps, 1, nullptr, nullptr, nullptr,
                fold_ids.data(), nullptr, nullptr,
                10, 0, 0, 0, 0, 2, std::nan(""),
                bad_b, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &tl_hit),
            -1);

  // Tight deadline must stop early and set out_time_limit_reached = 1 (never finishing all 5000 rounds).
  BoosterHandle boosters[kMembers] = {};
  int best_iters[kMembers] = {};
  int global_best = 0;
  int completed = 0;
  std::vector<double> oof(kRows, 0.0);
  ASSERT_EQ(FLC_EnsembleTrainCPUEx2(
                ds, "objective=binary num_leaves=63 learning_rate=0.005 min_data_in_leaf=5 verbose=-1 num_threads=1",
                kMembers, ovs, policies, m_fids, rparams, rstoch, seeds, miters,
                nullptr, oof_grps, 1, nullptr, nullptr, nullptr,
                fold_ids.data(), nullptr, nullptr,
                5000, 0, 0, 1, 1, 2, 0.005,
                boosters, best_iters, &global_best, &completed,
                nullptr, oof.data(), nullptr, nullptr, nullptr, &tl_hit),
            0);
  EXPECT_EQ(tl_hit, 1);
  EXPECT_LT(completed, 5000);
  for (int m = 0; m < kMembers; ++m) {
    ASSERT_NE(boosters[m], nullptr);
    int n_iter = 0;
    ASSERT_EQ(FLC_BoosterGetCurrentIteration(boosters[m], &n_iter), 0);
    if (n_iter > 0) {
      for (int32_t i = 0; i < kRows; ++i) {
        if (static_cast<int>(fold_ids[i]) == m) {
          EXPECT_TRUE(std::isfinite(oof[static_cast<size_t>(i)]));
        }
      }
    }
    ASSERT_EQ(FLC_BoosterFree(boosters[m]), 0);
  }

  // Tight deadline in FLC_EnsembleTrainFoldMembersEx2.
  BoosterHandle fm_boosters[kMembers] = {};
  int fm_best[kMembers] = {};
  int64_t fm_trees = 0;
  double fm_ms = 0.0;
  int fm_tl_hit = 0;
  std::vector<double> fm_oof(kRows, 0.0);
  ASSERT_EQ(FLC_EnsembleTrainFoldMembersEx2(
                ds, "objective=binary num_leaves=63 learning_rate=0.005 min_data_in_leaf=5 verbose=-1 num_threads=1",
                kMembers, ovs, m_fids, miters, nullptr, nullptr, 0, oof_grps, 1,
                fold_ids.data(), kRows, 5000, 0, 1,
                nullptr, 0, 0, 0, 1, nullptr, 0, 0, -1, 0, nullptr, -1, 0, 1, 0, 0, 0,
                0.005, fm_boosters, fm_best, fm_oof.data(), kRows, &fm_trees, &fm_ms, &fm_tl_hit),
            0);
  EXPECT_EQ(fm_tl_hit, 1);
  for (int m = 0; m < kMembers; ++m) {
    ASSERT_NE(fm_boosters[m], nullptr);
    int n_iter = 0;
    ASSERT_EQ(FLC_BoosterGetCurrentIteration(fm_boosters[m], &n_iter), 0);
    if (n_iter > 0) {
      for (int32_t i = 0; i < kRows; ++i) {
        if (static_cast<int>(fold_ids[i]) == m) {
          EXPECT_TRUE(std::isfinite(fm_oof[static_cast<size_t>(i)]));
        }
      }
    }
    ASSERT_EQ(FLC_BoosterFree(fm_boosters[m]), 0);
  }

  ASSERT_EQ(FLC_DatasetFree(ds), 0);
}
