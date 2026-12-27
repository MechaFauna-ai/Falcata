/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

BoosterHandle TrainSimpleBinaryBooster(const std::vector<float>& X,
                                       const std::vector<float>& y,
                                       int32_t nrow,
                                       int32_t ncol,
                                       int num_iters) {
  DatasetHandle dtrain = nullptr;
  EXPECT_EQ(FLC_DatasetCreateFromMat(
                X.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1, "verbosity=-1", nullptr, &dtrain),
            0);
  EXPECT_EQ(FLC_DatasetSetField(dtrain, "label", y.data(), nrow, C_API_DTYPE_FLOAT32), 0);
  BoosterHandle booster = nullptr;
  EXPECT_EQ(FLC_BoosterCreate(
                dtrain, "objective=binary max_depth=4 num_leaves=15 learning_rate=0.1 seed=42 verbosity=-1",
                &booster),
            0);
  int is_finished = 0;
  for (int i = 0; i < num_iters; ++i) {
    EXPECT_EQ(FLC_BoosterUpdateOneIter(booster, &is_finished), 0);
  }
  EXPECT_EQ(FLC_DatasetFree(dtrain), 0);
  return booster;
}

TEST(NativeCompilersCAPI, TensorModelCompileSerializeDeserializeAndEdgeCases) {
  constexpr int32_t kRows = 160;
  constexpr int32_t kCols = 6;
  std::mt19937 rng(1138);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> X(static_cast<size_t>(kRows * kCols));
  std::vector<float> y(static_cast<size_t>(kRows));
  for (int32_t r = 0; r < kRows; ++r) {
    for (int32_t c = 0; c < kCols; ++c) {
      X[static_cast<size_t>(r * kCols + c)] = dist(rng);
    }
    y[static_cast<size_t>(r)] =
        ((X[static_cast<size_t>(r * kCols)] - 0.5f * X[static_cast<size_t>(r * kCols + 1)]) > 0.0f) ? 1.0f : 0.0f;
  }
  X[0] = std::numeric_limits<float>::quiet_NaN();

  BoosterHandle booster = TrainSimpleBinaryBooster(X, y, kRows, kCols, 12);
  ASSERT_NE(booster, nullptr);

  // Reference booster predictions.
  std::vector<double> ref_prob(static_cast<size_t>(kRows), 0.0);
  std::vector<double> ref_raw(static_cast<size_t>(kRows), 0.0);
  int64_t out_len = 0;
  ASSERT_EQ(FLC_BoosterPredictForMat(
                booster, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1, C_API_PREDICT_NORMAL, 0, -1,
                "num_threads=1", &out_len, ref_prob.data()),
            0);
  ASSERT_EQ(FLC_BoosterPredictForMat(
                booster, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1, C_API_PREDICT_RAW_SCORE, 0, -1,
                "num_threads=1", &out_len, ref_raw.data()),
            0);

  // max_leaves_per_block <= 0 must default to 1024 (1 block for a small 12-tree model).
  TensorModelHandle tm_default = nullptr;
  int64_t stats_def[7] = {};
  double comp_s = 0.0;
  ASSERT_EQ(FLC_CompileTensorModel(booster, 0, 32, &tm_default, stats_def, &comp_s), 0);
  ASSERT_NE(tm_default, nullptr);
  EXPECT_EQ(stats_def[0], 12);
  EXPECT_EQ(stats_def[5], 1);

  // Small max_leaves_per_block forces multiple blocks and still matches exact predictions.
  TensorModelHandle tm_multi = nullptr;
  int64_t stats_multi[7] = {};
  ASSERT_EQ(FLC_CompileTensorModel(booster, 16, 16, &tm_multi, stats_multi, nullptr), 0);
  ASSERT_NE(tm_multi, nullptr);
  EXPECT_GT(stats_multi[5], 1);

  std::vector<double> pred_prob(static_cast<size_t>(kRows), 0.0);
  std::vector<double> pred_raw(static_cast<size_t>(kRows), 0.0);
  ASSERT_EQ(FLC_TensorModelPredictFloat32(tm_multi, X.data(), kRows, kCols, 0, 2, pred_prob.data()), 0);
  ASSERT_EQ(FLC_TensorModelPredictFloat32(tm_multi, X.data(), kRows, kCols, 1, 2, pred_raw.data()), 0);
  for (int32_t r = 0; r < kRows; ++r) {
    EXPECT_NEAR(pred_prob[static_cast<size_t>(r)], ref_prob[static_cast<size_t>(r)], 1e-6);
    EXPECT_NEAR(pred_raw[static_cast<size_t>(r)], ref_raw[static_cast<size_t>(r)], 1e-6);
  }

  // Zero-row predict succeeds cleanly; too-few-columns fails cleanly.
  ASSERT_EQ(FLC_TensorModelPredictFloat32(tm_multi, nullptr, 0, kCols, 0, 1, nullptr), 0);
  EXPECT_NE(FLC_TensorModelPredictFloat32(tm_multi, X.data(), kRows, 1, 0, 1, pred_prob.data()), 0);

  // Serialize & deserialize round-trip preserves exact predictions.
  int64_t blob_len = 0;
  char* blob_buf = nullptr;
  ASSERT_EQ(FLC_TensorModelSerializeOwned(tm_multi, &blob_len, &blob_buf), 0);
  ASSERT_GT(blob_len, 0);
  ASSERT_NE(blob_buf, nullptr);
  TensorModelHandle tm_loaded = nullptr;
  ASSERT_EQ(FLC_TensorModelDeserialize(blob_buf, blob_len, 64, &tm_loaded), 0);
  ASSERT_NE(tm_loaded, nullptr);
  FLC_FreeOwnedBuffer(blob_buf);

  std::vector<double> pred_loaded(static_cast<size_t>(kRows), 0.0);
  ASSERT_EQ(FLC_TensorModelPredictFloat32(tm_loaded, X.data(), kRows, kCols, 0, 1, pred_loaded.data()), 0);
  for (int32_t r = 0; r < kRows; ++r) {
    EXPECT_DOUBLE_EQ(pred_loaded[static_cast<size_t>(r)], pred_prob[static_cast<size_t>(r)]);
  }

  // Truncated deserialize buffer must fail cleanly.
  TensorModelHandle tm_bad = nullptr;
  const char trunc[4] = {1, 2, 3, 4};
  EXPECT_NE(FLC_TensorModelDeserialize(trunc, 4, 64, &tm_bad), 0);

  // NaN leaf value must propagate as NaN through binary sigmoid transform.
  ASSERT_EQ(FLC_BoosterSetLeafValue(booster, 0, 0, std::numeric_limits<double>::quiet_NaN()), 0);
  TensorModelHandle tm_nan = nullptr;
  ASSERT_EQ(FLC_CompileTensorModel(booster, 1024, 64, &tm_nan, nullptr, nullptr), 0);
  std::vector<double> nan_raw(static_cast<size_t>(kRows), 0.0);
  std::vector<double> nan_prob(static_cast<size_t>(kRows), 0.0);
  ASSERT_EQ(FLC_TensorModelPredictFloat32(tm_nan, X.data(), kRows, kCols, 1, 1, nan_raw.data()), 0);
  ASSERT_EQ(FLC_TensorModelPredictFloat32(tm_nan, X.data(), kRows, kCols, 0, 1, nan_prob.data()), 0);
  int nan_count = 0;
  for (int32_t r = 0; r < kRows; ++r) {
    if (std::isnan(nan_raw[static_cast<size_t>(r)])) {
      ++nan_count;
      EXPECT_TRUE(std::isnan(nan_prob[static_cast<size_t>(r)]));
    }
  }
  EXPECT_GT(nan_count, 0);

  // Native compiler C API argument validation (bad backend_kind, bad opt_level, missing compiler).
  CompiledNativeHandle bad_native = nullptr;
  EXPECT_NE(FLC_CompileNativeModel(booster, 99, 2, nullptr, &bad_native, nullptr, nullptr, nullptr, 0), 0);
  EXPECT_NE(FLC_CompileNativeModel(booster, 0, 9, nullptr, &bad_native, nullptr, nullptr, nullptr, 0), 0);
  EXPECT_NE(FLC_CompileNativeModel(booster, 0, 2, "/nonexistent/compiler_xyz", &bad_native,
                                   nullptr, nullptr, nullptr, 0),
            0);

  ASSERT_EQ(FLC_TensorModelFree(tm_nan), 0);
  ASSERT_EQ(FLC_TensorModelFree(tm_loaded), 0);
  ASSERT_EQ(FLC_TensorModelFree(tm_multi), 0);
  ASSERT_EQ(FLC_TensorModelFree(tm_default), 0);
  ASSERT_EQ(FLC_BoosterFree(booster), 0);
}

}  // namespace
