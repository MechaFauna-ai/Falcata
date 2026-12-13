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

BoosterHandle TrainSmallRegressionBooster(int32_t nrow, int32_t ncol, int n_rounds) {
  std::vector<float> X(static_cast<size_t>(nrow) * static_cast<size_t>(ncol));
  std::vector<float> y(static_cast<size_t>(nrow));
  for (int32_t i = 0; i < nrow; ++i) {
    for (int32_t j = 0; j < ncol; ++j) {
      X[static_cast<size_t>(i) * ncol + j] = static_cast<float>(((i * 37 + j * 13) % 101) - 50) * 0.05f;
    }
    y[static_cast<size_t>(i)] = X[static_cast<size_t>(i) * ncol] - 0.5f * X[static_cast<size_t>(i) * ncol + 1];
  }

  DatasetHandle ds = nullptr;
  EXPECT_EQ(FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1, "verbose=-1", nullptr, &ds), 0);
  EXPECT_EQ(FLC_DatasetSetField(ds, "label", y.data(), nrow, C_API_DTYPE_FLOAT32), 0);

  BoosterHandle booster = nullptr;
  EXPECT_EQ(FLC_BoosterCreate(ds, "objective=regression num_leaves=15 learning_rate=0.1 verbose=-1 num_threads=2",
                              &booster),
            0);
  int is_finished = 0;
  for (int r = 0; r < n_rounds; ++r) {
    EXPECT_EQ(FLC_BoosterUpdateOneIter(booster, &is_finished), 0);
  }
  EXPECT_EQ(FLC_DatasetFree(ds), 0);
  return booster;
}

std::vector<double> DefaultCostOverrides() {
  return {
      11e-9,                              // cpu_s_per_split
      3e-9,                               // cpu_s_per_value
      0.07,                               // gpu_load_s
      10e-6,                              // gpu_pack_s_per_tree
      0.003,                              // gpu_call_s
      10e9,                               // gpu_copy_bytes_per_s
      1e11,                               // gpu_splits_per_s
      1.3,                                // margin
      static_cast<double>(256 << 20),     // max_buffer_bytes
      0.1,                                // max_free_fraction
  };
}

}  // namespace

TEST(PredictAutoRoute, LazyStagesAndDiagnostics) {
  BoosterHandle booster = TrainSmallRegressionBooster(500, 6, 8);
  ASSERT_NE(booster, nullptr);

  int use_cuda = -1;
  double diag[6] = {};

  // Stage 0: buffer cap exceeded -> CPU without touching trees or CUDA.
  auto cost = DefaultCostOverrides();
  cost[8] = 1000.0;  // max_buffer_bytes = 1000
  ASSERT_EQ(FLC_BoosterChoosePredictDevice(booster, 600, 6, 4, C_API_PREDICT_NORMAL, 0, -1, "", 2, -1,
                                           cost.data(), &use_cuda, diag),
            0);
  EXPECT_EQ(use_cuda, 0);
  EXPECT_EQ(diag[4], 0.0);  // fits == false
  EXPECT_EQ(diag[5], 0.0);  // probe_stage == 0

  // Stage 0: contrib always stays on CPU.
  cost = DefaultCostOverrides();
  cost[7] = 0.0;  // margin = 0
  ASSERT_EQ(FLC_BoosterChoosePredictDevice(booster, 600, 6, 4, C_API_PREDICT_CONTRIB, 0, -1, "", 2, -1,
                                           cost.data(), &use_cuda, diag),
            0);
  EXPECT_EQ(use_cuda, 0);
  EXPECT_EQ(diag[5], 0.0);

  // Stage 1: infinite margin -> CPU wins on host splits without touching CUDA.
  cost = DefaultCostOverrides();
  cost[7] = std::numeric_limits<double>::infinity();
  ASSERT_EQ(FLC_BoosterChoosePredictDevice(booster, 600, 6, 4, C_API_PREDICT_NORMAL, 0, -1, "n_jobs=2", 0, -1,
                                           cost.data(), &use_cuda, diag),
            0);
  EXPECT_EQ(use_cuda, 0);
  EXPECT_EQ(diag[5], 1.0);

  // Stage 2: margin = 0 -> probes CUDA if usable; invalid gpu_device_id falls back to CPU.
  int usable = 0;
  ASSERT_EQ(FLC_HasCUDAPredictor(&usable), 0);

  cost = DefaultCostOverrides();
  cost[7] = 0.0;
  ASSERT_EQ(FLC_BoosterChoosePredictDevice(booster, 600, 6, 4, C_API_PREDICT_NORMAL, 0, -1, "", 2, -1,
                                           cost.data(), &use_cuda, diag),
            0);
  EXPECT_EQ(use_cuda, usable ? 1 : 0);
  EXPECT_EQ(diag[5], usable ? 2.0 : 1.0);
  if (usable) {
    EXPECT_GT(diag[3], 0.0);
    EXPECT_EQ(diag[4], 1.0);
  }

  // Unreadable gpu_device_id -> CPU with free_device_bytes == -1.0.
  ASSERT_EQ(FLC_BoosterChoosePredictDevice(booster, 600, 6, 4, C_API_PREDICT_NORMAL, 0, -1, "gpu_device_id=4096", 2, -1,
                                           cost.data(), &use_cuda, diag),
            0);
  EXPECT_EQ(use_cuda, 0);
  EXPECT_EQ(diag[3], -1.0);
  EXPECT_EQ(diag[4], 0.0);

  EXPECT_EQ(FLC_BoosterFree(booster), 0);
}

TEST(PredictAutoRoute, PredictForMatAutoParityCPUAndCUDA) {
  constexpr int32_t kRows = 256;
  constexpr int32_t kCols = 6;
  BoosterHandle booster = TrainSmallRegressionBooster(500, kCols, 8);
  ASSERT_NE(booster, nullptr);

  std::vector<float> X(static_cast<size_t>(kRows) * kCols);
  for (int32_t i = 0; i < kRows; ++i) {
    for (int32_t j = 0; j < kCols; ++j) {
      X[static_cast<size_t>(i) * kCols + j] = static_cast<float>(((i * 19 + j * 29) % 97) - 48) * 0.04f;
    }
  }

  std::vector<double> ref_normal(kRows), ref_leaf(static_cast<size_t>(kRows) * 8);
  int64_t ref_len = 0;
  ASSERT_EQ(FLC_BoosterPredictForMat(booster, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                     C_API_PREDICT_NORMAL, 0, -1, "", &ref_len, ref_normal.data()),
            0);
  ASSERT_EQ(ref_len, kRows);
  ASSERT_EQ(FLC_BoosterPredictForMat(booster, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                     C_API_PREDICT_LEAF_INDEX, 0, -1, "", &ref_len, ref_leaf.data()),
            0);
  ASSERT_EQ(ref_len, kRows * 8);

  // Forced CPU (device_mode = 1)
  std::vector<double> out(kRows);
  int used_cuda = -1;
  int64_t out_len = 0;
  ASSERT_EQ(FLC_BoosterPredictForMatAuto(booster, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                         C_API_PREDICT_NORMAL, 0, -1, "", 1, 1, nullptr,
                                         &used_cuda, nullptr, &out_len, out.data()),
            0);
  EXPECT_EQ(used_cuda, 0);
  EXPECT_EQ(out_len, kRows);
  for (int32_t i = 0; i < kRows; ++i) {
    EXPECT_DOUBLE_EQ(out[i], ref_normal[i]);
  }

  // Auto routed to CPU (margin = inf)
  auto cost = DefaultCostOverrides();
  cost[7] = std::numeric_limits<double>::infinity();
  double diag[6] = {};
  ASSERT_EQ(FLC_BoosterPredictForMatAuto(booster, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                         C_API_PREDICT_NORMAL, 0, -1, "", 0, 1, cost.data(),
                                         &used_cuda, diag, &out_len, out.data()),
            0);
  EXPECT_EQ(used_cuda, 0);
  EXPECT_EQ(diag[5], 1.0);
  for (int32_t i = 0; i < kRows; ++i) {
    EXPECT_DOUBLE_EQ(out[i], ref_normal[i]);
  }

  // Auto routed to CUDA (margin = 0) when CUDA predictor is usable
  int usable = 0;
  ASSERT_EQ(FLC_HasCUDAPredictor(&usable), 0);
  if (usable) {
    cost[7] = 0.0;
    std::fill(out.begin(), out.end(), 0.0);
    ASSERT_EQ(FLC_BoosterPredictForMatAuto(booster, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                           C_API_PREDICT_NORMAL, 0, -1, "", 0, 1, cost.data(),
                                           &used_cuda, diag, &out_len, out.data()),
              0);
    EXPECT_EQ(used_cuda, 1);
    EXPECT_EQ(diag[5], 2.0);
    EXPECT_EQ(out_len, kRows);
    for (int32_t i = 0; i < kRows; ++i) {
      EXPECT_DOUBLE_EQ(out[i], ref_normal[i]);
    }

    // Leaf index via CUDA auto path converts int32 -> double matching CPU output exactly.
    std::vector<double> out_leaf(static_cast<size_t>(kRows) * 8, -1.0);
    ASSERT_EQ(FLC_BoosterPredictForMatAuto(booster, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                           C_API_PREDICT_LEAF_INDEX, 0, -1, "", 0, 1, cost.data(),
                                           &used_cuda, diag, &out_len, out_leaf.data()),
              0);
    EXPECT_EQ(used_cuda, 1);
    EXPECT_EQ(out_len, kRows * 8);
    for (size_t i = 0; i < ref_leaf.size(); ++i) {
      EXPECT_DOUBLE_EQ(out_leaf[i], ref_leaf[i]);
    }
  }

  EXPECT_EQ(FLC_BoosterFree(booster), 0);
}
