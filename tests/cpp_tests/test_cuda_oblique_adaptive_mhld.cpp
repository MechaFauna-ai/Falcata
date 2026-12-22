/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include <Falcata/c_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace {

void FitAndPredict(const std::vector<float>& X, const std::vector<float>& y,
                   int32_t nrow, int32_t ncol, const std::string& params, int rounds,
                   std::vector<double>* out_preds) {
  DatasetHandle dset = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1,
                                     params.c_str(), nullptr, &dset), 0)
      << FLC_GetLastError();
  ASSERT_EQ(FLC_DatasetSetField(dset, "label", y.data(), nrow, C_API_DTYPE_FLOAT32), 0)
      << FLC_GetLastError();
  BoosterHandle booster = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(dset, params.c_str(), &booster), 0) << FLC_GetLastError();
  for (int it = 0; it < rounds; ++it) {
    int finished = 0;
    ASSERT_EQ(FLC_BoosterUpdateOneIter(booster, &finished), 0) << FLC_GetLastError();
    if (finished) break;
  }
  out_preds->assign(static_cast<size_t>(nrow), 0.0);
  int64_t out_len = 0;
  ASSERT_EQ(FLC_BoosterPredictForMat(booster, X.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1,
                                     C_API_PREDICT_NORMAL, 0, -1, params.c_str(), &out_len,
                                     out_preds->data()), 0)
      << FLC_GetLastError();
  ASSERT_EQ(out_len, static_cast<int64_t>(nrow));
  FLC_BoosterFree(booster);
  FLC_DatasetFree(dset);
}

}  // namespace

TEST(CUDAObliqueAdaptiveMHLD, ExactAdaptiveAndMhldAcrossSizesParity) {
  for (const char* split_mode_c : {"exact", "adaptive"}) {
    const std::string split_mode(split_mode_c);
    for (int32_t nrow : {200, 420, 680}) {
      const int32_t ncol = 12;
      std::mt19937_64 rng(static_cast<uint64_t>(700 + nrow));
      std::normal_distribution<float> norm(0.0f, 1.0f);
      std::vector<float> X(static_cast<size_t>(nrow) * static_cast<size_t>(ncol));
      std::vector<float> y(static_cast<size_t>(nrow));
      for (int32_t i = 0; i < nrow; ++i) {
        for (int32_t j = 0; j < ncol; ++j) {
          X[static_cast<size_t>(i) * static_cast<size_t>(ncol) + static_cast<size_t>(j)] = norm(rng);
        }
        const float x0 = X[static_cast<size_t>(i) * static_cast<size_t>(ncol) + 0];
        const float x1 = X[static_cast<size_t>(i) * static_cast<size_t>(ncol) + 1];
        const float x2 = X[static_cast<size_t>(i) * static_cast<size_t>(ncol) + 2];
        y[static_cast<size_t>(i)] = 1.4f * x0 - 1.1f * x1 + 0.9f * x2;
      }

      const std::string common =
          "objective=regression split_axis=sparse_oblique sparse_oblique_split_mode=" + split_mode +
          " sparse_oblique_exact_threshold=256 sparse_oblique_weights=mhld "
          "sparse_oblique_mhld_max_features=8 num_leaves=8 min_data_in_leaf=10 "
          "learning_rate=0.2 verbose=-1";
      std::vector<double> p_cpu, p_gpu, p_gpu_repeat;
      ASSERT_NO_FATAL_FAILURE(FitAndPredict(X, y, nrow, ncol, common + " device_type=cpu", 5, &p_cpu));
      ASSERT_NO_FATAL_FAILURE(FitAndPredict(X, y, nrow, ncol, common + " device_type=cuda", 5, &p_gpu));
      ASSERT_EQ(p_cpu.size(), static_cast<size_t>(nrow));
      ASSERT_EQ(p_gpu.size(), static_cast<size_t>(nrow));

      // Verify bit-exact run-to-run CUDA determinism on the atomic-free exact+MHLD path.
      if (split_mode == "exact") {
        ASSERT_NO_FATAL_FAILURE(
            FitAndPredict(X, y, nrow, ncol, common + " device_type=cuda", 5, &p_gpu_repeat));
        ASSERT_EQ(p_gpu_repeat.size(), static_cast<size_t>(nrow));
        for (int32_t i = 0; i < nrow; ++i) {
          EXPECT_EQ(p_gpu[static_cast<size_t>(i)], p_gpu_repeat[static_cast<size_t>(i)])
              << "nrow=" << nrow << " i=" << i;
        }
      }

      double max_diff = 0.0;
      double mse_gpu = 0.0;
      for (int32_t i = 0; i < nrow; ++i) {
        max_diff = std::max(max_diff, std::fabs(p_cpu[static_cast<size_t>(i)] -
                                                p_gpu[static_cast<size_t>(i)]));
        const double err = p_gpu[static_cast<size_t>(i)] - static_cast<double>(y[static_cast<size_t>(i)]);
        mse_gpu += err * err;
      }
      mse_gpu /= static_cast<double>(nrow);
      EXPECT_LT(mse_gpu, 0.8) << "mode=" << split_mode << " nrow=" << nrow;
      EXPECT_LT(max_diff, 1e-2) << "mode=" << split_mode << " nrow=" << nrow;
    }
  }
}

#endif  // USE_CUDA
