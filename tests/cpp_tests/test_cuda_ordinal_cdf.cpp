/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include <gtest/gtest.h>
#include <Falcata/c_api.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/meta.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../../src/objective/cuda/cuda_ordinal_cdf_objective.hpp"
#include "../../src/objective/ordinal_cdf_objective.hpp"

namespace Falcata {
namespace {

bool HasRuntimeCUDA() {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
    cudaGetLastError();
    return false;
  }
  return true;
}

TEST(CUDAOrdinalCDF, ThresholdsMatchCPUAcrossDistributionsAndEdgeCases) {
  if (!HasRuntimeCUDA()) {
    GTEST_SKIP() << "No CUDA device available at runtime";
  }
  std::mt19937 rng(2026);
  const std::vector<std::string> methods = {"auto", "quantile", "tick"};

  auto check_case = [](const std::vector<label_t>& labels,
                       const std::vector<label_t>& weights,
                       const std::string& method,
                       int max_thresholds,
                       bool on_gpu_meta) {
    Metadata meta;
    meta.Init(static_cast<data_size_t>(labels.size()), -1, -1);
    meta.SetLabel(labels.data(), static_cast<data_size_t>(labels.size()));
    if (!weights.empty()) {
      meta.SetWeights(weights.data(), static_cast<data_size_t>(weights.size()));
    }
    if (on_gpu_meta) {
      meta.CreateCUDAMetadata(0);
    }

    const std::vector<double> cpu = ChooseOrdinalThresholds(
        meta.label(), meta.weights(), static_cast<data_size_t>(labels.size()), method, max_thresholds);
    const std::vector<double> gpu = ChooseOrdinalThresholdsCUDA(
        meta, static_cast<data_size_t>(labels.size()), method, max_thresholds, 0);
    ASSERT_EQ(gpu.size(), cpu.size()) << "method=" << method << " max_t=" << max_thresholds;
    for (size_t i = 0; i < cpu.size(); ++i) {
      EXPECT_DOUBLE_EQ(gpu[i], cpu[i]) << "idx=" << i << " method=" << method;
    }
  };

  // 1. Tick grid with -0.0f and +0.0f mixed
  {
    std::vector<label_t> y(1200);
    std::uniform_int_distribution<int> dist(-4, 4);
    for (size_t i = 0; i < y.size(); ++i) {
      int v = dist(rng);
      y[i] = (v == 0 && (i & 1)) ? -0.0f : static_cast<label_t>(v) * 0.5f;
    }
    check_case(y, {}, "tick", 16, true);
    check_case(y, {}, "auto", 16, false);
    check_case(y, {}, "quantile", 6, true);
  }

  // 2. Continuous skewed weighted with zero weights and heavy spike (1e20)
  {
    const size_t n = 4000;
    std::vector<label_t> y(n);
    std::vector<label_t> w(n);
    std::normal_distribution<float> norm_dist(0.0f, 2.0f);
    std::uniform_real_distribution<float> wd(0.0f, 3.0f);
    for (size_t i = 0; i < n; ++i) {
      y[i] = (i % 5 == 0) ? 0.0f : norm_dist(rng);
      w[i] = (i % 7 == 0) ? 0.0f : wd(rng);
    }
    // Heavy spike away from zero
    for (size_t i = 0; i < 50; ++i) {
      y[i] = 1.0f;
      w[i] = 1e18f;
    }
    check_case(y, w, "quantile", 16, true);
    check_case(y, w, "quantile", 16, false);
    check_case(y, w, "auto", 24, true);
  }

  // 3. All positive, all negative, and fallback (<2 gaps from main loop)
  {
    std::vector<label_t> y_pos(1000), y_neg(1000);
    std::uniform_real_distribution<float> ud(0.1f, 10.0f);
    for (size_t i = 0; i < 1000; ++i) {
      y_pos[i] = ud(rng);
      y_neg[i] = -ud(rng);
    }
    check_case(y_pos, {}, "quantile", 8, true);
    check_case(y_neg, {}, "quantile", 8, true);

    std::vector<label_t> y_spike(1000, 19.0f);
    for (size_t i = 0; i < 19; ++i) {
      y_spike[i] = static_cast<label_t>(i);
    }
    check_case(y_spike, {}, "quantile", 16, true);

    // Half-step boundary stability: exact 2.5 lower-side allocation on both CPU and CUDA
    std::vector<label_t> y_half = {-3.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    std::vector<label_t> w_half = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 10.0f, 1.0f, 1.0f, 10.0f, 10.0f};
    check_case(y_half, w_half, "quantile", 8, true);
  }

  // 4. Negative weight error reports exact first row index
  {
    std::vector<label_t> y = {-1.0f, 0.0f, 1.0f, 2.0f, 3.0f};
    std::vector<label_t> w = {1.0f, 1.0f, -0.5f, 1.0f, -2.0f};
    Metadata meta;
    meta.Init(5, -1, -1);
    meta.SetLabel(y.data(), 5);
    meta.SetWeights(w.data(), 5);
    meta.CreateCUDAMetadata(0);
    EXPECT_THROW(
        {
          try {
            ChooseOrdinalThresholdsCUDA(meta, 5, "auto", 4, 0);
          } catch (const std::exception& e) {
            EXPECT_NE(std::string(e.what()).find("row 2"), std::string::npos);
            throw;
          }
        },
        std::runtime_error);
  }
}

TEST(CUDAOrdinalCDF, BinStatisticsMatchCPUForStandardAndLargeThresholdCounts) {
  if (!HasRuntimeCUDA()) {
    GTEST_SKIP() << "No CUDA device available at runtime";
  }
  std::mt19937 rng(777);
  const data_size_t n = 5000;
  std::vector<label_t> y(static_cast<size_t>(n));
  std::vector<label_t> w(static_cast<size_t>(n));
  std::normal_distribution<float> norm_dist(0.2f, 2.5f);
  std::uniform_real_distribution<float> wd(0.1f, 4.0f);
  for (data_size_t i = 0; i < n; ++i) {
    y[static_cast<size_t>(i)] = (i % 4 == 0) ? 0.0f : norm_dist(rng);
    w[static_cast<size_t>(i)] = wd(rng);
  }

  for (int num_thresh : {6, 16, 40, 300}) {
    for (bool weighted : {false, true}) {
      Metadata meta;
      meta.Init(n, -1, -1);
      meta.SetLabel(y.data(), n);
      if (weighted) {
        meta.SetWeights(w.data(), n);
      }
      meta.CreateCUDAMetadata(0);

      Config cfg;
      cfg.objective = "ordinal_cdf";
      cfg.ordinal_thresholds.resize(static_cast<size_t>(num_thresh));
      for (int k = 0; k < num_thresh; ++k) {
        const double t = -6.0 + 12.0 * static_cast<double>(k) / static_cast<double>(num_thresh - 1);
        cfg.ordinal_thresholds[static_cast<size_t>(k)] = static_cast<double>(static_cast<label_t>(t));
      }
      cfg.num_class = num_thresh;

      OrdinalCDFLoss cpu_obj(cfg);
      cpu_obj.Init(meta, n);

      CUDAOrdinalCDFLoss gpu_obj1(cfg);
      gpu_obj1.Init(meta, n);
      CUDAOrdinalCDFLoss gpu_obj2(cfg);
      gpu_obj2.Init(meta, n);

      EXPECT_NEAR(gpu_obj1.center(), cpu_obj.center(), 1e-11);
      EXPECT_DOUBLE_EQ(gpu_obj1.center(), gpu_obj2.center());
      ASSERT_EQ(gpu_obj1.coefficients().size(), cpu_obj.coefficients().size());
      for (size_t k = 0; k < cpu_obj.coefficients().size(); ++k) {
        EXPECT_NEAR(gpu_obj1.coefficients()[k], cpu_obj.coefficients()[k], 1e-11)
            << "num_thresh=" << num_thresh << " k=" << k;
        EXPECT_DOUBLE_EQ(gpu_obj1.coefficients()[k], gpu_obj2.coefficients()[k]);
      }
    }
  }

  // Cancellation-resistance parity: [1e17, -1e17, 1.0] in a central bin must keep residual 1/3 on CPU and CUDA.
  {
    std::vector<label_t> y_cancel = {1e17f, -1e17f, 1.0f};
    Metadata meta;
    meta.Init(3, -1, -1);
    meta.SetLabel(y_cancel.data(), 3);
    meta.CreateCUDAMetadata(0);
    Config cfg;
    cfg.objective = "ordinal_cdf";
    cfg.ordinal_thresholds = {-1e18, 1e18};
    cfg.num_class = 2;
    OrdinalCDFLoss cpu_obj(cfg);
    cpu_obj.Init(meta, 3);
    CUDAOrdinalCDFLoss gpu_obj(cfg);
    gpu_obj.Init(meta, 3);
    EXPECT_NEAR(cpu_obj.center(), 1.0 / 3.0, 1e-12);
    EXPECT_DOUBLE_EQ(gpu_obj.center(), cpu_obj.center());
  }
}

TEST(CUDAOrdinalCDF, PredictOrdinalMeanAndPDPBruteMatchCPU) {
  if (!HasRuntimeCUDA()) {
    GTEST_SKIP() << "No CUDA device available at runtime";
  }
  std::mt19937 rng(99);
  const int32_t nrow = 1200;
  const int32_t ncol = 8;
  std::vector<float> X(static_cast<size_t>(nrow) * static_cast<size_t>(ncol));
  std::vector<float> y(static_cast<size_t>(nrow));
  std::normal_distribution<float> norm_dist(0.0f, 1.0f);
  for (int32_t i = 0; i < nrow; ++i) {
    for (int32_t j = 0; j < ncol; ++j) {
      X[static_cast<size_t>(i) * ncol + j] = norm_dist(rng);
    }
    const float raw =
        0.7f * X[static_cast<size_t>(i) * ncol] - 0.5f * X[static_cast<size_t>(i) * ncol + 1] + norm_dist(rng);
    y[static_cast<size_t>(i)] = (i % 3 == 0) ? 0.0f : raw;
  }

  DatasetHandle dtrain = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1, "device_type=cuda verbose=-1",
                                     nullptr, &dtrain),
            0);
  ASSERT_EQ(FLC_DatasetSetField(dtrain, "label", y.data(), nrow, C_API_DTYPE_FLOAT32), 0);

  BoosterHandle booster = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(
                dtrain,
                "objective=ordinal_cdf device_type=cuda ordinal_num_thresholds=12 num_leaves=15 "
                "learning_rate=0.1 min_data_in_leaf=10 verbose=-1 seed=7",
                &booster),
            0);
  int is_finished = 0;
  for (int it = 0; it < 6; ++it) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(booster, &is_finished), 0);
  }

  int32_t K = 0;
  ASSERT_EQ(FLC_BoosterGetOrdinalInfo(booster, 0, &K, nullptr, nullptr, nullptr), 0);
  ASSERT_EQ(K, 12);

  // Reference CPU probs + expected value
  std::vector<double> probs_cpu(static_cast<size_t>(nrow) * static_cast<size_t>(K));
  int64_t out_len = 0;
  ASSERT_EQ(FLC_BoosterPredictForMat(booster, X.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1, C_API_PREDICT_NORMAL, 0,
                                     -1, "", &out_len, probs_cpu.data()),
            0);
  ASSERT_EQ(out_len, static_cast<int64_t>(nrow) * K);

  std::vector<double> mean_cpu(static_cast<size_t>(nrow));
  ASSERT_EQ(FLC_BoosterOrdinalExpectedValue(booster, probs_cpu.data(), nrow, K, 0, nullptr, mean_cpu.data()), 0);

  // Native CUDA host -> mean (fast & deterministic)
  std::vector<double> mean_cuda(static_cast<size_t>(nrow));
  std::vector<double> mean_cuda_det(static_cast<size_t>(nrow));
  int64_t mean_len = 0;
  int64_t stats[4] = {0, 0, 0, 0};
  ASSERT_EQ(FLC_BoosterPredictOrdinalMeanForMatCUDA(booster, X.data(), C_API_DTYPE_FLOAT32, nrow, ncol, ncol, 1, 0,
                                                    nullptr, 0, -1, "", 0, &mean_len, mean_cuda.data(), stats),
            0);
  ASSERT_EQ(mean_len, nrow);
  ASSERT_EQ(FLC_BoosterPredictOrdinalMeanForMatCUDA(booster, X.data(), C_API_DTYPE_FLOAT32, nrow, ncol, ncol, 1, 0,
                                                    nullptr, 0, -1, "", 1, &mean_len, mean_cuda_det.data(), stats),
            0);
  ASSERT_EQ(mean_len, nrow);
  for (int32_t i = 0; i < nrow; ++i) {
    EXPECT_NEAR(mean_cuda[static_cast<size_t>(i)], mean_cpu[static_cast<size_t>(i)], 1e-11);
    EXPECT_DOUBLE_EQ(mean_cuda_det[static_cast<size_t>(i)], mean_cpu[static_cast<size_t>(i)]);
  }

  // Native CUDA device -> device mean
  float* d_X = nullptr;
  double* d_mean = nullptr;
  ASSERT_EQ(cudaMalloc(&d_X, X.size() * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_mean, static_cast<size_t>(nrow) * sizeof(double)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_X, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(FLC_BoosterPredictOrdinalMeanForMatCUDA(booster, d_X, C_API_DTYPE_FLOAT32, nrow, ncol, ncol, 1, 1,
                                                    nullptr, 0, -1, "", 0, &mean_len, d_mean, stats),
            0);
  ASSERT_EQ(mean_len, nrow);
  std::vector<double> mean_dev_host(static_cast<size_t>(nrow));
  ASSERT_EQ(cudaMemcpy(mean_dev_host.data(), d_mean, static_cast<size_t>(nrow) * sizeof(double),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int32_t i = 0; i < nrow; ++i) {
    EXPECT_DOUBLE_EQ(mean_dev_host[static_cast<size_t>(i)], mean_cuda[static_cast<size_t>(i)]);
  }
  cudaFree(d_X);
  cudaFree(d_mean);

  // Brute PDP raw_score=0 CUDA vs CPU
  const int32_t target_feat = 0;
  const std::vector<double> grid = {-2.0, -1.0, 0.0, 1.0, 2.0};
  const int32_t n_grid = static_cast<int32_t>(grid.size());
  std::vector<double> pdp_cpu(static_cast<size_t>(n_grid) * static_cast<size_t>(K));
  std::vector<double> pdp_cuda(static_cast<size_t>(n_grid) * static_cast<size_t>(K));
  int64_t pdp_len = 0;
  ASSERT_EQ(FLC_BoosterPartialDependence(booster, &target_feat, 1, grid.data(), n_grid, X.data(), C_API_DTYPE_FLOAT32,
                                         nrow, ncol, 1, nullptr, C_API_PDP_METHOD_BRUTE, 0, 0, -1, 0, "",
                                         static_cast<int64_t>(pdp_cpu.size()), &pdp_len, pdp_cpu.data()),
            0);
  ASSERT_EQ(pdp_len, static_cast<int64_t>(pdp_cpu.size()));
  ASSERT_EQ(FLC_BoosterPartialDependence(booster, &target_feat, 1, grid.data(), n_grid, X.data(), C_API_DTYPE_FLOAT32,
                                         nrow, ncol, 1, nullptr, C_API_PDP_METHOD_BRUTE, 0, 0, -1, 1, "",
                                         static_cast<int64_t>(pdp_cuda.size()), &pdp_len, pdp_cuda.data()),
            0);
  ASSERT_EQ(pdp_len, static_cast<int64_t>(pdp_cuda.size()));
  for (size_t idx = 0; idx < pdp_cpu.size(); ++idx) {
    EXPECT_NEAR(pdp_cuda[idx], pdp_cpu[idx], 1e-11) << "idx=" << idx;
  }

  ASSERT_EQ(FLC_BoosterFree(booster), 0);
  ASSERT_EQ(FLC_DatasetFree(dtrain), 0);
}

}  // namespace
}  // namespace Falcata

#endif  // USE_CUDA
