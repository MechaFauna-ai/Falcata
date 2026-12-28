/*!
 * Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
 * See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/cuda/cuda_utils.hu>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "arrow_test_utils.hpp"

namespace {

bool HasCUDADevice() {
  int usable = 0;
  if (FLC_HasCUDAPredictor(&usable) != 0 || usable == 0) {
    return false;
  }
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    cudaGetLastError();
    return false;
  }
  return true;
}

uint64_t DoubleBits(double x) {
  uint64_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  return bits;
}

BoosterHandle TrainBooster(const std::vector<float>& X, int32_t nrow, int32_t ncol,
                           const std::vector<float>& y, const char* dataset_params,
                           const char* train_params, int num_rounds) {
  DatasetHandle dtrain = nullptr;
  EXPECT_EQ(FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1,
                                     dataset_params, nullptr, &dtrain), 0) << FLC_GetLastError();
  EXPECT_EQ(FLC_DatasetSetField(dtrain, "label", y.data(), nrow, C_API_DTYPE_FLOAT32), 0) << FLC_GetLastError();
  BoosterHandle booster = nullptr;
  EXPECT_EQ(FLC_BoosterCreate(dtrain, train_params, &booster), 0) << FLC_GetLastError();
  int finished = 0;
  for (int it = 0; it < num_rounds; ++it) {
    EXPECT_EQ(FLC_BoosterUpdateOneIter(booster, &finished), 0) << FLC_GetLastError();
    if (finished) break;
  }
  EXPECT_EQ(FLC_DatasetFree(dtrain), 0);
  return booster;
}

std::vector<double> PredictMatCPU(BoosterHandle booster, const void* data, int dtype,
                                  int32_t nrow, int32_t ncol, int is_row_major,
                                  int predict_type, const char* params = "") {
  int64_t expected_len = 0;
  EXPECT_EQ(FLC_BoosterCalcNumPredict(booster, nrow, predict_type, 0, -1, &expected_len), 0) << FLC_GetLastError();
  std::vector<double> out(static_cast<size_t>(expected_len), 0.0);
  int64_t out_len = 0;
  EXPECT_EQ(FLC_BoosterPredictForMat(booster, data, dtype, nrow, ncol, is_row_major,
                                     predict_type, 0, -1, params, &out_len, out.data()), 0)
      << FLC_GetLastError();
  EXPECT_EQ(out_len, expected_len);
  return out;
}

std::vector<double> PredictMatCUDA(BoosterHandle booster, const void* data, int dtype,
                                   int64_t nrow, int32_t ncol, int64_t row_stride, int64_t col_stride,
                                   int predict_type, int deterministic, const char* params = "") {
  int64_t expected_len = 0;
  EXPECT_EQ(FLC_BoosterCalcNumPredict(booster, static_cast<int>(nrow), predict_type, 0, -1, &expected_len), 0)
      << FLC_GetLastError();
  std::vector<double> out(static_cast<size_t>(expected_len), 0.0);
  int64_t out_len = 0;
  int64_t stats[4] = {};
  EXPECT_EQ(FLC_BoosterPredictForMatCUDA(booster, data, dtype, nrow, ncol, row_stride, col_stride,
                                         /*data_on_device=*/0, nullptr, predict_type, 0, -1, params,
                                         deterministic, &out_len, out.data(), stats), 0)
      << FLC_GetLastError();
  EXPECT_EQ(out_len, expected_len);
  return out;
}

TEST(CUDAPredictParity, SparseObliqueRegressionBinaryMulticlass) {
  if (!HasCUDADevice()) {
    GTEST_SKIP() << "No CUDA device available";
  }
  std::mt19937 rng(42);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  const int32_t n_tr = 400;
  const int32_t n_te = 128;
  const int32_t p = 10;
  std::vector<float> X_tr(static_cast<size_t>(n_tr) * p);
  std::vector<float> X_te_f32(static_cast<size_t>(n_te) * p);
  std::vector<double> X_te_f64(static_cast<size_t>(n_te) * p);
  for (auto& v : X_tr) v = norm(rng);
  for (size_t i = 0; i < X_te_f32.size(); ++i) {
    float v = norm(rng);
    if (i % 19 == 0) v = std::numeric_limits<float>::quiet_NaN();
    else if (i % 23 == 0) v = 0.0f;
    else if (i % 29 == 0) v = 1e-37f;  // below kZeroThreshold -> snaps to 0
    X_te_f32[i] = v;
    X_te_f64[i] = static_cast<double>(v);
  }
  // Col-major copy of X_te_f32
  std::vector<float> X_te_f32_col(static_cast<size_t>(n_te) * p);
  for (int32_t r = 0; r < n_te; ++r) {
    for (int32_t c = 0; c < p; ++c) {
      X_te_f32_col[static_cast<size_t>(c) * n_te + r] = X_te_f32[static_cast<size_t>(r) * p + c];
    }
  }

  // Labels for regression, binary, multiclass (3 classes)
  std::vector<float> y_reg(n_tr), y_bin(n_tr), y_mc(n_tr);
  for (int32_t i = 0; i < n_tr; ++i) {
    float s = 0.7f * X_tr[i * p + 0] - 0.9f * X_tr[i * p + 1] + 0.5f * X_tr[i * p + 2] * X_tr[i * p + 3];
    y_reg[i] = s;
    y_bin[i] = s > 0.0f ? 1.0f : 0.0f;
    y_mc[i] = static_cast<float>((s < -0.4f) ? 0 : (s < 0.4f ? 1 : 2));
  }

  struct Case {
    const char* name;
    const std::vector<float>* y;
    const char* train_params;
    bool test_early_stop;
  };
  const Case cases[] = {
      {"regression", &y_reg,
       "objective=regression device_type=cuda split_axis=sparse_oblique num_leaves=15 "
       "min_data_in_leaf=10 learning_rate=0.1 verbose=-1", false},
      {"binary", &y_bin,
       "objective=binary device_type=cuda split_axis=sparse_oblique num_leaves=15 "
       "min_data_in_leaf=10 learning_rate=0.1 verbose=-1", true},
      {"multiclass", &y_mc,
       "objective=multiclass num_class=3 device_type=cuda split_axis=sparse_oblique num_leaves=15 "
       "min_data_in_leaf=10 learning_rate=0.1 verbose=-1", true},
  };

  for (const auto& tc : cases) {
    SCOPED_TRACE(tc.name);
    BoosterHandle booster = TrainBooster(
        X_tr, n_tr, p, *tc.y, "min_data_in_leaf=10 split_axis=sparse_oblique", tc.train_params, 14);
    ASSERT_NE(booster, nullptr);

    // 1. Float32 row-major deterministic raw & normal: exact bit parity with CPU!
    auto cpu_raw_f32 = PredictMatCPU(booster, X_te_f32.data(), C_API_DTYPE_FLOAT32, n_te, p, 1, C_API_PREDICT_RAW_SCORE);
    auto gpu_raw_f32 = PredictMatCUDA(booster, X_te_f32.data(), C_API_DTYPE_FLOAT32, n_te, p, p, 1,
                                      C_API_PREDICT_RAW_SCORE, /*deterministic=*/1);
    ASSERT_EQ(cpu_raw_f32.size(), gpu_raw_f32.size());
    for (size_t i = 0; i < cpu_raw_f32.size(); ++i) {
      EXPECT_EQ(DoubleBits(gpu_raw_f32[i]), DoubleBits(cpu_raw_f32[i])) << "raw f32 mismatch at " << i;
    }

    // 2. Float32 col-major normal deterministic & pairwise
    auto cpu_norm_f32 = PredictMatCPU(booster, X_te_f32.data(), C_API_DTYPE_FLOAT32, n_te, p, 1, C_API_PREDICT_NORMAL);
    auto gpu_norm_col = PredictMatCUDA(booster, X_te_f32_col.data(), C_API_DTYPE_FLOAT32, n_te, p, 1, n_te,
                                       C_API_PREDICT_NORMAL, /*deterministic=*/1);
    auto gpu_norm_pw = PredictMatCUDA(booster, X_te_f32.data(), C_API_DTYPE_FLOAT32, n_te, p, p, 1,
                                      C_API_PREDICT_NORMAL, /*deterministic=*/0);
    for (size_t i = 0; i < cpu_norm_f32.size(); ++i) {
      EXPECT_EQ(DoubleBits(gpu_norm_col[i]), DoubleBits(cpu_norm_f32[i])) << "norm col f32 mismatch at " << i;
      EXPECT_NEAR(gpu_norm_pw[i], cpu_norm_f32[i], 1e-12) << "norm pairwise mismatch at " << i;
    }

    // 3. Float64 row-major deterministic raw
    auto cpu_raw_f64 = PredictMatCPU(booster, X_te_f64.data(), C_API_DTYPE_FLOAT64, n_te, p, 1, C_API_PREDICT_RAW_SCORE);
    auto gpu_raw_f64 = PredictMatCUDA(booster, X_te_f64.data(), C_API_DTYPE_FLOAT64, n_te, p, p, 1,
                                      C_API_PREDICT_RAW_SCORE, /*deterministic=*/1);
    for (size_t i = 0; i < cpu_raw_f64.size(); ++i) {
      EXPECT_EQ(DoubleBits(gpu_raw_f64[i]), DoubleBits(cpu_raw_f64[i])) << "raw f64 mismatch at " << i;
    }

    // 4. Leaf indices: exact int32 equality!
    auto cpu_leaf_d = PredictMatCPU(booster, X_te_f32.data(), C_API_DTYPE_FLOAT32, n_te, p, 1, C_API_PREDICT_LEAF_INDEX);
    std::vector<int32_t> gpu_leaf(cpu_leaf_d.size(), -1);
    int64_t leaf_len = 0;
    EXPECT_EQ(FLC_BoosterPredictForMatCUDA(booster, X_te_f32.data(), C_API_DTYPE_FLOAT32, n_te, p, p, 1, 0, nullptr,
                                           C_API_PREDICT_LEAF_INDEX, 0, -1, "", 1, &leaf_len, gpu_leaf.data(), nullptr),
              0) << FLC_GetLastError();
    ASSERT_EQ(static_cast<size_t>(leaf_len), cpu_leaf_d.size());
    for (size_t i = 0; i < cpu_leaf_d.size(); ++i) {
      EXPECT_EQ(gpu_leaf[i], static_cast<int32_t>(cpu_leaf_d[i])) << "leaf mismatch at " << i;
    }

    // 5. Early stopping parity
    if (tc.test_early_stop) {
      const char* es_params = "pred_early_stop=true pred_early_stop_freq=3 pred_early_stop_margin=0.4";
      auto cpu_es = PredictMatCPU(booster, X_te_f32.data(), C_API_DTYPE_FLOAT32, n_te, p, 1,
                                  C_API_PREDICT_RAW_SCORE, es_params);
      auto gpu_es = PredictMatCUDA(booster, X_te_f32.data(), C_API_DTYPE_FLOAT32, n_te, p, p, 1,
                                   C_API_PREDICT_RAW_SCORE, 1, es_params);
      for (size_t i = 0; i < cpu_es.size(); ++i) {
        EXPECT_EQ(DoubleBits(gpu_es[i]), DoubleBits(cpu_es[i])) << "early_stop mismatch at " << i;
      }
    }

    // 6. pred_contrib and pred_interactions must fail cleanly on oblique trees (matching CPU)
    int64_t contrib_len = 0;
    EXPECT_EQ(FLC_BoosterCalcNumPredict(booster, n_te, C_API_PREDICT_CONTRIB, 0, -1, &contrib_len), 0);
    std::vector<double> contrib_out(static_cast<size_t>(contrib_len), 0.0);
    int64_t out_len = 0;
    EXPECT_NE(FLC_BoosterPredictForMatCUDA(booster, X_te_f32.data(), C_API_DTYPE_FLOAT32, n_te, p, p, 1, 0, nullptr,
                                           C_API_PREDICT_CONTRIB, 0, -1, "", 1, &out_len, contrib_out.data(), nullptr),
              0);
    EXPECT_NE(std::string(FLC_GetLastError()).find("oblique"), std::string::npos);

    EXPECT_EQ(FLC_BoosterFree(booster), 0);
  }
}

TEST(CUDAPredictParity, CompositeAdditiveL2AndHybrid) {
  if (!HasCUDADevice()) {
    GTEST_SKIP() << "No CUDA device available";
  }
  std::mt19937 rng(123);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  const int32_t n_tr = 320;
  const int32_t n_te = 96;
  const int32_t p = 8;
  std::vector<float> X_tr(static_cast<size_t>(n_tr) * p);
  std::vector<float> X_te_f32(static_cast<size_t>(n_te) * p);
  std::vector<double> X_te_f64(static_cast<size_t>(n_te) * p);
  for (auto& v : X_tr) v = norm(rng);
  for (size_t i = 0; i < X_te_f32.size(); ++i) {
    float v = norm(rng);
    if (i % 25 == 0) v = std::numeric_limits<float>::quiet_NaN();
    X_te_f32[i] = v;
    X_te_f64[i] = static_cast<double>(v);
  }
  std::vector<float> y_bin(n_tr), y_reg(n_tr);
  for (int32_t i = 0; i < n_tr; ++i) {
    float s = 1.2f * X_tr[i * p + 0] - 0.8f * X_tr[i * p + 1] + 0.4f * X_tr[i * p + 2];
    y_reg[i] = s;
    y_bin[i] = s > 0.0f ? 1.0f : 0.0f;
  }

  BoosterHandle b1 = TrainBooster(X_tr, n_tr, p, y_bin, "min_data_in_leaf=10",
                                  "objective=binary sigmoid=1.3 num_leaves=8 learning_rate=0.1 verbose=-1", 8);
  BoosterHandle b2 = TrainBooster(X_tr, n_tr, p, y_reg, "min_data_in_leaf=15 linear_tree=true",
                                  "objective=regression linear_tree=true linear_lambda=0.2 num_leaves=6 "
                                  "learning_rate=0.1 verbose=-1", 6);
  ASSERT_NE(b1, nullptr);
  ASSERT_NE(b2, nullptr);

  // 1. Additive residual composite (with clip bounds & sigmoid objective)
  BoosterHandle comp_add = nullptr;
  EXPECT_EQ(FLC_BoosterCreateCompositeAdditive(b1, b2, 1, -2.5, 2.5, 0.0, "binary sigmoid:1.3", &comp_add), 0)
      << FLC_GetLastError();
  ASSERT_NE(comp_add, nullptr);

  for (int raw : {0, 1}) {
    const int ptype = raw ? C_API_PREDICT_RAW_SCORE : C_API_PREDICT_NORMAL;
    auto cpu_f32 = PredictMatCPU(comp_add, X_te_f32.data(), C_API_DTYPE_FLOAT32, n_te, p, 1, ptype);
    auto gpu_f32 = PredictMatCUDA(comp_add, X_te_f32.data(), C_API_DTYPE_FLOAT32, n_te, p, p, 1, ptype, 1);
    auto cpu_f64 = PredictMatCPU(comp_add, X_te_f64.data(), C_API_DTYPE_FLOAT64, n_te, p, 1, ptype);
    auto gpu_f64 = PredictMatCUDA(comp_add, X_te_f64.data(), C_API_DTYPE_FLOAT64, n_te, p, p, 1, ptype, 1);
    for (size_t i = 0; i < cpu_f32.size(); ++i) {
      EXPECT_NEAR(gpu_f32[i], cpu_f32[i], 1e-12) << "add f32 raw=" << raw << " i=" << i;
      EXPECT_NEAR(gpu_f64[i], cpu_f64[i], 1e-12) << "add f64 raw=" << raw << " i=" << i;
    }
  }

  // Test device-pointer input (on_device=1) on CompositeBoosting!
  {
    Falcata::CUDAVector<float> d_x;
    d_x.InitFromHostVector(X_te_f32);
    Falcata::CUDAVector<double> d_out(static_cast<size_t>(n_te));
    int64_t out_len = 0;
    EXPECT_EQ(FLC_BoosterPredictForMatCUDA(comp_add, d_x.RawData(), C_API_DTYPE_FLOAT32, n_te, p, p, 1,
                                           /*data_on_device=*/1, nullptr, C_API_PREDICT_NORMAL, 0, -1, "", 1,
                                           &out_len, d_out.RawData(), nullptr), 0)
        << FLC_GetLastError();
    EXPECT_EQ(out_len, n_te);
    std::vector<double> h_dev_out(static_cast<size_t>(n_te), 0.0);
    EXPECT_EQ(cudaMemcpy(h_dev_out.data(), d_out.RawData(),
                         static_cast<size_t>(n_te) * sizeof(double), cudaMemcpyDeviceToHost),
              cudaSuccess);
    auto cpu_norm = PredictMatCPU(comp_add, X_te_f32.data(), C_API_DTYPE_FLOAT32, n_te, p, 1, C_API_PREDICT_NORMAL);
    for (int32_t i = 0; i < n_te; ++i) {
      EXPECT_NEAR(h_dev_out[i], cpu_norm[i], 1e-12);
    }
  }

  // 2. L2 Residual Stack composite (K=2 strided L1 + L2 residual + top_col_indices + sig_scale != 1)
  BoosterHandle b1b = TrainBooster(X_tr, n_tr, p, y_bin, "min_data_in_leaf=12",
                                   "objective=binary sigmoid=1.3 num_leaves=6 learning_rate=0.12 verbose=-1", 7);
  ASSERT_NE(b1b, nullptr);
  BoosterHandle l1_members[2] = {b1, b1b};
  double l1_weights_merge[2] = {1.0, 1.0};
  int l1_iters[2] = {0, 0};
  BoosterHandle l1_strided = nullptr;
  ASSERT_EQ(FLC_EnsembleMergeBoosters(l1_members, 2, l1_weights_merge, l1_iters, /*strided=*/1, &l1_strided), 0)
      << FLC_GetLastError();
  const int32_t top_cols[2] = {0, 3};
  const int32_t l2_width = 5 + 2 + 2;
  std::vector<float> X_l2(static_cast<size_t>(n_tr) * l2_width);
  for (auto& v : X_l2) v = norm(rng);
  BoosterHandle l2_res = TrainBooster(X_l2, n_tr, l2_width, y_reg, "min_data_in_leaf=10",
                                      "objective=regression num_leaves=6 learning_rate=0.1 verbose=-1", 6);
  const double stack_w[2] = {0.6, 0.4};
  BoosterHandle comp_l2 = nullptr;
  ASSERT_EQ(FLC_BoosterCreateCompositeL2Stack(l1_strided, l2_res, stack_w, 2, -0.15, 1.25,
                                              top_cols, 2, "binary sigmoid:1.25", &comp_l2), 0)
      << FLC_GetLastError();
  for (int raw : {0, 1}) {
    const int ptype = raw ? C_API_PREDICT_RAW_SCORE : C_API_PREDICT_NORMAL;
    auto cpu_l2 = PredictMatCPU(comp_l2, X_te_f32.data(), C_API_DTYPE_FLOAT32, n_te, p, 1, ptype);
    auto gpu_l2 = PredictMatCUDA(comp_l2, X_te_f32.data(), C_API_DTYPE_FLOAT32, n_te, p, p, 1, ptype, 1);
    for (size_t i = 0; i < cpu_l2.size(); ++i) {
      EXPECT_NEAR(gpu_l2[i], cpu_l2[i], 1e-12) << "l2 raw=" << raw << " i=" << i;
    }
  }

  // 3. Hybrid additive composite (primary + clipped weighted linear + log1p term + scalar intercept + temperature)
  BoosterHandle log1p_list[1] = {b2};
  double log1p_w[1] = {0.3};
  double log1p_smear[1] = {1.05};
  double log1p_zlo[1] = {-5.0};
  double log1p_zhi[1] = {5.0};
  BoosterHandle comp_hyb = nullptr;
  EXPECT_EQ(FLC_BoosterCreateCompositeHybrid(
                p, b1, b2, 0.45, /*has_linear_clip=*/1, -1.5, 1.5,
                log1p_list, log1p_w, log1p_smear, log1p_zlo, log1p_zhi, 1,
                nullptr, 0, 0.0, nullptr, 0,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                /*scalar_intercept=*/0.25, nullptr, 0, /*temperature=*/1.4,
                /*is_binary=*/1, /*num_classes=*/1, "binary sigmoid:1.0", &comp_hyb), 0)
      << FLC_GetLastError();
  for (int raw : {0, 1}) {
    const int ptype = raw ? C_API_PREDICT_RAW_SCORE : C_API_PREDICT_NORMAL;
    auto cpu_h = PredictMatCPU(comp_hyb, X_te_f64.data(), C_API_DTYPE_FLOAT64, n_te, p, 1, ptype);
    auto gpu_h = PredictMatCUDA(comp_hyb, X_te_f64.data(), C_API_DTYPE_FLOAT64, n_te, p, p, 1, ptype, 1);
    for (size_t i = 0; i < cpu_h.size(); ++i) {
      EXPECT_EQ(DoubleBits(gpu_h[i]), DoubleBits(cpu_h[i])) << "hybrid raw=" << raw << " i=" << i;
    }
  }

  EXPECT_EQ(FLC_BoosterFree(comp_hyb), 0);
  EXPECT_EQ(FLC_BoosterFree(comp_l2), 0);
  EXPECT_EQ(FLC_BoosterFree(l2_res), 0);
  EXPECT_EQ(FLC_BoosterFree(l1_strided), 0);
  EXPECT_EQ(FLC_BoosterFree(b1b), 0);
  EXPECT_EQ(FLC_BoosterFree(comp_add), 0);
  EXPECT_EQ(FLC_BoosterFree(b2), 0);
  EXPECT_EQ(FLC_BoosterFree(b1), 0);
}

TEST(CUDAPredictParity, CSRAndCSCAndUltraWideAndEdgeCases) {
  if (!HasCUDADevice()) {
    GTEST_SKIP() << "No CUDA device available";
  }
  std::mt19937 rng(777);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  const int32_t n_tr = 300;
  const int32_t n_te = 80;
  const int32_t p = 12;
  std::vector<float> X_tr(static_cast<size_t>(n_tr) * p, 0.0f);
  for (size_t i = 0; i < X_tr.size(); ++i) {
    if (i % 3 != 0) X_tr[i] = norm(rng);
  }
  std::vector<float> y_tr(n_tr);
  for (int32_t i = 0; i < n_tr; ++i) {
    y_tr[i] = X_tr[i * p + 0] - 0.5f * X_tr[i * p + 4] + 0.3f * X_tr[i * p + 9];
  }
  BoosterHandle booster = TrainBooster(
      X_tr, n_tr, p, y_tr, "min_data_in_leaf=10 zero_as_missing=true",
      "objective=regression zero_as_missing=true num_leaves=12 learning_rate=0.1 verbose=-1", 10);
  ASSERT_NE(booster, nullptr);

  // Build CSR with empty rows, NaNs, tiny values, unsorted/duplicate indices!
  std::vector<int32_t> indptr32(1, 0);
  std::vector<int64_t> indptr64(1, 0);
  std::vector<int32_t> indices;
  std::vector<float> data_f32;
  std::vector<double> data_f64;
  for (int32_t r = 0; r < n_te; ++r) {
    if (r % 7 == 0) {
      // empty row
    } else if (r % 5 == 0) {
      // unsorted + duplicate column index (last-write-wins!)
      indices.push_back(4); data_f32.push_back(1.0f); data_f64.push_back(1.0);
      indices.push_back(1); data_f32.push_back(std::numeric_limits<float>::quiet_NaN());
      data_f64.push_back(std::numeric_limits<double>::quiet_NaN());
      indices.push_back(4); data_f32.push_back(-2.5f); data_f64.push_back(-2.5);
    } else {
      for (int32_t c = 0; c < p; ++c) {
        if ((r + c) % 3 == 0) {
          float v = norm(rng);
          if ((r * p + c) % 17 == 0) v = 1e-38f;
          indices.push_back(c);
          data_f32.push_back(v);
          data_f64.push_back(static_cast<double>(v));
        }
      }
    }
    indptr32.push_back(static_cast<int32_t>(indices.size()));
    indptr64.push_back(static_cast<int64_t>(indices.size()));
  }

  // Compare CSR int32/int64 x float32/float64 x raw/leaf
  for (int ptr_t : {C_API_DTYPE_INT32, C_API_DTYPE_INT64}) {
    const void* indptr = (ptr_t == C_API_DTYPE_INT32)
                             ? static_cast<const void*>(indptr32.data())
                             : static_cast<const void*>(indptr64.data());
    for (int dat_t : {C_API_DTYPE_FLOAT32, C_API_DTYPE_FLOAT64}) {
      const void* dat = (dat_t == C_API_DTYPE_FLOAT32)
                            ? static_cast<const void*>(data_f32.data())
                            : static_cast<const void*>(data_f64.data());
      std::vector<double> cpu_out(n_te), gpu_out(n_te);
      int64_t cpu_len = 0, gpu_len = 0;
      EXPECT_EQ(FLC_BoosterPredictForCSR(booster, indptr, ptr_t, indices.data(), dat, dat_t,
                                         n_te + 1, static_cast<int64_t>(indices.size()), p,
                                         C_API_PREDICT_RAW_SCORE, 0, -1, "", &cpu_len, cpu_out.data()), 0)
          << FLC_GetLastError();
      EXPECT_EQ(FLC_BoosterPredictForCSRCUDA(booster, indptr, ptr_t, indices.data(), dat, dat_t,
                                             n_te + 1, static_cast<int64_t>(indices.size()), p,
                                             C_API_PREDICT_RAW_SCORE, 0, -1, "", 1, &gpu_len, gpu_out.data(), nullptr),
                0) << FLC_GetLastError();
      ASSERT_EQ(gpu_len, cpu_len);
      for (int32_t i = 0; i < n_te; ++i) {
        EXPECT_EQ(DoubleBits(gpu_out[i]), DoubleBits(cpu_out[i])) << "CSR mismatch at " << i;
      }
    }
  }

  // Empty 0-row CSR
  {
    int32_t empty_ptr[1] = {0};
    int64_t out_len = -1;
    EXPECT_EQ(FLC_BoosterPredictForCSRCUDA(booster, empty_ptr, C_API_DTYPE_INT32, nullptr, nullptr,
                                           C_API_DTYPE_FLOAT32, 1, 0, p, C_API_PREDICT_NORMAL, 0, -1, "", 1,
                                           &out_len, nullptr, nullptr), 0)
        << FLC_GetLastError();
    EXPECT_EQ(out_len, 0);
  }

  // Canonical CSC with NaNs
  {
    std::vector<int32_t> col_ptr(1, 0);
    std::vector<int32_t> row_idx;
    std::vector<float> csc_f32;
    for (int32_t c = 0; c < p; ++c) {
      for (int32_t r = 0; r < n_te; ++r) {
        if ((r + c * 3) % 4 == 0) {
          row_idx.push_back(r);
          csc_f32.push_back((r == 0 && c == 0) ? std::numeric_limits<float>::quiet_NaN() : norm(rng));
        }
      }
      col_ptr.push_back(static_cast<int32_t>(row_idx.size()));
    }
    std::vector<double> cpu_csc(n_te), gpu_csc(n_te);
    int64_t cpu_len = 0, gpu_len = 0;
    EXPECT_EQ(FLC_BoosterPredictForCSC(booster, col_ptr.data(), C_API_DTYPE_INT32, row_idx.data(),
                                       csc_f32.data(), C_API_DTYPE_FLOAT32, p + 1,
                                       static_cast<int64_t>(row_idx.size()), n_te,
                                       C_API_PREDICT_NORMAL, 0, -1, "", &cpu_len, cpu_csc.data()), 0)
        << FLC_GetLastError();
    EXPECT_EQ(FLC_BoosterPredictForCSCCUDA(booster, col_ptr.data(), C_API_DTYPE_INT32, row_idx.data(),
                                           csc_f32.data(), C_API_DTYPE_FLOAT32, p + 1,
                                           static_cast<int64_t>(row_idx.size()), n_te,
                                           C_API_PREDICT_NORMAL, 0, -1, "", 1, &gpu_len, gpu_csc.data(), nullptr), 0)
        << FLC_GetLastError();
    ASSERT_EQ(gpu_len, cpu_len);
    for (int32_t i = 0; i < n_te; ++i) {
      EXPECT_EQ(DoubleBits(gpu_csc[i]), DoubleBits(cpu_csc[i])) << "CSC mismatch at " << i;
    }

    // Duplicate row index in CSC is rejected by both CPU and CUDA entry points.
    std::vector<int32_t> dup_col_ptr(p + 1, 2);
    dup_col_ptr[0] = 0;
    std::vector<int32_t> dup_row_idx = {4, 4};
    std::vector<float> dup_vals = {1.5f, 999.0f};
    EXPECT_EQ(FLC_BoosterPredictForCSC(booster, dup_col_ptr.data(), C_API_DTYPE_INT32, dup_row_idx.data(),
                                       dup_vals.data(), C_API_DTYPE_FLOAT32, p + 1, 2, n_te,
                                       C_API_PREDICT_NORMAL, 0, -1, "", &cpu_len, cpu_csc.data()), -1);
    EXPECT_EQ(FLC_BoosterPredictForCSCCUDA(booster, dup_col_ptr.data(), C_API_DTYPE_INT32, dup_row_idx.data(),
                                           dup_vals.data(), C_API_DTYPE_FLOAT32, p + 1, 2, n_te,
                                           C_API_PREDICT_NORMAL, 0, -1, "", 1, &gpu_len, gpu_csc.data(), nullptr), -1);
  }

  // Mismatched column width with predict_disable_shape_check=true
  {
    std::vector<double> cpu_narrow(n_te), gpu_narrow(n_te);
    int64_t cpu_len = 0, gpu_len = 0;
    const int32_t narrow_cols = 5;
    std::vector<int32_t> n_indptr(1, 0), n_indices;
    std::vector<float> n_data;
    for (int32_t r = 0; r < n_te; ++r) {
      for (int32_t c = 0; c < narrow_cols; ++c) {
        if ((r + c) % 2 == 0) {
          n_indices.push_back(c);
          n_data.push_back(norm(rng));
        }
      }
      n_indptr.push_back(static_cast<int32_t>(n_indices.size()));
    }
    EXPECT_EQ(FLC_BoosterPredictForCSR(booster, n_indptr.data(), C_API_DTYPE_INT32, n_indices.data(),
                                       n_data.data(), C_API_DTYPE_FLOAT32, n_te + 1,
                                       static_cast<int64_t>(n_indices.size()), narrow_cols,
                                       C_API_PREDICT_NORMAL, 0, -1, "predict_disable_shape_check=true",
                                       &cpu_len, cpu_narrow.data()), 0);
    EXPECT_EQ(FLC_BoosterPredictForCSRCUDA(booster, n_indptr.data(), C_API_DTYPE_INT32, n_indices.data(),
                                           n_data.data(), C_API_DTYPE_FLOAT32, n_te + 1,
                                           static_cast<int64_t>(n_indices.size()), narrow_cols,
                                           C_API_PREDICT_NORMAL, 0, -1, "predict_disable_shape_check=true",
                                           1, &gpu_len, gpu_narrow.data(), nullptr), 0);
    for (int32_t i = 0; i < n_te; ++i) {
      EXPECT_EQ(DoubleBits(gpu_narrow[i]), DoubleBits(cpu_narrow[i]));
    }
  }

  // Ultra-wide sparse model (70,000 features) exercising O(nnz) PredictCSRDirectKernel!
  {
    const int32_t wide_p = 70000;
    const int32_t wide_n = 120;
    std::vector<int32_t> w_indptr(1, 0), w_indices;
    std::vector<float> w_data, w_y(wide_n);
    const int32_t active_cols[4] = {0, 12345, 54321, 69999};
    for (int32_t r = 0; r < wide_n; ++r) {
      float acc = 0.0f;
      for (int j = 0; j < 4; ++j) {
        float v = norm(rng);
        w_indices.push_back(active_cols[j]);
        w_data.push_back(v);
        acc += (j % 2 == 0 ? 1.0f : -1.0f) * v;
      }
      w_y[r] = acc;
      w_indptr.push_back(static_cast<int32_t>(w_indices.size()));
    }
    DatasetHandle dw = nullptr;
    EXPECT_EQ(FLC_DatasetCreateFromCSR(w_indptr.data(), C_API_DTYPE_INT32, w_indices.data(), w_data.data(),
                                       C_API_DTYPE_FLOAT32, wide_n + 1, static_cast<int64_t>(w_indices.size()),
                                       wide_p, "min_data_in_leaf=5", nullptr, &dw), 0) << FLC_GetLastError();
    EXPECT_EQ(FLC_DatasetSetField(dw, "label", w_y.data(), wide_n, C_API_DTYPE_FLOAT32), 0);
    BoosterHandle w_bst = nullptr;
    EXPECT_EQ(FLC_BoosterCreate(dw, "objective=regression num_leaves=8 learning_rate=0.1 verbose=-1", &w_bst), 0);
    int fin = 0;
    for (int it = 0; it < 18; ++it) {
      EXPECT_EQ(FLC_BoosterUpdateOneIter(w_bst, &fin), 0);
    }
    std::vector<double> cpu_w(wide_n), gpu_w(wide_n), gpu_pw(wide_n);
    int64_t cpu_len = 0, gpu_len = 0;
    EXPECT_EQ(FLC_BoosterPredictForCSR(w_bst, w_indptr.data(), C_API_DTYPE_INT32, w_indices.data(),
                                       w_data.data(), C_API_DTYPE_FLOAT32, wide_n + 1,
                                       static_cast<int64_t>(w_indices.size()), wide_p,
                                       C_API_PREDICT_NORMAL, 0, -1, "", &cpu_len, cpu_w.data()), 0);
    EXPECT_EQ(FLC_BoosterPredictForCSRCUDA(w_bst, w_indptr.data(), C_API_DTYPE_INT32, w_indices.data(),
                                           w_data.data(), C_API_DTYPE_FLOAT32, wide_n + 1,
                                           static_cast<int64_t>(w_indices.size()), wide_p,
                                           C_API_PREDICT_NORMAL, 0, -1, "", 1, &gpu_len, gpu_w.data(), nullptr), 0)
        << FLC_GetLastError();
    ASSERT_EQ(gpu_len, cpu_len);
    for (int32_t i = 0; i < wide_n; ++i) {
      EXPECT_EQ(DoubleBits(gpu_w[i]), DoubleBits(cpu_w[i])) << "ultra-wide CSR deterministic mismatch at " << i;
    }
    // Verify default mode (deterministic=0) uses canonical pairwise group-of-8 reduction bit-identically.
    EXPECT_EQ(FLC_BoosterPredictForCSRCUDA(w_bst, w_indptr.data(), C_API_DTYPE_INT32, w_indices.data(),
                                           w_data.data(), C_API_DTYPE_FLOAT32, wide_n + 1,
                                           static_cast<int64_t>(w_indices.size()), wide_p,
                                           C_API_PREDICT_RAW_SCORE, 0, -1, "", 0, &gpu_len, gpu_pw.data(), nullptr), 0)
        << FLC_GetLastError();
    std::vector<double> g0(wide_n), g1(wide_n), g2(wide_n);
    EXPECT_EQ(FLC_BoosterPredictForCSR(w_bst, w_indptr.data(), C_API_DTYPE_INT32, w_indices.data(),
                                       w_data.data(), C_API_DTYPE_FLOAT32, wide_n + 1,
                                       static_cast<int64_t>(w_indices.size()), wide_p,
                                       C_API_PREDICT_RAW_SCORE, 0, 8, "", &cpu_len, g0.data()), 0);
    EXPECT_EQ(FLC_BoosterPredictForCSR(w_bst, w_indptr.data(), C_API_DTYPE_INT32, w_indices.data(),
                                       w_data.data(), C_API_DTYPE_FLOAT32, wide_n + 1,
                                       static_cast<int64_t>(w_indices.size()), wide_p,
                                       C_API_PREDICT_RAW_SCORE, 8, 8, "", &cpu_len, g1.data()), 0);
    EXPECT_EQ(FLC_BoosterPredictForCSR(w_bst, w_indptr.data(), C_API_DTYPE_INT32, w_indices.data(),
                                       w_data.data(), C_API_DTYPE_FLOAT32, wide_n + 1,
                                       static_cast<int64_t>(w_indices.size()), wide_p,
                                       C_API_PREDICT_RAW_SCORE, 16, 2, "", &cpu_len, g2.data()), 0);
    for (int32_t i = 0; i < wide_n; ++i) {
      const double expected_pw = (g0[i] + g1[i]) + g2[i];
      EXPECT_EQ(DoubleBits(gpu_pw[i]), DoubleBits(expected_pw)) << "ultra-wide CSR pairwise mismatch at " << i;
    }
    EXPECT_EQ(FLC_BoosterFree(w_bst), 0);
    EXPECT_EQ(FLC_DatasetFree(dw), 0);
  }

  EXPECT_EQ(FLC_BoosterFree(booster), 0);
}

TEST(CUDAPredictParity, ArrowAllTypesNullsOffsetsAndMultiChunk) {
  if (!HasCUDADevice()) {
    GTEST_SKIP() << "No CUDA device available";
  }
  using Falcata::arrow_test::MakePrimitiveArray;
  using Falcata::arrow_test::MakeStream;
  using Falcata::arrow_test::MakeStructArrayFromChildren;
  using Falcata::arrow_test::MakeStructSchema;
  const std::vector<Falcata::ArrowType> types = {
      Falcata::ArrowType::INT8,   Falcata::ArrowType::INT16,  Falcata::ArrowType::INT32,
      Falcata::ArrowType::INT64,  Falcata::ArrowType::UINT8,  Falcata::ArrowType::UINT16,
      Falcata::ArrowType::UINT32, Falcata::ArrowType::UINT64, Falcata::ArrowType::FLOAT,
      Falcata::ArrowType::DOUBLE, Falcata::ArrowType::BOOL,
  };
  const int32_t p = static_cast<int32_t>(types.size());
  const int32_t n_tr = 240;
  std::mt19937 rng(999);
  std::uniform_real_distribution<float> unif(0.0f, 10.0f);
  std::vector<float> X_tr(static_cast<size_t>(n_tr) * p);
  std::vector<float> y_tr(n_tr);
  for (int32_t r = 0; r < n_tr; ++r) {
    for (int32_t c = 0; c < p; ++c) {
      X_tr[r * p + c] = (c == p - 1) ? static_cast<float>(r & 1) : std::floor(unif(rng));
    }
    y_tr[r] = 0.5f * X_tr[r * p + 0] - 0.3f * X_tr[r * p + 3] + 0.8f * X_tr[r * p + 9] + 2.0f * X_tr[r * p + 10];
  }
  BoosterHandle booster = TrainBooster(
      X_tr, n_tr, p, y_tr, "min_data_in_leaf=10",
      "objective=regression num_leaves=10 learning_rate=0.1 verbose=-1", 10);
  ASSERT_NE(booster, nullptr);

  auto build_stream = [&]() {
    std::vector<Falcata::UniqueArrowArray> chunks;
    // Chunk 0: 19 rows with non-byte-aligned offset=3 and validity nulls!
    {
      const int64_t raw_len = 22;
      const int64_t off = 3;
      std::vector<Falcata::UniqueArrowArray> children;
      for (int32_t c = 0; c < p; ++c) {
        std::vector<double> vals(raw_len);
        for (int64_t r = 0; r < raw_len; ++r) {
          if (c == p - 1) vals[r] = ((r + c) % 2 == 0) ? 1.0 : 0.0;
          else if (c == 3) vals[r] = static_cast<double>(100000000LL + r * 7);  // tests >2^24 int64 exactness
          else vals[r] = static_cast<double>((r * 3 + c) % 10);
        }
        std::vector<int64_t> nulls;
        if (c % 2 == 0) nulls = {4, 11, 18};
        children.push_back(MakePrimitiveArray<double>(types[c], vals, nulls, off));
      }
      chunks.push_back(MakeStructArrayFromChildren(std::move(children), raw_len - off, 0));
    }
    // Chunk 1: 15 rows with offset=0, no nulls
    {
      const int64_t len = 15;
      std::vector<Falcata::UniqueArrowArray> children;
      for (int32_t c = 0; c < p; ++c) {
        std::vector<double> vals(len);
        for (int64_t r = 0; r < len; ++r) {
          vals[r] = (c == p - 1) ? static_cast<double>(r & 1) : static_cast<double>((r + c) % 9);
        }
        children.push_back(MakePrimitiveArray<double>(types[c], vals));
      }
      chunks.push_back(MakeStructArrayFromChildren(std::move(children), len, 0));
    }
    return MakeStream(MakeStructSchema(types), std::move(chunks));
  };

  const int64_t total_rows = 19 + 15;
  std::vector<double> cpu_out(total_rows), gpu_out(total_rows);
  int64_t cpu_len = 0, gpu_len = 0;
  auto s_cpu = build_stream();
  auto s_gpu = build_stream();
  EXPECT_EQ(FLC_BoosterPredictForArrowStream(booster, s_cpu.get(), C_API_PREDICT_RAW_SCORE, 0, -1, "",
                                             &cpu_len, cpu_out.data()), 0) << FLC_GetLastError();
  EXPECT_EQ(FLC_BoosterPredictForArrowStreamCUDA(booster, s_gpu.get(), C_API_PREDICT_RAW_SCORE, 0, -1, "",
                                                 /*deterministic=*/1, &gpu_len, gpu_out.data(), nullptr), 0)
      << FLC_GetLastError();
  ASSERT_EQ(gpu_len, cpu_len);
  for (int64_t i = 0; i < total_rows; ++i) {
    EXPECT_EQ(DoubleBits(gpu_out[i]), DoubleBits(cpu_out[i])) << "Arrow all-types mismatch at row " << i;
  }

  // Test pred_leaf on Arrow CUDA
  auto s_leaf_cpu = build_stream();
  auto s_leaf_gpu = build_stream();
  int64_t leaf_expected = 0;
  EXPECT_EQ(FLC_BoosterCalcNumPredict(booster, static_cast<int>(total_rows), C_API_PREDICT_LEAF_INDEX, 0, -1, &leaf_expected), 0);
  std::vector<double> cpu_leaf(static_cast<size_t>(leaf_expected));
  std::vector<int32_t> gpu_leaf(static_cast<size_t>(leaf_expected));
  EXPECT_EQ(FLC_BoosterPredictForArrowStream(booster, s_leaf_cpu.get(), C_API_PREDICT_LEAF_INDEX, 0, -1, "",
                                             &cpu_len, cpu_leaf.data()), 0);
  EXPECT_EQ(FLC_BoosterPredictForArrowStreamCUDA(booster, s_leaf_gpu.get(), C_API_PREDICT_LEAF_INDEX, 0, -1, "",
                                                 1, &gpu_len, gpu_leaf.data(), nullptr), 0) << FLC_GetLastError();
  ASSERT_EQ(gpu_len, cpu_len);
  for (int64_t i = 0; i < leaf_expected; ++i) {
    EXPECT_EQ(gpu_leaf[i], static_cast<int32_t>(cpu_leaf[i]));
  }

  // Test empty 0-row Arrow stream on CUDA
  {
    std::vector<Falcata::UniqueArrowArray> empty_chunks;
    auto s_empty = MakeStream(MakeStructSchema(types), std::move(empty_chunks));
    int64_t empty_len = -1;
    EXPECT_EQ(FLC_BoosterPredictForArrowStreamCUDA(booster, s_empty.get(), C_API_PREDICT_NORMAL, 0, -1, "",
                                                   1, &empty_len, nullptr, nullptr), 0) << FLC_GetLastError();
    EXPECT_EQ(empty_len, 0);
  }

  EXPECT_EQ(FLC_BoosterFree(booster), 0);
}

TEST(CUDAPredictParity, CompositeContributionsFromHostAndDeviceMemory) {
  if (!HasCUDADevice()) {
    GTEST_SKIP() << "No CUDA device available";
  }
  const int32_t nrow = 700, ncol = 6;
  std::mt19937 rng(7);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  std::vector<float> X(static_cast<size_t>(nrow) * ncol);
  for (auto& v : X) v = norm(rng);
  std::vector<float> y(nrow);
  for (int32_t i = 0; i < nrow; ++i) y[i] = X[i * ncol] - X[i * ncol + 1] * X[i * ncol + 2];
  const char* params = "objective=regression device_type=cpu num_leaves=15 min_data_in_leaf=5 verbosity=-1";
  BoosterHandle first = TrainBooster(X, nrow, ncol, y, "verbosity=-1", params, 6);
  BoosterHandle second = TrainBooster(X, nrow, ncol, y, "verbosity=-1", params, 3);
  BoosterHandle comp = nullptr;
  ASSERT_EQ(FLC_BoosterCreateCompositeAdditive(first, second, 0, 0.0, 0.0, 0.0, "regression", &comp), 0)
      << FLC_GetLastError();
  const std::vector<double> cpu =
      PredictMatCPU(comp, X.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1, C_API_PREDICT_CONTRIB);
  EXPECT_EQ(cpu, PredictMatCUDA(comp, X.data(), C_API_DTYPE_FLOAT32, nrow, ncol, ncol, 1, C_API_PREDICT_CONTRIB, 1));

  float* d_x = nullptr;
  double* d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_x, X.size() * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_out, cpu.size() * sizeof(double)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_x, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
  int64_t out_len = 0;
  ASSERT_EQ(FLC_BoosterPredictForMatCUDA(comp, d_x, C_API_DTYPE_FLOAT32, nrow, ncol, ncol, 1, /*data_on_device=*/1,
                                         nullptr, C_API_PREDICT_CONTRIB, 0, -1, "", 1, &out_len, d_out, nullptr), 0)
      << FLC_GetLastError();
  ASSERT_EQ(out_len, static_cast<int64_t>(cpu.size()));
  std::vector<double> device(cpu.size());
  ASSERT_EQ(cudaMemcpy(device.data(), d_out, device.size() * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(cpu, device);
  EXPECT_EQ(cudaFree(d_x), cudaSuccess);
  EXPECT_EQ(cudaFree(d_out), cudaSuccess);
  for (BoosterHandle b : {comp, second, first}) EXPECT_EQ(FLC_BoosterFree(b), 0);
}

}  // namespace
