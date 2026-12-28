/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>
#include <gtest/gtest.h>

#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

#ifdef USE_CUDA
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

DatasetHandle MakeDatasetF32(const std::vector<float>& x, int32_t nrow, int32_t ncol,
                             const std::vector<float>& y, const char* params,
                             const std::vector<float>* weights = nullptr) {
  DatasetHandle ds = nullptr;
  EXPECT_EQ(0, FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1, params, nullptr, &ds))
      << FLC_GetLastError();
  if (ds == nullptr) return nullptr;
  EXPECT_EQ(0, FLC_DatasetSetField(ds, "label", y.data(), static_cast<int>(y.size()), C_API_DTYPE_FLOAT32))
      << FLC_GetLastError();
  if (weights != nullptr) {
    EXPECT_EQ(0, FLC_DatasetSetField(ds, "weight", weights->data(), static_cast<int>(weights->size()),
                                     C_API_DTYPE_FLOAT32))
        << FLC_GetLastError();
  }
  return ds;
}
#endif

DatasetHandle MakeDatasetF64(const std::vector<double>& x, int32_t nrow, int32_t ncol,
                             const std::vector<float>& y, const char* params,
                             const std::vector<float>* weights = nullptr) {
  DatasetHandle ds = nullptr;
  EXPECT_EQ(0, FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1, params, nullptr, &ds))
      << FLC_GetLastError();
  if (ds == nullptr) return nullptr;
  EXPECT_EQ(0, FLC_DatasetSetField(ds, "label", y.data(), static_cast<int>(y.size()), C_API_DTYPE_FLOAT32))
      << FLC_GetLastError();
  if (weights != nullptr) {
    EXPECT_EQ(0, FLC_DatasetSetField(ds, "weight", weights->data(), static_cast<int>(weights->size()),
                                     C_API_DTYPE_FLOAT32))
        << FLC_GetLastError();
  }
  return ds;
}

BoosterHandle TrainBooster(DatasetHandle ds, const char* params, int rounds) {
  BoosterHandle b = nullptr;
  EXPECT_EQ(0, FLC_BoosterCreate(ds, params, &b)) << FLC_GetLastError();
  if (b == nullptr) return nullptr;
  int finished = 0;
  for (int it = 0; it < rounds && !finished; ++it) {
    EXPECT_EQ(0, FLC_BoosterUpdateOneIter(b, &finished)) << FLC_GetLastError();
  }
  return b;
}

std::vector<double> PredictCPU(BoosterHandle b, const void* x, int dtype, int32_t nrow, int32_t ncol,
                               int pred_type = C_API_PREDICT_NORMAL) {
  int64_t out_len = 0;
  EXPECT_EQ(0, FLC_BoosterCalcNumPredict(b, nrow, pred_type, 0, -1, &out_len)) << FLC_GetLastError();
  std::vector<double> out(static_cast<size_t>(out_len), 0.0);
  int64_t actual = 0;
  EXPECT_EQ(0, FLC_BoosterPredictForMat(b, x, dtype, nrow, ncol, 1, pred_type, 0, -1,
                                        "num_threads=4", &actual, out.data()))
      << FLC_GetLastError();
  EXPECT_EQ(actual, out_len);
  return out;
}

double MaxAbsDiffFinite(const std::vector<double>& a, const std::vector<double>& b) {
  EXPECT_EQ(a.size(), b.size());
  double m = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    EXPECT_TRUE(std::isfinite(a[i]) && std::isfinite(b[i]))
        << "nonfinite value at index " << i << ": a=" << a[i] << ", b=" << b[i];
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      return std::numeric_limits<double>::infinity();
    }
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

#ifdef USE_CUDA
std::vector<double> PredictCUDA(BoosterHandle b, const void* x, int dtype, int32_t nrow, int32_t ncol,
                                int pred_type = C_API_PREDICT_NORMAL) {
  int64_t out_len = 0;
  EXPECT_EQ(0, FLC_BoosterCalcNumPredict(b, nrow, pred_type, 0, -1, &out_len)) << FLC_GetLastError();
  std::vector<double> out(static_cast<size_t>(out_len), 0.0);
  int64_t actual = 0;
  EXPECT_EQ(0, FLC_BoosterPredictForMatCUDA(b, x, dtype, nrow, ncol, ncol, 1, 0, nullptr, pred_type,
                                            0, -1, "", 1, &actual, out.data(), nullptr))
      << FLC_GetLastError();
  EXPECT_EQ(actual, out_len);
  return out;
}
#endif

}  // namespace

#ifdef USE_CUDA
// Issue #1293: CUDA objective=binary must classify labels in (0, 1) as positive (label > 0), matching CPU.
TEST(CudaBinaryVecCompositeFixes, BinarySoftLabelsMatchHardAndCPU) {
  if (!HasCUDADevice()) {
    GTEST_SKIP() << "No usable CUDA device available";
  }
  const int32_t n = 3000;
  const int32_t p = 5;
  std::mt19937 rng(1293);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  std::uniform_real_distribution<float> wdist(0.3f, 2.5f);

  std::vector<float> X(static_cast<size_t>(n) * p);
  std::vector<float> y_soft(n), y_hard(n), w(n);
  for (int32_t i = 0; i < n; ++i) {
    for (int32_t j = 0; j < p; ++j) {
      X[static_cast<size_t>(i) * p + j] = norm(rng);
    }
    const float x0 = X[static_cast<size_t>(i) * p + 0];
    const float x1 = X[static_cast<size_t>(i) * p + 1];
    float s = 1.0f / (1.0f + std::exp(-2.0f * x0));  // strictly in (0, 1)
    if (x1 < 0.0f) s = 0.0f;
    y_soft[i] = s;
    y_hard[i] = (s > 0.0f) ? 1.0f : 0.0f;
    w[i] = wdist(rng);
  }

  for (const char* qm : {"none", "fixedpoint"}) {
    for (bool weighted : {false, true}) {
      for (double spw : {1.0, 2.0}) {
        const std::string base = std::string("objective=binary num_leaves=7 verbosity=-1 num_threads=4 quant_mode=") +
                                 qm + " scale_pos_weight=" + std::to_string(spw);
        const std::string p_cpu = base + " device_type=cpu";
        const std::string p_cuda =
            base + " device_type=cuda" +
            (std::string(qm) == "none" ? " cuda_plan=auto,nonquant_deterministic:on" : "");

        DatasetHandle ds_cpu_s = MakeDatasetF32(X, n, p, y_soft, p_cpu.c_str(), weighted ? &w : nullptr);
        DatasetHandle ds_cuda_s = MakeDatasetF32(X, n, p, y_soft, p_cuda.c_str(), weighted ? &w : nullptr);
        DatasetHandle ds_cuda_h = MakeDatasetF32(X, n, p, y_hard, p_cuda.c_str(), weighted ? &w : nullptr);
        ASSERT_NE(ds_cpu_s, nullptr);
        ASSERT_NE(ds_cuda_s, nullptr);
        ASSERT_NE(ds_cuda_h, nullptr);

        BoosterHandle b_cpu_s = TrainBooster(ds_cpu_s, p_cpu.c_str(), 10);
        BoosterHandle b_cuda_s = TrainBooster(ds_cuda_s, p_cuda.c_str(), 10);
        BoosterHandle b_cuda_h = TrainBooster(ds_cuda_h, p_cuda.c_str(), 10);
        ASSERT_NE(b_cpu_s, nullptr);
        ASSERT_NE(b_cuda_s, nullptr);
        ASSERT_NE(b_cuda_h, nullptr);

        auto pred_cpu_s = PredictCPU(b_cpu_s, X.data(), C_API_DTYPE_FLOAT32, n, p);
        auto pred_cuda_s = PredictCPU(b_cuda_s, X.data(), C_API_DTYPE_FLOAT32, n, p);
        auto pred_cuda_h = PredictCPU(b_cuda_h, X.data(), C_API_DTYPE_FLOAT32, n, p);

        // CUDA soft labels must be bit-identical to CUDA hard (y > 0) labels.
        EXPECT_EQ(MaxAbsDiffFinite(pred_cuda_s, pred_cuda_h), 0.0)
            << "qm=" << qm << " weighted=" << weighted << " spw=" << spw;
        // On quant_mode=none, CUDA soft labels must match CPU soft labels closely.
        if (std::string(qm) == "none") {
          EXPECT_LT(MaxAbsDiffFinite(pred_cpu_s, pred_cuda_s), 1e-4)
              << "qm=" << qm << " weighted=" << weighted << " spw=" << spw;
        }

        FLC_BoosterFree(b_cpu_s);
        FLC_BoosterFree(b_cuda_s);
        FLC_BoosterFree(b_cuda_h);
        FLC_DatasetFree(ds_cpu_s);
        FLC_DatasetFree(ds_cuda_s);
        FLC_DatasetFree(ds_cuda_h);
      }
    }
  }
}

// Issue #1290: CUDA vector leaves with zero_as_missing=true and negative MFB (>= 75% in bin 0 so
// mfb_offset == 1, default_bin > 0) must reconstruct bin 0 across all 3 numerical scan paths:
// narrow warp (PPL=1,2), quantized warp (PPL=1,2,4,8), and block kernel.
TEST(CudaBinaryVecCompositeFixes, VectorLeafZeroAsMissingNegativeMFB) {
  if (!HasCUDADevice()) {
    GTEST_SKIP() << "No usable CUDA device available";
  }
  for (int num_distinct : {4, 33, 65, 130}) {
    const int32_t n = 2000;
    const int32_t p = 2;
    const int32_t K = 2;
    std::mt19937 rng(1290 + num_distinct);
    std::normal_distribution<double> noise(0.0, 0.08);

    std::vector<double> X(static_cast<size_t>(n) * p);
    // MultiRegressionL2 reads labels in target-major layout: Y[target * n + row].
    std::vector<float> Y(static_cast<size_t>(K) * n);

    // Feature 0: bin 0 is -10.0 with 75% of rows (> kSparseThreshold=0.7 -> mfb_offset==1),
    // zero is 10% of rows (default_bin > 0), and remaining 15% cover every intended bin value.
    std::vector<double> other_vals;
    const int n_neg = std::max(1, num_distinct / 2 - 1);
    const int n_pos = std::max(1, num_distinct - n_neg - 2);
    for (int i = 0; i < n_neg; ++i) {
      other_vals.push_back(-9.0 + 8.5 * static_cast<double>(i) / std::max(1, n_neg));
    }
    for (int i = 0; i < n_pos; ++i) {
      other_vals.push_back(0.5 + 9.5 * static_cast<double>(i) / std::max(1, n_pos));
    }
    const int32_t n_mfb = 1500;
    const int32_t n_zero = 200;
    std::vector<double> x0_vals(n);
    for (int32_t i = 0; i < n_mfb; ++i) x0_vals[i] = -10.0;
    for (int32_t i = n_mfb; i < n_mfb + n_zero; ++i) x0_vals[i] = 0.0;
    for (int32_t i = n_mfb + n_zero; i < n; ++i) {
      const size_t idx = static_cast<size_t>(i - (n_mfb + n_zero)) % other_vals.size();
      x0_vals[i] = other_vals[idx];
    }
    std::shuffle(x0_vals.begin(), x0_vals.end(), rng);

    for (int32_t i = 0; i < n; ++i) {
      const double x0 = x0_vals[i];
      X[static_cast<size_t>(i) * p + 0] = x0;
      // Feature 1 has only 3 distinct values so vec_max_scan_len_ is governed by feature 0's bin count!
      X[static_cast<size_t>(i) * p + 1] = static_cast<double>((i % 3) - 1);
      const double step = (x0 >= 0.0) ? 1.0 : 0.0;
      Y[0 * static_cast<size_t>(n) + i] = static_cast<float>(2.0 * step + noise(rng));
      Y[1 * static_cast<size_t>(n) + i] = static_cast<float>(-1.0 * step + noise(rng));
    }

    const char* ds_params = "zero_as_missing=true min_data_in_bin=1 max_bin=255 verbosity=-1";
    for (const char* qm : {"none", "fixedpoint"}) {
      const std::string base =
          std::string("objective=multi_regression tree_mode=vector_leaf num_class=2 zero_as_missing=true "
                      "min_data_in_bin=1 max_bin=255 num_leaves=4 verbosity=-1 num_threads=4 quant_mode=") +
          qm;
      const std::string p_cpu = base + " device_type=cpu";
      const std::string p_cuda =
          base + " device_type=cuda" +
          (std::string(qm) == "none" ? " cuda_plan=auto,nonquant_deterministic:on" : "");

      DatasetHandle ds_cpu = MakeDatasetF64(X, n, p, Y, ds_params);
      DatasetHandle ds_cuda = MakeDatasetF64(X, n, p, Y, ds_params);
      ASSERT_NE(ds_cpu, nullptr);
      ASSERT_NE(ds_cuda, nullptr);
      BoosterHandle b_cpu = TrainBooster(ds_cpu, p_cpu.c_str(), 2);
      BoosterHandle b_cuda = TrainBooster(ds_cuda, p_cuda.c_str(), 2);
      ASSERT_NE(b_cpu, nullptr);
      ASSERT_NE(b_cuda, nullptr);

      auto pred_cpu = PredictCPU(b_cpu, X.data(), C_API_DTYPE_FLOAT64, n, p);
      auto pred_cuda = PredictCPU(b_cuda, X.data(), C_API_DTYPE_FLOAT64, n, p);

      EXPECT_LT(MaxAbsDiffFinite(pred_cpu, pred_cuda), 1e-4)
          << "num_distinct=" << num_distinct << " qm=" << qm;

      FLC_BoosterFree(b_cpu);
      FLC_BoosterFree(b_cuda);
      FLC_DatasetFree(ds_cpu);
      FLC_DatasetFree(ds_cuda);
    }
  }

  // Weighted bin-0 count rounding parity: reconstructed bin-0 Hessian must be rounded directly
  // (matching CPU serial_vector_leaf.hpp) rather than subtracting individually rounded counts from num_data.
  {
    const int32_t n = 100;
    const int32_t p = 2;
    const int32_t K = 2;
    const int32_t counts[4] = {70, 11, 9, 10};
    const double vals[4] = {-2.0, -1.0, 0.0, 1.0};
    const float wvals[4] = {58.0f / 64.0f, 50.0f / 64.0f, 64.0f / 64.0f, 55.0f / 64.0f};
    std::vector<double> X(static_cast<size_t>(n) * p);
    std::vector<float> Y(static_cast<size_t>(K) * n);
    std::vector<float> W(n);
    int32_t row = 0;
    for (int b = 0; b < 4; ++b) {
      for (int32_t c = 0; c < counts[b]; ++c, ++row) {
        X[static_cast<size_t>(row) * p + 0] = vals[b];
        X[static_cast<size_t>(row) * p + 1] = static_cast<double>(row % 2);
        W[row] = wvals[b];
        const float step = (vals[b] >= 0.0) ? 1.0f : 0.0f;
        Y[0 * static_cast<size_t>(n) + row] = 2.0f * step;
        Y[1 * static_cast<size_t>(n) + row] = -1.5f * step;
      }
    }
    const char* ds_params = "zero_as_missing=true min_data_in_bin=1 verbosity=-1";
    const char* p_cpu =
        "objective=multi_regression tree_mode=vector_leaf num_class=2 zero_as_missing=true "
        "min_data_in_bin=1 min_data_in_leaf=20 num_leaves=4 quant_mode=none verbosity=-1 "
        "num_threads=4 device_type=cpu";
    const char* p_cuda =
        "objective=multi_regression tree_mode=vector_leaf num_class=2 zero_as_missing=true "
        "min_data_in_bin=1 min_data_in_leaf=20 num_leaves=4 quant_mode=none verbosity=-1 "
        "num_threads=4 device_type=cuda cuda_plan=auto,nonquant_deterministic:on";

    DatasetHandle ds_cpu = MakeDatasetF64(X, n, p, Y, ds_params, &W);
    DatasetHandle ds_cuda = MakeDatasetF64(X, n, p, Y, ds_params, &W);
    ASSERT_NE(ds_cpu, nullptr);
    ASSERT_NE(ds_cuda, nullptr);
    BoosterHandle b_cpu = TrainBooster(ds_cpu, p_cpu, 1);
    BoosterHandle b_cuda = TrainBooster(ds_cuda, p_cuda, 1);
    ASSERT_NE(b_cpu, nullptr);
    ASSERT_NE(b_cuda, nullptr);

    auto pred_cpu = PredictCPU(b_cpu, X.data(), C_API_DTYPE_FLOAT64, n, p);
    auto pred_cuda = PredictCPU(b_cuda, X.data(), C_API_DTYPE_FLOAT64, n, p);
    EXPECT_LT(MaxAbsDiffFinite(pred_cpu, pred_cuda), 1e-6);

    FLC_BoosterFree(b_cpu);
    FLC_BoosterFree(b_cuda);
    FLC_DatasetFree(ds_cpu);
    FLC_DatasetFree(ds_cuda);
  }
}
#endif  // USE_CUDA

// Issue #1285: Composite with embedded FeaturePool must run FeaturePool BEFORE kZeroThreshold sanitization
// on both CPU and CUDA (matching plain Booster), for Predict and PredictContrib across additive & hybrid.
TEST(CudaBinaryVecCompositeFixes, CompositeFeaturePoolZeroThresholdOrdering) {
  const int32_t n = 1000;
  const int32_t p = 6;
  std::mt19937 rng(1285);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::normal_distribution<double> norm(0.0, 1.0);

  std::vector<double> X(static_cast<size_t>(n) * p);
  std::vector<double> X_zeroed(static_cast<size_t>(n) * p);
  std::vector<double> y_f64(n);
  std::vector<float> y_f32(n);
  const double non_zero_choices[3] = {1e-37, 1.0, -1.0};
  for (int32_t i = 0; i < n; ++i) {
    double nz_cnt = 0.0;
    for (int32_t j = 0; j < p - 1; ++j) {
      const double v = (u01(rng) < 0.5) ? 0.0 : non_zero_choices[rng() % 3];
      X[static_cast<size_t>(i) * p + j] = v;
      X_zeroed[static_cast<size_t>(i) * p + j] = (std::fabs(v) <= 1e-35) ? 0.0 : v;
      if (v != 0.0) nz_cnt += 1.0;
    }
    const double last = norm(rng);
    X[static_cast<size_t>(i) * p + (p - 1)] = last;
    X_zeroed[static_cast<size_t>(i) * p + (p - 1)] = last;
    // Target depends directly on nonzero fraction (which distinguishes 1e-37 from 0.0 inside FeaturePool!).
    y_f64[i] = 2.0 * (nz_cnt / static_cast<double>(p - 1)) + 0.05 * last;
    y_f32[i] = static_cast<float>(y_f64[i]);
  }

  std::vector<int32_t> num_cols = {0, 1, 2, 3, 4, 5};
  int32_t out_num_cols = 0;
  FeaturePoolHandle pool = nullptr;
  const int64_t cap = static_cast<int64_t>(n) * 64;
  std::vector<double> Z_buf(static_cast<size_t>(cap), 0.0);
  ASSERT_EQ(0, FLC_FeaturePoolFitTransformV4(
                   X.data(), C_API_DTYPE_FLOAT64, n, p, 1, num_cols.data(), p, nullptr, 0, y_f64.data(), 1,
                   nullptr, 16, 0, 10.0, 0.0, 0, 2, /*enable_row_stats=*/1, 0, /*svd_rank=*/0, 0, 42, 4,
                   C_API_DTYPE_FLOAT64, /*copy_orig=*/1, Z_buf.data(), cap, &out_num_cols, &pool))
      << FLC_GetLastError();
  ASSERT_GT(out_num_cols, p);
  std::vector<double> Z(static_cast<size_t>(n) * static_cast<size_t>(out_num_cols));
  std::copy_n(Z_buf.data(), Z.size(), Z.data());

  const char* train_params = "objective=regression verbosity=-1 device_type=cpu num_threads=4 num_leaves=7";
  DatasetHandle ds = MakeDatasetF64(Z, n, out_num_cols, y_f32, train_params);
  ASSERT_NE(ds, nullptr);
  BoosterHandle plain = TrainBooster(ds, train_params, 12);
  ASSERT_NE(plain, nullptr);
  ASSERT_EQ(0, FLC_BoosterSetFeaturePool(plain, pool)) << FLC_GetLastError();

  BoosterHandle comp_add = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreateCompositeAdditive(plain, plain, 0, 0.0, 0.0, 0.0, "", &comp_add))
      << FLC_GetLastError();

  BoosterHandle comp_hyb = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreateCompositeHybrid(
                   p, plain, plain, 0.5, 0, 0.0, 0.0, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0,
                   0.0, nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0.25,
                   nullptr, 0, 1.0, 0, 1, "regression", &comp_hyb))
      << FLC_GetLastError();

  auto plain_cpu = PredictCPU(plain, X.data(), C_API_DTYPE_FLOAT64, n, p, C_API_PREDICT_RAW_SCORE);
  auto plain_zeroed = PredictCPU(plain, X_zeroed.data(), C_API_DTYPE_FLOAT64, n, p, C_API_PREDICT_RAW_SCORE);
  // Prove the model actually splits on FeaturePool row stats that distinguish 1e-37 from 0.0.
  ASSERT_GT(MaxAbsDiffFinite(plain_cpu, plain_zeroed), 0.05)
      << "Fixture is not sensitive to 1e-37 vs 0.0 in FeaturePool row stats";

  auto add_cpu = PredictCPU(comp_add, X.data(), C_API_DTYPE_FLOAT64, n, p, C_API_PREDICT_RAW_SCORE);
  auto hyb_cpu = PredictCPU(comp_hyb, X.data(), C_API_DTYPE_FLOAT64, n, p, C_API_PREDICT_RAW_SCORE);

  // CPU composite must match the exact linear combination of plain Booster predictions.
  for (int32_t i = 0; i < n; ++i) {
    EXPECT_NEAR(add_cpu[i], 2.0 * plain_cpu[i], 1e-12);
    EXPECT_NEAR(hyb_cpu[i], 1.5 * plain_cpu[i] + 0.25, 1e-12);
  }

  // CPU pred_contrib row sums must match CPU raw_score predictions to 1e-12.
  auto add_contrib_cpu = PredictCPU(comp_add, X.data(), C_API_DTYPE_FLOAT64, n, p, C_API_PREDICT_CONTRIB);
  auto hyb_contrib_cpu = PredictCPU(comp_hyb, X.data(), C_API_DTYPE_FLOAT64, n, p, C_API_PREDICT_CONTRIB);
  const int32_t stride = p + 1;
  for (int32_t i = 0; i < n; ++i) {
    double s_add = 0.0, s_hyb = 0.0;
    for (int32_t j = 0; j < stride; ++j) {
      s_add += add_contrib_cpu[static_cast<size_t>(i) * stride + j];
      s_hyb += hyb_contrib_cpu[static_cast<size_t>(i) * stride + j];
    }
    EXPECT_NEAR(s_add, add_cpu[i], 1e-12);
    EXPECT_NEAR(s_hyb, hyb_cpu[i], 1e-12);
  }

#ifdef USE_CUDA
  if (HasCUDADevice()) {
    auto add_cuda = PredictCUDA(comp_add, X.data(), C_API_DTYPE_FLOAT64, n, p, C_API_PREDICT_RAW_SCORE);
    auto hyb_cuda = PredictCUDA(comp_hyb, X.data(), C_API_DTYPE_FLOAT64, n, p, C_API_PREDICT_RAW_SCORE);
    auto add_contrib_cuda = PredictCUDA(comp_add, X.data(), C_API_DTYPE_FLOAT64, n, p, C_API_PREDICT_CONTRIB);
    auto hyb_contrib_cuda = PredictCUDA(comp_hyb, X.data(), C_API_DTYPE_FLOAT64, n, p, C_API_PREDICT_CONTRIB);

    EXPECT_LT(MaxAbsDiffFinite(add_cpu, add_cuda), 1e-12);
    EXPECT_LT(MaxAbsDiffFinite(hyb_cpu, hyb_cuda), 1e-12);
    EXPECT_LT(MaxAbsDiffFinite(add_contrib_cpu, add_contrib_cuda), 1e-12);
    EXPECT_LT(MaxAbsDiffFinite(hyb_contrib_cpu, hyb_contrib_cuda), 1e-12);
  }
#endif

  FLC_BoosterFree(comp_hyb);
  FLC_BoosterFree(comp_add);
  FLC_BoosterFree(plain);
  FLC_DatasetFree(ds);
  FLC_FeaturePoolFree(pool);
}
