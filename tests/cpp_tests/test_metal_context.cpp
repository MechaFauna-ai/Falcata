/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#ifdef USE_METAL
#include "../../src/boosting/metal/metal_predictor.hpp"
#include "../../src/boosting/metal/metal_vector_predictor.hpp"
#include "../../src/metal/metal_context.hpp"
#include "../../src/ranger/ranger_internal.hpp"
#include "../../src/treelearner/metal/metal_tree_learner.hpp"
#endif

namespace {

struct ScopedBooster {
  BoosterHandle handle = nullptr;
  ~ScopedBooster() {
    if (handle != nullptr) {
      FLC_BoosterFree(handle);
    }
  }
};

void TrainSmallRegressionBooster(int32_t nrow,
                                 int32_t ncol,
                                 int n_rounds,
                                 const char* extra_params,
                                 ScopedBooster* out) {
  std::vector<float> X(static_cast<size_t>(nrow) * static_cast<size_t>(ncol));
  std::vector<float> y(static_cast<size_t>(nrow));
  for (int32_t i = 0; i < nrow; ++i) {
    for (int32_t j = 0; j < ncol; ++j) {
      const float val = static_cast<float>(std::sin(0.29 * i + 1.13 * j)) + 0.1f * static_cast<float>(j);
      X[static_cast<size_t>(i) * ncol + j] = val;
    }
    const size_t base = static_cast<size_t>(i) * ncol;
    y[static_cast<size_t>(i)] = 1.5f * X[base] - 0.75f * X[base + 1] + 0.25f * X[base + 2];
  }

  std::string ds_params = "verbose=-1 min_data_in_bin=1";
  if (extra_params != nullptr && extra_params[0] != '\0') {
    ds_params.push_back(' ');
    ds_params.append(extra_params);
  }
  DatasetHandle ds = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1,
                                     ds_params.c_str(), nullptr, &ds),
            0);
  ASSERT_EQ(FLC_DatasetSetField(ds, "label", y.data(), nrow, C_API_DTYPE_FLOAT32), 0);

  std::string params = "objective=regression num_leaves=15 learning_rate=0.1 verbose=-1 num_threads=2";
  if (extra_params != nullptr && extra_params[0] != '\0') {
    params.push_back(' ');
    params.append(extra_params);
  }

  BoosterHandle booster = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(ds, params.c_str(), &booster), 0);
  out->handle = booster;

  int is_finished = 0;
  for (int r = 0; r < n_rounds; ++r) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(booster, &is_finished), 0);
  }
  ASSERT_EQ(FLC_DatasetFree(ds), 0);
}

}  // namespace

TEST(MetalContext, HasMetalPredictorSucceeds) {
  int avail = -1;
  ASSERT_EQ(FLC_HasMetalPredictor(&avail), 0);
  EXPECT_TRUE(avail == 0 || avail == 1);
#ifdef USE_METAL
  // Distinguish "no usable Apple Silicon GPU (e.g. headless VM)" from
  // "GPU present but runtime shader/pipeline compilation failed".
  if (Falcata::metal::HasMetalDevice()) {
    EXPECT_EQ(avail, 1) << "Metal device '" << Falcata::metal::MetalDeviceName()
                        << "' is available, but Metal predictor pipelines failed to initialize";
  } else {
    EXPECT_EQ(avail, 0);
  }
#else
  EXPECT_EQ(avail, 0);
#endif

  int avail_again = -1;
  ASSERT_EQ(FLC_HasMetalPredictor(&avail_again), 0);
  EXPECT_EQ(avail_again, avail);
}

TEST(MetalContext, ChoosePredictDeviceAndValidation) {
  ScopedBooster booster;
  TrainSmallRegressionBooster(256, 4, 20, "", &booster);
  ASSERT_NE(booster.handle, nullptr);

  int avail = -1;
  ASSERT_EQ(FLC_HasMetalPredictor(&avail), 0);

  // Small shape must stay on CPU on every platform (below the Metal work threshold).
  int use_metal = -1;
  ASSERT_EQ(FLC_BoosterChoosePredictDeviceMetal(booster.handle, 16, 4, 4, C_API_PREDICT_NORMAL, 0, -1, &use_metal),
            0);
  EXPECT_EQ(use_metal, 0);

  // Unsupported prediction types (interactions) must stay on CPU even for large shapes.
  use_metal = -1;
  ASSERT_EQ(FLC_BoosterChoosePredictDeviceMetal(booster.handle, 50000, 4, 4, C_API_PREDICT_INTERACTIONS, 0, -1,
                                                &use_metal),
            0);
  EXPECT_EQ(use_metal, 0);

  // TreeSHAP contrib is natively supported on Metal for large shapes.
  use_metal = -1;
  ASSERT_EQ(FLC_BoosterChoosePredictDeviceMetal(booster.handle, 50000, 4, 4, C_API_PREDICT_CONTRIB, 0, -1, &use_metal),
            0);
  EXPECT_EQ(use_metal, avail);

  // Large shape chooses Metal iff a Metal GPU is actually available in this build and host.
  use_metal = -1;
  ASSERT_EQ(FLC_BoosterChoosePredictDeviceMetal(booster.handle, 50000, 4, 4, C_API_PREDICT_NORMAL, 0, -1, &use_metal),
            0);
  EXPECT_EQ(use_metal, avail);

  // Validation errors must return -1 cleanly without crashing.
  EXPECT_EQ(FLC_BoosterChoosePredictDeviceMetal(nullptr, 16, 4, 4, C_API_PREDICT_NORMAL, 0, -1, &use_metal), -1);
  EXPECT_EQ(FLC_BoosterChoosePredictDeviceMetal(booster.handle, -1, 4, 4, C_API_PREDICT_NORMAL, 0, -1, &use_metal), -1);
  EXPECT_EQ(FLC_BoosterChoosePredictDeviceMetal(booster.handle, 16, 4, 2, C_API_PREDICT_NORMAL, 0, -1, &use_metal), -1);
}

TEST(MetalContext, PredictForMatMetalEndToEnd) {
  // Exceed MetalPredictor's 4096 row*tree GPU dispatch threshold (512 * 15 = 7680)
  // so Metal kernels actually execute on GPU-attached hosts instead of falling back to CPU.
  constexpr int32_t kTrainRows = 256;
  constexpr int32_t kEvalRows = 512;
  constexpr int32_t kCols = 4;
  constexpr int kRounds = 15;

  ScopedBooster booster;
  TrainSmallRegressionBooster(kTrainRows, kCols, kRounds, "", &booster);
  ASSERT_NE(booster.handle, nullptr);

  int avail = -1;
  ASSERT_EQ(FLC_HasMetalPredictor(&avail), 0);

  std::vector<float> X_f32(static_cast<size_t>(kEvalRows) * kCols);
  std::vector<double> X_f64(static_cast<size_t>(kEvalRows) * kCols);
  for (int32_t i = 0; i < kEvalRows; ++i) {
    for (int32_t j = 0; j < kCols; ++j) {
      const double v = std::cos(0.41 * i - 0.73 * j) + 0.05 * static_cast<double>(j);
      X_f64[static_cast<size_t>(i) * kCols + j] = v;
      X_f32[static_cast<size_t>(i) * kCols + j] = static_cast<float>(v);
    }
  }

  std::vector<double> cpu_normal(kEvalRows, 0.0);
  int64_t cpu_normal_len = 0;
  ASSERT_EQ(FLC_BoosterPredictForMat(booster.handle, X_f32.data(), C_API_DTYPE_FLOAT32, kEvalRows, kCols, 1,
                                     C_API_PREDICT_NORMAL, 0, -1, "num_threads=2", &cpu_normal_len,
                                     cpu_normal.data()),
            0);
  ASSERT_EQ(cpu_normal_len, kEvalRows);

  std::vector<double> metal_normal(kEvalRows, 0.0);
  int64_t metal_normal_len = 0;

  if (avail == 1) {
    // End-to-end deterministic Metal prediction (FP32 normal).
    ASSERT_EQ(FLC_BoosterPredictForMatMetal(booster.handle, X_f32.data(), C_API_DTYPE_FLOAT32, kEvalRows, kCols, 1,
                                            C_API_PREDICT_NORMAL, 0, -1, "deterministic=true num_threads=2",
                                            &metal_normal_len, metal_normal.data()),
              0);
    ASSERT_EQ(metal_normal_len, cpu_normal_len);
    for (int32_t i = 0; i < kEvalRows; ++i) {
      EXPECT_NEAR(metal_normal[i], cpu_normal[i], 1e-5);
    }

    // Fast (non-deterministic) Metal prediction (FP32 normal).
    std::vector<double> metal_fast(kEvalRows, 0.0);
    int64_t metal_fast_len = 0;
    ASSERT_EQ(FLC_BoosterPredictForMatMetal(booster.handle, X_f32.data(), C_API_DTYPE_FLOAT32, kEvalRows, kCols, 1,
                                            C_API_PREDICT_NORMAL, 0, -1, "num_threads=2", &metal_fast_len,
                                            metal_fast.data()),
              0);
    ASSERT_EQ(metal_fast_len, cpu_normal_len);
    for (int32_t i = 0; i < kEvalRows; ++i) {
      EXPECT_NEAR(metal_fast[i], cpu_normal[i], 1e-4);
    }

    // End-to-end deterministic Metal prediction (FP64 raw score).
    std::vector<double> cpu_raw(kEvalRows, 0.0);
    int64_t cpu_raw_len = 0;
    ASSERT_EQ(FLC_BoosterPredictForMat(booster.handle, X_f64.data(), C_API_DTYPE_FLOAT64, kEvalRows, kCols, 1,
                                       C_API_PREDICT_RAW_SCORE, 0, -1, "num_threads=2", &cpu_raw_len,
                                       cpu_raw.data()),
              0);
    std::vector<double> metal_raw(kEvalRows, 0.0);
    int64_t metal_raw_len = 0;
    ASSERT_EQ(FLC_BoosterPredictForMatMetal(booster.handle, X_f64.data(), C_API_DTYPE_FLOAT64, kEvalRows, kCols, 1,
                                            C_API_PREDICT_RAW_SCORE, 0, -1, "deterministic=true num_threads=2",
                                            &metal_raw_len, metal_raw.data()),
              0);
    ASSERT_EQ(metal_raw_len, cpu_raw_len);
    for (int32_t i = 0; i < kEvalRows; ++i) {
      EXPECT_NEAR(metal_raw[i], cpu_raw[i], 1e-9);
    }

    // End-to-end Metal leaf index prediction.
    std::vector<double> cpu_leaf(static_cast<size_t>(kEvalRows) * kRounds, 0.0);
    int64_t cpu_leaf_len = 0;
    ASSERT_EQ(FLC_BoosterPredictForMat(booster.handle, X_f32.data(), C_API_DTYPE_FLOAT32, kEvalRows, kCols, 1,
                                       C_API_PREDICT_LEAF_INDEX, 0, -1, "num_threads=2", &cpu_leaf_len,
                                       cpu_leaf.data()),
              0);
    std::vector<double> metal_leaf(static_cast<size_t>(kEvalRows) * kRounds, 0.0);
    int64_t metal_leaf_len = 0;
    ASSERT_EQ(FLC_BoosterPredictForMatMetal(booster.handle, X_f32.data(), C_API_DTYPE_FLOAT32, kEvalRows, kCols, 1,
                                            C_API_PREDICT_LEAF_INDEX, 0, -1, "num_threads=2", &metal_leaf_len,
                                            metal_leaf.data()),
              0);
    ASSERT_EQ(metal_leaf_len, cpu_leaf_len);
    for (int64_t i = 0; i < cpu_leaf_len; ++i) {
      EXPECT_EQ(metal_leaf[static_cast<size_t>(i)], cpu_leaf[static_cast<size_t>(i)]);
    }

    // Native int32 Metal leaf index prediction.
    std::vector<int32_t> metal_leaf_i32(static_cast<size_t>(kEvalRows) * kRounds, -1);
    int64_t metal_leaf_i32_len = 0;
    ASSERT_EQ(FLC_BoosterPredictLeafForMatMetal(booster.handle, X_f32.data(), C_API_DTYPE_FLOAT32, kEvalRows, kCols, 1,
                                                0, -1, "num_threads=2", &metal_leaf_i32_len, metal_leaf_i32.data()),
              0);
    ASSERT_EQ(metal_leaf_i32_len, cpu_leaf_len);
    for (int64_t i = 0; i < cpu_leaf_len; ++i) {
      EXPECT_EQ(metal_leaf_i32[static_cast<size_t>(i)], static_cast<int32_t>(cpu_leaf[static_cast<size_t>(i)]));
    }

    // CSR and CSC Metal prediction parity vs CPU.
    std::vector<int64_t> indptr(static_cast<size_t>(kEvalRows) + 1, 0);
    std::vector<int32_t> indices;
    std::vector<float> csr_data;
    for (int32_t i = 0; i < kEvalRows; ++i) {
      for (int32_t j = 0; j < kCols; ++j) {
        if ((i + j) % 2 == 0) {
          indices.push_back(j);
          csr_data.push_back(X_f32[static_cast<size_t>(i) * kCols + j]);
        }
      }
      indptr[static_cast<size_t>(i) + 1] = static_cast<int64_t>(indices.size());
    }
    std::vector<double> cpu_csr(kEvalRows, 0.0);
    std::vector<double> metal_csr(kEvalRows, 0.0);
    int64_t cpu_csr_len = 0;
    int64_t metal_csr_len = 0;
    ASSERT_EQ(FLC_BoosterPredictForCSR(booster.handle, indptr.data(), C_API_DTYPE_INT64, indices.data(),
                                       csr_data.data(), C_API_DTYPE_FLOAT32, static_cast<int64_t>(indptr.size()),
                                       static_cast<int64_t>(csr_data.size()), kCols, C_API_PREDICT_NORMAL, 0, -1,
                                       "num_threads=2", &cpu_csr_len, cpu_csr.data()),
              0);
    ASSERT_EQ(FLC_BoosterPredictForCSRMetal(booster.handle, indptr.data(), C_API_DTYPE_INT64, indices.data(),
                                            csr_data.data(), C_API_DTYPE_FLOAT32, static_cast<int64_t>(indptr.size()),
                                            static_cast<int64_t>(csr_data.size()), kCols, C_API_PREDICT_NORMAL, 0, -1,
                                            "deterministic=true num_threads=2", &metal_csr_len, metal_csr.data()),
              0);
    ASSERT_EQ(metal_csr_len, cpu_csr_len);
    for (int32_t i = 0; i < kEvalRows; ++i) {
      EXPECT_DOUBLE_EQ(metal_csr[i], cpu_csr[i]);
    }

    std::vector<int64_t> col_ptr(static_cast<size_t>(kCols) + 1, 0);
    std::vector<int32_t> row_indices;
    std::vector<float> csc_data;
    for (int32_t j = 0; j < kCols; ++j) {
      for (int32_t i = 0; i < kEvalRows; ++i) {
        if ((i + j) % 2 == 0) {
          row_indices.push_back(i);
          csc_data.push_back(X_f32[static_cast<size_t>(i) * kCols + j]);
        }
      }
      col_ptr[static_cast<size_t>(j) + 1] = static_cast<int64_t>(row_indices.size());
    }
    std::vector<double> cpu_csc(kEvalRows, 0.0);
    std::vector<double> metal_csc(kEvalRows, 0.0);
    int64_t cpu_csc_len = 0;
    int64_t metal_csc_len = 0;
    ASSERT_EQ(FLC_BoosterPredictForCSC(booster.handle, col_ptr.data(), C_API_DTYPE_INT64, row_indices.data(),
                                       csc_data.data(), C_API_DTYPE_FLOAT32, static_cast<int64_t>(col_ptr.size()),
                                       static_cast<int64_t>(csc_data.size()), kEvalRows, C_API_PREDICT_NORMAL, 0, -1,
                                       "num_threads=2", &cpu_csc_len, cpu_csc.data()),
              0);
    ASSERT_EQ(FLC_BoosterPredictForCSCMetal(booster.handle, col_ptr.data(), C_API_DTYPE_INT64, row_indices.data(),
                                            csc_data.data(), C_API_DTYPE_FLOAT32, static_cast<int64_t>(col_ptr.size()),
                                            static_cast<int64_t>(csc_data.size()), kEvalRows, C_API_PREDICT_NORMAL, 0,
                                            -1, "deterministic=true num_threads=2", &metal_csc_len, metal_csc.data()),
              0);
    ASSERT_EQ(metal_csc_len, cpu_csc_len);
    for (int32_t i = 0; i < kEvalRows; ++i) {
      EXPECT_DOUBLE_EQ(metal_csc[i], cpu_csc[i]);
    }

    // INT8 dense input to a CompositeBoosting with linear secondary must not read past buffer.
    ScopedBooster lin_sec;
    TrainSmallRegressionBooster(kTrainRows, kCols, 5, "linear_tree=true", &lin_sec);
    ScopedBooster comp_bst;
    ASSERT_EQ(FLC_BoosterCreateCompositeAdditive(booster.handle, lin_sec.handle, 0, 0.0, 0.0, 0.0, "regression",
                                                 &comp_bst.handle),
              0);
    std::vector<int8_t> X_i8(static_cast<size_t>(kEvalRows) * kCols);
    for (size_t i = 0; i < X_i8.size(); ++i) {
      X_i8[i] = static_cast<int8_t>((i % 7) - 3);
    }
    std::vector<double> cpu_comp_i8(kEvalRows, 0.0);
    std::vector<double> met_comp_i8(kEvalRows, 0.0);
    int64_t cpu_comp_len = 0;
    int64_t met_comp_len = 0;
    ASSERT_EQ(FLC_BoosterPredictForMat(comp_bst.handle, X_i8.data(), C_API_DTYPE_INT8, kEvalRows, kCols, 1,
                                       C_API_PREDICT_NORMAL, 0, -1, "num_threads=2", &cpu_comp_len,
                                       cpu_comp_i8.data()),
              0);
    ASSERT_EQ(FLC_BoosterPredictForMatMetal(comp_bst.handle, X_i8.data(), C_API_DTYPE_INT8, kEvalRows, kCols, 1,
                                            C_API_PREDICT_NORMAL, 0, -1, "num_threads=2", &met_comp_len,
                                            met_comp_i8.data()),
              0);
    ASSERT_EQ(met_comp_len, cpu_comp_len);
    for (int32_t i = 0; i < kEvalRows; ++i) {
      EXPECT_DOUBLE_EQ(met_comp_i8[i], cpu_comp_i8[i]);
    }
  } else {
#ifdef USE_METAL
    // Metal build on a headless VM without an Apple Silicon GPU: falls back cleanly to CPU.
    ASSERT_EQ(FLC_BoosterPredictForMatMetal(booster.handle, X_f32.data(), C_API_DTYPE_FLOAT32, kEvalRows, kCols, 1,
                                            C_API_PREDICT_NORMAL, 0, -1, "num_threads=2", &metal_normal_len,
                                            metal_normal.data()),
              0);
    ASSERT_EQ(metal_normal_len, cpu_normal_len);
    for (int32_t i = 0; i < kEvalRows; ++i) {
      EXPECT_DOUBLE_EQ(metal_normal[i], cpu_normal[i]);
    }
#else
    // Non-Metal build: FLC_BoosterPredictForMatMetal reports an error cleanly without crashing.
    EXPECT_EQ(FLC_BoosterPredictForMatMetal(booster.handle, X_f32.data(), C_API_DTYPE_FLOAT32, kEvalRows, kCols, 1,
                                            C_API_PREDICT_NORMAL, 0, -1, "num_threads=2", &metal_normal_len,
                                            metal_normal.data()),
              -1);
#endif
  }
}

TEST(MetalContext, TrainMetalParityWhenDeviceAvailable) {
#ifndef USE_METAL
  GTEST_SKIP() << "Built without USE_METAL=ON";
#else
  if (!Falcata::metal::HasMetalDevice()) {
    GTEST_SKIP() << "No Apple Silicon Metal GPU attached to this host";
  }

  constexpr int32_t kRows = 256;
  constexpr int32_t kCols = 4;
  constexpr int kRounds = 10;

  ScopedBooster cpu_booster;
  ScopedBooster metal_booster;
  TrainSmallRegressionBooster(kRows, kCols, kRounds, "device_type=cpu deterministic=true", &cpu_booster);
  TrainSmallRegressionBooster(kRows, kCols, kRounds, "device_type=metal deterministic=true", &metal_booster);
  ASSERT_NE(cpu_booster.handle, nullptr);
  ASSERT_NE(metal_booster.handle, nullptr);

  std::vector<float> X(static_cast<size_t>(kRows) * kCols);
  for (int32_t i = 0; i < kRows; ++i) {
    for (int32_t j = 0; j < kCols; ++j) {
      X[static_cast<size_t>(i) * kCols + j] =
          static_cast<float>(std::sin(0.29 * i + 1.13 * j)) + 0.1f * static_cast<float>(j);
    }
  }

  std::vector<double> cpu_pred(kRows, 0.0);
  std::vector<double> metal_pred(kRows, 0.0);
  int64_t cpu_len = 0;
  int64_t metal_len = 0;
  ASSERT_EQ(FLC_BoosterPredictForMat(cpu_booster.handle, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                     C_API_PREDICT_NORMAL, 0, -1, "num_threads=2", &cpu_len, cpu_pred.data()),
            0);
  ASSERT_EQ(FLC_BoosterPredictForMat(metal_booster.handle, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                     C_API_PREDICT_NORMAL, 0, -1, "num_threads=2", &metal_len, metal_pred.data()),
            0);
  ASSERT_EQ(metal_len, cpu_len);
  for (int32_t i = 0; i < kRows; ++i) {
    EXPECT_NEAR(metal_pred[i], cpu_pred[i], 1e-4);
  }
#endif
}

TEST(MetalContext, TelemetryAndFastMathLibraryCompile) {
#ifndef USE_METAL
  GTEST_SKIP() << "Built without USE_METAL=ON";
#else
  auto& ctx = Falcata::metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    GTEST_SKIP() << "No Apple Silicon Metal GPU attached to this host";
  }
  EXPECT_GT(ctx.RecommendedMaxWorkingSetSize(), 0u);
  EXPECT_GT(ctx.MaxBufferLength(), 0u);
  // CurrentAllocatedSize() must be callable without crashing.
  (void)ctx.CurrentAllocatedSize();

  static const char* kTinyTestMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void tiny_add_one(device float* data [[buffer(0)]],
                         uint tid [[thread_position_in_grid]]) {
  data[tid] = data[tid] + 1.0f;
}
)MSL";
  void* pso_safe = ctx.GetOrCreatePipeline("test_tiny_math_modes", kTinyTestMSL, "tiny_add_one",
                                           Falcata::metal::MetalMathMode::kSafe);
  void* pso_fast = ctx.GetOrCreatePipeline("test_tiny_math_modes", kTinyTestMSL, "tiny_add_one",
                                           Falcata::metal::MetalMathMode::kFast);
  EXPECT_NE(pso_safe, nullptr);
  EXPECT_NE(pso_fast, nullptr);
  // Cached repeat lookup must return the exact same pipeline handle.
  EXPECT_EQ(ctx.GetOrCreatePipeline("test_tiny_math_modes", kTinyTestMSL, "tiny_add_one",
                                    Falcata::metal::MetalMathMode::kFast),
            pso_fast);
  ctx.FlushBinaryArchives();
#endif
}

TEST(MetalContext, AllLazyKernelNamesCompile) {
#ifndef USE_METAL
  GTEST_SKIP() << "Built without USE_METAL=ON";
#else
  if (!Falcata::metal::HasMetalDevice()) {
    GTEST_SKIP() << "No Apple Silicon Metal GPU attached to this host";
  }
  EXPECT_TRUE(Falcata::MetalPredictor::ValidateAllPipelines());
  EXPECT_TRUE(Falcata::MetalVectorPredictor::ValidateAllPipelines());
  EXPECT_TRUE(Falcata::MetalTreeLearner::ValidateAllPipelines());
#endif
}

TEST(MetalGeurts, SoftFP64ExactParity) {
#ifndef USE_METAL
  GTEST_SKIP() << "Built without USE_METAL=ON";
#else
  if (!Falcata::metal::HasMetalDevice()) {
    GTEST_SKIP() << "No Apple Silicon Metal GPU attached to this host";
  }
  const std::vector<double> special = {
      0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1e-9, 1e-26, 1e-308, -1e-308,
      std::numeric_limits<double>::denorm_min(), -std::numeric_limits<double>::denorm_min(),
      std::numeric_limits<double>::min(), std::numeric_limits<double>::max(),
      -std::numeric_limits<double>::max(), std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN(),
      1.0 + 1e-16, 1.0 + 2.220446049250313e-16, 1e15 + 0.5, 9007199254740992.0,
      9007199254740993.0, 1e-15, -1e-15, 3.141592653589793, 2.718281828459045};
  std::vector<double> a, b;
  std::vector<float> f;
  std::vector<int64_t> iv;
  for (double x : special) {
    for (double y : special) {
      a.push_back(x);
      b.push_back(y);
      f.push_back(static_cast<float>(x));
      iv.push_back(0);
    }
  }
  // Edge float32 values including subnormals and edge int64 values including INT64_MIN/MAX & rounding ties
  const std::vector<float> special_f = {
      0.0f, -0.0f, 1.0f, -1.0f, std::numeric_limits<float>::denorm_min(),
      -std::numeric_limits<float>::denorm_min(), std::numeric_limits<float>::min(),
      std::numeric_limits<float>::max(), std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()};
  const std::vector<int64_t> special_i = {
      0, 1, -1, 42, -42, (1LL << 53) - 1, (1LL << 53), (1LL << 53) + 1, (1LL << 53) + 2, (1LL << 53) + 3,
      -(1LL << 53) - 1, -(1LL << 53) - 3, (1LL << 61) + 12345, -(1LL << 61) - 12345,
      std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::min()};
  for (size_t i = 0; i < std::max(special_f.size(), special_i.size()); ++i) {
    a.push_back(1.0);
    b.push_back(2.0);
    f.push_back(special_f[i % special_f.size()]);
    iv.push_back(special_i[i % special_i.size()]);
  }
  // 50,000 pseudorandom pairs spanning exponents [-300, 300] and near-cancellations
  uint64_t st = 0x123456789ABCDEF0ULL;
  auto next_u64 = [&]() {
    st += 0x9E3779B97F4A7C15ULL;
    uint64_t z = st;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  };
  for (int i = 0; i < 50000; ++i) {
    uint64_t ua = next_u64();
    uint64_t ub = next_u64();
    // Avoid NaN payloads dominating; include near-equal exponents half the time to stress subtraction borrow!
    if (i % 2 == 0) {
      int exp_a = 900 + static_cast<int>(next_u64() % 250);
      int exp_b = exp_a - static_cast<int>(next_u64() % 12);
      ua = (ua & 0x800FFFFFFFFFFFFFULL) | (static_cast<uint64_t>(exp_a) << 52);
      ub = (ub & 0x800FFFFFFFFFFFFFULL) | (static_cast<uint64_t>(exp_b) << 52);
    }
    double da = 0.0, db = 0.0;
    std::memcpy(&da, &ua, sizeof(da));
    std::memcpy(&db, &ub, sizeof(db));
    a.push_back(da);
    b.push_back(db);
    uint32_t uf = static_cast<uint32_t>(next_u64());
    float fv = 0.0f;
    std::memcpy(&fv, &uf, sizeof(fv));
    f.push_back(fv);
    iv.push_back(static_cast<int64_t>(next_u64()));
  }
  size_t bad_idx = 0;
  int bad_op = -1;
  EXPECT_TRUE(Falcata::ranger_detail::MetalGeurtsVerifySoftFP64(a, b, f, iv, &bad_idx, &bad_op))
      << "Mismatch at idx=" << bad_idx << " op=" << bad_op
      << " a=" << a[bad_idx] << " b=" << b[bad_idx];
#endif
}
