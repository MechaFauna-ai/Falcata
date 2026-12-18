/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/bin.h>
#include <Falcata/boosting.h>
#include <Falcata/c_api.h>
#include <gtest/gtest.h>

#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

struct BoosterGuard {
  BoosterHandle handle = nullptr;
  ~BoosterGuard() {
    if (handle != nullptr) {
      FLC_BoosterFree(handle);
    }
  }
};

struct DatasetGuard {
  DatasetHandle handle = nullptr;
  ~DatasetGuard() {
    if (handle != nullptr) {
      FLC_DatasetFree(handle);
    }
  }
};

struct FastConfigGuard {
  FastConfigHandle handle = nullptr;
  ~FastConfigGuard() {
    if (handle != nullptr) {
      FLC_FastConfigFree(handle);
    }
  }
};

struct ObliquePoolData {
  int32_t num_raw = 0;
  int32_t num_proj = 0;
  std::vector<double> center;
  std::vector<double> scale;
  std::vector<int64_t> offsets;
  std::vector<int32_t> cols;
  std::vector<double> weights;
  std::vector<float> center_f32;
  std::vector<float> scale_f32;
  std::vector<float> weights_f32;
};

ObliquePoolData FitObliquePoolHost(const std::vector<float>& X_tr, int64_t nrow, int32_t ncol, int32_t num_proj) {
  ObliquePoolData p;
  p.num_raw = ncol;
  p.num_proj = num_proj;
  p.center.resize(static_cast<size_t>(ncol));
  p.scale.resize(static_cast<size_t>(ncol));
  p.offsets.resize(static_cast<size_t>(num_proj) + 1);
  int32_t* raw_cols = nullptr;
  double* raw_weights = nullptr;
  int64_t total_terms = 0;
  EXPECT_EQ(FLC_ObliquePoolFit(X_tr.data(), C_API_DTYPE_FLOAT32, nrow, ncol, ncol, 1,
                               0, -1, nullptr, num_proj, 3.0, 42ULL, 100000, 0,
                               p.center.data(), p.scale.data(), p.offsets.data(),
                               &raw_cols, &raw_weights, &total_terms),
            0)
      << FLC_GetLastError();
  p.cols.assign(raw_cols, raw_cols + total_terms);
  p.weights.assign(raw_weights, raw_weights + total_terms);
  EXPECT_EQ(FLC_ObliquePoolFitFree(raw_cols, raw_weights), 0);
  p.center_f32.resize(p.center.size());
  p.scale_f32.resize(p.scale.size());
  p.weights_f32.resize(p.weights.size());
  for (size_t i = 0; i < p.center.size(); ++i) {
    p.center_f32[i] = static_cast<float>(p.center[i]);
    p.scale_f32[i] = static_cast<float>(p.scale[i]);
  }
  for (size_t i = 0; i < p.weights.size(); ++i) {
    p.weights_f32[i] = static_cast<float>(p.weights[i]);
  }
  return p;
}

void TrainBinaryBooster(const std::vector<float>& X_aug, const std::vector<float>& y,
                        int32_t nrow, int32_t ncol, int num_iters, BoosterGuard* out_booster) {
  DatasetGuard ds;
  ASSERT_EQ(FLC_DatasetCreateFromMat(X_aug.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1,
                                     "verbose=-1", nullptr, &ds.handle),
            0)
      << FLC_GetLastError();
  ASSERT_EQ(FLC_DatasetSetField(ds.handle, "label", y.data(), nrow, C_API_DTYPE_FLOAT32), 0)
      << FLC_GetLastError();
  ASSERT_EQ(FLC_BoosterCreate(ds.handle, "objective=binary num_leaves=15 learning_rate=0.1 verbose=-1",
                              &out_booster->handle),
            0)
      << FLC_GetLastError();
  for (int it = 0; it < num_iters; ++it) {
    int finished = 0;
    ASSERT_EQ(FLC_BoosterUpdateOneIter(out_booster->handle, &finished), 0) << FLC_GetLastError();
  }
}

std::string SaveBoosterToString(BoosterHandle handle) {
  int64_t out_len = 0;
  char* owned = nullptr;
  EXPECT_EQ(FLC_BoosterSaveModelToStringOwned(handle, 0, 0, C_API_FEATURE_IMPORTANCE_SPLIT, &out_len, &owned), 0)
      << FLC_GetLastError();
  std::string s(owned, static_cast<size_t>(out_len - 1));
  FLC_FreeOwnedBuffer(owned);
  return s;
}

}  // namespace

TEST(EmbeddedObliqueBooster, CPUDenseFastColumnarSerializationAndMergeParity) {
  const int32_t n_tr = 256;
  const int32_t n_te = 48;
  const int32_t p_raw = 8;
  const int32_t k_proj = 10;
  const int32_t p_aug = p_raw + k_proj;

  std::mt19937 rng(777);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> X_tr(static_cast<size_t>(n_tr) * p_raw);
  std::vector<float> y_tr(static_cast<size_t>(n_tr));
  for (int32_t r = 0; r < n_tr; ++r) {
    for (int32_t c = 0; c < p_raw; ++c) {
      X_tr[static_cast<size_t>(r) * p_raw + c] = dist(rng);
    }
    const float score = X_tr[static_cast<size_t>(r) * p_raw + 0] - 0.7f * X_tr[static_cast<size_t>(r) * p_raw + 1] +
                        0.4f * X_tr[static_cast<size_t>(r) * p_raw + 2];
    y_tr[static_cast<size_t>(r)] = score > 0.0f ? 1.0f : 0.0f;
  }
  X_tr[3 * p_raw + 1] = std::numeric_limits<float>::quiet_NaN();

  std::vector<float> X_te(static_cast<size_t>(n_te) * p_raw);
  for (float& v : X_te) {
    v = dist(rng);
  }
  X_te[0 * p_raw + 2] = std::numeric_limits<float>::quiet_NaN();
  X_te[5 * p_raw + 4] = 1e-40f;

  ObliquePoolData pool = FitObliquePoolHost(X_tr, n_tr, p_raw, k_proj);
  std::vector<float> X_tr_aug(static_cast<size_t>(n_tr) * p_aug);
  std::vector<float> X_te_aug(static_cast<size_t>(n_te) * p_aug);
  ASSERT_EQ(FLC_ObliqueTransform(X_tr.data(), C_API_DTYPE_FLOAT32, n_tr, p_raw, p_raw, 1, k_proj,
                                 pool.offsets.data(), pool.cols.data(), pool.weights_f32.data(),
                                 pool.center_f32.data(), pool.scale_f32.data(), 1, C_API_DTYPE_FLOAT32,
                                 X_tr_aug.data(), 0),
            0);
  ASSERT_EQ(FLC_ObliqueTransform(X_te.data(), C_API_DTYPE_FLOAT32, n_te, p_raw, p_raw, 1, k_proj,
                                 pool.offsets.data(), pool.cols.data(), pool.weights_f32.data(),
                                 pool.center_f32.data(), pool.scale_f32.data(), 1, C_API_DTYPE_FLOAT32,
                                 X_te_aug.data(), 0),
            0);

  BoosterGuard ref_bst;
  TrainBinaryBooster(X_tr_aug, y_tr, n_tr, p_aug, 12, &ref_bst);

  int has_pool = -1;
  int32_t out_raw = -1, out_proj = -1;
  ASSERT_EQ(FLC_BoosterHasObliquePool(ref_bst.handle, &has_pool, &out_raw, &out_proj), 0);
  EXPECT_EQ(has_pool, 0);
  EXPECT_EQ(out_raw, 0);
  EXPECT_EQ(out_proj, 0);

  std::vector<double> expected(static_cast<size_t>(n_te));
  int64_t out_len = 0;
  ASSERT_EQ(FLC_BoosterPredictForMat(ref_bst.handle, X_te_aug.data(), C_API_DTYPE_FLOAT32, n_te, p_aug, 1,
                                     C_API_PREDICT_NORMAL, 0, 0, "", &out_len, expected.data()),
            0);
  ASSERT_EQ(out_len, n_te);

  // Clone via string and attach oblique pool natively.
  const std::string ref_str = SaveBoosterToString(ref_bst.handle);
  BoosterGuard emb_bst;
  int num_iters = 0;
  ASSERT_EQ(FLC_BoosterLoadModelFromString(ref_str.c_str(), &num_iters, &emb_bst.handle), 0);
  ASSERT_EQ(FLC_BoosterSetObliquePool(emb_bst.handle, p_raw, k_proj, pool.offsets.data(), pool.cols.data(),
                                      pool.weights.data(), pool.center.data(), pool.scale.data()),
            0)
      << FLC_GetLastError();

  ASSERT_EQ(FLC_BoosterHasObliquePool(emb_bst.handle, &has_pool, &out_raw, &out_proj), 0);
  EXPECT_EQ(has_pool, 1);
  EXPECT_EQ(out_raw, p_raw);
  EXPECT_EQ(out_proj, k_proj);

  // 1) Dense batch Mat predict (raw X_te!)
  std::vector<double> actual(static_cast<size_t>(n_te));
  ASSERT_EQ(FLC_BoosterPredictForMat(emb_bst.handle, X_te.data(), C_API_DTYPE_FLOAT32, n_te, p_raw, 1,
                                     C_API_PREDICT_NORMAL, 0, 0, "", &out_len, actual.data()),
            0)
      << FLC_GetLastError();
  ASSERT_EQ(out_len, n_te);
  for (int32_t r = 0; r < n_te; ++r) {
    EXPECT_DOUBLE_EQ(actual[static_cast<size_t>(r)], expected[static_cast<size_t>(r)]) << "row " << r;
  }

  // 2) Single-row FastConfig predict (zero-alloc hot path!)
  FastConfigGuard fc;
  ASSERT_EQ(FLC_BoosterPredictForMatSingleRowFastInit(emb_bst.handle, C_API_PREDICT_NORMAL, 0, 0,
                                                     C_API_DTYPE_FLOAT32, p_raw, "", &fc.handle),
            0)
      << FLC_GetLastError();
  for (int32_t r = 0; r < 8; ++r) {
    double pred_single = 0.0;
    ASSERT_EQ(FLC_BoosterPredictForMatSingleRowFast(fc.handle, X_te.data() + static_cast<size_t>(r) * p_raw,
                                                    &out_len, &pred_single),
              0)
        << FLC_GetLastError();
    EXPECT_EQ(out_len, 1);
    EXPECT_DOUBLE_EQ(pred_single, expected[static_cast<size_t>(r)]);
  }

  // 3) ColumnArrays predict (raw column pointers!)
  std::vector<std::vector<float>> cols_buf(static_cast<size_t>(p_raw), std::vector<float>(static_cast<size_t>(n_te)));
  std::vector<const void*> col_ptrs(static_cast<size_t>(p_raw));
  std::vector<const uint8_t*> na_masks(static_cast<size_t>(p_raw), nullptr);
  std::vector<int> col_dtypes(static_cast<size_t>(p_raw), C_API_DTYPE_FLOAT32);
  std::vector<int64_t> col_strides(static_cast<size_t>(p_raw), static_cast<int64_t>(sizeof(float)));
  std::vector<int> col_flags(static_cast<size_t>(p_raw), 0);
  for (int32_t c = 0; c < p_raw; ++c) {
    for (int32_t r = 0; r < n_te; ++r) {
      cols_buf[static_cast<size_t>(c)][static_cast<size_t>(r)] = X_te[static_cast<size_t>(r) * p_raw + c];
    }
    col_ptrs[static_cast<size_t>(c)] = cols_buf[static_cast<size_t>(c)].data();
  }
  std::vector<double> col_preds(static_cast<size_t>(n_te));
  ASSERT_EQ(FLC_BoosterPredictForColumnArrays(emb_bst.handle, n_te, p_raw, col_ptrs.data(), na_masks.data(),
                                              col_dtypes.data(), col_strides.data(), col_flags.data(),
                                              C_API_PREDICT_NORMAL, 0, 0, "", &out_len, col_preds.data()),
            0)
      << FLC_GetLastError();
  for (int32_t r = 0; r < n_te; ++r) {
    EXPECT_DOUBLE_EQ(col_preds[static_cast<size_t>(r)], expected[static_cast<size_t>(r)]);
  }

  // 4) Text serialization round-trip
  const std::string emb_str = SaveBoosterToString(emb_bst.handle);
  EXPECT_NE(emb_str.find("oblique_pool:"), std::string::npos);
  BoosterGuard reloaded;
  ASSERT_EQ(FLC_BoosterLoadModelFromString(emb_str.c_str(), &num_iters, &reloaded.handle), 0) << FLC_GetLastError();
  ASSERT_EQ(FLC_BoosterHasObliquePool(reloaded.handle, &has_pool, &out_raw, &out_proj), 0);
  EXPECT_EQ(has_pool, 1);
  EXPECT_EQ(out_raw, p_raw);
  EXPECT_EQ(out_proj, k_proj);
  std::vector<double> reloaded_preds(static_cast<size_t>(n_te));
  ASSERT_EQ(FLC_BoosterPredictForMat(reloaded.handle, X_te.data(), C_API_DTYPE_FLOAT32, n_te, p_raw, 1,
                                     C_API_PREDICT_NORMAL, 0, 0, "", &out_len, reloaded_preds.data()),
            0);
  for (int32_t r = 0; r < n_te; ++r) {
    EXPECT_DOUBLE_EQ(reloaded_preds[static_cast<size_t>(r)], expected[static_cast<size_t>(r)]);
  }

  // 5) Compatible weighted merge preserves embedded pool; incompatible merge fails
  BoosterHandle members[2] = {emb_bst.handle, reloaded.handle};
  double w[2] = {0.5, 0.5};
  BoosterGuard merged;
  ASSERT_EQ(FLC_EnsembleMergeBoostersWithIntercept(members, 2, w, nullptr, 0, 0.0, &merged.handle), 0)
      << FLC_GetLastError();
  ASSERT_EQ(FLC_BoosterHasObliquePool(merged.handle, &has_pool, &out_raw, &out_proj), 0);
  EXPECT_EQ(has_pool, 1);
  std::vector<double> merged_preds(static_cast<size_t>(n_te));
  ASSERT_EQ(FLC_BoosterPredictForMat(merged.handle, X_te.data(), C_API_DTYPE_FLOAT32, n_te, p_raw, 1,
                                     C_API_PREDICT_NORMAL, 0, 0, "", &out_len, merged_preds.data()),
            0);
  for (int32_t r = 0; r < n_te; ++r) {
    EXPECT_NEAR(merged_preds[static_cast<size_t>(r)], expected[static_cast<size_t>(r)], 1e-12);
  }

  BoosterHandle mismatch[2] = {emb_bst.handle, ref_bst.handle};
  BoosterHandle bad_merged = nullptr;
  EXPECT_NE(FLC_EnsembleMergeBoostersWithIntercept(mismatch, 2, w, nullptr, 0, 0.0, &bad_merged), 0);
  EXPECT_EQ(bad_merged, nullptr);

#ifdef USE_CUDA
  int cuda_usable = 0;
  FLC_HasCUDAPredictor(&cuda_usable);
  if (cuda_usable) {
    // 6) CUDA host fused predict (deterministic bit-identical to CPU!)
    std::vector<double> cuda_preds(static_cast<size_t>(n_te));
    ASSERT_EQ(FLC_BoosterPredictForMatCUDA(emb_bst.handle, X_te.data(), C_API_DTYPE_FLOAT32, n_te, p_raw, p_raw, 1,
                                           0, nullptr, C_API_PREDICT_NORMAL, 0, 0, "", 1,
                                           &out_len, cuda_preds.data(), nullptr),
              0)
        << FLC_GetLastError();
    ASSERT_EQ(out_len, n_te);
    for (int32_t r = 0; r < n_te; ++r) {
      EXPECT_DOUBLE_EQ(cuda_preds[static_cast<size_t>(r)], expected[static_cast<size_t>(r)]) << "CUDA host row " << r;
    }

    // 7) CUDA on-device fused predict (zero H2D input transfer!)
    float* d_in = nullptr;
    double* d_out = nullptr;
    ASSERT_EQ(cudaMalloc(&d_in, X_te.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_out, static_cast<size_t>(n_te) * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_in, X_te.data(), X_te.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(FLC_BoosterPredictForMatCUDA(emb_bst.handle, d_in, C_API_DTYPE_FLOAT32, n_te, p_raw, p_raw, 1,
                                           1, nullptr, C_API_PREDICT_NORMAL, 0, 0, "", 1,
                                           &out_len, d_out, nullptr),
              0)
        << FLC_GetLastError();
    std::vector<double> cuda_dev_preds(static_cast<size_t>(n_te));
    ASSERT_EQ(cudaMemcpy(cuda_dev_preds.data(), d_out, static_cast<size_t>(n_te) * sizeof(double),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    cudaFree(d_in);
    cudaFree(d_out);
    for (int32_t r = 0; r < n_te; ++r) {
      EXPECT_DOUBLE_EQ(cuda_dev_preds[static_cast<size_t>(r)], expected[static_cast<size_t>(r)])
          << "CUDA device row " << r;
    }

    // 8) Batched FLC_BoostersPredictForMatCUDA with embedded oblique booster
    BoosterHandle b_handles[2] = {emb_bst.handle, reloaded.handle};
    const void* b_data[2] = {X_te.data(), X_te.data()};
    int32_t b_nrow[2] = {n_te, n_te};
    int32_t b_ncol[2] = {p_raw, p_raw};
    int32_t b_rs[2] = {p_raw, p_raw};
    int32_t b_cs[2] = {1, 1};
    int b_start[2] = {0, 0};
    int b_num[2] = {0, 0};
    std::vector<double> b_out0(static_cast<size_t>(n_te)), b_out1(static_cast<size_t>(n_te));
    void* b_outs[2] = {b_out0.data(), b_out1.data()};
    int64_t b_lens[2] = {0, 0};
    ASSERT_EQ(FLC_BoostersPredictForMatCUDA(2, b_handles, b_data, C_API_DTYPE_FLOAT32, b_nrow, b_ncol, b_rs, b_cs,
                                            0, nullptr, C_API_PREDICT_NORMAL, b_start, b_num, "", 0,
                                            b_outs, b_lens),
              0)
        << FLC_GetLastError();
    for (int32_t r = 0; r < n_te; ++r) {
      EXPECT_NEAR(b_out0[static_cast<size_t>(r)], expected[static_cast<size_t>(r)], 1e-12);
      EXPECT_NEAR(b_out1[static_cast<size_t>(r)], expected[static_cast<size_t>(r)], 1e-12);
    }

    // 9) Pool replacement & clear-then-set invalidation on CUDA device cache
    std::vector<double> alt_weights = pool.weights;
    for (double& vw : alt_weights) {
      vw = -vw * 1.5;
    }
    ASSERT_EQ(FLC_BoosterSetObliquePool(emb_bst.handle, p_raw, k_proj, pool.offsets.data(), pool.cols.data(),
                                        alt_weights.data(), pool.center.data(), pool.scale.data()),
              0)
        << FLC_GetLastError();
    std::vector<double> cpu_alt(static_cast<size_t>(n_te)), cuda_alt(static_cast<size_t>(n_te));
    ASSERT_EQ(FLC_BoosterPredictForMat(emb_bst.handle, X_te.data(), C_API_DTYPE_FLOAT32, n_te, p_raw, 1,
                                       C_API_PREDICT_NORMAL, 0, 0, "", &out_len, cpu_alt.data()),
              0);
    ASSERT_EQ(FLC_BoosterPredictForMatCUDA(emb_bst.handle, X_te.data(), C_API_DTYPE_FLOAT32, n_te, p_raw, p_raw, 1,
                                           0, nullptr, C_API_PREDICT_NORMAL, 0, 0, "", 1,
                                           &out_len, cuda_alt.data(), nullptr),
              0)
        << FLC_GetLastError();
    for (int32_t r = 0; r < n_te; ++r) {
      EXPECT_DOUBLE_EQ(cuda_alt[static_cast<size_t>(r)], cpu_alt[static_cast<size_t>(r)]) << "CUDA replaced pool row " << r;
    }
    ASSERT_EQ(FLC_BoosterClearObliquePool(emb_bst.handle), 0);
    ASSERT_EQ(FLC_BoosterSetObliquePool(emb_bst.handle, p_raw, k_proj, pool.offsets.data(), pool.cols.data(),
                                        pool.weights.data(), pool.center.data(), pool.scale.data()),
              0);
    ASSERT_EQ(FLC_BoosterPredictForMatCUDA(emb_bst.handle, X_te.data(), C_API_DTYPE_FLOAT32, n_te, p_raw, p_raw, 1,
                                           0, nullptr, C_API_PREDICT_NORMAL, 0, 0, "", 1,
                                           &out_len, cuda_preds.data(), nullptr),
              0);
    for (int32_t r = 0; r < n_te; ++r) {
      EXPECT_DOUBLE_EQ(cuda_preds[static_cast<size_t>(r)], expected[static_cast<size_t>(r)]) << "CUDA re-set pool row " << r;
    }
  }
#endif  // USE_CUDA

  // 10) Clone preserves embedded oblique pool
  BoosterGuard cloned;
  ASSERT_EQ(FLC_BoosterClone(reloaded.handle, 0, -1, &cloned.handle), 0) << FLC_GetLastError();
  int cloned_has = 0, cloned_raw = 0, cloned_proj = 0;
  ASSERT_EQ(FLC_BoosterHasObliquePool(cloned.handle, &cloned_has, &cloned_raw, &cloned_proj), 0);
  EXPECT_EQ(cloned_has, 1);
  EXPECT_EQ(cloned_raw, p_raw);
  EXPECT_EQ(cloned_proj, k_proj);
  std::vector<double> cloned_preds(static_cast<size_t>(n_te));
  ASSERT_EQ(FLC_BoosterPredictForMat(cloned.handle, X_te.data(), C_API_DTYPE_FLOAT32, n_te, p_raw, 1,
                                     C_API_PREDICT_NORMAL, 0, 0, "", &out_len, cloned_preds.data()),
            0);
  for (int32_t r = 0; r < n_te; ++r) {
    EXPECT_DOUBLE_EQ(cloned_preds[static_cast<size_t>(r)], expected[static_cast<size_t>(r)]);
  }

  // 11) If-else export refuses embedded oblique pool
  {
    std::unique_ptr<Falcata::Boosting> raw_boost(Falcata::Boosting::CreateBoosting("gbdt", nullptr, "cpu", 0));
    ASSERT_TRUE(raw_boost->LoadModelFromString(emb_str.c_str(), emb_str.size()));
    EXPECT_THROW(raw_boost->ModelToIfElse(-1), std::exception);
  }
}

TEST(EmbeddedObliqueBooster, MalformedSerializationAndSetValidationErrors) {
  const int32_t n_tr = 120;
  const int32_t p_raw = 4;
  const int32_t k_proj = 3;
  const int32_t p_aug = p_raw + k_proj;
  std::mt19937 rng(91);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> X(static_cast<size_t>(n_tr) * static_cast<size_t>(p_aug));
  std::vector<float> y(static_cast<size_t>(n_tr));
  for (int32_t r = 0; r < n_tr; ++r) {
    for (int32_t c = 0; c < p_aug; ++c) {
      X[static_cast<size_t>(r) * static_cast<size_t>(p_aug) + static_cast<size_t>(c)] = dist(rng);
    }
    y[static_cast<size_t>(r)] = X[static_cast<size_t>(r) * static_cast<size_t>(p_aug)];
  }
  DatasetHandle ds = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT32, n_tr, p_aug, 1,
                                     "verbose=-1 min_data_in_leaf=5", nullptr, &ds),
            0);
  ASSERT_EQ(FLC_DatasetSetField(ds, "label", y.data(), n_tr, C_API_DTYPE_FLOAT32), 0);
  BoosterGuard bst;
  ASSERT_EQ(FLC_BoosterCreate(ds, "objective=regression device_type=cpu num_leaves=7 verbose=-1", &bst.handle), 0);
  int finished = 0;
  for (int it = 0; it < 4; ++it) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(bst.handle, &finished), 0);
  }
  FLC_DatasetFree(ds);

  // Bad offsets rejected before reading proj_cols/proj_weights
  std::vector<double> center(static_cast<size_t>(p_raw), 0.0);
  std::vector<double> scale(static_cast<size_t>(p_raw), 1.0);
  int64_t bad_nonzero_start[4] = {1, 2, 3, 4};
  EXPECT_NE(FLC_BoosterSetObliquePool(bst.handle, p_raw, k_proj, bad_nonzero_start, nullptr, nullptr,
                                      center.data(), scale.data()),
            0);
  int64_t bad_decreasing[4] = {0, 3, 2, 4};
  EXPECT_NE(FLC_BoosterSetObliquePool(bst.handle, p_raw, k_proj, bad_decreasing, nullptr, nullptr,
                                      center.data(), scale.data()),
            0);

  // Attach valid pool and serialize
  int64_t ok_offsets[4] = {0, 2, 3, 4};
  int32_t ok_cols[4] = {0, 1, 2, 3};
  double ok_weights[4] = {1.0, -1.0, 0.5, 0.25};
  ASSERT_EQ(FLC_BoosterSetObliquePool(bst.handle, p_raw, k_proj, ok_offsets, ok_cols, ok_weights,
                                      center.data(), scale.data()),
            0);
  int64_t buf_len = 0;
  ASSERT_EQ(FLC_BoosterSaveModelToString(bst.handle, 0, 0, 0, 0, &buf_len, nullptr), 0);
  std::string valid_str(static_cast<size_t>(buf_len), '\0');
  ASSERT_EQ(FLC_BoosterSaveModelToString(bst.handle, 0, 0, 0, buf_len, &buf_len, &valid_str[0]), 0);
  valid_str.resize(static_cast<size_t>(buf_len - 1));

  auto expect_load_fails = [](const std::string& bad_model) {
    BoosterHandle h = nullptr;
    int iters = 0;
    EXPECT_NE(FLC_BoosterLoadModelFromString(bad_model.c_str(), &iters, &h), 0);
    if (h != nullptr) FLC_BoosterFree(h);
  };

  // Bad version
  {
    std::string s = valid_str;
    auto pos = s.find("version=1\n");
    ASSERT_NE(pos, std::string::npos);
    s.replace(pos, 10, "version=99\n");
    expect_load_fails(s);
  }
  // Unknown key
  {
    std::string s = valid_str;
    auto pos = s.find("version=1\n");
    ASSERT_NE(pos, std::string::npos);
    s.insert(pos + 10, "unknown_key=123\n");
    expect_load_fails(s);
  }
  // Unterminated oblique_pool section
  {
    std::string s = valid_str;
    auto pos = s.find("end of oblique_pool");
    ASSERT_NE(pos, std::string::npos);
    s.erase(pos);
    expect_load_fails(s);
  }
  // Length mismatch in center
  {
    std::string s = valid_str;
    auto pos = s.find("center=0 0 0 0\n");
    ASSERT_NE(pos, std::string::npos);
    s.replace(pos, 15, "center=0 0\n");
    expect_load_fails(s);
  }
  // Duplicate oblique_pool section
  {
    auto pos = valid_str.find("\noblique_pool:\n");
    ASSERT_NE(pos, std::string::npos);
    std::string s = valid_str + valid_str.substr(pos);
    expect_load_fails(s);
  }
}

TEST(EmbeddedObliqueBooster, NaSummaryAndTailAwareBinningParity) {
  // 1) Test EmbeddedObliquePool with BOTH projections AND na_summary_blocks (CPU, CUDA, text, .falb)
  const int32_t n_tr = 200;
  const int32_t n_te = 40;
  const int32_t p_raw = 8;
  const int32_t k_proj = 4;
  const int32_t na_blocks = 4;
  const int32_t p_aug = p_raw + k_proj + 1 + na_blocks;
  const float qnan = std::numeric_limits<float>::quiet_NaN();

  std::mt19937 rng(777);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> X_tr(static_cast<size_t>(n_tr * p_raw));
  std::vector<float> X_te(static_cast<size_t>(n_te * p_raw));
  std::vector<float> y_tr(static_cast<size_t>(n_tr));
  for (int32_t r = 0; r < n_tr; ++r) {
    int na_c = 0;
    for (int32_t c = 0; c < p_raw; ++c) {
      if ((r + c) % 5 == 0) {
        X_tr[static_cast<size_t>(r * p_raw + c)] = qnan;
        ++na_c;
      } else {
        X_tr[static_cast<size_t>(r * p_raw + c)] = dist(rng);
      }
    }
    y_tr[static_cast<size_t>(r)] = (na_c >= 2) ? 1.0f : 0.0f;
  }
  for (int32_t r = 0; r < n_te; ++r) {
    for (int32_t c = 0; c < p_raw; ++c) {
      X_te[static_cast<size_t>(r * p_raw + c)] = ((r * 3 + c) % 4 == 0) ? qnan : dist(rng);
    }
  }

  std::vector<double> center(p_raw), scale(p_raw);
  std::vector<int64_t> offsets(k_proj + 1);
  int32_t* p_cols = nullptr;
  double* p_weights = nullptr;
  int64_t total_terms = 0;
  ASSERT_EQ(FLC_ObliquePoolFit(X_tr.data(), C_API_DTYPE_FLOAT32, n_tr, p_raw, p_raw, 1, 0, -1, nullptr,
                               k_proj, 3.0, 19ULL, 500, 1, center.data(), scale.data(), offsets.data(),
                               &p_cols, &p_weights, &total_terms),
            0);
  std::vector<float> ctr_f32(center.begin(), center.end());
  std::vector<float> scl_f32(scale.begin(), scale.end());
  std::vector<float> w_f32(p_weights, p_weights + total_terms);

  auto build_aug = [&](const std::vector<float>& raw, int32_t nr) -> std::vector<float> {
    std::vector<float> ob(static_cast<size_t>(nr * (p_raw + k_proj)));
    EXPECT_EQ(FLC_ObliqueTransform(raw.data(), C_API_DTYPE_FLOAT32, nr, p_raw, p_raw, 1, k_proj,
                                   offsets.data(), p_cols, w_f32.data(), ctr_f32.data(), scl_f32.data(),
                                   1, C_API_DTYPE_FLOAT32, ob.data(), 1),
              0);
    std::vector<float> na(static_cast<size_t>(nr * (1 + na_blocks)));
    EXPECT_EQ(FLC_ComputeMissingSummary(raw.data(), C_API_DTYPE_FLOAT32, nr, p_raw, p_raw, 1, na_blocks,
                                        C_API_DTYPE_FLOAT32, na.data(), 1),
              0);
    std::vector<float> out(static_cast<size_t>(nr * p_aug));
    for (int32_t r = 0; r < nr; ++r) {
      std::memcpy(out.data() + static_cast<size_t>(r * p_aug),
                  ob.data() + static_cast<size_t>(r * (p_raw + k_proj)),
                  static_cast<size_t>(p_raw + k_proj) * sizeof(float));
      std::memcpy(out.data() + static_cast<size_t>(r * p_aug + p_raw + k_proj),
                  na.data() + static_cast<size_t>(r * (1 + na_blocks)),
                  static_cast<size_t>(1 + na_blocks) * sizeof(float));
    }
    return out;
  };
  std::vector<float> X_tr_aug = build_aug(X_tr, n_tr);
  std::vector<float> X_te_aug = build_aug(X_te, n_te);

  DatasetHandle ds = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(X_tr_aug.data(), C_API_DTYPE_FLOAT32, n_tr, p_aug, 1,
                                     "verbose=-1 min_data_in_leaf=5 tail_bin_fraction=0.2", nullptr, &ds),
            0);
  ASSERT_EQ(FLC_DatasetSetField(ds, "label", y_tr.data(), n_tr, C_API_DTYPE_FLOAT32), 0);
  BoosterGuard bst;
  ASSERT_EQ(FLC_BoosterCreate(ds, "objective=binary device_type=cpu num_leaves=7 verbose=-1", &bst.handle), 0);
  int finished = 0;
  for (int it = 0; it < 10; ++it) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(bst.handle, &finished), 0);
  }
  FLC_DatasetFree(ds);

  int64_t out_len = 0;
  std::vector<double> ref_pred(static_cast<size_t>(n_te));
  ASSERT_EQ(FLC_BoosterPredictForMat(bst.handle, X_te_aug.data(), C_API_DTYPE_FLOAT32, n_te, p_aug, 1,
                                     C_API_PREDICT_NORMAL, 0, 0, "", &out_len, ref_pred.data()),
            0);

  ASSERT_EQ(FLC_BoosterSetObliquePoolEx(bst.handle, p_raw, k_proj, offsets.data(), p_cols, p_weights,
                                        center.data(), scale.data(), na_blocks, p_raw),
            0)
      << FLC_GetLastError();
  ASSERT_EQ(FLC_ObliquePoolFitFree(p_cols, p_weights), 0);

  // CPU embedded prediction matches manual [raw | oblique | na_summary] bit-identically
  std::vector<double> cpu_pred(static_cast<size_t>(n_te));
  ASSERT_EQ(FLC_BoosterPredictForMat(bst.handle, X_te.data(), C_API_DTYPE_FLOAT32, n_te, p_raw, 1,
                                     C_API_PREDICT_NORMAL, 0, 0, "", &out_len, cpu_pred.data()),
            0);
  for (int32_t r = 0; r < n_te; ++r) {
    EXPECT_DOUBLE_EQ(cpu_pred[static_cast<size_t>(r)], ref_pred[static_cast<size_t>(r)]);
  }

  // Round-trip through text model string
  int64_t str_len = 0;
  ASSERT_EQ(FLC_BoosterSaveModelToString(bst.handle, 0, 0, 0, 0, &str_len, nullptr), 0);
  std::string mstr(static_cast<size_t>(str_len), '\0');
  ASSERT_EQ(FLC_BoosterSaveModelToString(bst.handle, 0, 0, 0, str_len, &str_len, &mstr[0]), 0);
  EXPECT_NE(mstr.find("na_summary_blocks=4\n"), std::string::npos);

  BoosterGuard reloaded;
  int n_iters = 0;
  ASSERT_EQ(FLC_BoosterLoadModelFromString(mstr.c_str(), &n_iters, &reloaded.handle), 0) << FLC_GetLastError();
  std::vector<double> txt_pred(static_cast<size_t>(n_te));
  ASSERT_EQ(FLC_BoosterPredictForMat(reloaded.handle, X_te.data(), C_API_DTYPE_FLOAT32, n_te, p_raw, 1,
                                     C_API_PREDICT_NORMAL, 0, 0, "", &out_len, txt_pred.data()),
            0);
  for (int32_t r = 0; r < n_te; ++r) {
    EXPECT_DOUBLE_EQ(txt_pred[static_cast<size_t>(r)], ref_pred[static_cast<size_t>(r)]);
  }

#ifdef USE_CUDA
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
    std::vector<double> cuda_pred(static_cast<size_t>(n_te));
    ASSERT_EQ(FLC_BoosterPredictForMatCUDA(reloaded.handle, X_te.data(), C_API_DTYPE_FLOAT32, n_te, p_raw, p_raw, 1,
                                           0, nullptr, C_API_PREDICT_NORMAL, 0, 0, "", 1,
                                           &out_len, cuda_pred.data(), nullptr),
              0)
        << FLC_GetLastError();
    for (int32_t r = 0; r < n_te; ++r) {
      EXPECT_DOUBLE_EQ(cuda_pred[static_cast<size_t>(r)], ref_pred[static_cast<size_t>(r)]);
    }
  }
#endif

  // 2) Verify tail-aware 8-bit binning keeps num_bin <= max_bin and allocates finer tail cuts.
  std::vector<double> vals(10000);
  for (size_t i = 0; i < vals.size(); ++i) {
    vals[i] = static_cast<double>(i) / 10000.0;
  }
  Falcata::BinMapper std_bm, tail_bm;
  std_bm.FindBin(vals.data(), static_cast<int>(vals.size()), vals.size(), 255, 3, 20, false,
                 Falcata::BinType::NumericalBin, true, false, {}, 0.0);
  tail_bm.FindBin(vals.data(), static_cast<int>(vals.size()), vals.size(), 255, 3, 20, false,
                  Falcata::BinType::NumericalBin, true, false, {}, 0.2);
  EXPECT_LE(tail_bm.num_bin(), 255);
  int std_hi_tail = 0, tail_hi_tail = 0;
  for (int b = 0; b < std_bm.num_bin() - 1; ++b) {
    if (std_bm.BinToValue(b) >= 0.98) ++std_hi_tail;
  }
  for (int b = 0; b < tail_bm.num_bin() - 1; ++b) {
    if (tail_bm.BinToValue(b) >= 0.98) ++tail_hi_tail;
  }
  EXPECT_GT(tail_hi_tail, std_hi_tail * 2);
}
