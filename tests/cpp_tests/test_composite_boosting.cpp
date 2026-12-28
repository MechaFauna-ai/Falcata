/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

DatasetHandle MakeDenseDataset(const std::vector<float>& x, int32_t nrow, int32_t ncol,
                               const std::vector<float>& y, const char* params) {
  DatasetHandle ds = nullptr;
  EXPECT_EQ(0, FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1, params, nullptr, &ds))
      << FLC_GetLastError();
  EXPECT_EQ(0, FLC_DatasetSetField(ds, "label", y.data(), nrow, C_API_DTYPE_FLOAT32)) << FLC_GetLastError();
  return ds;
}

BoosterHandle TrainBooster(DatasetHandle ds, const char* params, int num_rounds) {
  BoosterHandle b = nullptr;
  EXPECT_EQ(0, FLC_BoosterCreate(ds, params, &b)) << FLC_GetLastError();
  int finished = 0;
  for (int it = 0; it < num_rounds && !finished; ++it) {
    EXPECT_EQ(0, FLC_BoosterUpdateOneIter(b, &finished)) << FLC_GetLastError();
  }
  return b;
}

std::vector<double> PredictDense(BoosterHandle b, const std::vector<float>& x, int32_t nrow, int32_t ncol,
                                 int pred_type = C_API_PREDICT_NORMAL) {
  int64_t out_len = 0;
  EXPECT_EQ(0, FLC_BoosterCalcNumPredict(b, nrow, pred_type, 0, -1, &out_len)) << FLC_GetLastError();
  std::vector<double> out(static_cast<size_t>(out_len), 0.0);
  int64_t actual = 0;
  EXPECT_EQ(0, FLC_BoosterPredictForMat(b, x.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1,
                                        pred_type, 0, -1, "", &actual, out.data()))
      << FLC_GetLastError();
  EXPECT_EQ(actual, out_len);
  return out;
}

std::string SaveToBinaryOwned(BoosterHandle b, bool f32_leaves = false) {
  char* buf = nullptr;
  int64_t len = 0;
  EXPECT_EQ(0, FLC_BoosterSaveModelToBinaryOwned(b, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT,
                                                 0, 0, f32_leaves ? 1 : 0, 6, &len, &buf))
      << FLC_GetLastError();
  std::string out(buf, static_cast<size_t>(len));
  FLC_FreeOwnedBuffer(buf);
  return out;
}

std::string SaveToStringOwned(BoosterHandle b) {
  char* buf = nullptr;
  int64_t len = 0;
  EXPECT_EQ(0, FLC_BoosterSaveModelToStringOwned(b, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, &len, &buf))
      << FLC_GetLastError();
  std::string out(buf, static_cast<size_t>(len));
  FLC_FreeOwnedBuffer(buf);
  return out;
}

BoosterHandle LoadFromBinary(const std::string& bin) {
  BoosterHandle b = nullptr;
  int n_iter = 0;
  EXPECT_EQ(0, FLC_BoosterCreateFromBinary(bin.data(), static_cast<int64_t>(bin.size()), &n_iter, &b))
      << FLC_GetLastError();
  return b;
}

BoosterHandle LoadFromString(const std::string& str) {
  BoosterHandle b = nullptr;
  int n_iter = 0;
  EXPECT_EQ(0, FLC_BoosterLoadModelFromString(str.c_str(), &n_iter, &b)) << FLC_GetLastError();
  return b;
}

void MakeSyntheticData(int32_t nrow, int32_t ncol, uint32_t seed,
                       std::vector<float>* x, std::vector<float>* y_reg,
                       std::vector<float>* y_bin, std::vector<float>* y_pois) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> norm_dist(0.0f, 1.0f);
  x->resize(static_cast<size_t>(nrow) * static_cast<size_t>(ncol));
  y_reg->resize(static_cast<size_t>(nrow));
  y_bin->resize(static_cast<size_t>(nrow));
  y_pois->resize(static_cast<size_t>(nrow));
  for (int32_t r = 0; r < nrow; ++r) {
    float* row = x->data() + static_cast<size_t>(r) * static_cast<size_t>(ncol);
    for (int32_t c = 0; c < ncol; ++c) {
      row[c] = norm_dist(rng);
    }
    const float lin = 1.6f * row[0] - 1.1f * row[1] + 0.7f * row[2] * row[3] + 0.25f * norm_dist(rng);
    (*y_reg)[static_cast<size_t>(r)] = lin;
    (*y_bin)[static_cast<size_t>(r)] = (lin > 0.2f) ? 1.0f : 0.0f;
    (*y_pois)[static_cast<size_t>(r)] = std::exp(std::clamp(0.4f * lin, -2.0f, 2.0f));
  }
}

}  // namespace

TEST(CompositeBoosting, FalbLinearTreeRoundTripAndCorruptRejection) {
  const int32_t n_tr = 300, n_te = 80, ncol = 6;
  std::vector<float> x_tr, y_reg, y_bin, y_pois;
  std::vector<float> x_te, y_te_r, y_te_b, y_te_p;
  MakeSyntheticData(n_tr, ncol, 101, &x_tr, &y_reg, &y_bin, &y_pois);
  MakeSyntheticData(n_te, ncol, 202, &x_te, &y_te_r, &y_te_b, &y_te_p);

  DatasetHandle ds_lin = MakeDenseDataset(x_tr, n_tr, ncol, y_reg,
                                          "linear_tree=true max_bin=63 min_data_in_bin=1 verbosity=-1");
  BoosterHandle b_lin = TrainBooster(
      ds_lin, "objective=regression linear_tree=true linear_lambda=0.1 num_leaves=8 min_data_in_leaf=10 verbosity=-1",
      12);
  const auto p_ref = PredictDense(b_lin, x_te, n_te, ncol);

  const std::string bin = SaveToBinaryOwned(b_lin, false);
  ASSERT_GE(bin.size(), 4u);
  EXPECT_EQ(0, std::memcmp(bin.data(), "FALB", 4));
  BoosterHandle b_rt = LoadFromBinary(bin);
  const auto p_rt = PredictDense(b_rt, x_te, n_te, ncol);
  ASSERT_EQ(p_ref.size(), p_rt.size());
  for (size_t i = 0; i < p_ref.size(); ++i) {
    EXPECT_DOUBLE_EQ(p_ref[i], p_rt[i]);
  }

  // f32_leaves should keep linear coefficients in FP64.
  const std::string bin_f32 = SaveToBinaryOwned(b_lin, true);
  BoosterHandle b_rt32 = LoadFromBinary(bin_f32);
  const auto p_rt32 = PredictDense(b_rt32, x_te, n_te, ncol);
  for (size_t i = 0; i < p_ref.size(); ++i) {
    EXPECT_NEAR(p_ref[i], p_rt32[i], 1e-12);
  }

  // Corrupt FALB: truncate mid-buffer must fail cleanly.
  BoosterHandle bad = nullptr;
  int n_iter = 0;
  std::string truncated = bin.substr(0, bin.size() / 2);
  EXPECT_NE(0, FLC_BoosterCreateFromBinary(truncated.data(), static_cast<int64_t>(truncated.size()),
                                           &n_iter, &bad));
  EXPECT_EQ(nullptr, bad);

  FLC_BoosterFree(b_rt32);
  FLC_BoosterFree(b_rt);
  FLC_BoosterFree(b_lin);
  FLC_DatasetFree(ds_lin);
}

TEST(CompositeBoosting, MixedLinearAndConstMergeAndAutoCompressorHybrid) {
  const int32_t n_tr = 320, n_te = 80, ncol = 6;
  std::vector<float> x_tr, y_reg, y_bin, y_pois;
  std::vector<float> x_te, y_te_r, y_te_b, y_te_p;
  MakeSyntheticData(n_tr, ncol, 303, &x_tr, &y_reg, &y_bin, &y_pois);
  MakeSyntheticData(n_te, ncol, 404, &x_te, &y_te_r, &y_te_b, &y_te_p);

  DatasetHandle ds_const = MakeDenseDataset(x_tr, n_tr, ncol, y_pois, "max_bin=63 verbosity=-1");
  DatasetHandle ds_lin = MakeDenseDataset(x_tr, n_tr, ncol, y_pois, "linear_tree=true max_bin=63 verbosity=-1");
  BoosterHandle b_const = TrainBooster(
      ds_const, "objective=poisson num_leaves=7 max_depth=3 learning_rate=0.05 verbosity=-1", 16);
  BoosterHandle b_lin = TrainBooster(
      ds_lin, "objective=poisson linear_tree=true linear_lambda=0.2 num_leaves=6 min_data_in_leaf=15 "
              "learning_rate=0.05 verbosity=-1", 6);

  const double weights[2] = {0.65, 0.35};
  const double intercept = -0.15;
  BoosterHandle handles[2] = {b_const, b_lin};
  BoosterHandle merged = nullptr;
  ASSERT_EQ(0, FLC_EnsembleMergeBoostersWithIntercept(handles, 2, weights, nullptr, 0, intercept, &merged))
      << FLC_GetLastError();

  int is_comp = -1;
  ASSERT_EQ(0, FLC_BoosterIsComposite(merged, &is_comp, nullptr));
  EXPECT_EQ(0, is_comp);  // Flat merged GBDT!

  const auto r_c = PredictDense(b_const, x_te, n_te, ncol, C_API_PREDICT_RAW_SCORE);
  const auto r_l = PredictDense(b_lin, x_te, n_te, ncol, C_API_PREDICT_RAW_SCORE);
  const auto r_m = PredictDense(merged, x_te, n_te, ncol, C_API_PREDICT_RAW_SCORE);
  const auto p_m = PredictDense(merged, x_te, n_te, ncol, C_API_PREDICT_NORMAL);
  for (int32_t i = 0; i < n_te; ++i) {
    const double expected_raw = 0.65 * r_c[i] + 0.35 * r_l[i] + intercept;
    EXPECT_NEAR(r_m[i], expected_raw, 1e-10);
    EXPECT_NEAR(p_m[i], std::exp(expected_raw), 1e-10 * std::max(1.0, std::exp(expected_raw)));
  }

  // Round-trip via FALB binary & text.
  BoosterHandle rt_bin = LoadFromBinary(SaveToBinaryOwned(merged));
  BoosterHandle rt_txt = LoadFromString(SaveToStringOwned(merged));
  const auto p_bin = PredictDense(rt_bin, x_te, n_te, ncol, C_API_PREDICT_NORMAL);
  const auto p_txt = PredictDense(rt_txt, x_te, n_te, ncol, C_API_PREDICT_NORMAL);
  for (int32_t i = 0; i < n_te; ++i) {
    EXPECT_NEAR(p_bin[i], p_m[i], 1e-12);
    EXPECT_NEAR(p_txt[i], p_m[i], 1e-9);
  }

  // AutoCompressor hybrid partitioning for mixed const+linear GBDT + .flca round-trip.
  AutoModelHandle ac = nullptr;
  double ct = 0.0;
  ASSERT_EQ(0, FLC_CompressAuto(merged, /*mode=optimal*/ 1, /*goal=speed*/ 0, /*device_policy=cpu*/ 1,
                                /*sign_only*/ 0, /*target_threads*/ 1, /*allow_aot*/ -1, /*hybrid_leaf_cutoff*/ 128,
                                /*gpu_backend*/ 0, /*eager_gpu*/ 0, 2.0, 1e-5, nullptr, 0, 0, &ac, &ct))
      << FLC_GetLastError();
  char* plan_json = nullptr;
  int64_t plan_len = 0;
  ASSERT_EQ(0, FLC_AutoGetPlanJsonOwned(ac, &plan_len, &plan_json));
  std::string plan_s(plan_json, static_cast<size_t>(plan_len));
  FLC_FreeOwnedBuffer(plan_json);
  EXPECT_NE(plan_s.find("hybrid"), std::string::npos) << plan_s;

  std::vector<double> p_ac(static_cast<size_t>(n_te));
  int used_dev = -1;
  int64_t ac_len = 0;
  ASSERT_EQ(0, FLC_AutoPredictFloat32(ac, x_te.data(), n_te, ncol, 0, 1, 0, 0,
                                      &used_dev, &ac_len, p_ac.data()))
      << FLC_GetLastError();
  for (int32_t i = 0; i < n_te; ++i) {
    EXPECT_NEAR(p_ac[i], p_m[i], 1e-6 * std::max(1.0, std::abs(p_m[i])));
  }

  char* flca_buf = nullptr;
  int64_t flca_len = 0;
  ASSERT_EQ(0, FLC_AutoSerializeOwned(ac, &flca_len, &flca_buf)) << FLC_GetLastError();
  AutoModelHandle ac_rt = nullptr;
  ASSERT_EQ(0, FLC_AutoDeserialize(flca_buf, flca_len, 0, &ac_rt)) << FLC_GetLastError();
  FLC_FreeOwnedBuffer(flca_buf);
  std::vector<double> p_ac_rt(static_cast<size_t>(n_te));
  ASSERT_EQ(0, FLC_AutoPredictFloat32(ac_rt, x_te.data(), n_te, ncol, 0, 1, 0, 0,
                                      &used_dev, &ac_len, p_ac_rt.data()))
      << FLC_GetLastError();
  for (int32_t i = 0; i < n_te; ++i) {
    EXPECT_NEAR(p_ac_rt[i], p_ac[i], 1e-12);
  }

  FLC_AutoFree(ac_rt);
  FLC_AutoFree(ac);
  FLC_BoosterFree(rt_txt);
  FLC_BoosterFree(rt_bin);
  FLC_BoosterFree(merged);
  FLC_BoosterFree(b_lin);
  FLC_BoosterFree(b_const);
  FLC_DatasetFree(ds_lin);
  FLC_DatasetFree(ds_const);
}

TEST(CompositeBoosting, AdditiveResidualSingleConvertOutputClipSerializeAndCompress) {
  const int32_t n_tr = 300, n_te = 70, ncol = 6;
  std::vector<float> x_tr, y_reg, y_bin, y_pois;
  std::vector<float> x_te, y_te_r, y_te_b, y_te_p;
  MakeSyntheticData(n_tr, ncol, 505, &x_tr, &y_reg, &y_bin, &y_pois);
  MakeSyntheticData(n_te, ncol, 606, &x_te, &y_te_r, &y_te_b, &y_te_p);

  DatasetHandle ds_p = MakeDenseDataset(x_tr, n_tr, ncol, y_pois, "max_bin=63 verbosity=-1");
  DatasetHandle ds_s = MakeDenseDataset(x_tr, n_tr, ncol, y_pois, "linear_tree=true max_bin=63 verbosity=-1");
  BoosterHandle b_p = TrainBooster(ds_p, "objective=poisson num_leaves=7 learning_rate=0.05 verbosity=-1", 10);
  BoosterHandle b_s = TrainBooster(
      ds_s, "objective=poisson linear_tree=true linear_lambda=0.3 num_leaves=5 min_data_in_leaf=15 "
            "learning_rate=0.05 verbosity=-1", 6);

  const double clip_lo = -0.35;
  const double clip_hi = 0.40;
  BoosterHandle comp = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreateCompositeAdditive(b_p, b_s, 1, clip_lo, clip_hi, 0.0, "poisson", &comp))
      << FLC_GetLastError();

  int is_comp = 0, kind = -1;
  ASSERT_EQ(0, FLC_BoosterIsComposite(comp, &is_comp, &kind));
  EXPECT_EQ(1, is_comp);
  EXPECT_EQ(0, kind);

  const auto rp = PredictDense(b_p, x_te, n_te, ncol, C_API_PREDICT_RAW_SCORE);
  const auto rs = PredictDense(b_s, x_te, n_te, ncol, C_API_PREDICT_RAW_SCORE);
  const auto rc = PredictDense(comp, x_te, n_te, ncol, C_API_PREDICT_RAW_SCORE);
  const auto pc = PredictDense(comp, x_te, n_te, ncol, C_API_PREDICT_NORMAL);
  for (int32_t i = 0; i < n_te; ++i) {
    const double expected_raw = rp[i] + std::clamp(rs[i], clip_lo, clip_hi);
    EXPECT_NEAR(rc[i], expected_raw, 1e-12);
    EXPECT_NEAR(pc[i], std::exp(expected_raw), 1e-10 * std::max(1.0, std::exp(expected_raw)));
  }

  // FastConfig, single-row, clone, binary (FLCC), text, DumpModel, AutoCompressor + .flca.
  FastConfigHandle fc = nullptr;
  int64_t one_row = 0;
  ASSERT_EQ(0, FLC_BoosterPredictForMatFastInit(comp, C_API_PREDICT_NORMAL, 0, -1, C_API_DTYPE_FLOAT32,
                                                ncol, 1, "", &one_row, &fc))
      << FLC_GetLastError();
  EXPECT_EQ(1, one_row);
  std::vector<double> p_fast(static_cast<size_t>(n_te));
  int64_t fast_len = 0;
  ASSERT_EQ(0, FLC_BoosterPredictForMatFast(fc, x_te.data(), n_te, &fast_len, p_fast.data()))
      << FLC_GetLastError();
  FLC_FastConfigFree(fc);
  for (int32_t i = 0; i < n_te; ++i) {
    EXPECT_NEAR(p_fast[i], pc[i], 1e-12);
  }

  // Binary (FLCC) and text round-trip.
  const std::string bin = SaveToBinaryOwned(comp);
  ASSERT_GE(bin.size(), 4u);
  EXPECT_EQ(0, std::memcmp(bin.data(), "FLCC", 4));
  BoosterHandle rt_bin = LoadFromBinary(bin);
  const auto p_bin = PredictDense(rt_bin, x_te, n_te, ncol);

  const std::string txt = SaveToStringOwned(comp);
  EXPECT_EQ(0u, txt.find("composite\n"));
  BoosterHandle rt_txt = LoadFromString(txt);
  const auto p_txt = PredictDense(rt_txt, x_te, n_te, ncol);
  for (int32_t i = 0; i < n_te; ++i) {
    EXPECT_NEAR(p_bin[i], pc[i], 1e-12);
    EXPECT_NEAR(p_txt[i], pc[i], 1e-9);
  }

  // Clone and AutoCompressor round-trip.
  BoosterHandle cloned = nullptr;
  ASSERT_EQ(0, FLC_BoosterClone(comp, 0, -1, &cloned)) << FLC_GetLastError();
  const auto p_clone = PredictDense(cloned, x_te, n_te, ncol);
  for (int32_t i = 0; i < n_te; ++i) {
    EXPECT_DOUBLE_EQ(p_clone[i], pc[i]);
  }

  AutoModelHandle ac = nullptr;
  double ct = 0.0;
  ASSERT_EQ(0, FLC_CompressAuto(comp, /*mode=optimal*/ 1, /*goal=speed*/ 0, /*device_policy=cpu*/ 1,
                                /*sign_only*/ 0, /*target_threads*/ 1, /*allow_aot*/ -1, /*hybrid_leaf_cutoff*/ 128,
                                /*gpu_backend*/ 0, /*eager_gpu*/ 0, 2.0, 1e-5, nullptr, 0, 0, &ac, &ct))
      << FLC_GetLastError();
  std::vector<double> p_ac(static_cast<size_t>(n_te));
  int used_dev = -1;
  int64_t ac_len = 0;
  ASSERT_EQ(0, FLC_AutoPredictFloat32(ac, x_te.data(), n_te, ncol, 0, 1, 0, 0,
                                      &used_dev, &ac_len, p_ac.data()))
      << FLC_GetLastError();
  for (int32_t i = 0; i < n_te; ++i) {
    EXPECT_NEAR(p_ac[i], pc[i], 1e-6 * std::max(1.0, std::abs(pc[i])));
  }
  char* flca_buf = nullptr;
  int64_t flca_len = 0;
  ASSERT_EQ(0, FLC_AutoSerializeOwned(ac, &flca_len, &flca_buf)) << FLC_GetLastError();
  AutoModelHandle ac_rt = nullptr;
  ASSERT_EQ(0, FLC_AutoDeserialize(flca_buf, flca_len, 0, &ac_rt)) << FLC_GetLastError();
  FLC_FreeOwnedBuffer(flca_buf);
  std::vector<double> p_ac_rt(static_cast<size_t>(n_te));
  ASSERT_EQ(0, FLC_AutoPredictFloat32(ac_rt, x_te.data(), n_te, ncol, 0, 1, 0, 0,
                                      &used_dev, &ac_len, p_ac_rt.data()))
      << FLC_GetLastError();
  for (int32_t i = 0; i < n_te; ++i) {
    EXPECT_NEAR(p_ac_rt[i], p_ac[i], 1e-12);
  }

  // primary == NULL with fallback_intercept.
  BoosterHandle comp_sec_only = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreateCompositeAdditive(nullptr, b_s, 1, clip_lo, clip_hi, 0.25, "poisson", &comp_sec_only))
      << FLC_GetLastError();
  const auto p_so = PredictDense(comp_sec_only, x_te, n_te, ncol);
  for (int32_t i = 0; i < n_te; ++i) {
    EXPECT_NEAR(p_so[i], std::exp(0.25 + std::clamp(rs[i], clip_lo, clip_hi)), 1e-10);
  }

  // Validation & corrupt payload checks.
  BoosterHandle bad = nullptr;
  EXPECT_NE(0, FLC_BoosterCreateCompositeAdditive(b_p, nullptr, 0, 0.0, 0.0, 0.0, "poisson", &bad));
  EXPECT_NE(0, FLC_BoosterCreateCompositeAdditive(b_p, b_s, 1, 1.0, -1.0, 0.0, "poisson", &bad));
  int n_iter = 0;
  std::string bad_bin = bin.substr(0, 12);
  EXPECT_NE(0, FLC_BoosterCreateFromBinary(bad_bin.data(), static_cast<int64_t>(bad_bin.size()),
                                           &n_iter, &bad));

  FLC_AutoFree(ac_rt);
  FLC_AutoFree(ac);
  FLC_BoosterFree(comp_sec_only);
  FLC_BoosterFree(cloned);
  FLC_BoosterFree(rt_txt);
  FLC_BoosterFree(rt_bin);
  FLC_BoosterFree(comp);
  FLC_BoosterFree(b_s);
  FLC_BoosterFree(b_p);
  FLC_DatasetFree(ds_s);
  FLC_DatasetFree(ds_p);
}

TEST(CompositeBoosting, L2ResidualStackExactAssemblyAndRoundTrip) {
  const int32_t n_tr = 300, n_te = 60, ncol = 6;
  std::vector<float> x_tr, y_reg, y_bin, y_pois;
  std::vector<float> x_te, y_te_r, y_te_b, y_te_p;
  MakeSyntheticData(n_tr, ncol, 707, &x_tr, &y_reg, &y_bin, &y_pois);
  MakeSyntheticData(n_te, ncol, 808, &x_te, &y_te_r, &y_te_b, &y_te_p);

  // Train a K=3 multiclass booster to serve as a K=3 strided L1 booster (3 raw outputs per row).
  std::vector<float> y_mc(static_cast<size_t>(n_tr));
  for (int32_t r = 0; r < n_tr; ++r) {
    y_mc[static_cast<size_t>(r)] = static_cast<float>(r % 3);
  }
  DatasetHandle ds_l1 = MakeDenseDataset(x_tr, n_tr, ncol, y_mc, "max_bin=63 verbosity=-1");
  BoosterHandle b_l1 = TrainBooster(
      ds_l1, "objective=multiclass num_class=3 num_leaves=7 learning_rate=0.05 verbosity=-1", 8);

  const int K = 3;
  const double l2_w[K] = {0.5, 0.3, 0.2};
  const double l2_intercept = -0.1;
  const double sig_scale = 2.0;
  const int32_t top_cols[2] = {0, 3};
  const int32_t l2_width = 5 + K + 2;

  // Build L2 training matrix matching CompositeBoosting::AssembleL2Row.
  const auto l1_tr_raw = PredictDense(b_l1, x_tr, n_tr, ncol, C_API_PREDICT_RAW_SCORE);
  std::vector<float> x_l2(static_cast<size_t>(n_tr) * static_cast<size_t>(l2_width));
  for (int32_t r = 0; r < n_tr; ++r) {
    double f[K];
    double z = l2_intercept;
    for (int j = 0; j < K; ++j) {
      f[j] = l1_tr_raw[static_cast<size_t>(r) * K + j] * sig_scale;
      z += f[j] * l2_w[j];
    }
    double mn = f[0], mx = f[0], s = 0.0;
    for (int j = 0; j < K; ++j) {
      mn = std::min(mn, f[j]);
      mx = std::max(mx, f[j]);
      s += f[j];
    }
    double mean = s / K;
    double var = 0.0;
    for (int j = 0; j < K; ++j) {
      double d = f[j] - mean;
      var += d * d;
    }
    float* dst = x_l2.data() + static_cast<size_t>(r) * static_cast<size_t>(l2_width);
    dst[0] = static_cast<float>(z);
    dst[1] = static_cast<float>(std::sqrt(var / K));
    dst[2] = static_cast<float>(mn);
    dst[3] = static_cast<float>(mx);
    dst[4] = static_cast<float>(mx - mn);
    for (int j = 0; j < K; ++j) dst[5 + j] = static_cast<float>(f[j]);
    dst[5 + K + 0] = x_tr[static_cast<size_t>(r) * ncol + top_cols[0]];
    dst[5 + K + 1] = x_tr[static_cast<size_t>(r) * ncol + top_cols[1]];
  }

  DatasetHandle ds_l2 = MakeDenseDataset(x_l2, n_tr, l2_width, y_bin, "max_bin=63 verbosity=-1");
  BoosterHandle b_l2 = TrainBooster(ds_l2, "objective=binary num_leaves=7 learning_rate=0.05 verbosity=-1", 8);

  BoosterHandle comp = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreateCompositeL2Stack(
      b_l1, b_l2, l2_w, K, l2_intercept, sig_scale, top_cols, 2, "binary sigmoid:2", &comp))
      << FLC_GetLastError();

  int is_comp = 0, kind = -1;
  ASSERT_EQ(0, FLC_BoosterIsComposite(comp, &is_comp, &kind));
  EXPECT_EQ(1, is_comp);
  EXPECT_EQ(1, kind);

  // Compute reference manually on x_te.
  const auto l1_te_raw = PredictDense(b_l1, x_te, n_te, ncol, C_API_PREDICT_RAW_SCORE);
  std::vector<float> x_l2_te(static_cast<size_t>(n_te) * static_cast<size_t>(l2_width));
  std::vector<double> z_te(static_cast<size_t>(n_te));
  for (int32_t r = 0; r < n_te; ++r) {
    double f[K];
    double z = l2_intercept;
    for (int j = 0; j < K; ++j) {
      f[j] = l1_te_raw[static_cast<size_t>(r) * K + j] * sig_scale;
      z += f[j] * l2_w[j];
    }
    z_te[static_cast<size_t>(r)] = z;
    double mn = f[0], mx = f[0], s = 0.0;
    for (int j = 0; j < K; ++j) {
      mn = std::min(mn, f[j]);
      mx = std::max(mx, f[j]);
      s += f[j];
    }
    double mean = s / K;
    double var = 0.0;
    for (int j = 0; j < K; ++j) {
      double d = f[j] - mean;
      var += d * d;
    }
    float* dst = x_l2_te.data() + static_cast<size_t>(r) * static_cast<size_t>(l2_width);
    dst[0] = static_cast<float>(z);
    dst[1] = static_cast<float>(std::sqrt(var / K));
    dst[2] = static_cast<float>(mn);
    dst[3] = static_cast<float>(mx);
    dst[4] = static_cast<float>(mx - mn);
    for (int j = 0; j < K; ++j) dst[5 + j] = static_cast<float>(f[j]);
    dst[5 + K + 0] = x_te[static_cast<size_t>(r) * ncol + top_cols[0]];
    dst[5 + K + 1] = x_te[static_cast<size_t>(r) * ncol + top_cols[1]];
  }
  const auto delta_te = PredictDense(b_l2, x_l2_te, n_te, l2_width, C_API_PREDICT_RAW_SCORE);
  const auto comp_raw = PredictDense(comp, x_te, n_te, ncol, C_API_PREDICT_RAW_SCORE);
  const auto comp_prob = PredictDense(comp, x_te, n_te, ncol, C_API_PREDICT_NORMAL);
  for (int32_t r = 0; r < n_te; ++r) {
    const double expected_raw = (z_te[static_cast<size_t>(r)] / sig_scale) + delta_te[static_cast<size_t>(r)];
    const double expected_prob = 1.0 / (1.0 + std::exp(-sig_scale * expected_raw));
    EXPECT_NEAR(comp_raw[static_cast<size_t>(r)], expected_raw, 1e-12);
    EXPECT_NEAR(comp_prob[static_cast<size_t>(r)], expected_prob, 1e-12);
  }

  // Round-trip FLCC binary, text, and AutoCompressor (.flca).
  BoosterHandle rt_bin = LoadFromBinary(SaveToBinaryOwned(comp));
  BoosterHandle rt_txt = LoadFromString(SaveToStringOwned(comp));
  const auto p_bin = PredictDense(rt_bin, x_te, n_te, ncol);
  const auto p_txt = PredictDense(rt_txt, x_te, n_te, ncol);
  for (int32_t r = 0; r < n_te; ++r) {
    EXPECT_NEAR(p_bin[static_cast<size_t>(r)], comp_prob[static_cast<size_t>(r)], 1e-12);
    EXPECT_NEAR(p_txt[static_cast<size_t>(r)], comp_prob[static_cast<size_t>(r)], 1e-9);
  }

  AutoModelHandle ac = nullptr;
  double ct = 0.0;
  ASSERT_EQ(0, FLC_CompressAuto(comp, /*mode=optimal*/ 1, /*goal=speed*/ 0, /*device_policy=cpu*/ 1,
                                /*sign_only*/ 0, /*target_threads*/ 1, /*allow_aot*/ -1, /*hybrid_leaf_cutoff*/ 128,
                                /*gpu_backend*/ 0, /*eager_gpu*/ 0, 2.0, 1e-5, nullptr, 0, 0, &ac, &ct))
      << FLC_GetLastError();
  std::vector<double> p_ac(static_cast<size_t>(n_te));
  int used_dev = -1;
  int64_t ac_len = 0;
  ASSERT_EQ(0, FLC_AutoPredictFloat32(ac, x_te.data(), n_te, ncol, 0, 1, 0, 0,
                                      &used_dev, &ac_len, p_ac.data()))
      << FLC_GetLastError();
  for (int32_t r = 0; r < n_te; ++r) {
    EXPECT_NEAR(p_ac[static_cast<size_t>(r)], comp_prob[static_cast<size_t>(r)], 1e-6);
  }

  // Invalid top_col_indices out of bounds must fail cleanly.
  BoosterHandle bad = nullptr;
  const int32_t bad_cols[2] = {0, 99};
  EXPECT_NE(0, FLC_BoosterCreateCompositeL2Stack(
      b_l1, b_l2, l2_w, K, l2_intercept, sig_scale, bad_cols, 2, "binary", &bad));

  FLC_AutoFree(ac);
  FLC_BoosterFree(rt_txt);
  FLC_BoosterFree(rt_bin);
  FLC_BoosterFree(comp);
  FLC_BoosterFree(b_l2);
  FLC_BoosterFree(b_l1);
  FLC_DatasetFree(ds_l2);
  FLC_DatasetFree(ds_l1);
}

TEST(CompositeBoosting, RFFKernelBinaryRoundTripAndCorruptRejection) {
  const int32_t n_tr = 160, n_te = 40, ncol = 4, n_rff = 24;
  std::mt19937 rng(11361);
  std::normal_distribution<float> norm_dist(0.0f, 1.0f);
  std::vector<float> x_tr(static_cast<size_t>(n_tr) * ncol);
  std::vector<float> x_te(static_cast<size_t>(n_te) * ncol);
  std::vector<double> y_reg(n_tr), y_bin(n_tr), y_mc(n_tr);
  std::vector<int32_t> fids(n_tr);
  for (int32_t r = 0; r < n_tr; ++r) {
    fids[r] = r % 3;
    for (int32_t c = 0; c < ncol; ++c) x_tr[static_cast<size_t>(r) * ncol + c] = norm_dist(rng);
    const double z = 1.2 * x_tr[r * ncol + 0] - 0.8 * x_tr[r * ncol + 1] + 0.5 * std::sin(x_tr[r * ncol + 2]);
    y_reg[r] = z;
    y_bin[r] = (z > 0.0) ? 1.0 : 0.0;
    y_mc[r] = (z < -0.5) ? 0.0 : ((z < 0.5) ? 1.0 : 2.0);
  }
  for (auto& v : x_te) v = norm_dist(rng);

  auto check_scalar_task = [&](int32_t task, const std::vector<double>& y) {
    const int32_t P = 1 + ncol + n_rff;
    std::vector<double> mu(ncol), inv_sd(ncol), W(static_cast<size_t>(n_rff) * ncol), b(n_rff), w(P), oof(n_tr);
    double best_lam = 0.0, cv_loss = 0.0;
    ASSERT_EQ(0, FLC_RFFKernelFitCV(x_tr.data(), n_tr, ncol, y.data(), nullptr, fids.data(), task, n_rff, 42,
                                    0, nullptr, 20, 1, mu.data(), inv_sd.data(), W.data(), b.data(), w.data(),
                                    oof.data(), &best_lam, &cv_loss))
        << FLC_GetLastError();

    const int32_t col_map[4] = {0, 2, 1, 3};
    int64_t req = 0;
    ASSERT_EQ(0, FLC_RFFKernelToBytes(task, 1, ncol, n_rff, mu.data(), inv_sd.data(), W.data(), b.data(), w.data(),
                                      col_map, 4, 0.25, 0, &req, nullptr))
        << FLC_GetLastError();
    ASSERT_GT(req, 32);
    std::vector<uint8_t> bytes(static_cast<size_t>(req));
    ASSERT_EQ(0, FLC_RFFKernelToBytes(task, 1, ncol, n_rff, mu.data(), inv_sd.data(), W.data(), b.data(), w.data(),
                                      col_map, 4, 0.25, req, &req, bytes.data()))
        << FLC_GetLastError();

    // Deterministic serialization: second call matches byte-for-byte.
    std::vector<uint8_t> bytes2(static_cast<size_t>(req));
    ASSERT_EQ(0, FLC_RFFKernelToBytes(task, 1, ncol, n_rff, mu.data(), inv_sd.data(), W.data(), b.data(), w.data(),
                                      col_map, 4, 0.25, req, &req, bytes2.data()));
    EXPECT_EQ(bytes, bytes2);

    int32_t rt_task = -1, rt_nc = 0, rt_ncols = 0, rt_nrff = 0, rt_ncm = -1;
    double rt_int = 0.0;
    ASSERT_EQ(0, FLC_RFFKernelFromBytesInfo(bytes.data(), req, &rt_task, &rt_nc, &rt_ncols, &rt_nrff, &rt_ncm, &rt_int))
        << FLC_GetLastError();
    EXPECT_EQ(rt_task, task);
    EXPECT_EQ(rt_nc, 1);
    EXPECT_EQ(rt_ncols, ncol);
    EXPECT_EQ(rt_nrff, n_rff);
    EXPECT_EQ(rt_ncm, 4);
    EXPECT_DOUBLE_EQ(rt_int, 0.25);

    std::vector<double> r_mu(ncol), r_isd(ncol), r_W(static_cast<size_t>(n_rff) * ncol), r_b(n_rff), r_w(P);
    int32_t r_cm[4] = {-1, -1, -1, -1};
    ASSERT_EQ(0, FLC_RFFKernelFromBytes(bytes.data(), req, r_mu.data(), r_isd.data(), r_W.data(), r_b.data(),
                                        r_w.data(), r_cm))
        << FLC_GetLastError();
    EXPECT_EQ(r_mu, mu);
    EXPECT_EQ(r_isd, inv_sd);
    EXPECT_EQ(r_W, W);
    EXPECT_EQ(r_b, b);
    EXPECT_EQ(r_w, w);
    for (int i = 0; i < 4; ++i) EXPECT_EQ(r_cm[i], col_map[i]);

    // Corrupt / truncated / trailing byte rejection.
    EXPECT_NE(0, FLC_RFFKernelFromBytesInfo(bytes.data(), req / 2, &rt_task, nullptr, nullptr, nullptr, nullptr, nullptr));
    std::vector<uint8_t> bad_magic = bytes;
    bad_magic[0] ^= 0xFF;
    EXPECT_NE(0, FLC_RFFKernelFromBytesInfo(bad_magic.data(), req, &rt_task, nullptr, nullptr, nullptr, nullptr, nullptr));
    std::vector<uint8_t> trailing = bytes;
    trailing.push_back(0);
    EXPECT_NE(0, FLC_RFFKernelFromBytesInfo(trailing.data(), static_cast<int64_t>(trailing.size()),
                                            &rt_task, nullptr, nullptr, nullptr, nullptr, nullptr));
  };
  check_scalar_task(0, y_reg);
  check_scalar_task(1, y_bin);

  // Multiclass RFF round-trip.
  const int32_t nc = 3, P = 1 + ncol + n_rff;
  std::vector<double> mu(ncol), inv_sd(ncol), W(static_cast<size_t>(n_rff) * ncol), b(n_rff), w(nc * P), oof(n_tr * nc);
  double best_lam = 0.0, cv_loss = 0.0;
  ASSERT_EQ(0, FLC_RFFKernelFitCVMulticlass(x_tr.data(), n_tr, ncol, y_mc.data(), nullptr, fids.data(), nc, n_rff, 42,
                                            0, nullptr, 30, 1, mu.data(), inv_sd.data(), W.data(), b.data(), w.data(),
                                            oof.data(), &best_lam, &cv_loss))
      << FLC_GetLastError();
  int64_t req = 0;
  ASSERT_EQ(0, FLC_RFFKernelToBytes(2, nc, ncol, n_rff, mu.data(), inv_sd.data(), W.data(), b.data(), w.data(),
                                    nullptr, 0, 0.0, 0, &req, nullptr));
  std::vector<uint8_t> mc_bytes(static_cast<size_t>(req));
  ASSERT_EQ(0, FLC_RFFKernelToBytes(2, nc, ncol, n_rff, mu.data(), inv_sd.data(), W.data(), b.data(), w.data(),
                                    nullptr, 0, 0.0, req, &req, mc_bytes.data()));
  int32_t rt_task = -1, rt_nc = 0;
  ASSERT_EQ(0, FLC_RFFKernelFromBytesInfo(mc_bytes.data(), req, &rt_task, &rt_nc, nullptr, nullptr, nullptr, nullptr));
  EXPECT_EQ(rt_task, 2);
  EXPECT_EQ(rt_nc, nc);
  std::vector<double> r_mu(ncol), r_isd(ncol), r_W(static_cast<size_t>(n_rff) * ncol), r_b(n_rff), r_w(nc * P);
  ASSERT_EQ(0, FLC_RFFKernelFromBytes(mc_bytes.data(), req, r_mu.data(), r_isd.data(), r_W.data(), r_b.data(),
                                      r_w.data(), nullptr));
  EXPECT_EQ(r_w, w);
}

TEST(CompositeBoosting, HybridAdditiveRegressionAllTermsRoundTripAndAutoCompress) {
  const int32_t n_tr = 240, n_te = 64, ncol = 6;
  std::mt19937 rng(11362);
  std::normal_distribution<float> norm_dist(0.0f, 1.0f);
  std::vector<float> x_tr(static_cast<size_t>(n_tr) * ncol);
  std::vector<float> x_te(static_cast<size_t>(n_te) * ncol);
  std::vector<float> y_pos(n_tr), y_log1p(n_tr);
  std::vector<double> y_d(n_tr);
  std::vector<int32_t> fids(n_tr);
  for (int32_t r = 0; r < n_tr; ++r) {
    fids[r] = r % 3;
    float* row = x_tr.data() + static_cast<size_t>(r) * ncol;
    for (int32_t c = 0; c < 4; ++c) row[c] = norm_dist(rng);
    row[4] = static_cast<float>(r % 4);
    row[5] = static_cast<float>((r * 3) % 5);
    const double z = 0.8 * row[0] - 0.6 * row[1] + 0.4 * row[2] * row[3] + 0.2 * row[4];
    const double yp = std::exp(std::clamp(0.45 * z, -2.0, 2.5));
    y_pos[r] = static_cast<float>(yp);
    y_log1p[r] = static_cast<float>(std::log1p(yp));
    y_d[r] = yp;
  }
  for (int32_t r = 0; r < n_te; ++r) {
    float* row = x_te.data() + static_cast<size_t>(r) * ncol;
    for (int32_t c = 0; c < 4; ++c) row[c] = norm_dist(rng);
    row[4] = static_cast<float>(r % 4);
    row[5] = static_cast<float>((r * 3) % 5);
  }
  // Inject NaNs and extreme values into test rows to verify exact NaN/clip handling.
  x_te[0 * ncol + 1] = std::numeric_limits<float>::quiet_NaN();
  x_te[1 * ncol + 4] = std::numeric_limits<float>::quiet_NaN();
  x_te[2 * ncol + 0] = 50.0f;
  x_te[3 * ncol + 0] = -50.0f;

  DatasetHandle ds_p = MakeDenseDataset(x_tr, n_tr, ncol, y_pos, "max_bin=63 verbosity=-1");
  DatasetHandle ds_l = MakeDenseDataset(x_tr, n_tr, ncol, y_pos, "linear_tree=true max_bin=63 verbosity=-1");
  DatasetHandle ds_log = MakeDenseDataset(x_tr, n_tr, ncol, y_log1p, "max_bin=63 verbosity=-1");
  BoosterHandle b_p = TrainBooster(ds_p, "objective=regression num_leaves=7 learning_rate=0.05 verbosity=-1", 10);
  BoosterHandle b_lin = TrainBooster(
      ds_l, "objective=regression linear_tree=true linear_lambda=0.2 num_leaves=6 min_data_in_leaf=15 verbosity=-1", 6);
  BoosterHandle b_log1 = TrainBooster(ds_log, "objective=regression num_leaves=7 learning_rate=0.06 verbosity=-1", 8);
  BoosterHandle b_log2 = TrainBooster(ds_log, "objective=regression num_leaves=5 learning_rate=0.08 verbosity=-1", 6);

  // Fit RFF on numeric cols [0, 1, 2, 3].
  const int32_t d_num = 4, n_rff = 24, P = 1 + d_num + n_rff;
  std::vector<float> x_tr_num(static_cast<size_t>(n_tr) * d_num);
  std::vector<float> x_te_num(static_cast<size_t>(n_te) * d_num);
  std::vector<int32_t> x_tr_cat(static_cast<size_t>(n_tr) * 2);
  std::vector<int32_t> x_te_cat(static_cast<size_t>(n_te) * 2);
  for (int32_t r = 0; r < n_tr; ++r) {
    for (int32_t j = 0; j < d_num; ++j) x_tr_num[r * d_num + j] = x_tr[r * ncol + j];
    x_tr_cat[r * 2 + 0] = static_cast<int32_t>(x_tr[r * ncol + 4]);
    x_tr_cat[r * 2 + 1] = static_cast<int32_t>(x_tr[r * ncol + 5]);
  }
  for (int32_t r = 0; r < n_te; ++r) {
    for (int32_t j = 0; j < d_num; ++j) x_te_num[r * d_num + j] = x_te[r * ncol + j];
    const float c0 = x_te[r * ncol + 4], c1 = x_te[r * ncol + 5];
    x_te_cat[r * 2 + 0] = std::isfinite(c0) ? static_cast<int32_t>(std::rint(c0)) : -1;
    x_te_cat[r * 2 + 1] = std::isfinite(c1) ? static_cast<int32_t>(std::rint(c1)) : -1;
  }

  std::vector<double> r_mu(d_num), r_isd(d_num), r_W(static_cast<size_t>(n_rff) * d_num), r_b(n_rff), r_w(P), r_oof(n_tr);
  double r_lam = 0.0, r_loss = 0.0;
  ASSERT_EQ(0, FLC_RFFKernelFitCV(x_tr_num.data(), n_tr, d_num, y_d.data(), nullptr, fids.data(), 0, n_rff, 77,
                                  0, nullptr, 20, 1, r_mu.data(), r_isd.data(), r_W.data(), r_b.data(), r_w.data(),
                                  r_oof.data(), &r_lam, &r_loss))
      << FLC_GetLastError();
  int64_t rff_len = 0;
  ASSERT_EQ(0, FLC_RFFKernelToBytes(0, 1, d_num, n_rff, r_mu.data(), r_isd.data(), r_W.data(), r_b.data(), r_w.data(),
                                    nullptr, 0, 0.0, 0, &rff_len, nullptr));
  std::vector<uint8_t> rff_bytes(static_cast<size_t>(rff_len));
  ASSERT_EQ(0, FLC_RFFKernelToBytes(0, 1, d_num, n_rff, r_mu.data(), r_isd.data(), r_W.data(), r_b.data(), r_w.data(),
                                    nullptr, 0, 0.0, rff_len, &rff_len, rff_bytes.data()));

  // Fit 2 NeuralTabularModels (numeric + categorical).
  NeuralTabularHandle nt1 = nullptr, nt2 = nullptr;
  std::vector<double> nt_oof(n_tr);
  double nt_loss = 0.0;
  ASSERT_EQ(0, FLC_NeuralTabularFitCV(x_tr_num.data(), n_tr, d_num, x_tr_cat.data(), 2, y_d.data(), fids.data(),
                                      0, 1, 2, 32, 12, 5, 3e-3f, 1e-3f, 0.05f, 101, 0, 1,
                                      nt_oof.data(), &nt_loss, &nt1))
      << FLC_GetLastError();
  ASSERT_EQ(0, FLC_NeuralTabularFitCV(x_tr_num.data(), n_tr, d_num, x_tr_cat.data(), 2, y_d.data(), fids.data(),
                                      0, 1, 2, 24, 10, 5, 2e-3f, 1e-3f, 0.05f, 202, 0, 1,
                                      nt_oof.data(), &nt_loss, &nt2))
      << FLC_GetLastError();

  // Build hybrid composite combining ALL terms!
  const BoosterHandle log_hs[2] = {b_log1, b_log2};
  const double log_ws[2] = {0.22, 0.13};
  const double log_sm[2] = {1.08, 1.03};
  const double log_zlo[2] = {-1.0, -0.5};
  const double log_zhi[2] = {2.5, 2.0};
  const int32_t rff_cols[4] = {0, 1, 2, 3};
  const NeuralTabularHandle nt_hs[2] = {nt1, nt2};
  const double nt_ws[2] = {0.15, 0.10};
  const int32_t nt_num_idx[8] = {0, 1, 2, 3, 0, 1, 2, 3};
  const int32_t nt_num_off[3] = {0, 4, 8};
  const int32_t nt_cat_idx[4] = {4, 5, 4, 5};
  const int32_t nt_cat_off[3] = {0, 2, 4};
  const double lin_w = 0.25, lin_lo = -0.5, lin_hi = 4.0, rff_w = 0.18, s_int = 0.35;

  BoosterHandle hybrid = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreateCompositeHybrid(
      ncol, b_p, b_lin, lin_w, 1, lin_lo, lin_hi,
      log_hs, log_ws, log_sm, log_zlo, log_zhi, 2,
      rff_bytes.data(), rff_len, rff_w, rff_cols, 4,
      nt_hs, nt_ws, nullptr, nt_num_idx, nt_num_off, nt_cat_idx, nt_cat_off, 2,
      s_int, nullptr, 0, 1.0, 0, 1, "regression", &hybrid))
      << FLC_GetLastError();

  int is_comp = 0, kind = -1;
  ASSERT_EQ(0, FLC_BoosterIsComposite(hybrid, &is_comp, &kind));
  EXPECT_EQ(1, is_comp);
  EXPECT_EQ(2, kind);

  // Manual reference prediction.
  const auto p_prim = PredictDense(b_p, x_te, n_te, ncol, C_API_PREDICT_RAW_SCORE);
  const auto p_lin = PredictDense(b_lin, x_te, n_te, ncol, C_API_PREDICT_RAW_SCORE);
  const auto p_l1 = PredictDense(b_log1, x_te, n_te, ncol, C_API_PREDICT_RAW_SCORE);
  const auto p_l2 = PredictDense(b_log2, x_te, n_te, ncol, C_API_PREDICT_RAW_SCORE);
  std::vector<double> p_rff(n_te), p_nt1(n_te), p_nt2(n_te);
  ASSERT_EQ(0, FLC_RFFKernelPredict(x_te_num.data(), n_te, d_num, n_rff, r_mu.data(), r_isd.data(), r_W.data(),
                                    r_b.data(), r_w.data(), 1, p_rff.data()));
  ASSERT_EQ(0, FLC_NeuralTabularPredictEx(nt1, x_te_num.data(), n_te, d_num, x_te_cat.data(), 2, 0, 1, n_te, p_nt1.data()));
  ASSERT_EQ(0, FLC_NeuralTabularPredictEx(nt2, x_te_num.data(), n_te, d_num, x_te_cat.data(), 2, 0, 1, n_te, p_nt2.data()));

  const auto p_hyb = PredictDense(hybrid, x_te, n_te, ncol, C_API_PREDICT_NORMAL);
  for (int32_t r = 0; r < n_te; ++r) {
    const double exp_v = p_prim[r] + lin_w * std::clamp(p_lin[r], lin_lo, lin_hi) +
                         log_ws[0] * (std::exp(std::clamp(p_l1[r], log_zlo[0], log_zhi[0])) * log_sm[0] - 1.0) +
                         log_ws[1] * (std::exp(std::clamp(p_l2[r], log_zlo[1], log_zhi[1])) * log_sm[1] - 1.0) +
                         rff_w * p_rff[r] + nt_ws[0] * p_nt1[r] + nt_ws[1] * p_nt2[r] + s_int;
    EXPECT_NEAR(p_hyb[r], exp_v, 1e-10) << "row=" << r;
  }

  // FLCC v2 binary round-trip.
  const std::string bin = SaveToBinaryOwned(hybrid);
  ASSERT_GE(bin.size(), 112u);
  EXPECT_EQ(0, std::memcmp(bin.data(), "FLCC", 4));
  uint32_t ver = 0;
  std::memcpy(&ver, bin.data() + 4, 4);
  EXPECT_EQ(2u, ver);
  BoosterHandle rt_bin = LoadFromBinary(bin);
  const auto p_bin = PredictDense(rt_bin, x_te, n_te, ncol);
  for (int32_t r = 0; r < n_te; ++r) EXPECT_NEAR(p_bin[r], p_hyb[r], 1e-12);

  // Text v2 round-trip.
  const std::string txt = SaveToStringOwned(hybrid);
  EXPECT_NE(txt.find("version=2\n"), std::string::npos);
  EXPECT_NE(txt.find("kind=hybrid_additive\n"), std::string::npos);
  BoosterHandle rt_txt = LoadFromString(txt);
  const auto p_txt = PredictDense(rt_txt, x_te, n_te, ncol);
  for (int32_t r = 0; r < n_te; ++r) EXPECT_NEAR(p_txt[r], p_hyb[r], 1e-9);

  // AutoCompressor + .flca round-trip.
  AutoModelHandle ac = nullptr;
  double ct = 0.0;
  ASSERT_EQ(0, FLC_CompressAuto(hybrid, 1, 0, 1, 0, 1, -1, 128, 0, 0, 2.0, 1e-5, nullptr, 0, 0, &ac, &ct))
      << FLC_GetLastError();
  std::vector<double> p_ac(n_te);
  int used_dev = -1;
  int64_t ac_len = 0;
  ASSERT_EQ(0, FLC_AutoPredictFloat32(ac, x_te.data(), n_te, ncol, 0, 1, 0, 0, &used_dev, &ac_len, p_ac.data()))
      << FLC_GetLastError();
  for (int32_t r = 0; r < n_te; ++r) {
    EXPECT_NEAR(p_ac[r], p_hyb[r], 1e-5 * std::max(1.0, std::abs(p_hyb[r])));
  }
  char* flca_buf = nullptr;
  int64_t flca_len = 0;
  ASSERT_EQ(0, FLC_AutoSerializeOwned(ac, &flca_len, &flca_buf)) << FLC_GetLastError();
  AutoModelHandle ac_rt = nullptr;
  ASSERT_EQ(0, FLC_AutoDeserialize(flca_buf, flca_len, 0, &ac_rt)) << FLC_GetLastError();
  FLC_FreeOwnedBuffer(flca_buf);
  std::vector<double> p_ac_rt(n_te);
  ASSERT_EQ(0, FLC_AutoPredictFloat32(ac_rt, x_te.data(), n_te, ncol, 0, 1, 0, 0, &used_dev, &ac_len, p_ac_rt.data()));
  for (int32_t r = 0; r < n_te; ++r) EXPECT_NEAR(p_ac_rt[r], p_ac[r], 1e-12);

  FLC_AutoFree(ac_rt);
  FLC_AutoFree(ac);
  FLC_BoosterFree(rt_txt);
  FLC_BoosterFree(rt_bin);
  FLC_BoosterFree(hybrid);
  FLC_NeuralTabularFree(nt2);
  FLC_NeuralTabularFree(nt1);
  FLC_BoosterFree(b_log2);
  FLC_BoosterFree(b_log1);
  FLC_BoosterFree(b_lin);
  FLC_BoosterFree(b_p);
  FLC_DatasetFree(ds_log);
  FLC_DatasetFree(ds_l);
  FLC_DatasetFree(ds_p);
}

TEST(CompositeBoosting, HybridAdditiveBinaryAndMulticlassWithTemperature) {
  const int32_t n_tr = 210, n_te = 48, ncol = 4, n_rff = 20, nc = 3;
  std::mt19937 rng(11363);
  std::normal_distribution<float> norm_dist(0.0f, 1.0f);
  std::vector<float> x_tr(static_cast<size_t>(n_tr) * ncol), x_te(static_cast<size_t>(n_te) * ncol);
  std::vector<float> y_bf(n_tr), y_mcf(n_tr);
  std::vector<double> y_bd(n_tr), y_mcd(n_tr);
  std::vector<int32_t> fids(n_tr);
  for (int32_t r = 0; r < n_tr; ++r) {
    fids[r] = r % 3;
    for (int32_t c = 0; c < ncol; ++c) x_tr[r * ncol + c] = norm_dist(rng);
    const double z = 1.3 * x_tr[r * ncol + 0] - 0.9 * x_tr[r * ncol + 1] + 0.5 * x_tr[r * ncol + 2];
    y_bd[r] = (z > 0.1) ? 1.0 : 0.0;
    y_bf[r] = static_cast<float>(y_bd[r]);
    y_mcd[r] = (z < -0.5) ? 0.0 : ((z < 0.5) ? 1.0 : 2.0);
    y_mcf[r] = static_cast<float>(y_mcd[r]);
  }
  for (auto& v : x_te) v = norm_dist(rng);

  // 1) Binary hybrid with custom sigmoid + temperature scaling.
  DatasetHandle ds_b = MakeDenseDataset(x_tr, n_tr, ncol, y_bf, "max_bin=63 verbosity=-1");
  BoosterHandle b_bin = TrainBooster(ds_b, "objective=binary sigmoid=1.5 num_leaves=7 verbosity=-1", 8);
  const int32_t P = 1 + ncol + n_rff;
  std::vector<double> mu(ncol), isd(ncol), W(static_cast<size_t>(n_rff) * ncol), b(n_rff), w_b(P), oof_b(n_tr);
  ASSERT_EQ(0, FLC_RFFKernelFitCV(x_tr.data(), n_tr, ncol, y_bd.data(), nullptr, fids.data(), 1, n_rff, 55,
                                  0, nullptr, 20, 1, mu.data(), isd.data(), W.data(), b.data(), w_b.data(),
                                  oof_b.data(), nullptr, nullptr));
  int64_t rff_len = 0;
  ASSERT_EQ(0, FLC_RFFKernelToBytes(1, 1, ncol, n_rff, mu.data(), isd.data(), W.data(), b.data(), w_b.data(),
                                    nullptr, 0, 0.0, 0, &rff_len, nullptr));
  std::vector<uint8_t> rff_b(static_cast<size_t>(rff_len));
  ASSERT_EQ(0, FLC_RFFKernelToBytes(1, 1, ncol, n_rff, mu.data(), isd.data(), W.data(), b.data(), w_b.data(),
                                    nullptr, 0, 0.0, rff_len, &rff_len, rff_b.data()));

  NeuralTabularHandle nt_b = nullptr;
  ASSERT_EQ(0, FLC_NeuralTabularFitCV(x_tr.data(), n_tr, ncol, nullptr, 0, y_bd.data(), fids.data(),
                                      1, 1, 2, 24, 10, 5, 3e-3f, 1e-3f, 0.05f, 88, 0, 1,
                                      oof_b.data(), nullptr, &nt_b));
  const int32_t cols4[4] = {0, 1, 2, 3};
  const int32_t num_off[2] = {0, 4};
  const double nw_b[1] = {0.3};
  const double temp_b = 1.4;
  BoosterHandle hyb_b = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreateCompositeHybrid(
      ncol, b_bin, nullptr, 1.0, 0, 0.0, 0.0,
      nullptr, nullptr, nullptr, nullptr, nullptr, 0,
      rff_b.data(), rff_len, 0.4, cols4, 4,
      &nt_b, nw_b, nullptr, cols4, num_off, nullptr, nullptr, 1,
      -0.12, nullptr, 0, temp_b, 1, 1, "binary sigmoid:1.5", &hyb_b))
      << FLC_GetLastError();

  const auto rb_p = PredictDense(b_bin, x_te, n_te, ncol, C_API_PREDICT_RAW_SCORE);
  std::vector<double> rb_rff(n_te), rb_nt(n_te);
  ASSERT_EQ(0, FLC_RFFKernelPredict(x_te.data(), n_te, ncol, n_rff, mu.data(), isd.data(), W.data(), b.data(), w_b.data(), 1, rb_rff.data()));
  ASSERT_EQ(0, FLC_NeuralTabularPredictEx(nt_b, x_te.data(), n_te, ncol, nullptr, 0, 0, 1, n_te, rb_nt.data()));
  const auto hb_raw = PredictDense(hyb_b, x_te, n_te, ncol, C_API_PREDICT_RAW_SCORE);
  const auto hb_prob = PredictDense(hyb_b, x_te, n_te, ncol, C_API_PREDICT_NORMAL);
  for (int32_t r = 0; r < n_te; ++r) {
    const double exp_raw = rb_p[r] + 0.4 * rb_rff[r] + 0.3 * rb_nt[r] - 0.12;
    const double exp_prob = 1.0 / (1.0 + std::exp(-1.5 * (exp_raw / temp_b)));
    EXPECT_NEAR(hb_raw[r], exp_raw, 1e-11);
    EXPECT_NEAR(hb_prob[r], exp_prob, 1e-11);
  }
  BoosterHandle hyb_b_rt = LoadFromBinary(SaveToBinaryOwned(hyb_b));
  const auto hb_rt_prob = PredictDense(hyb_b_rt, x_te, n_te, ncol, C_API_PREDICT_NORMAL);
  for (int32_t r = 0; r < n_te; ++r) EXPECT_NEAR(hb_rt_prob[r], hb_prob[r], 1e-12);

  // 2) Multiclass hybrid (no GBDT primary — pure RFF + Neural + class_intercepts + temperature!).
  std::vector<double> w_mc(nc * P), oof_mc(n_tr * nc);
  ASSERT_EQ(0, FLC_RFFKernelFitCVMulticlass(x_tr.data(), n_tr, ncol, y_mcd.data(), nullptr, fids.data(), nc, n_rff, 66,
                                            0, nullptr, 25, 1, mu.data(), isd.data(), W.data(), b.data(), w_mc.data(),
                                            oof_mc.data(), nullptr, nullptr));
  int64_t rff_mc_len = 0;
  ASSERT_EQ(0, FLC_RFFKernelToBytes(2, nc, ncol, n_rff, mu.data(), isd.data(), W.data(), b.data(), w_mc.data(),
                                    nullptr, 0, 0.0, 0, &rff_mc_len, nullptr));
  std::vector<uint8_t> rff_mc(static_cast<size_t>(rff_mc_len));
  ASSERT_EQ(0, FLC_RFFKernelToBytes(2, nc, ncol, n_rff, mu.data(), isd.data(), W.data(), b.data(), w_mc.data(),
                                    nullptr, 0, 0.0, rff_mc_len, &rff_mc_len, rff_mc.data()));
  NeuralTabularHandle nt_mc = nullptr;
  ASSERT_EQ(0, FLC_NeuralTabularFitCV(x_tr.data(), n_tr, ncol, nullptr, 0, y_mcd.data(), fids.data(),
                                      2, nc, 2, 24, 10, 5, 3e-3f, 1e-3f, 0.05f, 99, 0, 1,
                                      oof_mc.data(), nullptr, &nt_mc));
  const double ci[3] = {0.2, -0.35, 0.15};
  const double nw_mc[1] = {0.45};
  const double temp_mc = 1.7;
  BoosterHandle hyb_mc = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreateCompositeHybrid(
      ncol, nullptr, nullptr, 1.0, 0, 0.0, 0.0,
      nullptr, nullptr, nullptr, nullptr, nullptr, 0,
      rff_mc.data(), rff_mc_len, 0.55, cols4, 4,
      &nt_mc, nw_mc, nullptr, cols4, num_off, nullptr, nullptr, 1,
      0.0, ci, nc, temp_mc, 0, nc, nullptr, &hyb_mc))
      << FLC_GetLastError();

  std::vector<double> rmc_rff(n_te * nc), rmc_nt(n_te * nc);
  ASSERT_EQ(0, FLC_RFFKernelPredictMulticlass(x_te.data(), n_te, ncol, nc, n_rff, mu.data(), isd.data(), W.data(),
                                              b.data(), w_mc.data(), 1, rmc_rff.data()));
  ASSERT_EQ(0, FLC_NeuralTabularPredictEx(nt_mc, x_te.data(), n_te, ncol, nullptr, 0, 0, 1, n_te * nc, rmc_nt.data()));
  const auto hmc_raw = PredictDense(hyb_mc, x_te, n_te, ncol, C_API_PREDICT_RAW_SCORE);
  const auto hmc_prob = PredictDense(hyb_mc, x_te, n_te, ncol, C_API_PREDICT_NORMAL);
  for (int32_t r = 0; r < n_te; ++r) {
    double zt[3];
    double mx = -1e300;
    for (int c = 0; c < nc; ++c) {
      const double raw_c = 0.55 * rmc_rff[r * nc + c] + 0.45 * rmc_nt[r * nc + c] + ci[c];
      EXPECT_NEAR(hmc_raw[r * nc + c], raw_c, 1e-11);
      zt[c] = raw_c / temp_mc;
      mx = std::max(mx, zt[c]);
    }
    double se = 0.0;
    for (int c = 0; c < nc; ++c) se += std::exp(zt[c] - mx);
    for (int c = 0; c < nc; ++c) {
      EXPECT_NEAR(hmc_prob[r * nc + c], std::exp(zt[c] - mx) / se, 1e-11);
    }
  }
  BoosterHandle hyb_mc_bin = LoadFromBinary(SaveToBinaryOwned(hyb_mc));
  BoosterHandle hyb_mc_txt = LoadFromString(SaveToStringOwned(hyb_mc));
  const auto hmc_bin_p = PredictDense(hyb_mc_bin, x_te, n_te, ncol, C_API_PREDICT_NORMAL);
  const auto hmc_txt_p = PredictDense(hyb_mc_txt, x_te, n_te, ncol, C_API_PREDICT_NORMAL);
  for (int32_t i = 0; i < n_te * nc; ++i) {
    EXPECT_NEAR(hmc_bin_p[i], hmc_prob[i], 1e-12);
    EXPECT_NEAR(hmc_txt_p[i], hmc_prob[i], 1e-9);
  }

  FLC_BoosterFree(hyb_mc_txt);
  FLC_BoosterFree(hyb_mc_bin);
  FLC_BoosterFree(hyb_mc);
  FLC_NeuralTabularFree(nt_mc);
  FLC_BoosterFree(hyb_b_rt);
  FLC_BoosterFree(hyb_b);
  FLC_NeuralTabularFree(nt_b);
  FLC_BoosterFree(b_bin);
  FLC_DatasetFree(ds_b);
}

TEST(CompositeBoosting, HybridFlccV2CorruptSecurityAndV1Compat) {
  const int32_t n_tr = 180, n_te = 20, ncol = 4;
  std::vector<float> x_tr, y_reg, y_bin, y_pois, x_te, yr2, yb2, yp2;
  MakeSyntheticData(n_tr, ncol, 11364, &x_tr, &y_reg, &y_bin, &y_pois);
  MakeSyntheticData(n_te, ncol, 11365, &x_te, &yr2, &yb2, &yp2);

  DatasetHandle ds = MakeDenseDataset(x_tr, n_tr, ncol, y_reg, "max_bin=63 verbosity=-1");
  BoosterHandle b1 = TrainBooster(ds, "objective=regression num_leaves=6 verbosity=-1", 6);
  BoosterHandle b2 = TrainBooster(ds, "objective=regression num_leaves=5 verbosity=-1", 4);

  // 1) FLCC v1 backward compatibility: AdditiveResidual emits version=1 and loads cleanly.
  BoosterHandle v1_comp = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreateCompositeAdditive(b1, b2, 1, -1.0, 1.0, 0.0, "regression", &v1_comp));
  const std::string v1_bin = SaveToBinaryOwned(v1_comp);
  uint32_t v1_ver = 0;
  std::memcpy(&v1_ver, v1_bin.data() + 4, 4);
  EXPECT_EQ(1u, v1_ver);
  BoosterHandle v1_rt = LoadFromBinary(v1_bin);
  const auto p_v1 = PredictDense(v1_comp, x_te, n_te, ncol);
  const auto p_v1_rt = PredictDense(v1_rt, x_te, n_te, ncol);
  for (int32_t i = 0; i < n_te; ++i) EXPECT_DOUBLE_EQ(p_v1[i], p_v1_rt[i]);

  // 2) FLCC v2 hybrid: test pandas_categorical trailer tolerated AFTER total_payload_bytes,
  //    while corruptions INSIDE FLCC v2 fail cleanly.
  const double log_w[1] = {0.5}, log_sm[1] = {1.05}, log_lo[1] = {-2.0}, log_hi[1] = {3.0};
  BoosterHandle v2_comp = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreateCompositeHybrid(
      ncol, b1, nullptr, 1.0, 0, 0.0, 0.0,
      &b2, log_w, log_sm, log_lo, log_hi, 1,
      nullptr, 0, 0.0, nullptr, 0,
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
      0.1, nullptr, 0, 1.0, 0, 1, "regression", &v2_comp))
      << FLC_GetLastError();
  const std::string v2_bin = SaveToBinaryOwned(v2_comp);
  const std::string v2_txt = SaveToStringOwned(v2_comp);

  // Trailing pandas_categorical after total_payload_bytes is allowed (just like FALB/FLCC v1).
  std::string v2_with_trailer = v2_bin + "\npandas_categorical:[]\n";
  BoosterHandle v2_trailer_rt = LoadFromBinary(v2_with_trailer);
  EXPECT_NE(nullptr, v2_trailer_rt);
  FLC_BoosterFree(v2_trailer_rt);

  auto expect_bad_bin = [](const std::string& buf) {
    BoosterHandle bad = nullptr;
    int n_iter = 0;
    EXPECT_NE(0, FLC_BoosterCreateFromBinary(buf.data(), static_cast<int64_t>(buf.size()), &n_iter, &bad));
    EXPECT_EQ(nullptr, bad);
  };
  auto expect_bad_txt = [](const std::string& s) {
    BoosterHandle bad = nullptr;
    int n_iter = 0;
    EXPECT_NE(0, FLC_BoosterLoadModelFromString(s.c_str(), &n_iter, &bad));
    EXPECT_EQ(nullptr, bad);
  };

  // Truncations at multiple offsets.
  for (size_t cut : {size_t(4), size_t(12), size_t(60), size_t(111), v2_bin.size() / 2, v2_bin.size() - 1}) {
    expect_bad_bin(v2_bin.substr(0, cut));
  }
  // Bad version (99).
  {
    std::string bad = v2_bin;
    uint32_t bad_v = 99;
    std::memcpy(&bad[4], &bad_v, 4);
    expect_bad_bin(bad);
  }
  // Inflated total_payload_bytes past buffer end.
  {
    std::string bad = v2_bin;
    uint64_t huge = static_cast<uint64_t>(v2_bin.size()) + 1024;
    std::memcpy(&bad[8], &huge, 8);
    expect_bad_bin(bad);
  }
  // Inflated total_payload_bytes with unconsumed trailing bytes inside payload.
  {
    std::string bad = v2_bin + std::string(16, '\x00');
    uint64_t new_tot = static_cast<uint64_t>(bad.size());
    std::memcpy(&bad[8], &new_tot, 8);
    expect_bad_bin(bad);
  }
  // Huge num_raw_features (OOM guard).
  {
    std::string bad = v2_bin;
    int32_t huge_f = 0x70000000;
    std::memcpy(&bad[20], &huge_f, 4);
    expect_bad_bin(bad);
  }
  // Non-zero reserved bits.
  {
    std::string bad = v2_bin;
    uint16_t bad_res = 1;
    std::memcpy(&bad[30], &bad_res, 2);
    expect_bad_bin(bad);
  }
  // Non-positive temperature (0.0).
  {
    std::string bad = v2_bin;
    double bad_t = 0.0;
    std::memcpy(&bad[64], &bad_t, 8);
    expect_bad_bin(bad);
  }
  // Corrupt text v2 truncations & bad footer.
  expect_bad_txt(v2_txt.substr(0, v2_txt.size() / 2));
  expect_bad_txt(v2_txt.substr(0, v2_txt.size() - 10));

  FLC_BoosterFree(v2_comp);
  FLC_BoosterFree(v1_rt);
  FLC_BoosterFree(v1_comp);
  FLC_BoosterFree(b2);
  FLC_BoosterFree(b1);
  FLC_DatasetFree(ds);
}

TEST(CompositeBoosting, HybridReviewRegressionsBoundsTinyInputsGroupsCorruptPayloads) {
  const int32_t n_tr = 180, n_te = 24, ncol = 4, n_rff = 16;
  std::mt19937 rng(11369);
  std::normal_distribution<float> norm_dist(0.0f, 1.0f);
  std::vector<float> x_tr(static_cast<size_t>(n_tr) * ncol), x_te(static_cast<size_t>(n_te) * ncol);
  std::vector<float> y_mc(n_tr);
  std::vector<double> y_reg_d(n_tr);
  std::vector<int32_t> fids(n_tr);
  for (int32_t r = 0; r < n_tr; ++r) {
    fids[r] = r % 3;
    for (int32_t c = 0; c < ncol; ++c) x_tr[r * ncol + c] = norm_dist(rng) * 1e-36f;
    y_reg_d[r] = (x_tr[r * ncol + 0] > 0.0f ? 1.5 : -1.5) + 0.1 * norm_dist(rng);
    y_mc[r] = (r % 10 < 7) ? 0.0f : ((r % 10 < 9) ? 1.0f : 2.0f);  // 70/20/10 imbalanced 3-class
  }
  for (int32_t r = 0; r < n_te; ++r) {
    for (int32_t c = 0; c < ncol; ++c) x_te[r * ncol + c] = norm_dist(rng) * 1e-36f;
  }

  // 1) num_classes > 64 must be rejected at creation time (guaranteed round-trip loadability).
  BoosterHandle bad_cls = nullptr;
  EXPECT_NE(0, FLC_BoosterCreateCompositeHybrid(
      ncol, nullptr, nullptr, 1.0, 0, 0.0, 0.0,
      nullptr, nullptr, nullptr, nullptr, nullptr, 0,
      nullptr, 0, 0.0, nullptr, 0,
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
      0.0, nullptr, 0, 1.0, 0, 65, nullptr, &bad_cls));
  EXPECT_EQ(nullptr, bad_cls);

  // 2) Hand-constructed FLCC v1 binary buffer (independent of current writer) loads cleanly.
  DatasetHandle ds_mc = MakeDenseDataset(x_tr, n_tr, ncol, y_mc, "max_bin=63 verbosity=-1");
  BoosterHandle b_mc = TrainBooster(ds_mc, "objective=multiclass num_class=3 num_leaves=4 verbosity=-1", 4);
  const std::string falb_mc = SaveToBinaryOwned(b_mc);
  {
    std::string raw_v1;
    auto push_pod = [&](auto v) {
      const char* p = reinterpret_cast<const char*>(&v);
      raw_v1.append(p, sizeof(v));
    };
    const std::string obj = "multiclass num_class:3";
    raw_v1.append("FLCC", 4);
    push_pod(static_cast<uint32_t>(1u));   // version = 1
    push_pod(static_cast<uint32_t>(0u));   // kind = kAdditiveResidual
    push_pod(static_cast<int32_t>(ncol));
    push_pod(static_cast<int32_t>(3));
    push_pod(static_cast<uint8_t>(0u));
    push_pod(static_cast<uint8_t>(0u));
    push_pod(static_cast<uint16_t>(0u));
    push_pod(0.0); push_pod(0.0); push_pod(0.0); push_pod(1.0); push_pod(0.0);
    push_pod(static_cast<uint32_t>(obj.size()));
    push_pod(static_cast<uint32_t>(0u));
    push_pod(static_cast<uint32_t>(0u));
    push_pod(static_cast<uint64_t>(0u));
    push_pod(static_cast<uint64_t>(falb_mc.size()));
    raw_v1.append(obj);
    raw_v1.append(falb_mc);
    ASSERT_EQ(92u + obj.size() + falb_mc.size(), raw_v1.size());
    BoosterHandle v1_loaded = LoadFromBinary(raw_v1);
    const auto p_ref = PredictDense(b_mc, x_te, n_te, ncol);
    const auto p_v1 = PredictDense(v1_loaded, x_te, n_te, ncol);
    for (size_t i = 0; i < p_ref.size(); ++i) EXPECT_NEAR(p_v1[i], p_ref[i], 1e-12);
    FLC_BoosterFree(v1_loaded);
  }

  // 3) Multiclass per-class bounds: upper_bound >= max(raw_margin), lower_bound <= min(raw_margin).
  BoosterHandle hyb_mc_only = nullptr;
  const double mc_ci[3] = {0.1, -0.2, 0.05};
  ASSERT_EQ(0, FLC_BoosterCreateCompositeHybrid(
      ncol, b_mc, nullptr, 1.0, 0, 0.0, 0.0,
      nullptr, nullptr, nullptr, nullptr, nullptr, 0,
      nullptr, 0, 0.0, nullptr, 0,
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
      0.0, mc_ci, 3, 1.0, 0, 3, nullptr, &hyb_mc_only))
      << FLC_GetLastError();
  const auto mc_raw = PredictDense(hyb_mc_only, x_te, n_te, ncol, C_API_PREDICT_RAW_SCORE);
  double obs_lo = mc_raw[0], obs_hi = mc_raw[0];
  for (double v : mc_raw) {
    obs_lo = std::min(obs_lo, v);
    obs_hi = std::max(obs_hi, v);
  }
  double ub = 0.0, lb = 0.0;
  ASSERT_EQ(0, FLC_BoosterGetUpperBoundValue(hyb_mc_only, &ub));
  ASSERT_EQ(0, FLC_BoosterGetLowerBoundValue(hyb_mc_only, &lb));
  EXPECT_GE(ub, obs_hi - 1e-9);
  EXPECT_LE(lb, obs_lo + 1e-9);
  // DumpModel returns valid JSON containing "hybrid_additive".
  char* dump_s = nullptr;
  int64_t dump_len = 0;
  ASSERT_EQ(0, FLC_BoosterDumpModelOwned(hyb_mc_only, 0, -1, 0, &dump_len, &dump_s));
  EXPECT_NE(std::string(dump_s, static_cast<size_t>(dump_len)).find("hybrid_additive"), std::string::npos);
  FLC_FreeOwnedBuffer(dump_s);
  FLC_BoosterFree(hyb_mc_only);

  // 4) Tiny float32 (1e-36) numeric inputs preserved for neural terms + native neural_group_ids allocation
  //    + AutoCompressor compressed_size_bytes accounts for retained neural/RFF payload bytes + corrupt RFF/neural/base64 rejection.
  NeuralTabularHandle nt1 = nullptr, nt2 = nullptr;
  std::vector<double> nt_oof(n_tr);
  ASSERT_EQ(0, FLC_NeuralTabularFitCV(x_tr.data(), n_tr, ncol, nullptr, 0, y_reg_d.data(), fids.data(),
                                      0, 1, 2, 24, 15, 5, 3e-3f, 1e-3f, 0.05f, 301, 0, 1,
                                      nt_oof.data(), nullptr, &nt1));
  ASSERT_EQ(0, FLC_NeuralTabularFitCV(x_tr.data(), n_tr, ncol, nullptr, 0, y_reg_d.data(), fids.data(),
                                      0, 1, 2, 24, 15, 5, 3e-3f, 1e-3f, 0.05f, 302, 0, 1,
                                      nt_oof.data(), nullptr, &nt2));
  const int32_t P = 1 + ncol + n_rff;
  std::vector<double> r_mu(ncol), r_isd(ncol), r_W(static_cast<size_t>(n_rff) * ncol), r_b(n_rff), r_w(P), r_oof(n_tr);
  ASSERT_EQ(0, FLC_RFFKernelFitCV(x_tr.data(), n_tr, ncol, y_reg_d.data(), nullptr, fids.data(), 0, n_rff, 303,
                                  0, nullptr, 20, 1, r_mu.data(), r_isd.data(), r_W.data(), r_b.data(), r_w.data(),
                                  r_oof.data(), nullptr, nullptr));
  int64_t rff_len = 0;
  ASSERT_EQ(0, FLC_RFFKernelToBytes(0, 1, ncol, n_rff, r_mu.data(), r_isd.data(), r_W.data(), r_b.data(), r_w.data(),
                                    nullptr, 0, 0.0, 0, &rff_len, nullptr));
  std::vector<uint8_t> rff_bytes(static_cast<size_t>(rff_len));
  ASSERT_EQ(0, FLC_RFFKernelToBytes(0, 1, ncol, n_rff, r_mu.data(), r_isd.data(), r_W.data(), r_b.data(), r_w.data(),
                                    nullptr, 0, 0.0, rff_len, &rff_len, rff_bytes.data()));

  // Both neural models share group_id=0 with family weight 0.8 => each gets 0.4 natively in C++.
  const NeuralTabularHandle nt_hs[2] = {nt1, nt2};
  const double nt_ws[2] = {0.8, 0.8};
  const int32_t nt_gids[2] = {0, 0};
  const int32_t nt_num_idx[8] = {0, 1, 2, 3, 0, 1, 2, 3};
  const int32_t nt_num_off[3] = {0, 4, 8};
  const int32_t rff_cols[4] = {0, 1, 2, 3};
  BoosterHandle hyb_tiny = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreateCompositeHybrid(
      ncol, nullptr, nullptr, 1.0, 0, 0.0, 0.0,
      nullptr, nullptr, nullptr, nullptr, nullptr, 0,
      rff_bytes.data(), rff_len, 0.2, rff_cols, 4,
      nt_hs, nt_ws, nt_gids, nt_num_idx, nt_num_off, nullptr, nullptr, 2,
      0.0, nullptr, 0, 1.0, 0, 1, "regression", &hyb_tiny))
      << FLC_GetLastError();

  std::vector<double> p_nt1(n_te), p_nt2(n_te), p_rff(n_te);
  ASSERT_EQ(0, FLC_NeuralTabularPredictEx(nt1, x_te.data(), n_te, ncol, nullptr, 0, 0, 1, n_te, p_nt1.data()));
  ASSERT_EQ(0, FLC_NeuralTabularPredictEx(nt2, x_te.data(), n_te, ncol, nullptr, 0, 0, 1, n_te, p_nt2.data()));
  ASSERT_EQ(0, FLC_RFFKernelPredict(x_te.data(), n_te, ncol, n_rff, r_mu.data(), r_isd.data(), r_W.data(),
                                    r_b.data(), r_w.data(), 1, p_rff.data()));
  const auto p_hyb = PredictDense(hyb_tiny, x_te, n_te, ncol);
  for (int32_t r = 0; r < n_te; ++r) {
    EXPECT_NEAR(p_hyb[r], 0.2 * p_rff[r] + 0.4 * p_nt1[r] + 0.4 * p_nt2[r], 1e-10) << "row=" << r;
  }

  // Single-row prediction parity.
  int64_t one_len = 0;
  double one_pred = 0.0;
  ASSERT_EQ(0, FLC_BoosterPredictForMatSingleRow(hyb_tiny, x_te.data(), C_API_DTYPE_FLOAT32, ncol, 1,
                                                 C_API_PREDICT_NORMAL, 0, -1, "", &one_len, &one_pred));
  EXPECT_EQ(1, one_len);
  EXPECT_NEAR(one_pred, p_hyb[0], 1e-11);

  // AutoCompressor compressed_size_bytes must include retained RFF + neural payloads!
  int64_t nt1_len = 0;
  ASSERT_EQ(0, FLC_NeuralTabularToBytes(nt1, 0, &nt1_len, nullptr));
  AutoModelHandle ac = nullptr;
  double ct = 0.0;
  ASSERT_EQ(0, FLC_CompressAuto(hyb_tiny, 1, 0, 1, 0, 1, -1, 128, 0, 0, 2.0, 1e-5, nullptr, 0, 0, &ac, &ct));
  char* plan_s = nullptr;
  int64_t plan_len = 0;
  ASSERT_EQ(0, FLC_AutoGetPlanJsonOwned(ac, &plan_len, &plan_s));
  const std::string plan(plan_s, static_cast<size_t>(plan_len));
  FLC_FreeOwnedBuffer(plan_s);
  const auto cs_pos = plan.find("\"compressed_size_bytes\":");
  ASSERT_NE(cs_pos, std::string::npos);
  const int64_t comp_bytes = std::stoll(plan.substr(cs_pos + 24));
  EXPECT_GE(comp_bytes, rff_len + nt1_len);
  FLC_AutoFree(ac);

  // Corrupt RFF/Neural binary payloads & bad Base64 in text v2 must be rejected cleanly.
  const std::string bin_rn = SaveToBinaryOwned(hyb_tiny);
  const std::string txt_rn = SaveToStringOwned(hyb_tiny);
  auto expect_bad_bin = [](const std::string& buf) {
    BoosterHandle bad = nullptr;
    int n_iter = 0;
    EXPECT_NE(0, FLC_BoosterCreateFromBinary(buf.data(), static_cast<int64_t>(buf.size()), &n_iter, &bad));
    EXPECT_EQ(nullptr, bad);
  };
  auto expect_bad_txt = [](const std::string& s) {
    BoosterHandle bad = nullptr;
    int n_iter = 0;
    EXPECT_NE(0, FLC_BoosterLoadModelFromString(s.c_str(), &n_iter, &bad));
    EXPECT_EQ(nullptr, bad);
  };
  // Flip magic inside embedded FLRF and FLNT payloads.
  const size_t flrf_pos = bin_rn.find("FLRF");
  ASSERT_NE(flrf_pos, std::string::npos);
  {
    std::string bad = bin_rn;
    bad[flrf_pos] = 'X';
    expect_bad_bin(bad);
  }
  const size_t flnt_pos = bin_rn.find("FLNT");
  ASSERT_NE(flnt_pos, std::string::npos);
  {
    std::string bad = bin_rn;
    bad[flnt_pos] = 'X';
    expect_bad_bin(bad);
  }
  // Corrupt Base64 inside rff_b64_len payload in text v2.
  const size_t rff_b64_hdr = txt_rn.find("rff_b64_len=");
  ASSERT_NE(rff_b64_hdr, std::string::npos);
  const size_t rff_b64_nl = txt_rn.find('\n', rff_b64_hdr);
  ASSERT_NE(rff_b64_nl, std::string::npos);
  {
    std::string bad_txt = txt_rn;
    bad_txt[rff_b64_nl + 1] = '!';  // invalid base64 char
    expect_bad_txt(bad_txt);
  }

  // Out-of-bounds RFF col_indices rejected at creation time.
  const int32_t bad_rff_cols[4] = {0, 1, 2, 99};
  BoosterHandle bad_col = nullptr;
  EXPECT_NE(0, FLC_BoosterCreateCompositeHybrid(
      ncol, nullptr, nullptr, 1.0, 0, 0.0, 0.0,
      nullptr, nullptr, nullptr, nullptr, nullptr, 0,
      rff_bytes.data(), rff_len, 1.0, bad_rff_cols, 4,
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
      0.0, nullptr, 0, 1.0, 0, 1, "regression", &bad_col));
  EXPECT_EQ(nullptr, bad_col);

  FLC_BoosterFree(hyb_tiny);
  FLC_NeuralTabularFree(nt2);
  FLC_NeuralTabularFree(nt1);
  FLC_BoosterFree(b_mc);
  FLC_DatasetFree(ds_mc);
}

TEST(CompositeBoosting, ContributionsAddUpAndForestIsScaledToItsAverage) {
  const int32_t nrow = 300, ncol = 5, rounds = 4;
  std::vector<float> x, y_reg, y_bin, y_pois;
  MakeSyntheticData(nrow, ncol, 11, &x, &y_reg, &y_bin, &y_pois);
  const char* gbdt = "objective=regression device_type=cpu num_leaves=8 min_data_in_leaf=5 verbosity=-1";
  const char* forest =
      "objective=regression boosting=rf bagging_freq=1 bagging_fraction=0.6 device_type=cpu num_leaves=8 verbosity=-1";
  DatasetHandle ds = MakeDenseDataset(x, nrow, ncol, y_reg, gbdt);
  BoosterHandle first = TrainBooster(ds, gbdt, rounds);
  BoosterHandle second = TrainBooster(ds, forest, rounds);

  const size_t stride = static_cast<size_t>(ncol) + 1;
  auto row_sum = [&](const std::vector<double>& contrib, int32_t row) {
    double sum = 0.0;
    for (size_t j = 0; j < stride; ++j) sum += contrib[static_cast<size_t>(row) * stride + j];
    return sum;
  };

  // a random forest's contributions are divided by its number of trees
  const std::vector<double> contrib = PredictDense(second, x, nrow, ncol, C_API_PREDICT_CONTRIB);
  const std::vector<double> averaged = PredictDense(second, x, nrow, ncol, C_API_PREDICT_NORMAL);
  int64_t out_len = 0;
  ASSERT_EQ(0, FLC_BoosterContribToInput(second, contrib.data(), static_cast<int64_t>(contrib.size()), nrow, 0, -1,
                                         nullptr, 0, 0, &out_len, nullptr)) << FLC_GetLastError();
  ASSERT_EQ(out_len, static_cast<int64_t>(contrib.size()));
  std::vector<double> scaled(static_cast<size_t>(out_len));
  ASSERT_EQ(0, FLC_BoosterContribToInput(second, contrib.data(), static_cast<int64_t>(contrib.size()), nrow, 0, -1,
                                         nullptr, 0, out_len, &out_len, scaled.data())) << FLC_GetLastError();
  for (int32_t r = 0; r < nrow; ++r) {
    EXPECT_NEAR(row_sum(scaled, r), averaged[static_cast<size_t>(r)], 1e-10);
  }
  EXPECT_EQ(-1, FLC_BoosterContribToInput(second, contrib.data(), 7, nrow, 0, -1, nullptr, 0, out_len, &out_len,
                                          scaled.data()));
  EXPECT_EQ(-1, FLC_BoosterContribToInput(second, contrib.data(), static_cast<int64_t>(contrib.size()), nrow, 0, -1,
                                          nullptr, 0, out_len - 1, &out_len, scaled.data()));
  std::vector<double> in_place = contrib;
  EXPECT_EQ(-1, FLC_BoosterContribToInput(second, in_place.data(), static_cast<int64_t>(contrib.size()), nrow, 0, -1,
                                          nullptr, 0, out_len, &out_len, in_place.data()));

  // input columns the caller computed: 0 and 1 from its column 0, 2 from both, 3 and 4 from its column 1
  const int32_t sources[] = {0, 0, 0, 0, 0, 1, 1, 1, 1, 1};
  std::vector<double> own(static_cast<size_t>(nrow) * 3);
  ASSERT_EQ(0, FLC_BoosterContribToInput(second, contrib.data(), static_cast<int64_t>(contrib.size()), nrow, 0, -1,
                                         sources, 2, static_cast<int64_t>(own.size()), &out_len, own.data()))
      << FLC_GetLastError();
  for (int32_t r = 0; r < nrow; ++r) {
    const double* all = scaled.data() + static_cast<size_t>(r) * stride;
    EXPECT_NEAR(own[r * 3], all[0] + all[1] + 0.5 * all[2], 1e-12);
    EXPECT_NEAR(own[r * 3 + 1], 0.5 * all[2] + all[3] + all[4], 1e-12);
    EXPECT_EQ(own[r * 3 + 2], all[5]);
  }
  const int32_t outside[] = {0, 0, 0, 0, 0, 2, 1, 1, 1, 1};
  EXPECT_EQ(-1, FLC_BoosterContribToInput(second, contrib.data(), static_cast<int64_t>(contrib.size()), nrow, 0, -1,
                                          outside, 2, static_cast<int64_t>(own.size()), &out_len, own.data()));

  // a composite of plain tree models has the sum of their contributions
  BoosterHandle comp = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreateCompositeAdditive(first, second, 0, 0.0, 0.0, 0.0, "regression", &comp))
      << FLC_GetLastError();
  const std::vector<double> comp_contrib = PredictDense(comp, x, nrow, ncol, C_API_PREDICT_CONTRIB);
  const std::vector<double> comp_raw = PredictDense(comp, x, nrow, ncol, C_API_PREDICT_RAW_SCORE);
  ASSERT_EQ(comp_contrib.size(), static_cast<size_t>(nrow) * stride);
  for (int32_t r = 0; r < nrow; ++r) {
    EXPECT_NEAR(row_sum(comp_contrib, r), comp_raw[static_cast<size_t>(r)], 1e-9);
  }

  // clipping one part leaves no exact contributions
  BoosterHandle clipped = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreateCompositeAdditive(first, second, 1, -1.0, 1.0, 0.0, "regression", &clipped));
  EXPECT_EQ(-1, FLC_BoosterCalcNumPredict(clipped, nrow, C_API_PREDICT_CONTRIB, 0, -1, &out_len));
  EXPECT_NE(std::string(FLC_GetLastError()).find("clipped submodel"), std::string::npos);

  for (BoosterHandle b : {first, second, comp, clipped}) {
    EXPECT_EQ(0, FLC_BoosterFree(b));
  }
  EXPECT_EQ(0, FLC_DatasetFree(ds));
}
