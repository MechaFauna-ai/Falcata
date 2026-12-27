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
