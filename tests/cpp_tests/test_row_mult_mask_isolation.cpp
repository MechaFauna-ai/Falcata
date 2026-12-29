/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <gtest/gtest.h>
#include <Falcata/c_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace Falcata {
namespace {

struct SynthData {
  int nrow;
  int ncol;
  std::vector<float> X;
  std::vector<uint8_t> mask;
  std::vector<float> y_mc;
  std::vector<float> y_mc_mut;
  std::vector<float> y_mc_rare;
  std::vector<float> y_mc_none;
  std::vector<float> y_bin;
  std::vector<float> y_bin_mut;
};

SynthData MakeSynthData(int nrow = 480, int ncol = 4) {
  SynthData d;
  d.nrow = nrow;
  d.ncol = ncol;
  d.X.resize(static_cast<size_t>(nrow) * ncol);
  d.mask.resize(static_cast<size_t>(nrow));
  d.y_mc.resize(static_cast<size_t>(nrow));
  d.y_mc_mut.resize(static_cast<size_t>(nrow));
  d.y_mc_rare.resize(static_cast<size_t>(nrow));
  d.y_mc_none.resize(static_cast<size_t>(nrow));
  d.y_bin.resize(static_cast<size_t>(nrow));
  d.y_bin_mut.resize(static_cast<size_t>(nrow));

  std::mt19937 rng(1455);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  std::uniform_real_distribution<float> unif(0.0f, 1.0f);
  std::uniform_int_distribution<int> cls_dist(0, 2);

  int first_zero = -1;
  for (int i = 0; i < nrow; ++i) {
    for (int j = 0; j < ncol; ++j) {
      d.X[static_cast<size_t>(i) * ncol + j] = norm(rng);
    }
    const uint8_t m = (unif(rng) < 0.35f) ? 1u : 0u;
    d.mask[static_cast<size_t>(i)] = m;
    if (m == 0u && first_zero < 0) first_zero = i;
    const float s = d.X[static_cast<size_t>(i) * ncol] + 0.8f * norm(rng);
    const int yc = (s < -0.5f) ? 0 : ((s < 0.6f) ? 1 : 2);
    d.y_mc[static_cast<size_t>(i)] = static_cast<float>(yc);
    d.y_mc_mut[static_cast<size_t>(i)] = static_cast<float>(m == 0u ? cls_dist(rng) : yc);
    d.y_mc_rare[static_cast<size_t>(i)] = static_cast<float>(m == 0u ? yc : std::min(yc, 1));
    d.y_mc_none[static_cast<size_t>(i)] = static_cast<float>(std::min(yc, 1));
    const float yb = (s > 0.5f) ? 1.0f : 0.0f;
    d.y_bin[static_cast<size_t>(i)] = yb;
    d.y_bin_mut[static_cast<size_t>(i)] = (m == 0u) ? (1.0f - yb) : yb;
  }
  if (first_zero >= 0) {
    d.y_mc_none[static_cast<size_t>(first_zero)] = 2.0f;
  }
  return d;
}

std::vector<double> TrainAndPredictRaw(
    const std::vector<float>& X,
    int nrow,
    int ncol,
    const std::vector<float>& y,
    const uint8_t* row_mult,
    const std::string& params,
    int num_rounds,
    int num_outputs,
    bool reset_row_mult_halfway = false) {
  DatasetHandle ds = nullptr;
  EXPECT_EQ(FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1, params.c_str(), nullptr, &ds), 0);
  EXPECT_EQ(FLC_DatasetSetField(ds, "label", y.data(), nrow, C_API_DTYPE_FLOAT32), 0);

  BoosterHandle bst = nullptr;
  EXPECT_EQ(FLC_BoosterCreate(ds, params.c_str(), &bst), 0);
  if (row_mult != nullptr) {
    EXPECT_EQ(FLC_BoosterSetRowMult(bst, row_mult, nrow), 0);
  }
  int is_finished = 0;
  for (int it = 0; it < num_rounds; ++it) {
    if (reset_row_mult_halfway && it == num_rounds / 2) {
      EXPECT_EQ(FLC_BoosterSetRowMult(bst, nullptr, 0), 0);
    }
    EXPECT_EQ(FLC_BoosterUpdateOneIter(bst, &is_finished), 0);
  }
  std::vector<double> out(static_cast<size_t>(nrow) * num_outputs, 0.0);
  int64_t out_len = 0;
  EXPECT_EQ(FLC_BoosterPredictForMat(bst, X.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1,
                                     C_API_PREDICT_RAW_SCORE, 0, -1, "", &out_len, out.data()), 0);
  EXPECT_EQ(out_len, static_cast<int64_t>(out.size()));
  EXPECT_EQ(FLC_BoosterFree(bst), 0);
  EXPECT_EQ(FLC_DatasetFree(ds), 0);
  return out;
}

double MaxAbsDiff(const std::vector<double>& a, const std::vector<double>& b) {
  EXPECT_EQ(a.size(), b.size());
  double mx = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    mx = std::max(mx, std::fabs(a[i] - b[i]));
  }
  return mx;
}

void RunZeroMaskIsolationChecks(const std::string& device) {
  const SynthData d = MakeSynthData();
  const std::string det = (device == "cuda") ? " cuda_plan=auto,nonquant_deterministic:on" : "";
  const std::string base = "num_leaves=7 verbosity=-1 boost_from_average=false device_type=" + device + det;

  // 1. multiclassova + is_unbalance=true
  {
    const std::string p = base + " objective=multiclassova num_class=3 is_unbalance=true";
    auto a = TrainAndPredictRaw(d.X, d.nrow, d.ncol, d.y_mc, d.mask.data(), p, 15, 3);
    auto b = TrainAndPredictRaw(d.X, d.nrow, d.ncol, d.y_mc_mut, d.mask.data(), p, 15, 3);
    EXPECT_DOUBLE_EQ(MaxAbsDiff(a, b), 0.0) << "multiclassova is_unbalance on " << device;
  }

  // 2. binary + is_unbalance=true (both boost_from_average=false and true)
  for (const std::string bfa : {"false", "true"}) {
    const std::string p = "num_leaves=7 verbosity=-1 boost_from_average=" + bfa +
                          " objective=binary is_unbalance=true device_type=" + device + det;
    auto a = TrainAndPredictRaw(d.X, d.nrow, d.ncol, d.y_bin, d.mask.data(), p, 15, 1);
    auto b = TrainAndPredictRaw(d.X, d.nrow, d.ncol, d.y_bin_mut, d.mask.data(), p, 15, 1);
    EXPECT_DOUBLE_EQ(MaxAbsDiff(a, b), 0.0) << "binary is_unbalance bfa=" << bfa << " on " << device;
  }

  // 3. multiclass + nesterov=true and binary + nesterov=true
  {
    const std::string p_mc = base + " objective=multiclass num_class=3 nesterov=true";
    auto a = TrainAndPredictRaw(d.X, d.nrow, d.ncol, d.y_mc, d.mask.data(), p_mc, 20, 3);
    auto b = TrainAndPredictRaw(d.X, d.nrow, d.ncol, d.y_mc_mut, d.mask.data(), p_mc, 20, 3);
    EXPECT_DOUBLE_EQ(MaxAbsDiff(a, b), 0.0) << "multiclass nesterov on " << device;

    const std::string p_bin = base + " objective=binary nesterov=true";
    auto ab = TrainAndPredictRaw(d.X, d.nrow, d.ncol, d.y_bin, d.mask.data(), p_bin, 20, 1);
    auto bb = TrainAndPredictRaw(d.X, d.nrow, d.ncol, d.y_bin_mut, d.mask.data(), p_bin, 20, 1);
    EXPECT_DOUBLE_EQ(MaxAbsDiff(ab, bb), 0.0) << "binary nesterov on " << device;
  }

  // 4. multiclass RF when class 2 exists only in row_mult == 0 rows
  {
    const std::string p = base + " objective=multiclass num_class=3 boosting=rf bagging_freq=1 bagging_fraction=0.7";
    auto a = TrainAndPredictRaw(d.X, d.nrow, d.ncol, d.y_mc_rare, d.mask.data(), p, 15, 3);
    auto b = TrainAndPredictRaw(d.X, d.nrow, d.ncol, d.y_mc_none, d.mask.data(), p, 15, 3);
    EXPECT_DOUBLE_EQ(MaxAbsDiff(a, b), 0.0) << "multiclass rf absent class on " << device;
  }

  // 5. Multiplicity > 1 with binary is_unbalance matches exact row replication, and SetRowMult(nullptr) resets weights
  {
    const int n = 160;
    const int ncol = 4;
    std::vector<float> X(static_cast<size_t>(n) * ncol);
    std::vector<float> y(static_cast<size_t>(n));
    std::vector<uint8_t> mult(static_cast<size_t>(n));
    std::mt19937 rng(77);
    std::uniform_int_distribution<int> feat_dist(-5, 5);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < ncol; ++j) {
        X[static_cast<size_t>(i) * ncol + j] = static_cast<float>(feat_dist(rng));
      }
      y[static_cast<size_t>(i)] = (i % 5 == 0) ? 1.0f : 0.0f;
      mult[static_cast<size_t>(i)] = (i % 5 == 0) ? 4u : ((i % 3 == 0) ? 0u : 1u);
    }
    // Build replicated dataset matching mult (discrete integer features ensure identical bin edges)
    std::vector<float> X_rep;
    std::vector<float> y_rep;
    for (int i = 0; i < n; ++i) {
      for (uint8_t c = 0; c < mult[static_cast<size_t>(i)]; ++c) {
        for (int j = 0; j < ncol; ++j) X_rep.push_back(X[static_cast<size_t>(i) * ncol + j]);
        y_rep.push_back(y[static_cast<size_t>(i)]);
      }
    }
    const int n_rep = static_cast<int>(y_rep.size());
    const std::string p = "num_leaves=5 min_data_in_leaf=1 verbosity=-1 boost_from_average=false "
                          "objective=binary is_unbalance=true max_bin=63 feature_pre_filter=false "
                          "device_type=" + device + det;
    auto masked_preds = TrainAndPredictRaw(X, n, ncol, y, mult.data(), p, 10, 1, /*reset_row_mult_halfway=*/false);

    // Train reference on replicated dataset and predict on original X
    {
      DatasetHandle ds_rep = nullptr;
      ASSERT_EQ(FLC_DatasetCreateFromMat(X_rep.data(), C_API_DTYPE_FLOAT32, n_rep, ncol, 1, p.c_str(), nullptr, &ds_rep), 0);
      ASSERT_EQ(FLC_DatasetSetField(ds_rep, "label", y_rep.data(), n_rep, C_API_DTYPE_FLOAT32), 0);
      BoosterHandle b_rep = nullptr;
      ASSERT_EQ(FLC_BoosterCreate(ds_rep, p.c_str(), &b_rep), 0);
      int fin = 0;
      for (int it = 0; it < 10; ++it) {
        ASSERT_EQ(FLC_BoosterUpdateOneIter(b_rep, &fin), 0);
      }
      std::vector<double> rep_preds(n, 0.0);
      int64_t out_len = 0;
      ASSERT_EQ(FLC_BoosterPredictForMat(b_rep, X.data(), C_API_DTYPE_FLOAT32, n, ncol, 1,
                                         C_API_PREDICT_RAW_SCORE, 0, -1, "", &out_len, rep_preds.data()), 0);
      EXPECT_LT(MaxAbsDiff(masked_preds, rep_preds), 1e-5) << "row_mult > 1 replication parity on " << device;
      FLC_BoosterFree(b_rep);
      FLC_DatasetFree(ds_rep);
    }

    // Verify SetRowMult(nullptr) resets is_unbalance back to full dataset cleanly (finite & distinct from masked)
    auto reset_preds = TrainAndPredictRaw(X, n, ncol, y, mult.data(), p, 10, 1, /*reset_row_mult_halfway=*/true);
    for (double v : reset_preds) EXPECT_TRUE(std::isfinite(v));
    EXPECT_GT(MaxAbsDiff(reset_preds, masked_preds), 1e-4) << "SetRowMult(nullptr) must reset weights on " << device;

    // Verify SetRowMult(nullptr) before any update matches never setting row_mult
    DatasetHandle ds = nullptr;
    ASSERT_EQ(FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT32, n, ncol, 1, p.c_str(), nullptr, &ds), 0);
    ASSERT_EQ(FLC_DatasetSetField(ds, "label", y.data(), n, C_API_DTYPE_FLOAT32), 0);
    BoosterHandle b_ref = nullptr, b_rst = nullptr;
    ASSERT_EQ(FLC_BoosterCreate(ds, p.c_str(), &b_ref), 0);
    ASSERT_EQ(FLC_BoosterCreate(ds, p.c_str(), &b_rst), 0);
    ASSERT_EQ(FLC_BoosterSetRowMult(b_rst, mult.data(), n), 0);
    ASSERT_EQ(FLC_BoosterSetRowMult(b_rst, nullptr, 0), 0);
    int fin = 0;
    for (int it = 0; it < 8; ++it) {
      ASSERT_EQ(FLC_BoosterUpdateOneIter(b_ref, &fin), 0);
      ASSERT_EQ(FLC_BoosterUpdateOneIter(b_rst, &fin), 0);
    }
    std::vector<double> p_ref(n), p_rst(n);
    int64_t out_len = 0;
    ASSERT_EQ(FLC_BoosterPredictForMat(b_ref, X.data(), C_API_DTYPE_FLOAT32, n, ncol, 1,
                                       C_API_PREDICT_RAW_SCORE, 0, -1, "", &out_len, p_ref.data()), 0);
    ASSERT_EQ(FLC_BoosterPredictForMat(b_rst, X.data(), C_API_DTYPE_FLOAT32, n, ncol, 1,
                                       C_API_PREDICT_RAW_SCORE, 0, -1, "", &out_len, p_rst.data()), 0);
    EXPECT_DOUBLE_EQ(MaxAbsDiff(p_ref, p_rst), 0.0) << "SetRowMult(nullptr) full reset parity on " << device;
    FLC_BoosterFree(b_ref);
    FLC_BoosterFree(b_rst);
    FLC_DatasetFree(ds);
  }

  // 6. negbin with negbin_estimate_dispersion=true rejects row_mult cleanly
  {
    std::vector<float> y_cnt(static_cast<size_t>(d.nrow));
    for (int i = 0; i < d.nrow; ++i) y_cnt[static_cast<size_t>(i)] = static_cast<float>(i % 5);
    const std::string p = "objective=negbin negbin_estimate_dispersion=true verbosity=-1 device_type=" + device;
    DatasetHandle ds = nullptr;
    ASSERT_EQ(FLC_DatasetCreateFromMat(d.X.data(), C_API_DTYPE_FLOAT32, d.nrow, d.ncol, 1, p.c_str(), nullptr, &ds), 0);
    ASSERT_EQ(FLC_DatasetSetField(ds, "label", y_cnt.data(), d.nrow, C_API_DTYPE_FLOAT32), 0);
    BoosterHandle bst = nullptr;
    ASSERT_EQ(FLC_BoosterCreate(ds, p.c_str(), &bst), 0);
    EXPECT_EQ(FLC_BoosterSetRowMult(bst, d.mask.data(), d.nrow), -1);
    FLC_BoosterFree(bst);
    FLC_DatasetFree(ds);
  }
}

TEST(RowMultMaskIsolation, ZeroRowsAndResetCPU) {
  RunZeroMaskIsolationChecks("cpu");
}

#ifdef USE_CUDA
TEST(RowMultMaskIsolation, ZeroRowsAndResetCUDA) {
  RunZeroMaskIsolationChecks("cuda");
}
#endif  // USE_CUDA

}  // namespace
}  // namespace Falcata
