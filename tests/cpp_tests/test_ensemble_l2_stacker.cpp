/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../../src/boosting/composite_boosting.hpp"

namespace {

DatasetHandle MakeDataset(const std::vector<float>& x, int32_t nrow, int32_t ncol,
                          const std::vector<float>& y) {
  DatasetHandle ds = nullptr;
  EXPECT_EQ(0, FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1,
                                        "max_bin=63 min_data_in_bin=1 verbosity=-1", nullptr, &ds))
      << FLC_GetLastError();
  EXPECT_EQ(0, FLC_DatasetSetField(ds, "label", y.data(), nrow, C_API_DTYPE_FLOAT32))
      << FLC_GetLastError();
  return ds;
}

BoosterHandle TrainSimpleBooster(DatasetHandle ds, const char* params, int rounds) {
  BoosterHandle bst = nullptr;
  EXPECT_EQ(0, FLC_BoosterCreate(ds, params, &bst)) << FLC_GetLastError();
  int finished = 0;
  for (int i = 0; i < rounds && !finished; ++i) {
    EXPECT_EQ(0, FLC_BoosterUpdateOneIter(bst, &finished)) << FLC_GetLastError();
  }
  return bst;
}

void ExpectDoubleBitIdenticalOrBothNaN(double a, double b) {
  if (std::isnan(a) || std::isnan(b)) {
    EXPECT_TRUE(std::isnan(a) && std::isnan(b)) << "a=" << a << " b=" << b;
    return;
  }
  uint64_t bits_a = 0, bits_b = 0;
  std::memcpy(&bits_a, &a, sizeof(bits_a));
  std::memcpy(&bits_b, &b, sizeof(bits_b));
  EXPECT_EQ(bits_a, bits_b) << "a=" << a << " b=" << b;
}

void ExpectFloatBitIdenticalOrBothNaN(float a, float b) {
  if (std::isnan(a) || std::isnan(b)) {
    EXPECT_TRUE(std::isnan(a) && std::isnan(b)) << "a=" << a << " b=" << b;
    return;
  }
  uint32_t bits_a = 0, bits_b = 0;
  std::memcpy(&bits_a, &a, sizeof(bits_a));
  std::memcpy(&bits_b, &b, sizeof(bits_b));
  EXPECT_EQ(bits_a, bits_b) << "a=" << a << " b=" << b;
}

// Independent reference implementation of the L2 meta-feature formula (does NOT call ComputeL2RowCore).
template <typename RawT>
double IndependentReferenceL2Row(const double* fam_raw,
                                 const double* weights,
                                 int k_fam,
                                 double intercept,
                                 double sig_scale,
                                 const RawT* raw_row,
                                 const std::vector<int32_t>& top_cols,
                                 std::vector<float>* out_f32) {
  out_f32->resize(static_cast<size_t>(5 + k_fam) + top_cols.size());
  std::vector<double> fs(static_cast<size_t>(k_fam));
  double dot = 0.0;
  bool any_nan = false;
  double f_min = std::numeric_limits<double>::infinity();
  double f_max = -std::numeric_limits<double>::infinity();
  double f_sum = 0.0;
  for (int j = 0; j < k_fam; ++j) {
    const double v = (sig_scale != 1.0) ? (fam_raw[j] * sig_scale) : fam_raw[j];
    fs[static_cast<size_t>(j)] = v;
    if (std::isnan(v)) {
      any_nan = true;
    } else {
      f_min = std::min(f_min, v);
      f_max = std::max(f_max, v);
    }
    f_sum += v;
    dot += v * weights[j];
    (*out_f32)[static_cast<size_t>(5 + j)] = static_cast<float>(v);
  }
  const double z = dot + intercept;
  double f_std = std::numeric_limits<double>::quiet_NaN();
  double f_spread = std::numeric_limits<double>::quiet_NaN();
  if (any_nan) {
    f_min = std::numeric_limits<double>::quiet_NaN();
    f_max = std::numeric_limits<double>::quiet_NaN();
  } else {
    const double mean = f_sum / static_cast<double>(k_fam);
    double sq = 0.0;
    for (int j = 0; j < k_fam; ++j) {
      const double d = fs[static_cast<size_t>(j)] - mean;
      sq += d * d;
    }
    const double var = sq / static_cast<double>(k_fam);
    f_std = std::isnan(var) ? std::numeric_limits<double>::quiet_NaN() : std::sqrt(std::max(0.0, var));
    f_spread = f_max - f_min;
  }
  (*out_f32)[0] = static_cast<float>(z);
  (*out_f32)[1] = static_cast<float>(f_std);
  (*out_f32)[2] = static_cast<float>(f_min);
  (*out_f32)[3] = static_cast<float>(f_max);
  (*out_f32)[4] = static_cast<float>(f_spread);
  for (size_t i = 0; i < top_cols.size(); ++i) {
    (*out_f32)[static_cast<size_t>(5 + k_fam) + i] = static_cast<float>(raw_row[top_cols[i]]);
  }
  return z;
}

}  // namespace

TEST(EnsembleL2Stacker, BuildL2MatrixMatchesComputeL2RowAndReferenceBitIdentically) {
  const int64_t n_rows = 2048;
  const int n_fam = 10;  // >= 8 families to cover wide ensembles
  const int n_raw_total = 6;
  const std::vector<int32_t> top_cols = {4, 1, 5};
  const int n_top = static_cast<int>(top_cols.size());
  const int out_width = 5 + n_fam + n_top;

  std::mt19937_64 rng(202604);
  std::normal_distribution<double> norm_dist(0.0, 1.5);
  std::vector<double> fam_raw(static_cast<size_t>(n_rows * n_fam));
  std::vector<double> raw_f64(static_cast<size_t>(n_rows * n_raw_total));
  std::vector<float> raw_f32(static_cast<size_t>(n_rows * n_raw_total));
  for (double& v : fam_raw) v = norm_dist(rng);
  for (size_t i = 0; i < raw_f64.size(); ++i) {
    raw_f64[i] = norm_dist(rng);
    raw_f32[i] = static_cast<float>(raw_f64[i]);
  }
  // Inject NaN, +inf, -inf edge rows.
  fam_raw[0 * n_fam + 1] = std::numeric_limits<double>::quiet_NaN();
  for (int j = 0; j < n_fam; ++j) fam_raw[1 * n_fam + j] = std::numeric_limits<double>::infinity();
  fam_raw[2 * n_fam + 0] = -std::numeric_limits<double>::infinity();
  fam_raw[2 * n_fam + 1] = std::numeric_limits<double>::infinity();
  raw_f64[3 * n_raw_total + 4] = std::numeric_limits<double>::quiet_NaN();
  raw_f32[3 * n_raw_total + 4] = std::numeric_limits<float>::quiet_NaN();

  const std::vector<double> weights = {0.15, 0.05, 0.12, 0.08, 0.10, 0.11, 0.09, 0.13, 0.07, 0.10};
  const double intercept = -0.175;
  const double sig_scale = 2.0;

  // Test all 4 (raw_dtype, out_dtype) combinations + single-thread vs multi-thread bit identity.
  std::vector<double> out_f64_f64_t1(static_cast<size_t>(n_rows * out_width));
  std::vector<double> out_f64_f64_t4(static_cast<size_t>(n_rows * out_width));
  std::vector<double> out_f32_f64_t4(static_cast<size_t>(n_rows * out_width));
  std::vector<float> out_f64_f32_t4(static_cast<size_t>(n_rows * out_width));
  std::vector<float> out_f32_f32_t4(static_cast<size_t>(n_rows * out_width));
  std::vector<double> z_out_t1(static_cast<size_t>(n_rows));
  std::vector<double> z_out_t4(static_cast<size_t>(n_rows));

  ASSERT_EQ(0, FLC_EnsembleBuildL2Matrix(
      fam_raw.data(), n_rows, n_fam, weights.data(), intercept, sig_scale, nullptr,
      raw_f64.data(), C_API_DTYPE_FLOAT64, n_raw_total, top_cols.data(), n_top,
      1, out_f64_f64_t1.data(), C_API_DTYPE_FLOAT64, z_out_t1.data())) << FLC_GetLastError();

  ASSERT_EQ(0, FLC_EnsembleBuildL2Matrix(
      fam_raw.data(), n_rows, n_fam, weights.data(), intercept, sig_scale, nullptr,
      raw_f64.data(), C_API_DTYPE_FLOAT64, n_raw_total, top_cols.data(), n_top,
      4, out_f64_f64_t4.data(), C_API_DTYPE_FLOAT64, z_out_t4.data())) << FLC_GetLastError();

  ASSERT_EQ(0, FLC_EnsembleBuildL2Matrix(
      fam_raw.data(), n_rows, n_fam, weights.data(), intercept, sig_scale, nullptr,
      raw_f32.data(), C_API_DTYPE_FLOAT32, n_raw_total, top_cols.data(), n_top,
      4, out_f32_f64_t4.data(), C_API_DTYPE_FLOAT64, nullptr)) << FLC_GetLastError();

  ASSERT_EQ(0, FLC_EnsembleBuildL2Matrix(
      fam_raw.data(), n_rows, n_fam, weights.data(), intercept, sig_scale, nullptr,
      raw_f64.data(), C_API_DTYPE_FLOAT64, n_raw_total, top_cols.data(), n_top,
      4, out_f64_f32_t4.data(), C_API_DTYPE_FLOAT32, nullptr)) << FLC_GetLastError();

  ASSERT_EQ(0, FLC_EnsembleBuildL2Matrix(
      fam_raw.data(), n_rows, n_fam, weights.data(), intercept, sig_scale, nullptr,
      raw_f32.data(), C_API_DTYPE_FLOAT32, n_raw_total, top_cols.data(), n_top,
      4, out_f32_f32_t4.data(), C_API_DTYPE_FLOAT32, nullptr)) << FLC_GetLastError();

  std::vector<double> comp_row(static_cast<size_t>(out_width));
  std::vector<float> indep_row;
  for (int64_t r = 0; r < n_rows; ++r) {
    const double z_comp = Falcata::CompositeBoosting::ComputeL2Row<double, double>(
        fam_raw.data() + static_cast<size_t>(r * n_fam),
        weights.data(), n_fam, intercept, sig_scale,
        raw_f64.data() + static_cast<size_t>(r * n_raw_total),
        top_cols, comp_row.data());
    const double z_indep = IndependentReferenceL2Row<double>(
        fam_raw.data() + static_cast<size_t>(r * n_fam),
        weights.data(), n_fam, intercept, sig_scale,
        raw_f64.data() + static_cast<size_t>(r * n_raw_total),
        top_cols, &indep_row);
    ExpectDoubleBitIdenticalOrBothNaN(z_comp, z_indep);
    ExpectDoubleBitIdenticalOrBothNaN(z_comp, z_out_t1[static_cast<size_t>(r)]);
    ExpectDoubleBitIdenticalOrBothNaN(z_comp, z_out_t4[static_cast<size_t>(r)]);
    for (int c = 0; c < out_width; ++c) {
      const size_t idx = static_cast<size_t>(r * out_width + c);
      ExpectDoubleBitIdenticalOrBothNaN(comp_row[static_cast<size_t>(c)], out_f64_f64_t1[idx]);
      ExpectDoubleBitIdenticalOrBothNaN(comp_row[static_cast<size_t>(c)], out_f64_f64_t4[idx]);
      ExpectDoubleBitIdenticalOrBothNaN(comp_row[static_cast<size_t>(c)], out_f32_f64_t4[idx]);
      ExpectFloatBitIdenticalOrBothNaN(indep_row[static_cast<size_t>(c)], out_f64_f32_t4[idx]);
      ExpectFloatBitIdenticalOrBothNaN(indep_row[static_cast<size_t>(c)], out_f32_f32_t4[idx]);
    }
  }

  // Test z_l1_override mode (weights == nullptr) with pre-scaled margins and direct raw_cols (top_col_indices == nullptr).
  std::vector<double> fam_scaled(fam_raw.size());
  for (size_t i = 0; i < fam_raw.size(); ++i) fam_scaled[i] = fam_raw[i] * sig_scale;
  std::vector<float> raw_gathered(static_cast<size_t>(n_rows * n_top));
  for (int64_t r = 0; r < n_rows; ++r) {
    for (int c = 0; c < n_top; ++c) {
      raw_gathered[static_cast<size_t>(r * n_top + c)] =
          raw_f32[static_cast<size_t>(r * n_raw_total + top_cols[static_cast<size_t>(c)])];
    }
  }
  std::vector<float> out_override(static_cast<size_t>(n_rows * out_width));
  ASSERT_EQ(0, FLC_EnsembleBuildL2Matrix(
      fam_scaled.data(), n_rows, n_fam, nullptr, 0.0, 1.0, z_out_t1.data(),
      raw_gathered.data(), C_API_DTYPE_FLOAT32, n_top, nullptr, n_top,
      2, out_override.data(), C_API_DTYPE_FLOAT32, nullptr)) << FLC_GetLastError();
  for (size_t i = 0; i < out_override.size(); ++i) {
    ExpectFloatBitIdenticalOrBothNaN(out_f32_f32_t4[i], out_override[i]);
  }
}

TEST(EnsembleL2Stacker, BuildL2MatrixNoRawColsAndEmptyRowsAndValidation) {
  const std::vector<double> fam = {1.0, 3.0, -2.0, 2.0};
  const std::vector<double> w = {0.4, 0.6};
  std::vector<float> out(2 * 7, 0.0f);
  ASSERT_EQ(0, FLC_EnsembleBuildL2Matrix(
      fam.data(), 2, 2, w.data(), 0.5, 1.0, nullptr,
      nullptr, C_API_DTYPE_FLOAT32, 0, nullptr, 0,
      1, out.data(), C_API_DTYPE_FLOAT32, nullptr)) << FLC_GetLastError();
  EXPECT_FLOAT_EQ(out[0], 2.7f);
  EXPECT_FLOAT_EQ(out[1], 1.0f);
  EXPECT_FLOAT_EQ(out[2], 1.0f);
  EXPECT_FLOAT_EQ(out[3], 3.0f);
  EXPECT_FLOAT_EQ(out[4], 2.0f);
  EXPECT_FLOAT_EQ(out[5], 1.0f);
  EXPECT_FLOAT_EQ(out[6], 3.0f);

  // n_rows == 0 is a clean no-op.
  ASSERT_EQ(0, FLC_EnsembleBuildL2Matrix(
      nullptr, 0, 2, w.data(), 0.0, 1.0, nullptr,
      nullptr, C_API_DTYPE_FLOAT32, 0, nullptr, 0,
      1, nullptr, C_API_DTYPE_FLOAT32, nullptr)) << FLC_GetLastError();

  // Invalid argument rejections.
  const std::vector<double> z_ovr = {1.0, 2.0};
  const std::vector<int32_t> bad_col = {5};
  EXPECT_EQ(-1, FLC_EnsembleBuildL2Matrix(fam.data(), -1, 2, w.data(), 0.0, 1.0, nullptr,
                                          nullptr, 0, 0, nullptr, 0, 1, out.data(), 0, nullptr));
  EXPECT_EQ(-1, FLC_EnsembleBuildL2Matrix(fam.data(), 2, 0, w.data(), 0.0, 1.0, nullptr,
                                          nullptr, 0, 0, nullptr, 0, 1, out.data(), 0, nullptr));
  EXPECT_EQ(-1, FLC_EnsembleBuildL2Matrix(fam.data(), 2, 2, w.data(), 0.0, 1.0, z_ovr.data(),
                                          nullptr, 0, 0, nullptr, 0, 1, out.data(), 0, nullptr));
  EXPECT_EQ(-1, FLC_EnsembleBuildL2Matrix(fam.data(), 2, 2, nullptr, 0.0, 1.0, nullptr,
                                          nullptr, 0, 0, nullptr, 0, 1, out.data(), 0, nullptr));
  EXPECT_EQ(-1, FLC_EnsembleBuildL2Matrix(fam.data(), 2, 2, w.data(), 0.0, 0.0, nullptr,
                                          nullptr, 0, 0, nullptr, 0, 1, out.data(), 0, nullptr));
  const std::vector<float> dummy_raw(4, 0.0f);
  EXPECT_EQ(-1, FLC_EnsembleBuildL2Matrix(fam.data(), 2, 2, w.data(), 0.0, 1.0, nullptr,
                                          dummy_raw.data(), 0, 2, bad_col.data(), 1, 1, out.data(), 0, nullptr));
  EXPECT_EQ(-1, FLC_EnsembleBuildL2Matrix(fam.data(), 2, 2, w.data(), 0.0, 1.0, nullptr,
                                          nullptr, 0, 0, nullptr, 0, 1, out.data(), 99, nullptr));
}

TEST(EnsembleL2Stacker, SelectTopRawColsByGainAggregatesAndExcludesDeterministically) {
  const int32_t nrow = 240, ncol = 6;
  std::mt19937 rng(9001);
  std::normal_distribution<float> norm_dist(0.0f, 1.0f);
  std::vector<float> x(static_cast<size_t>(nrow * ncol));
  std::vector<float> y1(static_cast<size_t>(nrow));
  std::vector<float> y2(static_cast<size_t>(nrow));
  for (int32_t r = 0; r < nrow; ++r) {
    float* row = x.data() + static_cast<size_t>(r * ncol);
    for (int32_t c = 0; c < ncol; ++c) row[c] = norm_dist(rng);
    y1[static_cast<size_t>(r)] = 5.0f * row[3] + 1.2f * row[0] + 0.1f * norm_dist(rng);
    y2[static_cast<size_t>(r)] = 4.0f * row[1] + 0.8f * row[2] + 0.1f * norm_dist(rng);
  }
  DatasetHandle ds1 = MakeDataset(x, nrow, ncol, y1);
  DatasetHandle ds2 = MakeDataset(x, nrow, ncol, y2);
  BoosterHandle b1 = TrainSimpleBooster(ds1, "objective=regression num_leaves=7 learning_rate=0.1 verbosity=-1", 12);
  BoosterHandle b2 = TrainSimpleBooster(ds2, "objective=regression num_leaves=7 learning_rate=0.1 verbosity=-1", 12);

  std::vector<double> g1(static_cast<size_t>(ncol), 0.0), g2(static_cast<size_t>(ncol), 0.0);
  ASSERT_EQ(0, FLC_BoosterFeatureImportance(b1, -1, C_API_FEATURE_IMPORTANCE_GAIN, g1.data()));
  ASSERT_EQ(0, FLC_BoosterFeatureImportance(b2, -1, C_API_FEATURE_IMPORTANCE_GAIN, g2.data()));
  std::vector<int32_t> expected = {0, 1, 2, 4, 5};
  std::sort(expected.begin(), expected.end(), [&](int32_t a, int32_t b) {
    const double ga = g1[static_cast<size_t>(a)] + g2[static_cast<size_t>(a)];
    const double gb = g1[static_cast<size_t>(b)] + g2[static_cast<size_t>(b)];
    if (ga != gb) return ga > gb;
    return a < b;
  });

  BoosterHandle handles[2] = {b1, b2};
  const int32_t excl[2] = {3, 99};
  int32_t out_cols[4] = {-1, -1, -1, -1};
  int32_t out_num = -1;
  ASSERT_EQ(0, FLC_EnsembleSelectTopRawColsByGain(handles, 2, ncol, excl, 2, 4, out_cols, &out_num))
      << FLC_GetLastError();
  ASSERT_EQ(out_num, 4);
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(out_cols[i], expected[static_cast<size_t>(i)]);
  }
  EXPECT_EQ(out_cols[0], 1);

  ASSERT_EQ(0, FLC_EnsembleSelectTopRawColsByGain(handles, 2, ncol, nullptr, 0, 0, nullptr, &out_num));
  EXPECT_EQ(out_num, 0);
  ASSERT_EQ(0, FLC_EnsembleSelectTopRawColsByGain(nullptr, 0, ncol, nullptr, 0, 4, out_cols, &out_num));
  EXPECT_EQ(out_num, 0);
  const int32_t bad_excl[1] = {-1};
  EXPECT_EQ(-1, FLC_EnsembleSelectTopRawColsByGain(handles, 2, ncol, bad_excl, 1, 4, out_cols, &out_num));
  EXPECT_EQ(-1, FLC_EnsembleSelectTopRawColsByGain(handles, -1, ncol, nullptr, 0, 4, out_cols, &out_num));
  EXPECT_EQ(-1, FLC_EnsembleSelectTopRawColsByGain(handles, 2, -1, nullptr, 0, 4, out_cols, &out_num));
  EXPECT_EQ(-1, FLC_EnsembleSelectTopRawColsByGain(handles, 2, ncol, nullptr, 0, 4, out_cols, nullptr));

  FLC_BoosterFree(b2);
  FLC_BoosterFree(b1);
  FLC_DatasetFree(ds2);
  FLC_DatasetFree(ds1);
}

TEST(EnsembleL2Stacker, BuildNestedInnerFoldsRemapExplicitGroupStratifiedModuloAndIsolation) {
  // 1. Auto mode with 4-fold outer CV remaps remaining 3 folds without touching held-out rows.
  const int64_t n = 120;
  std::vector<uint8_t> outer(static_cast<size_t>(n));
  std::vector<double> y_base(static_cast<size_t>(n));
  std::vector<double> y_pert(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) {
    outer[static_cast<size_t>(i)] = static_cast<uint8_t>(i % 4);
    y_base[static_cast<size_t>(i)] = static_cast<double>(i % 2);
    y_pert[static_cast<size_t>(i)] = (outer[static_cast<size_t>(i)] == 1)
        ? std::numeric_limits<double>::quiet_NaN()
        : y_base[static_cast<size_t>(i)];
  }
  std::vector<uint8_t> inner1(90), inner2(90);
  int k1 = -1, k2 = -1;
  ASSERT_EQ(0, FLC_BuildNestedInnerFolds(outer.data(), n, 1, 0, y_base.data(), nullptr, 1, 42, inner1.data(), &k1));
  ASSERT_EQ(0, FLC_BuildNestedInnerFolds(outer.data(), n, 1, 0, y_pert.data(), nullptr, 1, 42, inner2.data(), &k2));
  EXPECT_EQ(k1, 3);
  EXPECT_EQ(k2, 3);
  EXPECT_EQ(inner1, inner2);
  int64_t pos = 0;
  for (int64_t i = 0; i < n; ++i) {
    if (outer[static_cast<size_t>(i)] == 1) continue;
    const uint8_t expected = (outer[static_cast<size_t>(i)] == 0)
        ? 0
        : static_cast<uint8_t>(outer[static_cast<size_t>(i)] - 1);
    EXPECT_EQ(inner1[static_cast<size_t>(pos++)], expected);
  }

  // 2. Explicit inner_nfold == remaining_outer_folds MUST honor stratification / groups (not remap blindly!).
  const std::vector<uint8_t> outer_exp = {0, 0, 1, 1, 2, 2};
  const std::vector<double> y_exp = {0.0, 1.0, 0.0, 0.0, 1.0, 1.0};
  std::vector<uint8_t> exp_out(4, 255);
  int exp_k = -1;
  ASSERT_EQ(0, FLC_BuildNestedInnerFolds(outer_exp.data(), 6, 0, 2, y_exp.data(), nullptr, 1, 11, exp_out.data(), &exp_k));
  EXPECT_EQ(exp_k, 2);
  // Each inner fold must contain 1 negative (from rows 2,3) and 1 positive (from rows 4,5).
  int fold_pos[2] = {0, 0};
  int fold_neg[2] = {0, 0};
  for (size_t t = 0; t < 4; ++t) {
    ASSERT_LT(exp_out[t], 2);
    if (y_exp[2 + t] > 0.5) ++fold_pos[exp_out[t]];
    else ++fold_neg[exp_out[t]];
  }
  EXPECT_EQ(fold_pos[0], 1);
  EXPECT_EQ(fold_pos[1], 1);
  EXPECT_EQ(fold_neg[0], 1);
  EXPECT_EQ(fold_neg[1], 1);

  // Explicit inner_nfold=2 with only 1 remaining group must report infeasible (0), even when 2 outer folds remain!
  const std::vector<int64_t> single_rem_grp = {0, 0, 7, 7, 7, 7};
  int exp_infeas = -1;
  ASSERT_EQ(0, FLC_BuildNestedInnerFolds(outer_exp.data(), 6, 0, 2, y_exp.data(), single_rem_grp.data(), 1, 11,
                                         exp_out.data(), &exp_infeas));
  EXPECT_EQ(exp_infeas, 0);

  // 3. Modulo fallback (regression + 2-fold outer CV, and single-class binary).
  const std::vector<uint8_t> outer_mod = {0, 1, 0, 1, 0, 1, 0, 1};
  const std::vector<double> y_single_cls = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  std::vector<uint8_t> mod_out(4, 255);
  int mod_k = -1;
  ASSERT_EQ(0, FLC_BuildNestedInnerFolds(outer_mod.data(), 8, 0, 0, nullptr, nullptr, 0, 0, mod_out.data(), &mod_k));
  EXPECT_EQ(mod_k, 2);
  EXPECT_EQ(mod_out, (std::vector<uint8_t>{0, 1, 0, 1}));

  ASSERT_EQ(0, FLC_BuildNestedInnerFolds(outer_mod.data(), 8, 0, 3, y_single_cls.data(), nullptr, 1, 0, mod_out.data(), &mod_k));
  EXPECT_EQ(mod_k, 3);
  EXPECT_EQ(mod_out, (std::vector<uint8_t>{0, 1, 2, 0}));

  // 4. 2-fold outer CV with groups -> zero group leakage, and infeasible when only 1 group remains.
  std::vector<uint8_t> outer2(static_cast<size_t>(n));
  std::vector<int64_t> groups(static_cast<size_t>(n));
  std::vector<int64_t> groups_pert(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) {
    const int64_t g = i / 10;
    groups[static_cast<size_t>(i)] = g;
    outer2[static_cast<size_t>(i)] = static_cast<uint8_t>(g % 2);
    groups_pert[static_cast<size_t>(i)] = (outer2[static_cast<size_t>(i)] == 0) ? 999999 : g;
  }
  std::vector<uint8_t> g_in1(60), g_in2(60);
  int gk1 = -1, gk2 = -1;
  ASSERT_EQ(0, FLC_BuildNestedInnerFolds(outer2.data(), n, 0, 0, y_base.data(), groups.data(), 1, 7, g_in1.data(), &gk1));
  ASSERT_EQ(0, FLC_BuildNestedInnerFolds(outer2.data(), n, 0, 0, y_base.data(), groups_pert.data(), 1, 7, g_in2.data(), &gk2));
  EXPECT_EQ(gk1, 2);
  EXPECT_EQ(gk2, 2);
  EXPECT_EQ(g_in1, g_in2);
  std::unordered_map<int64_t, uint8_t> g_to_fold;
  int64_t t = 0;
  for (int64_t i = 0; i < n; ++i) {
    if (outer2[static_cast<size_t>(i)] == 0) continue;
    const int64_t g = groups[static_cast<size_t>(i)];
    const uint8_t f = g_in1[static_cast<size_t>(t++)];
    EXPECT_LT(f, 2);
    auto it = g_to_fold.find(g);
    if (it == g_to_fold.end()) {
      g_to_fold.emplace(g, f);
    } else {
      EXPECT_EQ(it->second, f);
    }
  }

  std::vector<int64_t> two_groups(static_cast<size_t>(n));
  std::vector<uint8_t> two_outer(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) {
    two_groups[static_cast<size_t>(i)] = (i < n / 2) ? 0 : 1;
    two_outer[static_cast<size_t>(i)] = static_cast<uint8_t>(two_groups[static_cast<size_t>(i)]);
  }
  int infeasible_k = -1;
  ASSERT_EQ(0, FLC_BuildNestedInnerFolds(two_outer.data(), n, 0, 0, nullptr, two_groups.data(), 0, 0, g_in1.data(), &infeasible_k));
  EXPECT_EQ(infeasible_k, 0);

  // 5. Invalid arguments.
  EXPECT_EQ(-1, FLC_BuildNestedInnerFolds(outer.data(), -1, 0, 0, nullptr, nullptr, 0, 0, inner1.data(), &k1));
  EXPECT_EQ(-1, FLC_BuildNestedInnerFolds(outer.data(), n, 256, 0, nullptr, nullptr, 0, 0, inner1.data(), &k1));
  EXPECT_EQ(-1, FLC_BuildNestedInnerFolds(outer.data(), n, 0, 1, nullptr, nullptr, 0, 0, inner1.data(), &k1));
  EXPECT_EQ(-1, FLC_BuildNestedInnerFolds(outer.data(), n, 0, 0, nullptr, nullptr, 2, 0, inner1.data(), &k1));
  EXPECT_EQ(-1, FLC_BuildNestedInnerFolds(outer.data(), n, 0, 0, nullptr, nullptr, 0, 0, inner1.data(), nullptr));
}

TEST(EnsembleL2Stacker, BuildL2InnerEarlyStopSplitGroupStratifiedRegressionMonotonicAndEdgeCases) {
  // 1. Group-aware binary classification: zero group leakage, preserves both classes in train, deterministic.
  const int64_t n = 200;
  std::vector<int64_t> groups(static_cast<size_t>(n));
  std::vector<double> y_bin(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) {
    groups[static_cast<size_t>(i)] = (i / 10) * 100 + 7;
    y_bin[static_cast<size_t>(i)] = (i % 5 == 0) ? 1.0 : 0.0;
  }
  std::vector<uint8_t> m1(static_cast<size_t>(n)), m2(static_cast<size_t>(n));
  int64_t nv1 = -1, nv2 = -1;
  ASSERT_EQ(0, FLC_BuildL2InnerEarlyStopSplit(n, y_bin.data(), groups.data(), 1, 0.15, 7919, m1.data(), &nv1));
  ASSERT_EQ(0, FLC_BuildL2InnerEarlyStopSplit(n, y_bin.data(), groups.data(), 1, 0.15, 7919, m2.data(), &nv2));
  EXPECT_EQ(nv1, nv2);
  EXPECT_EQ(m1, m2);
  EXPECT_GT(nv1, 0);
  EXPECT_LT(nv1, n);

  // NULL out_n_valid must succeed identically.
  std::vector<uint8_t> m_null(static_cast<size_t>(n));
  ASSERT_EQ(0, FLC_BuildL2InnerEarlyStopSplit(n, y_bin.data(), groups.data(), 1, 0.15, 7919, m_null.data(), nullptr));
  EXPECT_EQ(m1, m_null);

  std::unordered_map<int64_t, uint8_t> grp_side;
  int train_pos = 0, train_neg = 0;
  for (int64_t i = 0; i < n; ++i) {
    auto it = grp_side.find(groups[static_cast<size_t>(i)]);
    if (it == grp_side.end()) {
      grp_side.emplace(groups[static_cast<size_t>(i)], m1[static_cast<size_t>(i)]);
    } else {
      EXPECT_EQ(it->second, m1[static_cast<size_t>(i)]);
    }
    if (m1[static_cast<size_t>(i)] == 0) {
      if (y_bin[static_cast<size_t>(i)] > 0.5) ++train_pos;
      else ++train_neg;
    }
  }
  EXPECT_GT(train_pos, 0);
  EXPECT_GT(train_neg, 0);

  // Oversized group (80 rows in group 0, 20 rows in group 1): fallback picks smallest group (20 rows) cleanly!
  std::vector<int64_t> skewed_g(100, 0);
  for (size_t i = 80; i < 100; ++i) skewed_g[i] = 1;
  std::vector<uint8_t> m_skew(100);
  int64_t nv_skew = -1;
  ASSERT_EQ(0, FLC_BuildL2InnerEarlyStopSplit(100, nullptr, skewed_g.data(), 0, 0.15, 7, m_skew.data(), &nv_skew));
  EXPECT_EQ(nv_skew, 20);
  for (size_t i = 0; i < 80; ++i) EXPECT_EQ(m_skew[i], 0);
  for (size_t i = 80; i < 100; ++i) EXPECT_EQ(m_skew[i], 1);

  // Single group must return infeasible (nv == 0, all zeros).
  std::vector<int64_t> one_group(static_cast<size_t>(n), 42);
  int64_t nv_single = -1;
  ASSERT_EQ(0, FLC_BuildL2InnerEarlyStopSplit(n, y_bin.data(), one_group.data(), 1, 0.15, 7919, m1.data(), &nv_single));
  EXPECT_EQ(nv_single, 0);
  EXPECT_EQ(std::count(m1.begin(), m1.end(), uint8_t{1}), 0);

  // 2. Stratified binary without groups + two-row binary edge case.
  int64_t nv_stratified = -1;
  ASSERT_EQ(0, FLC_BuildL2InnerEarlyStopSplit(n, y_bin.data(), nullptr, 1, 0.15, 7919, m1.data(), &nv_stratified));
  int val_pos = 0, val_neg = 0;
  for (int64_t i = 0; i < n; ++i) {
    if (m1[static_cast<size_t>(i)] == 1) {
      if (y_bin[static_cast<size_t>(i)] > 0.5) ++val_pos;
      else ++val_neg;
    }
  }
  EXPECT_EQ(val_pos + val_neg, nv_stratified);
  EXPECT_EQ(val_pos, 6);
  EXPECT_EQ(val_neg, 24);

  const std::vector<double> y_two = {0.0, 1.0};
  std::vector<uint8_t> m_two(2);
  int64_t nv_two = -1;
  ASSERT_EQ(0, FLC_BuildL2InnerEarlyStopSplit(2, y_two.data(), nullptr, 1, 0.15, 7, m_two.data(), &nv_two));
  EXPECT_EQ(nv_two, 1);

  // 3. Regression random split: monotonic in valid_frac + half-to-even rounding + small sizes.
  std::vector<uint8_t> m100(100);
  int64_t nv02 = 0, nv15 = 0, nv67 = 0, nv68 = 0;
  ASSERT_EQ(0, FLC_BuildL2InnerEarlyStopSplit(100, nullptr, nullptr, 0, 0.02, 1, m100.data(), &nv02));
  ASSERT_EQ(0, FLC_BuildL2InnerEarlyStopSplit(100, nullptr, nullptr, 0, 0.15, 1, m100.data(), &nv15));
  ASSERT_EQ(0, FLC_BuildL2InnerEarlyStopSplit(100, nullptr, nullptr, 0, 0.67, 1, m100.data(), &nv67));
  ASSERT_EQ(0, FLC_BuildL2InnerEarlyStopSplit(100, nullptr, nullptr, 0, 0.68, 1, m100.data(), &nv68));
  EXPECT_EQ(nv02, 2);
  EXPECT_EQ(nv15, 15);
  EXPECT_EQ(nv67, 67);
  EXPECT_EQ(nv68, 68);

  // Half-to-even rounding check: 30 * 0.15 = 4.5 -> 4 (matches Python round()).
  std::vector<uint8_t> m30(30);
  int64_t nv30 = -1;
  ASSERT_EQ(0, FLC_BuildL2InnerEarlyStopSplit(30, nullptr, nullptr, 0, 0.15, 1, m30.data(), &nv30));
  EXPECT_EQ(nv30, 4);

  // Small regression splits (n=2, n=5).
  std::vector<uint8_t> m5(5);
  int64_t nv5 = -1;
  ASSERT_EQ(0, FLC_BuildL2InnerEarlyStopSplit(5, nullptr, nullptr, 0, 0.15, 1, m5.data(), &nv5));
  EXPECT_EQ(nv5, 1);

  // 4. n_train < 2 is cleanly infeasible; invalid args rejected.
  int64_t nv_tiny = -1;
  ASSERT_EQ(0, FLC_BuildL2InnerEarlyStopSplit(1, y_bin.data(), nullptr, 1, 0.15, 7919, m1.data(), &nv_tiny));
  EXPECT_EQ(nv_tiny, 0);
  EXPECT_EQ(-1, FLC_BuildL2InnerEarlyStopSplit(-1, nullptr, nullptr, 0, 0.15, 0, m1.data(), &nv_tiny));
  EXPECT_EQ(-1, FLC_BuildL2InnerEarlyStopSplit(10, nullptr, nullptr, 1, 0.15, 0, m1.data(), &nv_tiny));
  EXPECT_EQ(-1, FLC_BuildL2InnerEarlyStopSplit(10, nullptr, nullptr, 2, 0.15, 0, m1.data(), &nv_tiny));
  EXPECT_EQ(-1, FLC_BuildL2InnerEarlyStopSplit(10, nullptr, nullptr, 0, 0.0, 0, m1.data(), &nv_tiny));
  EXPECT_EQ(-1, FLC_BuildL2InnerEarlyStopSplit(10, nullptr, nullptr, 0, 1.0, 0, m1.data(), &nv_tiny));
  EXPECT_EQ(-1, FLC_BuildL2InnerEarlyStopSplit(10, nullptr, nullptr, 0, 0.15, 0, nullptr, &nv_tiny));
}
