/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/utils/common.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

void ExpectBitIdentical(const std::vector<double>& a, const std::vector<double>& b, const std::string& ctx) {
  ASSERT_EQ(a.size(), b.size()) << ctx;
  if (!a.empty()) {
    ASSERT_EQ(0, std::memcmp(a.data(), b.data(), a.size() * sizeof(double))) << ctx;
  }
}

uint16_t FloatToHalfBits(float f) {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xffu) - 127 + 15;
  uint32_t mant = bits & 0x007fffffu;
  if ((bits & 0x7fffffffu) == 0) {
    return static_cast<uint16_t>(sign);
  }
  if (((bits >> 23) & 0xffu) == 0xffu) {
    return static_cast<uint16_t>(sign | 0x7c00u | (mant != 0 ? 0x0200u : 0u));
  }
  if (exp <= 0) {
    return static_cast<uint16_t>(sign);
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7c00u);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

struct MixedColumnFixture {
  int32_t nrow = 0;
  int32_t ncol = 16;

  std::vector<double> c_f64;
  std::vector<float> c_f32;
  std::vector<uint16_t> c_f16;
  std::vector<int8_t> c_i8;
  std::vector<int16_t> c_i16;
  std::vector<int32_t> c_i32;
  std::vector<int64_t> c_i64;
  std::vector<uint8_t> c_u8;
  std::vector<uint16_t> c_u16;
  std::vector<uint32_t> c_u32;
  std::vector<uint64_t> c_u64;
  std::vector<uint8_t> c_bool;
  // Categorical int8 with negative codes (-1) -> NaN
  std::vector<int8_t> c_cat8;
  // Categorical int16 with negative codes (-1) -> NaN
  std::vector<int16_t> c_cat16;
  // Strided float32 (stride = 2 * sizeof(float)) with NA mask
  std::vector<float> c_strided_f32_backing;
  std::vector<uint8_t> c_strided_na_mask;
  // Reversed (negative-stride) int64 with NA mask
  std::vector<int64_t> c_rev_i64_backing;
  std::vector<uint8_t> c_rev_na_mask;

  std::vector<const void*> col_data;
  std::vector<const uint8_t*> col_na_mask;
  std::vector<int> col_dtypes;
  std::vector<int64_t> col_strides;
  std::vector<int> col_flags;

  // Equivalent row-major float64 matrix for bit-exact parity comparison
  std::vector<double> dense_f64;
  std::vector<float> labels;

  void Init(int32_t n, int seed_offset = 0) {
    nrow = n;
    const double kNaN = std::numeric_limits<double>::quiet_NaN();

    c_f64.resize(static_cast<size_t>(n));
    c_f32.resize(static_cast<size_t>(n));
    c_f16.resize(static_cast<size_t>(n));
    c_i8.resize(static_cast<size_t>(n));
    c_i16.resize(static_cast<size_t>(n));
    c_i32.resize(static_cast<size_t>(n));
    c_i64.resize(static_cast<size_t>(n));
    c_u8.resize(static_cast<size_t>(n));
    c_u16.resize(static_cast<size_t>(n));
    c_u32.resize(static_cast<size_t>(n));
    c_u64.resize(static_cast<size_t>(n));
    c_bool.resize(static_cast<size_t>(n));
    c_cat8.resize(static_cast<size_t>(n));
    c_cat16.resize(static_cast<size_t>(n));
    c_strided_f32_backing.assign(static_cast<size_t>(n) * 2, -999.0f);
    c_strided_na_mask.assign(static_cast<size_t>(n), 0);
    c_rev_i64_backing.resize(static_cast<size_t>(n));
    c_rev_na_mask.assign(static_cast<size_t>(n), 0);
    dense_f64.resize(static_cast<size_t>(n) * static_cast<size_t>(ncol));
    labels.resize(static_cast<size_t>(n));

    for (int32_t i = 0; i < n; ++i) {
      const int k = i + seed_offset;
      const size_t ui = static_cast<size_t>(i);
      c_f64[ui] = (k % 17 == 0) ? kNaN : (std::sin(0.13 * k) * 3.0);
      if (k % 29 == 0) {
        c_f64[ui] = 1e-40;  // subnormal/near-zero test
      }
      c_f32[ui] = (k % 19 == 0) ? std::numeric_limits<float>::quiet_NaN()
                                : static_cast<float>(std::cos(0.17 * k) * 2.5);
      const float h_src = static_cast<float>((k % 21) - 10) * 0.25f;
      c_f16[ui] = (k % 23 == 0) ? 0x7e00u : FloatToHalfBits(h_src);
      c_i8[ui] = static_cast<int8_t>((k * 7) % 100 - 50);
      c_i16[ui] = static_cast<int16_t>((k * 13) % 1000 - 500);
      c_i32[ui] = (k * 31) % 100000 - 50000;
      c_i64[ui] = static_cast<int64_t>(k) * 1000003LL - 50000000LL;
      c_u8[ui] = static_cast<uint8_t>((k * 11) % 200);
      c_u16[ui] = static_cast<uint16_t>((k * 17) % 5000);
      c_u32[ui] = static_cast<uint32_t>((k * 23) % 100000);
      c_u64[ui] = static_cast<uint64_t>(k + 1) * 997ULL;
      c_bool[ui] = static_cast<uint8_t>((k % 3 == 0) ? 0 : ((k % 3 == 1) ? 1 : 7));  // nonzero = true
      c_cat8[ui] = static_cast<int8_t>((k % 11 == 0) ? -1 : (k % 8));
      c_cat16[ui] = static_cast<int16_t>((k % 13 == 0) ? -1 : (k % 200));

      c_strided_f32_backing[ui * 2] = static_cast<float>(std::sin(0.29 * k));
      c_strided_na_mask[ui] = static_cast<uint8_t>(k % 9 == 0 ? 1 : 0);

      // Fill reversed buffer so row i reads c_rev_i64_backing[n - 1 - i]
      const int64_t rev_val = static_cast<int64_t>((k % 50) - 25);
      c_rev_i64_backing[static_cast<size_t>(n - 1 - i)] = rev_val;
      c_rev_na_mask[ui] = static_cast<uint8_t>(k % 7 == 0 ? 1 : 0);

      double* row = dense_f64.data() + ui * static_cast<size_t>(ncol);
      row[0] = c_f64[ui];
      row[1] = static_cast<double>(c_f32[ui]);
      row[2] = static_cast<double>(Falcata::Common::HalfBitsToFloat(c_f16[ui]));
      row[3] = static_cast<double>(c_i8[ui]);
      row[4] = static_cast<double>(c_i16[ui]);
      row[5] = static_cast<double>(c_i32[ui]);
      row[6] = static_cast<double>(c_i64[ui]);
      row[7] = static_cast<double>(c_u8[ui]);
      row[8] = static_cast<double>(c_u16[ui]);
      row[9] = static_cast<double>(c_u32[ui]);
      row[10] = static_cast<double>(c_u64[ui]);
      row[11] = (c_bool[ui] != 0) ? 1.0 : 0.0;
      row[12] = (c_cat8[ui] < 0) ? kNaN : static_cast<double>(c_cat8[ui]);
      row[13] = (c_cat16[ui] < 0) ? kNaN : static_cast<double>(c_cat16[ui]);
      row[14] = (c_strided_na_mask[ui] != 0) ? kNaN : static_cast<double>(c_strided_f32_backing[ui * 2]);
      row[15] = (c_rev_na_mask[ui] != 0) ? kNaN : static_cast<double>(rev_val);

      double y = 0.0;
      if (!std::isnan(row[0])) y += row[0];
      if (!std::isnan(row[1])) y += 0.5 * row[1];
      y += 0.01 * row[3] + (row[11] > 0.5 ? 0.3 : -0.3);
      if (!std::isnan(row[12])) y += 0.2 * row[12];
      labels[ui] = static_cast<float>(y);
    }

    col_data = {
        c_f64.data(),
        c_f32.data(),
        c_f16.data(),
        c_i8.data(),
        c_i16.data(),
        c_i32.data(),
        c_i64.data(),
        c_u8.data(),
        c_u16.data(),
        c_u32.data(),
        c_u64.data(),
        c_bool.data(),
        c_cat8.data(),
        c_cat16.data(),
        c_strided_f32_backing.data(),
        n > 0 ? (c_rev_i64_backing.data() + (n - 1)) : nullptr,
    };
    col_na_mask = {
        nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr,
        c_strided_na_mask.data(),
        c_rev_na_mask.data(),
    };
    col_dtypes = {
        C_API_DTYPE_FLOAT64,
        C_API_DTYPE_FLOAT32,
        C_API_DTYPE_FLOAT16,
        C_API_DTYPE_INT8,
        C_API_DTYPE_INT16,
        C_API_DTYPE_INT32,
        C_API_DTYPE_INT64,
        C_API_DTYPE_UINT8,
        C_API_DTYPE_UINT16,
        C_API_DTYPE_UINT32,
        C_API_DTYPE_UINT64,
        C_API_DTYPE_BOOL,
        C_API_DTYPE_INT8,
        C_API_DTYPE_INT16,
        C_API_DTYPE_FLOAT32,
        C_API_DTYPE_INT64,
    };
    col_strides = {
        sizeof(double),
        sizeof(float),
        sizeof(uint16_t),
        sizeof(int8_t),
        sizeof(int16_t),
        sizeof(int32_t),
        sizeof(int64_t),
        sizeof(uint8_t),
        sizeof(uint16_t),
        sizeof(uint32_t),
        sizeof(uint64_t),
        sizeof(uint8_t),
        sizeof(int8_t),
        sizeof(int16_t),
        static_cast<int64_t>(2 * sizeof(float)),
        -static_cast<int64_t>(sizeof(int64_t)),
    };
    col_flags = {
        C_API_COLUMN_FLAG_NONE, C_API_COLUMN_FLAG_NONE, C_API_COLUMN_FLAG_NONE, C_API_COLUMN_FLAG_NONE,
        C_API_COLUMN_FLAG_NONE, C_API_COLUMN_FLAG_NONE, C_API_COLUMN_FLAG_NONE, C_API_COLUMN_FLAG_NONE,
        C_API_COLUMN_FLAG_NONE, C_API_COLUMN_FLAG_NONE, C_API_COLUMN_FLAG_NONE, C_API_COLUMN_FLAG_NONE,
        C_API_COLUMN_FLAG_NEG_IS_NA,
        C_API_COLUMN_FLAG_NEG_IS_NA,
        C_API_COLUMN_FLAG_NONE,
        C_API_COLUMN_FLAG_NONE,
    };
  }
};

std::string SaveModelString(BoosterHandle booster) {
  int64_t out_len = 0;
  EXPECT_EQ(0, FLC_BoosterSaveModelToString(booster, 0, 0, C_API_FEATURE_IMPORTANCE_SPLIT, 0, &out_len, nullptr));
  std::string buf(static_cast<size_t>(out_len), '\0');
  EXPECT_EQ(0, FLC_BoosterSaveModelToString(booster, 0, 0, C_API_FEATURE_IMPORTANCE_SPLIT,
                                            out_len, &out_len, buf.data()));
  return buf;
}

}  // namespace

TEST(ColumnArraysTest, DatasetCreateMatchesMatAllDTypesAndLUTs) {
  for (int32_t nrow : {200, 1200}) {
    for (bool linear_tree : {false, true}) {
      for (bool zero_as_missing : {false, true}) {
        if (linear_tree && zero_as_missing) {
          continue;
        }
        MixedColumnFixture train_fix;
        train_fix.Init(nrow, 0);
        MixedColumnFixture valid_fix;
        valid_fix.Init(nrow / 2, 10000);

        std::string ds_params = "verbosity=-1 num_threads=2 min_data_in_bin=1 categorical_column=12,13";
        if (linear_tree) {
          ds_params += " linear_tree=true";
        }
        if (zero_as_missing) {
          ds_params += " zero_as_missing=true";
        }

        DatasetHandle ds_mat = nullptr;
        ASSERT_EQ(0, FLC_DatasetCreateFromMat(train_fix.dense_f64.data(), C_API_DTYPE_FLOAT64,
                                              train_fix.nrow, train_fix.ncol, 1,
                                              ds_params.c_str(), nullptr, &ds_mat));
        ASSERT_EQ(0, FLC_DatasetSetField(ds_mat, "label", train_fix.labels.data(), train_fix.nrow, C_API_DTYPE_FLOAT32));

        DatasetHandle ds_col = nullptr;
        ASSERT_EQ(0, FLC_DatasetCreateFromColumnArrays(train_fix.nrow, train_fix.ncol,
                                                       train_fix.col_data.data(),
                                                       train_fix.col_na_mask.data(),
                                                       train_fix.col_dtypes.data(),
                                                       train_fix.col_strides.data(),
                                                       train_fix.col_flags.data(),
                                                       ds_params.c_str(), nullptr, &ds_col));
        ASSERT_EQ(0, FLC_DatasetSetField(ds_col, "label", train_fix.labels.data(), train_fix.nrow, C_API_DTYPE_FLOAT32));

        // Validation datasets with reference
        DatasetHandle val_mat = nullptr;
        ASSERT_EQ(0, FLC_DatasetCreateFromMat(valid_fix.dense_f64.data(), C_API_DTYPE_FLOAT64,
                                              valid_fix.nrow, valid_fix.ncol, 1,
                                              ds_params.c_str(), ds_mat, &val_mat));
        ASSERT_EQ(0, FLC_DatasetSetField(val_mat, "label", valid_fix.labels.data(), valid_fix.nrow, C_API_DTYPE_FLOAT32));

        DatasetHandle val_col = nullptr;
        ASSERT_EQ(0, FLC_DatasetCreateFromColumnArrays(valid_fix.nrow, valid_fix.ncol,
                                                       valid_fix.col_data.data(),
                                                       valid_fix.col_na_mask.data(),
                                                       valid_fix.col_dtypes.data(),
                                                       valid_fix.col_strides.data(),
                                                       valid_fix.col_flags.data(),
                                                       ds_params.c_str(), ds_col, &val_col));
        ASSERT_EQ(0, FLC_DatasetSetField(val_col, "label", valid_fix.labels.data(), valid_fix.nrow, C_API_DTYPE_FLOAT32));

        std::string train_params = "device_type=cpu verbosity=-1 num_threads=2 objective=regression "
                                   "num_leaves=15 min_data_in_leaf=5 learning_rate=0.1 seed=42";
        if (linear_tree) {
          train_params += " linear_tree=true";
        }
        if (zero_as_missing) {
          train_params += " zero_as_missing=true";
        }

        BoosterHandle bst_mat = nullptr;
        BoosterHandle bst_col = nullptr;
        ASSERT_EQ(0, FLC_BoosterCreate(ds_mat, train_params.c_str(), &bst_mat));
        ASSERT_EQ(0, FLC_BoosterCreate(ds_col, train_params.c_str(), &bst_col));
        ASSERT_EQ(0, FLC_BoosterAddValidData(bst_mat, val_mat));
        ASSERT_EQ(0, FLC_BoosterAddValidData(bst_col, val_col));

        for (int iter = 0; iter < 8; ++iter) {
          int fin1 = 0, fin2 = 0;
          ASSERT_EQ(0, FLC_BoosterUpdateOneIter(bst_mat, &fin1));
          ASSERT_EQ(0, FLC_BoosterUpdateOneIter(bst_col, &fin2));
          ASSERT_EQ(fin1, fin2);
        }

        EXPECT_EQ(SaveModelString(bst_mat), SaveModelString(bst_col))
            << "nrow=" << nrow << " linear=" << linear_tree << " zero_as_missing=" << zero_as_missing;

        // Also compare inner validation predictions
        int64_t len1 = 0, len2 = 0;
        std::vector<double> vp1(static_cast<size_t>(valid_fix.nrow));
        std::vector<double> vp2(static_cast<size_t>(valid_fix.nrow));
        ASSERT_EQ(0, FLC_BoosterGetPredict(bst_mat, 1, &len1, vp1.data()));
        ASSERT_EQ(0, FLC_BoosterGetPredict(bst_col, 1, &len2, vp2.data()));
        ASSERT_EQ(len1, len2);
        ExpectBitIdentical(vp1, vp2, "valid inner predict");

        ASSERT_EQ(0, FLC_BoosterFree(bst_mat));
        ASSERT_EQ(0, FLC_BoosterFree(bst_col));
        ASSERT_EQ(0, FLC_DatasetFree(val_mat));
        ASSERT_EQ(0, FLC_DatasetFree(val_col));
        ASSERT_EQ(0, FLC_DatasetFree(ds_mat));
        ASSERT_EQ(0, FLC_DatasetFree(ds_col));
      }
    }
  }
}

TEST(ColumnArraysTest, PredictForColumnArraysMatchesMatAllModesAndShapes) {
  MixedColumnFixture train_fix;
  train_fix.Init(600, 0);

  for (const std::string objective : {"regression", "multiclass"}) {
    for (bool zero_as_missing : {false, true}) {
      std::string ds_params = "verbosity=-1 num_threads=2 min_data_in_bin=1 categorical_column=12,13";
      if (zero_as_missing) {
        ds_params += " zero_as_missing=true";
      }
      DatasetHandle ds = nullptr;
      ASSERT_EQ(0, FLC_DatasetCreateFromColumnArrays(train_fix.nrow, train_fix.ncol,
                                                     train_fix.col_data.data(),
                                                     train_fix.col_na_mask.data(),
                                                     train_fix.col_dtypes.data(),
                                                     train_fix.col_strides.data(),
                                                     train_fix.col_flags.data(),
                                                     ds_params.c_str(), nullptr, &ds));
      std::vector<float> y = train_fix.labels;
      if (objective == "multiclass") {
        for (size_t i = 0; i < y.size(); ++i) {
          y[i] = static_cast<float>(i % 3);
        }
      }
      ASSERT_EQ(0, FLC_DatasetSetField(ds, "label", y.data(), train_fix.nrow, C_API_DTYPE_FLOAT32));

      std::string train_params = "device_type=cpu verbosity=-1 num_threads=2 num_leaves=15 "
                                 "min_data_in_leaf=5 learning_rate=0.1 seed=42 objective=" + objective;
      if (objective == "multiclass") {
        train_params += " num_class=3";
      }
      if (zero_as_missing) {
        train_params += " zero_as_missing=true";
      }
      BoosterHandle booster = nullptr;
      ASSERT_EQ(0, FLC_BoosterCreate(ds, train_params.c_str(), &booster));
      for (int iter = 0; iter < 10; ++iter) {
        int fin = 0;
        ASSERT_EQ(0, FLC_BoosterUpdateOneIter(booster, &fin));
      }
      ASSERT_EQ(0, FLC_DatasetFree(ds));

      for (int32_t nrow : {0, 1, 3, 4, 64, 65, 300}) {
        MixedColumnFixture test_fix;
        test_fix.Init(nrow, 5000 + nrow);

        for (int predict_type : {C_API_PREDICT_NORMAL, C_API_PREDICT_RAW_SCORE,
                                 C_API_PREDICT_LEAF_INDEX, C_API_PREDICT_CONTRIB}) {
          int64_t expected_len = 0;
          ASSERT_EQ(0, FLC_BoosterCalcNumPredict(booster, nrow, predict_type, 0, 0, &expected_len));
          std::vector<double> out_mat(static_cast<size_t>(expected_len), -1.0);
          std::vector<double> out_col(static_cast<size_t>(expected_len), -2.0);
          int64_t len_mat = -1, len_col = -1;

          const char* pred_param = (predict_type == C_API_PREDICT_RAW_SCORE && nrow == 65)
                                       ? "num_threads=2 pred_early_stop=true pred_early_stop_freq=2"
                                       : "num_threads=2";
          ASSERT_EQ(0, FLC_BoosterPredictForMat(booster, test_fix.dense_f64.data(), C_API_DTYPE_FLOAT64,
                                                nrow, test_fix.ncol, 1, predict_type, 0, 0, pred_param,
                                                &len_mat, out_mat.data()));
          ASSERT_EQ(0, FLC_BoosterPredictForColumnArrays(booster, nrow, test_fix.ncol,
                                                         test_fix.col_data.data(),
                                                         test_fix.col_na_mask.data(),
                                                         test_fix.col_dtypes.data(),
                                                         test_fix.col_strides.data(),
                                                         test_fix.col_flags.data(),
                                                         predict_type, 0, 0, pred_param,
                                                         &len_col, out_col.data()));
          ASSERT_EQ(expected_len, len_mat);
          ASSERT_EQ(expected_len, len_col);
          ExpectBitIdentical(out_mat, out_col,
                             "obj=" + objective + " z=" + std::to_string(zero_as_missing) +
                             " nrow=" + std::to_string(nrow) + " pt=" + std::to_string(predict_type));
        }
      }

      // Shape-check disabled: fewer columns (ncol < num_feature) and extra columns (ncol > num_feature)
      {
        MixedColumnFixture tf;
        tf.Init(10, 999);
        const int32_t few_cols = 8;
        int64_t expected_len = 0;
        ASSERT_EQ(0, FLC_BoosterCalcNumPredict(booster, tf.nrow, C_API_PREDICT_RAW_SCORE, 0, 0, &expected_len));
        std::vector<double> dense_few(static_cast<size_t>(tf.nrow) * static_cast<size_t>(few_cols));
        for (int32_t r = 0; r < tf.nrow; ++r) {
          for (int32_t c = 0; c < few_cols; ++c) {
            dense_few[static_cast<size_t>(r) * static_cast<size_t>(few_cols) + static_cast<size_t>(c)] =
                tf.dense_f64[static_cast<size_t>(r) * static_cast<size_t>(tf.ncol) + static_cast<size_t>(c)];
          }
        }
        std::vector<double> out_mat(static_cast<size_t>(expected_len));
        std::vector<double> out_col(static_cast<size_t>(expected_len));
        int64_t len_mat = 0, len_col = 0;
        ASSERT_EQ(0, FLC_BoosterPredictForMat(booster, dense_few.data(), C_API_DTYPE_FLOAT64,
                                              tf.nrow, few_cols, 1, C_API_PREDICT_RAW_SCORE, 0, 0,
                                              "predict_disable_shape_check=true", &len_mat, out_mat.data()));
        ASSERT_EQ(0, FLC_BoosterPredictForColumnArrays(booster, tf.nrow, few_cols,
                                                       tf.col_data.data(), tf.col_na_mask.data(),
                                                       tf.col_dtypes.data(), tf.col_strides.data(),
                                                       tf.col_flags.data(), C_API_PREDICT_RAW_SCORE, 0, 0,
                                                       "predict_disable_shape_check=true", &len_col, out_col.data()));
        ASSERT_EQ(len_mat, len_col);
        ExpectBitIdentical(out_mat, out_col, "predict_disable_shape_check few_cols");
      }

      ASSERT_EQ(0, FLC_BoosterFree(booster));
    }
  }
}

TEST(ColumnArraysTest, OptionalNullArgsAndBroadcastZeroStride) {
  const int32_t nrow = 128;
  const int32_t ncol = 3;
  std::vector<float> c0(nrow);
  double const_val = 2.5;
  std::vector<int32_t> c2(nrow);
  std::vector<double> dense(static_cast<size_t>(nrow) * ncol);
  std::vector<float> y(nrow);
  for (int32_t i = 0; i < nrow; ++i) {
    c0[i] = static_cast<float>(i) * 0.1f;
    c2[i] = i % 7;
    dense[static_cast<size_t>(i) * ncol + 0] = static_cast<double>(c0[i]);
    dense[static_cast<size_t>(i) * ncol + 1] = const_val;
    dense[static_cast<size_t>(i) * ncol + 2] = static_cast<double>(c2[i]);
    y[i] = c0[i] + static_cast<float>(c2[i]);
  }
  const void* col_data[3] = {c0.data(), &const_val, c2.data()};
  const int col_dtypes[3] = {C_API_DTYPE_FLOAT32, C_API_DTYPE_FLOAT64, C_API_DTYPE_INT32};
  const int64_t col_strides[3] = {sizeof(float), 0, sizeof(int32_t)};  // stride 0 = broadcast

  DatasetHandle ds_col = nullptr;
  ASSERT_EQ(0, FLC_DatasetCreateFromColumnArrays(nrow, ncol, col_data, nullptr, col_dtypes,
                                                 col_strides, nullptr, "verbosity=-1 min_data_in_bin=1",
                                                 nullptr, &ds_col));
  ASSERT_EQ(0, FLC_DatasetSetField(ds_col, "label", y.data(), nrow, C_API_DTYPE_FLOAT32));

  DatasetHandle ds_mat = nullptr;
  ASSERT_EQ(0, FLC_DatasetCreateFromMat(dense.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                        "verbosity=-1 min_data_in_bin=1", nullptr, &ds_mat));
  ASSERT_EQ(0, FLC_DatasetSetField(ds_mat, "label", y.data(), nrow, C_API_DTYPE_FLOAT32));

  BoosterHandle b1 = nullptr, b2 = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreate(ds_col, "verbosity=-1 num_leaves=7 min_data_in_leaf=2 seed=1", &b1));
  ASSERT_EQ(0, FLC_BoosterCreate(ds_mat, "verbosity=-1 num_leaves=7 min_data_in_leaf=2 seed=1", &b2));
  for (int i = 0; i < 4; ++i) {
    int f1 = 0, f2 = 0;
    ASSERT_EQ(0, FLC_BoosterUpdateOneIter(b1, &f1));
    ASSERT_EQ(0, FLC_BoosterUpdateOneIter(b2, &f2));
  }
  EXPECT_EQ(SaveModelString(b1), SaveModelString(b2));

  std::vector<double> p1(nrow), p2(nrow);
  int64_t l1 = 0, l2 = 0;
  ASSERT_EQ(0, FLC_BoosterPredictForColumnArrays(b1, nrow, ncol, col_data, nullptr, col_dtypes,
                                                 col_strides, nullptr, C_API_PREDICT_NORMAL, 0, 0, "",
                                                 &l1, p1.data()));
  ASSERT_EQ(0, FLC_BoosterPredictForMat(b2, dense.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                        C_API_PREDICT_NORMAL, 0, 0, "", &l2, p2.data()));
  ExpectBitIdentical(p1, p2, "broadcast stride 0 predict");

  ASSERT_EQ(0, FLC_BoosterFree(b1));
  ASSERT_EQ(0, FLC_BoosterFree(b2));
  ASSERT_EQ(0, FLC_DatasetFree(ds_col));
  ASSERT_EQ(0, FLC_DatasetFree(ds_mat));
}

TEST(ColumnArraysTest, ValidationErrors) {
  float col[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  const void* col_data[1] = {col};
  int dt_ok[1] = {C_API_DTYPE_FLOAT32};
  int dt_bad[1] = {99};
  int flag_neg[1] = {C_API_COLUMN_FLAG_NEG_IS_NA};
  int flag_bad[1] = {42};
  DatasetHandle ds = nullptr;

  EXPECT_EQ(-1, FLC_DatasetCreateFromColumnArrays(-1, 1, col_data, nullptr, dt_ok, nullptr, nullptr, "", nullptr, &ds));
  EXPECT_EQ(-1, FLC_DatasetCreateFromColumnArrays(4, -1, col_data, nullptr, dt_ok, nullptr, nullptr, "", nullptr, &ds));
  EXPECT_EQ(-1, FLC_DatasetCreateFromColumnArrays(4, 1, nullptr, nullptr, dt_ok, nullptr, nullptr, "", nullptr, &ds));
  EXPECT_EQ(-1, FLC_DatasetCreateFromColumnArrays(4, 1, col_data, nullptr, dt_bad, nullptr, nullptr, "", nullptr, &ds));
  EXPECT_EQ(-1, FLC_DatasetCreateFromColumnArrays(4, 1, col_data, nullptr, dt_ok, nullptr, flag_neg, "", nullptr, &ds));
  EXPECT_EQ(-1, FLC_DatasetCreateFromColumnArrays(4, 1, col_data, nullptr, dt_ok, nullptr, flag_bad, "", nullptr, &ds));
  EXPECT_EQ(-1, FLC_DatasetCreateFromColumnArrays(4, 1, col_data, nullptr, dt_ok, nullptr, nullptr,
                                                  "missing_sentinel=-1", nullptr, &ds));
}

TEST(ColumnArraysTest, UnalignedContiguousBuffers) {
  const int32_t nrow = 200;
  const int32_t ncol = 6;
  const double kNaN = std::numeric_limits<double>::quiet_NaN();

  // Allocate byte buffers shifted by +1 byte so every multi-byte column pointer is unaligned
  // while keeping contiguous element stride == sizeof(T).
  std::vector<uint8_t> buf_f64(static_cast<size_t>(nrow) * sizeof(double) + 1, 0);
  std::vector<uint8_t> buf_f32(static_cast<size_t>(nrow) * sizeof(float) + 1, 0);
  std::vector<uint8_t> buf_f16(static_cast<size_t>(nrow) * sizeof(uint16_t) + 1, 0);
  std::vector<uint8_t> buf_i64(static_cast<size_t>(nrow) * sizeof(int64_t) + 1, 0);
  std::vector<uint8_t> buf_u32(static_cast<size_t>(nrow) * sizeof(uint32_t) + 1, 0);
  std::vector<uint8_t> buf_cat16(static_cast<size_t>(nrow) * sizeof(int16_t) + 1, 0);
  std::vector<uint8_t> na_f32(static_cast<size_t>(nrow), 0);

  uint8_t* p_f64 = buf_f64.data() + 1;
  uint8_t* p_f32 = buf_f32.data() + 1;
  uint8_t* p_f16 = buf_f16.data() + 1;
  uint8_t* p_i64 = buf_i64.data() + 1;
  uint8_t* p_u32 = buf_u32.data() + 1;
  uint8_t* p_cat16 = buf_cat16.data() + 1;

  ASSERT_NE(0u, reinterpret_cast<uintptr_t>(p_f64) % alignof(double));
  ASSERT_NE(0u, reinterpret_cast<uintptr_t>(p_f32) % alignof(float));
  ASSERT_NE(0u, reinterpret_cast<uintptr_t>(p_f16) % alignof(uint16_t));
  ASSERT_NE(0u, reinterpret_cast<uintptr_t>(p_i64) % alignof(int64_t));
  ASSERT_NE(0u, reinterpret_cast<uintptr_t>(p_u32) % alignof(uint32_t));
  ASSERT_NE(0u, reinterpret_cast<uintptr_t>(p_cat16) % alignof(int16_t));

  std::vector<double> dense(static_cast<size_t>(nrow) * static_cast<size_t>(ncol));
  std::vector<float> y(static_cast<size_t>(nrow));

  for (int32_t i = 0; i < nrow; ++i) {
    const double vf64 = (i % 19 == 0) ? kNaN : (static_cast<double>((i * 23) % 97) * 0.125 - 5.0);
    const float vf32 = static_cast<float>((i * 11) % 53) * 0.25f - 6.0f;
    const uint8_t is_na = (i % 13 == 0) ? 1 : 0;
    na_f32[static_cast<size_t>(i)] = is_na;
    const uint16_t vf16 = FloatToHalfBits(static_cast<float>((i * 7) % 31) * 0.5f - 7.0f);
    const int64_t vi64 = static_cast<int64_t>((i * 37) % 401) - 200;
    const uint32_t vu32 = static_cast<uint32_t>((i * 17) % 500);
    const int16_t vcat16 = (i % 11 == 0) ? static_cast<int16_t>(-1) : static_cast<int16_t>(i % 12);

    std::memcpy(p_f64 + static_cast<size_t>(i) * sizeof(double), &vf64, sizeof(double));
    std::memcpy(p_f32 + static_cast<size_t>(i) * sizeof(float), &vf32, sizeof(float));
    std::memcpy(p_f16 + static_cast<size_t>(i) * sizeof(uint16_t), &vf16, sizeof(uint16_t));
    std::memcpy(p_i64 + static_cast<size_t>(i) * sizeof(int64_t), &vi64, sizeof(int64_t));
    std::memcpy(p_u32 + static_cast<size_t>(i) * sizeof(uint32_t), &vu32, sizeof(uint32_t));
    std::memcpy(p_cat16 + static_cast<size_t>(i) * sizeof(int16_t), &vcat16, sizeof(int16_t));

    double* row = dense.data() + static_cast<size_t>(i) * static_cast<size_t>(ncol);
    row[0] = vf64;
    row[1] = is_na ? kNaN : static_cast<double>(vf32);
    row[2] = static_cast<double>(Falcata::Common::HalfBitsToFloat(vf16));
    row[3] = static_cast<double>(vi64);
    row[4] = static_cast<double>(vu32);
    row[5] = (vcat16 < 0) ? kNaN : static_cast<double>(vcat16);
    y[static_cast<size_t>(i)] = static_cast<float>((std::isnan(vf64) ? 0.0 : vf64) + 0.01 * vi64 + 0.005 * vu32);
  }

  const void* col_data[6] = {p_f64, p_f32, p_f16, p_i64, p_u32, p_cat16};
  const uint8_t* col_na_mask[6] = {nullptr, na_f32.data(), nullptr, nullptr, nullptr, nullptr};
  const int col_dtypes[6] = {C_API_DTYPE_FLOAT64, C_API_DTYPE_FLOAT32, C_API_DTYPE_FLOAT16,
                             C_API_DTYPE_INT64, C_API_DTYPE_UINT32, C_API_DTYPE_INT16};
  const int col_flags[6] = {C_API_COLUMN_FLAG_NONE, C_API_COLUMN_FLAG_NONE, C_API_COLUMN_FLAG_NONE,
                            C_API_COLUMN_FLAG_NONE, C_API_COLUMN_FLAG_NONE, C_API_COLUMN_FLAG_NEG_IS_NA};

  const char* ds_param = "verbosity=-1 min_data_in_bin=1 categorical_feature=5 num_threads=2";
  DatasetHandle ds_col = nullptr;
  ASSERT_EQ(0, FLC_DatasetCreateFromColumnArrays(nrow, ncol, col_data, col_na_mask, col_dtypes,
                                                 nullptr, col_flags, ds_param, nullptr, &ds_col));
  ASSERT_EQ(0, FLC_DatasetSetField(ds_col, "label", y.data(), nrow, C_API_DTYPE_FLOAT32));

  DatasetHandle ds_mat = nullptr;
  ASSERT_EQ(0, FLC_DatasetCreateFromMat(dense.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                        ds_param, nullptr, &ds_mat));
  ASSERT_EQ(0, FLC_DatasetSetField(ds_mat, "label", y.data(), nrow, C_API_DTYPE_FLOAT32));

  const char* train_param = "objective=regression num_leaves=11 min_data_in_leaf=3 num_threads=2 verbosity=-1 seed=7";
  BoosterHandle b_col = nullptr, b_mat = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreate(ds_col, train_param, &b_col));
  ASSERT_EQ(0, FLC_BoosterCreate(ds_mat, train_param, &b_mat));
  for (int iter = 0; iter < 5; ++iter) {
    int f1 = 0, f2 = 0;
    ASSERT_EQ(0, FLC_BoosterUpdateOneIter(b_col, &f1));
    ASSERT_EQ(0, FLC_BoosterUpdateOneIter(b_mat, &f2));
  }
  ASSERT_EQ(SaveModelString(b_col), SaveModelString(b_mat));

  for (int predict_type : {C_API_PREDICT_NORMAL, C_API_PREDICT_RAW_SCORE,
                           C_API_PREDICT_LEAF_INDEX, C_API_PREDICT_CONTRIB}) {
    int64_t expected_len = 0;
    ASSERT_EQ(0, FLC_BoosterCalcNumPredict(b_col, nrow, predict_type, 0, 0, &expected_len));
    std::vector<double> out_col(static_cast<size_t>(expected_len));
    std::vector<double> out_mat(static_cast<size_t>(expected_len));
    int64_t len_col = 0, len_mat = 0;
    ASSERT_EQ(0, FLC_BoosterPredictForColumnArrays(b_col, nrow, ncol, col_data, col_na_mask,
                                                   col_dtypes, nullptr, col_flags, predict_type,
                                                   0, 0, "num_threads=2", &len_col, out_col.data()));
    ASSERT_EQ(0, FLC_BoosterPredictForMat(b_mat, dense.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                          predict_type, 0, 0, "num_threads=2", &len_mat, out_mat.data()));
    ASSERT_EQ(expected_len, len_col);
    ASSERT_EQ(expected_len, len_mat);
    ExpectBitIdentical(out_mat, out_col, "unaligned contiguous pt=" + std::to_string(predict_type));
  }

  ASSERT_EQ(0, FLC_BoosterFree(b_col));
  ASSERT_EQ(0, FLC_BoosterFree(b_mat));
  ASSERT_EQ(0, FLC_DatasetFree(ds_col));
  ASSERT_EQ(0, FLC_DatasetFree(ds_mat));
}
