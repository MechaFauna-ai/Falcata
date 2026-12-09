/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/c_api_compat.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace {

struct SyntheticModel {
  DatasetHandle dataset = nullptr;
  BoosterHandle booster = nullptr;
  int nrow = 0;
  int ncol = 0;
  std::vector<double> X_f64;

  void Build(const char* booster_params, int n_rows, int n_cols, int num_class, int num_rounds) {
    nrow = n_rows;
    ncol = n_cols;
    X_f64.resize(static_cast<size_t>(nrow) * static_cast<size_t>(ncol));
    std::vector<float> y(nrow);
    for (int i = 0; i < nrow; ++i) {
      for (int j = 0; j < ncol; ++j) {
        // Leave ~40% zeros so CSR matrices are genuinely sparse.
        const double raw = std::sin(0.31 * i + 1.17 * j) + 0.15 * j - 0.5;
        X_f64[static_cast<size_t>(i) * ncol + j] = ((i + j) % 5 < 2) ? 0.0 : raw;
      }
      if (num_class == 1) {
        y[i] = static_cast<float>(X_f64[static_cast<size_t>(i) * ncol] -
                                  0.4 * X_f64[static_cast<size_t>(i) * ncol + 1] > 0.0);
      } else {
        y[i] = static_cast<float>(i % num_class);
      }
    }
    ASSERT_EQ(0, FLC_DatasetCreateFromMat(X_f64.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                          "verbosity=-1 min_data_in_bin=1", nullptr, &dataset));
    ASSERT_EQ(0, FLC_DatasetSetField(dataset, "label", y.data(), nrow, C_API_DTYPE_FLOAT32));
    ASSERT_EQ(0, FLC_BoosterCreate(dataset, booster_params, &booster));
    for (int it = 0; it < num_rounds; ++it) {
      int finished = 0;
      ASSERT_EQ(0, FLC_BoosterUpdateOneIter(booster, &finished));
    }
  }

  ~SyntheticModel() {
    if (booster != nullptr) {
      FLC_BoosterFree(booster);
    }
    if (dataset != nullptr) {
      FLC_DatasetFree(dataset);
    }
  }
};

template <typename PtrT, typename DataT>
struct CSRSlice {
  std::vector<PtrT> indptr;
  std::vector<int32_t> indices;
  std::vector<DataT> data;
  int32_t nrow = 0;
  int32_t ncol = 0;

  static CSRSlice FromDense(const std::vector<double>& dense, int row_start, int n_rows, int n_cols) {
    CSRSlice s;
    s.nrow = n_rows;
    s.ncol = n_cols;
    s.indptr.resize(static_cast<size_t>(n_rows) + 1, 0);
    for (int i = 0; i < n_rows; ++i) {
      for (int j = 0; j < n_cols; ++j) {
        const double v = dense[static_cast<size_t>(row_start + i) * n_cols + j];
        if (v != 0.0) {
          s.indices.push_back(j);
          s.data.push_back(static_cast<DataT>(v));
        }
      }
      s.indptr[static_cast<size_t>(i) + 1] = static_cast<PtrT>(s.indices.size());
    }
    return s;
  }
};

void VerifyCSRFastMatchesCSR(BoosterHandle booster, const std::vector<double>& X_f64, int ncol,
                             int predict_type, int start_iter, int num_iter, const char* params) {
  const int batch_sizes[] = {0, 1, 3, 4, 17, 128};
  for (int data_type : {C_API_DTYPE_FLOAT64, C_API_DTYPE_FLOAT32}) {
    int64_t width = -1;
    FastConfigHandle fc = nullptr;
    ASSERT_EQ(0, FLC_BoosterPredictForCSRFastInit(
                     booster, predict_type, start_iter, num_iter, data_type, ncol, params, &width, &fc))
        << FLC_GetLastError();
    ASSERT_NE(fc, nullptr);

    int64_t expected_width = 0;
    ASSERT_EQ(0, FLC_BoosterCalcNumPredict(booster, 1, predict_type, start_iter, num_iter, &expected_width));
    EXPECT_EQ(width, expected_width);

    // 0-row (nindptr == 1) with nullptr pointers must succeed cleanly for both indptr types.
    for (int indptr_type : {C_API_DTYPE_INT32, C_API_DTYPE_INT64}) {
      int64_t zero_len = 42;
      ASSERT_EQ(0, FLC_BoosterPredictForCSRFast(fc, nullptr, indptr_type, nullptr, nullptr, 1, 0,
                                                &zero_len, nullptr))
          << FLC_GetLastError();
      EXPECT_EQ(0, zero_len);
      ASSERT_EQ(0, FLC_BoosterPredictForCSRFast(fc, nullptr, indptr_type, nullptr, nullptr, 1, 0,
                                                nullptr, nullptr))
          << FLC_GetLastError();
    }

    // All-zero matrix (nrow > 0, nelem == 0, indices == nullptr, data == nullptr).
    {
      std::vector<int32_t> zero_indptr(5, 0);
      const size_t total = 4 * static_cast<size_t>(width);
      std::vector<double> ref(total, -1.0);
      std::vector<double> got(total, -2.0);
      int64_t ref_len = 0;
      int64_t got_len = 0;
      ASSERT_EQ(0, FLC_BoosterPredictForCSR(booster, zero_indptr.data(), C_API_DTYPE_INT32, nullptr, nullptr,
                                            data_type, 5, 0, ncol, predict_type, start_iter, num_iter,
                                            params, &ref_len, ref.data()))
          << FLC_GetLastError();
      ASSERT_EQ(0, FLC_BoosterPredictForCSRFast(fc, zero_indptr.data(), C_API_DTYPE_INT32, nullptr, nullptr,
                                                5, 0, &got_len, got.data()))
          << FLC_GetLastError();
      EXPECT_EQ(got_len, ref_len);
      EXPECT_EQ(got, ref);
    }

    for (int indptr_type : {C_API_DTYPE_INT32, C_API_DTYPE_INT64}) {
      for (int nrow : batch_sizes) {
        if (nrow == 0) {
          continue;
        }
        const size_t total = static_cast<size_t>(nrow) * static_cast<size_t>(width);
        std::vector<double> ref(total, -123.0);
        std::vector<double> got(total, -456.0);
        std::vector<double> got_null_len(total, -789.0);
        int64_t ref_len = 0;
        int64_t got_len = 0;

        auto run_csr = [&](const void* indptr, const int32_t* indices, const void* data, int64_t nelem) {
          ASSERT_EQ(0, FLC_BoosterPredictForCSR(
                           booster, indptr, indptr_type, indices, data, data_type,
                           static_cast<int64_t>(nrow) + 1, nelem, ncol, predict_type,
                           start_iter, num_iter, params, &ref_len, ref.data()))
              << FLC_GetLastError();
          ASSERT_EQ(0, FLC_BoosterPredictForCSRFast(
                           fc, indptr, indptr_type, indices, data,
                           static_cast<int64_t>(nrow) + 1, nelem, &got_len, got.data()))
              << FLC_GetLastError();
          ASSERT_EQ(0, FLC_BoosterPredictForCSRFast(
                           fc, indptr, indptr_type, indices, data,
                           static_cast<int64_t>(nrow) + 1, nelem, nullptr, got_null_len.data()))
              << FLC_GetLastError();
        };

        if (data_type == C_API_DTYPE_FLOAT64 && indptr_type == C_API_DTYPE_INT32) {
          auto s = CSRSlice<int32_t, double>::FromDense(X_f64, 0, nrow, ncol);
          run_csr(s.indptr.data(), s.indices.data(), s.data.data(), static_cast<int64_t>(s.data.size()));
        } else if (data_type == C_API_DTYPE_FLOAT64 && indptr_type == C_API_DTYPE_INT64) {
          auto s = CSRSlice<int64_t, double>::FromDense(X_f64, 0, nrow, ncol);
          run_csr(s.indptr.data(), s.indices.data(), s.data.data(), static_cast<int64_t>(s.data.size()));
        } else if (data_type == C_API_DTYPE_FLOAT32 && indptr_type == C_API_DTYPE_INT32) {
          auto s = CSRSlice<int32_t, float>::FromDense(X_f64, 0, nrow, ncol);
          run_csr(s.indptr.data(), s.indices.data(), s.data.data(), static_cast<int64_t>(s.data.size()));
        } else {
          auto s = CSRSlice<int64_t, float>::FromDense(X_f64, 0, nrow, ncol);
          run_csr(s.indptr.data(), s.indices.data(), s.data.data(), static_cast<int64_t>(s.data.size()));
        }

        ASSERT_EQ(ref_len, static_cast<int64_t>(total));
        ASSERT_EQ(got_len, ref_len);
        EXPECT_EQ(got, ref) << "predict_type=" << predict_type << " dtype=" << data_type
                            << " indptr_type=" << indptr_type << " nrow=" << nrow;
        EXPECT_EQ(got_null_len, ref);
      }
    }

    ASSERT_EQ(0, FLC_FastConfigFree(fc));
  }
}

struct MixedColumnFixture {
  int32_t nrow = 0;
  int32_t ncol = 8;
  std::vector<double> c0_f64;
  std::vector<float> c1_f32;
  std::vector<int32_t> c2_i32_cat;   // neg_is_na
  std::vector<int16_t> c3_i16;
  std::vector<uint8_t> c4_u8;
  std::vector<uint8_t> c5_bool;
  std::vector<int64_t> c6_i64_nullable;
  std::vector<uint8_t> c6_na_mask;
  std::vector<double> c7_strided_backing;  // stride = 2 * sizeof(double)

  std::vector<const void*> col_data;
  std::vector<const uint8_t*> col_na_mask;
  std::vector<int> col_dtypes;
  std::vector<int64_t> col_strides;
  std::vector<int> col_flags;

  void Build(int32_t n) {
    nrow = n;
    c0_f64.resize(n);
    c1_f32.resize(n);
    c2_i32_cat.resize(n);
    c3_i16.resize(n);
    c4_u8.resize(n);
    c5_bool.resize(n);
    c6_i64_nullable.resize(n);
    c6_na_mask.resize(n);
    c7_strided_backing.resize(static_cast<size_t>(n) * 2);

    for (int32_t i = 0; i < n; ++i) {
      c0_f64[i] = std::sin(0.27 * i) * 3.0;
      c1_f32[i] = static_cast<float>(std::cos(0.41 * i) * 2.0);
      c2_i32_cat[i] = (i % 7 == 0) ? -1 : (i % 5);
      c3_i16[i] = static_cast<int16_t>((i * 13) % 100 - 50);
      c4_u8[i] = static_cast<uint8_t>((i * 7) % 250);
      c5_bool[i] = static_cast<uint8_t>(i % 2);
      c6_i64_nullable[i] = static_cast<int64_t>(i * 3 - 20);
      c6_na_mask[i] = static_cast<uint8_t>((i % 9 == 0) ? 1 : 0);
      c7_strided_backing[static_cast<size_t>(i) * 2] = (i % 11 == 0)
                                                           ? std::numeric_limits<double>::quiet_NaN()
                                                           : (0.1 * i - 5.0);
      c7_strided_backing[static_cast<size_t>(i) * 2 + 1] = 99999.0;
    }

    col_data = {
        c0_f64.data(), c1_f32.data(), c2_i32_cat.data(), c3_i16.data(),
        c4_u8.data(), c5_bool.data(), c6_i64_nullable.data(), c7_strided_backing.data(),
    };
    col_na_mask = {
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, c6_na_mask.data(), nullptr,
    };
    col_dtypes = {
        C_API_DTYPE_FLOAT64, C_API_DTYPE_FLOAT32, C_API_DTYPE_INT32, C_API_DTYPE_INT16,
        C_API_DTYPE_UINT8, C_API_DTYPE_BOOL, C_API_DTYPE_INT64, C_API_DTYPE_FLOAT64,
    };
    col_strides = {
        sizeof(double), sizeof(float), sizeof(int32_t), sizeof(int16_t),
        sizeof(uint8_t), sizeof(uint8_t), sizeof(int64_t), static_cast<int64_t>(2 * sizeof(double)),
    };
    col_flags = {
        C_API_COLUMN_FLAG_NONE, C_API_COLUMN_FLAG_NONE, C_API_COLUMN_FLAG_NEG_IS_NA, C_API_COLUMN_FLAG_NONE,
        C_API_COLUMN_FLAG_NONE, C_API_COLUMN_FLAG_NONE, C_API_COLUMN_FLAG_NONE, C_API_COLUMN_FLAG_NONE,
    };
  }
};

void VerifyColumnArraysFastMatchesColumnArrays(BoosterHandle booster, const MixedColumnFixture& fix,
                                               int predict_type, int start_iter, int num_iter,
                                               const char* params) {
  int64_t width = -1;
  FastConfigHandle fc = nullptr;
  ASSERT_EQ(0, FLC_BoosterPredictForColumnArraysFastInit(
                   booster, predict_type, start_iter, num_iter, fix.ncol, params, &width, &fc))
      << FLC_GetLastError();
  ASSERT_NE(fc, nullptr);

  int64_t expected_width = 0;
  ASSERT_EQ(0, FLC_BoosterCalcNumPredict(booster, 1, predict_type, start_iter, num_iter, &expected_width));
  EXPECT_EQ(width, expected_width);

  // nrow == 0 must succeed cleanly.
  int64_t zero_len = 99;
  ASSERT_EQ(0, FLC_BoosterPredictForColumnArraysFast(
                   fc, 0, fix.col_data.data(), fix.col_na_mask.data(), fix.col_dtypes.data(),
                   fix.col_strides.data(), fix.col_flags.data(), &zero_len, nullptr))
      << FLC_GetLastError();
  EXPECT_EQ(0, zero_len);

  const int batch_sizes[] = {1, 3, 4, 17, 128};
  for (int nrow : batch_sizes) {
    const size_t total = static_cast<size_t>(nrow) * static_cast<size_t>(width);
    std::vector<double> ref(total, -111.0);
    std::vector<double> got(total, -222.0);
    std::vector<double> got_null_len(total, -333.0);
    int64_t ref_len = 0;
    int64_t got_len = 0;

    ASSERT_EQ(0, FLC_BoosterPredictForColumnArrays(
                     booster, nrow, fix.ncol, fix.col_data.data(), fix.col_na_mask.data(),
                     fix.col_dtypes.data(), fix.col_strides.data(), fix.col_flags.data(),
                     predict_type, start_iter, num_iter, params, &ref_len, ref.data()))
        << FLC_GetLastError();
    ASSERT_EQ(0, FLC_BoosterPredictForColumnArraysFast(
                     fc, nrow, fix.col_data.data(), fix.col_na_mask.data(),
                     fix.col_dtypes.data(), fix.col_strides.data(), fix.col_flags.data(),
                     &got_len, got.data()))
        << FLC_GetLastError();
    ASSERT_EQ(0, FLC_BoosterPredictForColumnArraysFast(
                     fc, nrow, fix.col_data.data(), fix.col_na_mask.data(),
                     fix.col_dtypes.data(), fix.col_strides.data(), fix.col_flags.data(),
                     nullptr, got_null_len.data()))
        << FLC_GetLastError();

    ASSERT_EQ(ref_len, static_cast<int64_t>(total));
    ASSERT_EQ(got_len, ref_len);
    EXPECT_EQ(got, ref) << "predict_type=" << predict_type << " nrow=" << nrow;
    EXPECT_EQ(got_null_len, ref);
  }

  ASSERT_EQ(0, FLC_FastConfigFree(fc));
}

}  // namespace

TEST(PredictCSRFast, BitIdenticalBinaryMulticlassRegressionAndEarlyStop) {
  {
    SyntheticModel m;
    m.Build("objective=binary verbosity=-1 num_leaves=15 min_data_in_leaf=5 num_threads=2", 200, 10, 1, 14);
    for (int predict_type : {C_API_PREDICT_NORMAL, C_API_PREDICT_RAW_SCORE,
                             C_API_PREDICT_LEAF_INDEX, C_API_PREDICT_CONTRIB}) {
      VerifyCSRFastMatchesCSR(m.booster, m.X_f64, m.ncol, predict_type, 0, -1, "");
      VerifyCSRFastMatchesCSR(m.booster, m.X_f64, m.ncol, predict_type, 2, 6, "num_threads=1");
    }
    VerifyCSRFastMatchesCSR(m.booster, m.X_f64, m.ncol, C_API_PREDICT_NORMAL, 0, -1,
                            "pred_early_stop=true pred_early_stop_freq=2 pred_early_stop_margin=0.5");
    // Empty leaf range (start_iteration >= num_rounds -> width == 0)
    VerifyCSRFastMatchesCSR(m.booster, m.X_f64, m.ncol, C_API_PREDICT_LEAF_INDEX, 20, -1, "");
  }
  {
    SyntheticModel m;
    m.Build("objective=multiclass num_class=4 verbosity=-1 num_leaves=15 min_data_in_leaf=5 num_threads=2",
            200, 8, 4, 10);
    for (int predict_type : {C_API_PREDICT_NORMAL, C_API_PREDICT_RAW_SCORE,
                             C_API_PREDICT_LEAF_INDEX, C_API_PREDICT_CONTRIB}) {
      VerifyCSRFastMatchesCSR(m.booster, m.X_f64, m.ncol, predict_type, 0, -1, "");
    }
  }
  {
    SyntheticModel m;
    m.Build("objective=regression verbosity=-1 num_leaves=15 min_data_in_leaf=5 num_threads=1",
            200, 8, 1, 1);
    // Single-tree pred_leaf (width == 1)
    VerifyCSRFastMatchesCSR(m.booster, m.X_f64, m.ncol, C_API_PREDICT_LEAF_INDEX, 0, -1, "");
  }
}

TEST(PredictColumnArraysFast, BitIdenticalMixedDtypesAndModes) {
  MixedColumnFixture fix;
  fix.Build(200);
  std::vector<float> y_bin(fix.nrow);
  std::vector<float> y_mc(fix.nrow);
  for (int i = 0; i < fix.nrow; ++i) {
    y_bin[i] = static_cast<float>(fix.c0_f64[i] + fix.c1_f32[i] > 0.0);
    y_mc[i] = static_cast<float>(i % 4);
  }

  DatasetHandle ds = nullptr;
  ASSERT_EQ(0, FLC_DatasetCreateFromColumnArrays(
                   fix.nrow, fix.ncol, fix.col_data.data(), fix.col_na_mask.data(),
                   fix.col_dtypes.data(), fix.col_strides.data(), fix.col_flags.data(),
                   "verbosity=-1 min_data_in_bin=1 categorical_feature=2", nullptr, &ds))
      << FLC_GetLastError();
  ASSERT_EQ(0, FLC_DatasetSetField(ds, "label", y_bin.data(), fix.nrow, C_API_DTYPE_FLOAT32));

  BoosterHandle booster = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreate(ds, "objective=binary verbosity=-1 num_leaves=15 min_data_in_leaf=5 num_threads=2",
                                 &booster));
  for (int it = 0; it < 12; ++it) {
    int finished = 0;
    ASSERT_EQ(0, FLC_BoosterUpdateOneIter(booster, &finished));
  }

  for (int predict_type : {C_API_PREDICT_NORMAL, C_API_PREDICT_RAW_SCORE,
                           C_API_PREDICT_LEAF_INDEX, C_API_PREDICT_CONTRIB}) {
    VerifyColumnArraysFastMatchesColumnArrays(booster, fix, predict_type, 0, -1, "");
    VerifyColumnArraysFastMatchesColumnArrays(booster, fix, predict_type, 3, 5, "num_threads=1");
  }
  VerifyColumnArraysFastMatchesColumnArrays(
      booster, fix, C_API_PREDICT_NORMAL, 0, -1,
      "pred_early_stop=true pred_early_stop_freq=2 pred_early_stop_margin=0.5");
  // Empty leaf range (width == 0)
  VerifyColumnArraysFastMatchesColumnArrays(booster, fix, C_API_PREDICT_LEAF_INDEX, 20, -1, "");

  ASSERT_EQ(0, FLC_BoosterFree(booster));
  ASSERT_EQ(0, FLC_DatasetFree(ds));

  // Multiclass
  ASSERT_EQ(0, FLC_DatasetCreateFromColumnArrays(
                   fix.nrow, fix.ncol, fix.col_data.data(), fix.col_na_mask.data(),
                   fix.col_dtypes.data(), fix.col_strides.data(), fix.col_flags.data(),
                   "verbosity=-1 min_data_in_bin=1 categorical_feature=2", nullptr, &ds));
  ASSERT_EQ(0, FLC_DatasetSetField(ds, "label", y_mc.data(), fix.nrow, C_API_DTYPE_FLOAT32));
  ASSERT_EQ(0, FLC_BoosterCreate(
                   ds, "objective=multiclass num_class=4 verbosity=-1 num_leaves=15 min_data_in_leaf=5",
                   &booster));
  for (int it = 0; it < 8; ++it) {
    int finished = 0;
    ASSERT_EQ(0, FLC_BoosterUpdateOneIter(booster, &finished));
  }
  for (int predict_type : {C_API_PREDICT_NORMAL, C_API_PREDICT_RAW_SCORE,
                           C_API_PREDICT_LEAF_INDEX, C_API_PREDICT_CONTRIB}) {
    VerifyColumnArraysFastMatchesColumnArrays(booster, fix, predict_type, 0, -1, "");
  }
  ASSERT_EQ(0, FLC_BoosterFree(booster));
  ASSERT_EQ(0, FLC_DatasetFree(ds));
}

TEST(PredictColumnArraysFast, WideTableOverStackThreshold) {
  // Exercise ncol > 64 (heap fallback path in PredictColumnArraysFast).
  SyntheticModel m;
  m.Build("objective=regression verbosity=-1 num_leaves=15 min_data_in_leaf=5 num_threads=2", 128, 80, 1, 8);
  std::vector<std::vector<double>> cols(80, std::vector<double>(m.nrow));
  std::vector<const void*> col_ptrs(80);
  std::vector<int> col_dtypes(80, C_API_DTYPE_FLOAT64);
  for (int j = 0; j < 80; ++j) {
    for (int i = 0; i < m.nrow; ++i) {
      cols[j][i] = m.X_f64[static_cast<size_t>(i) * 80 + j];
    }
    col_ptrs[j] = cols[j].data();
  }

  FastConfigHandle fc = nullptr;
  int64_t width = 0;
  ASSERT_EQ(0, LGBM_BoosterPredictForColumnArraysFastInit(
                   m.booster, C_API_PREDICT_NORMAL, 0, -1, 80, "", &width, &fc))
      << FLC_GetLastError();
  ASSERT_EQ(width, 1);

  std::vector<double> ref(m.nrow), got(m.nrow);
  int64_t ref_len = 0, got_len = 0;
  ASSERT_EQ(0, FLC_BoosterPredictForColumnArrays(
                   m.booster, m.nrow, 80, col_ptrs.data(), nullptr, col_dtypes.data(), nullptr, nullptr,
                   C_API_PREDICT_NORMAL, 0, -1, "", &ref_len, ref.data()));
  ASSERT_EQ(0, LGBM_BoosterPredictForColumnArraysFast(
                   fc, m.nrow, col_ptrs.data(), nullptr, col_dtypes.data(), nullptr, nullptr,
                   &got_len, got.data()));
  EXPECT_EQ(got_len, ref_len);
  EXPECT_EQ(got, ref);
  ASSERT_EQ(0, FLC_FastConfigFree(fc));
}

TEST(PredictFastCSRAndCols, MutationInvalidationAndRefresh) {
  SyntheticModel m;
  m.Build("objective=binary verbosity=-1 num_leaves=7 min_data_in_leaf=5 num_threads=1", 150, 6, 1, 10);

  FastConfigHandle fc_csr_norm = nullptr;
  FastConfigHandle fc_csr_leaf = nullptr;
  FastConfigHandle fc_col_norm = nullptr;
  FastConfigHandle fc_col_leaf = nullptr;
  int64_t w = 0;
  ASSERT_EQ(0, FLC_BoosterPredictForCSRFastInit(
                   m.booster, C_API_PREDICT_NORMAL, 0, -1, C_API_DTYPE_FLOAT64, m.ncol, "", &w, &fc_csr_norm));
  ASSERT_EQ(0, FLC_BoosterPredictForCSRFastInit(
                   m.booster, C_API_PREDICT_LEAF_INDEX, 0, -1, C_API_DTYPE_FLOAT64, m.ncol, "", &w, &fc_csr_leaf));
  ASSERT_EQ(0, FLC_BoosterPredictForColumnArraysFastInit(
                   m.booster, C_API_PREDICT_NORMAL, 0, -1, m.ncol, "", &w, &fc_col_norm));
  ASSERT_EQ(0, FLC_BoosterPredictForColumnArraysFastInit(
                   m.booster, C_API_PREDICT_LEAF_INDEX, 0, -1, m.ncol, "", &w, &fc_col_leaf));

  const int n = 16;
  auto csr = CSRSlice<int32_t, double>::FromDense(m.X_f64, 0, n, m.ncol);
  std::vector<std::vector<double>> cols(m.ncol, std::vector<double>(n));
  std::vector<const void*> col_ptrs(m.ncol);
  std::vector<int> col_dtypes(m.ncol, C_API_DTYPE_FLOAT64);
  for (int j = 0; j < m.ncol; ++j) {
    for (int i = 0; i < n; ++i) {
      cols[j][i] = m.X_f64[static_cast<size_t>(i) * m.ncol + j];
    }
    col_ptrs[j] = cols[j].data();
  }

  auto check_all = [&]() {
    std::vector<double> ref_csr(n), got_csr(n), ref_col(n), got_col(n);
    int64_t l1 = 0, l2 = 0, l3 = 0, l4 = 0;
    ASSERT_EQ(0, FLC_BoosterPredictForCSR(
                     m.booster, csr.indptr.data(), C_API_DTYPE_INT32, csr.indices.data(), csr.data.data(),
                     C_API_DTYPE_FLOAT64, n + 1, static_cast<int64_t>(csr.data.size()), m.ncol,
                     C_API_PREDICT_NORMAL, 0, -1, "", &l1, ref_csr.data()));
    ASSERT_EQ(0, FLC_BoosterPredictForCSRFast(
                     fc_csr_norm, csr.indptr.data(), C_API_DTYPE_INT32, csr.indices.data(), csr.data.data(),
                     n + 1, static_cast<int64_t>(csr.data.size()), &l2, got_csr.data()));
    EXPECT_EQ(l1, l2);
    EXPECT_EQ(got_csr, ref_csr);

    ASSERT_EQ(0, FLC_BoosterPredictForColumnArrays(
                     m.booster, n, m.ncol, col_ptrs.data(), nullptr, col_dtypes.data(), nullptr, nullptr,
                     C_API_PREDICT_NORMAL, 0, -1, "", &l3, ref_col.data()));
    ASSERT_EQ(0, FLC_BoosterPredictForColumnArraysFast(
                     fc_col_norm, n, col_ptrs.data(), nullptr, col_dtypes.data(), nullptr, nullptr,
                     &l4, got_col.data()));
    EXPECT_EQ(l3, l4);
    EXPECT_EQ(got_col, ref_col);
  };

  // UpdateOneIter -> NORMAL refreshes, LEAF_INDEX rejects width change
  int finished = 0;
  ASSERT_EQ(0, FLC_BoosterUpdateOneIter(m.booster, &finished));
  check_all();
  {
    std::vector<double> buf(static_cast<size_t>(n) * 20);
    int64_t len = 0;
    EXPECT_EQ(-1, FLC_BoosterPredictForCSRFast(
                      fc_csr_leaf, csr.indptr.data(), C_API_DTYPE_INT32, csr.indices.data(),
                      csr.data.data(), n + 1, static_cast<int64_t>(csr.data.size()), &len, buf.data()));
    EXPECT_NE(std::string(FLC_GetLastError()).find("Create a new FastConfig"), std::string::npos);

    EXPECT_EQ(-1, FLC_BoosterPredictForColumnArraysFast(
                      fc_col_leaf, n, col_ptrs.data(), nullptr, col_dtypes.data(), nullptr, nullptr,
                      &len, buf.data()));
    EXPECT_NE(std::string(FLC_GetLastError()).find("Create a new FastConfig"), std::string::npos);
  }

  // RollbackOneIter, SetLeafValue, ResetParameter, ShuffleModels
  ASSERT_EQ(0, FLC_BoosterRollbackOneIter(m.booster));
  check_all();
  ASSERT_EQ(0, FLC_BoosterSetLeafValue(m.booster, 0, 0, 7.25));
  check_all();
  ASSERT_EQ(0, FLC_BoosterResetParameter(m.booster, "sigmoid=2.0"));
  check_all();
  ASSERT_EQ(0, FLC_BoosterShuffleModels(m.booster, 0, 5));
  check_all();

  ASSERT_EQ(0, FLC_FastConfigFree(fc_csr_norm));
  ASSERT_EQ(0, FLC_FastConfigFree(fc_csr_leaf));
  ASSERT_EQ(0, FLC_FastConfigFree(fc_col_norm));
  ASSERT_EQ(0, FLC_FastConfigFree(fc_col_leaf));
}

TEST(PredictFastCSRAndCols, ConcurrentThreadsSharedFastConfig) {
  SyntheticModel m;
  m.Build("objective=multiclass num_class=4 verbosity=-1 num_leaves=15 min_data_in_leaf=5 num_threads=2",
          200, 10, 4, 16);

  FastConfigHandle fc_csr = nullptr;
  FastConfigHandle fc_col = nullptr;
  int64_t w1 = 0, w2 = 0;
  ASSERT_EQ(0, LGBM_BoosterPredictForCSRFastInit(
                   m.booster, C_API_PREDICT_NORMAL, 0, -1, C_API_DTYPE_FLOAT64, m.ncol, "num_threads=1",
                   &w1, &fc_csr));
  ASSERT_EQ(0, LGBM_BoosterPredictForColumnArraysFastInit(
                   m.booster, C_API_PREDICT_NORMAL, 0, -1, m.ncol, "num_threads=1", &w2, &fc_col));
  ASSERT_EQ(w1, 4);
  ASSERT_EQ(w2, 4);

  std::vector<double> ref(static_cast<size_t>(m.nrow) * 4);
  int64_t ref_len = 0;
  ASSERT_EQ(0, FLC_BoosterPredictForMat(m.booster, m.X_f64.data(), C_API_DTYPE_FLOAT64, m.nrow, m.ncol, 1,
                                        C_API_PREDICT_NORMAL, 0, -1, "", &ref_len, ref.data()));

  std::vector<std::vector<double>> cols(m.ncol, std::vector<double>(m.nrow));
  for (int j = 0; j < m.ncol; ++j) {
    for (int i = 0; i < m.nrow; ++i) {
      cols[j][i] = m.X_f64[static_cast<size_t>(i) * m.ncol + j];
    }
  }
  std::vector<int> col_dtypes(m.ncol, C_API_DTYPE_FLOAT64);

  constexpr int kThreads = 8;
  std::vector<int> failures(kThreads, 0);
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t]() {
      const int batch_sizes[] = {1, 4, 16, 48};
      std::vector<double> out(48 * 4);
      std::vector<const void*> col_ptrs(m.ncol);
      for (int iter = 0; iter < 30; ++iter) {
        const int bs = batch_sizes[(t + iter) % 4];
        const int row0 = (t * 13 + iter * 7) % (m.nrow - bs);
        int64_t out_len = 0;
        int rc = 0;
        if ((t + iter) % 2 == 0) {
          auto s = CSRSlice<int32_t, double>::FromDense(m.X_f64, row0, bs, m.ncol);
          rc = LGBM_BoosterPredictForCSRFast(
              fc_csr, s.indptr.data(), C_API_DTYPE_INT32, s.indices.data(), s.data.data(),
              bs + 1, static_cast<int64_t>(s.data.size()), &out_len, out.data());
        } else {
          for (int j = 0; j < m.ncol; ++j) {
            col_ptrs[j] = cols[j].data() + row0;
          }
          rc = LGBM_BoosterPredictForColumnArraysFast(
              fc_col, bs, col_ptrs.data(), nullptr, col_dtypes.data(), nullptr, nullptr,
              &out_len, out.data());
        }
        if (rc != 0 || out_len != static_cast<int64_t>(bs) * 4) {
          failures[t]++;
          return;
        }
        for (int k = 0; k < bs * 4; ++k) {
          if (out[k] != ref[static_cast<size_t>(row0) * 4 + k]) {
            failures[t]++;
            return;
          }
        }
      }
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  for (int t = 0; t < kThreads; ++t) {
    EXPECT_EQ(failures[t], 0) << "thread " << t;
  }

  ASSERT_EQ(0, FLC_FastConfigFree(fc_csr));
  ASSERT_EQ(0, FLC_FastConfigFree(fc_col));
}

TEST(PredictFastCSRAndCols, ValidationErrorsAndKindSafety) {
  SyntheticModel m;
  m.Build("objective=regression verbosity=-1 num_leaves=7 min_data_in_leaf=5", 100, 5, 1, 5);

  FastConfigHandle fc_mat = nullptr;
  FastConfigHandle fc_csr = nullptr;
  FastConfigHandle fc_col = nullptr;
  int64_t width = 0;

  // Null booster / out_fastConfig / invalid dims / invalid dtype
  EXPECT_EQ(-1, FLC_BoosterPredictForCSRFastInit(nullptr, C_API_PREDICT_NORMAL, 0, -1,
                                                 C_API_DTYPE_FLOAT64, 5, "", &width, &fc_csr));
  EXPECT_EQ(-1, FLC_BoosterPredictForCSRFastInit(m.booster, C_API_PREDICT_NORMAL, 0, -1,
                                                 C_API_DTYPE_FLOAT64, 5, "", &width, nullptr));
  EXPECT_EQ(-1, FLC_BoosterPredictForCSRFastInit(m.booster, C_API_PREDICT_NORMAL, 0, -1,
                                                 C_API_DTYPE_FLOAT64, 0, "", &width, &fc_csr));
  EXPECT_EQ(-1, FLC_BoosterPredictForCSRFastInit(m.booster, C_API_PREDICT_NORMAL, 0, -1,
                                                 C_API_DTYPE_INT32, 5, "", &width, &fc_csr));
  EXPECT_EQ(-1, FLC_BoosterPredictForCSRFastInit(m.booster, C_API_PREDICT_NORMAL, 0, -1,
                                                 C_API_DTYPE_FLOAT64, 4, "", &width, &fc_csr));
  EXPECT_EQ(-1, FLC_BoosterPredictForCSRFast(nullptr, nullptr, C_API_DTYPE_INT32, nullptr, nullptr,
                                             1, 0, &width, nullptr));

  EXPECT_EQ(-1, FLC_BoosterPredictForColumnArraysFastInit(nullptr, C_API_PREDICT_NORMAL, 0, -1,
                                                          5, "", &width, &fc_col));
  EXPECT_EQ(-1, FLC_BoosterPredictForColumnArraysFastInit(m.booster, C_API_PREDICT_NORMAL, 0, -1,
                                                          5, "", &width, nullptr));
  EXPECT_EQ(-1, FLC_BoosterPredictForColumnArraysFastInit(m.booster, C_API_PREDICT_NORMAL, 0, -1,
                                                          -1, "", &width, &fc_col));
  EXPECT_EQ(-1, FLC_BoosterPredictForColumnArraysFastInit(m.booster, C_API_PREDICT_NORMAL, 0, -1,
                                                          4, "", &width, &fc_col));
  EXPECT_EQ(-1, FLC_BoosterPredictForColumnArraysFast(nullptr, 0, nullptr, nullptr, nullptr,
                                                      nullptr, nullptr, &width, nullptr));

  // Create one FastConfig of each kind and verify cross-kind misuse is rejected.
  ASSERT_EQ(0, FLC_BoosterPredictForMatFastInit(m.booster, C_API_PREDICT_NORMAL, 0, -1,
                                                C_API_DTYPE_FLOAT64, 5, 1, "", &width, &fc_mat));
  ASSERT_EQ(0, FLC_BoosterPredictForCSRFastInit(m.booster, C_API_PREDICT_NORMAL, 0, -1,
                                                C_API_DTYPE_FLOAT64, 5, "", &width, &fc_csr));
  ASSERT_EQ(0, FLC_BoosterPredictForColumnArraysFastInit(m.booster, C_API_PREDICT_NORMAL, 0, -1,
                                                         5, "", &width, &fc_col));

  EXPECT_EQ(-1, FLC_BoosterPredictForMatFast(fc_csr, nullptr, 0, &width, nullptr));
  EXPECT_EQ(-1, FLC_BoosterPredictForMatFast(fc_col, nullptr, 0, &width, nullptr));
  EXPECT_EQ(-1, FLC_BoosterPredictForCSRFast(fc_mat, nullptr, C_API_DTYPE_INT32, nullptr, nullptr,
                                             1, 0, &width, nullptr));
  EXPECT_EQ(-1, FLC_BoosterPredictForCSRFast(fc_col, nullptr, C_API_DTYPE_INT32, nullptr, nullptr,
                                             1, 0, &width, nullptr));
  EXPECT_EQ(-1, FLC_BoosterPredictForColumnArraysFast(fc_mat, 0, nullptr, nullptr, nullptr,
                                                      nullptr, nullptr, &width, nullptr));
  EXPECT_EQ(-1, FLC_BoosterPredictForColumnArraysFast(fc_csr, 0, nullptr, nullptr, nullptr,
                                                      nullptr, nullptr, &width, nullptr));

  // Invalid CSR predict arguments
  std::vector<int32_t> bad_indptr = {0, 1};
  std::vector<int32_t> neg_indptr = {-1, 0};
  std::vector<int32_t> dec_indptr = {0, 2, 1};
  std::vector<int32_t> oob_indptr = {0, 5};
  std::vector<int64_t> oob_indptr64 = {0, 2, 5};
  std::vector<int32_t> valid_indices = {0, 1};
  std::vector<double> valid_data = {1.0, 2.0};
  std::vector<double> out_vals(2, 0.0);
  EXPECT_EQ(-1, FLC_BoosterPredictForCSRFast(fc_csr, bad_indptr.data(), C_API_DTYPE_INT32, nullptr, nullptr,
                                             0, 0, &width, out_vals.data()));
  EXPECT_EQ(-1, FLC_BoosterPredictForCSRFast(fc_csr, bad_indptr.data(), C_API_DTYPE_INT32, nullptr, nullptr,
                                             2, -1, &width, out_vals.data()));
  EXPECT_EQ(-1, FLC_BoosterPredictForCSRFast(fc_csr, nullptr, C_API_DTYPE_INT32, nullptr, nullptr,
                                             2, 0, &width, out_vals.data()));
  EXPECT_EQ(-1, FLC_BoosterPredictForCSRFast(fc_csr, bad_indptr.data(), C_API_DTYPE_INT32, nullptr, nullptr,
                                             2, 1, &width, out_vals.data()));
  EXPECT_EQ(-1, FLC_BoosterPredictForCSRFast(fc_csr, bad_indptr.data(), C_API_DTYPE_INT32, nullptr, nullptr,
                                             2, 0, &width, out_vals.data()));
  EXPECT_EQ(-1, FLC_BoosterPredictForCSRFast(fc_csr, neg_indptr.data(), C_API_DTYPE_INT32,
                                             valid_indices.data(), valid_data.data(), 2, 2, &width,
                                             out_vals.data()));
  EXPECT_EQ(-1, FLC_BoosterPredictForCSRFast(fc_csr, dec_indptr.data(), C_API_DTYPE_INT32,
                                             valid_indices.data(), valid_data.data(), 3, 2, &width,
                                             out_vals.data()));
  EXPECT_EQ(-1, FLC_BoosterPredictForCSRFast(fc_csr, oob_indptr.data(), C_API_DTYPE_INT32,
                                             valid_indices.data(), valid_data.data(), 2, 2, &width,
                                             out_vals.data()));
  EXPECT_EQ(-1, FLC_BoosterPredictForCSRFast(fc_csr, oob_indptr64.data(), C_API_DTYPE_INT64,
                                             valid_indices.data(), valid_data.data(), 3, 2, &width,
                                             out_vals.data()));
  EXPECT_EQ(-1, FLC_BoosterPredictForCSRFast(fc_csr, bad_indptr.data(), C_API_DTYPE_FLOAT32, nullptr, nullptr,
                                             1, 0, &width, nullptr));
  EXPECT_EQ(-1, FLC_BoosterPredictForCSRFast(fc_csr, bad_indptr.data(), C_API_DTYPE_INT32, nullptr, nullptr,
                                             2, 0, &width, nullptr));

  // Invalid ColumnArrays predict arguments
  EXPECT_EQ(-1, FLC_BoosterPredictForColumnArraysFast(fc_col, -1, nullptr, nullptr, nullptr,
                                                      nullptr, nullptr, &width, nullptr));

  ASSERT_EQ(0, FLC_FastConfigFree(fc_mat));
  ASSERT_EQ(0, FLC_FastConfigFree(fc_csr));
  ASSERT_EQ(0, FLC_FastConfigFree(fc_col));
}
