/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/c_api_compat.h>

#include <cmath>
#include <cstdint>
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
  std::vector<float> X_f32;
  std::vector<double> X_f64_col;
  std::vector<float> X_f32_col;

  void Build(const char* booster_params, int n_rows, int n_cols, int num_class, int num_rounds) {
    nrow = n_rows;
    ncol = n_cols;
    X_f64.resize(static_cast<size_t>(nrow) * static_cast<size_t>(ncol));
    X_f32.resize(X_f64.size());
    X_f64_col.resize(X_f64.size());
    X_f32_col.resize(X_f64.size());
    std::vector<float> y(nrow);
    for (int i = 0; i < nrow; ++i) {
      for (int j = 0; j < ncol; ++j) {
        const double v = std::sin(0.31 * i + 1.17 * j) + 0.15 * j - 0.5;
        X_f64[static_cast<size_t>(i) * ncol + j] = v;
        X_f32[static_cast<size_t>(i) * ncol + j] = static_cast<float>(v);
        X_f64_col[static_cast<size_t>(j) * nrow + i] = v;
        X_f32_col[static_cast<size_t>(j) * nrow + i] = static_cast<float>(v);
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

template <typename T>
std::vector<T> SliceColMajor(const std::vector<T>& row_major, int n_rows, int n_cols) {
  std::vector<T> col(static_cast<size_t>(n_rows) * static_cast<size_t>(n_cols));
  for (int i = 0; i < n_rows; ++i) {
    for (int j = 0; j < n_cols; ++j) {
      col[static_cast<size_t>(j) * n_rows + i] = row_major[static_cast<size_t>(i) * n_cols + j];
    }
  }
  return col;
}

void VerifyMatFastMatchesMat(BoosterHandle booster, const std::vector<double>& X_f64,
                             const std::vector<float>& X_f32, int ncol,
                             int predict_type, int start_iter, int num_iter,
                             const char* params) {
  const int batch_sizes[] = {0, 1, 3, 4, 17, 128};
  for (int data_type : {C_API_DTYPE_FLOAT64, C_API_DTYPE_FLOAT32}) {
    for (int is_row_major : {1, 0}) {
      int64_t width = -1;
      FastConfigHandle fc = nullptr;
      ASSERT_EQ(0, FLC_BoosterPredictForMatFastInit(
                       booster, predict_type, start_iter, num_iter, data_type, ncol,
                       is_row_major, params, &width, &fc))
          << FLC_GetLastError();
      ASSERT_NE(fc, nullptr);
      ASSERT_GT(width, 0);

      int64_t expected_width = 0;
      ASSERT_EQ(0, FLC_BoosterCalcNumPredict(booster, 1, predict_type, start_iter, num_iter, &expected_width));
      EXPECT_EQ(width, expected_width);

      // nrow == 0 with nullptr pointers must succeed cleanly without UB.
      int64_t zero_len = 42;
      ASSERT_EQ(0, FLC_BoosterPredictForMatFast(fc, nullptr, 0, &zero_len, nullptr)) << FLC_GetLastError();
      EXPECT_EQ(0, zero_len);
      ASSERT_EQ(0, FLC_BoosterPredictForMatFast(fc, nullptr, 0, nullptr, nullptr)) << FLC_GetLastError();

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

        if (data_type == C_API_DTYPE_FLOAT64) {
          std::vector<double> col_slice;
          const void* ptr = X_f64.data();
          if (!is_row_major) {
            col_slice = SliceColMajor(X_f64, nrow, ncol);
            ptr = col_slice.data();
          }
          ASSERT_EQ(0, FLC_BoosterPredictForMat(
                           booster, ptr, data_type, nrow, ncol, is_row_major, predict_type,
                           start_iter, num_iter, params, &ref_len, ref.data()))
              << FLC_GetLastError();
          ASSERT_EQ(0, FLC_BoosterPredictForMatFast(fc, ptr, nrow, &got_len, got.data()))
              << FLC_GetLastError();
          ASSERT_EQ(0, FLC_BoosterPredictForMatFast(fc, ptr, nrow, nullptr, got_null_len.data()))
              << FLC_GetLastError();
        } else {
          std::vector<float> col_slice;
          const void* ptr = X_f32.data();
          if (!is_row_major) {
            col_slice = SliceColMajor(X_f32, nrow, ncol);
            ptr = col_slice.data();
          }
          ASSERT_EQ(0, FLC_BoosterPredictForMat(
                           booster, ptr, data_type, nrow, ncol, is_row_major, predict_type,
                           start_iter, num_iter, params, &ref_len, ref.data()))
              << FLC_GetLastError();
          ASSERT_EQ(0, FLC_BoosterPredictForMatFast(fc, ptr, nrow, &got_len, got.data()))
              << FLC_GetLastError();
          ASSERT_EQ(0, FLC_BoosterPredictForMatFast(fc, ptr, nrow, nullptr, got_null_len.data()))
              << FLC_GetLastError();
        }

        ASSERT_EQ(ref_len, static_cast<int64_t>(total));
        ASSERT_EQ(got_len, ref_len);
        EXPECT_EQ(got, ref) << "predict_type=" << predict_type << " dtype=" << data_type
                            << " row_major=" << is_row_major << " nrow=" << nrow;
        EXPECT_EQ(got_null_len, ref);
      }

      ASSERT_EQ(0, FLC_FastConfigFree(fc));
    }
  }
}

}  // namespace

TEST(PredictMatFast, BitIdenticalBinaryAllModesAndLayouts) {
  SyntheticModel m;
  m.Build("objective=binary verbosity=-1 num_leaves=15 min_data_in_leaf=5 num_threads=2", 256, 10, 1, 16);

  for (int predict_type : {C_API_PREDICT_NORMAL, C_API_PREDICT_RAW_SCORE,
                           C_API_PREDICT_LEAF_INDEX, C_API_PREDICT_CONTRIB}) {
    VerifyMatFastMatchesMat(m.booster, m.X_f64, m.X_f32, m.ncol, predict_type, 0, -1, "");
    VerifyMatFastMatchesMat(m.booster, m.X_f64, m.X_f32, m.ncol, predict_type, 3, 7, "num_threads=1");
  }
  VerifyMatFastMatchesMat(m.booster, m.X_f64, m.X_f32, m.ncol, C_API_PREDICT_NORMAL, 0, -1,
                          "pred_early_stop=true pred_early_stop_freq=2 pred_early_stop_margin=0.5");
}

TEST(PredictMatFast, BitIdenticalMulticlassAllModesAndLayouts) {
  SyntheticModel m;
  m.Build("objective=multiclass num_class=4 verbosity=-1 num_leaves=15 min_data_in_leaf=5 num_threads=2",
          256, 8, 4, 12);

  for (int predict_type : {C_API_PREDICT_NORMAL, C_API_PREDICT_RAW_SCORE,
                           C_API_PREDICT_LEAF_INDEX, C_API_PREDICT_CONTRIB}) {
    VerifyMatFastMatchesMat(m.booster, m.X_f64, m.X_f32, m.ncol, predict_type, 0, -1, "");
  }
}

TEST(PredictMatFast, MutationInvalidationAndRefresh) {
  SyntheticModel m;
  m.Build("objective=binary verbosity=-1 num_leaves=7 min_data_in_leaf=5 num_threads=1", 200, 6, 1, 10);

  FastConfigHandle fc_norm = nullptr;
  FastConfigHandle fc_raw = nullptr;
  FastConfigHandle fc_leaf = nullptr;
  int64_t width_norm = 0, width_raw = 0, width_leaf = 0;
  ASSERT_EQ(0, FLC_BoosterPredictForMatFastInit(m.booster, C_API_PREDICT_NORMAL, 0, -1,
                                                C_API_DTYPE_FLOAT64, m.ncol, 1, "", &width_norm, &fc_norm));
  ASSERT_EQ(0, FLC_BoosterPredictForMatFastInit(m.booster, C_API_PREDICT_RAW_SCORE, 0, -1,
                                                C_API_DTYPE_FLOAT64, m.ncol, 1, "", &width_raw, &fc_raw));
  ASSERT_EQ(0, FLC_BoosterPredictForMatFastInit(m.booster, C_API_PREDICT_LEAF_INDEX, 0, -1,
                                                C_API_DTYPE_FLOAT64, m.ncol, 1, "", &width_leaf, &fc_leaf));
  ASSERT_EQ(width_norm, 1);
  ASSERT_EQ(width_raw, 1);
  ASSERT_EQ(width_leaf, 10);

  const int n = 16;
  auto check_matches = [&](FastConfigHandle fc, int predict_type) {
    std::vector<double> got(n), ref(n);
    int64_t got_len = 0, ref_len = 0;
    ASSERT_EQ(0, FLC_BoosterPredictForMatFast(fc, m.X_f64.data(), n, &got_len, got.data())) << FLC_GetLastError();
    ASSERT_EQ(0, FLC_BoosterPredictForMat(m.booster, m.X_f64.data(), C_API_DTYPE_FLOAT64, n, m.ncol, 1,
                                          predict_type, 0, -1, "", &ref_len, ref.data()))
        << FLC_GetLastError();
    EXPECT_EQ(got_len, ref_len);
    EXPECT_EQ(got, ref);
  };

  // 1. UpdateOneIter refreshes NORMAL/RAW_SCORE and rejects LEAF_INDEX whose width grew
  int finished = 0;
  ASSERT_EQ(0, FLC_BoosterUpdateOneIter(m.booster, &finished));
  check_matches(fc_norm, C_API_PREDICT_NORMAL);
  check_matches(fc_raw, C_API_PREDICT_RAW_SCORE);
  {
    std::vector<double> leaf_buf(static_cast<size_t>(n) * 20);
    int64_t len = 0;
    EXPECT_EQ(-1, FLC_BoosterPredictForMatFast(fc_leaf, m.X_f64.data(), n, &len, leaf_buf.data()));
    EXPECT_NE(std::string(FLC_GetLastError()).find("Create a new FastConfig"), std::string::npos);
  }

  // 2. RollbackOneIter (back to 10 iterations, then 9)
  ASSERT_EQ(0, FLC_BoosterRollbackOneIter(m.booster));
  ASSERT_EQ(0, FLC_BoosterRollbackOneIter(m.booster));
  check_matches(fc_norm, C_API_PREDICT_NORMAL);
  check_matches(fc_raw, C_API_PREDICT_RAW_SCORE);

  // 3. SetLeafValue (same tree count, mutated leaf value -> generation catches it!)
  std::vector<double> before_leaf_edit(n);
  int64_t tmp_len = 0;
  ASSERT_EQ(0, FLC_BoosterPredictForMatFast(fc_raw, m.X_f64.data(), n, &tmp_len, before_leaf_edit.data()));
  ASSERT_EQ(0, FLC_BoosterSetLeafValue(m.booster, 0, 0, 12.5));
  check_matches(fc_raw, C_API_PREDICT_RAW_SCORE);
  check_matches(fc_norm, C_API_PREDICT_NORMAL);

  // 4. ResetParameter (changing sigmoid changes NORMAL output!)
  std::vector<double> before_reset(n), after_reset(n);
  ASSERT_EQ(0, FLC_BoosterPredictForMatFast(fc_norm, m.X_f64.data(), n, &tmp_len, before_reset.data()));
  ASSERT_EQ(0, FLC_BoosterResetParameter(m.booster, "sigmoid=2.5"));
  ASSERT_EQ(0, FLC_BoosterPredictForMatFast(fc_norm, m.X_f64.data(), n, &tmp_len, after_reset.data()));
  EXPECT_NE(before_reset, after_reset);
  check_matches(fc_norm, C_API_PREDICT_NORMAL);

  // 5. ShuffleModels
  ASSERT_EQ(0, FLC_BoosterShuffleModels(m.booster, 0, 5));
  check_matches(fc_raw, C_API_PREDICT_RAW_SCORE);

  ASSERT_EQ(0, FLC_FastConfigFree(fc_norm));
  ASSERT_EQ(0, FLC_FastConfigFree(fc_raw));
  ASSERT_EQ(0, FLC_FastConfigFree(fc_leaf));
}

TEST(PredictMatFast, ConcurrentThreadsSharedFastConfig) {
  SyntheticModel m;
  m.Build("objective=multiclass num_class=4 verbosity=-1 num_leaves=15 min_data_in_leaf=5 num_threads=2",
          256, 12, 4, 20);

  FastConfigHandle fc_f64 = nullptr;
  FastConfigHandle fc_f32 = nullptr;
  int64_t width_f64 = 0, width_f32 = 0;
  ASSERT_EQ(0, LGBM_BoosterPredictForMatFastInit(m.booster, C_API_PREDICT_NORMAL, 0, -1,
                                                 C_API_DTYPE_FLOAT64, m.ncol, 1, "num_threads=1",
                                                 &width_f64, &fc_f64));
  ASSERT_EQ(0, LGBM_BoosterPredictForMatFastInit(m.booster, C_API_PREDICT_NORMAL, 0, -1,
                                                 C_API_DTYPE_FLOAT32, m.ncol, 1, "num_threads=2",
                                                 &width_f32, &fc_f32));
  ASSERT_EQ(width_f64, 4);
  ASSERT_EQ(width_f32, 4);

  std::vector<double> ref_f64(static_cast<size_t>(m.nrow) * 4);
  std::vector<double> ref_f32(static_cast<size_t>(m.nrow) * 4);
  int64_t ref_len = 0;
  ASSERT_EQ(0, FLC_BoosterPredictForMat(m.booster, m.X_f64.data(), C_API_DTYPE_FLOAT64, m.nrow, m.ncol, 1,
                                        C_API_PREDICT_NORMAL, 0, -1, "", &ref_len, ref_f64.data()));
  ASSERT_EQ(0, FLC_BoosterPredictForMat(m.booster, m.X_f32.data(), C_API_DTYPE_FLOAT32, m.nrow, m.ncol, 1,
                                        C_API_PREDICT_NORMAL, 0, -1, "", &ref_len, ref_f32.data()));

  constexpr int kThreads = 8;
  std::vector<int> failures(kThreads, 0);
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t]() {
      const int batch_sizes[] = {1, 3, 16, 64};
      std::vector<double> out(64 * 4);
      for (int iter = 0; iter < 40; ++iter) {
        const int bs = batch_sizes[(t + iter) % 4];
        const int row0 = ((t * 17 + iter * 7) % (m.nrow - bs));
        int64_t out_len = 0;
        const bool use_f32 = ((t + iter) % 2) == 1;
        int rc = 0;
        if (use_f32) {
          rc = LGBM_BoosterPredictForMatFast(fc_f32, m.X_f32.data() + static_cast<size_t>(row0) * m.ncol,
                                             bs, &out_len, out.data());
        } else {
          rc = LGBM_BoosterPredictForMatFast(fc_f64, m.X_f64.data() + static_cast<size_t>(row0) * m.ncol,
                                             bs, &out_len, out.data());
        }
        if (rc != 0 || out_len != static_cast<int64_t>(bs) * 4) {
          failures[t]++;
          return;
        }
        const auto& ref = use_f32 ? ref_f32 : ref_f64;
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

  ASSERT_EQ(0, FLC_FastConfigFree(fc_f64));
  ASSERT_EQ(0, FLC_FastConfigFree(fc_f32));
}

TEST(PredictMatFast, ValidationErrors) {
  SyntheticModel m;
  m.Build("objective=regression verbosity=-1 num_leaves=7 min_data_in_leaf=5", 100, 5, 1, 5);

  FastConfigHandle fc = nullptr;
  int64_t width = 0;
  // Null booster handle
  EXPECT_EQ(-1, FLC_BoosterPredictForMatFastInit(nullptr, C_API_PREDICT_NORMAL, 0, -1,
                                                 C_API_DTYPE_FLOAT64, 5, 1, "", &width, &fc));
  // Null out_fastConfig
  EXPECT_EQ(-1, FLC_BoosterPredictForMatFastInit(m.booster, C_API_PREDICT_NORMAL, 0, -1,
                                                 C_API_DTYPE_FLOAT64, 5, 1, "", &width, nullptr));
  // Shape mismatch
  EXPECT_EQ(-1, FLC_BoosterPredictForMatFastInit(m.booster, C_API_PREDICT_NORMAL, 0, -1,
                                                 C_API_DTYPE_FLOAT64, 4, 1, "", &width, &fc));
  // Null FastConfigHandle on predict
  EXPECT_EQ(-1, FLC_BoosterPredictForMatFast(nullptr, m.X_f64.data(), 1, &width, nullptr));

  // Negative nrow on predict
  ASSERT_EQ(0, FLC_BoosterPredictForMatFastInit(m.booster, C_API_PREDICT_NORMAL, 0, -1,
                                                C_API_DTYPE_FLOAT64, 5, 1, "", &width, &fc));
  EXPECT_EQ(-1, FLC_BoosterPredictForMatFast(fc, m.X_f64.data(), -1, &width, nullptr));
  ASSERT_EQ(0, FLC_FastConfigFree(fc));

  // predict_disable_shape_check=true succeeds with fewer columns
  ASSERT_EQ(0, FLC_BoosterPredictForMatFastInit(m.booster, C_API_PREDICT_NORMAL, 0, -1,
                                                C_API_DTYPE_FLOAT64, 3, 1,
                                                "predict_disable_shape_check=true", &width, &fc));
  std::vector<double> narrow(4 * 3, 0.25);
  std::vector<double> got(4), ref(4);
  int64_t got_len = 0, ref_len = 0;
  ASSERT_EQ(0, FLC_BoosterPredictForMatFast(fc, narrow.data(), 4, &got_len, got.data()));
  ASSERT_EQ(0, FLC_BoosterPredictForMat(m.booster, narrow.data(), C_API_DTYPE_FLOAT64, 4, 3, 1,
                                        C_API_PREDICT_NORMAL, 0, -1,
                                        "predict_disable_shape_check=true", &ref_len, ref.data()));
  EXPECT_EQ(got_len, ref_len);
  EXPECT_EQ(got, ref);
  ASSERT_EQ(0, FLC_FastConfigFree(fc));
}
