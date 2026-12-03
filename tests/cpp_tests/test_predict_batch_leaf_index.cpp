/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

void FillSyntheticFeatures(int nrow, int ncol, int seed, std::vector<double>* out) {
  out->resize(static_cast<size_t>(nrow) * static_cast<size_t>(ncol));
  for (int r = 0; r < nrow; ++r) {
    for (int c = 0; c < ncol; ++c) {
      (*out)[static_cast<size_t>(r) * ncol + c] =
          std::sin(0.17 * (r + seed) + 0.73 * c) + 0.25 * std::cos(0.31 * r - 0.11 * c);
    }
  }
}

void InjectEdgeValues(int nrow, int ncol, std::vector<double>* X) {
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double pinf = std::numeric_limits<double>::infinity();
  const double ninf = -std::numeric_limits<double>::infinity();
  const double edge_vals[] = {0.0, -0.0, 1e-36, -1e-36, 1e-35, -1e-35, qnan, pinf, ninf};
  constexpr int kNumEdge = static_cast<int>(sizeof(edge_vals) / sizeof(edge_vals[0]));
  for (int r = 0; r < nrow; ++r) {
    if (r % 3 == 0 && ncol > 0) {
      (*X)[static_cast<size_t>(r) * ncol + (r % ncol)] = edge_vals[r % kNumEdge];
    }
    if (r % 5 == 0 && ncol > 1) {
      (*X)[static_cast<size_t>(r) * ncol + ((r + 1) % ncol)] = edge_vals[(r + 3) % kNumEdge];
    }
  }
}

void VerifyLeafBatchMatchesSingleRow(BoosterHandle booster,
                                     const std::vector<double>& X_f64,
                                     int nrow,
                                     int ncol,
                                     int start_iter,
                                     int num_iter,
                                     int expected_trees_in_range,
                                     const char* predict_params) {
  const size_t total_out = static_cast<size_t>(nrow) * static_cast<size_t>(expected_trees_in_range);

  // Reference: row-by-row FLC_BoosterPredictForMatSingleRow (goes through PredictLeafIndexInRange).
  std::vector<double> ref_f64(total_out, -999.0);
  for (int r = 0; r < nrow; ++r) {
    int64_t row_len = 0;
    ASSERT_EQ(0, FLC_BoosterPredictForMatSingleRow(
                     booster,
                     X_f64.data() + static_cast<size_t>(r) * ncol,
                     C_API_DTYPE_FLOAT64,
                     ncol,
                     1,
                     C_API_PREDICT_LEAF_INDEX,
                     start_iter,
                     num_iter,
                     predict_params,
                     &row_len,
                     ref_f64.data() + static_cast<size_t>(r) * expected_trees_in_range));
    ASSERT_EQ(row_len, static_cast<int64_t>(expected_trees_in_range));
  }

  // Batch row-major float64
  std::vector<double> got_f64(total_out, -777.0);
  int64_t out_len = 0;
  ASSERT_EQ(0, FLC_BoosterPredictForMat(
                   booster,
                   X_f64.data(),
                   C_API_DTYPE_FLOAT64,
                   nrow,
                   ncol,
                   1,
                   C_API_PREDICT_LEAF_INDEX,
                   start_iter,
                   num_iter,
                   predict_params,
                   &out_len,
                   got_f64.data()));
  ASSERT_EQ(out_len, static_cast<int64_t>(total_out));
  EXPECT_EQ(0, std::memcmp(got_f64.data(), ref_f64.data(), total_out * sizeof(double)));

  // Batch col-major float64
  std::vector<double> X_f64_col(X_f64.size());
  for (int r = 0; r < nrow; ++r) {
    for (int c = 0; c < ncol; ++c) {
      X_f64_col[static_cast<size_t>(c) * nrow + r] = X_f64[static_cast<size_t>(r) * ncol + c];
    }
  }
  std::vector<double> got_col(total_out, -555.0);
  out_len = 0;
  ASSERT_EQ(0, FLC_BoosterPredictForMat(
                   booster,
                   X_f64_col.data(),
                   C_API_DTYPE_FLOAT64,
                   nrow,
                   ncol,
                   0,
                   C_API_PREDICT_LEAF_INDEX,
                   start_iter,
                   num_iter,
                   predict_params,
                   &out_len,
                   got_col.data()));
  ASSERT_EQ(out_len, static_cast<int64_t>(total_out));
  EXPECT_EQ(0, std::memcmp(got_col.data(), ref_f64.data(), total_out * sizeof(double)));

  // Batch row-major float32 vs single-row float32 reference
  std::vector<float> X_f32(X_f64.size());
  for (size_t i = 0; i < X_f64.size(); ++i) {
    X_f32[i] = static_cast<float>(X_f64[i]);
  }
  std::vector<double> ref_f32(total_out, -888.0);
  for (int r = 0; r < nrow; ++r) {
    int64_t row_len = 0;
    ASSERT_EQ(0, FLC_BoosterPredictForMatSingleRow(
                     booster,
                     X_f32.data() + static_cast<size_t>(r) * ncol,
                     C_API_DTYPE_FLOAT32,
                     ncol,
                     1,
                     C_API_PREDICT_LEAF_INDEX,
                     start_iter,
                     num_iter,
                     predict_params,
                     &row_len,
                     ref_f32.data() + static_cast<size_t>(r) * expected_trees_in_range));
    ASSERT_EQ(row_len, static_cast<int64_t>(expected_trees_in_range));
  }
  std::vector<double> got_f32(total_out, -666.0);
  out_len = 0;
  ASSERT_EQ(0, FLC_BoosterPredictForMat(
                   booster,
                   X_f32.data(),
                   C_API_DTYPE_FLOAT32,
                   nrow,
                   ncol,
                   1,
                   C_API_PREDICT_LEAF_INDEX,
                   start_iter,
                   num_iter,
                   predict_params,
                   &out_len,
                   got_f32.data()));
  ASSERT_EQ(out_len, static_cast<int64_t>(total_out));
  EXPECT_EQ(0, std::memcmp(got_f32.data(), ref_f32.data(), total_out * sizeof(double)));
}

}  // namespace

TEST(PredictBatchLeafIndex, RegressionNarrowAndWideExactParity) {
  for (const int ncol : {16, 256, 540}) {
    const int n_train = 400;
    std::vector<double> X_train;
    FillSyntheticFeatures(n_train, ncol, 11, &X_train);
    std::vector<float> y_train(n_train);
    for (int r = 0; r < n_train; ++r) {
      y_train[r] = static_cast<float>(X_train[r * ncol] - 0.5 * X_train[r * ncol + 1] + 0.25 * X_train[r * ncol + 2]);
    }
    DatasetHandle dataset = nullptr;
    ASSERT_EQ(0, FLC_DatasetCreateFromMat(
                     X_train.data(), C_API_DTYPE_FLOAT64, n_train, ncol, 1,
                     "verbosity=-1 min_data_in_bin=1", nullptr, &dataset));
    ASSERT_EQ(0, FLC_DatasetSetField(dataset, "label", y_train.data(), n_train, C_API_DTYPE_FLOAT32));

    BoosterHandle booster = nullptr;
    ASSERT_EQ(0, FLC_BoosterCreate(
                     dataset,
                     "objective=regression verbosity=-1 num_leaves=15 min_data_in_leaf=5 learning_rate=0.1 num_threads=2",
                     &booster));
    const int num_rounds = 40;
    for (int it = 0; it < num_rounds; ++it) {
      int finished = 0;
      ASSERT_EQ(0, FLC_BoosterUpdateOneIter(booster, &finished));
    }

    for (const int nrow : {1, 3, 4, 7, 64, 130}) {
      std::vector<double> X_test;
      FillSyntheticFeatures(nrow, ncol, 100 + nrow, &X_test);
      InjectEdgeValues(nrow, ncol, &X_test);
      VerifyLeafBatchMatchesSingleRow(booster, X_test, nrow, ncol, 0, -1, num_rounds, "num_threads=1");
      VerifyLeafBatchMatchesSingleRow(booster, X_test, nrow, ncol, 0, -1, num_rounds, "num_threads=4");
      VerifyLeafBatchMatchesSingleRow(booster, X_test, nrow, ncol, 0, 1, 1, "num_threads=4");
      VerifyLeafBatchMatchesSingleRow(booster, X_test, nrow, ncol, 3, 5, 5, "num_threads=4");
      VerifyLeafBatchMatchesSingleRow(booster, X_test, nrow, ncol, 5, 33, 33, "num_threads=4");
    }

    FLC_BoosterFree(booster);
    FLC_DatasetFree(dataset);
  }
}

TEST(PredictBatchLeafIndex, MulticlassCategoricalConstAndZeroMissingExactParity) {
  const int n_train = 500;
  const int ncol = 12;
  const int num_class = 5;
  std::vector<double> X_train;
  FillSyntheticFeatures(n_train, ncol, 29, &X_train);
  std::vector<float> y_train(n_train);
  for (int r = 0; r < n_train; ++r) {
    // Make columns 0 and 1 integer categories in [0, 5]
    X_train[r * ncol + 0] = static_cast<double>(r % 6);
    X_train[r * ncol + 1] = static_cast<double>((r / 3) % 5);
    y_train[r] = static_cast<float>((r + static_cast<int>(X_train[r * ncol + 2] > 0.0)) % num_class);
  }

  DatasetHandle dataset = nullptr;
  ASSERT_EQ(0, FLC_DatasetCreateFromMat(
                   X_train.data(), C_API_DTYPE_FLOAT64, n_train, ncol, 1,
                   "verbosity=-1 min_data_in_bin=1 categorical_feature=0,1 zero_as_missing=true",
                   nullptr, &dataset));
  ASSERT_EQ(0, FLC_DatasetSetField(dataset, "label", y_train.data(), n_train, C_API_DTYPE_FLOAT32));

  BoosterHandle booster = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreate(
                   dataset,
                   "objective=multiclass num_class=5 verbosity=-1 num_leaves=15 min_data_in_leaf=5 "
                   "categorical_feature=0,1 zero_as_missing=true num_threads=2",
                   &booster));
  const int num_rounds = 10;
  for (int it = 0; it < num_rounds; ++it) {
    int finished = 0;
    ASSERT_EQ(0, FLC_BoosterUpdateOneIter(booster, &finished));
  }

  const int nrow = 73;
  std::vector<double> X_test;
  FillSyntheticFeatures(nrow, ncol, 99, &X_test);
  for (int r = 0; r < nrow; ++r) {
    X_test[r * ncol + 0] = static_cast<double>(r % 7);
    X_test[r * ncol + 1] = static_cast<double>((r * 2) % 6);
  }
  InjectEdgeValues(nrow, ncol, &X_test);

  VerifyLeafBatchMatchesSingleRow(booster, X_test, nrow, ncol, 0, -1, num_rounds * num_class, "num_threads=4");
  VerifyLeafBatchMatchesSingleRow(booster, X_test, nrow, ncol, 2, 5, 5 * num_class, "num_threads=4");

  FLC_BoosterFree(booster);
  FLC_DatasetFree(dataset);

  // Single-leaf (kFlatConst) model: merge into 5 single-leaf trees; every leaf index must be 0.
  DatasetHandle const_ds = nullptr;
  ASSERT_EQ(0, FLC_DatasetCreateFromMat(
                   X_train.data(), C_API_DTYPE_FLOAT64, n_train, ncol, 1,
                   "verbosity=-1", nullptr, &const_ds));
  ASSERT_EQ(0, FLC_DatasetSetField(const_ds, "label", y_train.data(), n_train, C_API_DTYPE_FLOAT32));
  BoosterHandle const_bst = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreate(
                   const_ds,
                   "objective=regression verbosity=-1 min_gain_to_split=1e9 num_threads=2",
                   &const_bst));
  int finished = 0;
  ASSERT_EQ(0, FLC_BoosterUpdateOneIter(const_bst, &finished));
  for (int m = 0; m < 4; ++m) {
    BoosterHandle one_const = nullptr;
    ASSERT_EQ(0, FLC_BoosterCreate(
                     const_ds,
                     "objective=regression verbosity=-1 min_gain_to_split=1e9 num_threads=2",
                     &one_const));
    ASSERT_EQ(0, FLC_BoosterUpdateOneIter(one_const, &finished));
    ASSERT_EQ(0, FLC_BoosterMerge(const_bst, one_const));
    FLC_BoosterFree(one_const);
  }
  int const_iters = 0;
  ASSERT_EQ(0, FLC_BoosterGetCurrentIteration(const_bst, &const_iters));
  ASSERT_EQ(const_iters, 5);
  VerifyLeafBatchMatchesSingleRow(const_bst, X_test, nrow, ncol, 0, -1, const_iters, "num_threads=4");
  std::vector<double> const_out(static_cast<size_t>(nrow) * const_iters, -1.0);
  int64_t out_len = 0;
  ASSERT_EQ(0, FLC_BoosterPredictForMat(
                   const_bst, X_test.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                   C_API_PREDICT_LEAF_INDEX, 0, -1, "num_threads=4", &out_len, const_out.data()));
  ASSERT_EQ(out_len, static_cast<int64_t>(nrow) * const_iters);
  for (double v : const_out) {
    EXPECT_EQ(v, 0.0);
  }
  FLC_BoosterFree(const_bst);
  FLC_DatasetFree(const_ds);
}
