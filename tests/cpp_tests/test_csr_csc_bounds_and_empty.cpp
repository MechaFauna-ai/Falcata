/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <cstdint>
#include <limits>
#include <vector>

namespace {

BoosterHandle TrainSmallRegressionBooster() {
  constexpr int kNrow = 32;
  constexpr int kNcol = 4;
  std::vector<float> x(kNrow * kNcol);
  std::vector<float> y(kNrow);
  for (int r = 0; r < kNrow; ++r) {
    for (int c = 0; c < kNcol; ++c) {
      x[r * kNcol + c] = static_cast<float>((r * (c + 2)) % 13 - 6) * 0.5f;
    }
    y[r] = 2.0f * x[r * kNcol + 0] - x[r * kNcol + 1];
  }
  const char* params =
      "verbose=-1 num_threads=1 objective=regression num_leaves=7 min_data_in_leaf=2";
  DatasetHandle ds = nullptr;
  EXPECT_EQ(FLC_DatasetCreateFromMat(
                x.data(), C_API_DTYPE_FLOAT32, kNrow, kNcol, 1, params, nullptr, &ds),
            0);
  EXPECT_NE(ds, nullptr);
  EXPECT_EQ(FLC_DatasetSetField(ds, "label", y.data(), kNrow, C_API_DTYPE_FLOAT32), 0);
  BoosterHandle bst = nullptr;
  EXPECT_EQ(FLC_BoosterCreate(ds, params, &bst), 0);
  EXPECT_NE(bst, nullptr);
  int is_finished = 0;
  for (int it = 0; it < 3 && !is_finished; ++it) {
    EXPECT_EQ(FLC_BoosterUpdateOneIter(bst, &is_finished), 0);
  }
  EXPECT_EQ(FLC_DatasetFree(ds), 0);
  return bst;
}

}  // namespace

TEST(CSRCscBoundsAndEmpty, ZeroRowDatasetsDoNotTriggerUndefinedBehavior) {
  const char* params = "verbose=-1 num_threads=1 min_data_in_leaf=1 min_data_in_bin=1";

  // 0-row CSC/CSR/Mat datasets must be rejected cleanly without dividing by zero
  // and casting NaN to int in DatasetLoader::ConstructFromSampleData /
  // ConstructFromDenseSampleData.
  {
    const int32_t col_ptr[3] = {0, 0, 0};
    DatasetHandle ds = nullptr;
    EXPECT_EQ(FLC_DatasetCreateFromCSC(col_ptr, C_API_DTYPE_INT32, nullptr, nullptr,
                                       C_API_DTYPE_FLOAT64, 3, 0, 0, params, nullptr, &ds),
              -1);
    EXPECT_EQ(ds, nullptr);
  }

  {
    const int32_t indptr[1] = {0};
    DatasetHandle ds = nullptr;
    EXPECT_EQ(FLC_DatasetCreateFromCSR(indptr, C_API_DTYPE_INT32, nullptr, nullptr,
                                       C_API_DTYPE_FLOAT64, 1, 0, 2, params, nullptr, &ds),
              -1);
    EXPECT_EQ(ds, nullptr);
  }

  {
    const float dummy = 0.0f;
    DatasetHandle ds = nullptr;
    EXPECT_EQ(FLC_DatasetCreateFromMat(&dummy, C_API_DTYPE_FLOAT32, 0, 2, 1,
                                       params, nullptr, &ds),
              -1);
    EXPECT_EQ(ds, nullptr);
  }
}

TEST(CSRCscBoundsAndEmpty, DatasetCreateRejectsInvalidCSRAndCSCPointers) {
  const char* params = "verbose=-1 num_threads=1";
  const int32_t valid_indices[2] = {0, 1};
  const double valid_data[2] = {1.0, 2.0};

  // Negative indptr[0]
  {
    const int32_t bad_indptr[2] = {-1, 1};
    DatasetHandle ds = nullptr;
    EXPECT_EQ(FLC_DatasetCreateFromCSR(bad_indptr, C_API_DTYPE_INT32, valid_indices, valid_data,
                                       C_API_DTYPE_FLOAT64, 2, 2, 2, params, nullptr, &ds),
              -1);
    EXPECT_EQ(ds, nullptr);
  }

  // Decreasing indptr
  {
    const int32_t bad_indptr[3] = {0, 2, 1};
    DatasetHandle ds = nullptr;
    EXPECT_EQ(FLC_DatasetCreateFromCSR(bad_indptr, C_API_DTYPE_INT32, valid_indices, valid_data,
                                       C_API_DTYPE_FLOAT64, 3, 2, 2, params, nullptr, &ds),
              -1);
    EXPECT_EQ(ds, nullptr);
  }

  // indptr exceeding nelem
  {
    const int32_t bad_indptr[2] = {0, 5};
    DatasetHandle ds = nullptr;
    EXPECT_EQ(FLC_DatasetCreateFromCSR(bad_indptr, C_API_DTYPE_INT32, valid_indices, valid_data,
                                       C_API_DTYPE_FLOAT64, 2, 2, 2, params, nullptr, &ds),
              -1);
    EXPECT_EQ(ds, nullptr);
  }

  // Non-empty range with null indices/data
  {
    const int32_t indptr[2] = {0, 1};
    DatasetHandle ds = nullptr;
    EXPECT_EQ(FLC_DatasetCreateFromCSR(indptr, C_API_DTYPE_INT32, nullptr, nullptr,
                                       C_API_DTYPE_FLOAT64, 2, 1, 2, params, nullptr, &ds),
              -1);
    EXPECT_EQ(ds, nullptr);
  }

  // Negative nelem
  {
    const int32_t col_ptr[2] = {0, 0};
    DatasetHandle ds = nullptr;
    EXPECT_EQ(FLC_DatasetCreateFromCSC(col_ptr, C_API_DTYPE_INT32, nullptr, nullptr,
                                       C_API_DTYPE_FLOAT64, 2, -1, 2, params, nullptr, &ds),
              -1);
    EXPECT_EQ(ds, nullptr);
  }

  // Out-of-range col_ptr in CSC
  {
    const int32_t bad_col_ptr[2] = {-1, 1};
    DatasetHandle ds = nullptr;
    EXPECT_EQ(FLC_DatasetCreateFromCSC(bad_col_ptr, C_API_DTYPE_INT32, valid_indices, valid_data,
                                       C_API_DTYPE_FLOAT64, 2, 2, 2, params, nullptr, &ds),
              -1);
    EXPECT_EQ(ds, nullptr);
  }
}

TEST(CSRCscBoundsAndEmpty, SparsePredictRejectsInvalidPointers) {
  BoosterHandle bst = TrainSmallRegressionBooster();
  ASSERT_NE(bst, nullptr);
  const int32_t indices[2] = {0, 1};
  const double data[2] = {1.0, 2.0};
  double out[8] = {0.0};
  int64_t out_len = 0;

  // FLC_BoosterPredictForCSR: negative indptr[0], exceeding nelem, null buffers
  {
    const int32_t neg[2] = {-1, 1};
    EXPECT_EQ(FLC_BoosterPredictForCSR(bst, neg, C_API_DTYPE_INT32, indices, data,
                                       C_API_DTYPE_FLOAT64, 2, 2, 4, C_API_PREDICT_NORMAL,
                                       0, -1, "", &out_len, out),
              -1);
    const int32_t oob[2] = {0, 9};
    EXPECT_EQ(FLC_BoosterPredictForCSR(bst, oob, C_API_DTYPE_INT32, indices, data,
                                       C_API_DTYPE_FLOAT64, 2, 2, 4, C_API_PREDICT_NORMAL,
                                       0, -1, "", &out_len, out),
              -1);
    const int32_t non_empty[2] = {0, 1};
    EXPECT_EQ(FLC_BoosterPredictForCSR(bst, non_empty, C_API_DTYPE_INT32, nullptr, nullptr,
                                       C_API_DTYPE_FLOAT64, 2, 1, 4, C_API_PREDICT_NORMAL,
                                       0, -1, "", &out_len, out),
              -1);
  }

  // FLC_BoosterPredictForCSRSingleRow: nindptr < 2, negative indptr[0], > nelem
  {
    const int32_t ok_ptr[2] = {0, 1};
    EXPECT_EQ(FLC_BoosterPredictForCSRSingleRow(bst, ok_ptr, C_API_DTYPE_INT32, indices, data,
                                                C_API_DTYPE_FLOAT64, 1, 1, 4, C_API_PREDICT_NORMAL,
                                                0, -1, "", &out_len, out),
              -1);
    const int32_t neg[2] = {-2, 1};
    EXPECT_EQ(FLC_BoosterPredictForCSRSingleRow(bst, neg, C_API_DTYPE_INT32, indices, data,
                                                C_API_DTYPE_FLOAT64, 2, 2, 4, C_API_PREDICT_NORMAL,
                                                0, -1, "", &out_len, out),
              -1);
    const int32_t oob[2] = {0, 5};
    EXPECT_EQ(FLC_BoosterPredictForCSRSingleRow(bst, oob, C_API_DTYPE_INT32, indices, data,
                                                C_API_DTYPE_FLOAT64, 2, 2, 4, C_API_PREDICT_NORMAL,
                                                0, -1, "", &out_len, out),
              -1);
  }

  // FLC_BoosterPredictForCSRSingleRowFast: nindptr < 2 and negative indptr[0]
  {
    FastConfigHandle fc = nullptr;
    ASSERT_EQ(FLC_BoosterPredictForCSRSingleRowFastInit(
                  bst, C_API_PREDICT_NORMAL, 0, -1, C_API_DTYPE_FLOAT64, 4, "", &fc),
              0);
    ASSERT_NE(fc, nullptr);
    const int32_t neg[2] = {-1, 1};
    EXPECT_EQ(FLC_BoosterPredictForCSRSingleRowFast(fc, neg, C_API_DTYPE_INT32, indices, data,
                                                    2, 2, &out_len, out),
              -1);
    const int32_t ok_ptr[2] = {0, 1};
    EXPECT_EQ(FLC_BoosterPredictForCSRSingleRowFast(fc, ok_ptr, C_API_DTYPE_INT32, indices, data,
                                                    1, 1, &out_len, out),
              -1);
    EXPECT_EQ(FLC_FastConfigFree(fc), 0);
  }

  // FLC_BoosterPredictForCSC: out-of-range col_ptr and negative nelem
  {
    const int32_t bad_col[5] = {0, 1, 5, 5, 5};
    EXPECT_EQ(FLC_BoosterPredictForCSC(bst, bad_col, C_API_DTYPE_INT32, indices, data,
                                       C_API_DTYPE_FLOAT64, 5, 2, 2, C_API_PREDICT_NORMAL,
                                       0, -1, "", &out_len, out),
              -1);
    const int32_t zero_col[5] = {0, 0, 0, 0, 0};
    EXPECT_EQ(FLC_BoosterPredictForCSC(bst, zero_col, C_API_DTYPE_INT32, nullptr, nullptr,
                                       C_API_DTYPE_FLOAT64, 5, -1, 2, C_API_PREDICT_NORMAL,
                                       0, -1, "", &out_len, out),
              -1);
  }

  // FLC_BoosterPredictSparseOutput: invalid CSR & CSC indptr
  {
    int64_t sparse_len[2] = {0, 0};
    void* out_indptr = nullptr;
    int32_t* out_indices = nullptr;
    void* out_data = nullptr;
    const int32_t neg[2] = {-1, 1};
    EXPECT_EQ(FLC_BoosterPredictSparseOutput(
                  bst, neg, C_API_DTYPE_INT32, indices, data, C_API_DTYPE_FLOAT64,
                  2, 2, 4, C_API_PREDICT_CONTRIB, 0, -1, "", C_API_MATRIX_TYPE_CSR,
                  sparse_len, &out_indptr, &out_indices, &out_data),
              -1);
    const int32_t bad_col[5] = {0, 3, 2, 2, 2};
    EXPECT_EQ(FLC_BoosterPredictSparseOutput(
                  bst, bad_col, C_API_DTYPE_INT32, indices, data, C_API_DTYPE_FLOAT64,
                  5, 2, 2, C_API_PREDICT_CONTRIB, 0, -1, "", C_API_MATRIX_TYPE_CSC,
                  sparse_len, &out_indptr, &out_indices, &out_data),
              -1);
  }

  EXPECT_EQ(FLC_BoosterFree(bst), 0);
}

TEST(CSRCscBoundsAndEmpty, PushRowsByCSRHandlesOffsetBatchesAndInt64Overflow) {
  // Build a 2-column dataset schema accepting 4 rows via streaming CSR push.
  const int32_t nrow_total = 4;
  const int32_t ncol = 2;
  std::vector<double> col0 = {0.0, 1.0, 2.0, 3.0};
  std::vector<double> col1 = {1.0, 2.0, 3.0, 4.0};
  double* sample_data[2] = {col0.data(), col1.data()};
  int32_t sample_cnt[2] = {4, 4};
  DatasetHandle ds = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromSampledColumn(
                sample_data, nullptr, ncol, sample_cnt, 4, nrow_total, nrow_total,
                "verbose=-1 num_threads=1 min_data_in_bin=1", &ds),
            0);
  ASSERT_NE(ds, nullptr);

  const int32_t all_indices[4] = {0, 1, 0, 1};
  const double all_data[4] = {1.0, 2.0, 3.0, 4.0};

  // Hostile int64 indptr {1, INT64_MIN} must be rejected cleanly without signed-overflow UB.
  {
    const int64_t hostile[2] = {1, std::numeric_limits<int64_t>::min()};
    EXPECT_EQ(FLC_DatasetPushRowsByCSR(ds, hostile, C_API_DTYPE_INT64, all_indices, all_data,
                                       C_API_DTYPE_FLOAT64, 2, 2, ncol, 0),
              -1);
  }

  // Decreasing indptr and unknown ptr_type must be rejected cleanly.
  {
    const int32_t dec[3] = {2, 3, 1};
    EXPECT_EQ(FLC_DatasetPushRowsByCSR(ds, dec, C_API_DTYPE_INT32, all_indices, all_data,
                                       C_API_DTYPE_FLOAT64, 3, 2, ncol, 0),
              -1);
    const int32_t ok_ptr[2] = {0, 1};
    EXPECT_EQ(FLC_DatasetPushRowsByCSR(ds, ok_ptr, 999, all_indices, all_data,
                                       C_API_DTYPE_FLOAT64, 2, 1, ncol, 0),
              -1);
  }

  // Valid sliced streaming push: batch 0 uses indptr {0, 1, 2} (nelem=2),
  // batch 1 uses base-offset indptr {2, 3, 4} (chunk-local nelem=2) with int64 ptrs.
  const int64_t batch0[3] = {0, 1, 2};
  const int64_t batch1[3] = {2, 3, 4};
  EXPECT_EQ(FLC_DatasetPushRowsByCSR(ds, batch0, C_API_DTYPE_INT64, all_indices, all_data,
                                     C_API_DTYPE_FLOAT64, 3, 2, ncol, 0),
            0);
  EXPECT_EQ(FLC_DatasetPushRowsByCSR(ds, batch1, C_API_DTYPE_INT64, all_indices, all_data,
                                     C_API_DTYPE_FLOAT64, 3, 2, ncol, 2),
            0);
  EXPECT_EQ(FLC_DatasetFree(ds), 0);
}
