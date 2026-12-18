/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>
#include <Falcata/cat_ctr_pool.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace {

TEST(CatCTRPool, FoldCleanOOFZeroLeakage) {
  // 2 folds, 2 categorical columns (col 0, col 1), 1 numeric column (col 2).
  // Category code 0 appears in fold 0 with y=1 and fold 1 with y=0 -> OOF for fold 0 sees ONLY fold 1 (y=0)!
  const int64_t nrow = 6;
  const int32_t ncol = 3;
  // rows: (cat0, cat1, num)
  std::vector<double> X = {
      0.0, 0.0, 1.0,  // fold 0, y=1
      0.0, 1.0, 2.0,  // fold 0, y=1
      1.0, 0.0, 3.0,  // fold 0, y=0
      0.0, 0.0, 4.0,  // fold 1, y=0
      1.0, 1.0, 5.0,  // fold 1, y=1
      1.0, 0.0, 6.0,  // fold 1, y=0
  };
  std::vector<double> y = {1.0, 1.0, 0.0, 0.0, 1.0, 0.0};
  std::vector<uint8_t> fold_ids = {0, 0, 0, 1, 1, 1};
  std::vector<int32_t> cat_cols = {0, 1};
  std::vector<double> priors = {1.0, 10.0};

  // 2 1-way + 1 2-way = 3 specs; 3 * (1 + 2) = 9 CTR cols
  std::vector<double> out_ctr(static_cast<size_t>(nrow * 9), 0.0);
  int32_t out_num_cols = 0;
  CatCTRPoolHandle pool = nullptr;
  // Too-small output buffer must be rejected cleanly before writing.
  EXPECT_EQ(FLC_CatCTRFitTransform(
                X.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                cat_cols.data(), 2, y.data(), nullptr, fold_ids.data(),
                /*max_order=*/2, /*max_pairs=*/10, priors.data(), 2,
                /*n_perms=*/1, /*seed=*/42, /*num_threads=*/2,
                C_API_DTYPE_FLOAT64, /*copy_orig=*/0, out_ctr.data(), 5, &out_num_cols, &pool),
            -1);
  ASSERT_EQ(FLC_CatCTRFitTransform(
                X.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                cat_cols.data(), 2, y.data(), nullptr, fold_ids.data(),
                /*max_order=*/2, /*max_pairs=*/10, priors.data(), 2,
                /*n_perms=*/1, /*seed=*/42, /*num_threads=*/2,
                C_API_DTYPE_FLOAT64, /*copy_orig=*/0, out_ctr.data(), static_cast<int64_t>(out_ctr.size()),
                &out_num_cols, &pool),
            0);
  EXPECT_EQ(out_num_cols, 9);
  ASSERT_NE(pool, nullptr);

  int32_t n_raw = 0, n_ctr = 0, n_specs = 0;
  int64_t total_entries = 0;
  ASSERT_EQ(FLC_CatCTRPoolGetInfo(pool, &n_raw, &n_ctr, &n_specs, &total_entries), 0);
  EXPECT_EQ(n_raw, 3);
  EXPECT_EQ(n_ctr, 9);
  EXPECT_EQ(n_specs, 3);
  EXPECT_GT(total_entries, 0);

  // Row 0 is in fold 0 (cat0=0). Other fold (fold 1) has global prior = 1/3, and 1 row with cat0=0 (y=0).
  // So OOF TS for spec 0 (cat0), prior=1.0 is (0 + 1*(1/3)) / (1 + 1) = 1/6.
  const double expected_row0_ts_p1 = (0.0 + 1.0 * (1.0 / 3.0)) / (1.0 + 1.0);
  EXPECT_NEAR(out_ctr[0 * 9 + 1], expected_row0_ts_p1, 1e-6);

  // Row 3 is in fold 1 (cat0=0). Other fold (fold 0) has global prior = 2/3, and 2 rows with cat0=0 (sum_y=2).
  // So OOF TS for spec 0 (cat0), prior=1.0 is (2 + 1*(2/3)) / (2 + 1) = 8/9.
  const double expected_row3_ts_p1 = (2.0 + 1.0 * (2.0 / 3.0)) / (2.0 + 1.0);
  EXPECT_NEAR(out_ctr[3 * 9 + 1], expected_row3_ts_p1, 1e-6);

  // Inference transform uses full-dataset stats: cat0=0 has count=3, sum_y=2, global_prior=0.5.
  std::vector<double> test_X = {
      0.0, 0.0, 9.0,                                      // seen (0, 0): cnt=2, sum_y=1
      99.0, -1.0, std::numeric_limits<double>::quiet_NaN()  // unseen & negative -> fallback to global prior
  };
  std::vector<double> test_out(2 * (3 + 9), 0.0);
  ASSERT_EQ(FLC_CatCTRTransform(pool, test_X.data(), C_API_DTYPE_FLOAT64, 2, 3, 1,
                                /*copy_orig=*/1, C_API_DTYPE_FLOAT64, test_out.data(), 2),
            0);
  // Row 0: cat0=0 -> count=3, sum=2, global_prior=0.5 -> log1p(3), (2+0.5)/4 = 0.625
  EXPECT_NEAR(test_out[3 + 0], std::log1p(3.0), 1e-6);
  EXPECT_NEAR(test_out[3 + 1], (2.0 + 1.0 * 0.5) / (3.0 + 1.0), 1e-6);
  // Row 1: unseen cat0=99 -> count=0, sum=0 -> log1p(0)=0, TS=global_prior=0.5
  EXPECT_NEAR(test_out[12 + 3 + 0], 0.0, 1e-12);
  EXPECT_NEAR(test_out[12 + 3 + 1], 0.5, 1e-6);
  EXPECT_NEAR(test_out[12 + 3 + 2], 0.5, 1e-6);

  // Round-trip serialization via FLC_CatCTRPoolToString / FLC_CatCTRPoolFromString.
  int64_t req_len = 0;
  ASSERT_EQ(FLC_CatCTRPoolToString(pool, 0, &req_len, nullptr), 0);
  ASSERT_GT(req_len, 0);
  std::string serialized(static_cast<size_t>(req_len), '\0');
  ASSERT_EQ(FLC_CatCTRPoolToString(pool, req_len, &req_len, &serialized[0]), 0);

  CatCTRPoolHandle pool2 = nullptr;
  ASSERT_EQ(FLC_CatCTRPoolFromString(serialized.c_str(), &pool2), 0);
  ASSERT_NE(pool2, nullptr);
  std::vector<double> test_out2(2 * (3 + 9), 0.0);
  ASSERT_EQ(FLC_CatCTRTransform(pool2, test_X.data(), C_API_DTYPE_FLOAT64, 2, 3, 1,
                                /*copy_orig=*/1, C_API_DTYPE_FLOAT64, test_out2.data(), 1),
            0);
  for (size_t i = 0; i < test_out.size(); ++i) {
    if (std::isnan(test_out[i])) {
      EXPECT_TRUE(std::isnan(test_out2[i]));
    } else {
      EXPECT_NEAR(test_out[i], test_out2[i], 1e-6);
    }
  }

  ASSERT_EQ(FLC_CatCTRPoolFree(pool), 0);
  ASSERT_EQ(FLC_CatCTRPoolFree(pool2), 0);
}

TEST(CatCTRPool, OrderedTargetStatsDeterministicAndFinite) {
  const int64_t nrow = 200;
  const int32_t ncol = 4;
  std::vector<float> X(static_cast<size_t>(nrow * ncol));
  std::vector<double> y(static_cast<size_t>(nrow));
  for (int64_t i = 0; i < nrow; ++i) {
    X[static_cast<size_t>(i * ncol + 0)] = static_cast<float>(i % 17);
    X[static_cast<size_t>(i * ncol + 1)] = static_cast<float>((i * 3) % 11);
    X[static_cast<size_t>(i * ncol + 2)] = static_cast<float>((i * 7) % 5);
    X[static_cast<size_t>(i * ncol + 3)] = static_cast<float>(i) * 0.01f;
    y[static_cast<size_t>(i)] = ((i % 17 == 3) || ((i * 3) % 11 == 2)) ? 1.0 : 0.0;
  }
  std::vector<int32_t> cat_cols = {0, 1, 2};
  const int32_t n_ctr = (3 + 3) * 3;  // 3 1-way + 3 2-way, default 2 priors -> 18 CTR cols
  std::vector<float> out1(static_cast<size_t>(nrow * n_ctr));
  std::vector<float> out2(static_cast<size_t>(nrow * n_ctr));
  CatCTRPoolHandle p1 = nullptr;
  CatCTRPoolHandle p2 = nullptr;
  int32_t out_cols1 = 0;
  int32_t out_cols2 = 0;
  ASSERT_EQ(FLC_CatCTRFitTransform(X.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1, cat_cols.data(), 3, y.data(),
                                   nullptr, nullptr, 2, 45, nullptr, 0, 1, 12345, 4, C_API_DTYPE_FLOAT32, 0,
                                   out1.data(), static_cast<int64_t>(out1.size()), &out_cols1, &p1),
            0);
  ASSERT_EQ(FLC_CatCTRFitTransform(X.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1, cat_cols.data(), 3, y.data(),
                                   nullptr, nullptr, 2, 45, nullptr, 0, 1, 12345, 1, C_API_DTYPE_FLOAT32, 0,
                                   out2.data(), static_cast<int64_t>(out2.size()), &out_cols2, &p2),
            0);
  EXPECT_EQ(out_cols1, n_ctr);
  EXPECT_EQ(out_cols2, n_ctr);
  for (size_t i = 0; i < out1.size(); ++i) {
    ASSERT_TRUE(std::isfinite(out1[i]));
    EXPECT_FLOAT_EQ(out1[i], out2[i]);
  }
  ASSERT_EQ(FLC_CatCTRPoolFree(p1), 0);
  ASSERT_EQ(FLC_CatCTRPoolFree(p2), 0);
}

}  // namespace
