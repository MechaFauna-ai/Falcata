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
  if (!serialized.empty() && serialized.back() == '\0') {
    serialized.pop_back();
  }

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

TEST(CatCTRPool, SupervisedPairSelectionPrefersInformativeOverNearID) {
  // 16 categorical cols (120 total pairs > max_pairs=5):
  // - cols 0 & 1 have strong XOR interaction with y (1-way marginals are ~0.5, 2-way is 0.0/1.0!)
  // - cols 2..9 are independent noise with medium cardinality
  // - cols 10..15 are high-cardinality near-ID columns (>60% unique rows)
  const int64_t nrow = 600;
  const int32_t ncol = 16;
  std::vector<double> X(static_cast<size_t>(nrow * ncol), 0.0);
  std::vector<double> y(static_cast<size_t>(nrow), 0.0);
  std::vector<uint8_t> fids(static_cast<size_t>(nrow), 0);
  for (int64_t i = 0; i < nrow; ++i) {
    fids[static_cast<size_t>(i)] = static_cast<uint8_t>(i % 3);
    const int a = static_cast<int>(i % 4);
    const int b = static_cast<int>((i / 4) % 4);
    X[static_cast<size_t>(i * ncol + 0)] = static_cast<double>(a);
    X[static_cast<size_t>(i * ncol + 1)] = static_cast<double>(b);
    y[static_cast<size_t>(i)] = (((a + b) & 1) == 0) ? 1.0 : 0.0;
    for (int32_t c = 2; c < 10; ++c) {
      X[static_cast<size_t>(i * ncol + c)] = static_cast<double>((i * (c * 7 + 3) + c) % (10 + c * 3));
    }
    for (int32_t c = 10; c < ncol; ++c) {
      // Near-ID column: ~450 distinct values out of 600 rows (75% unique)
      X[static_cast<size_t>(i * ncol + c)] = static_cast<double>((i * (c + 1)) % 450);
    }
  }
  std::vector<int32_t> cat_cols(static_cast<size_t>(ncol));
  for (int32_t c = 0; c < ncol; ++c) {
    cat_cols[static_cast<size_t>(c)] = c;
  }
  const int32_t max_pairs = 5;
  const int32_t max_ctr_cols = (ncol + max_pairs) * 3;
  std::vector<float> out_ctr(static_cast<size_t>(nrow * max_ctr_cols), 0.0f);
  int32_t out_num_cols = 0;
  CatCTRPoolHandle pool = nullptr;
  ASSERT_EQ(FLC_CatCTRFitTransform(X.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1, cat_cols.data(), ncol, y.data(),
                                   nullptr, fids.data(), /*max_order=*/2, max_pairs, nullptr, 0, 1, 42, 4,
                                   C_API_DTYPE_FLOAT32, 0, out_ctr.data(), static_cast<int64_t>(out_ctr.size()),
                                   &out_num_cols, &pool),
            0);
  ASSERT_NE(pool, nullptr);
  EXPECT_EQ(out_num_cols, max_ctr_cols);

  int64_t req_len = 0;
  ASSERT_EQ(FLC_CatCTRPoolToString(pool, 0, &req_len, nullptr), 0);
  std::string serialized(static_cast<size_t>(req_len), '\0');
  ASSERT_EQ(FLC_CatCTRPoolToString(pool, req_len, &req_len, &serialized[0]), 0);
  if (!serialized.empty() && serialized.back() == '\0') {
    serialized.pop_back();
  }
  // Parse specs directly and confirm pair (0, 1) is selected among the top 5 pairs!
  std::vector<std::string> lines;
  size_t pos = 0;
  while (pos < serialized.size()) {
    size_t nl = serialized.find('\n', pos);
    if (nl == std::string::npos) nl = serialized.size();
    std::string line = serialized.substr(pos, nl - pos);
    if (!line.empty() && line != "cat_ctr_pool:" && line != "end of cat_ctr_pool") {
      lines.push_back(line);
    }
    pos = nl + 1;
  }
  auto parsed = Falcata::EmbeddedCatCTRPool::ParseFromLines(lines, -1);
  bool found_xor_pair = false;
  for (int32_t s = 0; s < parsed->num_specs; ++s) {
    if (parsed->spec_col0[static_cast<size_t>(s)] == 0 && parsed->spec_col1[static_cast<size_t>(s)] == 1) {
      found_xor_pair = true;
    }
  }
  EXPECT_TRUE(found_xor_pair);
  ASSERT_EQ(FLC_CatCTRPoolFree(pool), 0);
}

TEST(CatCTRPool, NestedCatCTRFoldMembersExColMajorAndValidation) {
  constexpr int64_t nrow = 120;
  constexpr int32_t ncol = 5;
  std::vector<float> X_rm(static_cast<size_t>(nrow * ncol));
  std::vector<float> X_cm(static_cast<size_t>(nrow * ncol));
  std::vector<float> y(static_cast<size_t>(nrow));
  std::vector<uint8_t> fids(static_cast<size_t>(nrow));
  for (int64_t r = 0; r < nrow; ++r) {
    fids[static_cast<size_t>(r)] = static_cast<uint8_t>(r % 3);
    const float c0 = static_cast<float>(r % 5);
    const float c1 = static_cast<float>((r * 3) % 7);
    const float c2 = static_cast<float>((r * 5) % 4);
    const float x3 = static_cast<float>(r % 13) * 0.1f;
    const float x4 = static_cast<float>((r * 7) % 11) * -0.1f;
    const float vals[5] = {c0, c1, c2, x3, x4};
    for (int32_t c = 0; c < ncol; ++c) {
      X_rm[static_cast<size_t>(r * ncol + c)] = vals[c];
      X_cm[static_cast<size_t>(c * nrow + r)] = vals[c];
    }
    y[static_cast<size_t>(r)] = (c0 == 0.0f ? 2.0f : -0.5f) + 0.5f * x3;
  }

  DatasetHandle ds = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(X_rm.data(), C_API_DTYPE_FLOAT32, static_cast<int32_t>(nrow), ncol, 1,
                                     "verbose=-1", nullptr, &ds),
            0);
  ASSERT_EQ(FLC_DatasetSetField(ds, "label", y.data(), static_cast<int>(nrow), C_API_DTYPE_FLOAT32), 0);

  const int32_t cat_cols[3] = {0, 1, 2};
  const double priors[2] = {1.0, 10.0};
  const char* overrides[3] = {"", "", ""};
  const int member_fids[3] = {0, 1, 2};
  const int max_iters[3] = {8, 8, 8};
  const int es_rounds[3] = {0, 0, 0};
  const int oof_groups[3] = {0, 0, 0};
  const char* base_params =
      "objective=regression learning_rate=0.1 num_leaves=7 min_data_in_leaf=5 deterministic=true seed=7 num_threads=2 verbose=-1";

  // Validation error checks: raw_nrow mismatch, num_cat_cols == 0 with raw_data != nullptr, inner_nfold > n_tr.
  BoosterHandle bad_boosters[3] = {nullptr, nullptr, nullptr};
  int bad_best[3] = {0, 0, 0};
  std::vector<double> bad_oof(static_cast<size_t>(nrow), 0.0);
  EXPECT_NE(FLC_EnsembleTrainFoldMembersEx(
                ds, base_params, 3, overrides, member_fids, max_iters, es_rounds, nullptr, 0, oof_groups, 1,
                fids.data(), nrow, 8, 0, 1, X_rm.data(), C_API_DTYPE_FLOAT32, nrow - 1, ncol, 1, cat_cols, 3, 2, 2,
                1, priors, 2, 0, 1, 11, 0, 0, bad_boosters, bad_best, bad_oof.data(), nrow, nullptr, nullptr),
            0);
  EXPECT_NE(FLC_EnsembleTrainFoldMembersEx(
                ds, base_params, 3, overrides, member_fids, max_iters, es_rounds, nullptr, 0, oof_groups, 1,
                fids.data(), nrow, 8, 0, 1, X_rm.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1, cat_cols, 0, 2, 2, 1,
                priors, 2, 0, 1, 11, 0, 0, bad_boosters, bad_best, bad_oof.data(), nrow, nullptr, nullptr),
            0);
  EXPECT_NE(FLC_EnsembleTrainFoldMembersEx(
                ds, base_params, 3, overrides, member_fids, max_iters, es_rounds, nullptr, 0, oof_groups, 1,
                fids.data(), nrow, 8, 0, 1, X_rm.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1, cat_cols, 3, 2, 2, 1,
                priors, 2, 200, 1, 11, 0, 0, bad_boosters, bad_best, bad_oof.data(), nrow, nullptr, nullptr),
            0);

  // Row-major vs column-major bit-identical parity.
  BoosterHandle b_rm[3] = {nullptr, nullptr, nullptr};
  BoosterHandle b_cm[3] = {nullptr, nullptr, nullptr};
  int best_rm[3] = {0, 0, 0};
  int best_cm[3] = {0, 0, 0};
  std::vector<double> oof_rm(static_cast<size_t>(nrow), 0.0);
  std::vector<double> oof_cm(static_cast<size_t>(nrow), 0.0);
  double ms_rm = 0.0;
  ASSERT_EQ(FLC_EnsembleTrainFoldMembersEx(
                ds, base_params, 3, overrides, member_fids, max_iters, es_rounds, nullptr, 0, oof_groups, 1,
                fids.data(), nrow, 8, 0, 1, X_rm.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1, cat_cols, 3, 2, 2, 1,
                priors, 2, 3, 1, 11, 0, 0, b_rm, best_rm, oof_rm.data(), nrow, nullptr, &ms_rm),
            0);
  ASSERT_EQ(FLC_EnsembleTrainFoldMembersEx(
                ds, base_params, 3, overrides, member_fids, max_iters, es_rounds, nullptr, 0, oof_groups, 1,
                fids.data(), nrow, 8, 0, 1, X_cm.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 0, cat_cols, 3, 2, 2, 1,
                priors, 2, 3, 1, 11, 0, 0, b_cm, best_cm, oof_cm.data(), nrow, nullptr, nullptr),
            0);
  EXPECT_GT(ms_rm, 0.0);
  for (int64_t r = 0; r < nrow; ++r) {
    EXPECT_DOUBLE_EQ(oof_rm[static_cast<size_t>(r)], oof_cm[static_cast<size_t>(r)]);
  }
  for (int f = 0; f < 3; ++f) {
    ASSERT_EQ(FLC_BoosterFree(b_rm[f]), 0);
    ASSERT_EQ(FLC_BoosterFree(b_cm[f]), 0);
  }
  ASSERT_EQ(FLC_DatasetFree(ds), 0);
}

TEST(CatCTRPool, NestedFoldZeroLeakageAndParity) {
  const int64_t nrow = 120;
  const int32_t ncol = 3;
  std::vector<float> X_rm(static_cast<size_t>(nrow * ncol));
  std::vector<float> X_cm(static_cast<size_t>(nrow * ncol));
  std::vector<double> y(static_cast<size_t>(nrow));
  std::vector<uint8_t> fids(static_cast<size_t>(nrow));
  for (int64_t r = 0; r < nrow; ++r) {
    const float c0 = static_cast<float>(r % 7);
    const float c1 = static_cast<float>((r * 3) % 11);
    const float x2 = static_cast<float>(r) * 0.01f;
    X_rm[static_cast<size_t>(r * ncol + 0)] = c0;
    X_rm[static_cast<size_t>(r * ncol + 1)] = c1;
    X_rm[static_cast<size_t>(r * ncol + 2)] = x2;
    X_cm[static_cast<size_t>(0 * nrow + r)] = c0;
    X_cm[static_cast<size_t>(1 * nrow + r)] = c1;
    X_cm[static_cast<size_t>(2 * nrow + r)] = x2;
    y[static_cast<size_t>(r)] = ((r % 7 == 0) || (r % 11 == 1)) ? 1.0 : 0.0;
    fids[static_cast<size_t>(r)] = static_cast<uint8_t>(r % 4);
  }
  const int32_t cat_cols[2] = {0, 1};
  const double priors[2] = {1.0, 10.0};
  int32_t out_ncols = 0;
  CatCTRPoolHandle pool = nullptr;
  std::vector<float> init_buf(static_cast<size_t>(nrow * 32), 0.0f);
  ASSERT_EQ(FLC_CatCTRFitTransform(
                X_rm.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1, cat_cols, 2, y.data(), nullptr, fids.data(),
                2, 5, priors, 2, 1, 42, 2, C_API_DTYPE_FLOAT32, 0, init_buf.data(),
                static_cast<int64_t>(init_buf.size()), &out_ncols, &pool),
            0);
  ASSERT_NE(pool, nullptr);
  ASSERT_GT(out_ncols, 0);

  // Zero-leakage proof: mutating ALL labels AND sample_weights in target_fold=1 (including NaN)
  // must leave EVERY byte of the nested fold output bit-identical.
  std::vector<double> y_mut = y;
  std::vector<double> w_a(static_cast<size_t>(nrow), 1.0);
  std::vector<double> w_b(static_cast<size_t>(nrow), 1.0);
  for (int64_t r = 0; r < nrow; ++r) {
    if (fids[static_cast<size_t>(r)] == 1) {
      y_mut[static_cast<size_t>(r)] = std::numeric_limits<double>::quiet_NaN();
      w_b[static_cast<size_t>(r)] = 1e6;
    }
  }
  std::vector<float> out_a(static_cast<size_t>(nrow * out_ncols), 0.0f);
  std::vector<float> out_b(static_cast<size_t>(nrow * out_ncols), 0.0f);
  std::vector<float> out_cm(static_cast<size_t>(nrow * out_ncols), 0.0f);
  ASSERT_EQ(FLC_CatCTRFitNestedFold(
                pool, X_rm.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1, y.data(), w_a.data(), fids.data(),
                1, 4, 42, 2, C_API_DTYPE_FLOAT32, 0, out_a.data(), static_cast<int64_t>(out_a.size())),
            0);
  ASSERT_EQ(FLC_CatCTRFitNestedFold(
                pool, X_rm.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1, y_mut.data(), w_b.data(), fids.data(),
                1, 4, 42, 2, C_API_DTYPE_FLOAT32, 0, out_b.data(), static_cast<int64_t>(out_b.size())),
            0);
  ASSERT_EQ(FLC_CatCTRFitNestedFold(
                pool, X_cm.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 0, y.data(), w_a.data(), fids.data(),
                1, 4, 42, 2, C_API_DTYPE_FLOAT32, 0, out_cm.data(), static_cast<int64_t>(out_cm.size())),
            0);
  for (size_t i = 0; i < out_a.size(); ++i) {
    EXPECT_TRUE(std::isfinite(out_a[i]));
  }
  EXPECT_EQ(std::memcmp(out_a.data(), out_b.data(), out_a.size() * sizeof(float)), 0);
  EXPECT_EQ(std::memcmp(out_a.data(), out_cm.data(), out_a.size() * sizeof(float)), 0);

  // Zero-weight inner complement + extreme 1e18 cancellation + 1e308 large prior tests.
  {
    const float tiny_x[3] = {1.0f, 1.0f, 1.0f};
    const double tiny_y1[3] = {3.0, 4.0, 5.0};
    const double tiny_y2[3] = {1e18, 4.0, 5.0};
    const double tiny_w_zero[3] = {1.0, 0.0, 1.0};
    const uint8_t tiny_f[3] = {0, 0, 1};
    const int32_t c0[1] = {0};
    const double huge_p[1] = {1e308};
    CatCTRPoolHandle hp = nullptr;
    int32_t hc = 0;
    std::vector<double> hb(16, 0.0);
    ASSERT_EQ(FLC_CatCTRFitTransform(tiny_x, C_API_DTYPE_FLOAT32, 3, 1, 1, c0, 1, tiny_y1, nullptr, tiny_f, 1, 0,
                                     huge_p, 1, 1, 7, 1, C_API_DTYPE_FLOAT64, 0, hb.data(), 16, &hc, &hp),
              0);
    std::vector<double> ho1(static_cast<size_t>(3 * hc), 0.0);
    std::vector<double> ho2(static_cast<size_t>(3 * hc), 0.0);
    ASSERT_EQ(FLC_CatCTRFitNestedFold(hp, tiny_x, C_API_DTYPE_FLOAT32, 3, 1, 1, tiny_y1, tiny_w_zero, tiny_f, 1, 2, 7,
                                      1, C_API_DTYPE_FLOAT64, 0, ho1.data(), static_cast<int64_t>(ho1.size())),
              0);
    // Row 0's inner complement has weight 0 -> must fall back to 0.0, never leaking its own label 3.0!
    EXPECT_DOUBLE_EQ(ho1[1], 0.0);
    // Extreme 1e18 label on row 0 must not cancel row 0's complement sum when both rows have unit weight.
    ASSERT_EQ(FLC_CatCTRFitNestedFold(hp, tiny_x, C_API_DTYPE_FLOAT32, 3, 1, 1, tiny_y1, nullptr, tiny_f, 1, 2, 7, 1,
                                      C_API_DTYPE_FLOAT64, 0, ho1.data(), static_cast<int64_t>(ho1.size())),
              0);
    ASSERT_EQ(FLC_CatCTRFitNestedFold(hp, tiny_x, C_API_DTYPE_FLOAT32, 3, 1, 1, tiny_y2, nullptr, tiny_f, 1, 2, 7, 1,
                                      C_API_DTYPE_FLOAT64, 0, ho2.data(), static_cast<int64_t>(ho2.size())),
              0);
    EXPECT_TRUE(std::isfinite(ho1[1]));
    EXPECT_DOUBLE_EQ(ho1[1], ho2[1]);
    ASSERT_EQ(FLC_CatCTRPoolFree(hp), 0);
  }

  // Error validation: invalid inner_nfold, invalid target_fold, undersized buffer.
  EXPECT_NE(FLC_CatCTRFitNestedFold(
                pool, X_rm.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1, y.data(), nullptr, fids.data(),
                1, 1, 42, 2, C_API_DTYPE_FLOAT32, 0, out_a.data(), static_cast<int64_t>(out_a.size())),
            0);
  EXPECT_NE(FLC_CatCTRFitNestedFold(
                pool, X_rm.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1, y.data(), nullptr, fids.data(),
                9, 4, 42, 2, C_API_DTYPE_FLOAT32, 0, out_a.data(), static_cast<int64_t>(out_a.size())),
            0);
  EXPECT_NE(FLC_CatCTRFitNestedFold(
                pool, X_rm.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1, y.data(), nullptr, fids.data(),
                1, 4, 42, 2, C_API_DTYPE_FLOAT32, 0, out_a.data(), static_cast<int64_t>(out_a.size()) - 1),
            0);

  ASSERT_EQ(FLC_CatCTRPoolFree(pool), 0);
}

}  // namespace
