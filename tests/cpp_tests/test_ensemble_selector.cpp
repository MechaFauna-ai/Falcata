/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

TEST(EnsembleSelector, NonNegativeRidgeRecoversSparseWeightsAndIntercept) {
  // True model: y = 0.65 * m0 + 0.35 * m2 + 1.25 (m1 and m3 are noise/negative-correlated).
  constexpr int64_t kRows = 400;
  constexpr int kModels = 4;
  std::vector<double> X(static_cast<size_t>(kRows) * kModels);
  std::vector<double> y(static_cast<size_t>(kRows));
  for (int64_t i = 0; i < kRows; ++i) {
    const double a = std::sin(static_cast<double>(i) * 0.13);
    const double b = std::cos(static_cast<double>(i) * 0.29);
    const double c = std::sin(static_cast<double>(i) * 0.47 + 0.5);
    const double d = -0.8 * a + 0.1 * std::cos(static_cast<double>(i) * 0.71);
    X[static_cast<size_t>(i) * kModels + 0] = a;
    X[static_cast<size_t>(i) * kModels + 1] = d;
    X[static_cast<size_t>(i) * kModels + 2] = c;
    X[static_cast<size_t>(i) * kModels + 3] = b;
    y[static_cast<size_t>(i)] = 0.65 * a + 0.35 * c + 1.25;
  }

  double w[kModels] = {};
  double intercept = 0.0;
  ASSERT_EQ(FLC_FitNonNegativeRidge(X.data(), y.data(), nullptr, kRows, kModels, 0.0, 1, 0, 2000, 1e-12, 2, w, &intercept), 0);
  EXPECT_NEAR(w[0], 0.65, 1e-6);
  EXPECT_NEAR(w[1], 0.0, 1e-8);
  EXPECT_NEAR(w[2], 0.35, 1e-6);
  EXPECT_NEAR(w[3], 0.0, 1e-8);
  EXPECT_NEAR(intercept, 1.25, 1e-6);

  // Simplex constraint recovers exact weights summing to 1.
  double w_simp[kModels] = {};
  double b_simp = 0.0;
  ASSERT_EQ(FLC_FitNonNegativeRidge(X.data(), y.data(), nullptr, kRows, kModels, 0.0, 1, 1, 3000, 1e-12, 2, w_simp, &b_simp), 0);
  double sum_w = 0.0;
  for (int j = 0; j < kModels; ++j) {
    EXPECT_GE(w_simp[j], 0.0);
    sum_w += w_simp[j];
  }
  EXPECT_NEAR(sum_w, 1.0, 1e-9);
  EXPECT_NEAR(w_simp[0], 0.65, 1e-5);
  EXPECT_NEAR(w_simp[2], 0.35, 1e-5);
  EXPECT_NEAR(b_simp, 1.25, 1e-5);
}

TEST(EnsembleSelector, NonNegativeLogisticOptimizesBinaryLogloss) {
  constexpr int64_t kRows = 500;
  constexpr int kModels = 3;
  std::vector<double> X(static_cast<size_t>(kRows) * kModels);
  std::vector<double> y(static_cast<size_t>(kRows));
  for (int64_t i = 0; i < kRows; ++i) {
    const double s0 = std::sin(static_cast<double>(i) * 0.11) * 2.5;
    const double s1 = -s0;  // Anti-correlated bad model -> should get weight 0.
    const double s2 = std::cos(static_cast<double>(i) * 0.23) * 2.0;
    X[static_cast<size_t>(i) * kModels + 0] = s0;
    X[static_cast<size_t>(i) * kModels + 1] = s1;
    X[static_cast<size_t>(i) * kModels + 2] = s2;
    const double logit = 0.7 * s0 + 0.5 * s2 - 0.3;
    y[static_cast<size_t>(i)] = (logit > 0.0) ? 1.0 : 0.0;
  }

  double w[kModels] = {};
  double intercept = 0.0;
  ASSERT_EQ(FLC_FitNonNegativeLogistic(X.data(), y.data(), nullptr, kRows, kModels, 1e-2, 1, 0, 400, 1e-8, 2, w, &intercept), 0);
  EXPECT_GT(w[0], 0.5);
  EXPECT_NEAR(w[1], 0.0, 1e-8);
  EXPECT_GT(w[2], 0.3);
  EXPECT_LT(intercept, 0.0);

  // Simplex-constrained logistic selector must satisfy w >= 0, sum(w) == 1, and drop the anti-correlated model.
  double w_simp[kModels] = {};
  double b_simp = 0.0;
  ASSERT_EQ(FLC_FitNonNegativeLogistic(X.data(), y.data(), nullptr, kRows, kModels, 1e-2, 1, 1, 400, 1e-8, 2, w_simp, &b_simp), 0);
  double sum_w = 0.0;
  for (int j = 0; j < kModels; ++j) {
    EXPECT_GE(w_simp[j], 0.0);
    sum_w += w_simp[j];
  }
  EXPECT_NEAR(sum_w, 1.0, 1e-8);
  EXPECT_NEAR(w_simp[0], 0.895383, 1e-4);
  EXPECT_NEAR(w_simp[1], 0.0, 1e-6);
  EXPECT_NEAR(w_simp[2], 0.104617, 1e-4);
}

TEST(EnsembleSelector, CaruanaGreedySelectsBestSubset) {
  constexpr int64_t kRows = 300;
  constexpr int kModels = 4;
  std::vector<double> X(static_cast<size_t>(kRows) * kModels);
  std::vector<double> y(static_cast<size_t>(kRows));
  for (int64_t i = 0; i < kRows; ++i) {
    const double a = std::sin(static_cast<double>(i) * 0.17);
    const double b = std::cos(static_cast<double>(i) * 0.31);
    X[static_cast<size_t>(i) * kModels + 0] = a + 0.3 * b;
    X[static_cast<size_t>(i) * kModels + 1] = a - 0.3 * b;
    X[static_cast<size_t>(i) * kModels + 2] = 5.0 * b;  // noisy bad model
    X[static_cast<size_t>(i) * kModels + 3] = -a;       // inverted model
    y[static_cast<size_t>(i)] = a;
  }

  double w[kModels] = {};
  double best_loss = 1e9;
  ASSERT_EQ(FLC_FitCaruanaGreedy(X.data(), y.data(), nullptr, kRows, kModels, 0, 20, 0, 2, w, &best_loss), 0);
  EXPECT_NEAR(w[0] + w[1], 1.0, 1e-9);
  EXPECT_NEAR(w[2], 0.0, 1e-9);
  EXPECT_NEAR(w[3], 0.0, 1e-9);
  EXPECT_LT(best_loss, 1e-6);

  // Caruana with logloss, ROC-AUC, sample_weight, and init_top_k.
  std::vector<double> y_bin(static_cast<size_t>(kRows));
  std::vector<double> sw(static_cast<size_t>(kRows), 1.0);
  for (int64_t i = 0; i < kRows; ++i) {
    y_bin[static_cast<size_t>(i)] = (y[static_cast<size_t>(i)] > 0.0) ? 1.0 : 0.0;
    sw[static_cast<size_t>(i)] = (i % 2 == 0) ? 2.0 : 0.5;
  }
  double w_ll[kModels] = {};
  double loss_ll = 1e9;
  ASSERT_EQ(FLC_FitCaruanaGreedy(X.data(), y_bin.data(), sw.data(), kRows, kModels, 1, 20, 2, 2, w_ll, &loss_ll), 0);
  EXPECT_GT(w_ll[0] + w_ll[1], 0.8);
  EXPECT_NEAR(w_ll[3], 0.0, 1e-9);

  double w_auc[kModels] = {};
  double loss_auc = 1e9;
  ASSERT_EQ(FLC_FitCaruanaGreedy(X.data(), y_bin.data(), sw.data(), kRows, kModels, 2, 20, 1, 2, w_auc, &loss_auc), 0);
  EXPECT_GT(w_auc[0] + w_auc[1], 0.8);
  EXPECT_LT(loss_auc, 0.05);
}

TEST(EnsembleSelector, SimplexRidgeConvergesOnAntiCorrelatedColumnsAndRejectsNonFinite) {
  // Anti-correlated columns where uniform power-iteration seed [1,1]/sqrt(2) is orthogonal
  // to the dominant eigenvector [1,-1]/sqrt(2). Exact optimum is w = [0.75, 0.25], b = 0.
  const double X[4] = {-1.0, 1.0, 1.0, -1.0};
  const double y[2] = {-0.5, 0.5};
  double w[2] = {};
  double b = 0.0;
  ASSERT_EQ(FLC_FitNonNegativeRidge(X, y, nullptr, 2, 2, 0.0, 1, 1, 2000, 1e-12, 1, w, &b), 0);
  EXPECT_NEAR(w[0], 0.75, 1e-5);
  EXPECT_NEAR(w[1], 0.25, 1e-5);
  EXPECT_NEAR(b, 0.0, 1e-5);

  // Non-finite X must be rejected by all three selectors instead of propagating NaNs.
  const double X_nan[4] = {1.0, std::numeric_limits<double>::quiet_NaN(), 0.5, -0.5};
  double loss = 0.0;
  EXPECT_NE(FLC_FitNonNegativeRidge(X_nan, y, nullptr, 2, 2, 0.0, 1, 0, 100, 1e-8, 1, w, &b), 0);
  EXPECT_NE(FLC_FitNonNegativeLogistic(X_nan, y, nullptr, 2, 2, 0.01, 1, 0, 100, 1e-8, 1, w, &b), 0);
  EXPECT_NE(FLC_FitCaruanaGreedy(X_nan, y, nullptr, 2, 2, 0, 10, 0, 1, w, &loss), 0);
}

TEST(EnsembleSelector, RadixSortRankingExactParityWithTiesAndNegZero) {
  // N = 4096 exercises the 11-bit LSD radix sort path (>= 2048); verify exact tie-aware
  // ROC-AUC and PR-AUC parity including -0.0 == +0.0, negative/subnormal/large doubles,
  // unweighted and weighted paths, and Caruana multi-threaded workspace reuse.
  constexpr int64_t kN = 4096;
  std::vector<double> scores(static_cast<size_t>(kN));
  std::vector<double> y(static_cast<size_t>(kN));
  std::vector<double> sw(static_cast<size_t>(kN));
  std::mt19937_64 rng(20261223ULL);
  std::normal_distribution<double> norm_dist(0.0, 2.0);
  for (int64_t i = 0; i < kN; ++i) {
    y[static_cast<size_t>(i)] = (i % 13 == 0) ? 1.0 : 0.0;
    sw[static_cast<size_t>(i)] = (i % 3 == 0) ? 2.5 : 0.75;
    if (i < 128) {
      scores[static_cast<size_t>(i)] = -0.0;
    } else if (i < 256) {
      scores[static_cast<size_t>(i)] = +0.0;
    } else if (i < 384) {
      scores[static_cast<size_t>(i)] = (i % 2 == 0) ? -1e-310 : 1e-310;  // subnormals
    } else if (i < 512) {
      scores[static_cast<size_t>(i)] = (i % 2 == 0) ? -1e100 : 1e100;
    } else {
      scores[static_cast<size_t>(i)] =
          std::round((norm_dist(rng) + 1.5 * y[static_cast<size_t>(i)]) * 20.0) / 20.0;
    }
  }

  // Reference exact std::sort tie-aware AUC and AP.
  std::vector<int64_t> ord(static_cast<size_t>(kN));
  std::iota(ord.begin(), ord.end(), 0);
  std::sort(ord.begin(), ord.end(), [&](int64_t a, int64_t b) {
    return scores[static_cast<size_t>(a)] > scores[static_cast<size_t>(b)];
  });
  auto ref_metrics = [&](const double* w_ptr, double* out_neg_auc, double* out_neg_ap) {
    double total_pos = 0.0;
    double total_neg = 0.0;
    for (int64_t i = 0; i < kN; ++i) {
      const double wi = (w_ptr != nullptr) ? w_ptr[static_cast<size_t>(i)] : 1.0;
      if (y[static_cast<size_t>(i)] > 0.0) total_pos += wi;
      else total_neg += wi;
    }
    double tp = 0.0, fp = 0.0, auc_num = 0.0, ap = 0.0;
    int64_t i = 0;
    while (i < kN) {
      int64_t j = i;
      const double cur_s = scores[static_cast<size_t>(ord[static_cast<size_t>(i)])];
      double gp = 0.0, gn = 0.0;
      while (j < kN && scores[static_cast<size_t>(ord[static_cast<size_t>(j)])] == cur_s) {
        const size_t idx = static_cast<size_t>(ord[static_cast<size_t>(j)]);
        const double wi = (w_ptr != nullptr) ? w_ptr[idx] : 1.0;
        if (y[idx] > 0.0) gp += wi;
        else gn += wi;
        ++j;
      }
      auc_num += gn * (tp + 0.5 * gp);
      tp += gp;
      fp += gn;
      if (gp > 0.0 && (tp + fp) > 0.0) {
        ap += (gp / total_pos) * (tp / (tp + fp));
      }
      i = j;
    }
    *out_neg_auc = 1.0 - auc_num / (total_pos * total_neg);
    *out_neg_ap = 1.0 - ap;
  };

  for (const double* w_ptr :
       {static_cast<const double*>(nullptr), static_cast<const double*>(sw.data())}) {
    double ref_auc = 0.0, ref_ap = 0.0;
    ref_metrics(w_ptr, &ref_auc, &ref_ap);
    double w_out[1] = {};
    double got_auc = 0.0, got_ap = 0.0;
    ASSERT_EQ(FLC_FitCaruanaGreedy(scores.data(), y.data(), w_ptr, kN, 1, 2, 1, 1, 2, w_out, &got_auc), 0);
    ASSERT_EQ(FLC_FitCaruanaGreedy(scores.data(), y.data(), w_ptr, kN, 1, 3, 1, 1, 2, w_out, &got_ap), 0);
    EXPECT_NEAR(got_auc, ref_auc, 1e-13);
    EXPECT_NEAR(got_ap, ref_ap, 1e-13);

    // Direct raw-column scoring via FLC_EnsembleScoreStage1OOF preserves -0.0 bit pattern into radix sort.
    double s1_auc = 0.0, s1_ap = 0.0;
    ASSERT_EQ(FLC_EnsembleScoreStage1OOF(scores.data(), y.data(), w_ptr, kN, 1, 1, 2, 1.0, 2, &s1_auc), 0);
    ASSERT_EQ(FLC_EnsembleScoreStage1OOF(scores.data(), y.data(), w_ptr, kN, 1, 1, 3, 1.0, 2, &s1_ap), 0);
    EXPECT_NEAR(s1_auc, ref_auc, 1e-13);
    EXPECT_NEAR(s1_ap, ref_ap, 1e-13);
  }

  // Multi-model multi-step greedy workspace reuse: serial (1 thread) vs parallel (4 threads) exact parity.
  constexpr int kM = 4;
  std::vector<double> X_multi(static_cast<size_t>(kN) * kM);
  for (int64_t i = 0; i < kN; ++i) {
    X_multi[static_cast<size_t>(i) * kM + 0] = scores[static_cast<size_t>(i)];
    X_multi[static_cast<size_t>(i) * kM + 1] = 0.5 * scores[static_cast<size_t>(i)] + 0.3 * y[static_cast<size_t>(i)];
    X_multi[static_cast<size_t>(i) * kM + 2] = -0.2 * scores[static_cast<size_t>(i)];
    X_multi[static_cast<size_t>(i) * kM + 3] = (i % 7 == 0) ? 1.0 : -1.0;
  }
  double w_serial[kM] = {}, w_par[kM] = {};
  double l_serial = 0.0, l_par = 0.0;
  ASSERT_EQ(FLC_FitCaruanaGreedy(X_multi.data(), y.data(), nullptr, kN, kM, 3, 8, 1, 1, w_serial, &l_serial), 0);
  ASSERT_EQ(FLC_FitCaruanaGreedy(X_multi.data(), y.data(), nullptr, kN, kM, 3, 8, 1, 4, w_par, &l_par), 0);
  EXPECT_NEAR(l_serial, l_par, 1e-13);
  for (int j = 0; j < kM; ++j) {
    EXPECT_NEAR(w_serial[j], w_par[j], 1e-12);
  }
}

TEST(EnsembleSelector, RankNormalizeColsTiesConstantNaNsNegZeroSingleRowAndLargeN) {
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  // Basic ties + constant column + negative zero + infinities + NaNs.
  // 5 rows x 4 cols (row-major):
  // col0: [2.0, 1.0, 2.0, 3.0, 2.0] -> sorted [1, 2, 2, 2, 3] -> ranks [0.5, 0.0, 0.5, 1.0, 0.5]
  // col1: [7.0, 7.0, 7.0, 7.0, 7.0] -> constant -> all 0.5
  // col2: [-0.0, +0.0, -inf, +inf, -0.0] -> [-inf, 0, 0, 0, +inf] -> [0.5, 0.5, 0.0, 1.0, 0.5]
  // col3: [2.0, NaN, 1.0, NaN, 2.0] -> [1.0(r2), 2.0(r0,r4), NaN(r1), NaN(r3)] -> [0.375, 0.75, 0.0, 1.0, 0.375]
  const double X[20] = {
      2.0,  7.0, -0.0, 2.0,
      1.0,  7.0,  0.0, qnan,
      2.0,  7.0, -inf, 1.0,
      3.0,  7.0,  inf, qnan,
      2.0,  7.0, -0.0, 2.0,
  };
  double out[20] = {};
  ASSERT_EQ(FLC_RankNormalizeCols(X, 5, 4, 2, out), 0);
  const double expected[20] = {
      0.5, 0.5, 0.5, 0.375,
      0.0, 0.5, 0.5, 0.75,
      0.5, 0.5, 0.0, 0.0,
      1.0, 0.5, 1.0, 1.0,
      0.5, 0.5, 0.5, 0.375,
  };
  for (int i = 0; i < 20; ++i) {
    EXPECT_NEAR(out[i], expected[i], 1e-15) << "index " << i;
  }

  // In-place execution (X == out) matches out-of-place bit-for-bit.
  std::vector<double> inplace(X, X + 20);
  ASSERT_EQ(FLC_RankNormalizeCols(inplace.data(), 5, 4, 2, inplace.data()), 0);
  for (int i = 0; i < 20; ++i) {
    EXPECT_DOUBLE_EQ(inplace[static_cast<size_t>(i)], out[i]);
  }

  // All-NaN column preserves row order [0.0, 0.5, 1.0].
  const double all_nan[3] = {qnan, qnan, qnan};
  double out_nan[3] = {};
  ASSERT_EQ(FLC_RankNormalizeCols(all_nan, 3, 1, 1, out_nan), 0);
  EXPECT_DOUBLE_EQ(out_nan[0], 0.0);
  EXPECT_DOUBLE_EQ(out_nan[1], 0.5);
  EXPECT_DOUBLE_EQ(out_nan[2], 1.0);

  // Single row -> 0.0 across all columns (even for constant/NaN inputs).
  const double single_row[3] = {42.0, -0.0, qnan};
  double out_single[3] = {-1.0, -1.0, -1.0};
  ASSERT_EQ(FLC_RankNormalizeCols(single_row, 1, 3, 2, out_single), 0);
  for (int j = 0; j < 3; ++j) {
    EXPECT_DOUBLE_EQ(out_single[j], 0.0);
  }

  // Empty matrix is a clean no-op even with null pointers.
  ASSERT_EQ(FLC_RankNormalizeCols(nullptr, 0, 3, 1, nullptr), 0);
  ASSERT_EQ(FLC_RankNormalizeCols(nullptr, 5, 0, 1, nullptr), 0);

  // Invalid dimensions / null pointers must fail.
  EXPECT_NE(FLC_RankNormalizeCols(X, -1, 2, 1, out), 0);
  EXPECT_NE(FLC_RankNormalizeCols(X, 2, -1, 1, out), 0);
  EXPECT_NE(FLC_RankNormalizeCols(nullptr, 2, 2, 1, out), 0);
  EXPECT_NE(FLC_RankNormalizeCols(X, 2, 2, 1, nullptr), 0);

  // Large N = 4096 exercises the 11-bit LSD radix sort path with ties, -0.0, subnormals, NaNs, and constant col.
  constexpr int64_t kN = 4096;
  constexpr int kC = 4;
  std::vector<double> X_big(static_cast<size_t>(kN) * kC);
  std::mt19937_64 rng(1136001ULL);
  std::normal_distribution<double> norm_dist(0.0, 3.0);
  for (int64_t i = 0; i < kN; ++i) {
    const size_t base = static_cast<size_t>(i) * kC;
    if (i < 100) {
      X_big[base + 0] = -0.0;
    } else if (i < 200) {
      X_big[base + 0] = +0.0;
    } else if (i < 300) {
      X_big[base + 0] = (i % 2 == 0) ? -1e-310 : 1e-310;
    } else {
      X_big[base + 0] = std::round(norm_dist(rng) * 10.0) / 10.0;
    }
    X_big[base + 1] = 3.14159;  // constant
    X_big[base + 2] = (i % 97 == 0) ? qnan : std::round(norm_dist(rng) * 4.0) / 4.0;
    X_big[base + 3] = static_cast<double>(kN - 1 - i);  // strictly descending
  }
  std::vector<double> out_1t(static_cast<size_t>(kN) * kC);
  std::vector<double> out_4t(static_cast<size_t>(kN) * kC);
  ASSERT_EQ(FLC_RankNormalizeCols(X_big.data(), kN, kC, 1, out_1t.data()), 0);
  ASSERT_EQ(FLC_RankNormalizeCols(X_big.data(), kN, kC, 4, out_4t.data()), 0);
  for (size_t idx = 0; idx < out_1t.size(); ++idx) {
    EXPECT_DOUBLE_EQ(out_1t[idx], out_4t[idx]);
  }
  // Verify col1 constant == 0.5 and col3 strictly reversed [0, 1].
  for (int64_t i = 0; i < kN; ++i) {
    EXPECT_DOUBLE_EQ(out_1t[static_cast<size_t>(i) * kC + 1], 0.5);
    EXPECT_NEAR(out_1t[static_cast<size_t>(i) * kC + 3],
                static_cast<double>(kN - 1 - i) / static_cast<double>(kN - 1), 1e-15);
  }
  // Verify col0 and col2 against reference std::stable_sort tie-averaging.
  for (int col : {0, 2}) {
    std::vector<int64_t> ord(static_cast<size_t>(kN));
    std::iota(ord.begin(), ord.end(), int64_t{0});
    std::stable_sort(ord.begin(), ord.end(), [&](int64_t a, int64_t b) {
      const double va = X_big[static_cast<size_t>(a) * kC + static_cast<size_t>(col)];
      const double vb = X_big[static_cast<size_t>(b) * kC + static_cast<size_t>(col)];
      const bool na = std::isnan(va), nb = std::isnan(vb);
      if (na != nb) return !na;
      if (na) return false;
      return va < vb;
    });
    std::vector<double> ref(static_cast<size_t>(kN));
    int64_t pos = 0;
    while (pos < kN) {
      const double v0 = X_big[static_cast<size_t>(ord[static_cast<size_t>(pos)]) * kC + static_cast<size_t>(col)];
      int64_t end = pos + 1;
      if (!std::isnan(v0)) {
        while (end < kN &&
               X_big[static_cast<size_t>(ord[static_cast<size_t>(end)]) * kC + static_cast<size_t>(col)] == v0) {
          ++end;
        }
      }
      const double avg = 0.5 * static_cast<double>(pos + end - 1) / static_cast<double>(kN - 1);
      for (int64_t p = pos; p < end; ++p) {
        ref[static_cast<size_t>(ord[static_cast<size_t>(p)])] = avg;
      }
      pos = end;
    }
    for (int64_t i = 0; i < kN; ++i) {
      EXPECT_DOUBLE_EQ(out_1t[static_cast<size_t>(i) * kC + static_cast<size_t>(col)],
                       ref[static_cast<size_t>(i)]);
    }
  }
}

TEST(EnsembleSelector, EvalOOFLossAllMetricsWeightsAndEdgeCases) {
  double loss = 0.0;

  // 1. Regression RMSE (unweighted and weighted with zero-weight row).
  const double pred_r[4] = {1.0, 2.0, 5.0, 100.0};
  const double y_r[4] = {1.0, 4.0, 2.0, 0.0};
  const double sw_r[4] = {1.0, 2.0, 1.0, 0.0};
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(pred_r, y_r, nullptr, 4, 1, 0, 0, 0, &loss), 0);
  EXPECT_NEAR(loss, std::sqrt((0.0 + 4.0 + 9.0 + 10000.0) / 4.0), 1e-12);
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(pred_r, y_r, sw_r, 4, 1, 0, 0, 0, &loss), 0);
  EXPECT_NEAR(loss, std::sqrt((0.0 + 8.0 + 9.0) / 4.0), 1e-12);

  // 2. Binary raw-logit logloss including extreme +/-1000 logits (no overflow/NaN).
  const double z_ext[4] = {1000.0, -1000.0, 1000.0, -1000.0};
  const double y_b[4] = {1.0, 0.0, 0.0, 1.0};
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(z_ext, y_b, nullptr, 4, 1, 1, 0, 1, &loss), 0);
  EXPECT_NEAR(loss, 500.0, 1e-12);

  // 3. Binary probability logloss with clipping outside [1e-15, 1 - 1e-15].
  const double p_clip[4] = {1.5, -0.2, 0.75, 0.25};
  const double sw_b[4] = {1.0, 2.0, 3.0, 4.0};
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(p_clip, y_b, sw_b, 4, 1, 1, 1, 1, &loss), 0);
  const double exp_p_ll = (1.0 * (-std::log(1.0 - 1e-15)) + 2.0 * (-std::log(1.0 - 1e-15)) +
                           3.0 * (-std::log(0.25)) + 4.0 * (-std::log(0.25))) /
                          10.0;
  EXPECT_NEAR(loss, exp_p_ll, 1e-12);

  // 4. Binary ROC-AUC & PR-AUC (ties, unweighted & weighted, degenerate single-class).
  const double sc_b[4] = {0.9, 0.5, 0.5, 0.1};
  const double y_rank[4] = {1.0, 1.0, 0.0, 0.0};
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(sc_b, y_rank, nullptr, 4, 1, 1, 0, 2, &loss), 0);
  // Ties at 0.5 -> AUC = (1*1 + 1*0.5 + 1*0 + 0) / 4 = 0.875 -> 1 - AUC = 0.125.
  EXPECT_NEAR(loss, 0.125, 1e-13);
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(sc_b, y_rank, nullptr, 4, 1, 1, 1, 2, &loss), 0);
  EXPECT_NEAR(loss, 0.125, 1e-13);
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(sc_b, y_rank, nullptr, 4, 1, 1, 0, 3, &loss), 0);
  // AP: group0 (tp=1, fp=0): 0.5 * 1.0; group1 (tp=2, fp=1): 0.5 * (2/3) => AP = 5/6 -> 1 - AP = 1/6.
  EXPECT_NEAR(loss, 1.0 / 6.0, 1e-13);

  // Weighted ROC-AUC & PR-AUC with known hand-calculated values.
  // weights = [2, 3, 1, 4], total_pos = 5, total_neg = 5:
  //   group 0.9: gp=2, gn=0 -> tp=2, fp=0, auc_num=0, ap += (2/5)*(2/2) = 0.4
  //   group 0.5: gp=3, gn=1 -> auc_num += 1*(2 + 1.5)=3.5; tp=5, fp=1; ap += (3/5)*(5/6) = 0.5
  //   group 0.1: gp=0, gn=4 -> auc_num += 4*(5 + 0)=20.0; tp=5, fp=5
  // => AUC = 23.5 / 25 = 0.94 -> 1 - AUC = 0.06; AP = 0.9 -> 1 - AP = 0.1.
  const double sw_rank[4] = {2.0, 3.0, 1.0, 4.0};
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(sc_b, y_rank, sw_rank, 4, 1, 1, 0, 2, &loss), 0);
  EXPECT_NEAR(loss, 0.06, 1e-13);
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(sc_b, y_rank, sw_rank, 4, 1, 1, 0, 3, &loss), 0);
  EXPECT_NEAR(loss, 0.10, 1e-13);

  // Degenerate all-negative binary labels: ROC-AUC loss = 0.5, PR-AUC loss = 1.0.
  const double y_all0[4] = {0.0, 0.0, 0.0, 0.0};
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(sc_b, y_all0, nullptr, 4, 1, 1, 0, 2, &loss), 0);
  EXPECT_DOUBLE_EQ(loss, 0.5);
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(sc_b, y_all0, nullptr, 4, 1, 1, 0, 3, &loss), 0);
  EXPECT_DOUBLE_EQ(loss, 1.0);

  // 5. Multiclass raw-logit logloss (including extreme logits and sample_weight).
  const double mc_logits[9] = {
      1000.0, -1000.0, -1000.0,  // y=0 -> loss ~ 0
      0.0, 0.0, 0.0,             // y=1 -> loss = log(3)
      -1000.0, 1000.0, -1000.0,  // y=2 -> loss = 2000
  };
  const double y_mc[3] = {0.0, 1.0, 2.0};
  const double sw_mc[3] = {2.0, 3.0, 0.0};
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(mc_logits, y_mc, nullptr, 3, 3, 2, 0, 4, &loss), 0);
  EXPECT_NEAR(loss, (0.0 + std::log(3.0) + 2000.0) / 3.0, 1e-12);
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(mc_logits, y_mc, sw_mc, 3, 3, 2, 0, 4, &loss), 0);
  EXPECT_NEAR(loss, (3.0 * std::log(3.0)) / 5.0, 1e-12);

  // 6. Non-finite preds yield +inf cleanly across ALL metrics (including is_prob=1 with NaN).
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double p_nan[4] = {0.5, qnan, 0.2, 0.8};
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(p_nan, y_r, nullptr, 4, 1, 0, 0, 0, &loss), 0);
  EXPECT_TRUE(std::isinf(loss) && loss > 0.0);
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(p_nan, y_b, nullptr, 4, 1, 1, 0, 1, &loss), 0);
  EXPECT_TRUE(std::isinf(loss) && loss > 0.0);
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(p_nan, y_b, nullptr, 4, 1, 1, 1, 1, &loss), 0);
  EXPECT_TRUE(std::isinf(loss) && loss > 0.0);
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(p_nan, y_b, nullptr, 4, 1, 1, 0, 2, &loss), 0);
  EXPECT_TRUE(std::isinf(loss) && loss > 0.0);
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(p_nan, y_b, nullptr, 4, 1, 1, 0, 3, &loss), 0);
  EXPECT_TRUE(std::isinf(loss) && loss > 0.0);
  double mc_nan[9];
  std::copy(mc_logits, mc_logits + 9, mc_nan);
  mc_nan[4] = qnan;
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(mc_nan, y_mc, nullptr, 3, 3, 2, 0, 4, &loss), 0);
  EXPECT_TRUE(std::isinf(loss) && loss > 0.0);

  // Non-finite pred on a zero-weight row also yields +inf consistently across all 5 metrics.
  const double p_nan_zw[4] = {0.5, 0.3, 0.2, qnan};
  const double sw_zw[4] = {1.0, 1.0, 1.0, 0.0};
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(p_nan_zw, y_r, sw_zw, 4, 1, 0, 0, 0, &loss), 0);
  EXPECT_TRUE(std::isinf(loss) && loss > 0.0);
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(p_nan_zw, y_b, sw_zw, 4, 1, 1, 0, 1, &loss), 0);
  EXPECT_TRUE(std::isinf(loss) && loss > 0.0);
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(p_nan_zw, y_b, sw_zw, 4, 1, 1, 1, 1, &loss), 0);
  EXPECT_TRUE(std::isinf(loss) && loss > 0.0);
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(p_nan_zw, y_b, sw_zw, 4, 1, 1, 0, 2, &loss), 0);
  EXPECT_TRUE(std::isinf(loss) && loss > 0.0);
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(p_nan_zw, y_b, sw_zw, 4, 1, 1, 0, 3, &loss), 0);
  EXPECT_TRUE(std::isinf(loss) && loss > 0.0);
  double mc_nan_zw[9];
  std::copy(mc_logits, mc_logits + 9, mc_nan_zw);
  mc_nan_zw[8] = qnan;  // row 2 has sample_weight = 0.0
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(mc_nan_zw, y_mc, sw_mc, 3, 3, 2, 0, 4, &loss), 0);
  EXPECT_TRUE(std::isinf(loss) && loss > 0.0);

  // 7. Invalid arguments must fail with non-zero status.
  const double sw_zero[4] = {0.0, 0.0, 0.0, 0.0};
  const double sw_neg[4] = {1.0, -0.5, 1.0, 1.0};
  const double y_bad_mc[3] = {0.0, 3.0, 1.0};
  EXPECT_NE(FLC_EnsembleEvalOOFLoss(pred_r, y_r, nullptr, 0, 1, 0, 0, 0, &loss), 0);
  EXPECT_NE(FLC_EnsembleEvalOOFLoss(pred_r, y_r, nullptr, 4, 1, 3, 0, 0, &loss), 0);
  EXPECT_NE(FLC_EnsembleEvalOOFLoss(pred_r, y_r, nullptr, 4, 1, 0, 1, 0, &loss), 0);
  EXPECT_NE(FLC_EnsembleEvalOOFLoss(pred_r, y_r, nullptr, 4, 1, 0, 0, 1, &loss), 0);
  EXPECT_NE(FLC_EnsembleEvalOOFLoss(sc_b, y_b, nullptr, 4, 1, 1, 0, 0, &loss), 0);
  EXPECT_NE(FLC_EnsembleEvalOOFLoss(mc_logits, y_mc, nullptr, 3, 1, 2, 0, 4, &loss), 0);
  EXPECT_NE(FLC_EnsembleEvalOOFLoss(mc_logits, y_mc, nullptr, 3, 3, 2, 1, 4, &loss), 0);
  EXPECT_NE(FLC_EnsembleEvalOOFLoss(mc_logits, y_bad_mc, nullptr, 3, 3, 2, 0, 4, &loss), 0);
  EXPECT_NE(FLC_EnsembleEvalOOFLoss(pred_r, y_r, sw_zero, 4, 1, 0, 0, 0, &loss), 0);
  EXPECT_NE(FLC_EnsembleEvalOOFLoss(pred_r, y_r, sw_neg, 4, 1, 0, 0, 0, &loss), 0);
}

TEST(EnsembleSelector, GroupBalancedBlendOrderHeldOutMomentsAndMapping) {
  const std::vector<double> P = {0, 2, 1, 1, 2, 0, 2, 6, 1, 3, 2, 4};
  const std::vector<int> cand = {2, 0, 1}, group = {1, 0, 0};
  double w[3], b = -1.0;
  std::vector<double> pred(4);
  const auto fit = [&](const std::vector<int>& c, const std::vector<int>& g, int n_groups, const uint8_t* folds,
                       int z_members, int z_groups) {
    return FLC_EnsembleFitGroupBalancedBlend(P.data(), nullptr, nullptr, folds, 4, 3, c.data(), g.data(), nullptr,
                                             static_cast<int>(c.size()), nullptr, n_groups, z_members, z_groups, 2,
                                             w, &b, pred.data(), nullptr);
  };
  ASSERT_EQ(fit(cand, group, 2, nullptr, 0, 0), 0);
  EXPECT_EQ(w[0], 0.25);
  EXPECT_EQ(w[1], 0.25);
  EXPECT_EQ(w[2], 0.5);
  EXPECT_EQ(b, 0.0);

  // Standardize the group means {1, 1.5, 4, 2.5} and {1, 0, 1, 4} (both have mean and variance of simple form).
  ASSERT_EQ(fit(cand, group, 2, nullptr, 0, 1), 0);
  const double sd_u = std::sqrt(1.3125), sd_c = 1.5;
  EXPECT_NEAR(w[0], 0.25 / sd_u, 1e-14);
  EXPECT_NEAR(w[1], 0.25 / sd_u, 1e-14);
  EXPECT_NEAR(w[2], 0.5 / sd_c, 1e-14);
  EXPECT_NEAR(b, -(0.5 * 2.25 / sd_u + 0.5 * 1.5 / sd_c), 1e-14);
  const std::vector<double> after = pred;
  ASSERT_EQ(fit(cand, group, 2, nullptr, 1, 1), 0);
  EXPECT_GT(std::fabs(pred[2] - after[2]), 1e-3);

  // Rows 0 and 1 are predicted with the moments of rows 2 and 3: u = {4, 2.5}, c = {1, 4}.
  const std::vector<uint8_t> folds = {7, 7, 9, 9};
  ASSERT_EQ(fit(cand, group, 2, folds.data(), 0, 1), 0);
  EXPECT_NEAR(pred[0], 0.5 * (1.0 - 3.25) / 0.75 + 0.5 * (1.0 - 2.5) / 1.5, 1e-14);
  EXPECT_NEAR(w[2], 0.5 / sd_c, 1e-14);

  EXPECT_NE(fit({0, 1}, {0, 0}, 1, nullptr, 0, 0), 0);           // candidate 2 is missing
  EXPECT_NE(fit({0, 1, 1, 2}, {0, 0, 1, 1}, 2, nullptr, 0, 0), 0);  // duplicate
  EXPECT_NE(fit({0, 1, 3}, {0, 0, 1}, 2, nullptr, 0, 0), 0);        // unknown candidate
  EXPECT_NE(fit(cand, group, 3, nullptr, 0, 0), 0);                 // group 2 is empty
  ASSERT_EQ(fit(cand, {0, 0, -1}, 1, nullptr, 0, 0), 0);            // candidate 1 is excluded
  EXPECT_EQ(w[0], 0.5);
  EXPECT_EQ(w[1], 0.0);
  EXPECT_EQ(w[2], 0.5);
}

TEST(EnsembleSelector, SelectAndMergeRankMeanMethod16AndInterleaveByArchetype) {
  // 1. Test method_kind = 16 (rank_mean) in FLC_EnsembleSelectAndMerge.
  constexpr int64_t kN = 120;
  constexpr int kM = 3;
  std::vector<double> X(static_cast<size_t>(kN) * kM);
  std::vector<double> y(static_cast<size_t>(kN));
  std::vector<double> sw(static_cast<size_t>(kN));
  std::mt19937_64 rng(1136002ULL);
  std::normal_distribution<double> norm_dist(0.0, 1.0);
  for (int64_t i = 0; i < kN; ++i) {
    const double s = norm_dist(rng);
    y[static_cast<size_t>(i)] = (s > 0.0) ? 1.0 : 0.0;
    sw[static_cast<size_t>(i)] = (i % 5 == 0) ? 0.0 : (1.0 + static_cast<double>(i % 4));
    // Deliberately different scales & tie buckets across columns.
    X[static_cast<size_t>(i) * kM + 0] = std::round((s + 0.3 * norm_dist(rng)) * 5.0) / 5.0;
    X[static_cast<size_t>(i) * kM + 1] = 100.0 * s - 50.0 + 10.0 * norm_dist(rng);
    X[static_cast<size_t>(i) * kM + 2] = 0.01 * s + 0.005 * norm_dist(rng);
  }

  // Reference: RankNormalizeCols -> uniform average -> EvalOOFLoss(ROC-AUC).
  std::vector<double> X_rank(static_cast<size_t>(kN) * kM);
  ASSERT_EQ(FLC_RankNormalizeCols(X.data(), kN, kM, 2, X_rank.data()), 0);
  std::vector<double> comb(static_cast<size_t>(kN), 0.0);
  for (int64_t i = 0; i < kN; ++i) {
    for (int j = 0; j < kM; ++j) {
      comb[static_cast<size_t>(i)] += X_rank[static_cast<size_t>(i) * kM + static_cast<size_t>(j)] / kM;
    }
  }
  double ref_loss = 0.0;
  ASSERT_EQ(FLC_EnsembleEvalOOFLoss(comb.data(), y.data(), sw.data(), kN, 1, 1, 0, 2, &ref_loss), 0);

  double w[kM] = {};
  double intercept = 99.0;
  double best_alpha = 99.0;
  double oof_loss = 99.0;
  int pred_space = -1;
  double thr_stats[4] = {1.0, 1.0, 1.0, 1.0};
  BoosterHandle merged = reinterpret_cast<BoosterHandle>(0x1);
  ASSERT_EQ(
      FLC_EnsembleSelectAndMerge(
          X.data(), y.data(), sw.data(), nullptr, kN, kM, /*is_binary=*/1, /*sigmoid=*/2.0,
          /*method_kind=*/16, nullptr, 0, 5, 50, 1, /*threshold_metric=*/0, 1.0,
          nullptr, nullptr, nullptr, 0, 2, w, &intercept, &best_alpha, &oof_loss,
          &pred_space, thr_stats, &merged),
      0);
  for (int j = 0; j < kM; ++j) {
    EXPECT_DOUBLE_EQ(w[j], 1.0 / static_cast<double>(kM));
  }
  EXPECT_DOUBLE_EQ(intercept, 0.0);
  EXPECT_TRUE(std::isnan(best_alpha));
  EXPECT_EQ(pred_space, 2);
  EXPECT_EQ(merged, nullptr);
  EXPECT_NEAR(oof_loss, ref_loss, 1e-14);
  for (int t = 0; t < 4; ++t) {
    EXPECT_TRUE(std::isnan(thr_stats[t]));
  }

  // Exact tie preservation across column permutations:
  // [x, 0, 0, 0, -x] and [0, 0, 0, x, -x] both have exact doubled-rank sum = 20 for every row,
  // so every row ties at 0.5 and ROC-AUC loss must be strictly 0.5 (not flipped by 1-ULP rounding).
  const double X_tie1[25] = {
      0.0, 0.0, 0.0, 0.0,  0.0,
      1.0, 0.0, 0.0, 0.0, -1.0,
      2.0, 0.0, 0.0, 0.0, -2.0,
      3.0, 0.0, 0.0, 0.0, -3.0,
      4.0, 0.0, 0.0, 0.0, -4.0,
  };
  const double X_tie2[25] = {
      0.0, 0.0, 0.0, 0.0,  0.0,
      0.0, 0.0, 0.0, 1.0, -1.0,
      0.0, 0.0, 0.0, 2.0, -2.0,
      0.0, 0.0, 0.0, 3.0, -3.0,
      0.0, 0.0, 0.0, 4.0, -4.0,
  };
  const double y_tie[5] = {0.0, 0.0, 0.0, 1.0, 0.0};
  double w5[5] = {};
  double loss_t1 = -1.0, loss_t2 = -1.0;
  ASSERT_EQ(
      FLC_EnsembleSelectAndMerge(
          X_tie1, y_tie, nullptr, nullptr, 5, 5, 1, 1.0, 16, nullptr, 0, 5, 50, 1, -1, 1.0,
          nullptr, nullptr, nullptr, 0, 1, w5, &intercept, &best_alpha, &loss_t1, &pred_space, nullptr, nullptr),
      0);
  ASSERT_EQ(
      FLC_EnsembleSelectAndMerge(
          X_tie2, y_tie, nullptr, nullptr, 5, 5, 1, 1.0, 16, nullptr, 0, 5, 50, 1, -1, 1.0,
          nullptr, nullptr, nullptr, 0, 1, w5, &intercept, &best_alpha, &loss_t2, &pred_space, nullptr, nullptr),
      0);
  EXPECT_DOUBLE_EQ(loss_t1, 0.5);
  EXPECT_DOUBLE_EQ(loss_t2, 0.5);

  // Large-N (4096) rank_mean exercises both radix sort (>=2048) and parallel row reduction (>=4096).
  constexpr int64_t kNBig = 4096;
  std::vector<double> X_big_rm(static_cast<size_t>(kNBig) * 3);
  std::vector<double> y_big_rm(static_cast<size_t>(kNBig));
  for (int64_t i = 0; i < kNBig; ++i) {
    const double s = static_cast<double>(i % 64) - 32.0;
    y_big_rm[static_cast<size_t>(i)] = (s > 0.0) ? 1.0 : 0.0;
    X_big_rm[static_cast<size_t>(i) * 3 + 0] = s;
    X_big_rm[static_cast<size_t>(i) * 3 + 1] = 0.0;
    X_big_rm[static_cast<size_t>(i) * 3 + 2] = -s;
  }
  double w3_1t[3] = {}, w3_4t[3] = {};
  double loss_1t = -1.0, loss_4t = -1.0;
  ASSERT_EQ(
      FLC_EnsembleSelectAndMerge(
          X_big_rm.data(), y_big_rm.data(), nullptr, nullptr, kNBig, 3, 1, 1.0, 16, nullptr, 0, 5, 50, 1, -1, 1.0,
          nullptr, nullptr, nullptr, 0, 1, w3_1t, &intercept, &best_alpha, &loss_1t, &pred_space, nullptr, nullptr),
      0);
  ASSERT_EQ(
      FLC_EnsembleSelectAndMerge(
          X_big_rm.data(), y_big_rm.data(), nullptr, nullptr, kNBig, 3, 1, 1.0, 16, nullptr, 0, 5, 50, 1, -1, 1.0,
          nullptr, nullptr, nullptr, 0, 4, w3_4t, &intercept, &best_alpha, &loss_4t, &pred_space, nullptr, nullptr),
      0);
  EXPECT_DOUBLE_EQ(loss_1t, 0.5);
  EXPECT_DOUBLE_EQ(loss_4t, 0.5);

  // rank_mean must reject regression (is_binary == 0).
  EXPECT_NE(
      FLC_EnsembleSelectAndMerge(
          X.data(), y.data(), nullptr, nullptr, kN, kM, /*is_binary=*/0, 1.0,
          /*method_kind=*/16, nullptr, 0, 5, 50, 1, -1, 1.0,
          nullptr, nullptr, nullptr, 0, 1, w, &intercept, &best_alpha, &oof_loss,
          &pred_space, nullptr, nullptr),
      0);

  // 2. Test FLC_EnsembleInterleaveByArchetype.
  const int32_t archs[7] = {0, 0, 2, 1, 3, 2, 0};
  const uint8_t deferred[7] = {0, 0, 0, 0, 1, 0, 0};
  int32_t order[7] = {};
  ASSERT_EQ(FLC_EnsembleInterleaveByArchetype(archs, deferred, 7, order), 0);
  // Non-deferred buckets in first-seen order: 0:[0,1,6], 2:[2,5], 1:[3]; deferred: [4]
  // Round-robin: 0, 2, 3, 1, 5, 6, then deferred 4.
  const int32_t expected_order[7] = {0, 2, 3, 1, 5, 6, 4};
  for (int i = 0; i < 7; ++i) {
    EXPECT_EQ(order[i], expected_order[i]);
  }
  // Empty and invalid cases.
  ASSERT_EQ(FLC_EnsembleInterleaveByArchetype(nullptr, nullptr, 0, nullptr), 0);
  EXPECT_NE(FLC_EnsembleInterleaveByArchetype(archs, nullptr, -1, order), 0);
}

TEST(EnsembleSelector, IdenticalFamiliesTieInSpecOrder) {
  // Families: weak, good, identical good. Ties go to the earlier family in spec order.
  const std::vector<double> y = {0.0, 1.0, 0.0, 1.0};
  const std::vector<double> X = {5.0, -2.0, -2.0, 5.0, 2.0, 2.0, 5.0, -1.0, -1.0, 5.0, 1.0, 1.0};
  for (const int task : {1, 0}) {
    double w[3] = {};
    double intercept = 0.0, alpha = 0.0, loss = 0.0;
    int space = -1;
    ASSERT_EQ(FLC_EnsembleSelectAndMergeEx2(
                  X.data(), y.data(), nullptr, nullptr, 4, 3, task, 1.0, /*best=*/0, nullptr, 0, 1, 50, 1, -1, 1.0,
                  nullptr, nullptr, nullptr, 0, 1, /*soft_labels=*/0, /*regression_guard=*/0, /*allow_non_finite=*/0,
                  w, &intercept, &alpha, &loss, &space, nullptr, nullptr),
              0);
    EXPECT_DOUBLE_EQ(w[1], 1.0);
    EXPECT_DOUBLE_EQ(w[2], 0.0);
    ASSERT_EQ(FLC_EnsembleSelectAndMergeEx2(
                  X.data(), y.data(), nullptr, nullptr, 4, 3, task, 1.0, /*top_k=*/3, nullptr, 0, 1, 50, 1, -1, 1.0,
                  nullptr, nullptr, nullptr, 0, 1, /*soft_labels=*/0, /*regression_guard=*/0, /*allow_non_finite=*/0,
                  w, &intercept, &alpha, &loss, &space, nullptr, nullptr),
              0);
    EXPECT_DOUBLE_EQ(w[1], 1.0);
    EXPECT_DOUBLE_EQ(w[2], 0.0);
  }
}

TEST(EnsembleSelector, NonFinitePredictionsAndRegressionGuardSwitch) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  const std::vector<double> y_bin = {0.0, 1.0, 0.0, 1.0};
  const std::vector<double> y_reg = {-1.0, 1.0, -1.0, 1.0};
  const std::vector<double> X_nan = {nan, -1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0, -1.0};
  const std::vector<double> X_inf = {-inf, 1.0, 0.0, inf, -1.0, 0.0, -2.0, 1.0, 0.0, 2.0, -1.0, 0.0};

  double w[3] = {};
  double intercept = 0.0, alpha = 0.0, loss = 0.0;
  int space = -1;

  // With allow_non_finite=0 (legacy FLC_EnsembleSelectAndMerge and FLC_EnsembleSelectAndMergeEx), non-finite fails.
  EXPECT_NE(FLC_EnsembleSelectAndMerge(
                X_nan.data(), y_bin.data(), nullptr, nullptr, 4, 3, 1, 1.0, /*mean=*/1, nullptr, 0, 1, 50, 1, -1, 1.0,
                nullptr, nullptr, nullptr, 0, 1, w, &intercept, &alpha, &loss, &space, nullptr, nullptr),
            0);
  EXPECT_NE(FLC_EnsembleSelectAndMergeEx(
                X_nan.data(), y_bin.data(), nullptr, nullptr, 4, 3, 1, 1.0, /*mean=*/1, nullptr, 0, 1, 50, 1, -1, 1.0,
                nullptr, nullptr, nullptr, 0, 1, /*soft_labels=*/0,
                w, &intercept, &alpha, &loss, &space, nullptr, nullptr),
            0);

  // With allow_non_finite=1, mean / prob_mean / rank_mean return uniform weights even with NaN/inf.
  // When threshold_metric >= 0 and combined OOF probabilities are non-finite, threshold stats are filled with NaN.
  for (const int method : {1, 2, 16}) {
    double thr_stats[4] = {1.0, 1.0, 1.0, 1.0};
    ASSERT_EQ(FLC_EnsembleSelectAndMergeEx2(
                  X_nan.data(), y_bin.data(), nullptr, nullptr, 4, 3, 1, 1.0, method, nullptr, 0, 1, 50, 1, 0, 1.0,
                  nullptr, nullptr, nullptr, 0, 1, 0, 0, /*allow_non_finite=*/1,
                  w, &intercept, &alpha, &loss, &space, thr_stats, nullptr),
              0);
    for (int j = 0; j < 3; ++j) {
      EXPECT_DOUBLE_EQ(w[j], 1.0 / 3.0);
    }
    for (int t = 0; t < 4; ++t) {
      EXPECT_TRUE(std::isnan(thr_stats[t]));
    }
  }
  ASSERT_EQ(FLC_EnsembleSelectAndMergeEx2(
                X_nan.data(), y_reg.data(), nullptr, nullptr, 4, 3, 0, 1.0, /*mean=*/1, nullptr, 0, 1, 50, 1, -1, 1.0,
                nullptr, nullptr, nullptr, 0, 1, 0, 0, /*allow_non_finite=*/1,
                w, &intercept, &alpha, &loss, &space, nullptr, nullptr),
            0);
  for (int j = 0; j < 3; ++j) {
    EXPECT_DOUBLE_EQ(w[j], 1.0 / 3.0);
  }

  // best refuses NaN losses before comparing candidates (strict weak ordering), even when
  // distinct finite losses exist alongside a NaN loss.
  EXPECT_NE(FLC_EnsembleSelectAndMergeEx2(
                X_nan.data(), y_bin.data(), nullptr, nullptr, 4, 3, 1, 1.0, /*best=*/0, nullptr, 0, 1, 50, 1, -1, 1.0,
                nullptr, nullptr, nullptr, 0, 1, 0, 0, /*allow_non_finite=*/1,
                w, &intercept, &alpha, &loss, &space, nullptr, nullptr),
            0);
  const std::vector<double> y_mixed = {0.0, 1.0};
  const std::vector<double> X_mixed = {0.0, nan, 1.0, 1.0, 1.0, 1.0};  // losses: [0, NaN, sqrt(0.5)]
  EXPECT_NE(FLC_EnsembleSelectAndMergeEx2(
                X_mixed.data(), y_mixed.data(), nullptr, nullptr, 2, 3, 0, 1.0, /*best=*/0, nullptr, 0, 1, 50, 1, -1,
                1.0, nullptr, nullptr, nullptr, 0, 1, 0, 0, /*allow_non_finite=*/1,
                w, &intercept, &alpha, &loss, &space, nullptr, nullptr),
            0);
  // top_k skips NaN when selecting fewer than all candidates, and returns uniform weights when taking all.
  ASSERT_EQ(FLC_EnsembleSelectAndMergeEx2(
                X_nan.data(), y_reg.data(), nullptr, nullptr, 4, 3, 0, 1.0, /*top_k=*/3, nullptr, 0, 1, 50, 1, -1, 1.0,
                nullptr, nullptr, nullptr, 0, 1, 0, 0, /*allow_non_finite=*/1,
                w, &intercept, &alpha, &loss, &space, nullptr, nullptr),
            0);
  EXPECT_DOUBLE_EQ(w[0], 0.0);
  EXPECT_TRUE(std::isfinite(loss));
  ASSERT_EQ(FLC_EnsembleSelectAndMergeEx2(
                X_mixed.data(), y_mixed.data(), nullptr, nullptr, 2, 3, 0, 1.0, /*top_k=*/3, nullptr, 0, 3, 50, 1, -1,
                1.0, nullptr, nullptr, nullptr, 0, 1, 0, 0, /*allow_non_finite=*/1,
                w, &intercept, &alpha, &loss, &space, nullptr, nullptr),
            0);
  for (int j = 0; j < 3; ++j) {
    EXPECT_DOUBLE_EQ(w[j], 1.0 / 3.0);
  }
  EXPECT_TRUE(std::isnan(loss));

  // Finite inputs whose squared residuals overflow to +inf must still be rejected by top_k (< n_sel) and best.
  const std::vector<double> X_ovf = {0.0, 1e200, 2e200, 1.0, 1e200, 2e200};
  EXPECT_NE(FLC_EnsembleSelectAndMergeEx2(
                X_ovf.data(), y_mixed.data(), nullptr, nullptr, 2, 3, 0, 1.0, /*top_k=*/3, nullptr, 0, 2, 50, 1, -1,
                1.0, nullptr, nullptr, nullptr, 0, 1, 0, 0, /*allow_non_finite=*/1,
                w, &intercept, &alpha, &loss, &space, nullptr, nullptr),
            0);
  const std::vector<double> X_all_ovf = {1e200, 2e200, 1e200, 2e200};
  double w2[2] = {};
  EXPECT_NE(FLC_EnsembleSelectAndMergeEx2(
                X_all_ovf.data(), y_mixed.data(), nullptr, nullptr, 2, 2, 0, 1.0, /*best=*/0, nullptr, 0, 1, 50, 1, -1,
                1.0, nullptr, nullptr, nullptr, 0, 1, 0, 0, /*allow_non_finite=*/1,
                w2, &intercept, &alpha, &loss, &space, nullptr, nullptr),
            0);

  // Binary nn_ridge maps +/-inf margins to probabilities 0/1 when allow_non_finite=1, but still rejects NaN.
  ASSERT_EQ(FLC_EnsembleSelectAndMergeEx2(
                X_inf.data(), y_bin.data(), nullptr, nullptr, 4, 3, 1, 1.0, /*nn_ridge=*/7, nullptr, 0, 1, 50, 1, -1,
                1.0, nullptr, nullptr, nullptr, 0, 1, 0, 0, /*allow_non_finite=*/1,
                w, &intercept, &alpha, &loss, &space, nullptr, nullptr),
            0);
  EXPECT_TRUE(std::isfinite(loss));
  EXPECT_NE(FLC_EnsembleSelectAndMergeEx2(
                X_nan.data(), y_bin.data(), nullptr, nullptr, 4, 3, 1, 1.0, /*nn_ridge=*/7, nullptr, 0, 1, 50, 1, -1,
                1.0, nullptr, nullptr, nullptr, 0, 1, 0, 0, /*allow_non_finite=*/1,
                w, &intercept, &alpha, &loss, &space, nullptr, nullptr),
            0);

  // Soft labels combined with allow_non_finite=1.
  const std::vector<double> y_soft = {0.2, 0.8, 0.3, 0.7};
  ASSERT_EQ(FLC_EnsembleSelectAndMergeEx2(
                X_inf.data(), y_soft.data(), nullptr, nullptr, 4, 3, 1, 1.0, /*nn_ridge=*/7, nullptr, 0, 1, 50, 1, -1,
                1.0, nullptr, nullptr, nullptr, 0, 1, /*soft_labels=*/1, 0, /*allow_non_finite=*/1,
                w, &intercept, &alpha, &loss, &space, nullptr, nullptr),
            0);
  EXPECT_TRUE(std::isfinite(loss));

  // Regression guard switch: family 0 is exact except row 0 at 100.0 (outside [y_min - 1.5*span, y_max + 1.5*span]).
  const std::vector<double> X_guard = {
      100.0, 0.0,
      1.0,   0.0,
      -1.0,  0.0,
      1.0,   0.0,
  };
  double wg[2] = {};
  ASSERT_EQ(FLC_EnsembleSelectAndMergeEx2(
                X_guard.data(), y_reg.data(), nullptr, nullptr, 4, 2, 0, 1.0, /*top_k=*/3, nullptr, 0, 2, 50, 1, -1,
                1.0, nullptr, nullptr, nullptr, 0, 1, 0, /*regression_guard=*/1, 0,
                wg, &intercept, &alpha, &loss, &space, nullptr, nullptr),
            0);
  EXPECT_DOUBLE_EQ(wg[0], 0.0);
  EXPECT_DOUBLE_EQ(wg[1], 1.0);
  ASSERT_EQ(FLC_EnsembleSelectAndMergeEx2(
                X_guard.data(), y_reg.data(), nullptr, nullptr, 4, 2, 0, 1.0, /*top_k=*/3, nullptr, 0, 2, 50, 1, -1,
                1.0, nullptr, nullptr, nullptr, 0, 1, 0, /*regression_guard=*/0, 0,
                wg, &intercept, &alpha, &loss, &space, nullptr, nullptr),
            0);
  EXPECT_DOUBLE_EQ(wg[0], 0.5);
  EXPECT_DOUBLE_EQ(wg[1], 0.5);

  // Both switches enabled: NaN is NOT treated as safe by the regression guard.
  const std::vector<double> X_out_nan = {4.0, nan, 4.0, 0.0};
  ASSERT_EQ(FLC_EnsembleSelectAndMergeEx2(
                X_out_nan.data(), y_mixed.data(), nullptr, nullptr, 2, 2, 0, 1.0, /*top_k=*/3, nullptr, 0, 1, 50, 1, -1,
                1.0, nullptr, nullptr, nullptr, 0, 1, 0, /*regression_guard=*/1, /*allow_non_finite=*/1,
                wg, &intercept, &alpha, &loss, &space, nullptr, nullptr),
            0);
  EXPECT_DOUBLE_EQ(wg[0], 1.0);
  EXPECT_DOUBLE_EQ(wg[1], 0.0);
  EXPECT_TRUE(std::isfinite(loss));
}

namespace {

void RunMulticlassOVASoftmaxMergeTest(const char* device_type) {
  constexpr int32_t kN = 360;
  constexpr int32_t kP = 5;
  constexpr int32_t kC = 3;
  std::vector<double> x(static_cast<size_t>(kN) * kP);
  std::vector<float> y(kN);
  std::mt19937_64 rng(1462);
  std::normal_distribution<double> normal_dist(0.0, 1.0);
  for (int32_t i = 0; i < kN; ++i) {
    for (int32_t j = 0; j < kP; ++j) {
      x[static_cast<size_t>(i) * kP + j] = normal_dist(rng);
    }
    const double s = x[static_cast<size_t>(i) * kP + 0] * x[static_cast<size_t>(i) * kP + 1] +
                     std::sin(2.0 * x[static_cast<size_t>(i) * kP + 2]);
    y[i] = static_cast<float>(s < -0.4 ? 0 : (s < 0.5 ? 1 : 2));
  }

  const std::string ds_params = std::string("verbosity=-1 num_threads=2 device_type=") + device_type;
  const std::string base = std::string(
      "num_class=3 num_leaves=7 verbosity=-1 num_threads=2 device_type=") + device_type;
  DatasetHandle ds = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, kN, kP, 1, ds_params.c_str(), nullptr, &ds), 0);
  ASSERT_EQ(FLC_DatasetSetField(ds, "label", y.data(), kN, C_API_DTYPE_FLOAT32), 0);

  auto train_one = [&](const std::string& extra, int rounds) -> BoosterHandle {
    BoosterHandle b = nullptr;
    const std::string p = base + " " + extra;
    EXPECT_EQ(FLC_BoosterCreate(ds, p.c_str(), &b), 0) << FLC_GetLastError();
    int fin = 0;
    for (int r = 0; r < rounds; ++r) {
      EXPECT_EQ(FLC_BoosterUpdateOneIter(b, &fin), 0) << FLC_GetLastError();
    }
    return b;
  };

  BoosterHandle ova1 = train_one("objective=multiclassova sigmoid=1.0 seed=1", 6);
  BoosterHandle ova2 = train_one("objective=multiclassova sigmoid=2.0 seed=2", 5);
  BoosterHandle mc_gbdt = train_one("objective=multiclass seed=3", 5);
  BoosterHandle mc_rf = train_one("objective=multiclass boosting=rf bagging_fraction=0.6 bagging_freq=1 seed=4", 5);

  auto pred_mat = [&](BoosterHandle b, int pred_type, int num_iter = -1) -> std::vector<double> {
    std::vector<double> out(static_cast<size_t>(kN) * kC, 0.0);
    int64_t out_len = 0;
    EXPECT_EQ(FLC_BoosterPredictForMat(b, x.data(), C_API_DTYPE_FLOAT64, kN, kP, 1,
                                       pred_type, 0, num_iter, "", &out_len, out.data()),
              0) << FLC_GetLastError();
    EXPECT_EQ(out_len, static_cast<int64_t>(kN) * kC);
    return out;
  };

  auto check_softmax_merge = [&](const std::vector<BoosterHandle>& members,
                                 const std::vector<double>& weights,
                                 const std::vector<double>& intercepts,
                                 const std::vector<int>& niters = {},
                                 int forest_flag = 0) {
    BoosterHandle merged = nullptr;
    ASSERT_EQ(FLC_EnsembleMergeBoostersWithClassInterceptsEx2(
                  members.data(), static_cast<int>(members.size()), weights.data(),
                  niters.empty() ? nullptr : niters.data(), 0,
                  intercepts.data(), static_cast<int>(intercepts.size()), forest_flag,
                  /*multiclass_softmax_output=*/1, &merged),
              0) << FLC_GetLastError();
    // Compute reference raw margins directly from individual member boosters (including 1/n_iters for RF).
    std::vector<double> ref_raw(static_cast<size_t>(kN) * kC, 0.0);
    for (int32_t i = 0; i < kN; ++i) {
      for (int32_t c = 0; c < kC; ++c) {
        ref_raw[static_cast<size_t>(i) * kC + c] = intercepts[static_cast<size_t>(c)];
      }
    }
    for (size_t k = 0; k < members.size(); ++k) {
      if (weights[k] == 0.0) continue;
      const int use_it = (!niters.empty() && niters[k] > 0) ? niters[k] : -1;
      const std::vector<double> mraw = pred_mat(members[k], C_API_PREDICT_RAW_SCORE, use_it);
      int is_rf_shares = 0;
      ASSERT_EQ(FLC_BoosterOutputsClassShares(members[k], &is_rf_shares), 0);
      int total_models = 0;
      ASSERT_EQ(FLC_BoosterNumberOfTotalModel(members[k], &total_models), 0);
      const int eff_iters = (use_it > 0) ? std::min(use_it, total_models / kC) : (total_models / kC);
      const double scale = (is_rf_shares != 0 && eff_iters > 0) ? (weights[k] / static_cast<double>(eff_iters))
                                                                : weights[k];
      for (size_t idx = 0; idx < ref_raw.size(); ++idx) {
        ref_raw[idx] += scale * mraw[idx];
      }
    }
    const std::vector<double> raw = pred_mat(merged, C_API_PREDICT_RAW_SCORE);
    const std::vector<double> prob = pred_mat(merged, C_API_PREDICT_NORMAL);
    for (size_t idx = 0; idx < raw.size(); ++idx) {
      EXPECT_NEAR(raw[idx], ref_raw[idx], 1e-11);
    }
    for (int32_t i = 0; i < kN; ++i) {
      double m = ref_raw[static_cast<size_t>(i) * kC];
      for (int32_t c = 1; c < kC; ++c) m = std::max(m, ref_raw[static_cast<size_t>(i) * kC + c]);
      double esum = 0.0;
      double e[kC];
      for (int32_t c = 0; c < kC; ++c) {
        e[c] = std::exp(ref_raw[static_cast<size_t>(i) * kC + c] - m);
        esum += e[c];
      }
      double psum = 0.0;
      for (int32_t c = 0; c < kC; ++c) {
        EXPECT_NEAR(prob[static_cast<size_t>(i) * kC + c], e[c] / esum, 1e-11);
        psum += prob[static_cast<size_t>(i) * kC + c];
      }
      EXPECT_NEAR(psum, 1.0, 1e-12);
    }

    // Text round-trip preserves softmax objective and [objective: multiclass].
    int64_t slen = 0;
    ASSERT_EQ(FLC_BoosterSaveModelToString(merged, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, 0, &slen, nullptr), 0);
    std::string model_str(static_cast<size_t>(slen), '\0');
    ASSERT_EQ(FLC_BoosterSaveModelToString(merged, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, slen, &slen, &model_str[0]), 0);
    EXPECT_NE(model_str.find("objective=multiclass num_class:3\n"), std::string::npos);
    EXPECT_EQ(model_str.find("objective=multiclassova"), std::string::npos);
    EXPECT_NE(model_str.find("[objective: multiclass]"), std::string::npos);
    EXPECT_EQ(model_str.find("[boosting: rf]"), std::string::npos);

    BoosterHandle loaded = nullptr;
    int num_iters = 0;
    ASSERT_EQ(FLC_BoosterLoadModelFromString(model_str.c_str(), &num_iters, &loaded), 0);
    const std::vector<double> prob_loaded = pred_mat(loaded, C_API_PREDICT_NORMAL);
    for (size_t idx = 0; idx < prob.size(); ++idx) {
      EXPECT_NEAR(prob_loaded[idx], prob[idx], 1e-11);
    }
    ASSERT_EQ(FLC_BoosterFree(loaded), 0);
    ASSERT_EQ(FLC_BoosterFree(merged), 0);
  };

  const std::vector<double> cb = {0.15, -0.1, 0.05};
  check_softmax_merge({ova1, ova2}, {0.6, 0.4}, cb);
  check_softmax_merge({ova1, ova2}, {0.8, -0.2}, cb, {4, 3}, /*forest_flag=*/1);
  check_softmax_merge({ova1, mc_gbdt}, {0.0, 0.7}, cb);
  check_softmax_merge({ova1, mc_gbdt}, {0.5, 0.5}, cb);
  check_softmax_merge({mc_gbdt, ova1}, {0.5, 0.5}, cb);
  check_softmax_merge({ova1, mc_rf}, {0.7, 0.3}, cb);
  check_softmax_merge({mc_rf, ova1}, {0.3, 0.7}, cb);
  check_softmax_merge({ova1}, {0.0}, cb);

  // Without multiclass_softmax_output, merging OVA with itself preserves multiclassova (independent sigmoids).
  BoosterHandle plain_ova = nullptr;
  const double w1 = 1.0;
  ASSERT_EQ(FLC_EnsembleMergeBoostersWithClassInterceptsEx2(
                &ova1, 1, &w1, nullptr, 0, cb.data(), kC, 0, /*multiclass_softmax_output=*/0, &plain_ova),
            0);
  const std::vector<double> raw_plain = pred_mat(plain_ova, C_API_PREDICT_RAW_SCORE);
  const std::vector<double> prob_plain = pred_mat(plain_ova, C_API_PREDICT_NORMAL);
  for (size_t idx = 0; idx < raw_plain.size(); ++idx) {
    EXPECT_NEAR(prob_plain[idx], 1.0 / (1.0 + std::exp(-raw_plain[idx])), 1e-12);
  }
  ASSERT_EQ(FLC_BoosterFree(plain_ova), 0);

  // Reject strided_members=1 with multiclass_softmax_output=1.
  BoosterHandle bad = nullptr;
  EXPECT_NE(FLC_EnsembleMergeBoostersWithClassInterceptsEx2(
                &ova1, 1, &w1, nullptr, 1, nullptr, 0, 0, /*multiclass_softmax_output=*/1, &bad),
            0);
  EXPECT_EQ(bad, nullptr);

  // Reject non-multiclass objective with multiclass_softmax_output=1.
  std::vector<float> y_reg(kN, 1.5f);
  DatasetHandle ds_reg = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, kN, kP, 1, "verbosity=-1", nullptr, &ds_reg), 0);
  ASSERT_EQ(FLC_DatasetSetField(ds_reg, "label", y_reg.data(), kN, C_API_DTYPE_FLOAT32), 0);
  BoosterHandle reg_b = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(ds_reg, "objective=regression verbosity=-1 num_threads=2", &reg_b), 0);
  int fin = 0;
  ASSERT_EQ(FLC_BoosterUpdateOneIter(reg_b, &fin), 0);
  EXPECT_NE(FLC_EnsembleMergeBoostersWithClassInterceptsEx2(
                &reg_b, 1, &w1, nullptr, 0, nullptr, 0, 0, /*multiclass_softmax_output=*/1, &bad),
            0);
  EXPECT_EQ(bad, nullptr);

  ASSERT_EQ(FLC_BoosterFree(reg_b), 0);
  ASSERT_EQ(FLC_DatasetFree(ds_reg), 0);
  ASSERT_EQ(FLC_BoosterFree(mc_rf), 0);
  ASSERT_EQ(FLC_BoosterFree(mc_gbdt), 0);
  ASSERT_EQ(FLC_BoosterFree(ova2), 0);
  ASSERT_EQ(FLC_BoosterFree(ova1), 0);
  ASSERT_EQ(FLC_DatasetFree(ds), 0);
}

}  // namespace

TEST(EnsembleMergeMulticlassSoftmax, AllOVAAndMixedCPU) {
  RunMulticlassOVASoftmaxMergeTest("cpu");
}

#ifdef USE_CUDA
TEST(EnsembleMergeMulticlassSoftmax, AllOVAAndMixedCUDA) {
  RunMulticlassOVASoftmaxMergeTest("cuda");
}
#endif  // USE_CUDA
