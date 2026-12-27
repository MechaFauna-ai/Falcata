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
