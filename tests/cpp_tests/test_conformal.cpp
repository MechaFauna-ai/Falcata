/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <gtest/gtest.h>
#include <Falcata/conformal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace Falcata {
namespace {

// Naive O(n log n) reference for weighted quantile of (values, weights) with test_weight at +inf.
double NaiveWeightedQuantile(const std::vector<double>& vals,
                             const std::vector<double>& weights,
                             double test_weight,
                             double alpha) {
  double max_w = 0.0;
  for (double w : weights) {
    if (w > max_w) max_w = w;
  }
  const double inv_s = 1.0 / max_w;
  std::vector<std::pair<double, double>> pairs;
  pairs.reserve(vals.size());
  long double sum_w = 0.0L;
  for (size_t i = 0; i < vals.size(); ++i) {
    if (weights[i] > 0.0) {
      const double ws = (weights[i] == max_w) ? 1.0 : (weights[i] * inv_s);
      if (ws > 0.0) {
        pairs.emplace_back(vals[i], ws);
        sum_w += static_cast<long double>(ws);
      }
    }
  }
  const double s_max = std::max(max_w, test_weight);
  const long double cal_c = sum_w * (static_cast<long double>(max_w) / static_cast<long double>(s_max));
  const long double tw_c = static_cast<long double>(test_weight) / static_cast<long double>(s_max);
  const long double ld_a = static_cast<long double>(alpha);
  if ((1.0L - ld_a) * tw_c > ld_a * cal_c) {
    return std::numeric_limits<double>::infinity();
  }
  const long double target = (1.0L - ld_a) * (sum_w + static_cast<long double>(test_weight) / static_cast<long double>(max_w));
  if (target > sum_w) {
    return std::numeric_limits<double>::infinity();
  }
  std::sort(pairs.begin(), pairs.end(),
            [](const std::pair<double, double>& a, const std::pair<double, double>& b) {
              return a.first < b.first;
            });
  long double cum = 0.0L;
  for (const auto& p : pairs) {
    cum += static_cast<long double>(p.second);
    if (cum >= target) {
      return p.first;
    }
  }
  return pairs.back().first;
}

TEST(ConformalTest, QuantileFiniteSampleExtremeWeightsAndScaleInvariance) {
  // Exact unweighted conformal rank: n=9 -> n+1=10 (including alpha=0.7 exact decimal snap -> rank 3!)
  std::vector<double> scores = {9.0, 1.0, 5.0, 3.0, 7.0, 2.0, 8.0, 4.0, 6.0};
  std::vector<double> alphas = {0.05, 0.1, 0.3, 0.5, 0.7, 0.8};
  std::vector<double> q(alphas.size());
  ComputeConformalQuantiles(scores.data(), 9, nullptr, 1.0, alphas.data(),
                            static_cast<int32_t>(alphas.size()), q.data());
  EXPECT_TRUE(std::isinf(q[0]) && q[0] > 0.0);  // ceil(9.5)=10 > 9 -> +inf
  EXPECT_EQ(q[1], 9.0);
  EXPECT_EQ(q[2], 7.0);
  EXPECT_EQ(q[3], 5.0);
  EXPECT_EQ(q[4], 3.0);
  EXPECT_EQ(q[5], 2.0);

  // Single-alpha O(n) path matches multi-alpha sorted path
  double q_single = 0.0;
  double a_single = 0.7;
  ComputeConformalQuantiles(scores.data(), 9, nullptr, 1.0, &a_single, 1, &q_single);
  EXPECT_EQ(q_single, 3.0);

  // Regression C1: huge finite test_weight returns +inf cleanly (no int64 UB!)
  std::vector<double> two = {2.0, 3.0};
  double a01 = 0.1;
  double q_huge_tw = 0.0;
  ComputeConformalQuantiles(two.data(), 2, nullptr, 1e20, &a01, 1, &q_huge_tw);
  EXPECT_TRUE(std::isinf(q_huge_tw) && q_huge_tw > 0.0);

  // Regression H4: total-mass overflow (5e307 + 5e307 + 1e308) handled overflow-free -> 2.0
  std::vector<double> s2 = {1.0, 2.0};
  std::vector<double> w_big = {5e307, 5e307};
  double a05 = 0.5;
  double q_ovf = 0.0;
  ComputeConformalQuantiles(s2.data(), 2, w_big.data(), 1e308, &a05, 1, &q_ovf);
  EXPECT_EQ(q_ovf, 2.0);

  // Regression H3: uniform-weight scale invariance (13 scores with weight=0.1, test_weight=0.1, alpha=0.5 -> rank 7)
  std::vector<double> s13(13);
  std::iota(s13.begin(), s13.end(), 1.0);
  std::vector<double> w13(13, 0.1);
  double q13 = 0.0;
  ComputeConformalQuantiles(s13.data(), 13, w13.data(), 0.1, &a05, 1, &q13);
  EXPECT_EQ(q13, 7.0);

  // Exact finite-sample infinity boundary: n=1, alpha=nextafter(0.5, 0.0) -> +inf
  double one = 42.0;
  double a_below_half = std::nextafter(0.5, 0.0);
  double q_edge = 0.0;
  ComputeConformalQuantiles(&one, 1, nullptr, 1.0, &a_below_half, 1, &q_edge);
  EXPECT_TRUE(std::isinf(q_edge) && q_edge > 0.0);
}

TEST(ConformalTest, CVPlusKSortedAndDirectMatchNaiveAcrossAllCombinations) {
  std::mt19937_64 rng(20260501ULL);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::normal_distribution<double> norm(0.0, 2.0);

  // Independent coverage of ALL combinations: modes 0..3 x weighted {false, true} x K in {1, 3, 5, 32, 255, 256, 257, 300}
  const std::vector<int32_t> k_choices = {1, 3, 5, 32, 255, 256, 257, 300};
  int trial = 0;
  for (int32_t mode = 0; mode < 4; ++mode) {
    for (int weighted_int = 0; weighted_int < 2; ++weighted_int) {
      const bool use_weights = (weighted_int == 1);
      for (int32_t K : k_choices) {
        ++trial;
        const int64_t n = (K >= 255) ? K : (K * (10 + (trial % 17)));
        const int64_t n_test = (K >= 255) ? 3 : 8;
        const double alpha = (trial % 11 == 0) ? 0.001 : (0.05 + 0.25 * u01(rng));
        const double eps = 1e-4;
        const bool heavy_ties = (trial % 3 == 0);
        const double test_weight = use_weights ? (0.5 + 1.5 * u01(rng)) : 1.0;

        std::vector<double> y_cal(static_cast<size_t>(n));
        std::vector<double> oof_a(static_cast<size_t>(n));
        std::vector<double> oof_b(static_cast<size_t>(n));
        std::vector<int32_t> fold_ids(static_cast<size_t>(n));
        std::vector<double> weights(static_cast<size_t>(n), 1.0);

        for (int64_t i = 0; i < n; ++i) {
          // Include occasional empty folds when K=5 and trial%5==0
          fold_ids[static_cast<size_t>(i)] =
              (K == 5 && trial % 5 == 0) ? static_cast<int32_t>(i % 4) : static_cast<int32_t>(i % K);
          if (heavy_ties) {
            y_cal[static_cast<size_t>(i)] = static_cast<double>((i * 7) % 5);
            oof_a[static_cast<size_t>(i)] = static_cast<double>((i * 3) % 4);
            oof_b[static_cast<size_t>(i)] = (mode == kConformalRegNormalized)
                                                ? (0.5 + static_cast<double>(i % 3))
                                                : (oof_a[static_cast<size_t>(i)] + 1.0 + static_cast<double>(i % 2));
          } else {
            y_cal[static_cast<size_t>(i)] = norm(rng);
            oof_a[static_cast<size_t>(i)] = norm(rng);
            oof_b[static_cast<size_t>(i)] = (mode == kConformalRegNormalized)
                                                ? (std::fabs(norm(rng)) + 0.05)
                                                : (oof_a[static_cast<size_t>(i)] + std::fabs(norm(rng)) + 0.05);
          }
          if (use_weights) {
            weights[static_cast<size_t>(i)] = (i % 13 == 0) ? 0.0 : std::pow(0.97, static_cast<double>(n - 1 - i));
          }
        }
        weights[0] = 1.0;

        std::vector<int64_t> fold_offsets(static_cast<size_t>(K + 1));
        std::vector<double> sorted_scores(static_cast<size_t>(n));
        std::vector<double> sorted_weights(static_cast<size_t>(n));
        std::vector<double> prefix_weights(static_cast<size_t>(n + K));
        double total_cal_w = 0.0;
        double weight_scale = 1.0;
        PrepareConformalCVPlus(mode, y_cal.data(), oof_a.data(),
                               (mode == kConformalRegSplit) ? nullptr : oof_b.data(),
                               fold_ids.data(), n, K, eps,
                               use_weights ? weights.data() : nullptr,
                               fold_offsets.data(), sorted_scores.data(), sorted_weights.data(),
                               prefix_weights.data(), &total_cal_w, &weight_scale);
        const int64_t num_scores = fold_offsets[static_cast<size_t>(K)];

        std::vector<double> fold_a(static_cast<size_t>(n_test * K));
        std::vector<double> fold_b(static_cast<size_t>(n_test * K));
        for (int64_t t = 0; t < n_test * K; ++t) {
          fold_a[static_cast<size_t>(t)] = heavy_ties ? static_cast<double>(t % 4) : norm(rng);
          fold_b[static_cast<size_t>(t)] = (mode == kConformalRegNormalized)
                                               ? (std::fabs(norm(rng)) + 0.05)
                                               : (fold_a[static_cast<size_t>(t)] + std::fabs(norm(rng)) + 0.05);
        }

        std::vector<double> out_lo(static_cast<size_t>(n_test));
        std::vector<double> out_hi(static_cast<size_t>(n_test));
        PredictConformalCVPlus(mode, fold_offsets.data(), sorted_scores.data(), sorted_weights.data(),
                               prefix_weights.data(), num_scores, total_cal_w, weight_scale, K,
                               test_weight, alpha, eps, fold_a.data(),
                               (mode == kConformalRegSplit) ? nullptr : fold_b.data(),
                               n_test, 4, out_lo.data(), out_hi.data());

        // Naive reference
        std::vector<double> raw_r(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
          if (mode == kConformalRegSplit) {
            raw_r[static_cast<size_t>(i)] = std::fabs(y_cal[static_cast<size_t>(i)] - oof_a[static_cast<size_t>(i)]);
          } else if (mode == kConformalRegNormalized) {
            raw_r[static_cast<size_t>(i)] = std::fabs(y_cal[static_cast<size_t>(i)] - oof_a[static_cast<size_t>(i)]) /
                                            std::max(oof_b[static_cast<size_t>(i)], eps);
          } else if (mode == kConformalRegCQR) {
            raw_r[static_cast<size_t>(i)] = std::max(oof_a[static_cast<size_t>(i)] - y_cal[static_cast<size_t>(i)],
                                                     y_cal[static_cast<size_t>(i)] - oof_b[static_cast<size_t>(i)]);
          } else {
            raw_r[static_cast<size_t>(i)] = std::max(oof_a[static_cast<size_t>(i)] - y_cal[static_cast<size_t>(i)],
                                                     y_cal[static_cast<size_t>(i)] - oof_b[static_cast<size_t>(i)]) /
                                            std::max(oof_b[static_cast<size_t>(i)] - oof_a[static_cast<size_t>(i)], eps);
          }
        }

        std::vector<double> hi_vals(static_cast<size_t>(n));
        std::vector<double> neg_lo_vals(static_cast<size_t>(n));
        for (int64_t t = 0; t < n_test; ++t) {
          for (int64_t i = 0; i < n; ++i) {
            const int32_t k = fold_ids[static_cast<size_t>(i)];
            const double a = fold_a[static_cast<size_t>(t * K + k)];
            const double b = fold_b[static_cast<size_t>(t * K + k)];
            const double r = raw_r[static_cast<size_t>(i)];
            if (mode == kConformalRegSplit) {
              hi_vals[static_cast<size_t>(i)] = a + r;
              neg_lo_vals[static_cast<size_t>(i)] = -a + r;
            } else if (mode == kConformalRegNormalized) {
              const double sc = std::max(b, eps);
              hi_vals[static_cast<size_t>(i)] = a + sc * r;
              neg_lo_vals[static_cast<size_t>(i)] = -a + sc * r;
            } else if (mode == kConformalRegCQR) {
              hi_vals[static_cast<size_t>(i)] = b + r;
              neg_lo_vals[static_cast<size_t>(i)] = -a + r;
            } else {
              const double sc = std::max(b - a, eps);
              hi_vals[static_cast<size_t>(i)] = b + sc * r;
              neg_lo_vals[static_cast<size_t>(i)] = -a + sc * r;
            }
          }
          double ref_hi = NaiveWeightedQuantile(hi_vals, weights, test_weight, alpha);
          double ref_lo = -NaiveWeightedQuantile(neg_lo_vals, weights, test_weight, alpha);
          if (ref_lo > ref_hi && (mode == kConformalRegCQR || mode == kConformalRegCQRNormalized)) {
            const double mid = 0.5 * ref_lo + 0.5 * ref_hi;
            ref_lo = mid;
            ref_hi = mid;
          }
          if (std::isinf(ref_hi)) {
            EXPECT_TRUE(std::isinf(out_hi[static_cast<size_t>(t)]) && out_hi[static_cast<size_t>(t)] > 0.0)
                << "mode=" << mode << " K=" << K << " w=" << use_weights;
          } else {
            EXPECT_EQ(out_hi[static_cast<size_t>(t)], ref_hi)
                << "mode=" << mode << " K=" << K << " w=" << use_weights;
          }
          if (std::isinf(ref_lo)) {
            EXPECT_TRUE(std::isinf(out_lo[static_cast<size_t>(t)]) && out_lo[static_cast<size_t>(t)] < 0.0)
                << "mode=" << mode << " K=" << K << " w=" << use_weights;
          } else {
            EXPECT_EQ(out_lo[static_cast<size_t>(t)], ref_lo)
                << "mode=" << mode << " K=" << K << " w=" << use_weights;
          }
        }
      }
    }
  }

  // Regression H3: uniform weights 0.1 across 4 folds at alpha=0.25 matches standalone quantile 6.0
  std::vector<double> sc7 = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0};
  std::vector<double> z7(7, 0.0);
  std::vector<int32_t> f7 = {0, 1, 2, 3, 0, 1, 2};
  std::vector<double> w7(7, 0.1);
  std::vector<int64_t> offsets(5);
  std::vector<double> ss(7), sw(7), pw(11);
  double tcw = 0.0, ws = 1.0;
  PrepareConformalCVPlus(kConformalRegSplit, sc7.data(), z7.data(), nullptr, f7.data(), 7, 4, 1e-6,
                         w7.data(), offsets.data(), ss.data(), sw.data(), pw.data(), &tcw, &ws);
  std::vector<double> z4(4, 0.0);
  double lo1 = 0.0, hi1 = 0.0;
  PredictConformalCVPlus(kConformalRegSplit, offsets.data(), ss.data(), sw.data(), pw.data(), 7, tcw, ws,
                         4, 0.1, 0.25, 1e-6, z4.data(), nullptr, 1, 1, &lo1, &hi1);
  EXPECT_EQ(lo1, -6.0);
  EXPECT_EQ(hi1, 6.0);
}

TEST(ConformalTest, ClassificationExactInversionAndCoverage) {
  // Regression H1: deterministic APS & RAPS must satisfy exact membership y in C(x) <=> score(x, y) <= q_hat
  {
    std::vector<double> p1 = {0.6, 0.4};
    std::vector<uint8_t> s1(2);
    PredictConformalClassification(kConformalClsAPS, p1.data(), 1, 2, 0.7, 0.0, 1, 0, 1, 0ULL, 0ULL, 1, s1.data());
    EXPECT_EQ(s1[0], 1u);
    EXPECT_EQ(s1[1], 0u);  // score(class 1) = 1.0 > 0.7

    std::vector<double> p2 = {1.0, 0.0};
    std::vector<uint8_t> s2(2);
    PredictConformalClassification(kConformalClsAPS, p2.data(), 1, 2, 1.0, 0.0, 1, 0, 1, 0ULL, 0ULL, 1, s2.data());
    EXPECT_EQ(s2[0], 1u);
    EXPECT_EQ(s2[1], 1u);  // score(class 1) = 1.0 <= 1.0 (zero-probability tie preserved!)
  }

  std::mt19937_64 rng(9999ULL);
  std::gamma_distribution<double> gamma_dist(1.5, 1.0);
  const int64_t n_cal = 2000;
  const int64_t n_test = 2000;
  const int32_t C = 5;
  const double alpha = 0.1;

  auto sample_data = [&](int64_t n, std::vector<double>* probs, std::vector<int32_t>* labels) {
    probs->resize(static_cast<size_t>(n * C));
    labels->resize(static_cast<size_t>(n));
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    for (int64_t i = 0; i < n; ++i) {
      double s = 0.0;
      for (int32_t c = 0; c < C; ++c) {
        const double v = gamma_dist(rng);
        (*probs)[static_cast<size_t>(i * C + c)] = v;
        s += v;
      }
      for (int32_t c = 0; c < C; ++c) {
        (*probs)[static_cast<size_t>(i * C + c)] /= s;
      }
      double u = u01(rng);
      int32_t y = C - 1;
      double acc = 0.0;
      for (int32_t c = 0; c < C; ++c) {
        acc += (*probs)[static_cast<size_t>(i * C + c)];
        if (u <= acc) {
          y = c;
          break;
        }
      }
      (*labels)[static_cast<size_t>(i)] = y;
    }
  };

  std::vector<double> p_cal, p_test;
  std::vector<int32_t> y_cal, y_test;
  sample_data(n_cal, &p_cal, &y_cal);
  sample_data(n_test, &p_test, &y_test);

  for (int32_t mode : {kConformalClsLAC, kConformalClsAPS, kConformalClsRAPS}) {
    for (int32_t randomized : {0, 1}) {
      if (mode == kConformalClsLAC && randomized == 1) continue;
      double q_hat = 0.0;
      CalibrateConformalClassification(mode, p_cal.data(), y_cal.data(), n_cal, C, 0.05, 1,
                                       randomized, 12345ULL, nullptr, 1.0, &alpha, 1, 4, nullptr, &q_hat);
      std::vector<uint8_t> sets_t1(static_cast<size_t>(n_test * C));
      std::vector<uint8_t> sets_t4(static_cast<size_t>(n_test * C));
      PredictConformalClassification(mode, p_test.data(), n_test, C, q_hat, 0.05, 1,
                                     randomized, 1, 67890ULL, 0ULL, 1, sets_t1.data());
      PredictConformalClassification(mode, p_test.data(), n_test, C, q_hat, 0.05, 1,
                                     randomized, 1, 67890ULL, 0ULL, 4, sets_t4.data());
      EXPECT_EQ(sets_t1, sets_t4);

      // Verify exact calibration-prediction equivalence on every test row & every candidate class
      for (int32_t c = 0; c < C; ++c) {
        std::vector<int32_t> y_cand(static_cast<size_t>(n_test), c);
        std::vector<double> cand_scores(static_cast<size_t>(n_test));
        CalibrateConformalClassification(mode, p_test.data(), y_cand.data(), n_test, C, 0.05, 1,
                                         randomized, 67890ULL, nullptr, 1.0, nullptr, 0, 2,
                                         cand_scores.data(), nullptr);
        for (int64_t i = 0; i < n_test; ++i) {
          const uint8_t expected = (cand_scores[static_cast<size_t>(i)] <= q_hat) ? 1u : 0u;
          EXPECT_EQ(sets_t4[static_cast<size_t>(i * C + c)], expected)
              << "mode=" << mode << " rand=" << randomized << " row=" << i << " class=" << c;
        }
      }

      double cov = 0.0, mean_sz = 0.0, single = 0.0, empty = 0.0;
      ComputeConformalClassificationMetrics(y_test.data(), sets_t4.data(), n_test, C,
                                            &cov, &mean_sz, &single, &empty);
      EXPECT_GE(cov, 0.87) << "mode=" << mode << " randomized=" << randomized;
      if (randomized == 1) {
        EXPECT_LE(cov, 0.93) << "mode=" << mode;
      }
      EXPECT_GT(mean_sz, 0.5);
    }
  }
}

}  // namespace
}  // namespace Falcata
