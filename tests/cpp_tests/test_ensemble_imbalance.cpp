/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <Falcata/utils/row_mult.hpp>

namespace {

std::vector<float> RareLabels(int64_t n, int64_t every) {
  std::vector<float> y(static_cast<size_t>(n), 0.0f);
  for (int64_t i = 0; i < n; i += every) {
    y[static_cast<size_t>(i)] = 1.0f;
  }
  return y;
}

std::string Families(const char* preset) {
  int64_t len = 0;
  EXPECT_EQ(FLC_EnsembleImbalancedFamilies(preset, 0, &len, nullptr), 0);
  std::string out(static_cast<size_t>(len), '\0');
  EXPECT_EQ(FLC_EnsembleImbalancedFamilies(preset, len, &len, out.data()), 0);
  out.resize(static_cast<size_t>(len - 1));
  return out;
}

size_t Count(const std::string& s, const std::string& needle) {
  size_t n = 0;
  for (size_t p = s.find(needle); p != std::string::npos; p = s.find(needle, p + 1)) {
    ++n;
  }
  return n;
}

TEST(EnsembleImbalance, ProfileUnweightedWeightedAndFlipped) {
  const std::vector<float> y = RareLabels(1000, 25);  // 40 positives = 4%
  double rate = 0.0, ratio = 0.0;
  int label = -1, apply = -1;
  ASSERT_EQ(FLC_EnsembleImbalanceProfile(y.data(), nullptr, 1000, 0.15, &rate, &label, &ratio, &apply), 0);
  EXPECT_DOUBLE_EQ(rate, 0.04);
  EXPECT_EQ(label, 1);
  EXPECT_DOUBLE_EQ(ratio, 0.2);  // min(0.5, max(0.05, 5 * 0.04))
  EXPECT_EQ(apply, 1);

  std::vector<float> flipped(y.size());
  for (size_t i = 0; i < y.size(); ++i) flipped[i] = 1.0f - y[i];
  ASSERT_EQ(FLC_EnsembleImbalanceProfile(flipped.data(), nullptr, 1000, 0.03, &rate, &label, &ratio, &apply), 0);
  EXPECT_DOUBLE_EQ(rate, 0.04);
  EXPECT_EQ(label, 0);
  EXPECT_EQ(apply, 0);  // 4% is not below a 3% threshold

  std::vector<float> w(y.size(), 1.0f);
  for (size_t i = 0; i < y.size(); ++i) {
    if (y[i] > 0.5f) w[i] = 6.0f;
  }
  ASSERT_EQ(FLC_EnsembleImbalanceProfile(y.data(), w.data(), 1000, 0.5, &rate, nullptr, nullptr, nullptr), 0);
  EXPECT_NEAR(rate, 240.0 / 1200.0, 1e-12);

  EXPECT_NE(FLC_EnsembleImbalanceProfile(y.data(), nullptr, 1000, 0.9, &rate, &label, &ratio, &apply), 0);
}

TEST(EnsembleImbalance, FamilyCatalogPresets) {
  EXPECT_EQ(Count(Families("fast"), "\"name\""), 4u);
  EXPECT_EQ(Count(Families("standard"), "\"name\""), 8u);
  const std::string automl = Families("automl");
  EXPECT_EQ(Count(automl, "\"name\""), 11u);
  EXPECT_NE(automl.find("\"gbdt_tomek_focal\""), std::string::npos);
  EXPECT_NE(automl.find("\"rf_ros\""), std::string::npos);
  int64_t len = 0;
  EXPECT_NE(FLC_EnsembleImbalancedFamilies("huge", 0, &len, nullptr), 0);
  EXPECT_NE(FLC_EnsembleImbalancedFamilies("fast", 0, nullptr, nullptr), 0);

  // Unified C++ catalog (standard + optional oblique + optional imbalanced).
  EXPECT_EQ(FLC_EnsembleDiverseFamilies("binary", "fast", 0, 1, 1, 0, &len, nullptr), 0);
  std::string unified(static_cast<size_t>(len), '\0');
  ASSERT_EQ(FLC_EnsembleDiverseFamilies("binary", "fast", 0, 1, 1, len, &len, unified.data()), 0);
  EXPECT_EQ(Count(unified, "\"name\""), 12u);  // 7 standard + 1 oblique + 4 imbalanced
  EXPECT_NE(unified.find("\"row_policy\":6"), std::string::npos);  // dynamic per-tree RUS for rf_rus
}

TEST(EnsembleImbalance, BuildRowMultNonPositiveRatioIsAuto) {
  constexpr int32_t kN = 2000;
  const std::vector<float> y = RareLabels(kN, 25);
  for (const int32_t policy : {4, 5}) {
    std::vector<uint8_t> autod(kN), explicit_auto(kN);
    ASSERT_EQ(FLC_BuildRowMult(policy, kN, y.data(), nullptr, 0, -1.0, 0, 11u, 3u, 1, autod.data()), 0);
    ASSERT_EQ(FLC_BuildRowMult(policy, kN, y.data(), nullptr, 0, 0.2, 0, 11u, 3u, 1, explicit_auto.data()), 0);
    EXPECT_EQ(autod, explicit_auto) << "policy " << policy;
    EXPECT_NE(FLC_BuildRowMult(policy, kN, y.data(), nullptr, 0, -std::numeric_limits<double>::infinity(), 0, 11u, 3u,
                               1, autod.data()),
              0);
    EXPECT_NE(FLC_BuildRowMult(policy, kN, y.data(), nullptr, 0, std::numeric_limits<double>::quiet_NaN(), 0, 11u, 3u,
                               1, autod.data()),
              0);
  }
}

TEST(EnsembleImbalance, CVCleanTomekRecordsCrossFoldExemption) {
  // 4 points on a 1D line: (0.0, y=1, fold=0) and (0.05, y=0, fold=1) form a cross-fold Tomek link;
  // (10.0, y=0, fold=0) and (20.0, y=0, fold=1) are far away majority points.
  const std::vector<float> X = {0.0f, 0.05f, 10.0f, 20.0f};
  const std::vector<float> y = {1.0f, 0.0f, 0.0f, 0.0f};
  const std::vector<uint8_t> fids = {0u, 1u, 0u, 1u};
  std::vector<uint8_t> keep(4, 1u), exempt(4, 255u);
  int32_t num_links = 0;
  ASSERT_EQ(FLC_FindTomekLinksCV(X.data(), y.data(), fids.data(), 4, 1, 0, 0, 1, keep.data(), exempt.data(),
                                 &num_links, nullptr),
            0);
  EXPECT_EQ(num_links, 1);
  EXPECT_EQ(keep[0], 1u);
  EXPECT_EQ(keep[1], 0u);
  EXPECT_EQ(exempt[1], 0u);  // partner is row 0 in fold 0 -> exempt row 1 when fold 0 is held out
  EXPECT_EQ(exempt[0], 255u);

  // Verify ApplyFoldAndBaseRowMultCPU applies the exemption even when fold_ids is nullptr
  // (the kFoldMask / kBalancedRUSDynamic path where fold mask is already baked into row_mult).
  std::vector<uint8_t> rm_fold0 = {0u, 1u, 0u, 1u};
  Falcata::ApplyFoldAndBaseRowMultCPU(rm_fold0.data(), nullptr, 0, keep.data(), exempt.data(), 4);
  EXPECT_EQ(rm_fold0[0], 0u);  // held-out fold 0
  EXPECT_EQ(rm_fold0[1], 1u);  // exempted because Tomek partner is in held-out fold 0!
  EXPECT_EQ(rm_fold0[2], 0u);  // held-out fold 0
  EXPECT_EQ(rm_fold0[3], 1u);

  // Verify fold_id == 255 does NOT collide with the 255 "no exemption" sentinel.
  const std::vector<uint8_t> keep_drop = {0u, 1u};
  const std::vector<uint8_t> exempt_none = {255u, 255u};
  std::vector<uint8_t> rm_f255 = {1u, 1u};
  Falcata::ApplyFoldAndBaseRowMultCPU(rm_f255.data(), nullptr, 255, keep_drop.data(), exempt_none.data(), 2);
  EXPECT_EQ(rm_f255[0], 0u);
  EXPECT_EQ(rm_f255[1], 1u);
}

TEST(EnsembleImbalance, ThresholdOptimizerWeightedTiesAndInputValidation) {
  // All-tied weighted scores: fn/tn floating-point drift at the final tie group must clamp to 0 (MCC == 0.0).
  const std::vector<double> scores = {0.5, 0.5, 0.5, 0.5};
  const std::vector<double> y = {1.0, 0.0, 1.0, 0.0};
  const std::vector<double> w = {0.1, 0.2, 0.3, 0.7};
  double thr = 0.0, score = -1.0, prec = 0.0, rec = 0.0;
  ASSERT_EQ(FLC_OptimizeBinaryThreshold(scores.data(), y.data(), w.data(), 4, 3, 1.0, &thr, &score, &prec, &rec), 0);
  EXPECT_EQ(score, 0.0);

  // Reject NaN scores and negative weights cleanly (no std::sort UB).
  const std::vector<double> nan_scores = {0.5, std::numeric_limits<double>::quiet_NaN(), 0.2, 0.1};
  EXPECT_NE(FLC_OptimizeBinaryThreshold(nan_scores.data(), y.data(), nullptr, 4, 0, 1.0, &thr, nullptr, nullptr,
                                        nullptr),
            0);
  const std::vector<double> neg_w = {1.0, -0.5, 1.0, 1.0};
  EXPECT_NE(FLC_OptimizeBinaryThreshold(scores.data(), y.data(), neg_w.data(), 4, 0, 1.0, &thr, nullptr, nullptr,
                                        nullptr),
            0);
}

TEST(EnsembleImbalance, NativeCVSelectorPRAUCAndThresholdOptimizer) {
  constexpr int64_t kN = 400;
  std::vector<double> X(static_cast<size_t>(kN) * 2);
  std::vector<double> y(static_cast<size_t>(kN));
  std::vector<uint8_t> fids(static_cast<size_t>(kN));
  for (int64_t i = 0; i < kN; ++i) {
    const bool pos = (i % 20 == 0);
    y[static_cast<size_t>(i)] = pos ? 1.0 : 0.0;
    X[static_cast<size_t>(i) * 2 + 0] = pos ? 2.5 : -2.5;
    X[static_cast<size_t>(i) * 2 + 1] = pos ? -0.5 : 0.5;
    fids[static_cast<size_t>(i)] = static_cast<uint8_t>(i % 4);
  }
  const std::vector<double> alphas = {1e-4, 1e-2, 1.0};
  std::vector<double> w(2, 0.0);
  double b = 0.0, best_a = 0.0, cv_loss = 0.0;
  ASSERT_EQ(FLC_SelectEnsembleWeightsCV(X.data(), y.data(), nullptr, fids.data(), kN, 2, 2, 2, alphas.data(),
                                        static_cast<int>(alphas.size()), 1, 200, 1e-8, 2, w.data(), &b, &best_a,
                                        &cv_loss),
            0);
  EXPECT_GT(w[0], 0.5);
  EXPECT_LT(w[1], 0.1);

  std::vector<double> w_pr(2, 0.0);
  double pr_loss = 1.0;
  ASSERT_EQ(FLC_FitCaruanaGreedy(X.data(), y.data(), nullptr, kN, 2, 3, 20, 0, 2, w_pr.data(), &pr_loss), 0);
  EXPECT_NEAR(w_pr[0], 1.0, 1e-9);
  EXPECT_NEAR(pr_loss, 0.0, 1e-9);

  std::vector<double> probs(static_cast<size_t>(kN));
  for (int64_t i = 0; i < kN; ++i) {
    probs[static_cast<size_t>(i)] = (i % 20 == 0) ? 0.35 : 0.05;
  }
  double thr = 0.5, score = 0.0, prec = 0.0, rec = 0.0;
  for (const int mk : {0, 1, 2, 3}) {
    ASSERT_EQ(FLC_OptimizeBinaryThreshold(probs.data(), y.data(), nullptr, kN, mk, 2.0, &thr, &score, &prec, &rec), 0);
    EXPECT_GT(thr, 0.05);
    EXPECT_LT(thr, 0.35);
    EXPECT_NEAR(score, 1.0, 1e-9);
    EXPECT_NEAR(prec, 1.0, 1e-9);
    EXPECT_NEAR(rec, 1.0, 1e-9);
  }
}

}  // namespace
