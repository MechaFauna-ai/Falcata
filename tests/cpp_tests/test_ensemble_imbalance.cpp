/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <cmath>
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
  EXPECT_EQ(Count(Families("fast"), "\"name\""), 7u);
  const std::string std_imb = Families("standard");
  EXPECT_EQ(Count(std_imb, "\"name\""), 15u);
  EXPECT_NE(std_imb.find("\"et_gbdt_asl_neg2\""), std::string::npos);
  EXPECT_NE(std_imb.find("\"oblivious_d5_asl_neg2\""), std::string::npos);
  const std::string automl = Families("automl");
  EXPECT_EQ(Count(automl, "\"name\""), 18u);
  EXPECT_NE(automl.find("\"gbdt_fine_tail\""), std::string::npos);
  EXPECT_NE(automl.find("\"gbdt_tomek_focal\""), std::string::npos);
  EXPECT_NE(automl.find("\"gbdt_imb_shallow_reg\""), std::string::npos);
  EXPECT_NE(automl.find("\"gbdt_imb_d2_reg\""), std::string::npos);
  EXPECT_NE(automl.find("\"gbdt_asl_neg2\""), std::string::npos);
  EXPECT_NE(automl.find("\"gbdt_ldam\""), std::string::npos);
  EXPECT_NE(automl.find("\"et_gbdt_asl_neg2\""), std::string::npos);
  EXPECT_NE(automl.find("\"oblivious_d5_asl_neg2\""), std::string::npos);
  EXPECT_NE(automl.find("\"rf_ros\""), std::string::npos);
  const std::string max_imb = Families("max");
  EXPECT_NE(max_imb.find("\"gbdt_imb_d3_lr02\""), std::string::npos);
  int64_t len = 0;
  EXPECT_NE(FLC_EnsembleImbalancedFamilies("huge", 0, &len, nullptr), 0);
  EXPECT_NE(FLC_EnsembleImbalancedFamilies("fast", 0, nullptr, nullptr), 0);

  // Unified C++ catalog (standard + optional oblique + optional imbalanced).
  EXPECT_EQ(FLC_EnsembleDiverseFamilies("binary", "fast", 0, 1, 1, 0, &len, nullptr), 0);
  std::string unified(static_cast<size_t>(len), '\0');
  ASSERT_EQ(FLC_EnsembleDiverseFamilies("binary", "fast", 0, 1, 1, len, &len, unified.data()), 0);
  EXPECT_EQ(Count(unified, "\"name\""), 17u);  // 9 standard + 1 oblique + 7 imbalanced
  EXPECT_NE(unified.find("\"gbdt_path_smooth_pruned\""), std::string::npos);
  EXPECT_NE(unified.find("\"gbdt_asl_neg2\""), std::string::npos);
  EXPECT_NE(unified.find("\"row_policy\":6"), std::string::npos);  // dynamic per-tree RUS for rf_rus

  EXPECT_EQ(FLC_EnsembleDiverseFamilies("binary", "standard", 0, 1, 1, 0, &len, nullptr), 0);
  std::string std_cat(static_cast<size_t>(len), '\0');
  ASSERT_EQ(FLC_EnsembleDiverseFamilies("binary", "standard", 0, 1, 1, len, &len, std_cat.data()), 0);
  EXPECT_NE(std_cat.find("\"oblivious_d6\""), std::string::npos);
  EXPECT_NE(std_cat.find("\"row_policy\":6"), std::string::npos);  // dynamic per-tree RUS for rf_rus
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

TEST(EnsembleImbalance, FastGramRidgeCVAndSingleLaunchSelectAndMerge) {
  constexpr int64_t kN = 500;
  constexpr int kM = 4;
  std::vector<double> X(static_cast<size_t>(kN) * kM);
  std::vector<double> y_reg(static_cast<size_t>(kN));
  std::vector<double> y_bin(static_cast<size_t>(kN));
  std::vector<uint8_t> fids(static_cast<size_t>(kN));
  for (int64_t i = 0; i < kN; ++i) {
    const double s0 = std::sin(static_cast<double>(i) * 0.13);
    const double s1 = std::cos(static_cast<double>(i) * 0.29);
    const double s2 = std::sin(static_cast<double>(i) * 0.51);
    const double s3 = std::cos(static_cast<double>(i) * 0.77);
    X[static_cast<size_t>(i) * kM + 0] = 1000.0 + s0;  // large offset checks centered Gram stability
    X[static_cast<size_t>(i) * kM + 1] = 1000.0 + s1;
    X[static_cast<size_t>(i) * kM + 2] = 1000.0 + s2;
    X[static_cast<size_t>(i) * kM + 3] = 1000.0 + s3;
    y_reg[static_cast<size_t>(i)] = 500.0 + 0.7 * s0 + 0.3 * s1 + 0.02 * s2;
    y_bin[static_cast<size_t>(i)] = (s0 + 0.5 * s1 > 0.6) ? 1.0 : 0.0;
    fids[static_cast<size_t>(i)] = static_cast<uint8_t>(i % 5);
  }
  const std::vector<double> alphas = {0.0, 1e-3, 1e-1, 10.0};
  std::vector<double> w_cv(kM, 0.0), w_ref(kM, 0.0);
  double b_cv = 0.0, b_ref = 0.0, best_a = 0.0, cv_loss = 0.0;
  ASSERT_EQ(FLC_SelectEnsembleWeightsCV(X.data(), y_reg.data(), nullptr, fids.data(), kN, kM, 0, 0, alphas.data(),
                                        static_cast<int>(alphas.size()), 1, 2000, 1e-10, 4, w_cv.data(), &b_cv,
                                        &best_a, &cv_loss),
            0);
  ASSERT_EQ(FLC_FitNonNegativeRidge(X.data(), y_reg.data(), nullptr, kN, kM, best_a, 1, 0, 2000, 1e-10, 4,
                                    w_ref.data(), &b_ref),
            0);
  for (int j = 0; j < kM; ++j) {
    EXPECT_NEAR(w_cv[static_cast<size_t>(j)], w_ref[static_cast<size_t>(j)], 1e-7);
  }
  EXPECT_NEAR(b_cv, b_ref, 1e-6);

  // Verify FLC_EnsembleSelectAndMerge for binary nn_logistic + threshold stats in one call.
  std::vector<double> X_bin(static_cast<size_t>(kN) * kM);
  for (int64_t i = 0; i < kN; ++i) {
    for (int j = 0; j < kM; ++j) {
      X_bin[static_cast<size_t>(i) * kM + j] = (X[static_cast<size_t>(i) * kM + j] - 1000.0) * 2.5;
    }
  }
  std::vector<double> w_sm(kM, 0.0);
  double b_sm = 0.0, a_sm = 0.0, loss_sm = 0.0;
  int pred_space = -1;
  double thr_stats[4] = {};
  BoosterHandle merged = nullptr;
  ASSERT_EQ(FLC_EnsembleSelectAndMerge(X_bin.data(), y_bin.data(), nullptr, fids.data(), kN, kM, 1, 1.0, 9,
                                       nullptr, 0, 5, 50, 1, 0, 1.0, nullptr, nullptr, nullptr, 0, 4,
                                       w_sm.data(), &b_sm, &a_sm, &loss_sm, &pred_space, thr_stats, &merged),
            0);
  EXPECT_EQ(pred_space, 0);
  EXPECT_EQ(merged, nullptr);
  EXPECT_GT(w_sm[0], 0.5);
  EXPECT_GT(thr_stats[0], 0.05);
  EXPECT_LT(thr_stats[0], 0.95);
  EXPECT_GT(thr_stats[1], 0.7);
}

TEST(EnsembleImbalance, RepeatedCVAndSparsePrunedCAPI) {
  int reps = 0;
  ASSERT_EQ(FLC_EnsembleAutoNRepeats("fast", 500, 5, &reps), 0);
  EXPECT_EQ(reps, 1);
  ASSERT_EQ(FLC_EnsembleAutoNRepeats("standard", 800, 8, &reps), 0);
  EXPECT_EQ(reps, 3);
  ASSERT_EQ(FLC_EnsembleAutoNRepeats("standard", 2000, 8, &reps), 0);
  EXPECT_EQ(reps, 2);
  ASSERT_EQ(FLC_EnsembleAutoNRepeats("standard", 5000, 8, &reps), 0);
  EXPECT_EQ(reps, 1);
  EXPECT_NE(FLC_EnsembleAutoNRepeats("unknown", 500, 5, &reps), 0);

  constexpr int64_t kN = 100;
  std::vector<double> labels(static_cast<size_t>(kN), 0.0);
  for (int64_t i = 0; i < kN; i += 5) labels[static_cast<size_t>(i)] = 1.0;
  std::vector<int32_t> rfids(static_cast<size_t>(kN) * 3, -1);
  ASSERT_EQ(FLC_EnsembleRepeatedFoldIds(kN, 5, 3, 1, 42u, labels.data(), nullptr, rfids.data()), 0);
  std::vector<int32_t> fids0(static_cast<size_t>(kN), -1);
  ASSERT_EQ(FLC_BuildFoldIds(kN, 5, 1, 1, 42u, labels.data(), nullptr, fids0.data()), 0);
  for (int64_t i = 0; i < kN; ++i) {
    EXPECT_EQ(rfids[static_cast<size_t>(i)], fids0[static_cast<size_t>(i)]);
  }
  EXPECT_NE(FLC_EnsembleRepeatedFoldIds(kN, 5, 0, 1, 42u, labels.data(), nullptr, rfids.data()), 0);
  EXPECT_NE(FLC_EnsembleRepeatedFoldIds(kN, 5, 2, 1, 42u, nullptr, nullptr, rfids.data()), 0);

  int64_t len = 0;
  ASSERT_EQ(FLC_EnsembleSparsePrunedFamilies("binary", "standard", 1, 50000, 5, 1000, 500, 50, 0, &len, nullptr), 0);
  std::string sp_json(static_cast<size_t>(len), '\0');
  ASSERT_EQ(FLC_EnsembleSparsePrunedFamilies("binary", "standard", 1, 50000, 5, 1000, 500, 50, len, &len,
                                             sp_json.data()),
            0);
  EXPECT_EQ(Count(sp_json, "\"name\""), 3u);
  EXPECT_NE(sp_json.find("\"gbdt_sparse_pruned\""), std::string::npos);
  EXPECT_NE(sp_json.find("\"gbdt_imb_sparse_reg\""), std::string::npos);
  EXPECT_NE(sp_json.find("\"oblivious_sparse_pruned\""), std::string::npos);
  EXPECT_NE(sp_json.find("\"sparse_pruned\":true"), std::string::npos);

  // Verify ASL families (archetype 8) and shallow-reg imbalanced families (archetype 9) have distinct archetypes.
  int64_t max_len = 0;
  ASSERT_EQ(FLC_EnsembleDiverseFamilies("binary", "max", 0, 0, 1, 0, &max_len, nullptr), 0);
  std::string max_json(static_cast<size_t>(max_len), '\0');
  ASSERT_EQ(FLC_EnsembleDiverseFamilies("binary", "max", 0, 0, 1, max_len, &max_len, max_json.data()), 0);
  EXPECT_NE(max_json.find("\"archetype\":8"), std::string::npos);
  EXPECT_NE(max_json.find("\"archetype\":9"), std::string::npos);
}

TEST(EnsembleImbalance, SelectorAwareASLGatingCAPI) {
  auto fetch_json = [](const char* preset, const char* selector) -> std::string {
    int64_t len = 0;
    EXPECT_EQ(FLC_EnsembleDiverseFamiliesAdaptiveEx(
                  "binary", preset, 0, 0, 1, 0.0, 10000, 5, 500, 500, 50, selector, 0, &len, nullptr),
              0);
    std::string out(static_cast<size_t>(len), '\0');
    EXPECT_EQ(FLC_EnsembleDiverseFamiliesAdaptiveEx(
                  "binary", preset, 0, 0, 1, 0.0, 10000, 5, 500, 500, 50, selector, len, &len, out.data()),
              0);
    return out;
  };

  for (const char* preset : {"fast", "standard", "automl", "max"}) {
    int64_t legacy_len = 0;
    ASSERT_EQ(FLC_EnsembleDiverseFamiliesAdaptive(
                  "binary", preset, 0, 0, 1, 0.0, 10000, 5, 500, 500, 50, 0, &legacy_len, nullptr),
              0);
    std::string j_legacy(static_cast<size_t>(legacy_len), '\0');
    ASSERT_EQ(FLC_EnsembleDiverseFamiliesAdaptive(
                  "binary", preset, 0, 0, 1, 0.0, 10000, 5, 500, 500, 50, legacy_len, &legacy_len, j_legacy.data()),
              0);

    const std::string j_pr = fetch_json(preset, "pr_auc_blend");
    const std::string j_empty = fetch_json(preset, "");
    const std::string j_null = fetch_json(preset, nullptr);
    const std::string j_auc = fetch_json(preset, "auc_blend");
    const std::string j_log = fetch_json(preset, "nn_logistic");
    const std::string j_unk = fetch_json(preset, "unknown_selector");
    EXPECT_EQ(j_pr, j_legacy);
    EXPECT_EQ(j_pr, j_empty);
    EXPECT_EQ(j_pr, j_null);
    EXPECT_NE(j_pr.find("asl_gamma_neg"), std::string::npos);
    EXPECT_EQ(j_auc.find("asl_gamma_neg"), std::string::npos);
    EXPECT_EQ(j_log.find("asl_gamma_neg"), std::string::npos);
    EXPECT_EQ(j_unk, j_auc);
    EXPECT_NE(j_auc.find("\"gbdt_rus\""), std::string::npos);
    EXPECT_NE(j_auc.find("\"gbdt_focal\""), std::string::npos);
  }
}

TEST(EnsembleImbalance, NoInteractionFamiliesAndAutoNFoldBoundaries) {
  int64_t len = 0;
  ASSERT_EQ(FLC_EnsembleNoInteractionFamilies("binary", "fast", 1500, 5, 200, 500, 50, 0, &len, nullptr), 0);
  ASSERT_GT(len, 2);
  std::string buf(static_cast<size_t>(len), '\0');
  ASSERT_EQ(FLC_EnsembleNoInteractionFamilies("binary", "fast", 1500, 5, 200, 500, 50, len, &len, &buf[0]), 0);
  EXPECT_NE(buf.find("\"gbdt_no_fi_reg\""), std::string::npos);
  EXPECT_NE(buf.find("\"et_gbdt_no_fi\""), std::string::npos);
  EXPECT_NE(buf.find("\"mask_interactions\":true"), std::string::npos);
  EXPECT_NE(buf.find("\"archetype\":10"), std::string::npos);

  int nf = 0;
  ASSERT_EQ(FLC_EnsembleAutoNFold("fast", 1500, 0, &nf), 0);
  EXPECT_EQ(nf, 8);  // regression small-N fast stays 8-fold
  ASSERT_EQ(FLC_EnsembleAutoNFold("fast", 1500, 200, &nf), 0);
  EXPECT_EQ(nf, 5);  // classification fast stays 5-fold
  ASSERT_EQ(FLC_EnsembleAutoNFold("standard", 1500, 249, &nf), 0);
  EXPECT_EQ(nf, 5);  // rare minority (< 250) stays 5-fold
  ASSERT_EQ(FLC_EnsembleAutoNFold("standard", 1500, 250, &nf), 0);
  EXPECT_EQ(nf, 8);  // >= 250 minority uses 8-fold
}

TEST(EnsembleImbalance, SparseObliqueAndGBDTPLFamiliesCAPI) {
  auto fetch_so = [](const char* task, const char* preset, int has_cats, int n_num, int64_t n_rows, int force) {
    int64_t len = 0;
    EXPECT_EQ(FLC_EnsembleSparseObliqueFamilies(task, preset, has_cats, n_num, n_rows, 1, 5, 0, 500, 50, force, 0,
                                                &len, nullptr),
              0);
    std::string buf(static_cast<size_t>(len), '\0');
    EXPECT_EQ(FLC_EnsembleSparseObliqueFamilies(task, preset, has_cats, n_num, n_rows, 1, 5, 0, 500, 50, force, len,
                                                &len, &buf[0]),
              0);
    return std::string(buf.c_str());
  };
  EXPECT_EQ(fetch_so("binary", "standard", 1, 10, 1000, 1), "[]");
  EXPECT_EQ(fetch_so("binary", "fast", 0, 10, 1000, 0), "[]");
  const std::string j_std = fetch_so("binary", "standard", 0, 10, 1000, 0);
  EXPECT_NE(j_std.find("\"gbdt_sparse_oblique_mhld\""), std::string::npos);
  EXPECT_EQ(j_std.find("\"gbdt_mhld_pure\""), std::string::npos);
  EXPECT_NE(j_std.find("\"archetype\":11"), std::string::npos);
  const std::string j_max = fetch_so("regression", "max", 0, 10, 1000, 0);
  EXPECT_NE(j_max.find("\"gbdt_sparse_oblique_mhld\""), std::string::npos);
  EXPECT_NE(j_max.find("\"gbdt_mhld_pure\""), std::string::npos);

  int64_t lin_len = 0;
  ASSERT_EQ(FLC_EnsembleLinearFamilies("regression", "max", 10, 1000, 0.0, 0, 0, &lin_len, nullptr), 0);
  std::string lin_buf(static_cast<size_t>(lin_len), '\0');
  ASSERT_EQ(FLC_EnsembleLinearFamilies("regression", "max", 10, 1000, 0.0, 0, lin_len, &lin_len, &lin_buf[0]), 0);
  EXPECT_NE(lin_buf.find("\"gbdt_pl_d4\""), std::string::npos);
  EXPECT_NE(lin_buf.find("\"linear_split_gain\":true"), std::string::npos);
}

TEST(EnsembleImbalance, NeuralEnsembleConfigsCAPI) {
  auto fetch_nt = [](const char* task, const char* preset, int64_t n_rows, int n_num, int n_cat, int is_cuda,
                     int k, int h, int ep) {
    int64_t len = 0;
    EXPECT_EQ(FLC_EnsembleNeuralConfigs(task, preset, n_rows, n_num, n_cat, is_cuda, k, h, ep, 0, &len, nullptr), 0);
    std::string buf(static_cast<size_t>(len), '\0');
    EXPECT_EQ(FLC_EnsembleNeuralConfigs(task, preset, n_rows, n_num, n_cat, is_cuda, k, h, ep, len, &len, &buf[0]), 0);
    return std::string(buf.c_str());
  };
  const std::string j_std = fetch_nt("regression", "standard", 2000, 10, 0, 1, 8, 0, 120);
  EXPECT_NE(j_std.find("\"tabm_neural\""), std::string::npos);
  EXPECT_EQ(j_std.find("\"tabm_regularized\""), std::string::npos);
  EXPECT_EQ(j_std.find("\"tabm_wide\""), std::string::npos);

  const std::string j_max_reg = fetch_nt("regression", "max", 2000, 10, 0, 1, 8, 0, 120);
  EXPECT_NE(j_max_reg.find("\"tabm_neural\""), std::string::npos);
  EXPECT_NE(j_max_reg.find("\"tabm_regularized\""), std::string::npos);
  EXPECT_NE(j_max_reg.find("\"tabm_wide\""), std::string::npos);

  // Large wide binary table (60k x 170) keeps regularized without wide bloat.
  const std::string j_aps = fetch_nt("binary", "max", 60000, 170, 0, 1, 8, 0, 120);
  EXPECT_NE(j_aps.find("\"tabm_neural\""), std::string::npos);
  EXPECT_NE(j_aps.find("\"tabm_regularized\""), std::string::npos);
  EXPECT_EQ(j_aps.find("\"tabm_wide\""), std::string::npos);

  // Explicit user override preserves single custom config.
  const std::string j_custom = fetch_nt("regression", "max", 2000, 10, 0, 1, 12, 0, 120);
  EXPECT_NE(j_custom.find("\"k_members\":12"), std::string::npos);
  EXPECT_EQ(j_custom.find("\"tabm_regularized\""), std::string::npos);

  // CPU on larger table avoids multi-config slowdown.
  const std::string j_cpu_big = fetch_nt("binary", "max", 5000, 10, 0, 0, 8, 0, 120);
  EXPECT_NE(j_cpu_big.find("\"tabm_neural\""), std::string::npos);
  EXPECT_EQ(j_cpu_big.find("\"tabm_regularized\""), std::string::npos);

  // Overflow guard: n_num=INT_MAX, n_cat=1 must not wrap signed int and enable tabm_wide.
  const std::string j_ovf = fetch_nt("binary", "max", 1000, std::numeric_limits<int>::max(), 1, 1, 8, 0, 120);
  EXPECT_EQ(j_ovf.find("\"tabm_wide\""), std::string::npos);

  // Invalid arguments and undersized buffer handling.
  int64_t bad_len = 0;
  EXPECT_EQ(FLC_EnsembleNeuralConfigs("unknown", "max", 1000, 10, 0, 1, 8, 0, 120, 0, &bad_len, nullptr), -1);
  EXPECT_EQ(FLC_EnsembleNeuralConfigs("binary", "max", 1000, 10, 0, 1, 0, 0, 120, 0, &bad_len, nullptr), -1);
  char tiny[4] = {'X', 'X', 'X', 'X'};
  int64_t req_len = 0;
  ASSERT_EQ(FLC_EnsembleNeuralConfigs("binary", "standard", 1000, 10, 0, 1, 8, 0, 120, 4, &req_len, tiny), 0);
  EXPECT_GT(req_len, 4);
  EXPECT_EQ(tiny[0], 'X');
}

TEST(EnsembleImbalance, SubsamplePhiloxDomainIndependentOfBagging) {
  constexpr Falcata::data_size_t kN = 8000;
  constexpr float kFrac = 0.5f;
  const double expected = static_cast<double>(kN) * 0.25;
  const double bound = 5.0 * std::sqrt(static_cast<double>(kN) * 0.25 * 0.75);
  std::vector<uint8_t> sub(static_cast<size_t>(kN));
  for (const uint32_t seed : {0u, 3u, 42u}) {
    for (const uint32_t stream_id : {0u, 2u}) {
      Falcata::FillRowMultSubsampleCPU(sub.data(), kN, kFrac, seed, stream_id);
      int both = 0;
      for (Falcata::data_size_t i = 0; i < kN; ++i) {
        const Falcata::RowMultU32x4 r =
            Falcata::RowMultPhilox10Host({static_cast<uint32_t>(i), stream_id, 0u, 0u}, seed, 0x9E3779B9u);
        if (sub[static_cast<size_t>(i)] > 0u && Falcata::RowMultUniformHost(r.x) < kFrac) {
          ++both;
        }
      }
      EXPECT_LT(std::fabs(static_cast<double>(both) - expected), bound)
          << "seed=" << seed << " stream_id=" << stream_id << " both=" << both;
    }
  }
}

}  // namespace
