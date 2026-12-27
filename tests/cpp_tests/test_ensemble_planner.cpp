/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/utils/json11.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "../../src/boosting/diverse_ensemble_planner.hpp"

namespace {

using json11_internal_lightgbm::Json;

Json CallPlanAutoGating(const Json::object& req, const char* base_params_str = nullptr) {
  const std::string req_str = Json(req).dump();
  int64_t out_len = 0;
  EXPECT_EQ(FLC_EnsemblePlanAutoGating(req_str.c_str(), base_params_str, 0, &out_len, nullptr), 0);
  EXPECT_GT(out_len, 1);
  std::string buf(static_cast<size_t>(out_len), '\0');
  EXPECT_EQ(FLC_EnsemblePlanAutoGating(req_str.c_str(), base_params_str, out_len, &out_len, buf.data()), 0);
  std::string err;
  Json parsed = Json::parse(buf.c_str(), &err);
  EXPECT_TRUE(err.empty()) << err;
  EXPECT_TRUE(parsed.is_object());
  return parsed;
}

}  // namespace

TEST(EnsemblePlanner, AutoImbalanceAndTailBinFraction) {
  // Imbalanced binary dataset -> imbalance_applied=true, tail_bin_fraction=0.2
  Json plan = CallPlanAutoGating({
      {"task", Json("binary")},
      {"n_rows", Json(2000)},
      {"n_raw_features", Json(20)},
      {"minority_rate", Json(0.08)},
      {"imbalance_threshold", Json(0.2)},
      {"imbalance", Json(-1)},
  });
  EXPECT_TRUE(plan["imbalance_applied"].bool_value());
  EXPECT_DOUBLE_EQ(plan["effective_tail_bin_fraction"].number_value(), 0.2);

  // Explicit tail_bin_fraction in base_params -> effective_tail_bin_fraction=-1.0 (leave unchanged)
  Json plan_explicit = CallPlanAutoGating(
      {
          {"task", Json("binary")},
          {"n_rows", Json(2000)},
          {"n_raw_features", Json(20)},
          {"minority_rate", Json(0.08)},
          {"imbalance_threshold", Json(0.2)},
          {"imbalance", Json(-1)},
      },
      "tail_bin_fraction=0.1");
  EXPECT_TRUE(plan_explicit["imbalance_applied"].bool_value());
  EXPECT_TRUE(plan_explicit["base_has_tail_bin_fraction"].bool_value());
  EXPECT_DOUBLE_EQ(plan_explicit["effective_tail_bin_fraction"].number_value(), -1.0);

  // Single-class binary (minority_rate == 0.0) -> imbalance_applied=false in auto mode
  Json plan_single = CallPlanAutoGating({
      {"task", Json("binary")},
      {"n_rows", Json(1000)},
      {"n_raw_features", Json(10)},
      {"minority_rate", Json(0.0)},
      {"imbalance", Json(-1)},
  });
  EXPECT_FALSE(plan_single["imbalance_applied"].bool_value());

  // Regression never applies binary imbalance even when imbalance=1
  Json plan_reg = CallPlanAutoGating({
      {"task", Json("regression")},
      {"n_rows", Json(1000)},
      {"n_raw_features", Json(10)},
      {"imbalance", Json(1)},
  });
  EXPECT_FALSE(plan_reg["imbalance_applied"].bool_value());
}

TEST(EnsemblePlanner, AutoCatCtrMulticlassWideLowCardAndRsfcGuards) {
  // Multiclass wide low-cardinality table (>25 cats, all card < 16) -> auto CatCTR blocked
  Json::array wide_low_cards;
  for (int i = 0; i < 30; ++i) {
    wide_low_cards.emplace_back(4);
  }
  Json plan_wide_mc = CallPlanAutoGating({
      {"task", Json("multiclass")},
      {"num_class", Json(5)},
      {"n_rows", Json(3000)},
      {"n_raw_features", Json(35)},
      {"n_cat", Json(30)},
      {"ctr_cat_cards", Json(wide_low_cards)},
      {"cat_ctr", Json(-1)},
  });
  EXPECT_TRUE(plan_wide_mc["should_apply_cat_ctr"].bool_value());  // sum_card = 120 >= 32
  EXPECT_FALSE(plan_wide_mc["apply_cat_ctr"].bool_value());        // blocked by mc wide low-card guard

  // Multiclass wide table WITH a high-card column (>=16) -> auto CatCTR allowed
  wide_low_cards[0] = Json(20);
  Json plan_wide_hi = CallPlanAutoGating({
      {"task", Json("multiclass")},
      {"num_class", Json(5)},
      {"n_rows", Json(3000)},
      {"n_raw_features", Json(35)},
      {"n_cat", Json(30)},
      {"ctr_cat_cards", Json(wide_low_cards)},
      {"cat_ctr", Json(-1)},
  });
  EXPECT_TRUE(plan_wide_hi["apply_cat_ctr"].bool_value());

  // Multiclass num_class > 64 with cat_ctr=1 -> cat_ctr_error_code=1
  Json plan_too_many = CallPlanAutoGating({
      {"task", Json("multiclass")},
      {"num_class", Json(65)},
      {"n_rows", Json(3000)},
      {"n_raw_features", Json(10)},
      {"n_cat", Json(2)},
      {"ctr_cat_cards", Json(Json::array{Json(20), Json(20)})},
      {"cat_ctr", Json(1)},
  });
  EXPECT_EQ(plan_too_many["cat_ctr_error_code"].int_value(), 1);

  // Rare-positive high-dim mixed binary table -> auto RSFC blocked
  Json plan_rare_rsfc = CallPlanAutoGating({
      {"task", Json("binary")},
      {"preset", Json("standard")},
      {"n_rows", Json(5000)},
      {"n_raw_features", Json(20)},
      {"n_orig_num", Json(12)},
      {"n_cat", Json(4)},
      {"minority_rate", Json(0.02)},
      {"ctr_cat_cards", Json(Json::array{Json(10), Json(10), Json(10), Json(10)})},
      {"cat_ctr", Json(-1)},
      {"cat_ctr_rsfc", Json(-1)},
  });
  EXPECT_FALSE(plan_rare_rsfc["apply_cat_ctr_rsfc"].bool_value());
  EXPECT_EQ(plan_rare_rsfc["eff_max_rsfc"].int_value(), 0);

  // Non-rare binary table with >=3 categoricals -> auto RSFC enabled (6 specs on standard, 4 on fast)
  Json plan_ok_rsfc = CallPlanAutoGating({
      {"task", Json("binary")},
      {"preset", Json("standard")},
      {"n_rows", Json(5000)},
      {"n_raw_features", Json(20)},
      {"n_orig_num", Json(12)},
      {"n_cat", Json(4)},
      {"minority_rate", Json(0.25)},
      {"ctr_cat_cards", Json(Json::array{Json(10), Json(10), Json(10), Json(10)})},
      {"cat_ctr", Json(-1)},
      {"cat_ctr_rsfc", Json(-1)},
  });
  EXPECT_TRUE(plan_ok_rsfc["apply_cat_ctr_rsfc"].bool_value());
  EXPECT_EQ(plan_ok_rsfc["eff_max_rsfc"].int_value(), 6);
  EXPECT_EQ(plan_ok_rsfc["effective_cat_high_card_threshold"].int_value(), 32);

  // Explicit cat_high_card_threshold alias (max_cat_bins) in base_params suppresses override
  Json plan_cap_alias = CallPlanAutoGating(
      {
          {"task", Json("binary")},
          {"n_rows", Json(5000)},
          {"n_raw_features", Json(20)},
          {"cat_high_card_threshold", Json(32)},
      },
      "cat_high_card_threshold=64");
  EXPECT_TRUE(plan_cap_alias["base_has_max_cat_bins"].bool_value());
  EXPECT_EQ(plan_cap_alias["effective_cat_high_card_threshold"].int_value(), 0);
}

TEST(EnsemblePlanner, AutoFeaturePoolRareMissingWideGuardAndPresets) {
  // Symmetric rare-minority (<5%), high-missingness (>=30%), wide (>=100) binary table -> FI & GB suppressed
  Json plan_noisy = CallPlanAutoGating({
      {"task", Json("binary")},
      {"preset", Json("standard")},
      {"n_rows", Json(4000)},
      {"n_raw_features", Json(120)},
      {"n_orig_num", Json(100)},
      {"n_cat", Json(20)},
      {"minority_rate", Json(0.03)},
      {"na_rate", Json(0.35)},
      {"feature_interactions", Json(-1)},
      {"groupby_aggs", Json(-1)},
  });
  EXPECT_FALSE(plan_noisy["use_fi"].bool_value());
  EXPECT_FALSE(plan_noisy["use_gb"].bool_value());

  // Explicit feature_interactions=1 overrides rare-missing-wide guard
  Json plan_override = CallPlanAutoGating({
      {"task", Json("binary")},
      {"preset", Json("max")},
      {"n_rows", Json(4000)},
      {"n_raw_features", Json(120)},
      {"n_orig_num", Json(100)},
      {"n_cat", Json(20)},
      {"minority_rate", Json(0.03)},
      {"na_rate", Json(0.35)},
      {"feature_interactions", Json(1)},
      {"groupby_aggs", Json(0)},
      {"freq_encoding", Json(0)},
      {"row_stats", Json(0)},
      {"sparse_svd", Json(0)},
  });
  EXPECT_TRUE(plan_override["use_fi"].bool_value());
  EXPECT_TRUE(plan_override["apply_feature_pool"].bool_value());
  EXPECT_EQ(plan_override["eff_max_inter"].int_value(), 32);
  EXPECT_DOUBLE_EQ(plan_override["eff_min_inter_gain"].number_value(), 0.015);

  // Small-N caps auto FI to 16 and auto GB to 4
  Json plan_small_n = CallPlanAutoGating({
      {"task", Json("regression")},
      {"preset", Json("max")},
      {"n_rows", Json(1000)},
      {"n_raw_features", Json(20)},
      {"n_orig_num", Json(15)},
      {"n_cat", Json(5)},
      {"feature_interactions", Json(-1)},
      {"groupby_aggs", Json(-1)},
  });
  EXPECT_EQ(plan_small_n["eff_max_inter"].int_value(), 16);
  EXPECT_EQ(plan_small_n["eff_max_gb"].int_value(), 4);
  EXPECT_TRUE(plan_small_n["eff_low_card_gb"].bool_value());
}

TEST(EnsemblePlanner, ObliqueDensityClampingAndNaSummaryAndSparseGain) {
  // Oblique density clamping & deduplication on tiny numeric width (2 cols)
  Json plan = CallPlanAutoGating({
      {"task", Json("regression")},
      {"n_rows", Json(1000)},
      {"n_raw_features", Json(40)},
      {"n_orig_num", Json(2)},
      {"na_rate", Json(0.05)},
      {"missing_summary", Json(-1)},
      {"sparse_missing_threshold", Json(0.95)},
      {"sparse_gain_threshold", Json(0.5)},
      {"oblique_densities", Json(Json::array{Json(0.5), Json(2.0), Json(4.0), Json(8.0)})},
  });
  const auto& dens = plan["oblique_densities"].array_items();
  ASSERT_EQ(dens.size(), 2u);
  EXPECT_DOUBLE_EQ(dens[0].number_value(), 1.0);
  EXPECT_DOUBLE_EQ(dens[1].number_value(), 2.0);
  EXPECT_TRUE(plan["apply_na_summary"].bool_value());
  EXPECT_EQ(plan["na_summary_blocks"].int_value(), 4);
  EXPECT_DOUBLE_EQ(plan["effective_sparse_gain_threshold"].number_value(), 0.5);

  // Small n_rows < 500 disables sparse gain pruning (returns 1.0)
  Json plan_small = CallPlanAutoGating({
      {"task", Json("regression")},
      {"n_rows", Json(400)},
      {"n_raw_features", Json(40)},
      {"na_rate", Json(0.005)},
      {"missing_summary", Json(-1)},
      {"sparse_missing_threshold", Json(0.95)},
      {"sparse_gain_threshold", Json(0.5)},
  });
  EXPECT_FALSE(plan_small["apply_na_summary"].bool_value());
  EXPECT_EQ(plan_small["na_summary_blocks"].int_value(), 0);
  EXPECT_DOUBLE_EQ(plan_small["effective_sparse_gain_threshold"].number_value(), 1.0);
}

TEST(EnsemblePlanner, ClassifySpecsArchetypesAliasesAndCompatRules) {
  // Base params using aliases: reg_alpha -> lambda_l1, device -> device_type, era_splitting -> era_split_mode
  const char* base_str = "reg_alpha=0.5 device=cuda era_splitting=temporal min_split_loss=0.1 mc=1,-1";
  const char* names[] = {
      "plain_gbdt", "ert_alias", "obliv_alias", "dart_alias", "rf_alias",
      "oblique_sp", "focal_sp", "sparse_p", "asl_sp", "gbdt_imb_reg",
      "no_inter_sp", "sparse_ob_sp", "explicit_sp", "lin_pl_sp", "alt_huber_sp"
  };
  const char* params[] = {
      "",
      "extra_tree=true",
      "growing_strategy=oblivious",
      "boosting_type=dart",
      "boost=random_forest rf_breiman_leaves=true",
      "",
      "application=focal_loss",
      "",
      "asl_gamma_neg=2.0",
      "",
      "",
      "split_axis=sparse-oblique",
      "extra_trees=true",
      "linear_trees=true linear_split_gain=true",
      "loss=huber"
  };
  const int32_t exp_archs[] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 42, -1, -1};
  const uint32_t in_flags[] = {
      0u, 0u, 0u, 0u, 0u,
      Falcata::kSpecInOblique, 0u, Falcata::kSpecInSparsePruned, 0u, 0u,
      Falcata::kSpecInMaskInteractions, 0u, 0u, 0u, 0u
  };
  constexpr int kN = 15;
  int32_t archs[kN] = {};
  int32_t bkinds[kN] = {};
  uint32_t sflags[kN] = {};
  uint32_t cflags = 0u;

  ASSERT_EQ(FLC_EnsembleClassifySpecs(
      "regression", "cpu", base_str, kN, names, params, exp_archs, in_flags,
      archs, bkinds, sflags, &cflags), 0);

  EXPECT_NE(cflags & Falcata::kCompatDisallowGbdtPl, 0u);
  EXPECT_NE(cflags & Falcata::kCompatDisallowSparseOblique, 0u);
  EXPECT_NE(cflags & Falcata::kCompatDisallowOblivious, 0u);
  EXPECT_NE(cflags & Falcata::kCompatHasMonotoneConstraints, 0u);
  EXPECT_NE(cflags & Falcata::kCompatHasFixedWidthParams, 0u);

  EXPECT_EQ(archs[0], 0);   // plain gbdt
  EXPECT_EQ(archs[1], 1);   // extra_tree alias
  EXPECT_EQ(archs[2], 2);   // growing_strategy=oblivious alias
  EXPECT_EQ(archs[3], 3);   // boosting_type=dart alias
  EXPECT_EQ(archs[4], 4);   // boost=random_forest alias
  EXPECT_EQ(archs[5], 5);   // oblique
  EXPECT_EQ(archs[6], 6);   // application=focal_loss alias
  EXPECT_EQ(archs[7], 7);   // sparse_pruned
  EXPECT_EQ(archs[8], 8);   // asl_gamma_neg > 0
  EXPECT_EQ(archs[9], 9);   // gbdt_imb_* prefix
  EXPECT_EQ(archs[10], 10);  // mask_interactions
  EXPECT_EQ(archs[11], 11);  // split_axis=sparse-oblique
  EXPECT_EQ(archs[12], 42);  // explicit archetype wins

  EXPECT_EQ(bkinds[0], Falcata::kBoostingKindGbdt);
  EXPECT_EQ(bkinds[3], Falcata::kBoostingKindDart);
  EXPECT_EQ(bkinds[4], Falcata::kBoostingKindRf);

  EXPECT_NE(sflags[2] & Falcata::kSpecOutFilterOblivious, 0u);
  EXPECT_NE(sflags[4] & Falcata::kSpecOutHasRfBreimanLeaves, 0u);

  // Deterministic non-quantized oblivious filtering applies to CUDA (via quant_mode or use_quantized_grad)
  // and does NOT exclude oblivious members on Metal or CPU.
  const auto disallow_obliv = [](const char* dev, const char* base) {
    const char* n1[] = {"obliv"};
    const char* p1[] = {"tree_growth=oblivious"};
    int32_t a1[1] = {}, b1[1] = {};
    uint32_t sf1[1] = {}, cf = 0u;
    EXPECT_EQ(FLC_EnsembleClassifySpecs("binary", dev, base, 1, n1, p1, nullptr, nullptr, a1, b1, sf1, &cf), 0);
    return (cf & Falcata::kCompatDisallowOblivious) != 0u && (sf1[0] & Falcata::kSpecOutFilterOblivious) != 0u;
  };
  EXPECT_FALSE(disallow_obliv("cuda", "deterministic=true"));
  EXPECT_FALSE(disallow_obliv("cuda", "deterministic=true quant_mode=auto"));
  EXPECT_FALSE(disallow_obliv("cuda", "deterministic=true use_quantized_grad="));
  EXPECT_TRUE(disallow_obliv("cuda", "deterministic=true use_quantized_grad=false"));
  EXPECT_TRUE(disallow_obliv("cuda", "deterministic=true quant_mode=auto use_quantized_grad=false"));
  EXPECT_TRUE(disallow_obliv("cuda", "deterministic=true quant_mode=none use_quantized_grad=true"));
  EXPECT_FALSE(disallow_obliv("cuda", "deterministic=true quant_mode=fixedpoint use_quantized_grad=false"));
  EXPECT_FALSE(disallow_obliv("metal", "deterministic=true use_quantized_grad=false"));
  EXPECT_FALSE(disallow_obliv("metal", "deterministic=true quant_mode=none"));
  EXPECT_TRUE(disallow_obliv("metal", "deterministic=true quant_mode=none missing_value_policy=local_imputation"));
  EXPECT_FALSE(disallow_obliv("cpu", "deterministic=true use_quantized_grad=false"));
  EXPECT_NE(sflags[11] & Falcata::kSpecOutIsSparseOblique, 0u);
  EXPECT_NE(sflags[11] & Falcata::kSpecOutGroupSparseOblique, 0u);
  EXPECT_NE(sflags[13] & Falcata::kSpecOutIsLinear, 0u);
  EXPECT_NE(sflags[13] & Falcata::kSpecOutFilterGbdtPl, 0u);
  EXPECT_NE(sflags[13] & Falcata::kSpecOutGroupLinear, 0u);
  EXPECT_NE(sflags[14] & Falcata::kSpecOutHasAltRegObj, 0u);
  EXPECT_NE(sflags[14] & Falcata::kSpecOutGroupAltObj, 0u);
}

TEST(EnsemblePlanner, CanonicalKeyWinsOverAliasInSameParams) {
  // Canonical 'linear_tree=false' must override alias 'linear_trees=true' regardless of token order.
  const char* params[] = {"linear_tree=false linear_trees=true", "linear_trees=true linear_tree=false"};
  uint32_t sflags[2] = {};
  ASSERT_EQ(FLC_EnsembleClassifySpecs(
      "binary", "cpu", nullptr, 2, nullptr, params, nullptr, nullptr, nullptr, nullptr, sflags, nullptr), 0);
  EXPECT_EQ(sflags[0] & Falcata::kSpecOutIsLinear, 0u);
  EXPECT_EQ(sflags[1] & Falcata::kSpecOutIsLinear, 0u);
}

TEST(EnsemblePlanner, BuildSpecFeatureMasksAllCombinations) {
  // Column layout:
  // raw: [0, 4)
  // ctr: [4, 6)
  // fp_inter: [6, 8)
  // fp_gb (1 group x 5 cols): [8, 13)  (col 12 is v2 relative-ratio)
  // oblique: [13, 16)
  // na_summary: [16, 18)
  constexpr int n_raw = 4, n_ctr = 6, n_fpi = 8, n_fp = 13, n_ob = 16, n_tot = 18;
  const int8_t sparse_mask[n_raw] = {1, 0, 1, 0};
  const uint32_t inc_all = Falcata::kMaskIncludeCtr | Falcata::kMaskIncludeFp | Falcata::kMaskIncludeNa;

  // 6 specs:
  // 0: standard raw
  // 1: oblique (uses orig num -> hides CTR)
  // 2: sparse-pruned raw
  // 3: no-interaction raw
  // 4: sparse-oblique
  // 5: linear (hides oblique, interactions, AND col 12 groupby rel-ratio)
  const uint32_t flags[6] = {
      inc_all,
      inc_all | Falcata::kMaskIsOblique,
      inc_all | Falcata::kMaskIsSparsePruned,
      inc_all | Falcata::kMaskIsNoInteraction,
      inc_all | Falcata::kMaskIsSparseOblique,
      inc_all | Falcata::kMaskIsLinear,
  };
  std::vector<int8_t> masks(6 * n_tot, -1);
  int any_masked = 0;
  ASSERT_EQ(FLC_EnsembleBuildSpecFeatureMasks(
      n_raw, n_ctr, n_fpi, n_fp, n_ob, n_tot,
      sparse_mask, n_raw, /*oblique_uses_orig_num=*/1,
      /*fp_num_groupby=*/1, /*fp_groupby_stride=*/5,
      6, flags, masks.data(), &any_masked), 0);
  EXPECT_EQ(any_masked, 1);

  auto at = [&](int s, int c) { return masks[static_cast<size_t>(s) * n_tot + c]; };

  // Spec 0 (raw): oblique [13..15] == 0, everything else == 1
  for (int c = 0; c < n_tot; ++c) {
    EXPECT_EQ(at(0, c), (c >= n_fp && c < n_ob) ? 0 : 1) << "spec 0 col " << c;
  }
  // Spec 1 (oblique): CTR [4..5] == 0, everything else == 1
  for (int c = 0; c < n_tot; ++c) {
    EXPECT_EQ(at(1, c), (c >= n_raw && c < n_ctr) ? 0 : 1) << "spec 1 col " << c;
  }
  // Spec 2 (sparse-pruned raw): cols 1, 3, and oblique [13..15] == 0
  for (int c = 0; c < n_tot; ++c) {
    const int expected = (c == 1 || c == 3 || (c >= n_fp && c < n_ob)) ? 0 : 1;
    EXPECT_EQ(at(2, c), expected) << "spec 2 col " << c;
  }
  // Spec 3 (no-interaction raw): interactions [6..7] and oblique [13..15] == 0
  for (int c = 0; c < n_tot; ++c) {
    const int expected = ((c >= n_ctr && c < n_fpi) || (c >= n_fp && c < n_ob)) ? 0 : 1;
    EXPECT_EQ(at(3, c), expected) << "spec 3 col " << c;
  }
  // Spec 4 (sparse-oblique): interactions [6..7] and oblique [13..15] == 0
  for (int c = 0; c < n_tot; ++c) {
    const int expected = ((c >= n_ctr && c < n_fpi) || (c >= n_fp && c < n_ob)) ? 0 : 1;
    EXPECT_EQ(at(4, c), expected) << "spec 4 col " << c;
  }
  // Spec 5 (linear): interactions [6..7], groupby rr col 12, and oblique [13..15] == 0
  for (int c = 0; c < n_tot; ++c) {
    const int expected = ((c >= n_ctr && c < n_fpi) || c == 12 || (c >= n_fp && c < n_ob)) ? 0 : 1;
    EXPECT_EQ(at(5, c), expected) << "spec 5 col " << c;
  }
}

TEST(EnsemblePlanner, BuildSpecFeatureMasksNoInteractionPreservesAllWhenEmpty) {
  // If ONLY interaction columns are active, is_no_interaction must NOT zero out the last active columns.
  const uint32_t flags[1] = {Falcata::kMaskIsNoInteraction | Falcata::kMaskIncludeFp};
  int8_t masks[4] = {};
  int any_masked = 0;
  // n_raw=0, n_ctr=0, n_fpi=4, n_fp=4, n_ob=4, n_tot=4 -> all 4 cols are interactions
  ASSERT_EQ(FLC_EnsembleBuildSpecFeatureMasks(
      0, 0, 4, 4, 4, 4, nullptr, 0, 0, 0, 0, 1, flags, masks, &any_masked), 0);
  EXPECT_EQ(any_masked, 0);
  for (int c = 0; c < 4; ++c) {
    EXPECT_EQ(masks[c], 1);
  }
}

TEST(EnsemblePlanner, InvalidArgumentErrorPaths) {
  int64_t out_len = 0;
  EXPECT_EQ(FLC_EnsemblePlanAutoGating(nullptr, nullptr, 0, &out_len, nullptr), -1);
  EXPECT_EQ(FLC_EnsemblePlanAutoGating("{}", nullptr, 0, nullptr, nullptr), -1);
  EXPECT_EQ(FLC_EnsemblePlanAutoGating("not json", nullptr, 0, &out_len, nullptr), -1);
  EXPECT_EQ(FLC_EnsemblePlanAutoGating("{\"task\":\"unknown\"}", nullptr, 0, &out_len, nullptr), -1);
  EXPECT_EQ(FLC_EnsemblePlanAutoGating("{\"cat_ctr\":2}", nullptr, 0, &out_len, nullptr), -1);
  EXPECT_EQ(FLC_EnsemblePlanAutoGating("{\"na_rate\":1.5}", nullptr, 0, &out_len, nullptr), -1);

  EXPECT_EQ(FLC_EnsembleClassifySpecs(nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, nullptr, nullptr), -1);
  EXPECT_EQ(FLC_EnsembleClassifySpecs("invalid", nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, nullptr, nullptr), -1);
  // multi-target vector leaves cannot join the merged scalar model, from the base parameters or from one spec
  const char* vector_spec[1] = {"tree_mode=vector_leaf"};
  const char* vector_name[1] = {"vector"};
  EXPECT_EQ(FLC_EnsembleClassifySpecs("multiclass", "cpu", "num_class=3 tree_mode=vector_leaf", 0, nullptr, nullptr,
                                      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr), -1);
  EXPECT_EQ(FLC_EnsembleClassifySpecs("multiclass", "cpu", "num_class=3", 1, vector_name, vector_spec,
                                      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr), -1);
  EXPECT_EQ(FLC_EnsembleClassifySpecs("regression", "cpu", "", 1, vector_name, vector_spec,
                                      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr), 0);
  EXPECT_EQ(FLC_EnsembleClassifySpecs("binary", nullptr, nullptr, -1, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, nullptr, nullptr), -1);

  // Non-monotonic column layout rejected
  int8_t buf[4] = {};
  uint32_t f[1] = {0u};
  EXPECT_EQ(FLC_EnsembleBuildSpecFeatureMasks(5, 4, 4, 4, 4, 4, nullptr, 0, 0, 0, 0, 1, f, buf, nullptr), -1);
  EXPECT_EQ(FLC_EnsembleBuildSpecFeatureMasks(2, 2, 2, 2, 2, 2, nullptr, 1, 0, 0, 0, 1, f, buf, nullptr), -1);
  EXPECT_EQ(FLC_EnsembleBuildSpecFeatureMasks(2, 2, 2, 2, 2, 2, nullptr, 0, 0, 0, 0, 1, nullptr, buf, nullptr), -1);

  // Fractional JSON integers, unknown keys, and malformed numeric params rejected
  EXPECT_EQ(FLC_EnsemblePlanAutoGating("{\"cat_ctr\":1.5}", nullptr, 0, &out_len, nullptr), -1);
  EXPECT_EQ(FLC_EnsemblePlanAutoGating("{\"ctr_cat_cards\":[2.5]}", nullptr, 0, &out_len, nullptr), -1);
  EXPECT_EQ(FLC_EnsemblePlanAutoGating("{\"unknown_flag\":1}", nullptr, 0, &out_len, nullptr), -1);
  EXPECT_EQ(FLC_EnsemblePlanAutoGating("{}", "lambda_l1=not_a_number", 0, &out_len, nullptr), -1);
  EXPECT_EQ(FLC_EnsemblePlanAutoGating("{}", "num_machines=1e30", 0, &out_len, nullptr), -1);
}

TEST(EnsemblePlanner, EngineParamPrecedenceGpuAliasGbrtAndAtomicErrors) {
  // Engine key=value precedence: first duplicate wins, shortest alias wins (boost vs boosting_type),
  // quotes are stripped, '+' is accepted as true, and 'gbrt' maps to GBDT.
  const char* params[] = {
      "boost=rf boosting_type=dart",
      "boosting=rf boosting=dart",
      "linear_tree=+ objective='huber'",
      "boosting=gbrt",
  };
  int32_t bkinds[4] = {};
  uint32_t sflags[4] = {};
  uint32_t cflags = 0u;
  ASSERT_EQ(FLC_EnsembleClassifySpecs(
      "regression", "cpu", "device=gpu data_sample_strategy=goss", 4, nullptr, params, nullptr, nullptr,
      nullptr, bkinds, sflags, &cflags), 0);
  EXPECT_EQ(bkinds[0], C_API_ENSEMBLE_BOOSTING_RF);
  EXPECT_EQ(bkinds[1], C_API_ENSEMBLE_BOOSTING_RF);
  EXPECT_NE(sflags[2] & C_API_ENSEMBLE_SPEC_OUT_IS_LINEAR, 0u);
  EXPECT_NE(sflags[2] & C_API_ENSEMBLE_SPEC_OUT_HAS_ALT_REG_OBJ, 0u);
  EXPECT_EQ(bkinds[3], C_API_ENSEMBLE_BOOSTING_GBDT);
  // CUDA/GPU + GOSS now supports GBDT-PL (linear_split_gain=true).
  EXPECT_EQ(cflags & C_API_ENSEMBLE_COMPAT_DISALLOW_GBDT_PL, 0u);
  // reg_alpha alias still disallows GBDT-PL.
  uint32_t cflags_l1 = 0u;
  ASSERT_EQ(FLC_EnsembleClassifySpecs(
      "regression", "cpu", "device=gpu reg_alpha=0.25", 4, nullptr, params, nullptr, nullptr,
      nullptr, bkinds, sflags, &cflags_l1), 0);
  EXPECT_NE(cflags_l1 & C_API_ENSEMBLE_COMPAT_DISALLOW_GBDT_PL, 0u);
  // CUDA + deterministic + quant_mode=auto allows sparse_oblique.
  uint32_t cflags_so = 0u;
  ASSERT_EQ(FLC_EnsembleClassifySpecs(
      "regression", "cpu", "device=cuda deterministic=true quant_mode=auto", 4, nullptr, params,
      nullptr, nullptr, nullptr, bkinds, sflags, &cflags_so), 0);
  EXPECT_EQ(cflags_so & C_API_ENSEMBLE_COMPAT_DISALLOW_SPARSE_OBLIQUE, 0u);

  // Atomic error: failing spec[1] must not mutate output slot[0].
  const char* bad_params[] = {"boosting=dart", "{invalid json"};
  int32_t sentinel_kinds[2] = {99, 99};
  uint32_t sentinel_compat = 0xDEADBEEFu;
  EXPECT_EQ(FLC_EnsembleClassifySpecs(
      "binary", "cpu", nullptr, 2, nullptr, bad_params, nullptr, nullptr,
      nullptr, sentinel_kinds, nullptr, &sentinel_compat), -1);
  EXPECT_EQ(sentinel_kinds[0], 99);
  EXPECT_EQ(sentinel_kinds[1], 99);
  EXPECT_EQ(sentinel_compat, 0xDEADBEEFu);

  // RFF width int32 overflow check + device_type=null fallback + post-transform oblique_n_num_cols.
  Json plan = CallPlanAutoGating(
      {
          {"task", Json("binary")},
          {"default_device_type", Json("cuda")},
          {"n_orig_num", Json(2)},
          {"rff_kernel", Json(1)},
          {"rff_n_features", Json(2147483647)},
          {"include_oblique", Json(true)},
          {"oblique_n_num_cols", Json(3)},
      },
      "[[\"device_type\", null]]");
  EXPECT_EQ(plan["rff_error_code"].int_value(), 3);
  EXPECT_EQ(plan["effective_device_type"].string_value(), "cuda");
  EXPECT_TRUE(plan["is_cuda_dev"].bool_value());
  EXPECT_TRUE(plan["apply_oblique"].bool_value());
}

TEST(EnsemblePlanner, NonL2BaseAndRegSqrtRouteToAltObjAndBoosterHasOutputTransform) {
  // Base objective=poisson and spec reg_sqrt=true must route to kSpecOutGroupAltObj (fold members),
  // whereas standard L2 regression stays in kSpecOutGroupNonLinear.
  const char* specs_plain[] = {"num_leaves=7", "reg_sqrt=true num_leaves=7", "objective=poisson num_leaves=7"};
  uint32_t sflags[3] = {};
  ASSERT_EQ(FLC_EnsembleClassifySpecs(
      "regression", "cpu", "objective=regression", 3, nullptr, specs_plain, nullptr, nullptr,
      nullptr, nullptr, sflags, nullptr), 0);
  EXPECT_NE(sflags[0] & Falcata::kSpecOutGroupNonLinear, 0u);
  EXPECT_EQ(sflags[0] & Falcata::kSpecOutGroupAltObj, 0u);
  EXPECT_NE(sflags[1] & Falcata::kSpecOutGroupAltObj, 0u);
  EXPECT_NE(sflags[2] & Falcata::kSpecOutGroupAltObj, 0u);

  uint32_t sflags_pois[3] = {};
  ASSERT_EQ(FLC_EnsembleClassifySpecs(
      "regression", "cpu", "objective=poisson", 3, nullptr, specs_plain, nullptr, nullptr,
      nullptr, nullptr, sflags_pois, nullptr), 0);
  for (int i = 0; i < 3; ++i) {
    EXPECT_NE(sflags_pois[i] & Falcata::kSpecOutGroupAltObj, 0u);
    EXPECT_EQ(sflags_pois[i] & Falcata::kSpecOutGroupNonLinear, 0u);
  }

  // Verify FLC_BoosterHasOutputTransform across identity and non-identity objectives.
  int out_flag = -1;
  EXPECT_EQ(FLC_BoosterHasOutputTransform(nullptr, &out_flag), -1);

  std::vector<float> X(64 * 2, 0.0f);
  std::vector<float> y_pos(64, 1.0f);
  std::vector<float> y_bin(64, 0.0f);
  for (int i = 0; i < 64; ++i) {
    X[i * 2 + 0] = static_cast<float>(i % 7) * 0.25f;
    X[i * 2 + 1] = static_cast<float>(i % 5) * 0.3f;
    y_pos[i] = 1.0f + static_cast<float>(i % 4);
    y_bin[i] = static_cast<float>(i % 2);
  }

  auto check_obj = [&](const char* params, const std::vector<float>& y, int expected) {
    DatasetHandle ds = nullptr;
    ASSERT_EQ(FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT32, 64, 2, 1, "verbose=-1", nullptr, &ds), 0);
    ASSERT_EQ(FLC_DatasetSetField(ds, "label", y.data(), 64, C_API_DTYPE_FLOAT32), 0);
    BoosterHandle bst = nullptr;
    ASSERT_EQ(FLC_BoosterCreate(ds, params, &bst), 0);
    int finished = 0;
    ASSERT_EQ(FLC_BoosterUpdateOneIter(bst, &finished), 0);
    EXPECT_EQ(FLC_BoosterHasOutputTransform(bst, nullptr), -1);
    int has_tf = -1;
    ASSERT_EQ(FLC_BoosterHasOutputTransform(bst, &has_tf), 0);
    EXPECT_EQ(has_tf, expected) << "params=" << params;
    FLC_BoosterFree(bst);
    FLC_DatasetFree(ds);
  };

  check_obj("objective=regression num_leaves=4 verbose=-1", y_pos, 0);
  check_obj("objective=huber num_leaves=4 verbose=-1", y_pos, 0);
  check_obj("objective=regression_l1 num_leaves=4 verbose=-1", y_pos, 0);
  check_obj("objective=regression reg_sqrt=true num_leaves=4 verbose=-1", y_pos, 1);
  check_obj("objective=poisson num_leaves=4 verbose=-1", y_pos, 1);
  check_obj("objective=gamma num_leaves=4 verbose=-1", y_pos, 1);
  check_obj("objective=tweedie num_leaves=4 verbose=-1", y_pos, 1);
  check_obj("objective=negative_binomial num_leaves=4 verbose=-1", y_pos, 1);
  check_obj("objective=binary num_leaves=4 verbose=-1", y_bin, 1);

  // era_corr and era_sharpe use identity ConvertOutput and must report 0 (not kHostOnly -> 1).
  std::vector<int32_t> eras(64, 0);
  for (int i = 0; i < 64; ++i) eras[i] = i / 16;
  for (const char* era_obj : {"objective=era_corr num_leaves=4 verbose=-1",
                              "objective=era_sharpe num_leaves=4 verbose=-1"}) {
    DatasetHandle ds = nullptr;
    ASSERT_EQ(FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT32, 64, 2, 1, "verbose=-1", nullptr, &ds), 0);
    ASSERT_EQ(FLC_DatasetSetField(ds, "label", y_pos.data(), 64, C_API_DTYPE_FLOAT32), 0);
    ASSERT_EQ(FLC_DatasetSetField(ds, "era", eras.data(), 64, C_API_DTYPE_INT32), 0);
    BoosterHandle bst = nullptr;
    ASSERT_EQ(FLC_BoosterCreate(ds, era_obj, &bst), 0);
    int finished = 0;
    ASSERT_EQ(FLC_BoosterUpdateOneIter(bst, &finished), 0);
    int has_tf = -1;
    ASSERT_EQ(FLC_BoosterHasOutputTransform(bst, &has_tf), 0);
    EXPECT_EQ(has_tf, 0) << "era_obj=" << era_obj;
    FLC_BoosterFree(bst);
    FLC_DatasetFree(ds);
  }
}
