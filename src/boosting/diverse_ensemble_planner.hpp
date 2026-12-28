/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_DIVERSE_ENSEMBLE_PLANNER_HPP_
#define FALCATA_SRC_BOOSTING_DIVERSE_ENSEMBLE_PLANNER_HPP_

#include <Falcata/c_api.h>

#include <cstdint>
#include <string>
#include <vector>

namespace Falcata {

// Per-spec input flag bits for FLC_EnsembleClassifySpecs.
inline constexpr uint32_t kSpecInOblique = C_API_ENSEMBLE_SPEC_IN_OBLIQUE;
inline constexpr uint32_t kSpecInHasRows = C_API_ENSEMBLE_SPEC_IN_HAS_ROWS;
inline constexpr uint32_t kSpecInTomek = C_API_ENSEMBLE_SPEC_IN_TOMEK;
inline constexpr uint32_t kSpecInSparsePruned = C_API_ENSEMBLE_SPEC_IN_SPARSE_PRUNED;
inline constexpr uint32_t kSpecInMaskInteractions = C_API_ENSEMBLE_SPEC_IN_MASK_INTERACTIONS;
inline constexpr uint32_t kSpecInHasTargetTransform = C_API_ENSEMBLE_SPEC_IN_HAS_TARGET_TRANSFORM;
inline constexpr uint32_t kSpecInLog1p = C_API_ENSEMBLE_SPEC_IN_LOG1P;
inline constexpr uint32_t kSpecInSignedMagnitude = C_API_ENSEMBLE_SPEC_IN_SIGNED_MAGNITUDE;

// Per-spec output classification flag bits for FLC_EnsembleClassifySpecs.
inline constexpr uint32_t kSpecOutIsLinear = C_API_ENSEMBLE_SPEC_OUT_IS_LINEAR;
inline constexpr uint32_t kSpecOutIsSparseOblique = C_API_ENSEMBLE_SPEC_OUT_IS_SPARSE_OBLIQUE;
inline constexpr uint32_t kSpecOutHasAltRegObj = C_API_ENSEMBLE_SPEC_OUT_HAS_ALT_REG_OBJ;
inline constexpr uint32_t kSpecOutLinearSplitGain = C_API_ENSEMBLE_SPEC_OUT_LINEAR_SPLIT_GAIN;
inline constexpr uint32_t kSpecOutIsOblivious = C_API_ENSEMBLE_SPEC_OUT_IS_OBLIVIOUS;
inline constexpr uint32_t kSpecOutHasRfBreimanLeaves = C_API_ENSEMBLE_SPEC_OUT_HAS_RF_BREIMAN_LEAVES;
inline constexpr uint32_t kSpecOutFilterGbdtPl = C_API_ENSEMBLE_SPEC_OUT_FILTER_GBDT_PL;
inline constexpr uint32_t kSpecOutFilterOblivious = C_API_ENSEMBLE_SPEC_OUT_FILTER_OBLIVIOUS;
inline constexpr uint32_t kSpecOutGroupLog1p = C_API_ENSEMBLE_SPEC_OUT_GROUP_LOG1P;
inline constexpr uint32_t kSpecOutGroupLinear = C_API_ENSEMBLE_SPEC_OUT_GROUP_LINEAR;
inline constexpr uint32_t kSpecOutGroupSparseOblique = C_API_ENSEMBLE_SPEC_OUT_GROUP_SPARSE_OBLIQUE;
inline constexpr uint32_t kSpecOutGroupAltObj = C_API_ENSEMBLE_SPEC_OUT_GROUP_ALT_OBJ;
inline constexpr uint32_t kSpecOutGroupNonLinear = C_API_ENSEMBLE_SPEC_OUT_GROUP_NON_LINEAR;
inline constexpr uint32_t kSpecOutSigmoidMismatch = C_API_ENSEMBLE_SPEC_OUT_SIGMOID_MISMATCH;
inline constexpr uint32_t kSpecOutLog1pInvalidRegSqrt = C_API_ENSEMBLE_SPEC_OUT_LOG1P_INVALID_REG_SQRT;
inline constexpr uint32_t kSpecOutLog1pInvalidObj = C_API_ENSEMBLE_SPEC_OUT_LOG1P_INVALID_OBJ;
inline constexpr uint32_t kSpecOutUnsupportedParam = C_API_ENSEMBLE_SPEC_OUT_UNSUPPORTED_PARAM;
inline constexpr uint32_t kSpecOutGroupTransformed = C_API_ENSEMBLE_SPEC_OUT_GROUP_TRANSFORMED;
inline constexpr uint32_t kSpecOutGroupSignedMagnitude = C_API_ENSEMBLE_SPEC_OUT_GROUP_SIGNED_MAGNITUDE;

// Base-params compatibility flag bits for FLC_EnsembleClassifySpecs.
inline constexpr uint32_t kCompatDisallowGbdtPl = C_API_ENSEMBLE_COMPAT_DISALLOW_GBDT_PL;
inline constexpr uint32_t kCompatDisallowSparseOblique = C_API_ENSEMBLE_COMPAT_DISALLOW_SPARSE_OBLIQUE;
inline constexpr uint32_t kCompatDisallowOblivious = C_API_ENSEMBLE_COMPAT_DISALLOW_OBLIVIOUS;
inline constexpr uint32_t kCompatHasMonotoneConstraints = C_API_ENSEMBLE_COMPAT_HAS_MONOTONE_CONSTRAINTS;
inline constexpr uint32_t kCompatHasFixedWidthParams = C_API_ENSEMBLE_COMPAT_HAS_FIXED_WIDTH_PARAMS;

// Boosting kind enum values returned by FLC_EnsembleClassifySpecs.
inline constexpr int32_t kBoostingKindGbdt = C_API_ENSEMBLE_BOOSTING_GBDT;
inline constexpr int32_t kBoostingKindDart = C_API_ENSEMBLE_BOOSTING_DART;
inline constexpr int32_t kBoostingKindRf = C_API_ENSEMBLE_BOOSTING_RF;
inline constexpr int32_t kBoostingKindGoss = C_API_ENSEMBLE_BOOSTING_GOSS;
inline constexpr int32_t kBoostingKindOther = C_API_ENSEMBLE_BOOSTING_OTHER;

// Per-spec mask flag bits for FLC_EnsembleBuildSpecFeatureMasks.
inline constexpr uint32_t kMaskIsOblique = C_API_ENSEMBLE_MASK_IS_OBLIQUE;
inline constexpr uint32_t kMaskIsSparsePruned = C_API_ENSEMBLE_MASK_IS_SPARSE_PRUNED;
inline constexpr uint32_t kMaskIsNoInteraction = C_API_ENSEMBLE_MASK_IS_NO_INTERACTION;
inline constexpr uint32_t kMaskIsSparseOblique = C_API_ENSEMBLE_MASK_IS_SPARSE_OBLIQUE;
inline constexpr uint32_t kMaskIsLinear = C_API_ENSEMBLE_MASK_IS_LINEAR;
inline constexpr uint32_t kMaskIsLog1p = C_API_ENSEMBLE_MASK_IS_LOG1P;
inline constexpr uint32_t kMaskIncludeCtr = C_API_ENSEMBLE_MASK_INCLUDE_CTR;
inline constexpr uint32_t kMaskIncludeFp = C_API_ENSEMBLE_MASK_INCLUDE_FP;
inline constexpr uint32_t kMaskIncludeNa = C_API_ENSEMBLE_MASK_INCLUDE_NA;

struct EnsembleAutoGatingRequest {
  std::string task = "binary";
  std::string preset = "standard";
  std::string default_device_type = "cpu";
  int64_t n_rows = 0;
  int n_raw_features = 0;
  int num_class = 1;
  int nfold = 5;
  int64_t min_class_count = 0;
  double minority_rate = -1.0;  // < 0 means unavailable / None
  double imbalance_threshold = 0.2;
  double na_rate = 0.0;
  int n_orig_num = 0;
  int n_cat = 0;                // post-promotion multi-level categoricals
  int n_promoted_bin = 0;       // promoted binary categoricals
  std::vector<int32_t> ctr_cat_cards;
  int n_fp_num = -1;            // < 0 defaults to n_orig_num
  int n_fp_cont_num = -1;       // < 0 defaults to max(0, n_orig_num - n_promoted_bin)

  bool is_sparse = false;
  bool has_inf = false;
  bool has_custom_specs = false;
  bool has_compression = false;
  bool small_n_scaling = true;
  bool include_oblique = true;
  bool reg_rec_huber = false;
  bool reg_rec_log1p = false;
  double reg_y_min = 0.0;

  // Tri-state flags: -1 = auto, 0 = false, 1 = true
  int imbalance = -1;
  int skewed_target = -1;
  int include_linear_trees = -1;
  int include_sparse_oblique = -1;
  int cat_ctr = -1;
  int cat_ctr_rsfc = -1;
  int cat_ctr_nested = -1;
  int feature_interactions = -1;
  int groupby_aggs = -1;
  int freq_encoding = -1;
  int row_stats = -1;
  int sparse_svd = -1;
  int missing_summary = -1;
  int sparse_pruning = -1;
  int rff_kernel = -1;
  int neural_tabular = -1;

  int sparse_svd_rank = 16;
  int cat_high_card_threshold = 32;
  double sparse_missing_threshold = 0.95;
  double sparse_gain_threshold = 0.5;
  int rff_n_features = 128;
  std::vector<double> oblique_densities;
  int oblique_n_num_cols = -1;  // < 0 defaults to n_orig_num
};

struct EnsembleAutoGatingPlan {
  // Imbalance & tail bin
  bool imbalance_applied = false;
  double effective_tail_bin_fraction = -1.0;

  // Base-params derived flags & compatibility
  std::string effective_device_type = "cpu";
  bool is_cuda_dev = false;
  bool has_fixed_width_params = false;
  bool base_linear_tree = false;
  bool base_has_missing_value_policy = false;
  bool base_has_min_sum_hessian_in_leaf = false;
  bool base_has_max_cat_bins = false;
  bool base_has_max_bin = false;
  bool base_has_tail_bin_fraction = false;
  bool base_split_axis_is_sparse_oblique = false;
  bool use_small_n = false;
  bool reg_l2_ok = false;
  bool lin_compat_ok = false;
  bool disallow_gbdt_pl = false;
  bool disallow_sparse_oblique = false;
  bool disallow_oblivious = false;
  bool strip_rf_breiman_leaves = false;

  // Upfront RFF & NeuralTabular objective / feasibility checks
  bool rff_obj_ok = false;
  int rff_error_code = 0;     // 0=ok, 1=bad_obj, 2=sparse, 3=width>4096
  int neural_error_code = 0;  // 0=ok, 1=bad_obj, 2=sparse_or_no_features

  // Skewed regression gating
  int skew_error_code = 0;    // 0=ok, 1=skewed_target=True requires identity-scale L2 without reg_sqrt
  bool apply_skewed_regression = false;
  bool want_huber = false;
  bool want_log1p = false;

  // Linear trees & sparse oblique gating
  bool apply_linear_trees = false;
  int sparse_oblique_error_code = 0;  // 0=ok, 1=has_cats, 2=is_sparse, 3=has_inf, 4=disallow_base_params
  bool apply_sparse_oblique = false;

  // CatCTR & RSFC gating
  int cat_ctr_error_code = 0;  // 0=ok, 1=multiclass num_class > 64
  bool should_apply_cat_ctr = false;
  bool apply_cat_ctr = false;
  bool apply_cat_ctr_rsfc = false;
  int eff_max_rsfc = 0;
  double eff_rsfc_min_gain = 0.025;
  int effective_cat_high_card_threshold = 0;

  // FeaturePool gating
  int fp_error_code = 0;  // 0=ok, 1=multiclass num_class > 1024
  bool apply_feature_pool = false;
  bool use_fi = false;
  bool use_gb = false;
  bool use_freq = false;
  bool use_row_stats = false;
  bool use_sparse_svd = false;
  int eff_max_inter = 0;
  int eff_max_gb = 0;
  bool eff_low_card_gb = false;
  int eff_max_freq = 0;
  int eff_min_freq_card = 2;
  int eff_row_stats = 0;
  int eff_svd_rank = 0;
  double eff_min_inter_gain = 0.015;

  // Oblique gating & densities
  bool apply_oblique = false;
  bool oblique_uses_orig_num = false;
  bool expect_nested_ctr_ob_policy = false;
  std::vector<double> oblique_densities;

  // NA-summary gating
  bool apply_na_summary = false;
  int na_summary_blocks = 0;

  // Sparse pruning gain threshold
  double effective_sparse_gain_threshold = 1.0;
};

/*! \brief Clamp and deduplicate oblique projection densities to [1.0, n_num_cols]. */
std::vector<double> ResolveObliqueDensities(const std::vector<double>& densities, int n_num_cols);

/*! \brief Compute the complete DiverseEnsemble auto-gating plan from typed request + base_params. */
EnsembleAutoGatingPlan PlanEnsembleAutoGating(const EnsembleAutoGatingRequest& req,
                                              const char* base_params_str);

/*! \brief Parse a JSON request object, run PlanEnsembleAutoGating, and serialize the plan to JSON. */
std::string PlanEnsembleAutoGatingJSON(const char* request_json, const char* base_params_str);

/*! \brief Classify a batch of candidate specs against base_params and task. */
void ClassifyEnsembleSpecs(
    const char* task,
    const char* default_device_type,
    const char* base_params_str,
    int num_specs,
    const char* const* spec_names,
    const char* const* spec_params_strs,
    const int32_t* explicit_archetypes,
    const uint32_t* spec_input_flags,
    int32_t* out_archetype_ids,
    int32_t* out_boosting_kinds,
    uint32_t* out_spec_flags,
    uint32_t* out_compat_flags);

/*! \brief Build the unified [num_specs x n_total_cols] int8_t feature mask matrix. */
void BuildEnsembleSpecFeatureMasks(
    int n_raw,
    int n_after_ctr,
    int n_after_fp_inter,
    int n_after_fp,
    int n_after_oblique,
    int n_total_cols,
    const int8_t* sparse_mask,
    int sparse_mask_len,
    bool oblique_uses_orig_num,
    int fp_num_groupby,
    int fp_groupby_stride,
    int num_specs,
    const uint32_t* spec_mask_flags,
    int8_t* out_masks,
    int* out_any_masked);

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_DIVERSE_ENSEMBLE_PLANNER_HPP_
