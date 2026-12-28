/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_ENSEMBLE_ORCHESTRATOR_HPP_
#define FALCATA_SRC_BOOSTING_ENSEMBLE_ORCHESTRATOR_HPP_

#include <Falcata/boosting.h>
#include <Falcata/dataset.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <Falcata/utils/row_mult.hpp>

#include "ensemble_target_transform.hpp"

namespace Falcata {

struct FoldRowOptions;

/*! \brief Seed derivation strategy matching DiverseEnsemble's family group callers. */
enum class EnsembleOrchestratorSeedMode : int {
  kBatched = 0,        // seed + offset + rep*10007 + si*100 + f; setdefault bagging/extra/ff/(drop)
  kMulticlass = 1,     // seed + offset + rep*10007 + si*1009 + f*31; setdefault seed
  kFoldMembers = 2,    // seed + offset + rep*10007 + si*100 + f; overwrite seed
  kSparseOblique = 3,  // seed + offset + rep*10007 + si*100 + f; overwrite seed & sparse_oblique_seed
};

/*! \brief Per-family specification for repeated-CV group training. */
struct GroupFamilySpec {
  std::string param_override;
  int spec_index = 0;
  int num_iterations = -1;         // <= 0 inherits default_num_iterations
  int early_stopping_rounds = -1;  // < 0 inherits default_early_stopping_rounds
  int32_t archetype_id = 0;
  bool is_deferred = false;
  RowMultPolicy row_policy = RowMultPolicy::kAll;
  double row_param = 1.0;
  bool row_stochastic = true;
  bool apply_base_row_mult = false;
  int valid_metric_kind = -1;  // < 0 inherits resolved default metric kind
  std::vector<uint8_t> allowed_features;
};

/*! \brief Group-level repeated-CV training configuration. */
struct GroupTrainConfig {
  std::string base_parameters;
  int nfold = 5;
  int n_repeats = 1;
  int batch_mode = 0;  // 0 = all_at_once, 1 = by_family
  bool is_cuda = false;
  bool use_fold_members = false;
  int num_class = 1;
  int default_num_iterations = 100;
  int default_early_stopping_rounds = 0;
  int seed = 42;
  int base_seed_offset = 0;
  EnsembleOrchestratorSeedMode seed_mode = EnsembleOrchestratorSeedMode::kBatched;
  double time_limit_sec = 0.0;
  double min_repeat_remaining_sec = 1.0;
  bool apply_duan_smearing = false;
  // Original-scale targets [num_data]. When set, the Dataset holds a transformed target: OOF
  // predictions are calibrated against these values and the calibration is folded into the trees.
  const double* calibration_target = nullptr;
  /*! \brief Optional training rows and weight factors for fold members; null trains on every row outside the fold */
  const FoldRowOptions* fold_row_options = nullptr;
};

/*! \brief Accumulated per-family training diagnostics across completed repeats. */
struct GroupFamilyStats {
  double train_s = 0.0;
  int64_t trees_trained = 0;
  int64_t effective_trees = 0;
  double peak_vram_mb = 0.0;
};

/*! \brief Per-repeat CV-clean Duan smearing parameters for log1p regression inversion. */
struct DuanSmearingEntry {
  double global_smearing = 1.0;
  double z_min_clamp = 0.0;
  double z_max_clamp = 80.0;
};

/*! \brief Output of TrainEnsembleGroup. */
struct GroupTrainResult {
  std::vector<std::vector<std::unique_ptr<Boosting>>> family_models;
  std::vector<std::vector<int>> family_best_iterations;
  std::vector<std::vector<int>> family_member_trees_trained;
  std::vector<double> oof_predictions;  // row-major [num_data, num_families, num_class]
  std::vector<GroupFamilyStats> family_stats;
  std::vector<std::vector<DuanSmearingEntry>> duan_params;
  std::vector<std::vector<TargetCalibration>> target_calibrations;  // [family][valid repeat]
  int completed_reps = 0;
  bool time_limit_reached = false;
  double batch_wall_s = 0.0;
};

/*! \brief Configuration for Stage-1 successive-halving pilot screening. */
struct Stage1HalvingConfig {
  GroupTrainConfig train_cfg;
  int stage1_rounds = 200;
  int stage1_early_stopping = 25;
  int stage1_metric_kind = 0;
  double sigmoid = 1.0;
  int top_k = 8;
  int min_per_archetype = 1;
  int num_threads = 0;
};

/*! \brief Output of RunEnsembleStage1Halving. */
struct Stage1HalvingResult {
  std::vector<double> pilot_losses;
  std::vector<int32_t> selected_indices;
  double wall_s = 0.0;
  bool time_limit_reached = false;
};

/*!
 * \brief Execute repeated-CV tree training for a homogeneous group of families natively in C++/CUDA.
 *
 * Dispatches to CUDAEnsembleTrainer::TrainMultiGPU (when is_cuda; an error without a usable CUDA device),
 * TrainEnsembleCPU (when !is_cuda), or TrainEnsembleFoldMembers (when use_fold_members is true),
 * handling archetype interleaving under time limits, LPT bucketed packing when unlimited,
 * optional nested per-fold Datasets, per-repeat Tomek masks, optional CV-clean Duan smearing,
 * float64 OOF averaging across completed repeats, and abort-incomplete-repeat semantics.
 */
GroupTrainResult TrainEnsembleGroup(
    const Dataset* train_data,
    const std::vector<const Dataset*>& nested_fold_datasets,
    const std::vector<uint8_t>& repeat_use_nested,
    const std::vector<GroupFamilySpec>& families,
    const uint8_t* repeated_fold_ids,
    int64_t num_data,
    const uint8_t* tomek_keep,
    const uint8_t* tomek_exempt,
    int num_tomek_masks,
    const float* tomek_x,
    int32_t tomek_num_features,
    int tomek_device_type,
    const double* y_log,
    const GroupTrainConfig& cfg);

/*!
 * \brief TrainEnsembleGroup for families that each may fit a transformed regression target.
 *
 * Families are trained together when they share a transform. For each distinct transform the labels
 * of the Datasets are replaced for the duration of the call and always restored, so the Datasets
 * must not be used by another thread meanwhile. OOF predictions and the returned models are in
 * original target units: see GroupTrainConfig::calibration_target. The remaining time budget is
 * split evenly over the transforms that are still to be trained.
 *
 * A kClipExcess family trains two models per fold, on the clipped target and on the excess. Each pair is
 * returned as one model with the trees of both, so it needs no calibration (its line is 1, 0), and its
 * training time and tree counts cover both.
 */
GroupTrainResult TrainTransformedEnsembleGroup(
    Dataset* train_data,
    const std::vector<Dataset*>& nested_fold_datasets,
    const std::vector<uint8_t>& repeat_use_nested,
    const std::vector<GroupFamilySpec>& families,
    const std::vector<EnsembleTargetTransform>& transforms,
    const uint8_t* repeated_fold_ids,
    int64_t num_data,
    const GroupTrainConfig& cfg);

/*!
 * \brief Run Stage-1 successive-halving pilot training, OOF scoring, and diverse top-K selection.
 */
Stage1HalvingResult RunEnsembleStage1Halving(
    const Dataset* train_data,
    const std::vector<const Dataset*>& nested_fold_datasets,
    const std::vector<GroupFamilySpec>& families,
    const uint8_t* fold_ids,
    int64_t num_data,
    const double* y_true,
    const uint8_t* tomek_keep,
    const uint8_t* tomek_exempt,
    const Stage1HalvingConfig& cfg);

/*!
 * \brief Filter incomplete, zero-tree, imbalanced-fold, or non-finite-OOF families and compact OOF.
 *
 * Supports both scalar [n_rows, n_families] (num_classes == 1) and multiclass
 * [n_rows, n_families, num_classes] (num_classes >= 2) row-major float64 OOF tensors.
 * When out_oof_compacted != nullptr, compacts the surviving columns; supports both
 * out-of-place (non-overlapping) and in-place (out_oof_compacted == oof_raw) compaction.
 */
void PruneIncompleteEnsembleFamilies(
    const double* oof_raw,
    int64_t n_rows,
    int n_families,
    int num_classes,
    int nfold,
    const uint8_t* is_non_tree,
    const int* family_booster_offsets,
    const int* booster_tree_counts,
    double min_median_ratio,
    int num_threads,
    int32_t* out_kept_indices,
    int* out_num_kept,
    double* out_oof_compacted);

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_ENSEMBLE_ORCHESTRATOR_HPP_
