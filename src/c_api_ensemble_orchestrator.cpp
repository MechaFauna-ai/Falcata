/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>

#include <Falcata/boosting.h>
#include <Falcata/dataset.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "boosting/ensemble_orchestrator.hpp"
#include "boosting/ensemble_train_cv.hpp"
#include "boosting/signed_magnitude.hpp"
#include "c_api_booster_internal.hpp"
#include "c_api_internal.hpp"

using Falcata::Booster;
using Falcata::Dataset;
using Falcata::FLC_APIHandleException;
using Falcata::Log;

namespace {

std::vector<Falcata::GroupFamilySpec> BuildFamilySpecsFromCArgs(
    const Dataset* ds,
    int num_families,
    const char* const* family_param_overrides,
    const int* family_spec_indices,
    const int* family_num_iterations,
    const int* family_early_stopping_rounds,
    const int32_t* family_archetype_ids,
    const uint8_t* family_is_deferred,
    const int* family_row_policies,
    const double* family_row_params,
    const int* family_row_stochastic,
    const uint8_t* family_apply_base_row_mult,
    const int* family_valid_metric_kinds,
    const uint8_t* family_feature_masks,
    int mask_cols,
    const char* caller) {
  const int num_total_features = ds->num_total_features();
  if (family_feature_masks != nullptr && mask_cols != num_total_features) {
    Log::Fatal("%s: mask_cols (%d) != num_total_features (%d)", caller, mask_cols, num_total_features);
  }
  std::vector<Falcata::GroupFamilySpec> specs(static_cast<size_t>(num_families));
  for (int p = 0; p < num_families; ++p) {
    auto& sp = specs[static_cast<size_t>(p)];
    if (family_param_overrides != nullptr && family_param_overrides[p] != nullptr) {
      sp.param_override = std::string(family_param_overrides[p]);
    }
    sp.spec_index = (family_spec_indices != nullptr) ? family_spec_indices[p] : p;
    if (family_num_iterations != nullptr) sp.num_iterations = family_num_iterations[p];
    if (family_early_stopping_rounds != nullptr) sp.early_stopping_rounds = family_early_stopping_rounds[p];
    if (family_archetype_ids != nullptr) sp.archetype_id = family_archetype_ids[p];
    if (family_is_deferred != nullptr) sp.is_deferred = (family_is_deferred[p] != 0u);
    if (family_row_policies != nullptr) {
      const int rp = family_row_policies[p];
      if (rp < 0 || rp > static_cast<int>(Falcata::RowMultPolicy::kBalancedRUSDynamic)) {
        Log::Fatal("%s: family %d has invalid row_policy %d", caller, p, rp);
      }
      sp.row_policy = static_cast<Falcata::RowMultPolicy>(rp);
    }
    if (family_row_params != nullptr) sp.row_param = family_row_params[p];
    if (family_row_stochastic != nullptr) sp.row_stochastic = (family_row_stochastic[p] != 0);
    if (family_apply_base_row_mult != nullptr) sp.apply_base_row_mult = (family_apply_base_row_mult[p] != 0u);
    if (family_valid_metric_kinds != nullptr) sp.valid_metric_kind = family_valid_metric_kinds[p];
    if (family_feature_masks != nullptr && num_total_features > 0) {
      const uint8_t* row =
          family_feature_masks + static_cast<size_t>(p) * static_cast<size_t>(num_total_features);
      sp.allowed_features.assign(row, row + num_total_features);
    }
  }
  return specs;
}

}  // namespace

int FLC_EnsembleTrainGroup(
    DatasetHandle train_data,
    const DatasetHandle* nested_fold_datasets,
    int num_nested_fold_datasets,
    const uint8_t* repeat_use_nested,
    const char* base_parameters,
    int num_families,
    const char* const* family_param_overrides,
    const int* family_spec_indices,
    const int* family_num_iterations,
    const int* family_early_stopping_rounds,
    const int32_t* family_archetype_ids,
    const uint8_t* family_is_deferred,
    const int* family_row_policies,
    const double* family_row_params,
    const int* family_row_stochastic,
    const uint8_t* family_apply_base_row_mult,
    const int* family_valid_metric_kinds,
    const uint8_t* family_feature_masks,
    int mask_cols,
    int nfold,
    int n_repeats,
    const uint8_t* repeated_fold_ids,
    int64_t num_data,
    const uint8_t* tomek_keep,
    const uint8_t* tomek_exempt,
    int num_tomek_masks,
    const float* tomek_x,
    int32_t tomek_num_features,
    int tomek_device_type,
    int batch_mode,
    int is_cuda,
    int use_fold_members,
    int num_class,
    int default_num_iterations,
    int default_early_stopping_rounds,
    int seed,
    int base_seed_offset,
    int seed_mode,
    double time_limit_sec,
    double min_repeat_remaining_sec,
    int apply_duan_smearing,
    const double* y_log,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_family_num_boosters,
    double* out_oof_preds,
    int64_t out_oof_preds_cap,
    int* out_completed_reps,
    int* out_time_limit_reached,
    double* out_family_train_s,
    int64_t* out_family_trees_trained,
    int64_t* out_family_effective_trees,
    double* out_family_peak_vram_mb,
    double* out_batch_wall_s,
    double* out_duan_params,
    int* out_duan_counts) {
  return FLC_EnsembleTrainGroupEx(
      train_data, nested_fold_datasets, num_nested_fold_datasets, repeat_use_nested, base_parameters,
      num_families, family_param_overrides, family_spec_indices, family_num_iterations,
      family_early_stopping_rounds, family_archetype_ids, family_is_deferred, family_row_policies,
      family_row_params, family_row_stochastic, family_apply_base_row_mult, family_valid_metric_kinds,
      family_feature_masks, mask_cols, nfold, n_repeats, repeated_fold_ids, num_data, tomek_keep,
      tomek_exempt, num_tomek_masks, tomek_x, tomek_num_features, tomek_device_type, batch_mode, is_cuda,
      use_fold_members, num_class, default_num_iterations, default_early_stopping_rounds, seed,
      base_seed_offset, seed_mode, time_limit_sec, min_repeat_remaining_sec, apply_duan_smearing, y_log,
      out_boosters, out_best_iterations, out_family_num_boosters, out_oof_preds, out_oof_preds_cap,
      out_completed_reps, out_time_limit_reached, out_family_train_s, out_family_trees_trained,
      out_family_effective_trees, out_family_peak_vram_mb, out_batch_wall_s, out_duan_params,
      out_duan_counts,
      /*family_target_transforms=*/nullptr, /*family_target_transform_params=*/nullptr,
      /*out_target_calibrations=*/nullptr);
}

int FLC_EnsembleTrainGroupEx(
    DatasetHandle train_data,
    const DatasetHandle* nested_fold_datasets,
    int num_nested_fold_datasets,
    const uint8_t* repeat_use_nested,
    const char* base_parameters,
    int num_families,
    const char* const* family_param_overrides,
    const int* family_spec_indices,
    const int* family_num_iterations,
    const int* family_early_stopping_rounds,
    const int32_t* family_archetype_ids,
    const uint8_t* family_is_deferred,
    const int* family_row_policies,
    const double* family_row_params,
    const int* family_row_stochastic,
    const uint8_t* family_apply_base_row_mult,
    const int* family_valid_metric_kinds,
    const uint8_t* family_feature_masks,
    int mask_cols,
    int nfold,
    int n_repeats,
    const uint8_t* repeated_fold_ids,
    int64_t num_data,
    const uint8_t* tomek_keep,
    const uint8_t* tomek_exempt,
    int num_tomek_masks,
    const float* tomek_x,
    int32_t tomek_num_features,
    int tomek_device_type,
    int batch_mode,
    int is_cuda,
    int use_fold_members,
    int num_class,
    int default_num_iterations,
    int default_early_stopping_rounds,
    int seed,
    int base_seed_offset,
    int seed_mode,
    double time_limit_sec,
    double min_repeat_remaining_sec,
    int apply_duan_smearing,
    const double* y_log,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_family_num_boosters,
    double* out_oof_preds,
    int64_t out_oof_preds_cap,
    int* out_completed_reps,
    int* out_time_limit_reached,
    double* out_family_train_s,
    int64_t* out_family_trees_trained,
    int64_t* out_family_effective_trees,
    double* out_family_peak_vram_mb,
    double* out_batch_wall_s,
    double* out_duan_params,
    int* out_duan_counts,
    const char* const* family_target_transforms,
    const double* family_target_transform_params,
    double* out_target_calibrations) {
  return FLC_EnsembleTrainGroupEx2(
      train_data, nested_fold_datasets, num_nested_fold_datasets, repeat_use_nested, base_parameters,
      num_families, family_param_overrides, family_spec_indices, family_num_iterations,
      family_early_stopping_rounds, family_archetype_ids, family_is_deferred, family_row_policies,
      family_row_params, family_row_stochastic, family_apply_base_row_mult, family_valid_metric_kinds,
      family_feature_masks, mask_cols, nfold, n_repeats, repeated_fold_ids, num_data, tomek_keep,
      tomek_exempt, num_tomek_masks, tomek_x, tomek_num_features, tomek_device_type, batch_mode, is_cuda,
      use_fold_members, num_class, default_num_iterations, default_early_stopping_rounds, seed,
      base_seed_offset, seed_mode, time_limit_sec, min_repeat_remaining_sec, apply_duan_smearing, y_log,
      out_boosters, out_best_iterations, out_family_num_boosters, out_oof_preds, out_oof_preds_cap,
      out_completed_reps, out_time_limit_reached, out_family_train_s, out_family_trees_trained,
      out_family_effective_trees, out_family_peak_vram_mb, out_batch_wall_s, out_duan_params,
      out_duan_counts, family_target_transforms, family_target_transform_params, out_target_calibrations,
      /*out_member_trees_trained=*/nullptr);
}

int FLC_EnsembleTrainGroupEx2(
    DatasetHandle train_data,
    const DatasetHandle* nested_fold_datasets,
    int num_nested_fold_datasets,
    const uint8_t* repeat_use_nested,
    const char* base_parameters,
    int num_families,
    const char* const* family_param_overrides,
    const int* family_spec_indices,
    const int* family_num_iterations,
    const int* family_early_stopping_rounds,
    const int32_t* family_archetype_ids,
    const uint8_t* family_is_deferred,
    const int* family_row_policies,
    const double* family_row_params,
    const int* family_row_stochastic,
    const uint8_t* family_apply_base_row_mult,
    const int* family_valid_metric_kinds,
    const uint8_t* family_feature_masks,
    int mask_cols,
    int nfold,
    int n_repeats,
    const uint8_t* repeated_fold_ids,
    int64_t num_data,
    const uint8_t* tomek_keep,
    const uint8_t* tomek_exempt,
    int num_tomek_masks,
    const float* tomek_x,
    int32_t tomek_num_features,
    int tomek_device_type,
    int batch_mode,
    int is_cuda,
    int use_fold_members,
    int num_class,
    int default_num_iterations,
    int default_early_stopping_rounds,
    int seed,
    int base_seed_offset,
    int seed_mode,
    double time_limit_sec,
    double min_repeat_remaining_sec,
    int apply_duan_smearing,
    const double* y_log,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_family_num_boosters,
    double* out_oof_preds,
    int64_t out_oof_preds_cap,
    int* out_completed_reps,
    int* out_time_limit_reached,
    double* out_family_train_s,
    int64_t* out_family_trees_trained,
    int64_t* out_family_effective_trees,
    double* out_family_peak_vram_mb,
    double* out_batch_wall_s,
    double* out_duan_params,
    int* out_duan_counts,
    const char* const* family_target_transforms,
    const double* family_target_transform_params,
    double* out_target_calibrations,
    int* out_member_trees_trained) {
  API_BEGIN();
  CHECK_NOTNULL(train_data);
  CHECK_NOTNULL(out_boosters);
  if (num_families <= 0) {
    Log::Fatal("FLC_EnsembleTrainGroup: num_families must be > 0, got %d", num_families);
  }
  if (nfold < 2 || nfold > 256) {
    Log::Fatal("FLC_EnsembleTrainGroup: nfold must be in [2, 256], got %d", nfold);
  }
  if (n_repeats < 1) {
    Log::Fatal("FLC_EnsembleTrainGroup: n_repeats must be >= 1, got %d", n_repeats);
  }
  if (seed_mode < 0 || seed_mode > 3) {
    Log::Fatal("FLC_EnsembleTrainGroup: invalid seed_mode %d (expected 0..3)", seed_mode);
  }
  if (num_nested_fold_datasets < 0) {
    Log::Fatal("FLC_EnsembleTrainGroup: num_nested_fold_datasets must be >= 0, got %d", num_nested_fold_datasets);
  }
  if (num_nested_fold_datasets > 0 && nested_fold_datasets == nullptr) {
    Log::Fatal("FLC_EnsembleTrainGroup: nested_fold_datasets is null but num_nested_fold_datasets=%d",
               num_nested_fold_datasets);
  }

  Dataset* ds = reinterpret_cast<Dataset*>(train_data);
  // Pre-validate output buffer capacities and overflow before training.
  const size_t max_slots_limit = std::numeric_limits<size_t>::max() / sizeof(BoosterHandle);
  const size_t nfam_s = static_cast<size_t>(num_families);
  const size_t nrep_s = static_cast<size_t>(n_repeats);
  const size_t nfold_s = static_cast<size_t>(nfold);
  if (nrep_s > max_slots_limit / nfold_s || nfam_s > max_slots_limit / (nrep_s * nfold_s)) {
    Log::Fatal("FLC_EnsembleTrainGroup: booster slot count %d * %d * %d overflows",
               num_families, n_repeats, nfold);
  }
  const size_t per_fam_stride = nrep_s * nfold_s;
  const size_t total_slots = nfam_s * per_fam_stride;

  const size_t req_oof = Falcata::CheckedEnsembleOOFElements(
      ds->num_data(), num_families, std::max(1, num_class), "FLC_EnsembleTrainGroup");
  if (out_oof_preds != nullptr) {
    if (out_oof_preds_cap < 0 || static_cast<size_t>(out_oof_preds_cap) < req_oof) {
      Log::Fatal("FLC_EnsembleTrainGroup: out_oof_preds_cap (%" PRId64 ") < required (%zu)",
                 out_oof_preds_cap, req_oof);
    }
  }

  std::vector<Dataset*> nested_ds;
  if (num_nested_fold_datasets > 0) {
    nested_ds.reserve(static_cast<size_t>(num_nested_fold_datasets));
    for (int f = 0; f < num_nested_fold_datasets; ++f) {
      CHECK_NOTNULL(nested_fold_datasets[f]);
      nested_ds.push_back(reinterpret_cast<Dataset*>(nested_fold_datasets[f]));
    }
  }
  std::vector<uint8_t> rep_nested_vec;
  if (repeat_use_nested != nullptr && !nested_ds.empty()) {
    rep_nested_vec.assign(repeat_use_nested, repeat_use_nested + n_repeats);
  }

  std::vector<Falcata::GroupFamilySpec> families = BuildFamilySpecsFromCArgs(
      ds, num_families, family_param_overrides, family_spec_indices, family_num_iterations,
      family_early_stopping_rounds, family_archetype_ids, family_is_deferred,
      family_row_policies, family_row_params, family_row_stochastic,
      family_apply_base_row_mult, family_valid_metric_kinds, family_feature_masks,
      mask_cols, "FLC_EnsembleTrainGroup");

  Falcata::GroupTrainConfig cfg;
  cfg.base_parameters = (base_parameters != nullptr) ? std::string(base_parameters) : std::string();
  cfg.nfold = nfold;
  cfg.n_repeats = n_repeats;
  cfg.batch_mode = batch_mode;
  cfg.is_cuda = (is_cuda != 0);
  cfg.use_fold_members = (use_fold_members != 0);
  cfg.num_class = num_class;
  cfg.default_num_iterations = default_num_iterations;
  cfg.default_early_stopping_rounds = default_early_stopping_rounds;
  cfg.seed = seed;
  cfg.base_seed_offset = base_seed_offset;
  cfg.seed_mode = static_cast<Falcata::EnsembleOrchestratorSeedMode>(seed_mode);
  cfg.time_limit_sec = time_limit_sec;
  cfg.min_repeat_remaining_sec = min_repeat_remaining_sec;
  cfg.apply_duan_smearing = (apply_duan_smearing != 0);

  std::vector<Falcata::EnsembleTargetTransform> transforms(nfam_s);
  bool any_transform = false;
  for (size_t p = 0; p < nfam_s && family_target_transforms != nullptr; ++p) {
    const char* name = family_target_transforms[p];
    if (name == nullptr || name[0] == '\0') continue;
    const double* params = (family_target_transform_params != nullptr) ? family_target_transform_params + 2 * p : nullptr;
    transforms[p] = Falcata::EnsembleTargetTransform::Parse(name, params, Falcata::EnsembleTargetTransform::NumParams(name));
    any_transform = any_transform || transforms[p].kind != Falcata::EnsembleTargetTransform::Kind::kNone;
  }
  if (any_transform && (cfg.apply_duan_smearing || tomek_keep != nullptr || tomek_x != nullptr)) {
    Log::Fatal("FLC_EnsembleTrainGroupEx: target transforms do not support Duan smearing or Tomek masks");
  }

  Falcata::GroupTrainResult res =
      any_transform
          ? Falcata::TrainTransformedEnsembleGroup(ds, nested_ds, rep_nested_vec, families, transforms,
                                                   repeated_fold_ids, num_data, cfg)
          : Falcata::TrainEnsembleGroup(
                ds, std::vector<const Dataset*>(nested_ds.begin(), nested_ds.end()), rep_nested_vec, families,
                repeated_fold_ids, num_data, tomek_keep, tomek_exempt, num_tomek_masks, tomek_x, tomek_num_features,
                tomek_device_type, y_log, cfg);

  // Wrap every Boosting into a Booster under RAII BEFORE releasing any handle to caller.
  std::vector<std::unique_ptr<Booster>> wrapped(total_slots);
  for (size_t p = 0; p < nfam_s; ++p) {
    auto& fms = res.family_models[p];
    if (fms.size() > per_fam_stride) {
      Log::Fatal("FLC_EnsembleTrainGroup: internal error, family %zu produced %zu boosters > stride %zu",
                 p, fms.size(), per_fam_stride);
    }
    if (out_member_trees_trained != nullptr && res.family_member_trees_trained[p].size() != fms.size()) {
      Log::Fatal("FLC_EnsembleTrainGroup: internal error, family %zu member tree count size (%zu) != boosters (%zu)",
                 p, res.family_member_trees_trained[p].size(), fms.size());
    }
    for (size_t k = 0; k < fms.size(); ++k) {
      wrapped[p * per_fam_stride + k].reset(new Booster(std::move(fms[k])));
    }
  }

  // No-throw commit phase: copy outputs and release BoosterHandles.
  std::memset(out_boosters, 0, total_slots * sizeof(BoosterHandle));
  if (out_best_iterations != nullptr) {
    std::memset(out_best_iterations, 0, total_slots * sizeof(int));
  }
  if (out_member_trees_trained != nullptr) {
    std::memset(out_member_trees_trained, 0, total_slots * sizeof(int));
  }
  for (size_t p = 0; p < nfam_s; ++p) {
    const size_t cnt = res.family_models[p].size();
    if (out_family_num_boosters != nullptr) {
      out_family_num_boosters[p] = static_cast<int>(cnt);
    }
    for (size_t k = 0; k < cnt; ++k) {
      const size_t slot = p * per_fam_stride + k;
      out_boosters[slot] = wrapped[slot].release();
      if (out_best_iterations != nullptr) {
        out_best_iterations[slot] = res.family_best_iterations[p][k];
      }
      if (out_member_trees_trained != nullptr) {
        out_member_trees_trained[slot] = res.family_member_trees_trained[p][k];
      }
    }
    if (out_family_train_s != nullptr) out_family_train_s[p] = res.family_stats[p].train_s;
    if (out_family_trees_trained != nullptr) out_family_trees_trained[p] = res.family_stats[p].trees_trained;
    if (out_family_effective_trees != nullptr) out_family_effective_trees[p] = res.family_stats[p].effective_trees;
    if (out_family_peak_vram_mb != nullptr) out_family_peak_vram_mb[p] = res.family_stats[p].peak_vram_mb;
    if (out_duan_counts != nullptr) {
      out_duan_counts[p] = static_cast<int>(res.duan_params[p].size());
    }
    if (out_duan_params != nullptr) {
      for (size_t k = 0; k < res.duan_params[p].size() && k < nrep_s; ++k) {
        const size_t off = (p * nrep_s + k) * size_t{3};
        out_duan_params[off + 0] = res.duan_params[p][k].global_smearing;
        out_duan_params[off + 1] = res.duan_params[p][k].z_min_clamp;
        out_duan_params[off + 2] = res.duan_params[p][k].z_max_clamp;
      }
    }
    if (out_target_calibrations != nullptr) {
      for (size_t k = 0; k < res.target_calibrations[p].size() && k < nrep_s; ++k) {
        const size_t off = (p * nrep_s + k) * size_t{2};
        out_target_calibrations[off + 0] = res.target_calibrations[p][k].slope;
        out_target_calibrations[off + 1] = res.target_calibrations[p][k].intercept;
      }
    }
  }
  if (out_oof_preds != nullptr && !res.oof_predictions.empty()) {
    std::memcpy(out_oof_preds, res.oof_predictions.data(), res.oof_predictions.size() * sizeof(double));
  }
  if (out_completed_reps != nullptr) *out_completed_reps = res.completed_reps;
  if (out_time_limit_reached != nullptr) *out_time_limit_reached = res.time_limit_reached ? 1 : 0;
  if (out_batch_wall_s != nullptr) *out_batch_wall_s = res.batch_wall_s;
  API_END();
}

int FLC_BuildSignedMagnitudeTargets(const float* y, const double* positive, const double* negative,
                                    const float* weights, int64_t num_data, double magnitude_cap, float* out_size,
                                    float* out_direction, float* out_direction_weight) {
  API_BEGIN();
  if (num_data < 0) {
    Log::Fatal("FLC_BuildSignedMagnitudeTargets: num_data must be >= 0, got %" PRId64, num_data);
  }
  CHECK_NOTNULL(out_size);
  CHECK_NOTNULL(out_direction);
  CHECK_NOTNULL(out_direction_weight);
  const Falcata::SignedMagnitudeTargets targets =
      Falcata::BuildSignedMagnitudeTargets(y, positive, negative, weights, num_data, magnitude_cap);
  std::copy(targets.size.begin(), targets.size.end(), out_size);
  std::copy(targets.direction.begin(), targets.direction.end(), out_direction);
  std::copy(targets.direction_weight.begin(), targets.direction_weight.end(), out_direction_weight);
  API_END();
}

int FLC_EnsembleTrainSignedMagnitude(
    DatasetHandle train_data,
    const DatasetHandle* nested_fold_datasets,
    int num_nested_fold_datasets,
    const uint8_t* repeat_use_nested,
    const char* base_parameters,
    const char* param_override,
    int spec_index,
    int num_iterations,
    int early_stopping_rounds,
    const uint8_t* feature_mask,
    int num_mask_features,
    const double* positive,
    const double* negative,
    double magnitude_cap,
    int nfold,
    int n_repeats,
    const uint8_t* repeated_fold_ids,
    int64_t num_data,
    int is_cuda,
    int seed,
    int base_seed_offset,
    double time_limit_sec,
    BoosterHandle* out_size_booster,
    BoosterHandle* out_direction_booster,
    int* out_best_iterations,
    double* out_oof_preds,
    int* out_completed_reps,
    int* out_time_limit_reached,
    double* out_train_s,
    int64_t* out_trees_trained,
    int64_t* out_effective_trees,
    double* out_peak_vram_mb) {
  API_BEGIN();
  CHECK_NOTNULL(train_data);
  CHECK_NOTNULL(out_size_booster);
  CHECK_NOTNULL(out_direction_booster);
  *out_size_booster = nullptr;
  *out_direction_booster = nullptr;
  if (num_nested_fold_datasets < 0) {
    Log::Fatal("FLC_EnsembleTrainSignedMagnitude: num_nested_fold_datasets must be >= 0, got %d",
               num_nested_fold_datasets);
  }
  if (n_repeats < 1) {
    Log::Fatal("FLC_EnsembleTrainSignedMagnitude: n_repeats must be >= 1, got %d", n_repeats);
  }
  std::vector<Dataset*> nested;
  for (int f = 0; f < num_nested_fold_datasets; ++f) {
    CHECK_NOTNULL(nested_fold_datasets);
    CHECK_NOTNULL(nested_fold_datasets[f]);
    nested.push_back(reinterpret_cast<Dataset*>(nested_fold_datasets[f]));
  }
  std::vector<uint8_t> use_nested;
  if (repeat_use_nested != nullptr && !nested.empty()) {
    use_nested.assign(repeat_use_nested, repeat_use_nested + n_repeats);
  }
  Falcata::SignedMagnitudeConfig cfg;
  cfg.base_parameters = (base_parameters != nullptr) ? base_parameters : "";
  cfg.param_override = (param_override != nullptr) ? param_override : "";
  cfg.spec_index = spec_index;
  cfg.num_iterations = num_iterations;
  cfg.early_stopping_rounds = early_stopping_rounds;
  if (feature_mask != nullptr) {
    if (num_mask_features < 0) {
      Log::Fatal("FLC_EnsembleTrainSignedMagnitude: num_mask_features must be >= 0, got %d", num_mask_features);
    }
    cfg.allowed_features.assign(feature_mask, feature_mask + num_mask_features);
  }
  cfg.magnitude_cap = magnitude_cap;
  cfg.nfold = nfold;
  cfg.n_repeats = n_repeats;
  cfg.is_cuda = (is_cuda != 0);
  cfg.seed = seed;
  cfg.base_seed_offset = base_seed_offset;
  cfg.time_limit_sec = time_limit_sec;

  Falcata::SignedMagnitudeResult res =
      Falcata::TrainSignedMagnitude(reinterpret_cast<Dataset*>(train_data), nested, use_nested, positive, negative,
                                    repeated_fold_ids, num_data, cfg);

  std::unique_ptr<Booster> size_booster;
  std::unique_ptr<Booster> direction_booster;
  if (res.completed_reps > 0) {
    size_booster.reset(new Booster(std::unique_ptr<Falcata::Boosting>(std::move(res.size_model))));
    direction_booster.reset(new Booster(std::unique_ptr<Falcata::Boosting>(std::move(res.direction_model))));
  }
  if (out_best_iterations != nullptr) {
    const size_t stride = static_cast<size_t>(n_repeats) * static_cast<size_t>(nfold);
    std::fill(out_best_iterations, out_best_iterations + 2 * stride, 0);
    std::copy(res.size_best_iterations.begin(), res.size_best_iterations.end(), out_best_iterations);
    std::copy(res.direction_best_iterations.begin(), res.direction_best_iterations.end(), out_best_iterations + stride);
  }
  if (out_oof_preds != nullptr) {
    std::copy(res.oof_predictions.begin(), res.oof_predictions.end(), out_oof_preds);
  }
  if (out_completed_reps != nullptr) *out_completed_reps = res.completed_reps;
  if (out_time_limit_reached != nullptr) *out_time_limit_reached = res.time_limit_reached ? 1 : 0;
  if (out_train_s != nullptr) *out_train_s = res.train_s;
  if (out_trees_trained != nullptr) *out_trees_trained = res.trees_trained;
  if (out_effective_trees != nullptr) *out_effective_trees = res.effective_trees;
  if (out_peak_vram_mb != nullptr) *out_peak_vram_mb = res.peak_vram_mb;
  *out_size_booster = size_booster.release();
  *out_direction_booster = direction_booster.release();
  API_END();
}

int FLC_EnsembleRunStage1Halving(
    DatasetHandle train_data,
    const DatasetHandle* nested_fold_datasets,
    int num_nested_fold_datasets,
    const char* base_parameters,
    int num_families,
    const char* const* family_param_overrides,
    const int* family_spec_indices,
    const int* family_num_iterations,
    const int* family_early_stopping_rounds,
    const int32_t* family_archetype_ids,
    const uint8_t* family_is_deferred,
    const int* family_row_policies,
    const double* family_row_params,
    const int* family_row_stochastic,
    const uint8_t* family_apply_base_row_mult,
    const int* family_valid_metric_kinds,
    const uint8_t* family_feature_masks,
    int mask_cols,
    int nfold,
    const uint8_t* fold_ids,
    int64_t num_data,
    const double* y_true,
    const uint8_t* tomek_keep,
    const uint8_t* tomek_exempt,
    int batch_mode,
    int is_cuda,
    int use_fold_members,
    int num_class,
    int default_num_iterations,
    int default_early_stopping_rounds,
    int stage1_rounds,
    int stage1_early_stopping,
    int seed,
    int seed_offset,
    int seed_mode,
    double time_limit_sec,
    int stage1_metric_kind,
    double sigmoid,
    int top_k,
    int min_per_archetype,
    int num_threads,
    double* out_pilot_losses,
    int32_t* out_selected_indices,
    int* out_num_selected,
    double* out_wall_s,
    int* out_time_limit_reached) {
  API_BEGIN();
  CHECK_NOTNULL(train_data);
  CHECK_NOTNULL(out_selected_indices);
  CHECK_NOTNULL(out_num_selected);
  if (num_families <= 0) {
    Log::Fatal("FLC_EnsembleRunStage1Halving: num_families must be > 0, got %d", num_families);
  }
  if (seed_mode < 0 || seed_mode > 3) {
    Log::Fatal("FLC_EnsembleRunStage1Halving: invalid seed_mode %d (expected 0..3)", seed_mode);
  }
  if (num_nested_fold_datasets < 0) {
    Log::Fatal("FLC_EnsembleRunStage1Halving: num_nested_fold_datasets must be >= 0, got %d",
               num_nested_fold_datasets);
  }
  if (num_nested_fold_datasets > 0 && nested_fold_datasets == nullptr) {
    Log::Fatal("FLC_EnsembleRunStage1Halving: nested_fold_datasets is null but num_nested_fold_datasets=%d",
               num_nested_fold_datasets);
  }

  const Dataset* ds = reinterpret_cast<const Dataset*>(train_data);
  std::vector<const Dataset*> nested_ds;
  if (num_nested_fold_datasets > 0) {
    nested_ds.reserve(static_cast<size_t>(num_nested_fold_datasets));
    for (int f = 0; f < num_nested_fold_datasets; ++f) {
      CHECK_NOTNULL(nested_fold_datasets[f]);
      nested_ds.push_back(reinterpret_cast<const Dataset*>(nested_fold_datasets[f]));
    }
  }

  std::vector<Falcata::GroupFamilySpec> families = BuildFamilySpecsFromCArgs(
      ds, num_families, family_param_overrides, family_spec_indices, family_num_iterations,
      family_early_stopping_rounds, family_archetype_ids, family_is_deferred,
      family_row_policies, family_row_params, family_row_stochastic,
      family_apply_base_row_mult, family_valid_metric_kinds, family_feature_masks,
      mask_cols, "FLC_EnsembleRunStage1Halving");

  Falcata::Stage1HalvingConfig cfg;
  cfg.train_cfg.base_parameters = (base_parameters != nullptr) ? std::string(base_parameters) : std::string();
  cfg.train_cfg.nfold = nfold;
  cfg.train_cfg.n_repeats = 1;
  cfg.train_cfg.batch_mode = batch_mode;
  cfg.train_cfg.is_cuda = (is_cuda != 0);
  cfg.train_cfg.use_fold_members = (use_fold_members != 0);
  cfg.train_cfg.num_class = num_class;
  cfg.train_cfg.default_num_iterations = default_num_iterations;
  cfg.train_cfg.default_early_stopping_rounds = default_early_stopping_rounds;
  cfg.train_cfg.seed = seed;
  cfg.train_cfg.base_seed_offset = seed_offset;
  cfg.train_cfg.seed_mode = static_cast<Falcata::EnsembleOrchestratorSeedMode>(seed_mode);
  cfg.train_cfg.time_limit_sec = time_limit_sec;
  cfg.train_cfg.min_repeat_remaining_sec = 0.0;
  cfg.train_cfg.apply_duan_smearing = false;
  cfg.stage1_rounds = stage1_rounds;
  cfg.stage1_early_stopping = stage1_early_stopping;
  cfg.stage1_metric_kind = stage1_metric_kind;
  cfg.sigmoid = sigmoid;
  cfg.top_k = top_k;
  cfg.min_per_archetype = min_per_archetype;
  cfg.num_threads = num_threads;

  Falcata::Stage1HalvingResult res = Falcata::RunEnsembleStage1Halving(
      ds, nested_ds, families, fold_ids, num_data, y_true, tomek_keep, tomek_exempt, cfg);

  if (out_pilot_losses != nullptr && !res.pilot_losses.empty()) {
    std::memcpy(out_pilot_losses, res.pilot_losses.data(), res.pilot_losses.size() * sizeof(double));
  }
  const int n_sel = static_cast<int>(res.selected_indices.size());
  *out_num_selected = n_sel;
  if (n_sel > 0) {
    std::memcpy(out_selected_indices, res.selected_indices.data(),
                static_cast<size_t>(n_sel) * sizeof(int32_t));
  }
  if (out_wall_s != nullptr) *out_wall_s = res.wall_s;
  if (out_time_limit_reached != nullptr) *out_time_limit_reached = res.time_limit_reached ? 1 : 0;
  API_END();
}

int FLC_EnsemblePruneIncompleteFamilies(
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
    double* out_oof_compacted) {
  API_BEGIN();
  Falcata::PruneIncompleteEnsembleFamilies(
      oof_raw, n_rows, n_families, num_classes, nfold, is_non_tree,
      family_booster_offsets, booster_tree_counts, min_median_ratio,
      num_threads, out_kept_indices, out_num_kept, out_oof_compacted);
  API_END();
}
