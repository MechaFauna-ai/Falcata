/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>

#include <Falcata/boosting.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/tree.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>
#include <Falcata/utils/row_mult.hpp>
#include <Falcata/utils/tomek_links.hpp>
#ifdef USE_CUDA
#include <Falcata/cuda/cuda_row_mult.hpp>
#endif  // USE_CUDA

#include <algorithm>
#include <cctype>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "boosting/ensemble_aggregate.hpp"
#include "boosting/ensemble_imbalance.hpp"
#include "boosting/ensemble_target_transform.hpp"
#include "boosting/ensemble_override_policy.hpp"
#include "boosting/ensemble_train_cpu.hpp"
#include "boosting/ensemble_train_cv.hpp"
#include "boosting/gbdt.h"
#include "c_api_booster_internal.hpp"
#include "c_api_internal.hpp"
#include "io/cv_folds.hpp"
#include "io/metal/metal_row_mult.hpp"
#ifdef USE_CUDA
#include "treelearner/cuda/cuda_ensemble_trainer.hpp"

namespace Falcata {
// defined in src/cuda/cuda_device_probe.cu
bool CUDADeviceUsableByDefault(int device_id);
}  // namespace Falcata
#endif  // USE_CUDA

using Falcata::Booster;
using Falcata::Config;
using Falcata::Dataset;
using Falcata::FLC_APIHandleException;
using Falcata::Log;

int FLC_FindTomekLinks(const float* X,
                       const float* y,
                       int32_t num_rows,
                       int32_t num_features,
                       int standardize,
                       int remove_mode,
                       int device_type,
                       uint8_t* out_keep_mult,
                       int32_t* out_num_links,
                       double* out_elapsed_ms) {
  API_BEGIN();
  Falcata::FindTomekLinks(X, y, num_rows, num_features, standardize, remove_mode, device_type,
                          out_keep_mult, out_num_links, out_elapsed_ms);
  API_END();
}

int FLC_FindTomekLinksCV(const float* X,
                         const float* y,
                         const uint8_t* fold_ids,
                         int32_t num_rows,
                         int32_t num_features,
                         int standardize,
                         int remove_mode,
                         int device_type,
                         uint8_t* out_keep_mult,
                         uint8_t* out_exempt_fold,
                         int32_t* out_num_links,
                         double* out_elapsed_ms) {
  API_BEGIN();
  Falcata::FindTomekLinks(X, y, num_rows, num_features, standardize, remove_mode, device_type,
                          out_keep_mult, out_num_links, out_elapsed_ms, fold_ids, out_exempt_fold);
  API_END();
}

int FLC_BuildRowMult(int32_t policy,
                     int32_t num_data,
                     const float* labels,
                     const uint8_t* fold_ids,
                     uint8_t holdout_fold,
                     double param,
                     int stochastic,
                     uint32_t seed,
                     uint32_t stream_id,
                     int device_type,
                     uint8_t* out_row_mult) {
  API_BEGIN();
  if (num_data < 0) {
    Log::Fatal("FLC_BuildRowMult requires num_data >= 0, got %d", num_data);
  }
  if (device_type != 0 && device_type != 1 && device_type != 2 && device_type != 3) {
    Log::Fatal("FLC_BuildRowMult invalid device_type %d (expected 0=auto, 1=cpu, 2=cuda, 3=metal)", device_type);
  }
  if (num_data == 0) {
    return 0;
  }
  CHECK_NOTNULL(out_row_mult);
  const auto p = static_cast<Falcata::RowMultPolicy>(policy);
  if (p == Falcata::RowMultPolicy::kBalancedRUSDynamic) {
    Log::Fatal("FLC_BuildRowMult does not support kBalancedRUSDynamic (policy 6), which resamples per tree inside "
               "the ensemble trainer.");
  }
  // BalancedRUS/ROS: finite param <= 0 selects the adaptive "auto" ratio from the label counts.
  if (p == Falcata::RowMultPolicy::kBalancedRUS || p == Falcata::RowMultPolicy::kBalancedROS) {
    CHECK_NOTNULL(labels);
    if (!std::isfinite(param)) {
      Log::Fatal("BalancedRUS/ROS ratio must be finite (<= 0 for auto), got %g", param);
    }
    if (param <= 0.0) {
      param = Falcata::ComputeImbalanceProfile(labels, nullptr, num_data, 0.5).auto_ratio;
    }
  }
  if (device_type == 3) {
#ifdef USE_METAL
    Falcata::BuildRowMultMetal(p, num_data, labels, fold_ids, holdout_fold, param,
                               stochastic != 0, seed, stream_id, out_row_mult);
    return 0;
#else
    Log::Fatal("FLC_BuildRowMult requested device='metal', but Falcata was built without Metal support.");
#endif  // USE_METAL
  }
  const bool use_cuda = (device_type == 2);
  if (use_cuda) {
#ifdef USE_CUDA
    Falcata::CUDAVector<uint8_t> d_out;
    d_out.Resize(static_cast<size_t>(num_data));
    switch (p) {
      case Falcata::RowMultPolicy::kAll:
        Falcata::CUDAGenerateRowMultAll(d_out.RawData(), num_data);
        break;
      case Falcata::RowMultPolicy::kSubsample:
        if (!(param > 0.0 && param <= 1.0)) {
          Log::Fatal("Subsample fraction must be in (0, 1], got %g", param);
        }
        Falcata::CUDAGenerateRowMultSubsample(d_out.RawData(), num_data, static_cast<float>(param),
                                              seed, stream_id);
        break;
      case Falcata::RowMultPolicy::kBootstrap:
        Falcata::CUDAGenerateRowMultBootstrap(d_out.RawData(), num_data, seed, stream_id);
        break;
      case Falcata::RowMultPolicy::kFoldMask: {
        CHECK_NOTNULL(fold_ids);
        Falcata::CUDAVector<uint8_t> d_folds;
        d_folds.Resize(static_cast<size_t>(num_data));
        Falcata::CopyFromHostToCUDADevice<uint8_t>(d_folds.RawData(), fold_ids,
                                                   static_cast<size_t>(num_data), __FILE__, __LINE__);
        Falcata::CUDAGenerateRowMultFoldMask(d_out.RawData(), d_folds.RawDataReadOnly(), num_data, holdout_fold);
        break;
      }
      case Falcata::RowMultPolicy::kBalancedRUS:
      case Falcata::RowMultPolicy::kBalancedROS: {
        CHECK_NOTNULL(labels);
        if (!(param > 0.0)) {
          Log::Fatal("BalancedRUS/ROS ratio must be > 0, got %g", param);
        }
        Falcata::data_size_t n_pos = 0;
        Falcata::data_size_t n_neg = 0;
        for (int32_t i = 0; i < num_data; ++i) {
          if (labels[i] > 0.5f) {
            ++n_pos;
          } else {
            ++n_neg;
          }
        }
        if (n_pos == 0 || n_neg == 0) {
          Falcata::CUDAGenerateRowMultAll(d_out.RawData(), num_data);
        } else {
          const bool pos_is_minority = (n_pos <= n_neg);
          const double n_min = static_cast<double>(pos_is_minority ? n_pos : n_neg);
          const double n_maj = static_cast<double>(pos_is_minority ? n_neg : n_pos);
          Falcata::CUDAVector<Falcata::label_t> d_labels;
          d_labels.Resize(static_cast<size_t>(num_data));
          Falcata::CopyFromHostToCUDADevice<Falcata::label_t>(d_labels.RawData(), labels,
                                                              static_cast<size_t>(num_data), __FILE__, __LINE__);
          if (p == Falcata::RowMultPolicy::kBalancedRUS) {
            const float p_maj = static_cast<float>(std::min(1.0, (n_min / param) / n_maj));
            Falcata::CUDAGenerateRowMultBalancedRUS(d_out.RawData(), d_labels.RawDataReadOnly(), num_data,
                                                    pos_is_minority, p_maj, seed, stream_id);
          } else {
            const double target_mult = std::min(255.0, std::max(1.0, (n_maj * param) / n_min));
            Falcata::CUDAGenerateRowMultBalancedROS(d_out.RawData(), d_labels.RawDataReadOnly(), num_data,
                                                    pos_is_minority, target_mult, stochastic != 0, seed, stream_id);
          }
        }
        break;
      }
      default:
        Log::Fatal("Unknown RowMultPolicy %d", policy);
    }
    Falcata::CopyFromCUDADeviceToHost<uint8_t>(out_row_mult, d_out.RawDataReadOnly(),
                                               static_cast<size_t>(num_data), __FILE__, __LINE__);
    return 0;
#else
    Log::Fatal("FLC_BuildRowMult requested device='cuda', but Falcata was built without CUDA support.");
#endif  // USE_CUDA
  }
  switch (p) {
    case Falcata::RowMultPolicy::kAll:
      Falcata::FillRowMultAllCPU(out_row_mult, num_data);
      break;
    case Falcata::RowMultPolicy::kSubsample:
      if (!(param > 0.0 && param <= 1.0)) {
        Log::Fatal("Subsample fraction must be in (0, 1], got %g", param);
      }
      Falcata::FillRowMultSubsampleCPU(out_row_mult, num_data, static_cast<float>(param), seed, stream_id);
      break;
    case Falcata::RowMultPolicy::kBootstrap:
      Falcata::FillRowMultBootstrapCPU(out_row_mult, num_data, seed, stream_id);
      break;
    case Falcata::RowMultPolicy::kFoldMask:
      CHECK_NOTNULL(fold_ids);
      Falcata::FillRowMultFoldMaskCPU(out_row_mult, fold_ids, num_data, holdout_fold);
      break;
    case Falcata::RowMultPolicy::kBalancedRUS:
      CHECK_NOTNULL(labels);
      if (!(param > 0.0)) {
        Log::Fatal("BalancedRUS ratio must be > 0, got %g", param);
      }
      Falcata::FillRowMultBalancedRUSCPU(out_row_mult, labels, num_data, param, seed, stream_id);
      break;
    case Falcata::RowMultPolicy::kBalancedROS:
      CHECK_NOTNULL(labels);
      if (!(param > 0.0)) {
        Log::Fatal("BalancedROS ratio must be > 0, got %g", param);
      }
      Falcata::FillRowMultBalancedROSCPU(out_row_mult, labels, num_data, param, stochastic != 0, seed, stream_id);
      break;
    default:
      Log::Fatal("Unknown RowMultPolicy %d", policy);
  }
  API_END();
}

int FLC_EnsembleImbalanceProfile(const float* labels,
                                 const float* weights,
                                 int64_t num_data,
                                 double threshold,
                                 double* out_minority_rate,
                                 int* out_minority_label,
                                 double* out_auto_ratio,
                                 int* out_apply) {
  API_BEGIN();
  if (num_data < 0) {
    Log::Fatal("FLC_EnsembleImbalanceProfile requires num_data >= 0, got %" PRId64, num_data);
  }
  if (num_data > 0) {
    CHECK_NOTNULL(labels);
  }
  const Falcata::ImbalanceProfile prof = Falcata::ComputeImbalanceProfile(labels, weights, num_data, threshold);
  if (out_minority_rate != nullptr) *out_minority_rate = prof.minority_rate;
  if (out_minority_label != nullptr) *out_minority_label = prof.minority_label;
  if (out_auto_ratio != nullptr) *out_auto_ratio = prof.auto_ratio;
  if (out_apply != nullptr) *out_apply = prof.apply ? 1 : 0;
  API_END();
}

int FLC_EnsembleImbalancedFamilies(const char* preset,
                                   int64_t buffer_len,
                                   int64_t* out_len,
                                   char* out_str) {
  API_BEGIN();
  CHECK_NOTNULL(preset);
  CHECK_NOTNULL(out_len);
  const std::string json = Falcata::ImbalancedEnsembleFamiliesJSON(preset);
  *out_len = static_cast<int64_t>(json.size()) + 1;
  if (*out_len <= buffer_len && out_str != nullptr) {
    std::memcpy(out_str, json.c_str(), static_cast<size_t>(*out_len));
  }
  API_END();
}

int FLC_EnsembleDiverseFamiliesEx(const char* task,
                                  const char* preset,
                                  int has_categoricals,
                                  int include_oblique,
                                  int include_imbalanced,
                                  double na_rate,
                                  int64_t buffer_len,
                                  int64_t* out_len,
                                  char* out_str) {
  API_BEGIN();
  CHECK_NOTNULL(task);
  CHECK_NOTNULL(preset);
  CHECK_NOTNULL(out_len);
  if (!std::isfinite(na_rate) || na_rate < 0.0 || na_rate > 1.0) {
    Log::Fatal("FLC_EnsembleDiverseFamiliesEx: na_rate must be finite and in [0, 1], got %g", na_rate);
  }
  const std::string json = Falcata::DiverseEnsembleFamiliesJSON(
      task, preset, has_categoricals != 0, include_oblique != 0, include_imbalanced != 0, na_rate);
  *out_len = static_cast<int64_t>(json.size()) + 1;
  if (*out_len <= buffer_len && out_str != nullptr) {
    std::memcpy(out_str, json.c_str(), static_cast<size_t>(*out_len));
  }
  API_END();
}

int FLC_EnsembleLinearFamilies(const char* task,
                               const char* preset,
                               int n_orig_num,
                               int64_t n_rows,
                               double na_rate,
                               int force,
                               int64_t buffer_len,
                               int64_t* out_len,
                               char* out_str) {
  API_BEGIN();
  CHECK_NOTNULL(task);
  CHECK_NOTNULL(preset);
  CHECK_NOTNULL(out_len);
  const std::string json =
      Falcata::LinearEnsembleFamiliesJSON(task, preset, n_orig_num, n_rows, na_rate, force != 0);
  *out_len = static_cast<int64_t>(json.size()) + 1;
  if (*out_len <= buffer_len && out_str != nullptr) {
    std::memcpy(out_str, json.c_str(), static_cast<size_t>(*out_len));
  }
  API_END();
}

int FLC_EnsembleTrainFoldMembersEx2(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_fold_ids,
    const int* member_max_iterations,
    const int* member_early_stopping_rounds,
    const uint8_t* member_feature_masks,
    int mask_cols,
    const int* member_oof_groups,
    int num_oof_groups,
    const uint8_t* fold_ids,
    int64_t fold_ids_len,
    int num_iterations,
    int early_stopping_rounds,
    int return_oof,
    const void* raw_data,
    int raw_data_type,
    int64_t raw_nrow,
    int32_t raw_ncol,
    int raw_is_row_major,
    const int32_t* cat_cols,
    int32_t num_cat_cols,
    int ctr_max_order,
    int ctr_max_pairs,
    int ctr_pair_selection_mode,
    const double* ctr_priors,
    int ctr_num_priors,
    int ctr_inner_nfold,
    int ctr_n_perms,
    uint64_t ctr_seed,
    int ctr_use_cuda,
    int ctr_gpu_device_id,
    double time_limit_sec,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    double* out_oof_preds,
    int64_t oof_capacity,
    int64_t* out_total_trees,
    double* out_train_ms,
    int* out_time_limit_reached) {
  API_BEGIN();
  CHECK_NOTNULL(train_data);
  CHECK_GT(num_members, 0);
  CHECK_NOTNULL(out_boosters);
  const Dataset* ds = reinterpret_cast<const Dataset*>(train_data);
  const bool use_nested_ctr = (raw_data != nullptr);
  Falcata::NestedCatCTRConfig nested_cfg;
  if (use_nested_ctr) {
    if (num_cat_cols <= 0 || cat_cols == nullptr) {
      Log::Fatal("FLC_EnsembleTrainFoldMembersEx: raw_data != NULL requires cat_cols != NULL and num_cat_cols > 0");
    }
    if (raw_nrow != static_cast<int64_t>(ds->num_data())) {
      Log::Fatal("FLC_EnsembleTrainFoldMembersEx: raw_nrow (%" PRId64 ") != train_data num_data (%d)",
                 raw_nrow, ds->num_data());
    }
    if (ctr_num_priors > 0) CHECK_NOTNULL(ctr_priors);
    nested_cfg.raw_data = raw_data;
    nested_cfg.raw_data_type = raw_data_type;
    nested_cfg.raw_nrow = raw_nrow;
    nested_cfg.raw_ncol = raw_ncol;
    nested_cfg.raw_is_row_major = raw_is_row_major;
    nested_cfg.cat_cols.assign(cat_cols, cat_cols + num_cat_cols);
    nested_cfg.max_order = ctr_max_order;
    nested_cfg.max_pairs = ctr_max_pairs;
    nested_cfg.pair_selection_mode = ctr_pair_selection_mode;
    nested_cfg.num_priors = ctr_num_priors;
    if (ctr_num_priors > 0) {
      nested_cfg.priors.assign(ctr_priors, ctr_priors + ctr_num_priors);
    }
    nested_cfg.inner_nfold = ctr_inner_nfold;
    nested_cfg.n_perms = ctr_n_perms;
    nested_cfg.seed = ctr_seed;
    nested_cfg.use_cuda = ctr_use_cuda;
    nested_cfg.gpu_device_id = ctr_gpu_device_id;
  }
  const int num_total_features = use_nested_ctr ? raw_ncol : ds->num_total_features();
  if (fold_ids != nullptr && fold_ids_len != static_cast<int64_t>(ds->num_data())) {
    Log::Fatal("FLC_EnsembleTrainFoldMembers: fold_ids_len (%" PRId64 ") != num_data (%d)",
               fold_ids_len, ds->num_data());
  }
  if (member_feature_masks != nullptr && mask_cols != num_total_features) {
    Log::Fatal("FLC_EnsembleTrainFoldMembers: mask_cols (%d) != num_total_features (%d)",
               mask_cols, num_total_features);
  }
  if (member_oof_groups != nullptr && num_oof_groups <= 0) {
    Log::Fatal("FLC_EnsembleTrainFoldMembers: num_oof_groups (%d) must be > 0 when member_oof_groups is provided",
               num_oof_groups);
  }
  const int eff_oof_groups = (member_oof_groups != nullptr) ? num_oof_groups : 1;
  const std::string base_param_str = (base_parameters != nullptr) ? std::string(base_parameters) : std::string();
  if (return_oof != 0 && out_oof_preds != nullptr) {
    auto base_map = Config::Str2Map(base_param_str.c_str());
    Falcata::ParameterAlias::KeyAliasTransform(&base_map);
    Config base_cfg;
    base_cfg.Set(base_map);
    const size_t expected_oof = Falcata::CheckedEnsembleOOFElements(
        ds->num_data(), eff_oof_groups, std::max(1, base_cfg.num_class), "FLC_EnsembleTrainFoldMembers");
    if (oof_capacity < 0 || static_cast<size_t>(oof_capacity) < expected_oof) {
      Log::Fatal("FLC_EnsembleTrainFoldMembers: oof_capacity (%" PRId64 ") < required (%zu)",
                 oof_capacity, expected_oof);
    }
  }
  std::vector<Falcata::FoldMemberSpec> specs(static_cast<size_t>(num_members));
  for (int m = 0; m < num_members; ++m) {
    auto& sp = specs[static_cast<size_t>(m)];
    if (member_param_overrides != nullptr && member_param_overrides[m] != nullptr) {
      sp.param_override = std::string(member_param_overrides[m]);
    }
    if (member_fold_ids != nullptr) sp.fold_id = member_fold_ids[m];
    if (member_max_iterations != nullptr) sp.max_iterations = member_max_iterations[m];
    if (member_early_stopping_rounds != nullptr) sp.early_stopping_rounds = member_early_stopping_rounds[m];
    if (member_oof_groups != nullptr) sp.oof_group = member_oof_groups[m];
    if (member_feature_masks != nullptr && num_total_features > 0) {
      const uint8_t* row = member_feature_masks + static_cast<size_t>(m) * static_cast<size_t>(num_total_features);
      sp.allowed_features.assign(row, row + num_total_features);
    }
  }
  Falcata::FoldMemberTrainResult res = Falcata::TrainEnsembleFoldMembers(
      ds, base_param_str,
      specs, fold_ids, num_iterations, early_stopping_rounds, return_oof != 0, eff_oof_groups,
      use_nested_ctr ? &nested_cfg : nullptr, time_limit_sec);

  if (out_oof_preds != nullptr && !res.oof_predictions.empty()) {
    const int64_t req = static_cast<int64_t>(res.oof_predictions.size());
    if (oof_capacity < req) {
      Log::Fatal("FLC_EnsembleTrainFoldMembers: oof_capacity (%" PRId64 ") < required (%" PRId64 ")",
                 oof_capacity, req);
    }
    std::memcpy(out_oof_preds, res.oof_predictions.data(), res.oof_predictions.size() * sizeof(double));
  }
  std::vector<std::unique_ptr<Booster>> wrapped(static_cast<size_t>(num_members));
  for (int m = 0; m < num_members; ++m) {
    wrapped[static_cast<size_t>(m)].reset(new Booster(std::move(res.models[static_cast<size_t>(m)])));
  }
  for (int m = 0; m < num_members; ++m) {
    out_boosters[m] = wrapped[static_cast<size_t>(m)].release();
    if (out_best_iterations != nullptr) out_best_iterations[m] = res.best_iterations[static_cast<size_t>(m)];
  }
  if (out_total_trees != nullptr) *out_total_trees = res.total_trees_trained;
  if (out_train_ms != nullptr) *out_train_ms = res.train_ms;
  if (out_time_limit_reached != nullptr) *out_time_limit_reached = res.time_limit_reached ? 1 : 0;
  API_END();
}

int FLC_EnsembleTrainFoldMembersEx(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_fold_ids,
    const int* member_max_iterations,
    const int* member_early_stopping_rounds,
    const uint8_t* member_feature_masks,
    int mask_cols,
    const int* member_oof_groups,
    int num_oof_groups,
    const uint8_t* fold_ids,
    int64_t fold_ids_len,
    int num_iterations,
    int early_stopping_rounds,
    int return_oof,
    const void* raw_data,
    int raw_data_type,
    int64_t raw_nrow,
    int32_t raw_ncol,
    int raw_is_row_major,
    const int32_t* cat_cols,
    int32_t num_cat_cols,
    int ctr_max_order,
    int ctr_max_pairs,
    int ctr_pair_selection_mode,
    const double* ctr_priors,
    int ctr_num_priors,
    int ctr_inner_nfold,
    int ctr_n_perms,
    uint64_t ctr_seed,
    int ctr_use_cuda,
    int ctr_gpu_device_id,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    double* out_oof_preds,
    int64_t oof_capacity,
    int64_t* out_total_trees,
    double* out_train_ms) {
  return FLC_EnsembleTrainFoldMembersEx2(
      train_data, base_parameters, num_members, member_param_overrides, member_fold_ids,
      member_max_iterations, member_early_stopping_rounds, member_feature_masks, mask_cols,
      member_oof_groups, num_oof_groups, fold_ids, fold_ids_len, num_iterations, early_stopping_rounds,
      return_oof, raw_data, raw_data_type, raw_nrow, raw_ncol, raw_is_row_major, cat_cols, num_cat_cols,
      ctr_max_order, ctr_max_pairs, ctr_pair_selection_mode, ctr_priors, ctr_num_priors,
      ctr_inner_nfold, ctr_n_perms, ctr_seed, ctr_use_cuda, ctr_gpu_device_id, 0.0,
      out_boosters, out_best_iterations, out_oof_preds, oof_capacity, out_total_trees, out_train_ms, nullptr);
}

int FLC_EnsembleTrainFoldMembers(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_fold_ids,
    const int* member_max_iterations,
    const int* member_early_stopping_rounds,
    const uint8_t* member_feature_masks,
    int mask_cols,
    const int* member_oof_groups,
    int num_oof_groups,
    const uint8_t* fold_ids,
    int64_t fold_ids_len,
    int num_iterations,
    int early_stopping_rounds,
    int return_oof,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    double* out_oof_preds,
    int64_t oof_capacity,
    int64_t* out_total_trees,
    double* out_train_ms) {
  return FLC_EnsembleTrainFoldMembersEx(
      train_data, base_parameters, num_members, member_param_overrides,
      member_fold_ids, member_max_iterations, member_early_stopping_rounds,
      member_feature_masks, mask_cols, member_oof_groups, num_oof_groups,
      fold_ids, fold_ids_len, num_iterations, early_stopping_rounds, return_oof,
      nullptr, C_API_DTYPE_FLOAT32, 0, 0, 1, nullptr, 0, 0, -1, 0, nullptr, -1, 0, 1, 0, 0, 0,
      out_boosters, out_best_iterations, out_oof_preds, oof_capacity, out_total_trees, out_train_ms);
}

int FLC_EnsembleDiverseFamilies(const char* task,
                                const char* preset,
                                int has_categoricals,
                                int include_oblique,
                                int include_imbalanced,
                                int64_t buffer_len,
                                int64_t* out_len,
                                char* out_str) {
  return FLC_EnsembleDiverseFamiliesEx(task, preset, has_categoricals, include_oblique, include_imbalanced, 0.0,
                                       buffer_len, out_len, out_str);
}

int FLC_EnsembleDiverseFamiliesAdaptive(const char* task,
                                        const char* preset,
                                        int has_categoricals,
                                        int include_oblique,
                                        int include_imbalanced,
                                        double na_rate,
                                        int64_t n_rows,
                                        int nfold,
                                        int64_t min_class_count,
                                        int default_num_boost_round,
                                        int default_early_stopping_rounds,
                                        int64_t buffer_len,
                                        int64_t* out_len,
                                        char* out_str) {
  return FLC_EnsembleDiverseFamiliesAdaptiveEx(
      task, preset, has_categoricals, include_oblique, include_imbalanced, na_rate, n_rows, nfold,
      min_class_count, default_num_boost_round, default_early_stopping_rounds, "", buffer_len, out_len, out_str);
}

namespace {

std::string ResolveDeviceTypeImpl(const char* device_type, const char* api_name) {
  std::string dev;
  if (device_type != nullptr) {
    dev = device_type;
  }
  size_t b = 0;
  while (b < dev.size() && std::isspace(static_cast<unsigned char>(dev[b]))) {
    ++b;
  }
  size_t e = dev.size();
  while (e > b && std::isspace(static_cast<unsigned char>(dev[e - 1]))) {
    --e;
  }
  dev = dev.substr(b, e - b);
  for (char& ch : dev) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  if (dev.empty() || dev == "auto") {
#ifdef USE_CUDA
    // the same check as an unset device_type in training (Config::Set)
    if (Falcata::CUDADeviceUsableByDefault(-1)) {
      return "cuda";
    }
#endif  // USE_CUDA
    int has_metal = 0;
    if (FLC_HasMetalPredictor(&has_metal) == 0 && has_metal != 0) {
      return "metal";
    }
    return "cpu";
  }
  if (dev == "cpu" || dev == "cuda" || dev == "gpu" || dev == "metal") {
    return dev;
  }
  Log::Fatal("%s: unknown device_type '%s' (expected auto, cpu, cuda, gpu or metal)", api_name,
             device_type != nullptr ? device_type : "");
  return "cpu";
}

}  // namespace

int FLC_ResolveDeviceType(const char* device_type,
                          int64_t buffer_len,
                          int64_t* out_len,
                          char* out_str) {
  API_BEGIN();
  CHECK_NOTNULL(out_len);
  const std::string resolved = ResolveDeviceTypeImpl(device_type, "FLC_ResolveDeviceType");
  *out_len = static_cast<int64_t>(resolved.size()) + 1;
  if (*out_len <= buffer_len && out_str != nullptr) {
    std::memcpy(out_str, resolved.c_str(), static_cast<size_t>(*out_len));
  }
  API_END();
}

int FLC_EnsembleResolveSpecDevice(const char* requested_device,
                                  const char* spec_params,
                                  int64_t buffer_len,
                                  int64_t* out_len,
                                  char* out_str) {
  API_BEGIN();
  CHECK_NOTNULL(out_len);
  const std::string base_dev = ResolveDeviceTypeImpl(requested_device, "FLC_EnsembleResolveSpecDevice");
  const std::string spec_str = (spec_params != nullptr) ? std::string(spec_params) : std::string();
  const std::string resolved = Falcata::ResolveSpecDeviceType(base_dev, spec_str);
  *out_len = static_cast<int64_t>(resolved.size()) + 1;
  if (*out_len <= buffer_len && out_str != nullptr) {
    std::memcpy(out_str, resolved.c_str(), static_cast<size_t>(*out_len));
  }
  API_END();
}

int FLC_EnsembleDiverseFamiliesAdaptiveEx2(const char* task,
                                           const char* preset,
                                           int has_categoricals,
                                           int include_oblique,
                                           int include_imbalanced,
                                           double na_rate,
                                           int64_t n_rows,
                                           int nfold,
                                           int64_t min_class_count,
                                           int default_num_boost_round,
                                           int default_early_stopping_rounds,
                                           const char* selector,
                                           const char* device_type,
                                           int64_t buffer_len,
                                           int64_t* out_len,
                                           char* out_str) {
  API_BEGIN();
  CHECK_NOTNULL(task);
  CHECK_NOTNULL(preset);
  CHECK_NOTNULL(out_len);
  if (!std::isfinite(na_rate) || na_rate < 0.0 || na_rate > 1.0) {
    Log::Fatal("FLC_EnsembleDiverseFamiliesAdaptiveEx2: na_rate must be finite and in [0, 1], got %g", na_rate);
  }
  const std::string sel_str = (selector != nullptr) ? std::string(selector) : std::string();
  const std::string dev_str =
      (device_type != nullptr && device_type[0] != '\0')
          ? ResolveDeviceTypeImpl(device_type, "FLC_EnsembleDiverseFamiliesAdaptiveEx2")
          : std::string();
  const std::string json = Falcata::DiverseEnsembleFamiliesAdaptiveJSON(
      task, preset, has_categoricals != 0, include_oblique != 0, include_imbalanced != 0, n_rows, nfold,
      min_class_count, default_num_boost_round, default_early_stopping_rounds, na_rate,
      /*enable_regression_convergence=*/true, sel_str, dev_str);
  *out_len = static_cast<int64_t>(json.size()) + 1;
  if (*out_len <= buffer_len && out_str != nullptr) {
    std::memcpy(out_str, json.c_str(), static_cast<size_t>(*out_len));
  }
  API_END();
}

int FLC_EnsembleDiverseFamiliesAdaptiveEx(const char* task,
                                          const char* preset,
                                          int has_categoricals,
                                          int include_oblique,
                                          int include_imbalanced,
                                          double na_rate,
                                          int64_t n_rows,
                                          int nfold,
                                          int64_t min_class_count,
                                          int default_num_boost_round,
                                          int default_early_stopping_rounds,
                                          const char* selector,
                                          int64_t buffer_len,
                                          int64_t* out_len,
                                          char* out_str) {
  return FLC_EnsembleDiverseFamiliesAdaptiveEx2(
      task, preset, has_categoricals, include_oblique, include_imbalanced, na_rate, n_rows, nfold,
      min_class_count, default_num_boost_round, default_early_stopping_rounds, selector, "",
      buffer_len, out_len, out_str);
}

int FLC_EnsembleAutoMaxBin(int64_t n_rows, int n_features, int is_cuda, int* out_max_bin) {
  API_BEGIN();
  CHECK_NOTNULL(out_max_bin);
  *out_max_bin = Falcata::ComputeEnsembleAutoMaxBin(n_rows, n_features, is_cuda != 0);
  API_END();
}

int FLC_EnsembleAutoMaxBinEx(int64_t n_rows, int n_features, const char* device_type, int* out_max_bin) {
  API_BEGIN();
  CHECK_NOTNULL(out_max_bin);
  const std::string dev_str =
      (device_type != nullptr && device_type[0] != '\0')
          ? ResolveDeviceTypeImpl(device_type, "FLC_EnsembleAutoMaxBinEx")
          : std::string("cpu");
  *out_max_bin = Falcata::ComputeEnsembleAutoMaxBinForDevice(n_rows, n_features, dev_str);
  API_END();
}

int FLC_EnsembleAutoNFold(const char* preset,
                          int64_t n_rows,
                          int64_t min_class_count,
                          int* out_nfold) {
  API_BEGIN();
  CHECK_NOTNULL(preset);
  CHECK_NOTNULL(out_nfold);
  *out_nfold = Falcata::ComputeEnsembleAutoNFold(preset, n_rows, min_class_count);
  API_END();
}

int FLC_EnsembleAutoNRepeats(const char* preset,
                             int64_t n_rows,
                             int nfold,
                             int* out_n_repeats) {
  API_BEGIN();
  CHECK_NOTNULL(preset);
  CHECK_NOTNULL(out_n_repeats);
  *out_n_repeats = Falcata::ComputeEnsembleAutoNRepeats(preset, n_rows, nfold);
  API_END();
}

int FLC_EnsembleRepeatedFoldIds(int64_t num_data,
                                int32_t nfold,
                                int32_t n_repeats,
                                int mode,
                                uint64_t seed,
                                const double* labels,
                                const int64_t* groups,
                                int32_t* out_fold_ids) {
  API_BEGIN();
  CHECK_NOTNULL(out_fold_ids);
  if (n_repeats < 1 || n_repeats > 100) {
    Log::Fatal("FLC_EnsembleRepeatedFoldIds: n_repeats (%d) must be in [1, 100]", n_repeats);
  }
  if (nfold < 2) {
    Log::Fatal("FLC_EnsembleRepeatedFoldIds: nfold (%d) must be >= 2", nfold);
  }
  if (num_data < static_cast<int64_t>(nfold)) {
    Log::Fatal("FLC_EnsembleRepeatedFoldIds: num_data (%" PRId64 ") must be >= nfold (%d)", num_data, nfold);
  }
  if (mode < 0 || mode > 2) {
    Log::Fatal("FLC_EnsembleRepeatedFoldIds: invalid mode %d (expected 0=KFold, 1=Stratified, 2=Group)", mode);
  }
  if (mode == 1 && labels == nullptr) {
    Log::Fatal("FLC_EnsembleRepeatedFoldIds: mode=1 (Stratified) requires non-NULL labels");
  }
  if (mode == 2 && groups == nullptr) {
    Log::Fatal("FLC_EnsembleRepeatedFoldIds: mode=2 (Group) requires non-NULL groups");
  }
  const uint64_t max_elems =
      static_cast<uint64_t>(std::numeric_limits<size_t>::max()) / sizeof(int32_t);
  if (static_cast<uint64_t>(num_data) > max_elems / static_cast<uint64_t>(n_repeats)) {
    Log::Fatal("FLC_EnsembleRepeatedFoldIds: output size n_repeats (%d) * num_data (%" PRId64 ") overflows",
               n_repeats, num_data);
  }
  for (int32_t r = 0; r < n_repeats; ++r) {
    const uint64_t r_seed = seed + static_cast<uint64_t>(r) * 7919ULL;
    int32_t* dst = out_fold_ids + static_cast<size_t>(r) * static_cast<size_t>(num_data);
    Falcata::BuildFoldIds(num_data, nfold, mode, /*shuffle=*/1, r_seed, labels, groups, dst);
  }
  API_END();
}

int FLC_EnsembleSparseFeatureMask(DatasetHandle handle,
                                  double max_missing_rate,
                                  int min_keep_features,
                                  int feature_limit,
                                  uint8_t* out_mask,
                                  int* out_num_pruned,
                                  double* out_pruned_ratio) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  const Dataset* ds = reinterpret_cast<const Dataset*>(handle);
  Falcata::ComputeSparseFeatureMask(ds, max_missing_rate, min_keep_features, feature_limit,
                                    out_mask, out_num_pruned, out_pruned_ratio);
  API_END();
}

int FLC_EnsembleSparseFeatureMaskEx(DatasetHandle handle,
                                    double max_missing_rate,
                                    double gain_missing_threshold,
                                    double min_oof_gain,
                                    const float* labels,
                                    int num_classes,
                                    int min_keep_features,
                                    int feature_limit,
                                    uint8_t* out_mask,
                                    int* out_num_pruned,
                                    double* out_pruned_ratio) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  const Dataset* ds = reinterpret_cast<const Dataset*>(handle);
  Falcata::ComputeSparseFeatureMaskEx(ds, max_missing_rate, gain_missing_threshold, min_oof_gain,
                                      labels, num_classes, min_keep_features, feature_limit,
                                      out_mask, out_num_pruned, out_pruned_ratio);
  API_END();
}

int FLC_EnsembleSparsePrunedFamiliesEx(const char* task,
                                       const char* preset,
                                       int include_imbalanced,
                                       int64_t n_rows,
                                       int nfold,
                                       int64_t min_class_count,
                                       int default_num_boost_round,
                                       int default_early_stopping_rounds,
                                       const char* device_type,
                                       int64_t buffer_len,
                                       int64_t* out_len,
                                       char* out_str) {
  API_BEGIN();
  CHECK_NOTNULL(task);
  CHECK_NOTNULL(preset);
  CHECK_NOTNULL(out_len);
  const std::string dev_str =
      (device_type != nullptr && device_type[0] != '\0')
          ? ResolveDeviceTypeImpl(device_type, "FLC_EnsembleSparsePrunedFamiliesEx")
          : std::string();
  const std::string json = Falcata::SparsePrunedFamiliesJSON(
      task, preset, include_imbalanced != 0, n_rows, nfold, min_class_count,
      default_num_boost_round, default_early_stopping_rounds, dev_str);
  *out_len = static_cast<int64_t>(json.size()) + 1;
  if (*out_len <= buffer_len && out_str != nullptr) {
    std::memcpy(out_str, json.c_str(), static_cast<size_t>(*out_len));
  }
  API_END();
}

int FLC_EnsembleSparsePrunedFamilies(const char* task,
                                     const char* preset,
                                     int include_imbalanced,
                                     int64_t n_rows,
                                     int nfold,
                                     int64_t min_class_count,
                                     int default_num_boost_round,
                                     int default_early_stopping_rounds,
                                     int64_t buffer_len,
                                     int64_t* out_len,
                                     char* out_str) {
  return FLC_EnsembleSparsePrunedFamiliesEx(
      task, preset, include_imbalanced, n_rows, nfold, min_class_count,
      default_num_boost_round, default_early_stopping_rounds, "", buffer_len, out_len, out_str);
}

int FLC_EnsembleNoInteractionFamiliesEx(const char* task,
                                        const char* preset,
                                        int64_t n_rows,
                                        int nfold,
                                        int64_t min_class_count,
                                        int default_num_boost_round,
                                        int default_early_stopping_rounds,
                                        const char* device_type,
                                        int64_t buffer_len,
                                        int64_t* out_len,
                                        char* out_str) {
  API_BEGIN();
  CHECK_NOTNULL(task);
  CHECK_NOTNULL(preset);
  CHECK_NOTNULL(out_len);
  const std::string dev_str =
      (device_type != nullptr && device_type[0] != '\0')
          ? ResolveDeviceTypeImpl(device_type, "FLC_EnsembleNoInteractionFamiliesEx")
          : std::string();
  const std::string json = Falcata::NoInteractionFamiliesJSON(
      task, preset, n_rows, nfold, min_class_count,
      default_num_boost_round, default_early_stopping_rounds, dev_str);
  *out_len = static_cast<int64_t>(json.size()) + 1;
  if (*out_len <= buffer_len && out_str != nullptr) {
    std::memcpy(out_str, json.c_str(), static_cast<size_t>(*out_len));
  }
  API_END();
}

int FLC_EnsembleNoInteractionFamilies(const char* task,
                                      const char* preset,
                                      int64_t n_rows,
                                      int nfold,
                                      int64_t min_class_count,
                                      int default_num_boost_round,
                                      int default_early_stopping_rounds,
                                      int64_t buffer_len,
                                      int64_t* out_len,
                                      char* out_str) {
  return FLC_EnsembleNoInteractionFamiliesEx(
      task, preset, n_rows, nfold, min_class_count,
      default_num_boost_round, default_early_stopping_rounds, "", buffer_len, out_len, out_str);
}

int FLC_EnsembleSparseObliqueFamilies(const char* task,
                                      const char* preset,
                                      int has_categoricals,
                                      int n_orig_num,
                                      int64_t n_rows,
                                      int num_class,
                                      int nfold,
                                      int64_t min_class_count,
                                      int default_num_boost_round,
                                      int default_early_stopping_rounds,
                                      int force,
                                      int64_t buffer_len,
                                      int64_t* out_len,
                                      char* out_str) {
  API_BEGIN();
  CHECK_NOTNULL(task);
  CHECK_NOTNULL(preset);
  CHECK_NOTNULL(out_len);
  const std::string json = Falcata::SparseObliqueFamiliesJSON(
      task, preset, has_categoricals != 0, n_orig_num, n_rows, num_class, nfold, min_class_count,
      default_num_boost_round, default_early_stopping_rounds, force != 0);
  *out_len = static_cast<int64_t>(json.size()) + 1;
  if (*out_len <= buffer_len && out_str != nullptr) {
    std::memcpy(out_str, json.c_str(), static_cast<size_t>(*out_len));
  }
  API_END();
}

int FLC_EnsembleNeuralConfigs(const char* task,
                              const char* preset,
                              int64_t n_rows,
                              int n_num,
                              int n_cat,
                              int is_cuda,
                              int default_k_members,
                              int default_hidden_dim,
                              int default_max_epochs,
                              int64_t buffer_len,
                              int64_t* out_len,
                              char* out_str) {
  API_BEGIN();
  CHECK_NOTNULL(task);
  CHECK_NOTNULL(preset);
  CHECK_NOTNULL(out_len);
  const std::string json = Falcata::NeuralEnsembleConfigsJSON(
      task, preset, n_rows, n_num, n_cat, is_cuda != 0, default_k_members, default_hidden_dim, default_max_epochs);
  *out_len = static_cast<int64_t>(json.size()) + 1;
  if (*out_len <= buffer_len && out_str != nullptr) {
    std::memcpy(out_str, json.c_str(), static_cast<size_t>(*out_len));
  }
  API_END();
}

int FLC_RegressionTargetProfile(const float* y,
                                int64_t n_rows,
                                double* out_y_min,
                                double* out_skewness,
                                double* out_huber_alpha,
                                int* out_recommend_log1p,
                                int* out_recommend_huber) {
  API_BEGIN();
  const Falcata::RegressionTargetProfile prof = Falcata::ComputeRegressionTargetProfile(y, n_rows);
  if (out_y_min != nullptr) *out_y_min = prof.y_min;
  if (out_skewness != nullptr) *out_skewness = prof.skewness;
  if (out_huber_alpha != nullptr) *out_huber_alpha = prof.huber_alpha;
  if (out_recommend_log1p != nullptr) *out_recommend_log1p = prof.recommend_log1p ? 1 : 0;
  if (out_recommend_huber != nullptr) *out_recommend_huber = prof.recommend_huber ? 1 : 0;
  API_END();
}

int FLC_EnsembleSkewedRegressionFamilies(const char* preset,
                                         int recommend_huber,
                                         int recommend_log1p,
                                         int include_oblique,
                                         double huber_alpha,
                                         int default_num_boost_round,
                                         int default_early_stopping_rounds,
                                         int64_t buffer_len,
                                         int64_t* out_len,
                                         char* out_str) {
  API_BEGIN();
  CHECK_NOTNULL(preset);
  CHECK_NOTNULL(out_len);
  const std::string json = Falcata::SkewedRegressionFamiliesJSON(
      preset, recommend_huber != 0, recommend_log1p != 0, include_oblique != 0, huber_alpha, default_num_boost_round,
      default_early_stopping_rounds);
  *out_len = static_cast<int64_t>(json.size()) + 1;
  if (*out_len <= buffer_len && out_str != nullptr) {
    std::memcpy(out_str, json.c_str(), static_cast<size_t>(*out_len));
  }
  API_END();
}

int FLC_ComputeDuanSmearing(const double* y_log,
                            const double* z_log_oof,
                            const uint8_t* fold_ids,
                            int64_t n_rows,
                            int nfold,
                            double* out_global_smearing,
                            double* out_oof_inverted,
                            double* out_z_min_clamp,
                            double* out_z_max_clamp) {
  API_BEGIN();
  Falcata::ComputeDuanSmearingCV(y_log, z_log_oof, fold_ids, n_rows, nfold, out_global_smearing, out_oof_inverted,
                                 out_z_min_clamp, out_z_max_clamp);
  API_END();
}

int FLC_EnsembleTransformTarget(const char* transform,
                                const double* params,
                                int num_params,
                                const double* y,
                                int64_t n_rows,
                                double* out_transformed) {
  API_BEGIN();
  CHECK_NOTNULL(transform);
  if (n_rows < 0) {
    Log::Fatal("FLC_EnsembleTransformTarget: n_rows must be >= 0, got %" PRId64, n_rows);
  }
  const auto t = Falcata::EnsembleTargetTransform::Parse(transform, params, num_params);
  Falcata::TransformEnsembleTarget(t, y, n_rows, out_transformed);
  API_END();
}

int FLC_EnsembleCalibrateTransformedOOF(const double* y,
                                        const double* z_oof,
                                        const float* weights,
                                        const uint8_t* fold_ids,
                                        int64_t n_rows,
                                        int nfold,
                                        double* out_slope,
                                        double* out_intercept,
                                        double* out_oof_calibrated) {
  API_BEGIN();
  CHECK_NOTNULL(out_slope);
  CHECK_NOTNULL(out_intercept);
  const Falcata::TargetCalibration c =
      Falcata::CalibrateTransformedOOF(y, z_oof, weights, fold_ids, n_rows, nfold, out_oof_calibrated);
  *out_slope = c.slope;
  *out_intercept = c.intercept;
  API_END();
}

int FLC_ComposeRowMult(int num_arrays,
                       const uint8_t* const* arrays,
                       int64_t num_data,
                       uint8_t* out,
                       int num_threads) {
  API_BEGIN();
  Falcata::ComposeRowMult(num_arrays, arrays, num_data, out, num_threads);
  API_END();
}

int FLC_RecalibratePrior(const double* preds,
                         int64_t n,
                         double true_prior,
                         double train_prior,
                         int is_raw_score,
                         double* out,
                         int num_threads) {
  API_BEGIN();
  Falcata::RecalibratePrior(preds, n, true_prior, train_prior, is_raw_score, out, num_threads);
  API_END();
}

int FLC_EnsembleTrainCUDAEx3(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_row_policies,
    const int* member_fold_ids,
    const double* member_row_params,
    const int* member_row_stochastic,
    const uint32_t* member_seeds,
    const int* member_max_iterations,
    const uint8_t* member_feature_masks,
    const int* member_oof_groups,
    int num_oof_groups,
    const uint8_t* member_apply_base_row_mult,
    const int* member_early_stopping_rounds,
    const int* member_valid_metric_kinds,
    const int32_t* member_train_starts,
    const int32_t* member_train_ends,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    const uint8_t* base_row_mult_exempt_fold,
    int shared_feature_sampling,
    int num_iterations,
    int early_stopping_rounds,
    int early_stopping_mode,
    int return_oof,
    int oof_raw_score,
    int valid_metric_kind,
    double time_limit_sec,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_global_best_iteration,
    int* out_completed_iterations,
    double* out_valid_metrics,
    double* out_oof_preds,
    int64_t out_oof_preds_cap,
    double* out_member_train_priors,
    int* out_stats_ints,
    double* out_stats_doubles,
    int* out_time_limit_reached) {
  API_BEGIN();
#ifdef USE_CUDA
  using Falcata::CUDAEnsembleTrainer;
  using Falcata::EnsembleEarlyStoppingMode;
  using Falcata::EnsembleMemberSpec;
  using Falcata::EnsembleTrainResult;
  using Falcata::EnsembleValidMetricKind;
  using Falcata::RowMultPolicy;
  CHECK_NOTNULL(train_data);
  CHECK_GT(num_members, 0);
  CHECK_NOTNULL(out_boosters);
  if (valid_metric_kind < static_cast<int>(EnsembleValidMetricKind::kL2) ||
      valid_metric_kind > static_cast<int>(EnsembleValidMetricKind::kCrossEntropy)) {
    Log::Fatal("FLC_EnsembleTrainCUDAEx2 invalid valid_metric_kind %d.", valid_metric_kind);
  }
  const Dataset* ds = reinterpret_cast<const Dataset*>(train_data);
  const int num_total_features = ds->num_total_features();
  std::vector<EnsembleMemberSpec> specs(static_cast<size_t>(num_members));
  for (int k = 0; k < num_members; ++k) {
    EnsembleMemberSpec& sp = specs[static_cast<size_t>(k)];
    if (member_param_overrides != nullptr && member_param_overrides[k] != nullptr) {
      sp.param_overrides = member_param_overrides[k];
    }
    if (member_row_policies != nullptr) {
      sp.row_policy = static_cast<RowMultPolicy>(member_row_policies[k]);
    }
    if (member_fold_ids != nullptr) {
      sp.fold_id = member_fold_ids[k];
    }
    if (member_row_params != nullptr) {
      sp.row_param = member_row_params[k];
    }
    if (member_row_stochastic != nullptr) {
      sp.row_stochastic = (member_row_stochastic[k] != 0);
    }
    if (member_seeds != nullptr) {
      sp.member_seed = member_seeds[k];
      sp.has_member_seed = true;
    }
    if (member_max_iterations != nullptr) {
      sp.max_iterations = member_max_iterations[k];
    }
    if (member_feature_masks != nullptr && num_total_features > 0) {
      const uint8_t* row = member_feature_masks + static_cast<size_t>(k) * static_cast<size_t>(num_total_features);
      sp.allowed_features.assign(row, row + num_total_features);
    }
    if (member_oof_groups != nullptr) {
      sp.oof_group = member_oof_groups[k];
    }
    if (member_apply_base_row_mult != nullptr) {
      sp.apply_base_row_mult = (member_apply_base_row_mult[k] != 0u);
    }
    if (member_early_stopping_rounds != nullptr) {
      sp.early_stopping_rounds = member_early_stopping_rounds[k];
    }
    if (member_valid_metric_kinds != nullptr) {
      sp.valid_metric_kind = member_valid_metric_kinds[k];
    }
    if (member_train_starts != nullptr) {
      sp.train_start = static_cast<Falcata::data_size_t>(member_train_starts[k]);
    }
    if (member_train_ends != nullptr) {
      sp.train_end = static_cast<Falcata::data_size_t>(member_train_ends[k]);
    }
  }
  const int eff_oof_groups = (member_oof_groups != nullptr && num_oof_groups > 0) ? num_oof_groups : 1;
  const std::string base_param_str = (base_parameters != nullptr) ? std::string(base_parameters) : std::string();
  Config base_cfg;
  if (!base_param_str.empty()) {
    auto base_map = Config::Str2Map(base_param_str.c_str());
    Falcata::ParameterAlias::KeyAliasTransform(&base_map);
    base_cfg.Set(base_map);
  }
  const Falcata::ScopedOmpNumThreads omp_guard(base_cfg.num_threads);
  EnsembleTrainResult res = CUDAEnsembleTrainer::TrainMultiGPU(
      ds, base_param_str,
      specs, fold_ids, base_row_mult, shared_feature_sampling != 0, base_row_mult_exempt_fold,
      num_iterations, early_stopping_rounds,
      static_cast<EnsembleEarlyStoppingMode>(early_stopping_mode),
      return_oof != 0, oof_raw_score != 0,
      static_cast<EnsembleValidMetricKind>(valid_metric_kind),
      eff_oof_groups,
      /*need_valid_metrics=*/out_valid_metrics != nullptr,
      time_limit_sec);

  if (out_oof_preds != nullptr && !res.oof_predictions.empty() &&
      out_oof_preds_cap >= 0 && static_cast<size_t>(out_oof_preds_cap) < res.oof_predictions.size()) {
    Log::Fatal("FLC_EnsembleTrainCUDAEx2: out_oof_preds_cap=%" PRId64 " is smaller than required OOF size %zu.",
               out_oof_preds_cap, res.oof_predictions.size());
  }

  // Construct all Booster wrappers before releasing handles into out_boosters so no handle leaks on throw.
  std::vector<std::unique_ptr<Booster>> wrapped(static_cast<size_t>(num_members));
  for (int k = 0; k < num_members; ++k) {
    wrapped[static_cast<size_t>(k)].reset(new Booster(std::move(res.models[static_cast<size_t>(k)])));
  }
  for (int k = 0; k < num_members; ++k) {
    out_boosters[k] = wrapped[static_cast<size_t>(k)].release();
    if (out_best_iterations != nullptr) {
      out_best_iterations[k] = res.best_iterations[static_cast<size_t>(k)];
    }
    if (out_member_train_priors != nullptr) {
      out_member_train_priors[k] = res.member_train_priors[static_cast<size_t>(k)];
    }
  }
  if (out_global_best_iteration != nullptr) {
    *out_global_best_iteration = res.global_best_iteration;
  }
  if (out_completed_iterations != nullptr) {
    *out_completed_iterations = res.stats.completed_iterations;
  }
  if (out_valid_metrics != nullptr && !res.valid_metrics.empty()) {
    std::memcpy(out_valid_metrics, res.valid_metrics.data(), res.valid_metrics.size() * sizeof(double));
  }
  if (out_oof_preds != nullptr && !res.oof_predictions.empty()) {
    std::memcpy(out_oof_preds, res.oof_predictions.data(), res.oof_predictions.size() * sizeof(double));
  }
  if (out_stats_ints != nullptr) {
    out_stats_ints[0] = res.stats.num_members;
    out_stats_ints[1] = res.stats.slots_allocated;
    out_stats_ints[2] = res.stats.num_waves_initial;
    out_stats_ints[3] = res.stats.completed_iterations;
    out_stats_ints[4] = static_cast<int>(res.stats.total_trees_trained);
    out_stats_ints[5] = static_cast<int>(res.stats.idle_member_steps);
    out_stats_ints[6] = res.stats.shared_feature_sampling ? 1 : 0;
  }
  if (out_stats_doubles != nullptr) {
    out_stats_doubles[0] = res.stats.peak_vram_mb;
    out_stats_doubles[1] = res.stats.slot_init_ms;
    out_stats_doubles[2] = res.stats.train_ms;
  }
  if (out_time_limit_reached != nullptr) {
    *out_time_limit_reached = res.stats.time_limit_reached ? 1 : 0;
  }
#else
  (void)train_data; (void)base_parameters; (void)num_members; (void)member_param_overrides;
  (void)member_row_policies; (void)member_fold_ids; (void)member_row_params;
  (void)member_row_stochastic; (void)member_seeds; (void)member_max_iterations;
  (void)member_feature_masks; (void)member_oof_groups; (void)num_oof_groups;
  (void)member_apply_base_row_mult; (void)member_early_stopping_rounds; (void)member_valid_metric_kinds;
  (void)member_train_starts; (void)member_train_ends;
  (void)fold_ids; (void)base_row_mult; (void)base_row_mult_exempt_fold;
  (void)shared_feature_sampling; (void)num_iterations;
  (void)early_stopping_rounds; (void)early_stopping_mode; (void)return_oof; (void)oof_raw_score;
  (void)valid_metric_kind; (void)time_limit_sec; (void)out_boosters; (void)out_best_iterations;
  (void)out_global_best_iteration; (void)out_completed_iterations; (void)out_valid_metrics;
  (void)out_oof_preds; (void)out_oof_preds_cap; (void)out_member_train_priors; (void)out_stats_ints;
  (void)out_stats_doubles; (void)out_time_limit_reached;
  Log::Fatal("FLC_EnsembleTrainCUDAEx3 requires a CUDA build.");
#endif  // USE_CUDA
  API_END();
}

int FLC_EnsembleTrainCUDAEx2(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_row_policies,
    const int* member_fold_ids,
    const double* member_row_params,
    const int* member_row_stochastic,
    const uint32_t* member_seeds,
    const int* member_max_iterations,
    const uint8_t* member_feature_masks,
    const int* member_oof_groups,
    int num_oof_groups,
    const uint8_t* member_apply_base_row_mult,
    const int* member_early_stopping_rounds,
    const int* member_valid_metric_kinds,
    const int32_t* member_train_starts,
    const int32_t* member_train_ends,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    const uint8_t* base_row_mult_exempt_fold,
    int shared_feature_sampling,
    int num_iterations,
    int early_stopping_rounds,
    int early_stopping_mode,
    int return_oof,
    int oof_raw_score,
    int valid_metric_kind,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_global_best_iteration,
    int* out_completed_iterations,
    double* out_valid_metrics,
    double* out_oof_preds,
    int64_t out_oof_preds_cap,
    double* out_member_train_priors,
    int* out_stats_ints,
    double* out_stats_doubles) {
  return FLC_EnsembleTrainCUDAEx3(
      train_data, base_parameters, num_members, member_param_overrides, member_row_policies,
      member_fold_ids, member_row_params, member_row_stochastic, member_seeds, member_max_iterations,
      member_feature_masks, member_oof_groups, num_oof_groups, member_apply_base_row_mult,
      member_early_stopping_rounds, member_valid_metric_kinds, member_train_starts, member_train_ends,
      fold_ids, base_row_mult, base_row_mult_exempt_fold, shared_feature_sampling, num_iterations,
      early_stopping_rounds, early_stopping_mode, return_oof, oof_raw_score, valid_metric_kind, 0.0,
      out_boosters, out_best_iterations, out_global_best_iteration, out_completed_iterations,
      out_valid_metrics, out_oof_preds, out_oof_preds_cap, out_member_train_priors, out_stats_ints,
      out_stats_doubles, nullptr);
}

int FLC_EnsembleTrainCUDAEx(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_row_policies,
    const int* member_fold_ids,
    const double* member_row_params,
    const int* member_row_stochastic,
    const uint32_t* member_seeds,
    const int* member_max_iterations,
    const uint8_t* member_feature_masks,
    const int* member_oof_groups,
    int num_oof_groups,
    const uint8_t* member_apply_base_row_mult,
    const int* member_early_stopping_rounds,
    const int* member_valid_metric_kinds,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    const uint8_t* base_row_mult_exempt_fold,
    int shared_feature_sampling,
    int num_iterations,
    int early_stopping_rounds,
    int early_stopping_mode,
    int return_oof,
    int oof_raw_score,
    int valid_metric_kind,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_global_best_iteration,
    int* out_completed_iterations,
    double* out_valid_metrics,
    double* out_oof_preds,
    double* out_member_train_priors,
    int* out_stats_ints,
    double* out_stats_doubles) {
  return FLC_EnsembleTrainCUDAEx2(
      train_data, base_parameters, num_members, member_param_overrides, member_row_policies,
      member_fold_ids, member_row_params, member_row_stochastic, member_seeds,
      member_max_iterations, member_feature_masks, member_oof_groups, num_oof_groups,
      member_apply_base_row_mult, member_early_stopping_rounds, member_valid_metric_kinds,
      nullptr, nullptr, fold_ids, base_row_mult, base_row_mult_exempt_fold,
      shared_feature_sampling, num_iterations, early_stopping_rounds, early_stopping_mode,
      return_oof, oof_raw_score, valid_metric_kind, out_boosters, out_best_iterations,
      out_global_best_iteration, out_completed_iterations, out_valid_metrics, out_oof_preds,
      /*out_oof_preds_cap=*/-1, out_member_train_priors, out_stats_ints, out_stats_doubles);
}

int FLC_EnsembleTrainCUDA(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_row_policies,
    const int* member_fold_ids,
    const double* member_row_params,
    const int* member_row_stochastic,
    const uint32_t* member_seeds,
    const int* member_max_iterations,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    int shared_feature_sampling,
    int num_iterations,
    int early_stopping_rounds,
    int early_stopping_mode,
    int return_oof,
    int oof_raw_score,
    int valid_metric_kind,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_global_best_iteration,
    int* out_completed_iterations,
    double* out_valid_metrics,
    double* out_oof_preds,
    double* out_member_train_priors,
    int* out_stats_ints,
    double* out_stats_doubles) {
  return FLC_EnsembleTrainCUDAEx(
      train_data, base_parameters, num_members, member_param_overrides, member_row_policies,
      member_fold_ids, member_row_params, member_row_stochastic, member_seeds,
      member_max_iterations, nullptr, nullptr, 1, nullptr, nullptr, nullptr, fold_ids, base_row_mult, nullptr,
      shared_feature_sampling, num_iterations, early_stopping_rounds, early_stopping_mode, return_oof, oof_raw_score,
      valid_metric_kind, out_boosters, out_best_iterations, out_global_best_iteration,
      out_completed_iterations, out_valid_metrics, out_oof_preds, out_member_train_priors,
      out_stats_ints, out_stats_doubles);
}

int FLC_EnsembleMergeBoostersWithClassIntercepts(
    const BoosterHandle* member_handles,
    int num_members,
    const double* weights,
    const int* num_iterations,
    int strided_members,
    const double* class_intercepts,
    int num_class_intercepts,
    BoosterHandle* out_booster) {
  return FLC_EnsembleMergeBoostersWithClassInterceptsEx(
      member_handles, num_members, weights, num_iterations, strided_members, class_intercepts, num_class_intercepts,
      /*forest_shares_as_margins=*/0, out_booster);
}

int FLC_EnsembleMergeBoostersWithClassInterceptsEx(
    const BoosterHandle* member_handles,
    int num_members,
    const double* weights,
    const int* num_iterations,
    int strided_members,
    const double* class_intercepts,
    int num_class_intercepts,
    int forest_shares_as_margins,
    BoosterHandle* out_booster) {
  return FLC_EnsembleMergeBoostersWithClassInterceptsEx2(
      member_handles, num_members, weights, num_iterations, strided_members, class_intercepts, num_class_intercepts,
      forest_shares_as_margins, /*multiclass_softmax_output=*/0, out_booster);
}

int FLC_EnsembleMergeBoostersWithClassInterceptsEx2(
    const BoosterHandle* member_handles,
    int num_members,
    const double* weights,
    const int* num_iterations,
    int strided_members,
    const double* class_intercepts,
    int num_class_intercepts,
    int forest_shares_as_margins,
    int multiclass_softmax_output,
    BoosterHandle* out_booster) {
  API_BEGIN();
  using Falcata::GBDT;
  CHECK_NOTNULL(member_handles);
  CHECK_GT(num_members, 0);
  CHECK_NOTNULL(out_booster);
  if (strided_members != 0 && num_class_intercepts > 0) {
    Log::Fatal("FLC_EnsembleMergeBoostersWithClassIntercepts: class_intercepts requires strided_members == 0.");
  }
  std::vector<const GBDT*> gbdts(static_cast<size_t>(num_members), nullptr);
  std::vector<double> w(static_cast<size_t>(num_members), 1.0 / static_cast<double>(num_members));
  std::vector<int> niters;
  if (num_iterations != nullptr) {
    niters.assign(num_iterations, num_iterations + num_members);
  }
  std::vector<double> cb;
  if (num_class_intercepts > 0) {
    CHECK_NOTNULL(class_intercepts);
    cb.assign(class_intercepts, class_intercepts + num_class_intercepts);
  }
  for (int k = 0; k < num_members; ++k) {
    CHECK_NOTNULL(member_handles[k]);
    const Booster* b = reinterpret_cast<const Booster*>(member_handles[k]);
    const GBDT* g = dynamic_cast<const GBDT*>(b->GetBoosting());
    CHECK_NOTNULL(g);
    gbdts[static_cast<size_t>(k)] = g;
    if (weights != nullptr) {
      w[static_cast<size_t>(k)] = weights[k];
    }
  }
  std::unique_ptr<GBDT> merged = GBDT::BuildMergedEnsemble(
      gbdts, w, strided_members != 0, niters, 0.0, cb, forest_shares_as_margins != 0,
      multiclass_softmax_output != 0);
  auto out = std::unique_ptr<Booster>(new Booster(std::move(merged)));
  *out_booster = out.release();
  API_END();
}

int FLC_EnsembleMergeBoostersWithIntercept(
    const BoosterHandle* member_handles,
    int num_members,
    const double* weights,
    const int* num_iterations,
    int strided_members,
    double intercept,
    BoosterHandle* out_booster) {
  API_BEGIN();
  using Falcata::GBDT;
  CHECK_NOTNULL(member_handles);
  CHECK_GT(num_members, 0);
  CHECK_NOTNULL(out_booster);
  if (strided_members != 0 && intercept != 0.0) {
    Log::Fatal("FLC_EnsembleMergeBoostersWithIntercept: non-zero intercept is only supported when strided_members == 0.");
  }
  std::vector<const GBDT*> gbdts(static_cast<size_t>(num_members), nullptr);
  std::vector<double> w(static_cast<size_t>(num_members), 1.0 / static_cast<double>(num_members));
  std::vector<int> niters;
  if (num_iterations != nullptr) {
    niters.assign(num_iterations, num_iterations + num_members);
  }
  for (int k = 0; k < num_members; ++k) {
    CHECK_NOTNULL(member_handles[k]);
    const Booster* b = reinterpret_cast<const Booster*>(member_handles[k]);
    const GBDT* g = dynamic_cast<const GBDT*>(b->GetBoosting());
    CHECK_NOTNULL(g);
    gbdts[static_cast<size_t>(k)] = g;
    if (weights != nullptr) {
      w[static_cast<size_t>(k)] = weights[k];
    }
  }
  std::unique_ptr<GBDT> merged = GBDT::BuildMergedEnsemble(gbdts, w, strided_members != 0, niters, intercept);
  auto out = std::unique_ptr<Booster>(new Booster(std::move(merged)));
  *out_booster = out.release();
  API_END();
}

int FLC_EnsembleMergeBoosters(
    const BoosterHandle* member_handles,
    int num_members,
    const double* weights,
    const int* num_iterations,
    int strided_members,
    BoosterHandle* out_booster) {
  return FLC_EnsembleMergeBoostersWithIntercept(
      member_handles, num_members, weights, num_iterations, strided_members, 0.0, out_booster);
}

int FLC_BuildFoldIds(int64_t num_data,
                     int32_t nfold,
                     int mode,
                     int shuffle,
                     uint64_t seed,
                     const double* labels,
                     const int64_t* groups,
                     int32_t* out_fold_ids) {
  API_BEGIN();
  Falcata::BuildFoldIds(num_data, nfold, mode, shuffle, seed, labels, groups, out_fold_ids);
  API_END();
}

int FLC_BuildTimeSeriesSplits(int32_t num_data,
                              int32_t n_splits,
                              int32_t max_train_size,
                              int32_t test_size,
                              int32_t gap,
                              int32_t* out_train_starts,
                              int32_t* out_train_ends,
                              int32_t* out_test_starts,
                              int32_t* out_test_ends) {
  API_BEGIN();
  CHECK_NOTNULL(out_train_starts);
  CHECK_NOTNULL(out_train_ends);
  CHECK_NOTNULL(out_test_starts);
  CHECK_NOTNULL(out_test_ends);
  if (n_splits < 2) {
    Log::Fatal("FLC_BuildTimeSeriesSplits: n_splits must be >= 2, got %d.", n_splits);
  }
  if (gap < 0) {
    Log::Fatal("FLC_BuildTimeSeriesSplits: gap must be >= 0, got %d.", gap);
  }
  const int64_t n = static_cast<int64_t>(num_data);
  const int64_t n_folds = static_cast<int64_t>(n_splits) + 1;
  if (n_folds > n) {
    Log::Fatal("FLC_BuildTimeSeriesSplits: cannot have number of folds=%" PRId64 " greater than num_data=%" PRId64 ".",
               n_folds, n);
  }
  const int64_t eff_test_size = (test_size > 0) ? static_cast<int64_t>(test_size) : (n / n_folds);
  const int64_t test_starts_begin = n - static_cast<int64_t>(n_splits) * eff_test_size;
  if (test_starts_begin - static_cast<int64_t>(gap) <= 0) {
    Log::Fatal("FLC_BuildTimeSeriesSplits: too many splits=%d for num_data=%" PRId64
               " with test_size=%" PRId64 " and gap=%d.",
               n_splits, n, eff_test_size, gap);
  }
  for (int32_t i = 0; i < n_splits; ++i) {
    const int64_t te_s = test_starts_begin + static_cast<int64_t>(i) * eff_test_size;
    const int64_t te_e = te_s + eff_test_size;
    const int64_t tr_e = te_s - static_cast<int64_t>(gap);
    const int64_t tr_s = (max_train_size > 0 && static_cast<int64_t>(max_train_size) < tr_e)
                             ? (tr_e - static_cast<int64_t>(max_train_size))
                             : 0;
    out_train_starts[i] = static_cast<int32_t>(tr_s);
    out_train_ends[i] = static_cast<int32_t>(tr_e);
    out_test_starts[i] = static_cast<int32_t>(te_s);
    out_test_ends[i] = static_cast<int32_t>(te_e);
  }
  API_END();
}

int FLC_BuildFoldIdsFromDataset(DatasetHandle handle,
                                int32_t nfold,
                                int mode,
                                int shuffle,
                                uint64_t seed,
                                int32_t* out_fold_ids) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  const Dataset* ds = reinterpret_cast<const Dataset*>(handle);
  const int64_t num_data = static_cast<int64_t>(ds->num_data());
  if (mode == C_API_CV_FOLD_STRATIFIED) {
    const Falcata::label_t* raw_labels = ds->metadata().label();
    if (raw_labels == nullptr) {
      Log::Fatal("FLC_BuildFoldIdsFromDataset: dataset has no label for stratified CV");
    }
    std::vector<double> labels_d(static_cast<size_t>(num_data));
    for (int64_t i = 0; i < num_data; ++i) {
      labels_d[static_cast<size_t>(i)] = static_cast<double>(raw_labels[i]);
    }
    Falcata::BuildFoldIds(num_data, nfold, mode, shuffle, seed, labels_d.data(), nullptr, out_fold_ids);
  } else if (mode == C_API_CV_FOLD_GROUP) {
    const Falcata::data_size_t* boundaries = ds->metadata().query_boundaries();
    const Falcata::data_size_t num_queries = ds->metadata().num_queries();
    if (boundaries == nullptr || num_queries <= 0) {
      Log::Fatal("FLC_BuildFoldIdsFromDataset: dataset has no query group metadata for group CV");
    }
    if (boundaries[0] != 0 || static_cast<int64_t>(boundaries[num_queries]) != num_data) {
      Log::Fatal("FLC_BuildFoldIdsFromDataset: query boundaries [%d..%d] do not span [0..%" PRId64 "]",
                 boundaries[0], boundaries[num_queries], num_data);
    }
    std::vector<int64_t> groups(static_cast<size_t>(num_data), 0);
    for (Falcata::data_size_t q = 0; q < num_queries; ++q) {
      const Falcata::data_size_t begin = boundaries[q];
      const Falcata::data_size_t end = boundaries[q + 1];
      if (begin < 0 || end < begin || static_cast<int64_t>(end) > num_data) {
        Log::Fatal("FLC_BuildFoldIdsFromDataset: invalid query boundaries [%d, %d) for num_data=%" PRId64,
                   begin, end, num_data);
      }
      for (Falcata::data_size_t i = begin; i < end; ++i) {
        groups[static_cast<size_t>(i)] = static_cast<int64_t>(q);
      }
    }
    Falcata::BuildFoldIds(num_data, nfold, mode, shuffle, seed, nullptr, groups.data(), out_fold_ids);
  } else {
    Falcata::BuildFoldIds(num_data, nfold, mode, shuffle, seed, nullptr, nullptr, out_fold_ids);
  }
  API_END();
}

int FLC_EnsembleClassifyOverride(const char* param_name, int* out_class) {
  API_BEGIN();
  CHECK_NOTNULL(param_name);
  CHECK_NOTNULL(out_class);
  *out_class = Falcata::ClassifyEnsembleOverrideKey(std::string(param_name));
  API_END();
}

int FLC_EnsembleClassifyOverrides(int num_keys,
                                  const char* const* keys,
                                  int* out_classes) {
  API_BEGIN();
  if (num_keys < 0) {
    Log::Fatal("FLC_EnsembleClassifyOverrides: num_keys (%d) must be >= 0", num_keys);
  }
  if (num_keys > 0) {
    CHECK_NOTNULL(keys);
    CHECK_NOTNULL(out_classes);
  }
  for (int i = 0; i < num_keys; ++i) {
    CHECK_NOTNULL(keys[i]);
    out_classes[i] = Falcata::ClassifyEnsembleOverrideKey(std::string(keys[i]));
  }
  API_END();
}

namespace {

int EnsembleTrainHostOrMetalEx3(
    bool use_metal,
    const char* api_name,
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_row_policies,
    const int* member_fold_ids,
    const double* member_row_params,
    const int* member_row_stochastic,
    const uint32_t* member_seeds,
    const int* member_max_iterations,
    const uint8_t* member_feature_masks,
    const int* member_oof_groups,
    int num_oof_groups,
    const uint8_t* member_apply_base_row_mult,
    const int* member_early_stopping_rounds,
    const int* member_valid_metric_kinds,
    const int32_t* member_train_starts,
    const int32_t* member_train_ends,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    const uint8_t* base_row_mult_exempt_fold,
    int shared_feature_sampling,
    int num_iterations,
    int early_stopping_rounds,
    int early_stopping_mode,
    int return_oof,
    int oof_raw_score,
    int valid_metric_kind,
    double time_limit_sec,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_global_best_iteration,
    int* out_completed_iterations,
    double* out_valid_metrics,
    double* out_oof_preds,
    int64_t out_oof_preds_cap,
    double* out_member_train_priors,
    int* out_stats_ints,
    double* out_stats_doubles,
    int* out_time_limit_reached) {
  API_BEGIN();
  using Falcata::CpuEnsembleMemberSpec;
  using Falcata::CpuEnsembleTrainResult;
  using Falcata::RowMultPolicy;
  CHECK_NOTNULL(train_data);
  CHECK_GT(num_members, 0);
  CHECK_NOTNULL(out_boosters);
  const Dataset* ds = reinterpret_cast<const Dataset*>(train_data);
  const int num_total_features = ds->num_total_features();
  std::vector<CpuEnsembleMemberSpec> specs(static_cast<size_t>(num_members));
  for (int k = 0; k < num_members; ++k) {
    auto& sp = specs[static_cast<size_t>(k)];
    if (member_param_overrides != nullptr && member_param_overrides[k] != nullptr) {
      sp.param_override = std::string(member_param_overrides[k]);
    }
    if (member_row_policies != nullptr) {
      sp.row_policy = static_cast<RowMultPolicy>(member_row_policies[k]);
    }
    if (member_fold_ids != nullptr) {
      sp.fold_id = member_fold_ids[k];
    }
    if (member_row_params != nullptr) {
      sp.row_param = member_row_params[k];
    }
    if (member_row_stochastic != nullptr) {
      sp.row_stochastic = (member_row_stochastic[k] != 0);
    }
    if (member_seeds != nullptr) {
      sp.member_seed = member_seeds[k];
      sp.has_member_seed = true;
    }
    if (member_max_iterations != nullptr) {
      sp.max_iterations = member_max_iterations[k];
    }
    if (member_feature_masks != nullptr && num_total_features > 0) {
      const uint8_t* row = member_feature_masks + static_cast<size_t>(k) * static_cast<size_t>(num_total_features);
      sp.allowed_features.assign(row, row + num_total_features);
    }
    if (member_oof_groups != nullptr) {
      sp.oof_group = member_oof_groups[k];
    }
    if (member_apply_base_row_mult != nullptr) {
      sp.apply_base_row_mult = (member_apply_base_row_mult[k] != 0u);
    }
    if (member_early_stopping_rounds != nullptr) {
      sp.early_stopping_rounds = member_early_stopping_rounds[k];
    }
    if (member_valid_metric_kinds != nullptr) {
      sp.valid_metric_kind = member_valid_metric_kinds[k];
    }
    if (member_train_starts != nullptr) {
      sp.train_start = static_cast<Falcata::data_size_t>(member_train_starts[k]);
    }
    if (member_train_ends != nullptr) {
      sp.train_end = static_cast<Falcata::data_size_t>(member_train_ends[k]);
    }
  }
  const int eff_oof_groups = (member_oof_groups != nullptr && num_oof_groups > 0) ? num_oof_groups : 1;
  // Validate OOF buffer capacity before launching training (matching FLC_EnsembleTrainCUDAEx3).
  if (out_oof_preds != nullptr && return_oof != 0 && fold_ids != nullptr && out_oof_preds_cap >= 0) {
    Config pre_cfg;
    if (base_parameters != nullptr && base_parameters[0] != '\0') {
      auto pre_map = Config::Str2Map(base_parameters);
      if (use_metal) {
        Falcata::ParameterAlias::KeyAliasTransform(&pre_map);
        pre_map["device_type"] = "metal";
      }
      pre_cfg.Set(pre_map);
    }
    const int pre_nc = (pre_cfg.objective == std::string("multiclass") ||
                        pre_cfg.objective == std::string("softmax"))
                           ? std::max(1, pre_cfg.num_class)
                           : 1;
    const size_t req_oof = Falcata::CheckedEnsembleOOFElements(
        ds->num_data(), eff_oof_groups, pre_nc, api_name);
    if (static_cast<size_t>(out_oof_preds_cap) < req_oof) {
      Log::Fatal("%s: out_oof_preds_cap=%" PRId64 " is smaller than required OOF size %zu.",
                 api_name, out_oof_preds_cap, req_oof);
    }
  }
  const std::string base_str = (base_parameters != nullptr) ? std::string(base_parameters) : std::string();
  CpuEnsembleTrainResult res =
      use_metal
          ? Falcata::TrainEnsembleMetal(
                ds, base_str, specs, fold_ids, base_row_mult, num_iterations, early_stopping_rounds,
                early_stopping_mode, return_oof != 0, oof_raw_score != 0, valid_metric_kind,
                eff_oof_groups, base_row_mult_exempt_fold, /*need_valid_metrics=*/out_valid_metrics != nullptr,
                time_limit_sec, shared_feature_sampling != 0)
          : Falcata::TrainEnsembleCPU(
                ds, base_str, specs, fold_ids, base_row_mult, num_iterations, early_stopping_rounds,
                early_stopping_mode, return_oof != 0, oof_raw_score != 0, valid_metric_kind,
                eff_oof_groups, base_row_mult_exempt_fold, /*need_valid_metrics=*/out_valid_metrics != nullptr,
                time_limit_sec, shared_feature_sampling != 0);

  if (out_oof_preds != nullptr && !res.oof_predictions.empty() &&
      out_oof_preds_cap >= 0 && static_cast<size_t>(out_oof_preds_cap) < res.oof_predictions.size()) {
    Log::Fatal("%s: out_oof_preds_cap=%" PRId64 " is smaller than required OOF size %zu.",
               api_name, out_oof_preds_cap, res.oof_predictions.size());
  }

  std::vector<std::unique_ptr<Booster>> wrapped(static_cast<size_t>(num_members));
  for (int k = 0; k < num_members; ++k) {
    wrapped[static_cast<size_t>(k)].reset(new Booster(std::move(res.models[static_cast<size_t>(k)])));
  }
  for (int k = 0; k < num_members; ++k) {
    out_boosters[k] = wrapped[static_cast<size_t>(k)].release();
    if (out_best_iterations != nullptr) {
      out_best_iterations[k] = res.best_iterations[static_cast<size_t>(k)];
    }
    if (out_member_train_priors != nullptr) {
      out_member_train_priors[k] = res.member_train_priors[static_cast<size_t>(k)];
    }
  }
  if (out_global_best_iteration != nullptr) {
    *out_global_best_iteration = res.global_best_iteration;
  }
  if (out_completed_iterations != nullptr) {
    *out_completed_iterations = res.stats.completed_iterations;
  }
  if (out_valid_metrics != nullptr && !res.valid_metrics.empty()) {
    std::memcpy(out_valid_metrics, res.valid_metrics.data(), res.valid_metrics.size() * sizeof(double));
  }
  if (out_oof_preds != nullptr && !res.oof_predictions.empty()) {
    std::memcpy(out_oof_preds, res.oof_predictions.data(), res.oof_predictions.size() * sizeof(double));
  }
  if (out_stats_ints != nullptr) {
    out_stats_ints[0] = res.stats.num_members;
    out_stats_ints[1] = res.stats.slots_allocated;
    out_stats_ints[2] = res.stats.num_waves_initial;
    out_stats_ints[3] = res.stats.completed_iterations;
    out_stats_ints[4] = static_cast<int>(res.stats.total_trees_trained);
    out_stats_ints[5] = static_cast<int>(res.stats.idle_member_steps);
    out_stats_ints[6] = res.stats.shared_feature_sampling ? 1 : 0;
  }
  if (out_stats_doubles != nullptr) {
    out_stats_doubles[0] = res.stats.peak_vram_mb;
    out_stats_doubles[1] = res.stats.slot_init_ms;
    out_stats_doubles[2] = res.stats.train_ms;
  }
  if (out_time_limit_reached != nullptr) {
    *out_time_limit_reached = res.stats.time_limit_reached ? 1 : 0;
  }
  API_END();
}

}  // namespace

int FLC_EnsembleTrainCPUEx3(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_row_policies,
    const int* member_fold_ids,
    const double* member_row_params,
    const int* member_row_stochastic,
    const uint32_t* member_seeds,
    const int* member_max_iterations,
    const uint8_t* member_feature_masks,
    const int* member_oof_groups,
    int num_oof_groups,
    const uint8_t* member_apply_base_row_mult,
    const int* member_early_stopping_rounds,
    const int* member_valid_metric_kinds,
    const int32_t* member_train_starts,
    const int32_t* member_train_ends,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    const uint8_t* base_row_mult_exempt_fold,
    int shared_feature_sampling,
    int num_iterations,
    int early_stopping_rounds,
    int early_stopping_mode,
    int return_oof,
    int oof_raw_score,
    int valid_metric_kind,
    double time_limit_sec,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_global_best_iteration,
    int* out_completed_iterations,
    double* out_valid_metrics,
    double* out_oof_preds,
    int64_t out_oof_preds_cap,
    double* out_member_train_priors,
    int* out_stats_ints,
    double* out_stats_doubles,
    int* out_time_limit_reached) {
  return EnsembleTrainHostOrMetalEx3(
      /*use_metal=*/false, "FLC_EnsembleTrainCPUEx3", train_data, base_parameters, num_members,
      member_param_overrides, member_row_policies, member_fold_ids, member_row_params,
      member_row_stochastic, member_seeds, member_max_iterations, member_feature_masks,
      member_oof_groups, num_oof_groups, member_apply_base_row_mult, member_early_stopping_rounds,
      member_valid_metric_kinds, member_train_starts, member_train_ends, fold_ids, base_row_mult,
      base_row_mult_exempt_fold, shared_feature_sampling, num_iterations, early_stopping_rounds,
      early_stopping_mode, return_oof, oof_raw_score, valid_metric_kind, time_limit_sec,
      out_boosters, out_best_iterations, out_global_best_iteration, out_completed_iterations,
      out_valid_metrics, out_oof_preds, out_oof_preds_cap, out_member_train_priors,
      out_stats_ints, out_stats_doubles, out_time_limit_reached);
}

int FLC_EnsembleTrainCPUEx2(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_row_policies,
    const int* member_fold_ids,
    const double* member_row_params,
    const int* member_row_stochastic,
    const uint32_t* member_seeds,
    const int* member_max_iterations,
    const uint8_t* member_feature_masks,
    const int* member_oof_groups,
    int num_oof_groups,
    const uint8_t* member_apply_base_row_mult,
    const int* member_early_stopping_rounds,
    const int* member_valid_metric_kinds,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    const uint8_t* base_row_mult_exempt_fold,
    int num_iterations,
    int early_stopping_rounds,
    int early_stopping_mode,
    int return_oof,
    int oof_raw_score,
    int valid_metric_kind,
    double time_limit_sec,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_global_best_iteration,
    int* out_completed_iterations,
    double* out_valid_metrics,
    double* out_oof_preds,
    double* out_member_train_priors,
    int* out_stats_ints,
    double* out_stats_doubles,
    int* out_time_limit_reached) {
  API_BEGIN();
  if (train_data == nullptr) {
    Log::Fatal("FLC_EnsembleTrainCPUEx2: train_data must be non-null.");
  }
  const Dataset* ds = reinterpret_cast<const Dataset*>(train_data);
  if (base_parameters != nullptr && base_parameters[0] != '\0') {
    Config pre_cfg;
    pre_cfg.Set(Config::Str2Map(base_parameters));
    if (pre_cfg.objective == std::string("multiclass") ||
        pre_cfg.objective == std::string("softmax") ||
        pre_cfg.num_class > 1) {
      Log::Fatal("FLC_EnsembleTrainCPUEx2: multiclass objectives require FLC_EnsembleTrainCPUEx3 "
                 "(which accepts out_oof_preds_cap for num_class-sized OOF buffers).");
    }
  }
  const int eff_oof_groups = (member_oof_groups != nullptr && num_oof_groups > 0) ? num_oof_groups : 1;
  const int64_t legacy_oof_cap =
      (out_oof_preds != nullptr && return_oof != 0 && fold_ids != nullptr)
          ? static_cast<int64_t>(eff_oof_groups) * static_cast<int64_t>(ds->num_data())
          : -1;
  return FLC_EnsembleTrainCPUEx3(
      train_data, base_parameters, num_members, member_param_overrides,
      member_row_policies, member_fold_ids, member_row_params, member_row_stochastic,
      member_seeds, member_max_iterations, member_feature_masks, member_oof_groups,
      num_oof_groups, member_apply_base_row_mult, member_early_stopping_rounds,
      member_valid_metric_kinds, nullptr, nullptr, fold_ids, base_row_mult,
      base_row_mult_exempt_fold, 0, num_iterations, early_stopping_rounds,
      early_stopping_mode, return_oof, oof_raw_score, valid_metric_kind,
      time_limit_sec, out_boosters, out_best_iterations, out_global_best_iteration,
      out_completed_iterations, out_valid_metrics, out_oof_preds, legacy_oof_cap,
      out_member_train_priors, out_stats_ints, out_stats_doubles, out_time_limit_reached);
  API_END();
}

int FLC_EnsembleTrainCPUEx(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_row_policies,
    const int* member_fold_ids,
    const double* member_row_params,
    const int* member_row_stochastic,
    const uint32_t* member_seeds,
    const int* member_max_iterations,
    const uint8_t* member_feature_masks,
    const int* member_oof_groups,
    int num_oof_groups,
    const uint8_t* member_apply_base_row_mult,
    const int* member_early_stopping_rounds,
    const int* member_valid_metric_kinds,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    const uint8_t* base_row_mult_exempt_fold,
    int num_iterations,
    int early_stopping_rounds,
    int early_stopping_mode,
    int return_oof,
    int oof_raw_score,
    int valid_metric_kind,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_global_best_iteration,
    int* out_completed_iterations,
    double* out_valid_metrics,
    double* out_oof_preds,
    double* out_member_train_priors,
    int* out_stats_ints,
    double* out_stats_doubles) {
  return FLC_EnsembleTrainCPUEx2(
      train_data, base_parameters, num_members, member_param_overrides, member_row_policies,
      member_fold_ids, member_row_params, member_row_stochastic, member_seeds, member_max_iterations,
      member_feature_masks, member_oof_groups, num_oof_groups, member_apply_base_row_mult,
      member_early_stopping_rounds, member_valid_metric_kinds, fold_ids, base_row_mult,
      base_row_mult_exempt_fold, num_iterations, early_stopping_rounds, early_stopping_mode,
      return_oof, oof_raw_score, valid_metric_kind, 0.0, out_boosters, out_best_iterations,
      out_global_best_iteration, out_completed_iterations, out_valid_metrics, out_oof_preds,
      out_member_train_priors, out_stats_ints, out_stats_doubles, nullptr);
}

int FLC_EnsembleTrainCPU(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_row_policies,
    const int* member_fold_ids,
    const double* member_row_params,
    const int* member_row_stochastic,
    const uint32_t* member_seeds,
    const int* member_max_iterations,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    int num_iterations,
    int early_stopping_rounds,
    int early_stopping_mode,
    int return_oof,
    int oof_raw_score,
    int valid_metric_kind,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_global_best_iteration,
    int* out_completed_iterations,
    double* out_valid_metrics,
    double* out_oof_preds,
    double* out_member_train_priors,
    int* out_stats_ints,
    double* out_stats_doubles) {
  return FLC_EnsembleTrainCPUEx(
      train_data, base_parameters, num_members, member_param_overrides, member_row_policies,
      member_fold_ids, member_row_params, member_row_stochastic, member_seeds,
      member_max_iterations, nullptr, nullptr, 1, nullptr, nullptr, nullptr, fold_ids, base_row_mult, nullptr,
      num_iterations, early_stopping_rounds, early_stopping_mode, return_oof, oof_raw_score,
      valid_metric_kind, out_boosters, out_best_iterations, out_global_best_iteration,
      out_completed_iterations, out_valid_metrics, out_oof_preds, out_member_train_priors,
      out_stats_ints, out_stats_doubles);
}

int FLC_EnsembleTrainMetalEx3(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_row_policies,
    const int* member_fold_ids,
    const double* member_row_params,
    const int* member_row_stochastic,
    const uint32_t* member_seeds,
    const int* member_max_iterations,
    const uint8_t* member_feature_masks,
    const int* member_oof_groups,
    int num_oof_groups,
    const uint8_t* member_apply_base_row_mult,
    const int* member_early_stopping_rounds,
    const int* member_valid_metric_kinds,
    const int32_t* member_train_starts,
    const int32_t* member_train_ends,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    const uint8_t* base_row_mult_exempt_fold,
    int shared_feature_sampling,
    int num_iterations,
    int early_stopping_rounds,
    int early_stopping_mode,
    int return_oof,
    int oof_raw_score,
    int valid_metric_kind,
    double time_limit_sec,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_global_best_iteration,
    int* out_completed_iterations,
    double* out_valid_metrics,
    double* out_oof_preds,
    int64_t out_oof_preds_cap,
    double* out_member_train_priors,
    int* out_stats_ints,
    double* out_stats_doubles,
    int* out_time_limit_reached) {
#ifdef USE_METAL
  return EnsembleTrainHostOrMetalEx3(
      /*use_metal=*/true, "FLC_EnsembleTrainMetalEx3", train_data, base_parameters, num_members,
      member_param_overrides, member_row_policies, member_fold_ids, member_row_params,
      member_row_stochastic, member_seeds, member_max_iterations, member_feature_masks,
      member_oof_groups, num_oof_groups, member_apply_base_row_mult, member_early_stopping_rounds,
      member_valid_metric_kinds, member_train_starts, member_train_ends, fold_ids, base_row_mult,
      base_row_mult_exempt_fold, shared_feature_sampling, num_iterations, early_stopping_rounds,
      early_stopping_mode, return_oof, oof_raw_score, valid_metric_kind, time_limit_sec,
      out_boosters, out_best_iterations, out_global_best_iteration, out_completed_iterations,
      out_valid_metrics, out_oof_preds, out_oof_preds_cap, out_member_train_priors,
      out_stats_ints, out_stats_doubles, out_time_limit_reached);
#else
  API_BEGIN();
  (void)train_data; (void)base_parameters; (void)num_members; (void)member_param_overrides;
  (void)member_row_policies; (void)member_fold_ids; (void)member_row_params;
  (void)member_row_stochastic; (void)member_seeds; (void)member_max_iterations;
  (void)member_feature_masks; (void)member_oof_groups; (void)num_oof_groups;
  (void)member_apply_base_row_mult; (void)member_early_stopping_rounds; (void)member_valid_metric_kinds;
  (void)member_train_starts; (void)member_train_ends;
  (void)fold_ids; (void)base_row_mult; (void)base_row_mult_exempt_fold;
  (void)shared_feature_sampling; (void)num_iterations;
  (void)early_stopping_rounds; (void)early_stopping_mode; (void)return_oof; (void)oof_raw_score;
  (void)valid_metric_kind; (void)time_limit_sec; (void)out_boosters; (void)out_best_iterations;
  (void)out_global_best_iteration; (void)out_completed_iterations; (void)out_valid_metrics;
  (void)out_oof_preds; (void)out_oof_preds_cap; (void)out_member_train_priors; (void)out_stats_ints;
  (void)out_stats_doubles; (void)out_time_limit_reached;
  Log::Fatal("FLC_EnsembleTrainMetalEx3 requires a Metal build.");
  API_END();
#endif  // USE_METAL
}

int FLC_EnsembleTrainMetal(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_row_policies,
    const int* member_fold_ids,
    const double* member_row_params,
    const int* member_row_stochastic,
    const uint32_t* member_seeds,
    const int* member_max_iterations,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    int num_iterations,
    int early_stopping_rounds,
    int early_stopping_mode,
    int return_oof,
    int oof_raw_score,
    int valid_metric_kind,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_global_best_iteration,
    int* out_completed_iterations,
    double* out_valid_metrics,
    double* out_oof_preds,
    double* out_member_train_priors,
    int* out_stats_ints,
    double* out_stats_doubles) {
  return FLC_EnsembleTrainMetalEx3(
      train_data, base_parameters, num_members, member_param_overrides, member_row_policies,
      member_fold_ids, member_row_params, member_row_stochastic, member_seeds,
      member_max_iterations, nullptr, nullptr, 1, nullptr, nullptr, nullptr, nullptr, nullptr,
      fold_ids, base_row_mult, nullptr, 0, num_iterations, early_stopping_rounds,
      early_stopping_mode, return_oof, oof_raw_score, valid_metric_kind, 0.0,
      out_boosters, out_best_iterations, out_global_best_iteration, out_completed_iterations,
      out_valid_metrics, out_oof_preds, /*out_oof_preds_cap=*/-1, out_member_train_priors,
      out_stats_ints, out_stats_doubles, nullptr);
}
