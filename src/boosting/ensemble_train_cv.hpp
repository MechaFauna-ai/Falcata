/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_ENSEMBLE_TRAIN_CV_HPP_
#define FALCATA_SRC_BOOSTING_ENSEMBLE_TRAIN_CV_HPP_

#include <Falcata/boosting.h>
#include <Falcata/c_api.h>
#include <Falcata/cat_ctr_pool.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/metric.h>
#include <Falcata/objective_function.h>
#include <Falcata/utils/deadline_clock.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Falcata/utils/row_mult.hpp>
#include "../io/cat_ctr_transform.hpp"
#include "gbdt.h"

namespace Falcata {

struct NestedCatCTRConfig {
  const void* raw_data = nullptr;
  int raw_data_type = C_API_DTYPE_FLOAT32;
  int64_t raw_nrow = 0;
  int32_t raw_ncol = 0;
  int raw_is_row_major = 1;
  std::vector<int32_t> cat_cols;
  int max_order = 2;
  int max_pairs = -1;
  int pair_selection_mode = 0;  // 0 = supervised target variance, 1 = unsupervised MI/joint-entropy
  std::vector<double> priors;
  int num_priors = -1;  // < 0 = auto, 0 = default {1.0, 10.0}, > 0 = explicit priors
  int inner_nfold = 0;  // 0 = OTS (n_perms); >= 2 = inner K-fold OOF on each outer fold's train split
  int n_perms = 1;
  uint64_t seed = 0;
  int use_cuda = 0;
  int gpu_device_id = 0;
};

inline uint64_t NestedCTRSplitMix64(uint64_t* state) {
  uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

struct FoldMemberSpec {
  std::string param_override;
  int fold_id = -1;
  int max_iterations = -1;
  int early_stopping_rounds = -1;
  int oof_group = 0;
  std::vector<uint8_t> allowed_features;
  RowMultPolicy row_policy = RowMultPolicy::kAll;
  double row_param = 1.0;
  uint32_t member_seed = 0u;
  bool has_member_seed = false;
};

/*!
 * \brief Rows and weights of a cross-entropy head that learns from part of the rows but is scored on all of them.
 *
 * A fold without any training row gets label 0.5 and unit weights, which fit a constant raw score of 0. A validation
 * fold without any weighted row trains without early stopping, because there is nothing to score it on.
 */
struct FoldRowOptions {
  const uint8_t* train_rows = nullptr;  // 1 = the row may be used for training; one entry per row
  std::vector<double> weight_scale;     // factor on the training weights of each fold
};

struct FoldMemberTrainResult {
  std::vector<std::unique_ptr<Boosting>> models;
  std::vector<int> best_iterations;
  // trees each member trained; its model can have fewer (GBDT::FoldModelIterations)
  std::vector<int64_t> member_trees_trained;
  std::vector<double> oof_predictions;
  int num_output_classes = 1;
  int64_t total_trees_trained = 0;
  double train_ms = 0.0;
  bool time_limit_reached = false;
};

inline size_t CheckedEnsembleOOFElements(const data_size_t num_data,
                                         const int eff_oof_groups,
                                         const int num_classes,
                                         const char* caller) {
  if (num_data <= 0 || eff_oof_groups <= 0 || num_classes <= 0) {
    Log::Fatal("%s: invalid OOF dimensions (%d, %d, %d)", caller, num_data, eff_oof_groups, num_classes);
  }
  const size_t a = static_cast<size_t>(num_data);
  const size_t b = static_cast<size_t>(eff_oof_groups);
  const size_t c = static_cast<size_t>(num_classes);
  const size_t max_elems = std::min<size_t>(
      static_cast<size_t>(std::numeric_limits<int64_t>::max()),
      std::vector<double>().max_size());
  if (a > max_elems / b) {
    Log::Fatal("%s: OOF buffer dimensions (%zu x %zu x %zu) overflow", caller, a, b, c);
  }
  const size_t ab = a * b;
  if (ab > max_elems / c) {
    Log::Fatal("%s: OOF buffer dimensions (%zu x %zu x %zu) overflow", caller, a, b, c);
  }
  return ab * c;
}

/*!
 * \brief Native C++ CV trainer for general GBDT/RF/DART members (including ``linear_tree=true``
 *        and ``objective=multiclass`` on BOTH CUDA GPU and CPU) sharing ONE parent Dataset.
 *
 * Builds deduplicated per-fold train/valid Dataset subsets ONCE via ``CopyFeatureMapperFrom`` +
 * ``CopySubrow`` (which copies both CUDA column data and raw numeric data for linear trees),
 * trains each member natively with GPU/CPU validation early stopping, and fills row-major OOF
 * raw margins ``(num_data, num_oof_groups, num_class)`` directly in C++.
 */
inline FoldMemberTrainResult TrainEnsembleFoldMembers(
    const Dataset* train_data,
    const std::string& base_parameters,
    const std::vector<FoldMemberSpec>& specs,
    const uint8_t* fold_ids,
    int num_iterations,
    int early_stopping_rounds,
    bool return_oof,
    int num_oof_groups,
    const NestedCatCTRConfig* nested_ctr = nullptr,
    double time_limit_sec = 0.0,
    const FoldRowOptions* row_options = nullptr) {
  CHECK_NOTNULL(train_data);
  if (!std::isfinite(time_limit_sec) || time_limit_sec < 0.0) {
    Log::Fatal("FLC_EnsembleTrainFoldMembers: time_limit_sec must be finite and >= 0, got %g", time_limit_sec);
  }
  const auto t_deadline_start = DeadlineNow();
  const bool has_deadline = (time_limit_sec > 0.0);
  const double clamped_limit_sec = std::min(time_limit_sec, 1e9);
  const auto train_deadline =
      t_deadline_start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                             std::chrono::duration<double>(clamped_limit_sec));
  const int num_members = static_cast<int>(specs.size());
  CHECK_GT(num_members, 0);
  if (num_iterations <= 0) {
    Log::Fatal("FLC_EnsembleTrainFoldMembers: num_iterations (%d) must be > 0", num_iterations);
  }
  const int eff_oof_groups = std::max(1, num_oof_groups);
  const data_size_t num_data = train_data->num_data();
  CHECK_GT(num_data, 0);
  if (train_data->metadata().label() == nullptr) {
    Log::Fatal("FLC_EnsembleTrainFoldMembers: training Dataset has no labels");
  }

  const bool use_nested_ctr = (nested_ctr != nullptr && nested_ctr->raw_data != nullptr);
  if (use_nested_ctr) {
    if (nested_ctr->cat_cols.empty()) {
      Log::Fatal("FLC_EnsembleTrainFoldMembersEx: nested CatCTR requires non-empty cat_cols");
    }
    if (fold_ids == nullptr) {
      Log::Fatal("FLC_EnsembleTrainFoldMembersEx: nested CatCTR requires non-null fold_ids");
    }
    if (nested_ctr->raw_nrow != static_cast<int64_t>(num_data)) {
      Log::Fatal("FLC_EnsembleTrainFoldMembersEx: nested CatCTR raw_nrow (%" PRId64 ") != num_data (%d)",
                 nested_ctr->raw_nrow, num_data);
    }
    if (nested_ctr->raw_ncol <= 0) {
      Log::Fatal("FLC_EnsembleTrainFoldMembersEx: nested CatCTR raw_ncol (%d) must be > 0", nested_ctr->raw_ncol);
    }
    if (nested_ctr->raw_data_type != C_API_DTYPE_FLOAT32 && nested_ctr->raw_data_type != C_API_DTYPE_FLOAT64) {
      Log::Fatal("FLC_EnsembleTrainFoldMembersEx: nested CatCTR raw_data_type must be float32 or float64");
    }
    if (nested_ctr->inner_nfold != 0 && (nested_ctr->inner_nfold < 2 || nested_ctr->inner_nfold > 255)) {
      Log::Fatal("FLC_EnsembleTrainFoldMembersEx: ctr_inner_nfold (%d) must be 0 (OTS) or in [2, 255]",
                 nested_ctr->inner_nfold);
    }
    if (nested_ctr->max_order < 0 || nested_ctr->max_order > 2) {
      Log::Fatal("FLC_EnsembleTrainFoldMembersEx: ctr_max_order (%d) must be 0 (auto), 1, or 2",
                 nested_ctr->max_order);
    }
    if (nested_ctr->pair_selection_mode != 0 && nested_ctr->pair_selection_mode != 1) {
      Log::Fatal("FLC_EnsembleTrainFoldMembersEx: ctr_pair_selection_mode (%d) must be 0 or 1",
                 nested_ctr->pair_selection_mode);
    }
    if (nested_ctr->n_perms < 1) {
      Log::Fatal("FLC_EnsembleTrainFoldMembersEx: ctr_n_perms (%d) must be >= 1", nested_ctr->n_perms);
    }
    if (train_data->metadata().query_boundaries() != nullptr) {
      Log::Fatal("FLC_EnsembleTrainFoldMembersEx: nested CatCTR does not support query/ranking Datasets");
    }
  }

  if (row_options != nullptr && (use_nested_ctr || fold_ids == nullptr || row_options->train_rows == nullptr ||
                                 train_data->metadata().weights() == nullptr)) {
    Log::Fatal("FLC_EnsembleTrainFoldMembers: training on part of the rows needs fold_ids and weights, "
               "and does not support nested CatCTR");
  }

  const auto t_start = std::chrono::steady_clock::now();

  auto base_map = Config::Str2Map(base_parameters.c_str());
  ParameterAlias::KeyAliasTransform(&base_map);
  Config base_config;
  base_config.Set(base_map);
  const ScopedOmpNumThreads base_omp_guard(base_config.num_threads);
  const int num_classes = std::max(1, base_config.num_class);
  if (use_nested_ctr && num_classes > EmbeddedCatCTRPool::kMaxTargets) {
    Log::Fatal("FLC_EnsembleTrainFoldMembersEx: nested CatCTR supports num_class in [1, %d], got %d",
               EmbeddedCatCTRPool::kMaxTargets, num_classes);
  }
  const int num_total_features = use_nested_ctr ? nested_ctr->raw_ncol : train_data->num_total_features();

  // Upfront validation of ALL member specs & configs before building fold Datasets or training any member.
  int max_fid = -1;
  std::vector<uint8_t> fold_used(256, 0u);
  if (return_oof && fold_ids == nullptr) {
    Log::Fatal("FLC_EnsembleTrainFoldMembers: return_oof requires non-null fold_ids");
  }
  std::vector<Config> member_configs(static_cast<size_t>(num_members));
  for (int m = 0; m < num_members; ++m) {
    const auto& sp = specs[static_cast<size_t>(m)];
    if (sp.fold_id < -1 || sp.fold_id > 255) {
      Log::Fatal("FLC_EnsembleTrainFoldMembers: member %d has out-of-range fold_id %d (expected -1 or [0, 255])",
                 m, sp.fold_id);
    }
    if (fold_ids == nullptr && sp.fold_id >= 0) {
      Log::Fatal("FLC_EnsembleTrainFoldMembers: member %d specifies fold_id %d but fold_ids is null",
                 m, sp.fold_id);
    }
    if (use_nested_ctr && sp.fold_id < 0) {
      Log::Fatal("FLC_EnsembleTrainFoldMembersEx: nested CatCTR requires member %d fold_id >= 0 (got %d)",
                 m, sp.fold_id);
    }
    if (return_oof && (sp.fold_id < 0 || sp.fold_id > 255)) {
      Log::Fatal("FLC_EnsembleTrainFoldMembers: member %d has invalid fold_id %d for return_oof", m, sp.fold_id);
    }
    if (return_oof && (sp.oof_group < 0 || sp.oof_group >= eff_oof_groups)) {
      Log::Fatal("FLC_EnsembleTrainFoldMembers: member %d oof_group %d out of range [0, %d)",
                 m, sp.oof_group, eff_oof_groups);
    }
    if (!sp.allowed_features.empty() && static_cast<int>(sp.allowed_features.size()) != num_total_features) {
      Log::Fatal("FLC_EnsembleTrainFoldMembers: member %d allowed_features length (%zu) != num_total_features (%d)",
                 m, sp.allowed_features.size(), num_total_features);
    }
    switch (sp.row_policy) {
      case RowMultPolicy::kAll:
      case RowMultPolicy::kFoldMask:
      case RowMultPolicy::kBootstrap:
        break;
      case RowMultPolicy::kSubsample:
        if (!(sp.row_param > 0.0 && sp.row_param <= 1.0)) {
          Log::Fatal("FLC_EnsembleTrainFoldMembers: member %d Subsample fraction must be in (0, 1], got %g",
                     m, sp.row_param);
        }
        break;
      case RowMultPolicy::kBalancedRUS:
      case RowMultPolicy::kBalancedROS:
      case RowMultPolicy::kBalancedRUSDynamic:
        Log::Fatal("FLC_EnsembleTrainFoldMembers: member %d BalancedRUS / BalancedROS row policies are not supported "
                   "in fold-member mode", m);
        break;
      default:
        Log::Fatal("FLC_EnsembleTrainFoldMembers: member %d invalid row_policy %d",
                   m, static_cast<int>(sp.row_policy));
    }
    if (row_options != nullptr && sp.row_policy != RowMultPolicy::kAll && sp.row_policy != RowMultPolicy::kFoldMask) {
      Log::Fatal("FLC_EnsembleTrainFoldMembers: member %d row_policy is not supported with FoldRowOptions", m);
    }
    auto merged_map = base_map;
    if (!sp.param_override.empty()) {
      auto ov_map = Config::Str2Map(sp.param_override.c_str());
      ParameterAlias::KeyAliasTransform(&ov_map);
      for (const auto& kv : ov_map) {
        if (kv.first == "bagging_seed" && Common::Trim(kv.second).empty()) {
          continue;
        }
        merged_map[kv.first] = kv.second;
      }
    }
    member_configs[static_cast<size_t>(m)].Set(merged_map);
    const bool active_row_policy =
        (sp.row_policy == RowMultPolicy::kBootstrap) ||
        (sp.row_policy == RowMultPolicy::kSubsample && sp.row_param < 1.0);
    if (active_row_policy) {
      const Config& mc = member_configs[static_cast<size_t>(m)];
      if (mc.tree_mode == std::string("vector_leaf")) {
        Log::Fatal("FLC_EnsembleTrainFoldMembers: member %d row_policy is not supported with tree_mode=vector_leaf", m);
      }
      if (mc.trees_per_gradient > 1) {
        Log::Fatal("FLC_EnsembleTrainFoldMembers: member %d row_policy is not supported with trees_per_gradient > 1", m);
      }
      if (mc.bagging_by_query) {
        Log::Fatal("FLC_EnsembleTrainFoldMembers: member %d row_policy is not supported with bagging_by_query=true", m);
      }
      if (mc.oob_early_stopping_window > 0) {
        Log::Fatal(
            "FLC_EnsembleTrainFoldMembers: member %d row_policy is not supported with oob_early_stopping_window > 0",
            m);
      }
      if (mc.data_sample_strategy != std::string("bagging")) {
        Log::Fatal("FLC_EnsembleTrainFoldMembers: member %d row_policy requires data_sample_strategy=bagging, got '%s'",
                   m, mc.data_sample_strategy.c_str());
      }
      if (mc.feature_neutral_lambda > 0.0 || mc.pgbm_leaf_variance) {
        Log::Fatal("FLC_EnsembleTrainFoldMembers: member %d row_policy is not supported with "
                   "feature_neutral_lambda > 0 or pgbm_leaf_variance=true", m);
      }
    }
    if (use_nested_ctr) {
      const Config& mc = member_configs[static_cast<size_t>(m)];
      if (!mc.monotone_constraints.empty()) {
        Log::Fatal("FLC_EnsembleTrainFoldMembersEx: member %d monotone_constraints is not supported with nested CatCTR",
                   m);
      }
      if (!mc.feature_contri.empty()) {
        Log::Fatal("FLC_EnsembleTrainFoldMembersEx: member %d feature_contri is not supported with nested CatCTR", m);
      }
    }
    if (return_oof && std::max(1, member_configs[static_cast<size_t>(m)].num_class) != num_classes) {
      Log::Fatal("FLC_EnsembleTrainFoldMembers: member %d num_class (%d) != base num_class (%d) for return_oof",
                 m, std::max(1, member_configs[static_cast<size_t>(m)].num_class), num_classes);
    }
    if (fold_ids != nullptr && sp.fold_id >= 0) {
      fold_used[static_cast<size_t>(sp.fold_id)] = 1u;
      max_fid = std::max(max_fid, sp.fold_id);
    }
  }
  std::vector<std::vector<data_size_t>> fold_train_rows(max_fid >= 0 ? static_cast<size_t>(max_fid + 1) : 0);
  std::vector<std::vector<data_size_t>> fold_valid_rows(max_fid >= 0 ? static_cast<size_t>(max_fid + 1) : 0);
  std::vector<std::unique_ptr<Dataset>> shared_train_ds(max_fid >= 0 ? static_cast<size_t>(max_fid + 1) : 0);
  std::vector<std::unique_ptr<Dataset>> shared_valid_ds(max_fid >= 0 ? static_cast<size_t>(max_fid + 1) : 0);
  std::vector<std::unique_ptr<EmbeddedCatCTRPool>> fold_ctr_pools(max_fid >= 0 ? static_cast<size_t>(max_fid + 1) : 0);
  // folds whose validation rows all have zero weight have no metric value to stop on
  std::vector<uint8_t> fold_scorable(max_fid >= 0 ? static_cast<size_t>(max_fid + 1) : 0, 1u);

  if (fold_ids != nullptr && max_fid >= 0) {
    const label_t* all_labels = train_data->metadata().label();
    const label_t* all_weights = train_data->metadata().weights();
    const double* all_init_score = train_data->metadata().init_score();
    const int64_t total_init_score = train_data->metadata().num_init_score();
    const int init_score_classes =
        (all_init_score != nullptr && total_init_score > 0 && num_data > 0)
            ? static_cast<int>(total_init_score / static_cast<int64_t>(num_data))
            : 0;
    // Build nested fold Dataset parameter string preserving parent categorical features & linear_tree storage.
    std::string nested_ds_params = base_parameters;
    if (use_nested_ctr) {
      bool need_linear_raw = train_data->has_raw();
      for (int m = 0; m < num_members && !need_linear_raw; ++m) {
        if (member_configs[static_cast<size_t>(m)].linear_tree) {
          need_linear_raw = true;
        }
      }
      if (need_linear_raw && base_map.find("linear_tree") == base_map.end()) {
        if (!nested_ds_params.empty()) nested_ds_params += " ";
        nested_ds_params += "linear_tree=true";
      }
      if (base_map.find("categorical_feature") == base_map.end()) {
        std::vector<int> parent_cats;
        const int check_cols = std::min<int>(nested_ctr->raw_ncol, train_data->num_total_features());
        for (int c = 0; c < check_cols; ++c) {
          const int fidx = train_data->InnerFeatureIndex(c);
          if (fidx >= 0 && train_data->FeatureBinMapper(fidx)->bin_type() == BinType::CategoricalBin) {
            parent_cats.push_back(c);
          }
        }
        if (!parent_cats.empty()) {
          if (!nested_ds_params.empty()) nested_ds_params += " ";
          nested_ds_params += "categorical_feature=";
          for (size_t idx = 0; idx < parent_cats.size(); ++idx) {
            if (idx > 0) nested_ds_params += ",";
            nested_ds_params += std::to_string(parent_cats[idx]);
          }
        }
      }
    }

    auto read_raw_f32 = [&](int64_t row, int32_t col) -> float {
      const size_t idx = (nested_ctr->raw_is_row_major != 0)
                             ? (static_cast<size_t>(row) * static_cast<size_t>(nested_ctr->raw_ncol) +
                                static_cast<size_t>(col))
                             : (static_cast<size_t>(col) * static_cast<size_t>(num_data) + static_cast<size_t>(row));
      return reinterpret_cast<const float*>(nested_ctr->raw_data)[idx];
    };
    auto read_raw_f64 = [&](int64_t row, int32_t col) -> double {
      const size_t idx = (nested_ctr->raw_is_row_major != 0)
                             ? (static_cast<size_t>(row) * static_cast<size_t>(nested_ctr->raw_ncol) +
                                static_cast<size_t>(col))
                             : (static_cast<size_t>(col) * static_cast<size_t>(num_data) + static_cast<size_t>(row));
      return reinterpret_cast<const double*>(nested_ctr->raw_data)[idx];
    };

    std::vector<int32_t> clean_cat_cols;
    if (use_nested_ctr) {
      clean_cat_cols = nested_ctr->cat_cols;
      std::sort(clean_cat_cols.begin(), clean_cat_cols.end());
      clean_cat_cols.erase(std::unique(clean_cat_cols.begin(), clean_cat_cols.end()), clean_cat_cols.end());
    }

    for (int f = 0; f <= max_fid; ++f) {
      if (fold_used[static_cast<size_t>(f)] == 0u) continue;
      auto& tr = fold_train_rows[static_cast<size_t>(f)];
      auto& va = fold_valid_rows[static_cast<size_t>(f)];
      tr.reserve(static_cast<size_t>(num_data));
      va.reserve(static_cast<size_t>(num_data) / 4);
      for (data_size_t i = 0; i < num_data; ++i) {
        if (fold_ids[i] == static_cast<uint8_t>(f)) {
          va.push_back(i);
        } else if (row_options == nullptr || row_options->train_rows[i] != 0u) {
          tr.push_back(i);
        }
      }
      const bool neutral_fold = (row_options != nullptr && tr.empty());
      if (neutral_fold) {
        for (data_size_t i = 0; i < num_data; ++i) {
          if (fold_ids[i] != static_cast<uint8_t>(f)) tr.push_back(i);
        }
      }
      if (row_options != nullptr) {
        fold_scorable[static_cast<size_t>(f)] =
            std::any_of(va.begin(), va.end(), [&](data_size_t i) { return all_weights[i] > 0.0f; }) ? 1u : 0u;
      }
      if (tr.empty() || va.empty()) {
        Log::Fatal("FLC_EnsembleTrainFoldMembers: fold %d must have both training and validation rows", f);
      }
      if (use_nested_ctr) {
        // Strictly nested per-fold CatCTRPool fitting: fit exclusively on outer fold f's K-1
        // training rows (using inner K-fold OOF or OTS), then transform outer fold f's
        // validation rows with the fitted pool. Zero information from outer fold f leaks into CTR.
        const int64_t n_tr = static_cast<int64_t>(tr.size());
        const int64_t n_va = static_cast<int64_t>(va.size());
        const int32_t raw_ncol = nested_ctr->raw_ncol;
        const int raw_dtype = nested_ctr->raw_data_type;
        std::vector<float> X_tr_raw_f32;
        std::vector<double> X_tr_raw_f64;
        const void* tr_raw_ptr = nullptr;
        if (raw_dtype == C_API_DTYPE_FLOAT32) {
          X_tr_raw_f32.resize(static_cast<size_t>(n_tr) * static_cast<size_t>(raw_ncol));
          tr_raw_ptr = X_tr_raw_f32.data();
        } else {
          X_tr_raw_f64.resize(static_cast<size_t>(n_tr) * static_cast<size_t>(raw_ncol));
          tr_raw_ptr = X_tr_raw_f64.data();
        }
        std::vector<double> y_tr(static_cast<size_t>(n_tr));
        std::vector<float> y_tr_f32(static_cast<size_t>(n_tr));
        std::vector<double> w_tr;
        std::vector<float> w_tr_f32;
        if (all_weights != nullptr) {
          w_tr.resize(static_cast<size_t>(n_tr));
          w_tr_f32.resize(static_cast<size_t>(n_tr));
        }
        for (int64_t j = 0; j < n_tr; ++j) {
          const data_size_t r = tr[static_cast<size_t>(j)];
          y_tr[static_cast<size_t>(j)] = static_cast<double>(all_labels[r]);
          y_tr_f32[static_cast<size_t>(j)] = all_labels[r];
          if (all_weights != nullptr) {
            w_tr[static_cast<size_t>(j)] = static_cast<double>(all_weights[r]);
            w_tr_f32[static_cast<size_t>(j)] = all_weights[r];
          }
          if (raw_dtype == C_API_DTYPE_FLOAT32) {
            float* dst_row = X_tr_raw_f32.data() + static_cast<size_t>(j) * static_cast<size_t>(raw_ncol);
            for (int32_t c = 0; c < raw_ncol; ++c) dst_row[c] = read_raw_f32(static_cast<int64_t>(r), c);
          } else {
            double* dst_row = X_tr_raw_f64.data() + static_cast<size_t>(j) * static_cast<size_t>(raw_ncol);
            for (int32_t c = 0; c < raw_ncol; ++c) dst_row[c] = read_raw_f64(static_cast<int64_t>(r), c);
          }
        }
        std::vector<float> X_va_raw_f32;
        std::vector<double> X_va_raw_f64;
        const void* va_raw_ptr = nullptr;
        if (raw_dtype == C_API_DTYPE_FLOAT32) {
          X_va_raw_f32.resize(static_cast<size_t>(n_va) * static_cast<size_t>(raw_ncol));
          va_raw_ptr = X_va_raw_f32.data();
        } else {
          X_va_raw_f64.resize(static_cast<size_t>(n_va) * static_cast<size_t>(raw_ncol));
          va_raw_ptr = X_va_raw_f64.data();
        }
        std::vector<float> y_va_f32(static_cast<size_t>(n_va));
        std::vector<float> w_va_f32;
        if (all_weights != nullptr) {
          w_va_f32.resize(static_cast<size_t>(n_va));
        }
        for (int64_t j = 0; j < n_va; ++j) {
          const data_size_t r = va[static_cast<size_t>(j)];
          y_va_f32[static_cast<size_t>(j)] = all_labels[r];
          if (all_weights != nullptr) {
            w_va_f32[static_cast<size_t>(j)] = all_weights[r];
          }
          if (raw_dtype == C_API_DTYPE_FLOAT32) {
            float* dst_row = X_va_raw_f32.data() + static_cast<size_t>(j) * static_cast<size_t>(raw_ncol);
            for (int32_t c = 0; c < raw_ncol; ++c) dst_row[c] = read_raw_f32(static_cast<int64_t>(r), c);
          } else {
            double* dst_row = X_va_raw_f64.data() + static_cast<size_t>(j) * static_cast<size_t>(raw_ncol);
            for (int32_t c = 0; c < raw_ncol; ++c) dst_row[c] = read_raw_f64(static_cast<int64_t>(r), c);
          }
        }

        const uint64_t fold_seed = nested_ctr->seed ^ (static_cast<uint64_t>(f + 1) * 0x9e3779b97f4a7c15ULL);

        // Optional deterministic shuffled (and class-stratified for classification) inner fold split on tr
        // (0 = OTS; >= 2 = inner K-fold OOF). Rejects impossible inner_nfold > n_tr rather than silently falling back.
        std::vector<uint8_t> inner_fids;
        const uint8_t* inner_fids_ptr = nullptr;
        if (nested_ctr->inner_nfold >= 2) {
          if (n_tr < nested_ctr->inner_nfold) {
            Log::Fatal("FLC_EnsembleTrainFoldMembersEx: outer fold %d has only %" PRId64
                       " training rows, fewer than ctr_inner_nfold (%d)",
                       f, n_tr, nested_ctr->inner_nfold);
          }
          const int inner_k = nested_ctr->inner_nfold;
          inner_fids.assign(static_cast<size_t>(n_tr), 0u);
          uint64_t rng = fold_seed ^ 0x243f6a8885a308d3ULL;
          std::vector<int64_t> order(static_cast<size_t>(n_tr));
          for (int64_t j = 0; j < n_tr; ++j) order[static_cast<size_t>(j)] = j;
          for (int64_t i = n_tr - 1; i > 0; --i) {
            const int64_t j = static_cast<int64_t>(NestedCTRSplitMix64(&rng) % static_cast<uint64_t>(i + 1));
            std::swap(order[static_cast<size_t>(i)], order[static_cast<size_t>(j)]);
          }
          // Stratify when labels are exact integers in [0, strata_classes) with strata_classes in [2, 64].
          bool can_stratify = false;
          int strata_classes = 0;
          if (num_classes >= 2 && num_classes <= 64) {
            can_stratify = true;
            strata_classes = num_classes;
          } else if (base_config.objective == std::string("binary") ||
                     base_config.objective == std::string("binary_logloss") ||
                     base_config.objective == std::string("focal") ||
                     base_config.objective == std::string("binary_focal")) {
            can_stratify = true;
            strata_classes = 2;
          }
          if (can_stratify) {
            for (int64_t j = 0; j < n_tr; ++j) {
              const double yv = y_tr[static_cast<size_t>(j)];
              if (!std::isfinite(yv) || std::trunc(yv) != yv || yv < 0.0 || yv >= static_cast<double>(strata_classes)) {
                can_stratify = false;
                break;
              }
            }
          }
          if (can_stratify) {
            // Group shuffled rows by class, then assign with a single running global cursor so
            // all inner_k folds are guaranteed balanced and non-empty even with singleton classes.
            std::vector<std::vector<int64_t>> buckets(static_cast<size_t>(strata_classes));
            for (int64_t idx = 0; idx < n_tr; ++idx) {
              const int64_t j = order[static_cast<size_t>(idx)];
              const int cls = static_cast<int>(y_tr[static_cast<size_t>(j)]);
              buckets[static_cast<size_t>(cls)].push_back(j);
            }
            int64_t global_cursor = 0;
            for (int cls = 0; cls < strata_classes; ++cls) {
              for (int64_t j : buckets[static_cast<size_t>(cls)]) {
                inner_fids[static_cast<size_t>(j)] = static_cast<uint8_t>((global_cursor++) % inner_k);
              }
            }
          } else {
            for (int64_t idx = 0; idx < n_tr; ++idx) {
              inner_fids[static_cast<size_t>(order[static_cast<size_t>(idx)])] = static_cast<uint8_t>(idx % inner_k);
            }
          }
          inner_fids_ptr = inner_fids.data();
        }

        // Single-pass fit + transform using shared overflow-checked upper-bound column estimate.
        const int num_priors_arg = nested_ctr->num_priors;
        const double* priors_ptr =
            (num_priors_arg > 0 && !nested_ctr->priors.empty()) ? nested_ctr->priors.data() : nullptr;
        const int32_t max_aug_cols = EstimateMaxCatCTRAugCols(
            raw_ncol, static_cast<int32_t>(clean_cat_cols.size()),
            nested_ctr->max_order, nested_ctr->max_pairs, num_priors_arg, num_classes);
        const int aug_dtype = raw_dtype;
        const size_t tr_cap = static_cast<size_t>(n_tr) * static_cast<size_t>(max_aug_cols);
        std::vector<float> X_tr_aug_f32;
        std::vector<double> X_tr_aug_f64;
        void* tr_aug_ptr = nullptr;
        if (aug_dtype == C_API_DTYPE_FLOAT64) {
          X_tr_aug_f64.resize(tr_cap);
          tr_aug_ptr = X_tr_aug_f64.data();
        } else {
          X_tr_aug_f32.resize(tr_cap);
          tr_aug_ptr = X_tr_aug_f32.data();
        }
        int32_t aug_ncol = 0;
        std::unique_ptr<EmbeddedCatCTRPool> fold_pool;
        FitCatCTRPoolAndTransform(
            tr_raw_ptr, raw_dtype, n_tr, raw_ncol, /*is_row_major=*/1,
            clean_cat_cols.data(), static_cast<int32_t>(clean_cat_cols.size()),
            y_tr.data(), all_weights != nullptr ? w_tr.data() : nullptr, inner_fids_ptr,
            nested_ctr->max_order, nested_ctr->max_pairs, priors_ptr, num_priors_arg,
            nested_ctr->n_perms, fold_seed,
            base_config.num_threads, aug_dtype, /*copy_orig=*/1,
            tr_aug_ptr, static_cast<int64_t>(tr_cap), &aug_ncol, &fold_pool, num_classes,
            nullptr, 0, 0, 0.015, nested_ctr->use_cuda, nested_ctr->gpu_device_id,
            nested_ctr->pair_selection_mode);
        CHECK_NOTNULL(fold_pool.get());
        CHECK_EQ(aug_ncol, fold_pool->TotalAugmentedFeatures());

        std::vector<float> X_va_aug_f32;
        std::vector<double> X_va_aug_f64;
        void* va_aug_ptr = nullptr;
        const size_t va_elems = static_cast<size_t>(n_va) * static_cast<size_t>(aug_ncol);
        if (aug_dtype == C_API_DTYPE_FLOAT64) {
          X_va_aug_f64.resize(va_elems);
          va_aug_ptr = X_va_aug_f64.data();
        } else {
          X_va_aug_f32.resize(va_elems);
          va_aug_ptr = X_va_aug_f32.data();
        }
        TransformCatCTRPoolCPU(*fold_pool, va_raw_ptr, raw_dtype, n_va, raw_ncol, /*is_row_major=*/1,
                               /*copy_orig=*/1, aug_dtype, va_aug_ptr, base_config.num_threads);
        fold_ctr_pools[static_cast<size_t>(f)] = std::move(fold_pool);

        DatasetHandle tr_handle = nullptr;
        if (FLC_DatasetCreateFromMat(tr_aug_ptr, aug_dtype, static_cast<int32_t>(n_tr), aug_ncol,
                                     /*is_row_major=*/1, nested_ds_params.c_str(), nullptr, &tr_handle) != 0) {
          Log::Fatal("FLC_EnsembleTrainFoldMembersEx: failed creating nested fold %d train Dataset: %s",
                     f, FLC_GetLastError());
        }
        shared_train_ds[static_cast<size_t>(f)].reset(reinterpret_cast<Dataset*>(tr_handle));
        if (FLC_DatasetSetField(tr_handle, "label", y_tr_f32.data(), static_cast<int>(n_tr), C_API_DTYPE_FLOAT32) != 0) {
          Log::Fatal("FLC_EnsembleTrainFoldMembersEx: failed setting nested fold %d train labels: %s",
                     f, FLC_GetLastError());
        }
        if (all_weights != nullptr) {
          if (FLC_DatasetSetField(tr_handle, "weight", w_tr_f32.data(), static_cast<int>(n_tr), C_API_DTYPE_FLOAT32) != 0) {
            Log::Fatal("FLC_EnsembleTrainFoldMembersEx: failed setting nested fold %d train weights: %s",
                       f, FLC_GetLastError());
          }
        }
        if (init_score_classes > 0) {
          std::vector<double> is_tr(static_cast<size_t>(n_tr) * static_cast<size_t>(init_score_classes));
          for (int c = 0; c < init_score_classes; ++c) {
            for (int64_t j = 0; j < n_tr; ++j) {
              is_tr[static_cast<size_t>(c) * static_cast<size_t>(n_tr) + static_cast<size_t>(j)] =
                  all_init_score[static_cast<size_t>(c) * static_cast<size_t>(num_data) +
                                 static_cast<size_t>(tr[static_cast<size_t>(j)])];
            }
          }
          if (FLC_DatasetSetField(tr_handle, "init_score", is_tr.data(), static_cast<int>(is_tr.size()),
                                  C_API_DTYPE_FLOAT64) != 0) {
            Log::Fatal("FLC_EnsembleTrainFoldMembersEx: failed setting nested fold %d train init_score: %s",
                       f, FLC_GetLastError());
          }
        }
        DatasetHandle va_handle = nullptr;
        if (FLC_DatasetCreateFromMat(va_aug_ptr, aug_dtype, static_cast<int32_t>(n_va), aug_ncol,
                                     /*is_row_major=*/1, nested_ds_params.c_str(), tr_handle, &va_handle) != 0) {
          Log::Fatal("FLC_EnsembleTrainFoldMembersEx: failed creating nested fold %d valid Dataset: %s",
                     f, FLC_GetLastError());
        }
        shared_valid_ds[static_cast<size_t>(f)].reset(reinterpret_cast<Dataset*>(va_handle));
        if (FLC_DatasetSetField(va_handle, "label", y_va_f32.data(), static_cast<int>(n_va), C_API_DTYPE_FLOAT32) != 0) {
          Log::Fatal("FLC_EnsembleTrainFoldMembersEx: failed setting nested fold %d valid labels: %s",
                     f, FLC_GetLastError());
        }
        if (all_weights != nullptr) {
          if (FLC_DatasetSetField(va_handle, "weight", w_va_f32.data(), static_cast<int>(n_va), C_API_DTYPE_FLOAT32) != 0) {
            Log::Fatal("FLC_EnsembleTrainFoldMembersEx: failed setting nested fold %d valid weights: %s",
                       f, FLC_GetLastError());
          }
        }
        if (init_score_classes > 0) {
          std::vector<double> is_va(static_cast<size_t>(n_va) * static_cast<size_t>(init_score_classes));
          for (int c = 0; c < init_score_classes; ++c) {
            for (int64_t j = 0; j < n_va; ++j) {
              is_va[static_cast<size_t>(c) * static_cast<size_t>(n_va) + static_cast<size_t>(j)] =
                  all_init_score[static_cast<size_t>(c) * static_cast<size_t>(num_data) +
                                 static_cast<size_t>(va[static_cast<size_t>(j)])];
            }
          }
          if (FLC_DatasetSetField(va_handle, "init_score", is_va.data(), static_cast<int>(is_va.size()),
                                  C_API_DTYPE_FLOAT64) != 0) {
            Log::Fatal("FLC_EnsembleTrainFoldMembersEx: failed setting nested fold %d valid init_score: %s",
                       f, FLC_GetLastError());
          }
        }
      } else {
        shared_train_ds[static_cast<size_t>(f)].reset(new Dataset(static_cast<data_size_t>(tr.size())));
        shared_train_ds[static_cast<size_t>(f)]->CopyFeatureMapperFrom(train_data);
        shared_train_ds[static_cast<size_t>(f)]->CopySubrow(
            train_data, tr.data(), static_cast<data_size_t>(tr.size()), true);
        if (neutral_fold) {
          const std::vector<label_t> half(tr.size(), 0.5f);
          const std::vector<label_t> ones(tr.size(), 1.0f);
          shared_train_ds[static_cast<size_t>(f)]->SetFloatField("label", half.data(),
                                                                 static_cast<data_size_t>(tr.size()));
          shared_train_ds[static_cast<size_t>(f)]->SetFloatField("weight", ones.data(),
                                                                 static_cast<data_size_t>(tr.size()));
        } else if (row_options != nullptr) {
          const double scale = row_options->weight_scale[static_cast<size_t>(f)];
          std::vector<label_t> scaled(tr.size());
          for (size_t j = 0; j < tr.size(); ++j) {
            scaled[j] = static_cast<label_t>(static_cast<double>(all_weights[tr[j]]) * scale);
          }
          shared_train_ds[static_cast<size_t>(f)]->SetFloatField("weight", scaled.data(),
                                                                 static_cast<data_size_t>(tr.size()));
        }

        shared_valid_ds[static_cast<size_t>(f)].reset(new Dataset(static_cast<data_size_t>(va.size())));
        shared_valid_ds[static_cast<size_t>(f)]->CopyFeatureMapperFrom(train_data);
        shared_valid_ds[static_cast<size_t>(f)]->CopySubrow(
            train_data, va.data(), static_cast<data_size_t>(va.size()), true);
      }
    }
  }

  FoldMemberTrainResult result;
  result.models.resize(static_cast<size_t>(num_members));
  result.best_iterations.assign(static_cast<size_t>(num_members), 0);
  result.member_trees_trained.assign(static_cast<size_t>(num_members), 0);
  result.num_output_classes = num_classes;
  if (return_oof && fold_ids != nullptr) {
    const size_t oof_elems = CheckedEnsembleOOFElements(
        num_data, eff_oof_groups, num_classes, "FLC_EnsembleTrainFoldMembers");
    result.oof_predictions.assign(oof_elems, 0.0);
  }

  for (int m = 0; m < num_members; ++m) {
    const auto& sp = specs[static_cast<size_t>(m)];
    const Config& cfg = member_configs[static_cast<size_t>(m)];
    const int eff_iters = (sp.max_iterations > 0) ? sp.max_iterations : num_iterations;
    const bool is_rf_or_dart = (cfg.boosting == std::string("rf") || cfg.boosting == std::string("dart"));
    const int eff_es = is_rf_or_dart ? 0 : ((sp.early_stopping_rounds >= 0) ? sp.early_stopping_rounds : early_stopping_rounds);

    const bool cv_member = (fold_ids != nullptr && sp.fold_id >= 0 && sp.fold_id <= max_fid &&
                            shared_train_ds[static_cast<size_t>(sp.fold_id)] != nullptr);
    const Dataset* ds_tr = cv_member ? shared_train_ds[static_cast<size_t>(sp.fold_id)].get() : train_data;
    const Dataset* ds_va = cv_member ? shared_valid_ds[static_cast<size_t>(sp.fold_id)].get() : nullptr;

    // When a wall-clock deadline is active, check expiration BEFORE heavy validation setup and
    // give each sequential member a fair share rem / (num_members - m) so fold 0 never starves
    // subsequent folds; unused time from early-stopped members rolls over automatically.
    bool member_expired = false;
    auto member_deadline = train_deadline;
    if (has_deadline) {
      const auto now_m = DeadlineNow();
      if (now_m >= train_deadline) {
        result.time_limit_reached = true;
        member_expired = true;
      } else {
        const auto rem_dur = train_deadline - now_m;
        const int rem_members = std::max(1, num_members - m);
        member_deadline = now_m + (rem_dur / rem_members);
      }
    }

    std::unique_ptr<ObjectiveFunction> obj(ObjectiveFunction::CreateObjectiveFunction(cfg.objective, cfg));
    if (obj != nullptr) {
      obj->Init(ds_tr->metadata(), ds_tr->num_data());
    }

    // Pick a proper validation metric (respect explicit cfg.metric when set, else match objective).
    std::string metric_name = "l2";
    if (!cfg.metric.empty() && !cfg.metric[0].empty() && cfg.metric[0] != std::string("None")) {
      metric_name = cfg.metric[0];
    } else if (cfg.num_class > 1 || cfg.objective == std::string("multiclass") ||
               cfg.objective == std::string("softmax")) {
      metric_name = "multi_logloss";
    } else if (cfg.objective == std::string("binary") || cfg.objective == std::string("binary_logloss") ||
               cfg.objective == std::string("focal") || cfg.objective == std::string("binary_focal")) {
      metric_name = "binary_logloss";
    } else if (cfg.objective == std::string("cross_entropy")) {
      metric_name = "cross_entropy";
    }
    if (ds_va != nullptr && cfg.objective == std::string("cross_entropy") &&
        (metric_name == "auc" || metric_name == "average_precision" || metric_name == "binary_logloss" ||
         metric_name == "binary_error" || metric_name == "binary_focal")) {
      const label_t* label = ds_va->metadata().label();
      for (data_size_t i = 0; i < ds_va->num_data(); ++i) {
        if (label[i] != 0.0f && label[i] != 1.0f) {
          Log::Fatal("FLC_EnsembleTrainFoldMembers: member %d: metric=%s needs hard 0/1 labels, but a held-out label "
                     "is %g; use metric=cross_entropy for labels in [0, 1]", m, metric_name.c_str(),
                     static_cast<double>(label[i]));
        }
      }
    }

    std::unique_ptr<Boosting> bst(
        Boosting::CreateBoosting(cfg.boosting, nullptr, cfg.device_type.c_str(), cfg.num_gpu));
    std::vector<const Metric*> empty_train_metrics;
    bst->Init(&cfg, ds_tr, obj.get(), empty_train_metrics);
    GBDT* gbdt = dynamic_cast<GBDT*>(bst.get());
    CHECK_NOTNULL(gbdt);

    if (member_expired) {
      result.best_iterations[static_cast<size_t>(m)] = 0;
      if (return_oof && cv_member) {
        const auto& vr = fold_valid_rows[static_cast<size_t>(sp.fold_id)];
        const size_t grp = static_cast<size_t>(sp.oof_group);
        const size_t C = static_cast<size_t>(num_classes);
        const double kNan = std::numeric_limits<double>::quiet_NaN();
        for (size_t idx = 0; idx < vr.size(); ++idx) {
          const size_t row = static_cast<size_t>(vr[idx]);
          double* dst = result.oof_predictions.data() + (row * static_cast<size_t>(eff_oof_groups) + grp) * C;
          for (size_t c = 0; c < C; ++c) {
            dst[c] = kNan;
          }
        }
      }
      result.member_trees_trained[static_cast<size_t>(m)] = bst->NumberOfTotalModel();
      result.models[static_cast<size_t>(m)] = bst->Clone(0, -1);
      continue;
    }

    if (!sp.allowed_features.empty()) {
      if (use_nested_ctr && cv_member && fold_ctr_pools[static_cast<size_t>(sp.fold_id)] != nullptr &&
          static_cast<int>(sp.allowed_features.size()) < ds_tr->num_total_features()) {
        const auto* pool = fold_ctr_pools[static_cast<size_t>(sp.fold_id)].get();
        const int32_t raw_ncol = pool->num_raw_features;
        const int32_t fps = pool->FeaturesPerSpec();
        std::vector<uint8_t> expanded(static_cast<size_t>(ds_tr->num_total_features()), 0u);
        for (int32_t c = 0; c < raw_ncol && c < static_cast<int32_t>(sp.allowed_features.size()); ++c) {
          expanded[static_cast<size_t>(c)] = sp.allowed_features[static_cast<size_t>(c)];
        }
        for (int32_t s = 0; s < pool->num_specs; ++s) {
          const int32_t c0 = pool->spec_col0[static_cast<size_t>(s)];
          const int32_t c1 = pool->spec_col1[static_cast<size_t>(s)];
          const uint8_t ok =
              (c0 >= 0 && c0 < raw_ncol && sp.allowed_features[static_cast<size_t>(c0)] != 0u &&
               (c1 < 0 || (c1 < raw_ncol && sp.allowed_features[static_cast<size_t>(c1)] != 0u)))
                  ? 1u
                  : 0u;
          const int32_t base = raw_ncol + s * fps;
          for (int32_t j = 0; j < fps && (base + j) < ds_tr->num_total_features(); ++j) {
            expanded[static_cast<size_t>(base + j)] = ok;
          }
        }
        gbdt->SetAllowedFeatures(expanded);
      } else {
        gbdt->SetAllowedFeatures(sp.allowed_features);
      }
    }

    const bool apply_row_policy =
        (sp.row_policy == RowMultPolicy::kBootstrap) ||
        (sp.row_policy == RowMultPolicy::kSubsample && sp.row_param < 1.0);
    if (apply_row_policy) {
      // Draw on original parent row indices with stream_id = 0u (matching batched CPU/CUDA trainers), then gather
      // onto this fold's training split so held-out validation rows remain untouched. Subsample(1.0) is a true no-op.
      const uint32_t row_seed = sp.has_member_seed ? sp.member_seed : static_cast<uint32_t>(cfg.bagging_seed);
      std::vector<uint8_t> full_row_mult(static_cast<size_t>(num_data), 0u);
      if (sp.row_policy == RowMultPolicy::kSubsample) {
        FillRowMultSubsampleCPU(full_row_mult.data(), num_data, static_cast<float>(sp.row_param), row_seed, 0u);
      } else {
        FillRowMultBootstrapCPU(full_row_mult.data(), num_data, row_seed, 0u);
      }
      if (cv_member) {
        const auto& tr = fold_train_rows[static_cast<size_t>(sp.fold_id)];
        std::vector<uint8_t> tr_row_mult(tr.size());
        for (size_t j = 0; j < tr.size(); ++j) {
          tr_row_mult[j] = full_row_mult[static_cast<size_t>(tr[j])];
        }
        bst->SetRowMult(tr_row_mult.data(), static_cast<data_size_t>(tr_row_mult.size()));
      } else {
        bst->SetRowMult(full_row_mult.data(), static_cast<data_size_t>(full_row_mult.size()));
      }
    }

    std::unique_ptr<Metric> valid_metric;
    std::vector<const Metric*> valid_metric_ptrs;
    if (cv_member && ds_va != nullptr) {
      if (fold_scorable[static_cast<size_t>(sp.fold_id)] != 0u) {
        valid_metric.reset(Metric::CreateMetric(metric_name, cfg));
        CHECK_NOTNULL(valid_metric.get());
        valid_metric->Init(ds_va->metadata(), ds_va->num_data());
        valid_metric_ptrs.push_back(valid_metric.get());
      }
      bst->AddValidDataset(ds_va, valid_metric_ptrs);
    }

    int best_iter = 0;
    double best_score = std::numeric_limits<double>::infinity();
    std::vector<double> best_valid_raw;
    const double factor = (valid_metric != nullptr) ? valid_metric->factor_to_bigger_better() : -1.0;

    for (int iter = 1; iter <= eff_iters; ++iter) {
      if (has_deadline && DeadlineNow() >= member_deadline) {
        result.time_limit_reached = true;
        break;
      }
      const bool finished = bst->TrainOneIter(nullptr, nullptr);
      if (cv_member && eff_es > 0) {
        const auto evals = bst->GetEvalAt(1);
        if (!evals.empty()) {
          // Convert to minimization loss regardless of metric sign.
          const double cur_loss = (factor < 0.0) ? evals[0] : -evals[0];
          const double min_gain = (best_iter > 0) ? cfg.early_stopping_min_delta : 0.0;
          if (std::isfinite(cur_loss) && cur_loss < best_score - min_gain) {
            best_score = cur_loss;
            best_iter = iter;
            if (return_oof) {
              gbdt->CopyValidRawScores(0, &best_valid_raw);
            }
          }
          if (best_iter > 0 && (iter - best_iter) >= eff_es) {
            break;
          }
        }
      }
      if (finished) {
        break;
      }
    }

    const int cur_iter = bst->GetCurrentIteration();
    result.total_trees_trained += static_cast<int64_t>(cur_iter) * static_cast<int64_t>(bst->NumModelPerIteration());
    const int final_best = (eff_es > 0 && best_iter > 0) ? std::min(best_iter, cur_iter) : cur_iter;
    result.best_iterations[static_cast<size_t>(m)] = final_best;

    if (return_oof && cv_member) {
      const auto& vr = fold_valid_rows[static_cast<size_t>(sp.fold_id)];
      const size_t n_val = vr.size();
      const size_t grp = static_cast<size_t>(sp.oof_group);
      if (grp >= static_cast<size_t>(eff_oof_groups)) {
        Log::Fatal("FLC_EnsembleTrainFoldMembers: member %d oof_group %d out of range [0, %d)",
                   m, sp.oof_group, eff_oof_groups);
      }
      const size_t C = static_cast<size_t>(num_classes);
      if (cur_iter == 0) {
        const double kNan = std::numeric_limits<double>::quiet_NaN();
        for (size_t idx = 0; idx < n_val; ++idx) {
          const size_t row = static_cast<size_t>(vr[idx]);
          double* dst = result.oof_predictions.data() + (row * static_cast<size_t>(eff_oof_groups) + grp) * C;
          for (size_t c = 0; c < C; ++c) {
            dst[c] = kNan;
          }
        }
      } else {
        if (best_valid_raw.empty()) {
          gbdt->CopyValidRawScores(0, &best_valid_raw);
        }
        const int n_out = gbdt->NumberOfClasses();
        CHECK_EQ(best_valid_raw.size(), n_val * static_cast<size_t>(n_out));
        CHECK_EQ(static_cast<size_t>(n_out), C);
        for (size_t idx = 0; idx < n_val; ++idx) {
          const size_t row = static_cast<size_t>(vr[idx]);
          double* dst = result.oof_predictions.data() + (row * static_cast<size_t>(eff_oof_groups) + grp) * C;
          for (size_t c = 0; c < C; ++c) {
            dst[c] = best_valid_raw[c * n_val + idx];
          }
        }
      }
    }

    // Clone into a self-contained Boosting instance owning its own Config/Objective so no
    // raw pointers dangle after temporary per-member Dataset/Config/Objective objects are destroyed.
    result.member_trees_trained[static_cast<size_t>(m)] = bst->NumberOfTotalModel();
    std::unique_ptr<Boosting> cloned = bst->Clone(0, GBDT::FoldModelIterations(cfg, final_best));
    if (use_nested_ctr && cv_member && fold_ctr_pools[static_cast<size_t>(sp.fold_id)] != nullptr) {
      cloned->SetCatCTRPool(fold_ctr_pools[static_cast<size_t>(sp.fold_id)]->Clone());
    }
    result.models[static_cast<size_t>(m)] = std::move(cloned);
  }

  result.train_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
  return result;
}

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_ENSEMBLE_TRAIN_CV_HPP_
