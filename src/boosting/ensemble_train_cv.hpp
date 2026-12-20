/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_ENSEMBLE_TRAIN_CV_HPP_
#define FALCATA_SRC_BOOSTING_ENSEMBLE_TRAIN_CV_HPP_

#include <Falcata/boosting.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/metric.h>
#include <Falcata/objective_function.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gbdt.h"

namespace Falcata {

struct FoldMemberSpec {
  std::string param_override;
  int fold_id = -1;
  int max_iterations = -1;
  int early_stopping_rounds = -1;
  int oof_group = 0;
  std::vector<uint8_t> allowed_features;
};

struct FoldMemberTrainResult {
  std::vector<std::unique_ptr<Boosting>> models;
  std::vector<int> best_iterations;
  std::vector<double> oof_predictions;
  int num_output_classes = 1;
  int64_t total_trees_trained = 0;
  double train_ms = 0.0;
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
    int num_oof_groups) {
  CHECK_NOTNULL(train_data);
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

  auto base_map = Config::Str2Map(base_parameters.c_str());
  ParameterAlias::KeyAliasTransform(&base_map);
  Config base_config;
  base_config.Set(base_map);
  const int num_classes = std::max(1, base_config.num_class);
  const int num_total_features = train_data->num_total_features();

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
    auto merged_map = base_map;
    if (!sp.param_override.empty()) {
      auto ov_map = Config::Str2Map(sp.param_override.c_str());
      ParameterAlias::KeyAliasTransform(&ov_map);
      for (const auto& kv : ov_map) {
        merged_map[kv.first] = kv.second;
      }
    }
    member_configs[static_cast<size_t>(m)].Set(merged_map);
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

  if (fold_ids != nullptr && max_fid >= 0) {
    for (int f = 0; f <= max_fid; ++f) {
      if (fold_used[static_cast<size_t>(f)] == 0u) continue;
      auto& tr = fold_train_rows[static_cast<size_t>(f)];
      auto& va = fold_valid_rows[static_cast<size_t>(f)];
      tr.reserve(static_cast<size_t>(num_data));
      va.reserve(static_cast<size_t>(num_data) / 4);
      for (data_size_t i = 0; i < num_data; ++i) {
        if (fold_ids[i] == static_cast<uint8_t>(f)) {
          va.push_back(i);
        } else {
          tr.push_back(i);
        }
      }
      if (tr.empty() || va.empty()) {
        Log::Fatal("FLC_EnsembleTrainFoldMembers: fold %d must have both training and validation rows", f);
      }
      shared_train_ds[static_cast<size_t>(f)].reset(new Dataset(static_cast<data_size_t>(tr.size())));
      shared_train_ds[static_cast<size_t>(f)]->CopyFeatureMapperFrom(train_data);
      shared_train_ds[static_cast<size_t>(f)]->CopySubrow(
          train_data, tr.data(), static_cast<data_size_t>(tr.size()), true);

      shared_valid_ds[static_cast<size_t>(f)].reset(new Dataset(static_cast<data_size_t>(va.size())));
      shared_valid_ds[static_cast<size_t>(f)]->CopyFeatureMapperFrom(train_data);
      shared_valid_ds[static_cast<size_t>(f)]->CopySubrow(
          train_data, va.data(), static_cast<data_size_t>(va.size()), true);
    }
  }

  FoldMemberTrainResult result;
  result.models.resize(static_cast<size_t>(num_members));
  result.best_iterations.assign(static_cast<size_t>(num_members), 0);
  result.num_output_classes = num_classes;
  if (return_oof && fold_ids != nullptr) {
    const size_t oof_elems = CheckedEnsembleOOFElements(
        num_data, eff_oof_groups, num_classes, "FLC_EnsembleTrainFoldMembers");
    result.oof_predictions.assign(oof_elems, 0.0);
  }

  const auto t_start = std::chrono::steady_clock::now();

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
    }

    std::unique_ptr<Boosting> bst(
        Boosting::CreateBoosting(cfg.boosting, nullptr, cfg.device_type.c_str(), cfg.num_gpu));
    std::vector<const Metric*> empty_train_metrics;
    bst->Init(&cfg, ds_tr, obj.get(), empty_train_metrics);
    GBDT* gbdt = dynamic_cast<GBDT*>(bst.get());
    CHECK_NOTNULL(gbdt);

    if (!sp.allowed_features.empty()) {
      gbdt->SetAllowedFeatures(sp.allowed_features);
    }

    std::unique_ptr<Metric> valid_metric;
    std::vector<const Metric*> valid_metric_ptrs;
    if (cv_member && ds_va != nullptr) {
      valid_metric.reset(Metric::CreateMetric(metric_name, cfg));
      CHECK_NOTNULL(valid_metric.get());
      valid_metric->Init(ds_va->metadata(), ds_va->num_data());
      valid_metric_ptrs.push_back(valid_metric.get());
      bst->AddValidDataset(ds_va, valid_metric_ptrs);
    }

    int best_iter = 0;
    double best_score = std::numeric_limits<double>::infinity();
    std::vector<double> best_valid_raw;
    const double factor = (valid_metric != nullptr) ? valid_metric->factor_to_bigger_better() : -1.0;

    for (int iter = 1; iter <= eff_iters; ++iter) {
      const bool finished = bst->TrainOneIter(nullptr, nullptr);
      if (cv_member && eff_es > 0) {
        const auto evals = bst->GetEvalAt(1);
        if (!evals.empty()) {
          // Convert to minimization loss regardless of metric sign.
          const double cur_loss = (factor < 0.0) ? evals[0] : -evals[0];
          if (std::isfinite(cur_loss) && cur_loss < best_score) {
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
      if (best_valid_raw.empty()) {
        gbdt->CopyValidRawScores(0, &best_valid_raw);
      }
      const auto& vr = fold_valid_rows[static_cast<size_t>(sp.fold_id)];
      const size_t n_val = vr.size();
      const int n_out = gbdt->NumberOfClasses();
      CHECK_EQ(best_valid_raw.size(), n_val * static_cast<size_t>(n_out));
      const size_t grp = static_cast<size_t>(sp.oof_group);
      if (grp >= static_cast<size_t>(eff_oof_groups)) {
        Log::Fatal("FLC_EnsembleTrainFoldMembers: member %d oof_group %d out of range [0, %d)",
                   m, sp.oof_group, eff_oof_groups);
      }
      const size_t C = static_cast<size_t>(num_classes);
      CHECK_EQ(static_cast<size_t>(n_out), C);
      for (size_t idx = 0; idx < n_val; ++idx) {
        const size_t row = static_cast<size_t>(vr[idx]);
        double* dst = result.oof_predictions.data() + (row * static_cast<size_t>(eff_oof_groups) + grp) * C;
        for (size_t c = 0; c < C; ++c) {
          dst[c] = best_valid_raw[c * n_val + idx];
        }
      }
    }

    // Clone into a self-contained Boosting instance owning its own Config/Objective so no
    // raw pointers dangle after temporary per-member Dataset/Config/Objective objects are destroyed.
    result.models[static_cast<size_t>(m)] = bst->Clone(0, -1);
  }

  result.train_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
  return result;
}

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_ENSEMBLE_TRAIN_CV_HPP_
