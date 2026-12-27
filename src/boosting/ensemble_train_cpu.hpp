/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_ENSEMBLE_TRAIN_CPU_HPP_
#define FALCATA_SRC_BOOSTING_ENSEMBLE_TRAIN_CPU_HPP_

#include <Falcata/boosting.h>
#include <Falcata/c_api.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/metric.h>
#include <Falcata/objective_function.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Falcata/utils/row_mult.hpp>

#include "../metric/rank_metric.hpp"
#include "../objective/binary_objective.hpp"
#include "../treelearner/col_sampler.hpp"
#include "ensemble_imbalance.hpp"

#include "ensemble_override_policy.hpp"
#include "gbdt.h"

namespace Falcata {

struct CpuEnsembleMemberSpec {
  std::string param_override;
  RowMultPolicy row_policy = RowMultPolicy::kAll;
  int fold_id = -1;
  double row_param = 1.0;
  bool row_stochastic = true;
  uint32_t member_seed = 42u;
  int max_iterations = -1;
  std::vector<uint8_t> allowed_features;
  int oof_group = 0;
  bool apply_base_row_mult = true;
  int early_stopping_rounds = -1;
  int valid_metric_kind = -1;
  data_size_t train_start = -1;
  data_size_t train_end = -1;
};

struct CpuEnsembleStats {
  int num_members = 0;
  int slots_allocated = 1;
  int num_waves_initial = 0;
  int completed_iterations = 0;
  int64_t total_trees_trained = 0;
  int64_t idle_member_steps = 0;
  bool shared_feature_sampling = false;
  double peak_vram_mb = 0.0;
  double slot_init_ms = 0.0;
  double train_ms = 0.0;
  bool time_limit_reached = false;
};

struct CpuEnsembleTrainResult {
  std::vector<std::unique_ptr<Boosting>> models;
  std::vector<int> best_iterations;
  std::vector<double> member_train_priors;
  int global_best_iteration = 0;
  std::vector<double> valid_metrics;
  std::vector<double> oof_predictions;
  CpuEnsembleStats stats;
};

namespace detail {

inline double StableSigmoidCpu(double x) {
  if (x >= 0.0) {
    return 1.0 / (1.0 + std::exp(-x));
  }
  const double e = std::exp(x);
  return e / (1.0 + e);
}

inline bool IsValidMetricKindCpu(int valid_metric_kind) {
  return valid_metric_kind >= 0 && valid_metric_kind <= 10;
}

inline bool IsHigherBetterMetricCpu(int valid_metric_kind) {
  return valid_metric_kind >= 8 && valid_metric_kind <= 10;
}

inline double ComputeMulticlassValidMetricCpu(const double* raw_preds,
                                              const label_t* labels,
                                              const label_t* weights,
                                              const std::vector<data_size_t>& valid_rows,
                                              int num_class,
                                              int valid_metric_kind) {
  double sum_loss = 0.0;
  double sum_w = 0.0;
  const size_t n = valid_rows.size();
  const bool is_error_metric = (valid_metric_kind == 7);
  for (size_t idx = 0; idx < n; ++idx) {
    const data_size_t row = valid_rows[idx];
    const double w = (weights != nullptr) ? static_cast<double>(weights[row]) : 1.0;
    const int y = static_cast<int>(labels[row]);
    if (is_error_metric) {
      // Match CUDAMultiErrorMetric / MultiErrorMetric exact softmax tie semantics (top_k = 1).
      if (y < 0 || y >= num_class) {
        sum_loss += w;
      } else {
        double wmax = raw_preds[idx];
        for (int c = 1; c < num_class; ++c) {
          const double sc = raw_preds[static_cast<size_t>(c) * n + idx];
          if (sc > wmax) {
            wmax = sc;
          }
        }
        double wsum = 0.0;
        for (int c = 0; c < num_class; ++c) {
          wsum += std::exp(raw_preds[static_cast<size_t>(c) * n + idx] - wmax);
        }
        const double py = std::exp(raw_preds[static_cast<size_t>(y) * n + idx] - wmax) / wsum;
        int num_ge = 0;
        for (int c = 0; c < num_class; ++c) {
          const double pc = std::exp(raw_preds[static_cast<size_t>(c) * n + idx] - wmax) / wsum;
          if (pc >= py) {
            ++num_ge;
          }
        }
        if (num_ge > 1) {
          sum_loss += w;
        }
      }
    } else {
      // 6 = multi_logloss
      double wmax = raw_preds[idx];
      for (int c = 1; c < num_class; ++c) {
        const double sc = raw_preds[static_cast<size_t>(c) * n + idx];
        if (sc > wmax) {
          wmax = sc;
        }
      }
      double wsum = 0.0;
      for (int c = 0; c < num_class; ++c) {
        wsum += std::exp(raw_preds[static_cast<size_t>(c) * n + idx] - wmax);
      }
      const double py = (y >= 0 && y < num_class)
                            ? (std::exp(raw_preds[static_cast<size_t>(y) * n + idx] - wmax) / wsum)
                            : 0.0;
      const double py_safe = (py > static_cast<double>(kEpsilon)) ? py : static_cast<double>(kEpsilon);
      sum_loss += w * (-std::log(py_safe));
    }
    sum_w += w;
  }
  return (sum_w > 0.0) ? (sum_loss / sum_w) : 0.0;
}

inline double ComputeValidMetricCpu(const double* raw_preds,
                                    const label_t* labels,
                                    const label_t* weights,
                                    const std::vector<data_size_t>& valid_rows,
                                    int valid_metric_kind,
                                    double sigmoid,
                                    double focal_gamma,
                                    double focal_alpha,
                                    double score_offset = 0.0,
                                    std::vector<BinaryAPRow>* ap_scratch = nullptr) {
  if (valid_metric_kind == 9) {
    return ComputeBinaryAveragePrecision(raw_preds, labels, weights, valid_rows, ap_scratch);
  }
  if (valid_metric_kind == 10) {
    return ComputeBinaryAUC(raw_preds, labels, weights, valid_rows, ap_scratch);
  }
  double sum_loss = 0.0;
  double sum_w = 0.0;
  const size_t n = valid_rows.size();
  const bool is_cal_logloss = (valid_metric_kind == 4);
  const bool is_logloss = (valid_metric_kind == 2) || is_cal_logloss;
  const bool is_cal_focal = (valid_metric_kind == 5);
  for (size_t idx = 0; idx < n; ++idx) {
    const data_size_t row = valid_rows[idx];
    const double w = (weights != nullptr) ? static_cast<double>(weights[row]) : 1.0;
    const double y = static_cast<double>(labels[row]);
    const double f = raw_preds[idx];
    double loss = 0.0;
    if (valid_metric_kind == 0 || valid_metric_kind == 1) {
      // 0 = L2 (MSE), 1 = RMSE
      const double diff = f - y;
      loss = diff * diff;
    } else if (is_logloss) {
      // 2 = binary_logloss, 4 = calibrated binary_logloss
      const double f_eff = is_cal_logloss ? (f + score_offset) : f;
      const double z = sigmoid * f_eff;
      const double label = (y > 0.0) ? 1.0 : 0.0;
      const double softplus = (z > 0.0) ? (z + std::log1p(std::exp(-z))) : std::log1p(std::exp(z));
      loss = softplus - label * z;
    } else {
      // 3 = binary_focal, 5 = calibrated binary_focal
      const double f_eff = is_cal_focal ? (f + score_offset) : f;
      const double z = sigmoid * f_eff;
      const double label = (y > 0.0) ? 1.0 : 0.0;
      const double p = StableSigmoidCpu(z);
      const double pt = (label > 0.5) ? p : (1.0 - p);
      const double softplus = (z > 0.0) ? (z + std::log1p(std::exp(-z))) : std::log1p(std::exp(z));
      const double bce = softplus - label * z;
      const double alpha_t = (focal_alpha >= 0.0) ? ((label > 0.5) ? focal_alpha : (1.0 - focal_alpha)) : 1.0;
      loss = alpha_t * std::pow(std::max(0.0, 1.0 - pt), focal_gamma) * bce;
    }
    sum_loss += w * loss;
    sum_w += w;
  }
  const double mean_loss = (sum_w > 0.0) ? (sum_loss / sum_w) : 0.0;
  return (valid_metric_kind == 1) ? std::sqrt(std::max(0.0, mean_loss)) : mean_loss;
}

inline bool IsRegressionL2ObjectiveName(const std::string& obj) {
  return obj == "regression" || obj == "regression_l2" || obj == "l2" ||
         obj == "mean_squared_error" || obj == "mse" ||
         obj == "l2_root" || obj == "root_mean_squared_error" || obj == "rmse";
}

inline bool IsBinaryObjectiveName(const std::string& obj) {
  return obj == "binary" || obj == "binary_logloss" || obj == "focal" ||
         obj == "binary_focal" || obj == "focal_loss";
}

inline bool IsMulticlassObjectiveName(const std::string& obj) {
  return obj == "multiclass" || obj == "softmax";
}

// Same list as CUDAEnsembleTrainer's IsRankingObjective.
inline bool IsRankingObjectiveName(const std::string& obj) {
  return obj == "lambdarank" || obj == "rank_xendcg" || obj == "xe_ndcg" || obj == "xe_ndcg_mart" ||
         obj == "xendcg" || obj == "xendcg_mart" || obj == "query_softmax" || obj == "querysmax" ||
         obj == "query_smax" || obj == "listnet" || obj == "yetirank" || obj == "yeti_rank";
}

// Cutoffs and label gains as the ranking objectives and NDCGMetric resolve them (defaults filled in).
inline std::vector<data_size_t> ResolvedEvalAt(const Config& config) {
  std::vector<data_size_t> eval_at = config.eval_at;
  DCGCalculator::DefaultEvalAt(&eval_at);
  return eval_at;
}

inline std::vector<double> ResolvedLabelGain(const Config& config) {
  std::vector<double> label_gain = config.label_gain;
  DCGCalculator::DefaultLabelGain(&label_gain);
  return label_gain;
}

}  // namespace detail

/*!
 * \brief Train K single-output or multiclass ensemble members natively on CPU or Metal GPU
 *        sharing one parent Dataset. Ranking objectives and query Datasets are CPU-only here.
 *
 * Ranking members train on whole queries: rows a row policy or base_row_mult leaves out still take part in
 * their query's gradients and are only masked out of the trees (GBDT::SetRowMult), as in CUDAEnsembleTrainer.
 */
inline CpuEnsembleTrainResult TrainEnsembleHostOrMetal(
    const Dataset* train_data,
    const std::string& base_parameters,
    const std::vector<CpuEnsembleMemberSpec>& specs,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    int num_iterations,
    int early_stopping_rounds,
    int early_stopping_mode,
    bool return_oof,
    bool oof_raw_score,
    int valid_metric_kind,
    int num_oof_groups,
    const uint8_t* base_exempt_fold,
    bool need_valid_metrics,
    double time_limit_sec,
    bool shared_feature_sampling,
    bool use_metal) {
  const char* api_name = use_metal ? "FLC_EnsembleTrainMetal" : "FLC_EnsembleTrainCPU";
  if (use_metal) {
#ifndef USE_METAL
    Log::Fatal("FLC_EnsembleTrainMetal requires a Metal build of Falcata.");
#endif  // USE_METAL
  }
  CHECK_NOTNULL(train_data);
  if (!std::isfinite(time_limit_sec) || time_limit_sec < 0.0) {
    Log::Fatal("%s: time_limit_sec must be finite and >= 0, got %g", api_name, time_limit_sec);
  }
  const auto t_deadline_start = std::chrono::steady_clock::now();
  const bool has_deadline = (time_limit_sec > 0.0);
  const double clamped_limit_sec = std::min(time_limit_sec, 1e9);
  const auto train_deadline =
      t_deadline_start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                             std::chrono::duration<double>(clamped_limit_sec));
  bool time_limit_hit = false;
  const int num_members = static_cast<int>(specs.size());
  CHECK_GT(num_members, 0);
  const int eff_oof_groups = std::max(1, num_oof_groups);
  if (num_iterations <= 0) {
    Log::Fatal("%s: num_iterations (%d) must be > 0", api_name, num_iterations);
  }
  if (!detail::IsValidMetricKindCpu(valid_metric_kind)) {
    Log::Fatal("%s: invalid valid_metric_kind %d (expected 0..10)", api_name, valid_metric_kind);
  }
  if (early_stopping_mode < 0 || early_stopping_mode > 2) {
    Log::Fatal("%s: invalid early_stopping_mode %d (expected 0..2)", api_name, early_stopping_mode);
  }
  const data_size_t num_data = train_data->num_data();
  const label_t* labels = train_data->metadata().label();
  const label_t* orig_weights = train_data->metadata().weights();
  if (labels == nullptr) {
    Log::Fatal("%s: training Dataset has no labels", api_name);
  }
  if (train_data->metadata().init_score() != nullptr) {
    Log::Fatal("%s: Dataset init_score is not supported", api_name);
  }
  const data_size_t* query_boundaries = train_data->metadata().query_boundaries();
  const data_size_t num_queries = train_data->metadata().num_queries();
  if (use_metal && query_boundaries != nullptr) {
    Log::Fatal("%s: ranking/query datasets are not supported", api_name);
  }

  const auto t_init_start = std::chrono::steady_clock::now();

  auto base_map = Config::Str2Map(base_parameters.c_str());
  ParameterAlias::KeyAliasTransform(&base_map);
  base_map["device_type"] = use_metal ? "metal" : "cpu";
  Config base_config;
  base_config.Set(base_map);
  const bool base_is_reg = detail::IsRegressionL2ObjectiveName(base_config.objective);
  const bool base_is_bin = detail::IsBinaryObjectiveName(base_config.objective);
  const bool base_is_multi = detail::IsMulticlassObjectiveName(base_config.objective);
  const bool base_is_rank = !use_metal && detail::IsRankingObjectiveName(base_config.objective);
  if (!base_is_reg && !base_is_bin && !base_is_multi && !base_is_rank) {
    Log::Fatal(
        "%s: only regression (L2), binary, focal, %s objectives are supported; got '%s'",
        api_name, use_metal ? "and multiclass" : "multiclass, and ranking", base_config.objective.c_str());
  }
  if (base_is_rank) {
    if (query_boundaries == nullptr || num_queries <= 0) {
      Log::Fatal("%s: ranking objective '%s' requires Dataset query group metadata",
                 api_name, base_config.objective.c_str());
    }
    if (query_boundaries[num_queries] != num_data) {
      Log::Fatal("%s: the query groups cover %d of the Dataset's %d rows",
                 api_name, query_boundaries[num_queries], num_data);
    }
    if (train_data->metadata().positions() != nullptr && train_data->metadata().num_position_ids() > 0) {
      Log::Fatal("%s: ranking objectives with position debiasing are not supported", api_name);
    }
    if (fold_ids != nullptr) {
      if (base_config.eval_at.size() != 1) {
        Log::Fatal("%s: ranking CV requires a single eval_at cutoff (got %zu)", api_name, base_config.eval_at.size());
      }
      // Every label, not only those of the folds this call validates on, as in CUDAEnsembleTrainer.
      const std::vector<double> label_gain = detail::ResolvedLabelGain(base_config);
      DCGCalculator::CheckMetadata(train_data->metadata(), num_queries);
      DCGCalculator::CheckLabel(labels, num_data, &label_gain);
      for (data_size_t q = 0; q < num_queries; ++q) {
        for (data_size_t i = query_boundaries[q] + 1; i < query_boundaries[q + 1]; ++i) {
          if (fold_ids[i] != fold_ids[query_boundaries[q]]) {
            Log::Fatal("%s: ranking fold_ids split query %d across multiple folds "
                       "(use query-grouped folds such as GroupKFold or query-aligned TimeSeriesSplit)", api_name, q);
          }
        }
      }
    }
  } else if (query_boundaries != nullptr && base_config.bagging_by_query) {
    // Row policies may cut through queries, which drops the groups of a member's Dataset.
    Log::Fatal("%s: bagging_by_query=true requires a ranking objective", api_name);
  }
  const int num_class = base_is_multi ? base_config.num_class : 1;
  if (base_is_multi) {
    if (num_class < 2) {
      Log::Fatal("%s: multiclass objective requires num_class >= 2; got num_class=%d", api_name, num_class);
    }
    // Validate ALL dataset labels up front (including held-out validation rows), matching CUDAEnsembleTrainer.
    for (data_size_t i = 0; i < num_data; ++i) {
      const label_t lv = labels[i];
      if (!std::isfinite(static_cast<double>(lv)) || lv < 0.0f || lv >= static_cast<label_t>(num_class)) {
        Log::Fatal("%s: multiclass label must be in [0, %d), got %g",
                   api_name, num_class, static_cast<double>(lv));
      }
      const int lbl = static_cast<int>(lv);
      if (lbl < 0 || lbl >= num_class) {
        Log::Fatal("%s: multiclass label must be in [0, %d), got %g",
                   api_name, num_class, static_cast<double>(lv));
      }
    }
  } else if (base_config.num_class != 1) {
    Log::Fatal("%s: non-multiclass objectives require num_class == 1; got num_class=%d",
               api_name, base_config.num_class);
  }
  if (base_config.reg_sqrt) {
    Log::Fatal("%s: reg_sqrt=true is not supported", api_name);
  }
  if ((valid_metric_kind == 0 || valid_metric_kind == 1) && !base_is_reg) {
    Log::Fatal("%s: valid_metric_kind=%d (L2/RMSE) requires a regression L2 objective; got '%s'",
               api_name, valid_metric_kind, base_config.objective.c_str());
  }
  if ((valid_metric_kind == 2 || valid_metric_kind == 3 || valid_metric_kind == 4 || valid_metric_kind == 5 ||
       valid_metric_kind == 9 || valid_metric_kind == 10) && !base_is_bin) {
    Log::Fatal("%s: valid_metric_kind=%d (logloss/focal/ap/auc) requires a binary/focal objective; got '%s'",
               api_name, valid_metric_kind, base_config.objective.c_str());
  }
  if ((valid_metric_kind == 6 || valid_metric_kind == 7) && !base_is_multi) {
    Log::Fatal("%s: valid_metric_kind=%d (multi_logloss/multi_error) requires a multiclass objective; got '%s'",
               api_name, valid_metric_kind, base_config.objective.c_str());
  }
  if (valid_metric_kind == 8 && !base_is_rank) {
    Log::Fatal("%s: valid_metric_kind=8 (ndcg) requires a ranking objective; got '%s'",
               api_name, base_config.objective.c_str());
  }
  OMP_SET_NUM_THREADS(base_config.num_threads);

  struct MemberState {
    Config config;
    std::unique_ptr<Dataset> owned_train_ds;
    const Dataset* train_ds_ptr = nullptr;
    bool use_full_train_ds = false;
    int fold_train_cache_idx = -1;
    std::vector<data_size_t> active_rows;
    std::vector<label_t> scaled_weights;
    // Ranking only: per-row multiplicities of the member's training Dataset, set on the Booster (empty = all 1).
    std::vector<uint8_t> train_row_mult;
    const Dataset* valid_ds_ptr = nullptr;
    const std::vector<data_size_t>* valid_rows_ptr = nullptr;
    const NDCGMetric* valid_ndcg = nullptr;
    std::unique_ptr<ObjectiveFunction> objective;
    std::unique_ptr<Boosting> boosting;
    GBDT* gbdt_ptr = nullptr;
    std::vector<double> best_valid_preds;
    int max_iters = 0;
    int eff_es_rounds = 0;
    int eff_valid_metric_kind = 0;
    int best_iter = 0;
    int no_improve = 0;
    double best_score = std::numeric_limits<double>::infinity();
    double valid_wsum = 0.0;
    double last_metric = 0.0;
    bool stopped = false;
    bool finalized = false;
    bool has_valid = false;
    bool is_binary = false;
    bool is_multiclass = false;
    double train_prior = 0.0;
    double val_score_offset = 0.0;
  };

  // Deduplicate held-out validation rows/Datasets and pure-fold training Datasets per unique fold_id.
  std::vector<std::vector<data_size_t>> shared_valid_rows;
  std::vector<std::unique_ptr<Dataset>> shared_valid_ds;
  std::vector<std::unique_ptr<NDCGMetric>> shared_valid_ndcg;
  std::vector<std::vector<data_size_t>> shared_fold_train_rows;
  std::vector<std::unique_ptr<Dataset>> shared_fold_train_ds;
  if (fold_ids != nullptr) {
    int max_fid = -1;
    std::vector<uint8_t> fold_used(256, 0u);
    for (int m = 0; m < num_members; ++m) {
      const int fid = specs[static_cast<size_t>(m)].fold_id;
      if (fid >= 0 && fid <= 255) {
        fold_used[static_cast<size_t>(fid)] = 1u;
        max_fid = std::max(max_fid, fid);
      }
    }
    if (max_fid >= 0) {
      shared_valid_rows.resize(static_cast<size_t>(max_fid + 1));
      shared_valid_ds.resize(static_cast<size_t>(max_fid + 1));
      shared_valid_ndcg.resize(static_cast<size_t>(max_fid + 1));
      shared_fold_train_rows.resize(static_cast<size_t>(max_fid + 1));
      shared_fold_train_ds.resize(static_cast<size_t>(max_fid + 1));
      for (data_size_t i = 0; i < num_data; ++i) {
        const uint8_t f = fold_ids[i];
        if (f <= static_cast<uint8_t>(max_fid) && fold_used[f] != 0u) {
          shared_valid_rows[f].push_back(i);
        }
      }
      for (int f = 0; f <= max_fid; ++f) {
        if (!shared_valid_rows[static_cast<size_t>(f)].empty()) {
          const auto& vr = shared_valid_rows[static_cast<size_t>(f)];
          shared_valid_ds[static_cast<size_t>(f)].reset(new Dataset(static_cast<data_size_t>(vr.size())));
          shared_valid_ds[static_cast<size_t>(f)]->CopyFeatureMapperFrom(train_data);
          shared_valid_ds[static_cast<size_t>(f)]->CopySubrow(
              train_data, vr.data(), static_cast<data_size_t>(vr.size()), true);
          if (base_is_rank) {
            shared_valid_ndcg[static_cast<size_t>(f)].reset(new NDCGMetric(base_config));
            shared_valid_ndcg[static_cast<size_t>(f)]->Init(
                shared_valid_ds[static_cast<size_t>(f)]->metadata(), static_cast<data_size_t>(vr.size()));
          }
        }
      }
    }
  }

  std::vector<MemberState> members(static_cast<size_t>(num_members));
  int max_overall_iters = 0;
  bool any_valid = false;
  bool any_member_es = false;
  std::vector<uint8_t> row_mult(static_cast<size_t>(num_data), 1u);
  // Per-member class counts over its own training rows (base_row_mult kept, held-out fold excluded),
  // matching CUDAEnsembleTrainer, so BalancedRUS/ROS ratios never depend on held-out labels.
  std::unique_ptr<FoldClassCounts> class_counts;
  if (base_is_bin) {
    class_counts.reset(new FoldClassCounts(labels, num_data, base_row_mult, fold_ids, base_exempt_fold, orig_weights));
  }

  const auto& parent_valid_feats = train_data->ValidFeatureIndices();
  const size_t expected_feats = static_cast<size_t>(train_data->num_total_features());

  for (int m = 0; m < num_members; ++m) {
    const auto& sp = specs[static_cast<size_t>(m)];
    auto& st = members[static_cast<size_t>(m)];
    st.max_iters = (sp.max_iterations > 0) ? std::min(sp.max_iterations, num_iterations) : num_iterations;
    if (early_stopping_mode == 1 && sp.early_stopping_rounds >= 0 &&
        sp.early_stopping_rounds != early_stopping_rounds) {
      Log::Fatal("%s: member %d sets per-member early_stopping_rounds=%d, which is "
                 "incompatible with early_stopping_mode=mean (global early_stopping_rounds=%d); use per_fold mode.",
                 api_name, m, sp.early_stopping_rounds, early_stopping_rounds);
    }
    st.eff_es_rounds = (sp.early_stopping_rounds >= 0) ? sp.early_stopping_rounds : early_stopping_rounds;
    st.eff_valid_metric_kind = (sp.valid_metric_kind >= 0) ? sp.valid_metric_kind : valid_metric_kind;
    if (!detail::IsValidMetricKindCpu(st.eff_valid_metric_kind)) {
      Log::Fatal("%s: member %d invalid valid_metric_kind %d", api_name, m, st.eff_valid_metric_kind);
    }
    if (sp.valid_metric_kind >= 0) {
      const bool vmk_is_reg = (st.eff_valid_metric_kind == 0 || st.eff_valid_metric_kind == 1);
      const bool vmk_is_bin = (st.eff_valid_metric_kind >= 2 && st.eff_valid_metric_kind <= 5) ||
                              st.eff_valid_metric_kind == 9 || st.eff_valid_metric_kind == 10;
      const bool vmk_is_multi = (st.eff_valid_metric_kind == 6 || st.eff_valid_metric_kind == 7);
      if ((base_is_reg && !vmk_is_reg) || (base_is_bin && !vmk_is_bin) || (base_is_multi && !vmk_is_multi) ||
          (base_is_rank && st.eff_valid_metric_kind != 8)) {
        Log::Fatal("%s: member %d valid_metric_kind %d incompatible with ensemble objective",
                   api_name, m, st.eff_valid_metric_kind);
      }
    }
    if (early_stopping_mode == 1 &&
        detail::IsHigherBetterMetricCpu(st.eff_valid_metric_kind) != detail::IsHigherBetterMetricCpu(valid_metric_kind)) {
      Log::Fatal("%s: member %d valid_metric_kind=%d has opposite optimization direction "
                 "from global valid_metric_kind=%d under early_stopping_mode=mean; use per_fold mode.",
                 api_name, m, st.eff_valid_metric_kind, valid_metric_kind);
    }
    st.best_score = detail::IsHigherBetterMetricCpu(st.eff_valid_metric_kind)
                        ? -std::numeric_limits<double>::infinity()
                        : std::numeric_limits<double>::infinity();
    if (st.eff_es_rounds > 0) {
      any_member_es = true;
    }
    max_overall_iters = std::max(max_overall_iters, st.max_iters);

    // Merge base parameters + member override, rejecting immutable keys (allowing binary<->focal).
    auto merged_map = base_map;
    if (!sp.param_override.empty()) {
      auto ov_map = Config::Str2Map(sp.param_override.c_str());
      ParameterAlias::KeyAliasTransform(&ov_map);
      for (const auto& kv : ov_map) {
        if (ClassifyEnsembleOverrideKey(kv.first) == C_API_ENSEMBLE_OVERRIDE_IMMUTABLE) {
          const bool compat_binary_focal =
              (kv.first == "objective" && base_is_bin && detail::IsBinaryObjectiveName(kv.second));
          if (!compat_binary_focal) {
            Log::Fatal("%s: member %d attempts to override immutable parameter '%s'",
                       api_name, m, kv.first.c_str());
          }
        }
        merged_map[kv.first] = kv.second;
      }
    }
    merged_map["device_type"] = use_metal ? "metal" : "cpu";
    st.config.Set(merged_map);
    if (st.config.tree_learner != std::string("serial")) {
      st.config.tree_learner = "serial";
    }
    if (st.config.reg_sqrt) {
      Log::Fatal("%s: member %d sets unsupported reg_sqrt=true", api_name, m);
    }
    if (st.config.boosting == std::string("dart") && st.eff_es_rounds > 0 && early_stopping_mode != 0) {
      Log::Fatal("%s: member %d uses boosting=dart which does not support early stopping", api_name, m);
    }
    if (base_is_multi) {
      if (st.config.boosting != std::string("gbdt")) {
        Log::Fatal("%s: member %d requires boosting=gbdt for multiclass objectives; got '%s'",
                   api_name, m, st.config.boosting.c_str());
      }
      if (!detail::IsMulticlassObjectiveName(st.config.objective) || st.config.num_class != num_class) {
        Log::Fatal("%s: member %d resolved to incompatible objective '%s' (num_class=%d, expected %d)",
                   api_name, m, st.config.objective.c_str(), st.config.num_class, num_class);
      }
      if (st.eff_valid_metric_kind == 7 && st.config.multi_error_top_k != 1) {
        Log::Fatal("%s: member %d multi_error_top_k=%d != 1 is not supported",
                   api_name, m, st.config.multi_error_top_k);
      }
    } else if (base_is_rank) {
      if (st.config.boosting != std::string("gbdt")) {
        Log::Fatal("%s: member %d requires boosting=gbdt for ranking objectives; got '%s'",
                   api_name, m, st.config.boosting.c_str());
      }
      if (st.config.num_class != 1) {
        Log::Fatal("%s: member %d resolved to unsupported num_class=%d", api_name, m, st.config.num_class);
      }
      // Both rescale earlier trees in later rounds, so a best-iteration prefix would not be the early-stopped model.
      if (st.config.model_shrink_rate > 0.0 || st.config.nesterov) {
        Log::Fatal("%s: member %d: model_shrink_rate > 0 and nesterov=true are not supported for ranking objectives",
                   api_name, m);
      }
      // One metric per fold serves every member of the fold.
      if (detail::ResolvedEvalAt(st.config) != detail::ResolvedEvalAt(base_config)) {
        Log::Fatal("%s: member %d eval_at must match base eval_at for ranking", api_name, m);
      }
      if (detail::ResolvedLabelGain(st.config) != detail::ResolvedLabelGain(base_config)) {
        Log::Fatal("%s: member %d label_gain must match base label_gain for ranking", api_name, m);
      }
    } else if (st.config.num_class != 1 ||
               (!detail::IsRegressionL2ObjectiveName(st.config.objective) &&
                !detail::IsBinaryObjectiveName(st.config.objective))) {
      Log::Fatal("%s: member %d resolved to unsupported objective '%s' (num_class=%d)",
                 api_name, m, st.config.objective.c_str(), st.config.num_class);
    }
    st.is_binary = detail::IsBinaryObjectiveName(st.config.objective);
    st.is_multiclass = detail::IsMulticlassObjectiveName(st.config.objective);
    if (early_stopping_mode == 1 && st.config.early_stopping_min_delta != base_config.early_stopping_min_delta) {
      Log::Fatal("%s: member %d sets per-member early_stopping_min_delta=%g, which is "
                 "incompatible with early_stopping_mode=mean (global early_stopping_min_delta=%g); use per_fold mode.",
                 api_name, m, st.config.early_stopping_min_delta, base_config.early_stopping_min_delta);
    }

    if (!sp.allowed_features.empty()) {
      if (sp.allowed_features.size() != expected_feats) {
        Log::Fatal("%s: member %d allowed_features length (%zu) != num_total_features (%zu)",
                   api_name, m, sp.allowed_features.size(), expected_feats);
      }
      bool any_valid_allowed = false;
      for (const int feat : parent_valid_feats) {
        if (feat >= 0 && static_cast<size_t>(feat) < sp.allowed_features.size() &&
            sp.allowed_features[static_cast<size_t>(feat)] != 0) {
          any_valid_allowed = true;
          break;
        }
      }
      if (!any_valid_allowed) {
        Log::Fatal("%s: member %d allowed_features excludes all valid dataset features", api_name, m);
      }
    }

    // Build uint8_t row_mult using stream_id = 0u (bit-identical to CUDAEnsembleTrainer & pack-order invariant).
    constexpr uint32_t kStreamId = 0u;
    if (sp.fold_id < -1 || sp.fold_id > 255 || (sp.fold_id >= 0 && fold_ids == nullptr)) {
      Log::Fatal("%s: member %d fold_id %d must be -1, or in [0, 255] with fold_ids given",
                 api_name, m, sp.fold_id);
    }
    const bool has_explicit_train_range = (sp.train_start >= 0 || sp.train_end >= 0);
    if (has_explicit_train_range) {
      if (sp.train_start < 0 || sp.train_end <= sp.train_start || sp.train_end > num_data) {
        Log::Fatal("%s: member %d invalid explicit train range [%d, %d) for num_data=%d",
                   api_name, m, sp.train_start, sp.train_end, num_data);
      }
      if (sp.row_policy != RowMultPolicy::kFoldMask) {
        Log::Fatal("%s: member %d explicit train range [%d, %d) requires row_policy=kFoldMask",
                   api_name, m, sp.train_start, sp.train_end);
      }
      if (base_is_rank) {
        for (data_size_t q = 0; q < num_queries; ++q) {
          const data_size_t q_start = query_boundaries[q];
          const data_size_t q_end = query_boundaries[q + 1];
          if (q_start < sp.train_end && q_end > sp.train_start &&
              (q_start < sp.train_start || q_end > sp.train_end)) {
            Log::Fatal("%s: member %d explicit train range [%d, %d) splits ranking query %d [%d, %d)",
                       api_name, m, sp.train_start, sp.train_end, q, q_start, q_end);
          }
        }
      }
    }
    // A member with fold_id >= 0 is a CV member whatever its row policy (see EnsembleMemberSpec).
    const bool cv_member = fold_ids != nullptr && sp.fold_id >= 0;
    if (has_explicit_train_range && cv_member &&
        static_cast<size_t>(sp.fold_id) < shared_valid_rows.size()) {
      for (const data_size_t vr : shared_valid_rows[static_cast<size_t>(sp.fold_id)]) {
        if (vr >= sp.train_start && vr < sp.train_end) {
          Log::Fatal("%s: member %d validation row %d overlaps explicit train range [%d, %d)",
                     api_name, m, vr, sp.train_start, sp.train_end);
        }
      }
    }
    const bool use_base = (base_row_mult != nullptr) && sp.apply_base_row_mult;
    bool is_dynamic_rus = false;
    double dynamic_rus_expected_prior = 0.5;
    switch (sp.row_policy) {
      case RowMultPolicy::kAll:
        FillRowMultAllCPU(row_mult.data(), num_data);
        break;
      case RowMultPolicy::kSubsample:
        if (!(sp.row_param > 0.0 && sp.row_param <= 1.0)) {
          Log::Fatal("%s: member %d Subsample fraction must be in (0, 1], got %g", api_name, m, sp.row_param);
        }
        FillRowMultSubsampleCPU(row_mult.data(), num_data, static_cast<float>(sp.row_param),
                                sp.member_seed, kStreamId);
        break;
      case RowMultPolicy::kBootstrap:
        FillRowMultBootstrapCPU(row_mult.data(), num_data, sp.member_seed, kStreamId);
        break;
      case RowMultPolicy::kFoldMask:
        if (fold_ids == nullptr || sp.fold_id < 0 || sp.fold_id > 255) {
          Log::Fatal("%s: fold_ids and valid member fold_id [0..255] required for kFoldMask", api_name);
        }
        if (has_explicit_train_range) {
          std::fill(row_mult.begin(), row_mult.end(), static_cast<uint8_t>(0u));
          std::fill(row_mult.begin() + sp.train_start, row_mult.begin() + sp.train_end, static_cast<uint8_t>(1u));
        } else {
          FillRowMultFoldMaskCPU(row_mult.data(), fold_ids, num_data, static_cast<uint8_t>(sp.fold_id));
        }
        break;
      case RowMultPolicy::kBalancedRUS:
      case RowMultPolicy::kBalancedROS:
      case RowMultPolicy::kBalancedRUSDynamic: {
        const bool rus = (sp.row_policy == RowMultPolicy::kBalancedRUS);
        const bool rus_dyn = (sp.row_policy == RowMultPolicy::kBalancedRUSDynamic);
        if (!st.is_binary) {
          Log::Fatal("%s: member %d %s requires a binary/focal objective", api_name, m,
                     (rus || rus_dyn) ? "BalancedRUS" : "BalancedROS");
        }
        if (!std::isfinite(sp.row_param)) {
          Log::Fatal("%s: member %d balance ratio must be finite (<= 0 for auto), got %g", api_name, m,
                     sp.row_param);
        }
        const BinaryClassCounts cc = class_counts->TrainingCounts(cv_member ? sp.fold_id : -1, use_base);
        if (cc.n_pos <= 0.0 || cc.n_neg <= 0.0) {
          Log::Fatal("%s: member %d BalancedRUS/ROS need both binary classes in its training rows",
                     api_name, m);
        }
        const double ratio = ResolveBalanceRatio(sp.row_param, cc);
        if (rus_dyn) {
          is_dynamic_rus = true;
          const double p_maj = std::min(1.0, (cc.minority() / ratio) / cc.majority());
          const double exp_min = cc.minority();
          const double exp_maj = cc.majority() * p_maj;
          const double exp_pos = cc.pos_is_minority() ? exp_min : exp_maj;
          dynamic_rus_expected_prior = (exp_min + exp_maj > 0.0) ? (exp_pos / (exp_min + exp_maj)) : 0.5;
          const double base_bf = (st.config.bagging_freq > 0) ? st.config.bagging_fraction : 1.0;
          st.config.bagging_freq = std::max(1, st.config.bagging_freq);
          st.config.bagging_fraction = 1.0;
          if (cc.pos_is_minority()) {
            st.config.pos_bagging_fraction = base_bf;
            st.config.neg_bagging_fraction = std::max(1e-6, base_bf * p_maj);
          } else {
            st.config.neg_bagging_fraction = base_bf;
            st.config.pos_bagging_fraction = std::max(1e-6, base_bf * p_maj);
          }
          if (cv_member) {
            FillRowMultFoldMaskCPU(row_mult.data(), fold_ids, num_data, static_cast<uint8_t>(sp.fold_id));
          } else {
            FillRowMultAllCPU(row_mult.data(), num_data);
          }
        } else if (rus) {
          const float p_maj = static_cast<float>(std::min(1.0, (cc.minority() / ratio) / cc.majority()));
          FillRowMultBalancedRUSRateCPU(row_mult.data(), labels, num_data, cc.pos_is_minority(), p_maj,
                                        sp.member_seed, kStreamId);
        } else {
          const double target_mult = std::min(255.0, std::max(1.0, (cc.majority() * ratio) / cc.minority()));
          FillRowMultBalancedROSMultCPU(row_mult.data(), labels, num_data, cc.pos_is_minority(), target_mult,
                                        sp.row_stochastic, sp.member_seed, kStreamId);
        }
        break;
      }
      default:
        Log::Fatal("%s: invalid row_policy %d", api_name, static_cast<int>(sp.row_policy));
    }
    const bool need_fold_compose =
        cv_member && sp.row_policy != RowMultPolicy::kFoldMask && sp.row_policy != RowMultPolicy::kBalancedRUSDynamic;
    if (need_fold_compose || use_base) {
      ApplyFoldAndBaseRowMultCPU(row_mult.data(),
                                 need_fold_compose ? fold_ids : nullptr,
                                 cv_member ? sp.fold_id : -1,
                                 use_base ? base_row_mult : nullptr,
                                 use_base ? base_exempt_fold : nullptr,
                                 num_data);
    }
    // checked here: the rows are materialized below, so GBDT never sees the multiplicities
    if (st.config.trees_per_gradient > 1 && (sp.row_policy != RowMultPolicy::kAll || base_row_mult != nullptr)) {
      Log::Fatal("%s: member %d: trees_per_gradient > 1 is not supported with folds, row sampling "
                 "or base_row_mult", api_name, m);
    }

    // Collect active training rows, scaled weights, and effective positive training prior.
    std::vector<data_size_t> active_rows;
    active_rows.reserve(static_cast<size_t>(num_data));
    bool has_gt1 = false;
    double w_pos = 0.0;
    double w_tot = 0.0;
    data_size_t cnt_pos = 0;
    data_size_t cnt_neg = 0;
    for (data_size_t i = 0; i < num_data; ++i) {
      const uint8_t mult = row_mult[static_cast<size_t>(i)];
      if (mult > 0u) {
        active_rows.push_back(i);
        if (mult > 1u) {
          has_gt1 = true;
        }
        const double w = static_cast<double>(mult) *
                         ((orig_weights != nullptr) ? static_cast<double>(orig_weights[i]) : 1.0);
        w_tot += w;
        if (labels[i] > 0.0f) {
          w_pos += w;
          ++cnt_pos;
        } else {
          ++cnt_neg;
        }
      }
    }
    if (active_rows.empty()) {
      Log::Fatal("%s: member %d has 0 active training rows", api_name, m);
    }
    st.train_prior = (st.is_multiclass || base_is_rank)
                         ? 0.0
                         : (is_dynamic_rus ? dynamic_rus_expected_prior
                                           : ((w_tot > 0.0) ? (w_pos / w_tot) : 0.0));
    if (st.is_binary) {
      double lw_pos = 1.0;
      double lw_neg = 1.0;
      ComputeBinaryLabelWeights(
          st.config.is_unbalance, static_cast<double>(st.config.scale_pos_weight),
          static_cast<double>(st.config.focal_alpha), cnt_pos, cnt_neg,
          &lw_pos, &lw_neg);
      double eff_prior = st.train_prior;
      if (st.config.focal_alpha < 0.0 && (lw_pos != 1.0 || lw_neg != 1.0)) {
        const double wp = lw_pos * st.train_prior;
        const double wn = lw_neg * (1.0 - st.train_prior);
        if (wp + wn > 0.0) {
          eff_prior = wp / (wp + wn);
        }
      }
      double unresampled = st.train_prior;
      if (has_explicit_train_range) {
        double rw_pos = 0.0;
        double rw_tot = 0.0;
        for (data_size_t i = sp.train_start; i < sp.train_end; ++i) {
          const double w = (orig_weights != nullptr) ? static_cast<double>(orig_weights[i]) : 1.0;
          rw_tot += w;
          if (labels[i] > 0.0f) {
            rw_pos += w;
          }
        }
        unresampled = (rw_tot > 0.0) ? (rw_pos / rw_tot) : st.train_prior;
      } else if (class_counts != nullptr) {
        unresampled = class_counts->UnresampledTrainingPrior(cv_member ? sp.fold_id : -1);
      }
      const double true_prior = (unresampled > 0.0 && unresampled < 1.0) ? unresampled : st.train_prior;
      const double sig = static_cast<double>(st.config.sigmoid);
      if (st.config.asl_gamma_neg > 0.0 || st.config.binary_pos_margin > 0.0) {
        const double eps = static_cast<double>(kEpsilon);
        const double p_clamped = std::min(1.0 - eps, std::max(eps, st.train_prior));
        const double pt_clamped = std::min(1.0 - eps, std::max(eps, true_prior));
        const double u_asym = BinaryLogloss::SolveAsymmetricInitScore(
            p_clamped, 1.0 - p_clamped, lw_pos, lw_neg, sig,
            static_cast<double>(st.config.focal_gamma),
            static_cast<double>(st.config.asl_gamma_neg),
            static_cast<double>(st.config.binary_pos_margin));
        const double u_true = std::log(pt_clamped / (1.0 - pt_clamped)) / sig;
        st.val_score_offset = u_true - u_asym;
      } else {
        st.val_score_offset = ComputePriorOddsOffset(true_prior, eff_prior, sig);
      }
    }

    // Determine whether this member can share the full Dataset or a deduplicated per-fold Dataset.
    const bool all_rows_unit = (active_rows.size() == static_cast<size_t>(num_data)) && !has_gt1;
    const bool pure_fold_mask =
        cv_member && !has_gt1 && !use_base && !has_explicit_train_range &&
        (sp.row_policy == RowMultPolicy::kFoldMask || sp.row_policy == RowMultPolicy::kBalancedRUSDynamic) &&
        static_cast<size_t>(sp.fold_id) < shared_fold_train_rows.size();
    if (base_is_rank && !all_rows_unit && !pure_fold_mask) {
      // Keep every query with a training row whole; its other rows are masked out of the trees only.
      std::vector<data_size_t> query_rows;
      bool all_unit = true;
      for (data_size_t q = 0; q < num_queries; ++q) {
        const bool any_active = std::any_of(row_mult.data() + query_boundaries[q],
                                            row_mult.data() + query_boundaries[q + 1],
                                            [](uint8_t mult) { return mult > 0u; });
        if (!any_active) {
          continue;
        }
        for (data_size_t i = query_boundaries[q]; i < query_boundaries[q + 1]; ++i) {
          query_rows.push_back(i);
          st.train_row_mult.push_back(row_mult[static_cast<size_t>(i)]);
          all_unit = all_unit && row_mult[static_cast<size_t>(i)] == 1u;
        }
      }
      if (all_unit) {
        std::vector<uint8_t>().swap(st.train_row_mult);
      } else if (st.config.data_sample_strategy != std::string("bagging") || st.config.bagging_by_query) {
        Log::Fatal("%s: member %d: ranking with row sampling or a base_row_mult that cuts through queries requires "
                   "data_sample_strategy=bagging and bagging_by_query=false", api_name, m);
      }
      const size_t fidx = cv_member ? static_cast<size_t>(sp.fold_id) : shared_fold_train_rows.size();
      if (query_rows.size() == static_cast<size_t>(num_data)) {
        st.use_full_train_ds = true;
      } else if (!has_explicit_train_range && fidx < shared_fold_train_rows.size() &&
                 query_rows.size() + shared_valid_rows[fidx].size() == static_cast<size_t>(num_data)) {
        // every training row of the fold: share its Dataset
        st.fold_train_cache_idx = sp.fold_id;
        if (shared_fold_train_rows[fidx].empty()) {
          shared_fold_train_rows[fidx] = std::move(query_rows);
        }
      } else {
        st.active_rows = std::move(query_rows);
      }
    } else if (all_rows_unit) {
      st.use_full_train_ds = true;
    } else if (pure_fold_mask) {
      st.fold_train_cache_idx = sp.fold_id;
      if (shared_fold_train_rows[static_cast<size_t>(sp.fold_id)].empty()) {
        shared_fold_train_rows[static_cast<size_t>(sp.fold_id)] = std::move(active_rows);
      }
    } else {
      st.active_rows = std::move(active_rows);
      if (has_gt1) {
        st.scaled_weights.resize(st.active_rows.size());
        for (size_t idx = 0; idx < st.active_rows.size(); ++idx) {
          const data_size_t r = st.active_rows[idx];
          const float ow = (orig_weights != nullptr) ? static_cast<float>(orig_weights[r]) : 1.0f;
          st.scaled_weights[idx] = static_cast<label_t>(ow * static_cast<float>(row_mult[static_cast<size_t>(r)]));
        }
      }
    }

    // Bind deduplicated held-out validation Dataset for CV members.
    if (cv_member && static_cast<size_t>(sp.fold_id) < shared_valid_rows.size() &&
        !shared_valid_rows[static_cast<size_t>(sp.fold_id)].empty()) {
      st.has_valid = true;
      any_valid = true;
      st.valid_rows_ptr = &shared_valid_rows[static_cast<size_t>(sp.fold_id)];
      st.valid_ds_ptr = shared_valid_ds[static_cast<size_t>(sp.fold_id)].get();
      double wsum = 0.0;
      if (base_is_rank) {
        st.valid_ndcg = shared_valid_ndcg[static_cast<size_t>(sp.fold_id)].get();
        const Metadata& valid_meta = st.valid_ds_ptr->metadata();
        for (data_size_t q = 0; q < valid_meta.num_queries(); ++q) {
          wsum += (valid_meta.query_weights() != nullptr) ? static_cast<double>(valid_meta.query_weights()[q]) : 1.0;
        }
      } else {
        for (const data_size_t row : *st.valid_rows_ptr) {
          wsum += (orig_weights != nullptr) ? static_cast<double>(orig_weights[row]) : 1.0;
        }
      }
      st.valid_wsum = wsum;
    }
  }

  bool eff_shared_feature_sampling = shared_feature_sampling;
  std::unique_ptr<ColSampler> shared_col_sampler;
  if (eff_shared_feature_sampling) {
    bool same_allowed_mask = true;
    const auto& first_mask = specs[0].allowed_features;
    for (int m = 1; m < num_members; ++m) {
      if (specs[static_cast<size_t>(m)].allowed_features != first_mask) {
        same_allowed_mask = false;
        break;
      }
    }
    if (!same_allowed_mask) {
      Log::Warning("%s: disabling shared_feature_sampling because members use heterogeneous feature masks.", api_name);
      eff_shared_feature_sampling = false;
    } else {
      shared_col_sampler.reset(new ColSampler(&base_config));
      shared_col_sampler->SetTrainingData(train_data);
      if (!first_mask.empty()) {
        shared_col_sampler->SetAllowedFeatures(first_mask);
      }
    }
  }
  const bool use_shared_col =
      eff_shared_feature_sampling && shared_col_sampler != nullptr && shared_col_sampler->need_reset_bytree();

  CpuEnsembleTrainResult result;
  result.models.resize(static_cast<size_t>(num_members));
  result.best_iterations.assign(static_cast<size_t>(num_members), 0);
  result.member_train_priors.resize(static_cast<size_t>(num_members), 0.0);
  for (int m = 0; m < num_members; ++m) {
    result.member_train_priors[static_cast<size_t>(m)] = members[static_cast<size_t>(m)].train_prior;
  }
  const bool has_fold_masks = (fold_ids != nullptr);
  if ((any_valid || has_fold_masks) && need_valid_metrics) {
    const double init_vm = any_valid ? 0.0 : std::numeric_limits<double>::quiet_NaN();
    result.valid_metrics.assign(static_cast<size_t>(max_overall_iters) * static_cast<size_t>(num_members), init_vm);
  }

  // Validate OOF groups and pre-allocate OOF buffer up front (NaN-initialized for incomplete groups).
  const size_t group_elems = static_cast<size_t>(num_data) * static_cast<size_t>(num_class);
  if (return_oof && (any_valid || has_fold_masks)) {
    for (int m = 0; m < num_members; ++m) {
      if (members[static_cast<size_t>(m)].has_valid) {
        const int g = specs[static_cast<size_t>(m)].oof_group;
        if (g < 0 || g >= eff_oof_groups) {
          Log::Fatal("%s: member %d oof_group (%d) out of range [0, %d)", api_name, m, g, eff_oof_groups);
        }
      }
    }
    result.oof_predictions.assign(static_cast<size_t>(eff_oof_groups) * group_elems, 0.0);
    const double kNanInit = std::numeric_limits<double>::quiet_NaN();
    for (int g = 0; g < eff_oof_groups; ++g) {
      std::array<bool, 256> group_fids{};
      size_t group_valid_rows = 0;
      for (int m = 0; m < num_members; ++m) {
        const auto& st = members[static_cast<size_t>(m)];
        if (!st.has_valid || specs[static_cast<size_t>(m)].oof_group != g) {
          continue;
        }
        const size_t fid = static_cast<size_t>(specs[static_cast<size_t>(m)].fold_id);
        if (!group_fids[fid]) {
          group_fids[fid] = true;
          group_valid_rows += st.valid_rows_ptr->size();
        }
      }
      if (group_valid_rows < static_cast<size_t>(num_data)) {
        double* gptr = result.oof_predictions.data() + static_cast<size_t>(g) * group_elems;
        std::fill(gptr, gptr + group_elems, kNanInit);
      }
    }
  }

  // Matches EnsembleEarlyStoppingMode: 0 = kNone, 1 = kMeanAcrossFolds, 2 = kPerFold.
  const bool use_es_mean = (any_member_es && early_stopping_mode == 1 && any_valid);
  const bool use_es_per_fold = (any_member_es && early_stopping_mode == 2 && any_valid);
  const bool global_higher_better = detail::IsHigherBetterMetricCpu(valid_metric_kind);
  double global_best_mean = global_higher_better ? -std::numeric_limits<double>::infinity()
                                                 : std::numeric_limits<double>::infinity();
  int global_best_iter = 0;
  int global_no_improve = 0;
  int completed_iters = 0;
  int64_t total_trees = 0;
  int64_t idle_steps = 0;
  std::vector<BinaryAPRow> ap_scratch;

  auto valid_metric = [&](const MemberState& st, const double* raw_preds) -> double {
    if (st.valid_ndcg != nullptr) {
      return (st.valid_wsum > 0.0) ? st.valid_ndcg->Eval(raw_preds, nullptr)[0] : 0.0;
    }
    if (st.is_multiclass) {
      return detail::ComputeMulticlassValidMetricCpu(
          raw_preds, labels, orig_weights, *st.valid_rows_ptr, num_class, st.eff_valid_metric_kind);
    }
    return detail::ComputeValidMetricCpu(
        raw_preds, labels, orig_weights, *st.valid_rows_ptr,
        st.eff_valid_metric_kind, st.config.sigmoid, st.config.focal_gamma, st.config.focal_alpha,
        st.val_score_offset, &ap_scratch);
  };

  auto init_member = [&](int m) {
    const auto& sp = specs[static_cast<size_t>(m)];
    auto& st = members[static_cast<size_t>(m)];
    if (st.use_full_train_ds) {
      st.train_ds_ptr = train_data;
    } else if (st.fold_train_cache_idx >= 0) {
      const size_t fidx = static_cast<size_t>(st.fold_train_cache_idx);
      if (shared_fold_train_ds[fidx] == nullptr) {
        const auto& frows = shared_fold_train_rows[fidx];
        shared_fold_train_ds[fidx].reset(new Dataset(static_cast<data_size_t>(frows.size())));
        shared_fold_train_ds[fidx]->CopyFeatureMapperFrom(train_data);
        shared_fold_train_ds[fidx]->CopySubrow(
            train_data, frows.data(), static_cast<data_size_t>(frows.size()), true);
      }
      st.train_ds_ptr = shared_fold_train_ds[fidx].get();
    } else {
      st.owned_train_ds.reset(new Dataset(static_cast<data_size_t>(st.active_rows.size())));
      st.owned_train_ds->CopyFeatureMapperFrom(train_data);
      st.owned_train_ds->CopySubrow(
          train_data, st.active_rows.data(), static_cast<data_size_t>(st.active_rows.size()), true);
      if (!st.scaled_weights.empty()) {
        st.owned_train_ds->SetFloatField("weight", st.scaled_weights.data(),
                                         static_cast<int32_t>(st.scaled_weights.size()));
      }
      std::vector<data_size_t>().swap(st.active_rows);
      std::vector<label_t>().swap(st.scaled_weights);
      st.train_ds_ptr = st.owned_train_ds.get();
    }

    st.objective.reset(ObjectiveFunction::CreateObjectiveFunction(st.config.objective, st.config));
    if (st.objective != nullptr) {
      st.objective->Init(st.train_ds_ptr->metadata(), st.train_ds_ptr->num_data());
    }
    st.boosting.reset(Boosting::CreateBoosting(st.config.boosting, nullptr, st.config.device_type.c_str(), 1));
    std::vector<const Metric*> empty_metrics;
    st.boosting->Init(&st.config, st.train_ds_ptr, st.objective.get(), empty_metrics);
    st.gbdt_ptr = dynamic_cast<GBDT*>(st.boosting.get());
    if (st.gbdt_ptr == nullptr || st.boosting->NumberOfClasses() != num_class ||
        st.boosting->NumModelPerIteration() != num_class || st.boosting->LeafValueDim() != 1) {
      Log::Fatal("%s: member %d must be a scalar-leaf GBDT/RF/DART model with num_class=%d",
                 api_name, m, num_class);
    }
    if (!sp.allowed_features.empty()) {
      st.gbdt_ptr->SetAllowedFeatures(sp.allowed_features);
    }
    if (!st.train_row_mult.empty()) {
      st.gbdt_ptr->SetRowMult(st.train_row_mult.data(), static_cast<data_size_t>(st.train_row_mult.size()));
      std::vector<uint8_t>().swap(st.train_row_mult);
    }
    if (st.has_valid) {
      st.boosting->AddValidDataset(st.valid_ds_ptr, empty_metrics);
    }
  };

  // Deterministic highest-member-index-wins OOF ownership per (oof_group, fold_id),
  // matching CPU/CUDA merge semantics even when Metal releases finished members early.
  std::vector<uint8_t> oof_is_owner(static_cast<size_t>(num_members), 0);
  if (return_oof) {
    std::unordered_map<uint64_t, int> last_owner;
    for (int m = 0; m < num_members; ++m) {
      if (members[static_cast<size_t>(m)].has_valid) {
        const uint64_t key =
            (static_cast<uint64_t>(static_cast<uint32_t>(specs[static_cast<size_t>(m)].oof_group)) << 32) |
            static_cast<uint64_t>(static_cast<uint32_t>(specs[static_cast<size_t>(m)].fold_id));
        last_owner[key] = m;
      }
    }
    for (const auto& kv : last_owner) {
      oof_is_owner[static_cast<size_t>(kv.second)] = 1;
    }
  }

  auto finalize_member = [&](int m, bool release_state) {
    auto& st = members[static_cast<size_t>(m)];
    if (st.finalized) {
      return;
    }
    if (st.boosting == nullptr) {
      // Member was never started (e.g. deadline hit before round 1): build a lightweight 0-tree
      // CPU handle without allocating Metal GPU buffers.
      st.config.device_type = "cpu";
      init_member(m);
    }
    int bi = 0;
    if (use_es_per_fold && st.has_valid && st.eff_es_rounds > 0) {
      bi = st.best_iter;
    } else if (use_es_mean && global_best_iter > 0) {
      bi = std::min(global_best_iter, st.boosting->GetCurrentIteration());
    }
    result.best_iterations[static_cast<size_t>(m)] = bi;

    if (return_oof && st.has_valid && oof_is_owner[static_cast<size_t>(m)]) {
      const size_t group_offset =
          static_cast<size_t>(specs[static_cast<size_t>(m)].oof_group) * group_elems;
      const auto& vr = *st.valid_rows_ptr;
      const size_t n_valid = vr.size();
      if (st.boosting->GetCurrentIteration() == 0) {
        const double kNan = std::numeric_limits<double>::quiet_NaN();
        if (st.is_multiclass) {
          for (size_t idx = 0; idx < n_valid; ++idx) {
            double* dst = result.oof_predictions.data() + group_offset +
                          static_cast<size_t>(vr[idx]) * static_cast<size_t>(num_class);
            for (int c = 0; c < num_class; ++c) {
              dst[c] = kNan;
            }
          }
        } else {
          for (size_t idx = 0; idx < n_valid; ++idx) {
            result.oof_predictions[group_offset + static_cast<size_t>(vr[idx])] = kNan;
          }
        }
      } else {
        const double* oof_src = nullptr;
        if (((use_es_per_fold && st.eff_es_rounds > 0) || use_es_mean) && !st.best_valid_preds.empty()) {
          oof_src = st.best_valid_preds.data();
        } else {
          int64_t pred_len = 0;
          oof_src = st.gbdt_ptr->GetValidRawScore(0, &pred_len);
          CHECK_EQ(pred_len, static_cast<int64_t>(n_valid) * static_cast<int64_t>(num_class));
        }
        if (st.is_multiclass) {
          for (size_t idx = 0; idx < n_valid; ++idx) {
            double* dst = result.oof_predictions.data() + group_offset +
                          static_cast<size_t>(vr[idx]) * static_cast<size_t>(num_class);
            if (oof_raw_score) {
              for (int c = 0; c < num_class; ++c) {
                dst[c] = oof_src[static_cast<size_t>(c) * n_valid + idx];
              }
            } else {
              double wmax = oof_src[idx];
              for (int c = 1; c < num_class; ++c) {
                const double sc = oof_src[static_cast<size_t>(c) * n_valid + idx];
                if (sc > wmax) {
                  wmax = sc;
                }
              }
              double wsum = 0.0;
              for (int c = 0; c < num_class; ++c) {
                const double e = std::exp(oof_src[static_cast<size_t>(c) * n_valid + idx] - wmax);
                dst[c] = e;
                wsum += e;
              }
              const double inv_sum = 1.0 / wsum;
              for (int c = 0; c < num_class; ++c) {
                dst[c] *= inv_sum;
              }
            }
          }
        } else {
          for (size_t idx = 0; idx < n_valid; ++idx) {
            double val = oof_src[idx];
            if (st.is_binary && !oof_raw_score) {
              val = detail::StableSigmoidCpu(st.config.sigmoid * val);
            }
            result.oof_predictions[group_offset + static_cast<size_t>(vr[idx])] = val;
          }
        }
      }
    }

    // Clone into a self-contained Boosting instance owning its own Config/Objective so no
    // raw pointers dangle after temporary MemberState objects are destroyed.
    result.models[static_cast<size_t>(m)] = st.boosting->Clone(0, -1);
    st.finalized = true;
    if (release_state) {
      st.boosting.reset();
      st.gbdt_ptr = nullptr;
      st.objective.reset();
      st.owned_train_ds.reset();
      std::vector<double>().swap(st.best_valid_preds);
    }
  };

  // On Metal, when members are independent (no mean ES, no shared col sampler, no deadline),
  // train member-by-member so only one MetalTreeLearner's GPU buffers stay live at once
  // (O(1) peak Metal RAM and better SLC cache locality) while producing identical outputs.
  const bool use_sequential_metal = use_metal && !use_es_mean && !use_shared_col && !has_deadline;
  double slot_init_ms = 0.0;
  double train_ms = 0.0;

  if (use_sequential_metal) {
    slot_init_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_init_start).count();
    double member_init_total_ms = 0.0;
    const auto t_loop_start = std::chrono::steady_clock::now();
    std::vector<int> member_iters(static_cast<size_t>(num_members), 0);
    for (int m = 0; m < num_members; ++m) {
      const auto t_mi0 = std::chrono::steady_clock::now();
      init_member(m);
      const auto t_mi1 = std::chrono::steady_clock::now();
      const double mi_ms = std::chrono::duration<double, std::milli>(t_mi1 - t_mi0).count();
      slot_init_ms += mi_ms;
      member_init_total_ms += mi_ms;

      auto& st = members[static_cast<size_t>(m)];
      const bool member_needs_valid_eval =
          need_valid_metrics || (use_es_per_fold && st.eff_es_rounds > 0);
      for (int iter = 1; iter <= st.max_iters; ++iter) {
        const bool finished = st.boosting->TrainOneIter(nullptr, nullptr);
        member_iters[static_cast<size_t>(m)] = iter;
        if (!finished) {
          total_trees += num_class;
        }
        if (st.has_valid && member_needs_valid_eval) {
          int64_t pred_len = 0;
          const double* raw_preds = st.gbdt_ptr->GetValidRawScore(0, &pred_len);
          const int64_t expected_len = static_cast<int64_t>(st.valid_rows_ptr->size()) * static_cast<int64_t>(num_class);
          CHECK_EQ(pred_len, expected_len);
          const double score = valid_metric(st, raw_preds);
          st.last_metric = score;
          if (need_valid_metrics) {
            result.valid_metrics[static_cast<size_t>(iter - 1) * static_cast<size_t>(num_members) +
                                 static_cast<size_t>(m)] = score;
          }
          if (use_es_per_fold && st.eff_es_rounds > 0) {
            const double es_delta = st.config.early_stopping_min_delta;
            const bool improved = std::isfinite(score) &&
                                  (st.best_iter == 0 ||
                                   (detail::IsHigherBetterMetricCpu(st.eff_valid_metric_kind)
                                        ? (score > st.best_score + es_delta)
                                        : (score < st.best_score - es_delta)));
            if (improved) {
              st.best_score = score;
              st.best_iter = iter;
              st.no_improve = 0;
              if (return_oof) {
                st.best_valid_preds.assign(raw_preds, raw_preds + pred_len);
              }
            } else {
              ++st.no_improve;
              if (st.no_improve >= st.eff_es_rounds) {
                st.stopped = true;
              }
            }
          }
        }
        if (finished || st.stopped) {
          st.stopped = true;
          break;
        }
      }
      finalize_member(m, /*release_state=*/true);
    }

    for (int m = 0; m < num_members; ++m) {
      completed_iters = std::max(completed_iters, member_iters[static_cast<size_t>(m)]);
    }
    for (int iter = 1; iter <= completed_iters; ++iter) {
      for (int m = 0; m < num_members; ++m) {
        if (iter > member_iters[static_cast<size_t>(m)]) {
          ++idle_steps;
          if (need_valid_metrics && members[static_cast<size_t>(m)].has_valid) {
            result.valid_metrics[static_cast<size_t>(iter - 1) * static_cast<size_t>(num_members) +
                                 static_cast<size_t>(m)] = members[static_cast<size_t>(m)].last_metric;
          }
        }
      }
    }
    const double total_loop_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_loop_start).count();
    train_ms = std::max(0.0, total_loop_ms - member_init_total_ms);
  } else {
    double lockstep_lazy_init_ms = 0.0;
    if (!has_deadline) {
      for (int m = 0; m < num_members; ++m) {
        init_member(m);
      }
    }
    const auto t_init_end = std::chrono::steady_clock::now();
    slot_init_ms = std::chrono::duration<double, std::milli>(t_init_end - t_init_start).count();
    const auto t_train_start = t_init_end;

    for (int iter = 1; iter <= max_overall_iters; ++iter) {
      if (has_deadline && std::chrono::steady_clock::now() >= train_deadline) {
        bool any_left = false;
        for (int m = 0; m < num_members; ++m) {
          if (!members[static_cast<size_t>(m)].stopped && iter <= members[static_cast<size_t>(m)].max_iters) {
            any_left = true;
            break;
          }
        }
        if (any_left) {
          time_limit_hit = true;
        }
        break;
      }
      bool any_trained = false;
      bool mid_iter_timeout = false;
      int timeout_break_m = num_members;
      double iter_metric_sum = 0.0;
      int iter_metric_cnt = 0;

      std::vector<std::vector<int>> iter_shared_samples;
      if (use_shared_col) {
        iter_shared_samples.resize(static_cast<size_t>(num_class));
        for (int c = 0; c < num_class; ++c) {
          shared_col_sampler->ResetByTree();
          iter_shared_samples[static_cast<size_t>(c)] = shared_col_sampler->used_feature_indices();
        }
      }

      for (int m = 0; m < num_members; ++m) {
        auto& st = members[static_cast<size_t>(m)];
        if (st.stopped || iter > st.max_iters) {
          ++idle_steps;
          if (st.has_valid) {
            if (need_valid_metrics) {
              result.valid_metrics[static_cast<size_t>(iter - 1) * static_cast<size_t>(num_members) +
                                   static_cast<size_t>(m)] = st.last_metric;
            }
            if (st.valid_wsum > 0.0) {
              iter_metric_sum += st.last_metric;
              ++iter_metric_cnt;
            }
          }
          continue;
        }
        if (has_deadline && std::chrono::steady_clock::now() >= train_deadline) {
          time_limit_hit = true;
          mid_iter_timeout = true;
          timeout_break_m = m;
          break;
        }
        if (st.boosting == nullptr) {
          const auto t_mi0 = std::chrono::steady_clock::now();
          init_member(m);
          const auto t_mi1 = std::chrono::steady_clock::now();
          const double mi_ms = std::chrono::duration<double, std::milli>(t_mi1 - t_mi0).count();
          slot_init_ms += mi_ms;
          lockstep_lazy_init_ms += mi_ms;
        }
        any_trained = true;
        if (use_shared_col) {
          st.gbdt_ptr->SetNextIterSharedFeatureSamples(iter_shared_samples);
        }
        const bool finished = st.boosting->TrainOneIter(nullptr, nullptr);
        if (!finished) {
          total_trees += num_class;
        }

        const bool member_needs_valid_eval =
            need_valid_metrics || use_es_mean || (use_es_per_fold && st.eff_es_rounds > 0);
        if (st.has_valid && member_needs_valid_eval) {
          int64_t pred_len = 0;
          const double* raw_preds = st.gbdt_ptr->GetValidRawScore(0, &pred_len);
          const int64_t expected_len = static_cast<int64_t>(st.valid_rows_ptr->size()) * static_cast<int64_t>(num_class);
          CHECK_EQ(pred_len, expected_len);
          const double score = valid_metric(st, raw_preds);
          st.last_metric = score;
          if (need_valid_metrics) {
            result.valid_metrics[static_cast<size_t>(iter - 1) * static_cast<size_t>(num_members) +
                                 static_cast<size_t>(m)] = score;
          }
          if (st.valid_wsum > 0.0) {
            iter_metric_sum += score;
            ++iter_metric_cnt;
          }

          if (use_es_per_fold && st.eff_es_rounds > 0) {
            const double es_delta = st.config.early_stopping_min_delta;
            const bool improved = std::isfinite(score) &&
                                  (st.best_iter == 0 ||
                                   (detail::IsHigherBetterMetricCpu(st.eff_valid_metric_kind)
                                        ? (score > st.best_score + es_delta)
                                        : (score < st.best_score - es_delta)));
            if (improved) {
              st.best_score = score;
              st.best_iter = iter;
              st.no_improve = 0;
              if (return_oof) {
                st.best_valid_preds.assign(raw_preds, raw_preds + pred_len);
              }
            } else {
              ++st.no_improve;
              if (st.no_improve >= st.eff_es_rounds) {
                st.stopped = true;
              }
            }
          }
        }
        if (finished) {
          st.stopped = true;
        }
        if (use_metal && !use_es_mean && (st.stopped || iter == st.max_iters)) {
          st.stopped = true;
          finalize_member(m, /*release_state=*/true);
        }
      }

      if (!any_trained) {
        break;
      }
      if (mid_iter_timeout) {
        // Preserve partial-round metrics for members that finished this round (carrying forward
        // last_metric for already-stopped members and filling interrupted members with NaN)
        // so best_iterations[m] <= completed_iters == valid_metrics.rows() always holds, without updating mean-ES.
        completed_iters = iter;
        if (need_valid_metrics && !result.valid_metrics.empty()) {
          const double kNan = std::numeric_limits<double>::quiet_NaN();
          for (int m_rem = timeout_break_m; m_rem < num_members; ++m_rem) {
            auto& st_rem = members[static_cast<size_t>(m_rem)];
            if (st_rem.has_valid) {
              const bool already_done = st_rem.stopped || iter > st_rem.max_iters;
              result.valid_metrics[static_cast<size_t>(iter - 1) * static_cast<size_t>(num_members) +
                                   static_cast<size_t>(m_rem)] =
                  already_done ? st_rem.last_metric : kNan;
            }
          }
        }
        break;
      }
      completed_iters = iter;

      if (use_es_mean && iter_metric_cnt > 0) {
        const double mean_score = iter_metric_sum / static_cast<double>(iter_metric_cnt);
        const double es_delta = base_config.early_stopping_min_delta;
        const bool mean_improved = std::isfinite(mean_score) &&
                                   (global_best_iter == 0 ||
                                    (global_higher_better ? (mean_score > global_best_mean + es_delta)
                                                          : (mean_score < global_best_mean - es_delta)));
        if (mean_improved) {
          global_best_mean = mean_score;
          global_best_iter = iter;
          global_no_improve = 0;
          if (return_oof) {
            for (int m = 0; m < num_members; ++m) {
              auto& st = members[static_cast<size_t>(m)];
              if (st.has_valid) {
                int64_t pred_len = 0;
                const double* raw_preds = st.gbdt_ptr->GetValidRawScore(0, &pred_len);
                CHECK_EQ(pred_len, static_cast<int64_t>(st.valid_rows_ptr->size()) * static_cast<int64_t>(num_class));
                st.best_valid_preds.assign(raw_preds, raw_preds + pred_len);
              }
            }
          }
        } else {
          ++global_no_improve;
          if (global_no_improve >= early_stopping_rounds) {
            break;
          }
        }
      }
    }

    for (int m = 0; m < num_members; ++m) {
      if (!members[static_cast<size_t>(m)].finalized) {
        finalize_member(m, /*release_state=*/false);
      }
    }
    train_ms = std::max(
        0.0,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_train_start).count() -
            lockstep_lazy_init_ms);
  }

  // Trim valid_metrics to completed_iters rows if stopped early.
  if (!result.valid_metrics.empty() && completed_iters < max_overall_iters) {
    result.valid_metrics.resize(static_cast<size_t>(completed_iters) * static_cast<size_t>(num_members));
  }

  result.global_best_iteration = use_es_mean ? global_best_iter : 0;
  result.stats.num_members = num_members;
  result.stats.slots_allocated = use_sequential_metal ? 1 : (use_metal ? num_members : 1);
  result.stats.num_waves_initial = use_sequential_metal ? num_members : (use_metal ? 1 : num_members);
  result.stats.completed_iterations = completed_iters;
  result.stats.total_trees_trained = total_trees;
  result.stats.idle_member_steps = idle_steps;
  result.stats.shared_feature_sampling = eff_shared_feature_sampling;
  result.stats.peak_vram_mb = 0.0;
  result.stats.slot_init_ms = slot_init_ms;
  result.stats.train_ms = train_ms;
  result.stats.time_limit_reached = time_limit_hit;
  return result;
}

/*!
 * \brief Train K single-output, multiclass or ranking ensemble members natively on CPU sharing one parent Dataset.
 */
inline CpuEnsembleTrainResult TrainEnsembleCPU(
    const Dataset* train_data,
    const std::string& base_parameters,
    const std::vector<CpuEnsembleMemberSpec>& specs,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    int num_iterations,
    int early_stopping_rounds,
    int early_stopping_mode,
    bool return_oof,
    bool oof_raw_score,
    int valid_metric_kind,
    int num_oof_groups = 1,
    const uint8_t* base_exempt_fold = nullptr,
    bool need_valid_metrics = true,
    double time_limit_sec = 0.0,
    bool shared_feature_sampling = false) {
  return TrainEnsembleHostOrMetal(
      train_data, base_parameters, specs, fold_ids, base_row_mult, num_iterations,
      early_stopping_rounds, early_stopping_mode, return_oof, oof_raw_score,
      valid_metric_kind, num_oof_groups, base_exempt_fold, need_valid_metrics,
      time_limit_sec, shared_feature_sampling, /*use_metal=*/false);
}

/*!
 * \brief Train K single-output or multiclass ensemble members natively on Apple Silicon Metal GPU
 *        sharing one parent Dataset.
 */
inline CpuEnsembleTrainResult TrainEnsembleMetal(
    const Dataset* train_data,
    const std::string& base_parameters,
    const std::vector<CpuEnsembleMemberSpec>& specs,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    int num_iterations,
    int early_stopping_rounds,
    int early_stopping_mode,
    bool return_oof,
    bool oof_raw_score,
    int valid_metric_kind,
    int num_oof_groups = 1,
    const uint8_t* base_exempt_fold = nullptr,
    bool need_valid_metrics = true,
    double time_limit_sec = 0.0,
    bool shared_feature_sampling = false) {
  return TrainEnsembleHostOrMetal(
      train_data, base_parameters, specs, fold_ids, base_row_mult, num_iterations,
      early_stopping_rounds, early_stopping_mode, return_oof, oof_raw_score,
      valid_metric_kind, num_oof_groups, base_exempt_fold, need_valid_metrics,
      time_limit_sec, shared_feature_sampling, /*use_metal=*/true);
}

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_ENSEMBLE_TRAIN_CPU_HPP_
