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
#include <Falcata/utils/deadline_clock.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <array>
#include <cctype>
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

#ifdef USE_METAL
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include "../metal/metal_context.hpp"
#endif  // USE_METAL

#include <Falcata/utils/row_mult.hpp>

#include "../metric/rank_metric.hpp"
#include "../objective/binary_objective.hpp"
#include "../treelearner/col_sampler.hpp"
#include "../treelearner/feature_histogram.hpp"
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
  uint32_t member_seed = 0u;
  bool has_member_seed = false;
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
  // trees each member trained; its model can have fewer (GBDT::FoldModelIterations)
  std::vector<int64_t> member_trees_trained;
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
  return valid_metric_kind >= 0 && valid_metric_kind <= 11;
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
                                    std::vector<BinaryAPRow>* ap_scratch = nullptr,
                                    bool clamp_binary_eps = false) {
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
      if (clamp_binary_eps) {
        const double p = StableSigmoidCpu(z);
        const double pt = (label > 0.5) ? p : (1.0 - p);
        const double pt_safe = (pt > static_cast<double>(kEpsilon)) ? pt : static_cast<double>(kEpsilon);
        loss = -std::log(pt_safe);
      } else {
        const double softplus = (z > 0.0) ? (z + std::log1p(std::exp(-z))) : std::log1p(std::exp(z));
        loss = softplus - label * z;
      }
    } else if (valid_metric_kind == 11) {
      // 11 = cross_entropy against a soft label in [0, 1]
      const double softplus = (f > 0.0) ? (f + std::log1p(std::exp(-f))) : std::log1p(std::exp(f));
      loss = softplus - y * f;
    } else {
      // 3 = binary_focal, 5 = calibrated binary_focal
      const double f_eff = is_cal_focal ? (f + score_offset) : f;
      const double z = sigmoid * f_eff;
      const double label = (y > 0.0) ? 1.0 : 0.0;
      const double p = StableSigmoidCpu(z);
      const double pt = (label > 0.5) ? p : (1.0 - p);
      const double alpha_t = (focal_alpha >= 0.0) ? ((label > 0.5) ? focal_alpha : (1.0 - focal_alpha)) : 1.0;
      if (clamp_binary_eps) {
        const double pt_safe = (pt > static_cast<double>(kEpsilon)) ? pt : static_cast<double>(kEpsilon);
        const double qt = 1.0 - pt;
        const double mod = (focal_gamma == 0.0)
                               ? 1.0
                               : (focal_gamma == 1.0
                                      ? qt
                                      : (focal_gamma == 2.0 ? qt * qt : std::pow(std::max(0.0, qt), focal_gamma)));
        loss = -alpha_t * mod * std::log(pt_safe);
      } else {
        const double softplus = (z > 0.0) ? (z + std::log1p(std::exp(-z))) : std::log1p(std::exp(z));
        const double bce = softplus - label * z;
        loss = alpha_t * std::pow(std::max(0.0, 1.0 - pt), focal_gamma) * bce;
      }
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

inline bool IsSoftLabelObjectiveName(std::string obj) {
  std::transform(obj.begin(), obj.end(), obj.begin(), [](unsigned char c) { return std::tolower(c); });
  return obj == "cross_entropy" || obj == "xentropy";
}

inline bool IsMulticlassObjectiveName(const std::string& obj) {
  return obj == "multiclass" || obj == "softmax";
}

#ifdef USE_METAL
// True when two Metal ensemble members can safely share immutable GPU bin buffers & feature metadata
// without aliasing mutable fixed-point error-feedback state or per-member split constraints.
inline bool AreMetalSharedDatasetConfigsCompatible(const Config& a, const Config& b) {
  if (a.quant_mode == std::string("fixedpoint") || b.quant_mode == std::string("fixedpoint")) {
    return false;
  }
  auto may_use_wide = [](const Config& c) {
    return c.wide_bynode_histograms || !c.split_select_weights.empty() ||
           !c.always_split_variables.empty() || !c.feature_groups.empty() ||
           !c.feature_group_weights.empty();
  };
  if (may_use_wide(a) || may_use_wide(b)) {
    return false;
  }
  return a.monotone_constraints == b.monotone_constraints &&
         a.monotone_constraints_method == b.monotone_constraints_method &&
         a.monotone_penalty == b.monotone_penalty &&
         a.feature_contri == b.feature_contri &&
         a.lambda_l1 == b.lambda_l1 &&
         a.lambda_l2 == b.lambda_l2 &&
         a.min_data_in_leaf == b.min_data_in_leaf &&
         a.min_sum_hessian_in_leaf == b.min_sum_hessian_in_leaf &&
         a.min_gain_to_split == b.min_gain_to_split &&
         a.max_delta_step == b.max_delta_step &&
         a.cat_smooth == b.cat_smooth &&
         a.cat_l2 == b.cat_l2 &&
         a.max_bin == b.max_bin &&
         a.max_bin_by_feature == b.max_bin_by_feature &&
         a.min_data_per_group == b.min_data_per_group &&
         a.max_cat_threshold == b.max_cat_threshold &&
         a.cat_random_search == b.cat_random_search &&
         a.max_cat_to_onehot == b.max_cat_to_onehot &&
         a.extra_trees == b.extra_trees &&
         a.extra_seed == b.extra_seed &&
         a.missing_value_policy == b.missing_value_policy &&
         a.missing_imputation_seed == b.missing_imputation_seed &&
         a.cegb_tradeoff == b.cegb_tradeoff &&
         a.cegb_penalty_split == b.cegb_penalty_split &&
         a.cegb_penalty_feature_lazy == b.cegb_penalty_feature_lazy &&
         a.cegb_penalty_feature_coupled == b.cegb_penalty_feature_coupled &&
         a.linear_tree == b.linear_tree &&
         a.tree_growth == b.tree_growth &&
         a.era_split_mode == b.era_split_mode &&
         a.path_smooth == b.path_smooth;
}

// Persistent worker pool for concurrent Metal ensemble training & dataset init.
class MetalEnsembleWorkerPool {
 public:
  explicit MetalEnsembleWorkerPool(int num_workers) : num_workers_(std::max(1, num_workers)) {
    if (num_workers_ <= 1) return;
    threads_.reserve(static_cast<size_t>(num_workers_));
    try {
      for (int w = 0; w < num_workers_; ++w) {
        threads_.emplace_back([this]() { WorkerLoop(); });
      }
    } catch (...) {
      {
        std::lock_guard<std::mutex> lk(mtx_);
        stop_ = true;
        ++gen_;
      }
      cv_start_.notify_all();
      for (auto& t : threads_) {
        if (t.joinable()) t.join();
      }
      threads_.clear();
      throw;
    }
  }

  ~MetalEnsembleWorkerPool() {
    if (threads_.empty()) return;
    {
      std::lock_guard<std::mutex> lk(mtx_);
      stop_ = true;
      ++gen_;
    }
    cv_start_.notify_all();
    for (auto& t : threads_) {
      if (t.joinable()) t.join();
    }
  }

  MetalEnsembleWorkerPool(const MetalEnsembleWorkerPool&) = delete;
  MetalEnsembleWorkerPool& operator=(const MetalEnsembleWorkerPool&) = delete;

  void Run(int num_tasks, std::function<void(int)> fn) {
    if (num_tasks <= 0) return;
    if (num_tasks == 1 || threads_.empty()) {
      for (int i = 0; i < num_tasks; ++i) {
        fn(i);
      }
      return;
    }
    {
      std::lock_guard<std::mutex> lk(mtx_);
      task_fn_ = std::move(fn);
      num_tasks_ = num_tasks;
      next_task_.store(0, std::memory_order_relaxed);
      first_err_ = nullptr;
      active_workers_ = num_workers_;
      ++gen_;
    }
    cv_start_.notify_all();
    {
      std::unique_lock<std::mutex> lk(mtx_);
      cv_done_.wait(lk, [this]() { return active_workers_ == 0; });
    }
    std::exception_ptr err = first_err_;
    first_err_ = nullptr;
    task_fn_ = nullptr;
    if (err != nullptr) {
      std::rethrow_exception(err);
    }
  }

 private:
  void WorkerLoop() {
    uint64_t seen_gen = 0;
    while (true) {
      {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_start_.wait(lk, [this, seen_gen]() { return stop_ || gen_ != seen_gen; });
        if (stop_) return;
        seen_gen = gen_;
      }
      while (true) {
        const int idx = next_task_.fetch_add(1, std::memory_order_relaxed);
        if (idx >= num_tasks_) break;
        bool had_err = false;
        {
          std::lock_guard<std::mutex> lk(err_mtx_);
          had_err = (first_err_ != nullptr);
        }
        if (had_err) break;
        try {
          task_fn_(idx);
        } catch (...) {
          std::lock_guard<std::mutex> lk(err_mtx_);
          if (first_err_ == nullptr) {
            first_err_ = std::current_exception();
          }
          break;
        }
      }
      {
        std::lock_guard<std::mutex> lk(mtx_);
        if (--active_workers_ == 0) {
          cv_done_.notify_one();
        }
      }
    }
  }

  int num_workers_ = 1;
  std::vector<std::thread> threads_;
  std::mutex mtx_;
  std::mutex err_mtx_;
  std::condition_variable cv_start_;
  std::condition_variable cv_done_;
  uint64_t gen_ = 0;
  bool stop_ = false;
  int active_workers_ = 0;
  int num_tasks_ = 0;
  std::atomic<int> next_task_{0};
  std::function<void(int)> task_fn_;
  std::exception_ptr first_err_;
};

struct OmpThreadRestoreGuard {
  int prev_threads = 0;
  explicit OmpThreadRestoreGuard(int orig_threads) : prev_threads(orig_threads) {}
  ~OmpThreadRestoreGuard() { OMP_SET_NUM_THREADS(prev_threads); }
};
#endif  // USE_METAL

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
  const auto t_deadline_start = DeadlineNow();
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
    Log::Fatal("%s: invalid valid_metric_kind %d (expected 0..11)", api_name, valid_metric_kind);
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

  const auto t_init_start = std::chrono::steady_clock::now();

  auto base_map = Config::Str2Map(base_parameters.c_str());
  ParameterAlias::KeyAliasTransform(&base_map);
  base_map["device_type"] = use_metal ? "metal" : "cpu";
  Config base_config;
  base_config.Set(base_map);
  const bool base_is_reg = detail::IsRegressionL2ObjectiveName(base_config.objective);
  const bool base_is_bin = detail::IsBinaryObjectiveName(base_config.objective);
  const bool base_is_soft = detail::IsSoftLabelObjectiveName(base_config.objective);
  const bool base_is_multi = detail::IsMulticlassObjectiveName(base_config.objective);
  const bool base_is_rank = detail::IsRankingObjectiveName(base_config.objective);
  if (!base_is_reg && !base_is_bin && !base_is_soft && !base_is_multi && !base_is_rank) {
    Log::Fatal(
        "%s: only regression (L2), binary, focal, cross_entropy, multiclass, and ranking objectives are supported; got '%s'",
        api_name, base_config.objective.c_str());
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
  if (base_is_soft) {
    CheckSoftLabels(train_data->metadata(), num_data, fold_ids, specs, api_name);
  }
  // Validate all dataset labels up front (including held-out rows), matching CUDAEnsembleTrainer.
  train_data->metadata().CheckNoNaNLabels("objective", base_config.objective.c_str());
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
  if ((valid_metric_kind == 11) != base_is_soft) {
    Log::Fatal("%s: valid_metric_kind=11 (cross_entropy) goes with objective=cross_entropy only; got kind %d with '%s'",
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
    bool is_soft = false;  // objective=cross_entropy: labels are probabilities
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

  // CPU members take turns, one tree at a time, so one set of histograms serves them all. Declared before the
  // members, whose learners point into it.
  const auto histogram_store = std::make_shared<HistogramStore>();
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
          (base_is_rank && st.eff_valid_metric_kind != 8) ||
          (base_is_soft != (st.eff_valid_metric_kind == 11))) {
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
    bool overrides_bagging_seed = false;
    if (!sp.param_override.empty()) {
      auto ov_map = Config::Str2Map(sp.param_override.c_str());
      ParameterAlias::KeyAliasTransform(&ov_map);
      const auto bs_it = ov_map.find("bagging_seed");
      overrides_bagging_seed = (bs_it != ov_map.end() && !Common::Trim(bs_it->second).empty());
      for (const auto& kv : ov_map) {
        if (kv.first == "bagging_seed" && Common::Trim(kv.second).empty()) {
          continue;
        }
        if (ClassifyEnsembleOverrideKey(kv.first) == C_API_ENSEMBLE_OVERRIDE_IMMUTABLE) {
          const bool compat_binary_focal =
              (kv.first == "objective" && base_is_bin && detail::IsBinaryObjectiveName(kv.second));
          const bool same_soft =
              (kv.first == "objective" && base_is_soft && detail::IsSoftLabelObjectiveName(kv.second));
          if (!compat_binary_focal && !same_soft) {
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
    if (st.config.oob_early_stopping_window > 0) {
      Log::Fatal("%s: member %d: oob_early_stopping_window > 0 is not supported in ensemble training", api_name, m);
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
                !detail::IsBinaryObjectiveName(st.config.objective) &&
                !detail::IsSoftLabelObjectiveName(st.config.objective))) {
      Log::Fatal("%s: member %d resolved to unsupported objective '%s' (num_class=%d)",
                 api_name, m, st.config.objective.c_str(), st.config.num_class);
    }
    st.is_binary = detail::IsBinaryObjectiveName(st.config.objective);
    st.is_soft = detail::IsSoftLabelObjectiveName(st.config.objective);
    if (st.is_soft) {
      CheckSoftLabelMemberConfig(st.config, api_name, m);
    }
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
    // Match CUDAEnsembleTrainer: static row policies use supplied member_seed (keeping static row_mult independent of
    // per-iter bagging_seed), and fall back to config.bagging_seed when member_seeds is nullptr.
    const uint32_t row_mult_seed = (sp.has_member_seed || (!overrides_bagging_seed && sp.member_seed != 0u))
                                       ? sp.member_seed
                                       : static_cast<uint32_t>(st.config.bagging_seed);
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
                                row_mult_seed, kStreamId);
        break;
      case RowMultPolicy::kBootstrap:
        FillRowMultBootstrapCPU(row_mult.data(), num_data, row_mult_seed, kStreamId);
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
          // Match CUDAEnsembleTrainer: member's own bagging_seed override wins, else supplied member_seed, else config.
          if (!overrides_bagging_seed && (sp.has_member_seed || sp.member_seed != 0u)) {
            st.config.bagging_seed = static_cast<int>(sp.member_seed);
          }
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
                                        row_mult_seed, kStreamId);
        } else {
          const double target_mult = std::min(255.0, std::max(1.0, (cc.majority() * ratio) / cc.minority()));
          FillRowMultBalancedROSMultCPU(row_mult.data(), labels, num_data, cc.pos_is_minority(), target_mult,
                                        sp.row_stochastic, row_mult_seed, kStreamId);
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
        if (st.is_soft) {
          w_pos += w * static_cast<double>(labels[i]);
        } else if (labels[i] > 0.0f) {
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
      eff_shared_feature_sampling && shared_col_sampler != nullptr && shared_col_sampler->need_reset_bytree() &&
      !(use_metal && base_config.feature_fraction_bynode < 1.0 && base_config.feature_fraction_bylevel >= 1.0);

  CpuEnsembleTrainResult result;
  result.models.resize(static_cast<size_t>(num_members));
  result.best_iterations.assign(static_cast<size_t>(num_members), 0);
  result.member_trees_trained.assign(static_cast<size_t>(num_members), 0);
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

  auto valid_metric = [&](const MemberState& st, const double* raw_preds,
                          std::vector<BinaryAPRow>* ap_buf) -> double {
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
        st.val_score_offset, ap_buf, /*clamp_binary_eps=*/use_metal);
  };

  auto init_member = [&](int m, const GBDT* metal_donor = nullptr) {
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
    st.gbdt_ptr = dynamic_cast<GBDT*>(st.boosting.get());
#ifdef USE_METAL
    if (metal_donor != nullptr && st.config.device_type == std::string("metal")) {
      if (st.gbdt_ptr != nullptr) {
        st.gbdt_ptr->SetSharedMetalDatasetFrom(metal_donor);
      }
    }
#else
    (void)metal_donor;
#endif  // USE_METAL
    if (st.gbdt_ptr != nullptr && !use_metal) {
      st.gbdt_ptr->ShareHistogramStore(histogram_store);
    }
    st.boosting->Init(&st.config, st.train_ds_ptr, st.objective.get(), empty_metrics);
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
            if ((st.is_binary || st.is_soft) && !oof_raw_score) {
              val = detail::StableSigmoidCpu(st.config.sigmoid * val);
            }
            result.oof_predictions[group_offset + static_cast<size_t>(vr[idx])] = val;
          }
        }
      }
    }

    // Clone into a self-contained Boosting instance owning its own Config/Objective so no
    // raw pointers dangle after temporary MemberState objects are destroyed.
    result.member_trees_trained[static_cast<size_t>(m)] = st.boosting->NumberOfTotalModel();
    result.models[static_cast<size_t>(m)] = st.boosting->Clone(0, GBDT::FoldModelIterations(st.config, bi));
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
  // train members concurrently across bounded Metal slots while sharing immutable GPU dataset buffers
  // across members using the same Dataset (O(slots) peak Metal RAM, bit-identical outputs).
  const bool use_sequential_metal = use_metal && !use_es_mean && !use_shared_col && !has_deadline;
  double slot_init_ms = 0.0;
  double train_ms = 0.0;
  int reported_slots = use_sequential_metal ? 1 : (use_metal ? num_members : 1);
  int reported_waves = use_sequential_metal ? num_members : (use_metal ? 1 : num_members);

#ifdef USE_METAL
  int metal_slots = 1;
  if (use_metal && num_members > 1) {
    const size_t max_ws = metal::MetalContext::Instance().RecommendedMaxWorkingSetSize();
    const size_t per_slot_est = std::max<size_t>(
        32ULL << 20,
        static_cast<size_t>(num_data) * 64ULL +
            static_cast<size_t>(std::max(31, base_config.num_leaves)) *
                static_cast<size_t>(std::max(1, train_data->num_features())) * 4096ULL);
    const int mem_cap = (max_ws > 0) ? static_cast<int>(std::max<size_t>(1, (max_ws / 3) / per_slot_est)) : 4;
    const int eff_threads = std::max(1, (base_config.num_threads > 0) ? base_config.num_threads : OMP_NUM_THREADS());
    const int hw_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    const int hw_cap = std::min(6, std::max(2, hw_threads / 3));
    metal_slots = std::max(1, std::min({num_members, mem_cap, hw_cap, eff_threads}));
  }

  auto build_metal_shared_folds_and_donors = [&](detail::MetalEnsembleWorkerPool& pool,
                                                 std::vector<int>* out_donor_for_member,
                                                 std::vector<uint8_t>* out_is_donor,
                                                 std::vector<int>* out_donor_list) {
    // 1. Build all needed shared_fold_train_ds in parallel before member init.
    std::vector<size_t> folds_to_build;
    for (size_t fidx = 0; fidx < shared_fold_train_rows.size(); ++fidx) {
      if (!shared_fold_train_rows[fidx].empty() && shared_fold_train_ds[fidx] == nullptr) {
        folds_to_build.push_back(fidx);
      }
    }
    if (!folds_to_build.empty()) {
      pool.Run(static_cast<int>(folds_to_build.size()), [&](int idx) {
        const size_t fidx = folds_to_build[static_cast<size_t>(idx)];
        const auto& frows = shared_fold_train_rows[fidx];
        auto ds = std::make_unique<Dataset>(static_cast<data_size_t>(frows.size()));
        ds->CopyFeatureMapperFrom(train_data);
        ds->CopySubrow(train_data, frows.data(), static_cast<data_size_t>(frows.size()), true);
        shared_fold_train_ds[fidx] = std::move(ds);
      });
    }

    // 2. Assign compatible donors per shared Dataset (full train_data or shared_fold_train_ds[fidx]).
    //    Members with fixedpoint quantization or incompatible per-feature/split configs stay standalone
    //    so they never alias error-feedback state or feature metadata.
    out_donor_for_member->assign(static_cast<size_t>(num_members), -1);
    out_is_donor->assign(static_cast<size_t>(num_members), 0u);
    out_donor_list->clear();
    std::vector<int> full_donors;
    std::vector<std::vector<int>> fold_donors(shared_fold_train_ds.size());
    for (int m = 0; m < num_members; ++m) {
      const auto& st = members[static_cast<size_t>(m)];
      if (st.config.quant_mode == std::string("fixedpoint")) {
        continue;
      }
      if (st.use_full_train_ds) {
        int matched = -1;
        for (int dm : full_donors) {
          if (detail::AreMetalSharedDatasetConfigsCompatible(members[static_cast<size_t>(dm)].config, st.config)) {
            matched = dm;
            break;
          }
        }
        if (matched < 0) {
          full_donors.push_back(m);
        } else {
          (*out_donor_for_member)[static_cast<size_t>(m)] = matched;
          (*out_is_donor)[static_cast<size_t>(matched)] = 1u;
        }
      } else if (st.fold_train_cache_idx >= 0) {
        const size_t fidx = static_cast<size_t>(st.fold_train_cache_idx);
        int matched = -1;
        for (int dm : fold_donors[fidx]) {
          if (detail::AreMetalSharedDatasetConfigsCompatible(members[static_cast<size_t>(dm)].config, st.config)) {
            matched = dm;
            break;
          }
        }
        if (matched < 0) {
          fold_donors[fidx].push_back(m);
        } else {
          (*out_donor_for_member)[static_cast<size_t>(m)] = matched;
          (*out_is_donor)[static_cast<size_t>(matched)] = 1u;
        }
      }
    }
    for (int m = 0; m < num_members; ++m) {
      if ((*out_is_donor)[static_cast<size_t>(m)] != 0u) {
        out_donor_list->push_back(m);
      }
    }
  };
#endif  // USE_METAL

  if (use_sequential_metal) {
    bool ran_concurrent_metal = false;
#ifdef USE_METAL
    if (metal_slots > 1) {
      ran_concurrent_metal = true;
      reported_slots = metal_slots;
      reported_waves = (num_members + metal_slots - 1) / metal_slots;
      const int eff_omp = (base_config.num_threads > 0) ? base_config.num_threads : OMP_NUM_THREADS();
      detail::OmpThreadRestoreGuard omp_guard(base_config.num_threads);
      OMP_SET_NUM_THREADS(std::max(1, eff_omp / metal_slots));

      detail::MetalEnsembleWorkerPool pool(metal_slots);
      std::vector<int> donor_for_member;
      std::vector<uint8_t> is_donor;
      std::vector<int> donor_list;
      build_metal_shared_folds_and_donors(pool, &donor_for_member, &is_donor, &donor_list);

      const auto t_loop_start = std::chrono::steady_clock::now();
      slot_init_ms = std::chrono::duration<double, std::milli>(t_loop_start - t_init_start).count();
      std::vector<int> member_iters(static_cast<size_t>(num_members), 0);
      std::vector<int64_t> member_trees(static_cast<size_t>(num_members), 0);
      std::vector<int> member_final_cur_iter(static_cast<size_t>(num_members), 0);

      auto train_and_snapshot_member = [&](int m, const GBDT* donor_gbdt, bool release_after) {
        auto& st = members[static_cast<size_t>(m)];
        if (st.boosting == nullptr) {
          init_member(m, donor_gbdt);
        }
        std::vector<BinaryAPRow> local_ap_scratch;
        const bool member_needs_valid_eval =
            need_valid_metrics || (use_es_per_fold && st.eff_es_rounds > 0);
        for (int iter = 1; iter <= st.max_iters; ++iter) {
          const bool finished = st.boosting->TrainOneIter(nullptr, nullptr);
          member_iters[static_cast<size_t>(m)] = iter;
          if (!finished) {
            member_trees[static_cast<size_t>(m)] += num_class;
          }
          if (st.has_valid && member_needs_valid_eval) {
            int64_t pred_len = 0;
            const double* raw_preds = st.gbdt_ptr->GetValidRawScore(0, &pred_len);
            const int64_t expected_len =
                static_cast<int64_t>(st.valid_rows_ptr->size()) * static_cast<int64_t>(num_class);
            CHECK_EQ(pred_len, expected_len);
            const double score = valid_metric(st, raw_preds, &local_ap_scratch);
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
          if (st.stopped) {
            break;
          }
        }
        member_final_cur_iter[static_cast<size_t>(m)] = st.boosting->GetCurrentIteration();
        if (return_oof && st.has_valid && oof_is_owner[static_cast<size_t>(m)] &&
            st.best_valid_preds.empty() && member_final_cur_iter[static_cast<size_t>(m)] > 0) {
          int64_t pred_len = 0;
          const double* raw_preds = st.gbdt_ptr->GetValidRawScore(0, &pred_len);
          st.best_valid_preds.assign(raw_preds, raw_preds + pred_len);
        }
        const int best = (use_es_per_fold && st.has_valid && st.eff_es_rounds > 0) ? st.best_iter : 0;
        result.member_trees_trained[static_cast<size_t>(m)] = st.boosting->NumberOfTotalModel();
        result.models[static_cast<size_t>(m)] = st.boosting->Clone(0, GBDT::FoldModelIterations(st.config, best));
        if (release_after) {
          st.boosting.reset();
          st.gbdt_ptr = nullptr;
          st.objective.reset();
          st.owned_train_ds.reset();
        }
      };

      // Partition into standalone members and donor->followers groups.
      std::vector<int> standalone_members;
      std::unordered_map<int, std::vector<int>> donor_followers;
      for (int m = 0; m < num_members; ++m) {
        const int dm = donor_for_member[static_cast<size_t>(m)];
        if (dm >= 0) {
          donor_followers[dm].push_back(m);
        } else if (is_donor[static_cast<size_t>(m)] == 0u) {
          standalone_members.push_back(m);
        }
      }

      // Phase 1: Train standalone members (bounded to metal_slots live learners).
      if (!standalone_members.empty()) {
        pool.Run(static_cast<int>(standalone_members.size()), [&](int idx) {
          train_and_snapshot_member(standalone_members[static_cast<size_t>(idx)], nullptr, /*release_after=*/true);
        });
      }

      // Phase 2: Process donor groups in waves of at most max(1, metal_slots/2) donors so:
      //  (a) peak resident Metal learners stays O(metal_slots), and
      //  (b) followers ALWAYS attach while their donor is idle (zero race on donor's use_i32_hist_).
      const size_t donor_wave_cap = static_cast<size_t>(std::max(1, metal_slots / 2));
      for (size_t d0 = 0; d0 < donor_list.size(); d0 += donor_wave_cap) {
        const size_t d1 = std::min(donor_list.size(), d0 + donor_wave_cap);
        const int n_wave_donors = static_cast<int>(d1 - d0);
        // 2a. Init this wave's donors (do not train yet so their state stays immutable during follower attach).
        pool.Run(n_wave_donors, [&](int idx) {
          init_member(donor_list[d0 + static_cast<size_t>(idx)], nullptr);
        });
        // 2b. Collect and train all followers of this wave's donors concurrently, releasing each on finish.
        std::vector<int> wave_followers;
        for (size_t di = d0; di < d1; ++di) {
          const auto& flist = donor_followers[donor_list[di]];
          wave_followers.insert(wave_followers.end(), flist.begin(), flist.end());
        }
        if (!wave_followers.empty()) {
          pool.Run(static_cast<int>(wave_followers.size()), [&](int idx) {
            const int m = wave_followers[static_cast<size_t>(idx)];
            const int dm = donor_for_member[static_cast<size_t>(m)];
            const GBDT* donor_gbdt = members[static_cast<size_t>(dm)].gbdt_ptr;
            train_and_snapshot_member(m, donor_gbdt, /*release_after=*/true);
          });
        }
        // 2c. All followers are finished and released; now train & release the wave's donors.
        pool.Run(n_wave_donors, [&](int idx) {
          train_and_snapshot_member(donor_list[d0 + static_cast<size_t>(idx)], nullptr, /*release_after=*/true);
        });
      }

      // Deterministically materialize OOF, best_iterations, and release any remaining state on main thread.
      for (int m = 0; m < num_members; ++m) {
        auto& st = members[static_cast<size_t>(m)];
        total_trees += member_trees[static_cast<size_t>(m)];
        int bi = 0;
        if (use_es_per_fold && st.has_valid && st.eff_es_rounds > 0) {
          bi = st.best_iter;
        }
        result.best_iterations[static_cast<size_t>(m)] = bi;
        if (return_oof && st.has_valid && oof_is_owner[static_cast<size_t>(m)]) {
          const size_t group_offset =
              static_cast<size_t>(specs[static_cast<size_t>(m)].oof_group) * group_elems;
          const auto& vr = *st.valid_rows_ptr;
          const size_t n_valid = vr.size();
          if (member_final_cur_iter[static_cast<size_t>(m)] == 0) {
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
            const double* oof_src = st.best_valid_preds.data();
            CHECK_EQ(st.best_valid_preds.size(), n_valid * static_cast<size_t>(num_class));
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
                    if (sc > wmax) wmax = sc;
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
                if ((st.is_binary || st.is_soft) && !oof_raw_score) {
                  val = detail::StableSigmoidCpu(st.config.sigmoid * val);
                }
                result.oof_predictions[group_offset + static_cast<size_t>(vr[idx])] = val;
              }
            }
          }
        }
        st.finalized = true;
        st.boosting.reset();
        st.gbdt_ptr = nullptr;
        st.objective.reset();
        st.owned_train_ds.reset();
        std::vector<double>().swap(st.best_valid_preds);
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
      train_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_loop_start).count();
    }
#endif  // USE_METAL
    if (!ran_concurrent_metal) {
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
          const double score = valid_metric(st, raw_preds, &ap_scratch);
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
        if (st.stopped) {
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
    }
  } else {
    bool ran_concurrent_lockstep_metal = false;
#ifdef USE_METAL
    if (use_metal && !has_deadline && metal_slots > 1) {
      ran_concurrent_lockstep_metal = true;
      reported_slots = metal_slots;
      reported_waves = (num_members + metal_slots - 1) / metal_slots;
      const int eff_omp = (base_config.num_threads > 0) ? base_config.num_threads : OMP_NUM_THREADS();
      detail::OmpThreadRestoreGuard omp_guard(base_config.num_threads);
      OMP_SET_NUM_THREADS(std::max(1, eff_omp / metal_slots));

      detail::MetalEnsembleWorkerPool pool(metal_slots);
      std::vector<int> donor_for_member;
      std::vector<uint8_t> is_donor;
      std::vector<int> donor_list;
      build_metal_shared_folds_and_donors(pool, &donor_for_member, &is_donor, &donor_list);

      if (!donor_list.empty()) {
        pool.Run(static_cast<int>(donor_list.size()), [&](int idx) {
          init_member(donor_list[static_cast<size_t>(idx)], nullptr);
        });
      }
      std::vector<int> rest_members;
      for (int m = 0; m < num_members; ++m) {
        if (members[static_cast<size_t>(m)].boosting == nullptr) {
          rest_members.push_back(m);
        }
      }
      if (!rest_members.empty()) {
        pool.Run(static_cast<int>(rest_members.size()), [&](int idx) {
          const int m = rest_members[static_cast<size_t>(idx)];
          const int dm = donor_for_member[static_cast<size_t>(m)];
          const GBDT* donor_gbdt = (dm >= 0) ? members[static_cast<size_t>(dm)].gbdt_ptr : nullptr;
          init_member(m, donor_gbdt);
        });
      }

      const auto t_init_end = std::chrono::steady_clock::now();
      slot_init_ms = std::chrono::duration<double, std::milli>(t_init_end - t_init_start).count();
      const auto t_train_start = t_init_end;

      std::vector<int> active_members;
      active_members.reserve(static_cast<size_t>(num_members));
      std::vector<uint8_t> iter_finished(static_cast<size_t>(num_members), 0u);
      std::vector<double> iter_scores(static_cast<size_t>(num_members), 0.0);

      for (int iter = 1; iter <= max_overall_iters; ++iter) {
        active_members.clear();
        for (int m = 0; m < num_members; ++m) {
          auto& st = members[static_cast<size_t>(m)];
          if (st.stopped || iter > st.max_iters) {
            ++idle_steps;
            if (st.has_valid && need_valid_metrics) {
              result.valid_metrics[static_cast<size_t>(iter - 1) * static_cast<size_t>(num_members) +
                                   static_cast<size_t>(m)] = st.last_metric;
            }
          } else {
            active_members.push_back(m);
          }
        }
        if (active_members.empty()) {
          break;
        }

        std::vector<std::vector<int>> iter_shared_samples;
        if (use_shared_col) {
          iter_shared_samples.resize(static_cast<size_t>(num_class));
          for (int c = 0; c < num_class; ++c) {
            shared_col_sampler->ResetByTree();
            iter_shared_samples[static_cast<size_t>(c)] = shared_col_sampler->used_feature_indices();
          }
        }

        pool.Run(static_cast<int>(active_members.size()), [&](int idx) {
          const int m = active_members[static_cast<size_t>(idx)];
          auto& st = members[static_cast<size_t>(m)];
          if (use_shared_col) {
            st.gbdt_ptr->SetNextIterSharedFeatureSamples(iter_shared_samples);
          }
          const bool finished = st.boosting->TrainOneIter(nullptr, nullptr);
          iter_finished[static_cast<size_t>(m)] = finished ? 1u : 0u;
          const bool member_needs_valid_eval =
              need_valid_metrics || use_es_mean || (use_es_per_fold && st.eff_es_rounds > 0);
          if (st.has_valid && member_needs_valid_eval) {
            std::vector<BinaryAPRow> local_ap;
            int64_t pred_len = 0;
            const double* raw_preds = st.gbdt_ptr->GetValidRawScore(0, &pred_len);
            const int64_t expected_len =
                static_cast<int64_t>(st.valid_rows_ptr->size()) * static_cast<int64_t>(num_class);
            CHECK_EQ(pred_len, expected_len);
            iter_scores[static_cast<size_t>(m)] = valid_metric(st, raw_preds, &local_ap);
          }
        });

        // Deterministic sequential reduction across m = 0..num_members-1.
        double iter_metric_sum = 0.0;
        int iter_metric_cnt = 0;
        size_t a_ptr = 0;
        for (int m = 0; m < num_members; ++m) {
          auto& st = members[static_cast<size_t>(m)];
          const bool was_active = (a_ptr < active_members.size() && active_members[a_ptr] == m);
          if (!was_active) {
            if (st.has_valid && st.valid_wsum > 0.0) {
              iter_metric_sum += st.last_metric;
              ++iter_metric_cnt;
            }
            continue;
          }
          ++a_ptr;
          const bool finished = (iter_finished[static_cast<size_t>(m)] != 0u);
          if (!finished) {
            total_trees += num_class;
          }
          const bool member_needs_valid_eval =
              need_valid_metrics || use_es_mean || (use_es_per_fold && st.eff_es_rounds > 0);
          if (st.has_valid && member_needs_valid_eval) {
            const double score = iter_scores[static_cast<size_t>(m)];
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
                  int64_t pred_len = 0;
                  const double* raw_preds = st.gbdt_ptr->GetValidRawScore(0, &pred_len);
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

      // Finalize followers first, then donors (donors stay alive until followers are released).
      for (int m = 0; m < num_members; ++m) {
        if (!members[static_cast<size_t>(m)].finalized && is_donor[static_cast<size_t>(m)] == 0u) {
          finalize_member(m, /*release_state=*/true);
        }
      }
      for (int m = 0; m < num_members; ++m) {
        if (!members[static_cast<size_t>(m)].finalized) {
          finalize_member(m, /*release_state=*/true);
        }
      }
      train_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_train_start).count();
    }
#endif  // USE_METAL
    if (!ran_concurrent_lockstep_metal) {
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
      if (has_deadline && DeadlineNow() >= train_deadline) {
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
        if (has_deadline && DeadlineNow() >= train_deadline) {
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
          const double score = valid_metric(st, raw_preds, &ap_scratch);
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
        if (finished && !use_metal) {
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
  }

  // Trim valid_metrics to completed_iters rows if stopped early.
  if (!result.valid_metrics.empty() && completed_iters < max_overall_iters) {
    result.valid_metrics.resize(static_cast<size_t>(completed_iters) * static_cast<size_t>(num_members));
  }

  result.global_best_iteration = use_es_mean ? global_best_iter : 0;
  result.stats.num_members = num_members;
  result.stats.slots_allocated = reported_slots;
  result.stats.num_waves_initial = reported_waves;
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
