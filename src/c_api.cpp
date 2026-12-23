/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>

#include <Falcata/boosting.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/metric.h>
#include <Falcata/network.h>
#include <Falcata/objective_function.h>
#include <Falcata/tree.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/file_io.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>
#include <Falcata/utils/threading.h>

#include <algorithm>
#include <cctype>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Falcata/utils/row_mult.hpp>
#include <Falcata/utils/tomek_links.hpp>
#ifdef USE_CUDA
#include <Falcata/cuda/cuda_row_mult.hpp>
#endif  // USE_CUDA

#include "boosting/composite_boosting.hpp"
#include "boosting/ensemble_aggregate.hpp"
#include "boosting/ensemble_override_policy.hpp"
#include "boosting/ensemble_imbalance.hpp"
#include "boosting/ensemble_selector.hpp"
#include "boosting/ensemble_train_cpu.hpp"
#include "boosting/ensemble_train_cv.hpp"
#include "boosting/gbdt.h"
#include "c_api_booster_internal.hpp"
#include "c_api_internal.hpp"
#include "compressor/add.hpp"
#include "compressor/auto_compressor.hpp"
#include "compressor/born_again.hpp"
#include "compressor/compilers.hpp"
#include "compressor/inspect.hpp"
#include "compressor/lossless_encoding.hpp"
#include "compressor/quickscorer.hpp"
#include "io/cv_folds.hpp"
#include "io/neural_tabular.hpp"
#include "io/rff_kernel.hpp"
#ifdef USE_CUDA
#include "treelearner/cuda/cuda_ensemble_trainer.hpp"
#endif  // USE_CUDA

namespace Falcata {

Booster::Booster(const char* filename) {
  boosting_.reset(Boosting::CreateBoosting("gbdt", filename, std::string("cpu"), 0));
}

Booster::Booster(std::unique_ptr<Boosting> boosting)
    : boosting_(std::move(boosting)) {}

std::unique_ptr<Booster> Booster::Clone(int start_iteration, int num_iteration) const {
  SHARED_LOCK(mutex_)
  return std::unique_ptr<Booster>(
      new Booster(boosting_->Clone(start_iteration, num_iteration)));
}

Booster::Booster(const Dataset* train_data,
        const char* parameters) {
  auto param = Config::Str2Map(parameters);
  config_.Set(param);
  OMP_SET_NUM_THREADS(config_.num_threads);
  // create boosting
  if (config_.input_model.size() > 0) {
    Log::Warning("Continued train from model is not supported for c_api,\n"
                 "please use continued train with input score");
  }

  boosting_.reset(Boosting::CreateBoosting(config_.boosting, nullptr, config_.device_type, config_.num_gpu));

  train_data_ = train_data;
  train_data_num_total_features_ = train_data_->num_total_features();
  train_data_field_version_ = train_data_->field_version();
  CreateObjectiveAndMetrics();
  // initialize the boosting
  // tree_learner=feature doubles as the CUDA multi-GPU feature-parallel
  // strategy selector (full rows per GPU, feature stripes) -- in-process,
  // no distributed workers involved.
  const bool cuda_feature_parallel =
      config_.device_type == std::string("cuda") && config_.num_gpu > 1 &&
      config_.tree_learner == std::string("feature");
  if (config_.tree_learner == std::string("feature") && !cuda_feature_parallel) {
    Log::Fatal("Do not support feature parallel in c api");
  }
  if (Network::num_machines() == 1 && !cuda_feature_parallel &&
      config_.tree_learner != std::string("serial")) {
    Log::Warning("Only find one worker, will switch to serial tree learner");
    config_.tree_learner = "serial";
  }
  boosting_->Init(&config_, train_data_, objective_fun_.get(),
                  Common::ConstPtrInVectorWrapper<Metric>(train_metric_));
}

void Booster::MergeFrom(const Booster* other) {
  UNIQUE_LOCK(mutex_)
  InvalidateDevicePredictor();
  boosting_->MergeFrom(other->boosting_.get());
}

void Booster::CreateObjectiveAndMetrics() {
  // create objective function
  objective_fun_.reset(ObjectiveFunction::CreateObjectiveFunction(config_.objective,
                                                                  config_));
  if (objective_fun_ == nullptr) {
    Log::Info("Using self-defined objective function");
  }
  // initialize the objective function
  if (objective_fun_ != nullptr) {
    objective_fun_->Init(train_data_->metadata(), train_data_->num_data());
  }

  // create training metric
  train_metric_ = CreateMetrics(train_data_);
}

// the metrics of config_.metric on data. Metric::CreateMetric picks the CUDA or the host metrics by
// ObjectiveFunction::BoostsOnDevice(config_), the predicate the objective factory uses: build the metrics from the
// config the objective was built from.
std::vector<std::unique_ptr<Metric>> Booster::CreateMetrics(const Dataset* data) const {
  std::vector<std::unique_ptr<Metric>> metrics;
  for (auto metric_type : config_.metric) {
    auto metric = std::unique_ptr<Metric>(Metric::CreateMetric(metric_type, config_));
    if (metric == nullptr) {
      continue;
    }
    metric->Init(data->metadata(), data->num_data());
    metrics.push_back(std::move(metric));
  }
  metrics.shrink_to_fit();
  return metrics;
}

void Booster::ResetTrainingData(const Dataset* train_data) {
  if (train_data != train_data_) {
    UNIQUE_LOCK(mutex_)
    InvalidateDevicePredictor();
    RequireTrainData("reset its training data");
    // a subset of the extended training Dataset has the same bin mappers as that Dataset, so GBDT would accept
    // it, take its feature count, and only then fail in the stale tree learner
    CheckTrainDataUnchanged();
    // build the new objective and metrics first and commit them only after GBDT accepted the data: GBDT
    // rejects data with other bin mappers (Fatal), and it must then keep pointing at objects that still
    // exist (replacing objective_fun_ up front freed the objective GBDT kept: use-after-free on the next
    // iteration)
    std::unique_ptr<ObjectiveFunction> objective(
        ObjectiveFunction::CreateObjectiveFunction(config_.objective, config_));
    if (objective == nullptr) {
      Log::Info("Using self-defined objective function");
    } else {
      objective->Init(train_data->metadata(), train_data->num_data());
    }
    auto train_metric = CreateMetrics(train_data);
    try {
      boosting_->ResetTrainingData(train_data, objective.get(), Common::ConstPtrInVectorWrapper<Metric>(train_metric));
    } catch (...) {
      // GBDT may fail after it took the new objective and metrics (a later step of the reset). It then points
      // at either the old or the new objects, so keep both alive for the Booster's lifetime.
      rejected_reset_objectives_.push_back(std::move(objective));
      rejected_reset_metrics_.push_back(std::move(train_metric));
      throw;
    }
    train_data_ = train_data;
    train_data_num_total_features_ = train_data_->num_total_features();
    objective_fun_ = std::move(objective);
    train_metric_ = std::move(train_metric);
    train_data_field_version_ = train_data_->field_version();
  }
}

void Booster::CheckDatasetResetConfig(
    const Config& old_config,
    const std::unordered_map<std::string, std::string>& new_param) {
  Config new_config;
  new_config.Set(new_param);
  if (new_param.count("data_random_seed") &&
      new_config.data_random_seed != old_config.data_random_seed) {
    Log::Fatal("Cannot change data_random_seed after constructed Dataset handle.");
  }
  if ((new_param.count("device_type") || new_param.count("device")) &&
      new_config.device_type != old_config.device_type &&
      (new_config.device_type == std::string("cuda") ||
       old_config.device_type == std::string("cuda"))) {
    // CUDA needs device-specific metadata baked in at construction; switching
    // a Dataset to/from cuda after the fact leaves cuda_metadata_ unset and
    // SIGSEGVs. cpu is the only other device type, so guarding the cuda case
    // covers every switch.
    Log::Fatal("Cannot change device_type to/from cuda after constructed Dataset handle.");
  }
  if (new_param.count("max_bin") &&
      new_config.max_bin != old_config.max_bin) {
    Log::Fatal("Cannot change max_bin after constructed Dataset handle.");
  }
  if (new_param.count("max_cat_bins") &&
      new_config.max_cat_bins != old_config.max_cat_bins) {
    Log::Fatal("Cannot change max_cat_bins after constructed Dataset handle.");
  }
  if (new_param.count("max_bin_by_feature") &&
      new_config.max_bin_by_feature != old_config.max_bin_by_feature) {
    Log::Fatal(
        "Cannot change max_bin_by_feature after constructed Dataset handle.");
  }
  if (new_param.count("bin_construct_sample_cnt") &&
      new_config.bin_construct_sample_cnt !=
          old_config.bin_construct_sample_cnt) {
    Log::Fatal(
        "Cannot change bin_construct_sample_cnt after constructed Dataset "
        "handle.");
  }
  if (new_param.count("min_data_in_bin") &&
      new_config.min_data_in_bin != old_config.min_data_in_bin) {
    Log::Fatal(
        "Cannot change min_data_in_bin after constructed Dataset handle.");
  }
  if (new_param.count("tail_bin_fraction") &&
      new_config.tail_bin_fraction != old_config.tail_bin_fraction) {
    Log::Fatal(
        "Cannot change tail_bin_fraction after constructed Dataset handle.");
  }
  if (new_param.count("use_missing") &&
      new_config.use_missing != old_config.use_missing) {
    Log::Fatal("Cannot change use_missing after constructed Dataset handle.");
  }
  if (new_param.count("zero_as_missing") &&
      new_config.zero_as_missing != old_config.zero_as_missing) {
    Log::Fatal(
        "Cannot change zero_as_missing after constructed Dataset handle.");
  }
  if (new_param.count("categorical_feature") &&
      new_config.categorical_feature != old_config.categorical_feature) {
    Log::Fatal(
        "Cannot change categorical_feature after constructed Dataset "
        "handle.");
  }
  if (new_param.count("feature_pre_filter") &&
      new_config.feature_pre_filter != old_config.feature_pre_filter) {
    Log::Fatal(
        "Cannot change feature_pre_filter after constructed Dataset handle.");
  }
  if (new_param.count("is_enable_sparse") &&
      new_config.is_enable_sparse != old_config.is_enable_sparse) {
    Log::Fatal(
        "Cannot change is_enable_sparse after constructed Dataset handle.");
  }
  if (new_param.count("pre_partition") &&
      new_config.pre_partition != old_config.pre_partition) {
    Log::Fatal(
        "Cannot change pre_partition after constructed Dataset handle.");
  }
  if (new_param.count("enable_bundle") &&
      new_config.enable_bundle != old_config.enable_bundle) {
    Log::Fatal(
        "Cannot change enable_bundle after constructed Dataset handle.");
  }
  if (new_param.count("header") && new_config.header != old_config.header) {
    Log::Fatal("Cannot change header after constructed Dataset handle.");
  }
  if (new_param.count("two_round") &&
      new_config.two_round != old_config.two_round) {
    Log::Fatal("Cannot change two_round after constructed Dataset handle.");
  }
  if (new_param.count("label_column") &&
      new_config.label_column != old_config.label_column) {
    Log::Fatal(
        "Cannot change label_column after constructed Dataset handle.");
  }
  if (new_param.count("weight_column") &&
      new_config.weight_column != old_config.weight_column) {
    Log::Fatal(
        "Cannot change weight_column after constructed Dataset handle.");
  }
  if (new_param.count("group_column") &&
      new_config.group_column != old_config.group_column) {
    Log::Fatal(
        "Cannot change group_column after constructed Dataset handle.");
  }
  if (new_param.count("ignore_column") &&
      new_config.ignore_column != old_config.ignore_column) {
    Log::Fatal(
        "Cannot change ignore_column after constructed Dataset handle.");
  }
  if (new_param.count("forcedbins_filename") &&
      new_config.forcedbins_filename != old_config.forcedbins_filename) {
    Log::Fatal("Cannot change forced bins after constructed Dataset handle.");
  }
  if (new_param.count("min_data_in_leaf") &&
      new_config.min_data_in_leaf < old_config.min_data_in_leaf &&
      old_config.feature_pre_filter) {
    Log::Fatal(
        "Reducing `min_data_in_leaf` with `feature_pre_filter=true` may "
        "cause unexpected behaviour "
        "for features that were pre-filtered by the larger "
        "`min_data_in_leaf`.\n"
        "You need to set `feature_pre_filter=false` to dynamically change "
        "the `min_data_in_leaf`.");
  }
  if (new_param.count("linear_tree") && new_config.linear_tree != old_config.linear_tree) {
    Log::Fatal("Cannot change linear_tree after constructed Dataset handle.");
  }
  if (new_param.count("split_axis") &&
      new_config.split_axis == std::string("sparse_oblique") &&
      old_config.split_axis != std::string("sparse_oblique") &&
      !old_config.linear_tree) {
    Log::Fatal("Cannot enable split_axis=sparse_oblique after constructed Dataset handle.");
  }
  if (new_param.count("precise_float_parser") &&
      new_config.precise_float_parser != old_config.precise_float_parser) {
    Log::Fatal("Cannot change precise_float_parser after constructed Dataset handle.");
  }
}

void Booster::ResetConfig(const char* parameters) {
  UNIQUE_LOCK(mutex_)
  InvalidateDevicePredictor();
  CheckTrainDataUnchanged();
  auto param = Config::Str2Map(parameters);
  // Config::Set reads an unset device_type as "auto" (cuda when a GPU is usable), and a reset's map holds only the
  // reset keys: carry the booster's device, or a reset of a device_type=cpu booster would build CUDA objects (an
  // objective-named reset then builds a CUDA objective for a CPU booster and its cpu Dataset). The other keys
  // Config::Set resolves from absence (max_delta_step, num_leaves under max_depth, quant_mode under deterministic)
  // resolve the same way again from the values config_ already holds.
  // Only for a booster with training data: its config_ was Set from its parameters at construction (a
  // model-loaded booster's config_ never was, and keeps the previous behaviour).
  if (param.count("device_type") == 0 && train_data_ != nullptr) {
    param["device_type"] = config_.device_type;
  }
  // Likewise the resolved quant_mode: deterministic=true maps an unset quant_mode to fixedpoint, so a reset map
  // without the key flipped a quant_mode=none booster to quantized training and its CUDA learner, which has no
  // gradient discretizer, crashed in BeforeTrain (Booster.update with a custom objective resets objective=none).
  if (param.count("quant_mode") == 0 && param.count("use_quantized_grad") == 0 && train_data_ != nullptr) {
    param["quant_mode"] = config_.quant_mode;
  }
  // Carry linear_tree so resetting linear_split_gain=true on an existing linear_tree=true booster validates cleanly.
  if (param.count("linear_tree") == 0 && train_data_ != nullptr && config_.linear_tree) {
    param["linear_tree"] = "true";
  }
  Config new_config;
  new_config.Set(param);
  if (train_data_ == nullptr && !new_config.forcedsplits_filename.empty()) {
    Log::Fatal("forcedsplits_filename can only be changed for a booster with training data");
  }
  if (param.count("num_class") && new_config.num_class != config_.num_class) {
    Log::Fatal("Cannot change num_class during training");
  }
  if (param.count("boosting") && new_config.boosting != config_.boosting) {
    Log::Fatal("Cannot change boosting during training");
  }
  if (param.count("metric") && new_config.metric != config_.metric) {
    Log::Fatal("Cannot change metric during training");
  }
  // GBDT::Init builds the sample strategy object (bagging or GOSS) once and a reset only reconfigures it, while the
  // objective and metric factories read config_.data_sample_strategy: a changed strategy would leave the two
  // disagreeing. boosting=goss is the legacy spelling of data_sample_strategy=goss.
  std::string boosting_value = param.count("boosting") > 0 ? param.at("boosting") : std::string();
  std::transform(boosting_value.begin(), boosting_value.end(), boosting_value.begin(),
                 [](unsigned char c) { return std::tolower(c); });  // as GetBoostingType reads it
  const bool names_sample_strategy = param.count("data_sample_strategy") > 0 || boosting_value == std::string("goss");
  if (names_sample_strategy && new_config.data_sample_strategy != config_.data_sample_strategy) {
    Log::Fatal("Cannot change data_sample_strategy during training");
  }
  CheckDatasetResetConfig(config_, param);
  if (train_data_ != nullptr) {
    // The tree learners pick the quantized or float histogram storage, the
    // gradient discretizer and their split-search functions once, at Init:
    // ResetConfig rebuilds none of them, so a reset may not switch
    // quantization on, off, or between modes. Compare the config this reset
    // would produce (quant flags can also follow from e.g. deterministic).
    Config reset_config(config_);
    reset_config.Set(param);
    if (reset_config.use_quantized_grad != config_.use_quantized_grad ||
        (config_.use_quantized_grad && reset_config.ResolvedQuantMode() != config_.ResolvedQuantMode())) {
      Log::Fatal("Cannot change quantized training (use_quantized_grad/quant_mode: %s/%s -> %s/%s) "
                 "by resetting parameters; construct a new Booster instead",
                 config_.use_quantized_grad ? "true" : "false", config_.quant_mode.c_str(),
                 reset_config.use_quantized_grad ? "true" : "false", reset_config.quant_mode.c_str());
    }
    if (boosting_->GetCurrentIteration() > 0 &&
        reset_config.pgbm_leaf_variance != config_.pgbm_leaf_variance) {
      Log::Fatal("Cannot change pgbm_leaf_variance after training has started; construct a new Booster instead.");
    }
    if (reset_config.num_class != config_.num_class) {
      Log::Fatal("Cannot change num_class (%d -> %d) via ResetConfig; construct a new Booster instead.",
                 config_.num_class, reset_config.num_class);
    }
    if (boosting_->GetCurrentIteration() > 0 &&
        ((config_.objective == std::string("distributional")) !=
             (reset_config.objective == std::string("distributional")) ||
         (config_.objective == std::string("distributional") &&
          reset_config.dist_family != config_.dist_family))) {
      Log::Fatal("Cannot change distributional objective/family (%s:%s -> %s:%s) after training has started; "
                 "construct a new Booster instead.",
                 config_.objective.c_str(), config_.dist_family.c_str(),
                 reset_config.objective.c_str(), reset_config.dist_family.c_str());
    }
  }

  // a failed reset keeps the previous parameters: without this, the rejected keys stayed in
  // config_ and were merged into every later reset (and GBDT::ResetConfig rolls its own
  // state back to the config it keeps)
  const Config previous_config(config_);
  std::unique_ptr<ObjectiveFunction> prev_objective;
  std::vector<std::unique_ptr<Metric>> prev_train_metric;
  std::vector<std::vector<std::unique_ptr<Metric>>> prev_valid_metrics;
  uint64_t prev_train_data_field_version = train_data_field_version_;
  std::vector<uint64_t> prev_valid_data_field_versions = valid_data_field_versions_;
  bool swapped_objective_or_metrics = false;
  bool swapped_objective = false;

  try {
    config_.Set(param);
    OMP_SET_NUM_THREADS(config_.num_threads);

    // The objective and the metrics are built from one config: a CUDA metric converts the score only through a
    // CUDA objective, so a new objective needs new metrics (train and every valid set) when it moves between the
    // device and the host (binary <-> cross_entropy, update(fobj=...) resetting the objective to "none").
    // Both copy their parameters when they are built, so a reset of one of those rebuilds them too (otherwise the
    // reset was silently ignored): an objective parameter rebuilds the objective and the metrics, a metric parameter
    // only the metrics, so the objective keeps its state (ranking position biases, rank_xendcg generators). These
    // are the Objective and Metric parameters of docs/Parameters.rst; num_class and metric cannot change in a reset.
    static const char* const kObjectiveParameters[] = {
        "objective_seed", "is_unbalance", "scale_pos_weight", "sigmoid", "focal_gamma", "focal_alpha",
        "asl_gamma_neg", "binary_pos_margin",
        "fairness_constraint", "fairness_multiplier_lr", "multiplier_learning_rate",
        "fairness_threshold", "fairness_decision_threshold",
        "fairness_slack", "fairness_tolerance",
        "fairness_multiplier_max", "fairness_dual_mode",
        "boost_from_average", "reg_sqrt", "alpha", "quantile_alpha", "quantile_non_crossing",
        "fair_c", "poisson_max_delta_step", "tweedie_variance_power",
        "lambdarank_truncation_level", "lambdarank_norm", "label_gain", "lambdarank_position_bias_regularization",
        "query_softmax_beta", "yetirank_permutations", "yetirank_decay",
        "aft_loss_distribution", "aft_loss_distribution_scale",
        "dist_family", "distribution", "dist_type",
        "dist_scoring_rule", "scoring_rule",
        "dist_natural_gradient", "natural_gradient",
        "era_corr_eps", "era_sharpe_eps", "era_sharpe_min_weight"};
    static const char* const kMetricParameters[] = {
        "eval_at", "multi_error_top_k", "auc_mu_weights",
        "fairness_threshold", "fairness_decision_threshold",
        "dist_family", "distribution", "dist_type"};
    // a model-loaded booster has no objective or metrics to rebuild: its parameter resets only update config_
    const bool rebuild_objective =
        param.count("objective") > 0 || (train_data_ != nullptr && ResetsAnyOf(param, kObjectiveParameters));
    const bool rebuild_metrics =
        rebuild_objective || (train_data_ != nullptr && ResetsAnyOf(param, kMetricParameters));
    if (train_data_ != nullptr) {
      // refuse before the new objective replaces the old one
      const GBDT* gbdt = dynamic_cast<const GBDT*>(boosting_.get());
      if (gbdt != nullptr) {
        gbdt->CheckTreesPerGradientForTraining(config_);
      }
    }
    if (rebuild_metrics) {
      // recreating the objective requires training data to initialize
      // against; a model-loaded booster has none
      if (train_data_ == nullptr) {
        Log::Fatal("Cannot change objective for a Booster with no training data.");
      }
      // build and initialize everything first (objective and metric Init can Fatal), so a Fatal here leaves the
      // booster and GBDT on the previous objective and metrics
      std::unique_ptr<ObjectiveFunction> objective;
      if (rebuild_objective) {
        objective.reset(ObjectiveFunction::CreateObjectiveFunction(config_.objective, config_));
        if (objective == nullptr) {
          Log::Info("Using self-defined objective function");
        } else {
          objective->Init(train_data_->metadata(), train_data_->num_data());
          if (objective_fun_ != nullptr) {
            objective->TransferStateFrom(objective_fun_.get());
          }
        }
      }
      auto train_metric = CreateMetrics(train_data_);
      std::vector<std::vector<std::unique_ptr<Metric>>> valid_metrics;
      for (const Dataset* valid_data : valid_data_) {
        valid_metrics.push_back(CreateMetrics(valid_data));
      }
      // then commit: retain previous owners until boosting_->ResetConfig(&config_) also succeeds so
      // any later exception rolls back both GBDT and Booster atomically
      boosting_->ResetTrainingData(train_data_, rebuild_objective ? objective.get() : objective_fun_.get(),
                                   Common::ConstPtrInVectorWrapper<Metric>(train_metric));
      for (size_t i = 0; i < valid_metrics.size(); ++i) {
        boosting_->ResetValidMetrics(static_cast<int>(i), Common::ConstPtrInVectorWrapper<Metric>(valid_metrics[i]));
      }
      if (rebuild_objective) {
        prev_objective = std::move(objective_fun_);
        objective_fun_ = std::move(objective);
        swapped_objective = true;
      }
      prev_train_metric = std::move(train_metric_);
      train_metric_ = std::move(train_metric);
      prev_valid_metrics = std::move(valid_metrics_);
      valid_metrics_ = std::move(valid_metrics);
      swapped_objective_or_metrics = true;
      if (rebuild_objective) {
        // a metric-only rebuild keeps the objective, which may still hold the old metadata
        train_data_field_version_ = train_data_->field_version();
      }
      for (size_t i = 0; i < valid_data_.size(); ++i) {
        valid_data_field_versions_[i] = valid_data_[i]->field_version();
      }
    }

    boosting_->ResetConfig(&config_);
    if (param.count("pgbm_tree_correlation") > 0 || param.count("tree_correlation") > 0) {
      boosting_->SetPGBMTreeCorrelation(config_.pgbm_tree_correlation);
    }
  } catch (...) {
    config_ = previous_config;
    OMP_SET_NUM_THREADS(config_.num_threads);
    if (swapped_objective_or_metrics && train_data_ != nullptr) {
      // Restore previous objective and metrics back onto boosting_ before releasing the failed ones.
      ObjectiveFunction* restore_obj = swapped_objective ? prev_objective.get() : objective_fun_.get();
      try {
        boosting_->ResetTrainingData(train_data_, restore_obj,
                                     Common::ConstPtrInVectorWrapper<Metric>(prev_train_metric));
        for (size_t i = 0; i < prev_valid_metrics.size(); ++i) {
          boosting_->ResetValidMetrics(static_cast<int>(i),
                                       Common::ConstPtrInVectorWrapper<Metric>(prev_valid_metrics[i]));
        }
        if (swapped_objective) {
          objective_fun_ = std::move(prev_objective);
        }
        train_metric_ = std::move(prev_train_metric);
        valid_metrics_ = std::move(prev_valid_metrics);
        train_data_field_version_ = prev_train_data_field_version;
        valid_data_field_versions_ = std::move(prev_valid_data_field_versions);
      } catch (...) {
        // Best-effort rollback; rethrow the original failure.
      }
    }
    throw;
  }
}

void Booster::AddValidData(const Dataset* valid_data) {
  UNIQUE_LOCK(mutex_)
  RequireTrainData("add validation data");
  CheckTrainDataUnchanged();
  // register the validation set only after GBDT accepted it: a rejected one (other bin mappers, ...) used to stay
  // in valid_data_, so a later objective reset built metrics on it after the caller had freed the Dataset
  // (heap-use-after-free) and GBDT and the Booster disagreed on the number of validation sets
  auto metrics = CreateMetrics(valid_data);
  boosting_->AddValidDataset(valid_data, Common::ConstPtrInVectorWrapper<Metric>(metrics));
  valid_data_.push_back(valid_data);
  valid_data_field_versions_.push_back(valid_data->field_version());
  valid_metrics_.push_back(std::move(metrics));
}

std::vector<double> Booster::GetEvalAt(int data_idx) {
  UNIQUE_LOCK(mutex_)
  RebuildObjectiveIfTrainFieldsChanged();
  return boosting_->GetEvalAt(data_idx);
}

bool Booster::TrainOneIter() {
  UNIQUE_LOCK(mutex_)
  InvalidateDevicePredictor();
  RequireTrainData("train");
  CheckTrainDataUnchanged();
  RebuildObjectiveIfTrainFieldsChanged();
  return boosting_->TrainOneIter(nullptr, nullptr);
}

void Booster::TrainManyIters(int num_iters,
                    bool stop_on_empty_tree,
                    int* out_completed_iters,
                    int* out_produced_empty_tree) {
  int completed = 0;
  bool produced_empty = false;
  struct OutputGuard {
    int* completed_out;
    int* produced_empty_out;
    const int& completed_ref;
    const bool& produced_empty_ref;
    ~OutputGuard() {
      if (completed_out != nullptr) {
        *completed_out = completed_ref;
      }
      if (produced_empty_out != nullptr) {
        *produced_empty_out = produced_empty_ref ? 1 : 0;
      }
    }
  } output_guard{out_completed_iters, out_produced_empty_tree, completed, produced_empty};

  CHECK_GE(num_iters, 0);
  if (num_iters > 0) {
    UNIQUE_LOCK(mutex_)
    InvalidateDevicePredictor();
    RequireTrainData("train");
    CheckTrainDataUnchanged();
    RebuildObjectiveIfTrainFieldsChanged();
    for (int i = 0; i < num_iters; ++i) {
      produced_empty = boosting_->TrainOneIter(nullptr, nullptr);
      ++completed;
      if (stop_on_empty_tree && produced_empty) {
        break;
      }
    }
  }
}

namespace {

struct TrainManyEvalOutputGuard {
  int* completed_out;
  int* num_evals_out;
  int* stop_reason_out;
  int* winning_slot_out;
  const int& completed_ref;
  const int& num_evals_ref;
  const int& stop_reason_ref;
  const int& winning_slot_ref;
  ~TrainManyEvalOutputGuard() {
    if (completed_out != nullptr) {
      *completed_out = completed_ref;
    }
    if (num_evals_out != nullptr) {
      *num_evals_out = num_evals_ref;
    }
    if (stop_reason_out != nullptr) {
      *stop_reason_out = stop_reason_ref;
    }
    if (winning_slot_out != nullptr) {
      *winning_slot_out = winning_slot_ref;
    }
  }
};

double PairwiseSumDouble(const double* data, int n) {
  if (n < 8) {
    double res = 0.0;
    for (int i = 0; i < n; ++i) {
      res += data[i];
    }
    return res;
  }
  if (n <= 128) {
    // Match NumPy's 8-lane unrolled pairwise summation order for bit-exact mean/std parity.
    double r[8] = {
        data[0], data[1], data[2], data[3],
        data[4], data[5], data[6], data[7]};
    int i = 8;
    for (; i + 8 <= n; i += 8) {
      for (int k = 0; k < 8; ++k) {
        r[k] += data[i + k];
      }
    }
    double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) {
      res += data[i];
    }
    return res;
  }
  const int half = n / 2;
  return PairwiseSumDouble(data, half) + PairwiseSumDouble(data + half, n - half);
}

bool UpdateEarlyStoppingStep(
    int global_iter,
    bool is_final_iter,
    int num_slots,
    int stopping_rounds,
    const double* cur_scores,
    const double* cur_stds,
    const int8_t* early_stop_active,
    const int8_t* higher_better,
    const double* min_delta,
    int* es_has_best,
    double* es_best_score,
    int* es_best_iter,
    int* es_evals_since_best,
    double* es_best_score_rows,
    double* es_best_std_rows,
    int* stop_reason,
    int* winning_slot) {
  const bool first_time = (*es_has_best == 0);
  bool triggered_stop = false;
  for (int slot = 0; slot < num_slots; ++slot) {
    const double metric_value = cur_scores[slot];
    bool improved = first_time;
    if (!improved) {
      if (higher_better[slot] != 0) {
        improved = metric_value > es_best_score[slot] + min_delta[slot];
      } else {
        improved = metric_value < es_best_score[slot] - min_delta[slot];
      }
    }
    if (improved) {
      es_best_score[slot] = metric_value;
      es_best_iter[slot] = global_iter;
      if (es_best_score_rows != nullptr) {
        std::memcpy(
            es_best_score_rows + static_cast<size_t>(slot) * static_cast<size_t>(num_slots),
            cur_scores,
            static_cast<size_t>(num_slots) * sizeof(double));
      }
      if (es_best_std_rows != nullptr && cur_stds != nullptr) {
        std::memcpy(
            es_best_std_rows + static_cast<size_t>(slot) * static_cast<size_t>(num_slots),
            cur_stds,
            static_cast<size_t>(num_slots) * sizeof(double));
      }
      es_evals_since_best[slot] = 0;
    } else {
      ++es_evals_since_best[slot];
    }

    if (early_stop_active[slot] == 0) {
      continue;
    }
    if (es_evals_since_best[slot] >= stopping_rounds) {
      *stop_reason = 1;
      *winning_slot = slot;
      triggered_stop = true;
      break;
    }
    if (is_final_iter) {
      *stop_reason = 2;
      *winning_slot = slot;
      triggered_stop = true;
      break;
    }
  }
  if (first_time) {
    *es_has_best = triggered_stop ? 2 : 1;
  }
  return triggered_stop;
}

}  // namespace

void Booster::TrainManyItersWithEval(
    int num_iters,
    int init_iteration,
    int start_step,
    int total_iters,
    int eval_freq,
    int num_eval_datasets,
    const int* eval_data_indices,
    int stopping_rounds,
    int min_iterations,
    const int8_t* early_stop_active,
    const int8_t* higher_better,
    const double* min_delta,
    int* es_has_best,
    double* es_best_score,
    int* es_best_iter,
    int* es_evals_since_best,
    double* es_best_score_rows,
    int* out_completed_iters,
    int* out_num_evals,
    int* out_stop_reason,
    int* out_winning_slot,
    double* out_eval_results,
    double* out_last_eval_results) {
  int completed_iters = 0;
  int num_evals = 0;
  int stop_reason = 0;
  int winning_slot = -1;
  TrainManyEvalOutputGuard output_guard{
      out_completed_iters, out_num_evals, out_stop_reason, out_winning_slot,
      completed_iters, num_evals, stop_reason, winning_slot};

  CHECK_GE(num_iters, 0);
  CHECK_GE(init_iteration, 0);
  CHECK_GE(start_step, 0);
  CHECK_GE(total_iters, 0);
  CHECK_LE(start_step, total_iters);
  CHECK_LE(num_iters, total_iters - start_step);
  CHECK_LE(total_iters, std::numeric_limits<int>::max() - init_iteration);
  CHECK_GE(eval_freq, 1);
  CHECK_GE(num_eval_datasets, 0);
  CHECK_GE(min_iterations, 0);
  if (num_eval_datasets > 0) {
    CHECK_NOTNULL(eval_data_indices);
  }

  if (num_iters > 0) {
    UNIQUE_LOCK(mutex_)
    InvalidateDevicePredictor();
    RequireTrainData("train");
    CheckTrainDataUnchanged();
    RebuildObjectiveIfTrainFieldsChanged();

    const int num_datasets = 1 + static_cast<int>(valid_data_.size());
    for (int d = 0; d < num_eval_datasets; ++d) {
      CHECK_GE(eval_data_indices[d], 0);
      CHECK_LT(eval_data_indices[d], num_datasets);
    }

    int num_metrics = 0;
    for (const auto& metric : train_metric_) {
      num_metrics += static_cast<int>(metric->GetName().size());
    }
    const int64_t num_slots_64 =
        static_cast<int64_t>(num_eval_datasets) * static_cast<int64_t>(num_metrics);
    CHECK_LE(num_slots_64, static_cast<int64_t>(std::numeric_limits<int>::max()));
    const int num_slots = static_cast<int>(num_slots_64);
    const bool use_early_stopping = (stopping_rounds > 0 && num_slots > 0);
    if (use_early_stopping) {
      CHECK_NOTNULL(early_stop_active);
      CHECK_NOTNULL(higher_better);
      CHECK_NOTNULL(min_delta);
      CHECK_NOTNULL(es_has_best);
      CHECK_NOTNULL(es_best_score);
      CHECK_NOTNULL(es_best_iter);
      CHECK_NOTNULL(es_evals_since_best);
      CHECK_NOTNULL(es_best_score_rows);
    }

    std::vector<double> cur_eval(static_cast<size_t>(num_slots));

    for (int local_iter = 0; local_iter < num_iters; ++local_iter) {
      const int step = start_step + local_iter;
      const int global_iter = init_iteration + step;

      boosting_->TrainOneIter(nullptr, nullptr);
      ++completed_iters;

      const bool is_final_iter = (step == total_iters - 1);
      const bool is_eval_iter =
          (num_slots > 0) &&
          (eval_freq == 1 || ((step + 1) % eval_freq == 0) || is_final_iter);

      if (!is_eval_iter) {
        continue;
      }

      int slot_offset = 0;
      for (int d = 0; d < num_eval_datasets; ++d) {
        auto scores = boosting_->GetEvalAt(eval_data_indices[d]);
        CHECK_EQ(static_cast<int>(scores.size()), num_metrics);
        for (int m = 0; m < num_metrics; ++m) {
          cur_eval[static_cast<size_t>(slot_offset + m)] = static_cast<double>(scores[m]);
        }
        slot_offset += num_metrics;
      }

      if (out_eval_results != nullptr) {
        double* dst = out_eval_results + static_cast<size_t>(num_evals) * static_cast<size_t>(num_slots);
        std::memcpy(dst, cur_eval.data(), static_cast<size_t>(num_slots) * sizeof(double));
      }
      if (out_last_eval_results != nullptr) {
        std::memcpy(out_last_eval_results, cur_eval.data(), static_cast<size_t>(num_slots) * sizeof(double));
      }
      ++num_evals;

      if (!use_early_stopping) {
        continue;
      }

      if (global_iter + 1 < min_iterations) {
        continue;
      }

      if (UpdateEarlyStoppingStep(
              global_iter,
              is_final_iter,
              num_slots,
              stopping_rounds,
              cur_eval.data(),
              nullptr,
              early_stop_active,
              higher_better,
              min_delta,
              es_has_best,
              es_best_score,
              es_best_iter,
              es_evals_since_best,
              es_best_score_rows,
              nullptr,
              &stop_reason,
              &winning_slot)) {
        break;
      }
    }
  }
}

void Booster::TrainCVManyItersWithEval(
    const BoosterHandle* handles,
    int num_folds,
    int num_iters,
    int init_iteration,
    int start_step,
    int total_iters,
    int eval_freq,
    int num_eval_datasets,
    const int* eval_data_indices,
    int stopping_rounds,
    int min_iterations,
    const int8_t* early_stop_active,
    const int8_t* higher_better,
    const double* min_delta,
    int* es_has_best,
    double* es_best_score,
    int* es_best_iter,
    int* es_evals_since_best,
    double* es_best_mean_rows,
    double* es_best_std_rows,
    int* out_completed_iters,
    int* out_num_evals,
    int* out_stop_reason,
    int* out_winning_slot,
    double* out_eval_means,
    double* out_eval_stds,
    double* out_last_eval_means,
    double* out_last_eval_stds) {
  int completed_iters = 0;
  int num_evals = 0;
  int stop_reason = 0;
  int winning_slot = -1;
  TrainManyEvalOutputGuard output_guard{
      out_completed_iters, out_num_evals, out_stop_reason, out_winning_slot,
      completed_iters, num_evals, stop_reason, winning_slot};

  CHECK_GT(num_folds, 0);
  CHECK_NOTNULL(handles);
  CHECK_GE(num_iters, 0);
  CHECK_GE(init_iteration, 0);
  CHECK_GE(start_step, 0);
  CHECK_GE(total_iters, 0);
  CHECK_LE(start_step, total_iters);
  CHECK_LE(num_iters, total_iters - start_step);
  CHECK_LE(total_iters, std::numeric_limits<int>::max() - init_iteration);
  CHECK_GE(eval_freq, 1);
  CHECK_GE(num_eval_datasets, 0);
  CHECK_GE(min_iterations, 0);
  if (num_eval_datasets > 0) {
    CHECK_NOTNULL(eval_data_indices);
  }

  std::vector<Booster*> boosters(static_cast<size_t>(num_folds));
  for (int f = 0; f < num_folds; ++f) {
    CHECK_NOTNULL(handles[f]);
    boosters[static_cast<size_t>(f)] = reinterpret_cast<Booster*>(handles[f]);
  }
  std::vector<Booster*> sorted_boosters(boosters);
  std::sort(sorted_boosters.begin(), sorted_boosters.end());
  if (std::adjacent_find(sorted_boosters.begin(), sorted_boosters.end()) != sorted_boosters.end()) {
    Log::Fatal("Duplicate booster handle passed to FLC_CVBoostersUpdateManyItersWithEval.");
  }

  if (num_iters == 0) {
    return;
  }

  // Acquire all fold mutexes in canonical address order to prevent deadlocks.
  std::vector<std::unique_lock<yamc::alternate::shared_mutex>> locks;
  locks.reserve(static_cast<size_t>(num_folds));
  for (Booster* b : sorted_boosters) {
    locks.emplace_back(b->mutex_);
  }

  int num_metrics = 0;
  for (int f = 0; f < num_folds; ++f) {
    Booster* b = boosters[static_cast<size_t>(f)];
    b->InvalidateDevicePredictor();
    b->RequireTrainData("train");
    b->CheckTrainDataUnchanged();
    b->RebuildObjectiveIfTrainFieldsChanged();

    const int num_datasets_f = 1 + static_cast<int>(b->valid_data_.size());
    for (int d = 0; d < num_eval_datasets; ++d) {
      CHECK_GE(eval_data_indices[d], 0);
      CHECK_LT(eval_data_indices[d], num_datasets_f);
    }

    int num_metrics_f = 0;
    for (const auto& metric : b->train_metric_) {
      num_metrics_f += static_cast<int>(metric->GetName().size());
    }
    if (f == 0) {
      num_metrics = num_metrics_f;
    } else {
      CHECK_EQ(num_metrics_f, num_metrics);
    }
  }

  const int64_t num_slots_64 =
      static_cast<int64_t>(num_eval_datasets) * static_cast<int64_t>(num_metrics);
  CHECK_LE(num_slots_64, static_cast<int64_t>(std::numeric_limits<int>::max()));
  const int num_slots = static_cast<int>(num_slots_64);
  const bool use_early_stopping = (stopping_rounds > 0 && num_slots > 0);
  if (use_early_stopping) {
    CHECK_NOTNULL(early_stop_active);
    CHECK_NOTNULL(higher_better);
    CHECK_NOTNULL(min_delta);
    CHECK_NOTNULL(es_has_best);
    CHECK_NOTNULL(es_best_score);
    CHECK_NOTNULL(es_best_iter);
    CHECK_NOTNULL(es_evals_since_best);
  }

  std::vector<double> fold_scores(static_cast<size_t>(num_slots) * static_cast<size_t>(num_folds));
  std::vector<double> sq_diffs(static_cast<size_t>(num_folds));
  std::vector<double> cur_means(static_cast<size_t>(num_slots));
  std::vector<double> cur_stds(static_cast<size_t>(num_slots));
  const double num_folds_d = static_cast<double>(num_folds);

  for (int local_iter = 0; local_iter < num_iters; ++local_iter) {
    const int step = start_step + local_iter;
    const int global_iter = init_iteration + step;

    for (int f = 0; f < num_folds; ++f) {
      boosters[static_cast<size_t>(f)]->boosting_->TrainOneIter(nullptr, nullptr);
    }
    ++completed_iters;

    const bool is_final_iter = (step == total_iters - 1);
    const bool is_eval_iter =
        (num_slots > 0) &&
        (eval_freq == 1 || ((step + 1) % eval_freq == 0) || is_final_iter);

    if (!is_eval_iter) {
      continue;
    }

    for (int f = 0; f < num_folds; ++f) {
      auto* boosting = boosters[static_cast<size_t>(f)]->boosting_.get();
      int slot_offset = 0;
      for (int d = 0; d < num_eval_datasets; ++d) {
        auto scores = boosting->GetEvalAt(eval_data_indices[d]);
        CHECK_EQ(static_cast<int>(scores.size()), num_metrics);
        for (int m = 0; m < num_metrics; ++m) {
          const size_t slot = static_cast<size_t>(slot_offset + m);
          fold_scores[slot * static_cast<size_t>(num_folds) + static_cast<size_t>(f)] =
              static_cast<double>(scores[m]);
        }
        slot_offset += num_metrics;
      }
    }

    for (int slot = 0; slot < num_slots; ++slot) {
      const double* vals = fold_scores.data() + static_cast<size_t>(slot) * static_cast<size_t>(num_folds);
      const double mean = PairwiseSumDouble(vals, num_folds) / num_folds_d;
      for (int f = 0; f < num_folds; ++f) {
        const double diff = vals[f] - mean;
        sq_diffs[static_cast<size_t>(f)] = diff * diff;
      }
      cur_means[static_cast<size_t>(slot)] = mean;
      cur_stds[static_cast<size_t>(slot)] = std::sqrt(PairwiseSumDouble(sq_diffs.data(), num_folds) / num_folds_d);
    }

    if (out_eval_means != nullptr) {
      double* dst = out_eval_means + static_cast<size_t>(num_evals) * static_cast<size_t>(num_slots);
      std::memcpy(dst, cur_means.data(), static_cast<size_t>(num_slots) * sizeof(double));
    }
    if (out_eval_stds != nullptr) {
      double* dst = out_eval_stds + static_cast<size_t>(num_evals) * static_cast<size_t>(num_slots);
      std::memcpy(dst, cur_stds.data(), static_cast<size_t>(num_slots) * sizeof(double));
    }
    if (out_last_eval_means != nullptr) {
      std::memcpy(out_last_eval_means, cur_means.data(), static_cast<size_t>(num_slots) * sizeof(double));
    }
    if (out_last_eval_stds != nullptr) {
      std::memcpy(out_last_eval_stds, cur_stds.data(), static_cast<size_t>(num_slots) * sizeof(double));
    }
    ++num_evals;

    if (!use_early_stopping) {
      continue;
    }

    if (global_iter + 1 < min_iterations) {
      continue;
    }

    if (UpdateEarlyStoppingStep(
            global_iter,
            is_final_iter,
            num_slots,
            stopping_rounds,
            cur_means.data(),
            cur_stds.data(),
            early_stop_active,
            higher_better,
            min_delta,
            es_has_best,
            es_best_score,
            es_best_iter,
            es_evals_since_best,
            es_best_mean_rows,
            es_best_std_rows,
            &stop_reason,
            &winning_slot)) {
      break;
    }
  }
}

void Booster::Refit(const int32_t* leaf_preds, int32_t nrow, int32_t ncol) {
  UNIQUE_LOCK(mutex_)
  InvalidateDevicePredictor();
  CheckTrainDataUnchanged();
  boosting_->RefitTree(leaf_preds, nrow, ncol);
}

bool Booster::TrainOneIter(const score_t* gradients, const score_t* hessians) {
  UNIQUE_LOCK(mutex_)
  InvalidateDevicePredictor();
  RequireTrainData("train");
  CheckTrainDataUnchanged();
  RebuildObjectiveIfTrainFieldsChanged();
  return boosting_->TrainOneIter(gradients, hessians);
}

// The tree learner sized itself for the training Dataset's features when it was set up; features added to that
// Dataset afterwards (FLC_DatasetAddFeaturesFrom) would be read through those stale sizes. Every operation that
// reaches the tree learner or the training Dataset's bin mappers checks this: training, parameter resets (the
// histogram pool re-reads the feature metadata: heap-use-after-free), refit and adding validation data.
void Booster::CheckTrainDataUnchanged() const {
  if (train_data_ != nullptr && train_data_->num_total_features() != train_data_num_total_features_) {
    Log::Fatal("The training Dataset gained features (%d, was %d) after this Booster was created on it; "
               "create a new Booster to train on the extended Dataset",
               train_data_->num_total_features(), train_data_num_total_features_);
  }
}

// The objective and the training metrics hold pointers into the training Dataset's metadata (labels, weights,
// query boundaries). FLC_DatasetSetField on that Dataset after the Booster was created reallocates them: a new
// group layout left lambdarank reading the freed query boundaries (heap-use-after-free), and new or cleared
// weights were silently ignored. Rebuild both from the current metadata before training on it.
void Booster::RebuildObjectiveIfTrainFieldsChanged() {
  // validation metrics hold pointers into their own Dataset's metadata the same way (NDCG read freed query
  // boundaries after a validation Dataset's group was set)
  for (size_t i = 0; i < valid_data_.size(); ++i) {
    if (valid_data_[i]->field_version() != valid_data_field_versions_[i]) {
      auto metrics = CreateMetrics(valid_data_[i]);
      boosting_->ResetValidMetrics(static_cast<int>(i), Common::ConstPtrInVectorWrapper<Metric>(metrics));
      valid_metrics_[i] = std::move(metrics);
      valid_data_field_versions_[i] = valid_data_[i]->field_version();
    }
  }
  if (train_data_ == nullptr || train_data_->field_version() == train_data_field_version_) {
    return;
  }
  if (boosting_->LeafValueDim() > 1) {
    // GBDT::ResetTrainingData refuses vector-leaf models, so their objective keeps its metadata (as before)
    return;
  }
  std::unique_ptr<ObjectiveFunction> objective(
      ObjectiveFunction::CreateObjectiveFunction(config_.objective, config_));
  if (objective != nullptr) {
    objective->Init(train_data_->metadata(), train_data_->num_data());
    if (objective_fun_ != nullptr) {
      objective->TransferStateFrom(objective_fun_.get());
    }
  }
  auto train_metric = CreateMetrics(train_data_);
  // same Dataset: GBDT only takes the new objective and metrics (after its checks, so a Fatal leaves the old ones)
  boosting_->ResetTrainingData(train_data_, objective.get(), Common::ConstPtrInVectorWrapper<Metric>(train_metric));
  objective_fun_ = std::move(objective);
  train_metric_ = std::move(train_metric);
  train_data_field_version_ = train_data_->field_version();
}

// A Booster loaded from a model (FLC_BoosterCreateFromModelfile, FLC_BoosterLoadModelFromString, ...) has no
// training data, objective or training config: the GBDT methods that use them dereferenced null pointers.
void Booster::RequireTrainData(const char* operation) const {
  if (train_data_ == nullptr) {
    Log::Fatal("Cannot %s: this Booster has no training data (it was loaded from a model, or its Datasets were freed)", operation);
  }
}

void Booster::RollbackOneIter() {
  UNIQUE_LOCK(mutex_)
  InvalidateDevicePredictor();
  boosting_->RollbackOneIter();
}

void Booster::GetPredictAt(int data_idx, double* out_result, int64_t* out_len) const {
  if (data_idx == 0) {
    RequireTrainData("get the training scores");
  }
  boosting_->GetPredictAt(data_idx, out_result, out_len);
}

int64_t Booster::GetNumPredictAt(int data_idx) const {
  if (data_idx == 0) {
    RequireTrainData("get the training scores");
  }
  return boosting_->GetNumPredictAt(data_idx);
}

void Booster::SaveModelToFile(int start_iteration, int num_iteration, int feature_importance_type, const char* filename) const {
  SHARED_LOCK(mutex_)
  boosting_->SaveModelToFile(start_iteration, num_iteration, feature_importance_type, filename);
}

void Booster::LoadModelFromString(const char* model_str) {
  InvalidateDevicePredictor();
  size_t len = std::strlen(model_str);
  const bool is_composite_text = (len >= 10 && std::memcmp(model_str, "composite\n", 10) == 0);
  if (is_composite_text) {
    std::unique_ptr<Boosting> tmp(new CompositeBoosting());
    tmp->LoadModelFromString(model_str, len);
    boosting_ = std::move(tmp);
    return;
  }
  if (boosting_ == nullptr || boosting_->IsComposite()) {
    std::unique_ptr<Boosting> tmp(new GBDT());
    tmp->LoadModelFromString(model_str, len);
    boosting_ = std::move(tmp);
    return;
  }
  boosting_->LoadModelFromString(model_str, len);
}

std::string Booster::SaveModelToString(int start_iteration, int num_iteration,
                              int feature_importance_type) const {
  SHARED_LOCK(mutex_)
  return boosting_->SaveModelToString(start_iteration,
                                      num_iteration, feature_importance_type);
}

std::string Booster::SaveModelToBinary(int start_iteration, int num_iteration,
                              int feature_importance_type, bool with_stats,
                              bool with_diagnostics, bool f32_leaves,
                              int compress_level) const {
  SHARED_LOCK(mutex_)
  return boosting_->SaveModelToBinary(start_iteration, num_iteration,
                                      feature_importance_type, with_stats,
                                      with_diagnostics, f32_leaves,
                                      compress_level);
}

std::string Booster::ExportTreeliteJson(int start_iteration, int num_iteration,
                                        bool expand_pools, bool raw_score) const {
  SHARED_LOCK(mutex_)
  return boosting_->ExportTreeliteJson(start_iteration, num_iteration, expand_pools, raw_score);
}

std::vector<char> Booster::ExportOnnx(int start_iteration, int num_iteration,
                                      const std::string& model_name,
                                      bool raw_score) const {
  SHARED_LOCK(mutex_)
  return boosting_->ExportOnnx(start_iteration, num_iteration, model_name, raw_score);
}

std::string Booster::ExportPmml(int start_iteration, int num_iteration,
                                const std::string& model_name,
                                bool raw_score) const {
  SHARED_LOCK(mutex_)
  return boosting_->ExportPmml(start_iteration, num_iteration, model_name, raw_score);
}

void Booster::LoadModelFromBinary(const char* buffer, size_t len) {
  InvalidateDevicePredictor();
  if (len >= 4 && std::memcmp(buffer, CompositeBoosting::kBinaryMagic, 4) == 0) {
    std::unique_ptr<Boosting> tmp(new CompositeBoosting());
    tmp->LoadModelFromBinary(buffer, len);
    boosting_ = std::move(tmp);
    return;
  }
  if (boosting_ == nullptr || boosting_->IsComposite()) {
    std::unique_ptr<Boosting> tmp(new GBDT());
    tmp->LoadModelFromBinary(buffer, len);
    boosting_ = std::move(tmp);
    return;
  }
  boosting_->LoadModelFromBinary(buffer, len);
}

void Booster::LoadModelFromXGBoostJson(const char* buffer, size_t len,
                              const std::vector<std::string>* feature_names) {
  InvalidateDevicePredictor();
  boosting_->LoadModelFromXGBoostJson(buffer, len, feature_names);
}

void Booster::LoadModelFromCatBoostJson(const char* buffer, size_t len,
                               const std::vector<std::string>* feature_names) {
  InvalidateDevicePredictor();
  boosting_->LoadModelFromCatBoostJson(buffer, len, feature_names);
}

std::string Booster::DumpModel(int start_iteration, int num_iteration,
                      int feature_importance_type) const {
  SHARED_LOCK(mutex_)
  return boosting_->DumpModel(start_iteration, num_iteration,
                              feature_importance_type);
}

std::string Booster::DumpSingleTree(int tree_index) const {
  SHARED_LOCK(mutex_)
  return boosting_->DumpSingleTree(tree_index);
}

void Booster::GetTreesToDataFrameSizes(int start_iteration,
                              int num_iteration,
                              int64_t* out_num_nodes,
                              int64_t* out_node_index_buf_len,
                              int64_t* out_cat_threshold_buf_len) const {
  SHARED_LOCK(mutex_)
  boosting_->GetTreesToDataFrameSizes(start_iteration, num_iteration,
                                      out_num_nodes, out_node_index_buf_len,
                                      out_cat_threshold_buf_len);
}

void Booster::TreesToDataFrame(int start_iteration,
                      int num_iteration,
                      int64_t num_nodes,
                      int64_t node_index_buf_len,
                      int64_t cat_threshold_buf_len,
                      const TreeDataFrameBuffers& bufs,
                      uint32_t* out_flags) const {
  SHARED_LOCK(mutex_)
  boosting_->TreesToDataFrame(start_iteration, num_iteration,
                              num_nodes, node_index_buf_len, cat_threshold_buf_len,
                              bufs, out_flags);
}

void Booster::GetSplitThresholds(int start_iteration,
                                 int num_iteration,
                                 int feature_idx,
                                 std::vector<double>* out) const {
  SHARED_LOCK(mutex_)
  boosting_->GetSplitThresholds(start_iteration, num_iteration, feature_idx, out);
}

std::vector<double> Booster::FeatureImportance(int num_iteration, int importance_type) const {
  SHARED_LOCK(mutex_)
  return boosting_->FeatureImportance(num_iteration, importance_type);
}

// Read under the shared lock: another thread training this Booster appends to the model vector meanwhile.
int Booster::GetCurrentIteration() const {
  SHARED_LOCK(mutex_)
  return boosting_->GetCurrentIteration();
}

double Booster::UpperBoundValue() const {
  SHARED_LOCK(mutex_)
  return boosting_->GetUpperBoundValue();
}

double Booster::LowerBoundValue() const {
  SHARED_LOCK(mutex_)
  return boosting_->GetLowerBoundValue();
}

double Booster::GetLeafValue(int tree_idx, int leaf_idx) const {
  SHARED_LOCK(mutex_)
  const auto* gbdt = dynamic_cast<const GBDTBase*>(boosting_.get());
  if (gbdt == nullptr) {
    Log::Fatal("FLC_BoosterGetLeafValue is not supported on CompositeBoosting");
  }
  return gbdt->GetLeafValue(tree_idx, leaf_idx);
}

void Booster::SetLeafValue(int tree_idx, int leaf_idx, double val) {
  UNIQUE_LOCK(mutex_)
  InvalidateDevicePredictor();
  auto* gbdt = dynamic_cast<GBDTBase*>(boosting_.get());
  if (gbdt == nullptr) {
    Log::Fatal("FLC_BoosterSetLeafValue is not supported on CompositeBoosting");
  }
  gbdt->SetLeafValue(tree_idx, leaf_idx, val);
}

void Booster::ShuffleModels(int start_iter, int end_iter) {
  UNIQUE_LOCK(mutex_)
  InvalidateDevicePredictor();
  boosting_->ShuffleModels(start_iter, end_iter);
}

int Booster::GetEvalCounts() const {
  SHARED_LOCK(mutex_)
  int ret = 0;
  for (const auto& metric : train_metric_) {
    ret += static_cast<int>(metric->GetName().size());
  }
  return ret;
}

int Booster::GetEvalNames(char** out_strs, const int len, const size_t buffer_len, size_t *out_buffer_len) const {
  SHARED_LOCK(mutex_)
  *out_buffer_len = 0;
  int idx = 0;
  for (const auto& metric : train_metric_) {
    for (const auto& name : metric->GetName()) {
      // buffer_len == 0 is a size query: nothing may be written
      if (idx < len && buffer_len > 0) {
        std::memcpy(out_strs[idx], name.c_str(), std::min(name.size() + 1, buffer_len));
        out_strs[idx][buffer_len - 1] = '\0';
      }
      *out_buffer_len = std::max(name.size() + 1, *out_buffer_len);
      ++idx;
    }
  }
  return idx;
}

int Booster::GetFeatureNames(char** out_strs, const int len, const size_t buffer_len, size_t *out_buffer_len) const {
  SHARED_LOCK(mutex_)
  *out_buffer_len = 0;
  int idx = 0;
  for (const auto& name : boosting_->FeatureNames()) {
    // buffer_len == 0 is a size query: nothing may be written
    if (idx < len && buffer_len > 0) {
      std::memcpy(out_strs[idx], name.c_str(), std::min(name.size() + 1, buffer_len));
      out_strs[idx][buffer_len - 1] = '\0';
    }
    *out_buffer_len = std::max(name.size() + 1, *out_buffer_len);
    ++idx;
  }
  return idx;
}

void CheckDatasetResetConfig(const Config& old_config,
                             const std::unordered_map<std::string, std::string>& new_param) {
  Booster::CheckDatasetResetConfig(old_config, new_param);
}

}  // namespace Falcata

// explicitly declare symbols from Falcata namespace
using Falcata::AllgatherFunction;
using Falcata::Booster;
using Falcata::CheckDatasetFinished;
using Falcata::Common::RemoveQuotationSymbol;
using Falcata::Common::Vector2Ptr;
using Falcata::Config;
using Falcata::Dataset;
using Falcata::FLC_APIHandleException;
using Falcata::Log;
using Falcata::Network;
using Falcata::ReduceScatterFunction;

// start of c_api functions

#ifdef _MSC_VER
  #pragma warning(disable : 4702)
#endif

namespace {
// One buffer per thread for the whole library: FLC_SetLastError and FLC_GetLastError are both defined here, so a
// caller in another translation unit or library (the SWIG wrapper) sets the message FLC_GetLastError returns.
constexpr size_t kLastErrorBufferSize = 512;
char* LastErrorMsg() {
  static THREAD_LOCAL char err_msg[kLastErrorBufferSize] = "Everything is fine";
  return err_msg;
}
}  // namespace

const char* FLC_GetLastError() {
  return LastErrorMsg();
}

void FLC_SetLastError(const char* msg) {
  snprintf(LastErrorMsg(), kLastErrorBufferSize, "%s", msg);
}

int FLC_DumpParamAliases(int64_t buffer_len,
                          int64_t* out_len,
                          char* out_str) {
  API_BEGIN();
  std::string aliases = Config::DumpAliases();
  *out_len = static_cast<int64_t>(aliases.size()) + 1;
  if (*out_len <= buffer_len) {
    std::memcpy(out_str, aliases.c_str(), *out_len);
  }
  API_END();
}

int FLC_RegisterLogCallback(void (*callback)(const char*)) {
  API_BEGIN();
  Log::ResetCallBack(callback);
  API_END();
}

int FLC_BoosterCreate(const DatasetHandle train_data,
                       const char* parameters,
                       BoosterHandle* out) {
  API_BEGIN();
  const Dataset* p_train_data = reinterpret_cast<const Dataset*>(train_data);
  CheckDatasetFinished(p_train_data, "train on the Dataset");
  auto ret = std::unique_ptr<Booster>(new Booster(p_train_data, parameters));
  *out = ret.release();
  API_END();
}

int FLC_BoosterCreateFromModelfile(
  const char* filename,
  int* out_num_iterations,
  BoosterHandle* out) {
  API_BEGIN();
  auto ret = std::unique_ptr<Booster>(new Booster(filename));
  *out_num_iterations = ret->GetBoosting()->GetCurrentIteration();
  *out = ret.release();
  API_END();
}

int FLC_BoosterLoadModelFromString(
  const char* model_str,
  int* out_num_iterations,
  BoosterHandle* out) {
  API_BEGIN();
  auto ret = std::unique_ptr<Booster>(new Booster(nullptr));
  ret->LoadModelFromString(model_str);
  *out_num_iterations = ret->GetBoosting()->GetCurrentIteration();
  *out = ret.release();
  API_END();
}

int FLC_BoosterClone(
  BoosterHandle handle,
  int start_iteration,
  int num_iteration,
  BoosterHandle* out) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out);
  const Booster* ref_booster = reinterpret_cast<const Booster*>(handle);
  auto ret = ref_booster->Clone(start_iteration, num_iteration);
  *out = ret.release();
  API_END();
}

int FLC_BoosterGetLoadedParam(
  BoosterHandle handle,
  int64_t buffer_len,
  int64_t* out_len,
  char* out_str) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  std::string params = ref_booster->GetBoosting()->GetLoadedParam();
  *out_len = static_cast<int64_t>(params.size()) + 1;
  if (*out_len <= buffer_len) {
    std::memcpy(out_str, params.c_str(), *out_len);
  }
  API_END();
}

int FLC_BoosterFree(BoosterHandle handle) {
  API_BEGIN();
  delete reinterpret_cast<Booster*>(handle);
  API_END();
}

int FLC_BoosterShuffleModels(BoosterHandle handle, int start_iter, int end_iter) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->ShuffleModels(start_iter, end_iter);
  API_END();
}

int FLC_BoosterMerge(BoosterHandle handle,
                      BoosterHandle other_handle) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  Booster* ref_other_booster = reinterpret_cast<Booster*>(other_handle);
  ref_booster->MergeFrom(ref_other_booster);
  API_END();
}

int FLC_BoosterAddValidData(BoosterHandle handle,
                             const DatasetHandle valid_data) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  const Dataset* p_dataset = reinterpret_cast<const Dataset*>(valid_data);
  CheckDatasetFinished(p_dataset, "validate on the Dataset");
  ref_booster->AddValidData(p_dataset);
  API_END();
}

int FLC_BoosterResetTrainingData(BoosterHandle handle,
                                  const DatasetHandle train_data) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  const Dataset* p_dataset = reinterpret_cast<const Dataset*>(train_data);
  CheckDatasetFinished(p_dataset, "train on the Dataset");
  ref_booster->ResetTrainingData(p_dataset);
  API_END();
}

int FLC_BoosterResetParameter(BoosterHandle handle, const char* parameters) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->ResetConfig(parameters);
  API_END();
}

void Booster::SetRowMult(const uint8_t* row_mult, int32_t num_data) {
  UNIQUE_LOCK(mutex_)
  boosting_->SetRowMult(row_mult, static_cast<data_size_t>(num_data));
}

int FLC_BoosterSetRowMult(BoosterHandle handle, const uint8_t* row_mult, int32_t num_data) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->SetRowMult(row_mult, num_data);
  API_END();
}

void Booster::SetFeatureViews(const std::vector<const Dataset*>& views) {
  UNIQUE_LOCK(mutex_)
  boosting_->SetFeatureViews(views);
}

int FLC_BoosterSetFeatureViews(BoosterHandle handle, const DatasetHandle* views, int num_views) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  if (num_views < 0) {
    Falcata::Log::Fatal("FLC_BoosterSetFeatureViews: num_views (%d) must be >= 0", num_views);
  }
  std::vector<const Dataset*> view_ptrs;
  if (num_views > 0) {
    CHECK_NOTNULL(views);
    view_ptrs.reserve(static_cast<size_t>(num_views));
    for (int i = 0; i < num_views; ++i) {
      CHECK_NOTNULL(views[i]);
      view_ptrs.push_back(reinterpret_cast<const Dataset*>(views[i]));
    }
  }
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->SetFeatureViews(view_ptrs);
  API_END();
}

int FLC_BoosterGetNumClasses(BoosterHandle handle, int* out_len) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  *out_len = ref_booster->GetBoosting()->NumberOfClasses();
  API_END();
}

int FLC_BoosterGetLinear(BoosterHandle handle, int* out) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  if (ref_booster->GetBoosting()->IsLinear()) {
    *out = 1;
  } else {
    *out = 0;
  }
  API_END();
}

int FLC_BoosterGetLeafValueDim(BoosterHandle handle, int* out) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  *out = ref_booster->GetBoosting()->LeafValueDim();
  API_END();
}

int FLC_BoosterRefit(BoosterHandle handle, const int32_t* leaf_preds, int32_t nrow, int32_t ncol) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->Refit(leaf_preds, nrow, ncol);
  API_END();
}

int FLC_BoosterUpdateOneIter(BoosterHandle handle, int* produced_empty_tree) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  if (ref_booster->TrainOneIter()) {
    *produced_empty_tree = 1;
  } else {
    *produced_empty_tree = 0;
  }
  API_END();
}

int FLC_BoosterUpdateManyIters(BoosterHandle handle,
                               int num_iters,
                               int stop_on_empty_tree,
                               int* out_completed_iters,
                               int* out_produced_empty_tree) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->TrainManyIters(num_iters,
                              stop_on_empty_tree != 0,
                              out_completed_iters,
                              out_produced_empty_tree);
  API_END();
}

int FLC_BoosterUpdateManyItersWithEval(
    BoosterHandle handle,
    int num_iters,
    int init_iteration,
    int start_step,
    int total_iters,
    int eval_freq,
    int num_eval_datasets,
    const int* eval_data_indices,
    int stopping_rounds,
    int min_iterations,
    const int8_t* early_stop_active,
    const int8_t* higher_better,
    const double* min_delta,
    int* es_has_best,
    double* es_best_score,
    int* es_best_iter,
    int* es_evals_since_best,
    double* es_best_score_rows,
    int* out_completed_iters,
    int* out_num_evals,
    int* out_stop_reason,
    int* out_winning_slot,
    double* out_eval_results,
    double* out_last_eval_results) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->TrainManyItersWithEval(
      num_iters,
      init_iteration,
      start_step,
      total_iters,
      eval_freq,
      num_eval_datasets,
      eval_data_indices,
      stopping_rounds,
      min_iterations,
      early_stop_active,
      higher_better,
      min_delta,
      es_has_best,
      es_best_score,
      es_best_iter,
      es_evals_since_best,
      es_best_score_rows,
      out_completed_iters,
      out_num_evals,
      out_stop_reason,
      out_winning_slot,
      out_eval_results,
      out_last_eval_results);
  API_END();
}

int FLC_CVBoostersUpdateManyItersWithEval(
    const BoosterHandle* handles,
    int num_folds,
    int num_iters,
    int init_iteration,
    int start_step,
    int total_iters,
    int eval_freq,
    int num_eval_datasets,
    const int* eval_data_indices,
    int stopping_rounds,
    int min_iterations,
    const int8_t* early_stop_active,
    const int8_t* higher_better,
    const double* min_delta,
    int* es_has_best,
    double* es_best_score,
    int* es_best_iter,
    int* es_evals_since_best,
    double* es_best_mean_rows,
    double* es_best_std_rows,
    int* out_completed_iters,
    int* out_num_evals,
    int* out_stop_reason,
    int* out_winning_slot,
    double* out_eval_means,
    double* out_eval_stds,
    double* out_last_eval_means,
    double* out_last_eval_stds) {
  API_BEGIN();
  Booster::TrainCVManyItersWithEval(
      handles,
      num_folds,
      num_iters,
      init_iteration,
      start_step,
      total_iters,
      eval_freq,
      num_eval_datasets,
      eval_data_indices,
      stopping_rounds,
      min_iterations,
      early_stop_active,
      higher_better,
      min_delta,
      es_has_best,
      es_best_score,
      es_best_iter,
      es_evals_since_best,
      es_best_mean_rows,
      es_best_std_rows,
      out_completed_iters,
      out_num_evals,
      out_stop_reason,
      out_winning_slot,
      out_eval_means,
      out_eval_stds,
      out_last_eval_means,
      out_last_eval_stds);
  API_END();
}

int FLC_BoosterUpdateOneIterCustom(BoosterHandle handle,
                                    const float* grad,
                                    const float* hess,
                                    int* produced_empty_tree) {
  API_BEGIN();
  #ifdef SCORE_T_USE_DOUBLE
  (void) handle;       // UNUSED VARIABLE
  (void) grad;         // UNUSED VARIABLE
  (void) hess;         // UNUSED VARIABLE
  (void) produced_empty_tree;  // UNUSED VARIABLE
  Log::Fatal("Don't support custom loss function when SCORE_T_USE_DOUBLE is enabled");
  #else
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  if (ref_booster->TrainOneIter(grad, hess)) {
    *produced_empty_tree = 1;
  } else {
    *produced_empty_tree = 0;
  }
  #endif
  API_END();
}

int FLC_BoosterRollbackOneIter(BoosterHandle handle) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->RollbackOneIter();
  API_END();
}

int FLC_BoosterGetCurrentIteration(BoosterHandle handle, int* out_iteration) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  *out_iteration = ref_booster->GetCurrentIteration();
  API_END();
}

int FLC_BoosterNumModelPerIteration(BoosterHandle handle, int* out_tree_per_iteration) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  *out_tree_per_iteration = ref_booster->GetBoosting()->NumModelPerIteration();
  API_END();
}

int FLC_BoosterNumberOfTotalModel(BoosterHandle handle, int* out_models) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  *out_models = ref_booster->GetBoosting()->NumberOfTotalModel();
  API_END();
}

int FLC_BoosterGetEvalCounts(BoosterHandle handle, int* out_len) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  *out_len = ref_booster->GetEvalCounts();
  API_END();
}

int FLC_BoosterGetEvalNames(BoosterHandle handle,
                             const int len,
                             int* out_len,
                             const size_t buffer_len,
                             size_t* out_buffer_len,
                             char** out_strs) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  *out_len = ref_booster->GetEvalNames(out_strs, len, buffer_len, out_buffer_len);
  API_END();
}

int FLC_BoosterGetFeatureNames(BoosterHandle handle,
                                const int len,
                                int* out_len,
                                const size_t buffer_len,
                                size_t* out_buffer_len,
                                char** out_strs) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  *out_len = ref_booster->GetFeatureNames(out_strs, len, buffer_len, out_buffer_len);
  API_END();
}

int FLC_BoosterGetNumFeature(BoosterHandle handle, int* out_len) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  *out_len = ref_booster->GetBoosting()->MaxFeatureIdx() + 1;
  API_END();
}

int FLC_BoosterGetEval(BoosterHandle handle,
                        int data_idx,
                        int* out_len,
                        double* out_results) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  auto result_buf = ref_booster->GetEvalAt(data_idx);
  *out_len = static_cast<int>(result_buf.size());
  for (size_t i = 0; i < result_buf.size(); ++i) {
    (out_results)[i] = static_cast<double>(result_buf[i]);
  }
  API_END();
}

int FLC_BoosterGetNumPredict(BoosterHandle handle,
                              int data_idx,
                              int64_t* out_len) {
  API_BEGIN();
  *out_len = reinterpret_cast<Booster*>(handle)->GetNumPredictAt(data_idx);
  API_END();
}

int FLC_BoosterGetPredict(BoosterHandle handle,
                           int data_idx,
                           int64_t* out_len,
                           double* out_result) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->GetPredictAt(data_idx, out_result, out_len);
  API_END();
}

int FLC_BoosterValidateFeatureNames(BoosterHandle handle,
                                     const char** data_names,
                                     int data_num_features) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  CHECK_NOTNULL(ref_booster);
  int32_t cat_ctr_raw = 0;
  int32_t cat_ctr_cols = 0;
  const bool has_cat_ctr = ref_booster->GetCatCTRPoolInfo(&cat_ctr_raw, &cat_ctr_cols);
  int32_t fp_in = 0;
  int32_t fp_gen = 0;
  const bool has_fp = ref_booster->GetFeaturePoolInfo(&fp_in, &fp_gen);
  int32_t oblique_raw = 0;
  int32_t oblique_proj = 0;
  const bool has_oblique = ref_booster->GetObliquePoolInfo(&oblique_raw, &oblique_proj);
  int booster_num_features = 0;
  size_t out_buffer_len = 0;
  // the nested calls record their own error message; pass the failure on
  if (FLC_BoosterGetFeatureNames(handle, 0, &booster_num_features, 0, &out_buffer_len, nullptr) != 0) {
    return -1;
  }
  const int expected_num_features =
      has_cat_ctr ? cat_ctr_raw : (has_fp ? fp_in : (has_oblique ? oblique_raw : booster_num_features));
  if (expected_num_features != data_num_features) {
    Log::Fatal("Model was trained on %d features, but got %d input features to predict.", expected_num_features, data_num_features);
  }
  std::vector<std::vector<char>> tmp_names(booster_num_features, std::vector<char>(out_buffer_len));
  std::vector<char*> booster_names = Vector2Ptr(&tmp_names);
  if (FLC_BoosterGetFeatureNames(handle, booster_num_features, &booster_num_features, out_buffer_len, &out_buffer_len,
                                 booster_names.data()) != 0) {
    return -1;
  }
  for (int i = 0; i < expected_num_features; ++i) {
    // training stored "a b" as "a_b" (Dataset::set_feature_names): the frame it was trained on must still validate
    if (Dataset::StoredFeatureName(data_names[i]) != booster_names[i]) {
      Log::Fatal("Expected '%s' at position %d but found '%s'", booster_names[i], i, data_names[i]);
    }
  }
  API_END();
}

int FLC_BoosterSaveModel(BoosterHandle handle,
                          int start_iteration,
                          int num_iteration,
                          int feature_importance_type,
                          const char* filename) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->SaveModelToFile(start_iteration, num_iteration,
                               feature_importance_type, filename);
  API_END();
}

namespace {

void CopyStringToOwnedBuffer(const std::string& str, int64_t* out_len, char** out_str) {
  std::unique_ptr<char[]> owned(new char[str.size() + 1]);
  if (!str.empty()) {
    std::memcpy(owned.get(), str.data(), str.size());
  }
  owned[str.size()] = '\0';
  *out_len = static_cast<int64_t>(str.size());
  *out_str = owned.release();
}

}  // namespace

int FLC_BoosterSaveModelToString(BoosterHandle handle,
                                  int start_iteration,
                                  int num_iteration,
                                  int feature_importance_type,
                                  int64_t buffer_len,
                                  int64_t* out_len,
                                  char* out_str) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  std::string model = ref_booster->SaveModelToString(
      start_iteration, num_iteration, feature_importance_type);
  *out_len = static_cast<int64_t>(model.size()) + 1;
  if (*out_len <= buffer_len) {
    std::memcpy(out_str, model.c_str(), *out_len);
  }
  API_END();
}

int FLC_BoosterSaveModelToStringOwned(BoosterHandle handle,
                                      int start_iteration,
                                      int num_iteration,
                                      int feature_importance_type,
                                      int64_t* out_len,
                                      char** out_str) {
  API_BEGIN();
  if (out_len != nullptr) {
    *out_len = 0;
  }
  if (out_str != nullptr) {
    *out_str = nullptr;
  }
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  CHECK_NOTNULL(out_str);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  std::string model = ref_booster->SaveModelToString(
      start_iteration, num_iteration, feature_importance_type);
  CopyStringToOwnedBuffer(model, out_len, out_str);
  API_END();
}

int FLC_BoosterSaveModelToBinary(BoosterHandle handle,
                                 int start_iteration,
                                 int num_iteration,
                                 int feature_importance_type,
                                 int with_stats,
                                 int with_diagnostics,
                                 int f32_leaves,
                                 int compress_level,
                                 int64_t buffer_len,
                                 int64_t* out_len,
                                 char* out_buf) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  std::string model = ref_booster->SaveModelToBinary(
      start_iteration, num_iteration, feature_importance_type,
      with_stats != 0, with_diagnostics != 0, f32_leaves != 0, compress_level);
  // binary payload: the length is exact, no NUL terminator
  *out_len = static_cast<int64_t>(model.size());
  if (*out_len <= buffer_len) {
    std::memcpy(out_buf, model.data(), static_cast<size_t>(*out_len));
  }
  API_END();
}

int FLC_BoosterSaveModelToBinaryOwned(BoosterHandle handle,
                                      int start_iteration,
                                      int num_iteration,
                                      int feature_importance_type,
                                      int with_stats,
                                      int with_diagnostics,
                                      int f32_leaves,
                                      int compress_level,
                                      int64_t* out_len,
                                      char** out_buf) {
  API_BEGIN();
  *out_len = 0;
  *out_buf = nullptr;
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  std::string model = ref_booster->SaveModelToBinary(
      start_iteration, num_iteration, feature_importance_type,
      with_stats != 0, with_diagnostics != 0, f32_leaves != 0, compress_level);
  std::unique_ptr<char[]> owned(new char[model.size()]);
  if (!model.empty()) {
    std::memcpy(owned.get(), model.data(), model.size());
  }
  *out_len = static_cast<int64_t>(model.size());
  *out_buf = owned.release();
  API_END();
}

void FLC_FreeOwnedBuffer(char* buffer) {
  delete[] buffer;
}

int FLC_BoosterExportTreeliteJsonOwned(BoosterHandle handle,
                                       int start_iteration,
                                       int num_iteration,
                                       int expand_pools,
                                       int raw_score,
                                       int64_t* out_len,
                                       char** out_buf) {
  API_BEGIN();
  if (out_len != nullptr) *out_len = 0;
  if (out_buf != nullptr) *out_buf = nullptr;
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  CHECK_NOTNULL(out_buf);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  std::string payload = ref_booster->ExportTreeliteJson(
      start_iteration, num_iteration, expand_pools != 0, raw_score != 0);
  std::unique_ptr<char[]> owned(new char[payload.size()]);
  if (!payload.empty()) {
    std::memcpy(owned.get(), payload.data(), payload.size());
  }
  *out_len = static_cast<int64_t>(payload.size());
  *out_buf = owned.release();
  API_END();
}

int FLC_BoosterExportOnnxOwned(BoosterHandle handle,
                               int start_iteration,
                               int num_iteration,
                               const char* model_name,
                               int raw_score,
                               int64_t* out_len,
                               char** out_buf) {
  API_BEGIN();
  if (out_len != nullptr) *out_len = 0;
  if (out_buf != nullptr) *out_buf = nullptr;
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  CHECK_NOTNULL(out_buf);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  std::vector<char> payload = ref_booster->ExportOnnx(
      start_iteration, num_iteration,
      (model_name != nullptr) ? std::string(model_name) : std::string(),
      raw_score != 0);
  std::unique_ptr<char[]> owned(new char[payload.size()]);
  if (!payload.empty()) {
    std::memcpy(owned.get(), payload.data(), payload.size());
  }
  *out_len = static_cast<int64_t>(payload.size());
  *out_buf = owned.release();
  API_END();
}

int FLC_BoosterExportPmmlOwned(BoosterHandle handle,
                               int start_iteration,
                               int num_iteration,
                               const char* model_name,
                               int raw_score,
                               int64_t* out_len,
                               char** out_buf) {
  API_BEGIN();
  if (out_len != nullptr) *out_len = 0;
  if (out_buf != nullptr) *out_buf = nullptr;
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  CHECK_NOTNULL(out_buf);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  std::string payload = ref_booster->ExportPmml(
      start_iteration, num_iteration,
      (model_name != nullptr) ? std::string(model_name) : std::string(),
      raw_score != 0);
  std::unique_ptr<char[]> owned(new char[payload.size()]);
  if (!payload.empty()) {
    std::memcpy(owned.get(), payload.data(), payload.size());
  }
  *out_len = static_cast<int64_t>(payload.size());
  *out_buf = owned.release();
  API_END();
}

void FLC_FreeOwnedDoubleBuffer(double* buffer) {
  delete[] buffer;
}

int FLC_BoosterCreateFromBinary(const char* buf,
                                int64_t len,
                                int* out_num_iterations,
                                BoosterHandle* out) {
  API_BEGIN();
  auto ret = std::unique_ptr<Booster>(new Booster(nullptr));
  ret->LoadModelFromBinary(buf, static_cast<size_t>(len));
  *out_num_iterations = ret->GetBoosting()->GetCurrentIteration();
  *out = ret.release();
  API_END();
}

namespace {

const std::vector<std::string>* BuildFeatureNameOverride(
    const char** feature_names,
    int num_feature_names,
    std::vector<std::string>* storage) {
  if (num_feature_names < 0) {
    return nullptr;
  }
  storage->clear();
  storage->reserve(static_cast<size_t>(num_feature_names));
  if (num_feature_names > 0 && feature_names == nullptr) {
    throw std::invalid_argument("feature_names cannot be null when num_feature_names > 0");
  }
  for (int i = 0; i < num_feature_names; ++i) {
    if (feature_names[i] == nullptr) {
      throw std::invalid_argument("feature names must be non-empty and contain no whitespace");
    }
    storage->emplace_back(feature_names[i]);
  }
  return storage;
}

struct OwnedByteBuffer {
  std::unique_ptr<char[]> owned;
  std::vector<char> fallback;
  const char* data = nullptr;
  size_t size = 0;
};

OwnedByteBuffer ReadModelJsonFile(const char* filename) {
  if (filename == nullptr || filename[0] == '\0') {
    throw std::invalid_argument("model filename cannot be empty");
  }
  auto reader = Falcata::VirtualFileReader::Make(filename);
  if (!reader->Init()) {
    throw std::runtime_error(std::string("Could not open model file ") + filename);
  }
  OwnedByteBuffer buf;
  // Fast uninitialized single-buffer direct read when local file size is known.
  {
    std::ifstream probe(filename, std::ios::binary | std::ios::ate);
    if (probe.good()) {
      const auto pos = probe.tellg();
      if (pos > 0) {
        const size_t expected = static_cast<size_t>(pos);
        buf.owned.reset(new char[expected]);
        size_t total = 0;
        while (total < expected) {
          const size_t got = reader->Read(buf.owned.get() + total, expected - total);
          if (got == 0) {
            break;
          }
          total += got;
        }
        // Check if the file grew concurrently beyond `expected`.
        char extra_probe[4096];
        const size_t extra_got = (total == expected) ? reader->Read(extra_probe, sizeof(extra_probe)) : 0;
        if (extra_got == 0) {
          buf.data = buf.owned.get();
          buf.size = total;
          return buf;
        }
        buf.fallback.reserve(total + extra_got + 65536);
        buf.fallback.insert(buf.fallback.end(), buf.owned.get(), buf.owned.get() + total);
        buf.fallback.insert(buf.fallback.end(), extra_probe, extra_probe + extra_got);
        buf.owned.reset();
        std::vector<char> chunk(4 * 1024 * 1024);
        size_t got = 0;
        while ((got = reader->Read(chunk.data(), chunk.size())) > 0) {
          buf.fallback.insert(buf.fallback.end(), chunk.data(), chunk.data() + got);
        }
        buf.data = buf.fallback.data();
        buf.size = buf.fallback.size();
        return buf;
      }
    }
  }
  std::vector<char> chunk(4 * 1024 * 1024);
  size_t got = 0;
  while ((got = reader->Read(chunk.data(), chunk.size())) > 0) {
    buf.fallback.insert(buf.fallback.end(), chunk.data(), chunk.data() + got);
  }
  buf.data = buf.fallback.data();
  buf.size = buf.fallback.size();
  return buf;
}

}  // namespace

int FLC_BoosterCreateFromXGBoostJson(const char* json_str,
                                     int64_t json_len,
                                     const char** feature_names,
                                     int num_feature_names,
                                     int* out_num_iterations,
                                     BoosterHandle* out) {
  API_BEGIN();
  if (json_len < 0) {
    throw std::invalid_argument("XGBoost JSON length cannot be negative");
  }
  std::vector<std::string> names_storage;
  const std::vector<std::string>* names_ptr =
      BuildFeatureNameOverride(feature_names, num_feature_names, &names_storage);
  auto ret = std::unique_ptr<Booster>(new Booster(nullptr));
  ret->LoadModelFromXGBoostJson(json_str, static_cast<size_t>(json_len), names_ptr);
  *out_num_iterations = ret->GetBoosting()->GetCurrentIteration();
  *out = ret.release();
  API_END();
}

int FLC_BoosterCreateFromXGBoostFile(const char* filename,
                                     const char** feature_names,
                                     int num_feature_names,
                                     int* out_num_iterations,
                                     BoosterHandle* out) {
  API_BEGIN();
  std::vector<std::string> names_storage;
  const std::vector<std::string>* names_ptr =
      BuildFeatureNameOverride(feature_names, num_feature_names, &names_storage);
  const OwnedByteBuffer content = ReadModelJsonFile(filename);
  auto ret = std::unique_ptr<Booster>(new Booster(nullptr));
  ret->LoadModelFromXGBoostJson(content.data, content.size, names_ptr);
  *out_num_iterations = ret->GetBoosting()->GetCurrentIteration();
  *out = ret.release();
  API_END();
}

int FLC_BoosterCreateFromCatBoostJson(const char* json_str,
                                      int64_t json_len,
                                      const char** feature_names,
                                      int num_feature_names,
                                      int* out_num_iterations,
                                      BoosterHandle* out) {
  API_BEGIN();
  if (json_len < 0) {
    throw std::invalid_argument("CatBoost JSON length cannot be negative");
  }
  std::vector<std::string> names_storage;
  const std::vector<std::string>* names_ptr =
      BuildFeatureNameOverride(feature_names, num_feature_names, &names_storage);
  auto ret = std::unique_ptr<Booster>(new Booster(nullptr));
  ret->LoadModelFromCatBoostJson(json_str, static_cast<size_t>(json_len), names_ptr);
  *out_num_iterations = ret->GetBoosting()->GetCurrentIteration();
  *out = ret.release();
  API_END();
}

int FLC_BoosterCreateFromCatBoostFile(const char* filename,
                                      const char** feature_names,
                                      int num_feature_names,
                                      int* out_num_iterations,
                                      BoosterHandle* out) {
  API_BEGIN();
  std::vector<std::string> names_storage;
  const std::vector<std::string>* names_ptr =
      BuildFeatureNameOverride(feature_names, num_feature_names, &names_storage);
  const OwnedByteBuffer content = ReadModelJsonFile(filename);
  auto ret = std::unique_ptr<Booster>(new Booster(nullptr));
  ret->LoadModelFromCatBoostJson(content.data, content.size, names_ptr);
  *out_num_iterations = ret->GetBoosting()->GetCurrentIteration();
  *out = ret.release();
  API_END();
}

int FLC_BoosterDumpModel(BoosterHandle handle,
                          int start_iteration,
                          int num_iteration,
                          int feature_importance_type,
                          int64_t buffer_len,
                          int64_t* out_len,
                          char* out_str) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  std::string model = ref_booster->DumpModel(start_iteration, num_iteration,
                                             feature_importance_type);
  *out_len = static_cast<int64_t>(model.size()) + 1;
  if (*out_len <= buffer_len) {
    std::memcpy(out_str, model.c_str(), *out_len);
  }
  API_END();
}

int FLC_BoosterDumpModelOwned(BoosterHandle handle,
                              int start_iteration,
                              int num_iteration,
                              int feature_importance_type,
                              int64_t* out_len,
                              char** out_str) {
  API_BEGIN();
  if (out_len != nullptr) {
    *out_len = 0;
  }
  if (out_str != nullptr) {
    *out_str = nullptr;
  }
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  CHECK_NOTNULL(out_str);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  std::string model = ref_booster->DumpModel(start_iteration, num_iteration,
                                             feature_importance_type);
  CopyStringToOwnedBuffer(model, out_len, out_str);
  API_END();
}

int FLC_BoosterDumpSingleTreeOwned(BoosterHandle handle,
                                   int tree_index,
                                   int64_t* out_len,
                                   char** out_str) {
  API_BEGIN();
  if (out_len != nullptr) {
    *out_len = 0;
  }
  if (out_str != nullptr) {
    *out_str = nullptr;
  }
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  CHECK_NOTNULL(out_str);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  std::string model = ref_booster->DumpSingleTree(tree_index);
  CopyStringToOwnedBuffer(model, out_len, out_str);
  API_END();
}

int FLC_BoosterGetTreesToDataFrameSizes(BoosterHandle handle,
                                        int start_iteration,
                                        int num_iteration,
                                        int64_t* out_num_nodes,
                                        int64_t* out_node_index_buf_len,
                                        int64_t* out_cat_threshold_buf_len) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_num_nodes);
  CHECK_NOTNULL(out_node_index_buf_len);
  CHECK_NOTNULL(out_cat_threshold_buf_len);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  if (ref_booster->GetBoosting()->LeafValueDim() > 1) {
    Log::Fatal(
        "FLC_BoosterGetTreesToDataFrameSizes does not support vector-leaf models (leaf_value_dim=%d); "
        "use FLC_BoosterGetTreesToDataFrameVectorSizes and FLC_BoosterTreesToDataFrameVector.",
        ref_booster->GetBoosting()->LeafValueDim());
  }
  ref_booster->GetTreesToDataFrameSizes(
      start_iteration, num_iteration,
      out_num_nodes, out_node_index_buf_len, out_cat_threshold_buf_len);
  API_END();
}

int FLC_BoosterGetTreesToDataFrameVectorSizes(BoosterHandle handle,
                                              int start_iteration,
                                              int num_iteration,
                                              int64_t* out_num_nodes,
                                              int64_t* out_node_index_buf_len,
                                              int64_t* out_cat_threshold_buf_len,
                                              int32_t* out_leaf_value_dim) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_num_nodes);
  CHECK_NOTNULL(out_node_index_buf_len);
  CHECK_NOTNULL(out_cat_threshold_buf_len);
  CHECK_NOTNULL(out_leaf_value_dim);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->GetTreesToDataFrameSizes(
      start_iteration, num_iteration,
      out_num_nodes, out_node_index_buf_len, out_cat_threshold_buf_len);
  *out_leaf_value_dim = static_cast<int32_t>(ref_booster->GetBoosting()->LeafValueDim());
  API_END();
}

int FLC_BoosterTreesToDataFrame(BoosterHandle handle,
                                int start_iteration,
                                int num_iteration,
                                int64_t num_nodes,
                                int64_t node_index_buf_len,
                                int64_t cat_threshold_buf_len,
                                int64_t* out_tree_index,
                                int64_t* out_node_depth,
                                int64_t* out_node_index_offsets,
                                char* out_node_index_buf,
                                int32_t* out_left_child_row,
                                int32_t* out_right_child_row,
                                int32_t* out_parent_row,
                                int32_t* out_split_feature,
                                double* out_split_gain,
                                double* out_threshold,
                                int64_t* out_cat_threshold_offsets,
                                char* out_cat_threshold_buf,
                                int8_t* out_decision_type,
                                int8_t* out_missing_direction,
                                int8_t* out_missing_type,
                                double* out_value,
                                double* out_weight,
                                int64_t* out_count,
                                uint32_t* out_flags) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  static_assert(C_API_TREES_DF_FLAG_HAS_SPLIT == Falcata::kTreeDataFrameFlagHasSplit,
                "C API flag mismatch: HAS_SPLIT");
  static_assert(C_API_TREES_DF_FLAG_HAS_SINGLE_NODE_TREE == Falcata::kTreeDataFrameFlagHasSingleNodeTree,
                "C API flag mismatch: HAS_SINGLE_NODE_TREE");
  static_assert(C_API_TREES_DF_FLAG_HAS_NUMERIC_SPLIT == Falcata::kTreeDataFrameFlagHasNumericSplit,
                "C API flag mismatch: HAS_NUMERIC_SPLIT");
  static_assert(C_API_TREES_DF_FLAG_HAS_CATEGORICAL_SPLIT == Falcata::kTreeDataFrameFlagHasCategoricalSplit,
                "C API flag mismatch: HAS_CATEGORICAL_SPLIT");
  static_assert(C_API_TREES_DF_FLAG_ALL_WEIGHTS_INT == Falcata::kTreeDataFrameFlagAllWeightsInt,
                "C API flag mismatch: ALL_WEIGHTS_INT");
  static_assert(C_API_TREES_DF_FLAG_ALL_VALUES_INT == Falcata::kTreeDataFrameFlagAllValuesInt,
                "C API flag mismatch: ALL_VALUES_INT");
  Falcata::TreeDataFrameBuffers bufs;
  bufs.tree_index = out_tree_index;
  bufs.node_depth = out_node_depth;
  bufs.node_index_offsets = out_node_index_offsets;
  bufs.node_index_buf = out_node_index_buf;
  bufs.left_child_row = out_left_child_row;
  bufs.right_child_row = out_right_child_row;
  bufs.parent_row = out_parent_row;
  bufs.split_feature = out_split_feature;
  bufs.split_gain = out_split_gain;
  bufs.threshold = out_threshold;
  bufs.cat_threshold_offsets = out_cat_threshold_offsets;
  bufs.cat_threshold_buf = out_cat_threshold_buf;
  bufs.decision_type = out_decision_type;
  bufs.missing_direction = out_missing_direction;
  bufs.missing_type = out_missing_type;
  bufs.value = out_value;
  bufs.weight = out_weight;
  bufs.count = out_count;
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->TreesToDataFrame(
      start_iteration, num_iteration,
      num_nodes, node_index_buf_len, cat_threshold_buf_len,
      bufs, out_flags);
  API_END();
}

int FLC_BoosterTreesToDataFrameVector(BoosterHandle handle,
                                      int start_iteration,
                                      int num_iteration,
                                      int64_t num_nodes,
                                      int64_t node_index_buf_len,
                                      int64_t cat_threshold_buf_len,
                                      int32_t leaf_value_dim,
                                      int64_t* out_tree_index,
                                      int64_t* out_node_depth,
                                      int64_t* out_node_index_offsets,
                                      char* out_node_index_buf,
                                      int32_t* out_left_child_row,
                                      int32_t* out_right_child_row,
                                      int32_t* out_parent_row,
                                      int32_t* out_split_feature,
                                      double* out_split_gain,
                                      double* out_threshold,
                                      int64_t* out_cat_threshold_offsets,
                                      char* out_cat_threshold_buf,
                                      int8_t* out_decision_type,
                                      int8_t* out_missing_direction,
                                      int8_t* out_missing_type,
                                      double* out_value,
                                      double* out_vector_leaf_values,
                                      double* out_weight,
                                      int64_t* out_count,
                                      uint32_t* out_flags) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  Falcata::TreeDataFrameBuffers bufs;
  bufs.tree_index = out_tree_index;
  bufs.node_depth = out_node_depth;
  bufs.node_index_offsets = out_node_index_offsets;
  bufs.node_index_buf = out_node_index_buf;
  bufs.left_child_row = out_left_child_row;
  bufs.right_child_row = out_right_child_row;
  bufs.parent_row = out_parent_row;
  bufs.split_feature = out_split_feature;
  bufs.split_gain = out_split_gain;
  bufs.threshold = out_threshold;
  bufs.cat_threshold_offsets = out_cat_threshold_offsets;
  bufs.cat_threshold_buf = out_cat_threshold_buf;
  bufs.decision_type = out_decision_type;
  bufs.missing_direction = out_missing_direction;
  bufs.missing_type = out_missing_type;
  bufs.value = out_value;
  bufs.weight = out_weight;
  bufs.count = out_count;
  bufs.leaf_value_dim = leaf_value_dim;
  bufs.vector_leaf_values = out_vector_leaf_values;
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->TreesToDataFrame(
      start_iteration, num_iteration,
      num_nodes, node_index_buf_len, cat_threshold_buf_len,
      bufs, out_flags);
  API_END();
}

int FLC_BoosterGetSplitThresholdsOwned(BoosterHandle handle,
                                       int start_iteration,
                                       int num_iteration,
                                       int feature_idx,
                                       int64_t* out_len,
                                       double** out_buf) {
  API_BEGIN();
  if (out_len != nullptr) {
    *out_len = 0;
  }
  if (out_buf != nullptr) {
    *out_buf = nullptr;
  }
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  CHECK_NOTNULL(out_buf);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  std::vector<double> thresholds;
  ref_booster->GetSplitThresholds(start_iteration, num_iteration, feature_idx, &thresholds);
  if (!thresholds.empty()) {
    std::unique_ptr<double[]> owned(new double[thresholds.size()]);
    std::memcpy(owned.get(), thresholds.data(), thresholds.size() * sizeof(double));
    *out_len = static_cast<int64_t>(thresholds.size());
    *out_buf = owned.release();
  }
  API_END();
}

int FLC_BoosterGetLeafValue(BoosterHandle handle,
                             int tree_idx,
                             int leaf_idx,
                             double* out_val) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  *out_val = static_cast<double>(ref_booster->GetLeafValue(tree_idx, leaf_idx));
  API_END();
}

int FLC_BoosterSetLeafValue(BoosterHandle handle,
                             int tree_idx,
                             int leaf_idx,
                             double val) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->SetLeafValue(tree_idx, leaf_idx, val);
  API_END();
}

int FLC_BoosterFeatureImportance(BoosterHandle handle,
                                  int num_iteration,
                                  int importance_type,
                                  double* out_results) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  std::vector<double> feature_importances = ref_booster->FeatureImportance(num_iteration, importance_type);
  for (size_t i = 0; i < feature_importances.size(); ++i) {
    (out_results)[i] = feature_importances[i];
  }
  API_END();
}

int FLC_BoosterGetUpperBoundValue(BoosterHandle handle,
                                   double* out_results) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  double max_value = ref_booster->UpperBoundValue();
  *out_results = max_value;
  API_END();
}

int FLC_BoosterGetLowerBoundValue(BoosterHandle handle,
                                   double* out_results) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  double min_value = ref_booster->LowerBoundValue();
  *out_results = min_value;
  API_END();
}

int FLC_NetworkInit(const char* machines,
                     int local_listen_port,
                     int listen_time_out,
                     int num_machines) {
  API_BEGIN();
  Config config;
  config.machines = RemoveQuotationSymbol(std::string(machines));
  config.local_listen_port = local_listen_port;
  config.num_machines = num_machines;
  config.time_out = listen_time_out;
  if (num_machines > 1) {
    Network::Init(config);
  }
  API_END();
}

int FLC_NetworkFree() {
  API_BEGIN();
  Network::Dispose();
  API_END();
}

int FLC_NetworkInitWithFunctions(int num_machines, int rank,
                                  void* reduce_scatter_ext_fun,
                                  void* allgather_ext_fun) {
  API_BEGIN();
  if (num_machines > 1) {
    Network::Init(num_machines, rank, (ReduceScatterFunction)reduce_scatter_ext_fun, (AllgatherFunction)allgather_ext_fun);
  }
  API_END();
}

int FLC_SetMaxThreads(int num_threads) {
  API_BEGIN();
  if (num_threads <= 0) {
    FLC_MAX_NUM_THREADS = -1;
  } else {
    FLC_MAX_NUM_THREADS = num_threads;
  }
  API_END();
}

int FLC_GetMaxThreads(int* out) {
  API_BEGIN();
  *out = FLC_MAX_NUM_THREADS;
  API_END();
}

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
  if (device_type != 0 && device_type != 1 && device_type != 2) {
    Log::Fatal("FLC_BuildRowMult invalid device_type %d (expected 0=auto, 1=cpu, 2=cuda)", device_type);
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
  API_BEGIN();
  CHECK_NOTNULL(task);
  CHECK_NOTNULL(preset);
  CHECK_NOTNULL(out_len);
  if (!std::isfinite(na_rate) || na_rate < 0.0 || na_rate > 1.0) {
    Log::Fatal("FLC_EnsembleDiverseFamiliesAdaptiveEx: na_rate must be finite and in [0, 1], got %g", na_rate);
  }
  const std::string sel_str = (selector != nullptr) ? std::string(selector) : std::string();
  const std::string json = Falcata::DiverseEnsembleFamiliesAdaptiveJSON(
      task, preset, has_categoricals != 0, include_oblique != 0, include_imbalanced != 0, n_rows, nfold,
      min_class_count, default_num_boost_round, default_early_stopping_rounds, na_rate,
      /*enable_regression_convergence=*/true, sel_str);
  *out_len = static_cast<int64_t>(json.size()) + 1;
  if (*out_len <= buffer_len && out_str != nullptr) {
    std::memcpy(out_str, json.c_str(), static_cast<size_t>(*out_len));
  }
  API_END();
}

int FLC_EnsembleAutoMaxBin(int64_t n_rows, int n_features, int is_cuda, int* out_max_bin) {
  API_BEGIN();
  CHECK_NOTNULL(out_max_bin);
  *out_max_bin = Falcata::ComputeEnsembleAutoMaxBin(n_rows, n_features, is_cuda != 0);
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
  API_BEGIN();
  CHECK_NOTNULL(task);
  CHECK_NOTNULL(preset);
  CHECK_NOTNULL(out_len);
  const std::string json = Falcata::SparsePrunedFamiliesJSON(
      task, preset, include_imbalanced != 0, n_rows, nfold, min_class_count,
      default_num_boost_round, default_early_stopping_rounds);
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
  API_BEGIN();
  CHECK_NOTNULL(task);
  CHECK_NOTNULL(preset);
  CHECK_NOTNULL(out_len);
  const std::string json = Falcata::NoInteractionFamiliesJSON(
      task, preset, n_rows, nfold, min_class_count,
      default_num_boost_round, default_early_stopping_rounds);
  *out_len = static_cast<int64_t>(json.size()) + 1;
  if (*out_len <= buffer_len && out_str != nullptr) {
    std::memcpy(out_str, json.c_str(), static_cast<size_t>(*out_len));
  }
  API_END();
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
      valid_metric_kind > static_cast<int>(EnsembleValidMetricKind::kBinaryAveragePrecision)) {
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
  CUDAEnsembleTrainer trainer(
      ds, base_parameters != nullptr ? std::string(base_parameters) : std::string(),
      specs, fold_ids, base_row_mult, shared_feature_sampling != 0, base_row_mult_exempt_fold);
  const int eff_oof_groups = (member_oof_groups != nullptr && num_oof_groups > 0) ? num_oof_groups : 1;
  EnsembleTrainResult res = trainer.Train(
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
  std::unique_ptr<GBDT> merged =
      GBDT::BuildMergedEnsemble(gbdts, w, strided_members != 0, niters, 0.0, cb);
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
      pre_cfg.Set(Config::Str2Map(base_parameters));
    }
    const int pre_nc = (pre_cfg.objective == std::string("multiclass") ||
                        pre_cfg.objective == std::string("softmax"))
                           ? std::max(1, pre_cfg.num_class)
                           : 1;
    const size_t req_oof = static_cast<size_t>(eff_oof_groups) *
                           static_cast<size_t>(ds->num_data()) *
                           static_cast<size_t>(pre_nc);
    if (static_cast<size_t>(out_oof_preds_cap) < req_oof) {
      Log::Fatal("FLC_EnsembleTrainCPUEx3: out_oof_preds_cap=%" PRId64 " is smaller than required OOF size %zu.",
                 out_oof_preds_cap, req_oof);
    }
  }
  CpuEnsembleTrainResult res = Falcata::TrainEnsembleCPU(
      ds, base_parameters != nullptr ? std::string(base_parameters) : std::string(),
      specs, fold_ids, base_row_mult, num_iterations, early_stopping_rounds,
      early_stopping_mode, return_oof != 0, oof_raw_score != 0, valid_metric_kind,
      eff_oof_groups, base_row_mult_exempt_fold, /*need_valid_metrics=*/out_valid_metrics != nullptr,
      time_limit_sec, shared_feature_sampling != 0);

  if (out_oof_preds != nullptr && !res.oof_predictions.empty() &&
      out_oof_preds_cap >= 0 && static_cast<size_t>(out_oof_preds_cap) < res.oof_predictions.size()) {
    Log::Fatal("FLC_EnsembleTrainCPUEx3: out_oof_preds_cap=%" PRId64 " is smaller than required OOF size %zu.",
               out_oof_preds_cap, res.oof_predictions.size());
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

int FLC_FitNonNegativeRidge(
    const double* X,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int n_models,
    double alpha,
    int fit_intercept,
    int simplex,
    int max_iter,
    double tol,
    int num_threads,
    double* out_weights,
    double* out_intercept) {
  API_BEGIN();
  Falcata::FitNonNegativeRidge(
      X, y, sample_weight, n_rows, n_models, alpha,
      fit_intercept != 0, simplex != 0, max_iter, tol, num_threads,
      out_weights, out_intercept);
  API_END();
}

int FLC_FitNonNegativeLogistic(
    const double* X,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int n_models,
    double alpha,
    int fit_intercept,
    int simplex,
    int max_iter,
    double tol,
    int num_threads,
    double* out_weights,
    double* out_intercept) {
  API_BEGIN();
  Falcata::FitNonNegativeLogistic(
      X, y, sample_weight, n_rows, n_models, alpha,
      fit_intercept != 0, simplex != 0, max_iter, tol, num_threads,
      out_weights, out_intercept);
  API_END();
}

int FLC_FitCaruanaGreedy(
    const double* X,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int n_models,
    int metric_kind,
    int max_steps,
    int init_top_k,
    int num_threads,
    double* out_weights,
    double* out_best_loss) {
  API_BEGIN();
  Falcata::FitCaruanaGreedy(
      X, y, sample_weight, n_rows, n_models, metric_kind, max_steps, init_top_k,
      num_threads, out_weights, out_best_loss);
  API_END();
}

int FLC_SelectEnsembleWeightsCV(
    const double* X,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_models,
    int solver_kind,
    int eval_space,
    const double* alphas,
    int num_alphas,
    int fit_intercept,
    int max_iter,
    double tol,
    int num_threads,
    double* out_weights,
    double* out_intercept,
    double* out_best_alpha,
    double* out_cv_loss) {
  API_BEGIN();
  Falcata::SelectEnsembleWeightsCV(
      X, y, sample_weight, fold_ids, n_rows, n_models, solver_kind, eval_space,
      alphas, num_alphas, fit_intercept != 0, max_iter, tol, num_threads,
      out_weights, out_intercept, out_best_alpha, out_cv_loss);
  API_END();
}

int FLC_SelectMulticlassEnsembleWeightsCV(
    const double* X,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_models,
    int n_classes,
    int simplex,
    const double* alphas,
    int num_alphas,
    int fit_intercept,
    int max_iter,
    double tol,
    int num_threads,
    double* out_weights,
    double* out_class_intercepts,
    double* out_best_alpha,
    double* out_cv_loss) {
  API_BEGIN();
  Falcata::SelectMulticlassEnsembleWeightsCV(
      X, y, sample_weight, fold_ids, n_rows, n_models, n_classes, simplex != 0,
      alphas, num_alphas, fit_intercept != 0, max_iter, tol, num_threads,
      out_weights, out_class_intercepts, out_best_alpha, out_cv_loss);
  API_END();
}

int FLC_FitMulticlassTemperatureCV(
    const double* logits,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_classes,
    double min_temperature,
    double max_temperature,
    double min_rel_improve,
    int max_iter,
    double tol,
    int num_threads,
    double* out_temperature,
    double* out_raw_cv_loss,
    double* out_cal_cv_loss,
    int* out_applied) {
  API_BEGIN();
  Falcata::FitMulticlassTemperatureCV(
      logits, y, sample_weight, fold_ids, n_rows, n_classes,
      min_temperature, max_temperature, min_rel_improve, max_iter, tol, num_threads,
      out_temperature, out_raw_cv_loss, out_cal_cv_loss, out_applied);
  API_END();
}

int FLC_SelectMulticlassEnsembleWeightsCVCalibrated(
    const double* X,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_models,
    int n_classes,
    int simplex,
    const double* alphas,
    int num_alphas,
    int fit_intercept,
    int calibrate_temperature,
    double min_temperature,
    double max_temperature,
    double min_rel_improve,
    int max_iter,
    double tol,
    int num_threads,
    double* out_weights,
    double* out_class_intercepts,
    double* out_best_alpha,
    double* out_cv_loss,
    double* out_temperature,
    int* out_temp_applied) {
  API_BEGIN();
  Falcata::SelectMulticlassEnsembleWeightsCVCalibrated(
      X, y, sample_weight, fold_ids, n_rows, n_models, n_classes, simplex != 0,
      alphas, num_alphas, fit_intercept != 0, calibrate_temperature != 0,
      min_temperature, max_temperature, min_rel_improve, max_iter, tol, num_threads,
      out_weights, out_class_intercepts, out_best_alpha, out_cv_loss,
      out_temperature, out_temp_applied);
  API_END();
}

int FLC_RFFKernelFitCV(
    const float* X,
    int64_t n_rows,
    int32_t n_cols,
    const double* y,
    const double* sample_weight,
    const int32_t* fold_ids,
    int32_t task,
    int32_t n_rff,
    uint64_t seed,
    int32_t n_lambdas,
    const double* lambdas,
    int32_t max_iter,
    int32_t num_threads,
    double* out_mu,
    double* out_inv_sd,
    double* out_W,
    double* out_b,
    double* out_weights,
    double* out_oof,
    double* out_best_lambda,
    double* out_cv_loss) {
  API_BEGIN();
  Falcata::RFFKernelFitCV(
      X, n_rows, n_cols, y, sample_weight, fold_ids, task, n_rff, seed,
      n_lambdas, lambdas, max_iter, num_threads,
      out_mu, out_inv_sd, out_W, out_b, out_weights, out_oof,
      out_best_lambda, out_cv_loss);
  API_END();
}

int FLC_RFFKernelPredict(
    const float* X,
    int64_t n_rows,
    int32_t n_cols,
    int32_t n_rff,
    const double* mu,
    const double* inv_sd,
    const double* W,
    const double* b,
    const double* weights,
    int32_t num_threads,
    double* out_preds) {
  API_BEGIN();
  Falcata::RFFKernelPredict(
      X, n_rows, n_cols, n_rff, mu, inv_sd, W, b, weights, num_threads, out_preds);
  API_END();
}

int FLC_RFFKernelFitCVMulticlass(
    const float* X,
    int64_t n_rows,
    int32_t n_cols,
    const double* y,
    const double* sample_weight,
    const int32_t* fold_ids,
    int32_t num_classes,
    int32_t n_rff,
    uint64_t seed,
    int32_t n_lambdas,
    const double* lambdas,
    int32_t max_iter,
    int32_t num_threads,
    double* out_mu,
    double* out_inv_sd,
    double* out_W,
    double* out_b,
    double* out_weights,
    double* out_oof,
    double* out_best_lambda,
    double* out_cv_loss) {
  API_BEGIN();
  Falcata::RFFKernelFitCVMulticlass(
      X, n_rows, n_cols, y, sample_weight, fold_ids, num_classes, n_rff, seed,
      n_lambdas, lambdas, max_iter, num_threads,
      out_mu, out_inv_sd, out_W, out_b, out_weights, out_oof,
      out_best_lambda, out_cv_loss);
  API_END();
}

int FLC_RFFKernelPredictMulticlass(
    const float* X,
    int64_t n_rows,
    int32_t n_cols,
    int32_t num_classes,
    int32_t n_rff,
    const double* mu,
    const double* inv_sd,
    const double* W,
    const double* b,
    const double* weights,
    int32_t num_threads,
    double* out_preds) {
  API_BEGIN();
  Falcata::RFFKernelPredictMulticlass(
      X, n_rows, n_cols, num_classes, n_rff, mu, inv_sd, W, b, weights, num_threads, out_preds);
  API_END();
}

int FLC_NeuralTabularFitCVEx(
    const float* X_num,
    int64_t n_rows,
    int32_t n_num,
    const int32_t* X_cat,
    int32_t n_cat,
    const double* y,
    const int32_t* fold_ids,
    int32_t task,
    int32_t num_classes,
    int32_t k_members,
    int32_t hidden_dim,
    int32_t max_epochs,
    int32_t patience,
    float learning_rate,
    float weight_decay,
    float dropout,
    uint64_t seed,
    int32_t use_cuda,
    int32_t num_threads,
    double time_limit_sec,
    double* out_oof,
    double* out_cv_loss,
    NeuralTabularHandle* out_handle,
    int* out_time_limit_reached) {
  API_BEGIN();
  CHECK_NOTNULL(out_handle);
  *out_handle = nullptr;
  Falcata::NeuralTabularTrainConfig cfg;
  cfg.task = task;
  cfg.num_classes = num_classes;
  cfg.k_members = k_members;
  cfg.hidden_dim = hidden_dim;
  cfg.max_epochs = max_epochs;
  cfg.patience = patience;
  cfg.learning_rate = learning_rate;
  cfg.weight_decay = weight_decay;
  cfg.dropout = dropout;
  cfg.seed = seed;
  cfg.use_cuda = use_cuda;
  cfg.num_threads = num_threads;
  cfg.time_limit_sec = time_limit_sec;
  std::unique_ptr<Falcata::NeuralTabularModelData> model;
  bool tl_reached = false;
  Falcata::FitNeuralTabularCV(
      X_num, n_rows, n_num, X_cat, n_cat, y, fold_ids, cfg, out_oof, out_cv_loss, &model, &tl_reached);
  *out_handle = reinterpret_cast<NeuralTabularHandle>(model.release());
  if (out_time_limit_reached != nullptr) *out_time_limit_reached = tl_reached ? 1 : 0;
  API_END();
}

int FLC_NeuralTabularFitCV(
    const float* X_num,
    int64_t n_rows,
    int32_t n_num,
    const int32_t* X_cat,
    int32_t n_cat,
    const double* y,
    const int32_t* fold_ids,
    int32_t task,
    int32_t num_classes,
    int32_t k_members,
    int32_t hidden_dim,
    int32_t max_epochs,
    int32_t patience,
    float learning_rate,
    float weight_decay,
    float dropout,
    uint64_t seed,
    int32_t use_cuda,
    int32_t num_threads,
    double* out_oof,
    double* out_cv_loss,
    NeuralTabularHandle* out_handle) {
  return FLC_NeuralTabularFitCVEx(
      X_num, n_rows, n_num, X_cat, n_cat, y, fold_ids, task, num_classes, k_members,
      hidden_dim, max_epochs, patience, learning_rate, weight_decay, dropout, seed,
      use_cuda, num_threads, 0.0, out_oof, out_cv_loss, out_handle, nullptr);
}

int FLC_NeuralTabularPredict(
    NeuralTabularHandle handle,
    const float* X_num,
    int64_t n_rows,
    int32_t n_num,
    const int32_t* X_cat,
    int32_t n_cat,
    int32_t use_cuda,
    int32_t num_threads,
    double* out_preds) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  const auto* model = reinterpret_cast<const Falcata::NeuralTabularModelData*>(handle);
  Falcata::PredictNeuralTabular(*model, X_num, n_rows, n_num, X_cat, n_cat, use_cuda, num_threads, -1, out_preds);
  API_END();
}

int FLC_NeuralTabularPredictEx(
    NeuralTabularHandle handle,
    const float* X_num,
    int64_t n_rows,
    int32_t n_num,
    const int32_t* X_cat,
    int32_t n_cat,
    int32_t use_cuda,
    int32_t num_threads,
    int64_t out_preds_len,
    double* out_preds) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  if (out_preds_len < 0) {
    Falcata::Log::Fatal("FLC_NeuralTabularPredictEx: out_preds_len must be >= 0");
  }
  const auto* model = reinterpret_cast<const Falcata::NeuralTabularModelData*>(handle);
  Falcata::PredictNeuralTabular(
      *model, X_num, n_rows, n_num, X_cat, n_cat, use_cuda, num_threads, out_preds_len, out_preds);
  API_END();
}

int FLC_NeuralTabularGetInfo(
    NeuralTabularHandle handle,
    int32_t* out_task,
    int32_t* out_num_classes,
    int32_t* out_n_num,
    int32_t* out_n_cat,
    int32_t* out_k_members,
    int32_t* out_hidden_dim,
    int32_t* out_n_folds,
    double* out_cv_loss) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  const auto* model = reinterpret_cast<const Falcata::NeuralTabularModelData*>(handle);
  model->Validate();
  if (out_task != nullptr) *out_task = model->task;
  if (out_num_classes != nullptr) *out_num_classes = model->num_classes;
  if (out_n_num != nullptr) *out_n_num = model->n_num;
  if (out_n_cat != nullptr) *out_n_cat = model->n_cat;
  if (out_k_members != nullptr) *out_k_members = model->k_members;
  if (out_hidden_dim != nullptr) *out_hidden_dim = model->hidden_dim;
  if (out_n_folds != nullptr) *out_n_folds = static_cast<int32_t>(model->folds.size());
  if (out_cv_loss != nullptr) *out_cv_loss = model->cv_loss;
  API_END();
}

int FLC_NeuralTabularToBytes(
    NeuralTabularHandle handle,
    int64_t buffer_len,
    int64_t* out_len,
    uint8_t* out_buf) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  const auto* model = reinterpret_cast<const Falcata::NeuralTabularModelData*>(handle);
  const std::vector<uint8_t> bytes = model->ToBytes();
  const int64_t req = static_cast<int64_t>(bytes.size());
  *out_len = req;
  if (out_buf != nullptr) {
    if (buffer_len < req) {
      Falcata::Log::Fatal("FLC_NeuralTabularToBytes: buffer_len (%" PRId64 ") is smaller than required size (%" PRId64 ")",
                          buffer_len, req);
    }
    if (req > 0) {
      std::memcpy(out_buf, bytes.data(), static_cast<size_t>(req));
    }
  }
  API_END();
}

int FLC_NeuralTabularFromBytes(
    const uint8_t* data,
    int64_t len,
    NeuralTabularHandle* out_handle) {
  API_BEGIN();
  CHECK_NOTNULL(out_handle);
  *out_handle = nullptr;
  auto model = Falcata::NeuralTabularModelData::FromBytes(data, len);
  *out_handle = reinterpret_cast<NeuralTabularHandle>(model.release());
  API_END();
}

int FLC_NeuralTabularFree(NeuralTabularHandle handle) {
  API_BEGIN();
  delete reinterpret_cast<Falcata::NeuralTabularModelData*>(handle);
  API_END();
}

int FLC_EnsembleSelectDiverseTopK(
    int n_families,
    const double* oof_losses,
    const int32_t* archetype_ids,
    int top_k,
    int min_per_archetype,
    int32_t* out_selected_indices,
    int* out_num_selected) {
  API_BEGIN();
  Falcata::SelectDiverseTopKFamilies(
      n_families, oof_losses, archetype_ids, top_k, min_per_archetype,
      out_selected_indices, out_num_selected);
  API_END();
}

int FLC_EnsembleScoreStage1OOF(
    const double* oof,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int n_models,
    int n_classes,
    int metric_kind,
    double sigmoid,
    int num_threads,
    double* out_losses) {
  API_BEGIN();
  Falcata::ScoreStage1OOF(
      oof, y, sample_weight, n_rows, n_models, n_classes,
      metric_kind, sigmoid, num_threads, out_losses);
  API_END();
}

int FLC_OptimizeBinaryThreshold(
    const double* scores,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int metric_kind,
    double beta,
    double* out_threshold,
    double* out_best_score,
    double* out_precision,
    double* out_recall) {
  API_BEGIN();
  Falcata::OptimizeBinaryThreshold(
      scores, y, sample_weight, n_rows, metric_kind, beta,
      out_threshold, out_best_score, out_precision, out_recall);
  API_END();
}

int FLC_EnsembleSelectAndMerge(
    const double* oof_raw,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_families,
    int is_binary,
    double sigmoid,
    int method_kind,
    const double* alphas,
    int num_alphas,
    int top_k,
    int caruana_steps,
    int fit_intercept,
    int threshold_metric,
    double threshold_beta,
    const BoosterHandle* member_handles,
    const int* member_family_ids,
    const int* member_num_iterations,
    int num_members,
    int num_threads,
    double* out_weights,
    double* out_intercept,
    double* out_best_alpha,
    double* out_oof_loss,
    int* out_pred_space,
    double* out_threshold_stats,
    BoosterHandle* out_merged_booster) {
  API_BEGIN();
  CHECK_NOTNULL(oof_raw);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(out_weights);
  if (n_rows <= 0 || n_families <= 0) {
    Log::Fatal("FLC_EnsembleSelectAndMerge: n_rows (%" PRId64 ") and n_families (%d) must be > 0",
               n_rows, n_families);
  }
  if (method_kind < 0 || method_kind > 15) {
    Log::Fatal("FLC_EnsembleSelectAndMerge: invalid method_kind %d (expected 0..15)", method_kind);
  }
  const bool bin = (is_binary != 0);
  if (!bin && (method_kind == 2 || method_kind == 5 || method_kind == 6 || method_kind >= 9)) {
    Log::Fatal("FLC_EnsembleSelectAndMerge: method_kind %d requires is_binary != 0", method_kind);
  }
  const double sig_scale = (bin && std::isfinite(sigmoid) && sigmoid > 0.0) ? sigmoid : 1.0;
  const size_t M = static_cast<size_t>(n_families);
  const size_t N = static_cast<size_t>(n_rows);
  const int nthreads = Falcata::detail::EffectiveSelectorThreads(num_threads);
  // Validate finite OOF/labels and finite non-negative sample weights across ALL selector methods.
  Falcata::detail::ValidateSelectorInputs(oof_raw, y, sample_weight, n_rows, M, nthreads, "FLC_EnsembleSelectAndMerge");

  // Scale raw OOF margins by sigmoid if sigmoid != 1.0 (zero-copy when sig_scale == 1.0).
  std::vector<double> scaled_buf;
  const double* X_raw = oof_raw;
  if (bin && sig_scale != 1.0) {
    scaled_buf.resize(N * M);
    const int sc_threads = (n_rows >= 4096) ? nthreads : 1;
    #pragma omp parallel for num_threads(sc_threads) schedule(static)
    for (int64_t idx = 0; idx < static_cast<int64_t>(N * M); ++idx) {
      scaled_buf[static_cast<size_t>(idx)] = oof_raw[idx] * sig_scale;
    }
    X_raw = scaled_buf.data();
  }

  std::vector<double> w(M, 0.0);
  double intercept = 0.0;
  double best_alpha = std::numeric_limits<double>::quiet_NaN();
  int pred_space = 0;  // 0 = raw, 1 = prob

  // Native regression OOF extrapolation guard: for learned/ranked selectors (!bin && method_kind != 1 "mean"),
  // exclude any candidate family whose OOF predictions explode beyond [y_min - 1.5*span, y_max + 1.5*span]
  // (e.g. an unstable linear_tree or log1p family) whenever at least one well-behaved family remains.
  std::vector<size_t> active_cols;
  std::vector<double> X_active_buf;
  const double* X_sel = X_raw;
  int n_sel = n_families;
  if (!bin && M >= 2 && method_kind != 1) {
    bool has_pos_w = false;
    double y_min = 0.0, y_max = 0.0;
    for (int64_t i = 0; i < n_rows; ++i) {
      if (sample_weight != nullptr && sample_weight[i] <= 0.0) continue;
      if (!has_pos_w) {
        y_min = y_max = y[i];
        has_pos_w = true;
      } else {
        if (y[i] < y_min) y_min = y[i];
        if (y[i] > y_max) y_max = y[i];
      }
    }
    const double y_span = has_pos_w ? (y_max - y_min) : 0.0;
    if (y_span > 0.0) {
      const double safe_lo = y_min - 1.5 * y_span;
      const double safe_hi = y_max + 1.5 * y_span;
      std::vector<uint8_t> is_safe(M, 1);
      for (int64_t i = 0; i < n_rows; ++i) {
        if (sample_weight != nullptr && sample_weight[i] <= 0.0) continue;
        const double* row = X_raw + static_cast<size_t>(i) * M;
        for (size_t j = 0; j < M; ++j) {
          if (is_safe[j] && (row[j] < safe_lo || row[j] > safe_hi)) {
            is_safe[j] = 0;
          }
        }
      }
      for (size_t j = 0; j < M; ++j) {
        if (is_safe[j]) active_cols.push_back(j);
      }
      if (!active_cols.empty() && active_cols.size() < M) {
        const size_t M_s = active_cols.size();
        X_active_buf.resize(N * M_s);
        const int cp_threads = (n_rows >= 4096) ? nthreads : 1;
        #pragma omp parallel for num_threads(cp_threads) schedule(static)
        for (int64_t i = 0; i < n_rows; ++i) {
          const double* src = X_raw + static_cast<size_t>(i) * M;
          double* dst = X_active_buf.data() + static_cast<size_t>(i) * M_s;
          for (size_t k = 0; k < M_s; ++k) {
            dst[k] = src[active_cols[k]];
          }
        }
        X_sel = X_active_buf.data();
        n_sel = static_cast<int>(M_s);
      } else {
        active_cols.clear();
      }
    }
  }
  const size_t Ms = static_cast<size_t>(n_sel);
  std::vector<double> w_sel(Ms, 0.0);

  const auto compute_single_losses = [&]() -> std::vector<double> {
    std::vector<double> losses(Ms, 0.0);
    const int c_threads = std::min<int>(nthreads, n_sel);
    #pragma omp parallel for num_threads(c_threads) schedule(static)
    for (int j = 0; j < n_sel; ++j) {
      double sum_l = 0.0, sum_w = 0.0;
      for (int64_t i = 0; i < n_rows; ++i) {
        const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
        const double s = X_sel[static_cast<size_t>(i) * Ms + static_cast<size_t>(j)];
        if (bin) {
          const double yi = (y[i] > 0.0) ? 1.0 : 0.0;
          const double sp = (s > 0.0) ? (s + std::log1p(std::exp(-s))) : std::log1p(std::exp(s));
          sum_l += wi * (sp - yi * s);
        } else {
          const double diff = s - y[i];
          sum_l += wi * diff * diff;
        }
        sum_w += wi;
      }
      const double mean_l = (sum_w > 0.0) ? (sum_l / sum_w) : 0.0;
      losses[static_cast<size_t>(j)] = bin ? mean_l : std::sqrt(std::max(0.0, mean_l));
    }
    return losses;
  };

  static const double kDefaultRidgeAlphas[] = {0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0};
  static const double kDefaultLogisticAlphas[] = {0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0};

  if (method_kind == 0) {
    // best
    const auto sl = compute_single_losses();
    const size_t best_j = static_cast<size_t>(std::min_element(sl.begin(), sl.end()) - sl.begin());
    w_sel[best_j] = 1.0;
  } else if (method_kind == 1) {
    // mean
    std::fill(w_sel.begin(), w_sel.end(), 1.0 / static_cast<double>(Ms));
  } else if (method_kind == 2) {
    // prob_mean
    std::fill(w_sel.begin(), w_sel.end(), 1.0 / static_cast<double>(Ms));
    pred_space = 1;
  } else if (method_kind == 3) {
    // top_k
    const auto sl = compute_single_losses();
    const int k_use = std::max(1, std::min(top_k > 0 ? top_k : 5, n_sel));
    std::vector<size_t> order(Ms);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&sl](size_t a, size_t b) { return sl[a] < sl[b]; });
    for (int t = 0; t < k_use; ++t) {
      w_sel[order[static_cast<size_t>(t)]] = 1.0 / static_cast<double>(k_use);
    }
  } else if (method_kind >= 4 && method_kind <= 6) {
    // caruana / caruana_auc / caruana_pr_auc
    int c_metric = 0;
    if (method_kind == 5) {
      c_metric = 2;
    } else if (method_kind == 6) {
      c_metric = 3;
    } else {
      c_metric = bin ? 1 : 0;
    }
    double best_c = 0.0;
    Falcata::FitCaruanaGreedy(X_sel, y, sample_weight, n_rows, n_sel, c_metric,
                              caruana_steps > 0 ? caruana_steps : 50, /*init_top_k=*/0,
                              num_threads, w_sel.data(), &best_c);
  } else if (method_kind == 7 || method_kind == 8) {
    // nn_ridge / nn_ridge_simplex
    const bool simplex = (method_kind == 8);
    const double* a_ptr = (alphas != nullptr && num_alphas > 0) ? alphas : kDefaultRidgeAlphas;
    const int a_cnt = (alphas != nullptr && num_alphas > 0) ? num_alphas : 8;
    const bool use_intercept = (fit_intercept != 0) && !(bin && simplex);
    std::vector<double> X_prob, y_bin;
    const double* X_fit = X_sel;
    const double* y_fit = y;
    int eval_space = 0;
    if (bin) {
      pred_space = 1;
      eval_space = 1;
      X_prob.resize(N * Ms);
      y_bin.resize(N);
      const int p_threads = (n_rows >= 4096) ? nthreads : 1;
      #pragma omp parallel for num_threads(p_threads) schedule(static)
      for (int64_t i = 0; i < n_rows; ++i) {
        y_bin[static_cast<size_t>(i)] = (y[i] > 0.0) ? 1.0 : 0.0;
        const double* src = X_sel + static_cast<size_t>(i) * Ms;
        double* dst = X_prob.data() + static_cast<size_t>(i) * Ms;
        for (size_t j = 0; j < Ms; ++j) {
          const double z = src[j];
          dst[j] = (z >= 0.0) ? (1.0 / (1.0 + std::exp(-z))) : (std::exp(z) / (1.0 + std::exp(z)));
        }
      }
      X_fit = X_prob.data();
      y_fit = y_bin.data();
    }
    double cv_loss = 0.0;
    Falcata::SelectEnsembleWeightsCV(
        X_fit, y_fit, sample_weight, fold_ids, n_rows, n_sel,
        simplex ? 1 : 0, eval_space, a_ptr, a_cnt, use_intercept,
        /*max_iter=*/2000, /*tol=*/1e-10, num_threads,
        w_sel.data(), &intercept, &best_alpha, &cv_loss);
  } else if (method_kind == 9 || method_kind == 10) {
    // nn_logistic (9) / nn_logistic_simplex (10)
    const bool simplex = (method_kind == 10);
    const double* a_ptr = (alphas != nullptr && num_alphas > 0) ? alphas : kDefaultLogisticAlphas;
    const int a_cnt = (alphas != nullptr && num_alphas > 0) ? num_alphas : 7;
    double cv_loss = 0.0;
    Falcata::SelectEnsembleWeightsCV(
        X_sel, y, sample_weight, fold_ids, n_rows, n_sel,
        simplex ? 3 : 2, /*eval_space=*/2, a_ptr, a_cnt, fit_intercept != 0,
        /*max_iter=*/500, /*tol=*/1e-8, num_threads,
        w_sel.data(), &intercept, &best_alpha, &cv_loss);
  } else if (method_kind == 11 || method_kind == 12) {
    // caruana_pr_auc_calibrated (11) / caruana_auc_calibrated (12):
    // Caruana greedy ranking optimization + monotonic 2-D Platt calibration folded directly into (w, intercept),
    // preserving exact PR-AUC / ROC-AUC of caruana_pr_auc / caruana_auc while calibrating LogLoss.
    const int c_metric = (method_kind == 11) ? 3 : 2;
    const bool align_bias = (fit_intercept != 0);
    double best_c = 0.0;
    Falcata::FitCaruanaGreedy(X_sel, y, sample_weight, n_rows, n_sel, c_metric,
                              caruana_steps > 0 ? caruana_steps : 50, /*init_top_k=*/0,
                              num_threads, w_sel.data(), &best_c);
    std::vector<double> z_raw(N, 0.0);
    const int p_threads = (n_rows >= 4096) ? nthreads : 1;
    #pragma omp parallel for num_threads(p_threads) schedule(static)
    for (int64_t i = 0; i < n_rows; ++i) {
      const double* row = X_sel + static_cast<size_t>(i) * Ms;
      double acc = 0.0;
      for (size_t j = 0; j < Ms; ++j) {
        if (w_sel[j] != 0.0) acc += row[j] * w_sel[j];
      }
      z_raw[static_cast<size_t>(i)] = acc;
    }
    double platt_scale = 1.0, platt_bias = 0.0;
    Falcata::detail::FitPlattCalibration(z_raw.data(), y, sample_weight, n_rows, num_threads,
                                         &platt_scale, &platt_bias, align_bias);
    for (size_t j = 0; j < Ms; ++j) {
      w_sel[j] *= platt_scale;
    }
    intercept = align_bias ? platt_bias : 0.0;
  } else {
    // pr_auc_blend (13) / auc_blend (14) / roc_auc_optimal (15): leak-free nested-CV + fold-bagged
    // binary ranking blend compiled into one flat calibrated Booster.
    const int blend_mode = method_kind - 13;  // 0=pr_auc_blend, 1=auc_blend, 2=roc_auc_optimal
    const double* a_ptr = (alphas != nullptr && num_alphas > 0) ? alphas : kDefaultLogisticAlphas;
    const int a_cnt = (alphas != nullptr && num_alphas > 0) ? num_alphas : 7;
    Falcata::SelectBinaryRankBlendCV(
        X_sel, y, sample_weight, fold_ids, n_rows, n_sel, blend_mode,
        a_ptr, a_cnt, caruana_steps, fit_intercept != 0, num_threads,
        w_sel.data(), &intercept, &best_alpha);
  }

  // Scatter active-family weights back into full [0..M) vector (extrapolating families stay strictly 0.0).
  if (active_cols.empty()) {
    w = std::move(w_sel);
  } else {
    for (size_t k = 0; k < active_cols.size(); ++k) {
      w[active_cols[k]] = w_sel[k];
    }
  }

  // Compute combined OOF predictions ONCE in parallel for both OOF loss and optional threshold optimization.
  std::vector<double> oof_comb(N, 0.0);
  std::vector<double> oof_probs;
  const bool need_probs = bin && (threshold_metric >= 0 && out_threshold_stats != nullptr);
  if (need_probs) {
    oof_probs.resize(N, 0.0);
  }
  double sum_loss = 0.0;
  double sum_w_eval = 0.0;
  {
    const int e_threads = (n_rows >= 4096) ? nthreads : 1;
    std::vector<double> tl(static_cast<size_t>(e_threads), 0.0);
    std::vector<double> tw(static_cast<size_t>(e_threads), 0.0);
    #pragma omp parallel num_threads(e_threads)
    {
      const int tid = omp_get_thread_num();
      double ll = 0.0, lw = 0.0;
      #pragma omp for schedule(static)
      for (int64_t i = 0; i < n_rows; ++i) {
        const double* row = X_raw + static_cast<size_t>(i) * M;
        double acc = intercept;
        if (pred_space == 1) {
          for (size_t j = 0; j < M; ++j) {
            if (w[j] == 0.0) continue;
            const double z = row[j];
            const double pj = (z >= 0.0) ? (1.0 / (1.0 + std::exp(-z))) : (std::exp(z) / (1.0 + std::exp(z)));
            acc += pj * w[j];
          }
          const double p = std::min(1.0 - 1e-15, std::max(1e-15, acc));
          oof_comb[static_cast<size_t>(i)] = p;
          if (need_probs) oof_probs[static_cast<size_t>(i)] = p;
          const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
          const double yi = (y[i] > 0.0) ? 1.0 : 0.0;
          ll += wi * (-(yi * std::log(p) + (1.0 - yi) * std::log(1.0 - p)));
          lw += wi;
        } else {
          for (size_t j = 0; j < M; ++j) {
            if (w[j] != 0.0) acc += row[j] * w[j];
          }
          oof_comb[static_cast<size_t>(i)] = acc;
          const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
          if (bin) {
            const double yi = (y[i] > 0.0) ? 1.0 : 0.0;
            const double sp = (acc >= 0.0) ? (acc + std::log1p(std::exp(-acc))) : std::log1p(std::exp(acc));
            ll += wi * (sp - yi * acc);
            if (need_probs) {
              oof_probs[static_cast<size_t>(i)] =
                  (acc >= 0.0) ? (1.0 / (1.0 + std::exp(-acc))) : (std::exp(acc) / (1.0 + std::exp(acc)));
            }
          } else {
            const double diff = acc - y[i];
            ll += wi * diff * diff;
          }
          lw += wi;
        }
      }
      tl[static_cast<size_t>(tid)] = ll;
      tw[static_cast<size_t>(tid)] = lw;
    }
    for (int t = 0; t < e_threads; ++t) {
      sum_loss += tl[static_cast<size_t>(t)];
      sum_w_eval += tw[static_cast<size_t>(t)];
    }
  }
  const double mean_oof = (sum_w_eval > 0.0) ? (sum_loss / sum_w_eval) : 0.0;
  const double oof_metric = bin ? mean_oof : std::sqrt(std::max(0.0, mean_oof));

  if (need_probs) {
    Falcata::OptimizeBinaryThreshold(
        oof_probs.data(), y, sample_weight, n_rows, threshold_metric, threshold_beta,
        out_threshold_stats + 0, out_threshold_stats + 1, out_threshold_stats + 2, out_threshold_stats + 3);
  }

  // Optional single-launch pruned Booster compilation (raw additive space only).
  if (out_merged_booster != nullptr) {
    *out_merged_booster = nullptr;
    if (pred_space == 0 && num_members > 0) {
      if (member_handles == nullptr || member_family_ids == nullptr) {
        Log::Fatal("FLC_EnsembleSelectAndMerge: member_handles and member_family_ids must be non-NULL when "
                   "num_members (%d) > 0 and out_merged_booster is requested.", num_members);
      }
      std::vector<int> fam_counts(M, 0);
      for (int m = 0; m < num_members; ++m) {
        const int fid = member_family_ids[m];
        if (fid < 0 || fid >= n_families) {
          Log::Fatal("FLC_EnsembleSelectAndMerge: member_family_ids[%d]=%d out of range [0, %d)",
                     m, fid, n_families);
        }
        ++fam_counts[static_cast<size_t>(fid)];
      }
      std::vector<const Falcata::GBDT*> kept_gbdts;
      std::vector<double> kept_weights;
      std::vector<int> kept_niters;
      kept_gbdts.reserve(static_cast<size_t>(num_members));
      kept_weights.reserve(static_cast<size_t>(num_members));
      if (member_num_iterations != nullptr) {
        kept_niters.reserve(static_cast<size_t>(num_members));
      }
      for (int m = 0; m < num_members; ++m) {
        const int fid = member_family_ids[m];
        const double wf = w[static_cast<size_t>(fid)];
        if (wf == 0.0) continue;
        CHECK_NOTNULL(member_handles[m]);
        const Booster* b = reinterpret_cast<const Booster*>(member_handles[m]);
        const Falcata::GBDT* g = dynamic_cast<const Falcata::GBDT*>(b->GetBoosting());
        CHECK_NOTNULL(g);
        kept_gbdts.push_back(g);
        kept_weights.push_back(wf / static_cast<double>(fam_counts[static_cast<size_t>(fid)]));
        if (member_num_iterations != nullptr) {
          kept_niters.push_back(member_num_iterations[m]);
        }
      }
      const double folded_intercept = (bin && sig_scale != 1.0) ? (intercept / sig_scale) : intercept;
      if (kept_gbdts.empty()) {
        // Intercept-only constant Booster using first member as schema template.
        CHECK_NOTNULL(member_handles[0]);
        const Booster* b0 = reinterpret_cast<const Booster*>(member_handles[0]);
        const Falcata::GBDT* g0 = dynamic_cast<const Falcata::GBDT*>(b0->GetBoosting());
        CHECK_NOTNULL(g0);
        kept_gbdts.push_back(g0);
        kept_weights.push_back(0.0);
        kept_niters.clear();
      }
      std::unique_ptr<Falcata::GBDT> merged =
          Falcata::GBDT::BuildMergedEnsemble(kept_gbdts, kept_weights, /*strided_members=*/false, kept_niters,
                                             folded_intercept);
      auto out = std::unique_ptr<Booster>(new Booster(std::move(merged)));
      *out_merged_booster = out.release();
    }
  }

  for (size_t j = 0; j < M; ++j) {
    out_weights[j] = w[j];
  }
  if (out_intercept != nullptr) *out_intercept = intercept;
  if (out_best_alpha != nullptr) *out_best_alpha = best_alpha;
  if (out_oof_loss != nullptr) *out_oof_loss = oof_metric;
  if (out_pred_space != nullptr) *out_pred_space = pred_space;
  API_END();
}

int FLC_BoosterCreateCompositeAdditive(BoosterHandle primary_handle,
                                       BoosterHandle secondary_handle,
                                       int has_clip_bounds,
                                       double clip_lo,
                                       double clip_hi,
                                       double fallback_intercept,
                                       const char* objective_str,
                                       BoosterHandle* out_handle) {
  API_BEGIN();
  CHECK_NOTNULL(secondary_handle);
  CHECK_NOTNULL(out_handle);
  *out_handle = nullptr;
  std::unique_ptr<Falcata::Booster> primary_snap;
  const Falcata::GBDT* primary_gbdt = nullptr;
  if (primary_handle != nullptr) {
    const auto* pb = reinterpret_cast<const Falcata::Booster*>(primary_handle);
    primary_snap = pb->Clone(0, -1);
    primary_gbdt = dynamic_cast<const Falcata::GBDT*>(primary_snap->GetBoosting());
    if (primary_gbdt == nullptr) {
      Log::Fatal("FLC_BoosterCreateCompositeAdditive: primary_handle must wrap a GBDT Booster");
    }
  }
  const auto* sb = reinterpret_cast<const Falcata::Booster*>(secondary_handle);
  std::unique_ptr<Falcata::Booster> secondary_snap = sb->Clone(0, -1);
  const Falcata::GBDT* secondary_gbdt = dynamic_cast<const Falcata::GBDT*>(secondary_snap->GetBoosting());
  if (secondary_gbdt == nullptr) {
    Log::Fatal("FLC_BoosterCreateCompositeAdditive: secondary_handle must wrap a GBDT Booster");
  }
  const std::string obj = (objective_str != nullptr) ? std::string(objective_str) : std::string();
  std::unique_ptr<Falcata::CompositeBoosting> comp = Falcata::CompositeBoosting::CreateAdditive(
      primary_gbdt, secondary_gbdt, has_clip_bounds != 0, clip_lo, clip_hi, fallback_intercept, obj);
  auto out = std::unique_ptr<Falcata::Booster>(new Falcata::Booster(std::move(comp)));
  *out_handle = out.release();
  API_END();
}

int FLC_BoosterCreateCompositeL2Stack(BoosterHandle l1_strided_handle,
                                      BoosterHandle l2_residual_handle,
                                      const double* weights,
                                      int num_weights,
                                      double intercept,
                                      double sig_scale,
                                      const int32_t* top_col_indices,
                                      int num_top_cols,
                                      const char* objective_str,
                                      BoosterHandle* out_handle) {
  API_BEGIN();
  CHECK_NOTNULL(l1_strided_handle);
  CHECK_NOTNULL(l2_residual_handle);
  CHECK_NOTNULL(out_handle);
  *out_handle = nullptr;
  if (num_weights <= 0) {
    Log::Fatal("FLC_BoosterCreateCompositeL2Stack: num_weights (%d) must be > 0", num_weights);
  }
  CHECK_NOTNULL(weights);
  if (num_top_cols < 0) {
    Log::Fatal("FLC_BoosterCreateCompositeL2Stack: num_top_cols (%d) must be >= 0", num_top_cols);
  }
  if (num_top_cols > 0) CHECK_NOTNULL(top_col_indices);
  const auto* l1_b = reinterpret_cast<const Falcata::Booster*>(l1_strided_handle);
  const auto* l2_b = reinterpret_cast<const Falcata::Booster*>(l2_residual_handle);
  std::unique_ptr<Falcata::Booster> l1_snap = l1_b->Clone(0, -1);
  std::unique_ptr<Falcata::Booster> l2_snap = l2_b->Clone(0, -1);
  const Falcata::GBDT* l1_gbdt = dynamic_cast<const Falcata::GBDT*>(l1_snap->GetBoosting());
  const Falcata::GBDT* l2_gbdt = dynamic_cast<const Falcata::GBDT*>(l2_snap->GetBoosting());
  if (l1_gbdt == nullptr || l2_gbdt == nullptr) {
    Log::Fatal("FLC_BoosterCreateCompositeL2Stack: l1_strided_handle and l2_residual_handle must wrap GBDT Boosters");
  }
  std::vector<double> w_vec(weights, weights + num_weights);
  std::vector<int32_t> top_vec;
  if (num_top_cols > 0) {
    top_vec.assign(top_col_indices, top_col_indices + num_top_cols);
  }
  const std::string obj = (objective_str != nullptr) ? std::string(objective_str) : std::string();
  std::unique_ptr<Falcata::CompositeBoosting> comp = Falcata::CompositeBoosting::CreateL2Stack(
      l1_gbdt, l2_gbdt, w_vec, intercept, sig_scale, top_vec, obj);
  auto out = std::unique_ptr<Falcata::Booster>(new Falcata::Booster(std::move(comp)));
  *out_handle = out.release();
  API_END();
}

int FLC_BoosterIsComposite(BoosterHandle handle, int* out_is_composite, int* out_kind) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  const auto* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const auto* comp = dynamic_cast<const Falcata::CompositeBoosting*>(ref->GetBoosting());
  if (out_is_composite != nullptr) *out_is_composite = (comp != nullptr) ? 1 : 0;
  if (out_kind != nullptr) *out_kind = (comp != nullptr) ? static_cast<int>(comp->kind()) : -1;
  API_END();
}

int FLC_BoosterInspectStructure(BoosterHandle handle,
                                int64_t* out_summary,
                                int32_t* out_per_tree_leaves,
                                int32_t max_trees) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_summary);
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const Falcata::GBDT* gbdt = dynamic_cast<const Falcata::GBDT*>(ref->GetBoosting());
  CHECK_NOTNULL(gbdt);
  Falcata::Compressor::InspectBoosterStructure(
      *gbdt, out_summary, out_per_tree_leaves, max_trees);
  API_END();
}

int FLC_BoosterExtractTreeSubset(BoosterHandle handle,
                                 const int32_t* tree_indices,
                                 int32_t num_indices,
                                 int average_output,
                                 BoosterHandle* out_booster) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(tree_indices);
  CHECK_NOTNULL(out_booster);
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const Falcata::GBDT* gbdt = dynamic_cast<const Falcata::GBDT*>(ref->GetBoosting());
  CHECK_NOTNULL(gbdt);
  std::unique_ptr<Falcata::GBDT> subset = Falcata::Compressor::ExtractTreeSubset(
      *gbdt, tree_indices, num_indices, average_output != 0);
  auto out = std::unique_ptr<Falcata::Booster>(new Falcata::Booster(std::move(subset)));
  *out_booster = out.release();
  API_END();
}

int FLC_BoosterConvertRawScores(BoosterHandle handle,
                                const double* raw_scores,
                                int64_t nrow,
                                int64_t num_iteration,
                                int num_threads,
                                double* out_scores) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(raw_scores);
  CHECK_NOTNULL(out_scores);
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const Falcata::GBDT* gbdt = dynamic_cast<const Falcata::GBDT*>(ref->GetBoosting());
  CHECK_NOTNULL(gbdt);
  Falcata::Compressor::ConvertRawScores(
      *gbdt, raw_scores, nrow, num_iteration, num_threads, out_scores);
  API_END();
}

int FLC_CompressBornAgain(BoosterHandle handle,
                          int mode,
                          int objective,
                          double decision_threshold,
                          double tolerance,
                          int64_t max_dp_states,
                          int64_t max_leaves,
                          double time_limit_s,
                          int fallback_to_heuristic,
                          int post_prune,
                          BoosterHandle* out_booster,
                          int64_t* out_stats_i64,
                          double* out_compress_time_s) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_booster);
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const Falcata::GBDT* gbdt = dynamic_cast<const Falcata::GBDT*>(ref->GetBoosting());
  CHECK_NOTNULL(gbdt);
  Falcata::Compressor::BornAgainConfig cfg;
  cfg.mode = (mode == 1)
                 ? Falcata::Compressor::BornAgainMode::kExact
                 : Falcata::Compressor::BornAgainMode::kSign;
  if (objective == 1) {
    cfg.objective = Falcata::Compressor::BornAgainObjective::kLeavesDepth;
  } else if (objective == 2) {
    cfg.objective = Falcata::Compressor::BornAgainObjective::kHeuristic;
  } else {
    cfg.objective = Falcata::Compressor::BornAgainObjective::kDepthLeaves;
  }
  cfg.decision_threshold = decision_threshold;
  cfg.tolerance = tolerance;
  cfg.max_dp_states = max_dp_states;
  cfg.max_leaves = max_leaves;
  cfg.time_limit_s = time_limit_s;
  cfg.fallback_to_heuristic = (fallback_to_heuristic != 0);
  cfg.post_prune = (post_prune != 0);

  Falcata::Compressor::BornAgainStats st;
  std::unique_ptr<Falcata::GBDT> compressed = Falcata::Compressor::CompressBornAgain(*gbdt, cfg, &st);
  auto out = std::unique_ptr<Falcata::Booster>(new Falcata::Booster(std::move(compressed)));
  *out_booster = out.release();
  if (out_stats_i64 != nullptr) {
    out_stats_i64[0] = st.original_num_trees;
    out_stats_i64[1] = st.original_num_nodes;
    out_stats_i64[2] = st.original_num_leaves;
    out_stats_i64[3] = st.original_max_depth;
    out_stats_i64[4] = st.compressed_num_nodes;
    out_stats_i64[5] = st.compressed_num_leaves;
    out_stats_i64[6] = st.compressed_max_depth;
    out_stats_i64[7] = st.active_features;
    out_stats_i64[8] = st.total_unique_thresholds;
    out_stats_i64[9] = st.dp_states_visited;
    out_stats_i64[10] = st.dp_cache_hits;
    out_stats_i64[11] = st.pruned_merges;
    out_stats_i64[12] = (st.exact_optimal ? 1 : 0) |
                        (st.lossless ? 2 : 0) |
                        (st.hit_budget ? 4 : 0);
  }
  if (out_compress_time_s != nullptr) {
    *out_compress_time_s = st.compress_time_s;
  }
  API_END();
}

int FLC_CompressAdd(BoosterHandle handle,
                    int mode,
                    int var_order,
                    double decision_threshold,
                    double leaf_precision,
                    int64_t max_nodes,
                    int eliminate_infeasible,
                    AddModelHandle* out_add,
                    int64_t* out_stats_i64,
                    double* out_compress_time_s) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_add);
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const Falcata::GBDT* gbdt = dynamic_cast<const Falcata::GBDT*>(ref->GetBoosting());
  CHECK_NOTNULL(gbdt);
  Falcata::Compressor::AddConfig cfg;
  cfg.mode = (mode == 1)
                 ? Falcata::Compressor::AddMode::kSign
                 : Falcata::Compressor::AddMode::kExact;
  if (var_order == 1) {
    cfg.var_order = Falcata::Compressor::AddVarOrder::kTopDown;
  } else if (var_order == 2) {
    cfg.var_order = Falcata::Compressor::AddVarOrder::kIndex;
  } else {
    cfg.var_order = Falcata::Compressor::AddVarOrder::kFrequency;
  }
  cfg.decision_threshold = decision_threshold;
  cfg.leaf_precision = leaf_precision;
  cfg.max_nodes = max_nodes;
  cfg.eliminate_infeasible = (eliminate_infeasible != 0);

  Falcata::Compressor::AddStats st;
  auto model = Falcata::Compressor::CompressAdd(*gbdt, cfg, &st);
  *out_add = model.release();
  if (out_stats_i64 != nullptr) {
    out_stats_i64[0] = st.original_num_trees;
    out_stats_i64[1] = st.original_num_nodes;
    out_stats_i64[2] = st.original_num_leaves;
    out_stats_i64[3] = st.original_max_depth;
    out_stats_i64[4] = st.num_dags;
    out_stats_i64[5] = st.dag_internal_nodes;
    out_stats_i64[6] = st.dag_terminal_nodes;
    out_stats_i64[7] = st.dag_max_depth;
    out_stats_i64[8] = st.active_features;
    out_stats_i64[9] = st.total_unique_predicates;
    out_stats_i64[10] = st.isomorphic_shares;
    out_stats_i64[11] = st.redundant_eliminated;
    out_stats_i64[12] = st.infeasible_eliminated;
    out_stats_i64[13] = st.early_sign_collapses;
    out_stats_i64[14] = st.memory_bytes;
  }
  if (out_compress_time_s != nullptr) {
    *out_compress_time_s = st.compress_time_s;
  }
  API_END();
}

int FLC_AddFree(AddModelHandle handle) {
  API_BEGIN();
  delete reinterpret_cast<Falcata::Compressor::AddModel*>(handle);
  API_END();
}

int FLC_AddPredictFloat32(AddModelHandle handle,
                          const float* data,
                          int64_t num_rows,
                          int num_cols,
                          int raw_score,
                          int num_threads,
                          double* out) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  reinterpret_cast<const Falcata::Compressor::AddModel*>(handle)->PredictFloat32(
      data, num_rows, num_cols, raw_score != 0, num_threads, out);
  API_END();
}

int FLC_AddPredictFloat64(AddModelHandle handle,
                          const double* data,
                          int64_t num_rows,
                          int num_cols,
                          int raw_score,
                          int num_threads,
                          double* out) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  reinterpret_cast<const Falcata::Compressor::AddModel*>(handle)->PredictFloat64(
      data, num_rows, num_cols, raw_score != 0, num_threads, out);
  API_END();
}

int FLC_AddSerializeOwned(AddModelHandle handle,
                          int64_t* out_len,
                          char** out_buf) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  CHECK_NOTNULL(out_buf);
  std::string bytes =
      reinterpret_cast<const Falcata::Compressor::AddModel*>(handle)->Serialize();
  std::unique_ptr<char[]> owned(new char[bytes.size()]);
  if (!bytes.empty()) {
    std::memcpy(owned.get(), bytes.data(), bytes.size());
  }
  *out_len = static_cast<int64_t>(bytes.size());
  *out_buf = owned.release();
  API_END();
}

int FLC_AddDeserialize(const char* data,
                       int64_t len,
                       AddModelHandle* out_add) {
  API_BEGIN();
  CHECK_NOTNULL(data);
  CHECK_NOTNULL(out_add);
  std::string bytes(data, static_cast<size_t>(len));
  auto model = Falcata::Compressor::AddModel::Deserialize(bytes);
  *out_add = model.release();
  API_END();
}

int FLC_CompressQuickScorer(BoosterHandle handle,
                            int variant,
                            int block_size,
                            QuickScorerHandle* out_qs,
                            int64_t* out_stats_i64,
                            double* out_compress_time_s) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_qs);
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const Falcata::GBDT* gbdt = dynamic_cast<const Falcata::GBDT*>(ref->GetBoosting());
  CHECK_NOTNULL(gbdt);
  Falcata::Compressor::QuickScorerConfig cfg;
  if (variant == 0) {
    cfg.variant = Falcata::Compressor::QuickScorerVariant::kQuickScorer;
  } else if (variant == 1) {
    cfg.variant = Falcata::Compressor::QuickScorerVariant::kVQuickScorer;
  } else {
    cfg.variant = Falcata::Compressor::QuickScorerVariant::kRapidScorer;
  }
  cfg.block_size = block_size;

  Falcata::Compressor::QuickScorerStats st;
  auto model = Falcata::Compressor::CompressQuickScorer(*gbdt, cfg, &st);
  *out_qs = model.release();
  if (out_stats_i64 != nullptr) {
    out_stats_i64[0] = st.original_num_trees;
    out_stats_i64[1] = st.original_num_nodes;
    out_stats_i64[2] = st.original_num_leaves;
    out_stats_i64[3] = st.original_max_depth;
    out_stats_i64[4] = st.num_blocks;
    out_stats_i64[5] = st.num_single_word_trees;
    out_stats_i64[6] = st.num_wide_trees;
    out_stats_i64[7] = st.active_features;
    out_stats_i64[8] = st.total_splits;
    out_stats_i64[9] = st.unique_thresholds;
    out_stats_i64[10] = st.total_mask_updates;
    out_stats_i64[11] = st.memory_bytes;
    out_stats_i64[12] = st.used_avx2 ? 1 : 0;
  }
  if (out_compress_time_s != nullptr) {
    *out_compress_time_s = st.compress_time_s;
  }
  API_END();
}

int FLC_QuickScorerFree(QuickScorerHandle handle) {
  API_BEGIN();
  delete reinterpret_cast<Falcata::Compressor::QuickScorerModel*>(handle);
  API_END();
}

int FLC_QuickScorerPredictFloat32(QuickScorerHandle handle,
                                  const float* data,
                                  int64_t num_rows,
                                  int num_cols,
                                  int raw_score,
                                  int num_threads,
                                  double* out) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  reinterpret_cast<const Falcata::Compressor::QuickScorerModel*>(handle)->PredictFloat32(
      data, num_rows, num_cols, raw_score != 0, num_threads, out);
  API_END();
}

int FLC_QuickScorerPredictFloat64(QuickScorerHandle handle,
                                  const double* data,
                                  int64_t num_rows,
                                  int num_cols,
                                  int raw_score,
                                  int num_threads,
                                  double* out) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  reinterpret_cast<const Falcata::Compressor::QuickScorerModel*>(handle)->PredictFloat64(
      data, num_rows, num_cols, raw_score != 0, num_threads, out);
  API_END();
}

int FLC_CompilerEmitCSourceOwned(BoosterHandle handle,
                                 int64_t* out_len,
                                 char** out_buf,
                                 int64_t* out_stats_i64,
                                 double* out_emit_time_s) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  CHECK_NOTNULL(out_buf);
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const Falcata::GBDT* gbdt = dynamic_cast<const Falcata::GBDT*>(ref->GetBoosting());
  CHECK_NOTNULL(gbdt);
  Falcata::Compressor::CodegenStats st;
  std::string src = Falcata::Compressor::EmitTreeliteCSource(*gbdt, &st);
  std::unique_ptr<char[]> owned(new char[src.size()]);
  if (!src.empty()) {
    std::memcpy(owned.get(), src.data(), src.size());
  }
  *out_len = static_cast<int64_t>(src.size());
  *out_buf = owned.release();
  if (out_stats_i64 != nullptr) {
    out_stats_i64[0] = st.original_num_trees;
    out_stats_i64[1] = st.original_num_nodes;
    out_stats_i64[2] = st.original_num_leaves;
    out_stats_i64[3] = st.original_max_depth;
    out_stats_i64[4] = st.num_features;
    out_stats_i64[5] = st.source_bytes;
  }
  if (out_emit_time_s != nullptr) {
    *out_emit_time_s = st.emit_time_s;
  }
  API_END();
}

int FLC_CompilerEmitLlvmIrOwned(BoosterHandle handle,
                                int64_t* out_len,
                                char** out_buf,
                                int64_t* out_stats_i64,
                                double* out_emit_time_s) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  CHECK_NOTNULL(out_buf);
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const Falcata::GBDT* gbdt = dynamic_cast<const Falcata::GBDT*>(ref->GetBoosting());
  CHECK_NOTNULL(gbdt);
  Falcata::Compressor::CodegenStats st;
  std::string ir = Falcata::Compressor::EmitLleavesLlvmIr(*gbdt, &st);
  std::unique_ptr<char[]> owned(new char[ir.size()]);
  if (!ir.empty()) {
    std::memcpy(owned.get(), ir.data(), ir.size());
  }
  *out_len = static_cast<int64_t>(ir.size());
  *out_buf = owned.release();
  if (out_stats_i64 != nullptr) {
    out_stats_i64[0] = st.original_num_trees;
    out_stats_i64[1] = st.original_num_nodes;
    out_stats_i64[2] = st.original_num_leaves;
    out_stats_i64[3] = st.original_max_depth;
    out_stats_i64[4] = st.num_features;
    out_stats_i64[5] = st.source_bytes;
  }
  if (out_emit_time_s != nullptr) {
    *out_emit_time_s = st.emit_time_s;
  }
  API_END();
}

int FLC_CompilerRunLlvmRangeParallel(void* fn_ptr,
                                     const float* data,
                                     int64_t num_rows,
                                     int num_cols,
                                     int raw_score,
                                     int num_threads,
                                     double* out) {
  API_BEGIN();
  CHECK_NOTNULL(fn_ptr);
  Falcata::Compressor::RunLlvmRangeParallel(
      fn_ptr, data, num_rows, num_cols, raw_score, num_threads, out);
  API_END();
}

int FLC_CompilerExtractHummingbirdOwned(BoosterHandle handle,
                                        int max_leaves_per_block,
                                        int64_t* out_len,
                                        char** out_buf,
                                        int64_t* out_stats_i64,
                                        double* out_emit_time_s) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  CHECK_NOTNULL(out_buf);
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const Falcata::GBDT* gbdt = dynamic_cast<const Falcata::GBDT*>(ref->GetBoosting());
  CHECK_NOTNULL(gbdt);
  auto hb = Falcata::Compressor::ExtractHummingbirdGemm(*gbdt, max_leaves_per_block);

  std::string buf;
  auto write_pod = [&](const auto& v) {
    buf.append(reinterpret_cast<const char*>(&v), sizeof(v));
  };
  const int32_t nf = hb.num_features;
  const int32_t nb = static_cast<int32_t>(hb.blocks.size());
  write_pod(nf);
  write_pod(nb);
  write_pod(hb.output_transform_kind);
  write_pod(hb.average_divisor);
  write_pod(hb.constant_bias);
  write_pod(hb.output_transform_param);
  for (const auto& blk : hb.blocks) {
    const int32_t nt = blk.num_trees;
    const int32_t ni = blk.num_internal;
    const int32_t nl = blk.num_leaves;
    write_pod(nt);
    write_pod(ni);
    write_pod(nl);
    if (ni > 0) {
      buf.append(reinterpret_cast<const char*>(blk.feat_idx.data()),
                 static_cast<size_t>(ni) * sizeof(int32_t));
      buf.append(reinterpret_cast<const char*>(blk.thresholds.data()),
                 static_cast<size_t>(ni) * sizeof(float));
      buf.append(reinterpret_cast<const char*>(blk.default_left.data()),
                 static_cast<size_t>(ni) * sizeof(uint8_t));
      buf.append(reinterpret_cast<const char*>(blk.c_matrix.data()),
                 blk.c_matrix.size() * sizeof(float));
    }
    if (nl > 0) {
      buf.append(reinterpret_cast<const char*>(blk.d_bias.data()),
                 static_cast<size_t>(nl) * sizeof(float));
      buf.append(reinterpret_cast<const char*>(blk.leaf_values.data()),
                 static_cast<size_t>(nl) * sizeof(double));
    }
  }

  std::unique_ptr<char[]> owned(new char[buf.size()]);
  if (!buf.empty()) {
    std::memcpy(owned.get(), buf.data(), buf.size());
  }
  *out_len = static_cast<int64_t>(buf.size());
  *out_buf = owned.release();
  if (out_stats_i64 != nullptr) {
    out_stats_i64[0] = hb.stats.original_num_trees;
    out_stats_i64[1] = hb.stats.original_num_nodes;
    out_stats_i64[2] = hb.stats.original_num_leaves;
    out_stats_i64[3] = hb.stats.original_max_depth;
    out_stats_i64[4] = hb.stats.num_features;
    out_stats_i64[5] = static_cast<int64_t>(buf.size());
  }
  if (out_emit_time_s != nullptr) {
    *out_emit_time_s = hb.stats.emit_time_s;
  }
  API_END();
}

int FLC_CompileFilGpu(BoosterHandle handle,
                      FilModelHandle* out_fil,
                      int64_t* out_stats_i64,
                      double* out_compress_time_s) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_fil);
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const Falcata::GBDT* gbdt = dynamic_cast<const Falcata::GBDT*>(ref->GetBoosting());
  CHECK_NOTNULL(gbdt);
  Falcata::Compressor::FilStats st;
  auto model = Falcata::Compressor::CompileFilGpu(*gbdt, &st);
  *out_fil = model.release();
  if (out_stats_i64 != nullptr) {
    out_stats_i64[0] = st.original_num_trees;
    out_stats_i64[1] = st.original_num_nodes;
    out_stats_i64[2] = st.original_num_leaves;
    out_stats_i64[3] = st.original_max_depth;
    out_stats_i64[4] = st.num_features;
    out_stats_i64[5] = st.gpu_bytes;
  }
  if (out_compress_time_s != nullptr) {
    *out_compress_time_s = st.compress_time_s;
  }
  API_END();
}

int FLC_FilGpuFree(FilModelHandle handle) {
  API_BEGIN();
  delete reinterpret_cast<Falcata::Compressor::FilGpuModel*>(handle);
  API_END();
}

int FLC_FilGpuPredictFloat32(FilModelHandle handle,
                             const float* data,
                             int64_t num_rows,
                             int num_cols,
                             int raw_score,
                             double* out) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  reinterpret_cast<const Falcata::Compressor::FilGpuModel*>(handle)->PredictFloat32(
      data, num_rows, num_cols, raw_score != 0, out);
  API_END();
}

int FLC_FilGpuBenchmarkDeviceMs(FilModelHandle handle,
                                const float* data,
                                int64_t num_rows,
                                int num_cols,
                                int raw_score,
                                int repeats,
                                double* out,
                                double* out_kernel_ms) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_kernel_ms);
  *out_kernel_ms =
      reinterpret_cast<const Falcata::Compressor::FilGpuModel*>(handle)->BenchmarkDeviceKernelMs(
          data, num_rows, num_cols, raw_score != 0, repeats, out);
  API_END();
}

int FLC_CompressLosslessEncodingOwned(BoosterHandle handle,
                                      int use_interval_narrowing,
                                      int use_depth_conditioning,
                                      int64_t* out_len,
                                      char** out_buf,
                                      int64_t* out_stats_i64,
                                      double* out_compress_time_s) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  CHECK_NOTNULL(out_buf);
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const Falcata::GBDT* gbdt = dynamic_cast<const Falcata::GBDT*>(ref->GetBoosting());
  CHECK_NOTNULL(gbdt);
  Falcata::Compressor::LosslessEncodingConfig cfg;
  cfg.use_interval_narrowing = (use_interval_narrowing != 0);
  cfg.use_depth_conditioning = (use_depth_conditioning != 0);

  Falcata::Compressor::LosslessEncodingStats st;
  std::string payload = Falcata::Compressor::CompressLosslessEncoding(*gbdt, cfg, &st);
  std::unique_ptr<char[]> owned(new char[payload.size()]);
  if (!payload.empty()) {
    std::memcpy(owned.get(), payload.data(), payload.size());
  }
  *out_len = static_cast<int64_t>(payload.size());
  *out_buf = owned.release();
  if (out_stats_i64 != nullptr) {
    out_stats_i64[0] = st.original_num_trees;
    out_stats_i64[1] = st.original_num_nodes;
    out_stats_i64[2] = st.original_num_leaves;
    out_stats_i64[3] = st.original_max_depth;
    out_stats_i64[4] = st.meta_bytes;
    out_stats_i64[5] = st.topology_bytes;
    out_stats_i64[6] = st.feature_bytes;
    out_stats_i64[7] = st.decision_bytes;
    out_stats_i64[8] = st.threshold_dict_bytes;
    out_stats_i64[9] = st.threshold_idx_bytes;
    out_stats_i64[10] = st.leaf_bytes;
    out_stats_i64[11] = st.total_compressed_bytes;
    out_stats_i64[12] = st.unique_thresholds;
    out_stats_i64[13] = (st.unique_leaves << 1) | (st.used_leaf_dict ? 1 : 0);
  }
  if (out_compress_time_s != nullptr) {
    *out_compress_time_s = st.compress_time_s;
  }
  API_END();
}

int FLC_DecompressLosslessEncoding(const char* data,
                                   int64_t len,
                                   BoosterHandle* out_booster,
                                   double* out_decompress_time_s) {
  API_BEGIN();
  CHECK_NOTNULL(data);
  CHECK_NOTNULL(out_booster);
  std::string payload(data, static_cast<size_t>(len));
  double dt = 0.0;
  std::unique_ptr<Falcata::GBDT> gbdt =
      Falcata::Compressor::DecompressLosslessEncoding(payload, &dt);
  auto out = std::unique_ptr<Falcata::Booster>(new Falcata::Booster(std::move(gbdt)));
  *out_booster = out.release();
  if (out_decompress_time_s != nullptr) {
    *out_decompress_time_s = dt;
  }
  API_END();
}

int FLC_CompressAuto(BoosterHandle handle,
                     int mode,
                     int goal,
                     int device_policy,
                     int sign_only,
                     int target_threads,
                     int allow_aot,
                     int hybrid_leaf_cutoff,
                     int gpu_backend,
                     int eager_gpu,
                     double time_budget_s,
                     double parity_atol,
                     const float* cal_data,
                     int64_t cal_rows,
                     int32_t cal_cols,
                     AutoModelHandle* out_auto,
                     double* out_compress_time_s) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_auto);
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  Falcata::Compressor::AutoConfig cfg;
  cfg.mode = static_cast<Falcata::Compressor::AutoMode>(mode);
  cfg.goal = static_cast<Falcata::Compressor::AutoGoal>(goal);
  cfg.device_policy = static_cast<Falcata::Compressor::AutoDevicePolicy>(device_policy);
  cfg.sign_only = (sign_only != 0);
  cfg.target_threads = target_threads;
  cfg.allow_aot = allow_aot;
  cfg.hybrid_leaf_cutoff = hybrid_leaf_cutoff;
  cfg.gpu_backend = static_cast<Falcata::Compressor::AutoGpuBackend>(gpu_backend);
  cfg.eager_gpu = (eager_gpu != 0);
  cfg.time_budget_s = time_budget_s;
  cfg.parity_atol = parity_atol;
  cfg.cal_data = cal_data;
  cfg.cal_rows = cal_rows;
  cfg.cal_cols = cal_cols;
  auto model = Falcata::Compressor::CompressAuto(*ref, cfg, out_compress_time_s);
  *out_auto = model.release();
  API_END();
}

int FLC_AutoFree(AutoModelHandle handle) {
  API_BEGIN();
  delete reinterpret_cast<Falcata::Compressor::AutoCompressorModel*>(handle);
  API_END();
}

int FLC_AutoPredictFloat32(AutoModelHandle handle,
                           const float* data,
                           int64_t num_rows,
                           int32_t num_cols,
                           int raw_score,
                           int num_threads,
                           int device_override,
                           int data_on_device,
                           int* out_used_device,
                           int64_t* out_len,
                           double* out) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  reinterpret_cast<const Falcata::Compressor::AutoCompressorModel*>(handle)->PredictFloat32(
      data, num_rows, num_cols, raw_score != 0, num_threads, device_override,
      data_on_device != 0, out_used_device, out_len, out);
  API_END();
}

int FLC_AutoPredictFloat64(AutoModelHandle handle,
                           const double* data,
                           int64_t num_rows,
                           int32_t num_cols,
                           int raw_score,
                           int num_threads,
                           int device_override,
                           int data_on_device,
                           int* out_used_device,
                           int64_t* out_len,
                           double* out) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  reinterpret_cast<const Falcata::Compressor::AutoCompressorModel*>(handle)->PredictFloat64(
      data, num_rows, num_cols, raw_score != 0, num_threads, device_override,
      data_on_device != 0, out_used_device, out_len, out);
  API_END();
}

int FLC_AutoGetPlanJsonOwned(AutoModelHandle handle,
                             int64_t* out_len,
                             char** out_buf) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  CHECK_NOTNULL(out_buf);
  std::string js =
      reinterpret_cast<const Falcata::Compressor::AutoCompressorModel*>(handle)->GetPlanJson();
  std::unique_ptr<char[]> owned(new char[js.size()]);
  if (!js.empty()) {
    std::memcpy(owned.get(), js.data(), js.size());
  }
  *out_len = static_cast<int64_t>(js.size());
  *out_buf = owned.release();
  API_END();
}

int FLC_AutoGetBooster(AutoModelHandle handle,
                       BoosterHandle* out_booster) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_booster);
  auto bst =
      reinterpret_cast<const Falcata::Compressor::AutoCompressorModel*>(handle)->CloneBooster();
  *out_booster = bst.release();
  API_END();
}

int FLC_AutoSerializeOwned(AutoModelHandle handle,
                           int64_t* out_len,
                           char** out_buf) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  CHECK_NOTNULL(out_buf);
  std::string bytes =
      reinterpret_cast<const Falcata::Compressor::AutoCompressorModel*>(handle)->Serialize();
  std::unique_ptr<char[]> owned(new char[bytes.size()]);
  if (!bytes.empty()) {
    std::memcpy(owned.get(), bytes.data(), bytes.size());
  }
  *out_len = static_cast<int64_t>(bytes.size());
  *out_buf = owned.release();
  API_END();
}

int FLC_AutoDeserialize(const char* data,
                        int64_t len,
                        int eager_gpu,
                        AutoModelHandle* out_auto) {
  API_BEGIN();
  CHECK_NOTNULL(data);
  CHECK_NOTNULL(out_auto);
  std::string bytes(data, static_cast<size_t>(len));
  auto model = Falcata::Compressor::AutoCompressorModel::Deserialize(bytes, eager_gpu != 0);
  *out_auto = model.release();
  API_END();
}
