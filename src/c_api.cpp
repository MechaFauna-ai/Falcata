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


#include "boosting/composite_boosting.hpp"
#include "boosting/gbdt.h"
#include "c_api_booster_internal.hpp"
#include "c_api_internal.hpp"
#include "objective/ordinal_cdf_objective.hpp"
#include "treelearner/serial_vector_leaf.hpp"

namespace Falcata {

Booster::Booster(const char* filename) {
  boosting_.reset(Boosting::CreateBoosting("gbdt", filename, std::string("cpu"), 0));
}

Booster::Booster(std::unique_ptr<Boosting> boosting)
    : boosting_(std::move(boosting)) {}

std::unique_ptr<Booster> Booster::Clone(int start_iteration, int num_iteration) const {
  SHARED_LOCK(mutex_)
  const ScopedOmpNumThreads omp_guard(config_.num_threads);
  std::unique_ptr<Booster> cloned(
      new Booster(boosting_->Clone(start_iteration, num_iteration)));
  cloned->config_.num_threads = config_.num_threads;
  return cloned;
}

Booster::Booster(const Dataset* train_data,
        const char* parameters, const Booster* init_model, bool continued_from_init_score) {
  auto param = Config::Str2Map(parameters);
  config_.Set(param);
  CheckDistributedLinearTree();
  const ScopedOmpNumThreads omp_guard(config_.num_threads);
  // create boosting
  if (config_.input_model.size() > 0) {
    Log::Warning("Continued train from model is not supported for c_api,\n"
                 "please use continued train with input score");
  }

  boosting_.reset(Boosting::CreateBoosting(config_.boosting, nullptr, config_.device_type, config_.num_gpu));

  train_data_ = train_data;
  train_data_num_total_features_ = train_data_->num_total_features();
  train_data_field_version_ = train_data_->field_version();
  train_data_target_version_ = train_data_->target_version();
  if (init_model != nullptr) {
    SHARED_LOCK(init_model->mutex_)
    AdoptOrdinalThresholds(&config_, *init_model->boosting_);
    if (config_.rf_breiman_leaves_from_auto && init_model->boosting_ != nullptr &&
        init_model->boosting_->NumberOfTotalModel() > 0 && init_model->boosting_->IsForestModel()) {
      const bool desired_breiman =
          init_model->boosting_->UsesBreimanBinaryRF() && config_.CanUseBreimanBinaryRF();
      config_.rf_breiman_leaves = desired_breiman;
      config_.rf_breiman_leaves_from_auto = false;
      config_.rf_breiman_leaves_inherit_mode =
          (desired_breiman && !config_.CanAutoEnableBreimanBinaryRF()) ? 2 : 1;
    }
  }
  ordinal_thresholds_auto_ =
      (config_.objective == std::string("ordinal_cdf") && config_.ordinal_thresholds.empty());
  ordinal_requested_sketch_outputs_ = config_.sketch_outputs;
  ResolveOrdinalThresholds(&config_, train_data_->metadata(), train_data_->num_data());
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
  if (init_model != nullptr) {
    MergeFrom(init_model);
    if (continued_from_init_score && train_data_->metadata().init_score() != nullptr) {
      boosting_->SetContinuedFromInitScore(true);
    }
  }
}

void Booster::MergeFrom(const Booster* other) {
  UNIQUE_LOCK(mutex_)
  const ScopedOmpNumThreads omp_guard(config_.num_threads);
  InvalidateDevicePredictor();
  if (other->boosting_->IsComposite()) {
    Log::Fatal("Cannot merge a composite model into a Booster or continue training from it");
  }
  const bool continues_other = boosting_->NumberOfTotalModel() == 0;
  const bool prev_breiman = config_.rf_breiman_leaves;
  const bool prev_breiman_auto = config_.rf_breiman_leaves_from_auto;
  const uint8_t prev_breiman_inherit = config_.rf_breiman_leaves_inherit_mode;
  bool reset_for_breiman = false;
  if (continues_other && config_.rf_breiman_leaves_from_auto && other->boosting_ != nullptr &&
      other->boosting_->NumberOfTotalModel() > 0 && other->boosting_->IsForestModel()) {
    const bool desired_breiman =
        other->boosting_->UsesBreimanBinaryRF() && config_.CanUseBreimanBinaryRF();
    config_.rf_breiman_leaves_from_auto = false;
    config_.rf_breiman_leaves_inherit_mode =
        (desired_breiman && !config_.CanAutoEnableBreimanBinaryRF()) ? 2 : 1;
    if (config_.rf_breiman_leaves != desired_breiman) {
      config_.rf_breiman_leaves = desired_breiman;
      boosting_->ResetConfig(&config_);
      reset_for_breiman = true;
    }
  }
  try {
    boosting_->MergeFrom(other->boosting_.get());
  } catch (...) {
    config_.rf_breiman_leaves = prev_breiman;
    config_.rf_breiman_leaves_from_auto = prev_breiman_auto;
    config_.rf_breiman_leaves_inherit_mode = prev_breiman_inherit;
    if (reset_for_breiman) {
      boosting_->ResetConfig(&config_);
    }
    throw;
  }
  const auto* ordinal = dynamic_cast<const OrdinalCDFLoss*>(objective_fun_.get());
  if (continues_other && ordinal != nullptr) {
    ordinal->ContinueFrom(other->boosting_->GetObjectiveFunction());
    ordinal_old_means_num_models_ = boosting_->NumberOfTotalModel();
  }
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

// GBDT may fail after it took a new objective and metrics (a later step of the reset). It then points at either the old
// or the new objects, so both stay alive for the Booster's lifetime.
void Booster::KeepRejected(std::unique_ptr<ObjectiveFunction> objective, std::vector<std::unique_ptr<Metric>> metrics) {
  rejected_reset_objectives_.push_back(std::move(objective));
  rejected_reset_metrics_.push_back(std::move(metrics));
}

void Booster::ResetTrainingData(const Dataset* train_data) {
  if (train_data != train_data_) {
    UNIQUE_LOCK(mutex_)
    const ScopedOmpNumThreads omp_guard(config_.num_threads);
    InvalidateDevicePredictor();
    RequireTrainData("reset its training data");
    // a subset of the extended training Dataset has the same bin mappers as that Dataset, so GBDT would accept
    // it, take its feature count, and only then fail in the stale tree learner
    CheckTrainDataUnchanged();
    // before anything else reads the new Dataset or changes the Booster
    if (!train_data_->CheckAlign(*train_data)) {
      Log::Fatal(
          "Cannot reset training data, since new training data has different bin mappers. "
          "Build the new data with reference= set to the original training data.");
    }
    vector_leaf_cpu::CheckObliviousHessians(&config_, train_data->metadata());
    // build the new objective and metrics first and commit them only after GBDT accepted the data: GBDT
    // can reject it (Fatal), and it must then keep pointing at objects that still
    // exist (replacing objective_fun_ up front freed the objective GBDT kept: use-after-free on the next
    // iteration)
    std::unique_ptr<ObjectiveFunction> objective(
        ObjectiveFunction::CreateObjectiveFunction(config_.objective, config_));
    if (objective == nullptr) {
      Log::Info("Using self-defined objective function");
    } else {
      objective->Init(train_data->metadata(), train_data->num_data());
      if (dynamic_cast<const OrdinalCDFLoss*>(objective.get()) != nullptr) {
        DropStaleOrdinalMeans();
        objective->TransferStateFrom(objective_fun_.get());
      }
    }
    auto train_metric = CreateMetrics(train_data);
    try {
      boosting_->ResetTrainingData(train_data, objective.get(), Common::ConstPtrInVectorWrapper<Metric>(train_metric));
    } catch (...) {
      KeepRejected(std::move(objective), std::move(train_metric));
      throw;
    }
    train_data_ = train_data;
    train_data_num_total_features_ = train_data_->num_total_features();
    objective_fun_ = std::move(objective);
    train_metric_ = std::move(train_metric);
    train_data_field_version_ = train_data_->field_version();
    train_data_target_version_ = train_data_->target_version();
    has_row_mult_ = false;
    feature_views_.clear();
  }
}

void Booster::CheckDatasetResetConfig(
    const Config& old_config,
    const std::unordered_map<std::string, std::string>& new_param) {
  // checked against tree_mode and num_class, which a partial map may not hold: see Booster::ResetConfig
  std::unordered_map<std::string, std::string> checked_param = new_param;
  checked_param.erase("target_weights");
  Config new_config;
  new_config.Set(checked_param);
  if (new_param.count("data_random_seed") &&
      new_config.data_random_seed != old_config.data_random_seed) {
    Log::Fatal("Cannot change data_random_seed after constructed Dataset handle.");
  }
  if ((new_param.count("device_type") || new_param.count("device")) &&
      new_config.device_type != old_config.device_type &&
      (new_config.device_type == std::string("cuda") ||
       old_config.device_type == std::string("cuda") ||
       new_config.device_type == std::string("metal") ||
       old_config.device_type == std::string("metal"))) {
    // CUDA/Metal need device-specific dataset layout baked in at construction;
    // switching a Dataset to/from cuda or metal after construction is unsupported.
    Log::Fatal("Cannot change device_type to/from %s after constructed Dataset handle.",
               (new_config.device_type == std::string("cuda") ||
                old_config.device_type == std::string("cuda")) ? "cuda" : "metal");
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
  const auto requested = train_data_ == nullptr ? param : decltype(param){};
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
  // Likewise the resolved quant_mode: deterministic=true maps an unchosen mode to fixedpoint, so a reset map
  // without either key flipped a quant_mode=none booster to quantized training and its CUDA learner, which has no
  // gradient discretizer, crashed in BeforeTrain (Booster.update with a custom objective resets objective=none).
  if (param.count("quant_mode") == 0 && param.count("use_quantized_grad") == 0 && train_data_ != nullptr) {
    param["quant_mode"] = config_.quant_mode;
  }
  // Carry linear_tree so resetting linear_split_gain=true on an existing linear_tree=true booster validates cleanly.
  if (param.count("linear_tree") == 0 && train_data_ != nullptr && config_.linear_tree) {
    param["linear_tree"] = "true";
  }
  // Carry strict_params so a strict booster continues rejecting unknown keys on reset_parameter unless overridden.
  if (param.count("strict_params") == 0 && config_.strict_params) {
    param["strict_params"] = "true";
  }
  // target_weights is checked with the booster's tree_mode and num_class, when the reset is merged into config_ below
  std::unordered_map<std::string, std::string> checked_param = param;
  checked_param.erase("target_weights");
  Config new_config;
  new_config.Set(checked_param);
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
  CheckOrdinalTrainFieldsUnchanged();
  Config validated_reset_config(config_);
  bool has_validated_reset_config = false;
  bool rebuild_boosting_for_ordinal = false;
  bool next_ordinal_thresholds_auto = ordinal_thresholds_auto_;
  int next_ordinal_requested_sketch_outputs = ordinal_requested_sketch_outputs_;
  if (train_data_ != nullptr) {
    // The tree learners pick the quantized or float histogram storage, the
    // gradient discretizer and their split-search functions once, at Init:
    // ResetConfig rebuilds none of them, so a reset may not switch
    // quantization on, off, or between modes. Compare the config this reset
    // would produce (quant flags can also follow from e.g. deterministic).
    const bool has_trees = boosting_->GetCurrentIteration() > 0 || boosting_->NumberOfTotalModel() > 0;
    const bool was_ordinal = config_.objective == std::string("ordinal_cdf");
    const std::string target_objective =
        param.count("objective") > 0 ? new_config.objective : config_.objective;
    const bool will_be_ordinal = (target_objective == std::string("ordinal_cdf"));
    const bool sets_ordinal_thresholds = param.count("ordinal_thresholds") > 0;
    const bool sets_ordinal_auto_param =
        param.count("ordinal_num_thresholds") > 0 || param.count("ordinal_threshold_method") > 0;
    bool re_resolve_ordinal_auto = false;

    Config reset_config(config_);
    if (will_be_ordinal) {
      if (sets_ordinal_thresholds) {
        if (!has_trees && param.count("num_class") == 0) {
          reset_config.num_class = 1;
          reset_config.ordinal_num_class_from_auto = false;
        }
        if (!has_trees && param.count("sketch_outputs") == 0) {
          reset_config.sketch_outputs = ordinal_requested_sketch_outputs_;
        }
        reset_config.ordinal_thresholds.clear();
        reset_config.Set(param);
        if (reset_config.ordinal_thresholds.empty()) {
          re_resolve_ordinal_auto = true;
        }
      } else if (!was_ordinal || (ordinal_thresholds_auto_ && sets_ordinal_auto_param)) {
        re_resolve_ordinal_auto = true;
        if (!has_trees) {
          reset_config.ordinal_thresholds.clear();
          if (param.count("num_class") == 0) {
            reset_config.num_class = 1;
            reset_config.ordinal_num_class_from_auto = false;
          }
          if (param.count("sketch_outputs") == 0) {
            reset_config.sketch_outputs = ordinal_requested_sketch_outputs_;
          }
        }
        reset_config.Set(param);
      } else {
        reset_config.Set(param);
      }
    } else {
      reset_config.Set(param);
    }
    if (param.count("sketch_outputs") > 0) {
      next_ordinal_requested_sketch_outputs = reset_config.sketch_outputs;
    }

    if (reset_config.use_quantized_grad != config_.use_quantized_grad ||
        (config_.use_quantized_grad && reset_config.ResolvedQuantMode() != config_.ResolvedQuantMode())) {
      Log::Fatal("Cannot change quantized training (use_quantized_grad/quant_mode: %s/%s -> %s/%s) "
                 "by resetting parameters; construct a new Booster instead",
                 config_.use_quantized_grad ? "true" : "false", config_.quant_mode.c_str(),
                 reset_config.use_quantized_grad ? "true" : "false", reset_config.quant_mode.c_str());
    }
    if (has_trees &&
        reset_config.pgbm_leaf_variance != config_.pgbm_leaf_variance) {
      Log::Fatal("Cannot change pgbm_leaf_variance after training has started; construct a new Booster instead.");
    }
    if (has_trees &&
        ((config_.objective == std::string("distributional")) !=
             (reset_config.objective == std::string("distributional")) ||
         (config_.objective == std::string("distributional") &&
          reset_config.dist_family != config_.dist_family))) {
      Log::Fatal("Cannot change distributional objective/family (%s:%s -> %s:%s) after training has started; "
                 "construct a new Booster instead.",
                 config_.objective.c_str(), config_.dist_family.c_str(),
                 reset_config.objective.c_str(), reset_config.dist_family.c_str());
    }
    if (has_trees &&
        (was_ordinal != will_be_ordinal ||
         (was_ordinal &&
          (reset_config.ordinal_thresholds != config_.ordinal_thresholds ||
           (ordinal_thresholds_auto_ &&
            (reset_config.ordinal_num_thresholds != config_.ordinal_num_thresholds ||
             reset_config.ordinal_threshold_method != config_.ordinal_threshold_method)))))) {
      Log::Fatal("Cannot change ordinal_thresholds, ordinal_num_thresholds, ordinal_threshold_method, "
                 "or the objective to or from ordinal_cdf, after training has started; "
                 "construct a new Booster instead.");
    }
    if (!has_trees && re_resolve_ordinal_auto) {
      ResolveOrdinalThresholds(&reset_config, train_data_->metadata(), train_data_->num_data());
    }
    if (!was_ordinal && will_be_ordinal && has_row_mult_) {
      Log::Fatal("Cannot switch to objective 'ordinal_cdf' while row_mult is active; clear row_mult first");
    }
    rebuild_boosting_for_ordinal =
        !has_trees && will_be_ordinal && reset_config.num_class != config_.num_class &&
        (re_resolve_ordinal_auto || sets_ordinal_thresholds);
    if (reset_config.num_class != config_.num_class && !rebuild_boosting_for_ordinal) {
      Log::Fatal("Cannot change num_class (%d -> %d) via ResetConfig; construct a new Booster instead.",
                 config_.num_class, reset_config.num_class);
    }
    if (!will_be_ordinal) {
      next_ordinal_thresholds_auto = false;
    } else if (re_resolve_ordinal_auto) {
      next_ordinal_thresholds_auto = true;
    } else if (sets_ordinal_thresholds) {
      next_ordinal_thresholds_auto = false;
    }
    validated_reset_config = std::move(reset_config);
    has_validated_reset_config = true;
  }

  const auto* ordinal = dynamic_cast<const OrdinalCDFLoss*>(boosting_->GetObjectiveFunction());
  if (train_data_ == nullptr && ordinal != nullptr && param.count("ordinal_thresholds") > 0) {
    Config requested;
    requested.Set({{"objective", "ordinal_cdf"}, {"ordinal_thresholds", param.at("ordinal_thresholds")}});
    if (!requested.ordinal_thresholds.empty() && requested.ordinal_thresholds != ordinal->thresholds()) {
      Log::Fatal("Cannot change the ordinal_thresholds of a trained model");
    }
  }

  // a failed reset keeps the previous parameters: without this, the rejected keys stayed in
  // config_ and were merged into every later reset (and GBDT::ResetConfig rolls its own
  // state back to the config it keeps)
  const Config previous_config(config_);
  const bool prev_ordinal_thresholds_auto = ordinal_thresholds_auto_;
  const int prev_ordinal_requested_sketch_outputs = ordinal_requested_sketch_outputs_;
  std::unique_ptr<ObjectiveFunction> prev_objective;
  std::vector<std::unique_ptr<Metric>> prev_train_metric;
  std::vector<std::vector<std::unique_ptr<Metric>>> prev_valid_metrics;
  uint64_t prev_train_data_field_version = train_data_field_version_;
  uint64_t prev_train_data_target_version = train_data_target_version_;
  std::vector<uint64_t> prev_valid_data_field_versions = valid_data_field_versions_;
  bool swapped_objective_or_metrics = false;
  bool swapped_objective = false;
  GBDT* gbdt = dynamic_cast<GBDT*>(boosting_.get());
  const OOBEarlyStopping prev_oob_early_stopping = gbdt != nullptr ? gbdt->oob_early_stopping() : OOBEarlyStopping();

  try {
    if (has_validated_reset_config) {
      config_ = validated_reset_config;
    } else {
      // A loaded or cloned booster has no training data and starts with a default config_;
      // preserve its header monotone_constraints unless this reset explicitly specifies them.
      if (train_data_ == nullptr && gbdt != nullptr && param.count("monotone_constraints") == 0 &&
          config_.monotone_constraints.empty() && !gbdt->monotone_constraints().empty()) {
        config_.monotone_constraints = gbdt->monotone_constraints();
      }
      config_.Set(param);
    }
    const ScopedOmpNumThreads omp_guard(config_.num_threads);

    if (rebuild_boosting_for_ordinal) {
      vector_leaf_cpu::CheckObliviousHessians(&config_, train_data_->metadata());
      std::unique_ptr<ObjectiveFunction> objective(
          ObjectiveFunction::CreateObjectiveFunction(config_.objective, config_));
      if (objective == nullptr) {
        Log::Info("Using self-defined objective function");
      } else {
        objective->Init(train_data_->metadata(), train_data_->num_data());
      }
      auto train_metric = CreateMetrics(train_data_);
      std::vector<std::vector<std::unique_ptr<Metric>>> valid_metrics;
      valid_metrics.reserve(valid_data_.size());
      for (const Dataset* valid_data : valid_data_) {
        valid_metrics.push_back(CreateMetrics(valid_data));
      }
      std::unique_ptr<Boosting> new_boosting(
          Boosting::CreateBoosting(config_.boosting, nullptr, config_.device_type, config_.num_gpu));
      new_boosting->Init(&config_, train_data_, objective.get(),
                         Common::ConstPtrInVectorWrapper<Metric>(train_metric));
      for (size_t i = 0; i < valid_data_.size(); ++i) {
        new_boosting->AddValidDataset(valid_data_[i], Common::ConstPtrInVectorWrapper<Metric>(valid_metrics[i]));
      }
      if (!feature_views_.empty()) {
        new_boosting->SetFeatureViews(feature_views_);
      }
      // Preserve embedded transform pools in reverse execution order: Oblique -> Feature -> CatCTR.
      if (const auto* oblique_pool = boosting_->GetObliquePool()) {
        new_boosting->SetObliquePool(std::unique_ptr<EmbeddedObliquePool>(new EmbeddedObliquePool(*oblique_pool)));
      }
      if (const auto* feature_pool = boosting_->GetFeaturePool()) {
        new_boosting->SetFeaturePool(std::unique_ptr<EmbeddedFeaturePool>(new EmbeddedFeaturePool(*feature_pool)));
      }
      if (const auto* ctr_pool = boosting_->GetCatCTRPool()) {
        new_boosting->SetCatCTRPool(std::unique_ptr<EmbeddedCatCTRPool>(new EmbeddedCatCTRPool(*ctr_pool)));
      }
      boosting_ = std::move(new_boosting);
      objective_fun_ = std::move(objective);
      train_metric_ = std::move(train_metric);
      valid_metrics_ = std::move(valid_metrics);
      train_data_field_version_ = train_data_->field_version();
      train_data_target_version_ = train_data_->target_version();
      for (size_t i = 0; i < valid_data_.size(); ++i) {
        valid_data_field_versions_[i] = valid_data_[i]->field_version();
      }
      ordinal_thresholds_auto_ = next_ordinal_thresholds_auto;
      ordinal_requested_sketch_outputs_ = next_ordinal_requested_sketch_outputs;
      return;
    }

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
        "ordinal_thresholds", "ordinal_num_thresholds", "ordinal_threshold_method",
        "fair_c", "poisson_max_delta_step", "tweedie_variance_power",
        "negbin_dispersion", "negbin_estimate_dispersion",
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
        "negbin_dispersion",
        "dist_family", "distribution", "dist_type"};
    // a model-loaded booster has no objective or metrics to rebuild: its parameter resets only update config_.
    // Skipping a redundant objective="none" -> "none" reset also keeps Booster.update(fobj=...) zero-overhead.
    const bool objective_unchanged_none =
        param.size() == 1 && param.count("objective") > 0 &&
        config_.objective == previous_config.objective &&
        config_.objective == "none" && objective_fun_ == nullptr;
    if (objective_unchanged_none) {
      return;
    }
    const bool rebuild_objective =
        param.count("objective") > 0 || (train_data_ != nullptr && ResetsAnyOf(param, kObjectiveParameters));
    const bool rebuild_metrics =
        rebuild_objective || (train_data_ != nullptr && ResetsAnyOf(param, kMetricParameters));
    if (train_data_ != nullptr) {
      // refuse before the new objective replaces the old one (or allocates device buffers)
      vector_leaf_cpu::CheckObliviousHessians(&config_, train_data_->metadata());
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
          // before the reset reaches the booster, whose multi-GPU and rf variants check and change state their own way
          if (config_.linear_tree) {
            CheckObjectiveFitsLinearTrees(objective.get());
          }
          objective->Init(train_data_->metadata(), train_data_->num_data());
          if (objective_fun_ != nullptr) {
            DropStaleOrdinalMeans();
            objective->TransferStateFrom(objective_fun_.get());
          }
        }
      }
      auto train_metric = CreateMetrics(train_data_);
      std::vector<std::vector<std::unique_ptr<Metric>>> valid_metrics;
      for (const Dataset* valid_data : valid_data_) {
        valid_metrics.push_back(CreateMetrics(valid_data));
      }
      if (gbdt != nullptr) {
        gbdt->CheckOOBEarlyStopping(config_, rebuild_objective ? objective.get() : objective_fun_.get());
      }
      // then commit: retain previous owners until boosting_->ResetConfig(&config_) also succeeds so
      // any later exception rolls back both GBDT and Booster atomically
      try {
        ObjectiveFunction* next_obj = rebuild_objective ? objective.get() : objective_fun_.get();
        // the virtual call: rf, dart and multi-GPU training have more to reset than GBDT;
        // expose the incoming config so CheckObliviousHessians and RF::Boosting see it before ResetConfig commits
        GBDT::ScopedPendingResetConfig pending_cfg(gbdt, &config_);
        boosting_->ResetTrainingData(train_data_, next_obj, Common::ConstPtrInVectorWrapper<Metric>(train_metric));
      } catch (...) {
        KeepRejected(std::move(objective), std::move(train_metric));
        throw;
      }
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
        train_data_target_version_ = train_data_->target_version();
      }
      for (size_t i = 0; i < valid_data_.size(); ++i) {
        valid_data_field_versions_[i] = valid_data_[i]->field_version();
      }
    }

    // A detached booster validates runtime changes against defaults. Persist only the caller's keys.
    const bool detached = gbdt != nullptr && train_data_ == nullptr;
    std::string stored;
    if (detached) {
      stored = gbdt->ParametersAfterReset(config_, requested);
    }
    boosting_->ResetConfig(&config_);
    if (gbdt != nullptr && train_data_ == nullptr && param.count("oob_early_stopping_window") > 0 &&
        config_.oob_early_stopping_window != gbdt->oob_early_stopping().window()) {
      gbdt->RestoreOOBEarlyStopping(OOBEarlyStopping());  // a copy without training data only reports its stops
    }
    if (param.count("pgbm_tree_correlation") > 0 || param.count("tree_correlation") > 0) {
      boosting_->SetPGBMTreeCorrelation(config_.pgbm_tree_correlation);
    }
    ordinal_thresholds_auto_ = next_ordinal_thresholds_auto;
    ordinal_requested_sketch_outputs_ = next_ordinal_requested_sketch_outputs;
    if (detached) {
      gbdt->CommitDetachedParameters(std::move(stored));
    }
  } catch (...) {
    config_ = previous_config;
    ordinal_thresholds_auto_ = prev_ordinal_thresholds_auto;
    ordinal_requested_sketch_outputs_ = prev_ordinal_requested_sketch_outputs;
    const ScopedOmpNumThreads restore_omp_guard(config_.num_threads);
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
        if (gbdt != nullptr) {
          gbdt->RestoreOOBEarlyStopping(prev_oob_early_stopping);
        }
        train_metric_ = std::move(prev_train_metric);
        valid_metrics_ = std::move(prev_valid_metrics);
        train_data_field_version_ = prev_train_data_field_version;
        train_data_target_version_ = prev_train_data_target_version;
        valid_data_field_versions_ = std::move(prev_valid_data_field_versions);
      } catch (...) {
        // Best-effort rollback; rethrow the original failure.
        KeepRejected(std::move(prev_objective), std::move(prev_train_metric));
      }
    }
    throw;
  }
}

void Booster::AddValidData(const Dataset* valid_data) {
  UNIQUE_LOCK(mutex_)
  const ScopedOmpNumThreads omp_guard(config_.num_threads);
  RequireTrainData("add validation data");
  CheckTrainDataUnchanged();
  // before anything reads the new Dataset
  if (!train_data_->CheckAlign(*valid_data)) {
    Log::Fatal(
        "Cannot add validation data, since it has different bin mappers with training data. "
        "Build it with reference= set to the training data.");
  }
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
  const ScopedOmpNumThreads omp_guard(config_.num_threads);
  RebuildObjectiveIfTrainFieldsChanged();
  return boosting_->GetEvalAt(data_idx);
}

bool Booster::TrainOneIter() {
  UNIQUE_LOCK(mutex_)
  const ScopedOmpNumThreads omp_guard(config_.num_threads);
  InvalidateDevicePredictor();
  RequireTrainData("train");
  CheckDistributedLinearTree();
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
    const ScopedOmpNumThreads omp_guard(config_.num_threads);
    InvalidateDevicePredictor();
    RequireTrainData("train");
    CheckDistributedLinearTree();
    CheckTrainDataUnchanged();
    RebuildObjectiveIfTrainFieldsChanged();
    if (!boosting_->TryTrainManyItersDecoupled(num_iters, stop_on_empty_tree, &completed, &produced_empty)) {
      for (int i = 0; i < num_iters && !boosting_->IsTrainingFinished(); ++i) {
        produced_empty = boosting_->TrainOneIter(nullptr, nullptr);
        ++completed;
        if (stop_on_empty_tree && produced_empty) {
          break;
        }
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
    // NaN from the start (a validation set without labels): any value is better
    bool improved = first_time || (std::isnan(es_best_score[slot]) && !std::isnan(metric_value));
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

    if (early_stop_active[slot] == 0 || std::isnan(es_best_score[slot])) {
      continue;  // a metric that has only been NaN neither stops training nor picks the best iteration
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
    const ScopedOmpNumThreads omp_guard(config_.num_threads);
    InvalidateDevicePredictor();
    RequireTrainData("train");
    CheckDistributedLinearTree();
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

    if (boosting_->IsTrainingFinished()) {
      stop_reason = 3;
      return;
    }

    for (int local_iter = 0; local_iter < num_iters; ) {
      // Find the contiguous run of iterations up to and including the next evaluation point in O(1).
      const int remaining = num_iters - local_iter;
      const int chunk =
          (num_slots == 0)
              ? remaining
              : std::min(remaining, eval_freq - ((start_step + local_iter) % eval_freq));
      int chunk_done = 0;
      bool chunk_empty = false;
      bool handled = false;
      if (chunk >= 2) {
        try {
          handled = boosting_->TryTrainManyItersDecoupled(
              chunk, /*stop_on_empty_tree=*/false, &chunk_done, &chunk_empty);
        } catch (...) {
          completed_iters += chunk_done;
          throw;
        }
      }
      if (handled) {
        completed_iters += chunk_done;
        local_iter += chunk_done;
      } else {
        boosting_->TrainOneIter(nullptr, nullptr);
        ++completed_iters;
        ++local_iter;
      }
      const int step = start_step + local_iter - 1;
      const int global_iter = init_iteration + step;

      // oob_early_stopping_window stopped every output: this iteration is the last one
      const bool training_finished = boosting_->IsTrainingFinished();
      const bool is_scheduled_eval =
          eval_freq == 1 || ((step + 1) % eval_freq == 0) || step == total_iters - 1;
      const bool is_final_iter = (step == total_iters - 1) || training_finished;
      const bool is_eval_iter = (num_slots > 0) && (is_scheduled_eval || is_final_iter);

      if (!is_eval_iter) {
        if (training_finished) {
          stop_reason = 3;
          break;
        }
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

      if (out_eval_results != nullptr && is_scheduled_eval) {
        double* dst = out_eval_results + static_cast<size_t>(num_evals) * static_cast<size_t>(num_slots);
        std::memcpy(dst, cur_eval.data(), static_cast<size_t>(num_slots) * sizeof(double));
      }
      if (out_last_eval_results != nullptr) {
        std::memcpy(out_last_eval_results, cur_eval.data(), static_cast<size_t>(num_slots) * sizeof(double));
      }
      if (is_scheduled_eval) {
        ++num_evals;  // the caller sized out_eval_results for the scheduled ones
      }

      const bool check_early_stopping = use_early_stopping && global_iter + 1 >= min_iterations;
      if (check_early_stopping &&
          UpdateEarlyStoppingStep(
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
      if (training_finished) {
        stop_reason = 3;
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

  auto all_folds_finished = [&boosters]() {
    return std::all_of(boosters.begin(), boosters.end(),
                       [](const Booster* b) { return b->boosting_->IsTrainingFinished(); });
  };
  if (all_folds_finished()) {
    stop_reason = 3;
    return;
  }

  for (int local_iter = 0; local_iter < num_iters; ++local_iter) {
    const int step = start_step + local_iter;
    const int global_iter = init_iteration + step;

    for (int f = 0; f < num_folds; ++f) {
      Booster* b = boosters[static_cast<size_t>(f)];
      const ScopedOmpNumThreads fold_omp_guard(b->config_.num_threads);
      b->CheckDistributedLinearTree();
      b->boosting_->TrainOneIter(nullptr, nullptr);
    }
    ++completed_iters;

    // oob_early_stopping_window stopped every output of every fold: this iteration is the last one
    const bool training_finished = all_folds_finished();
    const bool is_scheduled_eval =
        eval_freq == 1 || ((step + 1) % eval_freq == 0) || step == total_iters - 1;
    const bool is_final_iter = (step == total_iters - 1) || training_finished;
    const bool is_eval_iter = (num_slots > 0) && (is_scheduled_eval || is_final_iter);

    if (!is_eval_iter) {
      if (training_finished) {
        stop_reason = 3;
        break;
      }
      continue;
    }

    for (int f = 0; f < num_folds; ++f) {
      Booster* b = boosters[static_cast<size_t>(f)];
      const ScopedOmpNumThreads fold_omp_guard(b->config_.num_threads);
      auto* boosting = b->boosting_.get();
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

    if (out_eval_means != nullptr && is_scheduled_eval) {
      double* dst = out_eval_means + static_cast<size_t>(num_evals) * static_cast<size_t>(num_slots);
      std::memcpy(dst, cur_means.data(), static_cast<size_t>(num_slots) * sizeof(double));
    }
    if (out_eval_stds != nullptr && is_scheduled_eval) {
      double* dst = out_eval_stds + static_cast<size_t>(num_evals) * static_cast<size_t>(num_slots);
      std::memcpy(dst, cur_stds.data(), static_cast<size_t>(num_slots) * sizeof(double));
    }
    if (out_last_eval_means != nullptr) {
      std::memcpy(out_last_eval_means, cur_means.data(), static_cast<size_t>(num_slots) * sizeof(double));
    }
    if (out_last_eval_stds != nullptr) {
      std::memcpy(out_last_eval_stds, cur_stds.data(), static_cast<size_t>(num_slots) * sizeof(double));
    }
    if (is_scheduled_eval) {
      ++num_evals;  // the caller sized out_eval_means and out_eval_stds for the scheduled ones
    }

    const bool check_early_stopping = use_early_stopping && global_iter + 1 >= min_iterations;
    if (check_early_stopping &&
        UpdateEarlyStoppingStep(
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
    if (training_finished) {
      stop_reason = 3;
      break;
    }
  }
}

void Booster::Refit(const int32_t* leaf_preds, int32_t nrow, int32_t ncol) {
  UNIQUE_LOCK(mutex_)
  const ScopedOmpNumThreads omp_guard(config_.num_threads);
  InvalidateDevicePredictor();
  CheckTrainDataUnchanged();
  if (config_.objective == std::string("ordinal_cdf")) {
    RebuildObjectiveIfTrainFieldsChanged();  // the interval widths come from the labels
  }
  boosting_->RefitTree(leaf_preds, nrow, ncol);
  RefitObjectiveState();
}

void Booster::RefitObjectiveState() {
  if (auto* ordinal = dynamic_cast<OrdinalCDFLoss*>(objective_fun_.get())) {
    DropStaleOrdinalMeans();
    ordinal->RefitBinMeans(config_.refit_decay_rate);
  }
}

namespace {

/*! \brief Puts the label of a Dataset back at the end of a scope that replaces it */
class LabelRestorer {
 public:
  explicit LabelRestorer(Dataset* data)
      : data_(data), field_version_(data->field_version()), target_version_(data->target_version()) {
    data->StashLabel(&stash_);
  }

  ~LabelRestorer() {
    try {
      data_->RestoreLabel(&stash_, field_version_, target_version_);
    } catch (const std::exception& ex) {
      Log::Warning("Could not restore the label of the Dataset: %s", ex.what());
    }
  }

  LabelRestorer(const LabelRestorer&) = delete;
  LabelRestorer& operator=(const LabelRestorer&) = delete;

 private:
  Dataset* data_;
  uint64_t field_version_;
  uint64_t target_version_;
  Falcata::Metadata::StashedLabel stash_;
};

}  // namespace

std::vector<std::unique_ptr<Booster>> Booster::RefitMany(Dataset* train_data, const char* parameters,
                                                         const std::function<RefitLeaves()>& get_leaves,
                                                         const float* targets, int32_t num_targets) const {
  if (num_targets <= 0) {
    Log::Fatal("Refitting to several targets needs at least one target, got %d", num_targets);
  }
  if (boosting_->IsComposite()) {  // MergeFrom takes GBDT models only
    Log::Fatal("Refitting is not supported for composite models");
  }
  const data_size_t nrow = train_data->num_data();
  // fewer features than the model: the trees would refer to features past the Dataset
  if (train_data->num_total_features() < boosting_->MaxFeatureIdx() + 1) {
    Log::Fatal("The refit data has %d features, but the model was trained on %d", train_data->num_total_features(),
               boosting_->MaxFeatureIdx() + 1);
  }
  std::vector<std::unique_ptr<Booster>> refitted;
  refitted.reserve(static_cast<size_t>(num_targets));
  std::unique_ptr<RefitLeaves> leaves;
  const LabelRestorer restore_label(train_data);
  for (int32_t t = 0; t < num_targets; ++t) {
    {
      const ScopedOmpNumThreads label_omp_guard(train_data->num_threads());
      train_data->SetFloatField("label", targets + static_cast<size_t>(t) * static_cast<size_t>(nrow), nrow);
    }
    Booster booster(train_data, parameters, this);  // continues this model, so it keeps ordinal_cdf's thresholds
    if (leaves == nullptr) {
      leaves.reset(new RefitLeaves(get_leaves()));
    }
    {
      const ScopedOmpNumThreads refit_omp_guard(booster.config_.num_threads);
      booster.boosting_->RefitTreeShared(leaves.get());
      booster.RefitObjectiveState();
    }
    // drop the training state: it refers to train_data, whose label belongs to one target only
    refitted.push_back(booster.Clone(0, -1));
  }
  return refitted;
}

bool Booster::TrainOneIter(const score_t* gradients, const score_t* hessians) {
  UNIQUE_LOCK(mutex_)
  const ScopedOmpNumThreads omp_guard(config_.num_threads);
  InvalidateDevicePredictor();
  RequireTrainData("train");
  CheckDistributedLinearTree();
  CheckTrainDataUnchanged();
  RebuildObjectiveIfTrainFieldsChanged();
  return boosting_->TrainOneIter(gradients, hessians);
}

void Booster::CheckDistributedLinearTree() const {
  if (config_.linear_tree && Network::num_machines() > 1) {
    Log::Fatal("linear_tree=true is not supported with distributed training "
               "(got num_machines=%d, tree_learner=%s).",
               Network::num_machines(), config_.tree_learner.c_str());
  }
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

void Booster::DropStaleOrdinalMeans() {
  const int num_models = boosting_->NumberOfTotalModel();
  auto* ordinal = dynamic_cast<OrdinalCDFLoss*>(objective_fun_.get());
  if (ordinal != nullptr && num_models > ordinal_old_means_num_models_) {  // a rollback alone keeps them
    ordinal->ForgetOldMeans();
  }
  ordinal_old_means_num_models_ = num_models;
}

void Booster::CheckOrdinalTrainFieldsUnchanged() const {
  if (train_data_ != nullptr && train_data_->target_version() != train_data_target_version_ &&
      config_.objective == std::string("ordinal_cdf") && (boosting_->LeafValueDim() > 1 || config_.num_gpu > 1)) {
    Log::Fatal("Cannot change the training labels or weights of an ordinal_cdf Booster with tree_mode=vector_leaf or "
               "num_gpu > 1: its interval widths come from them. Construct a new Booster instead.");
  }
}

#ifdef USE_CUDA
// Selects the GPU that holds the labels of a Dataset; restores the caller's on destruction.
class LabelDeviceGuard {
 public:
  explicit LabelDeviceGuard(const Dataset* data) {
    const CUDAMetadata* metadata = data->metadata().cuda_metadata();
    cudaPointerAttributes attributes;
    if (metadata == nullptr || metadata->cuda_label() == nullptr ||
        cudaPointerGetAttributes(&attributes, metadata->cuda_label()) != cudaSuccess || attributes.device < 0 ||
        cudaGetDevice(&caller_device_) != cudaSuccess || caller_device_ == attributes.device) {
      return;
    }
    switched_ = cudaSetDevice(attributes.device) == cudaSuccess;
  }
  ~LabelDeviceGuard() {
    if (switched_) {
      (void)cudaSetDevice(caller_device_);
    }
  }
  LabelDeviceGuard(const LabelDeviceGuard&) = delete;
  LabelDeviceGuard& operator=(const LabelDeviceGuard&) = delete;

 private:
  int caller_device_ = -1;
  bool switched_ = false;
};
#endif  // USE_CUDA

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
  #ifdef USE_CUDA
  // the caller can have selected another GPU since (e.g. torch.cuda.set_device); the new objective belongs to the data's
  const LabelDeviceGuard device_guard(train_data_);
  #endif  // USE_CUDA
  CheckOrdinalTrainFieldsUnchanged();
  vector_leaf_cpu::CheckObliviousHessians(&config_, train_data_->metadata());
  std::unique_ptr<ObjectiveFunction> objective(
      ObjectiveFunction::CreateObjectiveFunction(config_.objective, config_));
  if (objective != nullptr) {
    objective->Init(train_data_->metadata(), train_data_->num_data());
    if (objective_fun_ != nullptr) {
      DropStaleOrdinalMeans();
      objective->TransferStateFrom(objective_fun_.get());
    }
  }
  auto train_metric = CreateMetrics(train_data_);
  // same Dataset: GBDT only takes the new objective and metrics (after its checks, so a Fatal leaves the old ones)
  try {
    boosting_->ResetTrainingData(train_data_, objective.get(), Common::ConstPtrInVectorWrapper<Metric>(train_metric));
  } catch (...) {
    KeepRejected(std::move(objective), std::move(train_metric));
    throw;
  }
  objective_fun_ = std::move(objective);
  train_metric_ = std::move(train_metric);
  train_data_field_version_ = train_data_->field_version();
  train_data_target_version_ = train_data_->target_version();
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
  const ScopedOmpNumThreads omp_guard(config_.num_threads);
  InvalidateDevicePredictor();
  boosting_->RollbackOneIter();
  // a rollback alone keeps ordinal_cdf's old bin means, a round trained after it drops them
  ordinal_old_means_num_models_ = std::min(ordinal_old_means_num_models_, boosting_->NumberOfTotalModel());
}

void Booster::RollbackToIteration(int target_iteration) {
  UNIQUE_LOCK(mutex_)
  const ScopedOmpNumThreads omp_guard(config_.num_threads);
  InvalidateDevicePredictor();
  boosting_->RollbackToIteration(target_iteration);
  ordinal_old_means_num_models_ = std::min(ordinal_old_means_num_models_, boosting_->NumberOfTotalModel());
}

bool Booster::NeedsPrefixRollback(int target_iteration) const {
  SHARED_LOCK(mutex_)
  return boosting_->NeedsPrefixRollback(target_iteration);
}

void Booster::GetPredictAt(int data_idx, double* out_result, int64_t* out_len) const {
  SHARED_LOCK(mutex_)
  const ScopedOmpNumThreads omp_guard(config_.num_threads);
  if (data_idx == 0) {
    RequireTrainData("get the training scores");
  }
  boosting_->GetPredictAt(data_idx, out_result, out_len);
}

int64_t Booster::GetNumPredictAt(int data_idx) const {
  SHARED_LOCK(mutex_)
  if (data_idx == 0) {
    RequireTrainData("get the training scores");
  }
  return boosting_->GetNumPredictAt(data_idx);
}

void Booster::SaveModelToFile(int start_iteration, int num_iteration, int feature_importance_type, const char* filename) const {
  SHARED_LOCK(mutex_)
  const ScopedOmpNumThreads omp_guard(config_.num_threads);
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
  const ScopedOmpNumThreads omp_guard(config_.num_threads);
  return boosting_->SaveModelToString(start_iteration,
                                      num_iteration, feature_importance_type);
}

std::string Booster::SaveModelToBinary(int start_iteration, int num_iteration,
                              int feature_importance_type, bool with_stats,
                              bool with_diagnostics, bool f32_leaves,
                              int compress_level) const {
  SHARED_LOCK(mutex_)
  const ScopedOmpNumThreads omp_guard(config_.num_threads);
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

std::string Booster::ExportLightGBMModel(int start_iteration, int num_iteration,
                                         int feature_importance_type,
                                         std::vector<std::string>* warnings) const {
  SHARED_LOCK(mutex_)
  return boosting_->ExportLightGBMModel(start_iteration, num_iteration, feature_importance_type, warnings);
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
  const ScopedOmpNumThreads omp_guard(config_.num_threads);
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
  const ScopedOmpNumThreads omp_guard(config_.num_threads);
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

void Booster::FeatureImportancePerOutput(int num_iteration, int importance_type, int64_t buffer_len, int64_t* out_len,
                                         int* out_num_outputs, double* out_results) const {
  SHARED_LOCK(mutex_)
  boosting_->CheckImportancePerOutput(importance_type);
  *out_num_outputs = std::max(boosting_->LeafValueDim(), boosting_->NumModelPerIteration());
  *out_len = static_cast<int64_t>(*out_num_outputs) * (boosting_->MaxFeatureIdx() + 1);
  if (*out_len > 0 && *out_len <= buffer_len) {
    CHECK_NOTNULL(out_results);
    const std::vector<double> importances =
        boosting_->FeatureImportancePerOutput(num_iteration, importance_type, out_num_outputs);
    CHECK_EQ(static_cast<int64_t>(importances.size()), *out_len);
    std::copy(importances.begin(), importances.end(), out_results);
  }
}

// Read under the shared lock: another thread training this Booster appends to the model vector meanwhile.
int Booster::GetCurrentIteration() const {
  SHARED_LOCK(mutex_)
  return boosting_->GetCurrentIteration();
}

std::vector<int> Booster::GetOOBStopIterations() const {
  SHARED_LOCK(mutex_)
  return boosting_->GetOOBStopIterations();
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

int FLC_ValidateParameters(const char* parameters) {
  API_BEGIN();
  Config::ValidateParameters(parameters != nullptr ? parameters : "");
  API_END();
}

int FLC_ValidateParameterKeys(int32_t num_keys,
                              const char* const* keys,
                              const char* const* values,
                              int32_t strict_flag) {
  API_BEGIN();
  Config::ValidateParameterKeys(num_keys, keys, values, strict_flag);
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

int FLC_BoosterCreateContinued(const DatasetHandle train_data,
                               const BoosterHandle init_model,
                               const char* parameters,
                               BoosterHandle* out) {
  API_BEGIN();
  if (init_model == nullptr) {
    Log::Fatal("FLC_BoosterCreateContinued: init_model must be non-null");
  }
  const Dataset* p_train_data = reinterpret_cast<const Dataset*>(train_data);
  CheckDatasetFinished(p_train_data, "train on the Dataset");
  auto ret = std::unique_ptr<Booster>(
      new Booster(p_train_data, parameters, reinterpret_cast<const Booster*>(init_model),
                  p_train_data->metadata().init_score() != nullptr));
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
  const ScopedOmpNumThreads omp_guard(config_.num_threads);
  boosting_->SetRowMult(row_mult, static_cast<data_size_t>(num_data));
  has_row_mult_ = (row_mult != nullptr);
}

int FLC_BoosterSetRowMult(BoosterHandle handle, const uint8_t* row_mult, int32_t num_data) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->SetRowMult(row_mult, num_data);
  API_END();
}

void Booster::SetFeatureViews(const std::vector<const Dataset*>& views) {
  UNIQUE_LOCK(mutex_)
  const ScopedOmpNumThreads omp_guard(config_.num_threads);
  boosting_->SetFeatureViews(views);
  feature_views_ = views;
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

int FLC_BoosterGetAverageOutput(BoosterHandle handle, int* out) {
  API_BEGIN();
  if (handle == nullptr || out == nullptr) {
    Log::Fatal("FLC_BoosterGetAverageOutput: handle and out must not be null.");
  }
  const Booster* ref_booster = reinterpret_cast<const Booster*>(handle);
  const auto lock = ref_booster->SharedLock();
  *out = ref_booster->GetBoosting()->IsAverageOutput() ? 1 : 0;
  API_END();
}

int FLC_BoosterNormalizeInitScore(BoosterHandle handle, double* scores, int64_t num_scores) {
  API_BEGIN();
  if (handle == nullptr) {
    Log::Fatal("FLC_BoosterNormalizeInitScore: handle must not be null.");
  }
  if (num_scores < 0 || (num_scores > 0 && scores == nullptr)) {
    Log::Fatal("FLC_BoosterNormalizeInitScore: invalid scores buffer or num_scores.");
  }
  const Booster* ref_booster = reinterpret_cast<const Booster*>(handle);
  const auto lock = ref_booster->SharedLock();
  const auto* boosting = ref_booster->GetBoosting();
  if (boosting->IsAverageOutput() && num_scores > 0) {
    const int num_iter = boosting->GetCurrentIteration();
    if (num_iter > 1) {
      const double inv = 1.0 / static_cast<double>(num_iter);
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 1024) if (num_scores >= 4096)
      for (int64_t i = 0; i < num_scores; ++i) {
        scores[i] *= inv;
      }
    }
  }
  API_END();
}

int FLC_BoosterGetLeafValueDim(BoosterHandle handle, int* out) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  *out = ref_booster->GetBoosting()->LeafValueDim();
  API_END();
}

int FLC_BoosterOutputsClassShares(BoosterHandle handle, int* out) {
  API_BEGIN();
  if (handle == nullptr || out == nullptr) {
    Log::Fatal("FLC_BoosterOutputsClassShares: handle and out must not be null.");
  }
  const Booster* ref_booster = reinterpret_cast<const Booster*>(handle);
  const auto lock = ref_booster->SharedLock();
  const Falcata::ObjectiveFunction* objective = ref_booster->GetBoosting()->GetObjectiveFunction();
  *out = objective != nullptr &&
         objective->DescribeOutputTransform().kind == Falcata::ObjectiveFunction::OutputTransformKind::kNormalize;
  API_END();
}

int FLC_BoosterRefit(BoosterHandle handle, const int32_t* leaf_preds, int32_t nrow, int32_t ncol) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->Refit(leaf_preds, nrow, ncol);
  API_END();
}

int FLC_BoosterRefitMany(BoosterHandle handle,
                         const int32_t* leaf_preds,
                         int32_t nrow,
                         int32_t ncol,
                         DatasetHandle train_data,
                         const char* parameters,
                         const float* targets,
                         int32_t num_targets,
                         BoosterHandle* out_handles) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(leaf_preds);
  CHECK_NOTNULL(train_data);
  CHECK_NOTNULL(parameters);
  CHECK_NOTNULL(targets);
  CHECK_NOTNULL(out_handles);
  Dataset* p_train_data = reinterpret_cast<Dataset*>(train_data);
  CheckDatasetFinished(p_train_data, "refit on the Dataset");
  // a snapshot: another thread may train the source meanwhile
  const auto source = reinterpret_cast<const Booster*>(handle)->Clone(0, -1);
  if (nrow < 0 || ncol < 0) {
    Log::Fatal("Negative shape of the leaf predictions (%d rows, %d trees)", nrow, ncol);
  }
  if (nrow != p_train_data->num_data()) {
    Log::Fatal("The leaf predictions have %d rows, but the refit data has %d", nrow, p_train_data->num_data());
  }
  auto refitted = source->RefitMany(
      p_train_data, parameters,
      [&]() { return Falcata::RefitLeaves(leaf_preds, static_cast<size_t>(nrow), static_cast<size_t>(ncol)); },
      targets, num_targets);
  for (size_t t = 0; t < refitted.size(); ++t) {
    out_handles[t] = refitted[t].release();
  }
  API_END();
}

int FLC_BoosterRefitManyForMat(BoosterHandle handle,
                               const void* data,
                               int data_type,
                               int32_t nrow,
                               int32_t ncol,
                               int is_row_major,
                               const char* predict_parameters,
                               DatasetHandle train_data,
                               const char* parameters,
                               const float* targets,
                               int32_t num_targets,
                               BoosterHandle* out_handles) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(data);
  CHECK_NOTNULL(train_data);
  CHECK_NOTNULL(parameters);
  CHECK_NOTNULL(targets);
  CHECK_NOTNULL(out_handles);
  Dataset* p_train_data = reinterpret_cast<Dataset*>(train_data);
  CheckDatasetFinished(p_train_data, "refit on the Dataset");
  Config refit_config;
  refit_config.Set(Config::Str2Map(parameters));
  const Config predict_config = Config::ForPrediction(predict_parameters);
  // a snapshot: the leaves and the refits must see the same trees if another thread trains the source meanwhile
  const auto source = reinterpret_cast<const Booster*>(handle)->Clone(0, -1);
  if (nrow != p_train_data->num_data()) {
    Log::Fatal("The matrix has %d rows, but the refit data has %d", nrow, p_train_data->num_data());
  }
  auto refitted = source->RefitMany(
      p_train_data, parameters,
      [&]() {
        const Falcata::ScopedOmpNumThreads predict_omp_guard(predict_config.num_threads);
        return source->PredictRefitLeaves(data, data_type, nrow, ncol, is_row_major, predict_config, refit_config);
      },
      targets, num_targets);
  for (size_t t = 0; t < refitted.size(); ++t) {
    out_handles[t] = refitted[t].release();
  }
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

int FLC_BoosterRollbackToIteration(BoosterHandle handle, int target_iteration) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  ref_booster->RollbackToIteration(target_iteration);
  API_END();
}

int FLC_BoosterNeedsPrefixRollback(BoosterHandle handle, int target_iteration, int* out_needed) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_needed);
  const Booster* ref_booster = reinterpret_cast<const Booster*>(handle);
  *out_needed = ref_booster->NeedsPrefixRollback(target_iteration) ? 1 : 0;
  API_END();
}

int FLC_BoosterGetCurrentIteration(BoosterHandle handle, int* out_iteration) {
  API_BEGIN();
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  *out_iteration = ref_booster->GetCurrentIteration();
  API_END();
}

int FLC_BoosterGetOOBStopIterations(BoosterHandle handle, int capacity, int* out_len, int* out_iterations) {
  API_BEGIN();
  CHECK_NOTNULL(out_len);
  CHECK_GE(capacity, 0);
  const std::vector<int> iterations = reinterpret_cast<Booster*>(handle)->GetOOBStopIterations();
  const size_t count = std::min(iterations.size(), static_cast<size_t>(capacity));
  if (count > 0) {
    CHECK_NOTNULL(out_iterations);
    std::copy(iterations.begin(), iterations.begin() + count, out_iterations);
  }
  *out_len = static_cast<int>(iterations.size());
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

int FLC_BoosterExportLightGBMOwned(BoosterHandle handle,
                                   int start_iteration,
                                   int num_iteration,
                                   int feature_importance_type,
                                   int64_t* out_len,
                                   char** out_buf,
                                   char** out_warnings) {
  API_BEGIN();
  if (out_warnings != nullptr) *out_warnings = nullptr;
  if (out_len != nullptr) *out_len = 0;
  if (out_buf != nullptr) *out_buf = nullptr;
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  CHECK_NOTNULL(out_buf);
  Booster* ref_booster = reinterpret_cast<Booster*>(handle);
  std::vector<std::string> warnings;
  const std::string payload =
      ref_booster->ExportLightGBMModel(start_iteration, num_iteration, feature_importance_type, &warnings);
  std::unique_ptr<char[]> owned(new char[payload.size() + 1]);
  std::memcpy(owned.get(), payload.c_str(), payload.size() + 1);
  if (out_warnings != nullptr) {
    const std::string joined = Falcata::Common::Join(warnings, "\n");
    std::unique_ptr<char[]> owned_warnings(new char[joined.size() + 1]);
    std::memcpy(owned_warnings.get(), joined.c_str(), joined.size() + 1);
    *out_warnings = owned_warnings.release();
  } else {
    for (const auto& warning : warnings) {
      Log::Warning("%s", warning.c_str());
    }
  }
  *out_len = static_cast<int64_t>(payload.size());
  *out_buf = owned.release();
  API_END();
}

int FLC_BoosterContribToInput(BoosterHandle handle,
                              const double* contrib,
                              int64_t contrib_len,
                              int64_t nrow,
                              int start_iteration,
                              int num_iteration,
                              const int32_t* column_sources,
                              int32_t num_source_columns,
                              int64_t out_capacity,
                              int64_t* out_len,
                              double* out) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  *out_len = reinterpret_cast<const Booster*>(handle)->ContribToInput(contrib, contrib_len, nrow, start_iteration,
                                                                      num_iteration, column_sources, num_source_columns,
                                                                      out_capacity, out);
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

int FLC_BoosterFeatureImportancePerOutput(BoosterHandle handle,
                                          int num_iteration,
                                          int importance_type,
                                          int64_t buffer_len,
                                          int64_t* out_len,
                                          int* out_num_outputs,
                                          double* out_results) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  CHECK_NOTNULL(out_num_outputs);
  reinterpret_cast<const Booster*>(handle)->FeatureImportancePerOutput(
      num_iteration, importance_type, buffer_len, out_len, out_num_outputs, out_results);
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
  OMP_SET_MAX_NUM_THREADS(num_threads);
  API_END();
}

int FLC_GetMaxThreads(int* out) {
  API_BEGIN();
  *out = OMP_GET_MAX_NUM_THREADS();
  API_END();
}
