/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <Falcata/c_api.h>
#include <Falcata/ranger_forest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>

#include "c_api_internal.hpp"

using Falcata::FLC_APIHandleException;
using Falcata::RangerFitInput;
using Falcata::RangerForestModel;
using Falcata::RangerParams;
using Falcata::RangerTree;

extern "C" {

int FLC_RangerForestFitEx(
    const float* x,
    const float* y,
    int32_t n_rows,
    int32_t n_features,
    int32_t num_classes,
    int32_t task_type,
    int32_t split_rule,
    int32_t num_trees,
    int32_t mtry,
    int32_t min_node_size,
    int32_t min_bucket,
    double min_weight_fraction,
    int32_t num_draws,
    int32_t sklearn_rules,
    int32_t max_depth,
    int32_t max_bin,
    int32_t replace,
    double sample_fraction,
    int32_t num_random_splits,
    double alpha,
    double minprop,
    int32_t importance_mode,
    int32_t scale_permutation_importance,
    int32_t local_importance,
    int32_t quantreg,
    int32_t keep_inbag,
    int32_t holdout,
    int32_t respect_unordered_factors,
    uint32_t seed,
    int32_t num_threads,
    int32_t device_type,
    int32_t gpu_device_id,
    const float* case_weights,
    const double* sample_weights,
    const double* class_weights,
    const double* per_class_sample_frac,
    const double* split_select_weights,
    int32_t split_select_weights_per_tree,
    const int32_t* always_split_vars,
    int32_t n_always_split,
    const uint8_t* is_categorical,
    RangerForestHandle* out_handle) {
  API_BEGIN();
  if (out_handle == nullptr) {
    Falcata::Log::Fatal("FLC_RangerForestFitEx: out_handle must not be NULL.");
  }
  RangerParams p;
  p.task_type = task_type;
  p.split_rule = split_rule;
  p.num_trees = num_trees;
  p.mtry = mtry;
  p.min_node_size = min_node_size;
  p.min_bucket = min_bucket;
  p.min_weight_fraction = min_weight_fraction;
  p.num_draws = num_draws;
  p.sklearn_rules = sklearn_rules;
  p.max_depth = max_depth;
  p.max_bin = max_bin;
  p.replace = replace;
  p.sample_fraction = sample_fraction;
  p.num_random_splits = num_random_splits;
  p.alpha = alpha;
  p.minprop = minprop;
  p.importance_mode = importance_mode;
  p.scale_permutation_importance = scale_permutation_importance;
  p.local_importance = local_importance;
  p.quantreg = quantreg;
  p.keep_inbag = keep_inbag;
  p.holdout = holdout;
  p.respect_unordered_factors = respect_unordered_factors;
  p.seed = seed;
  p.num_threads = num_threads;
  p.device_type = device_type;
  p.gpu_device_id = gpu_device_id;

  RangerFitInput in;
  in.x = x;
  in.y = y;
  in.n_rows = n_rows;
  in.n_features = n_features;
  in.num_classes = num_classes;
  in.case_weights = case_weights;
  in.sample_weights = sample_weights;
  in.class_weights = class_weights;
  in.per_class_sample_frac = per_class_sample_frac;
  in.split_select_weights = split_select_weights;
  in.split_select_weights_per_tree = split_select_weights_per_tree;
  in.always_split_vars = always_split_vars;
  in.n_always_split = n_always_split;
  in.is_categorical = is_categorical;

  std::unique_ptr<RangerForestModel> model = Falcata::FitRangerForest(in, p);
  *out_handle = reinterpret_cast<RangerForestHandle>(model.release());
  API_END();
}

int FLC_RangerForestFit(
    const float* x,
    const float* y,
    int32_t n_rows,
    int32_t n_features,
    int32_t num_classes,
    int32_t task_type,
    int32_t split_rule,
    int32_t num_trees,
    int32_t mtry,
    int32_t min_node_size,
    int32_t max_depth,
    int32_t max_bin,
    int32_t replace,
    double sample_fraction,
    int32_t num_random_splits,
    double alpha,
    double minprop,
    int32_t importance_mode,
    int32_t scale_permutation_importance,
    int32_t local_importance,
    int32_t quantreg,
    int32_t keep_inbag,
    int32_t holdout,
    int32_t respect_unordered_factors,
    uint32_t seed,
    int32_t num_threads,
    int32_t device_type,
    int32_t gpu_device_id,
    const float* case_weights,
    const double* class_weights,
    const double* per_class_sample_frac,
    const double* split_select_weights,
    int32_t split_select_weights_per_tree,
    const int32_t* always_split_vars,
    int32_t n_always_split,
    const uint8_t* is_categorical,
    RangerForestHandle* out_handle) {
  return FLC_RangerForestFitEx(
      x, y, n_rows, n_features, num_classes, task_type, split_rule, num_trees, mtry, min_node_size,
      /*min_bucket=*/1, /*min_weight_fraction=*/0.0, /*num_draws=*/0,
      /*sklearn_rules=*/0, max_depth, max_bin, replace, sample_fraction, num_random_splits, alpha, minprop, importance_mode,
      scale_permutation_importance, local_importance, quantreg, keep_inbag, holdout,
      respect_unordered_factors, seed, num_threads, device_type, gpu_device_id, case_weights,
      /*sample_weights=*/nullptr, class_weights, per_class_sample_frac, split_select_weights,
      split_select_weights_per_tree, always_split_vars, n_always_split, is_categorical, out_handle);
}

int FLC_RangerForestSaveToBuffer(
    RangerForestHandle handle,
    int64_t buffer_len,
    int64_t* out_len,
    char* out_buffer) {
  API_BEGIN();
  const auto* m = reinterpret_cast<const RangerForestModel*>(handle);
  if (m == nullptr || out_len == nullptr || buffer_len < 0) {
    Falcata::Log::Fatal("FLC_RangerForestSaveToBuffer: needs a handle, out_len and buffer_len >= 0.");
  }
  *out_len = static_cast<int64_t>(Falcata::ComputeRangerForestSerializedBytes(*m));
  if (buffer_len > 0) {
    if (out_buffer == nullptr || buffer_len < *out_len) {
      Falcata::Log::Fatal("FLC_RangerForestSaveToBuffer: out_buffer is NULL or smaller than out_len.");
    }
    std::string bytes;
    Falcata::SerializeRangerForest(*m, &bytes);
    std::memcpy(out_buffer, bytes.data(), bytes.size());
  }
  API_END();
}

int FLC_RangerForestLoadFromBuffer(
    const char* buffer,
    int64_t buffer_len,
    RangerForestHandle* out_handle) {
  API_BEGIN();
  if (out_handle == nullptr || buffer_len < 0) {
    Falcata::Log::Fatal("FLC_RangerForestLoadFromBuffer: needs out_handle and buffer_len >= 0.");
  }
  std::unique_ptr<RangerForestModel> model;
  Falcata::DeserializeRangerForest(buffer, static_cast<size_t>(buffer_len), &model);
  *out_handle = reinterpret_cast<RangerForestHandle>(model.release());
  API_END();
}

int FLC_RangerForestFree(RangerForestHandle handle) {
  API_BEGIN();
  delete reinterpret_cast<RangerForestModel*>(handle);
  API_END();
}

int FLC_RangerForestGetMeta(
    RangerForestHandle handle,
    int32_t* out_n_rows,
    int32_t* out_n_features,
    int32_t* out_num_classes,
    int32_t* out_num_trees,
    int32_t* out_used_cuda,
    double* out_oob_error) {
  API_BEGIN();
  const auto* m = reinterpret_cast<const RangerForestModel*>(handle);
  if (m == nullptr) Falcata::Log::Fatal("FLC_RangerForestGetMeta: handle is NULL.");
  if (out_n_rows) *out_n_rows = m->n_rows;
  if (out_n_features) *out_n_features = m->n_features;
  if (out_num_classes) *out_num_classes = m->num_classes;
  if (out_num_trees) *out_num_trees = static_cast<int32_t>(m->trees.size());
  if (out_used_cuda) *out_used_cuda = m->used_cuda ? 1 : 0;
  if (out_oob_error) *out_oob_error = m->oob_error;
  API_END();
}

int FLC_RangerForestGetOutputs(
    RangerForestHandle handle,
    double* out_oob_preds,
    double* out_imp_raw,
    double* out_imp_norm,
    double* out_local_imp,
    uint16_t* out_inbag) {
  API_BEGIN();
  const auto* m = reinterpret_cast<const RangerForestModel*>(handle);
  if (m == nullptr) Falcata::Log::Fatal("FLC_RangerForestGetOutputs: handle is NULL.");
  if (out_oob_preds != nullptr && !m->oob_predictions.empty()) {
    std::memcpy(out_oob_preds, m->oob_predictions.data(), m->oob_predictions.size() * sizeof(double));
  }
  if (out_imp_raw != nullptr && !m->importance_raw.empty()) {
    std::memcpy(out_imp_raw, m->importance_raw.data(), m->importance_raw.size() * sizeof(double));
  }
  if (out_imp_norm != nullptr && !m->importance_normalized.empty()) {
    std::memcpy(out_imp_norm, m->importance_normalized.data(), m->importance_normalized.size() * sizeof(double));
  }
  if (out_local_imp != nullptr && !m->local_importance.empty()) {
    std::memcpy(out_local_imp, m->local_importance.data(), m->local_importance.size() * sizeof(double));
  }
  if (out_inbag != nullptr && !m->inbag_counts.empty()) {
    std::memcpy(out_inbag, m->inbag_counts.data(), m->inbag_counts.size() * sizeof(uint16_t));
  }
  API_END();
}

int FLC_RangerForestPredict(
    RangerForestHandle handle,
    const float* x,
    int32_t n_test,
    int32_t se_mode,
    int32_t num_threads,
    double* out_preds,
    double* out_se) {
  API_BEGIN();
  const auto* m = reinterpret_cast<const RangerForestModel*>(handle);
  if (m == nullptr) Falcata::Log::Fatal("FLC_RangerForestPredict: handle is NULL.");
  m->Predict(x, n_test, se_mode, num_threads, out_preds, out_se);
  API_END();
}

int FLC_RangerForestPredictTerminalNodes(
    RangerForestHandle handle,
    const float* x,
    int32_t n_test,
    int32_t num_threads,
    int32_t* out_nodes) {
  API_BEGIN();
  const auto* m = reinterpret_cast<const RangerForestModel*>(handle);
  if (m == nullptr) Falcata::Log::Fatal("FLC_RangerForestPredictTerminalNodes: handle is NULL.");
  m->PredictTerminalNodes(x, n_test, num_threads, out_nodes);
  API_END();
}

int FLC_RangerForestPredictQuantiles(
    RangerForestHandle handle,
    const float* x,
    int32_t n_test,
    const double* quantiles,
    int32_t n_quantiles,
    int32_t num_threads,
    double* out_quantiles) {
  API_BEGIN();
  const auto* m = reinterpret_cast<const RangerForestModel*>(handle);
  if (m == nullptr) Falcata::Log::Fatal("FLC_RangerForestPredictQuantiles: handle is NULL.");
  m->PredictQuantiles(x, n_test, quantiles, n_quantiles, num_threads, out_quantiles);
  API_END();
}

int FLC_RangerForestGetTreeInfo(
    RangerForestHandle handle,
    int32_t tree_idx,
    int32_t* out_n_nodes,
    int32_t* out_left_child,
    int32_t* out_right_child,
    int32_t* out_split_feature,
    double* out_split_threshold,
    uint8_t* out_default_left,
    uint8_t* out_is_cat_split,
    int32_t* out_leaf_count,
    double* out_node_values) {
  API_BEGIN();
  const auto* m = reinterpret_cast<const RangerForestModel*>(handle);
  if (m == nullptr) Falcata::Log::Fatal("FLC_RangerForestGetTreeInfo: handle is NULL.");
  if (tree_idx < 0 || tree_idx >= static_cast<int32_t>(m->trees.size())) {
    Falcata::Log::Fatal("FLC_RangerForestGetTreeInfo: tree_idx %d out of range [0, %d).",
                        tree_idx, static_cast<int32_t>(m->trees.size()));
  }
  const RangerTree& tr = m->trees[static_cast<size_t>(tree_idx)];
  const int32_t n_nodes = static_cast<int32_t>(tr.left_child.size());
  if (out_n_nodes != nullptr) *out_n_nodes = n_nodes;
  if (out_left_child != nullptr && n_nodes > 0) {
    std::memcpy(out_left_child, tr.left_child.data(), static_cast<size_t>(n_nodes) * sizeof(int32_t));
  }
  if (out_right_child != nullptr && n_nodes > 0) {
    std::memcpy(out_right_child, tr.right_child.data(), static_cast<size_t>(n_nodes) * sizeof(int32_t));
  }
  if (out_split_feature != nullptr && n_nodes > 0) {
    std::memcpy(out_split_feature, tr.split_feature.data(), static_cast<size_t>(n_nodes) * sizeof(int32_t));
  }
  if (out_split_threshold != nullptr && n_nodes > 0) {
    std::memcpy(out_split_threshold, tr.split_threshold.data(), static_cast<size_t>(n_nodes) * sizeof(double));
  }
  if (out_default_left != nullptr && n_nodes > 0) {
    std::memcpy(out_default_left, tr.default_left.data(), static_cast<size_t>(n_nodes) * sizeof(uint8_t));
  }
  if (out_is_cat_split != nullptr && n_nodes > 0) {
    std::memcpy(out_is_cat_split, tr.is_cat_split.data(), static_cast<size_t>(n_nodes) * sizeof(uint8_t));
  }
  if (out_leaf_count != nullptr && n_nodes > 0) {
    std::memcpy(out_leaf_count, tr.leaf_count.data(), static_cast<size_t>(n_nodes) * sizeof(int32_t));
  }
  if (out_node_values != nullptr && !tr.node_values.empty()) {
    std::memcpy(out_node_values, tr.node_values.data(), tr.node_values.size() * sizeof(double));
  }
  API_END();
}

}  // extern "C"
