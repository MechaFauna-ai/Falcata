/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>
#include <Falcata/ebm.h>

#include <cinttypes>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "c_api_internal.hpp"

using Falcata::FLC_APIHandleException;

int FLC_EBMFit(const float* data_row_major,
               const double* labels,
               const double* weights,
               int64_t nrow,
               int32_t ncol,
               int32_t objective,
               int32_t num_class,
               int32_t max_bins,
               int32_t max_interaction_bins,
               int32_t outer_bags,
               double validation_size,
               int32_t max_rounds,
               int32_t max_interaction_rounds,
               int32_t early_stopping_rounds,
               double learning_rate,
               double interaction_learning_rate,
               int32_t max_leaves,
               int32_t max_interaction_leaves,
               int32_t min_samples_leaf,
               double min_hessian_leaf,
               double l2_reg,
               int32_t max_interactions,
               int32_t shuffle_features,
               int32_t purify,
               int32_t use_cuda,
               int32_t gpu_device_id,
               uint64_t seed,
               int32_t num_threads,
               const int8_t* is_categorical,
               const int8_t* monotone_constraints,
               const int32_t* explicit_interaction_pairs,
               int32_t num_explicit_interactions,
               EBMHandle* out_handle) {
  API_BEGIN();
  CHECK_NOTNULL(out_handle);
  *out_handle = nullptr;
  if (objective < 0 || objective > 2) {
    Falcata::Log::Fatal("FLC_EBMFit: invalid objective %d (expected 0=regression, 1=binary, 2=multiclass).",
                        objective);
  }
  if (num_explicit_interactions < 0) {
    Falcata::Log::Fatal("FLC_EBMFit: num_explicit_interactions must be >= 0.");
  }
  if (num_explicit_interactions > 0) {
    CHECK_NOTNULL(explicit_interaction_pairs);
  }

  Falcata::EBMConfig cfg;
  cfg.objective = static_cast<Falcata::EBMObjective>(objective);
  cfg.num_class = num_class;
  cfg.max_bins = max_bins;
  cfg.max_interaction_bins = max_interaction_bins;
  cfg.outer_bags = outer_bags;
  cfg.validation_size = validation_size;
  cfg.max_rounds = max_rounds;
  cfg.max_interaction_rounds = max_interaction_rounds;
  cfg.early_stopping_rounds = early_stopping_rounds;
  cfg.learning_rate = learning_rate;
  cfg.interaction_learning_rate = interaction_learning_rate;
  cfg.max_leaves = max_leaves;
  cfg.max_interaction_leaves = max_interaction_leaves;
  cfg.min_samples_leaf = min_samples_leaf;
  cfg.min_hessian_leaf = min_hessian_leaf;
  cfg.l2_reg = l2_reg;
  cfg.max_interactions = max_interactions;
  cfg.shuffle_features = (shuffle_features != 0);
  cfg.purify = (purify != 0);
  cfg.use_cuda = (use_cuda == 1);
  cfg.device_mode = use_cuda;
  cfg.gpu_device_id = gpu_device_id;
  cfg.seed = seed;
  cfg.num_threads = num_threads;

  if (is_categorical != nullptr && ncol > 0) {
    cfg.is_categorical.assign(is_categorical, is_categorical + ncol);
  }
  if (monotone_constraints != nullptr && ncol > 0) {
    cfg.monotone_constraints.assign(monotone_constraints, monotone_constraints + ncol);
  }
  if (num_explicit_interactions > 0) {
    cfg.explicit_interactions.reserve(static_cast<size_t>(num_explicit_interactions));
    for (int32_t i = 0; i < num_explicit_interactions; ++i) {
      const size_t base = static_cast<size_t>(i) * 2;
      cfg.explicit_interactions.emplace_back(explicit_interaction_pairs[base],
                                             explicit_interaction_pairs[base + 1]);
    }
  }

  std::unique_ptr<Falcata::EBMModel> model;
  Falcata::FitEBM(data_row_major, labels, weights, nrow, ncol, cfg, &model);
  *out_handle = reinterpret_cast<EBMHandle>(model.release());
  API_END();
}

int FLC_EBMFree(EBMHandle handle) {
  API_BEGIN();
  delete reinterpret_cast<Falcata::EBMModel*>(handle);
  API_END();
}

int FLC_EBMPredict(EBMHandle handle,
                   const float* data_row_major,
                   int64_t nrow,
                   int32_t ncol,
                   int32_t raw_score,
                   int32_t use_cuda,
                   int32_t gpu_device_id,
                   int32_t num_threads,
                   double* out_preds) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  const auto* model = reinterpret_cast<const Falcata::EBMModel*>(handle);
  Falcata::PredictEBMWithDevice(*model, data_row_major, nrow, ncol, raw_score != 0,
                                use_cuda, gpu_device_id, num_threads, out_preds);
  API_END();
}

int FLC_EBMExplainLocal(EBMHandle handle,
                        const float* data_row_major,
                        int64_t nrow,
                        int32_t ncol,
                        int32_t use_cuda,
                        int32_t gpu_device_id,
                        int32_t num_threads,
                        double* out_contribs) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  const auto* model = reinterpret_cast<const Falcata::EBMModel*>(handle);
  Falcata::ExplainLocalEBMWithDevice(*model, data_row_major, nrow, ncol,
                                     use_cuda, gpu_device_id, num_threads, out_contribs);
  API_END();
}

int FLC_EBMGetMetadata(EBMHandle handle,
                       int32_t* out_objective,
                       int32_t* out_num_features,
                       int32_t* out_num_class,
                       int32_t* out_num_score_cols,
                       int32_t* out_outer_bags,
                       int32_t* out_num_terms,
                       double* out_intercept,
                       double* out_intercept_std) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  const auto* model = reinterpret_cast<const Falcata::EBMModel*>(handle);
  if (out_objective != nullptr) *out_objective = static_cast<int32_t>(model->objective);
  if (out_num_features != nullptr) *out_num_features = model->num_features;
  if (out_num_class != nullptr) *out_num_class = model->num_class;
  if (out_num_score_cols != nullptr) *out_num_score_cols = model->num_score_cols;
  if (out_outer_bags != nullptr) *out_outer_bags = model->outer_bags;
  if (out_num_terms != nullptr) *out_num_terms = static_cast<int32_t>(model->terms.size());
  if (out_intercept != nullptr && !model->intercept.empty()) {
    std::memcpy(out_intercept, model->intercept.data(),
                model->intercept.size() * sizeof(double));
  }
  if (out_intercept_std != nullptr && !model->intercept_std.empty()) {
    std::memcpy(out_intercept_std, model->intercept_std.data(),
                model->intercept_std.size() * sizeof(double));
  }
  API_END();
}

int FLC_EBMGetFeatureBinning(EBMHandle handle,
                             int32_t feature_idx,
                             int32_t* out_is_categorical,
                             int32_t* out_num_main_bins,
                             int32_t* out_num_inter_bins,
                             int32_t* out_num_edges,
                             double* out_edges,
                             uint8_t* out_main_to_inter) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  const auto* model = reinterpret_cast<const Falcata::EBMModel*>(handle);
  if (feature_idx < 0 || feature_idx >= model->num_features) {
    Falcata::Log::Fatal("FLC_EBMGetFeatureBinning: feature_idx %d out of range [0, %d).",
                        feature_idx, model->num_features);
  }
  const auto& fb = model->features[feature_idx];
  if (out_is_categorical != nullptr) *out_is_categorical = fb.is_categorical ? 1 : 0;
  if (out_num_main_bins != nullptr) *out_num_main_bins = fb.num_main_bins;
  if (out_num_inter_bins != nullptr) *out_num_inter_bins = fb.num_inter_bins;
  if (out_num_edges != nullptr) *out_num_edges = static_cast<int32_t>(fb.bin_edges.size());
  if (out_edges != nullptr && !fb.bin_edges.empty()) {
    std::memcpy(out_edges, fb.bin_edges.data(), fb.bin_edges.size() * sizeof(double));
  }
  if (out_main_to_inter != nullptr && !fb.main_to_inter.empty()) {
    std::memcpy(out_main_to_inter, fb.main_to_inter.data(),
                fb.main_to_inter.size() * sizeof(uint8_t));
  }
  API_END();
}

int FLC_EBMGetTerm(EBMHandle handle,
                   int32_t term_idx,
                   int32_t* out_arity,
                   int32_t* out_features,
                   int32_t* out_bin_dims,
                   int32_t* out_num_cells,
                   double* out_importance,
                   double* out_scores,
                   double* out_stds,
                   double* out_bin_weights) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  const auto* model = reinterpret_cast<const Falcata::EBMModel*>(handle);
  if (term_idx < 0 || term_idx >= static_cast<int32_t>(model->terms.size())) {
    Falcata::Log::Fatal("FLC_EBMGetTerm: term_idx %d out of range [0, %zu).",
                        term_idx, model->terms.size());
  }
  const auto& term = model->terms[term_idx];
  if (out_arity != nullptr) *out_arity = static_cast<int32_t>(term.features.size());
  if (out_features != nullptr && !term.features.empty()) {
    std::memcpy(out_features, term.features.data(), term.features.size() * sizeof(int32_t));
  }
  if (out_bin_dims != nullptr && !term.bin_dims.empty()) {
    std::memcpy(out_bin_dims, term.bin_dims.data(), term.bin_dims.size() * sizeof(int32_t));
  }
  if (out_num_cells != nullptr) *out_num_cells = term.num_cells;
  if (out_importance != nullptr) *out_importance = term.importance;
  if (out_scores != nullptr && !term.scores.empty()) {
    std::memcpy(out_scores, term.scores.data(), term.scores.size() * sizeof(double));
  }
  if (out_stds != nullptr && !term.stds.empty()) {
    std::memcpy(out_stds, term.stds.data(), term.stds.size() * sizeof(double));
  }
  if (out_bin_weights != nullptr && !term.bin_weights.empty()) {
    std::memcpy(out_bin_weights, term.bin_weights.data(),
                term.bin_weights.size() * sizeof(double));
  }
  API_END();
}

int FLC_EBMSaveToFile(EBMHandle handle, const char* filename) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(filename);
  const auto* model = reinterpret_cast<const Falcata::EBMModel*>(handle);
  Falcata::SaveEBMToFile(*model, filename);
  API_END();
}

int FLC_EBMSaveToBuffer(EBMHandle handle,
                        int64_t buffer_len,
                        int64_t* out_len,
                        char* out_buffer) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  if (buffer_len < 0) {
    Falcata::Log::Fatal("FLC_EBMSaveToBuffer: buffer_len must be >= 0.");
  }
  const auto* model = reinterpret_cast<const Falcata::EBMModel*>(handle);
  std::string bytes;
  Falcata::SerializeEBM(*model, &bytes);
  if (bytes.size() > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
    Falcata::Log::Fatal("FLC_EBMSaveToBuffer: serialized size exceeds INT64_MAX.");
  }
  const int64_t req_len = static_cast<int64_t>(bytes.size());
  *out_len = req_len;
  if (buffer_len > 0) {
    CHECK_NOTNULL(out_buffer);
    if (buffer_len < req_len) {
      Falcata::Log::Fatal("FLC_EBMSaveToBuffer: buffer_len (%" PRId64 ") < required (%" PRId64 ").",
                          buffer_len, req_len);
    }
    if (!bytes.empty()) {
      std::memcpy(out_buffer, bytes.data(), bytes.size());
    }
  }
  API_END();
}

int FLC_EBMLoadFromFile(const char* filename, EBMHandle* out_handle) {
  API_BEGIN();
  CHECK_NOTNULL(filename);
  CHECK_NOTNULL(out_handle);
  *out_handle = nullptr;
  std::unique_ptr<Falcata::EBMModel> model;
  Falcata::LoadEBMFromFile(filename, &model);
  *out_handle = reinterpret_cast<EBMHandle>(model.release());
  API_END();
}

int FLC_EBMLoadFromBuffer(const char* buffer, int64_t buffer_len, EBMHandle* out_handle) {
  API_BEGIN();
  CHECK_NOTNULL(out_handle);
  *out_handle = nullptr;
  if (buffer_len < 0) {
    Falcata::Log::Fatal("FLC_EBMLoadFromBuffer: buffer_len must be >= 0.");
  }
  if (static_cast<uint64_t>(buffer_len) > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    Falcata::Log::Fatal("FLC_EBMLoadFromBuffer: buffer_len exceeds addressable size_t range.");
  }
  if (buffer_len > 0) {
    CHECK_NOTNULL(buffer);
  }
  std::unique_ptr<Falcata::EBMModel> model;
  Falcata::DeserializeEBM(buffer, static_cast<size_t>(buffer_len), &model);
  *out_handle = reinterpret_cast<EBMHandle>(model.release());
  API_END();
}

int FLC_EBMSetMetadataStrings(EBMHandle handle,
                              const char* const* feature_names,
                              int32_t num_feature_names,
                              int32_t class_label_type,
                              const char* const* class_labels,
                              int32_t num_class_labels) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  auto* model = reinterpret_cast<Falcata::EBMModel*>(handle);
  if (num_feature_names < 0 || num_class_labels < 0) {
    Falcata::Log::Fatal("FLC_EBMSetMetadataStrings: counts must be >= 0.");
  }
  if (num_feature_names > 0 && num_feature_names != model->num_features) {
    Falcata::Log::Fatal("FLC_EBMSetMetadataStrings: num_feature_names (%d) != num_features (%d).",
                        num_feature_names, model->num_features);
  }
  if (class_label_type < 0 || class_label_type > 4) {
    Falcata::Log::Fatal("FLC_EBMSetMetadataStrings: invalid class_label_type %d.",
                        class_label_type);
  }
  std::vector<std::string> new_fnames;
  if (num_feature_names > 0) {
    CHECK_NOTNULL(feature_names);
    new_fnames.reserve(static_cast<size_t>(num_feature_names));
    for (int32_t i = 0; i < num_feature_names; ++i) {
      CHECK_NOTNULL(feature_names[i]);
      new_fnames.emplace_back(feature_names[i]);
    }
  }
  std::vector<std::string> new_clabels;
  if (num_class_labels > 0) {
    CHECK_NOTNULL(class_labels);
    const int32_t expected_cls =
        (model->objective == Falcata::EBMObjective::kBinary)
            ? 2
            : ((model->objective == Falcata::EBMObjective::kMulticlass) ? model->num_class : 0);
    if (num_class_labels != expected_cls) {
      Falcata::Log::Fatal("FLC_EBMSetMetadataStrings: num_class_labels (%d) != expected (%d).",
                          num_class_labels, expected_cls);
    }
    new_clabels.reserve(static_cast<size_t>(num_class_labels));
    for (int32_t i = 0; i < num_class_labels; ++i) {
      CHECK_NOTNULL(class_labels[i]);
      new_clabels.emplace_back(class_labels[i]);
    }
  }
  model->feature_names = std::move(new_fnames);
  model->class_label_type = class_label_type;
  model->class_labels = std::move(new_clabels);
  API_END();
}

int FLC_EBMGetMetadataStrings(EBMHandle handle,
                              int32_t* out_num_feature_names,
                              int32_t* out_class_label_type,
                              int32_t* out_num_class_labels,
                              int64_t buffer_len,
                              int64_t* out_required_len,
                              char* out_buffer) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  const auto* model = reinterpret_cast<const Falcata::EBMModel*>(handle);
  if (out_num_feature_names != nullptr) {
    *out_num_feature_names = static_cast<int32_t>(model->feature_names.size());
  }
  if (out_class_label_type != nullptr) {
    *out_class_label_type = model->class_label_type;
  }
  if (out_num_class_labels != nullptr) {
    *out_num_class_labels = static_cast<int32_t>(model->class_labels.size());
  }
  if (buffer_len < 0) {
    Falcata::Log::Fatal("FLC_EBMGetMetadataStrings: buffer_len must be >= 0.");
  }
  // NUL-delimited concatenation: all feature_names followed by all class_labels
  size_t req = 0;
  for (const auto& s : model->feature_names) req += s.size() + 1;
  for (const auto& s : model->class_labels) req += s.size() + 1;
  if (out_required_len != nullptr) *out_required_len = static_cast<int64_t>(req);
  if (buffer_len > 0) {
    CHECK_NOTNULL(out_buffer);
    if (static_cast<size_t>(buffer_len) < req) {
      Falcata::Log::Fatal("FLC_EBMGetMetadataStrings: buffer_len (%" PRId64 ") < required (%zu).",
                          buffer_len, req);
    }
    size_t pos = 0;
    for (const auto& s : model->feature_names) {
      if (!s.empty()) std::memcpy(out_buffer + pos, s.data(), s.size());
      out_buffer[pos + s.size()] = '\0';
      pos += s.size() + 1;
    }
    for (const auto& s : model->class_labels) {
      if (!s.empty()) std::memcpy(out_buffer + pos, s.data(), s.size());
      out_buffer[pos + s.size()] = '\0';
      pos += s.size() + 1;
    }
  }
  API_END();
}
