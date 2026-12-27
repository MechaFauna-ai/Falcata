/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>
#include <Falcata/catset_forest.h>
#include <Falcata/utils/log.h>

#include <cinttypes>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "c_api_internal.hpp"

using Falcata::CatSetColumnView;
using Falcata::CatSetConfig;
using Falcata::CatSetForestModel;
using Falcata::FLC_APIHandleException;

namespace {

inline CatSetForestModel* CheckCatSetHandle(CatSetForestHandle handle, const char* fn_name) {
  if (handle == nullptr) {
    Falcata::Log::Fatal("%s: null CatSetForestHandle.", fn_name);
  }
  return reinterpret_cast<CatSetForestModel*>(handle);
}

inline std::vector<CatSetColumnView> BuildColumnViews(int32_t num_set_features,
                                                      const int64_t* const* set_offsets,
                                                      const int32_t* const* set_tokens,
                                                      const int32_t* set_vocab_sizes,
                                                      const char* fn_name) {
  std::vector<CatSetColumnView> views;
  if (num_set_features < 0) {
    Falcata::Log::Fatal("%s: num_set_features must be >= 0.", fn_name);
  }
  if (num_set_features == 0) return views;
  if (set_offsets == nullptr || set_tokens == nullptr || set_vocab_sizes == nullptr) {
    Falcata::Log::Fatal("%s: set_offsets, set_tokens, and set_vocab_sizes must be non-null.", fn_name);
  }
  views.resize(static_cast<size_t>(num_set_features));
  for (int32_t c = 0; c < num_set_features; ++c) {
    views[static_cast<size_t>(c)] = CatSetColumnView{
        set_offsets[c], set_tokens[c], set_vocab_sizes[c]};
  }
  return views;
}

}  // namespace

int FLC_CatSetForestFit(const float* num_data_row_major,
                        int64_t nrow,
                        int32_t num_num_features,
                        const int64_t* const* set_offsets,
                        const int32_t* const* set_tokens,
                        const int32_t* set_vocab_sizes,
                        int32_t num_set_features,
                        const double* label,
                        const double* sample_weight,
                        int32_t objective,
                        int32_t boosting_type,
                        int32_t num_class,
                        int32_t num_trees,
                        int32_t max_depth,
                        int32_t max_leaves,
                        int32_t max_bins,
                        int32_t min_samples_leaf,
                        double min_sum_hessian_leaf,
                        double min_gain_to_split,
                        double learning_rate,
                        double lambda_l1,
                        double lambda_l2,
                        double subsample_fraction,
                        double colsample_fraction,
                        int32_t min_token_count,
                        int32_t max_selected_items,
                        double item_sampling_ratio,
                        double min_item_frequency,
                        int32_t use_cuda,
                        int32_t gpu_device_id,
                        uint64_t seed,
                        int32_t num_threads,
                        CatSetForestHandle* out_handle) {
  API_BEGIN();
  if (out_handle == nullptr) {
    Falcata::Log::Fatal("FLC_CatSetForestFit: out_handle is null.");
  }
  *out_handle = nullptr;

  auto views = BuildColumnViews(num_set_features, set_offsets, set_tokens, set_vocab_sizes,
                                "FLC_CatSetForestFit");

  CatSetConfig cfg;
  cfg.objective = objective;
  cfg.boosting_type = boosting_type;
  cfg.num_class = num_class;
  cfg.num_trees = num_trees;
  cfg.max_depth = max_depth;
  cfg.max_leaves = max_leaves;
  cfg.max_bins = max_bins;
  cfg.min_samples_leaf = min_samples_leaf;
  cfg.min_sum_hessian_leaf = min_sum_hessian_leaf;
  cfg.min_gain_to_split = min_gain_to_split;
  cfg.learning_rate = learning_rate;
  cfg.lambda_l1 = lambda_l1;
  cfg.lambda_l2 = lambda_l2;
  cfg.subsample_fraction = subsample_fraction;
  cfg.colsample_fraction = colsample_fraction;
  cfg.min_token_count = min_token_count;
  cfg.max_selected_items = max_selected_items;
  cfg.item_sampling_ratio = item_sampling_ratio;
  cfg.min_item_frequency = min_item_frequency;
  cfg.use_cuda = use_cuda;
  cfg.gpu_device_id = gpu_device_id;
  cfg.seed = seed;
  cfg.num_threads = num_threads;

  std::unique_ptr<CatSetForestModel> model;
  Falcata::FitCatSetForest(num_data_row_major, nrow, num_num_features,
                           views.empty() ? nullptr : views.data(), num_set_features,
                           label, sample_weight, cfg, &model);
  *out_handle = reinterpret_cast<CatSetForestHandle>(model.release());
  API_END();
}

int FLC_CatSetForestFree(CatSetForestHandle handle) {
  API_BEGIN();
  if (handle != nullptr) {
    delete reinterpret_cast<CatSetForestModel*>(handle);
  }
  API_END();
}

int FLC_CatSetForestPredict(CatSetForestHandle handle,
                            const float* num_data_row_major,
                            int64_t nrow,
                            int32_t num_num_features,
                            const int64_t* const* set_offsets,
                            const int32_t* const* set_tokens,
                            const int32_t* set_vocab_sizes,
                            int32_t num_set_features,
                            int32_t raw_score,
                            int32_t use_cuda,
                            int32_t num_threads,
                            double* out_preds) {
  API_BEGIN();
  const auto* model = CheckCatSetHandle(handle, "FLC_CatSetForestPredict");
  auto views = BuildColumnViews(num_set_features, set_offsets, set_tokens, set_vocab_sizes,
                                "FLC_CatSetForestPredict");
  Falcata::PredictCatSetForest(*model, num_data_row_major, nrow, num_num_features,
                               views.empty() ? nullptr : views.data(), num_set_features,
                               raw_score, use_cuda, num_threads, out_preds);
  API_END();
}

int FLC_CatSetForestGetInfo(CatSetForestHandle handle,
                            int32_t* out_num_trees,
                            int32_t* out_num_num_features,
                            int32_t* out_num_set_features,
                            int32_t* out_num_class,
                            int32_t* out_num_leaves_total,
                            int32_t* out_vocab_sizes,
                            double* out_feature_importances) {
  API_BEGIN();
  const auto* model = CheckCatSetHandle(handle, "FLC_CatSetForestGetInfo");
  if (out_num_trees != nullptr) *out_num_trees = model->config.num_trees;
  if (out_num_num_features != nullptr) *out_num_num_features = model->num_num_features;
  if (out_num_set_features != nullptr) *out_num_set_features = model->num_set_features;
  if (out_num_class != nullptr) *out_num_class = model->config.num_class;
  if (out_num_leaves_total != nullptr) *out_num_leaves_total = model->num_leaves_total;
  if (out_vocab_sizes != nullptr && !model->vocab_sizes.empty()) {
    std::memcpy(out_vocab_sizes, model->vocab_sizes.data(),
                model->vocab_sizes.size() * sizeof(int32_t));
  }
  if (out_feature_importances != nullptr && !model->feature_importances.empty()) {
    std::memcpy(out_feature_importances, model->feature_importances.data(),
                model->feature_importances.size() * sizeof(double));
  }
  API_END();
}

int FLC_CatSetForestGetConfig(CatSetForestHandle handle,
                              int32_t* out_objective,
                              int32_t* out_boosting_type,
                              int32_t* out_num_class,
                              int32_t* out_num_trees,
                              int32_t* out_max_depth,
                              int32_t* out_max_leaves,
                              int32_t* out_max_bins,
                              int32_t* out_min_samples_leaf,
                              double* out_min_sum_hessian_leaf,
                              double* out_min_gain_to_split,
                              double* out_learning_rate,
                              double* out_lambda_l1,
                              double* out_lambda_l2,
                              double* out_subsample_fraction,
                              double* out_colsample_fraction,
                              int32_t* out_min_token_count,
                              int32_t* out_max_selected_items,
                              double* out_item_sampling_ratio,
                              double* out_min_item_frequency,
                              uint64_t* out_seed) {
  API_BEGIN();
  const auto* model = CheckCatSetHandle(handle, "FLC_CatSetForestGetConfig");
  const auto& c = model->config;
  if (out_objective != nullptr) *out_objective = c.objective;
  if (out_boosting_type != nullptr) *out_boosting_type = c.boosting_type;
  if (out_num_class != nullptr) *out_num_class = c.num_class;
  if (out_num_trees != nullptr) *out_num_trees = c.num_trees;
  if (out_max_depth != nullptr) *out_max_depth = c.max_depth;
  if (out_max_leaves != nullptr) *out_max_leaves = c.max_leaves;
  if (out_max_bins != nullptr) *out_max_bins = c.max_bins;
  if (out_min_samples_leaf != nullptr) *out_min_samples_leaf = c.min_samples_leaf;
  if (out_min_sum_hessian_leaf != nullptr) *out_min_sum_hessian_leaf = c.min_sum_hessian_leaf;
  if (out_min_gain_to_split != nullptr) *out_min_gain_to_split = c.min_gain_to_split;
  if (out_learning_rate != nullptr) *out_learning_rate = c.learning_rate;
  if (out_lambda_l1 != nullptr) *out_lambda_l1 = c.lambda_l1;
  if (out_lambda_l2 != nullptr) *out_lambda_l2 = c.lambda_l2;
  if (out_subsample_fraction != nullptr) *out_subsample_fraction = c.subsample_fraction;
  if (out_colsample_fraction != nullptr) *out_colsample_fraction = c.colsample_fraction;
  if (out_min_token_count != nullptr) *out_min_token_count = c.min_token_count;
  if (out_max_selected_items != nullptr) *out_max_selected_items = c.max_selected_items;
  if (out_item_sampling_ratio != nullptr) *out_item_sampling_ratio = c.item_sampling_ratio;
  if (out_min_item_frequency != nullptr) *out_min_item_frequency = c.min_item_frequency;
  if (out_seed != nullptr) *out_seed = c.seed;
  API_END();
}

int FLC_CatSetForestSaveToFile(CatSetForestHandle handle, const char* filename) {
  API_BEGIN();
  const auto* model = CheckCatSetHandle(handle, "FLC_CatSetForestSaveToFile");
  Falcata::SaveCatSetForestToFile(*model, filename);
  API_END();
}

int FLC_CatSetForestSaveToBuffer(CatSetForestHandle handle,
                                 char* buffer,
                                 int64_t buffer_len,
                                 int64_t* out_len) {
  API_BEGIN();
  const auto* model = CheckCatSetHandle(handle, "FLC_CatSetForestSaveToBuffer");
  if (out_len == nullptr) {
    Falcata::Log::Fatal("FLC_CatSetForestSaveToBuffer: out_len is null.");
  }
  std::vector<char> bytes;
  Falcata::SerializeCatSetForest(*model, &bytes);
  const int64_t needed = static_cast<int64_t>(bytes.size());
  *out_len = needed;
  if (buffer_len == 0) {
    return 0;
  }
  if (buffer == nullptr || buffer_len < needed) {
    Falcata::Log::Fatal("FLC_CatSetForestSaveToBuffer: buffer too small (%" PRId64 " < %" PRId64 ").",
                        buffer_len, needed);
  }
  std::memcpy(buffer, bytes.data(), bytes.size());
  API_END();
}

int FLC_CatSetForestLoadFromFile(const char* filename,
                                 int32_t gpu_device_id,
                                 CatSetForestHandle* out_handle) {
  API_BEGIN();
  if (out_handle == nullptr) {
    Falcata::Log::Fatal("FLC_CatSetForestLoadFromFile: out_handle is null.");
  }
  *out_handle = nullptr;
  std::unique_ptr<CatSetForestModel> model;
  Falcata::LoadCatSetForestFromFile(filename, &model);
  model->config.gpu_device_id = gpu_device_id;
  *out_handle = reinterpret_cast<CatSetForestHandle>(model.release());
  API_END();
}

int FLC_CatSetForestLoadFromBuffer(const char* buffer,
                                   int64_t buffer_len,
                                   int32_t gpu_device_id,
                                   CatSetForestHandle* out_handle) {
  API_BEGIN();
  if (out_handle == nullptr) {
    Falcata::Log::Fatal("FLC_CatSetForestLoadFromBuffer: out_handle is null.");
  }
  *out_handle = nullptr;
  std::unique_ptr<CatSetForestModel> model;
  Falcata::DeserializeCatSetForest(buffer, buffer_len, &model);
  model->config.gpu_device_id = gpu_device_id;
  *out_handle = reinterpret_cast<CatSetForestHandle>(model.release());
  API_END();
}

int FLC_CatSetForestSetVocab(CatSetForestHandle handle,
                             int32_t col_idx,
                             int32_t is_string,
                             const char* const* tokens,
                             int32_t num_tokens) {
  API_BEGIN();
  auto* model = CheckCatSetHandle(handle, "FLC_CatSetForestSetVocab");
  if (col_idx < 0 || col_idx >= model->num_set_features) {
    Falcata::Log::Fatal("FLC_CatSetForestSetVocab: col_idx=%d out of [0, %d).",
                        col_idx, model->num_set_features);
  }
  if (num_tokens < 0 || num_tokens > model->vocab_sizes[static_cast<size_t>(col_idx)]) {
    Falcata::Log::Fatal("FLC_CatSetForestSetVocab: num_tokens=%d out of [0, %d].",
                        num_tokens, model->vocab_sizes[static_cast<size_t>(col_idx)]);
  }
  if (num_tokens > 0 && tokens == nullptr) {
    Falcata::Log::Fatal("FLC_CatSetForestSetVocab: tokens is null while num_tokens=%d.", num_tokens);
  }
  model->col_is_string.resize(static_cast<size_t>(model->num_set_features), 0u);
  model->vocab_tokens.resize(static_cast<size_t>(model->num_set_features));
  model->col_is_string[static_cast<size_t>(col_idx)] = (is_string != 0) ? 1u : 0u;
  auto& dst = model->vocab_tokens[static_cast<size_t>(col_idx)];
  dst.clear();
  dst.reserve(static_cast<size_t>(num_tokens));
  for (int32_t k = 0; k < num_tokens; ++k) {
    if (tokens[k] == nullptr) {
      Falcata::Log::Fatal("FLC_CatSetForestSetVocab: null token string at index %d.", k);
    }
    dst.emplace_back(tokens[k]);
  }
  API_END();
}

int FLC_CatSetForestGetVocab(CatSetForestHandle handle,
                             int32_t col_idx,
                             int32_t* out_is_string,
                             int32_t* out_num_tokens,
                             char* buffer,
                             int64_t buffer_len,
                             int64_t* out_buffer_len) {
  API_BEGIN();
  const auto* model = CheckCatSetHandle(handle, "FLC_CatSetForestGetVocab");
  if (col_idx < 0 || col_idx >= model->num_set_features) {
    Falcata::Log::Fatal("FLC_CatSetForestGetVocab: col_idx=%d out of [0, %d).",
                        col_idx, model->num_set_features);
  }
  const int32_t is_str = (col_idx < static_cast<int32_t>(model->col_is_string.size()))
                             ? static_cast<int32_t>(model->col_is_string[static_cast<size_t>(col_idx)])
                             : 0;
  const std::vector<std::string> empty_vec;
  const auto& toks = (col_idx < static_cast<int32_t>(model->vocab_tokens.size()))
                         ? model->vocab_tokens[static_cast<size_t>(col_idx)]
                         : empty_vec;
  if (out_is_string != nullptr) *out_is_string = is_str;
  if (out_num_tokens != nullptr) *out_num_tokens = static_cast<int32_t>(toks.size());

  int64_t needed = 0;
  for (const auto& s : toks) needed += static_cast<int64_t>(s.size()) + 1;
  if (out_buffer_len != nullptr) *out_buffer_len = needed;
  if (buffer_len == 0 || needed == 0) {
    return 0;
  }
  if (buffer == nullptr || buffer_len < needed) {
    Falcata::Log::Fatal("FLC_CatSetForestGetVocab: buffer too small (%" PRId64 " < %" PRId64 ").",
                        buffer_len, needed);
  }
  int64_t pos = 0;
  for (const auto& s : toks) {
    if (!s.empty()) {
      std::memcpy(buffer + pos, s.data(), s.size());
      pos += static_cast<int64_t>(s.size());
    }
    buffer[pos++] = '\0';
  }
  API_END();
}
