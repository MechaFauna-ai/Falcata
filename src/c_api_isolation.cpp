/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>
#include <Falcata/isolation_forest.h>

#include <cinttypes>
#include <cstring>
#include <limits>
#include <memory>
#include <string>

#include "c_api_internal.hpp"

using Falcata::FLC_APIHandleException;

int FLC_IsolationForestFit(const float* data_row_major,
                           int64_t nrow,
                           int32_t ncol,
                           int32_t num_trees,
                           int32_t max_samples,
                           int32_t max_depth,
                           int32_t min_samples_leaf,
                           int32_t split_axis,
                           int32_t oblique_num_features,
                           int32_t use_cuda,
                           int32_t gpu_device_id,
                           uint64_t seed,
                           int32_t num_threads,
                           IsolationForestHandle* out_handle) {
  API_BEGIN();
  CHECK_NOTNULL(out_handle);
  *out_handle = nullptr;
  std::unique_ptr<Falcata::IsolationForestModel> model;
  Falcata::FitIsolationForest(data_row_major, nrow, ncol, num_trees, max_samples, max_depth,
                              min_samples_leaf, split_axis, oblique_num_features, use_cuda,
                              gpu_device_id, seed, num_threads, &model);
  *out_handle = reinterpret_cast<IsolationForestHandle>(model.release());
  API_END();
}

int FLC_IsolationForestFitEx(const float* data_row_major,
                             int64_t nrow,
                             int32_t ncol,
                             int32_t num_trees,
                             int32_t max_samples,
                             int32_t max_depth,
                             int32_t min_samples_leaf,
                             int32_t split_axis,
                             int32_t oblique_num_features,
                             int32_t max_features,
                             int32_t bootstrap,
                             int32_t use_cuda,
                             int32_t gpu_device_id,
                             uint64_t seed,
                             int32_t num_threads,
                             IsolationForestHandle* out_handle) {
  API_BEGIN();
  CHECK_NOTNULL(out_handle);
  *out_handle = nullptr;
  std::unique_ptr<Falcata::IsolationForestModel> model;
  Falcata::FitIsolationForestEx(data_row_major, nrow, ncol, num_trees, max_samples, max_depth,
                                min_samples_leaf, split_axis, oblique_num_features, max_features,
                                bootstrap, use_cuda, gpu_device_id, seed, num_threads, &model);
  *out_handle = reinterpret_cast<IsolationForestHandle>(model.release());
  API_END();
}

int FLC_IsolationForestScore(IsolationForestHandle handle,
                             const float* data_row_major,
                             int64_t nrow,
                             int32_t ncol,
                             int32_t use_cuda,
                             int32_t num_threads,
                             double* out_scores) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  const auto* model = reinterpret_cast<const Falcata::IsolationForestModel*>(handle);
  Falcata::ScoreIsolationForest(*model, data_row_major, nrow, ncol, use_cuda, num_threads, out_scores);
  API_END();
}

int FLC_IsolationForestComputeOffset(const double* anomaly_scores,
                                     int64_t nrow,
                                     double contamination,
                                     double* out_offset) {
  API_BEGIN();
  CHECK_NOTNULL(out_offset);
  *out_offset = Falcata::ComputeIsolationForestOffset(anomaly_scores, nrow, contamination);
  API_END();
}

int FLC_IsolationForestSaveToFile(IsolationForestHandle handle,
                                  double offset,
                                  const char* filename) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(filename);
  const auto* model = reinterpret_cast<const Falcata::IsolationForestModel*>(handle);
  Falcata::SaveIsolationForestToFile(*model, offset, filename);
  API_END();
}

int FLC_IsolationForestSaveToBuffer(IsolationForestHandle handle,
                                    double offset,
                                    int64_t buffer_len,
                                    int64_t* out_len,
                                    char* out_buffer) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  if (buffer_len < 0) {
    Falcata::Log::Fatal("FLC_IsolationForestSaveToBuffer: buffer_len must be >= 0.");
  }
  const auto* model = reinterpret_cast<const Falcata::IsolationForestModel*>(handle);
  const size_t req_bytes = Falcata::ComputeIsolationForestSerializedBytes(*model);
  if (req_bytes > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
    Falcata::Log::Fatal("FLC_IsolationForestSaveToBuffer: serialized size exceeds INT64_MAX.");
  }
  const int64_t req_len = static_cast<int64_t>(req_bytes);
  *out_len = req_len;
  if (buffer_len > 0) {
    CHECK_NOTNULL(out_buffer);
    if (buffer_len < req_len) {
      Falcata::Log::Fatal("FLC_IsolationForestSaveToBuffer: buffer_len (%" PRId64 ") < required (%" PRId64 ").",
                          buffer_len, req_len);
    }
    std::string bytes;
    Falcata::SerializeIsolationForest(*model, offset, &bytes);
    if (static_cast<int64_t>(bytes.size()) != req_len) {
      Falcata::Log::Fatal("FLC_IsolationForestSaveToBuffer: serialized byte count mismatch.");
    }
    if (!bytes.empty()) {
      std::memcpy(out_buffer, bytes.data(), bytes.size());
    }
  }
  API_END();
}

int FLC_IsolationForestLoadFromFile(const char* filename,
                                    int32_t gpu_device_id,
                                    IsolationForestHandle* out_handle,
                                    double* out_offset) {
  API_BEGIN();
  CHECK_NOTNULL(filename);
  CHECK_NOTNULL(out_handle);
  *out_handle = nullptr;
  std::unique_ptr<Falcata::IsolationForestModel> model;
  double offset = -0.5;
  Falcata::LoadIsolationForestFromFile(filename, gpu_device_id, &model, &offset);
  *out_handle = reinterpret_cast<IsolationForestHandle>(model.release());
  if (out_offset != nullptr) {
    *out_offset = offset;
  }
  API_END();
}

int FLC_IsolationForestLoadFromBuffer(const char* buffer,
                                      int64_t buffer_len,
                                      int32_t gpu_device_id,
                                      IsolationForestHandle* out_handle,
                                      double* out_offset) {
  API_BEGIN();
  CHECK_NOTNULL(out_handle);
  *out_handle = nullptr;
  if (buffer_len < 0) {
    Falcata::Log::Fatal("FLC_IsolationForestLoadFromBuffer: buffer_len must be >= 0.");
  }
  if (static_cast<uint64_t>(buffer_len) > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    Falcata::Log::Fatal("FLC_IsolationForestLoadFromBuffer: buffer_len exceeds addressable size_t range.");
  }
  if (buffer_len > 0) {
    CHECK_NOTNULL(buffer);
  }
  std::unique_ptr<Falcata::IsolationForestModel> model;
  double offset = -0.5;
  Falcata::DeserializeIsolationForest(buffer, static_cast<size_t>(buffer_len), gpu_device_id, &model, &offset);
  *out_handle = reinterpret_cast<IsolationForestHandle>(model.release());
  if (out_offset != nullptr) {
    *out_offset = offset;
  }
  API_END();
}

int FLC_IsolationForestGetMetadata(IsolationForestHandle handle,
                                   int32_t* out_num_trees,
                                   int32_t* out_max_samples,
                                   int32_t* out_effective_samples,
                                   int32_t* out_max_depth,
                                   int32_t* out_min_samples_leaf,
                                   int32_t* out_split_axis,
                                   int32_t* out_oblique_num_features,
                                   int32_t* out_num_features,
                                   uint64_t* out_seed) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  const auto* model = reinterpret_cast<const Falcata::IsolationForestModel*>(handle);
  if (out_num_trees != nullptr) *out_num_trees = model->num_trees;
  if (out_max_samples != nullptr) *out_max_samples = model->max_samples;
  if (out_effective_samples != nullptr) *out_effective_samples = model->effective_samples;
  if (out_max_depth != nullptr) *out_max_depth = model->max_depth;
  if (out_min_samples_leaf != nullptr) *out_min_samples_leaf = model->min_samples_leaf;
  if (out_split_axis != nullptr) *out_split_axis = model->split_axis;
  if (out_oblique_num_features != nullptr) *out_oblique_num_features = model->oblique_num_features;
  if (out_num_features != nullptr) *out_num_features = model->num_features;
  if (out_seed != nullptr) *out_seed = model->seed;
  API_END();
}

int FLC_IsolationForestFree(IsolationForestHandle handle) {
  API_BEGIN();
  delete reinterpret_cast<Falcata::IsolationForestModel*>(handle);
  API_END();
}
