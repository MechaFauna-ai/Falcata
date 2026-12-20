/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>
#include <Falcata/isolation_forest.h>

#include <memory>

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

int FLC_IsolationForestFree(IsolationForestHandle handle) {
  API_BEGIN();
  delete reinterpret_cast<Falcata::IsolationForestModel*>(handle);
  API_END();
}
