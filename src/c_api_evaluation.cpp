/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <string>

#include "c_api_internal.hpp"
#include "evaluation/group_bootstrap.hpp"

using Falcata::FLC_APIHandleException;
using Falcata::Log;

int FLC_PairedGroupBootstrap(const double* label,
                             const double* pred_a,
                             const double* pred_b,
                             const double* weight,
                             const int64_t* group,
                             int32_t num_rows,
                             const char* metric,
                             int32_t num_replicates,
                             double confidence_level,
                             uint64_t seed,
                             int32_t device_mode,
                             int32_t gpu_device_id,
                             int32_t num_threads,
                             double* out_result,
                             int64_t* out_counts,
                             double* out_replicate_scores) {
  API_BEGIN();
  CHECK_NOTNULL(label);
  CHECK_NOTNULL(pred_a);
  CHECK_NOTNULL(pred_b);
  CHECK_NOTNULL(metric);
  CHECK_NOTNULL(out_result);
  CHECK_NOTNULL(out_counts);
  Falcata::group_bootstrap::Options options;
  const std::string name(metric);
  if (name == "rmse") {
    options.metric = Falcata::group_bootstrap::Metric::kRMSE;
  } else if (name == "pearson") {
    options.metric = Falcata::group_bootstrap::Metric::kPearson;
  } else {
    Log::Fatal("Paired group bootstrap: metric must be rmse or pearson, got %s", metric);
  }
  options.num_replicates = num_replicates;
  options.confidence_level = confidence_level;
  options.seed = seed;
  options.device_mode = device_mode;
  options.gpu_device_id = gpu_device_id;
  options.num_threads = num_threads;
  const auto r = Falcata::group_bootstrap::PairedGroupBootstrap({label, pred_a, pred_b, weight, group, num_rows},
                                                                options, out_replicate_scores);
  const double result[] = {r.score_a, r.score_b, r.difference, r.standard_error, r.lower, r.upper};
  const int64_t counts[] = {r.num_groups,      r.num_zero_weight_groups, r.num_valid,
                            r.num_zero_weight, r.num_constant_label,     r.num_constant_prediction};
  std::copy(std::begin(result), std::end(result), out_result);
  std::copy(std::begin(counts), std::end(counts), out_counts);
  API_END();
}

int FLC_GroupBootstrapDraw(int32_t num_groups, uint64_t seed, int32_t replicate, int32_t* out_groups) {
  API_BEGIN();
  CHECK_NOTNULL(out_groups);
  if (num_groups < 1 || replicate < 0) {
    Log::Fatal("num_groups must be positive and replicate not negative, got %d and %d", num_groups, replicate);
  }
  const uint64_t key = Falcata::group_bootstrap::ReplicateKey(seed, replicate);
  for (int32_t i = 0; i < num_groups; ++i) {
    out_groups[i] = Falcata::group_bootstrap::DrawGroup(key, i, num_groups);
  }
  API_END();
}
