/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>
#include <Falcata/config.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "c_api_internal.hpp"
#include "many_target/many_target.hpp"
#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif
#ifdef USE_METAL
#include "metal/metal_context.hpp"
#endif

namespace Common = Falcata::Common;
using Falcata::Config;
using Falcata::FLC_APIHandleException;
using Falcata::Log;

int FLC_ManyTargetImportance(const float* features, int32_t num_rows, int32_t num_features, const float* target_values,
                             const int64_t* target_indptr, const int32_t* target_indices, int32_t num_targets,
                             const int32_t* self_feature, const char* parameters, float* out_importance,
                             int32_t* out_num_trees) {
  API_BEGIN();
  CHECK_NOTNULL(features);
  CHECK_NOTNULL(target_values);
  CHECK_NOTNULL(out_importance);
  if ((target_indptr == nullptr) != (target_indices == nullptr)) {
    Log::Fatal("target_indptr and target_indices must both be set or both be null");
  }
  if (num_rows < 2 || num_features < 1 || num_targets < 1) {
    Log::Fatal("Need at least 2 rows, 1 feature and 1 target");
  }
  if (num_features > 65535) {
    Log::Fatal("At most 65535 features are supported, got %d", num_features);
  }
  Falcata::many_target::Params p;
  std::string boosting = "gbdt", device = "cpu";
  int seed = 0;
  // the forest's own defaults come first, so "boosting" is looked up before the other keys
  std::unordered_map<std::string, std::string> given;
  for (const auto& token : Common::Split(parameters == nullptr ? "" : parameters, " \t\n\r")) {
    const size_t eq = token.find('=');
    if (eq == std::string::npos || !given.emplace(token.substr(0, eq), token.substr(eq + 1)).second) {
      Log::Fatal("Malformed or repeated parameter: %s", token.c_str());
    }
  }
  static const std::unordered_set<std::string> kKnown = {"boosting",
                                                         "device_type",
                                                         "num_iterations",
                                                         "learning_rate",
                                                         "max_depth",
                                                         "feature_fraction_bynode",
                                                         "bagging_fraction",
                                                         "oob_early_stopping_window",
                                                         "seed",
                                                         "num_threads",
                                                         "gpu_device_id",
                                                         "max_concurrent_targets",
                                                         "num_repeats"};
  for (const auto& kv : given) {
    if (kKnown.count(kv.first) == 0) {
      Log::Fatal("Unknown parameter: %s", kv.first.c_str());
    }
  }
  Config::GetString(given, "boosting", &boosting);
  Config::GetString(given, "device_type", &device);
  p.forest = boosting == "rf";
  if (!p.forest && boosting != "gbdt") {
    Log::Fatal("boosting must be gbdt or rf, got %s", boosting.c_str());
  }
  if (p.forest) {
    p.num_trees = 1000;
  }
  Config::GetInt(given, "num_iterations", &p.num_trees);
  Config::GetDouble(given, "learning_rate", &p.learning_rate);
  Config::GetInt(given, "max_depth", &p.max_depth);
  Config::GetDouble(given, "feature_fraction_bynode", &p.feature_fraction);
  Config::GetDouble(given, "bagging_fraction", &p.subsample);
  Config::GetInt(given, "oob_early_stopping_window", &p.early_stop_window);
  Config::GetInt(given, "seed", &seed);
  Config::GetInt(given, "gpu_device_id", &p.gpu_device_id);
  Config::GetInt(given, "num_threads", &p.num_threads);
  Config::GetInt(given, "max_concurrent_targets", &p.max_concurrent_targets);
  Config::GetInt(given, "num_repeats", &p.num_repeats);
  p.seed = static_cast<uint64_t>(seed);
  if (p.num_trees < 1 || p.max_concurrent_targets < 0 || p.early_stop_window < 0) {
    Log::Fatal("num_iterations must be positive, max_concurrent_targets and oob_early_stopping_window not negative");
  }
  if (p.num_repeats < 1 || static_cast<int64_t>(p.num_repeats) * num_targets > INT32_MAX ||
      static_cast<int64_t>(p.num_repeats) * p.num_trees > INT32_MAX) {
    Log::Fatal("num_repeats must be positive, and num_repeats times num_targets or num_iterations must fit 32 bits");
  }
  if (!p.forest && (p.max_depth < 1 || p.max_depth > 4)) {
    Log::Fatal("Boosted many-target trees support max_depth 1 to 4, got %d", p.max_depth);
  }
  if (!(p.feature_fraction > 0.0 && p.feature_fraction <= 1.0) || !(p.subsample > 0.0 && p.subsample <= 1.0)) {
    Log::Fatal("Fractions must lie in (0, 1]");
  }
  if (self_feature != nullptr) {
    for (int t = 0; t < num_targets; ++t) {
      if (self_feature[t] >= num_features) {
        Log::Fatal("self_feature[%d] is out of range", t);
      }
    }
  }
  Falcata::many_target::RankedFeatures x;
  x.Build(features, num_rows, num_features);
  const Falcata::many_target::TargetSource y(target_values, target_indptr, target_indices, self_feature, num_rows,
                                             num_targets);
  if (device == "cuda") {
#ifdef USE_CUDA
    (p.forest ? Falcata::many_target::ForestCUDA : Falcata::many_target::BoostCUDA)(x, y, p, out_importance,
                                                                                    out_num_trees);
#else
    Log::Fatal("This Falcata build has no CUDA support");
#endif
  } else if (device == "metal") {
#ifdef USE_METAL
    (p.forest ? Falcata::many_target::ForestMetal : Falcata::many_target::BoostMetal)(x, y, p, out_importance,
                                                                                      out_num_trees);
#else
    Log::Fatal("This Falcata build has no Metal support");
#endif
  } else if (device == "auto") {
#ifdef USE_CUDA
    int dev_count = 0;
    const int64_t total_work = static_cast<int64_t>(num_rows) * static_cast<int64_t>(num_targets) *
                               static_cast<int64_t>(p.num_repeats);
    if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0 && total_work >= 32768LL) {
      (p.forest ? Falcata::many_target::ForestCUDA : Falcata::many_target::BoostCUDA)(x, y, p, out_importance,
                                                                                      out_num_trees);
    } else {
      (p.forest ? Falcata::many_target::ForestCPU : Falcata::many_target::BoostCPU)(x, y, p, out_importance,
                                                                                    out_num_trees);
    }
#elif defined(USE_METAL)
    const int64_t total_work = static_cast<int64_t>(num_rows) * static_cast<int64_t>(num_targets) *
                               static_cast<int64_t>(p.num_repeats);
    if (Falcata::metal::HasMetalDevice() && total_work >= 32768LL) {
      (p.forest ? Falcata::many_target::ForestMetal : Falcata::many_target::BoostMetal)(x, y, p, out_importance,
                                                                                        out_num_trees);
    } else {
      (p.forest ? Falcata::many_target::ForestCPU : Falcata::many_target::BoostCPU)(x, y, p, out_importance,
                                                                                    out_num_trees);
    }
#else
    (p.forest ? Falcata::many_target::ForestCPU : Falcata::many_target::BoostCPU)(x, y, p, out_importance,
                                                                                  out_num_trees);
#endif
  } else if (device == "cpu") {
    (p.forest ? Falcata::many_target::ForestCPU : Falcata::many_target::BoostCPU)(x, y, p, out_importance,
                                                                                  out_num_trees);
  } else {
    Log::Fatal("device_type must be cpu, cuda, metal, or auto, got %s", device.c_str());
  }
  API_END();
}
