/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 *
 * Shared host/device math for Era Splitting and Directional Era Splitting
 * (DeLise, arXiv:2309.14496). Defined once as __host__ __device__ helpers so
 * CPU and CUDA backends share identical scoring, tie-breaking, and bucket logic.
 */
#ifndef FALCATA_INCLUDE_FALCATA_ERA_SPLIT_MATH_H_
#define FALCATA_INCLUDE_FALCATA_ERA_SPLIT_MATH_H_

#include <Falcata/meta.h>
#include <Falcata/tree_split_math.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace Falcata {

enum class EraSplitMode : int {
  kNone = 0,
  kMean = 1,
  kBoltzmann = 2,
  kDirectional = 3,
  kDirectionalGain = 4,
};

constexpr int kEraSplitMaxBuckets = 256;

FLC_HOSTDEV inline EraSplitMode ParseEraSplitMode(const char* mode_str) {
  if (mode_str == nullptr) {
    return EraSplitMode::kNone;
  }
  // Minimal char-by-char comparison (host-only callers pass std::string::c_str()).
  const auto eq = [](const char* a, const char* b) -> bool {
    while (*a != '\0' && *b != '\0') {
      if (*a != *b) return false;
      ++a;
      ++b;
    }
    return *a == *b;
  };
  if (eq(mode_str, "mean")) return EraSplitMode::kMean;
  if (eq(mode_str, "boltzmann")) return EraSplitMode::kBoltzmann;
  if (eq(mode_str, "directional")) return EraSplitMode::kDirectional;
  if (eq(mode_str, "directional_gain")) return EraSplitMode::kDirectionalGain;
  return EraSplitMode::kNone;
}

/*! \brief Map dense sorted era index in [0, num_eras) to chronological bucket in [0, num_buckets). */
FLC_HOSTDEV inline int EraToBucket(const int era_idx, const int num_eras, const int num_buckets) {
  if (num_eras <= 0 || num_buckets <= 1) {
    return 0;
  }
  if (num_eras <= num_buckets) {
    return era_idx < 0 ? 0 : (era_idx >= num_eras ? num_eras - 1 : era_idx);
  }
  const int64_t b = (static_cast<int64_t>(era_idx) * static_cast<int64_t>(num_buckets)) /
                    static_cast<int64_t>(num_eras);
  if (b < 0) return 0;
  if (b >= num_buckets) return num_buckets - 1;
  return static_cast<int>(b);
}

FLC_HOSTDEV inline int ResolveEraNumBuckets(const int num_eras, const int era_split_buckets) {
  if (num_eras <= 0) {
    return 0;
  }
  const int cap = (era_split_buckets > 0) ? era_split_buckets : kEraSplitMaxBuckets;
  const int bounded_cap = cap < kEraSplitMaxBuckets ? cap : kEraSplitMaxBuckets;
  return num_eras < bounded_cap ? num_eras : bounded_cap;
}

FLC_HOSTDEV inline double EraLeafOutput(
    double sum_g, double sum_h, data_size_t cnt, double parent_out,
    double l1, double l2, double max_delta_step, double path_smooth) {
  if (cnt <= 0) {
    return parent_out;
  }
  if (!(sum_h + l2 > static_cast<double>(kEpsilon))) {
    return (path_smooth > static_cast<double>(kEpsilon))
               ? SplitGainMath::ApplyPathSmoothing(0.0, path_smooth, cnt, parent_out)
               : 0.0;
  }
  const bool use_max = (max_delta_step > 0.0);
  const bool use_smooth = (path_smooth > static_cast<double>(kEpsilon));
  if (use_max) {
    if (use_smooth) {
      return SplitGainMath::CalculateLeafOutput<true, true, true>(
          sum_g, sum_h, l1, l2, max_delta_step, path_smooth, cnt, parent_out);
    }
    return SplitGainMath::CalculateLeafOutput<true, true, false>(
        sum_g, sum_h, l1, l2, max_delta_step, path_smooth, cnt, parent_out);
  }
  if (use_smooth) {
    return SplitGainMath::CalculateLeafOutput<true, false, true>(
        sum_g, sum_h, l1, l2, max_delta_step, path_smooth, cnt, parent_out);
  }
  return SplitGainMath::CalculateLeafOutput<true, false, false>(
      sum_g, sum_h, l1, l2, max_delta_step, path_smooth, cnt, parent_out);
}

FLC_HOSTDEV inline double EraLeafGain(
    double sum_g, double sum_h, data_size_t cnt, double parent_out,
    double l1, double l2, double max_delta_step, double path_smooth) {
  if (cnt <= 0 || !(sum_h + l2 > static_cast<double>(kEpsilon))) {
    return 0.0;
  }
  const bool use_max = (max_delta_step > 0.0);
  const bool use_smooth = (path_smooth > static_cast<double>(kEpsilon));
  if (use_max) {
    if (use_smooth) {
      return SplitGainMath::LeafGain<true, true, true>(
          sum_g, sum_h, l1, l2, max_delta_step, path_smooth, cnt, parent_out);
    }
    return SplitGainMath::LeafGain<true, true, false>(
        sum_g, sum_h, l1, l2, max_delta_step, path_smooth, cnt, parent_out);
  }
  if (use_smooth) {
    return SplitGainMath::LeafGain<true, false, true>(
        sum_g, sum_h, l1, l2, max_delta_step, path_smooth, cnt, parent_out);
  }
  return SplitGainMath::LeafGain<true, false, false>(
      sum_g, sum_h, l1, l2, max_delta_step, path_smooth, cnt, parent_out);
}

FLC_HOSTDEV inline double EraLeafGainGivenOutput(
    double sum_g, double sum_h, double l1, double l2, double output) {
  if (!(sum_h + l2 > static_cast<double>(kEpsilon))) {
    return 0.0;
  }
  return SplitGainMath::LeafGainGivenOutput<true>(sum_g, sum_h, l1, l2, output);
}

struct EraSplitCandidate {
  double primary_score = -INFINITY;
  double secondary_score = -INFINITY;
  double pooled_gain = -INFINITY;
  double left_g = 0.0;
  double left_h = 0.0;
  double right_g = 0.0;
  double right_h = 0.0;
  double left_out = 0.0;
  double right_out = 0.0;
  data_size_t left_count = 0;
  data_size_t right_count = 0;
  int inner_feature = -1;
  uint32_t threshold_bin = 0;
  int8_t default_left = 1;
  int8_t valid = 0;
};
static_assert(std::is_trivially_copyable<EraSplitCandidate>::value,
              "EraSplitCandidate must remain trivially copyable for CUDA transfers");

/*! \brief Strict deterministic comparison for era-split candidates (tie-breaks by secondary score,
 *  then pooled_gain, then smaller inner_feature, then smaller threshold_bin, then default_left). */
FLC_HOSTDEV inline bool EraSplitIsBetter(const EraSplitCandidate& a, const EraSplitCandidate& b) {
  if (!a.valid) return false;
  if (!b.valid) return true;
  if (a.primary_score != b.primary_score) {
    return a.primary_score > b.primary_score;
  }
  if (a.secondary_score != b.secondary_score) {
    return a.secondary_score > b.secondary_score;
  }
  if (a.pooled_gain != b.pooled_gain) {
    return a.pooled_gain > b.pooled_gain;
  }
  if (a.inner_feature != b.inner_feature) {
    return a.inner_feature < b.inner_feature;
  }
  if (a.threshold_bin != b.threshold_bin) {
    return a.threshold_bin < b.threshold_bin;
  }
  return a.default_left > b.default_left;
}

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_ERA_SPLIT_MATH_H_
