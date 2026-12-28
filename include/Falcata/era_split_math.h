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

/*! \brief Most gradient planes of a vector-leaf split search (config rejects more) */
constexpr int kEraMaxPlanes = 32;

/*!
 * \brief +1 / -1 / 0: the left child's output is larger than, smaller than, or (nearly) equal to the right child's
 * \param min_gap Smaller differences count as equal, see EraPlaneMinGap
 */
FLC_HOSTDEV inline int EraPlaneDirection(double left_g, double left_h, double right_g, double right_h, double l2,
                                         double min_gap) {
  const double left_out = (left_h + l2 > static_cast<double>(kEpsilon)) ? -left_g / (left_h + l2) : 0.0;
  const double right_out = (right_h + l2 > static_cast<double>(kEpsilon)) ? -right_g / (right_h + l2) : 0.0;
  const double abs_left = fabs(left_out);
  const double abs_right = fabs(right_out);
  double tolerance = 1e-12 * (abs_left > abs_right ? abs_left : abs_right);
  if (tolerance < min_gap) {
    tolerance = min_gap;
  }
  if (left_out > right_out + tolerance) {
    return 1;
  }
  return (left_out < right_out - tolerance) ? -1 : 0;
}

/*!
 * \brief Smallest difference between the outputs of the children that counts as a direction of one era: 1e-5 times the
 *        difference over all eras. The gradients of era_corr and era_sharpe sum to 0 in each era, so when all labelled
 *        rows of a target and era go to the same side, the era's difference is only single-precision rounding noise.
 */
FLC_HOSTDEV inline double EraPlaneMinGap(double pool_left_g, double pool_left_h, double pool_right_g,
                                         double pool_right_h, double l2) {
  const double left_out = (pool_left_h + l2 > static_cast<double>(kEpsilon)) ? pool_left_g / (pool_left_h + l2) : 0.0;
  const double right_out =
      (pool_right_h + l2 > static_cast<double>(kEpsilon)) ? pool_right_g / (pool_right_h + l2) : 0.0;
  return 1e-5 * fabs(left_out - right_out);
}

/*! \brief Gain of a split for one target, or 0 when a child has no labels of it (Hessian at most unlabelled) */
FLC_HOSTDEV inline double EraTargetGain(double left_g, double left_h, double right_g, double right_h, double l2,
                                        double unlabelled) {
  if (!(left_h > unlabelled && right_h > unlabelled)) {
    return 0.0;
  }
  const double g = left_g + right_g;
  return left_g * left_g / (left_h + l2) + right_g * right_g / (right_h + l2) - g * g / (left_h + right_h + l2);
}

/*!
 * \brief Accumulates the directional agreement of a vector-leaf split: per target, the net fraction of its active eras
 *        that agree with the direction of the pooled split (0 when most disagree), averaged over the targets with the
 *        pooled gains as weights. With one target this is the scalar agreement |sum_dir| / active eras.
 */
struct EraPlaneAgreement {
  double weighted_sum = 0.0;
  double weight_sum = 0.0;
  int common_agreeing = -1;  // the targets' agreeing eras while they all have the same agreement, else -2
  int num_eras = 1;

  /*! \param num_active_eras Eras with labels of the target in both children, at least era_split_min_eras: agreement in
   *         fewer eras than a split needs is not full agreement */
  FLC_HOSTDEV inline void Add(double plane_pool_gain, int pool_direction, int sum_era_directions, int num_active_eras) {
    if (!(plane_pool_gain > 0.0)) {
      return;
    }
    weight_sum += plane_pool_gain;
    const int net = pool_direction * sum_era_directions;
    const int agreeing = net > 0 ? net : 0;
    const bool same = common_agreeing == -1 || (common_agreeing == agreeing && num_eras == num_active_eras);
    common_agreeing = same ? agreeing : -2;
    num_eras = num_active_eras;
    if (agreeing > 0) {
      weighted_sum += plane_pool_gain * (static_cast<double>(agreeing) / static_cast<double>(num_active_eras));
    }
  }

  FLC_HOSTDEV inline double Value() const {
    if (common_agreeing >= 0) {  // exact, so that equal agreements tie and the mean gain decides
      return static_cast<double>(common_agreeing) / static_cast<double>(num_eras);
    }
    return (weight_sum > 0.0) ? weighted_sum / weight_sum : 0.0;
  }
};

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
