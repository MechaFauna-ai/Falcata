/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include "feature_histogram.hpp"

namespace Falcata {

void FeatureHistogram::FuncForNumrical() {
  if (meta_->config->extra_trees) {
    if (meta_->config->monotone_constraints.empty()) {
      FuncForNumricalL1<true, false>();
    } else {
      FuncForNumricalL1<true, true>();
    }
  } else {
    if (meta_->config->monotone_constraints.empty()) {
      FuncForNumricalL1<false, false>();
    } else {
      FuncForNumricalL1<false, true>();
    }
  }
}

template <bool USE_RAND, bool USE_MC>
void FeatureHistogram::FuncForNumricalL1() {
  if (meta_->config->lambda_l1 > 0) {
    if (meta_->config->max_delta_step > 0) {
      FuncForNumricalL2<USE_RAND, USE_MC, true, true>();
    } else {
      FuncForNumricalL2<USE_RAND, USE_MC, true, false>();
    }
  } else {
    if (meta_->config->max_delta_step > 0) {
      FuncForNumricalL2<USE_RAND, USE_MC, false, true>();
    } else {
      FuncForNumricalL2<USE_RAND, USE_MC, false, false>();
    }
  }
}

template <bool USE_RAND, bool USE_MC, bool USE_L1, bool USE_MAX_OUTPUT>
void FeatureHistogram::FuncForNumricalL2() {
  if (meta_->config->path_smooth > kEpsilon) {
    FuncForNumricalL3<USE_RAND, USE_MC, USE_L1, USE_MAX_OUTPUT, true>();
  } else {
    FuncForNumricalL3<USE_RAND, USE_MC, USE_L1, USE_MAX_OUTPUT, false>();
  }
}

template <bool USE_RAND, bool USE_MC, bool USE_L1, bool USE_MAX_OUTPUT,
          bool USE_SMOOTHING, int MISSING_MODE, FeatureHistogram::BinScan SCAN>  // NOLINT(whitespace/indent_namespace)
void FeatureHistogram::ScanNumerical(
    double sum_gradient, double sum_hessian, data_size_t num_data,
    const FeatureConstraint* constraints, double parent_output,
    const uint64_t* occupied, SplitInfo* output) {
  int rand_threshold = 0;
  const double min_gain_shift =
      BeforeNumerical<USE_RAND, USE_L1, USE_MAX_OUTPUT, USE_SMOOTHING>(
          sum_gradient, sum_hessian, parent_output, num_data, output,
          &rand_threshold);
  if constexpr (MISSING_MODE == 0) {
    FindBestThresholdSequentially<USE_RAND, USE_MC, USE_L1,
                                  USE_MAX_OUTPUT, USE_SMOOTHING, true,
                                  true, false, SCAN>(
        sum_gradient, sum_hessian, num_data, constraints, min_gain_shift,
        output, rand_threshold, parent_output, occupied);
    FindBestThresholdSequentially<USE_RAND, USE_MC, USE_L1,
                                  USE_MAX_OUTPUT, USE_SMOOTHING, false,
                                  true, false, SCAN>(
        sum_gradient, sum_hessian, num_data, constraints, min_gain_shift,
        output, rand_threshold, parent_output, occupied);
  } else if constexpr (MISSING_MODE == 1) {
    FindBestThresholdSequentially<USE_RAND, USE_MC, USE_L1,
                                  USE_MAX_OUTPUT, USE_SMOOTHING, true,
                                  false, true, SCAN>(
        sum_gradient, sum_hessian, num_data, constraints, min_gain_shift,
        output, rand_threshold, parent_output, occupied);
    FindBestThresholdSequentially<USE_RAND, USE_MC, USE_L1,
                                  USE_MAX_OUTPUT, USE_SMOOTHING, false,
                                  false, true, SCAN>(
        sum_gradient, sum_hessian, num_data, constraints, min_gain_shift,
        output, rand_threshold, parent_output, occupied);
  } else if constexpr (MISSING_MODE == 2) {
    FindBestThresholdSequentially<USE_RAND, USE_MC, USE_L1,
                                  USE_MAX_OUTPUT, USE_SMOOTHING, true,
                                  false, false, SCAN>(
        sum_gradient, sum_hessian, num_data, constraints, min_gain_shift,
        output, rand_threshold, parent_output, occupied);
  } else {
    FindBestThresholdSequentially<USE_RAND, USE_MC, USE_L1,
                                  USE_MAX_OUTPUT, USE_SMOOTHING, true,
                                  false, false, SCAN>(
        sum_gradient, sum_hessian, num_data, constraints, min_gain_shift,
        output, rand_threshold, parent_output, occupied);
    output->default_left = false;
  }
}

template <bool USE_RAND, bool USE_MC, bool USE_L1, bool USE_MAX_OUTPUT,
          bool USE_SMOOTHING, int MISSING_MODE>  // NOLINT(whitespace/indent_namespace)
void FeatureHistogram::FindBestThresholdNumericalDispatch(
    FeatureHistogram* self, double sum_gradient, double sum_hessian,
    data_size_t num_data, const FeatureConstraint* constraints,
    double parent_output, SplitInfo* output) {
  self->ScanNumerical<USE_RAND, USE_MC, USE_L1, USE_MAX_OUTPUT, USE_SMOOTHING, MISSING_MODE, BinScan::kAll>(
      sum_gradient, sum_hessian, num_data, constraints, parent_output, nullptr, output);
}

template <bool USE_L1, bool USE_MAX_OUTPUT, bool USE_SMOOTHING, FeatureHistogram::BinScan SCAN>
void FeatureHistogram::ScanOccupied(double sum_gradient, double sum_hessian, data_size_t num_data,
                                    double parent_output, const uint64_t* occupied, SplitInfo* output) {
#define SCAN_MISSING_MODE(mode)                                                              \
  ScanNumerical<false, false, USE_L1, USE_MAX_OUTPUT, USE_SMOOTHING, mode, SCAN>(            \
      sum_gradient, sum_hessian, num_data, nullptr, parent_output, occupied, output)
  if (meta_->num_bin > 2 && meta_->missing_type == MissingType::Zero) {
    SCAN_MISSING_MODE(0);
  } else if (meta_->num_bin > 2 && meta_->missing_type == MissingType::NaN) {
    SCAN_MISSING_MODE(1);
  } else if (meta_->missing_type != MissingType::NaN) {
    SCAN_MISSING_MODE(2);
  } else {
    SCAN_MISSING_MODE(3);
  }
#undef SCAN_MISSING_MODE
}

void FeatureHistogram::FindBestThresholdOccupied(double sum_gradient, double sum_hessian, data_size_t num_data,
                                                 double parent_output, const uint64_t* occupied,
                                                 bool only_splittable, SplitInfo* output) {
  using ScanFn = void (FeatureHistogram::*)(double, double, data_size_t, double, const uint64_t*, SplitInfo*);
#define SCAN(l1, max_output, smoothing, scan) &FeatureHistogram::ScanOccupied<l1, max_output, smoothing, scan>
#define SCANS(scan)                                                              \
  {SCAN(false, false, false, scan), SCAN(false, false, true, scan),              \
    SCAN(false, true, false, scan), SCAN(false, true, true, scan),               \
    SCAN(true, false, false, scan), SCAN(true, false, true, scan),               \
    SCAN(true, true, false, scan), SCAN(true, true, true, scan)}
  static constexpr ScanFn kScans[2][8] = {SCANS(BinScan::kOccupied), SCANS(BinScan::kOccupiedUntilSplittable)};
#undef SCANS
#undef SCAN
  const Config* config = meta_->config;
  const int scan = (config->lambda_l1 > 0 ? 4 : 0) + (config->max_delta_step > 0 ? 2 : 0) +
                   (config->path_smooth > kEpsilon ? 1 : 0);
  output->default_left = true;
  output->gain = kMinScore;
  (this->*kScans[only_splittable ? 1 : 0][scan])(sum_gradient, sum_hessian + 2 * kEpsilon, num_data, parent_output,
                                                 occupied, output);
  output->gain *= meta_->penalty;
}

template <bool USE_RAND, bool USE_MC, bool USE_L1, bool USE_MAX_OUTPUT, bool USE_SMOOTHING>
void FeatureHistogram::FuncForNumricalL3() {
#define TEMPLATE_PREFIX USE_RAND, USE_MC, USE_L1, USE_MAX_OUTPUT, USE_SMOOTHING
  if (meta_->num_bin > 2 && meta_->missing_type != MissingType::None) {
    if (meta_->missing_type == MissingType::Zero) {
      find_best_threshold_fun_ =
          &FeatureHistogram::FindBestThresholdNumericalDispatch<TEMPLATE_PREFIX, 0>;
    } else {
      find_best_threshold_fun_ =
          &FeatureHistogram::FindBestThresholdNumericalDispatch<TEMPLATE_PREFIX, 1>;
    }
  } else {
    if (meta_->missing_type != MissingType::NaN) {
      find_best_threshold_fun_ =
          &FeatureHistogram::FindBestThresholdNumericalDispatch<TEMPLATE_PREFIX, 2>;
    } else {
      find_best_threshold_fun_ =
          &FeatureHistogram::FindBestThresholdNumericalDispatch<TEMPLATE_PREFIX, 3>;
    }
  }
#undef TEMPLATE_PREFIX
}

}  // namespace Falcata
