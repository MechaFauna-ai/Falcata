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
          bool USE_SMOOTHING, int MISSING_MODE>  // NOLINT(whitespace/indent_namespace)
void FeatureHistogram::FindBestThresholdNumericalDispatch(
    FeatureHistogram* self, double sum_gradient, double sum_hessian,
    data_size_t num_data, const FeatureConstraint* constraints,
    double parent_output, SplitInfo* output) {
  int rand_threshold = 0;
  const double min_gain_shift =
      self->BeforeNumerical<USE_RAND, USE_L1, USE_MAX_OUTPUT, USE_SMOOTHING>(
          sum_gradient, sum_hessian, parent_output, num_data, output,
          &rand_threshold);
  if constexpr (MISSING_MODE == 0) {
    self->FindBestThresholdSequentially<USE_RAND, USE_MC, USE_L1,
                                        USE_MAX_OUTPUT, USE_SMOOTHING, true,
                                        true, false>(
        sum_gradient, sum_hessian, num_data, constraints, min_gain_shift,
        output, rand_threshold, parent_output);
    self->FindBestThresholdSequentially<USE_RAND, USE_MC, USE_L1,
                                        USE_MAX_OUTPUT, USE_SMOOTHING, false,
                                        true, false>(
        sum_gradient, sum_hessian, num_data, constraints, min_gain_shift,
        output, rand_threshold, parent_output);
  } else if constexpr (MISSING_MODE == 1) {
    self->FindBestThresholdSequentially<USE_RAND, USE_MC, USE_L1,
                                        USE_MAX_OUTPUT, USE_SMOOTHING, true,
                                        false, true>(
        sum_gradient, sum_hessian, num_data, constraints, min_gain_shift,
        output, rand_threshold, parent_output);
    self->FindBestThresholdSequentially<USE_RAND, USE_MC, USE_L1,
                                        USE_MAX_OUTPUT, USE_SMOOTHING, false,
                                        false, true>(
        sum_gradient, sum_hessian, num_data, constraints, min_gain_shift,
        output, rand_threshold, parent_output);
  } else if constexpr (MISSING_MODE == 2) {
    self->FindBestThresholdSequentially<USE_RAND, USE_MC, USE_L1,
                                        USE_MAX_OUTPUT, USE_SMOOTHING, true,
                                        false, false>(
        sum_gradient, sum_hessian, num_data, constraints, min_gain_shift,
        output, rand_threshold, parent_output);
  } else {
    self->FindBestThresholdSequentially<USE_RAND, USE_MC, USE_L1,
                                        USE_MAX_OUTPUT, USE_SMOOTHING, true,
                                        false, false>(
        sum_gradient, sum_hessian, num_data, constraints, min_gain_shift,
        output, rand_threshold, parent_output);
    output->default_left = false;
  }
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
