/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_MULTI_QUANTILE_MATH_HPP_
#define FALCATA_SRC_OBJECTIVE_MULTI_QUANTILE_MATH_HPP_

#include <Falcata/meta.h>

#include <cmath>

namespace Falcata {

#ifdef __CUDACC__
#define FALCATA_MQ_HD __host__ __device__ __forceinline__
#else
#define FALCATA_MQ_HD inline
#endif

// Pinball (quantile) loss for residual diff = y - pred and quantile level alpha in (0, 1).
FALCATA_MQ_HD double PinballLossPointwise(const double label, const double score, const double alpha) {
  const double diff = label - score;
  if (diff >= 0.0) {
    return diff * alpha;
  }
  return -diff * (1.0 - alpha);
}

// Gradient of pinball loss w.r.t. score (matching RegressionQuantileloss convention).
FALCATA_MQ_HD score_t PinballGradPointwise(const double label, const double score,
                                           const double alpha, const double weight) {
  const score_t delta = static_cast<score_t>(score - label);
  const double g = (delta >= 0.0f) ? (1.0 - alpha) : -alpha;
  return static_cast<score_t>(g * weight);
}

// Insertion sort for non-crossing quantile rearrangement on a single row.
// Propagates NaN to the whole row if any quantile is NaN so CPU and CUDA agree bit-for-bit.
FALCATA_MQ_HD void SortQuantilesInPlace(double* row, const int num_quantiles) {
  for (int i = 0; i < num_quantiles; ++i) {
    if (std::isnan(row[i])) {
      const double nan_val = row[i];
      for (int j = 0; j < num_quantiles; ++j) {
        row[j] = nan_val;
      }
      return;
    }
  }
  for (int i = 1; i < num_quantiles; ++i) {
    const double key = row[i];
    int j = i - 1;
    while (j >= 0 && row[j] > key) {
      row[j + 1] = row[j];
      --j;
    }
    row[j + 1] = key;
  }
}

#undef FALCATA_MQ_HD

}  // namespace Falcata

#endif  // FALCATA_SRC_OBJECTIVE_MULTI_QUANTILE_MATH_HPP_
