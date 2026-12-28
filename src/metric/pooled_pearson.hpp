/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_METRIC_POOLED_PEARSON_HPP_
#define FALCATA_SRC_METRIC_POOLED_PEARSON_HPP_

#include <algorithm>
#include <cmath>

namespace Falcata {

/*!
 * \brief Building blocks of the weighted Pearson correlation over all rows pooled together.
 *
 * Every moment is a weighted sum about some centre c near the data: w = sum(w), d = sum(w * (x - c)),
 * s = sum(w * (x - c)^2). The correlation does not depend on the centres, but the rounding error does: s - d^2 / w
 * loses the digits that s and d^2 / w share. Callers check WellCentered() and accumulate again about a better centre
 * when it fails.
 */
namespace pooled_pearson {

/*! \brief A power of two that brings max_abs into [0.5, 1), so that squares neither overflow nor lose precision. */
inline double UnitScale(double max_abs) {
  if (!(max_abs > 0.0)) {
    return 1.0;
  }
  int exponent = 0;
  std::frexp(max_abs, &exponent);
  return std::ldexp(1.0, std::min(-exponent, 1023));
}

/*!
 * \brief An offset to subtract from a column with values in [lo, hi], or 0. It is not 0 only if every subtraction is
 * exact (Sterbenz's lemma), so an offset that is large compared to the spread costs no precision later on.
 */
inline double ExactShift(double lo, double hi) {
  return (lo > 0.0 && hi <= 2.0 * lo) || (hi < 0.0 && lo >= 2.0 * hi) ? lo : 0.0;
}

/*! \brief sum(w * (x - mean_x) * (y - mean_y)) from sums about arbitrary centres. */
inline double CenteredSum(double w, double dx, double dy, double sxy) { return sxy - dx * (dy / w); }

/*! \brief Whether CenteredSum(w, d, d, s) keeps all but about three of its digits. False for a constant column. */
inline bool WellCentered(double w, double d, double s) { return CenteredSum(w, d, d, s) > 1e-3 * s; }

/*! \brief Correlation from centred sums of squares, both positive, and the centred cross product. NaN stays NaN. */
inline double Correlation(double sxx, double syy, double sxy) {
  const double r = sxy / (std::sqrt(sxx) * std::sqrt(syy));
  return r > 1.0 ? 1.0 : (r < -1.0 ? -1.0 : r);
}

}  // namespace pooled_pearson
}  // namespace Falcata

#endif  // FALCATA_SRC_METRIC_POOLED_PEARSON_HPP_
