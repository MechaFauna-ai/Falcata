/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_ENSEMBLE_TARGET_TRANSFORM_HPP_
#define FALCATA_SRC_BOOSTING_ENSEMBLE_TARGET_TRANSFORM_HPP_

#include <Falcata/meta.h>

#include <cstdint>
#include <vector>

namespace Falcata {

/*!
 * \brief Fixed, user-parameterised transform of a regression target.
 *
 * Trees are fitted with L2 on the transformed target. Their predictions are not inverted: sinh of a
 * predicted mean of asinh(y) is not the mean of y, and clipping has no inverse. Instead the
 * transformed prediction is a signal that TargetCalibration maps linearly onto the original target.
 */
struct EnsembleTargetTransform {
  enum class Kind : int { kNone = 0, kAsinh = 1, kClip = 2 };
  Kind kind = Kind::kNone;
  double scale = 1.0;  // kAsinh: asinh(y / scale)
  double lo = 0.0;     // kClip: min(max(y, lo), hi)
  double hi = 0.0;

  /*!
   * \brief Parse and validate a transform; calls Log::Fatal on an unknown name or bad parameters.
   * \param name nullptr, "" or "none" (no parameters), "asinh" (scale) or "clip" (lo, hi)
   */
  static EnsembleTargetTransform Parse(const char* name, const double* params, int num_params);

  /*! \brief Number of parameters the named transform takes; Log::Fatal on an unknown name. */
  static int NumParams(const char* name);

  double Apply(double y) const;

  bool operator==(const EnsembleTargetTransform& o) const {
    return kind == o.kind && scale == o.scale && lo == o.lo && hi == o.hi;
  }
};

/*! \brief Transform n targets; calls Log::Fatal when a target is not finite. */
template <typename InT, typename OutT>
void TransformEnsembleTarget(const EnsembleTargetTransform& transform, const InT* y, int64_t n, OutT* out);

/*! \brief Weighted least-squares line that maps a transformed prediction onto the original target. */
struct TargetCalibration {
  double slope = 0.0;
  double intercept = 0.0;
};

/*!
 * \brief Cross-fit TargetCalibration on out-of-fold predictions of a transformed target.
 *
 * Row i of out_oof_calibrated uses a line fitted only on the rows of the other folds. The returned
 * line is fitted on all out-of-fold rows and is the one to use on new data. The slope is never
 * negative: a signal that is constant, or that points the wrong way, calibrates to the mean of y.
 *
 * \param weights optional row weights (nullptr: 1)
 */
TargetCalibration CalibrateTransformedOOF(const double* y,
                                          const double* z_oof,
                                          const label_t* weights,
                                          const uint8_t* fold_ids,
                                          int64_t n_rows,
                                          int nfold,
                                          double* out_oof_calibrated);

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_ENSEMBLE_TARGET_TRANSFORM_HPP_
