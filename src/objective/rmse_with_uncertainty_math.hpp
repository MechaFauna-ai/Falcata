/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_RMSE_WITH_UNCERTAINTY_MATH_HPP_
#define FALCATA_SRC_OBJECTIVE_RMSE_WITH_UNCERTAINTY_MATH_HPP_

#include <Falcata/meta.h>

#include <cmath>

#ifndef __CUDACC__
#include <algorithm>
#endif

namespace Falcata {

#ifdef __CUDACC__
#define FALCATA_UQ_HD __host__ __device__ __forceinline__
#else
#define FALCATA_UQ_HD inline
#endif

// Bounds on log-standard-deviation s = log(sigma) so variance = exp(2 * s) stays
// within [exp(-30), exp(30)] ~= [9.36e-14, 1.07e13] without overflow/underflow.
constexpr double kUncertaintyLogStdMin = -15.0;
constexpr double kUncertaintyLogStdMax = 15.0;
constexpr double kUncertaintyInitVarFloor = 1e-6;
constexpr double kUncertaintyGradCap = 1e15;
constexpr double kUncertaintyHessMin = 1e-12;
constexpr double kUncertaintyHessMax = 1e15;
constexpr double kUncertaintyHalfLogTwoPi = 0.91893853320467274178;

FALCATA_UQ_HD double ClampUncertaintyLogStd(const double s) {
  if (std::isnan(s)) {
    return s;
  }
  if (s < kUncertaintyLogStdMin) {
    return kUncertaintyLogStdMin;
  }
  if (s > kUncertaintyLogStdMax) {
    return kUncertaintyLogStdMax;
  }
  return s;
}

FALCATA_UQ_HD double UncertaintyLogStdToVariance(const double log_std) {
  const double sc = ClampUncertaintyLogStd(log_std);
  return std::exp(2.0 * sc);
}

FALCATA_UQ_HD double GaussianNLLPointwise(const double y, const double mu, const double log_std) {
  const double sc = ClampUncertaintyLogStd(log_std);
  const double inv_var = std::exp(-2.0 * sc);
  const double diff = mu - y;
  return 0.5 * diff * diff * inv_var + sc + kUncertaintyHalfLogTwoPi;
}

FALCATA_UQ_HD double ClampUncertaintyGrad(const double g) {
  if (std::isnan(g)) {
    return 0.0;
  }
  if (g > kUncertaintyGradCap) {
    return kUncertaintyGradCap;
  }
  if (g < -kUncertaintyGradCap) {
    return -kUncertaintyGradCap;
  }
  return g;
}

FALCATA_UQ_HD double ClampUncertaintyHess(const double h) {
  if (std::isnan(h) || h < kUncertaintyHessMin) {
    return kUncertaintyHessMin;
  }
  if (h > kUncertaintyHessMax) {
    return kUncertaintyHessMax;
  }
  return h;
}

// Natural-gradient / Fisher-information gradients and Hessians for Gaussian NLL
// L(y; mu, s) = 0.5 * (y - mu)^2 * exp(-2s) + s + 0.5 * log(2*pi)
// matching Malinin et al. (ICLR 2021) / CatBoost RMSEWithUncertainty.
FALCATA_UQ_HD void GaussianNLLGradHess(const double y,
                                       const double mu,
                                       const double log_std,
                                       const double weight,
                                       score_t* g_mu,
                                       score_t* h_mu,
                                       score_t* g_log_std,
                                       score_t* h_log_std) {
  if (weight == 0.0) {
    *g_mu = 0.0f;
    *h_mu = 0.0f;
    *g_log_std = 0.0f;
    *h_log_std = 0.0f;
    return;
  }
  const double sc = ClampUncertaintyLogStd(log_std);
  const double inv_var = std::exp(-2.0 * sc);
  const double diff = mu - y;
  const double sq_std = diff * diff * inv_var;
  const double raw_g0 = diff * inv_var * weight;
  const double raw_h0 = inv_var * weight;
  double raw_g1 = (1.0 - sq_std) * weight;
  // Prevent unbounded drift past the log_std clamp boundaries: if log_std is already at/beyond
  // a boundary and the descent step (-g1) would push it further outside, zero the pushing gradient.
  if ((log_std <= kUncertaintyLogStdMin && raw_g1 > 0.0) ||
      (log_std >= kUncertaintyLogStdMax && raw_g1 < 0.0)) {
    raw_g1 = 0.0;
  }
  const double raw_h1 = 2.0 * weight;
  *g_mu = static_cast<score_t>(ClampUncertaintyGrad(raw_g0));
  *h_mu = static_cast<score_t>(ClampUncertaintyHess(raw_h0));
  *g_log_std = static_cast<score_t>(ClampUncertaintyGrad(raw_g1));
  *h_log_std = static_cast<score_t>(ClampUncertaintyHess(raw_h1));
}

#undef FALCATA_UQ_HD

}  // namespace Falcata

#endif  // FALCATA_SRC_OBJECTIVE_RMSE_WITH_UNCERTAINTY_MATH_HPP_
