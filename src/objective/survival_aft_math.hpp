/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_SURVIVAL_AFT_MATH_HPP_
#define FALCATA_SRC_OBJECTIVE_SURVIVAL_AFT_MATH_HPP_

#include <Falcata/meta.h>

#include <cmath>
#include <limits>

#ifdef __CUDACC__
#define FALCATA_HD __host__ __device__ __forceinline__
#else
#define FALCATA_HD inline
#endif

namespace Falcata {

enum class AFTDistType : int {
  kNormal = 0,
  kLogistic = 1,
  kExtreme = 2,
};

constexpr double kAFTMinGrad = -15.0;
constexpr double kAFTMaxGrad = 15.0;
constexpr double kAFTMinHess = 1e-16;
constexpr double kAFTMaxHess = 15.0;
constexpr double kAFTLogSqrt2Pi = 0.91893853320467274178;
constexpr double kAFTInvSqrt2 = 0.70710678118654752440;
constexpr double kAFTInvSqrt2Pi = 0.39894228040143267794;
constexpr double kAFTSqrt2OverPi = 0.79788456080286535588;

FALCATA_HD double AFTClamp(double v, double lo, double hi) {
  return (v < lo) ? lo : ((v > hi) ? hi : v);
}

FALCATA_HD bool AFTIsFinite(double v) {
#ifdef __CUDA_ARCH__
  return isfinite(v);
#else
  return std::isfinite(v);
#endif
}

FALCATA_HD double AFTInf() {
#ifdef __CUDA_ARCH__
  return __longlong_as_double(0x7ff0000000000000LL);
#else
  return std::numeric_limits<double>::infinity();
#endif
}

FALCATA_HD double AFTSigmoid(double z) {
  if (z >= 0.0) {
    const double e = exp(-z);
    return 1.0 / (1.0 + e);
  }
  const double e = exp(z);
  return e / (1.0 + e);
}

FALCATA_HD double AFTLog1pExp(double z) {
  if (z > 35.0) {
    return z;
  }
  if (z < -35.0) {
    return exp(z);
  }
  return log1p(exp(z));
}

// Overflow-free inverse Mills ratio r(z) = phi(z) / (1 - Phi(z)) for standard normal.
FALCATA_HD double AFTNormalHazard(double z) {
  if (z <= -30.0) {
    return 0.0;
  }
  if (z >= 25.0) {
    // Continued fraction / asymptotic expansion: r(z) = z + 1/z - 2/z^3 + 10/z^5
    const double inv = 1.0 / z;
    const double inv2 = inv * inv;
    return z + inv * (1.0 - inv2 * (2.0 - 10.0 * inv2));
  }
#ifdef __CUDA_ARCH__
  if (z > 0.0) {
    return kAFTSqrt2OverPi / erfcx(z * kAFTInvSqrt2);
  }
#endif
  const double pdf = kAFTInvSqrt2Pi * exp(-0.5 * z * z);
  const double sf = 0.5 * erfc(z * kAFTInvSqrt2);
  return (sf > 1e-300) ? (pdf / sf) : (z + 1.0 / z);
}

// Negative log survival function -log(1 - Phi(z)) for standard normal.
FALCATA_HD double AFTNormalNegLogSF(double z) {
  if (z <= -30.0) {
    return 0.0;
  }
  if (z >= 25.0) {
    return 0.5 * z * z + log(z) + kAFTLogSqrt2Pi;
  }
#ifdef __CUDA_ARCH__
  if (z > 0.0) {
    const double x = z * kAFTInvSqrt2;
    return x * x - log(0.5 * erfcx(x));
  }
#endif
  const double sf = 0.5 * erfc(z * kAFTInvSqrt2);
  return (sf > 1e-300) ? -log(sf) : (0.5 * z * z + log(z) + kAFTLogSqrt2Pi);
}

FALCATA_HD double AFTDistPDF(AFTDistType dist, double z) {
  if (dist == AFTDistType::kNormal) {
    return kAFTInvSqrt2Pi * exp(-0.5 * z * z);
  } else if (dist == AFTDistType::kLogistic) {
    const double s = AFTSigmoid(z);
    return s * (1.0 - s);
  } else {
    if (z > 30.0 || z < -700.0) {
      return 0.0;
    }
    const double ez = exp(z);
    return (ez > 700.0) ? 0.0 : exp(z - ez);
  }
}

FALCATA_HD double AFTDistPDFDeriv(AFTDistType dist, double z) {
  if (dist == AFTDistType::kNormal) {
    return -z * AFTDistPDF(dist, z);
  } else if (dist == AFTDistType::kLogistic) {
    const double s = AFTSigmoid(z);
    return s * (1.0 - s) * (1.0 - 2.0 * s);
  } else {
    if (z > 30.0 || z < -700.0) {
      return 0.0;
    }
    const double ez = exp(z);
    if (ez > 700.0) {
      return 0.0;
    }
    return (1.0 - ez) * exp(z - ez);
  }
}

FALCATA_HD double AFTDistCDF(AFTDistType dist, double z) {
  if (dist == AFTDistType::kNormal) {
    return 0.5 * erfc(-z * kAFTInvSqrt2);
  } else if (dist == AFTDistType::kLogistic) {
    return AFTSigmoid(z);
  } else {
    if (z > 30.0) {
      return 1.0;
    }
    if (z < -700.0) {
      return 0.0;
    }
    const double ez = exp(z);
    return (ez > 700.0) ? 1.0 : -expm1(-ez);
  }
}

FALCATA_HD double AFTDistSF(AFTDistType dist, double z) {
  if (dist == AFTDistType::kNormal) {
    return 0.5 * erfc(z * kAFTInvSqrt2);
  } else if (dist == AFTDistType::kLogistic) {
    return AFTSigmoid(-z);
  } else {
    if (z > 30.0) {
      return 0.0;
    }
    if (z < -700.0) {
      return 1.0;
    }
    const double ez = exp(z);
    return (ez > 700.0) ? 0.0 : exp(-ez);
  }
}

FALCATA_HD void ResolveAFTBounds(const label_t* labels,
                                 const label_t* label_upper_bound,
                                 data_size_t idx,
                                 double* y_lower,
                                 double* y_upper) {
  const double raw = static_cast<double>(labels[idx]);
  if (label_upper_bound != nullptr) {
    *y_lower = raw;
    *y_upper = static_cast<double>(label_upper_bound[idx]);
  } else {
    if (raw > 0.0) {
      *y_lower = raw;
      *y_upper = raw;
    } else {
      *y_lower = -raw;
      *y_upper = AFTInf();
    }
  }
}

FALCATA_HD void AFTRightCensoredGradHess(AFTDistType dist, double sigma, double z_l,
                                         double* out_g, double* out_h) {
  const double inv_s = 1.0 / sigma;
  if (dist == AFTDistType::kNormal) {
    const double r = AFTNormalHazard(z_l);
    *out_g = -inv_s * r;
    *out_h = (inv_s * inv_s) * r * (r - z_l);
  } else if (dist == AFTDistType::kLogistic) {
    const double s = AFTSigmoid(z_l);
    *out_g = -inv_s * s;
    *out_h = (inv_s * inv_s) * s * (1.0 - s);
  } else {
    const double ez = exp(AFTClamp(z_l, -700.0, 20.0));
    *out_g = -inv_s * ez;
    *out_h = (inv_s * inv_s) * ez;
  }
}

FALCATA_HD void AFTLeftCensoredGradHess(AFTDistType dist, double sigma, double z_u,
                                        double* out_g, double* out_h) {
  const double inv_s = 1.0 / sigma;
  if (dist == AFTDistType::kNormal) {
    const double q = AFTNormalHazard(-z_u);
    *out_g = inv_s * q;
    *out_h = (inv_s * inv_s) * q * (q + z_u);
  } else if (dist == AFTDistType::kLogistic) {
    const double s = AFTSigmoid(z_u);
    *out_g = inv_s * (1.0 - s);
    *out_h = (inv_s * inv_s) * s * (1.0 - s);
  } else {
    if (z_u < -30.0) {
      *out_g = inv_s;
      *out_h = kAFTMinHess;
    } else if (z_u > 6.0) {
      *out_g = 0.0;
      *out_h = kAFTMinHess;
    } else {
      const double ez = exp(z_u);
      const double denom = -expm1(-ez);
      const double q = (denom > 1e-300) ? (ez * exp(-ez) / denom) : 1.0;
      *out_g = inv_s * q;
      *out_h = (inv_s * inv_s) * q * (q + ez - 1.0);
    }
  }
}

FALCATA_HD void AFTGradHess(AFTDistType dist, double sigma, double y_lower, double y_upper,
                            double score, double* out_g, double* out_h) {
  const double inv_s = 1.0 / sigma;
  const bool upper_inf = !AFTIsFinite(y_upper);
  const bool lower_zero = (y_lower <= 0.0);
  double g = 0.0;
  double h = kAFTMinHess;

  if (!upper_inf && !lower_zero && y_lower == y_upper) {
    // Uncensored observation at t = y_lower > 0.
    const double z = (log(y_lower) - score) * inv_s;
    if (dist == AFTDistType::kNormal) {
      g = -z * inv_s;
      h = inv_s * inv_s;
    } else if (dist == AFTDistType::kLogistic) {
      const double s = AFTSigmoid(z);
      g = (1.0 - 2.0 * s) * inv_s;
      h = 2.0 * s * (1.0 - s) * inv_s * inv_s;
    } else {
      const double ez = exp(AFTClamp(z, -700.0, 20.0));
      g = (1.0 - ez) * inv_s;
      h = ez * inv_s * inv_s;
    }
  } else if (upper_inf && !lower_zero) {
    // Right-censored: T >= y_lower
    const double z_l = (log(y_lower) - score) * inv_s;
    AFTRightCensoredGradHess(dist, sigma, z_l, &g, &h);
  } else if (lower_zero && !upper_inf) {
    // Left-censored: T <= y_upper
    const double z_u = (log(y_upper) - score) * inv_s;
    AFTLeftCensoredGradHess(dist, sigma, z_u, &g, &h);
  } else if (!lower_zero && !upper_inf && y_upper > y_lower) {
    // Interval-censored: y_lower <= T <= y_upper
    const double z_l = (log(y_lower) - score) * inv_s;
    const double z_u = (log(y_upper) - score) * inv_s;
    const double diff_cdf = (z_l > 0.0)
        ? (AFTDistSF(dist, z_l) - AFTDistSF(dist, z_u))
        : (AFTDistCDF(dist, z_u) - AFTDistCDF(dist, z_l));
    if (diff_cdf > 1e-15) {
      const double pdf_u = AFTDistPDF(dist, z_u);
      const double pdf_l = AFTDistPDF(dist, z_l);
      const double dpdf_u = AFTDistPDFDeriv(dist, z_u);
      const double dpdf_l = AFTDistPDFDeriv(dist, z_l);
      const double r = (pdf_u - pdf_l) / diff_cdf;
      g = inv_s * r;
      h = (inv_s * inv_s) * (r * r - (dpdf_u - dpdf_l) / diff_cdf);
    } else if (z_l > 0.0) {
      AFTRightCensoredGradHess(dist, sigma, z_l, &g, &h);
    } else {
      AFTLeftCensoredGradHess(dist, sigma, z_u, &g, &h);
    }
  }

  if (!AFTIsFinite(g)) {
    g = 0.0;
  }
  if (!AFTIsFinite(h)) {
    h = kAFTMinHess;
  }
  *out_g = AFTClamp(g, kAFTMinGrad, kAFTMaxGrad);
  *out_h = AFTClamp(h, kAFTMinHess, kAFTMaxHess);
}

FALCATA_HD double AFTLossValue(AFTDistType dist, double sigma, double y_lower, double y_upper, double score) {
  const double inv_s = 1.0 / sigma;
  const bool upper_inf = !AFTIsFinite(y_upper);
  const bool lower_zero = (y_lower <= 0.0);

  if (!upper_inf && !lower_zero && y_lower == y_upper) {
    const double log_y = log(y_lower);
    const double z = (log_y - score) * inv_s;
    double neg_log_pdf = 0.0;
    if (dist == AFTDistType::kNormal) {
      neg_log_pdf = 0.5 * z * z + kAFTLogSqrt2Pi;
    } else if (dist == AFTDistType::kLogistic) {
      neg_log_pdf = -z + 2.0 * AFTLog1pExp(z);
    } else {
      const double ez = exp(AFTClamp(z, -700.0, 20.0));
      neg_log_pdf = ez - z;
    }
    return neg_log_pdf + log(sigma * y_lower);
  } else if (upper_inf && !lower_zero) {
    const double z_l = (log(y_lower) - score) * inv_s;
    if (dist == AFTDistType::kNormal) {
      return AFTNormalNegLogSF(z_l);
    } else if (dist == AFTDistType::kLogistic) {
      return AFTLog1pExp(z_l);
    } else {
      return exp(AFTClamp(z_l, -700.0, 20.0));
    }
  } else if (lower_zero && !upper_inf) {
    const double z_u = (log(y_upper) - score) * inv_s;
    if (dist == AFTDistType::kNormal) {
      return AFTNormalNegLogSF(-z_u);
    } else if (dist == AFTDistType::kLogistic) {
      return AFTLog1pExp(-z_u);
    } else {
      if (z_u < -30.0) {
        return -z_u;
      }
      const double cdf = AFTDistCDF(dist, z_u);
      return (cdf > 1e-300) ? -log(cdf) : -z_u;
    }
  } else if (!lower_zero && !upper_inf && y_upper > y_lower) {
    const double z_l = (log(y_lower) - score) * inv_s;
    const double z_u = (log(y_upper) - score) * inv_s;
    const double diff_cdf = (z_l > 0.0)
        ? (AFTDistSF(dist, z_l) - AFTDistSF(dist, z_u))
        : (AFTDistCDF(dist, z_u) - AFTDistCDF(dist, z_l));
    if (diff_cdf > 1e-300) {
      return -log(diff_cdf);
    }
    return (z_l > 0.0)
        ? AFTLossValue(dist, sigma, y_lower, AFTInf(), score)
        : AFTLossValue(dist, sigma, 0.0, y_upper, score);
  }
  return 0.0;
}

}  // namespace Falcata

#undef FALCATA_HD

#endif  // FALCATA_SRC_OBJECTIVE_SURVIVAL_AFT_MATH_HPP_
