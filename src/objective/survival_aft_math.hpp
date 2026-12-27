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

// Gradient and Hessian caps matching XGBoost survival:aft for numerical stability.
// Note: for small sigma (e.g. sigma < 0.258 for Normal), the true uncensored Hessian
// 1 / sigma^2 exceeds kAFTMaxHess and is capped at 15.0.
constexpr double kAFTMinGrad = -15.0;
constexpr double kAFTMaxGrad = 15.0;
constexpr double kAFTMinHess = 1e-16;
constexpr double kAFTMaxHess = 15.0;
constexpr double kAFTLogSqrt2Pi = 0.91893853320467274178;
constexpr double kAFTInvSqrt2 = 0.70710678118654752440;
constexpr double kAFTInvSqrt2Pi = 0.39894228040143267794;
constexpr double kAFTSqrt2OverPi = 0.79788456080286535588;
constexpr double kAFTNarrowIntervalTol = 1e-6;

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

FALCATA_HD bool AFTIsNaN(double v) {
#ifdef __CUDA_ARCH__
  return isnan(v);
#else
  return std::isnan(v);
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
    // Asymptotic expansion: r(z) = z + 1/z - 2/z^3 + 10/z^5 - 74/z^7
    const double inv = 1.0 / z;
    const double inv2 = inv * inv;
    return z + inv * (1.0 - inv2 * (2.0 - inv2 * (10.0 - 74.0 * inv2)));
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

// Cancellation-free r(z) * (r(z) - z) for standard normal right/left-censored Hessian.
FALCATA_HD double AFTNormalHazardDeriv(double z, double r) {
  if (z >= 25.0) {
    const double inv = 1.0 / z;
    const double inv2 = inv * inv;
    const double r_minus_z = inv * (1.0 - inv2 * (2.0 - inv2 * (10.0 - 74.0 * inv2)));
    return r * r_minus_z;
  }
  return r * (r - z);
}

// Negative log survival function -log(1 - Phi(z)) for standard normal, continuous at z = 25.
FALCATA_HD double AFTNormalNegLogSF(double z) {
  if (z <= -30.0) {
    return 0.0;
  }
  if (z >= 25.0) {
    // 1 - Phi(z) ~ (phi(z) / z) * (1 - 1/z^2 + 3/z^4 - 15/z^6 + 105/z^8)
    const double inv2 = 1.0 / (z * z);
    const double corr = -inv2 * (1.0 - inv2 * (3.0 - inv2 * (15.0 - 105.0 * inv2)));
    return 0.5 * z * z + log(z) + kAFTLogSqrt2Pi - log1p(corr);
  }
#ifdef __CUDA_ARCH__
  if (z > 0.0) {
    const double x = z * kAFTInvSqrt2;
    return x * x - log(0.5 * erfcx(x));
  }
#endif
  const double sf = 0.5 * erfc(z * kAFTInvSqrt2);
  if (sf > 1e-300) {
    return -log(sf);
  }
  const double inv2 = 1.0 / (z * z);
  const double corr = -inv2 * (1.0 - inv2 * (3.0 - 15.0 * inv2));
  return 0.5 * z * z + log(z) + kAFTLogSqrt2Pi - log1p(corr);
}

FALCATA_HD double AFTNormalPDF(double z) {
  return kAFTInvSqrt2Pi * exp(-0.5 * z * z);
}

FALCATA_HD double AFTNormalCDF(double z) {
  return 0.5 * erfc(-z * kAFTInvSqrt2);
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

FALCATA_HD void AFTUncensoredGradHess(AFTDistType dist, double sigma, double z,
                                      double* out_g, double* out_h) {
  const double inv_s = 1.0 / sigma;
  if (dist == AFTDistType::kNormal) {
    *out_g = -z * inv_s;
    *out_h = inv_s * inv_s;
  } else if (dist == AFTDistType::kLogistic) {
    const double s = AFTSigmoid(z);
    const double oms = AFTSigmoid(-z);
    *out_g = (oms - s) * inv_s;
    *out_h = 2.0 * s * oms * inv_s * inv_s;
  } else {
    const double ez = exp(AFTClamp(z, -700.0, 20.0));
    *out_g = (1.0 - ez) * inv_s;
    *out_h = ez * inv_s * inv_s;
  }
}

FALCATA_HD void AFTRightCensoredGradHess(AFTDistType dist, double sigma, double z_l,
                                         double* out_g, double* out_h) {
  const double inv_s = 1.0 / sigma;
  if (dist == AFTDistType::kNormal) {
    const double r = AFTNormalHazard(z_l);
    *out_g = -inv_s * r;
    *out_h = (inv_s * inv_s) * AFTNormalHazardDeriv(z_l, r);
  } else if (dist == AFTDistType::kLogistic) {
    const double s = AFTSigmoid(z_l);
    const double oms = AFTSigmoid(-z_l);
    *out_g = -inv_s * s;
    *out_h = (inv_s * inv_s) * s * oms;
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
    *out_h = (inv_s * inv_s) * AFTNormalHazardDeriv(-z_u, q);
  } else if (dist == AFTDistType::kLogistic) {
    const double s = AFTSigmoid(z_u);
    const double oms = AFTSigmoid(-z_u);
    *out_g = inv_s * oms;
    *out_h = (inv_s * inv_s) * s * oms;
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

  if (!AFTIsFinite(score)) {
    *out_g = 0.0;
    *out_h = kAFTMinHess;
    return;
  }

  if (!upper_inf && !lower_zero && y_lower == y_upper) {
    // Uncensored observation at t = y_lower > 0.
    const double z = (log(y_lower) - score) * inv_s;
    AFTUncensoredGradHess(dist, sigma, z, &g, &h);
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
    const double delta = log1p((y_upper - y_lower) / y_lower) * inv_s;

    if (dist == AFTDistType::kLogistic) {
      // Exact cancellation-free closed form for Logistic intervals:
      // g = (1 - s_l - s_u) / sigma = (sigmoid(-z_l) - sigmoid(z_u)) / sigma,
      // h = (s_l * (1 - s_l) + s_u * (1 - s_u)) / sigma^2.
      const double s_l = AFTSigmoid(z_l);
      const double oms_l = AFTSigmoid(-z_l);
      const double s_u = AFTSigmoid(z_u);
      const double oms_u = AFTSigmoid(-z_u);
      g = (oms_l - s_u) * inv_s;
      h = (s_l * oms_l + s_u * oms_u) * inv_s * inv_s;
    } else if (delta < kAFTNarrowIntervalTol) {
      // Narrow interval: smoothly converges to the uncensored midpoint likelihood.
      const double z_mid = 0.5 * (z_l + z_u);
      AFTUncensoredGradHess(dist, sigma, z_mid, &g, &h);
    } else if (dist == AFTDistType::kNormal) {
      if (z_l >= 0.0) {
        const double nlsf_l = AFTNormalNegLogSF(z_l);
        const double nlsf_u = AFTNormalNegLogSF(z_u);
        const double d = nlsf_u - nlsf_l;
        if (d > 35.0) {
          AFTRightCensoredGradHess(dist, sigma, z_l, &g, &h);
        } else {
          const double q = exp(-d);
          const double omq = -expm1(-d);
          const double r_l = AFTNormalHazard(z_l);
          const double r_u = AFTNormalHazard(z_u);
          const double r = (q * r_u - r_l) / omq;
          g = inv_s * r;
          if (q <= 1e-12) {
            h = (inv_s * inv_s) * AFTNormalHazardDeriv(z_l, r_l);
          } else {
            h = (inv_s * inv_s) * (r * r - (-z_u * q * r_u + z_l * r_l) / omq);
          }
        }
      } else if (z_u <= 0.0) {
        const double nlcdf_u = AFTNormalNegLogSF(-z_u);
        const double nlcdf_l = AFTNormalNegLogSF(-z_l);
        const double d = nlcdf_l - nlcdf_u;
        if (d > 35.0) {
          AFTLeftCensoredGradHess(dist, sigma, z_u, &g, &h);
        } else {
          const double q = exp(-d);
          const double omq = -expm1(-d);
          const double r_u = AFTNormalHazard(-z_u);
          const double r_l = AFTNormalHazard(-z_l);
          const double r = (r_u - q * r_l) / omq;
          g = inv_s * r;
          if (q <= 1e-12) {
            h = (inv_s * inv_s) * AFTNormalHazardDeriv(-z_u, r_u);
          } else {
            h = (inv_s * inv_s) * (r * r - (-z_u * r_u + z_l * q * r_l) / omq);
          }
        }
      } else {
        // Interval straddles 0: well-conditioned direct CDF difference.
        const double diff_cdf = AFTNormalCDF(z_u) - AFTNormalCDF(z_l);
        const double pdf_u = AFTNormalPDF(z_u);
        const double pdf_l = AFTNormalPDF(z_l);
        const double dpdf_u = -z_u * pdf_u;
        const double dpdf_l = -z_l * pdf_l;
        const double r = (pdf_u - pdf_l) / diff_cdf;
        g = inv_s * r;
        h = (inv_s * inv_s) * (r * r - (dpdf_u - dpdf_l) / diff_cdf);
      }
    } else {
      // Extreme (Gumbel minimum) interval: exact cancellation-free form in d = e^{z_u} - e^{z_l}.
      if (z_l > 20.0) {
        AFTRightCensoredGradHess(dist, sigma, z_l, &g, &h);
      } else {
        const double e_l = (z_l < -700.0) ? 0.0 : exp(z_l);
        const double d = (z_u > 30.0)
            ? 1000.0
            : ((e_l > 0.0) ? (e_l * expm1(delta)) : exp(AFTClamp(z_u, -700.0, 30.0)));
        if (d > 35.0) {
          g = -inv_s * e_l;
          h = (inv_s * inv_s) * e_l;
        } else if (d < 1e-7) {
          const double r = (1.0 - 0.5 * d + (d * d) / 12.0) - e_l;
          g = inv_s * r;
          h = (inv_s * inv_s) * (e_l + 0.5 * d - (d * d) / 12.0);
        } else {
          const double ed = exp(-d);
          const double omq = -expm1(-d);
          const double r = (d * ed) / omq - e_l;
          g = inv_s * r;
          h = (inv_s * inv_s) * (e_l + (d * ed * (d + expm1(-d))) / (omq * omq));
        }
      }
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
      if (z > 700.0) {
        return AFTInf();
      }
      const double ez = (z < -700.0) ? 0.0 : exp(z);
      neg_log_pdf = ez - z;
    }
    return neg_log_pdf + log(sigma) + log_y;
  } else if (upper_inf && !lower_zero) {
    const double z_l = (log(y_lower) - score) * inv_s;
    if (dist == AFTDistType::kNormal) {
      return AFTNormalNegLogSF(z_l);
    } else if (dist == AFTDistType::kLogistic) {
      return AFTLog1pExp(z_l);
    } else {
      if (z_l > 700.0) {
        return AFTInf();
      }
      return (z_l < -700.0) ? 0.0 : exp(z_l);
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
      if (z_u > 6.0) {
        return 0.0;
      }
      const double cdf = -expm1(-exp(z_u));
      return (cdf > 1e-300) ? -log(cdf) : -z_u;
    }
  } else if (!lower_zero && !upper_inf && y_upper > y_lower) {
    const double z_l = (log(y_lower) - score) * inv_s;
    const double z_u = (log(y_upper) - score) * inv_s;
    const double delta = log1p((y_upper - y_lower) / y_lower) * inv_s;

    if (dist == AFTDistType::kLogistic) {
      const double log_om = (delta > 35.0) ? 0.0 : log(-expm1(-delta));
      return AFTLog1pExp(-z_u) + AFTLog1pExp(z_l) - log_om;
    } else if (delta < kAFTNarrowIntervalTol) {
      const double z_mid = 0.5 * (z_l + z_u);
      double neg_log_pdf = 0.0;
      if (dist == AFTDistType::kNormal) {
        neg_log_pdf = 0.5 * z_mid * z_mid + kAFTLogSqrt2Pi;
      } else {
        if (z_mid > 700.0) {
          return AFTInf();
        }
        const double ez = (z_mid < -700.0) ? 0.0 : exp(z_mid);
        neg_log_pdf = ez - z_mid;
      }
      return neg_log_pdf - log(delta);
    } else if (dist == AFTDistType::kNormal) {
      if (z_l >= 0.0) {
        const double nlsf_l = AFTNormalNegLogSF(z_l);
        const double nlsf_u = AFTNormalNegLogSF(z_u);
        const double d = nlsf_u - nlsf_l;
        return nlsf_l - ((d > 35.0) ? 0.0 : log(-expm1(-d)));
      } else if (z_u <= 0.0) {
        const double nlcdf_u = AFTNormalNegLogSF(-z_u);
        const double nlcdf_l = AFTNormalNegLogSF(-z_l);
        const double d = nlcdf_l - nlcdf_u;
        return nlcdf_u - ((d > 35.0) ? 0.0 : log(-expm1(-d)));
      } else {
        const double diff_cdf = AFTNormalCDF(z_u) - AFTNormalCDF(z_l);
        return -log(diff_cdf);
      }
    } else {
      // Extreme interval: -log(exp(-e_l) * (1 - exp(-(e_u - e_l)))) = e_l - log(-expm1(-d)).
      if (z_l > 700.0) {
        return AFTInf();
      }
      const double e_l = (z_l < -700.0) ? 0.0 : exp(z_l);
      if (z_u > 700.0) {
        return e_l;
      }
      if (z_u < -30.0) {
        const double log_om = (delta > 35.0) ? 0.0 : log(-expm1(-delta));
        return e_l - z_u - log_om;
      }
      const double d = (e_l > 0.0) ? (e_l * expm1(delta)) : exp(z_u);
      if (d > 35.0) {
        return e_l;
      }
      if (d < 1e-15) {
        const double log_om = (delta > 35.0) ? 0.0 : log(-expm1(-delta));
        return e_l - z_u - log_om;
      }
      return e_l - log(-expm1(-d));
    }
  }
  return 0.0;
}

}  // namespace Falcata

#undef FALCATA_HD

#endif  // FALCATA_SRC_OBJECTIVE_SURVIVAL_AFT_MATH_HPP_
