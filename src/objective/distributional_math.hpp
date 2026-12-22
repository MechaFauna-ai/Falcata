/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_DISTRIBUTIONAL_MATH_HPP_
#define FALCATA_SRC_OBJECTIVE_DISTRIBUTIONAL_MATH_HPP_

#include <Falcata/meta.h>

#include <cmath>
#include <string>

#ifndef __CUDACC__
#include <algorithm>
#endif

namespace Falcata {

#ifdef __CUDACC__
#define FALCATA_DIST_HD __host__ __device__ __forceinline__
#else
#define FALCATA_DIST_HD inline
#endif

enum class DistFamily : int {
  kNormal = 0,
  kStudentT = 1,
  kLaplace = 2,
  kLogNormal = 3,
  kGamma = 4,
  kNegBin = 5,
};

enum class DistScoringRule : int {
  kNLL = 0,
  kCRPS = 1,
};

constexpr double kDistLogScaleMin = -15.0;
constexpr double kDistLogScaleMax = 15.0;
constexpr double kDistLogShapeMin = -10.0;
constexpr double kDistLogShapeMax = 10.0;
constexpr double kDistLogDfMin = -5.0;
constexpr double kDistLogDfMax = 5.0;
constexpr double kDistGradCap = 1e15;
constexpr double kDistHessMin = 1e-6;
constexpr double kDistHessMax = 1e15;
constexpr double kDistInitVarFloor = 1e-6;
constexpr double kDistHalfLogTwoPi = 0.91893853320467274178;
constexpr double kDistLogTwo = 0.69314718055994530942;
constexpr double kDistLogPi = 1.14472988584940017414;
constexpr double kDistInvSqrtPi = 0.56418958354775628695;
constexpr double kDistInvSqrt2 = 0.70710678118654752440;
constexpr double kDistInvSqrt2Pi = 0.39894228040143267794;

FALCATA_DIST_HD int DistFamilyNumParams(DistFamily family) {
  return (family == DistFamily::kStudentT) ? 3 : 2;
}

inline bool TryParseDistFamily(const std::string& raw, DistFamily* out) {
  std::string s = raw;
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') {
      c = static_cast<char>(c - 'A' + 'a');
    }
  }
  if (s == "normal" || s == "gaussian") {
    *out = DistFamily::kNormal;
    return true;
  }
  if (s == "student_t" || s == "studentt" || s == "t") {
    *out = DistFamily::kStudentT;
    return true;
  }
  if (s == "laplace") {
    *out = DistFamily::kLaplace;
    return true;
  }
  if (s == "lognormal" || s == "log_normal") {
    *out = DistFamily::kLogNormal;
    return true;
  }
  if (s == "gamma") {
    *out = DistFamily::kGamma;
    return true;
  }
  if (s == "negbin" || s == "negative_binomial" || s == "nb") {
    *out = DistFamily::kNegBin;
    return true;
  }
  return false;
}

inline const char* DistFamilyToString(DistFamily family) {
  switch (family) {
    case DistFamily::kNormal:
      return "normal";
    case DistFamily::kStudentT:
      return "student_t";
    case DistFamily::kLaplace:
      return "laplace";
    case DistFamily::kLogNormal:
      return "lognormal";
    case DistFamily::kGamma:
      return "gamma";
    case DistFamily::kNegBin:
      return "negbin";
    default:
      return "normal";
  }
}

inline bool TryParseDistScoringRule(const std::string& raw, DistScoringRule* out) {
  std::string s = raw;
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') {
      c = static_cast<char>(c - 'A' + 'a');
    }
  }
  if (s == "nll" || s == "logscore" || s == "log_score") {
    *out = DistScoringRule::kNLL;
    return true;
  }
  if (s == "crps") {
    *out = DistScoringRule::kCRPS;
    return true;
  }
  return false;
}

inline const char* DistScoringRuleToString(DistScoringRule rule) {
  return (rule == DistScoringRule::kCRPS) ? "crps" : "nll";
}

inline bool DistFamilySupportsCRPS(DistFamily family) {
  return family == DistFamily::kNormal || family == DistFamily::kLaplace;
}

FALCATA_DIST_HD double DistClamp(double x, double lo, double hi) {
  if (std::isnan(x)) {
    return x;
  }
  if (x < lo) {
    return lo;
  }
  if (x > hi) {
    return hi;
  }
  return x;
}

FALCATA_DIST_HD double DistClampGrad(double g) {
  if (std::isnan(g)) {
    return 0.0;
  }
  if (g > kDistGradCap) {
    return kDistGradCap;
  }
  if (g < -kDistGradCap) {
    return -kDistGradCap;
  }
  return g;
}

FALCATA_DIST_HD double DistClampHess(double h) {
  if (std::isnan(h) || h < kDistHessMin) {
    return kDistHessMin;
  }
  if (h > kDistHessMax) {
    return kDistHessMax;
  }
  return h;
}

// Zero pushing gradient when raw channel is already at/beyond its clamp boundary.
FALCATA_DIST_HD double DistZeroBoundaryDrift(double raw_val, double lo, double hi, double g) {
  if ((raw_val <= lo && g > 0.0) || (raw_val >= hi && g < 0.0)) {
    return 0.0;
  }
  return g;
}

// Digamma psi_0(x) for x > 0 (accurate to < 1e-14 on CPU & CUDA).
FALCATA_DIST_HD double DistDigamma(double x) {
  double res = 0.0;
  while (x < 8.0) {
    res -= 1.0 / x;
    x += 1.0;
  }
  const double inv = 1.0 / x;
  const double inv2 = inv * inv;
  res += std::log(x) - 0.5 * inv -
         inv2 * (1.0 / 12.0 -
                 inv2 * (1.0 / 120.0 -
                         inv2 * (1.0 / 252.0 -
                                 inv2 * (1.0 / 240.0 - inv2 * (1.0 / 132.0)))));
  return res;
}

// Trigamma psi_1(x) for x > 0 (accurate to < 1e-14 on CPU & CUDA).
FALCATA_DIST_HD double DistTrigamma(double x) {
  double res = 0.0;
  while (x < 8.0) {
    res += 1.0 / (x * x);
    x += 1.0;
  }
  const double inv = 1.0 / x;
  const double inv2 = inv * inv;
  res += inv + 0.5 * inv2 +
         inv2 * inv *
             (1.0 / 6.0 -
              inv2 * (1.0 / 30.0 -
                      inv2 * (1.0 / 42.0 -
                              inv2 * (1.0 / 30.0 - inv2 * (5.0 / 66.0)))));
  return res;
}

// Tetragamma psi_2(x) for x > 0 (used for Student-t observed Hessian on df).
FALCATA_DIST_HD double DistTetragamma(double x) {
  double res = 0.0;
  while (x < 8.0) {
    res -= 2.0 / (x * x * x);
    x += 1.0;
  }
  const double inv = 1.0 / x;
  const double inv2 = inv * inv;
  res -= inv2 + inv2 * inv +
         inv2 * inv2 *
             (0.5 - inv2 * (1.0 / 6.0 - inv2 * (1.0 / 6.0 - inv2 * (0.3 - inv2 * (5.0 / 6.0)))));
  return res;
}

// Convert raw unconstrained channel vector -> natural distribution parameters.
FALCATA_DIST_HD void DistConvertOutput(DistFamily family, const double* raw, double* out) {
  switch (family) {
    case DistFamily::kNormal:
    case DistFamily::kLaplace:
    case DistFamily::kLogNormal: {
      out[0] = raw[0];
      out[1] = std::exp(DistClamp(raw[1], kDistLogScaleMin, kDistLogScaleMax));
      break;
    }
    case DistFamily::kStudentT: {
      out[0] = raw[0];
      out[1] = std::exp(DistClamp(raw[1], kDistLogScaleMin, kDistLogScaleMax));
      out[2] = 2.0 + std::exp(DistClamp(raw[2], kDistLogDfMin, kDistLogDfMax));
      break;
    }
    case DistFamily::kGamma:
    case DistFamily::kNegBin: {
      out[0] = std::exp(DistClamp(raw[0], kDistLogScaleMin, kDistLogScaleMax));
      out[1] = std::exp(DistClamp(raw[1], kDistLogShapeMin, kDistLogShapeMax));
      break;
    }
    default:
      out[0] = raw[0];
      out[1] = std::exp(DistClamp(raw[1], kDistLogScaleMin, kDistLogScaleMax));
      break;
  }
}

FALCATA_DIST_HD double DistNLLPointwise(DistFamily family, double y, const double* raw) {
  switch (family) {
    case DistFamily::kNormal: {
      const double mu = raw[0];
      const double sc = DistClamp(raw[1], kDistLogScaleMin, kDistLogScaleMax);
      const double inv_var = std::exp(-2.0 * sc);
      const double diff = mu - y;
      return 0.5 * diff * diff * inv_var + sc + kDistHalfLogTwoPi;
    }
    case DistFamily::kLaplace: {
      const double mu = raw[0];
      const double sc = DistClamp(raw[1], kDistLogScaleMin, kDistLogScaleMax);
      const double inv_b = std::exp(-sc);
      return std::fabs(mu - y) * inv_b + sc + kDistLogTwo;
    }
    case DistFamily::kLogNormal: {
      const double ly = std::log(y);
      const double mu = raw[0];
      const double sc = DistClamp(raw[1], kDistLogScaleMin, kDistLogScaleMax);
      const double inv_var = std::exp(-2.0 * sc);
      const double diff = mu - ly;
      return ly + sc + 0.5 * diff * diff * inv_var + kDistHalfLogTwoPi;
    }
    case DistFamily::kStudentT: {
      const double mu = raw[0];
      const double sc = DistClamp(raw[1], kDistLogScaleMin, kDistLogScaleMax);
      const double eta = DistClamp(raw[2], kDistLogDfMin, kDistLogDfMax);
      const double nu = 2.0 + std::exp(eta);
      const double z = (mu - y) * std::exp(-sc);
      return std::lgamma(0.5 * nu) - std::lgamma(0.5 * (nu + 1.0)) +
             0.5 * (kDistLogPi + std::log(nu)) + sc +
             0.5 * (nu + 1.0) * std::log1p((z * z) / nu);
    }
    case DistFamily::kGamma: {
      const double m = DistClamp(raw[0], kDistLogScaleMin, kDistLogScaleMax);
      const double k = DistClamp(raw[1], kDistLogShapeMin, kDistLogShapeMax);
      const double alpha = std::exp(k);
      const double ly = std::log(y);
      const double y_over_mu = y * std::exp(-m);
      return std::lgamma(alpha) - alpha * k + alpha * m - (alpha - 1.0) * ly + alpha * y_over_mu;
    }
    case DistFamily::kNegBin: {
      const double m = DistClamp(raw[0], kDistLogScaleMin, kDistLogScaleMax);
      const double rlog = DistClamp(raw[1], kDistLogShapeMin, kDistLogShapeMax);
      const double r = std::exp(rlog);
      // log(mu + r) evaluated without overflow via log-sum-exp.
      const double max_mr = (m >= rlog) ? m : rlog;
      const double log_mu_plus_r = max_mr + std::log1p(std::exp(-std::fabs(m - rlog)));
      return std::lgamma(r) + std::lgamma(y + 1.0) - std::lgamma(y + r) - r * rlog - y * m +
             (y + r) * log_mu_plus_r;
    }
    default:
      return 0.0;
  }
}

FALCATA_DIST_HD double DistCRPSPointwise(DistFamily family, double y, const double* raw) {
  switch (family) {
    case DistFamily::kNormal: {
      const double mu = raw[0];
      const double sc = DistClamp(raw[1], kDistLogScaleMin, kDistLogScaleMax);
      const double sigma = std::exp(sc);
      const double u = (y - mu) * std::exp(-sc);
      const double phi = kDistInvSqrt2Pi * std::exp(-0.5 * u * u);
      const double erf_term = std::erf(u * kDistInvSqrt2);  // 2 * Phi(u) - 1
      return sigma * (u * erf_term + 2.0 * phi - kDistInvSqrtPi);
    }
    case DistFamily::kLaplace: {
      const double mu = raw[0];
      const double sc = DistClamp(raw[1], kDistLogScaleMin, kDistLogScaleMax);
      const double b = std::exp(sc);
      const double ad = std::fabs(y - mu);
      const double a = ad * std::exp(-sc);
      return ad + b * (std::exp(-a) - 0.75);
    }
    default:
      return DistNLLPointwise(family, y, raw);
  }
}

FALCATA_DIST_HD void DistGradHess(DistFamily family,
                                  DistScoringRule scoring_rule,
                                  bool natural_grad,
                                  double y,
                                  const double* raw,
                                  double weight,
                                  score_t* g_out,
                                  score_t* h_out) {
  const int n_params = DistFamilyNumParams(family);
  if (weight == 0.0) {
    for (int c = 0; c < n_params; ++c) {
      g_out[c] = 0.0f;
      h_out[c] = 0.0f;
    }
    return;
  }

  double g[3] = {0.0, 0.0, 0.0};
  double h[3] = {1.0, 1.0, 1.0};

  if (scoring_rule == DistScoringRule::kCRPS) {
    if (family == DistFamily::kNormal) {
      const double mu = raw[0];
      const double sc = DistClamp(raw[1], kDistLogScaleMin, kDistLogScaleMax);
      const double sigma = std::exp(sc);
      const double inv_sigma = std::exp(-sc);
      const double u = (y - mu) * inv_sigma;
      const double phi = kDistInvSqrt2Pi * std::exp(-0.5 * u * u);
      const double erf_u = std::erf(u * kDistInvSqrt2);  // 2*Phi(u) - 1
      g[0] = -erf_u;
      g[1] = DistZeroBoundaryDrift(raw[1], kDistLogScaleMin, kDistLogScaleMax,
                                   sigma * (2.0 * phi - kDistInvSqrtPi));
      if (natural_grad) {
        h[0] = kDistInvSqrtPi * inv_sigma;
        h[1] = 0.5 * kDistInvSqrtPi * sigma;
      } else {
        h[0] = 2.0 * phi * inv_sigma;
        h[1] = sigma * (2.0 * phi * (1.0 + u * u) - kDistInvSqrtPi);
      }
    } else if (family == DistFamily::kLaplace) {
      const double mu = raw[0];
      const double sc = DistClamp(raw[1], kDistLogScaleMin, kDistLogScaleMax);
      const double b = std::exp(sc);
      const double inv_b = std::exp(-sc);
      const double diff = mu - y;
      const double a = std::fabs(diff) * inv_b;
      const double ea = std::exp(-a);
      const double sgn = (diff > 0.0) ? 1.0 : ((diff < 0.0) ? -1.0 : 0.0);
      g[0] = sgn * (1.0 - ea);
      g[1] = DistZeroBoundaryDrift(raw[1], kDistLogScaleMin, kDistLogScaleMax,
                                   b * ((1.0 + a) * ea - 0.75));
      if (natural_grad) {
        h[0] = 0.5 * inv_b;
        h[1] = 0.25 * b;
      } else {
        h[0] = ea * inv_b;
        h[1] = b * ((1.0 + a + a * a) * ea - 0.75);
      }
    }
  } else {
    // Exact NLL gradients and Fisher / observed Hessians.
    switch (family) {
      case DistFamily::kNormal: {
        const double mu = raw[0];
        const double sc = DistClamp(raw[1], kDistLogScaleMin, kDistLogScaleMax);
        const double inv_var = std::exp(-2.0 * sc);
        const double diff = mu - y;
        const double sq_std = diff * diff * inv_var;
        g[0] = diff * inv_var;
        g[1] = DistZeroBoundaryDrift(raw[1], kDistLogScaleMin, kDistLogScaleMax, 1.0 - sq_std);
        h[0] = inv_var;
        h[1] = natural_grad ? 2.0 : (2.0 * sq_std);
        break;
      }
      case DistFamily::kLaplace: {
        const double mu = raw[0];
        const double sc = DistClamp(raw[1], kDistLogScaleMin, kDistLogScaleMax);
        const double inv_b = std::exp(-sc);
        const double diff = mu - y;
        const double a = std::fabs(diff) * inv_b;
        const double sgn = (diff > 0.0) ? 1.0 : ((diff < 0.0) ? -1.0 : 0.0);
        g[0] = sgn * inv_b;
        g[1] = DistZeroBoundaryDrift(raw[1], kDistLogScaleMin, kDistLogScaleMax, 1.0 - a);
        h[0] = inv_b * inv_b;
        h[1] = natural_grad ? 1.0 : a;
        break;
      }
      case DistFamily::kLogNormal: {
        const double ly = std::log(y);
        const double mu = raw[0];
        const double sc = DistClamp(raw[1], kDistLogScaleMin, kDistLogScaleMax);
        const double inv_var = std::exp(-2.0 * sc);
        const double diff = mu - ly;
        const double sq_std = diff * diff * inv_var;
        g[0] = diff * inv_var;
        g[1] = DistZeroBoundaryDrift(raw[1], kDistLogScaleMin, kDistLogScaleMax, 1.0 - sq_std);
        h[0] = inv_var;
        h[1] = natural_grad ? 2.0 : (2.0 * sq_std);
        break;
      }
      case DistFamily::kStudentT: {
        const double mu = raw[0];
        const double sc = DistClamp(raw[1], kDistLogScaleMin, kDistLogScaleMax);
        const double eta = DistClamp(raw[2], kDistLogDfMin, kDistLogDfMax);
        const double dnu = std::exp(eta);
        const double nu = 2.0 + dnu;
        const double inv_sigma = std::exp(-sc);
        const double inv_var = inv_sigma * inv_sigma;
        const double diff = mu - y;
        const double z = diff * inv_sigma;
        const double z2 = z * z;
        const double nu_p_z2 = nu + z2;
        const double w_t = (nu + 1.0) / nu_p_z2;

        g[0] = w_t * diff * inv_var;
        g[1] = DistZeroBoundaryDrift(raw[1], kDistLogScaleMin, kDistLogScaleMax,
                                     1.0 - w_t * z2);
        const double g_nu =
            0.5 * (DistDigamma(0.5 * nu) - DistDigamma(0.5 * (nu + 1.0)) + 1.0 / nu +
                   std::log1p(z2 / nu) - (w_t * z2) / nu);
        g[2] = DistZeroBoundaryDrift(raw[2], kDistLogDfMin, kDistLogDfMax, g_nu * dnu);

        if (natural_grad) {
          h[0] = ((nu + 1.0) / (nu + 3.0)) * inv_var;
          h[1] = (2.0 * nu) / (nu + 3.0);
          const double i_nu =
              0.25 * (DistTrigamma(0.5 * nu) - DistTrigamma(0.5 * (nu + 1.0)) -
                      (2.0 * (nu + 5.0)) / (nu * (nu + 1.0) * (nu + 3.0)));
          h[2] = i_nu * dnu * dnu;
        } else {
          const double denom2 = nu_p_z2 * nu_p_z2;
          h[0] = ((nu + 1.0) * (nu - z2) / denom2) * inv_var;
          h[1] = (2.0 * nu * (nu + 1.0) * z2) / denom2;
          const double dg_nu =
              0.25 * (DistTrigamma(0.5 * nu) - DistTrigamma(0.5 * (nu + 1.0))) -
              0.5 / (nu * nu) - 0.5 * z2 / (nu * nu_p_z2) +
              0.5 * z2 * ((nu * nu + 2.0 * nu + z2) / (nu * nu * denom2));
          h[2] = dnu * dnu * dg_nu + dnu * g_nu;
        }
        break;
      }
      case DistFamily::kGamma: {
        const double m = DistClamp(raw[0], kDistLogScaleMin, kDistLogScaleMax);
        const double k = DistClamp(raw[1], kDistLogShapeMin, kDistLogShapeMax);
        const double alpha = std::exp(k);
        const double y_over_mu = y * std::exp(-m);
        const double ly = std::log(y);
        g[0] = DistZeroBoundaryDrift(raw[0], kDistLogScaleMin, kDistLogScaleMax,
                                     alpha * (1.0 - y_over_mu));
        const double gk = alpha * (DistDigamma(alpha) - k + m - ly + y_over_mu - 1.0);
        g[1] = DistZeroBoundaryDrift(raw[1], kDistLogShapeMin, kDistLogShapeMax, gk);
        const double fisher_k = alpha * alpha * DistTrigamma(alpha) - alpha;
        if (natural_grad) {
          h[0] = alpha;
          h[1] = fisher_k;
        } else {
          h[0] = alpha * y_over_mu;
          h[1] = fisher_k + gk;
        }
        break;
      }
      case DistFamily::kNegBin: {
        const double m = DistClamp(raw[0], kDistLogScaleMin, kDistLogScaleMax);
        const double rlog = DistClamp(raw[1], kDistLogShapeMin, kDistLogShapeMax);
        const double r = std::exp(rlog);
        // Compute q = mu / (mu + r) and p = r / (mu + r) stably via sigmoid(m - rlog).
        const double delta = m - rlog;
        double q, p;
        if (delta >= 0.0) {
          const double e = std::exp(-delta);
          q = 1.0 / (1.0 + e);
          p = e * q;
        } else {
          const double e = std::exp(delta);
          p = 1.0 / (1.0 + e);
          q = e * p;
        }
        const double gm = r * q - p * y;
        g[0] = DistZeroBoundaryDrift(raw[0], kDistLogScaleMin, kDistLogScaleMax, gm);
        const double log_inv_p = -std::log(p);
        const double gr = r * (DistDigamma(r) - DistDigamma(y + r) + log_inv_p + (y * p / r) - q);
        g[1] = DistZeroBoundaryDrift(raw[1], kDistLogShapeMin, kDistLogShapeMax, gr);
        if (natural_grad) {
          // Exact I_mm = mu * r / (mu + r) = r * q; orthogonal NB Fisher on log(r).
          h[0] = r * q;
          const double gamma_fisher_r = r * r * DistTrigamma(r) - r;
          h[1] = q * q * gamma_fisher_r;
        } else {
          h[0] = p * q * (y + r);
          const double d2_r = r * r * (DistTrigamma(r) - DistTrigamma(y + r)) - r +
                              (r * q * (2.0 * q + p) - y * p * p);
          h[1] = d2_r + gr;
        }
        break;
      }
      default:
        break;
    }
  }

  for (int c = 0; c < n_params; ++c) {
    g_out[c] = static_cast<score_t>(DistClampGrad(g[c] * weight));
    h_out[c] = static_cast<score_t>(DistClampHess(h[c] * weight));
  }
}

#undef FALCATA_DIST_HD

}  // namespace Falcata

#endif  // FALCATA_SRC_OBJECTIVE_DISTRIBUTIONAL_MATH_HPP_
