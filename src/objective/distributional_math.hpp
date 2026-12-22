/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_DISTRIBUTIONAL_MATH_HPP_
#define FALCATA_SRC_OBJECTIVE_DISTRIBUTIONAL_MATH_HPP_

#include <Falcata/meta.h>

#include <cmath>
#include <limits>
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

// Wide log-scale / log-mean bounds (exp(+-100) ~= 2.7e43) keep sigma^2 and 1/sigma^2
// finite in FP64 without silently clamping large-unit targets (e.g. revenue in cents).
constexpr double kDistLogScaleMin = -100.0;
constexpr double kDistLogScaleMax = 100.0;
constexpr double kDistLogShapeMin = -10.0;
constexpr double kDistLogShapeMax = 12.0;
constexpr double kDistLogDfMin = -5.0;
constexpr double kDistLogDfMax = 6.0;
constexpr double kDistGradCap = 1e12;
constexpr double kDistHessMin = 1e-30;
constexpr double kDistHessMax = 1e12;
constexpr double kDistWeightedCap = 1e15;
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

FALCATA_DIST_HD bool DistFamilySupportsCRPS(DistFamily family) {
  return family == DistFamily::kNormal || family == DistFamily::kLaplace;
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

FALCATA_DIST_HD double DistClamp(double x, double lo, double hi) {
  return (x < lo) ? lo : ((x > hi) ? hi : x);
}

FALCATA_DIST_HD double DistClampGrad(double g) {
  if (!std::isfinite(g)) {
    return 0.0;
  }
  return DistClamp(g, -kDistGradCap, kDistGradCap);
}

FALCATA_DIST_HD double DistClampHess(double h) {
  if (!std::isfinite(h) || h < kDistHessMin) {
    return kDistHessMin;
  }
  return (h > kDistHessMax) ? kDistHessMax : h;
}

FALCATA_DIST_HD double DistZeroBoundaryDrift(double raw, double lo, double hi, double grad) {
  // Boosting updates raw -= lr * grad / hess, so grad < 0 pushes raw upward and grad > 0 downward.
  if (raw >= hi && grad < 0.0) {
    return 0.0;
  }
  if (raw <= lo && grad > 0.0) {
    return 0.0;
  }
  return grad;
}

// Reentrant log-gamma wrapper: avoids glibc's global signgam race in OpenMP loops.
FALCATA_DIST_HD double DistLgamma(double x) {
#if defined(__CUDA_ARCH__)
  return lgamma(x);
#elif defined(_WIN32) || defined(_MSC_VER)
  return std::lgamma(x);
#else
  int signp = 0;
  return lgamma_r(x, &signp);
#endif
}

// Digamma psi(x) = d/dx log Gamma(x) for x > 0 (relative accuracy < 1e-15).
FALCATA_DIST_HD double DistDigamma(double x) {
  double res = 0.0;
  while (x < 12.0) {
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

// Trigamma psi_1(x) = d^2/dx^2 log Gamma(x) for x > 0 (relative accuracy < 1e-15).
FALCATA_DIST_HD double DistTrigamma(double x) {
  double res = 0.0;
  while (x < 12.0) {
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

// Exact Negative Binomial Fisher information I_{log r, log r} = r^2 * E[psi_1(r) - psi_1(Y + r)] - r * q,
// where q = mu / (mu + r) and p = r / (mu + r).
// Uses Lawless (1987) / Anscombe (1950) strictly-positive series for q <= 0.96 (zero cancellation),
// 2nd-order delta expansion for large mu & r >= 2, and exact survival series + transformed tail otherwise.
FALCATA_DIST_HD double DistNegBinFisherLogR(double mu, double r, double p, double q) {
  if (q <= 0.0 || r <= 0.0) {
    return kDistHessMin;
  }
  if (mu >= 500.0 && r >= 2.0) {
    const double m = mu + r;
    const double inv_m = 1.0 / m;
    const double inv_m3 = inv_m * inv_m * inv_m;
    const double var = mu + (mu * mu) / r;
    const double e_psi1 = DistTrigamma(m) + 0.5 * (2.0 * inv_m3 + 3.0 * inv_m3 * inv_m) * var;
    const double val = r * r * (DistTrigamma(r) - e_psi1) - r * q;
    if (std::isfinite(val) && val > 0.0) {
      return val;
    }
  }
  if (q <= 0.96) {
    // Lawless (1987): I_{log r, log r} = r^2 * sum_{k=2}^inf [(k-1)! / (k * prod_{m=0}^{k-1}(r+m))] * q^k
    double ck = (r / (r + 1.0)) * q * q;
    double acc = 0.0;
    for (int k = 2; k < 256; ++k) {
      const double term = ck / static_cast<double>(k);
      acc += term;
      if (term <= 1e-13 * acc) {
        break;
      }
      ck *= (static_cast<double>(k) / (r + static_cast<double>(k))) * q;
    }
    return acc;
  }
  // High-q regime (mu > 24 * r): Anscombe survival sum sum_{j=0}^{127} P(Y > j)/(r+j)^2 + tail integral.
  const double log_p0 = (p > 0.0) ? (r * std::log(p)) : -1e9;
  if (log_p0 > -700.0) {
    double pj = std::exp(log_p0);
    double surv = (1.0 > pj) ? (1.0 - pj) : 0.0;
    double acc = 0.0;
    int j = 0;
    while (j < 128 && surv > 1e-14) {
      const double rj = r + static_cast<double>(j);
      acc += surv / (rj * rj);
      ++j;
      pj *= ((r + static_cast<double>(j - 1)) / static_cast<double>(j)) * q;
      surv = (surv > pj) ? (surv - pj) : 0.0;
    }
    if (surv > 1e-14) {
      const double t_max = 1.0 / (r + static_cast<double>(j) - 0.5);
      const double h_inf = (q < 1.0) ? (-std::log(q)) : 0.0;
      const double h_j = (surv > 0.0 && pj > 0.0) ? (pj / surv) : h_inf;
      const double h_eff = 0.5 * (h_j + h_inf);
      const double dt = t_max * 0.125;
      double tail = 0.0;
      for (int m_i = 0; m_i < 8; ++m_i) {
        const double t = (static_cast<double>(m_i) + 0.5) * dt;
        const double u = 1.0 / t - r;
        const double du = (u > static_cast<double>(j)) ? (u - static_cast<double>(j)) : 0.0;
        const double arg = h_eff * du;
        tail += surv * std::exp(-(arg > 700.0 ? 700.0 : arg));
      }
      acc += tail * dt;
    }
    const double val = r * r * acc - r * q;
    if (std::isfinite(val) && val > 0.0) {
      return val;
    }
  }
  const double m = mu + r;
  const double inv_m = 1.0 / m;
  const double inv_m3 = inv_m * inv_m * inv_m;
  const double var = mu + (mu * mu) / r;
  const double e_psi1 = DistTrigamma(m) + 0.5 * (2.0 * inv_m3 + 3.0 * inv_m3 * inv_m) * var;
  const double val = r * r * (DistTrigamma(r) - e_psi1) - r * q;
  return (std::isfinite(val) && val > 0.0) ? val : kDistHessMin;
}

// Convert raw unconstrained channel scores to natural distribution parameters (in-place safe).
FALCATA_DIST_HD void DistConvertOutput(DistFamily family, const double* in, double* out) {
  switch (family) {
    case DistFamily::kNormal:
    case DistFamily::kLaplace:
    case DistFamily::kLogNormal: {
      const double loc = in[0];
      const double sc = std::exp(DistClamp(in[1], kDistLogScaleMin, kDistLogScaleMax));
      out[0] = loc;
      out[1] = sc;
      break;
    }
    case DistFamily::kStudentT: {
      const double loc = in[0];
      const double sc = std::exp(DistClamp(in[1], kDistLogScaleMin, kDistLogScaleMax));
      const double df = 2.0 + std::exp(DistClamp(in[2], kDistLogDfMin, kDistLogDfMax));
      out[0] = loc;
      out[1] = sc;
      out[2] = df;
      break;
    }
    case DistFamily::kGamma:
    case DistFamily::kNegBin: {
      const double mean = std::exp(DistClamp(in[0], kDistLogScaleMin, kDistLogScaleMax));
      const double shape = std::exp(DistClamp(in[1], kDistLogShapeMin, kDistLogShapeMax));
      out[0] = mean;
      out[1] = shape;
      break;
    }
    default:
      break;
  }
}

// Pointwise negative log-likelihood from raw unconstrained scores.
FALCATA_DIST_HD double DistNLLPointwise(DistFamily family, double y, const double* raw) {
  switch (family) {
    case DistFamily::kNormal: {
      const double mu = raw[0];
      const double sc = DistClamp(raw[1], kDistLogScaleMin, kDistLogScaleMax);
      const double z = (y - mu) * std::exp(-sc);
      return kDistHalfLogTwoPi + sc + 0.5 * z * z;
    }
    case DistFamily::kLaplace: {
      const double mu = raw[0];
      const double sc = DistClamp(raw[1], kDistLogScaleMin, kDistLogScaleMax);
      const double a = std::fabs(y - mu) * std::exp(-sc);
      return kDistLogTwo + sc + a;
    }
    case DistFamily::kLogNormal: {
      const double ly = std::log(y);
      const double mu = raw[0];
      const double sc = DistClamp(raw[1], kDistLogScaleMin, kDistLogScaleMax);
      const double z = (ly - mu) * std::exp(-sc);
      return ly + kDistHalfLogTwoPi + sc + 0.5 * z * z;
    }
    case DistFamily::kStudentT: {
      const double mu = raw[0];
      const double sc = DistClamp(raw[1], kDistLogScaleMin, kDistLogScaleMax);
      const double eta = DistClamp(raw[2], kDistLogDfMin, kDistLogDfMax);
      const double nu = 2.0 + std::exp(eta);
      const double z = (y - mu) * std::exp(-sc);
      const double az = std::fabs(z);
      // Avoid z*z overflow for extreme standardized residuals (log(1 + z^2/nu) stays finite).
      double log1p_term;
      if (az > 1e100) {
        log1p_term = 2.0 * std::log(az) - std::log(nu);
      } else {
        log1p_term = std::log1p((z * z) / nu);
      }
      return DistLgamma(0.5 * nu) - DistLgamma(0.5 * (nu + 1.0)) +
             0.5 * (std::log(nu) + kDistLogPi) + sc + 0.5 * (nu + 1.0) * log1p_term;
    }
    case DistFamily::kGamma: {
      const double m = DistClamp(raw[0], kDistLogScaleMin, kDistLogScaleMax);
      const double k = DistClamp(raw[1], kDistLogShapeMin, kDistLogShapeMax);
      const double alpha = std::exp(k);
      const double ly = std::log(y);
      const double y_over_mu = y * std::exp(-m);
      return DistLgamma(alpha) - alpha * (k - m) - (alpha - 1.0) * ly + alpha * y_over_mu;
    }
    case DistFamily::kNegBin: {
      const double m = DistClamp(raw[0], kDistLogScaleMin, kDistLogScaleMax);
      const double rlog = DistClamp(raw[1], kDistLogShapeMin, kDistLogShapeMax);
      const double r = std::exp(rlog);
      // Compute log(mu + r) stably via log-sum-exp of (m, rlog).
      const double hi = (m > rlog) ? m : rlog;
      const double lo = (m > rlog) ? rlog : m;
      const double log_mu_p_r = hi + std::log1p(std::exp(lo - hi));
      return DistLgamma(r) + DistLgamma(y + 1.0) - DistLgamma(y + r) +
             (y + r) * log_mu_p_r - r * rlog - y * m;
    }
    default:
      return 0.0;
  }
}

// Pointwise closed-form CRPS from raw unconstrained scores (Normal and Laplace only).
FALCATA_DIST_HD double DistCRPSPointwise(DistFamily family, double y, const double* raw) {
  const double mu = raw[0];
  const double sc = DistClamp(raw[1], kDistLogScaleMin, kDistLogScaleMax);
  const double sigma = std::exp(sc);
  const double z = (y - mu) * std::exp(-sc);
  if (family == DistFamily::kNormal) {
    const double az = std::fabs(z);
    if (az > 38.0) {
      return sigma * (az - kDistInvSqrtPi);
    }
    const double phi = kDistInvSqrt2Pi * std::exp(-0.5 * z * z);
    const double cdf = 0.5 * std::erfc(-z * kDistInvSqrt2);
    return sigma * (z * (2.0 * cdf - 1.0) + 2.0 * phi - kDistInvSqrtPi);
  }
  if (family == DistFamily::kLaplace) {
    const double a = std::fabs(z);
    const double exp_neg_a = (a > 700.0) ? 0.0 : std::exp(-a);
    return sigma * (a + exp_neg_a - 0.75);
  }
  return DistNLLPointwise(family, y, raw);
}

// Compute per-row gradients and Hessians in raw parameter space.
// - natural_grad=true: uses diagonal Fisher information (exact for Normal, Laplace, LogNormal, Gamma,
//   NegBin; diagonal approximation omitting the sigma-nu cross term for Student-t; expected diagonal
//   curvature for CRPS).
// - natural_grad=false: uses observed diagonal Hessian stabilized with a relative Fisher fallback
//   whenever observed curvature is negative or drops below 0.1 * h_fisher (preventing catastrophic
//   Newton steps on outliers while preserving scale invariance). For Laplace NLL, the pointwise 2nd
//   derivative wrt mu is 0 a.e., so channel 0 always uses Fisher curvature 1/b^2.
// - Sample weight is applied AFTER clamping the unweighted Hessian so uniform weight rescaling is
//   invariant when regularization is scaled accordingly.
FALCATA_DIST_HD void DistGradHess(DistFamily family,
                                  DistScoringRule scoring_rule,
                                  bool natural_grad,
                                  double y,
                                  const double* raw,
                                  double weight,
                                  score_t* g_out,
                                  score_t* h_out) {
  const int n_params = DistFamilyNumParams(family);
  if (!std::isfinite(weight) || weight <= 0.0) {
    for (int c = 0; c < n_params; ++c) {
      g_out[c] = 0.0f;
      h_out[c] = 0.0f;
    }
    return;
  }

  double g[3] = {0.0, 0.0, 0.0};
  double h_obs[3] = {1.0, 1.0, 1.0};
  double h_fisher[3] = {1.0, 1.0, 1.0};

  if (scoring_rule == DistScoringRule::kCRPS) {
    const double mu = raw[0];
    const double sc = DistClamp(raw[1], kDistLogScaleMin, kDistLogScaleMax);
    const double sigma = std::exp(sc);
    const double inv_sigma = std::exp(-sc);
    const double u = (mu - y) * inv_sigma;
    const double au = std::fabs(u);
    if (family == DistFamily::kNormal) {
      double phi = 0.0;
      double cdf = (u >= 0.0) ? 1.0 : 0.0;
      if (au <= 38.0) {
        phi = kDistInvSqrt2Pi * std::exp(-0.5 * u * u);
        cdf = 0.5 * std::erfc(-u * kDistInvSqrt2);
      }
      g[0] = 2.0 * cdf - 1.0;
      const double g_sc = sigma * (2.0 * phi - kDistInvSqrtPi);
      g[1] = DistZeroBoundaryDrift(raw[1], kDistLogScaleMin, kDistLogScaleMax, g_sc);
      // Expected diagonal curvature of CRPS under Y ~ N(mu, sigma^2):
      // E[d^2 CRPS / dmu^2] = 1/(sqrt(pi)*sigma), E[d^2 CRPS / d(log sigma)^2] = sigma / (2*sqrt(pi)).
      h_fisher[0] = kDistInvSqrtPi * inv_sigma;
      h_fisher[1] = 0.5 * kDistInvSqrtPi * sigma;
      h_obs[0] = 2.0 * phi * inv_sigma;
      h_obs[1] = sigma * (2.0 * phi * (1.0 + u * u) - kDistInvSqrtPi);
    } else {
      // Laplace CRPS: b * (|u| + exp(-|u|) - 3/4), u = (mu - y) / b.
      const double exp_neg_a = (au > 700.0) ? 0.0 : std::exp(-au);
      const double sgn = (u > 0.0) ? 1.0 : ((u < 0.0) ? -1.0 : 0.0);
      g[0] = sgn * (1.0 - exp_neg_a);
      const double g_sc = sigma * (exp_neg_a * (1.0 + au) - 0.75);
      g[1] = DistZeroBoundaryDrift(raw[1], kDistLogScaleMin, kDistLogScaleMax, g_sc);
      // Expected diagonal curvature under Y ~ Laplace(mu, b):
      // E[exp(-|u|)/b] = 1/(2b), E[b*(exp(-|u|)*(1 + |u| + u^2) - 3/4)] = 0.5*b.
      h_fisher[0] = 0.5 * inv_sigma;
      h_fisher[1] = 0.5 * sigma;
      h_obs[0] = exp_neg_a * inv_sigma;
      h_obs[1] = sigma * (exp_neg_a * (1.0 + au + au * au) - 0.75);
    }
  } else {
    // Negative log-likelihood
    switch (family) {
      case DistFamily::kNormal: {
        const double mu = raw[0];
        const double sc = DistClamp(raw[1], kDistLogScaleMin, kDistLogScaleMax);
        const double inv_sigma = std::exp(-sc);
        const double inv_var = inv_sigma * inv_sigma;
        const double z = (mu - y) * inv_sigma;
        const double sq_std = z * z;
        g[0] = z * inv_sigma;
        g[1] = DistZeroBoundaryDrift(raw[1], kDistLogScaleMin, kDistLogScaleMax, 1.0 - sq_std);
        h_fisher[0] = inv_var;
        h_fisher[1] = 2.0;
        h_obs[0] = inv_var;
        h_obs[1] = 2.0 * sq_std;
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
        // Pointwise d^2 L / dmu^2 = 0 a.e.; use Fisher curvature 1/b^2 on channel 0.
        h_fisher[0] = inv_b * inv_b;
        h_fisher[1] = 1.0;
        h_obs[0] = inv_b * inv_b;
        h_obs[1] = a;
        break;
      }
      case DistFamily::kLogNormal: {
        const double ly = std::log(y);
        const double mu = raw[0];
        const double sc = DistClamp(raw[1], kDistLogScaleMin, kDistLogScaleMax);
        const double inv_sigma = std::exp(-sc);
        const double inv_var = inv_sigma * inv_sigma;
        const double z = (mu - ly) * inv_sigma;
        const double sq_std = z * z;
        g[0] = z * inv_sigma;
        g[1] = DistZeroBoundaryDrift(raw[1], kDistLogScaleMin, kDistLogScaleMax, 1.0 - sq_std);
        h_fisher[0] = inv_var;
        h_fisher[1] = 2.0;
        h_obs[0] = inv_var;
        h_obs[1] = 2.0 * sq_std;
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
        const double z = (mu - y) * inv_sigma;
        const double az = std::fabs(z);

        // Diagonal Fisher information (omitting off-diagonal sigma-nu cross term).
        h_fisher[0] = ((nu + 1.0) / (nu + 3.0)) * inv_var;
        h_fisher[1] = (2.0 * nu) / (nu + 3.0);
        const double i_nu =
            0.25 * (DistTrigamma(0.5 * nu) - DistTrigamma(0.5 * (nu + 1.0)) -
                    (2.0 * (nu + 5.0)) / (nu * (nu + 1.0) * (nu + 3.0)));
        h_fisher[2] = i_nu * dnu * dnu;

        if (az > 1e100) {
          // Extreme residual regime: avoid z^2 overflow; w_t * z^2 -> nu + 1, w_t * z -> (nu + 1) / z.
          g[0] = ((nu + 1.0) / z) * inv_sigma;
          g[1] = DistZeroBoundaryDrift(raw[1], kDistLogScaleMin, kDistLogScaleMax, -nu);
          const double g_nu =
              0.5 * (DistDigamma(0.5 * nu) - DistDigamma(0.5 * (nu + 1.0)) +
                     2.0 * std::log(az) - std::log(nu) - 1.0);
          g[2] = DistZeroBoundaryDrift(raw[2], kDistLogDfMin, kDistLogDfMax, g_nu * dnu);
          // Observed curvature is negative/vanishing in the far tail -> fall back to Fisher.
          h_obs[0] = h_fisher[0];
          h_obs[1] = h_fisher[1];
          h_obs[2] = h_fisher[2];
        } else {
          const double z2 = z * z;
          const double nu_p_z2 = nu + z2;
          const double w_t = (nu + 1.0) / nu_p_z2;

          g[0] = w_t * z * inv_sigma;
          g[1] = DistZeroBoundaryDrift(raw[1], kDistLogScaleMin, kDistLogScaleMax,
                                       1.0 - w_t * z2);
          const double g_nu =
              0.5 * (DistDigamma(0.5 * nu) - DistDigamma(0.5 * (nu + 1.0)) + 1.0 / nu +
                     std::log1p(z2 / nu) - (w_t * z2) / nu);
          g[2] = DistZeroBoundaryDrift(raw[2], kDistLogDfMin, kDistLogDfMax, g_nu * dnu);

          const double denom2 = nu_p_z2 * nu_p_z2;
          h_obs[0] = ((nu + 1.0) * (nu - z2) / denom2) * inv_var;
          h_obs[1] = (2.0 * nu * (nu + 1.0) * z2) / denom2;
          const double dg_nu =
              0.25 * (DistTrigamma(0.5 * nu) - DistTrigamma(0.5 * (nu + 1.0))) -
              0.5 / (nu * nu) - 0.5 * z2 / (nu * nu_p_z2) +
              0.5 * z2 * ((nu * nu + 2.0 * nu + z2) / (nu * nu * denom2));
          h_obs[2] = dnu * dnu * dg_nu + dnu * g_nu;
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
        h_fisher[0] = alpha;
        h_fisher[1] = fisher_k;
        h_obs[0] = alpha * y_over_mu;
        h_obs[1] = fisher_k + gk;
        break;
      }
      case DistFamily::kNegBin: {
        const double m = DistClamp(raw[0], kDistLogScaleMin, kDistLogScaleMax);
        const double rlog = DistClamp(raw[1], kDistLogShapeMin, kDistLogShapeMax);
        const double mu = std::exp(m);
        const double r = std::exp(rlog);
        // Compute q = mu / (mu + r), p = r / (mu + r), and -log(p) = log(1 + exp(m - rlog)) stably.
        const double delta = m - rlog;
        double q, p, log_inv_p;
        if (delta >= 0.0) {
          const double e = std::exp(-delta);
          q = 1.0 / (1.0 + e);
          p = e * q;
          log_inv_p = delta + std::log1p(e);
        } else {
          const double e = std::exp(delta);
          p = 1.0 / (1.0 + e);
          q = e * p;
          log_inv_p = std::log1p(e);
        }
        const double gm = r * q - p * y;
        g[0] = DistZeroBoundaryDrift(raw[0], kDistLogScaleMin, kDistLogScaleMax, gm);
        const double gr = r * (DistDigamma(r) - DistDigamma(y + r) + log_inv_p + (y * p / r) - q);
        g[1] = DistZeroBoundaryDrift(raw[1], kDistLogShapeMin, kDistLogShapeMax, gr);

        h_fisher[0] = r * q;
        h_fisher[1] = DistNegBinFisherLogR(mu, r, p, q);
        h_obs[0] = p * q * (y + r);
        const double d2_r = r * r * (DistTrigamma(r) - DistTrigamma(y + r)) - r * q * q - y * p * p;
        h_obs[1] = d2_r + gr;
        break;
      }
      default:
        break;
    }
  }

  for (int c = 0; c < n_params; ++c) {
    const double hf = DistClampHess(h_fisher[c]);
    double hu = hf;
    if (!natural_grad) {
      // Relative Fisher fallback prevents catastrophic Newton steps when observed curvature is
      // negative or collapses near zero, while preserving exact observed curvature elsewhere.
      if (std::isfinite(h_obs[c]) && h_obs[c] >= 0.1 * hf) {
        hu = DistClampHess(h_obs[c]);
      }
    }
    const double gw = DistClamp(DistClampGrad(g[c]) * weight, -kDistWeightedCap, kDistWeightedCap);
    const double hw = DistClamp(hu * weight, 0.0, kDistWeightedCap);
    g_out[c] = static_cast<score_t>(std::isfinite(gw) ? gw : 0.0);
    h_out[c] = static_cast<score_t>(std::isfinite(hw) ? hw : 0.0);
  }
}

// ---------------------------------------------------------------------------
// Exact host-side inverse survival functions & predictive intervals
// ---------------------------------------------------------------------------

// Lentz's modified continued fraction for the regularized incomplete beta function I_x(a, b).
inline double DistBetaCF(double a, double b, double x) {
  const double qab = a + b;
  const double qap = a + 1.0;
  const double qam = a - 1.0;
  double c = 1.0;
  double d = 1.0 - qab * x / qap;
  if (std::fabs(d) < 1e-30) d = 1e-30;
  d = 1.0 / d;
  double h = d;
  for (int m = 1; m <= 300; ++m) {
    const double dm = static_cast<double>(m);
    const double m2 = 2.0 * dm;
    double aa = dm * (b - dm) * x / ((qam + m2) * (a + m2));
    d = 1.0 + aa * d;
    if (std::fabs(d) < 1e-30) d = 1e-30;
    c = 1.0 + aa / c;
    if (std::fabs(c) < 1e-30) c = 1e-30;
    d = 1.0 / d;
    h *= d * c;
    aa = -(a + dm) * (qab + dm) * x / ((a + m2) * (qap + m2));
    d = 1.0 + aa * d;
    if (std::fabs(d) < 1e-30) d = 1e-30;
    c = 1.0 + aa / c;
    if (std::fabs(c) < 1e-30) c = 1e-30;
    d = 1.0 / d;
    const double delta = d * c;
    h *= delta;
    if (std::fabs(delta - 1.0) < 1e-15) {
      break;
    }
  }
  return h;
}

// Exact inverse survival function Phi^{-1}(1 - sf) for sf in (0, 0.5] (relative accuracy < 1e-13).
// Works directly with sf down to 1e-300 without losing precision in 1 - sf.
inline double DistNormalInvSF(double sf) {
  if (sf >= 0.5) {
    return 0.0;
  }
  double z;
  if (sf >= 1e-15) {
    if (sf > 0.02425) {
      const double p = 0.5 - sf;
      const double r = p * p;
      z = p *
          (((((-3.969683028665376e1 * r + 2.209460984245205e2) * r - 2.759285104469687e2) * r +
             1.383577518672690e2) *
                r -
            3.066479806614716e1) *
               r +
           2.506628277459239e0) /
          (((((-5.447609879822406e1 * r + 1.615858368580409e2) * r - 1.556989798598866e2) * r +
             6.680131188771972e1) *
                r -
            1.328068155288572e1) *
               r +
           1.0);
    } else {
      const double q = std::sqrt(-2.0 * std::log(sf));
      z = -(((((-7.784894002430293e-3 * q - 3.223964580411365e-1) * q - 2.400758277161838e0) * q -
              2.549732539343734e0) *
                 q +
             4.374664141464968e0) *
                q +
            2.938163982698783e0) /
          ((((7.784695709041462e-3 * q + 3.224671290700398e-1) * q + 2.445134137142996e0) * q +
            3.754408661907416e0) *
               q +
           1.0);
    }
  } else {
    const double t = -2.0 * std::log(sf);
    z = std::sqrt(t - std::log(t) - std::log(2.0 * 3.14159265358979323846));
  }
  for (int it = 0; it < 3; ++it) {
    const double err = 0.5 * std::erfc(z * kDistInvSqrt2) - sf;
    const double pdf = kDistInvSqrt2Pi * std::exp(-0.5 * z * z);
    if (pdf <= 0.0) {
      break;
    }
    const double u = err / pdf;
    const double step = u / (1.0 - 0.5 * z * u);
    z += step;
    if (std::fabs(step) <= 1e-15 * (std::fabs(z) > 1.0 ? std::fabs(z) : 1.0)) {
      break;
    }
  }
  return z;
}

// Exact inverse survival function of Student-t(df) for sf in (0, 0.5] and df > 0.
// Uses safeguarded Newton-bisection in log(x) on I_x(df/2, 1/2) = 2*sf (and complementary
// I_w(1/2, df/2) = 1 - 2*sf near the median) to achieve < 1e-11 relative error for all df and sf.
inline double DistStudentTInvSF(double sf, double df) {
  if (sf >= 0.5) {
    return 0.0;
  }
  const double p2 = 2.0 * sf;
  const double a = 0.5 * df;
  const double b = 0.5;
  const double log_B = DistLgamma(a) + DistLgamma(b) - DistLgamma(a + b);

  auto solve_log_ibeta = [&](double aa, double bb, double target) -> double {
    const double log_t = std::log(target);
    double u0 = (log_t + std::log(aa) + log_B) / aa;
    if (u0 > -1e-6) {
      u0 = -1e-6;
    }
    auto eval_f = [&](double u, double* dfdu_out) -> double {
      const double x = std::exp(u);
      const double omx = -std::expm1(u);
      if (omx <= 0.0) {
        *dfdu_out = 1.0;
        return -log_t;
      }
      const double log_bt = -log_B + aa * u + bb * std::log(omx);
      double log_ix;
      if (x < (aa + 1.0) / (aa + bb + 2.0)) {
        const double cf = DistBetaCF(aa, bb, x);
        log_ix = log_bt + std::log(cf / aa);
      } else {
        const double ix = 1.0 - std::exp(log_bt) * DistBetaCF(bb, aa, omx) / bb;
        log_ix = std::log((ix > 1e-300) ? ix : 1e-300);
      }
      *dfdu_out = std::exp(log_bt - log_ix) / omx;
      return log_ix - log_t;
    };
    double lo = u0 - 4.0;
    double hi = 0.0;
    double tmp_d = 1.0;
    while (eval_f(lo, &tmp_d) > 0.0) {
      lo -= 10.0;
    }
    double u = (u0 > lo + 1e-6) ? u0 : (lo + 1e-6);
    if (u > hi - 1e-15) {
      u = hi - 1e-15;
    }
    for (int it = 0; it < 60; ++it) {
      double dfdu = 1.0;
      const double f = eval_f(u, &dfdu);
      if (f < 0.0) {
        lo = u;
      } else {
        hi = u;
      }
      if (std::fabs(f) < 1e-14) {
        break;
      }
      double un = u - f / ((dfdu > 1e-30) ? dfdu : 1e-30);
      if (!(un > lo && un < hi)) {
        un = 0.5 * (lo + hi);
      }
      if (std::fabs(un - u) <= 1e-14 * std::fabs(u)) {
        u = un;
        break;
      }
      u = un;
    }
    return u;
  };

  if (p2 > 0.8) {
    const double v = solve_log_ibeta(b, a, 1.0 - p2);
    return std::sqrt(df * std::exp(v) / (-std::expm1(v)));
  }
  const double u = solve_log_ibeta(a, b, p2);
  return std::sqrt(df * std::expm1(-u));
}

// Compute point estimate and symmetric (1 - alpha) predictive interval [lower, upper]
// from converted natural parameters (normal, laplace, lognormal, student_t).
// Returns false on unsupported family or invalid parameter domain.
inline bool DistPredictIntervalRow(DistFamily family,
                                   const double* params,
                                   double alpha,
                                   double* out_point,
                                   double* out_lower,
                                   double* out_upper) {
  const double sf = 0.5 * alpha;
  switch (family) {
    case DistFamily::kNormal: {
      const double loc = params[0];
      const double scale = params[1];
      if (!std::isfinite(loc) || !std::isfinite(scale) || scale <= 0.0) {
        return false;
      }
      const double z = DistNormalInvSF(sf);
      *out_point = loc;
      *out_lower = loc - z * scale;
      *out_upper = loc + z * scale;
      return true;
    }
    case DistFamily::kLaplace: {
      const double loc = params[0];
      const double b = params[1];
      if (!std::isfinite(loc) || !std::isfinite(b) || b <= 0.0) {
        return false;
      }
      const double half_w = -b * std::log(alpha);
      *out_point = loc;
      *out_lower = loc - half_w;
      *out_upper = loc + half_w;
      return true;
    }
    case DistFamily::kLogNormal: {
      const double mu = params[0];
      const double sigma = params[1];
      if (!std::isfinite(mu) || !std::isfinite(sigma) || sigma <= 0.0) {
        return false;
      }
      const double z = DistNormalInvSF(sf);
      *out_point = std::exp(mu);
      *out_lower = std::exp(mu - z * sigma);
      *out_upper = std::exp(mu + z * sigma);
      return true;
    }
    case DistFamily::kStudentT: {
      const double loc = params[0];
      const double scale = params[1];
      const double df = params[2];
      if (!std::isfinite(loc) || !std::isfinite(scale) || !std::isfinite(df) ||
          scale <= 0.0 || df <= 2.0) {
        return false;
      }
      const double q = DistStudentTInvSF(sf, df);
      *out_point = loc;
      *out_lower = loc - q * scale;
      *out_upper = loc + q * scale;
      return true;
    }
    default:
      return false;
  }
}

#undef FALCATA_DIST_HD

}  // namespace Falcata

#endif  // FALCATA_SRC_OBJECTIVE_DISTRIBUTIONAL_MATH_HPP_
