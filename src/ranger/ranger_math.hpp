/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_RANGER_RANGER_MATH_HPP_
#define FALCATA_SRC_RANGER_RANGER_MATH_HPP_

#include <Falcata/ranger_forest.h>

#include <cmath>
#include <cstdint>

namespace Falcata {

#ifdef __CUDACC__
#define RF_HD __host__ __device__ __forceinline__
#else
#define RF_HD inline
#endif

struct RFUint4 {
  uint32_t x, y, z, w;
};

RF_HD RFUint4 RFPhilox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                              uint32_t k0, uint32_t k1) {
  constexpr uint32_t kM0 = 0xD2511F53u;
  constexpr uint32_t kM1 = 0xCD9E8D57u;
  constexpr uint32_t kW0 = 0x9E3779B9u;
  constexpr uint32_t kW1 = 0xBB67AE85u;
  for (int r = 0; r < 10; ++r) {
    const uint64_t p0 = static_cast<uint64_t>(kM0) * c0;
    const uint64_t p1 = static_cast<uint64_t>(kM1) * c2;
    const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
    const uint32_t lo0 = static_cast<uint32_t>(p0);
    const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
    const uint32_t lo1 = static_cast<uint32_t>(p1);
    const uint32_t nc0 = hi1 ^ c1 ^ k0;
    const uint32_t nc1 = lo1;
    const uint32_t nc2 = hi0 ^ c3 ^ k1;
    const uint32_t nc3 = lo0;
    c0 = nc0;
    c1 = nc1;
    c2 = nc2;
    c3 = nc3;
    k0 += kW0;
    k1 += kW1;
  }
  return RFUint4{c0, c1, c2, c3};
}

RF_HD double RFUint32ToUniform01(uint32_t u) {
  return (static_cast<double>(u) + 0.5) * (1.0 / 4294967296.0);
}

// A split must score higher than this. With scikit-learn's rules, the impurity splits need no gain. Hellinger scores
// are not negative; -1 stands for a node without two classes.
RF_HD double RFMinSplitScore(int32_t split_rule, bool sklearn_rules) {
  const bool impurity = split_rule == kRangerSplitVariance || split_rule == kRangerSplitGini ||
                        split_rule == kRangerSplitExtraTrees || split_rule == kRangerSplitHellinger;
  if (!sklearn_rules || !impurity) return 1e-12;
  return split_rule == kRangerSplitHellinger ? -0.5 : -1e300;
}

// Smallest weight of a child. The slack keeps a child that holds exactly the fraction from failing by rounding.
RF_HD double RFMinChildWeight(double fraction, double tree_weight) {
  return fraction * tree_weight * (1.0 - 1e-9);
}

// ---------------------------------------------------------------------------
// Zero-copy cycle-walking 4-round Feistel bijection over [0, n)
// Used for zero-memory AIR (Nembrini et al. 2018) shadow feature permutations.
// ---------------------------------------------------------------------------
RF_HD uint32_t RFFeistelHash(uint32_t val, uint32_t seed, uint32_t tag, uint32_t round) {
  uint32_t h = val ^ (seed * 0x9E3779B9u) ^ (tag * 0x85EBCA6Bu) ^ (round * 0xC2B2AE35u);
  h ^= h >> 16;
  h *= 0x7FEB352Du;
  h ^= h >> 15;
  h *= 0x846CA68Bu;
  h ^= h >> 16;
  return h;
}

RF_HD int32_t RFComputeFeistelBits(int32_t n) {
  if (n <= 1) return 1;
  uint32_t v = static_cast<uint32_t>(n - 1);
  int32_t bits = 0;
  while (v > 0u) {
    v >>= 1;
    ++bits;
  }
  return bits < 2 ? 2 : bits;
}

RF_HD int32_t RFFeistelPermute(int32_t idx, int32_t n, int32_t total_bits,
                               uint32_t seed, uint32_t tag) {
  if (n <= 1) return 0;
  const int32_t half_l = total_bits / 2;
  const int32_t half_r = total_bits - half_l;
  const uint32_t mask_l = (1u << half_l) - 1u;
  const uint32_t mask_r = (1u << half_r) - 1u;
  uint32_t x = static_cast<uint32_t>(idx);
  do {
    uint32_t l = (x >> half_r) & mask_l;
    uint32_t r = x & mask_r;
    for (uint32_t rd = 0u; rd < 4u; ++rd) {
      if (half_l == half_r) {
        const uint32_t f = RFFeistelHash(r, seed, tag, rd);
        const uint32_t nl = r & mask_l;
        const uint32_t nr = (l ^ f) & mask_r;
        l = nl;
        r = nr;
      } else {
        if ((rd & 1u) == 0u) {
          l = (l ^ RFFeistelHash(r, seed, tag, rd)) & mask_l;
        } else {
          r = (r ^ RFFeistelHash(l, seed, tag, rd)) & mask_r;
        }
      }
    }
    x = (l << half_r) | r;
  } while (x >= static_cast<uint32_t>(n));
  return static_cast<int32_t>(x);
}

// ---------------------------------------------------------------------------
// Split-criterion mathematical scoring primitives (exact CPU == CUDA)
// ---------------------------------------------------------------------------

// Log-Beta function via lgamma: log B(a, b) = lgamma(a) + lgamma(b) - lgamma(a + b).
RF_HD double RFLogBeta(double a, double b) {
  return std::lgamma(a) + std::lgamma(b) - std::lgamma(a + b);
}

// Beta node log-likelihood from additive sufficient statistics:
//   (w, sum_y, sum_y2, sum_logy, sum_log1my), matching Wright et al. (2017) / ranger beta split rule.
RF_HD double RFBetaNodeLogLikelihood(double w, double sy, double sy2, double slogy, double slog1my) {
  if (!(w > 1.0)) return -1e300;
  const double mu = sy / w;
  if (!(mu > 1e-6 && mu < 1.0 - 1e-6)) return -1e300;
  double var = (sy2 / w) - mu * mu;
  if (var < 1e-8) var = 1e-8;
  const double max_var = mu * (1.0 - mu) * 0.999;
  if (var >= max_var) var = max_var;
  const double phi = (mu * (1.0 - mu) / var) - 1.0;
  if (!(phi > 1e-6)) return -1e300;
  const double alpha = mu * phi;
  const double beta = (1.0 - mu) * phi;
  if (!(alpha > 1e-6 && beta > 1e-6)) return -1e300;
  return (alpha - 1.0) * slogy + (beta - 1.0) * slog1my - w * RFLogBeta(alpha, beta);
}

// Poisson deviance reduction score:
//   parent_term = S_P * log(S_P / W_P); child score = S_L * log(S_L / W_L) + S_R * log(S_R / W_R) - parent_term.
RF_HD double RFPoissonNodeTerm(double w, double sy) {
  if (!(w > 0.0) || !(sy > 1e-12)) return 0.0;
  return sy * std::log(sy / w);
}

// Hellinger distance split criterion for binary classification (Cieslak et al. 2012 / ranger):
//   H(L, R) = sqrt((sqrt(n_L0/n_P0) - sqrt(n_L1/n_P1))^2 + (sqrt(n_R0/n_P0) - sqrt(n_R1/n_P1))^2).
RF_HD double RFHellingerScore(double l0, double l1, double p0, double p1) {
  if (!(p0 > 1e-12 && p1 > 1e-12)) return -1.0;
  const double r0 = p0 - l0;
  const double r1 = p1 - l1;
  const double d0 = std::sqrt(l0 / p0) - std::sqrt(l1 / p1);
  const double d1 = std::sqrt((r0 > 0.0 ? r0 : 0.0) / p0) - std::sqrt((r1 > 0.0 ? r1 : 0.0) / p1);
  return std::sqrt(d0 * d0 + d1 * d1);
}

// Lausen-Schumacher (1992) / Wright et al. (2017) overflow-free -log(p_adj) debiasing for maxstat.
// Given max standardized statistic b > 0 and candidate cutpoint proportions p_first <= p_last in (0, 1):
//   m = log((p_last * (1 - p_first)) / (p_first * (1 - p_last)))
//   p_adj <= 2 * phi(b) * (b - 1/b) * m + 4 * (1 - Phi(b))  (clamped to [1e-300, 1]).
// Returns -log(p_adj) so larger is strictly more significant and immune to floating-point underflow.
RF_HD double RFMaxstatNegLogP(double b, double p_first, double p_last) {
  if (!(b > 0.0)) return 0.0;
  const double z2 = 0.5 * b * b;
  const double kInvSqrt2Pi = 0.39894228040143267794;
  // Standard normal tail 2 * (1 - Phi(b)) = erfc(b / sqrt(2)).
  const double tail2 = std::erfc(b * 0.70710678118654752440);
  if (p_last <= p_first + 1e-12) {
    // Single valid cutpoint: exact two-sided p = erfc(b / sqrt(2)).
    if (tail2 > 1e-250) {
      return -std::log(tail2);
    }
    return z2 + std::log(b) + 0.22579135264472743;  // asymptotic -log(erfc(b/sqrt(2)))
  }
  const double pf = p_first < 1e-6 ? 1e-6 : (p_first > 1.0 - 1e-6 ? 1.0 - 1e-6 : p_first);
  const double pl = p_last < 1e-6 ? 1e-6 : (p_last > 1.0 - 1e-6 ? 1.0 - 1e-6 : p_last);
  const double m = std::log((pl * (1.0 - pf)) / (pf * (1.0 - pl)));
  if (b > 25.0) {
    // Overflow-free asymptotic log(p_adj) for extreme b where exp(-b^2/2) underflows.
    const double coeff = 2.0 * kInvSqrt2Pi * (b - 1.0 / b) * m + 4.0 * kInvSqrt2Pi / b;
    return z2 - std::log(coeff > 1e-12 ? coeff : 1e-12);
  }
  const double phi = kInvSqrt2Pi * std::exp(-z2);
  double p_adj = 2.0 * phi * (b - (b > 1.0 ? 1.0 / b : 0.0)) * m + 2.0 * tail2;
  if (p_adj > 1.0) p_adj = 1.0;
  if (p_adj < 1e-300) p_adj = 1e-300;
  return -std::log(p_adj);
}

}  // namespace Falcata

#endif  // FALCATA_SRC_RANGER_RANGER_MATH_HPP_
