/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_SURVIVAL_SURVIVAL_SPLIT_MATH_HPP_
#define FALCATA_SRC_SURVIVAL_SURVIVAL_SPLIT_MATH_HPP_

#include <Falcata/survival_forest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#ifdef __CUDACC__
#define SF_HD __host__ __device__ __forceinline__
#else
#define SF_HD inline
#endif

namespace Falcata {
namespace SurvivalMath {

constexpr double kEps = 1e-12;
// Relative slack for weighted minimum leaf/event boundary comparisons so 1-ULP rounding
// from weight normalization cannot flip boundary eligibility across scales or devices.
constexpr double kMinLeafRelSlack = 1e-11;
// Minimum signal-to-noise threshold rejecting mathematically zero (roundoff-only) numerators.
constexpr double kNullNumeratorRelTol = 1e-10;

constexpr uint32_t kDomainBootstrap = 0x53464253u;   // "SFBS"
constexpr uint32_t kDomainSubsample = 0x53465353u;   // "SFSS"
constexpr uint32_t kDomainHonest = 0x5346484Eu;      // "SFHN"
constexpr uint32_t kDomainColSample = 0x53464353u;   // "SFCS"

SF_HD bool SFIsFinite(double x) {
#ifdef __CUDA_ARCH__
  return isfinite(x);
#else
  return std::isfinite(x);
#endif
}

SF_HD double SFSqrt(double x) {
#ifdef __CUDA_ARCH__
  return sqrt(x);
#else
  return std::sqrt(x);
#endif
}

SF_HD double SFFabs(double x) {
#ifdef __CUDA_ARCH__
  return fabs(x);
#else
  return std::fabs(x);
#endif
}

SF_HD double SFLog(double x) {
#ifdef __CUDA_ARCH__
  return log(x);
#else
  return std::log(x);
#endif
}

SF_HD double SFErfc(double x) {
#ifdef __CUDA_ARCH__
  return erfc(x);
#else
  return std::erfc(x);
#endif
}

// Deterministic 10-round Philox4x32 counter-based PRNG returning a uniform uint32_t.
// Bit-identical on CPU and CUDA.
SF_HD uint32_t SFPhiloxU32(uint32_t key0, uint32_t key1,
                           uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3) {
  constexpr uint32_t kM0 = 0xD2511F53u;
  constexpr uint32_t kM1 = 0xCD9E8D57u;
  constexpr uint32_t kW0 = 0x9E3779B9u;
  constexpr uint32_t kW1 = 0xBB67AE85u;
  uint32_t k0 = key0;
  uint32_t k1 = key1;
  for (int r = 0; r < 10; ++r) {
    const uint64_t p0 = static_cast<uint64_t>(kM0) * static_cast<uint64_t>(c0);
    const uint64_t p1 = static_cast<uint64_t>(kM1) * static_cast<uint64_t>(c2);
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
  return c0;
}

// Fast multiply-high map from uint32_t to [0, n) (Lemire fast range reduction; max bias < n / 2^32).
SF_HD uint32_t SFMapRange(uint32_t h, uint32_t n) {
  return static_cast<uint32_t>((static_cast<uint64_t>(h) * static_cast<uint64_t>(n)) >> 32);
}

// Scale-invariant minimum-count check resilient to 1-ULP floating-point normalization rounding.
SF_HD bool MeetsMinBound(double val, double min_req) {
  if (min_req <= 0.0) return true;
  return val >= min_req * (1.0 - kMinLeafRelSlack);
}

// Compute the hypergeometric finite-population correction factor for Mantel-Haenszel log-rank:
// For unweighted data (Y_total == n_total), w_avg == 1 and this equals (Y - d) / (Y - 1) exactly.
// For unequal positive weights, w_avg = Y / n_total provides a scale-invariant weighted extension
// that remains strictly positive whenever n_total >= 2 and Y_total > d_cur.
SF_HD double ComputeLogRankFPC(double Y_total, double d_cur, int32_t n_total) {
  if (n_total < 2 || Y_total <= d_cur || Y_total <= kEps || d_cur <= 0.0) {
    return 0.0;
  }
  const double w_avg = Y_total / static_cast<double>(n_total);
  const double denom = Y_total - w_avg;
  if (denom <= kEps) {
    return 0.0;
  }
  const double fpc = (Y_total - d_cur) / denom;
  return (fpc > 0.0) ? fpc : 0.0;
}

// Compute split statistic |U| / sqrt(V) from exact log-rank numerator U and variance V.
// u_scale bounds the scale of accumulated numerator terms so exact-null splits with roundoff-only
// U (|U| <= kNullNumeratorRelTol * max(1, u_scale)) are cleanly rejected.
SF_HD double FinalizeLogRankScore(double U, double V, double u_scale,
                                  double w_left, double w_right,
                                  double ev_left, double ev_right,
                                  double min_samples_leaf, double min_events_leaf) {
  if (!MeetsMinBound(w_left, min_samples_leaf) ||
      !MeetsMinBound(w_right, min_samples_leaf) ||
      !MeetsMinBound(ev_left, min_events_leaf) ||
      !MeetsMinBound(ev_right, min_events_leaf)) {
    return -1.0;
  }
  if (!(V > kEps) || !SFIsFinite(U) || !SFIsFinite(V)) {
    return -1.0;
  }
  const double abs_u = SFFabs(U);
  const double ref_scale = (u_scale > 1.0) ? u_scale : 1.0;
  if (abs_u <= kNullNumeratorRelTol * ref_scale) {
    return -1.0;
  }
  const double z = abs_u / SFSqrt(V);
  return (SFIsFinite(z) && z > kNullNumeratorRelTol) ? z : -1.0;
}

// Compute finite-sample permutation log-rank-score statistic:
//   |sum_L w_i (m_i - m_bar)| / sqrt( (W_L * W_R / W_S) * S^2_m )
// where S^2_m = sum_S w_i (m_i - m_bar)^2 / (W_S * (1 - 1 / n_S)) reduces to the exact
// Hothorn & Lausen (2003) finite-sample permutation variance (n_L * n_R / (n * (n - 1))) * sum(m_i^2)
// for unweighted data and remains strictly scale-invariant under positive sample weights.
SF_HD double FinalizeLogRankScoreStat(double sum_m_left, double m_abs_scale,
                                      double w_left, double w_right,
                                      double w_total, double parent_var_m,
                                      double ev_left, double ev_right,
                                      double min_samples_leaf, double min_events_leaf) {
  if (!MeetsMinBound(w_left, min_samples_leaf) ||
      !MeetsMinBound(w_right, min_samples_leaf) ||
      !MeetsMinBound(ev_left, min_events_leaf) ||
      !MeetsMinBound(ev_right, min_events_leaf)) {
    return -1.0;
  }
  if (!(w_total > kEps) || !(parent_var_m > kEps)) {
    return -1.0;
  }
  const double abs_u = SFFabs(sum_m_left);
  const double ref_scale = (m_abs_scale > 1.0) ? m_abs_scale : 1.0;
  if (abs_u <= kNullNumeratorRelTol * ref_scale) {
    return -1.0;
  }
  const double v = (w_left * w_right / w_total) * parent_var_m;
  if (!(v > kEps) || !SFIsFinite(sum_m_left) || !SFIsFinite(v)) {
    return -1.0;
  }
  const double z = abs_u / SFSqrt(v);
  return (SFIsFinite(z) && z > kNullNumeratorRelTol) ? z : -1.0;
}

// Exact Harrell's C-index binary split score |C(L, R) - 0.5| (Schmid et al., 2016):
//   |sum_{i in L} w_i (delta_i * A_i - B_i)| / (2 * C_total)
// where C_total = sum_{i in S} w_i * delta_i * A_i is the total weight of comparable pairs in S.
SF_HD double FinalizeCIndexScore(double sum_wc_left, double c_abs_scale, double c_total,
                                 double w_left, double w_right,
                                 double ev_left, double ev_right,
                                 double min_samples_leaf, double min_events_leaf) {
  if (!MeetsMinBound(w_left, min_samples_leaf) ||
      !MeetsMinBound(w_right, min_samples_leaf) ||
      !MeetsMinBound(ev_left, min_events_leaf) ||
      !MeetsMinBound(ev_right, min_events_leaf)) {
    return -1.0;
  }
  if (!(c_total > kEps) || !SFIsFinite(sum_wc_left) || !SFIsFinite(c_total)) {
    return -1.0;
  }
  const double abs_u = SFFabs(sum_wc_left);
  const double ref_scale = (c_abs_scale > 1.0) ? c_abs_scale : 1.0;
  if (abs_u <= kNullNumeratorRelTol * ref_scale) {
    return -1.0;
  }
  const double score = abs_u / (2.0 * c_total);
  return (SFIsFinite(score) && score > kNullNumeratorRelTol) ? score : -1.0;
}

// Compute -log(p_adj) for maximally selected rank statistics (Lausen & Schumacher, 1992;
// Wright, Dankowski & Ziegler, 2017) in overflow/underflow-free negative log p-value space.
// Higher values correspond to smaller adjusted p-values (more significant splits).
SF_HD double ComputeMaxstatNegLogPValue(double max_z, double eps1, double eps2,
                                        int32_t n_cutpoints) {
  if (!(max_z > 0.0) || !SFIsFinite(max_z) || n_cutpoints <= 0) return -1.0;
  constexpr double kInvSqrt2 = 0.70710678118654752440;
  constexpr double kHalfLog2Pi = 0.91893853320467274178;
  constexpr double kHalfLogPiOver2 = 0.22579135264472743236;

  // Two-sided normal tail -log(erfc(z / sqrt(2))) with exact asymptotic continuation for z > 25.
  double neg_log_p_single = 0.0;
  if (max_z <= 25.0) {
    const double p1 = SFErfc(max_z * kInvSqrt2);
    neg_log_p_single = (p1 > 0.0) ? -SFLog(p1) : (0.5 * max_z * max_z + SFLog(max_z) + kHalfLogPiOver2);
  } else {
    neg_log_p_single = 0.5 * max_z * max_z + SFLog(max_z) + kHalfLogPiOver2 + 1.0 / (max_z * max_z);
  }

  if (n_cutpoints == 1) {
    return (neg_log_p_single > 0.0) ? neg_log_p_single : 0.0;
  }

  // Bonferroni upper bound on p_adj => lower bound on -log(p_adj).
  const double neg_log_p_bonf = neg_log_p_single - SFLog(static_cast<double>(n_cutpoints));
  double best_neg_log_p = (neg_log_p_bonf > 0.0) ? neg_log_p_bonf : 0.0;

  // Lausen & Schumacher (1992) asymptotic adjusted p-value approximation for z >= 1:
  //   p_LS(z) = phi(z) * (4 / z + (z - 1 / z) * log(((1 - eps1) * eps2) / (eps1 * (1 - eps2))))
  if (max_z >= 1.0 && eps1 > kEps && eps2 < 1.0 - kEps && eps2 > eps1 + kEps) {
    const double odds_ratio = ((1.0 - eps1) * eps2) / (eps1 * (1.0 - eps2));
    if (odds_ratio > 1.0 && SFIsFinite(odds_ratio)) {
      const double log_odds = SFLog(odds_ratio);
      const double factor = (4.0 / max_z) + (max_z - 1.0 / max_z) * log_odds;
      if (factor > kEps && SFIsFinite(factor)) {
        const double neg_log_p_ls = 0.5 * max_z * max_z + kHalfLog2Pi - SFLog(factor);
        if (neg_log_p_ls > best_neg_log_p) {
          best_neg_log_p = neg_log_p_ls;
        }
      }
    }
  }
  return SFIsFinite(best_neg_log_p) ? best_neg_log_p : -1.0;
}

// Strictly monotonic, transitive 40-bit-significand quantization of a positive finite double.
// Because IEEE-754 positive double bit patterns preserve numeric order, rounding and dropping
// the bottom 12 mantissa bits (~2e-13 relative tolerance) absorbs CPU vs GPU summation-order
// ULP differences while guaranteeing a mathematically valid strict weak ordering for sorting
// and parallel reductions across the full positive double dynamic range.
SF_HD uint64_t QuantizePositiveScore(double s) {
  if (!(s > 0.0) || !SFIsFinite(s)) return 0ULL;
#ifdef __CUDA_ARCH__
  const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(s));
#else
  uint64_t bits = 0ULL;
  static_assert(sizeof(double) == sizeof(uint64_t), "IEEE-754 double required");
  std::memcpy(&bits, &s, sizeof(uint64_t));
#endif
  return (bits + 0x800ULL) >> 12;
}

// Strict weak ordering for deterministic split selection using quantized score keys.
SF_HD bool IsBetterSplit(double score, int32_t feat, int32_t bin, uint8_t def_left,
                         double best_score, int32_t best_feat, int32_t best_bin, uint8_t best_def_left) {
  if (!(score > 0.0)) return false;
  if (best_feat < 0) return true;
  const uint64_t qs = QuantizePositiveScore(score);
  const uint64_t qb = QuantizePositiveScore(best_score);
  if (qs != qb) return qs > qb;
  if (feat != best_feat) return feat < best_feat;
  if (bin != best_bin) return bin < best_bin;
  return def_left > best_def_left;
}

}  // namespace SurvivalMath
}  // namespace Falcata

#endif  // FALCATA_SRC_SURVIVAL_SURVIVAL_SPLIT_MATH_HPP_
