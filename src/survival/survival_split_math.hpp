/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_SURVIVAL_SURVIVAL_SPLIT_MATH_HPP_
#define FALCATA_SRC_SURVIVAL_SURVIVAL_SPLIT_MATH_HPP_

#include <Falcata/survival_forest.h>

#include <cmath>
#include <cstdint>
#include <limits>

#ifdef __CUDACC__
#define SF_HD __host__ __device__ __forceinline__
#else
#define SF_HD inline
#endif

namespace Falcata {
namespace SurvivalMath {

constexpr double kEps = 1e-12;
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

// Fast unbiased map from uint32_t to [0, n) using Lemire's multiply-high method.
SF_HD uint32_t SFMapRange(uint32_t h, uint32_t n) {
  return static_cast<uint32_t>((static_cast<uint64_t>(h) * static_cast<uint64_t>(n)) >> 32);
}

// Compute the hypergeometric finite-population correction factor for Mantel-Haenszel log-rank:
// For unweighted data (Y_total == n_total), w_avg == 1 and this equals (Y - d) / (Y - 1) exactly.
// For positive normalized weights, w_avg = Y / n_total guarantees strict scale invariance and
// positivity whenever n_total >= 2 and Y_total > d_cur.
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
// Returns -1.0 if split is invalid or degenerate.
SF_HD double FinalizeLogRankScore(double U, double V,
                                  double w_left, double w_right,
                                  double ev_left, double ev_right,
                                  double min_samples_leaf, double min_events_leaf) {
  if (w_left < min_samples_leaf || w_right < min_samples_leaf ||
      ev_left < min_events_leaf || ev_right < min_events_leaf) {
    return -1.0;
  }
  if (!(V > kEps) || !SFIsFinite(U) || !SFIsFinite(V)) {
    return -1.0;
  }
  const double z = SFFabs(U) / SFSqrt(V);
  return (SFIsFinite(z) && z > 0.0) ? z : -1.0;
}

// Compute permutation log-rank-score statistic |sum_L w_i m_i| / sqrt(W_L * W_R / W_S * var_m).
// Returns -1.0 if split is invalid or degenerate.
SF_HD double FinalizeLogRankScoreStat(double sum_m_left,
                                      double w_left, double w_right,
                                      double w_total, double parent_var_m,
                                      double ev_left, double ev_right,
                                      double min_samples_leaf, double min_events_leaf) {
  if (w_left < min_samples_leaf || w_right < min_samples_leaf ||
      ev_left < min_events_leaf || ev_right < min_events_leaf) {
    return -1.0;
  }
  if (!(w_total > kEps) || !(parent_var_m > kEps)) {
    return -1.0;
  }
  const double v = (w_left * w_right / w_total) * parent_var_m;
  if (!(v > kEps) || !SFIsFinite(sum_m_left) || !SFIsFinite(v)) {
    return -1.0;
  }
  const double z = SFFabs(sum_m_left) / SFSqrt(v);
  return (SFIsFinite(z) && z > 0.0) ? z : -1.0;
}

// Deterministic strict-better comparison for split selection:
// 1. Higher score wins (outside tiny tie tolerance 1e-12 * max(1, best_score) to avoid
//    1-ULP FP rounding differences between CPU and GPU).
// 2. Tie-break by lower feature index, then lower bin index, then default_left == 1.
SF_HD bool IsBetterSplit(double score, int32_t feat, int32_t bin, uint8_t def_left,
                         double best_score, int32_t best_feat, int32_t best_bin, uint8_t best_def_left) {
  if (!(score > 0.0)) return false;
  if (best_feat < 0) return true;
  const double scale = (best_score > 1.0) ? best_score : 1.0;
  const double diff = score - best_score;
  if (diff > 1e-12 * scale) return true;
  if (diff < -1e-12 * scale) return false;
  if (feat != best_feat) return feat < best_feat;
  if (bin != best_bin) return bin < best_bin;
  return def_left > best_def_left;
}

}  // namespace SurvivalMath
}  // namespace Falcata

#endif  // FALCATA_SRC_SURVIVAL_SURVIVAL_SPLIT_MATH_HPP_
