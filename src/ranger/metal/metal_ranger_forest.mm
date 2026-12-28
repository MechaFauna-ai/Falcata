/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 *
 * Apple Silicon Metal backend for FitRangerForest (all 7 split rules:
 * variance, gini, extratrees, hellinger, maxstat, beta, poisson; both
 * ranger's rules and scikit-learn's rules; AIR shadow features via Feistel
 * permutation; unordered categorical ordering; quantreg).
 */
#ifdef USE_METAL

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <Falcata/ranger_forest.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "../../io/metal/metal_soft_fp64_msl.hpp"
#include "../../metal/metal_context.hpp"
#include "../geurts_math.hpp"
#include "../ranger_internal.hpp"
#include "../ranger_math.hpp"

namespace Falcata {
namespace {

constexpr const char* kRangerMetalLibKey = "falcata_ranger_forest_metal_v5";

struct ActiveNodeMetal {
  int32_t b;
  int32_t tree_id;
  int32_t nid;
  int32_t start;
  int32_t end;
  int32_t pad0;
  uint64_t key;
};
static_assert(sizeof(ActiveNodeMetal) == 32, "ActiveNodeMetal layout mismatch");

struct NodeStatMetal {
  int32_t total_inbag_cnt;
  int32_t can_split;
  double parent_w;
  double parent_sy;
  double parent_sy2;
  double parent_slogy;
  double parent_slog1my;
  double mean_y;
  double parent_var_s;
  double parent_beta_ll;
  double parent_pois;
  double parent_gini_s;
  double parent_sigma2;
};
static_assert(sizeof(NodeStatMetal) == 96, "NodeStatMetal layout mismatch");

struct CandSplitMetal {
  double score;
  double imp_gain;
  int32_t feat_id;
  uint8_t bin_thr;
  uint8_t default_left;
  uint8_t is_cat;
  uint8_t varies;
  uint8_t next_bin;
  uint8_t has_missing;
  uint8_t pad0;
  uint8_t pad1;
  uint32_t cat_mask[8];
  uint32_t pad2;
};
static_assert(sizeof(CandSplitMetal) == 64, "CandSplitMetal layout mismatch");

struct RangerStatsParams {
  int32_t n_active;
  int32_t n_rows;
  int32_t num_classes;
  int32_t is_reg;
  int32_t split_rule;
  int32_t min_node_size;
  int32_t min_bucket;
  int32_t sklearn_rules;
  int32_t depth;
  int32_t max_depth;
  int32_t use_f64_stats;
  int32_t pad0;
};
static_assert(sizeof(RangerStatsParams) == 48, "RangerStatsParams layout mismatch");

struct RangerHistParams {
  int32_t n_spl;
  int32_t max_cands;
  int32_t n_rows;
  int32_t n_features;
  int32_t num_classes;
  int32_t split_rule;
  int32_t sklearn_rules;
  int32_t min_bucket;
  int32_t num_random_splits;
  int32_t respect_unordered_factors;
  uint32_t seed;
  int32_t feistel_bits;
  int32_t shift_y;
  int32_t shift_y2;
  int32_t shift_logy;
  int32_t shift_log1my;
  int32_t use_f64_stats;
  float scale_y_f32;
  double alpha;
  double minprop;
  double inv_scale_y;
  double inv_scale_y2;
  double inv_scale_logy;
  double inv_scale_log1my;
  double min_score;
};
static_assert(sizeof(RangerHistParams) == 128, "RangerHistParams layout mismatch");

struct RangerPartParams {
  int32_t n_spl;
  int32_t max_cands;
  int32_t n_rows;
  int32_t n_features;
  uint32_t seed;
  int32_t feistel_bits;
  int32_t first_only;
  int32_t pad0;
};
static_assert(sizeof(RangerPartParams) == 32, "RangerPartParams layout mismatch");

static const char* kRangerMetalMSLBody = R"MSL(
constant int kRangerSplitVariance = 0;
constant int kRangerSplitGini = 1;
constant int kRangerSplitExtraTrees = 2;
constant int kRangerSplitHellinger = 3;
constant int kRangerSplitMaxstat = 4;
constant int kRangerSplitBeta = 5;
constant int kRangerSplitPoisson = 6;
constant int kRangerFactorOrder = 1;
constant uint kRangerMissingBin = 255u;

constant ulong kF64Zero = 0x0000000000000000UL;
constant ulong kF64Neg1e300 = 0xFE37E43C8800759CUL;  // -1e300
constant ulong kF64_1e_12 = 0x3D719799812DEA11UL;    // 1e-12
constant ulong kF64Neg1 = 0xBFF0000000000000UL;      // -1.0
constant ulong kF64Neg1e30 = 0xC6293E5939A08CEAUL;   // -1e30
constant ulong kF64Neg1e20 = 0xC415AF1D78B58C40UL;   // -1e20

struct ActiveNodeMetal {
  int b;
  int tree_id;
  int nid;
  int start;
  int end;
  int pad0;
  ulong key;
};

struct NodeStatMetal {
  int total_inbag_cnt;
  int can_split;
  ulong parent_w;
  ulong parent_sy;
  ulong parent_sy2;
  ulong parent_slogy;
  ulong parent_slog1my;
  ulong mean_y;
  ulong parent_var_s;
  ulong parent_beta_ll;
  ulong parent_pois;
  ulong parent_gini_s;
  ulong parent_sigma2;
};

struct CandSplitMetal {
  ulong score;
  ulong imp_gain;
  int feat_id;
  uchar bin_thr;
  uchar default_left;
  uchar is_cat;
  uchar varies;
  uchar next_bin;
  uchar has_missing;
  uchar pad0;
  uchar pad1;
  uint cat_mask[8];
  uint pad2;
};

struct RangerStatsParams {
  int n_active;
  int n_rows;
  int num_classes;
  int is_reg;
  int split_rule;
  int min_node_size;
  int min_bucket;
  int sklearn_rules;
  int depth;
  int max_depth;
  int use_f64_stats;
  int pad0;
};

struct RangerHistParams {
  int n_spl;
  int max_cands;
  int n_rows;
  int n_features;
  int num_classes;
  int split_rule;
  int sklearn_rules;
  int min_bucket;
  int num_random_splits;
  int respect_unordered_factors;
  uint seed;
  int feistel_bits;
  int shift_y;
  int shift_y2;
  int shift_logy;
  int shift_log1my;
  int use_f64_stats;
  float scale_y_f32;
  ulong alpha;
  ulong minprop;
  ulong inv_scale_y;
  ulong inv_scale_y2;
  ulong inv_scale_logy;
  ulong inv_scale_log1my;
  ulong min_score;
};

struct RangerPartParams {
  int n_spl;
  int max_cands;
  int n_rows;
  int n_features;
  uint seed;
  int feistel_bits;
  int first_only;
  int pad0;
};

inline ulong f64_from_i64(long x) {
  if (x < 0L) return kF64SignMask | f64_from_u64(0UL - as_type<ulong>(x));
  return f64_from_u64(as_type<ulong>(x));
}

inline ulong f64_max(ulong a, ulong b) {
  return f64_gt(a, b) ? a : b;
}

inline long rf_mul_f32_pow2_to_i64_rne(uint mult, float x, int shift) {
  if (mult == 0u) return 0L;
  uint u = as_type<uint>(x);
  uint exp_bits = (u >> 23) & 0xFFu;
  uint frac = u & 0x7FFFFFu;
  if (exp_bits == 0xFFu) return 0L;
  if (exp_bits == 0u && frac == 0u) return 0L;
  bool neg = (u >> 31) != 0u;
  ulong mant;
  int raw_exp;
  if (exp_bits == 0u) {
    mant = (ulong)frac;
    raw_exp = -126;
  } else {
    mant = (1UL << 23) | (ulong)frac;
    raw_exp = (int)exp_bits - 127;
  }
  ulong prod = mant * (ulong)mult;
  int e = raw_exp - 23 + shift;
  ulong mag = 0UL;
  if (e >= 0) {
    int lz = (int)clz(prod);
    if (e >= lz) {
      mag = 0x7FFFFFFFFFFFFFFFUL;
    } else {
      mag = prod << e;
    }
  } else {
    int rsh = -e;
    if (rsh >= 64) {
      mag = 0UL;
    } else {
      ulong q = prod >> rsh;
      ulong half_bit = 1UL << (rsh - 1);
      ulong rem = prod & ((1UL << rsh) - 1UL);
      if (rem > half_bit || (rem == half_bit && (q & 1UL) != 0UL)) {
        q += 1UL;
      }
      mag = q;
    }
  }
  if (neg) {
    return (mag >= 0x8000000000000000UL) ? (-9223372036854775807L - 1L) : (-long(mag));
  }
  return (mag >= 0x7FFFFFFFFFFFFFFFUL) ? 9223372036854775807L : long(mag);
}

inline long rf_f64_pow2_to_i64_rne(ulong bits, int shift) {
  ulong abs_b = bits & kF64AbsMask;
  if (abs_b == 0UL || abs_b >= kF64PosInf) return 0L;
  bool neg = (bits >> 63) != 0UL;
  int exp_u;
  ulong mant;
  f64_unpack_norm53(bits, exp_u, mant);
  int e = (exp_u - 1023) - 52 + shift;
  ulong mag = 0UL;
  if (e >= 0) {
    int lz = (int)clz(mant);
    if (e >= lz) {
      mag = 0x7FFFFFFFFFFFFFFFUL;
    } else {
      mag = mant << e;
    }
  } else {
    int rsh = -e;
    if (rsh >= 64) {
      mag = 0UL;
    } else {
      ulong q = mant >> rsh;
      ulong half_bit = 1UL << (rsh - 1);
      ulong rem = mant & ((1UL << rsh) - 1UL);
      if (rem > half_bit || (rem == half_bit && (q & 1UL) != 0UL)) {
        q += 1UL;
      }
      mag = q;
    }
  }
  if (neg) {
    return (mag >= 0x8000000000000000UL) ? (-9223372036854775807L - 1L) : (-long(mag));
  }
  return (mag >= 0x7FFFFFFFFFFFFFFFUL) ? 9223372036854775807L : long(mag);
}

inline void tg_atomic_add_i64(threadgroup atomic_uint* lo, threadgroup atomic_uint* hi, long val) {
  ulong u = as_type<ulong>(val);
  uint u_lo = (uint)(u & 0xFFFFFFFFUL);
  uint u_hi = (uint)(u >> 32);
  uint old_lo = atomic_fetch_add_explicit(lo, u_lo, memory_order_relaxed);
  uint carry = ((old_lo + u_lo) < old_lo) ? 1u : 0u;
  atomic_fetch_add_explicit(hi, u_hi + carry, memory_order_relaxed);
}

inline ulong tg_load_i64_f64(threadgroup atomic_uint* lo, threadgroup atomic_uint* hi, ulong inv_scale) {
  uint l = atomic_load_explicit(lo, memory_order_relaxed);
  uint h = atomic_load_explicit(hi, memory_order_relaxed);
  long q = as_type<long>((ulong)l | ((ulong)h << 32));
  return f64_mul(f64_from_i64(q), inv_scale);
}

inline float2 dd_two_sum(float a, float b) {
  float s = a + b;
  float v = s - a;
  float e = (a - (s - v)) + (b - v);
  return float2(s, e);
}

inline float2 dd_add(float2 a, float2 b) {
  float2 s = dd_two_sum(a.x, b.x);
  float2 t = dd_two_sum(a.y, b.y);
  s.y += t.x;
  s = dd_two_sum(s.x, s.y);
  s.y += t.y;
  return dd_two_sum(s.x, s.y);
}

inline float2 dd_add_f(float2 a, float b) {
  float2 s = dd_two_sum(a.x, b);
  s.y += a.y;
  return dd_two_sum(s.x, s.y);
}

inline float2 dd_sub(float2 a, float2 b) {
  return dd_add(a, float2(-b.x, -b.y));
}

inline float2 dd_mul(float2 a, float2 b) {
  float p = a.x * b.x;
  float e = fma(a.x, b.x, -p) + a.x * b.y + a.y * b.x;
  return dd_two_sum(p, e);
}

inline float2 dd_div(float2 a, float2 b) {
  float q1 = a.x / b.x;
  float2 r = dd_sub(a, dd_mul(float2(q1, 0.0f), b));
  float q2 = r.x / b.x;
  return dd_two_sum(q1, q2);
}

inline float2 dd_from_f64(ulong u) {
  float hi = f64_to_f32(u);
  if (!isfinite(hi)) return float2(hi, 0.0f);
  float lo = f64_to_f32(f64_sub(u, f64_from_f32(hi)));
  return dd_two_sum(hi, lo);
}

inline ulong f64_from_dd(float2 x) {
  return f64_add(f64_from_f32(x.x), f64_from_f32(x.y));
}

inline float2 dd_from_i64(long x) {
  float hi = (float)x;
  if (abs(hi) < 4.611686e18f) {
    float lo = (float)(x - (long)hi);
    return dd_two_sum(hi, lo);
  }
  return float2(hi, 0.0f);
}

inline float2 dd_from_u64(ulong x) {
  float hi = (float)x;
  if (hi < 9.223372e18f) {
    float lo = (float)((long)(x - (ulong)hi));
    return dd_two_sum(hi, lo);
  }
  return float2(hi, 0.0f);
}

inline bool dd_gt(float2 a, float2 b) {
  return (a.x > b.x) || (a.x == b.x && a.y > b.y);
}

inline bool dd_near(float2 a, float2 b, float ref_scale) {
  float diff = abs((a.x - b.x) + (a.y - b.y));
  float sc = max(ref_scale, max(abs(a.x), abs(b.x)));
  return diff <= 1e-10f * max(sc, 1e-30f);
}

inline float2 dd_log(float2 x) {
  uint u = as_type<uint>(x.x);
  int e = (int)((u >> 23) & 0xFFu) - 127;
  float scale = as_type<float>((uint)(127 - e) << 23);
  float2 m = dd_mul(x, float2(scale, 0.0f));
  if (m.x > 1.41421356f) {
    m = dd_mul(m, float2(0.5f, 0.0f));
    e += 1;
  }
  float2 t = dd_div(dd_sub(m, float2(1.0f, 0.0f)), dd_add(m, float2(1.0f, 0.0f)));
  float2 t2 = dd_mul(t, t);
  float2 acc = dd_div(float2(1.0f, 0.0f), float2(11.0f, 0.0f));
  acc = dd_add(dd_mul(acc, t2), dd_div(float2(1.0f, 0.0f), float2(9.0f, 0.0f)));
  acc = dd_add(dd_mul(acc, t2), dd_div(float2(1.0f, 0.0f), float2(7.0f, 0.0f)));
  acc = dd_add(dd_mul(acc, t2), dd_div(float2(1.0f, 0.0f), float2(5.0f, 0.0f)));
  acc = dd_add(dd_mul(acc, t2), dd_div(float2(1.0f, 0.0f), float2(3.0f, 0.0f)));
  acc = dd_add(dd_mul(acc, t2), float2(1.0f, 0.0f));
  float2 log_m = dd_mul(dd_mul(float2(2.0f, 0.0f), t), acc);
  float2 ln2 = float2(0.6931471824645996f, -1.904654323148236e-9f);
  return dd_add(log_m, dd_mul(float2((float)e, 0.0f), ln2));
}

inline float2 rf_lgamma_dd(float2 z) {
  float2 shift_prod = float2(1.0f, 0.0f);
  float2 zs = z;
  while (zs.x < 10.0f) {
    shift_prod = dd_mul(shift_prod, zs);
    zs = dd_add(zs, float2(1.0f, 0.0f));
  }
  float2 log_z = dd_log(zs);
  float2 half_ln2pi = float2(0.9189385175704956f, 1.5634177177185086e-8f);
  float2 inv_z = dd_div(float2(1.0f, 0.0f), zs);
  float2 inv_z2 = dd_mul(inv_z, inv_z);
  float2 series = dd_div(float2(-1.0f, 0.0f), float2(1680.0f, 0.0f));
  series = dd_add(dd_mul(series, inv_z2), dd_div(float2(1.0f, 0.0f), float2(1260.0f, 0.0f)));
  series = dd_add(dd_mul(series, inv_z2), dd_div(float2(-1.0f, 0.0f), float2(360.0f, 0.0f)));
  series = dd_add(dd_mul(series, inv_z2), dd_div(float2(1.0f, 0.0f), float2(12.0f, 0.0f)));
  series = dd_mul(series, inv_z);
  float2 res = dd_add(dd_sub(dd_mul(dd_sub(zs, float2(0.5f, 0.0f)), log_z), zs), half_ln2pi);
  res = dd_add(res, series);
  if (shift_prod.x != 1.0f || shift_prod.y != 0.0f) {
    res = dd_sub(res, dd_log(shift_prod));
  }
  return res;
}

inline ulong rf_beta_ll_f64(ulong w_u, ulong sy_u, ulong sy2_u, ulong slogy_u, ulong slog1my_u) {
  if (!f64_gt(w_u, kF64One)) return kF64Neg1e30;
  float2 w = dd_from_f64(w_u);
  float2 sy = dd_from_f64(sy_u);
  float2 sy2 = dd_from_f64(sy2_u);
  float2 slogy = dd_from_f64(slogy_u);
  float2 slog1my = dd_from_f64(slog1my_u);
  float2 mu = dd_div(sy, w);
  if (!(mu.x > 1e-6f && mu.x < 1.0f - 1e-6f)) return kF64Neg1e30;
  float2 one = float2(1.0f, 0.0f);
  float2 one_m_mu = dd_sub(one, mu);
  float2 var = dd_sub(dd_div(sy2, w), dd_mul(mu, mu));
  if (var.x < 1e-8f) var = float2(1e-8f, 0.0f);
  float2 max_var = dd_mul(dd_mul(mu, one_m_mu), float2(0.999f, 0.0f));
  if (var.x >= max_var.x) var = max_var;
  float2 phi = dd_sub(dd_div(dd_mul(mu, one_m_mu), var), one);
  if (!(phi.x > 1e-6f)) return kF64Neg1e30;
  float2 alpha = dd_mul(mu, phi);
  float2 beta = dd_mul(one_m_mu, phi);
  if (!(alpha.x > 1e-6f && beta.x > 1e-6f)) return kF64Neg1e30;
  float2 log_beta = dd_sub(dd_add(rf_lgamma_dd(alpha), rf_lgamma_dd(beta)), rf_lgamma_dd(dd_add(alpha, beta)));
  float2 t1 = dd_mul(dd_sub(alpha, one), slogy);
  float2 t2 = dd_mul(dd_sub(beta, one), slog1my);
  return f64_from_dd(dd_sub(dd_add(t1, t2), dd_mul(w, log_beta)));
}

inline ulong rf_poisson_term_f64(ulong w_u, ulong sy_u) {
  if (!f64_gt(w_u, kF64Zero) || !f64_gt(sy_u, kF64_1e_12)) return kF64Zero;
  float2 w = dd_from_f64(w_u);
  float2 sy = dd_from_f64(sy_u);
  return f64_from_dd(dd_mul(sy, dd_log(dd_div(sy, w))));
}

inline ulong rf_hellinger_score_f64(ulong l0, ulong l1, ulong p0, ulong p1) {
  if (!(f64_gt(p0, kF64_1e_12) && f64_gt(p1, kF64_1e_12))) return kF64Neg1;
  ulong r0 = f64_max(f64_sub(p0, l0), kF64Zero);
  ulong r1 = f64_max(f64_sub(p1, l1), kF64Zero);
  ulong d0 = f64_sub(f64_sqrt(f64_div(f64_max(l0, kF64Zero), p0)),
                     f64_sqrt(f64_div(f64_max(l1, kF64Zero), p1)));
  ulong d1 = f64_sub(f64_sqrt(f64_div(r0, p0)),
                     f64_sqrt(f64_div(r1, p1)));
  return f64_sqrt(f64_add(f64_mul(d0, d0), f64_mul(d1, d1)));
}

inline float rf_erfc_pos(float x) {
  float t = 1.0f / (1.0f + 0.3275911f * x);
  float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f +
               t * (-1.453152027f + t * 1.061405429f))));
  return poly * exp(-x * x);
}

inline ulong rf_maxstat_neg_log_p_f64(float b, float p_first, float p_last) {
  if (!(b > 0.0f)) return kF64Zero;
  float z2 = 0.5f * b * b;
  const float kInvSqrt2Pi = 0.3989422804f;
  if (p_last <= p_first + 1e-6f) {
    if (b < 8.5f) {
      float tail2 = rf_erfc_pos(b * 0.7071067812f);
      if (tail2 > 1e-35f) return f64_from_f32(-log(tail2));
    }
    return f64_from_f32(z2 + log(b) + 0.2257913526f);
  }
  float pf = clamp(p_first, 1e-6f, 1.0f - 1e-6f);
  float pl = clamp(p_last, 1e-6f, 1.0f - 1e-6f);
  float m = log((pl * (1.0f - pf)) / (pf * (1.0f - pl)));
  if (b > 8.5f) {
    float coeff = 2.0f * kInvSqrt2Pi * (b - 1.0f / b) * m + 4.0f * kInvSqrt2Pi / b;
    return f64_from_f32(z2 - log(max(coeff, 1e-12f)));
  }
  float tail2 = rf_erfc_pos(b * 0.7071067812f);
  float phi = kInvSqrt2Pi * exp(-z2);
  float p_adj = 2.0f * phi * (b - (b > 1.0f ? 1.0f / b : 0.0f)) * m + 2.0f * tail2;
  p_adj = clamp(p_adj, 1e-35f, 1.0f);
  return f64_from_f32(-log(p_adj));
}

inline uint4 rf_philox4x32_10(uint c0, uint c1, uint c2, uint c3, uint k0, uint k1) {
  const uint kM0 = 0xD2511F53u;
  const uint kM1 = 0xCD9E8D57u;
  const uint kW0 = 0x9E3779B9u;
  const uint kW1 = 0xBB67AE85u;
  for (int r = 0; r < 10; ++r) {
    ulong p0 = (ulong)kM0 * (ulong)c0;
    ulong p1 = (ulong)kM1 * (ulong)c2;
    uint hi0 = (uint)(p0 >> 32);
    uint lo0 = (uint)p0;
    uint hi1 = (uint)(p1 >> 32);
    uint lo1 = (uint)p1;
    uint nc0 = hi1 ^ c1 ^ k0;
    uint nc1 = lo1;
    uint nc2 = hi0 ^ c3 ^ k1;
    uint nc3 = lo0;
    c0 = nc0;
    c1 = nc1;
    c2 = nc2;
    c3 = nc3;
    k0 += kW0;
    k1 += kW1;
  }
  return uint4(c0, c1, c2, c3);
}

inline uint rf_cut_bits(int sklearn_rules, ulong key, int tree_id, int feat_id, int k, uint seed) {
  uint low = (uint)key;
  if (sklearn_rules != 0) {
    return rf_philox4x32_10((uint)feat_id, low, (uint)(key >> 32), (uint)k, seed, 0x9E3779B9u).x;
  }
  return rf_philox4x32_10((uint)feat_id, low, (uint)(tree_id * 131 + k), 0xE77A7EE5u, seed, 0x9E3779B9u).x;
}

inline uint rf_feistel_hash(uint val, uint seed, uint tag, uint round) {
  uint h = val ^ (seed * 0x9E3779B9u) ^ (tag * 0x85EBCA6Bu) ^ (round * 0xC2B2AE35u);
  h ^= h >> 16;
  h *= 0x7FEB352Du;
  h ^= h >> 15;
  h *= 0x846CA68Bu;
  h ^= h >> 16;
  return h;
}

inline int rf_feistel_permute(int idx, int n, int total_bits, uint seed, uint tag) {
  if (n <= 1) return 0;
  const int half_l = total_bits / 2;
  const int half_r = total_bits - half_l;
  const uint mask_l = (1u << (uint)half_l) - 1u;
  const uint mask_r = (1u << (uint)half_r) - 1u;
  uint x = (uint)idx;
  do {
    uint l = (x >> (uint)half_r) & mask_l;
    uint r = x & mask_r;
    for (uint rd = 0u; rd < 4u; ++rd) {
      if (half_l == half_r) {
        uint f = rf_feistel_hash(r, seed, tag, rd);
        uint nl = r & mask_l;
        uint nr = (l ^ f) & mask_r;
        l = nl;
        r = nr;
      } else {
        if ((rd & 1u) == 0u) {
          l = (l ^ rf_feistel_hash(r, seed, tag, rd)) & mask_l;
        } else {
          r = (r ^ rf_feistel_hash(l, seed, tag, rd)) & mask_r;
        }
      }
    }
    x = (l << (uint)half_r) | r;
  } while (x >= (uint)n);
  return (int)x;
}

inline bool rf_cat_test(thread const uint* words, uchar b) {
  return ((words[b >> 5] >> (b & 31u)) & 1u) != 0u;
}

inline void rf_cat_set(thread uint* words, uchar b) {
  words[b >> 5] |= (1u << (b & 31u));
}

inline CandSplitMetal rf_empty_cand() {
  CandSplitMetal c;
  c.score = kF64Neg1e300;
  c.imp_gain = kF64Zero;
  c.feat_id = -1;
  c.bin_thr = 0u;
  c.default_left = 1u;
  c.is_cat = 0u;
  c.varies = 0u;
  c.next_bin = (uchar)kRangerMissingBin;
  c.has_missing = 0u;
  c.pad0 = 0u;
  c.pad1 = 0u;
  for (int k = 0; k < 8; ++k) c.cat_mask[k] = 0u;
  c.pad2 = 0u;
  return c;
}

inline bool rf_sizes_ok(int sklearn_rules, int min_bucket, int node_rows, ulong min_weight,
                        ulong lw, ulong rw, int l_rows) {
  if (sklearn_rules == 0) {
    return f64_ge(lw, kF64One) && f64_ge(rw, kF64One);
  }
  return f64_gt(lw, kF64Zero) && f64_gt(rw, kF64Zero) &&
         f64_ge(lw, min_weight) && f64_ge(rw, min_weight) &&
         (min_bucket <= 1 || (l_rows >= min_bucket && node_rows - l_rows >= min_bucket));
}

// Helper: deterministic tie-breaking comparison between two candidate (score, pos, def_left) tuples.
// Matches sequential scan order: strictly larger score wins; on equal score, smaller (pos*2 + md) wins.
inline bool rf_cand_better(ulong s_a, uint key_a, ulong s_b, uint key_b) {
  if (f64_gt(s_a, s_b)) return true;
  if (s_a == s_b && key_a < key_b) return true;
  return false;
}

kernel void ranger_compute_node_stats(
    device const ActiveNodeMetal* active [[buffer(0)]],
    device const int* d_row_idx [[buffer(1)]],
    device const ushort* d_inbag [[buffer(2)]],
    device const float* d_y [[buffer(3)]],
    device const ulong* d_y_log [[buffer(4)]],
    device const ulong* d_y_log1m [[buffer(5)]],
    device const ulong* d_class_w [[buffer(6)]],
    device NodeStatMetal* d_stats [[buffer(7)]],
    device ulong* d_node_cls [[buffer(8)]],
    constant RangerStatsParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]])
{
  const int s = (int)tgid;
  if (s >= p.n_active) return;
  const ActiveNodeMetal node = active[s];
  const int st = node.start;
  const int en = node.end;
  const int rows = en - st;
  const ulong b_off = (ulong)node.b * (ulong)p.n_rows;
  device const int* rows_b = d_row_idx + b_off;
  device const ushort* inbag_b = d_inbag + b_off;

  threadgroup ulong s_b0[256];
  threadgroup ulong s_b1[256];
  threadgroup ulong s_b2[256];
  threadgroup ulong s_b3[256];
  threadgroup ulong s_b4[256];
  threadgroup int s_cnt[256];
  threadgroup float s_lo[256];
  threadgroup float s_hi[256];
  threadgroup atomic_uint tg_cls_cnt[64];

  if (p.is_reg != 0) {
    float lo = FLT_MAX;
    float hi = -FLT_MAX;
    int tcnt = 0;
    if (p.use_f64_stats == 0 && p.split_rule != kRangerSplitBeta) {
      // Fast hardware double-double path (~48-bit precision, 30x faster than soft-FP64 per row).
      float2 tsy_dd = float2(0.0f, 0.0f);
      float2 tsy2_dd = float2(0.0f, 0.0f);
      for (int i = st + (int)tid; i < en; i += (int)tgs) {
        const int r = rows_b[i];
        const int mult = (int)inbag_b[r];
        tcnt += mult;
        const float yf = d_y[r];
        lo = min(lo, yf);
        hi = max(hi, yf);
        const float2 wy = dd_mul(float2((float)mult, 0.0f), float2(yf, 0.0f));
        tsy_dd = dd_add(tsy_dd, wy);
        tsy2_dd = dd_add(tsy2_dd, dd_mul(wy, float2(yf, 0.0f)));
      }
      s_b0[tid] = (ulong)(uint)tcnt;
      s_b1[tid] = f64_from_dd(tsy_dd);
      s_b2[tid] = f64_from_dd(tsy2_dd);
      s_b3[tid] = kF64Zero;
      s_b4[tid] = kF64Zero;
      s_cnt[tid] = tcnt;
      s_lo[tid] = lo;
      s_hi[tid] = hi;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint stride = tgs >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) {
          s_lo[tid] = min(s_lo[tid], s_lo[tid + stride]);
          s_hi[tid] = max(s_hi[tid], s_hi[tid + stride]);
          s_b0[tid] += s_b0[tid + stride];
          s_b1[tid] = f64_add(s_b1[tid], s_b1[tid + stride]);
          s_b2[tid] = f64_add(s_b2[tid], s_b2[tid + stride]);
          s_cnt[tid] += s_cnt[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (tid == 0u) {
        s_b0[0] = f64_from_u64(s_b0[0]);
      }
    } else {
      ulong tw = kF64Zero;
      ulong tsy = kF64Zero;
      ulong tsy2 = kF64Zero;
      ulong tslogy = kF64Zero;
      ulong tslog1my = kF64Zero;
      for (int i = st + (int)tid; i < en; i += (int)tgs) {
        const int r = rows_b[i];
        const int mult = (int)inbag_b[r];
        tcnt += mult;
        const float yf = d_y[r];
        lo = min(lo, yf);
        hi = max(hi, yf);
        const ulong w = f64_from_u64((ulong)(uint)mult);
        const ulong yv = f64_from_f32(yf);
        const ulong wy = f64_mul(w, yv);
        tw = f64_add(tw, w);
        tsy = f64_add(tsy, wy);
        tsy2 = f64_add(tsy2, f64_mul(wy, yv));
        if (p.split_rule == kRangerSplitBeta) {
          tslogy = f64_add(tslogy, f64_mul(w, d_y_log[r]));
          tslog1my = f64_add(tslog1my, f64_mul(w, d_y_log1m[r]));
        }
      }
      s_b0[tid] = tw;
      s_b1[tid] = tsy;
      s_b2[tid] = tsy2;
      s_b3[tid] = tslogy;
      s_b4[tid] = tslog1my;
      s_cnt[tid] = tcnt;
      s_lo[tid] = lo;
      s_hi[tid] = hi;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint stride = tgs >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) {
          s_lo[tid] = min(s_lo[tid], s_lo[tid + stride]);
          s_hi[tid] = max(s_hi[tid], s_hi[tid + stride]);
          s_b0[tid] = f64_add(s_b0[tid], s_b0[tid + stride]);
          s_b1[tid] = f64_add(s_b1[tid], s_b1[tid + stride]);
          s_b2[tid] = f64_add(s_b2[tid], s_b2[tid + stride]);
          s_b3[tid] = f64_add(s_b3[tid], s_b3[tid + stride]);
          s_b4[tid] = f64_add(s_b4[tid], s_b4[tid + stride]);
          s_cnt[tid] += s_cnt[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    if (tid == 0u) {
      NodeStatMetal out;
      const ulong pw = s_b0[0];
      const ulong psy = s_b1[0];
      const ulong psy2 = s_b2[0];
      const ulong pslogy = s_b3[0];
      const ulong pslog1my = s_b4[0];
      const int total_cnt = s_cnt[0];
      const ulong mean_y = f64_gt(pw, kF64Zero) ? f64_div(psy, pw) : kF64Zero;
      const ulong var = f64_gt(pw, kF64Zero)
                            ? f64_sub(f64_div(psy2, pw), f64_mul(mean_y, mean_y))
                            : kF64Zero;
      const bool pure = (p.sklearn_rules != 0) ? (s_lo[0] >= s_hi[0]) : f64_le(var, kF64_1e_12);
      const ulong pvar_s = f64_gt(pw, kF64Zero) ? f64_div(f64_mul(psy, psy), pw) : kF64Zero;
      const ulong sse = f64_sub(psy2, pvar_s);
      out.total_inbag_cnt = total_cnt;
      out.parent_w = pw;
      out.parent_sy = psy;
      out.parent_sy2 = psy2;
      out.parent_slogy = pslogy;
      out.parent_slog1my = pslog1my;
      out.mean_y = mean_y;
      out.parent_var_s = pvar_s;
      out.parent_beta_ll = (p.split_rule == kRangerSplitBeta)
                               ? rf_beta_ll_f64(pw, psy, psy2, pslogy, pslog1my)
                               : kF64Zero;
      out.parent_pois = (p.split_rule == kRangerSplitPoisson) ? rf_poisson_term_f64(pw, psy) : kF64Zero;
      out.parent_gini_s = kF64Zero;
      out.parent_sigma2 = f64_gt(pw, kF64One)
                              ? f64_max(kF64_1e_12, f64_div(sse, f64_sub(pw, kF64One)))
                              : kF64Zero;
      const bool large_enough =
          (rows >= 2) &&
          ((p.sklearn_rules != 0)
               ? (rows >= p.min_node_size && (rows / 2) >= p.min_bucket)
               : (total_cnt >= max(2, p.min_node_size)));
      out.can_split = (!pure && p.depth < p.max_depth && large_enough) ? 1 : 0;
      d_stats[s] = out;
    }
  } else {
    device ulong* cls_dst = d_node_cls + (ulong)s * (ulong)p.num_classes;
    if (p.num_classes <= 64) {
      if ((int)tid < p.num_classes) {
        atomic_store_explicit(&tg_cls_cnt[tid], 0u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      int tcnt = 0;
      for (int i = st + (int)tid; i < en; i += (int)tgs) {
        const int r = rows_b[i];
        const uint mult = (uint)inbag_b[r];
        tcnt += (int)mult;
        const int c = (int)d_y[r];
        if (c >= 0 && c < p.num_classes) {
          atomic_fetch_add_explicit(&tg_cls_cnt[c], mult, memory_order_relaxed);
        }
      }
      s_cnt[tid] = tcnt;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint stride = tgs >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) {
          s_cnt[tid] += s_cnt[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (tid == 0u) {
        NodeStatMetal out;
        ulong pw = kF64Zero;
        int non_zero = 0;
        ulong sq = kF64Zero;
        for (int c = 0; c < p.num_classes; ++c) {
          const uint raw_c = atomic_load_explicit(&tg_cls_cnt[c], memory_order_relaxed);
          const ulong cv = f64_mul(f64_from_u64((ulong)raw_c), d_class_w[c]);
          cls_dst[c] = cv;
          pw = f64_add(pw, cv);
          if (f64_gt(cv, kF64Zero)) ++non_zero;
          sq = f64_add(sq, f64_mul(cv, cv));
        }
        const int total_cnt = s_cnt[0];
        const bool pure = (non_zero <= 1);
        out.total_inbag_cnt = total_cnt;
        out.parent_w = pw;
        out.parent_sy = kF64Zero;
        out.parent_sy2 = kF64Zero;
        out.parent_slogy = kF64Zero;
        out.parent_slog1my = kF64Zero;
        out.mean_y = kF64Zero;
        out.parent_var_s = kF64Zero;
        out.parent_beta_ll = kF64Zero;
        out.parent_pois = kF64Zero;
        out.parent_gini_s = f64_gt(pw, kF64Zero) ? f64_div(sq, pw) : kF64Zero;
        out.parent_sigma2 = kF64Zero;
        const bool large_enough =
            (rows >= 2) &&
            ((p.sklearn_rules != 0)
                 ? (rows >= p.min_node_size && (rows / 2) >= p.min_bucket)
                 : (total_cnt >= max(2, p.min_node_size)));
        out.can_split = (!pure && p.depth < p.max_depth && large_enough) ? 1 : 0;
        d_stats[s] = out;
      }
    } else {
      int tcnt = 0;
      for (int i = st + (int)tid; i < en; i += (int)tgs) {
        const int r = rows_b[i];
        tcnt += (int)inbag_b[r];
      }
      s_cnt[tid] = tcnt;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint stride = tgs >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) {
          s_cnt[tid] += s_cnt[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      for (int c = 0; c < p.num_classes; ++c) {
        uint tc_u = 0u;
        for (int i = st + (int)tid; i < en; i += (int)tgs) {
          const int r = rows_b[i];
          if ((int)d_y[r] == c) {
            tc_u += (uint)inbag_b[r];
          }
        }
        s_b1[tid] = (ulong)tc_u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = tgs >> 1; stride > 0u; stride >>= 1) {
          if (tid < stride) {
            s_b1[tid] += s_b1[tid + stride];
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
          cls_dst[c] = f64_mul(f64_from_u64(s_b1[0]), d_class_w[c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (tid == 0u) {
        NodeStatMetal out;
        ulong pw = kF64Zero;
        const int total_cnt = s_cnt[0];
        int non_zero = 0;
        ulong sq = kF64Zero;
        for (int c = 0; c < p.num_classes; ++c) {
          const ulong cv = cls_dst[c];
          pw = f64_add(pw, cv);
          if (f64_gt(cv, kF64Zero)) ++non_zero;
          sq = f64_add(sq, f64_mul(cv, cv));
        }
        const bool pure = (non_zero <= 1);
        out.total_inbag_cnt = total_cnt;
        out.parent_w = pw;
        out.parent_sy = kF64Zero;
        out.parent_sy2 = kF64Zero;
        out.parent_slogy = kF64Zero;
        out.parent_slog1my = kF64Zero;
        out.mean_y = kF64Zero;
        out.parent_var_s = kF64Zero;
        out.parent_beta_ll = kF64Zero;
        out.parent_pois = kF64Zero;
        out.parent_gini_s = f64_gt(pw, kF64Zero) ? f64_div(sq, pw) : kF64Zero;
        out.parent_sigma2 = kF64Zero;
        const bool large_enough =
            (rows >= 2) &&
            ((p.sklearn_rules != 0)
                 ? (rows >= p.min_node_size && (rows / 2) >= p.min_bucket)
                 : (total_cnt >= max(2, p.min_node_size)));
        out.can_split = (!pure && p.depth < p.max_depth && large_enough) ? 1 : 0;
        d_stats[s] = out;
      }
    }
  }
}

inline ulong rf_eval_reg_var_f64(ulong lw, ulong rw, ulong lsy, ulong rsy, ulong parent_var_s) {
  return f64_sub(f64_add(f64_div(f64_mul(lsy, lsy), lw), f64_div(f64_mul(rsy, rsy), rw)), parent_var_s);
}

// Parallel regression histogram + split kernel (variance, extratrees, maxstat, poisson): ~11.6 KB TG mem.
kernel void ranger_hist_split_reg(
    device const ActiveNodeMetal* spl_nodes [[buffer(0)]],
    device const int* spl_orig_idx [[buffer(1)]],
    device const NodeStatMetal* d_stats [[buffer(2)]],
    device const int* d_cands [[buffer(3)]],
    device const uchar* d_bins [[buffer(4)]],
    device const int* d_num_bins [[buffer(5)]],
    device const uchar* d_is_cat [[buffer(6)]],
    device const int* d_row_idx [[buffer(7)]],
    device const ushort* d_inbag [[buffer(8)]],
    device const float* d_y [[buffer(9)]],
    device const ulong* d_y_log [[buffer(10)]],
    device const ulong* d_y_log1m [[buffer(11)]],
    device const ulong* d_min_weight [[buffer(12)]],
    device CandSplitMetal* d_cand_out [[buffer(13)]],
    constant RangerHistParams& p [[buffer(14)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgs_v [[threads_per_threadgroup]])
{
  const uint tgs = tgs_v.x;
  (void)d_y_log;
  (void)d_y_log1m;
  const int ck = (int)tgid.x;
  const int s_idx = (int)tgid.y;
  if (s_idx >= p.n_spl || ck >= p.max_cands) return;

  const int out_idx = s_idx * p.max_cands + ck;
  const int feat_id = d_cands[out_idx];
  if (feat_id < 0) {
    if (tid == 0u) d_cand_out[out_idx] = rf_empty_cand();
    return;
  }

  const bool is_shadow = (feat_id >= p.n_features);
  const int real_f = is_shadow ? (feat_id - p.n_features) : feat_id;
  const int nbins = d_num_bins[real_f];
  if (nbins <= 1 && p.sklearn_rules == 0) {
    if (tid == 0u) d_cand_out[out_idx] = rf_empty_cand();
    return;
  }

  const ActiveNodeMetal node = spl_nodes[s_idx];
  const int node_rows = node.end - node.start;
  const int orig_s = spl_orig_idx[s_idx];
  const NodeStatMetal pstat = d_stats[orig_s];
  const ulong min_weight = d_min_weight[node.b];
  const ulong b_off = (ulong)node.b * (ulong)p.n_rows;
  device const int* rows_b = d_row_idx + b_off;
  device const ushort* inbag_b = d_inbag + b_off;
  device const uchar* col_bins = d_bins + (ulong)real_f * (ulong)p.n_rows;
  const uint air_perm_seed = p.seed ^ ((uint)(node.tree_id + 1) * 0x9E3779B9u);
  const bool is_cat_order = (d_is_cat[real_f] != 0u && p.respect_unordered_factors == kRangerFactorOrder);

  threadgroup atomic_uint tg_w[256];
  threadgroup atomic_uint tg_rows[256];
  threadgroup atomic_uint tg_sy_lo[256];
  threadgroup atomic_uint tg_sy_hi[256];
  threadgroup uint s_pref_w_u[256];
  threadgroup long s_pref_qsy[256];
  threadgroup int s_pref_rows[256];
  threadgroup uchar s_order_bins[256];
  threadgroup uchar s_et_mask[256];
  threadgroup ulong s_red_score[256];
  threadgroup uint s_red_key[256];
  threadgroup int s_n_act;
  threadgroup ulong s_pw_u;
  threadgroup long s_tot_qsy;
  threadgroup ulong s_pw_eff;
  threadgroup ulong s_psy_eff;
  threadgroup ulong s_parent_var_s;
  threadgroup ulong s_parent_pois;

  for (int b = (int)tid; b < nbins; b += (int)tgs) {
    atomic_store_explicit(&tg_w[b], 0u, memory_order_relaxed);
    if (p.min_bucket > 1) atomic_store_explicit(&tg_rows[b], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sy_lo[b], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sy_hi[b], 0u, memory_order_relaxed);
  }
  if (tid == 0u) {
    atomic_store_explicit(&tg_w[kRangerMissingBin], 0u, memory_order_relaxed);
    if (p.min_bucket > 1) atomic_store_explicit(&tg_rows[kRangerMissingBin], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sy_lo[kRangerMissingBin], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sy_hi[kRangerMissingBin], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const bool fast_qsy = (p.use_f64_stats == 0 && p.shift_y >= -100 && p.shift_y <= 100);
  for (int i = node.start + (int)tid; i < node.end; i += (int)tgs) {
    const int r = rows_b[i];
    const int src_r = is_shadow ? rf_feistel_permute(r, p.n_rows, p.feistel_bits, air_perm_seed, (uint)real_f) : r;
    const uint bin = (uint)col_bins[src_r];
    const uint mult = (uint)inbag_b[r];
    atomic_fetch_add_explicit(&tg_w[bin], mult, memory_order_relaxed);
    if (p.min_bucket > 1) {
      atomic_fetch_add_explicit(&tg_rows[bin], 1u, memory_order_relaxed);
    }
    const long qsy = (fast_qsy && mult == 1u)
                         ? (long)rint(d_y[r] * p.scale_y_f32)
                         : rf_mul_f32_pow2_to_i64_rne(mult, d_y[r], p.shift_y);
    tg_atomic_add_i64(&tg_sy_lo[bin], &tg_sy_hi[bin], qsy);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    int n_act = 0;
    for (int b = 0; b < nbins; ++b) {
      const uint wu = atomic_load_explicit(&tg_w[b], memory_order_relaxed);
      if (wu > 0u) {
        s_order_bins[n_act] = (uchar)b;
        if (is_cat_order) {
          const ulong sy_b = tg_load_i64_f64(&tg_sy_lo[b], &tg_sy_hi[b], p.inv_scale_y);
          s_red_score[n_act] = f64_div(sy_b, f64_from_u64((ulong)wu));
        }
        ++n_act;
      }
    }
    if (is_cat_order && n_act > 1) {
      for (int i = 1; i < n_act; ++i) {
        ulong ki = s_red_score[i];
        uchar bi = s_order_bins[i];
        int j = i - 1;
        while (j >= 0 && (f64_gt(s_red_score[j], ki) || (s_red_score[j] == ki && s_order_bins[j] > bi))) {
          s_red_score[j + 1] = s_red_score[j];
          s_order_bins[j + 1] = s_order_bins[j];
          --j;
        }
        s_red_score[j + 1] = ki;
        s_order_bins[j + 1] = bi;
      }
    }
    s_n_act = n_act;
    const uint miss_wu_0 = atomic_load_explicit(&tg_w[kRangerMissingBin], memory_order_relaxed);
    const bool sm_0 =
        (p.sklearn_rules != 0) && (n_act >= 1) && (miss_wu_0 > 0u) && (p.split_rule != kRangerSplitMaxstat);
    if (n_act > 1 || sm_0) {
      if (p.split_rule == kRangerSplitExtraTrees) {
        for (int i = 0; i < n_act; ++i) s_et_mask[i] = 0u;
        if (n_act == 1) s_et_mask[0] = 1u;
        const int n_rs = (n_act == 1) ? 0 : ((p.num_random_splits > 1) ? p.num_random_splits : 1);
        for (int k = 0; k < n_rs; ++k) {
          const uint u = rf_cut_bits(p.sklearn_rules, node.key, node.tree_id, feat_id, k, p.seed);
          s_et_mask[(int)(u % (uint)(n_act - 1))] = 1u;
        }
      }
      uint acc_w_u = 0u;
      long acc_qsy = 0L;
      int acc_r = 0;
      for (int pos = 0; pos < n_act; ++pos) {
        const int b = (int)s_order_bins[pos];
        acc_w_u += atomic_load_explicit(&tg_w[b], memory_order_relaxed);
        uint l = atomic_load_explicit(&tg_sy_lo[b], memory_order_relaxed);
        uint h = atomic_load_explicit(&tg_sy_hi[b], memory_order_relaxed);
        acc_qsy += as_type<long>((ulong)l | ((ulong)h << 32));
        s_pref_w_u[pos] = acc_w_u;
        s_pref_qsy[pos] = acc_qsy;
        if (p.min_bucket > 1) {
          acc_r += (int)atomic_load_explicit(&tg_rows[b], memory_order_relaxed);
          s_pref_rows[pos] = acc_r;
        }
      }
      const ulong pw_u = (ulong)acc_w_u + (ulong)miss_wu_0;
      uint ml = atomic_load_explicit(&tg_sy_lo[kRangerMissingBin], memory_order_relaxed);
      uint mh = atomic_load_explicit(&tg_sy_hi[kRangerMissingBin], memory_order_relaxed);
      const long tot_qsy = acc_qsy + as_type<long>((ulong)ml | ((ulong)mh << 32));
      const ulong pw_eff = f64_from_u64(pw_u);
      const ulong psy_eff = f64_mul(f64_from_i64(tot_qsy), p.inv_scale_y);
      s_pw_u = pw_u;
      s_tot_qsy = tot_qsy;
      s_pw_eff = pw_eff;
      s_psy_eff = psy_eff;
      s_parent_var_s = f64_gt(pw_eff, kF64Zero) ? f64_div(f64_mul(psy_eff, psy_eff), pw_eff) : kF64Zero;
      s_parent_pois = (p.split_rule == kRangerSplitPoisson) ? rf_poisson_term_f64(pw_eff, psy_eff) : kF64Zero;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int n_act = s_n_act;
  const uint miss_wu = atomic_load_explicit(&tg_w[kRangerMissingBin], memory_order_relaxed);
  const bool split_missing =
      (p.sklearn_rules != 0) && (n_act >= 1) && (miss_wu > 0u) && (p.split_rule != kRangerSplitMaxstat);
  if (n_act <= 1 && !split_missing) {
    if (tid == 0u) d_cand_out[out_idx] = rf_empty_cand();
    return;
  }

  const uint ml_u = atomic_load_explicit(&tg_sy_lo[kRangerMissingBin], memory_order_relaxed);
  const uint mh_u = atomic_load_explicit(&tg_sy_hi[kRangerMissingBin], memory_order_relaxed);
  const long miss_qsy = as_type<long>((ulong)ml_u | ((ulong)mh_u << 32));
  const ulong miss_w = f64_from_u64((ulong)miss_wu);
  const ulong miss_sy = f64_mul(f64_from_i64(miss_qsy), p.inv_scale_y);
  const int miss_rows = (p.min_bucket > 1) ? (int)atomic_load_explicit(&tg_rows[kRangerMissingBin], memory_order_relaxed) : 0;

  const int n_miss_dirs = (miss_wu > 0u) ? 2 : 1;
  const int pos_end = n_act - 1 + (split_missing ? 1 : 0);
  const ulong pw_u = s_pw_u;
  const long tot_qsy = s_tot_qsy;
  const ulong pw_eff = s_pw_eff;
  const ulong psy_eff = s_psy_eff;

  // Maxstat needs global (p_first, p_last) across all valid splits -> tiny serial scan on thread 0.
  if (p.split_rule == kRangerSplitMaxstat) {
    if (tid != 0u) return;
    CandSplitMetal best = rf_empty_cand();
    best.varies = 1u;
    best.has_missing = (miss_wu > 0u) ? 1u : 0u;
    const ulong parent_mean = f64_gt(pw_eff, kF64Zero) ? f64_div(psy_eff, pw_eff) : kF64Zero;
    const float alpha_f = f64_to_f32(p.alpha);
    const ulong maxstat_thresh = (alpha_f < 1.0f) ? f64_from_f32(-log(max(alpha_f, 1e-12f))) : kF64Zero;
    const ulong one_minus_minprop = f64_sub(kF64One, p.minprop);
    float feat_max_t = -1.0f;
    float feat_p_first = 1.0f;
    float feat_p_last = 0.0f;
    int feat_best_pos = -1;
    uchar feat_best_def_left = 1u;
    ulong feat_best_imp = kF64Zero;
    for (int pos = 0; pos < pos_end; ++pos) {
      for (int md = 0; md < n_miss_dirs; ++md) {
        const bool m_left = (md == 1);
        const ulong lw_u = (ulong)s_pref_w_u[pos] + (m_left ? (ulong)miss_wu : 0UL);
        const ulong lw = f64_from_u64(lw_u);
        const ulong rw = f64_from_u64(pw_u - lw_u);
        const int l_rows = (p.min_bucket > 1) ? (s_pref_rows[pos] + (m_left ? miss_rows : 0)) : 0;
        if (!rf_sizes_ok(p.sklearn_rules, p.min_bucket, node_rows, min_weight, lw, rw, l_rows)) continue;
        const ulong prop_f64 = f64_div(lw, pw_eff);
        if (f64_lt(prop_f64, p.minprop) || f64_gt(prop_f64, one_minus_minprop)) continue;
        const float prop = f64_to_f32(prop_f64);
        const long l_qsy = s_pref_qsy[pos] + (m_left ? miss_qsy : 0L);
        const ulong lsy = f64_mul(f64_from_i64(l_qsy), p.inv_scale_y);
        const ulong rsy = f64_sub(psy_eff, lsy);
        const ulong centered = f64_sub(lsy, f64_mul(lw, parent_mean));
        const ulong denom = f64_sqrt(f64_mul(pstat.parent_sigma2, f64_div(f64_mul(lw, rw), pw_eff)));
        if (!f64_gt(denom, kF64_1e_12)) continue;
        const float t_stat = f64_to_f32(f64_div(f64_abs(centered), denom));
        if (prop < feat_p_first) feat_p_first = prop;
        if (prop > feat_p_last) feat_p_last = prop;
        if (t_stat > feat_max_t) {
          feat_max_t = t_stat;
          feat_best_pos = pos;
          feat_best_def_left = m_left ? 1u : 0u;
          feat_best_imp = rf_eval_reg_var_f64(lw, rw, lsy, rsy, s_parent_var_s);
        }
      }
    }
    if (feat_best_pos >= 0 && feat_max_t > 0.0f) {
      const ulong neg_log_p = rf_maxstat_neg_log_p_f64(feat_max_t, feat_p_first, feat_p_last);
      if (f64_ge(neg_log_p, maxstat_thresh)) {
        best.score = neg_log_p;
        best.imp_gain = f64_max(feat_best_imp, kF64Zero);
        best.feat_id = feat_id;
        best.default_left = feat_best_def_left;
        best.is_cat = is_cat_order ? 1u : 0u;
        best.bin_thr = s_order_bins[feat_best_pos];
        best.next_bin = (feat_best_pos + 1 < n_act) ? s_order_bins[feat_best_pos + 1] : (uchar)kRangerMissingBin;
        if (is_cat_order) {
          for (int k = 0; k < 8; ++k) best.cat_mask[k] = 0u;
          for (int k = 0; k <= feat_best_pos; ++k) rf_cat_set(best.cat_mask, s_order_bins[k]);
        }
      }
    }
    d_cand_out[out_idx] = best;
    return;
  }

  const ulong parent_var_s = s_parent_var_s;
  const ulong parent_pois = s_parent_pois;
  const bool fast_dd = (p.use_f64_stats == 0 && p.split_rule != kRangerSplitPoisson);

  if (fast_dd) {
    // Hardware float2 (double-double) parallel split scoring (~70x faster than soft-f64_div),
    // with exact 0-ULP FP64 tiebreaking on near-ties and exact FP64 score for the winning split.
    const float2 inv_scale_dd = dd_from_f64(p.inv_scale_y);
    const float2 parent_var_dd = dd_from_f64(parent_var_s);
    const bool has_min_score = f64_gt(p.min_score, kF64Neg1e30);
    const float2 min_score_dd = has_min_score ? dd_from_f64(p.min_score) : float2(-FLT_MAX, 0.0f);
    const float min_weight_f = f64_to_f32(min_weight);
    const float ref_scale = max(abs(parent_var_dd.x), 1e-12f);

    float2 my_score_dd = float2(-FLT_MAX, 0.0f);
    uint my_key = 0xFFFFFFFFu;

    for (int pos = (int)tid; pos < pos_end; pos += (int)tgs) {
      if (p.split_rule == kRangerSplitExtraTrees && s_et_mask[pos] == 0u) continue;
      const int md_lim = (pos == n_act - 1) ? 1 : n_miss_dirs;
      const ulong base_w_u = (ulong)s_pref_w_u[pos];
      const long base_qsy = s_pref_qsy[pos];
      const int base_rows = (p.min_bucket > 1) ? s_pref_rows[pos] : 0;
      for (int md = 0; md < md_lim; ++md) {
        const bool m_left = (md == 1);
        const ulong lw_u = base_w_u + (m_left ? (ulong)miss_wu : 0UL);
        const ulong rw_u = (pos == n_act - 1) ? (ulong)miss_wu : (pw_u - lw_u);
        const int l_rows = base_rows + ((m_left && p.min_bucket > 1) ? miss_rows : 0);
        if (p.sklearn_rules == 0) {
          if (lw_u < 1UL || rw_u < 1UL) continue;
        } else {
          if (lw_u == 0UL || rw_u == 0UL) continue;
          if ((float)lw_u < min_weight_f - 1.0f || (float)rw_u < min_weight_f - 1.0f) continue;
          if (min_weight_f > 0.0f &&
              (!f64_ge(f64_from_u64(lw_u), min_weight) || !f64_ge(f64_from_u64(rw_u), min_weight))) {
            continue;
          }
          if (p.min_bucket > 1 && (l_rows < p.min_bucket || node_rows - l_rows < p.min_bucket)) continue;
        }

        const long l_qsy = base_qsy + (m_left ? miss_qsy : 0L);
        const long r_qsy = tot_qsy - l_qsy;
        const float2 lw_dd = dd_from_u64(lw_u);
        const float2 rw_dd = dd_from_u64(rw_u);
        const float2 lsy_dd = dd_mul(dd_from_i64(l_qsy), inv_scale_dd);
        const float2 rsy_dd = dd_mul(dd_from_i64(r_qsy), inv_scale_dd);
        const float2 cand_dd = dd_sub(
            dd_add(dd_div(dd_mul(lsy_dd, lsy_dd), lw_dd), dd_div(dd_mul(rsy_dd, rsy_dd), rw_dd)),
            parent_var_dd);
        const uint cand_key = ((uint)pos << 1) | (uint)md;

        // Threshold check against p.min_score (exact f64 fallback only near boundary).
        if (has_min_score && (!dd_gt(cand_dd, min_score_dd) || dd_near(cand_dd, min_score_dd, ref_scale))) {
          if (!dd_near(cand_dd, min_score_dd, ref_scale)) continue;
          const ulong lw_f = f64_from_u64(lw_u);
          const ulong rw_f = f64_from_u64(rw_u);
          const ulong lsy_f = f64_mul(f64_from_i64(l_qsy), p.inv_scale_y);
          const ulong rsy_f = f64_sub(psy_eff, lsy_f);
          if (!f64_gt(rf_eval_reg_var_f64(lw_f, rw_f, lsy_f, rsy_f, parent_var_s), p.min_score)) continue;
        }

        bool better = (my_key == 0xFFFFFFFFu);
        if (!better) {
          if (dd_near(cand_dd, my_score_dd, ref_scale)) {
            // Exact 0-ULP FP64 tiebreaker.
            const ulong lw_a = f64_from_u64(lw_u);
            const ulong rw_a = f64_from_u64(rw_u);
            const ulong lsy_a = f64_mul(f64_from_i64(l_qsy), p.inv_scale_y);
            const ulong sa = rf_eval_reg_var_f64(lw_a, rw_a, lsy_a, f64_sub(psy_eff, lsy_a), parent_var_s);
            const int bp = (int)(my_key >> 1);
            const bool bml = ((my_key & 1u) != 0u);
            const ulong lw_bu = (ulong)s_pref_w_u[bp] + (bml ? (ulong)miss_wu : 0UL);
            const ulong rw_bu = (bp == n_act - 1) ? (ulong)miss_wu : (pw_u - lw_bu);
            const long b_qsy = s_pref_qsy[bp] + (bml ? miss_qsy : 0L);
            const ulong lsy_b = f64_mul(f64_from_i64(b_qsy), p.inv_scale_y);
            const ulong sb = rf_eval_reg_var_f64(
                f64_from_u64(lw_bu), f64_from_u64(rw_bu), lsy_b, f64_sub(psy_eff, lsy_b), parent_var_s);
            better = rf_cand_better(sa, cand_key, sb, my_key);
          } else {
            better = dd_gt(cand_dd, my_score_dd);
          }
        }
        if (better) {
          my_score_dd = cand_dd;
          my_key = cand_key;
        }
      }
    }

    s_red_score[tid] = as_type<ulong>(my_score_dd);
    s_red_key[tid] = my_key;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tgs >> 1; stride > 0u; stride >>= 1) {
      if (tid < stride) {
        const uint ok = s_red_key[tid + stride];
        if (ok != 0xFFFFFFFFu) {
          const uint mk = s_red_key[tid];
          const float2 os = as_type<float2>(s_red_score[tid + stride]);
          const float2 ms = as_type<float2>(s_red_score[tid]);
          bool take = (mk == 0xFFFFFFFFu);
          if (!take) {
            if (dd_near(os, ms, ref_scale)) {
              const int op = (int)(ok >> 1);
              const bool oml = ((ok & 1u) != 0u);
              const ulong olwu = (ulong)s_pref_w_u[op] + (oml ? (ulong)miss_wu : 0UL);
              const ulong orwu = (op == n_act - 1) ? (ulong)miss_wu : (pw_u - olwu);
              const ulong olsy = f64_mul(f64_from_i64(s_pref_qsy[op] + (oml ? miss_qsy : 0L)), p.inv_scale_y);
              const ulong so = rf_eval_reg_var_f64(
                  f64_from_u64(olwu), f64_from_u64(orwu), olsy, f64_sub(psy_eff, olsy), parent_var_s);
              const int mp = (int)(mk >> 1);
              const bool mml = ((mk & 1u) != 0u);
              const ulong mlwu = (ulong)s_pref_w_u[mp] + (mml ? (ulong)miss_wu : 0UL);
              const ulong mrwu = (mp == n_act - 1) ? (ulong)miss_wu : (pw_u - mlwu);
              const ulong mlsy = f64_mul(f64_from_i64(s_pref_qsy[mp] + (mml ? miss_qsy : 0L)), p.inv_scale_y);
              const ulong sm = rf_eval_reg_var_f64(
                  f64_from_u64(mlwu), f64_from_u64(mrwu), mlsy, f64_sub(psy_eff, mlsy), parent_var_s);
              take = rf_cand_better(so, ok, sm, mk);
            } else {
              take = dd_gt(os, ms);
            }
          }
          if (take) {
            s_red_score[tid] = s_red_score[tid + stride];
            s_red_key[tid] = ok;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
      CandSplitMetal best = rf_empty_cand();
      best.varies = 1u;
      best.has_missing = (miss_wu > 0u) ? 1u : 0u;
      if (s_red_key[0] != 0xFFFFFFFFu) {
        const int win_pos = (int)(s_red_key[0] >> 1);
        const bool win_m_left = ((s_red_key[0] & 1u) != 0u);
        const ulong lw_u = (ulong)s_pref_w_u[win_pos] + (win_m_left ? (ulong)miss_wu : 0UL);
        const ulong rw_u = (win_pos == n_act - 1) ? (ulong)miss_wu : (pw_u - lw_u);
        const long l_qsy = s_pref_qsy[win_pos] + (win_m_left ? miss_qsy : 0L);
        const ulong lsy = f64_mul(f64_from_i64(l_qsy), p.inv_scale_y);
        const ulong exact_score = rf_eval_reg_var_f64(
            f64_from_u64(lw_u), f64_from_u64(rw_u), lsy, f64_sub(psy_eff, lsy), parent_var_s);
        best.score = exact_score;
        best.imp_gain = f64_max(exact_score, kF64Zero);
        best.feat_id = feat_id;
        best.default_left = win_m_left ? 1u : 0u;
        best.is_cat = is_cat_order ? 1u : 0u;
        best.bin_thr = s_order_bins[win_pos];
        best.next_bin = (win_pos + 1 < n_act) ? s_order_bins[win_pos + 1] : (uchar)kRangerMissingBin;
        if (is_cat_order) {
          for (int k = 0; k < 8; ++k) best.cat_mask[k] = 0u;
          for (int k = 0; k <= win_pos; ++k) rf_cat_set(best.cat_mask, s_order_bins[k]);
        }
      }
      d_cand_out[out_idx] = best;
    }
    return;
  }

  // Exact 0-ULP FP64 path (Poisson or extreme targets with |y| > 1e14).
  ulong my_score = kF64Neg1e300;
  uint my_key = 0xFFFFFFFFu;

  for (int pos = (int)tid; pos < pos_end; pos += (int)tgs) {
    if (p.split_rule == kRangerSplitExtraTrees && s_et_mask[pos] == 0u) continue;
    const int md_lim = (pos == n_act - 1) ? 1 : n_miss_dirs;
    const ulong base_w_u = (ulong)s_pref_w_u[pos];
    const long base_qsy = s_pref_qsy[pos];
    const int base_rows = (p.min_bucket > 1) ? s_pref_rows[pos] : 0;
    for (int md = 0; md < md_lim; ++md) {
      const bool m_left = (md == 1);
      const ulong lw_u = base_w_u + (m_left ? (ulong)miss_wu : 0UL);
      const ulong rw_u = (pos == n_act - 1) ? (ulong)miss_wu : (pw_u - lw_u);
      const ulong lw = f64_from_u64(lw_u);
      const ulong rw = f64_from_u64(rw_u);
      const int l_rows = base_rows + ((m_left && p.min_bucket > 1) ? miss_rows : 0);
      if (!rf_sizes_ok(p.sklearn_rules, p.min_bucket, node_rows, min_weight, lw, rw, l_rows)) continue;

      const long l_qsy = base_qsy + (m_left ? miss_qsy : 0L);
      const ulong lsy = f64_mul(f64_from_i64(l_qsy), p.inv_scale_y);
      const ulong rsy = f64_sub(psy_eff, lsy);
      ulong cand_score;
      if (p.split_rule == kRangerSplitPoisson) {
        cand_score = f64_sub(f64_add(rf_poisson_term_f64(lw, lsy), rf_poisson_term_f64(rw, rsy)), parent_pois);
      } else {
        cand_score = rf_eval_reg_var_f64(lw, rw, lsy, rsy, parent_var_s);
      }
      const uint cand_key = ((uint)pos << 1) | (uint)md;
      if (f64_gt(cand_score, p.min_score) && rf_cand_better(cand_score, cand_key, my_score, my_key)) {
        my_score = cand_score;
        my_key = cand_key;
      }
    }
  }

  s_red_score[tid] = my_score;
  s_red_key[tid] = my_key;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = tgs >> 1; stride > 0u; stride >>= 1) {
    if (tid < stride) {
      const ulong os = s_red_score[tid + stride];
      const uint ok = s_red_key[tid + stride];
      if (ok != 0xFFFFFFFFu &&
          (s_red_key[tid] == 0xFFFFFFFFu || rf_cand_better(os, ok, s_red_score[tid], s_red_key[tid]))) {
        s_red_score[tid] = os;
        s_red_key[tid] = ok;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    CandSplitMetal best = rf_empty_cand();
    best.varies = 1u;
    best.has_missing = (miss_wu > 0u) ? 1u : 0u;
    if (s_red_key[0] != 0xFFFFFFFFu) {
      const int win_pos = (int)(s_red_key[0] >> 1);
      const uchar win_dl = (uchar)(s_red_key[0] & 1u);
      best.score = s_red_score[0];
      best.imp_gain = f64_max(s_red_score[0], kF64Zero);
      best.feat_id = feat_id;
      best.default_left = win_dl;
      best.is_cat = is_cat_order ? 1u : 0u;
      best.bin_thr = s_order_bins[win_pos];
      best.next_bin = (win_pos + 1 < n_act) ? s_order_bins[win_pos + 1] : (uchar)kRangerMissingBin;
      if (is_cat_order) {
        for (int k = 0; k < 8; ++k) best.cat_mask[k] = 0u;
        for (int k = 0; k <= win_pos; ++k) rf_cat_set(best.cat_mask, s_order_bins[k]);
      }
    }
    d_cand_out[out_idx] = best;
  }
}

// Beta regression histogram kernel (compact 12.25 KB TG mem — passes MTL_SHADER_VALIDATION=1).
kernel void ranger_hist_split_reg_beta(
    device const ActiveNodeMetal* spl_nodes [[buffer(0)]],
    device const int* spl_orig_idx [[buffer(1)]],
    device const NodeStatMetal* d_stats [[buffer(2)]],
    device const int* d_cands [[buffer(3)]],
    device const uchar* d_bins [[buffer(4)]],
    device const int* d_num_bins [[buffer(5)]],
    device const uchar* d_is_cat [[buffer(6)]],
    device const int* d_row_idx [[buffer(7)]],
    device const ushort* d_inbag [[buffer(8)]],
    device const float* d_y [[buffer(9)]],
    device const ulong* d_y_log [[buffer(10)]],
    device const ulong* d_y_log1m [[buffer(11)]],
    device const ulong* d_min_weight [[buffer(12)]],
    device CandSplitMetal* d_cand_out [[buffer(13)]],
    constant RangerHistParams& p [[buffer(14)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgs_v [[threads_per_threadgroup]])
{
  const uint tgs = tgs_v.x;
  (void)spl_orig_idx;
  (void)d_stats;
  const int ck = (int)tgid.x;
  const int s_idx = (int)tgid.y;
  if (s_idx >= p.n_spl || ck >= p.max_cands) return;

  const int out_idx = s_idx * p.max_cands + ck;
  const int feat_id = d_cands[out_idx];
  if (feat_id < 0) {
    if (tid == 0u) d_cand_out[out_idx] = rf_empty_cand();
    return;
  }

  const bool is_shadow = (feat_id >= p.n_features);
  const int real_f = is_shadow ? (feat_id - p.n_features) : feat_id;
  const int nbins = d_num_bins[real_f];
  if (nbins <= 1 && p.sklearn_rules == 0) {
    if (tid == 0u) d_cand_out[out_idx] = rf_empty_cand();
    return;
  }

  const ActiveNodeMetal node = spl_nodes[s_idx];
  const int node_rows = node.end - node.start;
  const ulong min_weight = d_min_weight[node.b];
  const ulong b_off = (ulong)node.b * (ulong)p.n_rows;
  device const int* rows_b = d_row_idx + b_off;
  device const ushort* inbag_b = d_inbag + b_off;
  device const uchar* col_bins = d_bins + (ulong)real_f * (ulong)p.n_rows;
  const uint air_perm_seed = p.seed ^ ((uint)(node.tree_id + 1) * 0x9E3779B9u);
  const bool is_cat_order = (d_is_cat[real_f] != 0u && p.respect_unordered_factors == kRangerFactorOrder);

  threadgroup atomic_uint tg_w[256];
  threadgroup atomic_uint tg_rows[256];
  threadgroup atomic_uint tg_sy_lo[256];
  threadgroup atomic_uint tg_sy_hi[256];
  threadgroup atomic_uint tg_sy2_lo[256];
  threadgroup atomic_uint tg_sy2_hi[256];
  threadgroup atomic_uint tg_sl_lo[256];
  threadgroup atomic_uint tg_sl_hi[256];
  threadgroup atomic_uint tg_sl1_lo[256];
  threadgroup atomic_uint tg_sl1_hi[256];
  threadgroup uchar s_order_bins[256];
  threadgroup ulong s_order_keys[256];

  for (int b = (int)tid; b < nbins; b += (int)tgs) {
    atomic_store_explicit(&tg_w[b], 0u, memory_order_relaxed);
    if (p.min_bucket > 1) atomic_store_explicit(&tg_rows[b], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sy_lo[b], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sy_hi[b], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sy2_lo[b], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sy2_hi[b], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sl_lo[b], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sl_hi[b], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sl1_lo[b], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sl1_hi[b], 0u, memory_order_relaxed);
  }
  if (tid == 0u) {
    atomic_store_explicit(&tg_w[kRangerMissingBin], 0u, memory_order_relaxed);
    if (p.min_bucket > 1) atomic_store_explicit(&tg_rows[kRangerMissingBin], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sy_lo[kRangerMissingBin], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sy_hi[kRangerMissingBin], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sy2_lo[kRangerMissingBin], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sy2_hi[kRangerMissingBin], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sl_lo[kRangerMissingBin], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sl_hi[kRangerMissingBin], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sl1_lo[kRangerMissingBin], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sl1_hi[kRangerMissingBin], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int i = node.start + (int)tid; i < node.end; i += (int)tgs) {
    const int r = rows_b[i];
    const int src_r = is_shadow ? rf_feistel_permute(r, p.n_rows, p.feistel_bits, air_perm_seed, (uint)real_f) : r;
    const uint bin = (uint)col_bins[src_r];
    const uint mult = (uint)inbag_b[r];
    const ulong w_f64 = f64_from_u64((ulong)mult);
    const ulong y_f64 = f64_from_f32(d_y[r]);
    atomic_fetch_add_explicit(&tg_w[bin], mult, memory_order_relaxed);
    if (p.min_bucket > 1) atomic_fetch_add_explicit(&tg_rows[bin], 1u, memory_order_relaxed);
    tg_atomic_add_i64(&tg_sy_lo[bin], &tg_sy_hi[bin], rf_mul_f32_pow2_to_i64_rne(mult, d_y[r], p.shift_y));
    tg_atomic_add_i64(&tg_sy2_lo[bin], &tg_sy2_hi[bin],
                      rf_f64_pow2_to_i64_rne(f64_mul(w_f64, f64_mul(y_f64, y_f64)), p.shift_y2));
    tg_atomic_add_i64(&tg_sl_lo[bin], &tg_sl_hi[bin],
                      rf_f64_pow2_to_i64_rne(f64_mul(w_f64, d_y_log[r]), p.shift_logy));
    tg_atomic_add_i64(&tg_sl1_lo[bin], &tg_sl1_hi[bin],
                      rf_f64_pow2_to_i64_rne(f64_mul(w_f64, d_y_log1m[r]), p.shift_log1my));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid != 0u) return;

  CandSplitMetal best = rf_empty_cand();

  int n_act = 0;
  for (int b = 0; b < nbins; ++b) {
    const uint wu = atomic_load_explicit(&tg_w[b], memory_order_relaxed);
    if (wu > 0u) {
      s_order_bins[n_act] = (uchar)b;
      if (is_cat_order) {
        s_order_keys[n_act] = f64_div(tg_load_i64_f64(&tg_sy_lo[b], &tg_sy_hi[b], p.inv_scale_y),
                                      f64_from_u64((ulong)wu));
      }
      ++n_act;
    }
  }
  if (is_cat_order && n_act > 1) {
    for (int i = 1; i < n_act; ++i) {
      ulong ki = s_order_keys[i];
      uchar bi = s_order_bins[i];
      int j = i - 1;
      while (j >= 0 && (f64_gt(s_order_keys[j], ki) || (s_order_keys[j] == ki && s_order_bins[j] > bi))) {
        s_order_keys[j + 1] = s_order_keys[j];
        s_order_bins[j + 1] = s_order_bins[j];
        --j;
      }
      s_order_keys[j + 1] = ki;
      s_order_bins[j + 1] = bi;
    }
  }
  const uint miss_wu = atomic_load_explicit(&tg_w[kRangerMissingBin], memory_order_relaxed);
  const ulong miss_w = f64_from_u64((ulong)miss_wu);
  const ulong miss_sy = tg_load_i64_f64(&tg_sy_lo[kRangerMissingBin], &tg_sy_hi[kRangerMissingBin], p.inv_scale_y);
  const ulong miss_sy2 = tg_load_i64_f64(&tg_sy2_lo[kRangerMissingBin], &tg_sy2_hi[kRangerMissingBin], p.inv_scale_y2);
  const ulong miss_slogy = tg_load_i64_f64(&tg_sl_lo[kRangerMissingBin], &tg_sl_hi[kRangerMissingBin], p.inv_scale_logy);
  const ulong miss_slog1my = tg_load_i64_f64(&tg_sl1_lo[kRangerMissingBin], &tg_sl1_hi[kRangerMissingBin], p.inv_scale_log1my);
  const int miss_rows = (p.min_bucket > 1) ? (int)atomic_load_explicit(&tg_rows[kRangerMissingBin], memory_order_relaxed) : 0;
  const bool split_missing = (p.sklearn_rules != 0) && (n_act >= 1) && (miss_wu > 0u);
  if (n_act <= 1 && !split_missing) {
    d_cand_out[out_idx] = best;
    return;
  }
  best.varies = 1u;
  best.has_missing = (miss_wu > 0u) ? 1u : 0u;

  const int n_miss_dirs = (miss_wu > 0u) ? 2 : 1;
  ulong pw_eff = miss_w;
  ulong psy_eff = miss_sy;
  ulong psy2_eff = miss_sy2;
  ulong pslogy_eff = miss_slogy;
  ulong pslog1my_eff = miss_slog1my;
  for (int i = 0; i < n_act; ++i) {
    const int b = (int)s_order_bins[i];
    pw_eff = f64_add(pw_eff, f64_from_u64((ulong)atomic_load_explicit(&tg_w[b], memory_order_relaxed)));
    psy_eff = f64_add(psy_eff, tg_load_i64_f64(&tg_sy_lo[b], &tg_sy_hi[b], p.inv_scale_y));
    psy2_eff = f64_add(psy2_eff, tg_load_i64_f64(&tg_sy2_lo[b], &tg_sy2_hi[b], p.inv_scale_y2));
    pslogy_eff = f64_add(pslogy_eff, tg_load_i64_f64(&tg_sl_lo[b], &tg_sl_hi[b], p.inv_scale_logy));
    pslog1my_eff = f64_add(pslog1my_eff, tg_load_i64_f64(&tg_sl1_lo[b], &tg_sl1_hi[b], p.inv_scale_log1my));
  }
  const ulong parent_beta_ll = rf_beta_ll_f64(pw_eff, psy_eff, psy2_eff, pslogy_eff, pslog1my_eff);

  ulong acc_w = kF64Zero, acc_sy = kF64Zero, acc_sy2 = kF64Zero, acc_slogy = kF64Zero, acc_slog1my = kF64Zero;
  int acc_rows = 0;
  const int pos_end = n_act - 1 + (split_missing ? 1 : 0);
  for (int pos = 0; pos < pos_end; ++pos) {
    const int b = (int)s_order_bins[pos];
    acc_w = f64_add(acc_w, f64_from_u64((ulong)atomic_load_explicit(&tg_w[b], memory_order_relaxed)));
    acc_sy = f64_add(acc_sy, tg_load_i64_f64(&tg_sy_lo[b], &tg_sy_hi[b], p.inv_scale_y));
    acc_sy2 = f64_add(acc_sy2, tg_load_i64_f64(&tg_sy2_lo[b], &tg_sy2_hi[b], p.inv_scale_y2));
    acc_slogy = f64_add(acc_slogy, tg_load_i64_f64(&tg_sl_lo[b], &tg_sl_hi[b], p.inv_scale_logy));
    acc_slog1my = f64_add(acc_slog1my, tg_load_i64_f64(&tg_sl1_lo[b], &tg_sl1_hi[b], p.inv_scale_log1my));
    if (p.min_bucket > 1) acc_rows += (int)atomic_load_explicit(&tg_rows[b], memory_order_relaxed);

    const int md_lim = (pos == n_act - 1) ? 1 : n_miss_dirs;
    for (int md = 0; md < md_lim; ++md) {
      const bool m_left = (md == 1);
      const ulong lw = m_left ? f64_add(acc_w, miss_w) : acc_w;
      const ulong rw = (pos == n_act - 1) ? miss_w : f64_sub(pw_eff, lw);
      const int l_rows = acc_rows + ((m_left && p.min_bucket > 1) ? miss_rows : 0);
      if (!rf_sizes_ok(p.sklearn_rules, p.min_bucket, node_rows, min_weight, lw, rw, l_rows)) continue;
      const ulong lsy = m_left ? f64_add(acc_sy, miss_sy) : acc_sy;
      const ulong rsy = f64_sub(psy_eff, lsy);
      const ulong lsy2 = m_left ? f64_add(acc_sy2, miss_sy2) : acc_sy2;
      const ulong lslogy = m_left ? f64_add(acc_slogy, miss_slogy) : acc_slogy;
      const ulong lslog1my = m_left ? f64_add(acc_slog1my, miss_slog1my) : acc_slog1my;
      const ulong ll_l = rf_beta_ll_f64(lw, lsy, lsy2, lslogy, lslog1my);
      const ulong ll_r = rf_beta_ll_f64(rw, rsy, f64_sub(psy2_eff, lsy2),
                                        f64_sub(pslogy_eff, lslogy), f64_sub(pslog1my_eff, lslog1my));
      if (f64_gt(ll_l, kF64Neg1e20) && f64_gt(ll_r, kF64Neg1e20)) {
        const ulong cand_score = f64_sub(f64_add(ll_l, ll_r), parent_beta_ll);
        if (f64_gt(cand_score, p.min_score) && f64_gt(cand_score, best.score)) {
          best.score = cand_score;
          best.imp_gain = f64_max(cand_score, kF64Zero);
          best.feat_id = feat_id;
          best.default_left = m_left ? 1u : 0u;
          best.is_cat = is_cat_order ? 1u : 0u;
          best.bin_thr = s_order_bins[pos];
          best.next_bin = (pos + 1 < n_act) ? s_order_bins[pos + 1] : (uchar)kRangerMissingBin;
          if (is_cat_order) {
            for (int k = 0; k < 8; ++k) best.cat_mask[k] = 0u;
            for (int k = 0; k <= pos; ++k) rf_cat_set(best.cat_mask, s_order_bins[k]);
          }
        }
      }
    }
  }
  d_cand_out[out_idx] = best;
}

// Fast parallel C <= 4 classification histogram + split kernel (~14.5 KB TG mem, 0-ULP FP64 scoring).
kernel void ranger_hist_split_cls_small(
    device const ActiveNodeMetal* spl_nodes [[buffer(0)]],
    device const int* spl_orig_idx [[buffer(1)]],
    device const NodeStatMetal* d_stats [[buffer(2)]],
    device const ulong* d_node_cls [[buffer(3)]],
    device const int* d_cands [[buffer(4)]],
    device const uchar* d_bins [[buffer(5)]],
    device const int* d_num_bins [[buffer(6)]],
    device const uchar* d_is_cat [[buffer(7)]],
    device const int* d_row_idx [[buffer(8)]],
    device const ushort* d_inbag [[buffer(9)]],
    device const float* d_y [[buffer(10)]],
    device const ulong* d_class_w [[buffer(11)]],
    device const ulong* d_min_weight [[buffer(12)]],
    device CandSplitMetal* d_cand_out [[buffer(13)]],
    constant RangerHistParams& p [[buffer(14)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgs_v [[threads_per_threadgroup]])
{
  const uint tgs = tgs_v.x;
  const int ck = (int)tgid.x;
  const int s_idx = (int)tgid.y;
  if (s_idx >= p.n_spl || ck >= p.max_cands) return;

  const int out_idx = s_idx * p.max_cands + ck;
  const int feat_id = d_cands[out_idx];
  if (feat_id < 0) {
    if (tid == 0u) d_cand_out[out_idx] = rf_empty_cand();
    return;
  }

  const bool is_shadow = (feat_id >= p.n_features);
  const int real_f = is_shadow ? (feat_id - p.n_features) : feat_id;
  const int nbins = d_num_bins[real_f];
  if (nbins <= 1 && p.sklearn_rules == 0) {
    if (tid == 0u) d_cand_out[out_idx] = rf_empty_cand();
    return;
  }

  const int C = p.num_classes;
  const ActiveNodeMetal node = spl_nodes[s_idx];
  const int node_rows = node.end - node.start;
  const int orig_s = spl_orig_idx[s_idx];
  const NodeStatMetal pstat = d_stats[orig_s];
  const ulong min_weight = d_min_weight[node.b];
  const ulong b_off = (ulong)node.b * (ulong)p.n_rows;
  device const int* rows_b = d_row_idx + b_off;
  device const ushort* inbag_b = d_inbag + b_off;
  device const uchar* col_bins = d_bins + (ulong)real_f * (ulong)p.n_rows;
  const uint air_perm_seed = p.seed ^ ((uint)(node.tree_id + 1) * 0x9E3779B9u);
  const bool is_cat_order = (d_is_cat[real_f] != 0u && p.respect_unordered_factors == kRangerFactorOrder);

  threadgroup atomic_uint tg_cls[256 * 4];
  threadgroup atomic_uint tg_rows[256];
  threadgroup uint s_pref_c[256 * 4];
  threadgroup int s_pref_rows[256];
  threadgroup uchar s_order_bins[256];
  threadgroup uchar s_et_mask[256];
  threadgroup ulong s_red_score[256];
  threadgroup uint s_red_key[256];
  threadgroup int s_n_act;
  threadgroup uint s_tot_c[4];
  threadgroup uint s_miss_c[4];
  threadgroup ulong s_pw_eff;
  threadgroup ulong s_miss_w;

  for (int k = (int)tid; k < nbins * C; k += (int)tgs) {
    atomic_store_explicit(&tg_cls[k], 0u, memory_order_relaxed);
  }
  if ((int)tid < C) {
    atomic_store_explicit(&tg_cls[(int)kRangerMissingBin * C + (int)tid], 0u, memory_order_relaxed);
  }
  if (p.min_bucket > 1) {
    for (int b = (int)tid; b < nbins; b += (int)tgs) {
      atomic_store_explicit(&tg_rows[b], 0u, memory_order_relaxed);
    }
    if (tid == 0u) atomic_store_explicit(&tg_rows[kRangerMissingBin], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int i = node.start + (int)tid; i < node.end; i += (int)tgs) {
    const int r = rows_b[i];
    const int src_r = is_shadow ? rf_feistel_permute(r, p.n_rows, p.feistel_bits, air_perm_seed, (uint)real_f) : r;
    const int bin = (int)col_bins[src_r];
    if (p.min_bucket > 1) {
      atomic_fetch_add_explicit(&tg_rows[bin], 1u, memory_order_relaxed);
    }
    const int c = (int)d_y[r];
    if (c >= 0 && c < C) {
      atomic_fetch_add_explicit(&tg_cls[bin * C + c], (uint)inbag_b[r], memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    ulong cw[4];
    bool cw_pos[4];
    ulong miss_w = kF64Zero;
    for (int c = 0; c < C; ++c) {
      cw[c] = d_class_w[c];
      cw_pos[c] = f64_gt(cw[c], kF64Zero);
      const uint mc = atomic_load_explicit(&tg_cls[(int)kRangerMissingBin * C + c], memory_order_relaxed);
      s_miss_c[c] = mc;
      if (mc > 0u) miss_w = f64_add(miss_w, f64_mul(f64_from_u64((ulong)mc), cw[c]));
    }
    s_miss_w = miss_w;

    int n_act = 0;
    for (int b = 0; b < nbins; ++b) {
      bool any_pos = false;
      ulong wb = kF64Zero;
      ulong cnum = kF64Zero;
      for (int c = 0; c < C; ++c) {
        const uint cnt_bc = atomic_load_explicit(&tg_cls[b * C + c], memory_order_relaxed);
        if (cnt_bc > 0u && cw_pos[c]) {
          any_pos = true;
          if (is_cat_order) {
            const ulong wc = f64_mul(f64_from_u64((ulong)cnt_bc), cw[c]);
            wb = f64_add(wb, wc);
            if (c > 0) cnum = f64_add(cnum, f64_mul(f64_from_u64((ulong)(uint)c), wc));
          }
        }
      }
      if (any_pos) {
        s_order_bins[n_act] = (uchar)b;
        if (is_cat_order) s_red_score[n_act] = f64_div(cnum, wb);
        ++n_act;
      }
    }
    if (is_cat_order && n_act > 1) {
      for (int i = 1; i < n_act; ++i) {
        ulong ki = s_red_score[i];
        uchar bi = s_order_bins[i];
        int j = i - 1;
        while (j >= 0 && (f64_gt(s_red_score[j], ki) || (s_red_score[j] == ki && s_order_bins[j] > bi))) {
          s_red_score[j + 1] = s_red_score[j];
          s_order_bins[j + 1] = s_order_bins[j];
          --j;
        }
        s_red_score[j + 1] = ki;
        s_order_bins[j + 1] = bi;
      }
    }
    s_n_act = n_act;
    const bool split_missing = (p.sklearn_rules != 0) && (n_act >= 1) && f64_gt(miss_w, kF64Zero);
    if (n_act > 1 || split_missing) {
      if (p.split_rule == kRangerSplitExtraTrees) {
        for (int i = 0; i < n_act; ++i) s_et_mask[i] = 0u;
        if (n_act == 1) s_et_mask[0] = 1u;
        const int n_rs = (n_act == 1) ? 0 : ((p.num_random_splits > 1) ? p.num_random_splits : 1);
        for (int k = 0; k < n_rs; ++k) {
          const uint u = rf_cut_bits(p.sklearn_rules, node.key, node.tree_id, feat_id, k, p.seed);
          s_et_mask[(int)(u % (uint)(n_act - 1))] = 1u;
        }
      }
      uint acc_c[4] = {0u, 0u, 0u, 0u};
      int acc_r = 0;
      for (int pos = 0; pos < n_act; ++pos) {
        const int b = (int)s_order_bins[pos];
        for (int c = 0; c < C; ++c) {
          acc_c[c] += atomic_load_explicit(&tg_cls[b * C + c], memory_order_relaxed);
          s_pref_c[pos * C + c] = acc_c[c];
        }
        if (p.min_bucket > 1) {
          acc_r += (int)atomic_load_explicit(&tg_rows[b], memory_order_relaxed);
          s_pref_rows[pos] = acc_r;
        }
      }
      ulong pw_eff = miss_w;
      for (int c = 0; c < C; ++c) {
        s_tot_c[c] = acc_c[c] + s_miss_c[c];
        pw_eff = f64_add(pw_eff, f64_mul(f64_from_u64((ulong)acc_c[c]), cw[c]));
      }
      s_pw_eff = pw_eff;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int n_act = s_n_act;
  const ulong miss_w = s_miss_w;
  const bool split_missing = (p.sklearn_rules != 0) && (n_act >= 1) && f64_gt(miss_w, kF64Zero);
  if (n_act <= 1 && !split_missing) {
    if (tid == 0u) d_cand_out[out_idx] = rf_empty_cand();
    return;
  }

  ulong cw[4];
  ulong pc[4];
  ulong miss_c[4];
  bool unit_cw = true;
  for (int c = 0; c < C; ++c) {
    cw[c] = d_class_w[c];
    if (cw[c] != kF64One) unit_cw = false;
    pc[c] = f64_mul(f64_from_u64((ulong)s_tot_c[c]), cw[c]);
    miss_c[c] = f64_mul(f64_from_u64((ulong)s_miss_c[c]), cw[c]);
  }
  const int miss_rows = (p.min_bucket > 1) ? (int)atomic_load_explicit(&tg_rows[kRangerMissingBin], memory_order_relaxed) : 0;
  const int n_miss_dirs = f64_gt(miss_w, kF64Zero) ? 2 : 1;
  const int pos_end = n_act - 1 + (split_missing ? 1 : 0);
  const ulong pw_eff = s_pw_eff;
  const ulong parent_gini_s = pstat.parent_gini_s;
  device const ulong* parent_cls = d_node_cls + (ulong)orig_s * (ulong)C;

  if (p.use_f64_stats == 0 && p.split_rule != kRangerSplitHellinger) {
    // Fast hardware double-double parallel Gini scoring with exact 0-ULP FP64 tiebreak & winner eval.
    float2 cw_dd[4];
    float2 pc_dd[4];
    float2 miss_c_dd[4];
    for (int c = 0; c < C; ++c) {
      cw_dd[c] = dd_from_f64(cw[c]);
      pc_dd[c] = dd_from_f64(pc[c]);
      miss_c_dd[c] = dd_from_f64(miss_c[c]);
    }
    const float2 pw_dd = dd_from_f64(pw_eff);
    const float2 miss_w_dd = dd_from_f64(miss_w);
    const float2 parent_gini_dd = dd_from_f64(parent_gini_s);
    const bool has_min_score = f64_gt(p.min_score, kF64Neg1e30);
    const float2 min_score_dd = has_min_score ? dd_from_f64(p.min_score) : float2(-FLT_MAX, 0.0f);
    const float min_weight_f = f64_to_f32(min_weight);
    const float ref_scale = max(abs(parent_gini_dd.x), 1e-12f);

    float2 my_score_dd = float2(-FLT_MAX, 0.0f);
    uint my_key = 0xFFFFFFFFu;

    for (int pos = (int)tid; pos < pos_end; pos += (int)tgs) {
      if (p.split_rule == kRangerSplitExtraTrees && s_et_mask[pos] == 0u) continue;
      const int md_lim = (pos == n_act - 1) ? 1 : n_miss_dirs;
      const int base_rows = (p.min_bucket > 1) ? s_pref_rows[pos] : 0;
      uint base_u[4];
      float2 base_c_dd[4];
      float2 base_w_dd = float2(0.0f, 0.0f);
      ulong base_w_u = 0UL;
      for (int c = 0; c < C; ++c) {
        base_u[c] = s_pref_c[pos * C + c];
        if (unit_cw) {
          base_w_u += (ulong)base_u[c];
        } else {
          base_c_dd[c] = dd_mul(dd_from_u64((ulong)base_u[c]), cw_dd[c]);
          base_w_dd = dd_add(base_w_dd, base_c_dd[c]);
        }
      }
      for (int md = 0; md < md_lim; ++md) {
        const bool m_left = (md == 1);
        const int l_rows = base_rows + ((m_left && p.min_bucket > 1) ? miss_rows : 0);
        float2 lw_dd;
        float2 rw_dd;
        float2 l_sq_dd;
        float2 r_sq_dd;
        if (unit_cw) {
          ulong miss_w_u = 0UL;
          ulong tot_w_u = 0UL;
          for (int c = 0; c < C; ++c) {
            miss_w_u += (ulong)s_miss_c[c];
            tot_w_u += (ulong)s_tot_c[c];
          }
          const ulong lw_u = base_w_u + (m_left ? miss_w_u : 0UL);
          const ulong rw_u = (pos == n_act - 1) ? miss_w_u : (tot_w_u - lw_u);
          if (p.sklearn_rules == 0) {
            if (lw_u < 1UL || rw_u < 1UL) continue;
          } else {
            if (lw_u == 0UL || rw_u == 0UL) continue;
            if ((float)lw_u < min_weight_f - 1.0f || (float)rw_u < min_weight_f - 1.0f) continue;
            if (min_weight_f > 0.0f &&
                (!f64_ge(f64_from_u64(lw_u), min_weight) || !f64_ge(f64_from_u64(rw_u), min_weight))) {
              continue;
            }
            if (p.min_bucket > 1 && (l_rows < p.min_bucket || node_rows - l_rows < p.min_bucket)) continue;
          }
          ulong lsq_u = 0UL;
          ulong rsq_u = 0UL;
          for (int c = 0; c < C; ++c) {
            const ulong lc = (ulong)base_u[c] + (m_left ? (ulong)s_miss_c[c] : 0UL);
            const ulong rc = (ulong)s_tot_c[c] - lc;
            lsq_u += lc * lc;
            rsq_u += rc * rc;
          }
          lw_dd = dd_from_u64(lw_u);
          rw_dd = dd_from_u64(rw_u);
          l_sq_dd = dd_from_u64(lsq_u);
          r_sq_dd = dd_from_u64(rsq_u);
        } else {
          lw_dd = m_left ? dd_add(base_w_dd, miss_w_dd) : base_w_dd;
          rw_dd = (pos == n_act - 1) ? miss_w_dd : dd_sub(pw_dd, lw_dd);
          if (lw_dd.x <= 0.0f || rw_dd.x <= 0.0f) continue;
          if (p.sklearn_rules == 0) {
            if (lw_dd.x < 1.001f || rw_dd.x < 1.001f) {
              ulong lw_f = kF64Zero;
              for (int c = 0; c < C; ++c) {
                const ulong bc = f64_mul(f64_from_u64((ulong)base_u[c]), cw[c]);
                lw_f = f64_add(lw_f, m_left ? f64_add(bc, miss_c[c]) : bc);
              }
              const ulong rw_f = (pos == n_act - 1) ? miss_w : f64_sub(pw_eff, lw_f);
              if (!rf_sizes_ok(p.sklearn_rules, p.min_bucket, node_rows, min_weight, lw_f, rw_f, l_rows)) continue;
            }
          } else {
            if (p.min_bucket > 1 && (l_rows < p.min_bucket || node_rows - l_rows < p.min_bucket)) continue;
            if (min_weight_f > 0.0f && (lw_dd.x <= min_weight_f * 1.0001f || rw_dd.x <= min_weight_f * 1.0001f)) {
              ulong lw_f = kF64Zero;
              for (int c = 0; c < C; ++c) {
                const ulong bc = f64_mul(f64_from_u64((ulong)base_u[c]), cw[c]);
                lw_f = f64_add(lw_f, m_left ? f64_add(bc, miss_c[c]) : bc);
              }
              const ulong rw_f = (pos == n_act - 1) ? miss_w : f64_sub(pw_eff, lw_f);
              if (!rf_sizes_ok(p.sklearn_rules, p.min_bucket, node_rows, min_weight, lw_f, rw_f, l_rows)) continue;
            }
          }
          l_sq_dd = float2(0.0f, 0.0f);
          r_sq_dd = float2(0.0f, 0.0f);
          for (int c = 0; c < C; ++c) {
            const float2 lc = m_left ? dd_add(base_c_dd[c], miss_c_dd[c]) : base_c_dd[c];
            const float2 rc = dd_sub(pc_dd[c], lc);
            l_sq_dd = dd_add(l_sq_dd, dd_mul(lc, lc));
            r_sq_dd = dd_add(r_sq_dd, dd_mul(rc, rc));
          }
        }

        const float2 cand_dd = dd_sub(dd_add(dd_div(l_sq_dd, lw_dd), dd_div(r_sq_dd, rw_dd)), parent_gini_dd);
        const uint cand_key = ((uint)pos << 1) | (uint)md;

        if (has_min_score && (!dd_gt(cand_dd, min_score_dd) || dd_near(cand_dd, min_score_dd, ref_scale))) {
          if (!dd_near(cand_dd, min_score_dd, ref_scale)) continue;
          ulong lw_f = kF64Zero;
          ulong lsq_f = kF64Zero;
          ulong rsq_f = kF64Zero;
          for (int c = 0; c < C; ++c) {
            const ulong bc = f64_mul(f64_from_u64((ulong)base_u[c]), cw[c]);
            const ulong lc = m_left ? f64_add(bc, miss_c[c]) : bc;
            const ulong rc = f64_sub(pc[c], lc);
            lw_f = f64_add(lw_f, lc);
            lsq_f = f64_add(lsq_f, f64_mul(lc, lc));
            rsq_f = f64_add(rsq_f, f64_mul(rc, rc));
          }
          const ulong rw_f = (pos == n_act - 1) ? miss_w : f64_sub(pw_eff, lw_f);
          const ulong g_f = f64_sub(f64_add(f64_div(lsq_f, lw_f), f64_div(rsq_f, rw_f)), parent_gini_s);
          if (!f64_gt(g_f, p.min_score)) continue;
        }

        bool better = (my_key == 0xFFFFFFFFu);
        if (!better) {
          if (dd_near(cand_dd, my_score_dd, ref_scale)) {
            ulong lwa = kF64Zero, lsqa = kF64Zero, rsqa = kF64Zero;
            for (int c = 0; c < C; ++c) {
              const ulong bc = f64_mul(f64_from_u64((ulong)base_u[c]), cw[c]);
              const ulong lc = m_left ? f64_add(bc, miss_c[c]) : bc;
              const ulong rc = f64_sub(pc[c], lc);
              lwa = f64_add(lwa, lc);
              lsqa = f64_add(lsqa, f64_mul(lc, lc));
              rsqa = f64_add(rsqa, f64_mul(rc, rc));
            }
            const ulong rwa = (pos == n_act - 1) ? miss_w : f64_sub(pw_eff, lwa);
            const ulong sa = f64_sub(f64_add(f64_div(lsqa, lwa), f64_div(rsqa, rwa)), parent_gini_s);

            const int bp = (int)(my_key >> 1);
            const bool bml = ((my_key & 1u) != 0u);
            ulong lwb = kF64Zero, lsqb = kF64Zero, rsqb = kF64Zero;
            for (int c = 0; c < C; ++c) {
              const ulong bc = f64_mul(f64_from_u64((ulong)s_pref_c[bp * C + c]), cw[c]);
              const ulong lc = bml ? f64_add(bc, miss_c[c]) : bc;
              const ulong rc = f64_sub(pc[c], lc);
              lwb = f64_add(lwb, lc);
              lsqb = f64_add(lsqb, f64_mul(lc, lc));
              rsqb = f64_add(rsqb, f64_mul(rc, rc));
            }
            const ulong rwb = (bp == n_act - 1) ? miss_w : f64_sub(pw_eff, lwb);
            const ulong sb = f64_sub(f64_add(f64_div(lsqb, lwb), f64_div(rsqb, rwb)), parent_gini_s);
            better = rf_cand_better(sa, cand_key, sb, my_key);
          } else {
            better = dd_gt(cand_dd, my_score_dd);
          }
        }
        if (better) {
          my_score_dd = cand_dd;
          my_key = cand_key;
        }
      }
    }

    s_red_score[tid] = as_type<ulong>(my_score_dd);
    s_red_key[tid] = my_key;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tgs >> 1; stride > 0u; stride >>= 1) {
      if (tid < stride) {
        const uint ok = s_red_key[tid + stride];
        if (ok != 0xFFFFFFFFu) {
          const uint mk = s_red_key[tid];
          const float2 os = as_type<float2>(s_red_score[tid + stride]);
          const float2 ms = as_type<float2>(s_red_score[tid]);
          bool take = (mk == 0xFFFFFFFFu);
          if (!take) {
            if (dd_near(os, ms, ref_scale)) {
              const int op = (int)(ok >> 1);
              const bool oml = ((ok & 1u) != 0u);
              ulong lwo = kF64Zero, lsqo = kF64Zero, rsqo = kF64Zero;
              for (int c = 0; c < C; ++c) {
                const ulong bc = f64_mul(f64_from_u64((ulong)s_pref_c[op * C + c]), cw[c]);
                const ulong lc = oml ? f64_add(bc, miss_c[c]) : bc;
                const ulong rc = f64_sub(pc[c], lc);
                lwo = f64_add(lwo, lc);
                lsqo = f64_add(lsqo, f64_mul(lc, lc));
                rsqo = f64_add(rsqo, f64_mul(rc, rc));
              }
              const ulong rwo = (op == n_act - 1) ? miss_w : f64_sub(pw_eff, lwo);
              const ulong so = f64_sub(f64_add(f64_div(lsqo, lwo), f64_div(rsqo, rwo)), parent_gini_s);

              const int mp = (int)(mk >> 1);
              const bool mml = ((mk & 1u) != 0u);
              ulong lwm = kF64Zero, lsqm = kF64Zero, rsqm = kF64Zero;
              for (int c = 0; c < C; ++c) {
                const ulong bc = f64_mul(f64_from_u64((ulong)s_pref_c[mp * C + c]), cw[c]);
                const ulong lc = mml ? f64_add(bc, miss_c[c]) : bc;
                const ulong rc = f64_sub(pc[c], lc);
                lwm = f64_add(lwm, lc);
                lsqm = f64_add(lsqm, f64_mul(lc, lc));
                rsqm = f64_add(rsqm, f64_mul(rc, rc));
              }
              const ulong rwm = (mp == n_act - 1) ? miss_w : f64_sub(pw_eff, lwm);
              const ulong sm = f64_sub(f64_add(f64_div(lsqm, lwm), f64_div(rsqm, rwm)), parent_gini_s);
              take = rf_cand_better(so, ok, sm, mk);
            } else {
              take = dd_gt(os, ms);
            }
          }
          if (take) {
            s_red_score[tid] = s_red_score[tid + stride];
            s_red_key[tid] = ok;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
      CandSplitMetal best = rf_empty_cand();
      best.varies = 1u;
      best.has_missing = f64_gt(miss_w, kF64Zero) ? 1u : 0u;
      if (s_red_key[0] != 0xFFFFFFFFu) {
        const int win_pos = (int)(s_red_key[0] >> 1);
        const bool win_m_left = ((s_red_key[0] & 1u) != 0u);
        ulong lw = kF64Zero, l_sq = kF64Zero, r_sq = kF64Zero;
        for (int c = 0; c < C; ++c) {
          const ulong bc = f64_mul(f64_from_u64((ulong)s_pref_c[win_pos * C + c]), cw[c]);
          const ulong lc = win_m_left ? f64_add(bc, miss_c[c]) : bc;
          const ulong rc = f64_sub(pc[c], lc);
          lw = f64_add(lw, lc);
          l_sq = f64_add(l_sq, f64_mul(lc, lc));
          r_sq = f64_add(r_sq, f64_mul(rc, rc));
        }
        const ulong rw = (win_pos == n_act - 1) ? miss_w : f64_sub(pw_eff, lw);
        const ulong exact_score = f64_sub(f64_add(f64_div(l_sq, lw), f64_div(r_sq, rw)), parent_gini_s);
        best.score = exact_score;
        best.imp_gain = f64_max(exact_score, kF64Zero);
        best.feat_id = feat_id;
        best.default_left = win_m_left ? 1u : 0u;
        best.is_cat = is_cat_order ? 1u : 0u;
        best.bin_thr = s_order_bins[win_pos];
        best.next_bin = (win_pos + 1 < n_act) ? s_order_bins[win_pos + 1] : (uchar)kRangerMissingBin;
        if (is_cat_order) {
          for (int k = 0; k < 8; ++k) best.cat_mask[k] = 0u;
          for (int k = 0; k <= win_pos; ++k) rf_cat_set(best.cat_mask, s_order_bins[k]);
        }
      }
      d_cand_out[out_idx] = best;
    }
    return;
  }

  // Exact 0-ULP FP64 path for Hellinger (C == 2).
  ulong my_score = kF64Neg1e300;
  uint my_key = 0xFFFFFFFFu;

  for (int pos = (int)tid; pos < pos_end; pos += (int)tgs) {
    if (p.split_rule == kRangerSplitExtraTrees && s_et_mask[pos] == 0u) continue;
    const int md_lim = (pos == n_act - 1) ? 1 : n_miss_dirs;
    ulong base_c[4];
    ulong base_w = kF64Zero;
    for (int c = 0; c < C; ++c) {
      base_c[c] = f64_mul(f64_from_u64((ulong)s_pref_c[pos * C + c]), cw[c]);
      base_w = f64_add(base_w, base_c[c]);
    }
    const int base_rows = (p.min_bucket > 1) ? s_pref_rows[pos] : 0;
    for (int md = 0; md < md_lim; ++md) {
      const bool m_left = (md == 1);
      const ulong lw = m_left ? f64_add(base_w, miss_w) : base_w;
      const ulong rw = (pos == n_act - 1) ? miss_w : f64_sub(pw_eff, lw);
      const int l_rows = base_rows + ((m_left && p.min_bucket > 1) ? miss_rows : 0);
      if (!rf_sizes_ok(p.sklearn_rules, p.min_bucket, node_rows, min_weight, lw, rw, l_rows)) continue;

      ulong l_sq = kF64Zero;
      ulong r_sq = kF64Zero;
      for (int c = 0; c < C; ++c) {
        const ulong lc = m_left ? f64_add(base_c[c], miss_c[c]) : base_c[c];
        const ulong rc = f64_sub(pc[c], lc);
        l_sq = f64_add(l_sq, f64_mul(lc, lc));
        r_sq = f64_add(r_sq, f64_mul(rc, rc));
      }
      const ulong gini_gain = f64_sub(f64_add(f64_div(l_sq, lw), f64_div(r_sq, rw)), parent_gini_s);
      ulong cand_score = gini_gain;
      if (p.split_rule == kRangerSplitHellinger && C == 2) {
        const ulong l0 = m_left ? f64_add(base_c[0], miss_c[0]) : base_c[0];
        const ulong l1 = m_left ? f64_add(base_c[1], miss_c[1]) : base_c[1];
        cand_score = rf_hellinger_score_f64(l0, l1, parent_cls[0], parent_cls[1]);
      }
      const uint cand_key = ((uint)pos << 1) | (uint)md;
      if (f64_gt(cand_score, p.min_score) && rf_cand_better(cand_score, cand_key, my_score, my_key)) {
        my_score = cand_score;
        my_key = cand_key;
      }
    }
  }

  s_red_score[tid] = my_score;
  s_red_key[tid] = my_key;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = tgs >> 1; stride > 0u; stride >>= 1) {
    if (tid < stride) {
      const ulong os = s_red_score[tid + stride];
      const uint ok = s_red_key[tid + stride];
      if (ok != 0xFFFFFFFFu &&
          (s_red_key[tid] == 0xFFFFFFFFu || rf_cand_better(os, ok, s_red_score[tid], s_red_key[tid]))) {
        s_red_score[tid] = os;
        s_red_key[tid] = ok;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    CandSplitMetal best = rf_empty_cand();
    best.varies = 1u;
    best.has_missing = f64_gt(miss_w, kF64Zero) ? 1u : 0u;
    if (s_red_key[0] != 0xFFFFFFFFu) {
      const int win_pos = (int)(s_red_key[0] >> 1);
      const bool win_m_left = ((s_red_key[0] & 1u) != 0u);
      best.score = s_red_score[0];
      if (p.split_rule == kRangerSplitHellinger && C == 2) {
        // Recompute exact Gini importance for the winning Hellinger split once on thread 0.
        ulong lw = kF64Zero;
        ulong l_sq = kF64Zero;
        ulong r_sq = kF64Zero;
        for (int c = 0; c < C; ++c) {
          const ulong bc = f64_mul(f64_from_u64((ulong)s_pref_c[win_pos * C + c]), cw[c]);
          const ulong lc = win_m_left ? f64_add(bc, miss_c[c]) : bc;
          const ulong rc = f64_sub(pc[c], lc);
          lw = f64_add(lw, lc);
          l_sq = f64_add(l_sq, f64_mul(lc, lc));
          r_sq = f64_add(r_sq, f64_mul(rc, rc));
        }
        const ulong rw = (win_pos == n_act - 1) ? miss_w : f64_sub(pw_eff, lw);
        best.imp_gain = f64_max(f64_sub(f64_add(f64_div(l_sq, lw), f64_div(r_sq, rw)), parent_gini_s), kF64Zero);
      } else {
        best.imp_gain = f64_max(s_red_score[0], kF64Zero);
      }
      best.feat_id = feat_id;
      best.default_left = win_m_left ? 1u : 0u;
      best.is_cat = is_cat_order ? 1u : 0u;
      best.bin_thr = s_order_bins[win_pos];
      best.next_bin = (win_pos + 1 < n_act) ? s_order_bins[win_pos + 1] : (uchar)kRangerMissingBin;
      if (is_cat_order) {
        for (int k = 0; k < 8; ++k) best.cat_mask[k] = 0u;
        for (int k = 0; k <= win_pos; ++k) rf_cat_set(best.cat_mask, s_order_bins[k]);
      }
    }
    d_cand_out[out_idx] = best;
  }
}

// General C > 4 tiled classification histogram + parallel split kernel (~15.7 KB TG mem, 0-ULP FP64).
kernel void ranger_hist_split_cls_large(
    device const ActiveNodeMetal* spl_nodes [[buffer(0)]],
    device const int* spl_orig_idx [[buffer(1)]],
    device const NodeStatMetal* d_stats [[buffer(2)]],
    device const ulong* d_node_cls [[buffer(3)]],
    device const int* d_cands [[buffer(4)]],
    device const uchar* d_bins [[buffer(5)]],
    device const int* d_num_bins [[buffer(6)]],
    device const uchar* d_is_cat [[buffer(7)]],
    device const int* d_row_idx [[buffer(8)]],
    device const ushort* d_inbag [[buffer(9)]],
    device const float* d_y [[buffer(10)]],
    device const ulong* d_class_w [[buffer(11)]],
    device const ulong* d_min_weight [[buffer(12)]],
    device CandSplitMetal* d_cand_out [[buffer(13)]],
    constant RangerHistParams& p [[buffer(14)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgs_v [[threads_per_threadgroup]])
{
  const uint tgs = tgs_v.x;
  (void)d_node_cls;
  const int ck = (int)tgid.x;
  const int s_idx = (int)tgid.y;
  if (s_idx >= p.n_spl || ck >= p.max_cands) return;

  const int out_idx = s_idx * p.max_cands + ck;
  const int feat_id = d_cands[out_idx];
  if (feat_id < 0) {
    if (tid == 0u) d_cand_out[out_idx] = rf_empty_cand();
    return;
  }

  const bool is_shadow = (feat_id >= p.n_features);
  const int real_f = is_shadow ? (feat_id - p.n_features) : feat_id;
  const int nbins = d_num_bins[real_f];
  if (nbins <= 1 && p.sklearn_rules == 0) {
    if (tid == 0u) d_cand_out[out_idx] = rf_empty_cand();
    return;
  }

  const ActiveNodeMetal node = spl_nodes[s_idx];
  const int node_rows = node.end - node.start;
  const int orig_s = spl_orig_idx[s_idx];
  const NodeStatMetal pstat = d_stats[orig_s];
  const ulong min_weight = d_min_weight[node.b];
  const ulong b_off = (ulong)node.b * (ulong)p.n_rows;
  device const int* rows_b = d_row_idx + b_off;
  device const ushort* inbag_b = d_inbag + b_off;
  device const uchar* col_bins = d_bins + (ulong)real_f * (ulong)p.n_rows;
  const uint air_perm_seed = p.seed ^ ((uint)(node.tree_id + 1) * 0x9E3779B9u);
  const bool is_cat_order = (d_is_cat[real_f] != 0u && p.respect_unordered_factors == kRangerFactorOrder);

  const int kTileC = 4;
  threadgroup atomic_uint tg_cls[256 * 4];
  threadgroup atomic_uint tg_rows[256];
  threadgroup ulong s_w[256];
  threadgroup ulong s_l_sq_m0[256];
  threadgroup ulong s_r_sq_m0[256];
  threadgroup ulong s_l_sq_m1[256];
  threadgroup ulong s_r_sq_m1[256];
  threadgroup uchar s_order_bins[256];
  threadgroup uchar s_et_mask[256];
  threadgroup int s_n_act;

  for (int b = (int)tid; b < nbins; b += (int)tgs) {
    s_w[b] = kF64Zero;
    s_l_sq_m0[b] = kF64Zero;  // reused as cat_key_num in pass 1
    s_r_sq_m0[b] = kF64Zero;
    s_l_sq_m1[b] = kF64Zero;
    s_r_sq_m1[b] = kF64Zero;
    if (p.min_bucket > 1) atomic_store_explicit(&tg_rows[b], 0u, memory_order_relaxed);
  }
  if (tid == 0u) {
    s_w[kRangerMissingBin] = kF64Zero;
    if (p.min_bucket > 1) atomic_store_explicit(&tg_rows[kRangerMissingBin], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (p.min_bucket > 1) {
    for (int i = node.start + (int)tid; i < node.end; i += (int)tgs) {
      const int r = rows_b[i];
      const int src_r = is_shadow ? rf_feistel_permute(r, p.n_rows, p.feistel_bits, air_perm_seed, (uint)real_f) : r;
      atomic_fetch_add_explicit(&tg_rows[col_bins[src_r]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int c_base = 0; c_base < p.num_classes; c_base += kTileC) {
    const int c_end = min(c_base + kTileC, p.num_classes);
    const int tile_n = c_end - c_base;
    for (int k = (int)tid; k < nbins * tile_n; k += (int)tgs) {
      atomic_store_explicit(&tg_cls[k], 0u, memory_order_relaxed);
    }
    if ((int)tid < tile_n) {
      atomic_store_explicit(&tg_cls[(int)kRangerMissingBin * tile_n + (int)tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = node.start + (int)tid; i < node.end; i += (int)tgs) {
      const int r = rows_b[i];
      const int c = (int)d_y[r];
      if (c < c_base || c >= c_end) continue;
      const int src_r = is_shadow ? rf_feistel_permute(r, p.n_rows, p.feistel_bits, air_perm_seed, (uint)real_f) : r;
      const int bin = (int)col_bins[src_r];
      atomic_fetch_add_explicit(&tg_cls[bin * tile_n + (c - c_base)], (uint)inbag_b[r], memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int b = (int)tid; b < nbins; b += (int)tgs) {
      ulong wb = kF64Zero;
      ulong cnum = kF64Zero;
      for (int lc = 0; lc < tile_n; ++lc) {
        const int c = c_base + lc;
        const uint cnt_bc = atomic_load_explicit(&tg_cls[b * tile_n + lc], memory_order_relaxed);
        if (cnt_bc > 0u) {
          const ulong wc = f64_mul(f64_from_u64((ulong)cnt_bc), d_class_w[c]);
          wb = f64_add(wb, wc);
          if (is_cat_order && c > 0) cnum = f64_add(cnum, f64_mul(f64_from_u64((ulong)(uint)c), wc));
        }
      }
      s_w[b] = f64_add(s_w[b], wb);
      if (is_cat_order) s_l_sq_m0[b] = f64_add(s_l_sq_m0[b], cnum);
    }
    if (tid == 0u) {
      ulong wm = kF64Zero;
      for (int lc = 0; lc < tile_n; ++lc) {
        const uint cnt_mc = atomic_load_explicit(&tg_cls[(int)kRangerMissingBin * tile_n + lc], memory_order_relaxed);
        if (cnt_mc > 0u) wm = f64_add(wm, f64_mul(f64_from_u64((ulong)cnt_mc), d_class_w[c_base + lc]));
      }
      s_w[kRangerMissingBin] = f64_add(s_w[kRangerMissingBin], wm);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    int n_act = 0;
    for (int b = 0; b < nbins; ++b) {
      if (f64_gt(s_w[b], kF64Zero)) {
        s_order_bins[n_act] = (uchar)b;
        if (is_cat_order) s_r_sq_m0[n_act] = f64_div(s_l_sq_m0[b], s_w[b]);
        ++n_act;
      }
    }
    if (is_cat_order && n_act > 1) {
      for (int i = 1; i < n_act; ++i) {
        ulong ki = s_r_sq_m0[i];
        uchar bi = s_order_bins[i];
        int j = i - 1;
        while (j >= 0 && (f64_gt(s_r_sq_m0[j], ki) || (s_r_sq_m0[j] == ki && s_order_bins[j] > bi))) {
          s_r_sq_m0[j + 1] = s_r_sq_m0[j];
          s_order_bins[j + 1] = s_order_bins[j];
          --j;
        }
        s_r_sq_m0[j + 1] = ki;
        s_order_bins[j + 1] = bi;
      }
    }
    for (int pos = 0; pos < nbins; ++pos) {
      s_l_sq_m0[pos] = kF64Zero;
      s_r_sq_m0[pos] = kF64Zero;
    }
    s_n_act = n_act;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int n_act = s_n_act;
  const ulong miss_w = s_w[kRangerMissingBin];
  const bool split_missing = (p.sklearn_rules != 0) && (n_act >= 1) && f64_gt(miss_w, kF64Zero);
  if (n_act <= 1 && !split_missing) {
    if (tid == 0u) d_cand_out[out_idx] = rf_empty_cand();
    return;
  }

  const int pos_end = n_act - 1 + (split_missing ? 1 : 0);
  for (int c_base = 0; c_base < p.num_classes; c_base += kTileC) {
    const int c_end = min(c_base + kTileC, p.num_classes);
    const int tile_n = c_end - c_base;
    for (int k = (int)tid; k < nbins * tile_n; k += (int)tgs) {
      atomic_store_explicit(&tg_cls[k], 0u, memory_order_relaxed);
    }
    if ((int)tid < tile_n) {
      atomic_store_explicit(&tg_cls[(int)kRangerMissingBin * tile_n + (int)tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = node.start + (int)tid; i < node.end; i += (int)tgs) {
      const int r = rows_b[i];
      const int c = (int)d_y[r];
      if (c < c_base || c >= c_end) continue;
      const int src_r = is_shadow ? rf_feistel_permute(r, p.n_rows, p.feistel_bits, air_perm_seed, (uint)real_f) : r;
      const int bin = (int)col_bins[src_r];
      atomic_fetch_add_explicit(&tg_cls[bin * tile_n + (c - c_base)], (uint)inbag_b[r], memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
      for (int lc = 0; lc < tile_n; ++lc) {
        const ulong cw = d_class_w[c_base + lc];
        const uint mc_u = atomic_load_explicit(&tg_cls[(int)kRangerMissingBin * tile_n + lc], memory_order_relaxed);
        const ulong miss_c = f64_mul(f64_from_u64((ulong)mc_u), cw);
        uint tot_u = mc_u;
        for (int pos = 0; pos < n_act; ++pos) {
          tot_u += atomic_load_explicit(&tg_cls[(int)s_order_bins[pos] * tile_n + lc], memory_order_relaxed);
        }
        if (tot_u == 0u) continue;
        const ulong pc = f64_mul(f64_from_u64((ulong)tot_u), cw);
        uint acc_u = 0u;
        for (int pos = 0; pos < pos_end; ++pos) {
          acc_u += atomic_load_explicit(&tg_cls[(int)s_order_bins[pos] * tile_n + lc], memory_order_relaxed);
          const ulong acc_c = f64_mul(f64_from_u64((ulong)acc_u), cw);
          const ulong rc0 = f64_sub(pc, acc_c);
          s_l_sq_m0[pos] = f64_add(s_l_sq_m0[pos], f64_mul(acc_c, acc_c));
          s_r_sq_m0[pos] = f64_add(s_r_sq_m0[pos], f64_mul(rc0, rc0));
          if (f64_gt(miss_w, kF64Zero)) {
            const ulong lc1 = f64_add(acc_c, miss_c);
            const ulong rc1 = f64_sub(pc, lc1);
            s_l_sq_m1[pos] = f64_add(s_l_sq_m1[pos], f64_mul(lc1, lc1));
            s_r_sq_m1[pos] = f64_add(s_r_sq_m1[pos], f64_mul(rc1, rc1));
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid != 0u) return;

  CandSplitMetal best = rf_empty_cand();
  best.varies = 1u;
  best.has_missing = f64_gt(miss_w, kF64Zero) ? 1u : 0u;

  if (p.split_rule == kRangerSplitExtraTrees) {
    for (int i = 0; i < n_act; ++i) s_et_mask[i] = 0u;
    if (n_act == 1) s_et_mask[0] = 1u;
    const int n_rs = (n_act == 1) ? 0 : ((p.num_random_splits > 1) ? p.num_random_splits : 1);
    for (int k = 0; k < n_rs; ++k) {
      const uint u = rf_cut_bits(p.sklearn_rules, node.key, node.tree_id, feat_id, k, p.seed);
      s_et_mask[(int)(u % (uint)(n_act - 1))] = 1u;
    }
  }

  const int miss_rows = (p.min_bucket > 1) ? (int)atomic_load_explicit(&tg_rows[kRangerMissingBin], memory_order_relaxed) : 0;
  const int n_miss_dirs = f64_gt(miss_w, kF64Zero) ? 2 : 1;
  ulong pw_eff = miss_w;
  for (int pos = 0; pos < n_act; ++pos) pw_eff = f64_add(pw_eff, s_w[s_order_bins[pos]]);
  const ulong parent_gini_s = pstat.parent_gini_s;

  ulong acc_w = kF64Zero;
  int acc_rows = 0;
  for (int pos = 0; pos < pos_end; ++pos) {
    const int b = (int)s_order_bins[pos];
    acc_w = f64_add(acc_w, s_w[b]);
    if (p.min_bucket > 1) acc_rows += (int)atomic_load_explicit(&tg_rows[b], memory_order_relaxed);
    if (p.split_rule == kRangerSplitExtraTrees && s_et_mask[pos] == 0u) continue;

    const int md_lim = (pos == n_act - 1) ? 1 : n_miss_dirs;
    for (int md = 0; md < md_lim; ++md) {
      const bool m_left = (md == 1);
      const ulong lw = m_left ? f64_add(acc_w, miss_w) : acc_w;
      const ulong rw = (pos == n_act - 1) ? miss_w : f64_sub(pw_eff, lw);
      const int l_rows = acc_rows + ((m_left && p.min_bucket > 1) ? miss_rows : 0);
      if (!rf_sizes_ok(p.sklearn_rules, p.min_bucket, node_rows, min_weight, lw, rw, l_rows)) continue;

      const ulong l_sq = m_left ? s_l_sq_m1[pos] : s_l_sq_m0[pos];
      const ulong r_sq = m_left ? s_r_sq_m1[pos] : s_r_sq_m0[pos];
      const ulong gini_gain = f64_sub(f64_add(f64_div(l_sq, lw), f64_div(r_sq, rw)), parent_gini_s);

      if (f64_gt(gini_gain, p.min_score) && f64_gt(gini_gain, best.score)) {
        best.score = gini_gain;
        best.imp_gain = f64_max(gini_gain, kF64Zero);
        best.feat_id = feat_id;
        best.default_left = m_left ? 1u : 0u;
        best.is_cat = is_cat_order ? 1u : 0u;
        best.bin_thr = (uchar)b;
        best.next_bin = (pos + 1 < n_act) ? s_order_bins[pos + 1] : (uchar)kRangerMissingBin;
        if (is_cat_order) {
          for (int k = 0; k < 8; ++k) best.cat_mask[k] = 0u;
          for (int k = 0; k <= pos; ++k) rf_cat_set(best.cat_mask, s_order_bins[k]);
        }
      }
    }
  }
  d_cand_out[out_idx] = best;
}

kernel void ranger_reduce_best_split(
    device const CandSplitMetal* d_cand_out [[buffer(0)]],
    device CandSplitMetal* d_best_split [[buffer(1)]],
    constant RangerPartParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  const int s_idx = (int)gid;
  if (s_idx >= p.n_spl) return;
  const int base = s_idx * p.max_cands;
  CandSplitMetal best = rf_empty_cand();

  for (int ck = 0; ck < p.max_cands; ++ck) {
    const CandSplitMetal c = d_cand_out[base + ck];
    if (p.first_only != 0) {
      if (c.varies == 0u) continue;
      best = c;
      break;
    }
    const uchar varies = best.varies | c.varies;
    best.varies = varies;
    if (c.feat_id >= 0 &&
        (f64_gt(c.score, best.score) ||
         (c.score == best.score && (best.feat_id < 0 || c.feat_id < best.feat_id)))) {
      best = c;
      best.varies = varies;
    }
  }
  d_best_split[s_idx] = best;
}

kernel void ranger_partition_node(
    device const ActiveNodeMetal* spl_nodes [[buffer(0)]],
    device const CandSplitMetal* d_best_split [[buffer(1)]],
    device const uchar* d_bins [[buffer(2)]],
    device int* d_row_idx [[buffer(3)]],
    device int* d_row_tmp [[buffer(4)]],
    device int* d_mid [[buffer(5)]],
    constant RangerPartParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]])
{
  const int s_idx = (int)tgid;
  if (s_idx >= p.n_spl) return;
  const CandSplitMetal best = d_best_split[s_idx];
  const ActiveNodeMetal node = spl_nodes[s_idx];
  const int len = node.end - node.start;
  if (best.feat_id < 0 || len <= 1) {
    if (tid == 0u) d_mid[s_idx] = -1;
    return;
  }

  const bool is_shadow = (best.feat_id >= p.n_features);
  const int real_f = is_shadow ? (best.feat_id - p.n_features) : best.feat_id;
  device const uchar* col_bins = d_bins + (ulong)real_f * (ulong)p.n_rows;
  const uint air_perm_seed = p.seed ^ ((uint)(node.tree_id + 1) * 0x9E3779B9u);

  const ulong b_off = (ulong)node.b * (ulong)p.n_rows;
  device int* rows_in = d_row_idx + b_off + (ulong)node.start;
  device int* rows_tmp = d_row_tmp + b_off + (ulong)node.start;

  const int nt = (int)tgs;
  const int chunk = (len + nt - 1) / nt;
  const int c_start = (int)tid * chunk;
  const int c_end = min(c_start + chunk, len);

  uint cat_mask[8];
  for (int k = 0; k < 8; ++k) cat_mask[k] = best.cat_mask[k];

  int my_left = 0;
  int my_right = 0;
  for (int i = c_start; i < c_end; ++i) {
    const int r = rows_in[i];
    const int src_r = is_shadow ? rf_feistel_permute(r, p.n_rows, p.feistel_bits, air_perm_seed, (uint)real_f) : r;
    const uchar b = col_bins[src_r];
    bool gl;
    if ((uint)b == kRangerMissingBin) {
      gl = (best.default_left != 0u);
    } else if (best.is_cat != 0u) {
      gl = rf_cat_test(cat_mask, b);
    } else {
      gl = (b <= best.bin_thr);
    }
    if (gl) ++my_left;
    else ++my_right;
  }

  threadgroup int s_left[256];
  threadgroup int s_right[256];
  threadgroup int s_total_left;
  s_left[tid] = my_left;
  s_right[tid] = my_right;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    int acc_l = 0;
    int acc_r = 0;
    for (int t = 0; t < nt; ++t) {
      const int vl = s_left[t];
      const int vr = s_right[t];
      s_left[t] = acc_l;
      s_right[t] = acc_r;
      acc_l += vl;
      acc_r += vr;
    }
    s_total_left = acc_l;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int total_left = s_total_left;
  if (total_left <= 0 || total_left >= len) {
    if (tid == 0u) d_mid[s_idx] = -1;
    return;
  }

  int l_pos = s_left[tid];
  int r_pos = total_left + s_right[tid];
  for (int i = c_start; i < c_end; ++i) {
    const int r = rows_in[i];
    const int src_r = is_shadow ? rf_feistel_permute(r, p.n_rows, p.feistel_bits, air_perm_seed, (uint)real_f) : r;
    const uchar b = col_bins[src_r];
    bool gl;
    if ((uint)b == kRangerMissingBin) {
      gl = (best.default_left != 0u);
    } else if (best.is_cat != 0u) {
      gl = rf_cat_test(cat_mask, b);
    } else {
      gl = (b <= best.bin_thr);
    }
    if (gl) rows_tmp[l_pos++] = r;
    else rows_tmp[r_pos++] = r;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  for (int i = (int)tid; i < len; i += nt) {
    rows_in[i] = rows_tmp[i];
  }
  if (tid == 0u) {
    d_mid[s_idx] = node.start + total_left;
  }
}
)MSL";

int32_t ComputeFixedPointShiftMetal(double max_abs_val, int64_t max_total_weight) {
  const double bound = std::max(max_abs_val, 1e-30) * static_cast<double>(std::max<int64_t>(1, max_total_weight));
  int exp_val = 0;
  std::frexp(bound, &exp_val);
  int32_t shift = 56 - exp_val;
  if (shift > 100) shift = 100;
  if (shift < -100) shift = -100;
  return shift;
}

id<MTLBuffer> AllocShared(id<MTLDevice> dev, size_t bytes) {
  const size_t nbytes = std::max<size_t>(bytes, 16);
  id<MTLBuffer> buf = [dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
  if (buf == nil) {
    Log::Fatal("FitRangerForestMetal: failed to allocate %zu bytes", nbytes);
  }
  return buf;
}

void EnsureShared(id<MTLDevice> dev, id<MTLBuffer> __strong& buf, size_t bytes) {
  const size_t nbytes = std::max<size_t>(bytes, 16);
  if (buf != nil && [buf length] >= nbytes) return;
  buf = AllocShared(dev, nbytes);
}

const std::string& GetRangerMetalMSLSource() {
  static const std::string kSrc = std::string(metal::kMetalSoftFP64MSLHeader) + kRangerMetalMSLBody;
  return kSrc;
}

id<MTLComputePipelineState> GetRangerPSO(const char* name) {
  void* raw = metal::MetalContext::Instance().GetOrCreatePipeline(
      kRangerMetalLibKey, GetRangerMetalMSLSource().c_str(), name, metal::MetalMathMode::kSafe);
  if (raw == nullptr) {
    Log::Fatal("FitRangerForestMetal: failed to compile pipeline '%s'", name);
  }
  return (__bridge id<MTLComputePipelineState>)raw;
}

void CommitAndWait(id<MTLCommandBuffer> cb, const char* label) {
  [cb commit];
  [cb waitUntilCompleted];
  if ([cb status] != MTLCommandBufferStatusCompleted) {
    Log::Fatal("FitRangerForestMetal: command buffer '%s' failed (status=%ld)",
               label, static_cast<long>([cb status]));
  }
}

}  // namespace

std::unique_ptr<RangerForestModel> FitRangerForestMetal(const RangerFitInput& input,
                                                        const RangerParams& given_params) {
  if (input.x == nullptr || input.y == nullptr || input.n_rows <= 0 || input.n_features <= 0) {
    Log::Fatal("FitRangerForestMetal: x, y must be non-null and n_rows, n_features > 0.");
  }
  if (given_params.split_rule == kRangerSplitGeurts) {
    return ranger_detail::FitGeurtsForestMetal(input, given_params);
  }
  const RangerParams params = ranger_detail::ResolveRangerParams(input, given_params);
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("FitRangerForestMetal: no usable Apple Metal GPU device found.");
  }

  const int32_t n = input.n_rows;
  const int32_t P = input.n_features;
  const int32_t T = std::max(1, params.num_trees);
  const int32_t C = (params.task_type == kRangerTaskRegression) ? 1 : std::max(2, input.num_classes);
  const bool is_reg = (params.task_type == kRangerTaskRegression);
  const int32_t n_threads = (params.num_threads > 0) ? params.num_threads : OMP_NUM_THREADS();
  const int32_t mtry = (params.mtry > 0) ? params.mtry
                                         : std::max<int32_t>(1, static_cast<int32_t>(std::sqrt(static_cast<double>(P))));
  const bool air_mode = (params.importance_mode == kRangerImpImpurityCorrected);
  const bool sklearn_rules = (params.sklearn_rules != 0);
  const int32_t depth_cap = sklearn_rules ? (std::numeric_limits<int32_t>::max() - 1) : ranger_detail::kMaxDepthCap;
  const int32_t max_depth = (params.max_depth > 0) ? std::min(params.max_depth, depth_cap) : depth_cap;
  const int32_t min_bucket = std::max(1, params.min_bucket);
  const int32_t min_node_size = std::max(1, params.min_node_size);
  const int32_t feistel_bits = RFComputeFeistelBits(n);

  ranger_detail::BinnedRangerData binned = ranger_detail::BinForForest(input, params, n_threads);

  std::vector<double> class_w(static_cast<size_t>(C), 1.0);
  if (input.class_weights != nullptr && !is_reg) {
    for (int32_t c = 0; c < C; ++c) {
      class_w[static_cast<size_t>(c)] = std::max(0.0, input.class_weights[c]);
    }
  }

  std::vector<float> y_upload(static_cast<size_t>(n));
  std::vector<double> y_log, y_log1m;
  const bool center_y =
      !sklearn_rules && is_reg && (params.split_rule != kRangerSplitBeta && params.split_rule != kRangerSplitPoisson);
  double y_offset = 0.0;
  double max_abs_y = 0.0;
  double max_abs_y2 = 1.0;
  double max_abs_logy = 1.0;
  double max_abs_log1my = 1.0;
  if (is_reg) {
    if (center_y) {
      double y_sum = 0.0;
      int64_t y_cnt = 0;
      for (int32_t r = 0; r < n; ++r) {
        if (std::isfinite(input.y[r])) {
          y_sum += static_cast<double>(input.y[r]);
          ++y_cnt;
        }
      }
      y_offset = (y_cnt > 0) ? (y_sum / static_cast<double>(y_cnt)) : 0.0;
    }
    for (int32_t r = 0; r < n; ++r) {
      const bool finite = std::isfinite(input.y[r]);
      const double yc = finite ? (static_cast<double>(input.y[r]) - y_offset) : 0.0;
      y_upload[static_cast<size_t>(r)] = static_cast<float>(yc);
      if (finite && (!sklearn_rules || ranger_detail::CanDraw(input, params, r))) {
        const double ay = std::fabs(yc);
        if (ay > max_abs_y) max_abs_y = ay;
      }
    }
    if (max_abs_y <= 0.0) max_abs_y = 1.0;
    max_abs_y2 = max_abs_y * max_abs_y;
    if (params.split_rule == kRangerSplitBeta) {
      y_log.resize(static_cast<size_t>(n));
      y_log1m.resize(static_cast<size_t>(n));
      for (int32_t r = 0; r < n; ++r) {
        const double yv = std::max(1e-6, std::min(1.0 - 1e-6, static_cast<double>(input.y[r])));
        const double ly = std::log(yv);
        const double l1my = std::log1p(-yv);
        y_log[static_cast<size_t>(r)] = ly;
        y_log1m[static_cast<size_t>(r)] = l1my;
        if (!sklearn_rules || ranger_detail::CanDraw(input, params, r)) {
          max_abs_logy = std::max(max_abs_logy, std::fabs(ly));
          max_abs_log1my = std::max(max_abs_log1my, std::fabs(l1my));
        }
      }
    }
  } else {
    std::memcpy(y_upload.data(), input.y, static_cast<size_t>(n) * sizeof(float));
    max_abs_y = 1.0;
  }

  int64_t n_drawable = 0;
  if (sklearn_rules) {
    for (int32_t r = 0; r < n; ++r) {
      if (ranger_detail::CanDraw(input, params, r)) ++n_drawable;
    }
  } else {
    n_drawable = static_cast<int64_t>(n);
  }
  const int64_t eff_draws =
      (params.replace != 0 && params.num_draws > 0)
          ? static_cast<int64_t>(params.num_draws)
          : std::max<int64_t>(1, n_drawable);
  const int64_t max_total_w =
      (params.replace != 0) ? (std::max<int64_t>(1, eff_draws) * 4LL) : std::max<int64_t>(1, eff_draws);

  bool force_f64 = false;
  if (is_reg) {
    // Guard both y^2 in node stats and (sum w*y)^2 in double-double split scoring against float32 overflow (~3.4e38).
    force_f64 = (max_abs_y > 1e14) || (max_abs_y * static_cast<double>(max_total_w) > 1e17);
  } else {
    for (int32_t c = 0; c < C; ++c) {
      const double w = class_w[static_cast<size_t>(c)];
      if (w > 0.0 && (w < 1e-12 || w > 1e12 || w * static_cast<double>(max_total_w) > 1e17)) {
        force_f64 = true;
        break;
      }
    }
  }
  const int32_t use_f64_stats = force_f64 ? 1 : 0;
  const int32_t shift_y = ComputeFixedPointShiftMetal(max_abs_y, max_total_w);
  const int32_t shift_y2 = ComputeFixedPointShiftMetal(max_abs_y2, max_total_w);
  const int32_t shift_logy = ComputeFixedPointShiftMetal(max_abs_logy, max_total_w);
  const int32_t shift_log1my = ComputeFixedPointShiftMetal(max_abs_log1my, max_total_w);
  const float scale_y_f32 = static_cast<float>(std::ldexp(1.0, shift_y));
  const double inv_scale_y = std::ldexp(1.0, -shift_y);
  const double inv_scale_y2 = std::ldexp(1.0, -shift_y2);
  const double inv_scale_logy = std::ldexp(1.0, -shift_logy);
  const double inv_scale_log1my = std::ldexp(1.0, -shift_log1my);
  const double min_score = RFMinSplitScore(params.split_rule, sklearn_rules);

  std::vector<uint8_t> always_mask(static_cast<size_t>(P), 0u);
  std::vector<int32_t> always_list;
  if (input.always_split_vars != nullptr && input.n_always_split > 0) {
    for (int32_t i = 0; i < input.n_always_split; ++i) {
      const int32_t f = input.always_split_vars[i];
      if (f >= 0 && f < P && always_mask[static_cast<size_t>(f)] == 0u) {
        always_mask[static_cast<size_t>(f)] = 1u;
        always_list.push_back(f);
      }
    }
  }
  std::vector<int32_t> non_always_pool;
  non_always_pool.reserve(static_cast<size_t>(P));
  for (int32_t f = 0; f < P; ++f) {
    if (always_mask[static_cast<size_t>(f)] == 0u) non_always_pool.push_back(f);
  }

  auto model = std::make_unique<RangerForestModel>();
  model->params = params;
  model->n_rows = n;
  model->n_features = P;
  model->num_classes = C;
  model->used_cuda = false;
  model->num_bins = binned.num_bins;
  model->bin_offsets = binned.bin_offsets;
  model->bin_bounds = binned.bin_bounds;
  model->is_categorical = binned.is_categorical;
  model->trees.resize(static_cast<size_t>(T));

  std::vector<uint16_t> inbag_all(static_cast<size_t>(n) * static_cast<size_t>(T), 0u);
  std::vector<double> imp_real(static_cast<size_t>(P), 0.0);
  std::vector<double> imp_shadow(static_cast<size_t>(P), 0.0);
  std::vector<std::vector<double>> tree_imp;
  if (sklearn_rules) {
    tree_imp.assign(static_cast<size_t>(T), std::vector<double>(static_cast<size_t>(P), 0.0));
  }

  const size_t per_row_slot_bytes =
      sizeof(int32_t) * 2 + sizeof(uint16_t) + sizeof(NodeStatMetal) +
      (is_reg ? 0u : static_cast<size_t>(C) * sizeof(double));
  const int32_t max_b_by_mem = std::max<int32_t>(
      1, static_cast<int32_t>((256ULL * 1024ULL * 1024ULL) /
                              std::max<size_t>(1, static_cast<size_t>(n) * per_row_slot_bytes)));
  const int32_t batch_size = std::min<int32_t>(T, std::min<int32_t>(256, max_b_by_mem));
  const int32_t n_pool = static_cast<int32_t>(non_always_pool.size()) * (air_mode ? 2 : 1);
  const int32_t max_cands =
      std::max<int32_t>(1, (air_mode ? 2 : 1) * static_cast<int32_t>(always_list.size()) +
                               std::min<int32_t>(mtry, n_pool));
  const bool may_retry_constants = sklearn_rules && (mtry < n_pool);

  auto add_node = [&](RangerTree* tree) -> int32_t {
    const int32_t id = static_cast<int32_t>(tree->left_child.size());
    tree->left_child.push_back(-1);
    tree->right_child.push_back(-1);
    tree->split_feature.push_back(-1);
    tree->split_threshold.push_back(0.0);
    tree->split_bin.push_back(0u);
    tree->default_left.push_back(1u);
    tree->is_cat_split.push_back(0u);
    tree->cat_mask_offset.push_back(-1);
    tree->leaf_count.push_back(0);
    for (int32_t c = 0; c < C; ++c) tree->node_values.push_back(0.0);
    return id;
  };

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();

    id<MTLComputePipelineState> pso_stats = GetRangerPSO("ranger_compute_node_stats");
    const char* hist_kernel =
        is_reg ? ((params.split_rule == kRangerSplitBeta) ? "ranger_hist_split_reg_beta" : "ranger_hist_split_reg")
               : ((C <= 4) ? "ranger_hist_split_cls_small" : "ranger_hist_split_cls_large");
    id<MTLComputePipelineState> pso_hist = GetRangerPSO(hist_kernel);
    id<MTLComputePipelineState> pso_reduce = GetRangerPSO("ranger_reduce_best_split");
    id<MTLComputePipelineState> pso_part = GetRangerPSO("ranger_partition_node");

    id<MTLBuffer> buf_bins = AllocShared(dev, binned.bins.size() * sizeof(uint8_t));
    std::memcpy(buf_bins.contents, binned.bins.data(), binned.bins.size() * sizeof(uint8_t));
    id<MTLBuffer> buf_num_bins = AllocShared(dev, binned.num_bins.size() * sizeof(int32_t));
    std::memcpy(buf_num_bins.contents, binned.num_bins.data(), binned.num_bins.size() * sizeof(int32_t));
    id<MTLBuffer> buf_is_cat = AllocShared(dev, binned.is_categorical.size() * sizeof(uint8_t));
    std::memcpy(buf_is_cat.contents, binned.is_categorical.data(), binned.is_categorical.size() * sizeof(uint8_t));
    id<MTLBuffer> buf_y = AllocShared(dev, static_cast<size_t>(n) * sizeof(float));
    std::memcpy(buf_y.contents, y_upload.data(), static_cast<size_t>(n) * sizeof(float));
    id<MTLBuffer> buf_y_log = AllocShared(dev, std::max<size_t>(1, y_log.size()) * sizeof(double));
    id<MTLBuffer> buf_y_log1m = AllocShared(dev, std::max<size_t>(1, y_log1m.size()) * sizeof(double));
    if (!y_log.empty()) {
      std::memcpy(buf_y_log.contents, y_log.data(), y_log.size() * sizeof(double));
      std::memcpy(buf_y_log1m.contents, y_log1m.data(), y_log1m.size() * sizeof(double));
    }
    id<MTLBuffer> buf_class_w = AllocShared(dev, class_w.size() * sizeof(double));
    std::memcpy(buf_class_w.contents, class_w.data(), class_w.size() * sizeof(double));

    id<MTLBuffer> buf_inbag = nil;
    id<MTLBuffer> buf_row_idx = nil;
    id<MTLBuffer> buf_row_tmp = nil;
    id<MTLBuffer> buf_active = nil;
    id<MTLBuffer> buf_spl_nodes = nil;
    id<MTLBuffer> buf_spl_orig_idx = nil;
    id<MTLBuffer> buf_open_nodes = nil;
    id<MTLBuffer> buf_open_orig = nil;
    id<MTLBuffer> buf_open_best = nil;
    id<MTLBuffer> buf_stats = nil;
    id<MTLBuffer> buf_node_cls = AllocShared(dev, 16);
    id<MTLBuffer> buf_min_weight = nil;
    id<MTLBuffer> buf_cands = nil;
    id<MTLBuffer> buf_cand_out = nil;
    id<MTLBuffer> buf_best_split = nil;
    id<MTLBuffer> buf_mid = nil;

    for (int32_t t0 = 0; t0 < T; t0 += batch_size) {
      const int32_t B = std::min<int32_t>(batch_size, T - t0);
      const size_t bn = static_cast<size_t>(B) * static_cast<size_t>(n);
      EnsureShared(dev, buf_inbag, bn * sizeof(uint16_t));
      EnsureShared(dev, buf_row_idx, bn * sizeof(int32_t));
      EnsureShared(dev, buf_row_tmp, bn * sizeof(int32_t));
      EnsureShared(dev, buf_min_weight, static_cast<size_t>(B) * sizeof(double));

      uint16_t* inbag_ptr = reinterpret_cast<uint16_t*>(buf_inbag.contents);
      int32_t* row_idx_ptr = reinterpret_cast<int32_t*>(buf_row_idx.contents);
      std::memset(inbag_ptr, 0, bn * sizeof(uint16_t));
      std::memset(row_idx_ptr, 0, bn * sizeof(int32_t));

      std::vector<int32_t> root_len(static_cast<size_t>(B), 0);
      #pragma omp parallel num_threads(n_threads)
      {
        std::vector<uint16_t> t_inbag;
        std::vector<int32_t> t_rows;
        #pragma omp for schedule(static)
        for (int32_t b = 0; b < B; ++b) {
          ranger_detail::SampleTreeRows(input, params, t0 + b, &t_inbag, &t_rows);
          uint16_t* dst_inbag = inbag_ptr + static_cast<size_t>(b) * static_cast<size_t>(n);
          std::memcpy(dst_inbag, t_inbag.data(), static_cast<size_t>(n) * sizeof(uint16_t));
          if (!t_rows.empty()) {
            std::memcpy(row_idx_ptr + static_cast<size_t>(b) * static_cast<size_t>(n),
                        t_rows.data(), t_rows.size() * sizeof(int32_t));
          }
          root_len[static_cast<size_t>(b)] = static_cast<int32_t>(t_rows.size());
          for (int32_t r = 0; r < n; ++r) {
            inbag_all[static_cast<size_t>(r) * static_cast<size_t>(T) + static_cast<size_t>(t0 + b)] =
                t_inbag[static_cast<size_t>(r)];
          }
        }
      }

      std::vector<ActiveNodeMetal> active;
      active.reserve(static_cast<size_t>(B));
      for (int32_t b = 0; b < B; ++b) {
        const int32_t root_id = add_node(&model->trees[static_cast<size_t>(t0 + b)]);
        const uint64_t root_key = sklearn_rules ? GeurtsRootKey(params.seed, t0 + b) : 0ULL;
        active.push_back(ActiveNodeMetal{b, t0 + b, root_id, 0, root_len[static_cast<size_t>(b)], 0, root_key});
      }

      std::vector<std::vector<std::pair<int32_t, std::pair<int32_t, int32_t>>>> quant_leaf_ranges(static_cast<size_t>(B));

      for (int32_t depth = 0; depth <= max_depth && !active.empty(); ++depth) {
        const int32_t n_act = static_cast<int32_t>(active.size());
        EnsureShared(dev, buf_active, active.size() * sizeof(ActiveNodeMetal));
        std::memcpy(buf_active.contents, active.data(), active.size() * sizeof(ActiveNodeMetal));
        EnsureShared(dev, buf_stats, active.size() * sizeof(NodeStatMetal));
        if (!is_reg) {
          EnsureShared(dev, buf_node_cls, active.size() * static_cast<size_t>(C) * sizeof(double));
        }

        int64_t max_act_len = 0;
        for (const auto& act : active) {
          max_act_len = std::max<int64_t>(max_act_len, static_cast<int64_t>(act.end - act.start));
        }
        const NSUInteger stats_tg = (max_act_len <= 256) ? 64u : 256u;

        RangerStatsParams sp{
            n_act, n, C, is_reg ? 1 : 0, params.split_rule, min_node_size, min_bucket,
            params.sklearn_rules, depth, max_depth, use_f64_stats, 0};
        @autoreleasepool {
          id<MTLCommandBuffer> cb = [queue commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:pso_stats];
          [enc setBuffer:buf_active offset:0 atIndex:0];
          [enc setBuffer:buf_row_idx offset:0 atIndex:1];
          [enc setBuffer:buf_inbag offset:0 atIndex:2];
          [enc setBuffer:buf_y offset:0 atIndex:3];
          [enc setBuffer:buf_y_log offset:0 atIndex:4];
          [enc setBuffer:buf_y_log1m offset:0 atIndex:5];
          [enc setBuffer:buf_class_w offset:0 atIndex:6];
          [enc setBuffer:buf_stats offset:0 atIndex:7];
          [enc setBuffer:buf_node_cls offset:0 atIndex:8];
          [enc setBytes:&sp length:sizeof(sp) atIndex:9];
          [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_act), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(stats_tg, 1, 1)];
          [enc endEncoding];
          CommitAndWait(cb, "ranger_compute_node_stats");
        }

        const NodeStatMetal* h_stats = reinterpret_cast<const NodeStatMetal*>(buf_stats.contents);
        const double* h_node_cls = reinterpret_cast<const double*>(buf_node_cls.contents);
        if (depth == 0) {
          double* mw_ptr = reinterpret_cast<double*>(buf_min_weight.contents);
          for (int32_t b = 0; b < B; ++b) {
            mw_ptr[b] = RFMinChildWeight(params.min_weight_fraction, h_stats[b].parent_w);
          }
        }

        std::vector<ActiveNodeMetal> spl_nodes;
        std::vector<int32_t> spl_orig_idx;
        spl_nodes.reserve(active.size());
        spl_orig_idx.reserve(active.size());

        for (int32_t s = 0; s < n_act; ++s) {
          const ActiveNodeMetal& node = active[static_cast<size_t>(s)];
          const NodeStatMetal& st = h_stats[s];
          RangerTree& tree = model->trees[static_cast<size_t>(node.tree_id)];
          tree.leaf_count[static_cast<size_t>(node.nid)] = st.total_inbag_cnt;
          if (is_reg) {
            tree.node_values[static_cast<size_t>(node.nid)] = y_offset + st.mean_y;
          } else {
            const double pw = st.parent_w;
            const double inv_w = (pw > 0.0) ? (1.0 / pw) : (1.0 / static_cast<double>(C));
            for (int32_t c = 0; c < C; ++c) {
              const double sum = h_node_cls[static_cast<size_t>(s) * static_cast<size_t>(C) + static_cast<size_t>(c)];
              double share = (pw > 0.0) ? (sum * inv_w) : inv_w;
              if (sklearn_rules && pw > 0.0) share = sum / pw;
              tree.node_values[static_cast<size_t>(node.nid) * static_cast<size_t>(C) + static_cast<size_t>(c)] = share;
            }
          }
          if (st.can_split != 0) {
            spl_nodes.push_back(node);
            spl_orig_idx.push_back(s);
          } else if (params.quantreg != 0 && is_reg) {
            quant_leaf_ranges[static_cast<size_t>(node.b)].push_back({node.nid, {node.start, node.end}});
          }
        }

        if (spl_nodes.empty()) break;

        constexpr int32_t kMaxChunk = 16384;
        constexpr int64_t kMaxRowCandWorkPerCB = 128000000LL;
        const int64_t cls_passes = (!is_reg && C > 4) ? (2LL * static_cast<int64_t>((C + 3) / 4)) : 1LL;
        const size_t max_cand_buf_bytes =
            std::min<size_t>(256ULL * 1024ULL * 1024ULL, static_cast<size_t>([dev maxBufferLength]) / 2ULL);
        const size_t max_cand_entries =
            std::max<size_t>(1, max_cand_buf_bytes / sizeof(CandSplitMetal));
        const int32_t max_nodes_by_cand =
            std::max<int32_t>(1, static_cast<int32_t>(max_cand_entries / static_cast<size_t>(max_cands)));
        const int32_t chunk_node_cap = std::min(kMaxChunk, max_nodes_by_cand);
        const double alpha_clamped = std::max(1e-12, std::min(1.0, params.alpha));
        std::vector<ActiveNodeMetal> next_active;
        next_active.reserve(spl_nodes.size() * 2);

        auto encode_hist_and_reduce = [&](id<MTLComputeCommandEncoder> enc,
                                          id<MTLBuffer> nodes_buf,
                                          id<MTLBuffer> orig_buf,
                                          id<MTLBuffer> out_best_buf,
                                          int32_t n_nodes,
                                          int32_t n_cands,
                                          bool first_only,
                                          NSUInteger tg_threads) {
          RangerHistParams hp{
              n_nodes, n_cands, n, P, C, params.split_rule, params.sklearn_rules, min_bucket,
              params.num_random_splits, params.respect_unordered_factors, params.seed, feistel_bits,
              shift_y, shift_y2, shift_logy, shift_log1my,
              use_f64_stats, scale_y_f32,
              alpha_clamped, params.minprop,
              inv_scale_y, inv_scale_y2, inv_scale_logy, inv_scale_log1my, min_score};
          RangerPartParams rp{n_nodes, n_cands, n, P, params.seed, feistel_bits, first_only ? 1 : 0, 0};

          [enc setComputePipelineState:pso_hist];
          if (is_reg) {
            [enc setBuffer:nodes_buf offset:0 atIndex:0];
            [enc setBuffer:orig_buf offset:0 atIndex:1];
            [enc setBuffer:buf_stats offset:0 atIndex:2];
            [enc setBuffer:buf_cands offset:0 atIndex:3];
            [enc setBuffer:buf_bins offset:0 atIndex:4];
            [enc setBuffer:buf_num_bins offset:0 atIndex:5];
            [enc setBuffer:buf_is_cat offset:0 atIndex:6];
            [enc setBuffer:buf_row_idx offset:0 atIndex:7];
            [enc setBuffer:buf_inbag offset:0 atIndex:8];
            [enc setBuffer:buf_y offset:0 atIndex:9];
            [enc setBuffer:buf_y_log offset:0 atIndex:10];
            [enc setBuffer:buf_y_log1m offset:0 atIndex:11];
            [enc setBuffer:buf_min_weight offset:0 atIndex:12];
            [enc setBuffer:buf_cand_out offset:0 atIndex:13];
            [enc setBytes:&hp length:sizeof(hp) atIndex:14];
          } else {
            [enc setBuffer:nodes_buf offset:0 atIndex:0];
            [enc setBuffer:orig_buf offset:0 atIndex:1];
            [enc setBuffer:buf_stats offset:0 atIndex:2];
            [enc setBuffer:buf_node_cls offset:0 atIndex:3];
            [enc setBuffer:buf_cands offset:0 atIndex:4];
            [enc setBuffer:buf_bins offset:0 atIndex:5];
            [enc setBuffer:buf_num_bins offset:0 atIndex:6];
            [enc setBuffer:buf_is_cat offset:0 atIndex:7];
            [enc setBuffer:buf_row_idx offset:0 atIndex:8];
            [enc setBuffer:buf_inbag offset:0 atIndex:9];
            [enc setBuffer:buf_y offset:0 atIndex:10];
            [enc setBuffer:buf_class_w offset:0 atIndex:11];
            [enc setBuffer:buf_min_weight offset:0 atIndex:12];
            [enc setBuffer:buf_cand_out offset:0 atIndex:13];
            [enc setBytes:&hp length:sizeof(hp) atIndex:14];
          }
          [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_cands),
                                                static_cast<NSUInteger>(n_nodes), 1)
              threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];

          [enc setComputePipelineState:pso_reduce];
          [enc setBuffer:buf_cand_out offset:0 atIndex:0];
          [enc setBuffer:out_best_buf offset:0 atIndex:1];
          [enc setBytes:&rp length:sizeof(rp) atIndex:2];
          [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((n_nodes + 63) / 64), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        };

        for (int32_t c0 = 0; c0 < static_cast<int32_t>(spl_nodes.size());) {
          int32_t n_spl = 0;
          int64_t chunk_work = 0;
          int64_t max_spl_len = 0;
          const int32_t rem = static_cast<int32_t>(spl_nodes.size()) - c0;
          while (n_spl < rem && n_spl < chunk_node_cap) {
            const int64_t len = static_cast<int64_t>(
                spl_nodes[static_cast<size_t>(c0 + n_spl)].end - spl_nodes[static_cast<size_t>(c0 + n_spl)].start);
            const int64_t w = len * static_cast<int64_t>(max_cands) * cls_passes;
            if (n_spl > 0 && chunk_work + w > kMaxRowCandWorkPerCB) break;
            chunk_work += w;
            max_spl_len = std::max(max_spl_len, len);
            ++n_spl;
          }
          const size_t cand_count = static_cast<size_t>(n_spl) * static_cast<size_t>(max_cands);
          const NSUInteger hist_tg = (max_spl_len <= 256) ? 64u : 256u;

          EnsureShared(dev, buf_spl_nodes, static_cast<size_t>(n_spl) * sizeof(ActiveNodeMetal));
          EnsureShared(dev, buf_spl_orig_idx, static_cast<size_t>(n_spl) * sizeof(int32_t));
          EnsureShared(dev, buf_cands, cand_count * sizeof(int32_t));
          EnsureShared(dev, buf_cand_out, cand_count * sizeof(CandSplitMetal));
          EnsureShared(dev, buf_best_split, static_cast<size_t>(n_spl) * sizeof(CandSplitMetal));
          EnsureShared(dev, buf_mid, static_cast<size_t>(n_spl) * sizeof(int32_t));

          std::memcpy(buf_spl_nodes.contents, spl_nodes.data() + c0, static_cast<size_t>(n_spl) * sizeof(ActiveNodeMetal));
          std::memcpy(buf_spl_orig_idx.contents, spl_orig_idx.data() + c0, static_cast<size_t>(n_spl) * sizeof(int32_t));
          int32_t* cands_ptr = reinterpret_cast<int32_t*>(buf_cands.contents);
          std::fill_n(cands_ptr, cand_count, -1);

          #pragma omp parallel num_threads(n_threads)
          {
            std::vector<int32_t> local_cands;
            local_cands.reserve(static_cast<size_t>(max_cands));
            #pragma omp for schedule(static)
            for (int32_t i = 0; i < n_spl; ++i) {
              const ActiveNodeMetal& node = spl_nodes[static_cast<size_t>(c0 + i)];
              ranger_detail::SampleCandidateFeatures(input, params, node.tree_id, node.key, mtry, air_mode,
                                                     always_mask, always_list, non_always_pool, &local_cands);
              const int32_t cnt = std::min<int32_t>(max_cands, static_cast<int32_t>(local_cands.size()));
              for (int32_t k = 0; k < cnt; ++k) {
                cands_ptr[static_cast<size_t>(i) * static_cast<size_t>(max_cands) + static_cast<size_t>(k)] =
                    local_cands[static_cast<size_t>(k)];
              }
            }
          }

          RangerPartParams pp{n_spl, max_cands, n, P, params.seed, feistel_bits, 0, 0};

          if (!may_retry_constants) {
            @autoreleasepool {
              id<MTLCommandBuffer> cb = [queue commandBuffer];
              id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
              encode_hist_and_reduce(enc, buf_spl_nodes, buf_spl_orig_idx, buf_best_split,
                                     n_spl, max_cands, false, hist_tg);
              [enc setComputePipelineState:pso_part];
              [enc setBuffer:buf_spl_nodes offset:0 atIndex:0];
              [enc setBuffer:buf_best_split offset:0 atIndex:1];
              [enc setBuffer:buf_bins offset:0 atIndex:2];
              [enc setBuffer:buf_row_idx offset:0 atIndex:3];
              [enc setBuffer:buf_row_tmp offset:0 atIndex:4];
              [enc setBuffer:buf_mid offset:0 atIndex:5];
              [enc setBytes:&pp length:sizeof(pp) atIndex:6];
              [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_spl), 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(hist_tg, 1, 1)];
              [enc endEncoding];
              CommitAndWait(cb, "ranger_level_split_and_partition");
            }
          } else {
            @autoreleasepool {
              id<MTLCommandBuffer> cb = [queue commandBuffer];
              id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
              encode_hist_and_reduce(enc, buf_spl_nodes, buf_spl_orig_idx, buf_best_split,
                                     n_spl, max_cands, false, hist_tg);
              [enc endEncoding];
              CommitAndWait(cb, "ranger_level_split");
            }

            CandSplitMetal* h_best_mut = reinterpret_cast<CandSplitMetal*>(buf_best_split.contents);
            std::vector<int32_t> open;
            for (int32_t i = 0; i < n_spl; ++i) {
              if (h_best_mut[i].varies == 0u) open.push_back(i);
            }
            for (int32_t skip = mtry, width = mtry; !open.empty() && skip < n_pool; skip += width, width *= 2) {
              const int32_t total_open = static_cast<int32_t>(open.size());
              width = std::max<int32_t>(1, std::min<int32_t>({width, n_pool - skip,
                                                              static_cast<int32_t>(max_cand_entries)}));
              const int32_t open_node_cap =
                  std::max<int32_t>(1, std::min<int32_t>(kMaxChunk,
                                                         static_cast<int32_t>(max_cand_entries /
                                                                              static_cast<size_t>(width))));
              std::vector<int32_t> still_open;
              for (int32_t o0 = 0; o0 < total_open;) {
                int32_t n_open = 0;
                int64_t retry_work = 0;
                int64_t max_open_len = 0;
                const int32_t rem_open = total_open - o0;
                while (n_open < rem_open && n_open < open_node_cap) {
                  const size_t src = static_cast<size_t>(c0 + open[static_cast<size_t>(o0 + n_open)]);
                  const int64_t len = static_cast<int64_t>(spl_nodes[src].end - spl_nodes[src].start);
                  const int64_t w = len * static_cast<int64_t>(width) * cls_passes;
                  if (n_open > 0 && retry_work + w > kMaxRowCandWorkPerCB) break;
                  retry_work += w;
                  max_open_len = std::max(max_open_len, len);
                  ++n_open;
                }
                const size_t open_cands = static_cast<size_t>(n_open) * static_cast<size_t>(width);
                EnsureShared(dev, buf_open_nodes, static_cast<size_t>(n_open) * sizeof(ActiveNodeMetal));
                EnsureShared(dev, buf_open_orig, static_cast<size_t>(n_open) * sizeof(int32_t));
                EnsureShared(dev, buf_open_best, static_cast<size_t>(n_open) * sizeof(CandSplitMetal));
                EnsureShared(dev, buf_cands, open_cands * sizeof(int32_t));
                EnsureShared(dev, buf_cand_out, open_cands * sizeof(CandSplitMetal));

                ActiveNodeMetal* open_nodes_ptr = reinterpret_cast<ActiveNodeMetal*>(buf_open_nodes.contents);
                int32_t* open_orig_ptr = reinterpret_cast<int32_t*>(buf_open_orig.contents);
                int32_t* more_ptr = reinterpret_cast<int32_t*>(buf_cands.contents);
                std::fill_n(more_ptr, open_cands, -1);

                #pragma omp parallel num_threads(n_threads)
                {
                  std::vector<int32_t> local_cands;
                  local_cands.reserve(static_cast<size_t>(width));
                  #pragma omp for schedule(static)
                  for (int32_t i = 0; i < n_open; ++i) {
                    const size_t src = static_cast<size_t>(c0 + open[static_cast<size_t>(o0 + i)]);
                    const ActiveNodeMetal& open_node = spl_nodes[src];
                    open_nodes_ptr[i] = open_node;
                    open_orig_ptr[i] = spl_orig_idx[src];
                    ranger_detail::SampleCandidateFeatures(input, params, open_node.tree_id, open_node.key, width,
                                                           air_mode, always_mask, always_list, non_always_pool,
                                                           &local_cands, skip);
                    const int32_t cnt = std::min<int32_t>(width, static_cast<int32_t>(local_cands.size()));
                    for (int32_t k = 0; k < cnt; ++k) {
                      more_ptr[static_cast<size_t>(i) * static_cast<size_t>(width) + static_cast<size_t>(k)] =
                          local_cands[static_cast<size_t>(k)];
                    }
                  }
                }
                const NSUInteger open_tg = (max_open_len <= 256) ? 64u : 256u;

                @autoreleasepool {
                  id<MTLCommandBuffer> cb = [queue commandBuffer];
                  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                  encode_hist_and_reduce(enc, buf_open_nodes, buf_open_orig, buf_open_best,
                                         n_open, width, true, open_tg);
                  [enc endEncoding];
                  CommitAndWait(cb, "ranger_level_split_retry");
                }

                const CandSplitMetal* h_open = reinterpret_cast<const CandSplitMetal*>(buf_open_best.contents);
                for (int32_t i = 0; i < n_open; ++i) {
                  const int32_t node_i = open[static_cast<size_t>(o0 + i)];
                  if (h_open[i].varies != 0u) {
                    h_best_mut[node_i] = h_open[i];
                  } else {
                    still_open.push_back(node_i);
                  }
                }
                o0 += n_open;
              }
              open.swap(still_open);
            }

            @autoreleasepool {
              id<MTLCommandBuffer> cb = [queue commandBuffer];
              id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
              [enc setComputePipelineState:pso_part];
              [enc setBuffer:buf_spl_nodes offset:0 atIndex:0];
              [enc setBuffer:buf_best_split offset:0 atIndex:1];
              [enc setBuffer:buf_bins offset:0 atIndex:2];
              [enc setBuffer:buf_row_idx offset:0 atIndex:3];
              [enc setBuffer:buf_row_tmp offset:0 atIndex:4];
              [enc setBuffer:buf_mid offset:0 atIndex:5];
              [enc setBytes:&pp length:sizeof(pp) atIndex:6];
              [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_spl), 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(hist_tg, 1, 1)];
              [enc endEncoding];
              CommitAndWait(cb, "ranger_level_partition");
            }
          }

          const CandSplitMetal* h_best = reinterpret_cast<const CandSplitMetal*>(buf_best_split.contents);
          const int32_t* h_mid = reinterpret_cast<const int32_t*>(buf_mid.contents);

          for (int32_t i = 0; i < n_spl; ++i) {
            const ActiveNodeMetal& node = spl_nodes[static_cast<size_t>(c0 + i)];
            const CandSplitMetal& best = h_best[i];
            const int32_t mid = h_mid[i];
            if (best.feat_id < 0 || mid <= node.start || mid >= node.end) {
              if (params.quantreg != 0 && is_reg) {
                quant_leaf_ranges[static_cast<size_t>(node.b)].push_back({node.nid, {node.start, node.end}});
              }
              continue;
            }

            const bool best_shadow = (best.feat_id >= P);
            const int32_t best_real_f = best_shadow ? (best.feat_id - P) : best.feat_id;
            if (best_shadow) {
              imp_shadow[static_cast<size_t>(best_real_f)] += best.imp_gain;
            } else {
              imp_real[static_cast<size_t>(best_real_f)] += best.imp_gain;
              if (sklearn_rules) {
                tree_imp[static_cast<size_t>(node.tree_id)][static_cast<size_t>(best_real_f)] += best.imp_gain;
              }
            }

            RangerTree& tree = model->trees[static_cast<size_t>(node.tree_id)];
            const int32_t left_id = add_node(&tree);
            const int32_t right_id = add_node(&tree);
            tree.left_child[static_cast<size_t>(node.nid)] = left_id;
            tree.right_child[static_cast<size_t>(node.nid)] = right_id;
            tree.split_feature[static_cast<size_t>(node.nid)] = best_real_f;
            tree.split_bin[static_cast<size_t>(node.nid)] = best.bin_thr;
            tree.default_left[static_cast<size_t>(node.nid)] = ranger_detail::MissingSide(
                params, best.has_missing != 0u, best.default_left, mid - node.start, node.end - mid);
            tree.is_cat_split[static_cast<size_t>(node.nid)] = best.is_cat;
            if (best.is_cat != 0u) {
              const int32_t m_off = static_cast<int32_t>(tree.cat_bitsets.size());
              tree.cat_mask_offset[static_cast<size_t>(node.nid)] = m_off;
              for (int k = 0; k < 4; ++k) {
                const uint64_t word = static_cast<uint64_t>(best.cat_mask[2 * k]) |
                                      (static_cast<uint64_t>(best.cat_mask[2 * k + 1]) << 32);
                tree.cat_bitsets.push_back(word);
              }
              tree.split_threshold[static_cast<size_t>(node.nid)] = 0.0;
            } else {
              binned.SetNumericSplit(best_real_f, best.bin_thr, best.next_bin, node.nid, &tree);
            }

            const auto child_key = [&](int32_t id, bool right) -> uint64_t {
              return sklearn_rules ? GeurtsChildKey(node.key, right) : static_cast<uint64_t>(id);
            };
            next_active.push_back(ActiveNodeMetal{
                node.b, node.tree_id, left_id, node.start, mid, 0, child_key(left_id, false)});
            next_active.push_back(ActiveNodeMetal{
                node.b, node.tree_id, right_id, mid, node.end, 0, child_key(right_id, true)});
          }
          c0 += n_spl;
        }

        active = std::move(next_active);
      }

      if (params.quantreg != 0 && is_reg) {
        const int32_t* h_rows = reinterpret_cast<const int32_t*>(buf_row_idx.contents);
        const uint16_t* h_inbag = reinterpret_cast<const uint16_t*>(buf_inbag.contents);
        for (int32_t b = 0; b < B; ++b) {
          RangerTree& tree = model->trees[static_cast<size_t>(t0 + b)];
          const int32_t n_nodes = static_cast<int32_t>(tree.left_child.size());
          std::vector<std::pair<int32_t, int32_t>> node_range(static_cast<size_t>(n_nodes), {0, 0});
          for (const auto& kv : quant_leaf_ranges[static_cast<size_t>(b)]) {
            node_range[static_cast<size_t>(kv.first)] = kv.second;
          }
          const int32_t* rows_b = h_rows + static_cast<size_t>(b) * static_cast<size_t>(n);
          const uint16_t* inbag_b = h_inbag + static_cast<size_t>(b) * static_cast<size_t>(n);
          tree.leaf_y_offsets.assign(static_cast<size_t>(n_nodes) + 1, 0);
          for (int32_t nid = 0; nid < n_nodes; ++nid) {
            const auto rg = node_range[static_cast<size_t>(nid)];
            for (int32_t i = rg.first; i < rg.second; ++i) {
              const int32_t r = rows_b[i];
              tree.leaf_y_vals.push_back(input.y[r]);
              tree.leaf_y_weights.push_back(static_cast<float>(inbag_b[r]));
            }
            tree.leaf_y_offsets[static_cast<size_t>(nid) + 1] = static_cast<int32_t>(tree.leaf_y_vals.size());
          }
        }
      }
    }
  }

  model->importance_raw.assign(static_cast<size_t>(P), 0.0);
  model->importance_normalized.assign(static_cast<size_t>(P), 0.0);
  if (params.importance_mode == kRangerImpImpurity || params.importance_mode == kRangerImpImpurityCorrected) {
    const double inv_t = 1.0 / static_cast<double>(T);
    double total = 0.0;
    for (int32_t f = 0; f < P; ++f) {
      const double raw_val = air_mode ? ((imp_real[static_cast<size_t>(f)] - imp_shadow[static_cast<size_t>(f)]) * inv_t)
                                      : (imp_real[static_cast<size_t>(f)] * inv_t);
      model->importance_raw[static_cast<size_t>(f)] = raw_val;
      if (raw_val > 0.0) total += raw_val;
    }
    for (int32_t f = 0; f < P; ++f) {
      model->importance_normalized[static_cast<size_t>(f)] =
          (total > 0.0) ? (model->importance_raw[static_cast<size_t>(f)] / total) : 0.0;
    }
    if (sklearn_rules && !air_mode) {
      ranger_detail::AverageTreeImportances(tree_imp, &model->importance_normalized);
    }
  }

  ranger_detail::ComputeOOBAndPermImportance(input, params, binned, inbag_all, model.get());

  if (params.keep_inbag != 0) {
    model->inbag_counts = std::move(inbag_all);
  }
  return model;
}

}  // namespace Falcata

#endif  // USE_METAL
