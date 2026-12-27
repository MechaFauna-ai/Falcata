/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/causal_forest.h>

#ifdef USE_METAL

#include <unistd.h>

#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../metal/metal_context.hpp"
#include "../causal_split_math.hpp"

namespace Falcata {

namespace {

constexpr uint32_t kDomainHalfSampleM = 0x43464853u;  // "CFHS"
constexpr uint32_t kDomainSubsampleM = 0x43465353u;   // "CFSS"
constexpr uint32_t kDomainHonestM = 0x4346484Eu;      // "CFHN"
constexpr uint32_t kDomainColSampleM = 0x43464353u;   // "CFCS"

struct alignas(16) MetalCFParentInfo {
  float s1_hi, s1_lo;
  float sw_hi, sw_lo;
  float sy_hi, sy_lo;
  float sww_hi, sww_lo;
  float swy_hi, swy_lo;
  float st_hi, st_lo;
  float mean_w_hi, mean_w_lo;
  float mean_y_hi, mean_y_lo;
  float var_w_hi, var_w_lo;
  float tau_p_hi, tau_p_lo;
  float parent_div_hi, parent_div_lo;
  float min_child_w_hi, min_child_w_lo;
  float min_child_var_hi, min_child_var_lo;
  float pad0, pad1;
};
static_assert(sizeof(MetalCFParentInfo) == 112, "MetalCFParentInfo must be 112 bytes");

struct alignas(16) MetalCFHistJob {
  uint32_t row_start;
  uint32_t row_end;
  int32_t feat;
  int32_t nbins;
  uint32_t parent_idx;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(MetalCFHistJob) == 32, "MetalCFHistJob must be 32 bytes");

struct alignas(16) MetalCFSplitOut {
  float gain_hi;
  float gain_lo;
  int32_t feat;
  int32_t bin;
  uint32_t def_left;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(MetalCFSplitOut) == 32, "MetalCFSplitOut must be 32 bytes");

struct alignas(16) MetalCFFitParams {
  uint32_t nrow;
  uint32_t num_jobs;
  uint32_t has_weight;
  uint32_t has_arm;
  int32_t criterion;
  int32_t has_binary_arm;
  int32_t stabilize_splits;
  int32_t normalization_penalty;
  int32_t exp_sw;
  int32_t exp_sww;
  int32_t exp_s1;
  int32_t exp_st;
  float var_w_tol_hi;
  float var_w_tol_lo;
  float min_treatment_leaf_hi;
  float min_treatment_leaf_lo;
};
static_assert(sizeof(MetalCFFitParams) == 64, "MetalCFFitParams must be 64 bytes");

struct alignas(16) MetalCFPredNode {
  int32_t feature;
  int32_t left;
  int32_t right;
  uint32_t default_left;
  float threshold;
  float pad0;
  float pad1;
  float pad2;
};
static_assert(sizeof(MetalCFPredNode) == 32, "MetalCFPredNode must be 32 bytes");

struct alignas(16) MetalCFPredParams {
  uint32_t nrow;
  uint32_t ncol;
  uint32_t num_trees;
  uint32_t pad0;
};
static_assert(sizeof(MetalCFPredParams) == 16, "MetalCFPredParams must be 16 bytes");

static const char* const kCFMetalShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant float2 kCFEps = float2(1.0000000031710769e-12f, -3.1710768509710513e-21f);
constant float2 kCFProbEps = float2(9.999999974752427e-7f, 2.5247572921e-15f);
constant float2 kCFOne = float2(1.0f, 0.0f);
constant float2 kCFZero = float2(0.0f, 0.0f);

struct MetalCFParentInfo {
  float2 s1;
  float2 sw;
  float2 sy;
  float2 sww;
  float2 swy;
  float2 st;
  float2 mean_w;
  float2 mean_y;
  float2 var_w;
  float2 tau_p;
  float2 parent_div;
  float2 min_child_w;
  float2 min_child_var;
  float2 pad0;
};

struct MetalCFHistJob {
  uint row_start;
  uint row_end;
  int feat;
  int nbins;
  uint parent_idx;
  uint pad0;
  uint pad1;
  uint pad2;
};

struct MetalCFSplitOut {
  float2 gain;
  int feat;
  int bin;
  uint def_left;
  uint pad0;
  uint pad1;
  uint pad2;
};

struct MetalCFFitParams {
  uint nrow;
  uint num_jobs;
  uint has_weight;
  uint has_arm;
  int criterion;
  int has_binary_arm;
  int stabilize_splits;
  int normalization_penalty;
  int exp_sw;
  int exp_sww;
  int exp_s1;
  int exp_st;
  float2 var_w_tol;
  float2 min_treatment_leaf;
};

struct MetalCFPredNode {
  int feature;
  int left;
  int right;
  uint default_left;
  float threshold;
  float pad0;
  float pad1;
  float pad2;
};

struct MetalCFPredParams {
  uint nrow;
  uint ncol;
  uint num_trees;
  uint pad0;
};

inline float2 dd_two_sum(float a, float b) {
  float s = a + b;
  float v = s - a;
  return float2(s, (a - (s - v)) + (b - v));
}

inline float2 dd_quick_two_sum(float a, float b) {
  float s = a + b;
  return float2(s, b - (s - a));
}

inline float2 dd_add(float2 a, float2 b) {
  float2 s = dd_two_sum(a.x, b.x);
  float2 t = dd_two_sum(a.y, b.y);
  s.y += t.x;
  s = dd_quick_two_sum(s.x, s.y);
  s.y += t.y;
  return dd_quick_two_sum(s.x, s.y);
}

inline float2 dd_sub(float2 a, float2 b) {
  return dd_add(a, float2(-b.x, -b.y));
}

inline float2 dd_two_prod(float a, float b) {
  float p = a * b;
  return float2(p, fma(a, b, -p));
}

inline float2 dd_mul(float2 a, float2 b) {
  float2 p = dd_two_prod(a.x, b.x);
  p.y += fma(a.x, b.y, a.y * b.x);
  return dd_quick_two_sum(p.x, p.y);
}

inline float2 dd_div(float2 a, float2 b) {
  float q1 = a.x / b.x;
  float2 r = dd_sub(a, dd_mul(float2(q1, 0.0f), b));
  float q2 = r.x / b.x;
  r = dd_sub(r, dd_mul(float2(q2, 0.0f), b));
  float q3 = r.x / b.x;
  float2 q = dd_quick_two_sum(q1, q2);
  return dd_add(q, float2(q3, 0.0f));
}

inline bool dd_gt(float2 a, float2 b) { return (a.x > b.x) || (a.x == b.x && a.y > b.y); }
inline bool dd_lt(float2 a, float2 b) { return (a.x < b.x) || (a.x == b.x && a.y < b.y); }
inline bool dd_le(float2 a, float2 b) { return !dd_gt(a, b); }
inline bool dd_eq(float2 a, float2 b) { return (a.x == b.x) && (a.y == b.y); }
inline bool dd_isfinite(float2 a) { return isfinite(a.x) && isfinite(a.y); }

inline float2 dd_log(float2 x) {
  int k = 0;
  float m0 = frexp(x.x, k);
  float2 m = float2(m0, ldexp(x.y, -k));
  if (m.x < 0.70710678f) {
    m = float2(m.x * 2.0f, m.y * 2.0f);
    k -= 1;
  }
  float2 u = dd_div(dd_sub(m, kCFOne), dd_add(m, kCFOne));
  float2 u2 = dd_mul(u, u);
  float2 s = float2(0.05263157933950424f, -3.921359699e-10f);                  // 1/19
  s = dd_add(dd_mul(s, u2), float2(0.05882352963089943f, -2.190441625e-10f));  // 1/17
  s = dd_add(dd_mul(s, u2), float2(0.06666667014360428f, -3.476937617e-9f));   // 1/15
  s = dd_add(dd_mul(s, u2), float2(0.07692307978868484f, -2.865607918e-9f));   // 1/13
  s = dd_add(dd_mul(s, u2), float2(0.09090909361839294f, -2.709302067e-9f));   // 1/11
  s = dd_add(dd_mul(s, u2), float2(0.11111111193895340f, -8.278422905e-10f));  // 1/9
  s = dd_add(dd_mul(s, u2), float2(0.14285714924335480f, -6.386211942e-9f));   // 1/7
  s = dd_add(dd_mul(s, u2), float2(0.20000000298023224f, -2.980232239e-9f));   // 1/5
  s = dd_add(dd_mul(s, u2), float2(0.33333334326744080f, -9.934107479e-9f));   // 1/3
  s = dd_add(dd_mul(s, u2), kCFOne);
  float2 ln_m = dd_mul(float2(2.0f * u.x, 2.0f * u.y), s);
  const float2 kLn2 = float2(0.693147182464599609375f, -1.90465429995776804525e-9f);
  return dd_add(ln_m, dd_mul(float2(float(k), 0.0f), kLn2));
}

inline float2 cf_clamp_prob_dd(float2 p) {
  float2 hi_bound = dd_sub(kCFOne, kCFProbEps);
  if (dd_lt(p, kCFProbEps)) return kCFProbEps;
  if (dd_gt(p, hi_bound)) return hi_bound;
  return p;
}

inline float2 cf_binary_entropy_dd(float2 p) {
  float2 pc = cf_clamp_prob_dd(p);
  float2 om = dd_sub(kCFOne, pc);
  float2 res = dd_add(dd_mul(pc, dd_log(pc)), dd_mul(om, dd_log(om)));
  return float2(-res.x, -res.y);
}

inline float2 cf_binary_gini_dd(float2 p) {
  float2 pc = p;
  if (dd_lt(pc, kCFZero)) pc = kCFZero;
  if (dd_gt(pc, kCFOne)) pc = kCFOne;
  float2 prod = dd_mul(pc, dd_sub(kCFOne, pc));
  return float2(2.0f * prod.x, 2.0f * prod.y);
}

inline float2 cf_uplift_div_dd(float2 s1, float2 sy, float2 swy, float2 st, int criterion) {
  float2 n_t = st;
  float2 n_c = dd_sub(s1, st);
  if (dd_le(n_t, kCFEps) || dd_le(n_c, kCFEps)) return kCFZero;
  float2 y_t = swy;
  float2 y_c = dd_sub(sy, swy);
  if (criterion == 2) {
    float2 diff = dd_sub(dd_div(y_t, n_t), dd_div(y_c, n_c));
    float2 d2 = dd_mul(diff, diff);
    return float2(2.0f * d2.x, 2.0f * d2.y);
  }
  float2 two_eps = float2(2.0f * kCFProbEps.x, 2.0f * kCFProbEps.y);
  float2 p_t = cf_clamp_prob_dd(dd_div(dd_add(y_t, kCFProbEps), dd_add(n_t, two_eps)));
  float2 p_c = cf_clamp_prob_dd(dd_div(dd_add(y_c, kCFProbEps), dd_add(n_c, two_eps)));
  float2 om_t = dd_sub(kCFOne, p_t);
  float2 om_c = dd_sub(kCFOne, p_c);
  if (criterion == 1) {
    float2 t1 = dd_mul(p_t, dd_log(dd_div(p_t, p_c)));
    float2 t2 = dd_mul(om_t, dd_log(dd_div(om_t, om_c)));
    return dd_add(t1, t2);
  }
  float2 diff = dd_sub(p_t, p_c);
  return dd_div(dd_mul(diff, diff), dd_mul(p_c, om_c));
}

inline float2 cf_score_split_dd(MetalCFParentInfo par,
                                float2 tot_s1, float2 tot_sw, float2 tot_sy,
                                float2 tot_sww, float2 tot_swy, float2 tot_st,
                                float2 l_s1, float2 l_sw, float2 l_sy,
                                float2 l_sww, float2 l_swy, float2 l_st,
                                constant MetalCFFitParams& p) {
  const float2 kNegOne = float2(-1.0f, 0.0f);
  float2 r_s1 = dd_sub(tot_s1, l_s1);
  float2 r_sw = dd_sub(tot_sw, l_sw);
  float2 r_sy = dd_sub(tot_sy, l_sy);
  float2 r_sww = dd_sub(tot_sww, l_sww);
  float2 r_swy = dd_sub(tot_swy, l_swy);
  float2 r_st = dd_sub(tot_st, l_st);

  if (dd_lt(l_s1, par.min_child_w) || dd_lt(r_s1, par.min_child_w)) return kNegOne;
  if (p.has_binary_arm != 0) {
    float2 nt_l = l_st, nc_l = dd_sub(l_s1, l_st);
    float2 nt_r = r_st, nc_r = dd_sub(r_s1, r_st);
    if (dd_lt(nt_l, p.min_treatment_leaf) || dd_lt(nc_l, p.min_treatment_leaf) ||
        dd_lt(nt_r, p.min_treatment_leaf) || dd_lt(nc_r, p.min_treatment_leaf)) {
      return kNegOne;
    }
  }

  if (p.criterion == 0) {
    float2 mw_l = dd_div(l_sw, l_s1);
    float2 mw_r = dd_div(r_sw, r_s1);
    float2 var_l = dd_sub(l_sww, dd_mul(l_s1, dd_mul(mw_l, mw_l)));
    float2 var_r = dd_sub(r_sww, dd_mul(r_s1, dd_mul(mw_r, mw_r)));
    if (!dd_gt(var_l, dd_mul(p.var_w_tol, l_s1)) || !dd_gt(var_r, dd_mul(p.var_w_tol, r_s1))) {
      return kNegOne;
    }
    if (p.stabilize_splits != 0) {
      if (dd_lt(var_l, par.min_child_var) || dd_lt(var_r, par.min_child_var)) return kNegOne;
    }
    float2 dwy_l = dd_add(dd_sub(dd_sub(l_swy, dd_mul(par.mean_y, l_sw)), dd_mul(par.mean_w, l_sy)),
                          dd_mul(dd_mul(par.mean_w, par.mean_y), l_s1));
    float2 two_mw = float2(2.0f * par.mean_w.x, 2.0f * par.mean_w.y);
    float2 dww_l = dd_add(dd_sub(l_sww, dd_mul(two_mw, l_sw)),
                          dd_mul(dd_mul(par.mean_w, par.mean_w), l_s1));
    float2 r_l = dd_sub(dwy_l, dd_mul(par.tau_p, dww_l));
    float2 inv_vp = dd_div(par.s1, par.var_w);
    float2 scaled_r = dd_mul(inv_vp, r_l);
    float2 inv_sum = dd_add(dd_div(kCFOne, l_s1), dd_div(kCFOne, r_s1));
    if (!dd_isfinite(scaled_r) || (scaled_r.x == 0.0f && scaled_r.y == 0.0f)) return kNegOne;
    // Rescale scaled_r by its power-of-2 exponent before squaring so intermediate scaled_r^2
    // never overflows float32 when scaled_r^2 * (1/l_s1 + 1/r_s1) is finite.
    int sr_e = 0;
    (void)frexp(scaled_r.x, sr_e);
    float2 sr_s = float2(ldexp(scaled_r.x, -sr_e), ldexp(scaled_r.y, -sr_e));
    float2 sq_s = dd_mul(dd_mul(sr_s, sr_s), inv_sum);
    if (!dd_isfinite(sq_s) || !dd_gt(sq_s, kCFZero)) return kNegOne;
    int sq_e = 0;
    (void)frexp(sq_s.x, sq_e);
    if (sq_e + 2 * sr_e > 127) {
      // Final score still exceeds float32 max; keep monotone finite rank via exponent encoding?
      // Wait: clamp to FLT_MAX only if needed — actually check exact finite bound first.
      return float2(3.402823466e38f, 0.0f);
    }
    float2 score = float2(ldexp(sq_s.x, 2 * sr_e), ldexp(sq_s.y, 2 * sr_e));
    return (dd_isfinite(score) && dd_gt(score, kCFZero)) ? score : kNegOne;
  }

  float2 div_l = cf_uplift_div_dd(l_s1, l_sy, l_swy, l_st, p.criterion);
  float2 div_r = cf_uplift_div_dd(r_s1, r_sy, r_swy, r_st, p.criterion);
  float2 w_div = dd_add(dd_mul(dd_div(l_s1, par.s1), div_l), dd_mul(dd_div(r_s1, par.s1), div_r));
  float2 gain = dd_sub(w_div, par.parent_div);
  if (!dd_gt(gain, kCFZero) || !dd_isfinite(gain)) return kNegOne;
  if (p.normalization_penalty != 0) {
    float2 pt = dd_div(par.st, par.s1);
    float2 om_pt = dd_sub(kCFOne, pt);
    float2 p_l_t = dd_div(l_st, par.st);
    float2 p_l_c = dd_div(dd_sub(l_s1, l_st), dd_sub(par.s1, par.st));
    float2 p_lt_c = cf_clamp_prob_dd(p_l_t);
    float2 p_lc_c = cf_clamp_prob_dd(p_l_c);
    const float2 kHalf = float2(0.5f, 0.0f);
    float2 norm = kHalf;
    if (p.criterion == 1) {
      float2 om_lt = dd_sub(kCFOne, p_lt_c);
      float2 om_lc = dd_sub(kCFOne, p_lc_c);
      float2 split_div = dd_add(dd_mul(p_lt_c, dd_log(dd_div(p_lt_c, p_lc_c))),
                                dd_mul(om_lt, dd_log(dd_div(om_lt, om_lc))));
      norm = dd_add(dd_add(dd_add(dd_mul(cf_binary_entropy_dd(pt), split_div),
                                  dd_mul(pt, cf_binary_entropy_dd(p_l_t))),
                           dd_mul(om_pt, cf_binary_entropy_dd(p_l_c))),
                    kHalf);
    } else if (p.criterion == 2) {
      float2 d = dd_sub(p_lt_c, p_lc_c);
      float2 d2 = dd_mul(d, d);
      float2 split_div = float2(2.0f * d2.x, 2.0f * d2.y);
      norm = dd_add(dd_add(dd_add(dd_mul(cf_binary_gini_dd(pt), split_div),
                                  dd_mul(pt, cf_binary_gini_dd(p_l_t))),
                           dd_mul(om_pt, cf_binary_gini_dd(p_l_c))),
                    kHalf);
    } else {
      float2 d = dd_sub(p_lt_c, p_lc_c);
      float2 split_div = dd_div(dd_mul(d, d), dd_mul(p_lc_c, dd_sub(kCFOne, p_lc_c)));
      norm = dd_add(dd_add(dd_add(dd_mul(cf_binary_gini_dd(pt), split_div),
                                  dd_mul(pt, cf_binary_gini_dd(p_l_t))),
                           dd_mul(om_pt, cf_binary_gini_dd(p_l_c))),
                    kHalf);
    }
    if (dd_gt(norm, kCFEps)) gain = dd_div(gain, norm);
  }
  return (dd_isfinite(gain) && dd_gt(gain, kCFZero)) ? gain : kNegOne;
}

inline void cf_tg_atomic_add_f32(threadgroup atomic_uint* addr, float val) {
  if (val == 0.0f) return;
  uint expected = atomic_load_explicit(addr, memory_order_relaxed);
  while (!atomic_compare_exchange_weak_explicit(
             addr, &expected, as_type<uint>(as_type<float>(expected) + val),
             memory_order_relaxed, memory_order_relaxed)) {}
}

// Lock-free exact 64-bit signed two's-complement atomic add using (lo, hi) atomic_uint pairs.
inline void cf_tg_atomic_add_i64(threadgroup atomic_uint* lo_addr,
                                 threadgroup atomic_uint* hi_addr,
                                 long val) {
  if (val == 0L) return;
  ulong u = as_type<ulong>(val);
  uint v_lo = uint(u);
  uint v_hi = uint(u >> 32);
  uint old_lo = atomic_fetch_add_explicit(lo_addr, v_lo, memory_order_relaxed);
  uint carry = (uint(old_lo + v_lo) < old_lo) ? 1u : 0u;
  atomic_fetch_add_explicit(hi_addr, v_hi + carry, memory_order_relaxed);
}

inline long cf_dd_to_i64_scaled(float2 v, float scale) {
  return long(rint(v.x * scale)) + long(rint(v.y * scale));
}

inline float2 cf_i64_to_dd(threadgroup atomic_uint* lo_addr,
                           threadgroup atomic_uint* hi_addr,
                           int shift) {
  uint lo = atomic_load_explicit(lo_addr, memory_order_relaxed);
  uint hi = atomic_load_explicit(hi_addr, memory_order_relaxed);
  long v = as_type<long>((ulong(hi) << 32) | ulong(lo));
  if (v == 0L) return kCFZero;
  float fhi = float(v);
  long rem = v - long(fhi);
  float flo = float(rem);
  float2 q = dd_quick_two_sum(fhi, flo);
  return float2(ldexp(q.x, shift), ldexp(q.y, shift));
}

inline float2 cf_simd_inclusive_scan_dd(float2 val, uint lane) {
  for (uint off = 1u; off < 32u; off <<= 1) {
    float ox = simd_shuffle_up(val.x, off);
    float oy = simd_shuffle_up(val.y, off);
    if (lane >= off) val = dd_add(val, float2(ox, oy));
  }
  return val;
}

inline float2 cf_tg_inclusive_scan_256_dd(float2 val, uint tid, threadgroup float2* warp_sums) {
  uint lane = tid & 31u;
  uint warp = tid >> 5;
  float2 s = cf_simd_inclusive_scan_dd(val, lane);
  if (lane == 31u) warp_sums[warp] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp == 0u) {
    float2 wv = (lane < 8u) ? warp_sums[lane] : kCFZero;
    float2 ws = cf_simd_inclusive_scan_dd(wv, lane);
    if (lane < 8u) warp_sums[lane] = ws;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float2 add = (warp > 0u) ? warp_sums[warp - 1u] : kCFZero;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return dd_add(s, add);
}

inline float2 cf_load_cnt_or_i64(threadgroup atomic_uint* lo_addr,
                                 threadgroup atomic_uint* hi_addr,
                                 bool unweighted,
                                 int shift) {
  if (unweighted) {
    uint raw = atomic_load_explicit(lo_addr, memory_order_relaxed);
    float fhi = float(raw);
    long rem = long(raw) - long(fhi);
    return dd_quick_two_sum(fhi, float(rem));
  }
  return cf_i64_to_dd(lo_addr, hi_addr, shift);
}

// Fused 256-thread histogram (single coalesced float4 row fetch, 10 KB threadgroup memory:
// lock-free uint counts when unweighted, lock-free 64-bit fixed-point s1/st/sw/sww when weighted/GRF)
// + double-double prefix-sum + consistent histogram totals + double-double ScoreSplit + argmax reduction.
kernel void cf_build_hist_and_split_metal(
    device const uchar* binned_cols [[buffer(0)]],
    device const float4* row_data [[buffer(1)]],
    device const int* struct_rows [[buffer(2)]],
    device const MetalCFParentInfo* parents [[buffer(3)]],
    device const MetalCFHistJob* jobs [[buffer(4)]],
    device MetalCFSplitOut* out_splits [[buffer(5)]],
    constant MetalCFFitParams& p [[buffer(6)]],
    uint job_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  if (job_id >= p.num_jobs) return;
  MetalCFHistJob jb = jobs[job_id];
  const int nbins = jb.nbins;
  if (nbins < 1 || jb.row_end <= jb.row_start) {
    if (tid == 0u) {
      out_splits[job_id] = {float2(-1.0f, 0.0f), -1, -1, 1u, 0u, 0u, 0u};
    }
    return;
  }

  threadgroup atomic_uint tg_s1_lo[256], tg_s1_hi[256];
  threadgroup atomic_uint tg_sy[256];
  threadgroup atomic_uint tg_swy[256];
  threadgroup atomic_uint tg_st_lo[256], tg_st_hi[256];
  threadgroup atomic_uint tg_sw_lo[256], tg_sw_hi[256];
  threadgroup atomic_uint tg_sww_lo[256], tg_sww_hi[256];
  threadgroup float2 warp_buf[8];
  threadgroup float2 tg_tot[6];

  const bool unweighted = (p.has_weight == 0u);
  const bool is_grf = (p.criterion == 0);
  const bool has_arm = (p.has_arm != 0u);

  atomic_store_explicit(&tg_s1_lo[tid], 0u, memory_order_relaxed);
  if (!unweighted) {
    atomic_store_explicit(&tg_s1_hi[tid], 0u, memory_order_relaxed);
  }
  atomic_store_explicit(&tg_sy[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&tg_swy[tid], 0u, memory_order_relaxed);
  if (has_arm) {
    atomic_store_explicit(&tg_st_lo[tid], 0u, memory_order_relaxed);
    if (!unweighted) {
      atomic_store_explicit(&tg_st_hi[tid], 0u, memory_order_relaxed);
    }
  }
  if (is_grf) {
    atomic_store_explicit(&tg_sw_lo[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sw_hi[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sww_lo[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sww_hi[tid], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const uchar* col = binned_cols + ulong(jb.feat) * ulong(p.nrow);
  const float sc_sw = ldexp(1.0f, p.exp_sw);
  const float sc_sww = ldexp(1.0f, p.exp_sww);
  const float sc_s1 = ldexp(1.0f, p.exp_s1);
  const float sc_st = ldexp(1.0f, p.exp_st);
  for (uint idx = jb.row_start + tid; idx < jb.row_end; idx += 256u) {
    int r = struct_rows[idx];
    uint b = uint(col[r]);
    float4 d = row_data[r];  // x=W, y=Y, z=wi, w=arm
    float W = d.x;
    float Y = d.y;
    float wi = d.z;
    if (unweighted) {
      atomic_fetch_add_explicit(&tg_s1_lo[b], 1u, memory_order_relaxed);
      cf_tg_atomic_add_f32(&tg_sy[b], Y);
      cf_tg_atomic_add_f32(&tg_swy[b], W * Y);
      if (has_arm && d.w != 0.0f) {
        atomic_fetch_add_explicit(&tg_st_lo[b], 1u, memory_order_relaxed);
      }
      if (is_grf) {
        float2 ww = dd_two_prod(W, W);
        cf_tg_atomic_add_i64(&tg_sw_lo[b], &tg_sw_hi[b], long(rint(W * sc_sw)));
        cf_tg_atomic_add_i64(&tg_sww_lo[b], &tg_sww_hi[b], cf_dd_to_i64_scaled(ww, sc_sww));
      }
    } else {
      cf_tg_atomic_add_i64(&tg_s1_lo[b], &tg_s1_hi[b], long(rint(wi * sc_s1)));
      cf_tg_atomic_add_f32(&tg_sy[b], wi * Y);
      cf_tg_atomic_add_f32(&tg_swy[b], wi * W * Y);
      if (has_arm && d.w != 0.0f) {
        cf_tg_atomic_add_i64(&tg_st_lo[b], &tg_st_hi[b], long(rint(wi * sc_st)));
      }
      if (is_grf) {
        float2 wW = dd_two_prod(wi, W);
        float2 wWW = dd_mul(wW, float2(W, 0.0f));
        cf_tg_atomic_add_i64(&tg_sw_lo[b], &tg_sw_hi[b], cf_dd_to_i64_scaled(wW, sc_sw));
        cf_tg_atomic_add_i64(&tg_sww_lo[b], &tg_sww_hi[b], cf_dd_to_i64_scaled(wWW, sc_sww));
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float2 miss_s1 = cf_load_cnt_or_i64(&tg_s1_lo[255u], &tg_s1_hi[255u], unweighted, -p.exp_s1);
  float2 miss_sy = float2(as_type<float>(atomic_load_explicit(&tg_sy[255u], memory_order_relaxed)), 0.0f);
  float2 miss_swy = float2(as_type<float>(atomic_load_explicit(&tg_swy[255u], memory_order_relaxed)), 0.0f);
  float2 miss_st = has_arm ? cf_load_cnt_or_i64(&tg_st_lo[255u], &tg_st_hi[255u], unweighted, -p.exp_st) : kCFZero;
  float2 miss_sw = is_grf ? cf_i64_to_dd(&tg_sw_lo[255u], &tg_sw_hi[255u], -p.exp_sw) : kCFZero;
  float2 miss_sww = is_grf ? cf_i64_to_dd(&tg_sww_lo[255u], &tg_sww_hi[255u], -p.exp_sww) : kCFZero;

  // Include all finite bins [0, nbins) in the prefix scan so bin (nbins - 1) yields exact
  // consistent histogram totals across all finite + missing rows (zero float32/float64 mismatch on right child).
  bool in_finite = (int(tid) < nbins);
  bool in_split = (int(tid) < nbins - 1);
  float2 b_s1 = in_finite ? cf_load_cnt_or_i64(&tg_s1_lo[tid], &tg_s1_hi[tid], unweighted, -p.exp_s1) : kCFZero;
  float2 b_sy = in_finite ? float2(as_type<float>(atomic_load_explicit(&tg_sy[tid], memory_order_relaxed)), 0.0f) : kCFZero;
  float2 b_swy = in_finite ? float2(as_type<float>(atomic_load_explicit(&tg_swy[tid], memory_order_relaxed)), 0.0f) : kCFZero;
  float2 b_st = (in_finite && has_arm) ? cf_load_cnt_or_i64(&tg_st_lo[tid], &tg_st_hi[tid], unweighted, -p.exp_st) : kCFZero;
  float2 b_sw = (in_finite && is_grf) ? cf_i64_to_dd(&tg_sw_lo[tid], &tg_sw_hi[tid], -p.exp_sw) : kCFZero;
  float2 b_sww = (in_finite && is_grf) ? cf_i64_to_dd(&tg_sww_lo[tid], &tg_sww_hi[tid], -p.exp_sww) : kCFZero;

  float2 p_s1 = cf_tg_inclusive_scan_256_dd(b_s1, tid, warp_buf);
  float2 p_sy = cf_tg_inclusive_scan_256_dd(b_sy, tid, warp_buf);
  float2 p_swy = cf_tg_inclusive_scan_256_dd(b_swy, tid, warp_buf);
  float2 p_st = has_arm ? cf_tg_inclusive_scan_256_dd(b_st, tid, warp_buf) : kCFZero;
  float2 p_sw = is_grf ? cf_tg_inclusive_scan_256_dd(b_sw, tid, warp_buf) : kCFZero;
  float2 p_sww = is_grf ? cf_tg_inclusive_scan_256_dd(b_sww, tid, warp_buf) : kCFZero;

  if (int(tid) == nbins - 1) {
    tg_tot[0] = dd_add(p_s1, miss_s1);
    tg_tot[1] = dd_add(p_sw, miss_sw);
    tg_tot[2] = dd_add(p_sy, miss_sy);
    tg_tot[3] = dd_add(p_sww, miss_sww);
    tg_tot[4] = dd_add(p_swy, miss_swy);
    tg_tot[5] = dd_add(p_st, miss_st);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float2 tot_s1 = tg_tot[0];
  float2 tot_sw = tg_tot[1];
  float2 tot_sy = tg_tot[2];
  float2 tot_sww = tg_tot[3];
  float2 tot_swy = tg_tot[4];
  float2 tot_st = tg_tot[5];

  MetalCFParentInfo par = parents[jb.parent_idx];
  float2 best_g = float2(-1.0f, 0.0f);
  int best_b = -1;
  uint best_dl = 0u;

  if (in_split) {
    float2 g0 = cf_score_split_dd(par, tot_s1, tot_sw, tot_sy, tot_sww, tot_swy, tot_st,
                                  p_s1, p_sw, p_sy, p_sww, p_swy, p_st, p);
    if (dd_gt(g0, best_g)) {
      best_g = g0;
      best_b = int(tid);
      best_dl = 0u;
    }
    if (dd_gt(miss_s1, kCFZero)) {
      float2 g1 = cf_score_split_dd(par, tot_s1, tot_sw, tot_sy, tot_sww, tot_swy, tot_st,
                                    dd_add(p_s1, miss_s1), dd_add(p_sw, miss_sw),
                                    dd_add(p_sy, miss_sy), dd_add(p_sww, miss_sww),
                                    dd_add(p_swy, miss_swy), dd_add(p_st, miss_st), p);
      if (dd_gt(g1, best_g)) {
        best_g = g1;
        best_b = int(tid);
        best_dl = 1u;
      }
    }
  } else if (int(tid) == nbins - 1 && dd_gt(miss_s1, kCFZero)) {
    float2 gm = cf_score_split_dd(par, tot_s1, tot_sw, tot_sy, tot_sww, tot_swy, tot_st,
                                  p_s1, p_sw, p_sy, p_sww, p_swy, p_st, p);
    if (dd_gt(gm, best_g)) {
      best_g = gm;
      best_b = nbins - 1;
      best_dl = 0u;
    }
  }

  // SIMD-group + 8-warp reduction to find winning split bin.
  uint lane = tid & 31u;
  uint warp = tid >> 5;
  for (uint off = 16u; off > 0u; off >>= 1) {
    float ogx = simd_shuffle_down(best_g.x, off);
    float ogy = simd_shuffle_down(best_g.y, off);
    float2 og = float2(ogx, ogy);
    int ob = simd_shuffle_down(best_b, off);
    uint odl = simd_shuffle_down(best_dl, off);
    bool b_wins = dd_gt(og, best_g) ||
                  (dd_gt(og, kCFZero) && dd_eq(og, best_g) && (ob < best_b || (ob == best_b && odl < best_dl)));
    if (b_wins) {
      best_g = og; best_b = ob; best_dl = odl;
    }
  }

  threadgroup MetalCFSplitOut tg_win[8];
  if (lane == 0u) {
    tg_win[warp] = {best_g, dd_gt(best_g, kCFZero) ? jb.feat : -1, best_b, best_dl, 0u, 0u, 0u};
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    MetalCFSplitOut win = tg_win[0];
    for (uint w = 1u; w < 8u; ++w) {
      MetalCFSplitOut c = tg_win[w];
      bool c_wins = dd_gt(c.gain, win.gain) ||
                    (dd_gt(c.gain, kCFZero) && dd_eq(c.gain, win.gain) &&
                     (c.bin < win.bin || (c.bin == win.bin && c.def_left < win.def_left)));
      if (c_wins) win = c;
    }
    out_splits[job_id] = win;
  }
}

// 2D kernel: one thread per (tree, row) computes global leaf node index.
kernel void cf_traverse_leaf_idx_metal(
    device const float* data [[buffer(0)]],
    device const int* tree_offsets [[buffer(1)]],
    device const MetalCFPredNode* nodes [[buffer(2)]],
    device uint* out_leaf_idx [[buffer(3)]],
    constant MetalCFPredParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint t = gid.x;
  uint r = gid.y;
  if (t >= p.num_trees || r >= p.nrow) return;
  device const float* row = data + ulong(r) * ulong(p.ncol);
  int off = tree_offsets[t];
  int u = 0;
  while (true) {
    MetalCFPredNode node = nodes[off + u];
    if (node.feature < 0) break;
    float xv = row[node.feature];
    bool go_left = isnan(xv) ? (node.default_left != 0u) : (xv <= node.threshold);
    u = go_left ? node.left : node.right;
  }
  out_leaf_idx[ulong(r) * ulong(p.num_trees) + ulong(t)] = uint(off + u);
}
)MSL";

inline void SplitDoubleToF2CF(double d, float* hi, float* lo) {
  const float h = static_cast<float>(d);
  const float l = static_cast<float>(d - static_cast<double>(h));
  *hi = h;
  *lo = l;
}

inline int32_t ComputeQuantExpCF(double sum_abs) {
  if (!(sum_abs > 0.0) || !std::isfinite(sum_abs)) return 0;
  int e_sum = 0;
  std::frexp(sum_abs, &e_sum);  // sum_abs in [2^(e_sum-1), 2^e_sum)
  int32_t exp_k = 60 - e_sum;
  return std::max<int32_t>(-120, std::min<int32_t>(120, exp_k));
}

inline void CheckCFCmd(id<MTLCommandBuffer> cmd, const char* ctx) {
  if (cmd.status != MTLCommandBufferStatusCompleted) {
    const char* err_msg = (cmd.error != nil && cmd.error.localizedDescription != nil)
                              ? [cmd.error.localizedDescription UTF8String]
                              : "unknown Metal execution error";
    Log::Fatal("%s: Metal command buffer failed: %s", ctx, err_msg);
  }
}

id<MTLBuffer> UploadPrivateCFBuffer(id<MTLDevice> dev, id<MTLCommandQueue> queue,
                                    const void* src, size_t bytes, const char* label) {
  const size_t alloc_bytes = std::max<size_t>(16, bytes);
  id<MTLBuffer> stage = [dev newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
  id<MTLBuffer> priv = [dev newBufferWithLength:alloc_bytes options:MTLResourceStorageModePrivate];
  if (stage == nil || priv == nil) {
    Log::Fatal("CausalForest Metal: failed to allocate %zu-byte buffer for %s.", alloc_bytes, label);
  }
  if (bytes > 0 && src != nullptr) {
    std::memcpy([stage contents], src, bytes);
  }
  if (alloc_bytes > bytes) {
    std::memset(static_cast<char*>([stage contents]) + bytes, 0, alloc_bytes - bytes);
  }
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
  [blit copyFromBuffer:stage sourceOffset:0 toBuffer:priv destinationOffset:0 size:alloc_bytes];
  [blit endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  CheckCFCmd(cb, label);
  return priv;
}

id<MTLBuffer> TryWrapPageAlignedNoCopyCF(id<MTLDevice> dev, const void* ptr, size_t bytes, size_t max_buf_len) {
  if (ptr == nullptr || bytes == 0) return nil;
  const size_t page_size = static_cast<size_t>(getpagesize());
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  if ((addr & (page_size - 1)) != 0) return nil;
  const size_t aligned_bytes = (bytes + page_size - 1) & ~(page_size - 1);
  if (aligned_bytes == 0 || aligned_bytes > max_buf_len) return nil;
  return [dev newBufferWithBytesNoCopy:const_cast<void*>(ptr)
                                length:aligned_bytes
                               options:MTLResourceStorageModeShared
                           deallocator:nil];
}

void EnsureSharedCFBuf(id<MTLDevice> dev, id<MTLBuffer> __strong* buf, size_t* cap, size_t need, const char* label) {
  const size_t req = std::max<size_t>(16, need);
  if (*buf != nil && *cap >= req) return;
  const size_t grow = std::max<size_t>(req, (*cap) + ((*cap) >> 1));
  *buf = [dev newBufferWithLength:grow options:MTLResourceStorageModeShared];
  if (*buf == nil) {
    Log::Fatal("CausalForest Metal: failed to allocate %zu-byte staging buffer for %s.", grow, label);
  }
  *cap = grow;
}

}  // namespace

struct MetalDeviceCausalForest {
  id<MTLBuffer> tree_offsets_buf = nil;
  id<MTLBuffer> nodes_buf = nil;

  std::mutex scratch_mutex;
  id<MTLBuffer> pred_in_buf = nil;
  size_t pred_in_cap = 0;
  id<MTLBuffer> pred_leaf_buf = nil;
  size_t pred_leaf_cap = 0;
};

void MetalDeviceCausalForestDeleter::operator()(MetalDeviceCausalForest* ptr) const noexcept {
  delete ptr;
}

void UploadCausalForestMetal(const CausalForestModel& model) {
  std::lock_guard<std::mutex> lock(model.sync_mutex);
  if (model.metal_forest != nullptr) return;
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("CausalForest Metal backend requested, but no Metal GPU device is available.");
  }
  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    auto mf = std::unique_ptr<MetalDeviceCausalForest, MetalDeviceCausalForestDeleter>(
        new MetalDeviceCausalForest());
    const size_t n_nodes = model.node_feature.size();
    mf->tree_offsets_buf = UploadPrivateCFBuffer(
        dev, queue, model.tree_node_offsets.data(), model.tree_node_offsets.size() * sizeof(int32_t), "CF offsets");
    std::vector<MetalCFPredNode> host_nodes(std::max<size_t>(1, n_nodes));
    for (size_t i = 0; i < n_nodes; ++i) {
      host_nodes[i].feature = model.node_feature[i];
      host_nodes[i].left = model.node_left[i];
      host_nodes[i].right = model.node_right[i];
      host_nodes[i].default_left = static_cast<uint32_t>(model.node_default_left[i]);
      host_nodes[i].threshold = model.node_threshold[i];
      host_nodes[i].pad0 = 0.0f;
      host_nodes[i].pad1 = 0.0f;
      host_nodes[i].pad2 = 0.0f;
    }
    mf->nodes_buf = UploadPrivateCFBuffer(
        dev, queue, host_nodes.data(), host_nodes.size() * sizeof(MetalCFPredNode), "CF nodes");
    model.metal_forest = std::move(mf);
  }
}

void FitCausalForestMetal(const CausalBinnedData& binned,
                          const double* y_centered,
                          const double* w_centered,
                          const double* sample_weight,
                          const uint8_t* arm,
                          const CausalForestConfig& cfg,
                          bool is_binary_raw,
                          bool has_binary_arm,
                          double var_w_tol,
                          CausalForestModel* model) {
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("FitCausalForestMetal: Metal device is not available.");
  }

  const int32_t T = cfg.num_trees;
  const int32_t nrow = binned.nrow;
  const int32_t ncol = binned.ncol;
  const int32_t eff_max_leaves = cfg.max_leaves;
  [[maybe_unused]] const int32_t nthreads = (cfg.num_threads > 0) ? cfg.num_threads : std::max(1, OMP_NUM_THREADS());

  const uint32_t key_lo = static_cast<uint32_t>(cfg.seed & 0xffffffffULL);
  const uint32_t key_hi = static_cast<uint32_t>(cfg.seed >> 32);
  const bool use_half_sample =
      (cfg.ci_group_size >= 2 && static_cast<int64_t>(T) >= 2LL * static_cast<int64_t>(cfg.ci_group_size));
  const double eff_sub_prob = use_half_sample
                                  ? std::min(1.0, 2.0 * cfg.subsample_fraction)
                                  : cfg.subsample_fraction;
  const uint64_t sub_thresh = (eff_sub_prob >= 1.0)
                                  ? (1ULL << 32)
                                  : static_cast<uint64_t>(eff_sub_prob * 4294967296.0);
  const uint64_t est_thresh = static_cast<uint64_t>(cfg.honest_fraction * 4294967296.0);
  const int32_t mtry = std::max<int32_t>(
      1, std::min<int32_t>(ncol, static_cast<int32_t>(std::lround(cfg.colsample_fraction * ncol))));

  struct TreeBuild {
    std::vector<int32_t> struct_rows;
    std::vector<int32_t> est_rows;
    std::vector<int32_t> tmp_rows;
    std::vector<int32_t> feature;
    std::vector<int32_t> left;
    std::vector<int32_t> right;
    std::vector<int32_t> parent;
    std::vector<int32_t> split_bin;
    std::vector<float> threshold;
    std::vector<uint8_t> default_left;
    std::vector<double> leaf_tau;
    std::vector<double> leaf_mean_w;
    std::vector<double> leaf_mean_y;
    std::vector<double> leaf_mean_ww;
    std::vector<double> leaf_mean_wy;
    std::vector<double> leaf_weight;
    std::vector<double> feat_imp;
    std::vector<CausalMath::BinStats> node_struct_stats;
    std::vector<int32_t> node_start;
    std::vector<int32_t> node_end;
    std::vector<int32_t> active_nodes;
    std::vector<int32_t> feat_pool;
    uint32_t col_step = 0u;
    int32_t num_leaves = 1;

    int32_t PushLeaf(int32_t par) {
      const int32_t id = static_cast<int32_t>(feature.size());
      feature.push_back(-1);
      left.push_back(-1);
      right.push_back(-1);
      parent.push_back(par);
      split_bin.push_back(-1);
      threshold.push_back(0.0f);
      default_left.push_back(1u);
      return id;
    }
  };

  std::vector<TreeBuild> trees(static_cast<size_t>(T));
  {
    OMP_INIT_EX();
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int32_t t = 0; t < T; ++t) {
      OMP_LOOP_EX_BEGIN();
      auto& tb = trees[static_cast<size_t>(t)];
      tb.struct_rows.reserve(static_cast<size_t>(nrow));
      if (cfg.honest != 0) tb.est_rows.reserve(static_cast<size_t>(nrow));
      const uint32_t group_id = use_half_sample ? static_cast<uint32_t>(t / cfg.ci_group_size) : 0u;

      CausalMath::BinStats root_stats;
      for (int32_t r = 0; r < nrow; ++r) {
        const double wi = (sample_weight != nullptr) ? sample_weight[r] : 1.0;
        if (!(wi > 0.0)) continue;
        if (use_half_sample) {
          const uint32_t hh = CausalMath::CFPhiloxU32(key_lo, key_hi, group_id,
                                                      static_cast<uint32_t>(r), 0u, kDomainHalfSampleM);
          if ((hh & 1u) != 0u) continue;
        }
        if (sub_thresh < (1ULL << 32)) {
          const uint32_t hs = CausalMath::CFPhiloxU32(key_lo, key_hi, static_cast<uint32_t>(t),
                                                      static_cast<uint32_t>(r), 0u, kDomainSubsampleM);
          if (static_cast<uint64_t>(hs) >= sub_thresh) continue;
        }
        if (cfg.honest != 0) {
          const uint32_t he = CausalMath::CFPhiloxU32(key_lo, key_hi, static_cast<uint32_t>(t),
                                                      static_cast<uint32_t>(r), 0u, kDomainHonestM);
          if (static_cast<uint64_t>(he) < est_thresh) {
            tb.est_rows.push_back(r);
            continue;
          }
        }
        tb.struct_rows.push_back(r);
        const double W = w_centered[r];
        const double Y = y_centered[r];
        const double A = (arm != nullptr) ? static_cast<double>(arm[r]) : 0.0;
        root_stats.s1 += wi;
        root_stats.sw += wi * W;
        root_stats.sy += wi * Y;
        root_stats.sww += wi * W * W;
        root_stats.swy += wi * W * Y;
        root_stats.st += wi * A;
      }

      tb.tmp_rows.resize(tb.struct_rows.size());
      tb.feat_imp.assign(static_cast<size_t>(ncol), 0.0);
      tb.feat_pool.resize(static_cast<size_t>(ncol));
      std::iota(tb.feat_pool.begin(), tb.feat_pool.end(), 0);
      tb.PushLeaf(-1);
      tb.node_struct_stats.push_back(root_stats);
      tb.node_start.push_back(0);
      tb.node_end.push_back(static_cast<int32_t>(tb.struct_rows.size()));
      tb.active_nodes = {0};
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    id<MTLComputePipelineState> pso_fused = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("causal_forest", kCFMetalShaderSource, "cf_build_hist_and_split_metal");

    // Pack (W, Y, wi, arm) into a single coalesced 16-byte float4 per row and compute exact
    // power-of-2 scales for lock-free 64-bit s1/st/sw/sww accumulation.
    double sum_abs_s1 = 0.0;
    double sum_abs_st = 0.0;
    double sum_abs_sw = 0.0;
    double sum_abs_sww = 0.0;
    std::vector<float> row_f4(static_cast<size_t>(nrow) * 4u, 0.0f);
    for (int32_t r = 0; r < nrow; ++r) {
      const double wi = (sample_weight != nullptr) ? sample_weight[r] : 1.0;
      const double W = w_centered[r];
      const double Y = y_centered[r];
      const float wf = static_cast<float>(W);
      const float yf = static_cast<float>(Y);
      const float swf = static_cast<float>(wi);
      const float af = (arm != nullptr && arm[r] != 0u) ? 1.0f : 0.0f;
      row_f4[static_cast<size_t>(r) * 4u + 0u] = wf;
      row_f4[static_cast<size_t>(r) * 4u + 1u] = yf;
      row_f4[static_cast<size_t>(r) * 4u + 2u] = swf;
      row_f4[static_cast<size_t>(r) * 4u + 3u] = af;
      sum_abs_s1 += std::fabs(static_cast<double>(swf));
      if (af != 0.0f) sum_abs_st += std::fabs(static_cast<double>(swf));
      sum_abs_sw += std::fabs(static_cast<double>(swf) * static_cast<double>(wf));
      sum_abs_sww += std::fabs(static_cast<double>(swf) * static_cast<double>(wf) * static_cast<double>(wf));
    }
    const int32_t exp_s1 = ComputeQuantExpCF(sum_abs_s1);
    const int32_t exp_st = ComputeQuantExpCF(sum_abs_st);
    const int32_t exp_sw = ComputeQuantExpCF(sum_abs_sw);
    const int32_t exp_sww = ComputeQuantExpCF(sum_abs_sww);

    id<MTLBuffer> bins_buf = UploadPrivateCFBuffer(
        dev, queue, binned.binned_cols.data(), binned.binned_cols.size(), "CF bins");
    id<MTLBuffer> row_data_buf = UploadPrivateCFBuffer(
        dev, queue, row_f4.data(), row_f4.size() * sizeof(float), "CF row_data");

    // Reusable persistent Metal staging buffers across depth levels & tree batches.
    id<MTLBuffer> rows_buf = nil;
    size_t rows_cap = 0;
    id<MTLBuffer> parents_buf = nil;
    size_t parents_cap = 0;
    id<MTLBuffer> jobs_buf = nil;
    size_t jobs_cap = 0;
    id<MTLBuffer> out_buf = nil;
    size_t out_cap = 0;

    const size_t max_buf_bytes = std::min<size_t>(256ULL << 20, ctx.MaxBufferLength() / 4);
    constexpr size_t kMaxJobsPerDispatch = 16384u;
    constexpr uint64_t kMaxWorkPerDispatch = 250000000ULL;

    struct NodeJobRange {
      int32_t node_id;
      CausalMath::ParentSplitInfo pinfo;
      uint32_t job_begin;
      uint32_t job_end;
    };
    struct SplitProposal {
      int32_t node_id = -1;
      int32_t best_feat = -1;
      int32_t best_bin = -1;
      uint8_t best_def_left = 1u;
      double best_gain = -1.0;
    };
    struct TreeDepthPrep {
      std::vector<int32_t> rows;
      std::vector<MetalCFParentInfo> parents;
      std::vector<MetalCFHistJob> jobs;
      std::vector<NodeJobRange> ranges;
    };
    std::vector<TreeDepthPrep> preps(static_cast<size_t>(T));
    std::vector<size_t> row_off(static_cast<size_t>(T) + 1, 0);
    std::vector<size_t> par_off(static_cast<size_t>(T) + 1, 0);
    std::vector<size_t> job_off(static_cast<size_t>(T) + 1, 0);

    for (int32_t depth = 0; depth < cfg.max_depth; ++depth) {
      // 1. Parallel per-tree job prep across all CPU cores.
      {
      OMP_INIT_EX();
      #pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
      for (int32_t t = 0; t < T; ++t) {
        OMP_LOOP_EX_BEGIN();
        auto& tb = trees[static_cast<size_t>(t)];
        auto& pr = preps[static_cast<size_t>(t)];
        pr.rows.clear();
        pr.parents.clear();
        pr.jobs.clear();
        pr.ranges.clear();
        if (tb.active_nodes.empty() || tb.num_leaves >= eff_max_leaves) continue;

        for (int32_t node_id : tb.active_nodes) {
          const CausalMath::ParentSplitInfo pinfo = CausalMath::PrepareParent(
              tb.node_struct_stats[static_cast<size_t>(node_id)],
              cfg.criterion, has_binary_arm, var_w_tol,
              static_cast<double>(cfg.min_samples_leaf),
              static_cast<double>(cfg.min_treatment_leaf));
          if (!pinfo.splittable) continue;

          for (int32_t k = 0; k < mtry; ++k) {
            const uint32_t j = k + CausalMath::CFPhiloxBounded(
                                       key_lo, key_hi, static_cast<uint32_t>(t),
                                       &tb.col_step, kDomainColSampleM, static_cast<uint32_t>(ncol - k));
            std::swap(tb.feat_pool[static_cast<size_t>(k)], tb.feat_pool[static_cast<size_t>(j)]);
          }

          const int32_t rb = tb.node_start[static_cast<size_t>(node_id)];
          const int32_t re = tb.node_end[static_cast<size_t>(node_id)];
          const uint32_t base_r = static_cast<uint32_t>(pr.rows.size());
          pr.rows.insert(pr.rows.end(), tb.struct_rows.begin() + rb, tb.struct_rows.begin() + re);
          const uint32_t end_r = static_cast<uint32_t>(pr.rows.size());

          const uint32_t local_pidx = static_cast<uint32_t>(pr.parents.size());
          const double min_cw = std::max(cfg.alpha_imbalance * pinfo.total.s1,
                                         static_cast<double>(cfg.min_samples_leaf));
          const double min_cv = cfg.alpha_imbalance * pinfo.var_w;
          MetalCFParentInfo mp{};
          SplitDoubleToF2CF(pinfo.total.s1, &mp.s1_hi, &mp.s1_lo);
          SplitDoubleToF2CF(pinfo.total.sw, &mp.sw_hi, &mp.sw_lo);
          SplitDoubleToF2CF(pinfo.total.sy, &mp.sy_hi, &mp.sy_lo);
          SplitDoubleToF2CF(pinfo.total.sww, &mp.sww_hi, &mp.sww_lo);
          SplitDoubleToF2CF(pinfo.total.swy, &mp.swy_hi, &mp.swy_lo);
          SplitDoubleToF2CF(pinfo.total.st, &mp.st_hi, &mp.st_lo);
          SplitDoubleToF2CF(pinfo.mean_w, &mp.mean_w_hi, &mp.mean_w_lo);
          SplitDoubleToF2CF(pinfo.mean_y, &mp.mean_y_hi, &mp.mean_y_lo);
          SplitDoubleToF2CF(pinfo.var_w, &mp.var_w_hi, &mp.var_w_lo);
          SplitDoubleToF2CF(pinfo.tau_p, &mp.tau_p_hi, &mp.tau_p_lo);
          SplitDoubleToF2CF(pinfo.parent_div, &mp.parent_div_hi, &mp.parent_div_lo);
          SplitDoubleToF2CF(min_cw, &mp.min_child_w_hi, &mp.min_child_w_lo);
          SplitDoubleToF2CF(min_cv, &mp.min_child_var_hi, &mp.min_child_var_lo);
          pr.parents.push_back(mp);

          const uint32_t jb = static_cast<uint32_t>(pr.jobs.size());
          for (int32_t fi = 0; fi < mtry; ++fi) {
            const int32_t f = tb.feat_pool[static_cast<size_t>(fi)];
            pr.jobs.push_back({base_r, end_r, f, binned.feat_bin_counts[static_cast<size_t>(f)],
                               local_pidx, 0u, 0u, 0u});
          }
          pr.ranges.push_back({node_id, pinfo, jb, static_cast<uint32_t>(pr.jobs.size())});
        }
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
      }

      // 2. Check if any jobs exist across all trees.
      size_t level_total_jobs = 0;
      for (int32_t t = 0; t < T; ++t) {
        level_total_jobs += preps[static_cast<size_t>(t)].jobs.size();
      }
      if (level_total_jobs == 0) break;

      // 3. Process trees in bounded memory batches (<= max_buf_bytes & uint32 limits) and
      //    dispatch GPU work in bounded job slices (<= 16384 jobs & <= 250M row visits).
      int32_t t_beg = 0;
      while (t_beg < T) {
        int32_t t_end = t_beg;
        size_t b_rows = 0, b_pars = 0, b_jobs = 0;
        while (t_end < T) {
          const auto& pr = preps[static_cast<size_t>(t_end)];
          const size_t nr = b_rows + pr.rows.size();
          const size_t np = b_pars + pr.parents.size();
          const size_t nj = b_jobs + pr.jobs.size();
          const bool fits =
              (nr <= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) &&
              (np <= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) &&
              (nj <= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) &&
              (nr * sizeof(int32_t) <= max_buf_bytes) &&
              (np * sizeof(MetalCFParentInfo) <= max_buf_bytes) &&
              (nj * sizeof(MetalCFHistJob) <= max_buf_bytes) &&
              (nj * sizeof(MetalCFSplitOut) <= max_buf_bytes);
          if (t_end > t_beg && !fits) break;
          b_rows = nr;
          b_pars = np;
          b_jobs = nj;
          ++t_end;
        }
        if (b_jobs == 0) {
          for (int32_t t = t_beg; t < t_end; ++t) {
            trees[static_cast<size_t>(t)].active_nodes.clear();
          }
          t_beg = t_end;
          continue;
        }
        if (b_rows > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
            b_pars > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
            b_jobs > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
            b_rows * sizeof(int32_t) > ctx.MaxBufferLength() ||
            b_jobs * sizeof(MetalCFHistJob) > ctx.MaxBufferLength()) {
          Log::Fatal("FitCausalForestMetal: single-tree active batch exceeds Metal buffer capacity.");
        }

        row_off[static_cast<size_t>(t_beg)] = 0;
        par_off[static_cast<size_t>(t_beg)] = 0;
        job_off[static_cast<size_t>(t_beg)] = 0;
        for (int32_t t = t_beg; t < t_end; ++t) {
          const auto& pr = preps[static_cast<size_t>(t)];
          row_off[static_cast<size_t>(t) + 1] = row_off[static_cast<size_t>(t)] + pr.rows.size();
          par_off[static_cast<size_t>(t) + 1] = par_off[static_cast<size_t>(t)] + pr.parents.size();
          job_off[static_cast<size_t>(t) + 1] = job_off[static_cast<size_t>(t)] + pr.jobs.size();
        }

        EnsureSharedCFBuf(dev, &rows_buf, &rows_cap, b_rows * sizeof(int32_t), "rows_buf");
        EnsureSharedCFBuf(dev, &parents_buf, &parents_cap, b_pars * sizeof(MetalCFParentInfo), "parents_buf");
        EnsureSharedCFBuf(dev, &jobs_buf, &jobs_cap, b_jobs * sizeof(MetalCFHistJob), "jobs_buf");
        EnsureSharedCFBuf(dev, &out_buf, &out_cap, b_jobs * sizeof(MetalCFSplitOut), "out_buf");

        auto* dst_rows = reinterpret_cast<int32_t*>([rows_buf contents]);
        auto* dst_pars = reinterpret_cast<MetalCFParentInfo*>([parents_buf contents]);
        auto* dst_jobs = reinterpret_cast<MetalCFHistJob*>([jobs_buf contents]);

        {
        OMP_INIT_EX();
        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int32_t t = t_beg; t < t_end; ++t) {
          OMP_LOOP_EX_BEGIN();
          const auto& pr = preps[static_cast<size_t>(t)];
          const uint32_t ro = static_cast<uint32_t>(row_off[static_cast<size_t>(t)]);
          const uint32_t po = static_cast<uint32_t>(par_off[static_cast<size_t>(t)]);
          const size_t jo = job_off[static_cast<size_t>(t)];
          if (!pr.rows.empty()) {
            std::memcpy(dst_rows + ro, pr.rows.data(), pr.rows.size() * sizeof(int32_t));
          }
          if (!pr.parents.empty()) {
            std::memcpy(dst_pars + po, pr.parents.data(), pr.parents.size() * sizeof(MetalCFParentInfo));
          }
          for (size_t k = 0; k < pr.jobs.size(); ++k) {
            MetalCFHistJob jb = pr.jobs[k];
            jb.row_start += ro;
            jb.row_end += ro;
            jb.parent_idx += po;
            dst_jobs[jo + k] = jb;
          }
          OMP_LOOP_EX_END();
        }
        OMP_THROW_EX();
        }

        // Dispatch bounded GPU slices to avoid command-buffer watchdog timeouts on huge forests.
        MetalCFFitParams fp{};
        fp.nrow = static_cast<uint32_t>(nrow);
        fp.has_weight = (sample_weight != nullptr) ? 1u : 0u;
        fp.has_arm = (arm != nullptr) ? 1u : 0u;
        fp.criterion = cfg.criterion;
        fp.has_binary_arm = has_binary_arm ? 1 : 0;
        fp.stabilize_splits = (cfg.stabilize_splits != 0) ? 1 : 0;
        fp.normalization_penalty = (cfg.normalization_penalty != 0) ? 1 : 0;
        fp.exp_sw = exp_sw;
        fp.exp_sww = exp_sww;
        fp.exp_s1 = exp_s1;
        fp.exp_st = exp_st;
        SplitDoubleToF2CF(var_w_tol, &fp.var_w_tol_hi, &fp.var_w_tol_lo);
        SplitDoubleToF2CF(static_cast<double>(cfg.min_treatment_leaf),
                          &fp.min_treatment_leaf_hi, &fp.min_treatment_leaf_lo);

        size_t j_beg = 0;
        while (j_beg < b_jobs) {
          size_t j_end = j_beg;
          uint64_t slice_work = 0;
          while (j_end < b_jobs && (j_end - j_beg) < kMaxJobsPerDispatch) {
            const uint64_t jw = static_cast<uint64_t>(dst_jobs[j_end].row_end - dst_jobs[j_end].row_start);
            if (j_end > j_beg && slice_work + jw > kMaxWorkPerDispatch) break;
            slice_work += jw;
            ++j_end;
          }
          const size_t slice_jobs = j_end - j_beg;
          fp.num_jobs = static_cast<uint32_t>(slice_jobs);
          @autoreleasepool {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso_fused];
            [enc setBuffer:bins_buf offset:0 atIndex:0];
            [enc setBuffer:row_data_buf offset:0 atIndex:1];
            [enc setBuffer:rows_buf offset:0 atIndex:2];
            [enc setBuffer:parents_buf offset:0 atIndex:3];
            [enc setBuffer:jobs_buf offset:j_beg * sizeof(MetalCFHistJob) atIndex:4];
            [enc setBuffer:out_buf offset:j_beg * sizeof(MetalCFSplitOut) atIndex:5];
            [enc setBytes:&fp length:sizeof(fp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(slice_jobs), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            CheckCFCmd(cmd, "FitCausalForestMetal");
          }
          j_beg = j_end;
        }

        const auto* split_out = reinterpret_cast<const MetalCFSplitOut*>([out_buf contents]);

        // Reduce winning feature per node + apply splits & partition rows in parallel across batch trees.
        {
        OMP_INIT_EX();
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
        for (int32_t t = t_beg; t < t_end; ++t) {
          OMP_LOOP_EX_BEGIN();
          auto& tb = trees[static_cast<size_t>(t)];
          const auto& pr = preps[static_cast<size_t>(t)];
          if (pr.ranges.empty()) {
            tb.active_nodes.clear();
            continue;
          }
          const size_t jo = job_off[static_cast<size_t>(t)];
          std::vector<SplitProposal> proposals;
          proposals.reserve(pr.ranges.size());
          for (const auto& nr : pr.ranges) {
            SplitProposal best;
            best.node_id = nr.node_id;
            for (uint32_t j = nr.job_begin; j < nr.job_end; ++j) {
              const auto& so = split_out[jo + j];
              if (so.feat < 0) continue;
              const double g = static_cast<double>(so.gain_hi) + static_cast<double>(so.gain_lo);
              if (!(g > 0.0)) continue;
              if (g > best.best_gain || (g == best.best_gain && so.feat < best.best_feat)) {
                best.best_gain = g;
                best.best_feat = so.feat;
                best.best_bin = so.bin;
                best.best_def_left = static_cast<uint8_t>(so.def_left);
              }
            }
            if (best.best_feat >= 0 && best.best_gain > 0.0) {
              proposals.push_back(best);
            }
          }
          if (proposals.empty()) {
            tb.active_nodes.clear();
            continue;
          }
          const int32_t budget = eff_max_leaves - tb.num_leaves;
          if (static_cast<int32_t>(proposals.size()) > budget) {
            std::stable_sort(proposals.begin(), proposals.end(),
                             [](const SplitProposal& a, const SplitProposal& b) {
                               if (a.best_gain != b.best_gain) return a.best_gain > b.best_gain;
                               return a.node_id < b.node_id;
                             });
            proposals.resize(static_cast<size_t>(budget));
          }

          std::vector<int32_t> next_active;
          next_active.reserve(proposals.size() * 2u);
          for (const auto& prop : proposals) {
            const int32_t u = prop.node_id;
            const int32_t f = prop.best_feat;
            const int32_t b = prop.best_bin;
            const uint8_t def_l = prop.best_def_left;
            const int32_t n_bins = binned.feat_bin_counts[static_cast<size_t>(f)];
            const int64_t edge_off = binned.feat_edge_offsets[static_cast<size_t>(f)];
            const float thr = (b < n_bins - 1) ? binned.feat_bin_edges[static_cast<size_t>(edge_off + b)]
                                               : std::numeric_limits<float>::max();

            const int32_t lc = tb.PushLeaf(u);
            const int32_t rc = tb.PushLeaf(u);
            tb.feature[static_cast<size_t>(u)] = f;
            tb.left[static_cast<size_t>(u)] = lc;
            tb.right[static_cast<size_t>(u)] = rc;
            tb.split_bin[static_cast<size_t>(u)] = b;
            tb.threshold[static_cast<size_t>(u)] = thr;
            tb.default_left[static_cast<size_t>(u)] = def_l;
            tb.feat_imp[static_cast<size_t>(f)] += prop.best_gain;

            const int32_t rb = tb.node_start[static_cast<size_t>(u)];
            const int32_t re = tb.node_end[static_cast<size_t>(u)];
            const uint8_t* col_bins = binned.binned_cols.data() + static_cast<size_t>(f) * static_cast<size_t>(nrow);
            int32_t l_pos = rb;
            int32_t r_pos = re;
            CausalMath::BinStats exact_left;
            CausalMath::BinStats exact_right;
            for (int32_t idx = rb; idx < re; ++idx) {
              const int32_t r = tb.struct_rows[static_cast<size_t>(idx)];
              const uint8_t bin = col_bins[static_cast<size_t>(r)];
              const bool go_left = (bin == kCausalMissingBin) ? (def_l != 0u) : (static_cast<int32_t>(bin) <= b);
              const double wi = (sample_weight != nullptr) ? sample_weight[r] : 1.0;
              const double W = w_centered[r];
              const double Y = y_centered[r];
              const double A = (arm != nullptr) ? static_cast<double>(arm[r]) : 0.0;
              CausalMath::BinStats& dst_st = go_left ? exact_left : exact_right;
              dst_st.s1 += wi;
              dst_st.sw += wi * W;
              dst_st.sy += wi * Y;
              dst_st.sww += wi * W * W;
              dst_st.swy += wi * W * Y;
              dst_st.st += wi * A;
              if (go_left) {
                tb.tmp_rows[static_cast<size_t>(l_pos++)] = r;
              } else {
                tb.tmp_rows[static_cast<size_t>(--r_pos)] = r;
              }
            }
            std::memcpy(tb.struct_rows.data() + rb, tb.tmp_rows.data() + rb,
                        static_cast<size_t>(re - rb) * sizeof(int32_t));

            tb.node_struct_stats.push_back(exact_left);
            tb.node_struct_stats.push_back(exact_right);
            tb.node_start.push_back(rb);
            tb.node_end.push_back(l_pos);
            tb.node_start.push_back(l_pos);
            tb.node_end.push_back(re);

            next_active.push_back(lc);
            next_active.push_back(rc);
            ++tb.num_leaves;
          }
          tb.active_nodes = std::move(next_active);
          OMP_LOOP_EX_END();
        }
        OMP_THROW_EX();
        }

        t_beg = t_end;
      }
    }
  }

  // Honest / in-sample leaf finalization per tree in parallel.
  OMP_INIT_EX();
  #pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
  for (int32_t t = 0; t < T; ++t) {
    OMP_LOOP_EX_BEGIN();
    auto& tb = trees[static_cast<size_t>(t)];
    if (cfg.honest != 0) {
      if (!tb.est_rows.empty()) {
        std::vector<CausalMath::BinStats> est_stats(tb.feature.size());
        for (int32_t r : tb.est_rows) {
          int32_t u = 0;
          while (tb.feature[static_cast<size_t>(u)] >= 0) {
            const int32_t f = tb.feature[static_cast<size_t>(u)];
            const uint8_t bin = binned.binned_cols[static_cast<size_t>(f) * static_cast<size_t>(nrow) +
                                                   static_cast<size_t>(r)];
            const bool go_left = (bin == kCausalMissingBin)
                                     ? (tb.default_left[static_cast<size_t>(u)] != 0u)
                                     : (static_cast<int32_t>(bin) <= tb.split_bin[static_cast<size_t>(u)]);
            u = go_left ? tb.left[static_cast<size_t>(u)] : tb.right[static_cast<size_t>(u)];
          }
          const double wi = (sample_weight != nullptr) ? sample_weight[r] : 1.0;
          const double W = w_centered[r];
          const double Y = y_centered[r];
          const double A = (arm != nullptr) ? static_cast<double>(arm[r]) : 0.0;
          auto& st = est_stats[static_cast<size_t>(u)];
          st.s1 += wi;
          st.sw += wi * W;
          st.sy += wi * Y;
          st.sww += wi * W * W;
          st.swy += wi * W * Y;
          st.st += wi * A;
        }
        CausalMath::FinalizeCausalTreeLeaves(
            est_stats.data(), is_binary_raw, has_binary_arm, var_w_tol,
            tb.feature, tb.left, tb.right, tb.parent,
            &tb.leaf_tau, &tb.leaf_mean_w, &tb.leaf_mean_y,
            &tb.leaf_mean_ww, &tb.leaf_mean_wy, &tb.leaf_weight);
      } else {
        CausalMath::FinalizeCausalTreeLeaves(
            nullptr, is_binary_raw, has_binary_arm, var_w_tol,
            tb.feature, tb.left, tb.right, tb.parent,
            &tb.leaf_tau, &tb.leaf_mean_w, &tb.leaf_mean_y,
            &tb.leaf_mean_ww, &tb.leaf_mean_wy, &tb.leaf_weight);
      }
    } else {
      CausalMath::FinalizeCausalTreeLeaves(
          tb.node_struct_stats.data(), is_binary_raw, has_binary_arm, var_w_tol,
          tb.feature, tb.left, tb.right, tb.parent,
          &tb.leaf_tau, &tb.leaf_mean_w, &tb.leaf_mean_y,
          &tb.leaf_mean_ww, &tb.leaf_mean_wy, &tb.leaf_weight);
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();

  // Pack CSR forest arrays into CausalForestModel.
  model->tree_node_offsets.resize(static_cast<size_t>(T) + 1u);
  int64_t total_nodes_i64 = 0;
  for (int32_t t = 0; t < T; ++t) {
    model->tree_node_offsets[static_cast<size_t>(t)] = static_cast<int32_t>(total_nodes_i64);
    total_nodes_i64 += static_cast<int64_t>(trees[static_cast<size_t>(t)].feature.size());
    if (total_nodes_i64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      Log::Fatal("FitCausalForestMetal: total node count exceeds INT32_MAX.");
    }
  }
  const size_t total_nodes = static_cast<size_t>(total_nodes_i64);
  model->tree_node_offsets[static_cast<size_t>(T)] = static_cast<int32_t>(total_nodes_i64);

  model->node_feature.resize(total_nodes);
  model->node_left.resize(total_nodes);
  model->node_right.resize(total_nodes);
  model->node_threshold.resize(total_nodes);
  model->node_default_left.resize(total_nodes);
  model->node_leaf_tau.resize(total_nodes);
  model->node_leaf_mean_w.resize(total_nodes);
  model->node_leaf_mean_y.resize(total_nodes);
  model->node_leaf_mean_ww.resize(total_nodes);
  model->node_leaf_mean_wy.resize(total_nodes);
  model->node_leaf_weight.resize(total_nodes);
  model->feature_importances.assign(static_cast<size_t>(ncol), 0.0);

  for (int32_t t = 0; t < T; ++t) {
    const auto& tr = trees[static_cast<size_t>(t)];
    const int32_t off = model->tree_node_offsets[static_cast<size_t>(t)];
    const size_t cnt = tr.feature.size();
    std::memcpy(model->node_feature.data() + off, tr.feature.data(), cnt * sizeof(int32_t));
    std::memcpy(model->node_left.data() + off, tr.left.data(), cnt * sizeof(int32_t));
    std::memcpy(model->node_right.data() + off, tr.right.data(), cnt * sizeof(int32_t));
    std::memcpy(model->node_threshold.data() + off, tr.threshold.data(), cnt * sizeof(float));
    std::memcpy(model->node_default_left.data() + off, tr.default_left.data(), cnt * sizeof(uint8_t));
    std::memcpy(model->node_leaf_tau.data() + off, tr.leaf_tau.data(), cnt * sizeof(double));
    std::memcpy(model->node_leaf_mean_w.data() + off, tr.leaf_mean_w.data(), cnt * sizeof(double));
    std::memcpy(model->node_leaf_mean_y.data() + off, tr.leaf_mean_y.data(), cnt * sizeof(double));
    std::memcpy(model->node_leaf_mean_ww.data() + off, tr.leaf_mean_ww.data(), cnt * sizeof(double));
    std::memcpy(model->node_leaf_mean_wy.data() + off, tr.leaf_mean_wy.data(), cnt * sizeof(double));
    std::memcpy(model->node_leaf_weight.data() + off, tr.leaf_weight.data(), cnt * sizeof(double));
    for (int32_t f = 0; f < ncol; ++f) {
      model->feature_importances[static_cast<size_t>(f)] += tr.feat_imp[static_cast<size_t>(f)];
    }
  }
}

void PredictCausalForestMetal(const CausalForestModel& model,
                              const float* data_row_major,
                              int64_t nrow,
                              int32_t ncol,
                              int32_t aggregation_mode,
                              int32_t num_threads,
                              double* out_cate,
                              double* out_std) {
  if (nrow <= 0) return;
  UploadCausalForestMetal(model);
  auto& ctx = metal::MetalContext::Instance();

  const int32_t T = model.num_trees;
  const int32_t K = model.ci_group_size;
  const bool want_std = (out_std != nullptr);
  const bool use_blb = (want_std && K >= 2 && static_cast<int64_t>(T) >= 2LL * static_cast<int64_t>(K));
  const int32_t G = use_blb ? (T / K) : 0;
  const double inv_k = (K > 0) ? (1.0 / static_cast<double>(K)) : 0.0;
  const double inv_km1 = (K > 1) ? (1.0 / static_cast<double>(K - 1)) : 0.0;

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("causal_forest", kCFMetalShaderSource, "cf_traverse_leaf_idx_metal");

    MetalDeviceCausalForest* mf = model.metal_forest.get();
    const size_t max_chunk_bytes = std::min<size_t>(64ULL << 20, ctx.MaxBufferLength() / 4);
    const size_t per_row_bytes =
        (static_cast<size_t>(ncol) + static_cast<size_t>(T)) * sizeof(float);
    const int64_t max_chunk_rows = std::max<int64_t>(
        1, static_cast<int64_t>(max_chunk_bytes / std::max<size_t>(per_row_bytes, 4)));

    std::lock_guard<std::mutex> scratch_lock(mf->scratch_mutex);

    for (int64_t start = 0; start < nrow; start += max_chunk_rows) {
      const int64_t chunk = std::min<int64_t>(max_chunk_rows, nrow - start);
      const size_t in_bytes = static_cast<size_t>(chunk) * static_cast<size_t>(ncol) * sizeof(float);
      const size_t leaf_bytes = static_cast<size_t>(chunk) * static_cast<size_t>(T) * sizeof(uint32_t);
      const float* chunk_in = data_row_major + static_cast<size_t>(start) * static_cast<size_t>(ncol);

      id<MTLBuffer> in_buf = TryWrapPageAlignedNoCopyCF(dev, chunk_in, in_bytes, ctx.MaxBufferLength());
      if (in_buf == nil) {
        EnsureSharedCFBuf(dev, &mf->pred_in_buf, &mf->pred_in_cap, in_bytes, "cf_pred_in");
        std::memcpy([mf->pred_in_buf contents], chunk_in, in_bytes);
        in_buf = mf->pred_in_buf;
      }
      EnsureSharedCFBuf(dev, &mf->pred_leaf_buf, &mf->pred_leaf_cap, leaf_bytes, "cf_pred_leaf");
      id<MTLBuffer> leaf_buf = mf->pred_leaf_buf;

      MetalCFPredParams pp{static_cast<uint32_t>(chunk), static_cast<uint32_t>(ncol),
                           static_cast<uint32_t>(T), 0u};
      id<MTLCommandBuffer> cmd = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:in_buf offset:0 atIndex:0];
      [enc setBuffer:mf->tree_offsets_buf offset:0 atIndex:1];
      [enc setBuffer:mf->nodes_buf offset:0 atIndex:2];
      [enc setBuffer:leaf_buf offset:0 atIndex:3];
      [enc setBytes:&pp length:sizeof(pp) atIndex:4];
      const NSUInteger gx = (static_cast<NSUInteger>(T) + 15u) / 16u;
      const NSUInteger gy = (static_cast<NSUInteger>(chunk) + 15u) / 16u;
      [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      CheckCFCmd(cmd, "PredictCausalForestMetal");

      const auto* leaf_idx = reinterpret_cast<const uint32_t*>([leaf_buf contents]);
      [[maybe_unused]] const int32_t eff_threads = (num_threads > 0) ? num_threads : std::max(1, OMP_NUM_THREADS());
      OMP_INIT_EX();
      #pragma omp parallel for schedule(static) num_threads(eff_threads)
      for (int64_t r = 0; r < chunk; ++r) {
        OMP_LOOP_EX_BEGIN();
        const uint32_t* r_leaves = leaf_idx + static_cast<size_t>(r) * static_cast<size_t>(T);
        double sum_tau = 0.0, sum_mw = 0.0, sum_my = 0.0, sum_mww = 0.0, sum_mwy = 0.0;
        int32_t valid_trees = 0;

        bool has_ref = false;
        double v_ref[4] = {0.0, 0.0, 0.0, 0.0};
        double tau_ref = 0.0;
        int32_t valid_groups = 0;
        double sum_gu[4] = {0.0, 0.0, 0.0, 0.0};
        CausalMath::Sym4x4 sum_guu, sum_W, g_uu;
        sum_guu.Reset(); sum_W.Reset(); g_uu.Reset();
        double g_u[4] = {0.0, 0.0, 0.0, 0.0};
        double sum_gtau = 0.0, sum_gtau2 = 0.0, sum_wtau = 0.0;
        double g_tau_s = 0.0, g_tau2_s = 0.0;
        int32_t g_cnt = 0;

        for (int32_t t = 0; t < T; ++t) {
          const size_t idx = static_cast<size_t>(r_leaves[t]);
          const double tau = model.node_leaf_tau[idx];
          const double mw = model.node_leaf_mean_w[idx];
          const double my = model.node_leaf_mean_y[idx];
          const double mww = model.node_leaf_mean_ww[idx];
          const double mwy = model.node_leaf_mean_wy[idx];
          const double wt = model.node_leaf_weight[idx];
          if (wt > CausalMath::kEps) {
            sum_tau += tau; sum_mw += mw; sum_my += my; sum_mww += mww; sum_mwy += mwy;
            ++valid_trees;
            if (use_blb && t < G * K) {
              if (!has_ref) {
                v_ref[0] = mw; v_ref[1] = my; v_ref[2] = mww; v_ref[3] = mwy;
                tau_ref = tau; has_ref = true;
              }
              if (aggregation_mode == kCausalAggGRF) {
                const double du[4] = {mw - v_ref[0], my - v_ref[1], mww - v_ref[2], mwy - v_ref[3]};
                for (int j = 0; j < 4; ++j) g_u[j] += du[j];
                g_uu.AddOuter(du, 1.0);
              } else {
                const double dt = tau - tau_ref;
                g_tau_s += dt; g_tau2_s += dt * dt;
              }
              ++g_cnt;
            }
          }
          if (use_blb && t < G * K && ((t + 1) % K == 0)) {
            if (g_cnt == K) {
              if (aggregation_mode == kCausalAggGRF) {
                const double g_mean[4] = {g_u[0] * inv_k, g_u[1] * inv_k, g_u[2] * inv_k, g_u[3] * inv_k};
                sum_W.AddScaled(g_uu, inv_km1);
                sum_W.AddOuter(g_mean, -static_cast<double>(K) * inv_km1);
                for (int j = 0; j < 4; ++j) sum_gu[j] += g_mean[j];
                sum_guu.AddOuter(g_mean, 1.0);
              } else {
                const double g_m = g_tau_s * inv_k;
                const double w_num = g_tau2_s - static_cast<double>(K) * g_m * g_m;
                sum_wtau += (w_num > 0.0 ? w_num : 0.0) * inv_km1;
                sum_gtau += g_m;
                sum_gtau2 += g_m * g_m;
              }
              ++valid_groups;
            }
            g_u[0] = g_u[1] = g_u[2] = g_u[3] = 0.0;
            g_uu.Reset();
            g_tau_s = g_tau2_s = 0.0;
            g_cnt = 0;
          }
        }

        double pred = CausalMath::CFNaN();
        double se = CausalMath::CFNaN();
        if (valid_trees > 0) {
          const double inv_t = 1.0 / static_cast<double>(valid_trees);
          if (aggregation_mode == kCausalAggGRF) {
            const double avg_w = sum_mw * inv_t;
            const double avg_y = sum_my * inv_t;
            const double var_w = sum_mww * inv_t - avg_w * avg_w;
            if (var_w > model.var_w_tol) {
              pred = (sum_mwy * inv_t - avg_w * avg_y) / var_w;
              if (want_std && use_blb && valid_groups >= 2) {
                const double inv_g = 1.0 / static_cast<double>(valid_groups);
                const double inv_gm1 = 1.0 / static_cast<double>(valid_groups - 1);
                const double mean_gu[4] = {sum_gu[0] * inv_g, sum_gu[1] * inv_g,
                                           sum_gu[2] * inv_g, sum_gu[3] * inv_g};
                CausalMath::Sym4x4 B;
                B.Reset();
                B.AddScaled(sum_guu, inv_gm1);
                B.AddOuter(mean_gu, -static_cast<double>(valid_groups) * inv_gm1);
                const double inv_vw = 1.0 / var_w;
                const double a[4] = {(2.0 * pred * avg_w - avg_y) * inv_vw,
                                     -avg_w * inv_vw,
                                     -pred * inv_vw,
                                     inv_vw};
                const double v_total = B.QuadForm(a);
                const double v_within = sum_W.QuadForm(a) * inv_g;
                se = std::sqrt(CausalMath::BayesDebiasVariance(v_total, v_within * inv_k, valid_groups, K));
              }
            }
          } else {
            pred = sum_tau * inv_t;
            if (want_std && use_blb && valid_groups >= 2) {
              const double inv_g = 1.0 / static_cast<double>(valid_groups);
              const double mean_g = sum_gtau * inv_g;
              const double b_num = sum_gtau2 - static_cast<double>(valid_groups) * mean_g * mean_g;
              const double v_total = (b_num > 0.0 ? b_num : 0.0) / static_cast<double>(valid_groups - 1);
              const double v_within = sum_wtau * inv_g;
              se = std::sqrt(CausalMath::BayesDebiasVariance(v_total, v_within * inv_k, valid_groups, K));
            }
          }
        }
        out_cate[start + r] = pred;
        if (want_std) out_std[start + r] = se;
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    }
    constexpr size_t kMaxRetainedCFScratch = 16ULL << 20;
    if (mf->pred_in_cap > kMaxRetainedCFScratch) {
      mf->pred_in_buf = nil;
      mf->pred_in_cap = 0;
    }
    if (mf->pred_leaf_cap > kMaxRetainedCFScratch) {
      mf->pred_leaf_buf = nil;
      mf->pred_leaf_cap = 0;
    }
  }
}

void AccumulateATEInfluenceMetal(const CausalForestModel& model,
                                 const float* data_row_major,
                                 int64_t nrow,
                                 int32_t ncol,
                                 int32_t aggregation_mode,
                                 int32_t num_threads,
                                 double* out_cate_sum,
                                 int64_t* out_valid_rows,
                                 std::vector<double>* out_tree_psi_sum,
                                 std::vector<int64_t>* out_tree_valid_rows) {
  const int32_t T = model.num_trees;
  out_tree_psi_sum->assign(static_cast<size_t>(T), 0.0);
  out_tree_valid_rows->assign(static_cast<size_t>(T), 0);
  *out_cate_sum = 0.0;
  *out_valid_rows = 0;
  if (nrow <= 0) return;

  UploadCausalForestMetal(model);
  auto& ctx = metal::MetalContext::Instance();

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("causal_forest", kCFMetalShaderSource, "cf_traverse_leaf_idx_metal");

    MetalDeviceCausalForest* mf = model.metal_forest.get();
    const size_t max_chunk_bytes = std::min<size_t>(64ULL << 20, ctx.MaxBufferLength() / 4);
    const size_t per_row_bytes =
        (static_cast<size_t>(ncol) + static_cast<size_t>(T)) * sizeof(float);
    const int64_t max_chunk_rows = std::max<int64_t>(
        1, static_cast<int64_t>(max_chunk_bytes / std::max<size_t>(per_row_bytes, 4)));

    std::lock_guard<std::mutex> scratch_lock(mf->scratch_mutex);

    for (int64_t start = 0; start < nrow; start += max_chunk_rows) {
      const int64_t chunk = std::min<int64_t>(max_chunk_rows, nrow - start);
      const size_t in_bytes = static_cast<size_t>(chunk) * static_cast<size_t>(ncol) * sizeof(float);
      const size_t leaf_bytes = static_cast<size_t>(chunk) * static_cast<size_t>(T) * sizeof(uint32_t);
      const float* chunk_in = data_row_major + static_cast<size_t>(start) * static_cast<size_t>(ncol);

      id<MTLBuffer> in_buf = TryWrapPageAlignedNoCopyCF(dev, chunk_in, in_bytes, ctx.MaxBufferLength());
      if (in_buf == nil) {
        EnsureSharedCFBuf(dev, &mf->pred_in_buf, &mf->pred_in_cap, in_bytes, "cf_ate_in");
        std::memcpy([mf->pred_in_buf contents], chunk_in, in_bytes);
        in_buf = mf->pred_in_buf;
      }
      EnsureSharedCFBuf(dev, &mf->pred_leaf_buf, &mf->pred_leaf_cap, leaf_bytes, "cf_ate_leaf");
      id<MTLBuffer> leaf_buf = mf->pred_leaf_buf;

      MetalCFPredParams pp{static_cast<uint32_t>(chunk), static_cast<uint32_t>(ncol),
                           static_cast<uint32_t>(T), 0u};
      id<MTLCommandBuffer> cmd = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:in_buf offset:0 atIndex:0];
      [enc setBuffer:mf->tree_offsets_buf offset:0 atIndex:1];
      [enc setBuffer:mf->nodes_buf offset:0 atIndex:2];
      [enc setBuffer:leaf_buf offset:0 atIndex:3];
      [enc setBytes:&pp length:sizeof(pp) atIndex:4];
      const NSUInteger gx = (static_cast<NSUInteger>(T) + 15u) / 16u;
      const NSUInteger gy = (static_cast<NSUInteger>(chunk) + 15u) / 16u;
      [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      CheckCFCmd(cmd, "AccumulateATEInfluenceMetal");

      const auto* leaf_idx = reinterpret_cast<const uint32_t*>([leaf_buf contents]);
      const int nthr = (num_threads > 0) ? num_threads : std::max(1, OMP_NUM_THREADS());
      std::vector<double> thr_cate(static_cast<size_t>(nthr), 0.0);
      std::vector<int64_t> thr_valid(static_cast<size_t>(nthr), 0);
      std::vector<std::vector<double>> thr_psi(static_cast<size_t>(nthr), std::vector<double>(static_cast<size_t>(T), 0.0));
      std::vector<std::vector<int64_t>> thr_tvalid(static_cast<size_t>(nthr), std::vector<int64_t>(static_cast<size_t>(T), 0));

      OMP_INIT_EX();
      #pragma omp parallel num_threads(nthr)
      {
        const int tid = omp_get_thread_num();
        double local_cate = 0.0;
        int64_t local_valid = 0;
        auto& local_psi = thr_psi[static_cast<size_t>(tid)];
        auto& local_tvalid = thr_tvalid[static_cast<size_t>(tid)];

        #pragma omp for schedule(static)
        for (int64_t r = 0; r < chunk; ++r) {
          OMP_LOOP_EX_BEGIN();
          const uint32_t* r_leaves = leaf_idx + static_cast<size_t>(r) * static_cast<size_t>(T);
          double sum_tau = 0.0, sum_mw = 0.0, sum_my = 0.0, sum_mww = 0.0, sum_mwy = 0.0;
          int32_t valid_trees = 0;
          for (int32_t t = 0; t < T; ++t) {
            const size_t idx = static_cast<size_t>(r_leaves[t]);
            if (model.node_leaf_weight[idx] > CausalMath::kEps) {
              sum_tau += model.node_leaf_tau[idx];
              sum_mw += model.node_leaf_mean_w[idx];
              sum_my += model.node_leaf_mean_y[idx];
              sum_mww += model.node_leaf_mean_ww[idx];
              sum_mwy += model.node_leaf_mean_wy[idx];
              ++valid_trees;
            }
          }
          if (valid_trees == 0) continue;
          const double inv_vt = 1.0 / static_cast<double>(valid_trees);
          double pred = 0.0, avg_w = 0.0, avg_y = 0.0, var_w = 0.0;
          if (aggregation_mode == kCausalAggGRF) {
            avg_w = sum_mw * inv_vt;
            avg_y = sum_my * inv_vt;
            var_w = sum_mww * inv_vt - avg_w * avg_w;
            if (!(var_w > model.var_w_tol)) continue;
            pred = (sum_mwy * inv_vt - avg_w * avg_y) / var_w;
          } else {
            pred = sum_tau * inv_vt;
          }
          local_cate += pred;
          local_valid += 1;
          const double scale_t = static_cast<double>(T) * inv_vt;
          for (int32_t t = 0; t < T; ++t) {
            const size_t idx = static_cast<size_t>(r_leaves[t]);
            if (!(model.node_leaf_weight[idx] > CausalMath::kEps)) continue;
            double psi = 0.0;
            if (aggregation_mode == kCausalAggGRF) {
              const double mw = model.node_leaf_mean_w[idx];
              const double my = model.node_leaf_mean_y[idx];
              const double mww = model.node_leaf_mean_ww[idx];
              const double mwy = model.node_leaf_mean_wy[idx];
              const double num = (mwy - mw * avg_y - avg_w * my + avg_w * avg_y) -
                                 pred * (mww - 2.0 * avg_w * mw + avg_w * avg_w);
              psi = scale_t * (num / var_w);
            } else {
              psi = scale_t * (model.node_leaf_tau[idx] - pred);
            }
            local_psi[static_cast<size_t>(t)] += psi;
            local_tvalid[static_cast<size_t>(t)] += 1;
          }
          OMP_LOOP_EX_END();
        }
        thr_cate[static_cast<size_t>(tid)] = local_cate;
        thr_valid[static_cast<size_t>(tid)] = local_valid;
      }
      OMP_THROW_EX();

      for (int tid = 0; tid < nthr; ++tid) {
        *out_cate_sum += thr_cate[static_cast<size_t>(tid)];
        *out_valid_rows += thr_valid[static_cast<size_t>(tid)];
        for (int32_t t = 0; t < T; ++t) {
          (*out_tree_psi_sum)[static_cast<size_t>(t)] += thr_psi[static_cast<size_t>(tid)][static_cast<size_t>(t)];
          (*out_tree_valid_rows)[static_cast<size_t>(t)] += thr_tvalid[static_cast<size_t>(tid)][static_cast<size_t>(t)];
        }
      }
    }
    constexpr size_t kMaxRetainedCFScratch = 16ULL << 20;
    if (mf->pred_in_cap > kMaxRetainedCFScratch) {
      mf->pred_in_buf = nil;
      mf->pred_in_cap = 0;
    }
    if (mf->pred_leaf_cap > kMaxRetainedCFScratch) {
      mf->pred_leaf_buf = nil;
      mf->pred_leaf_cap = 0;
    }
  }
}

}  // namespace Falcata

#endif  // USE_METAL
