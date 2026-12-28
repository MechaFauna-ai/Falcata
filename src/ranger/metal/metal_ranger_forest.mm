/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 *
 * Apple Silicon Metal backend for FitRangerForest (all 7 split rules:
 * variance, gini, extratrees, hellinger, maxstat, beta, poisson; AIR shadow
 * features via Feistel permutation; unordered categorical ordering; quantreg).
 */
#ifdef USE_METAL

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <Falcata/ranger_forest.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "../../metal/metal_context.hpp"
#include "../ranger_internal.hpp"
#include "../ranger_math.hpp"

namespace Falcata {
namespace {

constexpr const char* kRangerMetalLibKey = "falcata_ranger_forest_metal_v1";

struct ActiveNodeMetal {
  int32_t b;
  int32_t tree_id;
  int32_t nid;
  int32_t start;
  int32_t end;
};

struct NodeStatMetal {
  int32_t total_inbag_cnt;
  int32_t can_split;
  float parent_w;
  float parent_sy;
  float parent_sy2;
  float parent_slogy;
  float parent_slog1my;
  float mean_y;
  float parent_var_s;
  float parent_beta_ll;
  float parent_pois;
  float parent_gini_s;
  float parent_sigma2;
  float pad0;
};

struct CandSplitMetal {
  float score;
  float imp_gain;
  int32_t feat_id;
  uint8_t bin_thr;
  uint8_t default_left;
  uint8_t is_cat;
  uint8_t pad;
  uint32_t cat_mask[8];
};

struct RangerStatsParams {
  int32_t n_active;
  int32_t n_rows;
  int32_t num_classes;
  int32_t is_reg;
  int32_t split_rule;
  int32_t min_node_size;
  int32_t depth;
  int32_t max_depth;
};

struct RangerHistParams {
  int32_t n_spl;
  int32_t max_cands;
  int32_t n_rows;
  int32_t n_features;
  int32_t num_classes;
  int32_t split_rule;
  int32_t num_random_splits;
  int32_t respect_unordered_factors;
  uint32_t seed;
  int32_t feistel_bits;
  float alpha;
  float minprop;
  float scale_y;
  float scale_y2;
  float scale_logy;
  float scale_log1my;
  float scale_cw;
  uint32_t pad0;
};

struct RangerPartParams {
  int32_t n_spl;
  int32_t max_cands;
  int32_t n_rows;
  int32_t n_features;
  uint32_t seed;
  int32_t feistel_bits;
};

static const char* kRangerMetalMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant int kRangerSplitVariance = 0;
constant int kRangerSplitGini = 1;
constant int kRangerSplitExtraTrees = 2;
constant int kRangerSplitHellinger = 3;
constant int kRangerSplitMaxstat = 4;
constant int kRangerSplitBeta = 5;
constant int kRangerSplitPoisson = 6;
constant int kRangerFactorOrder = 1;
constant uint kRangerMissingBin = 255u;

struct ActiveNodeMetal {
  int b;
  int tree_id;
  int nid;
  int start;
  int end;
};

struct NodeStatMetal {
  int total_inbag_cnt;
  int can_split;
  float parent_w;
  float parent_sy;
  float parent_sy2;
  float parent_slogy;
  float parent_slog1my;
  float mean_y;
  float parent_var_s;
  float parent_beta_ll;
  float parent_pois;
  float parent_gini_s;
  float parent_sigma2;
  float pad0;
};

struct CandSplitMetal {
  float score;
  float imp_gain;
  int feat_id;
  uchar bin_thr;
  uchar default_left;
  uchar is_cat;
  uchar pad;
  uint cat_mask[8];
};

struct RangerStatsParams {
  int n_active;
  int n_rows;
  int num_classes;
  int is_reg;
  int split_rule;
  int min_node_size;
  int depth;
  int max_depth;
};

struct RangerHistParams {
  int n_spl;
  int max_cands;
  int n_rows;
  int n_features;
  int num_classes;
  int split_rule;
  int num_random_splits;
  int respect_unordered_factors;
  uint seed;
  int feistel_bits;
  float alpha;
  float minprop;
  float scale_y;
  float scale_y2;
  float scale_logy;
  float scale_log1my;
  float scale_cw;
  uint pad0;
};

struct RangerPartParams {
  int n_spl;
  int max_cands;
  int n_rows;
  int n_features;
  uint seed;
  int feistel_bits;
};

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

inline void tg_atomic_add_i64(threadgroup atomic_uint* lo, threadgroup atomic_uint* hi, long val) {
  ulong u = as_type<ulong>(val);
  uint u_lo = (uint)(u & 0xFFFFFFFFUL);
  uint u_hi = (uint)(u >> 32);
  uint old_lo = atomic_fetch_add_explicit(lo, u_lo, memory_order_relaxed);
  uint carry = ((old_lo + u_lo) < old_lo) ? 1u : 0u;
  atomic_fetch_add_explicit(hi, u_hi + carry, memory_order_relaxed);
}

inline float tg_load_i64_scaled(threadgroup atomic_uint* lo, threadgroup atomic_uint* hi, float inv_scale) {
  uint l = atomic_load_explicit(lo, memory_order_relaxed);
  uint h = atomic_load_explicit(hi, memory_order_relaxed);
  long q = as_type<long>((ulong)l | ((ulong)h << 32));
  long qhi = q >> 24;
  long qlo = q - (qhi << 24);
  return ((float)qhi * 16777216.0f + (float)qlo) * inv_scale;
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

// Double-double natural logarithm via IEEE-754 exponent extraction + atanh series (~48-bit accuracy).
inline float2 dd_log(float2 x) {
  uint u = as_type<uint>(x.x);
  int e = (int)((u >> 23) & 0xFFu) - 127;
  // Scale x into [sqrt(0.5), sqrt(2)] so |(m-1)/(m+1)| <= 0.1716
  float scale = as_type<float>((uint)(127 - e) << 23);
  float2 m = dd_mul(x, float2(scale, 0.0f));
  if (m.x > 1.41421356f) {
    m = dd_mul(m, float2(0.5f, 0.0f));
    e += 1;
  }
  // t = (m - 1) / (m + 1); log(m) = 2 * t * (1 + t^2/3 + t^4/5 + t^6/7 + t^8/9 + t^10/11)
  float2 t = dd_div(dd_sub(m, float2(1.0f, 0.0f)), dd_add(m, float2(1.0f, 0.0f)));
  float2 t2 = dd_mul(t, t);
  float2 acc = dd_div(float2(1.0f, 0.0f), float2(11.0f, 0.0f));
  acc = dd_add(dd_mul(acc, t2), dd_div(float2(1.0f, 0.0f), float2(9.0f, 0.0f)));
  acc = dd_add(dd_mul(acc, t2), dd_div(float2(1.0f, 0.0f), float2(7.0f, 0.0f)));
  acc = dd_add(dd_mul(acc, t2), dd_div(float2(1.0f, 0.0f), float2(5.0f, 0.0f)));
  acc = dd_add(dd_mul(acc, t2), dd_div(float2(1.0f, 0.0f), float2(3.0f, 0.0f)));
  acc = dd_add(dd_mul(acc, t2), float2(1.0f, 0.0f));
  float2 log_m = dd_mul(dd_mul(float2(2.0f, 0.0f), t), acc);
  // ln(2) in double-double: 0.693147180559945309417 = 0.6931471824645996f + (-1.904654323148236e-9f)
  float2 ln2 = float2(0.6931471824645996f, -1.904654323148236e-9f);
  return dd_add(log_m, dd_mul(float2((float)e, 0.0f), ln2));
}

// Double-double lgamma(z) for z > 0 via argument shift to z >= 10 + Stirling asymptotic series (~46-bit accuracy).
inline float2 rf_lgamma_dd(float2 z) {
  float2 shift_prod = float2(1.0f, 0.0f);
  float2 zs = z;
  while (zs.x < 10.0f) {
    shift_prod = dd_mul(shift_prod, zs);
    zs = dd_add(zs, float2(1.0f, 0.0f));
  }
  float2 log_z = dd_log(zs);
  // 0.5 * ln(2*pi) = 0.91893853320467274178 = 0.9189385175704956f + 1.5634177177185086e-8f
  float2 half_ln2pi = float2(0.9189385175704956f, 1.5634177177185086e-8f);
  float2 inv_z = dd_div(float2(1.0f, 0.0f), zs);
  float2 inv_z2 = dd_mul(inv_z, inv_z);
  // Bernoulli series: 1/(12z) - 1/(360z^3) + 1/(1260z^5) - 1/(1680z^7)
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

inline float2 rf_beta_ll_dd(float2 w, float2 sy, float2 sy2, float2 slogy, float2 slog1my) {
  if (!(w.x > 1.0f)) return float2(-1e30f, 0.0f);
  float2 mu = dd_div(sy, w);
  if (!(mu.x > 1e-6f && mu.x < 1.0f - 1e-6f)) return float2(-1e30f, 0.0f);
  float2 one = float2(1.0f, 0.0f);
  float2 one_m_mu = dd_sub(one, mu);
  float2 var = dd_sub(dd_div(sy2, w), dd_mul(mu, mu));
  if (var.x < 1e-8f) var = float2(1e-8f, 0.0f);
  float2 max_var = dd_mul(dd_mul(mu, one_m_mu), float2(0.999f, 0.0f));
  if (var.x >= max_var.x) var = max_var;
  float2 phi = dd_sub(dd_div(dd_mul(mu, one_m_mu), var), one);
  if (!(phi.x > 1e-6f)) return float2(-1e30f, 0.0f);
  float2 alpha = dd_mul(mu, phi);
  float2 beta = dd_mul(one_m_mu, phi);
  if (!(alpha.x > 1e-6f && beta.x > 1e-6f)) return float2(-1e30f, 0.0f);
  float2 log_beta = dd_sub(dd_add(rf_lgamma_dd(alpha), rf_lgamma_dd(beta)), rf_lgamma_dd(dd_add(alpha, beta)));
  float2 t1 = dd_mul(dd_sub(alpha, one), slogy);
  float2 t2 = dd_mul(dd_sub(beta, one), slog1my);
  return dd_sub(dd_add(t1, t2), dd_mul(w, log_beta));
}

inline float rf_beta_ll(float w, float sy, float sy2, float slogy, float slog1my) {
  float2 r = rf_beta_ll_dd(float2(w, 0.0f), float2(sy, 0.0f), float2(sy2, 0.0f),
                           float2(slogy, 0.0f), float2(slog1my, 0.0f));
  return r.x + r.y;
}

inline float rf_poisson_term(float w, float sy) {
  if (!(w > 0.0f) || !(sy > 1e-12f)) return 0.0f;
  return sy * log(sy / w);
}

inline float rf_hellinger_score(float l0, float l1, float p0, float p1) {
  if (!(p0 > 1e-12f && p1 > 1e-12f)) return -1.0f;
  float r0 = max(p0 - l0, 0.0f);
  float r1 = max(p1 - l1, 0.0f);
  float d0 = sqrt(max(l0, 0.0f) / p0) - sqrt(max(l1, 0.0f) / p1);
  float d1 = sqrt(r0 / p0) - sqrt(r1 / p1);
  return sqrt(d0 * d0 + d1 * d1);
}

// Abramowitz & Stegun 7.1.26 erfc(x) for x >= 0 (max error < 1.5e-7).
inline float rf_erfc_pos(float x) {
  float t = 1.0f / (1.0f + 0.3275911f * x);
  float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f +
               t * (-1.453152027f + t * 1.061405429f))));
  return poly * exp(-x * x);
}

inline float rf_maxstat_neg_log_p(float b, float p_first, float p_last) {
  if (!(b > 0.0f)) return 0.0f;
  float z2 = 0.5f * b * b;
  const float kInvSqrt2Pi = 0.3989422804f;
  if (p_last <= p_first + 1e-6f) {
    if (b < 8.5f) {
      float tail2 = rf_erfc_pos(b * 0.7071067812f);
      if (tail2 > 1e-35f) return -log(tail2);
    }
    return z2 + log(b) + 0.2257913526f;
  }
  float pf = clamp(p_first, 1e-6f, 1.0f - 1e-6f);
  float pl = clamp(p_last, 1e-6f, 1.0f - 1e-6f);
  float m = log((pl * (1.0f - pf)) / (pf * (1.0f - pl)));
  if (b > 8.5f) {
    float coeff = 2.0f * kInvSqrt2Pi * (b - 1.0f / b) * m + 4.0f * kInvSqrt2Pi / b;
    return z2 - log(max(coeff, 1e-12f));
  }
  float tail2 = rf_erfc_pos(b * 0.7071067812f);
  float phi = kInvSqrt2Pi * exp(-z2);
  float p_adj = 2.0f * phi * (b - (b > 1.0f ? 1.0f / b : 0.0f)) * m + 2.0f * tail2;
  p_adj = clamp(p_adj, 1e-35f, 1.0f);
  return -log(p_adj);
}

kernel void ranger_compute_node_stats(
    device const ActiveNodeMetal* active [[buffer(0)]],
    device const int* d_row_idx [[buffer(1)]],
    device const ushort* d_inbag [[buffer(2)]],
    device const float* d_y [[buffer(3)]],
    device const float* d_y_log [[buffer(4)]],
    device const float* d_y_log1m [[buffer(5)]],
    device const float* d_class_w [[buffer(6)]],
    device NodeStatMetal* d_stats [[buffer(7)]],
    device float* d_node_cls [[buffer(8)]],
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
  const ulong b_off = (ulong)node.b * (ulong)p.n_rows;
  device const int* rows_b = d_row_idx + b_off;
  device const ushort* inbag_b = d_inbag + b_off;

  threadgroup float2 s_b0[256];
  threadgroup float2 s_b1[256];
  threadgroup float2 s_b2[256];
  threadgroup float2 s_b3[256];
  threadgroup float2 s_b4[256];
  threadgroup int s_cnt[256];
  threadgroup atomic_uint tg_cls_cnt[64];

  if (p.is_reg != 0) {
    float2 tw = float2(0.0f, 0.0f);
    float2 tsy = float2(0.0f, 0.0f);
    float2 tsy2 = float2(0.0f, 0.0f);
    float2 tslogy = float2(0.0f, 0.0f);
    float2 tslog1my = float2(0.0f, 0.0f);
    int tcnt = 0;
    for (int i = st + (int)tid; i < en; i += (int)tgs) {
      const int r = rows_b[i];
      const int mult = (int)inbag_b[r];
      tcnt += mult;
      const float w = (float)mult;
      const float yv = d_y[r];
      tw = dd_add_f(tw, w);
      tsy = dd_add_f(tsy, w * yv);
      tsy2 = dd_add_f(tsy2, w * yv * yv);
      if (p.split_rule == kRangerSplitBeta) {
        tslogy = dd_add_f(tslogy, w * d_y_log[r]);
        tslog1my = dd_add_f(tslog1my, w * d_y_log1m[r]);
      }
    }
    s_b0[tid] = tw;
    s_b1[tid] = tsy;
    s_b2[tid] = tsy2;
    s_b3[tid] = tslogy;
    s_b4[tid] = tslog1my;
    s_cnt[tid] = tcnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tgs >> 1; stride > 0u; stride >>= 1) {
      if (tid < stride) {
        s_b0[tid] = dd_add(s_b0[tid], s_b0[tid + stride]);
        s_b1[tid] = dd_add(s_b1[tid], s_b1[tid + stride]);
        s_b2[tid] = dd_add(s_b2[tid], s_b2[tid + stride]);
        s_b3[tid] = dd_add(s_b3[tid], s_b3[tid + stride]);
        s_b4[tid] = dd_add(s_b4[tid], s_b4[tid + stride]);
        s_cnt[tid] += s_cnt[tid + stride];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
      NodeStatMetal out;
      const float2 pw_dd = s_b0[0];
      const float2 psy_dd = s_b1[0];
      const float2 psy2_dd = s_b2[0];
      const float pw = pw_dd.x + pw_dd.y;
      const float psy = psy_dd.x + psy_dd.y;
      const float psy2 = psy2_dd.x + psy2_dd.y;
      const float pslogy = s_b3[0].x + s_b3[0].y;
      const float pslog1my = s_b4[0].x + s_b4[0].y;
      const int total_cnt = s_cnt[0];
      const float2 mean_dd = (pw > 0.0f) ? dd_div(psy_dd, pw_dd) : float2(0.0f, 0.0f);
      const float2 var_dd = (pw > 0.0f) ? dd_sub(dd_div(psy2_dd, pw_dd), dd_mul(mean_dd, mean_dd))
                                        : float2(0.0f, 0.0f);
      const float mean_y = mean_dd.x + mean_dd.y;
      const float var = var_dd.x + var_dd.y;
      const bool pure = (var <= 1e-12f);
      const float2 pvar_s_dd = (pw > 0.0f) ? dd_div(dd_mul(psy_dd, psy_dd), pw_dd) : float2(0.0f, 0.0f);
      const float2 sse_dd = dd_sub(psy2_dd, pvar_s_dd);
      out.total_inbag_cnt = total_cnt;
      out.parent_w = pw;
      out.parent_sy = psy;
      out.parent_sy2 = psy2;
      out.parent_slogy = pslogy;
      out.parent_slog1my = pslog1my;
      out.mean_y = mean_y;
      out.parent_var_s = pvar_s_dd.x + pvar_s_dd.y;
      out.parent_beta_ll = (p.split_rule == kRangerSplitBeta)
                               ? rf_beta_ll(pw, psy, psy2, pslogy, pslog1my)
                               : 0.0f;
      out.parent_pois = (p.split_rule == kRangerSplitPoisson) ? rf_poisson_term(pw, psy) : 0.0f;
      out.parent_gini_s = 0.0f;
      out.parent_sigma2 = (pw > 1.0f) ? max((sse_dd.x + sse_dd.y) / (pw - 1.0f), 0.0f) : 0.0f;
      const int eff_min_node = max(2, p.min_node_size);
      out.can_split = (!pure && p.depth < p.max_depth && total_cnt >= eff_min_node && (en - st) >= 2) ? 1 : 0;
      out.pad0 = 0.0f;
      d_stats[s] = out;
    }
  } else {
    device float* cls_dst = d_node_cls + (ulong)s * (ulong)p.num_classes;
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
        float pw = 0.0f;
        int non_zero = 0;
        float sq = 0.0f;
        for (int c = 0; c < p.num_classes; ++c) {
          const float cv = (float)atomic_load_explicit(&tg_cls_cnt[c], memory_order_relaxed) * d_class_w[c];
          cls_dst[c] = cv;
          pw += cv;
          if (cv > 0.0f) ++non_zero;
          sq += cv * cv;
        }
        const int total_cnt = s_cnt[0];
        const bool pure = (non_zero <= 1);
        out.total_inbag_cnt = total_cnt;
        out.parent_w = pw;
        out.parent_sy = 0.0f;
        out.parent_sy2 = 0.0f;
        out.parent_slogy = 0.0f;
        out.parent_slog1my = 0.0f;
        out.mean_y = 0.0f;
        out.parent_var_s = 0.0f;
        out.parent_beta_ll = 0.0f;
        out.parent_pois = 0.0f;
        out.parent_gini_s = (pw > 0.0f) ? (sq / pw) : 0.0f;
        out.parent_sigma2 = 0.0f;
        const int eff_min_node = max(2, p.min_node_size);
        out.can_split = (!pure && p.depth < p.max_depth && total_cnt >= eff_min_node && (en - st) >= 2) ? 1 : 0;
        out.pad0 = 0.0f;
        d_stats[s] = out;
      }
    } else {
      int tcnt = 0;
      float2 tw = float2(0.0f, 0.0f);
      for (int i = st + (int)tid; i < en; i += (int)tgs) {
        const int r = rows_b[i];
        const int mult = (int)inbag_b[r];
        tcnt += mult;
        const int c = (int)d_y[r];
        if (c >= 0 && c < p.num_classes) {
          tw = dd_add_f(tw, (float)mult * d_class_w[c]);
        }
      }
      s_cnt[tid] = tcnt;
      s_b0[tid] = tw;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint stride = tgs >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) {
          s_cnt[tid] += s_cnt[tid + stride];
          s_b0[tid] = dd_add(s_b0[tid], s_b0[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      for (int c = 0; c < p.num_classes; ++c) {
        float2 tc = float2(0.0f, 0.0f);
        const float cw = d_class_w[c];
        for (int i = st + (int)tid; i < en; i += (int)tgs) {
          const int r = rows_b[i];
          if ((int)d_y[r] == c) {
            tc = dd_add_f(tc, (float)inbag_b[r] * cw);
          }
        }
        s_b1[tid] = tc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = tgs >> 1; stride > 0u; stride >>= 1) {
          if (tid < stride) {
            s_b1[tid] = dd_add(s_b1[tid], s_b1[tid + stride]);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
          cls_dst[c] = s_b1[0].x + s_b1[0].y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (tid == 0u) {
        NodeStatMetal out;
        const float pw = s_b0[0].x + s_b0[0].y;
        const int total_cnt = s_cnt[0];
        int non_zero = 0;
        float sq = 0.0f;
        for (int c = 0; c < p.num_classes; ++c) {
          float cv = cls_dst[c];
          if (cv > 0.0f) ++non_zero;
          sq += cv * cv;
        }
        const bool pure = (non_zero <= 1);
        out.total_inbag_cnt = total_cnt;
        out.parent_w = pw;
        out.parent_sy = 0.0f;
        out.parent_sy2 = 0.0f;
        out.parent_slogy = 0.0f;
        out.parent_slog1my = 0.0f;
        out.mean_y = 0.0f;
        out.parent_var_s = 0.0f;
        out.parent_beta_ll = 0.0f;
        out.parent_pois = 0.0f;
        out.parent_gini_s = (pw > 0.0f) ? (sq / pw) : 0.0f;
        out.parent_sigma2 = 0.0f;
        const int eff_min_node = max(2, p.min_node_size);
        out.can_split = (!pure && p.depth < p.max_depth && total_cnt >= eff_min_node && (en - st) >= 2) ? 1 : 0;
        out.pad0 = 0.0f;
        d_stats[s] = out;
      }
    }
  }
}

// Fast regression histogram kernel (variance, extratrees, maxstat, poisson):
// Only ~5.5 KB threadgroup memory and ZERO thread-private stack arrays -> high GPU occupancy.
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
    device const float* d_y_log [[buffer(10)]],
    device const float* d_y_log1m [[buffer(11)]],
    device CandSplitMetal* d_cand_out [[buffer(12)]],
    constant RangerHistParams& p [[buffer(13)]],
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
    if (tid == 0u) {
      d_cand_out[out_idx].score = -1e30f;
      d_cand_out[out_idx].imp_gain = 0.0f;
      d_cand_out[out_idx].feat_id = -1;
    }
    return;
  }

  const bool is_shadow = (feat_id >= p.n_features);
  const int real_f = is_shadow ? (feat_id - p.n_features) : feat_id;
  const int nbins = d_num_bins[real_f];
  if (nbins <= 1) {
    if (tid == 0u) {
      d_cand_out[out_idx].score = -1e30f;
      d_cand_out[out_idx].imp_gain = 0.0f;
      d_cand_out[out_idx].feat_id = -1;
    }
    return;
  }

  const ActiveNodeMetal node = spl_nodes[s_idx];
  const int orig_s = spl_orig_idx[s_idx];
  const NodeStatMetal pstat = d_stats[orig_s];
  const ulong b_off = (ulong)node.b * (ulong)p.n_rows;
  device const int* rows_b = d_row_idx + b_off;
  device const ushort* inbag_b = d_inbag + b_off;
  device const uchar* col_bins = d_bins + (ulong)real_f * (ulong)p.n_rows;
  const uint air_perm_seed = p.seed ^ ((uint)(node.tree_id + 1) * 0x9E3779B9u);
  const bool is_cat_order = (d_is_cat[real_f] != 0u && p.respect_unordered_factors == kRangerFactorOrder);

  // Compact TG memory (~5.5 KB): no per-thread stack spills!
  threadgroup atomic_uint tg_w[256];
  threadgroup atomic_uint tg_sy_lo[256];
  threadgroup atomic_uint tg_sy_hi[256];
  threadgroup float s_w[256];
  threadgroup float s_sy[256];
  threadgroup uchar s_order_bins[256];
  threadgroup float s_order_keys[256];
  threadgroup uchar s_et_mask[256];

  for (int b = (int)tid; b < nbins; b += (int)tgs) {
    atomic_store_explicit(&tg_w[b], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sy_lo[b], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sy_hi[b], 0u, memory_order_relaxed);
  }
  if (tid == 0u) {
    atomic_store_explicit(&tg_w[kRangerMissingBin], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sy_lo[kRangerMissingBin], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_sy_hi[kRangerMissingBin], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int i = node.start + (int)tid; i < node.end; i += (int)tgs) {
    const int r = rows_b[i];
    const int src_r = is_shadow ? rf_feistel_permute(r, p.n_rows, p.feistel_bits, air_perm_seed, (uint)real_f) : r;
    const uint bin = (uint)col_bins[src_r];
    const uint mult = (uint)inbag_b[r];
    const float w = (float)mult;
    const float yv = d_y[r];
    atomic_fetch_add_explicit(&tg_w[bin], mult, memory_order_relaxed);
    tg_atomic_add_i64(&tg_sy_lo[bin], &tg_sy_hi[bin], (long)rint(w * yv * p.scale_y));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv_scale_y = 1.0f / p.scale_y;
  for (int b = (int)tid; b < nbins; b += (int)tgs) {
    s_w[b] = (float)atomic_load_explicit(&tg_w[b], memory_order_relaxed);
    s_sy[b] = tg_load_i64_scaled(&tg_sy_lo[b], &tg_sy_hi[b], inv_scale_y);
  }
  if (tid == 0u) {
    s_w[kRangerMissingBin] = (float)atomic_load_explicit(&tg_w[kRangerMissingBin], memory_order_relaxed);
    s_sy[kRangerMissingBin] = tg_load_i64_scaled(&tg_sy_lo[kRangerMissingBin], &tg_sy_hi[kRangerMissingBin], inv_scale_y);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid != 0u) return;

  CandSplitMetal best;
  best.score = -1e30f;
  best.imp_gain = 0.0f;
  best.feat_id = -1;
  best.bin_thr = 0u;
  best.default_left = 1u;
  best.is_cat = 0u;
  best.pad = 0u;
  for (int k = 0; k < 8; ++k) best.cat_mask[k] = 0u;

  int n_act = 0;
  for (int b = 0; b < nbins; ++b) {
    if (s_w[b] > 0.0f) {
      s_order_bins[n_act] = (uchar)b;
      if (is_cat_order) s_order_keys[n_act] = s_sy[b] / s_w[b];
      ++n_act;
    }
  }
  if (is_cat_order && n_act > 1) {
    for (int i = 1; i < n_act; ++i) {
      float ki = s_order_keys[i];
      uchar bi = s_order_bins[i];
      int j = i - 1;
      while (j >= 0 && (s_order_keys[j] > ki || (s_order_keys[j] == ki && s_order_bins[j] > bi))) {
        s_order_keys[j + 1] = s_order_keys[j];
        s_order_bins[j + 1] = s_order_bins[j];
        --j;
      }
      s_order_keys[j + 1] = ki;
      s_order_bins[j + 1] = bi;
    }
  }
  if (n_act <= 1) {
    d_cand_out[out_idx] = best;
    return;
  }

  if (p.split_rule == kRangerSplitExtraTrees) {
    for (int i = 0; i < n_act - 1; ++i) s_et_mask[i] = 0u;
    const int n_rs = (p.num_random_splits > 1) ? p.num_random_splits : 1;
    for (int k = 0; k < n_rs; ++k) {
      uint4 u = rf_philox4x32_10((uint)feat_id, (uint)node.nid, (uint)(node.tree_id * 131 + k),
                                 0xE77A7EE5u, p.seed, 0x9E3779B9u);
      s_et_mask[(int)(u.x % (uint)(n_act - 1))] = 1u;
    }
  }

  const float miss_w = s_w[kRangerMissingBin];
  const float miss_sy = s_sy[kRangerMissingBin];
  const int n_miss_dirs = (miss_w > 0.0f) ? 2 : 1;

  float2 pw_eff_dd = float2(miss_w, 0.0f);
  float2 psy_eff_dd = float2(miss_sy, 0.0f);
  for (int i = 0; i < n_act; ++i) {
    const int b = (int)s_order_bins[i];
    pw_eff_dd = dd_add_f(pw_eff_dd, s_w[b]);
    psy_eff_dd = dd_add_f(psy_eff_dd, s_sy[b]);
  }
  const float pw_eff = pw_eff_dd.x + pw_eff_dd.y;
  const float psy_eff = psy_eff_dd.x + psy_eff_dd.y;
  const float2 parent_var_s_dd =
      (pw_eff > 0.0f) ? dd_div(dd_mul(psy_eff_dd, psy_eff_dd), pw_eff_dd) : float2(0.0f, 0.0f);
  const float parent_mean = (pw_eff > 0.0f) ? (psy_eff / pw_eff) : 0.0f;
  const float parent_pois = (p.split_rule == kRangerSplitPoisson) ? rf_poisson_term(pw_eff, psy_eff) : 0.0f;
  const float maxstat_thresh = (p.alpha < 1.0f) ? (-log(max(p.alpha, 1e-12f))) : 0.0f;

  float2 acc_w_dd = float2(0.0f, 0.0f);
  float2 acc_sy_dd = float2(0.0f, 0.0f);
  float feat_max_t = -1.0f;
  float feat_p_first = 1.0f;
  float feat_p_last = 0.0f;
  int feat_best_pos = -1;
  uchar feat_best_def_left = 1u;
  float feat_best_imp = 0.0f;

  for (int pos = 0; pos < n_act - 1; ++pos) {
    const int b = (int)s_order_bins[pos];
    acc_w_dd = dd_add_f(acc_w_dd, s_w[b]);
    acc_sy_dd = dd_add_f(acc_sy_dd, s_sy[b]);
    if (p.split_rule == kRangerSplitExtraTrees && s_et_mask[pos] == 0u) continue;

    for (int md = 0; md < n_miss_dirs; ++md) {
      const bool m_left = (md == 1);
      const float2 lw_dd = m_left ? dd_add_f(acc_w_dd, miss_w) : acc_w_dd;
      const float2 rw_dd = dd_sub(pw_eff_dd, lw_dd);
      const float lw = lw_dd.x + lw_dd.y;
      const float rw = rw_dd.x + rw_dd.y;
      if (!(lw >= 1.0f && rw >= 1.0f)) continue;

      const float2 lsy_dd = m_left ? dd_add_f(acc_sy_dd, miss_sy) : acc_sy_dd;
      const float2 rsy_dd = dd_sub(psy_eff_dd, lsy_dd);
      const float lsy = lsy_dd.x + lsy_dd.y;
      const float rsy = rsy_dd.x + rsy_dd.y;
      const float2 vg_dd = dd_sub(dd_add(dd_div(dd_mul(lsy_dd, lsy_dd), lw_dd),
                                         dd_div(dd_mul(rsy_dd, rsy_dd), rw_dd)),
                                  parent_var_s_dd);
      const float var_gain = vg_dd.x + vg_dd.y;

      if (p.split_rule == kRangerSplitMaxstat) {
        const float prop = lw / pw_eff;
        if (prop < p.minprop || prop > 1.0f - p.minprop) continue;
        const float centered = lsy - lw * parent_mean;
        const float denom = sqrt(pstat.parent_sigma2 * (lw * rw / pw_eff));
        if (!(denom > 1e-12f)) continue;
        const float t_stat = abs(centered) / denom;
        if (prop < feat_p_first) feat_p_first = prop;
        if (prop > feat_p_last) feat_p_last = prop;
        if (t_stat > feat_max_t) {
          feat_max_t = t_stat;
          feat_best_pos = pos;
          feat_best_def_left = m_left ? 1u : 0u;
          feat_best_imp = var_gain;
        }
        continue;
      }

      float cand_score;
      float cand_imp;
      if (p.split_rule == kRangerSplitPoisson) {
        cand_score = rf_poisson_term(lw, lsy) + rf_poisson_term(rw, rsy) - parent_pois;
        cand_imp = max(cand_score, 0.0f);
      } else {
        cand_score = var_gain;
        cand_imp = max(var_gain, 0.0f);
      }

      if (cand_score > 1e-12f && cand_score > best.score) {
        best.score = cand_score;
        best.imp_gain = cand_imp;
        best.feat_id = feat_id;
        best.default_left = m_left ? 1u : 0u;
        best.is_cat = is_cat_order ? 1u : 0u;
        best.bin_thr = s_order_bins[pos];
        if (is_cat_order) {
          for (int k = 0; k < 8; ++k) best.cat_mask[k] = 0u;
          for (int k = 0; k <= pos; ++k) {
            rf_cat_set(best.cat_mask, s_order_bins[k]);
          }
        }
      }
    }
  }

  if (p.split_rule == kRangerSplitMaxstat && feat_best_pos >= 0 && feat_max_t > 0.0f) {
    const float neg_log_p = rf_maxstat_neg_log_p(feat_max_t, feat_p_first, feat_p_last);
    if (neg_log_p >= maxstat_thresh) {
      best.score = neg_log_p;
      best.imp_gain = max(feat_best_imp, 0.0f);
      best.feat_id = feat_id;
      best.default_left = feat_best_def_left;
      best.is_cat = is_cat_order ? 1u : 0u;
      best.bin_thr = s_order_bins[feat_best_pos];
      if (is_cat_order) {
        for (int k = 0; k < 8; ++k) best.cat_mask[k] = 0u;
        for (int k = 0; k <= feat_best_pos; ++k) {
          rf_cat_set(best.cat_mask, s_order_bins[k]);
        }
      }
    }
  }
  d_cand_out[out_idx] = best;
}

// Beta regression histogram kernel (double-double Beta log-likelihood, 15 KB TG mem, zero stack spills).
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
    device const float* d_y_log [[buffer(10)]],
    device const float* d_y_log1m [[buffer(11)]],
    device CandSplitMetal* d_cand_out [[buffer(12)]],
    constant RangerHistParams& p [[buffer(13)]],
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
    if (tid == 0u) {
      d_cand_out[out_idx].score = -1e30f;
      d_cand_out[out_idx].imp_gain = 0.0f;
      d_cand_out[out_idx].feat_id = -1;
    }
    return;
  }

  const bool is_shadow = (feat_id >= p.n_features);
  const int real_f = is_shadow ? (feat_id - p.n_features) : feat_id;
  const int nbins = d_num_bins[real_f];
  if (nbins <= 1) {
    if (tid == 0u) {
      d_cand_out[out_idx].score = -1e30f;
      d_cand_out[out_idx].imp_gain = 0.0f;
      d_cand_out[out_idx].feat_id = -1;
    }
    return;
  }

  const ActiveNodeMetal node = spl_nodes[s_idx];
  const ulong b_off = (ulong)node.b * (ulong)p.n_rows;
  device const int* rows_b = d_row_idx + b_off;
  device const ushort* inbag_b = d_inbag + b_off;
  device const uchar* col_bins = d_bins + (ulong)real_f * (ulong)p.n_rows;
  const uint air_perm_seed = p.seed ^ ((uint)(node.tree_id + 1) * 0x9E3779B9u);
  const bool is_cat_order = (d_is_cat[real_f] != 0u && p.respect_unordered_factors == kRangerFactorOrder);

  threadgroup atomic_uint tg_w[256];
  threadgroup atomic_uint tg_sy_lo[256];
  threadgroup atomic_uint tg_sy_hi[256];
  threadgroup atomic_uint tg_sy2_lo[256];
  threadgroup atomic_uint tg_sy2_hi[256];
  threadgroup atomic_uint tg_sl_lo[256];
  threadgroup atomic_uint tg_sl_hi[256];
  threadgroup atomic_uint tg_sl1_lo[256];
  threadgroup atomic_uint tg_sl1_hi[256];
  threadgroup float s_w[256];
  threadgroup float s_sy[256];
  threadgroup float s_sy2[256];
  threadgroup float s_slogy[256];
  threadgroup float s_slog1my[256];
  threadgroup uchar s_order_bins[256];
  threadgroup float s_order_keys[256];

  for (int b = (int)tid; b < nbins; b += (int)tgs) {
    atomic_store_explicit(&tg_w[b], 0u, memory_order_relaxed);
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
    const float w = (float)mult;
    const float yv = d_y[r];
    atomic_fetch_add_explicit(&tg_w[bin], mult, memory_order_relaxed);
    tg_atomic_add_i64(&tg_sy_lo[bin], &tg_sy_hi[bin], (long)rint(w * yv * p.scale_y));
    tg_atomic_add_i64(&tg_sy2_lo[bin], &tg_sy2_hi[bin], (long)rint(w * yv * yv * p.scale_y2));
    tg_atomic_add_i64(&tg_sl_lo[bin], &tg_sl_hi[bin], (long)rint(w * d_y_log[r] * p.scale_logy));
    tg_atomic_add_i64(&tg_sl1_lo[bin], &tg_sl1_hi[bin], (long)rint(w * d_y_log1m[r] * p.scale_log1my));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int b = (int)tid; b < nbins; b += (int)tgs) {
    s_w[b] = (float)atomic_load_explicit(&tg_w[b], memory_order_relaxed);
    s_sy[b] = tg_load_i64_scaled(&tg_sy_lo[b], &tg_sy_hi[b], 1.0f / p.scale_y);
    s_sy2[b] = tg_load_i64_scaled(&tg_sy2_lo[b], &tg_sy2_hi[b], 1.0f / p.scale_y2);
    s_slogy[b] = tg_load_i64_scaled(&tg_sl_lo[b], &tg_sl_hi[b], 1.0f / p.scale_logy);
    s_slog1my[b] = tg_load_i64_scaled(&tg_sl1_lo[b], &tg_sl1_hi[b], 1.0f / p.scale_log1my);
  }
  if (tid == 0u) {
    s_w[kRangerMissingBin] = (float)atomic_load_explicit(&tg_w[kRangerMissingBin], memory_order_relaxed);
    s_sy[kRangerMissingBin] = tg_load_i64_scaled(&tg_sy_lo[kRangerMissingBin], &tg_sy_hi[kRangerMissingBin], 1.0f / p.scale_y);
    s_sy2[kRangerMissingBin] = tg_load_i64_scaled(&tg_sy2_lo[kRangerMissingBin], &tg_sy2_hi[kRangerMissingBin], 1.0f / p.scale_y2);
    s_slogy[kRangerMissingBin] = tg_load_i64_scaled(&tg_sl_lo[kRangerMissingBin], &tg_sl_hi[kRangerMissingBin], 1.0f / p.scale_logy);
    s_slog1my[kRangerMissingBin] = tg_load_i64_scaled(&tg_sl1_lo[kRangerMissingBin], &tg_sl1_hi[kRangerMissingBin], 1.0f / p.scale_log1my);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid != 0u) return;

  CandSplitMetal best;
  best.score = -1e30f;
  best.imp_gain = 0.0f;
  best.feat_id = -1;
  best.bin_thr = 0u;
  best.default_left = 1u;
  best.is_cat = 0u;
  best.pad = 0u;
  for (int k = 0; k < 8; ++k) best.cat_mask[k] = 0u;

  int n_act = 0;
  for (int b = 0; b < nbins; ++b) {
    if (s_w[b] > 0.0f) {
      s_order_bins[n_act] = (uchar)b;
      if (is_cat_order) s_order_keys[n_act] = s_sy[b] / s_w[b];
      ++n_act;
    }
  }
  if (is_cat_order && n_act > 1) {
    for (int i = 1; i < n_act; ++i) {
      float ki = s_order_keys[i];
      uchar bi = s_order_bins[i];
      int j = i - 1;
      while (j >= 0 && (s_order_keys[j] > ki || (s_order_keys[j] == ki && s_order_bins[j] > bi))) {
        s_order_keys[j + 1] = s_order_keys[j];
        s_order_bins[j + 1] = s_order_bins[j];
        --j;
      }
      s_order_keys[j + 1] = ki;
      s_order_bins[j + 1] = bi;
    }
  }
  if (n_act <= 1) {
    d_cand_out[out_idx] = best;
    return;
  }

  const float miss_w = s_w[kRangerMissingBin];
  const float miss_sy = s_sy[kRangerMissingBin];
  const float miss_sy2 = s_sy2[kRangerMissingBin];
  const float miss_slogy = s_slogy[kRangerMissingBin];
  const float miss_slog1my = s_slog1my[kRangerMissingBin];
  const int n_miss_dirs = (miss_w > 0.0f) ? 2 : 1;

  float pw_eff = miss_w;
  float psy_eff = miss_sy;
  float psy2_eff = miss_sy2;
  float pslogy_eff = miss_slogy;
  float pslog1my_eff = miss_slog1my;
  for (int i = 0; i < n_act; ++i) {
    const int b = (int)s_order_bins[i];
    pw_eff += s_w[b];
    psy_eff += s_sy[b];
    psy2_eff += s_sy2[b];
    pslogy_eff += s_slogy[b];
    pslog1my_eff += s_slog1my[b];
  }
  const float2 parent_beta_ll = rf_beta_ll_dd(float2(pw_eff, 0.0f), float2(psy_eff, 0.0f),
                                              float2(psy2_eff, 0.0f), float2(pslogy_eff, 0.0f),
                                              float2(pslog1my_eff, 0.0f));

  float acc_w = 0.0f, acc_sy = 0.0f, acc_sy2 = 0.0f, acc_slogy = 0.0f, acc_slog1my = 0.0f;
  for (int pos = 0; pos < n_act - 1; ++pos) {
    const int b = (int)s_order_bins[pos];
    acc_w += s_w[b];
    acc_sy += s_sy[b];
    acc_sy2 += s_sy2[b];
    acc_slogy += s_slogy[b];
    acc_slog1my += s_slog1my[b];

    for (int md = 0; md < n_miss_dirs; ++md) {
      const bool m_left = (md == 1);
      const float lw = acc_w + (m_left ? miss_w : 0.0f);
      const float rw = pw_eff - lw;
      if (!(lw >= 1.0f && rw >= 1.0f)) continue;
      const float lsy = acc_sy + (m_left ? miss_sy : 0.0f);
      const float rsy = psy_eff - lsy;
      const float lsy2 = acc_sy2 + (m_left ? miss_sy2 : 0.0f);
      const float lslogy = acc_slogy + (m_left ? miss_slogy : 0.0f);
      const float lslog1my = acc_slog1my + (m_left ? miss_slog1my : 0.0f);
      const float2 ll_l = rf_beta_ll_dd(float2(lw, 0.0f), float2(lsy, 0.0f), float2(lsy2, 0.0f),
                                        float2(lslogy, 0.0f), float2(lslog1my, 0.0f));
      const float2 ll_r = rf_beta_ll_dd(float2(rw, 0.0f), float2(rsy, 0.0f), float2(psy2_eff - lsy2, 0.0f),
                                        float2(pslogy_eff - lslogy, 0.0f), float2(pslog1my_eff - lslog1my, 0.0f));
      if (ll_l.x > -1e20f && ll_r.x > -1e20f) {
        float2 diff_dd = dd_sub(dd_add(ll_l, ll_r), parent_beta_ll);
        const float cand_score = diff_dd.x + diff_dd.y;
        if (cand_score > 1e-12f && cand_score > best.score) {
          best.score = cand_score;
          best.imp_gain = max(cand_score, 0.0f);
          best.feat_id = feat_id;
          best.default_left = m_left ? 1u : 0u;
          best.is_cat = is_cat_order ? 1u : 0u;
          best.bin_thr = s_order_bins[pos];
          if (is_cat_order) {
            for (int k = 0; k < 8; ++k) best.cat_mask[k] = 0u;
            for (int k = 0; k <= pos; ++k) {
              rf_cat_set(best.cat_mask, s_order_bins[k]);
            }
          }
        }
      }
    }
  }
  d_cand_out[out_idx] = best;
}

// Classification histogram kernel: uses native 32-bit atomic_uint bin-class counts
// (exact, 1 single pass for C <= 4, kTileC = 4, ~12.5 KB TG memory, zero stack spills).
kernel void ranger_hist_split_cls(
    device const ActiveNodeMetal* spl_nodes [[buffer(0)]],
    device const int* spl_orig_idx [[buffer(1)]],
    device const NodeStatMetal* d_stats [[buffer(2)]],
    device const float* d_node_cls [[buffer(3)]],
    device const int* d_cands [[buffer(4)]],
    device const uchar* d_bins [[buffer(5)]],
    device const int* d_num_bins [[buffer(6)]],
    device const uchar* d_is_cat [[buffer(7)]],
    device const int* d_row_idx [[buffer(8)]],
    device const ushort* d_inbag [[buffer(9)]],
    device const float* d_y [[buffer(10)]],
    device const float* d_class_w [[buffer(11)]],
    device CandSplitMetal* d_cand_out [[buffer(12)]],
    constant RangerHistParams& p [[buffer(13)]],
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
    if (tid == 0u) {
      d_cand_out[out_idx].score = -1e30f;
      d_cand_out[out_idx].imp_gain = 0.0f;
      d_cand_out[out_idx].feat_id = -1;
    }
    return;
  }

  const bool is_shadow = (feat_id >= p.n_features);
  const int real_f = is_shadow ? (feat_id - p.n_features) : feat_id;
  const int nbins = d_num_bins[real_f];
  if (nbins <= 1) {
    if (tid == 0u) {
      d_cand_out[out_idx].score = -1e30f;
      d_cand_out[out_idx].imp_gain = 0.0f;
      d_cand_out[out_idx].feat_id = -1;
    }
    return;
  }

  const ActiveNodeMetal node = spl_nodes[s_idx];
  const int orig_s = spl_orig_idx[s_idx];
  const NodeStatMetal pstat = d_stats[orig_s];
  const ulong b_off = (ulong)node.b * (ulong)p.n_rows;
  device const int* rows_b = d_row_idx + b_off;
  device const ushort* inbag_b = d_inbag + b_off;
  device const uchar* col_bins = d_bins + (ulong)real_f * (ulong)p.n_rows;
  const uint air_perm_seed = p.seed ^ ((uint)(node.tree_id + 1) * 0x9E3779B9u);
  const bool is_cat_order = (d_is_cat[real_f] != 0u && p.respect_unordered_factors == kRangerFactorOrder);

  const int kTileC = 4;
  // Total TG memory: 4 KB (tg_cls) + 5 KB (s_w, s_l/r_sq) + 1 KB (s_cat_key_num) + 1.5 KB (order/et) = ~11.5 KB!
  threadgroup atomic_uint tg_cls[256 * 4];
  threadgroup float s_w[256];
  threadgroup float s_l_sq_m0[256];
  threadgroup float s_r_sq_m0[256];
  threadgroup float s_l_sq_m1[256];
  threadgroup float s_r_sq_m1[256];
  threadgroup float s_cat_key_num[256];
  threadgroup uchar s_order_bins[256];
  threadgroup uchar s_et_mask[256];
  threadgroup int s_n_act;

  for (int b = (int)tid; b < nbins; b += (int)tgs) {
    s_w[b] = 0.0f;
    s_l_sq_m0[b] = 0.0f;
    s_r_sq_m0[b] = 0.0f;
    s_l_sq_m1[b] = 0.0f;
    s_r_sq_m1[b] = 0.0f;
    s_cat_key_num[b] = 0.0f;
  }
  if (tid == 0u) {
    s_w[kRangerMissingBin] = 0.0f;
    s_cat_key_num[kRangerMissingBin] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Fast single-pass path when C <= 4 (covers binary, 3-class, 4-class in 1 scan with native 32-bit atomics!).
  if (p.num_classes <= kTileC) {
    const int C = p.num_classes;
    for (int k = (int)tid; k < nbins * C; k += (int)tgs) {
      atomic_store_explicit(&tg_cls[k], 0u, memory_order_relaxed);
    }
    if ((int)tid < C) {
      atomic_store_explicit(&tg_cls[(int)kRangerMissingBin * C + (int)tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = node.start + (int)tid; i < node.end; i += (int)tgs) {
      const int r = rows_b[i];
      const int c = (int)d_y[r];
      if (c < 0 || c >= C) continue;
      const int src_r = is_shadow ? rf_feistel_permute(r, p.n_rows, p.feistel_bits, air_perm_seed, (uint)real_f) : r;
      const int bin = (int)col_bins[src_r];
      atomic_fetch_add_explicit(&tg_cls[bin * C + c], (uint)inbag_b[r], memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int b = (int)tid; b < nbins; b += (int)tgs) {
      float wb = 0.0f;
      float cnum = 0.0f;
      for (int c = 0; c < C; ++c) {
        const float wc = (float)atomic_load_explicit(&tg_cls[b * C + c], memory_order_relaxed) * d_class_w[c];
        wb += wc;
        cnum += (float)c * wc;
      }
      s_w[b] = wb;
      s_cat_key_num[b] = cnum;
    }
    if (tid == 0u) {
      float wm = 0.0f;
      for (int c = 0; c < C; ++c) {
        wm += (float)atomic_load_explicit(&tg_cls[(int)kRangerMissingBin * C + c], memory_order_relaxed) * d_class_w[c];
      }
      s_w[kRangerMissingBin] = wm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid != 0u) return;

    int n_act = 0;
    for (int b = 0; b < nbins; ++b) {
      if (s_w[b] > 0.0f) {
        s_order_bins[n_act] = (uchar)b;
        if (is_cat_order) s_l_sq_m0[n_act] = s_cat_key_num[b] / s_w[b];
        ++n_act;
      }
    }
    if (is_cat_order && n_act > 1) {
      for (int i = 1; i < n_act; ++i) {
        float ki = s_l_sq_m0[i];
        uchar bi = s_order_bins[i];
        int j = i - 1;
        while (j >= 0 && (s_l_sq_m0[j] > ki || (s_l_sq_m0[j] == ki && s_order_bins[j] > bi))) {
          s_l_sq_m0[j + 1] = s_l_sq_m0[j];
          s_order_bins[j + 1] = s_order_bins[j];
          --j;
        }
        s_l_sq_m0[j + 1] = ki;
        s_order_bins[j + 1] = bi;
      }
    }
    if (n_act <= 1) {
      d_cand_out[out_idx].score = -1e30f;
      d_cand_out[out_idx].imp_gain = 0.0f;
      d_cand_out[out_idx].feat_id = -1;
      return;
    }

    if (p.split_rule == kRangerSplitExtraTrees) {
      for (int i = 0; i < n_act - 1; ++i) s_et_mask[i] = 0u;
      const int n_rs = (p.num_random_splits > 1) ? p.num_random_splits : 1;
      for (int k = 0; k < n_rs; ++k) {
        uint4 u = rf_philox4x32_10((uint)feat_id, (uint)node.nid, (uint)(node.tree_id * 131 + k),
                                   0xE77A7EE5u, p.seed, 0x9E3779B9u);
        s_et_mask[(int)(u.x % (uint)(n_act - 1))] = 1u;
      }
    }

    // Zero s_l_sq_m0 after reusing it as sort key
    for (int pos = 0; pos < n_act; ++pos) s_l_sq_m0[pos] = 0.0f;

    float miss_c[4];
    float pc[4];
    for (int c = 0; c < C; ++c) {
      miss_c[c] = (float)atomic_load_explicit(&tg_cls[(int)kRangerMissingBin * C + c], memory_order_relaxed) * d_class_w[c];
      float tot = miss_c[c];
      for (int pos = 0; pos < n_act; ++pos) {
        const int b = (int)s_order_bins[pos];
        tot += (float)atomic_load_explicit(&tg_cls[b * C + c], memory_order_relaxed) * d_class_w[c];
      }
      pc[c] = tot;
    }

    const float miss_w = s_w[kRangerMissingBin];
    const int n_miss_dirs = (miss_w > 0.0f) ? 2 : 1;
    float pw_eff = miss_w;
    for (int pos = 0; pos < n_act; ++pos) pw_eff += s_w[s_order_bins[pos]];
    const float parent_gini_s = pstat.parent_gini_s;
    device const float* parent_cls = d_node_cls + (ulong)orig_s * (ulong)C;

    CandSplitMetal best;
    best.score = -1e30f;
    best.imp_gain = 0.0f;
    best.feat_id = -1;
    best.bin_thr = 0u;
    best.default_left = 1u;
    best.is_cat = 0u;
    best.pad = 0u;
    for (int k = 0; k < 8; ++k) best.cat_mask[k] = 0u;

    float acc_w = 0.0f;
    float acc_c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int pos = 0; pos < n_act - 1; ++pos) {
      const int b = (int)s_order_bins[pos];
      acc_w += s_w[b];
      for (int c = 0; c < C; ++c) {
        acc_c[c] += (float)atomic_load_explicit(&tg_cls[b * C + c], memory_order_relaxed) * d_class_w[c];
      }
      if (p.split_rule == kRangerSplitExtraTrees && s_et_mask[pos] == 0u) continue;

      for (int md = 0; md < n_miss_dirs; ++md) {
        const bool m_left = (md == 1);
        const float lw = acc_w + (m_left ? miss_w : 0.0f);
        const float rw = pw_eff - lw;
        if (!(lw >= 1.0f && rw >= 1.0f)) continue;

        float l_sq = 0.0f;
        float r_sq = 0.0f;
        for (int c = 0; c < C; ++c) {
          const float lc = acc_c[c] + (m_left ? miss_c[c] : 0.0f);
          const float rc = pc[c] - lc;
          l_sq += lc * lc;
          r_sq += rc * rc;
        }
        const float gini_gain = (l_sq / lw + r_sq / rw) - parent_gini_s;
        float cand_score = gini_gain;
        float cand_imp = max(gini_gain, 0.0f);
        if (p.split_rule == kRangerSplitHellinger && C == 2) {
          const float l0 = acc_c[0] + (m_left ? miss_c[0] : 0.0f);
          const float l1 = acc_c[1] + (m_left ? miss_c[1] : 0.0f);
          cand_score = rf_hellinger_score(l0, l1, parent_cls[0], parent_cls[1]);
        }

        if (cand_score > 1e-12f && cand_score > best.score) {
          best.score = cand_score;
          best.imp_gain = cand_imp;
          best.feat_id = feat_id;
          best.default_left = m_left ? 1u : 0u;
          best.is_cat = is_cat_order ? 1u : 0u;
          best.bin_thr = (uchar)b;
          if (is_cat_order) {
            for (int k = 0; k < 8; ++k) best.cat_mask[k] = 0u;
            for (int k = 0; k <= pos; ++k) {
              rf_cat_set(best.cat_mask, s_order_bins[k]);
            }
          }
        }
      }
    }
    d_cand_out[out_idx] = best;
    return;
  }

  // General C > 4 tiled path (4 classes per tile, native 32-bit atomic_uint).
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
      float wb = 0.0f;
      float cnum = 0.0f;
      for (int lc = 0; lc < tile_n; ++lc) {
        const int c = c_base + lc;
        const float wc = (float)atomic_load_explicit(&tg_cls[b * tile_n + lc], memory_order_relaxed) * d_class_w[c];
        wb += wc;
        cnum += (float)c * wc;
      }
      s_w[b] += wb;
      s_cat_key_num[b] += cnum;
    }
    if (tid == 0u) {
      float wm = 0.0f;
      for (int lc = 0; lc < tile_n; ++lc) {
        wm += (float)atomic_load_explicit(&tg_cls[(int)kRangerMissingBin * tile_n + lc], memory_order_relaxed) *
              d_class_w[c_base + lc];
      }
      s_w[kRangerMissingBin] += wm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    int n_act = 0;
    for (int b = 0; b < nbins; ++b) {
      if (s_w[b] > 0.0f) {
        s_order_bins[n_act] = (uchar)b;
        if (is_cat_order) s_l_sq_m0[n_act] = s_cat_key_num[b] / s_w[b];
        ++n_act;
      }
    }
    if (is_cat_order && n_act > 1) {
      for (int i = 1; i < n_act; ++i) {
        float ki = s_l_sq_m0[i];
        uchar bi = s_order_bins[i];
        int j = i - 1;
        while (j >= 0 && (s_l_sq_m0[j] > ki || (s_l_sq_m0[j] == ki && s_order_bins[j] > bi))) {
          s_l_sq_m0[j + 1] = s_l_sq_m0[j];
          s_order_bins[j + 1] = s_order_bins[j];
          --j;
        }
        s_l_sq_m0[j + 1] = ki;
        s_order_bins[j + 1] = bi;
      }
    }
    for (int pos = 0; pos < n_act; ++pos) s_l_sq_m0[pos] = 0.0f;
    s_n_act = n_act;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int n_act = s_n_act;
  if (n_act <= 1) {
    if (tid == 0u) {
      d_cand_out[out_idx].score = -1e30f;
      d_cand_out[out_idx].imp_gain = 0.0f;
      d_cand_out[out_idx].feat_id = -1;
    }
    return;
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

    if (tid == 0u) {
      for (int lc = 0; lc < tile_n; ++lc) {
        const float cw = d_class_w[c_base + lc];
        const float miss_c = (float)atomic_load_explicit(&tg_cls[(int)kRangerMissingBin * tile_n + lc], memory_order_relaxed) * cw;
        float pc = miss_c;
        for (int pos = 0; pos < n_act; ++pos) {
          const int b = (int)s_order_bins[pos];
          pc += (float)atomic_load_explicit(&tg_cls[b * tile_n + lc], memory_order_relaxed) * cw;
        }
        float acc_c = 0.0f;
        for (int pos = 0; pos < n_act - 1; ++pos) {
          const int b = (int)s_order_bins[pos];
          acc_c += (float)atomic_load_explicit(&tg_cls[b * tile_n + lc], memory_order_relaxed) * cw;
          const float rc0 = pc - acc_c;
          s_l_sq_m0[pos] += acc_c * acc_c;
          s_r_sq_m0[pos] += rc0 * rc0;
          const float lc1 = acc_c + miss_c;
          const float rc1 = pc - lc1;
          s_l_sq_m1[pos] += lc1 * lc1;
          s_r_sq_m1[pos] += rc1 * rc1;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid != 0u) return;

  CandSplitMetal best;
  best.score = -1e30f;
  best.imp_gain = 0.0f;
  best.feat_id = -1;
  best.bin_thr = 0u;
  best.default_left = 1u;
  best.is_cat = 0u;
  best.pad = 0u;
  for (int k = 0; k < 8; ++k) best.cat_mask[k] = 0u;

  if (p.split_rule == kRangerSplitExtraTrees) {
    for (int i = 0; i < n_act - 1; ++i) s_et_mask[i] = 0u;
    const int n_rs = (p.num_random_splits > 1) ? p.num_random_splits : 1;
    for (int k = 0; k < n_rs; ++k) {
      uint4 u = rf_philox4x32_10((uint)feat_id, (uint)node.nid, (uint)(node.tree_id * 131 + k),
                                 0xE77A7EE5u, p.seed, 0x9E3779B9u);
      s_et_mask[(int)(u.x % (uint)(n_act - 1))] = 1u;
    }
  }

  const float miss_w = s_w[kRangerMissingBin];
  const int n_miss_dirs = (miss_w > 0.0f) ? 2 : 1;
  float pw_eff = miss_w;
  for (int pos = 0; pos < n_act; ++pos) pw_eff += s_w[s_order_bins[pos]];
  const float parent_gini_s = pstat.parent_gini_s;

  float acc_w = 0.0f;
  for (int pos = 0; pos < n_act - 1; ++pos) {
    const int b = (int)s_order_bins[pos];
    acc_w += s_w[b];
    if (p.split_rule == kRangerSplitExtraTrees && s_et_mask[pos] == 0u) continue;

    for (int md = 0; md < n_miss_dirs; ++md) {
      const bool m_left = (md == 1);
      const float lw = acc_w + (m_left ? miss_w : 0.0f);
      const float rw = pw_eff - lw;
      if (!(lw >= 1.0f && rw >= 1.0f)) continue;

      const float l_sq = m_left ? s_l_sq_m1[pos] : s_l_sq_m0[pos];
      const float r_sq = m_left ? s_r_sq_m1[pos] : s_r_sq_m0[pos];
      const float gini_gain = (l_sq / lw + r_sq / rw) - parent_gini_s;

      if (gini_gain > 1e-12f && gini_gain > best.score) {
        best.score = gini_gain;
        best.imp_gain = max(gini_gain, 0.0f);
        best.feat_id = feat_id;
        best.default_left = m_left ? 1u : 0u;
        best.is_cat = is_cat_order ? 1u : 0u;
        best.bin_thr = (uchar)b;
        if (is_cat_order) {
          for (int k = 0; k < 8; ++k) best.cat_mask[k] = 0u;
          for (int k = 0; k <= pos; ++k) {
            rf_cat_set(best.cat_mask, s_order_bins[k]);
          }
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
  CandSplitMetal best;
  best.score = -1e30f;
  best.imp_gain = 0.0f;
  best.feat_id = -1;
  best.bin_thr = 0u;
  best.default_left = 1u;
  best.is_cat = 0u;
  best.pad = 0u;
  for (int k = 0; k < 8; ++k) best.cat_mask[k] = 0u;

  for (int ck = 0; ck < p.max_cands; ++ck) {
    const CandSplitMetal c = d_cand_out[base + ck];
    if (c.feat_id >= 0 &&
        (c.score > best.score ||
         (c.score == best.score && (best.feat_id < 0 || c.feat_id < best.feat_id)))) {
      best = c;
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

float ComputeFixedPointScaleMetal(double max_abs_val, int64_t max_total_weight) {
  const double bound = std::max(max_abs_val, 1e-30) * static_cast<double>(std::max<int64_t>(1, max_total_weight));
  int exp_val = 0;
  std::frexp(bound, &exp_val);
  // Keep per-entry float32 product (w * val * scale) representable and total int64 sum < 2^52.
  int shift = 48 - exp_val;
  if (shift > 60) shift = 60;
  if (shift < -60) shift = -60;
  return static_cast<float>(std::ldexp(1.0, shift));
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

id<MTLComputePipelineState> GetRangerPSO(const char* name) {
  void* raw = metal::MetalContext::Instance().GetOrCreatePipeline(
      kRangerMetalLibKey, kRangerMetalMSL, name, metal::MetalMathMode::kSafe);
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
                                                        const RangerParams& params) {
  if (input.x == nullptr || input.y == nullptr || input.n_rows <= 0 || input.n_features <= 0) {
    Log::Fatal("FitRangerForestMetal: x, y must be non-null and n_rows, n_features > 0.");
  }
  if (params.split_rule == kRangerSplitGeurts) {
    return ranger_detail::FitGeurtsForestMetal(input, params);
  }
  if (params.min_bucket > 1 || params.min_weight_fraction != 0.0 ||
      params.num_draws != 0 || input.sample_weights != nullptr) {
    Log::Fatal("min_bucket, min_weight_fraction, num_draws and sample_weights need split_rule=geurts.");
  }
  if (params.sklearn_rules != 0) {
    Log::Fatal("FitRangerForestMetal does not support sklearn_rules.");
  }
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
  const int32_t max_depth =
      (params.max_depth > 0) ? std::min(params.max_depth, ranger_detail::kMaxDepthCap) : ranger_detail::kMaxDepthCap;
  const int32_t min_node_size = std::max(1, params.min_node_size);
  const int32_t feistel_bits = RFComputeFeistelBits(n);

  ranger_detail::BinnedRangerData binned = ranger_detail::BinRangerFeatures(input, params.max_bin, n_threads);

  std::vector<float> class_w(static_cast<size_t>(C), 1.0f);
  double max_cw = 1.0;
  if (input.class_weights != nullptr && !is_reg) {
    for (int32_t c = 0; c < C; ++c) {
      const double cw = std::max(0.0, input.class_weights[c]);
      class_w[static_cast<size_t>(c)] = static_cast<float>(cw);
      max_cw = std::max(max_cw, cw);
    }
  }

  std::vector<float> y_upload(static_cast<size_t>(n));
  std::vector<float> y_log, y_log1m;
  const bool center_y = is_reg && (params.split_rule != kRangerSplitBeta && params.split_rule != kRangerSplitPoisson);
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
      const double yc = std::isfinite(input.y[r]) ? (static_cast<double>(input.y[r]) - y_offset) : 0.0;
      y_upload[static_cast<size_t>(r)] = static_cast<float>(yc);
      const double ay = std::fabs(yc);
      if (ay > max_abs_y) max_abs_y = ay;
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
        y_log[static_cast<size_t>(r)] = static_cast<float>(ly);
        y_log1m[static_cast<size_t>(r)] = static_cast<float>(l1my);
        max_abs_logy = std::max(max_abs_logy, std::fabs(ly));
        max_abs_log1my = std::max(max_abs_log1my, std::fabs(l1my));
      }
    }
  } else {
    std::memcpy(y_upload.data(), input.y, static_cast<size_t>(n) * sizeof(float));
    max_abs_y = 1.0;
  }

  const int64_t max_total_w = static_cast<int64_t>(n) * 16LL;
  const float scale_y = ComputeFixedPointScaleMetal(max_abs_y, max_total_w);
  const float scale_y2 = ComputeFixedPointScaleMetal(max_abs_y2, max_total_w);
  const float scale_logy = ComputeFixedPointScaleMetal(max_abs_logy, max_total_w);
  const float scale_log1my = ComputeFixedPointScaleMetal(max_abs_log1my, max_total_w);
  const float scale_cw = ComputeFixedPointScaleMetal(max_cw, max_total_w);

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

  const int32_t max_b_by_mem = std::max<int32_t>(1, static_cast<int32_t>((128 * 1024 * 1024) / std::max<int32_t>(1, n)));
  const int32_t batch_size = std::min<int32_t>(T, std::min<int32_t>(256, max_b_by_mem));
  const int32_t max_cands =
      std::max<int32_t>(1, (air_mode ? 2 : 1) * static_cast<int32_t>(always_list.size()) +
                               std::min<int32_t>(mtry, (air_mode ? 2 : 1) * static_cast<int32_t>(non_always_pool.size())));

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
               : "ranger_hist_split_cls";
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
    id<MTLBuffer> buf_y_log = AllocShared(dev, std::max<size_t>(1, y_log.size()) * sizeof(float));
    id<MTLBuffer> buf_y_log1m = AllocShared(dev, std::max<size_t>(1, y_log1m.size()) * sizeof(float));
    if (!y_log.empty()) {
      std::memcpy(buf_y_log.contents, y_log.data(), y_log.size() * sizeof(float));
      std::memcpy(buf_y_log1m.contents, y_log1m.data(), y_log1m.size() * sizeof(float));
    }
    id<MTLBuffer> buf_class_w = AllocShared(dev, class_w.size() * sizeof(float));
    std::memcpy(buf_class_w.contents, class_w.data(), class_w.size() * sizeof(float));

    id<MTLBuffer> buf_inbag = nil;
    id<MTLBuffer> buf_row_idx = nil;
    id<MTLBuffer> buf_row_tmp = nil;
    id<MTLBuffer> buf_active = nil;
    id<MTLBuffer> buf_spl_nodes = nil;
    id<MTLBuffer> buf_spl_orig_idx = nil;
    id<MTLBuffer> buf_stats = nil;
    id<MTLBuffer> buf_node_cls = AllocShared(dev, 16);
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
        active.push_back(ActiveNodeMetal{b, t0 + b, root_id, 0, root_len[static_cast<size_t>(b)]});
      }

      std::vector<std::vector<std::pair<int32_t, std::pair<int32_t, int32_t>>>> quant_leaf_ranges(static_cast<size_t>(B));

      for (int32_t depth = 0; depth <= max_depth && !active.empty(); ++depth) {
        const int32_t n_act = static_cast<int32_t>(active.size());
        EnsureShared(dev, buf_active, active.size() * sizeof(ActiveNodeMetal));
        std::memcpy(buf_active.contents, active.data(), active.size() * sizeof(ActiveNodeMetal));
        EnsureShared(dev, buf_stats, active.size() * sizeof(NodeStatMetal));
        if (!is_reg) {
          EnsureShared(dev, buf_node_cls, active.size() * static_cast<size_t>(C) * sizeof(float));
        }

        int32_t max_act_len = 0;
        for (const auto& act : active) {
          const int32_t len = act.end - act.start;
          if (len > max_act_len) max_act_len = len;
        }
        const NSUInteger stats_tg = (max_act_len <= 256) ? 64u : 256u;

        RangerStatsParams sp{n_act, n, C, is_reg ? 1 : 0, params.split_rule, min_node_size, depth, max_depth};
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
        const float* h_node_cls = reinterpret_cast<const float*>(buf_node_cls.contents);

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
            tree.node_values[static_cast<size_t>(node.nid)] = y_offset + static_cast<double>(st.mean_y);
          } else {
            const double pw = static_cast<double>(st.parent_w);
            const double inv_w = (pw > 0.0) ? (1.0 / pw) : (1.0 / static_cast<double>(C));
            for (int32_t c = 0; c < C; ++c) {
              tree.node_values[static_cast<size_t>(node.nid) * static_cast<size_t>(C) + static_cast<size_t>(c)] =
                  (pw > 0.0)
                      ? (static_cast<double>(h_node_cls[static_cast<size_t>(s) * static_cast<size_t>(C) + static_cast<size_t>(c)]) * inv_w)
                      : inv_w;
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
        constexpr int64_t kMaxRowCandWorkPerCB = 64000000LL;
        const float alpha_clamped = static_cast<float>(std::max(1e-12, std::min(1.0, params.alpha)));
        std::vector<ActiveNodeMetal> next_active;
        next_active.reserve(spl_nodes.size() * 2);

        for (int32_t c0 = 0; c0 < static_cast<int32_t>(spl_nodes.size());) {
          int32_t n_spl = 0;
          int64_t chunk_work = 0;
          const int32_t rem = static_cast<int32_t>(spl_nodes.size()) - c0;
          while (n_spl < rem && n_spl < kMaxChunk) {
            const int64_t w = static_cast<int64_t>(
                spl_nodes[static_cast<size_t>(c0 + n_spl)].end - spl_nodes[static_cast<size_t>(c0 + n_spl)].start) *
                static_cast<int64_t>(max_cands);
            if (n_spl > 0 && chunk_work + w > kMaxRowCandWorkPerCB) break;
            chunk_work += w;
            ++n_spl;
          }
          const size_t cand_count = static_cast<size_t>(n_spl) * static_cast<size_t>(max_cands);
          int32_t max_spl_len = 0;
          for (int32_t i = 0; i < n_spl; ++i) {
            const int32_t len = spl_nodes[static_cast<size_t>(c0 + i)].end - spl_nodes[static_cast<size_t>(c0 + i)].start;
            if (len > max_spl_len) max_spl_len = len;
          }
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
              ranger_detail::SampleCandidateFeatures(input, params, node.tree_id, node.nid, mtry, air_mode,
                                                     always_mask, always_list, non_always_pool, &local_cands);
              const int32_t cnt = std::min<int32_t>(max_cands, static_cast<int32_t>(local_cands.size()));
              for (int32_t k = 0; k < cnt; ++k) {
                cands_ptr[static_cast<size_t>(i) * static_cast<size_t>(max_cands) + static_cast<size_t>(k)] =
                    local_cands[static_cast<size_t>(k)];
              }
            }
          }

          RangerHistParams hp{
              n_spl, max_cands, n, P, C, params.split_rule, params.num_random_splits,
              params.respect_unordered_factors, params.seed, feistel_bits,
              alpha_clamped, static_cast<float>(params.minprop),
              scale_y, scale_y2, scale_logy, scale_log1my, scale_cw, 0u};
          RangerPartParams pp{n_spl, max_cands, n, P, params.seed, feistel_bits};

          @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:pso_hist];
            if (is_reg) {
              [enc setBuffer:buf_spl_nodes offset:0 atIndex:0];
              [enc setBuffer:buf_spl_orig_idx offset:0 atIndex:1];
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
              [enc setBuffer:buf_cand_out offset:0 atIndex:12];
              [enc setBytes:&hp length:sizeof(hp) atIndex:13];
            } else {
              [enc setBuffer:buf_spl_nodes offset:0 atIndex:0];
              [enc setBuffer:buf_spl_orig_idx offset:0 atIndex:1];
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
              [enc setBuffer:buf_cand_out offset:0 atIndex:12];
              [enc setBytes:&hp length:sizeof(hp) atIndex:13];
            }
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(max_cands),
                                                  static_cast<NSUInteger>(n_spl), 1)
                threadsPerThreadgroup:MTLSizeMake(hist_tg, 1, 1)];

            [enc setComputePipelineState:pso_reduce];
            [enc setBuffer:buf_cand_out offset:0 atIndex:0];
            [enc setBuffer:buf_best_split offset:0 atIndex:1];
            [enc setBytes:&pp length:sizeof(pp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((n_spl + 63) / 64), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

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
              imp_shadow[static_cast<size_t>(best_real_f)] += static_cast<double>(best.imp_gain);
            } else {
              imp_real[static_cast<size_t>(best_real_f)] += static_cast<double>(best.imp_gain);
            }

            RangerTree& tree = model->trees[static_cast<size_t>(node.tree_id)];
            const int32_t left_id = add_node(&tree);
            const int32_t right_id = add_node(&tree);
            tree.left_child[static_cast<size_t>(node.nid)] = left_id;
            tree.right_child[static_cast<size_t>(node.nid)] = right_id;
            tree.split_feature[static_cast<size_t>(node.nid)] = best_real_f;
            tree.split_bin[static_cast<size_t>(node.nid)] = best.bin_thr;
            tree.default_left[static_cast<size_t>(node.nid)] = best.default_left;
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
              const int32_t boff = binned.bin_offsets[static_cast<size_t>(best_real_f)];
              const int32_t nb = binned.bin_offsets[static_cast<size_t>(best_real_f) + 1] - boff;
              tree.split_threshold[static_cast<size_t>(node.nid)] =
                  (static_cast<int32_t>(best.bin_thr) < nb)
                      ? binned.bin_bounds[static_cast<size_t>(boff + best.bin_thr)]
                      : std::numeric_limits<double>::infinity();
            }

            next_active.push_back(ActiveNodeMetal{node.b, node.tree_id, left_id, node.start, mid});
            next_active.push_back(ActiveNodeMetal{node.b, node.tree_id, right_id, mid, node.end});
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
  }

  ranger_detail::ComputeOOBAndPermImportance(input, params, binned, inbag_all, model.get());

  if (params.keep_inbag != 0) {
    model->inbag_counts = std::move(inbag_all);
  }
  return model;
}

}  // namespace Falcata

#endif  // USE_METAL
