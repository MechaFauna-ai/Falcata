/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_METAL

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach_init.h>
#include <mach/vm_page_size.h>

#include "metal_boosting_ops.hpp"

#include <Falcata/utils/log.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>

#include "../../metal/metal_context.hpp"

namespace Falcata {
namespace metal {

namespace {

static const char* kMetalBoostingOpsLibKey = "falcata_boosting_ops_v2";

struct LangevinParams {
  uint32_t num_data;
  uint32_t num_planes;
  uint32_t iter;
  uint32_t seed;
  uint32_t has_weights;
  float noise_std_hi;
  float noise_std_lo;
  uint32_t pad0;
};

struct NesterovParams {
  uint64_t total_size;
  float beta_hi;
  float beta_lo;
  uint32_t num_blocks;
  uint32_t pad0;
};

struct NegBinParams {
  uint32_t num_data;
  uint32_t has_weights;
  float r_hi;
  float r_lo;
  float log_r_hi;
  float log_r_lo;
  float psi_r_hi;
  float psi_r_lo;
  float psi1_r_hi;
  float psi1_r_lo;
  uint32_t pad0;
  uint32_t pad1;
};

struct CountMetricParams {
  uint32_t num_data;
  uint32_t metric_kind;
  uint32_t transform_kind;
  uint32_t has_weights;
  float param_hi;
  float param_lo;
  float lgamma_param_hi;
  float lgamma_param_lo;
  float log_param_hi;
  float log_param_lo;
  uint32_t pad0;
  uint32_t pad1;
};

struct AFTParams {
  uint32_t num_data;
  uint32_t dist_type;
  uint32_t has_upper_bound;
  uint32_t has_weights;
  float sigma_hi;
  float sigma_lo;
  float inv_s_hi;
  float inv_s_lo;
  float log_s_hi;
  float log_s_lo;
  uint32_t pad0;
  uint32_t pad1;
};

struct CoxParams {
  uint32_t num_data;
  uint32_t num_blocks;
  uint32_t has_weights;
  uint32_t max_blocks;
};

inline void SplitDoubleToHiLo(double v, float* hi, float* lo) {
  *hi = static_cast<float>(v);
  *lo = static_cast<float>(v - static_cast<double>(*hi));
}

static const char* const kMetalBoostingOpsSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

typedef float2 dd;

inline dd dd_make(float a) { return dd(a, 0.0f); }

inline dd dd_quick_two_sum(float a, float b) {
  float s = a + b;
  float e = b - (s - a);
  return dd(s, e);
}

inline dd dd_two_sum(float a, float b) {
  float s = a + b;
  float bb = s - a;
  float e = (a - (s - bb)) + (b - bb);
  return dd(s, e);
}

inline dd dd_two_prod(float a, float b) {
  float p = a * b;
  float e = fma(a, b, -p);
  return dd(p, e);
}

inline dd dd_add(dd a, dd b) {
  dd s = dd_two_sum(a.x, b.x);
  dd t = dd_two_sum(a.y, b.y);
  s.y += t.x;
  s = dd_quick_two_sum(s.x, s.y);
  s.y += t.y;
  return dd_quick_two_sum(s.x, s.y);
}

inline dd dd_sub(dd a, dd b) {
  return dd_add(a, dd(-b.x, -b.y));
}

inline dd dd_mul(dd a, dd b) {
  dd p = dd_two_prod(a.x, b.x);
  p.y += fma(a.x, b.y, a.y * b.x);
  return dd_quick_two_sum(p.x, p.y);
}

inline dd dd_mul_f(dd a, float b) {
  dd p = dd_two_prod(a.x, b);
  p.y += a.y * b;
  return dd_quick_two_sum(p.x, p.y);
}

inline dd dd_div(dd a, dd b) {
  float q1 = a.x / b.x;
  dd r = dd_sub(a, dd_mul_f(b, q1));
  float q2 = r.x / b.x;
  r = dd_sub(r, dd_mul_f(b, q2));
  float q3 = r.x / b.x;
  dd out = dd_quick_two_sum(q1, q2);
  return dd_add(out, dd_make(q3));
}

inline float dd_to_f32(dd a) { return a.x + a.y; }

// Convert IEEE-754 f64 bit-pattern to dd with 47-bit mantissa accuracy.
// Sets *flag = 1 on NaN/Inf or exponent outside safe fp32 dd range [-80, 80].
inline dd f64_bits_to_dd_strict(ulong bits, thread uint* flag) {
  uint sign_bit = uint(bits >> 63);
  int exp_raw = int((bits >> 52) & 0x7FFULL);
  ulong frac = bits & 0x000FFFFFFFFFFFFFULL;
  if (exp_raw == 0 && frac == 0ULL) {
    return dd(0.0f, 0.0f);
  }
  if (exp_raw == 0x7FF) {
    *flag = 1u;
    return dd(0.0f, 0.0f);
  }
  int e = exp_raw - 1023;
  if (e < -80 || e > 80) {
    *flag = 1u;
    return dd(0.0f, 0.0f);
  }
  uint f32_hi_bits = (sign_bit << 31) | (uint(e + 127) << 23) | uint(frac >> 29);
  float hi = as_type<float>(f32_hi_bits);
  uint rem24 = uint((frac & 0x1FFFFFFFULL) >> 5);
  float sign = sign_bit ? -1.0f : 1.0f;
  float lo = ldexp(sign * float(rem24), e - 47);
  return dd_quick_two_sum(hi, lo);
}

// Convert IEEE-754 f64 bit-pattern to dd for score inputs (clamping tiny/huge finite values).
// Sets *nonfinite = 1 on NaN/Inf.
inline dd f64_bits_to_dd_score(ulong bits, thread uint* nonfinite) {
  uint sign_bit = uint(bits >> 63);
  int exp_raw = int((bits >> 52) & 0x7FFULL);
  ulong frac = bits & 0x000FFFFFFFFFFFFFULL;
  if (exp_raw == 0x7FF) {
    *nonfinite = 1u;
    return dd(0.0f, 0.0f);
  }
  if (exp_raw == 0) {
    return dd(0.0f, 0.0f);
  }
  int e = exp_raw - 1023;
  float sign = sign_bit ? -1.0f : 1.0f;
  if (e > 100) {
    return dd(sign * 1.0e30f, 0.0f);
  }
  if (e < -100) {
    return dd(0.0f, 0.0f);
  }
  uint f32_hi_bits = (sign_bit << 31) | (uint(e + 127) << 23) | uint(frac >> 29);
  float hi = as_type<float>(f32_hi_bits);
  uint rem24 = uint((frac & 0x1FFFFFFFULL) >> 5);
  float lo = ldexp(sign * float(rem24), e - 47);
  return dd_quick_two_sum(hi, lo);
}

// Convert normalized dd back to IEEE-754 f64 bit-pattern (~48-bit mantissa accuracy).
// Sets *flag = 1 if non-finite or exponent outside [-80, 80].
inline ulong dd_to_f64_bits_strict(dd v, thread uint* flag) {
  v = dd_two_sum(v.x, v.y);
  if (!isfinite(v.x) || !isfinite(v.y)) {
    *flag = 1u;
    return 0ULL;
  }
  if (v.x == 0.0f) {
    return 0ULL;
  }
  uint bx = as_type<uint>(v.x);
  ulong sign64 = ulong(bx >> 31) << 63;
  int ex = int((bx >> 23) & 0xFFu) - 127;
  if (ex < -80 || ex > 80) {
    *flag = 1u;
    return 0ULL;
  }
  ulong mx = ulong(bx & 0x7FFFFFu) << 29;
  float scaled_y = ldexp(ldexp(v.y, 26), 26 - ex);
  long dy = long(rint(scaled_y));
  if (v.x < 0.0f) {
    dy = -dy;
  }
  long full_m = (1LL << 52) + long(mx) + dy;
  if (full_m >= (1LL << 53)) {
    full_m >>= 1;
    ex += 1;
  } else if (full_m < (1LL << 52)) {
    full_m <<= 1;
    ex -= 1;
  }
  return sign64 | (ulong(ex + 1023) << 52) | ulong(full_m & 0x000FFFFFFFFFFFFFULL);
}

inline ulong f64_bits_to_sortable(ulong bits) {
  return (bits >> 63) ? ~bits : (bits ^ 0x8000000000000000ULL);
}

inline ulong sortable_to_f64_bits(ulong key) {
  return (key >> 63) ? (key ^ 0x8000000000000000ULL) : ~key;
}

// High-precision dd log(x) for x > 0 using 1 Newton refinement with float log + dd_exp?
// Even simpler and exact: argument reduction x = m * 2^k, m in [sqrt(0.5), sqrt(2)],
// t = (m - 1)/(m + 1), log(m) = 2*t*(1 + t^2/3 + t^4/5 + t^6/7 + t^8/9 + t^10/11 + t^12/13) in dd!
// |t| <= 0.1716, t^14/15 < 1.3e-12 -> relative accuracy < 1e-12 across full float range!
inline dd dd_log_f(float x) {
  int k = 0;
  float m = frexp(x, k);
  if (m < 0.70710678f) {
    m *= 2.0f;
    k -= 1;
  }
  dd dm = dd_make(m);
  dd t = dd_div(dd_sub(dm, dd_make(1.0f)), dd_add(dm, dd_make(1.0f)));
  dd t2 = dd_mul(t, t);
  dd p = dd_div(dd_make(1.0f), dd_make(13.0f));
  p = dd_add(dd_mul(p, t2), dd_div(dd_make(1.0f), dd_make(11.0f)));
  p = dd_add(dd_mul(p, t2), dd_div(dd_make(1.0f), dd_make(9.0f)));
  p = dd_add(dd_mul(p, t2), dd_div(dd_make(1.0f), dd_make(7.0f)));
  p = dd_add(dd_mul(p, t2), dd_div(dd_make(1.0f), dd_make(5.0f)));
  p = dd_add(dd_mul(p, t2), dd_div(dd_make(1.0f), dd_make(3.0f)));
  p = dd_add(dd_mul(p, t2), dd_make(1.0f));
  dd res = dd_mul_f(dd_mul(t, p), 2.0f);
  // ln(2) in dd: 0.69314718055994530942
  const dd ln2 = dd(0.693147182464599609375f, -1.904654299957768e-9f);
  return dd_add(res, dd_mul_f(ln2, float(k)));
}

inline dd dd_log(dd x) {
  if (x.x <= 0.0f) return dd_make(-1.0e30f);
  dd l0 = dd_log_f(x.x);
  // First-order correction log(x.x + x.y) = log(x.x) + x.y / x.x
  return dd_add(l0, dd_div(dd_make(x.y), dd_make(x.x)));
}

// High-precision dd exp(x) for x in [-85, 85] via range reduction x = k*ln2 + r, |r| <= ln2/2.
inline dd dd_exp(dd x) {
  float xf = dd_to_f32(x);
  if (xf < -87.0f) return dd(0.0f, 0.0f);
  if (xf > 87.0f) return dd(1.0e38f, 0.0f);
  const dd ln2 = dd(0.693147182464599609375f, -1.904654299957768e-9f);
  int k = int(rint(xf * 1.4426950408889634f));
  dd r = dd_sub(x, dd_mul_f(ln2, float(k)));
  // Taylor series up to r^12/12! with exact dd coefficients.
  dd s = dd_make(1.0f / 479001600.0f);
  s = dd_add(dd_mul(s, r), dd_make(1.0f / 39916800.0f));
  s = dd_add(dd_mul(s, r), dd_make(1.0f / 3628800.0f));
  s = dd_add(dd_mul(s, r), dd_make(1.0f / 362880.0f));
  s = dd_add(dd_mul(s, r), dd_make(1.0f / 40320.0f));
  s = dd_add(dd_mul(s, r), dd_make(1.0f / 5040.0f));
  s = dd_add(dd_mul(s, r), dd_div(dd_make(1.0f), dd_make(720.0f)));
  s = dd_add(dd_mul(s, r), dd_div(dd_make(1.0f), dd_make(120.0f)));
  s = dd_add(dd_mul(s, r), dd_div(dd_make(1.0f), dd_make(24.0f)));
  s = dd_add(dd_mul(s, r), dd_div(dd_make(1.0f), dd_make(6.0f)));
  s = dd_add(dd_mul(s, r), dd_make(0.5f));
  s = dd_add(dd_mul(s, r), dd_make(1.0f));
  s = dd_add(dd_mul(s, r), dd_make(1.0f));
  return dd(ldexp(s.x, k), ldexp(s.y, k));
}

inline dd dd_expm1_neg(dd d) {
  // Computes -expm1(-d) = 1 - exp(-d) accurately for d >= 0.
  float df = dd_to_f32(d);
  if (df > 35.0f) return dd_make(1.0f);
  if (df < 1.0e-3f) {
    // d - d^2/2 + d^3/6 - d^4/24 + d^5/120
    dd p = dd_make(1.0f / 120.0f);
    p = dd_sub(dd_make(1.0f / 24.0f), dd_mul(d, p));
    p = dd_sub(dd_make(1.0f / 6.0f), dd_mul(d, p));
    p = dd_sub(dd_make(0.5f), dd_mul(d, p));
    p = dd_sub(dd_make(1.0f), dd_mul(d, p));
    return dd_mul(d, p);
  }
  return dd_sub(dd_make(1.0f), dd_exp(dd(-d.x, -d.y)));
}

// ============================================================================
// 1. Langevin (SGLB) Gaussian gradient noise (exact Philox4x32-10)
// ============================================================================
struct LangevinParams {
  uint num_data;
  uint num_planes;
  uint iter;
  uint seed;
  uint has_weights;
  float noise_std_hi;
  float noise_std_lo;
  uint pad0;
};

inline uint4 philox4x32_10(uint4 c, uint k0, uint k1) {
  const uint kM0 = 0xD2511F53u;
  const uint kM1 = 0xCD9E8D57u;
  const uint kW0 = 0x9E3779B9u;
  const uint kW1 = 0xBB67AE85u;
  for (uint r = 0u; r < 10u; ++r) {
    uint lo0 = kM0 * c.x;
    uint hi0 = mulhi(kM0, c.x);
    uint lo1 = kM1 * c.z;
    uint hi1 = mulhi(kM1, c.z);
    c = uint4(hi1 ^ c.y ^ k0, lo1, hi0 ^ c.w ^ k1, lo0);
    k0 += kW0;
    k1 += kW1;
  }
  return c;
}

kernel void langevin_add_noise(
    device float* gradients [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    constant LangevinParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  ulong total = ulong(p.num_data) * ulong(p.num_planes);
  if (ulong(gid) >= total) return;
  uint plane = gid / p.num_data;
  uint row = gid - plane * p.num_data;
  if (p.has_weights != 0u && weights[row] == 0.0f) {
    return;
  }
  uint4 r = philox4x32_10(uint4(row, p.iter, plane, 0x4C414E47u), p.seed, 0x9E3779B9u);
  float u1 = (float(r.x >> 8) + 0.5f) * 5.9604644775390625e-8f;
  float u2 = float(r.y >> 8) * 5.9604644775390625e-8f;
  float mag = sqrt(-2.0f * log(u1));
  float z = mag * cospi(2.0f * u2);
  dd std_dd = dd(p.noise_std_hi, p.noise_std_lo);
  gradients[gid] += dd_to_f32(dd_mul_f(std_dd, z));
}

// ============================================================================
// 2. Nesterov Lookahead Update & Adaptive Restart Grad-Dot
// ============================================================================
struct NesterovParams {
  ulong total_size;
  float beta_hi;
  float beta_lo;
  uint num_blocks;
  uint pad0;
};

kernel void nesterov_update_lookahead(
    device const ulong* cur_f [[buffer(0)]],
    device const ulong* prev_f [[buffer(1)]],
    device ulong* dst [[buffer(2)]],
    device atomic_uint* overflow_flag [[buffer(3)]],
    constant NesterovParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  if (ulong(gid) >= p.total_size) return;
  uint ov = 0u;
  dd cf = f64_bits_to_dd_strict(cur_f[gid], &ov);
  dd pf = f64_bits_to_dd_strict(prev_f[gid], &ov);
  dd beta = dd(p.beta_hi, p.beta_lo);
  dd val = dd_add(cf, dd_mul(beta, dd_sub(cf, pf)));
  ulong out_bits = dd_to_f64_bits_strict(val, &ov);
  if (ov != 0u) {
    atomic_fetch_or_explicit(overflow_flag, 1u, memory_order_relaxed);
    return;
  }
  dst[gid] = out_bits;
}

kernel void nesterov_grad_dot(
    device const ulong* cur_f [[buffer(0)]],
    device const ulong* prev_f [[buffer(1)]],
    device const float* gradients [[buffer(2)]],
    device dd* partial_sums [[buffer(3)]],
    device atomic_uint* overflow_flag [[buffer(4)]],
    constant NesterovParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
  threadgroup dd tg_sum[256];
  dd acc = dd(0.0f, 0.0f);
  uint ov = 0u;
  ulong stride = ulong(p.num_blocks) * ulong(tg_size);
  for (ulong idx = ulong(tgid) * ulong(tg_size) + ulong(tid); idx < p.total_size; idx += stride) {
    dd cf = f64_bits_to_dd_strict(cur_f[idx], &ov);
    dd pf = f64_bits_to_dd_strict(prev_f[idx], &ov);
    float g = gradients[idx];
    if (!isfinite(g)) {
      ov = 1u;
    } else {
      acc = dd_add(acc, dd_mul_f(dd_sub(cf, pf), g));
    }
  }
  if (ov != 0u) {
    atomic_fetch_or_explicit(overflow_flag, 1u, memory_order_relaxed);
  }
  tg_sum[tid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint off = tg_size >> 1; off > 0u; off >>= 1) {
    if (tid < off) {
      tg_sum[tid] = dd_add(tg_sum[tid], tg_sum[tid + off]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    partial_sums[tgid] = tg_sum[0];
  }
}

// ============================================================================
// 3. Negative Binomial Gradients & Profile-MLE Dispersion Sums
// ============================================================================
struct NegBinParams {
  uint num_data;
  uint has_weights;
  float r_hi;
  float r_lo;
  float log_r_hi;
  float log_r_lo;
  float psi_r_hi;
  float psi_r_lo;
  float psi1_r_hi;
  float psi1_r_lo;
  uint pad0;
  uint pad1;
};

inline dd dd_digamma(dd x) {
  dd res = dd(0.0f, 0.0f);
  while (x.x < 12.0f) {
    res = dd_sub(res, dd_div(dd_make(1.0f), x));
    x = dd_add(x, dd_make(1.0f));
  }
  dd inv = dd_div(dd_make(1.0f), x);
  dd inv2 = dd_mul(inv, inv);
  dd poly = dd_make(1.0f / 132.0f);
  poly = dd_sub(dd_make(1.0f / 240.0f), dd_mul(inv2, poly));
  poly = dd_sub(dd_make(1.0f / 252.0f), dd_mul(inv2, poly));
  poly = dd_sub(dd_make(1.0f / 120.0f), dd_mul(inv2, poly));
  poly = dd_sub(dd_make(1.0f / 12.0f), dd_mul(inv2, poly));
  res = dd_add(res, dd_sub(dd_sub(dd_log(x), dd_mul_f(inv, 0.5f)), dd_mul(inv2, poly)));
  return res;
}

inline dd dd_trigamma(dd x) {
  dd res = dd(0.0f, 0.0f);
  while (x.x < 12.0f) {
    res = dd_add(res, dd_div(dd_make(1.0f), dd_mul(x, x)));
    x = dd_add(x, dd_make(1.0f));
  }
  dd inv = dd_div(dd_make(1.0f), x);
  dd inv2 = dd_mul(inv, inv);
  dd poly = dd_make(5.0f / 66.0f);
  poly = dd_sub(dd_make(1.0f / 30.0f), dd_mul(inv2, poly));
  poly = dd_sub(dd_make(1.0f / 42.0f), dd_mul(inv2, poly));
  poly = dd_sub(dd_make(1.0f / 30.0f), dd_mul(inv2, poly));
  poly = dd_sub(dd_make(1.0f / 6.0f), dd_mul(inv2, poly));
  res = dd_add(res, dd_add(inv, dd_add(dd_mul_f(inv2, 0.5f), dd_mul(dd_mul(inv2, inv), poly))));
  return res;
}

inline dd dd_lgamma(dd x) {
  dd prod = dd_make(1.0f);
  while (x.x < 12.0f) {
    prod = dd_mul(prod, x);
    x = dd_add(x, dd_make(1.0f));
  }
  dd inv = dd_div(dd_make(1.0f), x);
  dd inv2 = dd_mul(inv, inv);
  dd poly = dd_make(1.0f / 1188.0f);
  poly = dd_sub(dd_make(1.0f / 1680.0f), dd_mul(inv2, poly));
  poly = dd_sub(dd_make(1.0f / 1260.0f), dd_mul(inv2, poly));
  poly = dd_sub(dd_make(1.0f / 360.0f), dd_mul(inv2, poly));
  poly = dd_sub(dd_make(1.0f / 12.0f), dd_mul(inv2, poly));
  // 0.5 * log(2 * pi) = 0.91893853320467274178
  const dd half_log_2pi = dd(0.91893851757049560547f, 1.563417713630754e-8f);
  dd st = dd_add(dd_sub(dd_mul(dd_sub(x, dd_make(0.5f)), dd_log(x)), x), half_log_2pi);
  return dd_sub(dd_add(st, dd_mul(inv, poly)), dd_log(prod));
}

inline float negbin_fisher_log_r(float mu, dd r_dd, dd psi1_r, float p_f, float q_f) {
  float r = dd_to_f32(r_dd);
  if (q_f <= 0.0f || r <= 0.0f) return 1.0e-6f;
  if (mu >= 500.0f && r >= 2.0f) {
    dd m = dd_add(dd_make(mu), r_dd);
    dd inv_m = dd_div(dd_make(1.0f), m);
    dd inv_m3 = dd_mul(inv_m, dd_mul(inv_m, inv_m));
    dd var_dd = dd_add(dd_make(mu), dd_div(dd_mul(dd_make(mu), dd_make(mu)), r_dd));
    dd e_psi1 = dd_add(dd_trigamma(m), dd_mul_f(dd_mul(dd_add(dd_mul_f(inv_m3, 2.0f), dd_mul_f(dd_mul(inv_m3, inv_m), 3.0f)), var_dd), 0.5f));
    dd val = dd_sub(dd_mul(dd_mul(r_dd, r_dd), dd_sub(psi1_r, e_psi1)), dd_mul_f(r_dd, q_f));
    float vf = dd_to_f32(val);
    if (isfinite(vf) && vf > 0.0f) return vf;
  }
  if (q_f <= 0.96f) {
    dd qd = dd_make(q_f);
    dd ck = dd_mul(dd_div(r_dd, dd_add(r_dd, dd_make(1.0f))), dd_mul(qd, qd));
    dd acc = dd(0.0f, 0.0f);
    for (int k = 2; k < 256; ++k) {
      dd term = dd_div(ck, dd_make(float(k)));
      acc = dd_add(acc, term);
      if (term.x <= 1.0e-12f * acc.x) break;
      ck = dd_mul(ck, dd_mul(dd_div(dd_make(float(k)), dd_add(r_dd, dd_make(float(k)))), qd));
    }
    return dd_to_f32(acc);
  }
  float log_p0 = (p_f > 0.0f) ? (r * log(p_f)) : -1.0e9f;
  if (log_p0 > -80.0f) {
    float pj = exp(log_p0);
    float surv = (1.0f > pj) ? (1.0f - pj) : 0.0f;
    dd acc = dd(0.0f, 0.0f);
    int j = 0;
    while (j < 128 && surv > 1.0e-12f) {
      float rj = r + float(j);
      acc = dd_add(acc, dd_make(surv / (rj * rj)));
      ++j;
      pj *= ((r + float(j - 1)) / float(j)) * q_f;
      surv = (surv > pj) ? (surv - pj) : 0.0f;
    }
    if (surv > 1.0e-12f) {
      float t_max = 1.0f / (r + float(j) - 0.5f);
      float h_inf = (q_f < 1.0f) ? (-log(q_f)) : 0.0f;
      float h_j = (surv > 0.0f && pj > 0.0f) ? (pj / surv) : h_inf;
      float h_eff = 0.5f * (h_j + h_inf);
      float dt = t_max * 0.125f;
      float tail = 0.0f;
      for (int mi = 0; mi < 8; ++mi) {
        float t = (float(mi) + 0.5f) * dt;
        float u = 1.0f / t - r;
        float du = (u > float(j)) ? (u - float(j)) : 0.0f;
        float arg = h_eff * du;
        tail += surv * exp(-(arg > 80.0f ? 80.0f : arg));
      }
      acc = dd_add(acc, dd_make(tail * dt));
    }
    dd val = dd_sub(dd_mul(dd_mul(r_dd, r_dd), acc), dd_mul_f(r_dd, q_f));
    float vf = dd_to_f32(val);
    if (isfinite(vf) && vf > 0.0f) return vf;
  }
  dd m = dd_add(dd_make(mu), r_dd);
  dd inv_m = dd_div(dd_make(1.0f), m);
  dd inv_m3 = dd_mul(inv_m, dd_mul(inv_m, inv_m));
  dd var_dd = dd_add(dd_make(mu), dd_div(dd_mul(dd_make(mu), dd_make(mu)), r_dd));
  dd e_psi1 = dd_add(dd_trigamma(m), dd_mul_f(dd_mul(dd_add(dd_mul_f(inv_m3, 2.0f), dd_mul_f(dd_mul(inv_m3, inv_m), 3.0f)), var_dd), 0.5f));
  dd val = dd_sub(dd_mul(dd_mul(r_dd, r_dd), dd_sub(psi1_r, e_psi1)), dd_mul_f(r_dd, q_f));
  float vf = dd_to_f32(val);
  return (isfinite(vf) && vf > 0.0f) ? vf : 1.0e-6f;
}

kernel void negbin_get_gradients(
    device const ulong* score_bits [[buffer(0)]],
    device const float* labels [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device float* gradients [[buffer(3)]],
    device float* hessians [[buffer(4)]],
    device atomic_uint* fallback_flag [[buffer(5)]],
    constant NegBinParams& par [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= par.num_data) return;
  float w = (par.has_weights != 0u) ? weights[gid] : 1.0f;
  if (par.has_weights != 0u && w == 0.0f) {
    gradients[gid] = 0.0f;
    hessians[gid] = 0.0f;
    return;
  }
  uint nf = 0u;
  dd s = f64_bits_to_dd_score(score_bits[gid], &nf);
  if (nf != 0u) {
    atomic_fetch_or_explicit(fallback_flag, 1u, memory_order_relaxed);
    return;
  }
  dd r = dd(par.r_hi, par.r_lo);
  dd log_r = dd(par.log_r_hi, par.log_r_lo);
  dd delta = dd_sub(s, log_r);
  float df = dd_to_f32(delta);
  dd p_dd, q_dd;
  if (df >= 0.0f) {
    dd e = dd_exp(dd(-delta.x, -delta.y));
    q_dd = dd_div(dd_make(1.0f), dd_add(dd_make(1.0f), e));
    p_dd = dd_mul(e, q_dd);
  } else {
    dd e = dd_exp(delta);
    p_dd = dd_div(dd_make(1.0f), dd_add(dd_make(1.0f), e));
    q_dd = dd_mul(e, p_dd);
  }
  dd y = dd_make(labels[gid]);
  dd g = dd_sub(dd_mul(r, q_dd), dd_mul(p_dd, y));
  dd h = dd_mul(dd_mul(p_dd, q_dd), dd_add(y, r));
  if (par.has_weights != 0u) {
    float gf = dd_to_f32(g) * w;
    float hf = dd_to_f32(h) * w;
    float hmin = 1.0e-16f * w;
    gradients[gid] = gf;
    hessians[gid] = (hf > hmin) ? hf : hmin;
  } else {
    float gf = dd_to_f32(g);
    float hf = dd_to_f32(h);
    gradients[gid] = gf;
    hessians[gid] = (hf > 1.0e-16f) ? hf : 1.0e-16f;
  }
}

kernel void negbin_profile_mle_sums(
    device const ulong* score_bits [[buffer(0)]],
    device const float* labels [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device dd* partial_g [[buffer(3)]],
    device dd* partial_h [[buffer(4)]],
    device dd* partial_hf [[buffer(5)]],
    device atomic_uint* fallback_flag [[buffer(6)]],
    constant NegBinParams& par [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint num_tgs [[threadgroups_per_grid]]) {
  threadgroup dd tg_g[256];
  threadgroup dd tg_h[256];
  threadgroup dd tg_hf[256];
  dd acc_g = dd(0.0f, 0.0f);
  dd acc_h = dd(0.0f, 0.0f);
  dd acc_hf = dd(0.0f, 0.0f);
  dd r = dd(par.r_hi, par.r_lo);
  dd log_r = dd(par.log_r_hi, par.log_r_lo);
  dd psi_r = dd(par.psi_r_hi, par.psi_r_lo);
  dd psi1_r = dd(par.psi1_r_hi, par.psi1_r_lo);
  dd r2 = dd_mul(r, r);
  uint fb = 0u;
  uint stride = num_tgs * tg_size;
  for (uint i = tgid * tg_size + tid; i < par.num_data; i += stride) {
    float w = (par.has_weights != 0u) ? weights[i] : 1.0f;
    if (w <= 0.0f) continue;
    uint nf = 0u;
    dd m = f64_bits_to_dd_score(score_bits[i], &nf);
    if (nf != 0u) { fb = 1u; continue; }
    float mf = dd_to_f32(m);
    if (mf < -80.0f) { m = dd_make(-80.0f); mf = -80.0f; }
    if (mf > 80.0f) { m = dd_make(80.0f); mf = 80.0f; }
    dd delta = dd_sub(m, log_r);
    float df = dd_to_f32(delta);
    dd p_dd, q_dd, log_inv_p;
    if (df >= 0.0f) {
      dd e = dd_exp(dd(-delta.x, -delta.y));
      q_dd = dd_div(dd_make(1.0f), dd_add(dd_make(1.0f), e));
      p_dd = dd_mul(e, q_dd);
      log_inv_p = dd_add(delta, dd_log(dd_add(dd_make(1.0f), e)));
    } else {
      dd e = dd_exp(delta);
      p_dd = dd_div(dd_make(1.0f), dd_add(dd_make(1.0f), e));
      q_dd = dd_mul(e, p_dd);
      log_inv_p = dd_log(dd_add(dd_make(1.0f), e));
    }
    dd y = dd_make(labels[i]);
    dd yr = dd_add(y, r);
    dd gu = dd_mul(r, dd_sub(dd_add(dd_add(dd_sub(psi_r, dd_digamma(yr)), log_inv_p),
                                    dd_div(dd_mul(y, p_dd), r)),
                             q_dd));
    dd hu = dd_add(dd_sub(dd_sub(dd_mul(r2, dd_sub(psi1_r, dd_trigamma(yr))),
                                 dd_mul(r, dd_mul(q_dd, q_dd))),
                          dd_mul(y, dd_mul(p_dd, p_dd))),
                   gu);
    float mu_f = (mf > 80.0f) ? exp(80.0f) : exp(mf);
    float hf_f = negbin_fisher_log_r(mu_f, r, psi1_r, dd_to_f32(p_dd), dd_to_f32(q_dd));
    acc_g = dd_add(acc_g, dd_mul_f(gu, w));
    acc_h = dd_add(acc_h, dd_mul_f(hu, w));
    acc_hf = dd_add(acc_hf, dd_make(w * hf_f));
  }
  if (fb != 0u) {
    atomic_fetch_or_explicit(fallback_flag, 1u, memory_order_relaxed);
  }
  tg_g[tid] = acc_g;
  tg_h[tid] = acc_h;
  tg_hf[tid] = acc_hf;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint off = tg_size >> 1; off > 0u; off >>= 1) {
    if (tid < off) {
      tg_g[tid] = dd_add(tg_g[tid], tg_g[tid + off]);
      tg_h[tid] = dd_add(tg_h[tid], tg_h[tid + off]);
      tg_hf[tid] = dd_add(tg_hf[tid], tg_hf[tid + off]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    partial_g[tgid] = tg_g[0];
    partial_h[tgid] = tg_h[0];
    partial_hf[tgid] = tg_hf[0];
  }
}

// ============================================================================
// 4. Count / Deviance / NegBin Metrics Reduction
// ============================================================================
struct CountMetricParams {
  uint num_data;
  uint metric_kind;
  uint transform_kind;
  uint has_weights;
  float param_hi;
  float param_lo;
  float lgamma_param_hi;
  float lgamma_param_lo;
  float log_param_hi;
  float log_param_lo;
  uint pad0;
  uint pad1;
};

kernel void count_deviance_reduce(
    device const ulong* score_bits [[buffer(0)]],
    device const float* labels [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device dd* partial_loss [[buffer(3)]],
    device atomic_uint* fallback_flag [[buffer(4)]],
    constant CountMetricParams& par [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint num_tgs [[threadgroups_per_grid]]) {
  threadgroup dd tg_loss[256];
  dd acc = dd(0.0f, 0.0f);
  uint fb = 0u;
  dd param_dd = dd(par.param_hi, par.param_lo);
  dd lg_r = dd(par.lgamma_param_hi, par.lgamma_param_lo);
  dd log_r = dd(par.log_param_hi, par.log_param_lo);
  uint stride = num_tgs * tg_size;
  for (uint i = tgid * tg_size + tid; i < par.num_data; i += stride) {
    uint nf = 0u;
    dd sc = f64_bits_to_dd_score(score_bits[i], &nf);
    if (nf != 0u) { fb = 1u; continue; }
    dd mu = sc;
    if (par.transform_kind == 1u) {
      float sf = dd_to_f32(sc);
      if (sf > 80.0f || sf < -80.0f) { fb = 1u; continue; }
      mu = dd_exp(sc);
    }
    dd y = dd_make(labels[i]);
    dd loss = dd(0.0f, 0.0f);
    if (par.metric_kind == 0u) {
      // gamma_deviance: tmp = y / (score + 1e-9); tmp - log(max(tmp, 1e-30)) - 1
      dd denom = dd_add(mu, dd_make(1.0e-9f));
      if (denom.x <= 0.0f) { fb = 1u; continue; }
      dd tmp = dd_div(y, denom);
      if (tmp.x <= 1.0e-25f) { fb = 1u; continue; }
      loss = dd_sub(dd_sub(tmp, dd_log(tmp)), dd_make(1.0f));
    } else if (par.metric_kind == 1u) {
      // poisson_deviance: 2 * (y * log(y / mu) - (y - mu)), clamped >= 0
      dd m = (mu.x < 1.0e-10f) ? dd_make(1.0e-10f) : mu;
      dd lt = (y.x > 0.0f) ? dd_mul(y, dd_sub(dd_log(y), dd_log(m))) : dd(0.0f, 0.0f);
      dd dev = dd_mul_f(dd_sub(lt, dd_sub(y, m)), 2.0f);
      loss = (dev.x > 0.0f) ? dev : dd(0.0f, 0.0f);
    } else if (par.metric_kind == 2u) {
      // mean_gamma_deviance: 2 * (y / mu - log(y / mu) - 1), clamped >= 0
      dd m = (mu.x < 1.0e-10f) ? dd_make(1.0e-10f) : mu;
      dd ratio = dd_div(y, m);
      dd dev = dd_mul_f(dd_sub(dd_sub(ratio, dd_log(ratio)), dd_make(1.0f)), 2.0f);
      loss = (dev.x > 0.0f) ? dev : dd(0.0f, 0.0f);
    } else if (par.metric_kind == 3u) {
      // tweedie_deviance
      dd m = (mu.x < 1.0e-10f) ? dd_make(1.0e-10f) : mu;
      float pf = dd_to_f32(param_dd);
      if (fabs(pf - 1.0f) < 1.0e-6f) {
        dd lt = (y.x > 0.0f) ? dd_mul(y, dd_sub(dd_log(y), dd_log(m))) : dd(0.0f, 0.0f);
        dd dev = dd_mul_f(dd_sub(lt, dd_sub(y, m)), 2.0f);
        loss = (dev.x > 0.0f) ? dev : dd(0.0f, 0.0f);
      } else if (fabs(pf - 2.0f) < 1.0e-6f) {
        fb = 1u;
        continue;
      } else {
        dd omp = dd_sub(dd_make(1.0f), param_dd);
        dd tmp = dd_sub(dd_make(2.0f), param_dd);
        dd log_m = dd_log(m);
        dd t1 = (y.x > 0.0f) ? dd_div(dd_exp(dd_mul(tmp, dd_log(y))), dd_mul(omp, tmp)) : dd(0.0f, 0.0f);
        dd t2 = dd_div(dd_mul(y, dd_exp(dd_mul(omp, log_m))), omp);
        dd t3 = dd_div(dd_exp(dd_mul(tmp, log_m)), tmp);
        dd dev = dd_mul_f(dd_add(dd_sub(t1, t2), t3), 2.0f);
        loss = (dev.x > 0.0f) ? dev : dd(0.0f, 0.0f);
      }
    } else if (par.metric_kind == 4u) {
      // negbin NLL
      dd m = (mu.x < 1.0e-10f) ? dd_make(1.0e-10f) : mu;
      dd log_mr = dd_log(dd_add(m, param_dd));
      dd nll = dd_add(dd_sub(dd_add(lg_r, dd_lgamma(dd_add(y, dd_make(1.0f)))),
                             dd_lgamma(dd_add(y, param_dd))),
                      dd_mul(param_dd, dd_sub(log_mr, log_r)));
      if (y.x > 0.0f) {
        nll = dd_add(nll, dd_mul(y, dd_sub(log_mr, dd_log(m))));
      }
      loss = nll;
    } else {
      // negbin_deviance
      dd m = (mu.x < 1.0e-10f) ? dd_make(1.0e-10f) : mu;
      dd t1 = (y.x > 0.0f) ? dd_mul(y, dd_sub(dd_log(y), dd_log(m))) : dd(0.0f, 0.0f);
      dd yr = dd_add(y, param_dd);
      dd mr = dd_add(m, param_dd);
      dd t2 = dd_mul(yr, dd_sub(dd_log(yr), dd_log(mr)));
      dd dev = dd_mul_f(dd_sub(t1, t2), 2.0f);
      loss = (dev.x > 0.0f) ? dev : dd(0.0f, 0.0f);
    }
    if (par.has_weights != 0u) {
      loss = dd_mul_f(loss, weights[i]);
    }
    acc = dd_add(acc, loss);
  }
  if (fb != 0u) {
    atomic_fetch_or_explicit(fallback_flag, 1u, memory_order_relaxed);
  }
  tg_loss[tid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint off = tg_size >> 1; off > 0u; off >>= 1) {
    if (tid < off) {
      tg_loss[tid] = dd_add(tg_loss[tid], tg_loss[tid + off]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    partial_loss[tgid] = tg_loss[0];
  }
}

// ============================================================================
// 5. Survival AFT Gradients & NLL (Normal, Logistic, Extreme; all 4 censorings)
// ============================================================================
struct AFTParams {
  uint num_data;
  uint dist_type;
  uint has_upper_bound;
  uint has_weights;
  float sigma_hi;
  float sigma_lo;
  float inv_s_hi;
  float inv_s_lo;
  float log_s_hi;
  float log_s_lo;
  uint pad0;
  uint pad1;
};

// High-accuracy dd erfcx(x) = exp(x^2) * erfc(x) for x >= 0.
// Uses Taylor series of erf(x) in dd for x < 1.8 and 26-term Laplace CF for x >= 1.8.
inline dd dd_erfcx(dd x) {
  // 1/sqrt(pi) = 0.56418958354775628695
  const dd inv_sqrt_pi = dd(0.56418961286544799805f, -2.931769171109684e-8f);
  if (x.x >= 1.8f) {
    dd cf = dd(0.0f, 0.0f);
    for (int k = 26; k >= 1; --k) {
      cf = dd_div(dd_make(0.5f * float(k)), dd_add(x, cf));
    }
    return dd_div(inv_sqrt_pi, dd_add(x, cf));
  }
  // erf(x) = (2/sqrt(pi)) * exp(-x^2) * sum_{k=0}^{22} (2x^2)^k * x / (1*3*...*(2k+1))
  // erfcx(x) = exp(x^2) - (2/sqrt(pi)) * sum_series
  dd x2 = dd_mul(x, x);
  dd two_x2 = dd_mul_f(x2, 2.0f);
  dd term = x;
  dd s = x;
  for (int k = 1; k <= 22; ++k) {
    term = dd_div(dd_mul(term, two_x2), dd_make(float(2 * k + 1)));
    s = dd_add(s, term);
  }
  dd two_inv_sqrt_pi = dd_mul_f(inv_sqrt_pi, 2.0f);
  return dd_sub(dd_exp(x2), dd_mul(two_inv_sqrt_pi, s));
}

inline dd dd_aft_sigmoid(dd z) {
  if (z.x >= 0.0f) {
    dd e = dd_exp(dd(-z.x, -z.y));
    return dd_div(dd_make(1.0f), dd_add(dd_make(1.0f), e));
  }
  dd e = dd_exp(z);
  return dd_div(e, dd_add(dd_make(1.0f), e));
}

inline dd dd_aft_log1pexp(dd z) {
  float zf = dd_to_f32(z);
  if (zf > 35.0f) return z;
  if (zf < -35.0f) return dd_exp(z);
  return dd_log(dd_add(dd_make(1.0f), dd_exp(z)));
}

inline dd dd_aft_normal_hazard(dd z) {
  // sqrt(2/pi) = 0.79788456080286535588
  const dd sqrt_2_over_pi = dd(0.79788458347320556641f, -2.267034021052393e-8f);
  // 1/sqrt(2) = 0.70710678118654752440
  const dd inv_sqrt_2 = dd(0.70710676908493041992f, 1.210161710447851e-8f);
  // 1/sqrt(2*pi) = 0.39894228040143267794
  const dd inv_sqrt_2pi = dd(0.39894229173660278320f, -1.133517010526196e-8f);
  float zf = dd_to_f32(z);
  if (zf <= -30.0f) return dd(0.0f, 0.0f);
  if (zf >= 25.0f) {
    dd inv = dd_div(dd_make(1.0f), z);
    dd inv2 = dd_mul(inv, inv);
    dd poly = dd_sub(dd_make(10.0f), dd_mul_f(inv2, 74.0f));
    poly = dd_sub(dd_make(2.0f), dd_mul(inv2, poly));
    poly = dd_sub(dd_make(1.0f), dd_mul(inv2, poly));
    return dd_add(z, dd_mul(inv, poly));
  }
  if (zf > 0.0f) {
    dd x = dd_mul(z, inv_sqrt_2);
    return dd_div(sqrt_2_over_pi, dd_erfcx(x));
  }
  // z <= 0: sf = 1 - 0.5 * exp(-x^2) * erfcx(|x|), pdf = inv_sqrt_2pi * exp(-x^2)
  dd x = dd_mul(dd(-z.x, -z.y), inv_sqrt_2);
  dd ex2 = dd_exp(dd_mul(dd(-x.x, -x.y), x));
  dd sf = dd_sub(dd_make(1.0f), dd_mul_f(dd_mul(ex2, dd_erfcx(x)), 0.5f));
  dd pdf = dd_mul(inv_sqrt_2pi, ex2);
  return dd_div(pdf, sf);
}

inline dd dd_aft_normal_hazard_deriv(dd z, dd r) {
  if (z.x >= 25.0f) {
    dd inv = dd_div(dd_make(1.0f), z);
    dd inv2 = dd_mul(inv, inv);
    dd poly = dd_sub(dd_make(10.0f), dd_mul_f(inv2, 74.0f));
    poly = dd_sub(dd_make(2.0f), dd_mul(inv2, poly));
    poly = dd_sub(dd_make(1.0f), dd_mul(inv2, poly));
    return dd_mul(r, dd_mul(inv, poly));
  }
  return dd_mul(r, dd_sub(r, z));
}

inline dd dd_aft_normal_neglsf(dd z) {
  const dd inv_sqrt_2 = dd(0.70710676908493041992f, 1.210161710447851e-8f);
  const dd log_sqrt_2pi = dd(0.91893851757049560547f, 1.563417713630754e-8f);
  float zf = dd_to_f32(z);
  if (zf <= -30.0f) return dd(0.0f, 0.0f);
  if (zf >= 25.0f) {
    dd inv2 = dd_div(dd_make(1.0f), dd_mul(z, z));
    dd poly = dd_sub(dd_make(15.0f), dd_mul_f(inv2, 105.0f));
    poly = dd_sub(dd_make(3.0f), dd_mul(inv2, poly));
    poly = dd_sub(dd_make(1.0f), dd_mul(inv2, poly));
    dd corr = dd_mul(dd(-inv2.x, -inv2.y), poly);
    return dd_sub(dd_add(dd_add(dd_mul_f(dd_mul(z, z), 0.5f), dd_log(z)), log_sqrt_2pi),
                  dd_log(dd_add(dd_make(1.0f), corr)));
  }
  if (zf > 0.0f) {
    dd x = dd_mul(z, inv_sqrt_2);
    return dd_sub(dd_mul(x, x), dd_log(dd_mul_f(dd_erfcx(x), 0.5f)));
  }
  dd x = dd_mul(dd(-z.x, -z.y), inv_sqrt_2);
  dd ex2 = dd_exp(dd_mul(dd(-x.x, -x.y), x));
  dd sf = dd_sub(dd_make(1.0f), dd_mul_f(dd_mul(ex2, dd_erfcx(x)), 0.5f));
  return dd(-dd_log(sf).x, -dd_log(sf).y);
}

inline dd dd_aft_normal_cdf(dd z) {
  const dd inv_sqrt_2 = dd(0.70710676908493041992f, 1.210161710447851e-8f);
  if (z.x >= 0.0f) {
    dd x = dd_mul(z, inv_sqrt_2);
    dd ex2 = dd_exp(dd_mul(dd(-x.x, -x.y), x));
    return dd_sub(dd_make(1.0f), dd_mul_f(dd_mul(ex2, dd_erfcx(x)), 0.5f));
  }
  dd x = dd_mul(dd(-z.x, -z.y), inv_sqrt_2);
  dd ex2 = dd_exp(dd_mul(dd(-x.x, -x.y), x));
  return dd_mul_f(dd_mul(ex2, dd_erfcx(x)), 0.5f);
}

inline dd dd_aft_normal_pdf(dd z) {
  const dd inv_sqrt_2pi = dd(0.39894229173660278320f, -1.133517010526196e-8f);
  return dd_mul(inv_sqrt_2pi, dd_exp(dd_mul_f(dd_mul(z, z), -0.5f)));
}

inline void aft_uncensored_gh(uint dist, dd inv_s, dd z, thread dd* og, thread dd* oh) {
  dd inv_s2 = dd_mul(inv_s, inv_s);
  if (dist == 0u) {
    *og = dd_mul(dd(-z.x, -z.y), inv_s);
    *oh = inv_s2;
  } else if (dist == 1u) {
    dd s = dd_aft_sigmoid(z);
    dd oms = dd_aft_sigmoid(dd(-z.x, -z.y));
    *og = dd_mul(dd_sub(oms, s), inv_s);
    *oh = dd_mul_f(dd_mul(dd_mul(s, oms), inv_s2), 2.0f);
  } else {
    float zf = clamp(dd_to_f32(z), -80.0f, 20.0f);
    dd ez = (zf == dd_to_f32(z)) ? dd_exp(z) : dd_exp(dd_make(zf));
    *og = dd_mul(dd_sub(dd_make(1.0f), ez), inv_s);
    *oh = dd_mul(ez, inv_s2);
  }
}

inline void aft_right_gh(uint dist, dd inv_s, dd z_l, thread dd* og, thread dd* oh) {
  dd inv_s2 = dd_mul(inv_s, inv_s);
  if (dist == 0u) {
    dd r = dd_aft_normal_hazard(z_l);
    *og = dd_mul(dd(-inv_s.x, -inv_s.y), r);
    *oh = dd_mul(inv_s2, dd_aft_normal_hazard_deriv(z_l, r));
  } else if (dist == 1u) {
    dd s = dd_aft_sigmoid(z_l);
    dd oms = dd_aft_sigmoid(dd(-z_l.x, -z_l.y));
    *og = dd_mul(dd(-inv_s.x, -inv_s.y), s);
    *oh = dd_mul(inv_s2, dd_mul(s, oms));
  } else {
    float zf = clamp(dd_to_f32(z_l), -80.0f, 20.0f);
    dd ez = (zf == dd_to_f32(z_l)) ? dd_exp(z_l) : dd_exp(dd_make(zf));
    *og = dd_mul(dd(-inv_s.x, -inv_s.y), ez);
    *oh = dd_mul(inv_s2, ez);
  }
}

inline void aft_left_gh(uint dist, dd inv_s, dd z_u, thread dd* og, thread dd* oh) {
  dd inv_s2 = dd_mul(inv_s, inv_s);
  if (dist == 0u) {
    dd mz = dd(-z_u.x, -z_u.y);
    dd q = dd_aft_normal_hazard(mz);
    *og = dd_mul(inv_s, q);
    *oh = dd_mul(inv_s2, dd_aft_normal_hazard_deriv(mz, q));
  } else if (dist == 1u) {
    dd s = dd_aft_sigmoid(z_u);
    dd oms = dd_aft_sigmoid(dd(-z_u.x, -z_u.y));
    *og = dd_mul(inv_s, oms);
    *oh = dd_mul(inv_s2, dd_mul(s, oms));
  } else {
    float zf = dd_to_f32(z_u);
    if (zf < -30.0f) {
      *og = inv_s;
      *oh = dd_make(1.0e-16f);
    } else if (zf > 6.0f) {
      *og = dd(0.0f, 0.0f);
      *oh = dd_make(1.0e-16f);
    } else {
      dd ez = dd_exp(z_u);
      dd denom = dd_expm1_neg(ez);
      dd q = (denom.x > 1.0e-30f) ? dd_div(dd_mul(ez, dd_exp(dd(-ez.x, -ez.y))), denom) : dd_make(1.0f);
      *og = dd_mul(inv_s, q);
      *oh = dd_mul(inv_s2, dd_mul(q, dd_sub(dd_add(q, ez), dd_make(1.0f))));
    }
  }
}

kernel void survival_aft_get_gradients(
    device const ulong* score_bits [[buffer(0)]],
    device const float* labels [[buffer(1)]],
    device const float* upper_bound [[buffer(2)]],
    device const float* weights [[buffer(3)]],
    device float* gradients [[buffer(4)]],
    device float* hessians [[buffer(5)]],
    constant AFTParams& par [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= par.num_data) return;
  float w = (par.has_weights != 0u) ? weights[gid] : 1.0f;
  if (par.has_weights != 0u && w == 0.0f) {
    gradients[gid] = 0.0f;
    hessians[gid] = 0.0f;
    return;
  }
  uint nf = 0u;
  dd sc = f64_bits_to_dd_score(score_bits[gid], &nf);
  if (nf != 0u) {
    gradients[gid] = 0.0f;
    hessians[gid] = (par.has_weights != 0u) ? (1.0e-16f * w) : 1.0e-16f;
    return;
  }
  float raw = labels[gid];
  float y_lo, y_hi;
  if (par.has_upper_bound != 0u) {
    y_lo = raw;
    y_hi = upper_bound[gid];
  } else {
    if (raw > 0.0f) { y_lo = raw; y_hi = raw; }
    else { y_lo = -raw; y_hi = INFINITY; }
  }
  bool upper_inf = !isfinite(y_hi);
  bool lower_zero = (y_lo <= 0.0f);
  dd inv_s = dd(par.inv_s_hi, par.inv_s_lo);
  dd inv_s2 = dd_mul(inv_s, inv_s);
  dd g = dd(0.0f, 0.0f);
  dd h = dd_make(1.0e-16f);

  if (!upper_inf && !lower_zero && y_lo == y_hi) {
    dd z = dd_mul(dd_sub(dd_log_f(y_lo), sc), inv_s);
    aft_uncensored_gh(par.dist_type, inv_s, z, &g, &h);
  } else if (upper_inf && !lower_zero) {
    dd z_l = dd_mul(dd_sub(dd_log_f(y_lo), sc), inv_s);
    aft_right_gh(par.dist_type, inv_s, z_l, &g, &h);
  } else if (lower_zero && !upper_inf) {
    dd z_u = dd_mul(dd_sub(dd_log_f(y_hi), sc), inv_s);
    aft_left_gh(par.dist_type, inv_s, z_u, &g, &h);
  } else if (!lower_zero && !upper_inf && y_hi > y_lo) {
    dd log_lo = dd_log_f(y_lo);
    dd log_hi = dd_log_f(y_hi);
    dd z_l = dd_mul(dd_sub(log_lo, sc), inv_s);
    dd z_u = dd_mul(dd_sub(log_hi, sc), inv_s);
    dd delta = dd_mul(dd_sub(log_hi, log_lo), inv_s);
    if (par.dist_type == 1u) {
      dd s_l = dd_aft_sigmoid(z_l);
      dd oms_l = dd_aft_sigmoid(dd(-z_l.x, -z_l.y));
      dd s_u = dd_aft_sigmoid(z_u);
      dd oms_u = dd_aft_sigmoid(dd(-z_u.x, -z_u.y));
      g = dd_mul(dd_sub(oms_l, s_u), inv_s);
      h = dd_mul(dd_add(dd_mul(s_l, oms_l), dd_mul(s_u, oms_u)), inv_s2);
    } else if (delta.x < 1.0e-6f) {
      dd z_mid = dd_mul_f(dd_add(z_l, z_u), 0.5f);
      aft_uncensored_gh(par.dist_type, inv_s, z_mid, &g, &h);
    } else if (par.dist_type == 0u) {
      if (z_l.x >= 0.0f) {
        dd nlsf_l = dd_aft_normal_neglsf(z_l);
        dd nlsf_u = dd_aft_normal_neglsf(z_u);
        dd d = dd_sub(nlsf_u, nlsf_l);
        if (d.x > 35.0f) {
          aft_right_gh(par.dist_type, inv_s, z_l, &g, &h);
        } else {
          dd q = dd_exp(dd(-d.x, -d.y));
          dd omq = dd_expm1_neg(d);
          dd r_l = dd_aft_normal_hazard(z_l);
          dd r_u = dd_aft_normal_hazard(z_u);
          dd r = dd_div(dd_sub(dd_mul(q, r_u), r_l), omq);
          g = dd_mul(inv_s, r);
          if (q.x <= 1.0e-12f) {
            h = dd_mul(inv_s2, dd_aft_normal_hazard_deriv(z_l, r_l));
          } else {
            dd num = dd_add(dd_mul(dd(-z_u.x, -z_u.y), dd_mul(q, r_u)), dd_mul(z_l, r_l));
            h = dd_mul(inv_s2, dd_sub(dd_mul(r, r), dd_div(num, omq)));
          }
        }
      } else if (z_u.x <= 0.0f) {
        dd mz_u = dd(-z_u.x, -z_u.y);
        dd mz_l = dd(-z_l.x, -z_l.y);
        dd nlcdf_u = dd_aft_normal_neglsf(mz_u);
        dd nlcdf_l = dd_aft_normal_neglsf(mz_l);
        dd d = dd_sub(nlcdf_l, nlcdf_u);
        if (d.x > 35.0f) {
          aft_left_gh(par.dist_type, inv_s, z_u, &g, &h);
        } else {
          dd q = dd_exp(dd(-d.x, -d.y));
          dd omq = dd_expm1_neg(d);
          dd r_u = dd_aft_normal_hazard(mz_u);
          dd r_l = dd_aft_normal_hazard(mz_l);
          dd r = dd_div(dd_sub(r_u, dd_mul(q, r_l)), omq);
          g = dd_mul(inv_s, r);
          if (q.x <= 1.0e-12f) {
            h = dd_mul(inv_s2, dd_aft_normal_hazard_deriv(mz_u, r_u));
          } else {
            dd num = dd_add(dd_mul(mz_u, r_u), dd_mul(z_l, dd_mul(q, r_l)));
            h = dd_mul(inv_s2, dd_sub(dd_mul(r, r), dd_div(num, omq)));
          }
        }
      } else {
        dd diff_cdf = dd_sub(dd_aft_normal_cdf(z_u), dd_aft_normal_cdf(z_l));
        dd pdf_u = dd_aft_normal_pdf(z_u);
        dd pdf_l = dd_aft_normal_pdf(z_l);
        dd dpdf_u = dd_mul(dd(-z_u.x, -z_u.y), pdf_u);
        dd dpdf_l = dd_mul(dd(-z_l.x, -z_l.y), pdf_l);
        dd r = dd_div(dd_sub(pdf_u, pdf_l), diff_cdf);
        g = dd_mul(inv_s, r);
        h = dd_mul(inv_s2, dd_sub(dd_mul(r, r), dd_div(dd_sub(dpdf_u, dpdf_l), diff_cdf)));
      }
    } else {
      // Extreme interval
      if (z_l.x > 20.0f) {
        aft_right_gh(par.dist_type, inv_s, z_l, &g, &h);
      } else {
        dd e_l = (z_l.x < -80.0f) ? dd(0.0f, 0.0f) : dd_exp(z_l);
        dd d;
        if (z_u.x > 30.0f) {
          d = dd_make(1000.0f);
        } else if (e_l.x > 0.0f) {
          dd em1 = (delta.x < 1.0e-3f)
              ? dd_mul(delta, dd_add(dd_make(1.0f), dd_mul(delta, dd_add(dd_make(0.5f), dd_mul_f(delta, 1.0f / 6.0f)))))
              : dd_sub(dd_exp(delta), dd_make(1.0f));
          d = dd_mul(e_l, em1);
        } else {
          float zuf = clamp(dd_to_f32(z_u), -80.0f, 30.0f);
          d = dd_exp(dd_make(zuf));
        }
        if (d.x > 35.0f) {
          g = dd_mul(dd(-inv_s.x, -inv_s.y), e_l);
          h = dd_mul(inv_s2, e_l);
        } else if (d.x < 1.0e-5f) {
          dd r = dd_sub(dd_add(dd_sub(dd_make(1.0f), dd_mul_f(d, 0.5f)), dd_mul_f(dd_mul(d, d), 1.0f / 12.0f)), e_l);
          g = dd_mul(inv_s, r);
          h = dd_mul(inv_s2, dd_sub(dd_add(e_l, dd_mul_f(d, 0.5f)), dd_mul_f(dd_mul(d, d), 1.0f / 12.0f)));
        } else {
          dd ed = dd_exp(dd(-d.x, -d.y));
          dd omq = dd_expm1_neg(d);
          dd r = dd_sub(dd_div(dd_mul(d, ed), omq), e_l);
          g = dd_mul(inv_s, r);
          dd num = dd_mul(dd_mul(d, ed), dd_sub(d, omq));
          h = dd_mul(inv_s2, dd_add(e_l, dd_div(num, dd_mul(omq, omq))));
        }
      }
    }
  }
  float gf = dd_to_f32(g);
  float hf = dd_to_f32(h);
  if (!isfinite(gf)) gf = 0.0f;
  if (!isfinite(hf)) hf = 1.0e-16f;
  gf = clamp(gf, -15.0f, 15.0f);
  hf = clamp(hf, 1.0e-16f, 15.0f);
  if (par.has_weights != 0u) {
    gf *= w;
    hf *= w;
  }
  gradients[gid] = gf;
  hessians[gid] = hf;
}

kernel void survival_aft_nll_reduce(
    device const ulong* score_bits [[buffer(0)]],
    device const float* labels [[buffer(1)]],
    device const float* upper_bound [[buffer(2)]],
    device const float* weights [[buffer(3)]],
    device dd* partial_loss [[buffer(4)]],
    device atomic_uint* status_flags [[buffer(5)]],
    constant AFTParams& par [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint num_tgs [[threadgroups_per_grid]]) {
  // status_flags[0]: bit 0 = has_nonfinite, bit 1 = needs_cpu_fallback (extreme z > 80)
  threadgroup dd tg_loss[256];
  dd acc = dd(0.0f, 0.0f);
  uint flags = 0u;
  dd inv_s = dd(par.inv_s_hi, par.inv_s_lo);
  dd log_s = dd(par.log_s_hi, par.log_s_lo);
  const dd log_sqrt_2pi = dd(0.91893851757049560547f, 1.563417713630754e-8f);
  uint stride = num_tgs * tg_size;
  for (uint i = tgid * tg_size + tid; i < par.num_data; i += stride) {
    float w = (par.has_weights != 0u) ? weights[i] : 1.0f;
    if (w == 0.0f) continue;
    uint nf = 0u;
    dd sc = f64_bits_to_dd_score(score_bits[i], &nf);
    if (nf != 0u) { flags |= 1u; continue; }
    float raw = labels[i];
    float y_lo, y_hi;
    if (par.has_upper_bound != 0u) {
      y_lo = raw;
      y_hi = upper_bound[i];
    } else {
      if (raw > 0.0f) { y_lo = raw; y_hi = raw; }
      else { y_lo = -raw; y_hi = INFINITY; }
    }
    bool upper_inf = !isfinite(y_hi);
    bool lower_zero = (y_lo <= 0.0f);
    dd loss = dd(0.0f, 0.0f);
    if (!upper_inf && !lower_zero && y_lo == y_hi) {
      dd log_y = dd_log_f(y_lo);
      dd z = dd_mul(dd_sub(log_y, sc), inv_s);
      dd nlp = dd(0.0f, 0.0f);
      if (par.dist_type == 0u) {
        nlp = dd_add(dd_mul_f(dd_mul(z, z), 0.5f), log_sqrt_2pi);
      } else if (par.dist_type == 1u) {
        nlp = dd_sub(dd_mul_f(dd_aft_log1pexp(z), 2.0f), z);
      } else {
        if (z.x > 80.0f) { flags |= 2u; continue; }
        dd ez = (z.x < -80.0f) ? dd(0.0f, 0.0f) : dd_exp(z);
        nlp = dd_sub(ez, z);
      }
      loss = dd_add(dd_add(nlp, log_s), log_y);
    } else if (upper_inf && !lower_zero) {
      dd z_l = dd_mul(dd_sub(dd_log_f(y_lo), sc), inv_s);
      if (par.dist_type == 0u) {
        loss = dd_aft_normal_neglsf(z_l);
      } else if (par.dist_type == 1u) {
        loss = dd_aft_log1pexp(z_l);
      } else {
        if (z_l.x > 80.0f) { flags |= 2u; continue; }
        loss = (z_l.x < -80.0f) ? dd(0.0f, 0.0f) : dd_exp(z_l);
      }
    } else if (lower_zero && !upper_inf) {
      dd z_u = dd_mul(dd_sub(dd_log_f(y_hi), sc), inv_s);
      if (par.dist_type == 0u) {
        loss = dd_aft_normal_neglsf(dd(-z_u.x, -z_u.y));
      } else if (par.dist_type == 1u) {
        loss = dd_aft_log1pexp(dd(-z_u.x, -z_u.y));
      } else {
        if (z_u.x < -30.0f) loss = dd(-z_u.x, -z_u.y);
        else if (z_u.x > 6.0f) loss = dd(0.0f, 0.0f);
        else {
          dd cdf = dd_expm1_neg(dd_exp(z_u));
          loss = (cdf.x > 1.0e-30f) ? dd(-dd_log(cdf).x, -dd_log(cdf).y) : dd(-z_u.x, -z_u.y);
        }
      }
    } else if (!lower_zero && !upper_inf && y_hi > y_lo) {
      dd log_lo = dd_log_f(y_lo);
      dd log_hi = dd_log_f(y_hi);
      dd z_l = dd_mul(dd_sub(log_lo, sc), inv_s);
      dd z_u = dd_mul(dd_sub(log_hi, sc), inv_s);
      dd delta = dd_mul(dd_sub(log_hi, log_lo), inv_s);
      if (par.dist_type == 1u) {
        dd log_om = (delta.x > 35.0f) ? dd(0.0f, 0.0f) : dd_log(dd_expm1_neg(delta));
        loss = dd_sub(dd_add(dd_aft_log1pexp(dd(-z_u.x, -z_u.y)), dd_aft_log1pexp(z_l)), log_om);
      } else if (delta.x < 1.0e-6f) {
        dd z_mid = dd_mul_f(dd_add(z_l, z_u), 0.5f);
        dd nlp;
        if (par.dist_type == 0u) {
          nlp = dd_add(dd_mul_f(dd_mul(z_mid, z_mid), 0.5f), log_sqrt_2pi);
        } else {
          if (z_mid.x > 80.0f) { flags |= 2u; continue; }
          dd ez = (z_mid.x < -80.0f) ? dd(0.0f, 0.0f) : dd_exp(z_mid);
          nlp = dd_sub(ez, z_mid);
        }
        loss = dd_sub(nlp, dd_log(delta));
      } else if (par.dist_type == 0u) {
        if (z_l.x >= 0.0f) {
          dd nl_l = dd_aft_normal_neglsf(z_l);
          dd nl_u = dd_aft_normal_neglsf(z_u);
          dd d = dd_sub(nl_u, nl_l);
          dd corr = (d.x > 35.0f) ? dd(0.0f, 0.0f) : dd_log(dd_expm1_neg(d));
          loss = dd_sub(nl_l, corr);
        } else if (z_u.x <= 0.0f) {
          dd nc_u = dd_aft_normal_neglsf(dd(-z_u.x, -z_u.y));
          dd nc_l = dd_aft_normal_neglsf(dd(-z_l.x, -z_l.y));
          dd d = dd_sub(nc_l, nc_u);
          dd corr = (d.x > 35.0f) ? dd(0.0f, 0.0f) : dd_log(dd_expm1_neg(d));
          loss = dd_sub(nc_u, corr);
        } else {
          dd diff_cdf = dd_sub(dd_aft_normal_cdf(z_u), dd_aft_normal_cdf(z_l));
          dd l = dd_log(diff_cdf);
          loss = dd(-l.x, -l.y);
        }
      } else {
        if (z_l.x > 80.0f) { flags |= 2u; continue; }
        dd e_l = (z_l.x < -80.0f) ? dd(0.0f, 0.0f) : dd_exp(z_l);
        if (z_u.x > 80.0f) {
          loss = e_l;
        } else if (z_u.x < -30.0f) {
          dd log_om = (delta.x > 35.0f) ? dd(0.0f, 0.0f) : dd_log(dd_expm1_neg(delta));
          loss = dd_sub(dd_sub(e_l, z_u), log_om);
        } else {
          dd em1 = (delta.x < 1.0e-3f)
              ? dd_mul(delta, dd_add(dd_make(1.0f), dd_mul(delta, dd_add(dd_make(0.5f), dd_mul_f(delta, 1.0f / 6.0f)))))
              : dd_sub(dd_exp(delta), dd_make(1.0f));
          dd d = (e_l.x > 0.0f) ? dd_mul(e_l, em1) : dd_exp(z_u);
          if (d.x > 35.0f) loss = e_l;
          else if (d.x < 1.0e-12f) {
            dd log_om = (delta.x > 35.0f) ? dd(0.0f, 0.0f) : dd_log(dd_expm1_neg(delta));
            loss = dd_sub(dd_sub(e_l, z_u), log_om);
          } else {
            loss = dd_sub(e_l, dd_log(dd_expm1_neg(d)));
          }
        }
      }
    }
    acc = dd_add(acc, dd_mul_f(loss, w));
  }
  if (flags != 0u) {
    atomic_fetch_or_explicit(status_flags, flags, memory_order_relaxed);
  }
  tg_loss[tid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint off = tg_size >> 1; off > 0u; off >>= 1) {
    if (tid < off) {
      tg_loss[tid] = dd_add(tg_loss[tid], tg_loss[tid + off]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    partial_loss[tgid] = tg_loss[0];
  }
}

// ============================================================================
// 6. Survival Cox Proportional Hazards (Breslow ties) Gradients & NLL
// ============================================================================
struct CoxParams {
  uint num_data;
  uint num_blocks;
  uint has_weights;
  uint max_blocks;
};

struct CoxMaxState {
  ulong s_max_bits;
  ulong s_min_bits;
  uint has_nonfinite;
  uint needs_fallback;
};

kernel void cox_score_max_part(
    device const ulong* score_bits [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device ulong* block_max_key [[buffer(2)]],
    device ulong* block_min_key [[buffer(3)]],
    device uint* block_has_valid [[buffer(4)]],
    device atomic_uint* nonfinite_flag [[buffer(5)]],
    constant CoxParams& par [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
  threadgroup ulong tg_max[256];
  threadgroup ulong tg_min[256];
  threadgroup uint tg_valid[256];
  ulong best_max = 0ULL;
  ulong best_min = 0xFFFFFFFFFFFFFFFFULL;
  uint valid = 0u;
  uint nf = 0u;
  uint stride = par.max_blocks * tg_size;
  for (uint i = tgid * tg_size + tid; i < par.num_data; i += stride) {
    ulong b = score_bits[i];
    uint exp_raw = uint((b >> 52) & 0x7FFULL);
    if (exp_raw == 0x7FFu) {
      nf = 1u;
      continue;
    }
    float w = (par.has_weights != 0u) ? weights[i] : 1.0f;
    if (w > 0.0f) {
      ulong k = f64_bits_to_sortable(b);
      if (valid == 0u) {
        best_max = k;
        best_min = k;
        valid = 1u;
      } else {
        if (k > best_max) best_max = k;
        if (k < best_min) best_min = k;
      }
    }
  }
  if (nf != 0u) {
    atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
  }
  tg_max[tid] = best_max;
  tg_min[tid] = best_min;
  tg_valid[tid] = valid;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint off = tg_size >> 1; off > 0u; off >>= 1) {
    if (tid < off) {
      if (tg_valid[tid + off] != 0u) {
        if (tg_valid[tid] == 0u) {
          tg_max[tid] = tg_max[tid + off];
          tg_min[tid] = tg_min[tid + off];
          tg_valid[tid] = 1u;
        } else {
          if (tg_max[tid + off] > tg_max[tid]) tg_max[tid] = tg_max[tid + off];
          if (tg_min[tid + off] < tg_min[tid]) tg_min[tid] = tg_min[tid + off];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    block_max_key[tgid] = tg_max[0];
    block_min_key[tgid] = tg_min[0];
    block_has_valid[tgid] = tg_valid[0];
  }
}

kernel void cox_score_max_final(
    device const ulong* block_max_key [[buffer(0)]],
    device const ulong* block_min_key [[buffer(1)]],
    device const uint* block_has_valid [[buffer(2)]],
    device atomic_uint* status_flags [[buffer(3)]],
    device CoxMaxState* state [[buffer(4)]],
    constant CoxParams& par [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
  threadgroup ulong tg_max[256];
  threadgroup ulong tg_min[256];
  threadgroup uint tg_valid[256];
  ulong best_max = 0ULL;
  ulong best_min = 0xFFFFFFFFFFFFFFFFULL;
  uint valid = 0u;
  for (uint i = tid; i < par.max_blocks; i += tg_size) {
    if (block_has_valid[i] != 0u) {
      ulong kmax = block_max_key[i];
      ulong kmin = block_min_key[i];
      if (valid == 0u) {
        best_max = kmax;
        best_min = kmin;
        valid = 1u;
      } else {
        if (kmax > best_max) best_max = kmax;
        if (kmin < best_min) best_min = kmin;
      }
    }
  }
  tg_max[tid] = best_max;
  tg_min[tid] = best_min;
  tg_valid[tid] = valid;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint off = tg_size >> 1; off > 0u; off >>= 1) {
    if (tid < off) {
      if (tg_valid[tid + off] != 0u) {
        if (tg_valid[tid] == 0u) {
          tg_max[tid] = tg_max[tid + off];
          tg_min[tid] = tg_min[tid + off];
          tg_valid[tid] = 1u;
        } else {
          if (tg_max[tid + off] > tg_max[tid]) tg_max[tid] = tg_max[tid + off];
          if (tg_min[tid + off] < tg_min[tid]) tg_min[tid] = tg_min[tid + off];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    ulong max_bits = (tg_valid[0] != 0u) ? sortable_to_f64_bits(tg_max[0]) : 0ULL;
    ulong min_bits = (tg_valid[0] != 0u) ? sortable_to_f64_bits(tg_min[0]) : 0ULL;
    uint nf = atomic_load_explicit(status_flags, memory_order_relaxed) & 1u;
    uint fb = 0u;
    if (nf == 0u && tg_valid[0] != 0u) {
      uint ov = 0u;
      dd smax = f64_bits_to_dd_strict(max_bits, &ov);
      dd smin = f64_bits_to_dd_strict(min_bits, &ov);
      float spread = dd_to_f32(dd_sub(smax, smin));
      // Guard float32 exponent range: 1/risk^2 overflows fp32 beyond ~42 score spread.
      if (ov != 0u || !isfinite(spread) || spread > 40.0f) {
        fb = 1u;
        atomic_fetch_or_explicit(status_flags, 2u, memory_order_relaxed);
      }
    }
    state->s_max_bits = max_bits;
    state->s_min_bits = min_bits;
    state->has_nonfinite = nf;
    state->needs_fallback = fb;
  }
}

// Pass 2: compute sorted exp_s[r] and intra-block inclusive suffix risk_sum[r].
kernel void cox_exp_and_block_suffix(
    device const ulong* score_bits [[buffer(0)]],
    device const int* sort_order [[buffer(1)]],
    device const ulong* sorted_w_bits [[buffer(2)]],
    device const CoxMaxState* state [[buffer(3)]],
    device dd* exp_s [[buffer(4)]],
    device dd* risk_sum [[buffer(5)]],
    device dd* block_totals [[buffer(6)]],
    constant CoxParams& par [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  threadgroup dd tg_val[256];
  uint r = tgid * 256u + tid;
  dd es = dd(0.0f, 0.0f);
  if (r < par.num_data && state->has_nonfinite == 0u && state->needs_fallback == 0u) {
    uint nf_w = 0u;
    dd w = f64_bits_to_dd_score(sorted_w_bits[r], &nf_w);
    if (w.x > 0.0f) {
      uint nf_s = 0u;
      dd s = f64_bits_to_dd_score(score_bits[sort_order[r]], &nf_s);
      uint nf_m = 0u;
      dd s_max = f64_bits_to_dd_score(state->s_max_bits, &nf_m);
      dd shifted = dd_sub(s, s_max);
      if (shifted.x >= -85.0f) {
        es = dd_mul(w, dd_exp(shifted));
      }
    }
    exp_s[r] = es;
  }
  // Reverse index inside block for Hillis-Steele inclusive suffix scan.
  tg_val[255u - tid] = es;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint off = 1u; off < 256u; off <<= 1) {
    dd v = tg_val[tid];
    if (tid >= off) {
      v = dd_add(v, tg_val[tid - off]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg_val[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (r < par.num_data) {
    risk_sum[r] = tg_val[255u - tid];
  }
  if (tid == 0u) {
    block_totals[tgid] = tg_val[255];
  }
}

// Pass 3: single-TG exclusive suffix scan over block_totals[0..num_blocks).
kernel void cox_scan_blocks_suffix(
    device const dd* block_totals [[buffer(0)]],
    device dd* block_suffix [[buffer(1)]],
    constant CoxParams& par [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]]) {
  threadgroup dd tg_val[256];
  dd carry = dd(0.0f, 0.0f);
  uint nb = par.num_blocks;
  uint num_chunks = (nb + 255u) / 256u;
  for (int ch = int(num_chunks) - 1; ch >= 0; --ch) {
    uint base = uint(ch) * 256u;
    // Reverse order inside chunk: rev_pos = 255 - tid corresponds to block (base + tid).
    uint blk = base + tid;
    dd x = (blk < nb) ? block_totals[blk] : dd(0.0f, 0.0f);
    tg_val[255u - tid] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 1u; off < 256u; off <<= 1) {
      dd v = tg_val[tid];
      if (tid >= off) {
        v = dd_add(v, tg_val[tid - off]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      tg_val[tid] = v;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (blk < nb) {
      // Exclusive suffix = (inclusive suffix - x) + carry
      uint rpos = 255u - tid;
      dd excl = (rpos > 0u) ? tg_val[rpos - 1u] : dd(0.0f, 0.0f);
      block_suffix[blk] = dd_add(excl, carry);
    }
    carry = dd_add(carry, tg_val[255]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Pass 4: add block_suffix to risk_sum.
kernel void cox_add_risk_suffix(
    device dd* risk_sum [[buffer(0)]],
    device const dd* block_suffix [[buffer(1)]],
    constant CoxParams& par [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  uint r = tgid * 256u + tid;
  if (r < par.num_data) {
    risk_sum[r] = dd_add(risk_sum[r], block_suffix[tgid]);
  }
}

// Pass 5: compute (ev_w/risk, ev_w/risk^2) and intra-block inclusive prefix scan.
kernel void cox_block_prefix_h12(
    device const ulong* sorted_ev_w_bits [[buffer(0)]],
    device const int* tie_first [[buffer(1)]],
    device const dd* risk_sum [[buffer(2)]],
    device const CoxMaxState* state [[buffer(3)]],
    device dd* cum_h1 [[buffer(4)]],
    device dd* cum_h2 [[buffer(5)]],
    device dd* block_h1 [[buffer(6)]],
    device dd* block_h2 [[buffer(7)]],
    device atomic_uint* status_flags [[buffer(8)]],
    constant CoxParams& par [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  threadgroup dd tg_h1[256];
  threadgroup dd tg_h2[256];
  uint r = tgid * 256u + tid;
  dd v1 = dd(0.0f, 0.0f);
  dd v2 = dd(0.0f, 0.0f);
  if (r < par.num_data && state->has_nonfinite == 0u && state->needs_fallback == 0u) {
    uint nf_e = 0u;
    dd ev_w = f64_bits_to_dd_score(sorted_ev_w_bits[r], &nf_e);
    if (ev_w.x > 0.0f) {
      dd risk = risk_sum[tie_first[r]];
      if (risk.x > 0.0f) {
        dd inv = dd_div(dd_make(1.0f), risk);
        v1 = dd_mul(ev_w, inv);
        v2 = dd_mul(v1, inv);
        if (!isfinite(v1.x) || !isfinite(v2.x)) {
          atomic_fetch_or_explicit(status_flags, 2u, memory_order_relaxed);
          v1 = dd(0.0f, 0.0f);
          v2 = dd(0.0f, 0.0f);
        }
      }
    }
  }
  tg_h1[tid] = v1;
  tg_h2[tid] = v2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint off = 1u; off < 256u; off <<= 1) {
    dd a1 = tg_h1[tid];
    dd a2 = tg_h2[tid];
    if (tid >= off) {
      a1 = dd_add(a1, tg_h1[tid - off]);
      a2 = dd_add(a2, tg_h2[tid - off]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg_h1[tid] = a1;
    tg_h2[tid] = a2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (r < par.num_data) {
    cum_h1[r] = tg_h1[tid];
    cum_h2[r] = tg_h2[tid];
  }
  if (tid == 255u) {
    block_h1[tgid] = tg_h1[255];
    block_h2[tgid] = tg_h2[255];
  }
}

// Pass 6: single-TG exclusive prefix scan over block_h1 & block_h2.
kernel void cox_scan_blocks_prefix_h12(
    device const dd* block_h1 [[buffer(0)]],
    device const dd* block_h2 [[buffer(1)]],
    device dd* prefix_h1 [[buffer(2)]],
    device dd* prefix_h2 [[buffer(3)]],
    constant CoxParams& par [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]]) {
  threadgroup dd tg_h1[256];
  threadgroup dd tg_h2[256];
  dd carry1 = dd(0.0f, 0.0f);
  dd carry2 = dd(0.0f, 0.0f);
  uint nb = par.num_blocks;
  uint num_chunks = (nb + 255u) / 256u;
  for (uint ch = 0u; ch < num_chunks; ++ch) {
    uint blk = ch * 256u + tid;
    tg_h1[tid] = (blk < nb) ? block_h1[blk] : dd(0.0f, 0.0f);
    tg_h2[tid] = (blk < nb) ? block_h2[blk] : dd(0.0f, 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 1u; off < 256u; off <<= 1) {
      dd a1 = tg_h1[tid];
      dd a2 = tg_h2[tid];
      if (tid >= off) {
        a1 = dd_add(a1, tg_h1[tid - off]);
        a2 = dd_add(a2, tg_h2[tid - off]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      tg_h1[tid] = a1;
      tg_h2[tid] = a2;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (blk < nb) {
      dd e1 = (tid > 0u) ? tg_h1[tid - 1u] : dd(0.0f, 0.0f);
      dd e2 = (tid > 0u) ? tg_h2[tid - 1u] : dd(0.0f, 0.0f);
      prefix_h1[blk] = dd_add(e1, carry1);
      prefix_h2[blk] = dd_add(e2, carry2);
    }
    carry1 = dd_add(carry1, tg_h1[255]);
    carry2 = dd_add(carry2, tg_h2[255]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Pass 7: scatter Cox gradients & hessians back to original row indices.
kernel void cox_scatter_grad_hess(
    device const int* sort_order [[buffer(0)]],
    device const int* tie_last [[buffer(1)]],
    device const ulong* sorted_w_bits [[buffer(2)]],
    device const ulong* sorted_ev_w_bits [[buffer(3)]],
    device const dd* exp_s [[buffer(4)]],
    device const dd* cum_h1 [[buffer(5)]],
    device const dd* cum_h2 [[buffer(6)]],
    device const dd* prefix_h1 [[buffer(7)]],
    device const dd* prefix_h2 [[buffer(8)]],
    device const CoxMaxState* state [[buffer(9)]],
    device float* gradients [[buffer(10)]],
    device float* hessians [[buffer(11)]],
    constant CoxParams& par [[buffer(12)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= par.num_data || state->has_nonfinite != 0u || state->needs_fallback != 0u) return;
  int row = sort_order[gid];
  uint nf_w = 0u;
  dd w = f64_bits_to_dd_score(sorted_w_bits[gid], &nf_w);
  if (w.x == 0.0f) {
    gradients[row] = 0.0f;
    hessians[row] = 0.0f;
    return;
  }
  uint last = uint(tie_last[gid]);
  uint last_blk = last >> 8;
  dd h1 = dd_add(cum_h1[last], prefix_h1[last_blk]);
  dd h2 = dd_add(cum_h2[last], prefix_h2[last_blk]);
  dd es = exp_s[gid];
  uint nf_e = 0u;
  dd ev_w = f64_bits_to_dd_score(sorted_ev_w_bits[gid], &nf_e);
  dd es_h1 = dd_mul(es, h1);
  dd g = dd_sub(es_h1, ev_w);
  dd raw_h = dd_sub(es_h1, dd_mul(dd_mul(es, es), h2));
  float gf = dd_to_f32(g);
  float hf = dd_to_f32(raw_h);
  gradients[row] = gf;
  hessians[row] = (hf > 1.0e-16f) ? hf : 1.0e-16f;
}

// Cox NLL reduction (reuses Passes 1-4).
kernel void cox_nll_reduce(
    device const ulong* score_bits [[buffer(0)]],
    device const int* sort_order [[buffer(1)]],
    device const int* tie_first [[buffer(2)]],
    device const ulong* sorted_ev_w_bits [[buffer(3)]],
    device const dd* risk_sum [[buffer(4)]],
    device const CoxMaxState* state [[buffer(5)]],
    device dd* partial_nll [[buffer(6)]],
    constant CoxParams& par [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
  threadgroup dd tg_sum[256];
  dd acc = dd(0.0f, 0.0f);
  if (state->has_nonfinite == 0u && state->needs_fallback == 0u) {
    uint nf_m = 0u;
    dd s_max = f64_bits_to_dd_score(state->s_max_bits, &nf_m);
    uint stride = par.max_blocks * tg_size;
    for (uint r = tgid * tg_size + tid; r < par.num_data; r += stride) {
      uint nf_e = 0u;
      dd ev_w = f64_bits_to_dd_score(sorted_ev_w_bits[r], &nf_e);
      if (ev_w.x > 0.0f) {
        uint nf_s = 0u;
        dd s = f64_bits_to_dd_score(score_bits[sort_order[r]], &nf_s);
        dd risk = risk_sum[tie_first[r]];
        dd denom = (risk.x > 1.0e-35f) ? risk : dd_make(1.0e-35f);
        dd term = dd_add(dd_log(denom), dd_sub(s_max, s));
        acc = dd_add(acc, dd_mul(ev_w, term));
      }
    }
  }
  tg_sum[tid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint off = tg_size >> 1; off > 0u; off >>= 1) {
    if (tid < off) {
      tg_sum[tid] = dd_add(tg_sum[tid], tg_sum[tid + off]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    partial_nll[tgid] = tg_sum[0];
  }
}
)METAL";

struct BoostingOpsState {
  std::mutex mu;
  bool initialized = false;
  bool available = false;
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> lib = nil;

  id<MTLComputePipelineState> pso_langevin = nil;
  id<MTLComputePipelineState> pso_nesterov_update = nil;
  id<MTLComputePipelineState> pso_nesterov_dot = nil;
  id<MTLComputePipelineState> pso_negbin_grad = nil;
  id<MTLComputePipelineState> pso_negbin_mle = nil;
  id<MTLComputePipelineState> pso_count_metric = nil;
  id<MTLComputePipelineState> pso_aft_grad = nil;
  id<MTLComputePipelineState> pso_aft_nll = nil;
  id<MTLComputePipelineState> pso_cox_max_part = nil;
  id<MTLComputePipelineState> pso_cox_max_final = nil;
  id<MTLComputePipelineState> pso_cox_exp_suffix = nil;
  id<MTLComputePipelineState> pso_cox_scan_blocks_suffix = nil;
  id<MTLComputePipelineState> pso_cox_add_risk = nil;
  id<MTLComputePipelineState> pso_cox_prefix_h12 = nil;
  id<MTLComputePipelineState> pso_cox_scan_blocks_h12 = nil;
  id<MTLComputePipelineState> pso_cox_scatter = nil;
  id<MTLComputePipelineState> pso_cox_nll = nil;

  // Reusable shared scratch buffers.
  id<MTLBuffer> dummy_buf = nil;
  id<MTLBuffer> flag_buf = nil;
  id<MTLBuffer> partial_a = nil;
  id<MTLBuffer> partial_b = nil;
  id<MTLBuffer> partial_c = nil;
  id<MTLBuffer> cox_state_buf = nil;
  id<MTLBuffer> cox_block_keys = nil;
  id<MTLBuffer> cox_block_min_keys = nil;
  id<MTLBuffer> cox_block_valid = nil;
  id<MTLBuffer> cox_exp_s = nil;
  id<MTLBuffer> cox_risk_sum = nil;
  id<MTLBuffer> cox_cum_h1 = nil;
  id<MTLBuffer> cox_cum_h2 = nil;
  id<MTLBuffer> cox_block_tot = nil;
  id<MTLBuffer> cox_block_suf = nil;
  id<MTLBuffer> cox_block_h1 = nil;
  id<MTLBuffer> cox_block_h2 = nil;
  id<MTLBuffer> cox_pref_h1 = nil;
  id<MTLBuffer> cox_pref_h2 = nil;
  size_t cox_cap_rows = 0;
  size_t cox_cap_blocks = 0;

  // Persistent shared staging pool (eliminates per-iteration MTLBuffer allocations).
  id<MTLBuffer> stage_pool[8] = {nil, nil, nil, nil, nil, nil, nil, nil};

  // Short-lived resource-lifecycle mutex for shared_buf_registry and cox_tables.
  // NEVER held across Log::Warning or waitUntilCompleted, preventing any re-entrant
  // teardown deadlock from Python GC/logging callbacks and avoiding contention with GPU work.
  std::mutex registry_mu;

  // Registry of active MetalSharedScoreBuffer allocations so MappedBuffer::Bind
  // operates zero-copy for any row count (even when byte_len % vm_page_size != 0).
  std::unordered_map<const void*, id<MTLBuffer>> shared_buf_registry;

  // Per-instance cached immutable Cox tables keyed by unique monotonic cache_id
  // (released on objective/metric destruction or re-Init; zero eviction between
  // objective and multiple validation metrics, zero stale pointer reuse).
  struct CoxTableEntry {
    data_size_t n = 0;
    id<MTLBuffer> buf_so = nil;
    id<MTLBuffer> buf_tf = nil;
    id<MTLBuffer> buf_tl = nil;
    id<MTLBuffer> buf_sw = nil;
    id<MTLBuffer> buf_sew = nil;
  };
  std::unordered_map<uint64_t, CoxTableEntry> cox_tables;
  std::atomic<uint64_t> zero_copy_langevin_count{0};
  std::atomic<uint64_t> cox_upload_count{0};

  bool EnsureInit() {
    if (initialized) return available;
    initialized = true;
    auto& ctx = MetalContext::Instance();
    if (!ctx.IsAvailable()) return false;
    device = (__bridge id<MTLDevice>)ctx.device();
    queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    if (device == nil || queue == nil) return false;
    auto make_pso = [&](const char* name) -> id<MTLComputePipelineState> {
      id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)
          ctx.GetOrCreatePipeline(kMetalBoostingOpsLibKey, kMetalBoostingOpsSource, name,
                                  MetalMathMode::kSafe);
      if (pso == nil) {
        Log::Warning("MetalBoostingOps pipeline '%s' failed", name);
      }
      return pso;
    };
    pso_langevin = make_pso("langevin_add_noise");
    pso_nesterov_update = make_pso("nesterov_update_lookahead");
    pso_nesterov_dot = make_pso("nesterov_grad_dot");
    pso_negbin_grad = make_pso("negbin_get_gradients");
    pso_negbin_mle = make_pso("negbin_profile_mle_sums");
    pso_count_metric = make_pso("count_deviance_reduce");
    pso_aft_grad = make_pso("survival_aft_get_gradients");
    pso_aft_nll = make_pso("survival_aft_nll_reduce");
    pso_cox_max_part = make_pso("cox_score_max_part");
    pso_cox_max_final = make_pso("cox_score_max_final");
    pso_cox_exp_suffix = make_pso("cox_exp_and_block_suffix");
    pso_cox_scan_blocks_suffix = make_pso("cox_scan_blocks_suffix");
    pso_cox_add_risk = make_pso("cox_add_risk_suffix");
    pso_cox_prefix_h12 = make_pso("cox_block_prefix_h12");
    pso_cox_scan_blocks_h12 = make_pso("cox_scan_blocks_prefix_h12");
    pso_cox_scatter = make_pso("cox_scatter_grad_hess");
    pso_cox_nll = make_pso("cox_nll_reduce");

    dummy_buf = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    flag_buf = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
    partial_a = [device newBufferWithLength:1024 * 8 options:MTLResourceStorageModeShared];
    partial_b = [device newBufferWithLength:1024 * 8 options:MTLResourceStorageModeShared];
    partial_c = [device newBufferWithLength:1024 * 8 options:MTLResourceStorageModeShared];
    cox_state_buf = [device newBufferWithLength:32 options:MTLResourceStorageModeShared];
    cox_block_keys = [device newBufferWithLength:512 * sizeof(uint64_t) options:MTLResourceStorageModeShared];
    cox_block_min_keys = [device newBufferWithLength:512 * sizeof(uint64_t) options:MTLResourceStorageModeShared];
    cox_block_valid = [device newBufferWithLength:512 * sizeof(uint32_t) options:MTLResourceStorageModeShared];

    available = (pso_langevin != nil && pso_nesterov_update != nil && pso_nesterov_dot != nil &&
                 pso_negbin_grad != nil && pso_negbin_mle != nil && pso_count_metric != nil &&
                 pso_aft_grad != nil && pso_aft_nll != nil && pso_cox_max_part != nil &&
                 pso_cox_max_final != nil && pso_cox_exp_suffix != nil &&
                 pso_cox_scan_blocks_suffix != nil && pso_cox_add_risk != nil &&
                 pso_cox_prefix_h12 != nil && pso_cox_scan_blocks_h12 != nil &&
                 pso_cox_scatter != nil && pso_cox_nll != nil && dummy_buf != nil &&
                 flag_buf != nil && partial_a != nil && partial_b != nil && partial_c != nil &&
                 cox_state_buf != nil && cox_block_keys != nil && cox_block_min_keys != nil &&
                 cox_block_valid != nil);
    return available;
  }

  id<MTLBuffer> EnsureStageSlot(int slot, size_t bytes) {
    const size_t need = std::max<size_t>(16, bytes);
    if (stage_pool[slot] != nil && [stage_pool[slot] length] >= need) {
      return stage_pool[slot];
    }
    const size_t cap = std::max(need, stage_pool[slot] != nil ? ([stage_pool[slot] length] * 2) : need);
    id<MTLBuffer> b = [device newBufferWithLength:cap options:MTLResourceStorageModeShared];
    if (b != nil) {
      stage_pool[slot] = b;
    }
    return b;
  }

  bool EnsureCoxTables(uint64_t cache_id,
                       data_size_t num_data,
                       const data_size_t* sort_order,
                       const data_size_t* tie_first,
                       const data_size_t* tie_last,
                       const double* sorted_w,
                       const double* sorted_event_w,
                       CoxTableEntry* out_entry) {
    if (cache_id == 0 || out_entry == nullptr) return false;
    {
      std::lock_guard<std::mutex> lock(registry_mu);
      auto it = cox_tables.find(cache_id);
      if (it != cox_tables.end() && it->second.n == num_data &&
          it->second.buf_so != nil && it->second.buf_tf != nil &&
          it->second.buf_sw != nil && it->second.buf_sew != nil &&
          (tie_last == nullptr || it->second.buf_tl != nil)) {
        *out_entry = it->second;
        return true;
      }
    }
    const size_t n = static_cast<size_t>(num_data);
    CoxTableEntry entry{};
    bool need_base = true;
    {
      std::lock_guard<std::mutex> lock(registry_mu);
      auto it = cox_tables.find(cache_id);
      if (it != cox_tables.end() && it->second.n == num_data &&
          it->second.buf_so != nil && it->second.buf_tf != nil &&
          it->second.buf_sw != nil && it->second.buf_sew != nil) {
        entry = it->second;
        need_base = false;
      }
    }
    if (need_base) {
      entry.buf_so = [device newBufferWithBytes:sort_order length:n * sizeof(data_size_t) options:MTLResourceStorageModeShared];
      entry.buf_tf = [device newBufferWithBytes:tie_first length:n * sizeof(data_size_t) options:MTLResourceStorageModeShared];
      entry.buf_sw = [device newBufferWithBytes:sorted_w length:n * sizeof(double) options:MTLResourceStorageModeShared];
      entry.buf_sew = [device newBufferWithBytes:sorted_event_w length:n * sizeof(double) options:MTLResourceStorageModeShared];
      if (entry.buf_so == nil || entry.buf_tf == nil || entry.buf_sw == nil || entry.buf_sew == nil) {
        return false;
      }
      entry.n = num_data;
      cox_upload_count.fetch_add(1, std::memory_order_relaxed);
    }
    if (tie_last != nullptr && entry.buf_tl == nil) {
      entry.buf_tl = [device newBufferWithBytes:tie_last length:n * sizeof(data_size_t) options:MTLResourceStorageModeShared];
      if (entry.buf_tl == nil) {
        return false;
      }
    }
    {
      std::lock_guard<std::mutex> lock(registry_mu);
      cox_tables[cache_id] = entry;
    }
    *out_entry = entry;
    return true;
  }

  bool EnsureCoxScratch(size_t n_rows, size_t n_blocks, bool need_h12) {
    if (n_rows > cox_cap_rows) {
      size_t cap = std::max(n_rows, cox_cap_rows * 2);
      cox_exp_s = [device newBufferWithLength:cap * 8 options:MTLResourceStorageModePrivate];
      cox_risk_sum = [device newBufferWithLength:cap * 8 options:MTLResourceStorageModePrivate];
      cox_cum_h1 = [device newBufferWithLength:cap * 8 options:MTLResourceStorageModePrivate];
      cox_cum_h2 = [device newBufferWithLength:cap * 8 options:MTLResourceStorageModePrivate];
      if (cox_exp_s == nil || cox_risk_sum == nil || cox_cum_h1 == nil || cox_cum_h2 == nil) {
        cox_cap_rows = 0;
        return false;
      }
      cox_cap_rows = cap;
    }
    if (n_blocks > cox_cap_blocks) {
      size_t bcap = std::max(n_blocks, cox_cap_blocks * 2);
      cox_block_tot = [device newBufferWithLength:bcap * 8 options:MTLResourceStorageModePrivate];
      cox_block_suf = [device newBufferWithLength:bcap * 8 options:MTLResourceStorageModePrivate];
      cox_block_h1 = [device newBufferWithLength:bcap * 8 options:MTLResourceStorageModePrivate];
      cox_block_h2 = [device newBufferWithLength:bcap * 8 options:MTLResourceStorageModePrivate];
      cox_pref_h1 = [device newBufferWithLength:bcap * 8 options:MTLResourceStorageModePrivate];
      cox_pref_h2 = [device newBufferWithLength:bcap * 8 options:MTLResourceStorageModePrivate];
      if (cox_block_tot == nil || cox_block_suf == nil || cox_block_h1 == nil ||
          cox_block_h2 == nil || cox_pref_h1 == nil || cox_pref_h2 == nil) {
        cox_cap_blocks = 0;
        return false;
      }
      cox_cap_blocks = bcap;
    }
    (void)need_h12;
    return true;
  }
};

BoostingOpsState& GetState() {
  // Immortal singleton: avoids static destruction order races with MetalSharedScoreBuffer
  // and SurvivalCoxLoss/CoxNLLMetric destructors at process exit.
  static BoostingOpsState* s = new BoostingOpsState();
  return *s;
}

// Wrap a host pointer as a Metal buffer: zero-copy when backed by MetalSharedScoreBuffer
// or when page-aligned & page-multiple; otherwise reuse a persistent shared staging slot.
struct MappedBuffer {
  id<MTLBuffer> buf = nil;
  size_t offset = 0;
  bool needs_writeback = false;
  void* host_ptr = nullptr;
  size_t byte_len = 0;

  bool Bind(BoostingOpsState& st, int slot, const void* ptr, size_t len, bool copy_in) {
    host_ptr = const_cast<void*>(ptr);
    byte_len = len;
    offset = 0;
    needs_writeback = false;
    if (len == 0 || ptr == nullptr) return false;
    {
      std::lock_guard<std::mutex> lock(st.registry_mu);
      auto reg_it = st.shared_buf_registry.find(ptr);
      if (reg_it != st.shared_buf_registry.end() && reg_it->second != nil &&
          [reg_it->second length] >= len) {
        buf = reg_it->second;
        return true;
      }
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const size_t page = static_cast<size_t>(vm_page_size);
    if (page > 0 && (addr % page) == 0 && (len % page) == 0) {
      buf = [st.device newBufferWithBytesNoCopy:const_cast<void*>(ptr)
                                         length:len
                                        options:MTLResourceStorageModeShared
                                    deallocator:nil];
      if (buf != nil) {
        return true;
      }
    }
    buf = st.EnsureStageSlot(slot, len);
    if (buf == nil) return false;
    if (copy_in) {
      std::memcpy([buf contents], ptr, len);
    }
    needs_writeback = true;
    return true;
  }

  void WriteBackIfNeeded() const {
    if (needs_writeback && buf != nil && host_ptr != nullptr && byte_len > 0) {
      std::memcpy(host_ptr, [buf contents], byte_len);
    }
  }
};

inline double SumDDPartials(id<MTLBuffer> buf, uint32_t count) {
  const float* ptr = static_cast<const float*>([buf contents]);
  double acc = 0.0;
  for (uint32_t i = 0; i < count; ++i) {
    acc += static_cast<double>(ptr[2 * i]) + static_cast<double>(ptr[2 * i + 1]);
  }
  return acc;
}

}  // namespace

MetalSharedScoreBuffer::~MetalSharedScoreBuffer() { Clear(); }

void MetalSharedScoreBuffer::Clear() {
  if (mtl_buf_ == nullptr) {
    data_ = nullptr;
    size_ = 0;
    capacity_ = 0;
    return;
  }
  @autoreleasepool {
    auto& st = GetState();
    {
      std::lock_guard<std::mutex> lock(st.registry_mu);
      if (data_ != nullptr) {
        st.shared_buf_registry.erase(data_);
      }
    }
    id<MTLBuffer> released = (__bridge_transfer id<MTLBuffer>)mtl_buf_;
    (void)released;
  }
  mtl_buf_ = nullptr;
  data_ = nullptr;
  size_ = 0;
  capacity_ = 0;
}

bool MetalSharedScoreBuffer::Resize(size_t count) {
  if (count <= capacity_ && mtl_buf_ != nullptr) {
    size_ = count;
    return true;
  }
  auto& ctx = MetalContext::Instance();
  if (!ctx.IsAvailable()) return false;
  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    if (dev == nil) return false;
    const size_t max_elems = static_cast<size_t>([dev maxBufferLength]) / sizeof(score_t);
    if (count > max_elems) {
      return false;
    }
    const size_t grown_cap = std::max<size_t>(count, std::max<size_t>(16, capacity_ * 2));
    const size_t new_cap = std::min<size_t>(grown_cap, max_elems);
    const size_t bytes = new_cap * sizeof(score_t);
    id<MTLBuffer> new_buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (new_buf == nil) return false;
    score_t* new_ptr = static_cast<score_t*>([new_buf contents]);
    if (data_ != nullptr && size_ > 0) {
      std::memcpy(new_ptr, data_, std::min(size_, count) * sizeof(score_t));
    }
    auto& st = GetState();
    {
      std::lock_guard<std::mutex> lock(st.registry_mu);
      if (data_ != nullptr) {
        st.shared_buf_registry.erase(data_);
      }
      st.shared_buf_registry[new_ptr] = new_buf;
    }
    if (mtl_buf_ != nullptr) {
      id<MTLBuffer> old_buf = (__bridge_transfer id<MTLBuffer>)mtl_buf_;
      (void)old_buf;
    }
    mtl_buf_ = (__bridge_retained void*)new_buf;
    data_ = new_ptr;
    size_ = count;
    capacity_ = new_cap;
    return true;
  }
}

uint64_t MetalCoxAllocateCacheId() {
  static std::atomic<uint64_t> next_id{1};
  return next_id.fetch_add(1, std::memory_order_relaxed);
}

void MetalCoxReleaseCache(uint64_t cache_id) {
  if (cache_id == 0) return;
  @autoreleasepool {
    auto& st = GetState();
    std::lock_guard<std::mutex> lock(st.registry_mu);
    st.cox_tables.erase(cache_id);
  }
}

uint64_t MetalBoostingOpsGetZeroCopyLangevinCount() {
  return GetState().zero_copy_langevin_count.load(std::memory_order_relaxed);
}

uint64_t MetalBoostingOpsGetCoxUploadCount() {
  return GetState().cox_upload_count.load(std::memory_order_relaxed);
}

bool MetalLangevinAddNoise(data_size_t num_data,
                           int num_planes,
                           double noise_std,
                           int iter,
                           uint32_t seed,
                           const label_t* weights,
                           score_t* gradients) {
  if (num_data <= 0 || num_planes <= 0 || gradients == nullptr) return false;
  const int64_t total = static_cast<int64_t>(num_data) * static_cast<int64_t>(num_planes);
  if (total < 65536 || total > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    return false;
  }
  @autoreleasepool {
    auto& st = GetState();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.EnsureInit()) return false;

    const size_t gbytes = static_cast<size_t>(total) * sizeof(score_t);
    MappedBuffer g_buf, w_buf;
    if (!g_buf.Bind(st, 0, gradients, gbytes, true)) {
      Log::Warning("MetalLangevinAddNoise: failed to stage gradients; falling back to CPU.");
      return false;
    }
    // Single writable buffer argument avoids MSL buffer aliasing UB:
    // - zero-copy path (!needs_writeback): mutates shared UMA buffer directly (0 bytes copied).
    // - staged path (needs_writeback): mutates stage_pool[0] and writes back only on success.
    const bool zero_copy_inplace = !g_buf.needs_writeback;
    id<MTLBuffer> w_mtl = st.dummy_buf;
    if (weights != nullptr) {
      if (!w_buf.Bind(st, 1, weights, static_cast<size_t>(num_data) * sizeof(label_t), true)) {
        Log::Warning("MetalLangevinAddNoise: failed to stage weights; falling back to CPU.");
        return false;
      }
      w_mtl = w_buf.buf;
    }

    LangevinParams params{};
    params.num_data = static_cast<uint32_t>(num_data);
    params.num_planes = static_cast<uint32_t>(num_planes);
    params.iter = static_cast<uint32_t>(iter);
    params.seed = seed;
    params.has_weights = (weights != nullptr) ? 1u : 0u;
    SplitDoubleToHiLo(noise_std, &params.noise_std_hi, &params.noise_std_lo);

    id<MTLCommandBuffer> cb = [st.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (cb == nil || enc == nil) {
      Log::Warning("MetalLangevinAddNoise: failed to create command encoder; falling back to CPU.");
      return false;
    }
    [enc setComputePipelineState:st.pso_langevin];
    [enc setBuffer:g_buf.buf offset:0 atIndex:0];
    [enc setBuffer:w_mtl offset:0 atIndex:1];
    [enc setBytes:&params length:sizeof(params) atIndex:2];
    const uint32_t tg = 256u;
    const uint32_t grid = (static_cast<uint32_t>(total) + tg - 1u) / tg;
    [enc dispatchThreadgroups:MTLSizeMake(grid, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] != MTLCommandBufferStatusCompleted) {
      if (zero_copy_inplace) {
        Log::Fatal("MetalLangevinAddNoise: in-place Metal command buffer failed (status=%ld)",
                   static_cast<long>([cb status]));  // NOLINT(runtime/int)
      }
      Log::Warning("MetalLangevinAddNoise: Metal command buffer failed; falling back to CPU.");
      return false;
    }
    if (zero_copy_inplace) {
      st.zero_copy_langevin_count.fetch_add(1, std::memory_order_relaxed);
    } else {
      g_buf.WriteBackIfNeeded();
    }
    return true;
  }
}

bool MetalNesterovUpdateLookahead(int64_t total_size,
                                  const double* cur_f,
                                  const double* prev_f,
                                  double beta,
                                  double* dst) {
  if (total_size < 65536 || total_size > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) ||
      cur_f == nullptr || prev_f == nullptr || dst == nullptr) {
    return false;
  }
  if (!std::isfinite(beta) || std::fabs(beta) > 1e10) {
    Log::Warning("MetalNesterovUpdateLookahead: extreme/non-finite beta; falling back to CPU.");
    return false;
  }
  @autoreleasepool {
    auto& st = GetState();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.EnsureInit()) return false;

    const size_t bytes = static_cast<size_t>(total_size) * sizeof(double);
    MappedBuffer cf_buf, pf_buf, dst_buf;
    if (!cf_buf.Bind(st, 0, cur_f, bytes, true) ||
        !pf_buf.Bind(st, 1, prev_f, bytes, true) ||
        !dst_buf.Bind(st, 2, dst, bytes, false)) {
      Log::Warning("MetalNesterovUpdateLookahead: buffer allocation failed; falling back to CPU.");
      return false;
    }
    *static_cast<uint32_t*>([st.flag_buf contents]) = 0u;

    NesterovParams params{};
    params.total_size = static_cast<uint64_t>(total_size);
    SplitDoubleToHiLo(beta, &params.beta_hi, &params.beta_lo);

    id<MTLCommandBuffer> cb = [st.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (cb == nil || enc == nil) {
      Log::Warning("MetalNesterovUpdateLookahead: failed to create command encoder; falling back to CPU.");
      return false;
    }
    [enc setComputePipelineState:st.pso_nesterov_update];
    [enc setBuffer:cf_buf.buf offset:0 atIndex:0];
    [enc setBuffer:pf_buf.buf offset:0 atIndex:1];
    [enc setBuffer:dst_buf.buf offset:0 atIndex:2];
    [enc setBuffer:st.flag_buf offset:0 atIndex:3];
    [enc setBytes:&params length:sizeof(params) atIndex:4];
    const uint32_t tg = 256u;
    const uint32_t grid = (static_cast<uint32_t>(total_size) + tg - 1u) / tg;
    [enc dispatchThreadgroups:MTLSizeMake(grid, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] != MTLCommandBufferStatusCompleted) {
      Log::Warning("MetalNesterovUpdateLookahead: Metal command buffer failed; falling back to CPU.");
      return false;
    }
    if (*static_cast<uint32_t*>([st.flag_buf contents]) != 0u) {
      Log::Warning("MetalNesterovUpdateLookahead: score range exceeded Metal dd range; falling back to CPU.");
      return false;
    }
    dst_buf.WriteBackIfNeeded();
    return true;
  }
}

bool MetalNesterovGradDot(int64_t total_size,
                          const double* cur_f,
                          const double* prev_f,
                          const score_t* gradients,
                          double* out_dot) {
  if (total_size < 65536 || cur_f == nullptr || prev_f == nullptr ||
      gradients == nullptr || out_dot == nullptr) {
    return false;
  }
  @autoreleasepool {
    auto& st = GetState();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.EnsureInit()) return false;

    const size_t dbytes = static_cast<size_t>(total_size) * sizeof(double);
    const size_t gbytes = static_cast<size_t>(total_size) * sizeof(score_t);
    MappedBuffer cf_buf, pf_buf, g_buf;
    if (!cf_buf.Bind(st, 0, cur_f, dbytes, true) ||
        !pf_buf.Bind(st, 1, prev_f, dbytes, true) ||
        !g_buf.Bind(st, 2, gradients, gbytes, true)) {
      Log::Warning("MetalNesterovGradDot: buffer allocation failed; falling back to CPU.");
      return false;
    }
    *static_cast<uint32_t*>([st.flag_buf contents]) = 0u;

    const uint32_t tg = 256u;
    const uint32_t n_blocks = static_cast<uint32_t>(
        std::min<int64_t>(512, (total_size + tg - 1) / tg));
    NesterovParams params{};
    params.total_size = static_cast<uint64_t>(total_size);
    params.num_blocks = n_blocks;

    id<MTLCommandBuffer> cb = [st.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (cb == nil || enc == nil) {
      Log::Warning("MetalNesterovGradDot: failed to create command encoder; falling back to CPU.");
      return false;
    }
    [enc setComputePipelineState:st.pso_nesterov_dot];
    [enc setBuffer:cf_buf.buf offset:0 atIndex:0];
    [enc setBuffer:pf_buf.buf offset:0 atIndex:1];
    [enc setBuffer:g_buf.buf offset:0 atIndex:2];
    [enc setBuffer:st.partial_a offset:0 atIndex:3];
    [enc setBuffer:st.flag_buf offset:0 atIndex:4];
    [enc setBytes:&params length:sizeof(params) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] != MTLCommandBufferStatusCompleted) {
      Log::Warning("MetalNesterovGradDot: Metal command buffer failed; falling back to CPU.");
      return false;
    }
    if (*static_cast<uint32_t*>([st.flag_buf contents]) != 0u) {
      Log::Warning("MetalNesterovGradDot: score/gradient range exceeded Metal dd range; falling back to CPU.");
      return false;
    }
    const double dot = SumDDPartials(st.partial_a, n_blocks);
    if (!std::isfinite(dot)) {
      Log::Warning("MetalNesterovGradDot: non-finite Metal partial reduction; falling back to CPU.");
      return false;
    }
    *out_dot = dot;
    return true;
  }
}

bool MetalNegBinGetGradients(data_size_t num_data,
                             const double* score,
                             const label_t* label,
                             const label_t* weights,
                             double r,
                             score_t* gradients,
                             score_t* hessians) {
  if (num_data < 16384 || score == nullptr || label == nullptr ||
      gradients == nullptr || hessians == nullptr || !(r > 0.0) || !std::isfinite(r)) {
    return false;
  }
  @autoreleasepool {
    auto& st = GetState();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.EnsureInit()) return false;

    const size_t n = static_cast<size_t>(num_data);
    MappedBuffer sc_buf, y_buf, w_buf, g_buf, h_buf;
    if (!sc_buf.Bind(st, 0, score, n * sizeof(double), true) ||
        !y_buf.Bind(st, 1, label, n * sizeof(label_t), true) ||
        !g_buf.Bind(st, 2, gradients, n * sizeof(score_t), false) ||
        !h_buf.Bind(st, 3, hessians, n * sizeof(score_t), false)) {
      Log::Warning("MetalNegBinGetGradients: buffer allocation failed; falling back to CPU.");
      return false;
    }
    id<MTLBuffer> w_mtl = st.dummy_buf;
    if (weights != nullptr) {
      if (!w_buf.Bind(st, 4, weights, n * sizeof(label_t), true)) {
        Log::Warning("MetalNegBinGetGradients: weight buffer allocation failed; falling back to CPU.");
        return false;
      }
      w_mtl = w_buf.buf;
    }

    *static_cast<uint32_t*>([st.flag_buf contents]) = 0u;
    NegBinParams params{};
    params.num_data = static_cast<uint32_t>(num_data);
    params.has_weights = (weights != nullptr) ? 1u : 0u;
    SplitDoubleToHiLo(r, &params.r_hi, &params.r_lo);
    SplitDoubleToHiLo(std::log(r), &params.log_r_hi, &params.log_r_lo);

    id<MTLCommandBuffer> cb = [st.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (cb == nil || enc == nil) {
      Log::Warning("MetalNegBinGetGradients: failed to create command encoder; falling back to CPU.");
      return false;
    }
    [enc setComputePipelineState:st.pso_negbin_grad];
    [enc setBuffer:sc_buf.buf offset:0 atIndex:0];
    [enc setBuffer:y_buf.buf offset:0 atIndex:1];
    [enc setBuffer:w_mtl offset:0 atIndex:2];
    [enc setBuffer:g_buf.buf offset:0 atIndex:3];
    [enc setBuffer:h_buf.buf offset:0 atIndex:4];
    [enc setBuffer:st.flag_buf offset:0 atIndex:5];
    [enc setBytes:&params length:sizeof(params) atIndex:6];
    const uint32_t tg = 256u;
    const uint32_t grid = (static_cast<uint32_t>(num_data) + tg - 1u) / tg;
    [enc dispatchThreadgroups:MTLSizeMake(grid, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] != MTLCommandBufferStatusCompleted) {
      Log::Warning("MetalNegBinGetGradients: Metal command buffer failed; falling back to CPU.");
      return false;
    }
    if (*static_cast<uint32_t*>([st.flag_buf contents]) != 0u) {
      Log::Warning("MetalNegBinGetGradients: non-finite score encountered; falling back to CPU.");
      return false;
    }
    g_buf.WriteBackIfNeeded();
    h_buf.WriteBackIfNeeded();
    return true;
  }
}

bool MetalNegBinProfileMLESums(data_size_t num_data,
                               const double* score,
                               const label_t* label,
                               const label_t* weights,
                               double r,
                               double log_r,
                               double psi_r,
                               double psi1_r,
                               double* out_sum_g,
                               double* out_sum_h,
                               double* out_sum_hf) {
  if (num_data < 16384 || score == nullptr || label == nullptr ||
      out_sum_g == nullptr || out_sum_h == nullptr || out_sum_hf == nullptr) {
    return false;
  }
  @autoreleasepool {
    auto& st = GetState();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.EnsureInit()) return false;

    const size_t n = static_cast<size_t>(num_data);
    MappedBuffer sc_buf, y_buf, w_buf;
    if (!sc_buf.Bind(st, 0, score, n * sizeof(double), true) ||
        !y_buf.Bind(st, 1, label, n * sizeof(label_t), true)) {
      Log::Warning("MetalNegBinProfileMLESums: buffer allocation failed; falling back to CPU.");
      return false;
    }
    id<MTLBuffer> w_mtl = st.dummy_buf;
    if (weights != nullptr) {
      if (!w_buf.Bind(st, 2, weights, n * sizeof(label_t), true)) {
        Log::Warning("MetalNegBinProfileMLESums: weight buffer allocation failed; falling back to CPU.");
        return false;
      }
      w_mtl = w_buf.buf;
    }

    *static_cast<uint32_t*>([st.flag_buf contents]) = 0u;
    NegBinParams params{};
    params.num_data = static_cast<uint32_t>(num_data);
    params.has_weights = (weights != nullptr) ? 1u : 0u;
    SplitDoubleToHiLo(r, &params.r_hi, &params.r_lo);
    SplitDoubleToHiLo(log_r, &params.log_r_hi, &params.log_r_lo);
    SplitDoubleToHiLo(psi_r, &params.psi_r_hi, &params.psi_r_lo);
    SplitDoubleToHiLo(psi1_r, &params.psi1_r_hi, &params.psi1_r_lo);

    const uint32_t tg = 256u;
    const uint32_t n_blocks = std::min<uint32_t>(512u, (static_cast<uint32_t>(num_data) + tg - 1u) / tg);

    id<MTLCommandBuffer> cb = [st.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (cb == nil || enc == nil) {
      Log::Warning("MetalNegBinProfileMLESums: failed to create command encoder; falling back to CPU.");
      return false;
    }
    [enc setComputePipelineState:st.pso_negbin_mle];
    [enc setBuffer:sc_buf.buf offset:0 atIndex:0];
    [enc setBuffer:y_buf.buf offset:0 atIndex:1];
    [enc setBuffer:w_mtl offset:0 atIndex:2];
    [enc setBuffer:st.partial_a offset:0 atIndex:3];
    [enc setBuffer:st.partial_b offset:0 atIndex:4];
    [enc setBuffer:st.partial_c offset:0 atIndex:5];
    [enc setBuffer:st.flag_buf offset:0 atIndex:6];
    [enc setBytes:&params length:sizeof(params) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] != MTLCommandBufferStatusCompleted) {
      Log::Warning("MetalNegBinProfileMLESums: Metal command buffer failed; falling back to CPU.");
      return false;
    }
    if (*static_cast<uint32_t*>([st.flag_buf contents]) != 0u) {
      Log::Warning("MetalNegBinProfileMLESums: non-finite score encountered; falling back to CPU.");
      return false;
    }

    const double sg = SumDDPartials(st.partial_a, n_blocks);
    const double sh = SumDDPartials(st.partial_b, n_blocks);
    const double shf = SumDDPartials(st.partial_c, n_blocks);
    if (!std::isfinite(sg) || !std::isfinite(sh) || !std::isfinite(shf)) {
      Log::Warning("MetalNegBinProfileMLESums: non-finite partial reduction; falling back to CPU.");
      return false;
    }
    *out_sum_g = sg;
    *out_sum_h = sh;
    *out_sum_hf = shf;
    return true;
  }
}

bool MetalCountDevianceReduce(MetalCountMetricKind kind,
                              data_size_t num_data,
                              const double* score,
                              const label_t* label,
                              const label_t* weights,
                              MetalScoreTransformKind transform,
                              double param,
                              double* out_sum_loss) {
  if (num_data < 16384 || score == nullptr || label == nullptr || out_sum_loss == nullptr) {
    return false;
  }
  @autoreleasepool {
    auto& st = GetState();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.EnsureInit()) return false;

    const size_t n = static_cast<size_t>(num_data);
    MappedBuffer sc_buf, y_buf, w_buf;
    if (!sc_buf.Bind(st, 0, score, n * sizeof(double), true) ||
        !y_buf.Bind(st, 1, label, n * sizeof(label_t), true)) {
      Log::Warning("MetalCountDevianceReduce: buffer allocation failed; falling back to CPU.");
      return false;
    }
    id<MTLBuffer> w_mtl = st.dummy_buf;
    if (weights != nullptr) {
      if (!w_buf.Bind(st, 2, weights, n * sizeof(label_t), true)) {
        Log::Warning("MetalCountDevianceReduce: weight buffer allocation failed; falling back to CPU.");
        return false;
      }
      w_mtl = w_buf.buf;
    }

    *static_cast<uint32_t*>([st.flag_buf contents]) = 0u;
    CountMetricParams params{};
    params.num_data = static_cast<uint32_t>(num_data);
    params.metric_kind = static_cast<uint32_t>(kind);
    params.transform_kind = static_cast<uint32_t>(transform);
    params.has_weights = (weights != nullptr) ? 1u : 0u;
    SplitDoubleToHiLo(param, &params.param_hi, &params.param_lo);
    if (kind == MetalCountMetricKind::kNegBinNLL && param > 0.0) {
      SplitDoubleToHiLo(std::lgamma(param), &params.lgamma_param_hi, &params.lgamma_param_lo);
      SplitDoubleToHiLo(std::log(param), &params.log_param_hi, &params.log_param_lo);
    }

    const uint32_t tg = 256u;
    const uint32_t n_blocks = std::min<uint32_t>(512u, (static_cast<uint32_t>(num_data) + tg - 1u) / tg);

    id<MTLCommandBuffer> cb = [st.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (cb == nil || enc == nil) {
      Log::Warning("MetalCountDevianceReduce: failed to create command encoder; falling back to CPU.");
      return false;
    }
    [enc setComputePipelineState:st.pso_count_metric];
    [enc setBuffer:sc_buf.buf offset:0 atIndex:0];
    [enc setBuffer:y_buf.buf offset:0 atIndex:1];
    [enc setBuffer:w_mtl offset:0 atIndex:2];
    [enc setBuffer:st.partial_a offset:0 atIndex:3];
    [enc setBuffer:st.flag_buf offset:0 atIndex:4];
    [enc setBytes:&params length:sizeof(params) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] != MTLCommandBufferStatusCompleted) {
      Log::Warning("MetalCountDevianceReduce: Metal command buffer failed; falling back to CPU.");
      return false;
    }
    if (*static_cast<uint32_t*>([st.flag_buf contents]) != 0u) {
      Log::Warning("MetalCountDevianceReduce: extreme/non-finite input; falling back to CPU.");
      return false;
    }

    const double total_loss = SumDDPartials(st.partial_a, n_blocks);
    if (!std::isfinite(total_loss)) {
      Log::Warning("MetalCountDevianceReduce: partial reduction overflowed float32; falling back to CPU.");
      return false;
    }
    *out_sum_loss = total_loss;
    return true;
  }
}

bool MetalSurvivalAFTGetGradients(data_size_t num_data,
                                  int dist_type,
                                  double scale,
                                  const double* score,
                                  const label_t* label,
                                  const label_t* label_upper_bound,
                                  const label_t* weights,
                                  score_t* gradients,
                                  score_t* hessians) {
  if (num_data < 16384 || score == nullptr || label == nullptr ||
      gradients == nullptr || hessians == nullptr || !(scale > 0.0) || !std::isfinite(scale)) {
    return false;
  }
  @autoreleasepool {
    auto& st = GetState();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.EnsureInit()) return false;

    const size_t n = static_cast<size_t>(num_data);
    MappedBuffer sc_buf, y_buf, ub_buf, w_buf, g_buf, h_buf;
    if (!sc_buf.Bind(st, 0, score, n * sizeof(double), true) ||
        !y_buf.Bind(st, 1, label, n * sizeof(label_t), true) ||
        !g_buf.Bind(st, 2, gradients, n * sizeof(score_t), false) ||
        !h_buf.Bind(st, 3, hessians, n * sizeof(score_t), false)) {
      Log::Warning("MetalSurvivalAFTGetGradients: buffer allocation failed; falling back to CPU.");
      return false;
    }
    id<MTLBuffer> ub_mtl = st.dummy_buf;
    if (label_upper_bound != nullptr) {
      if (!ub_buf.Bind(st, 4, label_upper_bound, n * sizeof(label_t), true)) {
        Log::Warning("MetalSurvivalAFTGetGradients: upper bound buffer allocation failed; falling back to CPU.");
        return false;
      }
      ub_mtl = ub_buf.buf;
    }
    id<MTLBuffer> w_mtl = st.dummy_buf;
    if (weights != nullptr) {
      if (!w_buf.Bind(st, 5, weights, n * sizeof(label_t), true)) {
        Log::Warning("MetalSurvivalAFTGetGradients: weight buffer allocation failed; falling back to CPU.");
        return false;
      }
      w_mtl = w_buf.buf;
    }

    AFTParams params{};
    params.num_data = static_cast<uint32_t>(num_data);
    params.dist_type = static_cast<uint32_t>(dist_type);
    params.has_upper_bound = (label_upper_bound != nullptr) ? 1u : 0u;
    params.has_weights = (weights != nullptr) ? 1u : 0u;
    SplitDoubleToHiLo(scale, &params.sigma_hi, &params.sigma_lo);
    SplitDoubleToHiLo(1.0 / scale, &params.inv_s_hi, &params.inv_s_lo);
    SplitDoubleToHiLo(std::log(scale), &params.log_s_hi, &params.log_s_lo);

    id<MTLCommandBuffer> cb = [st.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (cb == nil || enc == nil) {
      Log::Warning("MetalSurvivalAFTGetGradients: failed to create command encoder; falling back to CPU.");
      return false;
    }
    [enc setComputePipelineState:st.pso_aft_grad];
    [enc setBuffer:sc_buf.buf offset:0 atIndex:0];
    [enc setBuffer:y_buf.buf offset:0 atIndex:1];
    [enc setBuffer:ub_mtl offset:0 atIndex:2];
    [enc setBuffer:w_mtl offset:0 atIndex:3];
    [enc setBuffer:g_buf.buf offset:0 atIndex:4];
    [enc setBuffer:h_buf.buf offset:0 atIndex:5];
    [enc setBytes:&params length:sizeof(params) atIndex:6];
    const uint32_t tg = 256u;
    const uint32_t grid = (static_cast<uint32_t>(num_data) + tg - 1u) / tg;
    [enc dispatchThreadgroups:MTLSizeMake(grid, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] != MTLCommandBufferStatusCompleted) {
      Log::Warning("MetalSurvivalAFTGetGradients: Metal command buffer failed; falling back to CPU.");
      return false;
    }
    g_buf.WriteBackIfNeeded();
    h_buf.WriteBackIfNeeded();
    return true;
  }
}

bool MetalSurvivalAFTNLL(data_size_t num_data,
                         int dist_type,
                         double scale,
                         const double* score,
                         const label_t* label,
                         const label_t* label_upper_bound,
                         const label_t* weights,
                         double* out_sum_loss,
                         bool* out_has_nonfinite) {
  if (num_data < 16384 || score == nullptr || label == nullptr ||
      out_sum_loss == nullptr || out_has_nonfinite == nullptr || !(scale > 0.0)) {
    return false;
  }
  @autoreleasepool {
    auto& st = GetState();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.EnsureInit()) return false;

    const size_t n = static_cast<size_t>(num_data);
    MappedBuffer sc_buf, y_buf, ub_buf, w_buf;
    if (!sc_buf.Bind(st, 0, score, n * sizeof(double), true) ||
        !y_buf.Bind(st, 1, label, n * sizeof(label_t), true)) {
      Log::Warning("MetalSurvivalAFTNLL: buffer allocation failed; falling back to CPU.");
      return false;
    }
    id<MTLBuffer> ub_mtl = st.dummy_buf;
    if (label_upper_bound != nullptr) {
      if (!ub_buf.Bind(st, 2, label_upper_bound, n * sizeof(label_t), true)) {
        Log::Warning("MetalSurvivalAFTNLL: upper bound buffer allocation failed; falling back to CPU.");
        return false;
      }
      ub_mtl = ub_buf.buf;
    }
    id<MTLBuffer> w_mtl = st.dummy_buf;
    if (weights != nullptr) {
      if (!w_buf.Bind(st, 3, weights, n * sizeof(label_t), true)) {
        Log::Warning("MetalSurvivalAFTNLL: weight buffer allocation failed; falling back to CPU.");
        return false;
      }
      w_mtl = w_buf.buf;
    }

    *static_cast<uint32_t*>([st.flag_buf contents]) = 0u;
    AFTParams params{};
    params.num_data = static_cast<uint32_t>(num_data);
    params.dist_type = static_cast<uint32_t>(dist_type);
    params.has_upper_bound = (label_upper_bound != nullptr) ? 1u : 0u;
    params.has_weights = (weights != nullptr) ? 1u : 0u;
    SplitDoubleToHiLo(scale, &params.sigma_hi, &params.sigma_lo);
    SplitDoubleToHiLo(1.0 / scale, &params.inv_s_hi, &params.inv_s_lo);
    SplitDoubleToHiLo(std::log(scale), &params.log_s_hi, &params.log_s_lo);

    const uint32_t tg = 256u;
    const uint32_t n_blocks = std::min<uint32_t>(512u, (static_cast<uint32_t>(num_data) + tg - 1u) / tg);

    id<MTLCommandBuffer> cb = [st.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (cb == nil || enc == nil) {
      Log::Warning("MetalSurvivalAFTNLL: failed to create command encoder; falling back to CPU.");
      return false;
    }
    [enc setComputePipelineState:st.pso_aft_nll];
    [enc setBuffer:sc_buf.buf offset:0 atIndex:0];
    [enc setBuffer:y_buf.buf offset:0 atIndex:1];
    [enc setBuffer:ub_mtl offset:0 atIndex:2];
    [enc setBuffer:w_mtl offset:0 atIndex:3];
    [enc setBuffer:st.partial_a offset:0 atIndex:4];
    [enc setBuffer:st.flag_buf offset:0 atIndex:5];
    [enc setBytes:&params length:sizeof(params) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] != MTLCommandBufferStatusCompleted) {
      Log::Warning("MetalSurvivalAFTNLL: Metal command buffer failed; falling back to CPU.");
      return false;
    }
    const uint32_t flags = *static_cast<uint32_t*>([st.flag_buf contents]);
    if (flags & 1u) {
      *out_has_nonfinite = true;
      *out_sum_loss = std::numeric_limits<double>::quiet_NaN();
      return true;
    }
    if (flags & 2u) {
      Log::Warning("MetalSurvivalAFTNLL: extreme AFT standardized residual; falling back to CPU.");
      return false;
    }
    const double sum_loss = SumDDPartials(st.partial_a, n_blocks);
    if (!std::isfinite(sum_loss)) {
      Log::Warning("MetalSurvivalAFTNLL: partial reduction overflowed float32; falling back to CPU.");
      return false;
    }
    *out_has_nonfinite = false;
    *out_sum_loss = sum_loss;
    return true;
  }
}

bool MetalSurvivalCoxGetGradients(uint64_t cache_id,
                                  data_size_t num_data,
                                  const double* score,
                                  const label_t* weights,
                                  const data_size_t* sort_order,
                                  const data_size_t* tie_first,
                                  const data_size_t* tie_last,
                                  const double* sorted_w,
                                  const double* sorted_event_w,
                                  score_t* gradients,
                                  score_t* hessians,
                                  bool* out_has_nonfinite) {
  if (cache_id == 0 || num_data < 16384 || score == nullptr || sort_order == nullptr ||
      tie_first == nullptr || tie_last == nullptr || sorted_w == nullptr ||
      sorted_event_w == nullptr || gradients == nullptr || hessians == nullptr ||
      out_has_nonfinite == nullptr) {
    return false;
  }
  @autoreleasepool {
    auto& st = GetState();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.EnsureInit()) return false;

    const size_t n = static_cast<size_t>(num_data);
    const uint32_t tg = 256u;
    const uint32_t n_blocks = (static_cast<uint32_t>(num_data) + tg - 1u) / tg;
    const uint32_t max_blocks = std::min<uint32_t>(512u, n_blocks);
    BoostingOpsState::CoxTableEntry cox_tbl{};
    if (!st.EnsureCoxScratch(n, n_blocks, true) ||
        !st.EnsureCoxTables(cache_id, num_data, sort_order, tie_first, tie_last,
                            sorted_w, sorted_event_w, &cox_tbl)) {
      Log::Warning("MetalSurvivalCoxGetGradients: scratch/table allocation failed; falling back to CPU.");
      return false;
    }

    MappedBuffer sc_buf, w_buf, g_buf, h_buf;
    if (!sc_buf.Bind(st, 0, score, n * sizeof(double), true) ||
        !g_buf.Bind(st, 1, gradients, n * sizeof(score_t), false) ||
        !h_buf.Bind(st, 2, hessians, n * sizeof(score_t), false)) {
      Log::Warning("MetalSurvivalCoxGetGradients: buffer allocation failed; falling back to CPU.");
      return false;
    }
    id<MTLBuffer> w_mtl = st.dummy_buf;
    if (weights != nullptr) {
      if (!w_buf.Bind(st, 3, weights, n * sizeof(label_t), true)) {
        Log::Warning("MetalSurvivalCoxGetGradients: weight buffer allocation failed; falling back to CPU.");
        return false;
      }
      w_mtl = w_buf.buf;
    }

    *static_cast<uint32_t*>([st.flag_buf contents]) = 0u;
    CoxParams params{};
    params.num_data = static_cast<uint32_t>(num_data);
    params.num_blocks = n_blocks;
    params.has_weights = (weights != nullptr) ? 1u : 0u;
    params.max_blocks = max_blocks;

    id<MTLCommandBuffer> cb = [st.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (cb == nil || enc == nil) {
      Log::Warning("MetalSurvivalCoxGetGradients: failed to create command encoder; falling back to CPU.");
      return false;
    }

    // Pass 1a: partial min/max + non-finite detection
    [enc setComputePipelineState:st.pso_cox_max_part];
    [enc setBuffer:sc_buf.buf offset:0 atIndex:0];
    [enc setBuffer:w_mtl offset:0 atIndex:1];
    [enc setBuffer:st.cox_block_keys offset:0 atIndex:2];
    [enc setBuffer:st.cox_block_min_keys offset:0 atIndex:3];
    [enc setBuffer:st.cox_block_valid offset:0 atIndex:4];
    [enc setBuffer:st.flag_buf offset:0 atIndex:5];
    [enc setBytes:&params length:sizeof(params) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(max_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];

    // Pass 1b: final min/max + spread check
    [enc setComputePipelineState:st.pso_cox_max_final];
    [enc setBuffer:st.cox_block_keys offset:0 atIndex:0];
    [enc setBuffer:st.cox_block_min_keys offset:0 atIndex:1];
    [enc setBuffer:st.cox_block_valid offset:0 atIndex:2];
    [enc setBuffer:st.flag_buf offset:0 atIndex:3];
    [enc setBuffer:st.cox_state_buf offset:0 atIndex:4];
    [enc setBytes:&params length:sizeof(params) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];

    // Pass 2: exp_s + intra-block suffix risk_sum
    [enc setComputePipelineState:st.pso_cox_exp_suffix];
    [enc setBuffer:sc_buf.buf offset:0 atIndex:0];
    [enc setBuffer:cox_tbl.buf_so offset:0 atIndex:1];
    [enc setBuffer:cox_tbl.buf_sw offset:0 atIndex:2];
    [enc setBuffer:st.cox_state_buf offset:0 atIndex:3];
    [enc setBuffer:st.cox_exp_s offset:0 atIndex:4];
    [enc setBuffer:st.cox_risk_sum offset:0 atIndex:5];
    [enc setBuffer:st.cox_block_tot offset:0 atIndex:6];
    [enc setBytes:&params length:sizeof(params) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];

    // Pass 3: exclusive suffix scan of block totals
    [enc setComputePipelineState:st.pso_cox_scan_blocks_suffix];
    [enc setBuffer:st.cox_block_tot offset:0 atIndex:0];
    [enc setBuffer:st.cox_block_suf offset:0 atIndex:1];
    [enc setBytes:&params length:sizeof(params) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];

    // Pass 4: add block suffix to risk_sum
    [enc setComputePipelineState:st.pso_cox_add_risk];
    [enc setBuffer:st.cox_risk_sum offset:0 atIndex:0];
    [enc setBuffer:st.cox_block_suf offset:0 atIndex:1];
    [enc setBytes:&params length:sizeof(params) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];

    // Pass 5: intra-block prefix scan of cum_h1 & cum_h2
    [enc setComputePipelineState:st.pso_cox_prefix_h12];
    [enc setBuffer:cox_tbl.buf_sew offset:0 atIndex:0];
    [enc setBuffer:cox_tbl.buf_tf offset:0 atIndex:1];
    [enc setBuffer:st.cox_risk_sum offset:0 atIndex:2];
    [enc setBuffer:st.cox_state_buf offset:0 atIndex:3];
    [enc setBuffer:st.cox_cum_h1 offset:0 atIndex:4];
    [enc setBuffer:st.cox_cum_h2 offset:0 atIndex:5];
    [enc setBuffer:st.cox_block_h1 offset:0 atIndex:6];
    [enc setBuffer:st.cox_block_h2 offset:0 atIndex:7];
    [enc setBuffer:st.flag_buf offset:0 atIndex:8];
    [enc setBytes:&params length:sizeof(params) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];

    // Pass 6: exclusive prefix scan of block_h1 & block_h2
    [enc setComputePipelineState:st.pso_cox_scan_blocks_h12];
    [enc setBuffer:st.cox_block_h1 offset:0 atIndex:0];
    [enc setBuffer:st.cox_block_h2 offset:0 atIndex:1];
    [enc setBuffer:st.cox_pref_h1 offset:0 atIndex:2];
    [enc setBuffer:st.cox_pref_h2 offset:0 atIndex:3];
    [enc setBytes:&params length:sizeof(params) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];

    // Pass 7: scatter gradients & hessians
    [enc setComputePipelineState:st.pso_cox_scatter];
    [enc setBuffer:cox_tbl.buf_so offset:0 atIndex:0];
    [enc setBuffer:cox_tbl.buf_tl offset:0 atIndex:1];
    [enc setBuffer:cox_tbl.buf_sw offset:0 atIndex:2];
    [enc setBuffer:cox_tbl.buf_sew offset:0 atIndex:3];
    [enc setBuffer:st.cox_exp_s offset:0 atIndex:4];
    [enc setBuffer:st.cox_cum_h1 offset:0 atIndex:5];
    [enc setBuffer:st.cox_cum_h2 offset:0 atIndex:6];
    [enc setBuffer:st.cox_pref_h1 offset:0 atIndex:7];
    [enc setBuffer:st.cox_pref_h2 offset:0 atIndex:8];
    [enc setBuffer:st.cox_state_buf offset:0 atIndex:9];
    [enc setBuffer:g_buf.buf offset:0 atIndex:10];
    [enc setBuffer:h_buf.buf offset:0 atIndex:11];
    [enc setBytes:&params length:sizeof(params) atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] != MTLCommandBufferStatusCompleted) {
      Log::Warning("MetalSurvivalCoxGetGradients: Metal command buffer failed; falling back to CPU.");
      return false;
    }

    const uint32_t flags = *static_cast<uint32_t*>([st.flag_buf contents]);
    if (flags & 1u) {
      *out_has_nonfinite = true;
      return true;
    }
    if (flags & 2u) {
      Log::Warning("MetalSurvivalCoxGetGradients: Cox score spread exceeded Metal fp32 dynamic range; falling back to CPU.");
      return false;
    }
    *out_has_nonfinite = false;
    g_buf.WriteBackIfNeeded();
    h_buf.WriteBackIfNeeded();
    return true;
  }
}

bool MetalSurvivalCoxNLL(uint64_t cache_id,
                         data_size_t num_data,
                         const double* score,
                         const label_t* weights,
                         const data_size_t* sort_order,
                         const data_size_t* tie_first,
                         const double* sorted_w,
                         const double* sorted_event_w,
                         double* out_nll,
                         bool* out_has_nonfinite) {
  if (cache_id == 0 || num_data < 16384 || score == nullptr || sort_order == nullptr ||
      tie_first == nullptr || sorted_w == nullptr || sorted_event_w == nullptr ||
      out_nll == nullptr || out_has_nonfinite == nullptr) {
    return false;
  }
  @autoreleasepool {
    auto& st = GetState();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.EnsureInit()) return false;

    const size_t n = static_cast<size_t>(num_data);
    const uint32_t tg = 256u;
    const uint32_t n_blocks = (static_cast<uint32_t>(num_data) + tg - 1u) / tg;
    const uint32_t max_blocks = std::min<uint32_t>(512u, n_blocks);
    BoostingOpsState::CoxTableEntry cox_tbl{};
    if (!st.EnsureCoxScratch(n, n_blocks, false) ||
        !st.EnsureCoxTables(cache_id, num_data, sort_order, tie_first, nullptr,
                            sorted_w, sorted_event_w, &cox_tbl)) {
      Log::Warning("MetalSurvivalCoxNLL: scratch/table allocation failed; falling back to CPU.");
      return false;
    }

    MappedBuffer sc_buf, w_buf;
    if (!sc_buf.Bind(st, 0, score, n * sizeof(double), true)) {
      Log::Warning("MetalSurvivalCoxNLL: score buffer allocation failed; falling back to CPU.");
      return false;
    }
    id<MTLBuffer> w_mtl = st.dummy_buf;
    if (weights != nullptr) {
      if (!w_buf.Bind(st, 1, weights, n * sizeof(label_t), true)) {
        Log::Warning("MetalSurvivalCoxNLL: weight buffer allocation failed; falling back to CPU.");
        return false;
      }
      w_mtl = w_buf.buf;
    }

    *static_cast<uint32_t*>([st.flag_buf contents]) = 0u;
    CoxParams params{};
    params.num_data = static_cast<uint32_t>(num_data);
    params.num_blocks = n_blocks;
    params.has_weights = (weights != nullptr) ? 1u : 0u;
    params.max_blocks = max_blocks;

    id<MTLCommandBuffer> cb = [st.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (cb == nil || enc == nil) {
      Log::Warning("MetalSurvivalCoxNLL: failed to create command encoder; falling back to CPU.");
      return false;
    }

    [enc setComputePipelineState:st.pso_cox_max_part];
    [enc setBuffer:sc_buf.buf offset:0 atIndex:0];
    [enc setBuffer:w_mtl offset:0 atIndex:1];
    [enc setBuffer:st.cox_block_keys offset:0 atIndex:2];
    [enc setBuffer:st.cox_block_min_keys offset:0 atIndex:3];
    [enc setBuffer:st.cox_block_valid offset:0 atIndex:4];
    [enc setBuffer:st.flag_buf offset:0 atIndex:5];
    [enc setBytes:&params length:sizeof(params) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(max_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];

    [enc setComputePipelineState:st.pso_cox_max_final];
    [enc setBuffer:st.cox_block_keys offset:0 atIndex:0];
    [enc setBuffer:st.cox_block_min_keys offset:0 atIndex:1];
    [enc setBuffer:st.cox_block_valid offset:0 atIndex:2];
    [enc setBuffer:st.flag_buf offset:0 atIndex:3];
    [enc setBuffer:st.cox_state_buf offset:0 atIndex:4];
    [enc setBytes:&params length:sizeof(params) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];

    [enc setComputePipelineState:st.pso_cox_exp_suffix];
    [enc setBuffer:sc_buf.buf offset:0 atIndex:0];
    [enc setBuffer:cox_tbl.buf_so offset:0 atIndex:1];
    [enc setBuffer:cox_tbl.buf_sw offset:0 atIndex:2];
    [enc setBuffer:st.cox_state_buf offset:0 atIndex:3];
    [enc setBuffer:st.cox_exp_s offset:0 atIndex:4];
    [enc setBuffer:st.cox_risk_sum offset:0 atIndex:5];
    [enc setBuffer:st.cox_block_tot offset:0 atIndex:6];
    [enc setBytes:&params length:sizeof(params) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];

    [enc setComputePipelineState:st.pso_cox_scan_blocks_suffix];
    [enc setBuffer:st.cox_block_tot offset:0 atIndex:0];
    [enc setBuffer:st.cox_block_suf offset:0 atIndex:1];
    [enc setBytes:&params length:sizeof(params) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];

    [enc setComputePipelineState:st.pso_cox_add_risk];
    [enc setBuffer:st.cox_risk_sum offset:0 atIndex:0];
    [enc setBuffer:st.cox_block_suf offset:0 atIndex:1];
    [enc setBytes:&params length:sizeof(params) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];

    [enc setComputePipelineState:st.pso_cox_nll];
    [enc setBuffer:sc_buf.buf offset:0 atIndex:0];
    [enc setBuffer:cox_tbl.buf_so offset:0 atIndex:1];
    [enc setBuffer:cox_tbl.buf_tf offset:0 atIndex:2];
    [enc setBuffer:cox_tbl.buf_sew offset:0 atIndex:3];
    [enc setBuffer:st.cox_risk_sum offset:0 atIndex:4];
    [enc setBuffer:st.cox_state_buf offset:0 atIndex:5];
    [enc setBuffer:st.partial_a offset:0 atIndex:6];
    [enc setBytes:&params length:sizeof(params) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(max_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] != MTLCommandBufferStatusCompleted) {
      Log::Warning("MetalSurvivalCoxNLL: Metal command buffer failed; falling back to CPU.");
      return false;
    }

    const uint32_t flags = *static_cast<uint32_t*>([st.flag_buf contents]);
    if (flags & 1u) {
      *out_has_nonfinite = true;
      *out_nll = std::numeric_limits<double>::quiet_NaN();
      return true;
    }
    if (flags & 2u) {
      Log::Warning("MetalSurvivalCoxNLL: Cox score spread exceeded Metal fp32 dynamic range; falling back to CPU.");
      return false;
    }
    const double nll = SumDDPartials(st.partial_a, max_blocks);
    if (!std::isfinite(nll)) {
      Log::Warning("MetalSurvivalCoxNLL: partial reduction overflowed float32; falling back to CPU.");
      return false;
    }
    *out_has_nonfinite = false;
    *out_nll = nll;
    return true;
  }
}

}  // namespace metal
}  // namespace Falcata

#endif  // USE_METAL
