/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * Apple Silicon Metal GPU backend for FLC_HurdleReconcileEx.
 * Uses pure-integer IEEE-754 binary64 (round-to-nearest-even) arithmetic in MSL
 * for 0-ULP bit-exact parity with CPU and CUDA across both float32 and float64 inputs.
 */
#ifdef USE_METAL

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unistd.h>
#include <vector>

#include "../../metal/metal_context.hpp"
#include "../hurdle_reconcile.hpp"

namespace Falcata {

namespace {

constexpr int32_t kHurdleMetalThreads = 256;
constexpr int64_t kHurdleMetalMaxGroups = 1024;

struct alignas(16) MetalHurdleParams {
  int64_t nrow;
  int64_t row_offset;
  int64_t row_stride;
  int64_t seed_stride;
  uint64_t max_mag_bits;
  uint64_t tol_bits;
  int32_t num_seeds;
  int32_t policy;
  uint32_t has_masses;
  uint32_t has_cond_means;
  uint32_t has_signed_mean;
  uint32_t use_row_offset;  // 1 if input buffers cover full array and kernels index (i + row_offset)
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(MetalHurdleParams) == 80, "MetalHurdleParams layout mismatch");

struct alignas(16) MetalHurdleTGStats {
  uint64_t invalid[4];
  uint64_t first_row;
  uint64_t excess_count;
  uint64_t excess_max_bits;
  uint64_t pad0;
};
static_assert(sizeof(MetalHurdleTGStats) == 64, "MetalHurdleTGStats layout mismatch");

static const char* const kHurdleMetalShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint kHurdleThreads = 256u;
constant ulong kF64SignMask = 0x8000000000000000UL;
constant ulong kF64AbsMask  = 0x7FFFFFFFFFFFFFFFUL;
constant ulong kF64FracMask = 0x000FFFFFFFFFFFFFUL;
constant ulong kF64PosInf   = 0x7FF0000000000000UL;
constant ulong kF64NaN      = 0x7FF8000000000000UL;
constant ulong kF64One      = 0x3FF0000000000000UL;
constant ulong kF64DblMax   = 0x7FEFFFFFFFFFFFFFUL;
constant ulong kF64NegDblMax = 0xFFEFFFFFFFFFFFFFUL;

struct MetalHurdleParams {
  long nrow;
  long row_offset;
  long row_stride;
  long seed_stride;
  ulong max_mag_bits;
  ulong tol_bits;
  int num_seeds;
  int policy;
  uint has_masses;
  uint has_cond_means;
  uint has_signed_mean;
  uint use_row_offset;
  uint pad1;
  uint pad2;
};

struct MetalHurdleTGStats {
  ulong invalid[4];
  ulong first_row;
  ulong excess_count;
  ulong excess_max_bits;
  ulong pad0;
};

inline bool f64_is_nan(ulong u) {
  return (u & kF64AbsMask) > kF64PosInf;
}

inline ulong f64_pack_rne(ulong sign, int exp, ulong sig, bool sticky) {
  if (exp >= 2047) return sign | kF64PosInf;
  if (exp <= 0) {
    int shift = 1 - exp;
    if (shift >= 57) {
      sticky = sticky || (sig != 0UL);
      sig = 0UL;
    } else {
      ulong mask = (1UL << shift) - 1UL;
      sticky = sticky || ((sig & mask) != 0UL);
      sig >>= shift;
    }
    exp = 0;
  }
  uint grs = uint(sig & 7UL) | (sticky ? 1u : 0u);
  ulong mant = sig >> 3;
  if (grs > 4u || (grs == 4u && (mant & 1UL) != 0UL)) {
    mant += 1UL;
  }
  if (exp == 0) {
    if (mant >= (1UL << 52)) return sign | (1UL << 52);
    return sign | mant;
  }
  if (mant >= (1UL << 53)) {
    mant >>= 1;
    exp += 1;
    if (exp >= 2047) return sign | kF64PosInf;
  }
  return sign | (ulong(exp) << 52) | (mant & kF64FracMask);
}

inline ulong f64_from_f32(float x) {
  uint u = as_type<uint>(x);
  ulong sign = ulong(u >> 31) << 63;
  uint exp = (u >> 23) & 0xFFu;
  uint frac = u & 0x7FFFFFu;
  if (exp == 0xFFu) {
    if (frac == 0u) return sign | kF64PosInf;
    return kF64NaN | (ulong(frac) << 29);
  }
  if (exp == 0u) {
    if (frac == 0u) return sign;
    uint lz = clz(frac) - 8u;
    ulong norm_frac = (ulong(frac) << lz) & 0x7FFFFFUL;
    ulong d_exp = ulong(1023 - 126 - int(lz));
    return sign | (d_exp << 52) | (norm_frac << 29);
  }
  ulong d_exp = ulong(int(exp) - 127 + 1023);
  return sign | (d_exp << 52) | (ulong(frac) << 29);
}

inline ulong f64_from_u64(ulong x) {
  if (x == 0UL) return 0UL;
  int msb = 63 - int(clz(x));
  ulong exp = ulong(1023 + msb);
  if (msb <= 52) {
    ulong frac = (x << (52 - msb)) & kF64FracMask;
    return (exp << 52) | frac;
  }
  int shift = msb - 52;
  ulong sig = x >> shift;
  ulong rem = x & ((1UL << shift) - 1UL);
  ulong half_bit = 1UL << (shift - 1);
  if (rem > half_bit || (rem == half_bit && (sig & 1UL) != 0UL)) {
    sig += 1UL;
    if (sig == (1UL << 53)) {
      sig >>= 1;
      exp += 1UL;
    }
  }
  return (exp << 52) | (sig & kF64FracMask);
}

inline void f64_unpack_norm53(ulong u, thread int& exp, thread ulong& mant) {
  int e = int((u >> 52) & 0x7FFUL);
  ulong f = u & kF64FracMask;
  if (e == 0) {
    int lz = int(clz(f)) - 11;
    mant = f << lz;
    exp = 1 - lz;
  } else {
    mant = (1UL << 52) | f;
    exp = e;
  }
}

inline ulong f64_add(ulong a, ulong b) {
  ulong abs_a = a & kF64AbsMask;
  ulong abs_b = b & kF64AbsMask;
  if (abs_a > kF64PosInf || abs_b > kF64PosInf) return kF64NaN;
  if (abs_a == kF64PosInf || abs_b == kF64PosInf) {
    if (abs_a == kF64PosInf && abs_b == kF64PosInf && (a ^ b) == kF64SignMask) return kF64NaN;
    return (abs_a == kF64PosInf) ? a : b;
  }
  if (abs_a == 0UL && abs_b == 0UL) return a & b;
  if (abs_a == 0UL) return b;
  if (abs_b == 0UL) return a;
  if (abs_a < abs_b) {
    ulong tmp = a;
    a = b;
    b = tmp;
  }
  ulong sa = a & kF64SignMask;
  ulong sb = b & kF64SignMask;
  int ea, eb;
  ulong ma, mb;
  f64_unpack_norm53(a, ea, ma);
  f64_unpack_norm53(b, eb, mb);
  ulong sig_a = ma << 3;
  ulong sig_b = mb << 3;
  int diff = ea - eb;
  bool sticky = false;
  if (diff >= 57) {
    sticky = (sig_b != 0UL);
    sig_b = 0UL;
  } else if (diff > 0) {
    ulong mask = (1UL << diff) - 1UL;
    sticky = (sig_b & mask) != 0UL;
    sig_b >>= diff;
  }
  if (sa == sb) {
    ulong res = sig_a + sig_b;
    if (res >= (1UL << 56)) {
      sticky = sticky || ((res & 1UL) != 0UL);
      res >>= 1;
      ea += 1;
    }
    return f64_pack_rne(sa, ea, res, sticky);
  }
  ulong res = sig_a - sig_b;
  if (sticky) res -= 1UL;
  if (res == 0UL && !sticky) return 0UL;
  int lz = int(clz(res)) - 8;
  if (lz > 0) {
    res <<= lz;
    ea -= lz;
    if (sticky) res += (1UL << lz) - 1UL;
  }
  return f64_pack_rne(sa, ea, res, sticky);
}

inline ulong f64_sub(ulong a, ulong b) {
  return f64_add(a, b ^ kF64SignMask);
}

inline ulong f64_mul(ulong a, ulong b) {
  ulong sign = (a ^ b) & kF64SignMask;
  ulong abs_a = a & kF64AbsMask;
  ulong abs_b = b & kF64AbsMask;
  if (abs_a > kF64PosInf || abs_b > kF64PosInf) return kF64NaN;
  if (abs_a == kF64PosInf || abs_b == kF64PosInf) {
    if (abs_a == 0UL || abs_b == 0UL) return kF64NaN;
    return sign | kF64PosInf;
  }
  if (abs_a == 0UL || abs_b == 0UL) return sign;
  int ea, eb;
  ulong ma, mb;
  f64_unpack_norm53(a, ea, ma);
  f64_unpack_norm53(b, eb, mb);
  ulong ma_sh = ma << 11;
  ulong hi = mulhi(ma_sh, mb);
  ulong lo = ma_sh * mb;
  int exp = ea + eb - 1023;
  ulong sig;
  bool sticky;
  if (hi >= (1UL << 52)) {
    exp += 1;
    sig = (hi << 3) | (lo >> 61);
    sticky = (lo & ((1UL << 61) - 1UL)) != 0UL;
  } else {
    sig = (hi << 4) | (lo >> 60);
    sticky = (lo & ((1UL << 60) - 1UL)) != 0UL;
  }
  return f64_pack_rne(sign, exp, sig, sticky);
}

inline ulong f64_div(ulong a, ulong b) {
  ulong sign = (a ^ b) & kF64SignMask;
  ulong abs_a = a & kF64AbsMask;
  ulong abs_b = b & kF64AbsMask;
  if (abs_a > kF64PosInf || abs_b > kF64PosInf) return kF64NaN;
  if (abs_a == kF64PosInf) {
    if (abs_b == kF64PosInf) return kF64NaN;
    return sign | kF64PosInf;
  }
  if (abs_b == kF64PosInf) return sign;
  if (abs_b == 0UL) {
    if (abs_a == 0UL) return kF64NaN;
    return sign | kF64PosInf;
  }
  if (abs_a == 0UL) return sign;
  int ea, eb;
  ulong ma, mb;
  f64_unpack_norm53(a, ea, ma);
  f64_unpack_norm53(b, eb, mb);
  int exp = ea - eb + 1023;
  if (ma < mb) {
    ma <<= 1;
    exp -= 1;
  }
  ulong rem = ma;
  ulong q = 0UL;
  for (int i = 0; i < 55; ++i) {
    q <<= 1;
    if (rem >= mb) {
      rem -= mb;
      q |= 1UL;
    }
    rem <<= 1;
  }
  ulong sig = (q << 1) | (rem != 0UL ? 1UL : 0UL);
  return f64_pack_rne(sign, exp, sig, false);
}

inline long f64_ordered(ulong u) {
  return (u >> 63) != 0UL ? -long(u & kF64AbsMask) : long(u);
}

inline bool f64_lt(ulong a, ulong b) {
  if (f64_is_nan(a) || f64_is_nan(b)) return false;
  if (((a | b) & kF64AbsMask) == 0UL) return false;
  return f64_ordered(a) < f64_ordered(b);
}

inline bool f64_le(ulong a, ulong b) {
  if (f64_is_nan(a) || f64_is_nan(b)) return false;
  if (((a | b) & kF64AbsMask) == 0UL) return true;
  return f64_ordered(a) <= f64_ordered(b);
}

inline bool f64_gt(ulong a, ulong b) { return f64_lt(b, a); }
inline bool f64_ge(ulong a, ulong b) { return f64_le(b, a); }
inline ulong f64_max(ulong a, ulong b) { return f64_gt(a, b) ? a : b; }
inline ulong f64_min(ulong a, ulong b) { return f64_lt(a, b) ? a : b; }

inline int classify_prob(ulong p) {
  if (!(f64_ge(p, kF64NegDblMax) && f64_le(p, kF64DblMax))) return 1;
  return (f64_lt(p, 0UL) || f64_gt(p, kF64One)) ? 2 : 0;
}

inline int classify_mag(ulong a, ulong max_mag) {
  if (!(f64_ge(a, kF64NegDblMax) && f64_le(a, max_mag))) return 1;
  return f64_lt(a, 0UL) ? 2 : 0;
}

template <typename T>
inline ulong load_as_f64(device const T* ptr, long idx);

template <>
inline ulong load_as_f64<float>(device const float* ptr, long idx) {
  return f64_from_f32(ptr[idx]);
}

template <>
inline ulong load_as_f64<ulong>(device const ulong* ptr, long idx) {
  return ptr[idx];
}

template <typename T>
inline void hurdle_validate_impl(
    device const T* p_pos,
    device const T* p_neg,
    device const T* mag_pos,
    device const T* mag_neg,
    device MetalHurdleTGStats* tg_stats,
    constant MetalHurdleParams& p,
    uint tg_id,
    uint num_tgs,
    uint tid,
    threadgroup ulong* sh_inv0,
    threadgroup ulong* sh_inv1,
    threadgroup ulong* sh_inv2,
    threadgroup ulong* sh_inv3,
    threadgroup ulong* sh_first) {
  ulong c0 = 0UL, c1 = 0UL, c2 = 0UL, c3 = 0UL;
  ulong first_row = 0x7FFFFFFFFFFFFFFFUL;
  long step = long(num_tgs) * long(kHurdleThreads);
  for (long i = long(tg_id) * long(kHurdleThreads) + long(tid); i < p.nrow; i += step) {
    long src_row = (p.use_row_offset != 0u) ? (i + p.row_offset) : i;
    long base = src_row * p.row_stride;
    for (int s = 0; s < p.num_seeds; ++s) {
      long at = base + long(s) * p.seed_stride;
      ulong pp[2] = {load_as_f64<T>(p_pos, at), load_as_f64<T>(p_neg, at)};
      ulong mm[2] = {load_as_f64<T>(mag_pos, at), load_as_f64<T>(mag_neg, at)};
      for (int side = 0; side < 2; ++side) {
        int cp = classify_prob(pp[side]);
        int cm = classify_mag(mm[side], p.max_mag_bits);
        if (cp == 1) ++c0;
        else if (cp == 2) ++c1;
        if (cm == 1) ++c2;
        else if (cm == 2) ++c3;
        if ((cp != 0 || cm != 0) && ulong(i + p.row_offset) < first_row) {
          first_row = ulong(i + p.row_offset);
        }
      }
    }
  }
  sh_inv0[tid] = c0;
  sh_inv1[tid] = c1;
  sh_inv2[tid] = c2;
  sh_inv3[tid] = c3;
  sh_first[tid] = first_row;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint off = kHurdleThreads >> 1; off > 0u; off >>= 1) {
    if (tid < off) {
      sh_inv0[tid] += sh_inv0[tid + off];
      sh_inv1[tid] += sh_inv1[tid + off];
      sh_inv2[tid] += sh_inv2[tid + off];
      sh_inv3[tid] += sh_inv3[tid + off];
      if (sh_first[tid + off] < sh_first[tid]) sh_first[tid] = sh_first[tid + off];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    tg_stats[tg_id].invalid[0] = sh_inv0[0];
    tg_stats[tg_id].invalid[1] = sh_inv1[0];
    tg_stats[tg_id].invalid[2] = sh_inv2[0];
    tg_stats[tg_id].invalid[3] = sh_inv3[0];
    tg_stats[tg_id].first_row = sh_first[0];
    tg_stats[tg_id].excess_count = 0UL;
    tg_stats[tg_id].excess_max_bits = 0UL;
  }
}

template <typename T>
inline void hurdle_reconcile_impl(
    device const T* p_pos,
    device const T* p_neg,
    device const T* mag_pos,
    device const T* mag_neg,
    device ulong* out_masses,
    device ulong* out_cond_means,
    device ulong* out_signed_mean,
    device MetalHurdleTGStats* tg_stats,
    constant MetalHurdleParams& p,
    uint tg_id,
    uint num_tgs,
    uint tid,
    threadgroup ulong* sh_cnt,
    threadgroup ulong* sh_max) {
  ulong seeds = f64_from_u64(ulong(p.num_seeds));
  ulong count = 0UL;
  ulong max_excess = 0UL;
  long step = long(num_tgs) * long(kHurdleThreads);
  for (long i = long(tg_id) * long(kHurdleThreads) + long(tid); i < p.nrow; i += step) {
    ulong sum_p_pos = 0UL, sum_p_neg = 0UL, sum_m_pos = 0UL, sum_m_neg = 0UL;
    ulong min_pos = kF64DblMax, max_pos = 0UL, min_neg = kF64DblMax, max_neg = 0UL;
    long src_row = (p.use_row_offset != 0u) ? (i + p.row_offset) : i;
    long base = src_row * p.row_stride;
    for (int s = 0; s < p.num_seeds; ++s) {
      long at = base + long(s) * p.seed_stride;
      ulong pos = load_as_f64<T>(p_pos, at);
      ulong neg = load_as_f64<T>(p_neg, at);
      ulong a = load_as_f64<T>(mag_pos, at);
      ulong b = load_as_f64<T>(mag_neg, at);
      sum_p_pos = f64_add(sum_p_pos, pos);
      sum_p_neg = f64_add(sum_p_neg, neg);
      sum_m_pos = f64_add(sum_m_pos, f64_mul(pos, a));
      sum_m_neg = f64_add(sum_m_neg, f64_mul(neg, b));
      if (f64_gt(pos, 0UL)) {
        min_pos = f64_min(min_pos, a);
        max_pos = f64_max(max_pos, a);
      }
      if (f64_gt(neg, 0UL)) {
        min_neg = f64_min(min_neg, b);
        max_neg = f64_max(max_neg, b);
      }
    }
    ulong r_p_pos = f64_div(sum_p_pos, seeds);
    ulong r_p_neg = f64_div(sum_p_neg, seeds);
    ulong r_mean_pos = f64_gt(sum_p_pos, 0UL)
                           ? f64_min(f64_max(f64_div(sum_m_pos, sum_p_pos), min_pos), max_pos)
                           : 0UL;
    ulong r_mean_neg = f64_gt(sum_p_neg, 0UL)
                           ? f64_min(f64_max(f64_div(sum_m_neg, sum_p_neg), min_neg), max_neg)
                           : 0UL;
    ulong r_signed_mean = f64_sub(f64_div(sum_m_pos, seeds), f64_div(sum_m_neg, seeds));

    ulong rest = f64_sub(f64_sub(kF64One, f64_max(r_p_pos, r_p_neg)), f64_min(r_p_pos, r_p_neg));
    ulong excess = rest ^ kF64SignMask;
    ulong r_excess = 0UL;
    ulong r_p_zero = 0UL;
    if (!f64_gt(excess, p.tol_bits)) {
      r_excess = 0UL;
      r_p_zero = f64_max(rest, 0UL);
    } else {
      r_excess = excess;
      if (p.policy == 0) {
        r_p_zero = rest;
      } else {
        r_p_zero = 0UL;
        if (p.policy == 2) {
          ulong total = f64_add(r_p_pos, r_p_neg);
          r_p_pos = f64_div(r_p_pos, total);
          r_p_neg = f64_div(r_p_neg, total);
          r_signed_mean = f64_sub(f64_mul(r_p_pos, r_mean_pos), f64_mul(r_p_neg, r_mean_neg));
        } else {
          ulong hi = f64_max(r_mean_pos, r_mean_neg);
          ulong a = f64_gt(hi, 0UL) ? f64_div(r_mean_pos, hi) : kF64One;
          ulong b = f64_gt(hi, 0UL) ? f64_div(r_mean_neg, hi) : kF64One;
          ulong ab = f64_add(a, b);
          ulong pos = f64_div(f64_add(f64_mul(r_p_pos, a), f64_mul(f64_sub(kF64One, r_p_neg), b)), ab);
          ulong neg = f64_div(f64_add(f64_mul(r_p_neg, b), f64_mul(f64_sub(kF64One, r_p_pos), a)), ab);
          r_p_pos = pos;
          r_p_neg = neg;
        }
      }
    }

    if (p.has_masses != 0u) {
      out_masses[3L * i] = r_p_neg;
      out_masses[3L * i + 1L] = r_p_zero;
      out_masses[3L * i + 2L] = r_p_pos;
    }
    if (p.has_cond_means != 0u) {
      out_cond_means[2L * i] = r_mean_neg;
      out_cond_means[2L * i + 1L] = r_mean_pos;
    }
    if (p.has_signed_mean != 0u) {
      out_signed_mean[i] = r_signed_mean;
    }
    if (f64_gt(r_excess, 0UL)) {
      ++count;
      max_excess = f64_max(max_excess, r_excess);
    }
  }

  sh_cnt[tid] = count;
  sh_max[tid] = max_excess;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint off = kHurdleThreads >> 1; off > 0u; off >>= 1) {
    if (tid < off) {
      sh_cnt[tid] += sh_cnt[tid + off];
      sh_max[tid] = f64_max(sh_max[tid], sh_max[tid + off]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    tg_stats[tg_id].excess_count = sh_cnt[0];
    tg_stats[tg_id].excess_max_bits = sh_max[0];
  }
}

kernel void hurdle_validate_f32(
    device const float* p_pos [[buffer(0)]],
    device const float* p_neg [[buffer(1)]],
    device const float* mag_pos [[buffer(2)]],
    device const float* mag_neg [[buffer(3)]],
    device MetalHurdleTGStats* tg_stats [[buffer(4)]],
    constant MetalHurdleParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  threadgroup ulong sh_inv0[256], sh_inv1[256], sh_inv2[256], sh_inv3[256], sh_first[256];
  hurdle_validate_impl<float>(p_pos, p_neg, mag_pos, mag_neg, tg_stats, p, tg_id, num_tgs, tid,
                              sh_inv0, sh_inv1, sh_inv2, sh_inv3, sh_first);
}

kernel void hurdle_validate_f64(
    device const ulong* p_pos [[buffer(0)]],
    device const ulong* p_neg [[buffer(1)]],
    device const ulong* mag_pos [[buffer(2)]],
    device const ulong* mag_neg [[buffer(3)]],
    device MetalHurdleTGStats* tg_stats [[buffer(4)]],
    constant MetalHurdleParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  threadgroup ulong sh_inv0[256], sh_inv1[256], sh_inv2[256], sh_inv3[256], sh_first[256];
  hurdle_validate_impl<ulong>(p_pos, p_neg, mag_pos, mag_neg, tg_stats, p, tg_id, num_tgs, tid,
                              sh_inv0, sh_inv1, sh_inv2, sh_inv3, sh_first);
}

kernel void hurdle_reconcile_f32(
    device const float* p_pos [[buffer(0)]],
    device const float* p_neg [[buffer(1)]],
    device const float* mag_pos [[buffer(2)]],
    device const float* mag_neg [[buffer(3)]],
    device ulong* out_masses [[buffer(4)]],
    device ulong* out_cond_means [[buffer(5)]],
    device ulong* out_signed_mean [[buffer(6)]],
    device MetalHurdleTGStats* tg_stats [[buffer(7)]],
    constant MetalHurdleParams& p [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  threadgroup ulong sh_cnt[256], sh_max[256];
  hurdle_reconcile_impl<float>(p_pos, p_neg, mag_pos, mag_neg, out_masses, out_cond_means, out_signed_mean,
                               tg_stats, p, tg_id, num_tgs, tid, sh_cnt, sh_max);
}

kernel void hurdle_reconcile_f64(
    device const ulong* p_pos [[buffer(0)]],
    device const ulong* p_neg [[buffer(1)]],
    device const ulong* mag_pos [[buffer(2)]],
    device const ulong* mag_neg [[buffer(3)]],
    device ulong* out_masses [[buffer(4)]],
    device ulong* out_cond_means [[buffer(5)]],
    device ulong* out_signed_mean [[buffer(6)]],
    device MetalHurdleTGStats* tg_stats [[buffer(7)]],
    constant MetalHurdleParams& p [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  threadgroup ulong sh_cnt[256], sh_max[256];
  hurdle_reconcile_impl<ulong>(p_pos, p_neg, mag_pos, mag_neg, out_masses, out_cond_means, out_signed_mean,
                               tg_stats, p, tg_id, num_tgs, tid, sh_cnt, sh_max);
}
)MSL";

template <typename T>
void PackChunkHead(const T* src, int64_t r0, int64_t cnt, int32_t num_seeds,
                   int64_t row_stride, int64_t seed_stride, int eff_threads, T* dst) {
  if (row_stride == static_cast<int64_t>(num_seeds) && seed_stride == 1) {
    std::memcpy(dst, src + r0 * row_stride,
                static_cast<size_t>(cnt) * static_cast<size_t>(num_seeds) * sizeof(T));
    return;
  }
  (void)eff_threads;
  #pragma omp parallel for schedule(static) num_threads(eff_threads) if (cnt >= 4096)
  for (int64_t i = 0; i < cnt; ++i) {
    const int64_t base = (r0 + i) * row_stride;
    T* out_row = dst + i * static_cast<int64_t>(num_seeds);
    for (int32_t s = 0; s < num_seeds; ++s) {
      out_row[s] = src[base + static_cast<int64_t>(s) * seed_stride];
    }
  }
}

id<MTLBuffer> TryWrapPageAlignedNoCopyHurdle(id<MTLDevice> dev,
                                             const void* ptr,
                                             size_t bytes,
                                             size_t max_buf_len) {
  if (ptr == nullptr || bytes == 0 || bytes > max_buf_len) {
    return nil;
  }
  const size_t ps = static_cast<size_t>(getpagesize());
  if ((reinterpret_cast<uintptr_t>(ptr) & (ps - 1)) != 0) {
    return nil;
  }
  const size_t aligned_bytes = (bytes + ps - 1) & ~(ps - 1);
  if (aligned_bytes > max_buf_len) {
    return nil;
  }
  return [dev newBufferWithBytesNoCopy:const_cast<void*>(ptr)
                                length:aligned_bytes
                               options:MTLResourceStorageModeShared
                           deallocator:nil];
}

inline uint64_t DoubleToBits(double d) {
  uint64_t u = 0;
  std::memcpy(&u, &d, sizeof(u));
  return u;
}

inline double BitsToDouble(uint64_t u) {
  double d = 0.0;
  std::memcpy(&d, &u, sizeof(d));
  return d;
}

}  // namespace

HurdleExcessStats HurdleReconcileMetal(const HurdleInputs& in, int policy, const HurdleOutputs& out) {
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("FLC_HurdleReconcileEx: Metal execution requested, but no Apple Silicon Metal GPU device is available.");
  }
  const bool is_f32 = (in.data_type == C_API_DTYPE_FLOAT32);
  const size_t elem_bytes = is_f32 ? sizeof(float) : sizeof(double);
  const size_t in_bytes_per_row = static_cast<size_t>(in.num_seeds) * elem_bytes;
  const size_t full_head_bytes = static_cast<size_t>(in.nrow) * in_bytes_per_row;
  const bool is_contiguous = (in.row_stride == static_cast<int64_t>(in.num_seeds) && in.seed_stride == 1);
  const int eff_threads = std::max(1, OMP_NUM_THREADS());

  // Output staging chunk size (~64 MiB max per output pass).
  const size_t out_bytes_per_row = 6ULL * sizeof(double);
  const size_t max_chunk_bytes = std::min<size_t>(64ULL * 1024ULL * 1024ULL, ctx.MaxBufferLength());

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    id<MTLComputePipelineState> pso_val = (__bridge id<MTLComputePipelineState>)ctx.GetOrCreatePipeline(
        "hurdle_reconcile_metal", kHurdleMetalShaderSource, is_f32 ? "hurdle_validate_f32" : "hurdle_validate_f64");
    id<MTLComputePipelineState> pso_rec = (__bridge id<MTLComputePipelineState>)ctx.GetOrCreatePipeline(
        "hurdle_reconcile_metal", kHurdleMetalShaderSource, is_f32 ? "hurdle_reconcile_f32" : "hurdle_reconcile_f64");

    // Prefer zero-copy UMA wrapping when all 4 contiguous input heads are page-aligned;
    // otherwise stage the entire input once if it fits within 256 MiB (avoiding double-staging across passes),
    // and fall back to bounded 64 MiB chunked staging only for huge non-wrapped inputs.
    id<MTLBuffer> buf_p_pos = nil;
    id<MTLBuffer> buf_p_neg = nil;
    id<MTLBuffer> buf_m_pos = nil;
    id<MTLBuffer> buf_m_neg = nil;
    bool full_input_resident = false;
    bool zero_copy_inputs = false;

    if (is_contiguous && full_head_bytes <= ctx.MaxBufferLength()) {
      id<MTLBuffer> w0 = TryWrapPageAlignedNoCopyHurdle(dev, in.p_pos, full_head_bytes, ctx.MaxBufferLength());
      id<MTLBuffer> w1 = TryWrapPageAlignedNoCopyHurdle(dev, in.p_neg, full_head_bytes, ctx.MaxBufferLength());
      id<MTLBuffer> w2 = TryWrapPageAlignedNoCopyHurdle(dev, in.mag_pos, full_head_bytes, ctx.MaxBufferLength());
      id<MTLBuffer> w3 = TryWrapPageAlignedNoCopyHurdle(dev, in.mag_neg, full_head_bytes, ctx.MaxBufferLength());
      if (w0 != nil && w1 != nil && w2 != nil && w3 != nil) {
        buf_p_pos = w0;
        buf_p_neg = w1;
        buf_m_pos = w2;
        buf_m_neg = w3;
        full_input_resident = true;
        zero_copy_inputs = true;
      }
    }

    int64_t chunk_rows = 0;
    constexpr size_t kMaxSingleStageInputBytes = 256ULL * 1024ULL * 1024ULL;
    if (full_input_resident) {
      chunk_rows = std::max<int64_t>(
          1, std::min<int64_t>(in.nrow, static_cast<int64_t>(max_chunk_bytes / std::max<size_t>(1, out_bytes_per_row))));
    } else if (4ULL * full_head_bytes <= kMaxSingleStageInputBytes && full_head_bytes <= ctx.MaxBufferLength()) {
      const size_t head_alloc = std::max<size_t>(16, full_head_bytes);
      buf_p_pos = [dev newBufferWithLength:head_alloc options:MTLResourceStorageModeShared];
      buf_p_neg = [dev newBufferWithLength:head_alloc options:MTLResourceStorageModeShared];
      buf_m_pos = [dev newBufferWithLength:head_alloc options:MTLResourceStorageModeShared];
      buf_m_neg = [dev newBufferWithLength:head_alloc options:MTLResourceStorageModeShared];
      full_input_resident = true;
      chunk_rows = std::max<int64_t>(
          1, std::min<int64_t>(in.nrow, static_cast<int64_t>(max_chunk_bytes / std::max<size_t>(1, out_bytes_per_row))));
    } else {
      const size_t total_bytes_per_row = 4ULL * in_bytes_per_row + out_bytes_per_row;
      chunk_rows = std::max<int64_t>(
          1, std::min<int64_t>(in.nrow, static_cast<int64_t>(max_chunk_bytes / std::max<size_t>(1, total_bytes_per_row))));
      const size_t head_buf_bytes =
          std::max<size_t>(16, static_cast<size_t>(chunk_rows) * static_cast<size_t>(in.num_seeds) * elem_bytes);
      buf_p_pos = [dev newBufferWithLength:head_buf_bytes options:MTLResourceStorageModeShared];
      buf_p_neg = [dev newBufferWithLength:head_buf_bytes options:MTLResourceStorageModeShared];
      buf_m_pos = [dev newBufferWithLength:head_buf_bytes options:MTLResourceStorageModeShared];
      buf_m_neg = [dev newBufferWithLength:head_buf_bytes options:MTLResourceStorageModeShared];
    }

    id<MTLBuffer> buf_stats = [dev newBufferWithLength:static_cast<size_t>(kHurdleMetalMaxGroups) * sizeof(MetalHurdleTGStats)
                                               options:MTLResourceStorageModeShared];
    if (buf_p_pos == nil || buf_p_neg == nil || buf_m_pos == nil || buf_m_neg == nil || buf_stats == nil) {
      Log::Fatal("FLC_HurdleReconcileEx: failed to allocate Metal working buffers.");
    }

    const uint64_t max_mag_bits = DoubleToBits(HurdleMaxMagnitude(in.num_seeds));
    const uint64_t tol_bits = DoubleToBits((static_cast<double>(in.num_seeds) + 2.0) * DBL_EPSILON);

    auto pack_chunk = [&](int64_t r0, int64_t cnt) {
      if (is_f32) {
        PackChunkHead(static_cast<const float*>(in.p_pos), r0, cnt, in.num_seeds, in.row_stride, in.seed_stride,
                      eff_threads, reinterpret_cast<float*>([buf_p_pos contents]));
        PackChunkHead(static_cast<const float*>(in.p_neg), r0, cnt, in.num_seeds, in.row_stride, in.seed_stride,
                      eff_threads, reinterpret_cast<float*>([buf_p_neg contents]));
        PackChunkHead(static_cast<const float*>(in.mag_pos), r0, cnt, in.num_seeds, in.row_stride, in.seed_stride,
                      eff_threads, reinterpret_cast<float*>([buf_m_pos contents]));
        PackChunkHead(static_cast<const float*>(in.mag_neg), r0, cnt, in.num_seeds, in.row_stride, in.seed_stride,
                      eff_threads, reinterpret_cast<float*>([buf_m_neg contents]));
      } else {
        PackChunkHead(static_cast<const double*>(in.p_pos), r0, cnt, in.num_seeds, in.row_stride, in.seed_stride,
                      eff_threads, reinterpret_cast<double*>([buf_p_pos contents]));
        PackChunkHead(static_cast<const double*>(in.p_neg), r0, cnt, in.num_seeds, in.row_stride, in.seed_stride,
                      eff_threads, reinterpret_cast<double*>([buf_p_neg contents]));
        PackChunkHead(static_cast<const double*>(in.mag_pos), r0, cnt, in.num_seeds, in.row_stride, in.seed_stride,
                      eff_threads, reinterpret_cast<double*>([buf_m_pos contents]));
        PackChunkHead(static_cast<const double*>(in.mag_neg), r0, cnt, in.num_seeds, in.row_stride, in.seed_stride,
                      eff_threads, reinterpret_cast<double*>([buf_m_neg contents]));
      }
    };

    if (full_input_resident && !zero_copy_inputs) {
      pack_chunk(0, in.nrow);
    }

    // Pass 1: Validate ALL rows before touching any output buffer.
    HurdleInvalidCounts bad;
    const bool single_chunk = (!full_input_resident && chunk_rows == in.nrow);
    const int64_t val_step = full_input_resident ? in.nrow : chunk_rows;
    for (int64_t r0 = 0; r0 < in.nrow; r0 += val_step) {
      const int64_t cnt = std::min<int64_t>(val_step, in.nrow - r0);
      if (!full_input_resident) {
        pack_chunk(r0, cnt);
      }
      const int64_t num_tgs = std::min<int64_t>((cnt + kHurdleMetalThreads - 1) / kHurdleMetalThreads,
                                                kHurdleMetalMaxGroups);
      MetalHurdleParams params{};
      params.nrow = cnt;
      params.row_offset = r0;
      params.row_stride = static_cast<int64_t>(in.num_seeds);
      params.seed_stride = 1;
      params.max_mag_bits = max_mag_bits;
      params.tol_bits = tol_bits;
      params.num_seeds = in.num_seeds;
      params.policy = policy;
      params.use_row_offset = full_input_resident ? 1u : 0u;

      @autoreleasepool {
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso_val];
        [enc setBuffer:buf_p_pos offset:0 atIndex:0];
        [enc setBuffer:buf_p_neg offset:0 atIndex:1];
        [enc setBuffer:buf_m_pos offset:0 atIndex:2];
        [enc setBuffer:buf_m_neg offset:0 atIndex:3];
        [enc setBuffer:buf_stats offset:0 atIndex:4];
        [enc setBytes:&params length:sizeof(params) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(num_tgs), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(kHurdleMetalThreads), 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
          Log::Fatal("FLC_HurdleReconcileEx: Metal validation command buffer failed.");
        }
      }
      const auto* st = reinterpret_cast<const MetalHurdleTGStats*>([buf_stats contents]);
      for (int64_t g = 0; g < num_tgs; ++g) {
        bad.prob_non_finite += static_cast<int64_t>(st[g].invalid[0]);
        bad.prob_out_of_range += static_cast<int64_t>(st[g].invalid[1]);
        bad.mag_non_finite += static_cast<int64_t>(st[g].invalid[2]);
        bad.mag_negative += static_cast<int64_t>(st[g].invalid[3]);
        bad.first_row = std::min<int64_t>(bad.first_row, static_cast<int64_t>(st[g].first_row));
      }
    }
    HurdleRejectInvalid(bad);

    // Pass 2: Reconcile all chunks on Metal GPU.
    id<MTLBuffer> buf_masses = [dev newBufferWithLength:(out.masses != nullptr
                                                             ? std::max<size_t>(16, static_cast<size_t>(chunk_rows) * 3ULL * sizeof(double))
                                                             : 16)
                                                options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_cmeans = [dev newBufferWithLength:(out.cond_means != nullptr
                                                             ? std::max<size_t>(16, static_cast<size_t>(chunk_rows) * 2ULL * sizeof(double))
                                                             : 16)
                                                options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_smean = [dev newBufferWithLength:(out.signed_mean != nullptr
                                                            ? std::max<size_t>(16, static_cast<size_t>(chunk_rows) * sizeof(double))
                                                            : 16)
                                               options:MTLResourceStorageModeShared];
    if (buf_masses == nil || buf_cmeans == nil || buf_smean == nil) {
      Log::Fatal("FLC_HurdleReconcileEx: failed to allocate Metal output buffers.");
    }

    HurdleExcessStats total;
    for (int64_t r0 = 0; r0 < in.nrow; r0 += chunk_rows) {
      const int64_t cnt = std::min<int64_t>(chunk_rows, in.nrow - r0);
      if (!full_input_resident && !single_chunk) {
        pack_chunk(r0, cnt);
      }
      const int64_t num_tgs = std::min<int64_t>((cnt + kHurdleMetalThreads - 1) / kHurdleMetalThreads,
                                                kHurdleMetalMaxGroups);
      MetalHurdleParams params{};
      params.nrow = cnt;
      params.row_offset = r0;
      params.row_stride = static_cast<int64_t>(in.num_seeds);
      params.seed_stride = 1;
      params.max_mag_bits = max_mag_bits;
      params.tol_bits = tol_bits;
      params.num_seeds = in.num_seeds;
      params.policy = policy;
      params.has_masses = (out.masses != nullptr) ? 1u : 0u;
      params.has_cond_means = (out.cond_means != nullptr) ? 1u : 0u;
      params.has_signed_mean = (out.signed_mean != nullptr) ? 1u : 0u;
      params.use_row_offset = full_input_resident ? 1u : 0u;

      @autoreleasepool {
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso_rec];
        [enc setBuffer:buf_p_pos offset:0 atIndex:0];
        [enc setBuffer:buf_p_neg offset:0 atIndex:1];
        [enc setBuffer:buf_m_pos offset:0 atIndex:2];
        [enc setBuffer:buf_m_neg offset:0 atIndex:3];
        [enc setBuffer:buf_masses offset:0 atIndex:4];
        [enc setBuffer:buf_cmeans offset:0 atIndex:5];
        [enc setBuffer:buf_smean offset:0 atIndex:6];
        [enc setBuffer:buf_stats offset:0 atIndex:7];
        [enc setBytes:&params length:sizeof(params) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(num_tgs), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(kHurdleMetalThreads), 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
          Log::Fatal("FLC_HurdleReconcileEx: Metal reconcile command buffer failed.");
        }
      }

      if (out.masses != nullptr) {
        std::memcpy(out.masses + r0 * 3, [buf_masses contents], static_cast<size_t>(cnt) * 3ULL * sizeof(double));
      }
      if (out.cond_means != nullptr) {
        std::memcpy(out.cond_means + r0 * 2, [buf_cmeans contents], static_cast<size_t>(cnt) * 2ULL * sizeof(double));
      }
      if (out.signed_mean != nullptr) {
        std::memcpy(out.signed_mean + r0, [buf_smean contents], static_cast<size_t>(cnt) * sizeof(double));
      }
      const auto* st = reinterpret_cast<const MetalHurdleTGStats*>([buf_stats contents]);
      for (int64_t g = 0; g < num_tgs; ++g) {
        total.count += static_cast<int64_t>(st[g].excess_count);
        total.max = std::max(total.max, BitsToDouble(st[g].excess_max_bits));
      }
    }
    return total;
  }
}

}  // namespace Falcata

#endif  // USE_METAL
