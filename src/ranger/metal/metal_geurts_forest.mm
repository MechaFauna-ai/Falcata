/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 *
 * Apple Silicon Metal backend for split_rule=geurts (FalcataExtraTrees* and
 * falcata.ranger(..., splitrule="geurts")).
 *
 * Produces bit-for-bit identical trees, predictions, feature importances, and
 * OOB scores to FitGeurtsForestCPU by combining exact 64-bit integer sums with
 * IEEE-754 round-to-nearest-even binary64 arithmetic for the per-candidate
 * threshold draw and split gain formulas (executed once per candidate feature,
 * not per row).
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
#include "../geurts_math.hpp"
#include "../ranger_internal.hpp"

namespace Falcata {
namespace ranger_detail {
namespace {

constexpr const char* kGeurtsMetalLibKey = "falcata_geurts_forest_metal_v2";

constexpr int32_t kSmallTeam = 32;
constexpr int32_t kLargeTeam = 256;
constexpr int32_t kSmallNodeRows = 512;
constexpr int32_t kLargeNodeRows = 8192;
// 3 arrays * 2 atomic_uints/class * 4 bytes = 24 bytes/class -> 512 classes = 12 KiB TG memory
// (stays well below 32 KiB even with MTL_SHADER_VALIDATION=1 overhead).
constexpr int32_t kMaxMetalGeurtsClasses = 512;
// Bound row-evaluations per command buffer to avoid macOS GPU watchdog timeouts.
constexpr int64_t kMaxRowWorkPerCB = 512000000LL;

inline uint64_t DoubleToBits(double v) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

inline double BitsToDouble(uint64_t bits) {
  double v = 0.0;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

struct GeurtsNodeMetal {
  uint64_t key;
  int64_t min_weight;
  int32_t slot;
  int32_t start;
  int32_t end;
  int32_t pad;
};
static_assert(sizeof(GeurtsNodeMetal) == 32, "GeurtsNodeMetal layout mismatch");

struct GeurtsTotalsMetal {
  int64_t w;
  int64_t t;
  int64_t rest;
  int32_t draws;
  int32_t impure;
  float y0;
  int32_t pad;
};
static_assert(sizeof(GeurtsTotalsMetal) == 40, "GeurtsTotalsMetal layout mismatch");

struct GeurtsSplitMetal {
  uint64_t gain_bits;
  uint64_t threshold_bits;
  int32_t feature;
  int32_t bin;
  int32_t missing_left;
  int32_t varies;
};
static_assert(sizeof(GeurtsSplitMetal) == 32, "GeurtsSplitMetal layout mismatch");

struct GeurtsNodeOutMetal {
  uint64_t value_bits;
  uint64_t gain_bits;
  uint64_t threshold_bits;
  int64_t weight;
  int32_t feature;
  int32_t mid;
  int32_t draws;
  uint8_t bin;
  uint8_t missing_left;
  uint8_t pure;
  uint8_t pad;
};
static_assert(sizeof(GeurtsNodeOutMetal) == 48, "GeurtsNodeOutMetal layout mismatch");

struct GeurtsParamsMetal {
  uint64_t rest_scale_bits;
  uint64_t tol_rel_bits;
  uint64_t tol_abs_bits;
  int64_t unit;
  int32_t n_rows;
  int32_t n_features;
  int32_t n_classes;
  int32_t mtry;
  int32_t min_split;
  int32_t min_bucket;
  int32_t feistel_bits;
  int32_t has_q_rest;
  int32_t has_q_weight;
  int32_t has_inbag;
  int32_t can_go_deeper;
  int32_t has_scored;
  int32_t n_order;
  int32_t order_base;
  int32_t cand_start;
  int32_t cand_count;
};
static_assert(sizeof(GeurtsParamsMetal) == 96, "GeurtsParamsMetal layout mismatch");

static const char* kGeurtsMetalMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant int kRangerMissingBin = 255;
constant ulong kF64SignMask = 0x8000000000000000UL;
constant ulong kF64AbsMask  = 0x7FFFFFFFFFFFFFFFUL;
constant ulong kF64FracMask = 0x000FFFFFFFFFFFFFUL;
constant ulong kF64PosInf   = 0x7FF0000000000000UL;
constant ulong kF64NaN      = 0x7FF8000000000000UL;
constant ulong kF64Half     = 0x3FE0000000000000UL;
constant ulong kF64NegOne   = 0xBFF0000000000000UL;

struct GeurtsNodeMetal {
  ulong key;
  long min_weight;
  int slot;
  int start;
  int end;
  int pad;
};

struct GeurtsTotalsMetal {
  long w;
  long t;
  long rest;
  int draws;
  int impure;
  float y0;
  int pad;
};

struct GeurtsSplitMetal {
  ulong gain_bits;
  ulong threshold_bits;
  int feature;
  int bin;
  int missing_left;
  int varies;
};

struct GeurtsNodeOutMetal {
  ulong value_bits;
  ulong gain_bits;
  ulong threshold_bits;
  long weight;
  int feature;
  int mid;
  int draws;
  uchar bin;
  uchar missing_left;
  uchar pure;
  uchar pad;
};

struct GeurtsParamsMetal {
  ulong rest_scale_bits;
  ulong tol_rel_bits;
  ulong tol_abs_bits;
  long unit;
  int n_rows;
  int n_features;
  int n_classes;
  int mtry;
  int min_split;
  int min_bucket;
  int feistel_bits;
  int has_q_rest;
  int has_q_weight;
  int has_inbag;
  int can_go_deeper;
  int has_scored;
  int n_order;
  int order_base;
  int cand_start;
  int cand_count;
};

// ============================================================================
// Exact IEEE-754 binary64 (round-to-nearest-even) in pure integer MSL.
// Used ONLY once per candidate feature (never inside per-row loops).
// ============================================================================

inline bool f64_is_nan(ulong u) {
  return (u & kF64AbsMask) > kF64PosInf;
}

inline ulong f64_pack_rne(ulong sign, int exp, ulong sig, bool sticky) {
  if (exp >= 2047) {
    return sign | kF64PosInf;
  }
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
    if (mant >= (1UL << 52)) {
      return sign | (1UL << 52);
    }
    return sign | mant;
  }
  if (mant >= (1UL << 53)) {
    mant >>= 1;
    exp += 1;
    if (exp >= 2047) {
      return sign | kF64PosInf;
    }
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

inline ulong f64_from_i64(long x) {
  if (x >= 0L) return f64_from_u64(ulong(x));
  return kF64SignMask | f64_from_u64(0UL - ulong(x));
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
    if (abs_a == kF64PosInf && abs_b == kF64PosInf && (a ^ b) == kF64SignMask) {
      return kF64NaN;
    }
    return (abs_a == kF64PosInf) ? a : b;
  }
  if (abs_a == 0UL && abs_b == 0UL) {
    return a & b;
  }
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
  if (sticky) {
    res -= 1UL;
  }
  if (res == 0UL && !sticky) {
    return 0UL;
  }
  int lz = int(clz(res)) - 8;
  if (lz > 0) {
    res <<= lz;
    ea -= lz;
    if (sticky) {
      res += (1UL << lz) - 1UL;
    }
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

// ============================================================================
// Geurts math (exact 1:1 mirror of src/ranger/geurts_math.hpp)
// ============================================================================

inline ulong geurts_mix(ulong x) {
  x += 0x9E3779B97F4A7C15UL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9UL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBUL;
  return x ^ (x >> 31);
}

inline ulong geurts_uniform(ulong key, int feature) {
  ulong h = geurts_mix(key + ulong(feature) * 0xD6E8FEB86659FD93UL);
  ulong m = h >> 11;
  if (m == 0UL) return 0UL;
  ulong u = f64_from_u64(m);
  return u - (53UL << 52);
}

inline int geurts_below(ulong key, int salt, int n) {
  ulong h = geurts_mix(key ^ (ulong(salt + 1) * 0x9FB21C651E98DF25UL));
  return int(((h >> 32) * ulong(n)) >> 32);
}

inline int geurts_feature(ulong key, int k, int n_features, int feistel_bits) {
  if (n_features <= 32) {
    int pos = k + geurts_below(key, k, n_features - k);
    for (int i = k - 1; i >= 0; --i) {
      int j = i + geurts_below(key, i, n_features - i);
      pos = (pos == i) ? j : ((pos == j) ? i : pos);
    }
    return pos;
  }
  int half_l = feistel_bits / 2;
  int half_r = feistel_bits - half_l;
  ulong mask_l = (1UL << half_l) - 1UL;
  ulong mask_r = (1UL << half_r) - 1UL;
  ulong x = ulong(k);
  do {
    ulong l = x >> half_r;
    ulong r = x & mask_r;
    for (ulong round = 0UL; round < 12UL; round += 2UL) {
      l = (l ^ (geurts_mix(key + ((r << 4) | round)) >> 40)) & mask_l;
      r = (r ^ (geurts_mix(key + ((l << 4) | (round + 1UL))) >> 40)) & mask_r;
    }
    x = (l << half_r) | r;
  } while (x >= ulong(n_features));
  return int((x + ulong(geurts_below(key, 0, n_features))) % ulong(n_features));
}

inline ulong geurts_bin_center(const device float* bin_lo, const device float* bin_hi, int b) {
  return f64_mul(kF64Half, f64_add(f64_from_f32(bin_lo[b]), f64_from_f32(bin_hi[b])));
}

struct GeurtsCutM {
  int bin;
  ulong threshold;
};

inline GeurtsCutM geurts_draw_cut(const device float* bin_lo, const device float* bin_hi,
                                  int lo, int hi, ulong u) {
  ulong c_lo = geurts_bin_center(bin_lo, bin_hi, lo);
  ulong c_hi = geurts_bin_center(bin_lo, bin_hi, hi);
  ulong t = f64_add(c_lo, f64_mul(f64_sub(c_hi, c_lo), u));
  int a = lo;
  int b = hi - 1;
  while (a < b) {
    int m = a + ((b - a + 1) >> 1);
    if (f64_le(geurts_bin_center(bin_lo, bin_hi, m), t)) {
      a = m;
    } else {
      b = m - 1;
    }
  }
  ulong left_max = f64_from_f32(bin_hi[a]);
  ulong right_min = f64_from_f32(bin_lo[a + 1]);
  GeurtsCutM cut;
  cut.bin = a;
  cut.threshold = (f64_ge(t, left_max) && f64_lt(t, right_min))
                      ? t
                      : f64_mul(kF64Half, f64_add(left_max, right_min));
  return cut;
}

inline bool geurts_better(ulong gain, ulong best, long node_weight,
                          ulong tol_rel_bits, ulong tol_abs_bits) {
  if (f64_lt(best, 0UL)) return true;
  ulong rhs = f64_add(f64_add(best, f64_mul(tol_rel_bits, best)),
                      f64_mul(tol_abs_bits, f64_from_i64(node_weight)));
  return f64_gt(gain, rhs);
}

inline ulong geurts_mean_diff2(long left, long left_weight, long right, long right_weight) {
  ulong d = f64_sub(f64_div(f64_from_i64(left), f64_from_i64(left_weight)),
                    f64_div(f64_from_i64(right), f64_from_i64(right_weight)));
  return f64_mul(d, d);
}

inline ulong geurts_gain_factor(long left_weight, long right_weight) {
  ulong l = f64_from_i64(left_weight);
  ulong r = f64_from_i64(right_weight);
  return f64_mul(l, f64_div(r, f64_from_i64(left_weight + right_weight)));
}

inline ulong geurts_mean(long target, long rest, ulong rest_scale_bits, long weight) {
  ulong sum = f64_add(f64_from_i64(target), f64_mul(f64_from_i64(rest), rest_scale_bits));
  return f64_div(sum, f64_from_i64(weight));
}

// ============================================================================
// Race-free fused threadgroup reductions & exact carry-propagating 64-bit TG atomics
// ============================================================================

inline ulong simd_sum_u64(ulong v) {
  uint lo = uint(v);
  uint hi = uint(v >> 32);
  for (ushort delta = 16; delta > 0; delta >>= 1) {
    uint o_lo = simd_shuffle_down(lo, delta);
    uint o_hi = simd_shuffle_down(hi, delta);
    uint n_lo = lo + o_lo;
    uint carry = (n_lo < lo) ? 1u : 0u;
    lo = n_lo;
    hi = hi + o_hi + carry;
  }
  return (ulong(hi) << 32) | ulong(lo);
}

inline void tg_atomic_add_u64(threadgroup atomic_uint* arr, int idx, ulong val) {
  if (val == 0UL) return;
  uint v_lo = uint(val);
  uint v_hi = uint(val >> 32);
  uint old_lo = atomic_fetch_add_explicit(&arr[2 * idx], v_lo, memory_order_relaxed);
  if (old_lo + v_lo < old_lo) {
    v_hi += 1u;
  }
  if (v_hi != 0u) {
    atomic_fetch_add_explicit(&arr[2 * idx + 1], v_hi, memory_order_relaxed);
  }
}

inline long tg_load_i64(threadgroup atomic_uint* arr, int idx) {
  uint lo = atomic_load_explicit(&arr[2 * idx], memory_order_relaxed);
  uint hi = atomic_load_explicit(&arr[2 * idx + 1], memory_order_relaxed);
  return long((ulong(hi) << 32) | ulong(lo));
}

inline long row_weight(constant GeurtsParamsMetal& p,
                       const device long* q_weight,
                       const device ushort* inbag,
                       int r) {
  long w = (p.has_q_weight != 0) ? q_weight[r] : p.unit;
  return (p.has_inbag != 0) ? (w * long(inbag[r])) : w;
}

inline long row_target(constant GeurtsParamsMetal& p,
                       const device long* q_target,
                       const device ushort* inbag,
                       int r) {
  return (p.has_inbag != 0) ? (q_target[r] * long(inbag[r])) : q_target[r];
}

inline bool f32_ne_exact(float a, float b) {
  uint ua = as_type<uint>(a);
  uint ub = as_type<uint>(b);
  if (ua == ub) return false;
  // Treat +0.0f and -0.0f as equal; avoid float comparison that could flush subnormals.
  if (((ua | ub) & 0x7FFFFFFFu) == 0u) return false;
  return true;
}

// Fused node sum + purity + draws in a single pass over rows!
template <bool REG>
inline GeurtsTotalsMetal sum_node_and_meta(constant GeurtsParamsMetal& p,
                                           const device int* rows,
                                           int n,
                                           const device float* y_arr,
                                           const device long* q_target,
                                           const device long* q_rest,
                                           const device int* cls,
                                           const device long* q_weight,
                                           const device ushort* inbag,
                                           uint tid, uint nt, uint lane, uint sid, uint n_simds,
                                           threadgroup ulong* sc_u64,
                                           threadgroup int* sc_i32,
                                           threadgroup atomic_uint* node_cls) {
  if (!REG) {
    for (int i = int(tid); i < 2 * p.n_classes; i += int(nt)) {
      atomic_store_explicit(&node_cls[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float y0 = y_arr[rows[0]];
  ulong w = 0UL;
  ulong t = 0UL;
  ulong rest = 0UL;
  int impure_loc = 0;
  int draws_loc = 0;
  if (!REG && p.n_classes <= 4) {
    ulong loc[4] = {0UL, 0UL, 0UL, 0UL};
    for (int i = int(tid); i < n; i += int(nt)) {
      int r = rows[i];
      if (f32_ne_exact(y_arr[r], y0)) impure_loc = 1;
      draws_loc += (p.has_inbag != 0) ? int(inbag[r]) : 1;
      long rw = row_weight(p, q_weight, inbag, r);
      w += ulong(rw);
      loc[cls[r]] += ulong(rw);
    }
    for (int c = 0; c < p.n_classes; ++c) {
      tg_atomic_add_u64(node_cls, c, loc[c]);
    }
  } else {
    for (int i = int(tid); i < n; i += int(nt)) {
      int r = rows[i];
      if (f32_ne_exact(y_arr[r], y0)) impure_loc = 1;
      draws_loc += (p.has_inbag != 0) ? int(inbag[r]) : 1;
      long rw = row_weight(p, q_weight, inbag, r);
      w += ulong(rw);
      if (REG) {
        t += ulong(row_target(p, q_target, inbag, r));
        if (p.has_q_rest != 0) {
          long rr = (p.has_inbag != 0) ? (q_rest[r] * long(inbag[r])) : q_rest[r];
          rest += ulong(rr);
        }
      } else {
        tg_atomic_add_u64(node_cls, cls[r], ulong(rw));
      }
    }
  }

  ulong sw = simd_sum_u64(w);
  ulong st = REG ? simd_sum_u64(t) : 0UL;
  ulong sr = (REG && p.has_q_rest != 0) ? simd_sum_u64(rest) : 0UL;
  int simp = simd_max(impure_loc);
  int sdrw = simd_sum(draws_loc);
  if (lane == 0u) {
    sc_u64[sid] = sw;
    sc_u64[8 + sid] = st;
    sc_u64[16 + sid] = sr;
    sc_i32[sid] = simp;
    sc_i32[8 + sid] = sdrw;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sid == 0u) {
    ulong tw = simd_sum_u64((lane < n_simds) ? sc_u64[lane] : 0UL);
    ulong tt = REG ? simd_sum_u64((lane < n_simds) ? sc_u64[8 + lane] : 0UL) : 0UL;
    ulong tr = (REG && p.has_q_rest != 0) ? simd_sum_u64((lane < n_simds) ? sc_u64[16 + lane] : 0UL) : 0UL;
    int timp = simd_max((lane < n_simds) ? sc_i32[lane] : 0);
    int tdrw = simd_sum((lane < n_simds) ? sc_i32[8 + lane] : 0);
    if (lane == 0u) {
      sc_u64[24] = tw;
      sc_u64[25] = tt;
      sc_u64[26] = tr;
      sc_i32[16] = timp;
      sc_i32[17] = tdrw;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  GeurtsTotalsMetal tot;
  tot.w = long(sc_u64[24]);
  tot.t = long(sc_u64[25]);
  tot.rest = long(sc_u64[26]);
  tot.impure = sc_i32[16];
  tot.draws = sc_i32[17];
  tot.y0 = y0;
  tot.pad = 0;
  // Post-read barrier ensures no thread overwrites sc_u64/sc_i32 before all threads finish reading!
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return tot;
}

template <bool REG, bool DEV_NODE_CLS>
inline GeurtsSplitMetal try_feature(constant GeurtsParamsMetal& p,
                                    const device uchar* bins,
                                    const device int* value_offsets,
                                    const device float* bin_lo,
                                    const device float* bin_hi,
                                    const device int* rows,
                                    int n,
                                    long min_weight,
                                    const device long* q_target,
                                    const device int* cls,
                                    const device long* q_weight,
                                    const device ushort* inbag,
                                    GeurtsTotalsMetal total,
                                    ulong key,
                                    int f,
                                    uint tid, uint nt, uint lane, uint sid, uint n_simds,
                                    threadgroup ulong* sc_u64,
                                    threadgroup int* sc_i32,
                                    threadgroup atomic_uint* node_cls_tg,
                                    const device long* node_cls_dev,
                                    threadgroup atomic_uint* left_cls,
                                    threadgroup atomic_uint* miss_cls) {
  GeurtsSplitMetal best;
  best.gain_bits = kF64NegOne;
  best.threshold_bits = 0UL;
  best.feature = -1;
  best.bin = 0;
  best.missing_left = 0;
  best.varies = 0;

  const device uchar* col = bins + ulong(f) * ulong(p.n_rows);
  int lo = 255;
  int hi = -1;
  int missing = 0;
  for (int i = int(tid); i < n; i += int(nt)) {
    int b = int(col[rows[i]]);
    if (b == kRangerMissingBin) {
      ++missing;
    } else {
      lo = min(lo, b);
      hi = max(hi, b);
    }
  }
  // Fused (lo, hi, missing) reduction in 2 barriers + post-read barrier (disjoint slots!).
  int slo = simd_min(lo);
  int shi = simd_max(hi);
  int smiss = simd_sum(missing);
  if (lane == 0u) {
    sc_i32[sid] = slo;
    sc_i32[8 + sid] = shi;
    sc_i32[16 + sid] = smiss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sid == 0u) {
    int tot_lo = simd_min((lane < n_simds) ? sc_i32[lane] : 255);
    int tot_hi = simd_max((lane < n_simds) ? sc_i32[8 + lane] : -1);
    int tot_miss = simd_sum((lane < n_simds) ? sc_i32[16 + lane] : 0);
    if (lane == 0u) {
      sc_i32[24] = tot_lo;
      sc_i32[25] = tot_hi;
      sc_i32[26] = tot_miss;
      // Draw cut immediately on thread 0 if feature varies with lo < hi!
      if (tot_miss < n && tot_lo < tot_hi) {
        int off = value_offsets[f];
        GeurtsCutM c0 = geurts_draw_cut(bin_lo + off, bin_hi + off, tot_lo, tot_hi, geurts_uniform(key, f));
        sc_i32[27] = c0.bin;
        sc_u64[40] = c0.threshold;
      } else {
        sc_i32[27] = kRangerMissingBin - 1;
        sc_u64[40] = kF64PosInf;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  lo = sc_i32[24];
  hi = sc_i32[25];
  missing = sc_i32[26];
  int cut_bin = sc_i32[27];
  ulong cut_thr = sc_u64[40];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (missing == n || (lo == hi && missing == 0)) return best;
  best.varies = 1;

  if (!REG) {
    for (int i = int(tid); i < 2 * p.n_classes; i += int(nt)) {
      atomic_store_explicit(&left_cls[i], 0u, memory_order_relaxed);
      if (missing > 0) {
        atomic_store_explicit(&miss_cls[i], 0u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  int left_n = 0;
  ulong left_w = 0UL;
  ulong left_t = 0UL;
  ulong miss_w = 0UL;
  ulong miss_t = 0UL;
  const bool uniform_reg = REG && (missing == 0) && (p.has_inbag == 0) && (p.has_q_weight == 0);
  if (uniform_reg) {
    for (int i = int(tid); i < n; i += int(nt)) {
      int r = rows[i];
      if (int(col[r]) <= cut_bin) {
        ++left_n;
        left_t += ulong(q_target[r]);
      }
    }
  } else if (missing == 0 && !REG && p.n_classes <= 4) {
    ulong loc_l[4] = {0UL, 0UL, 0UL, 0UL};
    if (p.has_inbag == 0 && p.has_q_weight == 0) {
      for (int i = int(tid); i < n; i += int(nt)) {
        int r = rows[i];
        if (int(col[r]) <= cut_bin) {
          ++left_n;
          loc_l[cls[r]] += ulong(p.unit);
        }
      }
      left_w = ulong(left_n) * ulong(p.unit);
    } else {
      for (int i = int(tid); i < n; i += int(nt)) {
        int r = rows[i];
        if (int(col[r]) <= cut_bin) {
          long rw = row_weight(p, q_weight, inbag, r);
          ++left_n;
          left_w += ulong(rw);
          loc_l[cls[r]] += ulong(rw);
        }
      }
    }
    for (int c = 0; c < p.n_classes; ++c) {
      tg_atomic_add_u64(left_cls, c, loc_l[c]);
    }
  } else if (!REG && p.n_classes <= 4) {
    ulong loc_l[4] = {0UL, 0UL, 0UL, 0UL};
    ulong loc_m[4] = {0UL, 0UL, 0UL, 0UL};
    for (int i = int(tid); i < n; i += int(nt)) {
      int r = rows[i];
      int b = int(col[r]);
      bool is_missing = (b == kRangerMissingBin);
      if (!is_missing && b > cut_bin) continue;
      long rw = row_weight(p, q_weight, inbag, r);
      int c = cls[r];
      if (is_missing) {
        miss_w += ulong(rw);
        loc_m[c] += ulong(rw);
      } else {
        ++left_n;
        left_w += ulong(rw);
        loc_l[c] += ulong(rw);
      }
    }
    for (int c = 0; c < p.n_classes; ++c) {
      tg_atomic_add_u64(left_cls, c, loc_l[c]);
      if (missing > 0) tg_atomic_add_u64(miss_cls, c, loc_m[c]);
    }
  } else {
    for (int i = int(tid); i < n; i += int(nt)) {
      int r = rows[i];
      int b = int(col[r]);
      bool is_missing = (b == kRangerMissingBin);
      if (!is_missing && b > cut_bin) continue;
      long rw = row_weight(p, q_weight, inbag, r);
      if (is_missing) {
        miss_w += ulong(rw);
      } else {
        ++left_n;
        left_w += ulong(rw);
      }
      if (REG) {
        long rt = row_target(p, q_target, inbag, r);
        if (is_missing) {
          miss_t += ulong(rt);
        } else {
          left_t += ulong(rt);
        }
      } else {
        tg_atomic_add_u64(is_missing ? miss_cls : left_cls, cls[r], ulong(rw));
      }
    }
  }

  // Fused reduction of (left_n, left_w, left_t, miss_w, miss_t).
  int sln = simd_sum(left_n);
  ulong slw = uniform_reg ? 0UL : simd_sum_u64(left_w);
  ulong slt = REG ? simd_sum_u64(left_t) : 0UL;
  ulong smw = (missing > 0) ? simd_sum_u64(miss_w) : 0UL;
  ulong smt = (REG && missing > 0) ? simd_sum_u64(miss_t) : 0UL;
  if (lane == 0u) {
    sc_i32[sid] = sln;
    if (!uniform_reg) sc_u64[sid] = slw;
    if (REG) sc_u64[8 + sid] = slt;
    if (missing > 0) {
      sc_u64[16 + sid] = smw;
      if (REG) sc_u64[24 + sid] = smt;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sid == 0u) {
    int tot_ln = simd_sum((lane < n_simds) ? sc_i32[lane] : 0);
    long lw_tot = uniform_reg
                      ? (long(tot_ln) * p.unit)
                      : long(simd_sum_u64((lane < n_simds) ? sc_u64[lane] : 0UL));
    long lt_tot = REG ? long(simd_sum_u64((lane < n_simds) ? sc_u64[8 + lane] : 0UL)) : 0L;
    long mw_tot = (missing > 0) ? long(simd_sum_u64((lane < n_simds) ? sc_u64[16 + lane] : 0UL)) : 0L;
    long mt_tot = (REG && missing > 0) ? long(simd_sum_u64((lane < n_simds) ? sc_u64[24 + lane] : 0UL)) : 0L;

    if (lane == 0u) {
      for (int side = 0; side < (missing > 0 ? 2 : 1); ++side) {
        int ln = tot_ln + side * missing;
        int rn = n - ln;
        long lw = lw_tot + side * mw_tot;
        long rw = total.w - lw;
        if (ln < p.min_bucket || rn < p.min_bucket || lw < min_weight || rw < min_weight) continue;
        ulong gain = 0UL;
        if (REG) {
          long lt = lt_tot + side * mt_tot;
          gain = geurts_mean_diff2(lt, lw, total.t - lt, rw);
        } else {
          for (int c = 0; c < p.n_classes; ++c) {
            long lc = tg_load_i64(left_cls, c) + ((side != 0) ? tg_load_i64(miss_cls, c) : 0L);
            long nc = DEV_NODE_CLS ? node_cls_dev[c] : tg_load_i64(node_cls_tg, c);
            gain = f64_add(gain, geurts_mean_diff2(lc, lw, nc - lc, rw));
          }
        }
        gain = f64_mul(gain, geurts_gain_factor(lw, rw));
        if (geurts_better(gain, best.gain_bits, total.w, p.tol_rel_bits, p.tol_abs_bits)) {
          best.gain_bits = gain;
          best.feature = f;
          best.bin = cut_bin;
          best.threshold_bits = cut_thr;
          best.missing_left = (missing > 0) ? side : (ln > rn ? 1 : 0);
        }
      }
      sc_u64[40] = best.gain_bits;
      sc_u64[41] = best.threshold_bits;
      sc_i32[24] = best.feature;
      sc_i32[25] = best.bin;
      sc_i32[26] = best.missing_left;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  best.gain_bits = sc_u64[40];
  best.threshold_bits = sc_u64[41];
  best.feature = sc_i32[24];
  best.bin = sc_i32[25];
  best.missing_left = sc_i32[26];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return best;
}

// One block per large node: compute totals + purity + draws + class sums ONCE (instead of mtry+1 times!).
template <bool REG>
inline void geurts_sum_large_impl(
    const device float* y_arr,
    const device long* q_target,
    const device long* q_rest,
    const device int* cls,
    const device long* q_weight,
    const device ushort* inbag,
    const device int* rows_all,
    const device GeurtsNodeMetal* nodes,
    const device int* order,
    device GeurtsTotalsMetal* totals_out,
    device long* out_cls,
    constant GeurtsParamsMetal& p,
    threadgroup atomic_uint* dyn,
    threadgroup ulong* sc_u64,
    threadgroup int* sc_i32,
    uint gid, uint tid, uint nt, uint lane, uint sid, uint n_simds) {
  if (int(gid) >= p.n_order) return;
  int id = order[p.order_base + int(gid)];
  GeurtsNodeMetal node = nodes[id];
  ulong off = ulong(node.slot) * ulong(p.n_rows);
  const device int* rows = rows_all + off + node.start;
  const device ushort* inbag_slot = inbag + off;
  int n = node.end - node.start;
  GeurtsTotalsMetal tot = sum_node_and_meta<REG>(
      p, rows, n, y_arr, q_target, q_rest, cls, q_weight, inbag_slot,
      tid, nt, lane, sid, n_simds, sc_u64, sc_i32, dyn);
  if (!REG) {
    device long* dst = out_cls + ulong(id) * ulong(p.n_classes);
    for (int c = int(tid); c < p.n_classes; c += int(nt)) {
      dst[c] = tg_load_i64(dyn, c);
    }
  }
  if (tid == 0u) {
    totals_out[gid] = tot;
  }
}

template <bool REG>
inline void geurts_candidate_impl(
    const device uchar* bins,
    const device int* value_offsets,
    const device float* bin_lo,
    const device float* bin_hi,
    const device long* q_target,
    const device int* cls,
    const device long* q_weight,
    const device ushort* inbag,
    const device int* rows_all,
    const device GeurtsNodeMetal* nodes,
    const device int* order,
    const device GeurtsTotalsMetal* totals_in,
    const device long* out_cls,
    device GeurtsSplitMetal* out,
    constant GeurtsParamsMetal& p,
    threadgroup atomic_uint* dyn,
    threadgroup ulong* sc_u64,
    threadgroup int* sc_i32,
    uint gid, uint tid, uint nt, uint lane, uint sid, uint n_simds) {
  int which = int(gid) / p.cand_count;
  int k = p.cand_start + (int(gid) % p.cand_count);
  if (which >= p.n_order || k >= p.mtry) return;
  int id = order[p.order_base + which];
  GeurtsNodeMetal node = nodes[id];
  GeurtsTotalsMetal total = totals_in[which];
  int n = node.end - node.start;
  ulong out_idx = ulong(which) * ulong(p.mtry) + ulong(k);
  // Early exit if node is pure or cannot legally split!
  if (total.impure == 0 || n < p.min_split || (n / 2) < p.min_bucket ||
      total.w < 2L * node.min_weight) {
    if (tid == 0u) {
      GeurtsSplitMetal empty;
      empty.gain_bits = kF64NegOne;
      empty.threshold_bits = 0UL;
      empty.feature = -1;
      empty.bin = 0;
      empty.missing_left = 0;
      empty.varies = 0;
      out[out_idx] = empty;
    }
    return;
  }
  ulong off = ulong(node.slot) * ulong(p.n_rows);
  const device int* rows = rows_all + off + node.start;
  const device ushort* inbag_slot = inbag + off;
  threadgroup atomic_uint* left_cls = dyn;
  threadgroup atomic_uint* miss_cls = dyn + 2 * p.n_classes;
  const device long* node_cls_dev = out_cls + ulong(id) * ulong(p.n_classes);
  int f = geurts_feature(node.key, k, p.n_features, p.feistel_bits);
  GeurtsSplitMetal split = try_feature<REG, true>(
      p, bins, value_offsets, bin_lo, bin_hi, rows, n, node.min_weight,
      q_target, cls, q_weight, inbag_slot, total, node.key, f,
      tid, nt, lane, sid, n_simds, sc_u64, sc_i32, nullptr, node_cls_dev, left_cls, miss_cls);
  if (tid == 0u) {
    out[out_idx] = split;
  }
}

template <bool REG>
inline void geurts_node_impl(
    const device uchar* bins,
    const device int* value_offsets,
    const device float* bin_lo,
    const device float* bin_hi,
    const device float* y_arr,
    const device long* q_target,
    const device long* q_rest,
    const device int* cls,
    const device long* q_weight,
    const device ushort* inbag,
    device int* rows_all,
    device int* rows_tmp,
    const device GeurtsNodeMetal* nodes,
    const device int* order,
    const device GeurtsTotalsMetal* totals_in,
    const device GeurtsSplitMetal* scored,
    device GeurtsNodeOutMetal* out,
    device long* out_cls,
    constant GeurtsParamsMetal& p,
    threadgroup atomic_uint* dyn,
    threadgroup ulong* sc_u64,
    threadgroup int* sc_i32,
    uint gid, uint tid, uint nt, uint lane, uint sid, uint n_simds) {
  if (int(gid) >= p.n_order) return;
  int id = order[p.order_base + int(gid)];
  GeurtsNodeMetal node = nodes[id];
  ulong slot_off = ulong(node.slot) * ulong(p.n_rows);
  device int* rows = rows_all + slot_off + node.start;
  device int* tmp = rows_tmp + slot_off + node.start;
  const device ushort* inbag_slot = inbag + slot_off;
  int n = node.end - node.start;
  threadgroup atomic_uint* node_cls = dyn;
  threadgroup atomic_uint* left_cls = dyn + 2 * p.n_classes;
  threadgroup atomic_uint* miss_cls = dyn + 4 * p.n_classes;
  const device long* node_cls_dev = out_cls + ulong(id) * ulong(p.n_classes);

  GeurtsTotalsMetal total;
  if (p.has_scored != 0) {
    // Already computed by geurts_sum_large (including out_cls for !REG)!
    total = totals_in[gid];
  } else {
    total = sum_node_and_meta<REG>(
        p, rows, n, y_arr, q_target, q_rest, cls, q_weight, inbag_slot,
        tid, nt, lane, sid, n_simds, sc_u64, sc_i32, node_cls);
    if (!REG) {
      device long* dst = out_cls + ulong(id) * ulong(p.n_classes);
      for (int c = int(tid); c < p.n_classes; c += int(nt)) {
        dst[c] = tg_load_i64(node_cls, c);
      }
    }
  }
  bool impure = (total.impure != 0);

  GeurtsSplitMetal best;
  best.gain_bits = kF64NegOne;
  best.threshold_bits = 0UL;
  best.feature = -1;
  best.bin = 0;
  best.missing_left = 0;
  best.varies = 0;

  if (impure && p.can_go_deeper != 0 && n >= p.min_split && (n / 2) >= p.min_bucket &&
      total.w >= 2L * node.min_weight) {
    bool varies = false;
    for (int k = 0; k < p.n_features && (k < p.mtry || !varies); ++k) {
      GeurtsSplitMetal split;
      if (p.has_scored != 0 && k < p.mtry) {
        split = scored[ulong(gid) * ulong(p.mtry) + ulong(k)];
      } else {
        int f = geurts_feature(node.key, k, p.n_features, p.feistel_bits);
        if (p.has_scored != 0) {
          split = try_feature<REG, true>(
              p, bins, value_offsets, bin_lo, bin_hi, rows, n, node.min_weight,
              q_target, cls, q_weight, inbag_slot, total, node.key, f,
              tid, nt, lane, sid, n_simds, sc_u64, sc_i32, nullptr, node_cls_dev, left_cls, miss_cls);
        } else {
          split = try_feature<REG, false>(
              p, bins, value_offsets, bin_lo, bin_hi, rows, n, node.min_weight,
              q_target, cls, q_weight, inbag_slot, total, node.key, f,
              tid, nt, lane, sid, n_simds, sc_u64, sc_i32, node_cls, nullptr, left_cls, miss_cls);
        }
      }
      varies = varies || (split.varies != 0);
      if (split.feature >= 0 &&
          geurts_better(split.gain_bits, best.gain_bits, total.w, p.tol_rel_bits, p.tol_abs_bits)) {
        best = split;
      }
    }
  }

  int mid = 0;
  if (best.feature >= 0) {
    const device uchar* col = bins + ulong(best.feature) * ulong(p.n_rows);
    uint linear_tid = sid * 32u + lane;
    int chunk = (n + int(nt) - 1) / int(nt);
    int from = min(int(linear_tid) * chunk, n);
    int to = min(from + chunk, n);
    int mine = 0;
    for (int i = from; i < to; ++i) {
      int b = int(col[rows[i]]);
      bool gl = (b == kRangerMissingBin) ? (best.missing_left != 0) : (b <= best.bin);
      mine += gl ? 1 : 0;
    }
    // 2-level SIMD exclusive prefix sum across threadgroup (replaces O(nt) loop!).
    int in_simd_excl = simd_prefix_exclusive_sum(mine);
    int simd_tot = simd_sum(mine);
    if (lane == 0u) sc_i32[sid] = simd_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sid == 0u) {
      int v = (lane < n_simds) ? sc_i32[lane] : 0;
      int pref = simd_prefix_exclusive_sum(v);
      int tot = simd_sum(v);
      if (lane < n_simds) sc_i32[8 + lane] = pref;
      if (lane == 0u) sc_i32[16] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int before = sc_i32[8 + sid] + in_simd_excl;
    int all = sc_i32[16];

    int l = before;
    int r = all + (from - before);
    for (int i = from; i < to; ++i) {
      int row = rows[i];
      int b = int(col[row]);
      bool gl = (b == kRangerMissingBin) ? (best.missing_left != 0) : (b <= best.bin);
      if (gl) {
        tmp[l++] = row;
      } else {
        tmp[r++] = row;
      }
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (int i = int(tid); i < n; i += int(nt)) {
      rows[i] = tmp[i];
    }
    mid = node.start + all;
  }

  if (tid == 0u) {
    GeurtsNodeOutMetal res;
    res.value_bits = impure ? geurts_mean(total.t, total.rest, p.rest_scale_bits, total.w)
                            : f64_from_f32(total.y0);
    res.gain_bits = (best.feature >= 0) ? best.gain_bits : 0UL;
    res.threshold_bits = (best.feature >= 0) ? best.threshold_bits : 0UL;
    res.weight = total.w;
    res.feature = best.feature;
    res.mid = mid;
    res.draws = total.draws;
    res.bin = (best.feature >= 0) ? uchar(best.bin) : uchar(0);
    res.missing_left = (best.feature >= 0) ? uchar(best.missing_left) : uchar(1);
    res.pure = impure ? uchar(0) : uchar(1);
    res.pad = uchar(0);
    out[id] = res;
  }
}

kernel void geurts_sum_large_reg(
    const device float* y_arr [[buffer(0)]],
    const device long* q_target [[buffer(1)]],
    const device long* q_rest [[buffer(2)]],
    const device int* cls [[buffer(3)]],
    const device long* q_weight [[buffer(4)]],
    const device ushort* inbag [[buffer(5)]],
    const device int* rows_all [[buffer(6)]],
    const device GeurtsNodeMetal* nodes [[buffer(7)]],
    const device int* order [[buffer(8)]],
    device GeurtsTotalsMetal* totals_out [[buffer(9)]],
    device long* out_cls [[buffer(10)]],
    constant GeurtsParamsMetal& p [[buffer(11)]],
    threadgroup atomic_uint* dyn [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint nt [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint n_simds [[simdgroups_per_threadgroup]]) {
  threadgroup ulong sc_u64[42];
  threadgroup int sc_i32[28];
  geurts_sum_large_impl<true>(y_arr, q_target, q_rest, cls, q_weight, inbag, rows_all, nodes, order,
                              totals_out, out_cls, p, dyn, sc_u64, sc_i32, gid, tid, nt, lane, sid, n_simds);
}

kernel void geurts_sum_large_cls(
    const device float* y_arr [[buffer(0)]],
    const device long* q_target [[buffer(1)]],
    const device long* q_rest [[buffer(2)]],
    const device int* cls [[buffer(3)]],
    const device long* q_weight [[buffer(4)]],
    const device ushort* inbag [[buffer(5)]],
    const device int* rows_all [[buffer(6)]],
    const device GeurtsNodeMetal* nodes [[buffer(7)]],
    const device int* order [[buffer(8)]],
    device GeurtsTotalsMetal* totals_out [[buffer(9)]],
    device long* out_cls [[buffer(10)]],
    constant GeurtsParamsMetal& p [[buffer(11)]],
    threadgroup atomic_uint* dyn [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint nt [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint n_simds [[simdgroups_per_threadgroup]]) {
  threadgroup ulong sc_u64[42];
  threadgroup int sc_i32[28];
  geurts_sum_large_impl<false>(y_arr, q_target, q_rest, cls, q_weight, inbag, rows_all, nodes, order,
                               totals_out, out_cls, p, dyn, sc_u64, sc_i32, gid, tid, nt, lane, sid, n_simds);
}

kernel void geurts_cand_reg(
    const device uchar* bins [[buffer(0)]],
    const device int* value_offsets [[buffer(1)]],
    const device float* bin_lo [[buffer(2)]],
    const device float* bin_hi [[buffer(3)]],
    const device long* q_target [[buffer(4)]],
    const device int* cls [[buffer(5)]],
    const device long* q_weight [[buffer(6)]],
    const device ushort* inbag [[buffer(7)]],
    const device int* rows_all [[buffer(8)]],
    const device GeurtsNodeMetal* nodes [[buffer(9)]],
    const device int* order [[buffer(10)]],
    const device GeurtsTotalsMetal* totals_in [[buffer(11)]],
    const device long* out_cls [[buffer(12)]],
    device GeurtsSplitMetal* out [[buffer(13)]],
    constant GeurtsParamsMetal& p [[buffer(14)]],
    threadgroup atomic_uint* dyn [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint nt [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint n_simds [[simdgroups_per_threadgroup]]) {
  threadgroup ulong sc_u64[42];
  threadgroup int sc_i32[28];
  geurts_candidate_impl<true>(bins, value_offsets, bin_lo, bin_hi, q_target, cls, q_weight,
                              inbag, rows_all, nodes, order, totals_in, out_cls, out, p, dyn,
                              sc_u64, sc_i32, gid, tid, nt, lane, sid, n_simds);
}

kernel void geurts_cand_cls(
    const device uchar* bins [[buffer(0)]],
    const device int* value_offsets [[buffer(1)]],
    const device float* bin_lo [[buffer(2)]],
    const device float* bin_hi [[buffer(3)]],
    const device long* q_target [[buffer(4)]],
    const device int* cls [[buffer(5)]],
    const device long* q_weight [[buffer(6)]],
    const device ushort* inbag [[buffer(7)]],
    const device int* rows_all [[buffer(8)]],
    const device GeurtsNodeMetal* nodes [[buffer(9)]],
    const device int* order [[buffer(10)]],
    const device GeurtsTotalsMetal* totals_in [[buffer(11)]],
    const device long* out_cls [[buffer(12)]],
    device GeurtsSplitMetal* out [[buffer(13)]],
    constant GeurtsParamsMetal& p [[buffer(14)]],
    threadgroup atomic_uint* dyn [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint nt [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint n_simds [[simdgroups_per_threadgroup]]) {
  threadgroup ulong sc_u64[42];
  threadgroup int sc_i32[28];
  geurts_candidate_impl<false>(bins, value_offsets, bin_lo, bin_hi, q_target, cls, q_weight,
                               inbag, rows_all, nodes, order, totals_in, out_cls, out, p, dyn,
                               sc_u64, sc_i32, gid, tid, nt, lane, sid, n_simds);
}

kernel void geurts_node_reg(
    const device uchar* bins [[buffer(0)]],
    const device int* value_offsets [[buffer(1)]],
    const device float* bin_lo [[buffer(2)]],
    const device float* bin_hi [[buffer(3)]],
    const device float* y_arr [[buffer(4)]],
    const device long* q_target [[buffer(5)]],
    const device long* q_rest [[buffer(6)]],
    const device int* cls [[buffer(7)]],
    const device long* q_weight [[buffer(8)]],
    const device ushort* inbag [[buffer(9)]],
    device int* rows_all [[buffer(10)]],
    device int* rows_tmp [[buffer(11)]],
    const device GeurtsNodeMetal* nodes [[buffer(12)]],
    const device int* order [[buffer(13)]],
    const device GeurtsTotalsMetal* totals_in [[buffer(14)]],
    const device GeurtsSplitMetal* scored [[buffer(15)]],
    device GeurtsNodeOutMetal* out [[buffer(16)]],
    device long* out_cls [[buffer(17)]],
    constant GeurtsParamsMetal& p [[buffer(18)]],
    threadgroup atomic_uint* dyn [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint nt [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint n_simds [[simdgroups_per_threadgroup]]) {
  threadgroup ulong sc_u64[42];
  threadgroup int sc_i32[28];
  geurts_node_impl<true>(bins, value_offsets, bin_lo, bin_hi, y_arr, q_target, q_rest, cls, q_weight,
                         inbag, rows_all, rows_tmp, nodes, order, totals_in, scored, out, out_cls, p, dyn,
                         sc_u64, sc_i32, gid, tid, nt, lane, sid, n_simds);
}

kernel void geurts_node_cls(
    const device uchar* bins [[buffer(0)]],
    const device int* value_offsets [[buffer(1)]],
    const device float* bin_lo [[buffer(2)]],
    const device float* bin_hi [[buffer(3)]],
    const device float* y_arr [[buffer(4)]],
    const device long* q_target [[buffer(5)]],
    const device long* q_rest [[buffer(6)]],
    const device int* cls [[buffer(7)]],
    const device long* q_weight [[buffer(8)]],
    const device ushort* inbag [[buffer(9)]],
    device int* rows_all [[buffer(10)]],
    device int* rows_tmp [[buffer(11)]],
    const device GeurtsNodeMetal* nodes [[buffer(12)]],
    const device int* order [[buffer(13)]],
    const device GeurtsTotalsMetal* totals_in [[buffer(14)]],
    const device GeurtsSplitMetal* scored [[buffer(15)]],
    device GeurtsNodeOutMetal* out [[buffer(16)]],
    device long* out_cls [[buffer(17)]],
    constant GeurtsParamsMetal& p [[buffer(18)]],
    threadgroup atomic_uint* dyn [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint nt [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint n_simds [[simdgroups_per_threadgroup]]) {
  threadgroup ulong sc_u64[42];
  threadgroup int sc_i32[28];
  geurts_node_impl<false>(bins, value_offsets, bin_lo, bin_hi, y_arr, q_target, q_rest, cls, q_weight,
                          inbag, rows_all, rows_tmp, nodes, order, totals_in, scored, out, out_cls, p, dyn,
                          sc_u64, sc_i32, gid, tid, nt, lane, sid, n_simds);
}

// Self-test kernel for verifying 0-ULP IEEE-754 parity of soft-FP64 primitives against CPU double.
kernel void geurts_test_soft_f64(
    const device ulong* a [[buffer(0)]],
    const device ulong* b [[buffer(1)]],
    const device float* f [[buffer(2)]],
    const device long* iv [[buffer(3)]],
    device ulong* out [[buffer(4)]],
    constant uint& n [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= n) return;
  ulong av = a[gid];
  ulong bv = b[gid];
  ulong base = ulong(gid) * 8UL;
  out[base + 0] = f64_add(av, bv);
  out[base + 1] = f64_sub(av, bv);
  out[base + 2] = f64_mul(av, bv);
  out[base + 3] = f64_div(av, bv);
  out[base + 4] = f64_from_f32(f[gid]);
  out[base + 5] = f64_from_i64(iv[gid]);
  out[base + 6] = f64_lt(av, bv) ? 1UL : 0UL;
  out[base + 7] = f64_le(av, bv) ? 1UL : 0UL;
}
)MSL";

id<MTLBuffer> AllocShared(id<MTLDevice> dev, size_t bytes, const char* name) {
  const size_t alloc_bytes = std::max<size_t>(64, bytes);
  if (alloc_bytes > static_cast<size_t>(dev.maxBufferLength)) {
    Log::Fatal("split_rule=geurts on Metal: %s buffer (%zu bytes) exceeds maxBufferLength (%llu).",
               name, alloc_bytes, static_cast<unsigned long long>(dev.maxBufferLength));
  }
  id<MTLBuffer> buf = [dev newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
  if (buf == nil) {
    Log::Fatal("split_rule=geurts on Metal: failed to allocate %s buffer (%zu bytes).", name, alloc_bytes);
  }
  return buf;
}

void EnsureShared(id<MTLDevice> dev, __strong id<MTLBuffer>& buf, size_t bytes, const char* name) {
  const size_t need = std::max<size_t>(64, bytes);
  if (buf != nil && buf.length >= need) return;
  buf = AllocShared(dev, need, name);
}

id<MTLBuffer> UploadShared(id<MTLDevice> dev, const void* src, size_t bytes, const char* name) {
  id<MTLBuffer> buf = AllocShared(dev, bytes, name);
  if (bytes > 0 && src != nullptr) {
    std::memcpy(buf.contents, src, bytes);
  }
  return buf;
}

void CommitAndWait(id<MTLCommandBuffer> cb, const char* label) {
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.status != MTLCommandBufferStatusCompleted) {
    NSError* err = cb.error;
    Log::Fatal("split_rule=geurts on Metal: %s failed (status=%ld, err=%s).", label,
               static_cast<long>(cb.status),
               err ? [[err localizedDescription] UTF8String] : "unknown");
  }
}

}  // namespace

bool ShouldUseMetalGeurts(const RangerFitInput& input, const RangerParams& params) {
  if (!metal::HasMetalDevice()) return false;
  const int32_t eff_classes =
      (params.task_type == kRangerTaskRegression) ? 1 : std::max(2, input.num_classes);
  if (eff_classes > 8) return false;
  const int64_t n_rows = std::max<int64_t>(0, input.n_rows);
  const int64_t n_trees = std::max<int64_t>(1, params.num_trees);
  const int64_t row_trees = n_rows * n_trees;
  return (n_rows >= 65536 && row_trees >= 15000000LL) || (row_trees >= 20000000LL);
}

std::unique_ptr<RangerForestModel> FitGeurtsForestMetal(const RangerFitInput& input,
                                                        const RangerParams& params) {
  if (!metal::HasMetalDevice()) {
    Log::Fatal("split_rule=geurts: no usable Metal GPU device found.");
  }
  const GeurtsData data = PrepareGeurts(input, params);
  if (params.task_type != kRangerTaskRegression && data.n_classes > kMaxMetalGeurtsClasses) {
    Log::Fatal("split_rule=geurts on Metal supports up to %d classes (got %d); use device='cpu'.",
               kMaxMetalGeurtsClasses, data.n_classes);
  }
  std::unique_ptr<RangerForestModel> model = NewGeurtsModel(input, params, data, /*used_cuda=*/false);
  const bool is_reg = params.task_type == kRangerTaskRegression;
  const size_t n = static_cast<size_t>(input.n_rows);
  const int32_t n_trees = static_cast<int32_t>(model->trees.size());
  const size_t n_classes = static_cast<size_t>(data.n_classes);
  const NSUInteger tg_bytes = is_reg ? 16u : static_cast<NSUInteger>(((3 * n_classes * 2 * sizeof(uint32_t) + 15) / 16) * 16);

  auto& ctx = metal::MetalContext::Instance();
  id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
  id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
  id<MTLComputePipelineState> pso_sum = (__bridge id<MTLComputePipelineState>)ctx.GetOrCreatePipeline(
      kGeurtsMetalLibKey, kGeurtsMetalMSL, is_reg ? "geurts_sum_large_reg" : "geurts_sum_large_cls",
      metal::MetalMathMode::kSafe);
  id<MTLComputePipelineState> pso_cand = (__bridge id<MTLComputePipelineState>)ctx.GetOrCreatePipeline(
      kGeurtsMetalLibKey, kGeurtsMetalMSL, is_reg ? "geurts_cand_reg" : "geurts_cand_cls",
      metal::MetalMathMode::kSafe);
  id<MTLComputePipelineState> pso_node = (__bridge id<MTLComputePipelineState>)ctx.GetOrCreatePipeline(
      kGeurtsMetalLibKey, kGeurtsMetalMSL, is_reg ? "geurts_node_reg" : "geurts_node_cls",
      metal::MetalMathMode::kSafe);
  if (dev == nil || queue == nil || pso_sum == nil || pso_cand == nil || pso_node == nil) {
    Log::Fatal("split_rule=geurts on Metal: failed to initialize Metal compute pipelines.");
  }

  @autoreleasepool {
    id<MTLBuffer> buf_dummy = AllocShared(dev, 64, "dummy");
    id<MTLBuffer> buf_bins = UploadShared(dev, data.binned.bins.data(), data.binned.bins.size(), "bins");
    id<MTLBuffer> buf_val_off = UploadShared(
        dev, data.value_offsets.data(), data.value_offsets.size() * sizeof(int32_t), "value_offsets");
    id<MTLBuffer> buf_bin_lo = UploadShared(
        dev, data.bin_lo.data(), data.bin_lo.size() * sizeof(float), "bin_lo");
    id<MTLBuffer> buf_bin_hi = UploadShared(
        dev, data.bin_hi.data(), data.bin_hi.size() * sizeof(float), "bin_hi");
    id<MTLBuffer> buf_y = UploadShared(dev, input.y, n * sizeof(float), "y");
    id<MTLBuffer> buf_q_target = is_reg
        ? UploadShared(dev, data.q_target.data(), n * sizeof(int64_t), "q_target")
        : buf_dummy;
    id<MTLBuffer> buf_q_rest = (is_reg && !data.q_rest.empty())
        ? UploadShared(dev, data.q_rest.data(), n * sizeof(int64_t), "q_rest")
        : buf_dummy;
    id<MTLBuffer> buf_cls = !is_reg
        ? UploadShared(dev, data.cls.data(), n * sizeof(int32_t), "cls")
        : buf_dummy;
    id<MTLBuffer> buf_q_weight = !data.q_weight.empty()
        ? UploadShared(dev, data.q_weight.data(), n * sizeof(int64_t), "q_weight")
        : buf_dummy;
    id<MTLBuffer> buf_pool = !data.sampled
        ? UploadShared(dev, data.pool.data(), data.pool.size() * sizeof(int32_t), "pool")
        : buf_dummy;

    const size_t working_cap =
        std::max<size_t>(size_t{64} << 20, static_cast<size_t>(dev.recommendedMaxWorkingSetSize / 4));
    const size_t mem_budget = std::min<size_t>(size_t{1} << 30, working_cap);
    // Account for row lists, optional inbag counts, per-node descriptors/outputs (worst case <= 1 node/row),
    // and per-node class sums so wide levels stay inside mem_budget and dev.maxBufferLength.
    const size_t per_node_bytes = sizeof(GeurtsNodeMetal) + sizeof(int32_t) + sizeof(GeurtsNodeOutMetal) +
                                  (is_reg ? 0 : n_classes * sizeof(int64_t));
    const size_t row_bytes = 2 * sizeof(int32_t) + (data.sampled ? sizeof(uint16_t) : 0) + per_node_bytes;
    const size_t fits = std::max<size_t>(1, mem_budget / std::max<size_t>(1, row_bytes * n));
    const size_t max_buf_fits = std::max<size_t>(
        1, static_cast<size_t>(dev.maxBufferLength) /
               std::max<size_t>(1, std::max<size_t>(sizeof(int32_t), is_reg ? sizeof(GeurtsNodeOutMetal)
                                                                            : n_classes * sizeof(int64_t)) * n));
    const int32_t batch = static_cast<int32_t>(
        std::min<size_t>({fits, max_buf_fits, static_cast<size_t>(std::min(n_trees, 64))}));

    id<MTLBuffer> buf_rows = AllocShared(dev, static_cast<size_t>(batch) * n * sizeof(int32_t), "rows");
    id<MTLBuffer> buf_rows_tmp = AllocShared(dev, static_cast<size_t>(batch) * n * sizeof(int32_t), "rows_tmp");
    id<MTLBuffer> buf_inbag = data.sampled
        ? AllocShared(dev, static_cast<size_t>(batch) * n * sizeof(uint16_t), "inbag")
        : buf_dummy;

    id<MTLBuffer> buf_nodes = nil;
    id<MTLBuffer> buf_order = nil;
    id<MTLBuffer> buf_totals = nil;
    id<MTLBuffer> buf_scored = nil;
    id<MTLBuffer> buf_out = nil;
    id<MTLBuffer> buf_out_cls = is_reg ? buf_dummy : nil;

    const int32_t feistel_bits = RFComputeFeistelBits(input.n_features);
    GeurtsParamsMetal base_p{};
    base_p.rest_scale_bits = DoubleToBits(data.rest_scale);
    base_p.tol_rel_bits = DoubleToBits(1e-9);
    base_p.tol_abs_bits = DoubleToBits(1e-26);
    base_p.unit = static_cast<int64_t>(data.unit);
    base_p.n_rows = input.n_rows;
    base_p.n_features = input.n_features;
    base_p.n_classes = data.n_classes;
    base_p.mtry = data.mtry;
    base_p.min_split = data.min_split;
    base_p.min_bucket = data.min_bucket;
    base_p.feistel_bits = feistel_bits;
    base_p.has_q_rest = (is_reg && !data.q_rest.empty()) ? 1 : 0;
    base_p.has_q_weight = !data.q_weight.empty() ? 1 : 0;
    base_p.has_inbag = data.sampled ? 1 : 0;

    std::vector<uint16_t> inbag_all;
    if (data.sampled) inbag_all.assign(n * static_cast<size_t>(n_trees), 0u);
    std::vector<std::vector<double>> importance(
        static_cast<size_t>(n_trees), std::vector<double>(static_cast<size_t>(input.n_features), 0.0));

    struct Pending {
      GeurtsNodeMetal dev;
      int32_t id;
    };
    const bool track_gains = (params.importance_mode == kRangerImpImpurity);
    std::vector<std::vector<double>> gains(track_gains ? static_cast<size_t>(batch) : 0);
    std::vector<std::vector<Pending>> level(static_cast<size_t>(batch)), next(static_cast<size_t>(batch));
    std::vector<size_t> level_offset(static_cast<size_t>(batch) + 1, 0);
    std::vector<int32_t> h_order[3];
    std::vector<int32_t> h_order_flat;

    const auto add_node = [n_classes](RangerTree* tree) {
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
      tree->node_values.resize(tree->node_values.size() + n_classes, 0.0);
      return id;
    };

    for (int32_t t0 = 0; t0 < n_trees; t0 += batch) {
      const int32_t slots = std::min(batch, n_trees - t0);
      std::vector<int32_t> n_rows_of(static_cast<size_t>(slots), static_cast<int32_t>(data.pool.size()));
      std::vector<int64_t> min_weight(
          static_cast<size_t>(slots), data.sampled ? 1 : GeurtsMinWeight(data, data.pool, {}));

      if (data.sampled) {
        int32_t* rows_ptr = reinterpret_cast<int32_t*>(buf_rows.contents);
        uint16_t* inbag_ptr = reinterpret_cast<uint16_t*>(buf_inbag.contents);
        #pragma omp parallel for num_threads(data.n_threads) schedule(static)
        for (int32_t s = 0; s < slots; ++s) {
          std::vector<uint16_t> inbag;
          std::vector<int32_t> rows;
          SampleGeurtsRows(input, params, data, t0 + s, &inbag, &rows);
          min_weight[s] = GeurtsMinWeight(data, rows, inbag);
          n_rows_of[s] = static_cast<int32_t>(rows.size());
          std::copy(inbag.begin(), inbag.end(), inbag_ptr + static_cast<size_t>(s) * n);
          std::copy(rows.begin(), rows.end(), rows_ptr + static_cast<size_t>(s) * n);
          for (size_t r = 0; r < n; ++r) {
            inbag_all[r * static_cast<size_t>(n_trees) + static_cast<size_t>(t0 + s)] = inbag[r];
          }
        }
      } else {
        // Initialize per-tree row lists on GPU via blit from the single uploaded pool buffer.
        const size_t pool_bytes = data.pool.size() * sizeof(int32_t);
        if (pool_bytes > 0) {
          @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (int32_t s = 0; s < slots; ++s) {
              [blit copyFromBuffer:buf_pool
                      sourceOffset:0
                          toBuffer:buf_rows
                 destinationOffset:static_cast<NSUInteger>(static_cast<size_t>(s) * n * sizeof(int32_t))
                              size:static_cast<NSUInteger>(pool_bytes)];
            }
            [blit endEncoding];
            CommitAndWait(cb, "geurts_init_rows_blit");
          }
        }
      }

      if (track_gains) {
        for (int32_t s = 0; s < slots; ++s) gains[static_cast<size_t>(s)].clear();
      }

      for (int32_t s = 0; s < slots; ++s) {
        level[s].assign(
            1, Pending{GeurtsNodeMetal{GeurtsRootKey(params.seed, t0 + s), min_weight[s], s, 0, n_rows_of[s], 0},
                       add_node(&model->trees[t0 + s])});
      }

      for (int32_t depth = 0;; ++depth) {
        for (int32_t s = 0; s < slots; ++s) level_offset[s + 1] = level_offset[s] + level[s].size();
        const size_t n_level = level_offset[slots];
        if (n_level == 0) break;

        EnsureShared(dev, buf_nodes, n_level * sizeof(GeurtsNodeMetal), "nodes");
        EnsureShared(dev, buf_order, n_level * sizeof(int32_t), "order");
        EnsureShared(dev, buf_out, n_level * sizeof(GeurtsNodeOutMetal), "out");
        if (!is_reg) {
          EnsureShared(dev, buf_out_cls, n_level * n_classes * sizeof(int64_t), "out_cls");
        }

        GeurtsNodeMetal* nodes_ptr = reinterpret_cast<GeurtsNodeMetal*>(buf_nodes.contents);
        #pragma omp parallel for num_threads(data.n_threads) schedule(static)
        for (int32_t s = 0; s < slots; ++s) {
          for (size_t i = 0; i < level[s].size(); ++i) {
            nodes_ptr[level_offset[s] + i] = level[s][i].dev;
          }
        }

        for (auto& o : h_order) o.clear();
        for (size_t i = 0; i < n_level; ++i) {
          const int32_t rows_cnt = nodes_ptr[i].end - nodes_ptr[i].start;
          h_order[rows_cnt <= kSmallNodeRows ? 0 : (rows_cnt <= kLargeNodeRows ? 1 : 2)].push_back(
              static_cast<int32_t>(i));
        }
        int32_t order_off[3] = {0, 0, 0};
        h_order_flat.clear();
        h_order_flat.reserve(n_level);
        for (int sc = 0; sc < 3; ++sc) {
          order_off[sc] = static_cast<int32_t>(h_order_flat.size());
          h_order_flat.insert(h_order_flat.end(), h_order[sc].begin(), h_order[sc].end());
        }
        std::memcpy(buf_order.contents, h_order_flat.data(), n_level * sizeof(int32_t));

        const int32_t deeper = (depth < data.max_depth) ? 1 : 0;
        const size_t n_large = h_order[2].size();
        if (n_large > 0 && deeper != 0) {
          EnsureShared(dev, buf_totals, n_large * sizeof(GeurtsTotalsMetal), "totals");
          EnsureShared(dev, buf_scored, n_large * static_cast<size_t>(data.mtry) * sizeof(GeurtsSplitMetal), "scored");
        }

        @autoreleasepool {
          id<MTLCommandBuffer> cb = [queue commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          int64_t cb_work = 0;
          const auto flush_if_needed = [&](int64_t next_work) {
            if (cb_work > 0 && cb_work + next_work > kMaxRowWorkPerCB) {
              [enc endEncoding];
              CommitAndWait(cb, "geurts_level_chunk");
              cb = [queue commandBuffer];
              enc = [cb computeCommandEncoder];
              cb_work = 0;
            }
          };

          for (int sc = 0; sc < 3; ++sc) {
            const int32_t total_sc = static_cast<int32_t>(h_order[sc].size());
            if (total_sc == 0) continue;
            const NSUInteger team = (sc == 0) ? static_cast<NSUInteger>(kSmallTeam)
                                              : static_cast<NSUInteger>(kLargeTeam);

            int32_t done = 0;
            while (done < total_sc) {
              int32_t chunk = 0;
              int64_t chunk_rows = 0;
              int64_t chunk_work = 0;
              while (done + chunk < total_sc) {
                const int32_t nid = h_order[sc][static_cast<size_t>(done + chunk)];
                const int64_t nr = static_cast<int64_t>(nodes_ptr[nid].end - nodes_ptr[nid].start);
                // Each candidate performs 2 row passes (min/max + left sum), plus node sum + partition;
                // budget conservatively for constant-feature redraws too (up to min(n_features, 2 * mtry)).
                const int64_t est_cands =
                    deeper ? static_cast<int64_t>(std::min(input.n_features, std::max(data.mtry, 2 * data.mtry))) : 0;
                const int64_t w = nr * (2 * est_cands + 3);
                if (chunk > 0 && chunk_work + w > kMaxRowWorkPerCB) break;
                chunk_rows += nr;
                chunk_work += w;
                ++chunk;
              }
              flush_if_needed(chunk_work);

              GeurtsParamsMetal p_sc = base_p;
              p_sc.can_go_deeper = deeper;
              p_sc.n_order = chunk;
              p_sc.order_base = order_off[sc] + done;

              const bool use_scored = (sc == 2 && deeper != 0);
              if (use_scored) {
                // Step 1: Sum each large node ONCE (instead of mtry + 1 times).
                [enc setComputePipelineState:pso_sum];
                [enc setBuffer:buf_y offset:0 atIndex:0];
                [enc setBuffer:buf_q_target offset:0 atIndex:1];
                [enc setBuffer:buf_q_rest offset:0 atIndex:2];
                [enc setBuffer:buf_cls offset:0 atIndex:3];
                [enc setBuffer:buf_q_weight offset:0 atIndex:4];
                [enc setBuffer:buf_inbag offset:0 atIndex:5];
                [enc setBuffer:buf_rows offset:0 atIndex:6];
                [enc setBuffer:buf_nodes offset:0 atIndex:7];
                [enc setBuffer:buf_order offset:0 atIndex:8];
                [enc setBuffer:buf_totals offset:0 atIndex:9];
                [enc setBuffer:(is_reg ? buf_dummy : buf_out_cls) offset:0 atIndex:10];
                [enc setBytes:&p_sc length:sizeof(p_sc) atIndex:11];
                [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(chunk), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(kLargeTeam, 1, 1)];
                cb_work += chunk_rows;

                // Step 2: Score mtry candidates in bounded sub-batches so even a single huge node
                // (e.g., 1M rows x 300 features) stays strictly within kMaxRowWorkPerCB per CB!
                const int32_t max_cands_per_cb = static_cast<int32_t>(std::max<int64_t>(
                    1, std::min<int64_t>(data.mtry, kMaxRowWorkPerCB / std::max<int64_t>(1, 2 * chunk_rows))));
                for (int32_t c0 = 0; c0 < data.mtry; c0 += max_cands_per_cb) {
                  const int32_t c_cnt = std::min(max_cands_per_cb, data.mtry - c0);
                  const int64_t sub_work = 2 * chunk_rows * static_cast<int64_t>(c_cnt);
                  flush_if_needed(sub_work);
                  p_sc.cand_start = c0;
                  p_sc.cand_count = c_cnt;
                  const NSUInteger blocks = static_cast<NSUInteger>(chunk) * static_cast<NSUInteger>(c_cnt);
                  [enc setComputePipelineState:pso_cand];
                  [enc setBuffer:buf_bins offset:0 atIndex:0];
                  [enc setBuffer:buf_val_off offset:0 atIndex:1];
                  [enc setBuffer:buf_bin_lo offset:0 atIndex:2];
                  [enc setBuffer:buf_bin_hi offset:0 atIndex:3];
                  [enc setBuffer:buf_q_target offset:0 atIndex:4];
                  [enc setBuffer:buf_cls offset:0 atIndex:5];
                  [enc setBuffer:buf_q_weight offset:0 atIndex:6];
                  [enc setBuffer:buf_inbag offset:0 atIndex:7];
                  [enc setBuffer:buf_rows offset:0 atIndex:8];
                  [enc setBuffer:buf_nodes offset:0 atIndex:9];
                  [enc setBuffer:buf_order offset:0 atIndex:10];
                  [enc setBuffer:buf_totals offset:0 atIndex:11];
                  [enc setBuffer:(is_reg ? buf_dummy : buf_out_cls) offset:0 atIndex:12];
                  [enc setBuffer:buf_scored offset:0 atIndex:13];
                  [enc setBytes:&p_sc length:sizeof(p_sc) atIndex:14];
                  [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
                  [enc dispatchThreadgroups:MTLSizeMake(blocks, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(kLargeTeam, 1, 1)];
                  cb_work += sub_work;
                }
                flush_if_needed(2 * chunk_rows);
              }

              p_sc.has_scored = use_scored ? 1 : 0;
              p_sc.cand_start = 0;
              p_sc.cand_count = data.mtry;
              [enc setComputePipelineState:pso_node];
              [enc setBuffer:buf_bins offset:0 atIndex:0];
              [enc setBuffer:buf_val_off offset:0 atIndex:1];
              [enc setBuffer:buf_bin_lo offset:0 atIndex:2];
              [enc setBuffer:buf_bin_hi offset:0 atIndex:3];
              [enc setBuffer:buf_y offset:0 atIndex:4];
              [enc setBuffer:buf_q_target offset:0 atIndex:5];
              [enc setBuffer:buf_q_rest offset:0 atIndex:6];
              [enc setBuffer:buf_cls offset:0 atIndex:7];
              [enc setBuffer:buf_q_weight offset:0 atIndex:8];
              [enc setBuffer:buf_inbag offset:0 atIndex:9];
              [enc setBuffer:buf_rows offset:0 atIndex:10];
              [enc setBuffer:buf_rows_tmp offset:0 atIndex:11];
              [enc setBuffer:buf_nodes offset:0 atIndex:12];
              [enc setBuffer:buf_order offset:0 atIndex:13];
              [enc setBuffer:(use_scored ? buf_totals : buf_dummy) offset:0 atIndex:14];
              [enc setBuffer:(use_scored ? buf_scored : buf_dummy) offset:0 atIndex:15];
              [enc setBuffer:buf_out offset:0 atIndex:16];
              [enc setBuffer:(is_reg ? buf_dummy : buf_out_cls) offset:0 atIndex:17];
              [enc setBytes:&p_sc length:sizeof(p_sc) atIndex:18];
              [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
              [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(chunk), 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(team, 1, 1)];

              cb_work += use_scored ? (2 * chunk_rows) : chunk_work;
              done += chunk;
            }
          }

          [enc endEncoding];
          CommitAndWait(cb, "geurts_level");
        }

        const GeurtsNodeOutMetal* h_out = reinterpret_cast<const GeurtsNodeOutMetal*>(buf_out.contents);
        const int64_t* h_cls = is_reg ? nullptr : reinterpret_cast<const int64_t*>(buf_out_cls.contents);

        #pragma omp parallel for num_threads(data.n_threads) schedule(dynamic, 1)
        for (int32_t s = 0; s < slots; ++s) {
          RangerTree* tree = &model->trees[t0 + s];
          next[s].clear();
          for (size_t i = 0; i < level[s].size(); ++i) {
            const Pending& p = level[s][i];
            const GeurtsNodeOutMetal& o = h_out[level_offset[s] + i];
            const size_t id = static_cast<size_t>(p.id);
            tree->leaf_count[id] = o.draws;
            if (is_reg) {
              const double val = BitsToDouble(o.value_bits);
              tree->node_values[id] = (o.pure != 0) ? val : (data.y_mean + data.y_scale * val);
            } else {
              const int64_t* c = h_cls + (level_offset[s] + i) * n_classes;
              for (size_t k = 0; k < n_classes; ++k) {
                tree->node_values[id * n_classes + k] =
                    static_cast<double>(c[k]) / static_cast<double>(o.weight);
              }
            }
            if (track_gains) {
              gains[static_cast<size_t>(s)].resize(tree->left_child.size(), 0.0);
              gains[static_cast<size_t>(s)][id] = BitsToDouble(o.gain_bits);
            }
            if (o.feature < 0) continue;
            const int32_t left = add_node(tree);
            const int32_t right = add_node(tree);
            tree->left_child[id] = left;
            tree->right_child[id] = right;
            tree->split_feature[id] = o.feature;
            tree->split_bin[id] = o.bin;
            tree->split_threshold[id] = BitsToDouble(o.threshold_bits);
            tree->default_left[id] = o.missing_left;
            next[s].push_back(Pending{
                GeurtsNodeMetal{GeurtsChildKey(p.dev.key, false), p.dev.min_weight, s, p.dev.start, o.mid, 0}, left});
            next[s].push_back(Pending{
                GeurtsNodeMetal{GeurtsChildKey(p.dev.key, true), p.dev.min_weight, s, o.mid, p.dev.end, 0}, right});
          }
          level[s].swap(next[s]);
        }
      }

      // Add gains depth-first per batch and immediately release per-node gain storage.
      if (track_gains) {
        #pragma omp parallel for num_threads(data.n_threads) schedule(dynamic, 1)
        for (int32_t s = 0; s < slots; ++s) {
          const int32_t t = t0 + s;
          const RangerTree& tree = model->trees[t];
          std::vector<int32_t> stack(1, 0);
          while (!stack.empty()) {
            const int32_t id = stack.back();
            stack.pop_back();
            if (tree.left_child[id] < 0) continue;
            importance[t][tree.split_feature[id]] += gains[static_cast<size_t>(s)][id];
            stack.push_back(tree.right_child[id]);
            stack.push_back(tree.left_child[id]);
          }
          std::vector<double>().swap(gains[static_cast<size_t>(s)]);
        }
      }
    }

    FinishGeurtsModel(input, params, data, importance, std::move(inbag_all), model.get());
  }
  return model;
}

bool MetalGeurtsVerifySoftFP64(const std::vector<double>& a,
                               const std::vector<double>& b,
                               const std::vector<float>& f,
                               const std::vector<int64_t>& iv,
                               size_t* out_first_bad_idx,
                               int* out_first_bad_op) {
  if (!metal::HasMetalDevice()) return true;
  const size_t n = a.size();
  auto& ctx = metal::MetalContext::Instance();
  id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
  id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
  id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)ctx.GetOrCreatePipeline(
      kGeurtsMetalLibKey, kGeurtsMetalMSL, "geurts_test_soft_f64", metal::MetalMathMode::kSafe);
  if (dev == nil || queue == nil || pso == nil) {
    return false;
  }

  @autoreleasepool {
    id<MTLBuffer> buf_a = UploadShared(dev, a.data(), n * sizeof(double), "test_a");
    id<MTLBuffer> buf_b = UploadShared(dev, b.data(), n * sizeof(double), "test_b");
    id<MTLBuffer> buf_f = UploadShared(dev, f.data(), n * sizeof(float), "test_f");
    id<MTLBuffer> buf_iv = UploadShared(dev, iv.data(), n * sizeof(int64_t), "test_iv");
    id<MTLBuffer> buf_out = AllocShared(dev, n * 8 * sizeof(uint64_t), "test_out");
    const uint32_t n32 = static_cast<uint32_t>(n);

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:buf_a offset:0 atIndex:0];
    [enc setBuffer:buf_b offset:0 atIndex:1];
    [enc setBuffer:buf_f offset:0 atIndex:2];
    [enc setBuffer:buf_iv offset:0 atIndex:3];
    [enc setBuffer:buf_out offset:0 atIndex:4];
    [enc setBytes:&n32 length:sizeof(n32) atIndex:5];
    const NSUInteger tg = 256;
    [enc dispatchThreadgroups:MTLSizeMake((n + tg - 1) / tg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    CommitAndWait(cb, "geurts_test_soft_f64");

    const uint64_t* got = reinterpret_cast<const uint64_t*>(buf_out.contents);
    auto match = [](uint64_t x, uint64_t y) {
      const bool xn = (x & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL;
      const bool yn = (y & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL;
      if (xn && yn) return true;
      return x == y;
    };
    for (size_t i = 0; i < n; ++i) {
      const uint64_t exp[8] = {
          DoubleToBits(a[i] + b[i]),
          DoubleToBits(a[i] - b[i]),
          DoubleToBits(a[i] * b[i]),
          DoubleToBits(a[i] / b[i]),
          DoubleToBits(static_cast<double>(f[i])),
          DoubleToBits(static_cast<double>(iv[i])),
          (a[i] < b[i]) ? 1ULL : 0ULL,
          (a[i] <= b[i]) ? 1ULL : 0ULL,
      };
      for (int op = 0; op < 8; ++op) {
        if (!match(got[i * 8 + op], exp[op])) {
          if (out_first_bad_idx) *out_first_bad_idx = i;
          if (out_first_bad_op) *out_first_bad_op = op;
          return false;
        }
      }
    }
  }
  return true;
}

}  // namespace ranger_detail
}  // namespace Falcata

#endif  // USE_METAL
