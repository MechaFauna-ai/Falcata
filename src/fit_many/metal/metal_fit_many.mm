/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_METAL

#include <Falcata/fit_many.h>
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
#include <utility>
#include <vector>

#include "../../metal/metal_context.hpp"
#include "../fit_many_math.hpp"

namespace Falcata {

namespace {

inline uint8_t LookupBinHost(double val, const double* bounds, int32_t n_bounds) {
  if (!std::isfinite(val)) return kFitManyMissingBin;
  if (n_bounds <= 0) return 0u;
  int32_t lo = 0;
  int32_t hi = n_bounds;
  while (lo < hi) {
    const int32_t mid = lo + ((hi - lo) >> 1);
    if (val <= bounds[mid]) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  return static_cast<uint8_t>(lo);
}

struct alignas(8) DDHost {
  float x;
  float y;
};
static_assert(sizeof(DDHost) == 8, "DDHost must match MSL float2");

inline DDHost DoubleToDD(double v) {
  if (!std::isfinite(v)) {
    return DDHost{static_cast<float>(v), 0.0f};
  }
  const float hi = static_cast<float>(v);
  const float lo = static_cast<float>(v - static_cast<double>(hi));
  return DDHost{hi, lo};
}

inline double DDToDouble(DDHost d) {
  return static_cast<double>(d.x) + static_cast<double>(d.y);
}

struct alignas(8) SlotMetaDev {
  int32_t model_idx;
  int32_t task;
  uint32_t seed;
  uint32_t perm_seed;
  int32_t mask_start;
  int32_t n_avail;
  int32_t mtry;
  int32_t exclude_feat;
  int32_t tree_id;
  int32_t done;
  int32_t active_this_round;
  int32_t pad0;
  DDHost base_score;
  DDHost oob_imp_sum;
};
static_assert(sizeof(SlotMetaDev) == 64, "SlotMetaDev layout mismatch");

struct alignas(8) FMCandSplitDev {
  DDHost gain;
  DDHost left_g;
  DDHost left_h;
  int32_t feat_out;
  int32_t left_cnt;
  uint32_t bin_thr;
  uint32_t default_left;
};
static_assert(sizeof(FMCandSplitDev) == 40, "FMCandSplitDev layout mismatch");

struct alignas(8) FMKernelParams {
  int32_t n_rows;
  int32_t n_features;
  int32_t n_feat_out;
  int32_t feistel_bits;
  int32_t learner_type;
  int32_t n_estimators;
  int32_t max_depth;
  int32_t heap_size;
  int32_t min_child_samples;
  int32_t bootstrap;
  int32_t es_win;
  int32_t has_weights;
  int32_t use_csr_mask;
  int32_t has_feat_weights;
  int32_t track_oob;
  int32_t track_rf_train;
  int32_t n_test;
  int32_t max_mtry;
  int32_t num_slots;
  int32_t lvl_start;
  int32_t n_lvl_nodes;
  int32_t max_lvl_nodes;
  int32_t k_sub;
  int32_t subsample_all;
  DDHost poisson_L;
  DDHost learning_rate;
  DDHost reg_lambda;
  DDHost min_split_gain;
};
static_assert(sizeof(FMKernelParams) == 128, "FMKernelParams layout mismatch");

static const char* const kFitManyMetalShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint kFitManyMissingBin = 255u;
constant int kFitManyLearnerGBDT = 0;
constant int kFitManyLearnerExtraTrees = 2;
constant int kFitManyTaskBinary = 1;

typedef float2 dd;

// Double-double (float2) exact arithmetic under MTLMathModeSafe.
inline dd dd_from_f(float a) { return dd(a, 0.0f); }

inline dd dd_two_sum(float a, float b) {
  float s = a + b;
  float bb = s - a;
  float e = (a - (s - bb)) + (b - bb);
  return dd(s, e);
}

inline dd dd_quick_two_sum(float a, float b) {
  float s = a + b;
  float e = b - (s - a);
  return dd(s, e);
}

inline dd dd_add(dd a, dd b) {
  dd s = dd_two_sum(a.x, b.x);
  float t = a.y + b.y;
  s.y += t;
  return dd_quick_two_sum(s.x, s.y);
}

inline dd dd_sub(dd a, dd b) {
  return dd_add(a, dd(-b.x, -b.y));
}

inline dd dd_two_prod(float a, float b) {
  float p = a * b;
  float e = fma(a, b, -p);
  return dd(p, e);
}

inline dd dd_mul(dd a, dd b) {
  dd p = dd_two_prod(a.x, b.x);
  p.y += fma(a.x, b.y, a.y * b.x);
  return dd_quick_two_sum(p.x, p.y);
}

inline dd dd_div(dd a, dd b) {
  float q1 = a.x / b.x;
  dd r = dd_sub(a, dd_mul(dd_from_f(q1), b));
  float q2 = r.x / b.x;
  r = dd_sub(r, dd_mul(dd_from_f(q2), b));
  float q3 = r.x / b.x;
  dd s = dd_quick_two_sum(q1, q2);
  return dd_add(s, dd_from_f(q3));
}

inline int dd_cmp(dd a, dd b) {
  if (a.x < b.x) return -1;
  if (a.x > b.x) return 1;
  if (a.y < b.y) return -1;
  if (a.y > b.y) return 1;
  return 0;
}

inline bool dd_gt(dd a, dd b) { return dd_cmp(a, b) > 0; }
inline bool dd_lt(dd a, dd b) { return dd_cmp(a, b) < 0; }
inline bool dd_le(dd a, dd b) { return dd_cmp(a, b) <= 0; }
inline bool dd_eq(dd a, dd b) { return (a.x == b.x) && (a.y == b.y); }

inline dd dd_ldexp(dd a, int shift) {
  return dd(ldexp(a.x, shift), ldexp(a.y, shift));
}

inline dd dd_from_i64(long v) {
  if (v == 0l) return dd(0.0f, 0.0f);
  bool neg = (v < 0l);
  ulong u = neg ? (0ul - ulong(v)) : ulong(v);
  uint hi = uint(u >> 32);
  uint lo = uint(u & 0xFFFFFFFFUL);
  uint hi_top = hi >> 16;
  uint hi_bot = hi & 0xFFFFu;
  uint lo_top = lo >> 16;
  uint lo_bot = lo & 0xFFFFu;
  dd r = dd_add(dd_from_f(float(hi_top) * 281474976710656.0f),
                dd_from_f(float(hi_bot) * 4294967296.0f));
  r = dd_add(r, dd_from_f(float(lo_top) * 65536.0f));
  r = dd_add(r, dd_from_f(float(lo_bot)));
  return neg ? dd(-r.x, -r.y) : r;
}

inline long dd_to_i64_scaled(dd v, int shift) {
  if (v.x == 0.0f && v.y == 0.0f) return 0l;
  float sx = ldexp(v.x, shift);
  float sy = ldexp(v.y, shift);
  float rx = rint(sx);
  float rem = (sx - rx) + sy;
  return long(rx) + long(rint(rem));
}

// High-accuracy double-double exp(x) for x in [-88, 88].
inline dd dd_exp(dd x) {
  if (x.x > 88.0f) return dd(1e38f, 0.0f);
  if (x.x < -88.0f) return dd(0.0f, 0.0f);
  const float inv_ln2 = 1.4426950408889634f;
  const dd ln2 = dd(0.693147182464599609375f, -1.904654299957768e-09f);
  float kf = rint(x.x * inv_ln2);
  int k = int(kf);
  dd r = dd_sub(x, dd_mul(dd_from_f(kf), ln2));
  // Exact double-double reciprocal factorials 1/n! for full 48-bit accuracy.
  const dd inv3  = dd(0.1666666716337204f, -4.967053879300753e-09f);
  const dd inv4  = dd(0.0416666679084301f, -1.2417634698251883e-09f);
  const dd inv5  = dd(0.008333333767950535f, -4.346172017254079e-10f);
  const dd inv6  = dd(0.0013888889225199819f, -3.363109293933725e-11f);
  const dd inv7  = dd(0.00019841270113829523f, -2.725596678930417e-12f);
  const dd inv8  = dd(2.4801587642286904e-05f, -3.406995848663021e-13f);
  dd acc = dd_from_f(1.0f / 39916800.0f);
  acc = dd_add(dd_mul(acc, r), dd_from_f(1.0f / 3628800.0f));
  acc = dd_add(dd_mul(acc, r), dd_from_f(1.0f / 362880.0f));
  acc = dd_add(dd_mul(acc, r), inv8);
  acc = dd_add(dd_mul(acc, r), inv7);
  acc = dd_add(dd_mul(acc, r), inv6);
  acc = dd_add(dd_mul(acc, r), inv5);
  acc = dd_add(dd_mul(acc, r), inv4);
  acc = dd_add(dd_mul(acc, r), inv3);
  acc = dd_add(dd_mul(acc, r), dd_from_f(0.5f));
  acc = dd_add(dd_mul(acc, r), dd_from_f(1.0f));
  acc = dd_add(dd_mul(acc, r), dd_from_f(1.0f));
  return dd_ldexp(acc, k);
}

// High-accuracy double-double log(x) for x > 0.
inline dd dd_log(dd x) {
  const dd ln2 = dd(0.693147182464599609375f, -1.904654299957768e-09f);
  int e = 0;
  float mx = frexp(x.x, e);
  dd m = dd(mx, ldexp(x.y, -e));
  if (m.x < 0.70710678f) {
    m = dd_ldexp(m, 1);
    e -= 1;
  }
  dd u = dd_div(dd_sub(m, dd_from_f(1.0f)), dd_add(m, dd_from_f(1.0f)));
  dd u2 = dd_mul(u, u);
  // 2 * u * sum_{k=0..7} u^(2k) / (2k+1) with exact double-double odd reciprocals.
  const dd inv_15 = dd(0.06666667014360428f, -3.47693762670076e-09f);
  const dd inv_13 = dd(0.07692307978868484f, -2.8656079731348427e-09f);
  const dd inv_11 = dd(0.09090909361839294f, -2.709302115988521e-09f);
  const dd inv_9  = dd(0.1111111119389534f, -8.278422947149977e-10f);
  const dd inv_7  = dd(0.1428571492433548f, -6.38621200366174e-09f);
  const dd inv_5  = dd(0.20000000298023224f, -2.9802322831784522e-09f);
  const dd inv_3  = dd(0.3333333432674408f, -9.934107758624577e-09f);
  dd p = inv_15;
  p = dd_add(dd_mul(p, u2), inv_13);
  p = dd_add(dd_mul(p, u2), inv_11);
  p = dd_add(dd_mul(p, u2), inv_9);
  p = dd_add(dd_mul(p, u2), inv_7);
  p = dd_add(dd_mul(p, u2), inv_5);
  p = dd_add(dd_mul(p, u2), inv_3);
  p = dd_add(dd_mul(p, u2), dd_from_f(1.0f));
  dd res = dd_mul(dd_ldexp(u, 1), p);
  return dd_add(res, dd_mul(dd_from_f(float(e)), ln2));
}

inline dd dd_log1p_nonneg(dd x) {
  if (x.x <= 0.0f) return dd(0.0f, 0.0f);
  if (x.x < 1e-3f) {
    dd x2 = dd_mul(x, x);
    dd t = dd_sub(x, dd_ldexp(x2, -1));
    dd x3 = dd_mul(x2, x);
    t = dd_add(t, dd_div(x3, dd_from_f(3.0f)));
    dd x4 = dd_mul(x3, x);
    t = dd_sub(t, dd_ldexp(x4, -2));
    return t;
  }
  return dd_log(dd_add(dd_from_f(1.0f), x));
}

inline dd dd_sigmoid(dd x) {
  if (x.x >= 0.0f) {
    dd e = dd_exp(dd(-x.x, -x.y));
    return dd_div(dd_from_f(1.0f), dd_add(dd_from_f(1.0f), e));
  }
  dd e = dd_exp(x);
  return dd_div(e, dd_add(dd_from_f(1.0f), e));
}

inline dd dd_binary_logloss_point(dd raw_score, dd y) {
  dd y_s = dd_mul(y, raw_score);
  if (raw_score.x >= 0.0f) {
    dd sp = dd_add(raw_score, dd_log1p_nonneg(dd_exp(dd(-raw_score.x, -raw_score.y))));
    return dd_sub(sp, y_s);
  }
  dd sp = dd_log1p_nonneg(dd_exp(raw_score));
  return dd_sub(sp, y_s);
}

// Lock-free exact 64-bit signed fixed-point atomic add in threadgroup memory.
inline void tg_atomic_add_i64(threadgroup atomic_uint* lo,
                              threadgroup atomic_uint* hi,
                              long val) {
  ulong u = ulong(val);
  uint vlo = uint(u & 0xFFFFFFFFUL);
  uint vhi = uint(u >> 32);
  uint old_lo = atomic_fetch_add_explicit(lo, vlo, memory_order_relaxed);
  uint carry = (old_lo + vlo < old_lo) ? 1u : 0u;
  uint hi_add = vhi + carry;
  if (hi_add != 0u) {
    atomic_fetch_add_explicit(hi, hi_add, memory_order_relaxed);
  }
}

// Deterministic Philox4x32-10 matching fit_many_math.hpp bit-for-bit.
inline uint4 fm_philox4x32_10(uint c0, uint c1, uint c2, uint c3, uint k0, uint k1) {
  const uint kM0 = 0xD2511F53u;
  const uint kM1 = 0xCD9E8D57u;
  const uint kW0 = 0x9E3779B9u;
  const uint kW1 = 0xBB67AE85u;
  for (int r = 0; r < 10; ++r) {
    ulong p0 = ulong(kM0) * ulong(c0);
    ulong p1 = ulong(kM1) * ulong(c2);
    uint hi0 = uint(p0 >> 32);
    uint lo0 = uint(p0);
    uint hi1 = uint(p1 >> 32);
    uint lo1 = uint(p1);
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

inline ulong fm_splitmix64(ulong x) {
  x += 0x9E3779B97F4A7C15UL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9UL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBUL;
  return x ^ (x >> 31);
}

inline int fm_below(ulong key, int salt, int n) {
  ulong h = fm_splitmix64(key ^ (ulong(salt + 1) * 0x9FB21C651E98DF25UL));
  return int(((h >> 32) * ulong(n)) >> 32);
}

inline int fm_compute_feistel_bits(int n) {
  if (n <= 1) return 1;
  uint v = uint(n - 1);
  int bits = 0;
  while (v > 0u) {
    v >>= 1;
    ++bits;
  }
  return bits < 2 ? 2 : bits;
}

inline int fm_feistel_permute(int idx, int n, int total_bits, uint seed, uint tag) {
  if (n <= 1) return 0;
  ulong key = fm_splitmix64((ulong(seed) << 32) | ulong(tag));
  if (n <= 32) {
    int pos = idx + fm_below(key, idx, n - idx);
    for (int i = idx - 1; i >= 0; --i) {
      int j = i + fm_below(key, i, n - i);
      pos = (pos == i) ? j : ((pos == j) ? i : pos);
    }
    return pos;
  }
  int half_l = total_bits / 2;
  int half_r = total_bits - half_l;
  ulong mask_l = (1UL << half_l) - 1UL;
  ulong mask_r = (1UL << half_r) - 1UL;
  ulong x = ulong(idx);
  do {
    ulong l = x >> half_r;
    ulong r = x & mask_r;
    for (ulong round = 0UL; round < 12UL; round += 2UL) {
      l = (l ^ (fm_splitmix64(key + ((r << 4) | round)) >> 40)) & mask_l;
      r = (r ^ (fm_splitmix64(key + ((l << 4) | (round + 1UL))) >> 40)) & mask_r;
    }
    x = (l << half_r) | r;
  } while (x >= ulong(n));
  return int((x + ulong(fm_below(key, 0, n))) % ulong(n));
}

inline uchar fm_sample_row_mult(int row, int n_rows, int feistel_bits,
                                int k_sub, int subsample_all, dd poisson_L, int bootstrap,
                                uint model_seed, int tree_id) {
  if (bootstrap != 0) {
    // Exact double-double decomposition of 1.0 / 4294967297.0
    const dd inv_denom = dd(2.3283064365386963e-10f, -5.421010862427522e-20f);
    dd prod = dd_from_f(1.0f);
    uchar k = 0u;
    for (uint ctr = 0u; ctr < 4u; ++ctr) {
      uint4 u = fm_philox4x32_10(uint(row), uint(tree_id), ctr, 0xB00757A9u, model_seed, 0x517CC1B7u);
      uint vals[4] = {u.x, u.y, u.z, u.w};
      for (int j = 0; j < 4; ++j) {
        dd v_plus1 = dd_add(dd_from_i64(long(vals[j])), dd_from_f(1.0f));
        dd uv = dd_mul(v_plus1, inv_denom);
        prod = dd_mul(prod, uv);
        if (dd_le(prod, poisson_L)) {
          return k;
        }
        if (k < 254u) {
          ++k;
        }
      }
    }
    return k;
  }
  if (subsample_all != 0 || k_sub >= n_rows) {
    return 1u;
  }
  int p = fm_feistel_permute(row, n_rows, feistel_bits, model_seed,
                             uint(tree_id) * 2654435761u + 0x50B5A11u);
  return (p < k_sub) ? 1u : 0u;
}

inline int fm_sample_node_feature_slot(int cand_k, int n_avail, int mtry,
                                       uint model_seed, int tree_id, int node_id) {
  if (mtry >= n_avail) return cand_k;
  int bits = fm_compute_feistel_bits(n_avail);
  uint tag = (uint(tree_id) * 0x9E3779B1u) ^ (uint(node_id) * 0x85EBCA77u) ^ 0xF3A71234u;
  return fm_feistel_permute(cand_k, n_avail, bits, model_seed, tag);
}

inline dd fm_weighted_feat_key(int feat_out, dd weight,
                               uint model_seed, int tree_id, int node_id) {
  if (!(weight.x > 0.0f || (weight.x == 0.0f && weight.y > 0.0f))) {
    return dd(1e38f, 0.0f);
  }
  uint4 u4 = fm_philox4x32_10(uint(feat_out), uint(tree_id), uint(node_id),
                              0x1AF5EED0u, model_seed, 0x9E3779B9u);
  dd num = dd_add(dd_from_i64(long(u4.x)), dd_from_f(0.5f));
  dd u = dd_ldexp(num, -32);
  dd neg_log_u = dd(-dd_log(u).x, -dd_log(u).y);
  return dd_div(neg_log_u, weight);
}

inline dd fm_leaf_score(dd sum_g, dd sum_h, dd reg_lambda) {
  dd denom = dd_add(sum_h, reg_lambda);
  if (!(denom.x > 1e-12f)) return dd(0.0f, 0.0f);
  float ag = fabs(sum_g.x);
  if (ag > 1e15f || (ag > 0.0f && ag < 1e-15f)) {
    int e = 0;
    (void)frexp(ag, e);
    dd gs = dd_ldexp(sum_g, -e);
    dd q = dd_div(dd_mul(gs, gs), denom);
    return dd_ldexp(q, 2 * e);
  }
  return dd_div(dd_mul(sum_g, sum_g), denom);
}

struct SlotMetaDev {
  int model_idx;
  int task;
  uint seed;
  uint perm_seed;
  int mask_start;
  int n_avail;
  int mtry;
  int exclude_feat;
  int tree_id;
  int done;
  int active_this_round;
  int pad0;
  dd base_score;
  dd oob_imp_sum;
};

struct FMCandSplitDev {
  dd gain;
  dd left_g;
  dd left_h;
  int feat_out;
  int left_cnt;
  uint bin_thr;
  uint default_left;
};

struct FMKernelParams {
  int n_rows;
  int n_features;
  int n_feat_out;
  int feistel_bits;
  int learner_type;
  int n_estimators;
  int max_depth;
  int heap_size;
  int min_child_samples;
  int bootstrap;
  int es_win;
  int has_weights;
  int use_csr_mask;
  int has_feat_weights;
  int track_oob;
  int track_rf_train;
  int n_test;
  int max_mtry;
  int num_slots;
  int lvl_start;
  int n_lvl_nodes;
  int max_lvl_nodes;
  int k_sub;
  int subsample_all;
  dd poisson_L;
  dd learning_rate;
  dd reg_lambda;
  dd min_split_gain;
};

inline int compute_fixed_point_shift(float max_abs, int n_rows) {
  float bound = max_abs * float(n_rows > 0 ? n_rows : 1);
  if (!(bound > 1e-30f)) {
    return 0;
  }
  int exp2_val = 0;
  (void)frexp(bound, exp2_val);
  // Keep sum within [-2^54, 2^54] (9 bits headroom in signed int64) and ldexp safe in float32.
  int shift = 54 - exp2_val;
  if (shift > 100) shift = 100;
  if (shift < -100) shift = -100;
  return shift;
}

kernel void fm_init_tree_and_grads(
    device const SlotMetaDev* slots [[buffer(0)]],
    device const float* d_slot_y [[buffer(1)]],
    device const float* d_slot_w [[buffer(2)]],
    device const dd* d_pred [[buffer(3)]],
    device dd* d_grad [[buffer(4)]],
    device dd* d_hess [[buffer(5)]],
    device uchar* d_inbag [[buffer(6)]],
    device int* d_node_id [[buffer(7)]],
    device dd* d_node_g [[buffer(8)]],
    device dd* d_node_h [[buffer(9)]],
    device int* d_node_cnt [[buffer(10)]],
    device int* d_node_feat [[buffer(11)]],
    device dd* d_node_val [[buffer(12)]],
    device int* d_slot_shift_g [[buffer(13)]],
    device int* d_slot_shift_h [[buffer(14)]],
    device uchar* d_node_thr [[buffer(15)]],
    device uchar* d_node_def_left [[buffer(16)]],
    device dd* d_oob_ring [[buffer(17)]],
    constant FMKernelParams& kp [[buffer(18)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
  const int s = int(tg_id);
  const SlotMetaDev meta = slots[s];
  if (meta.done != 0) return;

  const ulong h_off = ulong(s) * ulong(kp.heap_size);
  for (int nid = int(tid); nid < kp.heap_size; nid += int(tg_size)) {
    d_node_g[h_off + ulong(nid)] = dd(0.0f, 0.0f);
    d_node_h[h_off + ulong(nid)] = dd(0.0f, 0.0f);
    d_node_cnt[h_off + ulong(nid)] = 0;
    d_node_feat[h_off + ulong(nid)] = -1;
    d_node_val[h_off + ulong(nid)] = dd(0.0f, 0.0f);
    d_node_thr[h_off + ulong(nid)] = 0u;
    d_node_def_left[h_off + ulong(nid)] = 1u;
  }
  if (meta.tree_id == 0 && kp.es_win > 0) {
    const ulong ring_off = ulong(s) * ulong(kp.es_win);
    for (int i = int(tid); i < kp.es_win; i += int(tg_size)) {
      d_oob_ring[ring_off + ulong(i)] = dd(0.0f, 0.0f);
    }
  }

  const ulong r_off = ulong(s) * ulong(kp.n_rows);
  device const float* y_s = d_slot_y + r_off;
  device const dd* pred_s = d_pred + r_off;
  device dd* grad_s = d_grad + r_off;
  device dd* hess_s = d_hess + r_off;
  device uchar* inbag_s = d_inbag + r_off;
  device int* nid_s = d_node_id + r_off;

  const bool is_gbdt = (kp.learner_type == kFitManyLearnerGBDT);
  dd t_g = dd(0.0f, 0.0f);
  dd t_h = dd(0.0f, 0.0f);
  float t_max_g = 0.0f;
  float t_max_h = 0.0f;
  int t_cnt = 0;

  for (int r = int(tid); r < kp.n_rows; r += int(tg_size)) {
    float bwf = (kp.has_weights != 0) ? d_slot_w[r_off + ulong(r)] : 1.0f;
    float yf = y_s[r];
    bool valid_row = (bwf > 0.0f) && isfinite(yf);
    uchar mult = valid_row
                     ? fm_sample_row_mult(r, kp.n_rows, kp.feistel_bits, kp.k_sub, kp.subsample_all,
                                          kp.poisson_L, kp.bootstrap, meta.seed, meta.tree_id)
                     : 0u;
    inbag_s[r] = mult;
    nid_s[r] = 0;
    if (mult > 0u) {
      dd w_eff = dd_mul(dd_from_f(bwf), dd_from_f(float(mult)));
      dd yv = dd_from_f(yf);
      dd g = dd(0.0f, 0.0f);
      dd h = dd(0.0f, 0.0f);
      if (is_gbdt) {
        if (meta.task == kFitManyTaskBinary) {
          dd p = dd_sigmoid(pred_s[r]);
          g = dd_mul(dd_sub(p, yv), w_eff);
          dd hh = dd_mul(p, dd_sub(dd_from_f(1.0f), p));
          dd hmin = dd_from_f(1e-12f);
          h = dd_mul(dd_gt(hh, hmin) ? hh : hmin, w_eff);
        } else {
          g = dd_mul(dd_sub(pred_s[r], yv), w_eff);
          h = w_eff;
        }
      } else {
        g = dd_mul(dd(-yv.x, -yv.y), w_eff);
        h = w_eff;
      }
      grad_s[r] = g;
      hess_s[r] = h;
      t_g = dd_add(t_g, g);
      t_h = dd_add(t_h, h);
      float ag = fabs(g.x);
      float ah = fabs(h.x);
      if (ag > t_max_g) t_max_g = ag;
      if (ah > t_max_h) t_max_h = ah;
      t_cnt += int(mult);
    } else {
      grad_s[r] = dd(0.0f, 0.0f);
      hess_s[r] = dd(0.0f, 0.0f);
    }
  }

  threadgroup dd s_g[256];
  threadgroup dd s_h[256];
  threadgroup float s_mg[256];
  threadgroup float s_mh[256];
  threadgroup int s_c[256];
  s_g[tid] = t_g;
  s_h[tid] = t_h;
  s_mg[tid] = t_max_g;
  s_mh[tid] = t_max_h;
  s_c[tid] = t_cnt;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint stride = tg_size >> 1; stride > 0u; stride >>= 1) {
    if (tid < stride) {
      s_g[tid] = dd_add(s_g[tid], s_g[tid + stride]);
      s_h[tid] = dd_add(s_h[tid], s_h[tid + stride]);
      if (s_mg[tid + stride] > s_mg[tid]) s_mg[tid] = s_mg[tid + stride];
      if (s_mh[tid + stride] > s_mh[tid]) s_mh[tid] = s_mh[tid + stride];
      s_c[tid] += s_c[tid + stride];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    d_node_g[h_off] = s_g[0];
    d_node_h[h_off] = s_h[0];
    d_node_cnt[h_off] = s_c[0];
    d_slot_shift_g[s] = compute_fixed_point_shift(s_mg[0], kp.n_rows);
    d_slot_shift_h[s] = compute_fixed_point_shift(s_mh[0], kp.n_rows);
  }
  threadgroup_barrier(mem_flags::mem_device);
  const int shift_g = d_slot_shift_g[s];
  const int shift_h = d_slot_shift_h[s];
  device long* qgrad_s = reinterpret_cast<device long*>(grad_s);
  device long* qhess_s = reinterpret_cast<device long*>(hess_s);
  for (int r = int(tid); r < kp.n_rows; r += int(tg_size)) {
    if (inbag_s[r] > 0u) {
      qgrad_s[r] = dd_to_i64_scaled(grad_s[r], shift_g);
      qhess_s[r] = dd_to_i64_scaled(hess_s[r], shift_h);
    } else {
      qgrad_s[r] = 0l;
      qhess_s[r] = 0l;
    }
  }
}

kernel void fm_select_weighted_feats(
    device const SlotMetaDev* slots [[buffer(0)]],
    device const int* d_mask_indices [[buffer(1)]],
    device const dd* d_feature_weights [[buffer(2)]],
    device const dd* d_node_h [[buffer(3)]],
    device const int* d_node_cnt [[buffer(4)]],
    device int* d_sampled_feats [[buffer(5)]],
    constant FMKernelParams& kp [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]) {
  const uint tid = tid2.x;
  const uint tg_size = tg_size2.x;
  const int local_n = int(tg_id.x);
  const int s = int(tg_id.y);
  const int base_out = (s * kp.n_lvl_nodes + local_n) * kp.max_mtry;
  const SlotMetaDev meta = slots[s];
  const int nid = kp.lvl_start + local_n;
  const ulong h_off = ulong(s) * ulong(kp.heap_size) + ulong(nid);

  if (meta.done != 0 || d_node_cnt[h_off] < 2 * kp.min_child_samples || !(d_node_h[h_off].x > 1e-12f)) {
    for (int k = int(tid); k < kp.max_mtry; k += int(tg_size)) {
      d_sampled_feats[base_out + k] = -1;
    }
    return;
  }

  // Fast O(n_avail) path when all available features are requested: compact all positive-weight features once.
  if (meta.mtry >= meta.n_avail) {
    threadgroup atomic_uint tg_cnt;
    if (tid == 0u) {
      atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int ai = int(tid); ai < meta.n_avail; ai += int(tg_size)) {
      int feat_idx = (kp.use_csr_mask != 0)
                         ? d_mask_indices[meta.mask_start + ai]
                         : ((meta.exclude_feat >= 0 && ai >= meta.exclude_feat) ? (ai + 1) : ai);
      dd w = (feat_idx >= 0 && feat_idx < kp.n_feat_out) ? d_feature_weights[feat_idx] : dd(0.0f, 0.0f);
      if (w.x > 0.0f || (w.x == 0.0f && w.y > 0.0f)) {
        uint pos = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed);
        if (int(pos) < kp.max_mtry) {
          d_sampled_feats[base_out + int(pos)] = feat_idx;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int total_pos = int(atomic_load_explicit(&tg_cnt, memory_order_relaxed));
    for (int k = total_pos + int(tid); k < kp.max_mtry; k += int(tg_size)) {
      d_sampled_feats[base_out + k] = -1;
    }
    return;
  }

  threadgroup dd s_min_k[256];
  threadgroup int s_min_f[256];
  threadgroup dd s_prev_k;
  threadgroup int s_prev_f;
  // Cache precomputed keys in threadgroup memory for up to 1024 available features (12 KB) to avoid
  // recomputing Philox + dd_log + dd_div across mtry iterations.
  threadgroup dd tg_keys[1024];
  threadgroup int tg_feats[1024];
  const bool use_key_cache = (meta.n_avail <= 1024);
  if (use_key_cache) {
    for (int ai = int(tid); ai < meta.n_avail; ai += int(tg_size)) {
      int feat_idx = (kp.use_csr_mask != 0)
                         ? d_mask_indices[meta.mask_start + ai]
                         : ((meta.exclude_feat >= 0 && ai >= meta.exclude_feat) ? (ai + 1) : ai);
      dd w = (feat_idx >= 0 && feat_idx < kp.n_feat_out) ? d_feature_weights[feat_idx] : dd(0.0f, 0.0f);
      if (w.x > 0.0f || (w.x == 0.0f && w.y > 0.0f)) {
        tg_keys[ai] = fm_weighted_feat_key(feat_idx, w, meta.seed, meta.tree_id, nid);
        tg_feats[ai] = feat_idx;
      } else {
        tg_keys[ai] = dd(1e38f, 0.0f);
        tg_feats[ai] = -1;
      }
    }
  }
  if (tid == 0u) {
    s_prev_k = dd(-1.0f, 0.0f);
    s_prev_f = -1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int k = 0; k < kp.max_mtry; ++k) {
    if (k >= meta.mtry) {
      if (tid == 0u) d_sampled_feats[base_out + k] = -1;
      continue;
    }
    dd prev_k = s_prev_k;
    int prev_f = s_prev_f;
    dd best_k = dd(1e38f, 0.0f);
    int best_f = -1;
    if (use_key_cache) {
      for (int ai = int(tid); ai < meta.n_avail; ai += int(tg_size)) {
        int feat_idx = tg_feats[ai];
        if (feat_idx < 0) continue;
        dd key = tg_keys[ai];
        if (prev_f >= 0 && (dd_lt(key, prev_k) || (dd_eq(key, prev_k) && feat_idx <= prev_f))) continue;
        if (best_f < 0 || dd_lt(key, best_k) || (dd_eq(key, best_k) && feat_idx < best_f)) {
          best_k = key;
          best_f = feat_idx;
        }
      }
    } else {
      for (int ai = int(tid); ai < meta.n_avail; ai += int(tg_size)) {
        int feat_idx = (kp.use_csr_mask != 0)
                           ? d_mask_indices[meta.mask_start + ai]
                           : ((meta.exclude_feat >= 0 && ai >= meta.exclude_feat) ? (ai + 1) : ai);
        dd w = (feat_idx >= 0 && feat_idx < kp.n_feat_out) ? d_feature_weights[feat_idx] : dd(0.0f, 0.0f);
        if (!(w.x > 0.0f || (w.x == 0.0f && w.y > 0.0f))) continue;
        dd key = fm_weighted_feat_key(feat_idx, w, meta.seed, meta.tree_id, nid);
        if (prev_f >= 0 && (dd_lt(key, prev_k) || (dd_eq(key, prev_k) && feat_idx <= prev_f))) continue;
        if (best_f < 0 || dd_lt(key, best_k) || (dd_eq(key, best_k) && feat_idx < best_f)) {
          best_k = key;
          best_f = feat_idx;
        }
      }
    }
    s_min_k[tid] = best_k;
    s_min_f[tid] = best_f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = tg_size >> 1; stride > 0u; stride >>= 1) {
      if (tid < stride) {
        dd ok = s_min_k[tid + stride];
        int of = s_min_f[tid + stride];
        dd ck_v = s_min_k[tid];
        int cf_v = s_min_f[tid];
        if (of >= 0 && (cf_v < 0 || dd_lt(ok, ck_v) || (dd_eq(ok, ck_v) && of < cf_v))) {
          s_min_k[tid] = ok;
          s_min_f[tid] = of;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
      d_sampled_feats[base_out + k] = s_min_f[0];
      if (s_min_f[0] >= 0) {
        s_prev_k = s_min_k[0];
        s_prev_f = s_min_f[0];
      } else {
        s_prev_k = dd(1e38f, 0.0f);
        s_prev_f = 2147483647;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void fm_build_hist_and_split(
    device const SlotMetaDev* slots [[buffer(0)]],
    device const uchar* d_bins [[buffer(1)]],
    device const int* d_num_bins [[buffer(2)]],
    device const int* d_mask_indices [[buffer(3)]],
    device const int* d_sampled_feats [[buffer(4)]],
    device const long* d_qgrad [[buffer(5)]],
    device const long* d_qhess [[buffer(6)]],
    device const int* d_slot_shift_g [[buffer(7)]],
    device const int* d_slot_shift_h [[buffer(8)]],
    device const uchar* d_inbag [[buffer(9)]],
    device const int* d_node_id [[buffer(10)]],
    device const dd* d_node_h [[buffer(11)]],
    device const int* d_node_cnt [[buffer(12)]],
    device FMCandSplitDev* d_cand_splits [[buffer(13)]],
    constant FMKernelParams& kp [[buffer(14)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tg_size3 [[threads_per_threadgroup]]) {
  const uint tid = tid3.x;
  const uint tg_size = tg_size3.x;
  const int ck = int(tg_id.x);
  const int local_n = int(tg_id.y);
  const int s = int(tg_id.z);
  const int out_idx = (s * kp.n_lvl_nodes + local_n) * kp.max_mtry + ck;

  const SlotMetaDev meta = slots[s];
  if (meta.done != 0 || ck >= meta.mtry) {
    if (tid == 0u) {
      d_cand_splits[out_idx].gain = dd(-1.0f, 0.0f);
      d_cand_splits[out_idx].feat_out = -1;
    }
    return;
  }

  const int nid = kp.lvl_start + local_n;
  const ulong h_off = ulong(s) * ulong(kp.heap_size) + ulong(nid);
  const int parent_cnt = d_node_cnt[h_off];
  const dd parent_h = d_node_h[h_off];
  if (parent_cnt < 2 * kp.min_child_samples || !(parent_h.x > 1e-12f)) {
    if (tid == 0u) {
      d_cand_splits[out_idx].gain = dd(-1.0f, 0.0f);
      d_cand_splits[out_idx].feat_out = -1;
    }
    return;
  }

  int feat_out = 0;
  if (kp.has_feat_weights != 0) {
    feat_out = d_sampled_feats[out_idx];
    if (feat_out < 0) {
      if (tid == 0u) {
        d_cand_splits[out_idx].gain = dd(-1.0f, 0.0f);
        d_cand_splits[out_idx].feat_out = -1;
      }
      return;
    }
  } else {
    int slot_idx = fm_sample_node_feature_slot(ck, meta.n_avail, meta.mtry, meta.seed, meta.tree_id, nid);
    if (kp.use_csr_mask != 0) {
      feat_out = d_mask_indices[meta.mask_start + slot_idx];
    } else {
      feat_out = (meta.exclude_feat >= 0 && slot_idx >= meta.exclude_feat) ? (slot_idx + 1) : slot_idx;
    }
  }
  const bool is_perm = (feat_out >= kp.n_features);
  const int real_f = is_perm ? (feat_out - kp.n_features) : feat_out;
  const int nbins = d_num_bins[real_f];
  if (nbins <= 1) {
    if (tid == 0u) {
      d_cand_splits[out_idx].gain = dd(-1.0f, 0.0f);
      d_cand_splits[out_idx].feat_out = -1;
    }
    return;
  }

  threadgroup atomic_uint tg_g_lo[256];
  threadgroup atomic_uint tg_g_hi[256];
  threadgroup atomic_uint tg_h_lo[256];
  threadgroup atomic_uint tg_h_hi[256];
  threadgroup atomic_uint tg_cnt[256];

  atomic_store_explicit(&tg_g_lo[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&tg_g_hi[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&tg_h_lo[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&tg_h_hi[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int shift_g = d_slot_shift_g[s];
  const int shift_h = d_slot_shift_h[s];
  const ulong r_off = ulong(s) * ulong(kp.n_rows);
  device const long* qgrad_s = d_qgrad + r_off;
  device const long* qhess_s = d_qhess + r_off;
  device const uchar* inbag_s = d_inbag + r_off;
  device const int* nid_s = d_node_id + r_off;
  device const uchar* col_bins = d_bins + ulong(real_f) * ulong(kp.n_rows);

  for (int r = int(tid); r < kp.n_rows; r += int(tg_size)) {
    uchar m = inbag_s[r];
    if (m == 0u || nid_s[r] != nid) continue;
    int src_r = is_perm ? fm_feistel_permute(r, kp.n_rows, kp.feistel_bits, meta.perm_seed, uint(real_f)) : r;
    uint b = uint(col_bins[src_r]);
    tg_atomic_add_i64(&tg_g_lo[b], &tg_g_hi[b], qgrad_s[r]);
    tg_atomic_add_i64(&tg_h_lo[b], &tg_h_hi[b], qhess_s[r]);
    atomic_fetch_add_explicit(&tg_cnt[b], uint(m), memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Reconstruct per-bin double-double stats in parallel across all 256 threads.
  ulong ug = (ulong(atomic_load_explicit(&tg_g_hi[tid], memory_order_relaxed)) << 32) |
             ulong(atomic_load_explicit(&tg_g_lo[tid], memory_order_relaxed));
  ulong uh = (ulong(atomic_load_explicit(&tg_h_hi[tid], memory_order_relaxed)) << 32) |
             ulong(atomic_load_explicit(&tg_h_lo[tid], memory_order_relaxed));
  uint bcnt = atomic_load_explicit(&tg_cnt[tid], memory_order_relaxed);
  dd bg_raw = dd_ldexp(dd_from_i64(long(ug)), -shift_g);
  dd bh_raw = dd_ldexp(dd_from_i64(long(uh)), -shift_h);

  threadgroup dd tg_miss_g;
  threadgroup dd tg_miss_h;
  threadgroup uint tg_miss_cnt;
  if (tid == kFitManyMissingBin) {
    tg_miss_g = bg_raw;
    tg_miss_h = bh_raw;
    tg_miss_cnt = bcnt;
  }

  // Zero out bins >= nbins for prefix sum.
  dd ag = (int(tid) < nbins) ? bg_raw : dd(0.0f, 0.0f);
  dd ah = (int(tid) < nbins) ? bh_raw : dd(0.0f, 0.0f);
  uint ac = (int(tid) < nbins) ? bcnt : 0u;

  // Parallel inclusive prefix sum across 8 SIMD groups (256 threads).
  const uint lane = tid & 31u;
  const uint sg = tid >> 5;

  // For ExtraTrees, track min_b / max_b in parallel too.
  int my_min_b = (int(tid) < nbins && bcnt > 0u) ? int(tid) : nbins;
  int my_max_b = (int(tid) < nbins && bcnt > 0u) ? int(tid) : -1;
  my_min_b = simd_min(my_min_b);
  my_max_b = simd_max(my_max_b);

  for (uint off = 1u; off < 32u; off <<= 1) {
    float ogx = simd_shuffle_up(ag.x, off);
    float ogy = simd_shuffle_up(ag.y, off);
    float ohx = simd_shuffle_up(ah.x, off);
    float ohy = simd_shuffle_up(ah.y, off);
    uint oc = simd_shuffle_up(ac, off);
    if (lane >= off) {
      ag = dd_add(ag, dd(ogx, ogy));
      ah = dd_add(ah, dd(ohx, ohy));
      ac += oc;
    }
  }

  threadgroup dd tg_sg_g[8];
  threadgroup dd tg_sg_h[8];
  threadgroup uint tg_sg_c[8];
  threadgroup int tg_sg_minb[8];
  threadgroup int tg_sg_maxb[8];
  threadgroup dd tg_pg_eff;
  threadgroup dd tg_ph_eff;
  threadgroup dd tg_parent_score;
  threadgroup int tg_start_bin;
  threadgroup int tg_end_bin;

  if (lane == 31u) {
    tg_sg_g[sg] = ag;
    tg_sg_h[sg] = ah;
    tg_sg_c[sg] = ac;
    tg_sg_minb[sg] = my_min_b;
    tg_sg_maxb[sg] = my_max_b;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int cnt_bits = 32 - int(clz(uint(max(parent_cnt, 1))));
  const int g_exp = 30 - shift_g + cnt_bits;
  const int score_exp = (abs(g_exp) > 15) ? g_exp : 0;
  const dd min_gain_s = (score_exp != 0) ? dd_ldexp(kp.min_split_gain, -2 * score_exp) : kp.min_split_gain;

  if (sg == 0u && lane < 8u) {
    dd sg_g = tg_sg_g[lane];
    dd sg_h = tg_sg_h[lane];
    uint sg_c = tg_sg_c[lane];
    int sg_minb = tg_sg_minb[lane];
    int sg_maxb = tg_sg_maxb[lane];
    // Exclusive prefix over 8 SIMD groups.
    dd orig_g = sg_g;
    dd orig_h = sg_h;
    uint orig_c = sg_c;
    for (uint off = 1u; off < 8u; off <<= 1) {
      float ogx = simd_shuffle_up(sg_g.x, off);
      float ogy = simd_shuffle_up(sg_g.y, off);
      float ohx = simd_shuffle_up(sg_h.x, off);
      float ohy = simd_shuffle_up(sg_h.y, off);
      uint oc = simd_shuffle_up(sg_c, off);
      if (lane >= off) {
        sg_g = dd_add(sg_g, dd(ogx, ogy));
        sg_h = dd_add(sg_h, dd(ohx, ohy));
        sg_c += oc;
      }
      int ominb = simd_shuffle_down(sg_minb, off);
      int omaxb = simd_shuffle_down(sg_maxb, off);
      if (lane + off < 8u) {
        if (ominb < sg_minb) sg_minb = ominb;
        if (omaxb > sg_maxb) sg_maxb = omaxb;
      }
    }
    tg_sg_g[lane] = dd_sub(sg_g, orig_g);
    tg_sg_h[lane] = dd_sub(sg_h, orig_h);
    tg_sg_c[lane] = sg_c - orig_c;
    if (lane == 7u) {
      dd pg = dd_add(sg_g, tg_miss_g);
      dd ph = dd_add(sg_h, tg_miss_h);
      tg_pg_eff = pg;
      tg_ph_eff = ph;
      dd pg_s = (score_exp != 0) ? dd_ldexp(pg, -score_exp) : pg;
      tg_parent_score = fm_leaf_score(pg_s, ph, kp.reg_lambda);
    }
    if (lane == 0u) {
      if (kp.learner_type == kFitManyLearnerExtraTrees) {
        if (sg_minb >= sg_maxb) {
          tg_start_bin = 1;
          tg_end_bin = 0;
        } else {
          uint4 u = fm_philox4x32_10(uint(feat_out), uint(nid), uint(meta.tree_id),
                                     0xE77A7EE5u, meta.seed, 0x9E3779B9u);
          int span = sg_maxb - sg_minb;
          int chosen = sg_minb + int(u.x % uint(span));
          tg_start_bin = chosen;
          tg_end_bin = chosen;
        }
      } else {
        tg_start_bin = 0;
        tg_end_bin = nbins - 2;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Add group exclusive prefix to every thread's inclusive prefix.
  if (sg > 0u) {
    ag = dd_add(ag, tg_sg_g[sg]);
    ah = dd_add(ah, tg_sg_h[sg]);
    ac += tg_sg_c[sg];
  }

  // Evaluate split at bin b = tid in parallel across ALL 256 threads!
  const dd pg_eff = tg_pg_eff;
  const dd ph_eff = tg_ph_eff;
  const dd parent_score = tg_parent_score;
  const dd miss_g = tg_miss_g;
  const dd miss_h = tg_miss_h;
  const uint miss_cnt = tg_miss_cnt;

  dd best_gain = dd(-1.0f, 0.0f);
  dd best_lg = dd(0.0f, 0.0f);
  dd best_lh = dd(0.0f, 0.0f);
  int best_lcnt = 0;
  uint best_thr = tid;
  uint best_def_left = 1u;

  if (int(tid) >= tg_start_bin && int(tid) <= tg_end_bin) {
    // Option A: missing values go RIGHT
    {
      int l_cnt = int(ac);
      int r_cnt = parent_cnt - l_cnt;
      if (l_cnt >= kp.min_child_samples && r_cnt >= kp.min_child_samples) {
        dd l_g = ag;
        dd l_h = ah;
        dd r_g = dd_sub(pg_eff, l_g);
        dd r_h = dd_sub(ph_eff, l_h);
        if (l_h.x > 1e-12f && r_h.x > 1e-12f) {
          dd l_gs = (score_exp != 0) ? dd_ldexp(l_g, -score_exp) : l_g;
          dd r_gs = (score_exp != 0) ? dd_ldexp(r_g, -score_exp) : r_g;
          dd s_lr = dd_add(fm_leaf_score(l_gs, l_h, kp.reg_lambda),
                           fm_leaf_score(r_gs, r_h, kp.reg_lambda));
          dd gain = dd_ldexp(dd_sub(s_lr, parent_score), -1);
          if (dd_gt(gain, min_gain_s) && dd_gt(gain, best_gain)) {
            best_gain = gain;
            best_def_left = 0u;
            best_lg = l_g;
            best_lh = l_h;
            best_lcnt = l_cnt;
          }
        }
      }
    }
    // Option B: missing values go LEFT
    if (miss_cnt > 0u) {
      int l_cnt = int(ac + miss_cnt);
      int r_cnt = parent_cnt - l_cnt;
      if (l_cnt >= kp.min_child_samples && r_cnt >= kp.min_child_samples) {
        dd l_g = dd_add(ag, miss_g);
        dd l_h = dd_add(ah, miss_h);
        dd r_g = dd_sub(pg_eff, l_g);
        dd r_h = dd_sub(ph_eff, l_h);
        if (l_h.x > 1e-12f && r_h.x > 1e-12f) {
          dd l_gs = (score_exp != 0) ? dd_ldexp(l_g, -score_exp) : l_g;
          dd r_gs = (score_exp != 0) ? dd_ldexp(r_g, -score_exp) : r_g;
          dd s_lr = dd_add(fm_leaf_score(l_gs, l_h, kp.reg_lambda),
                           fm_leaf_score(r_gs, r_h, kp.reg_lambda));
          dd gain = dd_ldexp(dd_sub(s_lr, parent_score), -1);
          if (dd_gt(gain, min_gain_s) && dd_gt(gain, best_gain)) {
            best_gain = gain;
            best_def_left = 1u;
            best_lg = l_g;
            best_lh = l_h;
            best_lcnt = l_cnt;
          }
        }
      }
    }
  }

  // Parallel SIMD-group argmax reduction (higher gain wins; tie breaks to smaller bin_thr).
  for (uint off = 16u; off > 0u; off >>= 1) {
    dd og = dd(simd_shuffle_down(best_gain.x, off), simd_shuffle_down(best_gain.y, off));
    dd olg = dd(simd_shuffle_down(best_lg.x, off), simd_shuffle_down(best_lg.y, off));
    dd olh = dd(simd_shuffle_down(best_lh.x, off), simd_shuffle_down(best_lh.y, off));
    int olcnt = simd_shuffle_down(best_lcnt, off);
    uint o_thr = simd_shuffle_down(best_thr, off);
    uint odef = simd_shuffle_down(best_def_left, off);
    if (dd_gt(og, best_gain) || (dd_eq(og, best_gain) && dd_gt(og, min_gain_s) && o_thr < best_thr)) {
      best_gain = og;
      best_lg = olg;
      best_lh = olh;
      best_lcnt = olcnt;
      best_thr = o_thr;
      best_def_left = odef;
    }
  }

  threadgroup FMCandSplitDev tg_win[8];
  if (lane == 0u) {
    FMCandSplitDev w;
    w.gain = best_gain;
    w.left_g = best_lg;
    w.left_h = best_lh;
    w.feat_out = feat_out;
    w.left_cnt = best_lcnt;
    w.bin_thr = (dd_gt(best_gain, min_gain_s)) ? best_thr : 0u;
    w.default_left = best_def_left;
    tg_win[sg] = w;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    FMCandSplitDev win = tg_win[0];
    for (uint g = 1u; g < 8u; ++g) {
      FMCandSplitDev c = tg_win[g];
      if (dd_gt(c.gain, win.gain) ||
          (dd_eq(c.gain, win.gain) && dd_gt(c.gain, min_gain_s) && c.bin_thr < win.bin_thr)) {
        win = c;
      }
    }
    if (!dd_gt(win.gain, min_gain_s)) {
      win.gain = dd(-1.0f, 0.0f);
      win.bin_thr = 0u;
      win.default_left = 1u;
      win.left_g = dd(0.0f, 0.0f);
      win.left_h = dd(0.0f, 0.0f);
      win.left_cnt = 0;
    }
    d_cand_splits[out_idx] = win;
  }
}

inline bool split_is_better(FMCandSplitDev cand, FMCandSplitDev cur, dd min_split_gain) {
  if (cand.feat_out < 0) return false;
  if (dd_gt(cand.gain, cur.gain)) return true;
  if (dd_eq(cand.gain, cur.gain) && dd_gt(cand.gain, min_split_gain) &&
      (cur.feat_out < 0 || cand.feat_out < cur.feat_out)) {
    return true;
  }
  return false;
}

kernel void fm_select_best_split(
    device const SlotMetaDev* slots [[buffer(0)]],
    device const FMCandSplitDev* d_cand_splits [[buffer(1)]],
    device dd* d_node_g [[buffer(2)]],
    device dd* d_node_h [[buffer(3)]],
    device int* d_node_cnt [[buffer(4)]],
    device int* d_node_feat [[buffer(5)]],
    device uchar* d_node_thr [[buffer(6)]],
    device uchar* d_node_def_left [[buffer(7)]],
    device dd* d_slot_imp_gain_raw [[buffer(8)]],
    device dd* d_slot_imp_split [[buffer(9)]],
    device const int* d_slot_shift_g [[buffer(10)]],
    constant FMKernelParams& kp [[buffer(11)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
  const int s = int(tg_id);
  const SlotMetaDev meta = slots[s];
  if (meta.done != 0) return;

  const ulong h_off = ulong(s) * ulong(kp.heap_size);
  const ulong imp_base = ulong(s) * ulong(kp.n_feat_out);
  const int shift_g = d_slot_shift_g[s];

  threadgroup FMCandSplitDev tg_best[128];

  for (int local_n = 0; local_n < kp.n_lvl_nodes; ++local_n) {
    const int nid = kp.lvl_start + local_n;
    const int base = (s * kp.n_lvl_nodes + local_n) * kp.max_mtry;
    const int p_cnt = d_node_cnt[h_off + ulong(nid)];
    const int cnt_bits = 32 - int(clz(uint(max(p_cnt, 1))));
    const int g_exp = 30 - shift_g + cnt_bits;
    const int score_exp = (abs(g_exp) > 15) ? g_exp : 0;
    const dd min_gain_s = (score_exp != 0) ? dd_ldexp(kp.min_split_gain, -2 * score_exp) : kp.min_split_gain;

    FMCandSplitDev best;
    best.gain = dd(-1.0f, 0.0f);
    best.left_g = dd(0.0f, 0.0f);
    best.left_h = dd(0.0f, 0.0f);
    best.feat_out = -1;
    best.left_cnt = 0;
    best.bin_thr = 0u;
    best.default_left = 1u;

    for (int ck = int(tid); ck < meta.mtry; ck += int(tg_size)) {
      FMCandSplitDev c = d_cand_splits[base + ck];
      if (split_is_better(c, best, min_gain_s)) {
        best = c;
      }
    }
    tg_best[tid] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = tg_size >> 1; stride > 0u; stride >>= 1) {
      if (tid < stride) {
        FMCandSplitDev o = tg_best[tid + stride];
        if (split_is_better(o, tg_best[tid], min_gain_s)) {
          tg_best[tid] = o;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
      FMCandSplitDev win = tg_best[0];
      if (win.feat_out >= 0 && dd_gt(win.gain, min_gain_s)) {
        d_node_feat[h_off + ulong(nid)] = win.feat_out;
        d_node_thr[h_off + ulong(nid)] = uchar(win.bin_thr);
        d_node_def_left[h_off + ulong(nid)] = uchar(win.default_left);
        int left_id = 2 * nid + 1;
        int right_id = 2 * nid + 2;
        d_node_g[h_off + ulong(left_id)] = win.left_g;
        d_node_h[h_off + ulong(left_id)] = win.left_h;
        d_node_cnt[h_off + ulong(left_id)] = win.left_cnt;
        d_node_g[h_off + ulong(right_id)] = dd_sub(d_node_g[h_off + ulong(nid)], win.left_g);
        d_node_h[h_off + ulong(right_id)] = dd_sub(d_node_h[h_off + ulong(nid)], win.left_h);
        d_node_cnt[h_off + ulong(right_id)] = d_node_cnt[h_off + ulong(nid)] - win.left_cnt;

        ulong imp_idx = imp_base + ulong(win.feat_out);
        dd raw_gain = (score_exp != 0) ? dd_ldexp(win.gain, 2 * score_exp) : win.gain;
        if (!isfinite(raw_gain.x)) {
          raw_gain = dd(3.4e38f, 0.0f);
        }
        d_slot_imp_gain_raw[imp_idx] = dd_add(d_slot_imp_gain_raw[imp_idx], raw_gain);
        d_slot_imp_split[imp_idx] = dd_add(d_slot_imp_split[imp_idx], dd_from_f(1.0f));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void fm_partition_rows(
    device const SlotMetaDev* slots [[buffer(0)]],
    device const uchar* d_bins [[buffer(1)]],
    device const int* d_node_feat [[buffer(2)]],
    device const uchar* d_node_thr [[buffer(3)]],
    device const uchar* d_node_def_left [[buffer(4)]],
    device int* d_node_id [[buffer(5)]],
    constant FMKernelParams& kp [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
  const int s = int(tg_id);
  const SlotMetaDev meta = slots[s];
  if (meta.done != 0) return;

  const ulong h_off = ulong(s) * ulong(kp.heap_size);
  const ulong r_off = ulong(s) * ulong(kp.n_rows);
  device int* nid_s = d_node_id + r_off;

  for (int r = int(tid); r < kp.n_rows; r += int(tg_size)) {
    int nid = nid_s[r];
    int f_out = d_node_feat[h_off + ulong(nid)];
    if (f_out < 0) continue;
    bool is_perm = (f_out >= kp.n_features);
    int real_f = is_perm ? (f_out - kp.n_features) : f_out;
    int src_r = is_perm ? fm_feistel_permute(r, kp.n_rows, kp.feistel_bits, meta.perm_seed, uint(real_f)) : r;
    uchar b = d_bins[ulong(real_f) * ulong(kp.n_rows) + ulong(src_r)];
    bool go_left = (b == kFitManyMissingBin) ? (d_node_def_left[h_off + ulong(nid)] != 0u)
                                             : (b <= d_node_thr[h_off + ulong(nid)]);
    nid_s[r] = go_left ? (2 * nid + 1) : (2 * nid + 2);
  }
}

kernel void fm_apply_leaves_and_oob(
    device SlotMetaDev* slots [[buffer(0)]],
    device const float* d_slot_y [[buffer(1)]],
    device const float* d_slot_w [[buffer(2)]],
    device const dd* d_node_g [[buffer(3)]],
    device const dd* d_node_h [[buffer(4)]],
    device const int* d_node_cnt [[buffer(5)]],
    device const int* d_node_feat [[buffer(6)]],
    device dd* d_node_val [[buffer(7)]],
    device const uchar* d_inbag [[buffer(8)]],
    device const int* d_node_id [[buffer(9)]],
    device dd* d_pred [[buffer(10)]],
    device dd* d_oob_sum [[buffer(11)]],
    device int* d_oob_cnt [[buffer(12)]],
    device dd* d_rf_train_sum [[buffer(13)]],
    device dd* d_oob_ring [[buffer(14)]],
    constant FMKernelParams& kp [[buffer(15)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
  const int s = int(tg_id);
  SlotMetaDev meta = slots[s];
  if (meta.done != 0) {
    if (tid == 0u) {
      meta.active_this_round = 0;
      slots[s] = meta;
    }
    return;
  }

  const bool is_gbdt = (kp.learner_type == kFitManyLearnerGBDT);
  const dd step_scale = is_gbdt ? kp.learning_rate : dd_from_f(1.0f);
  const dd leaf_lambda = is_gbdt ? kp.reg_lambda : dd(0.0f, 0.0f);
  const ulong h_off = ulong(s) * ulong(kp.heap_size);

  for (int nid = int(tid); nid < kp.heap_size; nid += int(tg_size)) {
    if (d_node_feat[h_off + ulong(nid)] < 0 && d_node_cnt[h_off + ulong(nid)] > 0) {
      dd denom = dd_add(d_node_h[h_off + ulong(nid)], leaf_lambda);
      if (denom.x > 1e-12f) {
        dd ng = d_node_g[h_off + ulong(nid)];
        dd num = dd_mul(dd(-step_scale.x, -step_scale.y), ng);
        d_node_val[h_off + ulong(nid)] = dd_div(num, denom);
      } else {
        d_node_val[h_off + ulong(nid)] = dd(0.0f, 0.0f);
      }
    } else {
      d_node_val[h_off + ulong(nid)] = dd(0.0f, 0.0f);
    }
  }
  threadgroup_barrier(mem_flags::mem_device);

  const ulong r_off = ulong(s) * ulong(kp.n_rows);
  device const float* y_s = d_slot_y + r_off;
  device const uchar* inbag_s = d_inbag + r_off;
  device const int* nid_s = d_node_id + r_off;
  device dd* pred_s = d_pred + r_off;

  dd t_imp_num = dd(0.0f, 0.0f);
  dd t_imp_w = dd(0.0f, 0.0f);

  for (int r = int(tid); r < kp.n_rows; r += int(tg_size)) {
    dd lv = d_node_val[h_off + ulong(nid_s[r])];
    float bwf = (kp.has_weights != 0) ? d_slot_w[r_off + ulong(r)] : 1.0f;
    float yf = y_s[r];
    bool is_oob = (inbag_s[r] == 0u) && (bwf > 0.0f) && isfinite(yf);
    if (is_gbdt) {
      dd prev = pred_s[r];
      dd next = dd_add(prev, lv);
      pred_s[r] = next;
      if (kp.es_win > 0 && is_oob) {
        dd yv = dd_from_f(yf);
        dd bw = dd_from_f(bwf);
        dd l_prev, l_next;
        if (meta.task == kFitManyTaskBinary) {
          l_prev = dd_binary_logloss_point(prev, yv);
          l_next = dd_binary_logloss_point(next, yv);
        } else {
          dd d0 = dd_sub(yv, prev);
          dd d1 = dd_sub(yv, next);
          l_prev = dd_mul(d0, d0);
          l_next = dd_mul(d1, d1);
        }
        t_imp_num = dd_add(t_imp_num, dd_mul(bw, dd_sub(l_prev, l_next)));
        t_imp_w = dd_add(t_imp_w, bw);
      }
    } else {
      if (kp.track_rf_train != 0) {
        d_rf_train_sum[r_off + ulong(r)] = dd_add(d_rf_train_sum[r_off + ulong(r)], lv);
      }
      if (kp.track_oob != 0 && is_oob) {
        d_oob_sum[r_off + ulong(r)] = dd_add(d_oob_sum[r_off + ulong(r)], lv);
        d_oob_cnt[r_off + ulong(r)] += 1;
      }
    }
  }

  if (kp.es_win > 0) {
    threadgroup dd s_num[256];
    threadgroup dd s_w[256];
    s_num[tid] = t_imp_num;
    s_w[tid] = t_imp_w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size >> 1; stride > 0u; stride >>= 1) {
      if (tid < stride) {
        s_num[tid] = dd_add(s_num[tid], s_num[tid + stride]);
        s_w[tid] = dd_add(s_w[tid], s_w[tid + stride]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
      int tree_id = meta.tree_id;
      // a tree that left no row out has no improvement to measure: it still takes its place in the window
      const bool measured = s_w[0].x > 0.0f;
      dd imp = dd(0.0f, 0.0f);
      if (measured) {
        imp = dd_div(s_num[0], s_w[0]);
      }
      int ring_idx = tree_id % kp.es_win;
      device dd* ring_s = d_oob_ring + ulong(s) * ulong(kp.es_win);
      if (tree_id >= kp.es_win) {
        meta.oob_imp_sum = dd_sub(meta.oob_imp_sum, ring_s[ring_idx]);
      }
      ring_s[ring_idx] = imp;
      meta.oob_imp_sum = dd_add(meta.oob_imp_sum, imp);
      if (measured && tree_id + 1 >= kp.es_win && dd_le(meta.oob_imp_sum, dd(0.0f, 0.0f))) {
        meta.done = 1;
      }
      meta.tree_id = tree_id + 1;
      meta.active_this_round = 1;
      if (meta.tree_id >= kp.n_estimators) {
        meta.done = 1;
      }
      slots[s] = meta;
    }
  } else if (tid == 0u) {
    meta.tree_id += 1;
    meta.active_this_round = 1;
    if (meta.tree_id >= kp.n_estimators) {
      meta.done = 1;
    }
    slots[s] = meta;
  }
}

kernel void fm_score_test_tree(
    device const SlotMetaDev* slots [[buffer(0)]],
    device const uchar* d_test_bins [[buffer(1)]],
    device const int* d_node_feat [[buffer(2)]],
    device const uchar* d_node_thr [[buffer(3)]],
    device const uchar* d_node_def_left [[buffer(4)]],
    device const dd* d_node_val [[buffer(5)]],
    device dd* d_test_pred [[buffer(6)]],
    constant FMKernelParams& kp [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
  const int s = int(tg_id);
  const SlotMetaDev meta = slots[s];
  if (meta.model_idx < 0 || meta.active_this_round == 0) return;

  const ulong h_off = ulong(s) * ulong(kp.heap_size);
  device dd* dst = d_test_pred + ulong(s) * ulong(kp.n_test);
  for (int r = int(tid); r < kp.n_test; r += int(tg_size)) {
    int nid = 0;
    while (nid < kp.heap_size) {
      int f_out = d_node_feat[h_off + ulong(nid)];
      if (f_out < 0) break;
      int real_f = (f_out >= kp.n_features) ? (f_out - kp.n_features) : f_out;
      uchar b = d_test_bins[ulong(real_f) * ulong(kp.n_test) + ulong(r)];
      bool go_left = (b == kFitManyMissingBin) ? (d_node_def_left[h_off + ulong(nid)] != 0u)
                                               : (b <= d_node_thr[h_off + ulong(nid)]);
      nid = go_left ? (2 * nid + 1) : (2 * nid + 2);
    }
    dst[r] = dd_add(dst[r], d_node_val[h_off + ulong(nid)]);
  }
}
)MSL";

id<MTLBuffer> AllocSharedBuffer(id<MTLDevice> dev, size_t bytes, size_t* total_bytes, const char* label) {
  const size_t len = std::max<size_t>(4, bytes);
  id<MTLBuffer> buf = [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
  if (buf == nil) {
    Log::Fatal("RunFitManyMetal: failed to allocate %zu bytes for '%s'.", len, label);
  }
  if (total_bytes != nullptr) {
    *total_bytes += len;
  }
  return buf;
}

id<MTLBuffer> UploadPrivateBuffer(id<MTLDevice> dev,
                                  id<MTLCommandQueue> queue,
                                  const void* src,
                                  size_t bytes,
                                  size_t* total_bytes,
                                  const char* label) {
  const size_t len = std::max<size_t>(4, bytes);
  id<MTLBuffer> priv = [dev newBufferWithLength:len options:MTLResourceStorageModePrivate];
  if (priv == nil) {
    Log::Fatal("RunFitManyMetal: failed to allocate %zu private bytes for '%s'.", len, label);
  }
  if (total_bytes != nullptr) {
    *total_bytes += len;
  }
  if (bytes > 0 && src != nullptr) {
    id<MTLBuffer> staging = [dev newBufferWithBytes:src length:bytes options:MTLResourceStorageModeShared];
    if (staging == nil) {
      Log::Fatal("RunFitManyMetal: failed to allocate %zu staging bytes for '%s'.", bytes, label);
    }
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:staging sourceOffset:0 toBuffer:priv destinationOffset:0 size:bytes];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
      Log::Fatal("RunFitManyMetal: blit upload failed for '%s'.", label);
    }
  }
  return priv;
}

id<MTLBuffer> AllocPrivateBuffer(id<MTLDevice> dev, size_t bytes, size_t* total_bytes, const char* label) {
  const size_t len = std::max<size_t>(4, bytes);
  id<MTLBuffer> buf = [dev newBufferWithLength:len options:MTLResourceStorageModePrivate];
  if (buf == nil) {
    Log::Fatal("RunFitManyMetal: failed to allocate %zu private bytes for '%s'.", len, label);
  }
  if (total_bytes != nullptr) {
    *total_bytes += len;
  }
  return buf;
}

}  // namespace

void RunFitManyMetal(const FitManyBinnedMatrix& binned,
                     const FitManyBatchInput& input,
                     const FitManyParams& params,
                     FitManyOutput* output) {
  if (output == nullptr) {
    Log::Fatal("RunFitManyMetal: output cannot be null.");
  }
  const int32_t n_rows = binned.n_rows;
  const int32_t n_features = binned.n_features;
  const int32_t n_models = input.n_models;
  const int32_t n_feat_out = (input.n_features_out > 0) ? input.n_features_out : n_features;
  if (n_models <= 0) {
    if (output->out_peak_gpu_mb != nullptr) {
      *output->out_peak_gpu_mb = 0.0;
    }
    return;
  }
  if (input.y == nullptr) {
    Log::Fatal("RunFitManyMetal: y cannot be null.");
  }
  if (params.n_estimators <= 0) {
    RunFitManyCPU(binned, input, params, output);
    return;
  }

  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("RunFitManyMetal: Metal device is not available.");
  }

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();

    const std::string lib_key = "fit_many_metal_v2";
    id<MTLComputePipelineState> pso_init = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline(lib_key, kFitManyMetalShaderSource, "fm_init_tree_and_grads");
    id<MTLComputePipelineState> pso_wfeat = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline(lib_key, kFitManyMetalShaderSource, "fm_select_weighted_feats");
    id<MTLComputePipelineState> pso_hist = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline(lib_key, kFitManyMetalShaderSource, "fm_build_hist_and_split");
    id<MTLComputePipelineState> pso_sel = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline(lib_key, kFitManyMetalShaderSource, "fm_select_best_split");
    id<MTLComputePipelineState> pso_part = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline(lib_key, kFitManyMetalShaderSource, "fm_partition_rows");
    id<MTLComputePipelineState> pso_apply = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline(lib_key, kFitManyMetalShaderSource, "fm_apply_leaves_and_oob");
    id<MTLComputePipelineState> pso_test = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline(lib_key, kFitManyMetalShaderSource, "fm_score_test_tree");

    const int32_t max_depth = std::max(1, std::min(params.max_depth, 10));
    const int32_t heap_size = (1 << (max_depth + 1)) - 1;
    const int32_t max_lvl_nodes = 1 << (max_depth - 1);
    const int32_t feistel_bits = FMComputeFeistelBits(n_rows);
    const bool is_gbdt = (params.learner_type == kFitManyLearnerGBDT);
    const int32_t es_win = (is_gbdt && params.early_stopping_window > 0 &&
                            (params.subsample < 1.0 || params.bootstrap != 0))
                               ? params.early_stopping_window
                               : 0;
    const int32_t use_csr = (input.feature_mask_indptr != nullptr && input.feature_mask_indices != nullptr) ? 1 : 0;
    const int32_t has_weights = (input.row_weights_mode != 0 && input.row_weights != nullptr) ? 1 : 0;
    const int32_t has_feat_weights = (input.feature_weights != nullptr) ? 1 : 0;
    const int32_t n_test = (input.x_test != nullptr && input.n_test > 0 && output->out_test_preds != nullptr)
                               ? input.n_test
                               : 0;

    int32_t max_mtry = 1;
    for (int32_t t = 0; t < n_models; ++t) {
      int32_t n_avail = n_features;
      if (use_csr != 0) {
        n_avail = input.feature_mask_indptr[t + 1] - input.feature_mask_indptr[t];
      } else if (input.exclude_feature != nullptr && input.exclude_feature[t] >= 0) {
        n_avail = n_features - 1;
      }
      max_mtry = std::max(max_mtry, FMResolveMtry(params.max_features, n_avail));
    }

    // Choose active slot count B to saturate Apple Silicon while staying within working set & buffer limits.
    const size_t bytes_per_slot =
        static_cast<size_t>(n_rows) * (4 + 4 + 8 + 8 + 8 + 1 + 4 + 16) +
        static_cast<size_t>(max_lvl_nodes) * static_cast<size_t>(max_mtry) * sizeof(FMCandSplitDev) +
        static_cast<size_t>(n_feat_out) * 16 +
        static_cast<size_t>(n_test) * 8 +
        static_cast<size_t>(heap_size) * 40;
    const size_t max_ws = ctx.RecommendedMaxWorkingSetSize();
    const size_t max_buf = ctx.MaxBufferLength();
    const size_t mem_budget = std::min<size_t>(
        (max_ws > 0) ? (max_ws / 4) : (1ULL << 30),
        static_cast<size_t>(2ULL << 30));
    size_t auto_slots_sz = std::max<size_t>(1, mem_budget / std::max<size_t>(bytes_per_slot, 1));
    if (max_buf > 0) {
      const size_t max_slot_row_bytes = static_cast<size_t>(n_rows) * sizeof(DDHost);
      if (max_slot_row_bytes > 0) {
        auto_slots_sz = std::min<size_t>(auto_slots_sz, std::max<size_t>(1, max_buf / max_slot_row_bytes));
      }
      const size_t max_cand_bytes =
          static_cast<size_t>(max_lvl_nodes) * static_cast<size_t>(max_mtry) * sizeof(FMCandSplitDev);
      if (max_cand_bytes > 0) {
        auto_slots_sz = std::min<size_t>(auto_slots_sz, std::max<size_t>(1, max_buf / max_cand_bytes));
      }
    }
    int32_t auto_slots = static_cast<int32_t>(std::min<size_t>(auto_slots_sz, n_rows <= 4096 ? 256 : 64));
    const int64_t work_per_slot_base = static_cast<int64_t>(n_rows) * static_cast<int64_t>(max_mtry);
    if (work_per_slot_base > 0) {
      const int32_t watchdog_slot_cap =
          static_cast<int32_t>(std::max<int64_t>(1, 64000000LL / work_per_slot_base));
      auto_slots = std::min<int32_t>(auto_slots, watchdog_slot_cap);
    }
    if (params.max_active_slots > 0) {
      auto_slots = std::min<int32_t>(auto_slots, params.max_active_slots);
    }
    const int32_t B = std::max<int32_t>(1, std::min<int32_t>(n_models, auto_slots));

    size_t total_alloc_bytes = 0;

    // Upload immutable binned matrix ONCE to Private storage.
    id<MTLBuffer> d_bins = UploadPrivateBuffer(
        dev, queue, binned.bins.data(), binned.bins.size() * sizeof(uint8_t), &total_alloc_bytes, "d_bins");
    id<MTLBuffer> d_num_bins = UploadPrivateBuffer(
        dev, queue, binned.num_bins.data(), binned.num_bins.size() * sizeof(int32_t), &total_alloc_bytes, "d_num_bins");

    id<MTLBuffer> d_mask_indices = nil;
    if (use_csr != 0 && input.feature_mask_indptr[n_models] > 0) {
      const size_t nnz = static_cast<size_t>(input.feature_mask_indptr[n_models]);
      d_mask_indices = UploadPrivateBuffer(
          dev, queue, input.feature_mask_indices, nnz * sizeof(int32_t), &total_alloc_bytes, "d_mask_indices");
    } else {
      d_mask_indices = AllocPrivateBuffer(dev, 4, &total_alloc_bytes, "d_mask_indices_dummy");
    }

    id<MTLBuffer> d_feature_weights = nil;
    id<MTLBuffer> d_sampled_feats = nil;
    if (has_feat_weights != 0) {
      // Normalize positive weights in FP64 so weights outside float32 exponent range (e.g. 1e-60)
      // preserve exact Efraimidis-Spirakis sampling probabilities without underflowing to zero.
      double max_fw = 0.0;
      for (int32_t f = 0; f < n_feat_out; ++f) {
        const double w = input.feature_weights[f];
        if (std::isfinite(w) && w > max_fw) {
          max_fw = w;
        }
      }
      std::vector<DDHost> fw_dd(static_cast<size_t>(n_feat_out));
      for (int32_t f = 0; f < n_feat_out; ++f) {
        const double w = input.feature_weights[f];
        const double w_norm = (max_fw > 0.0 && std::isfinite(w) && w > 0.0) ? (w / max_fw) : 0.0;
        fw_dd[static_cast<size_t>(f)] = DoubleToDD(w_norm);
      }
      d_feature_weights = UploadPrivateBuffer(
          dev, queue, fw_dd.data(), fw_dd.size() * sizeof(DDHost), &total_alloc_bytes, "d_feature_weights");
      d_sampled_feats = AllocPrivateBuffer(
          dev,
          static_cast<size_t>(B) * static_cast<size_t>(max_lvl_nodes) * static_cast<size_t>(max_mtry) * sizeof(int32_t),
          &total_alloc_bytes, "d_sampled_feats");
    } else {
      d_feature_weights = AllocPrivateBuffer(dev, 8, &total_alloc_bytes, "d_feature_weights_dummy");
      d_sampled_feats = AllocPrivateBuffer(dev, 4, &total_alloc_bytes, "d_sampled_feats_dummy");
    }

    id<MTLBuffer> d_test_bins = nil;
    if (n_test > 0) {
      std::vector<uint8_t> h_test_bins(static_cast<size_t>(n_features) * static_cast<size_t>(n_test));
      const int32_t n_thr = (params.num_threads > 0) ? params.num_threads : OMP_NUM_THREADS();
      #pragma omp parallel for num_threads(n_thr) schedule(static)
      for (int32_t f = 0; f < n_features; ++f) {
        const double* bounds = binned.bin_bounds.data() + binned.bin_offsets[static_cast<size_t>(f)];
        const int32_t n_bounds =
            binned.bin_offsets[static_cast<size_t>(f) + 1] - binned.bin_offsets[static_cast<size_t>(f)];
        uint8_t* dst = h_test_bins.data() + static_cast<size_t>(f) * static_cast<size_t>(n_test);
        for (int32_t r = 0; r < n_test; ++r) {
          const float v =
              input.x_test[static_cast<size_t>(r) * static_cast<size_t>(n_features) + static_cast<size_t>(f)];
          dst[static_cast<size_t>(r)] = LookupBinHost(static_cast<double>(v), bounds, n_bounds);
        }
      }
      d_test_bins = UploadPrivateBuffer(
          dev, queue, h_test_bins.data(), h_test_bins.size() * sizeof(uint8_t), &total_alloc_bytes, "d_test_bins");
    } else {
      d_test_bins = AllocPrivateBuffer(dev, 4, &total_alloc_bytes, "d_test_bins_dummy");
    }

    const size_t bn = static_cast<size_t>(B) * static_cast<size_t>(n_rows);
    const size_t bh = static_cast<size_t>(B) * static_cast<size_t>(heap_size);
    const size_t bf = static_cast<size_t>(B) * static_cast<size_t>(n_feat_out);

    const int32_t track_oob = (!is_gbdt && output->out_oob_preds != nullptr) ? 1 : 0;
    const int32_t track_rf_train = (!is_gbdt && output->out_train_preds != nullptr) ? 1 : 0;
    const bool keep_models = (params.keep_models != 0);

    // Shared buffers for host-loaded / host-retired state (zero-copy on UMA).
    id<MTLBuffer> d_slots = AllocSharedBuffer(dev, static_cast<size_t>(B) * sizeof(SlotMetaDev), &total_alloc_bytes, "d_slots");
    id<MTLBuffer> d_slot_y = AllocSharedBuffer(dev, bn * sizeof(float), &total_alloc_bytes, "d_slot_y");
    id<MTLBuffer> d_slot_w = AllocSharedBuffer(dev, (has_weights != 0 ? bn : 1) * sizeof(float), &total_alloc_bytes, "d_slot_w");
    id<MTLBuffer> d_pred = AllocSharedBuffer(dev, bn * sizeof(DDHost), &total_alloc_bytes, "d_pred");
    id<MTLBuffer> d_slot_imp_gain_raw = AllocSharedBuffer(dev, bf * sizeof(DDHost), &total_alloc_bytes, "d_slot_imp_gain_raw");
    id<MTLBuffer> d_slot_imp_split = AllocSharedBuffer(dev, bf * sizeof(DDHost), &total_alloc_bytes, "d_slot_imp_split");
    id<MTLBuffer> d_oob_sum = AllocSharedBuffer(dev, (track_oob != 0 ? bn : 1) * sizeof(DDHost), &total_alloc_bytes, "d_oob_sum");
    id<MTLBuffer> d_oob_cnt = AllocSharedBuffer(dev, (track_oob != 0 ? bn : 1) * sizeof(int32_t), &total_alloc_bytes, "d_oob_cnt");
    id<MTLBuffer> d_rf_train_sum = AllocSharedBuffer(dev, (track_rf_train != 0 ? bn : 1) * sizeof(DDHost), &total_alloc_bytes, "d_rf_train_sum");
    id<MTLBuffer> d_test_pred = AllocSharedBuffer(dev, (n_test > 0 ? (static_cast<size_t>(B) * static_cast<size_t>(n_test)) : 1) * sizeof(DDHost), &total_alloc_bytes, "d_test_pred");

    // Tree heap buffers: Shared if keep_models (direct UMA readback), else Private.
    id<MTLBuffer> d_node_g = AllocPrivateBuffer(dev, bh * sizeof(DDHost), &total_alloc_bytes, "d_node_g");
    id<MTLBuffer> d_node_h = AllocPrivateBuffer(dev, bh * sizeof(DDHost), &total_alloc_bytes, "d_node_h");
    id<MTLBuffer> d_node_cnt = keep_models
                                   ? AllocSharedBuffer(dev, bh * sizeof(int32_t), &total_alloc_bytes, "d_node_cnt")
                                   : AllocPrivateBuffer(dev, bh * sizeof(int32_t), &total_alloc_bytes, "d_node_cnt");
    id<MTLBuffer> d_node_feat = keep_models
                                    ? AllocSharedBuffer(dev, bh * sizeof(int32_t), &total_alloc_bytes, "d_node_feat")
                                    : AllocPrivateBuffer(dev, bh * sizeof(int32_t), &total_alloc_bytes, "d_node_feat");
    id<MTLBuffer> d_node_thr = keep_models
                                   ? AllocSharedBuffer(dev, bh * sizeof(uint8_t), &total_alloc_bytes, "d_node_thr")
                                   : AllocPrivateBuffer(dev, bh * sizeof(uint8_t), &total_alloc_bytes, "d_node_thr");
    id<MTLBuffer> d_node_def_left = keep_models
                                        ? AllocSharedBuffer(dev, bh * sizeof(uint8_t), &total_alloc_bytes, "d_node_def_left")
                                        : AllocPrivateBuffer(dev, bh * sizeof(uint8_t), &total_alloc_bytes, "d_node_def_left");
    id<MTLBuffer> d_node_val = keep_models
                                   ? AllocSharedBuffer(dev, bh * sizeof(DDHost), &total_alloc_bytes, "d_node_val")
                                   : AllocPrivateBuffer(dev, bh * sizeof(DDHost), &total_alloc_bytes, "d_node_val");

    // Device-only Private scratch buffers.
    id<MTLBuffer> d_slot_shift_g = AllocPrivateBuffer(dev, static_cast<size_t>(B) * sizeof(int32_t), &total_alloc_bytes, "d_slot_shift_g");
    id<MTLBuffer> d_slot_shift_h = AllocPrivateBuffer(dev, static_cast<size_t>(B) * sizeof(int32_t), &total_alloc_bytes, "d_slot_shift_h");
    id<MTLBuffer> d_grad = AllocPrivateBuffer(dev, bn * sizeof(DDHost), &total_alloc_bytes, "d_grad");
    id<MTLBuffer> d_hess = AllocPrivateBuffer(dev, bn * sizeof(DDHost), &total_alloc_bytes, "d_hess");
    id<MTLBuffer> d_inbag = AllocPrivateBuffer(dev, bn * sizeof(uint8_t), &total_alloc_bytes, "d_inbag");
    id<MTLBuffer> d_node_id = AllocPrivateBuffer(dev, bn * sizeof(int32_t), &total_alloc_bytes, "d_node_id");
    id<MTLBuffer> d_cand_splits = AllocPrivateBuffer(
        dev,
        static_cast<size_t>(B) * static_cast<size_t>(max_lvl_nodes) * static_cast<size_t>(max_mtry) *
            sizeof(FMCandSplitDev),
        &total_alloc_bytes, "d_cand_splits");
    id<MTLBuffer> d_oob_ring = AllocPrivateBuffer(
        dev, (es_win > 0 ? (static_cast<size_t>(B) * static_cast<size_t>(es_win)) : 1) * sizeof(DDHost),
        &total_alloc_bytes, "d_oob_ring");

    if (output->out_peak_gpu_mb != nullptr) {
      *output->out_peak_gpu_mb = static_cast<double>(total_alloc_bytes) / (1024.0 * 1024.0);
    }

    auto* p_slots = reinterpret_cast<SlotMetaDev*>([d_slots contents]);
    auto* p_slot_y = reinterpret_cast<float*>([d_slot_y contents]);
    auto* p_slot_w = reinterpret_cast<float*>([d_slot_w contents]);
    auto* p_pred = reinterpret_cast<DDHost*>([d_pred contents]);
    auto* p_imp_g = reinterpret_cast<DDHost*>([d_slot_imp_gain_raw contents]);
    auto* p_imp_s = reinterpret_cast<DDHost*>([d_slot_imp_split contents]);
    auto* p_oob_sum = reinterpret_cast<DDHost*>([d_oob_sum contents]);
    auto* p_oob_cnt = reinterpret_cast<int32_t*>([d_oob_cnt contents]);
    auto* p_rf_train_sum = reinterpret_cast<DDHost*>([d_rf_train_sum contents]);
    auto* p_test_pred = reinterpret_cast<DDHost*>([d_test_pred contents]);

    std::vector<std::vector<FitManyTree>> kept_per_model;
    std::vector<double> kept_base_scores;
    std::vector<int32_t> kept_task_types;
    if (keep_models) {
      kept_per_model.resize(static_cast<size_t>(n_models));
      kept_base_scores.assign(static_cast<size_t>(n_models), 0.0);
      kept_task_types.assign(static_cast<size_t>(n_models), kFitManyTaskRegression);
    }

    auto load_model_into_slot = [&](int32_t s, int32_t t) {
      SlotMetaDev m{};
      m.model_idx = t;
      m.task = (input.task_types != nullptr) ? input.task_types[t] : kFitManyTaskRegression;
      m.seed = (input.seeds != nullptr) ? input.seeds[t] : static_cast<uint32_t>(42 + t);
      m.perm_seed = (input.perm_seeds != nullptr) ? input.perm_seeds[t] : (m.seed ^ 0x9E3779B9u);
      if (use_csr != 0) {
        m.mask_start = input.feature_mask_indptr[t];
        m.n_avail = input.feature_mask_indptr[t + 1] - m.mask_start;
        m.exclude_feat = -1;
      } else {
        m.mask_start = 0;
        m.exclude_feat = (input.exclude_feature != nullptr) ? input.exclude_feature[t] : -1;
        m.n_avail = (m.exclude_feat >= 0) ? (n_features - 1) : n_features;
      }
      m.mtry = FMResolveMtry(params.max_features, m.n_avail);
      m.tree_id = 0;
      m.done = 0;
      m.active_this_round = 0;
      m.pad0 = 0;
      m.oob_imp_sum = DDHost{0.0f, 0.0f};

      const float* y_t = input.y + static_cast<size_t>(t) * static_cast<size_t>(n_rows);
      const float* w_t = nullptr;
      if (input.row_weights_mode == 1 && input.row_weights != nullptr) {
        w_t = input.row_weights;
      } else if (input.row_weights_mode == 2 && input.row_weights != nullptr) {
        w_t = input.row_weights + static_cast<size_t>(t) * static_cast<size_t>(n_rows);
      }

      double sum_w = 0.0;
      double sum_wy = 0.0;
      for (int32_t r = 0; r < n_rows; ++r) {
        const double w = (w_t != nullptr) ? static_cast<double>(w_t[r]) : 1.0;
        if (w > 0.0 && std::isfinite(y_t[r])) {
          sum_w += w;
          sum_wy += w * static_cast<double>(y_t[r]);
        }
      }
      double base = 0.0;
      if (is_gbdt && sum_w > 0.0) {
        const double mean_y = sum_wy / sum_w;
        if (m.task == kFitManyTaskBinary) {
          const double p = std::max(1e-7, std::min(1.0 - 1e-7, mean_y));
          base = std::log(p / (1.0 - p));
        } else {
          base = mean_y;
        }
      }
      const DDHost base_dd = DoubleToDD(base);
      m.base_score = base_dd;
      p_slots[s] = m;

      if (keep_models) {
        kept_base_scores[static_cast<size_t>(t)] = base;
        kept_task_types[static_cast<size_t>(t)] = m.task;
      }

      const size_t r_off = static_cast<size_t>(s) * static_cast<size_t>(n_rows);
      std::memcpy(p_slot_y + r_off, y_t, static_cast<size_t>(n_rows) * sizeof(float));
      if (has_weights != 0) {
        std::memcpy(p_slot_w + r_off, w_t, static_cast<size_t>(n_rows) * sizeof(float));
      }
      std::fill(p_pred + r_off, p_pred + r_off + static_cast<size_t>(n_rows), base_dd);
      const size_t imp_off = static_cast<size_t>(s) * static_cast<size_t>(n_feat_out);
      std::memset(p_imp_g + imp_off, 0, static_cast<size_t>(n_feat_out) * sizeof(DDHost));
      std::memset(p_imp_s + imp_off, 0, static_cast<size_t>(n_feat_out) * sizeof(DDHost));
      if (track_oob != 0) {
        std::memset(p_oob_sum + r_off, 0, static_cast<size_t>(n_rows) * sizeof(DDHost));
        std::memset(p_oob_cnt + r_off, 0, static_cast<size_t>(n_rows) * sizeof(int32_t));
      }
      if (track_rf_train != 0) {
        std::memset(p_rf_train_sum + r_off, 0, static_cast<size_t>(n_rows) * sizeof(DDHost));
      }
      if (n_test > 0) {
        const DDHost test_init = is_gbdt ? base_dd : DDHost{0.0f, 0.0f};
        const size_t t_off = static_cast<size_t>(s) * static_cast<size_t>(n_test);
        std::fill(p_test_pred + t_off, p_test_pred + t_off + static_cast<size_t>(n_test), test_init);
      }
    };

    auto retire_slot = [&](int32_t s) {
      const SlotMetaDev m = p_slots[s];
      const int32_t t = m.model_idx;
      if (t < 0) return;
      if (output->n_iters != nullptr) {
        output->n_iters[t] = m.tree_id;
      }
      const size_t s_imp = static_cast<size_t>(s) * static_cast<size_t>(n_feat_out);
      double total_g = 0.0;
      for (int32_t f = 0; f < n_feat_out; ++f) {
        total_g += DDToDouble(p_imp_g[s_imp + static_cast<size_t>(f)]);
      }
      const size_t t_imp = static_cast<size_t>(t) * static_cast<size_t>(n_feat_out);
      for (int32_t f = 0; f < n_feat_out; ++f) {
        const double ig = DDToDouble(p_imp_g[s_imp + static_cast<size_t>(f)]);
        const double is = DDToDouble(p_imp_s[s_imp + static_cast<size_t>(f)]);
        if (output->importances_gain_raw != nullptr) {
          output->importances_gain_raw[t_imp + static_cast<size_t>(f)] = ig;
        }
        if (output->importances_gain != nullptr) {
          output->importances_gain[t_imp + static_cast<size_t>(f)] = (total_g > 0.0) ? (ig / total_g) : 0.0;
        }
        if (output->importances_split != nullptr) {
          output->importances_split[t_imp + static_cast<size_t>(f)] = is;
        }
      }
      const size_t r_off = static_cast<size_t>(s) * static_cast<size_t>(n_rows);
      const double inv_t = (m.tree_id > 0) ? (1.0 / static_cast<double>(m.tree_id)) : 1.0;
      if (output->out_train_preds != nullptr) {
        double* dst = output->out_train_preds + static_cast<size_t>(t) * static_cast<size_t>(n_rows);
        if (is_gbdt) {
          for (int32_t r = 0; r < n_rows; ++r) {
            const double pv = DDToDouble(p_pred[r_off + static_cast<size_t>(r)]);
            dst[r] = (m.task == kFitManyTaskBinary) ? FMSigmoid(pv) : pv;
          }
        } else {
          for (int32_t r = 0; r < n_rows; ++r) {
            dst[r] = DDToDouble(p_rf_train_sum[r_off + static_cast<size_t>(r)]) * inv_t;
          }
        }
      }
      if (output->out_oob_preds != nullptr) {
        double* dst = output->out_oob_preds + static_cast<size_t>(t) * static_cast<size_t>(n_rows);
        if (is_gbdt) {
          for (int32_t r = 0; r < n_rows; ++r) {
            const double pv = DDToDouble(p_pred[r_off + static_cast<size_t>(r)]);
            dst[r] = (m.task == kFitManyTaskBinary) ? FMSigmoid(pv) : pv;
          }
        } else {
          for (int32_t r = 0; r < n_rows; ++r) {
            const int32_t c = p_oob_cnt[r_off + static_cast<size_t>(r)];
            dst[r] = (c > 0) ? (DDToDouble(p_oob_sum[r_off + static_cast<size_t>(r)]) / static_cast<double>(c))
                             : std::numeric_limits<double>::quiet_NaN();
          }
        }
      }
      if (n_test > 0) {
        double* dst = output->out_test_preds + static_cast<size_t>(t) * static_cast<size_t>(n_test);
        const size_t t_off = static_cast<size_t>(s) * static_cast<size_t>(n_test);
        for (int32_t r = 0; r < n_test; ++r) {
          const double tv = DDToDouble(p_test_pred[t_off + static_cast<size_t>(r)]);
          if (is_gbdt) {
            dst[r] = (m.task == kFitManyTaskBinary) ? FMSigmoid(tv) : tv;
          } else {
            dst[r] = tv * inv_t;
          }
        }
      }
    };

    // Seed initial B slots.
    int32_t next_model = 0;
    int32_t active_count = 0;
    for (int32_t s = 0; s < B; ++s) {
      if (next_model < n_models) {
        load_model_into_slot(s, next_model++);
        ++active_count;
      } else {
        p_slots[s] = SlotMetaDev{};
        p_slots[s].model_idx = -1;
        p_slots[s].done = 1;
        p_slots[s].active_this_round = 0;
      }
    }

    const double lambda_pois = (params.subsample > 0.0 && params.subsample <= 1.0) ? params.subsample : 1.0;
    int32_t k_sub_host = n_rows;
    if (params.subsample < 1.0) {
      k_sub_host = static_cast<int32_t>(std::floor(params.subsample * static_cast<double>(n_rows) + 1e-9));
      if (k_sub_host < 1) k_sub_host = 1;
      if (k_sub_host > n_rows) k_sub_host = n_rows;
    }
    FMKernelParams kp{};
    kp.n_rows = n_rows;
    kp.n_features = n_features;
    kp.n_feat_out = n_feat_out;
    kp.feistel_bits = feistel_bits;
    kp.learner_type = params.learner_type;
    kp.n_estimators = params.n_estimators;
    kp.max_depth = max_depth;
    kp.heap_size = heap_size;
    kp.min_child_samples = params.min_child_samples;
    kp.bootstrap = params.bootstrap;
    kp.es_win = es_win;
    kp.has_weights = has_weights;
    kp.use_csr_mask = use_csr;
    kp.has_feat_weights = has_feat_weights;
    kp.track_oob = track_oob;
    kp.track_rf_train = track_rf_train;
    kp.n_test = n_test;
    kp.max_mtry = max_mtry;
    kp.num_slots = B;
    kp.lvl_start = 0;
    kp.n_lvl_nodes = 1;
    kp.max_lvl_nodes = max_lvl_nodes;
    kp.k_sub = k_sub_host;
    kp.subsample_all = (params.subsample >= 1.0) ? 1 : 0;
    kp.poisson_L = DoubleToDD(std::exp(-lambda_pois));
    kp.learning_rate = DoubleToDD(params.learning_rate);
    kp.reg_lambda = DoubleToDD(params.reg_lambda);
    kp.min_split_gain = DoubleToDD(params.min_split_gain);

    // Batch multiple trees into ONE command buffer when neither early stopping nor keep_models requires per-tree sync,
    // bounded by estimated per-tree GPU work to avoid hitting the macOS GPU watchdog timeout.
    const int32_t check_every = (es_win > 0 || keep_models) ? 1 : params.n_estimators;
    const int64_t total_nodes_per_tree = (int64_t{1} << max_depth) - 1;
    const int64_t work_per_tree =
        static_cast<int64_t>(B) * static_cast<int64_t>(max_mtry) * total_nodes_per_tree * static_cast<int64_t>(n_rows);
    const int32_t watchdog_cap = static_cast<int32_t>(
        std::max<int64_t>(1, 250000000LL / std::max<int64_t>(1, work_per_tree)));
    const int32_t max_trees_per_cb = (check_every == 1) ? 1 : std::min<int32_t>({check_every, 16, watchdog_cap});

    int32_t rounds_since_check = 0;
    while (active_count > 0) {
      const int32_t trees_in_cb = std::min<int32_t>(max_trees_per_cb, check_every - rounds_since_check);

      @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        for (int32_t ti = 0; ti < trees_in_cb; ++ti) {
          // 1. Init gradients, subsample/bootstrap multiplicities & root stats for all B slots.
          [enc setComputePipelineState:pso_init];
          [enc setBuffer:d_slots offset:0 atIndex:0];
          [enc setBuffer:d_slot_y offset:0 atIndex:1];
          [enc setBuffer:d_slot_w offset:0 atIndex:2];
          [enc setBuffer:d_pred offset:0 atIndex:3];
          [enc setBuffer:d_grad offset:0 atIndex:4];
          [enc setBuffer:d_hess offset:0 atIndex:5];
          [enc setBuffer:d_inbag offset:0 atIndex:6];
          [enc setBuffer:d_node_id offset:0 atIndex:7];
          [enc setBuffer:d_node_g offset:0 atIndex:8];
          [enc setBuffer:d_node_h offset:0 atIndex:9];
          [enc setBuffer:d_node_cnt offset:0 atIndex:10];
          [enc setBuffer:d_node_feat offset:0 atIndex:11];
          [enc setBuffer:d_node_val offset:0 atIndex:12];
          [enc setBuffer:d_slot_shift_g offset:0 atIndex:13];
          [enc setBuffer:d_slot_shift_h offset:0 atIndex:14];
          [enc setBuffer:d_node_thr offset:0 atIndex:15];
          [enc setBuffer:d_node_def_left offset:0 atIndex:16];
          [enc setBuffer:d_oob_ring offset:0 atIndex:17];
          [enc setBytes:&kp length:sizeof(kp) atIndex:18];
          [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(B), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

          // 2. Grow tree level-by-level across all B slots.
          const bool split_cb_by_level = (work_per_tree > 250000000LL);
          for (int32_t d = 0; d < max_depth; ++d) {
            if (split_cb_by_level && d > 0) {
              [enc endEncoding];
              [cb commit];
              cb = [queue commandBuffer];
              enc = [cb computeCommandEncoder];
            }
            kp.lvl_start = (1 << d) - 1;
            kp.n_lvl_nodes = 1 << d;

            if (has_feat_weights != 0) {
              [enc setComputePipelineState:pso_wfeat];
              [enc setBuffer:d_slots offset:0 atIndex:0];
              [enc setBuffer:d_mask_indices offset:0 atIndex:1];
              [enc setBuffer:d_feature_weights offset:0 atIndex:2];
              [enc setBuffer:d_node_h offset:0 atIndex:3];
              [enc setBuffer:d_node_cnt offset:0 atIndex:4];
              [enc setBuffer:d_sampled_feats offset:0 atIndex:5];
              [enc setBytes:&kp length:sizeof(kp) atIndex:6];
              [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(kp.n_lvl_nodes),
                                                    static_cast<NSUInteger>(B), 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            [enc setComputePipelineState:pso_hist];
            [enc setBuffer:d_slots offset:0 atIndex:0];
            [enc setBuffer:d_bins offset:0 atIndex:1];
            [enc setBuffer:d_num_bins offset:0 atIndex:2];
            [enc setBuffer:d_mask_indices offset:0 atIndex:3];
            [enc setBuffer:d_sampled_feats offset:0 atIndex:4];
            [enc setBuffer:d_grad offset:0 atIndex:5];
            [enc setBuffer:d_hess offset:0 atIndex:6];
            [enc setBuffer:d_slot_shift_g offset:0 atIndex:7];
            [enc setBuffer:d_slot_shift_h offset:0 atIndex:8];
            [enc setBuffer:d_inbag offset:0 atIndex:9];
            [enc setBuffer:d_node_id offset:0 atIndex:10];
            [enc setBuffer:d_node_h offset:0 atIndex:11];
            [enc setBuffer:d_node_cnt offset:0 atIndex:12];
            [enc setBuffer:d_cand_splits offset:0 atIndex:13];
            [enc setBytes:&kp length:sizeof(kp) atIndex:14];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(max_mtry),
                                                  static_cast<NSUInteger>(kp.n_lvl_nodes),
                                                  static_cast<NSUInteger>(B))
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_sel];
            [enc setBuffer:d_slots offset:0 atIndex:0];
            [enc setBuffer:d_cand_splits offset:0 atIndex:1];
            [enc setBuffer:d_node_g offset:0 atIndex:2];
            [enc setBuffer:d_node_h offset:0 atIndex:3];
            [enc setBuffer:d_node_cnt offset:0 atIndex:4];
            [enc setBuffer:d_node_feat offset:0 atIndex:5];
            [enc setBuffer:d_node_thr offset:0 atIndex:6];
            [enc setBuffer:d_node_def_left offset:0 atIndex:7];
            [enc setBuffer:d_slot_imp_gain_raw offset:0 atIndex:8];
            [enc setBuffer:d_slot_imp_split offset:0 atIndex:9];
            [enc setBuffer:d_slot_shift_g offset:0 atIndex:10];
            [enc setBytes:&kp length:sizeof(kp) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(B), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_part];
            [enc setBuffer:d_slots offset:0 atIndex:0];
            [enc setBuffer:d_bins offset:0 atIndex:1];
            [enc setBuffer:d_node_feat offset:0 atIndex:2];
            [enc setBuffer:d_node_thr offset:0 atIndex:3];
            [enc setBuffer:d_node_def_left offset:0 atIndex:4];
            [enc setBuffer:d_node_id offset:0 atIndex:5];
            [enc setBytes:&kp length:sizeof(kp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(B), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }

          // 3. Apply leaf values + update OOB predictions & OOB early-stopping windows.
          [enc setComputePipelineState:pso_apply];
          [enc setBuffer:d_slots offset:0 atIndex:0];
          [enc setBuffer:d_slot_y offset:0 atIndex:1];
          [enc setBuffer:d_slot_w offset:0 atIndex:2];
          [enc setBuffer:d_node_g offset:0 atIndex:3];
          [enc setBuffer:d_node_h offset:0 atIndex:4];
          [enc setBuffer:d_node_cnt offset:0 atIndex:5];
          [enc setBuffer:d_node_feat offset:0 atIndex:6];
          [enc setBuffer:d_node_val offset:0 atIndex:7];
          [enc setBuffer:d_inbag offset:0 atIndex:8];
          [enc setBuffer:d_node_id offset:0 atIndex:9];
          [enc setBuffer:d_pred offset:0 atIndex:10];
          [enc setBuffer:d_oob_sum offset:0 atIndex:11];
          [enc setBuffer:d_oob_cnt offset:0 atIndex:12];
          [enc setBuffer:d_rf_train_sum offset:0 atIndex:13];
          [enc setBuffer:d_oob_ring offset:0 atIndex:14];
          [enc setBytes:&kp length:sizeof(kp) atIndex:15];
          [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(B), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

          // 4. Optional streaming test prediction for this tree across all active slots.
          if (n_test > 0) {
            [enc setComputePipelineState:pso_test];
            [enc setBuffer:d_slots offset:0 atIndex:0];
            [enc setBuffer:d_test_bins offset:0 atIndex:1];
            [enc setBuffer:d_node_feat offset:0 atIndex:2];
            [enc setBuffer:d_node_thr offset:0 atIndex:3];
            [enc setBuffer:d_node_def_left offset:0 atIndex:4];
            [enc setBuffer:d_node_val offset:0 atIndex:5];
            [enc setBuffer:d_test_pred offset:0 atIndex:6];
            [enc setBytes:&kp length:sizeof(kp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(B), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
          const char* err_msg = (cb.error != nil && cb.error.localizedDescription != nil)
                                    ? [cb.error.localizedDescription UTF8String]
                                    : "unknown Metal execution error";
          Log::Fatal("RunFitManyMetal: GPU command buffer failed: %s", err_msg);
        }
      }

      if (keep_models) {
        const auto* h_feat = reinterpret_cast<const int32_t*>([d_node_feat contents]);
        const auto* h_thr = reinterpret_cast<const uint8_t*>([d_node_thr contents]);
        const auto* h_def = reinterpret_cast<const uint8_t*>([d_node_def_left contents]);
        const auto* h_val = reinterpret_cast<const DDHost*>([d_node_val contents]);
        const auto* h_cnt = reinterpret_cast<const int32_t*>([d_node_cnt contents]);
        for (int32_t s = 0; s < B; ++s) {
          if (p_slots[s].active_this_round != 0 && p_slots[s].model_idx >= 0) {
            const int32_t t = p_slots[s].model_idx;
            const size_t h_off = static_cast<size_t>(s) * static_cast<size_t>(heap_size);
            FitManyTree tree;
            tree.max_depth = max_depth;
            tree.feature.assign(h_feat + h_off, h_feat + h_off + static_cast<size_t>(heap_size));
            tree.bin_thr.assign(h_thr + h_off, h_thr + h_off + static_cast<size_t>(heap_size));
            tree.default_left.assign(h_def + h_off, h_def + h_off + static_cast<size_t>(heap_size));
            tree.leaf_count.assign(h_cnt + h_off, h_cnt + h_off + static_cast<size_t>(heap_size));
            tree.value.resize(static_cast<size_t>(heap_size));
            tree.split_threshold.assign(static_cast<size_t>(heap_size), 0.0);
            for (int32_t nid = 0; nid < heap_size; ++nid) {
              tree.value[static_cast<size_t>(nid)] = DDToDouble(h_val[h_off + static_cast<size_t>(nid)]);
              const int32_t f_out = tree.feature[static_cast<size_t>(nid)];
              if (f_out >= 0) {
                const int32_t real_f = (f_out >= n_features) ? (f_out - n_features) : f_out;
                const int32_t off = binned.bin_offsets[static_cast<size_t>(real_f)];
                const int32_t n_b = binned.bin_offsets[static_cast<size_t>(real_f) + 1] - off;
                const int32_t b = static_cast<int32_t>(tree.bin_thr[static_cast<size_t>(nid)]);
                tree.split_threshold[static_cast<size_t>(nid)] =
                    (b < n_b) ? binned.bin_bounds[static_cast<size_t>(off + b)] : 0.0;
              }
            }
            kept_per_model[static_cast<size_t>(t)].push_back(std::move(tree));
          }
        }
      }

      rounds_since_check += trees_in_cb;
      if (rounds_since_check >= check_every) {
        rounds_since_check = 0;
        active_count = 0;
        for (int32_t s = 0; s < B; ++s) {
          if (p_slots[s].model_idx >= 0 && p_slots[s].done != 0) {
            retire_slot(s);
            if (next_model < n_models) {
              load_model_into_slot(s, next_model++);
              ++active_count;
            } else {
              p_slots[s].model_idx = -1;
              p_slots[s].done = 1;
              p_slots[s].active_this_round = 0;
            }
          } else if (p_slots[s].model_idx >= 0) {
            ++active_count;
          }
        }
      }
    }

    if (keep_models) {
      auto mset = std::make_unique<FitManyModelSet>();
      mset->n_models = n_models;
      mset->n_features = n_features;
      mset->learner_type = params.learner_type;
      mset->task_types = std::move(kept_task_types);
      mset->base_scores = std::move(kept_base_scores);
      mset->tree_offsets.assign(static_cast<size_t>(n_models) + 1, 0);
      int32_t total_trees = 0;
      for (int32_t t = 0; t < n_models; ++t) {
        mset->tree_offsets[static_cast<size_t>(t)] = total_trees;
        total_trees += static_cast<int32_t>(kept_per_model[static_cast<size_t>(t)].size());
      }
      mset->tree_offsets[static_cast<size_t>(n_models)] = total_trees;
      mset->trees.reserve(static_cast<size_t>(total_trees));
      for (int32_t t = 0; t < n_models; ++t) {
        for (auto& tr : kept_per_model[static_cast<size_t>(t)]) {
          mset->trees.push_back(std::move(tr));
        }
      }
      output->kept_models = std::move(mset);
    }
  }
}

}  // namespace Falcata

#endif  // USE_METAL
