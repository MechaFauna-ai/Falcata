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

#include "metal_leaf_ops.hpp"

#include <Falcata/bin.h>
#include <Falcata/piecewise_linear_math.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "../../metal/metal_context.hpp"

namespace Falcata {
namespace metal {

namespace {

static const char* kMetalLeafOpsLibKey = "falcata_leaf_ops_v1";

struct MetalBreimanParams {
  uint32_t n_leaves;
  uint32_t has_weights;
  uint32_t has_row_mult;
  uint32_t has_bag_mapper;
  float label_w_neg_hi;
  float label_w_neg_lo;
  float label_w_pos_hi;
  float label_w_pos_lo;
};

struct MetalPGBMVarParams {
  uint32_t n_leaves;
  uint32_t has_weights;
  float lambda_l2_hi;
  float lambda_l2_lo;
};

struct MetalRefitPartParams {
  uint32_t n_leaves;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};

struct MetalRefitTileParams {
  uint32_t num_data;
  uint32_t n_leaves;
  uint32_t tile_size;
  uint32_t num_tiles;
};

struct MetalHonestSplitParams {
  uint32_t active_cnt;
  uint32_t has_orig_indices;
  uint32_t tile_size;
  uint32_t num_tiles;
  uint32_t key_base_lo;
  uint32_t key_base_hi;
  uint32_t est_thresh_lo;
  uint32_t est_thresh_hi;
};

struct MetalHonestNodeDesc {
  uint32_t gpu_feat;
  uint32_t is_categorical;
  uint32_t threshold_bin;
  uint32_t missing_type;   // 0=None, 1=Zero, 2=NaN
  uint32_t default_bin;
  uint32_t max_bin;
  uint32_t default_left;
  uint32_t cat_bitset_off;  // word offset into cat_bitsets (8 words per cat node)
  int32_t left_child;
  int32_t right_child;
  uint32_t pad0;
  uint32_t pad1;
};

struct MetalHonestRouteParams {
  uint32_t n_est;
  uint32_t n_leaves;
  uint32_t n_pad;
  uint32_t has_hessians;
  uint32_t tile_size;
  uint32_t num_tiles;
  float scale_g;
  float scale_h;
};

struct MetalQuantileGatherParams {
  uint32_t total_rows;
  uint32_t num_targets;
  uint32_t score_stride;
  uint32_t has_weights;
  uint32_t has_bag_mapper;
  uint32_t is_mape;
  uint32_t pad0;
  uint32_t pad1;
};

struct MetalQuantileJobDesc {
  uint32_t begin;
  uint32_t count;
  uint32_t target_idx;
  uint32_t rank1;
  uint32_t rank2;
  uint32_t is_weighted;
  float alpha;
  float weight_scale;
};

struct MetalPLFeatDesc {
  uint32_t bins_col_idx;
  uint32_t num_bins;
  uint32_t dim;
  uint32_t stride;
  uint32_t hist_offset;  // float offset into hist_buf
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
  uint32_t basis_raw_cols[12];
};

struct MetalPLHistParams {
  uint32_t leaf_cnt;
  uint32_t n_rows;
  uint32_t num_eval_feats;
  uint32_t is_constant_hessian;
  float scale_g;
  float scale_h;
  uint32_t pad0;
  uint32_t pad1;
};

static const char* kMetalLeafOpsShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct dd {
  float hi;
  float lo;
};

inline dd dd_from_f(float a) { return {a, 0.0f}; }

inline dd dd_two_sum(float a, float b) {
  float s = a + b;
  float bb = s - a;
  float e = (a - (s - bb)) + (b - bb);
  return {s, e};
}

inline dd dd_quick_two_sum(float a, float b) {
  float s = a + b;
  float e = b - (s - a);
  return {s, e};
}

inline dd dd_add(dd a, dd b) {
  dd s = dd_two_sum(a.hi, b.hi);
  s.lo += a.lo + b.lo;
  return dd_quick_two_sum(s.hi, s.lo);
}

inline dd dd_sub(dd a, dd b) {
  return dd_add(a, {-b.hi, -b.lo});
}

inline dd dd_mul(dd a, dd b) {
  float p = a.hi * b.hi;
  float e = fma(a.hi, b.hi, -p) + (a.hi * b.lo + a.lo * b.hi);
  return dd_quick_two_sum(p, e);
}

inline dd dd_div(dd a, dd b) {
  float q1 = a.hi / b.hi;
  dd r = dd_sub(a, dd_mul(dd_from_f(q1), b));
  float q2 = r.hi / b.hi;
  return dd_quick_two_sum(q1, q2);
}

inline dd fp64_bits_to_dd(ulong bits) {
  uint sign = uint(bits >> 63);
  int exp64 = int((bits >> 52) & 0x7FFULL);
  ulong frac = bits & 0x000FFFFFFFFFFFFFULL;
  if (exp64 == 0) {
    return {0.0f, 0.0f};
  }
  if (exp64 == 0x7FF) {
    float v = (frac != 0ul) ? NAN : (sign != 0u ? -INFINITY : INFINITY);
    return {v, 0.0f};
  }
  ulong m = (1ul << 52) | frac;
  uint hi24 = uint(m >> 29);
  uint lo29 = uint(m & 0x1FFFFFFFULL);
  int e_hi = exp64 - 1023 - 23;
  int e_lo = exp64 - 1023 - 52;
  float f_hi = ldexp(float(hi24), e_hi);
  float f_lo = ldexp(float(lo29), e_lo);
  if (sign != 0u) {
    f_hi = -f_hi;
    f_lo = -f_lo;
  }
  return dd_quick_two_sum(f_hi, f_lo);
}

inline ulong dd_to_fp64_bits(dd x) {
  if (isnan(x.hi)) return 0x7FF8000000000000ul;
  if (isinf(x.hi)) return (x.hi < 0.0f) ? 0xFFF0000000000000ul : 0x7FF0000000000000ul;
  if (x.hi == 0.0f && x.lo == 0.0f) return 0ul;

  dd n = dd_quick_two_sum(x.hi, x.lo);
  ulong sign = (n.hi < 0.0f) ? (1ul << 63) : 0ul;
  float ahi = fabs(n.hi);
  float abs_lo = (n.hi < 0.0f) ? -n.lo : n.lo;
  uint hb = as_type<uint>(ahi);
  int exp_hi = int((hb >> 23) & 0xFFu) - 127;
  ulong m_hi = (ulong(1u << 23) | ulong(hb & 0x7FFFFFu)) << 29;  // 53-bit significand aligned at bit 52
  long m_tot = long(m_hi);
  if (abs_lo != 0.0f) {
    uint lb = as_type<uint>(fabs(abs_lo));
    int exp_lo = int((lb >> 23) & 0xFFu) - 127;
    int shift = exp_hi - exp_lo;
    if (shift >= 0 && shift < 54) {
      ulong m_lo = ulong(1u << 23) | ulong(lb & 0x7FFFFFu);
      int rsh = shift - 29;
      ulong contrib = (rsh >= 0) ? (m_lo >> uint(rsh)) : (m_lo << uint(-rsh));
      m_tot += (abs_lo >= 0.0f) ? long(contrib) : -long(contrib);
    }
  }
  if (m_tot <= 0L) return 0ul;
  ulong um = ulong(m_tot);
  int exp64 = exp_hi + 1023;
  while (um >= (1ul << 53)) {
    um >>= 1;
    exp64 += 1;
  }
  while (um < (1ul << 52) && exp64 > 1) {
    um <<= 1;
    exp64 -= 1;
  }
  if (exp64 >= 2047) return sign | 0x7FF0000000000000ul;
  if (exp64 <= 0) return sign;
  return sign | (ulong(exp64) << 52) | (um & 0x000FFFFFFFFFFFFFULL);
}

inline ulong fp64_bits_to_sortable_key(ulong bits) {
  return ((bits >> 63) != 0ul) ? ~bits : (bits ^ (1ul << 63));
}

inline dd tg_reduce_dd_256(dd v, uint tid, threadgroup float* s_hi, threadgroup float* s_lo) {
  s_hi[tid] = v.hi;
  s_lo[tid] = v.lo;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint off = 128u; off > 0u; off >>= 1) {
    if (tid < off) {
      dd a = {s_hi[tid], s_lo[tid]};
      dd b = {s_hi[tid + off], s_lo[tid + off]};
      dd c = dd_add(a, b);
      s_hi[tid] = c.hi;
      s_lo[tid] = c.lo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  return {s_hi[0], s_lo[0]};
}

inline void dev_atomic_add_i64(device atomic_uint* addr_lo_hi, long val) {
  if (val == 0L) return;
  ulong u = as_type<ulong>(val);
  uint lo = uint(u & 0xFFFFFFFFULL);
  uint hi = uint(u >> 32);
  uint prev = atomic_fetch_add_explicit(&addr_lo_hi[0], lo, memory_order_relaxed);
  if (prev + lo < prev) {
    hi += 1u;
  }
  if (hi != 0u) {
    atomic_fetch_add_explicit(&addr_lo_hi[1], hi, memory_order_relaxed);
  }
}

inline void tg_atomic_add_u64(threadgroup atomic_uint* lo_addr,
                              threadgroup atomic_uint* hi_addr,
                              ulong val) {
  if (val == 0ul) return;
  uint lo = uint(val & 0xFFFFFFFFULL);
  uint hi = uint(val >> 32);
  uint prev = atomic_fetch_add_explicit(lo_addr, lo, memory_order_relaxed);
  if (prev + lo < prev) {
    hi += 1u;
  }
  if (hi != 0u) {
    atomic_fetch_add_explicit(hi_addr, hi, memory_order_relaxed);
  }
}

// =========================================================================
// 1. Breiman Binary RF Leaf Renewal (1 TG of 256 threads per leaf)
// =========================================================================
struct MetalBreimanParams {
  uint n_leaves;
  uint has_weights;
  uint has_row_mult;
  uint has_bag_mapper;
  float label_w_neg_hi;
  float label_w_neg_lo;
  float label_w_pos_hi;
  float label_w_pos_lo;
};

kernel void renew_breiman_binary(
    device const int* indices [[buffer(0)]],
    device const int* leaf_begin [[buffer(1)]],
    device const int* leaf_count [[buffer(2)]],
    device const float* labels [[buffer(3)]],
    device const float* weights [[buffer(4)]],
    device const uchar* row_mult [[buffer(5)]],
    device const int* bag_mapper [[buffer(6)]],
    device float2* out_wy_w [[buffer(7)]],  // [2 * leaf + 0] = wy (dd), [2 * leaf + 1] = w (dd)
    constant MetalBreimanParams& p [[buffer(8)]],
    uint leaf [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  if (leaf >= p.n_leaves) return;
  const uint beg = uint(leaf_begin[leaf]);
  const uint cnt = uint(leaf_count[leaf]);
  const dd w_neg = {p.label_w_neg_hi, p.label_w_neg_lo};
  const dd w_pos = {p.label_w_pos_hi, p.label_w_pos_lo};

  dd acc_wy = {0.0f, 0.0f};
  dd acc_w = {0.0f, 0.0f};
  for (uint j = tid; j < cnt; j += 256u) {
    int row = indices[beg + j];
    int r = (p.has_bag_mapper != 0u) ? bag_mapper[row] : row;
    uint rm = (p.has_row_mult != 0u) ? uint(row_mult[r]) : 1u;
    if (rm == 0u) continue;
    bool is_pos = (labels[r] > 0.0f);
    dd w = (p.has_weights != 0u) ? dd_from_f(weights[r]) : dd_from_f(1.0f);
    if (rm > 1u) {
      w = dd_mul(w, dd_from_f(float(rm)));
    }
    w = dd_mul(w, is_pos ? w_pos : w_neg);
    if (w.hi <= 0.0f) continue;
    acc_w = dd_add(acc_w, w);
    if (is_pos) {
      acc_wy = dd_add(acc_wy, w);
    }
  }

  threadgroup float sh_hi[256];
  threadgroup float sh_lo[256];
  dd tot_wy = tg_reduce_dd_256(acc_wy, tid, sh_hi, sh_lo);
  dd tot_w = tg_reduce_dd_256(acc_w, tid, sh_hi, sh_lo);
  if (tid == 0u) {
    out_wy_w[leaf * 2u + 0u] = float2(tot_wy.hi, tot_wy.lo);
    out_wy_w[leaf * 2u + 1u] = float2(tot_w.hi, tot_w.lo);
  }
}

// =========================================================================
// 2. PGBM Leaf Variance (2-pass delta method, 1 TG of 256 threads per leaf)
// =========================================================================
struct MetalPGBMVarParams {
  uint n_leaves;
  uint has_weights;
  float lambda_l2_hi;
  float lambda_l2_lo;
};

kernel void compute_pgbm_leaf_variance(
    device const int* indices [[buffer(0)]],
    device const int* leaf_begin [[buffer(1)]],
    device const int* leaf_count [[buffer(2)]],
    device const float* gradients [[buffer(3)]],
    device const float* hessians [[buffer(4)]],
    device const float* weights [[buffer(5)]],
    device float2* out_var [[buffer(6)]],  // dd variance per leaf
    constant MetalPGBMVarParams& p [[buffer(7)]],
    uint leaf [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  if (leaf >= p.n_leaves) return;
  const uint beg = uint(leaf_begin[leaf]);
  const uint cnt = uint(leaf_count[leaf]);
  if (cnt <= 1u) {
    if (tid == 0u) out_var[leaf] = float2(0.0f, 0.0f);
    return;
  }

  dd acc_g = {0.0f, 0.0f};
  dd acc_h = {0.0f, 0.0f};
  dd acc_w = {0.0f, 0.0f};
  dd acc_w2 = {0.0f, 0.0f};
  if (p.has_weights == 0u) {
    for (uint j = tid; j < cnt; j += 256u) {
      int r = indices[beg + j];
      acc_g = dd_add(acc_g, dd_from_f(gradients[r]));
      acc_h = dd_add(acc_h, dd_from_f(hessians[r]));
    }
  } else {
    for (uint j = tid; j < cnt; j += 256u) {
      int r = indices[beg + j];
      float wf = weights[r];
      if (wf > 0.0f && isfinite(wf)) {
        dd wd = dd_from_f(wf);
        acc_g = dd_add(acc_g, dd_from_f(gradients[r]));
        acc_h = dd_add(acc_h, dd_from_f(hessians[r]));
        acc_w = dd_add(acc_w, wd);
        acc_w2 = dd_add(acc_w2, dd_mul(wd, wd));
      }
    }
  }

  threadgroup float sh_hi[256];
  threadgroup float sh_lo[256];
  threadgroup float tg_params[10];  // [0..1]=mu_g, [2..3]=mu_h, [4..5]=r, [6..7]=denom, [8]=valid
  dd sum_g = tg_reduce_dd_256(acc_g, tid, sh_hi, sh_lo);
  dd sum_h = tg_reduce_dd_256(acc_h, tid, sh_hi, sh_lo);
  dd sum_w = (p.has_weights == 0u) ? dd_from_f(float(cnt)) : tg_reduce_dd_256(acc_w, tid, sh_hi, sh_lo);
  dd sum_w2 = (p.has_weights == 0u) ? dd_from_f(float(cnt)) : tg_reduce_dd_256(acc_w2, tid, sh_hi, sh_lo);

  if (tid == 0u) {
    tg_params[8] = 0.0f;
    if (sum_w.hi > 0.0f) {
      dd inv_w = dd_div(dd_from_f(1.0f), sum_w);
      dd denom_w = dd_sub(sum_w, dd_mul(sum_w2, inv_w));
      if (denom_w.hi > 1e-15f) {
        dd mu_g = dd_mul(sum_g, inv_w);
        dd mu_h = dd_mul(sum_h, inv_w);
        dd l2 = {p.lambda_l2_hi, p.lambda_l2_lo};
        dd h_hat = dd_add(mu_h, dd_mul(l2, inv_w));
        if (fabs(h_hat.hi) > 1e-15f) {
          dd r_val = dd_div(mu_g, h_hat);
          dd denom = dd_mul(denom_w, dd_mul(h_hat, h_hat));
          if (denom.hi > 0.0f) {
            tg_params[0] = mu_g.hi; tg_params[1] = mu_g.lo;
            tg_params[2] = mu_h.hi; tg_params[3] = mu_h.lo;
            tg_params[4] = r_val.hi; tg_params[5] = r_val.lo;
            tg_params[6] = denom.hi; tg_params[7] = denom.lo;
            tg_params[8] = 1.0f;
          }
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tg_params[8] == 0.0f) {
    if (tid == 0u) out_var[leaf] = float2(0.0f, 0.0f);
    return;
  }

  dd mu_g = {tg_params[0], tg_params[1]};
  dd mu_h = {tg_params[2], tg_params[3]};
  dd r_val = {tg_params[4], tg_params[5]};
  dd acc_sq = {0.0f, 0.0f};
  if (p.has_weights == 0u) {
    for (uint j = tid; j < cnt; j += 256u) {
      int r = indices[beg + j];
      dd dg = dd_sub(dd_from_f(gradients[r]), mu_g);
      dd dh = dd_sub(dd_from_f(hessians[r]), mu_h);
      dd d = dd_sub(dg, dd_mul(r_val, dh));
      acc_sq = dd_add(acc_sq, dd_mul(d, d));
    }
  } else {
    for (uint j = tid; j < cnt; j += 256u) {
      int r = indices[beg + j];
      float wf = weights[r];
      if (wf > 0.0f && isfinite(wf)) {
        dd wd = dd_from_f(wf);
        dd inv_wi = dd_div(dd_from_f(1.0f), wd);
        dd dg = dd_sub(dd_mul(dd_from_f(gradients[r]), inv_wi), mu_g);
        dd dh = dd_sub(dd_mul(dd_from_f(hessians[r]), inv_wi), mu_h);
        dd d = dd_sub(dg, dd_mul(r_val, dh));
        acc_sq = dd_add(acc_sq, dd_mul(wd, dd_mul(d, d)));
      }
    }
  }

  dd sum_sq = tg_reduce_dd_256(acc_sq, tid, sh_hi, sh_lo);
  if (tid == 0u) {
    dd denom = {tg_params[6], tg_params[7]};
    dd v = dd_div(sum_sq, denom);
    if (isfinite(v.hi) && v.hi > 0.0f) {
      out_var[leaf] = float2(v.hi, v.lo);
    } else {
      out_var[leaf] = float2(0.0f, 0.0f);
    }
  }
}

// =========================================================================
// 3. RefitTree: Partitioned Leaf Reduction & Leaf-Pred Tiled Count/Reduce/Scatter
// =========================================================================
struct MetalRefitPartParams {
  uint n_leaves;
  uint pad0;
  uint pad1;
  uint pad2;
};

kernel void refit_reduce_partitioned(
    device const int* indices [[buffer(0)]],
    device const int* leaf_begin [[buffer(1)]],
    device const int* leaf_count [[buffer(2)]],
    device const float* gradients [[buffer(3)]],
    device const float* hessians [[buffer(4)]],
    device float2* out_gh [[buffer(5)]],
    constant MetalRefitPartParams& p [[buffer(6)]],
    uint leaf [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  if (leaf >= p.n_leaves) return;
  const uint beg = uint(leaf_begin[leaf]);
  const uint cnt = uint(leaf_count[leaf]);
  dd acc_g = {0.0f, 0.0f};
  dd acc_h = {0.0f, 0.0f};
  for (uint j = tid; j < cnt; j += 256u) {
    int r = indices[beg + j];
    acc_g = dd_add(acc_g, dd_from_f(gradients[r]));
    acc_h = dd_add(acc_h, dd_from_f(hessians[r]));
  }
  threadgroup float sh_hi[256];
  threadgroup float sh_lo[256];
  dd tot_g = tg_reduce_dd_256(acc_g, tid, sh_hi, sh_lo);
  dd tot_h = tg_reduce_dd_256(acc_h, tid, sh_hi, sh_lo);
  if (tid == 0u) {
    out_gh[leaf * 2u + 0u] = float2(tot_g.hi, tot_g.lo);
    out_gh[leaf * 2u + 1u] = float2(tot_h.hi, tot_h.lo);
  }
}

struct MetalRefitTileParams {
  uint num_data;
  uint n_leaves;
  uint tile_size;
  uint num_tiles;
};

kernel void refit_tile_count_and_reduce(
    device const int* leaf_pred [[buffer(0)]],
    device atomic_uint* tile_counts [[buffer(1)]],
    constant MetalRefitTileParams& p [[buffer(2)]],
    uint tile [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  if (tile >= p.num_tiles) return;
  const uint start = tile * p.tile_size;
  const uint end = min(start + p.tile_size, p.num_data);
  const ulong base = ulong(tile) * ulong(p.n_leaves);
  for (uint i = start + tid; i < end; i += 256u) {
    uint lf = uint(leaf_pred[i]);
    if (lf < p.n_leaves) {
      atomic_fetch_add_explicit(&tile_counts[base + lf], 1u, memory_order_relaxed);
    }
  }
}

kernel void refit_tile_scatter_mut(
    device const int* leaf_pred [[buffer(0)]],
    device uint* tile_cursors [[buffer(1)]],
    device int* out_indices [[buffer(2)]],
    constant MetalRefitTileParams& p [[buffer(3)]],
    uint tile [[thread_position_in_grid]]) {
  if (tile >= p.num_tiles) return;
  const uint start = tile * p.tile_size;
  const uint end = min(start + p.tile_size, p.num_data);
  device uint* cur = tile_cursors + ulong(tile) * ulong(p.n_leaves);
  for (uint i = start; i < end; ++i) {
    uint lf = uint(leaf_pred[i]);
    if (lf < p.n_leaves) {
      uint dst = cur[lf]++;
      out_indices[dst] = int(i);
    }
  }
}

// =========================================================================
// 4. Honest Trees: GPU Exact HonestMix64 Split + GPU Route & Leaf Reduce
// =========================================================================
inline ulong honest_mix64(ulong x) {
  x += 0x9e3779b97f4a7c15ul;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ul;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebul;
  return x ^ (x >> 31);
}

struct MetalHonestSplitParams {
  uint active_cnt;
  uint has_orig_indices;
  uint tile_size;
  uint num_tiles;
  uint key_base_lo;
  uint key_base_hi;
  uint est_thresh_lo;
  uint est_thresh_hi;
};

kernel void honest_split_count_tiles(
    device const int* orig_indices [[buffer(0)]],
    device uint* tile_est_cnt [[buffer(1)]],
    device uint* tile_str_cnt [[buffer(2)]],
    constant MetalHonestSplitParams& p [[buffer(3)]],
    uint tile [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  if (tile >= p.num_tiles) return;
  const uint start = tile * p.tile_size;
  const uint end = min(start + p.tile_size, p.active_cnt);
  const ulong key_base = (ulong(p.key_base_hi) << 32) | ulong(p.key_base_lo);
  const ulong est_thresh = (ulong(p.est_thresh_hi) << 32) | ulong(p.est_thresh_lo);

  uint ce = 0u;
  uint cs = 0u;
  for (uint i = start + tid; i < end; i += 256u) {
    int row = (p.has_orig_indices != 0u) ? orig_indices[i] : int(i);
    ulong h = honest_mix64(key_base ^ (ulong(uint(row)) * 0x9e3779b97f4a7c15ul));
    if (h < est_thresh) ++ce;
    else ++cs;
  }
  threadgroup uint tg_e[256];
  threadgroup uint tg_s[256];
  tg_e[tid] = ce;
  tg_s[tid] = cs;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint off = 128u; off > 0u; off >>= 1) {
    if (tid < off) {
      tg_e[tid] += tg_e[tid + off];
      tg_s[tid] += tg_s[tid + off];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    tile_est_cnt[tile] = tg_e[0];
    tile_str_cnt[tile] = tg_s[0];
  }
}

kernel void honest_split_scatter_tiles(
    device const int* orig_indices [[buffer(0)]],
    device const uint* tile_est_off [[buffer(1)]],
    device const uint* tile_str_off [[buffer(2)]],
    device int* out_est [[buffer(3)]],
    device int* out_str [[buffer(4)]],
    constant MetalHonestSplitParams& p [[buffer(5)]],
    uint tile [[thread_position_in_grid]]) {
  if (tile >= p.num_tiles) return;
  const uint start = tile * p.tile_size;
  const uint end = min(start + p.tile_size, p.active_cnt);
  const ulong key_base = (ulong(p.key_base_hi) << 32) | ulong(p.key_base_lo);
  const ulong est_thresh = (ulong(p.est_thresh_hi) << 32) | ulong(p.est_thresh_lo);
  uint pe = tile_est_off[tile];
  uint ps = tile_str_off[tile];
  for (uint i = start; i < end; ++i) {
    int row = (p.has_orig_indices != 0u) ? orig_indices[i] : int(i);
    ulong h = honest_mix64(key_base ^ (ulong(uint(row)) * 0x9e3779b97f4a7c15ul));
    if (h < est_thresh) {
      out_est[pe++] = row;
    } else {
      out_str[ps++] = row;
    }
  }
}

struct MetalHonestNodeDesc {
  uint gpu_feat;
  uint is_categorical;
  uint threshold_bin;
  uint missing_type;
  uint default_bin;
  uint max_bin;
  uint default_left;
  uint cat_bitset_off;
  int left_child;
  int right_child;
  uint pad0;
  uint pad1;
};

struct MetalHonestRouteParams {
  uint n_est;
  uint n_leaves;
  uint n_pad;
  uint has_hessians;
  uint tile_size;
  uint num_tiles;
  float scale_g;
  float scale_h;
};

kernel void honest_route_and_reduce_tiles(
    device const uchar* col_bins [[buffer(0)]],
    device const MetalHonestNodeDesc* nodes [[buffer(1)]],
    device const uint* cat_bitsets [[buffer(2)]],
    device const int* est_indices [[buffer(3)]],
    device const float* gradients [[buffer(4)]],
    device const float* hessians [[buffer(5)]],
    device int* out_leaf_ids [[buffer(6)]],
    device atomic_uint* leaf_cnt [[buffer(7)]],
    device atomic_uint* leaf_qg [[buffer(8)]],  // 2 uint32s per leaf (int64)
    device atomic_uint* leaf_qh [[buffer(9)]],  // 2 uint32s per leaf (int64)
    constant MetalHonestRouteParams& p [[buffer(10)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= p.n_est) return;
  int row = est_indices[gid];
  int node = 0;
  if (p.n_leaves > 1u) {
    while (node >= 0) {
      MetalHonestNodeDesc node_desc = nodes[node];
      uint b = uint(col_bins[ulong(node_desc.gpu_feat) * ulong(p.n_pad) + ulong(uint(row))]);
      bool go_left = false;
      if (node_desc.is_categorical != 0u) {
        uint w = cat_bitsets[node_desc.cat_bitset_off + (b >> 5)];
        go_left = ((w & (1u << (b & 31u))) != 0u);
      } else {
        if ((node_desc.missing_type == 1u && b == node_desc.default_bin) ||
            (node_desc.missing_type == 2u && b == node_desc.max_bin)) {
          go_left = (node_desc.default_left != 0u);
        } else {
          go_left = (b <= node_desc.threshold_bin);
        }
      }
      node = go_left ? node_desc.left_child : node_desc.right_child;
    }
    node = ~node;
  }
  out_leaf_ids[gid] = node;
  uint lf = uint(node);
  if (lf < p.n_leaves) {
    atomic_fetch_add_explicit(&leaf_cnt[lf], 1u, memory_order_relaxed);
    long qg = long(rint(gradients[row] * p.scale_g));
    long qh = (p.has_hessians != 0u) ? long(rint(hessians[row] * p.scale_h)) : 1L;
    dev_atomic_add_i64(&leaf_qg[ulong(lf) * 2ul], qg);
    dev_atomic_add_i64(&leaf_qh[ulong(lf) * 2ul], qh);
  }
}

// =========================================================================
// 5. Leaf Quantile Renewal (L1 / Quantile / MAPE / Multi-Quantile)
// =========================================================================
struct MetalQuantileGatherParams {
  uint total_rows;
  uint num_targets;
  uint score_stride;
  uint has_weights;
  uint has_bag_mapper;
  uint is_mape;
  uint pad0;
  uint pad1;
};

struct MetalQuantileJobDesc {
  uint begin;
  uint count;
  uint target_idx;
  uint rank1;
  uint rank2;
  uint is_weighted;
  float alpha;
  float weight_scale;
};

kernel void leaf_gather_res_u64(
    device const int* indices [[buffer(0)]],
    device const float* labels [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device const ulong* score_bits [[buffer(3)]],
    device const int* bag_mapper [[buffer(4)]],
    device ulong* out_keys [[buffer(5)]],
    device float* out_weights [[buffer(6)]],
    constant MetalQuantileGatherParams& p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint pos = gid.x;
  uint t = gid.y;
  if (pos >= p.total_rows || t >= p.num_targets) return;
  int row = indices[pos];
  int r = (p.has_bag_mapper != 0u) ? bag_mapper[row] : row;
  float y = labels[r];
  dd sc = fp64_bits_to_dd(score_bits[ulong(t) * ulong(p.score_stride) + ulong(uint(r))]);
  dd res = dd_sub(dd_from_f(y), sc);
  ulong bits = dd_to_fp64_bits(res);
  ulong out_idx = ulong(t) * ulong(p.total_rows) + ulong(pos);
  out_keys[out_idx] = fp64_bits_to_sortable_key(bits);
  if (p.has_weights != 0u || p.is_mape != 0u) {
    float w = (p.has_weights != 0u) ? weights[r] : 1.0f;
    if (p.is_mape != 0u) {
      float raw_w = w;
      w = (1.0f / max(1.0f, fabs(y))) * raw_w;
      if (raw_w > 0.0f && !(w > 0.0f)) {
        w = as_type<float>(0x00000001u);  // FLT_TRUE_MIN: smaller than any representable positive weight
      }
    }
    out_weights[out_idx] = w;
  }
}

kernel void leaf_radix_select_unweighted(
    device const ulong* keys_all [[buffer(0)]],
    device const MetalQuantileJobDesc* jobs [[buffer(1)]],
    device ulong* out_k1_k2 [[buffer(2)]],  // [2 * job + 0] = k1, [2 * job + 1] = k2
    constant uint& total_rows [[buffer(3)]],
    uint job_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  MetalQuantileJobDesc jd = jobs[job_id];
  if (jd.count == 0u) {
    if (tid == 0u) {
      out_k1_k2[job_id * 2u + 0u] = 0ul;
      out_k1_k2[job_id * 2u + 1u] = 0ul;
    }
    return;
  }
  device const ulong* keys = keys_all + ulong(jd.target_idx) * ulong(total_rows) + ulong(jd.begin);

  threadgroup atomic_uint hist[256];
  threadgroup uint tg_win_byte;
  threadgroup uint tg_below;

  for (uint which = 0u; which < 2u; ++which) {
    if (which == 1u && jd.rank2 == jd.rank1) {
      if (tid == 0u) out_k1_k2[job_id * 2u + 1u] = out_k1_k2[job_id * 2u + 0u];
      break;
    }
    uint target_rank = (which == 0u) ? jd.rank1 : jd.rank2;
    ulong prefix = 0ul;
    ulong mask = 0ul;
    for (int pass = 0; pass < 8; ++pass) {
      uint shift = uint((7 - pass) * 8);
      atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint j = tid; j < jd.count; j += 256u) {
        ulong k = keys[j];
        if ((k & mask) == prefix) {
          uint b = uint((k >> shift) & 0xFFULL);
          atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0u) {
        uint acc = 0u;
        uint win = 255u;
        for (uint b = 0u; b < 256u; ++b) {
          uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
          if (acc + c > target_rank) {
            win = b;
            break;
          }
          acc += c;
        }
        tg_win_byte = win;
        tg_below = acc;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      target_rank -= tg_below;
      prefix |= (ulong(tg_win_byte) << shift);
      mask |= (0xFFULL << shift);
    }
    if (tid == 0u) {
      out_k1_k2[job_id * 2u + which] = prefix;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Weighted radix select (exact 64-bit fixed-point cumulative weight buckets, ~9 KB TG mem).
struct MetalWeightedSelectOut {
  ulong k1;        // max key strictly below k2 (or k2 if tied/first)
  ulong k2;        // first key where cumulative weight > threshold
  uint cnt_below;
  uint cnt_eq;
  uint cnt_active;
  uint pad0;
  float w_below_hi;
  float w_below_lo;
  float w_eq_hi;
  float w_eq_lo;
  float w_tot_hi;
  float w_tot_lo;
};

kernel void leaf_radix_select_weighted(
    device const ulong* keys_all [[buffer(0)]],
    device const float* weights_all [[buffer(1)]],
    device const MetalQuantileJobDesc* jobs [[buffer(2)]],
    device MetalWeightedSelectOut* out_res [[buffer(3)]],
    constant uint& total_rows [[buffer(4)]],
    uint job_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  MetalQuantileJobDesc jd = jobs[job_id];
  if (jd.count == 0u) {
    if (tid == 0u) {
      out_res[job_id] = {0ul, 0ul, 0u, 0u, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    return;
  }
  const ulong base = ulong(jd.target_idx) * ulong(total_rows) + ulong(jd.begin);
  device const ulong* keys = keys_all + base;
  device const float* ws = weights_all + base;

  // Step 1: Compute exact total weight in dd & max weight for 64-bit quantization.
  dd acc_w = {0.0f, 0.0f};
  float max_w = 0.0f;
  for (uint j = tid; j < jd.count; j += 256u) {
    float w = ws[j];
    if (jd.is_weighted == 2u && w <= 0.0f) continue;
    acc_w = dd_add(acc_w, dd_from_f(w));
    if (w > max_w) max_w = w;
  }
  threadgroup float sh_hi[256];
  threadgroup float sh_lo[256];
  dd tot_w = tg_reduce_dd_256(acc_w, tid, sh_hi, sh_lo);

  sh_hi[tid] = max_w;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint off = 128u; off > 0u; off >>= 1) {
    if (tid < off && sh_hi[tid + off] > sh_hi[tid]) sh_hi[tid] = sh_hi[tid + off];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float g_max_w = sh_hi[0];
  const float q_scale = (g_max_w > 0.0f) ? (1099511627776.0f / max(g_max_w * float(jd.count), g_max_w)) : 1.0f;

  threadgroup atomic_uint w_lo[256];
  threadgroup atomic_uint w_hi[256];
  threadgroup uint tg_win_byte;
  threadgroup ulong tg_rem_thresh[1];
  threadgroup ulong tg_max_below[256];

  // Quantize total threshold into uint64.
  ulong q_tot = 0ul;
  for (uint j = tid; j < jd.count; j += 256u) {
    float wv = ws[j];
    if (jd.is_weighted == 2u && wv <= 0.0f) continue;
    ulong qw = ulong(max(0.0f, rint(wv * q_scale)));
    q_tot += qw;
  }
  tg_max_below[tid] = q_tot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint off = 128u; off > 0u; off >>= 1) {
    if (tid < off) tg_max_below[tid] += tg_max_below[tid + off];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    ulong tot_q = tg_max_below[0];
    // Target cumulative weight strictly > threshold = tot_q * alpha
    tg_rem_thresh[0] = ulong(double_approx_mul_u64(tot_q, jd.alpha));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  ulong prefix = 0ul;
  ulong mask = 0ul;
  ulong rem_thresh = tg_rem_thresh[0];
  for (int pass = 0; pass < 8; ++pass) {
    uint shift = uint((7 - pass) * 8);
    atomic_store_explicit(&w_lo[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&w_hi[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < jd.count; j += 256u) {
      float wv = ws[j];
      if (jd.is_weighted == 2u && wv <= 0.0f) continue;
      ulong k = keys[j];
      if ((k & mask) == prefix) {
        uint b = uint((k >> shift) & 0xFFULL);
        ulong qw = ulong(max(0.0f, rint(wv * q_scale)));
        tg_atomic_add_u64(&w_lo[b], &w_hi[b], qw);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      ulong acc = 0ul;
      uint win = 255u;
      for (uint b = 0u; b < 256u; ++b) {
        ulong bw = ulong(atomic_load_explicit(&w_lo[b], memory_order_relaxed)) |
                   (ulong(atomic_load_explicit(&w_hi[b], memory_order_relaxed)) << 32);
        if (acc + bw > rem_thresh) {
          win = b;
          break;
        }
        acc += bw;
      }
      tg_win_byte = win;
      tg_rem_thresh[0] = (rem_thresh > acc) ? (rem_thresh - acc) : 0ul;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rem_thresh = tg_rem_thresh[0];
    prefix |= (ulong(tg_win_byte) << shift);
    mask |= (0xFFULL << shift);
  }

  // Final pass: exact dd weights below & equal to `prefix`, plus exact max key < prefix!
  dd w_bel = {0.0f, 0.0f};
  dd w_eq = {0.0f, 0.0f};
  uint c_bel = 0u;
  uint c_eq = 0u;
  uint c_act = 0u;
  ulong max_bel = 0ul;
  bool has_bel = false;
  for (uint j = tid; j < jd.count; j += 256u) {
    float wv = ws[j];
    if (jd.is_weighted == 2u && wv <= 0.0f) continue;
    ++c_act;
    ulong k = keys[j];
    if (k < prefix) {
      w_bel = dd_add(w_bel, dd_from_f(wv));
      ++c_bel;
      if (!has_bel || k > max_bel) {
        max_bel = k;
        has_bel = true;
      }
    } else if (k == prefix) {
      w_eq = dd_add(w_eq, dd_from_f(wv));
      ++c_eq;
    }
  }
  dd tot_bel = tg_reduce_dd_256(w_bel, tid, sh_hi, sh_lo);
  dd tot_eq = tg_reduce_dd_256(w_eq, tid, sh_hi, sh_lo);

  // Reduce c_bel, c_eq, c_act, and max_bel across 256 threads.
  threadgroup uint tg_cb[256];
  threadgroup uint tg_ce[256];
  threadgroup uint tg_ca[256];
  tg_cb[tid] = c_bel;
  tg_ce[tid] = c_eq;
  tg_ca[tid] = c_act;
  tg_max_below[tid] = has_bel ? max_bel : 0ul;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint off = 128u; off > 0u; off >>= 1) {
    if (tid < off) {
      if (tg_cb[tid + off] > 0u) {
        if (tg_cb[tid] == 0u || tg_max_below[tid + off] > tg_max_below[tid]) {
          tg_max_below[tid] = tg_max_below[tid + off];
        }
      }
      tg_cb[tid] += tg_cb[tid + off];
      tg_ce[tid] += tg_ce[tid + off];
      tg_ca[tid] += tg_ca[tid + off];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    out_res[job_id] = {
      (tg_cb[0] > 0u) ? tg_max_below[0] : prefix,
      prefix,
      tg_cb[0],
      tg_ce[0],
      tg_ca[0],
      0u,
      tot_bel.hi, tot_bel.lo,
      tot_eq.hi, tot_eq.lo,
      tot_w.hi, tot_w.lo
    };
  }
}

// =========================================================================
// 6. Piecewise-Linear Split-Gain (GBDT-PL) GPU Normal-Equation Bin Histograms
// =========================================================================
struct MetalPLFeatDesc {
  uint bins_col_idx;
  uint num_bins;
  uint dim;
  uint stride;
  uint hist_offset;
  uint pad0;
  uint pad1;
  uint pad2;
  uint basis_raw_cols[12];
};

struct MetalPLHistParams {
  uint leaf_cnt;
  uint n_rows;
  uint num_eval_feats;
  uint is_constant_hessian;
  float scale_g;
  float scale_h;
  uint pad0;
  uint pad1;
};

// Bit-exact deterministic 1-thread-per-row normal-equation bin histogram using 64-bit
// fixed-point integer atomics (associative & commutative, zero TG memory, zero stack spill).
kernel void pl_build_bin_hist(
    device const uchar* bins_cols [[buffer(0)]],
    device const float* std_raw_cols [[buffer(1)]],
    device const int* leaf_rows [[buffer(2)]],
    device const float* gradients [[buffer(3)]],
    device const float* hessians [[buffer(4)]],
    device const MetalPLFeatDesc* descs [[buffer(5)]],
    device atomic_uint* hist_i64 [[buffer(6)]],
    constant MetalPLHistParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]]) {
  const uint fi = tgid.x;
  const uint k = tgid.y * 256u + tid2.x;
  if (fi >= p.num_eval_feats || k >= p.leaf_cnt) return;

  const MetalPLFeatDesc d = descs[fi];
  const ulong n_rows = ulong(p.n_rows);
  const uint row = uint(leaf_rows[k]);
  const uint bin = uint(bins_cols[ulong(d.bins_col_idx) * n_rows + ulong(row)]);
  if (bin >= d.num_bins) return;

  const uint dim = d.dim;
  const uint nbasis = dim - 1u;
  const uint tri = (dim * (dim + 1u)) >> 1;
  const ulong base = (ulong(d.hist_offset) + ulong(bin) * ulong(d.stride)) * 2ul;

  const float g = gradients[row];
  const float h = (p.is_constant_hessian != 0u) ? 1.0f : hessians[row];
  dev_atomic_add_i64(&hist_i64[base + 0ul], 1L);
  dev_atomic_add_i64(&hist_i64[base + 2ul], long(rint(g * p.scale_g)));
  dev_atomic_add_i64(&hist_i64[base + 4ul], long(rint(h * p.scale_h)));

  float z[13];
  for (uint r = 0u; r < nbasis; ++r) {
    float zv = std_raw_cols[ulong(d.basis_raw_cols[r]) * n_rows + ulong(row)];
    if (!isfinite(zv)) return;
    z[r] = zv;
  }
  z[nbasis] = 1.0f;
  dev_atomic_add_i64(&hist_i64[base + 6ul], 1L);

  uint idx = 4u;
  for (uint r = 0u; r < dim; ++r) {
    float zr = z[r];
    dev_atomic_add_i64(&hist_i64[base + ulong(4u + tri + r) * 2ul], long(rint((zr * g) * p.scale_g)));
    float zrh = zr * h;
    for (uint c = r; c < dim; ++c) {
      dev_atomic_add_i64(&hist_i64[base + ulong(idx) * 2ul], long(rint((zrh * z[c]) * p.scale_h)));
      ++idx;
    }
  }
}
)MSL";

// Helper function used inside MSL (must be declared before leaf_radix_select_weighted).
static const char* GetMetalLeafOpsShaderSource() {
  static std::string src = []() {
    std::string s(kMetalLeafOpsShaderSource);
    const std::string helper = R"MSL(
inline ulong double_approx_mul_u64(ulong v, float a) {
  float hi = float(v >> 20);
  float lo = float(v & 0xFFFFFULL);
  float p_hi = hi * a;
  ulong r_hi = ulong(max(0.0f, p_hi)) << 20;
  float rem_hi = (p_hi - floor(p_hi)) * 1048576.0f;
  ulong r_lo = ulong(max(0.0f, rem_hi + lo * a));
  return r_hi + r_lo;
}
)MSL";
    const std::string anchor = "struct MetalWeightedSelectOut";
    const size_t pos = s.find(anchor);
    if (pos != std::string::npos) {
      s.insert(pos, helper);
    }
    return s;
  }();
  return src.c_str();
}

inline void DoubleToDDLocal(double x, float* hi, float* lo) {
  const float h = static_cast<float>(x);
  const float l = static_cast<float>(x - static_cast<double>(h));
  *hi = h;
  *lo = l;
}

inline double SortableKeyToDouble(uint64_t key) {
  const uint64_t bits = ((key >> 63) != 0ULL) ? (key ^ (1ULL << 63)) : ~key;
  double v = 0.0;
  std::memcpy(&v, &bits, sizeof(double));
  return v;
}

inline void CheckLeafOpsCmd(id<MTLCommandBuffer> cmd, const char* context) {
  if (cmd.status != MTLCommandBufferStatusCompleted) {
    const char* err = (cmd.error != nil && cmd.error.localizedDescription != nil)
                          ? [cmd.error.localizedDescription UTF8String]
                          : "unknown Metal error";
    Log::Fatal("%s: Metal command buffer failed: %s", context, err);
  }
}

id<MTLBuffer> TryWrapReadOnlyNoCopyLO(id<MTLDevice> dev,
                                      const void* ptr,
                                      size_t byte_len,
                                      NSUInteger* out_offset) {
  *out_offset = 0;
  if (ptr == nullptr || byte_len < 4096) return nil;
  const size_t page_sz = static_cast<size_t>(vm_page_size);
  if (page_sz == 0) return nil;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  const uintptr_t page_start = addr & ~(page_sz - 1u);
  const size_t head = static_cast<size_t>(addr - page_start);
  const size_t span = (head + byte_len + page_sz - 1u) & ~(page_sz - 1u);
  if (span > static_cast<size_t>([dev maxBufferLength])) return nil;
  id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:reinterpret_cast<void*>(page_start)
                                             length:span
                                            options:MTLResourceStorageModeShared
                                        deallocator:nil];
  if (buf != nil) {
    *out_offset = static_cast<NSUInteger>(head);
  }
  return buf;
}

id<MTLBuffer> NewSharedCopyLO(id<MTLDevice> dev, const void* ptr, size_t bytes) {
  const size_t len = std::max<size_t>(16, bytes);
  id<MTLBuffer> buf = [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
  if (buf == nil) return nil;
  if (bytes > 0 && ptr != nullptr) {
    std::memcpy([buf contents], ptr, bytes);
  } else {
    std::memset([buf contents], 0, len);
  }
  return buf;
}

id<MTLBuffer> EnsureSharedLO(id<MTLDevice> dev, id<MTLBuffer> __strong* slot, size_t bytes) {
  const size_t len = std::max<size_t>(16, bytes);
  if (*slot != nil && [*slot length] >= len) {
    return *slot;
  }
  id<MTLBuffer> buf = [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
  if (buf != nil) {
    *slot = buf;
  }
  return buf;
}

id<MTLBuffer> MakePrivateCopyLO(id<MTLDevice> dev,
                                id<MTLCommandQueue> queue,
                                const void* ptr,
                                size_t bytes) {
  const size_t len = std::max<size_t>(16, bytes);
  id<MTLBuffer> stage = NewSharedCopyLO(dev, ptr, bytes);
  if (stage == nil) return nil;
  id<MTLBuffer> priv = [dev newBufferWithLength:len options:MTLResourceStorageModePrivate];
  if (priv == nil) return stage;
  @autoreleasepool {
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    [blit copyFromBuffer:stage sourceOffset:0 toBuffer:priv destinationOffset:0 size:len];
    [blit endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    CheckLeafOpsCmd(cmd, "MetalLeafOps(upload_private)");
  }
  return priv;
}

struct MetalWeightedSelectOutHost {
  uint64_t k1;
  uint64_t k2;
  uint32_t cnt_below;
  uint32_t cnt_eq;
  uint32_t cnt_active;
  uint32_t pad0;
  float w_below_hi;
  float w_below_lo;
  float w_eq_hi;
  float w_eq_lo;
  float w_tot_hi;
  float w_tot_lo;
};
static_assert(sizeof(MetalWeightedSelectOutHost) == 56,
              "MetalWeightedSelectOutHost layout must match MSL MetalWeightedSelectOut");

void BuildPLBasisForFeature(const std::vector<int>& ancestors,
                            int cand_feat,
                            bool is_num,
                            int max_basis,
                            std::vector<int>* out_basis) {
  out_basis->clear();
  const size_t recent_start = (static_cast<int>(ancestors.size()) > max_basis)
                                  ? (ancestors.size() - static_cast<size_t>(max_basis))
                                  : 0;
  if (is_num) {
    bool already_in = false;
    for (size_t i = recent_start; i < ancestors.size(); ++i) {
      if (ancestors[i] == cand_feat) {
        already_in = true;
        break;
      }
    }
    if (already_in) {
      for (size_t i = recent_start; i < ancestors.size(); ++i) out_basis->push_back(ancestors[i]);
    } else {
      const int keep_ancestor = std::max(0, max_basis - 1);
      const size_t start = (static_cast<int>(ancestors.size()) > keep_ancestor)
                               ? (ancestors.size() - static_cast<size_t>(keep_ancestor))
                               : 0;
      for (size_t i = start; i < ancestors.size(); ++i) out_basis->push_back(ancestors[i]);
      out_basis->push_back(cand_feat);
    }
  } else {
    for (size_t i = recent_start; i < ancestors.size(); ++i) out_basis->push_back(ancestors[i]);
  }
}

}  // namespace

struct MetalLeafOps::Impl {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  bool ready = false;

  id<MTLComputePipelineState> pso_breiman = nil;
  id<MTLComputePipelineState> pso_pgbm_var = nil;
  id<MTLComputePipelineState> pso_refit_part = nil;
  id<MTLComputePipelineState> pso_refit_tile_cnt = nil;
  id<MTLComputePipelineState> pso_refit_tile_scat = nil;
  id<MTLComputePipelineState> pso_honest_cnt = nil;
  id<MTLComputePipelineState> pso_honest_scat = nil;
  id<MTLComputePipelineState> pso_honest_route = nil;
  id<MTLComputePipelineState> pso_q_gather = nil;
  id<MTLComputePipelineState> pso_q_unw = nil;
  id<MTLComputePipelineState> pso_q_w = nil;
  id<MTLComputePipelineState> pso_pl_hist = nil;

  // Persistent scratch buffers (grown on demand)
  id<MTLBuffer> scratch_keys = nil;
  id<MTLBuffer> scratch_w = nil;
  id<MTLBuffer> scratch_out = nil;
  id<MTLBuffer> scratch_pl_hist = nil;
  id<MTLBuffer> scratch_pl_rows = nil;
  id<MTLBuffer> scratch_refit_tcnt = nil;
  id<MTLBuffer> scratch_honest_est = nil;
  id<MTLBuffer> scratch_honest_str = nil;
  id<MTLBuffer> scratch_honest_leaf_ids = nil;

  // Piecewise-linear (GBDT-PL) dataset cache
  const Dataset* pl_ds = nullptr;
  uint64_t pl_version = 0;
  data_size_t pl_nrows = 0;
  int pl_nfeats = 0;
  bool pl_all_u8 = false;
  std::vector<double> pl_mean;
  std::vector<double> pl_inv_std;
  double pl_max_abs_z = 1.0;
  std::vector<int> pl_feat_to_raw_col;
  std::vector<int> pl_feat_to_bin_col;
  std::vector<std::vector<uint8_t>> pl_bins_host;
  id<MTLBuffer> pl_raw_std_buf = nil;
  id<MTLBuffer> pl_bins_u8_buf = nil;

  bool EnsureReady() {
    if (ready) return true;
    auto& ctx = MetalContext::Instance();
    if (!ctx.IsAvailable()) return false;
    dev = (__bridge id<MTLDevice>)ctx.device();
    queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    const char* src = GetMetalLeafOpsShaderSource();
    auto get = [&](const char* name) {
      return (__bridge id<MTLComputePipelineState>)ctx.GetOrCreatePipeline(kMetalLeafOpsLibKey, src, name);
    };
    pso_breiman = get("renew_breiman_binary");
    pso_pgbm_var = get("compute_pgbm_leaf_variance");
    pso_refit_part = get("refit_reduce_partitioned");
    pso_refit_tile_cnt = get("refit_tile_count_and_reduce");
    pso_refit_tile_scat = get("refit_tile_scatter_mut");
    pso_honest_cnt = get("honest_split_count_tiles");
    pso_honest_scat = get("honest_split_scatter_tiles");
    pso_honest_route = get("honest_route_and_reduce_tiles");
    pso_q_gather = get("leaf_gather_res_u64");
    pso_q_unw = get("leaf_radix_select_unweighted");
    pso_q_w = get("leaf_radix_select_weighted");
    pso_pl_hist = get("pl_build_bin_hist");
    ready = (pso_breiman != nil && pso_pgbm_var != nil && pso_refit_part != nil &&
             pso_refit_tile_cnt != nil && pso_refit_tile_scat != nil &&
             pso_honest_cnt != nil && pso_honest_scat != nil && pso_honest_route != nil &&
             pso_q_gather != nil && pso_q_unw != nil && pso_q_w != nil && pso_pl_hist != nil);
    return ready;
  }

  bool EnsurePLDatasetCache(const Dataset* train_data) {
    const int n_feats = train_data->num_features();
    const data_size_t n_rows = train_data->num_data();
    if (pl_ds == train_data && pl_version == train_data->field_version() &&
        pl_nrows == n_rows && pl_nfeats == n_feats) {
      return pl_all_u8 && pl_bins_u8_buf != nil;
    }
    pl_ds = nullptr;
    pl_all_u8 = false;
    pl_mean.assign(static_cast<size_t>(n_feats), 0.0);
    pl_inv_std.assign(static_cast<size_t>(n_feats), 1.0);
    pl_feat_to_raw_col.assign(static_cast<size_t>(n_feats), -1);
    pl_feat_to_bin_col.assign(static_cast<size_t>(n_feats), -1);
    pl_bins_host.assign(static_cast<size_t>(n_feats), {});

    int num_raw_cols = 0;
    int num_bin_cols = 0;
    for (int f = 0; f < n_feats; ++f) {
      const BinMapper* bm = train_data->FeatureBinMapper(f);
      if (bm == nullptr) continue;
      if (bm->bin_type() == BinType::NumericalBin) {
        pl_feat_to_raw_col[static_cast<size_t>(f)] = num_raw_cols++;
      }
      if (bm->num_bin() >= 2) {
        if (bm->num_bin() > 256) {
          pl_all_u8 = false;
          return false;
        }
        pl_feat_to_bin_col[static_cast<size_t>(f)] = num_bin_cols++;
      }
    }

    const size_t max_buf = static_cast<size_t>([dev maxBufferLength]);
    const size_t raw_bytes = static_cast<size_t>(std::max(1, num_raw_cols)) * static_cast<size_t>(n_rows) * sizeof(float);
    const size_t bin_bytes = static_cast<size_t>(std::max(1, num_bin_cols)) * static_cast<size_t>(n_rows);
    if (raw_bytes > max_buf / 2 || bin_bytes > max_buf / 2) {
      pl_all_u8 = false;
      return false;
    }

    std::vector<float> raw_std_flat(static_cast<size_t>(std::max(1, num_raw_cols)) * static_cast<size_t>(n_rows), 0.0f);
    std::vector<uint8_t> bins_flat(static_cast<size_t>(std::max(1, num_bin_cols)) * static_cast<size_t>(n_rows), 0u);
    const int n_threads = std::max(1, OMP_NUM_THREADS());
    (void)n_threads;

    OMP_INIT_EX();
    #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
    for (int f = 0; f < n_feats; ++f) {
      OMP_LOOP_EX_BEGIN();
      const BinMapper* bm = train_data->FeatureBinMapper(f);
      if (bm == nullptr) continue;
      const int rc = pl_feat_to_raw_col[static_cast<size_t>(f)];
      if (rc >= 0) {
        const float* raw = train_data->raw_index(f);
        double v_min = std::numeric_limits<double>::infinity();
        double v_max = -std::numeric_limits<double>::infinity();
        double v_ref = 0.0;
        int64_t cnt = 0;
        for (data_size_t i = 0; i < n_rows; ++i) {
          const double v = static_cast<double>(raw[i]);
          if (!std::isfinite(v)) continue;
          if (cnt == 0) v_ref = v;
          if (v < v_min) v_min = v;
          if (v > v_max) v_max = v;
          ++cnt;
        }
        double mean = 0.0;
        double inv_std = 1.0;
        if (cnt >= 2) {
          double sum_d = 0.0;
          for (data_size_t i = 0; i < n_rows; ++i) {
            const double v = static_cast<double>(raw[i]);
            if (std::isfinite(v)) sum_d += (v - v_ref);
          }
          mean = v_ref + sum_d / static_cast<double>(cnt);
          double var_acc = 0.0;
          for (data_size_t i = 0; i < n_rows; ++i) {
            const double v = static_cast<double>(raw[i]);
            if (std::isfinite(v)) {
              const double d = v - mean;
              var_acc += d * d;
            }
          }
          const double std_v = std::sqrt(std::max<double>(0.0, var_acc / static_cast<double>(cnt)));
          const double scale = std::max<double>(1.0, std::max<double>(std::fabs(v_min), std::fabs(v_max)));
          inv_std = (std_v > 1e-12 * scale && std::isfinite(std_v)) ? (1.0 / std_v) : 1.0;
        }
        pl_mean[static_cast<size_t>(f)] = mean;
        pl_inv_std[static_cast<size_t>(f)] = inv_std;
        float* dst = raw_std_flat.data() + static_cast<size_t>(rc) * static_cast<size_t>(n_rows);
        for (data_size_t i = 0; i < n_rows; ++i) {
          const double v = static_cast<double>(raw[i]);
          dst[i] = std::isfinite(v) ? static_cast<float>((v - mean) * inv_std)
                                    : std::numeric_limits<float>::quiet_NaN();
        }
      }
      const int bc = pl_feat_to_bin_col[static_cast<size_t>(f)];
      if (bc >= 0) {
        std::unique_ptr<BinIterator> iter(train_data->FeatureIterator(f));
        if (iter != nullptr) {
          auto& hcol = pl_bins_host[static_cast<size_t>(f)];
          hcol.resize(static_cast<size_t>(n_rows));
          uint8_t* bdst = bins_flat.data() + static_cast<size_t>(bc) * static_cast<size_t>(n_rows);
          for (data_size_t i = 0; i < n_rows; ++i) {
            const uint8_t b = static_cast<uint8_t>(iter->Get(i));
            hcol[static_cast<size_t>(i)] = b;
            bdst[i] = b;
          }
        }
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();

    pl_raw_std_buf = MakePrivateCopyLO(dev, queue, raw_std_flat.data(), raw_bytes);
    pl_bins_u8_buf = MakePrivateCopyLO(dev, queue, bins_flat.data(), bin_bytes);
    double max_z = 1.0;
    for (float zv : raw_std_flat) {
      if (std::isfinite(zv)) {
        max_z = std::max<double>(max_z, std::fabs(static_cast<double>(zv)));
      }
    }
    pl_max_abs_z = max_z;
    if (pl_raw_std_buf == nil || pl_bins_u8_buf == nil) {
      pl_all_u8 = false;
      return false;
    }
    pl_ds = train_data;
    pl_version = train_data->field_version();
    pl_nrows = n_rows;
    pl_nfeats = n_feats;
    pl_all_u8 = true;
    return true;
  }
};

MetalLeafOps::MetalLeafOps() : impl_(new Impl()) {}
MetalLeafOps::~MetalLeafOps() = default;

void MetalLeafOps::ResetDataset() {
  impl_->pl_ds = nullptr;
  impl_->pl_version = 0;
  impl_->pl_nrows = 0;
  impl_->pl_nfeats = 0;
  impl_->pl_all_u8 = false;
  impl_->pl_mean.clear();
  impl_->pl_inv_std.clear();
  impl_->pl_feat_to_raw_col.clear();
  impl_->pl_feat_to_bin_col.clear();
  impl_->pl_bins_host.clear();
  impl_->pl_raw_std_buf = nil;
  impl_->pl_bins_u8_buf = nil;
}

bool MetalLeafOps::RenewBreimanBinary(const data_size_t* indices,
                                      const std::vector<data_size_t>& leaf_begin,
                                      const std::vector<data_size_t>& leaf_count,
                                      int n_leaves,
                                      data_size_t total_rows,
                                      const label_t* labels,
                                      const label_t* weights,
                                      const uint8_t* row_mult,
                                      const data_size_t* bag_mapper,
                                      data_size_t data_len,
                                      double label_w_neg,
                                      double label_w_pos,
                                      std::vector<double>* out_sum_wy,
                                      std::vector<double>* out_sum_w) {
  if (n_leaves <= 0 || total_rows < 4096 || indices == nullptr || labels == nullptr) {
    return false;
  }
  if (!impl_->EnsureReady()) return false;

  @autoreleasepool {
    id<MTLDevice> dev = impl_->dev;
    NSUInteger idx_off = 0, lbl_off = 0, w_off = 0, rm_off = 0, bm_off = 0;
    const size_t idx_bytes = static_cast<size_t>(total_rows) * sizeof(int32_t);
    const size_t lbl_bytes = static_cast<size_t>(data_len) * sizeof(float);
    id<MTLBuffer> idx_buf = TryWrapReadOnlyNoCopyLO(dev, indices, idx_bytes, &idx_off);
    if (idx_buf == nil) idx_buf = NewSharedCopyLO(dev, indices, idx_bytes);
    id<MTLBuffer> lb_buf = NewSharedCopyLO(dev, leaf_begin.data(), static_cast<size_t>(n_leaves) * sizeof(int32_t));
    id<MTLBuffer> lc_buf = NewSharedCopyLO(dev, leaf_count.data(), static_cast<size_t>(n_leaves) * sizeof(int32_t));
    id<MTLBuffer> lbl_buf = TryWrapReadOnlyNoCopyLO(dev, labels, lbl_bytes, &lbl_off);
    if (lbl_buf == nil) lbl_buf = NewSharedCopyLO(dev, labels, lbl_bytes);
    id<MTLBuffer> w_buf = nil;
    if (weights != nullptr) {
      w_buf = TryWrapReadOnlyNoCopyLO(dev, weights, lbl_bytes, &w_off);
      if (w_buf == nil) w_buf = NewSharedCopyLO(dev, weights, lbl_bytes);
    } else {
      w_buf = NewSharedCopyLO(dev, nullptr, 16);
    }
    id<MTLBuffer> rm_buf = nil;
    if (row_mult != nullptr) {
      rm_buf = TryWrapReadOnlyNoCopyLO(dev, row_mult, static_cast<size_t>(data_len), &rm_off);
      if (rm_buf == nil) rm_buf = NewSharedCopyLO(dev, row_mult, static_cast<size_t>(data_len));
    } else {
      rm_buf = NewSharedCopyLO(dev, nullptr, 16);
    }
    id<MTLBuffer> bm_buf = nil;
    if (bag_mapper != nullptr) {
      bm_buf = TryWrapReadOnlyNoCopyLO(dev, bag_mapper, idx_bytes, &bm_off);
      if (bm_buf == nil) bm_buf = NewSharedCopyLO(dev, bag_mapper, idx_bytes);
    } else {
      bm_buf = NewSharedCopyLO(dev, nullptr, 16);
    }
    id<MTLBuffer> out_buf = EnsureSharedLO(dev, &impl_->scratch_out,
                                           static_cast<size_t>(n_leaves) * 4 * sizeof(float));
    if (idx_buf == nil || lb_buf == nil || lc_buf == nil || lbl_buf == nil ||
        w_buf == nil || rm_buf == nil || bm_buf == nil || out_buf == nil) {
      Log::Warning("MetalLeafOps::RenewBreimanBinary: failed to allocate Metal buffers; falling back to CPU.");
      return false;
    }

    MetalBreimanParams p{};
    p.n_leaves = static_cast<uint32_t>(n_leaves);
    p.has_weights = (weights != nullptr) ? 1u : 0u;
    p.has_row_mult = (row_mult != nullptr) ? 1u : 0u;
    p.has_bag_mapper = (bag_mapper != nullptr) ? 1u : 0u;
    DoubleToDDLocal(label_w_neg, &p.label_w_neg_hi, &p.label_w_neg_lo);
    DoubleToDDLocal(label_w_pos, &p.label_w_pos_hi, &p.label_w_pos_lo);

    id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:impl_->pso_breiman];
    [enc setBuffer:idx_buf offset:idx_off atIndex:0];
    [enc setBuffer:lb_buf offset:0 atIndex:1];
    [enc setBuffer:lc_buf offset:0 atIndex:2];
    [enc setBuffer:lbl_buf offset:lbl_off atIndex:3];
    [enc setBuffer:w_buf offset:w_off atIndex:4];
    [enc setBuffer:rm_buf offset:rm_off atIndex:5];
    [enc setBuffer:bm_buf offset:bm_off atIndex:6];
    [enc setBuffer:out_buf offset:0 atIndex:7];
    [enc setBytes:&p length:sizeof(p) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_leaves), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    CheckLeafOpsCmd(cmd, "MetalLeafOps::RenewBreimanBinary");

    const auto* res = reinterpret_cast<const float*>([out_buf contents]);
    out_sum_wy->resize(static_cast<size_t>(n_leaves));
    out_sum_w->resize(static_cast<size_t>(n_leaves));
    for (int i = 0; i < n_leaves; ++i) {
      (*out_sum_wy)[static_cast<size_t>(i)] =
          static_cast<double>(res[i * 4 + 0]) + static_cast<double>(res[i * 4 + 1]);
      (*out_sum_w)[static_cast<size_t>(i)] =
          static_cast<double>(res[i * 4 + 2]) + static_cast<double>(res[i * 4 + 3]);
    }
  }
  return true;
}

bool MetalLeafOps::ComputePGBMLeafVariance(const data_size_t* indices,
                                           const std::vector<data_size_t>& leaf_begin,
                                           const std::vector<data_size_t>& leaf_count,
                                           int n_leaves,
                                           data_size_t total_rows,
                                           const score_t* gradients,
                                           const score_t* hessians,
                                           const label_t* weights,
                                           data_size_t num_data,
                                           double lambda_l2,
                                           std::vector<double>* out_leaf_var) {
  if (n_leaves <= 0 || total_rows < 4096 || indices == nullptr ||
      gradients == nullptr || hessians == nullptr) {
    return false;
  }
  if (!impl_->EnsureReady()) return false;

  @autoreleasepool {
    id<MTLDevice> dev = impl_->dev;
    NSUInteger idx_off = 0, g_off = 0, h_off = 0, w_off = 0;
    const size_t idx_bytes = static_cast<size_t>(total_rows) * sizeof(int32_t);
    const size_t data_bytes = static_cast<size_t>(num_data) * sizeof(float);
    id<MTLBuffer> idx_buf = TryWrapReadOnlyNoCopyLO(dev, indices, idx_bytes, &idx_off);
    if (idx_buf == nil) idx_buf = NewSharedCopyLO(dev, indices, idx_bytes);
    id<MTLBuffer> lb_buf = NewSharedCopyLO(dev, leaf_begin.data(), static_cast<size_t>(n_leaves) * sizeof(int32_t));
    id<MTLBuffer> lc_buf = NewSharedCopyLO(dev, leaf_count.data(), static_cast<size_t>(n_leaves) * sizeof(int32_t));
    id<MTLBuffer> g_buf = TryWrapReadOnlyNoCopyLO(dev, gradients, data_bytes, &g_off);
    if (g_buf == nil) g_buf = NewSharedCopyLO(dev, gradients, data_bytes);
    id<MTLBuffer> h_buf = TryWrapReadOnlyNoCopyLO(dev, hessians, data_bytes, &h_off);
    if (h_buf == nil) h_buf = NewSharedCopyLO(dev, hessians, data_bytes);
    id<MTLBuffer> w_buf = nil;
    if (weights != nullptr) {
      w_buf = TryWrapReadOnlyNoCopyLO(dev, weights, data_bytes, &w_off);
      if (w_buf == nil) w_buf = NewSharedCopyLO(dev, weights, data_bytes);
    } else {
      w_buf = NewSharedCopyLO(dev, nullptr, 16);
    }
    id<MTLBuffer> out_buf = EnsureSharedLO(dev, &impl_->scratch_out,
                                           static_cast<size_t>(n_leaves) * 2 * sizeof(float));
    if (idx_buf == nil || lb_buf == nil || lc_buf == nil || g_buf == nil ||
        h_buf == nil || w_buf == nil || out_buf == nil) {
      Log::Warning("MetalLeafOps::ComputePGBMLeafVariance: failed to allocate Metal buffers; falling back to CPU.");
      return false;
    }

    MetalPGBMVarParams p{};
    p.n_leaves = static_cast<uint32_t>(n_leaves);
    p.has_weights = (weights != nullptr) ? 1u : 0u;
    DoubleToDDLocal(lambda_l2, &p.lambda_l2_hi, &p.lambda_l2_lo);

    id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:impl_->pso_pgbm_var];
    [enc setBuffer:idx_buf offset:idx_off atIndex:0];
    [enc setBuffer:lb_buf offset:0 atIndex:1];
    [enc setBuffer:lc_buf offset:0 atIndex:2];
    [enc setBuffer:g_buf offset:g_off atIndex:3];
    [enc setBuffer:h_buf offset:h_off atIndex:4];
    [enc setBuffer:w_buf offset:w_off atIndex:5];
    [enc setBuffer:out_buf offset:0 atIndex:6];
    [enc setBytes:&p length:sizeof(p) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_leaves), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    CheckLeafOpsCmd(cmd, "MetalLeafOps::ComputePGBMLeafVariance");

    const auto* res = reinterpret_cast<const float*>([out_buf contents]);
    out_leaf_var->resize(static_cast<size_t>(n_leaves));
    for (int i = 0; i < n_leaves; ++i) {
      const double v = static_cast<double>(res[i * 2 + 0]) + static_cast<double>(res[i * 2 + 1]);
      (*out_leaf_var)[static_cast<size_t>(i)] = (std::isfinite(v) && v > 0.0) ? v : 0.0;
    }
  }
  return true;
}

bool MetalLeafOps::RefitReducePartitioned(const data_size_t* indices,
                                          const std::vector<data_size_t>& leaf_begin,
                                          const std::vector<data_size_t>& leaf_count,
                                          int n_leaves,
                                          data_size_t total_rows,
                                          const score_t* gradients,
                                          const score_t* hessians,
                                          data_size_t num_data,
                                          std::vector<double>* out_sum_g,
                                          std::vector<double>* out_sum_h) {
  if (n_leaves <= 0 || total_rows < 4096 || indices == nullptr ||
      gradients == nullptr || hessians == nullptr) {
    return false;
  }
  if (!impl_->EnsureReady()) return false;

  @autoreleasepool {
    id<MTLDevice> dev = impl_->dev;
    NSUInteger idx_off = 0, g_off = 0, h_off = 0;
    const size_t idx_bytes = static_cast<size_t>(total_rows) * sizeof(int32_t);
    const size_t data_bytes = static_cast<size_t>(num_data) * sizeof(float);
    id<MTLBuffer> idx_buf = TryWrapReadOnlyNoCopyLO(dev, indices, idx_bytes, &idx_off);
    if (idx_buf == nil) idx_buf = NewSharedCopyLO(dev, indices, idx_bytes);
    id<MTLBuffer> lb_buf = NewSharedCopyLO(dev, leaf_begin.data(), static_cast<size_t>(n_leaves) * sizeof(int32_t));
    id<MTLBuffer> lc_buf = NewSharedCopyLO(dev, leaf_count.data(), static_cast<size_t>(n_leaves) * sizeof(int32_t));
    id<MTLBuffer> g_buf = TryWrapReadOnlyNoCopyLO(dev, gradients, data_bytes, &g_off);
    if (g_buf == nil) g_buf = NewSharedCopyLO(dev, gradients, data_bytes);
    id<MTLBuffer> h_buf = TryWrapReadOnlyNoCopyLO(dev, hessians, data_bytes, &h_off);
    if (h_buf == nil) h_buf = NewSharedCopyLO(dev, hessians, data_bytes);
    id<MTLBuffer> out_buf = EnsureSharedLO(dev, &impl_->scratch_out,
                                           static_cast<size_t>(n_leaves) * 4 * sizeof(float));
    if (idx_buf == nil || lb_buf == nil || lc_buf == nil || g_buf == nil ||
        h_buf == nil || out_buf == nil) {
      Log::Warning("MetalLeafOps::RefitReducePartitioned: failed to allocate Metal buffers; falling back to CPU.");
      return false;
    }

    MetalRefitPartParams p{static_cast<uint32_t>(n_leaves), 0u, 0u, 0u};
    id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:impl_->pso_refit_part];
    [enc setBuffer:idx_buf offset:idx_off atIndex:0];
    [enc setBuffer:lb_buf offset:0 atIndex:1];
    [enc setBuffer:lc_buf offset:0 atIndex:2];
    [enc setBuffer:g_buf offset:g_off atIndex:3];
    [enc setBuffer:h_buf offset:h_off atIndex:4];
    [enc setBuffer:out_buf offset:0 atIndex:5];
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_leaves), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    CheckLeafOpsCmd(cmd, "MetalLeafOps::RefitReducePartitioned");

    const auto* res = reinterpret_cast<const float*>([out_buf contents]);
    out_sum_g->resize(static_cast<size_t>(n_leaves));
    out_sum_h->resize(static_cast<size_t>(n_leaves));
    for (int i = 0; i < n_leaves; ++i) {
      (*out_sum_g)[static_cast<size_t>(i)] =
          static_cast<double>(res[i * 4 + 0]) + static_cast<double>(res[i * 4 + 1]);
      (*out_sum_h)[static_cast<size_t>(i)] =
          kEpsilon + static_cast<double>(res[i * 4 + 2]) + static_cast<double>(res[i * 4 + 3]);
    }
  }
  return true;
}

bool MetalLeafOps::RefitPartitionAndReduceByLeafPred(const int* leaf_pred,
                                                     data_size_t num_data,
                                                     int n_leaves,
                                                     const score_t* gradients,
                                                     const score_t* hessians,
                                                     data_size_t* out_indices,
                                                     std::vector<data_size_t>* leaf_begin,
                                                     std::vector<data_size_t>* leaf_count,
                                                     std::vector<double>* out_sum_g,
                                                     std::vector<double>* out_sum_h,
                                                     void* out_indices_mtl_buf) {
  if (n_leaves <= 0 || num_data < 4096 || leaf_pred == nullptr ||
      gradients == nullptr || hessians == nullptr || out_indices == nullptr) {
    return false;
  }
  if (!impl_->EnsureReady()) return false;

  const uint32_t tile_size = 4096u;
  const uint32_t num_tiles = (static_cast<uint32_t>(num_data) + tile_size - 1u) / tile_size;
  const size_t tile_entries = static_cast<size_t>(num_tiles) * static_cast<size_t>(n_leaves);
  if (tile_entries > (32ULL << 20)) return false;

  @autoreleasepool {
    id<MTLDevice> dev = impl_->dev;
    NSUInteger lp_off = 0, g_off = 0, h_off = 0;
    id<MTLBuffer> lp_buf = TryWrapReadOnlyNoCopyLO(dev, leaf_pred, static_cast<size_t>(num_data) * sizeof(int), &lp_off);
    if (lp_buf == nil) lp_buf = NewSharedCopyLO(dev, leaf_pred, static_cast<size_t>(num_data) * sizeof(int));

    const size_t te_bytes = std::max<size_t>(16, tile_entries * sizeof(uint32_t));
    id<MTLBuffer> tcnt_buf = EnsureSharedLO(dev, &impl_->scratch_refit_tcnt, te_bytes);
    const bool direct_out = (out_indices_mtl_buf != nullptr);
    id<MTLBuffer> out_idx_buf = direct_out
        ? (__bridge id<MTLBuffer>)out_indices_mtl_buf
        : EnsureSharedLO(dev, &impl_->scratch_pl_rows,
                         std::max<size_t>(16, static_cast<size_t>(num_data) * sizeof(int32_t)));
    if (lp_buf == nil || tcnt_buf == nil || out_idx_buf == nil) {
      Log::Warning("MetalLeafOps::RefitPartitionAndReduceByLeafPred: buffer allocation failed; falling back to CPU.");
      return false;
    }
    std::memset([tcnt_buf contents], 0, te_bytes);

    MetalRefitTileParams p{static_cast<uint32_t>(num_data), static_cast<uint32_t>(n_leaves), tile_size, num_tiles};
    {
      id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:impl_->pso_refit_tile_cnt];
      [enc setBuffer:lp_buf offset:lp_off atIndex:0];
      [enc setBuffer:tcnt_buf offset:0 atIndex:1];
      [enc setBytes:&p length:sizeof(p) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(num_tiles, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      CheckLeafOpsCmd(cmd, "MetalLeafOps::RefitPartitionAndReduceByLeafPred(count)");
    }

    auto* tcnt = reinterpret_cast<uint32_t*>([tcnt_buf contents]);
    uint32_t global_off = 0u;
    for (int lf = 0; lf < n_leaves; ++lf) {
      (*leaf_begin)[static_cast<size_t>(lf)] = static_cast<data_size_t>(global_off);
      uint32_t leaf_tot = 0u;
      for (uint32_t t = 0u; t < num_tiles; ++t) {
        const size_t pos = static_cast<size_t>(t) * static_cast<size_t>(n_leaves) + static_cast<size_t>(lf);
        const uint32_t c = tcnt[pos];
        tcnt[pos] = global_off + leaf_tot;  // convert in-place to per-(tile, leaf) write cursor
        leaf_tot += c;
      }
      (*leaf_count)[static_cast<size_t>(lf)] = static_cast<data_size_t>(leaf_tot);
      global_off += leaf_tot;
    }

    // Fuse scatter + deterministic dd leaf reduction into a SINGLE command buffer, writing
    // directly into the learner's shared indices buffer when provided (zero host round-trip).
    const size_t gh_bytes = static_cast<size_t>(num_data) * sizeof(score_t);
    id<MTLBuffer> g_buf = TryWrapReadOnlyNoCopyLO(dev, gradients, gh_bytes, &g_off);
    if (g_buf == nil) g_buf = NewSharedCopyLO(dev, gradients, gh_bytes);
    id<MTLBuffer> h_buf = TryWrapReadOnlyNoCopyLO(dev, hessians, gh_bytes, &h_off);
    if (h_buf == nil) h_buf = NewSharedCopyLO(dev, hessians, gh_bytes);
    id<MTLBuffer> beg_buf = NewSharedCopyLO(dev, leaf_begin->data(), static_cast<size_t>(n_leaves) * sizeof(data_size_t));
    id<MTLBuffer> cnt_buf = NewSharedCopyLO(dev, leaf_count->data(), static_cast<size_t>(n_leaves) * sizeof(data_size_t));
    id<MTLBuffer> out_buf = EnsureSharedLO(dev, &impl_->scratch_out, static_cast<size_t>(n_leaves) * 4 * sizeof(float));
    if (g_buf == nil || h_buf == nil || beg_buf == nil || cnt_buf == nil || out_buf == nil) {
      Log::Warning("MetalLeafOps::RefitPartitionAndReduceByLeafPred: reduce buffer allocation failed; falling back to CPU.");
      return false;
    }

    MetalRefitPartParams rp{static_cast<uint32_t>(n_leaves), 0u, 0u, 0u};
    {
      id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:impl_->pso_refit_tile_scat];
      [enc setBuffer:lp_buf offset:lp_off atIndex:0];
      [enc setBuffer:tcnt_buf offset:0 atIndex:1];
      [enc setBuffer:out_idx_buf offset:0 atIndex:2];
      [enc setBytes:&p length:sizeof(p) atIndex:3];
      const NSUInteger tg_w = std::min<NSUInteger>(64, num_tiles);
      const NSUInteger n_tg = (num_tiles + tg_w - 1u) / tg_w;
      [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tg_w, 1, 1)];

      [enc setComputePipelineState:impl_->pso_refit_part];
      [enc setBuffer:out_idx_buf offset:0 atIndex:0];
      [enc setBuffer:beg_buf offset:0 atIndex:1];
      [enc setBuffer:cnt_buf offset:0 atIndex:2];
      [enc setBuffer:g_buf offset:g_off atIndex:3];
      [enc setBuffer:h_buf offset:h_off atIndex:4];
      [enc setBuffer:out_buf offset:0 atIndex:5];
      [enc setBytes:&rp length:sizeof(rp) atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_leaves), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      CheckLeafOpsCmd(cmd, "MetalLeafOps::RefitPartitionAndReduceByLeafPred(scatter+reduce)");
    }

    if (!direct_out) {
      std::memcpy(out_indices, [out_idx_buf contents], static_cast<size_t>(num_data) * sizeof(data_size_t));
    }
    out_sum_g->resize(static_cast<size_t>(n_leaves), 0.0);
    out_sum_h->resize(static_cast<size_t>(n_leaves), kEpsilon);
    const auto* res = reinterpret_cast<const float*>([out_buf contents]);
    for (int i = 0; i < n_leaves; ++i) {
      (*out_sum_g)[static_cast<size_t>(i)] =
          static_cast<double>(res[i * 4 + 0]) + static_cast<double>(res[i * 4 + 1]);
      (*out_sum_h)[static_cast<size_t>(i)] =
          kEpsilon + static_cast<double>(res[i * 4 + 2]) + static_cast<double>(res[i * 4 + 3]);
    }
  }
  return true;
}

bool MetalLeafOps::HonestSplitIndices(const data_size_t* orig_used_indices,
                                      data_size_t active_cnt,
                                      uint64_t key_base,
                                      uint64_t est_thresh,
                                      std::vector<data_size_t>* out_struct_indices,
                                      std::vector<data_size_t>* out_est_indices) {
  if (active_cnt < 8192) return false;
  if (!impl_->EnsureReady()) return false;

  const uint32_t tile_size = 4096u;
  const uint32_t num_tiles = (static_cast<uint32_t>(active_cnt) + tile_size - 1u) / tile_size;

  @autoreleasepool {
    id<MTLDevice> dev = impl_->dev;
    NSUInteger orig_off = 0;
    id<MTLBuffer> orig_buf = nil;
    if (orig_used_indices != nullptr) {
      const size_t ob = static_cast<size_t>(active_cnt) * sizeof(int32_t);
      orig_buf = TryWrapReadOnlyNoCopyLO(dev, orig_used_indices, ob, &orig_off);
      if (orig_buf == nil) orig_buf = NewSharedCopyLO(dev, orig_used_indices, ob);
    } else {
      orig_buf = NewSharedCopyLO(dev, nullptr, 16);
    }
    const size_t tb = std::max<size_t>(16, static_cast<size_t>(num_tiles) * sizeof(uint32_t));
    id<MTLBuffer> est_cnt_buf = [dev newBufferWithLength:tb options:MTLResourceStorageModeShared];
    id<MTLBuffer> str_cnt_buf = [dev newBufferWithLength:tb options:MTLResourceStorageModeShared];
    if (orig_buf == nil || est_cnt_buf == nil || str_cnt_buf == nil) {
      Log::Warning("MetalLeafOps::HonestSplitIndices: buffer allocation failed; falling back to CPU.");
      return false;
    }

    MetalHonestSplitParams p{};
    p.active_cnt = static_cast<uint32_t>(active_cnt);
    p.has_orig_indices = (orig_used_indices != nullptr) ? 1u : 0u;
    p.tile_size = tile_size;
    p.num_tiles = num_tiles;
    p.key_base_lo = static_cast<uint32_t>(key_base & 0xFFFFFFFFULL);
    p.key_base_hi = static_cast<uint32_t>((key_base >> 32) & 0xFFFFFFFFULL);
    p.est_thresh_lo = static_cast<uint32_t>(est_thresh & 0xFFFFFFFFULL);
    p.est_thresh_hi = static_cast<uint32_t>((est_thresh >> 32) & 0xFFFFFFFFULL);

    {
      id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:impl_->pso_honest_cnt];
      [enc setBuffer:orig_buf offset:orig_off atIndex:0];
      [enc setBuffer:est_cnt_buf offset:0 atIndex:1];
      [enc setBuffer:str_cnt_buf offset:0 atIndex:2];
      [enc setBytes:&p length:sizeof(p) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(num_tiles, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      CheckLeafOpsCmd(cmd, "MetalLeafOps::HonestSplitIndices(count)");
    }

    auto* ec = reinterpret_cast<uint32_t*>([est_cnt_buf contents]);
    auto* sc = reinterpret_cast<uint32_t*>([str_cnt_buf contents]);
    uint32_t tot_est = 0u, tot_str = 0u;
    for (uint32_t t = 0u; t < num_tiles; ++t) {
      const uint32_t ce = ec[t];
      const uint32_t cs = sc[t];
      ec[t] = tot_est;
      sc[t] = tot_str;
      tot_est += ce;
      tot_str += cs;
    }

    if (tot_est == 0u || tot_str == 0u) {
      out_est_indices->resize(static_cast<size_t>(tot_est));
      out_struct_indices->resize(static_cast<size_t>(tot_str));
      // Edge case: all rows went to one side; fill sequentially on CPU.
      if (orig_used_indices != nullptr) {
        if (tot_est > 0u) std::memcpy(out_est_indices->data(), orig_used_indices, tot_est * sizeof(data_size_t));
        if (tot_str > 0u) std::memcpy(out_struct_indices->data(), orig_used_indices, tot_str * sizeof(data_size_t));
      } else {
        for (data_size_t i = 0; i < active_cnt; ++i) {
          if (tot_est > 0u) (*out_est_indices)[static_cast<size_t>(i)] = i;
          else (*out_struct_indices)[static_cast<size_t>(i)] = i;
        }
      }
      return true;
    }

    id<MTLBuffer> est_out = EnsureSharedLO(dev, &impl_->scratch_honest_est,
                                           static_cast<size_t>(tot_est) * sizeof(int32_t));
    id<MTLBuffer> str_out = EnsureSharedLO(dev, &impl_->scratch_honest_str,
                                           static_cast<size_t>(tot_str) * sizeof(int32_t));
    if (est_out == nil || str_out == nil) {
      Log::Warning("MetalLeafOps::HonestSplitIndices: output buffer allocation failed; falling back to CPU.");
      return false;
    }

    {
      id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:impl_->pso_honest_scat];
      [enc setBuffer:orig_buf offset:orig_off atIndex:0];
      [enc setBuffer:est_cnt_buf offset:0 atIndex:1];
      [enc setBuffer:str_cnt_buf offset:0 atIndex:2];
      [enc setBuffer:est_out offset:0 atIndex:3];
      [enc setBuffer:str_out offset:0 atIndex:4];
      [enc setBytes:&p length:sizeof(p) atIndex:5];
      const NSUInteger tg_w = std::min<NSUInteger>(64, num_tiles);
      const NSUInteger n_tg = (num_tiles + tg_w - 1u) / tg_w;
      [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tg_w, 1, 1)];
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      CheckLeafOpsCmd(cmd, "MetalLeafOps::HonestSplitIndices(scatter)");
    }

    out_est_indices->resize(static_cast<size_t>(tot_est));
    out_struct_indices->resize(static_cast<size_t>(tot_str));
    std::memcpy(out_est_indices->data(), [est_out contents], static_cast<size_t>(tot_est) * sizeof(data_size_t));
    std::memcpy(out_struct_indices->data(), [str_out contents], static_cast<size_t>(tot_str) * sizeof(data_size_t));
  }
  return true;
}

bool MetalLeafOps::HonestRouteAndReduce(const Tree* tree,
                                        const Dataset* train_data,
                                        const void* col_bins_buf,
                                        const std::vector<int>& feat_to_gpu,
                                        uint32_t n_pad,
                                        const data_size_t* est_indices,
                                        data_size_t n_est,
                                        const score_t* gradients,
                                        const score_t* hessians,
                                        data_size_t num_data,
                                        std::vector<int>* out_est_leaf_ids,
                                        std::vector<double>* out_lg,
                                        std::vector<double>* out_lh,
                                        std::vector<data_size_t>* out_lc) {
  if (tree == nullptr || train_data == nullptr || col_bins_buf == nullptr ||
      est_indices == nullptr || gradients == nullptr || n_est < 4096) {
    return false;
  }
  if (!impl_->EnsureReady()) return false;

  const int n_leaves = tree->num_leaves();
  const int n_nodes = std::max(0, n_leaves - 1);
  std::vector<MetalHonestNodeDesc> nodes(static_cast<size_t>(std::max(1, n_nodes)));
  std::vector<uint32_t> cat_bitsets(8, 0u);

  for (int u = 0; u < n_nodes; ++u) {
    if (tree->IsObliqueSplit(u)) {
      return false;
    }
    const int inner_f = tree->split_feature_inner(u);
    if (inner_f < 0 || inner_f >= static_cast<int>(feat_to_gpu.size()) ||
        feat_to_gpu[static_cast<size_t>(inner_f)] < 0) {
      return false;  // wide (>256-bin) feature -> CPU GetLeafIndices
    }
    const BinMapper* bm = train_data->FeatureBinMapper(inner_f);
    if (bm == nullptr || bm->num_bin() > 256) return false;

    MetalHonestNodeDesc node_desc{};
    node_desc.gpu_feat = static_cast<uint32_t>(feat_to_gpu[static_cast<size_t>(inner_f)]);
    node_desc.left_child = tree->left_child(u);
    node_desc.right_child = tree->right_child(u);
    if (tree->IsNumericalSplit(u)) {
      node_desc.is_categorical = 0u;
      node_desc.threshold_bin = tree->threshold_in_bin(u);
      const MissingType mt = bm->missing_type();
      node_desc.missing_type = (mt == MissingType::Zero) ? 1u : ((mt == MissingType::NaN) ? 2u : 0u);
      node_desc.default_bin = bm->GetDefaultBin();
      node_desc.max_bin = static_cast<uint32_t>(bm->num_bin() - 1);
      node_desc.default_left = Tree::GetDecisionType(tree->decision_type(u), kDefaultLeftMask) ? 1u : 0u;
      node_desc.cat_bitset_off = 0u;
    } else {
      node_desc.is_categorical = 1u;
      const int cat_idx = static_cast<int>(tree->threshold_in_bin(u));
      const int c_start = tree->cat_boundaries_inner(cat_idx);
      const int c_end = tree->cat_boundaries_inner(cat_idx + 1);
      node_desc.cat_bitset_off = static_cast<uint32_t>(cat_bitsets.size());
      cat_bitsets.resize(cat_bitsets.size() + 8, 0u);
      for (int w = 0; w < std::min(8, c_end - c_start); ++w) {
        cat_bitsets[node_desc.cat_bitset_off + static_cast<size_t>(w)] = tree->cat_threshold_inner(c_start + w);
      }
    }
    nodes[static_cast<size_t>(u)] = node_desc;
  }

  double max_abs_g = 0.0;
  double max_abs_h = 0.0;
  for (data_size_t i = 0; i < n_est; ++i) {
    const data_size_t row = est_indices[i];
    const double gv = static_cast<double>(gradients[row]);
    if (!std::isfinite(gv)) {
      Log::Warning("MetalLeafOps::HonestRouteAndReduce: non-finite gradient encountered; falling back to CPU.");
      return false;
    }
    const double ag = std::fabs(gv);
    if (ag > max_abs_g) max_abs_g = ag;
    if (hessians != nullptr) {
      const double hv = static_cast<double>(hessians[row]);
      if (!std::isfinite(hv)) {
        Log::Warning("MetalLeafOps::HonestRouteAndReduce: non-finite hessian encountered; falling back to CPU.");
        return false;
      }
      const double ah = std::fabs(hv);
      if (ah > max_abs_h) max_abs_h = ah;
    }
  }
  if (!std::isfinite(max_abs_g) || !std::isfinite(max_abs_h)) return false;
  const double scale_g = (max_abs_g > 0.0) ? (std::ldexp(1.0, 30) / max_abs_g) : 1.0;
  const double scale_h = (hessians != nullptr && max_abs_h > 0.0) ? (std::ldexp(1.0, 30) / max_abs_h) : 1.0;

  @autoreleasepool {
    id<MTLDevice> dev = impl_->dev;
    NSUInteger est_off = 0, g_off = 0, h_off = 0;
    const size_t est_bytes = static_cast<size_t>(n_est) * sizeof(int32_t);
    const size_t data_bytes = static_cast<size_t>(num_data) * sizeof(float);
    id<MTLBuffer> node_buf = NewSharedCopyLO(dev, nodes.data(), nodes.size() * sizeof(MetalHonestNodeDesc));
    id<MTLBuffer> bs_buf = NewSharedCopyLO(dev, cat_bitsets.data(), cat_bitsets.size() * sizeof(uint32_t));
    id<MTLBuffer> est_buf = TryWrapReadOnlyNoCopyLO(dev, est_indices, est_bytes, &est_off);
    if (est_buf == nil) est_buf = NewSharedCopyLO(dev, est_indices, est_bytes);
    id<MTLBuffer> g_buf = TryWrapReadOnlyNoCopyLO(dev, gradients, data_bytes, &g_off);
    if (g_buf == nil) g_buf = NewSharedCopyLO(dev, gradients, data_bytes);
    id<MTLBuffer> h_buf = nil;
    if (hessians != nullptr) {
      h_buf = TryWrapReadOnlyNoCopyLO(dev, hessians, data_bytes, &h_off);
      if (h_buf == nil) h_buf = NewSharedCopyLO(dev, hessians, data_bytes);
    } else {
      h_buf = NewSharedCopyLO(dev, nullptr, 16);
    }
    id<MTLBuffer> leaf_id_buf = EnsureSharedLO(dev, &impl_->scratch_honest_leaf_ids,
                                               std::max<size_t>(16, est_bytes));
    const size_t cnt_bytes = std::max<size_t>(16, static_cast<size_t>(n_leaves) * sizeof(uint32_t));
    const size_t qgh_bytes = std::max<size_t>(16, static_cast<size_t>(n_leaves) * 2 * sizeof(uint32_t));
    id<MTLBuffer> lcnt_buf = [dev newBufferWithLength:cnt_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> lqg_buf = [dev newBufferWithLength:qgh_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> lqh_buf = [dev newBufferWithLength:qgh_bytes options:MTLResourceStorageModeShared];
    if (node_buf == nil || bs_buf == nil || est_buf == nil || g_buf == nil || h_buf == nil ||
        leaf_id_buf == nil || lcnt_buf == nil || lqg_buf == nil || lqh_buf == nil) {
      Log::Warning("MetalLeafOps::HonestRouteAndReduce: buffer allocation failed; falling back to CPU.");
      return false;
    }
    std::memset([lcnt_buf contents], 0, cnt_bytes);
    std::memset([lqg_buf contents], 0, qgh_bytes);
    std::memset([lqh_buf contents], 0, qgh_bytes);

    MetalHonestRouteParams p{};
    p.n_est = static_cast<uint32_t>(n_est);
    p.n_leaves = static_cast<uint32_t>(n_leaves);
    p.n_pad = n_pad;
    p.has_hessians = (hessians != nullptr) ? 1u : 0u;
    p.scale_g = static_cast<float>(scale_g);
    p.scale_h = static_cast<float>(scale_h);

    id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:impl_->pso_honest_route];
    [enc setBuffer:(__bridge id<MTLBuffer>)col_bins_buf offset:0 atIndex:0];
    [enc setBuffer:node_buf offset:0 atIndex:1];
    [enc setBuffer:bs_buf offset:0 atIndex:2];
    [enc setBuffer:est_buf offset:est_off atIndex:3];
    [enc setBuffer:g_buf offset:g_off atIndex:4];
    [enc setBuffer:h_buf offset:h_off atIndex:5];
    [enc setBuffer:leaf_id_buf offset:0 atIndex:6];
    [enc setBuffer:lcnt_buf offset:0 atIndex:7];
    [enc setBuffer:lqg_buf offset:0 atIndex:8];
    [enc setBuffer:lqh_buf offset:0 atIndex:9];
    [enc setBytes:&p length:sizeof(p) atIndex:10];
    const NSUInteger num_tg = (static_cast<NSUInteger>(n_est) + 255u) / 256u;
    [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    CheckLeafOpsCmd(cmd, "MetalLeafOps::HonestRouteAndReduce");

    out_est_leaf_ids->resize(static_cast<size_t>(n_est));
    std::memcpy(out_est_leaf_ids->data(), [leaf_id_buf contents], est_bytes);

    const auto* lcnt = reinterpret_cast<const uint32_t*>([lcnt_buf contents]);
    const auto* lqg = reinterpret_cast<const uint32_t*>([lqg_buf contents]);
    const auto* lqh = reinterpret_cast<const uint32_t*>([lqh_buf contents]);
    const double inv_sg = 1.0 / static_cast<double>(p.scale_g);
    const double inv_sh = (hessians != nullptr) ? (1.0 / static_cast<double>(p.scale_h)) : 1.0;
    out_lg->assign(static_cast<size_t>(n_leaves), 0.0);
    out_lh->assign(static_cast<size_t>(n_leaves), 0.0);
    out_lc->assign(static_cast<size_t>(n_leaves), 0);
    for (int lf = 0; lf < n_leaves; ++lf) {
      const uint64_t ug = static_cast<uint64_t>(lqg[lf * 2]) | (static_cast<uint64_t>(lqg[lf * 2 + 1]) << 32);
      const uint64_t uh = static_cast<uint64_t>(lqh[lf * 2]) | (static_cast<uint64_t>(lqh[lf * 2 + 1]) << 32);
      int64_t sg = 0, sh = 0;
      std::memcpy(&sg, &ug, sizeof(int64_t));
      std::memcpy(&sh, &uh, sizeof(int64_t));
      (*out_lg)[static_cast<size_t>(lf)] = static_cast<double>(sg) * inv_sg;
      (*out_lh)[static_cast<size_t>(lf)] = static_cast<double>(sh) * inv_sh;
      (*out_lc)[static_cast<size_t>(lf)] = static_cast<data_size_t>(lcnt[lf]);
    }
  }
  return true;
}

bool MetalLeafOps::RenewLeafQuantiles(const data_size_t* indices,
                                      const std::vector<data_size_t>& leaf_begin,
                                      const std::vector<data_size_t>& leaf_count,
                                      int n_leaves,
                                      int num_targets,
                                      const double* alphas,
                                      bool is_mape,
                                      const label_t* labels,
                                      const label_t* weights,
                                      const double* train_score,
                                      data_size_t score_stride,
                                      const data_size_t* bag_mapper,
                                      data_size_t total_num_data,
                                      std::vector<double>* out_values,
                                      bool filter_nonpositive_weights) {
  if (n_leaves <= 0 || num_targets <= 0 || indices == nullptr ||
      labels == nullptr || train_score == nullptr || alphas == nullptr) {
    return false;
  }
  data_size_t total_rows = 0;
  for (int i = 0; i < n_leaves; ++i) {
    total_rows = std::max(total_rows, leaf_begin[static_cast<size_t>(i)] + leaf_count[static_cast<size_t>(i)]);
  }
  if (static_cast<int64_t>(total_rows) * static_cast<int64_t>(num_targets) < 4096) {
    return false;
  }
  if (!impl_->EnsureReady()) return false;

  const bool is_weighted = (weights != nullptr || is_mape);
  const int total_jobs = n_leaves * num_targets;
  std::vector<MetalQuantileJobDesc> jobs(static_cast<size_t>(total_jobs));
  std::vector<double> biases(static_cast<size_t>(total_jobs), 0.0);

  for (int leaf = 0; leaf < n_leaves; ++leaf) {
    const uint32_t beg = static_cast<uint32_t>(leaf_begin[static_cast<size_t>(leaf)]);
    const uint32_t cnt = static_cast<uint32_t>(leaf_count[static_cast<size_t>(leaf)]);
    for (int t = 0; t < num_targets; ++t) {
      const int job = leaf * num_targets + t;
      MetalQuantileJobDesc jd{};
      jd.begin = beg;
      jd.count = cnt;
      jd.target_idx = static_cast<uint32_t>(t);
      jd.is_weighted = is_weighted ? (filter_nonpositive_weights ? 2u : 1u) : 0u;
      jd.alpha = static_cast<float>(alphas[t]);
      jd.weight_scale = 1.0f;
      if (!is_weighted && cnt > 0u) {
        if (cnt == 1u) {
          jd.rank1 = 0u;
          jd.rank2 = 0u;
          biases[static_cast<size_t>(job)] = 0.0;
        } else {
          const double float_pos = static_cast<double>(cnt - 1u) * (1.0 - alphas[t]);
          const int64_t pos = static_cast<int64_t>(float_pos) + 1;
          if (pos < 1) {
            jd.rank1 = cnt - 1u;
            jd.rank2 = cnt - 1u;
          } else if (pos >= static_cast<int64_t>(cnt)) {
            jd.rank1 = 0u;
            jd.rank2 = 0u;
          } else {
            jd.rank1 = static_cast<uint32_t>(static_cast<int64_t>(cnt) - pos);
            jd.rank2 = static_cast<uint32_t>(static_cast<int64_t>(cnt) - 1 - pos);
            biases[static_cast<size_t>(job)] = float_pos - static_cast<double>(pos - 1);
          }
        }
      }
      jobs[static_cast<size_t>(job)] = jd;
    }
  }

  @autoreleasepool {
    id<MTLDevice> dev = impl_->dev;
    const size_t max_buf = static_cast<size_t>([dev maxBufferLength]);
    const size_t total_elems = static_cast<size_t>(total_rows) * static_cast<size_t>(num_targets);
    const size_t keys_bytes = total_elems * sizeof(uint64_t);
    const size_t w_bytes = is_weighted ? (total_elems * sizeof(float)) : 16;
    if (keys_bytes > max_buf / 2 || w_bytes > max_buf / 2) {
      return false;
    }

    NSUInteger idx_off = 0, lbl_off = 0, w_off = 0, sc_off = 0, bm_off = 0;
    const size_t idx_bytes = static_cast<size_t>(total_rows) * sizeof(int32_t);
    const size_t data_bytes = static_cast<size_t>(total_num_data) * sizeof(float);
    const size_t sc_bytes = static_cast<size_t>(num_targets) * static_cast<size_t>(score_stride) * sizeof(double);

    id<MTLBuffer> idx_buf = TryWrapReadOnlyNoCopyLO(dev, indices, idx_bytes, &idx_off);
    if (idx_buf == nil) idx_buf = NewSharedCopyLO(dev, indices, idx_bytes);
    id<MTLBuffer> lbl_buf = TryWrapReadOnlyNoCopyLO(dev, labels, data_bytes, &lbl_off);
    if (lbl_buf == nil) lbl_buf = NewSharedCopyLO(dev, labels, data_bytes);
    id<MTLBuffer> w_in_buf = nil;
    if (weights != nullptr) {
      w_in_buf = TryWrapReadOnlyNoCopyLO(dev, weights, data_bytes, &w_off);
      if (w_in_buf == nil) w_in_buf = NewSharedCopyLO(dev, weights, data_bytes);
    } else {
      w_in_buf = NewSharedCopyLO(dev, nullptr, 16);
    }
    id<MTLBuffer> sc_buf = TryWrapReadOnlyNoCopyLO(dev, train_score, sc_bytes, &sc_off);
    if (sc_buf == nil) sc_buf = NewSharedCopyLO(dev, train_score, sc_bytes);
    id<MTLBuffer> bm_buf = nil;
    if (bag_mapper != nullptr) {
      bm_buf = TryWrapReadOnlyNoCopyLO(dev, bag_mapper, idx_bytes, &bm_off);
      if (bm_buf == nil) bm_buf = NewSharedCopyLO(dev, bag_mapper, idx_bytes);
    } else {
      bm_buf = NewSharedCopyLO(dev, nullptr, 16);
    }
    id<MTLBuffer> keys_buf = EnsureSharedLO(dev, &impl_->scratch_keys, keys_bytes);
    id<MTLBuffer> w_buf = EnsureSharedLO(dev, &impl_->scratch_w, w_bytes);
    id<MTLBuffer> jobs_buf = NewSharedCopyLO(dev, jobs.data(), jobs.size() * sizeof(MetalQuantileJobDesc));
    const size_t out_bytes = is_weighted
                                 ? (static_cast<size_t>(total_jobs) * sizeof(MetalWeightedSelectOutHost))
                                 : (static_cast<size_t>(total_jobs) * 2 * sizeof(uint64_t));
    id<MTLBuffer> out_buf = EnsureSharedLO(dev, &impl_->scratch_out, out_bytes);
    if (idx_buf == nil || lbl_buf == nil || w_in_buf == nil || sc_buf == nil || bm_buf == nil ||
        keys_buf == nil || w_buf == nil || jobs_buf == nil || out_buf == nil) {
      Log::Warning("MetalLeafOps::RenewLeafQuantiles: buffer allocation failed; falling back to CPU.");
      return false;
    }

    MetalQuantileGatherParams gp{};
    gp.total_rows = static_cast<uint32_t>(total_rows);
    gp.num_targets = static_cast<uint32_t>(num_targets);
    gp.score_stride = static_cast<uint32_t>(score_stride);
    gp.has_weights = (weights != nullptr) ? 1u : 0u;
    gp.has_bag_mapper = (bag_mapper != nullptr) ? 1u : 0u;
    gp.is_mape = is_mape ? 1u : 0u;
    const uint32_t tr_u = static_cast<uint32_t>(total_rows);

    id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:impl_->pso_q_gather];
    [enc setBuffer:idx_buf offset:idx_off atIndex:0];
    [enc setBuffer:lbl_buf offset:lbl_off atIndex:1];
    [enc setBuffer:w_in_buf offset:w_off atIndex:2];
    [enc setBuffer:sc_buf offset:sc_off atIndex:3];
    [enc setBuffer:bm_buf offset:bm_off atIndex:4];
    [enc setBuffer:keys_buf offset:0 atIndex:5];
    [enc setBuffer:w_buf offset:0 atIndex:6];
    [enc setBytes:&gp length:sizeof(gp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((static_cast<NSUInteger>(total_rows) + 255u) / 256u,
                                          static_cast<NSUInteger>(num_targets), 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (!is_weighted) {
      [enc setComputePipelineState:impl_->pso_q_unw];
      [enc setBuffer:keys_buf offset:0 atIndex:0];
      [enc setBuffer:jobs_buf offset:0 atIndex:1];
      [enc setBuffer:out_buf offset:0 atIndex:2];
      [enc setBytes:&tr_u length:sizeof(tr_u) atIndex:3];
    } else {
      [enc setComputePipelineState:impl_->pso_q_w];
      [enc setBuffer:keys_buf offset:0 atIndex:0];
      [enc setBuffer:w_buf offset:0 atIndex:1];
      [enc setBuffer:jobs_buf offset:0 atIndex:2];
      [enc setBuffer:out_buf offset:0 atIndex:3];
      [enc setBytes:&tr_u length:sizeof(tr_u) atIndex:4];
    }
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(total_jobs), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    CheckLeafOpsCmd(cmd, "MetalLeafOps::RenewLeafQuantiles");

    out_values->resize(static_cast<size_t>(total_jobs), 0.0);
    if (!is_weighted) {
      const auto* res = reinterpret_cast<const uint64_t*>([out_buf contents]);
      for (int job = 0; job < total_jobs; ++job) {
        if (jobs[static_cast<size_t>(job)].count == 0u) {
          (*out_values)[static_cast<size_t>(job)] = 0.0;
          continue;
        }
        const double v1 = SortableKeyToDouble(res[job * 2 + 0]);
        const double v2 = SortableKeyToDouble(res[job * 2 + 1]);
        (*out_values)[static_cast<size_t>(job)] = v1 - (v1 - v2) * biases[static_cast<size_t>(job)];
      }
    } else {
      const auto* res = reinterpret_cast<const MetalWeightedSelectOutHost*>([out_buf contents]);
      const auto* all_keys = reinterpret_cast<const uint64_t*>([keys_buf contents]);
      const auto* all_ws = reinterpret_cast<const float*>([w_buf contents]);
      auto exact_weighted_from_shared = [&](const MetalQuantileJobDesc& jd, double alpha_d) -> double {
        const size_t base = static_cast<size_t>(jd.target_idx) * static_cast<size_t>(total_rows) +
                            static_cast<size_t>(jd.begin);
        std::vector<uint32_t> sidx;
        sidx.reserve(static_cast<size_t>(jd.count));
        for (uint32_t i = 0u; i < jd.count; ++i) {
          if (filter_nonpositive_weights && !(all_ws[base + i] > 0.0f)) continue;
          sidx.push_back(i);
        }
        const size_t ac = sidx.size();
        if (ac == 0) return 0.0;
        if (ac == 1) return SortableKeyToDouble(all_keys[base + sidx[0]]);
        std::stable_sort(sidx.begin(), sidx.end(), [&](uint32_t a, uint32_t b) {
          return all_keys[base + a] < all_keys[base + b];
        });
        std::vector<double> cdf(ac);
        cdf[0] = static_cast<double>(all_ws[base + sidx[0]]);
        for (size_t i = 1; i < ac; ++i) {
          cdf[i] = cdf[i - 1] + static_cast<double>(all_ws[base + sidx[i]]);
        }
        const double threshold = cdf[ac - 1] * alpha_d;
        size_t pos = static_cast<size_t>(std::upper_bound(cdf.begin(), cdf.end(), threshold) - cdf.begin());
        pos = std::min(pos, ac - 1);
        if (pos == 0 || pos == ac - 1) {
          return SortableKeyToDouble(all_keys[base + sidx[pos]]);
        }
        const double v1 = SortableKeyToDouble(all_keys[base + sidx[pos - 1]]);
        const double v2 = SortableKeyToDouble(all_keys[base + sidx[pos]]);
        const double dw = cdf[pos] - cdf[pos - 1];
        if (dw >= 1.0) {
          return (threshold - cdf[pos - 1]) / dw * (v2 - v1) + v1;
        }
        return v1;
      };
      for (int job = 0; job < total_jobs; ++job) {
        const auto& jd = jobs[static_cast<size_t>(job)];
        const uint32_t cnt = jd.count;
        if (cnt == 0u) {
          (*out_values)[static_cast<size_t>(job)] = 0.0;
          continue;
        }
        const auto& r = res[job];
        const double alpha_d = alphas[jd.target_idx];
        const double w_tot = static_cast<double>(r.w_tot_hi) + static_cast<double>(r.w_tot_lo);
        const double w_bel = static_cast<double>(r.w_below_hi) + static_cast<double>(r.w_below_lo);
        const double w_eq = static_cast<double>(r.w_eq_hi) + static_cast<double>(r.w_eq_lo);
        const double thresh = w_tot * alpha_d;
        const double margin = 1e-5 * w_tot;
        const uint32_t active_cnt = r.cnt_active;
        // Fast O(1) GPU acceptance only when strictly interior among active rows, untied,
        // positive total weight, and safely away from exact CDF boundary where float32 alpha
        // rounding could shift pos.
        const bool fast_exact =
            (active_cnt > 2u && r.cnt_eq == 1u && r.cnt_below > 0u &&
             r.cnt_below + 1u < active_cnt && w_tot > 0.0 && alpha_d < 1.0 - 1e-6 &&
             thresh > w_bel + margin && thresh < w_bel + w_eq - margin);
        if (fast_exact) {
          const double v1 = SortableKeyToDouble(r.k1);
          const double v2 = SortableKeyToDouble(r.k2);
          (*out_values)[static_cast<size_t>(job)] =
              (w_eq >= 1.0) ? ((thresh - w_bel) / w_eq * (v2 - v1) + v1) : v1;
        } else {
          // Exact CPU resolution on this single tied/boundary leaf from shared memory.
          (*out_values)[static_cast<size_t>(job)] = exact_weighted_from_shared(jd, alpha_d);
        }
      }
    }
  }
  return true;
}

bool MetalLeafOps::TrainPiecewiseLinearMetal(const Dataset* train_data,
                                             const Config* config,
                                             ColSampler* col_sampler,
                                             const score_t* gradients,
                                             const score_t* hessians,
                                             bool is_constant_hessian,
                                             const data_size_t* used_data_indices,
                                             data_size_t used_data_count,
                                             data_size_t* out_indices,
                                             std::vector<data_size_t>* leaf_begin,
                                             std::vector<data_size_t>* leaf_count,
                                             Tree* tree,
                                             void* out_indices_mtl_buf) {
  if (!train_data->has_raw()) {
    Log::Fatal("linear_split_gain=true requires a Dataset constructed with linear_tree=true.");
  }
  if (!impl_->EnsureReady() || !impl_->EnsurePLDatasetCache(train_data)) {
    return false;
  }

  const int num_features = train_data->num_features();
  const data_size_t n_rows = train_data->num_data();
  const int max_leaves = config->num_leaves;
  const int max_depth = config->max_depth;
  const int max_basis = std::max(1, std::min(kPLMaxBasisFeatures, config->linear_pl_max_features));
  const data_size_t min_data = static_cast<data_size_t>(std::max(1, config->min_data_in_leaf));
  const double min_hess = config->min_sum_hessian_in_leaf;
  const double linear_lambda = config->linear_lambda;
  const double lambda_l2 = config->lambda_l2;
  const double max_delta_step = config->max_delta_step;
  const double min_gain = config->min_gain_to_split;
  const double cat_smooth = config->cat_smooth;
  const int max_cat_threshold = std::max(1, config->max_cat_threshold);

  const auto& bytree_mask = col_sampler->is_feature_used_bytree();
  std::vector<int> bytree_feats;
  bytree_feats.reserve(static_cast<size_t>(num_features));
  for (int f = 0; f < num_features; ++f) {
    if (f < static_cast<int>(bytree_mask.size()) && bytree_mask[static_cast<size_t>(f)] == 0) continue;
    const BinMapper* bm = train_data->FeatureBinMapper(f);
    if (bm == nullptr || bm->num_bin() < 2 || impl_->pl_feat_to_bin_col[static_cast<size_t>(f)] < 0) continue;
    bytree_feats.push_back(f);
  }

  // Initialize root indices directly inside out_indices.
  const data_size_t root_cnt = (used_data_indices != nullptr) ? used_data_count : n_rows;
  if (used_data_indices != nullptr) {
    std::memcpy(out_indices, used_data_indices, static_cast<size_t>(root_cnt) * sizeof(data_size_t));
  } else {
    for (data_size_t i = 0; i < root_cnt; ++i) out_indices[i] = i;
  }
  leaf_begin->assign(static_cast<size_t>(max_leaves), 0);
  leaf_count->assign(static_cast<size_t>(max_leaves), 0);
  (*leaf_begin)[0] = 0;
  (*leaf_count)[0] = root_cnt;
  std::vector<data_size_t> part_tmp(static_cast<size_t>(root_cnt));

  struct PLCatPayload {
    std::vector<uint32_t> sorted_bins;
    int num_left = 0;
  };
  struct PLLeafState {
    int depth = 0;
    double sum_g = 0.0;
    double sum_h = 0.0;
    double parent_score = 0.0;
    std::vector<int> ancestors;
    PLSplitCandidate best;
    PLCatPayload best_cat;
  };

  std::vector<PLLeafState> leaves(1);
  double max_abs_g = 0.0;
  double max_abs_h = 0.0;
  {
    double rg = 0.0, rh = 0.0;
    for (data_size_t k = 0; k < root_cnt; ++k) {
      const data_size_t r = out_indices[k];
      const double gv = static_cast<double>(gradients[r]);
      const double hv = is_constant_hessian ? 1.0 : static_cast<double>(hessians[r]);
      if (!std::isfinite(gv) || !std::isfinite(hv)) {
        Log::Warning("MetalLeafOps::TrainPiecewiseLinearMetal: non-finite grad/hess; falling back to CPU.");
        return false;
      }
      rg += gv;
      rh += hv;
      max_abs_g = std::max(max_abs_g, std::fabs(gv));
      max_abs_h = std::max(max_abs_h, std::fabs(hv));
    }
    leaves[0].depth = 0;
    leaves[0].sum_g = rg;
    leaves[0].sum_h = rh;
    leaves[0].parent_score = PLConstantLeafScore(rg, rh, lambda_l2);
    tree->AsConstantTree(PLConstantLeafOutput(rg, rh, lambda_l2, max_delta_step), root_cnt);
    tree->SetIsLinear(true);
  }
  const double max_z = std::max(1.0, impl_->pl_max_abs_z);
  const double bound_g = std::max(1e-30, static_cast<double>(root_cnt) * max_z * std::max(1e-30, max_abs_g));
  const double bound_h = std::max(1e-30, static_cast<double>(root_cnt) * max_z * max_z * std::max(1e-30, max_abs_h));
  if (!std::isfinite(bound_g) || !std::isfinite(bound_h)) {
    return false;
  }
  int eg = 0, eh = 0;
  std::frexp(bound_g, &eg);
  std::frexp(bound_h, &eh);
  // IEEE-754 float32 exact power-of-2 range spans [-100, 100], preserving precision even for tiny gradients.
  const double scale_g_d = std::ldexp(1.0, std::max(-100, std::min(100, 56 - eg)));
  const double scale_h_d = std::ldexp(1.0, std::max(-100, std::min(100, 56 - eh)));
  const double inv_scale_g = 1.0 / scale_g_d;
  const double inv_scale_h = 1.0 / scale_h_d;

  // Wrap gradients and hessians once for the whole tree.
  @autoreleasepool {
    id<MTLDevice> dev = impl_->dev;
    NSUInteger g_off = 0, h_off = 0;
    const size_t gh_bytes = static_cast<size_t>(n_rows) * sizeof(float);
    id<MTLBuffer> g_buf = TryWrapReadOnlyNoCopyLO(dev, gradients, gh_bytes, &g_off);
    if (g_buf == nil) g_buf = NewSharedCopyLO(dev, gradients, gh_bytes);
    id<MTLBuffer> h_buf = nil;
    if (!is_constant_hessian && hessians != nullptr) {
      h_buf = TryWrapReadOnlyNoCopyLO(dev, hessians, gh_bytes, &h_off);
      if (h_buf == nil) h_buf = NewSharedCopyLO(dev, hessians, gh_bytes);
    } else {
      h_buf = NewSharedCopyLO(dev, nullptr, 16);
    }
    if (g_buf == nil || h_buf == nil) {
      Log::Warning("MetalLeafOps::TrainPiecewiseLinearMetal: failed to stage grad/hess; falling back to CPU.");
      return false;
    }

    auto evaluate_leaf = [&](int leaf_id) -> bool {
      auto& st = leaves[static_cast<size_t>(leaf_id)];
      st.best = PLSplitCandidate{};
      st.best_cat = PLCatPayload{};
      const data_size_t l_beg = (*leaf_begin)[static_cast<size_t>(leaf_id)];
      const data_size_t l_cnt = (*leaf_count)[static_cast<size_t>(leaf_id)];
      if (static_cast<int64_t>(l_cnt) < 2LL * static_cast<int64_t>(min_data)) return true;
      if (max_depth > 0 && st.depth >= max_depth) return true;
      if (st.sum_h < 2.0 * min_hess) return true;

      std::vector<int> eval_feats;
      if (col_sampler->node_sampling()) {
        const auto node_mask = col_sampler->GetByNode(tree, leaf_id);
        eval_feats.reserve(bytree_feats.size());
        for (int f : bytree_feats) {
          if (f < static_cast<int>(node_mask.size()) && node_mask[static_cast<size_t>(f)]) {
            eval_feats.push_back(f);
          }
        }
      } else {
        eval_feats = bytree_feats;
      }
      if (eval_feats.empty()) return true;

      const size_t n_eval = eval_feats.size();
      std::vector<MetalPLFeatDesc> descs(n_eval);
      std::vector<std::vector<int>> feat_bases(n_eval);
      std::vector<uint8_t> feat_evicted(n_eval, 0u);
      uint64_t total_hist_floats = 0;

      for (size_t fi = 0; fi < n_eval; ++fi) {
        const int f = eval_feats[fi];
        const BinMapper* bm = train_data->FeatureBinMapper(f);
        const bool is_cat = (bm->bin_type() == BinType::CategoricalBin);
        BuildPLBasisForFeature(st.ancestors, f, !is_cat, max_basis, &feat_bases[fi]);
        feat_evicted[fi] = (!is_cat && static_cast<int>(st.ancestors.size()) >= max_basis &&
                            std::find(st.ancestors.end() - max_basis, st.ancestors.end(), f) == st.ancestors.end())
                               ? 1u
                               : 0u;
        const int dim = static_cast<int>(feat_bases[fi].size()) + 1;
        const int stride = PLStrideForDim(dim);
        MetalPLFeatDesc d{};
        d.bins_col_idx = static_cast<uint32_t>(impl_->pl_feat_to_bin_col[static_cast<size_t>(f)]);
        d.num_bins = static_cast<uint32_t>(bm->num_bin());
        d.dim = static_cast<uint32_t>(dim);
        d.stride = static_cast<uint32_t>(stride);
        d.hist_offset = static_cast<uint32_t>(total_hist_floats);
        for (int r = 0; r < dim - 1; ++r) {
          d.basis_raw_cols[r] = static_cast<uint32_t>(impl_->pl_feat_to_raw_col[static_cast<size_t>(feat_bases[fi][static_cast<size_t>(r)])]);
        }
        descs[fi] = d;
        total_hist_floats += static_cast<uint64_t>(d.num_bins) * static_cast<uint64_t>(stride);
      }

      const size_t hist_bytes = static_cast<size_t>(std::max<uint64_t>(4, total_hist_floats)) * sizeof(int64_t);
      if (hist_bytes > static_cast<size_t>([dev maxBufferLength]) / 2 ||
          total_hist_floats > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
      }

      // Reuse caller's shared Metal index buffer directly at offset l_beg when available (zero copy).
      id<MTLBuffer> rows_buf = nil;
      NSUInteger rows_off = 0;
      if (out_indices_mtl_buf != nullptr) {
        rows_buf = (__bridge id<MTLBuffer>)out_indices_mtl_buf;
        rows_off = static_cast<NSUInteger>(l_beg) * sizeof(int32_t);
      } else {
        rows_buf = EnsureSharedLO(dev, &impl_->scratch_pl_rows,
                                  static_cast<size_t>(l_cnt) * sizeof(int32_t));
        if (rows_buf != nil) {
          std::memcpy([rows_buf contents], out_indices + l_beg, static_cast<size_t>(l_cnt) * sizeof(int32_t));
        }
      }
      id<MTLBuffer> desc_buf = NewSharedCopyLO(dev, descs.data(), descs.size() * sizeof(MetalPLFeatDesc));
      id<MTLBuffer> hist_buf = EnsureSharedLO(dev, &impl_->scratch_pl_hist, hist_bytes);
      if (rows_buf == nil || desc_buf == nil || hist_buf == nil) {
        return false;
      }

      MetalPLHistParams hp{};
      hp.leaf_cnt = static_cast<uint32_t>(l_cnt);
      hp.n_rows = static_cast<uint32_t>(n_rows);
      hp.num_eval_feats = static_cast<uint32_t>(n_eval);
      hp.is_constant_hessian = is_constant_hessian ? 1u : 0u;
      hp.scale_g = static_cast<float>(scale_g_d);
      hp.scale_h = static_cast<float>(scale_h_d);

      const uint32_t row_blocks = (static_cast<uint32_t>(l_cnt) + 255u) / 256u;
      @autoreleasepool {
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        [blit fillBuffer:hist_buf range:NSMakeRange(0, hist_bytes) value:0];
        [blit endEncoding];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:impl_->pso_pl_hist];
        [enc setBuffer:impl_->pl_bins_u8_buf offset:0 atIndex:0];
        [enc setBuffer:impl_->pl_raw_std_buf offset:0 atIndex:1];
        [enc setBuffer:rows_buf offset:rows_off atIndex:2];
        [enc setBuffer:g_buf offset:g_off atIndex:3];
        [enc setBuffer:h_buf offset:h_off atIndex:4];
        [enc setBuffer:desc_buf offset:0 atIndex:5];
        [enc setBuffer:hist_buf offset:0 atIndex:6];
        [enc setBytes:&hp length:sizeof(hp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_eval),
                                              static_cast<NSUInteger>(row_blocks), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        CheckLeafOpsCmd(cmd, "MetalLeafOps::TrainPiecewiseLinearMetal(hist)");
      }

      const auto* hist_i64 = reinterpret_cast<const int64_t*>([hist_buf contents]);
      std::vector<PLSplitCandidate> feat_cands(n_eval);
      std::vector<PLCatPayload> feat_cats(n_eval);
      const int n_threads = std::max(1, OMP_NUM_THREADS());
      (void)n_threads;

      OMP_INIT_EX();
      #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads) if (n_eval >= 4 && n_threads > 1)
      for (int fi = 0; fi < static_cast<int>(n_eval); ++fi) {
        OMP_LOOP_EX_BEGIN();
        const int f = eval_feats[static_cast<size_t>(fi)];
        const BinMapper* bm = train_data->FeatureBinMapper(f);
        const bool is_cat = (bm->bin_type() == BinType::CategoricalBin);
        const int num_bins = static_cast<int>(descs[static_cast<size_t>(fi)].num_bins);
        const int dim = static_cast<int>(descs[static_cast<size_t>(fi)].dim);
        const int stride = static_cast<int>(descs[static_cast<size_t>(fi)].stride);
        const int tri = (dim * (dim + 1)) / 2;
        const uint64_t f_off = descs[static_cast<size_t>(fi)].hist_offset;

        double b_inv_std[kPLMaxBasisFeatures];
        for (int r = 0; r < dim - 1; ++r) {
          b_inv_std[r] = impl_->pl_inv_std[static_cast<size_t>(feat_bases[static_cast<size_t>(fi)][static_cast<size_t>(r)])];
        }

        std::vector<double> bin_hist(static_cast<size_t>(num_bins) * static_cast<size_t>(stride), 0.0);
        double total_stats[kPLMaxStats];
        std::fill(total_stats, total_stats + stride, 0.0);
        const int64_t* f_src = hist_i64 + f_off;
        for (int b = 0; b < num_bins; ++b) {
          double* dst = bin_hist.data() + static_cast<size_t>(b) * static_cast<size_t>(stride);
          const int64_t* src = f_src + static_cast<size_t>(b) * static_cast<size_t>(stride);
          dst[0] = static_cast<double>(src[0]);
          dst[1] = static_cast<double>(src[1]) * inv_scale_g;
          dst[2] = static_cast<double>(src[2]) * inv_scale_h;
          dst[3] = static_cast<double>(src[3]);
          for (int s = 4; s < 4 + tri; ++s) {
            dst[s] = static_cast<double>(src[s]) * inv_scale_h;
          }
          for (int s = 4 + tri; s < stride; ++s) {
            dst[s] = static_cast<double>(src[s]) * inv_scale_g;
          }
          for (int s = 0; s < stride; ++s) {
            total_stats[s] += dst[s];
          }
        }

        const double eff_parent_score =
            (feat_evicted[static_cast<size_t>(fi)] != 0u)
                ? PLComputeSubBasisParentScore(dim, total_stats, b_inv_std, linear_lambda, lambda_l2)
                : st.parent_score;

        PLSplitCandidate best_f;
        best_f.inner_feature = f;
        best_f.is_categorical = is_cat ? 1u : 0u;

        auto add_st = [&](double* dst, const double* src) {
          for (int s = 0; s < stride; ++s) dst[s] += src[s];
        };
        auto sub_st = [&](double* out, const double* tot, const double* lft) {
          for (int s = 0; s < stride; ++s) out[s] = tot[s] - lft[s];
        };

        if (!is_cat) {
          const MissingType mtype = bm->missing_type();
          int missing_bin = -1;
          if (mtype == MissingType::NaN) missing_bin = num_bins - 1;
          else if (mtype == MissingType::Zero) missing_bin = static_cast<int>(bm->GetDefaultBin());
          const int max_thresh = num_bins - 1;
          const bool has_missing =
              (missing_bin >= 0 && missing_bin < num_bins &&
               bin_hist[static_cast<size_t>(missing_bin) * static_cast<size_t>(stride)] > 0.5);
          const int num_dirs = has_missing ? 2 : 1;
          for (int dir = 0; dir < num_dirs; ++dir) {
            const uint8_t default_left = (dir == 0) ? 1u : 0u;
            double left_stats[kPLMaxStats];
            double right_stats[kPLMaxStats];
            std::fill(left_stats, left_stats + stride, 0.0);
            if (has_missing && default_left == 1u) {
              add_st(left_stats, bin_hist.data() + static_cast<size_t>(missing_bin) * static_cast<size_t>(stride));
            }
            for (int b = 0; b < max_thresh; ++b) {
              if (b != missing_bin) {
                add_st(left_stats, bin_hist.data() + static_cast<size_t>(b) * static_cast<size_t>(stride));
              }
              const int32_t lc = static_cast<int32_t>(left_stats[0] + 0.5);
              const int32_t rc = static_cast<int32_t>(total_stats[0] + 0.5) - lc;
              if (lc < min_data || rc < min_data) continue;
              const double lh = left_stats[2];
              const double rh = total_stats[2] - lh;
              if (lh < min_hess || rh < min_hess) continue;
              sub_st(right_stats, total_stats, left_stats);
              const double sc_l = PLComputeLeafScore(dim, left_stats, b_inv_std, linear_lambda, lambda_l2);
              const double sc_r = PLComputeLeafScore(dim, right_stats, b_inv_std, linear_lambda, lambda_l2);
              const double gain = sc_l + sc_r - eff_parent_score;
              if (gain > best_f.gain && gain > min_gain) {
                best_f.gain = gain;
                best_f.left_g = left_stats[1];
                best_f.left_h = lh;
                best_f.right_g = right_stats[1];
                best_f.right_h = rh;
                best_f.left_out = PLConstantLeafOutput(best_f.left_g, lh, lambda_l2, max_delta_step);
                best_f.right_out = PLConstantLeafOutput(best_f.right_g, rh, lambda_l2, max_delta_step);
                best_f.left_score = sc_l;
                best_f.right_score = sc_r;
                best_f.left_cnt = lc;
                best_f.right_cnt = rc;
                best_f.threshold_bin = static_cast<uint32_t>(b);
                best_f.default_left = default_left;
                best_f.valid = 1u;
              }
            }
          }
        } else {
          const bool has_bin0 = (bin_hist[0] > 0.5);
          std::vector<std::pair<double, uint32_t>> cat_order;
          cat_order.reserve(static_cast<size_t>(std::max(0, num_bins - 1)));
          for (int b = 1; b < num_bins; ++b) {
            const double* bs = bin_hist.data() + static_cast<size_t>(b) * static_cast<size_t>(stride);
            if (bs[0] > 0.5) {
              cat_order.emplace_back(bs[1] / (bs[2] + cat_smooth), static_cast<uint32_t>(b));
            }
          }
          const int n_valid = static_cast<int>(cat_order.size());
          const int max_k = has_bin0 ? std::min(n_valid, max_cat_threshold)
                                     : std::min(std::max(0, n_valid - 1), max_cat_threshold);
          if (max_k >= 1) {
            std::stable_sort(cat_order.begin(), cat_order.end(),
                             [](const std::pair<double, uint32_t>& a, const std::pair<double, uint32_t>& b) {
                               return a.first < b.first;
                             });
            for (int dir = 0; dir < 2; ++dir) {
              double left_stats[kPLMaxStats];
              double right_stats[kPLMaxStats];
              std::fill(left_stats, left_stats + stride, 0.0);
              for (int k = 0; k < max_k; ++k) {
                const uint32_t b = (dir == 0) ? cat_order[static_cast<size_t>(k)].second
                                              : cat_order[static_cast<size_t>(n_valid - 1 - k)].second;
                add_st(left_stats, bin_hist.data() + static_cast<size_t>(b) * static_cast<size_t>(stride));
                const int32_t lc = static_cast<int32_t>(left_stats[0] + 0.5);
                const int32_t rc = static_cast<int32_t>(total_stats[0] + 0.5) - lc;
                if (lc < min_data || rc < min_data) continue;
                const double lh = left_stats[2];
                const double rh = total_stats[2] - lh;
                if (lh < min_hess || rh < min_hess) continue;
                sub_st(right_stats, total_stats, left_stats);
                const double sc_l = PLComputeLeafScore(dim, left_stats, b_inv_std, linear_lambda, lambda_l2);
                const double sc_r = PLComputeLeafScore(dim, right_stats, b_inv_std, linear_lambda, lambda_l2);
                const double gain = sc_l + sc_r - eff_parent_score;
                if (gain > best_f.gain && gain > min_gain) {
                  best_f.gain = gain;
                  best_f.left_g = left_stats[1];
                  best_f.left_h = lh;
                  best_f.right_g = right_stats[1];
                  best_f.right_h = rh;
                  best_f.left_out = PLConstantLeafOutput(best_f.left_g, lh, lambda_l2, max_delta_step);
                  best_f.right_out = PLConstantLeafOutput(best_f.right_g, rh, lambda_l2, max_delta_step);
                  best_f.left_score = sc_l;
                  best_f.right_score = sc_r;
                  best_f.left_cnt = lc;
                  best_f.right_cnt = rc;
                  best_f.cat_num_left = k + 1;
                  best_f.cat_from_right = static_cast<uint8_t>(dir);
                  best_f.default_left = 0u;
                  best_f.valid = 1u;
                }
              }
            }
            if (best_f.valid) {
              auto& cp = feat_cats[static_cast<size_t>(fi)];
              cp.num_left = best_f.cat_num_left;
              cp.sorted_bins.reserve(static_cast<size_t>(best_f.cat_num_left));
              for (int k = 0; k < best_f.cat_num_left; ++k) {
                const size_t pos = best_f.cat_from_right ? static_cast<size_t>(n_valid - 1 - k)
                                                         : static_cast<size_t>(k);
                cp.sorted_bins.push_back(cat_order[pos].second);
              }
            }
          }
        }
        feat_cands[static_cast<size_t>(fi)] = best_f;
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();

      int best_fi = -1;
      for (size_t fi = 0; fi < n_eval; ++fi) {
        const auto& c = feat_cands[fi];
        if (!c.valid) continue;
        if (best_fi < 0 || c.gain > st.best.gain ||
            (c.gain == st.best.gain && c.inner_feature < st.best.inner_feature)) {
          st.best = c;
          best_fi = static_cast<int>(fi);
        }
      }
      if (best_fi >= 0 && st.best.is_categorical) {
        st.best_cat = std::move(feat_cats[static_cast<size_t>(best_fi)]);
      }
      return true;
    };

    if (!evaluate_leaf(0)) return false;

    for (int split = 0; split < max_leaves - 1; ++split) {
      int best_leaf = -1;
      double best_gain = -1e30;
      for (int l = 0; l < static_cast<int>(leaves.size()); ++l) {
        const auto& c = leaves[static_cast<size_t>(l)].best;
        if (c.valid && c.gain > best_gain) {
          best_gain = c.gain;
          best_leaf = l;
        }
      }
      if (best_leaf < 0 || !(best_gain > min_gain)) break;

      const PLLeafState parent = leaves[static_cast<size_t>(best_leaf)];
      const PLSplitCandidate win = parent.best;
      const int inner_f = win.inner_feature;
      const int real_f = train_data->RealFeatureIndex(inner_f);
      const BinMapper* bm = train_data->FeatureBinMapper(inner_f);
      const uint8_t* bcol = impl_->pl_bins_host[static_cast<size_t>(inner_f)].data();
      const data_size_t beg = (*leaf_begin)[static_cast<size_t>(best_leaf)];
      const data_size_t cnt = (*leaf_count)[static_cast<size_t>(best_leaf)];
      int right_leaf = -1;
      data_size_t l_cnt = 0;

      if (!win.is_categorical) {
        const double real_thresh = train_data->RealThreshold(inner_f, win.threshold_bin);
        right_leaf = tree->Split(best_leaf, inner_f, real_f, win.threshold_bin, real_thresh,
                                 win.left_out, win.right_out, win.left_cnt, win.right_cnt,
                                 win.left_h, win.right_h, static_cast<float>(win.gain),
                                 bm->missing_type(), win.default_left != 0);
        const MissingType mtype = bm->missing_type();
        const uint32_t def_bin = bm->GetDefaultBin();
        const uint32_t max_bin = static_cast<uint32_t>(bm->num_bin() - 1);
        const bool def_left = (win.default_left != 0);
        data_size_t r_pos = cnt;
        for (data_size_t k = 0; k < cnt; ++k) {
          const data_size_t row = out_indices[beg + k];
          const uint32_t b = static_cast<uint32_t>(bcol[row]);
          bool go_left;
          if ((mtype == MissingType::Zero && b == def_bin) ||
              (mtype == MissingType::NaN && b == max_bin)) {
            go_left = def_left;
          } else {
            go_left = (b <= win.threshold_bin);
          }
          if (go_left) part_tmp[l_cnt++] = row;
          else part_tmp[--r_pos] = row;
        }
        std::memcpy(out_indices + beg, part_tmp.data(), static_cast<size_t>(l_cnt) * sizeof(data_size_t));
        // Reverse right half to preserve ascending row order.
        const data_size_t r_cnt = cnt - l_cnt;
        for (data_size_t k = 0; k < r_cnt; ++k) {
          out_indices[beg + l_cnt + k] = part_tmp[cnt - 1 - k];
        }
      } else {
        std::vector<uint32_t> cat_bins = parent.best_cat.sorted_bins;
        std::sort(cat_bins.begin(), cat_bins.end());
        std::vector<int> real_cats;
        real_cats.reserve(cat_bins.size());
        for (uint32_t b : cat_bins) real_cats.push_back(static_cast<int>(bm->BinToValue(b)));
        std::sort(real_cats.begin(), real_cats.end());
        const int max_real_cat = real_cats.empty() ? 0 : real_cats.back();
        const int max_bin_cat = cat_bins.empty() ? 0 : static_cast<int>(cat_bins.back());
        std::vector<uint32_t> bitset(static_cast<size_t>(max_real_cat / 32 + 1), 0u);
        for (int v : real_cats) {
          if (v >= 0) Common::InsertBitset(&bitset, v);
        }
        std::vector<uint32_t> bitset_inner(static_cast<size_t>(max_bin_cat / 32 + 1), 0u);
        for (uint32_t b : cat_bins) Common::InsertBitset(&bitset_inner, static_cast<int>(b));
        right_leaf = tree->SplitCategorical(
            best_leaf, inner_f, real_f,
            bitset_inner.data(), static_cast<int>(bitset_inner.size()),
            bitset.data(), static_cast<int>(bitset.size()),
            win.left_out, win.right_out, win.left_cnt, win.right_cnt,
            win.left_h, win.right_h, static_cast<float>(win.gain), bm->missing_type());
        data_size_t r_pos = cnt;
        for (data_size_t k = 0; k < cnt; ++k) {
          const data_size_t row = out_indices[beg + k];
          const uint32_t b = static_cast<uint32_t>(bcol[row]);
          const bool go_left = Common::FindInBitset(
              bitset_inner.data(), static_cast<int>(bitset_inner.size()), static_cast<int>(b));
          if (go_left) part_tmp[l_cnt++] = row;
          else part_tmp[--r_pos] = row;
        }
        std::memcpy(out_indices + beg, part_tmp.data(), static_cast<size_t>(l_cnt) * sizeof(data_size_t));
        const data_size_t r_cnt = cnt - l_cnt;
        for (data_size_t k = 0; k < r_cnt; ++k) {
          out_indices[beg + l_cnt + k] = part_tmp[cnt - 1 - k];
        }
      }
      col_sampler->SplitNode(best_leaf, right_leaf);

      (*leaf_begin)[static_cast<size_t>(best_leaf)] = beg;
      (*leaf_count)[static_cast<size_t>(best_leaf)] = l_cnt;
      (*leaf_begin)[static_cast<size_t>(right_leaf)] = beg + l_cnt;
      (*leaf_count)[static_cast<size_t>(right_leaf)] = cnt - l_cnt;

      std::vector<int> child_ancestor;
      BuildPLBasisForFeature(parent.ancestors, inner_f, !win.is_categorical, max_basis, &child_ancestor);
      leaves[static_cast<size_t>(best_leaf)] = PLLeafState{
          parent.depth + 1, win.left_g, win.left_h, win.left_score, child_ancestor, PLSplitCandidate{}, PLCatPayload{}};
      leaves.push_back(PLLeafState{
          parent.depth + 1, win.right_g, win.right_h, win.right_score, child_ancestor, PLSplitCandidate{}, PLCatPayload{}});

      if (static_cast<int>(leaves.size()) < max_leaves) {
        if (!evaluate_leaf(best_leaf)) return false;
        if (!evaluate_leaf(right_leaf)) return false;
      }
    }
  }
  return true;
}

}  // namespace metal
}  // namespace Falcata

#endif  // USE_METAL
