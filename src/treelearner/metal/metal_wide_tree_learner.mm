/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 *
 * Column-parallel mtry-only Apple Silicon Metal tree learner for ultra-wide (p >> n)
 * omics workloads (MetalWideTreeLearner). Mirrors src/treelearner/cuda/cuda_wide_tree_learner.cu
 * with native 1/2/4/8/16-bit column decoding, deterministic fixed-point integer histograms
 * (native 32-bit atomics for n <= 262,144 and 64-bit integer fallback for larger n),
 * double-double split scoring, and UMA shared buffers / bounded chunked streaming.
 */
#ifdef USE_METAL

#include "metal_wide_tree_learner.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <Falcata/tree_split_math.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../../metal/metal_context.hpp"
#include "metal_leaf_ops.hpp"

namespace Falcata {
namespace {

constexpr const char* kWideMetalLibKey = "falcata_wide_tree_metal_v3";
constexpr data_size_t kWideI32MaxRows = 262144;

struct WideMetalFloat2 {
  float x;
  float y;
};

inline WideMetalFloat2 WideDoubleToDD(double v) {
  const float hi = static_cast<float>(v);
  const float lo = static_cast<float>(v - static_cast<double>(hi));
  return WideMetalFloat2{hi, lo};
}

inline double WideDDToDouble(float hi, float lo) {
  return static_cast<double>(hi) + static_cast<double>(lo);
}

struct WideHistDispatchParams {
  int32_t total_pairs;
  int32_t pair_offset;
  int32_t has_pair_offsets;
  int32_t min_data_in_leaf;
  float min_sum_hessian;
  float min_gain_to_split;
  float lambda_l1;
  float lambda_l2;
  float max_delta_step;
  float path_smooth;
  int32_t extra_trees;
  uint32_t extra_seed;
  int32_t const_hess;
  int32_t use_i64;
  float scale_g;
  float scale_h;
  float inv_scale_g_hi;
  float inv_scale_g_lo;
  float inv_scale_h_hi;
  float inv_scale_h_lo;
};

struct WideReduceDispatchParams {
  int32_t n_act;
  int32_t pad0;
};

static const char* kWideMetalMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct WideMetalFeatureMeta {
  ulong col_byte_offset;
  uint num_bin;
  uint min_bin;
  uint max_bin;
  uint most_freq_bin;
  uint default_bin;
  uint offset;
  uchar bit_type;
  uchar missing_type;
  uchar is_single_feat;
  uchar pad0;
  float gain_weight;
  uint pad1;
  uint pad2;
};

struct WideMetalSplitCand {
  float gain_hi;
  float gain_lo;
  float left_g_hi;
  float left_g_lo;
  float left_h_hi;
  float left_h_lo;
  float right_g_hi;
  float right_g_lo;
  float right_h_hi;
  float right_h_lo;
  int left_cnt;
  int right_cnt;
  int inner_feat;
  uint threshold;
  uchar default_left;
  uchar valid;
  ushort pad0;
};

struct WideHistDispatchParams {
  int total_pairs;
  int pair_offset;
  int has_pair_offsets;
  int min_data_in_leaf;
  float min_sum_hessian;
  float min_gain_to_split;
  float lambda_l1;
  float lambda_l2;
  float max_delta_step;
  float path_smooth;
  int extra_trees;
  uint extra_seed;
  int const_hess;
  int use_i64;
  float scale_g;
  float scale_h;
  float inv_scale_g_hi;
  float inv_scale_g_lo;
  float inv_scale_h_hi;
  float inv_scale_h_lo;
};

struct WideReduceDispatchParams {
  int n_act;
  int pad0;
};

// Double-double arithmetic helpers (Dekker / Knuth two-sum & two-prod).
inline float2 dd_two_sum(float a, float b) {
  float s = a + b;
  float v = s - a;
  float e = (a - (s - v)) + (b - v);
  return float2(s, e);
}

inline float2 dd_quick_two_sum(float a, float b) {
  float s = a + b;
  float e = b - (s - a);
  return float2(s, e);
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
  float e = fma(a, b, -p);
  return float2(p, e);
}

inline float2 dd_mul(float2 a, float2 b) {
  float2 p = dd_two_prod(a.x, b.x);
  p.y += a.x * b.y + a.y * b.x;
  return dd_quick_two_sum(p.x, p.y);
}

inline float2 dd_div(float2 a, float2 b) {
  float q1 = a.x / b.x;
  float2 r = dd_sub(a, dd_mul(float2(q1, 0.0f), b));
  float q2 = r.x / b.x;
  float2 r2 = dd_sub(r, dd_mul(float2(q2, 0.0f), b));
  float q3 = r2.x / b.x;
  float2 out = dd_quick_two_sum(q1, q2);
  return dd_add(out, float2(q3, 0.0f));
}

inline float2 dd_from_i32_scaled(int v, float2 inv_scale) {
  const float hi = (float)v;
  const int v_hi = (int)hi;
  const float lo = (float)(v - v_hi);
  return dd_mul(float2(hi, lo), inv_scale);
}

inline float2 dd_from_i64_scaled(long v, float2 inv_scale) {
  const float hi = (float)v;
  const long v_hi = (long)hi;
  const float lo = (float)(v - v_hi);
  return dd_mul(float2(hi, lo), inv_scale);
}

inline void tg_atomic_add_i64(threadgroup atomic_uint* lo,
                              threadgroup atomic_uint* hi,
                              long delta) {
  const ulong u = as_type<ulong>(delta);
  const uint d_lo = (uint)(u & 0xFFFFFFFFUL);
  const uint d_hi = (uint)(u >> 32);
  const uint old_lo = atomic_fetch_add_explicit(lo, d_lo, memory_order_relaxed);
  const uint carry = (old_lo + d_lo < old_lo) ? 1u : 0u;
  atomic_fetch_add_explicit(hi, d_hi + carry, memory_order_relaxed);
}

inline long tg_load_i64(threadgroup atomic_uint* lo, threadgroup atomic_uint* hi) {
  const uint l = atomic_load_explicit(lo, memory_order_relaxed);
  const uint h = atomic_load_explicit(hi, memory_order_relaxed);
  return as_type<long>(((ulong)h << 32) | (ulong)l);
}

inline uint wide_decode_bin(device const uchar* col_ptr,
                            WideMetalFeatureMeta meta,
                            int row) {
  uint raw = 0u;
  if (meta.bit_type == 1u) {
    raw = ((uint)col_ptr[row >> 3] >> (row & 7)) & 0x1u;
  } else if (meta.bit_type == 2u) {
    raw = ((uint)col_ptr[row >> 2] >> ((row & 3) << 1)) & 0x3u;
  } else if (meta.bit_type == 4u) {
    raw = ((uint)col_ptr[row >> 1] >> ((row & 1) << 2)) & 0xfu;
  } else if (meta.bit_type == 8u) {
    raw = (uint)col_ptr[row];
  } else {
    device const ushort* p16 = reinterpret_cast<device const ushort*>(col_ptr);
    raw = (uint)p16[row];
  }
  if (meta.is_single_feat != 0u) {
    if (raw == 0u) return meta.most_freq_bin;
    return (meta.most_freq_bin == 0u) ? raw : (raw - 1u);
  }
  if (raw >= meta.min_bin && raw <= meta.max_bin) {
    return raw - meta.min_bin + meta.offset;
  }
  return meta.most_freq_bin;
}

inline float2 wide_threshold_l1(float2 g, float l1) {
  const float gv = g.x + g.y;
  if (gv > l1) return dd_sub(g, float2(l1, 0.0f));
  if (gv < -l1) return dd_add(g, float2(l1, 0.0f));
  return float2(0.0f, 0.0f);
}

inline float2 wide_leaf_output(float2 sum_g, float2 sum_h, int cnt,
                               float l1, float l2, float max_delta,
                               float path_smooth, float2 smooth_anchor) {
  float2 denom = dd_add(sum_h, float2(l2, 0.0f));
  if (!((denom.x + denom.y) > 1e-12f)) return float2(0.0f, 0.0f);
  float2 g = wide_threshold_l1(sum_g, l1);
  float2 out = dd_div(float2(-g.x, -g.y), denom);
  if (max_delta > 0.0f) {
    float ov = out.x + out.y;
    if (ov > max_delta) out = float2(max_delta, 0.0f);
    else if (ov < -max_delta) out = float2(-max_delta, 0.0f);
  }
  if (path_smooth > 1e-12f && cnt > 0) {
    float2 num = dd_add(dd_mul(out, float2((float)cnt, 0.0f)),
                        dd_mul(smooth_anchor, float2(path_smooth, 0.0f)));
    float2 den = dd_two_sum((float)cnt, path_smooth);
    out = dd_div(num, den);
  }
  return out;
}

inline float2 wide_leaf_gain(float2 sum_g, float2 sum_h, int cnt,
                             float l1, float l2, float max_delta,
                             float path_smooth, float2 smooth_anchor) {
  float2 denom = dd_add(sum_h, float2(l2, 0.0f));
  if (!((denom.x + denom.y) > 1e-12f)) return float2(0.0f, 0.0f);
  if (max_delta <= 0.0f && path_smooth <= 1e-12f) {
    float2 g = wide_threshold_l1(sum_g, l1);
    return dd_div(dd_mul(g, g), denom);
  }
  float2 out = wide_leaf_output(sum_g, sum_h, cnt, l1, l2, max_delta, path_smooth, smooth_anchor);
  float2 abs_out = (out.x + out.y < 0.0f) ? float2(-out.x, -out.y) : out;
  float2 t1 = dd_mul(dd_mul(float2(2.0f, 0.0f), sum_g), out);
  float2 t2 = dd_mul(denom, dd_mul(out, out));
  float2 t3 = dd_mul(float2(2.0f * l1, 0.0f), abs_out);
  float2 s = dd_add(dd_add(t1, t2), t3);
  return float2(-s.x, -s.y);
}

inline uint wide_hash_u32(uint a, uint b, uint c) {
  uint h = a * 0x9E3779B1u ^ b * 0x85EBCA77u ^ c * 0xC2B2AE3Du;
  h ^= h >> 16;
  h *= 0x7FEB352Du;
  h ^= h >> 15;
  h *= 0x846CA68Bu;
  h ^= h >> 16;
  return h;
}

kernel void wide_hist_and_split_metal(
    device const uchar* col_slab [[buffer(0)]],
    device const ulong* pair_col_offsets [[buffer(1)]],
    device const WideMetalFeatureMeta* feat_meta [[buffer(2)]],
    device const int2* qgh [[buffer(3)]],
    device const int* data_indices [[buffer(4)]],
    device const int* pair_leaf_slot [[buffer(5)]],
    device const int* pair_feat [[buffer(6)]],
    device const int* active_starts [[buffer(7)]],
    device const int* active_counts [[buffer(8)]],
    device const float2* active_sum_g [[buffer(9)]],
    device const float2* active_sum_h [[buffer(10)]],
    device const float2* active_parent_out [[buffer(11)]],
    device const float2* active_cur_out [[buffer(12)]],
    device const int* active_is_root [[buffer(13)]],
    device WideMetalSplitCand* out_cands [[buffer(14)]],
    constant WideHistDispatchParams& p [[buffer(15)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
  const int local_idx = (int)tgid;
  if (local_idx >= p.total_pairs) return;
  const int pair_idx = p.pair_offset + local_idx;

  const int slot = pair_leaf_slot[pair_idx];
  const int feat = pair_feat[pair_idx];
  const WideMetalFeatureMeta meta = feat_meta[feat];
  const int start = active_starts[slot];
  const int n_rows = active_counts[slot];

  if (meta.num_bin < 2u || n_rows < 2 * p.min_data_in_leaf || !(meta.gain_weight > 0.0f)) {
    if (tid == 0u) {
      out_cands[pair_idx].gain_hi = -1e30f;
      out_cands[pair_idx].gain_lo = 0.0f;
      out_cands[pair_idx].valid = 0u;
    }
    return;
  }

  threadgroup atomic_int tg_g[256];
  threadgroup atomic_int tg_h[256];
  threadgroup atomic_int tg_cnt[256];

  const uint nbins = meta.num_bin;
  if (tid < nbins) {
    atomic_store_explicit(&tg_g[tid], 0, memory_order_relaxed);
    if (p.const_hess == 0) {
      atomic_store_explicit(&tg_h[tid], 0, memory_order_relaxed);
    }
    atomic_store_explicit(&tg_cnt[tid], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong col_off = (p.has_pair_offsets != 0) ? pair_col_offsets[local_idx] : meta.col_byte_offset;
  device const uchar* col_ptr = col_slab + col_off;

  if (p.const_hess != 0) {
    for (int i = (int)tid; i < n_rows; i += 256) {
      const int r = data_indices[start + i];
      const uint b = wide_decode_bin(col_ptr, meta, r);
      const int2 qv = qgh[r];
      atomic_fetch_add_explicit(&tg_g[b], qv.x, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_cnt[b], 1, memory_order_relaxed);
    }
  } else {
    for (int i = (int)tid; i < n_rows; i += 256) {
      const int r = data_indices[start + i];
      const uint b = wide_decode_bin(col_ptr, meta, r);
      const int2 qv = qgh[r];
      atomic_fetch_add_explicit(&tg_g[b], qv.x, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[b], qv.y, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_cnt[b], 1, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const bool has_na_bin = (meta.missing_type == 2u);
  const uint max_num_bin = has_na_bin ? (nbins - 1u) : nbins;
  const uint na_bin = nbins - 1u;
  if (max_num_bin == 0u || (!has_na_bin && max_num_bin < 2u)) {
    if (tid == 0u) {
      out_cands[pair_idx].gain_hi = -1e30f;
      out_cands[pair_idx].gain_lo = 0.0f;
      out_cands[pair_idx].valid = 0u;
    }
    return;
  }

  // Parallel 256-bin SIMD prefix scan across all 8 simdgroups.
  const int bc = (tid < max_num_bin) ? atomic_load_explicit(&tg_cnt[tid], memory_order_relaxed) : 0;
  const int bg = (tid < max_num_bin) ? atomic_load_explicit(&tg_g[tid], memory_order_relaxed) : 0;
  const int bh = (tid < max_num_bin)
                     ? ((p.const_hess != 0) ? bc : atomic_load_explicit(&tg_h[tid], memory_order_relaxed))
                     : 0;

  int pg = simd_prefix_inclusive_sum(bg);
  int ph = simd_prefix_inclusive_sum(bh);
  int pc = simd_prefix_inclusive_sum(bc);

  threadgroup int wg[8];
  threadgroup int wh[8];
  threadgroup int wc[8];
  threadgroup uint w_min_occ[8];
  threadgroup uint w_max_occ[8];

  if (simd_lane == 31u) {
    wg[simd_id] = pg;
    wh[simd_id] = ph;
    wc[simd_id] = pc;
  }
  if (p.extra_trees != 0) {
    const uint occ_lo = (tid < max_num_bin && bc > 0) ? tid : max_num_bin;
    const uint occ_hi = (tid < max_num_bin && bc > 0) ? tid : 0u;
    const uint slo = simd_min(occ_lo);
    const uint shi = simd_max(occ_hi);
    if (simd_lane == 0u) {
      w_min_occ[simd_id] = slo;
      w_max_occ[simd_id] = shi;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_id == 0u && simd_lane < 8u) {
    wg[simd_lane] = simd_prefix_exclusive_sum(wg[simd_lane]);
    wh[simd_lane] = simd_prefix_exclusive_sum(wh[simd_lane]);
    wc[simd_lane] = simd_prefix_exclusive_sum(wc[simd_lane]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  pg += wg[simd_id];
  ph += wh[simd_id];
  pc += wc[simd_id];

  // With NaN missing bin, threshold (max_num_bin - 1) is also valid for dir=0 (all finite left, NaN right).
  const uint max_thresh = has_na_bin ? (max_num_bin - 1u) : (max_num_bin - 2u);
  uint et_lo = 0u;
  uint et_hi = max_thresh;
  bool et_empty = false;
  if (p.extra_trees != 0) {
    uint first_occ = max_num_bin;
    uint last_occ = 0u;
    for (uint w = 0u; w < 8u; ++w) {
      if (w_min_occ[w] < first_occ) first_occ = w_min_occ[w];
      if (w_max_occ[w] > last_occ) last_occ = w_max_occ[w];
    }
    if (first_occ >= last_occ && !has_na_bin) {
      et_empty = true;
    } else if (first_occ >= last_occ) {
      // Single finite bin + NaN: only finite-vs-NaN split is possible.
      et_lo = max_num_bin - 1u;
      et_hi = et_lo;
    } else {
      const uint span = last_occ - first_occ;
      const uint h = wide_hash_u32(p.extra_seed, (uint)slot, (uint)feat);
      et_lo = first_occ + (h % span);
      et_hi = et_lo;
    }
  }

  const float2 inv_g = float2(p.inv_scale_g_hi, p.inv_scale_g_lo);
  const float2 inv_h = float2(p.inv_scale_h_hi, p.inv_scale_h_lo);
  const float2 sum_g = active_sum_g[slot];
  const float2 sum_h = active_sum_h[slot];
  const float2 parent_out = active_parent_out[slot];
  const float2 cur_out = active_cur_out[slot];
  const float parent_ps = (active_is_root[slot] != 0) ? 0.0f : p.path_smooth;
  const float2 parent_gain = wide_leaf_gain(sum_g, sum_h, n_rows, p.lambda_l1, p.lambda_l2,
                                            p.max_delta_step, parent_ps, parent_out);

  const int na_c = has_na_bin ? atomic_load_explicit(&tg_cnt[na_bin], memory_order_relaxed) : 0;
  const int na_gi = has_na_bin ? atomic_load_explicit(&tg_g[na_bin], memory_order_relaxed) : 0;
  const int na_hi = has_na_bin ? ((p.const_hess != 0) ? na_c : atomic_load_explicit(&tg_h[na_bin], memory_order_relaxed)) : 0;

  const bool zero_missing = (meta.missing_type == 1u);
  const uint def_bin = meta.default_bin;
  const int def_c = (zero_missing && def_bin < max_num_bin)
                        ? atomic_load_explicit(&tg_cnt[def_bin], memory_order_relaxed)
                        : 0;
  const int def_gi = (zero_missing && def_bin < max_num_bin)
                         ? atomic_load_explicit(&tg_g[def_bin], memory_order_relaxed)
                         : 0;
  const int def_hi = (zero_missing && def_bin < max_num_bin)
                         ? ((p.const_hess != 0) ? def_c : atomic_load_explicit(&tg_h[def_bin], memory_order_relaxed))
                         : 0;

  WideMetalSplitCand my_best;
  my_best.gain_hi = -1e30f;
  my_best.gain_lo = 0.0f;
  my_best.left_g_hi = 0.0f; my_best.left_g_lo = 0.0f;
  my_best.left_h_hi = 0.0f; my_best.left_h_lo = 0.0f;
  my_best.right_g_hi = 0.0f; my_best.right_g_lo = 0.0f;
  my_best.right_h_hi = 0.0f; my_best.right_h_lo = 0.0f;
  my_best.left_cnt = 0;
  my_best.right_cnt = 0;
  my_best.inner_feat = feat;
  my_best.threshold = tid;
  my_best.default_left = 1u;
  my_best.valid = 0u;
  my_best.pad0 = 0u;

  float2 my_gain_dd = float2(-1e30f, 0.0f);

  if (!et_empty && tid <= max_thresh && tid >= et_lo && tid <= et_hi) {
    const bool is_na_only_thresh = (has_na_bin && tid == max_num_bin - 1u);
    const int n_dirs = (meta.missing_type != 0u && !is_na_only_thresh) ? 2 : 1;
    for (int dir = 0; dir < n_dirs; ++dir) {
      const uchar dl = (dir == 1) ? 1u : 0u;
      const bool missing_left = (dir == 1);
      int eff_gi = pg;
      int eff_hi = ph;
      int eff_lc = pc;
      if (missing_left && has_na_bin) {
        eff_gi += na_gi;
        eff_hi += na_hi;
        eff_lc += na_c;
      }
      if (zero_missing && def_bin < max_num_bin) {
        if (missing_left && tid < def_bin) {
          eff_gi += def_gi;
          eff_hi += def_hi;
          eff_lc += def_c;
        } else if (!missing_left && tid >= def_bin) {
          eff_gi -= def_gi;
          eff_hi -= def_hi;
          eff_lc -= def_c;
        }
      }
      const int eff_rc = n_rows - eff_lc;
      if (eff_lc < p.min_data_in_leaf || eff_rc < p.min_data_in_leaf) continue;

      const float2 eff_lg = dd_from_i32_scaled(eff_gi, inv_g);
      const float2 eff_lh = dd_from_i32_scaled(eff_hi, inv_h);
      const float2 eff_rg = dd_sub(sum_g, eff_lg);
      const float2 eff_rh = dd_sub(sum_h, eff_lh);
      if ((eff_lh.x + eff_lh.y) < p.min_sum_hessian || (eff_rh.x + eff_rh.y) < p.min_sum_hessian) continue;

      const float2 raw_gain = dd_sub(
          dd_add(wide_leaf_gain(eff_lg, eff_lh, eff_lc, p.lambda_l1, p.lambda_l2,
                                p.max_delta_step, p.path_smooth, cur_out),
                 wide_leaf_gain(eff_rg, eff_rh, eff_rc, p.lambda_l1, p.lambda_l2,
                                p.max_delta_step, p.path_smooth, cur_out)),
          parent_gain);
      const float2 net_gain = dd_sub(raw_gain, float2(p.min_gain_to_split, 0.0f));
      const float net_val = net_gain.x + net_gain.y;
      if (net_val > 1e-12f) {
        const float2 gain_dd = dd_mul(net_gain, float2(meta.gain_weight, 0.0f));
        const float2 diff = dd_sub(gain_dd, my_gain_dd);
        const float diff_val = diff.x + diff.y;
        if (my_best.valid == 0u || diff_val > 1e-12f ||
            (abs(diff_val) <= 1e-12f && dl > my_best.default_left)) {
          my_gain_dd = gain_dd;
          my_best.gain_hi = gain_dd.x;
          my_best.gain_lo = gain_dd.y;
          my_best.left_g_hi = eff_lg.x;
          my_best.left_g_lo = eff_lg.y;
          my_best.left_h_hi = eff_lh.x;
          my_best.left_h_lo = eff_lh.y;
          my_best.right_g_hi = eff_rg.x;
          my_best.right_g_lo = eff_rg.y;
          my_best.right_h_hi = eff_rh.x;
          my_best.right_h_lo = eff_rh.y;
          my_best.left_cnt = eff_lc;
          my_best.right_cnt = eff_rc;
          my_best.default_left = dl;
          my_best.valid = 1u;
        }
      }
    }
  }

  threadgroup WideMetalSplitCand tg_warp_best[8];
  const float my_g = (my_best.valid != 0u) ? (my_best.gain_hi + my_best.gain_lo) : -1e30f;
  const float sm = simd_max(my_g);
  const bool in_band = (my_best.valid != 0u) && (sm - my_g <= 1e-12f);
  const uint my_key = in_band ? ((tid << 1) | (1u - (uint)my_best.default_left)) : 0xFFFFFFFFu;
  const uint win_key = simd_min(my_key);
  if (win_key == 0xFFFFFFFFu) {
    if (simd_lane == 0u) {
      tg_warp_best[simd_id] = my_best;
    }
  } else if (my_key == win_key) {
    tg_warp_best[simd_id] = my_best;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    WideMetalSplitCand best = tg_warp_best[0];
    for (uint w = 1u; w < 8u; ++w) {
      const WideMetalSplitCand c = tg_warp_best[w];
      if (c.valid == 0u) continue;
      if (best.valid == 0u) {
        best = c;
        continue;
      }
      const float2 diff = dd_sub(float2(c.gain_hi, c.gain_lo), float2(best.gain_hi, best.gain_lo));
      const float dv = diff.x + diff.y;
      if (dv > 1e-12f || (abs(dv) <= 1e-12f && (c.threshold < best.threshold ||
          (c.threshold == best.threshold && c.default_left > best.default_left)))) {
        best = c;
      }
    }
    out_cands[pair_idx] = best;
  }
}

// High-precision 64-bit integer histogram kernel for large n_used (> 262,144 rows).
kernel void wide_hist_and_split_i64_metal(
    device const uchar* col_slab [[buffer(0)]],
    device const ulong* pair_col_offsets [[buffer(1)]],
    device const WideMetalFeatureMeta* feat_meta [[buffer(2)]],
    device const float2* fgh [[buffer(3)]],
    device const int* data_indices [[buffer(4)]],
    device const int* pair_leaf_slot [[buffer(5)]],
    device const int* pair_feat [[buffer(6)]],
    device const int* active_starts [[buffer(7)]],
    device const int* active_counts [[buffer(8)]],
    device const float2* active_sum_g [[buffer(9)]],
    device const float2* active_sum_h [[buffer(10)]],
    device const float2* active_parent_out [[buffer(11)]],
    device const float2* active_cur_out [[buffer(12)]],
    device const int* active_is_root [[buffer(13)]],
    device WideMetalSplitCand* out_cands [[buffer(14)]],
    constant WideHistDispatchParams& p [[buffer(15)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
  const int local_idx = (int)tgid;
  if (local_idx >= p.total_pairs) return;
  const int pair_idx = p.pair_offset + local_idx;

  const int slot = pair_leaf_slot[pair_idx];
  const int feat = pair_feat[pair_idx];
  const WideMetalFeatureMeta meta = feat_meta[feat];
  const int start = active_starts[slot];
  const int n_rows = active_counts[slot];

  if (meta.num_bin < 2u || n_rows < 2 * p.min_data_in_leaf || !(meta.gain_weight > 0.0f)) {
    if (tid == 0u) {
      out_cands[pair_idx].gain_hi = -1e30f;
      out_cands[pair_idx].gain_lo = 0.0f;
      out_cands[pair_idx].valid = 0u;
    }
    return;
  }

  threadgroup atomic_uint tg_g_lo[256];
  threadgroup atomic_uint tg_g_hi[256];
  threadgroup atomic_uint tg_h_lo[256];
  threadgroup atomic_uint tg_h_hi[256];
  threadgroup atomic_int tg_cnt[256];

  const uint nbins = meta.num_bin;
  if (tid < nbins) {
    atomic_store_explicit(&tg_g_lo[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_g_hi[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_h_lo[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_h_hi[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_cnt[tid], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong col_off = (p.has_pair_offsets != 0) ? pair_col_offsets[local_idx] : meta.col_byte_offset;
  device const uchar* col_ptr = col_slab + col_off;

  for (int i = (int)tid; i < n_rows; i += 256) {
    const int r = data_indices[start + i];
    const uint b = wide_decode_bin(col_ptr, meta, r);
    const float2 fv = fgh[r];
    const long qg = (long)rint(fv.x * p.scale_g);
    tg_atomic_add_i64(&tg_g_lo[b], &tg_g_hi[b], qg);
    if (p.const_hess == 0) {
      const long qh = (long)rint(fv.y * p.scale_h);
      tg_atomic_add_i64(&tg_h_lo[b], &tg_h_hi[b], qh);
    }
    atomic_fetch_add_explicit(&tg_cnt[b], 1, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid != 0u) return;

  const bool has_na_bin = (meta.missing_type == 2u);
  const uint max_num_bin = has_na_bin ? (nbins - 1u) : nbins;
  const uint na_bin = nbins - 1u;
  if (max_num_bin == 0u || (!has_na_bin && max_num_bin < 2u)) {
    out_cands[pair_idx].gain_hi = -1e30f;
    out_cands[pair_idx].gain_lo = 0.0f;
    out_cands[pair_idx].valid = 0u;
    return;
  }

  const float2 inv_g = float2(p.inv_scale_g_hi, p.inv_scale_g_lo);
  const float2 inv_h = float2(p.inv_scale_h_hi, p.inv_scale_h_lo);
  const float2 sum_g = active_sum_g[slot];
  const float2 sum_h = active_sum_h[slot];
  const float2 parent_out = active_parent_out[slot];
  const float2 cur_out = active_cur_out[slot];
  const float parent_ps = (active_is_root[slot] != 0) ? 0.0f : p.path_smooth;
  const float2 parent_gain = wide_leaf_gain(sum_g, sum_h, n_rows, p.lambda_l1, p.lambda_l2,
                                            p.max_delta_step, parent_ps, parent_out);

  const int na_cnt = has_na_bin ? atomic_load_explicit(&tg_cnt[na_bin], memory_order_relaxed) : 0;
  const float2 na_g = has_na_bin ? dd_from_i64_scaled(tg_load_i64(&tg_g_lo[na_bin], &tg_g_hi[na_bin]), inv_g)
                                 : float2(0.0f, 0.0f);
  const float2 na_h = has_na_bin ? ((p.const_hess != 0)
                                        ? dd_from_i32_scaled(na_cnt, inv_h)
                                        : dd_from_i64_scaled(tg_load_i64(&tg_h_lo[na_bin], &tg_h_hi[na_bin]), inv_h))
                                 : float2(0.0f, 0.0f);

  const uint max_thresh = has_na_bin ? (max_num_bin - 1u) : (max_num_bin - 2u);
  uint et_lo = 0u;
  uint et_hi = max_thresh;
  if (p.extra_trees != 0) {
    uint first_occ = max_num_bin;
    uint last_occ = 0u;
    for (uint b = 0u; b < max_num_bin; ++b) {
      if (atomic_load_explicit(&tg_cnt[b], memory_order_relaxed) > 0) {
        if (first_occ == max_num_bin) first_occ = b;
        last_occ = b;
      }
    }
    if (first_occ >= last_occ && !has_na_bin) {
      out_cands[pair_idx].gain_hi = -1e30f;
      out_cands[pair_idx].gain_lo = 0.0f;
      out_cands[pair_idx].valid = 0u;
      return;
    } else if (first_occ >= last_occ) {
      et_lo = max_num_bin - 1u;
      et_hi = et_lo;
    } else {
      const uint span = last_occ - first_occ;
      const uint h = wide_hash_u32(p.extra_seed, (uint)slot, (uint)feat);
      et_lo = first_occ + (h % span);
      et_hi = et_lo;
    }
  }

  WideMetalSplitCand best;
  best.gain_hi = -1e30f;
  best.gain_lo = 0.0f;
  best.left_g_hi = 0.0f; best.left_g_lo = 0.0f;
  best.left_h_hi = 0.0f; best.left_h_lo = 0.0f;
  best.right_g_hi = 0.0f; best.right_g_lo = 0.0f;
  best.right_h_hi = 0.0f; best.right_h_lo = 0.0f;
  best.left_cnt = 0;
  best.right_cnt = 0;
  best.inner_feat = feat;
  best.threshold = 0u;
  best.default_left = 1u;
  best.valid = 0u;
  best.pad0 = 0u;
  float2 best_gain_dd = float2(-1e30f, 0.0f);

  const bool zero_missing = (meta.missing_type == 1u);
  const uint def_bin = meta.default_bin;
  const int def_c = (zero_missing && def_bin < max_num_bin)
                        ? atomic_load_explicit(&tg_cnt[def_bin], memory_order_relaxed) : 0;
  const float2 def_g = (zero_missing && def_bin < max_num_bin)
                           ? dd_from_i64_scaled(tg_load_i64(&tg_g_lo[def_bin], &tg_g_hi[def_bin]), inv_g)
                           : float2(0.0f, 0.0f);
  const float2 def_h = (zero_missing && def_bin < max_num_bin)
                           ? ((p.const_hess != 0)
                                  ? dd_from_i32_scaled(def_c, inv_h)
                                  : dd_from_i64_scaled(tg_load_i64(&tg_h_lo[def_bin], &tg_h_hi[def_bin]), inv_h))
                           : float2(0.0f, 0.0f);

  const int n_dirs = (meta.missing_type != 0u) ? 2 : 1;
  for (int dir = 0; dir < n_dirs; ++dir) {
    const uchar dl = (dir == 1) ? 1u : 0u;
    const bool missing_left = (dir == 1);
    float2 lg = (missing_left && has_na_bin) ? na_g : float2(0.0f, 0.0f);
    float2 lh = (missing_left && has_na_bin) ? na_h : float2(0.0f, 0.0f);
    int lc = (missing_left && has_na_bin) ? na_cnt : 0;

    for (uint b = 0u; b <= max_thresh; ++b) {
      const int bc = atomic_load_explicit(&tg_cnt[b], memory_order_relaxed);
      const float2 bg = dd_from_i64_scaled(tg_load_i64(&tg_g_lo[b], &tg_g_hi[b]), inv_g);
      const float2 bh = (p.const_hess != 0)
                            ? dd_from_i32_scaled(bc, inv_h)
                            : dd_from_i64_scaled(tg_load_i64(&tg_h_lo[b], &tg_h_hi[b]), inv_h);
      lg = dd_add(lg, bg);
      lh = dd_add(lh, bh);
      lc += bc;
      if (b < et_lo || b > et_hi) continue;
      if (missing_left && has_na_bin && b == max_num_bin - 1u) continue;

      float2 eff_lg = lg;
      float2 eff_lh = lh;
      int eff_lc = lc;
      if (zero_missing && def_bin < max_num_bin) {
        if (missing_left && b < def_bin) {
          eff_lg = dd_add(eff_lg, def_g);
          eff_lh = dd_add(eff_lh, def_h);
          eff_lc += def_c;
        } else if (!missing_left && b >= def_bin) {
          eff_lg = dd_sub(eff_lg, def_g);
          eff_lh = dd_sub(eff_lh, def_h);
          eff_lc -= def_c;
        }
      }
      const int eff_rc = n_rows - eff_lc;
      if (eff_lc < p.min_data_in_leaf || eff_rc < p.min_data_in_leaf) continue;
      const float2 eff_rg = dd_sub(sum_g, eff_lg);
      const float2 eff_rh = dd_sub(sum_h, eff_lh);
      if ((eff_lh.x + eff_lh.y) < p.min_sum_hessian || (eff_rh.x + eff_rh.y) < p.min_sum_hessian) continue;

      const float2 raw_gain = dd_sub(
          dd_add(wide_leaf_gain(eff_lg, eff_lh, eff_lc, p.lambda_l1, p.lambda_l2,
                                p.max_delta_step, p.path_smooth, cur_out),
                 wide_leaf_gain(eff_rg, eff_rh, eff_rc, p.lambda_l1, p.lambda_l2,
                                p.max_delta_step, p.path_smooth, cur_out)),
          parent_gain);
      const float2 net_gain = dd_sub(raw_gain, float2(p.min_gain_to_split, 0.0f));
      if ((net_gain.x + net_gain.y) > 1e-12f) {
        const float2 gain_dd = dd_mul(net_gain, float2(meta.gain_weight, 0.0f));
        const float2 diff = dd_sub(gain_dd, best_gain_dd);
        const float diff_val = diff.x + diff.y;
        if (best.valid == 0u || diff_val > 1e-12f ||
            (abs(diff_val) <= 1e-12f &&
             (b < best.threshold || (b == best.threshold && dl > best.default_left)))) {
          best_gain_dd = gain_dd;
          best.gain_hi = gain_dd.x;
          best.gain_lo = gain_dd.y;
          best.left_g_hi = eff_lg.x;
          best.left_g_lo = eff_lg.y;
          best.left_h_hi = eff_lh.x;
          best.left_h_lo = eff_lh.y;
          best.right_g_hi = eff_rg.x;
          best.right_g_lo = eff_rg.y;
          best.right_h_hi = eff_rh.x;
          best.right_h_lo = eff_rh.y;
          best.left_cnt = eff_lc;
          best.right_cnt = eff_rc;
          best.inner_feat = feat;
          best.threshold = b;
          best.default_left = dl;
          best.valid = 1u;
        }
      }
    }
  }
  out_cands[pair_idx] = best;
}

kernel void wide_reduce_best_split_metal(
    device const WideMetalSplitCand* cands [[buffer(0)]],
    device const int* leaf_pair_offsets [[buffer(1)]],
    device WideMetalSplitCand* out_best [[buffer(2)]],
    constant WideReduceDispatchParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
  const int slot = (int)gid;
  if (slot >= p.n_act) return;
  const int p0 = leaf_pair_offsets[slot];
  const int p1 = leaf_pair_offsets[slot + 1];

  WideMetalSplitCand best;
  best.gain_hi = -1e30f;
  best.gain_lo = 0.0f;
  best.valid = 0u;
  best.inner_feat = 0;
  best.threshold = 0u;
  best.default_left = 1u;
  best.left_cnt = 0;
  best.right_cnt = 0;
  best.left_g_hi = 0.0f; best.left_g_lo = 0.0f;
  best.left_h_hi = 0.0f; best.left_h_lo = 0.0f;
  best.right_g_hi = 0.0f; best.right_g_lo = 0.0f;
  best.right_h_hi = 0.0f; best.right_h_lo = 0.0f;
  best.pad0 = 0u;

  for (int i = p0; i < p1; ++i) {
    const WideMetalSplitCand c = cands[i];
    if (c.valid == 0u) continue;
    const float2 diff = dd_sub(float2(c.gain_hi, c.gain_lo), float2(best.gain_hi, best.gain_lo));
    const float dv = diff.x + diff.y;
    if (best.valid == 0u || dv > 1e-12f ||
        (abs(dv) <= 1e-12f && c.inner_feat < best.inner_feat)) {
      best = c;
    }
  }
  out_best[slot] = best;
}
)MSL";

double ComputeWideFixedScale(double max_abs_val, int64_t n_rows, int target_bits) {
  const double bound = std::max(max_abs_val, 1e-30) * static_cast<double>(std::max<int64_t>(1, n_rows));
  int exp_val = 0;
  std::frexp(bound, &exp_val);
  int shift = target_bits - exp_val;
  if (shift > 60) shift = 60;
  if (shift < -60) shift = -60;
  return std::ldexp(1.0, shift);
}

inline uint32_t HostDecodeWideBin(const uint8_t* col_ptr, const WideMetalFeatureMeta& meta, data_size_t row) {
  uint32_t raw = 0u;
  if (meta.bit_type == 1u) {
    raw = static_cast<uint32_t>((col_ptr[row >> 3] >> (row & 7)) & 0x1u);
  } else if (meta.bit_type == 2u) {
    raw = static_cast<uint32_t>((col_ptr[row >> 2] >> ((row & 3) << 1)) & 0x3u);
  } else if (meta.bit_type == 4u) {
    raw = static_cast<uint32_t>((col_ptr[row >> 1] >> ((row & 1) << 2)) & 0xfu);
  } else if (meta.bit_type == 8u) {
    raw = static_cast<uint32_t>(col_ptr[row]);
  } else {
    raw = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(col_ptr)[row]);
  }
  if (meta.is_single_feat != 0u) {
    if (raw == 0u) return meta.most_freq_bin;
    return (meta.most_freq_bin == 0u) ? raw : (raw - 1u);
  }
  if (raw >= meta.min_bin && raw <= meta.max_bin) {
    return raw - meta.min_bin + meta.offset;
  }
  return meta.most_freq_bin;
}

id<MTLBuffer> AllocShared(id<MTLDevice> dev, size_t bytes) {
  const size_t nbytes = std::max<size_t>(bytes, 16);
  id<MTLBuffer> buf = [dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
  if (buf == nil) {
    Log::Fatal("MetalWideTreeLearner: failed to allocate %zu bytes", nbytes);
  }
  return buf;
}

void EnsureShared(id<MTLDevice> dev, id<MTLBuffer> __strong& buf, size_t bytes) {
  const size_t nbytes = std::max<size_t>(bytes, 16);
  if (buf != nil && [buf length] >= nbytes) return;
  buf = AllocShared(dev, nbytes);
}

id<MTLComputePipelineState> GetWidePSO(const char* name) {
  void* raw = metal::MetalContext::Instance().GetOrCreatePipeline(
      kWideMetalLibKey, kWideMetalMSL, name, metal::MetalMathMode::kSafe);
  if (raw == nullptr) {
    Log::Fatal("MetalWideTreeLearner: failed to compile pipeline '%s'", name);
  }
  return (__bridge id<MTLComputePipelineState>)raw;
}

void CommitAndWait(id<MTLCommandBuffer> cb, const char* label) {
  [cb commit];
  [cb waitUntilCompleted];
  if ([cb status] != MTLCommandBufferStatusCompleted) {
    Log::Fatal("MetalWideTreeLearner: command buffer '%s' failed (status=%ld)",
               label, static_cast<long>([cb status]));
  }
}

void DecodeSparseColToU8(const Dataset* ds, int inner_f, data_size_t num_data, uint8_t* dst) {
  std::unique_ptr<BinIterator> iter(ds->FeatureIterator(inner_f));
  iter->Reset(0);
  for (data_size_t r = 0; r < num_data; ++r) {
    dst[static_cast<size_t>(r)] = static_cast<uint8_t>(iter->Get(r));
  }
}

}  // namespace

struct MetalWideTreeLearner::MetalWideState {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLComputePipelineState> pso_hist_i32 = nil;
  id<MTLComputePipelineState> pso_hist_i64 = nil;
  id<MTLComputePipelineState> pso_reduce = nil;

  id<MTLBuffer> buf_resident_cols = nil;
  id<MTLBuffer> buf_staged_cols = nil;
  id<MTLBuffer> buf_feat_meta = nil;
  id<MTLBuffer> buf_pair_offsets = nil;
  id<MTLBuffer> buf_gh = nil;
  id<MTLBuffer> buf_data_indices = nil;
  id<MTLBuffer> buf_tmp_indices = nil;
  id<MTLBuffer> buf_pair_leaf_slot = nil;
  id<MTLBuffer> buf_pair_feat = nil;
  id<MTLBuffer> buf_act_starts = nil;
  id<MTLBuffer> buf_act_counts = nil;
  id<MTLBuffer> buf_act_sum_g = nil;
  id<MTLBuffer> buf_act_sum_h = nil;
  id<MTLBuffer> buf_act_pout = nil;
  id<MTLBuffer> buf_act_cout = nil;
  id<MTLBuffer> buf_act_is_root = nil;
  id<MTLBuffer> buf_leaf_pair_offsets = nil;
  id<MTLBuffer> buf_cands = nil;
  id<MTLBuffer> buf_best = nil;
};

MetalWideTreeLearner::MetalWideTreeLearner(const Config* config) : config_(config) {}

MetalWideTreeLearner::~MetalWideTreeLearner() = default;

bool MetalWideTreeLearner::CanUse(const Dataset* train_data, const Config* config,
                                  const ColSampler& col_sampler) {
  if (train_data == nullptr || config == nullptr) return false;
  const int nf = train_data->num_features();
  const data_size_t num_rows = train_data->num_data();
  if (nf <= 0 || num_rows <= 0) return false;
  const bool custom_bio_sampling = !config->split_select_weights.empty() ||
                                   !config->always_split_variables.empty() ||
                                   !config->feature_groups.empty() ||
                                   !config->feature_group_weights.empty();
  const bool wide_shape = (nf >= 1024) && ((nf > num_rows) ||
      (static_cast<uint64_t>(nf) * static_cast<uint64_t>(config->num_leaves) * 256ULL * 16ULL >
       (256ULL << 20)));
  const bool bynode_active =
      (config->wide_bynode_histograms && config->feature_fraction_bynode < 0.5) || custom_bio_sampling;
  if (!(wide_shape && bynode_active) && !custom_bio_sampling) return false;
  if (config->tree_growth == std::string("oblivious") ||
      config->tree_mode == std::string("vector_leaf") ||
      config->linear_tree ||
      config->split_axis == std::string("sparse_oblique") ||
      !config->monotone_constraints.empty() ||
      !config->forcedsplits_filename.empty() ||
      !config->interaction_constraints_vector.empty() ||
      config->honest ||
      config->pgbm_leaf_variance ||
      config->quant_mode != std::string("none") ||
      config->post_prune_gamma > 0.0 ||
      config->missing_value_policy != std::string("default_direction") ||
      (!config->era_split_mode.empty() && config->era_split_mode != std::string("none")) ||
      config->cegb_penalty_split > 0.0 ||
      !config->cegb_penalty_feature_lazy.empty() ||
      !config->cegb_penalty_feature_coupled.empty() ||
      config->objective == std::string("regression_l1") ||
      config->objective == std::string("l1") ||
      config->objective == std::string("huber") ||
      config->objective == std::string("fair") ||
      config->objective == std::string("quantile") ||
      config->objective == std::string("multi_quantile") ||
      config->objective == std::string("mape")) {
    return false;
  }
  (void)col_sampler;
  for (int f = 0; f < nf; ++f) {
    const BinMapper* bm = train_data->FeatureBinMapper(f);
    if (bm == nullptr || bm->bin_type() != BinType::NumericalBin || bm->num_bin() > 256) {
      return false;
    }
  }
  return true;
}

void MetalWideTreeLearner::UpdateFeatureGainWeights(const ColSampler& col_sampler) {
  for (int f = 0; f < num_features_; ++f) {
    const int raw_f = train_data_->RealFeatureIndex(f);
    double gw = col_sampler.feature_group_gain_weight(f);
    if (!config_->feature_contri.empty() &&
        raw_f >= 0 && static_cast<size_t>(raw_f) < config_->feature_contri.size()) {
      const double fc = config_->feature_contri[static_cast<size_t>(raw_f)];
      gw *= (fc > 0.0) ? fc : 0.0;
    }
    h_feat_meta_[static_cast<size_t>(f)].gain_weight = static_cast<float>(gw);
  }
  EnsureShared(state_->dev, state_->buf_feat_meta, h_feat_meta_.size() * sizeof(WideMetalFeatureMeta));
  std::memcpy(state_->buf_feat_meta.contents, h_feat_meta_.data(),
              h_feat_meta_.size() * sizeof(WideMetalFeatureMeta));
}

void MetalWideTreeLearner::BuildColumnStorage(const Dataset* train_data, const ColSampler& col_sampler) {
  num_data_ = train_data->num_data();
  num_features_ = train_data->num_features();
  h_feat_meta_.resize(static_cast<size_t>(num_features_));
  h_col_ptrs_.assign(static_cast<size_t>(num_features_), nullptr);
  h_col_bytes_.assign(static_cast<size_t>(num_features_), 0);
  h_col_is_sparse_.assign(static_cast<size_t>(num_features_), 0u);

  std::vector<int> group_feat_cnt(static_cast<size_t>(train_data->num_feature_groups()), 0);
  for (int f = 0; f < num_features_; ++f) {
    ++group_feat_cnt[static_cast<size_t>(train_data->Feature2Group(f))];
  }

  size_t total_bytes = 0;
  for (int f = 0; f < num_features_; ++f) {
    const int g = train_data->Feature2Group(f);
    const bool is_multi_val = train_data->IsMultiGroup(g);
    uint8_t bit_type = 8;
    uint32_t d_min = 0, d_max = 0, d_mfb = 0;
    const void* col_ptr = train_data->GetDenseFeatureData(f, &bit_type, &d_min, &d_max, &d_mfb);

    WideMetalFeatureMeta& meta = h_feat_meta_[static_cast<size_t>(f)];
    const BinMapper* bm = train_data->FeatureBinMapper(f);
    meta.num_bin = static_cast<uint32_t>(bm->num_bin());
    meta.min_bin = train_data->feature_min_bin(f);
    meta.max_bin = train_data->feature_max_bin(f);
    meta.most_freq_bin = bm->GetMostFreqBin();
    meta.default_bin = bm->GetDefaultBin();
    meta.offset = (meta.most_freq_bin == 0u) ? 1u : 0u;
    meta.missing_type = static_cast<uint8_t>(bm->missing_type());
    meta.is_single_feat = (is_multi_val || group_feat_cnt[static_cast<size_t>(g)] == 1) ? 1u : 0u;
    meta.pad0 = 0u;
    meta.gain_weight = 1.0f;
    meta.pad1 = 0u;
    meta.pad2 = 0u;

    size_t cbytes = 0;
    if (col_ptr != nullptr && (bit_type == 1u || bit_type == 2u || bit_type == 4u ||
                               bit_type == 8u || bit_type == 16u)) {
      meta.bit_type = bit_type;
      if (bit_type == 1u) {
        cbytes = (static_cast<size_t>(num_data_) + 7u) / 8u;
      } else if (bit_type == 2u) {
        cbytes = (static_cast<size_t>(num_data_) + 3u) / 4u;
      } else if (bit_type == 4u) {
        cbytes = (static_cast<size_t>(num_data_) + 1u) / 2u;
      } else if (bit_type == 8u) {
        cbytes = static_cast<size_t>(num_data_);
      } else {
        cbytes = static_cast<size_t>(num_data_) * sizeof(uint16_t);
      }
      h_col_ptrs_[static_cast<size_t>(f)] = reinterpret_cast<const uint8_t*>(col_ptr);
    } else {
      // Sparse or 32-bit column: keep lazy on host (decoded on-demand into resident slab or staging buffer).
      meta.bit_type = 8u;
      meta.is_single_feat = 0u;
      meta.min_bin = 0u;
      meta.max_bin = meta.num_bin > 0u ? (meta.num_bin - 1u) : 0u;
      meta.offset = 0u;
      cbytes = static_cast<size_t>(num_data_);
      h_col_is_sparse_[static_cast<size_t>(f)] = 1u;
    }
    const size_t aligned = (cbytes + 15u) & ~size_t{15};
    meta.col_byte_offset = total_bytes;
    h_col_bytes_[static_cast<size_t>(f)] = cbytes;
    total_bytes += aligned;
  }

  auto& ctx = metal::MetalContext::Instance();
  const size_t working_set = ctx.RecommendedMaxWorkingSetSize();
  const size_t max_buf = ctx.MaxBufferLength();
  const size_t safe_max_buf = (max_buf > 0) ? (max_buf / 2) : (size_t{1} << 30);
  size_t col_budget = std::min<size_t>(
      std::min<size_t>(working_set / 3, size_t{2} << 30),
      safe_max_buf);
  if (const char* env = std::getenv("FALCATA_WIDE_GPU_COL_BUDGET_MB"); env != nullptr) {
    const int64_t mb = std::atoll(env);
    if (mb >= 0) col_budget = static_cast<size_t>(mb) << 20;
  }
  max_stage_bytes_ = std::max<size_t>(
      std::min<size_t>(std::max<size_t>(col_budget, size_t{16} << 20), safe_max_buf),
      (static_cast<size_t>(num_data_) * sizeof(uint16_t) + 15u) & ~size_t{15});

  streaming_mode_ = (total_bytes > col_budget);
  if (!streaming_mode_) {
    EnsureShared(state_->dev, state_->buf_resident_cols, total_bytes);
    uint8_t* dst_slab = reinterpret_cast<uint8_t*>(state_->buf_resident_cols.contents);
    std::memset(dst_slab, 0, total_bytes);
    OMP_INIT_EX();
    #pragma omp parallel for schedule(static) num_threads(OMP_NUM_THREADS())
    for (int f = 0; f < num_features_; ++f) {
      OMP_LOOP_EX_BEGIN();
      uint8_t* dst = dst_slab + h_feat_meta_[static_cast<size_t>(f)].col_byte_offset;
      if (h_col_is_sparse_[static_cast<size_t>(f)] != 0u) {
        DecodeSparseColToU8(train_data, f, num_data_, dst);
        h_col_ptrs_[static_cast<size_t>(f)] = dst;
      } else {
        std::memcpy(dst, h_col_ptrs_[static_cast<size_t>(f)], h_col_bytes_[static_cast<size_t>(f)]);
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
    Log::Info("MetalWideTreeLearner: resident UMA column slab %.2f MiB (%d features x %d rows).",
              static_cast<double>(total_bytes) / static_cast<double>(1ULL << 20),
              num_features_, num_data_);
  } else {
    state_->buf_resident_cols = nil;
    Log::Info("MetalWideTreeLearner: bounded UMA streaming active (%.2f MiB cols > %.2f MiB budget, stage cap %.2f MiB).",
              static_cast<double>(total_bytes) / static_cast<double>(1ULL << 20),
              static_cast<double>(col_budget) / static_cast<double>(1ULL << 20),
              static_cast<double>(max_stage_bytes_) / static_cast<double>(1ULL << 20));
  }
  UpdateFeatureGainWeights(col_sampler);
}

void MetalWideTreeLearner::Init(const Dataset* train_data, const Config* config,
                                const ColSampler& col_sampler, bool is_constant_hessian) {
  config_ = config;
  train_data_ = train_data;
  is_constant_hessian_ = is_constant_hessian;
  has_bag_ = false;
  bag_indices_ptr_ = nullptr;
  bag_num_data_ = train_data->num_data();
  last_num_leaves_ = 1;
  h_last_leaf_starts_.assign(1, 0);
  h_last_leaf_counts_.assign(1, 0);

  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("MetalWideTreeLearner: no usable Apple Metal GPU device found.");
  }
  state_ = std::make_unique<MetalWideState>();
  state_->dev = (__bridge id<MTLDevice>)ctx.device();
  state_->queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
  state_->pso_hist_i32 = GetWidePSO("wide_hist_and_split_metal");
  state_->pso_hist_i64 = GetWidePSO("wide_hist_and_split_i64_metal");
  state_->pso_reduce = GetWidePSO("wide_reduce_best_split_metal");

  BuildColumnStorage(train_data, col_sampler);

  EnsureShared(state_->dev, state_->buf_gh, static_cast<size_t>(num_data_) * 2ULL * sizeof(int32_t));
  EnsureShared(state_->dev, state_->buf_data_indices, static_cast<size_t>(num_data_) * sizeof(int32_t));
  EnsureShared(state_->dev, state_->buf_tmp_indices, static_cast<size_t>(num_data_) * sizeof(int32_t));
  EnsureShared(state_->dev, state_->buf_pair_offsets, 16);
}

void MetalWideTreeLearner::ResetConfig(const Config* config, const ColSampler& col_sampler) {
  config_ = config;
  UpdateFeatureGainWeights(col_sampler);
}

void MetalWideTreeLearner::SetConstantHessian(bool is_constant_hessian) {
  is_constant_hessian_ = is_constant_hessian;
}

void MetalWideTreeLearner::SetBaggingData(const data_size_t* used_indices, data_size_t num_used) {
  bag_indices_ptr_ = used_indices;
  bag_num_data_ = num_used;
  has_bag_ = (used_indices != nullptr && num_used < num_data_);
}

void MetalWideTreeLearner::SetLeafPartitionFromPred(const std::vector<int>& leaf_pred, int num_leaves) {
  last_num_leaves_ = std::max(1, num_leaves);
  h_last_leaf_starts_.assign(static_cast<size_t>(last_num_leaves_), 0);
  h_last_leaf_counts_.assign(static_cast<size_t>(last_num_leaves_), 0);
  const data_size_t n = static_cast<data_size_t>(leaf_pred.size());
  if (n <= 0) return;
  for (data_size_t i = 0; i < n; ++i) {
    const int lid = leaf_pred[static_cast<size_t>(i)];
    if (lid >= 0 && lid < last_num_leaves_) {
      ++h_last_leaf_counts_[static_cast<size_t>(lid)];
    }
  }
  int32_t cursor = 0;
  for (int l = 0; l < last_num_leaves_; ++l) {
    h_last_leaf_starts_[static_cast<size_t>(l)] = cursor;
    cursor += h_last_leaf_counts_[static_cast<size_t>(l)];
  }
  EnsureShared(state_->dev, state_->buf_data_indices, static_cast<size_t>(std::max<int32_t>(1, cursor)) * sizeof(int32_t));
  int32_t* dst = reinterpret_cast<int32_t*>(state_->buf_data_indices.contents);
  std::vector<int32_t> write_pos = h_last_leaf_starts_;
  for (data_size_t i = 0; i < n; ++i) {
    const int lid = leaf_pred[static_cast<size_t>(i)];
    if (lid >= 0 && lid < last_num_leaves_) {
      dst[write_pos[static_cast<size_t>(lid)]++] = static_cast<int32_t>(i);
    }
  }
}

void MetalWideTreeLearner::StageColumnRange(const std::vector<int32_t>& sampled_feats,
                                            int32_t pair_begin, int32_t pair_end,
                                            std::vector<uint64_t>* out_pair_offsets) {
  const int32_t count = pair_end - pair_begin;
  std::unordered_map<int32_t, uint64_t> feat_to_off;
  feat_to_off.reserve(static_cast<size_t>(count) * 2 + 1);
  size_t total_bytes = 0;
  std::vector<int32_t> unique_feats;
  unique_feats.reserve(static_cast<size_t>(count));
  for (int32_t i = pair_begin; i < pair_end; ++i) {
    const int32_t f = sampled_feats[static_cast<size_t>(i)];
    if (feat_to_off.find(f) == feat_to_off.end()) {
      feat_to_off[f] = total_bytes;
      unique_feats.push_back(f);
      const size_t aligned = (h_col_bytes_[static_cast<size_t>(f)] + 15u) & ~size_t{15};
      total_bytes += aligned;
    }
  }
  EnsureShared(state_->dev, state_->buf_staged_cols, total_bytes);
  uint8_t* stage_ptr = reinterpret_cast<uint8_t*>(state_->buf_staged_cols.contents);
  OMP_INIT_EX();
  #pragma omp parallel for schedule(dynamic, 4) num_threads(OMP_NUM_THREADS()) if (unique_feats.size() >= 8)
  for (size_t ui = 0; ui < unique_feats.size(); ++ui) {
    OMP_LOOP_EX_BEGIN();
    const int32_t f = unique_feats[ui];
    uint8_t* dst = stage_ptr + feat_to_off[f];
    if (h_col_is_sparse_[static_cast<size_t>(f)] != 0u) {
      DecodeSparseColToU8(train_data_, f, num_data_, dst);
    } else {
      std::memcpy(dst, h_col_ptrs_[static_cast<size_t>(f)], h_col_bytes_[static_cast<size_t>(f)]);
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();

  out_pair_offsets->resize(static_cast<size_t>(count));
  for (int32_t i = 0; i < count; ++i) {
    (*out_pair_offsets)[static_cast<size_t>(i)] = feat_to_off[sampled_feats[static_cast<size_t>(pair_begin + i)]];
  }
  EnsureShared(state_->dev, state_->buf_pair_offsets, out_pair_offsets->size() * sizeof(uint64_t));
  if (!out_pair_offsets->empty()) {
    std::memcpy(state_->buf_pair_offsets.contents, out_pair_offsets->data(),
                out_pair_offsets->size() * sizeof(uint64_t));
  }
}

Tree* MetalWideTreeLearner::Train(const score_t* gradients, const score_t* hessians, ColSampler* col_sampler) {
  auto tree = std::make_unique<Tree>(config_->num_leaves, false, false);

  const data_size_t n_used = has_bag_ ? bag_num_data_ : num_data_;
  if (n_used <= 0) {
    tree->SetLeafOutput(0, 0.0);
    last_num_leaves_ = 1;
    h_last_leaf_starts_.assign(1, 0);
    h_last_leaf_counts_.assign(1, 0);
    return tree.release();
  }

  EnsureShared(state_->dev, state_->buf_gh, static_cast<size_t>(num_data_) * 2ULL * sizeof(int32_t));
  EnsureShared(state_->dev, state_->buf_data_indices, static_cast<size_t>(n_used) * sizeof(int32_t));
  EnsureShared(state_->dev, state_->buf_tmp_indices, static_cast<size_t>(n_used) * sizeof(int32_t));
  int32_t* idx_ptr = reinterpret_cast<int32_t*>(state_->buf_data_indices.contents);
  int32_t* tmp_ptr = reinterpret_cast<int32_t*>(state_->buf_tmp_indices.contents);

  if (has_bag_) {
    std::memcpy(idx_ptr, bag_indices_ptr_, static_cast<size_t>(n_used) * sizeof(data_size_t));
  } else {
    std::iota(idx_ptr, idx_ptr + n_used, 0);
  }

  // Derive scale and root sums strictly from in-bag rows, clamping non-finite values to 0.
  double root_g = 0.0, root_h = 0.0;
  double max_abs_g = 0.0, max_abs_h = 0.0;
  double const_h_val = 1.0;
  if (is_constant_hessian_) {
    const double h0 = static_cast<double>(hessians[idx_ptr[0]]);
    const_h_val = std::isfinite(h0) ? h0 : 0.0;
  }
  for (data_size_t i = 0; i < n_used; ++i) {
    const data_size_t r = idx_ptr[i];
    const double g0 = static_cast<double>(gradients[r]);
    const double gv = std::isfinite(g0) ? g0 : 0.0;
    const double h0 = is_constant_hessian_ ? const_h_val : static_cast<double>(hessians[r]);
    const double hv = std::isfinite(h0) ? h0 : 0.0;
    root_g += gv;
    root_h += hv;
    const double ag = std::fabs(gv);
    if (ag > max_abs_g) max_abs_g = ag;
    if (!is_constant_hessian_) {
      const double ah = std::fabs(hv);
      if (ah > max_abs_h) max_abs_h = ah;
    }
  }

  const bool use_i64 = (n_used > kWideI32MaxRows);
  const int target_bits = use_i64 ? 48 : 29;
  const double scale_g = ComputeWideFixedScale(max_abs_g, n_used, target_bits);
  const double inv_scale_g_d = 1.0 / scale_g;
  const double scale_h = is_constant_hessian_ ? 1.0 : ComputeWideFixedScale(max_abs_h, n_used, target_bits);
  const double inv_scale_h_d = is_constant_hessian_ ? const_h_val : (1.0 / scale_h);
  const WideMetalFloat2 inv_g_dd = WideDoubleToDD(inv_scale_g_d);
  const WideMetalFloat2 inv_h_dd = WideDoubleToDD(inv_scale_h_d);

  if (use_i64) {
    float* fgh_dst = reinterpret_cast<float*>(state_->buf_gh.contents);
    for (data_size_t i = 0; i < n_used; ++i) {
      const data_size_t r = idx_ptr[i];
      const double g0 = static_cast<double>(gradients[r]);
      const double h0 = static_cast<double>(hessians[r]);
      fgh_dst[2 * r] = std::isfinite(g0) ? static_cast<float>(g0) : 0.0f;
      fgh_dst[2 * r + 1] = std::isfinite(h0) ? static_cast<float>(h0) : 0.0f;
    }
  } else {
    int32_t* qgh_dst = reinterpret_cast<int32_t*>(state_->buf_gh.contents);
    for (data_size_t i = 0; i < n_used; ++i) {
      const data_size_t r = idx_ptr[i];
      const double g0 = static_cast<double>(gradients[r]);
      const double gv = std::isfinite(g0) ? g0 : 0.0;
      const double sg = std::max(-1e9, std::min(1e9, gv * scale_g));
      qgh_dst[2 * r] = static_cast<int32_t>(std::llrint(sg));
      if (is_constant_hessian_) {
        qgh_dst[2 * r + 1] = 1;
      } else {
        const double h0 = static_cast<double>(hessians[r]);
        const double hv = std::isfinite(h0) ? h0 : 0.0;
        const double sh = std::max(-1e9, std::min(1e9, hv * scale_h));
        qgh_dst[2 * r + 1] = static_cast<int32_t>(std::llrint(sh));
      }
    }
  }

  auto calc_leaf_out = [&](double sg, double sh, int32_t cnt, double smooth_anchor, bool apply_smooth) -> double {
    const double denom = sh + config_->lambda_l2;
    if (!(denom > 1e-12)) return 0.0;
    double g = sg;
    if (config_->lambda_l1 > 0.0) {
      if (g > config_->lambda_l1) g -= config_->lambda_l1;
      else if (g < -config_->lambda_l1) g += config_->lambda_l1;
      else g = 0.0;
    }
    double out = -g / denom;
    if (config_->max_delta_step > 0.0) {
      out = std::max(-config_->max_delta_step, std::min(config_->max_delta_step, out));
    }
    if (apply_smooth && config_->path_smooth > 1e-12 && cnt > 0) {
      out = (out * static_cast<double>(cnt) + smooth_anchor * config_->path_smooth) /
            (static_cast<double>(cnt) + config_->path_smooth);
    }
    return out;
  };

  // Build always-split inner-feature lookup so per-tree feature_fraction filtering keeps always-split features.
  std::vector<uint8_t> is_always_inner(static_cast<size_t>(num_features_), 0u);
  for (int raw_f : config_->always_split_variables) {
    if (raw_f >= 0 && raw_f < train_data_->num_total_features()) {
      const int inf = train_data_->InnerFeatureIndex(raw_f);
      if (inf >= 0 && inf < num_features_) {
        is_always_inner[static_cast<size_t>(inf)] = 1u;
      }
    }
  }
  const auto& bytree_used = col_sampler->is_feature_used_bytree();
  const bool filter_bytree = (bytree_used.size() == static_cast<size_t>(num_features_)) &&
                             (config_->feature_fraction < 1.0 - 1e-9);

  const int max_leaves = config_->num_leaves;
  std::vector<data_size_t> leaf_starts(static_cast<size_t>(max_leaves), 0);
  std::vector<data_size_t> leaf_counts(static_cast<size_t>(max_leaves), 0);
  std::vector<double> leaf_sum_g(static_cast<size_t>(max_leaves), 0.0);
  std::vector<double> leaf_sum_h(static_cast<size_t>(max_leaves), 0.0);
  std::vector<double> leaf_parent_out(static_cast<size_t>(max_leaves), 0.0);
  std::vector<double> leaf_cur_out(static_cast<size_t>(max_leaves), 0.0);
  std::vector<int32_t> leaf_is_root(static_cast<size_t>(max_leaves), 0);
  std::vector<WideMetalSplitCand> leaf_best(static_cast<size_t>(max_leaves));
  for (auto& b : leaf_best) {
    b.gain_hi = -1e30f;
    b.gain_lo = 0.0f;
    b.valid = 0u;
  }

  leaf_starts[0] = 0;
  leaf_counts[0] = n_used;
  leaf_sum_g[0] = root_g;
  leaf_sum_h[0] = root_h;
  const double root_out = calc_leaf_out(root_g, root_h, static_cast<int32_t>(n_used), 0.0, false);
  leaf_cur_out[0] = root_out;
  leaf_is_root[0] = 1;
  tree->AsConstantTree(root_out, n_used);

  std::vector<int32_t> pending_leaves = {0};
  std::vector<int> feat_list_scratch;
  std::vector<int32_t> h_pair_leaf_slot;
  std::vector<int32_t> h_pair_feat;
  std::vector<int32_t> h_leaf_pair_offsets;
  std::vector<uint64_t> h_pair_offsets;
  std::vector<uint8_t> sparse_part_buf;

  const uint32_t tree_et_seed =
      static_cast<uint32_t>(config_->extra_seed) ^ (++extra_trees_seed_counter_ * 0x9E3779B9u);

  @autoreleasepool {
    for (int split_idx = 0; split_idx < max_leaves - 1; ++split_idx) {
      if (!pending_leaves.empty()) {
        std::vector<int32_t> eval_leaves;
        for (int32_t lid : pending_leaves) {
          if (config_->max_depth > 0 && tree->leaf_depth(lid) >= config_->max_depth) continue;
          if (leaf_counts[static_cast<size_t>(lid)] < 2 * config_->min_data_in_leaf) continue;
          eval_leaves.push_back(lid);
        }
        pending_leaves.clear();

        if (!eval_leaves.empty()) {
          const int32_t n_act = static_cast<int32_t>(eval_leaves.size());
          h_pair_leaf_slot.clear();
          h_pair_feat.clear();
          h_leaf_pair_offsets.assign(static_cast<size_t>(n_act) + 1, 0);

          EnsureShared(state_->dev, state_->buf_act_starts, static_cast<size_t>(n_act) * sizeof(int32_t));
          EnsureShared(state_->dev, state_->buf_act_counts, static_cast<size_t>(n_act) * sizeof(int32_t));
          EnsureShared(state_->dev, state_->buf_act_sum_g, static_cast<size_t>(n_act) * sizeof(WideMetalFloat2));
          EnsureShared(state_->dev, state_->buf_act_sum_h, static_cast<size_t>(n_act) * sizeof(WideMetalFloat2));
          EnsureShared(state_->dev, state_->buf_act_pout, static_cast<size_t>(n_act) * sizeof(WideMetalFloat2));
          EnsureShared(state_->dev, state_->buf_act_cout, static_cast<size_t>(n_act) * sizeof(WideMetalFloat2));
          EnsureShared(state_->dev, state_->buf_act_is_root, static_cast<size_t>(n_act) * sizeof(int32_t));

          int32_t* act_st = reinterpret_cast<int32_t*>(state_->buf_act_starts.contents);
          int32_t* act_cnt = reinterpret_cast<int32_t*>(state_->buf_act_counts.contents);
          WideMetalFloat2* act_g = reinterpret_cast<WideMetalFloat2*>(state_->buf_act_sum_g.contents);
          WideMetalFloat2* act_h = reinterpret_cast<WideMetalFloat2*>(state_->buf_act_sum_h.contents);
          WideMetalFloat2* act_p = reinterpret_cast<WideMetalFloat2*>(state_->buf_act_pout.contents);
          WideMetalFloat2* act_c = reinterpret_cast<WideMetalFloat2*>(state_->buf_act_cout.contents);
          int32_t* act_r = reinterpret_cast<int32_t*>(state_->buf_act_is_root.contents);

          int32_t max_leaf_rows = 0;
          for (int32_t s = 0; s < n_act; ++s) {
            const int32_t lid = eval_leaves[static_cast<size_t>(s)];
            act_st[s] = leaf_starts[static_cast<size_t>(lid)];
            act_cnt[s] = leaf_counts[static_cast<size_t>(lid)];
            if (act_cnt[s] > max_leaf_rows) max_leaf_rows = act_cnt[s];
            act_g[s] = WideDoubleToDD(leaf_sum_g[static_cast<size_t>(lid)]);
            act_h[s] = WideDoubleToDD(leaf_sum_h[static_cast<size_t>(lid)]);
            act_p[s] = WideDoubleToDD(leaf_parent_out[static_cast<size_t>(lid)]);
            act_c[s] = WideDoubleToDD(leaf_cur_out[static_cast<size_t>(lid)]);
            act_r[s] = leaf_is_root[static_cast<size_t>(lid)];
            col_sampler->GetByNodeFeatureList(tree.get(), lid, &feat_list_scratch, nullptr);
            for (int f : feat_list_scratch) {
              if (filter_bytree && bytree_used[static_cast<size_t>(f)] == 0 &&
                  is_always_inner[static_cast<size_t>(f)] == 0u) {
                continue;
              }
              h_pair_leaf_slot.push_back(s);
              h_pair_feat.push_back(static_cast<int32_t>(f));
            }
            h_leaf_pair_offsets[static_cast<size_t>(s + 1)] = static_cast<int32_t>(h_pair_feat.size());
          }

          const int32_t total_pairs = static_cast<int32_t>(h_pair_feat.size());
          if (total_pairs > 0) {
            EnsureShared(state_->dev, state_->buf_pair_leaf_slot, static_cast<size_t>(total_pairs) * sizeof(int32_t));
            EnsureShared(state_->dev, state_->buf_pair_feat, static_cast<size_t>(total_pairs) * sizeof(int32_t));
            EnsureShared(state_->dev, state_->buf_leaf_pair_offsets, static_cast<size_t>(n_act + 1) * sizeof(int32_t));
            EnsureShared(state_->dev, state_->buf_cands, static_cast<size_t>(total_pairs) * sizeof(WideMetalSplitCand));
            EnsureShared(state_->dev, state_->buf_best, static_cast<size_t>(n_act) * sizeof(WideMetalSplitCand));

            std::memcpy(state_->buf_pair_leaf_slot.contents, h_pair_leaf_slot.data(),
                        static_cast<size_t>(total_pairs) * sizeof(int32_t));
            std::memcpy(state_->buf_pair_feat.contents, h_pair_feat.data(),
                        static_cast<size_t>(total_pairs) * sizeof(int32_t));
            std::memcpy(state_->buf_leaf_pair_offsets.contents, h_leaf_pair_offsets.data(),
                        static_cast<size_t>(n_act + 1) * sizeof(int32_t));

            const int32_t work_pair_cap = std::max<int32_t>(
                1, static_cast<int32_t>(std::min<int64_t>(
                       total_pairs, 32000000LL / std::max<int64_t>(1, max_leaf_rows))));
            id<MTLComputePipelineState> hist_pso = use_i64 ? state_->pso_hist_i64 : state_->pso_hist_i32;

            int32_t p0 = 0;
            while (p0 < total_pairs) {
              int32_t p1 = std::min<int32_t>(total_pairs, p0 + work_pair_cap);
              if (streaming_mode_) {
                // Bound staged unique-column bytes strictly within max_stage_bytes_.
                std::unordered_map<int32_t, uint8_t> seen;
                size_t staged_bytes = 0;
                int32_t lim = p0;
                while (lim < p1) {
                  const int32_t f = h_pair_feat[static_cast<size_t>(lim)];
                  if (seen.find(f) == seen.end()) {
                    const size_t aligned = (h_col_bytes_[static_cast<size_t>(f)] + 15u) & ~size_t{15};
                    if (lim > p0 && staged_bytes + aligned > max_stage_bytes_) {
                      break;
                    }
                    seen[f] = 1u;
                    staged_bytes += aligned;
                  }
                  ++lim;
                }
                p1 = lim;
                StageColumnRange(h_pair_feat, p0, p1, &h_pair_offsets);
              }
              const int32_t pc = p1 - p0;
              const bool is_last = (p1 >= total_pairs);
              id<MTLBuffer> slab_buf = streaming_mode_ ? state_->buf_staged_cols : state_->buf_resident_cols;

              WideHistDispatchParams hp{
                  pc, p0, streaming_mode_ ? 1 : 0, config_->min_data_in_leaf,
                  static_cast<float>(config_->min_sum_hessian_in_leaf),
                  static_cast<float>(config_->min_gain_to_split),
                  static_cast<float>(config_->lambda_l1),
                  static_cast<float>(config_->lambda_l2),
                  static_cast<float>(config_->max_delta_step),
                  static_cast<float>(config_->path_smooth),
                  config_->extra_trees ? 1 : 0,
                  tree_et_seed ^ static_cast<uint32_t>(split_idx),
                  is_constant_hessian_ ? 1 : 0,
                  use_i64 ? 1 : 0,
                  static_cast<float>(scale_g),
                  static_cast<float>(scale_h),
                  inv_g_dd.x, inv_g_dd.y, inv_h_dd.x, inv_h_dd.y};
              WideReduceDispatchParams rp{n_act, 0};

              @autoreleasepool {
                id<MTLCommandBuffer> cb = [state_->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:hist_pso];
                [enc setBuffer:slab_buf offset:0 atIndex:0];
                [enc setBuffer:state_->buf_pair_offsets offset:0 atIndex:1];
                [enc setBuffer:state_->buf_feat_meta offset:0 atIndex:2];
                [enc setBuffer:state_->buf_gh offset:0 atIndex:3];
                [enc setBuffer:state_->buf_data_indices offset:0 atIndex:4];
                [enc setBuffer:state_->buf_pair_leaf_slot offset:0 atIndex:5];
                [enc setBuffer:state_->buf_pair_feat offset:0 atIndex:6];
                [enc setBuffer:state_->buf_act_starts offset:0 atIndex:7];
                [enc setBuffer:state_->buf_act_counts offset:0 atIndex:8];
                [enc setBuffer:state_->buf_act_sum_g offset:0 atIndex:9];
                [enc setBuffer:state_->buf_act_sum_h offset:0 atIndex:10];
                [enc setBuffer:state_->buf_act_pout offset:0 atIndex:11];
                [enc setBuffer:state_->buf_act_cout offset:0 atIndex:12];
                [enc setBuffer:state_->buf_act_is_root offset:0 atIndex:13];
                [enc setBuffer:state_->buf_cands offset:0 atIndex:14];
                [enc setBytes:&hp length:sizeof(hp) atIndex:15];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(pc), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (is_last) {
                  [enc setComputePipelineState:state_->pso_reduce];
                  [enc setBuffer:state_->buf_cands offset:0 atIndex:0];
                  [enc setBuffer:state_->buf_leaf_pair_offsets offset:0 atIndex:1];
                  [enc setBuffer:state_->buf_best offset:0 atIndex:2];
                  [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                  [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((n_act + 63) / 64), 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                [enc endEncoding];
                CommitAndWait(cb, "wide_hist_and_split");
              }
              p0 = p1;
            }

            const WideMetalSplitCand* h_best =
                reinterpret_cast<const WideMetalSplitCand*>(state_->buf_best.contents);
            for (int32_t s = 0; s < n_act; ++s) {
              leaf_best[static_cast<size_t>(eval_leaves[static_cast<size_t>(s)])] = h_best[s];
            }
          }
        }
      }

      int best_leaf = -1;
      double best_gain = -1e300;
      const int cur_num_leaves = tree->num_leaves();
      for (int l = 0; l < cur_num_leaves; ++l) {
        const auto& cand = leaf_best[static_cast<size_t>(l)];
        const double gval = WideDDToDouble(cand.gain_hi, cand.gain_lo);
        if (cand.valid != 0u && gval > best_gain) {
          best_gain = gval;
          best_leaf = l;
        }
      }
      if (best_leaf < 0) break;

      const WideMetalSplitCand sp = leaf_best[static_cast<size_t>(best_leaf)];
      const int inner_f = sp.inner_feat;
      const int raw_f = train_data_->RealFeatureIndex(inner_f);
      const double real_thresh = train_data_->RealThreshold(inner_f, sp.threshold);
      const double parent_val = tree->LeafOutput(best_leaf);
      const double lg = WideDDToDouble(sp.left_g_hi, sp.left_g_lo);
      const double lh = WideDDToDouble(sp.left_h_hi, sp.left_h_lo);
      const double rg = WideDDToDouble(sp.right_g_hi, sp.right_g_lo);
      const double rh = WideDDToDouble(sp.right_h_hi, sp.right_h_lo);
      const double sp_gain = WideDDToDouble(sp.gain_hi, sp.gain_lo);
      const double left_out = calc_leaf_out(lg, lh, sp.left_cnt, parent_val, true);
      const double right_out = calc_leaf_out(rg, rh, sp.right_cnt, parent_val, true);

      const int right_leaf = tree->Split(
          best_leaf, inner_f, raw_f, sp.threshold, real_thresh,
          left_out, right_out,
          static_cast<data_size_t>(sp.left_cnt), static_cast<data_size_t>(sp.right_cnt),
          lh, rh, static_cast<float>(sp_gain),
          train_data_->FeatureBinMapper(inner_f)->missing_type(),
          sp.default_left != 0u);
      col_sampler->SplitNode(best_leaf, right_leaf);

      const WideMetalFeatureMeta& fmeta = h_feat_meta_[static_cast<size_t>(inner_f)];
      const data_size_t old_start = leaf_starts[static_cast<size_t>(best_leaf)];
      const data_size_t old_count = leaf_counts[static_cast<size_t>(best_leaf)];
      const uint8_t* col_ptr = h_col_ptrs_[static_cast<size_t>(inner_f)];
      if (col_ptr == nullptr && h_col_is_sparse_[static_cast<size_t>(inner_f)] != 0u) {
        sparse_part_buf.resize(static_cast<size_t>(num_data_));
        DecodeSparseColToU8(train_data_, inner_f, num_data_, sparse_part_buf.data());
        col_ptr = sparse_part_buf.data();
      }
      const uint32_t na_bin = fmeta.num_bin - 1u;
      const bool has_na = (fmeta.missing_type == 2u);
      const bool has_zero = (fmeta.missing_type == 1u);
      const uint32_t def_bin = fmeta.default_bin;
      const bool def_l = (sp.default_left != 0u);
      int32_t* slice = idx_ptr + old_start;
      int32_t* scratch = tmp_ptr + old_start;
      int32_t actual_left_cnt = 0;

      auto go_left = [&](int32_t r) -> bool {
        const uint32_t b = HostDecodeWideBin(col_ptr, fmeta, r);
        if (has_na && b == na_bin) return def_l;
        if (has_zero && b == def_bin) return def_l;
        return b <= sp.threshold;
      };

      const int nthreads = std::max(1, OMP_NUM_THREADS());
      if (nthreads <= 1 || old_count < 16384) {
        int32_t l_pos = 0;
        int32_t r_pos = old_count;
        for (int32_t i = 0; i < old_count; ++i) {
          const int32_t r = slice[i];
          if (go_left(r)) scratch[l_pos++] = r;
          else scratch[--r_pos] = r;
        }
        std::reverse(scratch + l_pos, scratch + old_count);
        std::memcpy(slice, scratch, static_cast<size_t>(old_count) * sizeof(int32_t));
        actual_left_cnt = l_pos;
      } else {
        std::vector<int32_t> t_cnt(static_cast<size_t>(nthreads), 0);
        std::vector<int32_t> t_off(static_cast<size_t>(nthreads) + 1, 0);
        #pragma omp parallel num_threads(nthreads)
        {
          const int tid = omp_get_thread_num();
          const int nt = omp_get_num_threads();
          const int32_t s = static_cast<int32_t>((static_cast<int64_t>(tid) * old_count) / nt);
          const int32_t e = static_cast<int32_t>((static_cast<int64_t>(tid + 1) * old_count) / nt);
          int32_t lc = 0;
          for (int32_t i = s; i < e; ++i) {
            lc += go_left(slice[i]) ? 1 : 0;
          }
          t_cnt[static_cast<size_t>(tid)] = lc;
          #pragma omp barrier
          #pragma omp single
          {
            for (int t = 0; t < nt; ++t) {
              t_off[static_cast<size_t>(t + 1)] = t_off[static_cast<size_t>(t)] + t_cnt[static_cast<size_t>(t)];
            }
            actual_left_cnt = t_off[static_cast<size_t>(nt)];
          }
          int32_t lp = t_off[static_cast<size_t>(tid)];
          int32_t rp = actual_left_cnt + (s - t_off[static_cast<size_t>(tid)]);
          for (int32_t i = s; i < e; ++i) {
            const int32_t r = slice[i];
            if (go_left(r)) scratch[lp++] = r;
            else scratch[rp++] = r;
          }
        }
        std::memcpy(slice, scratch, static_cast<size_t>(old_count) * sizeof(int32_t));
      }

      leaf_starts[static_cast<size_t>(best_leaf)] = old_start;
      leaf_counts[static_cast<size_t>(best_leaf)] = actual_left_cnt;
      leaf_sum_g[static_cast<size_t>(best_leaf)] = lg;
      leaf_sum_h[static_cast<size_t>(best_leaf)] = lh;
      leaf_parent_out[static_cast<size_t>(best_leaf)] = parent_val;
      leaf_cur_out[static_cast<size_t>(best_leaf)] = left_out;
      leaf_is_root[static_cast<size_t>(best_leaf)] = 0;
      leaf_best[static_cast<size_t>(best_leaf)].valid = 0u;
      leaf_best[static_cast<size_t>(best_leaf)].gain_hi = -1e30f;
      leaf_best[static_cast<size_t>(best_leaf)].gain_lo = 0.0f;

      leaf_starts[static_cast<size_t>(right_leaf)] = old_start + actual_left_cnt;
      leaf_counts[static_cast<size_t>(right_leaf)] = old_count - actual_left_cnt;
      leaf_sum_g[static_cast<size_t>(right_leaf)] = rg;
      leaf_sum_h[static_cast<size_t>(right_leaf)] = rh;
      leaf_parent_out[static_cast<size_t>(right_leaf)] = parent_val;
      leaf_cur_out[static_cast<size_t>(right_leaf)] = right_out;
      leaf_is_root[static_cast<size_t>(right_leaf)] = 0;
      leaf_best[static_cast<size_t>(right_leaf)].valid = 0u;
      leaf_best[static_cast<size_t>(right_leaf)].gain_hi = -1e30f;
      leaf_best[static_cast<size_t>(right_leaf)].gain_lo = 0.0f;

      pending_leaves.push_back(best_leaf);
      pending_leaves.push_back(right_leaf);
    }
  }

  last_num_leaves_ = tree->num_leaves();
  h_last_leaf_starts_.assign(leaf_starts.begin(), leaf_starts.begin() + last_num_leaves_);
  h_last_leaf_counts_.assign(leaf_counts.begin(), leaf_counts.begin() + last_num_leaves_);
  return tree.release();
}

void MetalWideTreeLearner::AddPredictionToScore(const Tree* tree, double* out_score) const {
  if (state_ == nullptr || state_->buf_data_indices == nil) return;
  const int32_t* idx_ptr = reinterpret_cast<const int32_t*>(state_->buf_data_indices.contents);
  const int n_leaves = tree->num_leaves();
  for (int l = 0; l < n_leaves && l < last_num_leaves_; ++l) {
    const double v = static_cast<double>(tree->LeafOutput(l));
    const int32_t st = h_last_leaf_starts_[static_cast<size_t>(l)];
    const int32_t cnt = h_last_leaf_counts_[static_cast<size_t>(l)];
    for (int32_t i = 0; i < cnt; ++i) {
      out_score[idx_ptr[st + i]] += v;
    }
  }
}

void MetalWideTreeLearner::RenewTreeOutputBreimanBinary(Tree* tree,
                                                        const label_t* labels,
                                                        const label_t* weights,
                                                        const uint8_t* row_mult,
                                                        const double prior,
                                                        const double alpha,
                                                        const double sigmoid,
                                                        const double label_w_neg,
                                                        const double label_w_pos,
                                                        const data_size_t total_num_data,
                                                        const data_size_t* bag_indices,
                                                        const data_size_t bag_cnt,
                                                        metal::MetalLeafOps* leaf_ops) const {
  if (tree == nullptr || labels == nullptr || tree->num_leaves() <= 0) {
    return;
  }
  const int n_leaves = tree->num_leaves();
  CHECK_LE(n_leaves, last_num_leaves_);
  const data_size_t* bag_mapper = nullptr;
  if (total_num_data != num_data_ && bag_indices != nullptr) {
    CHECK_EQ(bag_cnt, num_data_);
    bag_mapper = bag_indices;
  }
  const double safe_prior = std::min(1.0 - 1e-6, std::max(1e-6, prior));
  const double safe_alpha = std::max(0.0, alpha);
  const double inv_sig = (std::fabs(sigmoid) > kEpsilon) ? (1.0 / sigmoid) : 1.0;

  const data_size_t* idx_ptr =
      (state_ != nullptr && state_->buf_data_indices != nil)
          ? reinterpret_cast<const data_size_t*>(state_->buf_data_indices.contents)
          : nullptr;
  std::vector<double> sum_wy(static_cast<size_t>(n_leaves), 0.0);
  std::vector<double> sum_w(static_cast<size_t>(n_leaves), 0.0);
  data_size_t total_rows = 0;
  for (int l = 0; l < n_leaves; ++l) {
    total_rows = std::max(total_rows,
                          static_cast<data_size_t>(h_last_leaf_starts_[static_cast<size_t>(l)] +
                                                   h_last_leaf_counts_[static_cast<size_t>(l)]));
  }
  const bool gpu_breiman_ok =
      (leaf_ops != nullptr && idx_ptr != nullptr) &&
      leaf_ops->RenewBreimanBinary(
          idx_ptr, h_last_leaf_starts_, h_last_leaf_counts_, n_leaves, total_rows,
          labels, weights, row_mult, bag_mapper, total_num_data,
          label_w_neg, label_w_pos, &sum_wy, &sum_w);
  if (!gpu_breiman_ok) {
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int l = 0; l < n_leaves; ++l) {
      const int32_t st = h_last_leaf_starts_[static_cast<size_t>(l)];
      const int32_t cnt = h_last_leaf_counts_[static_cast<size_t>(l)];
      double l_wy = 0.0;
      double l_w = 0.0;
      if (idx_ptr != nullptr) {
        for (int32_t j = 0; j < cnt; ++j) {
          const data_size_t raw_idx = idx_ptr[st + j];
          const data_size_t r = (bag_mapper != nullptr) ? bag_mapper[raw_idx] : raw_idx;
          const uint8_t rm = (row_mult != nullptr) ? row_mult[r] : 1u;
          if (rm == 0u) {
            continue;
          }
          const bool is_pos = (labels[r] > 0);
          double w = (weights != nullptr) ? static_cast<double>(weights[r]) : 1.0;
          if (rm > 1u) {
            w *= static_cast<double>(rm);
          }
          w *= is_pos ? label_w_pos : label_w_neg;
          if (w <= 0.0) {
            continue;
          }
          l_w += w;
          if (is_pos) {
            l_wy += w;
          }
        }
      }
      sum_wy[static_cast<size_t>(l)] = l_wy;
      sum_w[static_cast<size_t>(l)] = l_w;
    }
  }
  for (int l = 0; l < n_leaves; ++l) {
    const double denom = sum_w[static_cast<size_t>(l)] + safe_alpha;
    const double p_hat =
        (denom > 0.0) ? ((sum_wy[static_cast<size_t>(l)] + safe_alpha * safe_prior) / denom) : safe_prior;
    const double p_clamped = std::min(1.0 - 1e-6, std::max(1e-6, p_hat));
    tree->SetLeafOutput(l, std::log(p_clamped / (1.0 - p_clamped)) * inv_sig);
  }
}

}  // namespace Falcata

#endif  // USE_METAL
