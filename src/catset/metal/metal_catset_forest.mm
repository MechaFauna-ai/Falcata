/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/catset_forest.h>

#ifdef USE_METAL

#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <mach/vm_page_size.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../metal/metal_context.hpp"
#include "../catset_internal.hpp"

namespace Falcata {

using namespace CatSetInternal;  // NOLINT

namespace {

struct alignas(16) MetalCSNumHistParams {
  uint32_t nrow;
  uint32_t beg;
  uint32_t count;
  uint32_t num_active_num;
  uint32_t num_tiles;
  uint32_t out_feat_offset;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(MetalCSNumHistParams) == 32, "MetalCSNumHistParams must be 32 bytes");

struct alignas(16) MetalCSSetMeta {
  int32_t sf;
  uint32_t vocab_size;
  uint64_t tok_base;
  uint32_t hist_offset;
  uint32_t rank_offset;
  uint32_t K;
  uint32_t pad0;
};
static_assert(sizeof(MetalCSSetMeta) == 32, "MetalCSSetMeta must be 32 bytes");

struct alignas(16) MetalCSSetHistParams {
  uint32_t nrow;
  uint32_t beg;
  uint32_t count;
  uint32_t num_active_set;
  uint32_t num_tiles;
  uint32_t meta_offset;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(MetalCSSetHistParams) == 32, "MetalCSSetHistParams must be 32 bytes");

struct alignas(16) MetalCSPredNode {
  int32_t left_child;
  int32_t right_child;
  int32_t feature_idx;
  int32_t mask_word_offset;
  int32_t mask_word_count;
  uint32_t split_type;
  uint32_t default_left;
  float threshold;
  float val_hi;
  float val_lo;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(MetalCSPredNode) == 48, "MetalCSPredNode must be 48 bytes");

struct alignas(16) MetalCSTreeMeta {
  uint32_t node_offset;
  uint32_t mask_offset;
  uint32_t class_idx;
  uint32_t pad0;
};
static_assert(sizeof(MetalCSTreeMeta) == 16, "MetalCSTreeMeta must be 16 bytes");

struct alignas(16) MetalCSPredParams {
  uint32_t nrow;
  uint32_t num_num;
  uint32_t num_set;
  uint32_t num_trees;
  uint32_t n_out;
  uint32_t row_offset;
  uint32_t total_nrow;
  uint32_t pad2;
};
static_assert(sizeof(MetalCSPredParams) == 32, "MetalCSPredParams must be 32 bytes");

static const char* const kCatSetMetalShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct MetalCSNumHistParams {
  uint nrow;
  uint beg;
  uint count;
  uint num_active_num;
  uint num_tiles;
  uint out_feat_offset;
  uint pad1;
  uint pad2;
};

struct MetalCSSetMeta {
  int sf;
  uint vocab_size;
  ulong tok_base;
  uint hist_offset;
  uint rank_offset;
  uint K;
  uint pad0;
};

struct MetalCSSetHistParams {
  uint nrow;
  uint beg;
  uint count;
  uint num_active_set;
  uint num_tiles;
  uint meta_offset;
  uint pad1;
  uint pad2;
};

struct MetalCSPredNode {
  int left_child;
  int right_child;
  int feature_idx;
  int mask_word_offset;
  int mask_word_count;
  uint split_type;
  uint default_left;
  float threshold;
  float val_hi;
  float val_lo;
  uint pad0;
  uint pad1;
};

struct MetalCSTreeMeta {
  uint node_offset;
  uint mask_offset;
  uint class_idx;
  uint pad0;
};

struct MetalCSPredParams {
  uint nrow;
  uint num_num;
  uint num_set;
  uint num_trees;
  uint n_out;
  uint row_offset;
  uint total_nrow;
  uint pad2;
};

// Exact carry-propagating 64-bit integer atomic add using two 32-bit atomic_uints.
// Produces bit-exact two's-complement int64 sums identical to CPU.
inline void atomic_add_i64(device atomic_uint* dst_lo_hi, long val) {
  ulong u = as_type<ulong>(val);
  uint lo = uint(u & 0xFFFFFFFFUL);
  uint hi = uint(u >> 32);
  uint old_lo = atomic_fetch_add_explicit(&dst_lo_hi[0], lo, memory_order_relaxed);
  uint carry = (old_lo + lo < old_lo) ? 1u : 0u;
  uint hi_add = hi + carry;
  if (hi_add != 0u) {
    atomic_fetch_add_explicit(&dst_lo_hi[1], hi_add, memory_order_relaxed);
  }
}

inline void tg_atomic_add_i64(threadgroup atomic_uint* dst_lo_hi, long val) {
  ulong u = as_type<ulong>(val);
  uint lo = uint(u & 0xFFFFFFFFUL);
  uint hi = uint(u >> 32);
  uint old_lo = atomic_fetch_add_explicit(&dst_lo_hi[0], lo, memory_order_relaxed);
  uint carry = (old_lo + lo < old_lo) ? 1u : 0u;
  uint hi_add = hi + carry;
  if (hi_add != 0u) {
    atomic_fetch_add_explicit(&dst_lo_hi[1], hi_add, memory_order_relaxed);
  }
}

// 1. Numerical feature histogram kernel (bit-exact int64 qg, qh, cnt per bin [0..256]).
// Layout: out_hist[(out_feat_offset + active_idx) * 257 * 6] as (qg_lo, qg_hi, qh_lo, qh_hi, cnt_lo, cnt_hi).
kernel void catset_num_hist_metal(
    device const uchar* num_binned [[buffer(0)]],
    device const int* row_indices [[buffer(1)]],
    device const long* qg [[buffer(2)]],
    device const long* qh [[buffer(3)]],
    device const int* row_mult [[buffer(4)]],
    device const int* active_num [[buffer(5)]],
    device atomic_uint* out_hist [[buffer(6)]],
    constant MetalCSNumHistParams& p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]) {
  const uint tid = tid2.x;
  const uint tg_size = tg_size2.x;
  uint tile = tg_id.x;
  uint fi = tg_id.y;
  if (fi >= p.num_active_num) return;

  threadgroup atomic_uint tg_h[257 * 6];
  for (uint i = tid; i < 257u * 6u; i += tg_size) {
    atomic_store_explicit(&tg_h[i], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  int f = active_num[fi];
  device const uchar* col = num_binned + ulong(f) * ulong(p.nrow);
  uint tile_rows = (p.count + p.num_tiles - 1u) / p.num_tiles;
  uint start = tile * tile_rows;
  uint end = min(p.count, start + tile_rows);

  for (uint idx = start + tid; idx < end; idx += tg_size) {
    int r = row_indices[p.beg + idx];
    uint b = uint(col[r]);
    uint base = b * 6u;
    tg_atomic_add_i64(&tg_h[base + 0u], qg[r]);
    tg_atomic_add_i64(&tg_h[base + 2u], qh[r]);
    tg_atomic_add_i64(&tg_h[base + 4u], long(row_mult[r]));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong g_base = ulong(p.out_feat_offset + fi) * 257ul * 6ul;
  if (p.num_tiles == 1u) {
    for (uint i = tid; i < 257u * 6u; i += tg_size) {
      uint v = atomic_load_explicit(&tg_h[i], memory_order_relaxed);
      if (v != 0u) {
        atomic_store_explicit(&out_hist[g_base + ulong(i)], v, memory_order_relaxed);
      }
    }
  } else {
    for (uint b = tid; b < 257u; b += tg_size) {
      uint tb = b * 6u;
      ulong cnt_u = ulong(atomic_load_explicit(&tg_h[tb + 4u], memory_order_relaxed)) |
                    (ulong(atomic_load_explicit(&tg_h[tb + 5u], memory_order_relaxed)) << 32);
      if (cnt_u != 0ul) {
        ulong g_u = ulong(atomic_load_explicit(&tg_h[tb + 0u], memory_order_relaxed)) |
                    (ulong(atomic_load_explicit(&tg_h[tb + 1u], memory_order_relaxed)) << 32);
        ulong h_u = ulong(atomic_load_explicit(&tg_h[tb + 2u], memory_order_relaxed)) |
                    (ulong(atomic_load_explicit(&tg_h[tb + 3u], memory_order_relaxed)) << 32);
        atomic_add_i64(&out_hist[g_base + ulong(tb + 0u)], as_type<long>(g_u));
        atomic_add_i64(&out_hist[g_base + ulong(tb + 2u)], as_type<long>(h_u));
        atomic_add_i64(&out_hist[g_base + ulong(tb + 4u)], as_type<long>(cnt_u));
      }
    }
  }
}

// 2. Categorical-set token histogram kernel with threadgroup privatization for V <= 256.
kernel void catset_tok_hist_metal(
    device const long* all_offsets [[buffer(0)]],
    device const int* all_tokens [[buffer(1)]],
    device const int* row_indices [[buffer(2)]],
    device const long* qg [[buffer(3)]],
    device const long* qh [[buffer(4)]],
    device const int* row_mult [[buffer(5)]],
    device const MetalCSSetMeta* set_meta [[buffer(6)]],
    device atomic_uint* out_tok_hist [[buffer(7)]],
    constant MetalCSSetHistParams& p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]) {
  const uint tid = tid2.x;
  const uint tg_size = tg_size2.x;
  uint tile = tg_id.x;
  uint si = tg_id.y;
  if (si >= p.num_active_set) return;

  MetalCSSetMeta sm = set_meta[p.meta_offset + si];
  device const long* offs = all_offsets + ulong(sm.sf) * ulong(p.nrow + 1u);
  device const int* toks = all_tokens + sm.tok_base;
  device atomic_uint* dst = out_tok_hist + ulong(sm.hist_offset) * 6ul;

  uint tile_rows = (p.count + p.num_tiles - 1u) / p.num_tiles;
  uint start = tile * tile_rows;
  uint end = min(p.count, start + tile_rows);

  threadgroup atomic_uint tg_h[256 * 6];
  if (sm.vocab_size <= 256u) {
    const uint total_u = sm.vocab_size * 6u;
    for (uint i = tid; i < total_u; i += tg_size) {
      atomic_store_explicit(&tg_h[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = start + tid; idx < end; idx += tg_size) {
      int r = row_indices[p.beg + idx];
      long g_r = qg[r];
      long h_r = qh[r];
      long c_r = long(row_mult[r]);
      long t0 = offs[r];
      long t1 = offs[r + 1];
      for (long t = t0; t < t1; ++t) {
        uint v = uint(toks[t]);
        uint base = v * 6u;
        tg_atomic_add_i64(&tg_h[base + 0u], g_r);
        tg_atomic_add_i64(&tg_h[base + 2u], h_r);
        tg_atomic_add_i64(&tg_h[base + 4u], c_r);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.num_tiles == 1u) {
      for (uint i = tid; i < total_u; i += tg_size) {
        uint val = atomic_load_explicit(&tg_h[i], memory_order_relaxed);
        if (val != 0u) {
          atomic_store_explicit(&dst[i], val, memory_order_relaxed);
        }
      }
    } else {
      for (uint v = tid; v < sm.vocab_size; v += tg_size) {
        uint tb = v * 6u;
        ulong cnt_u = ulong(atomic_load_explicit(&tg_h[tb + 4u], memory_order_relaxed)) |
                      (ulong(atomic_load_explicit(&tg_h[tb + 5u], memory_order_relaxed)) << 32);
        if (cnt_u != 0ul) {
          ulong g_u = ulong(atomic_load_explicit(&tg_h[tb + 0u], memory_order_relaxed)) |
                      (ulong(atomic_load_explicit(&tg_h[tb + 1u], memory_order_relaxed)) << 32);
          ulong h_u = ulong(atomic_load_explicit(&tg_h[tb + 2u], memory_order_relaxed)) |
                      (ulong(atomic_load_explicit(&tg_h[tb + 3u], memory_order_relaxed)) << 32);
          atomic_add_i64(&dst[ulong(tb + 0u)], as_type<long>(g_u));
          atomic_add_i64(&dst[ulong(tb + 2u)], as_type<long>(h_u));
          atomic_add_i64(&dst[ulong(tb + 4u)], as_type<long>(cnt_u));
        }
      }
    }
    return;
  }

  for (uint idx = start + tid; idx < end; idx += tg_size) {
    int r = row_indices[p.beg + idx];
    long g_r = qg[r];
    long h_r = qh[r];
    long c_r = long(row_mult[r]);
    long t0 = offs[r];
    long t1 = offs[r + 1];
    for (long t = t0; t < t1; ++t) {
      uint v = uint(toks[t]);
      ulong base = ulong(v) * 6ul;
      atomic_add_i64(&dst[base + 0ul], g_r);
      atomic_add_i64(&dst[base + 2ul], h_r);
      atomic_add_i64(&dst[base + 4ul], c_r);
    }
  }
}

// 3. Categorical-set two-way min-rank histogram kernel with TG privatization for K <= 128.
// Output layout per set feature: desc[K * 6] followed by asc[K * 6] (starting at hist_offset * 12).
kernel void catset_rank_hist_metal(
    device const long* all_offsets [[buffer(0)]],
    device const int* all_tokens [[buffer(1)]],
    device const int* row_indices [[buffer(2)]],
    device const long* qg [[buffer(3)]],
    device const long* qh [[buffer(4)]],
    device const int* row_mult [[buffer(5)]],
    device const MetalCSSetMeta* set_meta [[buffer(6)]],
    device const int* all_rank_desc [[buffer(7)]],
    device atomic_uint* out_rank_hist [[buffer(8)]],
    constant MetalCSSetHistParams& p [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]) {
  const uint tid = tid2.x;
  const uint tg_size = tg_size2.x;
  uint tile = tg_id.x;
  uint si = tg_id.y;
  if (si >= p.num_active_set) return;

  MetalCSSetMeta sm = set_meta[p.meta_offset + si];
  int K = int(sm.K);
  if (K <= 0) return;

  device const long* offs = all_offsets + ulong(sm.sf) * ulong(p.nrow + 1u);
  device const int* toks = all_tokens + sm.tok_base;
  device const int* rank_desc = all_rank_desc + sm.rank_offset;
  device atomic_uint* dst_desc = out_rank_hist + ulong(sm.hist_offset) * 12ul;
  device atomic_uint* dst_asc = dst_desc + ulong(K) * 6ul;

  uint tile_rows = (p.count + p.num_tiles - 1u) / p.num_tiles;
  uint start = tile * tile_rows;
  uint end = min(p.count, start + tile_rows);

  threadgroup atomic_uint tg_h[256 * 6];
  if (K <= 128) {
    const uint k_u = uint(K);
    const uint total_u = k_u * 12u;
    for (uint i = tid; i < total_u; i += tg_size) {
      atomic_store_explicit(&tg_h[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = start + tid; idx < end; idx += tg_size) {
      int r = row_indices[p.beg + idx];
      int r_min = K;
      int r_max = -1;
      long t0 = offs[r];
      long t1 = offs[r + 1];
      for (long t = t0; t < t1; ++t) {
        int rk = rank_desc[toks[t]];
        if (rk < K) {
          if (rk < r_min) r_min = rk;
          if (rk > r_max) r_max = rk;
        }
      }
      if (r_min < K) {
        long g_r = qg[r];
        long h_r = qh[r];
        long c_r = long(row_mult[r]);
        uint db = uint(r_min) * 6u;
        tg_atomic_add_i64(&tg_h[db + 0u], g_r);
        tg_atomic_add_i64(&tg_h[db + 2u], h_r);
        tg_atomic_add_i64(&tg_h[db + 4u], c_r);
        uint ab = (k_u + uint((K - 1) - r_max)) * 6u;
        tg_atomic_add_i64(&tg_h[ab + 0u], g_r);
        tg_atomic_add_i64(&tg_h[ab + 2u], h_r);
        tg_atomic_add_i64(&tg_h[ab + 4u], c_r);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.num_tiles == 1u) {
      for (uint i = tid; i < total_u; i += tg_size) {
        uint val = atomic_load_explicit(&tg_h[i], memory_order_relaxed);
        if (val != 0u) {
          atomic_store_explicit(&dst_desc[i], val, memory_order_relaxed);
        }
      }
    } else {
      for (uint slot = tid; slot < k_u * 2u; slot += tg_size) {
        uint tb = slot * 6u;
        ulong cnt_u = ulong(atomic_load_explicit(&tg_h[tb + 4u], memory_order_relaxed)) |
                      (ulong(atomic_load_explicit(&tg_h[tb + 5u], memory_order_relaxed)) << 32);
        if (cnt_u != 0ul) {
          ulong g_u = ulong(atomic_load_explicit(&tg_h[tb + 0u], memory_order_relaxed)) |
                      (ulong(atomic_load_explicit(&tg_h[tb + 1u], memory_order_relaxed)) << 32);
          ulong h_u = ulong(atomic_load_explicit(&tg_h[tb + 2u], memory_order_relaxed)) |
                      (ulong(atomic_load_explicit(&tg_h[tb + 3u], memory_order_relaxed)) << 32);
          atomic_add_i64(&dst_desc[ulong(tb + 0u)], as_type<long>(g_u));
          atomic_add_i64(&dst_desc[ulong(tb + 2u)], as_type<long>(h_u));
          atomic_add_i64(&dst_desc[ulong(tb + 4u)], as_type<long>(cnt_u));
        }
      }
    }
    return;
  }

  for (uint idx = start + tid; idx < end; idx += tg_size) {
    int r = row_indices[p.beg + idx];
    int r_min = K;
    int r_max = -1;
    long t0 = offs[r];
    long t1 = offs[r + 1];
    for (long t = t0; t < t1; ++t) {
      int rk = rank_desc[toks[t]];
      if (rk < K) {
        if (rk < r_min) r_min = rk;
        if (rk > r_max) r_max = rk;
      }
    }
    if (r_min < K) {
      long g_r = qg[r];
      long h_r = qh[r];
      long c_r = long(row_mult[r]);
      ulong db = ulong(r_min) * 6ul;
      atomic_add_i64(&dst_desc[db + 0ul], g_r);
      atomic_add_i64(&dst_desc[db + 2ul], h_r);
      atomic_add_i64(&dst_desc[db + 4ul], c_r);
      int r_asc = (K - 1) - r_max;
      ulong ab = ulong(r_asc) * 6ul;
      atomic_add_i64(&dst_asc[ab + 0ul], g_r);
      atomic_add_i64(&dst_asc[ab + 2ul], h_r);
      atomic_add_i64(&dst_asc[ab + 4ul], c_r);
    }
  }
}

inline float2 cs_two_sum(float a, float b) {
  float s = a + b;
  float bb = s - a;
  return float2(s, (a - (s - bb)) + (b - bb));
}

inline float2 cs_df_add(float2 a, float2 b) {
  float2 s = cs_two_sum(a.x, b.x);
  s.y += a.y + b.y;
  float hi = s.x + s.y;
  return float2(hi, s.y - (hi - s.x));
}

inline float2 cs_traverse_tree(
    device const MetalCSPredNode* nodes,
    device const ulong* masks,
    device const float* num_row,
    device const long* set_offsets,
    device const int* set_tokens,
    device const ulong* set_tok_bases,
    ulong abs_row,
    ulong total_nrow) {
  int nid = 0;
  while (true) {
    MetalCSPredNode cur = nodes[nid];
    if (cur.split_type == 0u || cur.left_child < 0) {
      return float2(cur.val_hi, cur.val_lo);
    }
    bool go_left = false;
    if (cur.split_type == 1u) {
      float x = num_row[cur.feature_idx];
      go_left = isnan(x) ? (cur.default_left != 0u) : (x <= cur.threshold);
    } else {
      uint sf = uint(cur.feature_idx);
      device const long* offs = set_offsets + ulong(sf) * (total_nrow + 1ul);
      device const int* toks = set_tokens + set_tok_bases[sf];
      device const ulong* words = masks + cur.mask_word_offset;
      int max_tok = cur.mask_word_count * 64;
      bool intersects = false;
      long t0 = offs[abs_row];
      long t1 = offs[abs_row + 1ul];
      for (long t = t0; t < t1; ++t) {
        int tok = toks[t];
        if (tok >= 0 && tok < max_tok && ((words[tok >> 6] >> (tok & 63)) & 1ul) != 0ul) {
          intersects = true;
          break;
        }
      }
      go_left = !intersects;
    }
    nid = go_left ? cur.left_child : cur.right_child;
  }
}

// 4a. Fast register-accumulated CatSetForest prediction kernel (n_out <= 32).
kernel void catset_predict_metal(
    device const float* num_data [[buffer(0)]],
    device const long* set_offsets [[buffer(1)]],
    device const int* set_tokens [[buffer(2)]],
    device const ulong* set_tok_bases [[buffer(3)]],
    device const MetalCSTreeMeta* tree_meta [[buffer(4)]],
    device const MetalCSPredNode* all_nodes [[buffer(5)]],
    device const ulong* all_masks [[buffer(6)]],
    device const float2* base_scores [[buffer(7)]],
    device float2* out_raw [[buffer(8)]],
    constant MetalCSPredParams& p [[buffer(9)]],
    uint r [[thread_position_in_grid]]) {
  if (r >= p.nrow) return;
  const ulong abs_r = ulong(p.row_offset) + ulong(r);
  device const float* num_row = (p.num_num > 0u) ? (num_data + ulong(r) * ulong(p.num_num)) : nullptr;

  float2 acc[32];
  const uint n_out = min(p.n_out, 32u);
  for (uint k = 0u; k < n_out; ++k) acc[k] = base_scores[k];

  for (uint ti = 0u; ti < p.num_trees; ++ti) {
    MetalCSTreeMeta tm = tree_meta[ti];
    float2 leaf_v = cs_traverse_tree(
        all_nodes + tm.node_offset, all_masks + tm.mask_offset,
        num_row, set_offsets, set_tokens, set_tok_bases, abs_r, ulong(p.total_nrow));
    if (tm.class_idx < n_out) {
      acc[tm.class_idx] = cs_df_add(acc[tm.class_idx], leaf_v);
    }
  }

  device float2* dst = out_raw + ulong(r) * ulong(p.n_out);
  for (uint k = 0u; k < n_out; ++k) dst[k] = acc[k];
}

// 4b. Wide multiclass CatSetForest prediction kernel (arbitrary n_out > 32, #1239).
kernel void catset_predict_metal_wide(
    device const float* num_data [[buffer(0)]],
    device const long* set_offsets [[buffer(1)]],
    device const int* set_tokens [[buffer(2)]],
    device const ulong* set_tok_bases [[buffer(3)]],
    device const MetalCSTreeMeta* tree_meta [[buffer(4)]],
    device const MetalCSPredNode* all_nodes [[buffer(5)]],
    device const ulong* all_masks [[buffer(6)]],
    device const float2* base_scores [[buffer(7)]],
    device float2* out_raw [[buffer(8)]],
    constant MetalCSPredParams& p [[buffer(9)]],
    uint r [[thread_position_in_grid]]) {
  if (r >= p.nrow) return;
  const ulong abs_r = ulong(p.row_offset) + ulong(r);
  device const float* num_row = (p.num_num > 0u) ? (num_data + ulong(r) * ulong(p.num_num)) : nullptr;
  device float2* dst = out_raw + ulong(r) * ulong(p.n_out);

  for (uint k = 0u; k < p.n_out; ++k) dst[k] = base_scores[k];

  for (uint ti = 0u; ti < p.num_trees; ++ti) {
    MetalCSTreeMeta tm = tree_meta[ti];
    float2 leaf_v = cs_traverse_tree(
        all_nodes + tm.node_offset, all_masks + tm.mask_offset,
        num_row, set_offsets, set_tokens, set_tok_bases, abs_r, ulong(p.total_nrow));
    if (tm.class_idx < p.n_out) {
      dst[tm.class_idx] = cs_df_add(dst[tm.class_idx], leaf_v);
    }
  }
}
)MSL";

inline void SplitDoubleToF2CS(double d, float* hi, float* lo) {
  const float h = static_cast<float>(d);
  const float l = static_cast<float>(d - static_cast<double>(h));
  *hi = h;
  *lo = l;
}

inline int64_t ReadU32PairAsI64(const uint32_t* p) {
  const uint64_t u = static_cast<uint64_t>(p[0]) | (static_cast<uint64_t>(p[1]) << 32);
  int64_t out = 0;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

inline void CheckCSCmd(id<MTLCommandBuffer> cmd, const char* ctx) {
  if (cmd.status != MTLCommandBufferStatusCompleted) {
    const char* err_msg = (cmd.error != nil && cmd.error.localizedDescription != nil)
                              ? [cmd.error.localizedDescription UTF8String]
                              : "unknown Metal execution error";
    Log::Fatal("%s: Metal command buffer failed: %s", ctx, err_msg);
  }
}

id<MTLBuffer> TryWrapReadOnlyNoCopyCS(id<MTLDevice> dev,
                                      const void* ptr,
                                      size_t byte_len,
                                      NSUInteger* out_offset) {
  *out_offset = 0;
  if (ptr == nullptr || byte_len == 0) return nil;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  const size_t page_sz = static_cast<size_t>(vm_page_size);
  if (page_sz == 0 || (addr & 3u) != 0u) return nil;
  const uintptr_t page_base = addr & ~(static_cast<uintptr_t>(page_sz) - 1u);
  const size_t off = static_cast<size_t>(addr - page_base);
  const size_t aligned_len = ((off + byte_len) + page_sz - 1u) & ~(page_sz - 1u);
  id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:reinterpret_cast<void*>(page_base)
                                             length:aligned_len
                                            options:MTLResourceStorageModeShared
                                        deallocator:nil];
  if (buf != nil) {
    *out_offset = static_cast<NSUInteger>(off);
  }
  return buf;
}

id<MTLBuffer> MakePrivateFromBytesCS(id<MTLDevice> dev,
                                     id<MTLBlitCommandEncoder> blit,
                                     const void* data,
                                     size_t bytes,
                                     std::vector<id<MTLBuffer>>* staging_keepalive) {
  const size_t len = std::max<size_t>(bytes, 16);
  id<MTLBuffer> stage = [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
  if (stage == nil) {
    return nil;
  }
  if (bytes > 0 && data != nullptr) {
    std::memcpy([stage contents], data, bytes);
  } else {
    std::memset([stage contents], 0, len);
  }
  id<MTLBuffer> priv = [dev newBufferWithLength:len options:MTLResourceStorageModePrivate];
  if (priv == nil) {
    return stage;
  }
  [blit copyFromBuffer:stage sourceOffset:0 toBuffer:priv destinationOffset:0 size:len];
  staging_keepalive->push_back(stage);
  return priv;
}

// Parallel bit-exact fixed-point int64 quantization matching CatSetInternal::QuantizeGradHess.
inline void QuantizeGradHessParallelCS(const std::vector<double>& g_src,
                                       const std::vector<double>& h_src,
                                       const int32_t* row_mult,
                                       int64_t nrow,
                                       int32_t n_threads,
                                       int64_t* qg_out,
                                       int64_t* qh_out,
                                       GradHessQuant* out_meta) {
  double max_g = 0.0;
  double max_h = 0.0;
  if (nrow >= 8192 && n_threads > 1) {
    #pragma omp parallel for reduction(max : max_g, max_h) schedule(static) num_threads(n_threads)
    for (int64_t i = 0; i < nrow; ++i) {
      const double m = static_cast<double>(row_mult[static_cast<size_t>(i)]);
      const double ag = std::fabs(g_src[static_cast<size_t>(i)] * m);
      const double ah = std::fabs(h_src[static_cast<size_t>(i)] * m);
      if (ag > max_g) max_g = ag;
      if (ah > max_h) max_h = ah;
    }
  } else {
    for (int64_t i = 0; i < nrow; ++i) {
      const double m = static_cast<double>(row_mult[static_cast<size_t>(i)]);
      const double ag = std::fabs(g_src[static_cast<size_t>(i)] * m);
      const double ah = std::fabs(h_src[static_cast<size_t>(i)] * m);
      if (ag > max_g) max_g = ag;
      if (ah > max_h) max_h = ah;
    }
  }
  const double max_per_row_int =
      std::min<double>(static_cast<double>(1ULL << 32),
                       static_cast<double>(1ULL << 58) / static_cast<double>(std::max<int64_t>(1, nrow)));
  const double sg = (max_g > 0.0 && std::isfinite(max_g)) ? (max_per_row_int / max_g) : 1.0;
  const double sh = (max_h > 0.0 && std::isfinite(max_h)) ? (max_per_row_int / max_h) : 1.0;
  out_meta->scale_g = std::max<double>(1e-200, std::min<double>(1e200, (sg >= 1.0 && sg <= 1e15) ? std::floor(sg) : sg));
  out_meta->scale_h = std::max<double>(1e-200, std::min<double>(1e200, (sh >= 1.0 && sh <= 1e15) ? std::floor(sh) : sh));
  out_meta->inv_scale_g = 1.0 / out_meta->scale_g;
  out_meta->inv_scale_h = 1.0 / out_meta->scale_h;

  const double scale_g = out_meta->scale_g;
  const double scale_h = out_meta->scale_h;
  if (nrow >= 8192 && n_threads > 1) {
    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int64_t i = 0; i < nrow; ++i) {
      const double m = static_cast<double>(row_mult[static_cast<size_t>(i)]);
      qg_out[static_cast<size_t>(i)] = static_cast<int64_t>(std::llround(g_src[static_cast<size_t>(i)] * m * scale_g));
      qh_out[static_cast<size_t>(i)] = static_cast<int64_t>(std::llround(h_src[static_cast<size_t>(i)] * m * scale_h));
    }
  } else {
    for (int64_t i = 0; i < nrow; ++i) {
      const double m = static_cast<double>(row_mult[static_cast<size_t>(i)]);
      qg_out[static_cast<size_t>(i)] = static_cast<int64_t>(std::llround(g_src[static_cast<size_t>(i)] * m * scale_g));
      qh_out[static_cast<size_t>(i)] = static_cast<int64_t>(std::llround(h_src[static_cast<size_t>(i)] * m * scale_h));
    }
  }
}

}  // namespace

void FitCatSetForestMetal(const float* num_data,
                          int64_t nrow,
                          int32_t num_num,
                          const std::vector<std::vector<int64_t>>& dedup_offsets,
                          const std::vector<std::vector<int32_t>>& dedup_tokens,
                          const std::vector<int32_t>& vocab_sizes,
                          const std::vector<std::vector<double>>& num_bin_edges,
                          const std::vector<uint8_t>& num_binned_col_major,
                          const std::vector<int32_t>& num_bins_per_col,
                          const double* label,
                          const std::vector<double>& weights,
                          const CatSetConfig& cfg,
                          CatSetForestModel* model) {
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("FitCatSetForestMetal: Metal device is not available.");
  }

  const int32_t num_set = static_cast<int32_t>(vocab_sizes.size());
  const int32_t n_out = (cfg.objective == static_cast<int32_t>(CatSetObjective::kMulticlass))
                            ? cfg.num_class
                            : 1;
  const int32_t n_threads = (cfg.num_threads > 0) ? cfg.num_threads : std::max(1, OMP_NUM_THREADS());
  (void)n_threads;

  std::vector<CatSetColumnView> dedup_views(static_cast<size_t>(num_set));
  for (int32_t c = 0; c < num_set; ++c) {
    dedup_views[static_cast<size_t>(c)] = CatSetColumnView{
        dedup_offsets[static_cast<size_t>(c)].data(),
        dedup_tokens[static_cast<size_t>(c)].data(),
        vocab_sizes[static_cast<size_t>(c)]};
  }

  std::vector<double> raw_preds;
  ComputeBaseScoresAndInitPreds(label, weights, nrow, cfg, &model->base_scores, &raw_preds);

  GradHessQuant qgh;

  // Flatten CSR set columns once for Metal upload.
  std::vector<int64_t> flat_offsets(static_cast<size_t>(num_set) * static_cast<size_t>(nrow + 1), 0);
  std::vector<uint64_t> tok_bases(static_cast<size_t>(num_set), 0);
  uint64_t total_nnz = 0;
  for (int32_t sf = 0; sf < num_set; ++sf) {
    tok_bases[static_cast<size_t>(sf)] = total_nnz;
    std::memcpy(flat_offsets.data() + static_cast<size_t>(sf) * static_cast<size_t>(nrow + 1),
                dedup_offsets[static_cast<size_t>(sf)].data(),
                static_cast<size_t>(nrow + 1) * sizeof(int64_t));
    total_nnz += static_cast<uint64_t>(dedup_tokens[static_cast<size_t>(sf)].size());
  }
  std::vector<int32_t> flat_tokens(static_cast<size_t>(std::max<uint64_t>(1, total_nnz)), 0);
  for (int32_t sf = 0; sf < num_set; ++sf) {
    if (!dedup_tokens[static_cast<size_t>(sf)].empty()) {
      std::memcpy(flat_tokens.data() + tok_bases[static_cast<size_t>(sf)],
                  dedup_tokens[static_cast<size_t>(sf)].data(),
                  dedup_tokens[static_cast<size_t>(sf)].size() * sizeof(int32_t));
    }
  }

  model->trees.clear();
  model->trees.reserve(static_cast<size_t>(cfg.num_trees) * static_cast<size_t>(n_out));
  model->feature_importances.assign(static_cast<size_t>(num_num + num_set), 0.0);
  model->num_leaves_total = 0;

  const double leaf_scale =
      (cfg.boosting_type == static_cast<int32_t>(CatSetBoostingType::kRF))
          ? (1.0 / static_cast<double>(cfg.num_trees))
          : cfg.learning_rate;

  struct NodeState {
    int32_t node_id = 0;
    int32_t begin = 0;
    int32_t count = 0;
    int64_t eff_count = 0;
    int32_t depth = 0;
    double sum_g = 0.0;
    double sum_h = 0.0;
    double gain = 0.0;
    bool evaluated = false;
    bool has_saved_hist = false;
    SplitCandidate best_split;
    // Saved bit-exact int64 histograms for sibling histogram subtraction:
    // num_hist: [active_num * 257 * 3] as (qg, qh, cnt)
    // tok_hist: [total_active_vocab * 3] as (qg, qh, cnt)
    std::vector<int64_t> saved_num_hist;
    std::vector<int64_t> saved_tok_hist;
  };

  size_t total_vocab_sum = 0;
  for (int32_t v : vocab_sizes) total_vocab_sum += static_cast<size_t>(v);
  const size_t max_hist_leaf_bytes =
      (static_cast<size_t>(num_num) * 257 * 3 + total_vocab_sum * 3) * sizeof(int64_t);
  // Enable sibling histogram subtraction when both per-leaf (<= 4 MiB) and total
  // tree-wide open-leaf histogram storage (<= 128 MiB) fit comfortably in host memory.
  const size_t max_open_leaves = static_cast<size_t>(std::max<int32_t>(1, cfg.max_leaves));
  const bool allow_hist_sub =
      (max_hist_leaf_bytes <= (4ULL << 20)) &&
      (max_hist_leaf_bytes <= (128ULL << 20) / max_open_leaves);

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    id<MTLComputePipelineState> pso_num = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("catset_metal_v2", kCatSetMetalShaderSource, "catset_num_hist_metal");
    id<MTLComputePipelineState> pso_tok = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("catset_metal_v2", kCatSetMetalShaderSource, "catset_tok_hist_metal");
    id<MTLComputePipelineState> pso_rank = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("catset_metal_v2", kCatSetMetalShaderSource, "catset_rank_hist_metal");

    // Upload immutable binned numerical + CSR set data into GPU Private memory once.
    id<MTLBuffer> num_bins_buf = nil;
    id<MTLBuffer> offs_buf = nil;
    id<MTLBuffer> toks_buf = nil;
    {
      std::vector<id<MTLBuffer>> keepalive;
      id<MTLCommandBuffer> up_cmd = [queue commandBuffer];
      id<MTLBlitCommandEncoder> blit = [up_cmd blitCommandEncoder];
      num_bins_buf = MakePrivateFromBytesCS(
          dev, blit, num_binned_col_major.data(), num_binned_col_major.size(), &keepalive);
      offs_buf = MakePrivateFromBytesCS(
          dev, blit, flat_offsets.data(), flat_offsets.size() * sizeof(int64_t), &keepalive);
      toks_buf = MakePrivateFromBytesCS(
          dev, blit, flat_tokens.data(), flat_tokens.size() * sizeof(int32_t), &keepalive);
      [blit endEncoding];
      if (num_bins_buf == nil || offs_buf == nil || toks_buf == nil) {
        Log::Fatal("FitCatSetForestMetal: failed to allocate Metal feature buffers.");
      }
      [up_cmd commit];
      [up_cmd waitUntilCompleted];
      CheckCSCmd(up_cmd, "FitCatSetForestMetal(upload)");
    }

    // Persistent shared buffers written directly in-place (zero per-tree/per-leaf allocs/copies).
    id<MTLBuffer> row_idx_buf = [dev newBufferWithLength:std::max<size_t>(16, static_cast<size_t>(nrow) * sizeof(int32_t))
                                                 options:MTLResourceStorageModeShared];
    id<MTLBuffer> qg_buf = [dev newBufferWithLength:std::max<size_t>(16, static_cast<size_t>(nrow) * sizeof(int64_t))
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> qh_buf = [dev newBufferWithLength:std::max<size_t>(16, static_cast<size_t>(nrow) * sizeof(int64_t))
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> mult_buf = [dev newBufferWithLength:std::max<size_t>(16, static_cast<size_t>(nrow) * sizeof(int32_t))
                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> active_num_buf = [dev newBufferWithLength:std::max<size_t>(16, static_cast<size_t>(std::max(1, num_num)) * sizeof(int32_t))
                                                    options:MTLResourceStorageModeShared];

    // Use 2 slots to batch both children in one CB when all buffers fit within MaxBufferLength;
    // fall back to 1 slot (sequential child evaluation) for giant sparse vocabularies.
    const size_t max_buf_len = ctx.MaxBufferLength();
    const size_t single_num_hist_bytes = std::max<size_t>(16, static_cast<size_t>(std::max(1, num_num)) * 257 * 6 * sizeof(uint32_t));
    const size_t single_tok_hist_bytes = std::max<size_t>(16, total_vocab_sum * 6 * sizeof(uint32_t));
    const size_t single_rank_hist_bytes = std::max<size_t>(16, total_vocab_sum * 12 * sizeof(uint32_t));
    const size_t single_rank_desc_bytes = std::max<size_t>(16, total_vocab_sum * sizeof(int32_t));
    const size_t single_meta_bytes = std::max<size_t>(sizeof(MetalCSSetMeta), static_cast<size_t>(std::max(1, num_set)) * sizeof(MetalCSSetMeta));

    const bool can_batch_two =
        (single_num_hist_bytes <= max_buf_len / 2) &&
        (single_tok_hist_bytes <= max_buf_len / 2) &&
        (single_rank_hist_bytes <= max_buf_len / 2) &&
        (single_rank_desc_bytes <= max_buf_len / 2) &&
        (single_meta_bytes <= max_buf_len / 2);
    const size_t slot_mult = can_batch_two ? 2 : 1;

    id<MTLBuffer> num_hist_buf = [dev newBufferWithLength:single_num_hist_bytes * slot_mult options:MTLResourceStorageModeShared];
    id<MTLBuffer> tok_hist_buf = [dev newBufferWithLength:single_tok_hist_bytes * slot_mult options:MTLResourceStorageModeShared];
    id<MTLBuffer> rank_hist_buf = [dev newBufferWithLength:single_rank_hist_bytes * slot_mult options:MTLResourceStorageModeShared];
    id<MTLBuffer> rank_desc_buf = [dev newBufferWithLength:single_rank_desc_bytes * slot_mult options:MTLResourceStorageModeShared];
    id<MTLBuffer> sm_buf = [dev newBufferWithLength:single_meta_bytes * slot_mult options:MTLResourceStorageModeShared];
    id<MTLBuffer> rm_buf = [dev newBufferWithLength:single_meta_bytes * slot_mult options:MTLResourceStorageModeShared];
    if (row_idx_buf == nil || qg_buf == nil || qh_buf == nil || mult_buf == nil ||
        active_num_buf == nil || num_hist_buf == nil || tok_hist_buf == nil ||
        rank_hist_buf == nil || rank_desc_buf == nil || sm_buf == nil || rm_buf == nil) {
      Log::Fatal("FitCatSetForestMetal: failed to allocate Metal working buffers.");
    }

    auto* row_idx_ptr = reinterpret_cast<int32_t*>([row_idx_buf contents]);
    auto* qg_ptr = reinterpret_cast<int64_t*>([qg_buf contents]);
    auto* qh_ptr = reinterpret_cast<int64_t*>([qh_buf contents]);
    auto* mult_ptr = reinterpret_cast<int32_t*>([mult_buf contents]);
    auto* active_num_ptr = reinterpret_cast<int32_t*>([active_num_buf contents]);
    auto* sm_ptr = reinterpret_cast<MetalCSSetMeta*>([sm_buf contents]);
    auto* rm_ptr = reinterpret_cast<MetalCSSetMeta*>([rm_buf contents]);
    auto* rd_ptr = reinterpret_cast<int32_t*>([rank_desc_buf contents]);

    std::vector<int32_t> active_rows, row_mult, active_num, active_set, row_indices_tmp;
    row_indices_tmp.resize(static_cast<size_t>(nrow));

    std::vector<std::vector<double>> round_grads;
    std::vector<std::vector<double>> round_hess;
    std::vector<uint8_t> part_flags;
    part_flags.resize(static_cast<size_t>(nrow));

    for (int32_t round = 0; round < cfg.num_trees; ++round) {
      ComputeRoundGradHess(label, weights, model->base_scores, raw_preds, nrow, cfg,
                           &round_grads, &round_hess);

      for (int32_t cls = 0; cls < n_out; ++cls) {
        const uint64_t tree_seed = cfg.seed ^ (static_cast<uint64_t>(round) * 0x9e3779b97f4a7c15ULL) ^
                                   (static_cast<uint64_t>(cls) * 0xbf58476d1ce4e5b9ULL);
        SampleTreeRows(nrow, cfg.boosting_type, cfg.subsample_fraction, tree_seed ^ 11ULL,
                       &active_rows, &row_mult);
        SampleTreeFeatures(num_num, num_set, cfg.colsample_fraction, tree_seed ^ 29ULL,
                           &active_num, &active_set);

        std::memcpy(mult_ptr, row_mult.data(), static_cast<size_t>(nrow) * sizeof(int32_t));
        QuantizeGradHessParallelCS(round_grads[static_cast<size_t>(cls)],
                                   round_hess[static_cast<size_t>(cls)],
                                   mult_ptr, nrow, n_threads, qg_ptr, qh_ptr, &qgh);

        if (!active_num.empty()) {
          std::memcpy(active_num_ptr, active_num.data(), active_num.size() * sizeof(int32_t));
        }
        std::memcpy(row_idx_ptr, active_rows.data(), active_rows.size() * sizeof(int32_t));

        // Precompute per-tree set metadata once (hist offsets are invariant across all leaves).
        std::vector<MetalCSSetMeta> base_set_meta(active_set.size());
        uint32_t active_vocab_sum = 0;
        for (size_t si = 0; si < active_set.size(); ++si) {
          const int32_t sf = active_set[si];
          const uint32_t V = static_cast<uint32_t>(vocab_sizes[static_cast<size_t>(sf)]);
          base_set_meta[si] = {sf, V, tok_bases[static_cast<size_t>(sf)], active_vocab_sum, 0u, 0u, 0u};
          active_vocab_sum += V;
        }
        const size_t active_num_hist_len = active_num.size() * 257 * 3;
        const size_t active_tok_hist_len = static_cast<size_t>(active_vocab_sum) * 3;

        int64_t root_qg = 0, root_qh = 0, root_cnt = 0;
        const int64_t n_active_rows = static_cast<int64_t>(active_rows.size());
        if (n_active_rows >= 8192 && n_threads > 1) {
          #pragma omp parallel for reduction(+ : root_qg, root_qh, root_cnt) schedule(static) num_threads(n_threads)
          for (int64_t i = 0; i < n_active_rows; ++i) {
            const int32_t r = row_idx_ptr[i];
            root_qg += qg_ptr[r];
            root_qh += qh_ptr[r];
            root_cnt += mult_ptr[r];
          }
        } else {
          for (int64_t i = 0; i < n_active_rows; ++i) {
            const int32_t r = row_idx_ptr[i];
            root_qg += qg_ptr[r];
            root_qh += qh_ptr[r];
            root_cnt += mult_ptr[r];
          }
        }
        const double root_g = static_cast<double>(root_qg) * qgh.inv_scale_g;
        const double root_h = static_cast<double>(root_qh) * qgh.inv_scale_h;

        CatSetTree tree;
        tree.class_idx = cls;
        CatSetNode root_node;
        root_node.split_type = static_cast<uint8_t>(CatSetSplitType::kLeaf);
        root_node.value = leaf_scale * LeafOutput(root_g, root_h, cfg.lambda_l1, cfg.lambda_l2);
        tree.nodes.push_back(root_node);

        std::vector<NodeState> open_leaves;
        NodeState root_st;
        root_st.node_id = 0;
        root_st.begin = 0;
        root_st.count = static_cast<int32_t>(n_active_rows);
        root_st.eff_count = root_cnt;
        root_st.depth = 0;
        root_st.sum_g = root_g;
        root_st.sum_h = root_h;
        root_st.gain = LeafGain(root_g, root_h, cfg.lambda_l1, cfg.lambda_l2);
        open_leaves.push_back(std::move(root_st));

        auto can_split = [&](const NodeState& ns) -> bool {
          return ns.depth < cfg.max_depth &&
                 ns.eff_count >= 2 * static_cast<int64_t>(cfg.min_samples_leaf) &&
                 ns.count > 0;
        };

        auto read_gpu_num_hist = [&](uint32_t feat_slot_off, std::vector<int64_t>* dst) {
          dst->resize(active_num_hist_len);
          const auto* nh = reinterpret_cast<const uint32_t*>([num_hist_buf contents]) +
                           static_cast<size_t>(feat_slot_off) * 257 * 6;
          for (size_t fi = 0; fi < active_num.size(); ++fi) {
            const int32_t f = active_num[fi];
            const int32_t nb = num_bins_per_col[static_cast<size_t>(f)];
            const uint32_t* base = nh + fi * 257 * 6;
            int64_t* out_f = dst->data() + fi * 257 * 3;
            for (int32_t b = 0; b <= nb; ++b) {
              out_f[static_cast<size_t>(b) * 3 + 0] = ReadU32PairAsI64(base + static_cast<size_t>(b) * 6 + 0);
              out_f[static_cast<size_t>(b) * 3 + 1] = ReadU32PairAsI64(base + static_cast<size_t>(b) * 6 + 2);
              out_f[static_cast<size_t>(b) * 3 + 2] = ReadU32PairAsI64(base + static_cast<size_t>(b) * 6 + 4);
            }
          }
        };

        auto read_gpu_tok_hist = [&](uint32_t vocab_slot_off, std::vector<int64_t>* dst) {
          dst->resize(active_tok_hist_len);
          const auto* th = reinterpret_cast<const uint32_t*>([tok_hist_buf contents]) +
                           static_cast<size_t>(vocab_slot_off) * 6;
          for (uint32_t v = 0; v < active_vocab_sum; ++v) {
            (*dst)[static_cast<size_t>(v) * 3 + 0] = ReadU32PairAsI64(th + static_cast<size_t>(v) * 6 + 0);
            (*dst)[static_cast<size_t>(v) * 3 + 1] = ReadU32PairAsI64(th + static_cast<size_t>(v) * 6 + 2);
            (*dst)[static_cast<size_t>(v) * 3 + 2] = ReadU32PairAsI64(th + static_cast<size_t>(v) * 6 + 4);
          }
        };

        auto eval_num_splits_from_hist = [&](NodeState* ns, const std::vector<int64_t>& nh) {
          if (active_num.empty()) return;
          int64_t h_qg[257], h_qh[257], h_cnt[257];
          for (size_t fi = 0; fi < active_num.size(); ++fi) {
            const int32_t f = active_num[fi];
            const int32_t nb = num_bins_per_col[static_cast<size_t>(f)];
            if (nb < 1) continue;
            const int64_t* fbase = nh.data() + fi * 257 * 3;
            for (int32_t b = 0; b <= nb; ++b) {
              h_qg[b] = fbase[static_cast<size_t>(b) * 3 + 0];
              h_qh[b] = fbase[static_cast<size_t>(b) * 3 + 1];
              h_cnt[b] = fbase[static_cast<size_t>(b) * 3 + 2];
            }
            EvaluateNumHistogramBestSplit(f, nb, num_bin_edges[static_cast<size_t>(f)],
                                          h_qg, h_qh, h_cnt, qgh.inv_scale_g, qgh.inv_scale_h,
                                          ns->sum_g, ns->sum_h, ns->eff_count, ns->gain,
                                          cfg, &ns->best_split);
          }
        };

        // Evaluate 1 or 2 nodes in batched GPU command buffers, using sibling histogram
        // subtraction when parent_hist is provided.
        auto eval_nodes_batch = [&](NodeState* n0, NodeState* n1, const NodeState* parent_for_sub) {
          NodeState* nodes[2] = {n0, n1};
          int num_eval = 0;
          NodeState* active_nodes[2] = {nullptr, nullptr};
          for (int k = 0; k < 2; ++k) {
            if (nodes[k] == nullptr) continue;
            nodes[k]->evaluated = true;
            nodes[k]->best_split = SplitCandidate{};
            if (can_split(*nodes[k])) {
              active_nodes[num_eval++] = nodes[k];
            }
          }
          if (num_eval == 0) return;

          // Determine which nodes need GPU num/tok histogram vs sibling subtraction.
          // If parent_for_sub has saved histograms and we have 2 children (or 1 child that is larger
          // than its unsplittable sibling? Only subtract when BOTH children are active or we build
          // the smaller child — if only 1 child is active and it is smaller, just build it directly;
          // if only 1 child is active and it is LARGER than its unsplittable sibling, building the
          // smaller unsplittable sibling on GPU + subtracting is ALSO faster when sibling is tiny!).
          NodeState* gpu_hist_nodes[2] = {nullptr, nullptr};
          int num_gpu_hist = 0;
          NodeState* sub_target = nullptr;
          NodeState* sub_source = nullptr;

          if (allow_hist_sub && parent_for_sub != nullptr && parent_for_sub->has_saved_hist &&
              n0 != nullptr && n1 != nullptr) {
            NodeState* small_c = (n0->count <= n1->count) ? n0 : n1;
            NodeState* large_c = (n0->count <= n1->count) ? n1 : n0;
            const bool small_splittable = can_split(*small_c);
            const bool large_splittable = can_split(*large_c);
            if (small_splittable && large_splittable) {
              gpu_hist_nodes[num_gpu_hist++] = small_c;
              sub_source = small_c;
              sub_target = large_c;
            } else if (large_splittable && !small_splittable) {
              // Build histogram on the smaller sibling (fewer rows) and subtract from parent!
              gpu_hist_nodes[num_gpu_hist++] = small_c;
              sub_source = small_c;
              sub_target = large_c;
            } else {
              // Only small_c is splittable.
              gpu_hist_nodes[num_gpu_hist++] = small_c;
            }
          } else {
            for (int k = 0; k < num_eval; ++k) {
              gpu_hist_nodes[num_gpu_hist++] = active_nodes[k];
            }
          }

          // Command Buffer 1: build num_hist + tok_hist for gpu_hist_nodes[0..num_gpu_hist-1].
          if (!active_num.empty() || !active_set.empty()) {
            const size_t zero_num_bytes = !active_num.empty()
                                              ? (static_cast<size_t>(num_gpu_hist) * active_num.size() * 257 * 6 * sizeof(uint32_t))
                                              : 0;
            const size_t zero_tok_bytes = (!active_set.empty() && active_vocab_sum > 0)
                                              ? (static_cast<size_t>(num_gpu_hist) * static_cast<size_t>(active_vocab_sum) * 6 * sizeof(uint32_t))
                                              : 0;

            for (int g = 0; g < num_gpu_hist; ++g) {
              if (!active_set.empty()) {
                for (size_t si = 0; si < active_set.size(); ++si) {
                  MetalCSSetMeta m = base_set_meta[si];
                  m.hist_offset += static_cast<uint32_t>(g) * active_vocab_sum;
                  sm_ptr[static_cast<size_t>(g) * active_set.size() + si] = m;
                }
              }
            }

            @autoreleasepool {
              id<MTLCommandBuffer> cmd = [queue commandBuffer];
              if (zero_num_bytes > 0 || zero_tok_bytes > 0) {
                id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
                if (zero_num_bytes > 0) {
                  [blit fillBuffer:num_hist_buf range:NSMakeRange(0, zero_num_bytes) value:0];
                }
                if (zero_tok_bytes > 0) {
                  [blit fillBuffer:tok_hist_buf range:NSMakeRange(0, zero_tok_bytes) value:0];
                }
                [blit endEncoding];
              }

              id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
              for (int g = 0; g < num_gpu_hist; ++g) {
                NodeState* ns = gpu_hist_nodes[g];
                if (ns->count <= 0) continue;
                const uint32_t num_tiles = static_cast<uint32_t>(
                    std::max<int32_t>(1, std::min<int32_t>(32, (ns->count + 1023) / 1024)));

                if (!active_num.empty()) {
                  MetalCSNumHistParams np{};
                  np.nrow = static_cast<uint32_t>(nrow);
                  np.beg = static_cast<uint32_t>(ns->begin);
                  np.count = static_cast<uint32_t>(ns->count);
                  np.num_active_num = static_cast<uint32_t>(active_num.size());
                  np.num_tiles = num_tiles;
                  np.out_feat_offset = static_cast<uint32_t>(g) * static_cast<uint32_t>(active_num.size());
                  [enc setComputePipelineState:pso_num];
                  [enc setBuffer:num_bins_buf offset:0 atIndex:0];
                  [enc setBuffer:row_idx_buf offset:0 atIndex:1];
                  [enc setBuffer:qg_buf offset:0 atIndex:2];
                  [enc setBuffer:qh_buf offset:0 atIndex:3];
                  [enc setBuffer:mult_buf offset:0 atIndex:4];
                  [enc setBuffer:active_num_buf offset:0 atIndex:5];
                  [enc setBuffer:num_hist_buf offset:0 atIndex:6];
                  [enc setBytes:&np length:sizeof(np) atIndex:7];
                  [enc dispatchThreadgroups:MTLSizeMake(num_tiles, static_cast<NSUInteger>(active_num.size()), 1)
                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                if (!active_set.empty()) {
                  MetalCSSetHistParams sp{};
                  sp.nrow = static_cast<uint32_t>(nrow);
                  sp.beg = static_cast<uint32_t>(ns->begin);
                  sp.count = static_cast<uint32_t>(ns->count);
                  sp.num_active_set = static_cast<uint32_t>(active_set.size());
                  sp.num_tiles = num_tiles;
                  sp.meta_offset = static_cast<uint32_t>(g) * static_cast<uint32_t>(active_set.size());
                  [enc setComputePipelineState:pso_tok];
                  [enc setBuffer:offs_buf offset:0 atIndex:0];
                  [enc setBuffer:toks_buf offset:0 atIndex:1];
                  [enc setBuffer:row_idx_buf offset:0 atIndex:2];
                  [enc setBuffer:qg_buf offset:0 atIndex:3];
                  [enc setBuffer:qh_buf offset:0 atIndex:4];
                  [enc setBuffer:mult_buf offset:0 atIndex:5];
                  [enc setBuffer:sm_buf offset:0 atIndex:6];
                  [enc setBuffer:tok_hist_buf offset:0 atIndex:7];
                  [enc setBytes:&sp length:sizeof(sp) atIndex:8];
                  [enc dispatchThreadgroups:MTLSizeMake(num_tiles, static_cast<NSUInteger>(active_set.size()), 1)
                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
              }
              [enc endEncoding];
              [cmd commit];
              [cmd waitUntilCompleted];
              CheckCSCmd(cmd, "FitCatSetForestMetal(hist)");
            }
          }

          // Extract GPU histograms into NodeState when sibling subtraction is enabled;
          // when disabled, read directly from shared Metal memory without duplicating buffers.
          if (allow_hist_sub) {
            for (int g = 0; g < num_gpu_hist; ++g) {
              NodeState* ns = gpu_hist_nodes[g];
              if (!active_num.empty()) {
                read_gpu_num_hist(static_cast<uint32_t>(g) * static_cast<uint32_t>(active_num.size()),
                                  &ns->saved_num_hist);
              }
              if (!active_set.empty()) {
                read_gpu_tok_hist(static_cast<uint32_t>(g) * active_vocab_sum, &ns->saved_tok_hist);
              }
              ns->has_saved_hist = true;
            }
          }

          if (sub_target != nullptr && sub_source != nullptr && parent_for_sub != nullptr) {
            if (!active_num.empty()) {
              sub_target->saved_num_hist.resize(active_num_hist_len);
              const int64_t* p_nh = parent_for_sub->saved_num_hist.data();
              const int64_t* s_nh = sub_source->saved_num_hist.data();
              int64_t* t_nh = sub_target->saved_num_hist.data();
              for (size_t i = 0; i < active_num_hist_len; ++i) {
                t_nh[i] = p_nh[i] - s_nh[i];
              }
            }
            if (!active_set.empty()) {
              sub_target->saved_tok_hist.resize(active_tok_hist_len);
              const int64_t* p_th = parent_for_sub->saved_tok_hist.data();
              const int64_t* s_th = sub_source->saved_tok_hist.data();
              int64_t* t_th = sub_target->saved_tok_hist.data();
              for (size_t i = 0; i < active_tok_hist_len; ++i) {
                t_th[i] = p_th[i] - s_th[i];
              }
            }
            sub_target->has_saved_hist = true;
            // Free small sibling's saved hist immediately if it's unsplittable.
            if (!can_split(*sub_source)) {
              std::vector<int64_t>().swap(sub_source->saved_num_hist);
              std::vector<int64_t>().swap(sub_source->saved_tok_hist);
              sub_source->has_saved_hist = false;
            }
          }

          // Evaluate numerical splits for all active nodes.
          if (!active_num.empty()) {
            const auto* nh_shared = reinterpret_cast<const uint32_t*>([num_hist_buf contents]);
            int64_t h_qg[257], h_qh[257], h_cnt[257];
            for (int k = 0; k < num_eval; ++k) {
              NodeState* ns = active_nodes[k];
              if (allow_hist_sub) {
                eval_num_splits_from_hist(ns, ns->saved_num_hist);
              } else {
                const uint32_t* nh_node = nh_shared + static_cast<size_t>(k) * active_num.size() * 257 * 6;
                for (size_t fi = 0; fi < active_num.size(); ++fi) {
                  const int32_t f = active_num[fi];
                  const int32_t nb = num_bins_per_col[static_cast<size_t>(f)];
                  if (nb < 1) continue;
                  const uint32_t* base = nh_node + fi * 257 * 6;
                  for (int32_t b = 0; b <= nb; ++b) {
                    h_qg[b] = ReadU32PairAsI64(base + static_cast<size_t>(b) * 6 + 0);
                    h_qh[b] = ReadU32PairAsI64(base + static_cast<size_t>(b) * 6 + 2);
                    h_cnt[b] = ReadU32PairAsI64(base + static_cast<size_t>(b) * 6 + 4);
                  }
                  EvaluateNumHistogramBestSplit(f, nb, num_bin_edges[static_cast<size_t>(f)],
                                                h_qg, h_qh, h_cnt, qgh.inv_scale_g, qgh.inv_scale_h,
                                                ns->sum_g, ns->sum_h, ns->eff_count, ns->gain,
                                                cfg, &ns->best_split);
                }
              }
            }
          }

          // Rank candidate tokens for all active nodes and run ONE batched rank_hist CB.
          if (!active_set.empty()) {
            struct RankedNodeInfo {
              NodeState* ns = nullptr;
              uint32_t meta_offset = 0;
              uint32_t meta_count = 0;
              std::vector<MetalCSSetMeta> metas;
              std::vector<std::vector<int32_t>> ordered_desc;
              std::vector<size_t> orig_si;
            };
            RankedNodeInfo rinfo[2];
            uint32_t meta_cursor = 0;
            uint32_t rank_desc_cursor = 0;
            uint32_t rank_hist_cursor = 0;

            std::vector<int64_t> tok_qg_v, tok_qh_v, tok_cnt_v;
            std::vector<int32_t> rank_desc_v;
            const auto* th_shared = reinterpret_cast<const uint32_t*>([tok_hist_buf contents]);

            for (int k = 0; k < num_eval; ++k) {
              NodeState* ns = active_nodes[k];
              rinfo[k].ns = ns;
              rinfo[k].meta_offset = meta_cursor;
              rinfo[k].ordered_desc.resize(active_set.size());
              const uint32_t* th_node = th_shared + static_cast<size_t>(k) * active_vocab_sum * 6;

              for (size_t si = 0; si < active_set.size(); ++si) {
                const int32_t sf = active_set[si];
                const int32_t V = vocab_sizes[static_cast<size_t>(sf)];
                tok_qg_v.resize(static_cast<size_t>(V));
                tok_qh_v.resize(static_cast<size_t>(V));
                tok_cnt_v.resize(static_cast<size_t>(V));
                if (allow_hist_sub) {
                  const int64_t* base = ns->saved_tok_hist.data() + static_cast<size_t>(base_set_meta[si].hist_offset) * 3;
                  for (int32_t v = 0; v < V; ++v) {
                    tok_qg_v[static_cast<size_t>(v)] = base[static_cast<size_t>(v) * 3 + 0];
                    tok_qh_v[static_cast<size_t>(v)] = base[static_cast<size_t>(v) * 3 + 1];
                    tok_cnt_v[static_cast<size_t>(v)] = base[static_cast<size_t>(v) * 3 + 2];
                  }
                } else {
                  const uint32_t* base = th_node + static_cast<size_t>(base_set_meta[si].hist_offset) * 6;
                  for (int32_t v = 0; v < V; ++v) {
                    tok_qg_v[static_cast<size_t>(v)] = ReadU32PairAsI64(base + static_cast<size_t>(v) * 6 + 0);
                    tok_qh_v[static_cast<size_t>(v)] = ReadU32PairAsI64(base + static_cast<size_t>(v) * 6 + 2);
                    tok_cnt_v[static_cast<size_t>(v)] = ReadU32PairAsI64(base + static_cast<size_t>(v) * 6 + 4);
                  }
                }
                const uint64_t tok_seed = tree_seed ^ (static_cast<uint64_t>(ns->node_id) << 20) ^
                                          static_cast<uint64_t>(sf * 1315423911U);
                const int32_t K = RankCandidateTokens(V, tok_qg_v.data(), tok_qh_v.data(), tok_cnt_v.data(),
                                                      qgh.inv_scale_g, qgh.inv_scale_h, ns->eff_count,
                                                      cfg, tok_seed, &rinfo[k].ordered_desc[si], &rank_desc_v);
                if (K <= 0) continue;

                std::memcpy(rd_ptr + rank_desc_cursor, rank_desc_v.data(), static_cast<size_t>(V) * sizeof(int32_t));
                MetalCSSetMeta rm = base_set_meta[si];
                rm.rank_offset = rank_desc_cursor;
                rm.hist_offset = rank_hist_cursor;
                rm.K = static_cast<uint32_t>(K);
                rm_ptr[meta_cursor++] = rm;
                rinfo[k].metas.push_back(rm);
                rinfo[k].orig_si.push_back(si);
                rank_desc_cursor += static_cast<uint32_t>(V);
                rank_hist_cursor += static_cast<uint32_t>(K);
              }
              rinfo[k].meta_count = static_cast<uint32_t>(rinfo[k].metas.size());
            }

            if (meta_cursor > 0) {
              const size_t zero_rank_bytes = static_cast<size_t>(rank_hist_cursor) * 12 * sizeof(uint32_t);
              @autoreleasepool {
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                if (zero_rank_bytes > 0) {
                  id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
                  [blit fillBuffer:rank_hist_buf range:NSMakeRange(0, zero_rank_bytes) value:0];
                  [blit endEncoding];
                }
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:pso_rank];
                [enc setBuffer:offs_buf offset:0 atIndex:0];
                [enc setBuffer:toks_buf offset:0 atIndex:1];
                [enc setBuffer:row_idx_buf offset:0 atIndex:2];
                [enc setBuffer:qg_buf offset:0 atIndex:3];
                [enc setBuffer:qh_buf offset:0 atIndex:4];
                [enc setBuffer:mult_buf offset:0 atIndex:5];
                [enc setBuffer:rm_buf offset:0 atIndex:6];
                [enc setBuffer:rank_desc_buf offset:0 atIndex:7];
                [enc setBuffer:rank_hist_buf offset:0 atIndex:8];
                for (int k = 0; k < num_eval; ++k) {
                  if (rinfo[k].meta_count == 0) continue;
                  NodeState* ns = rinfo[k].ns;
                  const uint32_t num_tiles = static_cast<uint32_t>(
                      std::max<int32_t>(1, std::min<int32_t>(32, (ns->count + 1023) / 1024)));
                  MetalCSSetHistParams sp{};
                  sp.nrow = static_cast<uint32_t>(nrow);
                  sp.beg = static_cast<uint32_t>(ns->begin);
                  sp.count = static_cast<uint32_t>(ns->count);
                  sp.num_active_set = rinfo[k].meta_count;
                  sp.num_tiles = num_tiles;
                  sp.meta_offset = rinfo[k].meta_offset;
                  [enc setBytes:&sp length:sizeof(sp) atIndex:9];
                  [enc dispatchThreadgroups:MTLSizeMake(num_tiles, static_cast<NSUInteger>(rinfo[k].meta_count), 1)
                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                CheckCSCmd(cmd, "FitCatSetForestMetal(rank)");
              }

              const auto* rh = reinterpret_cast<const uint32_t*>([rank_hist_buf contents]);
              std::vector<int64_t> desc_qg, desc_qh, desc_cnt, asc_qg, asc_qh, asc_cnt;
              for (int k = 0; k < num_eval; ++k) {
                NodeState* ns = rinfo[k].ns;
                for (size_t ri = 0; ri < rinfo[k].metas.size(); ++ri) {
                  const auto& rm = rinfo[k].metas[ri];
                  const int32_t K = static_cast<int32_t>(rm.K);
                  desc_qg.resize(static_cast<size_t>(K));
                  desc_qh.resize(static_cast<size_t>(K));
                  desc_cnt.resize(static_cast<size_t>(K));
                  asc_qg.resize(static_cast<size_t>(K));
                  asc_qh.resize(static_cast<size_t>(K));
                  asc_cnt.resize(static_cast<size_t>(K));
                  const uint32_t* db = rh + static_cast<size_t>(rm.hist_offset) * 12;
                  const uint32_t* ab = db + static_cast<size_t>(K) * 6;
                  for (int32_t j = 0; j < K; ++j) {
                    desc_qg[static_cast<size_t>(j)] = ReadU32PairAsI64(db + static_cast<size_t>(j) * 6 + 0);
                    desc_qh[static_cast<size_t>(j)] = ReadU32PairAsI64(db + static_cast<size_t>(j) * 6 + 2);
                    desc_cnt[static_cast<size_t>(j)] = ReadU32PairAsI64(db + static_cast<size_t>(j) * 6 + 4);
                    asc_qg[static_cast<size_t>(j)] = ReadU32PairAsI64(ab + static_cast<size_t>(j) * 6 + 0);
                    asc_qh[static_cast<size_t>(j)] = ReadU32PairAsI64(ab + static_cast<size_t>(j) * 6 + 2);
                    asc_cnt[static_cast<size_t>(j)] = ReadU32PairAsI64(ab + static_cast<size_t>(j) * 6 + 4);
                  }
                  EvaluateCatSetRankHistograms(
                      rm.sf, K, rinfo[k].ordered_desc[rinfo[k].orig_si[ri]],
                      desc_qg.data(), desc_qh.data(), desc_cnt.data(),
                      asc_qg.data(), asc_qh.data(), asc_cnt.data(),
                      qgh.inv_scale_g, qgh.inv_scale_h,
                      ns->sum_g, ns->sum_h, ns->eff_count, ns->gain,
                      cfg, &ns->best_split);
                }
              }
            }
          }
        };

        eval_nodes_batch(&open_leaves[0], nullptr, nullptr);
        int32_t num_leaves = 1;

        while (num_leaves < cfg.max_leaves) {
          int best_idx = -1;
          SplitCandidate global_best;
          for (size_t i = 0; i < open_leaves.size(); ++i) {
            if (open_leaves[i].best_split.valid) {
              if (best_idx < 0 || IsBetterSplit(open_leaves[i].best_split, global_best)) {
                best_idx = static_cast<int>(i);
                global_best = open_leaves[i].best_split;
              }
            }
          }
          if (best_idx < 0) break;

          NodeState cur = std::move(open_leaves[static_cast<size_t>(best_idx)]);
          open_leaves.erase(open_leaves.begin() + best_idx);

          const int32_t beg = cur.begin;
          const int32_t cnt = cur.count;
          int32_t l_pos = 0;
          int64_t l_qg = 0, l_qh = 0, l_cnt = 0;
          int64_t r_qg = 0, r_qh = 0, r_cnt = 0;

          int32_t mask_off = 0, mask_wc = 0;
          const bool is_catset_split =
              (cur.best_split.split_type == static_cast<uint8_t>(CatSetSplitType::kCatSet));
          if (is_catset_split) {
            AppendBitsetMask(cur.best_split.selected_tokens,
                             vocab_sizes[static_cast<size_t>(cur.best_split.feature_idx)],
                             &tree.mask_words, &mask_off, &mask_wc);
          }

          if (cnt >= 16384 && n_threads > 1) {
            // Parallel deterministic partitioning.
            const int32_t nt = std::min<int32_t>(n_threads, (cnt + 4095) / 4096);
            std::vector<int32_t> blk_lcnt(static_cast<size_t>(nt), 0);
            std::vector<int32_t> blk_rcnt(static_cast<size_t>(nt), 0);
            std::vector<int64_t> blk_lqg(static_cast<size_t>(nt), 0), blk_lqh(static_cast<size_t>(nt), 0), blk_leff(static_cast<size_t>(nt), 0);
            std::vector<int64_t> blk_rqg(static_cast<size_t>(nt), 0), blk_rqh(static_cast<size_t>(nt), 0), blk_reff(static_cast<size_t>(nt), 0);

            if (is_catset_split) {
              const int64_t* offs = dedup_offsets[static_cast<size_t>(cur.best_split.feature_idx)].data();
              const int32_t* toks = dedup_tokens[static_cast<size_t>(cur.best_split.feature_idx)].data();
              const uint64_t* words = tree.mask_words.data() + mask_off;
              const int32_t max_tok = mask_wc * 64;
              #pragma omp parallel for schedule(static) num_threads(nt)
              for (int32_t blk = 0; blk < nt; ++blk) {
                const int32_t s = static_cast<int32_t>((static_cast<int64_t>(cnt) * blk) / nt);
                const int32_t e = static_cast<int32_t>((static_cast<int64_t>(cnt) * (blk + 1)) / nt);
                int32_t lc = 0, rc = 0;
                int64_t lqg = 0, lqh = 0, leff = 0, rqg = 0, rqh = 0, reff = 0;
                for (int32_t i = s; i < e; ++i) {
                  const int32_t r = row_idx_ptr[beg + i];
                  bool intersects = false;
                  for (int64_t t = offs[r]; t < offs[r + 1]; ++t) {
                    const int32_t tok = toks[t];
                    if (tok >= 0 && tok < max_tok && ((words[tok >> 6] >> (tok & 63)) & 1ULL) != 0ULL) {
                      intersects = true;
                      break;
                    }
                  }
                  const uint8_t go_l = intersects ? 0u : 1u;
                  part_flags[static_cast<size_t>(i)] = go_l;
                  if (go_l) {
                    ++lc; lqg += qg_ptr[r]; lqh += qh_ptr[r]; leff += mult_ptr[r];
                  } else {
                    ++rc; rqg += qg_ptr[r]; rqh += qh_ptr[r]; reff += mult_ptr[r];
                  }
                }
                blk_lcnt[static_cast<size_t>(blk)] = lc;
                blk_rcnt[static_cast<size_t>(blk)] = rc;
                blk_lqg[static_cast<size_t>(blk)] = lqg; blk_lqh[static_cast<size_t>(blk)] = lqh; blk_leff[static_cast<size_t>(blk)] = leff;
                blk_rqg[static_cast<size_t>(blk)] = rqg; blk_rqh[static_cast<size_t>(blk)] = rqh; blk_reff[static_cast<size_t>(blk)] = reff;
              }
            } else {
              const int32_t f = cur.best_split.feature_idx;
              const int32_t b_thr = cur.best_split.num_bin_threshold;
              const int32_t nb = num_bins_per_col[static_cast<size_t>(f)];
              const uint8_t* col_bins = num_binned_col_major.data() + static_cast<size_t>(f) * static_cast<size_t>(nrow);
              const bool def_l = (cur.best_split.default_left != 0u);
              #pragma omp parallel for schedule(static) num_threads(nt)
              for (int32_t blk = 0; blk < nt; ++blk) {
                const int32_t s = static_cast<int32_t>((static_cast<int64_t>(cnt) * blk) / nt);
                const int32_t e = static_cast<int32_t>((static_cast<int64_t>(cnt) * (blk + 1)) / nt);
                int32_t lc = 0, rc = 0;
                int64_t lqg = 0, lqh = 0, leff = 0, rqg = 0, rqh = 0, reff = 0;
                for (int32_t i = s; i < e; ++i) {
                  const int32_t r = row_idx_ptr[beg + i];
                  const uint8_t b = col_bins[r];
                  const bool go_left = (b == static_cast<uint8_t>(nb)) ? def_l : (static_cast<int32_t>(b) <= b_thr);
                  part_flags[static_cast<size_t>(i)] = go_left ? 1u : 0u;
                  if (go_left) {
                    ++lc; lqg += qg_ptr[r]; lqh += qh_ptr[r]; leff += mult_ptr[r];
                  } else {
                    ++rc; rqg += qg_ptr[r]; rqh += qh_ptr[r]; reff += mult_ptr[r];
                  }
                }
                blk_lcnt[static_cast<size_t>(blk)] = lc;
                blk_rcnt[static_cast<size_t>(blk)] = rc;
                blk_lqg[static_cast<size_t>(blk)] = lqg; blk_lqh[static_cast<size_t>(blk)] = lqh; blk_leff[static_cast<size_t>(blk)] = leff;
                blk_rqg[static_cast<size_t>(blk)] = rqg; blk_rqh[static_cast<size_t>(blk)] = rqh; blk_reff[static_cast<size_t>(blk)] = reff;
              }
            }

            std::vector<int32_t> l_off(static_cast<size_t>(nt), 0), r_off(static_cast<size_t>(nt), 0);
            int32_t total_l = 0;
            for (int32_t t = 0; t < nt; ++t) {
              l_off[static_cast<size_t>(t)] = total_l;
              total_l += blk_lcnt[static_cast<size_t>(t)];
              l_qg += blk_lqg[static_cast<size_t>(t)]; l_qh += blk_lqh[static_cast<size_t>(t)]; l_cnt += blk_leff[static_cast<size_t>(t)];
              r_qg += blk_rqg[static_cast<size_t>(t)]; r_qh += blk_rqh[static_cast<size_t>(t)]; r_cnt += blk_reff[static_cast<size_t>(t)];
            }
            int32_t cur_r = total_l;
            for (int32_t t = 0; t < nt; ++t) {
              r_off[static_cast<size_t>(t)] = cur_r;
              cur_r += blk_rcnt[static_cast<size_t>(t)];
            }
            l_pos = total_l;

            #pragma omp parallel for schedule(static) num_threads(nt)
            for (int32_t blk = 0; blk < nt; ++blk) {
              const int32_t s = static_cast<int32_t>((static_cast<int64_t>(cnt) * blk) / nt);
              const int32_t e = static_cast<int32_t>((static_cast<int64_t>(cnt) * (blk + 1)) / nt);
              int32_t lp = l_off[static_cast<size_t>(blk)];
              int32_t rp = r_off[static_cast<size_t>(blk)];
              for (int32_t i = s; i < e; ++i) {
                const int32_t r = row_idx_ptr[beg + i];
                if (part_flags[static_cast<size_t>(i)]) {
                  row_indices_tmp[static_cast<size_t>(lp++)] = r;
                } else {
                  row_indices_tmp[static_cast<size_t>(rp++)] = r;
                }
              }
            }
            std::memcpy(row_idx_ptr + beg, row_indices_tmp.data(), static_cast<size_t>(cnt) * sizeof(int32_t));
          } else {
            int32_t r_pos = cnt;
            const int32_t end = beg + cnt;
            if (is_catset_split) {
              const int64_t* offs = dedup_offsets[static_cast<size_t>(cur.best_split.feature_idx)].data();
              const int32_t* toks = dedup_tokens[static_cast<size_t>(cur.best_split.feature_idx)].data();
              const uint64_t* words = tree.mask_words.data() + mask_off;
              const int32_t max_tok = mask_wc * 64;
              for (int32_t p = beg; p < end; ++p) {
                const int32_t r = row_idx_ptr[p];
                bool intersects = false;
                for (int64_t t = offs[r]; t < offs[r + 1]; ++t) {
                  const int32_t tok = toks[t];
                  if (tok >= 0 && tok < max_tok && ((words[tok >> 6] >> (tok & 63)) & 1ULL) != 0ULL) {
                    intersects = true;
                    break;
                  }
                }
                if (!intersects) {
                  row_indices_tmp[static_cast<size_t>(l_pos++)] = r;
                  l_qg += qg_ptr[r]; l_qh += qh_ptr[r]; l_cnt += mult_ptr[r];
                } else {
                  row_indices_tmp[static_cast<size_t>(--r_pos)] = r;
                  r_qg += qg_ptr[r]; r_qh += qh_ptr[r]; r_cnt += mult_ptr[r];
                }
              }
            } else {
              const int32_t f = cur.best_split.feature_idx;
              const int32_t b_thr = cur.best_split.num_bin_threshold;
              const int32_t nb = num_bins_per_col[static_cast<size_t>(f)];
              const uint8_t* col_bins = num_binned_col_major.data() + static_cast<size_t>(f) * static_cast<size_t>(nrow);
              for (int32_t p = beg; p < end; ++p) {
                const int32_t r = row_idx_ptr[p];
                const uint8_t b = col_bins[r];
                const bool go_left = (b == static_cast<uint8_t>(nb))
                                         ? (cur.best_split.default_left != 0u)
                                         : (static_cast<int32_t>(b) <= b_thr);
                if (go_left) {
                  row_indices_tmp[static_cast<size_t>(l_pos++)] = r;
                  l_qg += qg_ptr[r]; l_qh += qh_ptr[r]; l_cnt += mult_ptr[r];
                } else {
                  row_indices_tmp[static_cast<size_t>(--r_pos)] = r;
                  r_qg += qg_ptr[r]; r_qh += qh_ptr[r]; r_cnt += mult_ptr[r];
                }
              }
            }
            std::reverse(row_indices_tmp.begin() + l_pos, row_indices_tmp.begin() + cnt);
            std::memcpy(row_idx_ptr + beg, row_indices_tmp.data(), static_cast<size_t>(cnt) * sizeof(int32_t));
          }

          const int32_t left_id = static_cast<int32_t>(tree.nodes.size());
          const int32_t right_id = left_id + 1;
          const double lg = static_cast<double>(l_qg) * qgh.inv_scale_g;
          const double lh = static_cast<double>(l_qh) * qgh.inv_scale_h;
          const double rg = static_cast<double>(r_qg) * qgh.inv_scale_g;
          const double rh = static_cast<double>(r_qh) * qgh.inv_scale_h;

          CatSetNode& parent_node = tree.nodes[static_cast<size_t>(cur.node_id)];
          parent_node.left_child = left_id;
          parent_node.right_child = right_id;
          parent_node.split_type = cur.best_split.split_type;
          parent_node.default_left = cur.best_split.default_left;
          parent_node.feature_idx = cur.best_split.feature_idx;
          parent_node.threshold = cur.best_split.threshold;
          parent_node.mask_word_offset = mask_off;
          parent_node.mask_word_count = mask_wc;
          parent_node.value = cur.best_split.gain;

          const int32_t imp_idx =
              (cur.best_split.split_type == static_cast<uint8_t>(CatSetSplitType::kNumerical))
                  ? cur.best_split.feature_idx
                  : (num_num + cur.best_split.feature_idx);
          model->feature_importances[static_cast<size_t>(imp_idx)] += cur.best_split.gain;

          CatSetNode l_node;
          l_node.split_type = static_cast<uint8_t>(CatSetSplitType::kLeaf);
          l_node.value = leaf_scale * LeafOutput(lg, lh, cfg.lambda_l1, cfg.lambda_l2);
          CatSetNode r_node;
          r_node.split_type = static_cast<uint8_t>(CatSetSplitType::kLeaf);
          r_node.value = leaf_scale * LeafOutput(rg, rh, cfg.lambda_l1, cfg.lambda_l2);
          tree.nodes.push_back(l_node);
          tree.nodes.push_back(r_node);
          ++num_leaves;

          NodeState l_st;
          l_st.node_id = left_id; l_st.begin = beg; l_st.count = l_pos; l_st.eff_count = l_cnt;
          l_st.depth = cur.depth + 1; l_st.sum_g = lg; l_st.sum_h = lh;
          l_st.gain = LeafGain(lg, lh, cfg.lambda_l1, cfg.lambda_l2);

          NodeState r_st;
          r_st.node_id = right_id; r_st.begin = beg + l_pos; r_st.count = cnt - l_pos; r_st.eff_count = r_cnt;
          r_st.depth = cur.depth + 1; r_st.sum_g = rg; r_st.sum_h = rh;
          r_st.gain = LeafGain(rg, rh, cfg.lambda_l1, cfg.lambda_l2);

          if (num_leaves < cfg.max_leaves) {
            if (can_batch_two) {
              eval_nodes_batch(&l_st, &r_st, &cur);
            } else {
              eval_nodes_batch(&l_st, nullptr, nullptr);
              eval_nodes_batch(&r_st, nullptr, nullptr);
            }
          }
          // Release parent's saved histograms immediately.
          std::vector<int64_t>().swap(cur.saved_num_hist);
          std::vector<int64_t>().swap(cur.saved_tok_hist);

          open_leaves.push_back(std::move(l_st));
          open_leaves.push_back(std::move(r_st));
        }

        if (cfg.boosting_type == static_cast<int32_t>(CatSetBoostingType::kGBDT)) {
          OMP_INIT_EX();
          #pragma omp parallel for schedule(static) num_threads(n_threads)
          for (int64_t i = 0; i < nrow; ++i) {
            OMP_LOOP_EX_BEGIN();
            const float* num_row = (num_num > 0)
                                       ? (num_data + static_cast<size_t>(i) * static_cast<size_t>(num_num))
                                       : nullptr;
            const double delta = TraverseTreeSingleRow(tree, num_row, num_num, dedup_views.data(), i);
            raw_preds[static_cast<size_t>(i) * static_cast<size_t>(n_out) + static_cast<size_t>(cls)] += delta;
            OMP_LOOP_EX_END();
          }
          OMP_THROW_EX();
        }

        model->num_leaves_total += num_leaves;
        model->trees.push_back(std::move(tree));
      }
    }
  }

  // Normalize feature importances to sum to 1.0 (matching CPU and CUDA).
  double imp_sum = 0.0;
  for (double v : model->feature_importances) imp_sum += v;
  if (imp_sum > 0.0) {
    for (double& v : model->feature_importances) v /= imp_sum;
  }
}

void PredictCatSetForestMetal(const CatSetForestModel& model,
                              const float* num_data_row_major,
                              int64_t nrow,
                              const CatSetColumnView* set_columns,
                              int32_t raw_score,
                              int32_t num_threads,
                              double* out_preds) {
  if (nrow <= 0) return;
  const int32_t n_out = (model.config.objective == static_cast<int32_t>(CatSetObjective::kMulticlass))
                            ? model.config.num_class
                            : 1;

  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("PredictCatSetForestMetal: Metal device is not available.");
  }

  // Pack all trees and bitset masks.
  std::vector<MetalCSTreeMeta> tmeta(model.trees.size());
  std::vector<MetalCSPredNode> all_nodes;
  std::vector<uint64_t> all_masks;
  for (size_t ti = 0; ti < model.trees.size(); ++ti) {
    const auto& tr = model.trees[ti];
    tmeta[ti].node_offset = static_cast<uint32_t>(all_nodes.size());
    tmeta[ti].mask_offset = static_cast<uint32_t>(all_masks.size());
    tmeta[ti].class_idx = static_cast<uint32_t>(tr.class_idx);
    tmeta[ti].pad0 = 0u;
    for (const auto& cur : tr.nodes) {
      MetalCSPredNode out_node{};
      out_node.left_child = cur.left_child;
      out_node.right_child = cur.right_child;
      out_node.feature_idx = cur.feature_idx;
      out_node.mask_word_offset = cur.mask_word_offset;
      out_node.mask_word_count = cur.mask_word_count;
      out_node.split_type = static_cast<uint32_t>(cur.split_type);
      out_node.default_left = static_cast<uint32_t>(cur.default_left);
      // FloatThresholdBelow for exact float32 <= double threshold comparison.
      float tf = static_cast<float>(cur.threshold);
      if (std::isfinite(cur.threshold) && static_cast<double>(tf) > cur.threshold) {
        tf = std::nextafter(tf, -std::numeric_limits<float>::infinity());
      }
      out_node.threshold = tf;
      SplitDoubleToF2CS(cur.value, &out_node.val_hi, &out_node.val_lo);
      all_nodes.push_back(out_node);
    }
    all_masks.insert(all_masks.end(), tr.mask_words.begin(), tr.mask_words.end());
  }
  if (all_nodes.empty()) all_nodes.push_back(MetalCSPredNode{});
  if (all_masks.empty()) all_masks.push_back(0ULL);

  std::vector<float> base_f2(static_cast<size_t>(n_out) * 2, 0.0f);
  for (int32_t k = 0; k < n_out; ++k) {
    const double bs = (k < static_cast<int32_t>(model.base_scores.size())) ? model.base_scores[static_cast<size_t>(k)] : 0.0;
    SplitDoubleToF2CS(bs, &base_f2[2 * k], &base_f2[2 * k + 1]);
  }

  const int32_t num_set = model.num_set_features;
  const int32_t num_num = model.num_num_features;
  std::vector<uint64_t> tok_bases(static_cast<size_t>(std::max(1, num_set)), 0);
  uint64_t total_nnz = 0;
  for (int32_t sf = 0; sf < num_set; ++sf) {
    tok_bases[static_cast<size_t>(sf)] = total_nnz;
    total_nnz += static_cast<uint64_t>(set_columns[sf].offsets[nrow]);
  }

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    const char* fn_name = (n_out <= 32) ? "catset_predict_metal" : "catset_predict_metal_wide";
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("catset_metal_v2", kCatSetMetalShaderSource, fn_name);

    // Flatten CSR directly into Shared MTLBuffers (avoids double host allocation + copy).
    const size_t offs_bytes = static_cast<size_t>(std::max(1, num_set)) * static_cast<size_t>(nrow + 1) * sizeof(int64_t);
    const size_t toks_bytes = static_cast<size_t>(std::max<uint64_t>(1, total_nnz)) * sizeof(int32_t);
    id<MTLBuffer> offs_buf = [dev newBufferWithLength:offs_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> toks_buf = [dev newBufferWithLength:toks_bytes options:MTLResourceStorageModeShared];
    if (offs_buf == nil || toks_buf == nil) {
      Log::Fatal("PredictCatSetForestMetal: failed to allocate Metal CSR buffers.");
    }
    if (num_set == 0) {
      std::memset([offs_buf contents], 0, offs_bytes);
      std::memset([toks_buf contents], 0, toks_bytes);
    } else {
      auto* offs_dst = reinterpret_cast<int64_t*>([offs_buf contents]);
      auto* toks_dst = reinterpret_cast<int32_t*>([toks_buf contents]);
      for (int32_t sf = 0; sf < num_set; ++sf) {
        std::memcpy(offs_dst + static_cast<size_t>(sf) * static_cast<size_t>(nrow + 1),
                    set_columns[sf].offsets, static_cast<size_t>(nrow + 1) * sizeof(int64_t));
        const int64_t nnz = set_columns[sf].offsets[nrow];
        if (nnz > 0) {
          std::memcpy(toks_dst + tok_bases[static_cast<size_t>(sf)],
                      set_columns[sf].tokens, static_cast<size_t>(nnz) * sizeof(int32_t));
        }
      }
    }

    id<MTLBuffer> bases_buf = [dev newBufferWithBytes:tok_bases.data()
                                               length:tok_bases.size() * sizeof(uint64_t)
                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> tmeta_buf = tmeta.empty()
                                  ? [dev newBufferWithLength:sizeof(MetalCSTreeMeta) options:MTLResourceStorageModeShared]
                                  : [dev newBufferWithBytes:tmeta.data()
                                                     length:tmeta.size() * sizeof(MetalCSTreeMeta)
                                                    options:MTLResourceStorageModeShared];
    id<MTLBuffer> nodes_buf = [dev newBufferWithBytes:all_nodes.data()
                                               length:all_nodes.size() * sizeof(MetalCSPredNode)
                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> masks_buf = [dev newBufferWithBytes:all_masks.data()
                                               length:all_masks.size() * sizeof(uint64_t)
                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> bs_buf = [dev newBufferWithBytes:base_f2.data()
                                            length:base_f2.size() * sizeof(float)
                                           options:MTLResourceStorageModeShared];

    const size_t max_chunk_bytes = std::min<size_t>(128ULL << 20, ctx.MaxBufferLength() / 4);
    const size_t out_row_bytes = static_cast<size_t>(n_out) * 2 * sizeof(float);
    const size_t in_row_bytes = static_cast<size_t>(num_num) * sizeof(float);
    const int64_t max_chunk_rows = std::max<int64_t>(
        1, std::min<int64_t>(
               static_cast<int64_t>(std::numeric_limits<uint32_t>::max() / 2),
               static_cast<int64_t>(max_chunk_bytes / std::max<size_t>(4, out_row_bytes + in_row_bytes))));

    const int64_t first_chunk = std::min<int64_t>(max_chunk_rows, nrow);
    id<MTLBuffer> out_buf = [dev newBufferWithLength:static_cast<size_t>(first_chunk) * out_row_bytes
                                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> dummy_num_buf = nil;
    if (num_num == 0) {
      float dummy_f = 0.0f;
      dummy_num_buf = [dev newBufferWithBytes:&dummy_f length:sizeof(float) options:MTLResourceStorageModeShared];
    }
    if (bases_buf == nil || tmeta_buf == nil || nodes_buf == nil || masks_buf == nil ||
        bs_buf == nil || out_buf == nil || (num_num == 0 && dummy_num_buf == nil)) {
      Log::Fatal("PredictCatSetForestMetal: failed to allocate Metal prediction buffers.");
    }

    for (int64_t start = 0; start < nrow; start += max_chunk_rows) {
      const int64_t chunk = std::min<int64_t>(max_chunk_rows, nrow - start);
      id<MTLBuffer> num_buf = dummy_num_buf;
      NSUInteger num_off = 0;
      if (num_num > 0) {
        const float* num_ptr = num_data_row_major + static_cast<size_t>(start) * static_cast<size_t>(num_num);
        const size_t num_bytes = static_cast<size_t>(chunk) * static_cast<size_t>(num_num) * sizeof(float);
        num_buf = TryWrapReadOnlyNoCopyCS(dev, num_ptr, num_bytes, &num_off);
        if (num_buf == nil) {
          num_buf = [dev newBufferWithBytes:num_ptr length:num_bytes options:MTLResourceStorageModeShared];
        }
        if (num_buf == nil) {
          Log::Fatal("PredictCatSetForestMetal: failed to allocate Metal numerical input buffer.");
        }
      }

      MetalCSPredParams pp{static_cast<uint32_t>(chunk), static_cast<uint32_t>(num_num),
                           static_cast<uint32_t>(num_set), static_cast<uint32_t>(model.trees.size()),
                           static_cast<uint32_t>(n_out), static_cast<uint32_t>(start),
                           static_cast<uint32_t>(nrow), 0u};

      id<MTLCommandBuffer> cmd = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:num_buf offset:num_off atIndex:0];
      [enc setBuffer:offs_buf offset:0 atIndex:1];
      [enc setBuffer:toks_buf offset:0 atIndex:2];
      [enc setBuffer:bases_buf offset:0 atIndex:3];
      [enc setBuffer:tmeta_buf offset:0 atIndex:4];
      [enc setBuffer:nodes_buf offset:0 atIndex:5];
      [enc setBuffer:masks_buf offset:0 atIndex:6];
      [enc setBuffer:bs_buf offset:0 atIndex:7];
      [enc setBuffer:out_buf offset:0 atIndex:8];
      [enc setBytes:&pp length:sizeof(pp) atIndex:9];
      const NSUInteger num_tg = (static_cast<NSUInteger>(chunk) + 255u) / 256u;
      [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      CheckCSCmd(cmd, "PredictCatSetForestMetal");

      const auto* raw = reinterpret_cast<const float*>([out_buf contents]);
      double* dst = out_preds + static_cast<size_t>(start) * static_cast<size_t>(n_out);
      const size_t total = static_cast<size_t>(chunk) * static_cast<size_t>(n_out);
      const int n_threads = std::max(1, (num_threads > 0) ? num_threads : OMP_NUM_THREADS());
      (void)n_threads;
      if (total >= 32768 && n_threads > 1) {
        OMP_INIT_EX();
        #pragma omp parallel for schedule(static) num_threads(n_threads)
        for (int64_t i = 0; i < static_cast<int64_t>(total); ++i) {
          OMP_LOOP_EX_BEGIN();
          dst[i] = static_cast<double>(raw[2 * i]) + static_cast<double>(raw[2 * i + 1]);
          OMP_LOOP_EX_END();
        }
        OMP_THROW_EX();
      } else {
        for (size_t i = 0; i < total; ++i) {
          dst[i] = static_cast<double>(raw[2 * i]) + static_cast<double>(raw[2 * i + 1]);
        }
      }
    }
  }

  FinalizePredictionsInPlace(model, nrow, raw_score, out_preds);
}

}  // namespace Falcata

#endif  // USE_METAL
