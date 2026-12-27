/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/survival_forest.h>

#ifdef USE_METAL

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
#include "../survival_split_math.hpp"

namespace Falcata {

namespace {

struct alignas(16) MetalSFLogRankJob {
  uint32_t row_start;
  uint32_t row_end;
  uint32_t tg_start;
  uint32_t tg_end;
  int32_t feat;
  int32_t nbins;
  float node_w_total;
  float node_ev_total;
};
static_assert(sizeof(MetalSFLogRankJob) == 32, "MetalSFLogRankJob must be 32 bytes");

struct alignas(16) MetalSFScoreJob {
  uint32_t row_start;
  uint32_t row_end;
  uint32_t m_offset;
  int32_t feat;
  int32_t nbins;
  float node_w_total;
  float node_ev_total;
  float parent_var_m;
  float m_abs_scale;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(MetalSFScoreJob) == 48, "MetalSFScoreJob must be 48 bytes");

struct alignas(16) MetalSFSplitOut {
  float score;
  int32_t feat;
  int32_t bin;
  uint32_t def_left;
};
static_assert(sizeof(MetalSFSplitOut) == 16, "MetalSFSplitOut must be 16 bytes");

struct alignas(16) MetalSFFitParams {
  uint32_t nrow;
  uint32_t num_jobs;
  int32_t criterion;
  float min_samples_leaf;
  float min_events_leaf;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(MetalSFFitParams) == 32, "MetalSFFitParams must be 32 bytes");

struct alignas(16) MetalSFPredNode {
  int32_t feature;
  int32_t left;
  int32_t right;
  int32_t leaf_id;
  float threshold;
  uint32_t default_left;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(MetalSFPredNode) == 32, "MetalSFPredNode must be 32 bytes");

struct alignas(16) MetalSFPredParams {
  uint32_t nrow;
  uint32_t ncol;
  uint32_t num_trees;
  uint32_t num_times;
};
static_assert(sizeof(MetalSFPredParams) == 16, "MetalSFPredParams must be 16 bytes");

static const char* const kSFMetalShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant float kSFEps = 1e-12f;
constant float kSFMinLeafRelSlack = 1e-6f;
constant float kSFNullNumRelTol = 1e-6f;

struct MetalSFLogRankJob {
  uint row_start;
  uint row_end;
  uint tg_start;
  uint tg_end;
  int feat;
  int nbins;
  float node_w_total;
  float node_ev_total;
};

struct MetalSFScoreJob {
  uint row_start;
  uint row_end;
  uint m_offset;
  int feat;
  int nbins;
  float node_w_total;
  float node_ev_total;
  float parent_var_m;
  float m_abs_scale;
  uint pad0;
  uint pad1;
  uint pad2;
};

struct MetalSFSplitOut {
  float score;
  int feat;
  int bin;
  uint def_left;
};

struct MetalSFFitParams {
  uint nrow;
  uint num_jobs;
  int criterion;
  float min_samples_leaf;
  float min_events_leaf;
  uint pad0;
  uint pad1;
  uint pad2;
};

struct MetalSFPredNode {
  int feature;
  int left;
  int right;
  int leaf_id;
  float threshold;
  uint default_left;
  uint pad0;
  uint pad1;
};

struct MetalSFPredParams {
  uint nrow;
  uint ncol;
  uint num_trees;
  uint num_times;
};

inline bool meets_min_bound(float val, float min_req) {
  if (min_req <= 0.0f) return true;
  return val >= min_req * (1.0f - kSFMinLeafRelSlack);
}

inline float finalize_logrank(float U, float V, float u_scale,
                              float w_left, float w_right,
                              float ev_left, float ev_right,
                              float min_s, float min_e) {
  if (!meets_min_bound(w_left, min_s) || !meets_min_bound(w_right, min_s) ||
      !meets_min_bound(ev_left, min_e) || !meets_min_bound(ev_right, min_e)) {
    return -1.0f;
  }
  if (!(V > kSFEps) || !isfinite(U) || !isfinite(V)) return -1.0f;
  float abs_u = fabs(U);
  float ref_s = max(u_scale, 1.0f);
  if (abs_u <= kSFNullNumRelTol * ref_s) return -1.0f;
  float z = abs_u / sqrt(V);
  return (isfinite(z) && z > kSFNullNumRelTol) ? z : -1.0f;
}

inline float finalize_logrank_score(float sum_m_left, float m_abs_scale,
                                    float w_left, float w_right,
                                    float w_total, float parent_var_m,
                                    float ev_left, float ev_right,
                                    float min_s, float min_e) {
  if (!meets_min_bound(w_left, min_s) || !meets_min_bound(w_right, min_s) ||
      !meets_min_bound(ev_left, min_e) || !meets_min_bound(ev_right, min_e)) {
    return -1.0f;
  }
  if (!(w_total > kSFEps) || !(parent_var_m > kSFEps)) return -1.0f;
  float abs_u = fabs(sum_m_left);
  float ref_s = max(m_abs_scale, 1.0f);
  if (abs_u <= kSFNullNumRelTol * ref_s) return -1.0f;
  float v = (w_left * w_right / w_total) * parent_var_m;
  if (!(v > kSFEps) || !isfinite(sum_m_left) || !isfinite(v)) return -1.0f;
  float z = abs_u / sqrt(v);
  return (isfinite(z) && z > kSFNullNumRelTol) ? z : -1.0f;
}

inline void tg_atomic_add_f32(threadgroup atomic_uint* addr, float val) {
  if (val == 0.0f) return;
  uint expected = atomic_load_explicit(addr, memory_order_relaxed);
  while (!atomic_compare_exchange_weak_explicit(
             addr, &expected, as_type<uint>(as_type<float>(expected) + val),
             memory_order_relaxed, memory_order_relaxed)) {}
}

// 256-thread inclusive prefix sum across 8 simdgroups of 32 threads.
inline float tg_inclusive_scan_256(float val, uint tid, threadgroup float* warp_sums) {
  uint lane = tid & 31u;
  uint warp = tid >> 5;
  float s = simd_prefix_inclusive_sum(val);
  if (lane == 31u) warp_sums[warp] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp == 0u) {
    float wv = (lane < 8u) ? warp_sums[lane] : 0.0f;
    float ws = simd_prefix_inclusive_sum(wv);
    if (lane < 8u) warp_sums[lane] = ws;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float add = (warp > 0u) ? warp_sums[warp - 1u] : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return s + add;
}

kernel void sf_score_logrank_metal(
    device const uchar* binned_cols [[buffer(0)]],
    device const float* row_weight [[buffer(1)]],
    device const uchar* row_event [[buffer(2)]],
    device const int2* struct_rows [[buffer(3)]],
    device const uint2* tg_ranges [[buffer(4)]],
    device const MetalSFLogRankJob* jobs [[buffer(5)]],
    device MetalSFSplitOut* out_splits [[buffer(6)]],
    constant MetalSFFitParams& p [[buffer(7)]],
    uint job_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  if (job_id >= p.num_jobs) return;
  MetalSFLogRankJob jb = jobs[job_id];
  const int nbins = jb.nbins;
  const int n_splits = nbins - 1;
  if (nbins < 2 || jb.row_end <= jb.row_start + 1u) {
    if (tid == 0u) {
      out_splits[job_id] = {-1.0f, -1, -1, 1u};
    }
    return;
  }

  device const uchar* col = binned_cols + ulong(jb.feat) * ulong(p.nrow);

  threadgroup atomic_uint tg_y_add[256];
  threadgroup atomic_uint tg_d_add[256];
  threadgroup atomic_uint tg_y_total;
  threadgroup atomic_uint tg_d_cur;
  threadgroup atomic_uint tg_n_total;
  threadgroup atomic_uint tg_has_nan;
  threadgroup float warp_buf[8];

  if (tid == 0u) {
    atomic_store_explicit(&tg_y_total, 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_n_total, 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_has_nan, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Quick parallel check for NaNs in this node's rows.
  for (uint i = jb.row_start + tid; i < jb.row_end; i += 256u) {
    int r = struct_rows[i].x;
    if (col[r] == 255u) {
      atomic_store_explicit(&tg_has_nan, 1u, memory_order_relaxed);
      break;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool has_nan = (atomic_load_explicit(&tg_has_nan, memory_order_relaxed) != 0u);

  // Per-bin persistent accumulators in registers (thread tid owns bin tid; bin 255 = NaN).
  float bin_Y = 0.0f;
  float bin_ev_tot = 0.0f;
  float U_dr = 0.0f, V_dr = 0.0f, S_dr = 0.0f;
  float U_dl = 0.0f, V_dl = 0.0f, S_dl = 0.0f;
  float Y_nan_run = 0.0f;
  float ev_nan_tot = 0.0f;

  for (uint g = jb.tg_start; g < jb.tg_end; ++g) {
    uint2 rng = tg_ranges[g];
    atomic_store_explicit(&tg_y_add[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_d_add[tid], 0u, memory_order_relaxed);
    if (tid == 0u) {
      atomic_store_explicit(&tg_d_cur, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_y_tot = 0.0f;
    float local_d_cur = 0.0f;
    uint local_n_tot = 0u;
    for (uint i = rng.x + tid; i < rng.y; i += 256u) {
      int2 rm = struct_rows[i];
      float w = row_weight[rm.x] * float(rm.y);
      uchar ev = row_event[rm.x];
      uint bin = uint(col[rm.x]);
      local_y_tot += w;
      local_n_tot += uint(rm.y);
      tg_atomic_add_f32(&tg_y_add[bin], w);
      if (ev != 0u) {
        local_d_cur += w;
        tg_atomic_add_f32(&tg_d_add[bin], w);
      }
    }
    if (local_y_tot != 0.0f) tg_atomic_add_f32(&tg_y_total, local_y_tot);
    if (local_d_cur != 0.0f) tg_atomic_add_f32(&tg_d_cur, local_d_cur);
    if (local_n_tot != 0u) atomic_fetch_add_explicit(&tg_n_total, local_n_tot, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float dy = as_type<float>(atomic_load_explicit(&tg_y_add[tid], memory_order_relaxed));
    float dd = as_type<float>(atomic_load_explicit(&tg_d_add[tid], memory_order_relaxed));
    bin_Y += dy;
    bin_ev_tot += dd;

    float d_nan_cur = as_type<float>(atomic_load_explicit(&tg_d_add[255u], memory_order_relaxed));
    Y_nan_run += as_type<float>(atomic_load_explicit(&tg_y_add[255u], memory_order_relaxed));
    ev_nan_tot += d_nan_cur;

    float d_cur = as_type<float>(atomic_load_explicit(&tg_d_cur, memory_order_relaxed));
    if (d_cur > 0.0f) {
      float Y_total = as_type<float>(atomic_load_explicit(&tg_y_total, memory_order_relaxed));
      int n_total = int(atomic_load_explicit(&tg_n_total, memory_order_relaxed));
      float fpc = 0.0f;
      if (n_total >= 2 && Y_total > d_cur && Y_total > kSFEps) {
        float w_avg = Y_total / float(n_total);
        float denom = Y_total - w_avg;
        if (denom > kSFEps) {
          float f = (Y_total - d_cur) / denom;
          fpc = (f > 0.0f) ? f : 0.0f;
        }
      }
      if (fpc > 0.0f) {
        float val_y = (int(tid) < n_splits) ? bin_Y : 0.0f;
        float val_d = (int(tid) < n_splits) ? dd : 0.0f;
        float pref_Y = tg_inclusive_scan_256(val_y, tid, warp_buf);
        float pref_d = tg_inclusive_scan_256(val_d, tid, warp_buf);
        if (int(tid) < n_splits) {
          float tw = (p.criterion == 2) ? (Y_total / jb.node_w_total) : 1.0f;
          float tw2 = tw * tw;
          float inv_Y = 1.0f / Y_total;
          float pr = pref_Y * inv_Y;
          float exp_d = pr * d_cur;
          U_dr += tw * (pref_d - exp_d);
          S_dr += tw * (pref_d + exp_d);
          V_dr += tw2 * pr * (1.0f - pr) * fpc * d_cur;
          if (has_nan) {
            float pr_l = (pref_Y + Y_nan_run) * inv_Y;
            float d_l = pref_d + d_nan_cur;
            float exp_dl = pr_l * d_cur;
            U_dl += tw * (d_l - exp_dl);
            S_dl += tw * (d_l + exp_dl);
            V_dl += tw2 * pr_l * (1.0f - pr_l) * fpc * d_cur;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  float pref_w = tg_inclusive_scan_256((int(tid) < n_splits) ? bin_Y : 0.0f, tid, warp_buf);
  float pref_ev = tg_inclusive_scan_256((int(tid) < n_splits) ? bin_ev_tot : 0.0f, tid, warp_buf);

  float best_sc = -1.0f;
  int best_bin = -1;
  uint best_dl = 1u;
  if (int(tid) < n_splits) {
    float sc0 = finalize_logrank(U_dr, V_dr, S_dr,
                                 pref_w, jb.node_w_total - pref_w,
                                 pref_ev, jb.node_ev_total - pref_ev,
                                 p.min_samples_leaf, p.min_events_leaf);
    uint dl0 = has_nan ? 0u : 1u;
    if (sc0 > best_sc) {
      best_sc = sc0;
      best_bin = int(tid);
      best_dl = dl0;
    }
    if (has_nan) {
      float wl = pref_w + Y_nan_run;
      float el = pref_ev + ev_nan_tot;
      float sc1 = finalize_logrank(U_dl, V_dl, S_dl,
                                   wl, jb.node_w_total - wl,
                                   el, jb.node_ev_total - el,
                                   p.min_samples_leaf, p.min_events_leaf);
      if (sc1 > best_sc) {
        best_sc = sc1;
        best_bin = int(tid);
        best_dl = 1u;
      }
    }
  }

  threadgroup float red_sc[256];
  threadgroup int red_bin[256];
  threadgroup uint red_dl[256];
  red_sc[tid] = best_sc;
  red_bin[tid] = best_bin;
  red_dl[tid] = best_dl;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint off = 128u; off > 0u; off >>= 1) {
    if (tid < off) {
      float sa = red_sc[tid];
      float sb = red_sc[tid + off];
      bool b_wins = (sb > sa) ||
                    (sb > 0.0f && sb == sa &&
                     (red_bin[tid + off] < red_bin[tid] ||
                      (red_bin[tid + off] == red_bin[tid] && red_dl[tid + off] > red_dl[tid])));
      if (b_wins) {
        red_sc[tid] = sb;
        red_bin[tid] = red_bin[tid + off];
        red_dl[tid] = red_dl[tid + off];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    out_splits[job_id] = {red_sc[0], (red_sc[0] > 0.0f) ? jb.feat : -1, red_bin[0], red_dl[0]};
  }
}

kernel void sf_score_logrank_score_metal(
    device const uchar* binned_cols [[buffer(0)]],
    device const float* row_weight [[buffer(1)]],
    device const uchar* row_event [[buffer(2)]],
    device const int2* struct_rows [[buffer(3)]],
    device const float* row_m [[buffer(4)]],
    device const MetalSFScoreJob* jobs [[buffer(5)]],
    device MetalSFSplitOut* out_splits [[buffer(6)]],
    constant MetalSFFitParams& p [[buffer(7)]],
    uint job_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  if (job_id >= p.num_jobs) return;
  MetalSFScoreJob jb = jobs[job_id];
  const int nbins = jb.nbins;
  const int n_splits = nbins - 1;
  if (nbins < 2 || jb.row_end <= jb.row_start + 1u || !(jb.parent_var_m > kSFEps)) {
    if (tid == 0u) out_splits[job_id] = {-1.0f, -1, -1, 1u};
    return;
  }

  threadgroup atomic_uint tg_w[256];
  threadgroup atomic_uint tg_ev[256];
  threadgroup atomic_uint tg_wm[256];
  threadgroup atomic_uint tg_has_nan;
  threadgroup float warp_buf[8];

  atomic_store_explicit(&tg_w[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&tg_ev[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&tg_wm[tid], 0u, memory_order_relaxed);
  if (tid == 0u) atomic_store_explicit(&tg_has_nan, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const uchar* col = binned_cols + ulong(jb.feat) * ulong(p.nrow);
  const uint n_rows = jb.row_end - jb.row_start;
  for (uint local_i = tid; local_i < n_rows; local_i += 256u) {
    int2 rm = struct_rows[jb.row_start + local_i];
    float w = row_weight[rm.x] * float(rm.y);
    float ev = (row_event[rm.x] != 0u) ? w : 0.0f;
    float wm = w * row_m[jb.m_offset + local_i];
    uint bin = uint(col[rm.x]);
    if (bin == 255u) atomic_store_explicit(&tg_has_nan, 1u, memory_order_relaxed);
    tg_atomic_add_f32(&tg_w[bin], w);
    if (ev != 0.0f) tg_atomic_add_f32(&tg_ev[bin], ev);
    tg_atomic_add_f32(&tg_wm[bin], wm);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  bool has_nan = (atomic_load_explicit(&tg_has_nan, memory_order_relaxed) != 0u);
  float nan_w = as_type<float>(atomic_load_explicit(&tg_w[255u], memory_order_relaxed));
  float nan_ev = as_type<float>(atomic_load_explicit(&tg_ev[255u], memory_order_relaxed));
  float nan_wm = as_type<float>(atomic_load_explicit(&tg_wm[255u], memory_order_relaxed));

  float bw = (int(tid) < n_splits) ? as_type<float>(atomic_load_explicit(&tg_w[tid], memory_order_relaxed)) : 0.0f;
  float bev = (int(tid) < n_splits) ? as_type<float>(atomic_load_explicit(&tg_ev[tid], memory_order_relaxed)) : 0.0f;
  float bwm = (int(tid) < n_splits) ? as_type<float>(atomic_load_explicit(&tg_wm[tid], memory_order_relaxed)) : 0.0f;

  float pref_w = tg_inclusive_scan_256(bw, tid, warp_buf);
  float pref_ev = tg_inclusive_scan_256(bev, tid, warp_buf);
  float pref_wm = tg_inclusive_scan_256(bwm, tid, warp_buf);

  float best_sc = -1.0f;
  int best_bin = -1;
  uint best_dl = 1u;
  if (int(tid) < n_splits) {
    float sc0 = finalize_logrank_score(pref_wm, jb.m_abs_scale,
                                       pref_w, jb.node_w_total - pref_w,
                                       jb.node_w_total, jb.parent_var_m,
                                       pref_ev, jb.node_ev_total - pref_ev,
                                       p.min_samples_leaf, p.min_events_leaf);
    uint dl0 = has_nan ? 0u : 1u;
    if (sc0 > best_sc) {
      best_sc = sc0;
      best_bin = int(tid);
      best_dl = dl0;
    }
    if (has_nan) {
      float wl = pref_w + nan_w;
      float el = pref_ev + nan_ev;
      float wml = pref_wm + nan_wm;
      float sc1 = finalize_logrank_score(wml, jb.m_abs_scale,
                                         wl, jb.node_w_total - wl,
                                         jb.node_w_total, jb.parent_var_m,
                                         el, jb.node_ev_total - el,
                                         p.min_samples_leaf, p.min_events_leaf);
      if (sc1 > best_sc) {
        best_sc = sc1;
        best_bin = int(tid);
        best_dl = 1u;
      }
    }
  }

  threadgroup float red_sc[256];
  threadgroup int red_bin[256];
  threadgroup uint red_dl[256];
  red_sc[tid] = best_sc;
  red_bin[tid] = best_bin;
  red_dl[tid] = best_dl;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint off = 128u; off > 0u; off >>= 1) {
    if (tid < off) {
      float sa = red_sc[tid];
      float sb = red_sc[tid + off];
      bool b_wins = (sb > sa) ||
                    (sb > 0.0f && sb == sa &&
                     (red_bin[tid + off] < red_bin[tid] ||
                      (red_bin[tid + off] == red_bin[tid] && red_dl[tid + off] > red_dl[tid])));
      if (b_wins) {
        red_sc[tid] = sb;
        red_bin[tid] = red_bin[tid + off];
        red_dl[tid] = red_dl[tid + off];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    out_splits[job_id] = {red_sc[0], (red_sc[0] > 0.0f) ? jb.feat : -1, red_bin[0], red_dl[0]};
  }
}

inline float2 sf_two_sum(float a, float b) {
  float s = a + b;
  float bb = s - a;
  return float2(s, (a - (s - bb)) + (b - bb));
}

inline float2 sf_df_add(float2 a, float2 b) {
  float2 s = sf_two_sum(a.x, b.x);
  s.y += a.y + b.y;
  float hi = s.x + s.y;
  return float2(hi, s.y - (hi - s.x));
}

kernel void sf_predict_risk_metal(
    device const float* data [[buffer(0)]],
    device const int* tree_offsets [[buffer(1)]],
    device const MetalSFPredNode* nodes [[buffer(2)]],
    device const float2* leaf_mort [[buffer(3)]],
    device float2* out_sum [[buffer(4)]],
    constant MetalSFPredParams& p [[buffer(5)]],
    uint r [[thread_position_in_grid]]) {
  if (r >= p.nrow) return;
  device const float* row = data + ulong(r) * ulong(p.ncol);
  float2 sum_r = float2(0.0f, 0.0f);
  for (uint t = 0u; t < p.num_trees; ++t) {
    int base = tree_offsets[t];
    int node = 0;
    while (true) {
      MetalSFPredNode cur_node = nodes[base + node];
      if (cur_node.feature < 0) {
        sum_r = sf_df_add(sum_r, leaf_mort[cur_node.leaf_id]);
        break;
      }
      float v = row[cur_node.feature];
      bool go_left = isnan(v) ? (cur_node.default_left != 0u) : (v <= cur_node.threshold);
      node = go_left ? cur_node.left : cur_node.right;
    }
  }
  out_sum[r] = sum_r;
}

kernel void sf_predict_curve_metal(
    device const float* data [[buffer(0)]],
    device const int* tree_offsets [[buffer(1)]],
    device const MetalSFPredNode* nodes [[buffer(2)]],
    device const float* leaf_table [[buffer(3)]],
    device float* out_curve [[buffer(4)]],
    constant MetalSFPredParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint m = gid.x;
  uint r = gid.y;
  if (r >= p.nrow || m >= p.num_times) return;
  device const float* row = data + ulong(r) * ulong(p.ncol);
  float sum_v = 0.0f;
  const ulong M = ulong(p.num_times);
  for (uint t = 0u; t < p.num_trees; ++t) {
    int base = tree_offsets[t];
    int node = 0;
    while (true) {
      MetalSFPredNode cur_node = nodes[base + node];
      if (cur_node.feature < 0) {
        sum_v += leaf_table[ulong(cur_node.leaf_id) * M + ulong(m)];
        break;
      }
      float v = row[cur_node.feature];
      bool go_left = isnan(v) ? (cur_node.default_left != 0u) : (v <= cur_node.threshold);
      node = go_left ? cur_node.left : cur_node.right;
    }
  }
  out_curve[ulong(r) * M + ulong(m)] = sum_v / float(p.num_trees);
}
)MSL";

inline void SplitDoubleToF2SF(double d, float* hi, float* lo) {
  const float h = static_cast<float>(d);
  const float l = static_cast<float>(d - static_cast<double>(h));
  *hi = h;
  *lo = l;
}

inline int32_t ResolveMtrySF(int32_t ncol, double colsample_fraction) {
  if (colsample_fraction <= 0.0) {
    const int32_t sq = static_cast<int32_t>(std::ceil(std::sqrt(static_cast<double>(ncol))));
    return std::max<int32_t>(1, std::min<int32_t>(ncol, sq));
  }
  const int32_t m = static_cast<int32_t>(std::ceil(colsample_fraction * static_cast<double>(ncol)));
  return std::max<int32_t>(1, std::min<int32_t>(ncol, m));
}

void SampleNodeFeaturesSF(uint32_t key_lo,
                          uint32_t key_hi,
                          int32_t tree_id,
                          int32_t node_id,
                          int32_t ncol,
                          int32_t mtry,
                          std::vector<int32_t>* out) {
  out->resize(static_cast<size_t>(mtry));
  if (mtry >= ncol) {
    std::iota(out->begin(), out->end(), 0);
    return;
  }
  std::vector<std::pair<uint32_t, int32_t>> keyed(static_cast<size_t>(ncol));
  for (int32_t f = 0; f < ncol; ++f) {
    const uint32_t h = SurvivalMath::SFPhiloxU32(
        key_lo, key_hi, static_cast<uint32_t>(tree_id),
        static_cast<uint32_t>(node_id), static_cast<uint32_t>(f),
        SurvivalMath::kDomainColSample);
    keyed[static_cast<size_t>(f)] = {h, f};
  }
  std::nth_element(keyed.begin(), keyed.begin() + mtry, keyed.end());
  for (int32_t i = 0; i < mtry; ++i) {
    (*out)[static_cast<size_t>(i)] = keyed[static_cast<size_t>(i)].second;
  }
  std::sort(out->begin(), out->end());
}

void ComputeNodeMartingaleSF(const SurvivalBinnedData& binned,
                             const SurvivalRowMult* rows,
                             int32_t n_rows,
                             double node_w_total,
                             std::vector<float>* out_m,
                             float* out_var_m,
                             float* out_abs_scale) {
  out_m->assign(static_cast<size_t>(n_rows), 0.0f);
  *out_var_m = 0.0f;
  *out_abs_scale = 0.0f;
  if (n_rows < 2 || !(node_w_total > SurvivalMath::kEps)) return;

  struct GStat {
    int32_t start, end;
    double Y_k, d_k;
  };
  std::vector<GStat> groups;
  groups.reserve(64);
  double Y_run = 0.0;
  int64_t n_tot = 0;
  int32_t i = 0;
  while (i < n_rows) {
    const int32_t tg = binned.time_group[static_cast<size_t>(rows[i].desc_row)];
    int32_t end = i;
    double d_k = 0.0;
    while (end < n_rows && binned.time_group[static_cast<size_t>(rows[end].desc_row)] == tg) {
      const int32_t r = rows[end].desc_row;
      const int32_t mult = rows[end].mult;
      const double w = binned.weight[static_cast<size_t>(r)] * static_cast<double>(mult);
      Y_run += w;
      n_tot += mult;
      if (binned.event[static_cast<size_t>(r)] != 0u) d_k += w;
      ++end;
    }
    groups.push_back({i, end, Y_run, d_k});
    i = end;
  }
  if (n_tot < 2) return;

  std::vector<double> m_d(static_cast<size_t>(n_rows), 0.0);
  double cum_H = 0.0;
  double sum_wm = 0.0;
  for (int32_t g = static_cast<int32_t>(groups.size()) - 1; g >= 0; --g) {
    const auto& gs = groups[static_cast<size_t>(g)];
    if (gs.d_k > 0.0 && gs.Y_k > SurvivalMath::kEps) cum_H += gs.d_k / gs.Y_k;
    for (int32_t pos = gs.start; pos < gs.end; ++pos) {
      const int32_t r = rows[pos].desc_row;
      const double ev = (binned.event[static_cast<size_t>(r)] != 0u) ? 1.0 : 0.0;
      const double m = ev - cum_H;
      m_d[static_cast<size_t>(pos)] = m;
      sum_wm += binned.weight[static_cast<size_t>(r)] * static_cast<double>(rows[pos].mult) * m;
    }
  }
  const double m_bar = sum_wm / node_w_total;
  double sum_wm2 = 0.0;
  double abs_scale = 0.0;
  for (int32_t pos = 0; pos < n_rows; ++pos) {
    const double mc = m_d[static_cast<size_t>(pos)] - m_bar;
    (*out_m)[static_cast<size_t>(pos)] = static_cast<float>(mc);
    const int32_t r = rows[pos].desc_row;
    const double w = binned.weight[static_cast<size_t>(r)] * static_cast<double>(rows[pos].mult);
    sum_wm2 += w * mc * mc;
    abs_scale += w * std::fabs(mc);
  }
  const double denom = node_w_total * (1.0 - 1.0 / static_cast<double>(n_tot));
  *out_var_m = static_cast<float>((denom > SurvivalMath::kEps) ? (sum_wm2 / denom) : 0.0);
  *out_abs_scale = static_cast<float>(abs_scale);
}

inline void CheckSFCmd(id<MTLCommandBuffer> cmd, const char* ctx) {
  if (cmd.status != MTLCommandBufferStatusCompleted) {
    const char* err_msg = (cmd.error != nil && cmd.error.localizedDescription != nil)
                              ? [cmd.error.localizedDescription UTF8String]
                              : "unknown Metal execution error";
    Log::Fatal("%s: Metal command buffer failed: %s", ctx, err_msg);
  }
}

}  // namespace

struct MetalDeviceSurvivalForest {
  id<MTLBuffer> tree_offsets_buf = nil;
  id<MTLBuffer> nodes_buf = nil;
  id<MTLBuffer> leaf_mort_buf = nil;
  id<MTLBuffer> leaf_chf_buf = nil;
  id<MTLBuffer> leaf_surv_buf = nil;
};

void MetalDeviceSurvivalForestDeleter::operator()(MetalDeviceSurvivalForest* ptr) const noexcept {
  delete ptr;
}

void UploadSurvivalForestMetal(const SurvivalForestModel& model) {
  std::lock_guard<std::mutex> lock(model.sync_mutex);
  if (model.metal_forest != nullptr) return;
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("SurvivalForest Metal backend requested, but no Metal GPU device is available.");
  }
  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    auto mf = std::unique_ptr<MetalDeviceSurvivalForest, MetalDeviceSurvivalForestDeleter>(
        new MetalDeviceSurvivalForest());

    const size_t n_nodes = model.node_feature.size();
    const size_t n_leaves = model.leaf_mortality.size();
    mf->tree_offsets_buf = [dev newBufferWithBytes:model.tree_node_offsets.data()
                                            length:model.tree_node_offsets.size() * sizeof(int32_t)
                                           options:MTLResourceStorageModeShared];
    mf->nodes_buf = [dev newBufferWithLength:std::max<size_t>(1, n_nodes) * sizeof(MetalSFPredNode)
                                     options:MTLResourceStorageModeShared];
    auto* ndst = reinterpret_cast<MetalSFPredNode*>([mf->nodes_buf contents]);
    for (size_t i = 0; i < n_nodes; ++i) {
      ndst[i].feature = model.node_feature[i];
      ndst[i].left = model.node_left[i];
      ndst[i].right = model.node_right[i];
      ndst[i].leaf_id = model.node_leaf_id[i];
      ndst[i].threshold = model.node_threshold[i];
      ndst[i].default_left = static_cast<uint32_t>(model.node_default_left[i]);
      ndst[i].pad0 = 0u;
      ndst[i].pad1 = 0u;
    }

    mf->leaf_mort_buf = [dev newBufferWithLength:std::max<size_t>(1, n_leaves) * 2 * sizeof(float)
                                         options:MTLResourceStorageModeShared];
    auto* mdst = reinterpret_cast<float*>([mf->leaf_mort_buf contents]);
    for (size_t i = 0; i < n_leaves; ++i) {
      SplitDoubleToF2SF(model.leaf_mortality[i], &mdst[2 * i], &mdst[2 * i + 1]);
    }
    mf->leaf_chf_buf = [dev newBufferWithBytes:model.leaf_chf.data()
                                        length:std::max<size_t>(4, model.leaf_chf.size() * sizeof(float))
                                       options:MTLResourceStorageModeShared];
    mf->leaf_surv_buf = [dev newBufferWithBytes:model.leaf_surv.data()
                                         length:std::max<size_t>(4, model.leaf_surv.size() * sizeof(float))
                                        options:MTLResourceStorageModeShared];
    model.metal_forest = std::move(mf);
  }
}

void FitSurvivalForestMetal(const SurvivalBinnedData& binned,
                            const SurvivalForestConfig& cfg,
                            int32_t num_threads,
                            SurvivalForestModel* model,
                            std::vector<int32_t>* out_tree_attempts) {
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("FitSurvivalForestMetal: Metal device is not available.");
  }

  const int32_t T = cfg.num_trees;
  const int32_t nrow = binned.nrow;
  const int32_t ncol = binned.ncol;
  const int32_t mtry = ResolveMtrySF(ncol, cfg.colsample_fraction);
  const uint32_t key_lo = static_cast<uint32_t>(cfg.seed & 0xFFFFFFFFULL);
  const uint32_t key_hi = static_cast<uint32_t>(cfg.seed >> 32);
  const double min_samples_leaf = static_cast<double>(cfg.min_samples_leaf);
  const double min_events_leaf = static_cast<double>(cfg.min_events_leaf);
  (void)num_threads;

  struct ActiveNode {
    int32_t node_id;
    int32_t start;
    int32_t end;
    double w_total;
    double ev_total;
  };
  struct TreeState {
    std::vector<SurvivalRowMult> struct_rows;
    std::vector<SurvivalRowMult> est_rows;
    std::vector<SurvivalRowMult> next_rows;
    std::vector<int32_t> node_feature;
    std::vector<int32_t> node_left;
    std::vector<int32_t> node_right;
    std::vector<float> node_threshold;
    std::vector<uint8_t> node_default_left;
    std::vector<int32_t> node_split_bin;
    std::vector<int32_t> node_leaf_local_id;
    std::vector<ActiveNode> cur_level;
    std::vector<double> feat_imp;
    std::vector<float> leaf_chf;
    std::vector<float> leaf_surv;
    std::vector<double> leaf_mortality;
    int32_t num_leaves = 1;
    int32_t sample_attempt = 0;

    int32_t AddLeaf() {
      const int32_t id = static_cast<int32_t>(node_feature.size());
      node_feature.push_back(-1);
      node_left.push_back(-1);
      node_right.push_back(-1);
      node_threshold.push_back(0.0f);
      node_default_left.push_back(1u);
      node_split_bin.push_back(-1);
      return id;
    }
  };

  std::vector<TreeState> trees(static_cast<size_t>(T));
  {
    OMP_INIT_EX();
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int32_t t = 0; t < T; ++t) {
      OMP_LOOP_EX_BEGIN();
      auto& ts = trees[static_cast<size_t>(t)];
      SampleTreeRowsDeterministic(binned, cfg, t, &ts.struct_rows, &ts.est_rows,
                                  nullptr, &ts.sample_attempt);
      ts.next_rows.resize(ts.struct_rows.size());
      ts.feat_imp.assign(static_cast<size_t>(ncol), 0.0);
      double rw = 0.0, rev = 0.0;
      for (const auto& rm : ts.struct_rows) {
        const double w = binned.weight[static_cast<size_t>(rm.desc_row)] * static_cast<double>(rm.mult);
        rw += w;
        if (binned.event[static_cast<size_t>(rm.desc_row)] != 0u) rev += w;
      }
      const int32_t root = ts.AddLeaf();
      ts.cur_level.push_back({root, 0, static_cast<int32_t>(ts.struct_rows.size()), rw, rev});
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    const bool use_score_crit = (cfg.criterion == kSurvivalCriterionLogRankScore);
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("survival_forest", kSFMetalShaderSource,
                                use_score_crit ? "sf_score_logrank_score_metal"
                                               : "sf_score_logrank_metal");

    std::vector<float> weight_f32(static_cast<size_t>(nrow));
    for (int32_t r = 0; r < nrow; ++r) weight_f32[static_cast<size_t>(r)] = static_cast<float>(binned.weight[static_cast<size_t>(r)]);

    id<MTLBuffer> bins_buf = [dev newBufferWithBytes:binned.binned_cols.data()
                                              length:std::max<size_t>(1, binned.binned_cols.size())
                                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> w_buf = [dev newBufferWithBytes:weight_f32.data()
                                           length:static_cast<size_t>(nrow) * sizeof(float)
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> ev_buf = [dev newBufferWithBytes:binned.event.data()
                                            length:std::max<size_t>(1, binned.event.size())
                                           options:MTLResourceStorageModeShared];

    std::vector<int32_t> sampled_feats;
    struct NodeJobRange {
      int32_t tree_id;
      size_t active_idx;
      uint32_t job_begin;
      uint32_t job_end;
    };

    for (int32_t depth = 0; depth < cfg.max_depth; ++depth) {
      std::vector<SurvivalRowMult> flat_rows;
      std::vector<uint32_t> tg_ranges_flat;  // pairs (start, end)
      std::vector<float> flat_row_m;
      std::vector<MetalSFLogRankJob> lr_jobs;
      std::vector<MetalSFScoreJob> sc_jobs;
      std::vector<NodeJobRange> node_ranges;

      for (int32_t t = 0; t < T; ++t) {
        auto& ts = trees[static_cast<size_t>(t)];
        if (ts.cur_level.empty() || ts.num_leaves >= cfg.max_leaves) continue;
        for (size_t a = 0; a < ts.cur_level.size(); ++a) {
          const auto& an = ts.cur_level[a];
          const int32_t n_rows = an.end - an.start;
          if (n_rows < 2 ||
              !SurvivalMath::MeetsMinBound(an.w_total, 2.0 * min_samples_leaf) ||
              !SurvivalMath::MeetsMinBound(an.ev_total, 2.0 * min_events_leaf)) {
            continue;
          }
          if (flat_rows.size() + static_cast<size_t>(n_rows) >
              static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            Log::Fatal("FitSurvivalForestMetal: active row batch exceeds uint32 capacity.");
          }
          const uint32_t base_row = static_cast<uint32_t>(flat_rows.size());
          flat_rows.insert(flat_rows.end(),
                           ts.struct_rows.begin() + an.start,
                           ts.struct_rows.begin() + an.end);
          const uint32_t end_row = static_cast<uint32_t>(flat_rows.size());

          SampleNodeFeaturesSF(key_lo, key_hi, t, an.node_id, ncol, mtry, &sampled_feats);

          if (use_score_crit) {
            std::vector<float> node_m;
            float var_m = 0.0f, abs_scale = 0.0f;
            ComputeNodeMartingaleSF(binned, ts.struct_rows.data() + an.start, n_rows,
                                    an.w_total, &node_m, &var_m, &abs_scale);
            if (!(var_m > SurvivalMath::kEps)) continue;
            const uint32_t m_off = static_cast<uint32_t>(flat_row_m.size());
            flat_row_m.insert(flat_row_m.end(), node_m.begin(), node_m.end());

            const uint32_t jb = static_cast<uint32_t>(sc_jobs.size());
            for (int32_t f : sampled_feats) {
              MetalSFScoreJob job{};
              job.row_start = base_row;
              job.row_end = end_row;
              job.m_offset = m_off;
              job.feat = f;
              job.nbins = binned.feat_bin_counts[static_cast<size_t>(f)];
              job.node_w_total = static_cast<float>(an.w_total);
              job.node_ev_total = static_cast<float>(an.ev_total);
              job.parent_var_m = var_m;
              job.m_abs_scale = abs_scale;
              sc_jobs.push_back(job);
            }
            node_ranges.push_back({t, a, jb, static_cast<uint32_t>(sc_jobs.size())});
          } else {
            const uint32_t tg_beg = static_cast<uint32_t>(tg_ranges_flat.size() / 2);
            int32_t idx = 0;
            while (idx < n_rows) {
              const int32_t tg = binned.time_group[static_cast<size_t>(ts.struct_rows[static_cast<size_t>(an.start + idx)].desc_row)];
              int32_t e = idx + 1;
              while (e < n_rows &&
                     binned.time_group[static_cast<size_t>(ts.struct_rows[static_cast<size_t>(an.start + e)].desc_row)] == tg) {
                ++e;
              }
              tg_ranges_flat.push_back(base_row + static_cast<uint32_t>(idx));
              tg_ranges_flat.push_back(base_row + static_cast<uint32_t>(e));
              idx = e;
            }
            const uint32_t tg_end = static_cast<uint32_t>(tg_ranges_flat.size() / 2);

            const uint32_t jb = static_cast<uint32_t>(lr_jobs.size());
            for (int32_t f : sampled_feats) {
              MetalSFLogRankJob job{};
              job.row_start = base_row;
              job.row_end = end_row;
              job.tg_start = tg_beg;
              job.tg_end = tg_end;
              job.feat = f;
              job.nbins = binned.feat_bin_counts[static_cast<size_t>(f)];
              job.node_w_total = static_cast<float>(an.w_total);
              job.node_ev_total = static_cast<float>(an.ev_total);
              lr_jobs.push_back(job);
            }
            node_ranges.push_back({t, a, jb, static_cast<uint32_t>(lr_jobs.size())});
          }
        }
      }

      const uint32_t num_jobs = static_cast<uint32_t>(use_score_crit ? sc_jobs.size() : lr_jobs.size());
      if (num_jobs == 0) break;

      std::vector<MetalSFSplitOut> split_results(num_jobs);
      @autoreleasepool {
        id<MTLBuffer> rows_buf = [dev newBufferWithBytes:flat_rows.data()
                                                  length:flat_rows.size() * sizeof(SurvivalRowMult)
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> out_buf = [dev newBufferWithLength:num_jobs * sizeof(MetalSFSplitOut)
                                                 options:MTLResourceStorageModeShared];
        if (rows_buf == nil || out_buf == nil) {
          Log::Fatal("FitSurvivalForestMetal: failed to allocate Metal staging buffers.");
        }
        MetalSFFitParams fp{};
        fp.nrow = static_cast<uint32_t>(nrow);
        fp.num_jobs = num_jobs;
        fp.criterion = cfg.criterion;
        fp.min_samples_leaf = static_cast<float>(min_samples_leaf);
        fp.min_events_leaf = static_cast<float>(min_events_leaf);

        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bins_buf offset:0 atIndex:0];
        [enc setBuffer:w_buf offset:0 atIndex:1];
        [enc setBuffer:ev_buf offset:0 atIndex:2];
        [enc setBuffer:rows_buf offset:0 atIndex:3];
        if (use_score_crit) {
          id<MTLBuffer> m_buf = [dev newBufferWithBytes:flat_row_m.data()
                                                 length:std::max<size_t>(4, flat_row_m.size() * sizeof(float))
                                                options:MTLResourceStorageModeShared];
          id<MTLBuffer> jobs_buf = [dev newBufferWithBytes:sc_jobs.data()
                                                    length:sc_jobs.size() * sizeof(MetalSFScoreJob)
                                                   options:MTLResourceStorageModeShared];
          [enc setBuffer:m_buf offset:0 atIndex:4];
          [enc setBuffer:jobs_buf offset:0 atIndex:5];
        } else {
          id<MTLBuffer> tgr_buf = [dev newBufferWithBytes:tg_ranges_flat.data()
                                                   length:std::max<size_t>(8, tg_ranges_flat.size() * sizeof(uint32_t))
                                                  options:MTLResourceStorageModeShared];
          id<MTLBuffer> jobs_buf = [dev newBufferWithBytes:lr_jobs.data()
                                                    length:lr_jobs.size() * sizeof(MetalSFLogRankJob)
                                                   options:MTLResourceStorageModeShared];
          [enc setBuffer:tgr_buf offset:0 atIndex:4];
          [enc setBuffer:jobs_buf offset:0 atIndex:5];
        }
        [enc setBuffer:out_buf offset:0 atIndex:6];
        [enc setBytes:&fp length:sizeof(fp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(num_jobs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        CheckSFCmd(cmd, "FitSurvivalForestMetal");

        std::memcpy(split_results.data(), [out_buf contents], num_jobs * sizeof(MetalSFSplitOut));
      }

      // Reduce best feature per active node per tree.
      struct BestSplit {
        double score = -1.0;
        int32_t feat = -1;
        int32_t bin = -1;
        uint8_t def_left = 1u;
      };
      std::vector<std::vector<BestSplit>> tree_level_splits(static_cast<size_t>(T));
      for (int32_t t = 0; t < T; ++t) {
        tree_level_splits[static_cast<size_t>(t)].resize(trees[static_cast<size_t>(t)].cur_level.size());
      }
      for (const auto& nr : node_ranges) {
        BestSplit best;
        for (uint32_t j = nr.job_begin; j < nr.job_end; ++j) {
          const auto& sr = split_results[j];
          if (sr.feat >= 0 &&
              SurvivalMath::IsBetterSplit(static_cast<double>(sr.score), sr.feat, sr.bin,
                                          static_cast<uint8_t>(sr.def_left),
                                          best.score, best.feat, best.bin, best.def_left)) {
            best.score = static_cast<double>(sr.score);
            best.feat = sr.feat;
            best.bin = sr.bin;
            best.def_left = static_cast<uint8_t>(sr.def_left);
          }
        }
        tree_level_splits[static_cast<size_t>(nr.tree_id)][nr.active_idx] = best;
      }

      // Apply splits & partition rows in parallel across trees.
      OMP_INIT_EX();
      #pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
      for (int32_t t = 0; t < T; ++t) {
        OMP_LOOP_EX_BEGIN();
        auto& ts = trees[static_cast<size_t>(t)];
        const auto& splits = tree_level_splits[static_cast<size_t>(t)];
        std::vector<size_t> valid_idx;
        for (size_t a = 0; a < splits.size(); ++a) {
          if (splits[a].feat >= 0) valid_idx.push_back(a);
        }
        if (valid_idx.empty()) {
          ts.cur_level.clear();
          continue;
        }
        const int32_t rem_splits = cfg.max_leaves - ts.num_leaves;
        if (static_cast<int32_t>(valid_idx.size()) > rem_splits) {
          std::stable_sort(valid_idx.begin(), valid_idx.end(), [&](size_t ia, size_t ib) {
            const uint64_t qa = SurvivalMath::QuantizePositiveScore(splits[ia].score);
            const uint64_t qb = SurvivalMath::QuantizePositiveScore(splits[ib].score);
            if (qa != qb) return qa > qb;
            return ts.cur_level[ia].node_id < ts.cur_level[ib].node_id;
          });
          valid_idx.resize(static_cast<size_t>(rem_splits));
          std::sort(valid_idx.begin(), valid_idx.end());
        }

        std::vector<ActiveNode> next_level;
        next_level.reserve(valid_idx.size() * 2);
        for (size_t a : valid_idx) {
          const auto& an = ts.cur_level[a];
          const auto& sc = splits[a];
          const int32_t left_id = ts.AddLeaf();
          const int32_t right_id = ts.AddLeaf();
          const int64_t edge_off = binned.feat_edge_offsets[static_cast<size_t>(sc.feat)];

          ts.node_feature[static_cast<size_t>(an.node_id)] = sc.feat;
          ts.node_left[static_cast<size_t>(an.node_id)] = left_id;
          ts.node_right[static_cast<size_t>(an.node_id)] = right_id;
          ts.node_threshold[static_cast<size_t>(an.node_id)] =
              binned.feat_bin_edges[static_cast<size_t>(edge_off + sc.bin)];
          ts.node_default_left[static_cast<size_t>(an.node_id)] = sc.def_left;
          ts.node_split_bin[static_cast<size_t>(an.node_id)] = sc.bin;
          ts.feat_imp[static_cast<size_t>(sc.feat)] += sc.score;
          ++ts.num_leaves;

          const uint8_t* col = binned.binned_cols.data() +
                               static_cast<size_t>(sc.feat) * static_cast<size_t>(nrow);
          int32_t n_left = 0;
          for (int32_t i = an.start; i < an.end; ++i) {
            const uint8_t bin = col[ts.struct_rows[static_cast<size_t>(i)].desc_row];
            const bool go_left = (bin == kSurvivalMissingBin)
                ? (sc.def_left != 0u)
                : (static_cast<int32_t>(bin) <= sc.bin);
            if (go_left) ++n_left;
          }
          int32_t lp = an.start;
          int32_t rp = an.start + n_left;
          double lw = 0.0, lev = 0.0, rw = 0.0, rev = 0.0;
          for (int32_t i = an.start; i < an.end; ++i) {
            const SurvivalRowMult rm = ts.struct_rows[static_cast<size_t>(i)];
            const uint8_t bin = col[rm.desc_row];
            const bool go_left = (bin == kSurvivalMissingBin)
                ? (sc.def_left != 0u)
                : (static_cast<int32_t>(bin) <= sc.bin);
            const double w = binned.weight[static_cast<size_t>(rm.desc_row)] *
                             static_cast<double>(rm.mult);
            const double ev = (binned.event[static_cast<size_t>(rm.desc_row)] != 0u) ? w : 0.0;
            if (go_left) {
              ts.next_rows[static_cast<size_t>(lp++)] = rm;
              lw += w;
              lev += ev;
            } else {
              ts.next_rows[static_cast<size_t>(rp++)] = rm;
              rw += w;
              rev += ev;
            }
          }
          std::copy(ts.next_rows.begin() + an.start, ts.next_rows.begin() + an.end,
                    ts.struct_rows.begin() + an.start);
          next_level.push_back({left_id, an.start, an.start + n_left, lw, lev});
          next_level.push_back({right_id, an.start + n_left, an.end, rw, rev});
        }
        ts.cur_level.swap(next_level);
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    }
  }

  // Finalize exact uncoarsened leaf curves per tree in parallel.
  OMP_INIT_EX();
  #pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
  for (int32_t t = 0; t < T; ++t) {
    OMP_LOOP_EX_BEGIN();
    auto& ts = trees[static_cast<size_t>(t)];
    ts.node_leaf_local_id.assign(ts.node_feature.size(), -1);
    int32_t lid = 0;
    for (size_t u = 0; u < ts.node_feature.size(); ++u) {
      if (ts.node_feature[u] < 0) ts.node_leaf_local_id[u] = lid++;
    }
    ts.num_leaves = lid;
    const std::vector<SurvivalRowMult>& leaf_src =
        (cfg.honest != 0) ? ts.est_rows : ts.struct_rows;
    PopulateTreeLeafCurvesWithAncestorBackoff(
        binned, ts.node_feature, ts.node_split_bin, ts.node_default_left,
        ts.node_left, ts.node_right, ts.node_leaf_local_id, ts.num_leaves,
        leaf_src, &ts.leaf_chf, &ts.leaf_surv, &ts.leaf_mortality);
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();

  // Pack CSR forest arrays into SurvivalForestModel.
  model->tree_node_offsets.resize(static_cast<size_t>(T) + 1, 0);
  int64_t total_nodes_64 = 0;
  int64_t total_leaves_64 = 0;
  for (int32_t t = 0; t < T; ++t) {
    (*out_tree_attempts)[static_cast<size_t>(t)] = trees[static_cast<size_t>(t)].sample_attempt;
    model->tree_node_offsets[static_cast<size_t>(t)] = static_cast<int32_t>(total_nodes_64);
    total_nodes_64 += static_cast<int64_t>(trees[static_cast<size_t>(t)].node_feature.size());
    total_leaves_64 += static_cast<int64_t>(trees[static_cast<size_t>(t)].num_leaves);
    if (total_nodes_64 > std::numeric_limits<int32_t>::max() ||
        total_leaves_64 > std::numeric_limits<int32_t>::max()) {
      Log::Fatal("FitSurvivalForestMetal: forest exceeds int32 CSR capacity.");
    }
  }
  model->tree_node_offsets[static_cast<size_t>(T)] = static_cast<int32_t>(total_nodes_64);
  model->num_leaves_total = static_cast<int32_t>(total_leaves_64);

  const size_t total_nodes = static_cast<size_t>(total_nodes_64);
  const size_t total_leaves = static_cast<size_t>(total_leaves_64);
  const size_t M = static_cast<size_t>(binned.num_times);
  model->node_feature.resize(total_nodes);
  model->node_left.resize(total_nodes);
  model->node_right.resize(total_nodes);
  model->node_threshold.resize(total_nodes);
  model->node_default_left.resize(total_nodes);
  model->node_leaf_id.resize(total_nodes);
  model->leaf_mortality.resize(total_leaves);
  model->leaf_chf.resize(total_leaves * M);
  model->leaf_surv.resize(total_leaves * M);

  int64_t leaf_offset = 0;
  for (int32_t t = 0; t < T; ++t) {
    const auto& tr = trees[static_cast<size_t>(t)];
    const size_t node_off = static_cast<size_t>(model->tree_node_offsets[static_cast<size_t>(t)]);
    const size_t nn = tr.node_feature.size();
    std::memcpy(model->node_feature.data() + node_off, tr.node_feature.data(), nn * sizeof(int32_t));
    std::memcpy(model->node_left.data() + node_off, tr.node_left.data(), nn * sizeof(int32_t));
    std::memcpy(model->node_right.data() + node_off, tr.node_right.data(), nn * sizeof(int32_t));
    std::memcpy(model->node_threshold.data() + node_off, tr.node_threshold.data(), nn * sizeof(float));
    std::memcpy(model->node_default_left.data() + node_off, tr.node_default_left.data(), nn * sizeof(uint8_t));
    for (size_t u = 0; u < nn; ++u) {
      const int32_t lid = tr.node_leaf_local_id[u];
      model->node_leaf_id[node_off + u] = (lid >= 0) ? static_cast<int32_t>(leaf_offset + lid) : -1;
    }
    const size_t loff = static_cast<size_t>(leaf_offset);
    const size_t nl = static_cast<size_t>(tr.num_leaves);
    std::memcpy(model->leaf_mortality.data() + loff, tr.leaf_mortality.data(), nl * sizeof(double));
    std::memcpy(model->leaf_chf.data() + loff * M, tr.leaf_chf.data(), nl * M * sizeof(float));
    std::memcpy(model->leaf_surv.data() + loff * M, tr.leaf_surv.data(), nl * M * sizeof(float));
    leaf_offset += tr.num_leaves;
    for (int32_t f = 0; f < ncol; ++f) {
      model->feature_importances[static_cast<size_t>(f)] += tr.feat_imp[static_cast<size_t>(f)];
    }
  }

  UploadSurvivalForestMetal(*model);
}

void PredictSurvivalForestRiskMetal(const SurvivalForestModel& model,
                                    const float* data_row_major,
                                    int64_t nrow,
                                    int32_t ncol,
                                    double* out_risk) {
  if (nrow <= 0) return;
  UploadSurvivalForestMetal(model);
  auto& ctx = metal::MetalContext::Instance();
  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("survival_forest", kSFMetalShaderSource, "sf_predict_risk_metal");

    const MetalDeviceSurvivalForest* mf = model.metal_forest.get();
    const double inv_T = 1.0 / static_cast<double>(model.num_trees);
    const size_t max_chunk_bytes = std::min<size_t>(256ULL << 20, ctx.MaxBufferLength() / 4);
    const size_t row_bytes = static_cast<size_t>(ncol) * sizeof(float);
    const int64_t max_chunk_rows = std::max<int64_t>(
        1, static_cast<int64_t>(max_chunk_bytes / std::max<size_t>(row_bytes, 8)));

    for (int64_t start = 0; start < nrow; start += max_chunk_rows) {
      const int64_t chunk = std::min<int64_t>(max_chunk_rows, nrow - start);
      id<MTLBuffer> in_buf = [dev newBufferWithBytes:data_row_major + static_cast<size_t>(start) * static_cast<size_t>(ncol)
                                              length:static_cast<size_t>(chunk) * row_bytes
                                             options:MTLResourceStorageModeShared];
      id<MTLBuffer> out_buf = [dev newBufferWithLength:static_cast<size_t>(chunk) * 2 * sizeof(float)
                                               options:MTLResourceStorageModeShared];

      MetalSFPredParams pp{static_cast<uint32_t>(chunk), static_cast<uint32_t>(ncol),
                           static_cast<uint32_t>(model.num_trees), static_cast<uint32_t>(model.num_times)};
      id<MTLCommandBuffer> cmd = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:in_buf offset:0 atIndex:0];
      [enc setBuffer:mf->tree_offsets_buf offset:0 atIndex:1];
      [enc setBuffer:mf->nodes_buf offset:0 atIndex:2];
      [enc setBuffer:mf->leaf_mort_buf offset:0 atIndex:3];
      [enc setBuffer:out_buf offset:0 atIndex:4];
      [enc setBytes:&pp length:sizeof(pp) atIndex:5];
      const NSUInteger num_tg = (static_cast<NSUInteger>(chunk) + 255u) / 256u;
      [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      CheckSFCmd(cmd, "PredictSurvivalForestRiskMetal");

      const auto* sums = reinterpret_cast<const float*>([out_buf contents]);
      for (int64_t i = 0; i < chunk; ++i) {
        out_risk[start + i] =
            (static_cast<double>(sums[2 * i]) + static_cast<double>(sums[2 * i + 1])) * inv_T;
      }
    }
  }
}

void PredictSurvivalForestCurveMetal(const SurvivalForestModel& model,
                                     const float* data_row_major,
                                     int64_t nrow,
                                     int32_t ncol,
                                     bool survival_mode,
                                     double* out_curve) {
  if (nrow <= 0 || model.num_times <= 0) return;
  UploadSurvivalForestMetal(model);
  auto& ctx = metal::MetalContext::Instance();
  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("survival_forest", kSFMetalShaderSource, "sf_predict_curve_metal");

    const MetalDeviceSurvivalForest* mf = model.metal_forest.get();
    id<MTLBuffer> leaf_buf = survival_mode ? mf->leaf_surv_buf : mf->leaf_chf_buf;
    const size_t M = static_cast<size_t>(model.num_times);
    const size_t max_chunk_bytes = std::min<size_t>(256ULL << 20, ctx.MaxBufferLength() / 4);
    const size_t per_row = (static_cast<size_t>(ncol) + M) * sizeof(float);
    const int64_t max_chunk_rows = std::max<int64_t>(
        1, static_cast<int64_t>(max_chunk_bytes / std::max<size_t>(per_row, 4)));

    for (int64_t start = 0; start < nrow; start += max_chunk_rows) {
      const int64_t chunk = std::min<int64_t>(max_chunk_rows, nrow - start);
      id<MTLBuffer> in_buf = [dev newBufferWithBytes:data_row_major + static_cast<size_t>(start) * static_cast<size_t>(ncol)
                                              length:static_cast<size_t>(chunk) * static_cast<size_t>(ncol) * sizeof(float)
                                             options:MTLResourceStorageModeShared];
      id<MTLBuffer> out_buf = [dev newBufferWithLength:static_cast<size_t>(chunk) * M * sizeof(float)
                                               options:MTLResourceStorageModeShared];

      MetalSFPredParams pp{static_cast<uint32_t>(chunk), static_cast<uint32_t>(ncol),
                           static_cast<uint32_t>(model.num_trees), static_cast<uint32_t>(M)};
      id<MTLCommandBuffer> cmd = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:in_buf offset:0 atIndex:0];
      [enc setBuffer:mf->tree_offsets_buf offset:0 atIndex:1];
      [enc setBuffer:mf->nodes_buf offset:0 atIndex:2];
      [enc setBuffer:leaf_buf offset:0 atIndex:3];
      [enc setBuffer:out_buf offset:0 atIndex:4];
      [enc setBytes:&pp length:sizeof(pp) atIndex:5];
      const NSUInteger gx = (static_cast<NSUInteger>(M) + 15u) / 16u;
      const NSUInteger gy = (static_cast<NSUInteger>(chunk) + 15u) / 16u;
      [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      CheckSFCmd(cmd, "PredictSurvivalForestCurveMetal");

      const auto* res = reinterpret_cast<const float*>([out_buf contents]);
      const size_t els = static_cast<size_t>(chunk) * M;
      double* dst = out_curve + static_cast<size_t>(start) * M;
      for (size_t i = 0; i < els; ++i) dst[i] = static_cast<double>(res[i]);
    }
  }
}

}  // namespace Falcata

#endif  // USE_METAL
