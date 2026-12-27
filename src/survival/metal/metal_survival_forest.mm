/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/survival_forest.h>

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
  float param_a;    // parent_var_m for logrank_score/maxstat, c_total for cindex
  float abs_scale;  // m_abs_scale or c_abs_scale
  float minprop;    // maxstat_minprop (used when criterion == 4)
  int32_t exp_wm;   // power-of-2 fixed-point exponent for exact 64-bit wm accumulation
  uint32_t pad1;
};
static_assert(sizeof(MetalSFScoreJob) == 48, "MetalSFScoreJob must be 48 bytes");

struct alignas(16) MetalSFSplitOut {
  float score;
  int32_t feat;
  int32_t bin;
  uint32_t def_left;
  float aux_eps1;
  float aux_eps2;
  int32_t aux_ncut;
  uint32_t pad0;
};
static_assert(sizeof(MetalSFSplitOut) == 32, "MetalSFSplitOut must be 32 bytes");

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
constant float kSFLinearNullNumRelTol = 1e-10f;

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
  float param_a;
  float abs_scale;
  float minprop;
  int exp_wm;
  uint pad1;
};

struct MetalSFSplitOut {
  float score;
  int feat;
  int bin;
  uint def_left;
  float aux_eps1;
  float aux_eps2;
  int aux_ncut;
  uint pad0;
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
  if (abs_u <= kSFLinearNullNumRelTol * ref_s) return -1.0f;
  float v = (w_left * w_right / w_total) * parent_var_m;
  if (!(v > kSFEps) || !isfinite(sum_m_left) || !isfinite(v)) return -1.0f;
  float z = abs_u / sqrt(v);
  return (isfinite(z) && z > kSFLinearNullNumRelTol) ? z : -1.0f;
}

inline float finalize_cindex_score(float sum_wc_left, float c_abs_scale, float c_total,
                                   float w_left, float w_right,
                                   float ev_left, float ev_right,
                                   float min_s, float min_e) {
  if (!meets_min_bound(w_left, min_s) || !meets_min_bound(w_right, min_s) ||
      !meets_min_bound(ev_left, min_e) || !meets_min_bound(ev_right, min_e)) {
    return -1.0f;
  }
  if (!(c_total > kSFEps) || !isfinite(sum_wc_left) || !isfinite(c_total)) return -1.0f;
  float abs_u = fabs(sum_wc_left);
  float ref_s = max(c_abs_scale, 1.0f);
  if (abs_u <= kSFLinearNullNumRelTol * ref_s) return -1.0f;
  float sc = abs_u / (2.0f * c_total);
  return (isfinite(sc) && sc > kSFLinearNullNumRelTol) ? sc : -1.0f;
}

inline void tg_atomic_add_f32(threadgroup atomic_uint* addr, float val) {
  if (val == 0.0f) return;
  uint expected = atomic_load_explicit(addr, memory_order_relaxed);
  while (!atomic_compare_exchange_weak_explicit(
             addr, &expected, as_type<uint>(as_type<float>(expected) + val),
             memory_order_relaxed, memory_order_relaxed)) {}
}

inline void sf_tg_atomic_add_i64(threadgroup atomic_uint* lo_addr,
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

inline float2 sf_dd_two_sum(float a, float b) {
  float s = a + b;
  float v = s - a;
  return float2(s, (a - (s - v)) + (b - v));
}

inline float2 sf_dd_quick_two_sum(float a, float b) {
  float s = a + b;
  return float2(s, b - (s - a));
}

inline float2 sf_dd_add(float2 a, float2 b) {
  float2 s = sf_dd_two_sum(a.x, b.x);
  float2 t = sf_dd_two_sum(a.y, b.y);
  s.y += t.x;
  s = sf_dd_quick_two_sum(s.x, s.y);
  s.y += t.y;
  return sf_dd_quick_two_sum(s.x, s.y);
}

inline float2 sf_i64_to_dd(threadgroup atomic_uint* lo_addr,
                           threadgroup atomic_uint* hi_addr,
                           int shift) {
  uint lo = atomic_load_explicit(lo_addr, memory_order_relaxed);
  uint hi = atomic_load_explicit(hi_addr, memory_order_relaxed);
  long v = as_type<long>((ulong(hi) << 32) | ulong(lo));
  if (v == 0L) return float2(0.0f, 0.0f);
  float fhi = float(v);
  long rem = v - long(fhi);
  float2 q = sf_dd_quick_two_sum(fhi, float(rem));
  return float2(ldexp(q.x, shift), ldexp(q.y, shift));
}

inline float2 sf_simd_inclusive_scan_dd(float2 val, uint lane) {
  for (uint off = 1u; off < 32u; off <<= 1) {
    float ox = simd_shuffle_up(val.x, off);
    float oy = simd_shuffle_up(val.y, off);
    if (lane >= off) val = sf_dd_add(val, float2(ox, oy));
  }
  return val;
}

inline float2 sf_tg_inclusive_scan_256_dd(float2 val, uint tid, threadgroup float2* warp_sums) {
  uint lane = tid & 31u;
  uint warp = tid >> 5;
  float2 s = sf_simd_inclusive_scan_dd(val, lane);
  if (lane == 31u) warp_sums[warp] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp == 0u) {
    float2 wv = (lane < 8u) ? warp_sums[lane] : float2(0.0f, 0.0f);
    float2 ws = sf_simd_inclusive_scan_dd(wv, lane);
    if (lane < 8u) warp_sums[lane] = ws;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float2 add = (warp > 0u) ? warp_sums[warp - 1u] : float2(0.0f, 0.0f);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return sf_dd_add(s, add);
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
      out_splits[job_id] = {-1.0f, -1, -1, 1u, 1.0f, 0.0f, 0, 0u};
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

  for (uint i = jb.row_start + tid; i < jb.row_end; i += 256u) {
    int r = struct_rows[i].x;
    if (col[r] == 255u) {
      atomic_store_explicit(&tg_has_nan, 1u, memory_order_relaxed);
      break;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool has_nan = (atomic_load_explicit(&tg_has_nan, memory_order_relaxed) != 0u);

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
      if (sc1 > best_sc || (sc1 > 0.0f && sc1 == best_sc && 1u > best_dl)) {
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
    out_splits[job_id] = {red_sc[0], (red_sc[0] > 0.0f) ? jb.feat : -1, red_bin[0], red_dl[0], 1.0f, 0.0f, 0, 0u};
  }
}

// Unified linear-statistic GPU kernel supporting:
//   criterion == 1: logrank_score (Hothorn & Lausen 2003)
//   criterion == 3: cindex (Schmid et al. 2016)
//   criterion == 4: maxstat (Wright et al. 2017; outputs max_z + eps1/eps2/n_cutpoints for exact FP64 p-value on host)
kernel void sf_score_linear_stat_metal(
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
  if (nbins < 2 || jb.row_end <= jb.row_start + 1u || !(jb.param_a > kSFEps)) {
    if (tid == 0u) out_splits[job_id] = {-1.0f, -1, -1, 1u, 1.0f, 0.0f, 0, 0u};
    return;
  }

  threadgroup atomic_uint tg_w[256];
  threadgroup atomic_uint tg_ev[256];
  threadgroup atomic_uint tg_wm_lo[256], tg_wm_hi[256];
  threadgroup atomic_uint tg_cnt[256];
  threadgroup atomic_uint tg_has_nan;
  threadgroup float warp_buf[8];
  threadgroup float2 warp_dd_buf[8];

  atomic_store_explicit(&tg_w[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&tg_ev[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&tg_wm_lo[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&tg_wm_hi[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
  if (tid == 0u) atomic_store_explicit(&tg_has_nan, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const uchar* col = binned_cols + ulong(jb.feat) * ulong(p.nrow);
  const uint n_rows = jb.row_end - jb.row_start;
  const float sc_wm = ldexp(1.0f, jb.exp_wm);
  for (uint local_i = tid; local_i < n_rows; local_i += 256u) {
    int2 rm = struct_rows[jb.row_start + local_i];
    float w = row_weight[rm.x] * float(rm.y);
    float ev = (row_event[rm.x] != 0u) ? w : 0.0f;
    float wm = w * row_m[jb.m_offset + local_i];
    uint bin = uint(col[rm.x]);
    if (bin == 255u) {
      atomic_store_explicit(&tg_has_nan, 1u, memory_order_relaxed);
    } else if (p.criterion == 4) {
      atomic_fetch_add_explicit(&tg_cnt[bin], 1u, memory_order_relaxed);
    }
    tg_atomic_add_f32(&tg_w[bin], w);
    if (ev != 0.0f) tg_atomic_add_f32(&tg_ev[bin], ev);
    sf_tg_atomic_add_i64(&tg_wm_lo[bin], &tg_wm_hi[bin], long(rint(wm * sc_wm)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  bool has_nan = (atomic_load_explicit(&tg_has_nan, memory_order_relaxed) != 0u);
  float nan_w = as_type<float>(atomic_load_explicit(&tg_w[255u], memory_order_relaxed));
  float nan_ev = as_type<float>(atomic_load_explicit(&tg_ev[255u], memory_order_relaxed));
  float2 nan_wm_dd = sf_i64_to_dd(&tg_wm_lo[255u], &tg_wm_hi[255u], -jb.exp_wm);
  uint bin_cnt = (int(tid) < n_splits) ? atomic_load_explicit(&tg_cnt[tid], memory_order_relaxed) : 0u;

  float bw = (int(tid) < n_splits) ? as_type<float>(atomic_load_explicit(&tg_w[tid], memory_order_relaxed)) : 0.0f;
  float bev = (int(tid) < n_splits) ? as_type<float>(atomic_load_explicit(&tg_ev[tid], memory_order_relaxed)) : 0.0f;
  float2 bwm_dd = (int(tid) < n_splits) ? sf_i64_to_dd(&tg_wm_lo[tid], &tg_wm_hi[tid], -jb.exp_wm) : float2(0.0f, 0.0f);

  float pref_w = tg_inclusive_scan_256(bw, tid, warp_buf);
  float pref_ev = tg_inclusive_scan_256(bev, tid, warp_buf);
  float2 pref_wm_dd = sf_tg_inclusive_scan_256_dd(bwm_dd, tid, warp_dd_buf);
  float pref_wm = pref_wm_dd.x;
  float nan_wm = nan_wm_dd.x;

  float best_sc = -1.0f;
  int best_bin = -1;
  uint best_dl = 1u;
  int local_ncut = 0;
  float local_eps1 = 1.0f;
  float local_eps2 = 0.0f;

  if (int(tid) < n_splits) {
    if (p.criterion == 4) {
      // Maxstat: skip empty bins after b > 0 and trim outside [minprop, 1 - minprop].
      if (tid == 0u || bin_cnt > 0u) {
        float prop_lo = jb.minprop * (1.0f - kSFMinLeafRelSlack);
        float prop_hi = (1.0f - jb.minprop) * (1.0f + kSFMinLeafRelSlack);
        float prop0 = pref_w / jb.node_w_total;
        if (prop0 >= prop_lo && prop0 <= prop_hi) {
          float z0 = finalize_logrank_score(pref_wm, jb.abs_scale,
                                            pref_w, jb.node_w_total - pref_w,
                                            jb.node_w_total, jb.param_a,
                                            pref_ev, jb.node_ev_total - pref_ev,
                                            p.min_samples_leaf, p.min_events_leaf);
          if (z0 > 0.0f) {
            ++local_ncut;
            if (prop0 < local_eps1) local_eps1 = prop0;
            if (prop0 > local_eps2) local_eps2 = prop0;
            uint dl0 = has_nan ? 0u : 1u;
            if (z0 > best_sc) {
              best_sc = z0;
              best_bin = int(tid);
              best_dl = dl0;
            }
          }
        }
        if (has_nan) {
          float wl = pref_w + nan_w;
          float prop1 = wl / jb.node_w_total;
          if (prop1 >= prop_lo && prop1 <= prop_hi) {
            float el = pref_ev + nan_ev;
            float wml = sf_dd_add(pref_wm_dd, nan_wm_dd).x;
            float z1 = finalize_logrank_score(wml, jb.abs_scale,
                                              wl, jb.node_w_total - wl,
                                              jb.node_w_total, jb.param_a,
                                              el, jb.node_ev_total - el,
                                              p.min_samples_leaf, p.min_events_leaf);
            if (z1 > 0.0f) {
              ++local_ncut;
              if (prop1 < local_eps1) local_eps1 = prop1;
              if (prop1 > local_eps2) local_eps2 = prop1;
              if (z1 > best_sc || (z1 > 0.0f && z1 == best_sc && 1u > best_dl)) {
                best_sc = z1;
                best_bin = int(tid);
                best_dl = 1u;
              }
            }
          }
        }
      }
    } else if (p.criterion == 3) {
      // Exact Harrell's C-index split rule.
      float sc0 = finalize_cindex_score(pref_wm, jb.abs_scale, jb.param_a,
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
        float wl = pref_w + nan_w;
        float el = pref_ev + nan_ev;
        float wml = sf_dd_add(pref_wm_dd, nan_wm_dd).x;
        float sc1 = finalize_cindex_score(wml, jb.abs_scale, jb.param_a,
                                          wl, jb.node_w_total - wl,
                                          el, jb.node_ev_total - el,
                                          p.min_samples_leaf, p.min_events_leaf);
        if (sc1 > best_sc || (sc1 > 0.0f && sc1 == best_sc && 1u > best_dl)) {
          best_sc = sc1;
          best_bin = int(tid);
          best_dl = 1u;
        }
      }
    } else {
      // Log-rank score (criterion == 1).
      float sc0 = finalize_logrank_score(pref_wm, jb.abs_scale,
                                         pref_w, jb.node_w_total - pref_w,
                                         jb.node_w_total, jb.param_a,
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
        float wml = sf_dd_add(pref_wm_dd, nan_wm_dd).x;
        float sc1 = finalize_logrank_score(wml, jb.abs_scale,
                                           wl, jb.node_w_total - wl,
                                           jb.node_w_total, jb.param_a,
                                           el, jb.node_ev_total - el,
                                           p.min_samples_leaf, p.min_events_leaf);
        if (sc1 > best_sc || (sc1 > 0.0f && sc1 == best_sc && 1u > best_dl)) {
          best_sc = sc1;
          best_bin = int(tid);
          best_dl = 1u;
        }
      }
    }
  }

  threadgroup float red_sc[256];
  threadgroup int red_bin[256];
  threadgroup uint red_dl[256];
  threadgroup int red_ncut[256];
  threadgroup float red_eps1[256];
  threadgroup float red_eps2[256];
  red_sc[tid] = best_sc;
  red_bin[tid] = best_bin;
  red_dl[tid] = best_dl;
  red_ncut[tid] = local_ncut;
  red_eps1[tid] = local_eps1;
  red_eps2[tid] = local_eps2;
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
      if (p.criterion == 4) {
        red_ncut[tid] += red_ncut[tid + off];
        red_eps1[tid] = min(red_eps1[tid], red_eps1[tid + off]);
        red_eps2[tid] = max(red_eps2[tid], red_eps2[tid + off]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    out_splits[job_id] = {red_sc[0], (red_sc[0] > 0.0f) ? jb.feat : -1, red_bin[0], red_dl[0],
                          red_eps1[0], red_eps2[0], red_ncut[0], 0u};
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

// One 256-thread threadgroup per row: traverses each tree ONCE per row (caching up to 2048
// leaf IDs in threadgroup SRAM), then performs coalesced vector summation across all M time points.
kernel void sf_predict_curve_tiled_metal(
    device const float* data [[buffer(0)]],
    device const int* tree_offsets [[buffer(1)]],
    device const MetalSFPredNode* nodes [[buffer(2)]],
    device const float* leaf_table [[buffer(3)]],
    device float* out_curve [[buffer(4)]],
    constant MetalSFPredParams& p [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  if (r >= p.nrow) return;
  device const float* row = data + ulong(r) * ulong(p.ncol);
  const ulong M = ulong(p.num_times);
  device float* dst_row = out_curve + ulong(r) * M;
  const float inv_T = 1.0f / float(p.num_trees);

  threadgroup int tg_leaves[2048];

  if (p.num_times <= 256u) {
    float acc = 0.0f;
    for (uint t0 = 0u; t0 < p.num_trees; t0 += 2048u) {
      uint tile_n = min(2048u, p.num_trees - t0);
      for (uint j = tid; j < tile_n; j += 256u) {
        int base = tree_offsets[t0 + j];
        int node = 0;
        while (true) {
          MetalSFPredNode cur_node = nodes[base + node];
          if (cur_node.feature < 0) {
            tg_leaves[j] = cur_node.leaf_id;
            break;
          }
          float v = row[cur_node.feature];
          bool go_left = isnan(v) ? (cur_node.default_left != 0u) : (v <= cur_node.threshold);
          node = go_left ? cur_node.left : cur_node.right;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < p.num_times) {
        for (uint j = 0u; j < tile_n; ++j) {
          acc += leaf_table[ulong(tg_leaves[j]) * M + ulong(tid)];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < p.num_times) {
      dst_row[tid] = acc * inv_T;
    }
  } else {
    for (uint t0 = 0u; t0 < p.num_trees; t0 += 2048u) {
      uint tile_n = min(2048u, p.num_trees - t0);
      for (uint j = tid; j < tile_n; j += 256u) {
        int base = tree_offsets[t0 + j];
        int node = 0;
        while (true) {
          MetalSFPredNode cur_node = nodes[base + node];
          if (cur_node.feature < 0) {
            tg_leaves[j] = cur_node.leaf_id;
            break;
          }
          float v = row[cur_node.feature];
          bool go_left = isnan(v) ? (cur_node.default_left != 0u) : (v <= cur_node.threshold);
          node = go_left ? cur_node.left : cur_node.right;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const bool first_tile = (t0 == 0u);
      const bool last_tile = (t0 + tile_n >= p.num_trees);
      for (uint m = tid; m < p.num_times; m += 256u) {
        float acc = first_tile ? 0.0f : dst_row[m];
        for (uint j = 0u; j < tile_n; ++j) {
          acc += leaf_table[ulong(tg_leaves[j]) * M + ulong(m)];
        }
        dst_row[m] = last_tile ? (acc * inv_T) : acc;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}
)MSL";

inline void SplitDoubleToF2SF(double d, float* hi, float* lo) {
  const float h = static_cast<float>(d);
  const float l = static_cast<float>(d - static_cast<double>(h));
  *hi = h;
  *lo = l;
}

inline int32_t ComputeQuantExpSF(double abs_scale) {
  if (!(abs_scale > 0.0) || !std::isfinite(abs_scale)) return 0;
  int e_sum = 0;
  std::frexp(abs_scale, &e_sum);
  int32_t exp_k = 60 - e_sum;
  return std::max<int32_t>(-120, std::min<int32_t>(120, exp_k));
}

inline void CheckSFCmd(id<MTLCommandBuffer> cmd, const char* ctx) {
  if (cmd.status != MTLCommandBufferStatusCompleted) {
    const char* err_msg = (cmd.error != nil && cmd.error.localizedDescription != nil)
                              ? [cmd.error.localizedDescription UTF8String]
                              : "unknown Metal execution error";
    Log::Fatal("%s: Metal command buffer failed: %s", ctx, err_msg);
  }
}

id<MTLBuffer> UploadPrivateSFBuffer(id<MTLDevice> dev, id<MTLCommandQueue> queue,
                                    const void* src, size_t bytes, const char* label) {
  const size_t alloc_bytes = std::max<size_t>(16, bytes);
  id<MTLBuffer> stage = [dev newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
  id<MTLBuffer> priv = [dev newBufferWithLength:alloc_bytes options:MTLResourceStorageModePrivate];
  if (stage == nil || priv == nil) {
    Log::Fatal("SurvivalForest Metal: failed to allocate %zu-byte buffer for %s.", alloc_bytes, label);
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
  CheckSFCmd(cb, label);
  return priv;
}

id<MTLBuffer> TryWrapPageAlignedNoCopySF(id<MTLDevice> dev, const void* ptr, size_t bytes, size_t max_buf_len) {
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

void EnsureSharedBuf(id<MTLDevice> dev, id<MTLBuffer> __strong* buf, size_t* cap, size_t need, const char* label) {
  const size_t req = std::max<size_t>(16, need);
  if (*buf != nil && *cap >= req) return;
  const size_t grow = std::max<size_t>(req, (*cap) + ((*cap) >> 1));
  *buf = [dev newBufferWithLength:grow options:MTLResourceStorageModeShared];
  if (*buf == nil) {
    Log::Fatal("SurvivalForest Metal: failed to allocate %zu-byte staging buffer for %s.", grow, label);
  }
  *cap = grow;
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

void ComputeNodeCIndexSF(const SurvivalBinnedData& binned,
                         const SurvivalRowMult* rows,
                         int32_t n_rows,
                         std::vector<float>* out_c,
                         float* out_c_total,
                         float* out_abs_scale) {
  out_c->assign(static_cast<size_t>(n_rows), 0.0f);
  *out_c_total = 0.0f;
  *out_abs_scale = 0.0f;
  if (n_rows < 2) return;

  struct CGroupStat {
    int32_t start;
    int32_t end;
    double w_ev;
    double a_ev;
  };
  std::vector<CGroupStat> groups;
  groups.reserve(64);
  double Y_running = 0.0;
  double c_total = 0.0;
  int32_t i = 0;
  while (i < n_rows) {
    const int32_t tg = binned.time_group[static_cast<size_t>(rows[i].desc_row)];
    int32_t end = i;
    double w_ev = 0.0;
    while (end < n_rows && binned.time_group[static_cast<size_t>(rows[end].desc_row)] == tg) {
      const int32_t r = rows[end].desc_row;
      const double w = binned.weight[static_cast<size_t>(r)] * static_cast<double>(rows[end].mult);
      Y_running += w;
      if (binned.event[static_cast<size_t>(r)] != 0u) w_ev += w;
      ++end;
    }
    const double a_ev = std::max<double>(0.0, Y_running - w_ev);
    c_total += w_ev * a_ev;
    groups.push_back({i, end, w_ev, a_ev});
    i = end;
  }
  if (!(c_total > SurvivalMath::kEps)) return;

  double e_strictly_less = 0.0;
  double abs_scale = 0.0;
  for (int32_t g = static_cast<int32_t>(groups.size()) - 1; g >= 0; --g) {
    const auto& gs = groups[static_cast<size_t>(g)];
    const double e_le = e_strictly_less + gs.w_ev;
    for (int32_t pos = gs.start; pos < gs.end; ++pos) {
      const int32_t r = rows[pos].desc_row;
      const bool is_ev = (binned.event[static_cast<size_t>(r)] != 0u);
      const double ci = is_ev ? (gs.a_ev - e_strictly_less) : (-e_le);
      (*out_c)[static_cast<size_t>(pos)] = static_cast<float>(ci);
      const double w = binned.weight[static_cast<size_t>(r)] * static_cast<double>(rows[pos].mult);
      abs_scale += w * std::fabs(ci);
    }
    e_strictly_less = e_le;
  }
  *out_c_total = static_cast<float>(c_total);
  *out_abs_scale = static_cast<float>(abs_scale);
}

}  // namespace

struct MetalDeviceSurvivalForest {
  id<MTLBuffer> tree_offsets_buf = nil;
  id<MTLBuffer> nodes_buf = nil;
  id<MTLBuffer> leaf_mort_buf = nil;
  id<MTLBuffer> leaf_chf_buf = nil;
  id<MTLBuffer> leaf_surv_buf = nil;

  // Persistent reusable prediction scratch buffers (guarded by scratch_mutex).
  std::mutex scratch_mutex;
  id<MTLBuffer> pred_in_buf = nil;
  size_t pred_in_cap = 0;
  id<MTLBuffer> pred_out_buf = nil;
  size_t pred_out_cap = 0;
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
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    auto mf = std::unique_ptr<MetalDeviceSurvivalForest, MetalDeviceSurvivalForestDeleter>(
        new MetalDeviceSurvivalForest());

    const size_t n_nodes = model.node_feature.size();
    const size_t n_leaves = model.leaf_mortality.size();
    mf->tree_offsets_buf = UploadPrivateSFBuffer(
        dev, queue, model.tree_node_offsets.data(), model.tree_node_offsets.size() * sizeof(int32_t), "SF offsets");

    std::vector<MetalSFPredNode> host_nodes(std::max<size_t>(1, n_nodes));
    for (size_t i = 0; i < n_nodes; ++i) {
      host_nodes[i].feature = model.node_feature[i];
      host_nodes[i].left = model.node_left[i];
      host_nodes[i].right = model.node_right[i];
      host_nodes[i].leaf_id = model.node_leaf_id[i];
      host_nodes[i].threshold = model.node_threshold[i];
      host_nodes[i].default_left = static_cast<uint32_t>(model.node_default_left[i]);
      host_nodes[i].pad0 = 0u;
      host_nodes[i].pad1 = 0u;
    }
    mf->nodes_buf = UploadPrivateSFBuffer(
        dev, queue, host_nodes.data(), host_nodes.size() * sizeof(MetalSFPredNode), "SF nodes");

    std::vector<float> host_mort(std::max<size_t>(1, n_leaves) * 2, 0.0f);
    for (size_t i = 0; i < n_leaves; ++i) {
      SplitDoubleToF2SF(model.leaf_mortality[i], &host_mort[2 * i], &host_mort[2 * i + 1]);
    }
    mf->leaf_mort_buf = UploadPrivateSFBuffer(
        dev, queue, host_mort.data(), host_mort.size() * sizeof(float), "SF leaf_mort");
    mf->leaf_chf_buf = UploadPrivateSFBuffer(
        dev, queue, model.leaf_chf.data(), model.leaf_chf.size() * sizeof(float), "SF leaf_chf");
    mf->leaf_surv_buf = UploadPrivateSFBuffer(
        dev, queue, model.leaf_surv.data(), model.leaf_surv.size() * sizeof(float), "SF leaf_surv");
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
  [[maybe_unused]] const int32_t eff_threads = (num_threads > 0) ? num_threads : std::max(1, OMP_NUM_THREADS());
  const uint32_t key_lo = static_cast<uint32_t>(cfg.seed & 0xFFFFFFFFULL);
  const uint32_t key_hi = static_cast<uint32_t>(cfg.seed >> 32);
  const double min_samples_leaf = static_cast<double>(cfg.min_samples_leaf);
  const double min_events_leaf = static_cast<double>(cfg.min_events_leaf);
  const double maxstat_min_nlp = (cfg.maxstat_alpha >= 1.0) ? 0.0 : -std::log(cfg.maxstat_alpha);

  SurvivalBlockPlan block_plan;
  BuildSurvivalBlockPlan(cfg, ncol, &block_plan);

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
    #pragma omp parallel for schedule(static) num_threads(eff_threads)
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
    const bool use_linear_crit = (cfg.criterion == kSurvivalCriterionLogRankScore ||
                                  cfg.criterion == kSurvivalCriterionCIndex ||
                                  cfg.criterion == kSurvivalCriterionMaxstat);
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("survival_forest", kSFMetalShaderSource,
                                use_linear_crit ? "sf_score_linear_stat_metal"
                                                : "sf_score_logrank_metal");

    std::vector<float> weight_f32(static_cast<size_t>(nrow));
    for (int32_t r = 0; r < nrow; ++r) {
      weight_f32[static_cast<size_t>(r)] = static_cast<float>(binned.weight[static_cast<size_t>(r)]);
    }

    id<MTLBuffer> bins_buf = UploadPrivateSFBuffer(
        dev, queue, binned.binned_cols.data(), binned.binned_cols.size(), "SF binned_cols");
    id<MTLBuffer> w_buf = UploadPrivateSFBuffer(
        dev, queue, weight_f32.data(), static_cast<size_t>(nrow) * sizeof(float), "SF weights");
    id<MTLBuffer> ev_buf = UploadPrivateSFBuffer(
        dev, queue, binned.event.data(), binned.event.size(), "SF events");

    // Reusable persistent Metal staging buffers across depth levels.
    id<MTLBuffer> rows_buf = nil;
    size_t rows_cap = 0;
    id<MTLBuffer> aux_buf = nil;  // row_m (linear) or tg_ranges (logrank/breslow)
    size_t aux_cap = 0;
    id<MTLBuffer> jobs_buf = nil;
    size_t jobs_cap = 0;
    id<MTLBuffer> out_buf = nil;
    size_t out_cap = 0;

    struct NodeJobRange {
      int32_t tree_id;
      size_t active_idx;
      uint32_t job_begin;
      uint32_t job_end;
    };
    struct TreeDepthPrep {
      std::vector<SurvivalRowMult> rows;
      std::vector<float> row_m;
      std::vector<uint32_t> tg_ranges;  // pairs (local_start, local_end)
      std::vector<MetalSFLogRankJob> lr_jobs;
      std::vector<MetalSFScoreJob> sc_jobs;
      std::vector<NodeJobRange> ranges;
    };
    const size_t max_buf_bytes = std::min<size_t>(256ULL << 20, ctx.MaxBufferLength() / 4);
    const size_t aux_elem_bytes = use_linear_crit ? sizeof(float) : sizeof(uint32_t);
    const size_t job_elem_bytes = use_linear_crit ? sizeof(MetalSFScoreJob) : sizeof(MetalSFLogRankJob);
    constexpr size_t kMaxSFJobsPerDispatch = 16384u;
    constexpr uint64_t kMaxSFWorkPerDispatch = 250000000ULL;
    // Cap per-batch host prep vectors to ~4M active rows (~48-64 MB) instead of duplicating all T trees at once.
    constexpr size_t kMaxHostPrepRowsPerBatch = 4000000u;

    struct BestSplit {
      double score = -1.0;
      int32_t feat = -1;
      int32_t bin = -1;
      uint8_t def_left = 1u;
    };

    std::vector<TreeDepthPrep> preps;
    std::vector<size_t> row_off;
    std::vector<size_t> aux_off;
    std::vector<size_t> job_off;

    for (int32_t depth = 0; depth < cfg.max_depth; ++depth) {
      bool any_active_level = false;
      for (int32_t t = 0; t < T; ++t) {
        if (!trees[static_cast<size_t>(t)].cur_level.empty() &&
            trees[static_cast<size_t>(t)].num_leaves < cfg.max_leaves) {
          any_active_level = true;
          break;
        }
      }
      if (!any_active_level) break;

      bool any_jobs_in_depth = false;
      int32_t t_outer = 0;
      while (t_outer < T) {
        // Choose a bounded tree batch [t_outer, t_outer_end) so host prep vectors stay <= ~64 MB.
        int32_t t_outer_end = t_outer;
        size_t est_rows = 0;
        while (t_outer_end < T) {
          const auto& ts = trees[static_cast<size_t>(t_outer_end)];
          size_t tree_rows = 0;
          if (!ts.cur_level.empty() && ts.num_leaves < cfg.max_leaves) {
            for (const auto& an : ts.cur_level) {
              tree_rows += static_cast<size_t>(an.end - an.start);
            }
          }
          if (t_outer_end > t_outer && est_rows + tree_rows > kMaxHostPrepRowsPerBatch) break;
          est_rows += tree_rows;
          ++t_outer_end;
        }
        const size_t batch_n = static_cast<size_t>(t_outer_end - t_outer);
        if (preps.size() < batch_n) preps.resize(batch_n);
        row_off.resize(batch_n + 1, 0);
        aux_off.resize(batch_n + 1, 0);
        job_off.resize(batch_n + 1, 0);

        // 1. Parallel per-tree job & node-score preparation for this bounded tree batch.
        {
        OMP_INIT_EX();
        #pragma omp parallel for schedule(dynamic, 1) num_threads(eff_threads)
        for (int32_t bi = 0; bi < static_cast<int32_t>(batch_n); ++bi) {
          OMP_LOOP_EX_BEGIN();
          const int32_t t = t_outer + bi;
          auto& ts = trees[static_cast<size_t>(t)];
          auto& pr = preps[static_cast<size_t>(bi)];
          pr.rows.clear();
          pr.row_m.clear();
          pr.tg_ranges.clear();
          pr.lr_jobs.clear();
          pr.sc_jobs.clear();
          pr.ranges.clear();
          if (ts.cur_level.empty() || ts.num_leaves >= cfg.max_leaves) continue;

          std::vector<int32_t> sampled_feats(static_cast<size_t>(block_plan.total_mtry));
          std::vector<std::pair<uint32_t, int32_t>> feat_scratch;
          std::vector<float> node_m;

          for (size_t a = 0; a < ts.cur_level.size(); ++a) {
            const auto& an = ts.cur_level[a];
            const int32_t n_rows = an.end - an.start;
            if (n_rows < 2 ||
                !SurvivalMath::MeetsMinBound(an.w_total, 2.0 * min_samples_leaf) ||
                !SurvivalMath::MeetsMinBound(an.ev_total, 2.0 * min_events_leaf)) {
              continue;
            }
            SampleNodeFeaturesDeterministic(key_lo, key_hi, t, an.node_id, block_plan,
                                            sampled_feats.data(), &feat_scratch);

            if (use_linear_crit) {
              float param_a = 0.0f, abs_scale = 0.0f;
              if (cfg.criterion == kSurvivalCriterionCIndex) {
                ComputeNodeCIndexSF(binned, ts.struct_rows.data() + an.start, n_rows,
                                    &node_m, &param_a, &abs_scale);
              } else {
                ComputeNodeMartingaleSF(binned, ts.struct_rows.data() + an.start, n_rows,
                                        an.w_total, &node_m, &param_a, &abs_scale);
              }
              if (!(param_a > SurvivalMath::kEps)) continue;
              const int32_t exp_wm = ComputeQuantExpSF(static_cast<double>(abs_scale));
              const uint32_t base_row = static_cast<uint32_t>(pr.rows.size());
              pr.rows.insert(pr.rows.end(),
                             ts.struct_rows.begin() + an.start,
                             ts.struct_rows.begin() + an.end);
              const uint32_t end_row = static_cast<uint32_t>(pr.rows.size());
              const uint32_t m_off = static_cast<uint32_t>(pr.row_m.size());
              pr.row_m.insert(pr.row_m.end(), node_m.begin(), node_m.end());

              const uint32_t jb = static_cast<uint32_t>(pr.sc_jobs.size());
              for (int32_t f : sampled_feats) {
                if (!(block_plan.feat_weight[static_cast<size_t>(f)] > 0.0)) continue;
                MetalSFScoreJob job{};
                job.row_start = base_row;
                job.row_end = end_row;
                job.m_offset = m_off;
                job.feat = f;
                job.nbins = binned.feat_bin_counts[static_cast<size_t>(f)];
                job.node_w_total = static_cast<float>(an.w_total);
                job.node_ev_total = static_cast<float>(an.ev_total);
                job.param_a = param_a;
                job.abs_scale = abs_scale;
                job.minprop = static_cast<float>(cfg.maxstat_minprop);
                job.exp_wm = exp_wm;
                pr.sc_jobs.push_back(job);
              }
              if (pr.sc_jobs.size() > jb) {
                pr.ranges.push_back({t, a, jb, static_cast<uint32_t>(pr.sc_jobs.size())});
              }
            } else {
              const uint32_t base_row = static_cast<uint32_t>(pr.rows.size());
              pr.rows.insert(pr.rows.end(),
                             ts.struct_rows.begin() + an.start,
                             ts.struct_rows.begin() + an.end);
              const uint32_t end_row = static_cast<uint32_t>(pr.rows.size());

              const uint32_t tg_beg = static_cast<uint32_t>(pr.tg_ranges.size() / 2);
              int32_t idx = 0;
              while (idx < n_rows) {
                const int32_t tg =
                    binned.time_group[static_cast<size_t>(ts.struct_rows[static_cast<size_t>(an.start + idx)].desc_row)];
                int32_t e = idx + 1;
                while (e < n_rows &&
                       binned.time_group[static_cast<size_t>(ts.struct_rows[static_cast<size_t>(an.start + e)].desc_row)] == tg) {
                  ++e;
                }
                pr.tg_ranges.push_back(base_row + static_cast<uint32_t>(idx));
                pr.tg_ranges.push_back(base_row + static_cast<uint32_t>(e));
                idx = e;
              }
              const uint32_t tg_end = static_cast<uint32_t>(pr.tg_ranges.size() / 2);

              const uint32_t jb = static_cast<uint32_t>(pr.lr_jobs.size());
              for (int32_t f : sampled_feats) {
                if (!(block_plan.feat_weight[static_cast<size_t>(f)] > 0.0)) continue;
                MetalSFLogRankJob job{};
                job.row_start = base_row;
                job.row_end = end_row;
                job.tg_start = tg_beg;
                job.tg_end = tg_end;
                job.feat = f;
                job.nbins = binned.feat_bin_counts[static_cast<size_t>(f)];
                job.node_w_total = static_cast<float>(an.w_total);
                job.node_ev_total = static_cast<float>(an.ev_total);
                pr.lr_jobs.push_back(job);
              }
              if (pr.lr_jobs.size() > jb) {
                pr.ranges.push_back({t, a, jb, static_cast<uint32_t>(pr.lr_jobs.size())});
              }
            }
          }
          OMP_LOOP_EX_END();
        }
        OMP_THROW_EX();
        }

        // 2. Sub-batch within [0, batch_n) against Metal buffer limits and dispatch bounded GPU slices.
        size_t b_beg = 0;
        while (b_beg < batch_n) {
          size_t b_end = b_beg;
          size_t b_rows = 0, b_aux = 0, b_jobs = 0;
          while (b_end < batch_n) {
            const auto& pr = preps[b_end];
            const size_t nr = b_rows + pr.rows.size();
            const size_t na = b_aux + (use_linear_crit ? pr.row_m.size() : pr.tg_ranges.size());
            const size_t nj = b_jobs + (use_linear_crit ? pr.sc_jobs.size() : pr.lr_jobs.size());
            const size_t aux_idx_lim = use_linear_crit ? na : (na / 2);
            const bool fits =
                (nr <= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) &&
                (aux_idx_lim <= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) &&
                (nj <= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) &&
                (nr * sizeof(SurvivalRowMult) <= max_buf_bytes) &&
                (na * aux_elem_bytes <= max_buf_bytes) &&
                (nj * job_elem_bytes <= max_buf_bytes) &&
                (nj * sizeof(MetalSFSplitOut) <= max_buf_bytes);
            if (b_end > b_beg && !fits) break;
            b_rows = nr;
            b_aux = na;
            b_jobs = nj;
            ++b_end;
          }
          if (b_jobs == 0) {
            for (size_t bi = b_beg; bi < b_end; ++bi) {
              trees[static_cast<size_t>(t_outer) + bi].cur_level.clear();
            }
            b_beg = b_end;
            continue;
          }
          any_jobs_in_depth = true;
          const size_t aux_idx_lim = use_linear_crit ? b_aux : (b_aux / 2);
          if (b_rows > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
              aux_idx_lim > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
              b_jobs > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
              b_rows * sizeof(SurvivalRowMult) > ctx.MaxBufferLength() ||
              b_aux * aux_elem_bytes > ctx.MaxBufferLength() ||
              b_jobs * job_elem_bytes > ctx.MaxBufferLength()) {
            Log::Fatal("FitSurvivalForestMetal: single-tree active batch exceeds Metal buffer capacity.");
          }

          row_off[b_beg] = 0;
          aux_off[b_beg] = 0;
          job_off[b_beg] = 0;
          for (size_t bi = b_beg; bi < b_end; ++bi) {
            const auto& pr = preps[bi];
            row_off[bi + 1] = row_off[bi] + pr.rows.size();
            aux_off[bi + 1] = aux_off[bi] + (use_linear_crit ? pr.row_m.size() : pr.tg_ranges.size());
            job_off[bi + 1] = job_off[bi] + (use_linear_crit ? pr.sc_jobs.size() : pr.lr_jobs.size());
          }

          EnsureSharedBuf(dev, &rows_buf, &rows_cap, b_rows * sizeof(SurvivalRowMult), "rows_buf");
          EnsureSharedBuf(dev, &aux_buf, &aux_cap, b_aux * aux_elem_bytes, "aux_buf");
          EnsureSharedBuf(dev, &jobs_buf, &jobs_cap, b_jobs * job_elem_bytes, "jobs_buf");
          EnsureSharedBuf(dev, &out_buf, &out_cap, b_jobs * sizeof(MetalSFSplitOut), "out_buf");

          auto* dst_rows = reinterpret_cast<SurvivalRowMult*>([rows_buf contents]);
          auto* dst_m = reinterpret_cast<float*>([aux_buf contents]);
          auto* dst_tgr = reinterpret_cast<uint32_t*>([aux_buf contents]);
          auto* dst_sc_jobs = reinterpret_cast<MetalSFScoreJob*>([jobs_buf contents]);
          auto* dst_lr_jobs = reinterpret_cast<MetalSFLogRankJob*>([jobs_buf contents]);

          {
          OMP_INIT_EX();
          #pragma omp parallel for schedule(static) num_threads(eff_threads)
          for (int32_t bi = static_cast<int32_t>(b_beg); bi < static_cast<int32_t>(b_end); ++bi) {
            OMP_LOOP_EX_BEGIN();
            const auto& pr = preps[static_cast<size_t>(bi)];
            const uint32_t ro = static_cast<uint32_t>(row_off[static_cast<size_t>(bi)]);
            const size_t ao = aux_off[static_cast<size_t>(bi)];
            const size_t jo = job_off[static_cast<size_t>(bi)];
            if (!pr.rows.empty()) {
              std::memcpy(dst_rows + ro, pr.rows.data(), pr.rows.size() * sizeof(SurvivalRowMult));
            }
            if (use_linear_crit) {
              const uint32_t m_off_u32 = static_cast<uint32_t>(ao);
              if (!pr.row_m.empty()) {
                std::memcpy(dst_m + ao, pr.row_m.data(), pr.row_m.size() * sizeof(float));
              }
              for (size_t k = 0; k < pr.sc_jobs.size(); ++k) {
                MetalSFScoreJob jb = pr.sc_jobs[k];
                jb.row_start += ro;
                jb.row_end += ro;
                jb.m_offset += m_off_u32;
                dst_sc_jobs[jo + k] = jb;
              }
            } else {
              const uint32_t tg_pair_off = static_cast<uint32_t>(ao / 2);
              for (size_t k = 0; k < pr.tg_ranges.size(); ++k) {
                dst_tgr[ao + k] = pr.tg_ranges[k] + ro;
              }
              for (size_t k = 0; k < pr.lr_jobs.size(); ++k) {
                MetalSFLogRankJob jb = pr.lr_jobs[k];
                jb.row_start += ro;
                jb.row_end += ro;
                jb.tg_start += tg_pair_off;
                jb.tg_end += tg_pair_off;
                dst_lr_jobs[jo + k] = jb;
              }
            }
            OMP_LOOP_EX_END();
          }
          OMP_THROW_EX();
          }

          // Dispatch bounded GPU slices so huge forests never trigger macOS GPU watchdog timeouts.
          MetalSFFitParams fp{};
          fp.nrow = static_cast<uint32_t>(nrow);
          fp.criterion = cfg.criterion;
          fp.min_samples_leaf = static_cast<float>(min_samples_leaf);
          fp.min_events_leaf = static_cast<float>(min_events_leaf);

          size_t j_beg = 0;
          while (j_beg < b_jobs) {
            size_t j_end = j_beg;
            uint64_t slice_work = 0;
            while (j_end < b_jobs && (j_end - j_beg) < kMaxSFJobsPerDispatch) {
              uint64_t jw = 0;
              if (use_linear_crit) {
                jw = static_cast<uint64_t>(dst_sc_jobs[j_end].row_end - dst_sc_jobs[j_end].row_start);
              } else {
                jw = static_cast<uint64_t>(dst_lr_jobs[j_end].row_end - dst_lr_jobs[j_end].row_start) +
                     64ULL * static_cast<uint64_t>(dst_lr_jobs[j_end].tg_end - dst_lr_jobs[j_end].tg_start);
              }
              if (j_end > j_beg && slice_work + jw > kMaxSFWorkPerDispatch) break;
              slice_work += jw;
              ++j_end;
            }
            const size_t slice_jobs = j_end - j_beg;
            fp.num_jobs = static_cast<uint32_t>(slice_jobs);
            @autoreleasepool {
              id<MTLCommandBuffer> cmd = [queue commandBuffer];
              id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
              [enc setComputePipelineState:pso];
              [enc setBuffer:bins_buf offset:0 atIndex:0];
              [enc setBuffer:w_buf offset:0 atIndex:1];
              [enc setBuffer:ev_buf offset:0 atIndex:2];
              [enc setBuffer:rows_buf offset:0 atIndex:3];
              [enc setBuffer:aux_buf offset:0 atIndex:4];
              [enc setBuffer:jobs_buf offset:j_beg * job_elem_bytes atIndex:5];
              [enc setBuffer:out_buf offset:j_beg * sizeof(MetalSFSplitOut) atIndex:6];
              [enc setBytes:&fp length:sizeof(fp) atIndex:7];
              [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(slice_jobs), 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
              [enc endEncoding];
              [cmd commit];
              [cmd waitUntilCompleted];
              CheckSFCmd(cmd, "FitSurvivalForestMetal");
            }
            j_beg = j_end;
          }

          const auto* split_results = reinterpret_cast<const MetalSFSplitOut*>([out_buf contents]);

          // Reduce winning feature per active node & apply splits + partition rows across batch trees.
          {
          OMP_INIT_EX();
          #pragma omp parallel for schedule(dynamic, 1) num_threads(eff_threads)
          for (int32_t bi = static_cast<int32_t>(b_beg); bi < static_cast<int32_t>(b_end); ++bi) {
            OMP_LOOP_EX_BEGIN();
            const int32_t t = t_outer + bi;
            auto& ts = trees[static_cast<size_t>(t)];
            const auto& pr = preps[static_cast<size_t>(bi)];
            if (pr.ranges.empty()) {
              ts.cur_level.clear();
              continue;
            }
            const size_t jo = job_off[static_cast<size_t>(bi)];
            std::vector<BestSplit> splits(ts.cur_level.size());
            for (const auto& nr : pr.ranges) {
              BestSplit best;
              for (uint32_t j = nr.job_begin; j < nr.job_end; ++j) {
                const auto& sr = split_results[jo + j];
                if (sr.feat < 0) continue;
                double sc = static_cast<double>(sr.score);
                if (cfg.criterion == kSurvivalCriterionMaxstat) {
                  if (sr.aux_ncut <= 0) continue;
                  const double nlp = SurvivalMath::ComputeMaxstatNegLogPValue(
                      sc, static_cast<double>(sr.aux_eps1), static_cast<double>(sr.aux_eps2), sr.aux_ncut);
                  if (!(nlp > SurvivalMath::kNullNumeratorRelTol) ||
                      nlp < maxstat_min_nlp * (1.0 - SurvivalMath::kMinLeafRelSlack)) {
                    continue;
                  }
                  sc = nlp;
                }
                sc *= block_plan.feat_weight[static_cast<size_t>(sr.feat)];
                if (SurvivalMath::IsBetterSplit(sc, sr.feat, sr.bin, static_cast<uint8_t>(sr.def_left),
                                                best.score, best.feat, best.bin, best.def_left)) {
                  best.score = sc;
                  best.feat = sr.feat;
                  best.bin = sr.bin;
                  best.def_left = static_cast<uint8_t>(sr.def_left);
                }
              }
              splits[nr.active_idx] = best;
            }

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

          b_beg = b_end;
        }

        t_outer = t_outer_end;
      }
      if (!any_jobs_in_depth) break;
    }
  }

  // Finalize exact uncoarsened leaf curves per tree in parallel.
  OMP_INIT_EX();
  #pragma omp parallel for schedule(dynamic, 1) num_threads(eff_threads)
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

    MetalDeviceSurvivalForest* mf = model.metal_forest.get();
    const double inv_T = 1.0 / static_cast<double>(model.num_trees);
    const size_t max_chunk_bytes = std::min<size_t>(256ULL << 20, ctx.MaxBufferLength() / 4);
    const size_t row_bytes = static_cast<size_t>(ncol) * sizeof(float);
    const int64_t byte_chunk_rows = std::max<int64_t>(
        1, static_cast<int64_t>(max_chunk_bytes / std::max<size_t>(row_bytes, 8)));
    const int64_t work_chunk_rows = std::max<int64_t>(1, 200000000LL / std::max<int64_t>(1, model.num_trees));
    const int64_t max_chunk_rows = std::min<int64_t>(byte_chunk_rows, work_chunk_rows);

    std::lock_guard<std::mutex> scratch_lock(mf->scratch_mutex);

    for (int64_t start = 0; start < nrow; start += max_chunk_rows) {
      const int64_t chunk = std::min<int64_t>(max_chunk_rows, nrow - start);
      const size_t in_bytes = static_cast<size_t>(chunk) * row_bytes;
      const size_t out_bytes = static_cast<size_t>(chunk) * 2 * sizeof(float);
      const float* chunk_in = data_row_major + static_cast<size_t>(start) * static_cast<size_t>(ncol);

      id<MTLBuffer> in_buf = TryWrapPageAlignedNoCopySF(dev, chunk_in, in_bytes, ctx.MaxBufferLength());
      if (in_buf == nil) {
        EnsureSharedBuf(dev, &mf->pred_in_buf, &mf->pred_in_cap, in_bytes, "pred_in");
        std::memcpy([mf->pred_in_buf contents], chunk_in, in_bytes);
        in_buf = mf->pred_in_buf;
      }
      EnsureSharedBuf(dev, &mf->pred_out_buf, &mf->pred_out_cap, out_bytes, "pred_out");
      id<MTLBuffer> out_buf = mf->pred_out_buf;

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
    constexpr size_t kMaxRetainedSFScratch = 16ULL << 20;
    if (mf->pred_in_cap > kMaxRetainedSFScratch) {
      mf->pred_in_buf = nil;
      mf->pred_in_cap = 0;
    }
    if (mf->pred_out_cap > kMaxRetainedSFScratch) {
      mf->pred_out_buf = nil;
      mf->pred_out_cap = 0;
    }
  }
}

void PredictSurvivalForestCurveMetal(const SurvivalForestModel& model,
                                     const float* data_row_major,
                                     int64_t nrow,
                                     int32_t ncol,
                                     bool survival_mode,
                                     int32_t num_threads,
                                     double* out_curve) {
  if (nrow <= 0 || model.num_times <= 0) return;
  UploadSurvivalForestMetal(model);
  auto& ctx = metal::MetalContext::Instance();
  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("survival_forest", kSFMetalShaderSource, "sf_predict_curve_tiled_metal");

    MetalDeviceSurvivalForest* mf = model.metal_forest.get();
    id<MTLBuffer> leaf_buf = survival_mode ? mf->leaf_surv_buf : mf->leaf_chf_buf;
    const size_t M = static_cast<size_t>(model.num_times);
    const size_t max_chunk_bytes = std::min<size_t>(256ULL << 20, ctx.MaxBufferLength() / 4);
    const size_t per_row = (static_cast<size_t>(ncol) + M) * sizeof(float);
    const int64_t byte_chunk_rows = std::max<int64_t>(
        1, static_cast<int64_t>(max_chunk_bytes / std::max<size_t>(per_row, 4)));
    const int64_t tree_chunk_rows = std::max<int64_t>(1, 200000000LL / std::max<int64_t>(1, model.num_trees));
    const int64_t grid_work_per_row =
        std::max<int64_t>(1, static_cast<int64_t>(model.num_trees) * static_cast<int64_t>(M));
    const int64_t grid_chunk_rows = std::max<int64_t>(1, 1000000000LL / grid_work_per_row);
    const int64_t max_chunk_rows = std::min<int64_t>(byte_chunk_rows, std::min<int64_t>(tree_chunk_rows, grid_chunk_rows));

    std::lock_guard<std::mutex> scratch_lock(mf->scratch_mutex);

    for (int64_t start = 0; start < nrow; start += max_chunk_rows) {
      const int64_t chunk = std::min<int64_t>(max_chunk_rows, nrow - start);
      const size_t in_bytes = static_cast<size_t>(chunk) * static_cast<size_t>(ncol) * sizeof(float);
      const size_t out_bytes = static_cast<size_t>(chunk) * M * sizeof(float);
      const float* chunk_in = data_row_major + static_cast<size_t>(start) * static_cast<size_t>(ncol);

      id<MTLBuffer> in_buf = TryWrapPageAlignedNoCopySF(dev, chunk_in, in_bytes, ctx.MaxBufferLength());
      if (in_buf == nil) {
        EnsureSharedBuf(dev, &mf->pred_in_buf, &mf->pred_in_cap, in_bytes, "curve_in");
        std::memcpy([mf->pred_in_buf contents], chunk_in, in_bytes);
        in_buf = mf->pred_in_buf;
      }
      EnsureSharedBuf(dev, &mf->pred_out_buf, &mf->pred_out_cap, out_bytes, "curve_out");
      id<MTLBuffer> out_buf = mf->pred_out_buf;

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
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(chunk), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      CheckSFCmd(cmd, "PredictSurvivalForestCurveMetal");

      const auto* res = reinterpret_cast<const float*>([out_buf contents]);
      const size_t els = static_cast<size_t>(chunk) * M;
      double* dst = out_curve + static_cast<size_t>(start) * M;
      [[maybe_unused]] const int nthr = (num_threads > 0) ? num_threads : std::max(1, OMP_NUM_THREADS());
      OMP_INIT_EX();
      #pragma omp parallel for schedule(static) num_threads(nthr) if (els >= 131072)
      for (size_t i = 0; i < els; ++i) {
        OMP_LOOP_EX_BEGIN();
        dst[i] = static_cast<double>(res[i]);
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    }
    constexpr size_t kMaxRetainedSFScratch = 16ULL << 20;
    if (mf->pred_in_cap > kMaxRetainedSFScratch) {
      mf->pred_in_buf = nil;
      mf->pred_in_cap = 0;
    }
    if (mf->pred_out_cap > kMaxRetainedSFScratch) {
      mf->pred_out_buf = nil;
      mf->pred_out_cap = 0;
    }
  }
}

}  // namespace Falcata

#endif  // USE_METAL
