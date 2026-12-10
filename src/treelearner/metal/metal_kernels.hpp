/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_METAL_METAL_KERNELS_HPP_
#define FALCATA_SRC_TREELEARNER_METAL_METAL_KERNELS_HPP_

#include <cstdint>

namespace Falcata {
namespace metal {

// Shared host/device ABI structs (16-byte / 8-byte aligned).
struct MetalFeatMeta {
  uint32_t num_bin;
  uint32_t default_bin;
  uint32_t missing_mode;   // 0=Zero(>2), 1=NaN(>2), 2=None/<=2(def_left=1), 3=NaN<=2(def_left=0)
  uint32_t is_categorical; // 0 or 1
  float penalty;
  uint32_t pad[3];
};

struct MetalHistLeafDesc {
  uint32_t begin;
  uint32_t count;
  uint32_t hist_slot;
  uint32_t pad;
};

struct MetalSubPair {
  uint32_t parent_slot;   // holds parent histogram; becomes larger child in-place
  uint32_t smaller_slot;  // holds newly built smaller child histogram
};

struct MetalSplitLeafDesc {
  uint32_t hist_slot;
  uint32_t num_data;
  float tot_g_hi;
  float tot_g_lo;
  float tot_h_hi;
  float tot_h_lo;
  float parent_out_hi;
  float parent_out_lo;
};

struct MetalSplitOut {
  float gain_hi;
  float gain_lo;
  uint32_t bin_and_flag;  // bits 0..15: threshold bin, bit 16: default_left, bit 17: valid
  uint32_t left_count;
  int64_t left_g;
  int64_t left_h;
};

struct MetalHistDispatchParams {
  uint32_t total_N;
  uint32_t N_pad;
  uint32_t F_gpu;
  uint32_t F_pad;
  uint32_t num_active;
  uint32_t num_leaves;
  uint32_t blocks_per_task;
  uint32_t pad;
};

struct MetalSplitDispatchParams {
  uint32_t num_leaves;
  uint32_t num_active;
  uint32_t F_gpu;
  uint32_t min_data_in_leaf;
  float inv_scale_g_hi;
  float inv_scale_g_lo;
  float inv_scale_h_hi;
  float inv_scale_h_lo;
  float lambda_l1;
  float lambda_l2;
  float max_delta_step;
  float path_smooth;
  float min_sum_hessian;
  float min_gain_to_split;
  uint32_t pad[2];
};

inline const char* GetTreeLearnerMetalSource() {
  return R"MSL(
#include <metal_stdlib>
using namespace metal;

struct MetalFeatMeta {
  uint num_bin;
  uint default_bin;
  uint missing_mode;
  uint is_categorical;
  float penalty;
  uint pad0;
  uint pad1;
  uint pad2;
};

struct MetalHistLeafDesc {
  uint begin;
  uint count;
  uint hist_slot;
  uint pad;
};

struct MetalSubPair {
  uint parent_slot;
  uint smaller_slot;
};

struct MetalSplitLeafDesc {
  uint hist_slot;
  uint num_data;
  float tot_g_hi;
  float tot_g_lo;
  float tot_h_hi;
  float tot_h_lo;
  float parent_out_hi;
  float parent_out_lo;
};

struct MetalSplitOut {
  float gain_hi;
  float gain_lo;
  uint bin_and_flag;
  uint left_count;
  long left_g;
  long left_h;
};

struct MetalHistDispatchParams {
  uint total_N;
  uint N_pad;
  uint F_gpu;
  uint F_pad;
  uint num_active;
  uint num_leaves;
  uint blocks_per_task;
  uint pad;
};

struct MetalSplitDispatchParams {
  uint num_leaves;
  uint num_active;
  uint F_gpu;
  uint min_data_in_leaf;
  float inv_scale_g_hi;
  float inv_scale_g_lo;
  float inv_scale_h_hi;
  float inv_scale_h_lo;
  float lambda_l1;
  float lambda_l2;
  float max_delta_step;
  float path_smooth;
  float min_sum_hessian;
  float min_gain_to_split;
  uint pad0;
  uint pad1;
};

// ============================================================================
// 1. HISTOGRAM CONSTRUCTION KERNELS
// ============================================================================

// Contiguous root (N rows, column-major uchar4, 1-bank int32 flushed every 2048 rows -> long)
// Grid: (num_active * blocks_per_task, 1, 1), TG: 256
kernel void hist_col_vec4_long(
    device const uchar* col_bins [[buffer(0)]],
    device const int* grad_i [[buffer(1)]],
    device const int* hess_i [[buffer(2)]],
    device const uint* active_feats [[buffer(3)]],
    device long* out_g [[buffer(4)]],
    device long* out_h [[buffer(5)]],
    constant MetalHistDispatchParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup atomic_int tg_g[256];
  threadgroup atomic_int tg_h[256];
  threadgroup long tg_acc_g[256];
  threadgroup long tg_acc_h[256];

  if (tid < 256u) {
    atomic_store_explicit(&tg_g[tid], 0, memory_order_relaxed);
    atomic_store_explicit(&tg_h[tid], 0, memory_order_relaxed);
    tg_acc_g[tid] = 0L;
    tg_acc_h[tid] = 0L;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint act_idx = tgid / p.blocks_per_task;
  uint blk = tgid % p.blocks_per_task;
  uint feat = active_feats[act_idx];

  uint n4 = p.total_N / 4u;
  uint start4 = (uint)(((ulong)blk * n4) / p.blocks_per_task);
  uint end4 = (uint)(((ulong)(blk + 1u) * n4) / p.blocks_per_task);

  device const uchar* col = col_bins + (ulong)feat * p.N_pad;
  device const uint* col4 = (device const uint*)col;
  device const int4* grad4 = (device const int4*)grad_i;
  device const int4* hess4 = (device const int4*)hess_i;

  // Flush every 2 vec4 iterations (= 2 * 256 * 4 = 2048 rows -> max |sum| <= 2048 * 2^18 = 2^29 < 2^31)
  uint stride2 = tg_size * 2u;
  for (uint base4 = start4; base4 < end4; base4 += stride2) {
    for (uint sub = 0u; sub < 2u; ++sub) {
      uint i = base4 + sub * tg_size + tid;
      if (i < end4) {
        uint b4 = col4[i];
        int4 g4 = grad4[i];
        int4 h4 = hess4[i];
        atomic_fetch_add_explicit(&tg_g[b4 & 0xFFu], g4.x, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[b4 & 0xFFu], h4.x, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_g[(b4 >> 8) & 0xFFu], g4.y, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[(b4 >> 8) & 0xFFu], h4.y, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_g[(b4 >> 16) & 0xFFu], g4.z, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[(b4 >> 16) & 0xFFu], h4.z, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_g[b4 >> 24], g4.w, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[b4 >> 24], h4.w, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256u) {
      tg_acc_g[tid] += (long)atomic_exchange_explicit(&tg_g[tid], 0, memory_order_relaxed);
      tg_acc_h[tid] += (long)atomic_exchange_explicit(&tg_h[tid], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (blk + 1u == p.blocks_per_task) {
    uint tail_start = n4 * 4u;
    if (tail_start < p.total_N) {
      uint i = tail_start + tid;
      if (i < p.total_N) {
        uint b = (uint)col[i];
        atomic_fetch_add_explicit(&tg_g[b], grad_i[i], memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[b], hess_i[i], memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < 256u) {
        tg_acc_g[tid] += (long)atomic_load_explicit(&tg_g[tid], memory_order_relaxed);
        tg_acc_h[tid] += (long)atomic_load_explicit(&tg_h[tid], memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (tid < 256u) {
    ulong out_idx;
    if (p.blocks_per_task == 1u) {
      out_idx = (ulong)feat * 256ul + tid;
    } else {
      out_idx = ((ulong)act_idx * p.blocks_per_task + blk) * 256ul + tid;
    }
    out_g[out_idx] = tg_acc_g[tid];
    out_h[out_idx] = tg_acc_h[tid];
  }
}

// Contiguous root packed16x2 (for quant_mode="stochastic", |gq|<=127, hq<=255)
kernel void hist_col_vec4_packed16(
    device const uchar* col_bins [[buffer(0)]],
    device const uint* packed_gh [[buffer(1)]],
    device const uint* active_feats [[buffer(2)]],
    device long* out_g [[buffer(3)]],
    device long* out_h [[buffer(4)]],
    constant MetalHistDispatchParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup atomic_uint tg_gh[4 * 256];
  threadgroup long tg_acc_g[256];
  threadgroup long tg_acc_h[256];

  for (uint k = tid; k < 1024u; k += tg_size) {
    atomic_store_explicit(&tg_gh[k], 0u, memory_order_relaxed);
  }
  if (tid < 256u) {
    tg_acc_g[tid] = 0L;
    tg_acc_h[tid] = 0L;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint act_idx = tgid / p.blocks_per_task;
  uint blk = tgid % p.blocks_per_task;
  uint feat = active_feats[act_idx];

  uint n4 = p.total_N / 4u;
  uint start4 = (uint)(((ulong)blk * n4) / p.blocks_per_task);
  uint end4 = (uint)(((ulong)(blk + 1u) * n4) / p.blocks_per_task);

  device const uchar* col = col_bins + (ulong)feat * p.N_pad;
  device const uint* col4 = (device const uint*)col;
  device const uint4* pgh4 = (device const uint4*)packed_gh;
  uint bank = (tid & 3u) * 256u;

  for (uint base4 = start4; base4 < end4; base4 += tg_size) {
    uint i = base4 + tid;
    if (i < end4) {
      uint b4 = col4[i];
      uint4 gh4 = pgh4[i];
      atomic_fetch_add_explicit(&tg_gh[bank + (b4 & 0xFFu)], gh4.x, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_gh[bank + ((b4 >> 8) & 0xFFu)], gh4.y, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_gh[bank + ((b4 >> 16) & 0xFFu)], gh4.z, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_gh[bank + (b4 >> 24)], gh4.w, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256u) {
      long lg = 0L;
      long lh = 0L;
      for (uint bk = 0u; bk < 4u; ++bk) {
        uint s = atomic_exchange_explicit(&tg_gh[bk * 256u + tid], 0u, memory_order_relaxed);
        int g = (int)(short)(s & 0xFFFFu);
        uint h = (s - (uint)g) >> 16;
        lg += (long)g;
        lh += (long)h;
      }
      tg_acc_g[tid] += lg;
      tg_acc_h[tid] += lh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (blk + 1u == p.blocks_per_task) {
    uint tail_start = n4 * 4u;
    if (tail_start < p.total_N) {
      uint i = tail_start + tid;
      if (i < p.total_N) {
        atomic_fetch_add_explicit(&tg_gh[bank + (uint)col[i]], packed_gh[i], memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < 256u) {
        long lg = 0L;
        long lh = 0L;
        for (uint bk = 0u; bk < 4u; ++bk) {
          uint s = atomic_load_explicit(&tg_gh[bk * 256u + tid], memory_order_relaxed);
          int g = (int)(short)(s & 0xFFFFu);
          uint h = (s - (uint)g) >> 16;
          lg += (long)g;
          lh += (long)h;
        }
        tg_acc_g[tid] += lg;
        tg_acc_h[tid] += lh;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (tid < 256u) {
    ulong out_idx;
    if (p.blocks_per_task == 1u) {
      out_idx = (ulong)feat * 256ul + tid;
    } else {
      out_idx = ((ulong)act_idx * p.blocks_per_task + blk) * 256ul + tid;
    }
    out_g[out_idx] = tg_acc_g[tid];
    out_h[out_idx] = tg_acc_h[tid];
  }
}

// Single-leaf (or bagged root) indexed column-major histogram with multi-block support
kernel void hist_col_indexed_long(
    device const uchar* col_bins [[buffer(0)]],
    device const int* grad_i [[buffer(1)]],
    device const int* hess_i [[buffer(2)]],
    device const int* data_indices [[buffer(3)]],
    device const uint* active_feats [[buffer(4)]],
    device const MetalHistLeafDesc* leaves [[buffer(5)]],
    device long* out_g [[buffer(6)]],
    device long* out_h [[buffer(7)]],
    constant MetalHistDispatchParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup atomic_int tg_g[256];
  threadgroup atomic_int tg_h[256];
  threadgroup long tg_acc_g[256];
  threadgroup long tg_acc_h[256];

  if (tid < 256u) {
    atomic_store_explicit(&tg_g[tid], 0, memory_order_relaxed);
    atomic_store_explicit(&tg_h[tid], 0, memory_order_relaxed);
    tg_acc_g[tid] = 0L;
    tg_acc_h[tid] = 0L;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint task = tgid / p.blocks_per_task;
  uint blk = tgid % p.blocks_per_task;
  uint leaf_idx = task / p.num_active;
  uint act_idx = task % p.num_active;
  uint feat = active_feats[act_idx];
  MetalHistLeafDesc ld = leaves[leaf_idx];

  uint start = ld.begin + (uint)(((ulong)blk * ld.count) / p.blocks_per_task);
  uint end = ld.begin + (uint)(((ulong)(blk + 1u) * ld.count) / p.blocks_per_task);
  device const uchar* col = col_bins + (ulong)feat * p.N_pad;

  uint tile_stride = tg_size * 8u; // 2048 rows per flush
  for (uint base = start; base < end; base += tile_stride) {
    for (uint sub = 0u; sub < 8u; ++sub) {
      uint i = base + sub * tg_size + tid;
      if (i < end) {
        uint row = (uint)data_indices[i];
        uint b = (uint)col[row];
        atomic_fetch_add_explicit(&tg_g[b], grad_i[row], memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[b], hess_i[row], memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256u) {
      tg_acc_g[tid] += (long)atomic_exchange_explicit(&tg_g[tid], 0, memory_order_relaxed);
      tg_acc_h[tid] += (long)atomic_exchange_explicit(&tg_h[tid], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid < 256u) {
    ulong out_idx;
    if (p.blocks_per_task == 1u) {
      out_idx = ((ulong)ld.hist_slot * p.F_gpu + feat) * 256ul + tid;
    } else {
      out_idx = ((ulong)task * p.blocks_per_task + blk) * 256ul + tid;
    }
    out_g[out_idx] = tg_acc_g[tid];
    out_h[out_idx] = tg_acc_h[tid];
  }
}

// Level-batched Row-Major 8 active features per TG (16 KB tg memory, zero blit!)
// When blocks_per_task == 1: writes directly into hist_g/h[hist_slot][feat][bin] (overwrite on flush 0, += after).
// When blocks_per_task > 1: writes into partial_g/h[(task_feat * blocks_per_task + blk) * 256 + bin].
kernel void hist_row_level_8feat_long(
    device const uchar* row_bins [[buffer(0)]],
    device const int* grad_i [[buffer(1)]],
    device const int* hess_i [[buffer(2)]],
    device const int* data_indices [[buffer(3)]],
    device const uint* active_feats [[buffer(4)]],
    device const MetalHistLeafDesc* leaves [[buffer(5)]],
    device long* out_g [[buffer(6)]],
    device long* out_h [[buffer(7)]],
    constant MetalHistDispatchParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup atomic_int tg_g[8 * 256];
  threadgroup atomic_int tg_h[8 * 256];
  for (uint k = tid; k < 2048u; k += tg_size) {
    atomic_store_explicit(&tg_g[k], 0, memory_order_relaxed);
    atomic_store_explicit(&tg_h[k], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint fgroups = (p.num_active + 7u) / 8u;
  uint tg_task = tgid / p.blocks_per_task;
  uint blk = tgid % p.blocks_per_task;
  uint leaf_idx = tg_task / fgroups;
  uint fg = tg_task % fgroups;
  uint a0 = fg * 8u;
  uint nfeat = min(8u, p.num_active - a0);

  uint feats_local[8];
  for (uint df = 0u; df < nfeat; ++df) {
    feats_local[df] = active_feats[a0 + df];
  }

  MetalHistLeafDesc ld = leaves[leaf_idx];
  uint start = ld.begin + (uint)(((ulong)blk * ld.count) / p.blocks_per_task);
  uint end = ld.begin + (uint)(((ulong)(blk + 1u) * ld.count) / p.blocks_per_task);

  uint tile_stride = tg_size * 8u; // 2048 rows per flush
  uint flush_iter = 0u;

  if (start >= end) {
    // Empty range: still zero output on flush 0
    for (uint df = 0u; df < nfeat; ++df) {
      ulong base_out;
      if (p.blocks_per_task == 1u) {
        base_out = ((ulong)ld.hist_slot * p.F_gpu + feats_local[df]) * 256ul;
      } else {
        uint task_feat = leaf_idx * p.num_active + (a0 + df);
        base_out = ((ulong)task_feat * p.blocks_per_task + blk) * 256ul;
      }
      if (tid < 256u) {
        out_g[base_out + tid] = 0L;
        out_h[base_out + tid] = 0L;
      }
    }
    return;
  }

  for (uint base = start; base < end; base += tile_stride) {
    for (uint sub = 0u; sub < 8u; ++sub) {
      uint i = base + sub * tg_size + tid;
      if (i < end) {
        uint row = (uint)data_indices[i];
        int g = grad_i[row];
        int h = hess_i[row];
        device const uchar* rp = row_bins + (ulong)row * p.F_pad;
        if (nfeat == 8u) {
          for (uint df = 0u; df < 8u; ++df) {
            uint b = df * 256u + (uint)rp[feats_local[df]];
            atomic_fetch_add_explicit(&tg_g[b], g, memory_order_relaxed);
            atomic_fetch_add_explicit(&tg_h[b], h, memory_order_relaxed);
          }
        } else {
          for (uint df = 0u; df < nfeat; ++df) {
            uint b = df * 256u + (uint)rp[feats_local[df]];
            atomic_fetch_add_explicit(&tg_g[b], g, memory_order_relaxed);
            atomic_fetch_add_explicit(&tg_h[b], h, memory_order_relaxed);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 256u) {
      for (uint df = 0u; df < nfeat; ++df) {
        long vg = (long)atomic_exchange_explicit(&tg_g[df * 256u + tid], 0, memory_order_relaxed);
        long vh = (long)atomic_exchange_explicit(&tg_h[df * 256u + tid], 0, memory_order_relaxed);
        ulong base_out;
        if (p.blocks_per_task == 1u) {
          base_out = ((ulong)ld.hist_slot * p.F_gpu + feats_local[df]) * 256ul + tid;
        } else {
          uint task_feat = leaf_idx * p.num_active + (a0 + df);
          base_out = ((ulong)task_feat * p.blocks_per_task + blk) * 256ul + tid;
        }
        if (flush_iter == 0u) {
          out_g[base_out] = vg;
          out_h[base_out] = vh;
        } else {
          out_g[base_out] += vg;
          out_h[base_out] += vh;
        }
      }
    }
    flush_iter++;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Deterministic fixed-order reduction of B partials -> hist_g/h[hist_slot][feat][bin]
// Grid: (num_leaves * num_active, 1, 1), TG: 256
kernel void reduce_partials_long(
    device const long* partial_g [[buffer(0)]],
    device const long* partial_h [[buffer(1)]],
    device const uint* active_feats [[buffer(2)]],
    device const MetalHistLeafDesc* leaves [[buffer(3)]],
    device long* hist_g [[buffer(4)]],
    device long* hist_h [[buffer(5)]],
    constant MetalHistDispatchParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  uint leaf_idx = tgid / p.num_active;
  uint act_idx = tgid % p.num_active;
  uint feat = active_feats[act_idx];
  uint slot = leaves[leaf_idx].hist_slot;

  long sg = 0L;
  long sh = 0L;
  ulong base = (ulong)tgid * p.blocks_per_task * 256ul + tid;
  for (uint b = 0u; b < p.blocks_per_task; ++b) {
    sg += partial_g[base + (ulong)b * 256ul];
    sh += partial_h[base + (ulong)b * 256ul];
  }
  ulong out_idx = ((ulong)slot * p.F_gpu + feat) * 256ul + tid;
  hist_g[out_idx] = sg;
  hist_h[out_idx] = sh;
}

// In-place sibling histogram subtraction: parent_slot -= smaller_slot
// Grid: (num_pairs * num_active, 1, 1), TG: 256
kernel void hist_subtract_long(
    device long* hist_g [[buffer(0)]],
    device long* hist_h [[buffer(1)]],
    device const uint* active_feats [[buffer(2)]],
    device const MetalSubPair* pairs [[buffer(3)]],
    constant uint& num_active [[buffer(4)]],
    constant uint& F_gpu [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  uint pair_idx = tgid / num_active;
  uint act_idx = tgid % num_active;
  uint feat = active_feats[act_idx];
  MetalSubPair sp = pairs[pair_idx];

  ulong p_idx = ((ulong)sp.parent_slot * F_gpu + feat) * 256ul + tid;
  ulong s_idx = ((ulong)sp.smaller_slot * F_gpu + feat) * 256ul + tid;
  hist_g[p_idx] -= hist_g[s_idx];
  hist_h[p_idx] -= hist_h[s_idx];
}

// ============================================================================
// 2. DOUBLE-DOUBLE + SIMDGROUP NUMERICAL BEST SPLIT FINDER
// ============================================================================

struct dd {
  float hi;
  float lo;
};

inline dd dd_make(float x) {
  return {x, 0.0f};
}

inline dd dd_from_long(long x) {
  float hi = (float)x;
  float lo = (float)(x - (long)hi);
  return {hi, lo};
}

inline dd dd_add(dd a, dd b) {
  float s = a.hi + b.hi;
  float v = s - a.hi;
  float e = (a.hi - (s - v)) + (b.hi - v) + a.lo + b.lo;
  float z = s + e;
  return {z, (s - z) + e};
}

inline dd dd_sub(dd a, dd b) {
  return dd_add(a, {-b.hi, -b.lo});
}

inline dd dd_mul(dd a, dd b) {
  float p = a.hi * b.hi;
  float e = fma(a.hi, b.hi, -p) + a.hi * b.lo + a.lo * b.hi;
  float z = p + e;
  return {z, (p - z) + e};
}

inline dd dd_div(dd a, dd b) {
  float q1 = a.hi / b.hi;
  dd r = dd_sub(a, dd_mul(b, {q1, 0.0f}));
  float q2 = r.hi / b.hi;
  r = dd_sub(r, dd_mul(b, {q2, 0.0f}));
  float q3 = r.hi / b.hi;
  dd s = dd_add({q1, 0.0f}, {q2, 0.0f});
  return dd_add(s, {q3, 0.0f});
}

inline bool dd_gt(dd a, dd b) {
  return (a.hi > b.hi) || (a.hi == b.hi && a.lo > b.lo);
}

inline bool dd_ge(dd a, dd b) {
  return (a.hi > b.hi) || (a.hi == b.hi && a.lo >= b.lo);
}

inline dd dd_abs(dd a) {
  return (a.hi < 0.0f) ? dd{-a.hi, -a.lo} : a;
}

inline dd dd_neg(dd a) {
  return {-a.hi, -a.lo};
}

inline dd dd_threshold_l1(dd s, float l1) {
  bool neg = (s.hi < 0.0f);
  dd ab = neg ? dd_neg(s) : s;
  dd d = dd_sub(ab, dd_make(l1));
  if (d.hi <= 0.0f) return {0.0f, 0.0f};
  return neg ? dd_neg(d) : d;
}

inline dd dd_leaf_output(dd sum_g, dd sum_h, float l1, float l2,
                          float max_delta, float path_smooth,
                          uint cnt, dd parent_out) {
  dd g = (l1 > 0.0f) ? dd_threshold_l1(sum_g, l1) : sum_g;
  dd denom = dd_add(sum_h, dd_make(l2));
  if (denom.hi <= 0.0f) denom = {1e-15f, 0.0f};
  dd ret = dd_div(dd_neg(g), denom);
  if (max_delta > 0.0f) {
    if (ret.hi > max_delta) ret = {max_delta, 0.0f};
    else if (ret.hi < -max_delta) ret = {-max_delta, 0.0f};
  }
  if (path_smooth > 1e-15f) {
    dd ps = dd_make(path_smooth);
    dd ratio = dd_div(dd_make((float)cnt), ps);
    dd denom_ps = dd_add(ratio, dd_make(1.0f));
    dd t1 = dd_div(dd_mul(ret, ratio), denom_ps);
    dd t2 = dd_div(parent_out, denom_ps);
    ret = dd_add(t1, t2);
  }
  return ret;
}

inline dd dd_leaf_gain(dd sum_g, dd sum_h, float l1, float l2,
                        float max_delta, float path_smooth,
                        uint cnt, dd parent_out) {
  if (max_delta <= 0.0f && path_smooth <= 1e-15f) {
    dd g = (l1 > 0.0f) ? dd_threshold_l1(sum_g, l1) : sum_g;
    dd denom = dd_add(sum_h, dd_make(l2));
    if (denom.hi <= 0.0f) denom = {1e-15f, 0.0f};
    return dd_div(dd_mul(g, g), denom);
  }
  dd out = dd_leaf_output(sum_g, sum_h, l1, l2, max_delta, path_smooth, cnt, parent_out);
  dd g = (l1 > 0.0f) ? dd_threshold_l1(sum_g, l1) : sum_g;
  dd denom = dd_add(sum_h, dd_make(l2));
  if (denom.hi <= 0.0f) denom = {1e-15f, 0.0f};
  dd term1 = dd_mul(dd_make(2.0f), dd_mul(g, out));
  dd term2 = dd_mul(denom, dd_mul(out, out));
  return dd_neg(dd_add(term1, term2));
}

inline long sg_shuffle_up_long(long v, ushort delta) {
  uint2 u = simd_shuffle_up(as_type<uint2>(v), delta);
  return as_type<long>(u);
}

inline long sg_shuffle_long(long v, ushort lane) {
  uint2 u = simd_shuffle(as_type<uint2>(v), lane);
  return as_type<long>(u);
}

// 1 simdgroup (32 threads) per (leaf_task, active_feat), 8 bins/thread, ZERO barriers!
// Launch with sg_per_tg = 4 (128 threads/TG) or 8 (256 threads/TG).
kernel void split_find_numerical_simdgroup(
    device const long* hist_g [[buffer(0)]],
    device const long* hist_h [[buffer(1)]],
    device const uint* active_feats [[buffer(2)]],
    device const MetalFeatMeta* feat_meta [[buffer(3)]],
    device const MetalSplitLeafDesc* leaves [[buffer(4)]],
    device MetalSplitOut* out_splits [[buffer(5)]],
    constant MetalSplitDispatchParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  uint sg_per_tg = tg_size >> 5;
  uint sg_in_tg = tid >> 5;
  uint lane = tid & 31u;
  uint lf = tgid * sg_per_tg + sg_in_tg;
  uint total_tasks = p.num_leaves * p.num_active;
  if (lf >= total_tasks) return;

  uint leaf_idx = lf / p.num_active;
  uint act_idx = lf % p.num_active;
  uint feat = active_feats[act_idx];
  MetalFeatMeta fm = feat_meta[feat];
  if (fm.is_categorical != 0u || fm.num_bin <= 1u) {
    if (lane == 0u) {
      out_splits[lf] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L};
    }
    return;
  }

  MetalSplitLeafDesc ld = leaves[leaf_idx];
  ulong hist_base = ((ulong)ld.hist_slot * p.F_gpu + feat) * 256ul + lane * 8u;

  long g[8], h[8];
  long lg = 0L, lh = 0L;
  for (uint k = 0u; k < 8u; ++k) {
    uint b = lane * 8u + k;
    if (b < fm.num_bin) {
      g[k] = hist_g[hist_base + k];
      h[k] = hist_h[hist_base + k];
    } else {
      g[k] = 0L;
      h[k] = 0L;
    }
    lg += g[k];
    lh += h[k];
  }

  // Exact 64-bit inclusive prefix scan across 32 lanes via 5 shuffles
  long inc_g = lg;
  long inc_h = lh;
  for (ushort d = 1u; d <= 16u; d <<= 1) {
    long ug = sg_shuffle_up_long(inc_g, d);
    long uh = sg_shuffle_up_long(inc_h, d);
    if (lane >= d) {
      inc_g += ug;
      inc_h += uh;
    }
  }
  long ex_g = inc_g - lg;
  long ex_h = inc_h - lh;
  long tot_g_i = sg_shuffle_long(inc_g, 31u);
  long tot_h_i = sg_shuffle_long(inc_h, 31u);

  dd inv_g = {p.inv_scale_g_hi, p.inv_scale_g_lo};
  dd inv_h = {p.inv_scale_h_hi, p.inv_scale_h_lo};
  dd tot_g_d = dd_mul(dd_from_long(tot_g_i), inv_g);
  dd tot_h_d = dd_mul(dd_from_long(tot_h_i), inv_h);
  // Use host exact total if available and consistent, or bin total for exactness
  dd tot_h_eff = dd_add(tot_h_d, {0.0f, 1e-15f});
  dd parent_out = {ld.parent_out_hi, ld.parent_out_lo};

  // Count estimation using CPU RoundInt(hess * num_data / sum_hessian)
  float tot_h_f = max(tot_h_d.hi, 1e-15f);
  float cnt_factor = (float)ld.num_data / tot_h_f;
  uint c_bin[8];
  uint lc_sum = 0u;
  for (uint k = 0u; k < 8u; ++k) {
    uint b = lane * 8u + k;
    if (b < fm.num_bin) {
      float bh = (float)h[k] * p.inv_scale_h_hi;
      float prod = bh * cnt_factor;
      uint c = (prod >= 0.0f) ? (uint)(prod + 0.5f) : 0u;
      c_bin[k] = c;
      lc_sum += c;
    } else {
      c_bin[k] = 0u;
    }
  }
  uint ex_cnt = simd_prefix_exclusive_sum(lc_sum);

  // Fetch special bin (default_bin for Zero mode, or num_bin-1 for NaN mode)
  uint special_bin = (fm.missing_mode == 0u) ? fm.default_bin : (fm.num_bin - 1u);
  ushort sp_lane = (ushort)(special_bin >> 3);
  uint sp_k = special_bin & 7u;
  long sp_g_cand = 0L, sp_h_cand = 0L;
  uint sp_c_cand = 0u;
  if (lane == sp_lane) {
    sp_g_cand = g[sp_k];
    sp_h_cand = h[sp_k];
    sp_c_cand = c_bin[sp_k];
  }
  long sp_g = sg_shuffle_long(sp_g_cand, sp_lane);
  long sp_h = sg_shuffle_long(sp_h_cand, sp_lane);
  uint sp_c = simd_shuffle(sp_c_cand, sp_lane);

  dd min_gain_shift = dd_add(
      dd_leaf_gain(tot_g_d, tot_h_eff, p.lambda_l1, p.lambda_l2,
                   p.max_delta_step, p.path_smooth, ld.num_data, parent_out),
      dd_make(p.min_gain_to_split));
  dd min_h_dd = dd_make(p.min_sum_hessian);

  dd best_gain = {-1e30f, 0.0f};
  uint best_bin = 0u;
  uint best_def_left = (fm.missing_mode != 3u) ? 1u : 0u;
  uint best_lcnt = 0u;
  long best_lg = 0L;
  long best_lh = 0L;
  bool any_found = false;

  long run_g = ex_g;
  long run_h = ex_h;
  uint run_cnt = ex_cnt;

  for (uint k = 0u; k < 8u; ++k) {
    run_g += g[k];
    run_h += h[k];
    run_cnt += c_bin[k];
    uint bin = lane * 8u + k;
    if (bin + 1u >= fm.num_bin) continue;

    // Evaluate up to 2 directions: dir 0 = default_left=true, dir 1 = default_left=false
    uint num_dirs = (fm.missing_mode <= 1u) ? 2u : 1u;
    for (uint dir = 0u; dir < num_dirs; ++dir) {
      bool def_left = (fm.missing_mode <= 1u) ? (dir == 0u) : (fm.missing_mode == 2u);
      long lg_cand = run_g;
      long lh_cand = run_h;
      uint lcnt_cand = run_cnt;

      if (fm.missing_mode == 0u) {
        if (def_left) {
          if (bin + 1u == fm.default_bin) continue;
          if (bin < fm.default_bin) {
            lg_cand += sp_g;
            lh_cand += sp_h;
            lcnt_cand += sp_c;
          }
        } else {
          if (bin == fm.default_bin) continue;
          if (bin > fm.default_bin) {
            lg_cand -= sp_g;
            lh_cand -= sp_h;
            lcnt_cand = (lcnt_cand >= sp_c) ? (lcnt_cand - sp_c) : 0u;
          }
        }
      } else if (fm.missing_mode == 1u) {
        if (bin + 2u >= fm.num_bin) continue; // NaN bin (num_bin-1) is excluded from thresholds
        if (def_left) {
          lg_cand += sp_g;
          lh_cand += sp_h;
          lcnt_cand += sp_c;
        }
      }

      if (lcnt_cand < p.min_data_in_leaf) continue;
      uint rcnt_cand = (ld.num_data >= lcnt_cand) ? (ld.num_data - lcnt_cand) : 0u;
      if (rcnt_cand < p.min_data_in_leaf) continue;

      dd lh_d = dd_mul(dd_from_long(lh_cand), inv_h);
      dd rh_d = dd_mul(dd_from_long(tot_h_i - lh_cand), inv_h);
      if (!dd_ge(lh_d, min_h_dd) || !dd_ge(rh_d, min_h_dd)) continue;

      dd lg_d = dd_mul(dd_from_long(lg_cand), inv_g);
      dd rg_d = dd_mul(dd_from_long(tot_g_i - lg_cand), inv_g);

      dd split_gain = dd_add(
          dd_leaf_gain(lg_d, lh_d, p.lambda_l1, p.lambda_l2,
                       p.max_delta_step, p.path_smooth, lcnt_cand, parent_out),
          dd_leaf_gain(rg_d, rh_d, p.lambda_l1, p.lambda_l2,
                       p.max_delta_step, p.path_smooth, rcnt_cand, parent_out));
      dd net_gain = dd_sub(split_gain, min_gain_shift);
      if (net_gain.hi <= 0.0f && (net_gain.hi < 0.0f || net_gain.lo <= 0.0f)) continue;

      // Tie-break: higher net_gain; on exact tie: def_left=true beats false;
      // for def_left=true higher bin beats lower (reverse scan), for def_left=false lower bin wins.
      bool better = !any_found || dd_gt(net_gain, best_gain);
      if (!better && net_gain.hi == best_gain.hi && net_gain.lo == best_gain.lo) {
        if ((uint)def_left != best_def_left) {
          better = def_left;
        } else if (def_left) {
          better = (bin > best_bin);
        } else {
          better = (bin < best_bin);
        }
      }
      if (better) {
        any_found = true;
        best_gain = net_gain;
        best_bin = bin;
        best_def_left = def_left ? 1u : 0u;
        best_lcnt = lcnt_cand;
        best_lg = lg_cand;
        best_lh = lh_cand;
      }
    }
  }

  // Simdgroup reduction across 32 lanes
  for (ushort mask = 16u; mask >= 1u; mask >>= 1) {
    float o_ghi = simd_shuffle_xor(best_gain.hi, mask);
    float o_glo = simd_shuffle_xor(best_gain.lo, mask);
    uint o_found = simd_shuffle_xor(any_found ? 1u : 0u, mask);
    uint o_bin = simd_shuffle_xor(best_bin, mask);
    uint o_dl = simd_shuffle_xor(best_def_left, mask);
    uint o_lcnt = simd_shuffle_xor(best_lcnt, mask);
    long o_lg = as_type<long>(simd_shuffle_xor(as_type<uint2>(best_lg), mask));
    long o_lh = as_type<long>(simd_shuffle_xor(as_type<uint2>(best_lh), mask));

    if (o_found != 0u) {
      dd og = {o_ghi, o_glo};
      bool take = !any_found || dd_gt(og, best_gain);
      if (!take && og.hi == best_gain.hi && og.lo == best_gain.lo) {
        if (o_dl != best_def_left) {
          take = (o_dl > best_def_left);
        } else if (o_dl != 0u) {
          take = (o_bin > best_bin);
        } else {
          take = (o_bin < best_bin);
        }
      }
      if (take) {
        any_found = true;
        best_gain = og;
        best_bin = o_bin;
        best_def_left = o_dl;
        best_lcnt = o_lcnt;
        best_lg = o_lg;
        best_lh = o_lh;
      }
    }
  }

  if (lane == 0u) {
    if (any_found) {
      dd pen = dd_mul(best_gain, dd_make(fm.penalty));
      uint bf = (best_bin & 0xFFFFu) | ((best_def_left & 1u) << 16) | (1u << 17);
      out_splits[lf] = {pen.hi, pen.lo, bf, best_lcnt, best_lg, best_lh};
    } else {
      out_splits[lf] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L};
    }
  }
}
)MSL";
}

}  // namespace metal
}  // namespace Falcata

#endif  // FALCATA_SRC_TREELEARNER_METAL_METAL_KERNELS_HPP_
