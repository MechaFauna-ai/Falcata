/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/ebm.h>

#ifdef USE_METAL

#include <Falcata/utils/log.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "../../metal/metal_context.hpp"

namespace Falcata {
namespace metal_ebm {

namespace {

constexpr int32_t kMaxMetalClasses = 16;
constexpr int32_t kMaxMetalLeaves = 64;
constexpr int32_t kRoundBatchSize = 16;

inline uint64_t SplitMix64Metal(uint64_t* state) {
  uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

inline void BuildRoundOrderMetal(int32_t n_terms,
                                 int32_t round,
                                 uint64_t seed_salt,
                                 bool shuffle,
                                 std::vector<int32_t>* out_ord) {
  out_ord->resize(static_cast<size_t>(n_terms));
  std::iota(out_ord->begin(), out_ord->end(), int32_t{0});
  if (shuffle && n_terms > 1) {
    uint64_t rng = seed_salt ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(round + 1));
    for (int32_t i = n_terms - 1; i > 0; --i) {
      const int32_t j = static_cast<int32_t>(SplitMix64Metal(&rng) % static_cast<uint64_t>(i + 1));
      std::swap((*out_ord)[static_cast<size_t>(i)], (*out_ord)[static_cast<size_t>(j)]);
    }
  }
}

struct alignas(16) MetalEBMMainStepParams {
  uint32_t nrow;
  uint32_t num_bags;
  uint32_t num_classes;
  uint32_t objective;
  uint32_t feat_idx;
  uint32_t num_bins;
  uint32_t bin_offset;
  uint32_t total_main_bins;
  uint32_t is_categorical;
  int32_t monotone;
  uint32_t max_leaves;
  uint32_t min_samples_leaf;
  float min_hessian_leaf;
  float l2_reg;
  float learning_rate;
  uint32_t num_tiles;
};
static_assert(sizeof(MetalEBMMainStepParams) == 64, "MetalEBMMainStepParams must be 64 bytes");

struct alignas(16) MetalEBMInterStepParams {
  uint32_t nrow;
  uint32_t num_bags;
  uint32_t num_classes;
  uint32_t objective;
  uint32_t pair_idx;
  uint32_t bins_a;
  uint32_t bins_b;
  uint32_t cell_offset;
  uint32_t total_inter_cells;
  uint32_t max_leaves;
  uint32_t min_samples_leaf;
  uint32_t num_tiles;
  float min_hessian_leaf;
  float l2_reg;
  float learning_rate;
  uint32_t pad0;
};
static_assert(sizeof(MetalEBMInterStepParams) == 64, "MetalEBMInterStepParams must be 64 bytes");

struct alignas(16) MetalEBMBagState {
  float best_val_loss;
  int32_t best_round;
  int32_t no_improve;
  uint32_t active;
};
static_assert(sizeof(MetalEBMBagState) == 16, "MetalEBMBagState must be 16 bytes");

struct alignas(16) MetalEBMValParams {
  uint32_t nrow;
  uint32_t num_bags;
  uint32_t num_classes;
  uint32_t objective;
  uint32_t shape_len;
  int32_t cur_round;
  int32_t early_stopping_rounds;
  uint32_t pad0;
};
static_assert(sizeof(MetalEBMValParams) == 32, "MetalEBMValParams must be 32 bytes");

struct alignas(16) MetalEBMFastParams {
  uint32_t nrow;
  uint32_t npairs;
  uint32_t num_classes;
  uint32_t min_samples_leaf;
  float min_hessian_leaf;
  float l2_reg;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(MetalEBMFastParams) == 32, "MetalEBMFastParams must be 32 bytes");

struct alignas(8) MetalEBMPairMeta {
  int32_t fi;
  int32_t fj;
  int32_t bins_a;
  int32_t bins_b;
};
static_assert(sizeof(MetalEBMPairMeta) == 16, "MetalEBMPairMeta must be 16 bytes");

struct alignas(16) MetalEBMFeatMeta {
  uint32_t is_categorical;
  uint32_t num_main_bins;
  uint32_t edge_offset;
  uint32_t num_edges;
  uint32_t m2i_offset;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(MetalEBMFeatMeta) == 32, "MetalEBMFeatMeta must be 32 bytes");

struct alignas(16) MetalEBMTermMeta {
  uint32_t arity;
  uint32_t f0;
  uint32_t f1;
  uint32_t dim1;
  uint32_t score_offset;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(MetalEBMTermMeta) == 32, "MetalEBMTermMeta must be 32 bytes");

struct alignas(16) MetalEBMPredictParams {
  uint32_t nrow;
  uint32_t ncol;
  uint32_t num_terms;
  uint32_t num_classes;
  uint32_t objective;
  uint32_t raw_score;
  uint32_t explain_local;
  uint32_t pad0;
};
static_assert(sizeof(MetalEBMPredictParams) == 32, "MetalEBMPredictParams must be 32 bytes");

static const char* const kEBMMetalShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant float kHessFloor = 1e-16f;
constant float kMinDenom = 1e-20f;
constant float kSplitGainEps = 1e-12f;

struct MetalEBMMainStepParams {
  uint nrow;
  uint num_bags;
  uint num_classes;
  uint objective;
  uint feat_idx;
  uint num_bins;
  uint bin_offset;
  uint total_main_bins;
  uint is_categorical;
  int monotone;
  uint max_leaves;
  uint min_samples_leaf;
  float min_hessian_leaf;
  float l2_reg;
  float learning_rate;
  uint num_tiles;
};

struct MetalEBMInterStepParams {
  uint nrow;
  uint num_bags;
  uint num_classes;
  uint objective;
  uint pair_idx;
  uint bins_a;
  uint bins_b;
  uint cell_offset;
  uint total_inter_cells;
  uint max_leaves;
  uint min_samples_leaf;
  uint num_tiles;
  float min_hessian_leaf;
  float l2_reg;
  float learning_rate;
  uint pad0;
};

struct MetalEBMBagState {
  float best_val_loss;
  int best_round;
  int no_improve;
  uint active;
};

struct MetalEBMValParams {
  uint nrow;
  uint num_bags;
  uint num_classes;
  uint objective;
  uint shape_len;
  int cur_round;
  int early_stopping_rounds;
  uint pad0;
};

struct MetalEBMFastParams {
  uint nrow;
  uint npairs;
  uint num_classes;
  uint min_samples_leaf;
  float min_hessian_leaf;
  float l2_reg;
  uint pad0;
  uint pad1;
};

struct MetalEBMPairMeta {
  int fi;
  int fj;
  int bins_a;
  int bins_b;
};

struct MetalEBMFeatMeta {
  uint is_categorical;
  uint num_main_bins;
  uint edge_offset;
  uint num_edges;
  uint m2i_offset;
  uint pad0;
  uint pad1;
  uint pad2;
};

struct MetalEBMTermMeta {
  uint arity;
  uint f0;
  uint f1;
  uint dim1;
  uint score_offset;
  uint pad0;
  uint pad1;
  uint pad2;
};

struct MetalEBMPredictParams {
  uint nrow;
  uint ncol;
  uint num_terms;
  uint num_classes;
  uint objective;
  uint raw_score;
  uint explain_local;
  uint pad0;
};

inline float ebm_sigmoid(float x) {
  if (x >= 0.0f) {
    float z = exp(-x);
    return 1.0f / (1.0f + z);
  }
  float z = exp(x);
  return z / (1.0f + z);
}

inline float ebm_binary_logloss(float s, float y) {
  if (s >= 0.0f) {
    return (1.0f - y) * s + log(1.0f + exp(-s));
  }
  return -y * s + log(1.0f + exp(s));
}

inline float leaf_obj(float g, float h, float l2, float v) {
  return -(2.0f * g * v + (h + l2) * v * v);
}

inline float clamp_f(float x, float lo, float hi) {
  return min(max(x, lo), hi);
}

inline void tg_atomic_add_f32(threadgroup atomic_uint* addr, float val) {
  if (val == 0.0f) return;
  uint expected = atomic_load_explicit(addr, memory_order_relaxed);
  while (!atomic_compare_exchange_weak_explicit(
             addr, &expected, as_type<uint>(as_type<float>(expected) + val),
             memory_order_relaxed, memory_order_relaxed)) {}
}

inline void dev_atomic_add_f32(device atomic_uint* addr, float val) {
  if (val == 0.0f) return;
  uint expected = atomic_load_explicit(addr, memory_order_relaxed);
  while (!atomic_compare_exchange_weak_explicit(
             addr, &expected, as_type<uint>(as_type<float>(expected) + val),
             memory_order_relaxed, memory_order_relaxed)) {}
}

// =========================================================================
// Stage 1: Main-effect 1D histogram + tree fit + score update
// =========================================================================

kernel void ebm_zero_hist_1d(
    device float* hist_g [[buffer(0)]],
    device float* hist_h [[buffer(1)]],
    device uint* hist_c [[buffer(2)]],
    constant MetalEBMMainStepParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  const uint total_c = p.num_bags * 256u;
  const uint total_gh = p.num_bags * p.num_classes * 256u;
  if (gid < total_c) hist_c[gid] = 0u;
  if (gid < total_gh) {
    hist_g[gid] = 0.0f;
    hist_h[gid] = 0.0f;
  }
}

kernel void ebm_hist_1d_accum(
    device const uchar* x_main [[buffer(0)]],
    device const float* labels [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device const uchar* bag_is_train [[buffer(3)]],
    device const float* scores [[buffer(4)]],
    device const MetalEBMBagState* bag_state [[buffer(5)]],
    device atomic_uint* hist_g [[buffer(6)]],
    device atomic_uint* hist_h [[buffer(7)]],
    device atomic_uint* hist_c [[buffer(8)]],
    constant MetalEBMMainStepParams& p [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]) {
  const uint tid = tid2.x;
  const uint tg_size = tg_size2.x;
  const uint tile = tg_id.x;
  const uint bag = tg_id.y;
  if (bag >= p.num_bags || bag_state[bag].active == 0u) return;

  threadgroup atomic_uint tg_g[256];
  threadgroup atomic_uint tg_h[256];
  threadgroup atomic_uint tg_c[256];

  const uint B = p.num_bins;
  const uint C = p.num_classes;
  const ulong nrow = ulong(p.nrow);
  const uint tile_rows = (p.nrow + p.num_tiles - 1u) / p.num_tiles;
  const uint r_start = tile * tile_rows;
  const uint r_end = min(p.nrow, r_start + tile_rows);

  device const uchar* x_col = x_main + ulong(p.feat_idx) * nrow;
  device const uchar* is_train = bag_is_train + ulong(bag) * nrow;
  device const float* bag_scores = scores + ulong(bag) * ulong(C) * nrow;

  if (C == 1u) {
    if (tid < B) {
      atomic_store_explicit(&tg_g[tid], 0u, memory_order_relaxed);
      atomic_store_explicit(&tg_h[tid], 0u, memory_order_relaxed);
      atomic_store_explicit(&tg_c[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = r_start + tid; r < r_end; r += tg_size) {
      if (is_train[r] == 0u) continue;
      float w = weights[r];
      if (!(w > 0.0f)) continue;
      uint b = uint(x_col[r]);
      float s = bag_scores[r];
      float y = labels[r];
      float g, h;
      if (p.objective == 0u) {
        g = w * (s - y);
        h = w;
      } else {
        float pr = ebm_sigmoid(s);
        g = w * (pr - y);
        h = w * max(pr * (1.0f - pr), kHessFloor);
      }
      tg_atomic_add_f32(&tg_g[b], g);
      tg_atomic_add_f32(&tg_h[b], h);
      atomic_fetch_add_explicit(&tg_c[b], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < B) {
      uint c_val = atomic_load_explicit(&tg_c[tid], memory_order_relaxed);
      if (c_val > 0u) {
        float gv = as_type<float>(atomic_load_explicit(&tg_g[tid], memory_order_relaxed));
        float hv = as_type<float>(atomic_load_explicit(&tg_h[tid], memory_order_relaxed));
        dev_atomic_add_f32(&hist_g[ulong(bag) * 256ul + tid], gv);
        dev_atomic_add_f32(&hist_h[ulong(bag) * 256ul + tid], hv);
        atomic_fetch_add_explicit(&hist_c[ulong(bag) * 256ul + tid], c_val, memory_order_relaxed);
      }
    }
  } else {
    // Multiclass (C <= 16): accumulate directly into global per-bag atomic histograms
    // with threadgroup count accumulation to keep threadgroup memory small.
    if (tid < B) {
      atomic_store_explicit(&tg_c[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = r_start + tid; r < r_end; r += tg_size) {
      if (is_train[r] == 0u) continue;
      float w = weights[r];
      if (!(w > 0.0f)) continue;
      uint b = uint(x_col[r]);
      atomic_fetch_add_explicit(&tg_c[b], 1u, memory_order_relaxed);

      float max_s = -INFINITY;
      for (uint c = 0u; c < C; ++c) {
        float sc = bag_scores[ulong(c) * nrow + r];
        if (sc > max_s) max_s = sc;
      }
      float exps[16];
      float sum_e = 0.0f;
      for (uint c = 0u; c < C; ++c) {
        float e = exp(bag_scores[ulong(c) * nrow + r] - max_s);
        exps[c] = e;
        sum_e += e;
      }
      int yc = int(rint(labels[r]));
      float inv_s = 1.0f / sum_e;
      for (uint c = 0u; c < C; ++c) {
        float pr = exps[c] * inv_s;
        float g = w * (pr - (int(c) == yc ? 1.0f : 0.0f));
        float h = w * max(2.0f * pr * (1.0f - pr), kHessFloor);
        ulong idx = (ulong(bag) * ulong(C) + ulong(c)) * 256ul + ulong(b);
        dev_atomic_add_f32(&hist_g[idx], g);
        dev_atomic_add_f32(&hist_h[idx], h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < B) {
      uint c_val = atomic_load_explicit(&tg_c[tid], memory_order_relaxed);
      if (c_val > 0u) {
        atomic_fetch_add_explicit(&hist_c[ulong(bag) * 256ul + tid], c_val, memory_order_relaxed);
      }
    }
  }
}

struct Leaf1DMetal {
  int lo;
  int hi;
  bool has_missing;
  bool missing_only;
  float g;
  float h;
  uint cnt;
  float bound_lo;
  float bound_hi;
  float val;
};

kernel void ebm_fit_1d_tree(
    device const float* hist_g_all [[buffer(0)]],
    device const float* hist_h_all [[buffer(1)]],
    device const uint* hist_c_all [[buffer(2)]],
    device const MetalEBMBagState* bag_state [[buffer(3)]],
    device float* cur_shape [[buffer(4)]],
    device float* delta_out [[buffer(5)]],
    constant MetalEBMMainStepParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]]) {
  const uint tid = tid2.x;
  if (tid != 0u) return;
  const uint c = tg_id.x;
  const uint bag = tg_id.y;
  if (c >= p.num_classes || bag >= p.num_bags || bag_state[bag].active == 0u) return;

  threadgroup int order[256];
  threadgroup float keys[256];
  threadgroup float pref_g[257];
  threadgroup float pref_h[257];
  threadgroup uint pref_c[257];
  threadgroup Leaf1DMetal leaves[64];

  const uint B = p.num_bins;
  const ulong gh_base = (ulong(bag) * ulong(p.num_classes) + ulong(c)) * 256ul;
  const ulong c_base = ulong(bag) * 256ul;
  device const float* hg = hist_g_all + gh_base;
  device const float* hh = hist_h_all + gh_base;
  device const uint* hc = hist_c_all + c_base;
  device float* out_delta = delta_out + gh_base;

  for (uint b = 0u; b < B; ++b) out_delta[b] = 0.0f;

  const int valid_bins = int(B) - 1;
  if (valid_bins <= 0 || p.max_leaves < 2u) return;

  const int miss_bin = valid_bins;
  const bool miss_present = (hc[miss_bin] > 0u);
  const uint min_cnt = p.min_samples_leaf;
  const uint two_min_cnt = 2u * min_cnt;

  for (int i = 0; i < valid_bins; ++i) order[i] = i;
  if (p.is_categorical != 0u && valid_bins > 1) {
    for (int i = 0; i < valid_bins; ++i) {
      keys[i] = (hc[i] > 0u && hh[i] > kMinDenom) ? (-hg[i] / hh[i]) : 0.0f;
    }
    // Stable insertion sort matching CPU categorical Fisher ordering.
    for (int i = 1; i < valid_bins; ++i) {
      int key_bin = order[i];
      bool kp = (hc[key_bin] > 0u);
      float kv = keys[key_bin];
      int j = i - 1;
      while (j >= 0) {
        int ob = order[j];
        bool op = (hc[ob] > 0u);
        bool after = false;
        if (op != kp) {
          after = (!op && kp);
        } else if (keys[ob] != kv) {
          after = (keys[ob] > kv);
        } else {
          after = (ob > key_bin);
        }
        if (!after) break;
        order[j + 1] = ob;
        --j;
      }
      order[j + 1] = key_bin;
    }
  }

  pref_g[0] = 0.0f;
  pref_h[0] = 0.0f;
  pref_c[0] = 0u;
  for (int i = 0; i < valid_bins; ++i) {
    int b = order[i];
    pref_g[i + 1] = pref_g[i] + hg[b];
    pref_h[i + 1] = pref_h[i] + hh[b];
    pref_c[i + 1] = pref_c[i] + hc[b];
  }

  Leaf1DMetal root;
  root.lo = 0;
  root.hi = valid_bins - 1;
  root.has_missing = miss_present;
  root.missing_only = false;
  root.g = pref_g[valid_bins] + (miss_present ? hg[miss_bin] : 0.0f);
  root.h = pref_h[valid_bins] + (miss_present ? hh[miss_bin] : 0.0f);
  root.cnt = pref_c[valid_bins] + (miss_present ? hc[miss_bin] : 0u);
  root.bound_lo = -INFINITY;
  root.bound_hi = INFINITY;
  if (root.cnt < two_min_cnt || root.h < 2.0f * p.min_hessian_leaf || root.h + p.l2_reg <= kMinDenom) {
    return;
  }
  root.val = -root.g / (root.h + p.l2_reg);
  if (!isfinite(root.val)) return;

  int num_leaves = 1;
  leaves[0] = root;
  bool did_split = false;

  while (uint(num_leaves) < p.max_leaves && num_leaves < 64) {
    int best_leaf = -1;
    int best_s = -1;
    int best_miss_mode = 0;
    float best_gain = kSplitGainEps;
    float best_vl = 0.0f, best_vr = 0.0f;
    float best_gl = 0.0f, best_hl = 0.0f, best_gr = 0.0f, best_hr = 0.0f;
    uint best_cl = 0u, best_cr = 0u;

    for (int li = 0; li < num_leaves; ++li) {
      Leaf1DMetal lf = leaves[li];
      if (lf.missing_only || lf.cnt < two_min_cnt) continue;
      float parent_obj = leaf_obj(lf.g, lf.h, p.l2_reg, lf.val);

      for (int s = lf.lo; s < lf.hi; ++s) {
        if (hc[order[s]] == 0u) continue;
        float gl0 = pref_g[s + 1] - pref_g[lf.lo];
        float hl0 = pref_h[s + 1] - pref_h[lf.lo];
        uint cl0 = pref_c[s + 1] - pref_c[lf.lo];
        float gr0 = pref_g[lf.hi + 1] - pref_g[s + 1];
        float hr0 = pref_h[lf.hi + 1] - pref_h[s + 1];
        uint cr0 = pref_c[lf.hi + 1] - pref_c[s + 1];

        int modes[2] = {lf.has_missing ? 1 : 0, lf.has_missing ? 2 : -1};
        for (int mi = 0; mi < 2; ++mi) {
          int mode = modes[mi];
          if (mode < 0) continue;
          float gl = gl0 + (mode == 1 ? hg[miss_bin] : 0.0f);
          float hl = hl0 + (mode == 1 ? hh[miss_bin] : 0.0f);
          uint cl = cl0 + (mode == 1 ? hc[miss_bin] : 0u);
          float gr = gr0 + (mode == 2 ? hg[miss_bin] : 0.0f);
          float hr = hr0 + (mode == 2 ? hh[miss_bin] : 0.0f);
          uint cr = cr0 + (mode == 2 ? hc[miss_bin] : 0u);

          if (cl < min_cnt || cr < min_cnt) continue;
          if (hl < p.min_hessian_leaf || hr < p.min_hessian_leaf) continue;
          if (hl + p.l2_reg <= kMinDenom || hr + p.l2_reg <= kMinDenom) continue;

          float vl = clamp_f(-gl / (hl + p.l2_reg), lf.bound_lo, lf.bound_hi);
          float vr = clamp_f(-gr / (hr + p.l2_reg), lf.bound_lo, lf.bound_hi);
          if (!isfinite(vl) || !isfinite(vr)) continue;
          if (p.monotone > 0 && vl > vr) continue;
          if (p.monotone < 0 && vl < vr) continue;

          float gain = leaf_obj(gl, hl, p.l2_reg, vl) + leaf_obj(gr, hr, p.l2_reg, vr) - parent_obj;
          if (isfinite(gain) && gain > best_gain) {
            best_gain = gain;
            best_leaf = li;
            best_s = s;
            best_miss_mode = mode;
            best_vl = vl; best_vr = vr;
            best_gl = gl; best_hl = hl; best_cl = cl;
            best_gr = gr; best_hr = hr; best_cr = cr;
          }
        }
      }

      if (lf.has_missing) {
        float gl = pref_g[lf.hi + 1] - pref_g[lf.lo];
        float hl = pref_h[lf.hi + 1] - pref_h[lf.lo];
        uint cl = pref_c[lf.hi + 1] - pref_c[lf.lo];
        float gr = hg[miss_bin];
        float hr = hh[miss_bin];
        uint cr = hc[miss_bin];
        if (cl >= min_cnt && cr >= min_cnt &&
            hl >= p.min_hessian_leaf && hr >= p.min_hessian_leaf &&
            hl + p.l2_reg > kMinDenom && hr + p.l2_reg > kMinDenom) {
          float vl = clamp_f(-gl / (hl + p.l2_reg), lf.bound_lo, lf.bound_hi);
          float vr = -gr / (hr + p.l2_reg);
          if (isfinite(vl) && isfinite(vr)) {
            float gain = leaf_obj(gl, hl, p.l2_reg, vl) + leaf_obj(gr, hr, p.l2_reg, vr) - parent_obj;
            if (isfinite(gain) && gain > best_gain) {
              best_gain = gain;
              best_leaf = li;
              best_s = lf.hi;
              best_miss_mode = 3;
              best_vl = vl; best_vr = vr;
              best_gl = gl; best_hl = hl; best_cl = cl;
              best_gr = gr; best_hr = hr; best_cr = cr;
            }
          }
        }
      }
    }

    if (best_leaf < 0) break;
    did_split = true;

    Leaf1DMetal par = leaves[best_leaf];
    Leaf1DMetal lc, rc;
    if (best_miss_mode == 3) {
      lc = par;
      lc.has_missing = false; lc.missing_only = false;
      lc.g = best_gl; lc.h = best_hl; lc.cnt = best_cl; lc.val = best_vl;
      rc.lo = 0; rc.hi = -1;
      rc.has_missing = true; rc.missing_only = true;
      rc.g = best_gr; rc.h = best_hr; rc.cnt = best_cr;
      rc.bound_lo = -INFINITY; rc.bound_hi = INFINITY; rc.val = best_vr;
    } else {
      lc.lo = par.lo; lc.hi = best_s;
      lc.has_missing = (best_miss_mode == 1); lc.missing_only = false;
      lc.g = best_gl; lc.h = best_hl; lc.cnt = best_cl; lc.val = best_vl;
      rc.lo = best_s + 1; rc.hi = par.hi;
      rc.has_missing = (best_miss_mode == 2); rc.missing_only = false;
      rc.g = best_gr; rc.h = best_hr; rc.cnt = best_cr; rc.val = best_vr;
      if (p.monotone > 0) {
        float mid = 0.5f * (best_vl + best_vr);
        lc.bound_lo = par.bound_lo; lc.bound_hi = mid;
        rc.bound_lo = mid; rc.bound_hi = par.bound_hi;
      } else if (p.monotone < 0) {
        float mid = 0.5f * (best_vl + best_vr);
        lc.bound_lo = mid; lc.bound_hi = par.bound_hi;
        rc.bound_lo = par.bound_lo; rc.bound_hi = mid;
      } else {
        lc.bound_lo = par.bound_lo; lc.bound_hi = par.bound_hi;
        rc.bound_lo = par.bound_lo; rc.bound_hi = par.bound_hi;
      }
    }
    leaves[best_leaf] = lc;
    leaves[num_leaves++] = rc;
  }

  if (!did_split) return;

  device float* sh = cur_shape +
                     (ulong(bag) * ulong(p.num_classes) + ulong(c)) * ulong(p.total_main_bins) +
                     ulong(p.bin_offset);
  for (int li = 0; li < num_leaves; ++li) {
    Leaf1DMetal lf = leaves[li];
    float step = p.learning_rate * lf.val;
    if (!isfinite(step)) continue;
    if (!lf.missing_only) {
      for (int idx = lf.lo; idx <= lf.hi; ++idx) {
        int b = order[idx];
        if (p.is_categorical == 0u || hc[b] > 0u) {
          out_delta[b] = step;
          sh[b] += step;
        }
      }
    }
    if (lf.has_missing && miss_present) {
      out_delta[miss_bin] = step;
      sh[miss_bin] += step;
    }
  }
}

kernel void ebm_apply_delta_1d(
    device const uchar* x_main [[buffer(0)]],
    device const float* delta_all [[buffer(1)]],
    device const MetalEBMBagState* bag_state [[buffer(2)]],
    device float* scores [[buffer(3)]],
    constant MetalEBMMainStepParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint r = gid.x;
  const uint bag = gid.y;
  if (r >= p.nrow || bag >= p.num_bags || bag_state[bag].active == 0u) return;

  const ulong nrow = ulong(p.nrow);
  const uint b = uint(x_main[ulong(p.feat_idx) * nrow + ulong(r)]);
  for (uint c = 0u; c < p.num_classes; ++c) {
    float d = delta_all[(ulong(bag) * ulong(p.num_classes) + ulong(c)) * 256ul + ulong(b)];
    if (d != 0.0f) {
      scores[(ulong(bag) * ulong(p.num_classes) + ulong(c)) * nrow + ulong(r)] += d;
    }
  }
}

// =========================================================================
// Validation loss & early-stopping checkpoint kernel (1 threadgroup per bag)
// =========================================================================

kernel void ebm_val_loss_step(
    device const float* scores [[buffer(0)]],
    device const float* labels [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device const uchar* bag_is_train [[buffer(3)]],
    device const float* cur_shape [[buffer(4)]],
    device float* best_shape [[buffer(5)]],
    device MetalEBMBagState* bag_state [[buffer(6)]],
    constant MetalEBMValParams& p [[buffer(7)]],
    uint bag [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
  if (bag >= p.num_bags || bag_state[bag].active == 0u) return;

  threadgroup float tg_loss[256];
  threadgroup float tg_w[256];
  threadgroup uint tg_improved;

  const ulong nrow = ulong(p.nrow);
  const uint C = p.num_classes;
  device const uchar* is_train = bag_is_train + ulong(bag) * nrow;
  device const float* bag_scores = scores + ulong(bag) * ulong(C) * nrow;

  float local_loss = 0.0f;
  float local_w = 0.0f;
  for (uint r = tid; r < p.nrow; r += tg_size) {
    if (is_train[r] != 0u) continue;
    float w = weights[r];
    if (!(w > 0.0f)) continue;
    local_w += w;
    if (p.objective == 0u) {
      float diff = bag_scores[r] - labels[r];
      local_loss += w * 0.5f * diff * diff;
    } else if (p.objective == 1u) {
      local_loss += w * ebm_binary_logloss(bag_scores[r], labels[r]);
    } else {
      float max_s = -INFINITY;
      for (uint c = 0u; c < C; ++c) {
        float sc = bag_scores[ulong(c) * nrow + r];
        if (sc > max_s) max_s = sc;
      }
      float sum_e = 0.0f;
      for (uint c = 0u; c < C; ++c) {
        sum_e += exp(bag_scores[ulong(c) * nrow + r] - max_s);
      }
      int yc = int(rint(labels[r]));
      float sy = bag_scores[ulong(yc) * nrow + r];
      local_loss += w * (max_s + log(sum_e) - sy);
    }
  }
  tg_loss[tid] = local_loss;
  tg_w[tid] = local_w;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint off = tg_size >> 1; off > 0u; off >>= 1) {
    if (tid < off) {
      tg_loss[tid] += tg_loss[tid + off];
      tg_w[tid] += tg_w[tid + off];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    uint improved = 0u;
    if (tg_w[0] > 0.0f) {
      float val_loss = tg_loss[0] / tg_w[0];
      if (p.cur_round == 0) {
        bag_state[bag].best_val_loss = val_loss;
        bag_state[bag].best_round = 0;
        bag_state[bag].no_improve = 0;
      } else {
        const float tol = max(1e-12f, 1e-7f * fabs(bag_state[bag].best_val_loss));
        if (val_loss < bag_state[bag].best_val_loss - tol) {
          bag_state[bag].best_val_loss = val_loss;
          bag_state[bag].best_round = p.cur_round;
          bag_state[bag].no_improve = 0;
          improved = 1u;
        } else {
          bag_state[bag].no_improve += 1;
          if (bag_state[bag].no_improve >= p.early_stopping_rounds) {
            bag_state[bag].active = 0u;
          }
        }
      }
    }
    tg_improved = improved;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tg_improved != 0u) {
    const ulong off = ulong(bag) * ulong(p.shape_len);
    for (uint i = tid; i < p.shape_len; i += tg_size) {
      best_shape[off + ulong(i)] = cur_shape[off + ulong(i)];
    }
  }
}

// =========================================================================
// Stage 2: FAST 2D Interaction Detection (1 threadgroup per candidate pair)
// =========================================================================

kernel void ebm_fast_interactions(
    device const uchar* x_inter [[buffer(0)]],
    device const float* res_grad [[buffer(1)]],
    device const float* res_hess [[buffer(2)]],
    device const float* weights [[buffer(3)]],
    device const MetalEBMPairMeta* pairs [[buffer(4)]],
    device float* out_pair_scores [[buffer(5)]],
    constant MetalEBMFastParams& p [[buffer(6)]],
    uint pair_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
  if (pair_idx >= p.npairs) return;
  MetalEBMPairMeta pm = pairs[pair_idx];
  const uint num_a = uint(pm.bins_a);
  const uint bb = uint(pm.bins_b);
  const uint cells = num_a * bb;
  if (num_a < 2u || bb < 2u || cells > 1024u) {
    if (tid == 0u) out_pair_scores[pair_idx] = 0.0f;
    return;
  }

  threadgroup atomic_uint tg_g[1024];
  threadgroup atomic_uint tg_h[1024];
  threadgroup atomic_uint tg_c[1024];
  threadgroup float pg[1024];
  threadgroup float ph[1024];
  threadgroup uint pc[1024];
  threadgroup float best_arr[256];

  const ulong nrow = ulong(p.nrow);
  device const uchar* xi = x_inter + ulong(pm.fi) * nrow;
  device const uchar* xj = x_inter + ulong(pm.fj) * nrow;

  // Build count histogram once
  for (uint i = tid; i < cells; i += tg_size) {
    atomic_store_explicit(&tg_c[i], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = tid; r < p.nrow; r += tg_size) {
    if (!(weights[r] > 0.0f)) continue;
    uint cell = uint(xi[r]) * bb + uint(xj[r]);
    atomic_fetch_add_explicit(&tg_c[cell], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    for (uint a = 0u; a < num_a; ++a) {
      uint ra = 0u;
      for (uint b = 0u; b < bb; ++b) {
        ra += atomic_load_explicit(&tg_c[a * bb + b], memory_order_relaxed);
        pc[a * bb + b] = ra + (a > 0u ? pc[(a - 1u) * bb + b] : 0u);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint total_c = pc[(num_a - 1u) * bb + (bb - 1u)];

  float total_pair_score = 0.0f;
  for (uint c = 0u; c < p.num_classes; ++c) {
    for (uint i = tid; i < cells; i += tg_size) {
      atomic_store_explicit(&tg_g[i], 0u, memory_order_relaxed);
      atomic_store_explicit(&tg_h[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* rg = res_grad + ulong(c) * nrow;
    device const float* rh = res_hess + ulong(c) * nrow;
    for (uint r = tid; r < p.nrow; r += tg_size) {
      if (!(weights[r] > 0.0f)) continue;
      uint cell = uint(xi[r]) * bb + uint(xj[r]);
      tg_atomic_add_f32(&tg_g[cell], rg[r]);
      tg_atomic_add_f32(&tg_h[cell], rh[r]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
      for (uint a = 0u; a < num_a; ++a) {
        float acc_g = 0.0f, acc_h = 0.0f;
        for (uint b = 0u; b < bb; ++b) {
          uint idx = a * bb + b;
          acc_g += as_type<float>(atomic_load_explicit(&tg_g[idx], memory_order_relaxed));
          acc_h += as_type<float>(atomic_load_explicit(&tg_h[idx], memory_order_relaxed));
          pg[idx] = acc_g + (a > 0u ? pg[(a - 1u) * bb + b] : 0.0f);
          ph[idx] = acc_h + (a > 0u ? ph[(a - 1u) * bb + b] : 0.0f);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float tot_g = pg[(num_a - 1u) * bb + (bb - 1u)];
    const float tot_h = ph[(num_a - 1u) * bb + (bb - 1u)];
    float local_best = 0.0f;
    if (tot_h + p.l2_reg > kMinDenom) {
      const float base_obj = (tot_g * tot_g) / (tot_h + p.l2_reg);
      const uint n_cuts = (num_a - 1u) * (bb - 1u);
      for (uint k = tid; k < n_cuts; k += tg_size) {
        uint a = k / (bb - 1u);
        uint b = k % (bb - 1u);
        float g_top = pg[a * bb + (bb - 1u)];
        float h_top = ph[a * bb + (bb - 1u)];
        uint c_top = pc[a * bb + (bb - 1u)];
        float g_tl = pg[a * bb + b];
        float h_tl = ph[a * bb + b];
        uint c_tl = pc[a * bb + b];
        float g_tr = g_top - g_tl;
        float h_tr = h_top - h_tl;
        uint c_tr = c_top - c_tl;
        float g_left = pg[(num_a - 1u) * bb + b];
        float h_left = ph[(num_a - 1u) * bb + b];
        uint c_left = pc[(num_a - 1u) * bb + b];
        float g_bl = g_left - g_tl;
        float h_bl = h_left - h_tl;
        uint c_bl = c_left - c_tl;
        float g_br = tot_g - g_top - g_bl;
        float h_br = tot_h - h_top - h_bl;
        uint c_br = total_c - c_top - c_bl;

        if (c_tl < p.min_samples_leaf || c_tr < p.min_samples_leaf ||
            c_bl < p.min_samples_leaf || c_br < p.min_samples_leaf) continue;
        if (h_tl < p.min_hessian_leaf || h_tr < p.min_hessian_leaf ||
            h_bl < p.min_hessian_leaf || h_br < p.min_hessian_leaf) continue;
        if (h_tl + p.l2_reg <= kMinDenom || h_tr + p.l2_reg <= kMinDenom ||
            h_bl + p.l2_reg <= kMinDenom || h_br + p.l2_reg <= kMinDenom) continue;

        float q_obj = (g_tl * g_tl) / (h_tl + p.l2_reg) +
                      (g_tr * g_tr) / (h_tr + p.l2_reg) +
                      (g_bl * g_bl) / (h_bl + p.l2_reg) +
                      (g_br * g_br) / (h_br + p.l2_reg);
        float gain = q_obj - base_obj;
        if (isfinite(gain) && gain > local_best) local_best = gain;
      }
    }
    best_arr[tid] = local_best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = tg_size >> 1; off > 0u; off >>= 1) {
      if (tid < off && best_arr[tid + off] > best_arr[tid]) {
        best_arr[tid] = best_arr[tid + off];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) total_pair_score += best_arr[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) out_pair_scores[pair_idx] = total_pair_score;
}

// =========================================================================
// Stage 3: 2D Interaction histogram + tree fit + score update
// =========================================================================

kernel void ebm_zero_hist_2d(
    device float* hist_g [[buffer(0)]],
    device float* hist_h [[buffer(1)]],
    device uint* hist_c [[buffer(2)]],
    constant MetalEBMInterStepParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  const uint total_c = p.num_bags * 1024u;
  const uint total_gh = p.num_bags * p.num_classes * 1024u;
  if (gid < total_c) hist_c[gid] = 0u;
  if (gid < total_gh) {
    hist_g[gid] = 0.0f;
    hist_h[gid] = 0.0f;
  }
}

kernel void ebm_hist_2d_accum(
    device const ushort* x_pairs [[buffer(0)]],
    device const float* labels [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device const uchar* bag_is_train [[buffer(3)]],
    device const float* scores [[buffer(4)]],
    device const MetalEBMBagState* bag_state [[buffer(5)]],
    device atomic_uint* hist_g [[buffer(6)]],
    device atomic_uint* hist_h [[buffer(7)]],
    device atomic_uint* hist_c [[buffer(8)]],
    constant MetalEBMInterStepParams& p [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]) {
  const uint tid = tid2.x;
  const uint tg_size = tg_size2.x;
  const uint tile = tg_id.x;
  const uint bag = tg_id.y;
  if (bag >= p.num_bags || bag_state[bag].active == 0u) return;

  threadgroup atomic_uint tg_g[1024];
  threadgroup atomic_uint tg_h[1024];
  threadgroup atomic_uint tg_c[1024];

  const uint cells = p.bins_a * p.bins_b;
  const uint C = p.num_classes;
  const ulong nrow = ulong(p.nrow);
  const uint tile_rows = (p.nrow + p.num_tiles - 1u) / p.num_tiles;
  const uint r_start = tile * tile_rows;
  const uint r_end = min(p.nrow, r_start + tile_rows);

  device const ushort* x_p = x_pairs + ulong(p.pair_idx) * nrow;
  device const uchar* is_train = bag_is_train + ulong(bag) * nrow;
  device const float* bag_scores = scores + ulong(bag) * ulong(C) * nrow;

  if (C == 1u) {
    for (uint i = tid; i < cells; i += tg_size) {
      atomic_store_explicit(&tg_g[i], 0u, memory_order_relaxed);
      atomic_store_explicit(&tg_h[i], 0u, memory_order_relaxed);
      atomic_store_explicit(&tg_c[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = r_start + tid; r < r_end; r += tg_size) {
      if (is_train[r] == 0u) continue;
      float w = weights[r];
      if (!(w > 0.0f)) continue;
      uint cell = uint(x_p[r]);
      float s = bag_scores[r];
      float y = labels[r];
      float g, h;
      if (p.objective == 0u) {
        g = w * (s - y);
        h = w;
      } else {
        float pr = ebm_sigmoid(s);
        g = w * (pr - y);
        h = w * max(pr * (1.0f - pr), kHessFloor);
      }
      tg_atomic_add_f32(&tg_g[cell], g);
      tg_atomic_add_f32(&tg_h[cell], h);
      atomic_fetch_add_explicit(&tg_c[cell], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < cells; i += tg_size) {
      uint cv = atomic_load_explicit(&tg_c[i], memory_order_relaxed);
      if (cv > 0u) {
        dev_atomic_add_f32(&hist_g[ulong(bag) * 1024ul + i],
                           as_type<float>(atomic_load_explicit(&tg_g[i], memory_order_relaxed)));
        dev_atomic_add_f32(&hist_h[ulong(bag) * 1024ul + i],
                           as_type<float>(atomic_load_explicit(&tg_h[i], memory_order_relaxed)));
        atomic_fetch_add_explicit(&hist_c[ulong(bag) * 1024ul + i], cv, memory_order_relaxed);
      }
    }
  } else {
    for (uint r = r_start + tid; r < r_end; r += tg_size) {
      if (is_train[r] == 0u) continue;
      float w = weights[r];
      if (!(w > 0.0f)) continue;
      uint cell = uint(x_p[r]);
      atomic_fetch_add_explicit(&hist_c[ulong(bag) * 1024ul + cell], 1u, memory_order_relaxed);
      float max_s = -INFINITY;
      for (uint c = 0u; c < C; ++c) {
        float sc = bag_scores[ulong(c) * nrow + r];
        if (sc > max_s) max_s = sc;
      }
      float exps[16];
      float sum_e = 0.0f;
      for (uint c = 0u; c < C; ++c) {
        float e = exp(bag_scores[ulong(c) * nrow + r] - max_s);
        exps[c] = e;
        sum_e += e;
      }
      int yc = int(rint(labels[r]));
      float inv_s = 1.0f / sum_e;
      for (uint c = 0u; c < C; ++c) {
        float pr = exps[c] * inv_s;
        float g = w * (pr - (int(c) == yc ? 1.0f : 0.0f));
        float h = w * max(2.0f * pr * (1.0f - pr), kHessFloor);
        ulong idx = (ulong(bag) * ulong(C) + ulong(c)) * 1024ul + ulong(cell);
        dev_atomic_add_f32(&hist_g[idx], g);
        dev_atomic_add_f32(&hist_h[idx], h);
      }
    }
  }
}

struct Leaf2DMetal {
  int a0, a1, b0, b1;
  float g, h, val;
  uint cnt;
};

kernel void ebm_fit_2d_tree(
    device const float* hist_g_all [[buffer(0)]],
    device const float* hist_h_all [[buffer(1)]],
    device const uint* hist_c_all [[buffer(2)]],
    device const MetalEBMBagState* bag_state [[buffer(3)]],
    device float* cur_inter_shape [[buffer(4)]],
    device float* delta_out [[buffer(5)]],
    constant MetalEBMInterStepParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]]) {
  const uint tid = tid2.x;
  if (tid != 0u) return;
  const uint c = tg_id.x;
  const uint bag = tg_id.y;
  if (c >= p.num_classes || bag >= p.num_bags || bag_state[bag].active == 0u) return;

  threadgroup float pg[1024];
  threadgroup float ph[1024];
  threadgroup uint pc[1024];
  threadgroup Leaf2DMetal leaves[64];

  const int num_a = int(p.bins_a);
  const int bb = int(p.bins_b);
  const int cells = num_a * bb;
  const ulong gh_base = (ulong(bag) * ulong(p.num_classes) + ulong(c)) * 1024ul;
  const ulong c_base = ulong(bag) * 1024ul;
  device const float* hg = hist_g_all + gh_base;
  device const float* hh = hist_h_all + gh_base;
  device const uint* hc = hist_c_all + c_base;
  device float* out_delta = delta_out + gh_base;

  for (int i = 0; i < cells; ++i) out_delta[i] = 0.0f;
  if (num_a < 2 || bb < 2 || p.max_leaves < 2u) return;

  int a_max = num_a - 1;
  int b_max = bb - 1;
  {
    uint ma = 0u;
    for (int b = 0; b < bb; ++b) ma += hc[(num_a - 1) * bb + b];
    if (ma == 0u && a_max > 0) --a_max;
    uint mb = 0u;
    for (int a = 0; a < num_a; ++a) mb += hc[a * bb + (bb - 1)];
    if (mb == 0u && b_max > 0) --b_max;
  }

  Leaf2DMetal root;
  root.a0 = 0; root.a1 = a_max;
  root.b0 = 0; root.b1 = b_max;
  root.g = 0.0f; root.h = 0.0f; root.cnt = 0u;
  for (int a = 0; a <= a_max; ++a) {
    for (int b = 0; b <= b_max; ++b) {
      int idx = a * bb + b;
      root.g += hg[idx];
      root.h += hh[idx];
      root.cnt += hc[idx];
    }
  }
  const uint min_cnt = p.min_samples_leaf;
  if (root.cnt < 2u * min_cnt || root.h < 2.0f * p.min_hessian_leaf || root.h + p.l2_reg <= kMinDenom) {
    return;
  }
  root.val = -root.g / (root.h + p.l2_reg);
  if (!isfinite(root.val)) return;

  int num_leaves = 1;
  leaves[0] = root;
  bool did_split = false;

  while (uint(num_leaves) < p.max_leaves && num_leaves < 64) {
    int best_leaf = -1;
    int best_axis = -1;
    int best_ca = -1, best_cb = -1;
    float best_gain = kSplitGainEps;
    float b_gl = 0.0f, b_hl = 0.0f, b_gr = 0.0f, b_hr = 0.0f;
    uint b_cl = 0u, b_cr = 0u;
    float qg[4] = {0, 0, 0, 0};
    float qh[4] = {0, 0, 0, 0};
    uint qc[4] = {0, 0, 0, 0};

    for (int li = 0; li < num_leaves; ++li) {
      Leaf2DMetal lf = leaves[li];
      if (lf.cnt < 2u * min_cnt) continue;
      float parent_obj = (lf.g * lf.g) / (lf.h + p.l2_reg);

      // Axis 0 cuts
      if (lf.a1 > lf.a0) {
        float gl = 0.0f, hl = 0.0f;
        uint cl = 0u;
        for (int a = lf.a0; a < lf.a1; ++a) {
          for (int b = lf.b0; b <= lf.b1; ++b) {
            int idx = a * bb + b;
            gl += hg[idx]; hl += hh[idx]; cl += hc[idx];
          }
          uint cr = lf.cnt - cl;
          if (cl < min_cnt || cr < min_cnt) continue;
          float gr = lf.g - gl;
          float hr = lf.h - hl;
          if (hl < p.min_hessian_leaf || hr < p.min_hessian_leaf) continue;
          if (hl + p.l2_reg <= kMinDenom || hr + p.l2_reg <= kMinDenom) continue;
          float gain = (gl * gl) / (hl + p.l2_reg) + (gr * gr) / (hr + p.l2_reg) - parent_obj;
          if (isfinite(gain) && gain > best_gain) {
            best_gain = gain; best_leaf = li; best_axis = 0; best_ca = a;
            b_gl = gl; b_hl = hl; b_cl = cl; b_gr = gr; b_hr = hr; b_cr = cr;
          }
        }
      }
      // Axis 1 cuts
      if (lf.b1 > lf.b0) {
        float gl = 0.0f, hl = 0.0f;
        uint cl = 0u;
        for (int b = lf.b0; b < lf.b1; ++b) {
          for (int a = lf.a0; a <= lf.a1; ++a) {
            int idx = a * bb + b;
            gl += hg[idx]; hl += hh[idx]; cl += hc[idx];
          }
          uint cr = lf.cnt - cl;
          if (cl < min_cnt || cr < min_cnt) continue;
          float gr = lf.g - gl;
          float hr = lf.h - hl;
          if (hl < p.min_hessian_leaf || hr < p.min_hessian_leaf) continue;
          if (hl + p.l2_reg <= kMinDenom || hr + p.l2_reg <= kMinDenom) continue;
          float gain = (gl * gl) / (hl + p.l2_reg) + (gr * gr) / (hr + p.l2_reg) - parent_obj;
          if (isfinite(gain) && gain > best_gain) {
            best_gain = gain; best_leaf = li; best_axis = 1; best_cb = b;
            b_gl = gl; b_hl = hl; b_cl = cl; b_gr = gr; b_hr = hr; b_cr = cr;
          }
        }
      }
      // 4-quadrant split when room for +3 leaves
      if (uint(num_leaves) + 3u <= p.max_leaves && num_leaves + 3 <= 64 &&
          lf.a1 > lf.a0 && lf.b1 > lf.b0 && lf.cnt >= 4u * min_cnt) {
        int ha = lf.a1 - lf.a0 + 1;
        int hb = lf.b1 - lf.b0 + 1;
        for (int da = 0; da < ha; ++da) {
          float rg = 0.0f, rh = 0.0f;
          uint rc = 0u;
          for (int db = 0; db < hb; ++db) {
            int src = (lf.a0 + da) * bb + (lf.b0 + db);
            rg += hg[src]; rh += hh[src]; rc += hc[src];
            int dst = da * hb + db;
            pg[dst] = rg + (da > 0 ? pg[(da - 1) * hb + db] : 0.0f);
            ph[dst] = rh + (da > 0 ? ph[(da - 1) * hb + db] : 0.0f);
            pc[dst] = rc + (da > 0 ? pc[(da - 1) * hb + db] : 0u);
          }
        }
        float tot_g = pg[(ha - 1) * hb + (hb - 1)];
        float tot_h = ph[(ha - 1) * hb + (hb - 1)];
        uint tot_c = pc[(ha - 1) * hb + (hb - 1)];
        for (int da = 0; da < ha - 1; ++da) {
          float g_top = pg[da * hb + (hb - 1)];
          float h_top = ph[da * hb + (hb - 1)];
          uint c_top = pc[da * hb + (hb - 1)];
          for (int db = 0; db < hb - 1; ++db) {
            float g_tl = pg[da * hb + db];
            float h_tl = ph[da * hb + db];
            uint c_tl = pc[da * hb + db];
            float g_tr = g_top - g_tl, h_tr = h_top - h_tl; uint c_tr = c_top - c_tl;
            float g_left = pg[(ha - 1) * hb + db], h_left = ph[(ha - 1) * hb + db];
            uint c_left = pc[(ha - 1) * hb + db];
            float g_bl = g_left - g_tl, h_bl = h_left - h_tl; uint c_bl = c_left - c_tl;
            float g_br = tot_g - g_top - g_bl, h_br = tot_h - h_top - h_bl; uint c_br = tot_c - c_top - c_bl;
            if (c_tl < min_cnt || c_tr < min_cnt || c_bl < min_cnt || c_br < min_cnt) continue;
            if (h_tl < p.min_hessian_leaf || h_tr < p.min_hessian_leaf ||
                h_bl < p.min_hessian_leaf || h_br < p.min_hessian_leaf) continue;
            if (h_tl + p.l2_reg <= kMinDenom || h_tr + p.l2_reg <= kMinDenom ||
                h_bl + p.l2_reg <= kMinDenom || h_br + p.l2_reg <= kMinDenom) continue;
            float gain = (g_tl * g_tl) / (h_tl + p.l2_reg) +
                         (g_tr * g_tr) / (h_tr + p.l2_reg) +
                         (g_bl * g_bl) / (h_bl + p.l2_reg) +
                         (g_br * g_br) / (h_br + p.l2_reg) - parent_obj;
            if (isfinite(gain) && gain > best_gain) {
              best_gain = gain; best_leaf = li; best_axis = 2;
              best_ca = lf.a0 + da; best_cb = lf.b0 + db;
              qg[0] = g_tl; qh[0] = h_tl; qc[0] = c_tl;
              qg[1] = g_tr; qh[1] = h_tr; qc[1] = c_tr;
              qg[2] = g_bl; qh[2] = h_bl; qc[2] = c_bl;
              qg[3] = g_br; qh[3] = h_br; qc[3] = c_br;
            }
          }
        }
      }
    }

    if (best_leaf < 0) break;
    did_split = true;
    Leaf2DMetal par = leaves[best_leaf];
    if (best_axis == 2) {
      Leaf2DMetal tl = par; tl.a1 = best_ca; tl.b1 = best_cb; tl.g = qg[0]; tl.h = qh[0]; tl.cnt = qc[0]; tl.val = -qg[0] / (qh[0] + p.l2_reg);
      Leaf2DMetal tr = par; tr.a1 = best_ca; tr.b0 = best_cb + 1; tr.g = qg[1]; tr.h = qh[1]; tr.cnt = qc[1]; tr.val = -qg[1] / (qh[1] + p.l2_reg);
      Leaf2DMetal bl = par; bl.a0 = best_ca + 1; bl.b1 = best_cb; bl.g = qg[2]; bl.h = qh[2]; bl.cnt = qc[2]; bl.val = -qg[2] / (qh[2] + p.l2_reg);
      Leaf2DMetal br = par; br.a0 = best_ca + 1; br.b0 = best_cb + 1; br.g = qg[3]; br.h = qh[3]; br.cnt = qc[3]; br.val = -qg[3] / (qh[3] + p.l2_reg);
      leaves[best_leaf] = tl;
      leaves[num_leaves++] = tr;
      leaves[num_leaves++] = bl;
      leaves[num_leaves++] = br;
    } else {
      Leaf2DMetal lc = par, rc = par;
      if (best_axis == 0) { lc.a1 = best_ca; rc.a0 = best_ca + 1; }
      else { lc.b1 = best_cb; rc.b0 = best_cb + 1; }
      lc.g = b_gl; lc.h = b_hl; lc.cnt = b_cl; lc.val = -b_gl / (b_hl + p.l2_reg);
      rc.g = b_gr; rc.h = b_hr; rc.cnt = b_cr; rc.val = -b_gr / (b_hr + p.l2_reg);
      leaves[best_leaf] = lc;
      leaves[num_leaves++] = rc;
    }
  }

  if (!did_split) return;
  device float* sh = cur_inter_shape +
                     (ulong(bag) * ulong(p.num_classes) + ulong(c)) * ulong(p.total_inter_cells) +
                     ulong(p.cell_offset);
  for (int li = 0; li < num_leaves; ++li) {
    Leaf2DMetal lf = leaves[li];
    float step = p.learning_rate * lf.val;
    if (!isfinite(step)) continue;
    for (int a = lf.a0; a <= lf.a1; ++a) {
      for (int b = lf.b0; b <= lf.b1; ++b) {
        int idx = a * bb + b;
        out_delta[idx] = step;
        sh[idx] += step;
      }
    }
  }
}

kernel void ebm_apply_delta_2d(
    device const ushort* x_pairs [[buffer(0)]],
    device const float* delta_all [[buffer(1)]],
    device const MetalEBMBagState* bag_state [[buffer(2)]],
    device float* scores [[buffer(3)]],
    constant MetalEBMInterStepParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint r = gid.x;
  const uint bag = gid.y;
  if (r >= p.nrow || bag >= p.num_bags || bag_state[bag].active == 0u) return;

  const ulong nrow = ulong(p.nrow);
  const uint cell = uint(x_pairs[ulong(p.pair_idx) * nrow + ulong(r)]);
  for (uint c = 0u; c < p.num_classes; ++c) {
    float d = delta_all[(ulong(bag) * ulong(p.num_classes) + ulong(c)) * 1024ul + ulong(cell)];
    if (d != 0.0f) {
      scores[(ulong(bag) * ulong(p.num_classes) + ulong(c)) * nrow + ulong(r)] += d;
    }
  }
}

// =========================================================================
// Stage 4: Predict & Local Explanation
// =========================================================================

inline uint map_val_to_bin(MetalEBMFeatMeta fm,
                           device const float* all_edges,
                           float raw_val) {
  const uint valid_bins = fm.num_main_bins - 1u;
  if (valid_bins == 0u || isnan(raw_val)) return valid_bins;
  device const float* edges = all_edges + fm.edge_offset;
  if (fm.is_categorical == 0u) {
    uint lo = 0u;
    uint hi = fm.num_edges;
    while (lo < hi) {
      uint mid = lo + ((hi - lo) >> 1);
      if (edges[mid] <= raw_val) lo = mid + 1u;
      else hi = mid;
    }
    return min(lo, valid_bins - 1u);
  }
  if (!isfinite(raw_val)) return valid_bins;
  float rounded = rint(raw_val);
  if (fabs(raw_val - rounded) > 1e-6f) return valid_bins;
  uint lo = 0u;
  uint hi = fm.num_edges;
  while (lo < hi) {
    uint mid = lo + ((hi - lo) >> 1);
    if (edges[mid] < rounded) lo = mid + 1u;
    else hi = mid;
  }
  if (lo < fm.num_edges && edges[lo] == rounded) return lo;
  return valid_bins;
}

kernel void ebm_predict_or_explain(
    device const float* data [[buffer(0)]],
    device const MetalEBMFeatMeta* feat_meta [[buffer(1)]],
    device const float* all_edges [[buffer(2)]],
    device const uchar* all_m2i [[buffer(3)]],
    device const MetalEBMTermMeta* term_meta [[buffer(4)]],
    device const float* all_scores [[buffer(5)]],
    device const float* intercept [[buffer(6)]],
    device float* out_buf [[buffer(7)]],
    constant MetalEBMPredictParams& p [[buffer(8)]],
    uint r [[thread_position_in_grid]]) {
  if (r >= p.nrow) return;
  device const float* row = data + ulong(r) * ulong(p.ncol);
  const uint C = p.num_classes;

  if (p.explain_local != 0u) {
    device float* out_r = out_buf + ulong(r) * ulong(p.num_terms) * ulong(C);
    for (uint t = 0u; t < p.num_terms; ++t) {
      MetalEBMTermMeta tm = term_meta[t];
      uint cell = 0u;
      if (tm.arity == 1u) {
        cell = map_val_to_bin(feat_meta[tm.f0], all_edges, row[tm.f0]);
      } else {
        uint b0 = map_val_to_bin(feat_meta[tm.f0], all_edges, row[tm.f0]);
        uint b1 = map_val_to_bin(feat_meta[tm.f1], all_edges, row[tm.f1]);
        uint i0 = uint(all_m2i[feat_meta[tm.f0].m2i_offset + b0]);
        uint i1 = uint(all_m2i[feat_meta[tm.f1].m2i_offset + b1]);
        cell = i0 * tm.dim1 + i1;
      }
      device const float* sc = all_scores + ulong(tm.score_offset) + ulong(cell) * ulong(C);
      device float* dst = out_r + ulong(t) * ulong(C);
      for (uint c = 0u; c < C; ++c) dst[c] = sc[c];
    }
    return;
  }

  float acc[16];
  for (uint c = 0u; c < C; ++c) acc[c] = intercept[c];
  for (uint t = 0u; t < p.num_terms; ++t) {
    MetalEBMTermMeta tm = term_meta[t];
    uint cell = 0u;
    if (tm.arity == 1u) {
      cell = map_val_to_bin(feat_meta[tm.f0], all_edges, row[tm.f0]);
    } else {
      uint b0 = map_val_to_bin(feat_meta[tm.f0], all_edges, row[tm.f0]);
      uint b1 = map_val_to_bin(feat_meta[tm.f1], all_edges, row[tm.f1]);
      uint i0 = uint(all_m2i[feat_meta[tm.f0].m2i_offset + b0]);
      uint i1 = uint(all_m2i[feat_meta[tm.f1].m2i_offset + b1]);
      cell = i0 * tm.dim1 + i1;
    }
    device const float* sc = all_scores + ulong(tm.score_offset) + ulong(cell) * ulong(C);
    for (uint c = 0u; c < C; ++c) acc[c] += sc[c];
  }

  if (p.raw_score == 0u) {
    if (p.objective == 1u) {
      acc[0] = ebm_sigmoid(acc[0]);
    } else if (p.objective == 2u) {
      float max_s = acc[0];
      for (uint c = 1u; c < C; ++c) if (acc[c] > max_s) max_s = acc[c];
      float sum_e = 0.0f;
      for (uint c = 0u; c < C; ++c) {
        acc[c] = exp(acc[c] - max_s);
        sum_e += acc[c];
      }
      float inv = 1.0f / sum_e;
      for (uint c = 0u; c < C; ++c) acc[c] *= inv;
    }
  }

  device float* out_r = out_buf + ulong(r) * ulong(C);
  for (uint c = 0u; c < C; ++c) out_r[c] = acc[c];
}
)MSL";

inline void CheckCmdCompleted(id<MTLCommandBuffer> cmd, const char* context) {
  if (cmd.status != MTLCommandBufferStatusCompleted) {
    const char* err_msg = (cmd.error != nil && cmd.error.localizedDescription != nil)
                              ? [cmd.error.localizedDescription UTF8String]
                              : "unknown Metal execution error";
    Log::Fatal("%s: Metal command buffer failed: %s", context, err_msg);
  }
}

inline double ComputeRegressionLabelShift(const double* labels,
                                          const double* weights,
                                          int64_t nrow) {
  double sum_wy = 0.0;
  double sum_w = 0.0;
  for (int64_t r = 0; r < nrow; ++r) {
    const double w = (weights != nullptr) ? weights[r] : 1.0;
    if (w > 0.0) {
      sum_wy += w * labels[r];
      sum_w += w;
    }
  }
  if (sum_w > 0.0) {
    return sum_wy / sum_w;
  }
  if (nrow > 0) {
    double sum_y = 0.0;
    for (int64_t r = 0; r < nrow; ++r) sum_y += labels[r];
    return sum_y / static_cast<double>(nrow);
  }
  return 0.0;
}

}  // namespace

bool FitEBMMainEffectsMetal(const uint8_t* x_main_col_major,
                            const double* labels,
                            const double* weights,
                            const uint8_t* bag_is_train,
                            const int32_t* num_main_bins,
                            const int32_t* main_bin_offsets,
                            const int8_t* is_categorical,
                            const int8_t* monotone_constraints,
                            const double* bag_init_scores,
                            int64_t nrow,
                            int32_t ncol,
                            int32_t total_main_bins,
                            const EBMConfig& config,
                            std::vector<double>* out_bag_main_shapes,
                            std::vector<int32_t>* out_best_rounds) {
  const int32_t M = config.outer_bags;
  const int32_t C = (config.objective == EBMObjective::kMulticlass) ? config.num_class : 1;
  if (C > kMaxMetalClasses || config.max_leaves > kMaxMetalLeaves || nrow <= 0 ||
      nrow > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    return false;
  }
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("FitEBMMainEffectsMetal: Metal device is not available.");
  }

  const size_t bag_shape_size = static_cast<size_t>(C) * static_cast<size_t>(total_main_bins);
  out_bag_main_shapes->assign(static_cast<size_t>(M) * bag_shape_size, 0.0);
  out_best_rounds->assign(static_cast<size_t>(M), 0);
  if (config.max_rounds <= 0 || total_main_bins <= 0) {
    return true;
  }

  const size_t scores_bytes = static_cast<size_t>(M) * static_cast<size_t>(C) *
                              static_cast<size_t>(nrow) * sizeof(float);
  const size_t x_bytes = static_cast<size_t>(ncol) * static_cast<size_t>(nrow);
  if (scores_bytes > ctx.MaxBufferLength() || x_bytes > ctx.MaxBufferLength()) {
    return false;
  }

  const bool global_es =
      (config.validation_size > 0.0 && nrow >= 2 && config.early_stopping_rounds > 0);
  bool any_val_bag = false;
  if (global_es) {
    for (int32_t bag = 0; bag < M; ++bag) {
      const uint8_t* is_tr = bag_is_train + static_cast<size_t>(bag) * static_cast<size_t>(nrow);
      for (int64_t r = 0; r < nrow; ++r) {
        if (!is_tr[r] && (weights == nullptr || weights[r] > 0.0)) {
          any_val_bag = true;
          break;
        }
      }
      if (any_val_bag) break;
    }
  }
  const bool use_es = global_es && any_val_bag;

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();

    id<MTLComputePipelineState> pso_zero = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("ebm_metal", kEBMMetalShaderSource, "ebm_zero_hist_1d");
    id<MTLComputePipelineState> pso_hist = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("ebm_metal", kEBMMetalShaderSource, "ebm_hist_1d_accum");
    id<MTLComputePipelineState> pso_fit = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("ebm_metal", kEBMMetalShaderSource, "ebm_fit_1d_tree");
    id<MTLComputePipelineState> pso_upd = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("ebm_metal", kEBMMetalShaderSource, "ebm_apply_delta_1d");
    id<MTLComputePipelineState> pso_val = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("ebm_metal", kEBMMetalShaderSource, "ebm_val_loss_step");

    id<MTLBuffer> x_buf = [dev newBufferWithBytes:x_main_col_major
                                           length:std::max<size_t>(1, x_bytes)
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> y_buf = [dev newBufferWithLength:static_cast<size_t>(nrow) * sizeof(float)
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> w_buf = [dev newBufferWithLength:static_cast<size_t>(nrow) * sizeof(float)
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> mask_buf = [dev newBufferWithBytes:bag_is_train
                                              length:static_cast<size_t>(M) * static_cast<size_t>(nrow)
                                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> scores_buf = [dev newBufferWithLength:scores_bytes
                                                options:MTLResourceStorageModeShared];
    const size_t shape_bytes = static_cast<size_t>(M) * bag_shape_size * sizeof(float);
    id<MTLBuffer> cur_shape_buf = [dev newBufferWithLength:shape_bytes
                                                   options:MTLResourceStorageModeShared];
    id<MTLBuffer> best_shape_buf = [dev newBufferWithLength:shape_bytes
                                                    options:MTLResourceStorageModeShared];
    const size_t hist_gh_bytes = static_cast<size_t>(M) * static_cast<size_t>(C) * 256 * sizeof(float);
    const size_t hist_c_bytes = static_cast<size_t>(M) * 256 * sizeof(uint32_t);
    id<MTLBuffer> hist_g_buf = [dev newBufferWithLength:hist_gh_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> hist_h_buf = [dev newBufferWithLength:hist_gh_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> hist_c_buf = [dev newBufferWithLength:hist_c_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> delta_buf = [dev newBufferWithLength:hist_gh_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> state_buf = [dev newBufferWithLength:static_cast<size_t>(M) * sizeof(MetalEBMBagState)
                                               options:MTLResourceStorageModeShared];

    const double label_shift = (config.objective == EBMObjective::kRegression)
                                   ? ComputeRegressionLabelShift(labels, weights, nrow)
                                   : 0.0;
    auto* y_f = reinterpret_cast<float*>([y_buf contents]);
    auto* w_f = reinterpret_cast<float*>([w_buf contents]);
    for (int64_t r = 0; r < nrow; ++r) {
      y_f[r] = static_cast<float>(labels[r] - label_shift);
      w_f[r] = (weights != nullptr) ? static_cast<float>(weights[r]) : 1.0f;
    }

    auto* sc_f = reinterpret_cast<float*>([scores_buf contents]);
    for (int32_t bag = 0; bag < M; ++bag) {
      for (int32_t c = 0; c < C; ++c) {
        const float init_v = static_cast<float>(
            bag_init_scores[static_cast<size_t>(bag) * C + c] - label_shift);
        float* dst = sc_f + (static_cast<size_t>(bag) * C + c) * static_cast<size_t>(nrow);
        std::fill(dst, dst + nrow, init_v);
      }
    }
    std::memset([cur_shape_buf contents], 0, shape_bytes);
    std::memset([best_shape_buf contents], 0, shape_bytes);

    auto* states = reinterpret_cast<MetalEBMBagState*>([state_buf contents]);
    for (int32_t bag = 0; bag < M; ++bag) {
      states[bag].best_val_loss = std::numeric_limits<float>::infinity();
      states[bag].best_round = 0;
      states[bag].no_improve = 0;
      states[bag].active = 1u;
    }

    const uint32_t num_tiles = static_cast<uint32_t>(
        std::max<int64_t>(1, std::min<int64_t>(32, (nrow + 4095) / 4096)));

    // Compute initial validation loss at round 0 when early stopping is active.
    if (use_es) {
      MetalEBMValParams vp{};
      vp.nrow = static_cast<uint32_t>(nrow);
      vp.num_bags = static_cast<uint32_t>(M);
      vp.num_classes = static_cast<uint32_t>(C);
      vp.objective = static_cast<uint32_t>(config.objective);
      vp.shape_len = static_cast<uint32_t>(bag_shape_size);
      vp.cur_round = 0;
      vp.early_stopping_rounds = config.early_stopping_rounds;

      id<MTLCommandBuffer> cmd = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:pso_val];
      [enc setBuffer:scores_buf offset:0 atIndex:0];
      [enc setBuffer:y_buf offset:0 atIndex:1];
      [enc setBuffer:w_buf offset:0 atIndex:2];
      [enc setBuffer:mask_buf offset:0 atIndex:3];
      [enc setBuffer:cur_shape_buf offset:0 atIndex:4];
      [enc setBuffer:best_shape_buf offset:0 atIndex:5];
      [enc setBuffer:state_buf offset:0 atIndex:6];
      [enc setBytes:&vp length:sizeof(vp) atIndex:7];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      CheckCmdCompleted(cmd, "FitEBMMainEffectsMetal(init_val)");
    }

    std::vector<int32_t> ord;
    const uint32_t zero_threads = static_cast<uint32_t>(M * C * 256);
    const NSUInteger zero_tg = (zero_threads + 255u) / 256u;
    const NSUInteger upd_gx = (static_cast<NSUInteger>(nrow) + 255u) / 256u;
    const NSUInteger fit_gx = static_cast<NSUInteger>(C);
    const NSUInteger fit_gy = static_cast<NSUInteger>(M);

    for (int32_t r0 = 0; r0 < config.max_rounds; r0 += kRoundBatchSize) {
      const int32_t r1 = std::min<int32_t>(config.max_rounds, r0 + kRoundBatchSize);
      @autoreleasepool {
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        for (int32_t round = r0; round < r1; ++round) {
          BuildRoundOrderMetal(ncol, round, config.seed, config.shuffle_features, &ord);
          for (int32_t step = 0; step < ncol; ++step) {
            const int32_t f = ord[static_cast<size_t>(step)];
            const int32_t B = num_main_bins[f];
            if (B <= 1) continue;

            MetalEBMMainStepParams sp{};
            sp.nrow = static_cast<uint32_t>(nrow);
            sp.num_bags = static_cast<uint32_t>(M);
            sp.num_classes = static_cast<uint32_t>(C);
            sp.objective = static_cast<uint32_t>(config.objective);
            sp.feat_idx = static_cast<uint32_t>(f);
            sp.num_bins = static_cast<uint32_t>(B);
            sp.bin_offset = static_cast<uint32_t>(main_bin_offsets[f]);
            sp.total_main_bins = static_cast<uint32_t>(total_main_bins);
            sp.is_categorical = (is_categorical[f] != 0) ? 1u : 0u;
            sp.monotone = static_cast<int32_t>(monotone_constraints[f]);
            sp.max_leaves = static_cast<uint32_t>(config.max_leaves);
            sp.min_samples_leaf = static_cast<uint32_t>(config.min_samples_leaf);
            sp.min_hessian_leaf = static_cast<float>(config.min_hessian_leaf);
            sp.l2_reg = static_cast<float>(config.l2_reg);
            sp.learning_rate = static_cast<float>(config.learning_rate);
            sp.num_tiles = num_tiles;

            [enc setComputePipelineState:pso_zero];
            [enc setBuffer:hist_g_buf offset:0 atIndex:0];
            [enc setBuffer:hist_h_buf offset:0 atIndex:1];
            [enc setBuffer:hist_c_buf offset:0 atIndex:2];
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(zero_tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_hist];
            [enc setBuffer:x_buf offset:0 atIndex:0];
            [enc setBuffer:y_buf offset:0 atIndex:1];
            [enc setBuffer:w_buf offset:0 atIndex:2];
            [enc setBuffer:mask_buf offset:0 atIndex:3];
            [enc setBuffer:scores_buf offset:0 atIndex:4];
            [enc setBuffer:state_buf offset:0 atIndex:5];
            [enc setBuffer:hist_g_buf offset:0 atIndex:6];
            [enc setBuffer:hist_h_buf offset:0 atIndex:7];
            [enc setBuffer:hist_c_buf offset:0 atIndex:8];
            [enc setBytes:&sp length:sizeof(sp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(num_tiles, static_cast<NSUInteger>(M), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_fit];
            [enc setBuffer:hist_g_buf offset:0 atIndex:0];
            [enc setBuffer:hist_h_buf offset:0 atIndex:1];
            [enc setBuffer:hist_c_buf offset:0 atIndex:2];
            [enc setBuffer:state_buf offset:0 atIndex:3];
            [enc setBuffer:cur_shape_buf offset:0 atIndex:4];
            [enc setBuffer:delta_buf offset:0 atIndex:5];
            [enc setBytes:&sp length:sizeof(sp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(fit_gx, fit_gy, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:pso_upd];
            [enc setBuffer:x_buf offset:0 atIndex:0];
            [enc setBuffer:delta_buf offset:0 atIndex:1];
            [enc setBuffer:state_buf offset:0 atIndex:2];
            [enc setBuffer:scores_buf offset:0 atIndex:3];
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(upd_gx, static_cast<NSUInteger>(M), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }

          if (use_es) {
            MetalEBMValParams vp{};
            vp.nrow = static_cast<uint32_t>(nrow);
            vp.num_bags = static_cast<uint32_t>(M);
            vp.num_classes = static_cast<uint32_t>(C);
            vp.objective = static_cast<uint32_t>(config.objective);
            vp.shape_len = static_cast<uint32_t>(bag_shape_size);
            vp.cur_round = round + 1;
            vp.early_stopping_rounds = config.early_stopping_rounds;

            [enc setComputePipelineState:pso_val];
            [enc setBuffer:scores_buf offset:0 atIndex:0];
            [enc setBuffer:y_buf offset:0 atIndex:1];
            [enc setBuffer:w_buf offset:0 atIndex:2];
            [enc setBuffer:mask_buf offset:0 atIndex:3];
            [enc setBuffer:cur_shape_buf offset:0 atIndex:4];
            [enc setBuffer:best_shape_buf offset:0 atIndex:5];
            [enc setBuffer:state_buf offset:0 atIndex:6];
            [enc setBytes:&vp length:sizeof(vp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
        }

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        CheckCmdCompleted(cmd, "FitEBMMainEffectsMetal");
      }

      if (use_es) {
        bool any_active = false;
        for (int32_t bag = 0; bag < M; ++bag) {
          if (states[bag].active != 0u) {
            any_active = true;
            break;
          }
        }
        if (!any_active) break;
      }
    }

    const float* chosen = reinterpret_cast<const float*>(
        [use_es ? best_shape_buf : cur_shape_buf contents]);
    const size_t total_els = static_cast<size_t>(M) * bag_shape_size;
    for (size_t i = 0; i < total_els; ++i) {
      (*out_bag_main_shapes)[i] = static_cast<double>(chosen[i]);
    }
    for (int32_t bag = 0; bag < M; ++bag) {
      (*out_best_rounds)[static_cast<size_t>(bag)] =
          use_es ? states[bag].best_round : config.max_rounds;
    }
  }
  return true;
}

bool DetectFastInteractionsMetal(const uint8_t* x_inter_col_major,
                                 const double* residual_grad,
                                 const double* residual_hess,
                                 const double* weights,
                                 const int32_t* num_inter_bins,
                                 const std::vector<std::pair<int32_t, int32_t>>& candidate_pairs,
                                 int64_t nrow,
                                 int32_t ncol,
                                 int32_t num_score_cols,
                                 const EBMConfig& config,
                                 std::vector<double>* out_pair_scores) {
  const size_t npairs = candidate_pairs.size();
  out_pair_scores->assign(npairs, 0.0);
  if (npairs == 0) return true;
  if (nrow <= 0 || nrow > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    return false;
  }

  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("DetectFastInteractionsMetal: Metal device is not available.");
  }

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("ebm_metal", kEBMMetalShaderSource, "ebm_fast_interactions");

    const size_t x_bytes = static_cast<size_t>(ncol) * static_cast<size_t>(nrow);
    const size_t gh_elems = static_cast<size_t>(num_score_cols) * static_cast<size_t>(nrow);
    id<MTLBuffer> x_buf = [dev newBufferWithBytes:x_inter_col_major
                                           length:std::max<size_t>(1, x_bytes)
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> rg_buf = [dev newBufferWithLength:gh_elems * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> rh_buf = [dev newBufferWithLength:gh_elems * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> w_buf = [dev newBufferWithLength:static_cast<size_t>(nrow) * sizeof(float)
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> pair_buf = [dev newBufferWithLength:npairs * sizeof(MetalEBMPairMeta)
                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> out_buf = [dev newBufferWithLength:npairs * sizeof(float)
                                             options:MTLResourceStorageModeShared];

    auto* rg_f = reinterpret_cast<float*>([rg_buf contents]);
    auto* rh_f = reinterpret_cast<float*>([rh_buf contents]);
    for (size_t i = 0; i < gh_elems; ++i) {
      rg_f[i] = static_cast<float>(residual_grad[i]);
      rh_f[i] = static_cast<float>(residual_hess[i]);
    }
    auto* w_f = reinterpret_cast<float*>([w_buf contents]);
    for (int64_t r = 0; r < nrow; ++r) {
      w_f[r] = (weights != nullptr) ? static_cast<float>(weights[r]) : 1.0f;
    }
    auto* pm = reinterpret_cast<MetalEBMPairMeta*>([pair_buf contents]);
    for (size_t i = 0; i < npairs; ++i) {
      pm[i].fi = candidate_pairs[i].first;
      pm[i].fj = candidate_pairs[i].second;
      pm[i].bins_a = num_inter_bins[pm[i].fi];
      pm[i].bins_b = num_inter_bins[pm[i].fj];
    }

    MetalEBMFastParams fp{};
    fp.nrow = static_cast<uint32_t>(nrow);
    fp.npairs = static_cast<uint32_t>(npairs);
    fp.num_classes = static_cast<uint32_t>(num_score_cols);
    fp.min_samples_leaf = static_cast<uint32_t>(config.min_samples_leaf);
    fp.min_hessian_leaf = static_cast<float>(config.min_hessian_leaf);
    fp.l2_reg = static_cast<float>(config.l2_reg);

    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:x_buf offset:0 atIndex:0];
    [enc setBuffer:rg_buf offset:0 atIndex:1];
    [enc setBuffer:rh_buf offset:0 atIndex:2];
    [enc setBuffer:w_buf offset:0 atIndex:3];
    [enc setBuffer:pair_buf offset:0 atIndex:4];
    [enc setBuffer:out_buf offset:0 atIndex:5];
    [enc setBytes:&fp length:sizeof(fp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(npairs), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    CheckCmdCompleted(cmd, "DetectFastInteractionsMetal");

    const auto* scores_f = reinterpret_cast<const float*>([out_buf contents]);
    for (size_t i = 0; i < npairs; ++i) {
      (*out_pair_scores)[i] = static_cast<double>(scores_f[i]);
    }
  }
  return true;
}

bool FitEBMInteractionsMetal(const uint8_t* x_main_col_major,
                             const uint16_t* x_inter_pairs_col_major,
                             const double* labels,
                             const double* weights,
                             const uint8_t* bag_is_train,
                             const int32_t* main_bin_offsets,
                             const double* bag_init_scores,
                             const double* bag_main_shapes,
                             const std::vector<std::pair<int32_t, int32_t>>& interaction_pairs,
                             const int32_t* inter_bins_a,
                             const int32_t* inter_bins_b,
                             const int32_t* inter_cell_offsets,
                             int64_t nrow,
                             int32_t ncol,
                             int32_t total_main_bins,
                             int32_t total_inter_cells,
                             const EBMConfig& config,
                             std::vector<double>* out_bag_inter_shapes,
                             std::vector<int32_t>* out_best_rounds) {
  const int32_t M = config.outer_bags;
  const int32_t C = (config.objective == EBMObjective::kMulticlass) ? config.num_class : 1;
  const int32_t K = static_cast<int32_t>(interaction_pairs.size());
  if (C > kMaxMetalClasses || config.max_interaction_leaves > kMaxMetalLeaves || nrow <= 0 ||
      nrow > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    return false;
  }
  const size_t bag_inter_size = static_cast<size_t>(C) * static_cast<size_t>(total_inter_cells);
  out_bag_inter_shapes->assign(static_cast<size_t>(M) * bag_inter_size, 0.0);
  out_best_rounds->assign(static_cast<size_t>(M), 0);
  if (K <= 0 || config.max_interaction_rounds <= 0 || total_inter_cells <= 0) {
    return true;
  }

  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("FitEBMInteractionsMetal: Metal device is not available.");
  }

  const size_t scores_bytes = static_cast<size_t>(M) * static_cast<size_t>(C) *
                              static_cast<size_t>(nrow) * sizeof(float);
  const size_t x_pairs_bytes = static_cast<size_t>(K) * static_cast<size_t>(nrow) * sizeof(uint16_t);
  if (scores_bytes > ctx.MaxBufferLength() || x_pairs_bytes > ctx.MaxBufferLength()) {
    return false;
  }

  const bool global_es =
      (config.validation_size > 0.0 && nrow >= 2 && config.early_stopping_rounds > 0);
  bool any_val_bag = false;
  if (global_es) {
    for (int32_t bag = 0; bag < M; ++bag) {
      const uint8_t* is_tr = bag_is_train + static_cast<size_t>(bag) * static_cast<size_t>(nrow);
      for (int64_t r = 0; r < nrow; ++r) {
        if (!is_tr[r] && (weights == nullptr || weights[r] > 0.0)) {
          any_val_bag = true;
          break;
        }
      }
      if (any_val_bag) break;
    }
  }
  const bool use_es = global_es && any_val_bag;

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();

    id<MTLComputePipelineState> pso_zero = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("ebm_metal", kEBMMetalShaderSource, "ebm_zero_hist_2d");
    id<MTLComputePipelineState> pso_hist = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("ebm_metal", kEBMMetalShaderSource, "ebm_hist_2d_accum");
    id<MTLComputePipelineState> pso_fit = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("ebm_metal", kEBMMetalShaderSource, "ebm_fit_2d_tree");
    id<MTLComputePipelineState> pso_upd = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("ebm_metal", kEBMMetalShaderSource, "ebm_apply_delta_2d");
    id<MTLComputePipelineState> pso_val = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("ebm_metal", kEBMMetalShaderSource, "ebm_val_loss_step");

    id<MTLBuffer> xp_buf = [dev newBufferWithBytes:x_inter_pairs_col_major
                                            length:x_pairs_bytes
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> y_buf = [dev newBufferWithLength:static_cast<size_t>(nrow) * sizeof(float)
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> w_buf = [dev newBufferWithLength:static_cast<size_t>(nrow) * sizeof(float)
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> mask_buf = [dev newBufferWithBytes:bag_is_train
                                              length:static_cast<size_t>(M) * static_cast<size_t>(nrow)
                                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> scores_buf = [dev newBufferWithLength:scores_bytes
                                                options:MTLResourceStorageModeShared];
    const size_t shape_bytes = static_cast<size_t>(M) * bag_inter_size * sizeof(float);
    id<MTLBuffer> cur_shape_buf = [dev newBufferWithLength:shape_bytes
                                                   options:MTLResourceStorageModeShared];
    id<MTLBuffer> best_shape_buf = [dev newBufferWithLength:shape_bytes
                                                    options:MTLResourceStorageModeShared];
    const size_t hist_gh_bytes = static_cast<size_t>(M) * static_cast<size_t>(C) * 1024 * sizeof(float);
    const size_t hist_c_bytes = static_cast<size_t>(M) * 1024 * sizeof(uint32_t);
    id<MTLBuffer> hist_g_buf = [dev newBufferWithLength:hist_gh_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> hist_h_buf = [dev newBufferWithLength:hist_gh_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> hist_c_buf = [dev newBufferWithLength:hist_c_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> delta_buf = [dev newBufferWithLength:hist_gh_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> state_buf = [dev newBufferWithLength:static_cast<size_t>(M) * sizeof(MetalEBMBagState)
                                               options:MTLResourceStorageModeShared];

    const double label_shift = (config.objective == EBMObjective::kRegression)
                                   ? ComputeRegressionLabelShift(labels, weights, nrow)
                                   : 0.0;
    auto* y_f = reinterpret_cast<float*>([y_buf contents]);
    auto* w_f = reinterpret_cast<float*>([w_buf contents]);
    for (int64_t r = 0; r < nrow; ++r) {
      y_f[r] = static_cast<float>(labels[r] - label_shift);
      w_f[r] = (weights != nullptr) ? static_cast<float>(weights[r]) : 1.0f;
    }

    // Initialize bag scores from init + fitted main shapes (exact match with CPU stage 3 start).
    auto* sc_f = reinterpret_cast<float*>([scores_buf contents]);
    for (int32_t bag = 0; bag < M; ++bag) {
      for (int32_t c = 0; c < C; ++c) {
        const double init_v = bag_init_scores[static_cast<size_t>(bag) * C + c] - label_shift;
        const double* m_sh = bag_main_shapes +
                             (static_cast<size_t>(bag) * C + c) * static_cast<size_t>(total_main_bins);
        float* dst = sc_f + (static_cast<size_t>(bag) * C + c) * static_cast<size_t>(nrow);
        for (int64_t r = 0; r < nrow; ++r) {
          double s = init_v;
          for (int32_t f = 0; f < ncol; ++f) {
            const uint8_t b = x_main_col_major[static_cast<size_t>(f) * static_cast<size_t>(nrow) + r];
            s += m_sh[main_bin_offsets[f] + b];
          }
          dst[r] = static_cast<float>(s);
        }
      }
    }
    std::memset([cur_shape_buf contents], 0, shape_bytes);
    std::memset([best_shape_buf contents], 0, shape_bytes);

    auto* states = reinterpret_cast<MetalEBMBagState*>([state_buf contents]);
    for (int32_t bag = 0; bag < M; ++bag) {
      states[bag].best_val_loss = std::numeric_limits<float>::infinity();
      states[bag].best_round = 0;
      states[bag].no_improve = 0;
      states[bag].active = 1u;
    }

    const uint32_t num_tiles = static_cast<uint32_t>(
        std::max<int64_t>(1, std::min<int64_t>(32, (nrow + 4095) / 4096)));

    if (use_es) {
      MetalEBMValParams vp{};
      vp.nrow = static_cast<uint32_t>(nrow);
      vp.num_bags = static_cast<uint32_t>(M);
      vp.num_classes = static_cast<uint32_t>(C);
      vp.objective = static_cast<uint32_t>(config.objective);
      vp.shape_len = static_cast<uint32_t>(bag_inter_size);
      vp.cur_round = 0;
      vp.early_stopping_rounds = config.early_stopping_rounds;

      id<MTLCommandBuffer> cmd = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:pso_val];
      [enc setBuffer:scores_buf offset:0 atIndex:0];
      [enc setBuffer:y_buf offset:0 atIndex:1];
      [enc setBuffer:w_buf offset:0 atIndex:2];
      [enc setBuffer:mask_buf offset:0 atIndex:3];
      [enc setBuffer:cur_shape_buf offset:0 atIndex:4];
      [enc setBuffer:best_shape_buf offset:0 atIndex:5];
      [enc setBuffer:state_buf offset:0 atIndex:6];
      [enc setBytes:&vp length:sizeof(vp) atIndex:7];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      CheckCmdCompleted(cmd, "FitEBMInteractionsMetal(init_val)");
    }

    std::vector<int32_t> ord;
    const uint32_t zero_threads = static_cast<uint32_t>(M * C * 1024);
    const NSUInteger zero_tg = (zero_threads + 255u) / 256u;
    const NSUInteger upd_gx = (static_cast<NSUInteger>(nrow) + 255u) / 256u;
    const NSUInteger fit_gx = static_cast<NSUInteger>(C);
    const NSUInteger fit_gy = static_cast<NSUInteger>(M);

    for (int32_t r0 = 0; r0 < config.max_interaction_rounds; r0 += kRoundBatchSize) {
      const int32_t r1 = std::min<int32_t>(config.max_interaction_rounds, r0 + kRoundBatchSize);
      @autoreleasepool {
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        for (int32_t round = r0; round < r1; ++round) {
          BuildRoundOrderMetal(K, round, config.seed ^ 0xA5A5A5A5A5A5A5A5ULL,
                               config.shuffle_features, &ord);
          for (int32_t step = 0; step < K; ++step) {
            const int32_t k = ord[static_cast<size_t>(step)];
            MetalEBMInterStepParams sp{};
            sp.nrow = static_cast<uint32_t>(nrow);
            sp.num_bags = static_cast<uint32_t>(M);
            sp.num_classes = static_cast<uint32_t>(C);
            sp.objective = static_cast<uint32_t>(config.objective);
            sp.pair_idx = static_cast<uint32_t>(k);
            sp.bins_a = static_cast<uint32_t>(inter_bins_a[k]);
            sp.bins_b = static_cast<uint32_t>(inter_bins_b[k]);
            sp.cell_offset = static_cast<uint32_t>(inter_cell_offsets[k]);
            sp.total_inter_cells = static_cast<uint32_t>(total_inter_cells);
            sp.max_leaves = static_cast<uint32_t>(config.max_interaction_leaves);
            sp.min_samples_leaf = static_cast<uint32_t>(config.min_samples_leaf);
            sp.num_tiles = num_tiles;
            sp.min_hessian_leaf = static_cast<float>(config.min_hessian_leaf);
            sp.l2_reg = static_cast<float>(config.l2_reg);
            sp.learning_rate = static_cast<float>(config.interaction_learning_rate);

            [enc setComputePipelineState:pso_zero];
            [enc setBuffer:hist_g_buf offset:0 atIndex:0];
            [enc setBuffer:hist_h_buf offset:0 atIndex:1];
            [enc setBuffer:hist_c_buf offset:0 atIndex:2];
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(zero_tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_hist];
            [enc setBuffer:xp_buf offset:0 atIndex:0];
            [enc setBuffer:y_buf offset:0 atIndex:1];
            [enc setBuffer:w_buf offset:0 atIndex:2];
            [enc setBuffer:mask_buf offset:0 atIndex:3];
            [enc setBuffer:scores_buf offset:0 atIndex:4];
            [enc setBuffer:state_buf offset:0 atIndex:5];
            [enc setBuffer:hist_g_buf offset:0 atIndex:6];
            [enc setBuffer:hist_h_buf offset:0 atIndex:7];
            [enc setBuffer:hist_c_buf offset:0 atIndex:8];
            [enc setBytes:&sp length:sizeof(sp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(num_tiles, static_cast<NSUInteger>(M), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_fit];
            [enc setBuffer:hist_g_buf offset:0 atIndex:0];
            [enc setBuffer:hist_h_buf offset:0 atIndex:1];
            [enc setBuffer:hist_c_buf offset:0 atIndex:2];
            [enc setBuffer:state_buf offset:0 atIndex:3];
            [enc setBuffer:cur_shape_buf offset:0 atIndex:4];
            [enc setBuffer:delta_buf offset:0 atIndex:5];
            [enc setBytes:&sp length:sizeof(sp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(fit_gx, fit_gy, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:pso_upd];
            [enc setBuffer:xp_buf offset:0 atIndex:0];
            [enc setBuffer:delta_buf offset:0 atIndex:1];
            [enc setBuffer:state_buf offset:0 atIndex:2];
            [enc setBuffer:scores_buf offset:0 atIndex:3];
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(upd_gx, static_cast<NSUInteger>(M), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }

          if (use_es) {
            MetalEBMValParams vp{};
            vp.nrow = static_cast<uint32_t>(nrow);
            vp.num_bags = static_cast<uint32_t>(M);
            vp.num_classes = static_cast<uint32_t>(C);
            vp.objective = static_cast<uint32_t>(config.objective);
            vp.shape_len = static_cast<uint32_t>(bag_inter_size);
            vp.cur_round = round + 1;
            vp.early_stopping_rounds = config.early_stopping_rounds;

            [enc setComputePipelineState:pso_val];
            [enc setBuffer:scores_buf offset:0 atIndex:0];
            [enc setBuffer:y_buf offset:0 atIndex:1];
            [enc setBuffer:w_buf offset:0 atIndex:2];
            [enc setBuffer:mask_buf offset:0 atIndex:3];
            [enc setBuffer:cur_shape_buf offset:0 atIndex:4];
            [enc setBuffer:best_shape_buf offset:0 atIndex:5];
            [enc setBuffer:state_buf offset:0 atIndex:6];
            [enc setBytes:&vp length:sizeof(vp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
        }

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        CheckCmdCompleted(cmd, "FitEBMInteractionsMetal");
      }

      if (use_es) {
        bool any_active = false;
        for (int32_t bag = 0; bag < M; ++bag) {
          if (states[bag].active != 0u) {
            any_active = true;
            break;
          }
        }
        if (!any_active) break;
      }
    }

    const float* chosen = reinterpret_cast<const float*>(
        [use_es ? best_shape_buf : cur_shape_buf contents]);
    const size_t total_els = static_cast<size_t>(M) * bag_inter_size;
    for (size_t i = 0; i < total_els; ++i) {
      (*out_bag_inter_shapes)[i] = static_cast<double>(chosen[i]);
    }
    for (int32_t bag = 0; bag < M; ++bag) {
      (*out_best_rounds)[static_cast<size_t>(bag)] =
          use_es ? states[bag].best_round : config.max_interaction_rounds;
    }
  }
  return true;
}

bool PredictOrExplainEBMMetal(const EBMModel& model,
                              const float* data_row_major,
                              int64_t nrow,
                              bool raw_score,
                              bool explain_local,
                              double* out_buf) {
  if (nrow <= 0) return true;
  const int32_t C = model.num_score_cols;
  if (C > kMaxMetalClasses) return false;
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("PredictOrExplainEBMMetal: Metal device is not available.");
  }

  const int32_t P = model.num_features;
  const int32_t T = static_cast<int32_t>(model.terms.size());

  std::vector<MetalEBMFeatMeta> fmeta(static_cast<size_t>(P));
  std::vector<float> all_edges;
  std::vector<uint8_t> all_m2i;
  for (int32_t f = 0; f < P; ++f) {
    const auto& fb = model.features[static_cast<size_t>(f)];
    fmeta[static_cast<size_t>(f)].is_categorical = fb.is_categorical ? 1u : 0u;
    fmeta[static_cast<size_t>(f)].num_main_bins = static_cast<uint32_t>(fb.num_main_bins);
    fmeta[static_cast<size_t>(f)].edge_offset = static_cast<uint32_t>(all_edges.size());
    fmeta[static_cast<size_t>(f)].num_edges = static_cast<uint32_t>(fb.bin_edges.size());
    fmeta[static_cast<size_t>(f)].m2i_offset = static_cast<uint32_t>(all_m2i.size());
    for (double e : fb.bin_edges) {
      // For numerical upper_bound(edges, double(raw_val)) with shader test (edges[mid] <= raw_val):
      // double(x) >= e  <=>  x >= ceil_f32(e), so non-representable edges must round upward.
      float ef = static_cast<float>(e);
      if (!fb.is_categorical && std::isfinite(e) && static_cast<double>(ef) < e) {
        ef = std::nextafter(ef, std::numeric_limits<float>::infinity());
      }
      all_edges.push_back(ef);
    }
    all_m2i.insert(all_m2i.end(), fb.main_to_inter.begin(), fb.main_to_inter.end());
  }
  if (all_edges.empty()) all_edges.push_back(0.0f);
  if (all_m2i.empty()) all_m2i.push_back(0u);

  std::vector<MetalEBMTermMeta> tmeta(static_cast<size_t>(T));
  std::vector<float> all_scores;
  for (int32_t t = 0; t < T; ++t) {
    const auto& term = model.terms[static_cast<size_t>(t)];
    tmeta[static_cast<size_t>(t)].arity = static_cast<uint32_t>(term.features.size());
    tmeta[static_cast<size_t>(t)].f0 = static_cast<uint32_t>(term.features[0]);
    tmeta[static_cast<size_t>(t)].f1 = (term.features.size() > 1) ? static_cast<uint32_t>(term.features[1]) : 0u;
    tmeta[static_cast<size_t>(t)].dim1 = (term.bin_dims.size() > 1) ? static_cast<uint32_t>(term.bin_dims[1]) : 1u;
    tmeta[static_cast<size_t>(t)].score_offset = static_cast<uint32_t>(all_scores.size());
    for (double s : term.scores) all_scores.push_back(static_cast<float>(s));
  }
  if (all_scores.empty()) all_scores.push_back(0.0f);

  const bool add_reg_intercept_f64 =
      (!explain_local && model.objective == EBMObjective::kRegression && C == 1);
  std::vector<float> intercept_f(static_cast<size_t>(C), 0.0f);
  if (!add_reg_intercept_f64) {
    for (int32_t c = 0; c < C; ++c) intercept_f[static_cast<size_t>(c)] = static_cast<float>(model.intercept[c]);
  }

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("ebm_metal", kEBMMetalShaderSource, "ebm_predict_or_explain");

    id<MTLBuffer> fmeta_buf = [dev newBufferWithBytes:fmeta.data()
                                               length:std::max<size_t>(1, fmeta.size() * sizeof(MetalEBMFeatMeta))
                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> edges_buf = [dev newBufferWithBytes:all_edges.data()
                                               length:all_edges.size() * sizeof(float)
                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> m2i_buf = [dev newBufferWithBytes:all_m2i.data()
                                             length:all_m2i.size()
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> tmeta_buf = [dev newBufferWithBytes:tmeta.data()
                                               length:std::max<size_t>(1, tmeta.size() * sizeof(MetalEBMTermMeta))
                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> sc_buf = [dev newBufferWithBytes:all_scores.data()
                                            length:all_scores.size() * sizeof(float)
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> int_buf = [dev newBufferWithBytes:intercept_f.data()
                                             length:intercept_f.size() * sizeof(float)
                                            options:MTLResourceStorageModeShared];

    const size_t out_cols = explain_local
                                ? (static_cast<size_t>(T) * static_cast<size_t>(C))
                                : static_cast<size_t>(C);
    const size_t per_row_bytes =
        (static_cast<size_t>(P) + out_cols) * sizeof(float);
    const size_t max_chunk_bytes = std::min<size_t>(256ULL << 20, ctx.MaxBufferLength() / 4);
    const int64_t max_chunk_rows = std::max<int64_t>(
        1, static_cast<int64_t>(max_chunk_bytes / std::max<size_t>(per_row_bytes, 4)));

    for (int64_t start = 0; start < nrow; start += max_chunk_rows) {
      const int64_t chunk = std::min<int64_t>(max_chunk_rows, nrow - start);
      const size_t in_bytes = static_cast<size_t>(chunk) * static_cast<size_t>(P) * sizeof(float);
      const size_t out_bytes = static_cast<size_t>(chunk) * out_cols * sizeof(float);

      id<MTLBuffer> in_buf = [dev newBufferWithBytes:data_row_major + static_cast<size_t>(start) * static_cast<size_t>(P)
                                              length:std::max<size_t>(4, in_bytes)
                                             options:MTLResourceStorageModeShared];
      id<MTLBuffer> out_mtl = [dev newBufferWithLength:std::max<size_t>(4, out_bytes)
                                               options:MTLResourceStorageModeShared];

      MetalEBMPredictParams pp{};
      pp.nrow = static_cast<uint32_t>(chunk);
      pp.ncol = static_cast<uint32_t>(P);
      pp.num_terms = static_cast<uint32_t>(T);
      pp.num_classes = static_cast<uint32_t>(C);
      pp.objective = static_cast<uint32_t>(model.objective);
      pp.raw_score = raw_score ? 1u : 0u;
      pp.explain_local = explain_local ? 1u : 0u;

      id<MTLCommandBuffer> cmd = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:in_buf offset:0 atIndex:0];
      [enc setBuffer:fmeta_buf offset:0 atIndex:1];
      [enc setBuffer:edges_buf offset:0 atIndex:2];
      [enc setBuffer:m2i_buf offset:0 atIndex:3];
      [enc setBuffer:tmeta_buf offset:0 atIndex:4];
      [enc setBuffer:sc_buf offset:0 atIndex:5];
      [enc setBuffer:int_buf offset:0 atIndex:6];
      [enc setBuffer:out_mtl offset:0 atIndex:7];
      [enc setBytes:&pp length:sizeof(pp) atIndex:8];
      const NSUInteger num_tg = (static_cast<NSUInteger>(chunk) + 255u) / 256u;
      [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      CheckCmdCompleted(cmd, "PredictOrExplainEBMMetal");

      const auto* res = reinterpret_cast<const float*>([out_mtl contents]);
      const size_t chunk_els = static_cast<size_t>(chunk) * out_cols;
      double* dst = out_buf + static_cast<size_t>(start) * out_cols;
      if (add_reg_intercept_f64) {
        const double reg_intercept = model.intercept[0];
        for (size_t i = 0; i < chunk_els; ++i) {
          dst[i] = reg_intercept + static_cast<double>(res[i]);
        }
      } else {
        for (size_t i = 0; i < chunk_els; ++i) {
          dst[i] = static_cast<double>(res[i]);
        }
      }
    }
  }
  return true;
}

}  // namespace metal_ebm
}  // namespace Falcata

#endif  // USE_METAL
