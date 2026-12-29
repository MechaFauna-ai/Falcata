/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/ebm.h>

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
#include <utility>
#include <vector>

#include "../../metal/metal_context.hpp"

namespace Falcata {
namespace metal_ebm {

namespace {

constexpr int32_t kRoundBatchSize = 16;
constexpr int64_t kFused1DMaxRows = 24576;
constexpr int32_t kFused1DMaxLeaves = 64;
constexpr int64_t kFused2DMaxRows = 24576;
constexpr int32_t kFused2DMaxLeaves = 32;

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
  uint32_t leaf_cap;
};
static_assert(sizeof(MetalEBMInterStepParams) == 64, "MetalEBMInterStepParams must be 64 bytes");

struct alignas(16) MetalEBMInitInterParams {
  uint32_t nrow;
  uint32_t ncol;
  uint32_t num_bags;
  uint32_t num_classes;
  uint32_t total_main_bins;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(MetalEBMInitInterParams) == 32, "MetalEBMInitInterParams must be 32 bytes");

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

struct Leaf2DMetalHost {
  int32_t a0, a1, b0, b1;
  float g, h, val;
  uint32_t cnt;
};
static_assert(sizeof(Leaf2DMetalHost) == 32, "Leaf2DMetalHost must be 32 bytes");

static const char* const kEBMMetalShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant float kHessFloor = 1e-16f;
constant float kMinDenom = 1e-20f;
constant float kSplitGainRelEps = 1e-6f;

inline bool is_significant_gain(float gain, float parent_obj, float child_obj) {
  if (!isfinite(gain) || !(gain > 0.0f)) return false;
  const float scale = fmax(fabs(parent_obj), fabs(child_obj));
  return gain > kSplitGainRelEps * scale;
}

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
  uint leaf_cap;
};

struct MetalEBMInitInterParams {
  uint nrow;
  uint ncol;
  uint num_bags;
  uint num_classes;
  uint total_main_bins;
  uint pad0;
  uint pad1;
  uint pad2;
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

struct Leaf1DMetal {
  uint range_flags;  // bits 0..8: lo+1, bits 9..17: hi+1, bits 18..19: flags (bit 0: has_missing, bit 1: missing_only)
  float g;
  float h;
  uint cnt;
  float bound_lo;
  float bound_hi;
  float val;
};

inline uint leaf1d_pack(int lo, int hi, uint flags) {
  return (uint(lo + 1) & 0x1FFu) | ((uint(hi + 1) & 0x1FFu) << 9) | ((flags & 3u) << 18);
}
inline int leaf1d_lo(Leaf1DMetal lf) { return int(lf.range_flags & 0x1FFu) - 1; }
inline int leaf1d_hi(Leaf1DMetal lf) { return int((lf.range_flags >> 9) & 0x1FFu) - 1; }
inline uint leaf1d_flags(Leaf1DMetal lf) { return (lf.range_flags >> 18) & 3u; }

struct Leaf2DMetal {
  int a0, a1, b0, b1;
  float g, h, val;
  uint cnt;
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

// Guard against float32 prefix cancellation (e.g. 1e8 weights adjacent to 1.0 weights):
// whenever lo > 0 and the subtracted sum is ill-conditioned relative to the prefix magnitude,
// recompute directly from the bin histograms.
template <typename HGPtr, typename HHPtr>
inline void sum_1d_range_safe(
    int lo,
    int hi,
    threadgroup const float* pref_g,
    threadgroup const float* pref_h,
    threadgroup const uint* pref_c,
    HGPtr hg,
    HHPtr hh,
    threadgroup const uchar* order,
    thread float& out_g,
    thread float& out_h,
    thread uint& out_c) {
  out_c = pref_c[hi + 1] - pref_c[lo];
  float g = pref_g[hi + 1] - pref_g[lo];
  float h = pref_h[hi + 1] - pref_h[lo];
  if (lo > 0 && out_c > 0u &&
      (h <= 1e-4f * pref_h[hi + 1] ||
       fabs(g) <= 1e-4f * (fabs(pref_g[hi + 1]) + fabs(pref_g[lo])))) {
    g = 0.0f;
    h = 0.0f;
    for (int i = lo; i <= hi; ++i) {
      const int b = int(order[i]);
      g += hg[b];
      h += hh[b];
    }
  }
  out_g = g;
  out_h = h;
}

// =========================================================================
// Shared 256-thread parallel 1D tree fitter operating on histograms
// Supports up to 256 leaves with exact deterministic CPU tie-breaking.
// =========================================================================
template <typename HGPtr, typename HHPtr, typename HCPtr>
inline bool fit_1d_tree_tg_parallel(
    HGPtr hg,
    HHPtr hh,
    HCPtr hc,
    threadgroup uchar* order,
    threadgroup float* pref_g,
    threadgroup float* pref_h,
    threadgroup uint* pref_c,
    threadgroup Leaf1DMetal* leaves,
    uint leaf_cap,
    threadgroup uchar* bin_to_leaf,
    threadgroup float* scratch_f,  // disjoint lifetimes: keys -> red_gain -> tg_delta
    threadgroup uint* red_key,
    threadgroup float* sg_g,
    threadgroup float* sg_h,
    threadgroup uint* sg_c,
    threadgroup uint* tg_ctrl,  // [0]=ok/stop, [1]=did_split, [2]=num_leaves, [3]=miss_leaf, [4]=best_s, [5]=par_hi, [6]=best_mode
    device float* sh,
    constant MetalEBMMainStepParams& p,
    uint tid,
    uint tg_size,
    uint sg_id,
    uint lane,
    uint sgs_per_tg,
    uint sg_size) {
  const uint B = p.num_bins;
  const int valid_bins = int(B) - 1;
  if (valid_bins <= 0 || p.max_leaves < 2u) {
    for (uint b = tid; b < B; b += tg_size) scratch_f[b] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return false;
  }

  const int miss_bin = valid_bins;
  const bool miss_present = (hc[miss_bin] > 0u);
  const uint min_cnt = p.min_samples_leaf;
  const uint two_min_cnt = 2u * min_cnt;

  if (tid < uint(valid_bins)) {
    order[tid] = uchar(tid);
    bin_to_leaf[tid] = 0u;
    if (p.is_categorical != 0u) {
      scratch_f[tid] = (hc[tid] > 0u && hh[tid] > kMinDenom) ? (-hg[tid] / hh[tid]) : 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (p.is_categorical != 0u && valid_bins > 1) {
    if (tid == 0u) {
      for (int i = 1; i < valid_bins; ++i) {
        int key_bin = int(order[i]);
        bool kp = (hc[key_bin] > 0u);
        float kv = scratch_f[key_bin];
        int j = i - 1;
        while (j >= 0) {
          int ob = int(order[j]);
          bool op = (hc[ob] > 0u);
          bool after = false;
          if (op != kp) {
            after = (!op && kp);
          } else if (scratch_f[ob] != kv) {
            after = (scratch_f[ob] > kv);
          } else {
            after = (ob > key_bin);
          }
          if (!after) break;
          order[j + 1] = uchar(ob);
          --j;
        }
        order[j + 1] = uchar(key_bin);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Parallel 2-level SIMD prefix sum for pref_g, pref_h, pref_c.
  {
    const float vg = (tid < uint(valid_bins)) ? hg[int(order[tid])] : 0.0f;
    const float vh = (tid < uint(valid_bins)) ? hh[int(order[tid])] : 0.0f;
    const uint vc = (tid < uint(valid_bins)) ? hc[int(order[tid])] : 0u;
    const float pg_s = simd_prefix_inclusive_sum(vg);
    const float ph_s = simd_prefix_inclusive_sum(vh);
    const uint pc_s = simd_prefix_inclusive_sum(vc);
    if (lane == sg_size - 1u) {
      sg_g[sg_id] = pg_s;
      sg_h[sg_id] = ph_s;
      sg_c[sg_id] = pc_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float ag = 0.0f, ah = 0.0f;
      uint ac = 0u;
      for (uint s = 0u; s < sgs_per_tg; ++s) {
        float tg = sg_g[s]; sg_g[s] = ag; ag += tg;
        float th = sg_h[s]; sg_h[s] = ah; ah += th;
        uint tc = sg_c[s]; sg_c[s] = ac; ac += tc;
      }
      pref_g[0] = 0.0f;
      pref_h[0] = 0.0f;
      pref_c[0] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(valid_bins)) {
      pref_g[tid + 1u] = pg_s + sg_g[sg_id];
      pref_h[tid + 1u] = ph_s + sg_h[sg_id];
      pref_c[tid + 1u] = pc_s + sg_c[sg_id];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    Leaf1DMetal root;
    root.range_flags = leaf1d_pack(0, valid_bins - 1, miss_present ? 1u : 0u);
    root.g = pref_g[valid_bins] + (miss_present ? hg[miss_bin] : 0.0f);
    root.h = pref_h[valid_bins] + (miss_present ? hh[miss_bin] : 0.0f);
    root.cnt = pref_c[valid_bins] + (miss_present ? hc[miss_bin] : 0u);
    root.bound_lo = -INFINITY;
    root.bound_hi = INFINITY;
    bool ok = (root.cnt >= two_min_cnt && root.h >= 2.0f * p.min_hessian_leaf &&
               root.h + p.l2_reg > kMinDenom);
    if (ok) {
      root.val = -root.g / (root.h + p.l2_reg);
      ok = isfinite(root.val);
    }
    leaves[0] = root;
    tg_ctrl[0] = ok ? 1u : 0u;
    tg_ctrl[1] = 0u;  // did_split
    tg_ctrl[2] = 1u;  // num_leaves
    tg_ctrl[3] = 0u;  // miss_leaf
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_ctrl[0] == 0u) {
    for (uint b = tid; b < B; b += tg_size) scratch_f[b] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return false;
  }

  const uint max_lf = min(p.max_leaves, leaf_cap);
  const float miss_g = miss_present ? hg[miss_bin] : 0.0f;
  const float miss_h = miss_present ? hh[miss_bin] : 0.0f;
  const uint miss_c = miss_present ? hc[miss_bin] : 0u;

  while (tg_ctrl[2] < max_lf) {
    float my_gain = -INFINITY;
    uint my_key = 0xFFFFFFFFu;

    if (int(tid) < valid_bins) {
      const int s = int(tid);
      const uint li = uint(bin_to_leaf[s]);
      const Leaf1DMetal lf = leaves[li];
      const int lf_lo = leaf1d_lo(lf);
      const int lf_hi = leaf1d_hi(lf);
      const uint lf_fl = leaf1d_flags(lf);
      const bool lf_has_missing = ((lf_fl & 1u) != 0u);
      const bool lf_missing_only = ((lf_fl & 2u) != 0u);
      if (!lf_missing_only && lf.cnt >= two_min_cnt) {
        const float parent_obj = leaf_obj(lf.g, lf.h, p.l2_reg, lf.val);
        if (s < lf_hi) {
          if (hc[int(order[s])] > 0u) {
            float gl0 = 0.0f, hl0 = 0.0f, gr0 = 0.0f, hr0 = 0.0f;
            uint cl0 = 0u, cr0 = 0u;
            sum_1d_range_safe(lf_lo, s, pref_g, pref_h, pref_c, hg, hh, order, gl0, hl0, cl0);
            sum_1d_range_safe(s + 1, lf_hi, pref_g, pref_h, pref_c, hg, hh, order, gr0, hr0, cr0);

            const int n_modes = lf_has_missing ? 2 : 1;
            for (int mi = 0; mi < n_modes; ++mi) {
              const int mode = lf_has_missing ? (mi + 1) : 0;
              const float gl = gl0 + (mode == 1 ? miss_g : 0.0f);
              const float hl = hl0 + (mode == 1 ? miss_h : 0.0f);
              const uint cl = cl0 + (mode == 1 ? miss_c : 0u);
              const float gr = gr0 + (mode == 2 ? miss_g : 0.0f);
              const float hr = hr0 + (mode == 2 ? miss_h : 0.0f);
              const uint cr = cr0 + (mode == 2 ? miss_c : 0u);
              if (cl < min_cnt || cr < min_cnt) continue;
              if (hl < p.min_hessian_leaf || hr < p.min_hessian_leaf) continue;
              if (hl + p.l2_reg <= kMinDenom || hr + p.l2_reg <= kMinDenom) continue;
              const float vl = clamp_f(-gl / (hl + p.l2_reg), lf.bound_lo, lf.bound_hi);
              const float vr = clamp_f(-gr / (hr + p.l2_reg), lf.bound_lo, lf.bound_hi);
              if (!isfinite(vl) || !isfinite(vr)) continue;
              if (p.monotone > 0 && vl > vr) continue;
              if (p.monotone < 0 && vl < vr) continue;
              const float child_obj = leaf_obj(gl, hl, p.l2_reg, vl) + leaf_obj(gr, hr, p.l2_reg, vr);
              const float gain = child_obj - parent_obj;
              if (is_significant_gain(gain, parent_obj, child_obj) && gain > my_gain) {
                my_gain = gain;
                my_key = (li << 12) | (uint(s) << 2) | uint(mode);
              }
            }
          }
        } else if (s == lf_hi && lf_has_missing) {
          float gl = 0.0f, hl = 0.0f;
          uint cl = 0u;
          sum_1d_range_safe(lf_lo, lf_hi, pref_g, pref_h, pref_c, hg, hh, order, gl, hl, cl);
          const float gr = miss_g;
          const float hr = miss_h;
          const uint cr = miss_c;
          if (cl >= min_cnt && cr >= min_cnt &&
              hl >= p.min_hessian_leaf && hr >= p.min_hessian_leaf &&
              hl + p.l2_reg > kMinDenom && hr + p.l2_reg > kMinDenom) {
            const float vl = clamp_f(-gl / (hl + p.l2_reg), lf.bound_lo, lf.bound_hi);
            const float vr = -gr / (hr + p.l2_reg);
            if (isfinite(vl) && isfinite(vr)) {
              const float child_obj = leaf_obj(gl, hl, p.l2_reg, vl) + leaf_obj(gr, hr, p.l2_reg, vr);
              const float gain = child_obj - parent_obj;
              if (is_significant_gain(gain, parent_obj, child_obj)) {
                my_gain = gain;
                my_key = (li << 12) | (uint(s) << 2) | 3u;
              }
            }
          }
        }
      }
    }

    scratch_f[tid] = my_gain;
    red_key[tid] = my_key;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint off = tg_size >> 1; off > 0u; off >>= 1) {
      if (tid < off) {
        const float og = scratch_f[tid + off];
        const uint ok_k = red_key[tid + off];
        const float cg = scratch_f[tid];
        const uint ck = red_key[tid];
        if (og > cg || (og == cg && ok_k < ck)) {
          scratch_f[tid] = og;
          red_key[tid] = ok_k;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
      if (red_key[0] == 0xFFFFFFFFu || !(scratch_f[0] > 0.0f)) {
        tg_ctrl[0] = 0u;  // stop
      } else {
        const uint key = red_key[0];
        const uint best_leaf = key >> 12;
        const int best_s = int((key >> 2) & 0x3FFu);
        const uint best_mode = key & 3u;
        const Leaf1DMetal par = leaves[best_leaf];
        const int par_lo = leaf1d_lo(par);
        const int par_hi = leaf1d_hi(par);
        const uint new_idx = tg_ctrl[2];

        Leaf1DMetal lc, rc;
        if (best_mode == 3u) {
          float gl = 0.0f, hl = 0.0f;
          uint cl = 0u;
          sum_1d_range_safe(par_lo, par_hi, pref_g, pref_h, pref_c, hg, hh, order, gl, hl, cl);
          lc = par;
          lc.range_flags = leaf1d_pack(par_lo, par_hi, 0u);
          lc.g = gl; lc.h = hl; lc.cnt = cl;
          lc.val = clamp_f(-gl / (hl + p.l2_reg), par.bound_lo, par.bound_hi);
          rc.range_flags = leaf1d_pack(0, -1, 3u);
          rc.g = miss_g; rc.h = miss_h; rc.cnt = miss_c;
          rc.bound_lo = -INFINITY; rc.bound_hi = INFINITY;
          rc.val = -miss_g / (miss_h + p.l2_reg);
          tg_ctrl[3] = new_idx;
        } else {
          float gl0 = 0.0f, hl0 = 0.0f, gr0 = 0.0f, hr0 = 0.0f;
          uint cl0 = 0u, cr0 = 0u;
          sum_1d_range_safe(par_lo, best_s, pref_g, pref_h, pref_c, hg, hh, order, gl0, hl0, cl0);
          sum_1d_range_safe(best_s + 1, par_hi, pref_g, pref_h, pref_c, hg, hh, order, gr0, hr0, cr0);
          const float gl = gl0 + (best_mode == 1u ? miss_g : 0.0f);
          const float hl = hl0 + (best_mode == 1u ? miss_h : 0.0f);
          const uint cl = cl0 + (best_mode == 1u ? miss_c : 0u);
          const float gr = gr0 + (best_mode == 2u ? miss_g : 0.0f);
          const float hr = hr0 + (best_mode == 2u ? miss_h : 0.0f);
          const uint cr = cr0 + (best_mode == 2u ? miss_c : 0u);
          const float vl = clamp_f(-gl / (hl + p.l2_reg), par.bound_lo, par.bound_hi);
          const float vr = clamp_f(-gr / (hr + p.l2_reg), par.bound_lo, par.bound_hi);
          lc.range_flags = leaf1d_pack(par_lo, best_s, (best_mode == 1u) ? 1u : 0u);
          lc.g = gl; lc.h = hl; lc.cnt = cl; lc.val = vl;
          rc.range_flags = leaf1d_pack(best_s + 1, par_hi, (best_mode == 2u) ? 1u : 0u);
          rc.g = gr; rc.h = hr; rc.cnt = cr; rc.val = vr;
          if (p.monotone > 0) {
            const float mid = 0.5f * (vl + vr);
            lc.bound_lo = par.bound_lo; lc.bound_hi = mid;
            rc.bound_lo = mid; rc.bound_hi = par.bound_hi;
          } else if (p.monotone < 0) {
            const float mid = 0.5f * (vl + vr);
            lc.bound_lo = mid; lc.bound_hi = par.bound_hi;
            rc.bound_lo = par.bound_lo; rc.bound_hi = mid;
          } else {
            lc.bound_lo = par.bound_lo; lc.bound_hi = par.bound_hi;
            rc.bound_lo = par.bound_lo; rc.bound_hi = par.bound_hi;
          }
          if (best_mode == 2u) {
            tg_ctrl[3] = new_idx;
          }
        }
        leaves[best_leaf] = lc;
        leaves[new_idx] = rc;
        tg_ctrl[1] = 1u;  // did_split
        tg_ctrl[2] = new_idx + 1u;
        tg_ctrl[4] = uint(best_s);
        tg_ctrl[5] = uint(par_hi);
        tg_ctrl[6] = best_mode;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_ctrl[0] == 0u) break;

    if (tg_ctrl[6] != 3u && int(tid) > int(tg_ctrl[4]) && int(tid) <= int(tg_ctrl[5])) {
      bin_to_leaf[tid] = uchar(tg_ctrl[2] - 1u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint b = tid; b < B; b += tg_size) scratch_f[b] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_ctrl[1] == 0u) return false;

  if (tid < uint(valid_bins)) {
    const uint li = uint(bin_to_leaf[tid]);
    const float step = p.learning_rate * leaves[li].val;
    const int b = int(order[tid]);
    if (isfinite(step) && (p.is_categorical == 0u || hc[b] > 0u)) {
      scratch_f[b] = step;
      sh[b] += step;
    }
  }
  if (tid == 0u && miss_present) {
    const float step = p.learning_rate * leaves[tg_ctrl[3]].val;
    if (isfinite(step)) {
      scratch_f[miss_bin] = step;
      sh[miss_bin] += step;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return true;
}

// =========================================================================
// Stage 1: Fused single-kernel 1D step (C == 1, max_leaves <= 64, 1 TG per bag)
// =========================================================================
kernel void ebm_fused_1d_step(
    device const uchar* x_main [[buffer(0)]],
    device const float* labels [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device const uchar* bag_is_train [[buffer(3)]],
    device float* scores [[buffer(4)]],
    device const MetalEBMBagState* bag_state [[buffer(5)]],
    device float* cur_shape [[buffer(6)]],
    constant MetalEBMMainStepParams& p [[buffer(7)]],
    uint bag [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]],
    uint sg_size [[threads_per_simdgroup]]) {
  if (bag >= p.num_bags || bag_state[bag].active == 0u) return;

  threadgroup atomic_uint tg_ga[256];
  threadgroup atomic_uint tg_ha[256];
  threadgroup atomic_uint tg_ca[256];
  threadgroup float hg[256];
  threadgroup float hh[256];
  threadgroup uint hc[256];
  threadgroup uchar order[256];
  threadgroup float pref_g[257];
  threadgroup float pref_h[257];
  threadgroup uint pref_c[257];
  threadgroup Leaf1DMetal leaves[64];
  threadgroup uchar bin_to_leaf[256];
  threadgroup float scratch_f[256];
  threadgroup uint red_key[256];
  threadgroup float sg_g[32];
  threadgroup float sg_h[32];
  threadgroup uint sg_c[32];
  threadgroup uint tg_ctrl[8];

  const uint B = p.num_bins;
  const ulong nrow = ulong(p.nrow);
  device const uchar* x_col = x_main + ulong(p.feat_idx) * nrow;
  device const uchar* is_train = bag_is_train + ulong(bag) * nrow;
  device float* bag_scores = scores + ulong(bag) * nrow;

  if (tid < B) {
    atomic_store_explicit(&tg_ga[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_ha[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_ca[tid], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint r = tid; r < p.nrow; r += tg_size) {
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
    tg_atomic_add_f32(&tg_ga[b], g);
    tg_atomic_add_f32(&tg_ha[b], h);
    atomic_fetch_add_explicit(&tg_ca[b], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < B) {
    hg[tid] = as_type<float>(atomic_load_explicit(&tg_ga[tid], memory_order_relaxed));
    hh[tid] = as_type<float>(atomic_load_explicit(&tg_ha[tid], memory_order_relaxed));
    hc[tid] = atomic_load_explicit(&tg_ca[tid], memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device float* sh = cur_shape + ulong(bag) * ulong(p.total_main_bins) + ulong(p.bin_offset);
  const bool did_split = fit_1d_tree_tg_parallel(
      hg, hh, hc, order, pref_g, pref_h, pref_c, leaves, 64u, bin_to_leaf,
      scratch_f, red_key, sg_g, sg_h, sg_c, tg_ctrl, sh, p,
      tid, tg_size, sg_id, lane, sgs_per_tg, sg_size);

  if (did_split) {
    for (uint r = tid; r < p.nrow; r += tg_size) {
      float d = scratch_f[uint(x_col[r])];
      if (d != 0.0f) {
        bag_scores[r] += d;
      }
    }
  }
}

// =========================================================================
// Stage 1 (Multi-tile / Multiclass): supports arbitrary C (including C > 16)
// and arbitrary max_leaves (up to 256).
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
    // Multiclass (arbitrary C, including C > 16).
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
      int yc = int(rint(labels[r]));
      if (C <= 16u) {
        float exps[16];
        float sum_e = 0.0f;
        for (uint c = 0u; c < C; ++c) {
          float e = exp(bag_scores[ulong(c) * nrow + r] - max_s);
          exps[c] = e;
          sum_e += e;
        }
        float inv_s = 1.0f / sum_e;
        for (uint c = 0u; c < C; ++c) {
          float pr = exps[c] * inv_s;
          float g = w * (pr - (int(c) == yc ? 1.0f : 0.0f));
          float h = w * max(2.0f * pr * (1.0f - pr), kHessFloor);
          ulong idx = (ulong(bag) * ulong(C) + ulong(c)) * 256ul + ulong(b);
          dev_atomic_add_f32(&hist_g[idx], g);
          dev_atomic_add_f32(&hist_h[idx], h);
        }
      } else {
        float sum_e = 0.0f;
        for (uint c = 0u; c < C; ++c) {
          sum_e += exp(bag_scores[ulong(c) * nrow + r] - max_s);
        }
        float inv_s = 1.0f / sum_e;
        for (uint c = 0u; c < C; ++c) {
          float pr = exp(bag_scores[ulong(c) * nrow + r] - max_s) * inv_s;
          float g = w * (pr - (int(c) == yc ? 1.0f : 0.0f));
          float h = w * max(2.0f * pr * (1.0f - pr), kHessFloor);
          ulong idx = (ulong(bag) * ulong(C) + ulong(c)) * 256ul + ulong(b);
          dev_atomic_add_f32(&hist_g[idx], g);
          dev_atomic_add_f32(&hist_h[idx], h);
        }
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

kernel void ebm_fit_1d_tree(
    device float* hist_g_all [[buffer(0)]],
    device float* hist_h_all [[buffer(1)]],
    device uint* hist_c_all [[buffer(2)]],
    device const MetalEBMBagState* bag_state [[buffer(3)]],
    device float* cur_shape [[buffer(4)]],
    device float* delta_out [[buffer(5)]],
    constant MetalEBMMainStepParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]],
    uint sg_size [[threads_per_simdgroup]]) {
  const uint tid = tid2.x;
  const uint tg_size = tg_size2.x;
  const uint c = tg_id.x;
  const uint bag = tg_id.y;
  if (c >= p.num_classes || bag >= p.num_bags || bag_state[bag].active == 0u) return;

  threadgroup uchar order[256];
  threadgroup float pref_g[257];
  threadgroup float pref_h[257];
  threadgroup uint pref_c[257];
  threadgroup Leaf1DMetal leaves[256];
  threadgroup uchar bin_to_leaf[256];
  threadgroup float scratch_f[256];
  threadgroup uint red_key[256];
  threadgroup float sg_g[32];
  threadgroup float sg_h[32];
  threadgroup uint sg_c[32];
  threadgroup uint tg_ctrl[8];

  const uint B = p.num_bins;
  const ulong gh_base = (ulong(bag) * ulong(p.num_classes) + ulong(c)) * 256ul;
  const ulong c_base = ulong(bag) * 256ul;
  device float* hg_dev = hist_g_all + gh_base;
  device float* hh_dev = hist_h_all + gh_base;
  device uint* hc_dev = hist_c_all + c_base;
  device float* out_delta = delta_out + gh_base;

  device float* sh = cur_shape +
                     (ulong(bag) * ulong(p.num_classes) + ulong(c)) * ulong(p.total_main_bins) +
                     ulong(p.bin_offset);
  fit_1d_tree_tg_parallel(
      hg_dev, hh_dev, hc_dev, order, pref_g, pref_h, pref_c, leaves, 256u, bin_to_leaf,
      scratch_f, red_key, sg_g, sg_h, sg_c, tg_ctrl, sh, p,
      tid, tg_size, sg_id, lane, sgs_per_tg, sg_size);

  for (uint b = tid; b < B; b += tg_size) {
    out_delta[b] = scratch_f[b];
    if (p.num_classes == 1u) {
      hg_dev[b] = 0.0f;
      hh_dev[b] = 0.0f;
      hc_dev[b] = 0u;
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
        const float tol = 1e-6f * fabs(bag_state[bag].best_val_loss);
        if (isfinite(val_loss) && (!isfinite(bag_state[bag].best_val_loss) || val_loss < bag_state[bag].best_val_loss - tol)) {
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

  // In-place 2D prefix sums inside tg_g/tg_h/tg_c keep TG memory at 13 KB (fits shader validation <= 32 KB).
  threadgroup atomic_uint tg_g[1024];
  threadgroup atomic_uint tg_h[1024];
  threadgroup atomic_uint tg_c[1024];
  threadgroup float best_arr[256];

  const ulong nrow = ulong(p.nrow);
  device const uchar* xi = x_inter + ulong(pm.fi) * nrow;
  device const uchar* xj = x_inter + ulong(pm.fj) * nrow;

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
        uint idx = a * bb + b;
        ra += atomic_load_explicit(&tg_c[idx], memory_order_relaxed);
        uint above = (a > 0u) ? atomic_load_explicit(&tg_c[(a - 1u) * bb + b], memory_order_relaxed) : 0u;
        atomic_store_explicit(&tg_c[idx], ra + above, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint total_c = atomic_load_explicit(&tg_c[(num_a - 1u) * bb + (bb - 1u)], memory_order_relaxed);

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
          float above_g = (a > 0u) ? as_type<float>(atomic_load_explicit(&tg_g[(a - 1u) * bb + b], memory_order_relaxed)) : 0.0f;
          float above_h = (a > 0u) ? as_type<float>(atomic_load_explicit(&tg_h[(a - 1u) * bb + b], memory_order_relaxed)) : 0.0f;
          atomic_store_explicit(&tg_g[idx], as_type<uint>(acc_g + above_g), memory_order_relaxed);
          atomic_store_explicit(&tg_h[idx], as_type<uint>(acc_h + above_h), memory_order_relaxed);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float tot_g = as_type<float>(atomic_load_explicit(&tg_g[(num_a - 1u) * bb + (bb - 1u)], memory_order_relaxed));
    const float tot_h = as_type<float>(atomic_load_explicit(&tg_h[(num_a - 1u) * bb + (bb - 1u)], memory_order_relaxed));
    float local_best = 0.0f;
    if (tot_h + p.l2_reg > kMinDenom) {
      const float base_obj = (tot_g * tot_g) / (tot_h + p.l2_reg);
      const uint n_cuts = (num_a - 1u) * (bb - 1u);
      for (uint k = tid; k < n_cuts; k += tg_size) {
        uint a = k / (bb - 1u);
        uint b = k % (bb - 1u);
        uint top_idx = a * bb + (bb - 1u);
        uint tl_idx = a * bb + b;
        uint left_idx = (num_a - 1u) * bb + b;
        float g_top = as_type<float>(atomic_load_explicit(&tg_g[top_idx], memory_order_relaxed));
        float h_top = as_type<float>(atomic_load_explicit(&tg_h[top_idx], memory_order_relaxed));
        uint c_top = atomic_load_explicit(&tg_c[top_idx], memory_order_relaxed);
        float g_tl = as_type<float>(atomic_load_explicit(&tg_g[tl_idx], memory_order_relaxed));
        float h_tl = as_type<float>(atomic_load_explicit(&tg_h[tl_idx], memory_order_relaxed));
        uint c_tl = atomic_load_explicit(&tg_c[tl_idx], memory_order_relaxed);
        float g_tr = g_top - g_tl;
        float h_tr = h_top - h_tl;
        uint c_tr = c_top - c_tl;
        float g_left = as_type<float>(atomic_load_explicit(&tg_g[left_idx], memory_order_relaxed));
        float h_left = as_type<float>(atomic_load_explicit(&tg_h[left_idx], memory_order_relaxed));
        uint c_left = atomic_load_explicit(&tg_c[left_idx], memory_order_relaxed);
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
        if (is_significant_gain(gain, base_obj, q_obj) && gain > local_best) local_best = gain;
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
// Stage 3: GPU score initialization from main shapes + 2D interaction kernels
// =========================================================================

kernel void ebm_init_inter_scores(
    device const uchar* x_main [[buffer(0)]],
    device const int* main_bin_offsets [[buffer(1)]],
    device const float* bag_init_scores [[buffer(2)]],
    device const float* bag_main_shapes [[buffer(3)]],
    device float* scores [[buffer(4)]],
    constant MetalEBMInitInterParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint r = gid.x;
  const uint bc = gid.y;
  const uint total_bc = p.num_bags * p.num_classes;
  if (r >= p.nrow || bc >= total_bc) return;

  const ulong nrow = ulong(p.nrow);
  device const float* m_sh = bag_main_shapes + ulong(bc) * ulong(p.total_main_bins);
  float s = bag_init_scores[bc];
  for (uint f = 0u; f < p.ncol; ++f) {
    uint b = uint(x_main[ulong(f) * nrow + ulong(r)]);
    s += m_sh[uint(main_bin_offsets[f]) + b];
  }
  scores[ulong(bc) * nrow + ulong(r)] = s;
}

// Fused single-kernel 2D step (C == 1, max_interaction_leaves <= 32).
// Uses compact 66-entry scratch and reuses tg_ga for tg_delta (~14 KB TG mem).
kernel void ebm_fused_2d_step(
    device const ushort* x_pairs [[buffer(0)]],
    device const float* labels [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device const uchar* bag_is_train [[buffer(3)]],
    device float* scores [[buffer(4)]],
    device const MetalEBMBagState* bag_state [[buffer(5)]],
    device float* cur_inter_shape [[buffer(6)]],
    constant MetalEBMInterStepParams& p [[buffer(7)]],
    uint bag [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
  if (bag >= p.num_bags || bag_state[bag].active == 0u) return;

  threadgroup atomic_uint tg_ga[1024];
  threadgroup atomic_uint tg_ha[1024];
  threadgroup atomic_uint tg_ca[1024];
  threadgroup float pg[66];
  threadgroup float ph[66];
  threadgroup uint pc[66];
  threadgroup Leaf2DMetal leaves[32];
  threadgroup uint tg_did_split;

  const uint num_a = p.bins_a;
  const uint bb = p.bins_b;
  const uint cells = num_a * bb;
  const ulong nrow = ulong(p.nrow);
  device const ushort* x_p = x_pairs + ulong(p.pair_idx) * nrow;
  device const uchar* is_train = bag_is_train + ulong(bag) * nrow;
  device float* bag_scores = scores + ulong(bag) * nrow;

  for (uint i = tid; i < cells; i += tg_size) {
    atomic_store_explicit(&tg_ga[i], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_ha[i], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_ca[i], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint r = tid; r < p.nrow; r += tg_size) {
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
    tg_atomic_add_f32(&tg_ga[cell], g);
    tg_atomic_add_f32(&tg_ha[cell], h);
    atomic_fetch_add_explicit(&tg_ca[cell], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    bool did_split = false;
    const int na = int(num_a);
    const int nb = int(bb);
    const int ncells = int(cells);
    if (na >= 2 && nb >= 2 && p.max_leaves >= 2u) {
      int a_max = na - 1;
      int b_max = nb - 1;
      {
        uint ma = 0u;
        for (int b = 0; b < nb; ++b) ma += atomic_load_explicit(&tg_ca[(na - 1) * nb + b], memory_order_relaxed);
        if (ma == 0u && a_max > 0) --a_max;
        uint mb = 0u;
        for (int a = 0; a < na; ++a) mb += atomic_load_explicit(&tg_ca[a * nb + (nb - 1)], memory_order_relaxed);
        if (mb == 0u && b_max > 0) --b_max;
      }

      Leaf2DMetal root;
      root.a0 = 0; root.a1 = a_max;
      root.b0 = 0; root.b1 = b_max;
      root.g = 0.0f; root.h = 0.0f; root.cnt = 0u;
      for (int a = 0; a <= a_max; ++a) {
        for (int b = 0; b <= b_max; ++b) {
          int idx = a * nb + b;
          root.g += as_type<float>(atomic_load_explicit(&tg_ga[idx], memory_order_relaxed));
          root.h += as_type<float>(atomic_load_explicit(&tg_ha[idx], memory_order_relaxed));
          root.cnt += atomic_load_explicit(&tg_ca[idx], memory_order_relaxed);
        }
      }
      const uint min_cnt = p.min_samples_leaf;
      const uint max_lf = min(p.max_leaves, 32u);
      if (root.cnt >= 2u * min_cnt && root.h >= 2.0f * p.min_hessian_leaf && root.h + p.l2_reg > kMinDenom) {
        root.val = -root.g / (root.h + p.l2_reg);
        if (isfinite(root.val)) {
          int num_leaves = 1;
          leaves[0] = root;
          while (uint(num_leaves) < max_lf) {
            int best_leaf = -1;
            int best_axis = -1;
            int best_ca = -1, best_cb = -1;
            float best_gain = 0.0f;
            float b_gl = 0.0f, b_hl = 0.0f, b_gr = 0.0f, b_hr = 0.0f;
            uint b_cl = 0u, b_cr = 0u;
            float qg[4] = {0, 0, 0, 0};
            float qh[4] = {0, 0, 0, 0};
            uint qc[4] = {0, 0, 0, 0};

            for (int li = 0; li < num_leaves; ++li) {
              Leaf2DMetal lf = leaves[li];
              if (lf.cnt < 2u * min_cnt) continue;
              float parent_obj = (lf.g * lf.g) / (lf.h + p.l2_reg);

              if (lf.a1 > lf.a0) {
                const int ha = lf.a1 - lf.a0 + 1;
                for (int d = 0; d < ha; ++d) {
                  const int a = lf.a0 + d;
                  float sg = 0.0f, sh = 0.0f;
                  uint sc = 0u;
                  for (int b = lf.b0; b <= lf.b1; ++b) {
                    int idx = a * nb + b;
                    sg += as_type<float>(atomic_load_explicit(&tg_ga[idx], memory_order_relaxed));
                    sh += as_type<float>(atomic_load_explicit(&tg_ha[idx], memory_order_relaxed));
                    sc += atomic_load_explicit(&tg_ca[idx], memory_order_relaxed);
                  }
                  pg[d] = sg; ph[d] = sh; pc[d] = sc;
                }
                const int suf_off = ha;
                pg[suf_off + ha] = 0.0f; ph[suf_off + ha] = 0.0f; pc[suf_off + ha] = 0u;
                for (int d = ha - 1; d >= 0; --d) {
                  pg[suf_off + d] = pg[suf_off + d + 1] + pg[d];
                  ph[suf_off + d] = ph[suf_off + d + 1] + ph[d];
                  pc[suf_off + d] = pc[suf_off + d + 1] + pc[d];
                }
                float gl = 0.0f, hl = 0.0f;
                uint cl = 0u;
                for (int d = 0; d < ha - 1; ++d) {
                  gl += pg[d]; hl += ph[d]; cl += pc[d];
                  const float gr = pg[suf_off + d + 1];
                  const float hr = ph[suf_off + d + 1];
                  const uint cr = pc[suf_off + d + 1];
                  if (cl < min_cnt || cr < min_cnt) continue;
                  if (hl < p.min_hessian_leaf || hr < p.min_hessian_leaf) continue;
                  if (hl + p.l2_reg <= kMinDenom || hr + p.l2_reg <= kMinDenom) continue;
                  float child_obj = (gl * gl) / (hl + p.l2_reg) + (gr * gr) / (hr + p.l2_reg);
                  float gain = child_obj - parent_obj;
                  if (is_significant_gain(gain, parent_obj, child_obj) && gain > best_gain) {
                    best_gain = gain; best_leaf = li; best_axis = 0; best_ca = lf.a0 + d;
                    b_gl = gl; b_hl = hl; b_cl = cl; b_gr = gr; b_hr = hr; b_cr = cr;
                  }
                }
              }
              if (lf.b1 > lf.b0) {
                const int hb = lf.b1 - lf.b0 + 1;
                for (int d = 0; d < hb; ++d) {
                  const int b = lf.b0 + d;
                  float sg = 0.0f, sh = 0.0f;
                  uint sc = 0u;
                  for (int a = lf.a0; a <= lf.a1; ++a) {
                    int idx = a * nb + b;
                    sg += as_type<float>(atomic_load_explicit(&tg_ga[idx], memory_order_relaxed));
                    sh += as_type<float>(atomic_load_explicit(&tg_ha[idx], memory_order_relaxed));
                    sc += atomic_load_explicit(&tg_ca[idx], memory_order_relaxed);
                  }
                  pg[d] = sg; ph[d] = sh; pc[d] = sc;
                }
                const int suf_off = hb;
                pg[suf_off + hb] = 0.0f; ph[suf_off + hb] = 0.0f; pc[suf_off + hb] = 0u;
                for (int d = hb - 1; d >= 0; --d) {
                  pg[suf_off + d] = pg[suf_off + d + 1] + pg[d];
                  ph[suf_off + d] = ph[suf_off + d + 1] + ph[d];
                  pc[suf_off + d] = pc[suf_off + d + 1] + pc[d];
                }
                float gl = 0.0f, hl = 0.0f;
                uint cl = 0u;
                for (int d = 0; d < hb - 1; ++d) {
                  gl += pg[d]; hl += ph[d]; cl += pc[d];
                  const float gr = pg[suf_off + d + 1];
                  const float hr = ph[suf_off + d + 1];
                  const uint cr = pc[suf_off + d + 1];
                  if (cl < min_cnt || cr < min_cnt) continue;
                  if (hl < p.min_hessian_leaf || hr < p.min_hessian_leaf) continue;
                  if (hl + p.l2_reg <= kMinDenom || hr + p.l2_reg <= kMinDenom) continue;
                  float child_obj = (gl * gl) / (hl + p.l2_reg) + (gr * gr) / (hr + p.l2_reg);
                  float gain = child_obj - parent_obj;
                  if (is_significant_gain(gain, parent_obj, child_obj) && gain > best_gain) {
                    best_gain = gain; best_leaf = li; best_axis = 1; best_cb = lf.b0 + d;
                    b_gl = gl; b_hl = hl; b_cl = cl; b_gr = gr; b_hr = hr; b_cr = cr;
                  }
                }
              }
            }
            // Joint 4-quadrant split fallback when greedy binary splitting stalls (matches CPU).
            // Uses streaming column totals in pg/ph/pc[0..63] (O(ha*hb) time, 768 B TG memory).
            if (best_leaf < 0 && uint(num_leaves) + 3u <= max_lf) {
              for (int li = 0; li < num_leaves; ++li) {
                Leaf2DMetal lf = leaves[li];
                if (lf.a1 <= lf.a0 || lf.b1 <= lf.b0 || lf.cnt < 4u * min_cnt) continue;
                float parent_obj = (lf.g * lf.g) / (lf.h + p.l2_reg);
                int ha = lf.a1 - lf.a0 + 1;
                int hb = lf.b1 - lf.b0 + 1;
                float tot_g = 0.0f, tot_h = 0.0f;
                uint tot_c = 0u;
                for (int db = 0; db < hb; ++db) {
                  float cg = 0.0f, ch = 0.0f;
                  uint cc = 0u;
                  for (int da = 0; da < ha; ++da) {
                    int src = (lf.a0 + da) * nb + (lf.b0 + db);
                    cg += as_type<float>(atomic_load_explicit(&tg_ga[src], memory_order_relaxed));
                    ch += as_type<float>(atomic_load_explicit(&tg_ha[src], memory_order_relaxed));
                    cc += atomic_load_explicit(&tg_ca[src], memory_order_relaxed);
                  }
                  pg[db] = cg; ph[db] = ch; pc[db] = cc;
                  pg[32 + db] = 0.0f; ph[32 + db] = 0.0f; pc[32 + db] = 0u;
                  tot_g += cg; tot_h += ch; tot_c += cc;
                }
                for (int da = 0; da < ha - 1; ++da) {
                  float g_top = 0.0f, h_top = 0.0f;
                  uint c_top = 0u;
                  for (int db = 0; db < hb; ++db) {
                    int src = (lf.a0 + da) * nb + (lf.b0 + db);
                    pg[32 + db] += as_type<float>(atomic_load_explicit(&tg_ga[src], memory_order_relaxed));
                    ph[32 + db] += as_type<float>(atomic_load_explicit(&tg_ha[src], memory_order_relaxed));
                    pc[32 + db] += atomic_load_explicit(&tg_ca[src], memory_order_relaxed);
                    g_top += pg[32 + db];
                    h_top += ph[32 + db];
                    c_top += pc[32 + db];
                  }
                  float g_tl = 0.0f, h_tl = 0.0f;
                  uint c_tl = 0u;
                  float g_left = 0.0f, h_left = 0.0f;
                  uint c_left = 0u;
                  for (int db = 0; db < hb - 1; ++db) {
                    g_tl += pg[32 + db]; h_tl += ph[32 + db]; c_tl += pc[32 + db];
                    g_left += pg[db]; h_left += ph[db]; c_left += pc[db];
                    float g_tr = g_top - g_tl, h_tr = h_top - h_tl; uint c_tr = c_top - c_tl;
                    float g_bl = g_left - g_tl, h_bl = h_left - h_tl; uint c_bl = c_left - c_tl;
                    float g_br = tot_g - g_top - g_bl, h_br = tot_h - h_top - h_bl; uint c_br = tot_c - c_top - c_bl;
                    if (c_tl < min_cnt || c_tr < min_cnt || c_bl < min_cnt || c_br < min_cnt) continue;
                    // Recover ill-conditioned subtracted quadrants directly from cells (e.g. extreme weight ratios).
                    if (h_tr <= 1e-4f * h_top || fabs(g_tr) <= 1e-4f * (fabs(g_top) + fabs(g_tl))) {
                      g_tr = 0.0f; h_tr = 0.0f;
                      for (int ra = lf.a0; ra <= lf.a0 + da; ++ra) {
                        for (int rb = lf.b0 + db + 1; rb <= lf.b1; ++rb) {
                          int idx = ra * nb + rb;
                          g_tr += as_type<float>(atomic_load_explicit(&tg_ga[idx], memory_order_relaxed));
                          h_tr += as_type<float>(atomic_load_explicit(&tg_ha[idx], memory_order_relaxed));
                        }
                      }
                    }
                    if (h_bl <= 1e-4f * h_left || fabs(g_bl) <= 1e-4f * (fabs(g_left) + fabs(g_tl))) {
                      g_bl = 0.0f; h_bl = 0.0f;
                      for (int ra = lf.a0 + da + 1; ra <= lf.a1; ++ra) {
                        for (int rb = lf.b0; rb <= lf.b0 + db; ++rb) {
                          int idx = ra * nb + rb;
                          g_bl += as_type<float>(atomic_load_explicit(&tg_ga[idx], memory_order_relaxed));
                          h_bl += as_type<float>(atomic_load_explicit(&tg_ha[idx], memory_order_relaxed));
                        }
                      }
                    }
                    if (h_br <= 1e-4f * tot_h || fabs(g_br) <= 1e-4f * (fabs(tot_g) + fabs(g_top) + fabs(g_bl))) {
                      g_br = 0.0f; h_br = 0.0f;
                      for (int ra = lf.a0 + da + 1; ra <= lf.a1; ++ra) {
                        for (int rb = lf.b0 + db + 1; rb <= lf.b1; ++rb) {
                          int idx = ra * nb + rb;
                          g_br += as_type<float>(atomic_load_explicit(&tg_ga[idx], memory_order_relaxed));
                          h_br += as_type<float>(atomic_load_explicit(&tg_ha[idx], memory_order_relaxed));
                        }
                      }
                    }
                    if (h_tl < p.min_hessian_leaf || h_tr < p.min_hessian_leaf ||
                        h_bl < p.min_hessian_leaf || h_br < p.min_hessian_leaf) continue;
                    if (h_tl + p.l2_reg <= kMinDenom || h_tr + p.l2_reg <= kMinDenom ||
                        h_bl + p.l2_reg <= kMinDenom || h_br + p.l2_reg <= kMinDenom) continue;
                    float child_obj = (g_tl * g_tl) / (h_tl + p.l2_reg) +
                                      (g_tr * g_tr) / (h_tr + p.l2_reg) +
                                      (g_bl * g_bl) / (h_bl + p.l2_reg) +
                                      (g_br * g_br) / (h_br + p.l2_reg);
                    float gain = child_obj - parent_obj;
                    if (is_significant_gain(gain, parent_obj, child_obj) && gain > best_gain) {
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
          if (did_split) {
            for (int i = 0; i < ncells; ++i) atomic_store_explicit(&tg_ga[i], 0u, memory_order_relaxed);
            device float* sh = cur_inter_shape + ulong(bag) * ulong(p.total_inter_cells) + ulong(p.cell_offset);
            for (int li = 0; li < num_leaves; ++li) {
              Leaf2DMetal lf = leaves[li];
              float step = p.learning_rate * lf.val;
              if (!isfinite(step)) continue;
              for (int a = lf.a0; a <= lf.a1; ++a) {
                for (int b = lf.b0; b <= lf.b1; ++b) {
                  int idx = a * nb + b;
                  atomic_store_explicit(&tg_ga[idx], as_type<uint>(step), memory_order_relaxed);
                  sh[idx] += step;
                }
              }
            }
          }
        }
      }
    }
    tg_did_split = did_split ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tg_did_split != 0u) {
    for (uint r = tid; r < p.nrow; r += tg_size) {
      float d = as_type<float>(atomic_load_explicit(&tg_ga[uint(x_p[r])], memory_order_relaxed));
      if (d != 0.0f) {
        bag_scores[r] += d;
      }
    }
  }
}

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
    // Multiclass (arbitrary C, including C > 16).
    for (uint i = tid; i < cells; i += tg_size) {
      atomic_store_explicit(&tg_c[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = r_start + tid; r < r_end; r += tg_size) {
      if (is_train[r] == 0u) continue;
      float w = weights[r];
      if (!(w > 0.0f)) continue;
      uint cell = uint(x_p[r]);
      atomic_fetch_add_explicit(&tg_c[cell], 1u, memory_order_relaxed);
      float max_s = -INFINITY;
      for (uint c = 0u; c < C; ++c) {
        float sc = bag_scores[ulong(c) * nrow + r];
        if (sc > max_s) max_s = sc;
      }
      int yc = int(rint(labels[r]));
      if (C <= 16u) {
        float exps[16];
        float sum_e = 0.0f;
        for (uint c = 0u; c < C; ++c) {
          float e = exp(bag_scores[ulong(c) * nrow + r] - max_s);
          exps[c] = e;
          sum_e += e;
        }
        float inv_s = 1.0f / sum_e;
        for (uint c = 0u; c < C; ++c) {
          float pr = exps[c] * inv_s;
          float g = w * (pr - (int(c) == yc ? 1.0f : 0.0f));
          float h = w * max(2.0f * pr * (1.0f - pr), kHessFloor);
          ulong idx = (ulong(bag) * ulong(C) + ulong(c)) * 1024ul + ulong(cell);
          dev_atomic_add_f32(&hist_g[idx], g);
          dev_atomic_add_f32(&hist_h[idx], h);
        }
      } else {
        float sum_e = 0.0f;
        for (uint c = 0u; c < C; ++c) {
          sum_e += exp(bag_scores[ulong(c) * nrow + r] - max_s);
        }
        float inv_s = 1.0f / sum_e;
        for (uint c = 0u; c < C; ++c) {
          float pr = exp(bag_scores[ulong(c) * nrow + r] - max_s) * inv_s;
          float g = w * (pr - (int(c) == yc ? 1.0f : 0.0f));
          float h = w * max(2.0f * pr * (1.0f - pr), kHessFloor);
          ulong idx = (ulong(bag) * ulong(C) + ulong(c)) * 1024ul + ulong(cell);
          dev_atomic_add_f32(&hist_g[idx], g);
          dev_atomic_add_f32(&hist_h[idx], h);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < cells; i += tg_size) {
      uint cv = atomic_load_explicit(&tg_c[i], memory_order_relaxed);
      if (cv > 0u) {
        atomic_fetch_add_explicit(&hist_c[ulong(bag) * 1024ul + i], cv, memory_order_relaxed);
      }
    }
  }
}

// Supports arbitrary max_interaction_leaves (up to 1024) via device scratch buffer.
kernel void ebm_fit_2d_tree(
    device float* hist_g_all [[buffer(0)]],
    device float* hist_h_all [[buffer(1)]],
    device uint* hist_c_all [[buffer(2)]],
    device const MetalEBMBagState* bag_state [[buffer(3)]],
    device float* cur_inter_shape [[buffer(4)]],
    device float* delta_out [[buffer(5)]],
    device Leaf2DMetal* leaves_scratch [[buffer(6)]],
    constant MetalEBMInterStepParams& p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]) {
  const uint tid = tid2.x;
  const uint tg_size = tg_size2.x;
  const uint c = tg_id.x;
  const uint bag = tg_id.y;
  if (c >= p.num_classes || bag >= p.num_bags || bag_state[bag].active == 0u) return;

  threadgroup float pg[1024];
  threadgroup float ph[1024];
  threadgroup uint pc[1024];

  const int num_a = int(p.bins_a);
  const int bb = int(p.bins_b);
  const int cells = num_a * bb;
  const ulong bc = ulong(bag) * ulong(p.num_classes) + ulong(c);
  const ulong gh_base = bc * 1024ul;
  const ulong c_base = ulong(bag) * 1024ul;
  device float* hg = hist_g_all + gh_base;
  device float* hh = hist_h_all + gh_base;
  device uint* hc = hist_c_all + c_base;
  device float* out_delta = delta_out + gh_base;
  device Leaf2DMetal* leaves = leaves_scratch + bc * ulong(p.leaf_cap);

  for (int i = int(tid); i < cells; i += int(tg_size)) out_delta[i] = 0.0f;
  threadgroup_barrier(mem_flags::mem_device);

  if (tid == 0u && num_a >= 2 && bb >= 2 && p.max_leaves >= 2u) {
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
    const uint max_lf = min(p.max_leaves, p.leaf_cap);
    if (root.cnt >= 2u * min_cnt && root.h >= 2.0f * p.min_hessian_leaf && root.h + p.l2_reg > kMinDenom) {
      root.val = -root.g / (root.h + p.l2_reg);
      if (isfinite(root.val)) {
        int num_leaves = 1;
        leaves[0] = root;
        bool did_split = false;

        while (uint(num_leaves) < max_lf) {
          int best_leaf = -1;
          int best_axis = -1;
          int best_ca = -1, best_cb = -1;
          float best_gain = 0.0f;
          float b_gl = 0.0f, b_hl = 0.0f, b_gr = 0.0f, b_hr = 0.0f;
          uint b_cl = 0u, b_cr = 0u;
          float qg[4] = {0, 0, 0, 0};
          float qh[4] = {0, 0, 0, 0};
          uint qc[4] = {0, 0, 0, 0};

          for (int li = 0; li < num_leaves; ++li) {
            Leaf2DMetal lf = leaves[li];
            if (lf.cnt < 2u * min_cnt) continue;
            float parent_obj = (lf.g * lf.g) / (lf.h + p.l2_reg);

            if (lf.a1 > lf.a0) {
              const int ha = lf.a1 - lf.a0 + 1;
              for (int d = 0; d < ha; ++d) {
                const int a = lf.a0 + d;
                float sg = 0.0f, sh = 0.0f;
                uint sc = 0u;
                for (int b = lf.b0; b <= lf.b1; ++b) {
                  int idx = a * bb + b;
                  sg += hg[idx]; sh += hh[idx]; sc += hc[idx];
                }
                pg[d] = sg; ph[d] = sh; pc[d] = sc;
              }
              const int suf_off = ha;
              pg[suf_off + ha] = 0.0f; ph[suf_off + ha] = 0.0f; pc[suf_off + ha] = 0u;
              for (int d = ha - 1; d >= 0; --d) {
                pg[suf_off + d] = pg[suf_off + d + 1] + pg[d];
                ph[suf_off + d] = ph[suf_off + d + 1] + ph[d];
                pc[suf_off + d] = pc[suf_off + d + 1] + pc[d];
              }
              float gl = 0.0f, hl = 0.0f;
              uint cl = 0u;
              for (int d = 0; d < ha - 1; ++d) {
                gl += pg[d]; hl += ph[d]; cl += pc[d];
                const float gr = pg[suf_off + d + 1];
                const float hr = ph[suf_off + d + 1];
                const uint cr = pc[suf_off + d + 1];
                if (cl < min_cnt || cr < min_cnt) continue;
                if (hl < p.min_hessian_leaf || hr < p.min_hessian_leaf) continue;
                if (hl + p.l2_reg <= kMinDenom || hr + p.l2_reg <= kMinDenom) continue;
                float child_obj = (gl * gl) / (hl + p.l2_reg) + (gr * gr) / (hr + p.l2_reg);
                float gain = child_obj - parent_obj;
                if (is_significant_gain(gain, parent_obj, child_obj) && gain > best_gain) {
                  best_gain = gain; best_leaf = li; best_axis = 0; best_ca = lf.a0 + d;
                  b_gl = gl; b_hl = hl; b_cl = cl; b_gr = gr; b_hr = hr; b_cr = cr;
                }
              }
            }
            if (lf.b1 > lf.b0) {
              const int hb = lf.b1 - lf.b0 + 1;
              for (int d = 0; d < hb; ++d) {
                const int b = lf.b0 + d;
                float sg = 0.0f, sh = 0.0f;
                uint sc = 0u;
                for (int a = lf.a0; a <= lf.a1; ++a) {
                  int idx = a * bb + b;
                  sg += hg[idx]; sh += hh[idx]; sc += hc[idx];
                }
                pg[d] = sg; ph[d] = sh; pc[d] = sc;
              }
              const int suf_off = hb;
              pg[suf_off + hb] = 0.0f; ph[suf_off + hb] = 0.0f; pc[suf_off + hb] = 0u;
              for (int d = hb - 1; d >= 0; --d) {
                pg[suf_off + d] = pg[suf_off + d + 1] + pg[d];
                ph[suf_off + d] = ph[suf_off + d + 1] + ph[d];
                pc[suf_off + d] = pc[suf_off + d + 1] + pc[d];
              }
              float gl = 0.0f, hl = 0.0f;
              uint cl = 0u;
              for (int d = 0; d < hb - 1; ++d) {
                gl += pg[d]; hl += ph[d]; cl += pc[d];
                const float gr = pg[suf_off + d + 1];
                const float hr = ph[suf_off + d + 1];
                const uint cr = pc[suf_off + d + 1];
                if (cl < min_cnt || cr < min_cnt) continue;
                if (hl < p.min_hessian_leaf || hr < p.min_hessian_leaf) continue;
                if (hl + p.l2_reg <= kMinDenom || hr + p.l2_reg <= kMinDenom) continue;
                float child_obj = (gl * gl) / (hl + p.l2_reg) + (gr * gr) / (hr + p.l2_reg);
                float gain = child_obj - parent_obj;
                if (is_significant_gain(gain, parent_obj, child_obj) && gain > best_gain) {
                  best_gain = gain; best_leaf = li; best_axis = 1; best_cb = lf.b0 + d;
                  b_gl = gl; b_hl = hl; b_cl = cl; b_gr = gr; b_hr = hr; b_cr = cr;
                }
              }
            }
          }
          // Joint 4-quadrant split fallback when greedy binary splitting stalls (matches CPU).
          if (best_leaf < 0 && uint(num_leaves) + 3u <= max_lf) {
            for (int li = 0; li < num_leaves; ++li) {
              Leaf2DMetal lf = leaves[li];
              if (lf.a1 <= lf.a0 || lf.b1 <= lf.b0 || lf.cnt < 4u * min_cnt) continue;
              float parent_obj = (lf.g * lf.g) / (lf.h + p.l2_reg);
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
                  // Recover ill-conditioned subtracted quadrants directly from cells (e.g. extreme weight ratios).
                  if (h_tr <= 1e-4f * h_top || fabs(g_tr) <= 1e-4f * (fabs(g_top) + fabs(g_tl))) {
                    g_tr = 0.0f; h_tr = 0.0f;
                    for (int ra = lf.a0; ra <= lf.a0 + da; ++ra) {
                      for (int rb = lf.b0 + db + 1; rb <= lf.b1; ++rb) {
                        int idx = ra * bb + rb;
                        g_tr += hg[idx]; h_tr += hh[idx];
                      }
                    }
                  }
                  if (h_bl <= 1e-4f * h_left || fabs(g_bl) <= 1e-4f * (fabs(g_left) + fabs(g_tl))) {
                    g_bl = 0.0f; h_bl = 0.0f;
                    for (int ra = lf.a0 + da + 1; ra <= lf.a1; ++ra) {
                      for (int rb = lf.b0; rb <= lf.b0 + db; ++rb) {
                        int idx = ra * bb + rb;
                        g_bl += hg[idx]; h_bl += hh[idx];
                      }
                    }
                  }
                  if (h_br <= 1e-4f * tot_h || fabs(g_br) <= 1e-4f * (fabs(tot_g) + fabs(g_top) + fabs(g_bl))) {
                    g_br = 0.0f; h_br = 0.0f;
                    for (int ra = lf.a0 + da + 1; ra <= lf.a1; ++ra) {
                      for (int rb = lf.b0 + db + 1; rb <= lf.b1; ++rb) {
                        int idx = ra * bb + rb;
                        g_br += hg[idx]; h_br += hh[idx];
                      }
                    }
                  }
                  if (h_tl < p.min_hessian_leaf || h_tr < p.min_hessian_leaf ||
                      h_bl < p.min_hessian_leaf || h_br < p.min_hessian_leaf) continue;
                  if (h_tl + p.l2_reg <= kMinDenom || h_tr + p.l2_reg <= kMinDenom ||
                      h_bl + p.l2_reg <= kMinDenom || h_br + p.l2_reg <= kMinDenom) continue;
                  float child_obj = (g_tl * g_tl) / (h_tl + p.l2_reg) +
                                    (g_tr * g_tr) / (h_tr + p.l2_reg) +
                                    (g_bl * g_bl) / (h_bl + p.l2_reg) +
                                    (g_br * g_br) / (h_br + p.l2_reg);
                  float gain = child_obj - parent_obj;
                  if (is_significant_gain(gain, parent_obj, child_obj) && gain > best_gain) {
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

        if (did_split) {
          device float* sh = cur_inter_shape +
                             bc * ulong(p.total_inter_cells) + ulong(p.cell_offset);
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
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_device);
  // For C == 1, reset histograms in-place to skip ebm_zero_hist_2d launch.
  if (p.num_classes == 1u) {
    for (int i = int(tid); i < cells; i += int(tg_size)) {
      hg[i] = 0.0f;
      hh[i] = 0.0f;
      hc[i] = 0u;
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
// Stage 4: Predict & Local Explanation (supports arbitrary C, including C > 16)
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

inline float2 ebm_two_sum(float a, float b) {
  float s = a + b;
  float bb = s - a;
  return float2(s, (a - (s - bb)) + (b - bb));
}

inline float2 ebm_df_add(float2 a, float2 b) {
  float2 s = ebm_two_sum(a.x, b.x);
  s.y += a.y + b.y;
  float hi = s.x + s.y;
  return float2(hi, s.y - (hi - s.x));
}

kernel void ebm_predict_or_explain(
    device const float* data [[buffer(0)]],
    device const MetalEBMFeatMeta* feat_meta [[buffer(1)]],
    device const float* all_edges [[buffer(2)]],
    device const uchar* all_m2i [[buffer(3)]],
    device const MetalEBMTermMeta* term_meta [[buffer(4)]],
    device const float2* all_scores [[buffer(5)]],
    device const float2* intercept [[buffer(6)]],
    device float2* out_buf [[buffer(7)]],
    constant MetalEBMPredictParams& p [[buffer(8)]],
    uint r [[thread_position_in_grid]]) {
  if (r >= p.nrow) return;
  device const float* row = data + ulong(r) * ulong(p.ncol);
  const uint C = p.num_classes;

  if (p.explain_local != 0u) {
    device float2* out_r = out_buf + ulong(r) * ulong(p.num_terms) * ulong(C);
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
      device const float2* sc = all_scores + ulong(tm.score_offset) + ulong(cell) * ulong(C);
      device float2* dst = out_r + ulong(t) * ulong(C);
      for (uint c = 0u; c < C; ++c) dst[c] = sc[c];
    }
    return;
  }

  device float2* out_r = out_buf + ulong(r) * ulong(C);
  if (C <= 16u) {
    float2 acc[16];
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
      device const float2* sc = all_scores + ulong(tm.score_offset) + ulong(cell) * ulong(C);
      for (uint c = 0u; c < C; ++c) acc[c] = ebm_df_add(acc[c], sc[c]);
    }
    for (uint c = 0u; c < C; ++c) out_r[c] = acc[c];
  } else {
    // Wide multiclass (C > 16, #1239): accumulate double-float directly into out_r.
    for (uint c = 0u; c < C; ++c) out_r[c] = intercept[c];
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
      device const float2* sc = all_scores + ulong(tm.score_offset) + ulong(cell) * ulong(C);
      for (uint c = 0u; c < C; ++c) out_r[c] = ebm_df_add(out_r[c], sc[c]);
    }
  }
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

id<MTLBuffer> TryWrapReadOnlyNoCopyEBM(id<MTLDevice> dev,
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

id<MTLBuffer> NewSharedBufferCopyEBM(id<MTLDevice> dev,
                                     const void* src,
                                     size_t real_bytes) {
  const size_t alloc_len = std::max<size_t>(real_bytes, 16);
  id<MTLBuffer> buf = [dev newBufferWithLength:alloc_len options:MTLResourceStorageModeShared];
  if (buf == nil) return nil;
  if (real_bytes < alloc_len) {
    std::memset([buf contents], 0, alloc_len);
  }
  if (real_bytes > 0 && src != nullptr) {
    std::memcpy([buf contents], src, real_bytes);
  }
  return buf;
}

id<MTLBuffer> MakePrivateFromSharedEBM(id<MTLDevice> dev,
                                       id<MTLBlitCommandEncoder> blit,
                                       id<MTLBuffer> stage,
                                       size_t len,
                                       std::vector<id<MTLBuffer>>* keepalive) {
  if (stage == nil) return nil;
  id<MTLBuffer> priv = [dev newBufferWithLength:len options:MTLResourceStorageModePrivate];
  if (priv == nil) return stage;
  [blit copyFromBuffer:stage sourceOffset:0 toBuffer:priv destinationOffset:0 size:len];
  keepalive->push_back(stage);
  return priv;
}

id<MTLBuffer> MakePrivateZeroedEBM(id<MTLDevice> dev,
                                   id<MTLBlitCommandEncoder> blit,
                                   size_t bytes) {
  const size_t len = std::max<size_t>(bytes, 16);
  id<MTLBuffer> buf = [dev newBufferWithLength:len options:MTLResourceStorageModePrivate];
  if (buf == nil) {
    buf = [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
    if (buf == nil) return nil;
    std::memset([buf contents], 0, len);
    return buf;
  }
  [blit fillBuffer:buf range:NSMakeRange(0, len) value:0];
  return buf;
}

inline int32_t ComputeEBMRoundBatchSize(int64_t nrow,
                                        int32_t n_terms,
                                        int32_t num_bags,
                                        int32_t num_classes,
                                        bool use_es) {
  // Keep per-command-buffer GPU work bounded to avoid macOS GPU watchdog timeouts.
  constexpr uint64_t kMaxWorkPerCmd = 256000000ULL;
  const uint64_t work_per_round =
      static_cast<uint64_t>(std::max<int64_t>(1, nrow)) *
      static_cast<uint64_t>(std::max<int32_t>(1, n_terms)) *
      static_cast<uint64_t>(std::max<int32_t>(1, num_bags)) *
      static_cast<uint64_t>(std::max<int32_t>(1, num_classes));
  const int32_t cap = use_es ? kRoundBatchSize : 32;
  const int32_t by_work = static_cast<int32_t>(
      std::max<uint64_t>(1ULL, std::min<uint64_t>(static_cast<uint64_t>(cap), kMaxWorkPerCmd / std::max<uint64_t>(1ULL, work_per_round))));
  return std::max<int32_t>(1, std::min<int32_t>(cap, by_work));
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

// Pick an exact power-of-two scale factor (zero mantissa rounding) so float32 GPU math
// never underflows (e.g. y * 1e-24 -> squared residual 1e-48) or overflows on extreme scales.
inline double ComputePowerOfTwoScale(double max_abs) {
  if (!std::isfinite(max_abs) || max_abs <= 0.0) return 1.0;
  if (max_abs >= 1e-6 && max_abs <= 1e6) return 1.0;
  int exp = 0;
  (void)std::frexp(max_abs, &exp);
  return std::ldexp(1.0, exp);
}

inline double ComputeRegressionLabelScale(const double* labels,
                                          const double* weights,
                                          int64_t nrow,
                                          double shift) {
  double max_abs = 0.0;
  for (int64_t r = 0; r < nrow; ++r) {
    if (weights != nullptr && weights[r] <= 0.0) continue;
    const double a = std::fabs(labels[r] - shift);
    if (std::isfinite(a) && a > max_abs) max_abs = a;
  }
  return ComputePowerOfTwoScale(max_abs);
}

inline double ComputeGradScale(const double* residual_grad, size_t count) {
  double max_abs = 0.0;
  for (size_t i = 0; i < count; ++i) {
    const double a = std::fabs(residual_grad[i]);
    if (std::isfinite(a) && a > max_abs) max_abs = a;
  }
  return ComputePowerOfTwoScale(max_abs);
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
  if (nrow <= 0 || nrow > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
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
  const size_t shape_bytes = static_cast<size_t>(M) * bag_shape_size * sizeof(float);
  const size_t hist_gh_bytes = static_cast<size_t>(M) * static_cast<size_t>(C) * 256 * sizeof(float);
  const size_t hist_c_bytes = static_cast<size_t>(M) * 256 * sizeof(uint32_t);
  const size_t max_buf = ctx.MaxBufferLength();
  if (scores_bytes > max_buf || x_bytes > max_buf || shape_bytes > max_buf ||
      hist_gh_bytes > max_buf || hist_c_bytes > max_buf) {
    Log::Warning("FitEBMMainEffectsMetal: required buffer exceeds Metal MaxBufferLength (%zu); falling back to CPU.",
                 max_buf);
    return false;
  }

  const bool global_es =
      (config.validation_size > 0.0 && nrow >= 2 && config.early_stopping_rounds > 0);
  std::vector<uint8_t> bag_has_val(static_cast<size_t>(M), 0u);
  bool any_val_bag = false;
  if (global_es) {
    for (int32_t bag = 0; bag < M; ++bag) {
      const uint8_t* is_tr = bag_is_train + static_cast<size_t>(bag) * static_cast<size_t>(nrow);
      for (int64_t r = 0; r < nrow; ++r) {
        if (!is_tr[r] && (weights == nullptr || weights[r] > 0.0)) {
          bag_has_val[static_cast<size_t>(bag)] = 1u;
          any_val_bag = true;
          break;
        }
      }
    }
  }
  const bool use_es = global_es && any_val_bag;
  const bool use_fused = (C == 1) && (nrow <= kFused1DMaxRows) && (config.max_leaves <= kFused1DMaxLeaves);
  const int32_t n_threads = (config.num_threads > 0) ? config.num_threads : std::max(1, OMP_NUM_THREADS());
  (void)n_threads;

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();

    id<MTLComputePipelineState> pso_fused = nil;
    id<MTLComputePipelineState> pso_zero = nil;
    id<MTLComputePipelineState> pso_hist = nil;
    id<MTLComputePipelineState> pso_fit = nil;
    id<MTLComputePipelineState> pso_upd = nil;
    if (use_fused) {
      pso_fused = (__bridge id<MTLComputePipelineState>)
          ctx.GetOrCreatePipeline("ebm_metal_v2", kEBMMetalShaderSource, "ebm_fused_1d_step");
    } else {
      if (C > 1) {
        pso_zero = (__bridge id<MTLComputePipelineState>)
            ctx.GetOrCreatePipeline("ebm_metal_v2", kEBMMetalShaderSource, "ebm_zero_hist_1d");
      }
      pso_hist = (__bridge id<MTLComputePipelineState>)
          ctx.GetOrCreatePipeline("ebm_metal_v2", kEBMMetalShaderSource, "ebm_hist_1d_accum");
      pso_fit = (__bridge id<MTLComputePipelineState>)
          ctx.GetOrCreatePipeline("ebm_metal_v2", kEBMMetalShaderSource, "ebm_fit_1d_tree");
      pso_upd = (__bridge id<MTLComputePipelineState>)
          ctx.GetOrCreatePipeline("ebm_metal_v2", kEBMMetalShaderSource, "ebm_apply_delta_1d");
    }
    id<MTLComputePipelineState> pso_val = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("ebm_metal_v2", kEBMMetalShaderSource, "ebm_val_loss_step");

    const size_t x_len = std::max<size_t>(16, x_bytes);
    const size_t yw_len = std::max<size_t>(16, static_cast<size_t>(nrow) * sizeof(float));
    const size_t mask_bytes = static_cast<size_t>(M) * static_cast<size_t>(nrow);
    const size_t mask_len = std::max<size_t>(16, mask_bytes);

    id<MTLBuffer> x_stage = NewSharedBufferCopyEBM(dev, x_main_col_major, x_bytes);
    id<MTLBuffer> y_stage = [dev newBufferWithLength:yw_len options:MTLResourceStorageModeShared];
    id<MTLBuffer> w_stage = [dev newBufferWithLength:yw_len options:MTLResourceStorageModeShared];
    id<MTLBuffer> mask_stage = NewSharedBufferCopyEBM(dev, bag_is_train, mask_bytes);
    id<MTLBuffer> scores_stage = [dev newBufferWithLength:std::max<size_t>(16, scores_bytes) options:MTLResourceStorageModeShared];
    if (x_stage == nil || y_stage == nil || w_stage == nil || mask_stage == nil || scores_stage == nil) {
      Log::Warning("FitEBMMainEffectsMetal: failed to allocate Metal staging buffers; falling back to CPU.");
      return false;
    }

    const double label_shift = (config.objective == EBMObjective::kRegression)
                                   ? ComputeRegressionLabelShift(labels, weights, nrow)
                                   : 0.0;
    const double label_scale = (config.objective == EBMObjective::kRegression)
                                   ? ComputeRegressionLabelScale(labels, weights, nrow, label_shift)
                                   : 1.0;
    const double inv_label_scale = 1.0 / label_scale;
    auto* y_f = reinterpret_cast<float*>([y_stage contents]);
    auto* w_f = reinterpret_cast<float*>([w_stage contents]);
    if (nrow >= 16384 && n_threads > 1) {
      OMP_INIT_EX();
      #pragma omp parallel for schedule(static) num_threads(n_threads)
      for (int64_t r = 0; r < nrow; ++r) {
        OMP_LOOP_EX_BEGIN();
        y_f[r] = static_cast<float>((labels[r] - label_shift) * inv_label_scale);
        w_f[r] = (weights != nullptr) ? static_cast<float>(weights[r]) : 1.0f;
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    } else {
      for (int64_t r = 0; r < nrow; ++r) {
        y_f[r] = static_cast<float>((labels[r] - label_shift) * inv_label_scale);
        w_f[r] = (weights != nullptr) ? static_cast<float>(weights[r]) : 1.0f;
      }
    }

    auto* sc_f = reinterpret_cast<float*>([scores_stage contents]);
    if (M * C > 1 && n_threads > 1) {
      OMP_INIT_EX();
      #pragma omp parallel for schedule(static) num_threads(n_threads)
      for (int32_t bc = 0; bc < M * C; ++bc) {
        OMP_LOOP_EX_BEGIN();
        const float init_v = static_cast<float>((bag_init_scores[static_cast<size_t>(bc)] - label_shift) * inv_label_scale);
        float* dst = sc_f + static_cast<size_t>(bc) * static_cast<size_t>(nrow);
        std::fill(dst, dst + nrow, init_v);
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    } else {
      for (int32_t bc = 0; bc < M * C; ++bc) {
        const float init_v = static_cast<float>((bag_init_scores[static_cast<size_t>(bc)] - label_shift) * inv_label_scale);
        float* dst = sc_f + static_cast<size_t>(bc) * static_cast<size_t>(nrow);
        std::fill(dst, dst + nrow, init_v);
      }
    }

    // Upload all working buffers to Private GPU memory in one blit pass.
    id<MTLBuffer> x_buf = nil;
    id<MTLBuffer> y_buf = nil;
    id<MTLBuffer> w_buf = nil;
    id<MTLBuffer> mask_buf = nil;
    id<MTLBuffer> scores_buf = nil;
    id<MTLBuffer> cur_shape_buf = nil;
    id<MTLBuffer> best_shape_buf = nil;
    id<MTLBuffer> hist_g_buf = nil;
    id<MTLBuffer> hist_h_buf = nil;
    id<MTLBuffer> hist_c_buf = nil;
    id<MTLBuffer> delta_buf = nil;
    {
      std::vector<id<MTLBuffer>> keepalive;
      id<MTLCommandBuffer> up_cmd = [queue commandBuffer];
      id<MTLBlitCommandEncoder> blit = [up_cmd blitCommandEncoder];
      x_buf = MakePrivateFromSharedEBM(dev, blit, x_stage, x_len, &keepalive);
      y_buf = MakePrivateFromSharedEBM(dev, blit, y_stage, yw_len, &keepalive);
      w_buf = MakePrivateFromSharedEBM(dev, blit, w_stage, yw_len, &keepalive);
      mask_buf = MakePrivateFromSharedEBM(dev, blit, mask_stage, mask_len, &keepalive);
      scores_buf = MakePrivateFromSharedEBM(dev, blit, scores_stage, std::max<size_t>(16, scores_bytes), &keepalive);
      cur_shape_buf = MakePrivateZeroedEBM(dev, blit, shape_bytes);
      best_shape_buf = use_es ? MakePrivateZeroedEBM(dev, blit, shape_bytes) : cur_shape_buf;
      if (!use_fused) {
        hist_g_buf = MakePrivateZeroedEBM(dev, blit, hist_gh_bytes);
        hist_h_buf = MakePrivateZeroedEBM(dev, blit, hist_gh_bytes);
        hist_c_buf = MakePrivateZeroedEBM(dev, blit, hist_c_bytes);
        delta_buf = MakePrivateZeroedEBM(dev, blit, hist_gh_bytes);
      }
      if (cur_shape_buf == nil || best_shape_buf == nil ||
          (!use_fused && (hist_g_buf == nil || hist_h_buf == nil || hist_c_buf == nil || delta_buf == nil))) {
        [blit endEncoding];
        Log::Warning("FitEBMMainEffectsMetal: failed to allocate Metal device buffers; falling back to CPU.");
        return false;
      }
      [blit endEncoding];
      [up_cmd commit];
      [up_cmd waitUntilCompleted];
      CheckCmdCompleted(up_cmd, "FitEBMMainEffectsMetal(upload)");
    }

    id<MTLBuffer> state_buf = [dev newBufferWithLength:static_cast<size_t>(M) * sizeof(MetalEBMBagState)
                                               options:MTLResourceStorageModeShared];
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
    const uint64_t zero_threads = static_cast<uint64_t>(M) * static_cast<uint64_t>(C) * 256ULL;
    const NSUInteger zero_tg = static_cast<NSUInteger>((zero_threads + 255ULL) / 256ULL);
    const NSUInteger upd_gx = (static_cast<NSUInteger>(nrow) + 255u) / 256u;
    const NSUInteger fit_gx = static_cast<NSUInteger>(C);
    const NSUInteger fit_gy = static_cast<NSUInteger>(M);
    const int32_t batch_size = ComputeEBMRoundBatchSize(nrow, ncol, M, C, use_es);

    for (int32_t r0 = 0; r0 < config.max_rounds; r0 += batch_size) {
      const int32_t r1 = std::min<int32_t>(config.max_rounds, r0 + batch_size);
      @autoreleasepool {
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        for (int32_t round = r0; round < r1; ++round) {
          BuildRoundOrderMetal(ncol, round, config.seed, config.shuffle_features, &ord);
          if (use_fused) {
            [enc setComputePipelineState:pso_fused];
            [enc setBuffer:x_buf offset:0 atIndex:0];
            [enc setBuffer:y_buf offset:0 atIndex:1];
            [enc setBuffer:w_buf offset:0 atIndex:2];
            [enc setBuffer:mask_buf offset:0 atIndex:3];
            [enc setBuffer:scores_buf offset:0 atIndex:4];
            [enc setBuffer:state_buf offset:0 atIndex:5];
            [enc setBuffer:cur_shape_buf offset:0 atIndex:6];
            for (int32_t step = 0; step < ncol; ++step) {
              const int32_t f = ord[static_cast<size_t>(step)];
              const int32_t B = num_main_bins[f];
              if (B <= 1) continue;
              MetalEBMMainStepParams sp{};
              sp.nrow = static_cast<uint32_t>(nrow);
              sp.num_bags = static_cast<uint32_t>(M);
              sp.num_classes = 1u;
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
              sp.num_tiles = 1u;
              [enc setBytes:&sp length:sizeof(sp) atIndex:7];
              [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
          } else {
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

              if (C > 1) {
                [enc setComputePipelineState:pso_zero];
                [enc setBuffer:hist_g_buf offset:0 atIndex:0];
                [enc setBuffer:hist_h_buf offset:0 atIndex:1];
                [enc setBuffer:hist_c_buf offset:0 atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(zero_tg, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
              }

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
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

              [enc setComputePipelineState:pso_upd];
              [enc setBuffer:x_buf offset:0 atIndex:0];
              [enc setBuffer:delta_buf offset:0 atIndex:1];
              [enc setBuffer:state_buf offset:0 atIndex:2];
              [enc setBuffer:scores_buf offset:0 atIndex:3];
              [enc setBytes:&sp length:sizeof(sp) atIndex:4];
              [enc dispatchThreadgroups:MTLSizeMake(upd_gx, static_cast<NSUInteger>(M), 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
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

    // Read back per-bag shapes (using best_shape for bags with validation weight, cur_shape otherwise).
    const size_t bag_shape_bytes = bag_shape_size * sizeof(float);
    id<MTLBuffer> readback_buf = [dev newBufferWithLength:std::max<size_t>(16, shape_bytes)
                                                  options:MTLResourceStorageModeShared];
    if (readback_buf == nil) {
      Log::Warning("FitEBMMainEffectsMetal: failed to allocate readback buffer; falling back to CPU.");
      return false;
    }
    {
      id<MTLCommandBuffer> rb_cmd = [queue commandBuffer];
      id<MTLBlitCommandEncoder> blit = [rb_cmd blitCommandEncoder];
      for (int32_t bag = 0; bag < M; ++bag) {
        id<MTLBuffer> src = (use_es && bag_has_val[static_cast<size_t>(bag)] != 0u) ? best_shape_buf : cur_shape_buf;
        const size_t off = static_cast<size_t>(bag) * bag_shape_bytes;
        [blit copyFromBuffer:src sourceOffset:off toBuffer:readback_buf destinationOffset:off size:bag_shape_bytes];
      }
      [blit endEncoding];
      [rb_cmd commit];
      [rb_cmd waitUntilCompleted];
      CheckCmdCompleted(rb_cmd, "FitEBMMainEffectsMetal(readback)");
    }

    const auto* chosen = reinterpret_cast<const float*>([readback_buf contents]);
    const size_t total_els = static_cast<size_t>(M) * bag_shape_size;
    for (size_t i = 0; i < total_els; ++i) {
      (*out_bag_main_shapes)[i] = static_cast<double>(chosen[i]) * label_scale;
    }
    for (int32_t bag = 0; bag < M; ++bag) {
      (*out_best_rounds)[static_cast<size_t>(bag)] =
          (use_es && bag_has_val[static_cast<size_t>(bag)] != 0u) ? states[bag].best_round : config.max_rounds;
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
        ctx.GetOrCreatePipeline("ebm_metal_v2", kEBMMetalShaderSource, "ebm_fast_interactions");

    const size_t x_bytes = static_cast<size_t>(ncol) * static_cast<size_t>(nrow);
    const size_t gh_elems = static_cast<size_t>(num_score_cols) * static_cast<size_t>(nrow);
    NSUInteger x_off = 0;
    id<MTLBuffer> x_buf = TryWrapReadOnlyNoCopyEBM(dev, x_inter_col_major, x_bytes, &x_off);
    if (x_buf == nil) {
      x_buf = NewSharedBufferCopyEBM(dev, x_inter_col_major, x_bytes);
    }
    id<MTLBuffer> rg_buf = [dev newBufferWithLength:std::max<size_t>(16, gh_elems * sizeof(float))
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> rh_buf = [dev newBufferWithLength:std::max<size_t>(16, gh_elems * sizeof(float))
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> w_buf = [dev newBufferWithLength:std::max<size_t>(16, static_cast<size_t>(nrow) * sizeof(float))
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> pair_buf = [dev newBufferWithLength:npairs * sizeof(MetalEBMPairMeta)
                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> out_buf = [dev newBufferWithLength:npairs * sizeof(float)
                                             options:MTLResourceStorageModeShared];
    if (x_buf == nil || rg_buf == nil || rh_buf == nil || w_buf == nil || pair_buf == nil || out_buf == nil) {
      Log::Warning("DetectFastInteractionsMetal: failed to allocate Metal buffers; falling back to CPU.");
      return false;
    }

    const double grad_scale = ComputeGradScale(residual_grad, gh_elems);
    const double inv_grad_scale = 1.0 / grad_scale;
    auto* rg_f = reinterpret_cast<float*>([rg_buf contents]);
    auto* rh_f = reinterpret_cast<float*>([rh_buf contents]);
    const int32_t n_threads = (config.num_threads > 0) ? config.num_threads : std::max(1, OMP_NUM_THREADS());
    (void)n_threads;
    if (gh_elems >= 32768 && n_threads > 1) {
      OMP_INIT_EX();
      #pragma omp parallel for schedule(static) num_threads(n_threads)
      for (int64_t i = 0; i < static_cast<int64_t>(gh_elems); ++i) {
        OMP_LOOP_EX_BEGIN();
        rg_f[i] = static_cast<float>(residual_grad[i] * inv_grad_scale);
        rh_f[i] = static_cast<float>(residual_hess[i]);
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    } else {
      for (size_t i = 0; i < gh_elems; ++i) {
        rg_f[i] = static_cast<float>(residual_grad[i] * inv_grad_scale);
        rh_f[i] = static_cast<float>(residual_hess[i]);
      }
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
    [enc setBuffer:x_buf offset:x_off atIndex:0];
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
    const double grad_scale2 = grad_scale * grad_scale;
    for (size_t i = 0; i < npairs; ++i) {
      (*out_pair_scores)[i] = static_cast<double>(scores_f[i]) * grad_scale2;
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
  if (nrow <= 0 || nrow > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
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
  const size_t x_main_bytes = static_cast<size_t>(ncol) * static_cast<size_t>(nrow);
  const size_t shape_bytes = static_cast<size_t>(M) * bag_inter_size * sizeof(float);
  const uint32_t leaf_cap = static_cast<uint32_t>(
      std::max<int32_t>(4, std::min<int32_t>(config.max_interaction_leaves, 1024)));
  const size_t hist_gh_bytes = static_cast<size_t>(M) * static_cast<size_t>(C) * 1024 * sizeof(float);
  const size_t hist_c_bytes = static_cast<size_t>(M) * 1024 * sizeof(uint32_t);
  const size_t leaves_bytes = static_cast<size_t>(M) * static_cast<size_t>(C) *
                              static_cast<size_t>(leaf_cap) * sizeof(Leaf2DMetalHost);
  const size_t max_buf = ctx.MaxBufferLength();
  if (scores_bytes > max_buf || x_pairs_bytes > max_buf || x_main_bytes > max_buf ||
      shape_bytes > max_buf || hist_gh_bytes > max_buf || hist_c_bytes > max_buf ||
      leaves_bytes > max_buf) {
    Log::Warning("FitEBMInteractionsMetal: required buffer exceeds Metal MaxBufferLength (%zu); falling back to CPU.",
                 max_buf);
    return false;
  }

  const bool global_es =
      (config.validation_size > 0.0 && nrow >= 2 && config.early_stopping_rounds > 0);
  std::vector<uint8_t> bag_has_val(static_cast<size_t>(M), 0u);
  bool any_val_bag = false;
  if (global_es) {
    for (int32_t bag = 0; bag < M; ++bag) {
      const uint8_t* is_tr = bag_is_train + static_cast<size_t>(bag) * static_cast<size_t>(nrow);
      for (int64_t r = 0; r < nrow; ++r) {
        if (!is_tr[r] && (weights == nullptr || weights[r] > 0.0)) {
          bag_has_val[static_cast<size_t>(bag)] = 1u;
          any_val_bag = true;
          break;
        }
      }
    }
  }
  const bool use_es = global_es && any_val_bag;
  const bool use_fused = (C == 1) && (nrow <= kFused2DMaxRows) &&
                         (config.max_interaction_leaves <= kFused2DMaxLeaves);
  const int32_t n_threads = (config.num_threads > 0) ? config.num_threads : std::max(1, OMP_NUM_THREADS());
  (void)n_threads;

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();

    id<MTLComputePipelineState> pso_init = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("ebm_metal_v2", kEBMMetalShaderSource, "ebm_init_inter_scores");
    id<MTLComputePipelineState> pso_fused = nil;
    id<MTLComputePipelineState> pso_zero = nil;
    id<MTLComputePipelineState> pso_hist = nil;
    id<MTLComputePipelineState> pso_fit = nil;
    id<MTLComputePipelineState> pso_upd = nil;
    if (use_fused) {
      pso_fused = (__bridge id<MTLComputePipelineState>)
          ctx.GetOrCreatePipeline("ebm_metal_v2", kEBMMetalShaderSource, "ebm_fused_2d_step");
    } else {
      if (C > 1) {
        pso_zero = (__bridge id<MTLComputePipelineState>)
            ctx.GetOrCreatePipeline("ebm_metal_v2", kEBMMetalShaderSource, "ebm_zero_hist_2d");
      }
      pso_hist = (__bridge id<MTLComputePipelineState>)
          ctx.GetOrCreatePipeline("ebm_metal_v2", kEBMMetalShaderSource, "ebm_hist_2d_accum");
      pso_fit = (__bridge id<MTLComputePipelineState>)
          ctx.GetOrCreatePipeline("ebm_metal_v2", kEBMMetalShaderSource, "ebm_fit_2d_tree");
      pso_upd = (__bridge id<MTLComputePipelineState>)
          ctx.GetOrCreatePipeline("ebm_metal_v2", kEBMMetalShaderSource, "ebm_apply_delta_2d");
    }
    id<MTLComputePipelineState> pso_val = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("ebm_metal_v2", kEBMMetalShaderSource, "ebm_val_loss_step");

    const size_t yw_len = std::max<size_t>(16, static_cast<size_t>(nrow) * sizeof(float));
    const size_t mask_bytes = static_cast<size_t>(M) * static_cast<size_t>(nrow);
    const size_t mask_len = std::max<size_t>(16, mask_bytes);
    const size_t main_shapes_els = static_cast<size_t>(M) * static_cast<size_t>(C) * static_cast<size_t>(total_main_bins);

    id<MTLBuffer> xp_stage = NewSharedBufferCopyEBM(dev, x_inter_pairs_col_major, x_pairs_bytes);
    id<MTLBuffer> y_stage = [dev newBufferWithLength:yw_len options:MTLResourceStorageModeShared];
    id<MTLBuffer> w_stage = [dev newBufferWithLength:yw_len options:MTLResourceStorageModeShared];
    id<MTLBuffer> mask_stage = NewSharedBufferCopyEBM(dev, bag_is_train, mask_bytes);
    if (xp_stage == nil || y_stage == nil || w_stage == nil || mask_stage == nil) {
      Log::Warning("FitEBMInteractionsMetal: failed to allocate Metal staging buffers; falling back to CPU.");
      return false;
    }

    const double label_shift = (config.objective == EBMObjective::kRegression)
                                   ? ComputeRegressionLabelShift(labels, weights, nrow)
                                   : 0.0;
    const double label_scale = (config.objective == EBMObjective::kRegression)
                                   ? ComputeRegressionLabelScale(labels, weights, nrow, label_shift)
                                   : 1.0;
    const double inv_label_scale = 1.0 / label_scale;
    auto* y_f = reinterpret_cast<float*>([y_stage contents]);
    auto* w_f = reinterpret_cast<float*>([w_stage contents]);
    if (nrow >= 16384 && n_threads > 1) {
      OMP_INIT_EX();
      #pragma omp parallel for schedule(static) num_threads(n_threads)
      for (int64_t r = 0; r < nrow; ++r) {
        OMP_LOOP_EX_BEGIN();
        y_f[r] = static_cast<float>((labels[r] - label_shift) * inv_label_scale);
        w_f[r] = (weights != nullptr) ? static_cast<float>(weights[r]) : 1.0f;
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    } else {
      for (int64_t r = 0; r < nrow; ++r) {
        y_f[r] = static_cast<float>((labels[r] - label_shift) * inv_label_scale);
        w_f[r] = (weights != nullptr) ? static_cast<float>(weights[r]) : 1.0f;
      }
    }

    // Prepare inputs for GPU score initialization (replaces single-threaded CPU O(M*C*nrow*ncol) loop).
    NSUInteger xm_off = 0;
    id<MTLBuffer> xm_buf = TryWrapReadOnlyNoCopyEBM(dev, x_main_col_major, x_main_bytes, &xm_off);
    if (xm_buf == nil) {
      xm_buf = NewSharedBufferCopyEBM(dev, x_main_col_major, x_main_bytes);
    }
    id<MTLBuffer> moff_buf = NewSharedBufferCopyEBM(dev, main_bin_offsets, static_cast<size_t>(ncol) * sizeof(int32_t));
    id<MTLBuffer> init_sc_buf = [dev newBufferWithLength:std::max<size_t>(16, static_cast<size_t>(M * C) * sizeof(float))
                                                 options:MTLResourceStorageModeShared];
    id<MTLBuffer> msh_buf = [dev newBufferWithLength:std::max<size_t>(16, main_shapes_els * sizeof(float))
                                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> state_buf = [dev newBufferWithLength:static_cast<size_t>(M) * sizeof(MetalEBMBagState)
                                               options:MTLResourceStorageModeShared];
    if (xm_buf == nil || moff_buf == nil || init_sc_buf == nil || msh_buf == nil || state_buf == nil) {
      Log::Warning("FitEBMInteractionsMetal: failed to allocate Metal init buffers; falling back to CPU.");
      return false;
    }
    auto* init_f = reinterpret_cast<float*>([init_sc_buf contents]);
    for (int32_t bc = 0; bc < M * C; ++bc) {
      init_f[bc] = static_cast<float>((bag_init_scores[static_cast<size_t>(bc)] - label_shift) * inv_label_scale);
    }
    auto* msh_f = reinterpret_cast<float*>([msh_buf contents]);
    for (size_t i = 0; i < main_shapes_els; ++i) {
      msh_f[i] = static_cast<float>(bag_main_shapes[i] * inv_label_scale);
    }
    auto* states = reinterpret_cast<MetalEBMBagState*>([state_buf contents]);
    for (int32_t bag = 0; bag < M; ++bag) {
      states[bag].best_val_loss = std::numeric_limits<float>::infinity();
      states[bag].best_round = 0;
      states[bag].no_improve = 0;
      states[bag].active = 1u;
    }

    // Upload Private buffers + run ebm_init_inter_scores + optional init_val in ONE command buffer!
    id<MTLBuffer> xp_buf = nil;
    id<MTLBuffer> y_buf = nil;
    id<MTLBuffer> w_buf = nil;
    id<MTLBuffer> mask_buf = nil;
    id<MTLBuffer> scores_buf = [dev newBufferWithLength:std::max<size_t>(16, scores_bytes) options:MTLResourceStorageModePrivate];
    if (scores_buf == nil) scores_buf = [dev newBufferWithLength:std::max<size_t>(16, scores_bytes) options:MTLResourceStorageModeShared];
    id<MTLBuffer> cur_shape_buf = nil;
    id<MTLBuffer> best_shape_buf = nil;
    id<MTLBuffer> hist_g_buf = nil;
    id<MTLBuffer> hist_h_buf = nil;
    id<MTLBuffer> hist_c_buf = nil;
    id<MTLBuffer> delta_buf = nil;
    id<MTLBuffer> leaves_buf = nil;
    {
      std::vector<id<MTLBuffer>> keepalive;
      id<MTLCommandBuffer> up_cmd = [queue commandBuffer];
      id<MTLBlitCommandEncoder> blit = [up_cmd blitCommandEncoder];
      xp_buf = MakePrivateFromSharedEBM(dev, blit, xp_stage, std::max<size_t>(16, x_pairs_bytes), &keepalive);
      y_buf = MakePrivateFromSharedEBM(dev, blit, y_stage, yw_len, &keepalive);
      w_buf = MakePrivateFromSharedEBM(dev, blit, w_stage, yw_len, &keepalive);
      mask_buf = MakePrivateFromSharedEBM(dev, blit, mask_stage, mask_len, &keepalive);
      cur_shape_buf = MakePrivateZeroedEBM(dev, blit, shape_bytes);
      best_shape_buf = use_es ? MakePrivateZeroedEBM(dev, blit, shape_bytes) : cur_shape_buf;
      if (!use_fused) {
        hist_g_buf = MakePrivateZeroedEBM(dev, blit, hist_gh_bytes);
        hist_h_buf = MakePrivateZeroedEBM(dev, blit, hist_gh_bytes);
        hist_c_buf = MakePrivateZeroedEBM(dev, blit, hist_c_bytes);
        delta_buf = MakePrivateZeroedEBM(dev, blit, hist_gh_bytes);
        leaves_buf = [dev newBufferWithLength:std::max<size_t>(32, leaves_bytes) options:MTLResourceStorageModePrivate];
        if (leaves_buf == nil) {
          leaves_buf = [dev newBufferWithLength:std::max<size_t>(32, leaves_bytes) options:MTLResourceStorageModeShared];
        }
      }
      if (scores_buf == nil || cur_shape_buf == nil || best_shape_buf == nil ||
          (!use_fused && (hist_g_buf == nil || hist_h_buf == nil || hist_c_buf == nil || delta_buf == nil || leaves_buf == nil))) {
        [blit endEncoding];
        Log::Warning("FitEBMInteractionsMetal: failed to allocate Metal device buffers; falling back to CPU.");
        return false;
      }
      [blit endEncoding];

      id<MTLComputeCommandEncoder> enc = [up_cmd computeCommandEncoder];
      MetalEBMInitInterParams ip{};
      ip.nrow = static_cast<uint32_t>(nrow);
      ip.ncol = static_cast<uint32_t>(ncol);
      ip.num_bags = static_cast<uint32_t>(M);
      ip.num_classes = static_cast<uint32_t>(C);
      ip.total_main_bins = static_cast<uint32_t>(total_main_bins);
      [enc setComputePipelineState:pso_init];
      [enc setBuffer:xm_buf offset:xm_off atIndex:0];
      [enc setBuffer:moff_buf offset:0 atIndex:1];
      [enc setBuffer:init_sc_buf offset:0 atIndex:2];
      [enc setBuffer:msh_buf offset:0 atIndex:3];
      [enc setBuffer:scores_buf offset:0 atIndex:4];
      [enc setBytes:&ip length:sizeof(ip) atIndex:5];
      const NSUInteger init_gx = (static_cast<NSUInteger>(nrow) + 255u) / 256u;
      [enc dispatchThreadgroups:MTLSizeMake(init_gx, static_cast<NSUInteger>(M * C), 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      if (use_es) {
        MetalEBMValParams vp{};
        vp.nrow = static_cast<uint32_t>(nrow);
        vp.num_bags = static_cast<uint32_t>(M);
        vp.num_classes = static_cast<uint32_t>(C);
        vp.objective = static_cast<uint32_t>(config.objective);
        vp.shape_len = static_cast<uint32_t>(bag_inter_size);
        vp.cur_round = 0;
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
      [enc endEncoding];
      [up_cmd commit];
      [up_cmd waitUntilCompleted];
      CheckCmdCompleted(up_cmd, "FitEBMInteractionsMetal(upload+init)");
    }

    const uint32_t num_tiles = static_cast<uint32_t>(
        std::max<int64_t>(1, std::min<int64_t>(32, (nrow + 4095) / 4096)));

    std::vector<int32_t> ord;
    const uint64_t zero_threads = static_cast<uint64_t>(M) * static_cast<uint64_t>(C) * 1024ULL;
    const NSUInteger zero_tg = static_cast<NSUInteger>((zero_threads + 255ULL) / 256ULL);
    const NSUInteger upd_gx = (static_cast<NSUInteger>(nrow) + 255u) / 256u;
    const NSUInteger fit_gx = static_cast<NSUInteger>(C);
    const NSUInteger fit_gy = static_cast<NSUInteger>(M);
    const int32_t batch_size = ComputeEBMRoundBatchSize(nrow, K, M, C, use_es);

    for (int32_t r0 = 0; r0 < config.max_interaction_rounds; r0 += batch_size) {
      const int32_t r1 = std::min<int32_t>(config.max_interaction_rounds, r0 + batch_size);
      @autoreleasepool {
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        for (int32_t round = r0; round < r1; ++round) {
          BuildRoundOrderMetal(K, round, config.seed ^ 0x6c62272e07bb0142ULL,
                               config.shuffle_features, &ord);
          if (use_fused) {
            [enc setComputePipelineState:pso_fused];
            [enc setBuffer:xp_buf offset:0 atIndex:0];
            [enc setBuffer:y_buf offset:0 atIndex:1];
            [enc setBuffer:w_buf offset:0 atIndex:2];
            [enc setBuffer:mask_buf offset:0 atIndex:3];
            [enc setBuffer:scores_buf offset:0 atIndex:4];
            [enc setBuffer:state_buf offset:0 atIndex:5];
            [enc setBuffer:cur_shape_buf offset:0 atIndex:6];
            for (int32_t step = 0; step < K; ++step) {
              const int32_t k = ord[static_cast<size_t>(step)];
              MetalEBMInterStepParams sp{};
              sp.nrow = static_cast<uint32_t>(nrow);
              sp.num_bags = static_cast<uint32_t>(M);
              sp.num_classes = 1u;
              sp.objective = static_cast<uint32_t>(config.objective);
              sp.pair_idx = static_cast<uint32_t>(k);
              sp.bins_a = static_cast<uint32_t>(inter_bins_a[k]);
              sp.bins_b = static_cast<uint32_t>(inter_bins_b[k]);
              sp.cell_offset = static_cast<uint32_t>(inter_cell_offsets[k]);
              sp.total_inter_cells = static_cast<uint32_t>(total_inter_cells);
              sp.max_leaves = static_cast<uint32_t>(config.max_interaction_leaves);
              sp.min_samples_leaf = static_cast<uint32_t>(config.min_samples_leaf);
              sp.num_tiles = 1u;
              sp.min_hessian_leaf = static_cast<float>(config.min_hessian_leaf);
              sp.l2_reg = static_cast<float>(config.l2_reg);
              sp.learning_rate = static_cast<float>(config.interaction_learning_rate);
              sp.leaf_cap = kFused2DMaxLeaves;
              [enc setBytes:&sp length:sizeof(sp) atIndex:7];
              [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
          } else {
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
              sp.leaf_cap = leaf_cap;

              if (C > 1) {
                [enc setComputePipelineState:pso_zero];
                [enc setBuffer:hist_g_buf offset:0 atIndex:0];
                [enc setBuffer:hist_h_buf offset:0 atIndex:1];
                [enc setBuffer:hist_c_buf offset:0 atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(zero_tg, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
              }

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
              [enc setBuffer:leaves_buf offset:0 atIndex:6];
              [enc setBytes:&sp length:sizeof(sp) atIndex:7];
              [enc dispatchThreadgroups:MTLSizeMake(fit_gx, fit_gy, 1)
                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

              [enc setComputePipelineState:pso_upd];
              [enc setBuffer:xp_buf offset:0 atIndex:0];
              [enc setBuffer:delta_buf offset:0 atIndex:1];
              [enc setBuffer:state_buf offset:0 atIndex:2];
              [enc setBuffer:scores_buf offset:0 atIndex:3];
              [enc setBytes:&sp length:sizeof(sp) atIndex:4];
              [enc dispatchThreadgroups:MTLSizeMake(upd_gx, static_cast<NSUInteger>(M), 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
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

    const size_t bag_inter_bytes = bag_inter_size * sizeof(float);
    id<MTLBuffer> readback_buf = [dev newBufferWithLength:std::max<size_t>(16, shape_bytes)
                                                  options:MTLResourceStorageModeShared];
    if (readback_buf == nil) {
      Log::Warning("FitEBMInteractionsMetal: failed to allocate readback buffer; falling back to CPU.");
      return false;
    }
    {
      id<MTLCommandBuffer> rb_cmd = [queue commandBuffer];
      id<MTLBlitCommandEncoder> blit = [rb_cmd blitCommandEncoder];
      for (int32_t bag = 0; bag < M; ++bag) {
        id<MTLBuffer> src = (use_es && bag_has_val[static_cast<size_t>(bag)] != 0u) ? best_shape_buf : cur_shape_buf;
        const size_t off = static_cast<size_t>(bag) * bag_inter_bytes;
        [blit copyFromBuffer:src sourceOffset:off toBuffer:readback_buf destinationOffset:off size:bag_inter_bytes];
      }
      [blit endEncoding];
      [rb_cmd commit];
      [rb_cmd waitUntilCompleted];
      CheckCmdCompleted(rb_cmd, "FitEBMInteractionsMetal(readback)");
    }

    const auto* chosen = reinterpret_cast<const float*>([readback_buf contents]);
    const size_t total_els = static_cast<size_t>(M) * bag_inter_size;
    for (size_t i = 0; i < total_els; ++i) {
      (*out_bag_inter_shapes)[i] = static_cast<double>(chosen[i]) * label_scale;
    }
    for (int32_t bag = 0; bag < M; ++bag) {
      (*out_best_rounds)[static_cast<size_t>(bag)] =
          (use_es && bag_has_val[static_cast<size_t>(bag)] != 0u) ? states[bag].best_round : config.max_interaction_rounds;
    }
  }
  return true;
}

inline void SplitDoubleToF2EBM(double d, float* hi, float* lo) {
  const float h = static_cast<float>(d);
  const float l = static_cast<float>(d - static_cast<double>(h));
  *hi = h;
  *lo = l;
}

inline double SigmoidF64EBM(double x) {
  if (x >= 0.0) {
    const double z = std::exp(-x);
    return 1.0 / (1.0 + z);
  }
  const double z = std::exp(x);
  return z / (1.0 + z);
}

bool PredictOrExplainEBMMetal(const EBMModel& model,
                              const float* data_row_major,
                              int64_t nrow,
                              bool raw_score,
                              bool explain_local,
                              int32_t num_threads,
                              double* out_buf) {
  if (nrow <= 0) return true;
  const int32_t C = model.num_score_cols;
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

  // Store term scores and intercepts as double-float (float2 hi+lo) so Metal predict/explain
  // preserves full float64 precision and stays invariant across CPU/Metal batch crossovers.
  std::vector<MetalEBMTermMeta> tmeta(static_cast<size_t>(T));
  std::vector<float> all_scores_f2;
  for (int32_t t = 0; t < T; ++t) {
    const auto& term = model.terms[static_cast<size_t>(t)];
    tmeta[static_cast<size_t>(t)].arity = static_cast<uint32_t>(term.features.size());
    tmeta[static_cast<size_t>(t)].f0 = static_cast<uint32_t>(term.features[0]);
    tmeta[static_cast<size_t>(t)].f1 = (term.features.size() > 1) ? static_cast<uint32_t>(term.features[1]) : 0u;
    tmeta[static_cast<size_t>(t)].dim1 = (term.bin_dims.size() > 1) ? static_cast<uint32_t>(term.bin_dims[1]) : 1u;
    tmeta[static_cast<size_t>(t)].score_offset = static_cast<uint32_t>(all_scores_f2.size() / 2);
    for (double s : term.scores) {
      float hi = 0.0f, lo = 0.0f;
      SplitDoubleToF2EBM(s, &hi, &lo);
      all_scores_f2.push_back(hi);
      all_scores_f2.push_back(lo);
    }
  }
  if (all_scores_f2.empty()) {
    all_scores_f2.push_back(0.0f);
    all_scores_f2.push_back(0.0f);
  }

  std::vector<float> intercept_f2(static_cast<size_t>(C) * 2, 0.0f);
  for (int32_t c = 0; c < C; ++c) {
    SplitDoubleToF2EBM(model.intercept[c],
                       &intercept_f2[static_cast<size_t>(c) * 2],
                       &intercept_f2[static_cast<size_t>(c) * 2 + 1]);
  }

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("ebm_metal_v2", kEBMMetalShaderSource, "ebm_predict_or_explain");

    id<MTLBuffer> fmeta_buf = NewSharedBufferCopyEBM(dev, fmeta.data(), fmeta.size() * sizeof(MetalEBMFeatMeta));
    id<MTLBuffer> edges_buf = NewSharedBufferCopyEBM(dev, all_edges.data(), all_edges.size() * sizeof(float));
    id<MTLBuffer> m2i_buf = NewSharedBufferCopyEBM(dev, all_m2i.data(), all_m2i.size());
    id<MTLBuffer> tmeta_buf = NewSharedBufferCopyEBM(dev, tmeta.data(), tmeta.size() * sizeof(MetalEBMTermMeta));
    id<MTLBuffer> sc_buf = NewSharedBufferCopyEBM(dev, all_scores_f2.data(), all_scores_f2.size() * sizeof(float));
    id<MTLBuffer> int_buf = NewSharedBufferCopyEBM(dev, intercept_f2.data(), intercept_f2.size() * sizeof(float));

    const size_t out_cols = explain_local
                                ? (static_cast<size_t>(T) * static_cast<size_t>(C))
                                : static_cast<size_t>(C);
    const size_t per_row_bytes =
        static_cast<size_t>(P) * sizeof(float) + out_cols * 2 * sizeof(float);
    const size_t max_chunk_bytes = std::min<size_t>(128ULL << 20, ctx.MaxBufferLength() / 4);
    const int64_t max_chunk_rows = std::max<int64_t>(
        1, std::min<int64_t>(
               static_cast<int64_t>(std::numeric_limits<uint32_t>::max() / 2),
               static_cast<int64_t>(max_chunk_bytes / std::max<size_t>(per_row_bytes, 4))));

    const int64_t first_chunk = std::min<int64_t>(max_chunk_rows, nrow);
    id<MTLBuffer> out_mtl = [dev newBufferWithLength:std::max<size_t>(16, static_cast<size_t>(first_chunk) * out_cols * 2 * sizeof(float))
                                             options:MTLResourceStorageModeShared];
    if (fmeta_buf == nil || edges_buf == nil || m2i_buf == nil || tmeta_buf == nil ||
        sc_buf == nil || int_buf == nil || out_mtl == nil) {
      Log::Warning("PredictOrExplainEBMMetal: failed to allocate Metal buffers; falling back to CPU.");
      return false;
    }

    const int n_threads = std::max(1, (num_threads > 0) ? num_threads : OMP_NUM_THREADS());
    (void)n_threads;

    for (int64_t start = 0; start < nrow; start += max_chunk_rows) {
      const int64_t chunk = std::min<int64_t>(max_chunk_rows, nrow - start);
      const size_t in_bytes = static_cast<size_t>(chunk) * static_cast<size_t>(P) * sizeof(float);
      const float* src_ptr = data_row_major + static_cast<size_t>(start) * static_cast<size_t>(P);

      NSUInteger in_off = 0;
      id<MTLBuffer> in_buf = TryWrapReadOnlyNoCopyEBM(dev, src_ptr, in_bytes, &in_off);
      if (in_buf == nil) {
        in_buf = NewSharedBufferCopyEBM(dev, src_ptr, in_bytes);
      }
      if (in_buf == nil) {
        Log::Warning("PredictOrExplainEBMMetal: failed to allocate input staging buffer; falling back to CPU.");
        return false;
      }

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
      [enc setBuffer:in_buf offset:in_off atIndex:0];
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
      if (!explain_local && !raw_score && model.objective == EBMObjective::kBinary) {
        if (chunk_els >= 16384 && n_threads > 1) {
          OMP_INIT_EX();
          #pragma omp parallel for schedule(static) num_threads(n_threads)
          for (int64_t i = 0; i < static_cast<int64_t>(chunk_els); ++i) {
            OMP_LOOP_EX_BEGIN();
            dst[i] = SigmoidF64EBM(static_cast<double>(res[2 * i]) + static_cast<double>(res[2 * i + 1]));
            OMP_LOOP_EX_END();
          }
          OMP_THROW_EX();
        } else {
          for (size_t i = 0; i < chunk_els; ++i) {
            dst[i] = SigmoidF64EBM(static_cast<double>(res[2 * i]) + static_cast<double>(res[2 * i + 1]));
          }
        }
      } else if (!explain_local && !raw_score && model.objective == EBMObjective::kMulticlass) {
        auto softmax_row = [&](int64_t r) {
          const float* r_in = res + static_cast<size_t>(r) * static_cast<size_t>(C) * 2;
          double* r_out = dst + static_cast<size_t>(r) * static_cast<size_t>(C);
          double max_s = static_cast<double>(r_in[0]) + static_cast<double>(r_in[1]);
          r_out[0] = max_s;
          for (int32_t c = 1; c < C; ++c) {
            const double v = static_cast<double>(r_in[2 * c]) + static_cast<double>(r_in[2 * c + 1]);
            r_out[c] = v;
            if (v > max_s) max_s = v;
          }
          double sum_e = 0.0;
          for (int32_t c = 0; c < C; ++c) {
            const double e = std::exp(r_out[c] - max_s);
            r_out[c] = e;
            sum_e += e;
          }
          const double inv = 1.0 / sum_e;
          for (int32_t c = 0; c < C; ++c) r_out[c] *= inv;
        };
        if (chunk_els >= 16384 && n_threads > 1) {
          OMP_INIT_EX();
          #pragma omp parallel for schedule(static) num_threads(n_threads)
          for (int64_t r = 0; r < chunk; ++r) {
            OMP_LOOP_EX_BEGIN();
            softmax_row(r);
            OMP_LOOP_EX_END();
          }
          OMP_THROW_EX();
        } else {
          for (int64_t r = 0; r < chunk; ++r) softmax_row(r);
        }
      } else {
        if (chunk_els >= 32768 && n_threads > 1) {
          OMP_INIT_EX();
          #pragma omp parallel for schedule(static) num_threads(n_threads)
          for (int64_t i = 0; i < static_cast<int64_t>(chunk_els); ++i) {
            OMP_LOOP_EX_BEGIN();
            dst[i] = static_cast<double>(res[2 * i]) + static_cast<double>(res[2 * i + 1]);
            OMP_LOOP_EX_END();
          }
          OMP_THROW_EX();
        } else {
          for (size_t i = 0; i < chunk_els; ++i) {
            dst[i] = static_cast<double>(res[2 * i]) + static_cast<double>(res[2 * i + 1]);
          }
        }
      }
    }
  }
  return true;
}

}  // namespace metal_ebm
}  // namespace Falcata

#endif  // USE_METAL
