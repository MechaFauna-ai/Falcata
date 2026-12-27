/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "metal_advanced_modes.hpp"

#ifdef USE_METAL

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <Falcata/bin.h>
#include <Falcata/era_split_math.h>
#include <Falcata/tree_split_math.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "../../metal/metal_context.hpp"
#include "../linear_leaf_solver.h"
#include "../oblique_mhld_math.hpp"

namespace Falcata {
namespace metal {

namespace {

constexpr const char* kMetalAdvLibKey = "falcata_advanced_modes_v1";
constexpr uint32_t kEraTgMaxCells = 2048u;
constexpr size_t kMaxEraHistBytes = 256ULL * 1024ULL * 1024ULL;
constexpr int kObliqueHistBins = 128;
constexpr data_size_t kObliqueGpuMinRows = 512;

inline void EnsureSharedBuf(id<MTLDevice> dev, __strong id<MTLBuffer>& buf, size_t bytes) {
  const size_t need = std::max<size_t>(bytes, 64ULL);
  if (buf == nil || buf.length < need) {
    buf = [dev newBufferWithLength:need options:MTLResourceStorageModeShared];
    if (buf == nil) {
      Log::Fatal("MetalAdvancedModes: failed to allocate %zu bytes shared MTLBuffer.", need);
    }
  }
}

inline uint64_t ObMix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline double ObRandUniform(uint64_t* rng) {
  return static_cast<double>((ObMix64(++(*rng)) >> 11)) * (1.0 / 9007199254740992.0);
}

inline float OrderedUintToFloat(uint32_t o) {
  const uint32_t u = ((o & 0x80000000u) != 0u) ? (o ^ 0x80000000u) : (~o);
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

inline void CheckMetalCmdBuf(id<MTLCommandBuffer> cb, const char* where) {
  if ([cb status] == MTLCommandBufferStatusError) {
    NSError* err = [cb error];
    const char* desc = err ? [[err localizedDescription] UTF8String] : "unknown Metal error";
    Log::Fatal("Metal command buffer failed in %s: %s", where, desc ? desc : "unknown");
  }
}

inline double ObLeafOutput(double sum_g, double sum_h, data_size_t cnt, double parent_out,
                           bool use_smoothing, const Config* config) {
  if (cnt <= 0) return parent_out;
  const double l1 = config->lambda_l1;
  const double l2 = config->lambda_l2;
  const double max_delta = config->max_delta_step;
  const double ps = use_smoothing ? config->path_smooth : 0.0;
  if (!(sum_h + l2 > kEpsilon)) {
    return (ps > kEpsilon) ? SplitGainMath::ApplyPathSmoothing(0.0, ps, cnt, parent_out) : 0.0;
  }
  if (ps > kEpsilon) {
    if (max_delta > 0.0) {
      return SplitGainMath::CalculateLeafOutput<true, true, true>(
          sum_g, sum_h, l1, l2, max_delta, ps, cnt, parent_out);
    }
    return SplitGainMath::CalculateLeafOutput<true, false, true>(
        sum_g, sum_h, l1, l2, 0.0, ps, cnt, parent_out);
  }
  if (max_delta > 0.0) {
    return SplitGainMath::CalculateLeafOutput<true, true, false>(
        sum_g, sum_h, l1, l2, max_delta, 0.0, cnt, parent_out);
  }
  return SplitGainMath::CalculateLeafOutput<true, false, false>(
      sum_g, sum_h, l1, l2, 0.0, 0.0, cnt, parent_out);
}

inline double ObLeafGain(double sum_g, double sum_h, data_size_t cnt, double parent_out,
                         bool use_smoothing, const Config* config) {
  if (cnt <= 0) return 0.0;
  const double l1 = config->lambda_l1;
  const double l2 = config->lambda_l2;
  const double max_delta = config->max_delta_step;
  const double ps = use_smoothing ? config->path_smooth : 0.0;
  if (!(sum_h + l2 > kEpsilon)) return 0.0;
  if (ps > kEpsilon) {
    if (max_delta > 0.0) {
      return SplitGainMath::LeafGain<true, true, true>(
          sum_g, sum_h, l1, l2, max_delta, ps, cnt, parent_out);
    }
    return SplitGainMath::LeafGain<true, false, true>(
        sum_g, sum_h, l1, l2, 0.0, ps, cnt, parent_out);
  }
  if (max_delta > 0.0) {
    return SplitGainMath::LeafGain<true, true, false>(
        sum_g, sum_h, l1, l2, max_delta, 0.0, cnt, parent_out);
  }
  return SplitGainMath::LeafGain<true, false, false>(
      sum_g, sum_h, l1, l2, 0.0, 0.0, cnt, parent_out);
}

template <typename Pred>
data_size_t PartitionLeafIndices(data_size_t* idx, data_size_t cnt, data_size_t* scratch,
                                 bool implicit_iota, bool* sorted_per_leaf, Pred&& go_left) {
  const int nthreads = std::max(1, OMP_NUM_THREADS());
  if (implicit_iota) {
    if (nthreads <= 1 || cnt < 16384) {
      data_size_t l = 0;
      data_size_t r = cnt;
      for (data_size_t i = 0; i < cnt; ++i) {
        if (go_left(i)) {
          idx[l++] = i;
        } else {
          idx[--r] = i;
        }
      }
      // Reversing right side keeps ascending order for cache-friendly scatter.
      std::reverse(idx + l, idx + cnt);
      return l;
    }
    std::vector<data_size_t> counts(static_cast<size_t>(nthreads), 0);
    std::vector<data_size_t> offsets(static_cast<size_t>(nthreads + 1), 0);
    data_size_t total_left = 0;
    #pragma omp parallel num_threads(nthreads)
    {
      const int tid = omp_get_thread_num();
      const int nt = omp_get_num_threads();
      const data_size_t s = static_cast<data_size_t>((static_cast<int64_t>(tid) * cnt) / nt);
      const data_size_t e = static_cast<data_size_t>((static_cast<int64_t>(tid + 1) * cnt) / nt);
      data_size_t lc = 0;
      for (data_size_t i = s; i < e; ++i) {
        lc += go_left(i) ? 1 : 0;
      }
      counts[static_cast<size_t>(tid)] = lc;
      #pragma omp barrier
      #pragma omp single
      {
        for (int t = 0; t < nt; ++t) {
          offsets[static_cast<size_t>(t + 1)] = offsets[static_cast<size_t>(t)] + counts[static_cast<size_t>(t)];
        }
        total_left = offsets[static_cast<size_t>(nt)];
      }
      data_size_t lpos = offsets[static_cast<size_t>(tid)];
      data_size_t rpos = total_left + (s - offsets[static_cast<size_t>(tid)]);
      for (data_size_t i = s; i < e; ++i) {
        if (go_left(i)) {
          idx[lpos++] = i;
        } else {
          idx[rpos++] = i;
        }
      }
    }
    return total_left;
  }

  if (nthreads <= 1 || cnt < 32768) {
    data_size_t l = 0;
    data_size_t r = cnt - 1;
    while (l <= r) {
      while (l <= r && go_left(idx[l])) ++l;
      while (l <= r && !go_left(idx[r])) --r;
      if (l < r) {
        std::swap(idx[l], idx[r]);
        ++l;
        --r;
      }
    }
    if (sorted_per_leaf != nullptr) {
      *sorted_per_leaf = false;
    }
    return l;
  }

  std::vector<data_size_t> counts(static_cast<size_t>(nthreads), 0);
  std::vector<data_size_t> offsets(static_cast<size_t>(nthreads + 1), 0);
  data_size_t total_left = 0;
  #pragma omp parallel num_threads(nthreads)
  {
    const int tid = omp_get_thread_num();
    const int nt = omp_get_num_threads();
    const data_size_t s = static_cast<data_size_t>((static_cast<int64_t>(tid) * cnt) / nt);
    const data_size_t e = static_cast<data_size_t>((static_cast<int64_t>(tid + 1) * cnt) / nt);
    data_size_t lc = 0;
    for (data_size_t i = s; i < e; ++i) {
      lc += go_left(idx[i]) ? 1 : 0;
    }
    counts[static_cast<size_t>(tid)] = lc;
    #pragma omp barrier
    #pragma omp single
    {
      for (int t = 0; t < nt; ++t) {
        offsets[static_cast<size_t>(t + 1)] = offsets[static_cast<size_t>(t)] + counts[static_cast<size_t>(t)];
      }
      total_left = offsets[static_cast<size_t>(nt)];
    }
    data_size_t lpos = offsets[static_cast<size_t>(tid)];
    data_size_t rpos = total_left + (s - offsets[static_cast<size_t>(tid)]);
    for (data_size_t i = s; i < e; ++i) {
      const data_size_t row = idx[i];
      if (go_left(row)) {
        scratch[lpos++] = row;
      } else {
        scratch[rpos++] = row;
      }
    }
  }
  std::memcpy(idx, scratch, static_cast<size_t>(cnt) * sizeof(data_size_t));
  return total_left;
}

template <int NUM_FEAT, bool HAS_NAN>
inline void AccumulateLinearRowFixed(data_size_t row,
                                     const float* const* __restrict__ feat_ptrs,
                                     double g_d,
                                     double h_d,
                                     double* __restrict__ leaf_xtg,
                                     double* __restrict__ leaf_xthx,
                                     int* nonzero_cnt) {
  double curr_row[NUM_FEAT + 1];
  for (int f = 0; f < NUM_FEAT; ++f) {
    const float val = feat_ptrs[f][row];
    if constexpr (HAS_NAN) {
      if (!std::isfinite(val)) {
        return;
      }
    }
    curr_row[f] = static_cast<double>(val);
  }
  if constexpr (HAS_NAN && NUM_FEAT > 0) {
    *nonzero_cnt += 1;
  }
  curr_row[NUM_FEAT] = 1.0;
  constexpr int kDim = NUM_FEAT + 1;
  int j = 0;
  for (int feat1 = 0; feat1 < kDim; ++feat1) {
    const double f1_val = curr_row[feat1];
    leaf_xtg[feat1] += f1_val * g_d;
    const double f1_h = f1_val * h_d;
    for (int feat2 = feat1; feat2 < kDim; ++feat2) {
      leaf_xthx[j] += f1_h * curr_row[feat2];
      ++j;
    }
  }
}

inline void AccumulateLinearRowDynamic(int dim,
                                       double g_d,
                                       double h_d,
                                       const double* __restrict__ curr_row,
                                       double* __restrict__ leaf_xtg,
                                       double* __restrict__ leaf_xthx) {
  for (int feat1 = 0; feat1 < dim; ++feat1) {
    const double f1_val = curr_row[feat1];
    leaf_xtg[feat1] += f1_val * g_d;
    const double f1_h = f1_val * h_d;
    const int rem = dim - feat1;
    const double* const __restrict__ row_slice = curr_row + feat1;
    for (int k = 0; k < rem; ++k) {
      leaf_xthx[k] += f1_h * row_slice[k];
    }
    leaf_xthx += rem;
  }
}

}  // namespace

const char* GetAdvancedModesMetalSource() {
  return R"MSL(
#include <metal_stdlib>
using namespace metal;

struct MetalFeatMeta {
  uint num_bin;
  uint default_bin;
  uint missing_mode;
  uint is_categorical;
  float penalty;
  uint real_feat;
  int monotone_type;
  uint inner_feat;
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
  float min_out_hi;
  float min_out_lo;
  float max_out_hi;
  float max_out_lo;
  float mono_penalty;
  uint leaf_id;
  uint pad0;
  uint pad1;
};

struct MetalSplitOut {
  float gain_hi;
  float gain_lo;
  uint bin_and_flag;
  uint left_count;
  long left_g;
  long left_h;
  long tot_g;
  long tot_h;
};

struct MetalLocalImpParams {
  uint num_leaves;
  uint num_active;
  uint hist_stride;
  uint compact_active;
  uint min_data_in_leaf;
  uint is_random;
  uint missing_imputation_seed;
  uint use_monotone;
  uint use_extra_trees;
  uint extra_seed;
  uint imp_tree_id_lo;
  uint imp_tree_id_hi;
  uint tree_ctr_lo;
  uint tree_ctr_hi;
  uint pad0;
  uint pad1;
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
  float pad_f0;
  float pad_f1;
};

struct MetalEraHistParams {
  uint begin;
  uint count;
  uint N_pad;
  uint num_active;
  uint bin_stride;
  uint num_buckets;
  uint blocks_per_feat;
  uint implicit_iota;
  uint const_hess;
  uint dst_slot;
  uint pad0;
  uint pad1;
};

struct MetalEraSubParams {
  uint total_cells;
  uint parent_slot;
  uint smaller_slot;
  uint pad0;
};

struct MetalObliqueMinMaxParams {
  uint begin;
  uint count;
  uint N_pad;
  uint num_projs;
  uint implicit_iota;
  uint pad0;
  uint pad1;
  uint pad2;
};

struct MetalObliqueHistParams {
  uint begin;
  uint count;
  uint N_pad;
  uint num_projs;
  uint blocks_per_proj;
  uint implicit_iota;
  uint const_hess;
  uint pad0;
};

struct dd {
  float hi;
  float lo;
};

inline dd dd_make(float x) { return {x, 0.0f}; }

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

inline bool dd_eq(dd a, dd b) {
  return (a.hi == b.hi) && (a.lo == b.lo);
}

inline dd dd_neg(dd a) { return {-a.hi, -a.lo}; }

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

inline dd dd_leaf_gain_given_output(dd sum_g, dd sum_h, float l1, float l2, dd out) {
  dd g = (l1 > 0.0f) ? dd_threshold_l1(sum_g, l1) : sum_g;
  dd denom = dd_add(sum_h, dd_make(l2));
  if (denom.hi <= 0.0f) denom = {1e-15f, 0.0f};
  dd term1 = dd_mul(dd_make(2.0f), dd_mul(g, out));
  dd term2 = dd_mul(denom, dd_mul(out, out));
  return dd_neg(dd_add(term1, term2));
}

inline ulong adv_splitmix64(ulong x) {
  ulong z = x + 0x9e3779b97f4a7c15ul;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ul;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebul;
  return z ^ (z >> 31);
}

inline uint adv_extra_rand_bin(uint extra_seed, uint tc_lo, uint tc_hi,
                               uint leaf_id, uint inner_feat, uint upper_bound) {
  if (upper_bound <= 1u) return 0u;
  ulong tc = ((ulong)tc_hi << 32) | (ulong)tc_lo;
  ulong h = (ulong)extra_seed * 0x9e3779b97f4a7c15ul;
  h ^= tc * 0xbf58476d1ce4e5b9ul;
  h ^= (ulong)(leaf_id + 1u) * 0x94d049bb133111ebul;
  h ^= (ulong)(inner_feat + 1u) * 0xd6e8feb86659fd93ul;
  return (uint)(adv_splitmix64(h) % (ulong)upper_bound);
}

// ============================================================================
// 1. LOCAL IMPUTATION / RANDOM LOCAL IMPUTATION SPLIT FINDER (i32 histograms)
// ============================================================================
kernel void split_find_local_imputation_i32(
    device const int* hist_g [[buffer(0)]],
    device const int* hist_h [[buffer(1)]],
    device const uint* active_feats [[buffer(2)]],
    device const MetalFeatMeta* feat_metas [[buffer(3)]],
    device const MetalSplitLeafDesc* leaves [[buffer(4)]],
    device MetalSplitOut* out [[buffer(5)]],
    constant MetalLocalImpParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
  uint li = tgid / p.num_active;
  uint act_idx = tgid % p.num_active;
  if (li >= p.num_leaves) return;

  uint feat = active_feats[act_idx];
  MetalFeatMeta fm = feat_metas[feat];
  device MetalSplitOut* dst = out + (ulong)li * p.num_active + act_idx;

  if (fm.is_categorical != 0u) {
    return;
  }

  MetalSplitLeafDesc ld = leaves[li];
  uint hist_f = (p.compact_active != 0u) ? act_idx : feat;
  ulong base = ((ulong)ld.hist_slot * p.hist_stride + hist_f) * 256ul;

  threadgroup int tg_g[256];
  threadgroup int tg_h[256];
  long local_g = 0;
  long local_h = 0;
  for (uint k = 0u; k < 8u; ++k) {
    uint b = lane * 8u + k;
    int gv = (b < fm.num_bin) ? hist_g[base + b] : 0;
    int hv = (b < fm.num_bin) ? hist_h[base + b] : 0;
    tg_g[b] = gv;
    tg_h[b] = hv;
    local_g += (long)gv;
    local_h += (long)hv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Reduce totals across 32 lanes (using int2 via simd_sum on lo/hi or sequential in lane 0)
  // Since num_bin <= 256, lane 0 can compute exact totals & local imputation in < 256 ops,
  // and all 32 lanes evaluate thresholds in parallel!
  threadgroup long sh_tot_g;
  threadgroup long sh_tot_h;
  threadgroup long sh_mg;
  threadgroup long sh_mh;
  threadgroup float sh_imp_hi;
  threadgroup float sh_imp_lo;
  threadgroup float sh_obs_h_hi;
  threadgroup float sh_obs_h_lo;
  threadgroup int sh_mbin;
  threadgroup int sh_last_thr;
  threadgroup int sh_valid_feat;
  threadgroup int sh_rand_thr;
  threadgroup long sh_pref_g[256];
  threadgroup long sh_pref_h[256];

  dd inv_sg = {p.inv_scale_g_hi, p.inv_scale_g_lo};
  dd inv_sh = {p.inv_scale_h_hi, p.inv_scale_h_lo};
  const dd kEps = {1e-15f, 0.0f};

  if (lane == 0u) {
    long tg = 0;
    long th = 0;
    for (uint b = 0u; b < fm.num_bin; ++b) {
      tg += (long)tg_g[b];
      th += (long)tg_h[b];
    }
    sh_tot_g = tg;
    sh_tot_h = th;

    const bool has_missing = (fm.missing_mode != 2u);
    int mbin = -1;
    int last_thr = (int)fm.num_bin - 2;
    if (has_missing) {
      if (fm.num_bin <= 2u) {
        sh_valid_feat = 0;
      } else {
        mbin = (fm.missing_mode == 0u) ? (int)fm.default_bin : ((int)fm.num_bin - 1);
        last_thr = (fm.missing_mode == 1u || fm.missing_mode == 3u)
                       ? ((int)fm.num_bin - 3)
                       : ((int)fm.num_bin - 2);
        sh_valid_feat = (last_thr >= 0) ? 1 : 0;
      }
    } else {
      sh_valid_feat = (fm.num_bin >= 2u && last_thr >= 0) ? 1 : 0;
    }
    sh_mbin = mbin;
    sh_last_thr = last_thr;
    sh_mg = (mbin >= 0) ? (long)tg_g[mbin] : 0;
    sh_mh = (mbin >= 0) ? (long)tg_h[mbin] : 0;

    if (sh_valid_feat != 0) {
      if (has_missing) {
        dd obs_h = {0.0f, 0.0f};
        dd wsum = {0.0f, 0.0f};
        int first_obs = -1;
        int last_obs = -1;
        for (int b = 0; b < (int)fm.num_bin; ++b) {
          if (b == mbin) continue;
          dd hb = dd_mul(dd_from_long((long)tg_h[b]), inv_sh);
          if (dd_gt(hb, kEps)) {
            if (first_obs < 0) first_obs = b;
            last_obs = b;
          }
          obs_h = dd_add(obs_h, hb);
          wsum = dd_add(wsum, dd_mul(dd_make((float)b), hb));
        }
        if (!dd_gt(obs_h, kEps)) {
          sh_valid_feat = 0;
        } else {
          dd imp = {0.0f, 0.0f};
          if (p.is_random == 0u) {
            imp = dd_div(wsum, obs_h);
          } else {
            ulong node_sig = ((ulong)ld.num_data << 20) ^
                             ((ulong)(uint)(first_obs + 1) << 10) ^
                             (ulong)(uint)(last_obs + 1);
            ulong tree_id = ((ulong)p.imp_tree_id_hi << 32) | (ulong)p.imp_tree_id_lo;
            ulong x = ((ulong)p.missing_imputation_seed << 32) ^
                      (tree_id * 0x9e3779b97f4a7c15ul) ^
                      (node_sig * 0x517cc1b727220a95ul) ^
                      (ulong)fm.real_feat;
            x = adv_splitmix64(x);
            ulong u53 = (x >> 11) & ((1ul << 53) - 1ul);
            // 2^-53 is exact in IEEE-754 float32
            dd u_dd = dd_mul(dd_from_long((long)u53), dd_make(1.1102230246251565e-16f));
            dd target = dd_mul(u_dd, obs_h);
            dd cdf = {0.0f, 0.0f};
            int chosen = (mbin == 0) ? 1 : 0;
            for (int b = 0; b < (int)fm.num_bin; ++b) {
              if (b == mbin) continue;
              cdf = dd_add(cdf, dd_mul(dd_from_long((long)tg_h[b]), inv_sh));
              chosen = b;
              if (dd_ge(cdf, target)) break;
            }
            imp = dd_make((float)chosen);
          }
          sh_imp_hi = imp.hi;
          sh_imp_lo = imp.lo;
          sh_obs_h_hi = obs_h.hi;
          sh_obs_h_lo = obs_h.lo;
        }
      } else {
        sh_imp_hi = 0.0f;
        sh_imp_lo = 0.0f;
        dd oh = dd_mul(dd_from_long(th), inv_sh);
        sh_obs_h_hi = oh.hi;
        sh_obs_h_lo = oh.lo;
      }

      if (sh_valid_feat != 0) {
        long rg = 0;
        long rh = 0;
        for (int t = 0; t <= last_thr; ++t) {
          if (t != mbin) {
            rg += (long)tg_g[t];
            rh += (long)tg_h[t];
          }
          sh_pref_g[t] = rg;
          sh_pref_h[t] = rh;
        }
        sh_rand_thr = -1;
        if (p.use_extra_trees != 0u) {
          uint ub = (uint)(last_thr + 1);
          sh_rand_thr = (int)adv_extra_rand_bin(p.extra_seed, p.tree_ctr_lo, p.tree_ctr_hi,
                                                ld.leaf_id, fm.inner_feat, ub);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sh_valid_feat == 0) {
    if (lane == 0u) {
      dst->gain_hi = -1e30f;
      dst->gain_lo = 0.0f;
      dst->bin_and_flag = 0u;
      dst->left_count = 0u;
      dst->left_g = 0;
      dst->left_h = 0;
      dst->tot_g = sh_tot_g;
      dst->tot_h = sh_tot_h;
    }
    return;
  }

  const bool has_missing = (fm.missing_mode != 2u);
  const dd tot_g = dd_mul(dd_from_long(sh_tot_g), inv_sg);
  const dd tot_h_raw = dd_mul(dd_from_long(sh_tot_h), inv_sh);
  const dd tot_h = dd_add(tot_h_raw, dd_make(2e-15f));
  const dd parent_out = {ld.parent_out_hi, ld.parent_out_lo};
  const dd min_out = {ld.min_out_hi, ld.min_out_lo};
  const dd max_out = {ld.max_out_hi, ld.max_out_lo};
  const dd obs_h = {sh_obs_h_hi, sh_obs_h_lo};
  const dd imp_bin = {sh_imp_hi, sh_imp_lo};
  const dd cnt_factor = dd_div(dd_make((float)ld.num_data), tot_h);
  const dd par_out_eval = dd_leaf_output(tot_g, tot_h, p.lambda_l1, p.lambda_l2,
                                         p.max_delta_step, p.path_smooth, ld.num_data, parent_out);
  const dd par_gain = dd_leaf_gain_given_output(tot_g, tot_h, p.lambda_l1, p.lambda_l2, par_out_eval);
  const dd min_gain_shift = dd_add(par_gain, dd_make(p.min_gain_to_split));
  const dd min_hess_dd = dd_make(p.min_sum_hessian);

  dd best_gain = min_gain_shift;
  int best_thr = -1;
  uint best_def_left = 1u;
  uint best_lc = 0u;
  long best_lg_i = 0;
  long best_lh_i = 0;

  const int last_thr = sh_last_thr;
  for (int t = (int)lane; t <= last_thr; t += 32) {
    if (sh_rand_thr >= 0 && t != sh_rand_thr) continue;

    long obs_lg_i = sh_pref_g[t];
    long obs_lh_i = sh_pref_h[t];
    dd obs_lh = dd_mul(dd_from_long(obs_lh_i), inv_sh);
    dd obs_rh = dd_sub(obs_h, obs_lh);
    if (has_missing) {
      if (!dd_gt(obs_lh, kEps) || !dd_gt(obs_rh, kEps)) continue;
    }

    bool go_left = has_missing ? dd_ge(dd_make((float)t), imp_bin) : true;
    long lg_i = (has_missing && go_left) ? (obs_lg_i + sh_mg) : obs_lg_i;
    long lh_i = (has_missing && go_left) ? (obs_lh_i + sh_mh) : obs_lh_i;

    dd lg = dd_mul(dd_from_long(lg_i), inv_sg);
    dd lh = dd_add(dd_mul(dd_from_long(lh_i), inv_sh), kEps);
    dd rg = dd_sub(tot_g, lg);
    dd rh = dd_sub(tot_h, lh);

    dd lc_f = dd_mul(lh, cnt_factor);
    int lc_int = (lc_f.hi >= 0.0f) ? (int)(lc_f.hi + lc_f.lo + 0.5f) : 0;
    uint lc = (lc_int < 0) ? 0u : ((uint)lc_int > ld.num_data ? ld.num_data : (uint)lc_int);
    uint rc = ld.num_data - lc;
    if (lc < p.min_data_in_leaf || rc < p.min_data_in_leaf ||
        dd_gt(min_hess_dd, lh) || dd_gt(min_hess_dd, rh)) {
      continue;
    }

    dd lout = dd_leaf_output(lg, lh, p.lambda_l1, p.lambda_l2,
                             p.max_delta_step, p.path_smooth, lc, parent_out);
    dd rout = dd_leaf_output(rg, rh, p.lambda_l1, p.lambda_l2,
                             p.max_delta_step, p.path_smooth, rc, parent_out);
    if (p.use_monotone != 0u) {
      if (dd_gt(min_out, max_out)) continue;
      if (dd_gt(min_out, lout)) lout = min_out;
      if (dd_gt(lout, max_out)) lout = max_out;
      if (dd_gt(min_out, rout)) rout = min_out;
      if (dd_gt(rout, max_out)) rout = max_out;
      if ((fm.monotone_type > 0 && dd_gt(lout, rout)) ||
          (fm.monotone_type < 0 && dd_gt(rout, lout))) {
        continue;
      }
    }

    dd gain = dd_add(dd_leaf_gain_given_output(lg, lh, p.lambda_l1, p.lambda_l2, lout),
                     dd_leaf_gain_given_output(rg, rh, p.lambda_l1, p.lambda_l2, rout));
    if (dd_gt(gain, best_gain) || (best_thr >= 0 && dd_eq(gain, best_gain) && t < best_thr)) {
      best_gain = gain;
      best_thr = t;
      best_def_left = go_left ? 1u : 0u;
      best_lc = lc;
      best_lg_i = lg_i;
      best_lh_i = lh_i;
    }
  }

  // Reduce best across 32 lanes via threadgroup scratch
  threadgroup float r_ghi[32];
  threadgroup float r_glo[32];
  threadgroup int r_thr[32];
  threadgroup uint r_dl[32];
  threadgroup uint r_lc[32];
  threadgroup long r_lg[32];
  threadgroup long r_lh[32];

  r_ghi[lane] = best_gain.hi;
  r_glo[lane] = best_gain.lo;
  r_thr[lane] = best_thr;
  r_dl[lane] = best_def_left;
  r_lc[lane] = best_lc;
  r_lg[lane] = best_lg_i;
  r_lh[lane] = best_lh_i;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (lane == 0u) {
    dd wg = min_gain_shift;
    int wt = -1;
    uint wdl = 1u;
    uint wlc = 0u;
    long wlg = 0;
    long wlh = 0;
    for (uint s = 0u; s < 32u; ++s) {
      int st = r_thr[s];
      if (st < 0) continue;
      dd sg = {r_ghi[s], r_glo[s]};
      if (dd_gt(sg, wg) || (wt >= 0 && dd_eq(sg, wg) && st < wt)) {
        wg = sg;
        wt = st;
        wdl = r_dl[s];
        wlc = r_lc[s];
        wlg = r_lg[s];
        wlh = r_lh[s];
      }
    }
    if (wt >= 0) {
      dd net = dd_mul(dd_sub(wg, min_gain_shift), dd_make(fm.penalty));
      dst->gain_hi = net.hi;
      dst->gain_lo = net.lo;
      dst->bin_and_flag = ((uint)wt & 0xFFFFu) | (wdl << 16) | (1u << 17);
      dst->left_count = wlc;
      dst->left_g = wlg;
      dst->left_h = wlh;
      dst->tot_g = sh_tot_g;
      dst->tot_h = sh_tot_h;
    } else {
      dst->gain_hi = -1e30f;
      dst->gain_lo = 0.0f;
      dst->bin_and_flag = 0u;
      dst->left_count = 0u;
      dst->left_g = 0;
      dst->left_h = 0;
      dst->tot_g = sh_tot_g;
      dst->tot_h = sh_tot_h;
    }
  }
}

// ============================================================================
// 2. ERA-SPLIT GPU PER-ERA HISTOGRAMS + SIBLING SUBTRACTION
// ============================================================================
kernel void era_hist_build_leaf_tg_i32(
    device const uchar* col_bins [[buffer(0)]],
    device const int2* gh_buf [[buffer(1)]],
    device const uchar* era_buckets [[buffer(2)]],
    device const int* data_indices [[buffer(3)]],
    device const uint* active_feats [[buffer(4)]],
    device atomic_int* out_g [[buffer(5)]],
    device atomic_int* out_h [[buffer(6)]],
    device atomic_uint* out_c [[buffer(7)]],
    constant MetalEraHistParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup atomic_int tg_g[2048];
  threadgroup atomic_int tg_h[2048];
  threadgroup atomic_uint tg_c[2048];

  uint cells = p.bin_stride * p.num_buckets;
  for (uint c = tid; c < cells; c += tg_size) {
    atomic_store_explicit(&tg_g[c], 0, memory_order_relaxed);
    atomic_store_explicit(&tg_h[c], 0, memory_order_relaxed);
    atomic_store_explicit(&tg_c[c], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint act_idx = tgid / p.blocks_per_feat;
  uint blk = tgid % p.blocks_per_feat;
  if (act_idx >= p.num_active) return;

  uint feat = active_feats[act_idx];
  uint start = (uint)(((ulong)blk * p.count) / p.blocks_per_feat);
  uint end = (uint)(((ulong)(blk + 1u) * p.count) / p.blocks_per_feat);
  device const uchar* col = col_bins + (ulong)feat * p.N_pad;
  const bool iota = (p.implicit_iota != 0u);
  const bool ch = (p.const_hess != 0u);

  for (uint i = start + tid; i < end; i += tg_size) {
    uint row = iota ? (p.begin + i) : (uint)data_indices[p.begin + i];
    uint b = (uint)col[row];
    uint e = (uint)era_buckets[row];
    uint cell = b * p.num_buckets + e;
    int2 gh = gh_buf[row];
    atomic_fetch_add_explicit(&tg_g[cell], gh.x, memory_order_relaxed);
    atomic_fetch_add_explicit(&tg_h[cell], ch ? 1 : gh.y, memory_order_relaxed);
    atomic_fetch_add_explicit(&tg_c[cell], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  ulong dst_base = ((ulong)p.dst_slot * p.num_active + act_idx) * (ulong)cells;
  for (uint c = tid; c < cells; c += tg_size) {
    uint cnt = atomic_load_explicit(&tg_c[c], memory_order_relaxed);
    if (cnt != 0u) {
      int gv = atomic_load_explicit(&tg_g[c], memory_order_relaxed);
      int hv = atomic_load_explicit(&tg_h[c], memory_order_relaxed);
      atomic_fetch_add_explicit(&out_g[dst_base + c], gv, memory_order_relaxed);
      atomic_fetch_add_explicit(&out_h[dst_base + c], hv, memory_order_relaxed);
      atomic_fetch_add_explicit(&out_c[dst_base + c], cnt, memory_order_relaxed);
    }
  }
}

kernel void era_hist_build_leaf_global_i32(
    device const uchar* col_bins [[buffer(0)]],
    device const int2* gh_buf [[buffer(1)]],
    device const uchar* era_buckets [[buffer(2)]],
    device const int* data_indices [[buffer(3)]],
    device const uint* active_feats [[buffer(4)]],
    device atomic_int* out_g [[buffer(5)]],
    device atomic_int* out_h [[buffer(6)]],
    device atomic_uint* out_c [[buffer(7)]],
    constant MetalEraHistParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  uint act_idx = tgid / p.blocks_per_feat;
  uint blk = tgid % p.blocks_per_feat;
  if (act_idx >= p.num_active) return;

  uint feat = active_feats[act_idx];
  uint cells = p.bin_stride * p.num_buckets;
  ulong dst_base = ((ulong)p.dst_slot * p.num_active + act_idx) * (ulong)cells;
  uint start = (uint)(((ulong)blk * p.count) / p.blocks_per_feat);
  uint end = (uint)(((ulong)(blk + 1u) * p.count) / p.blocks_per_feat);
  device const uchar* col = col_bins + (ulong)feat * p.N_pad;
  const bool iota = (p.implicit_iota != 0u);
  const bool ch = (p.const_hess != 0u);

  for (uint i = start + tid; i < end; i += tg_size) {
    uint row = iota ? (p.begin + i) : (uint)data_indices[p.begin + i];
    uint b = (uint)col[row];
    uint e = (uint)era_buckets[row];
    ulong cell = dst_base + (ulong)(b * p.num_buckets + e);
    int2 gh = gh_buf[row];
    atomic_fetch_add_explicit(&out_g[cell], gh.x, memory_order_relaxed);
    atomic_fetch_add_explicit(&out_h[cell], ch ? 1 : gh.y, memory_order_relaxed);
    atomic_fetch_add_explicit(&out_c[cell], 1u, memory_order_relaxed);
  }
}

kernel void era_hist_sub_i32(
    device int* hist_g [[buffer(0)]],
    device int* hist_h [[buffer(1)]],
    device uint* hist_c [[buffer(2)]],
    constant MetalEraSubParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= p.total_cells) return;
  ulong p_idx = (ulong)p.parent_slot * (ulong)p.total_cells + gid;
  ulong s_idx = (ulong)p.smaller_slot * (ulong)p.total_cells + gid;
  hist_g[p_idx] -= hist_g[s_idx];
  hist_h[p_idx] -= hist_h[s_idx];
  hist_c[p_idx] -= hist_c[s_idx];
}

// ============================================================================
// 3. SPARSE OBLIQUE GPU PROJECTION MINMAX + 128-BIN HISTOGRAMS
// ============================================================================
inline uint float_to_ordered_uint(float f) {
  uint u = as_type<uint>(f);
  return ((u & 0x80000000u) != 0u) ? (~u) : (u ^ 0x80000000u);
}

kernel void oblique_proj_minmax(
    device const float* raw_cols [[buffer(0)]],
    device const int* data_indices [[buffer(1)]],
    device const uint* proj_offsets [[buffer(2)]],
    device const uint* proj_lens [[buffer(3)]],
    device const uint* term_cols [[buffer(4)]],
    device const float* term_wts [[buffer(5)]],
    device const float* term_centers [[buffer(6)]],
    device float* out_zmin [[buffer(7)]],
    device float* out_zmax [[buffer(8)]],
    device uint* out_nonfinite [[buffer(9)]],
    constant MetalObliqueMinMaxParams& p [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  if (tgid >= p.num_projs) return;
  uint off = proj_offsets[tgid];
  uint k = proj_lens[tgid];
  const bool iota = (p.implicit_iota != 0u);

  float lmin = INFINITY;
  float lmax = -INFINITY;
  uint nonfin = 0u;

  for (uint i = tid; i < p.count; i += tg_size) {
    uint row = iota ? (p.begin + i) : (uint)data_indices[p.begin + i];
    float z = 0.0f;
    for (uint j = 0u; j < k; ++j) {
      uint col = term_cols[off + j];
      float v = raw_cols[(ulong)col * p.N_pad + row];
      if (isnan(v)) v = term_centers[off + j];
      z = fma(term_wts[off + j], v, z);
    }
    if (!isfinite(z)) {
      nonfin = 1u;
    } else {
      lmin = min(lmin, z);
      lmax = max(lmax, z);
    }
  }

  threadgroup float tg_min[256];
  threadgroup float tg_max[256];
  threadgroup uint tg_nf[256];
  tg_min[tid] = lmin;
  tg_max[tid] = lmax;
  tg_nf[tid] = nonfin;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint stride = tg_size >> 1; stride > 0u; stride >>= 1) {
    if (tid < stride) {
      tg_min[tid] = min(tg_min[tid], tg_min[tid + stride]);
      tg_max[tid] = max(tg_max[tid], tg_max[tid + stride]);
      tg_nf[tid] |= tg_nf[tid + stride];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    out_zmin[tgid] = tg_min[0];
    out_zmax[tgid] = tg_max[0];
    out_nonfinite[tgid] = tg_nf[0];
  }
}

kernel void oblique_proj_hist128(
    device const float* raw_cols [[buffer(0)]],
    device const int2* gh_buf [[buffer(1)]],
    device const int* data_indices [[buffer(2)]],
    device const uint* proj_offsets [[buffer(3)]],
    device const uint* proj_lens [[buffer(4)]],
    device const uint* term_cols [[buffer(5)]],
    device const float* term_wts [[buffer(6)]],
    device const float* term_centers [[buffer(7)]],
    device const float* zmin_buf [[buffer(8)]],
    device const float* zmax_buf [[buffer(9)]],
    device const uint* nonfinite_buf [[buffer(10)]],
    device atomic_int* out_g [[buffer(11)]],
    device atomic_int* out_h [[buffer(12)]],
    device atomic_uint* out_c [[buffer(13)]],
    device atomic_uint* out_bmin [[buffer(14)]],
    device atomic_uint* out_bmax [[buffer(15)]],
    constant MetalObliqueHistParams& p [[buffer(16)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  uint proj = tgid / p.blocks_per_proj;
  uint blk = tgid % p.blocks_per_proj;
  if (proj >= p.num_projs) return;
  if (nonfinite_buf[proj] != 0u) return;

  float zmin = zmin_buf[proj];
  float zmax = zmax_buf[proj];
  float span = zmax - zmin;
  if (!isfinite(span) || !(span > 0.0f)) return;
  float inv_span = 127.0f / span;
  if (!isfinite(inv_span)) return;

  threadgroup atomic_int tg_g[128];
  threadgroup atomic_int tg_h[128];
  threadgroup atomic_uint tg_c[128];
  threadgroup atomic_uint tg_bmin[128];
  threadgroup atomic_uint tg_bmax[128];
  if (tid < 128u) {
    atomic_store_explicit(&tg_g[tid], 0, memory_order_relaxed);
    atomic_store_explicit(&tg_h[tid], 0, memory_order_relaxed);
    atomic_store_explicit(&tg_c[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_bmin[tid], 0xFFFFFFFFu, memory_order_relaxed);
    atomic_store_explicit(&tg_bmax[tid], 0x00000000u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint off = proj_offsets[proj];
  uint k = proj_lens[proj];
  uint start = (uint)(((ulong)blk * p.count) / p.blocks_per_proj);
  uint end = (uint)(((ulong)(blk + 1u) * p.count) / p.blocks_per_proj);
  const bool iota = (p.implicit_iota != 0u);
  const bool ch = (p.const_hess != 0u);

  for (uint i = start + tid; i < end; i += tg_size) {
    uint row = iota ? (p.begin + i) : (uint)data_indices[p.begin + i];
    float z = 0.0f;
    for (uint j = 0u; j < k; ++j) {
      uint col = term_cols[off + j];
      float v = raw_cols[(ulong)col * p.N_pad + row];
      if (isnan(v)) v = term_centers[off + j];
      z = fma(term_wts[off + j], v, z);
    }
    int bi = (int)((z - zmin) * inv_span);
    uint b = (uint)clamp(bi, 0, 127);
    int2 gh = gh_buf[row];
    uint oz = float_to_ordered_uint(z);
    atomic_fetch_add_explicit(&tg_g[b], gh.x, memory_order_relaxed);
    atomic_fetch_add_explicit(&tg_h[b], ch ? 1 : gh.y, memory_order_relaxed);
    atomic_fetch_add_explicit(&tg_c[b], 1u, memory_order_relaxed);
    atomic_fetch_min_explicit(&tg_bmin[b], oz, memory_order_relaxed);
    atomic_fetch_max_explicit(&tg_bmax[b], oz, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < 128u) {
    uint cnt = atomic_load_explicit(&tg_c[tid], memory_order_relaxed);
    if (cnt != 0u) {
      ulong dst = (ulong)proj * 128ul + tid;
      atomic_fetch_add_explicit(&out_g[dst], atomic_load_explicit(&tg_g[tid], memory_order_relaxed), memory_order_relaxed);
      atomic_fetch_add_explicit(&out_h[dst], atomic_load_explicit(&tg_h[tid], memory_order_relaxed), memory_order_relaxed);
      atomic_fetch_add_explicit(&out_c[dst], cnt, memory_order_relaxed);
      atomic_fetch_min_explicit(&out_bmin[dst], atomic_load_explicit(&tg_bmin[tid], memory_order_relaxed), memory_order_relaxed);
      atomic_fetch_max_explicit(&out_bmax[dst], atomic_load_explicit(&tg_bmax[tid], memory_order_relaxed), memory_order_relaxed);
    }
  }
}
)MSL";
}

struct MetalAdvancedModes::Impl {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  bool pipelines_ready = false;

  id<MTLComputePipelineState> pso_local_imp_i32 = nil;
  id<MTLComputePipelineState> pso_era_hist_tg_i32 = nil;
  id<MTLComputePipelineState> pso_era_hist_global_i32 = nil;
  id<MTLComputePipelineState> pso_era_sub_i32 = nil;
  id<MTLComputePipelineState> pso_oblique_minmax = nil;
  id<MTLComputePipelineState> pso_oblique_hist128 = nil;

  // Era-split cached buffers
  const Dataset* era_cached_ds = nullptr;
  int era_cached_num_buckets = 0;
  std::vector<uint8_t> era_bucket_host;
  id<MTLBuffer> era_bucket_buf = nil;
  id<MTLBuffer> era_gh_buf = nil;
  id<MTLBuffer> era_active_feats_buf = nil;
  id<MTLBuffer> era_hist_g_buf = nil;
  id<MTLBuffer> era_hist_h_buf = nil;
  id<MTLBuffer> era_hist_c_buf = nil;

  // Sparse-oblique cached buffers
  struct ObColMeta {
    int inner_feature = -1;
    int real_feature = -1;
    double center = 0.0;
    double scale = 1.0;
    double gpu_center = 0.0;
    double gpu_span = 0.0;
    bool needs_f64 = false;
    const double* raw_col_d = nullptr;
    const float* raw_col_f = nullptr;
    inline double ValueAt(data_size_t row) const {
      return (raw_col_d != nullptr) ? raw_col_d[row] : static_cast<double>(raw_col_f[row]);
    }
  };
  const Dataset* ob_cached_ds = nullptr;
  std::string ob_cached_norm;
  uint32_t ob_n_pad = 0;
  std::vector<ObColMeta> ob_all_cols;
  std::vector<int> ob_inner_to_col;
  id<MTLBuffer> ob_raw_f32_buf = nil;
  id<MTLBuffer> ob_gh_buf = nil;
  id<MTLBuffer> ob_proj_offsets_buf = nil;
  id<MTLBuffer> ob_proj_lens_buf = nil;
  id<MTLBuffer> ob_term_cols_buf = nil;
  id<MTLBuffer> ob_term_wts_buf = nil;
  id<MTLBuffer> ob_term_centers_buf = nil;
  id<MTLBuffer> ob_zmin_buf = nil;
  id<MTLBuffer> ob_zmax_buf = nil;
  id<MTLBuffer> ob_nonfin_buf = nil;
  id<MTLBuffer> ob_hist_g_buf = nil;
  id<MTLBuffer> ob_hist_h_buf = nil;
  id<MTLBuffer> ob_hist_c_buf = nil;
  id<MTLBuffer> ob_hist_bmin_buf = nil;
  id<MTLBuffer> ob_hist_bmax_buf = nil;

  // Linear-tree state
  bool linear_initialized = false;
  std::vector<int8_t> linear_contains_nan;
  bool linear_any_nan = false;

  void EnsurePipelines() {
    if (pipelines_ready) return;
    auto& ctx = MetalContext::Instance();
    if (!ctx.IsAvailable()) {
      Log::Fatal("MetalAdvancedModes requested, but no Metal device is available.");
    }
    dev = (__bridge id<MTLDevice>)ctx.device();
    queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    const char* src = GetAdvancedModesMetalSource();
    auto get_pso = [&](const char* name) {
      return (__bridge id<MTLComputePipelineState>)ctx.GetOrCreatePipeline(kMetalAdvLibKey, src, name);
    };
    pso_local_imp_i32 = get_pso("split_find_local_imputation_i32");
    pso_era_hist_tg_i32 = get_pso("era_hist_build_leaf_tg_i32");
    pso_era_hist_global_i32 = get_pso("era_hist_build_leaf_global_i32");
    pso_era_sub_i32 = get_pso("era_hist_sub_i32");
    pso_oblique_minmax = get_pso("oblique_proj_minmax");
    pso_oblique_hist128 = get_pso("oblique_proj_hist128");
    pipelines_ready = true;
  }
};

MetalAdvancedModes::MetalAdvancedModes() : impl_(new Impl()) {}
MetalAdvancedModes::~MetalAdvancedModes() = default;

void MetalAdvancedModes::ResetDataset() {
  impl_->era_cached_ds = nullptr;
  impl_->era_cached_num_buckets = 0;
  impl_->era_bucket_host.clear();
  impl_->ob_cached_ds = nullptr;
  impl_->ob_cached_norm.clear();
  impl_->ob_all_cols.clear();
  impl_->ob_inner_to_col.clear();
  impl_->linear_initialized = false;
  impl_->linear_contains_nan.clear();
  impl_->linear_any_nan = false;
}

void MetalAdvancedModes::InitLinearTree(const Dataset* train_data) {
  if (!train_data->has_raw()) {
    Log::Fatal("linear_tree=true needs a Dataset constructed with linear_tree=true (it keeps the raw feature "
               "values the linear models are fit on)");
  }
  const int nf = train_data->num_features();
  const data_size_t num_data = train_data->num_data();
  impl_->linear_contains_nan.assign(static_cast<size_t>(nf), 0);
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int feat = 0; feat < nf; ++feat) {
    auto* bm = train_data->FeatureBinMapper(feat);
    if (bm != nullptr && bm->bin_type() == BinType::NumericalBin) {
      const float* feat_ptr = train_data->raw_index(feat);
      for (data_size_t i = 0; i < num_data; ++i) {
        if (!std::isfinite(feat_ptr[i])) {
          impl_->linear_contains_nan[static_cast<size_t>(feat)] = 1;
          break;
        }
      }
    }
  }
  impl_->linear_any_nan = false;
  for (int feat = 0; feat < nf; ++feat) {
    if (impl_->linear_contains_nan[static_cast<size_t>(feat)]) {
      impl_->linear_any_nan = true;
      break;
    }
  }
  impl_->linear_initialized = true;
}

void MetalAdvancedModes::FitLinearLeaves(Tree* tree,
                                         const Dataset* train_data,
                                         const Config* config,
                                         bool is_refit,
                                         const score_t* gradients,
                                         const score_t* hessians,
                                         bool is_first_tree,
                                         const data_size_t* indices,
                                         const std::vector<data_size_t>& leaf_begin,
                                         const std::vector<data_size_t>& leaf_count) const {
  if (!impl_->linear_initialized) {
    const_cast<MetalAdvancedModes*>(this)->InitLinearTree(train_data);
  }
  tree->SetIsLinear(true);
  const int num_leaves = tree->num_leaves();
  if (is_first_tree) {
    for (int leaf_num = 0; leaf_num < num_leaves; ++leaf_num) {
      tree->SetLeafConst(leaf_num, tree->LeafOutput(leaf_num));
    }
    return;
  }

  bool has_nan = false;
  if (impl_->linear_any_nan) {
    for (int i = 0; i < num_leaves - 1; ++i) {
      const int inner_f = is_refit ? train_data->InnerFeatureIndex(tree->split_feature(i))
                                   : tree->split_feature_inner(i);
      if (inner_f >= 0 && inner_f < static_cast<int>(impl_->linear_contains_nan.size()) &&
          impl_->linear_contains_nan[static_cast<size_t>(inner_f)]) {
        has_nan = true;
        break;
      }
    }
  }

  std::vector<std::vector<int>> leaf_features(static_cast<size_t>(num_leaves));
  std::vector<std::vector<int>> leaf_old_coeff_idx(static_cast<size_t>(num_leaves));
  std::vector<std::vector<const float*>> leaf_raw_ptrs(static_cast<size_t>(num_leaves));

  std::vector<int> raw_features;
  for (int i = 0; i < num_leaves; ++i) {
    raw_features = is_refit ? tree->LeafFeatures(i) : tree->branch_features(i);
    std::sort(raw_features.begin(), raw_features.end());
    raw_features.erase(std::unique(raw_features.begin(), raw_features.end()), raw_features.end());

    auto& num_feats = leaf_features[static_cast<size_t>(i)];
    auto& raw_ptrs = leaf_raw_ptrs[static_cast<size_t>(i)];
    for (size_t j = 0; j < raw_features.size(); ++j) {
      const int feat = train_data->InnerFeatureIndex(raw_features[j]);
      if (feat < 0) continue;
      if (train_data->FeatureBinMapper(feat)->bin_type() == BinType::NumericalBin) {
        num_feats.push_back(feat);
        if (is_refit) {
          leaf_old_coeff_idx[static_cast<size_t>(i)].push_back(static_cast<int>(j));
        }
        raw_ptrs.push_back(train_data->raw_index(feat));
      }
    }
  }

  const double shrinkage = tree->shrinkage();
  const double decay_rate = config->refit_decay_rate;
  const double linear_lambda = config->linear_lambda;
  const std::vector<int> empty_old_idx;
  const int nthreads = std::max(1, OMP_NUM_THREADS());

  // Leaf-level parallel normal equation accumulation directly over contiguous leaf index slices:
  // each leaf sums its rows in exact index order (100% thread-count-independent & deterministic!).
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (num_leaves > 1 && nthreads > 1)
  for (int leaf_num = 0; leaf_num < num_leaves; ++leaf_num) {
    OMP_LOOP_EX_BEGIN();
    const int num_feat = static_cast<int>(leaf_features[static_cast<size_t>(leaf_num)].size());
    const data_size_t cnt = leaf_count[static_cast<size_t>(leaf_num)];
    const data_size_t* leaf_rows = indices + leaf_begin[static_cast<size_t>(leaf_num)];
    const float* const* feat_ptrs = leaf_raw_ptrs[static_cast<size_t>(leaf_num)].data();

    const size_t dim = static_cast<size_t>(num_feat) + 1;
    const size_t xthx_size = dim * (dim + 1) / 2;
    std::vector<double> xtg(dim, 0.0);
    std::vector<double> xthx(xthx_size, 0.0);
    std::vector<double> curr_row(dim, 0.0);
    int total_nonzero = has_nan ? 0 : static_cast<int>(cnt);

    auto run_loop = [&](auto has_nan_tag) {
      constexpr bool kNan = decltype(has_nan_tag)::value;
      for (data_size_t j = 0; j < cnt; ++j) {
        const data_size_t r = leaf_rows[j];
        const double g_d = static_cast<double>(static_cast<float>(gradients[r]));
        const double h_d = (hessians != nullptr) ? static_cast<double>(static_cast<float>(hessians[r])) : 1.0;
        switch (num_feat) {
          case 0: AccumulateLinearRowFixed<0, kNan>(r, feat_ptrs, g_d, h_d, xtg.data(), xthx.data(), &total_nonzero); continue;
          case 1: AccumulateLinearRowFixed<1, kNan>(r, feat_ptrs, g_d, h_d, xtg.data(), xthx.data(), &total_nonzero); continue;
          case 2: AccumulateLinearRowFixed<2, kNan>(r, feat_ptrs, g_d, h_d, xtg.data(), xthx.data(), &total_nonzero); continue;
          case 3: AccumulateLinearRowFixed<3, kNan>(r, feat_ptrs, g_d, h_d, xtg.data(), xthx.data(), &total_nonzero); continue;
          case 4: AccumulateLinearRowFixed<4, kNan>(r, feat_ptrs, g_d, h_d, xtg.data(), xthx.data(), &total_nonzero); continue;
          case 5: AccumulateLinearRowFixed<5, kNan>(r, feat_ptrs, g_d, h_d, xtg.data(), xthx.data(), &total_nonzero); continue;
          case 6: AccumulateLinearRowFixed<6, kNan>(r, feat_ptrs, g_d, h_d, xtg.data(), xthx.data(), &total_nonzero); continue;
          case 7: AccumulateLinearRowFixed<7, kNan>(r, feat_ptrs, g_d, h_d, xtg.data(), xthx.data(), &total_nonzero); continue;
          case 8: AccumulateLinearRowFixed<8, kNan>(r, feat_ptrs, g_d, h_d, xtg.data(), xthx.data(), &total_nonzero); continue;
          case 9: AccumulateLinearRowFixed<9, kNan>(r, feat_ptrs, g_d, h_d, xtg.data(), xthx.data(), &total_nonzero); continue;
          case 10: AccumulateLinearRowFixed<10, kNan>(r, feat_ptrs, g_d, h_d, xtg.data(), xthx.data(), &total_nonzero); continue;
          default: break;
        }
        if constexpr (kNan) {
          bool ok = true;
          for (int f = 0; f < num_feat; ++f) {
            const float val = feat_ptrs[f][r];
            if (!std::isfinite(val)) {
              ok = false;
              break;
            }
            curr_row[static_cast<size_t>(f)] = static_cast<double>(val);
          }
          if (!ok) continue;
          if (num_feat > 0) ++total_nonzero;
        } else {
          for (int f = 0; f < num_feat; ++f) {
            curr_row[static_cast<size_t>(f)] = static_cast<double>(feat_ptrs[f][r]);
          }
        }
        curr_row[static_cast<size_t>(num_feat)] = 1.0;
        AccumulateLinearRowDynamic(num_feat + 1, g_d, h_d, curr_row.data(), xtg.data(), xthx.data());
      }
    };

    if (has_nan) {
      run_loop(std::true_type{});
    } else {
      run_loop(std::false_type{});
    }

    if (total_nonzero < num_feat + 1) {
      if (is_refit) {
        const double old_const = tree->LeafConst(leaf_num);
        tree->SetLeafConst(
            leaf_num, decay_rate * old_const + (1.0 - decay_rate) * tree->LeafOutput(leaf_num) * shrinkage);
        tree->SetLeafCoeffs(leaf_num, std::vector<double>(static_cast<size_t>(num_feat), 0.0));
        tree->SetLeafFeaturesInner(leaf_num, leaf_features[static_cast<size_t>(leaf_num)]);
      } else {
        tree->SetLeafConst(leaf_num, tree->LeafOutput(leaf_num));
      }
    } else {
      LinearLeafSolver::SolveAndStore(
          tree, leaf_num, num_feat, xthx.data(), xtg.data(),
          leaf_features[static_cast<size_t>(leaf_num)], train_data, linear_lambda,
          is_refit, decay_rate, shrinkage,
          is_refit ? leaf_old_coeff_idx[static_cast<size_t>(leaf_num)] : empty_old_idx);
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

void MetalAdvancedModes::AddLinearPredictionToScore(const Tree* tree,
                                                    const Dataset* train_data,
                                                    const data_size_t* indices,
                                                    const std::vector<data_size_t>& leaf_begin,
                                                    const std::vector<data_size_t>& leaf_count,
                                                    double* out_score) const {
  const int num_leaves = tree->num_leaves();
  bool has_nan = false;
  if (impl_->linear_any_nan) {
    for (int i = 0; i < num_leaves - 1; ++i) {
      const int inner_f = train_data->InnerFeatureIndex(tree->split_feature(i));
      if (inner_f >= 0 && inner_f < static_cast<int>(impl_->linear_contains_nan.size()) &&
          impl_->linear_contains_nan[static_cast<size_t>(inner_f)]) {
        has_nan = true;
        break;
      }
    }
  }

  const int nthreads = std::max(1, OMP_NUM_THREADS());
  #pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (num_leaves > 1 && nthreads > 1)
  for (int leaf_num = 0; leaf_num < num_leaves; ++leaf_num) {
    const data_size_t cnt = leaf_count[static_cast<size_t>(leaf_num)];
    if (cnt <= 0) continue;
    const data_size_t* rows = indices + leaf_begin[static_cast<size_t>(leaf_num)];
    const double leaf_const = tree->LeafConst(leaf_num);
    const double leaf_output = tree->LeafOutput(leaf_num);
    const auto& coeffs = tree->LeafCoeffs(leaf_num);
    const auto& feats = tree->LeafFeaturesInner(leaf_num);
    const int num_feat = static_cast<int>(feats.size());
    if (num_feat == 0) {
      for (data_size_t j = 0; j < cnt; ++j) {
        out_score[rows[j]] += leaf_const;
      }
      continue;
    }
    std::vector<const float*> fptrs(static_cast<size_t>(num_feat));
    for (int f = 0; f < num_feat; ++f) {
      fptrs[static_cast<size_t>(f)] = train_data->raw_index(feats[static_cast<size_t>(f)]);
    }
    if (has_nan) {
      for (data_size_t j = 0; j < cnt; ++j) {
        const data_size_t r = rows[j];
        double out = leaf_const;
        bool nan_found = false;
        for (int f = 0; f < num_feat; ++f) {
          const float v = fptrs[static_cast<size_t>(f)][r];
          if (!std::isfinite(v)) {
            nan_found = true;
            break;
          }
          out += coeffs[static_cast<size_t>(f)] * static_cast<double>(v);
        }
        out_score[r] += nan_found ? leaf_output : out;
      }
    } else {
      for (data_size_t j = 0; j < cnt; ++j) {
        const data_size_t r = rows[j];
        double out = leaf_const;
        for (int f = 0; f < num_feat; ++f) {
          out += coeffs[static_cast<size_t>(f)] * static_cast<double>(fptrs[static_cast<size_t>(f)][r]);
        }
        out_score[r] += out;
      }
    }
  }
}

void MetalAdvancedModes::EncodeLocalImputationSplit(void* encoder_ptr,
                                                    void* hist_g_buf,
                                                    void* hist_h_buf,
                                                    void* active_feats_buf,
                                                    void* feat_meta_buf,
                                                    void* split_leaves_buf,
                                                    void* split_out_buf,
                                                    const MetalLocalImpParams& params) {
  impl_->EnsurePipelines();
  if (params.num_leaves == 0u || params.num_active == 0u) return;
  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_ptr;
  [enc setComputePipelineState:impl_->pso_local_imp_i32];
  [enc setBuffer:(__bridge id<MTLBuffer>)hist_g_buf offset:0 atIndex:0];
  [enc setBuffer:(__bridge id<MTLBuffer>)hist_h_buf offset:0 atIndex:1];
  [enc setBuffer:(__bridge id<MTLBuffer>)active_feats_buf offset:0 atIndex:2];
  [enc setBuffer:(__bridge id<MTLBuffer>)feat_meta_buf offset:0 atIndex:3];
  [enc setBuffer:(__bridge id<MTLBuffer>)split_leaves_buf offset:0 atIndex:4];
  [enc setBuffer:(__bridge id<MTLBuffer>)split_out_buf offset:0 atIndex:5];
  [enc setBytes:&params length:sizeof(params) atIndex:6];
  const uint32_t total_tgs = params.num_leaves * params.num_active;
  [enc dispatchThreadgroups:MTLSizeMake(total_tgs, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void MetalAdvancedModes::TrainEraSplitMetal(Tree* tree,
                                            const Dataset* train_data,
                                            const Config* config,
                                            ColSampler* col_sampler,
                                            const score_t* gradients,
                                            const score_t* hessians,
                                            bool is_constant_hessian,
                                            double root_sum_g,
                                            double root_sum_h,
                                            uint32_t /*gpu_num_features*/,
                                            uint32_t n_pad,
                                            bool has_col_bins,
                                            const std::vector<int32_t>& feat_to_gpu,
                                            const std::vector<int32_t>& /*gpu_to_feat*/,
                                            const std::vector<int32_t>& wide_feats,
                                            const std::vector<std::vector<uint32_t>>& wide_cols,
                                            void* col_bins_buf,
                                            const uint8_t* col_bins_ptr,
                                            void* indices_a_buf,
                                            data_size_t* indices_a_ptr,
                                            data_size_t* scratch_indices,
                                            std::vector<data_size_t>* leaf_begin,
                                            std::vector<data_size_t>* leaf_count,
                                            bool* root_implicit_iota,
                                            bool* indices_sorted_per_leaf,
                                            int* out_cur_depth) {
  impl_->EnsurePipelines();
  const Metadata& meta = train_data->metadata();
  if (meta.eras() == nullptr || meta.num_eras() <= 0) {
    Log::Fatal("era_split_mode=%s requires per-row era metadata (pass Dataset(..., era=...)).",
               config->era_split_mode.c_str());
  }
  const int num_eras = meta.num_eras();
  const int num_buckets = ResolveEraNumBuckets(num_eras, config->era_split_buckets);
  const int req_min_eras = config->era_split_min_eras;
  const EraSplitMode mode = ParseEraSplitMode(config->era_split_mode.c_str());
  CHECK(mode != EraSplitMode::kNone);

  const data_size_t num_data = train_data->num_data();
  const int num_features = train_data->num_features();
  {
    // Refresh era bucket mapping every tree (reusing the cached MTLBuffer allocation)
    // so mid-training era metadata updates match CPU SerialTreeLearner::TrainEraSplit.
    const data_size_t* raw_eras = meta.eras();
    impl_->era_bucket_host.resize(static_cast<size_t>(num_data));
    const int nthreads_era = std::max(1, OMP_NUM_THREADS());
    #pragma omp parallel for num_threads(nthreads_era) schedule(static, 4096) if (num_data >= 8192)
    for (data_size_t r = 0; r < num_data; ++r) {
      impl_->era_bucket_host[static_cast<size_t>(r)] =
          static_cast<uint8_t>(EraToBucket(raw_eras[r], num_eras, num_buckets));
    }
    EnsureSharedBuf(impl_->dev, impl_->era_bucket_buf, static_cast<size_t>(std::max<data_size_t>(1, num_data)));
    if (num_data > 0) {
      std::memcpy(impl_->era_bucket_buf.contents, impl_->era_bucket_host.data(), static_cast<size_t>(num_data));
    }
    impl_->era_cached_ds = train_data;
    impl_->era_cached_num_buckets = num_buckets;
  }

  const auto& bytree_mask = col_sampler->is_feature_used_bytree();
  std::vector<int> active_gpu_inner;
  std::vector<uint32_t> active_gpu_ids;
  std::vector<int> active_wide_inner;
  int max_gpu_bins = 2;

  for (int f = 0; f < num_features; ++f) {
    const BinMapper* bm = train_data->FeatureBinMapper(f);
    if (bm == nullptr) continue;
    if (bm->bin_type() == BinType::CategoricalBin) {
      Log::Fatal("era_split_mode=%s currently supports numerical features only; "
                 "encode categorical features numerically first.",
                 config->era_split_mode.c_str());
    }
    if (f < static_cast<int>(bytree_mask.size()) && bytree_mask[static_cast<size_t>(f)] == 0) {
      continue;
    }
    if (bm->num_bin() < 2) continue;
    if (has_col_bins && feat_to_gpu[static_cast<size_t>(f)] >= 0) {
      active_gpu_inner.push_back(f);
      active_gpu_ids.push_back(static_cast<uint32_t>(feat_to_gpu[static_cast<size_t>(f)]));
      max_gpu_bins = std::max(max_gpu_bins, bm->num_bin());
    } else {
      active_wide_inner.push_back(f);
    }
  }

  const int max_leaves = std::max(1, config->num_leaves);
  const int max_depth = config->max_depth;
  const double l1 = config->lambda_l1;
  const double l2 = config->lambda_l2;
  const double max_delta = config->max_delta_step;
  const double ps = config->path_smooth;
  const double min_sum_hess = config->min_sum_hessian_in_leaf;
  const data_size_t min_data_in_leaf = config->min_data_in_leaf;
  const double min_gain = config->min_gain_to_split;
  const bool has_monotone = !config->monotone_constraints.empty();

  const data_size_t root_cnt = (*leaf_count)[0];
  const double root_out = EraLeafOutput(root_sum_g, root_sum_h, root_cnt, 0.0, l1, l2, max_delta, 0.0);
  tree->SetLeafOutput(0, root_out);
  if (out_cur_depth != nullptr) *out_cur_depth = 0;

  if ((active_gpu_inner.empty() && active_wide_inner.empty()) ||
      root_cnt < 2 * min_data_in_leaf || max_leaves <= 1 || num_buckets < req_min_eras) {
    return;
  }

  // Prepare overflow-free high-precision int32 scaled (g, h) for GPU per-era histograms.
  double max_abs_g = 0.0;
  double max_abs_h = 0.0;
  if (*root_implicit_iota) {
    for (data_size_t i = 0; i < root_cnt; ++i) {
      max_abs_g = std::max(max_abs_g, std::fabs(static_cast<double>(gradients[i])));
      if (!is_constant_hessian) {
        max_abs_h = std::max(max_abs_h, std::fabs(static_cast<double>(hessians[i])));
      }
    }
  } else {
    for (data_size_t i = 0; i < root_cnt; ++i) {
      const data_size_t r = indices_a_ptr[i];
      max_abs_g = std::max(max_abs_g, std::fabs(static_cast<double>(gradients[r])));
      if (!is_constant_hessian) {
        max_abs_h = std::max(max_abs_h, std::fabs(static_cast<double>(hessians[r])));
      }
    }
  }
  constexpr uint64_t kMaxI32Sum = (1ULL << 31) - 4194304ULL;
  const bool use_gpu_era = has_col_bins && !active_gpu_inner.empty() && root_cnt <= 2000000;
  double scale_g = 1.0, inv_scale_g = 1.0, scale_h = 1.0, inv_scale_h = 1.0;

  const uint32_t num_gpu_act = static_cast<uint32_t>(active_gpu_ids.size());
  const uint32_t bin_stride = static_cast<uint32_t>((max_gpu_bins + 3) & ~3);
  const uint32_t cells_per_feat = bin_stride * static_cast<uint32_t>(num_buckets);
  const uint64_t cells_per_leaf = static_cast<uint64_t>(num_gpu_act) * static_cast<uint64_t>(cells_per_feat);
  const size_t bytes_per_leaf = static_cast<size_t>(cells_per_leaf) * 12ULL;  // g + h + c
  int pool_slots = 0;

  if (use_gpu_era) {
    const double per_row_cap = std::min(
        65536.0, std::floor(static_cast<double>(kMaxI32Sum) / std::max<double>(1.0, static_cast<double>(root_cnt))));
    scale_g = (max_abs_g > 0.0) ? (per_row_cap / max_abs_g) : 1.0;
    inv_scale_g = 1.0 / scale_g;
    if (is_constant_hessian) {
      const data_size_t r0 = (*root_implicit_iota) ? 0 : indices_a_ptr[0];
      scale_h = 1.0;
      inv_scale_h = static_cast<double>(hessians[r0]);
    } else {
      scale_h = (max_abs_h > 0.0) ? (per_row_cap / max_abs_h) : 1.0;
      inv_scale_h = 1.0 / scale_h;
    }

    EnsureSharedBuf(impl_->dev, impl_->era_gh_buf, static_cast<size_t>(std::max<data_size_t>(1, num_data)) * 8ULL);
    int32_t* dst_gh = reinterpret_cast<int32_t*>(impl_->era_gh_buf.contents);
    const int nthreads = std::max(1, OMP_NUM_THREADS());
    if (*root_implicit_iota) {
      #pragma omp parallel for num_threads(nthreads) schedule(static, 2048) if (root_cnt >= 4096)
      for (data_size_t i = 0; i < root_cnt; ++i) {
        dst_gh[2 * i] = static_cast<int32_t>(std::llrint(static_cast<double>(gradients[i]) * scale_g));
        dst_gh[2 * i + 1] = is_constant_hessian
                                ? 1
                                : static_cast<int32_t>(std::llrint(static_cast<double>(hessians[i]) * scale_h));
      }
    } else {
      #pragma omp parallel for num_threads(nthreads) schedule(static, 2048) if (root_cnt >= 4096)
      for (data_size_t i = 0; i < root_cnt; ++i) {
        const data_size_t r = indices_a_ptr[i];
        dst_gh[2 * r] = static_cast<int32_t>(std::llrint(static_cast<double>(gradients[r]) * scale_g));
        dst_gh[2 * r + 1] = is_constant_hessian
                                ? 1
                                : static_cast<int32_t>(std::llrint(static_cast<double>(hessians[r]) * scale_h));
      }
    }

    EnsureSharedBuf(impl_->dev, impl_->era_active_feats_buf, static_cast<size_t>(num_gpu_act) * sizeof(uint32_t));
    std::memcpy(impl_->era_active_feats_buf.contents, active_gpu_ids.data(),
                static_cast<size_t>(num_gpu_act) * sizeof(uint32_t));

    pool_slots = std::min<int>(
        max_leaves,
        std::max<int>(2, static_cast<int>(kMaxEraHistBytes / std::max<size_t>(bytes_per_leaf, 1ULL))));
    const size_t total_cells_pool = static_cast<size_t>(pool_slots) * static_cast<size_t>(cells_per_leaf);
    EnsureSharedBuf(impl_->dev, impl_->era_hist_g_buf, total_cells_pool * sizeof(int32_t));
    EnsureSharedBuf(impl_->dev, impl_->era_hist_h_buf, total_cells_pool * sizeof(int32_t));
    EnsureSharedBuf(impl_->dev, impl_->era_hist_c_buf, total_cells_pool * sizeof(uint32_t));
  }

  // Slot allocator for bounded pool (each active leaf owns a slot or -1 if evicted).
  std::vector<int> slot_owner(static_cast<size_t>(pool_slots), -1);

  struct MetalEraLeaf {
    int depth = 0;
    double sum_g = 0.0;
    double sum_h = 0.0;
    data_size_t count = 0;
    double output = 0.0;
    double constraint_min = -std::numeric_limits<double>::infinity();
    double constraint_max = std::numeric_limits<double>::infinity();
    int hist_slot = -1;
    bool evaluated = false;
    EraSplitCandidate best;
  };

  std::vector<MetalEraLeaf> leaves;
  leaves.reserve(static_cast<size_t>(max_leaves));
  leaves.push_back(MetalEraLeaf{0, root_sum_g, root_sum_h, root_cnt, root_out,
                                -std::numeric_limits<double>::infinity(),
                                std::numeric_limits<double>::infinity(),
                                -1, false, EraSplitCandidate{}});

  auto alloc_slot = [&](int leaf_idx, int preserve_slot) -> int {
    for (int s = 0; s < pool_slots; ++s) {
      if (slot_owner[static_cast<size_t>(s)] < 0) {
        slot_owner[static_cast<size_t>(s)] = leaf_idx;
        return s;
      }
    }
    // Evict a slot owned by a leaf that is NOT preserve_slot (preferring smallest count / already evaluated).
    int victim = -1;
    for (int s = 0; s < pool_slots; ++s) {
      if (s == preserve_slot) continue;
      victim = s;
      const int owner = slot_owner[static_cast<size_t>(s)];
      if (owner >= 0 && owner < static_cast<int>(leaves.size()) && leaves[static_cast<size_t>(owner)].evaluated) {
        break;
      }
    }
    if (victim < 0) victim = 0;
    const int old_owner = slot_owner[static_cast<size_t>(victim)];
    if (old_owner >= 0 && old_owner < static_cast<int>(leaves.size())) {
      leaves[static_cast<size_t>(old_owner)].hist_slot = -1;
    }
    slot_owner[static_cast<size_t>(victim)] = leaf_idx;
    return victim;
  };

  auto gpu_build_and_sub = [&](int build_leaf, int build_slot, int sub_parent_slot) {
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
      const size_t slot_byte_off = static_cast<size_t>(build_slot) * static_cast<size_t>(cells_per_leaf) * 4ULL;
      const size_t slot_byte_len = static_cast<size_t>(cells_per_leaf) * 4ULL;
      id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
      [blit fillBuffer:impl_->era_hist_g_buf range:NSMakeRange(slot_byte_off, slot_byte_len) value:0];
      [blit fillBuffer:impl_->era_hist_h_buf range:NSMakeRange(slot_byte_off, slot_byte_len) value:0];
      [blit fillBuffer:impl_->era_hist_c_buf range:NSMakeRange(slot_byte_off, slot_byte_len) value:0];
      [blit endEncoding];

      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      const data_size_t cnt = (*leaf_count)[static_cast<size_t>(build_leaf)];
      const uint32_t blocks = std::max<uint32_t>(
          1u, std::min<uint32_t>(32u, static_cast<uint32_t>((cnt + 8191) / 8192)));
      MetalEraHistParams hp{};
      hp.begin = static_cast<uint32_t>((*leaf_begin)[static_cast<size_t>(build_leaf)]);
      hp.count = static_cast<uint32_t>(cnt);
      hp.N_pad = n_pad;
      hp.num_active = num_gpu_act;
      hp.bin_stride = bin_stride;
      hp.num_buckets = static_cast<uint32_t>(num_buckets);
      hp.blocks_per_feat = blocks;
      hp.implicit_iota = (*root_implicit_iota && build_leaf == 0) ? 1u : 0u;
      hp.const_hess = is_constant_hessian ? 1u : 0u;
      hp.dst_slot = static_cast<uint32_t>(build_slot);

      const bool use_tg = (cells_per_feat <= kEraTgMaxCells);
      [enc setComputePipelineState:use_tg ? impl_->pso_era_hist_tg_i32 : impl_->pso_era_hist_global_i32];
      [enc setBuffer:(__bridge id<MTLBuffer>)col_bins_buf offset:0 atIndex:0];
      [enc setBuffer:impl_->era_gh_buf offset:0 atIndex:1];
      [enc setBuffer:impl_->era_bucket_buf offset:0 atIndex:2];
      [enc setBuffer:(__bridge id<MTLBuffer>)indices_a_buf offset:0 atIndex:3];
      [enc setBuffer:impl_->era_active_feats_buf offset:0 atIndex:4];
      [enc setBuffer:impl_->era_hist_g_buf offset:0 atIndex:5];
      [enc setBuffer:impl_->era_hist_h_buf offset:0 atIndex:6];
      [enc setBuffer:impl_->era_hist_c_buf offset:0 atIndex:7];
      [enc setBytes:&hp length:sizeof(hp) atIndex:8];
      [enc dispatchThreadgroups:MTLSizeMake(num_gpu_act * blocks, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      if (sub_parent_slot >= 0) {
        MetalEraSubParams sp{};
        sp.total_cells = static_cast<uint32_t>(cells_per_leaf);
        sp.parent_slot = static_cast<uint32_t>(sub_parent_slot);
        sp.smaller_slot = static_cast<uint32_t>(build_slot);
        [enc setComputePipelineState:impl_->pso_era_sub_i32];
        [enc setBuffer:impl_->era_hist_g_buf offset:0 atIndex:0];
        [enc setBuffer:impl_->era_hist_h_buf offset:0 atIndex:1];
        [enc setBuffer:impl_->era_hist_c_buf offset:0 atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        const uint32_t tgs = (sp.total_cells + 255u) / 256u;
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      CheckMetalCmdBuf(cb, "TrainEraSplitMetal");
    }
  };

  auto score_feature_hist = [&](int f,
                                int B,
                                const double* hg,
                                const double* hh,
                                const data_size_t* hc,
                                double node_g,
                                double node_h,
                                data_size_t node_c,
                                double parent_out,
                                double node_gain,
                                double leaf_cmin,
                                double leaf_cmax) -> EraSplitCandidate {
    EraSplitCandidate best;
    const BinMapper* bm = train_data->FeatureBinMapper(f);
    const MissingType mt = bm->missing_type();
    const int skip_bin = (mt == MissingType::None)
                             ? -1
                             : ((mt == MissingType::NaN) ? (B - 1) : static_cast<int>(bm->GetDefaultBin()));
    const int num_sweeps = (mt == MissingType::None) ? 1 : 2;
    const int last_bin = B - 2;
    if (last_bin < 0) return best;

    const int real_f = train_data->RealFeatureIndex(f);
    int8_t mono = 0;
    if (real_f >= 0 && real_f < static_cast<int>(config->monotone_constraints.size())) {
      mono = config->monotone_constraints[static_cast<size_t>(real_f)];
    }

    std::vector<double> tot_g(static_cast<size_t>(num_buckets), 0.0);
    std::vector<double> tot_h(static_cast<size_t>(num_buckets), 0.0);
    std::vector<data_size_t> tot_c(static_cast<size_t>(num_buckets), 0);
    for (int b = 0; b < B; ++b) {
      const size_t base = static_cast<size_t>(b) * static_cast<size_t>(num_buckets);
      for (int e = 0; e < num_buckets; ++e) {
        tot_g[static_cast<size_t>(e)] += hg[base + static_cast<size_t>(e)];
        tot_h[static_cast<size_t>(e)] += hh[base + static_cast<size_t>(e)];
        tot_c[static_cast<size_t>(e)] += hc[base + static_cast<size_t>(e)];
      }
    }
    std::vector<double> era_parent_gain(static_cast<size_t>(num_buckets), 0.0);
    for (int e = 0; e < num_buckets; ++e) {
      era_parent_gain[static_cast<size_t>(e)] = EraLeafGain(
          tot_g[static_cast<size_t>(e)], tot_h[static_cast<size_t>(e)], tot_c[static_cast<size_t>(e)],
          parent_out, l1, l2, max_delta, ps);
    }

    std::vector<double> lg(static_cast<size_t>(num_buckets), 0.0);
    std::vector<double> lh(static_cast<size_t>(num_buckets), 0.0);
    std::vector<data_size_t> lc(static_cast<size_t>(num_buckets), 0);
    std::vector<double> egain_norm(static_cast<size_t>(num_buckets), 0.0);
    std::vector<uint8_t> era_act(static_cast<size_t>(num_buckets), 0u);

    for (int sweep = 0; sweep < num_sweeps; ++sweep) {
      const int8_t default_left = (sweep == 0) ? 1 : 0;
      std::fill(lg.begin(), lg.end(), 0.0);
      std::fill(lh.begin(), lh.end(), 0.0);
      std::fill(lc.begin(), lc.end(), 0);
      if (default_left != 0 && skip_bin >= 0 && skip_bin < B) {
        const size_t base = static_cast<size_t>(skip_bin) * static_cast<size_t>(num_buckets);
        for (int e = 0; e < num_buckets; ++e) {
          lg[static_cast<size_t>(e)] = hg[base + static_cast<size_t>(e)];
          lh[static_cast<size_t>(e)] = hh[base + static_cast<size_t>(e)];
          lc[static_cast<size_t>(e)] = hc[base + static_cast<size_t>(e)];
        }
      }

      for (int b = 0; b <= last_bin; ++b) {
        if (b != skip_bin) {
          const size_t base = static_cast<size_t>(b) * static_cast<size_t>(num_buckets);
          for (int e = 0; e < num_buckets; ++e) {
            lg[static_cast<size_t>(e)] += hg[base + static_cast<size_t>(e)];
            lh[static_cast<size_t>(e)] += hh[base + static_cast<size_t>(e)];
            lc[static_cast<size_t>(e)] += hc[base + static_cast<size_t>(e)];
          }
        }
        double pool_lg = 0.0;
        double pool_lh = 0.0;
        data_size_t pool_lc = 0;
        for (int e = 0; e < num_buckets; ++e) {
          pool_lg += lg[static_cast<size_t>(e)];
          pool_lh += lh[static_cast<size_t>(e)];
          pool_lc += lc[static_cast<size_t>(e)];
        }
        const double pool_rg = node_g - pool_lg;
        const double pool_rh = node_h - pool_lh;
        const data_size_t pool_rc = node_c - pool_lc;
        if (pool_lc < min_data_in_leaf || pool_rc < min_data_in_leaf ||
            pool_lh < min_sum_hess || pool_rh < min_sum_hess) {
          continue;
        }
        double lout = EraLeafOutput(pool_lg, pool_lh, pool_lc, parent_out, l1, l2, max_delta, ps);
        double rout = EraLeafOutput(pool_rg, pool_rh, pool_rc, parent_out, l1, l2, max_delta, ps);
        if (has_monotone) {
          lout = std::min(std::max(lout, leaf_cmin), leaf_cmax);
          rout = std::min(std::max(rout, leaf_cmin), leaf_cmax);
        }
        if ((mono > 0 && lout > rout) || (mono < 0 && lout < rout)) {
          continue;
        }
        const double lgain = has_monotone
                                 ? EraLeafGainGivenOutput(pool_lg, pool_lh, l1, l2, lout)
                                 : EraLeafGain(pool_lg, pool_lh, pool_lc, parent_out, l1, l2, max_delta, ps);
        const double rgain = has_monotone
                                 ? EraLeafGainGivenOutput(pool_rg, pool_rh, l1, l2, rout)
                                 : EraLeafGain(pool_rg, pool_rh, pool_rc, parent_out, l1, l2, max_delta, ps);
        const double pool_gain = lgain + rgain - node_gain;
        if (!(pool_gain > min_gain) || !(pool_gain > 0.0)) {
          continue;
        }

        int act_cnt = 0;
        double sum_gnorm = 0.0;
        int sum_dir = 0;
        for (int e = 0; e < num_buckets; ++e) {
          const size_t eu = static_cast<size_t>(e);
          const double erg = tot_g[eu] - lg[eu];
          const double erh = tot_h[eu] - lh[eu];
          const data_size_t erc = tot_c[eu] - lc[eu];
          if (lc[eu] > 0 && erc > 0 &&
              (lh[eu] > static_cast<double>(kEpsilon)) &&
              (erh > static_cast<double>(kEpsilon))) {
            era_act[eu] = 1u;
            const double elout = EraLeafOutput(lg[eu], lh[eu], lc[eu], parent_out, l1, l2, max_delta, ps);
            const double erout = EraLeafOutput(erg, erh, erc, parent_out, l1, l2, max_delta, ps);
            const double elgain = EraLeafGain(lg[eu], lh[eu], lc[eu], parent_out, l1, l2, max_delta, ps);
            const double ergain = EraLeafGain(erg, erh, erc, parent_out, l1, l2, max_delta, ps);
            const double egain = std::max(0.0, elgain + ergain - era_parent_gain[eu]);
            const double gn = egain / std::max(tot_h[eu], static_cast<double>(kEpsilon));
            egain_norm[eu] = gn;
            sum_gnorm += gn;
            const double e_dir_tol = 1e-12 * std::max(std::fabs(elout), std::fabs(erout));
            if (elout > erout + e_dir_tol) {
              sum_dir += 1;
            } else if (elout < erout - e_dir_tol) {
              sum_dir -= 1;
            }
            ++act_cnt;
          } else {
            era_act[eu] = 0u;
            egain_norm[eu] = 0.0;
          }
        }
        if (act_cnt < req_min_eras) {
          continue;
        }

        const double mean_gnorm = sum_gnorm / static_cast<double>(act_cnt);
        const double mean_era_gain = mean_gnorm * node_h;
        double primary_score = -std::numeric_limits<double>::infinity();
        double secondary_score = -std::numeric_limits<double>::infinity();
        bool score_ok = true;

        if (mode == EraSplitMode::kMean) {
          primary_score = mean_era_gain;
          secondary_score = pool_gain;
        } else if (mode == EraSplitMode::kBoltzmann) {
          if (mean_gnorm > 0.0) {
            const double scale = mean_gnorm;
            double max_u = -std::numeric_limits<double>::infinity();
            for (int e = 0; e < num_buckets; ++e) {
              if (era_act[static_cast<size_t>(e)]) {
                const double u = config->era_split_beta * (egain_norm[static_cast<size_t>(e)] / scale);
                if (u > max_u) max_u = u;
              }
            }
            double sum_w = 0.0;
            double sum_wg = 0.0;
            for (int e = 0; e < num_buckets; ++e) {
              if (era_act[static_cast<size_t>(e)]) {
                const double u = config->era_split_beta * (egain_norm[static_cast<size_t>(e)] / scale);
                const double w = std::exp(u - max_u);
                sum_w += w;
                sum_wg += w * egain_norm[static_cast<size_t>(e)];
              }
            }
            primary_score = (sum_w > 0.0) ? ((sum_wg / sum_w) * node_h) : mean_era_gain;
          } else {
            primary_score = 0.0;
          }
          secondary_score = pool_gain;
        } else {
          const double pool_dir_tol = 1e-12 * std::max(std::fabs(lout), std::fabs(rout));
          const int pool_dir = (lout > rout + pool_dir_tol) ? 1 : ((lout < rout - pool_dir_tol) ? -1 : 0);
          if (pool_dir == 0 || pool_dir * sum_dir <= 0) {
            score_ok = false;
          } else {
            const double agreement = std::fabs(static_cast<double>(sum_dir)) / static_cast<double>(act_cnt);
            if (mode == EraSplitMode::kDirectional) {
              primary_score = agreement;
              secondary_score = mean_era_gain;
            } else {
              primary_score = mean_era_gain * std::pow(agreement, config->era_split_directional_power);
              secondary_score = agreement;
            }
          }
        }

        if (score_ok && std::isfinite(primary_score)) {
          EraSplitCandidate cand;
          cand.primary_score = primary_score;
          cand.secondary_score = secondary_score;
          cand.pooled_gain = pool_gain - min_gain;
          cand.left_g = pool_lg;
          cand.left_h = pool_lh;
          cand.right_g = pool_rg;
          cand.right_h = pool_rh;
          cand.left_out = lout;
          cand.right_out = rout;
          cand.left_count = pool_lc;
          cand.right_count = pool_rc;
          cand.inner_feature = f;
          cand.threshold_bin = static_cast<uint32_t>(b);
          cand.default_left = default_left;
          cand.valid = 1;
          if (EraSplitIsBetter(cand, best)) {
            best = cand;
          }
        }
      }
    }
    return best;
  };

  auto eval_leaf = [&](int leaf_idx) {
    MetalEraLeaf& lf = leaves[static_cast<size_t>(leaf_idx)];
    lf.evaluated = true;
    lf.best = EraSplitCandidate{};
    if (lf.count < 2 * min_data_in_leaf) return;
    if (max_depth > 0 && lf.depth >= max_depth) return;

    std::vector<int8_t> bynode_mask;
    const bool use_bynode = (config->feature_fraction_bynode < 1.0);
    if (use_bynode) {
      bynode_mask = col_sampler->GetByNode(tree, leaf_idx);
    }

    const double node_g = lf.sum_g;
    const double node_h = lf.sum_h;
    const data_size_t node_c = lf.count;
    const double parent_out = lf.output;
    const double leaf_cmin = lf.constraint_min;
    const double leaf_cmax = lf.constraint_max;
    const double node_gain = (node_c > 0) ? EraLeafGainGivenOutput(node_g, node_h, l1, l2, parent_out) : 0.0;
    const int nthreads = std::max(1, OMP_NUM_THREADS());

    EraSplitCandidate overall_best;

    if (use_gpu_era && lf.hist_slot >= 0) {
      const int32_t* base_g = reinterpret_cast<const int32_t*>(impl_->era_hist_g_buf.contents) +
                              static_cast<size_t>(lf.hist_slot) * static_cast<size_t>(cells_per_leaf);
      const int32_t* base_h = reinterpret_cast<const int32_t*>(impl_->era_hist_h_buf.contents) +
                              static_cast<size_t>(lf.hist_slot) * static_cast<size_t>(cells_per_leaf);
      const uint32_t* base_c = reinterpret_cast<const uint32_t*>(impl_->era_hist_c_buf.contents) +
                               static_cast<size_t>(lf.hist_slot) * static_cast<size_t>(cells_per_leaf);

      std::vector<EraSplitCandidate> cands(static_cast<size_t>(num_gpu_act));
      #pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (num_gpu_act >= 2 && nthreads > 1)
      for (uint32_t ai = 0; ai < num_gpu_act; ++ai) {
        const int f = active_gpu_inner[static_cast<size_t>(ai)];
        if (use_bynode && (f >= static_cast<int>(bynode_mask.size()) || bynode_mask[static_cast<size_t>(f)] == 0)) {
          continue;
        }
        const int B = train_data->FeatureBinMapper(f)->num_bin();
        const size_t f_off = static_cast<size_t>(ai) * static_cast<size_t>(cells_per_feat);
        const size_t cells = static_cast<size_t>(B) * static_cast<size_t>(num_buckets);
        std::vector<double> hg(cells);
        std::vector<double> hh(cells);
        std::vector<data_size_t> hc(cells);
        for (size_t c = 0; c < cells; ++c) {
          hg[c] = static_cast<double>(base_g[f_off + c]) * inv_scale_g;
          hh[c] = static_cast<double>(base_h[f_off + c]) * inv_scale_h;
          hc[c] = static_cast<data_size_t>(base_c[f_off + c]);
        }
        cands[static_cast<size_t>(ai)] = score_feature_hist(
            f, B, hg.data(), hh.data(), hc.data(), node_g, node_h, node_c,
            parent_out, node_gain, leaf_cmin, leaf_cmax);
      }
      for (uint32_t ai = 0; ai < num_gpu_act; ++ai) {
        if (EraSplitIsBetter(cands[static_cast<size_t>(ai)], overall_best)) {
          overall_best = cands[static_cast<size_t>(ai)];
        }
      }
    }

    // Also evaluate any CPU-only features (wide >256 bins, or >2M rows fallback).
    std::vector<int> cpu_feats = active_wide_inner;
    if (!use_gpu_era) {
      cpu_feats.insert(cpu_feats.end(), active_gpu_inner.begin(), active_gpu_inner.end());
    }
    if (!cpu_feats.empty()) {
      const data_size_t begin = (*leaf_begin)[static_cast<size_t>(leaf_idx)];
      const data_size_t cnt = (*leaf_count)[static_cast<size_t>(leaf_idx)];
      const bool iota = (*root_implicit_iota && leaf_idx == 0);
      // SparseBinIterator::Get() requires ascending row indices; PartitionLeafIndices can leave
      // non-root leaves unordered when swapping in place, so sort once per leaf when needed.
      std::vector<data_size_t> sorted_rows;
      const data_size_t* ordered_rows = nullptr;
      if (!iota) {
        if (*indices_sorted_per_leaf) {
          ordered_rows = indices_a_ptr + begin;
        } else {
          sorted_rows.assign(indices_a_ptr + begin, indices_a_ptr + begin + cnt);
          std::sort(sorted_rows.begin(), sorted_rows.end());
          ordered_rows = sorted_rows.data();
        }
      }
      std::vector<EraSplitCandidate> cands(cpu_feats.size());
      #pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (cpu_feats.size() >= 2 && nthreads > 1)
      for (size_t ci = 0; ci < cpu_feats.size(); ++ci) {
        const int f = cpu_feats[ci];
        if (use_bynode && (f >= static_cast<int>(bynode_mask.size()) || bynode_mask[static_cast<size_t>(f)] == 0)) {
          continue;
        }
        const int B = train_data->FeatureBinMapper(f)->num_bin();
        const size_t cells = static_cast<size_t>(B) * static_cast<size_t>(num_buckets);
        std::vector<double> hg(cells, 0.0);
        std::vector<double> hh(cells, 0.0);
        std::vector<data_size_t> hc(cells, 0);
        std::unique_ptr<BinIterator> iter(train_data->FeatureIterator(f));
        iter->Reset(0);
        for (data_size_t i = 0; i < cnt; ++i) {
          const data_size_t row = iota ? (begin + i) : ordered_rows[i];
          const uint32_t bin = iter->Get(row);
          const int era = static_cast<int>(impl_->era_bucket_host[static_cast<size_t>(row)]);
          const size_t cell = static_cast<size_t>(bin) * static_cast<size_t>(num_buckets) + static_cast<size_t>(era);
          hg[cell] += static_cast<double>(gradients[row]);
          hh[cell] += static_cast<double>(hessians[row]);
          hc[cell] += 1;
        }
        cands[ci] = score_feature_hist(
            f, B, hg.data(), hh.data(), hc.data(), node_g, node_h, node_c,
            parent_out, node_gain, leaf_cmin, leaf_cmax);
      }
      for (size_t ci = 0; ci < cpu_feats.size(); ++ci) {
        if (EraSplitIsBetter(cands[ci], overall_best)) {
          overall_best = cands[ci];
        }
      }
    }

    lf.best = overall_best;
  };

  if (use_gpu_era) {
    leaves[0].hist_slot = alloc_slot(0, -1);
    gpu_build_and_sub(0, leaves[0].hist_slot, -1);
  }
  eval_leaf(0);

  for (int split_step = 0; split_step < max_leaves - 1; ++split_step) {
    int best_leaf = -1;
    EraSplitCandidate best_cand;
    for (int l = 0; l < static_cast<int>(leaves.size()); ++l) {
      if (!leaves[static_cast<size_t>(l)].evaluated) continue;
      if (EraSplitIsBetter(leaves[static_cast<size_t>(l)].best, best_cand)) {
        best_cand = leaves[static_cast<size_t>(l)].best;
        best_leaf = l;
      }
    }
    if (best_leaf < 0 || !best_cand.valid) {
      break;
    }

    const MetalEraLeaf cur = leaves[static_cast<size_t>(best_leaf)];
    const int inner_f = best_cand.inner_feature;
    const int real_f = train_data->RealFeatureIndex(inner_f);
    const double real_thresh = train_data->RealThreshold(inner_f, best_cand.threshold_bin);
    const BinMapper* bm = train_data->FeatureBinMapper(inner_f);
    const MissingType mt = bm->missing_type();
    const bool def_left = (best_cand.default_left != 0);

    // Partition leaf rows
    const data_size_t begin = (*leaf_begin)[static_cast<size_t>(best_leaf)];
    const data_size_t cnt = (*leaf_count)[static_cast<size_t>(best_leaf)];
    const bool is_iota = (*root_implicit_iota && best_leaf == 0);
    data_size_t lc = 0;
    const int32_t gpu_f = feat_to_gpu[static_cast<size_t>(inner_f)];
    if (has_col_bins && gpu_f >= 0 && col_bins_ptr != nullptr) {
      uint8_t lut[256];
      const int nb = std::min(256, bm->num_bin());
      for (int b = 0; b < nb; ++b) {
        lut[b] = (static_cast<uint32_t>(b) <= best_cand.threshold_bin) ? 1u : 0u;
      }
      if (mt == MissingType::Zero) {
        const uint32_t db = bm->GetDefaultBin();
        if (db < 256u) lut[db] = def_left ? 1u : 0u;
      } else if (mt == MissingType::NaN) {
        if (nb > 0) lut[nb - 1] = def_left ? 1u : 0u;
      }
      for (int b = nb; b < 256; ++b) lut[b] = 0u;
      const uint8_t* col = col_bins_ptr + static_cast<size_t>(gpu_f) * n_pad;
      lc = PartitionLeafIndices(indices_a_ptr + begin, cnt, scratch_indices, is_iota,
                                indices_sorted_per_leaf,
                                [col, &lut](data_size_t r) { return lut[col[r]] != 0u; });
    } else {
      const auto it = std::find(wide_feats.begin(), wide_feats.end(), inner_f);
      if (it != wide_feats.end()) {
        const uint32_t* wcol = wide_cols[static_cast<size_t>(it - wide_feats.begin())].data();
        const uint32_t mbin = (mt == MissingType::Zero)
                                  ? bm->GetDefaultBin()
                                  : ((mt == MissingType::NaN) ? static_cast<uint32_t>(bm->num_bin() - 1) : UINT32_MAX);
        const uint32_t thr = best_cand.threshold_bin;
        lc = PartitionLeafIndices(indices_a_ptr + begin, cnt, scratch_indices, is_iota,
                                  indices_sorted_per_leaf,
                                  [wcol, mbin, thr, def_left](data_size_t r) {
                                    const uint32_t b = wcol[r];
                                    return (b == mbin) ? def_left : (b <= thr);
                                  });
      } else {
        std::vector<uint32_t> tmp_col(static_cast<size_t>(num_data));
        std::unique_ptr<BinIterator> iter(train_data->FeatureIterator(inner_f));
        iter->Reset(0);
        for (data_size_t r = 0; r < num_data; ++r) tmp_col[static_cast<size_t>(r)] = iter->Get(r);
        const uint32_t mbin = (mt == MissingType::Zero)
                                  ? bm->GetDefaultBin()
                                  : ((mt == MissingType::NaN) ? static_cast<uint32_t>(bm->num_bin() - 1) : UINT32_MAX);
        const uint32_t thr = best_cand.threshold_bin;
        lc = PartitionLeafIndices(indices_a_ptr + begin, cnt, scratch_indices, is_iota,
                                  indices_sorted_per_leaf,
                                  [&tmp_col, mbin, thr, def_left](data_size_t r) {
                                    const uint32_t b = tmp_col[static_cast<size_t>(r)];
                                    return (b == mbin) ? def_left : (b <= thr);
                                  });
      }
    }
    if (is_iota) {
      *root_implicit_iota = false;
    }
    const data_size_t rc = cnt - lc;

    const int right_leaf = tree->Split(
        best_leaf, inner_f, real_f, best_cand.threshold_bin, real_thresh,
        best_cand.left_out, best_cand.right_out,
        lc, rc,
        best_cand.left_h, best_cand.right_h,
        static_cast<float>(best_cand.pooled_gain), mt, def_left);
    (*leaf_begin)[static_cast<size_t>(best_leaf)] = begin;
    (*leaf_count)[static_cast<size_t>(best_leaf)] = lc;
    (*leaf_begin)[static_cast<size_t>(right_leaf)] = begin + lc;
    (*leaf_count)[static_cast<size_t>(right_leaf)] = rc;

    int8_t win_mono = 0;
    if (real_f >= 0 && real_f < static_cast<int>(config->monotone_constraints.size())) {
      win_mono = config->monotone_constraints[static_cast<size_t>(real_f)];
    }
    double left_cmin = cur.constraint_min;
    double left_cmax = cur.constraint_max;
    double right_cmin = cur.constraint_min;
    double right_cmax = cur.constraint_max;
    if (win_mono > 0) {
      const double mid = 0.5 * (best_cand.left_out + best_cand.right_out);
      left_cmax = std::min(left_cmax, mid);
      right_cmin = std::max(right_cmin, mid);
    } else if (win_mono < 0) {
      const double mid = 0.5 * (best_cand.left_out + best_cand.right_out);
      left_cmin = std::max(left_cmin, mid);
      right_cmax = std::min(right_cmax, mid);
    }

    leaves[static_cast<size_t>(best_leaf)] = MetalEraLeaf{
        cur.depth + 1, best_cand.left_g, best_cand.left_h, lc, best_cand.left_out,
        left_cmin, left_cmax, -1, false, EraSplitCandidate{}};
    leaves.push_back(MetalEraLeaf{
        cur.depth + 1, best_cand.right_g, best_cand.right_h, rc, best_cand.right_out,
        right_cmin, right_cmax, -1, false, EraSplitCandidate{}});

    if (static_cast<int>(leaves.size()) < max_leaves) {
      if (use_gpu_era) {
        const bool l_can = (lc >= 2 * min_data_in_leaf) && (max_depth <= 0 || cur.depth + 1 < max_depth);
        const bool r_can = (rc >= 2 * min_data_in_leaf) && (max_depth <= 0 || cur.depth + 1 < max_depth);
        const int smaller = (lc <= rc) ? best_leaf : right_leaf;
        const int larger = (smaller == best_leaf) ? right_leaf : best_leaf;
        const int parent_slot = cur.hist_slot;

        if (!l_can && !r_can) {
          if (parent_slot >= 0) slot_owner[static_cast<size_t>(parent_slot)] = -1;
        } else if (parent_slot >= 0 && ((smaller == best_leaf && r_can) || (smaller == right_leaf && l_can))) {
          // Reuse parent_slot for larger child via GPU subtraction!
          slot_owner[static_cast<size_t>(parent_slot)] = larger;
          leaves[static_cast<size_t>(larger)].hist_slot = parent_slot;
          const int small_slot = alloc_slot(smaller, parent_slot);
          leaves[static_cast<size_t>(smaller)].hist_slot = small_slot;
          gpu_build_and_sub(smaller, small_slot, parent_slot);
          if (!((smaller == best_leaf) ? l_can : r_can)) {
            slot_owner[static_cast<size_t>(small_slot)] = -1;
            leaves[static_cast<size_t>(smaller)].hist_slot = -1;
          }
        } else {
          if (parent_slot >= 0) slot_owner[static_cast<size_t>(parent_slot)] = -1;
          if (l_can) {
            const int s = alloc_slot(best_leaf, -1);
            leaves[static_cast<size_t>(best_leaf)].hist_slot = s;
            gpu_build_and_sub(best_leaf, s, -1);
          }
          if (r_can) {
            const int s = alloc_slot(right_leaf, leaves[static_cast<size_t>(best_leaf)].hist_slot);
            leaves[static_cast<size_t>(right_leaf)].hist_slot = s;
            gpu_build_and_sub(right_leaf, s, -1);
          }
        }
      }
      eval_leaf(best_leaf);
      eval_leaf(right_leaf);
    }
  }

  int cd = 0;
  for (int i = 0; i < tree->num_leaves(); ++i) {
    cd = std::max(cd, tree->leaf_depth(i));
  }
  if (out_cur_depth != nullptr) *out_cur_depth = cd;
}

void MetalAdvancedModes::TrainSparseObliqueMetal(Tree* tree,
                                                 const Dataset* train_data,
                                                 const Config* config,
                                                 ColSampler* col_sampler,
                                                 uint64_t tree_counter,
                                                 const score_t* gradients,
                                                 const score_t* hessians,
                                                 bool is_constant_hessian,
                                                 double root_sum_g,
                                                 double root_sum_h,
                                                 void* indices_a_buf,
                                                 data_size_t* indices_a_ptr,
                                                 data_size_t* scratch_indices,
                                                 std::vector<data_size_t>* leaf_begin,
                                                 std::vector<data_size_t>* leaf_count,
                                                 bool* root_implicit_iota,
                                                 bool* indices_sorted_per_leaf,
                                                 int* out_cur_depth) {
  impl_->EnsurePipelines();
  if (!train_data->has_raw()) {
    Log::Fatal("split_axis=sparse_oblique needs a Dataset constructed with split_axis=sparse_oblique "
               "(it keeps the raw feature values that oblique projections are evaluated on).");
  }
  const data_size_t num_data = train_data->num_data();
  const int num_features = train_data->num_features();
  const int max_leaves = std::max(2, config->num_leaves);
  const int max_depth = config->max_depth > 0 ? config->max_depth : max_leaves;
  const int eval_threads = std::max(1, OMP_NUM_THREADS());

  const data_size_t root_cnt = (*leaf_count)[0];
  const double root_out = ObLeafOutput(root_sum_g, root_sum_h, root_cnt, 0.0, false, config);
  const double root_gain = ObLeafGain(root_sum_g, root_sum_h, root_cnt, 0.0, false, config);
  tree->SetLeafOutput(0, root_out);
  if (out_cur_depth != nullptr) *out_cur_depth = 0;

  if (num_features <= 0 || root_cnt < 2 * config->min_data_in_leaf) {
    return;
  }

  // Validate categoricals and cache numerical column normalization + float32 GPU buffer once per dataset.
  if (impl_->ob_cached_ds != train_data || impl_->ob_cached_norm != config->sparse_oblique_normalization) {
    impl_->ob_all_cols.clear();
    impl_->ob_inner_to_col.assign(static_cast<size_t>(num_features), -1);
    for (int f = 0; f < num_features; ++f) {
      const BinMapper* bm = train_data->FeatureBinMapper(f);
      if (bm->bin_type() == BinType::CategoricalBin) {
        Log::Fatal("split_axis=sparse_oblique does not support categorical features.");
      }
      if (bm->bin_type() != BinType::NumericalBin || bm->num_bin() <= 1) continue;
      const double* raw_col_d = train_data->raw_index_double(f);
      const float* raw_col_f = train_data->raw_index(f);
      if (raw_col_d == nullptr && raw_col_f == nullptr) continue;

      double vmin = std::numeric_limits<double>::infinity();
      double vmax = -std::numeric_limits<double>::infinity();
      double mean = 0.0;
      double m2 = 0.0;
      data_size_t finite_cnt = 0;
      for (data_size_t r = 0; r < num_data; ++r) {
        const double v = (raw_col_d != nullptr) ? raw_col_d[r] : static_cast<double>(raw_col_f[r]);
        if (std::isinf(v)) {
          Log::Fatal("split_axis=sparse_oblique does not support infinite feature values "
                     "(found +/-inf in feature %d). Replace infinities or use split_axis=axis_aligned.",
                     train_data->RealFeatureIndex(f));
        }
        if (std::isnan(v)) continue;
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
        ++finite_cnt;
        const double delta = v - mean;
        mean += delta / static_cast<double>(finite_cnt);
        m2 += delta * (v - mean);
      }
      if (finite_cnt <= 1 || !(vmax > vmin)) continue;

      double center = 0.0;
      double scale = 1.0;
      if (config->sparse_oblique_normalization == "min_max") {
        center = vmin;
        scale = std::max(vmax - vmin, 1e-300);
      } else if (config->sparse_oblique_normalization == "standard_deviation") {
        const double var = std::max(0.0, m2 / static_cast<double>(finite_cnt));
        center = mean;
        scale = std::max(std::sqrt(var), 1e-300);
      }
      Impl::ObColMeta cm;
      cm.inner_feature = f;
      cm.real_feature = train_data->RealFeatureIndex(f);
      cm.center = center;
      cm.scale = scale;
      cm.gpu_center = (raw_col_d != nullptr) ? (0.5 * vmin + 0.5 * vmax) : 0.0;
      cm.gpu_span = vmax - vmin;
      cm.needs_f64 = false;
      cm.raw_col_d = raw_col_d;
      cm.raw_col_f = raw_col_f;
      impl_->ob_inner_to_col[static_cast<size_t>(f)] = static_cast<int>(impl_->ob_all_cols.size());
      impl_->ob_all_cols.push_back(cm);
    }

    impl_->ob_n_pad = static_cast<uint32_t>((static_cast<size_t>(num_data) + 15ULL) & ~15ULL);
    const size_t n_cols = impl_->ob_all_cols.size();
    if (n_cols > 0) {
      EnsureSharedBuf(impl_->dev, impl_->ob_raw_f32_buf,
                      n_cols * static_cast<size_t>(impl_->ob_n_pad) * sizeof(float));
      float* dst = reinterpret_cast<float*>(impl_->ob_raw_f32_buf.contents);
      #pragma omp parallel for num_threads(eval_threads) schedule(static) if (n_cols >= 2)
      for (size_t c = 0; c < n_cols; ++c) {
        float* col_dst = dst + c * static_cast<size_t>(impl_->ob_n_pad);
        auto& cm = impl_->ob_all_cols[c];
        if (cm.raw_col_f != nullptr && cm.raw_col_d == nullptr) {
          std::memcpy(col_dst, cm.raw_col_f, static_cast<size_t>(num_data) * sizeof(float));
          cm.gpu_center = 0.0;
          cm.needs_f64 = false;
        } else {
          // Center float64 columns before narrowing to float32 so large offsets with small variation
          // (e.g. 1e12 + [0..1023]) preserve full variation on GPU; fall back to f64 CPU if the
          // centered span still overflows, underflows, or collapses in float32.
          const double gc = cm.gpu_center;
          float fmin = std::numeric_limits<float>::infinity();
          float fmax = -std::numeric_limits<float>::infinity();
          bool nonfin_centered = false;
          for (data_size_t r = 0; r < num_data; ++r) {
            const double v = cm.raw_col_d[r];
            if (std::isnan(v)) {
              col_dst[r] = std::numeric_limits<float>::quiet_NaN();
            } else {
              const float fv = static_cast<float>(v - gc);
              col_dst[r] = fv;
              if (!std::isfinite(fv)) {
                nonfin_centered = true;
              } else {
                if (fv < fmin) fmin = fv;
                if (fv > fmax) fmax = fv;
              }
            }
          }
          const float fimp = static_cast<float>(cm.center - gc);
          const float fspan = fmax - fmin;
          cm.needs_f64 = nonfin_centered || !std::isfinite(gc) || !std::isfinite(cm.gpu_span) ||
                         !(cm.gpu_span > 0.0) || !std::isfinite(fimp) || !(fmax > fmin) ||
                         !std::isfinite(fspan) || fspan > 1e18f || fspan < 1e-30f;
        }
        for (uint32_t r = static_cast<uint32_t>(num_data); r < impl_->ob_n_pad; ++r) {
          col_dst[r] = 0.0f;
        }
      }
    }
    impl_->ob_cached_ds = train_data;
    impl_->ob_cached_norm = config->sparse_oblique_normalization;
  }

  // Filter cached numerical columns by bytree feature sample.
  const std::vector<int8_t>& used_bytree = col_sampler->is_feature_used_bytree();
  std::vector<int> tree_col_indices;
  tree_col_indices.reserve(impl_->ob_all_cols.size());
  for (size_t c = 0; c < impl_->ob_all_cols.size(); ++c) {
    const int inf = impl_->ob_all_cols[c].inner_feature;
    if (inf >= 0 && inf < static_cast<int>(used_bytree.size()) && used_bytree[static_cast<size_t>(inf)] != 0) {
      tree_col_indices.push_back(static_cast<int>(c));
    }
  }
  const int num_num_cols = static_cast<int>(tree_col_indices.size());
  if (num_num_cols == 0) {
    return;
  }

  // Upload tree scaled int32 (g, h) once for GPU binned projection histograms.
  double max_abs_g = 0.0;
  double max_abs_h = 0.0;
  if (*root_implicit_iota) {
    for (data_size_t i = 0; i < root_cnt; ++i) {
      max_abs_g = std::max(max_abs_g, std::fabs(static_cast<double>(gradients[i])));
      if (!is_constant_hessian) {
        max_abs_h = std::max(max_abs_h, std::fabs(static_cast<double>(hessians[i])));
      }
    }
  } else {
    for (data_size_t i = 0; i < root_cnt; ++i) {
      const data_size_t r = indices_a_ptr[i];
      max_abs_g = std::max(max_abs_g, std::fabs(static_cast<double>(gradients[r])));
      if (!is_constant_hessian) {
        max_abs_h = std::max(max_abs_h, std::fabs(static_cast<double>(hessians[r])));
      }
    }
  }
  constexpr uint64_t kMaxI32Sum = (1ULL << 31) - 4194304ULL;
  const bool can_gpu_ob = (root_cnt <= 2000000 && root_cnt >= kObliqueGpuMinRows);
  double scale_g = 1.0, inv_scale_g = 1.0, scale_h = 1.0, inv_scale_h = 1.0;
  if (can_gpu_ob) {
    const double per_row_cap = std::min(
        65536.0, std::floor(static_cast<double>(kMaxI32Sum) / std::max<double>(1.0, static_cast<double>(root_cnt))));
    scale_g = (max_abs_g > 0.0) ? (per_row_cap / max_abs_g) : 1.0;
    inv_scale_g = 1.0 / scale_g;
    if (is_constant_hessian) {
      const data_size_t r0 = (*root_implicit_iota) ? 0 : indices_a_ptr[0];
      scale_h = 1.0;
      inv_scale_h = static_cast<double>(hessians[r0]);
    } else {
      scale_h = (max_abs_h > 0.0) ? (per_row_cap / max_abs_h) : 1.0;
      inv_scale_h = 1.0 / scale_h;
    }
    EnsureSharedBuf(impl_->dev, impl_->ob_gh_buf, static_cast<size_t>(std::max<data_size_t>(1, num_data)) * 8ULL);
    int32_t* dst_gh = reinterpret_cast<int32_t*>(impl_->ob_gh_buf.contents);
    if (*root_implicit_iota) {
      #pragma omp parallel for num_threads(eval_threads) schedule(static, 2048) if (root_cnt >= 4096)
      for (data_size_t i = 0; i < root_cnt; ++i) {
        dst_gh[2 * i] = static_cast<int32_t>(std::llrint(static_cast<double>(gradients[i]) * scale_g));
        dst_gh[2 * i + 1] = is_constant_hessian
                                ? 1
                                : static_cast<int32_t>(std::llrint(static_cast<double>(hessians[i]) * scale_h));
      }
    } else {
      #pragma omp parallel for num_threads(eval_threads) schedule(static, 2048) if (root_cnt >= 4096)
      for (data_size_t i = 0; i < root_cnt; ++i) {
        const data_size_t r = indices_a_ptr[i];
        dst_gh[2 * r] = static_cast<int32_t>(std::llrint(static_cast<double>(gradients[r]) * scale_g));
        dst_gh[2 * r + 1] = is_constant_hessian
                                ? 1
                                : static_cast<int32_t>(std::llrint(static_cast<double>(hessians[r]) * scale_h));
      }
    }
  }

  struct ObLeafState {
    int depth = 0;
    double sum_g = 0.0;
    double sum_h = 0.0;
    data_size_t count = 0;
    double output = 0.0;
    double gain = 0.0;
    bool has_split = false;
    double split_gain = kMinScore;
    double threshold = 0.0;
    std::vector<int> split_col_slots;  // indices into tree_col_indices
    std::vector<double> split_weights_eff;
    std::vector<double> split_weights_norm;
  };

  std::vector<ObLeafState> leaves(1);
  leaves[0].depth = 0;
  leaves[0].sum_g = root_sum_g;
  leaves[0].sum_h = root_sum_h;
  leaves[0].count = root_cnt;
  leaves[0].output = root_out;
  leaves[0].gain = root_gain;

  const bool binary_weights = (config->sparse_oblique_weights == "binary");
  const bool mhld_only = (config->sparse_oblique_weights == "mhld");
  const bool use_mhld = (config->sparse_oblique_mhld || mhld_only);
  const int mhld_max_feats = std::max<int>(2, std::min<int>(ObliqueMHLD::kMaxMhldFeatures,
                                                            config->sparse_oblique_mhld_max_features));
  const double mhld_reg = std::max<double>(1e-12, config->sparse_oblique_mhld_reg);
  const bool split_exact_all = (config->sparse_oblique_split_mode == "exact");
  const bool split_adaptive = (config->sparse_oblique_split_mode == "adaptive");
  const data_size_t exact_threshold = static_cast<data_size_t>(std::max<int>(2, config->sparse_oblique_exact_threshold));
  const double density = std::max(1.0, config->sparse_oblique_projection_density_factor);
  std::vector<int8_t> bynode_scratch;

  auto get_col = [&](int tree_slot) -> const Impl::ObColMeta& {
    return impl_->ob_all_cols[static_cast<size_t>(tree_col_indices[static_cast<size_t>(tree_slot)])];
  };

  auto eval_leaf = [&](int leaf_id) {
    ObLeafState& ls = leaves[static_cast<size_t>(leaf_id)];
    ls.has_split = false;
    ls.split_gain = kMinScore;
    if (ls.depth >= max_depth || ls.count < 2 * config->min_data_in_leaf) {
      return;
    }
    std::vector<int> active_slots;
    if (config->feature_fraction_bynode < 1.0 - kEpsilon) {
      const std::vector<int8_t>& mask = col_sampler->GetByNode(tree, leaf_id, &bynode_scratch);
      for (int s = 0; s < num_num_cols; ++s) {
        if (mask[static_cast<size_t>(get_col(s).inner_feature)]) {
          active_slots.push_back(s);
        }
      }
    } else {
      active_slots.resize(static_cast<size_t>(num_num_cols));
      for (int s = 0; s < num_num_cols; ++s) active_slots[static_cast<size_t>(s)] = s;
    }
    const int P = static_cast<int>(active_slots.size());
    if (P == 0) return;

    const int max_ob_proj = std::max(1, config->sparse_oblique_max_num_projections);
    const double raw_ob_proj = std::pow(static_cast<double>(P), config->sparse_oblique_num_projections_exponent);
    const int n_ob_proj = mhld_only
                              ? 0
                              : ((!std::isfinite(raw_ob_proj) || raw_ob_proj >= static_cast<double>(max_ob_proj))
                                     ? max_ob_proj
                                     : std::max(1, static_cast<int>(std::ceil(raw_ob_proj))));
    const int n_axis_proj = std::min<int>(P, 64);

    struct ProjDef {
      std::vector<int> cols;
      std::vector<double> wts_eff;
      std::vector<double> wts_norm;
    };
    std::vector<ProjDef> projs;
    projs.reserve(static_cast<size_t>(n_axis_proj + n_ob_proj + 10));

    uint64_t rng = ObMix64(
        (static_cast<uint64_t>(config->sparse_oblique_seed) << 32) ^
        (tree_counter * 0x9e3779b97f4a7c15ULL) ^
        (static_cast<uint64_t>(leaf_id) << 16) ^
        static_cast<uint64_t>(ls.depth));

    for (int a = 0; a < n_axis_proj; ++a) {
      const int idx = (n_axis_proj == P) ? a : static_cast<int>(ObMix64(++rng) % static_cast<uint64_t>(P));
      const int slot = active_slots[static_cast<size_t>(idx)];
      projs.push_back(ProjDef{{slot}, {1.0}, {1.0}});
    }
    std::vector<int> perm = active_slots;
    const int max_k = std::min<int>(P, std::max<int>(2, static_cast<int>(std::ceil(density * 2.0))));
    const int min_k = std::min<int>(P, 2);
    for (int m = 0; m < n_ob_proj; ++m) {
      int k = min_k;
      if (max_k > min_k) {
        const double u = ObRandUniform(&rng);
        k = min_k + static_cast<int>(u * static_cast<double>(max_k - min_k + 1));
        if (k > max_k) k = max_k;
      }
      ProjDef pd;
      pd.cols.reserve(static_cast<size_t>(k));
      pd.wts_eff.reserve(static_cast<size_t>(k));
      pd.wts_norm.reserve(static_cast<size_t>(k));
      for (int j = 0; j < k; ++j) {
        const int swap_i = j + static_cast<int>(ObMix64(++rng) % static_cast<uint64_t>(P - j));
        std::swap(perm[static_cast<size_t>(j)], perm[static_cast<size_t>(swap_i)]);
        const int slot = perm[static_cast<size_t>(j)];
        pd.cols.push_back(slot);
        double w = 1.0;
        if (binary_weights) {
          w = ((ObMix64(++rng) & 1ULL) != 0ULL) ? 1.0 : -1.0;
        } else {
          const double mag = 0.05 + 0.95 * ObRandUniform(&rng);
          w = ((ObMix64(++rng) & 1ULL) != 0ULL) ? mag : -mag;
        }
        pd.wts_norm.push_back(w);
        pd.wts_eff.push_back(k == 1 ? 1.0 : (w / get_col(slot).scale));
      }
      projs.push_back(std::move(pd));
    }

    const data_size_t begin = (*leaf_begin)[static_cast<size_t>(leaf_id)];
    const data_size_t cnt = (*leaf_count)[static_cast<size_t>(leaf_id)];
    const bool is_iota = (*root_implicit_iota && leaf_id == 0);
    auto row_at = [&](data_size_t i) -> data_size_t {
      return is_iota ? (begin + i) : indices_a_ptr[begin + i];
    };

    // Supervised MHLD directions (exact CPU parity)
    if (use_mhld && P >= 1 && cnt >= 4) {
      const double inv_cnt = 1.0 / static_cast<double>(cnt);
      const double g_mean = ls.sum_g * inv_cnt;
      double sum_r = 0.0;
      for (data_size_t i = 0; i < cnt; ++i) {
        const data_size_t row = row_at(i);
        sum_r += ObliqueMHLD::ClippedPseudoResidual(
            static_cast<double>(gradients[row]), static_cast<double>(hessians[row]));
      }
      const double r_mean = sum_r * inv_cnt;
      double sum_dr2 = 0.0;
      for (data_size_t i = 0; i < cnt; ++i) {
        const data_size_t row = row_at(i);
        const double dr = ObliqueMHLD::ClippedPseudoResidual(
                              static_cast<double>(gradients[row]), static_cast<double>(hessians[row])) - r_mean;
        sum_dr2 += dr * dr;
      }
      const double r_std = std::sqrt(std::max<double>(0.0, sum_dr2 * inv_cnt));

      std::vector<double> active_means(static_cast<size_t>(P), 0.0);
      std::vector<double> active_scores(static_cast<size_t>(P), -1.0);
      #pragma omp parallel for num_threads(eval_threads) schedule(static) if (P >= 4 && cnt >= 64)
      for (int s = 0; s < P; ++s) {
        const Impl::ObColMeta& ci = get_col(active_slots[static_cast<size_t>(s)]);
        double sx = 0.0;
        for (data_size_t i = 0; i < cnt; ++i) {
          const double v = ci.ValueAt(row_at(i));
          sx += std::isnan(v) ? 0.0 : ((v - ci.center) / ci.scale);
        }
        const double mx = sx * inv_cnt;
        active_means[static_cast<size_t>(s)] = mx;
        double sx2 = 0.0, sxg = 0.0;
        for (data_size_t i = 0; i < cnt; ++i) {
          const data_size_t row = row_at(i);
          const double v = ci.ValueAt(row);
          const double dx = (std::isnan(v) ? 0.0 : ((v - ci.center) / ci.scale)) - mx;
          sx2 += dx * dx;
          sxg += dx * (static_cast<double>(gradients[row]) - g_mean);
        }
        const double vx = sx2 * inv_cnt;
        const double cov = sxg * inv_cnt;
        if (vx > 0.0 && std::isfinite(vx) && std::isfinite(cov)) {
          active_scores[static_cast<size_t>(s)] = std::fabs(cov) / std::sqrt(vx);
        }
      }

      std::vector<std::pair<double, int32_t>> feat_scores;
      for (int s = 0; s < P; ++s) {
        if (active_scores[static_cast<size_t>(s)] >= 0.0) {
          feat_scores.emplace_back(-active_scores[static_cast<size_t>(s)], s);
        }
      }
      if (!feat_scores.empty()) {
        std::vector<int> sel_active_idx;
        if (static_cast<int>(feat_scores.size()) <= mhld_max_feats) {
          for (const auto& kv : feat_scores) sel_active_idx.push_back(kv.second);
        } else {
          std::stable_sort(feat_scores.begin(), feat_scores.end(),
                           [&](const std::pair<double, int32_t>& a, const std::pair<double, int32_t>& b) {
                             if (a.first != b.first) return a.first < b.first;
                             return active_slots[static_cast<size_t>(a.second)] <
                                    active_slots[static_cast<size_t>(b.second)];
                           });
          for (int k = 0; k < mhld_max_feats; ++k) sel_active_idx.push_back(feat_scores[static_cast<size_t>(k)].second);
          std::sort(sel_active_idx.begin(), sel_active_idx.end());
        }
        const int K = static_cast<int>(sel_active_idx.size());
        std::vector<int32_t> sel_slots(static_cast<size_t>(K));
        std::vector<double> sel_scales(static_cast<size_t>(K));
        std::vector<double> sel_means(static_cast<size_t>(K));
        for (int j = 0; j < K; ++j) {
          const int s = sel_active_idx[static_cast<size_t>(j)];
          const int32_t slot = active_slots[static_cast<size_t>(s)];
          sel_slots[static_cast<size_t>(j)] = slot;
          sel_scales[static_cast<size_t>(j)] = get_col(slot).scale;
          sel_means[static_cast<size_t>(j)] = active_means[static_cast<size_t>(s)];
        }
        ObliqueMHLD::MhldNodeStats st;
        st.K = K;
        st.total_count = static_cast<double>(cnt);
        double dx_buf[ObliqueMHLD::kMaxMhldFeatures];
        for (data_size_t i = 0; i < cnt; ++i) {
          const data_size_t row = row_at(i);
          const double g = static_cast<double>(gradients[row]);
          const double h = static_cast<double>(hessians[row]);
          const double dg = g - g_mean;
          const int c = ObliqueMHLD::AssignMhldStratum(
              ObliqueMHLD::ClippedPseudoResidual(g, h), r_mean, r_std);
          st.strata_counts[c] += 1.0;
          double* sdx = st.strata_means_centered + c * K;
          for (int j = 0; j < K; ++j) {
            const Impl::ObColMeta& ci = get_col(sel_slots[static_cast<size_t>(j)]);
            const double v = ci.ValueAt(row);
            const double dx = (std::isnan(v) ? 0.0 : ((v - ci.center) / ci.scale)) - sel_means[static_cast<size_t>(j)];
            dx_buf[j] = dx;
            sdx[j] += dx;
            st.grad_cov[j] += dg * dx;
          }
          for (int j = 0; j < K; ++j) {
            const double dxj = dx_buf[j];
            for (int l = j; l < K; ++l) {
              st.cov_total[j * K + l] += dxj * dx_buf[l];
            }
          }
        }
        for (int c = 0; c < ObliqueMHLD::kNumMhldStrata; ++c) {
          if (st.strata_counts[c] > 0.0) {
            const double inv_sc = 1.0 / st.strata_counts[c];
            for (int j = 0; j < K; ++j) st.strata_means_centered[c * K + j] *= inv_sc;
          }
        }
        for (int j = 0; j < K; ++j) {
          st.grad_cov[j] = -(st.grad_cov[j] * inv_cnt);
          for (int l = j; l < K; ++l) {
            const double cov = st.cov_total[j * K + l] * inv_cnt;
            st.cov_total[j * K + l] = cov;
            st.cov_total[l * K + j] = cov;
          }
        }
        std::vector<ObliqueMHLD::MhldDirection> mhld_dirs;
        ObliqueMHLD::SolveMhldProjections(st, sel_slots, sel_scales, mhld_reg, &mhld_dirs);
        for (auto& md : mhld_dirs) {
          ProjDef pd;
          pd.cols.assign(md.col_slots.begin(), md.col_slots.end());
          pd.wts_norm = std::move(md.weights_norm);
          pd.wts_eff = std::move(md.weights_eff);
          projs.push_back(std::move(pd));
        }
      }
    }

    const int n_total = static_cast<int>(projs.size());
    std::vector<double> best_gains(static_cast<size_t>(n_total), kMinScore);
    std::vector<double> best_thrs(static_cast<size_t>(n_total), 0.0);
    const bool use_exact_node = split_exact_all || (split_adaptive && cnt <= exact_threshold);

    auto eval_cpu_proj = [&](int p) {
      const ProjDef& pd = projs[static_cast<size_t>(p)];
      const size_t k = pd.cols.size();
      if (use_exact_node) {
        struct ZEntry {
          double z;
          double g;
          double h;
        };
        std::vector<ZEntry> entries(static_cast<size_t>(cnt));
        bool all_finite = true;
        for (data_size_t i = 0; i < cnt; ++i) {
          const data_size_t row = row_at(i);
          double z = 0.0;
          for (size_t j = 0; j < k; ++j) {
            const Impl::ObColMeta& ci = get_col(pd.cols[j]);
            double v = ci.ValueAt(row);
            if (std::isnan(v)) v = ci.center;
            z += pd.wts_eff[j] * v;
          }
          if (!std::isfinite(z)) {
            all_finite = false;
            break;
          }
          entries[static_cast<size_t>(i)] = {
              z, static_cast<double>(gradients[row]), static_cast<double>(hessians[row])};
        }
        if (!all_finite) return;
        std::sort(entries.begin(), entries.end(),
                  [](const ZEntry& a, const ZEntry& b) { return a.z < b.z; });
        double lg = 0.0, lh = 0.0;
        double bg = kMinScore;
        double bthr = 0.0;
        for (data_size_t i = 0; i + 1 < cnt; ++i) {
          lg += entries[static_cast<size_t>(i)].g;
          lh += entries[static_cast<size_t>(i)].h;
          const double zi = entries[static_cast<size_t>(i)].z;
          const double znext = entries[static_cast<size_t>(i + 1)].z;
          if (zi == znext) continue;
          const data_size_t lc = i + 1;
          const data_size_t rc = cnt - lc;
          const double rh = ls.sum_h - lh;
          if (lc < config->min_data_in_leaf || rc < config->min_data_in_leaf ||
              lh < config->min_sum_hessian_in_leaf || rh < config->min_sum_hessian_in_leaf) {
            continue;
          }
          const double rg = ls.sum_g - lg;
          const double delta = ObLeafGain(lg, lh, lc, ls.output, true, config) +
                               ObLeafGain(rg, rh, rc, ls.output, true, config) - ls.gain;
          if (delta > config->min_gain_to_split && delta > bg) {
            bg = delta;
            double thr = 0.5 * zi + 0.5 * znext;
            if (!std::isfinite(thr) || !(thr >= zi && thr < znext)) thr = zi;
            bthr = thr;
          }
        }
        if (bg > kMinScore) {
          best_gains[static_cast<size_t>(p)] = bg;
          best_thrs[static_cast<size_t>(p)] = bthr;
        }
        return;
      }

      std::vector<double> zvals(static_cast<size_t>(cnt));
      double z_min = std::numeric_limits<double>::infinity();
      double z_max = -std::numeric_limits<double>::infinity();
      bool all_finite = true;
      for (data_size_t i = 0; i < cnt; ++i) {
        const data_size_t row = row_at(i);
        double z = 0.0;
        for (size_t j = 0; j < k; ++j) {
          const Impl::ObColMeta& ci = get_col(pd.cols[j]);
          double v = ci.ValueAt(row);
          if (std::isnan(v)) v = ci.center;
          z += pd.wts_eff[j] * v;
        }
        zvals[static_cast<size_t>(i)] = z;
        if (!std::isfinite(z)) {
          all_finite = false;
          break;
        }
        if (z < z_min) z_min = z;
        if (z > z_max) z_max = z;
      }
      if (!all_finite) return;
      const double span = z_max - z_min;
      if (!std::isfinite(span) || !(span > 0.0)) return;
      const double inv_span = static_cast<double>(kObliqueHistBins - 1) / span;
      if (!std::isfinite(inv_span)) return;
      double hg[kObliqueHistBins] = {};
      double hh[kObliqueHistBins] = {};
      data_size_t hc[kObliqueHistBins] = {};
      double bin_max[kObliqueHistBins];
      double bin_min[kObliqueHistBins];
      for (int b = 0; b < kObliqueHistBins; ++b) {
        bin_max[b] = -std::numeric_limits<double>::infinity();
        bin_min[b] = std::numeric_limits<double>::infinity();
      }
      for (data_size_t i = 0; i < cnt; ++i) {
        const double z = zvals[static_cast<size_t>(i)];
        int b = static_cast<int>((z - z_min) * inv_span);
        if (b < 0) b = 0;
        if (b >= kObliqueHistBins) b = kObliqueHistBins - 1;
        const data_size_t row = row_at(i);
        hg[b] += static_cast<double>(gradients[row]);
        hh[b] += static_cast<double>(hessians[row]);
        ++hc[b];
        if (z > bin_max[b]) bin_max[b] = z;
        if (z < bin_min[b]) bin_min[b] = z;
      }
      double lg = 0.0, lh = 0.0;
      data_size_t lc = 0;
      double bg = kMinScore;
      int bb = -1;
      for (int b = 0; b < kObliqueHistBins - 1; ++b) {
        lg += hg[b];
        lh += hh[b];
        lc += hc[b];
        const data_size_t rc = cnt - lc;
        const double rh = ls.sum_h - lh;
        if (lc < config->min_data_in_leaf || rc < config->min_data_in_leaf ||
            lh < config->min_sum_hessian_in_leaf || rh < config->min_sum_hessian_in_leaf) {
          continue;
        }
        const double rg = ls.sum_g - lg;
        const double delta = ObLeafGain(lg, lh, lc, ls.output, true, config) +
                             ObLeafGain(rg, rh, rc, ls.output, true, config) - ls.gain;
        if (delta > config->min_gain_to_split && delta > bg) {
          bg = delta;
          bb = b;
        }
      }
      if (bb >= 0) {
        double left_max = -std::numeric_limits<double>::infinity();
        for (int b = 0; b <= bb; ++b) {
          if (hc[b] > 0 && bin_max[b] > left_max) left_max = bin_max[b];
        }
        double right_min = std::numeric_limits<double>::infinity();
        for (int b = bb + 1; b < kObliqueHistBins; ++b) {
          if (hc[b] > 0 && bin_min[b] < right_min) right_min = bin_min[b];
        }
        double thr = 0.5 * left_max + 0.5 * right_min;
        if (!std::isfinite(thr) || !(thr >= left_max && thr < right_min)) thr = left_max;
        best_gains[static_cast<size_t>(p)] = bg;
        best_thrs[static_cast<size_t>(p)] = thr;
      }
    };

    if (can_gpu_ob && !use_exact_node && cnt >= kObliqueGpuMinRows) {
      // Metal GPU binned projection minmax + 128-bin histograms in 1 command buffer!
      // Columns are centered by gpu_center on upload so dot(w, x) = dot(w, x - c) + dot(w, c);
      // projections touching unsafe f64 columns or collapsing to zero span on GPU fall back to f64 CPU.
      std::vector<int> gpu_projs;
      std::vector<double> gpu_offsets;
      std::vector<uint8_t> gpu_has_f64;
      std::vector<int> cpu_fallback_projs;
      gpu_projs.reserve(static_cast<size_t>(n_total));
      gpu_offsets.reserve(static_cast<size_t>(n_total));
      gpu_has_f64.reserve(static_cast<size_t>(n_total));

      std::vector<uint32_t> p_off;
      std::vector<uint32_t> p_len;
      std::vector<uint32_t> t_cols;
      std::vector<float> t_wts;
      std::vector<float> t_centers;
      p_off.reserve(static_cast<size_t>(n_total));
      p_len.reserve(static_cast<size_t>(n_total));

      for (int p = 0; p < n_total; ++p) {
        const auto& pd = projs[static_cast<size_t>(p)];
        bool proj_needs_f64 = false;
        bool has_f64 = false;
        double offset_d = 0.0;
        for (size_t j = 0; j < pd.cols.size(); ++j) {
          const int tree_slot = pd.cols[j];
          const int raw_col_idx = tree_col_indices[static_cast<size_t>(tree_slot)];
          const Impl::ObColMeta& cm = impl_->ob_all_cols[static_cast<size_t>(raw_col_idx)];
          const double w = pd.wts_eff[j];
          const float wf = static_cast<float>(w);
          const double term_span = std::fabs(w) * cm.gpu_span;
          if (cm.raw_col_d != nullptr) has_f64 = true;
          offset_d += w * cm.gpu_center;
          if (cm.needs_f64 || !std::isfinite(wf) || (w != 0.0 && wf == 0.0f) ||
              !std::isfinite(term_span) || term_span > 1e18 || (term_span > 0.0 && term_span < 1e-30)) {
            proj_needs_f64 = true;
            break;
          }
        }
        if (proj_needs_f64 || !std::isfinite(offset_d)) {
          cpu_fallback_projs.push_back(p);
          continue;
        }
        gpu_projs.push_back(p);
        gpu_offsets.push_back(offset_d);
        gpu_has_f64.push_back(has_f64 ? 1u : 0u);
        p_off.push_back(static_cast<uint32_t>(t_cols.size()));
        p_len.push_back(static_cast<uint32_t>(pd.cols.size()));
        for (size_t j = 0; j < pd.cols.size(); ++j) {
          const int tree_slot = pd.cols[j];
          const int raw_col_idx = tree_col_indices[static_cast<size_t>(tree_slot)];
          const Impl::ObColMeta& cm = impl_->ob_all_cols[static_cast<size_t>(raw_col_idx)];
          t_cols.push_back(static_cast<uint32_t>(raw_col_idx));
          t_wts.push_back(static_cast<float>(pd.wts_eff[j]));
          t_centers.push_back(static_cast<float>(cm.center - cm.gpu_center));
        }
      }

      const int n_gpu = static_cast<int>(gpu_projs.size());
      if (n_gpu > 0) {
        const size_t n_terms_tot = std::max<size_t>(1, t_cols.size());
        const size_t hist_cells = static_cast<size_t>(n_gpu) * kObliqueHistBins;

        EnsureSharedBuf(impl_->dev, impl_->ob_proj_offsets_buf, static_cast<size_t>(n_gpu) * sizeof(uint32_t));
        EnsureSharedBuf(impl_->dev, impl_->ob_proj_lens_buf, static_cast<size_t>(n_gpu) * sizeof(uint32_t));
        EnsureSharedBuf(impl_->dev, impl_->ob_term_cols_buf, n_terms_tot * sizeof(uint32_t));
        EnsureSharedBuf(impl_->dev, impl_->ob_term_wts_buf, n_terms_tot * sizeof(float));
        EnsureSharedBuf(impl_->dev, impl_->ob_term_centers_buf, n_terms_tot * sizeof(float));
        EnsureSharedBuf(impl_->dev, impl_->ob_zmin_buf, static_cast<size_t>(n_gpu) * sizeof(float));
        EnsureSharedBuf(impl_->dev, impl_->ob_zmax_buf, static_cast<size_t>(n_gpu) * sizeof(float));
        EnsureSharedBuf(impl_->dev, impl_->ob_nonfin_buf, static_cast<size_t>(n_gpu) * sizeof(uint32_t));
        EnsureSharedBuf(impl_->dev, impl_->ob_hist_g_buf, hist_cells * sizeof(int32_t));
        EnsureSharedBuf(impl_->dev, impl_->ob_hist_h_buf, hist_cells * sizeof(int32_t));
        EnsureSharedBuf(impl_->dev, impl_->ob_hist_c_buf, hist_cells * sizeof(uint32_t));
        EnsureSharedBuf(impl_->dev, impl_->ob_hist_bmin_buf, hist_cells * sizeof(uint32_t));
        EnsureSharedBuf(impl_->dev, impl_->ob_hist_bmax_buf, hist_cells * sizeof(uint32_t));

        std::memcpy(impl_->ob_proj_offsets_buf.contents, p_off.data(), p_off.size() * sizeof(uint32_t));
        std::memcpy(impl_->ob_proj_lens_buf.contents, p_len.data(), p_len.size() * sizeof(uint32_t));
        if (!t_cols.empty()) {
          std::memcpy(impl_->ob_term_cols_buf.contents, t_cols.data(), t_cols.size() * sizeof(uint32_t));
          std::memcpy(impl_->ob_term_wts_buf.contents, t_wts.data(), t_wts.size() * sizeof(float));
          std::memcpy(impl_->ob_term_centers_buf.contents, t_centers.data(), t_centers.size() * sizeof(float));
        }

        @autoreleasepool {
          id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
          id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
          [blit fillBuffer:impl_->ob_hist_g_buf range:NSMakeRange(0, hist_cells * 4ULL) value:0];
          [blit fillBuffer:impl_->ob_hist_h_buf range:NSMakeRange(0, hist_cells * 4ULL) value:0];
          [blit fillBuffer:impl_->ob_hist_c_buf range:NSMakeRange(0, hist_cells * 4ULL) value:0];
          [blit fillBuffer:impl_->ob_hist_bmin_buf range:NSMakeRange(0, hist_cells * 4ULL) value:0xFF];
          [blit fillBuffer:impl_->ob_hist_bmax_buf range:NSMakeRange(0, hist_cells * 4ULL) value:0x00];
          [blit endEncoding];

          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          MetalObliqueMinMaxParams mp{};
          mp.begin = static_cast<uint32_t>(begin);
          mp.count = static_cast<uint32_t>(cnt);
          mp.N_pad = impl_->ob_n_pad;
          mp.num_projs = static_cast<uint32_t>(n_gpu);
          mp.implicit_iota = is_iota ? 1u : 0u;
          [enc setComputePipelineState:impl_->pso_oblique_minmax];
          [enc setBuffer:impl_->ob_raw_f32_buf offset:0 atIndex:0];
          [enc setBuffer:(__bridge id<MTLBuffer>)indices_a_buf offset:0 atIndex:1];
          [enc setBuffer:impl_->ob_proj_offsets_buf offset:0 atIndex:2];
          [enc setBuffer:impl_->ob_proj_lens_buf offset:0 atIndex:3];
          [enc setBuffer:impl_->ob_term_cols_buf offset:0 atIndex:4];
          [enc setBuffer:impl_->ob_term_wts_buf offset:0 atIndex:5];
          [enc setBuffer:impl_->ob_term_centers_buf offset:0 atIndex:6];
          [enc setBuffer:impl_->ob_zmin_buf offset:0 atIndex:7];
          [enc setBuffer:impl_->ob_zmax_buf offset:0 atIndex:8];
          [enc setBuffer:impl_->ob_nonfin_buf offset:0 atIndex:9];
          [enc setBytes:&mp length:sizeof(mp) atIndex:10];
          [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(n_gpu), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

          const uint32_t blocks = std::max<uint32_t>(
              1u, std::min<uint32_t>(16u, static_cast<uint32_t>((cnt + 8191) / 8192)));
          MetalObliqueHistParams hp{};
          hp.begin = static_cast<uint32_t>(begin);
          hp.count = static_cast<uint32_t>(cnt);
          hp.N_pad = impl_->ob_n_pad;
          hp.num_projs = static_cast<uint32_t>(n_gpu);
          hp.blocks_per_proj = blocks;
          hp.implicit_iota = is_iota ? 1u : 0u;
          hp.const_hess = is_constant_hessian ? 1u : 0u;
          [enc setComputePipelineState:impl_->pso_oblique_hist128];
          [enc setBuffer:impl_->ob_raw_f32_buf offset:0 atIndex:0];
          [enc setBuffer:impl_->ob_gh_buf offset:0 atIndex:1];
          [enc setBuffer:(__bridge id<MTLBuffer>)indices_a_buf offset:0 atIndex:2];
          [enc setBuffer:impl_->ob_proj_offsets_buf offset:0 atIndex:3];
          [enc setBuffer:impl_->ob_proj_lens_buf offset:0 atIndex:4];
          [enc setBuffer:impl_->ob_term_cols_buf offset:0 atIndex:5];
          [enc setBuffer:impl_->ob_term_wts_buf offset:0 atIndex:6];
          [enc setBuffer:impl_->ob_term_centers_buf offset:0 atIndex:7];
          [enc setBuffer:impl_->ob_zmin_buf offset:0 atIndex:8];
          [enc setBuffer:impl_->ob_zmax_buf offset:0 atIndex:9];
          [enc setBuffer:impl_->ob_nonfin_buf offset:0 atIndex:10];
          [enc setBuffer:impl_->ob_hist_g_buf offset:0 atIndex:11];
          [enc setBuffer:impl_->ob_hist_h_buf offset:0 atIndex:12];
          [enc setBuffer:impl_->ob_hist_c_buf offset:0 atIndex:13];
          [enc setBuffer:impl_->ob_hist_bmin_buf offset:0 atIndex:14];
          [enc setBuffer:impl_->ob_hist_bmax_buf offset:0 atIndex:15];
          [enc setBytes:&hp length:sizeof(hp) atIndex:16];
          [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(n_gpu) * blocks, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          CheckMetalCmdBuf(cb, "TrainSparseObliqueMetal");
        }

        const float* zmin_ptr = reinterpret_cast<const float*>(impl_->ob_zmin_buf.contents);
        const float* zmax_ptr = reinterpret_cast<const float*>(impl_->ob_zmax_buf.contents);
        const uint32_t* nf_ptr = reinterpret_cast<const uint32_t*>(impl_->ob_nonfin_buf.contents);
        const int32_t* hg_ptr = reinterpret_cast<const int32_t*>(impl_->ob_hist_g_buf.contents);
        const int32_t* hh_ptr = reinterpret_cast<const int32_t*>(impl_->ob_hist_h_buf.contents);
        const uint32_t* hc_ptr = reinterpret_cast<const uint32_t*>(impl_->ob_hist_c_buf.contents);
        const uint32_t* bmin_ptr = reinterpret_cast<const uint32_t*>(impl_->ob_hist_bmin_buf.contents);
        const uint32_t* bmax_ptr = reinterpret_cast<const uint32_t*>(impl_->ob_hist_bmax_buf.contents);

        for (int g = 0; g < n_gpu; ++g) {
          const int orig_p = gpu_projs[static_cast<size_t>(g)];
          const float span_g = zmax_ptr[g] - zmin_ptr[g];
          if (nf_ptr[g] != 0u || !std::isfinite(span_g) || !(span_g > 0.0f)) {
            if (gpu_has_f64[static_cast<size_t>(g)] != 0u) {
              cpu_fallback_projs.push_back(orig_p);
            }
            continue;
          }
          const size_t base = static_cast<size_t>(g) * kObliqueHistBins;
          double lg = 0.0, lh = 0.0;
          data_size_t lc = 0;
          double bg = kMinScore;
          int bb = -1;
          for (int b = 0; b < kObliqueHistBins - 1; ++b) {
            lg += static_cast<double>(hg_ptr[base + b]) * inv_scale_g;
            lh += static_cast<double>(hh_ptr[base + b]) * inv_scale_h;
            lc += static_cast<data_size_t>(hc_ptr[base + b]);
            const data_size_t rc = cnt - lc;
            const double rh = ls.sum_h - lh;
            if (lc < config->min_data_in_leaf || rc < config->min_data_in_leaf ||
                lh < config->min_sum_hessian_in_leaf || rh < config->min_sum_hessian_in_leaf) {
              continue;
            }
            const double rg = ls.sum_g - lg;
            const double delta = ObLeafGain(lg, lh, lc, ls.output, true, config) +
                                 ObLeafGain(rg, rh, rc, ls.output, true, config) - ls.gain;
            if (delta > config->min_gain_to_split && delta > bg) {
              bg = delta;
              bb = b;
            }
          }
          if (bb >= 0) {
            double left_max = -std::numeric_limits<double>::infinity();
            for (int b = 0; b <= bb; ++b) {
              if (hc_ptr[base + b] > 0u) {
                const double mx = static_cast<double>(OrderedUintToFloat(bmax_ptr[base + b]));
                if (mx > left_max) left_max = mx;
              }
            }
            double right_min = std::numeric_limits<double>::infinity();
            for (int b = bb + 1; b < kObliqueHistBins; ++b) {
              if (hc_ptr[base + b] > 0u) {
                const double mn = static_cast<double>(OrderedUintToFloat(bmin_ptr[base + b]));
                if (mn < right_min) right_min = mn;
              }
            }
            const double lmax_d = left_max + gpu_offsets[static_cast<size_t>(g)];
            const double rmin_d = right_min + gpu_offsets[static_cast<size_t>(g)];
            if (!(rmin_d > lmax_d) && gpu_has_f64[static_cast<size_t>(g)] != 0u) {
              cpu_fallback_projs.push_back(orig_p);
              continue;
            }
            double thr = 0.5 * lmax_d + 0.5 * rmin_d;
            if (!std::isfinite(thr) || !(thr >= lmax_d && thr < rmin_d)) {
              thr = lmax_d;
            }
            best_gains[static_cast<size_t>(orig_p)] = bg;
            best_thrs[static_cast<size_t>(orig_p)] = thr;
          }
        }
      }

      if (!cpu_fallback_projs.empty()) {
        const int n_fb = static_cast<int>(cpu_fallback_projs.size());
        #pragma omp parallel for num_threads(eval_threads) schedule(dynamic, 1) if (n_fb >= 4 && eval_threads > 1)
        for (int fi = 0; fi < n_fb; ++fi) {
          eval_cpu_proj(cpu_fallback_projs[static_cast<size_t>(fi)]);
        }
      }
    } else {
      // Exact sort/scan or small-leaf (< 512 rows) CPU evaluation (zero GPU launch latency + exact parity)
      #pragma omp parallel for num_threads(eval_threads) schedule(dynamic, 1) if (n_total >= 4 && eval_threads > 1)
      for (int p = 0; p < n_total; ++p) {
        eval_cpu_proj(p);
      }
    }

    int win_p = -1;
    double win_g = kMinScore;
    for (int p = 0; p < n_total; ++p) {
      if (best_gains[static_cast<size_t>(p)] > win_g) {
        win_g = best_gains[static_cast<size_t>(p)];
        win_p = p;
      }
    }
    if (win_p >= 0 && win_g > config->min_gain_to_split) {
      ls.has_split = true;
      ls.split_gain = win_g;
      ls.threshold = best_thrs[static_cast<size_t>(win_p)];
      ls.split_col_slots = projs[static_cast<size_t>(win_p)].cols;
      ls.split_weights_eff = projs[static_cast<size_t>(win_p)].wts_eff;
      ls.split_weights_norm = projs[static_cast<size_t>(win_p)].wts_norm;
    }
  };

  eval_leaf(0);

  for (int split_idx = 0; split_idx < max_leaves - 1; ++split_idx) {
    int best_leaf = -1;
    double best_gain = kMinScore;
    for (int l = 0; l < static_cast<int>(leaves.size()); ++l) {
      if (leaves[static_cast<size_t>(l)].has_split && leaves[static_cast<size_t>(l)].split_gain > best_gain) {
        best_gain = leaves[static_cast<size_t>(l)].split_gain;
        best_leaf = l;
      }
    }
    if (best_leaf < 0 || !(best_gain > config->min_gain_to_split)) {
      break;
    }

    ObLeafState cur = leaves[static_cast<size_t>(best_leaf)];
    const data_size_t begin = (*leaf_begin)[static_cast<size_t>(best_leaf)];
    const data_size_t cnt = (*leaf_count)[static_cast<size_t>(best_leaf)];
    const bool is_iota = (*root_implicit_iota && best_leaf == 0);
    const size_t n_terms = cur.split_col_slots.size();

    auto eval_go_left = [&](data_size_t row) -> bool {
      double z = 0.0;
      for (size_t t = 0; t < n_terms; ++t) {
        const Impl::ObColMeta& ci = get_col(cur.split_col_slots[t]);
        double v = ci.ValueAt(row);
        if (std::isnan(v)) v = ci.center;
        z += cur.split_weights_eff[t] * v;
      }
      return z <= cur.threshold;
    };

    double lg = 0.0, lh = 0.0, rg = 0.0, rh = 0.0;
    data_size_t lc = 0, rc = 0;
    for (data_size_t i = 0; i < cnt; ++i) {
      const data_size_t row = is_iota ? (begin + i) : indices_a_ptr[begin + i];
      if (eval_go_left(row)) {
        lg += static_cast<double>(gradients[row]);
        lh += static_cast<double>(hessians[row]);
        ++lc;
      } else {
        rg += static_cast<double>(gradients[row]);
        rh += static_cast<double>(hessians[row]);
        ++rc;
      }
    }
    if (lc < config->min_data_in_leaf || rc < config->min_data_in_leaf ||
        lh < config->min_sum_hessian_in_leaf || rh < config->min_sum_hessian_in_leaf) {
      leaves[static_cast<size_t>(best_leaf)].has_split = false;
      continue;
    }

    const data_size_t part_lc = PartitionLeafIndices(
        indices_a_ptr + begin, cnt, scratch_indices, is_iota, indices_sorted_per_leaf, eval_go_left);
    CHECK_EQ(part_lc, lc);
    if (is_iota) {
      *root_implicit_iota = false;
    }

    std::vector<int> ob_real_feats(n_terms);
    std::vector<double> ob_eff_weights(n_terms);
    std::vector<double> ob_imputes(n_terms);
    int primary_slot = cur.split_col_slots[0];
    double max_abs_w = -1.0;
    for (size_t t = 0; t < n_terms; ++t) {
      const Impl::ObColMeta& ci = get_col(cur.split_col_slots[t]);
      const double w_norm = cur.split_weights_norm[t];
      ob_real_feats[t] = ci.real_feature;
      ob_eff_weights[t] = cur.split_weights_eff[t];
      ob_imputes[t] = ci.center;
      if (std::fabs(w_norm) > max_abs_w) {
        max_abs_w = std::fabs(w_norm);
        primary_slot = cur.split_col_slots[t];
      }
    }

    const double lout = ObLeafOutput(lg, lh, lc, cur.output, true, config);
    const double rout = ObLeafOutput(rg, rh, rc, cur.output, true, config);
    const double lgain = ObLeafGain(lg, lh, lc, cur.output, true, config);
    const double rgain = ObLeafGain(rg, rh, rc, cur.output, true, config);
    const float node_gain = static_cast<float>(std::max(0.0, lgain + rgain - cur.gain));

    const int right_leaf = tree->SplitOblique(
        best_leaf, get_col(primary_slot).inner_feature, get_col(primary_slot).real_feature,
        ob_real_feats, ob_eff_weights, ob_imputes, cur.threshold,
        lout, rout, lc, rc, lh, rh, node_gain);

    (*leaf_begin)[static_cast<size_t>(best_leaf)] = begin;
    (*leaf_count)[static_cast<size_t>(best_leaf)] = lc;
    (*leaf_begin)[static_cast<size_t>(right_leaf)] = begin + lc;
    (*leaf_count)[static_cast<size_t>(right_leaf)] = rc;

    leaves[static_cast<size_t>(best_leaf)] = ObLeafState{
        cur.depth + 1, lg, lh, lc, lout, lgain, false, kMinScore, 0.0, {}, {}, {}};
    leaves.push_back(ObLeafState{
        cur.depth + 1, rg, rh, rc, rout, rgain, false, kMinScore, 0.0, {}, {}, {}});

    if (static_cast<int>(leaves.size()) < max_leaves) {
      eval_leaf(best_leaf);
      eval_leaf(right_leaf);
    }
  }

  int cd = 0;
  for (int i = 0; i < tree->num_leaves(); ++i) {
    cd = std::max(cd, tree->leaf_depth(i));
  }
  if (out_cur_depth != nullptr) *out_cur_depth = cd;
}

}  // namespace metal
}  // namespace Falcata

#endif  // USE_METAL
