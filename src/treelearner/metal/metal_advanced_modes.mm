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

constexpr const char* kMetalAdvLibKey = "falcata_advanced_modes_v2";
constexpr uint32_t kEraTgMaxCells = 2048u;
constexpr int kEraGpuScoreMaxBuckets = 64;
constexpr size_t kMaxEraHistBytes = 256ULL * 1024ULL * 1024ULL;
constexpr int kObliqueHistBins = 128;
constexpr data_size_t kObliqueGpuMinRows = 512;

inline void EnsureBufWithMode(id<MTLDevice> dev, __strong id<MTLBuffer>& buf, size_t bytes,
                              MTLResourceOptions opts, const char* kind) {
  const size_t need = std::max<size_t>(bytes, 64ULL);
  const MTLStorageMode want_mode =
      ((opts & MTLResourceStorageModeMask) == MTLResourceStorageModePrivate)
          ? MTLStorageModePrivate
          : MTLStorageModeShared;
  if (buf == nil || buf.length < need || buf.storageMode != want_mode) {
    buf = [dev newBufferWithLength:need options:opts];
    if (buf == nil) {
      Log::Fatal("MetalAdvancedModes: failed to allocate %zu bytes %s MTLBuffer.", need, kind);
    }
  }
}

inline void EnsureSharedBuf(id<MTLDevice> dev, __strong id<MTLBuffer>& buf, size_t bytes) {
  EnsureBufWithMode(dev, buf, bytes, MTLResourceStorageModeShared, "shared");
}

inline void EnsurePrivateBuf(id<MTLDevice> dev, __strong id<MTLBuffer>& buf, size_t bytes) {
  EnsureBufWithMode(dev, buf, bytes, MTLResourceStorageModePrivate, "private");
}

inline void DoubleToDDAdv(double x, float* hi, float* lo) {
  if (!std::isfinite(x)) {
    *hi = static_cast<float>(x);
    *lo = 0.0f;
    return;
  }
  const float h = static_cast<float>(x);
  if (!std::isfinite(h)) {
    *hi = h;
    *lo = 0.0f;
    return;
  }
  *hi = h;
  *lo = static_cast<float>(x - static_cast<double>(h));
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

struct MetalEraFeatMeta {
  uint num_bin;
  int skip_bin;
  int monotone_type;
  int inner_feature;
};

struct MetalEraEvalLeaf {
  uint hist_slot;
  uint node_count;
  float node_g_hi;
  float node_g_lo;
  float node_h_hi;
  float node_h_lo;
  float parent_out_hi;
  float parent_out_lo;
  float node_gain_hi;
  float node_gain_lo;
  float cmin_hi;
  float cmin_lo;
  float cmax_hi;
  float cmax_lo;
  uint pad0;
  uint pad1;
};

struct MetalEraScoreParams {
  uint num_eval_leaves;
  uint num_active;
  uint bin_stride;
  uint num_buckets;
  uint req_min_eras;
  uint mode;
  uint min_data_in_leaf;
  uint has_monotone;
  uint use_bynode;
  uint pad0;
  float inv_scale_g_hi;
  float inv_scale_g_lo;
  float inv_scale_h_hi;
  float inv_scale_h_lo;
  float lambda_l1;
  float lambda_l2;
  float max_delta_step;
  float path_smooth;
  float min_sum_hessian_hi;
  float min_sum_hessian_lo;
  float min_gain_to_split_hi;
  float min_gain_to_split_lo;
  float era_split_beta;
  float era_split_directional_power;
};

struct MetalEraSplitOut {
  float primary_hi;
  float primary_lo;
  float secondary_hi;
  float secondary_lo;
  float pooled_gain_hi;
  float pooled_gain_lo;
  uint threshold_bin;
  int left_g_i;
  int left_h_i;
  uint left_count;
  int default_left;
  int valid;
  int inner_feature;
  uint pad0;
  uint pad1;
  uint pad2;
};

struct MetalObliqueMinMaxParams {
  uint begin;
  uint count;
  uint N_pad;
  uint num_projs;
  uint blocks_per_proj;
  uint implicit_iota;
  uint pad0;
  uint pad1;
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

struct MetalObliqueScoreParams {
  uint num_projs;
  uint node_count;
  uint min_data_in_leaf;
  uint pad0;
  float node_g_hi;
  float node_g_lo;
  float node_h_hi;
  float node_h_lo;
  float parent_out_hi;
  float parent_out_lo;
  float node_gain_hi;
  float node_gain_lo;
  float inv_scale_g_hi;
  float inv_scale_g_lo;
  float inv_scale_h_hi;
  float inv_scale_h_lo;
  float lambda_l1;
  float lambda_l2;
  float max_delta_step;
  float path_smooth;
  float min_sum_hessian_hi;
  float min_sum_hessian_lo;
  float min_gain_to_split_hi;
  float min_gain_to_split_lo;
};

struct MetalObliqueSplitOut {
  float best_gain_hi;
  float best_gain_lo;
  float left_max;
  float right_min;
  int best_bin;
  uint nonfin_or_zero_span;
  uint pad0;
  uint pad1;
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
// 1. LOCAL IMPUTATION / RANDOM LOCAL IMPUTATION SPLIT FINDER (i32 & i64 histograms)
// ============================================================================
#define DEFINE_SPLIT_FIND_LOCAL_IMP_KERNEL(KERNEL_NAME, HIST_T) \
kernel void KERNEL_NAME( \
    device const HIST_T* hist_g [[buffer(0)]], \
    device const HIST_T* hist_h [[buffer(1)]], \
    device const uint* active_feats [[buffer(2)]], \
    device const MetalFeatMeta* feat_metas [[buffer(3)]], \
    device const MetalSplitLeafDesc* leaves [[buffer(4)]], \
    device MetalSplitOut* out [[buffer(5)]], \
    constant MetalLocalImpParams& p [[buffer(6)]], \
    uint tgid [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]]) \
{ \
  uint li = tgid / p.num_active; \
  uint act_idx = tgid % p.num_active; \
  if (li >= p.num_leaves) return; \
  uint feat = active_feats[act_idx]; \
  MetalFeatMeta fm = feat_metas[feat]; \
  device MetalSplitOut* dst = out + (ulong)li * p.num_active + act_idx; \
  if (fm.is_categorical != 0u) { \
    return; \
  } \
  MetalSplitLeafDesc ld = leaves[li]; \
  uint hist_f = (p.compact_active != 0u) ? act_idx : feat; \
  ulong base = ((ulong)ld.hist_slot * p.hist_stride + hist_f) * 256ul; \
  threadgroup long tg_g[256]; \
  threadgroup long tg_h[256]; \
  for (uint k = 0u; k < 8u; ++k) { \
    uint b = lane * 8u + k; \
    tg_g[b] = (b < fm.num_bin) ? (long)hist_g[base + b] : 0L; \
    tg_h[b] = (b < fm.num_bin) ? (long)hist_h[base + b] : 0L; \
  } \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  threadgroup long sh_tot_g; \
  threadgroup long sh_tot_h; \
  threadgroup long sh_mg; \
  threadgroup long sh_mh; \
  threadgroup float sh_imp_hi; \
  threadgroup float sh_imp_lo; \
  threadgroup float sh_obs_h_hi; \
  threadgroup float sh_obs_h_lo; \
  threadgroup int sh_mbin; \
  threadgroup int sh_last_thr; \
  threadgroup int sh_valid_feat; \
  threadgroup int sh_rand_thr; \
  threadgroup long sh_pref_g[256]; \
  threadgroup long sh_pref_h[256]; \
  threadgroup float r_ghi[32]; \
  threadgroup float r_glo[32]; \
  threadgroup int r_thr[32]; \
  threadgroup uint r_dl[32]; \
  threadgroup uint r_lc[32]; \
  threadgroup long r_lg[32]; \
  threadgroup long r_lh[32]; \
  split_find_local_imputation_body( \
      fm, ld, dst, p, lane, tg_g, tg_h, &sh_tot_g, &sh_tot_h, &sh_mg, &sh_mh, \
      &sh_imp_hi, &sh_imp_lo, &sh_obs_h_hi, &sh_obs_h_lo, &sh_mbin, &sh_last_thr, \
      &sh_valid_feat, &sh_rand_thr, sh_pref_g, sh_pref_h, \
      r_ghi, r_glo, r_thr, r_dl, r_lc, r_lg, r_lh); \
}

inline void split_find_local_imputation_body(
    MetalFeatMeta fm,
    MetalSplitLeafDesc ld,
    device MetalSplitOut* dst,
    constant MetalLocalImpParams& p,
    uint lane,
    threadgroup long* tg_g,
    threadgroup long* tg_h,
    threadgroup long* sh_tot_g_p,
    threadgroup long* sh_tot_h_p,
    threadgroup long* sh_mg_p,
    threadgroup long* sh_mh_p,
    threadgroup float* sh_imp_hi_p,
    threadgroup float* sh_imp_lo_p,
    threadgroup float* sh_obs_h_hi_p,
    threadgroup float* sh_obs_h_lo_p,
    threadgroup int* sh_mbin_p,
    threadgroup int* sh_last_thr_p,
    threadgroup int* sh_valid_feat_p,
    threadgroup int* sh_rand_thr_p,
    threadgroup long* sh_pref_g,
    threadgroup long* sh_pref_h,
    threadgroup float* r_ghi,
    threadgroup float* r_glo,
    threadgroup int* r_thr,
    threadgroup uint* r_dl,
    threadgroup uint* r_lc,
    threadgroup long* r_lg,
    threadgroup long* r_lh)
{
  threadgroup long& sh_tot_g = *sh_tot_g_p;
  threadgroup long& sh_tot_h = *sh_tot_h_p;
  threadgroup long& sh_mg = *sh_mg_p;
  threadgroup long& sh_mh = *sh_mh_p;
  threadgroup float& sh_imp_hi = *sh_imp_hi_p;
  threadgroup float& sh_imp_lo = *sh_imp_lo_p;
  threadgroup float& sh_obs_h_hi = *sh_obs_h_hi_p;
  threadgroup float& sh_obs_h_lo = *sh_obs_h_lo_p;
  threadgroup int& sh_mbin = *sh_mbin_p;
  threadgroup int& sh_last_thr = *sh_last_thr_p;
  threadgroup int& sh_valid_feat = *sh_valid_feat_p;
  threadgroup int& sh_rand_thr = *sh_rand_thr_p;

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
  const dd cnt_denom = dd_gt(tot_h_raw, kEps) ? tot_h_raw : tot_h;
  const dd cnt_factor = dd_div(dd_make((float)ld.num_data), cnt_denom);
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
    dd lh_raw = dd_mul(dd_from_long(lh_i), inv_sh);
    dd lh = dd_add(lh_raw, kEps);
    dd rg = dd_sub(tot_g, lg);
    dd rh = dd_sub(tot_h, lh);

    dd lc_f = dd_mul(lh_raw, cnt_factor);
    long lc_hi = (lc_f.hi > 0.0f || (lc_f.hi + lc_f.lo) > 0.0f) ? (long)lc_f.hi : 0L;
    float lc_rem = (lc_f.hi - (float)lc_hi) + lc_f.lo;
    long lc_long = (lc_f.hi > 0.0f || (lc_f.hi + lc_f.lo) > 0.0f) ? (lc_hi + (long)floor(lc_rem + 0.5f)) : 0L;
    uint lc = (lc_long < 0L) ? 0u : ((ulong)lc_long > (ulong)ld.num_data ? ld.num_data : (uint)lc_long);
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
      float gain_scale = fm.penalty * ((fm.monotone_type != 0) ? ld.mono_penalty : 1.0f);
      dd net = dd_mul(dd_sub(wg, min_gain_shift), dd_make(gain_scale));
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

DEFINE_SPLIT_FIND_LOCAL_IMP_KERNEL(split_find_local_imputation_i32, int)
DEFINE_SPLIT_FIND_LOCAL_IMP_KERNEL(split_find_local_imputation_long, long)
#undef DEFINE_SPLIT_FIND_LOCAL_IMP_KERNEL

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

inline dd dd_abs(dd a) { return (a.hi < 0.0f) ? dd_neg(a) : a; }

inline dd dd_fast_div(dd a, dd b) {
  float q1 = a.hi / b.hi;
  dd r = dd_sub(a, dd_mul(b, {q1, 0.0f}));
  float q2 = r.hi / b.hi;
  return dd_add({q1, 0.0f}, {q2, 0.0f});
}

inline dd dd_era_leaf_output(dd sum_g, dd sum_h, uint cnt, dd parent_out,
                             float l1, float l2, float max_delta, float path_smooth) {
  if (cnt == 0u) return parent_out;
  dd denom = dd_add(sum_h, dd_make(l2));
  if (!dd_gt(denom, {1e-15f, 0.0f})) {
    if (path_smooth > 1e-15f) {
      dd ps = dd_make(path_smooth);
      dd ratio = dd_fast_div(dd_make((float)cnt), ps);
      dd denom_ps = dd_add(ratio, dd_make(1.0f));
      return dd_fast_div(parent_out, denom_ps);
    }
    return {0.0f, 0.0f};
  }
  dd g = (l1 > 0.0f) ? dd_threshold_l1(sum_g, l1) : sum_g;
  dd ret = dd_fast_div(dd_neg(g), denom);
  if (max_delta > 0.0f) {
    dd md = dd_make(max_delta);
    dd nmd = dd_make(-max_delta);
    if (dd_gt(ret, md)) ret = md;
    else if (dd_gt(nmd, ret)) ret = nmd;
  }
  if (path_smooth > 1e-15f) {
    dd ps = dd_make(path_smooth);
    dd ratio = dd_fast_div(dd_make((float)cnt), ps);
    dd denom_ps = dd_add(ratio, dd_make(1.0f));
    dd t1 = dd_fast_div(dd_mul(ret, ratio), denom_ps);
    dd t2 = dd_fast_div(parent_out, denom_ps);
    ret = dd_add(t1, t2);
  }
  return ret;
}

inline dd dd_era_leaf_gain_given_output(dd sum_g, dd sum_h, float l1, float l2, dd out) {
  dd denom = dd_add(sum_h, dd_make(l2));
  if (!dd_gt(denom, {1e-15f, 0.0f})) return {0.0f, 0.0f};
  dd g = (l1 > 0.0f) ? dd_threshold_l1(sum_g, l1) : sum_g;
  dd term1 = dd_mul(dd_make(2.0f), dd_mul(g, out));
  dd term2 = dd_mul(denom, dd_mul(out, out));
  return dd_neg(dd_add(term1, term2));
}

inline dd dd_era_leaf_gain(dd sum_g, dd sum_h, uint cnt, dd parent_out,
                           float l1, float l2, float max_delta, float path_smooth) {
  if (cnt == 0u) return {0.0f, 0.0f};
  dd denom = dd_add(sum_h, dd_make(l2));
  if (!dd_gt(denom, {1e-15f, 0.0f})) return {0.0f, 0.0f};
  if (!(max_delta > 0.0f) && !(path_smooth > 1e-15f)) {
    dd g = (l1 > 0.0f) ? dd_threshold_l1(sum_g, l1) : sum_g;
    return dd_fast_div(dd_mul(g, g), denom);
  }
  dd out = dd_era_leaf_output(sum_g, sum_h, cnt, parent_out, l1, l2, max_delta, path_smooth);
  return dd_era_leaf_gain_given_output(sum_g, sum_h, l1, l2, out);
}

inline bool era_cand_is_better(dd a_prim, dd a_sec, dd a_pool, uint a_thr, int a_dl,
                               int b_valid, dd b_prim, dd b_sec, dd b_pool, uint b_thr, int b_dl) {
  if (b_valid == 0) return true;
  if (!dd_eq(a_prim, b_prim)) return dd_gt(a_prim, b_prim);
  if (!dd_eq(a_sec, b_sec)) return dd_gt(a_sec, b_sec);
  if (!dd_eq(a_pool, b_pool)) return dd_gt(a_pool, b_pool);
  if (a_thr != b_thr) return a_thr < b_thr;
  return a_dl > b_dl;
}

// Bin-parallel GPU Era-Split Scorer (tg_size = 256: 1 thread per bin, 1 TG per (leaf, feat, sweep))
// Handles kMean (1), kDirectional (3), kDirectionalGain (4) with zero register-array spills.
kernel void era_score_splits_i32(
    device const int* hist_g [[buffer(0)]],
    device const int* hist_h [[buffer(1)]],
    device const uint* hist_c [[buffer(2)]],
    device const MetalEraFeatMeta* feat_metas [[buffer(3)]],
    device const MetalEraEvalLeaf* eval_leaves [[buffer(4)]],
    device const uchar* bynode_mask [[buffer(5)]],
    device MetalEraSplitOut* out [[buffer(6)]],
    constant MetalEraScoreParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
  uint sweep = tgid & 1u;
  uint pair = tgid >> 1;
  uint li = pair / p.num_active;
  uint act_idx = pair % p.num_active;
  if (li >= p.num_eval_leaves) return;

  device MetalEraSplitOut* dst = out + tgid;
  MetalEraFeatMeta fm = feat_metas[act_idx];

  int skip_bin = fm.skip_bin;
  int B = (int)fm.num_bin;
  int last_bin = B - 2;
  if ((sweep == 1u && skip_bin < 0) || last_bin < 0 ||
      (p.use_bynode != 0u && bynode_mask[(ulong)li * p.num_active + act_idx] == 0u)) {
    if (tid == 0u) {
      dst->valid = 0;
      dst->inner_feature = fm.inner_feature;
    }
    return;
  }

  MetalEraEvalLeaf ld = eval_leaves[li];
  ulong cells_per_feat = (ulong)p.bin_stride * (ulong)p.num_buckets;
  ulong cells_per_leaf = (ulong)p.num_active * cells_per_feat;
  ulong f_base = (ulong)ld.hist_slot * cells_per_leaf + (ulong)act_idx * cells_per_feat;

  const dd inv_sg = {p.inv_scale_g_hi, p.inv_scale_g_lo};
  const dd inv_sh = {p.inv_scale_h_hi, p.inv_scale_h_lo};
  const dd node_g = {ld.node_g_hi, ld.node_g_lo};
  const dd node_h = {ld.node_h_hi, ld.node_h_lo};
  const dd parent_out = {ld.parent_out_hi, ld.parent_out_lo};
  const dd node_gain = {ld.node_gain_hi, ld.node_gain_lo};
  const dd cmin = {ld.cmin_hi, ld.cmin_lo};
  const dd cmax = {ld.cmax_hi, ld.cmax_lo};
  const dd min_hess_dd = {p.min_sum_hessian_hi, p.min_sum_hessian_lo};
  const dd min_gain_dd = {p.min_gain_to_split_hi, p.min_gain_to_split_lo};
  const dd kEps = {1e-15f, 0.0f};
  const dd kZero = {0.0f, 0.0f};

  const int default_left = (sweep == 0u) ? 1 : 0;
  const bool in_range = ((int)tid < B);
  const bool is_skip = (skip_bin >= 0 && (int)tid == skip_bin);
  const bool eval_bin = ((int)tid <= last_bin);

  threadgroup int sh_sg_g[2][8];
  threadgroup int sh_sg_h[2][8];
  threadgroup uint sh_sg_c[2][8];
  threadgroup int sh_sk_g[2];
  threadgroup int sh_sk_h[2];
  threadgroup uint sh_sk_c[2];

  int pool_lg_i = 0;
  int pool_lh_i = 0;
  uint pool_lc = 0u;
  int act_cnt = 0;
  int sum_dir = 0;
  dd sum_gnorm = kZero;

  for (uint e = 0u; e < p.num_buckets; ++e) {
    uint buf = e & 1u;
    int hg = 0;
    int hh = 0;
    uint hc = 0u;
    if (in_range) {
      ulong idx = f_base + (ulong)tid * p.num_buckets + e;
      hg = hist_g[idx];
      hh = hist_h[idx];
      hc = hist_c[idx];
    }
    if (is_skip) {
      sh_sk_g[buf] = hg;
      sh_sk_h[buf] = hh;
      sh_sk_c[buf] = hc;
      hg = 0;
      hh = 0;
      hc = 0u;
    }

    int pg = simd_prefix_inclusive_sum(hg);
    int ph = simd_prefix_inclusive_sum(hh);
    uint pc = simd_prefix_inclusive_sum(hc);
    if (lane == 31u) {
      sh_sg_g[buf][sg] = pg;
      sh_sg_h[buf][sg] = ph;
      sh_sg_c[buf][sg] = pc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int off_g = 0;
    int off_h = 0;
    uint off_c = 0u;
    int tot_gi = 0;
    int tot_hi = 0;
    uint tot_ci = 0u;
    for (uint s = 0u; s < 8u; ++s) {
      int sgv = sh_sg_g[buf][s];
      int shv = sh_sg_h[buf][s];
      uint scv = sh_sg_c[buf][s];
      if (s < sg) {
        off_g += sgv;
        off_h += shv;
        off_c += scv;
      }
      tot_gi += sgv;
      tot_hi += shv;
      tot_ci += scv;
    }
    int lg_i = pg + off_g;
    int lh_i = ph + off_h;
    uint lc = pc + off_c;
    if (skip_bin >= 0) {
      int skg = sh_sk_g[buf];
      int skh = sh_sk_h[buf];
      uint skc = sh_sk_c[buf];
      tot_gi += skg;
      tot_hi += skh;
      tot_ci += skc;
      if (default_left != 0) {
        lg_i += skg;
        lh_i += skh;
        lc += skc;
      }
    }

    pool_lg_i += lg_i;
    pool_lh_i += lh_i;
    pool_lc += lc;

    if (eval_bin) {
      uint erc = tot_ci - lc;
      if (lc > 0u && erc > 0u) {
        dd tot_hd = dd_mul(dd_from_long((long)tot_hi), inv_sh);
        dd elh = dd_mul(dd_from_long((long)lh_i), inv_sh);
        dd erh = dd_sub(tot_hd, elh);
        if (dd_gt(elh, kEps) && dd_gt(erh, kEps)) {
          dd tot_gd = dd_mul(dd_from_long((long)tot_gi), inv_sg);
          dd elg = dd_mul(dd_from_long((long)lg_i), inv_sg);
          dd erg = dd_sub(tot_gd, elg);
          dd era_par_gain = dd_era_leaf_gain(tot_gd, tot_hd, tot_ci, parent_out,
                                             p.lambda_l1, p.lambda_l2, p.max_delta_step, p.path_smooth);
          dd elout = dd_era_leaf_output(elg, elh, lc, parent_out,
                                        p.lambda_l1, p.lambda_l2, p.max_delta_step, p.path_smooth);
          dd erout = dd_era_leaf_output(erg, erh, erc, parent_out,
                                        p.lambda_l1, p.lambda_l2, p.max_delta_step, p.path_smooth);
          dd elg_v = dd_era_leaf_gain(elg, elh, lc, parent_out,
                                      p.lambda_l1, p.lambda_l2, p.max_delta_step, p.path_smooth);
          dd erg_v = dd_era_leaf_gain(erg, erh, erc, parent_out,
                                      p.lambda_l1, p.lambda_l2, p.max_delta_step, p.path_smooth);
          dd egain = dd_sub(dd_add(elg_v, erg_v), era_par_gain);
          if (!dd_gt(egain, kZero)) egain = kZero;
          dd h_denom = dd_gt(tot_hd, kEps) ? tot_hd : kEps;
          sum_gnorm = dd_add(sum_gnorm, dd_fast_div(egain, h_denom));
          if (p.mode != 1u) {
            dd abs_l = dd_abs(elout);
            dd abs_r = dd_abs(erout);
            dd max_abs = dd_gt(abs_l, abs_r) ? abs_l : abs_r;
            dd dir_tol = dd_mul(dd_make(1e-12f), max_abs);
            if (dd_gt(elout, dd_add(erout, dir_tol))) {
              sum_dir += 1;
            } else if (dd_gt(dd_sub(erout, dir_tol), elout)) {
              sum_dir -= 1;
            }
          }
          act_cnt += 1;
        }
      }
    }
  }

  int my_valid = 0;
  dd my_prim = {-INFINITY, 0.0f};
  dd my_sec = {-INFINITY, 0.0f};
  dd my_pool = {-INFINITY, 0.0f};

  if (eval_bin && act_cnt >= (int)p.req_min_eras) {
    uint pool_rc = ld.node_count - pool_lc;
    if (pool_lc >= p.min_data_in_leaf && pool_rc >= p.min_data_in_leaf) {
      dd pool_lg = dd_mul(dd_from_long((long)pool_lg_i), inv_sg);
      dd pool_lh = dd_mul(dd_from_long((long)pool_lh_i), inv_sh);
      dd pool_rg = dd_sub(node_g, pool_lg);
      dd pool_rh = dd_sub(node_h, pool_lh);
      if (!dd_gt(min_hess_dd, pool_lh) && !dd_gt(min_hess_dd, pool_rh)) {
        dd lout = dd_era_leaf_output(pool_lg, pool_lh, pool_lc, parent_out,
                                     p.lambda_l1, p.lambda_l2, p.max_delta_step, p.path_smooth);
        dd rout = dd_era_leaf_output(pool_rg, pool_rh, pool_rc, parent_out,
                                     p.lambda_l1, p.lambda_l2, p.max_delta_step, p.path_smooth);
        if (p.has_monotone != 0u) {
          if (dd_gt(cmin, lout)) lout = cmin;
          if (dd_gt(lout, cmax)) lout = cmax;
          if (dd_gt(cmin, rout)) rout = cmin;
          if (dd_gt(rout, cmax)) rout = cmax;
        }
        bool mono_ok = !((fm.monotone_type > 0 && dd_gt(lout, rout)) ||
                         (fm.monotone_type < 0 && dd_gt(rout, lout)));
        if (mono_ok) {
          dd lgain = (p.has_monotone != 0u)
                         ? dd_era_leaf_gain_given_output(pool_lg, pool_lh, p.lambda_l1, p.lambda_l2, lout)
                         : dd_era_leaf_gain(pool_lg, pool_lh, pool_lc, parent_out,
                                            p.lambda_l1, p.lambda_l2, p.max_delta_step, p.path_smooth);
          dd rgain = (p.has_monotone != 0u)
                         ? dd_era_leaf_gain_given_output(pool_rg, pool_rh, p.lambda_l1, p.lambda_l2, rout)
                         : dd_era_leaf_gain(pool_rg, pool_rh, pool_rc, parent_out,
                                            p.lambda_l1, p.lambda_l2, p.max_delta_step, p.path_smooth);
          dd pool_gain = dd_sub(dd_add(lgain, rgain), node_gain);
          if (dd_gt(pool_gain, min_gain_dd) && dd_gt(pool_gain, kZero)) {
            dd mean_gnorm = dd_fast_div(sum_gnorm, dd_make((float)act_cnt));
            dd mean_era_gain = dd_mul(mean_gnorm, node_h);
            bool score_ok = true;
            if (p.mode == 1u) {
              my_prim = mean_era_gain;
              my_sec = pool_gain;
            } else {
              dd abs_l = dd_abs(lout);
              dd abs_r = dd_abs(rout);
              dd max_abs = dd_gt(abs_l, abs_r) ? abs_l : abs_r;
              dd pool_tol = dd_mul(dd_make(1e-12f), max_abs);
              int pool_dir = dd_gt(lout, dd_add(rout, pool_tol))
                                 ? 1
                                 : (dd_gt(dd_sub(rout, pool_tol), lout) ? -1 : 0);
              if (pool_dir == 0 || pool_dir * sum_dir <= 0) {
                score_ok = false;
              } else {
                dd agreement = dd_fast_div(dd_make(fabs((float)sum_dir)), dd_make((float)act_cnt));
                if (p.mode == 3u) {
                  my_prim = agreement;
                  my_sec = mean_era_gain;
                } else {
                  float agr_f = agreement.hi + agreement.lo;
                  my_prim = dd_mul(mean_era_gain, dd_make(pow(agr_f, p.era_split_directional_power)));
                  my_sec = agreement;
                }
              }
            }
            if (score_ok && isfinite(my_prim.hi) && isfinite(my_prim.lo)) {
              my_pool = dd_sub(pool_gain, min_gain_dd);
              my_valid = 1;
            }
          }
        }
      }
    }
  }

  threadgroup int sh_v[256];
  threadgroup float sh_phi[256];
  threadgroup float sh_plo[256];
  threadgroup float sh_shi[256];
  threadgroup float sh_slo[256];
  threadgroup float sh_ghi[256];
  threadgroup float sh_glo[256];
  sh_v[tid] = my_valid;
  sh_phi[tid] = my_prim.hi;
  sh_plo[tid] = my_prim.lo;
  sh_shi[tid] = my_sec.hi;
  sh_slo[tid] = my_sec.lo;
  sh_ghi[tid] = my_pool.hi;
  sh_glo[tid] = my_pool.lo;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup int sh_sg_win[8];
  if (tid < 8u) {
    int win = -1;
    dd wp = {-INFINITY, 0.0f};
    dd ws = {-INFINITY, 0.0f};
    dd wg = {-INFINITY, 0.0f};
    uint start = tid * 32u;
    uint end = min((uint)(last_bin + 1), start + 32u);
    for (uint b = start; b < end; ++b) {
      if (sh_v[b] != 0) {
        dd cp = {sh_phi[b], sh_plo[b]};
        dd cs = {sh_shi[b], sh_slo[b]};
        dd cg = {sh_ghi[b], sh_glo[b]};
        if (era_cand_is_better(cp, cs, cg, b, default_left,
                               win >= 0 ? 1 : 0, wp, ws, wg, (uint)win, default_left)) {
          win = (int)b;
          wp = cp;
          ws = cs;
          wg = cg;
        }
      }
    }
    sh_sg_win[tid] = win;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup int sh_final_win;
  if (tid == 0u) {
    int win = -1;
    dd wp = {-INFINITY, 0.0f};
    dd ws = {-INFINITY, 0.0f};
    dd wg = {-INFINITY, 0.0f};
    for (uint s = 0u; s < 8u; ++s) {
      int sb = sh_sg_win[s];
      if (sb >= 0) {
        dd cp = {sh_phi[sb], sh_plo[sb]};
        dd cs = {sh_shi[sb], sh_slo[sb]};
        dd cg = {sh_ghi[sb], sh_glo[sb]};
        if (era_cand_is_better(cp, cs, cg, (uint)sb, default_left,
                               win >= 0 ? 1 : 0, wp, ws, wg, (uint)win, default_left)) {
          win = sb;
          wp = cp;
          ws = cs;
          wg = cg;
        }
      }
    }
    sh_final_win = win;
    if (win < 0) {
      dst->valid = 0;
      dst->inner_feature = fm.inner_feature;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  int win = sh_final_win;
  if (win >= 0 && (int)tid == win) {
    dst->primary_hi = my_prim.hi;
    dst->primary_lo = my_prim.lo;
    dst->secondary_hi = my_sec.hi;
    dst->secondary_lo = my_sec.lo;
    dst->pooled_gain_hi = my_pool.hi;
    dst->pooled_gain_lo = my_pool.lo;
    dst->threshold_bin = tid;
    dst->left_g_i = pool_lg_i;
    dst->left_h_i = pool_lh_i;
    dst->left_count = pool_lc;
    dst->default_left = default_left;
    dst->valid = 1;
    dst->inner_feature = fm.inner_feature;
  }
}

// Bin-parallel GPU Era-Split Scorer for kBoltzmann (num_buckets <= 64)
kernel void era_score_boltzmann_i32(
    device const int* hist_g [[buffer(0)]],
    device const int* hist_h [[buffer(1)]],
    device const uint* hist_c [[buffer(2)]],
    device const MetalEraFeatMeta* feat_metas [[buffer(3)]],
    device const MetalEraEvalLeaf* eval_leaves [[buffer(4)]],
    device const uchar* bynode_mask [[buffer(5)]],
    device MetalEraSplitOut* out [[buffer(6)]],
    constant MetalEraScoreParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
  uint sweep = tgid & 1u;
  uint pair = tgid >> 1;
  uint li = pair / p.num_active;
  uint act_idx = pair % p.num_active;
  if (li >= p.num_eval_leaves) return;

  device MetalEraSplitOut* dst = out + tgid;
  MetalEraFeatMeta fm = feat_metas[act_idx];

  int skip_bin = fm.skip_bin;
  int B = (int)fm.num_bin;
  int last_bin = B - 2;
  if ((sweep == 1u && skip_bin < 0) || last_bin < 0 ||
      (p.use_bynode != 0u && bynode_mask[(ulong)li * p.num_active + act_idx] == 0u)) {
    if (tid == 0u) {
      dst->valid = 0;
      dst->inner_feature = fm.inner_feature;
    }
    return;
  }

  MetalEraEvalLeaf ld = eval_leaves[li];
  ulong cells_per_feat = (ulong)p.bin_stride * (ulong)p.num_buckets;
  ulong cells_per_leaf = (ulong)p.num_active * cells_per_feat;
  ulong f_base = (ulong)ld.hist_slot * cells_per_leaf + (ulong)act_idx * cells_per_feat;

  const dd inv_sg = {p.inv_scale_g_hi, p.inv_scale_g_lo};
  const dd inv_sh = {p.inv_scale_h_hi, p.inv_scale_h_lo};
  const dd node_g = {ld.node_g_hi, ld.node_g_lo};
  const dd node_h = {ld.node_h_hi, ld.node_h_lo};
  const dd parent_out = {ld.parent_out_hi, ld.parent_out_lo};
  const dd node_gain = {ld.node_gain_hi, ld.node_gain_lo};
  const dd cmin = {ld.cmin_hi, ld.cmin_lo};
  const dd cmax = {ld.cmax_hi, ld.cmax_lo};
  const dd min_hess_dd = {p.min_sum_hessian_hi, p.min_sum_hessian_lo};
  const dd min_gain_dd = {p.min_gain_to_split_hi, p.min_gain_to_split_lo};
  const dd kEps = {1e-15f, 0.0f};
  const dd kZero = {0.0f, 0.0f};

  const int default_left = (sweep == 0u) ? 1 : 0;
  const bool in_range = ((int)tid < B);
  const bool is_skip = (skip_bin >= 0 && (int)tid == skip_bin);
  const bool eval_bin = ((int)tid <= last_bin);

  threadgroup int sh_sg_g[2][8];
  threadgroup int sh_sg_h[2][8];
  threadgroup uint sh_sg_c[2][8];
  threadgroup int sh_sk_g[2];
  threadgroup int sh_sk_h[2];
  threadgroup uint sh_sk_c[2];

  int pool_lg_i = 0;
  int pool_lh_i = 0;
  uint pool_lc = 0u;
  int act_cnt = 0;
  dd sum_gnorm = kZero;
  float gn_arr[64];
  ulong act_mask = 0ul;

  for (uint e = 0u; e < p.num_buckets; ++e) {
    uint buf = e & 1u;
    int hg = 0;
    int hh = 0;
    uint hc = 0u;
    if (in_range) {
      ulong idx = f_base + (ulong)tid * p.num_buckets + e;
      hg = hist_g[idx];
      hh = hist_h[idx];
      hc = hist_c[idx];
    }
    if (is_skip) {
      sh_sk_g[buf] = hg;
      sh_sk_h[buf] = hh;
      sh_sk_c[buf] = hc;
      hg = 0;
      hh = 0;
      hc = 0u;
    }

    int pg = simd_prefix_inclusive_sum(hg);
    int ph = simd_prefix_inclusive_sum(hh);
    uint pc = simd_prefix_inclusive_sum(hc);
    if (lane == 31u) {
      sh_sg_g[buf][sg] = pg;
      sh_sg_h[buf][sg] = ph;
      sh_sg_c[buf][sg] = pc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int off_g = 0;
    int off_h = 0;
    uint off_c = 0u;
    int tot_gi = 0;
    int tot_hi = 0;
    uint tot_ci = 0u;
    for (uint s = 0u; s < 8u; ++s) {
      int sgv = sh_sg_g[buf][s];
      int shv = sh_sg_h[buf][s];
      uint scv = sh_sg_c[buf][s];
      if (s < sg) {
        off_g += sgv;
        off_h += shv;
        off_c += scv;
      }
      tot_gi += sgv;
      tot_hi += shv;
      tot_ci += scv;
    }
    int lg_i = pg + off_g;
    int lh_i = ph + off_h;
    uint lc = pc + off_c;
    if (skip_bin >= 0) {
      int skg = sh_sk_g[buf];
      int skh = sh_sk_h[buf];
      uint skc = sh_sk_c[buf];
      tot_gi += skg;
      tot_hi += skh;
      tot_ci += skc;
      if (default_left != 0) {
        lg_i += skg;
        lh_i += skh;
        lc += skc;
      }
    }

    pool_lg_i += lg_i;
    pool_lh_i += lh_i;
    pool_lc += lc;

    if (eval_bin) {
      uint erc = tot_ci - lc;
      if (lc > 0u && erc > 0u) {
        dd tot_hd = dd_mul(dd_from_long((long)tot_hi), inv_sh);
        dd elh = dd_mul(dd_from_long((long)lh_i), inv_sh);
        dd erh = dd_sub(tot_hd, elh);
        if (dd_gt(elh, kEps) && dd_gt(erh, kEps)) {
          dd tot_gd = dd_mul(dd_from_long((long)tot_gi), inv_sg);
          dd elg = dd_mul(dd_from_long((long)lg_i), inv_sg);
          dd erg = dd_sub(tot_gd, elg);
          dd era_par_gain = dd_era_leaf_gain(tot_gd, tot_hd, tot_ci, parent_out,
                                             p.lambda_l1, p.lambda_l2, p.max_delta_step, p.path_smooth);
          dd elg_v = dd_era_leaf_gain(elg, elh, lc, parent_out,
                                      p.lambda_l1, p.lambda_l2, p.max_delta_step, p.path_smooth);
          dd erg_v = dd_era_leaf_gain(erg, erh, erc, parent_out,
                                      p.lambda_l1, p.lambda_l2, p.max_delta_step, p.path_smooth);
          dd egain = dd_sub(dd_add(elg_v, erg_v), era_par_gain);
          if (!dd_gt(egain, kZero)) egain = kZero;
          dd h_denom = dd_gt(tot_hd, kEps) ? tot_hd : kEps;
          dd gn = dd_fast_div(egain, h_denom);
          sum_gnorm = dd_add(sum_gnorm, gn);
          gn_arr[e] = gn.hi + gn.lo;
          act_mask |= (1ul << e);
          act_cnt += 1;
        }
      }
    }
  }

  int my_valid = 0;
  dd my_prim = {-INFINITY, 0.0f};
  dd my_sec = {-INFINITY, 0.0f};
  dd my_pool = {-INFINITY, 0.0f};

  if (eval_bin && act_cnt >= (int)p.req_min_eras) {
    uint pool_rc = ld.node_count - pool_lc;
    if (pool_lc >= p.min_data_in_leaf && pool_rc >= p.min_data_in_leaf) {
      dd pool_lg = dd_mul(dd_from_long((long)pool_lg_i), inv_sg);
      dd pool_lh = dd_mul(dd_from_long((long)pool_lh_i), inv_sh);
      dd pool_rg = dd_sub(node_g, pool_lg);
      dd pool_rh = dd_sub(node_h, pool_lh);
      if (!dd_gt(min_hess_dd, pool_lh) && !dd_gt(min_hess_dd, pool_rh)) {
        dd lout = dd_era_leaf_output(pool_lg, pool_lh, pool_lc, parent_out,
                                     p.lambda_l1, p.lambda_l2, p.max_delta_step, p.path_smooth);
        dd rout = dd_era_leaf_output(pool_rg, pool_rh, pool_rc, parent_out,
                                     p.lambda_l1, p.lambda_l2, p.max_delta_step, p.path_smooth);
        if (p.has_monotone != 0u) {
          if (dd_gt(cmin, lout)) lout = cmin;
          if (dd_gt(lout, cmax)) lout = cmax;
          if (dd_gt(cmin, rout)) rout = cmin;
          if (dd_gt(rout, cmax)) rout = cmax;
        }
        bool mono_ok = !((fm.monotone_type > 0 && dd_gt(lout, rout)) ||
                         (fm.monotone_type < 0 && dd_gt(rout, lout)));
        if (mono_ok) {
          dd lgain = (p.has_monotone != 0u)
                         ? dd_era_leaf_gain_given_output(pool_lg, pool_lh, p.lambda_l1, p.lambda_l2, lout)
                         : dd_era_leaf_gain(pool_lg, pool_lh, pool_lc, parent_out,
                                            p.lambda_l1, p.lambda_l2, p.max_delta_step, p.path_smooth);
          dd rgain = (p.has_monotone != 0u)
                         ? dd_era_leaf_gain_given_output(pool_rg, pool_rh, p.lambda_l1, p.lambda_l2, rout)
                         : dd_era_leaf_gain(pool_rg, pool_rh, pool_rc, parent_out,
                                            p.lambda_l1, p.lambda_l2, p.max_delta_step, p.path_smooth);
          dd pool_gain = dd_sub(dd_add(lgain, rgain), node_gain);
          if (dd_gt(pool_gain, min_gain_dd) && dd_gt(pool_gain, kZero)) {
            dd mean_gnorm = dd_fast_div(sum_gnorm, dd_make((float)act_cnt));
            dd mean_era_gain = dd_mul(mean_gnorm, node_h);
            if (p.era_split_beta == 0.0f) {
              my_prim = mean_era_gain;
            } else if (dd_gt(mean_gnorm, kZero)) {
              float inv_scale_gn = p.era_split_beta / (mean_gnorm.hi + mean_gnorm.lo);
              float max_u = -INFINITY;
              for (uint e = 0u; e < p.num_buckets; ++e) {
                if (((act_mask >> e) & 1ul) != 0ul) {
                  float u = inv_scale_gn * gn_arr[e];
                  max_u = max(max_u, u);
                }
              }
              dd sum_w = kZero;
              dd sum_wg = kZero;
              for (uint e = 0u; e < p.num_buckets; ++e) {
                if (((act_mask >> e) & 1ul) != 0ul) {
                  float w = exp(inv_scale_gn * gn_arr[e] - max_u);
                  dd wd = dd_make(w);
                  sum_w = dd_add(sum_w, wd);
                  sum_wg = dd_add(sum_wg, dd_mul(wd, dd_make(gn_arr[e])));
                }
              }
              my_prim = dd_gt(sum_w, kZero) ? dd_mul(dd_fast_div(sum_wg, sum_w), node_h) : mean_era_gain;
            } else {
              my_prim = kZero;
            }
            my_sec = pool_gain;
            if (isfinite(my_prim.hi) && isfinite(my_prim.lo)) {
              my_pool = dd_sub(pool_gain, min_gain_dd);
              my_valid = 1;
            }
          }
        }
      }
    }
  }

  threadgroup int sh_v[256];
  threadgroup float sh_phi[256];
  threadgroup float sh_plo[256];
  threadgroup float sh_shi[256];
  threadgroup float sh_slo[256];
  threadgroup float sh_ghi[256];
  threadgroup float sh_glo[256];
  sh_v[tid] = my_valid;
  sh_phi[tid] = my_prim.hi;
  sh_plo[tid] = my_prim.lo;
  sh_shi[tid] = my_sec.hi;
  sh_slo[tid] = my_sec.lo;
  sh_ghi[tid] = my_pool.hi;
  sh_glo[tid] = my_pool.lo;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup int sh_sg_win[8];
  if (tid < 8u) {
    int win = -1;
    dd wp = {-INFINITY, 0.0f};
    dd ws = {-INFINITY, 0.0f};
    dd wg = {-INFINITY, 0.0f};
    uint start = tid * 32u;
    uint end = min((uint)(last_bin + 1), start + 32u);
    for (uint b = start; b < end; ++b) {
      if (sh_v[b] != 0) {
        dd cp = {sh_phi[b], sh_plo[b]};
        dd cs = {sh_shi[b], sh_slo[b]};
        dd cg = {sh_ghi[b], sh_glo[b]};
        if (era_cand_is_better(cp, cs, cg, b, default_left,
                               win >= 0 ? 1 : 0, wp, ws, wg, (uint)win, default_left)) {
          win = (int)b;
          wp = cp;
          ws = cs;
          wg = cg;
        }
      }
    }
    sh_sg_win[tid] = win;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup int sh_final_win;
  if (tid == 0u) {
    int win = -1;
    dd wp = {-INFINITY, 0.0f};
    dd ws = {-INFINITY, 0.0f};
    dd wg = {-INFINITY, 0.0f};
    for (uint s = 0u; s < 8u; ++s) {
      int sb = sh_sg_win[s];
      if (sb >= 0) {
        dd cp = {sh_phi[sb], sh_plo[sb]};
        dd cs = {sh_shi[sb], sh_slo[sb]};
        dd cg = {sh_ghi[sb], sh_glo[sb]};
        if (era_cand_is_better(cp, cs, cg, (uint)sb, default_left,
                               win >= 0 ? 1 : 0, wp, ws, wg, (uint)win, default_left)) {
          win = sb;
          wp = cp;
          ws = cs;
          wg = cg;
        }
      }
    }
    sh_final_win = win;
    if (win < 0) {
      dst->valid = 0;
      dst->inner_feature = fm.inner_feature;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  int win = sh_final_win;
  if (win >= 0 && (int)tid == win) {
    dst->primary_hi = my_prim.hi;
    dst->primary_lo = my_prim.lo;
    dst->secondary_hi = my_sec.hi;
    dst->secondary_lo = my_sec.lo;
    dst->pooled_gain_hi = my_pool.hi;
    dst->pooled_gain_lo = my_pool.lo;
    dst->threshold_bin = tid;
    dst->left_g_i = pool_lg_i;
    dst->left_h_i = pool_lh_i;
    dst->left_count = pool_lc;
    dst->default_left = default_left;
    dst->valid = 1;
    dst->inner_feature = fm.inner_feature;
  }
}

// ============================================================================
// 3. SPARSE OBLIQUE GPU PROJECTION MINMAX + 128-BIN HISTOGRAMS
// ============================================================================
inline uint float_to_ordered_uint(float f) {
  uint u = as_type<uint>(f);
  return ((u & 0x80000000u) != 0u) ? (~u) : (u ^ 0x80000000u);
}

inline float ordered_uint_to_float(uint o) {
  uint u = ((o & 0x80000000u) != 0u) ? (o ^ 0x80000000u) : (~o);
  return as_type<float>(u);
}

kernel void oblique_proj_minmax(
    device const float* raw_cols [[buffer(0)]],
    device const int* data_indices [[buffer(1)]],
    device const uint* proj_offsets [[buffer(2)]],
    device const uint* proj_lens [[buffer(3)]],
    device const uint* term_cols [[buffer(4)]],
    device const float* term_wts [[buffer(5)]],
    device const float* term_centers [[buffer(6)]],
    device atomic_uint* out_zmin_u [[buffer(7)]],
    device atomic_uint* out_zmax_u [[buffer(8)]],
    device atomic_uint* out_nonfinite [[buffer(9)]],
    constant MetalObliqueMinMaxParams& p [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  uint proj = tgid / p.blocks_per_proj;
  uint blk = tgid % p.blocks_per_proj;
  if (proj >= p.num_projs) return;
  uint off = proj_offsets[proj];
  uint k = proj_lens[proj];
  uint start = (uint)(((ulong)blk * p.count) / p.blocks_per_proj);
  uint end = (uint)(((ulong)(blk + 1u) * p.count) / p.blocks_per_proj);
  const bool iota = (p.implicit_iota != 0u);

  float lmin = INFINITY;
  float lmax = -INFINITY;
  uint nonfin = 0u;

  for (uint i = start + tid; i < end; i += tg_size) {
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
    if (tg_nf[0] != 0u) {
      atomic_fetch_or_explicit(&out_nonfinite[proj], 1u, memory_order_relaxed);
    }
    if (isfinite(tg_min[0])) {
      atomic_fetch_min_explicit(&out_zmin_u[proj], float_to_ordered_uint(tg_min[0]), memory_order_relaxed);
    }
    if (isfinite(tg_max[0])) {
      atomic_fetch_max_explicit(&out_zmax_u[proj], float_to_ordered_uint(tg_max[0]), memory_order_relaxed);
    }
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
    device const uint* zmin_u_buf [[buffer(8)]],
    device const uint* zmax_u_buf [[buffer(9)]],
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

  uint zmin_u = zmin_u_buf[proj];
  uint zmax_u = zmax_u_buf[proj];
  if (zmin_u == 0xFFFFFFFFu || zmax_u == 0x00000000u) return;
  float zmin = ordered_uint_to_float(zmin_u);
  float zmax = ordered_uint_to_float(zmax_u);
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

// GPU 128-bin Oblique Split Scorer (128 threads = 4 simdgroups, 1 thread per bin)
kernel void oblique_score_hist128(
    device const uint* zmin_u_buf [[buffer(0)]],
    device const uint* zmax_u_buf [[buffer(1)]],
    device const uint* nonfinite_buf [[buffer(2)]],
    device const int* hist_g [[buffer(3)]],
    device const int* hist_h [[buffer(4)]],
    device const uint* hist_c [[buffer(5)]],
    device const uint* hist_bmin [[buffer(6)]],
    device const uint* hist_bmax [[buffer(7)]],
    device MetalObliqueSplitOut* out [[buffer(8)]],
    constant MetalObliqueScoreParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
  if (tgid >= p.num_projs) return;
  device MetalObliqueSplitOut* dst = out + tgid;

  uint zmin_u = zmin_u_buf[tgid];
  uint zmax_u = zmax_u_buf[tgid];
  float span = (zmin_u != 0xFFFFFFFFu && zmax_u != 0x00000000u)
                   ? (ordered_uint_to_float(zmax_u) - ordered_uint_to_float(zmin_u))
                   : 0.0f;
  if (nonfinite_buf[tgid] != 0u || !isfinite(span) || !(span > 0.0f)) {
    if (tid == 0u) {
      dst->best_gain_hi = -1e30f;
      dst->best_gain_lo = 0.0f;
      dst->left_max = 0.0f;
      dst->right_min = 0.0f;
      dst->best_bin = -1;
      dst->nonfin_or_zero_span = 1u;
    }
    return;
  }

  ulong base = (ulong)tgid * 128ul;
  int hg = hist_g[base + tid];
  int hh = hist_h[base + tid];
  uint hc = hist_c[base + tid];
  uint bmin_u = hist_bmin[base + tid];
  uint bmax_u = hist_bmax[base + tid];

  // Inclusive prefix sum across 128 threads (4 simdgroups)
  int pg = simd_prefix_inclusive_sum(hg);
  int ph = simd_prefix_inclusive_sum(hh);
  uint pc = simd_prefix_inclusive_sum(hc);

  threadgroup int sg_g[4];
  threadgroup int sg_h[4];
  threadgroup uint sg_c[4];
  if (lane == 31u) {
    sg_g[sg] = pg;
    sg_h[sg] = ph;
    sg_c[sg] = pc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  int off_g = 0;
  int off_h = 0;
  uint off_c = 0u;
  for (uint s = 0u; s < sg; ++s) {
    off_g += sg_g[s];
    off_h += sg_h[s];
    off_c += sg_c[s];
  }
  int lg_i = pg + off_g;
  int lh_i = ph + off_h;
  uint lc = pc + off_c;

  const dd inv_sg = {p.inv_scale_g_hi, p.inv_scale_g_lo};
  const dd inv_sh = {p.inv_scale_h_hi, p.inv_scale_h_lo};
  const dd node_g = {p.node_g_hi, p.node_g_lo};
  const dd node_h = {p.node_h_hi, p.node_h_lo};
  const dd parent_out = {p.parent_out_hi, p.parent_out_lo};
  const dd node_gain = {p.node_gain_hi, p.node_gain_lo};
  const dd min_hess_dd = {p.min_sum_hessian_hi, p.min_sum_hessian_lo};
  const dd min_gain_dd = {p.min_gain_to_split_hi, p.min_gain_to_split_lo};

  dd delta = {-INFINITY, 0.0f};
  int ok = 0;
  if (tid < 127u) {
    uint rc = p.node_count - lc;
    if (lc >= p.min_data_in_leaf && rc >= p.min_data_in_leaf) {
      dd lg = dd_mul(dd_from_long((long)lg_i), inv_sg);
      dd lh = dd_mul(dd_from_long((long)lh_i), inv_sh);
      dd rg = dd_sub(node_g, lg);
      dd rh = dd_sub(node_h, lh);
      if (!dd_gt(min_hess_dd, lh) && !dd_gt(min_hess_dd, rh)) {
        dd lgain = dd_era_leaf_gain(lg, lh, lc, parent_out,
                                    p.lambda_l1, p.lambda_l2, p.max_delta_step, p.path_smooth);
        dd rgain = dd_era_leaf_gain(rg, rh, rc, parent_out,
                                    p.lambda_l1, p.lambda_l2, p.max_delta_step, p.path_smooth);
        dd cand = dd_sub(dd_add(lgain, rgain), node_gain);
        if (dd_gt(cand, min_gain_dd) && isfinite(cand.hi) && isfinite(cand.lo)) {
          delta = cand;
          ok = 1;
        }
      }
    }
  }

  threadgroup float sh_ghi[128];
  threadgroup float sh_glo[128];
  threadgroup int sh_ok[128];
  sh_ghi[tid] = delta.hi;
  sh_glo[tid] = delta.lo;
  sh_ok[tid] = ok;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup float sg_bghi[4];
  threadgroup float sg_bglo[4];
  threadgroup int sg_bbin[4];
  if (tid < 4u) {
    dd bg = {-INFINITY, 0.0f};
    int bb = -1;
    uint start = tid * 32u;
    uint end = (tid == 3u) ? 127u : (start + 32u);
    for (uint b = start; b < end; ++b) {
      if (sh_ok[b] != 0) {
        dd cand = {sh_ghi[b], sh_glo[b]};
        if (bb < 0 || dd_gt(cand, bg)) {
          bg = cand;
          bb = (int)b;
        }
      }
    }
    sg_bghi[tid] = bg.hi;
    sg_bglo[tid] = bg.lo;
    sg_bbin[tid] = bb;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup int sh_best_bin;
  threadgroup float sh_best_ghi;
  threadgroup float sh_best_glo;
  if (tid == 0u) {
    dd bg = {-INFINITY, 0.0f};
    int bb = -1;
    for (uint s = 0u; s < 4u; ++s) {
      int sb = sg_bbin[s];
      if (sb >= 0) {
        dd cand = {sg_bghi[s], sg_bglo[s]};
        if (bb < 0 || dd_gt(cand, bg)) {
          bg = cand;
          bb = sb;
        }
      }
    }
    sh_best_bin = bb;
    sh_best_ghi = bg.hi;
    sh_best_glo = bg.lo;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  int bb = sh_best_bin;
  if (bb < 0) {
    if (tid == 0u) {
      dst->best_gain_hi = -1e30f;
      dst->best_gain_lo = 0.0f;
      dst->left_max = 0.0f;
      dst->right_min = 0.0f;
      dst->best_bin = -1;
      dst->nonfin_or_zero_span = 0u;
    }
    return;
  }

  // Parallel left_max / right_min reduction via ordered uint representation
  uint my_lmax = ((int)tid <= bb && hc > 0u) ? bmax_u : 0x00000000u;
  uint my_rmin = ((int)tid > bb && hc > 0u) ? bmin_u : 0xFFFFFFFFu;
  uint sg_lm = simd_max(my_lmax);
  uint sg_rm = simd_min(my_rmin);
  threadgroup uint sh_lm[4];
  threadgroup uint sh_rm[4];
  if (lane == 0u) {
    sh_lm[sg] = sg_lm;
    sh_rm[sg] = sg_rm;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint lm = max(max(sh_lm[0], sh_lm[1]), max(sh_lm[2], sh_lm[3]));
    uint rm = min(min(sh_rm[0], sh_rm[1]), min(sh_rm[2], sh_rm[3]));
    dst->best_gain_hi = sh_best_ghi;
    dst->best_gain_lo = sh_best_glo;
    dst->left_max = ordered_uint_to_float(lm);
    dst->right_min = ordered_uint_to_float(rm);
    dst->best_bin = bb;
    dst->nonfin_or_zero_span = 0u;
  }
}
)MSL";
}

struct MetalAdvancedModes::Impl {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  bool pipelines_ready = false;

  id<MTLComputePipelineState> pso_local_imp_i32 = nil;
  id<MTLComputePipelineState> pso_local_imp_long = nil;
  id<MTLComputePipelineState> pso_era_hist_tg_i32 = nil;
  id<MTLComputePipelineState> pso_era_hist_global_i32 = nil;
  id<MTLComputePipelineState> pso_era_sub_i32 = nil;
  id<MTLComputePipelineState> pso_era_score_i32 = nil;
  id<MTLComputePipelineState> pso_era_score_boltz_i32 = nil;
  id<MTLComputePipelineState> pso_oblique_minmax = nil;
  id<MTLComputePipelineState> pso_oblique_hist128 = nil;
  id<MTLComputePipelineState> pso_oblique_score128 = nil;

  // Era-split cached buffers
  const Dataset* era_cached_ds = nullptr;
  int era_cached_num_buckets = 0;
  std::vector<uint8_t> era_bucket_host;
  id<MTLBuffer> era_bucket_buf = nil;
  id<MTLBuffer> era_gh_buf = nil;
  id<MTLBuffer> era_active_feats_buf = nil;
  id<MTLBuffer> era_feat_meta_buf = nil;
  id<MTLBuffer> era_eval_leaves_buf = nil;
  id<MTLBuffer> era_bynode_buf = nil;
  id<MTLBuffer> era_split_out_buf = nil;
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
    bool has_nan = false;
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
  id<MTLBuffer> ob_split_out_buf = nil;

  // Linear-tree state
  bool linear_initialized = false;
  std::vector<int8_t> linear_contains_nan;
  std::vector<double> linear_feature_scales;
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
    pso_local_imp_long = get_pso("split_find_local_imputation_long");
    pso_era_hist_tg_i32 = get_pso("era_hist_build_leaf_tg_i32");
    pso_era_hist_global_i32 = get_pso("era_hist_build_leaf_global_i32");
    pso_era_sub_i32 = get_pso("era_hist_sub_i32");
    pso_era_score_i32 = get_pso("era_score_splits_i32");
    pso_era_score_boltz_i32 = get_pso("era_score_boltzmann_i32");
    pso_oblique_minmax = get_pso("oblique_proj_minmax");
    pso_oblique_hist128 = get_pso("oblique_proj_hist128");
    pso_oblique_score128 = get_pso("oblique_score_hist128");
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
  impl_->linear_feature_scales.clear();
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
  LinearLeafSolver::ComputeFeatureRobustScales(train_data, &impl_->linear_feature_scales);
  impl_->linear_initialized = true;
}

void MetalAdvancedModes::FitLinearLeaves(Tree* tree,
                                         const Dataset* train_data,
                                         const Config* config,
                                         const Tree* old_tree,
                                         const score_t* gradients,
                                         const score_t* hessians,
                                         bool is_first_tree,
                                         const data_size_t* indices,
                                         const std::vector<data_size_t>& leaf_begin,
                                         const std::vector<data_size_t>& leaf_count,
                                         bool is_constant_hessian,
                                         bool ignore_auto_max_delta_step) const {
  const bool is_refit = old_tree != nullptr;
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
  std::vector<std::vector<double>> leaf_xtg(static_cast<size_t>(num_leaves));
  std::vector<std::vector<double>> leaf_xthx(static_cast<size_t>(num_leaves));
  std::vector<int> leaf_nonzero(static_cast<size_t>(num_leaves), 0);

  {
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
      auto& xtg = leaf_xtg[static_cast<size_t>(leaf_num)];
      auto& xthx = leaf_xthx[static_cast<size_t>(leaf_num)];
      xtg.assign(dim, 0.0);
      xthx.assign(xthx_size, 0.0);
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
      leaf_nonzero[static_cast<size_t>(leaf_num)] = total_nonzero;
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }

  std::vector<double> leaf_h_vec(static_cast<size_t>(num_leaves), 0.0);
  for (int leaf_num = 0; leaf_num < num_leaves; ++leaf_num) {
    leaf_h_vec[static_cast<size_t>(leaf_num)] = leaf_xthx[static_cast<size_t>(leaf_num)].back();
  }
  const double tree_mean_h = LinearLeafSolver::ComputeTreeMeanHessian(
      num_leaves, leaf_h_vec.data(), leaf_nonzero.data());

  const bool use_hessian_prior =
      !is_constant_hessian && !LinearLeafSolver::IsFixedHessianObjective(config->objective);
  const double effective_max_delta_step =
      LinearLeafSolver::EffectiveLinearMaxDeltaStep(*config, ignore_auto_max_delta_step);
  const double min_sum_hessian = config->min_sum_hessian_in_leaf;
  const double learning_rate = config->learning_rate;
  const double* const feature_scales_ptr =
      impl_->linear_feature_scales.empty() ? nullptr : impl_->linear_feature_scales.data();
  const int num_feature_scales = static_cast<int>(impl_->linear_feature_scales.size());
  const int min_rows = config->min_data_in_leaf;
  const bool plain_leaves_constant = LinearLeafSolver::PlainLeavesKeepConstant(old_tree, config->lambda_l1);

  {
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (num_leaves > 1 && nthreads > 1)
    for (int leaf_num = 0; leaf_num < num_leaves; ++leaf_num) {
      OMP_LOOP_EX_BEGIN();
      const int num_feat = static_cast<int>(leaf_features[static_cast<size_t>(leaf_num)].size());
      const int total_nonzero = leaf_nonzero[static_cast<size_t>(leaf_num)];
      if (LinearLeafSolver::KeepsConstant(num_feat, total_nonzero, min_rows, old_tree, leaf_num,
                                          plain_leaves_constant)) {
        if (is_refit) {
          LinearLeafSolver::StoreRefitConstant(
              tree, *old_tree, leaf_num, leaf_features[static_cast<size_t>(leaf_num)],
              leaf_old_coeff_idx[static_cast<size_t>(leaf_num)], train_data, decay_rate);
        } else {
          tree->SetLeafConst(leaf_num, tree->LeafOutput(leaf_num));
        }
      } else {
        LinearLeafSolver::SolveOptions solve_opts;
        solve_opts.stabilize = true;
        solve_opts.use_hessian_prior = use_hessian_prior;
        solve_opts.leaf_count = total_nonzero;
        solve_opts.tree_mean_h = tree_mean_h;
        solve_opts.max_delta_step = effective_max_delta_step;
        solve_opts.min_sum_hessian = min_sum_hessian;
        solve_opts.learning_rate = learning_rate;
        solve_opts.feature_scales = feature_scales_ptr;
        solve_opts.num_feature_scales = num_feature_scales;
        solve_opts.old_tree = old_tree;
        LinearLeafSolver::SolveAndStore(
            tree, leaf_num, num_feat,
            leaf_xthx[static_cast<size_t>(leaf_num)].data(),
            leaf_xtg[static_cast<size_t>(leaf_num)].data(),
            leaf_features[static_cast<size_t>(leaf_num)], train_data, linear_lambda,
            is_refit, decay_rate, shrinkage,
            is_refit ? leaf_old_coeff_idx[static_cast<size_t>(leaf_num)] : empty_old_idx,
            solve_opts);
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }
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
                                                    const MetalLocalImpParams& params,
                                                    bool use_i32_hist) {
  impl_->EnsurePipelines();
  if (params.num_leaves == 0u || params.num_active == 0u) return;
  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_ptr;
  [enc setComputePipelineState:(use_i32_hist ? impl_->pso_local_imp_i32 : impl_->pso_local_imp_long)];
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
  const double est_max_g_sum = max_abs_g * static_cast<double>(root_cnt);
  const double root_h_scale_ref = is_constant_hessian
                                      ? std::fabs(static_cast<double>(
                                            hessians[(*root_implicit_iota) ? 0 : indices_a_ptr[0]]))
                                      : max_abs_h;
  const double est_max_h_sum = root_h_scale_ref * static_cast<double>(root_cnt);
  // Keep GPU dd gain arithmetic safely inside float32's exponent range (g^2 well below FLT_MAX and above FLT_MIN).
  const bool era_dd_range_safe =
      (est_max_g_sum == 0.0 || (est_max_g_sum >= 1e-12 && est_max_g_sum <= 1e15)) &&
      (est_max_h_sum == 0.0 || (est_max_h_sum >= 1e-12 && est_max_h_sum <= 1e15)) &&
      (std::fabs(l1) <= 1e15) && (std::fabs(l2) <= 1e15);
  const bool use_gpu_era = has_col_bins && !active_gpu_inner.empty() && root_cnt <= 2000000;
  const bool use_gpu_era_score = use_gpu_era && (num_buckets <= kEraGpuScoreMaxBuckets) && era_dd_range_safe;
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
    if (use_gpu_era_score) {
      EnsurePrivateBuf(impl_->dev, impl_->era_hist_g_buf, total_cells_pool * sizeof(int32_t));
      EnsurePrivateBuf(impl_->dev, impl_->era_hist_h_buf, total_cells_pool * sizeof(int32_t));
      EnsurePrivateBuf(impl_->dev, impl_->era_hist_c_buf, total_cells_pool * sizeof(uint32_t));

      EnsureSharedBuf(impl_->dev, impl_->era_feat_meta_buf,
                      static_cast<size_t>(num_gpu_act) * sizeof(MetalEraFeatMeta));
      auto* fm_dst = reinterpret_cast<MetalEraFeatMeta*>(impl_->era_feat_meta_buf.contents);
      for (uint32_t ai = 0; ai < num_gpu_act; ++ai) {
        const int f = active_gpu_inner[static_cast<size_t>(ai)];
        const BinMapper* bm = train_data->FeatureBinMapper(f);
        const int B = bm->num_bin();
        const MissingType mt = bm->missing_type();
        const int skip_bin = (mt == MissingType::None)
                                 ? -1
                                 : ((mt == MissingType::NaN) ? (B - 1) : static_cast<int>(bm->GetDefaultBin()));
        const int real_f = train_data->RealFeatureIndex(f);
        int32_t mono = 0;
        if (real_f >= 0 && real_f < static_cast<int>(config->monotone_constraints.size())) {
          mono = static_cast<int32_t>(config->monotone_constraints[static_cast<size_t>(real_f)]);
        }
        fm_dst[ai] = MetalEraFeatMeta{static_cast<uint32_t>(B), skip_bin, mono, f};
      }
      EnsureSharedBuf(impl_->dev, impl_->era_eval_leaves_buf, 2ULL * sizeof(MetalEraEvalLeaf));
      EnsureSharedBuf(impl_->dev, impl_->era_bynode_buf, 2ULL * static_cast<size_t>(num_gpu_act));
      EnsureSharedBuf(impl_->dev, impl_->era_split_out_buf,
                      4ULL * static_cast<size_t>(num_gpu_act) * sizeof(MetalEraSplitOut));
    } else {
      EnsureSharedBuf(impl_->dev, impl_->era_hist_g_buf, total_cells_pool * sizeof(int32_t));
      EnsureSharedBuf(impl_->dev, impl_->era_hist_h_buf, total_cells_pool * sizeof(int32_t));
      EnsureSharedBuf(impl_->dev, impl_->era_hist_c_buf, total_cells_pool * sizeof(uint32_t));
    }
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

  struct EraBuildOp {
    int build_leaf = -1;
    int build_slot = -1;
    int sub_parent_slot = -1;
  };

  auto gpu_build_sub_and_score = [&](const EraBuildOp* build_ops,
                                     int num_build_ops,
                                     const int* score_leaves,
                                     int num_score_leaves,
                                     const std::vector<std::vector<int8_t>>& bynode_masks,
                                     bool use_bynode) {
    if (num_build_ops == 0 && num_score_leaves == 0) return;

    if (num_score_leaves > 0) {
      auto* el_dst = reinterpret_cast<MetalEraEvalLeaf*>(impl_->era_eval_leaves_buf.contents);
      auto* bn_dst = reinterpret_cast<uint8_t*>(impl_->era_bynode_buf.contents);
      for (int li = 0; li < num_score_leaves; ++li) {
        const MetalEraLeaf& lf = leaves[static_cast<size_t>(score_leaves[li])];
        MetalEraEvalLeaf el{};
        el.hist_slot = static_cast<uint32_t>(lf.hist_slot);
        el.node_count = static_cast<uint32_t>(lf.count);
        DoubleToDDAdv(lf.sum_g, &el.node_g_hi, &el.node_g_lo);
        DoubleToDDAdv(lf.sum_h, &el.node_h_hi, &el.node_h_lo);
        DoubleToDDAdv(lf.output, &el.parent_out_hi, &el.parent_out_lo);
        const double ng = (lf.count > 0) ? EraLeafGainGivenOutput(lf.sum_g, lf.sum_h, l1, l2, lf.output) : 0.0;
        DoubleToDDAdv(ng, &el.node_gain_hi, &el.node_gain_lo);
        DoubleToDDAdv(lf.constraint_min, &el.cmin_hi, &el.cmin_lo);
        DoubleToDDAdv(lf.constraint_max, &el.cmax_hi, &el.cmax_lo);
        el_dst[li] = el;

        if (use_bynode) {
          const auto& mask = bynode_masks[static_cast<size_t>(li)];
          uint8_t* row_bn = bn_dst + static_cast<size_t>(li) * static_cast<size_t>(num_gpu_act);
          for (uint32_t ai = 0; ai < num_gpu_act; ++ai) {
            const int f = active_gpu_inner[static_cast<size_t>(ai)];
            row_bn[ai] = (f < static_cast<int>(mask.size()) && mask[static_cast<size_t>(f)] != 0) ? 1u : 0u;
          }
        }
      }
    }

    @autoreleasepool {
      id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
      if (num_build_ops > 0) {
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        const size_t slot_byte_len = static_cast<size_t>(cells_per_leaf) * 4ULL;
        for (int oi = 0; oi < num_build_ops; ++oi) {
          const size_t slot_byte_off =
              static_cast<size_t>(build_ops[oi].build_slot) * static_cast<size_t>(cells_per_leaf) * 4ULL;
          [blit fillBuffer:impl_->era_hist_g_buf range:NSMakeRange(slot_byte_off, slot_byte_len) value:0];
          [blit fillBuffer:impl_->era_hist_h_buf range:NSMakeRange(slot_byte_off, slot_byte_len) value:0];
          [blit fillBuffer:impl_->era_hist_c_buf range:NSMakeRange(slot_byte_off, slot_byte_len) value:0];
        }
        [blit endEncoding];
      }

      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      const bool use_tg = (cells_per_feat <= kEraTgMaxCells);
      for (int oi = 0; oi < num_build_ops; ++oi) {
        const int build_leaf = build_ops[oi].build_leaf;
        const int build_slot = build_ops[oi].build_slot;
        const int sub_parent_slot = build_ops[oi].sub_parent_slot;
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
      }

      if (num_score_leaves > 0) {
        MetalEraScoreParams sc{};
        sc.num_eval_leaves = static_cast<uint32_t>(num_score_leaves);
        sc.num_active = num_gpu_act;
        sc.bin_stride = bin_stride;
        sc.num_buckets = static_cast<uint32_t>(num_buckets);
        sc.req_min_eras = static_cast<uint32_t>(req_min_eras);
        const bool boltz_nonzero = (mode == EraSplitMode::kBoltzmann && config->era_split_beta != 0.0);
        sc.mode = (mode == EraSplitMode::kBoltzmann && !boltz_nonzero)
                      ? static_cast<uint32_t>(EraSplitMode::kMean)
                      : static_cast<uint32_t>(mode);
        sc.min_data_in_leaf = static_cast<uint32_t>(std::max<data_size_t>(0, min_data_in_leaf));
        sc.has_monotone = has_monotone ? 1u : 0u;
        sc.use_bynode = use_bynode ? 1u : 0u;
        DoubleToDDAdv(inv_scale_g, &sc.inv_scale_g_hi, &sc.inv_scale_g_lo);
        DoubleToDDAdv(inv_scale_h, &sc.inv_scale_h_hi, &sc.inv_scale_h_lo);
        sc.lambda_l1 = static_cast<float>(l1);
        sc.lambda_l2 = static_cast<float>(l2);
        sc.max_delta_step = static_cast<float>(max_delta);
        sc.path_smooth = static_cast<float>(ps);
        DoubleToDDAdv(min_sum_hess, &sc.min_sum_hessian_hi, &sc.min_sum_hessian_lo);
        DoubleToDDAdv(min_gain, &sc.min_gain_to_split_hi, &sc.min_gain_to_split_lo);
        sc.era_split_beta = static_cast<float>(config->era_split_beta);
        sc.era_split_directional_power = static_cast<float>(config->era_split_directional_power);

        id<MTLComputePipelineState> score_pso =
            boltz_nonzero ? impl_->pso_era_score_boltz_i32 : impl_->pso_era_score_i32;
        [enc setComputePipelineState:score_pso];
        [enc setBuffer:impl_->era_hist_g_buf offset:0 atIndex:0];
        [enc setBuffer:impl_->era_hist_h_buf offset:0 atIndex:1];
        [enc setBuffer:impl_->era_hist_c_buf offset:0 atIndex:2];
        [enc setBuffer:impl_->era_feat_meta_buf offset:0 atIndex:3];
        [enc setBuffer:impl_->era_eval_leaves_buf offset:0 atIndex:4];
        [enc setBuffer:impl_->era_bynode_buf offset:0 atIndex:5];
        [enc setBuffer:impl_->era_split_out_buf offset:0 atIndex:6];
        [enc setBytes:&sc length:sizeof(sc) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(num_score_leaves) * num_gpu_act * 2u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }

      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      CheckMetalCmdBuf(cb, "TrainEraSplitMetal");
    }
  };

  auto reconstruct_gpu_best = [&](int leaf_idx, int out_slice_idx) -> EraSplitCandidate {
    const MetalEraLeaf& lf = leaves[static_cast<size_t>(leaf_idx)];
    const uint32_t num_outs = num_gpu_act * 2u;
    const auto* out_ptr = reinterpret_cast<const MetalEraSplitOut*>(impl_->era_split_out_buf.contents) +
                          static_cast<size_t>(out_slice_idx) * static_cast<size_t>(num_outs);
    const double node_gain =
        (lf.count > 0) ? EraLeafGainGivenOutput(lf.sum_g, lf.sum_h, l1, l2, lf.output) : 0.0;
    EraSplitCandidate best;
    for (uint32_t oi = 0; oi < num_outs; ++oi) {
      const MetalEraSplitOut& so = out_ptr[oi];
      if (so.valid == 0) continue;
      const double pool_lg = static_cast<double>(so.left_g_i) * inv_scale_g;
      const double pool_lh = static_cast<double>(so.left_h_i) * inv_scale_h;
      const data_size_t pool_lc = static_cast<data_size_t>(so.left_count);
      const double pool_rg = lf.sum_g - pool_lg;
      const double pool_rh = lf.sum_h - pool_lh;
      const data_size_t pool_rc = lf.count - pool_lc;
      if (pool_lc < min_data_in_leaf || pool_rc < min_data_in_leaf ||
          pool_lh < min_sum_hess || pool_rh < min_sum_hess) {
        continue;
      }
      double lout = EraLeafOutput(pool_lg, pool_lh, pool_lc, lf.output, l1, l2, max_delta, ps);
      double rout = EraLeafOutput(pool_rg, pool_rh, pool_rc, lf.output, l1, l2, max_delta, ps);
      if (has_monotone) {
        lout = std::min(std::max(lout, lf.constraint_min), lf.constraint_max);
        rout = std::min(std::max(rout, lf.constraint_min), lf.constraint_max);
        const int real_f = train_data->RealFeatureIndex(so.inner_feature);
        const int8_t mono = (real_f >= 0 && real_f < static_cast<int>(config->monotone_constraints.size()))
                                ? config->monotone_constraints[static_cast<size_t>(real_f)]
                                : 0;
        if ((mono > 0 && lout > rout) || (mono < 0 && lout < rout)) {
          continue;
        }
      }
      const double lgain = has_monotone
                               ? EraLeafGainGivenOutput(pool_lg, pool_lh, l1, l2, lout)
                               : EraLeafGain(pool_lg, pool_lh, pool_lc, lf.output, l1, l2, max_delta, ps);
      const double rgain = has_monotone
                               ? EraLeafGainGivenOutput(pool_rg, pool_rh, l1, l2, rout)
                               : EraLeafGain(pool_rg, pool_rh, pool_rc, lf.output, l1, l2, max_delta, ps);
      const double pool_gain = lgain + rgain - node_gain;
      if (!(pool_gain > min_gain) || !(pool_gain > 0.0)) {
        continue;
      }
      EraSplitCandidate cand;
      cand.primary_score = static_cast<double>(so.primary_hi) + static_cast<double>(so.primary_lo);
      cand.secondary_score = static_cast<double>(so.secondary_hi) + static_cast<double>(so.secondary_lo);
      cand.pooled_gain = pool_gain - min_gain;
      cand.left_g = pool_lg;
      cand.left_h = pool_lh;
      cand.right_g = pool_rg;
      cand.right_h = pool_rh;
      cand.left_out = lout;
      cand.right_out = rout;
      cand.left_count = pool_lc;
      cand.right_count = pool_rc;
      cand.inner_feature = so.inner_feature;
      cand.threshold_bin = so.threshold_bin;
      cand.default_left = static_cast<int8_t>(so.default_left);
      cand.valid = 1;
      if (EraSplitIsBetter(cand, best)) {
        best = cand;
      }
    }
    return best;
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

  auto eval_leaf = [&](int leaf_idx, const EraSplitCandidate* precomputed_gpu_best,
                       const std::vector<int8_t>* precomputed_bynode) {
    MetalEraLeaf& lf = leaves[static_cast<size_t>(leaf_idx)];
    lf.evaluated = true;
    lf.best = EraSplitCandidate{};
    if (lf.count < 2 * min_data_in_leaf) return;
    if (max_depth > 0 && lf.depth >= max_depth) return;

    std::vector<int8_t> bynode_mask_local;
    const bool use_bynode = col_sampler->node_sampling();
    const std::vector<int8_t>* bynode_ptr = precomputed_bynode;
    if (use_bynode && bynode_ptr == nullptr) {
      bynode_mask_local = col_sampler->GetByNode(tree, leaf_idx);
      bynode_ptr = &bynode_mask_local;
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

    if (precomputed_gpu_best != nullptr) {
      overall_best = *precomputed_gpu_best;
    } else if (use_gpu_era && !use_gpu_era_score && lf.hist_slot >= 0) {
      const int32_t* base_g = reinterpret_cast<const int32_t*>(impl_->era_hist_g_buf.contents) +
                              static_cast<size_t>(lf.hist_slot) * static_cast<size_t>(cells_per_leaf);
      const int32_t* base_h = reinterpret_cast<const int32_t*>(impl_->era_hist_h_buf.contents) +
                              static_cast<size_t>(lf.hist_slot) * static_cast<size_t>(cells_per_leaf);
      const uint32_t* base_c = reinterpret_cast<const uint32_t*>(impl_->era_hist_c_buf.contents) +
                               static_cast<size_t>(lf.hist_slot) * static_cast<size_t>(cells_per_leaf);

      std::vector<EraSplitCandidate> cands(static_cast<size_t>(num_gpu_act));
      #pragma omp parallel num_threads(nthreads) if (num_gpu_act >= 2 && nthreads > 1)
      {
        std::vector<double> hg;
        std::vector<double> hh;
        std::vector<data_size_t> hc;
        #pragma omp for schedule(dynamic, 1)
        for (uint32_t ai = 0; ai < num_gpu_act; ++ai) {
          const int f = active_gpu_inner[static_cast<size_t>(ai)];
          if (use_bynode &&
              (f >= static_cast<int>(bynode_ptr->size()) || (*bynode_ptr)[static_cast<size_t>(f)] == 0)) {
            continue;
          }
          const int B = train_data->FeatureBinMapper(f)->num_bin();
          const size_t f_off = static_cast<size_t>(ai) * static_cast<size_t>(cells_per_feat);
          const size_t cells = static_cast<size_t>(B) * static_cast<size_t>(num_buckets);
          hg.resize(cells);
          hh.resize(cells);
          hc.resize(cells);
          for (size_t c = 0; c < cells; ++c) {
            hg[c] = static_cast<double>(base_g[f_off + c]) * inv_scale_g;
            hh[c] = static_cast<double>(base_h[f_off + c]) * inv_scale_h;
            hc[c] = static_cast<data_size_t>(base_c[f_off + c]);
          }
          cands[static_cast<size_t>(ai)] = score_feature_hist(
              f, B, hg.data(), hh.data(), hc.data(), node_g, node_h, node_c,
              parent_out, node_gain, leaf_cmin, leaf_cmax);
        }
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
        if (use_bynode &&
            (f >= static_cast<int>(bynode_ptr->size()) || (*bynode_ptr)[static_cast<size_t>(f)] == 0)) {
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
    EraBuildOp op{0, leaves[0].hist_slot, -1};
    const bool use_bynode = col_sampler->node_sampling();
    if (use_gpu_era_score) {
      std::vector<std::vector<int8_t>> bn_masks(1);
      if (use_bynode) {
        bn_masks[0] = col_sampler->GetByNode(tree, 0);
      }
      const int score_leaf = 0;
      gpu_build_sub_and_score(&op, 1, &score_leaf, 1, bn_masks, use_bynode);
      const EraSplitCandidate gpu_best = reconstruct_gpu_best(0, 0);
      eval_leaf(0, &gpu_best, use_bynode ? &bn_masks[0] : nullptr);
    } else {
      gpu_build_sub_and_score(&op, 1, nullptr, 0, {}, false);
      eval_leaf(0, nullptr, nullptr);
    }
  } else {
    eval_leaf(0, nullptr, nullptr);
  }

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
    col_sampler->SplitNode(best_leaf, right_leaf);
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

        EraBuildOp build_ops[2];
        int num_build_ops = 0;
        int release_small_slot = -1;
        int release_small_leaf = -1;

        if (!l_can && !r_can) {
          if (parent_slot >= 0) slot_owner[static_cast<size_t>(parent_slot)] = -1;
        } else if (parent_slot >= 0 && ((smaller == best_leaf && r_can) || (smaller == right_leaf && l_can))) {
          // Reuse parent_slot for larger child via GPU subtraction!
          slot_owner[static_cast<size_t>(parent_slot)] = larger;
          leaves[static_cast<size_t>(larger)].hist_slot = parent_slot;
          const int small_slot = alloc_slot(smaller, parent_slot);
          leaves[static_cast<size_t>(smaller)].hist_slot = small_slot;
          build_ops[num_build_ops++] = EraBuildOp{smaller, small_slot, parent_slot};
          if (!((smaller == best_leaf) ? l_can : r_can)) {
            release_small_slot = small_slot;
            release_small_leaf = smaller;
          }
        } else {
          if (parent_slot >= 0) slot_owner[static_cast<size_t>(parent_slot)] = -1;
          if (l_can) {
            const int s = alloc_slot(best_leaf, -1);
            leaves[static_cast<size_t>(best_leaf)].hist_slot = s;
            build_ops[num_build_ops++] = EraBuildOp{best_leaf, s, -1};
          }
          if (r_can) {
            const int s = alloc_slot(right_leaf, leaves[static_cast<size_t>(best_leaf)].hist_slot);
            leaves[static_cast<size_t>(right_leaf)].hist_slot = s;
            build_ops[num_build_ops++] = EraBuildOp{right_leaf, s, -1};
          }
        }

        if (use_gpu_era_score) {
          // Evaluate in exact (best_leaf, right_leaf) order to match CPU ColSampler RNG stream.
          int score_leaves[2];
          int num_score_leaves = 0;
          if (l_can && leaves[static_cast<size_t>(best_leaf)].hist_slot >= 0) {
            score_leaves[num_score_leaves++] = best_leaf;
          }
          if (r_can && leaves[static_cast<size_t>(right_leaf)].hist_slot >= 0) {
            score_leaves[num_score_leaves++] = right_leaf;
          }
          const bool use_bynode = col_sampler->node_sampling();
          std::vector<std::vector<int8_t>> bn_masks(static_cast<size_t>(num_score_leaves));
          if (use_bynode) {
            for (int k = 0; k < num_score_leaves; ++k) {
              bn_masks[static_cast<size_t>(k)] = col_sampler->GetByNode(tree, score_leaves[k]);
            }
          }
          gpu_build_sub_and_score(build_ops, num_build_ops, score_leaves, num_score_leaves, bn_masks, use_bynode);
          if (release_small_slot >= 0) {
            slot_owner[static_cast<size_t>(release_small_slot)] = -1;
            leaves[static_cast<size_t>(release_small_leaf)].hist_slot = -1;
          }

          int score_idx = 0;
          if (l_can && score_idx < num_score_leaves && score_leaves[score_idx] == best_leaf) {
            const EraSplitCandidate gpu_best = reconstruct_gpu_best(best_leaf, score_idx);
            eval_leaf(best_leaf, &gpu_best, use_bynode ? &bn_masks[static_cast<size_t>(score_idx)] : nullptr);
            ++score_idx;
          } else {
            eval_leaf(best_leaf, nullptr, nullptr);
          }
          if (r_can && score_idx < num_score_leaves && score_leaves[score_idx] == right_leaf) {
            const EraSplitCandidate gpu_best = reconstruct_gpu_best(right_leaf, score_idx);
            eval_leaf(right_leaf, &gpu_best, use_bynode ? &bn_masks[static_cast<size_t>(score_idx)] : nullptr);
          } else {
            eval_leaf(right_leaf, nullptr, nullptr);
          }
        } else {
          gpu_build_sub_and_score(build_ops, num_build_ops, nullptr, 0, {}, false);
          if (release_small_slot >= 0) {
            slot_owner[static_cast<size_t>(release_small_slot)] = -1;
            leaves[static_cast<size_t>(release_small_leaf)].hist_slot = -1;
          }
          eval_leaf(best_leaf, nullptr, nullptr);
          eval_leaf(right_leaf, nullptr, nullptr);
        }
      } else {
        eval_leaf(best_leaf, nullptr, nullptr);
        eval_leaf(right_leaf, nullptr, nullptr);
      }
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
                                                 bool* /*indices_sorted_per_leaf*/,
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
      cm.has_nan = (finite_cnt < num_data);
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
  const double ob_est_max_g_sum = max_abs_g * static_cast<double>(root_cnt);
  const double ob_root_h_ref = is_constant_hessian
                                   ? std::fabs(static_cast<double>(
                                         hessians[(*root_implicit_iota) ? 0 : indices_a_ptr[0]]))
                                   : max_abs_h;
  const double ob_est_max_h_sum = ob_root_h_ref * static_cast<double>(root_cnt);
  const bool ob_dd_range_safe =
      (ob_est_max_g_sum == 0.0 || (ob_est_max_g_sum >= 1e-12 && ob_est_max_g_sum <= 1e15)) &&
      (ob_est_max_h_sum == 0.0 || (ob_est_max_h_sum >= 1e-12 && ob_est_max_h_sum <= 1e15)) &&
      (std::fabs(config->lambda_l1) <= 1e15) && (std::fabs(config->lambda_l2) <= 1e15);
  const bool can_gpu_ob = (root_cnt <= 2000000 && root_cnt >= kObliqueGpuMinRows) && ob_dd_range_safe;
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
  std::vector<ObliqueMHLD::MhldNodeStats> mhld_thread_st(static_cast<size_t>(eval_threads));
  std::vector<uint8_t> split_go_left_flags;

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
    if (col_sampler->node_sampling()) {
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

    // Supervised MHLD directions (exact CPU parity, parallelized with deterministic reduction)
    if (use_mhld && P >= 1 && cnt >= 4) {
      const double inv_cnt = 1.0 / static_cast<double>(cnt);
      const double g_mean = ls.sum_g * inv_cnt;
      double sum_r = 0.0;
      double sum_dr2 = 0.0;
      double r_mean = 0.0;
      if (eval_threads > 1 && cnt >= 4096) {
        // Reduce fixed logical row blocks in fixed order so results are independent of OpenMP team size.
        constexpr data_size_t kMhldChunk = 2048;
        const int n_chunks = static_cast<int>((cnt + kMhldChunk - 1) / kMhldChunk);
        std::vector<double> chunk_sum(static_cast<size_t>(n_chunks), 0.0);
        #pragma omp parallel num_threads(eval_threads)
        {
          #pragma omp for schedule(static)
          for (int ci = 0; ci < n_chunks; ++ci) {
            const data_size_t s = static_cast<data_size_t>(ci) * kMhldChunk;
            const data_size_t e = std::min(cnt, s + kMhldChunk);
            double loc = 0.0;
            for (data_size_t i = s; i < e; ++i) {
              const data_size_t row = row_at(i);
              loc += ObliqueMHLD::ClippedPseudoResidual(
                  static_cast<double>(gradients[row]), static_cast<double>(hessians[row]));
            }
            chunk_sum[static_cast<size_t>(ci)] = loc;
          }
          #pragma omp single
          {
            for (int ci = 0; ci < n_chunks; ++ci) sum_r += chunk_sum[static_cast<size_t>(ci)];
            r_mean = sum_r * inv_cnt;
          }
          #pragma omp for schedule(static)
          for (int ci = 0; ci < n_chunks; ++ci) {
            const data_size_t s = static_cast<data_size_t>(ci) * kMhldChunk;
            const data_size_t e = std::min(cnt, s + kMhldChunk);
            double loc2 = 0.0;
            for (data_size_t i = s; i < e; ++i) {
              const data_size_t row = row_at(i);
              const double dr = ObliqueMHLD::ClippedPseudoResidual(
                                    static_cast<double>(gradients[row]), static_cast<double>(hessians[row])) - r_mean;
              loc2 += dr * dr;
            }
            chunk_sum[static_cast<size_t>(ci)] = loc2;
          }
        }
        for (int ci = 0; ci < n_chunks; ++ci) sum_dr2 += chunk_sum[static_cast<size_t>(ci)];
      } else {
        for (data_size_t i = 0; i < cnt; ++i) {
          const data_size_t row = row_at(i);
          sum_r += ObliqueMHLD::ClippedPseudoResidual(
              static_cast<double>(gradients[row]), static_cast<double>(hessians[row]));
        }
        r_mean = sum_r * inv_cnt;
        for (data_size_t i = 0; i < cnt; ++i) {
          const data_size_t row = row_at(i);
          const double dr = ObliqueMHLD::ClippedPseudoResidual(
                                static_cast<double>(gradients[row]), static_cast<double>(hessians[row])) - r_mean;
          sum_dr2 += dr * dr;
        }
      }
      const double r_std = std::sqrt(std::max<double>(0.0, sum_dr2 * inv_cnt));

      std::vector<double> active_means(static_cast<size_t>(P), 0.0);
      std::vector<double> active_scores(static_cast<size_t>(P), -1.0);
      #pragma omp parallel for num_threads(eval_threads) schedule(static) if (P >= 4 && cnt >= 64)
      for (int s = 0; s < P; ++s) {
        const Impl::ObColMeta& ci = get_col(active_slots[static_cast<size_t>(s)]);
        const double inv_scale = 1.0 / ci.scale;
        if (!ci.has_nan && ci.raw_col_d == nullptr && ci.raw_col_f != nullptr) {
          const float* __restrict__ cf = ci.raw_col_f;
          double sx_raw = 0.0;
          if (is_iota) {
            const float* __restrict__ cf_b = cf + begin;
            for (data_size_t i = 0; i < cnt; ++i) {
              sx_raw += static_cast<double>(cf_b[i]);
            }
          } else {
            const data_size_t* __restrict__ idx_b = indices_a_ptr + begin;
            for (data_size_t i = 0; i < cnt; ++i) {
              sx_raw += static_cast<double>(cf[idx_b[i]]);
            }
          }
          const double raw_mean = sx_raw * inv_cnt;
          active_means[static_cast<size_t>(s)] = (raw_mean - ci.center) * inv_scale;
          double sx2 = 0.0, sxg = 0.0;
          if (is_iota) {
            const float* __restrict__ cf_b = cf + begin;
            const score_t* __restrict__ g_b = gradients + begin;
            for (data_size_t i = 0; i < cnt; ++i) {
              const double dx = static_cast<double>(cf_b[i]) - raw_mean;
              sx2 += dx * dx;
              sxg += dx * (static_cast<double>(g_b[i]) - g_mean);
            }
          } else {
            const data_size_t* __restrict__ idx_b = indices_a_ptr + begin;
            for (data_size_t i = 0; i < cnt; ++i) {
              const data_size_t row = idx_b[i];
              const double dx = static_cast<double>(cf[row]) - raw_mean;
              sx2 += dx * dx;
              sxg += dx * (static_cast<double>(gradients[row]) - g_mean);
            }
          }
          const double vx = (sx2 * inv_cnt) * (inv_scale * inv_scale);
          const double cov = (sxg * inv_cnt) * inv_scale;
          if (vx > 0.0 && std::isfinite(vx) && std::isfinite(cov)) {
            active_scores[static_cast<size_t>(s)] = std::fabs(cov) / std::sqrt(vx);
          }
        } else {
          double sx = 0.0;
          for (data_size_t i = 0; i < cnt; ++i) {
            const double v = ci.ValueAt(row_at(i));
            sx += std::isnan(v) ? 0.0 : ((v - ci.center) * inv_scale);
          }
          const double mx = sx * inv_cnt;
          active_means[static_cast<size_t>(s)] = mx;
          double sx2 = 0.0, sxg = 0.0;
          for (data_size_t i = 0; i < cnt; ++i) {
            const data_size_t row = row_at(i);
            const double v = ci.ValueAt(row);
            const double dx = (std::isnan(v) ? 0.0 : ((v - ci.center) * inv_scale)) - mx;
            sx2 += dx * dx;
            sxg += dx * (static_cast<double>(gradients[row]) - g_mean);
          }
          const double vx = sx2 * inv_cnt;
          const double cov = sxg * inv_cnt;
          if (vx > 0.0 && std::isfinite(vx) && std::isfinite(cov)) {
            active_scores[static_cast<size_t>(s)] = std::fabs(cov) / std::sqrt(vx);
          }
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
        const double* col_d[ObliqueMHLD::kMaxMhldFeatures];
        const float* col_f[ObliqueMHLD::kMaxMhldFeatures];
        double col_center[ObliqueMHLD::kMaxMhldFeatures];
        double col_inv_scale[ObliqueMHLD::kMaxMhldFeatures];
        double col_mean[ObliqueMHLD::kMaxMhldFeatures];
        double col_shift[ObliqueMHLD::kMaxMhldFeatures];
        bool col_has_nan[ObliqueMHLD::kMaxMhldFeatures];
        for (int j = 0; j < K; ++j) {
          const Impl::ObColMeta& ci = get_col(sel_slots[static_cast<size_t>(j)]);
          col_d[j] = ci.raw_col_d;
          col_f[j] = ci.raw_col_f;
          col_center[j] = ci.center;
          col_inv_scale[j] = 1.0 / ci.scale;
          col_mean[j] = sel_means[static_cast<size_t>(j)];
          col_shift[j] = ci.center * col_inv_scale[j] + col_mean[j];
          col_has_nan[j] = ci.has_nan;
        }
        auto accum_mhld_range = [&](data_size_t s, data_size_t e, ObliqueMHLD::MhldNodeStats* dst_st) {
          constexpr int kBlk = 64;
          data_size_t rows_blk[kBlk];
          double dg_blk[kBlk];
          int stratum_blk[kBlk];
          double dx_blk[ObliqueMHLD::kMaxMhldFeatures][kBlk];
          for (data_size_t i0 = s; i0 < e; i0 += kBlk) {
            const int nb = static_cast<int>(std::min<data_size_t>(kBlk, e - i0));
            for (int bi = 0; bi < nb; ++bi) {
              const data_size_t row = row_at(i0 + bi);
              rows_blk[bi] = row;
              const double g = static_cast<double>(gradients[row]);
              const double h = static_cast<double>(hessians[row]);
              dg_blk[bi] = g - g_mean;
              const int c = ObliqueMHLD::AssignMhldStratum(
                  ObliqueMHLD::ClippedPseudoResidual(g, h), r_mean, r_std);
              stratum_blk[bi] = c;
              dst_st->strata_counts[c] += 1.0;
            }
            for (int j = 0; j < K; ++j) {
              double* __restrict__ dxj = dx_blk[j];
              const double inv_sc = col_inv_scale[j];
              const double sh = col_shift[j];
              if (!col_has_nan[j] && col_d[j] == nullptr && col_f[j] != nullptr) {
                const float* __restrict__ cf = col_f[j];
                if (is_iota) {
                  const float* __restrict__ cf_b = cf + begin + i0;
                  for (int bi = 0; bi < nb; ++bi) {
                    dxj[bi] = static_cast<double>(cf_b[bi]) * inv_sc - sh;
                  }
                } else {
                  for (int bi = 0; bi < nb; ++bi) {
                    dxj[bi] = static_cast<double>(cf[rows_blk[bi]]) * inv_sc - sh;
                  }
                }
              } else {
                const double ctr = col_center[j];
                const double mn = col_mean[j];
                const double* cd = col_d[j];
                const float* cf = col_f[j];
                for (int bi = 0; bi < nb; ++bi) {
                  const data_size_t row = rows_blk[bi];
                  const double v = (cd != nullptr) ? cd[row] : static_cast<double>(cf[row]);
                  dxj[bi] = (std::isnan(v) ? 0.0 : ((v - ctr) * inv_sc)) - mn;
                }
              }
              double gcov_j = 0.0;
              double sdx_c[ObliqueMHLD::kNumMhldStrata] = {0.0, 0.0, 0.0, 0.0};
              for (int bi = 0; bi < nb; ++bi) {
                const double d = dxj[bi];
                gcov_j += dg_blk[bi] * d;
                sdx_c[stratum_blk[bi]] += d;
              }
              dst_st->grad_cov[j] += gcov_j;
              for (int c = 0; c < ObliqueMHLD::kNumMhldStrata; ++c) {
                dst_st->strata_means_centered[c * K + j] += sdx_c[c];
              }
            }
            for (int j = 0; j < K; ++j) {
              const double* __restrict__ dxj = dx_blk[j];
              double* __restrict__ cov_row = dst_st->cov_total + j * K;
              for (int l = j; l < K; ++l) {
                const double* __restrict__ dxl = dx_blk[l];
                double acc = 0.0;
                for (int bi = 0; bi < nb; ++bi) {
                  acc += dxj[bi] * dxl[bi];
                }
                cov_row[l] += acc;
              }
            }
          }
        };
        if (eval_threads > 1 && cnt >= 2048) {
          int used_nt = eval_threads;
          #pragma omp parallel num_threads(eval_threads)
          {
            const int tid = omp_get_thread_num();
            const int nt = omp_get_num_threads();
            if (tid == 0) used_nt = nt;
            auto& dst_st = mhld_thread_st[static_cast<size_t>(tid)];
            for (int c = 0; c < ObliqueMHLD::kNumMhldStrata; ++c) {
              dst_st.strata_counts[c] = 0.0;
              std::memset(dst_st.strata_means_centered + c * K, 0, static_cast<size_t>(K) * sizeof(double));
            }
            std::memset(dst_st.grad_cov, 0, static_cast<size_t>(K) * sizeof(double));
            std::memset(dst_st.cov_total, 0, static_cast<size_t>(K) * static_cast<size_t>(K) * sizeof(double));
            const data_size_t s = static_cast<data_size_t>((static_cast<int64_t>(tid) * cnt) / nt);
            const data_size_t e = static_cast<data_size_t>((static_cast<int64_t>(tid + 1) * cnt) / nt);
            accum_mhld_range(s, e, &dst_st);
          }
          for (int t = 0; t < used_nt; ++t) {
            const auto& ts = mhld_thread_st[static_cast<size_t>(t)];
            for (int c = 0; c < ObliqueMHLD::kNumMhldStrata; ++c) {
              st.strata_counts[c] += ts.strata_counts[c];
              for (int j = 0; j < K; ++j) {
                st.strata_means_centered[c * K + j] += ts.strata_means_centered[c * K + j];
              }
            }
            for (int j = 0; j < K; ++j) {
              st.grad_cov[j] += ts.grad_cov[j];
              for (int l = j; l < K; ++l) {
                st.cov_total[j * K + l] += ts.cov_total[j * K + l];
              }
            }
          }
        } else {
          accum_mhld_range(0, cnt, &st);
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
        EnsurePrivateBuf(impl_->dev, impl_->ob_zmin_buf, static_cast<size_t>(n_gpu) * sizeof(float));
        EnsurePrivateBuf(impl_->dev, impl_->ob_zmax_buf, static_cast<size_t>(n_gpu) * sizeof(float));
        EnsurePrivateBuf(impl_->dev, impl_->ob_nonfin_buf, static_cast<size_t>(n_gpu) * sizeof(uint32_t));
        EnsurePrivateBuf(impl_->dev, impl_->ob_hist_g_buf, hist_cells * sizeof(int32_t));
        EnsurePrivateBuf(impl_->dev, impl_->ob_hist_h_buf, hist_cells * sizeof(int32_t));
        EnsurePrivateBuf(impl_->dev, impl_->ob_hist_c_buf, hist_cells * sizeof(uint32_t));
        EnsurePrivateBuf(impl_->dev, impl_->ob_hist_bmin_buf, hist_cells * sizeof(uint32_t));
        EnsurePrivateBuf(impl_->dev, impl_->ob_hist_bmax_buf, hist_cells * sizeof(uint32_t));
        EnsureSharedBuf(impl_->dev, impl_->ob_split_out_buf,
                        static_cast<size_t>(n_gpu) * sizeof(MetalObliqueSplitOut));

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
          [blit fillBuffer:impl_->ob_zmin_buf range:NSMakeRange(0, static_cast<size_t>(n_gpu) * 4ULL) value:0xFF];
          [blit fillBuffer:impl_->ob_zmax_buf range:NSMakeRange(0, static_cast<size_t>(n_gpu) * 4ULL) value:0x00];
          [blit fillBuffer:impl_->ob_nonfin_buf range:NSMakeRange(0, static_cast<size_t>(n_gpu) * 4ULL) value:0x00];
          [blit fillBuffer:impl_->ob_hist_g_buf range:NSMakeRange(0, hist_cells * 4ULL) value:0];
          [blit fillBuffer:impl_->ob_hist_h_buf range:NSMakeRange(0, hist_cells * 4ULL) value:0];
          [blit fillBuffer:impl_->ob_hist_c_buf range:NSMakeRange(0, hist_cells * 4ULL) value:0];
          [blit fillBuffer:impl_->ob_hist_bmin_buf range:NSMakeRange(0, hist_cells * 4ULL) value:0xFF];
          [blit fillBuffer:impl_->ob_hist_bmax_buf range:NSMakeRange(0, hist_cells * 4ULL) value:0x00];
          [blit endEncoding];

          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          const uint32_t mm_blocks = std::max<uint32_t>(
              1u, std::min<uint32_t>(16u, static_cast<uint32_t>((cnt + 4095) / 4096)));
          MetalObliqueMinMaxParams mp{};
          mp.begin = static_cast<uint32_t>(begin);
          mp.count = static_cast<uint32_t>(cnt);
          mp.N_pad = impl_->ob_n_pad;
          mp.num_projs = static_cast<uint32_t>(n_gpu);
          mp.blocks_per_proj = mm_blocks;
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
          [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(n_gpu) * mm_blocks, 1, 1)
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

          MetalObliqueScoreParams sp{};
          sp.num_projs = static_cast<uint32_t>(n_gpu);
          sp.node_count = static_cast<uint32_t>(cnt);
          sp.min_data_in_leaf = static_cast<uint32_t>(std::max<data_size_t>(0, config->min_data_in_leaf));
          DoubleToDDAdv(ls.sum_g, &sp.node_g_hi, &sp.node_g_lo);
          DoubleToDDAdv(ls.sum_h, &sp.node_h_hi, &sp.node_h_lo);
          DoubleToDDAdv(ls.output, &sp.parent_out_hi, &sp.parent_out_lo);
          DoubleToDDAdv(ls.gain, &sp.node_gain_hi, &sp.node_gain_lo);
          DoubleToDDAdv(inv_scale_g, &sp.inv_scale_g_hi, &sp.inv_scale_g_lo);
          DoubleToDDAdv(inv_scale_h, &sp.inv_scale_h_hi, &sp.inv_scale_h_lo);
          sp.lambda_l1 = static_cast<float>(config->lambda_l1);
          sp.lambda_l2 = static_cast<float>(config->lambda_l2);
          sp.max_delta_step = static_cast<float>(config->max_delta_step);
          sp.path_smooth = static_cast<float>(config->path_smooth);
          DoubleToDDAdv(config->min_sum_hessian_in_leaf, &sp.min_sum_hessian_hi, &sp.min_sum_hessian_lo);
          DoubleToDDAdv(config->min_gain_to_split, &sp.min_gain_to_split_hi, &sp.min_gain_to_split_lo);
          [enc setComputePipelineState:impl_->pso_oblique_score128];
          [enc setBuffer:impl_->ob_zmin_buf offset:0 atIndex:0];
          [enc setBuffer:impl_->ob_zmax_buf offset:0 atIndex:1];
          [enc setBuffer:impl_->ob_nonfin_buf offset:0 atIndex:2];
          [enc setBuffer:impl_->ob_hist_g_buf offset:0 atIndex:3];
          [enc setBuffer:impl_->ob_hist_h_buf offset:0 atIndex:4];
          [enc setBuffer:impl_->ob_hist_c_buf offset:0 atIndex:5];
          [enc setBuffer:impl_->ob_hist_bmin_buf offset:0 atIndex:6];
          [enc setBuffer:impl_->ob_hist_bmax_buf offset:0 atIndex:7];
          [enc setBuffer:impl_->ob_split_out_buf offset:0 atIndex:8];
          [enc setBytes:&sp length:sizeof(sp) atIndex:9];
          [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(n_gpu), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          CheckMetalCmdBuf(cb, "TrainSparseObliqueMetal");
        }

        const auto* out_ptr = reinterpret_cast<const MetalObliqueSplitOut*>(impl_->ob_split_out_buf.contents);
        for (int g = 0; g < n_gpu; ++g) {
          const int orig_p = gpu_projs[static_cast<size_t>(g)];
          const MetalObliqueSplitOut& so = out_ptr[g];
          if (so.nonfin_or_zero_span != 0u) {
            if (gpu_has_f64[static_cast<size_t>(g)] != 0u) {
              cpu_fallback_projs.push_back(orig_p);
            }
            continue;
          }
          if (so.best_bin >= 0) {
            const double lmax_d = static_cast<double>(so.left_max) + gpu_offsets[static_cast<size_t>(g)];
            const double rmin_d = static_cast<double>(so.right_min) + gpu_offsets[static_cast<size_t>(g)];
            if (!(rmin_d > lmax_d) && gpu_has_f64[static_cast<size_t>(g)] != 0u) {
              cpu_fallback_projs.push_back(orig_p);
              continue;
            }
            double thr = 0.5 * lmax_d + 0.5 * rmin_d;
            if (!std::isfinite(thr) || !(thr >= lmax_d && thr < rmin_d)) {
              thr = lmax_d;
            }
            best_gains[static_cast<size_t>(orig_p)] =
                static_cast<double>(so.best_gain_hi) + static_cast<double>(so.best_gain_lo);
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

    std::vector<const double*> term_d(n_terms);
    std::vector<const float*> term_f(n_terms);
    std::vector<double> term_w(n_terms);
    std::vector<double> term_c(n_terms);
    bool any_term_d = false;
    bool any_term_nan = false;
    for (size_t t = 0; t < n_terms; ++t) {
      const Impl::ObColMeta& ci = get_col(cur.split_col_slots[t]);
      term_d[t] = ci.raw_col_d;
      term_f[t] = ci.raw_col_f;
      term_w[t] = cur.split_weights_eff[t];
      term_c[t] = ci.center;
      if (ci.raw_col_d != nullptr) any_term_d = true;
      if (ci.has_nan) any_term_nan = true;
    }

    auto eval_go_left = [&](data_size_t row) -> bool {
      double z = 0.0;
      if (!any_term_d && !any_term_nan) {
        for (size_t t = 0; t < n_terms; ++t) {
          z += term_w[t] * static_cast<double>(term_f[t][row]);
        }
      } else {
        for (size_t t = 0; t < n_terms; ++t) {
          double v = (term_d[t] != nullptr) ? term_d[t][row] : static_cast<double>(term_f[t][row]);
          if (std::isnan(v)) v = term_c[t];
          z += term_w[t] * v;
        }
      }
      return z <= cur.threshold;
    };

    split_go_left_flags.resize(static_cast<size_t>(cnt));
    double lg = 0.0, lh = 0.0, rg = 0.0, rh = 0.0;
    data_size_t lc = 0, rc = 0;
    if (eval_threads > 1 && cnt >= 4096) {
      struct SplitAcc {
        double lg = 0.0, lh = 0.0, rg = 0.0, rh = 0.0;
        data_size_t lc = 0, rc = 0;
      };
      std::vector<SplitAcc> t_acc(static_cast<size_t>(eval_threads));
      #pragma omp parallel num_threads(eval_threads)
      {
        const int tid = omp_get_thread_num();
        const int nt = omp_get_num_threads();
        const data_size_t s = static_cast<data_size_t>((static_cast<int64_t>(tid) * cnt) / nt);
        const data_size_t e = static_cast<data_size_t>((static_cast<int64_t>(tid + 1) * cnt) / nt);
        SplitAcc a;
        for (data_size_t i = s; i < e; ++i) {
          const data_size_t row = is_iota ? (begin + i) : indices_a_ptr[begin + i];
          const bool gl = eval_go_left(row);
          split_go_left_flags[static_cast<size_t>(i)] = gl ? 1u : 0u;
          if (gl) {
            a.lg += static_cast<double>(gradients[row]);
            a.lh += static_cast<double>(hessians[row]);
            ++a.lc;
          } else {
            a.rg += static_cast<double>(gradients[row]);
            a.rh += static_cast<double>(hessians[row]);
            ++a.rc;
          }
        }
        t_acc[static_cast<size_t>(tid)] = a;
      }
      for (int t = 0; t < eval_threads; ++t) {
        lg += t_acc[static_cast<size_t>(t)].lg;
        lh += t_acc[static_cast<size_t>(t)].lh;
        rg += t_acc[static_cast<size_t>(t)].rg;
        rh += t_acc[static_cast<size_t>(t)].rh;
        lc += t_acc[static_cast<size_t>(t)].lc;
        rc += t_acc[static_cast<size_t>(t)].rc;
      }
    } else {
      for (data_size_t i = 0; i < cnt; ++i) {
        const data_size_t row = is_iota ? (begin + i) : indices_a_ptr[begin + i];
        const bool gl = eval_go_left(row);
        split_go_left_flags[static_cast<size_t>(i)] = gl ? 1u : 0u;
        if (gl) {
          lg += static_cast<double>(gradients[row]);
          lh += static_cast<double>(hessians[row]);
          ++lc;
        } else {
          rg += static_cast<double>(gradients[row]);
          rh += static_cast<double>(hessians[row]);
          ++rc;
        }
      }
    }
    if (lc < config->min_data_in_leaf || rc < config->min_data_in_leaf ||
        lh < config->min_sum_hessian_in_leaf || rh < config->min_sum_hessian_in_leaf) {
      leaves[static_cast<size_t>(best_leaf)].has_split = false;
      continue;
    }

    // Partition directly from cached split_go_left_flags (no redundant projection evaluation!)
    if (is_iota) {
      data_size_t lpos = 0;
      data_size_t rpos = lc;
      for (data_size_t i = 0; i < cnt; ++i) {
        if (split_go_left_flags[static_cast<size_t>(i)] != 0u) {
          indices_a_ptr[begin + lpos++] = begin + i;
        } else {
          indices_a_ptr[begin + rpos++] = begin + i;
        }
      }
      CHECK_EQ(lpos, lc);
      *root_implicit_iota = false;
    } else {
      data_size_t lpos = 0;
      data_size_t rpos = lc;
      const data_size_t* src_idx = indices_a_ptr + begin;
      for (data_size_t i = 0; i < cnt; ++i) {
        if (split_go_left_flags[static_cast<size_t>(i)] != 0u) {
          scratch_indices[lpos++] = src_idx[i];
        } else {
          scratch_indices[rpos++] = src_idx[i];
        }
      }
      CHECK_EQ(lpos, lc);
      std::memcpy(indices_a_ptr + begin, scratch_indices, static_cast<size_t>(cnt) * sizeof(data_size_t));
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
    col_sampler->SplitNode(best_leaf, right_leaf);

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
