/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "metal_oblivious_tree.hpp"

#ifdef USE_METAL

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <Falcata/bin.h>
#include <Falcata/tree_split_math.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../metal/metal_context.hpp"

namespace Falcata {

namespace {

constexpr const char* kObliviousMetalLibKey = "falcata_oblivious_v2";
constexpr size_t kMaxSingleCBHistBytes = 128ULL * 1024ULL * 1024ULL;
constexpr size_t kMaxHybridChunkBytes = 64ULL * 1024ULL * 1024ULL;
constexpr int kMaxObliviousDepth = 12;

inline double ElapsedUs(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

inline void DoubleToDD(double x, float* hi, float* lo) {
  float h = static_cast<float>(x);
  float l = static_cast<float>(x - static_cast<double>(h));
  *hi = h;
  *lo = l;
}

inline double DDToDouble(float hi, float lo) {
  return static_cast<double>(hi) + static_cast<double>(lo);
}

inline uint64_t ObliviousSplitMix64Host(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline double ObliviousLeafOutputHost(double sum_g, double sum_h, data_size_t cnt,
                                      double parent_out, double l1, double l2,
                                      double max_delta_step, double path_smooth) {
  if (cnt <= 0) {
    return parent_out;
  }
  if (!(sum_h + l2 > kEpsilon)) {
    return (path_smooth > kEpsilon)
               ? SplitGainMath::ApplyPathSmoothing(0.0, path_smooth, cnt, parent_out)
               : 0.0;
  }
  const bool use_max = (max_delta_step > 0.0);
  const bool use_smooth = (path_smooth > kEpsilon);
  if (use_max) {
    if (use_smooth) {
      return SplitGainMath::CalculateLeafOutput<true, true, true>(
          sum_g, sum_h, l1, l2, max_delta_step, path_smooth, cnt, parent_out);
    }
    return SplitGainMath::CalculateLeafOutput<true, true, false>(
        sum_g, sum_h, l1, l2, max_delta_step, path_smooth, cnt, parent_out);
  }
  if (use_smooth) {
    return SplitGainMath::CalculateLeafOutput<true, false, true>(
        sum_g, sum_h, l1, l2, max_delta_step, path_smooth, cnt, parent_out);
  }
  return SplitGainMath::CalculateLeafOutput<true, false, false>(
      sum_g, sum_h, l1, l2, max_delta_step, path_smooth, cnt, parent_out);
}

inline double ObliviousLeafGainHost(double sum_g, double sum_h, data_size_t cnt,
                                    double parent_out, double l1, double l2,
                                    double max_delta_step, double path_smooth) {
  if (cnt <= 0) {
    return 0.0;
  }
  if (!(sum_h + l2 > kEpsilon)) {
    return 0.0;
  }
  const bool use_max = (max_delta_step > 0.0);
  const bool use_smooth = (path_smooth > kEpsilon);
  if (use_max) {
    if (use_smooth) {
      return SplitGainMath::LeafGain<true, true, true>(
          sum_g, sum_h, l1, l2, max_delta_step, path_smooth, cnt, parent_out);
    }
    return SplitGainMath::LeafGain<true, true, false>(
        sum_g, sum_h, l1, l2, max_delta_step, path_smooth, cnt, parent_out);
  }
  if (use_smooth) {
    return SplitGainMath::LeafGain<true, false, true>(
        sum_g, sum_h, l1, l2, max_delta_step, path_smooth, cnt, parent_out);
  }
  return SplitGainMath::LeafGain<true, false, false>(
      sum_g, sum_h, l1, l2, max_delta_step, path_smooth, cnt, parent_out);
}

inline void EnsureSharedBuf(id<MTLDevice> dev, __strong id<MTLBuffer>& buf, size_t bytes) {
  size_t need = std::max<size_t>(bytes, 64);
  if (buf == nil || buf.length < need) {
    buf = [dev newBufferWithLength:need options:MTLResourceStorageModeShared];
    if (buf == nil) {
      Log::Fatal("MetalObliviousTreeTrainer: failed to allocate %zu bytes shared MTLBuffer.", need);
    }
  }
}

inline void EnsurePrivateBuf(id<MTLDevice> dev, __strong id<MTLBuffer>& buf, size_t bytes) {
  size_t need = std::max<size_t>(bytes, 64);
  if (buf == nil || buf.length < need) {
    buf = [dev newBufferWithLength:need options:MTLResourceStorageModePrivate];
    if (buf == nil) {
      Log::Fatal("MetalObliviousTreeTrainer: failed to allocate %zu bytes private MTLBuffer.", need);
    }
  }
}

// Shared Host <-> MSL ABI structs.
struct alignas(16) OblivFeatMeta {
  uint32_t num_bin;
  uint32_t default_bin;
  uint32_t missing_type;    // 0=None, 1=Zero, 2=NaN
  uint32_t is_categorical;  // 0 or 1
  int32_t inner_feat;
  int32_t real_feat;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(OblivFeatMeta) == 32, "OblivFeatMeta size mismatch");
static_assert(std::is_trivially_copyable<OblivFeatMeta>::value, "OblivFeatMeta must be POD");

struct alignas(16) OblivWholeMeta {
  uint32_t actual_depth;
  uint32_t stopped;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(OblivWholeMeta) == 16, "OblivWholeMeta size mismatch");

struct alignas(16) OblivFeatureBest {
  float gain_hi;
  float gain_lo;
  uint32_t threshold;
  uint32_t default_left;
  uint32_t valid;
  uint32_t gpu_feat;
  int32_t inner_feat;
  int32_t real_feat;
};
static_assert(sizeof(OblivFeatureBest) == 32, "OblivFeatureBest size mismatch");

struct alignas(16) OblivLeafStat {
  int64_t qg;
  int64_t qh;
  float out_hi;
  float out_lo;
  float gain_hi;
  float gain_lo;
  uint32_t count;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(OblivLeafStat) == 48, "OblivLeafStat size mismatch");

struct alignas(16) OblivHistParams {
  uint32_t n_used;
  uint32_t n_pad;
  uint32_t num_active;
  uint32_t num_level_leaves;
  uint32_t blocks_per_tile;
  uint32_t feat_tile;
  uint32_t has_bag;
  uint32_t gh_by_pos;
  uint32_t use_packed16;
  uint32_t const_hess;
  uint32_t use_col_bins;
  uint32_t contiguous_feats;
  uint32_t depth;
  uint32_t check_stopped;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(OblivHistParams) == 64, "OblivHistParams size mismatch");

struct alignas(16) OblivSplitParams {
  uint32_t num_active;
  uint32_t num_level_leaves;
  uint32_t min_data_in_leaf;
  uint32_t const_hess;
  uint32_t use_i32_hist;
  uint32_t extra_trees;
  uint32_t extra_seed;
  uint32_t depth;
  uint32_t tree_idx_lo;
  uint32_t tree_idx_hi;
  uint32_t check_stopped;
  uint32_t target_depth;
  float inv_scale_g_hi;
  float inv_scale_g_lo;
  float inv_scale_h_hi;
  float inv_scale_h_lo;
  float lambda_l1;
  float lambda_l2;
  float max_delta_step;
  float path_smooth;
  float min_sum_hess;
  float min_gain_to_split;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(OblivSplitParams) == 96, "OblivSplitParams size mismatch");

struct alignas(16) OblivUpdateParams {
  uint32_t n_used;
  uint32_t n_pad;
  uint32_t num_level_leaves;
  uint32_t next_num_leaves;
  uint32_t has_bag;
  uint32_t gh_by_pos;
  uint32_t use_packed16;
  uint32_t const_hess;
  uint32_t use_col_bins;
  uint32_t depth;
  uint32_t check_stopped;
  uint32_t cat_bitset_len;
};
static_assert(sizeof(OblivUpdateParams) == 48, "OblivUpdateParams size mismatch");

struct alignas(16) OblivZeroParams {
  uint32_t num_vec4;
  uint32_t zero_c;
  uint32_t check_stopped;
  uint32_t pad0;
};
static_assert(sizeof(OblivZeroParams) == 16, "OblivZeroParams size mismatch");

const char* const kObliviousMetalMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct OblivFeatMeta {
  uint num_bin;
  uint default_bin;
  uint missing_type;    // 0=None, 1=Zero, 2=NaN
  uint is_categorical;  // 0 or 1
  int inner_feat;
  int real_feat;
  uint pad0;
  uint pad1;
};

struct OblivWholeMeta {
  uint actual_depth;
  uint stopped;
  uint pad0;
  uint pad1;
};

struct OblivFeatureBest {
  float gain_hi;
  float gain_lo;
  uint threshold;
  uint default_left;
  uint valid;
  uint gpu_feat;
  int inner_feat;
  int real_feat;
};

struct OblivLeafStat {
  long qg;
  long qh;
  float out_hi;
  float out_lo;
  float gain_hi;
  float gain_lo;
  uint count;
  uint pad0;
  uint pad1;
  uint pad2;
};

struct OblivHistParams {
  uint n_used;
  uint n_pad;
  uint num_active;
  uint num_level_leaves;
  uint blocks_per_tile;
  uint feat_tile;
  uint has_bag;
  uint gh_by_pos;
  uint use_packed16;
  uint const_hess;
  uint use_col_bins;
  uint contiguous_feats;
  uint depth;
  uint check_stopped;
  uint pad0;
  uint pad1;
};

struct OblivSplitParams {
  uint num_active;
  uint num_level_leaves;
  uint min_data_in_leaf;
  uint const_hess;
  uint use_i32_hist;
  uint extra_trees;
  uint extra_seed;
  uint depth;
  uint tree_idx_lo;
  uint tree_idx_hi;
  uint check_stopped;
  uint target_depth;
  float inv_scale_g_hi;
  float inv_scale_g_lo;
  float inv_scale_h_hi;
  float inv_scale_h_lo;
  float lambda_l1;
  float lambda_l2;
  float max_delta_step;
  float path_smooth;
  float min_sum_hess;
  float min_gain_to_split;
  uint pad0;
  uint pad1;
};

struct OblivUpdateParams {
  uint n_used;
  uint n_pad;
  uint num_level_leaves;
  uint next_num_leaves;
  uint has_bag;
  uint gh_by_pos;
  uint use_packed16;
  uint const_hess;
  uint use_col_bins;
  uint depth;
  uint check_stopped;
  uint cat_bitset_len;
};

struct OblivZeroParams {
  uint num_vec4;
  uint zero_c;
  uint check_stopped;
  uint pad0;
};

// ============================================================================
// Double-Double (dd) exact split-gain math (matching SplitGainMath in double)
// ============================================================================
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

inline dd dd_sub(dd a, dd b) { return dd_add(a, {-b.hi, -b.lo}); }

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
  return dd_add({q1, 0.0f}, {q2, 0.0f});
}

inline bool dd_gt(dd a, dd b) {
  return (a.hi > b.hi) || (a.hi == b.hi && a.lo > b.lo);
}

inline bool dd_lt(dd a, dd b) {
  return (a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo);
}

inline bool dd_eq(dd a, dd b) {
  return a.hi == b.hi && a.lo == b.lo;
}

inline dd dd_neg(dd a) { return {-a.hi, -a.lo}; }

inline dd dd_threshold_l1(dd s, float l1) {
  bool neg = (s.hi < 0.0f);
  dd ab = neg ? dd_neg(s) : s;
  dd d = dd_sub(ab, dd_make(l1));
  if (d.hi <= 0.0f) return {0.0f, 0.0f};
  return neg ? dd_neg(d) : d;
}

inline dd dd_apply_path_smooth(dd ret, float path_smooth, uint cnt, dd parent_out) {
  dd ps = dd_make(path_smooth);
  dd ratio = dd_div(dd_make((float)cnt), ps);
  dd denom_ps = dd_add(ratio, dd_make(1.0f));
  dd t1 = dd_div(dd_mul(ret, ratio), denom_ps);
  dd t2 = dd_div(parent_out, denom_ps);
  return dd_add(t1, t2);
}

inline dd dd_obliv_leaf_output(dd sum_g, dd sum_h, uint cnt, dd parent_out,
                                float l1, float l2, float max_delta, float path_smooth) {
  if (cnt == 0u) return parent_out;
  dd denom = dd_add(sum_h, dd_make(l2));
  if (!dd_gt(denom, dd_make(1e-15f))) {
    return (path_smooth > 1e-15f) ? dd_apply_path_smooth(dd_make(0.0f), path_smooth, cnt, parent_out)
                                  : dd_make(0.0f);
  }
  dd g = (l1 > 0.0f) ? dd_threshold_l1(sum_g, l1) : sum_g;
  dd ret = dd_div(dd_neg(g), denom);
  if (max_delta > 0.0f) {
    dd md = dd_make(max_delta);
    if (dd_gt(ret, md)) ret = md;
    else if (dd_lt(ret, dd_neg(md))) ret = dd_neg(md);
  }
  if (path_smooth > 1e-15f) {
    ret = dd_apply_path_smooth(ret, path_smooth, cnt, parent_out);
  }
  return ret;
}

inline dd dd_obliv_leaf_gain(dd sum_g, dd sum_h, uint cnt, dd parent_out,
                              float l1, float l2, float max_delta, float path_smooth) {
  if (cnt == 0u) return {0.0f, 0.0f};
  dd denom = dd_add(sum_h, dd_make(l2));
  if (!dd_gt(denom, dd_make(1e-15f))) return {0.0f, 0.0f};
  dd g = (l1 > 0.0f) ? dd_threshold_l1(sum_g, l1) : sum_g;
  if (max_delta <= 0.0f && path_smooth <= 1e-15f) {
    return dd_div(dd_mul(g, g), denom);
  }
  dd out = dd_obliv_leaf_output(sum_g, sum_h, cnt, parent_out, l1, l2, max_delta, path_smooth);
  dd term1 = dd_mul(dd_make(2.0f), dd_mul(g, out));
  dd term2 = dd_mul(denom, dd_mul(out, out));
  return dd_neg(dd_add(term1, term2));
}

inline ulong obliv_splitmix64(ulong x) {
  x += 0x9e3779b97f4a7c15ul;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ul;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebul;
  return x ^ (x >> 31);
}

inline void load_gh_row(device const int2* gh_buf,
                        device const uint* packed_gh,
                        uint pos,
                        uint row,
                        bool gh_by_pos,
                        bool use_packed16,
                        bool const_hess,
                        thread int& g,
                        thread int& h) {
  uint idx = gh_by_pos ? pos : row;
  if (use_packed16) {
    uint pk = packed_gh[idx];
    g = (int)(short)(pk & 0xFFFFu);
    h = const_hess ? 1 : (int)((pk - (uint)g) >> 16);
  } else {
    int2 v = gh_buf[idx];
    g = v.x;
    h = const_hess ? 1 : v.y;
  }
}

inline void atomic_add_i64_dev(device atomic_uint* lo_arr,
                               device atomic_uint* hi_arr,
                               ulong idx,
                               int val) {
  uint uval = as_type<uint>(val);
  uint prev = atomic_fetch_add_explicit(&lo_arr[idx], uval, memory_order_relaxed);
  uint carry = (prev + uval < prev) ? 1u : 0u;
  uint hi_add = ((val < 0) ? 0xFFFFFFFFu : 0u) + carry;
  if (hi_add != 0u) {
    atomic_fetch_add_explicit(&hi_arr[idx], hi_add, memory_order_relaxed);
  }
}

inline long load_i64_dev(device const uint* lo, device const uint* hi, ulong idx) {
  return (long)(((ulong)hi[idx] << 32) | (ulong)lo[idx]);
}

inline long sg_shuffle_up_long(long v, ushort delta) {
  return as_type<long>(simd_shuffle_up(as_type<uint2>(v), delta));
}

inline long sg_shuffle_long(long v, ushort lane) {
  return as_type<long>(simd_shuffle(as_type<uint2>(v), lane));
}

inline long sg_prefix_inclusive_sum_long(long v, ushort lane) {
  long x = v;
  long t = sg_shuffle_up_long(x, 1); if (lane >= 1) x += t;
  t = sg_shuffle_up_long(x, 2); if (lane >= 2) x += t;
  t = sg_shuffle_up_long(x, 4); if (lane >= 4) x += t;
  t = sg_shuffle_up_long(x, 8); if (lane >= 8) x += t;
  t = sg_shuffle_up_long(x, 16); if (lane >= 16) x += t;
  return x;
}

// ============================================================================
// 1. Vectorized zeroing inside the SAME MTLComputeCommandEncoder
// ============================================================================
kernel void obliv_zero_hist_i32(
    device uint4* hist_g [[buffer(0)]],
    device uint4* hist_h [[buffer(1)]],
    device uint4* hist_c [[buffer(2)]],
    device const OblivWholeMeta* meta [[buffer(3)]],
    constant OblivZeroParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint gsize [[threads_per_grid]])
{
  if (p.check_stopped != 0u && meta->stopped != 0u) return;
  const uint4 z = uint4(0u);
  for (uint i = gid; i < p.num_vec4; i += gsize) {
    hist_g[i] = z;
    hist_h[i] = z;
    if (p.zero_c != 0u) {
      hist_c[i] = z;
    }
  }
}

kernel void obliv_zero_hist_i64(
    device uint4* hist_g_lo [[buffer(0)]],
    device uint4* hist_g_hi [[buffer(1)]],
    device uint4* hist_h_lo [[buffer(2)]],
    device uint4* hist_h_hi [[buffer(3)]],
    device uint4* hist_c [[buffer(4)]],
    constant OblivZeroParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]],
    uint gsize [[threads_per_grid]])
{
  const uint4 z = uint4(0u);
  for (uint i = gid; i < p.num_vec4; i += gsize) {
    hist_g_lo[i] = z;
    hist_g_hi[i] = z;
    hist_h_lo[i] = z;
    hist_h_hi[i] = z;
    if (p.zero_c != 0u) {
      hist_c[i] = z;
    }
  }
}

// ============================================================================
// 2. Root initialization: leaf_ids = 0 + exact int32 root (qg, qh) reduction
// ============================================================================
kernel void obliv_init_root_i32(
    device const int2* gh_buf [[buffer(0)]],
    device const uint* packed_gh [[buffer(1)]],
    device const int* indices [[buffer(2)]],
    device ushort* leaf_ids [[buffer(3)]],
    device atomic_int* root_qg [[buffer(4)]],
    device atomic_int* root_qh [[buffer(5)]],
    constant OblivHistParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint num_tgs [[threadgroups_per_grid]])
{
  threadgroup int s_g[256];
  threadgroup int s_h[256];

  int lg = 0;
  int lh = 0;
  const bool has_bag = (p.has_bag != 0u);
  const bool gh_by_pos = (p.gh_by_pos != 0u);
  const bool use_p16 = (p.use_packed16 != 0u);
  const bool ch = (p.const_hess != 0u);

  const uint stride = num_tgs * tg_size;
  for (uint i = tgid * tg_size + tid; i < p.n_used; i += stride) {
    leaf_ids[i] = 0u;
    uint row = has_bag ? (uint)indices[i] : i;
    int g = 0, h = 0;
    load_gh_row(gh_buf, packed_gh, i, row, gh_by_pos, use_p16, ch, g, h);
    lg += g;
    lh += h;
  }
  s_g[tid] = lg;
  s_h[tid] = lh;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint off = 128u; off > 0u; off >>= 1u) {
    if (tid < off) {
      s_g[tid] += s_g[tid + off];
      s_h[tid] += s_h[tid + off];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    atomic_fetch_add_explicit(root_qg, s_g[0], memory_order_relaxed);
    atomic_fetch_add_explicit(root_qh, s_h[0], memory_order_relaxed);
  }
}

kernel void obliv_init_root_finalize(
    device const int* root_qg [[buffer(0)]],
    device const int* root_qh [[buffer(1)]],
    device OblivLeafStat* cur_leaves [[buffer(2)]],
    device OblivWholeMeta* meta [[buffer(3)]],
    constant OblivSplitParams& sp [[buffer(4)]],
    constant uint& n_used [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]])
{
  if (tid != 0u) return;
  long qg = (long)root_qg[0];
  long qh = (long)root_qh[0];
  dd inv_g = {sp.inv_scale_g_hi, sp.inv_scale_g_lo};
  dd inv_h = {sp.inv_scale_h_hi, sp.inv_scale_h_lo};
  dd sg = dd_mul(dd_from_long(qg), inv_g);
  dd sh = dd_mul(dd_from_long(qh), inv_h);
  // Root node is never path-smoothed (matches CPU/CUDA oblivious).
  dd out = dd_obliv_leaf_output(sg, sh, n_used, {0.0f, 0.0f},
                                sp.lambda_l1, sp.lambda_l2, sp.max_delta_step, 0.0f);
  dd gain = dd_obliv_leaf_gain(sg, sh, n_used, {0.0f, 0.0f},
                               sp.lambda_l1, sp.lambda_l2, sp.max_delta_step, 0.0f);
  OblivLeafStat st;
  st.qg = qg;
  st.qh = qh;
  st.out_hi = out.hi;
  st.out_lo = out.lo;
  st.gain_hi = gain.hi;
  st.gain_lo = gain.lo;
  st.count = n_used;
  st.pad0 = 0u;
  st.pad1 = 0u;
  st.pad2 = 0u;
  cur_leaves[0] = st;
  meta->actual_depth = 0u;
  meta->stopped = (n_used < 2u * sp.min_data_in_leaf) ? 1u : 0u;
}

// ============================================================================
// 3A. Threadgroup-memory int32 oblivious histogram (depths 0..3, L <= 8)
//     Constant-hessian variant: 16 KB TG memory (tg_g[2048] + tg_h[2048])
// ============================================================================
kernel void obliv_build_hist_smem_i32_ch(
    device const uchar* tiled_bins [[buffer(0)]],
    device const uchar* col_bins [[buffer(1)]],
    device const int2* gh_buf [[buffer(2)]],
    device const uint* packed_gh [[buffer(3)]],
    device const int* indices [[buffer(4)]],
    device const ushort* leaf_ids [[buffer(5)]],
    device const uint* active_feats [[buffer(6)]],
    device atomic_int* hist_g [[buffer(7)]],
    device atomic_int* hist_h [[buffer(8)]],
    device const OblivWholeMeta* meta [[buffer(9)]],
    constant OblivHistParams& p [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  if (p.check_stopped != 0u && meta->stopped != 0u) return;

  threadgroup atomic_int tg_g[2048];
  threadgroup atomic_int tg_h[2048];

  const uint L = p.num_level_leaves;
  const uint F_tile = p.feat_tile;
  const uint B = p.blocks_per_tile;
  const uint ft = tgid / B;
  const uint blk = tgid % B;
  const uint a0 = ft * F_tile;
  if (a0 >= p.num_active) return;
  const uint nfeat = min(F_tile, p.num_active - a0);
  const uint active_slots = nfeat * L * 256u;

  for (uint k = tid; k < active_slots; k += tg_size) {
    atomic_store_explicit(&tg_g[k], 0, memory_order_relaxed);
    atomic_store_explicit(&tg_h[k], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint feats[8];
  for (uint df = 0u; df < nfeat; ++df) {
    feats[df] = active_feats[a0 + df];
  }

  const uint start = (uint)(((ulong)blk * p.n_used) / B);
  const uint end = (uint)(((ulong)(blk + 1u) * p.n_used) / B);
  const bool has_bag = (p.has_bag != 0u);
  const bool gh_by_pos = (p.gh_by_pos != 0u);
  const bool use_p16 = (p.use_packed16 != 0u);
  const bool is_root = (p.depth == 0u);

  if (is_root && p.contiguous_feats != 0u && F_tile == 8u) {
    device const ulong* tile_fg = ((device const ulong*)tiled_bins) + (ulong)ft * p.n_pad;
    for (uint i = start + tid; i < end; i += tg_size) {
      uint row = has_bag ? (uint)indices[i] : i;
      int g = 0, h = 1;
      load_gh_row(gh_buf, packed_gh, i, row, gh_by_pos, use_p16, true, g, h);
      ulong b8 = tile_fg[row];
      if (nfeat == 8u) {
        uint s0 = (uint)(b8 & 0xFFUL);
        uint s1 = 256u + (uint)((b8 >> 8) & 0xFFUL);
        uint s2 = 512u + (uint)((b8 >> 16) & 0xFFUL);
        uint s3 = 768u + (uint)((b8 >> 24) & 0xFFUL);
        uint s4 = 1024u + (uint)((b8 >> 32) & 0xFFUL);
        uint s5 = 1280u + (uint)((b8 >> 40) & 0xFFUL);
        uint s6 = 1536u + (uint)((b8 >> 48) & 0xFFUL);
        uint s7 = 1792u + (uint)(b8 >> 56);
        atomic_fetch_add_explicit(&tg_g[s0], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s0], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_g[s1], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s1], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_g[s2], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s2], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_g[s3], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s3], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_g[s4], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s4], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_g[s5], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s5], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_g[s6], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s6], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_g[s7], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s7], 1, memory_order_relaxed);
      } else {
        for (uint df = 0u; df < nfeat; ++df) {
          uint s = df * 256u + (uint)((b8 >> (df * 8u)) & 0xFFUL);
          atomic_fetch_add_explicit(&tg_g[s], g, memory_order_relaxed);
          atomic_fetch_add_explicit(&tg_h[s], 1, memory_order_relaxed);
        }
      }
    }
  } else if (p.use_col_bins != 0u) {
    for (uint i = start + tid; i < end; i += tg_size) {
      uint row = has_bag ? (uint)indices[i] : i;
      uint leaf = is_root ? 0u : (uint)leaf_ids[i];
      int g = 0, h = 1;
      load_gh_row(gh_buf, packed_gh, i, row, gh_by_pos, use_p16, true, g, h);
      uint l_off = leaf * 256u;
      for (uint df = 0u; df < nfeat; ++df) {
        uint bin = (uint)col_bins[(ulong)feats[df] * p.n_pad + row];
        uint s = (df * L) * 256u + l_off + bin;
        atomic_fetch_add_explicit(&tg_g[s], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s], 1, memory_order_relaxed);
      }
    }
  } else {
    for (uint i = start + tid; i < end; i += tg_size) {
      uint row = has_bag ? (uint)indices[i] : i;
      uint leaf = is_root ? 0u : (uint)leaf_ids[i];
      int g = 0, h = 1;
      load_gh_row(gh_buf, packed_gh, i, row, gh_by_pos, use_p16, true, g, h);
      uint l_off = leaf * 256u;
      for (uint df = 0u; df < nfeat; ++df) {
        uint f = feats[df];
        uint bin = (uint)tiled_bins[((ulong)(f >> 3) * p.n_pad + row) * 8ul + (f & 7u)];
        uint s = (df * L) * 256u + l_off + bin;
        atomic_fetch_add_explicit(&tg_g[s], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s], 1, memory_order_relaxed);
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint feat_stride = L * 256u;
  device int* raw_g = (device int*)hist_g;
  device int* raw_h = (device int*)hist_h;
  for (uint k = tid; k < active_slots; k += tg_size) {
    int vh = atomic_load_explicit(&tg_h[k], memory_order_relaxed);
    uint df = k / feat_stride;
    uint rem = k - df * feat_stride;
    ulong gslot = (ulong)(a0 + df) * (ulong)feat_stride + (ulong)rem;
    if (B == 1u) {
      raw_g[gslot] = atomic_load_explicit(&tg_g[k], memory_order_relaxed);
      raw_h[gslot] = vh;
    } else if (vh != 0) {
      int vg = atomic_load_explicit(&tg_g[k], memory_order_relaxed);
      atomic_fetch_add_explicit(&hist_g[gslot], vg, memory_order_relaxed);
      atomic_fetch_add_explicit(&hist_h[gslot], vh, memory_order_relaxed);
    }
  }
}

// ============================================================================
// 3B. Threadgroup-memory int32 oblivious histogram (depths 0..3, L <= 8)
//     Variable-hessian variant: 24 KB TG memory (tg_g + tg_h + tg_c)
// ============================================================================
kernel void obliv_build_hist_smem_i32_vh(
    device const uchar* tiled_bins [[buffer(0)]],
    device const uchar* col_bins [[buffer(1)]],
    device const int2* gh_buf [[buffer(2)]],
    device const uint* packed_gh [[buffer(3)]],
    device const int* indices [[buffer(4)]],
    device const ushort* leaf_ids [[buffer(5)]],
    device const uint* active_feats [[buffer(6)]],
    device atomic_int* hist_g [[buffer(7)]],
    device atomic_int* hist_h [[buffer(8)]],
    device atomic_uint* hist_c [[buffer(9)]],
    device const OblivWholeMeta* meta [[buffer(10)]],
    constant OblivHistParams& p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  if (p.check_stopped != 0u && meta->stopped != 0u) return;

  threadgroup atomic_int tg_g[2048];
  threadgroup atomic_int tg_h[2048];
  threadgroup atomic_uint tg_c[2048];

  const uint L = p.num_level_leaves;
  const uint F_tile = p.feat_tile;
  const uint B = p.blocks_per_tile;
  const uint ft = tgid / B;
  const uint blk = tgid % B;
  const uint a0 = ft * F_tile;
  if (a0 >= p.num_active) return;
  const uint nfeat = min(F_tile, p.num_active - a0);
  const uint active_slots = nfeat * L * 256u;

  for (uint k = tid; k < active_slots; k += tg_size) {
    atomic_store_explicit(&tg_g[k], 0, memory_order_relaxed);
    atomic_store_explicit(&tg_h[k], 0, memory_order_relaxed);
    atomic_store_explicit(&tg_c[k], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint feats[8];
  for (uint df = 0u; df < nfeat; ++df) {
    feats[df] = active_feats[a0 + df];
  }

  const uint start = (uint)(((ulong)blk * p.n_used) / B);
  const uint end = (uint)(((ulong)(blk + 1u) * p.n_used) / B);
  const bool has_bag = (p.has_bag != 0u);
  const bool gh_by_pos = (p.gh_by_pos != 0u);
  const bool use_p16 = (p.use_packed16 != 0u);
  const bool is_root = (p.depth == 0u);

  if (is_root && p.contiguous_feats != 0u && F_tile == 8u) {
    device const ulong* tile_fg = ((device const ulong*)tiled_bins) + (ulong)ft * p.n_pad;
    for (uint i = start + tid; i < end; i += tg_size) {
      uint row = has_bag ? (uint)indices[i] : i;
      int g = 0, h = 0;
      load_gh_row(gh_buf, packed_gh, i, row, gh_by_pos, use_p16, false, g, h);
      ulong b8 = tile_fg[row];
      for (uint df = 0u; df < nfeat; ++df) {
        uint s = df * 256u + (uint)((b8 >> (df * 8u)) & 0xFFUL);
        atomic_fetch_add_explicit(&tg_g[s], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s], h, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_c[s], 1u, memory_order_relaxed);
      }
    }
  } else if (p.use_col_bins != 0u) {
    for (uint i = start + tid; i < end; i += tg_size) {
      uint row = has_bag ? (uint)indices[i] : i;
      uint leaf = is_root ? 0u : (uint)leaf_ids[i];
      int g = 0, h = 0;
      load_gh_row(gh_buf, packed_gh, i, row, gh_by_pos, use_p16, false, g, h);
      uint l_off = leaf * 256u;
      for (uint df = 0u; df < nfeat; ++df) {
        uint bin = (uint)col_bins[(ulong)feats[df] * p.n_pad + row];
        uint s = (df * L) * 256u + l_off + bin;
        atomic_fetch_add_explicit(&tg_g[s], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s], h, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_c[s], 1u, memory_order_relaxed);
      }
    }
  } else {
    for (uint i = start + tid; i < end; i += tg_size) {
      uint row = has_bag ? (uint)indices[i] : i;
      uint leaf = is_root ? 0u : (uint)leaf_ids[i];
      int g = 0, h = 0;
      load_gh_row(gh_buf, packed_gh, i, row, gh_by_pos, use_p16, false, g, h);
      uint l_off = leaf * 256u;
      for (uint df = 0u; df < nfeat; ++df) {
        uint f = feats[df];
        uint bin = (uint)tiled_bins[((ulong)(f >> 3) * p.n_pad + row) * 8ul + (f & 7u)];
        uint s = (df * L) * 256u + l_off + bin;
        atomic_fetch_add_explicit(&tg_g[s], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s], h, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_c[s], 1u, memory_order_relaxed);
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint feat_stride = L * 256u;
  device int* raw_g = (device int*)hist_g;
  device int* raw_h = (device int*)hist_h;
  device uint* raw_c = (device uint*)hist_c;
  for (uint k = tid; k < active_slots; k += tg_size) {
    uint vc = atomic_load_explicit(&tg_c[k], memory_order_relaxed);
    uint df = k / feat_stride;
    uint rem = k - df * feat_stride;
    ulong gslot = (ulong)(a0 + df) * (ulong)feat_stride + (ulong)rem;
    if (B == 1u) {
      raw_g[gslot] = atomic_load_explicit(&tg_g[k], memory_order_relaxed);
      raw_h[gslot] = atomic_load_explicit(&tg_h[k], memory_order_relaxed);
      raw_c[gslot] = vc;
    } else if (vc != 0u) {
      int vg = atomic_load_explicit(&tg_g[k], memory_order_relaxed);
      int vh = atomic_load_explicit(&tg_h[k], memory_order_relaxed);
      atomic_fetch_add_explicit(&hist_g[gslot], vg, memory_order_relaxed);
      atomic_fetch_add_explicit(&hist_h[gslot], vh, memory_order_relaxed);
      atomic_fetch_add_explicit(&hist_c[gslot], vc, memory_order_relaxed);
    }
  }
}

// ============================================================================
// 3C. Global L2-atomic int32 oblivious histogram (depths >= 4, L >= 16)
//     Amortizes leaf_id + gh loads across 8 features per threadgroup!
// ============================================================================
kernel void obliv_build_hist_global_i32(
    device const uchar* tiled_bins [[buffer(0)]],
    device const uchar* col_bins [[buffer(1)]],
    device const int2* gh_buf [[buffer(2)]],
    device const uint* packed_gh [[buffer(3)]],
    device const int* indices [[buffer(4)]],
    device const ushort* leaf_ids [[buffer(5)]],
    device const uint* active_feats [[buffer(6)]],
    device atomic_int* hist_g [[buffer(7)]],
    device atomic_int* hist_h [[buffer(8)]],
    device atomic_uint* hist_c [[buffer(9)]],
    device const OblivWholeMeta* meta [[buffer(10)]],
    constant OblivHistParams& p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  if (p.check_stopped != 0u && meta->stopped != 0u) return;

  const uint L = p.num_level_leaves;
  const uint B = p.blocks_per_tile;
  const uint ft = tgid / B;
  const uint blk = tgid % B;
  const uint a0 = ft * 8u;
  if (a0 >= p.num_active) return;
  const uint nfeat = min(8u, p.num_active - a0);

  uint feats[8];
  for (uint df = 0u; df < nfeat; ++df) {
    feats[df] = active_feats[a0 + df];
  }

  const uint start = (uint)(((ulong)blk * p.n_used) / B);
  const uint end = (uint)(((ulong)(blk + 1u) * p.n_used) / B);
  const bool has_bag = (p.has_bag != 0u);
  const bool gh_by_pos = (p.gh_by_pos != 0u);
  const bool use_p16 = (p.use_packed16 != 0u);
  const bool ch = (p.const_hess != 0u);
  const ulong feat_stride = (ulong)L * 256ul;

  if (p.contiguous_feats != 0u) {
    device const ulong* tile_fg = ((device const ulong*)tiled_bins) + (ulong)ft * p.n_pad;
    for (uint i = start + tid; i < end; i += tg_size) {
      uint row = has_bag ? (uint)indices[i] : i;
      ulong l_off = (ulong)leaf_ids[i] * 256ul;
      int g = 0, h = 1;
      load_gh_row(gh_buf, packed_gh, i, row, gh_by_pos, use_p16, ch, g, h);
      ulong b8 = tile_fg[row];
      ulong fbase = (ulong)a0 * feat_stride + l_off;
      for (uint df = 0u; df < nfeat; ++df) {
        ulong gslot = fbase + (ulong)df * feat_stride + ((b8 >> (df * 8u)) & 0xFFUL);
        atomic_fetch_add_explicit(&hist_g[gslot], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist_h[gslot], h, memory_order_relaxed);
        if (!ch) {
          atomic_fetch_add_explicit(&hist_c[gslot], 1u, memory_order_relaxed);
        }
      }
    }
  } else if (p.use_col_bins != 0u) {
    for (uint i = start + tid; i < end; i += tg_size) {
      uint row = has_bag ? (uint)indices[i] : i;
      ulong l_off = (ulong)leaf_ids[i] * 256ul;
      int g = 0, h = 1;
      load_gh_row(gh_buf, packed_gh, i, row, gh_by_pos, use_p16, ch, g, h);
      ulong fbase = (ulong)a0 * feat_stride + l_off;
      for (uint df = 0u; df < nfeat; ++df) {
        ulong bin = (ulong)col_bins[(ulong)feats[df] * p.n_pad + row];
        ulong gslot = fbase + (ulong)df * feat_stride + bin;
        atomic_fetch_add_explicit(&hist_g[gslot], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist_h[gslot], h, memory_order_relaxed);
        if (!ch) {
          atomic_fetch_add_explicit(&hist_c[gslot], 1u, memory_order_relaxed);
        }
      }
    }
  } else {
    for (uint i = start + tid; i < end; i += tg_size) {
      uint row = has_bag ? (uint)indices[i] : i;
      ulong l_off = (ulong)leaf_ids[i] * 256ul;
      int g = 0, h = 1;
      load_gh_row(gh_buf, packed_gh, i, row, gh_by_pos, use_p16, ch, g, h);
      ulong fbase = (ulong)a0 * feat_stride + l_off;
      for (uint df = 0u; df < nfeat; ++df) {
        uint f = feats[df];
        ulong bin = (ulong)tiled_bins[((ulong)(f >> 3) * p.n_pad + row) * 8ul + (f & 7u)];
        ulong gslot = fbase + (ulong)df * feat_stride + bin;
        atomic_fetch_add_explicit(&hist_g[gslot], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist_h[gslot], h, memory_order_relaxed);
        if (!ch) {
          atomic_fetch_add_explicit(&hist_c[gslot], 1u, memory_order_relaxed);
        }
      }
    }
  }
}

// ============================================================================
// 3D. Exact 64-bit split-lo/hi oblivious histogram (>2M rows or outlier grads)
// ============================================================================
kernel void obliv_build_hist_i64(
    device const uchar* tiled_bins [[buffer(0)]],
    device const uchar* col_bins [[buffer(1)]],
    device const int2* gh_buf [[buffer(2)]],
    device const int* indices [[buffer(3)]],
    device const ushort* leaf_ids [[buffer(4)]],
    device const uint* active_feats [[buffer(5)]],
    device atomic_uint* hist_g_lo [[buffer(6)]],
    device atomic_uint* hist_g_hi [[buffer(7)]],
    device atomic_uint* hist_h_lo [[buffer(8)]],
    device atomic_uint* hist_h_hi [[buffer(9)]],
    device atomic_uint* hist_c [[buffer(10)]],
    constant OblivHistParams& p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  const uint L = p.num_level_leaves;
  const uint B = p.blocks_per_tile;
  const uint ft = tgid / B;
  const uint blk = tgid % B;
  const uint a0 = ft * 8u;
  if (a0 >= p.num_active) return;
  const uint nfeat = min(8u, p.num_active - a0);

  uint feats[8];
  for (uint df = 0u; df < nfeat; ++df) {
    feats[df] = active_feats[a0 + df];
  }

  const uint start = (uint)(((ulong)blk * p.n_used) / B);
  const uint end = (uint)(((ulong)(blk + 1u) * p.n_used) / B);
  const bool has_bag = (p.has_bag != 0u);
  const bool gh_by_pos = (p.gh_by_pos != 0u);
  const bool ch = (p.const_hess != 0u);
  const bool is_root = (p.depth == 0u);
  const ulong feat_stride = (ulong)L * 256ul;

  for (uint i = start + tid; i < end; i += tg_size) {
    uint row = has_bag ? (uint)indices[i] : i;
    ulong l_off = is_root ? 0ul : ((ulong)leaf_ids[i] * 256ul);
    uint gh_idx = gh_by_pos ? i : row;
    int2 gh = gh_buf[gh_idx];
    int g = gh.x;
    int h = ch ? 1 : gh.y;
    ulong fbase = (ulong)a0 * feat_stride + l_off;
    for (uint df = 0u; df < nfeat; ++df) {
      uint f = feats[df];
      ulong bin = (p.use_col_bins != 0u)
                      ? (ulong)col_bins[(ulong)f * p.n_pad + row]
                      : (ulong)tiled_bins[((ulong)(f >> 3) * p.n_pad + row) * 8ul + (f & 7u)];
      ulong gslot = fbase + (ulong)df * feat_stride + bin;
      atomic_add_i64_dev(hist_g_lo, hist_g_hi, gslot, g);
      atomic_add_i64_dev(hist_h_lo, hist_h_hi, gslot, h);
      if (!ch) {
        atomic_fetch_add_explicit(&hist_c[gslot], 1u, memory_order_relaxed);
      }
    }
  }
}

// ============================================================================
// 4A. Deterministic Numerical Oblivious Split Finder (i32 histograms)
//     1 threadgroup (256 threads = 8 simdgroups) per active feature.
//     Zero FP atomics, coalesced simdgroup prefix scan, exact DD math!
// ============================================================================
kernel void obliv_find_best_num_i32(
    device const OblivFeatMeta* feat_metas [[buffer(0)]],
    device const uint* active_feats [[buffer(1)]],
    device int* hist_g [[buffer(2)]],
    device int* hist_h [[buffer(3)]],
    device uint* hist_c [[buffer(4)]],
    device const OblivLeafStat* cur_leaves [[buffer(5)]],
    device OblivFeatureBest* out_best [[buffer(6)]],
    device const OblivWholeMeta* meta [[buffer(7)]],
    constant OblivSplitParams& sp [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  if (sp.check_stopped != 0u && meta->stopped != 0u) return;
  if (tgid >= sp.num_active) return;

  const uint gpu_feat = active_feats[tgid];
  const OblivFeatMeta fm = feat_metas[gpu_feat];
  const int num_bin = (int)fm.num_bin;

  if (fm.is_categorical != 0u || num_bin <= 1) {
    if (tid == 0u) {
      OblivFeatureBest empty;
      empty.gain_hi = -1e30f;
      empty.gain_lo = 0.0f;
      empty.threshold = 0u;
      empty.default_left = 1u;
      empty.valid = 0u;
      empty.gpu_feat = gpu_feat;
      empty.inner_feat = fm.inner_feat;
      empty.real_feat = fm.real_feat;
      out_best[tgid] = empty;
    }
    return;
  }

  const uint L = sp.num_level_leaves;
  const bool ch = (sp.const_hess != 0u);
  const ulong feat_base = (ulong)tgid * (ulong)L * 256ul;

  // Phase 1: Coalesced simdgroup-accelerated inclusive prefix scan per leaf (in-place).
  const uint sg = tid >> 5;
  const uint lane = tid & 31u;
  const uint num_chunks = (fm.num_bin + 31u) >> 5;
  for (uint u = sg; u < L; u += 8u) {
    ulong u_base = feat_base + (ulong)u * 256ul;
    int carry_g = 0;
    int carry_h = 0;
    uint carry_c = 0u;
    for (uint chunk = 0u; chunk < num_chunks; ++chunk) {
      uint b = (chunk << 5) + lane;
      bool in_r = (b < fm.num_bin);
      int vg = in_r ? hist_g[u_base + b] : 0;
      int vh = in_r ? hist_h[u_base + b] : 0;
      uint vc = in_r ? (ch ? (uint)vh : hist_c[u_base + b]) : 0u;
      int pg = simd_prefix_inclusive_sum(vg) + carry_g;
      int ph = simd_prefix_inclusive_sum(vh) + carry_h;
      uint pc = ch ? (uint)ph : (simd_prefix_inclusive_sum(vc) + carry_c);
      if (in_r) {
        hist_g[u_base + b] = pg;
        hist_h[u_base + b] = ph;
        if (!ch) hist_c[u_base + b] = pc;
      }
      carry_g = simd_shuffle(pg, 31u);
      carry_h = simd_shuffle(ph, 31u);
      carry_c = simd_shuffle(pc, 31u);
    }
  }
  threadgroup_barrier(mem_flags::mem_device);

  // Phase 2: Thread tid owns threshold thr = tid and sums gain across all leaves in exact order.
  const bool is_zero_missing = (fm.missing_type == 1u);
  const bool is_nan_missing = (fm.missing_type == 2u);
  const int max_thr_def_right = num_bin - 2;
  const int max_thr_def_left = is_nan_missing ? (num_bin - 3) : (num_bin - 2);
  const int num_dirs = (is_zero_missing || is_nan_missing) ? 2 : 1;

  int forced_thr = -1;
  if (sp.extra_trees != 0u && max_thr_def_right >= 0) {
    ulong tree_idx = ((ulong)sp.tree_idx_hi << 32) | (ulong)sp.tree_idx_lo;
    ulong h = obliv_splitmix64(
        ((ulong)sp.extra_seed << 32) ^
        (tree_idx * 0x9e3779b97f4a7c15ul) ^
        ((ulong)sp.depth << 20) ^
        (ulong)(uint)fm.real_feat);
    forced_thr = (int)(h % (ulong)(max_thr_def_right + 1));
  }

  const dd inv_g = {sp.inv_scale_g_hi, sp.inv_scale_g_lo};
  const dd inv_h = {sp.inv_scale_h_hi, sp.inv_scale_h_lo};
  const dd min_sh_dd = dd_make(sp.min_sum_hess);
  const dd min_gain_dd = dd_make(sp.min_gain_to_split);
  const int thr = (int)tid;

  dd t_best_gain = {-1e30f, 0.0f};
  uint t_best_thr = 0u;
  uint t_best_dir = 2u;
  uint t_best_valid = 0u;

  for (int dir = 0; dir < num_dirs; ++dir) {
    const bool def_left = (num_dirs == 1) ? true : (dir == 0);
    const int max_thr = def_left ? max_thr_def_left : max_thr_def_right;
    if (thr <= max_thr && (forced_thr < 0 || thr == forced_thr)) {
      if (!(is_zero_missing && (uint)thr == fm.default_bin && !(def_left && fm.default_bin == 0u))) {
        dd total_gain = {0.0f, 0.0f};
        uint valid_flags = 0u;
        for (uint u = 0u; u < L; ++u) {
          const OblivLeafStat ls = cur_leaves[u];
          if (ls.count == 0u) continue;
          const ulong u_base = feat_base + (ulong)u * 256ul;
          long lq_g = (long)hist_g[u_base + (uint)thr];
          long lq_h = (long)hist_h[u_base + (uint)thr];
          uint lc = ch ? (uint)lq_h : hist_c[u_base + (uint)thr];
          if (is_nan_missing && def_left) {
            const uint m = fm.num_bin - 1u;
            lq_g += (long)hist_g[u_base + m] - (long)hist_g[u_base + m - 1u];
            lq_h += (long)hist_h[u_base + m] - (long)hist_h[u_base + m - 1u];
            lc += ch ? (uint)(hist_h[u_base + m] - hist_h[u_base + m - 1u])
                     : (hist_c[u_base + m] - hist_c[u_base + m - 1u]);
          } else if (is_zero_missing && fm.default_bin < fm.num_bin) {
            const uint m = fm.default_bin;
            if (def_left && (uint)thr < m) {
              lq_g += (long)hist_g[u_base + m] - ((m > 0u) ? (long)hist_g[u_base + m - 1u] : 0l);
              lq_h += (long)hist_h[u_base + m] - ((m > 0u) ? (long)hist_h[u_base + m - 1u] : 0l);
              uint mc = ch ? (uint)(hist_h[u_base + m] - ((m > 0u) ? hist_h[u_base + m - 1u] : 0))
                           : (hist_c[u_base + m] - ((m > 0u) ? hist_c[u_base + m - 1u] : 0u));
              lc += mc;
            } else if (!def_left && (uint)thr >= m) {
              lq_g -= (long)hist_g[u_base + m] - ((m > 0u) ? (long)hist_g[u_base + m - 1u] : 0l);
              lq_h -= (long)hist_h[u_base + m] - ((m > 0u) ? (long)hist_h[u_base + m - 1u] : 0l);
              uint mc = ch ? (uint)(hist_h[u_base + m] - ((m > 0u) ? hist_h[u_base + m - 1u] : 0))
                           : (hist_c[u_base + m] - ((m > 0u) ? hist_c[u_base + m - 1u] : 0u));
              lc -= mc;
            }
          }
          const uint rc = ls.count - lc;
          if (lc == 0u || rc == 0u) continue;
          const dd lh_dd = dd_mul(dd_from_long(lq_h), inv_h);
          const dd rh_dd = dd_mul(dd_from_long(ls.qh - lq_h), inv_h);
          if (lc < sp.min_data_in_leaf || rc < sp.min_data_in_leaf ||
              dd_lt(lh_dd, min_sh_dd) || dd_lt(rh_dd, min_sh_dd)) {
            valid_flags |= 2u;
            break;
          }
          const dd lg_dd = dd_mul(dd_from_long(lq_g), inv_g);
          const dd rg_dd = dd_mul(dd_from_long(ls.qg - lq_g), inv_g);
          const dd pout = {ls.out_hi, ls.out_lo};
          const dd pgain = {ls.gain_hi, ls.gain_lo};
          const dd lgain = dd_obliv_leaf_gain(lg_dd, lh_dd, lc, pout,
                                              sp.lambda_l1, sp.lambda_l2, sp.max_delta_step, sp.path_smooth);
          const dd rgain = dd_obliv_leaf_gain(rg_dd, rh_dd, rc, pout,
                                              sp.lambda_l1, sp.lambda_l2, sp.max_delta_step, sp.path_smooth);
          const dd delta = dd_sub(dd_add(lgain, rgain), pgain);
          total_gain = dd_add(total_gain, delta);
          valid_flags |= 1u;
        }
        if (valid_flags == 1u && dd_gt(total_gain, min_gain_dd)) {
          const uint cur_dir = (uint)dir;
          const bool better =
              (t_best_valid == 0u) ||
              dd_gt(total_gain, t_best_gain) ||
              (dd_eq(total_gain, t_best_gain) &&
               (cur_dir < t_best_dir || (cur_dir == t_best_dir && (uint)thr < t_best_thr)));
          if (better) {
            t_best_gain = total_gain;
            t_best_thr = (uint)thr;
            t_best_dir = cur_dir;
            t_best_valid = 1u;
          }
        }
      }
    }
  }

  // Phase 3: Deterministic tree reduction across 256 threads with exact (gain, dir, thr) tie-break.
  threadgroup float s_ghi[256];
  threadgroup float s_glo[256];
  threadgroup uint s_thr[256];
  threadgroup uint s_dir[256];
  threadgroup uint s_val[256];

  s_ghi[tid] = t_best_gain.hi;
  s_glo[tid] = t_best_gain.lo;
  s_thr[tid] = t_best_thr;
  s_dir[tid] = t_best_dir;
  s_val[tid] = t_best_valid;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint off = 128u; off > 0u; off >>= 1u) {
    if (tid < off) {
      uint o = tid + off;
      if (s_val[o] != 0u) {
        dd ga = {s_ghi[tid], s_glo[tid]};
        dd gb = {s_ghi[o], s_glo[o]};
        bool take = (s_val[tid] == 0u) ||
                    dd_gt(gb, ga) ||
                    (dd_eq(gb, ga) &&
                     (s_dir[o] < s_dir[tid] || (s_dir[o] == s_dir[tid] && s_thr[o] < s_thr[tid])));
        if (take) {
          s_ghi[tid] = s_ghi[o];
          s_glo[tid] = s_glo[o];
          s_thr[tid] = s_thr[o];
          s_dir[tid] = s_dir[o];
          s_val[tid] = 1u;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    OblivFeatureBest res;
    res.gain_hi = (s_val[0] != 0u) ? s_ghi[0] : -1e30f;
    res.gain_lo = (s_val[0] != 0u) ? s_glo[0] : 0.0f;
    res.threshold = (s_val[0] != 0u) ? s_thr[0] : 0u;
    res.default_left = (num_dirs == 1) ? 1u : ((s_dir[0] == 0u) ? 1u : 0u);
    res.valid = s_val[0];
    res.gpu_feat = gpu_feat;
    res.inner_feat = fm.inner_feat;
    res.real_feat = fm.real_feat;
    out_best[tgid] = res;
  }
}

// ============================================================================
// 4B. Deterministic Numerical Oblivious Split Finder (i64 split-lo/hi hist)
// ============================================================================
kernel void obliv_find_best_num_i64(
    device const OblivFeatMeta* feat_metas [[buffer(0)]],
    device const uint* active_feats [[buffer(1)]],
    device uint* hist_g_lo [[buffer(2)]],
    device uint* hist_g_hi [[buffer(3)]],
    device uint* hist_h_lo [[buffer(4)]],
    device uint* hist_h_hi [[buffer(5)]],
    device uint* hist_c [[buffer(6)]],
    device const OblivLeafStat* cur_leaves [[buffer(7)]],
    device OblivFeatureBest* out_best [[buffer(8)]],
    constant OblivSplitParams& sp [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  if (tgid >= sp.num_active) return;

  const uint gpu_feat = active_feats[tgid];
  const OblivFeatMeta fm = feat_metas[gpu_feat];
  const int num_bin = (int)fm.num_bin;

  if (fm.is_categorical != 0u || num_bin <= 1) {
    if (tid == 0u) {
      OblivFeatureBest empty;
      empty.gain_hi = -1e30f;
      empty.gain_lo = 0.0f;
      empty.threshold = 0u;
      empty.default_left = 1u;
      empty.valid = 0u;
      empty.gpu_feat = gpu_feat;
      empty.inner_feat = fm.inner_feat;
      empty.real_feat = fm.real_feat;
      out_best[tgid] = empty;
    }
    return;
  }

  const uint L = sp.num_level_leaves;
  const bool ch = (sp.const_hess != 0u);
  const ulong feat_base = (ulong)tgid * (ulong)L * 256ul;

  const uint sg = tid >> 5;
  const ushort lane = (ushort)(tid & 31u);
  const uint num_chunks = (fm.num_bin + 31u) >> 5;
  for (uint u = sg; u < L; u += 8u) {
    ulong u_base = feat_base + (ulong)u * 256ul;
    long carry_g = 0l;
    long carry_h = 0l;
    uint carry_c = 0u;
    for (uint chunk = 0u; chunk < num_chunks; ++chunk) {
      uint b = (chunk << 5) + (uint)lane;
      bool in_r = (b < fm.num_bin);
      long vg = in_r ? (long)(((ulong)hist_g_hi[u_base + b] << 32) | (ulong)hist_g_lo[u_base + b]) : 0l;
      long vh = in_r ? (long)(((ulong)hist_h_hi[u_base + b] << 32) | (ulong)hist_h_lo[u_base + b]) : 0l;
      uint vc = in_r ? (ch ? (uint)vh : hist_c[u_base + b]) : 0u;
      long pg = sg_prefix_inclusive_sum_long(vg, lane) + carry_g;
      long ph = sg_prefix_inclusive_sum_long(vh, lane) + carry_h;
      uint pc = ch ? (uint)ph : (simd_prefix_inclusive_sum(vc) + carry_c);
      if (in_r) {
        ulong upg = (ulong)pg;
        ulong uph = (ulong)ph;
        hist_g_lo[u_base + b] = (uint)(upg & 0xFFFFFFFFUL);
        hist_g_hi[u_base + b] = (uint)(upg >> 32);
        hist_h_lo[u_base + b] = (uint)(uph & 0xFFFFFFFFUL);
        hist_h_hi[u_base + b] = (uint)(uph >> 32);
        if (!ch) hist_c[u_base + b] = pc;
      }
      carry_g = sg_shuffle_long(pg, 31);
      carry_h = sg_shuffle_long(ph, 31);
      carry_c = simd_shuffle(pc, 31u);
    }
  }
  threadgroup_barrier(mem_flags::mem_device);

  const bool is_zero_missing = (fm.missing_type == 1u);
  const bool is_nan_missing = (fm.missing_type == 2u);
  const int max_thr_def_right = num_bin - 2;
  const int max_thr_def_left = is_nan_missing ? (num_bin - 3) : (num_bin - 2);
  const int num_dirs = (is_zero_missing || is_nan_missing) ? 2 : 1;

  int forced_thr = -1;
  if (sp.extra_trees != 0u && max_thr_def_right >= 0) {
    ulong tree_idx = ((ulong)sp.tree_idx_hi << 32) | (ulong)sp.tree_idx_lo;
    ulong h = obliv_splitmix64(
        ((ulong)sp.extra_seed << 32) ^
        (tree_idx * 0x9e3779b97f4a7c15ul) ^
        ((ulong)sp.depth << 20) ^
        (ulong)(uint)fm.real_feat);
    forced_thr = (int)(h % (ulong)(max_thr_def_right + 1));
  }

  const dd inv_g = {sp.inv_scale_g_hi, sp.inv_scale_g_lo};
  const dd inv_h = {sp.inv_scale_h_hi, sp.inv_scale_h_lo};
  const dd min_sh_dd = dd_make(sp.min_sum_hess);
  const dd min_gain_dd = dd_make(sp.min_gain_to_split);
  const int thr = (int)tid;

  dd t_best_gain = {-1e30f, 0.0f};
  uint t_best_thr = 0u;
  uint t_best_dir = 2u;
  uint t_best_valid = 0u;

  for (int dir = 0; dir < num_dirs; ++dir) {
    const bool def_left = (num_dirs == 1) ? true : (dir == 0);
    const int max_thr = def_left ? max_thr_def_left : max_thr_def_right;
    if (thr <= max_thr && (forced_thr < 0 || thr == forced_thr)) {
      if (!(is_zero_missing && (uint)thr == fm.default_bin && !(def_left && fm.default_bin == 0u))) {
        dd total_gain = {0.0f, 0.0f};
        uint valid_flags = 0u;
        for (uint u = 0u; u < L; ++u) {
          const OblivLeafStat ls = cur_leaves[u];
          if (ls.count == 0u) continue;
          const ulong u_base = feat_base + (ulong)u * 256ul;
          long lq_g = load_i64_dev(hist_g_lo, hist_g_hi, u_base + (uint)thr);
          long lq_h = load_i64_dev(hist_h_lo, hist_h_hi, u_base + (uint)thr);
          uint lc = ch ? (uint)lq_h : hist_c[u_base + (uint)thr];
          if (is_nan_missing && def_left) {
            const uint m = fm.num_bin - 1u;
            long mg = load_i64_dev(hist_g_lo, hist_g_hi, u_base + m) - load_i64_dev(hist_g_lo, hist_g_hi, u_base + m - 1u);
            long mh = load_i64_dev(hist_h_lo, hist_h_hi, u_base + m) - load_i64_dev(hist_h_lo, hist_h_hi, u_base + m - 1u);
            lq_g += mg;
            lq_h += mh;
            lc += ch ? (uint)mh : (hist_c[u_base + m] - hist_c[u_base + m - 1u]);
          } else if (is_zero_missing && fm.default_bin < fm.num_bin) {
            const uint m = fm.default_bin;
            if ((def_left && (uint)thr < m) || (!def_left && (uint)thr >= m)) {
              long mg = load_i64_dev(hist_g_lo, hist_g_hi, u_base + m) -
                        ((m > 0u) ? load_i64_dev(hist_g_lo, hist_g_hi, u_base + m - 1u) : 0L);
              long mh = load_i64_dev(hist_h_lo, hist_h_hi, u_base + m) -
                        ((m > 0u) ? load_i64_dev(hist_h_lo, hist_h_hi, u_base + m - 1u) : 0L);
              uint mc = ch ? (uint)mh : (hist_c[u_base + m] - ((m > 0u) ? hist_c[u_base + m - 1u] : 0u));
              if (def_left) {
                lq_g += mg; lq_h += mh; lc += mc;
              } else {
                lq_g -= mg; lq_h -= mh; lc -= mc;
              }
            }
          }
          const uint rc = ls.count - lc;
          if (lc == 0u || rc == 0u) continue;
          const dd lh_dd = dd_mul(dd_from_long(lq_h), inv_h);
          const dd rh_dd = dd_mul(dd_from_long(ls.qh - lq_h), inv_h);
          if (lc < sp.min_data_in_leaf || rc < sp.min_data_in_leaf ||
              dd_lt(lh_dd, min_sh_dd) || dd_lt(rh_dd, min_sh_dd)) {
            valid_flags |= 2u;
            break;
          }
          const dd lg_dd = dd_mul(dd_from_long(lq_g), inv_g);
          const dd rg_dd = dd_mul(dd_from_long(ls.qg - lq_g), inv_g);
          const dd pout = {ls.out_hi, ls.out_lo};
          const dd pgain = {ls.gain_hi, ls.gain_lo};
          const dd lgain = dd_obliv_leaf_gain(lg_dd, lh_dd, lc, pout,
                                              sp.lambda_l1, sp.lambda_l2, sp.max_delta_step, sp.path_smooth);
          const dd rgain = dd_obliv_leaf_gain(rg_dd, rh_dd, rc, pout,
                                              sp.lambda_l1, sp.lambda_l2, sp.max_delta_step, sp.path_smooth);
          const dd delta = dd_sub(dd_add(lgain, rgain), pgain);
          total_gain = dd_add(total_gain, delta);
          valid_flags |= 1u;
        }
        if (valid_flags == 1u && dd_gt(total_gain, min_gain_dd)) {
          const uint cur_dir = (uint)dir;
          const bool better =
              (t_best_valid == 0u) ||
              dd_gt(total_gain, t_best_gain) ||
              (dd_eq(total_gain, t_best_gain) &&
               (cur_dir < t_best_dir || (cur_dir == t_best_dir && (uint)thr < t_best_thr)));
          if (better) {
            t_best_gain = total_gain;
            t_best_thr = (uint)thr;
            t_best_dir = cur_dir;
            t_best_valid = 1u;
          }
        }
      }
    }
  }

  threadgroup float s_ghi[256];
  threadgroup float s_glo[256];
  threadgroup uint s_thr[256];
  threadgroup uint s_dir[256];
  threadgroup uint s_val[256];

  s_ghi[tid] = t_best_gain.hi;
  s_glo[tid] = t_best_gain.lo;
  s_thr[tid] = t_best_thr;
  s_dir[tid] = t_best_dir;
  s_val[tid] = t_best_valid;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint off = 128u; off > 0u; off >>= 1u) {
    if (tid < off) {
      uint o = tid + off;
      if (s_val[o] != 0u) {
        dd ga = {s_ghi[tid], s_glo[tid]};
        dd gb = {s_ghi[o], s_glo[o]};
        bool take = (s_val[tid] == 0u) ||
                    dd_gt(gb, ga) ||
                    (dd_eq(gb, ga) &&
                     (s_dir[o] < s_dir[tid] || (s_dir[o] == s_dir[tid] && s_thr[o] < s_thr[tid])));
        if (take) {
          s_ghi[tid] = s_ghi[o];
          s_glo[tid] = s_glo[o];
          s_thr[tid] = s_thr[o];
          s_dir[tid] = s_dir[o];
          s_val[tid] = 1u;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    OblivFeatureBest res;
    res.gain_hi = (s_val[0] != 0u) ? s_ghi[0] : -1e30f;
    res.gain_lo = (s_val[0] != 0u) ? s_glo[0] : 0.0f;
    res.threshold = (s_val[0] != 0u) ? s_thr[0] : 0u;
    res.default_left = (num_dirs == 1) ? 1u : ((s_dir[0] == 0u) ? 1u : 0u);
    res.valid = s_val[0];
    res.gpu_feat = gpu_feat;
    res.inner_feat = fm.inner_feat;
    res.real_feat = fm.real_feat;
    out_best[tgid] = res;
  }
}

// ============================================================================
// 5. Global level best-split selection + zero next-level leaf accumulators
// ============================================================================
kernel void obliv_select_best_level_split(
    device const OblivFeatureBest* feat_best [[buffer(0)]],
    device OblivFeatureBest* level_splits [[buffer(1)]],
    device OblivWholeMeta* meta [[buffer(2)]],
    device int* next_leaf_qg [[buffer(3)]],
    device int* next_leaf_qh [[buffer(4)]],
    device uint* next_leaf_c [[buffer(5)]],
    constant OblivSplitParams& sp [[buffer(6)]],
    uint tid [[thread_position_in_threadgroup]])
{
  if (meta->stopped != 0u) return;

  threadgroup float s_ghi[256];
  threadgroup float s_glo[256];
  threadgroup int s_rf[256];
  threadgroup uint s_idx[256];
  threadgroup uint s_val[256];

  dd best_g = {-1e30f, 0.0f};
  int best_rf = 0x7FFFFFFF;
  uint best_i = 0u;
  uint best_v = 0u;

  for (uint i = tid; i < sp.num_active; i += 256u) {
    OblivFeatureBest fb = feat_best[i];
    if (fb.valid == 0u) continue;
    dd g = {fb.gain_hi, fb.gain_lo};
    bool better = (best_v == 0u) ||
                  dd_gt(g, best_g) ||
                  (dd_eq(g, best_g) && fb.real_feat < best_rf);
    if (better) {
      best_g = g;
      best_rf = fb.real_feat;
      best_i = i;
      best_v = 1u;
    }
  }

  s_ghi[tid] = best_g.hi;
  s_glo[tid] = best_g.lo;
  s_rf[tid] = best_rf;
  s_idx[tid] = best_i;
  s_val[tid] = best_v;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint off = 128u; off > 0u; off >>= 1u) {
    if (tid < off) {
      uint o = tid + off;
      if (s_val[o] != 0u) {
        dd ga = {s_ghi[tid], s_glo[tid]};
        dd gb = {s_ghi[o], s_glo[o]};
        bool take = (s_val[tid] == 0u) ||
                    dd_gt(gb, ga) ||
                    (dd_eq(gb, ga) && s_rf[o] < s_rf[tid]);
        if (take) {
          s_ghi[tid] = s_ghi[o];
          s_glo[tid] = s_glo[o];
          s_rf[tid] = s_rf[o];
          s_idx[tid] = s_idx[o];
          s_val[tid] = 1u;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    dd min_g = dd_make(sp.min_gain_to_split);
    dd win_g = {s_ghi[0], s_glo[0]};
    if (s_val[0] == 0u || !dd_gt(win_g, min_g)) {
      meta->stopped = 1u;
    } else {
      level_splits[sp.depth] = feat_best[s_idx[0]];
      meta->actual_depth = sp.depth + 1u;
    }
  }
  threadgroup_barrier(mem_flags::mem_device);

  if (meta->stopped == 0u) {
    const uint next_L = sp.num_level_leaves * 2u;
    for (uint u = tid; u < next_L; u += 256u) {
      next_leaf_qg[u] = 0;
      next_leaf_qh[u] = 0;
      next_leaf_c[u] = 0u;
    }
  }
}

// ============================================================================
// 6A. Update leaf_ids[i] and accumulate next-level exact leaf sums (i32)
// ============================================================================
kernel void obliv_update_leaf_and_sums_i32(
    device const uchar* tiled_bins [[buffer(0)]],
    device const uchar* col_bins [[buffer(1)]],
    device const int2* gh_buf [[buffer(2)]],
    device const uint* packed_gh [[buffer(3)]],
    device const int* indices [[buffer(4)]],
    device const OblivFeatMeta* feat_metas [[buffer(5)]],
    device const OblivFeatureBest* level_splits [[buffer(6)]],
    device const uint* cat_bitset [[buffer(7)]],
    device ushort* leaf_ids [[buffer(8)]],
    device atomic_int* next_leaf_qg [[buffer(9)]],
    device atomic_int* next_leaf_qh [[buffer(10)]],
    device atomic_uint* next_leaf_c [[buffer(11)]],
    device const OblivWholeMeta* meta [[buffer(12)]],
    constant OblivUpdateParams& p [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint num_tgs [[threadgroups_per_grid]])
{
  if (p.check_stopped != 0u && meta->stopped != 0u) return;

  const OblivFeatureBest sp = level_splits[p.depth];
  const OblivFeatMeta fm = feat_metas[sp.gpu_feat];
  const uint next_L = p.next_num_leaves;
  const bool use_smem = (next_L <= 1024u);

  threadgroup atomic_int tg_qg[1024];
  threadgroup atomic_int tg_qh[1024];
  threadgroup atomic_uint tg_c[1024];

  if (use_smem) {
    for (uint s = tid; s < next_L; s += tg_size) {
      atomic_store_explicit(&tg_qg[s], 0, memory_order_relaxed);
      atomic_store_explicit(&tg_qh[s], 0, memory_order_relaxed);
      atomic_store_explicit(&tg_c[s], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const bool has_bag = (p.has_bag != 0u);
  const bool gh_by_pos = (p.gh_by_pos != 0u);
  const bool use_p16 = (p.use_packed16 != 0u);
  const bool ch = (p.const_hess != 0u);
  const bool is_cat = (p.cat_bitset_len != 0u);
  const bool def_left = (sp.default_left != 0u);
  const uint f = sp.gpu_feat;
  const uint sfg = f >> 3;
  const uint sdf = f & 7u;
  device const uchar* fcol = (p.use_col_bins != 0u) ? (col_bins + (ulong)f * p.n_pad) : nullptr;

  const uint stride = num_tgs * tg_size;
  for (uint i = tgid * tg_size + tid; i < p.n_used; i += stride) {
    uint row = has_bag ? (uint)indices[i] : i;
    uint bin = (p.use_col_bins != 0u)
                   ? (uint)fcol[row]
                   : (uint)tiled_bins[((ulong)sfg * p.n_pad + row) * 8ul + sdf];
    bool go_left;
    if (is_cat) {
      uint w_idx = bin >> 5;
      go_left = (w_idx < p.cat_bitset_len) && (((cat_bitset[w_idx] >> (bin & 31u)) & 1u) != 0u);
    } else if (fm.missing_type == 1u && bin == fm.default_bin) {
      go_left = def_left;
    } else if (fm.missing_type == 2u && bin == (fm.num_bin - 1u)) {
      go_left = def_left;
    } else {
      go_left = (bin <= sp.threshold);
    }
    ushort new_leaf = (ushort)((leaf_ids[i] << 1) | (go_left ? 0u : 1u));
    leaf_ids[i] = new_leaf;

    int g = 0, h = 1;
    load_gh_row(gh_buf, packed_gh, i, row, gh_by_pos, use_p16, ch, g, h);
    if (use_smem) {
      atomic_fetch_add_explicit(&tg_qg[new_leaf], g, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_qh[new_leaf], h, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_c[new_leaf], 1u, memory_order_relaxed);
    } else {
      atomic_fetch_add_explicit(&next_leaf_qg[new_leaf], g, memory_order_relaxed);
      atomic_fetch_add_explicit(&next_leaf_qh[new_leaf], h, memory_order_relaxed);
      atomic_fetch_add_explicit(&next_leaf_c[new_leaf], 1u, memory_order_relaxed);
    }
  }

  if (use_smem) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tid; s < next_L; s += tg_size) {
      uint c = atomic_load_explicit(&tg_c[s], memory_order_relaxed);
      if (c != 0u) {
        int g = atomic_load_explicit(&tg_qg[s], memory_order_relaxed);
        int h = atomic_load_explicit(&tg_qh[s], memory_order_relaxed);
        atomic_fetch_add_explicit(&next_leaf_qg[s], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&next_leaf_qh[s], h, memory_order_relaxed);
        atomic_fetch_add_explicit(&next_leaf_c[s], c, memory_order_relaxed);
      }
    }
  }
}

// ============================================================================
// 6B. Update leaf_ids[i] and accumulate next-level exact leaf sums (i64)
// ============================================================================
kernel void obliv_update_leaf_and_sums_i64(
    device const uchar* tiled_bins [[buffer(0)]],
    device const uchar* col_bins [[buffer(1)]],
    device const int2* gh_buf [[buffer(2)]],
    device const int* indices [[buffer(3)]],
    device const OblivFeatMeta* feat_metas [[buffer(4)]],
    device const OblivFeatureBest* level_splits [[buffer(5)]],
    device const uint* cat_bitset [[buffer(6)]],
    device ushort* leaf_ids [[buffer(7)]],
    device atomic_uint* next_qg_lo [[buffer(8)]],
    device atomic_uint* next_qg_hi [[buffer(9)]],
    device atomic_uint* next_qh_lo [[buffer(10)]],
    device atomic_uint* next_qh_hi [[buffer(11)]],
    device atomic_uint* next_leaf_c [[buffer(12)]],
    constant OblivUpdateParams& p [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint num_tgs [[threadgroups_per_grid]])
{
  const OblivFeatureBest sp = level_splits[p.depth];
  const OblivFeatMeta fm = feat_metas[sp.gpu_feat];
  const bool has_bag = (p.has_bag != 0u);
  const bool gh_by_pos = (p.gh_by_pos != 0u);
  const bool ch = (p.const_hess != 0u);
  const bool is_cat = (p.cat_bitset_len != 0u);
  const bool def_left = (sp.default_left != 0u);
  const uint f = sp.gpu_feat;
  const uint sfg = f >> 3;
  const uint sdf = f & 7u;
  device const uchar* fcol = (p.use_col_bins != 0u) ? (col_bins + (ulong)f * p.n_pad) : nullptr;

  const uint stride = num_tgs * tg_size;
  for (uint i = tgid * tg_size + tid; i < p.n_used; i += stride) {
    uint row = has_bag ? (uint)indices[i] : i;
    uint bin = (p.use_col_bins != 0u)
                   ? (uint)fcol[row]
                   : (uint)tiled_bins[((ulong)sfg * p.n_pad + row) * 8ul + sdf];
    bool go_left;
    if (is_cat) {
      uint w_idx = bin >> 5;
      go_left = (w_idx < p.cat_bitset_len) && (((cat_bitset[w_idx] >> (bin & 31u)) & 1u) != 0u);
    } else if (fm.missing_type == 1u && bin == fm.default_bin) {
      go_left = def_left;
    } else if (fm.missing_type == 2u && bin == (fm.num_bin - 1u)) {
      go_left = def_left;
    } else {
      go_left = (bin <= sp.threshold);
    }
    ushort new_leaf = (ushort)((leaf_ids[i] << 1) | (go_left ? 0u : 1u));
    leaf_ids[i] = new_leaf;

    uint gh_idx = gh_by_pos ? i : row;
    int2 gh = gh_buf[gh_idx];
    atomic_add_i64_dev(next_qg_lo, next_qg_hi, new_leaf, gh.x);
    atomic_add_i64_dev(next_qh_lo, next_qh_hi, new_leaf, ch ? 1 : gh.y);
    atomic_fetch_add_explicit(&next_leaf_c[new_leaf], 1u, memory_order_relaxed);
  }
}

// ============================================================================
// 7. Finalize next-level leaf outputs/gains & snapshot all_level sums
// ============================================================================
kernel void obliv_finalize_level_leaves(
    device const OblivLeafStat* cur_leaves [[buffer(0)]],
    device const int* next_leaf_qg [[buffer(1)]],
    device const int* next_leaf_qh [[buffer(2)]],
    device const uint* next_leaf_c [[buffer(3)]],
    device OblivLeafStat* next_leaves [[buffer(4)]],
    device long* all_level_qg [[buffer(5)]],
    device long* all_level_qh [[buffer(6)]],
    device uint* all_level_c [[buffer(7)]],
    device OblivWholeMeta* meta [[buffer(8)]],
    constant OblivSplitParams& sp [[buffer(9)]],
    uint tid [[thread_position_in_threadgroup]])
{
  if (meta->stopped != 0u) return;

  const uint next_L = sp.num_level_leaves * 2u;
  const uint level_off = (1u << (sp.depth + 1u)) - 2u;
  const dd inv_g = {sp.inv_scale_g_hi, sp.inv_scale_g_lo};
  const dd inv_h = {sp.inv_scale_h_hi, sp.inv_scale_h_lo};

  uint local_split_ok = 0u;
  for (uint u = tid; u < next_L; u += 256u) {
    const OblivLeafStat par = cur_leaves[u >> 1];
    const dd pout = {par.out_hi, par.out_lo};
    const long qg = (long)next_leaf_qg[u];
    const long qh = (long)next_leaf_qh[u];
    const uint c = next_leaf_c[u];
    const dd sg = dd_mul(dd_from_long(qg), inv_g);
    const dd sh = dd_mul(dd_from_long(qh), inv_h);
    const dd out = dd_obliv_leaf_output(sg, sh, c, pout,
                                        sp.lambda_l1, sp.lambda_l2, sp.max_delta_step, sp.path_smooth);
    const dd gain = dd_obliv_leaf_gain(sg, sh, c, pout,
                                       sp.lambda_l1, sp.lambda_l2, sp.max_delta_step, sp.path_smooth);
    OblivLeafStat st;
    st.qg = qg;
    st.qh = qh;
    st.out_hi = out.hi;
    st.out_lo = out.lo;
    st.gain_hi = gain.hi;
    st.gain_lo = gain.lo;
    st.count = c;
    st.pad0 = 0u;
    st.pad1 = 0u;
    st.pad2 = 0u;
    next_leaves[u] = st;

    all_level_qg[level_off + u] = qg;
    all_level_qh[level_off + u] = qh;
    all_level_c[level_off + u] = c;

    if (c >= 2u * sp.min_data_in_leaf) {
      local_split_ok = 1u;
    }
  }

  threadgroup uint s_ok[256];
  s_ok[tid] = local_split_ok;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint off = 128u; off > 0u; off >>= 1u) {
    if (tid < off) {
      s_ok[tid] |= s_ok[tid + off];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u && (sp.depth + 1u) < sp.target_depth && s_ok[0] == 0u) {
    meta->stopped = 1u;
  }
}

// ============================================================================
// 8. High-Speed Ping-Pong Prefix-Subtraction & Interleaved int2 Kernels (Path 1)
// ============================================================================
kernel void obliv_zero_gh_i32(
    device uint4* hist_gh [[buffer(0)]],
    device uint4* hist_c [[buffer(1)]],
    device const OblivWholeMeta* meta [[buffer(2)]],
    constant OblivZeroParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]],
    uint gsize [[threads_per_grid]])
{
  if (p.check_stopped != 0u && meta->stopped != 0u) return;
  const uint4 z = uint4(0u);
  for (uint i = gid; i < p.num_vec4; i += gsize) {
    hist_gh[i] = z;
  }
  if (p.zero_c != 0u) {
    for (uint i = gid; i < p.pad0; i += gsize) {
      hist_c[i] = z;
    }
  }
}

kernel void obliv_build_even_smem_gh_ch(
    device const uchar* tiled_bins [[buffer(0)]],
    device const uchar* col_bins [[buffer(1)]],
    device const int2* gh_buf [[buffer(2)]],
    device const uint* packed_gh [[buffer(3)]],
    device const int* indices [[buffer(4)]],
    device const ushort* leaf_ids [[buffer(5)]],
    device const uint* active_feats [[buffer(6)]],
    device atomic_int* hist_even_gh [[buffer(7)]],
    device const OblivWholeMeta* meta [[buffer(8)]],
    constant OblivHistParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  if (p.check_stopped != 0u && meta->stopped != 0u) return;

  threadgroup atomic_int tg_g[2048];
  threadgroup atomic_int tg_h[2048];

  const uint L_build = p.num_level_leaves;
  const uint F_tile = p.feat_tile;
  const uint B = p.blocks_per_tile;
  const uint ft = tgid / B;
  const uint blk = tgid % B;
  const uint a0 = ft * F_tile;
  if (a0 >= p.num_active) return;
  const uint nfeat = min(F_tile, p.num_active - a0);
  const uint active_slots = nfeat * L_build * 256u;

  for (uint k = tid; k < active_slots; k += tg_size) {
    atomic_store_explicit(&tg_g[k], 0, memory_order_relaxed);
    atomic_store_explicit(&tg_h[k], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint feats[8];
  for (uint df = 0u; df < nfeat; ++df) {
    feats[df] = active_feats[a0 + df];
  }

  const uint start = (uint)(((ulong)blk * p.n_used) / B);
  const uint end = (uint)(((ulong)(blk + 1u) * p.n_used) / B);
  const bool has_bag = (p.has_bag != 0u);
  const bool gh_by_pos = (p.gh_by_pos != 0u);
  const bool use_p16 = (p.use_packed16 != 0u);
  const bool only_even = (p.depth > 0u);

  if (L_build == 1u && p.contiguous_feats != 0u && F_tile == 8u) {
    device const ulong* tile_fg = ((device const ulong*)tiled_bins) + (ulong)ft * p.n_pad;
    for (uint i = start + tid; i < end; i += tg_size) {
      if (only_even && ((leaf_ids[i] & 1u) != 0u)) continue;
      uint row = has_bag ? (uint)indices[i] : i;
      int g = 0, h = 1;
      load_gh_row(gh_buf, packed_gh, i, row, gh_by_pos, use_p16, true, g, h);
      ulong b8 = tile_fg[row];
      if (nfeat == 8u) {
        uint s0 = (uint)(b8 & 0xFFUL);
        uint s1 = 256u + (uint)((b8 >> 8) & 0xFFUL);
        uint s2 = 512u + (uint)((b8 >> 16) & 0xFFUL);
        uint s3 = 768u + (uint)((b8 >> 24) & 0xFFUL);
        uint s4 = 1024u + (uint)((b8 >> 32) & 0xFFUL);
        uint s5 = 1280u + (uint)((b8 >> 40) & 0xFFUL);
        uint s6 = 1536u + (uint)((b8 >> 48) & 0xFFUL);
        uint s7 = 1792u + (uint)(b8 >> 56);
        atomic_fetch_add_explicit(&tg_g[s0], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s0], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_g[s1], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s1], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_g[s2], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s2], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_g[s3], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s3], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_g[s4], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s4], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_g[s5], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s5], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_g[s6], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s6], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_g[s7], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s7], 1, memory_order_relaxed);
      } else {
        for (uint df = 0u; df < nfeat; ++df) {
          uint s = df * 256u + (uint)((b8 >> (df * 8u)) & 0xFFUL);
          atomic_fetch_add_explicit(&tg_g[s], g, memory_order_relaxed);
          atomic_fetch_add_explicit(&tg_h[s], 1, memory_order_relaxed);
        }
      }
    }
  } else if (p.use_col_bins != 0u) {
    for (uint i = start + tid; i < end; i += tg_size) {
      uint hleaf = 0u;
      if (only_even) {
        uint lid = (uint)leaf_ids[i];
        if ((lid & 1u) != 0u) continue;
        hleaf = lid >> 1;
      }
      uint row = has_bag ? (uint)indices[i] : i;
      int g = 0, h = 1;
      load_gh_row(gh_buf, packed_gh, i, row, gh_by_pos, use_p16, true, g, h);
      uint l_off = hleaf * 256u;
      for (uint df = 0u; df < nfeat; ++df) {
        uint bin = (uint)col_bins[(ulong)feats[df] * p.n_pad + row];
        uint s = (df * L_build) * 256u + l_off + bin;
        atomic_fetch_add_explicit(&tg_g[s], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s], 1, memory_order_relaxed);
      }
    }
  } else {
    for (uint i = start + tid; i < end; i += tg_size) {
      uint hleaf = 0u;
      if (only_even) {
        uint lid = (uint)leaf_ids[i];
        if ((lid & 1u) != 0u) continue;
        hleaf = lid >> 1;
      }
      uint row = has_bag ? (uint)indices[i] : i;
      int g = 0, h = 1;
      load_gh_row(gh_buf, packed_gh, i, row, gh_by_pos, use_p16, true, g, h);
      uint l_off = hleaf * 256u;
      for (uint df = 0u; df < nfeat; ++df) {
        uint f = feats[df];
        uint bin = (uint)tiled_bins[((ulong)(f >> 3) * p.n_pad + row) * 8ul + (f & 7u)];
        uint s = (df * L_build) * 256u + l_off + bin;
        atomic_fetch_add_explicit(&tg_g[s], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s], 1, memory_order_relaxed);
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint feat_stride = L_build * 256u;
  device int2* raw_gh = (device int2*)hist_even_gh;
  for (uint k = tid; k < active_slots; k += tg_size) {
    int vh = atomic_load_explicit(&tg_h[k], memory_order_relaxed);
    uint df = k / feat_stride;
    uint rem = k - df * feat_stride;
    ulong gslot = (ulong)(a0 + df) * (ulong)feat_stride + (ulong)rem;
    if (B == 1u) {
      int vg = atomic_load_explicit(&tg_g[k], memory_order_relaxed);
      raw_gh[gslot] = int2(vg, vh);
    } else if (vh != 0) {
      int vg = atomic_load_explicit(&tg_g[k], memory_order_relaxed);
      atomic_fetch_add_explicit(&hist_even_gh[gslot * 2ul], vg, memory_order_relaxed);
      atomic_fetch_add_explicit(&hist_even_gh[gslot * 2ul + 1ul], vh, memory_order_relaxed);
    }
  }
}

// 32 KB threadgroup-memory kernel for d = 5 (L_build = 16 even leaves, const_hess, 0 global atomics in scan!)
kernel void obliv_build_even_smem16_gh_ch(
    device const uchar* tiled_bins [[buffer(0)]],
    device const uchar* col_bins [[buffer(1)]],
    device const int2* gh_buf [[buffer(2)]],
    device const uint* packed_gh [[buffer(3)]],
    device const int* indices [[buffer(4)]],
    device const ushort* leaf_ids [[buffer(5)]],
    device const uint* active_feats [[buffer(6)]],
    device atomic_int* hist_even_gh [[buffer(7)]],
    device const OblivWholeMeta* meta [[buffer(8)]],
    constant OblivHistParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  if (p.check_stopped != 0u && meta->stopped != 0u) return;

  threadgroup atomic_int tg_g[4096];
  threadgroup atomic_int tg_h[4096];

  const uint B = p.blocks_per_tile;
  const uint a0 = tgid / B;
  const uint blk = tgid % B;
  if (a0 >= p.num_active) return;

  for (uint k = tid; k < 4096u; k += tg_size) {
    atomic_store_explicit(&tg_g[k], 0, memory_order_relaxed);
    atomic_store_explicit(&tg_h[k], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint feat = active_feats[a0];
  const uint start = (uint)(((ulong)blk * p.n_used) / B);
  const uint end = (uint)(((ulong)(blk + 1u) * p.n_used) / B);
  const bool has_bag = (p.has_bag != 0u);
  const bool gh_by_pos = (p.gh_by_pos != 0u);
  const bool use_p16 = (p.use_packed16 != 0u);

  if (p.use_col_bins != 0u) {
    device const uchar* fcol = col_bins + (ulong)feat * p.n_pad;
    for (uint i = start + tid; i < end; i += tg_size) {
      uint lid = (uint)leaf_ids[i];
      if ((lid & 1u) != 0u) continue;
      uint row = has_bag ? (uint)indices[i] : i;
      int g = 0, h = 1;
      load_gh_row(gh_buf, packed_gh, i, row, gh_by_pos, use_p16, true, g, h);
      uint s = ((lid >> 1) << 8) | (uint)fcol[row];
      atomic_fetch_add_explicit(&tg_g[s], g, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[s], 1, memory_order_relaxed);
    }
  } else {
    const uint sfg = feat >> 3;
    const uint sdf = feat & 7u;
    for (uint i = start + tid; i < end; i += tg_size) {
      uint lid = (uint)leaf_ids[i];
      if ((lid & 1u) != 0u) continue;
      uint row = has_bag ? (uint)indices[i] : i;
      int g = 0, h = 1;
      load_gh_row(gh_buf, packed_gh, i, row, gh_by_pos, use_p16, true, g, h);
      uint bin = (uint)tiled_bins[((ulong)sfg * p.n_pad + row) * 8ul + sdf];
      uint s = ((lid >> 1) << 8) | bin;
      atomic_fetch_add_explicit(&tg_g[s], g, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[s], 1, memory_order_relaxed);
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong fbase = (ulong)a0 * 4096ul;
  device int2* raw_gh = (device int2*)hist_even_gh;
  for (uint k = tid; k < 4096u; k += tg_size) {
    int vh = atomic_load_explicit(&tg_h[k], memory_order_relaxed);
    ulong gslot = fbase + (ulong)k;
    if (B == 1u) {
      int vg = atomic_load_explicit(&tg_g[k], memory_order_relaxed);
      raw_gh[gslot] = int2(vg, vh);
    } else if (vh != 0) {
      int vg = atomic_load_explicit(&tg_g[k], memory_order_relaxed);
      atomic_fetch_add_explicit(&hist_even_gh[gslot * 2ul], vg, memory_order_relaxed);
      atomic_fetch_add_explicit(&hist_even_gh[gslot * 2ul + 1ul], vh, memory_order_relaxed);
    }
  }
}

kernel void obliv_build_even_smem_gh_vh(
    device const uchar* tiled_bins [[buffer(0)]],
    device const uchar* col_bins [[buffer(1)]],
    device const int2* gh_buf [[buffer(2)]],
    device const uint* packed_gh [[buffer(3)]],
    device const int* indices [[buffer(4)]],
    device const ushort* leaf_ids [[buffer(5)]],
    device const uint* active_feats [[buffer(6)]],
    device atomic_int* hist_even_gh [[buffer(7)]],
    device atomic_uint* hist_even_c [[buffer(8)]],
    device const OblivWholeMeta* meta [[buffer(9)]],
    constant OblivHistParams& p [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  if (p.check_stopped != 0u && meta->stopped != 0u) return;

  threadgroup atomic_int tg_g[2048];
  threadgroup atomic_int tg_h[2048];
  threadgroup atomic_uint tg_c[2048];

  const uint L_build = p.num_level_leaves;
  const uint F_tile = p.feat_tile;
  const uint B = p.blocks_per_tile;
  const uint ft = tgid / B;
  const uint blk = tgid % B;
  const uint a0 = ft * F_tile;
  if (a0 >= p.num_active) return;
  const uint nfeat = min(F_tile, p.num_active - a0);
  const uint active_slots = nfeat * L_build * 256u;

  for (uint k = tid; k < active_slots; k += tg_size) {
    atomic_store_explicit(&tg_g[k], 0, memory_order_relaxed);
    atomic_store_explicit(&tg_h[k], 0, memory_order_relaxed);
    atomic_store_explicit(&tg_c[k], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint feats[8];
  for (uint df = 0u; df < nfeat; ++df) {
    feats[df] = active_feats[a0 + df];
  }

  const uint start = (uint)(((ulong)blk * p.n_used) / B);
  const uint end = (uint)(((ulong)(blk + 1u) * p.n_used) / B);
  const bool has_bag = (p.has_bag != 0u);
  const bool gh_by_pos = (p.gh_by_pos != 0u);
  const bool use_p16 = (p.use_packed16 != 0u);
  const bool only_even = (p.depth > 0u);

  if (L_build == 1u && p.contiguous_feats != 0u && F_tile == 8u) {
    device const ulong* tile_fg = ((device const ulong*)tiled_bins) + (ulong)ft * p.n_pad;
    for (uint i = start + tid; i < end; i += tg_size) {
      if (only_even && ((leaf_ids[i] & 1u) != 0u)) continue;
      uint row = has_bag ? (uint)indices[i] : i;
      int g = 0, h = 0;
      load_gh_row(gh_buf, packed_gh, i, row, gh_by_pos, use_p16, false, g, h);
      ulong b8 = tile_fg[row];
      for (uint df = 0u; df < nfeat; ++df) {
        uint s = df * 256u + (uint)((b8 >> (df * 8u)) & 0xFFUL);
        atomic_fetch_add_explicit(&tg_g[s], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s], h, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_c[s], 1u, memory_order_relaxed);
      }
    }
  } else if (p.use_col_bins != 0u) {
    for (uint i = start + tid; i < end; i += tg_size) {
      uint hleaf = 0u;
      if (only_even) {
        uint lid = (uint)leaf_ids[i];
        if ((lid & 1u) != 0u) continue;
        hleaf = lid >> 1;
      }
      uint row = has_bag ? (uint)indices[i] : i;
      int g = 0, h = 0;
      load_gh_row(gh_buf, packed_gh, i, row, gh_by_pos, use_p16, false, g, h);
      uint l_off = hleaf * 256u;
      for (uint df = 0u; df < nfeat; ++df) {
        uint bin = (uint)col_bins[(ulong)feats[df] * p.n_pad + row];
        uint s = (df * L_build) * 256u + l_off + bin;
        atomic_fetch_add_explicit(&tg_g[s], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s], h, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_c[s], 1u, memory_order_relaxed);
      }
    }
  } else {
    for (uint i = start + tid; i < end; i += tg_size) {
      uint hleaf = 0u;
      if (only_even) {
        uint lid = (uint)leaf_ids[i];
        if ((lid & 1u) != 0u) continue;
        hleaf = lid >> 1;
      }
      uint row = has_bag ? (uint)indices[i] : i;
      int g = 0, h = 0;
      load_gh_row(gh_buf, packed_gh, i, row, gh_by_pos, use_p16, false, g, h);
      uint l_off = hleaf * 256u;
      for (uint df = 0u; df < nfeat; ++df) {
        uint f = feats[df];
        uint bin = (uint)tiled_bins[((ulong)(f >> 3) * p.n_pad + row) * 8ul + (f & 7u)];
        uint s = (df * L_build) * 256u + l_off + bin;
        atomic_fetch_add_explicit(&tg_g[s], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[s], h, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_c[s], 1u, memory_order_relaxed);
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint feat_stride = L_build * 256u;
  device int2* raw_gh = (device int2*)hist_even_gh;
  device uint* raw_c = (device uint*)hist_even_c;
  for (uint k = tid; k < active_slots; k += tg_size) {
    uint vc = atomic_load_explicit(&tg_c[k], memory_order_relaxed);
    uint df = k / feat_stride;
    uint rem = k - df * feat_stride;
    ulong gslot = (ulong)(a0 + df) * (ulong)feat_stride + (ulong)rem;
    if (B == 1u) {
      int vg = atomic_load_explicit(&tg_g[k], memory_order_relaxed);
      int vh = atomic_load_explicit(&tg_h[k], memory_order_relaxed);
      raw_gh[gslot] = int2(vg, vh);
      raw_c[gslot] = vc;
    } else if (vc != 0u) {
      int vg = atomic_load_explicit(&tg_g[k], memory_order_relaxed);
      int vh = atomic_load_explicit(&tg_h[k], memory_order_relaxed);
      atomic_fetch_add_explicit(&hist_even_gh[gslot * 2ul], vg, memory_order_relaxed);
      atomic_fetch_add_explicit(&hist_even_gh[gslot * 2ul + 1ul], vh, memory_order_relaxed);
      atomic_fetch_add_explicit(&hist_even_c[gslot], vc, memory_order_relaxed);
    }
  }
}

kernel void obliv_build_even_global_gh(
    device const uchar* tiled_bins [[buffer(0)]],
    device const uchar* col_bins [[buffer(1)]],
    device const int2* gh_buf [[buffer(2)]],
    device const uint* packed_gh [[buffer(3)]],
    device const int* indices [[buffer(4)]],
    device const ushort* leaf_ids [[buffer(5)]],
    device const uint* active_feats [[buffer(6)]],
    device atomic_int* hist_even_gh [[buffer(7)]],
    device atomic_uint* hist_even_c [[buffer(8)]],
    device const OblivWholeMeta* meta [[buffer(9)]],
    constant OblivHistParams& p [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  if (p.check_stopped != 0u && meta->stopped != 0u) return;

  const uint L_build = p.num_level_leaves;
  const uint B = p.blocks_per_tile;
  const uint ft = tgid / B;
  const uint blk = tgid % B;
  const uint a0 = ft * 8u;
  if (a0 >= p.num_active) return;
  const uint nfeat = min(8u, p.num_active - a0);

  uint feats[8];
  for (uint df = 0u; df < nfeat; ++df) {
    feats[df] = active_feats[a0 + df];
  }

  const uint start = (uint)(((ulong)blk * p.n_used) / B);
  const uint end = (uint)(((ulong)(blk + 1u) * p.n_used) / B);
  const bool has_bag = (p.has_bag != 0u);
  const bool gh_by_pos = (p.gh_by_pos != 0u);
  const bool use_p16 = (p.use_packed16 != 0u);
  const bool ch = (p.const_hess != 0u);
  const ulong feat_stride = (ulong)L_build * 256ul;

  if (p.contiguous_feats != 0u) {
    device const ulong* tile_fg = ((device const ulong*)tiled_bins) + (ulong)ft * p.n_pad;
    for (uint i = start + tid; i < end; i += tg_size) {
      uint lid = (uint)leaf_ids[i];
      if ((lid & 1u) != 0u) continue;
      uint row = has_bag ? (uint)indices[i] : i;
      ulong l_off = (ulong)(lid >> 1) * 256ul;
      int g = 0, h = 1;
      load_gh_row(gh_buf, packed_gh, i, row, gh_by_pos, use_p16, ch, g, h);
      ulong b8 = tile_fg[row];
      ulong fbase = (ulong)a0 * feat_stride + l_off;
      for (uint df = 0u; df < nfeat; ++df) {
        ulong gslot = fbase + (ulong)df * feat_stride + ((b8 >> (df * 8u)) & 0xFFUL);
        atomic_fetch_add_explicit(&hist_even_gh[gslot * 2ul], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist_even_gh[gslot * 2ul + 1ul], h, memory_order_relaxed);
        if (!ch) {
          atomic_fetch_add_explicit(&hist_even_c[gslot], 1u, memory_order_relaxed);
        }
      }
    }
  } else if (p.use_col_bins != 0u) {
    for (uint i = start + tid; i < end; i += tg_size) {
      uint lid = (uint)leaf_ids[i];
      if ((lid & 1u) != 0u) continue;
      uint row = has_bag ? (uint)indices[i] : i;
      ulong l_off = (ulong)(lid >> 1) * 256ul;
      int g = 0, h = 1;
      load_gh_row(gh_buf, packed_gh, i, row, gh_by_pos, use_p16, ch, g, h);
      ulong fbase = (ulong)a0 * feat_stride + l_off;
      for (uint df = 0u; df < nfeat; ++df) {
        ulong bin = (ulong)col_bins[(ulong)feats[df] * p.n_pad + row];
        ulong gslot = fbase + (ulong)df * feat_stride + bin;
        atomic_fetch_add_explicit(&hist_even_gh[gslot * 2ul], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist_even_gh[gslot * 2ul + 1ul], h, memory_order_relaxed);
        if (!ch) {
          atomic_fetch_add_explicit(&hist_even_c[gslot], 1u, memory_order_relaxed);
        }
      }
    }
  } else {
    for (uint i = start + tid; i < end; i += tg_size) {
      uint lid = (uint)leaf_ids[i];
      if ((lid & 1u) != 0u) continue;
      uint row = has_bag ? (uint)indices[i] : i;
      ulong l_off = (ulong)(lid >> 1) * 256ul;
      int g = 0, h = 1;
      load_gh_row(gh_buf, packed_gh, i, row, gh_by_pos, use_p16, ch, g, h);
      ulong fbase = (ulong)a0 * feat_stride + l_off;
      for (uint df = 0u; df < nfeat; ++df) {
        uint f = feats[df];
        ulong bin = (ulong)tiled_bins[((ulong)(f >> 3) * p.n_pad + row) * 8ul + (f & 7u)];
        ulong gslot = fbase + (ulong)df * feat_stride + bin;
        atomic_fetch_add_explicit(&hist_even_gh[gslot * 2ul], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist_even_gh[gslot * 2ul + 1ul], h, memory_order_relaxed);
        if (!ch) {
          atomic_fetch_add_explicit(&hist_even_c[gslot], 1u, memory_order_relaxed);
        }
      }
    }
  }
}

kernel void obliv_find_best_num_pingpong_gh(
    device const OblivFeatMeta* feat_metas [[buffer(0)]],
    device const uint* active_feats [[buffer(1)]],
    device const int2* hist_even_gh [[buffer(2)]],
    device const uint* hist_even_c [[buffer(3)]],
    device const int2* hist_prev_gh [[buffer(4)]],
    device const uint* hist_prev_c [[buffer(5)]],
    device int2* hist_cur_gh [[buffer(6)]],
    device uint* hist_cur_c [[buffer(7)]],
    device const OblivLeafStat* cur_leaves [[buffer(8)]],
    device OblivFeatureBest* out_best [[buffer(9)]],
    device const OblivWholeMeta* meta [[buffer(10)]],
    constant OblivSplitParams& sp [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  if (sp.check_stopped != 0u && meta->stopped != 0u) return;
  if (tgid >= sp.num_active) return;

  const uint gpu_feat = active_feats[tgid];
  const OblivFeatMeta fm = feat_metas[gpu_feat];
  const int num_bin = (int)fm.num_bin;

  if (fm.is_categorical != 0u || num_bin <= 1) {
    if (tid == 0u) {
      OblivFeatureBest empty;
      empty.gain_hi = -1e30f;
      empty.gain_lo = 0.0f;
      empty.threshold = 0u;
      empty.default_left = 1u;
      empty.valid = 0u;
      empty.gpu_feat = gpu_feat;
      empty.inner_feat = fm.inner_feat;
      empty.real_feat = fm.real_feat;
      out_best[tgid] = empty;
    }
    return;
  }

  const uint L = sp.num_level_leaves;
  const bool ch = (sp.const_hess != 0u);
  const ulong cur_feat_base = (ulong)tgid * (ulong)L * 256ul;
  const uint sg = tid >> 5;
  const uint lane = tid & 31u;
  const uint num_chunks = (fm.num_bin + 31u) >> 5;

  // Phase 1: Fused coalesced simdgroup prefix scan + exact integer parent-child subtraction!
  if (sp.depth == 0u) {
    if (sg == 0u) {
      const ulong even_base = (ulong)tgid * 256ul;
      int carry_g = 0;
      int carry_h = 0;
      uint carry_c = 0u;
      for (uint chunk = 0u; chunk < num_chunks; ++chunk) {
        uint b = (chunk << 5) + lane;
        bool in_r = (b < fm.num_bin);
        int2 v = in_r ? hist_even_gh[even_base + b] : int2(0, 0);
        uint vc = in_r ? (ch ? (uint)v.y : hist_even_c[even_base + b]) : 0u;
        int pg = simd_prefix_inclusive_sum(v.x) + carry_g;
        int ph = simd_prefix_inclusive_sum(v.y) + carry_h;
        uint pc = ch ? (uint)ph : (simd_prefix_inclusive_sum(vc) + carry_c);
        if (in_r) {
          hist_cur_gh[cur_feat_base + b] = int2(pg, ph);
          if (!ch) hist_cur_c[cur_feat_base + b] = pc;
        }
        carry_g = simd_shuffle(pg, 31u);
        carry_h = simd_shuffle(ph, 31u);
        carry_c = simd_shuffle(pc, 31u);
      }
    }
  } else {
    const uint L_half = L >> 1;
    const ulong half_feat_base = (ulong)tgid * (ulong)L_half * 256ul;
    for (uint u = sg; u < L_half; u += 8u) {
      const ulong src_base = half_feat_base + (ulong)u * 256ul;
      const ulong dst_e = cur_feat_base + (ulong)(2u * u) * 256ul;
      const ulong dst_o = cur_feat_base + (ulong)(2u * u + 1u) * 256ul;
      int carry_g = 0;
      int carry_h = 0;
      uint carry_c = 0u;
      for (uint chunk = 0u; chunk < num_chunks; ++chunk) {
        uint b = (chunk << 5) + lane;
        bool in_r = (b < fm.num_bin);
        int2 ev = in_r ? hist_even_gh[src_base + b] : int2(0, 0);
        uint ec = in_r ? (ch ? (uint)ev.y : hist_even_c[src_base + b]) : 0u;
        int pg = simd_prefix_inclusive_sum(ev.x) + carry_g;
        int ph = simd_prefix_inclusive_sum(ev.y) + carry_h;
        uint pc = ch ? (uint)ph : (simd_prefix_inclusive_sum(ec) + carry_c);
        if (in_r) {
          int2 par = hist_prev_gh[src_base + b];
          int2 pe = int2(pg, ph);
          hist_cur_gh[dst_e + b] = pe;
          hist_cur_gh[dst_o + b] = par - pe;
          if (!ch) {
            uint par_c = hist_prev_c[src_base + b];
            hist_cur_c[dst_e + b] = pc;
            hist_cur_c[dst_o + b] = par_c - pc;
          }
        }
        carry_g = simd_shuffle(pg, 31u);
        carry_h = simd_shuffle(ph, 31u);
        carry_c = simd_shuffle(pc, 31u);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_device);

  // Phase 2: Coalesced threshold evaluation across all L leaves (single int2 load per leaf).
  const bool is_zero_missing = (fm.missing_type == 1u);
  const bool is_nan_missing = (fm.missing_type == 2u);
  const int max_thr_def_right = num_bin - 2;
  const int max_thr_def_left = is_nan_missing ? (num_bin - 3) : (num_bin - 2);
  const int num_dirs = (is_zero_missing || is_nan_missing) ? 2 : 1;

  int forced_thr = -1;
  if (sp.extra_trees != 0u && max_thr_def_right >= 0) {
    ulong tree_idx = ((ulong)sp.tree_idx_hi << 32) | (ulong)sp.tree_idx_lo;
    ulong h = obliv_splitmix64(
        ((ulong)sp.extra_seed << 32) ^
        (tree_idx * 0x9e3779b97f4a7c15ul) ^
        ((ulong)sp.depth << 20) ^
        (ulong)(uint)fm.real_feat);
    forced_thr = (int)(h % (ulong)(max_thr_def_right + 1));
  }

  const dd inv_g = {sp.inv_scale_g_hi, sp.inv_scale_g_lo};
  const dd inv_h = {sp.inv_scale_h_hi, sp.inv_scale_h_lo};
  const dd min_sh_dd = dd_make(sp.min_sum_hess);
  const dd min_gain_dd = dd_make(sp.min_gain_to_split);
  const int thr = (int)tid;

  dd t_best_gain = {-1e30f, 0.0f};
  uint t_best_thr = 0u;
  uint t_best_dir = 2u;
  uint t_best_valid = 0u;

  for (int dir = 0; dir < num_dirs; ++dir) {
    const bool def_left = (num_dirs == 1) ? true : (dir == 0);
    const int max_thr = def_left ? max_thr_def_left : max_thr_def_right;
    if (thr <= max_thr && (forced_thr < 0 || thr == forced_thr)) {
      if (!(is_zero_missing && (uint)thr == fm.default_bin && !(def_left && fm.default_bin == 0u))) {
        dd total_gain = {0.0f, 0.0f};
        uint valid_flags = 0u;
        for (uint u = 0u; u < L; ++u) {
          const OblivLeafStat ls = cur_leaves[u];
          if (ls.count == 0u) continue;
          const ulong u_base = cur_feat_base + (ulong)u * 256ul;
          int2 lgh = hist_cur_gh[u_base + (uint)thr];
          long lq_g = (long)lgh.x;
          long lq_h = (long)lgh.y;
          uint lc = ch ? (uint)lgh.y : hist_cur_c[u_base + (uint)thr];
          if (is_nan_missing && def_left) {
            const uint m = fm.num_bin - 1u;
            int2 mv = hist_cur_gh[u_base + m] - hist_cur_gh[u_base + m - 1u];
            lq_g += (long)mv.x;
            lq_h += (long)mv.y;
            lc += ch ? (uint)mv.y : (hist_cur_c[u_base + m] - hist_cur_c[u_base + m - 1u]);
          } else if (is_zero_missing && fm.default_bin < fm.num_bin) {
            const uint m = fm.default_bin;
            if ((def_left && (uint)thr < m) || (!def_left && (uint)thr >= m)) {
              int2 mv = hist_cur_gh[u_base + m] - ((m > 0u) ? hist_cur_gh[u_base + m - 1u] : int2(0, 0));
              uint mc = ch ? (uint)mv.y
                           : (hist_cur_c[u_base + m] - ((m > 0u) ? hist_cur_c[u_base + m - 1u] : 0u));
              if (def_left) {
                lq_g += (long)mv.x; lq_h += (long)mv.y; lc += mc;
              } else {
                lq_g -= (long)mv.x; lq_h -= (long)mv.y; lc -= mc;
              }
            }
          }
          const uint rc = ls.count - lc;
          if (lc == 0u || rc == 0u) continue;
          const dd lh_dd = dd_mul(dd_from_long(lq_h), inv_h);
          const dd rh_dd = dd_mul(dd_from_long(ls.qh - lq_h), inv_h);
          if (lc < sp.min_data_in_leaf || rc < sp.min_data_in_leaf ||
              dd_lt(lh_dd, min_sh_dd) || dd_lt(rh_dd, min_sh_dd)) {
            valid_flags |= 2u;
            break;
          }
          const dd lg_dd = dd_mul(dd_from_long(lq_g), inv_g);
          const dd rg_dd = dd_mul(dd_from_long(ls.qg - lq_g), inv_g);
          const dd pout = {ls.out_hi, ls.out_lo};
          const dd pgain = {ls.gain_hi, ls.gain_lo};
          const dd lgain = dd_obliv_leaf_gain(lg_dd, lh_dd, lc, pout,
                                              sp.lambda_l1, sp.lambda_l2, sp.max_delta_step, sp.path_smooth);
          const dd rgain = dd_obliv_leaf_gain(rg_dd, rh_dd, rc, pout,
                                              sp.lambda_l1, sp.lambda_l2, sp.max_delta_step, sp.path_smooth);
          const dd delta = dd_sub(dd_add(lgain, rgain), pgain);
          total_gain = dd_add(total_gain, delta);
          valid_flags |= 1u;
        }
        if (valid_flags == 1u && dd_gt(total_gain, min_gain_dd)) {
          const uint cur_dir = (uint)dir;
          const bool better =
              (t_best_valid == 0u) ||
              dd_gt(total_gain, t_best_gain) ||
              (dd_eq(total_gain, t_best_gain) &&
               (cur_dir < t_best_dir || (cur_dir == t_best_dir && (uint)thr < t_best_thr)));
          if (better) {
            t_best_gain = total_gain;
            t_best_thr = (uint)thr;
            t_best_dir = cur_dir;
            t_best_valid = 1u;
          }
        }
      }
    }
  }

  threadgroup float s_ghi[256];
  threadgroup float s_glo[256];
  threadgroup uint s_thr[256];
  threadgroup uint s_dir[256];
  threadgroup uint s_val[256];

  s_ghi[tid] = t_best_gain.hi;
  s_glo[tid] = t_best_gain.lo;
  s_thr[tid] = t_best_thr;
  s_dir[tid] = t_best_dir;
  s_val[tid] = t_best_valid;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint off = 128u; off > 0u; off >>= 1u) {
    if (tid < off) {
      uint o = tid + off;
      if (s_val[o] != 0u) {
        dd ga = {s_ghi[tid], s_glo[tid]};
        dd gb = {s_ghi[o], s_glo[o]};
        bool take = (s_val[tid] == 0u) ||
                    dd_gt(gb, ga) ||
                    (dd_eq(gb, ga) &&
                     (s_dir[o] < s_dir[tid] || (s_dir[o] == s_dir[tid] && s_thr[o] < s_thr[tid])));
        if (take) {
          s_ghi[tid] = s_ghi[o];
          s_glo[tid] = s_glo[o];
          s_thr[tid] = s_thr[o];
          s_dir[tid] = s_dir[o];
          s_val[tid] = 1u;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    OblivFeatureBest res;
    res.gain_hi = (s_val[0] != 0u) ? s_ghi[0] : -1e30f;
    res.gain_lo = (s_val[0] != 0u) ? s_glo[0] : 0.0f;
    res.threshold = (s_val[0] != 0u) ? s_thr[0] : 0u;
    res.default_left = (num_dirs == 1) ? 1u : ((s_dir[0] == 0u) ? 1u : 0u);
    res.valid = s_val[0];
    res.gpu_feat = gpu_feat;
    res.inner_feat = fm.inner_feat;
    res.real_feat = fm.real_feat;
    out_best[tgid] = res;
  }
}
)MSL";

struct OblivHostCandidate {
  int inner_feature = -1;
  int real_feature = -1;
  int gpu_feat = -1;  // >= 0 for GPU feature, -1 for wide feature
  int wide_idx = -1;  // >= 0 for wide feature
  bool is_categorical = false;
  bool use_cat_l2 = false;
  uint32_t threshold = 0;
  bool default_left = true;
  std::vector<uint32_t> cat_bins;
  double total_gain = kMinScore;

  bool BetterThan(const OblivHostCandidate& other) const {
    if (inner_feature < 0) return false;
    if (other.inner_feature < 0) return true;
    if (total_gain != other.total_gain) return total_gain > other.total_gain;
    return real_feature < other.real_feature;
  }
};

void ScoreNumericalFromHostHist(
    int inner_f,
    int real_f,
    int gpu_feat,
    int wide_idx,
    int num_bin,
    MissingType missing_type,
    uint32_t default_bin,
    int num_level_leaves,
    const double* bin_g,
    const double* bin_h,
    const data_size_t* bin_c,
    const std::vector<double>& leaf_g,
    const std::vector<double>& leaf_h,
    const std::vector<data_size_t>& leaf_c,
    const std::vector<double>& leaf_out,
    const std::vector<double>& leaf_gain,
    const Config* config,
    uint64_t tree_idx,
    int depth,
    double feat_pen,
    OblivHostCandidate* best) {
  if (num_bin <= 1) return;
  const bool is_zero_missing = (missing_type == MissingType::Zero);
  const bool is_nan_missing = (missing_type == MissingType::NaN);
  const int max_thr_def_right = num_bin - 2;
  const int max_thr_def_left = is_nan_missing ? (num_bin - 3) : (num_bin - 2);
  const int num_dirs = (is_zero_missing || is_nan_missing) ? 2 : 1;

  int forced_thr = -1;
  if (config->extra_trees && max_thr_def_right >= 0) {
    const uint64_t h = ObliviousSplitMix64Host(
        (static_cast<uint64_t>(config->extra_seed) << 32) ^
        (tree_idx * 0x9e3779b97f4a7c15ULL) ^
        (static_cast<uint64_t>(depth) << 20) ^
        static_cast<uint64_t>(real_f));
    forced_thr = static_cast<int>(h % static_cast<uint64_t>(max_thr_def_right + 1));
  }

  const data_size_t min_data = config->min_data_in_leaf;
  const double min_sh = config->min_sum_hessian_in_leaf;
  const double l1 = config->lambda_l1;
  const double l2 = config->lambda_l2;
  const double max_d = config->max_delta_step;
  const double ps = config->path_smooth;

  std::vector<double> gain_sum(static_cast<size_t>(num_bin), 0.0);
  std::vector<uint8_t> has_valid(static_cast<size_t>(num_bin), 0);

  for (int dir = 0; dir < num_dirs; ++dir) {
    const bool def_left = (num_dirs == 1) ? true : (dir == 0);
    const int max_thr = def_left ? max_thr_def_left : max_thr_def_right;
    if (max_thr < 0) continue;
    std::fill(gain_sum.begin(), gain_sum.begin() + max_thr + 1, 0.0);
    std::fill(has_valid.begin(), has_valid.begin() + max_thr + 1, 0u);

    for (int u = 0; u < num_level_leaves; ++u) {
      const data_size_t pcnt = leaf_c[static_cast<size_t>(u)];
      if (pcnt <= 0) continue;
      const double pg = leaf_g[static_cast<size_t>(u)];
      const double ph = leaf_h[static_cast<size_t>(u)];
      const double pout = leaf_out[static_cast<size_t>(u)];
      const double pgain = leaf_gain[static_cast<size_t>(u)];
      const size_t base = static_cast<size_t>(u) * static_cast<size_t>(num_bin);

      double lg = 0.0, lh = 0.0;
      data_size_t lc = 0;
      if (is_nan_missing && def_left) {
        lg += bin_g[base + static_cast<size_t>(num_bin - 1)];
        lh += bin_h[base + static_cast<size_t>(num_bin - 1)];
        lc += bin_c[base + static_cast<size_t>(num_bin - 1)];
      } else if (is_zero_missing && def_left && static_cast<int>(default_bin) < num_bin) {
        lg += bin_g[base + static_cast<size_t>(default_bin)];
        lh += bin_h[base + static_cast<size_t>(default_bin)];
        lc += bin_c[base + static_cast<size_t>(default_bin)];
      }

      for (int thr = 0; thr <= max_thr; ++thr) {
        if (!(is_zero_missing && static_cast<uint32_t>(thr) == default_bin)) {
          lg += bin_g[base + static_cast<size_t>(thr)];
          lh += bin_h[base + static_cast<size_t>(thr)];
          lc += bin_c[base + static_cast<size_t>(thr)];
        }
        if (forced_thr >= 0 && thr != forced_thr) continue;
        if (is_zero_missing && static_cast<uint32_t>(thr) == default_bin &&
            !(def_left && default_bin == 0u)) {
          continue;
        }
        const data_size_t rc = std::max<data_size_t>(0, pcnt - lc);
        if (lc == 0 || rc == 0) continue;
        const double rh = ph - lh;
        if (lc < min_data || rc < min_data || lh < min_sh || rh < min_sh) {
          has_valid[static_cast<size_t>(thr)] |= 2u;
          continue;
        }
        const double rg = pg - lg;
        const double delta =
            ObliviousLeafGainHost(lg, lh, lc, pout, l1, l2, max_d, ps) +
            ObliviousLeafGainHost(rg, rh, rc, pout, l1, l2, max_d, ps) -
            pgain;
        gain_sum[static_cast<size_t>(thr)] += delta;
        has_valid[static_cast<size_t>(thr)] |= 1u;
      }
    }

    for (int thr = 0; thr <= max_thr; ++thr) {
      if (has_valid[static_cast<size_t>(thr)] != 1u) continue;
      const double total_g = gain_sum[static_cast<size_t>(thr)] - feat_pen;
      if (total_g > config->min_gain_to_split) {
        OblivHostCandidate cand;
        cand.inner_feature = inner_f;
        cand.real_feature = real_f;
        cand.gpu_feat = gpu_feat;
        cand.wide_idx = wide_idx;
        cand.is_categorical = false;
        cand.threshold = static_cast<uint32_t>(thr);
        cand.default_left = def_left;
        cand.total_gain = total_g;
        if (cand.BetterThan(*best)) {
          *best = std::move(cand);
        }
      }
    }
  }
}

void ScoreCategoricalFromHostHist(
    int inner_f,
    int real_f,
    int gpu_feat,
    int wide_idx,
    int num_bin,
    int num_level_leaves,
    const double* bin_g,
    const double* bin_h,
    const data_size_t* bin_c,
    const std::vector<double>& leaf_g,
    const std::vector<double>& leaf_h,
    const std::vector<data_size_t>& leaf_c,
    const std::vector<double>& leaf_out,
    const std::vector<double>& leaf_gain,
    const Config* config,
    uint64_t tree_idx,
    int depth,
    double feat_pen,
    OblivHostCandidate* best) {
  if (num_bin <= 1) return;
  const int cat_start = 1;
  data_size_t miss_c = 0;
  for (int u = 0; u < num_level_leaves; ++u) {
    miss_c += bin_c[static_cast<size_t>(u) * static_cast<size_t>(num_bin)];
  }
  const bool has_missing_cat = (miss_c > 0);

  std::vector<int> active_cats;
  std::vector<double> glob_g(static_cast<size_t>(num_bin), 0.0);
  std::vector<double> glob_h(static_cast<size_t>(num_bin), 0.0);
  std::vector<data_size_t> glob_c(static_cast<size_t>(num_bin), 0);
  for (int b = cat_start; b < num_bin; ++b) {
    for (int u = 0; u < num_level_leaves; ++u) {
      const size_t idx = static_cast<size_t>(u) * static_cast<size_t>(num_bin) + static_cast<size_t>(b);
      glob_g[static_cast<size_t>(b)] += bin_g[idx];
      glob_h[static_cast<size_t>(b)] += bin_h[idx];
      glob_c[static_cast<size_t>(b)] += bin_c[idx];
    }
    if (glob_c[static_cast<size_t>(b)] > 0) {
      active_cats.push_back(b);
    }
  }
  if (active_cats.empty() || (!has_missing_cat && active_cats.size() < 2)) {
    return;
  }

  const bool use_onehot = (static_cast<int>(active_cats.size()) <= config->max_cat_to_onehot);
  const double cat_l2 = config->lambda_l2 + (use_onehot ? 0.0 : config->cat_l2);
  const data_size_t min_cat_child =
      use_onehot ? config->min_data_in_leaf
                 : std::max<data_size_t>(config->min_data_in_leaf, config->min_data_per_group);
  const double min_sh = config->min_sum_hessian_in_leaf;
  const double l1 = config->lambda_l1;
  const double max_d = config->max_delta_step;
  const double ps = config->path_smooth;

  auto eval_cat_subset = [&](const std::vector<uint32_t>& subset_bins) {
    if (subset_bins.empty() || (!has_missing_cat && subset_bins.size() >= active_cats.size())) {
      return;
    }
    double total_g = 0.0;
    bool any_v = false;
    for (int u = 0; u < num_level_leaves; ++u) {
      const data_size_t pcnt = leaf_c[static_cast<size_t>(u)];
      if (pcnt <= 0) continue;
      const size_t base = static_cast<size_t>(u) * static_cast<size_t>(num_bin);
      double lg = 0.0, lh = 0.0;
      data_size_t lc = 0;
      for (uint32_t b : subset_bins) {
        lg += bin_g[base + static_cast<size_t>(b)];
        lh += bin_h[base + static_cast<size_t>(b)];
        lc += bin_c[base + static_cast<size_t>(b)];
      }
      const data_size_t rc = std::max<data_size_t>(0, pcnt - lc);
      if (lc == 0 || rc == 0) continue;
      const double rh = leaf_h[static_cast<size_t>(u)] - lh;
      if (lc < min_cat_child || rc < min_cat_child || lh < min_sh || rh < min_sh) {
        return;
      }
      const double rg = leaf_g[static_cast<size_t>(u)] - lg;
      const double pout = leaf_out[static_cast<size_t>(u)];
      const double delta =
          ObliviousLeafGainHost(lg, lh, lc, pout, l1, cat_l2, max_d, ps) +
          ObliviousLeafGainHost(rg, rh, rc, pout, l1, cat_l2, max_d, ps) -
          leaf_gain[static_cast<size_t>(u)];
      total_g += delta;
      any_v = true;
    }
    const double adj_g = total_g - feat_pen;
    if (any_v && adj_g > config->min_gain_to_split) {
      OblivHostCandidate cand;
      cand.inner_feature = inner_f;
      cand.real_feature = real_f;
      cand.gpu_feat = gpu_feat;
      cand.wide_idx = wide_idx;
      cand.is_categorical = true;
      cand.use_cat_l2 = !use_onehot;
      cand.default_left = false;
      cand.cat_bins = subset_bins;
      cand.total_gain = adj_g;
      if (cand.BetterThan(*best)) {
        *best = std::move(cand);
      }
    }
  };

  if (use_onehot) {
    for (int b : active_cats) {
      eval_cat_subset({static_cast<uint32_t>(b)});
    }
  } else if (config->cat_random_search > 0) {
    const int trials = config->cat_random_search;
    const int n_cand = static_cast<int>(active_cats.size());
    const int max_sub = std::min<int>(config->max_cat_threshold, (n_cand + 1) / 2);
    std::vector<int> pool(active_cats.begin(), active_cats.end());
    uint64_t rng = ObliviousSplitMix64Host(
        (static_cast<uint64_t>(config->extra_seed) << 32) ^
        (tree_idx * 0x9e3779b97f4a7c15ULL) ^
        (static_cast<uint64_t>(depth) << 24) ^
        static_cast<uint64_t>(real_f));
    for (int tr = 0; tr < trials && max_sub > 0; ++tr) {
      const int sub_sz = 1 + static_cast<int>(ObliviousSplitMix64Host(++rng) % static_cast<uint64_t>(max_sub));
      for (int j = 0; j < sub_sz; ++j) {
        const int swap_i = j + static_cast<int>(ObliviousSplitMix64Host(++rng) % static_cast<uint64_t>(n_cand - j));
        std::swap(pool[static_cast<size_t>(j)], pool[static_cast<size_t>(swap_i)]);
      }
      std::vector<uint32_t> sub(static_cast<size_t>(sub_sz));
      for (int j = 0; j < sub_sz; ++j) {
        sub[static_cast<size_t>(j)] = static_cast<uint32_t>(pool[static_cast<size_t>(j)]);
      }
      std::sort(sub.begin(), sub.end());
      eval_cat_subset(sub);
    }
  } else {
    std::sort(active_cats.begin(), active_cats.end(), [&](int a, int b) {
      const double va = glob_g[static_cast<size_t>(a)] / (glob_h[static_cast<size_t>(a)] + config->cat_smooth);
      const double vb = glob_g[static_cast<size_t>(b)] / (glob_h[static_cast<size_t>(b)] + config->cat_smooth);
      if (va != vb) return va < vb;
      return a < b;
    });
    const int n_active = static_cast<int>(active_cats.size());
    const int max_scan = std::min<int>(has_missing_cat ? n_active : (n_active - 1), config->max_cat_threshold);
    std::vector<uint32_t> subset;
    subset.reserve(static_cast<size_t>(max_scan));
    data_size_t cur_group_cnt = 0;
    for (int k = 0; k < max_scan; ++k) {
      const int cat_bin = active_cats[static_cast<size_t>(k)];
      subset.push_back(static_cast<uint32_t>(cat_bin));
      cur_group_cnt += glob_c[static_cast<size_t>(cat_bin)];
      if (cur_group_cnt >= config->min_data_per_group) {
        cur_group_cnt = 0;
        eval_cat_subset(subset);
      }
    }
    subset.clear();
    cur_group_cnt = 0;
    for (int k = 0; k < max_scan; ++k) {
      const int cat_bin = active_cats[static_cast<size_t>(n_active - 1 - k)];
      subset.push_back(static_cast<uint32_t>(cat_bin));
      cur_group_cnt += glob_c[static_cast<size_t>(cat_bin)];
      if (cur_group_cnt >= config->min_data_per_group) {
        cur_group_cnt = 0;
        eval_cat_subset(subset);
      }
    }
  }
}

}  // namespace

struct MetalObliviousTreeTrainer::Impl {
  id<MTLDevice> dev = nil;
  id<MTLComputePipelineState> pso_zero_i32 = nil;
  id<MTLComputePipelineState> pso_zero_i64 = nil;
  id<MTLComputePipelineState> pso_init_root_i32 = nil;
  id<MTLComputePipelineState> pso_init_root_fin = nil;
  id<MTLComputePipelineState> pso_hist_smem_ch = nil;
  id<MTLComputePipelineState> pso_hist_smem_vh = nil;
  id<MTLComputePipelineState> pso_hist_global_i32 = nil;
  id<MTLComputePipelineState> pso_hist_i64 = nil;
  id<MTLComputePipelineState> pso_find_num_i32 = nil;
  id<MTLComputePipelineState> pso_find_num_i64 = nil;
  id<MTLComputePipelineState> pso_select_best = nil;
  id<MTLComputePipelineState> pso_update_i32 = nil;
  id<MTLComputePipelineState> pso_update_i64 = nil;
  id<MTLComputePipelineState> pso_finalize_level = nil;
  id<MTLComputePipelineState> pso_zero_gh_i32 = nil;
  id<MTLComputePipelineState> pso_even_smem_gh_ch = nil;
  id<MTLComputePipelineState> pso_even_smem16_gh_ch = nil;
  id<MTLComputePipelineState> pso_even_smem_gh_vh = nil;
  id<MTLComputePipelineState> pso_even_global_gh = nil;
  id<MTLComputePipelineState> pso_find_pingpong_gh = nil;

  bool smem_ch_ok = false;
  bool smem_vh_ok = false;
  bool smem16_ch_ok = false;
  bool even_smem_ch_ok = false;
  bool even_smem_vh_ok = false;

  id<MTLBuffer> dummy_buf = nil;
  id<MTLBuffer> feat_meta_buf = nil;
  id<MTLBuffer> active_feats_buf = nil;
  id<MTLBuffer> leaf_ids_buf = nil;
  id<MTLBuffer> hist_g_buf = nil;
  id<MTLBuffer> hist_g_hi_buf = nil;
  id<MTLBuffer> hist_h_buf = nil;
  id<MTLBuffer> hist_h_hi_buf = nil;
  id<MTLBuffer> hist_c_buf = nil;
  id<MTLBuffer> hist_even_gh_buf = nil;
  id<MTLBuffer> hist_even_c_buf = nil;
  id<MTLBuffer> hist_a_gh_buf = nil;
  id<MTLBuffer> hist_a_c_buf = nil;
  id<MTLBuffer> hist_b_gh_buf = nil;
  id<MTLBuffer> hist_b_c_buf = nil;
  id<MTLBuffer> feat_best_buf = nil;
  id<MTLBuffer> level_splits_buf = nil;
  id<MTLBuffer> whole_meta_buf = nil;
  id<MTLBuffer> leaves_a_buf = nil;
  id<MTLBuffer> leaves_b_buf = nil;
  id<MTLBuffer> next_qg_buf = nil;
  id<MTLBuffer> next_qg_hi_buf = nil;
  id<MTLBuffer> next_qh_buf = nil;
  id<MTLBuffer> next_qh_hi_buf = nil;
  id<MTLBuffer> next_c_buf = nil;
  id<MTLBuffer> root_qg_buf = nil;
  id<MTLBuffer> root_qh_buf = nil;
  id<MTLBuffer> all_level_qg_buf = nil;
  id<MTLBuffer> all_level_qh_buf = nil;
  id<MTLBuffer> all_level_c_buf = nil;
  id<MTLBuffer> cat_bitset_buf = nil;

  const Dataset* cached_meta_ds = nullptr;
  uint32_t cached_meta_gpu_feats = 0;

  // Post-tree state for AddPredictionToScore & lazy MaterializeLeafIndices
  data_size_t last_n_used = 0;
  bool last_has_bag = false;
  const data_size_t* last_indices_ptr = nullptr;
  std::vector<int32_t> bit_to_tree_leaf;
  std::vector<int8_t> bynode_feat_scratch;

  void EnsurePipelines(id<MTLDevice> device) {
    if (dev != nil && pso_zero_i32 != nil) return;
    dev = device;
    auto& ctx = metal::MetalContext::Instance();
    auto get_pso = [&](const char* fn) -> id<MTLComputePipelineState> {
      return (__bridge id<MTLComputePipelineState>)ctx.GetOrCreatePipeline(
          kObliviousMetalLibKey, kObliviousMetalMSL, fn);
    };
    pso_zero_i32 = get_pso("obliv_zero_hist_i32");
    pso_zero_i64 = get_pso("obliv_zero_hist_i64");
    pso_init_root_i32 = get_pso("obliv_init_root_i32");
    pso_init_root_fin = get_pso("obliv_init_root_finalize");
    pso_hist_smem_ch = get_pso("obliv_build_hist_smem_i32_ch");
    pso_hist_smem_vh = get_pso("obliv_build_hist_smem_i32_vh");
    pso_hist_global_i32 = get_pso("obliv_build_hist_global_i32");
    pso_hist_i64 = get_pso("obliv_build_hist_i64");
    pso_find_num_i32 = get_pso("obliv_find_best_num_i32");
    pso_find_num_i64 = get_pso("obliv_find_best_num_i64");
    pso_select_best = get_pso("obliv_select_best_level_split");
    pso_update_i32 = get_pso("obliv_update_leaf_and_sums_i32");
    pso_update_i64 = get_pso("obliv_update_leaf_and_sums_i64");
    pso_finalize_level = get_pso("obliv_finalize_level_leaves");
    pso_zero_gh_i32 = get_pso("obliv_zero_gh_i32");
    pso_even_smem_gh_ch = get_pso("obliv_build_even_smem_gh_ch");
    pso_even_smem16_gh_ch = get_pso("obliv_build_even_smem16_gh_ch");
    pso_even_smem_gh_vh = get_pso("obliv_build_even_smem_gh_vh");
    pso_even_global_gh = get_pso("obliv_build_even_global_gh");
    pso_find_pingpong_gh = get_pso("obliv_find_best_num_pingpong_gh");

    const NSUInteger max_tg_mem = dev.maxThreadgroupMemoryLength;
    smem_ch_ok = (pso_hist_smem_ch.staticThreadgroupMemoryLength <= max_tg_mem);
    smem_vh_ok = (pso_hist_smem_vh.staticThreadgroupMemoryLength <= max_tg_mem);
    smem16_ch_ok = (pso_even_smem16_gh_ch.staticThreadgroupMemoryLength <= max_tg_mem);
    even_smem_ch_ok = (pso_even_smem_gh_ch.staticThreadgroupMemoryLength <= max_tg_mem);
    even_smem_vh_ok = (pso_even_smem_gh_vh.staticThreadgroupMemoryLength <= max_tg_mem);

    EnsurePrivateBuf(dev, dummy_buf, 64);
    EnsureSharedBuf(dev, whole_meta_buf, sizeof(OblivWholeMeta));
    EnsureSharedBuf(dev, level_splits_buf, static_cast<size_t>(kMaxObliviousDepth + 1) * sizeof(OblivFeatureBest));
    EnsureSharedBuf(dev, root_qg_buf, 64);
    EnsureSharedBuf(dev, root_qh_buf, 64);
    EnsureSharedBuf(dev, cat_bitset_buf, 64 * sizeof(uint32_t));

    const size_t max_leaves = 1u << kMaxObliviousDepth;
    const size_t all_levels_cap = (1u << (kMaxObliviousDepth + 1)) - 2u;
    EnsureSharedBuf(dev, leaves_a_buf, max_leaves * sizeof(OblivLeafStat));
    EnsurePrivateBuf(dev, leaves_b_buf, max_leaves * sizeof(OblivLeafStat));
    EnsureSharedBuf(dev, next_qg_buf, max_leaves * sizeof(int32_t));
    EnsureSharedBuf(dev, next_qg_hi_buf, max_leaves * sizeof(uint32_t));
    EnsureSharedBuf(dev, next_qh_buf, max_leaves * sizeof(int32_t));
    EnsureSharedBuf(dev, next_qh_hi_buf, max_leaves * sizeof(uint32_t));
    EnsureSharedBuf(dev, next_c_buf, max_leaves * sizeof(uint32_t));
    EnsureSharedBuf(dev, all_level_qg_buf, all_levels_cap * sizeof(int64_t));
    EnsureSharedBuf(dev, all_level_qh_buf, all_levels_cap * sizeof(int64_t));
    EnsureSharedBuf(dev, all_level_c_buf, all_levels_cap * sizeof(uint32_t));
  }

  void EnsureFeatMeta(const MetalObliviousContext& ctx) {
    if (ctx.gpu_num_features == 0u) return;
    if (cached_meta_ds == ctx.train_data &&
        cached_meta_gpu_feats == ctx.gpu_num_features &&
        feat_meta_buf != nil) {
      return;
    }
    EnsureSharedBuf(dev, feat_meta_buf, static_cast<size_t>(ctx.gpu_num_features) * sizeof(OblivFeatMeta));
    auto* metas = reinterpret_cast<OblivFeatMeta*>(feat_meta_buf.contents);
    for (uint32_t g = 0; g < ctx.gpu_num_features; ++g) {
      const int inner_f = (*ctx.gpu_to_feat)[g];
      const BinMapper* bm = ctx.train_data->FeatureBinMapper(inner_f);
      const MissingType mt = bm->missing_type();
      uint32_t raw_mt = 0u;
      if (mt == MissingType::Zero) raw_mt = 1u;
      else if (mt == MissingType::NaN) raw_mt = 2u;
      metas[g].num_bin = static_cast<uint32_t>(bm->num_bin());
      metas[g].default_bin = bm->GetDefaultBin();
      metas[g].missing_type = raw_mt;
      metas[g].is_categorical = (bm->bin_type() == BinType::CategoricalBin) ? 1u : 0u;
      metas[g].inner_feat = inner_f;
      metas[g].real_feat = ctx.train_data->RealFeatureIndex(inner_f);
      metas[g].pad0 = 0u;
      metas[g].pad1 = 0u;
    }
    cached_meta_ds = ctx.train_data;
    cached_meta_gpu_feats = ctx.gpu_num_features;
  }

  void RenewQuantizedLeavesHost(const MetalObliviousContext& ctx, Tree* tree) const {
    const int final_num_leaves = static_cast<int>(bit_to_tree_leaf.size());
    if (final_num_leaves <= 0 || last_n_used <= 0) return;

    const uint16_t* leaf_ids = reinterpret_cast<const uint16_t*>(leaf_ids_buf.contents);
    const score_t* grads = ctx.gradients;
    const score_t* hess = ctx.hessians;
    const double l1 = ctx.config->lambda_l1;
    const double l2 = ctx.config->lambda_l2;
    const double max_d = ctx.config->max_delta_step;
    const bool has_bag = last_has_bag;
    const data_size_t* idx_ptr = last_indices_ptr;

    const int nthreads = (last_n_used >= 4096) ? std::max(1, OMP_NUM_THREADS()) : 1;
    std::vector<double> tg(static_cast<size_t>(nthreads) * static_cast<size_t>(final_num_leaves), 0.0);
    std::vector<double> th(static_cast<size_t>(nthreads) * static_cast<size_t>(final_num_leaves), 0.0);
    std::vector<data_size_t> tc(static_cast<size_t>(nthreads) * static_cast<size_t>(final_num_leaves), 0);

    int actual_threads = 1;
    #pragma omp parallel num_threads(nthreads)
    {
      const int tid = omp_get_thread_num();
      const int nt = omp_get_num_threads();
      if (tid == 0) actual_threads = nt;
      const data_size_t s = static_cast<data_size_t>((static_cast<int64_t>(tid) * last_n_used) / nt);
      const data_size_t e = static_cast<data_size_t>((static_cast<int64_t>(tid + 1) * last_n_used) / nt);
      double* lg = tg.data() + static_cast<size_t>(tid) * static_cast<size_t>(final_num_leaves);
      double* lh = th.data() + static_cast<size_t>(tid) * static_cast<size_t>(final_num_leaves);
      data_size_t* lc = tc.data() + static_cast<size_t>(tid) * static_cast<size_t>(final_num_leaves);
      if (!has_bag) {
        for (data_size_t i = s; i < e; ++i) {
          const uint16_t b = leaf_ids[i];
          lg[b] += static_cast<double>(grads[i]);
          lh[b] += static_cast<double>(hess[i]);
          lc[b] += 1;
        }
      } else {
        for (data_size_t i = s; i < e; ++i) {
          const data_size_t row = idx_ptr[i];
          const uint16_t b = leaf_ids[i];
          lg[b] += static_cast<double>(grads[row]);
          lh[b] += static_cast<double>(hess[row]);
          lc[b] += 1;
        }
      }
    }

    for (int b = 0; b < final_num_leaves; ++b) {
      double sg = 0.0, sh = 0.0;
      data_size_t sc = 0;
      for (int t = 0; t < actual_threads; ++t) {
        const size_t off = static_cast<size_t>(t) * static_cast<size_t>(final_num_leaves) + static_cast<size_t>(b);
        sg += tg[off];
        sh += th[off];
        sc += tc[off];
      }
      if (sc > 0) {
        const double out = ObliviousLeafOutputHost(sg, sh, sc, 0.0, l1, l2, max_d, 0.0);
        tree->SetLeafOutput(bit_to_tree_leaf[static_cast<size_t>(b)], out);
      }
    }
  }

  void TrainSingleCB(const MetalObliviousContext& ctx, Tree* tree, int target_depth, int* out_actual_depth) {
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue;
    id<MTLBuffer> tiled_buf = (__bridge id<MTLBuffer>)ctx.tiled_bins_buf;
    id<MTLBuffer> col_buf = (ctx.has_col_bins && ctx.col_bins_buf != nullptr)
                                ? (__bridge id<MTLBuffer>)ctx.col_bins_buf
                                : dummy_buf;
    id<MTLBuffer> gh_buf = (__bridge id<MTLBuffer>)ctx.gh_buf;
    id<MTLBuffer> packed_buf = (__bridge id<MTLBuffer>)ctx.packed_gh_buf;
    id<MTLBuffer> indices_buf = (ctx.has_bag && ctx.indices_buf != nullptr)
                                    ? (__bridge id<MTLBuffer>)ctx.indices_buf
                                    : dummy_buf;

    const uint32_t num_active = static_cast<uint32_t>(ctx.active_gpu_feats->size());
    const uint32_t max_even_depth_L = 1u << ((target_depth - 1) & ~1);
    const uint32_t max_odd_depth_L = (target_depth >= 2) ? (1u << (((target_depth - 2) & ~1) + 1)) : 1u;
    const uint32_t max_build_L = std::max<uint32_t>(1u, 1u << std::max(0, target_depth - 2));
    const size_t a_slots = static_cast<size_t>(num_active) * static_cast<size_t>(max_even_depth_L) * 256ULL;
    const size_t b_slots = static_cast<size_t>(num_active) * static_cast<size_t>(max_odd_depth_L) * 256ULL;
    const size_t even_slots = static_cast<size_t>(num_active) * static_cast<size_t>(max_build_L) * 256ULL;

    EnsureSharedBuf(dev, active_feats_buf, static_cast<size_t>(num_active) * sizeof(uint32_t));
    std::memcpy(active_feats_buf.contents, ctx.active_gpu_feats->data(),
                static_cast<size_t>(num_active) * sizeof(uint32_t));
    EnsureSharedBuf(dev, feat_best_buf, static_cast<size_t>(num_active) * sizeof(OblivFeatureBest));
    EnsurePrivateBuf(dev, hist_even_gh_buf, ((even_slots + 1ULL) & ~1ULL) * 2ULL * sizeof(int32_t));
    EnsurePrivateBuf(dev, hist_a_gh_buf, ((a_slots + 1ULL) & ~1ULL) * 2ULL * sizeof(int32_t));
    EnsurePrivateBuf(dev, hist_b_gh_buf, ((b_slots + 1ULL) & ~1ULL) * 2ULL * sizeof(int32_t));
    if (!ctx.is_constant_hessian) {
      EnsurePrivateBuf(dev, hist_even_c_buf, ((even_slots + 3ULL) & ~3ULL) * sizeof(uint32_t));
      EnsurePrivateBuf(dev, hist_a_c_buf, ((a_slots + 3ULL) & ~3ULL) * sizeof(uint32_t));
      EnsurePrivateBuf(dev, hist_b_c_buf, ((b_slots + 3ULL) & ~3ULL) * sizeof(uint32_t));
    }

    // Check if active_gpu_feats == [0, 1, ..., gpu_num_features - 1]
    bool contiguous = (num_active == ctx.gpu_num_features);
    if (contiguous) {
      for (uint32_t i = 0; i < num_active; ++i) {
        if ((*ctx.active_gpu_feats)[i] != i) {
          contiguous = false;
          break;
        }
      }
    }

    *reinterpret_cast<int32_t*>(root_qg_buf.contents) = 0;
    *reinterpret_cast<int32_t*>(root_qh_buf.contents) = 0;

    float inv_g_hi = 0.0f, inv_g_lo = 0.0f, inv_h_hi = 0.0f, inv_h_lo = 0.0f;
    DoubleToDD(ctx.inv_scale_g, &inv_g_hi, &inv_g_lo);
    DoubleToDD(ctx.inv_scale_h, &inv_h_hi, &inv_h_lo);

    OblivSplitParams sp_base{};
    sp_base.num_active = num_active;
    sp_base.min_data_in_leaf = static_cast<uint32_t>(std::max<data_size_t>(1, ctx.config->min_data_in_leaf));
    sp_base.const_hess = ctx.is_constant_hessian ? 1u : 0u;
    sp_base.use_i32_hist = 1u;
    sp_base.extra_trees = ctx.config->extra_trees ? 1u : 0u;
    sp_base.extra_seed = static_cast<uint32_t>(ctx.config->extra_seed);
    sp_base.tree_idx_lo = static_cast<uint32_t>(ctx.tree_idx & 0xFFFFFFFFULL);
    sp_base.tree_idx_hi = static_cast<uint32_t>(ctx.tree_idx >> 32);
    sp_base.check_stopped = 1u;
    sp_base.target_depth = static_cast<uint32_t>(target_depth);
    sp_base.inv_scale_g_hi = inv_g_hi;
    sp_base.inv_scale_g_lo = inv_g_lo;
    sp_base.inv_scale_h_hi = inv_h_hi;
    sp_base.inv_scale_h_lo = inv_h_lo;
    sp_base.lambda_l1 = static_cast<float>(ctx.config->lambda_l1);
    sp_base.lambda_l2 = static_cast<float>(ctx.config->lambda_l2);
    sp_base.max_delta_step = static_cast<float>(ctx.config->max_delta_step);
    sp_base.path_smooth = static_cast<float>(ctx.config->path_smooth);
    sp_base.min_sum_hess = static_cast<float>(ctx.config->min_sum_hessian_in_leaf);
    sp_base.min_gain_to_split = static_cast<float>(ctx.config->min_gain_to_split);

    auto t_cb0 = ctx.profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

      const MTLSize tg256 = MTLSizeMake(256, 1, 1);

      // 1. Initialize leaf_ids = 0 & reduce exact int32 root (qg, qh).
      {
        OblivHistParams hp{};
        hp.n_used = static_cast<uint32_t>(ctx.n_used);
        hp.n_pad = ctx.n_pad;
        hp.has_bag = ctx.has_bag ? 1u : 0u;
        hp.gh_by_pos = ctx.gh_by_pos ? 1u : 0u;
        hp.use_packed16 = ctx.use_packed16 ? 1u : 0u;
        hp.const_hess = ctx.is_constant_hessian ? 1u : 0u;
        const uint32_t init_tgs = std::min<uint32_t>(
            256u, std::max<uint32_t>(1u, (static_cast<uint32_t>(ctx.n_used) + 2047u) / 2048u));
        [enc setComputePipelineState:pso_init_root_i32];
        [enc setBuffer:gh_buf offset:0 atIndex:0];
        [enc setBuffer:packed_buf offset:0 atIndex:1];
        [enc setBuffer:indices_buf offset:0 atIndex:2];
        [enc setBuffer:leaf_ids_buf offset:0 atIndex:3];
        [enc setBuffer:root_qg_buf offset:0 atIndex:4];
        [enc setBuffer:root_qh_buf offset:0 atIndex:5];
        [enc setBytes:&hp length:sizeof(hp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(init_tgs, 1, 1) threadsPerThreadgroup:tg256];

        uint32_t n_used_u32 = static_cast<uint32_t>(ctx.n_used);
        [enc setComputePipelineState:pso_init_root_fin];
        [enc setBuffer:root_qg_buf offset:0 atIndex:0];
        [enc setBuffer:root_qh_buf offset:0 atIndex:1];
        [enc setBuffer:leaves_a_buf offset:0 atIndex:2];
        [enc setBuffer:whole_meta_buf offset:0 atIndex:3];
        [enc setBytes:&sp_base length:sizeof(sp_base) atIndex:4];
        [enc setBytes:&n_used_u32 length:sizeof(n_used_u32) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
      }

      id<MTLBuffer> cur_leaves_buf = leaves_a_buf;
      id<MTLBuffer> next_leaves_buf = leaves_b_buf;
      id<MTLBuffer> even_c_bind = ctx.is_constant_hessian ? dummy_buf : hist_even_c_buf;
      id<MTLBuffer> prev_gh_buf = hist_b_gh_buf;
      id<MTLBuffer> prev_c_buf = ctx.is_constant_hessian ? dummy_buf : hist_b_c_buf;
      id<MTLBuffer> cur_gh_buf = hist_a_gh_buf;
      id<MTLBuffer> cur_c_buf = ctx.is_constant_hessian ? dummy_buf : hist_a_c_buf;

      const uint32_t upd_tgs = std::min<uint32_t>(
          256u, std::max<uint32_t>(1u, (static_cast<uint32_t>(ctx.n_used) + 2047u) / 2048u));

      // 2. Encode ALL depth levels 0 .. target_depth - 1 inside this SINGLE encoder & CB!
      //    Ping-pong prefix subtraction builds ONLY even children (50% fewer rows/atomics for d>=1)
      //    and derives odd children inside the fused prefix-scan + split-find kernel!
      for (int d = 0; d < target_depth; ++d) {
        const uint32_t L = 1u << d;
        const uint32_t L_build = (d == 0) ? 1u : (L >> 1);
        const bool smem8_avail = ctx.is_constant_hessian ? even_smem_ch_ok : even_smem_vh_ok;
        const bool use_smem8 = (L_build <= 8u) && smem8_avail;
        const bool use_smem16 = (!use_smem8 && L_build == 16u && ctx.is_constant_hessian && smem16_ch_ok);
        const bool use_smem = use_smem8 || use_smem16;
        const uint32_t f_tile = use_smem8 ? (8u / L_build) : (use_smem16 ? 1u : 8u);
        const uint32_t num_ft = (num_active + f_tile - 1u) / f_tile;
        uint32_t blocks_per_tile = 1u;
        if (use_smem8) {
          const uint32_t max_b = std::max<uint32_t>(1u, static_cast<uint32_t>(ctx.n_used) / 2048u);
          blocks_per_tile = std::min<uint32_t>(
              std::min<uint32_t>(32u, max_b),
              std::max<uint32_t>(1u, (256u + num_ft - 1u) / num_ft));
        } else if (use_smem16) {
          const uint32_t max_b = std::max<uint32_t>(1u, static_cast<uint32_t>(ctx.n_used) / 4096u);
          blocks_per_tile = std::min<uint32_t>(
              std::min<uint32_t>(16u, max_b),
              std::max<uint32_t>(1u, (200u + num_ft - 1u) / num_ft));
        } else {
          const uint32_t max_b = std::max<uint32_t>(1u, static_cast<uint32_t>(ctx.n_used) / 1024u);
          blocks_per_tile = std::min<uint32_t>(
              std::min<uint32_t>(64u, max_b),
              std::max<uint32_t>(1u, (320u + num_ft - 1u) / num_ft));
        }

        // 2a. Zero compact even-leaf histogram (skipped when smem writes directly with B == 1)
        if (!use_smem || blocks_per_tile > 1u) {
          const uint32_t num_slots = num_active * L_build * 256u;
          OblivZeroParams zp{};
          zp.num_vec4 = (num_slots * 2u + 3u) >> 2;
          zp.zero_c = ctx.is_constant_hessian ? 0u : 1u;
          zp.check_stopped = (d > 0) ? 1u : 0u;
          zp.pad0 = (num_slots + 3u) >> 2;
          const uint32_t z_tgs = std::min<uint32_t>(512u, std::max<uint32_t>(1u, (zp.num_vec4 + 255u) / 256u));
          [enc setComputePipelineState:pso_zero_gh_i32];
          [enc setBuffer:hist_even_gh_buf offset:0 atIndex:0];
          [enc setBuffer:even_c_bind offset:0 atIndex:1];
          [enc setBuffer:whole_meta_buf offset:0 atIndex:2];
          [enc setBytes:&zp length:sizeof(zp) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(z_tgs, 1, 1) threadsPerThreadgroup:tg256];
        }

        // 2b. Build compact even-leaf interleaved int2 histograms
        OblivHistParams hp{};
        hp.n_used = static_cast<uint32_t>(ctx.n_used);
        hp.n_pad = ctx.n_pad;
        hp.num_active = num_active;
        hp.num_level_leaves = L_build;
        hp.blocks_per_tile = blocks_per_tile;
        hp.feat_tile = f_tile;
        hp.has_bag = ctx.has_bag ? 1u : 0u;
        hp.gh_by_pos = ctx.gh_by_pos ? 1u : 0u;
        hp.use_packed16 = ctx.use_packed16 ? 1u : 0u;
        hp.const_hess = ctx.is_constant_hessian ? 1u : 0u;
        hp.use_col_bins = ctx.has_col_bins ? 1u : 0u;
        hp.contiguous_feats = contiguous ? 1u : 0u;
        hp.depth = static_cast<uint32_t>(d);
        hp.check_stopped = (d > 0) ? 1u : 0u;

        const uint32_t hist_tgs = num_ft * blocks_per_tile;
        if (use_smem8 && ctx.is_constant_hessian) {
          [enc setComputePipelineState:pso_even_smem_gh_ch];
          [enc setBuffer:tiled_buf offset:0 atIndex:0];
          [enc setBuffer:col_buf offset:0 atIndex:1];
          [enc setBuffer:gh_buf offset:0 atIndex:2];
          [enc setBuffer:packed_buf offset:0 atIndex:3];
          [enc setBuffer:indices_buf offset:0 atIndex:4];
          [enc setBuffer:leaf_ids_buf offset:0 atIndex:5];
          [enc setBuffer:active_feats_buf offset:0 atIndex:6];
          [enc setBuffer:hist_even_gh_buf offset:0 atIndex:7];
          [enc setBuffer:whole_meta_buf offset:0 atIndex:8];
          [enc setBytes:&hp length:sizeof(hp) atIndex:9];
          [enc dispatchThreadgroups:MTLSizeMake(hist_tgs, 1, 1) threadsPerThreadgroup:tg256];
        } else if (use_smem16) {
          [enc setComputePipelineState:pso_even_smem16_gh_ch];
          [enc setBuffer:tiled_buf offset:0 atIndex:0];
          [enc setBuffer:col_buf offset:0 atIndex:1];
          [enc setBuffer:gh_buf offset:0 atIndex:2];
          [enc setBuffer:packed_buf offset:0 atIndex:3];
          [enc setBuffer:indices_buf offset:0 atIndex:4];
          [enc setBuffer:leaf_ids_buf offset:0 atIndex:5];
          [enc setBuffer:active_feats_buf offset:0 atIndex:6];
          [enc setBuffer:hist_even_gh_buf offset:0 atIndex:7];
          [enc setBuffer:whole_meta_buf offset:0 atIndex:8];
          [enc setBytes:&hp length:sizeof(hp) atIndex:9];
          [enc dispatchThreadgroups:MTLSizeMake(hist_tgs, 1, 1) threadsPerThreadgroup:tg256];
        } else if (use_smem8) {
          [enc setComputePipelineState:pso_even_smem_gh_vh];
          [enc setBuffer:tiled_buf offset:0 atIndex:0];
          [enc setBuffer:col_buf offset:0 atIndex:1];
          [enc setBuffer:gh_buf offset:0 atIndex:2];
          [enc setBuffer:packed_buf offset:0 atIndex:3];
          [enc setBuffer:indices_buf offset:0 atIndex:4];
          [enc setBuffer:leaf_ids_buf offset:0 atIndex:5];
          [enc setBuffer:active_feats_buf offset:0 atIndex:6];
          [enc setBuffer:hist_even_gh_buf offset:0 atIndex:7];
          [enc setBuffer:even_c_bind offset:0 atIndex:8];
          [enc setBuffer:whole_meta_buf offset:0 atIndex:9];
          [enc setBytes:&hp length:sizeof(hp) atIndex:10];
          [enc dispatchThreadgroups:MTLSizeMake(hist_tgs, 1, 1) threadsPerThreadgroup:tg256];
        } else {
          [enc setComputePipelineState:pso_even_global_gh];
          [enc setBuffer:tiled_buf offset:0 atIndex:0];
          [enc setBuffer:col_buf offset:0 atIndex:1];
          [enc setBuffer:gh_buf offset:0 atIndex:2];
          [enc setBuffer:packed_buf offset:0 atIndex:3];
          [enc setBuffer:indices_buf offset:0 atIndex:4];
          [enc setBuffer:leaf_ids_buf offset:0 atIndex:5];
          [enc setBuffer:active_feats_buf offset:0 atIndex:6];
          [enc setBuffer:hist_even_gh_buf offset:0 atIndex:7];
          [enc setBuffer:even_c_bind offset:0 atIndex:8];
          [enc setBuffer:whole_meta_buf offset:0 atIndex:9];
          [enc setBytes:&hp length:sizeof(hp) atIndex:10];
          [enc dispatchThreadgroups:MTLSizeMake(hist_tgs, 1, 1) threadsPerThreadgroup:tg256];
        }

        // 2c. Fused prefix scan + parent-child subtraction + numerical oblivious split finding
        OblivSplitParams sp = sp_base;
        sp.num_level_leaves = L;
        sp.depth = static_cast<uint32_t>(d);
        sp.check_stopped = (d > 0) ? 1u : 0u;
        [enc setComputePipelineState:pso_find_pingpong_gh];
        [enc setBuffer:feat_meta_buf offset:0 atIndex:0];
        [enc setBuffer:active_feats_buf offset:0 atIndex:1];
        [enc setBuffer:hist_even_gh_buf offset:0 atIndex:2];
        [enc setBuffer:even_c_bind offset:0 atIndex:3];
        [enc setBuffer:prev_gh_buf offset:0 atIndex:4];
        [enc setBuffer:prev_c_buf offset:0 atIndex:5];
        [enc setBuffer:cur_gh_buf offset:0 atIndex:6];
        [enc setBuffer:cur_c_buf offset:0 atIndex:7];
        [enc setBuffer:cur_leaves_buf offset:0 atIndex:8];
        [enc setBuffer:feat_best_buf offset:0 atIndex:9];
        [enc setBuffer:whole_meta_buf offset:0 atIndex:10];
        [enc setBytes:&sp length:sizeof(sp) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(num_active, 1, 1) threadsPerThreadgroup:tg256];

        std::swap(prev_gh_buf, cur_gh_buf);
        std::swap(prev_c_buf, cur_c_buf);

        // 2d. Select single global best level split & zero next-level leaf accumulators
        [enc setComputePipelineState:pso_select_best];
        [enc setBuffer:feat_best_buf offset:0 atIndex:0];
        [enc setBuffer:level_splits_buf offset:0 atIndex:1];
        [enc setBuffer:whole_meta_buf offset:0 atIndex:2];
        [enc setBuffer:next_qg_buf offset:0 atIndex:3];
        [enc setBuffer:next_qh_buf offset:0 atIndex:4];
        [enc setBuffer:next_c_buf offset:0 atIndex:5];
        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:tg256];

        // 2e. Update leaf_ids[i] = (leaf_ids[i] << 1) | go_right and accumulate child sums
        OblivUpdateParams up{};
        up.n_used = static_cast<uint32_t>(ctx.n_used);
        up.n_pad = ctx.n_pad;
        up.num_level_leaves = L;
        up.next_num_leaves = L * 2u;
        up.has_bag = ctx.has_bag ? 1u : 0u;
        up.gh_by_pos = ctx.gh_by_pos ? 1u : 0u;
        up.use_packed16 = ctx.use_packed16 ? 1u : 0u;
        up.const_hess = ctx.is_constant_hessian ? 1u : 0u;
        up.use_col_bins = ctx.has_col_bins ? 1u : 0u;
        up.depth = static_cast<uint32_t>(d);
        up.check_stopped = 1u;
        up.cat_bitset_len = 0u;

        [enc setComputePipelineState:pso_update_i32];
        [enc setBuffer:tiled_buf offset:0 atIndex:0];
        [enc setBuffer:col_buf offset:0 atIndex:1];
        [enc setBuffer:gh_buf offset:0 atIndex:2];
        [enc setBuffer:packed_buf offset:0 atIndex:3];
        [enc setBuffer:indices_buf offset:0 atIndex:4];
        [enc setBuffer:feat_meta_buf offset:0 atIndex:5];
        [enc setBuffer:level_splits_buf offset:0 atIndex:6];
        [enc setBuffer:dummy_buf offset:0 atIndex:7];
        [enc setBuffer:leaf_ids_buf offset:0 atIndex:8];
        [enc setBuffer:next_qg_buf offset:0 atIndex:9];
        [enc setBuffer:next_qh_buf offset:0 atIndex:10];
        [enc setBuffer:next_c_buf offset:0 atIndex:11];
        [enc setBuffer:whole_meta_buf offset:0 atIndex:12];
        [enc setBytes:&up length:sizeof(up) atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(upd_tgs, 1, 1) threadsPerThreadgroup:tg256];

        // 2f. Compute next-level outputs/gains and snapshot sums for host Tree construction
        [enc setComputePipelineState:pso_finalize_level];
        [enc setBuffer:cur_leaves_buf offset:0 atIndex:0];
        [enc setBuffer:next_qg_buf offset:0 atIndex:1];
        [enc setBuffer:next_qh_buf offset:0 atIndex:2];
        [enc setBuffer:next_c_buf offset:0 atIndex:3];
        [enc setBuffer:next_leaves_buf offset:0 atIndex:4];
        [enc setBuffer:all_level_qg_buf offset:0 atIndex:5];
        [enc setBuffer:all_level_qh_buf offset:0 atIndex:6];
        [enc setBuffer:all_level_c_buf offset:0 atIndex:7];
        [enc setBuffer:whole_meta_buf offset:0 atIndex:8];
        [enc setBytes:&sp length:sizeof(sp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:tg256];

        std::swap(cur_leaves_buf, next_leaves_buf);
      }

      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status == MTLCommandBufferStatusError) {
        Log::Fatal("MetalObliviousTreeTrainer: single-CB error: %s",
                   cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
      }
    }
    if (ctx.profile_enabled) {
      if (ctx.prof_gpu_cb_us != nullptr) *ctx.prof_gpu_cb_us += ElapsedUs(t_cb0);
      if (ctx.prof_cb_count != nullptr) (*ctx.prof_cb_count)++;
    }

    // 3. Materialize exact symmetric Tree on host from unified-memory readout (zero copy!).
    const auto* meta = reinterpret_cast<const OblivWholeMeta*>(whole_meta_buf.contents);
    const auto* splits = reinterpret_cast<const OblivFeatureBest*>(level_splits_buf.contents);
    const auto* all_qg = reinterpret_cast<const int64_t*>(all_level_qg_buf.contents);
    const auto* all_qh = reinterpret_cast<const int64_t*>(all_level_qh_buf.contents);
    const auto* all_c = reinterpret_cast<const uint32_t*>(all_level_c_buf.contents);

    const int actual_depth = static_cast<int>(meta->actual_depth);
    const double l1 = ctx.config->lambda_l1;
    const double l2 = ctx.config->lambda_l2;
    const double max_d = ctx.config->max_delta_step;
    const double ps = ctx.config->path_smooth;

    const int64_t root_qg_i = static_cast<int64_t>(*reinterpret_cast<const int32_t*>(root_qg_buf.contents));
    const int64_t root_qh_i = static_cast<int64_t>(*reinterpret_cast<const int32_t*>(root_qh_buf.contents));
    const double root_g = static_cast<double>(root_qg_i) * ctx.inv_scale_g;
    const double root_h = static_cast<double>(root_qh_i) * ctx.inv_scale_h;
    const double root_out = ObliviousLeafOutputHost(root_g, root_h, ctx.n_used, 0.0, l1, l2, max_d, 0.0);
    const double root_gain = ObliviousLeafGainHost(root_g, root_h, ctx.n_used, 0.0, l1, l2, max_d, 0.0);
    tree->SetLeafOutput(0, root_out);

    bit_to_tree_leaf = {0};
    std::vector<double> cur_out = {root_out};
    std::vector<double> cur_gain = {root_gain};

    for (int d = 0; d < actual_depth; ++d) {
      const OblivFeatureBest& sp = splits[d];
      const int num_level_leaves = 1 << d;
      const int next_num_leaves = num_level_leaves * 2;
      const size_t level_off = static_cast<size_t>((1u << (d + 1)) - 2u);
      const double threshold_double = ctx.train_data->RealThreshold(sp.inner_feat, sp.threshold);
      const MissingType best_mt = ctx.train_data->FeatureBinMapper(sp.inner_feat)->missing_type();
      const bool def_left = (sp.default_left != 0u);

      std::vector<int32_t> next_bit_to_tree_leaf(static_cast<size_t>(next_num_leaves), 0);
      std::vector<double> next_out(static_cast<size_t>(next_num_leaves), 0.0);
      std::vector<double> next_gain(static_cast<size_t>(next_num_leaves), 0.0);

      for (int u = 0; u < num_level_leaves; ++u) {
        const size_t left_b = static_cast<size_t>(2 * u);
        const size_t right_b = static_cast<size_t>(2 * u + 1);
        const double lg = static_cast<double>(all_qg[level_off + left_b]) * ctx.inv_scale_g;
        const double lh = static_cast<double>(all_qh[level_off + left_b]) * ctx.inv_scale_h;
        const data_size_t lc = static_cast<data_size_t>(all_c[level_off + left_b]);
        const double rg = static_cast<double>(all_qg[level_off + right_b]) * ctx.inv_scale_g;
        const double rh = static_cast<double>(all_qh[level_off + right_b]) * ctx.inv_scale_h;
        const data_size_t rc = static_cast<data_size_t>(all_c[level_off + right_b]);

        const double pout = cur_out[static_cast<size_t>(u)];
        const double pgain = cur_gain[static_cast<size_t>(u)];
        const double lout = ObliviousLeafOutputHost(lg, lh, lc, pout, l1, l2, max_d, ps);
        const double rout = ObliviousLeafOutputHost(rg, rh, rc, pout, l1, l2, max_d, ps);
        const double lgain_val = ObliviousLeafGainHost(lg, lh, lc, pout, l1, l2, max_d, ps);
        const double rgain_val = ObliviousLeafGainHost(rg, rh, rc, pout, l1, l2, max_d, ps);
        const float node_gain = static_cast<float>(
            (lc > 0 && rc > 0) ? std::max(0.0, lgain_val + rgain_val - pgain) : 0.0);

        const int32_t tree_leaf_l = bit_to_tree_leaf[static_cast<size_t>(u)];
        const int32_t tree_leaf_r = tree->Split(
            tree_leaf_l, sp.inner_feat, sp.real_feat, sp.threshold, threshold_double,
            lout, rout, lc, rc, lh, rh, node_gain, best_mt, def_left);

        next_bit_to_tree_leaf[left_b] = tree_leaf_l;
        next_bit_to_tree_leaf[right_b] = tree_leaf_r;
        next_out[left_b] = lout;
        next_out[right_b] = rout;
        next_gain[left_b] = lgain_val;
        next_gain[right_b] = rgain_val;
      }

      bit_to_tree_leaf.swap(next_bit_to_tree_leaf);
      cur_out.swap(next_out);
      cur_gain.swap(next_gain);
    }

    if (ctx.config->use_quantized_grad && ctx.config->quant_train_renew_leaf) {
      RenewQuantizedLeavesHost(ctx, tree);
    }
    if (out_actual_depth != nullptr) {
      *out_actual_depth = actual_depth;
    }
  }

  void TrainHybridLevelByLevel(const MetalObliviousContext& ctx, Tree* tree, int target_depth, int* out_actual_depth) {
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue;
    id<MTLBuffer> tiled_buf = (ctx.tiled_bins_buf != nullptr) ? (__bridge id<MTLBuffer>)ctx.tiled_bins_buf : dummy_buf;
    id<MTLBuffer> col_buf = (ctx.has_col_bins && ctx.col_bins_buf != nullptr)
                                ? (__bridge id<MTLBuffer>)ctx.col_bins_buf
                                : dummy_buf;
    id<MTLBuffer> gh_buf = (__bridge id<MTLBuffer>)ctx.gh_buf;
    id<MTLBuffer> packed_buf = (__bridge id<MTLBuffer>)ctx.packed_gh_buf;
    id<MTLBuffer> indices_buf = (ctx.has_bag && ctx.indices_buf != nullptr)
                                    ? (__bridge id<MTLBuffer>)ctx.indices_buf
                                    : dummy_buf;

    const bool cegb_on = (ctx.oblivious_cegb != nullptr &&
                          (ctx.oblivious_cegb->IsActive() || ctx.oblivious_cegb->TrackLazyHistory()));
    const data_size_t* cegb_used_ptr = ctx.has_bag ? ctx.indices_ptr : nullptr;
    if (cegb_on) {
      ctx.oblivious_cegb->BeginTree(cegb_used_ptr, ctx.n_used);
    }

    // Initialize leaf_ids[0..n_used) = 0 and compute exact quantized root (qg, qh).
    uint16_t* leaf_ids_ptr = reinterpret_cast<uint16_t*>(leaf_ids_buf.contents);
    int64_t root_qg_i = 0;
    int64_t root_qh_i = 0;
    {
      const int nthreads = (ctx.n_used >= 4096) ? std::max(1, OMP_NUM_THREADS()) : 1;
      std::vector<int64_t> t_qg(static_cast<size_t>(nthreads), 0);
      std::vector<int64_t> t_qh(static_cast<size_t>(nthreads), 0);
      int actual_nt = 1;
      #pragma omp parallel num_threads(nthreads)
      {
        const int tid = omp_get_thread_num();
        const int nt = omp_get_num_threads();
        if (tid == 0) actual_nt = nt;
        const data_size_t s = static_cast<data_size_t>((static_cast<int64_t>(tid) * ctx.n_used) / nt);
        const data_size_t e = static_cast<data_size_t>((static_cast<int64_t>(tid + 1) * ctx.n_used) / nt);
        int64_t lqg = 0, lqh = 0;
        for (data_size_t i = s; i < e; ++i) {
          leaf_ids_ptr[i] = 0u;
          const data_size_t row = ctx.has_bag ? ctx.indices_ptr[i] : i;
          const data_size_t idx = ctx.gh_by_pos ? i : row;
          if (ctx.use_packed16) {
            const uint32_t pk = ctx.packed_gh_ptr[idx];
            const int32_t g = static_cast<int32_t>(static_cast<int16_t>(pk & 0xFFFFu));
            const int32_t h = ctx.is_constant_hessian
                                  ? 1
                                  : static_cast<int32_t>((pk - static_cast<uint32_t>(g)) >> 16);
            lqg += g;
            lqh += h;
          } else {
            lqg += ctx.gh_ptr[2 * idx];
            lqh += ctx.is_constant_hessian ? 1 : ctx.gh_ptr[2 * idx + 1];
          }
        }
        t_qg[static_cast<size_t>(tid)] = lqg;
        t_qh[static_cast<size_t>(tid)] = lqh;
      }
      for (int t = 0; t < actual_nt; ++t) {
        root_qg_i += t_qg[static_cast<size_t>(t)];
        root_qh_i += t_qh[static_cast<size_t>(t)];
      }
    }

    const double l1 = ctx.config->lambda_l1;
    const double l2 = ctx.config->lambda_l2;
    const double max_d = ctx.config->max_delta_step;
    const double ps = ctx.config->path_smooth;

    const double root_g = static_cast<double>(root_qg_i) * ctx.inv_scale_g;
    const double root_h = static_cast<double>(root_qh_i) * ctx.inv_scale_h;
    const double root_out = ObliviousLeafOutputHost(root_g, root_h, ctx.n_used, 0.0, l1, l2, max_d, 0.0);
    const double root_gain = ObliviousLeafGainHost(root_g, root_h, ctx.n_used, 0.0, l1, l2, max_d, 0.0);
    tree->SetLeafOutput(0, root_out);

    std::vector<int64_t> cur_qg = {root_qg_i};
    std::vector<int64_t> cur_qh = {root_qh_i};
    std::vector<double> cur_g = {root_g};
    std::vector<double> cur_h = {root_h};
    std::vector<data_size_t> cur_c = {ctx.n_used};
    std::vector<double> cur_out = {root_out};
    std::vector<double> cur_gain = {root_gain};
    bit_to_tree_leaf = {0};

    float inv_g_hi = 0.0f, inv_g_lo = 0.0f, inv_h_hi = 0.0f, inv_h_lo = 0.0f;
    DoubleToDD(ctx.inv_scale_g, &inv_g_hi, &inv_g_lo);
    DoubleToDD(ctx.inv_scale_h, &inv_h_hi, &inv_h_lo);

    // Map inner_feat -> index into ctx.wide_feats / ctx.wide_cols
    std::vector<int> inner_to_wide(static_cast<size_t>(std::max(1, ctx.train_data->num_features())), -1);
    for (size_t wi = 0; wi < ctx.wide_feats->size(); ++wi) {
      inner_to_wide[static_cast<size_t>((*ctx.wide_feats)[wi])] = static_cast<int>(wi);
    }

    int actual_depth = 0;
    const uint32_t upd_tgs = std::min<uint32_t>(
        256u, std::max<uint32_t>(1u, (static_cast<uint32_t>(ctx.n_used) + 2047u) / 2048u));

    for (int d = 0; d < target_depth; ++d) {
      const int num_level_leaves = 1 << d;
      bool any_splittable = false;
      for (int u = 0; u < num_level_leaves; ++u) {
        if (cur_c[static_cast<size_t>(u)] >= 2 * ctx.config->min_data_in_leaf) {
          any_splittable = true;
          break;
        }
      }
      if (!any_splittable) break;

      // Per-level feature subsampling (feature_fraction_bylevel and feature_fraction_bynode).
      if (ctx.col_sampler->level_sampling()) {
        ctx.col_sampler->GetByObliviousLevel(d, &bynode_feat_scratch);
      }
      const std::vector<int8_t>& level_mask =
          ctx.col_sampler->level_sampling() ? bynode_feat_scratch
          : (ctx.config->feature_fraction_bynode < 1.0 - kEpsilon)
              ? ctx.col_sampler->GetByNode(tree, bit_to_tree_leaf[0], &bynode_feat_scratch)
              : *ctx.is_feat_used;

      std::vector<uint32_t> level_gpu_feats;
      level_gpu_feats.reserve(ctx.active_gpu_feats->size());
      for (uint32_t gf : *ctx.active_gpu_feats) {
        const int inner_f = (*ctx.gpu_to_feat)[gf];
        if (level_mask[static_cast<size_t>(inner_f)]) {
          level_gpu_feats.push_back(gf);
        }
      }

      std::vector<int> level_wide_feats;
      for (int wf : *ctx.active_wide_feats) {
        if (level_mask[static_cast<size_t>(wf)]) {
          level_wide_feats.push_back(wf);
        }
      }

      OblivHostCandidate best;

      // Upload current leaf stats to GPU buffer leaves_a_buf
      if (!level_gpu_feats.empty()) {
        auto* d_leaves = reinterpret_cast<OblivLeafStat*>(leaves_a_buf.contents);
        for (int u = 0; u < num_level_leaves; ++u) {
          d_leaves[u].qg = cur_qg[static_cast<size_t>(u)];
          d_leaves[u].qh = cur_qh[static_cast<size_t>(u)];
          DoubleToDD(cur_out[static_cast<size_t>(u)], &d_leaves[u].out_hi, &d_leaves[u].out_lo);
          DoubleToDD(cur_gain[static_cast<size_t>(u)], &d_leaves[u].gain_hi, &d_leaves[u].gain_lo);
          d_leaves[u].count = static_cast<uint32_t>(cur_c[static_cast<size_t>(u)]);
          d_leaves[u].pad0 = 0u;
          d_leaves[u].pad1 = 0u;
          d_leaves[u].pad2 = 0u;
        }

        // Determine feature chunk size to keep histogram buffers <= kMaxHybridChunkBytes
        const size_t bytes_per_slot =
            ctx.use_i32_hist
                ? (ctx.is_constant_hessian ? 8ULL : 12ULL)
                : (ctx.is_constant_hessian ? 16ULL : 20ULL);
        const size_t bytes_per_feat = static_cast<size_t>(num_level_leaves) * 256ULL * bytes_per_slot;
        const size_t max_chunk_feats = std::max<size_t>(1ULL, kMaxHybridChunkBytes / std::max<size_t>(1ULL, bytes_per_feat));

        const auto* feat_metas = reinterpret_cast<const OblivFeatMeta*>(feat_meta_buf.contents);
        size_t cursor = 0;
        while (cursor < level_gpu_feats.size()) {
          const uint32_t chunk_n = static_cast<uint32_t>(
              std::min<size_t>(max_chunk_feats, level_gpu_feats.size() - cursor));
          const size_t chunk_slots = static_cast<size_t>(chunk_n) * static_cast<size_t>(num_level_leaves) * 256ULL;
          const size_t chunk_u32_bytes = ((chunk_slots + 3ULL) & ~3ULL) * sizeof(uint32_t);

          EnsureSharedBuf(dev, active_feats_buf, static_cast<size_t>(chunk_n) * sizeof(uint32_t));
          std::memcpy(active_feats_buf.contents, level_gpu_feats.data() + cursor,
                      static_cast<size_t>(chunk_n) * sizeof(uint32_t));
          EnsureSharedBuf(dev, feat_best_buf, static_cast<size_t>(chunk_n) * sizeof(OblivFeatureBest));
          EnsureSharedBuf(dev, hist_g_buf, chunk_u32_bytes);
          EnsureSharedBuf(dev, hist_h_buf, chunk_u32_bytes);
          if (!ctx.use_i32_hist) {
            EnsureSharedBuf(dev, hist_g_hi_buf, chunk_u32_bytes);
            EnsureSharedBuf(dev, hist_h_hi_buf, chunk_u32_bytes);
          }
          if (!ctx.is_constant_hessian) {
            EnsureSharedBuf(dev, hist_c_buf, chunk_u32_bytes);
          }
          id<MTLBuffer> hist_c_bind = ctx.is_constant_hessian ? dummy_buf : hist_c_buf;

          bool chunk_contiguous = (chunk_n == ctx.gpu_num_features && cursor == 0);
          if (chunk_contiguous) {
            for (uint32_t i = 0; i < chunk_n; ++i) {
              if (level_gpu_feats[i] != i) {
                chunk_contiguous = false;
                break;
              }
            }
          }

          OblivSplitParams sp{};
          sp.num_active = chunk_n;
          sp.num_level_leaves = static_cast<uint32_t>(num_level_leaves);
          sp.min_data_in_leaf = static_cast<uint32_t>(std::max<data_size_t>(1, ctx.config->min_data_in_leaf));
          sp.const_hess = ctx.is_constant_hessian ? 1u : 0u;
          sp.use_i32_hist = ctx.use_i32_hist ? 1u : 0u;
          sp.extra_trees = ctx.config->extra_trees ? 1u : 0u;
          sp.extra_seed = static_cast<uint32_t>(ctx.config->extra_seed);
          sp.depth = static_cast<uint32_t>(d);
          sp.tree_idx_lo = static_cast<uint32_t>(ctx.tree_idx & 0xFFFFFFFFULL);
          sp.tree_idx_hi = static_cast<uint32_t>(ctx.tree_idx >> 32);
          sp.check_stopped = 0u;
          sp.target_depth = static_cast<uint32_t>(target_depth);
          sp.inv_scale_g_hi = inv_g_hi;
          sp.inv_scale_g_lo = inv_g_lo;
          sp.inv_scale_h_hi = inv_h_hi;
          sp.inv_scale_h_lo = inv_h_lo;
          sp.lambda_l1 = static_cast<float>(l1);
          sp.lambda_l2 = static_cast<float>(l2);
          sp.max_delta_step = static_cast<float>(max_d);
          sp.path_smooth = static_cast<float>(ps);
          sp.min_sum_hess = static_cast<float>(ctx.config->min_sum_hessian_in_leaf);
          sp.min_gain_to_split = static_cast<float>(ctx.config->min_gain_to_split);

          auto t_cb0 = ctx.profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
          @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            const MTLSize tg256 = MTLSizeMake(256, 1, 1);

            const uint32_t L = static_cast<uint32_t>(num_level_leaves);
            const bool smem_avail = ctx.is_constant_hessian ? smem_ch_ok : smem_vh_ok;
            const bool use_smem = ctx.use_i32_hist && (L <= 8u) && smem_avail;
            const uint32_t f_tile = use_smem ? (8u >> d) : 8u;
            const uint32_t num_ft = (chunk_n + f_tile - 1u) / f_tile;
            uint32_t blocks_per_tile = 1u;
            if (use_smem) {
              const uint32_t max_b = std::max<uint32_t>(1u, static_cast<uint32_t>(ctx.n_used) / 2048u);
              blocks_per_tile = std::min<uint32_t>(
                  std::min<uint32_t>(32u, max_b),
                  std::max<uint32_t>(1u, (256u + num_ft - 1u) / num_ft));
            } else {
              const uint32_t max_b = std::max<uint32_t>(1u, static_cast<uint32_t>(ctx.n_used) / 1024u);
              blocks_per_tile = std::min<uint32_t>(
                  std::min<uint32_t>(64u, max_b),
                  std::max<uint32_t>(1u, (320u + num_ft - 1u) / num_ft));
            }

            if (!use_smem || blocks_per_tile > 1u) {
              OblivZeroParams zp{};
              zp.num_vec4 = static_cast<uint32_t>((chunk_slots + 3ULL) >> 2);
              zp.zero_c = ctx.is_constant_hessian ? 0u : 1u;
              zp.check_stopped = 0u;
              const uint32_t z_tgs = std::min<uint32_t>(512u, std::max<uint32_t>(1u, (zp.num_vec4 + 255u) / 256u));
              if (ctx.use_i32_hist) {
                [enc setComputePipelineState:pso_zero_i32];
                [enc setBuffer:hist_g_buf offset:0 atIndex:0];
                [enc setBuffer:hist_h_buf offset:0 atIndex:1];
                [enc setBuffer:hist_c_bind offset:0 atIndex:2];
                [enc setBuffer:whole_meta_buf offset:0 atIndex:3];
                [enc setBytes:&zp length:sizeof(zp) atIndex:4];
              } else {
                [enc setComputePipelineState:pso_zero_i64];
                [enc setBuffer:hist_g_buf offset:0 atIndex:0];
                [enc setBuffer:hist_g_hi_buf offset:0 atIndex:1];
                [enc setBuffer:hist_h_buf offset:0 atIndex:2];
                [enc setBuffer:hist_h_hi_buf offset:0 atIndex:3];
                [enc setBuffer:hist_c_bind offset:0 atIndex:4];
                [enc setBytes:&zp length:sizeof(zp) atIndex:5];
              }
              [enc dispatchThreadgroups:MTLSizeMake(z_tgs, 1, 1) threadsPerThreadgroup:tg256];
            }

            OblivHistParams hp{};
            hp.n_used = static_cast<uint32_t>(ctx.n_used);
            hp.n_pad = ctx.n_pad;
            hp.num_active = chunk_n;
            hp.num_level_leaves = L;
            hp.blocks_per_tile = blocks_per_tile;
            hp.feat_tile = f_tile;
            hp.has_bag = ctx.has_bag ? 1u : 0u;
            hp.gh_by_pos = ctx.gh_by_pos ? 1u : 0u;
            hp.use_packed16 = ctx.use_packed16 ? 1u : 0u;
            hp.const_hess = ctx.is_constant_hessian ? 1u : 0u;
            hp.use_col_bins = ctx.has_col_bins ? 1u : 0u;
            hp.contiguous_feats = chunk_contiguous ? 1u : 0u;
            hp.depth = static_cast<uint32_t>(d);
            hp.check_stopped = 0u;

            const uint32_t hist_tgs = num_ft * blocks_per_tile;
            if (ctx.use_i32_hist) {
              if (use_smem && ctx.is_constant_hessian) {
                [enc setComputePipelineState:pso_hist_smem_ch];
                [enc setBuffer:tiled_buf offset:0 atIndex:0];
                [enc setBuffer:col_buf offset:0 atIndex:1];
                [enc setBuffer:gh_buf offset:0 atIndex:2];
                [enc setBuffer:packed_buf offset:0 atIndex:3];
                [enc setBuffer:indices_buf offset:0 atIndex:4];
                [enc setBuffer:leaf_ids_buf offset:0 atIndex:5];
                [enc setBuffer:active_feats_buf offset:0 atIndex:6];
                [enc setBuffer:hist_g_buf offset:0 atIndex:7];
                [enc setBuffer:hist_h_buf offset:0 atIndex:8];
                [enc setBuffer:whole_meta_buf offset:0 atIndex:9];
                [enc setBytes:&hp length:sizeof(hp) atIndex:10];
              } else if (use_smem) {
                [enc setComputePipelineState:pso_hist_smem_vh];
                [enc setBuffer:tiled_buf offset:0 atIndex:0];
                [enc setBuffer:col_buf offset:0 atIndex:1];
                [enc setBuffer:gh_buf offset:0 atIndex:2];
                [enc setBuffer:packed_buf offset:0 atIndex:3];
                [enc setBuffer:indices_buf offset:0 atIndex:4];
                [enc setBuffer:leaf_ids_buf offset:0 atIndex:5];
                [enc setBuffer:active_feats_buf offset:0 atIndex:6];
                [enc setBuffer:hist_g_buf offset:0 atIndex:7];
                [enc setBuffer:hist_h_buf offset:0 atIndex:8];
                [enc setBuffer:hist_c_bind offset:0 atIndex:9];
                [enc setBuffer:whole_meta_buf offset:0 atIndex:10];
                [enc setBytes:&hp length:sizeof(hp) atIndex:11];
              } else {
                [enc setComputePipelineState:pso_hist_global_i32];
                [enc setBuffer:tiled_buf offset:0 atIndex:0];
                [enc setBuffer:col_buf offset:0 atIndex:1];
                [enc setBuffer:gh_buf offset:0 atIndex:2];
                [enc setBuffer:packed_buf offset:0 atIndex:3];
                [enc setBuffer:indices_buf offset:0 atIndex:4];
                [enc setBuffer:leaf_ids_buf offset:0 atIndex:5];
                [enc setBuffer:active_feats_buf offset:0 atIndex:6];
                [enc setBuffer:hist_g_buf offset:0 atIndex:7];
                [enc setBuffer:hist_h_buf offset:0 atIndex:8];
                [enc setBuffer:hist_c_bind offset:0 atIndex:9];
                [enc setBuffer:whole_meta_buf offset:0 atIndex:10];
                [enc setBytes:&hp length:sizeof(hp) atIndex:11];
              }
              [enc dispatchThreadgroups:MTLSizeMake(hist_tgs, 1, 1) threadsPerThreadgroup:tg256];

              [enc setComputePipelineState:pso_find_num_i32];
              [enc setBuffer:feat_meta_buf offset:0 atIndex:0];
              [enc setBuffer:active_feats_buf offset:0 atIndex:1];
              [enc setBuffer:hist_g_buf offset:0 atIndex:2];
              [enc setBuffer:hist_h_buf offset:0 atIndex:3];
              [enc setBuffer:hist_c_bind offset:0 atIndex:4];
              [enc setBuffer:leaves_a_buf offset:0 atIndex:5];
              [enc setBuffer:feat_best_buf offset:0 atIndex:6];
              [enc setBuffer:whole_meta_buf offset:0 atIndex:7];
              [enc setBytes:&sp length:sizeof(sp) atIndex:8];
              [enc dispatchThreadgroups:MTLSizeMake(chunk_n, 1, 1) threadsPerThreadgroup:tg256];
            } else {
              [enc setComputePipelineState:pso_hist_i64];
              [enc setBuffer:tiled_buf offset:0 atIndex:0];
              [enc setBuffer:col_buf offset:0 atIndex:1];
              [enc setBuffer:gh_buf offset:0 atIndex:2];
              [enc setBuffer:indices_buf offset:0 atIndex:3];
              [enc setBuffer:leaf_ids_buf offset:0 atIndex:4];
              [enc setBuffer:active_feats_buf offset:0 atIndex:5];
              [enc setBuffer:hist_g_buf offset:0 atIndex:6];
              [enc setBuffer:hist_g_hi_buf offset:0 atIndex:7];
              [enc setBuffer:hist_h_buf offset:0 atIndex:8];
              [enc setBuffer:hist_h_hi_buf offset:0 atIndex:9];
              [enc setBuffer:hist_c_bind offset:0 atIndex:10];
              [enc setBytes:&hp length:sizeof(hp) atIndex:11];
              [enc dispatchThreadgroups:MTLSizeMake(hist_tgs, 1, 1) threadsPerThreadgroup:tg256];

              [enc setComputePipelineState:pso_find_num_i64];
              [enc setBuffer:feat_meta_buf offset:0 atIndex:0];
              [enc setBuffer:active_feats_buf offset:0 atIndex:1];
              [enc setBuffer:hist_g_buf offset:0 atIndex:2];
              [enc setBuffer:hist_g_hi_buf offset:0 atIndex:3];
              [enc setBuffer:hist_h_buf offset:0 atIndex:4];
              [enc setBuffer:hist_h_hi_buf offset:0 atIndex:5];
              [enc setBuffer:hist_c_bind offset:0 atIndex:6];
              [enc setBuffer:leaves_a_buf offset:0 atIndex:7];
              [enc setBuffer:feat_best_buf offset:0 atIndex:8];
              [enc setBytes:&sp length:sizeof(sp) atIndex:9];
              [enc dispatchThreadgroups:MTLSizeMake(chunk_n, 1, 1) threadsPerThreadgroup:tg256];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
              Log::Fatal("MetalObliviousTreeTrainer: hybrid CB error: %s",
                         cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
            }
          }
          if (ctx.profile_enabled) {
            if (ctx.prof_gpu_cb_us != nullptr) *ctx.prof_gpu_cb_us += ElapsedUs(t_cb0);
            if (ctx.prof_cb_count != nullptr) (*ctx.prof_cb_count)++;
          }

          // Reduce numerical GPU results and score any categorical features from raw unified-memory histograms.
          const auto* fb_arr = reinterpret_cast<const OblivFeatureBest*>(feat_best_buf.contents);
          const auto* hg32 = reinterpret_cast<const int32_t*>(hist_g_buf.contents);
          const auto* hh32 = reinterpret_cast<const int32_t*>(hist_h_buf.contents);
          const auto* hg_lo = reinterpret_cast<const uint32_t*>(hist_g_buf.contents);
          const auto* hg_hi = (!ctx.use_i32_hist) ? reinterpret_cast<const uint32_t*>(hist_g_hi_buf.contents) : nullptr;
          const auto* hh_lo = reinterpret_cast<const uint32_t*>(hist_h_buf.contents);
          const auto* hh_hi = (!ctx.use_i32_hist) ? reinterpret_cast<const uint32_t*>(hist_h_hi_buf.contents) : nullptr;
          const auto* hc32 = (!ctx.is_constant_hessian) ? reinterpret_cast<const uint32_t*>(hist_c_buf.contents) : nullptr;

          std::vector<double> cat_bg;
          std::vector<double> cat_bh;
          std::vector<data_size_t> cat_bc;

          for (uint32_t i = 0; i < chunk_n; ++i) {
            const uint32_t gf = level_gpu_feats[cursor + i];
            const OblivFeatMeta& fm = feat_metas[gf];
            const double feat_pen = (ctx.oblivious_cegb != nullptr)
                                        ? ctx.oblivious_cegb->PenaltyForFeature(fm.real_feat)
                                        : 0.0;
            if (fm.is_categorical != 0u) {
              const int nb = static_cast<int>(fm.num_bin);
              const size_t total = static_cast<size_t>(num_level_leaves) * static_cast<size_t>(nb);
              cat_bg.resize(total);
              cat_bh.resize(total);
              cat_bc.resize(total);
              const size_t fbase = static_cast<size_t>(i) * static_cast<size_t>(num_level_leaves) * 256ULL;
              for (int u = 0; u < num_level_leaves; ++u) {
                const size_t src_u = fbase + static_cast<size_t>(u) * 256ULL;
                const size_t dst_u = static_cast<size_t>(u) * static_cast<size_t>(nb);
                for (int b = 0; b < nb; ++b) {
                  const size_t sidx = src_u + static_cast<size_t>(b);
                  int64_t qg = 0, qh = 0;
                  if (ctx.use_i32_hist) {
                    qg = hg32[sidx];
                    qh = hh32[sidx];
                  } else {
                    qg = static_cast<int64_t>((static_cast<uint64_t>(hg_hi[sidx]) << 32) | hg_lo[sidx]);
                    qh = static_cast<int64_t>((static_cast<uint64_t>(hh_hi[sidx]) << 32) | hh_lo[sidx]);
                  }
                  cat_bg[dst_u + static_cast<size_t>(b)] = static_cast<double>(qg) * ctx.inv_scale_g;
                  cat_bh[dst_u + static_cast<size_t>(b)] = static_cast<double>(qh) * ctx.inv_scale_h;
                  cat_bc[dst_u + static_cast<size_t>(b)] =
                      ctx.is_constant_hessian ? static_cast<data_size_t>(qh)
                                              : static_cast<data_size_t>(hc32[sidx]);
                }
              }
              ScoreCategoricalFromHostHist(
                  fm.inner_feat, fm.real_feat, static_cast<int>(gf), -1, nb, num_level_leaves,
                  cat_bg.data(), cat_bh.data(), cat_bc.data(),
                  cur_g, cur_h, cur_c, cur_out, cur_gain,
                  ctx.config, ctx.tree_idx, d, feat_pen, &best);
            } else if (fb_arr[i].valid != 0u) {
              const OblivFeatureBest& c = fb_arr[i];
              const double adj_g = DDToDouble(c.gain_hi, c.gain_lo) - feat_pen;
              if (adj_g > ctx.config->min_gain_to_split) {
                OblivHostCandidate cand;
                cand.inner_feature = c.inner_feat;
                cand.real_feature = c.real_feat;
                cand.gpu_feat = static_cast<int>(c.gpu_feat);
                cand.wide_idx = -1;
                cand.is_categorical = false;
                cand.threshold = c.threshold;
                cand.default_left = (c.default_left != 0u);
                cand.total_gain = adj_g;
                if (cand.BetterThan(best)) {
                  best = std::move(cand);
                }
              }
            }
          }
          cursor += chunk_n;
        }
      }

      // Score any active wide features (>256 bins) on CPU.
      if (!level_wide_feats.empty()) {
        const int n_wf = static_cast<int>(level_wide_feats.size());
        const int nthreads = std::min<int>(n_wf, std::max(1, OMP_NUM_THREADS()));
        std::vector<OblivHostCandidate> wide_best(static_cast<size_t>(nthreads));
        OMP_INIT_EX();
        #pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1)
        for (int wi_pos = 0; wi_pos < n_wf; ++wi_pos) {
          OMP_LOOP_EX_BEGIN();
          const int tid = omp_get_thread_num();
          const int inner_f = level_wide_feats[static_cast<size_t>(wi_pos)];
          const int wide_idx = inner_to_wide[static_cast<size_t>(inner_f)];
          const BinMapper* bm = ctx.train_data->FeatureBinMapper(inner_f);
          const int nb = bm->num_bin();
          if (nb <= 1) continue;
          const int real_f = ctx.train_data->RealFeatureIndex(inner_f);
          const uint32_t* col = (*ctx.wide_cols)[static_cast<size_t>(wide_idx)].data();
          const size_t total = static_cast<size_t>(num_level_leaves) * static_cast<size_t>(nb);
          std::vector<int64_t> w_qg(total, 0);
          std::vector<int64_t> w_qh(total, 0);
          std::vector<data_size_t> w_c(total, 0);

          for (data_size_t i = 0; i < ctx.n_used; ++i) {
            const data_size_t row = ctx.has_bag ? ctx.indices_ptr[i] : i;
            const uint32_t bin = col[row];
            const size_t slot = static_cast<size_t>(leaf_ids_ptr[i]) * static_cast<size_t>(nb) +
                                static_cast<size_t>(bin);
            const data_size_t gidx = ctx.gh_by_pos ? i : row;
            int32_t g = 0, h = 1;
            if (ctx.use_packed16) {
              const uint32_t pk = ctx.packed_gh_ptr[gidx];
              g = static_cast<int32_t>(static_cast<int16_t>(pk & 0xFFFFu));
              h = ctx.is_constant_hessian ? 1 : static_cast<int32_t>((pk - static_cast<uint32_t>(g)) >> 16);
            } else {
              g = ctx.gh_ptr[2 * gidx];
              h = ctx.is_constant_hessian ? 1 : ctx.gh_ptr[2 * gidx + 1];
            }
            w_qg[slot] += g;
            w_qh[slot] += h;
            w_c[slot] += 1;
          }
          std::vector<double> w_g(total), w_h(total);
          for (size_t s = 0; s < total; ++s) {
            w_g[s] = static_cast<double>(w_qg[s]) * ctx.inv_scale_g;
            w_h[s] = static_cast<double>(w_qh[s]) * ctx.inv_scale_h;
          }
          const double feat_pen = (ctx.oblivious_cegb != nullptr)
                                      ? ctx.oblivious_cegb->PenaltyForFeature(real_f)
                                      : 0.0;
          if (bm->bin_type() == BinType::NumericalBin) {
            ScoreNumericalFromHostHist(
                inner_f, real_f, -1, wide_idx, nb, bm->missing_type(), bm->GetDefaultBin(),
                num_level_leaves, w_g.data(), w_h.data(), w_c.data(),
                cur_g, cur_h, cur_c, cur_out, cur_gain,
                ctx.config, ctx.tree_idx, d, feat_pen, &wide_best[static_cast<size_t>(tid)]);
          } else {
            ScoreCategoricalFromHostHist(
                inner_f, real_f, -1, wide_idx, nb, num_level_leaves,
                w_g.data(), w_h.data(), w_c.data(),
                cur_g, cur_h, cur_c, cur_out, cur_gain,
                ctx.config, ctx.tree_idx, d, feat_pen, &wide_best[static_cast<size_t>(tid)]);
          }
          OMP_LOOP_EX_END();
        }
        OMP_THROW_EX();
        for (int t = 0; t < nthreads; ++t) {
          if (wide_best[static_cast<size_t>(t)].BetterThan(best)) {
            best = std::move(wide_best[static_cast<size_t>(t)]);
          }
        }
      }

      if (best.inner_feature < 0 || !(best.total_gain > ctx.config->min_gain_to_split)) {
        break;
      }

      const double level_pen = (ctx.oblivious_cegb != nullptr)
                                   ? ctx.oblivious_cegb->PenaltyForFeature(best.real_feature)
                                   : 0.0;
      if (cegb_on) {
        ctx.oblivious_cegb->OnSplitSelected(best.real_feature, cegb_used_ptr, ctx.n_used);
      }

      double threshold_double = 0.0;
      std::vector<uint32_t> cat_bitset_inner;
      std::vector<uint32_t> cat_bitset_real;
      if (!best.is_categorical) {
        threshold_double = ctx.train_data->RealThreshold(best.inner_feature, best.threshold);
      } else {
        cat_bitset_inner = Common::ConstructBitset(best.cat_bins.data(), static_cast<int>(best.cat_bins.size()));
        std::vector<int> real_cats(best.cat_bins.size());
        for (size_t i = 0; i < best.cat_bins.size(); ++i) {
          real_cats[i] = static_cast<int>(ctx.train_data->RealThreshold(best.inner_feature, best.cat_bins[i]));
        }
        cat_bitset_real = Common::ConstructBitset(real_cats.data(), static_cast<int>(real_cats.size()));
      }

      // Update leaf_ids[i] and compute exact next-level (qg, qh, c).
      const int next_num_leaves = num_level_leaves * 2;
      std::vector<int64_t> next_qg(static_cast<size_t>(next_num_leaves), 0);
      std::vector<int64_t> next_qh(static_cast<size_t>(next_num_leaves), 0);
      std::vector<data_size_t> next_c(static_cast<size_t>(next_num_leaves), 0);

      if (best.gpu_feat >= 0) {
        // Upload winning split into level_splits_buf[d] and update on GPU.
        auto* sp_arr = reinterpret_cast<OblivFeatureBest*>(level_splits_buf.contents);
        sp_arr[d].gpu_feat = static_cast<uint32_t>(best.gpu_feat);
        sp_arr[d].inner_feat = best.inner_feature;
        sp_arr[d].real_feat = best.real_feature;
        sp_arr[d].threshold = best.threshold;
        sp_arr[d].default_left = best.default_left ? 1u : 0u;
        sp_arr[d].valid = 1u;

        if (best.is_categorical && !cat_bitset_inner.empty()) {
          EnsureSharedBuf(dev, cat_bitset_buf, cat_bitset_inner.size() * sizeof(uint32_t));
          std::memcpy(cat_bitset_buf.contents, cat_bitset_inner.data(),
                      cat_bitset_inner.size() * sizeof(uint32_t));
        }

        std::memset(next_qg_buf.contents, 0, static_cast<size_t>(next_num_leaves) * sizeof(uint32_t));
        std::memset(next_qh_buf.contents, 0, static_cast<size_t>(next_num_leaves) * sizeof(uint32_t));
        std::memset(next_c_buf.contents, 0, static_cast<size_t>(next_num_leaves) * sizeof(uint32_t));
        if (!ctx.use_i32_hist) {
          std::memset(next_qg_hi_buf.contents, 0, static_cast<size_t>(next_num_leaves) * sizeof(uint32_t));
          std::memset(next_qh_hi_buf.contents, 0, static_cast<size_t>(next_num_leaves) * sizeof(uint32_t));
        }

        OblivUpdateParams up{};
        up.n_used = static_cast<uint32_t>(ctx.n_used);
        up.n_pad = ctx.n_pad;
        up.num_level_leaves = static_cast<uint32_t>(num_level_leaves);
        up.next_num_leaves = static_cast<uint32_t>(next_num_leaves);
        up.has_bag = ctx.has_bag ? 1u : 0u;
        up.gh_by_pos = ctx.gh_by_pos ? 1u : 0u;
        up.use_packed16 = ctx.use_packed16 ? 1u : 0u;
        up.const_hess = ctx.is_constant_hessian ? 1u : 0u;
        up.use_col_bins = ctx.has_col_bins ? 1u : 0u;
        up.depth = static_cast<uint32_t>(d);
        up.check_stopped = 0u;
        up.cat_bitset_len = best.is_categorical ? static_cast<uint32_t>(cat_bitset_inner.size()) : 0u;

        auto t_cb0 = ctx.profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        @autoreleasepool {
          id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          const MTLSize tg256 = MTLSizeMake(256, 1, 1);
          if (ctx.use_i32_hist) {
            [enc setComputePipelineState:pso_update_i32];
            [enc setBuffer:tiled_buf offset:0 atIndex:0];
            [enc setBuffer:col_buf offset:0 atIndex:1];
            [enc setBuffer:gh_buf offset:0 atIndex:2];
            [enc setBuffer:packed_buf offset:0 atIndex:3];
            [enc setBuffer:indices_buf offset:0 atIndex:4];
            [enc setBuffer:feat_meta_buf offset:0 atIndex:5];
            [enc setBuffer:level_splits_buf offset:0 atIndex:6];
            [enc setBuffer:(best.is_categorical ? cat_bitset_buf : dummy_buf) offset:0 atIndex:7];
            [enc setBuffer:leaf_ids_buf offset:0 atIndex:8];
            [enc setBuffer:next_qg_buf offset:0 atIndex:9];
            [enc setBuffer:next_qh_buf offset:0 atIndex:10];
            [enc setBuffer:next_c_buf offset:0 atIndex:11];
            [enc setBuffer:whole_meta_buf offset:0 atIndex:12];
            [enc setBytes:&up length:sizeof(up) atIndex:13];
          } else {
            [enc setComputePipelineState:pso_update_i64];
            [enc setBuffer:tiled_buf offset:0 atIndex:0];
            [enc setBuffer:col_buf offset:0 atIndex:1];
            [enc setBuffer:gh_buf offset:0 atIndex:2];
            [enc setBuffer:indices_buf offset:0 atIndex:3];
            [enc setBuffer:feat_meta_buf offset:0 atIndex:4];
            [enc setBuffer:level_splits_buf offset:0 atIndex:5];
            [enc setBuffer:(best.is_categorical ? cat_bitset_buf : dummy_buf) offset:0 atIndex:6];
            [enc setBuffer:leaf_ids_buf offset:0 atIndex:7];
            [enc setBuffer:next_qg_buf offset:0 atIndex:8];
            [enc setBuffer:next_qg_hi_buf offset:0 atIndex:9];
            [enc setBuffer:next_qh_buf offset:0 atIndex:10];
            [enc setBuffer:next_qh_hi_buf offset:0 atIndex:11];
            [enc setBuffer:next_c_buf offset:0 atIndex:12];
            [enc setBytes:&up length:sizeof(up) atIndex:13];
          }
          [enc dispatchThreadgroups:MTLSizeMake(upd_tgs, 1, 1) threadsPerThreadgroup:tg256];
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          if (cb.status == MTLCommandBufferStatusError) {
            Log::Fatal("MetalObliviousTreeTrainer: update CB error: %s",
                       cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
          }
        }
        if (ctx.profile_enabled) {
          if (ctx.prof_gpu_cb_us != nullptr) *ctx.prof_gpu_cb_us += ElapsedUs(t_cb0);
          if (ctx.prof_cb_count != nullptr) (*ctx.prof_cb_count)++;
        }

        const auto* nc = reinterpret_cast<const uint32_t*>(next_c_buf.contents);
        if (ctx.use_i32_hist) {
          const auto* nqg = reinterpret_cast<const int32_t*>(next_qg_buf.contents);
          const auto* nqh = reinterpret_cast<const int32_t*>(next_qh_buf.contents);
          for (int i = 0; i < next_num_leaves; ++i) {
            next_qg[static_cast<size_t>(i)] = nqg[i];
            next_qh[static_cast<size_t>(i)] = nqh[i];
            next_c[static_cast<size_t>(i)] = static_cast<data_size_t>(nc[i]);
          }
        } else {
          const auto* qg_lo = reinterpret_cast<const uint32_t*>(next_qg_buf.contents);
          const auto* qg_hi = reinterpret_cast<const uint32_t*>(next_qg_hi_buf.contents);
          const auto* qh_lo = reinterpret_cast<const uint32_t*>(next_qh_buf.contents);
          const auto* qh_hi = reinterpret_cast<const uint32_t*>(next_qh_hi_buf.contents);
          for (int i = 0; i < next_num_leaves; ++i) {
            next_qg[static_cast<size_t>(i)] =
                static_cast<int64_t>((static_cast<uint64_t>(qg_hi[i]) << 32) | qg_lo[i]);
            next_qh[static_cast<size_t>(i)] =
                static_cast<int64_t>((static_cast<uint64_t>(qh_hi[i]) << 32) | qh_lo[i]);
            next_c[static_cast<size_t>(i)] = static_cast<data_size_t>(nc[i]);
          }
        }
      } else {
        // Wide feature (>256 bins): update leaf_ids & sums on CPU.
        const BinMapper* bm = ctx.train_data->FeatureBinMapper(best.inner_feature);
        const MissingType mt = bm->missing_type();
        const uint32_t def_bin = bm->GetDefaultBin();
        const uint32_t nan_bin = static_cast<uint32_t>(bm->num_bin() - 1);
        const uint32_t* col = (*ctx.wide_cols)[static_cast<size_t>(best.wide_idx)].data();
        const int bs_len = static_cast<int>(cat_bitset_inner.size());
        const uint32_t* bs_ptr = cat_bitset_inner.data();

        for (data_size_t i = 0; i < ctx.n_used; ++i) {
          const data_size_t row = ctx.has_bag ? ctx.indices_ptr[i] : i;
          const uint32_t bin = col[row];
          bool go_left = false;
          if (best.is_categorical) {
            const uint32_t w_idx = bin >> 5;
            go_left = (static_cast<int>(w_idx) < bs_len) &&
                      (((bs_ptr[w_idx] >> (bin & 31u)) & 1u) != 0u);
          } else if (mt == MissingType::Zero && bin == def_bin) {
            go_left = best.default_left;
          } else if (mt == MissingType::NaN && bin == nan_bin) {
            go_left = best.default_left;
          } else {
            go_left = (bin <= best.threshold);
          }
          const uint16_t new_leaf = static_cast<uint16_t>((leaf_ids_ptr[i] << 1) | (go_left ? 0u : 1u));
          leaf_ids_ptr[i] = new_leaf;
          const data_size_t gidx = ctx.gh_by_pos ? i : row;
          int32_t g = 0, h = 1;
          if (ctx.use_packed16) {
            const uint32_t pk = ctx.packed_gh_ptr[gidx];
            g = static_cast<int32_t>(static_cast<int16_t>(pk & 0xFFFFu));
            h = ctx.is_constant_hessian ? 1 : static_cast<int32_t>((pk - static_cast<uint32_t>(g)) >> 16);
          } else {
            g = ctx.gh_ptr[2 * gidx];
            h = ctx.is_constant_hessian ? 1 : ctx.gh_ptr[2 * gidx + 1];
          }
          next_qg[new_leaf] += g;
          next_qh[new_leaf] += h;
          next_c[new_leaf] += 1;
        }
      }

      // Compute child outputs/gains, proportional CEGB scaling, and commit Tree splits.
      const MissingType best_mt = ctx.train_data->FeatureBinMapper(best.inner_feature)->missing_type();
      const double split_l2 = (best.is_categorical && best.use_cat_l2) ? (l2 + ctx.config->cat_l2) : l2;

      std::vector<double> next_g(static_cast<size_t>(next_num_leaves), 0.0);
      std::vector<double> next_h(static_cast<size_t>(next_num_leaves), 0.0);
      std::vector<double> next_out(static_cast<size_t>(next_num_leaves), 0.0);
      std::vector<double> next_gain(static_cast<size_t>(next_num_leaves), 0.0);
      std::vector<double> raw_node_gains(static_cast<size_t>(num_level_leaves), 0.0);
      double sum_raw_level_gain = 0.0;

      for (int u = 0; u < num_level_leaves; ++u) {
        const size_t left_b = static_cast<size_t>(2 * u);
        const size_t right_b = static_cast<size_t>(2 * u + 1);
        const double lg = static_cast<double>(next_qg[left_b]) * ctx.inv_scale_g;
        const double lh = static_cast<double>(next_qh[left_b]) * ctx.inv_scale_h;
        const data_size_t lc = next_c[left_b];
        const double rg = static_cast<double>(next_qg[right_b]) * ctx.inv_scale_g;
        const double rh = static_cast<double>(next_qh[right_b]) * ctx.inv_scale_h;
        const data_size_t rc = next_c[right_b];

        next_g[left_b] = lg;
        next_h[left_b] = lh;
        next_g[right_b] = rg;
        next_h[right_b] = rh;

        const double pout = cur_out[static_cast<size_t>(u)];
        const double pgain = cur_gain[static_cast<size_t>(u)];
        next_out[left_b] = ObliviousLeafOutputHost(lg, lh, lc, pout, l1, split_l2, max_d, ps);
        next_out[right_b] = ObliviousLeafOutputHost(rg, rh, rc, pout, l1, split_l2, max_d, ps);
        const double lgain_split = ObliviousLeafGainHost(lg, lh, lc, pout, l1, split_l2, max_d, ps);
        const double rgain_split = ObliviousLeafGainHost(rg, rh, rc, pout, l1, split_l2, max_d, ps);
        next_gain[left_b] = ObliviousLeafGainHost(lg, lh, lc, pout, l1, l2, max_d, ps);
        next_gain[right_b] = ObliviousLeafGainHost(rg, rh, rc, pout, l1, l2, max_d, ps);
        const double ng = (lc > 0 && rc > 0) ? std::max(0.0, lgain_split + rgain_split - pgain) : 0.0;
        raw_node_gains[static_cast<size_t>(u)] = ng;
        sum_raw_level_gain += ng;
      }

      const double gain_scale =
          (level_pen > 0.0 && sum_raw_level_gain > 0.0)
              ? std::max(0.0, 1.0 - level_pen / sum_raw_level_gain)
              : 1.0;

      std::vector<int32_t> next_bit_to_tree_leaf(static_cast<size_t>(next_num_leaves), 0);
      for (int u = 0; u < num_level_leaves; ++u) {
        const size_t left_b = static_cast<size_t>(2 * u);
        const size_t right_b = static_cast<size_t>(2 * u + 1);
        const int32_t tree_leaf_l = bit_to_tree_leaf[static_cast<size_t>(u)];
        const float node_gain = static_cast<float>(raw_node_gains[static_cast<size_t>(u)] * gain_scale);
        int32_t tree_leaf_r = -1;
        if (!best.is_categorical) {
          tree_leaf_r = tree->Split(
              tree_leaf_l, best.inner_feature, best.real_feature, best.threshold, threshold_double,
              next_out[left_b], next_out[right_b], next_c[left_b], next_c[right_b],
              next_h[left_b], next_h[right_b], node_gain, best_mt, best.default_left);
        } else {
          tree_leaf_r = tree->SplitCategorical(
              tree_leaf_l, best.inner_feature, best.real_feature,
              cat_bitset_inner.data(), static_cast<int>(cat_bitset_inner.size()),
              cat_bitset_real.data(), static_cast<int>(cat_bitset_real.size()),
              next_out[left_b], next_out[right_b], next_c[left_b], next_c[right_b],
              next_h[left_b], next_h[right_b], node_gain, best_mt);
        }
        next_bit_to_tree_leaf[left_b] = tree_leaf_l;
        next_bit_to_tree_leaf[right_b] = tree_leaf_r;
      }

      bit_to_tree_leaf.swap(next_bit_to_tree_leaf);
      cur_qg.swap(next_qg);
      cur_qh.swap(next_qh);
      cur_g.swap(next_g);
      cur_h.swap(next_h);
      cur_c.swap(next_c);
      cur_out.swap(next_out);
      cur_gain.swap(next_gain);
      actual_depth = d + 1;
    }

    if (ctx.config->use_quantized_grad && ctx.config->quant_train_renew_leaf) {
      RenewQuantizedLeavesHost(ctx, tree);
    }
    if (out_actual_depth != nullptr) {
      *out_actual_depth = actual_depth;
    }
  }
};

MetalObliviousTreeTrainer::MetalObliviousTreeTrainer() : impl_(new Impl()) {}
MetalObliviousTreeTrainer::~MetalObliviousTreeTrainer() = default;

void MetalObliviousTreeTrainer::InvalidateDatasetMeta() {
  impl_->cached_meta_ds = nullptr;
  impl_->cached_meta_gpu_feats = 0;
}

void MetalObliviousTreeTrainer::Train(const MetalObliviousContext& ctx, Tree* tree, int* out_actual_depth) {
  CHECK_NOTNULL(tree);
  CHECK_NOTNULL(ctx.config);
  CHECK_NOTNULL(ctx.train_data);

  id<MTLDevice> device = (__bridge id<MTLDevice>)ctx.device;
  impl_->EnsurePipelines(device);
  impl_->EnsureFeatMeta(ctx);

  const int target_depth = std::max(1, std::min(ctx.config->max_depth, kMaxObliviousDepth));
  impl_->last_n_used = ctx.n_used;
  impl_->last_has_bag = ctx.has_bag;
  impl_->last_indices_ptr = ctx.indices_ptr;
  impl_->bit_to_tree_leaf = {0};

  // Root leaf output is never path-smoothed (matches CPU/CUDA oblivious).
  const double root_out = ObliviousLeafOutputHost(
      ctx.root_sum_g, ctx.root_sum_h, ctx.n_used, 0.0,
      ctx.config->lambda_l1, ctx.config->lambda_l2, ctx.config->max_delta_step, 0.0);
  tree->SetLeafOutput(0, root_out);

  const bool has_any_active = !ctx.active_gpu_feats->empty() || !ctx.active_wide_feats->empty();
  if (ctx.n_used <= 0 || !has_any_active ||
      ctx.n_used < 2 * ctx.config->min_data_in_leaf) {
    if (ctx.n_used > 0) {
      EnsureSharedBuf(device, impl_->leaf_ids_buf, static_cast<size_t>(ctx.n_used) * sizeof(uint16_t));
      std::memset(impl_->leaf_ids_buf.contents, 0, static_cast<size_t>(ctx.n_used) * sizeof(uint16_t));
      if (ctx.config->use_quantized_grad && ctx.config->quant_train_renew_leaf) {
        impl_->RenewQuantizedLeavesHost(ctx, tree);
      }
    }
    if (out_actual_depth != nullptr) *out_actual_depth = 0;
    return;
  }

  EnsureSharedBuf(device, impl_->leaf_ids_buf, static_cast<size_t>(ctx.n_used) * sizeof(uint16_t));

  const bool cegb_on = (ctx.oblivious_cegb != nullptr &&
                        (ctx.oblivious_cegb->IsActive() || ctx.oblivious_cegb->TrackLazyHistory()));
  const size_t max_level_leaves = static_cast<size_t>(1u << (target_depth - 1));
  const size_t single_cb_elem_bytes = ctx.is_constant_hessian ? 8ULL : 12ULL;
  // Ping-pong buffers hold cur (L) + prev (L/2) + even (L/2) = 2 * L slots per feature.
  const size_t single_cb_hist_bytes =
      ctx.active_gpu_feats->size() * max_level_leaves * 2ULL * 256ULL * single_cb_elem_bytes;

  const bool use_single_cb =
      ctx.use_i32_hist &&
      !ctx.active_gpu_feats->empty() &&
      ctx.cat_act_indices->empty() &&
      ctx.active_wide_feats->empty() &&
      !cegb_on &&
      !ctx.col_sampler->node_sampling() &&
      (single_cb_hist_bytes <= kMaxSingleCBHistBytes);

  if (use_single_cb) {
    impl_->TrainSingleCB(ctx, tree, target_depth, out_actual_depth);
  } else {
    impl_->TrainHybridLevelByLevel(ctx, tree, target_depth, out_actual_depth);
  }
}

void MetalObliviousTreeTrainer::AddPredictionToScore(const Tree* tree, double* out_score) const {
  const data_size_t n_used = impl_->last_n_used;
  if (n_used <= 0 || tree == nullptr) return;
  const int num_bit_leaves = static_cast<int>(impl_->bit_to_tree_leaf.size());
  if (num_bit_leaves <= 1) {
    const double val = static_cast<double>(tree->LeafOutput(0));
    if (!impl_->last_has_bag) {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 2048) if (n_used >= 4096)
      for (data_size_t i = 0; i < n_used; ++i) {
        out_score[i] += val;
      }
    } else {
      const data_size_t* idx = impl_->last_indices_ptr;
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 2048) if (n_used >= 4096)
      for (data_size_t i = 0; i < n_used; ++i) {
        out_score[idx[i]] += val;
      }
    }
    return;
  }

  double bit_vals[1 << kMaxObliviousDepth];
  for (int b = 0; b < num_bit_leaves; ++b) {
    bit_vals[b] = static_cast<double>(tree->LeafOutput(impl_->bit_to_tree_leaf[static_cast<size_t>(b)]));
  }
  const uint16_t* leaf_ids = reinterpret_cast<const uint16_t*>(impl_->leaf_ids_buf.contents);
  if (!impl_->last_has_bag) {
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 2048) if (n_used >= 4096)
    for (data_size_t i = 0; i < n_used; ++i) {
      out_score[i] += bit_vals[leaf_ids[i]];
    }
  } else {
    const data_size_t* idx = impl_->last_indices_ptr;
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 2048) if (n_used >= 4096)
    for (data_size_t i = 0; i < n_used; ++i) {
      out_score[idx[i]] += bit_vals[leaf_ids[i]];
    }
  }
}

void MetalObliviousTreeTrainer::MaterializeLeafIndices(
    int num_leaves,
    data_size_t* dst_indices,
    std::vector<data_size_t>* leaf_begin,
    std::vector<data_size_t>* leaf_count) const {
  const data_size_t n_used = impl_->last_n_used;
  const size_t need_sz = std::max(leaf_begin->size(), static_cast<size_t>(std::max(1, num_leaves)));
  leaf_begin->assign(need_sz, 0);
  leaf_count->assign(need_sz, 0);
  if (n_used <= 0 || num_leaves <= 0) return;

  const uint16_t* leaf_ids = reinterpret_cast<const uint16_t*>(impl_->leaf_ids_buf.contents);
  const int num_bit_leaves = static_cast<int>(impl_->bit_to_tree_leaf.size());
  CHECK_LE(num_bit_leaves, num_leaves);

  std::vector<data_size_t> counts(static_cast<size_t>(num_leaves), 0);
  for (data_size_t i = 0; i < n_used; ++i) {
    const int32_t tl = impl_->bit_to_tree_leaf[leaf_ids[i]];
    counts[static_cast<size_t>(tl)]++;
  }

  std::vector<data_size_t> cursor(static_cast<size_t>(num_leaves), 0);
  data_size_t off = 0;
  for (int l = 0; l < num_leaves; ++l) {
    (*leaf_begin)[static_cast<size_t>(l)] = off;
    (*leaf_count)[static_cast<size_t>(l)] = counts[static_cast<size_t>(l)];
    cursor[static_cast<size_t>(l)] = off;
    off += counts[static_cast<size_t>(l)];
  }

  // Note: when last_has_bag is true, last_indices_ptr may alias dst_indices (indices_a),
  // so copy source indices first if aliasing.
  std::vector<data_size_t> src_copy;
  const data_size_t* src_idx = impl_->last_indices_ptr;
  if (impl_->last_has_bag && src_idx == dst_indices) {
    src_copy.assign(src_idx, src_idx + n_used);
    src_idx = src_copy.data();
  }

  if (!impl_->last_has_bag) {
    for (data_size_t i = 0; i < n_used; ++i) {
      const int32_t tl = impl_->bit_to_tree_leaf[leaf_ids[i]];
      dst_indices[cursor[static_cast<size_t>(tl)]++] = i;
    }
  } else {
    for (data_size_t i = 0; i < n_used; ++i) {
      const int32_t tl = impl_->bit_to_tree_leaf[leaf_ids[i]];
      dst_indices[cursor[static_cast<size_t>(tl)]++] = src_idx[i];
    }
  }
}

}  // namespace Falcata

#endif  // USE_METAL
