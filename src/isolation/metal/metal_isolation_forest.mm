/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/isolation_forest.h>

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
#include <type_traits>
#include <vector>

#include "../../metal/metal_context.hpp"

namespace Falcata {

namespace {

struct alignas(16) MetalIFScoreAccum {
  float hi;
  float lo;
  uint32_t unsplit_hits;
  uint32_t pad0;
};
static_assert(sizeof(MetalIFScoreAccum) == 16, "MetalIFScoreAccum layout mismatch");

struct alignas(16) MetalIFNode {
  int32_t left;
  int32_t right;
  int32_t feat;
  uint32_t miss_go_left;
  float thr_hi;
  float thr_lo;
  float leaf_hi;
  float leaf_lo;
};
static_assert(sizeof(MetalIFNode) == 32, "MetalIFNode must be 32 bytes");
static_assert(std::is_trivially_copyable<MetalIFNode>::value, "MetalIFNode must be trivially copyable");

struct alignas(16) MetalIFParams {
  uint32_t nrow;
  uint32_t ncol;
  uint32_t num_trees;
  uint32_t stride_nodes;
  uint32_t k_obl;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(MetalIFParams) == 32, "MetalIFParams must be 32 bytes");

struct alignas(16) MetalIFFitParams {
  uint32_t ncol;
  uint32_t psi;
  uint32_t max_depth;
  uint32_t min_leaf;
  uint32_t stride_nodes;
  uint32_t k_obl;
  uint32_t eff_max_features;
  uint32_t has_tree_features;
  uint32_t has_sample_rows;
  uint32_t key_lo;
  uint32_t key_hi;
  uint32_t tree_offset;
};
static_assert(sizeof(MetalIFFitParams) == 48, "MetalIFFitParams must be 48 bytes");

inline void SplitDoubleToFloat2(double d, float* hi, float* lo) {
  if (!std::isfinite(d)) {
    *hi = static_cast<float>(d);
    *lo = 0.0f;
    return;
  }
  const float h = static_cast<float>(d);
  float l = static_cast<float>(d - static_cast<double>(h));
  // Preserve strict inequality direction for subnormal-magnitude negative residuals
  // (e.g., nextafter(1e-31, -inf) where d < double(h) but float(d - double(h)) flushes to -0.0f).
  if (l == 0.0f && d < static_cast<double>(h)) {
    l = -std::numeric_limits<float>::denorm_min();
  }
  *hi = h;
  *lo = l;
}

id<MTLBuffer> CopySharedIFBuffer(id<MTLDevice> dev, const void* src, size_t bytes, const char* label) {
  const size_t alloc_bytes = std::max<size_t>(16, bytes);
  id<MTLBuffer> buf = [dev newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
  if (buf == nil) {
    Log::Fatal("IsolationForest Metal: failed to allocate %zu-byte buffer for %s.", alloc_bytes, label);
  }
  if (bytes > 0 && src != nullptr) {
    std::memcpy([buf contents], src, bytes);
  }
  if (alloc_bytes > bytes) {
    std::memset(static_cast<uint8_t*>([buf contents]) + bytes, 0, alloc_bytes - bytes);
  }
  return buf;
}

inline void CheckIFCmd(id<MTLCommandBuffer> cmd, const char* ctx) {
  if (cmd.status != MTLCommandBufferStatusCompleted) {
    const char* err_msg = (cmd.error != nil && cmd.error.localizedDescription != nil)
                              ? [cmd.error.localizedDescription UTF8String]
                              : "unknown Metal execution error";
    Log::Fatal("%s: Metal GPU command buffer failed: %s", ctx, err_msg);
  }
}

id<MTLBuffer> UploadPrivateIFBuffer(id<MTLDevice> dev, id<MTLCommandQueue> queue,
                                    const void* src, size_t bytes, const char* label) {
  const size_t alloc_bytes = std::max<size_t>(16, bytes);
  id<MTLBuffer> stage = [dev newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
  id<MTLBuffer> priv = [dev newBufferWithLength:alloc_bytes options:MTLResourceStorageModePrivate];
  if (stage == nil || priv == nil) {
    Log::Fatal("IsolationForest Metal: failed to allocate %zu-byte buffer for %s.", alloc_bytes, label);
  }
  if (bytes > 0 && src != nullptr) {
    std::memcpy([stage contents], src, bytes);
  }
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
  [blit copyFromBuffer:stage sourceOffset:0 toBuffer:priv destinationOffset:0 size:alloc_bytes];
  [blit endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  CheckIFCmd(cb, label);
  return priv;
}

id<MTLBuffer> TryWrapPageAlignedNoCopyIF(id<MTLDevice> dev, const void* ptr, size_t bytes, size_t max_buf_len) {
  if (ptr == nullptr || bytes == 0) {
    return nil;
  }
  const size_t page_size = static_cast<size_t>(getpagesize());
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  if ((addr & (page_size - 1)) != 0) {
    return nil;
  }
  const size_t aligned_bytes = (bytes + page_size - 1) & ~(page_size - 1);
  if (aligned_bytes == 0 || aligned_bytes > max_buf_len) {
    return nil;
  }
  // Exact-page-size check: only wrap if trailing bytes stay within caller's mapped page
  // (guaranteed on macOS virtual memory pages since start is page-aligned and last touched byte is in the last page).
  return [dev newBufferWithBytesNoCopy:const_cast<void*>(ptr)
                                length:aligned_bytes
                               options:MTLResourceStorageModeShared
                           deallocator:nil];
}

static const char* const kIFMetalShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint kIFDomainSplit = 0x49534F46u;
constant uint kIFDomainNormal = 0x49534F4Eu;
constant int kIFMaxAxisRandomTries = 64;
constant int kIFMaxObliqueFeatures = 8;
constant int kIFMaxSharedSamples = 1024;
constant int kIFMaxStackDepth = 36;
constant int kIFFitBlock = 128;
constant int kIFNumWarps = 4;

struct MetalIFScoreAccum {
  float hi;
  float lo;
  uint unsplit_hits;
  uint pad0;
};

struct MetalIFNode {
  int left;
  int right;
  int feat;
  uint miss_go_left;
  float thr_hi;
  float thr_lo;
  float leaf_hi;
  float leaf_lo;
};

struct MetalIFParams {
  uint nrow;
  uint ncol;
  uint num_trees;
  uint stride_nodes;
  uint k_obl;
  uint pad0;
  uint pad1;
  uint pad2;
};

struct MetalIFFitParams {
  uint ncol;
  uint psi;
  uint max_depth;
  uint min_leaf;
  uint stride_nodes;
  uint k_obl;
  uint eff_max_features;
  uint has_tree_features;
  uint has_sample_rows;
  uint key_lo;
  uint key_hi;
  uint tree_offset;
};

inline float2 two_sum(float a, float b) {
  float s = a + b;
  float bb = s - a;
  float e = (a - (s - bb)) + (b - bb);
  return float2(s, e);
}

inline float2 df_add(float2 a, float2 b) {
  float2 s = two_sum(a.x, b.x);
  s.y += a.y + b.y;
  float hi = s.x + s.y;
  float lo = s.y - (hi - s.x);
  return float2(hi, lo);
}

inline float2 two_prod(float a, float b) {
  float p = a * b;
  float e = fma(a, b, -p);
  return float2(p, e);
}

inline float2 df_mul(float2 a, float2 b) {
  float2 p = two_prod(a.x, b.x);
  p.y += a.x * b.y + a.y * b.x;
  float hi = p.x + p.y;
  float lo = p.y - (hi - p.x);
  return float2(hi, lo);
}

inline float2 df_sub(float2 a, float2 b) {
  return df_add(a, float2(-b.x, -b.y));
}

inline float2 df_div(float2 a, float2 b) {
  float q1 = a.x / b.x;
  float2 r = df_sub(a, df_mul(float2(q1, 0.0f), b));
  float q2 = r.x / b.x;
  float2 r2 = df_sub(r, df_mul(float2(q2, 0.0f), b));
  float q3 = r2.x / b.x;
  float2 q = two_sum(q1, q2);
  q = df_add(q, float2(q3, 0.0f));
  return q;
}

inline float2 df_sqrt(float2 a) {
  if (a.x <= 0.0f) return float2(0.0f, 0.0f);
  float x = sqrt(a.x);
  float2 x2 = two_prod(x, x);
  float2 diff = df_sub(a, x2);
  float dx = diff.x / (2.0f * x);
  return two_sum(x, dx);
}

// Bitwise IEEE-754 order-preserving map that preserves subnormal signs under Metal FTZ.
inline int float_ordered_bits(float x) {
  uint u = as_type<uint>(x);
  if ((u & 0x7FFFFFFFu) == 0u) return 0;
  return ((u & 0x80000000u) != 0u) ? -int(u & 0x7FFFFFFFu) : int(u);
}

inline bool df_lt(float2 a, float2 b) {
  if (a.x != b.x) return a.x < b.x;
  return float_ordered_bits(a.y) < float_ordered_bits(b.y);
}

inline bool df_gt(float2 a, float2 b) {
  if (a.x != b.x) return a.x > b.x;
  return float_ordered_bits(a.y) > float_ordered_bits(b.y);
}

inline bool df_le(float2 a, float2 b) {
  if (a.x != b.x) return a.x < b.x;
  return float_ordered_bits(a.y) <= float_ordered_bits(b.y);
}

inline float2 df_ldexp(float2 a, int exp2_shift) {
  return float2(ldexp(a.x, exp2_shift), ldexp(a.y, exp2_shift));
}

inline float2 df_nextafter_down(float2 hi, float2 lo) {
  // Step hi strictly below itself toward lo by ~2^-48 relative (or 1 float ULP / denorm_min if needed).
  float eps = fabs(hi.x) * 3.552713678800501e-15f;
  float2 res = (eps > 0.0f) ? df_sub(hi, float2(eps, 0.0f)) : float2(hi.x, -as_type<float>(1u));
  if (!df_lt(res, hi)) {
    // Subnormal or tiny hi: nudge lo strictly negative so df_le(float2(hi.x, 0), res) is false.
    res = float2(hi.x, -as_type<float>(1u));
  }
  return df_lt(res, lo) ? lo : res;
}

inline float2 df_log(float2 a) {
  // Accurate double-double natural log via range reduction + Newton refinement on exp.
  if (!(a.x > 0.0f) || !isfinite(a.x)) return float2(log(a.x), 0.0f);
  int e = 0;
  float m = frexp(a.x, e);
  float2 ma = float2(m, ldexp(a.y, -e));
  if (ma.x < 0.70710678f) {
    ma = float2(ma.x * 2.0f, ma.y * 2.0f);
    --e;
  }
  // t = (ma - 1) / (ma + 1), log(ma) = 2 * (t + t^3/3 + t^5/5 + t^7/7 + t^9/9 + t^11/11)
  float2 t = df_div(df_sub(ma, float2(1.0f, 0.0f)), df_add(ma, float2(1.0f, 0.0f)));
  float2 t2 = df_mul(t, t);
  float2 p = t;
  float2 sum = t;
  p = df_mul(p, t2); sum = df_add(sum, df_mul(p, float2(0.3333333432674408f, -9.934107481482068e-09f)));
  p = df_mul(p, t2); sum = df_add(sum, df_mul(p, float2(0.20000000298023224f, -2.980232227667301e-09f)));
  p = df_mul(p, t2); sum = df_add(sum, df_mul(p, float2(0.1428571492433548f, -6.386211919002531e-09f)));
  p = df_mul(p, t2); sum = df_add(sum, df_mul(p, float2(0.1111111119389534f, -8.278422894579928e-10f)));
  p = df_mul(p, t2); sum = df_add(sum, df_mul(p, float2(0.09090909361839294f, -2.709302032998063e-09f)));
  p = df_mul(p, t2); sum = df_add(sum, df_mul(p, float2(0.07692307978868484f, -2.865607918469943e-09f)));
  sum = float2(sum.x * 2.0f, sum.y * 2.0f);
  // ln(2) = 0.6931471824645996f + (-1.904654299957768e-09f)
  float2 e_ln2 = df_mul(float2(float(e), 0.0f), float2(0.6931471824645996f, -1.904654299957768e-09f));
  return df_add(sum, e_ln2);
}

inline uint4 if_philox_round(uint4 ctr, uint2 key) {
  uint hi0 = mulhi(0xD2511F53u, ctr.x);
  uint lo0 = 0xD2511F53u * ctr.x;
  uint hi1 = mulhi(0xCD9E8D57u, ctr.z);
  uint lo1 = 0xCD9E8D57u * ctr.z;
  return uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
}

inline uint4 if_philox10(uint4 ctr, uint2 key) {
  for (int r = 0; r < 10; ++r) {
    ctr = if_philox_round(ctr, key);
    key.x += 0x9E3779B9u;
    key.y += 0xBB67AE85u;
  }
  return ctr;
}

inline uint if_philox_u32(uint key_lo, uint key_hi, uint tree_id, uint step, uint sub, uint domain) {
  return if_philox10(uint4(tree_id, step, sub, domain), uint2(key_lo, key_hi)).x;
}

inline uint if_philox_bounded(uint key_lo, uint key_hi, uint tree_id,
                              threadgroup uint& step, uint sub, uint domain, uint range) {
  if (range <= 1u) return 0u;
  uint threshold = (0u - range) % range;
  while (true) {
    uint r = if_philox_u32(key_lo, key_hi, tree_id, step++, sub, domain);
    ulong m = ulong(r) * ulong(range);
    if (uint(m) >= threshold) {
      return uint(m >> 32);
    }
  }
}

inline float if_philox_uniform(uint key_lo, uint key_hi, uint tree_id, uint step, uint sub) {
  return float(if_philox_u32(key_lo, key_hi, tree_id, step, sub, kIFDomainSplit) >> 8) *
         5.9604644775390625e-08f;
}

inline float2 if_philox_normal(uint key_lo, uint key_hi, uint tree_id, uint step, uint sub) {
  uint4 r = if_philox10(uint4(tree_id, step, sub, kIFDomainNormal), uint2(key_lo, key_hi));
  float u1 = (float(r.x >> 8) + 0.5f) * 5.9604644775390625e-08f;
  float u2 = float(r.y >> 8) * 5.9604644775390625e-08f;
  float2 neg2_log_u1 = df_mul(float2(-2.0f, 0.0f), df_log(float2(u1, 0.0f)));
  float2 rad = df_sqrt(neg2_log_u1);
  // 2*pi * u2 in float32 cos (full Box-Muller precision within ~1e-7)
  float c = cos(6.283185307179586f * u2);
  return df_mul(rad, float2(c, 0.0f));
}

inline float2 if_avg_path_len(int n) {
  if (n <= 1) return float2(0.0f, 0.0f);
  if (n == 2) return float2(1.0f, 0.0f);
  float2 dn = float2(float(n), 0.0f);
  float2 dm1 = float2(float(n - 1), 0.0f);
  float2 euler = float2(0.5772156715393066f, -6.637773784621495e-09f);
  float2 t1 = df_mul(float2(2.0f, 0.0f), df_add(df_log(dm1), euler));
  float2 t2 = df_div(df_mul(float2(2.0f, 0.0f), dm1), dn);
  return df_sub(t1, t2);
}

inline int sparse_fy_get(threadgroup const int* sw_pos, threadgroup const int* sw_val, int num_swaps, int idx) {
  int cur = idx;
  for (int s = num_swaps - 1; s >= 0; --s) {
    if (cur == sw_pos[s]) {
      cur = sw_val[s];
    } else if (cur == sw_val[s]) {
      cur = sw_pos[s];
    }
  }
  return cur;
}

inline int sparse_fy_get_local(thread const int* sw_pos, thread const int* sw_val, int num_swaps, int idx) {
  int cur = idx;
  for (int s = num_swaps - 1; s >= 0; --s) {
    if (cur == sw_pos[s]) {
      cur = sw_val[s];
    } else if (cur == sw_val[s]) {
      cur = sw_pos[s];
    }
  }
  return cur;
}

inline float2 oblique_weighted_delta(float2 w, float v, float2 imp) {
  if (isnan(v)) return float2(0.0f, 0.0f);
  if (isinf(v)) return df_mul(w, float2(v > 0.0f ? 1e30f : -1e30f, 0.0f));
  if (fabs(v) > 1e37f || fabs(imp.x) > 1e37f) {
    // Scale both operands down before subtraction to prevent float32 overflow on opposite-sign ~FLT_MAX values.
    return df_mul(df_ldexp(w, 2), df_sub(df_ldexp(float2(v, 0.0f), -2), df_ldexp(imp, -2)));
  }
  return df_mul(w, df_sub(float2(v, 0.0f), imp));
}

struct IFDevFrame {
  int node_id;
  int start;
  int count;
  int depth;
};

struct IFCoopShared {
  float warp_fmin[kIFNumWarps];
  float warp_fmax[kIFNumWarps];
  float2 warp_dmin[kIFNumWarps];
  float2 warp_dmax[kIFNumWarps];
  int warp_i0[kIFNumWarps];
  int warp_i1[kIFNumWarps];
  int warp_i2[kIFNumWarps];
  int warp_i3[kIFNumWarps];
  int cand_feat;
  int can_split;
  int has_finite_range;
  int has_fin_inf_split;
  int pos_inf_cnt;
  int nan_cnt;
  int max_thresh_tries;
  int try_ok;
  int lpos;
  float fin_min;
  float fin_max;
  float2 try_thresh;
  uint try_miss_left;
  float2 min_z;
  float2 max_z;
  float2 feat_var[kIFMaxObliqueFeatures];
  float feat_span[kIFMaxObliqueFeatures];
  int feat_valid[kIFMaxObliqueFeatures];
};

template <typename RowsPtr>
inline bool try_axis_feature_coop(
    device const float* data,
    int ncol,
    RowsPtr s_rows,
    int start,
    int count,
    int min_leaf,
    int f,
    uint key_lo,
    uint key_hi,
    uint u_tree,
    threadgroup uint& s_split_step,
    threadgroup IFCoopShared& sh,
    uint tid) {
  const uint warp_id = tid >> 5;
  const uint lane_id = tid & 31u;

  float fin_min = INFINITY;
  float fin_max = -INFINITY;
  int fin_cnt = 0;
  int neg_inf_cnt = 0;
  int pos_inf_cnt = 0;
  int nan_cnt = 0;

  for (int i = int(tid); i < count; i += kIFFitBlock) {
    int row = s_rows[start + i];
    float v = data[ulong(row) * ulong(ncol) + ulong(f)];
    if (isnan(v)) {
      ++nan_cnt;
    } else if (isinf(v)) {
      if (v < 0.0f) {
        ++neg_inf_cnt;
      } else {
        ++pos_inf_cnt;
      }
    } else {
      if (v < fin_min) fin_min = v;
      if (v > fin_max) fin_max = v;
      ++fin_cnt;
    }
  }

  fin_min = simd_min(fin_min);
  fin_max = simd_max(fin_max);
  fin_cnt = simd_sum(fin_cnt);
  neg_inf_cnt = simd_sum(neg_inf_cnt);
  pos_inf_cnt = simd_sum(pos_inf_cnt);
  nan_cnt = simd_sum(nan_cnt);

  if (lane_id == 0u) {
    sh.warp_fmin[warp_id] = fin_min;
    sh.warp_fmax[warp_id] = fin_max;
    sh.warp_i0[warp_id] = fin_cnt;
    sh.warp_i1[warp_id] = neg_inf_cnt;
    sh.warp_i2[warp_id] = pos_inf_cnt;
    sh.warp_i3[warp_id] = nan_cnt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    float gmin = INFINITY;
    float gmax = -INFINITY;
    int gfin = 0, gninf = 0, gpinf = 0, gnan = 0;
    for (int w = 0; w < kIFNumWarps; ++w) {
      if (sh.warp_fmin[w] < gmin) gmin = sh.warp_fmin[w];
      if (sh.warp_fmax[w] > gmax) gmax = sh.warp_fmax[w];
      gfin += sh.warp_i0[w];
      gninf += sh.warp_i1[w];
      gpinf += sh.warp_i2[w];
      gnan += sh.warp_i3[w];
    }
    bool has_finite_range = (gfin >= 2 && gmax > gmin);
    bool has_fin_inf_split = (gfin >= 1 && (gninf > 0 || gpinf > 0));
    bool has_inf_split = (gninf > 0 && gpinf > 0);
    sh.can_split = (has_finite_range || has_fin_inf_split || has_inf_split) ? 1 : 0;
    sh.has_finite_range = has_finite_range ? 1 : 0;
    sh.has_fin_inf_split = has_fin_inf_split ? 1 : 0;
    sh.pos_inf_cnt = gpinf;
    sh.nan_cnt = gnan;
    sh.fin_min = gmin;
    sh.fin_max = gmax;
    sh.max_thresh_tries = (has_finite_range && min_leaf > 1) ? 8 : 1;
    sh.try_ok = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sh.can_split == 0) return false;

  int max_tt = sh.max_thresh_tries;
  for (int tt = 0; tt < max_tt; ++tt) {
    if (tid == 0u) {
      float2 thresh = float2(0.0f, 0.0f);
      if (sh.has_finite_range != 0) {
        float u = if_philox_uniform(key_lo, key_hi, u_tree, s_split_step++, uint(tt));
        float2 lo = float2(sh.fin_min, 0.0f);
        float2 hi = float2(sh.fin_max, 0.0f);
        // Overflow-safe interpolation when endpoints span across +-FLT_MAX/2.
        if (fabs(sh.fin_min) > 1e37f || fabs(sh.fin_max) > 1e37f) {
          float2 one_m_u = df_sub(float2(1.0f, 0.0f), float2(u, 0.0f));
          thresh = df_add(df_mul(one_m_u, lo), df_mul(float2(u, 0.0f), hi));
        } else {
          thresh = df_add(lo, df_mul(float2(u, 0.0f), df_sub(hi, lo)));
        }
        if (!df_lt(thresh, hi)) {
          thresh = df_nextafter_down(hi, lo);
        }
      } else if (sh.has_fin_inf_split != 0) {
        float2 c = float2(sh.fin_min, 0.0f);
        thresh = (sh.pos_inf_cnt > 0) ? c : df_nextafter_down(c, float2(-INFINITY, 0.0f));
      }
      sh.try_thresh = thresh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 thresh = sh.try_thresh;
    int l_non_miss = 0;
    int r_non_miss = 0;
    for (int i = int(tid); i < count; i += kIFFitBlock) {
      int row = s_rows[start + i];
      float v = data[ulong(row) * ulong(ncol) + ulong(f)];
      if (!isnan(v)) {
        if (df_le(float2(v, 0.0f), thresh)) {
          ++l_non_miss;
        } else {
          ++r_non_miss;
        }
      }
    }
    l_non_miss = simd_sum(l_non_miss);
    r_non_miss = simd_sum(r_non_miss);
    if (lane_id == 0u) {
      sh.warp_i0[warp_id] = l_non_miss;
      sh.warp_i1[warp_id] = r_non_miss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
      int gl = 0, gr = 0;
      for (int w = 0; w < kIFNumWarps; ++w) {
        gl += sh.warp_i0[w];
        gr += sh.warp_i1[w];
      }
      int gnan = sh.nan_cnt;
      uint miss_left = (gl <= gr) ? 1u : 0u;
      int l_tot = gl + (miss_left != 0u ? gnan : 0);
      int r_tot = count - l_tot;
      if ((l_tot < min_leaf || r_tot < min_leaf) && gnan > 0) {
        uint alt_miss = 1u - miss_left;
        int alt_l = gl + (alt_miss != 0u ? gnan : 0);
        int alt_r = count - alt_l;
        if (alt_l >= min_leaf && alt_r >= min_leaf) {
          miss_left = alt_miss;
          l_tot = alt_l;
          r_tot = alt_r;
        }
      }
      if (l_tot >= min_leaf && r_tot >= min_leaf) {
        sh.try_miss_left = miss_left;
        sh.try_ok = 1;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sh.try_ok != 0) return true;
  }
  return false;
}

template <typename RowsPtr>
inline void fit_if_axis_impl(
    device const float* data,
    device const int* sample_rows,
    device const int* tree_features,
    device MetalIFNode* nodes,
    device const float2* avg_path_lut,
    constant MetalIFFitParams& p,
    uint tg_id,
    uint tid,
    RowsPtr s_rows,
    RowsPtr s_rows_tmp,
    threadgroup IFDevFrame* s_stack,
    threadgroup int& s_sp,
    threadgroup int& s_next_node,
    threadgroup uint& s_split_step,
    threadgroup IFDevFrame& s_cur,
    threadgroup int& s_split_ok,
    threadgroup int* s_picked,
    threadgroup int* s_sw_a,
    threadgroup int* s_sw_b,
    threadgroup IFCoopShared& s_coop) {
  const uint tree_id = tg_id + p.tree_offset;
  const uint warp_id = tid >> 5;
  const uint lane_id = tid & 31u;
  const int ncol = int(p.ncol);
  const int psi = int(p.psi);
  const int max_depth = int(p.max_depth);
  const int min_leaf = int(p.min_leaf);
  const int stride_nodes = int(p.stride_nodes);
  const int n_cand = (p.has_tree_features != 0u) ? int(p.eff_max_features) : ncol;
  const ulong base_node = ulong(tree_id) * ulong(stride_nodes);
  device const int* tree_feat_row =
      (p.has_tree_features != 0u) ? (tree_features + ulong(tree_id) * ulong(p.eff_max_features)) : nullptr;

  for (int i = int(tid); i < stride_nodes; i += kIFFitBlock) {
    MetalIFNode z;
    z.left = -1;
    z.right = -1;
    z.feat = 0;
    z.miss_go_left = 1u;
    z.thr_hi = 0.0f;
    z.thr_lo = 0.0f;
    z.leaf_hi = 0.0f;
    z.leaf_lo = 0.0f;
    nodes[base_node + ulong(i)] = z;
  }

  const ulong sample_base = ulong(tree_id) * ulong(psi);
  for (int i = int(tid); i < psi; i += kIFFitBlock) {
    s_rows[i] = (p.has_sample_rows != 0u) ? sample_rows[sample_base + ulong(i)] : int(sample_base + ulong(i));
  }
  if (tid == 0u) {
    s_stack[0] = {0, 0, psi, 0};
    s_sp = 1;
    s_next_node = 1;
    s_split_step = 0u;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  while (true) {
    if (tid == 0u) {
      if (s_sp > 0) {
        s_cur = s_stack[--s_sp];
      } else {
        s_cur.node_id = -1;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_cur.node_id < 0) break;

    const int node_id = s_cur.node_id;
    const int start = s_cur.start;
    const int cnt = s_cur.count;
    const int depth = s_cur.depth;
    const ulong gn = base_node + ulong(node_id);

    if (cnt / 2 < min_leaf || depth >= max_depth || stride_nodes - s_next_node < 2) {
      if (tid == 0u) {
        float2 ld = df_add(float2(float(depth), 0.0f), avg_path_lut[cnt]);
        nodes[gn].left = -1;
        nodes[gn].right = -1;
        nodes[gn].miss_go_left = (node_id == 0) ? 2u : 0u;
        nodes[gn].leaf_hi = ld.x;
        nodes[gn].leaf_lo = ld.y;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      continue;
    }

    if (tid == 0u) s_split_ok = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int n_rand = (n_cand < kIFMaxAxisRandomTries) ? n_cand : kIFMaxAxisRandomTries;
    int n_swaps = 0;
    for (int k = 0; k < n_rand; ++k) {
      if (tid == 0u) {
        int r = k + int(if_philox_bounded(p.key_lo, p.key_hi, tree_id, s_split_step,
                                          uint(k), kIFDomainSplit, uint(n_cand - k)));
        int slot = sparse_fy_get(s_sw_a, s_sw_b, n_swaps, r);
        s_sw_a[n_swaps] = k;
        s_sw_b[n_swaps] = r;
        ++n_swaps;
        s_picked[k] = slot;
        s_coop.cand_feat = (p.has_tree_features != 0u) ? tree_feat_row[slot] : slot;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      int cand = s_coop.cand_feat;
      if (try_axis_feature_coop(data, ncol, s_rows, start, cnt, min_leaf, cand,
                                p.key_lo, p.key_hi, tree_id, s_split_step, s_coop, tid)) {
        if (tid == 0u) s_split_ok = 1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        break;
      }
    }

    if (s_split_ok == 0 && n_rand < n_cand) {
      int start_f = 0;
      if (tid == 0u) {
        start_f = int(if_philox_bounded(p.key_lo, p.key_hi, tree_id, s_split_step, 0u, kIFDomainSplit, uint(n_cand)));
      }
      int step_cursor = 0;
      while (true) {
        if (tid == 0u) {
          int next_cand = -1;
          while (step_cursor < n_cand) {
            int slot = (start_f + step_cursor) % n_cand;
            ++step_cursor;
            bool tried = false;
            for (int j = 0; j < n_rand; ++j) {
              if (s_picked[j] == slot) {
                tried = true;
                break;
              }
            }
            if (!tried) {
              next_cand = (p.has_tree_features != 0u) ? tree_feat_row[slot] : slot;
              break;
            }
          }
          s_coop.cand_feat = next_cand;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int cand = s_coop.cand_feat;
        if (cand < 0) break;
        if (try_axis_feature_coop(data, ncol, s_rows, start, cnt, min_leaf, cand,
                                  p.key_lo, p.key_hi, tree_id, s_split_step, s_coop, tid)) {
          if (tid == 0u) s_split_ok = 1;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          break;
        }
      }
    }

    if (s_split_ok != 0) {
      int chosen_feat = s_coop.cand_feat;
      float2 chosen_thresh = s_coop.try_thresh;
      uint chosen_miss_left = s_coop.try_miss_left;

      int l_base = 0;
      int r_base = 0;
      for (int chunk = 0; chunk < cnt; chunk += kIFFitBlock) {
        int idx = chunk + int(tid);
        bool valid = (idx < cnt);
        int row = 0;
        uint go_left = 0u;
        uint go_right = 0u;
        if (valid) {
          row = s_rows[start + idx];
          float v = data[ulong(row) * ulong(ncol) + ulong(chosen_feat)];
          bool gl = isnan(v) ? (chosen_miss_left != 0u) : df_le(float2(v, 0.0f), chosen_thresh);
          go_left = gl ? 1u : 0u;
          go_right = gl ? 0u : 1u;
        }
        int l_in_warp = int(simd_prefix_exclusive_sum(go_left));
        int r_in_warp = int(simd_prefix_exclusive_sum(go_right));
        int l_warp_tot = int(simd_sum(go_left));
        int r_warp_tot = int(simd_sum(go_right));
        if (lane_id == 0u) {
          s_coop.warp_i0[warp_id] = l_warp_tot;
          s_coop.warp_i1[warp_id] = r_warp_tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int l_woff = 0, r_woff = 0;
        for (uint w = 0u; w < warp_id; ++w) {
          l_woff += s_coop.warp_i0[w];
          r_woff += s_coop.warp_i1[w];
        }
        if (go_left != 0u) {
          s_rows_tmp[l_base + l_woff + l_in_warp] = row;
        } else if (go_right != 0u) {
          s_rows_tmp[cnt - 1 - (r_base + r_woff + r_in_warp)] = row;
        }
        for (int w = 0; w < kIFNumWarps; ++w) {
          l_base += s_coop.warp_i0[w];
          r_base += s_coop.warp_i1[w];
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
      }
      for (int i = int(tid); i < cnt; i += kIFFitBlock) {
        s_rows[start + i] = s_rows_tmp[i];
      }
      if (tid == 0u) {
        int lc = s_next_node++;
        int rc = s_next_node++;
        nodes[gn].left = lc;
        nodes[gn].right = rc;
        nodes[gn].feat = chosen_feat;
        nodes[gn].thr_hi = chosen_thresh.x;
        nodes[gn].thr_lo = chosen_thresh.y;
        nodes[gn].miss_go_left = chosen_miss_left;
        s_stack[s_sp++] = {rc, start + l_base, cnt - l_base, depth + 1};
        s_stack[s_sp++] = {lc, start, l_base, depth + 1};
      }
    } else {
      if (tid == 0u) {
        float2 ld = df_add(float2(float(depth), 0.0f), avg_path_lut[cnt]);
        nodes[gn].left = -1;
        nodes[gn].right = -1;
        nodes[gn].miss_go_left = (node_id == 0) ? 2u : 0u;
        nodes[gn].leaf_hi = ld.x;
        nodes[gn].leaf_lo = ld.y;
      }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  }
}

kernel void fit_if_axis_metal(
    device const float* data [[buffer(0)]],
    device const int* sample_rows [[buffer(1)]],
    device const int* tree_features [[buffer(2)]],
    device MetalIFNode* nodes [[buffer(3)]],
    device const float2* avg_path_lut [[buffer(4)]],
    constant MetalIFFitParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  threadgroup int s_rows[kIFMaxSharedSamples];
  threadgroup int s_rows_tmp[kIFMaxSharedSamples];
  threadgroup IFDevFrame s_stack[kIFMaxStackDepth];
  threadgroup int s_sp;
  threadgroup int s_next_node;
  threadgroup uint s_split_step;
  threadgroup IFDevFrame s_cur;
  threadgroup int s_split_ok;
  threadgroup int s_picked[kIFMaxAxisRandomTries];
  threadgroup int s_sw_a[kIFMaxAxisRandomTries];
  threadgroup int s_sw_b[kIFMaxAxisRandomTries];
  threadgroup IFCoopShared s_coop;
  fit_if_axis_impl(data, sample_rows, tree_features, nodes, avg_path_lut, p, tg_id, tid,
                   s_rows, s_rows_tmp, s_stack, s_sp, s_next_node, s_split_step, s_cur,
                   s_split_ok, s_picked, s_sw_a, s_sw_b, s_coop);
}

kernel void fit_if_axis_global_metal(
    device const float* data [[buffer(0)]],
    device const int* sample_rows [[buffer(1)]],
    device const int* tree_features [[buffer(2)]],
    device MetalIFNode* nodes [[buffer(3)]],
    device const float2* avg_path_lut [[buffer(4)]],
    constant MetalIFFitParams& p [[buffer(5)]],
    device int* ws_rows [[buffer(6)]],
    device int* ws_rows_tmp [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  threadgroup IFDevFrame s_stack[kIFMaxStackDepth];
  threadgroup int s_sp;
  threadgroup int s_next_node;
  threadgroup uint s_split_step;
  threadgroup IFDevFrame s_cur;
  threadgroup int s_split_ok;
  threadgroup int s_picked[kIFMaxAxisRandomTries];
  threadgroup int s_sw_a[kIFMaxAxisRandomTries];
  threadgroup int s_sw_b[kIFMaxAxisRandomTries];
  threadgroup IFCoopShared s_coop;
  const ulong ws_off = ulong(tg_id) * ulong(p.psi);
  fit_if_axis_impl(data, sample_rows, tree_features, nodes, avg_path_lut, p, tg_id, tid,
                   ws_rows + ws_off, ws_rows_tmp + ws_off, s_stack, s_sp, s_next_node,
                   s_split_step, s_cur, s_split_ok, s_picked, s_sw_a, s_sw_b, s_coop);
}

template <typename RowsPtr, typename ValsPtr>
inline void fit_if_oblique_impl(
    device const float* data,
    device const int* sample_rows,
    device const int* tree_features,
    device MetalIFNode* nodes,
    device int* proj_cols,
    device float2* proj_weights,
    device float2* proj_impute,
    device const float2* avg_path_lut,
    constant MetalIFFitParams& p,
    uint tg_id,
    uint tid,
    RowsPtr s_rows,
    RowsPtr s_rows_tmp,
    ValsPtr s_vals,
    threadgroup IFDevFrame* s_stack,
    threadgroup int& s_sp,
    threadgroup int& s_next_node,
    threadgroup uint& s_split_step,
    threadgroup IFDevFrame& s_cur,
    threadgroup int* s_cols,
    threadgroup float2* s_w,
    threadgroup float2* s_imp,
    threadgroup int& s_active_feats,
    threadgroup int& s_split_ok,
    threadgroup IFCoopShared& s_coop) {
  const uint tree_id = tg_id + p.tree_offset;
  const uint warp_id = tid >> 5;
  const uint lane_id = tid & 31u;
  const int ncol = int(p.ncol);
  const int psi = int(p.psi);
  const int max_depth = int(p.max_depth);
  const int min_leaf = int(p.min_leaf);
  const int stride_nodes = int(p.stride_nodes);
  const int k_obl = int(p.k_obl);
  const int n_cand = (p.has_tree_features != 0u) ? int(p.eff_max_features) : ncol;
  const ulong base_node = ulong(tree_id) * ulong(stride_nodes);
  device const int* tree_feat_row =
      (p.has_tree_features != 0u) ? (tree_features + ulong(tree_id) * ulong(p.eff_max_features)) : nullptr;

  for (int i = int(tid); i < stride_nodes; i += kIFFitBlock) {
    ulong gn = base_node + ulong(i);
    MetalIFNode z;
    z.left = -1;
    z.right = -1;
    z.feat = 0;
    z.miss_go_left = 1u;
    z.thr_hi = 0.0f;
    z.thr_lo = 0.0f;
    z.leaf_hi = 0.0f;
    z.leaf_lo = 0.0f;
    nodes[gn] = z;
    ulong pbase = gn * ulong(k_obl);
    for (int j = 0; j < k_obl; ++j) {
      proj_cols[pbase + ulong(j)] = 0;
      proj_weights[pbase + ulong(j)] = float2(0.0f, 0.0f);
      proj_impute[pbase + ulong(j)] = float2(0.0f, 0.0f);
    }
  }

  const ulong sample_base = ulong(tree_id) * ulong(psi);
  for (int i = int(tid); i < psi; i += kIFFitBlock) {
    s_rows[i] = (p.has_sample_rows != 0u) ? sample_rows[sample_base + ulong(i)] : int(sample_base + ulong(i));
  }
  if (tid == 0u) {
    s_stack[0] = {0, 0, psi, 0};
    s_sp = 1;
    s_next_node = 1;
    s_split_step = 0u;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  while (true) {
    if (tid == 0u) {
      if (s_sp > 0) {
        s_cur = s_stack[--s_sp];
      } else {
        s_cur.node_id = -1;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_cur.node_id < 0) break;

    const int node_id = s_cur.node_id;
    const int start = s_cur.start;
    const int cnt = s_cur.count;
    const int depth = s_cur.depth;
    const ulong gn = base_node + ulong(node_id);

    if (cnt / 2 < min_leaf || depth >= max_depth || stride_nodes - s_next_node < 2) {
      if (tid == 0u) {
        float2 ld = df_add(float2(float(depth), 0.0f), avg_path_lut[cnt]);
        nodes[gn].left = -1;
        nodes[gn].right = -1;
        nodes[gn].miss_go_left = (node_id == 0) ? 2u : 0u;
        nodes[gn].leaf_hi = ld.x;
        nodes[gn].leaf_lo = ld.y;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      continue;
    }

    if (tid == 0u) s_split_ok = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int max_tries = 16;
    for (int attempt = 0; attempt < max_tries; ++attempt) {
      if (tid == 0u) {
        int sw_a[kIFMaxObliqueFeatures];
        int sw_b[kIFMaxObliqueFeatures];
        for (int j = 0; j < k_obl; ++j) {
          int r = j + int(if_philox_bounded(p.key_lo, p.key_hi, tree_id, s_split_step,
                                            uint(j), kIFDomainSplit, uint(n_cand - j)));
          int slot = sparse_fy_get_local(sw_a, sw_b, j, r);
          s_cols[j] = (p.has_tree_features != 0u) ? tree_feat_row[slot] : slot;
          sw_a[j] = j;
          sw_b[j] = r;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (int(tid) < k_obl) {
        int f = s_cols[tid];
        float fmin = INFINITY;
        float fmax = -INFINITY;
        int fcnt = 0;
        for (int i = 0; i < cnt; ++i) {
          int row = s_rows[start + i];
          float v = data[ulong(row) * ulong(ncol) + ulong(f)];
          if (isfinite(v)) {
            if (v < fmin) fmin = v;
            if (v > fmax) fmax = v;
            ++fcnt;
          }
        }
        float2 mean = float2(0.0f, 0.0f);
        int scale_e = 0;
        if (fcnt > 0) {
          float span = max(fabs(fmax), fabs(fmin));
          if (span > 0.0f) {
            (void)frexp(span, scale_e);
            float2 sum_s = float2(0.0f, 0.0f);
            for (int i = 0; i < cnt; ++i) {
              int row = s_rows[start + i];
              float v = data[ulong(row) * ulong(ncol) + ulong(f)];
              if (isfinite(v)) {
                sum_s = df_add(sum_s, df_ldexp(float2(v, 0.0f), -scale_e));
              }
            }
            mean = df_ldexp(df_div(sum_s, float2(float(fcnt), 0.0f)), scale_e);
          }
        }
        s_imp[tid] = (isfinite(mean.x) && isfinite(mean.y)) ? mean : float2(0.0f, 0.0f);
        s_coop.feat_span[tid] = (fcnt > 0) ? max(fabs(fmax), fabs(fmin)) : 0.0f;
        float2 std_out = float2(0.0f, 0.0f);
        int valid = 0;
        if (fcnt >= 2 && fmax > fmin) {
          float2 mean_s = df_ldexp(mean, -scale_e);
          float2 sse_s = float2(0.0f, 0.0f);
          for (int i = 0; i < cnt; ++i) {
            int row = s_rows[start + i];
            float v = data[ulong(row) * ulong(ncol) + ulong(f)];
            if (isfinite(v)) {
              float2 d = df_sub(df_ldexp(float2(v, 0.0f), -scale_e), mean_s);
              sse_s = df_add(sse_s, df_mul(d, d));
            }
          }
          float2 var_s = df_div(sse_s, float2(float(fcnt), 0.0f));
          if (var_s.x > 0.0f && isfinite(var_s.x)) {
            std_out = df_ldexp(df_sqrt(var_s), scale_e);
            if (std_out.x > 0.0f && isfinite(std_out.x)) valid = 1;
          }
        }
        s_coop.feat_var[tid] = std_out;
        s_coop.feat_valid[tid] = valid;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (tid == 0u) {
        int active_feats = 0;
        float2 max_abs_w = float2(0.0f, 0.0f);
        for (int j = 0; j < k_obl; ++j) {
          float2 n_draw = if_philox_normal(p.key_lo, p.key_hi, tree_id, s_split_step++, uint(j));
          if (s_coop.feat_valid[j] != 0) {
            float2 std_v = s_coop.feat_var[j];
            float2 w = df_div(n_draw, std_v);
            float2 aw = (w.x < 0.0f || (w.x == 0.0f && w.y < 0.0f)) ? float2(-w.x, -w.y) : w;
            if (isfinite(w.x) && (aw.x > 0.0f || aw.y > 0.0f)) {
              s_w[j] = w;
              if (df_gt(aw, max_abs_w)) max_abs_w = aw;
              ++active_feats;
            } else {
              s_w[j] = float2(0.0f, 0.0f);
            }
          } else {
            s_w[j] = float2(0.0f, 0.0f);
          }
        }
        if (active_feats > 0 && max_abs_w.x > 0.0f && isfinite(max_abs_w.x)) {
          float2 inv_scale = df_div(float2(1.0f, 0.0f), max_abs_w);
          float max_proj_term = 0.0f;
          for (int j = 0; j < k_obl; ++j) {
            s_w[j] = df_mul(s_w[j], inv_scale);
            float term = fabs(s_w[j].x) * s_coop.feat_span[j];
            if (term > max_proj_term) max_proj_term = term;
          }
          if (max_proj_term > 1e25f) {
            int pe = 0;
            (void)frexp(max_proj_term, pe);
            int shift = pe - 64;
            for (int j = 0; j < k_obl; ++j) {
              s_w[j] = df_ldexp(s_w[j], -shift);
            }
          }
          s_active_feats = active_feats;
        } else {
          s_active_feats = 0;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (s_active_feats == 0) continue;

      float2 local_min_z = float2(INFINITY, 0.0f);
      float2 local_max_z = float2(-INFINITY, 0.0f);
      for (int i = int(tid); i < cnt; i += kIFFitBlock) {
        int row = s_rows[start + i];
        device const float* row_ptr = data + ulong(row) * ulong(ncol);
        float2 z = float2(0.0f, 0.0f);
        for (int j = 0; j < k_obl; ++j) {
          float2 w = s_w[j];
          if (w.x != 0.0f || w.y != 0.0f) {
            z = df_add(z, oblique_weighted_delta(w, row_ptr[s_cols[j]], s_imp[j]));
          }
        }
        s_vals[i] = z;
        if (df_lt(z, local_min_z)) local_min_z = z;
        if (df_gt(z, local_max_z)) local_max_z = z;
      }
      for (uint off = 16u; off > 0u; off >>= 1) {
        float2 om = float2(simd_shuffle_down(local_min_z.x, off), simd_shuffle_down(local_min_z.y, off));
        float2 ox = float2(simd_shuffle_down(local_max_z.x, off), simd_shuffle_down(local_max_z.y, off));
        if (df_lt(om, local_min_z)) local_min_z = om;
        if (df_gt(ox, local_max_z)) local_max_z = ox;
      }
      if (lane_id == 0u) {
        s_coop.warp_dmin[warp_id] = local_min_z;
        s_coop.warp_dmax[warp_id] = local_max_z;
      }
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

      if (tid == 0u) {
        float2 min_z = float2(INFINITY, 0.0f);
        float2 max_z = float2(-INFINITY, 0.0f);
        for (int w = 0; w < kIFNumWarps; ++w) {
          if (df_lt(s_coop.warp_dmin[w], min_z)) min_z = s_coop.warp_dmin[w];
          if (df_gt(s_coop.warp_dmax[w], max_z)) max_z = s_coop.warp_dmax[w];
        }
        s_coop.min_z = min_z;
        s_coop.max_z = max_z;
        s_coop.can_split = (isfinite(min_z.x) && isfinite(max_z.x) && df_gt(max_z, min_z)) ? 1 : 0;
        s_coop.try_ok = 0;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (s_coop.can_split != 0) {
        int max_tt = (min_leaf > 1) ? 8 : 1;
        for (int tt = 0; tt < max_tt; ++tt) {
          if (tid == 0u) {
            float u = if_philox_uniform(p.key_lo, p.key_hi, tree_id, s_split_step++, uint(tt));
            float2 thresh = df_add(s_coop.min_z, df_mul(float2(u, 0.0f), df_sub(s_coop.max_z, s_coop.min_z)));
            if (!df_lt(thresh, s_coop.max_z)) {
              thresh = df_nextafter_down(s_coop.max_z, s_coop.min_z);
            }
            s_coop.try_thresh = thresh;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          float2 thresh = s_coop.try_thresh;
          int local_l = 0;
          for (int i = int(tid); i < cnt; i += kIFFitBlock) {
            if (df_le(s_vals[i], thresh)) ++local_l;
          }
          local_l = simd_sum(local_l);
          if (lane_id == 0u) s_coop.warp_i0[warp_id] = local_l;
          threadgroup_barrier(mem_flags::mem_threadgroup);

          if (tid == 0u) {
            int lpos = 0;
            for (int w = 0; w < kIFNumWarps; ++w) lpos += s_coop.warp_i0[w];
            if (lpos >= min_leaf && cnt - lpos >= min_leaf) {
              s_coop.lpos = lpos;
              s_coop.try_ok = 1;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          if (s_coop.try_ok != 0) {
            int l_base = 0;
            int r_base = 0;
            for (int chunk = 0; chunk < cnt; chunk += kIFFitBlock) {
              int idx = chunk + int(tid);
              bool valid = (idx < cnt);
              int row = 0;
              uint go_left = 0u;
              uint go_right = 0u;
              if (valid) {
                row = s_rows[start + idx];
                bool gl = df_le(s_vals[idx], thresh);
                go_left = gl ? 1u : 0u;
                go_right = gl ? 0u : 1u;
              }
              int l_in_warp = int(simd_prefix_exclusive_sum(go_left));
              int r_in_warp = int(simd_prefix_exclusive_sum(go_right));
              int l_warp_tot = int(simd_sum(go_left));
              int r_warp_tot = int(simd_sum(go_right));
              if (lane_id == 0u) {
                s_coop.warp_i0[warp_id] = l_warp_tot;
                s_coop.warp_i1[warp_id] = r_warp_tot;
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              int l_woff = 0, r_woff = 0;
              for (uint w = 0u; w < warp_id; ++w) {
                l_woff += s_coop.warp_i0[w];
                r_woff += s_coop.warp_i1[w];
              }
              if (go_left != 0u) {
                s_rows_tmp[l_base + l_woff + l_in_warp] = row;
              } else if (go_right != 0u) {
                s_rows_tmp[cnt - 1 - (r_base + r_woff + r_in_warp)] = row;
              }
              for (int w = 0; w < kIFNumWarps; ++w) {
                l_base += s_coop.warp_i0[w];
                r_base += s_coop.warp_i1[w];
              }
              threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            }
            for (int i = int(tid); i < cnt; i += kIFFitBlock) {
              s_rows[start + i] = s_rows_tmp[i];
            }
            if (tid == 0u) {
              int lc = s_next_node++;
              int rc = s_next_node++;
              nodes[gn].left = lc;
              nodes[gn].right = rc;
              nodes[gn].feat = -1;
              nodes[gn].thr_hi = thresh.x;
              nodes[gn].thr_lo = thresh.y;
              nodes[gn].miss_go_left = 1u;
              ulong pbase = gn * ulong(k_obl);
              for (int j = 0; j < k_obl; ++j) {
                proj_cols[pbase + ulong(j)] = s_cols[j];
                float2 wj = s_w[j];
                proj_weights[pbase + ulong(j)] = wj;
                bool active_j = (wj.x != 0.0f || wj.y != 0.0f);
                proj_impute[pbase + ulong(j)] = active_j ? s_imp[j] : float2(0.0f, 0.0f);
              }
              s_stack[s_sp++] = {rc, start + l_base, cnt - l_base, depth + 1};
              s_stack[s_sp++] = {lc, start, l_base, depth + 1};
              s_split_ok = 1;
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            break;
          }
        }
      }
      if (s_split_ok != 0) break;
    }

    if (s_split_ok == 0) {
      if (tid == 0u) {
        float2 ld = df_add(float2(float(depth), 0.0f), avg_path_lut[cnt]);
        nodes[gn].left = -1;
        nodes[gn].right = -1;
        nodes[gn].miss_go_left = (node_id == 0) ? 2u : 0u;
        nodes[gn].leaf_hi = ld.x;
        nodes[gn].leaf_lo = ld.y;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

kernel void fit_if_oblique_metal(
    device const float* data [[buffer(0)]],
    device const int* sample_rows [[buffer(1)]],
    device const int* tree_features [[buffer(2)]],
    device MetalIFNode* nodes [[buffer(3)]],
    device int* proj_cols [[buffer(4)]],
    device float2* proj_weights [[buffer(5)]],
    device float2* proj_impute [[buffer(6)]],
    device const float2* avg_path_lut [[buffer(7)]],
    constant MetalIFFitParams& p [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  threadgroup int s_rows[kIFMaxSharedSamples];
  threadgroup int s_rows_tmp[kIFMaxSharedSamples];
  threadgroup float2 s_vals[kIFMaxSharedSamples];
  threadgroup IFDevFrame s_stack[kIFMaxStackDepth];
  threadgroup int s_sp;
  threadgroup int s_next_node;
  threadgroup uint s_split_step;
  threadgroup IFDevFrame s_cur;
  threadgroup int s_cols[kIFMaxObliqueFeatures];
  threadgroup float2 s_w[kIFMaxObliqueFeatures];
  threadgroup float2 s_imp[kIFMaxObliqueFeatures];
  threadgroup int s_active_feats;
  threadgroup int s_split_ok;
  threadgroup IFCoopShared s_coop;
  fit_if_oblique_impl(data, sample_rows, tree_features, nodes, proj_cols, proj_weights, proj_impute,
                      avg_path_lut, p, tg_id, tid, s_rows, s_rows_tmp, s_vals, s_stack, s_sp,
                      s_next_node, s_split_step, s_cur, s_cols, s_w, s_imp, s_active_feats,
                      s_split_ok, s_coop);
}

kernel void fit_if_oblique_global_metal(
    device const float* data [[buffer(0)]],
    device const int* sample_rows [[buffer(1)]],
    device const int* tree_features [[buffer(2)]],
    device MetalIFNode* nodes [[buffer(3)]],
    device int* proj_cols [[buffer(4)]],
    device float2* proj_weights [[buffer(5)]],
    device float2* proj_impute [[buffer(6)]],
    device const float2* avg_path_lut [[buffer(7)]],
    constant MetalIFFitParams& p [[buffer(8)]],
    device int* ws_rows [[buffer(9)]],
    device int* ws_rows_tmp [[buffer(10)]],
    device float2* ws_vals [[buffer(11)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  threadgroup IFDevFrame s_stack[kIFMaxStackDepth];
  threadgroup int s_sp;
  threadgroup int s_next_node;
  threadgroup uint s_split_step;
  threadgroup IFDevFrame s_cur;
  threadgroup int s_cols[kIFMaxObliqueFeatures];
  threadgroup float2 s_w[kIFMaxObliqueFeatures];
  threadgroup float2 s_imp[kIFMaxObliqueFeatures];
  threadgroup int s_active_feats;
  threadgroup int s_split_ok;
  threadgroup IFCoopShared s_coop;
  const ulong ws_off = ulong(tg_id) * ulong(p.psi);
  fit_if_oblique_impl(data, sample_rows, tree_features, nodes, proj_cols, proj_weights, proj_impute,
                      avg_path_lut, p, tg_id, tid, ws_rows + ws_off, ws_rows_tmp + ws_off,
                      ws_vals + ws_off, s_stack, s_sp, s_next_node, s_split_step, s_cur,
                      s_cols, s_w, s_imp, s_active_feats, s_split_ok, s_coop);
}

kernel void score_if_axis_aligned(
    device const float* data [[buffer(0)]],
    device const MetalIFNode* nodes [[buffer(1)]],
    device MetalIFScoreAccum* out_accum [[buffer(2)]],
    constant MetalIFParams& params [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= params.nrow) return;
  device const float* row = data + ulong(gid) * ulong(params.ncol);
  float2 sum_depth = float2(0.0f, 0.0f);
  uint unsplit_hits = 0u;
  const ulong stride = ulong(params.stride_nodes);

  for (uint t = 0; t < params.num_trees; ++t) {
    const ulong base = ulong(t) * stride;
    int node = 0;
    while (true) {
      MetalIFNode cur = nodes[base + ulong(node)];
      if (cur.left < 0) {
        if (cur.miss_go_left == 2u) {
          ++unsplit_hits;
        } else {
          sum_depth = df_add(sum_depth, float2(cur.leaf_hi, cur.leaf_lo));
        }
        break;
      }
      float v = row[cur.feat];
      bool go_left = isnan(v) ? (cur.miss_go_left != 0u)
                              : df_le(float2(v, 0.0f), float2(cur.thr_hi, cur.thr_lo));
      node = go_left ? cur.left : cur.right;
    }
  }
  out_accum[gid] = {sum_depth.x, sum_depth.y, unsplit_hits, 0u};
}

kernel void score_if_oblique(
    device const float* data [[buffer(0)]],
    device const MetalIFNode* nodes [[buffer(1)]],
    device const int* proj_cols [[buffer(2)]],
    device const float2* proj_weights [[buffer(3)]],
    device const float2* proj_impute [[buffer(4)]],
    device MetalIFScoreAccum* out_accum [[buffer(5)]],
    constant MetalIFParams& params [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= params.nrow) return;
  device const float* row = data + ulong(gid) * ulong(params.ncol);
  float2 sum_depth = float2(0.0f, 0.0f);
  uint unsplit_hits = 0u;
  const ulong stride = ulong(params.stride_nodes);
  const ulong k_obl = ulong(params.k_obl);

  for (uint t = 0; t < params.num_trees; ++t) {
    const ulong base = ulong(t) * stride;
    int node = 0;
    while (true) {
      const ulong gn = base + ulong(node);
      MetalIFNode cur = nodes[gn];
      if (cur.left < 0) {
        if (cur.miss_go_left == 2u) {
          ++unsplit_hits;
        } else {
          sum_depth = df_add(sum_depth, float2(cur.leaf_hi, cur.leaf_lo));
        }
        break;
      }
      const ulong pbase = gn * k_obl;
      float2 z = float2(0.0f, 0.0f);
      for (uint j = 0; j < params.k_obl; ++j) {
        float2 w = proj_weights[pbase + ulong(j)];
        if (w.x != 0.0f || w.y != 0.0f) {
          float v = row[proj_cols[pbase + ulong(j)]];
          z = df_add(z, oblique_weighted_delta(w, v, proj_impute[pbase + ulong(j)]));
        }
      }
      bool go_left = df_le(z, float2(cur.thr_hi, cur.thr_lo));
      node = go_left ? cur.left : cur.right;
    }
  }
  out_accum[gid] = {sum_depth.x, sum_depth.y, unsplit_hits, 0u};
}
)MSL";

}  // namespace

struct MetalDeviceIsolationForest {
  id<MTLBuffer> nodes_buf = nil;
  id<MTLBuffer> proj_cols_buf = nil;
  id<MTLBuffer> proj_weights_buf = nil;
  id<MTLBuffer> proj_impute_buf = nil;

  // Persistent reusable scoring scratch buffers (guarded by scratch_mutex for thread-safe concurrent scoring).
  std::mutex scratch_mutex;
  id<MTLBuffer> score_in_buf = nil;
  size_t score_in_cap = 0;
  id<MTLBuffer> score_out_buf = nil;
  size_t score_out_cap = 0;
};

void MetalDeviceIsolationForestDeleter::operator()(MetalDeviceIsolationForest* ptr) const noexcept {
  delete ptr;
}

bool CanFitIsolationForestMetal(int64_t nrow,
                                int32_t ncol,
                                int32_t num_trees,
                                int32_t stride_nodes,
                                int32_t effective_samples,
                                int32_t max_depth,
                                int32_t split_axis,
                                int32_t oblique_num_features) {
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    return false;
  }
  const size_t max_buf = ctx.MaxBufferLength();
  const size_t total_nodes = static_cast<size_t>(num_trees) * static_cast<size_t>(stride_nodes);
  const size_t nodes_bytes = total_nodes * sizeof(MetalIFNode);
  if (nodes_bytes == 0 || nodes_bytes > max_buf) {
    return false;
  }
  const bool is_axis = (split_axis == kIsolationSplitAxisAligned);
  if (!is_axis && oblique_num_features > 0) {
    const size_t total_proj = total_nodes * static_cast<size_t>(oblique_num_features);
    if (total_proj * sizeof(int32_t) > max_buf || total_proj * 2 * sizeof(float) > max_buf) {
      return false;
    }
  }
  const size_t ncol_u = static_cast<size_t>(ncol);
  const size_t total_samples = static_cast<size_t>(num_trees) * static_cast<size_t>(effective_samples);
  const bool compact_ok =
      (static_cast<size_t>(nrow) > total_samples) &&
      (total_samples <= max_buf / std::max<size_t>(1u, ncol_u * sizeof(float)));
  const bool full_ok =
      (static_cast<size_t>(nrow) <= max_buf / std::max<size_t>(1u, ncol_u * sizeof(float)));
  if (!compact_ok && !full_ok) {
    return false;
  }
  if (effective_samples > kIsolationMaxSharedSamples) {
    const size_t psi_u = static_cast<size_t>(effective_samples);
    if (psi_u * sizeof(int32_t) > max_buf || (!is_axis && psi_u * 2ULL * sizeof(float) > max_buf)) {
      return false;
    }
  }
  (void)max_depth;
  return true;
}

void FitIsolationForestMetal(const float* data_row_major,
                             int64_t nrow,
                             const int32_t* sample_rows,
                             const int32_t* tree_features,
                             int32_t eff_max_features,
                             int32_t num_threads,
                             IsolationForestModel* model) {
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("FitIsolationForestMetal: no Apple Silicon Metal GPU device is available.");
  }
  [[maybe_unused]] const int32_t eff_threads = (num_threads > 0) ? num_threads : std::max(1, OMP_NUM_THREADS());
  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    const bool is_axis = (model->split_axis == kIsolationSplitAxisAligned);
    const bool use_global_ws = (model->effective_samples > kIsolationMaxSharedSamples);
    const char* fn_name = is_axis
                              ? (use_global_ws ? "fit_if_axis_global_metal" : "fit_if_axis_metal")
                              : (use_global_ws ? "fit_if_oblique_global_metal" : "fit_if_oblique_metal");
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("isolation_forest", kIFMetalShaderSource, fn_name);

    const size_t total_nodes =
        static_cast<size_t>(model->num_trees) * static_cast<size_t>(model->stride_nodes);
    const size_t nodes_bytes = total_nodes * sizeof(MetalIFNode);
    if (nodes_bytes == 0 || nodes_bytes > ctx.MaxBufferLength()) {
      Log::Fatal("FitIsolationForestMetal: node buffer (%zu bytes) exceeds device maxBufferLength (%zu).",
                 nodes_bytes, ctx.MaxBufferLength());
    }

    const size_t ncol = static_cast<size_t>(model->num_features);
    const size_t total_samples =
        static_cast<size_t>(model->num_trees) * static_cast<size_t>(model->effective_samples);
    const size_t full_data_bytes = static_cast<size_t>(nrow) * ncol * sizeof(float);

    // Prefer compact gather when nrow >> total_samples (better L2 locality & lower footprint);
    // otherwise zero-copy wrap page-aligned data or safely copy exact bytes into padded Shared buffer.
    id<MTLBuffer> data_buf = nil;
    id<MTLBuffer> sample_rows_buf = nil;
    uint32_t has_sample_rows = 1u;

    const bool prefer_compact =
        (static_cast<size_t>(nrow) > 2 * total_samples) &&
        (total_samples * ncol * sizeof(float) <= ctx.MaxBufferLength());
    id<MTLBuffer> nocopy =
        prefer_compact ? nil : TryWrapPageAlignedNoCopyIF(dev, data_row_major, full_data_bytes, ctx.MaxBufferLength());
    if (nocopy != nil) {
      data_buf = nocopy;
      sample_rows_buf = CopySharedIFBuffer(dev, sample_rows, total_samples * sizeof(int32_t), "IF sample_rows");
    } else if (static_cast<size_t>(nrow) > total_samples &&
               total_samples * ncol * sizeof(float) <= ctx.MaxBufferLength()) {
      const size_t compact_bytes = std::max<size_t>(16, total_samples * ncol * sizeof(float));
      data_buf = [dev newBufferWithLength:compact_bytes options:MTLResourceStorageModeShared];
      if (data_buf == nil) {
        Log::Fatal("FitIsolationForestMetal: failed to allocate %zu-byte compact sample buffer.", compact_bytes);
      }
      auto* dst = reinterpret_cast<float*>([data_buf contents]);
      OMP_INIT_EX();
      #pragma omp parallel for schedule(static) num_threads(eff_threads) if (total_samples >= 4096)
      for (size_t i = 0; i < total_samples; ++i) {
        OMP_LOOP_EX_BEGIN();
        const int32_t r = sample_rows[i];
        std::memcpy(dst + i * ncol, data_row_major + static_cast<size_t>(r) * ncol, ncol * sizeof(float));
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
      has_sample_rows = 0u;
      sample_rows_buf = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    } else {
      if (full_data_bytes > ctx.MaxBufferLength()) {
        Log::Fatal("FitIsolationForestMetal: input data (%zu bytes) exceeds Metal maxBufferLength (%zu).",
                   full_data_bytes, ctx.MaxBufferLength());
      }
      data_buf = CopySharedIFBuffer(dev, data_row_major, full_data_bytes, "IF data");
      sample_rows_buf = CopySharedIFBuffer(dev, sample_rows, total_samples * sizeof(int32_t), "IF sample_rows");
    }

    id<MTLBuffer> tree_feat_buf = nil;
    const uint32_t has_tree_features = (tree_features != nullptr) ? 1u : 0u;
    if (has_tree_features != 0u) {
      const size_t tf_bytes =
          static_cast<size_t>(model->num_trees) * static_cast<size_t>(eff_max_features) * sizeof(int32_t);
      tree_feat_buf = CopySharedIFBuffer(dev, tree_features, tf_bytes, "IF tree_features");
    } else {
      tree_feat_buf = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    }

    auto dev_forest = std::unique_ptr<MetalDeviceIsolationForest, MetalDeviceIsolationForestDeleter>(
        new MetalDeviceIsolationForest());
    dev_forest->nodes_buf = [dev newBufferWithLength:nodes_bytes options:MTLResourceStorageModePrivate];
    if (data_buf == nil || sample_rows_buf == nil || tree_feat_buf == nil || dev_forest->nodes_buf == nil) {
      Log::Fatal("FitIsolationForestMetal: failed to allocate Metal buffers.");
    }

    if (!is_axis && model->oblique_num_features > 0) {
      const size_t total_proj = total_nodes * static_cast<size_t>(model->oblique_num_features);
      const size_t cols_bytes = std::max<size_t>(16, total_proj * sizeof(int32_t));
      const size_t f2_bytes = std::max<size_t>(16, total_proj * 2 * sizeof(float));
      if (cols_bytes > ctx.MaxBufferLength() || f2_bytes > ctx.MaxBufferLength()) {
        Log::Fatal("FitIsolationForestMetal: oblique projection buffers exceed device maxBufferLength.");
      }
      dev_forest->proj_cols_buf = [dev newBufferWithLength:cols_bytes options:MTLResourceStorageModePrivate];
      dev_forest->proj_weights_buf = [dev newBufferWithLength:f2_bytes options:MTLResourceStorageModePrivate];
      dev_forest->proj_impute_buf = [dev newBufferWithLength:f2_bytes options:MTLResourceStorageModePrivate];
      if (dev_forest->proj_cols_buf == nil || dev_forest->proj_weights_buf == nil ||
          dev_forest->proj_impute_buf == nil) {
        Log::Fatal("FitIsolationForestMetal: failed to allocate Private oblique projection buffers.");
      }
    }

    // Precompute exact host IsolationAvgPathLength LUT for cnt in [0, psi] so GPU leaf depths
    // match CPU normalization bit-for-bit (preserving exact score == -0.5 for unsplit trees).
    std::vector<float> avg_lut(static_cast<size_t>(model->effective_samples + 1) * 2u, 0.0f);
    for (int32_t n = 0; n <= model->effective_samples; ++n) {
      SplitDoubleToFloat2(IsolationAvgPathLength(n), &avg_lut[static_cast<size_t>(n) * 2u],
                          &avg_lut[static_cast<size_t>(n) * 2u + 1u]);
    }
    id<MTLBuffer> avg_lut_buf = CopySharedIFBuffer(
        dev, avg_lut.data(), avg_lut.size() * sizeof(float), "FitIsolationForestMetal avg_path_lut");

    MetalIFFitParams fp{};
    fp.ncol = static_cast<uint32_t>(model->num_features);
    fp.psi = static_cast<uint32_t>(model->effective_samples);
    fp.max_depth = static_cast<uint32_t>(model->max_depth);
    fp.min_leaf = static_cast<uint32_t>(model->min_samples_leaf);
    fp.stride_nodes = static_cast<uint32_t>(model->stride_nodes);
    fp.k_obl = static_cast<uint32_t>(model->oblique_num_features);
    fp.eff_max_features = static_cast<uint32_t>(eff_max_features);
    fp.has_tree_features = has_tree_features;
    fp.has_sample_rows = has_sample_rows;
    fp.key_lo = static_cast<uint32_t>(model->seed & 0xFFFFFFFFULL);
    fp.key_hi = static_cast<uint32_t>(model->seed >> 32);

    // Chunk tree dispatches so very wide or very large forests stay well under macOS GPU timeout
    // and bound global workspace memory for effective_samples > kIsolationMaxSharedSamples.
    int32_t max_trees_per_cb = std::max<int32_t>(
        64, std::min<int32_t>(1024, 262144 / std::max<int32_t>(1, model->num_features)));
    id<MTLBuffer> ws_rows_buf = nil;
    id<MTLBuffer> ws_rows_tmp_buf = nil;
    id<MTLBuffer> ws_vals_buf = nil;
    if (use_global_ws) {
      constexpr size_t kIFMaxGlobalWorkspaceBytes = 128ULL << 20;
      const size_t psi_u = static_cast<size_t>(model->effective_samples);
      const size_t per_tree_ws_bytes = psi_u * (2ULL * sizeof(int32_t) + (is_axis ? 0ULL : 2ULL * sizeof(float)));
      const int32_t ws_trees = static_cast<int32_t>(
          std::max<size_t>(1u, std::min<size_t>(
                                   static_cast<size_t>(model->num_trees),
                                   kIFMaxGlobalWorkspaceBytes / std::max<size_t>(per_tree_ws_bytes, 1u))));
      // Also cap trees per command buffer by estimated per-tree work so huge max_samples
      // (especially sparse oblique) stay well below macOS GPU command buffer watchdog limits.
      const size_t work_budget = is_axis ? 20000000ULL : 2000000ULL;
      const size_t est_tree_work = std::max<size_t>(
          1u, psi_u * static_cast<size_t>(std::max<int32_t>(1, model->max_depth)));
      const int32_t work_trees = static_cast<int32_t>(std::max<size_t>(1u, work_budget / est_tree_work));
      max_trees_per_cb = std::min<int32_t>(max_trees_per_cb, std::min<int32_t>(ws_trees, work_trees));
      const size_t ws_int_bytes = static_cast<size_t>(max_trees_per_cb) * psi_u * sizeof(int32_t);
      const size_t ws_val_bytes = static_cast<size_t>(max_trees_per_cb) * psi_u * 2ULL * sizeof(float);
      if (ws_int_bytes > ctx.MaxBufferLength() || (!is_axis && ws_val_bytes > ctx.MaxBufferLength())) {
        Log::Fatal("FitIsolationForestMetal: global workspace exceeds device maxBufferLength.");
      }
      ws_rows_buf = [dev newBufferWithLength:ws_int_bytes options:MTLResourceStorageModePrivate];
      ws_rows_tmp_buf = [dev newBufferWithLength:ws_int_bytes options:MTLResourceStorageModePrivate];
      if (!is_axis) {
        ws_vals_buf = [dev newBufferWithLength:ws_val_bytes options:MTLResourceStorageModePrivate];
      }
      if (ws_rows_buf == nil || ws_rows_tmp_buf == nil || (!is_axis && ws_vals_buf == nil)) {
        Log::Fatal("FitIsolationForestMetal: failed to allocate Private global workspace buffers.");
      }
    }
    for (int32_t t0 = 0; t0 < model->num_trees; t0 += max_trees_per_cb) {
      const int32_t t_cnt = std::min<int32_t>(max_trees_per_cb, model->num_trees - t0);
      fp.tree_offset = static_cast<uint32_t>(t0);
      @autoreleasepool {
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:data_buf offset:0 atIndex:0];
        [enc setBuffer:sample_rows_buf offset:0 atIndex:1];
        [enc setBuffer:tree_feat_buf offset:0 atIndex:2];
        [enc setBuffer:dev_forest->nodes_buf offset:0 atIndex:3];
        if (is_axis) {
          [enc setBuffer:avg_lut_buf offset:0 atIndex:4];
          [enc setBytes:&fp length:sizeof(fp) atIndex:5];
          if (use_global_ws) {
            [enc setBuffer:ws_rows_buf offset:0 atIndex:6];
            [enc setBuffer:ws_rows_tmp_buf offset:0 atIndex:7];
          }
        } else {
          [enc setBuffer:dev_forest->proj_cols_buf offset:0 atIndex:4];
          [enc setBuffer:dev_forest->proj_weights_buf offset:0 atIndex:5];
          [enc setBuffer:dev_forest->proj_impute_buf offset:0 atIndex:6];
          [enc setBuffer:avg_lut_buf offset:0 atIndex:7];
          [enc setBytes:&fp length:sizeof(fp) atIndex:8];
          if (use_global_ws) {
            [enc setBuffer:ws_rows_buf offset:0 atIndex:9];
            [enc setBuffer:ws_rows_tmp_buf offset:0 atIndex:10];
            [enc setBuffer:ws_vals_buf offset:0 atIndex:11];
          }
        }
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(t_cnt), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        CheckIFCmd(cmd, "FitIsolationForestMetal");
      }
    }

    model->metal_forest = std::move(dev_forest);
  }
}

void SyncIsolationForestToHostMetal(const IsolationForestModel& model) {
  std::lock_guard<std::mutex> lock(model.sync_mutex);
  if (model.host_synced || model.metal_forest == nullptr) {
    return;
  }
  auto& ctx = metal::MetalContext::Instance();
  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    const MetalDeviceIsolationForest* mf = model.metal_forest.get();
    const size_t total_nodes =
        static_cast<size_t>(model.num_trees) * static_cast<size_t>(model.stride_nodes);
    const size_t nodes_bytes = total_nodes * sizeof(MetalIFNode);
    const bool is_oblique = (model.split_axis == kIsolationSplitSparseOblique && model.oblique_num_features > 0);
    const size_t total_proj = is_oblique ? (total_nodes * static_cast<size_t>(model.oblique_num_features)) : 0;

    id<MTLBuffer> stage_nodes = [dev newBufferWithLength:nodes_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> stage_cols = nil;
    id<MTLBuffer> stage_w = nil;
    id<MTLBuffer> stage_imp = nil;
    if (stage_nodes == nil) {
      Log::Fatal("SyncIsolationForestToHostMetal: failed to allocate %zu-byte node staging buffer.", nodes_bytes);
    }
    if (is_oblique) {
      stage_cols = [dev newBufferWithLength:total_proj * sizeof(int32_t) options:MTLResourceStorageModeShared];
      stage_w = [dev newBufferWithLength:total_proj * 2 * sizeof(float) options:MTLResourceStorageModeShared];
      stage_imp = [dev newBufferWithLength:total_proj * 2 * sizeof(float) options:MTLResourceStorageModeShared];
      if (stage_cols == nil || stage_w == nil || stage_imp == nil) {
        Log::Fatal("SyncIsolationForestToHostMetal: failed to allocate oblique staging buffers.");
      }
    }

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:mf->nodes_buf sourceOffset:0 toBuffer:stage_nodes destinationOffset:0 size:nodes_bytes];
    if (is_oblique) {
      [blit copyFromBuffer:mf->proj_cols_buf sourceOffset:0 toBuffer:stage_cols destinationOffset:0
                      size:total_proj * sizeof(int32_t)];
      [blit copyFromBuffer:mf->proj_weights_buf sourceOffset:0 toBuffer:stage_w destinationOffset:0
                      size:total_proj * 2 * sizeof(float)];
      [blit copyFromBuffer:mf->proj_impute_buf sourceOffset:0 toBuffer:stage_imp destinationOffset:0
                      size:total_proj * 2 * sizeof(float)];
    }
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CheckIFCmd(cb, "SyncIsolationForestToHostMetal");

    model.left_child.resize(total_nodes);
    model.right_child.resize(total_nodes);
    model.split_feature.resize(total_nodes);
    model.threshold.resize(total_nodes);
    model.leaf_depth.resize(total_nodes);
    model.missing_go_left.resize(total_nodes);
    const auto* src = reinterpret_cast<const MetalIFNode*>([stage_nodes contents]);
    for (size_t i = 0; i < total_nodes; ++i) {
      model.left_child[i] = src[i].left;
      model.right_child[i] = src[i].right;
      model.split_feature[i] = src[i].feat;
      const bool exact_unsplit_root = (src[i].left < 0 && src[i].miss_go_left == 2u);
      model.missing_go_left[i] = exact_unsplit_root ? 0u : static_cast<uint8_t>(src[i].miss_go_left);
      double thr = static_cast<double>(src[i].thr_hi) + static_cast<double>(src[i].thr_lo);
      if (src[i].thr_lo < 0.0f && thr == static_cast<double>(src[i].thr_hi)) {
        thr = std::nextafter(static_cast<double>(src[i].thr_hi), -std::numeric_limits<double>::infinity());
      }
      model.threshold[i] = thr;
      model.leaf_depth[i] = exact_unsplit_root
                                ? model.avg_path_length_psi
                                : (static_cast<double>(src[i].leaf_hi) + static_cast<double>(src[i].leaf_lo));
    }
    if (is_oblique) {
      model.proj_cols.resize(total_proj);
      model.proj_weights.resize(total_proj);
      model.proj_impute.resize(total_proj);
      std::memcpy(model.proj_cols.data(), [stage_cols contents], total_proj * sizeof(int32_t));
      const auto* sw = reinterpret_cast<const float*>([stage_w contents]);
      const auto* si = reinterpret_cast<const float*>([stage_imp contents]);
      for (size_t i = 0; i < total_proj; ++i) {
        model.proj_weights[i] = static_cast<double>(sw[2 * i]) + static_cast<double>(sw[2 * i + 1]);
        model.proj_impute[i] = static_cast<double>(si[2 * i]) + static_cast<double>(si[2 * i + 1]);
      }
    }
    model.host_synced = true;
  }
}

void UploadIsolationForestMetal(const IsolationForestModel& model) {
  std::lock_guard<std::mutex> lock(model.sync_mutex);
  if (model.metal_forest != nullptr) {
    return;
  }
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("IsolationForest Metal backend requested, but no Apple Silicon Metal GPU device is available.");
  }
  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    const size_t total_nodes =
        static_cast<size_t>(model.num_trees) * static_cast<size_t>(model.stride_nodes);
    const size_t nodes_bytes = total_nodes * sizeof(MetalIFNode);
    if (nodes_bytes == 0 || nodes_bytes > ctx.MaxBufferLength()) {
      Log::Fatal("IsolationForest Metal node buffer (%zu bytes) exceeds device maxBufferLength (%zu).",
                 nodes_bytes, ctx.MaxBufferLength());
    }
    std::vector<MetalIFNode> host_nodes(total_nodes);
    const bool is_axis = (model.split_axis == kIsolationSplitAxisAligned);
    const size_t stride_u = static_cast<size_t>(model.stride_nodes);
    for (size_t i = 0; i < total_nodes; ++i) {
      MetalIFNode cur{};
      cur.left = model.left_child[i];
      cur.right = model.right_child[i];
      cur.feat = model.split_feature[i];
      const bool exact_unsplit_root =
          ((i % stride_u) == 0 && cur.left < 0 && model.leaf_depth[i] == model.avg_path_length_psi);
      cur.miss_go_left = exact_unsplit_root ? 2u : static_cast<uint32_t>(model.missing_go_left[i]);
      SplitDoubleToFloat2(model.threshold[i], &cur.thr_hi, &cur.thr_lo);
      SplitDoubleToFloat2(model.leaf_depth[i], &cur.leaf_hi, &cur.leaf_lo);
      host_nodes[i] = cur;
    }

    auto dev_forest = std::unique_ptr<MetalDeviceIsolationForest, MetalDeviceIsolationForestDeleter>(
        new MetalDeviceIsolationForest());
    dev_forest->nodes_buf = UploadPrivateIFBuffer(dev, queue, host_nodes.data(), nodes_bytes, "IF nodes");

    if (!is_axis && model.oblique_num_features > 0) {
      const size_t total_proj = total_nodes * static_cast<size_t>(model.oblique_num_features);
      const size_t cols_bytes = total_proj * sizeof(int32_t);
      const size_t f2_bytes = total_proj * 2 * sizeof(float);
      if (cols_bytes > ctx.MaxBufferLength() || f2_bytes > ctx.MaxBufferLength()) {
        Log::Fatal("IsolationForest Metal oblique projection buffers exceed device maxBufferLength.");
      }
      std::vector<float> w_f2(total_proj * 2);
      std::vector<float> imp_f2(total_proj * 2);
      for (size_t i = 0; i < total_proj; ++i) {
        SplitDoubleToFloat2(model.proj_weights[i], &w_f2[2 * i], &w_f2[2 * i + 1]);
        SplitDoubleToFloat2(model.proj_impute[i], &imp_f2[2 * i], &imp_f2[2 * i + 1]);
      }
      dev_forest->proj_cols_buf = UploadPrivateIFBuffer(
          dev, queue, model.proj_cols.data(), cols_bytes, "IF proj_cols");
      dev_forest->proj_weights_buf = UploadPrivateIFBuffer(
          dev, queue, w_f2.data(), f2_bytes, "IF proj_weights");
      dev_forest->proj_impute_buf = UploadPrivateIFBuffer(
          dev, queue, imp_f2.data(), f2_bytes, "IF proj_impute");
    }

    model.metal_forest = std::move(dev_forest);
  }
}

void ScoreIsolationForestMetal(const IsolationForestModel& model,
                               const float* data_row_major,
                               int64_t nrow,
                               double* out_scores) {
  if (nrow <= 0) {
    return;
  }
  UploadIsolationForestMetal(model);
  auto& ctx = metal::MetalContext::Instance();
  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    const bool is_axis = (model.split_axis == kIsolationSplitAxisAligned);
    const char* fn_name = is_axis ? "score_if_axis_aligned" : "score_if_oblique";
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("isolation_forest", kIFMetalShaderSource, fn_name);

    const size_t ncol = static_cast<size_t>(model.num_features);
    const size_t max_chunk_bytes = std::min<size_t>(256ULL << 20, ctx.MaxBufferLength() / 4);
    const size_t row_bytes = ncol * sizeof(float);
    const int64_t byte_chunk_rows = std::max<int64_t>(
        1, static_cast<int64_t>(max_chunk_bytes / std::max<size_t>(row_bytes, 8)));
    const int64_t per_row_work = std::max<int64_t>(
        1, static_cast<int64_t>(model.num_trees) *
               static_cast<int64_t>(is_axis ? 1 : std::max<int32_t>(1, model.oblique_num_features)));
    const int64_t work_chunk_rows = std::max<int64_t>(1, 200000000LL / per_row_work);
    const int64_t max_chunk_rows = std::min<int64_t>(byte_chunk_rows, work_chunk_rows);

    const double inv_num_trees = 1.0 / static_cast<double>(model.num_trees);
    const double c_psi = model.avg_path_length_psi;

    MetalDeviceIsolationForest* mf = model.metal_forest.get();
    id<MTLBuffer> nodes_buf = mf->nodes_buf;
    id<MTLBuffer> proj_cols_buf = mf->proj_cols_buf;
    id<MTLBuffer> proj_weights_buf = mf->proj_weights_buf;
    id<MTLBuffer> proj_impute_buf = mf->proj_impute_buf;

    // Serialize persistent scratch buffer reuse across concurrent scorers on the same model.
    std::lock_guard<std::mutex> scratch_lock(mf->scratch_mutex);

    for (int64_t start = 0; start < nrow; start += max_chunk_rows) {
      const int64_t chunk = std::min<int64_t>(max_chunk_rows, nrow - start);
      const size_t in_bytes = static_cast<size_t>(chunk) * row_bytes;
      const size_t out_bytes = static_cast<size_t>(chunk) * sizeof(MetalIFScoreAccum);
      const float* chunk_in = data_row_major + static_cast<size_t>(start) * ncol;

      id<MTLBuffer> in_buf = TryWrapPageAlignedNoCopyIF(dev, chunk_in, in_bytes, ctx.MaxBufferLength());
      if (in_buf == nil) {
        if (mf->score_in_buf == nil || mf->score_in_cap < in_bytes) {
          const size_t grow = std::max<size_t>(in_bytes, mf->score_in_cap + (mf->score_in_cap >> 1));
          mf->score_in_buf = [dev newBufferWithLength:grow options:MTLResourceStorageModeShared];
          if (mf->score_in_buf == nil) {
            Log::Fatal("ScoreIsolationForestMetal: failed to allocate %zu-byte input buffer.", grow);
          }
          mf->score_in_cap = grow;
        }
        std::memcpy([mf->score_in_buf contents], chunk_in, in_bytes);
        in_buf = mf->score_in_buf;
      }

      if (mf->score_out_buf == nil || mf->score_out_cap < out_bytes) {
        const size_t grow = std::max<size_t>(out_bytes, mf->score_out_cap + (mf->score_out_cap >> 1));
        mf->score_out_buf = [dev newBufferWithLength:grow options:MTLResourceStorageModeShared];
        if (mf->score_out_buf == nil) {
          Log::Fatal("ScoreIsolationForestMetal: failed to allocate %zu-byte output buffer.", grow);
        }
        mf->score_out_cap = grow;
      }
      id<MTLBuffer> out_buf = mf->score_out_buf;

      MetalIFParams params{};
      params.nrow = static_cast<uint32_t>(chunk);
      params.ncol = static_cast<uint32_t>(model.num_features);
      params.num_trees = static_cast<uint32_t>(model.num_trees);
      params.stride_nodes = static_cast<uint32_t>(model.stride_nodes);
      params.k_obl = static_cast<uint32_t>(model.oblique_num_features);

      id<MTLCommandBuffer> cmd = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:pso];
      if (is_axis) {
        [enc setBuffer:in_buf offset:0 atIndex:0];
        [enc setBuffer:nodes_buf offset:0 atIndex:1];
        [enc setBuffer:out_buf offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
      } else {
        [enc setBuffer:in_buf offset:0 atIndex:0];
        [enc setBuffer:nodes_buf offset:0 atIndex:1];
        [enc setBuffer:proj_cols_buf offset:0 atIndex:2];
        [enc setBuffer:proj_weights_buf offset:0 atIndex:3];
        [enc setBuffer:proj_impute_buf offset:0 atIndex:4];
        [enc setBuffer:out_buf offset:0 atIndex:5];
        [enc setBytes:&params length:sizeof(params) atIndex:6];
      }
      const NSUInteger tg_w = std::min<NSUInteger>(256, pso.maxTotalThreadsPerThreadgroup);
      const NSUInteger num_tg = (static_cast<NSUInteger>(chunk) + tg_w - 1) / tg_w;
      [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tg_w, 1, 1)];
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      CheckIFCmd(cmd, "ScoreIsolationForestMetal");

      const auto* acc = reinterpret_cast<const MetalIFScoreAccum*>([out_buf contents]);
      for (int64_t i = 0; i < chunk; ++i) {
        const double sum_depth = (static_cast<double>(acc[i].hi) + static_cast<double>(acc[i].lo)) +
                                 static_cast<double>(acc[i].unsplit_hits) * c_psi;
        const double mean_depth = sum_depth * inv_num_trees;
        out_scores[start + i] = std::exp2(-(mean_depth / c_psi));
      }
    }

    // Release oversized one-off scratch buffers (> 16 MiB) so models do not retain huge RAM.
    constexpr size_t kMaxRetainedScratch = 16ULL << 20;
    if (mf->score_in_cap > kMaxRetainedScratch) {
      mf->score_in_buf = nil;
      mf->score_in_cap = 0;
    }
    if (mf->score_out_cap > kMaxRetainedScratch) {
      mf->score_out_buf = nil;
      mf->score_out_cap = 0;
    }
  }
}

}  // namespace Falcata

#endif  // USE_METAL
