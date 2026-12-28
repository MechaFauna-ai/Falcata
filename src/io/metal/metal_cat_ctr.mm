/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "metal_cat_ctr.hpp"

#ifdef USE_METAL

#include <Falcata/c_api.h>
#include <Falcata/utils/log.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <mach/vm_page_size.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "../../metal/metal_context.hpp"
#include "metal_soft_fp64_msl.hpp"

namespace Falcata {

namespace {

// 1e100 in IEEE-754 binary64 bits.
// Constant also used in MSL ComputeSmoothedCTR.
struct alignas(16) MetalCatCTRParams {
  int64_t nrow;
  int64_t row_stride;
  int64_t col_stride;
  int32_t num_raw;
  int32_t out_width;
  int32_t ctr_col_off;
  int32_t num_specs;
  int32_t num_priors;
  int32_t num_targets;
  int32_t feats_per_spec;
  uint32_t has_rsfc;
  uint32_t in_is_f64;
  uint32_t out_is_f64;
  uint32_t off_spec_col0;
  uint32_t off_spec_col1;
  uint32_t off_rsfc_spec_cols;
  uint32_t pad0;
  int64_t off_table_offsets;
  int64_t off_rsfc_spec_offsets;
  int64_t off_col_bin_offsets;
  int64_t off_table_keys;
  int64_t off_table_counts;
  int64_t off_table_sums;
  int64_t off_global_priors;
  int64_t off_priors;
  int64_t off_col_bin_edges;
  int64_t off_global_priors_f32;
  int64_t off_priors_f32;
  uint32_t use_f32_fast;
  uint32_t pad1;
};

static const char* const kCatCTRMetalBodyMSL = R"MSL(
constant ulong kF64PriorLarge = 0x54B249AD2594C37DUL;  // 1e100

struct MetalCatCTRParams {
  long nrow;
  long row_stride;
  long col_stride;
  int num_raw;
  int out_width;
  int ctr_col_off;
  int num_specs;
  int num_priors;
  int num_targets;
  int feats_per_spec;
  uint has_rsfc;
  uint in_is_f64;
  uint out_is_f64;
  uint off_spec_col0;
  uint off_spec_col1;
  uint off_rsfc_spec_cols;
  uint pad0;
  long off_table_offsets;
  long off_rsfc_spec_offsets;
  long off_col_bin_offsets;
  long off_table_keys;
  long off_table_counts;
  long off_table_sums;
  long off_global_priors;
  long off_priors;
  long off_col_bin_edges;
  long off_global_priors_f32;
  long off_priors_f32;
  uint use_f32_fast;
  uint pad1;
};

inline float fast_log1p_nonneg_f32(float cnt) {
  if (!(cnt > 0.0f)) return 0.0f;
  if (cnt < 0.01f) {
    return cnt * (1.0f - cnt * (0.5f - cnt * (0.33333334f - cnt * 0.25f)));
  }
  float u = 1.0f + cnt;
  float c = cnt - (u - 1.0f);
  return log(u) + (c != 0.0f ? (c / u) : 0.0f);
}

inline float2 df_two_sum(float a, float b) {
  float s = a + b;
  float v = s - a;
  float e = (a - (s - v)) + (b - v);
  return float2(s, e);
}

inline float2 df_two_prod(float a, float b) {
  float p = a * b;
  float e = fma(a, b, -p);
  return float2(p, e);
}

inline float2 df_add(float2 a, float2 b) {
  float2 s = df_two_sum(a.x, b.x);
  float2 t = df_two_sum(a.y, b.y);
  s.y += t.x;
  float2 s2 = df_two_sum(s.x, s.y);
  s2.y += t.y;
  return df_two_sum(s2.x, s2.y);
}

inline float2 df_mul(float2 a, float2 b) {
  float2 p = df_two_prod(a.x, b.x);
  p.y += fma(a.x, b.y, a.y * b.x);
  return df_two_sum(p.x, p.y);
}

inline float df_div_to_f32(float2 a, float2 b) {
  float q1 = a.x / b.x;
  float2 r = df_add(a, -df_mul(float2(q1, 0.0f), b));
  float q2 = r.x / b.x;
  return q1 + q2;
}

inline float compute_smoothed_ctr_df(float sum_f, float cnt_f, float2 a_df, float2 gp_df) {
  float2 num = df_add(float2(sum_f, 0.0f), df_mul(a_df, gp_df));
  float2 den = df_add(float2(cnt_f, 0.0f), a_df);
  return df_div_to_f32(num, den);
}

inline ulong mix_rsfc(ulong h, uint code) {
  h ^= ulong(code) + 0x9e3779b97f4a7c15UL + (h << 6) + (h >> 2);
  h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9UL;
  h = (h ^ (h >> 27)) * 0x94d049bb133111ebUL;
  return h ^ (h >> 31);
}

inline ulong read_src_f64_bits(device const float* src_f32,
                               device const ulong* src_f64,
                               uint in_is_f64,
                               long idx) {
  if (in_is_f64 != 0u) {
    return src_f64[idx];
  }
  return f64_from_f32(src_f32[idx]);
}

inline void write_dst_f32_val(device float* dst_f32,
                              device ulong* dst_f64,
                              uint out_is_f64,
                              ulong idx,
                              float val) {
  if (out_is_f64 != 0u) {
    dst_f64[idx] = f64_from_f32(val);
  } else {
    dst_f32[idx] = val;
  }
}

inline uint encode_rsfc_col(int col,
                            ulong v_bits,
                            device const long* col_bin_offsets,
                            device const ulong* col_bin_edges) {
  long blo = col_bin_offsets[col];
  long bhi = col_bin_offsets[col + 1];
  if (blo == bhi) {
    return encode_cat_code_f64_bits(v_bits);
  }
  if (!f64_is_finite(v_bits)) {
    return 0u;
  }
  float qf = f64_to_f32(v_bits);
  if (!isfinite(qf)) {
    return 0u;
  }
  ulong qv = f64_from_f32(qf);
  long l = blo;
  long r = bhi;
  while (l < r) {
    long mid = l + ((r - l) >> 1);
    if (f64_lt(col_bin_edges[mid], qv)) {
      l = mid + 1;
    } else {
      r = mid;
    }
  }
  return uint(l - blo + 1);
}

inline ulong compute_smoothed_ctr_f64(ulong sum_y, ulong cnt, ulong a, ulong gp) {
  if (f64_le(a, kF64PriorLarge)) {
    ulong num = f64_add(sum_y, f64_mul(a, gp));
    ulong den = f64_add(cnt, a);
    return f64_div(num, den);
  }
  if (!f64_gt(cnt, 0UL)) {
    return gp;
  }
  ulong t = f64_div(cnt, a);
  if (!f64_is_finite(t) || !f64_gt(t, 0UL)) {
    return gp;
  }
  ulong inv = f64_div(kF64One, f64_add(kF64One, t));
  ulong term1 = f64_mul(f64_mul(t, inv), f64_div(sum_y, cnt));
  ulong term2 = f64_mul(inv, gp);
  return f64_add(term1, term2);
}

inline long lookup_spec_entry(constant MetalCatCTRParams& p,
                              device const float* src_f32,
                              device const ulong* src_f64,
                              device const int* buf_i32,
                              device const long* buf_i64,
                              device const ulong* buf_u64,
                              device const ulong* buf_f64,
                              long row_base,
                              int s) {
  ulong key = 0UL;
  bool is_rsfc_spec = false;
  long rlo = 0;
  long rhi = 0;
  if (p.has_rsfc != 0u) {
    rlo = buf_i64[p.off_rsfc_spec_offsets + long(s)];
    rhi = buf_i64[p.off_rsfc_spec_offsets + long(s) + 1];
    is_rsfc_spec = (rhi > rlo);
  }
  if (is_rsfc_spec) {
    device const int* rsfc_cols = buf_i32 + p.off_rsfc_spec_cols;
    device const long* col_bin_offsets = buf_i64 + p.off_col_bin_offsets;
    device const ulong* col_bin_edges = buf_f64 + p.off_col_bin_edges;
    ulong h = 0x243f6a8885a308d3UL ^ ulong(rhi - rlo);
    for (long pos = rlo; pos < rhi; ++pos) {
      int c = rsfc_cols[pos];
      ulong vc = read_src_f64_bits(src_f32, src_f64, p.in_is_f64, row_base + long(c) * p.col_stride);
      h = mix_rsfc(h, encode_rsfc_col(c, vc, col_bin_offsets, col_bin_edges));
    }
    key = h;
  } else {
    int c0 = buf_i32[p.off_spec_col0 + uint(s)];
    int c1 = buf_i32[p.off_spec_col1 + uint(s)];
    ulong v0 = read_src_f64_bits(src_f32, src_f64, p.in_is_f64, row_base + long(c0) * p.col_stride);
    uint k0 = encode_cat_code_f64_bits(v0);
    key = ulong(k0);
    if (c1 >= 0) {
      ulong v1 = read_src_f64_bits(src_f32, src_f64, p.in_is_f64, row_base + long(c1) * p.col_stride);
      uint k1 = encode_cat_code_f64_bits(v1);
      key = (ulong(k0) << 32) | ulong(k1);
    }
  }
  long lo = buf_i64[p.off_table_offsets + long(s)];
  long hi = buf_i64[p.off_table_offsets + long(s) + 1];
  device const ulong* table_keys = buf_u64 + p.off_table_keys;
  long l = lo;
  long h = hi;
  while (l < h) {
    long mid = l + ((h - l) >> 1);
    if (table_keys[mid] < key) {
      l = mid + 1;
    } else {
      h = mid;
    }
  }
  return (l < hi && table_keys[l] == key) ? l : -1;
}

// Coalesced simdgroup-per-row raw copy (preserves full f64 bits when in_is_f64 && out_is_f64).
kernel void cat_ctr_copy_raw_simd(
    device const float* src_f32 [[buffer(0)]],
    device float* dst_f32 [[buffer(1)]],
    constant MetalCatCTRParams& p [[buffer(2)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]]) {
  device const ulong* src_f64 = reinterpret_cast<device const ulong*>(src_f32);
  device ulong* dst_f64 = reinterpret_cast<device ulong*>(dst_f32);
  long r = long(tg_id) * long(sgs_per_tg) + long(sg_id);
  if (r >= p.nrow) return;
  long src_row = r * p.row_stride;
  ulong dst_row = ulong(r) * ulong(p.out_width);
  for (long c = long(lane); c < long(p.num_raw); c += 32) {
    long sidx = src_row + c * p.col_stride;
    ulong didx = dst_row + ulong(c);
    if (p.in_is_f64 != 0u && p.out_is_f64 != 0u) {
      dst_f64[didx] = src_f64[sidx];
    } else if (p.in_is_f64 == 0u && p.out_is_f64 == 0u) {
      dst_f32[didx] = src_f32[sidx];
    } else if (p.in_is_f64 != 0u) {
      dst_f32[didx] = f64_to_f32(src_f64[sidx]);
    } else {
      dst_f64[didx] = f64_from_f32(src_f32[sidx]);
    }
  }
}

// 2D 1-thread-per-(row, spec) kernel for small feats_per_spec (< 8).
kernel void cat_ctr_lookup_small_2d(
    device const float* src_f32 [[buffer(0)]],
    device float* dst_f32 [[buffer(1)]],
    device const int* buf_i32 [[buffer(2)]],
    device const long* buf_i64 [[buffer(3)]],
    device const ulong* buf_u64 [[buffer(4)]],
    device const float* buf_f32 [[buffer(5)]],
    device const ulong* buf_f64 [[buffer(6)]],
    constant MetalCatCTRParams& p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]) {
  long r = long(gid.x);
  int s = int(gid.y);
  if (r >= p.nrow || s >= p.num_specs) return;

  device const ulong* src_f64 = reinterpret_cast<device const ulong*>(src_f32);
  device ulong* dst_f64 = reinterpret_cast<device ulong*>(dst_f32);
  long row_base = r * p.row_stride;
  long eidx = lookup_spec_entry(p, src_f32, src_f64, buf_i32, buf_i64, buf_u64, buf_f64, row_base, s);
  bool found = (eidx >= 0);

  device const float* table_counts = buf_f32 + p.off_table_counts;
  device const float* table_sums = buf_f32 + p.off_table_sums;
  device const ulong* global_priors = buf_f64 + p.off_global_priors;
  device const ulong* priors = buf_f64 + p.off_priors;

  float cnt_f = found ? table_counts[eidx] : 0.0f;
  ulong dst_base = ulong(r) * ulong(p.out_width) + ulong(p.ctr_col_off) + ulong(s) * ulong(p.feats_per_spec);
  long sum_base = found ? (eidx * long(p.num_targets)) : 0;

  if (p.use_f32_fast != 0u && cnt_f <= 1e18f) {
    device const float* gp_df = buf_f32 + p.off_global_priors_f32;
    device const float* pr_df = buf_f32 + p.off_priors_f32;
    write_dst_f32_val(dst_f32, dst_f64, p.out_is_f64, dst_base, fast_log1p_nonneg_f32(cnt_f));
    ulong off = 1UL;
    for (int t = 0; t < p.num_targets; ++t) {
      float sum_f = found ? table_sums[sum_base + long(t)] : 0.0f;
      float2 gp_v = float2(gp_df[2 * t], gp_df[2 * t + 1]);
      bool safe_f = (fabs(sum_f) <= 1e18f);
      for (int pi = 0; pi < p.num_priors; ++pi) {
        float val;
        if (safe_f) {
          float2 a_v = float2(pr_df[2 * pi], pr_df[2 * pi + 1]);
          val = compute_smoothed_ctr_df(sum_f, cnt_f, a_v, gp_v);
        } else {
          val = f64_to_f32(compute_smoothed_ctr_f64(
              f64_from_f32(sum_f), f64_from_f32(cnt_f), priors[pi], global_priors[t]));
        }
        write_dst_f32_val(dst_f32, dst_f64, p.out_is_f64, dst_base + off, val);
        off += 1UL;
      }
    }
    return;
  }

  ulong cnt = f64_from_f32(cnt_f);
  write_dst_f32_val(dst_f32, dst_f64, p.out_is_f64, dst_base, f64_to_f32(f64_log1p_nonneg(cnt)));
  ulong off = 1UL;
  for (int t = 0; t < p.num_targets; ++t) {
    ulong sum_y = found ? f64_from_f32(table_sums[sum_base + long(t)]) : 0UL;
    ulong gp = global_priors[t];
    for (int pi = 0; pi < p.num_priors; ++pi) {
      ulong a = priors[pi];
      ulong ctr_bits = compute_smoothed_ctr_f64(sum_y, cnt, a, gp);
      write_dst_f32_val(dst_f32, dst_f64, p.out_is_f64, dst_base + off, f64_to_f32(ctr_bits));
      off += 1UL;
    }
  }
}

// 2D 32-row-parallel simdgroup-cooperative lookup kernel for wide feats_per_spec (>= 8, e.g. multiclass).
kernel void cat_ctr_lookup_simd32(
    device const float* src_f32 [[buffer(0)]],
    device float* dst_f32 [[buffer(1)]],
    device const int* buf_i32 [[buffer(2)]],
    device const long* buf_i64 [[buffer(3)]],
    device const ulong* buf_u64 [[buffer(4)]],
    device const float* buf_f32 [[buffer(5)]],
    device const ulong* buf_f64 [[buffer(6)]],
    constant MetalCatCTRParams& p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]]) {
  int s = int(tg_id.y);
  if (s >= p.num_specs) return;
  long sg_global = long(tg_id.x) * long(sgs_per_tg) + long(sg_id);
  long r_base = sg_global * 32;
  if (r_base >= p.nrow) return;

  device const ulong* src_f64 = reinterpret_cast<device const ulong*>(src_f32);
  device ulong* dst_f64 = reinterpret_cast<device ulong*>(dst_f32);

  long my_r = r_base + long(lane);
  long my_eidx = -1;
  if (my_r < p.nrow) {
    my_eidx = lookup_spec_entry(p, src_f32, src_f64, buf_i32, buf_i64, buf_u64, buf_f64, my_r * p.row_stride, s);
  }

  device const float* table_counts = buf_f32 + p.off_table_counts;
  device const float* table_sums = buf_f32 + p.off_table_sums;
  device const ulong* global_priors = buf_f64 + p.off_global_priors;
  device const ulong* priors = buf_f64 + p.off_priors;

  int active_rows = int(min(long(32), p.nrow - r_base));
  long total_tp = long(p.num_targets) * long(p.num_priors);
  ulong spec_off = ulong(p.ctr_col_off) + ulong(s) * ulong(p.feats_per_spec);

  for (int k = 0; k < active_rows; ++k) {
    uint e_lo = simd_shuffle(uint(ulong(my_eidx)), ushort(k));
    uint e_hi = simd_shuffle(uint(ulong(my_eidx) >> 32), ushort(k));
    long eidx = long((ulong(e_hi) << 32) | ulong(e_lo));
    bool found = (eidx >= 0);
    float cnt_f = found ? table_counts[eidx] : 0.0f;
    long sum_base = found ? (eidx * long(p.num_targets)) : 0;
    ulong dst_base = ulong(r_base + long(k)) * ulong(p.out_width) + spec_off;
    bool fast_row = (p.use_f32_fast != 0u && cnt_f <= 1e18f);
    if (lane == 0u) {
      float lp = fast_row ? fast_log1p_nonneg_f32(cnt_f) : f64_to_f32(f64_log1p_nonneg(f64_from_f32(cnt_f)));
      write_dst_f32_val(dst_f32, dst_f64, p.out_is_f64, dst_base, lp);
    }
    device const float* gp_df = buf_f32 + p.off_global_priors_f32;
    device const float* pr_df = buf_f32 + p.off_priors_f32;
    for (long idx_tp = long(lane); idx_tp < total_tp; idx_tp += 32) {
      int t = 0;
      int pi = 0;
      if (p.num_priors == 1) {
        t = int(idx_tp);
        pi = 0;
      } else if (p.num_priors == 2) {
        t = int(idx_tp >> 1);
        pi = int(idx_tp & 1);
      } else {
        int idx32 = int(idx_tp);
        t = idx32 / p.num_priors;
        pi = idx32 - t * p.num_priors;
      }
      float sum_f = found ? table_sums[sum_base + long(t)] : 0.0f;
      float val;
      if (fast_row && fabs(sum_f) <= 1e18f) {
        float2 a_v = float2(pr_df[2 * pi], pr_df[2 * pi + 1]);
        float2 gp_v = float2(gp_df[2 * t], gp_df[2 * t + 1]);
        val = compute_smoothed_ctr_df(sum_f, cnt_f, a_v, gp_v);
      } else {
        ulong ctr_bits = compute_smoothed_ctr_f64(
            f64_from_f32(sum_f), f64_from_f32(cnt_f), priors[pi], global_priors[t]);
        val = f64_to_f32(ctr_bits);
      }
      write_dst_f32_val(dst_f32, dst_f64, p.out_is_f64, dst_base + 1UL + ulong(idx_tp), val);
    }
  }
}
)MSL";

const std::string& GetCatCTRMSLSource() {
  static const std::string src = std::string(metal::kMetalSoftFP64MSLHeader) + "\n" + kCatCTRMetalBodyMSL;
  return src;
}

id<MTLComputePipelineState> GetCatCTRPipeline(const char* fn_name) {
  auto& ctx = metal::MetalContext::Instance();
  void* raw = ctx.GetOrCreatePipeline("cat_ctr_transform_v1", GetCatCTRMSLSource().c_str(), fn_name,
                                      metal::MetalMathMode::kSafe);
  if (raw == nullptr) {
    Log::Fatal("Metal CatCTRPool: failed to compile pipeline '%s'", fn_name);
  }
  return (__bridge id<MTLComputePipelineState>)raw;
}

id<MTLBuffer> TryWrapPageAlignedNoCopy(id<MTLDevice> dev, void* ptr, size_t nbytes, bool* out_wrapped) {
  *out_wrapped = false;
  if (ptr == nullptr || nbytes == 0) return nil;
  const size_t ps = static_cast<size_t>(vm_page_size);
  if (ps == 0 || (reinterpret_cast<uintptr_t>(ptr) % ps) != 0) return nil;
  if (nbytes > std::numeric_limits<size_t>::max() - ps) return nil;
  const size_t aligned = ((nbytes + ps - 1u) / ps) * ps;
  if (aligned > [dev maxBufferLength]) return nil;
  id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:ptr
                                             length:aligned
                                            options:MTLResourceStorageModeShared
                                        deallocator:nil];
  if (buf != nil) {
    *out_wrapped = true;
  }
  return buf;
}

}  // namespace

struct MetalDeviceCatCTRPool::Impl {
  int32_t num_raw_features = 0;
  int32_t num_ctr_features = 0;
  int32_t num_specs = 0;
  int32_t num_priors = 0;
  int32_t num_targets = 0;
  bool has_rsfc = false;

  id<MTLBuffer> buf_i32 = nil;
  id<MTLBuffer> buf_i64 = nil;
  id<MTLBuffer> buf_u64 = nil;
  id<MTLBuffer> buf_f32 = nil;
  id<MTLBuffer> buf_f64 = nil;

  uint32_t off_spec_col0 = 0;
  uint32_t off_spec_col1 = 0;
  uint32_t off_rsfc_spec_cols = 0;

  int64_t off_table_offsets = 0;
  int64_t off_rsfc_spec_offsets = 0;
  int64_t off_col_bin_offsets = 0;

  int64_t off_table_keys = 0;

  int64_t off_table_counts = 0;
  int64_t off_table_sums = 0;
  int64_t off_global_priors_f32 = 0;
  int64_t off_priors_f32 = 0;
  bool f32_safe = true;

  int64_t off_global_priors = 0;
  int64_t off_priors = 0;
  int64_t off_col_bin_edges = 0;

  ~Impl() {
    buf_i32 = nil;
    buf_i64 = nil;
    buf_u64 = nil;
    buf_f32 = nil;
    buf_f64 = nil;
  }
};

MetalDeviceCatCTRPool::MetalDeviceCatCTRPool(const EmbeddedCatCTRPool& host_pool)
    : impl_(new Impl()) {
  @autoreleasepool {
    auto& ctx = metal::MetalContext::Instance();
    if (!ctx.IsAvailable()) {
      Log::Fatal("MetalDeviceCatCTRPool: Apple Metal GPU is not available.");
    }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    const size_t max_buf = ctx.MaxBufferLength();

    impl_->num_raw_features = host_pool.num_raw_features;
    impl_->num_ctr_features = host_pool.num_ctr_features;
    impl_->num_specs = host_pool.num_specs;
    impl_->num_priors = static_cast<int32_t>(host_pool.priors.size());
    impl_->num_targets = host_pool.num_targets;
    impl_->has_rsfc = host_pool.HasRSFC();

    // 1) int32 buffer: spec_col0, spec_col1, rsfc_spec_cols
    std::vector<int32_t> vec_i32;
    vec_i32.reserve(host_pool.spec_col0.size() + host_pool.spec_col1.size() +
                    (impl_->has_rsfc ? host_pool.rsfc_spec_cols.size() : 0u) + 4u);
    impl_->off_spec_col0 = static_cast<uint32_t>(vec_i32.size());
    vec_i32.insert(vec_i32.end(), host_pool.spec_col0.begin(), host_pool.spec_col0.end());
    impl_->off_spec_col1 = static_cast<uint32_t>(vec_i32.size());
    vec_i32.insert(vec_i32.end(), host_pool.spec_col1.begin(), host_pool.spec_col1.end());
    impl_->off_rsfc_spec_cols = static_cast<uint32_t>(vec_i32.size());
    if (impl_->has_rsfc) {
      vec_i32.insert(vec_i32.end(), host_pool.rsfc_spec_cols.begin(), host_pool.rsfc_spec_cols.end());
    }
    if (vec_i32.size() < 4u) vec_i32.resize(4u, 0);

    // 2) int64 buffer: table_offsets, rsfc_spec_offsets, col_bin_offsets
    std::vector<int64_t> vec_i64;
    vec_i64.reserve(host_pool.table_offsets.size() +
                    (impl_->has_rsfc ? (host_pool.rsfc_spec_offsets.size() + host_pool.col_bin_offsets.size()) : 0u) +
                    2u);
    impl_->off_table_offsets = static_cast<int64_t>(vec_i64.size());
    vec_i64.insert(vec_i64.end(), host_pool.table_offsets.begin(), host_pool.table_offsets.end());
    impl_->off_rsfc_spec_offsets = static_cast<int64_t>(vec_i64.size());
    if (impl_->has_rsfc) {
      vec_i64.insert(vec_i64.end(), host_pool.rsfc_spec_offsets.begin(), host_pool.rsfc_spec_offsets.end());
    }
    impl_->off_col_bin_offsets = static_cast<int64_t>(vec_i64.size());
    if (impl_->has_rsfc) {
      vec_i64.insert(vec_i64.end(), host_pool.col_bin_offsets.begin(), host_pool.col_bin_offsets.end());
    }
    if (vec_i64.size() < 2u) vec_i64.resize(2u, 0);

    // 3) uint64 buffer: table_keys
    std::vector<uint64_t> vec_u64;
    impl_->off_table_keys = 0;
    vec_u64.assign(host_pool.table_keys.begin(), host_pool.table_keys.end());
    if (vec_u64.size() < 2u) vec_u64.resize(2u, 0ULL);

    // 4) float32 buffer: table_counts, table_sums, double-float pairs (hi, lo) for global_priors and priors
    std::vector<float> vec_f32;
    vec_f32.reserve(host_pool.table_counts.size() + host_pool.table_sums.size() +
                    2u * (host_pool.global_priors.size() + host_pool.priors.size()) + 4u);
    impl_->off_table_counts = static_cast<int64_t>(vec_f32.size());
    vec_f32.insert(vec_f32.end(), host_pool.table_counts.begin(), host_pool.table_counts.end());
    impl_->off_table_sums = static_cast<int64_t>(vec_f32.size());
    vec_f32.insert(vec_f32.end(), host_pool.table_sums.begin(), host_pool.table_sums.end());
    impl_->f32_safe = true;
    impl_->off_global_priors_f32 = static_cast<int64_t>(vec_f32.size());
    for (double gp : host_pool.global_priors) {
      if (std::fabs(gp) > 1e15) impl_->f32_safe = false;
      const float hi = static_cast<float>(gp);
      const float lo = static_cast<float>(gp - static_cast<double>(hi));
      vec_f32.push_back(hi);
      vec_f32.push_back(lo);
    }
    impl_->off_priors_f32 = static_cast<int64_t>(vec_f32.size());
    for (double pr : host_pool.priors) {
      if (pr < 1e-12 || pr > 1e15) impl_->f32_safe = false;
      const float hi = static_cast<float>(pr);
      const float lo = static_cast<float>(pr - static_cast<double>(hi));
      vec_f32.push_back(hi);
      vec_f32.push_back(lo);
    }
    if (vec_f32.size() < 4u) vec_f32.resize(4u, 0.0f);

    // 5) float64-bits buffer: global_priors, priors, col_bin_edges
    std::vector<uint64_t> vec_f64;
    vec_f64.reserve(host_pool.global_priors.size() + host_pool.priors.size() +
                    (impl_->has_rsfc ? host_pool.col_bin_edges.size() : 0u) + 2u);
    auto append_f64 = [&](const std::vector<double>& src) -> int64_t {
      const int64_t off = static_cast<int64_t>(vec_f64.size());
      for (double v : src) {
        uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        vec_f64.push_back(bits);
      }
      return off;
    };
    impl_->off_global_priors = append_f64(host_pool.global_priors);
    impl_->off_priors = append_f64(host_pool.priors);
    impl_->off_col_bin_edges = impl_->has_rsfc ? append_f64(host_pool.col_bin_edges) : 0;
    if (vec_f64.size() < 2u) vec_f64.resize(2u, 0ULL);

    auto make_buf = [&](const void* src, size_t nbytes, const char* name) -> id<MTLBuffer> {
      if (nbytes > max_buf) {
        Log::Fatal("MetalDeviceCatCTRPool: %s (%zu bytes) exceeds Metal maxBufferLength (%zu)",
                   name, nbytes, max_buf);
      }
      id<MTLBuffer> b = [dev newBufferWithBytes:src length:nbytes options:MTLResourceStorageModeShared];
      if (b == nil) {
        Log::Fatal("MetalDeviceCatCTRPool: failed to allocate Metal buffer %s (%zu bytes)", name, nbytes);
      }
      return b;
    };

    impl_->buf_i32 = make_buf(vec_i32.data(), vec_i32.size() * sizeof(int32_t), "buf_i32");
    impl_->buf_i64 = make_buf(vec_i64.data(), vec_i64.size() * sizeof(int64_t), "buf_i64");
    impl_->buf_u64 = make_buf(vec_u64.data(), vec_u64.size() * sizeof(uint64_t), "buf_u64");
    impl_->buf_f32 = make_buf(vec_f32.data(), vec_f32.size() * sizeof(float), "buf_f32");
    impl_->buf_f64 = make_buf(vec_f64.data(), vec_f64.size() * sizeof(uint64_t), "buf_f64");
  }
}

MetalDeviceCatCTRPool::~MetalDeviceCatCTRPool() = default;

int32_t MetalDeviceCatCTRPool::num_raw_features() const { return impl_->num_raw_features; }
int32_t MetalDeviceCatCTRPool::num_ctr_features() const { return impl_->num_ctr_features; }
int32_t MetalDeviceCatCTRPool::num_specs() const { return impl_->num_specs; }
int32_t MetalDeviceCatCTRPool::num_priors() const { return impl_->num_priors; }
int32_t MetalDeviceCatCTRPool::num_targets() const { return impl_->num_targets; }
bool MetalDeviceCatCTRPool::has_rsfc() const { return impl_->has_rsfc; }

bool CanTransformCatCTRMetal(const EmbeddedCatCTRPool& pool,
                             int64_t nrow,
                             int32_t ncol,
                             int data_type,
                             int copy_orig,
                             int out_dtype) {
  (void)copy_orig;
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) return false;
  if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) return false;
  if (out_dtype != C_API_DTYPE_FLOAT32 && out_dtype != C_API_DTYPE_FLOAT64) return false;
  if (nrow <= 0) return true;
  if (ncol < pool.num_raw_features) return false;
  const size_t max_buf = ctx.MaxBufferLength();
  const size_t key_bytes = std::max<size_t>(16u, pool.table_keys.size() * sizeof(uint64_t));
  const size_t sum_bytes = std::max<size_t>(16u, (pool.table_counts.size() + pool.table_sums.size()) * sizeof(float));
  if (key_bytes > max_buf || sum_bytes > max_buf) return false;
  return true;
}

void EncodeCatCTRTransformMetal(const MetalDeviceCatCTRPool& dev_pool,
                                void* cmd_buf_raw,
                                void* src_mtl_buf_raw,
                                int64_t src_byte_offset,
                                int data_type,
                                int64_t nrow,
                                int64_t row_stride,
                                int64_t col_stride,
                                int copy_orig,
                                int out_dtype,
                                int32_t out_width,
                                void* dst_mtl_buf_raw,
                                int64_t dst_byte_offset,
                                bool force_exact_fp64) {
  if (nrow <= 0) return;
  @autoreleasepool {
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cmd_buf_raw;
    id<MTLBuffer> src_buf = (__bridge id<MTLBuffer>)src_mtl_buf_raw;
    id<MTLBuffer> dst_buf = (__bridge id<MTLBuffer>)dst_mtl_buf_raw;
    const auto* d = dev_pool.impl();

    MetalCatCTRParams params{};
    params.nrow = nrow;
    params.row_stride = row_stride;
    params.col_stride = col_stride;
    params.num_raw = d->num_raw_features;
    params.out_width = out_width;
    params.ctr_col_off = (copy_orig != 0) ? d->num_raw_features : 0;
    params.num_specs = d->num_specs;
    params.num_priors = d->num_priors;
    params.num_targets = d->num_targets;
    params.feats_per_spec = 1 + d->num_targets * d->num_priors;
    params.has_rsfc = d->has_rsfc ? 1u : 0u;
    params.in_is_f64 = (data_type == C_API_DTYPE_FLOAT64) ? 1u : 0u;
    params.out_is_f64 = (out_dtype == C_API_DTYPE_FLOAT64) ? 1u : 0u;
    params.off_spec_col0 = d->off_spec_col0;
    params.off_spec_col1 = d->off_spec_col1;
    params.off_rsfc_spec_cols = d->off_rsfc_spec_cols;
    params.off_table_offsets = d->off_table_offsets;
    params.off_rsfc_spec_offsets = d->off_rsfc_spec_offsets;
    params.off_col_bin_offsets = d->off_col_bin_offsets;
    params.off_table_keys = d->off_table_keys;
    params.off_table_counts = d->off_table_counts;
    params.off_table_sums = d->off_table_sums;
    params.off_global_priors = d->off_global_priors;
    params.off_priors = d->off_priors;
    params.off_col_bin_edges = d->off_col_bin_edges;
    params.off_global_priors_f32 = d->off_global_priors_f32;
    params.off_priors_f32 = d->off_priors_f32;
    params.use_f32_fast = (!force_exact_fp64 && d->f32_safe) ? 1u : 0u;

    // Fetch all required pipelines BEFORE opening the compute encoder so any error cannot leak an un-ended encoder.
    id<MTLComputePipelineState> copy_pso =
        (copy_orig != 0 && d->num_raw_features > 0) ? GetCatCTRPipeline("cat_ctr_copy_raw_simd") : nil;
    id<MTLComputePipelineState> lookup_pso = nil;
    if (d->num_specs > 0) {
      lookup_pso = (params.feats_per_spec < 8) ? GetCatCTRPipeline("cat_ctr_lookup_small_2d")
                                               : GetCatCTRPipeline("cat_ctr_lookup_simd32");
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
      Log::Fatal("Metal CatCTRPool: failed to create MTLComputeCommandEncoder");
    }

    if (copy_pso != nil) {
      [enc setComputePipelineState:copy_pso];
      [enc setBuffer:src_buf offset:static_cast<NSUInteger>(src_byte_offset) atIndex:0];
      [enc setBuffer:dst_buf offset:static_cast<NSUInteger>(dst_byte_offset) atIndex:1];
      [enc setBytes:&params length:sizeof(params) atIndex:2];
      const NSUInteger max_t = std::min<NSUInteger>(256u, [copy_pso maxTotalThreadsPerThreadgroup]);
      const NSUInteger sgs_per_tg = std::max<NSUInteger>(1u, max_t / 32u);
      const NSUInteger tg_threads = sgs_per_tg * 32u;
      const NSUInteger num_tgs = static_cast<NSUInteger>((nrow + static_cast<int64_t>(sgs_per_tg) - 1) /
                                                         static_cast<int64_t>(sgs_per_tg));
      [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
    }

    if (lookup_pso != nil) {
      [enc setComputePipelineState:lookup_pso];
      [enc setBuffer:src_buf offset:static_cast<NSUInteger>(src_byte_offset) atIndex:0];
      [enc setBuffer:dst_buf offset:static_cast<NSUInteger>(dst_byte_offset) atIndex:1];
      [enc setBuffer:d->buf_i32 offset:0 atIndex:2];
      [enc setBuffer:d->buf_i64 offset:0 atIndex:3];
      [enc setBuffer:d->buf_u64 offset:0 atIndex:4];
      [enc setBuffer:d->buf_f32 offset:0 atIndex:5];
      [enc setBuffer:d->buf_f64 offset:0 atIndex:6];
      [enc setBytes:&params length:sizeof(params) atIndex:7];
      if (params.feats_per_spec < 8) {
        const NSUInteger tg_x = std::min<NSUInteger>(256u, [lookup_pso maxTotalThreadsPerThreadgroup]);
        [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(nrow), static_cast<NSUInteger>(d->num_specs), 1)
            threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
      } else {
        const NSUInteger max_t = std::min<NSUInteger>(256u, [lookup_pso maxTotalThreadsPerThreadgroup]);
        const NSUInteger sgs_per_tg = std::max<NSUInteger>(1u, max_t / 32u);
        const NSUInteger tg_threads = sgs_per_tg * 32u;
        const int64_t rows_per_tg = static_cast<int64_t>(sgs_per_tg) * 32;
        const NSUInteger num_tgs_x = static_cast<NSUInteger>((nrow + rows_per_tg - 1) / rows_per_tg);
        [enc dispatchThreadgroups:MTLSizeMake(num_tgs_x, static_cast<NSUInteger>(d->num_specs), 1)
            threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
      }
    }

    [enc endEncoding];
  }
}

void TransformCatCTRPoolMetal(const EmbeddedCatCTRPool& pool,
                              const void* data,
                              int data_type,
                              int64_t nrow,
                              int32_t ncol,
                              int is_row_major,
                              int copy_orig,
                              int out_dtype,
                              void* out) {
  if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) {
    Log::Fatal("FLC_CatCTRTransformEx: data_type must be float32 or float64, got %d", data_type);
  }
  if (out_dtype != C_API_DTYPE_FLOAT32 && out_dtype != C_API_DTYPE_FLOAT64) {
    Log::Fatal("FLC_CatCTRTransformEx: out_dtype must be float32 or float64, got %d", out_dtype);
  }
  if (nrow <= 0) return;
  CHECK_NOTNULL(data);
  CHECK_NOTNULL(out);
  if (ncol < pool.num_raw_features) {
    Log::Fatal("FLC_CatCTRTransformEx: ncol (%d) < pool.num_raw_features (%d)", ncol, pool.num_raw_features);
  }

  @autoreleasepool {
    auto& ctx = metal::MetalContext::Instance();
    if (!ctx.IsAvailable()) {
      Log::Fatal("FLC_CatCTRTransformEx: Apple Metal GPU is not available.");
    }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    const size_t max_buf = ctx.MaxBufferLength();

    MetalDeviceCatCTRPool dev_pool(pool);
    const int32_t out_width = (copy_orig != 0 ? pool.num_raw_features : 0) + pool.num_ctr_features;
    const size_t in_elem = (data_type == C_API_DTYPE_FLOAT64) ? sizeof(double) : sizeof(float);
    const size_t out_elem = (out_dtype == C_API_DTYPE_FLOAT64) ? sizeof(double) : sizeof(float);

    if (static_cast<uint64_t>(nrow) > std::numeric_limits<size_t>::max() / (static_cast<size_t>(ncol) * in_elem) ||
        static_cast<uint64_t>(nrow) > std::numeric_limits<size_t>::max() / (static_cast<size_t>(out_width) * out_elem)) {
      Log::Fatal("FLC_CatCTRTransformEx: input or output byte size overflows size_t");
    }
    const size_t total_in_bytes = static_cast<size_t>(nrow) * static_cast<size_t>(ncol) * in_elem;
    const size_t total_out_bytes = static_cast<size_t>(nrow) * static_cast<size_t>(out_width) * out_elem;

    // Fast single-shot path when both input and output fit in one MTLBuffer.
    if (total_in_bytes <= max_buf && total_out_bytes <= max_buf) {
      bool in_wrapped = false;
      bool out_wrapped = false;
      id<MTLBuffer> src_buf = TryWrapPageAlignedNoCopy(dev, const_cast<void*>(data), total_in_bytes, &in_wrapped);
      if (src_buf == nil) {
        src_buf = [dev newBufferWithBytes:data length:total_in_bytes options:MTLResourceStorageModeShared];
        if (src_buf == nil) {
          Log::Fatal("FLC_CatCTRTransformEx: failed to allocate Metal input buffer (%zu bytes)", total_in_bytes);
        }
      }
      id<MTLBuffer> dst_buf = TryWrapPageAlignedNoCopy(dev, out, total_out_bytes, &out_wrapped);
      if (dst_buf == nil) {
        dst_buf = [dev newBufferWithLength:total_out_bytes options:MTLResourceStorageModeShared];
        if (dst_buf == nil) {
          Log::Fatal("FLC_CatCTRTransformEx: failed to allocate Metal output buffer (%zu bytes)", total_out_bytes);
        }
      }

      const int64_t row_stride = (is_row_major != 0) ? static_cast<int64_t>(ncol) : int64_t{1};
      const int64_t col_stride = (is_row_major != 0) ? int64_t{1} : nrow;

      id<MTLCommandBuffer> cb = [queue commandBuffer];
      if (cb == nil) Log::Fatal("FLC_CatCTRTransformEx: failed to create MTLCommandBuffer");
      EncodeCatCTRTransformMetal(dev_pool, (__bridge void*)cb, (__bridge void*)src_buf, 0, data_type, nrow,
                                 row_stride, col_stride, copy_orig, out_dtype, out_width, (__bridge void*)dst_buf, 0);
      [cb commit];
      [cb waitUntilCompleted];
      if ([cb status] == MTLCommandBufferStatusError) {
        Log::Fatal("FLC_CatCTRTransformEx: Metal execution failed: %s",
                   cb.error ? cb.error.localizedDescription.UTF8String : "unknown error");
      }
      if (!out_wrapped) {
        std::memcpy(out, [dst_buf contents], total_out_bytes);
      }
      return;
    }

    // Chunked path for huge matrices exceeding maxBufferLength.
    const size_t max_chunk_bytes = std::min<size_t>(max_buf, size_t(256) << 20);
    const size_t row_in_bytes = static_cast<size_t>(is_row_major ? ncol : pool.num_raw_features) * in_elem;
    const size_t row_out_bytes = static_cast<size_t>(out_width) * out_elem;
    const int64_t chunk_rows = std::max<int64_t>(
        1, static_cast<int64_t>(std::min(max_chunk_bytes / std::max<size_t>(1u, row_in_bytes),
                                         max_chunk_bytes / std::max<size_t>(1u, row_out_bytes))));
    const size_t chunk_in_cap = static_cast<size_t>(std::min(nrow, chunk_rows)) * row_in_bytes;
    const size_t chunk_out_cap = static_cast<size_t>(std::min(nrow, chunk_rows)) * row_out_bytes;
    id<MTLBuffer> src_buf = [dev newBufferWithLength:chunk_in_cap options:MTLResourceStorageModeShared];
    id<MTLBuffer> dst_buf = [dev newBufferWithLength:chunk_out_cap options:MTLResourceStorageModeShared];
    if (src_buf == nil || dst_buf == nil) {
      Log::Fatal("FLC_CatCTRTransformEx: failed to allocate chunked Metal staging buffers");
    }

    const uint8_t* src_bytes = reinterpret_cast<const uint8_t*>(data);
    uint8_t* dst_bytes = reinterpret_cast<uint8_t*>(out);
    for (int64_t r0 = 0; r0 < nrow; r0 += chunk_rows) {
      const int64_t nr = std::min<int64_t>(chunk_rows, nrow - r0);
      int64_t row_stride = 0;
      int64_t col_stride = 0;
      if (is_row_major != 0) {
        const size_t copy_bytes = static_cast<size_t>(nr) * static_cast<size_t>(ncol) * in_elem;
        std::memcpy([src_buf contents], src_bytes + static_cast<size_t>(r0) * static_cast<size_t>(ncol) * in_elem,
                    copy_bytes);
        row_stride = static_cast<int64_t>(ncol);
        col_stride = 1;
      } else {
        // Pack column-major slice for raw columns [0..num_raw_features) contiguously per column.
        uint8_t* stage = reinterpret_cast<uint8_t*>([src_buf contents]);
        for (int32_t c = 0; c < pool.num_raw_features; ++c) {
          const size_t src_off = (static_cast<size_t>(c) * static_cast<size_t>(nrow) + static_cast<size_t>(r0)) * in_elem;
          const size_t dst_off = static_cast<size_t>(c) * static_cast<size_t>(nr) * in_elem;
          std::memcpy(stage + dst_off, src_bytes + src_off, static_cast<size_t>(nr) * in_elem);
        }
        row_stride = 1;
        col_stride = nr;
      }

      id<MTLCommandBuffer> cb = [queue commandBuffer];
      if (cb == nil) Log::Fatal("FLC_CatCTRTransformEx: failed to create MTLCommandBuffer");
      EncodeCatCTRTransformMetal(dev_pool, (__bridge void*)cb, (__bridge void*)src_buf, 0, data_type, nr,
                                 row_stride, col_stride, copy_orig, out_dtype, out_width, (__bridge void*)dst_buf, 0);
      [cb commit];
      [cb waitUntilCompleted];
      if ([cb status] == MTLCommandBufferStatusError) {
        Log::Fatal("FLC_CatCTRTransformEx: Metal execution failed: %s",
                   cb.error ? cb.error.localizedDescription.UTF8String : "unknown error");
      }
      const size_t out_chunk_bytes = static_cast<size_t>(nr) * row_out_bytes;
      std::memcpy(dst_bytes + static_cast<size_t>(r0) * row_out_bytes, [dst_buf contents], out_chunk_bytes);
    }
  }
}

}  // namespace Falcata

#endif  // USE_METAL
