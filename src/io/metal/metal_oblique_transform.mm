/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "../oblique_transform.hpp"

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
#include <mutex>
#include <type_traits>
#include <vector>

#include "../../metal/metal_context.hpp"

namespace Falcata {

namespace {

struct alignas(16) MetalObliqueParams {
  uint32_t nrow;
  uint32_t ncol;
  uint32_t num_proj;
  uint32_t copy_orig;
  uint32_t out_cols;
  uint32_t has_rg;
  int64_t row_stride;
  int64_t col_stride;
};
static_assert(sizeof(MetalObliqueParams) == 48, "MetalObliqueParams must be 48 bytes");

static const char* const kObliqueMetalShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct MetalObliqueParams {
  uint nrow;
  uint ncol;
  uint num_proj;
  uint copy_orig;
  uint out_cols;
  uint has_rg;
  long row_stride;
  long col_stride;
};

inline float normalize_val_rg(float v,
                              uint col,
                              device const float* center,
                              device const float* scale,
                              device const long* rg_offsets,
                              device const float* rg_x,
                              device const float* rg_z) {
  long lo = rg_offsets[col];
  long hi = rg_offsets[col + 1];
  if (hi - lo >= 2) {
    if (isnan(v)) return 0.0f;
    if (v <= rg_x[lo]) return rg_z[lo];
    if (v >= rg_x[hi - 1]) return rg_z[hi - 1];
    long l = lo;
    long r = hi - 1;
    while (l + 1 < r) {
      long mid = l + ((r - l) >> 1);
      if (rg_x[mid] <= v) {
        l = mid;
      } else {
        r = mid;
      }
    }
    float dx = rg_x[l + 1] - rg_x[l];
    float t;
    if (isfinite(dx)) {
      t = (v - rg_x[l]) / dx;
    } else {
      float half_dx = (rg_x[l + 1] * 0.5f) - (rg_x[l] * 0.5f);
      t = ((v * 0.5f) - (rg_x[l] * 0.5f)) / half_dx;
    }
    return rg_z[l] + t * (rg_z[l + 1] - rg_z[l]);
  }
  float ctr = center[col];
  if (isnan(v)) v = ctr;
  return (v - ctr) / scale[col];
}

inline float normalize_val_raw(float v,
                               uint col,
                               device const float* center,
                               device const float* scale) {
  float ctr = center[col];
  if (isnan(v)) v = ctr;
  return (v - ctr) / scale[col];
}

inline float normalize_val(float v,
                           uint col,
                           device const float* center,
                           device const float* scale,
                           device const long* rg_offsets,
                           device const float* rg_x,
                           device const float* rg_z,
                           uint has_rg) {
  if (has_rg != 0u) {
    return normalize_val_rg(v, col, center, scale, rg_offsets, rg_x, rg_z);
  }
  return normalize_val_raw(v, col, center, scale);
}

// Direct 2D kernel: one thread per (out_col, row). Works for any ncol and any stride.
kernel void oblique_transform_direct_f32(
    device const float* src [[buffer(0)]],
    device const long* proj_offsets [[buffer(1)]],
    device const int* proj_cols [[buffer(2)]],
    device const float* proj_weights [[buffer(3)]],
    device const float* center [[buffer(4)]],
    device const float* scale [[buffer(5)]],
    device const long* rg_offsets [[buffer(6)]],
    device const float* rg_x [[buffer(7)]],
    device const float* rg_z [[buffer(8)]],
    device float* dst [[buffer(9)]],
    constant MetalObliqueParams& p [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint col_out = gid.x;
  uint row = gid.y;
  if (row >= p.nrow || col_out >= p.out_cols) return;

  const ulong orig_cols = (p.copy_orig != 0u) ? ulong(p.ncol) : 0ul;
  const ulong out_idx = ulong(row) * ulong(p.out_cols) + ulong(col_out);

  if (ulong(col_out) < orig_cols) {
    long src_idx = long(row) * p.row_stride + long(col_out) * p.col_stride;
    dst[out_idx] = src[src_idx];
    return;
  }

  uint j = uint(ulong(col_out) - orig_cols);
  long t_start = proj_offsets[j];
  long t_end = proj_offsets[j + 1];
  float acc = 0.0f;
  for (long t = t_start; t < t_end; ++t) {
    int c = proj_cols[t];
    long src_idx = long(row) * p.row_stride + long(c) * p.col_stride;
    float nv = normalize_val(src[src_idx], uint(c), center, scale, rg_offsets, rg_x, rg_z, p.has_rg);
    acc += nv * proj_weights[t];
  }
  dst[out_idx] = acc;
}

// Tile-32-rows uniform-projection kernel (ncol <= 64):
// 256 threads (8 SIMDgroups) process a tile of 32 rows.
// 1) Coalesced load + normalize into transposed tg_norm[c * 32 + r_local] (8 KB).
// 2) For each tile of 32 projections, each SIMDgroup evaluates uniform projections across
//    all 32 rows in lockstep (scalar uniform proj_cols/proj_weights, zero divergence,
//    zero bank conflicts), staging into tg_out[r_local * 33 + j_local] (4.2 KB).
// 3) Coalesced store of 32 x 32 output tile to dst.
kernel void oblique_transform_tile32_f32(
    device const float* src [[buffer(0)]],
    device const long* proj_offsets [[buffer(1)]],
    device const int* proj_cols [[buffer(2)]],
    device const float* proj_weights [[buffer(3)]],
    device const float* center [[buffer(4)]],
    device const float* scale [[buffer(5)]],
    device const long* rg_offsets [[buffer(6)]],
    device const float* rg_x [[buffer(7)]],
    device const float* rg_z [[buffer(8)]],
    device float* dst [[buffer(9)]],
    constant MetalObliqueParams& p [[buffer(10)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]],
    uint sg_size [[threads_per_simdgroup]]) {
  const uint row0 = tg_id * 32u;
  if (row0 >= p.nrow) return;
  const uint n_rows = min(32u, p.nrow - row0);
  const ulong orig_cols = (p.copy_orig != 0u) ? ulong(p.ncol) : 0ul;

  threadgroup float tg_norm[64 * 32];
  threadgroup float tg_out[32 * 33];

  // Phase 1: Coalesced load, optional copy_orig, and normalize into tg_norm[c * 32 + r_loc].
  const uint total_in = n_rows * p.ncol;
  if (p.has_rg != 0u) {
    for (uint idx = tid; idx < total_in; idx += tg_size) {
      const uint r_loc = idx / p.ncol;
      const uint c = idx - r_loc * p.ncol;
      const uint row = row0 + r_loc;
      const float raw = src[long(row) * p.row_stride + long(c) * p.col_stride];
      if (p.copy_orig != 0u) {
        dst[ulong(row) * ulong(p.out_cols) + ulong(c)] = raw;
      }
      tg_norm[c * 32u + r_loc] = normalize_val_rg(raw, c, center, scale, rg_offsets, rg_x, rg_z);
    }
  } else {
    for (uint idx = tid; idx < total_in; idx += tg_size) {
      const uint r_loc = idx / p.ncol;
      const uint c = idx - r_loc * p.ncol;
      const uint row = row0 + r_loc;
      const float raw = src[long(row) * p.row_stride + long(c) * p.col_stride];
      if (p.copy_orig != 0u) {
        dst[ulong(row) * ulong(p.out_cols) + ulong(c)] = raw;
      }
      tg_norm[c * 32u + r_loc] = normalize_val_raw(raw, c, center, scale);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2 & 3: Tile projections in blocks of 32 for coalesced output writes.
  for (uint j0 = 0u; j0 < p.num_proj; j0 += 32u) {
    const uint j_cnt = min(32u, p.num_proj - j0);
    for (uint j_loc = sg_id; j_loc < j_cnt; j_loc += sgs_per_tg) {
      const uint j = j0 + j_loc;
      const long t_start = proj_offsets[j];
      const long t_end = proj_offsets[j + 1];
      for (uint r_loc = lane; r_loc < n_rows; r_loc += sg_size) {
        float acc = 0.0f;
        for (long t = t_start; t < t_end; ++t) {
          const uint c = uint(proj_cols[t]);
          acc += tg_norm[c * 32u + r_loc] * proj_weights[t];
        }
        tg_out[r_loc * 33u + j_loc] = acc;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_out = n_rows * j_cnt;
    for (uint idx = tid; idx < total_out; idx += tg_size) {
      const uint r_loc = idx / j_cnt;
      const uint j_loc = idx - r_loc * j_cnt;
      const uint row = row0 + r_loc;
      dst[ulong(row) * ulong(p.out_cols) + orig_cols + ulong(j0 + j_loc)] = tg_out[r_loc * 33u + j_loc];
    }
    if (j0 + 32u < p.num_proj) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// SIMDgroup-per-row kernel: 8 SIMDgroups (256 threads) process 8 rows per threadgroup.
// Used for 64 < ncol <= 128.
kernel void oblique_transform_simd_f32(
    device const float* src [[buffer(0)]],
    device const long* proj_offsets [[buffer(1)]],
    device const int* proj_cols [[buffer(2)]],
    device const float* proj_weights [[buffer(3)]],
    device const float* center [[buffer(4)]],
    device const float* scale [[buffer(5)]],
    device const long* rg_offsets [[buffer(6)]],
    device const float* rg_x [[buffer(7)]],
    device const float* rg_z [[buffer(8)]],
    device float* dst [[buffer(9)]],
    constant MetalObliqueParams& p [[buffer(10)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]],
    uint sg_size [[threads_per_simdgroup]]) {
  const uint row = tg_id * sgs_per_tg + sg_id;
  if (row >= p.nrow) return;

  // Up to 8 SIMDgroups * 128 floats = 4 KB threadgroup memory.
  threadgroup float tg_norm[8 * 128];
  threadgroup float* my_norm = tg_norm + sg_id * 128u;
  const ulong orig_cols = (p.copy_orig != 0u) ? ulong(p.ncol) : 0ul;
  device float* out_row = dst + ulong(row) * ulong(p.out_cols);
  const long row_base = long(row) * p.row_stride;

  if (p.has_rg != 0u) {
    for (uint c = lane; c < p.ncol; c += sg_size) {
      float raw = src[row_base + long(c) * p.col_stride];
      if (p.copy_orig != 0u) {
        out_row[c] = raw;
      }
      my_norm[c] = normalize_val_rg(raw, c, center, scale, rg_offsets, rg_x, rg_z);
    }
  } else {
    for (uint c = lane; c < p.ncol; c += sg_size) {
      float raw = src[row_base + long(c) * p.col_stride];
      if (p.copy_orig != 0u) {
        out_row[c] = raw;
      }
      my_norm[c] = normalize_val_raw(raw, c, center, scale);
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  for (uint j = lane; j < p.num_proj; j += sg_size) {
    long t_start = proj_offsets[j];
    long t_end = proj_offsets[j + 1];
    float acc = 0.0f;
    for (long t = t_start; t < t_end; ++t) {
      acc += my_norm[proj_cols[t]] * proj_weights[t];
    }
    out_row[orig_cols + ulong(j)] = acc;
  }
}

// Threadgroup-cached normalization kernel: 1 threadgroup per row for 128 < ncol <= 1024.
kernel void oblique_transform_tiled_f32(
    device const float* src [[buffer(0)]],
    device const long* proj_offsets [[buffer(1)]],
    device const int* proj_cols [[buffer(2)]],
    device const float* proj_weights [[buffer(3)]],
    device const float* center [[buffer(4)]],
    device const float* scale [[buffer(5)]],
    device const long* rg_offsets [[buffer(6)]],
    device const float* rg_x [[buffer(7)]],
    device const float* rg_z [[buffer(8)]],
    device float* dst [[buffer(9)]],
    constant MetalObliqueParams& p [[buffer(10)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
  uint row = tg_id;
  if (row >= p.nrow) return;

  threadgroup float tg_norm[1024];
  const ulong orig_cols = (p.copy_orig != 0u) ? ulong(p.ncol) : 0ul;
  device float* out_row = dst + ulong(row) * ulong(p.out_cols);
  const long row_base = long(row) * p.row_stride;

  if (p.has_rg != 0u) {
    for (uint c = tid; c < p.ncol; c += tg_size) {
      float raw = src[row_base + long(c) * p.col_stride];
      if (p.copy_orig != 0u) {
        out_row[c] = raw;
      }
      tg_norm[c] = normalize_val_rg(raw, c, center, scale, rg_offsets, rg_x, rg_z);
    }
  } else {
    for (uint c = tid; c < p.ncol; c += tg_size) {
      float raw = src[row_base + long(c) * p.col_stride];
      if (p.copy_orig != 0u) {
        out_row[c] = raw;
      }
      tg_norm[c] = normalize_val_raw(raw, c, center, scale);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint j = tid; j < p.num_proj; j += tg_size) {
    long t_start = proj_offsets[j];
    long t_end = proj_offsets[j + 1];
    float acc = 0.0f;
    for (long t = t_start; t < t_end; ++t) {
      acc += tg_norm[proj_cols[t]] * proj_weights[t];
    }
    out_row[orig_cols + ulong(j)] = acc;
  }
}
)MSL";

// Persistent reusable shared buffers to avoid per-call MTLBuffer allocations and page faults.
struct ObliqueMetalScratch {
  std::mutex mu;
  id<MTLBuffer> off_buf = nil;
  id<MTLBuffer> cols_buf = nil;
  id<MTLBuffer> weights_buf = nil;
  id<MTLBuffer> ctr_buf = nil;
  id<MTLBuffer> scl_buf = nil;
  id<MTLBuffer> rg_off_buf = nil;
  id<MTLBuffer> rg_x_buf = nil;
  id<MTLBuffer> rg_z_buf = nil;
  id<MTLBuffer> in_stage_buf = nil;
  id<MTLBuffer> out_stage_buf = nil;

  static id<MTLBuffer> EnsureBuffer(id<MTLDevice> dev, id<MTLBuffer> __strong* slot, size_t min_bytes) {
    const size_t need = std::max<size_t>(min_bytes, 64);
    // Avoid permanently pinning giant (>64 MiB) one-off staging buffers in static scratch.
    constexpr size_t kMaxPinnedScratchBytes = 64ULL << 20;
    if (need > kMaxPinnedScratchBytes) {
      return [dev newBufferWithLength:need options:MTLResourceStorageModeShared];
    }
    if (*slot == nil || [*slot length] < need) {
      size_t alloc_len = need;
      if (*slot != nil && [*slot length] * 2 >= need && [*slot length] * 2 <= kMaxPinnedScratchBytes) {
        alloc_len = [*slot length] * 2;
      }
      *slot = [dev newBufferWithLength:alloc_len options:MTLResourceStorageModeShared];
    }
    return *slot;
  }
};

ObliqueMetalScratch& GetObliqueScratch() {
  static ObliqueMetalScratch* s = new ObliqueMetalScratch();
  return *s;
}

// Wrap a host pointer via zero-copy UMA newBufferWithBytesNoCopy when alignment permits.
// For read-only buffers, any 4-byte-aligned pointer is wrapped by aligning the VM page range
// and returning the byte offset within the first page.
// For writable buffers, require page alignment of the base pointer so we never share a
// cache line with unrelated heap allocations.
id<MTLBuffer> TryWrapNoCopy(id<MTLDevice> dev,
                            const void* ptr,
                            size_t byte_len,
                            bool writable,
                            NSUInteger* out_offset) {
  *out_offset = 0;
  if (ptr == nullptr || byte_len == 0) return nil;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  const size_t page_sz = static_cast<size_t>(vm_page_size);
  if (page_sz == 0 || (addr & 3u) != 0u) return nil;
  if (writable && ((addr & (page_sz - 1u)) != 0u || byte_len < page_sz)) {
    return nil;
  }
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

template <typename InT, bool kIsFloat16>
void StageInputChunkToFloat32(const void* data,
                              int64_t row_start,
                              int64_t chunk_rows,
                              int32_t ncol,
                              int64_t row_stride,
                              int64_t col_stride,
                              float* dst_f32) {
  const auto* src = reinterpret_cast<const InT*>(data);
  const int n_threads = std::max(1, OMP_NUM_THREADS());
  (void)n_threads;
  if (chunk_rows * static_cast<int64_t>(ncol) >= 32768 && n_threads > 1) {
    OMP_INIT_EX();
    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int64_t r = 0; r < chunk_rows; ++r) {
      OMP_LOOP_EX_BEGIN();
      const int64_t abs_r = row_start + r;
      float* out_r = dst_f32 + static_cast<size_t>(r) * static_cast<size_t>(ncol);
      for (int32_t c = 0; c < ncol; ++c) {
        const ptrdiff_t idx = static_cast<ptrdiff_t>(abs_r) * static_cast<ptrdiff_t>(row_stride) +
                              static_cast<ptrdiff_t>(c) * static_cast<ptrdiff_t>(col_stride);
        out_r[c] = oblique_detail::LoadAsFloat32<InT, kIsFloat16>(src[idx]);
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
    return;
  }
  for (int64_t r = 0; r < chunk_rows; ++r) {
    const int64_t abs_r = row_start + r;
    float* out_r = dst_f32 + static_cast<size_t>(r) * static_cast<size_t>(ncol);
    for (int32_t c = 0; c < ncol; ++c) {
      const ptrdiff_t idx = static_cast<ptrdiff_t>(abs_r) * static_cast<ptrdiff_t>(row_stride) +
                            static_cast<ptrdiff_t>(c) * static_cast<ptrdiff_t>(col_stride);
      out_r[c] = oblique_detail::LoadAsFloat32<InT, kIsFloat16>(src[idx]);
    }
  }
}

void StageChunkAnyDtypeToFloat32(const void* data,
                                 int data_type,
                                 int64_t row_start,
                                 int64_t chunk_rows,
                                 int32_t ncol,
                                 int64_t row_stride,
                                 int64_t col_stride,
                                 float* dst_f32) {
  switch (data_type) {
    case C_API_DTYPE_FLOAT32:
      StageInputChunkToFloat32<float, false>(data, row_start, chunk_rows, ncol, row_stride, col_stride, dst_f32);
      break;
    case C_API_DTYPE_FLOAT64:
      StageInputChunkToFloat32<double, false>(data, row_start, chunk_rows, ncol, row_stride, col_stride, dst_f32);
      break;
    case C_API_DTYPE_INT32:
      StageInputChunkToFloat32<int32_t, false>(data, row_start, chunk_rows, ncol, row_stride, col_stride, dst_f32);
      break;
    case C_API_DTYPE_INT64:
      StageInputChunkToFloat32<int64_t, false>(data, row_start, chunk_rows, ncol, row_stride, col_stride, dst_f32);
      break;
    case C_API_DTYPE_INT8:
      StageInputChunkToFloat32<int8_t, false>(data, row_start, chunk_rows, ncol, row_stride, col_stride, dst_f32);
      break;
    case C_API_DTYPE_INT16:
      StageInputChunkToFloat32<int16_t, false>(data, row_start, chunk_rows, ncol, row_stride, col_stride, dst_f32);
      break;
    case C_API_DTYPE_UINT8:
      StageInputChunkToFloat32<uint8_t, false>(data, row_start, chunk_rows, ncol, row_stride, col_stride, dst_f32);
      break;
    case C_API_DTYPE_UINT16:
      StageInputChunkToFloat32<uint16_t, false>(data, row_start, chunk_rows, ncol, row_stride, col_stride, dst_f32);
      break;
    case C_API_DTYPE_FLOAT16:
      StageInputChunkToFloat32<uint16_t, true>(data, row_start, chunk_rows, ncol, row_stride, col_stride, dst_f32);
      break;
    default:
      Log::Fatal("FLC_ObliqueTransformMetal: unsupported data_type %d", data_type);
  }
}

template <typename InT, bool kIsFloat16>
void CopyOrigChunkToDouble(const void* data,
                           int64_t row_start,
                           int64_t chunk_rows,
                           int32_t ncol,
                           int64_t row_stride,
                           int64_t col_stride,
                           int64_t out_cols,
                           double* dst_f64) {
  const auto* src = reinterpret_cast<const InT*>(data);
  const int n_threads = std::max(1, OMP_NUM_THREADS());
  (void)n_threads;
  if (chunk_rows * static_cast<int64_t>(ncol) >= 32768 && n_threads > 1) {
    OMP_INIT_EX();
    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int64_t r = 0; r < chunk_rows; ++r) {
      OMP_LOOP_EX_BEGIN();
      const int64_t abs_r = row_start + r;
      double* out_r = dst_f64 + static_cast<size_t>(abs_r) * static_cast<size_t>(out_cols);
      for (int32_t c = 0; c < ncol; ++c) {
        const ptrdiff_t idx = static_cast<ptrdiff_t>(abs_r) * static_cast<ptrdiff_t>(row_stride) +
                              static_cast<ptrdiff_t>(c) * static_cast<ptrdiff_t>(col_stride);
        out_r[c] = oblique_detail::LoadAsOut<InT, kIsFloat16, double>(src[idx]);
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
    return;
  }
  for (int64_t r = 0; r < chunk_rows; ++r) {
    const int64_t abs_r = row_start + r;
    double* out_r = dst_f64 + static_cast<size_t>(abs_r) * static_cast<size_t>(out_cols);
    for (int32_t c = 0; c < ncol; ++c) {
      const ptrdiff_t idx = static_cast<ptrdiff_t>(abs_r) * static_cast<ptrdiff_t>(row_stride) +
                            static_cast<ptrdiff_t>(c) * static_cast<ptrdiff_t>(col_stride);
      out_r[c] = oblique_detail::LoadAsOut<InT, kIsFloat16, double>(src[idx]);
    }
  }
}

void CopyOrigAnyDtypeToDouble(const void* data,
                              int data_type,
                              int64_t row_start,
                              int64_t chunk_rows,
                              int32_t ncol,
                              int64_t row_stride,
                              int64_t col_stride,
                              int64_t out_cols,
                              double* dst_f64) {
  switch (data_type) {
    case C_API_DTYPE_FLOAT32:
      CopyOrigChunkToDouble<float, false>(data, row_start, chunk_rows, ncol, row_stride, col_stride, out_cols, dst_f64);
      break;
    case C_API_DTYPE_FLOAT64:
      CopyOrigChunkToDouble<double, false>(data, row_start, chunk_rows, ncol, row_stride, col_stride, out_cols, dst_f64);
      break;
    case C_API_DTYPE_INT32:
      CopyOrigChunkToDouble<int32_t, false>(data, row_start, chunk_rows, ncol, row_stride, col_stride, out_cols, dst_f64);
      break;
    case C_API_DTYPE_INT64:
      CopyOrigChunkToDouble<int64_t, false>(data, row_start, chunk_rows, ncol, row_stride, col_stride, out_cols, dst_f64);
      break;
    case C_API_DTYPE_INT8:
      CopyOrigChunkToDouble<int8_t, false>(data, row_start, chunk_rows, ncol, row_stride, col_stride, out_cols, dst_f64);
      break;
    case C_API_DTYPE_INT16:
      CopyOrigChunkToDouble<int16_t, false>(data, row_start, chunk_rows, ncol, row_stride, col_stride, out_cols, dst_f64);
      break;
    case C_API_DTYPE_UINT8:
      CopyOrigChunkToDouble<uint8_t, false>(data, row_start, chunk_rows, ncol, row_stride, col_stride, out_cols, dst_f64);
      break;
    case C_API_DTYPE_UINT16:
      CopyOrigChunkToDouble<uint16_t, false>(data, row_start, chunk_rows, ncol, row_stride, col_stride, out_cols, dst_f64);
      break;
    case C_API_DTYPE_FLOAT16:
      CopyOrigChunkToDouble<uint16_t, true>(data, row_start, chunk_rows, ncol, row_stride, col_stride, out_cols, dst_f64);
      break;
    default:
      Log::Fatal("FLC_ObliqueTransformMetal: unsupported data_type %d", data_type);
  }
}

}  // namespace

void ObliqueTransformMetalRankGauss(const void* data,
                                    int data_type,
                                    int64_t nrow,
                                    int32_t ncol,
                                    int64_t row_stride,
                                    int64_t col_stride,
                                    int32_t num_proj,
                                    const int64_t* proj_offsets,
                                    const int32_t* proj_cols,
                                    const float* proj_weights,
                                    const float* center,
                                    const float* scale,
                                    const int64_t* rg_offsets,
                                    const float* rg_knots_x,
                                    const float* rg_knots_z,
                                    int copy_orig,
                                    int out_dtype,
                                    void* out,
                                    int device_id) {
  const char* api_name = (rg_offsets != nullptr)
                             ? "FLC_ObliqueTransformMetalRankGauss"
                             : "FLC_ObliqueTransformMetal";
  if (device_id < 0) {
    Log::Fatal("%s: device_id (%d) must be >= 0", api_name, device_id);
  }
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("%s: Metal GPU device is not available.", api_name);
  }
  ValidateObliqueTransformArgs(
      api_name, data, data_type, nrow, ncol, num_proj,
      proj_offsets, proj_cols, proj_weights, center, scale, copy_orig, out_dtype, out);
  const int64_t total_rg = ValidateRankGaussTransformArgs(
      api_name, ncol, rg_offsets, rg_knots_x, rg_knots_z);

  const int64_t orig_cols = copy_orig ? static_cast<int64_t>(ncol) : 0;
  const int64_t out_cols = orig_cols + static_cast<int64_t>(num_proj);
  if (nrow == 0 || out_cols == 0) {
    return;
  }

  const int64_t total_terms = (num_proj > 0) ? proj_offsets[num_proj] : 0;
  const bool has_rg = (total_rg > 0);
  const bool gpu_copy_orig = (copy_orig != 0) && (out_dtype == C_API_DTYPE_FLOAT32);
  const int64_t gpu_out_cols = (gpu_copy_orig ? static_cast<int64_t>(ncol) : 0) +
                               static_cast<int64_t>(num_proj);

  // If only copying original float64/int64 columns with num_proj == 0 and out_dtype == FLOAT64:
  if (gpu_out_cols == 0) {
    CopyOrigAnyDtypeToDouble(data, data_type, 0, nrow, ncol, row_stride, col_stride,
                             out_cols, reinterpret_cast<double*>(out));
    return;
  }

  auto& scratch = GetObliqueScratch();
  std::lock_guard<std::mutex> scratch_lock(scratch.mu);

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();

    const bool use_tile32 = (ncol > 0 && ncol <= 64) && (num_proj >= 8) &&
                            (total_terms >= static_cast<int64_t>(ncol));
    const bool use_simd = !use_tile32 && (ncol <= 128) && (num_proj >= 8) &&
                          (total_terms >= static_cast<int64_t>(ncol));
    const bool use_tiled = !use_tile32 && !use_simd && (ncol <= 1024) && (num_proj >= 16) &&
                           (total_terms >= static_cast<int64_t>(ncol));
    const char* fn_name = use_tile32 ? "oblique_transform_tile32_f32"
                                     : (use_simd ? "oblique_transform_simd_f32"
                                                 : (use_tiled ? "oblique_transform_tiled_f32"
                                                              : "oblique_transform_direct_f32"));
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("oblique_transform_v3", kObliqueMetalShaderSource, fn_name);

    const size_t off_bytes = std::max<size_t>(sizeof(int64_t), static_cast<size_t>(num_proj + 1) * sizeof(int64_t));
    const size_t terms_bytes_i = std::max<size_t>(sizeof(int32_t), static_cast<size_t>(total_terms) * sizeof(int32_t));
    const size_t terms_bytes_f = std::max<size_t>(sizeof(float), static_cast<size_t>(total_terms) * sizeof(float));
    const size_t col_bytes = std::max<size_t>(sizeof(float), static_cast<size_t>(ncol) * sizeof(float));

    id<MTLBuffer> off_buf = ObliqueMetalScratch::EnsureBuffer(dev, &scratch.off_buf, off_bytes);
    id<MTLBuffer> cols_buf = ObliqueMetalScratch::EnsureBuffer(dev, &scratch.cols_buf, terms_bytes_i);
    id<MTLBuffer> weights_buf = ObliqueMetalScratch::EnsureBuffer(dev, &scratch.weights_buf, terms_bytes_f);
    id<MTLBuffer> ctr_buf = ObliqueMetalScratch::EnsureBuffer(dev, &scratch.ctr_buf, col_bytes);
    id<MTLBuffer> scl_buf = ObliqueMetalScratch::EnsureBuffer(dev, &scratch.scl_buf, col_bytes);
    if (off_buf == nil || cols_buf == nil || weights_buf == nil || ctr_buf == nil || scl_buf == nil) {
      Log::Fatal("ObliqueTransformMetal: failed to allocate Metal projection metadata buffers.");
    }

    if (num_proj > 0) {
      std::memcpy([off_buf contents], proj_offsets, static_cast<size_t>(num_proj + 1) * sizeof(int64_t));
    } else {
      std::memset([off_buf contents], 0, sizeof(int64_t));
    }
    if (total_terms > 0) {
      std::memcpy([cols_buf contents], proj_cols, static_cast<size_t>(total_terms) * sizeof(int32_t));
      std::memcpy([weights_buf contents], proj_weights, static_cast<size_t>(total_terms) * sizeof(float));
    }
    if (ncol > 0 && center != nullptr && scale != nullptr) {
      std::memcpy([ctr_buf contents], center, static_cast<size_t>(ncol) * sizeof(float));
      std::memcpy([scl_buf contents], scale, static_cast<size_t>(ncol) * sizeof(float));
    }

    const size_t rg_off_bytes = has_rg ? static_cast<size_t>(ncol + 1) * sizeof(int64_t) : sizeof(int64_t);
    const size_t rg_val_bytes = has_rg ? static_cast<size_t>(total_rg) * sizeof(float) : sizeof(float);
    id<MTLBuffer> rg_off_buf = ObliqueMetalScratch::EnsureBuffer(dev, &scratch.rg_off_buf, rg_off_bytes);
    id<MTLBuffer> rg_x_buf = ObliqueMetalScratch::EnsureBuffer(dev, &scratch.rg_x_buf, rg_val_bytes);
    id<MTLBuffer> rg_z_buf = ObliqueMetalScratch::EnsureBuffer(dev, &scratch.rg_z_buf, rg_val_bytes);
    if (rg_off_buf == nil || rg_x_buf == nil || rg_z_buf == nil) {
      Log::Fatal("ObliqueTransformMetal: failed to allocate Metal RankGauss metadata buffers.");
    }
    if (has_rg) {
      std::memcpy([rg_off_buf contents], rg_offsets, rg_off_bytes);
      std::memcpy([rg_x_buf contents], rg_knots_x, rg_val_bytes);
      std::memcpy([rg_z_buf contents], rg_knots_z, rg_val_bytes);
    } else {
      std::memset([rg_off_buf contents], 0, sizeof(int64_t));
      std::memset([rg_x_buf contents], 0, sizeof(float));
      std::memset([rg_z_buf contents], 0, sizeof(float));
    }

    // Allow a single-shot zero-copy pass only when the entire call fits in one chunk
    // with page-aligned output; multi-chunk calls stay bounded at 256 MiB.
    const bool direct_contiguous_f32 =
        (data_type == C_API_DTYPE_FLOAT32) && (col_stride == 1) && (row_stride == static_cast<int64_t>(ncol));
    const size_t page_sz = static_cast<size_t>(vm_page_size);
    const size_t max_side_cols = std::max<size_t>(
        1, std::max<size_t>(static_cast<size_t>(ncol), static_cast<size_t>(gpu_out_cols)));
    const size_t total_max_side_bytes =
        static_cast<size_t>(nrow) * max_side_cols * sizeof(float);
    const bool single_shot_zero_copy =
        direct_contiguous_f32 && (out_dtype == C_API_DTYPE_FLOAT32) &&
        (page_sz > 0) && ((reinterpret_cast<uintptr_t>(out) & (page_sz - 1u)) == 0u) &&
        (total_max_side_bytes <= ctx.MaxBufferLength() / 2);
    const size_t max_chunk_bytes = single_shot_zero_copy
                                       ? (ctx.MaxBufferLength() / 2)
                                       : std::min<size_t>(256ULL << 20, ctx.MaxBufferLength() / 4);
    const int64_t max_chunk_rows = std::max<int64_t>(
        1, std::min<int64_t>(
               static_cast<int64_t>(std::numeric_limits<uint32_t>::max() / 2),
               static_cast<int64_t>(max_chunk_bytes / (max_side_cols * sizeof(float)))));

    for (int64_t row_start = 0; row_start < nrow; row_start += max_chunk_rows) {
      const int64_t chunk = std::min<int64_t>(max_chunk_rows, nrow - row_start);
      const size_t in_bytes = std::max<size_t>(
          sizeof(float), static_cast<size_t>(chunk) * static_cast<size_t>(ncol) * sizeof(float));
      const size_t out_bytes =
          static_cast<size_t>(chunk) * static_cast<size_t>(gpu_out_cols) * sizeof(float);

      id<MTLBuffer> in_buf = nil;
      NSUInteger in_off = 0;
      if (direct_contiguous_f32 && ncol > 0) {
        const float* src_ptr = reinterpret_cast<const float*>(data) +
                               static_cast<size_t>(row_start) * static_cast<size_t>(ncol);
        in_buf = TryWrapNoCopy(dev, src_ptr, in_bytes, /*writable=*/false, &in_off);
        if (in_buf == nil) {
          in_buf = ObliqueMetalScratch::EnsureBuffer(dev, &scratch.in_stage_buf, in_bytes);
          if (in_buf != nil) {
            std::memcpy([in_buf contents], src_ptr, in_bytes);
          }
        }
      } else {
        in_buf = ObliqueMetalScratch::EnsureBuffer(dev, &scratch.in_stage_buf, in_bytes);
        if (in_buf != nil && ncol > 0) {
          StageChunkAnyDtypeToFloat32(data, data_type, row_start, chunk, ncol, row_stride, col_stride,
                                      reinterpret_cast<float*>([in_buf contents]));
        }
      }

      id<MTLBuffer> out_buf = nil;
      NSUInteger out_off = 0;
      bool out_zero_copy = false;
      if (out_dtype == C_API_DTYPE_FLOAT32) {
        float* dst_f32 = reinterpret_cast<float*>(out) +
                         static_cast<size_t>(row_start) * static_cast<size_t>(out_cols);
        out_buf = TryWrapNoCopy(dev, dst_f32, out_bytes, /*writable=*/true, &out_off);
        if (out_buf != nil) {
          out_zero_copy = true;
        }
      }
      if (out_buf == nil) {
        out_buf = ObliqueMetalScratch::EnsureBuffer(dev, &scratch.out_stage_buf, out_bytes);
      }
      if (in_buf == nil || out_buf == nil) {
        Log::Fatal("%s: failed to allocate Metal staging buffers.", api_name);
      }

      MetalObliqueParams params{};
      params.nrow = static_cast<uint32_t>(chunk);
      params.ncol = static_cast<uint32_t>(ncol);
      params.num_proj = static_cast<uint32_t>(num_proj);
      params.copy_orig = gpu_copy_orig ? 1u : 0u;
      params.out_cols = static_cast<uint32_t>(gpu_out_cols);
      params.has_rg = has_rg ? 1u : 0u;
      params.row_stride = static_cast<int64_t>(ncol);
      params.col_stride = 1;

      id<MTLCommandBuffer> cmd = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:in_buf offset:in_off atIndex:0];
      [enc setBuffer:off_buf offset:0 atIndex:1];
      [enc setBuffer:cols_buf offset:0 atIndex:2];
      [enc setBuffer:weights_buf offset:0 atIndex:3];
      [enc setBuffer:ctr_buf offset:0 atIndex:4];
      [enc setBuffer:scl_buf offset:0 atIndex:5];
      [enc setBuffer:rg_off_buf offset:0 atIndex:6];
      [enc setBuffer:rg_x_buf offset:0 atIndex:7];
      [enc setBuffer:rg_z_buf offset:0 atIndex:8];
      [enc setBuffer:out_buf offset:out_off atIndex:9];
      [enc setBytes:&params length:sizeof(params) atIndex:10];

      if (use_tile32) {
        const NSUInteger sg_w = std::max<NSUInteger>(1, pso.threadExecutionWidth);
        const NSUInteger tg_w = (sg_w == 32 && pso.maxTotalThreadsPerThreadgroup >= 256)
                                    ? 256
                                    : std::min<NSUInteger>(256, pso.maxTotalThreadsPerThreadgroup);
        const NSUInteger num_tgs = (static_cast<NSUInteger>(chunk) + 31) / 32;
        [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_w, 1, 1)];
      } else if (use_simd) {
        const NSUInteger sg_w = std::max<NSUInteger>(1, pso.threadExecutionWidth);
        const NSUInteger max_sgs = std::min<NSUInteger>(8, pso.maxTotalThreadsPerThreadgroup / sg_w);
        const NSUInteger sgs = std::max<NSUInteger>(1, max_sgs);
        const NSUInteger tg_w = sgs * sg_w;
        const NSUInteger num_tgs = (static_cast<NSUInteger>(chunk) + sgs - 1) / sgs;
        [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_w, 1, 1)];
      } else if (use_tiled) {
        const uint32_t max_dim = std::max<uint32_t>(static_cast<uint32_t>(ncol),
                                                    static_cast<uint32_t>(num_proj));
        NSUInteger tg_w = 32;
        while (tg_w < max_dim && tg_w < 256) tg_w <<= 1;
        tg_w = std::min<NSUInteger>(tg_w, pso.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(chunk), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_w, 1, 1)];
      } else {
        const NSUInteger tx = 16;
        const NSUInteger ty = 16;
        const NSUInteger gx = (static_cast<NSUInteger>(gpu_out_cols) + tx - 1) / tx;
        const NSUInteger gy = (static_cast<NSUInteger>(chunk) + ty - 1) / ty;
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
            threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)];
      }
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      if (cmd.status != MTLCommandBufferStatusCompleted) {
        const char* err_msg = (cmd.error != nil && cmd.error.localizedDescription != nil)
                                  ? [cmd.error.localizedDescription UTF8String]
                                  : "unknown Metal execution error";
        Log::Fatal("%s: GPU command buffer failed: %s", api_name, err_msg);
      }

      if (out_dtype == C_API_DTYPE_FLOAT32) {
        if (!out_zero_copy) {
          const auto* gpu_out = reinterpret_cast<const float*>([out_buf contents]);
          float* dst_f32 = reinterpret_cast<float*>(out) +
                           static_cast<size_t>(row_start) * static_cast<size_t>(out_cols);
          std::memcpy(dst_f32, gpu_out, out_bytes);
        }
      } else {
        const auto* gpu_out = reinterpret_cast<const float*>([out_buf contents]);
        auto* dst_f64 = reinterpret_cast<double*>(out);
        if (copy_orig != 0) {
          CopyOrigAnyDtypeToDouble(data, data_type, row_start, chunk, ncol, row_stride, col_stride,
                                   out_cols, dst_f64);
        }
        const int n_threads = std::max(1, OMP_NUM_THREADS());
        (void)n_threads;
        if (chunk * static_cast<int64_t>(num_proj) >= 32768 && n_threads > 1) {
          OMP_INIT_EX();
          #pragma omp parallel for schedule(static) num_threads(n_threads)
          for (int64_t r = 0; r < chunk; ++r) {
            OMP_LOOP_EX_BEGIN();
            double* out_proj = dst_f64 +
                               static_cast<size_t>(row_start + r) * static_cast<size_t>(out_cols) +
                               static_cast<size_t>(orig_cols);
            const float* src_proj = gpu_out + static_cast<size_t>(r) * static_cast<size_t>(gpu_out_cols);
            for (int32_t j = 0; j < num_proj; ++j) {
              out_proj[j] = static_cast<double>(src_proj[j]);
            }
            OMP_LOOP_EX_END();
          }
          OMP_THROW_EX();
        } else {
          for (int64_t r = 0; r < chunk; ++r) {
            double* out_proj = dst_f64 +
                               static_cast<size_t>(row_start + r) * static_cast<size_t>(out_cols) +
                               static_cast<size_t>(orig_cols);
            const float* src_proj = gpu_out + static_cast<size_t>(r) * static_cast<size_t>(gpu_out_cols);
            for (int32_t j = 0; j < num_proj; ++j) {
              out_proj[j] = static_cast<double>(src_proj[j]);
            }
          }
        }
      }
    }
  }
}

void ObliqueTransformMetal(const void* data,
                           int data_type,
                           int64_t nrow,
                           int32_t ncol,
                           int64_t row_stride,
                           int64_t col_stride,
                           int32_t num_proj,
                           const int64_t* proj_offsets,
                           const int32_t* proj_cols,
                           const float* proj_weights,
                           const float* center,
                           const float* scale,
                           int copy_orig,
                           int out_dtype,
                           void* out,
                           int device_id) {
  ObliqueTransformMetalRankGauss(
      data, data_type, nrow, ncol, row_stride, col_stride, num_proj,
      proj_offsets, proj_cols, proj_weights, center, scale,
      /*rg_offsets=*/nullptr, /*rg_knots_x=*/nullptr, /*rg_knots_z=*/nullptr,
      copy_orig, out_dtype, out, device_id);
}

bool ObliqueShouldUseMetal(int64_t nrow,
                           int32_t ncol,
                           int64_t total_terms,
                           int has_rank_gauss,
                           int data_type,
                           int out_dtype,
                           int is_c_contiguous) {
  if (nrow <= 0 || ncol <= 0 || !metal::HasMetalDevice()) {
    return false;
  }
  // Calibrated Apple Silicon UMA crossover (#1222):
  // - Without RankGauss, OpenMP CPU saturates unified memory bandwidth without
  //   command-buffer / page-table wiring latency unless projection arithmetic is huge.
  // - With RankGauss, per-feature binary search over knots makes Metal faster
  //   once nrow * ncol >= 24M on contiguous float32 inputs/outputs.
  const bool f32_io =
      (data_type == C_API_DTYPE_FLOAT32) && (out_dtype == C_API_DTYPE_FLOAT32) && (is_c_contiguous != 0);
  if (!f32_io) {
    return false;
  }
  if (has_rank_gauss != 0) {
    return static_cast<int64_t>(nrow) * static_cast<int64_t>(ncol) >= 24000000LL;
  }
  return total_terms > 0 &&
         static_cast<uint64_t>(nrow) * static_cast<uint64_t>(total_terms) >= 6000000000ULL;
}

}  // namespace Falcata

#endif  // USE_METAL
