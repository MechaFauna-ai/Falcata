/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "../oblique_transform.hpp"

#ifdef USE_METAL

#include <Falcata/utils/log.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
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

inline float normalize_val(float v,
                           uint col,
                           device const float* center,
                           device const float* scale,
                           device const long* rg_offsets,
                           device const float* rg_x,
                           device const float* rg_z,
                           uint has_rg) {
  if (has_rg != 0u) {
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
  }
  float ctr = center[col];
  if (isnan(v)) v = ctr;
  return (v - ctr) / scale[col];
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

// Threadgroup-cached normalization kernel: 1 threadgroup (256 threads) per row.
// Ideal when ncol <= 1024 and total_terms >= ncol so each input feature is normalized once per row.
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

  for (uint c = tid; c < p.ncol; c += tg_size) {
    long src_idx = long(row) * p.row_stride + long(c) * p.col_stride;
    float raw = src[src_idx];
    if (p.copy_orig != 0u) {
      out_row[c] = raw;
    }
    tg_norm[c] = normalize_val(raw, c, center, scale, rg_offsets, rg_x, rg_z, p.has_rg);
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

template <typename InT, bool kIsFloat16>
void StageInputChunkToFloat32(const void* data,
                              int64_t row_start,
                              int64_t chunk_rows,
                              int32_t ncol,
                              int64_t row_stride,
                              int64_t col_stride,
                              float* dst_f32) {
  const auto* src = reinterpret_cast<const InT*>(data);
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

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();

    const bool use_tiled = (ncol <= 1024) && (num_proj >= 16) && (total_terms >= static_cast<int64_t>(ncol));
    const char* fn_name = use_tiled ? "oblique_transform_tiled_f32" : "oblique_transform_direct_f32";
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("oblique_transform", kObliqueMetalShaderSource, fn_name);

    const size_t off_bytes = std::max<size_t>(sizeof(int64_t), static_cast<size_t>(num_proj + 1) * sizeof(int64_t));
    const size_t terms_bytes_i = std::max<size_t>(sizeof(int32_t), static_cast<size_t>(total_terms) * sizeof(int32_t));
    const size_t terms_bytes_f = std::max<size_t>(sizeof(float), static_cast<size_t>(total_terms) * sizeof(float));
    const size_t col_bytes = std::max<size_t>(sizeof(float), static_cast<size_t>(ncol) * sizeof(float));

    id<MTLBuffer> off_buf = [dev newBufferWithLength:off_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> cols_buf = [dev newBufferWithLength:terms_bytes_i options:MTLResourceStorageModeShared];
    id<MTLBuffer> weights_buf = [dev newBufferWithLength:terms_bytes_f options:MTLResourceStorageModeShared];
    id<MTLBuffer> ctr_buf = [dev newBufferWithLength:col_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> scl_buf = [dev newBufferWithLength:col_bytes options:MTLResourceStorageModeShared];

    std::memset([off_buf contents], 0, off_bytes);
    if (num_proj > 0) {
      std::memcpy([off_buf contents], proj_offsets, static_cast<size_t>(num_proj + 1) * sizeof(int64_t));
    }
    if (total_terms > 0) {
      std::memcpy([cols_buf contents], proj_cols, static_cast<size_t>(total_terms) * sizeof(int32_t));
      std::memcpy([weights_buf contents], proj_weights, static_cast<size_t>(total_terms) * sizeof(float));
    }
    if (ncol > 0 && center != nullptr && scale != nullptr) {
      std::memcpy([ctr_buf contents], center, static_cast<size_t>(ncol) * sizeof(float));
      std::memcpy([scl_buf contents], scale, static_cast<size_t>(ncol) * sizeof(float));
    }

    id<MTLBuffer> rg_off_buf = nil;
    id<MTLBuffer> rg_x_buf = nil;
    id<MTLBuffer> rg_z_buf = nil;
    if (has_rg) {
      rg_off_buf = [dev newBufferWithBytes:rg_offsets
                                    length:static_cast<size_t>(ncol + 1) * sizeof(int64_t)
                                   options:MTLResourceStorageModeShared];
      rg_x_buf = [dev newBufferWithBytes:rg_knots_x
                                  length:static_cast<size_t>(total_rg) * sizeof(float)
                                 options:MTLResourceStorageModeShared];
      rg_z_buf = [dev newBufferWithBytes:rg_knots_z
                                  length:static_cast<size_t>(total_rg) * sizeof(float)
                                 options:MTLResourceStorageModeShared];
    } else {
      int64_t dummy_i64 = 0;
      float dummy_f32 = 0.0f;
      rg_off_buf = [dev newBufferWithBytes:&dummy_i64 length:sizeof(int64_t) options:MTLResourceStorageModeShared];
      rg_x_buf = [dev newBufferWithBytes:&dummy_f32 length:sizeof(float) options:MTLResourceStorageModeShared];
      rg_z_buf = [dev newBufferWithBytes:&dummy_f32 length:sizeof(float) options:MTLResourceStorageModeShared];
    }

    const size_t max_chunk_bytes = std::min<size_t>(256ULL << 20, ctx.MaxBufferLength() / 4);
    const size_t per_row_bytes =
        std::max<size_t>(1, static_cast<size_t>(ncol) + static_cast<size_t>(gpu_out_cols)) * sizeof(float);
    const int64_t max_chunk_rows = std::max<int64_t>(
        1, static_cast<int64_t>(max_chunk_bytes / per_row_bytes));
    const bool direct_contiguous_f32 =
        (data_type == C_API_DTYPE_FLOAT32) && (col_stride == 1) && (row_stride == static_cast<int64_t>(ncol));

    for (int64_t row_start = 0; row_start < nrow; row_start += max_chunk_rows) {
      const int64_t chunk = std::min<int64_t>(max_chunk_rows, nrow - row_start);
      const size_t in_bytes = std::max<size_t>(
          sizeof(float), static_cast<size_t>(chunk) * static_cast<size_t>(ncol) * sizeof(float));
      const size_t out_bytes =
          static_cast<size_t>(chunk) * static_cast<size_t>(gpu_out_cols) * sizeof(float);

      id<MTLBuffer> in_buf = nil;
      if (direct_contiguous_f32 && ncol > 0) {
        const float* src_ptr = reinterpret_cast<const float*>(data) +
                               static_cast<size_t>(row_start) * static_cast<size_t>(ncol);
        in_buf = [dev newBufferWithBytes:src_ptr length:in_bytes options:MTLResourceStorageModeShared];
      } else {
        in_buf = [dev newBufferWithLength:in_bytes options:MTLResourceStorageModeShared];
        if (in_buf != nil && ncol > 0) {
          StageChunkAnyDtypeToFloat32(data, data_type, row_start, chunk, ncol, row_stride, col_stride,
                                      reinterpret_cast<float*>([in_buf contents]));
        }
      }
      id<MTLBuffer> out_buf = [dev newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];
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
      [enc setBuffer:in_buf offset:0 atIndex:0];
      [enc setBuffer:off_buf offset:0 atIndex:1];
      [enc setBuffer:cols_buf offset:0 atIndex:2];
      [enc setBuffer:weights_buf offset:0 atIndex:3];
      [enc setBuffer:ctr_buf offset:0 atIndex:4];
      [enc setBuffer:scl_buf offset:0 atIndex:5];
      [enc setBuffer:rg_off_buf offset:0 atIndex:6];
      [enc setBuffer:rg_x_buf offset:0 atIndex:7];
      [enc setBuffer:rg_z_buf offset:0 atIndex:8];
      [enc setBuffer:out_buf offset:0 atIndex:9];
      [enc setBytes:&params length:sizeof(params) atIndex:10];

      if (use_tiled) {
        const NSUInteger tg_w = std::min<NSUInteger>(256, pso.maxTotalThreadsPerThreadgroup);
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

      const auto* gpu_out = reinterpret_cast<const float*>([out_buf contents]);
      if (out_dtype == C_API_DTYPE_FLOAT32) {
        float* dst_f32 = reinterpret_cast<float*>(out) +
                         static_cast<size_t>(row_start) * static_cast<size_t>(out_cols);
        std::memcpy(dst_f32, gpu_out, out_bytes);
      } else {
        auto* dst_f64 = reinterpret_cast<double*>(out);
        if (copy_orig != 0) {
          CopyOrigAnyDtypeToDouble(data, data_type, row_start, chunk, ncol, row_stride, col_stride,
                                   out_cols, dst_f64);
        }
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

}  // namespace Falcata

#endif  // USE_METAL
