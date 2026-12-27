/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/isolation_forest.h>

#ifdef USE_METAL

#include <Falcata/utils/log.h>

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

inline void SplitDoubleToFloat2(double d, float* hi, float* lo) {
  if (!std::isfinite(d)) {
    *hi = static_cast<float>(d);
    *lo = 0.0f;
    return;
  }
  const float h = static_cast<float>(d);
  const float l = static_cast<float>(d - static_cast<double>(h));
  *hi = h;
  *lo = l;
}

inline float FloatThresholdBelowIF(double t) {
  constexpr double kMaxF32 = static_cast<double>(std::numeric_limits<float>::max());
  if (std::isnan(t)) {
    return static_cast<float>(t);
  }
  if (t == std::numeric_limits<double>::infinity()) {
    return std::numeric_limits<float>::infinity();
  }
  if (t >= kMaxF32) {
    return std::numeric_limits<float>::max();
  }
  if (t < -kMaxF32) {
    return -std::numeric_limits<float>::infinity();
  }
  float f = static_cast<float>(t);
  if (static_cast<double>(f) > t) {
    f = std::nextafter(f, -std::numeric_limits<float>::infinity());
  }
  return f;
}

static const char* const kIFMetalShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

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

inline bool df_le(float2 a, float2 b) {
  if (a.x != b.x) return a.x < b.x;
  return a.y <= b.y;
}

kernel void score_if_axis_aligned(
    device const float* data [[buffer(0)]],
    device const MetalIFNode* nodes [[buffer(1)]],
    device float2* out_sum_depth [[buffer(2)]],
    constant MetalIFParams& params [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= params.nrow) return;
  device const float* row = data + ulong(gid) * ulong(params.ncol);
  float2 sum_depth = float2(0.0f, 0.0f);
  const ulong stride = ulong(params.stride_nodes);

  for (uint t = 0; t < params.num_trees; ++t) {
    const ulong base = ulong(t) * stride;
    int node = 0;
    while (true) {
      MetalIFNode cur = nodes[base + ulong(node)];
      if (cur.left < 0) {
        sum_depth = df_add(sum_depth, float2(cur.leaf_hi, cur.leaf_lo));
        break;
      }
      float v = row[cur.feat];
      bool go_left = isnan(v) ? (cur.miss_go_left != 0u) : (v <= cur.thr_hi);
      node = go_left ? cur.left : cur.right;
    }
  }
  out_sum_depth[gid] = sum_depth;
}

kernel void score_if_oblique(
    device const float* data [[buffer(0)]],
    device const MetalIFNode* nodes [[buffer(1)]],
    device const int* proj_cols [[buffer(2)]],
    device const float2* proj_weights [[buffer(3)]],
    device const float2* proj_impute [[buffer(4)]],
    device float2* out_sum_depth [[buffer(5)]],
    constant MetalIFParams& params [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= params.nrow) return;
  device const float* row = data + ulong(gid) * ulong(params.ncol);
  float2 sum_depth = float2(0.0f, 0.0f);
  const ulong stride = ulong(params.stride_nodes);
  const ulong k_obl = ulong(params.k_obl);

  for (uint t = 0; t < params.num_trees; ++t) {
    const ulong base = ulong(t) * stride;
    int node = 0;
    while (true) {
      const ulong gn = base + ulong(node);
      MetalIFNode cur = nodes[gn];
      if (cur.left < 0) {
        sum_depth = df_add(sum_depth, float2(cur.leaf_hi, cur.leaf_lo));
        break;
      }
      const ulong pbase = gn * k_obl;
      float2 z = float2(0.0f, 0.0f);
      for (uint j = 0; j < params.k_obl; ++j) {
        float2 w = proj_weights[pbase + ulong(j)];
        if (w.x != 0.0f || w.y != 0.0f) {
          float v = row[proj_cols[pbase + ulong(j)]];
          float2 delta;
          if (isnan(v)) {
            delta = float2(0.0f, 0.0f);
          } else if (isinf(v)) {
            delta = float2(v > 0.0f ? 1e30f : -1e30f, 0.0f);
          } else {
            delta = df_sub(float2(v, 0.0f), proj_impute[pbase + ulong(j)]);
          }
          z = df_add(z, df_mul(w, delta));
        }
      }
      bool go_left = df_le(z, float2(cur.thr_hi, cur.thr_lo));
      node = go_left ? cur.left : cur.right;
    }
  }
  out_sum_depth[gid] = sum_depth;
}
)MSL";

}  // namespace

struct MetalDeviceIsolationForest {
  id<MTLBuffer> nodes_buf = nil;
  id<MTLBuffer> proj_cols_buf = nil;
  id<MTLBuffer> proj_weights_buf = nil;
  id<MTLBuffer> proj_impute_buf = nil;
};

void MetalDeviceIsolationForestDeleter::operator()(MetalDeviceIsolationForest* ptr) const noexcept {
  delete ptr;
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
    const size_t total_nodes =
        static_cast<size_t>(model.num_trees) * static_cast<size_t>(model.stride_nodes);
    const size_t nodes_bytes = total_nodes * sizeof(MetalIFNode);
    if (nodes_bytes == 0 || nodes_bytes > ctx.MaxBufferLength()) {
      Log::Fatal("IsolationForest Metal node buffer (%zu bytes) exceeds device maxBufferLength (%zu).",
                 nodes_bytes, ctx.MaxBufferLength());
    }
    id<MTLBuffer> nodes_buf = [dev newBufferWithLength:nodes_bytes options:MTLResourceStorageModeShared];
    if (nodes_buf == nil) {
      Log::Fatal("IsolationForest Metal: failed to allocate %zu-byte node buffer.", nodes_bytes);
    }
    auto* dst = reinterpret_cast<MetalIFNode*>([nodes_buf contents]);
    const bool is_axis = (model.split_axis == kIsolationSplitAxisAligned);
    for (size_t i = 0; i < total_nodes; ++i) {
      MetalIFNode cur{};
      cur.left = model.left_child[i];
      cur.right = model.right_child[i];
      cur.feat = model.split_feature[i];
      cur.miss_go_left = static_cast<uint32_t>(model.missing_go_left[i]);
      if (is_axis) {
        cur.thr_hi = FloatThresholdBelowIF(model.threshold[i]);
        cur.thr_lo = 0.0f;
      } else {
        SplitDoubleToFloat2(model.threshold[i], &cur.thr_hi, &cur.thr_lo);
      }
      SplitDoubleToFloat2(model.leaf_depth[i], &cur.leaf_hi, &cur.leaf_lo);
      dst[i] = cur;
    }

    auto dev_forest = std::unique_ptr<MetalDeviceIsolationForest, MetalDeviceIsolationForestDeleter>(
        new MetalDeviceIsolationForest());
    dev_forest->nodes_buf = nodes_buf;

    if (!is_axis && model.oblique_num_features > 0) {
      const size_t total_proj = total_nodes * static_cast<size_t>(model.oblique_num_features);
      const size_t cols_bytes = total_proj * sizeof(int32_t);
      const size_t f2_bytes = total_proj * 2 * sizeof(float);
      if (cols_bytes > ctx.MaxBufferLength() || f2_bytes > ctx.MaxBufferLength()) {
        Log::Fatal("IsolationForest Metal oblique projection buffers exceed device maxBufferLength.");
      }
      id<MTLBuffer> cols_buf = [dev newBufferWithBytes:model.proj_cols.data()
                                                length:cols_bytes
                                               options:MTLResourceStorageModeShared];
      id<MTLBuffer> w_buf = [dev newBufferWithLength:f2_bytes options:MTLResourceStorageModeShared];
      id<MTLBuffer> imp_buf = [dev newBufferWithLength:f2_bytes options:MTLResourceStorageModeShared];
      if (cols_buf == nil || w_buf == nil || imp_buf == nil) {
        Log::Fatal("IsolationForest Metal: failed to allocate oblique projection buffers.");
      }
      auto* w_dst = reinterpret_cast<float*>([w_buf contents]);
      auto* imp_dst = reinterpret_cast<float*>([imp_buf contents]);
      for (size_t i = 0; i < total_proj; ++i) {
        SplitDoubleToFloat2(model.proj_weights[i], &w_dst[2 * i], &w_dst[2 * i + 1]);
        SplitDoubleToFloat2(model.proj_impute[i], &imp_dst[2 * i], &imp_dst[2 * i + 1]);
      }
      dev_forest->proj_cols_buf = cols_buf;
      dev_forest->proj_weights_buf = w_buf;
      dev_forest->proj_impute_buf = imp_buf;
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
    const int64_t max_chunk_rows = std::max<int64_t>(
        1, static_cast<int64_t>(max_chunk_bytes / std::max<size_t>(row_bytes, 8)));

    const double inv_num_trees = 1.0 / static_cast<double>(model.num_trees);
    const double c_psi = model.avg_path_length_psi;

    const MetalDeviceIsolationForest* mf = model.metal_forest.get();
    id<MTLBuffer> nodes_buf = mf->nodes_buf;
    id<MTLBuffer> proj_cols_buf = mf->proj_cols_buf;
    id<MTLBuffer> proj_weights_buf = mf->proj_weights_buf;
    id<MTLBuffer> proj_impute_buf = mf->proj_impute_buf;

    for (int64_t start = 0; start < nrow; start += max_chunk_rows) {
      const int64_t chunk = std::min<int64_t>(max_chunk_rows, nrow - start);
      const size_t in_bytes = static_cast<size_t>(chunk) * row_bytes;
      const size_t out_bytes = static_cast<size_t>(chunk) * 2 * sizeof(float);
      const float* chunk_in = data_row_major + static_cast<size_t>(start) * ncol;

      id<MTLBuffer> in_buf = [dev newBufferWithBytes:chunk_in
                                              length:in_bytes
                                             options:MTLResourceStorageModeShared];
      id<MTLBuffer> out_buf = [dev newBufferWithLength:out_bytes
                                               options:MTLResourceStorageModeShared];
      if (in_buf == nil || out_buf == nil) {
        Log::Fatal("ScoreIsolationForestMetal: failed to allocate Metal buffers.");
      }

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
      if (cmd.status != MTLCommandBufferStatusCompleted) {
        const char* err_msg = (cmd.error != nil && cmd.error.localizedDescription != nil)
                                  ? [cmd.error.localizedDescription UTF8String]
                                  : "unknown Metal execution error";
        Log::Fatal("ScoreIsolationForestMetal: GPU command buffer failed: %s", err_msg);
      }

      const auto* sums = reinterpret_cast<const float*>([out_buf contents]);
      for (int64_t i = 0; i < chunk; ++i) {
        const double sum_depth = static_cast<double>(sums[2 * i]) + static_cast<double>(sums[2 * i + 1]);
        const double mean_depth = sum_depth * inv_num_trees;
        out_scores[start + i] = std::exp2(-(mean_depth / c_psi));
      }
    }
  }
}

}  // namespace Falcata

#endif  // USE_METAL
