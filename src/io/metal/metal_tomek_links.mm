/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 *
 * Apple Silicon Metal backend for exact 2-pass minority-seeded Tomek Links
 * detection (FindTomekLinksMetal). Computes exact tiled pairwise squared
 * Euclidean distances with deterministic lowest-index tie-breaking matching
 * FindTomekLinksCPU and FindTomekLinksCUDA.
 */
#ifdef USE_METAL

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>
#include <Falcata/utils/tomek_links.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "../../metal/metal_context.hpp"

namespace Falcata {
namespace {

constexpr const char* kTomekMetalLibKey = "falcata_tomek_links_metal_v2";

struct Tomek1NNParams {
  int32_t n_queries;
  int32_t query_offset;
  int32_t num_rows;
  int32_t num_features;
};

static const char* kTomekMetalMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

struct Tomek1NNParams {
  int n_queries;
  int query_offset;
  int num_rows;
  int num_features;
};

// Exact 1-NN squared Euclidean distance kernel:
// One 256-thread threadgroup per query point scans all num_rows database points
// in coalesced strides and reduces (min_dist, min_idx) deterministically via
// SIMD + threadgroup reduction (lowest row index breaks exact distance ties).
kernel void tomek_exact_1nn_metal(
    device const float* x_norm [[buffer(0)]],
    device const int* query_ids [[buffer(1)]],
    device int* out_nn_idx [[buffer(2)]],
    constant Tomek1NNParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
  const int qi_local = (int)tgid;
  if (qi_local >= p.n_queries) return;
  const int qi = p.query_offset + qi_local;
  const int orig_q = query_ids[qi];
  const int nf = p.num_features;
  device const float* q_row = x_norm + (long)orig_q * (long)nf;

  // Cache up to 64 query coordinates in threadgroup memory to cut device reads.
  threadgroup float s_q[64];
  const int cached_nf = min(nf, 64);
  for (int f = (int)tid; f < cached_nf; f += 256) {
    s_q[f] = q_row[f];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float best_dist = INFINITY;
  int best_idx = -1;

  for (int r = (int)tid; r < p.num_rows; r += 256) {
    if (r == orig_q) continue;
    device const float* db_row = x_norm + (long)r * (long)nf;
    float dist = 0.0f;
    int f = 0;
    for (; f < cached_nf; ++f) {
      const float d = s_q[f] - db_row[f];
      dist += d * d;
    }
    for (; f < nf; ++f) {
      const float d = q_row[f] - db_row[f];
      dist += d * d;
    }
    if (best_idx < 0 || dist < best_dist || (dist == best_dist && r < best_idx)) {
      best_dist = dist;
      best_idx = r;
    }
  }

  // Deterministic SIMD-group reduction (lowest index wins exact ties).
  for (ushort offset = 16u; offset > 0u; offset >>= 1) {
    const float o_dist = simd_shuffle_down(best_dist, offset);
    const int o_idx = simd_shuffle_down(best_idx, offset);
    if (o_idx >= 0 && (best_idx < 0 || o_dist < best_dist || (o_dist == best_dist && o_idx < best_idx))) {
      best_dist = o_dist;
      best_idx = o_idx;
    }
  }

  threadgroup float s_dist[8];
  threadgroup int s_idx[8];
  if (simd_lane == 0u) {
    s_dist[simd_id] = best_dist;
    s_idx[simd_id] = best_idx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    float g_dist = s_dist[0];
    int g_idx = s_idx[0];
    for (int w = 1; w < 8; ++w) {
      const float wd = s_dist[w];
      const int wi = s_idx[w];
      if (wi >= 0 && (g_idx < 0 || wd < g_dist || (wd == g_dist && wi < g_idx))) {
        g_dist = wd;
        g_idx = wi;
      }
    }
    out_nn_idx[qi] = g_idx;
  }
}
)MSL";

id<MTLBuffer> AllocShared(id<MTLDevice> dev, size_t bytes) {
  const size_t nbytes = std::max<size_t>(bytes, 16);
  id<MTLBuffer> buf = [dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
  if (buf == nil) {
    Log::Fatal("FindTomekLinksMetal: failed to allocate %zu bytes", nbytes);
  }
  return buf;
}

id<MTLComputePipelineState> GetTomekPSO() {
  void* raw = metal::MetalContext::Instance().GetOrCreatePipeline(
      kTomekMetalLibKey, kTomekMetalMSL, "tomek_exact_1nn_metal", metal::MetalMathMode::kSafe);
  if (raw == nullptr) {
    Log::Fatal("FindTomekLinksMetal: failed to compile Metal pipeline 'tomek_exact_1nn_metal'");
  }
  return (__bridge id<MTLComputePipelineState>)raw;
}

void RunExact1NNMetal(id<MTLDevice> dev,
                      id<MTLCommandQueue> queue,
                      id<MTLComputePipelineState> pso,
                      id<MTLBuffer> buf_x,
                      const std::vector<int32_t>& query_ids,
                      int32_t num_rows,
                      int32_t num_features,
                      std::vector<int32_t>* out_nn_idx) {
  const int32_t n_q = static_cast<int32_t>(query_ids.size());
  out_nn_idx->assign(static_cast<size_t>(n_q), -1);
  if (n_q <= 0) return;

  id<MTLBuffer> buf_q = AllocShared(dev, static_cast<size_t>(n_q) * sizeof(int32_t));
  id<MTLBuffer> buf_out = AllocShared(dev, static_cast<size_t>(n_q) * sizeof(int32_t));
  std::memcpy(buf_q.contents, query_ids.data(), static_cast<size_t>(n_q) * sizeof(int32_t));

  // Cap per-CB pairwise work to keep command buffers responsive (~128M row-feature ops/CB).
  const int64_t work_per_q = std::max<int64_t>(1, static_cast<int64_t>(num_rows) * static_cast<int64_t>(num_features));
  const int32_t q_batch = std::max<int32_t>(1, static_cast<int32_t>(std::min<int64_t>(n_q, 128000000LL / work_per_q)));

  for (int32_t q0 = 0; q0 < n_q; q0 += q_batch) {
    const int32_t qc = std::min<int32_t>(q_batch, n_q - q0);
    Tomek1NNParams params{qc, q0, num_rows, num_features};
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:buf_x offset:0 atIndex:0];
      [enc setBuffer:buf_q offset:0 atIndex:1];
      [enc setBuffer:buf_out offset:0 atIndex:2];
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(qc), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if ([cb status] != MTLCommandBufferStatusCompleted) {
        Log::Fatal("FindTomekLinksMetal: command buffer failed (status=%ld)",
                   static_cast<long>([cb status]));
      }
    }
  }
  std::memcpy(out_nn_idx->data(), buf_out.contents, static_cast<size_t>(n_q) * sizeof(int32_t));
}

}  // namespace

void FindTomekLinksMetal(const float* X,
                         const float* y,
                         const int32_t num_rows,
                         const int32_t num_features,
                         const int standardize,
                         const int remove_mode,
                         uint8_t* out_keep_mult,
                         int32_t* out_num_links,
                         double* out_elapsed_ms,
                         const uint8_t* fold_ids,
                         uint8_t* out_exempt_fold) {
  const auto t0 = std::chrono::steady_clock::now();
  CHECK_NOTNULL(X);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(out_keep_mult);
  if (num_features <= 0) {
    Log::Fatal("FindTomekLinks requires num_features > 0, got %d", num_features);
  }
  if (remove_mode != 0 && remove_mode != 1) {
    Log::Fatal("FindTomekLinks remove_mode must be 0 (majority) or 1 (both), got %d", remove_mode);
  }
  if (num_rows <= 0) {
    if (out_num_links != nullptr) *out_num_links = 0;
    if (out_elapsed_ms != nullptr) *out_elapsed_ms = 0.0;
    return;
  }

  std::memset(out_keep_mult, 1, static_cast<size_t>(num_rows));
  if (out_exempt_fold != nullptr) {
    std::memset(out_exempt_fold, 255, static_cast<size_t>(num_rows));
  }
  if (num_rows == 1) {
    if (out_num_links != nullptr) *out_num_links = 0;
    if (out_elapsed_ms != nullptr) *out_elapsed_ms = 0.0;
    return;
  }

  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("FindTomekLinksMetal: no usable Apple Metal GPU device found.");
  }

  const size_t x_bytes = static_cast<size_t>(num_rows) * static_cast<size_t>(num_features) * sizeof(float);
  if (x_bytes > ctx.MaxBufferLength()) {
    Log::Warning("FindTomekLinksMetal: feature matrix (%zu bytes) exceeds Metal maxBufferLength; falling back to CPU.",
                 x_bytes);
    FindTomekLinksCPU(X, y, num_rows, num_features, standardize, remove_mode,
                      out_keep_mult, out_num_links, out_elapsed_ms, fold_ids, out_exempt_fold);
    return;
  }

  std::vector<int32_t> pos_rows;
  std::vector<int32_t> neg_rows;
  pos_rows.reserve(static_cast<size_t>(num_rows) / 4);
  neg_rows.reserve(static_cast<size_t>(num_rows));
  for (int32_t r = 0; r < num_rows; ++r) {
    if (y[r] > 0.5f) {
      pos_rows.push_back(r);
    } else {
      neg_rows.push_back(r);
    }
  }
  if (pos_rows.empty() || neg_rows.empty()) {
    if (out_num_links != nullptr) *out_num_links = 0;
    if (out_elapsed_ms != nullptr) *out_elapsed_ms = 0.0;
    return;
  }

  // Standardize / sanitize directly into UMA shared buffer (zero extra full-matrix copy).
  std::vector<double> means(static_cast<size_t>(num_features), 0.0);
  std::vector<double> inv_stds(static_cast<size_t>(num_features), 1.0);
  if (standardize != 0) {
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int32_t f = 0; f < num_features; ++f) {
      double sum = 0.0;
      double sumsq = 0.0;
      int64_t cnt = 0;
      for (int32_t r = 0; r < num_rows; ++r) {
        const float v = X[static_cast<size_t>(r) * static_cast<size_t>(num_features) + static_cast<size_t>(f)];
        if (std::isfinite(v)) {
          const double dv = static_cast<double>(v);
          sum += dv;
          sumsq += dv * dv;
          ++cnt;
        }
      }
      if (cnt > 0) {
        const double mean = sum / static_cast<double>(cnt);
        const double var = (sumsq / static_cast<double>(cnt)) - mean * mean;
        const double sd = (var > 1e-16) ? std::sqrt(var) : 0.0;
        means[static_cast<size_t>(f)] = mean;
        inv_stds[static_cast<size_t>(f)] = (sd > 1e-8) ? (1.0 / sd) : 0.0;
      } else {
        means[static_cast<size_t>(f)] = 0.0;
        inv_stds[static_cast<size_t>(f)] = 0.0;
      }
    }
  }

  const bool min_is_pos = (pos_rows.size() <= neg_rows.size());
  const std::vector<int32_t>& min_rows = min_is_pos ? pos_rows : neg_rows;
  const int32_t n_min = static_cast<int32_t>(min_rows.size());
  const bool track_exempt = (fold_ids != nullptr && out_exempt_fold != nullptr);
  int32_t num_links = 0;

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    id<MTLComputePipelineState> pso = GetTomekPSO();

    id<MTLBuffer> buf_x = AllocShared(dev, x_bytes);
    float* x_norm = reinterpret_cast<float*>(buf_x.contents);
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int32_t r = 0; r < num_rows; ++r) {
      const size_t base = static_cast<size_t>(r) * static_cast<size_t>(num_features);
      for (int32_t f = 0; f < num_features; ++f) {
        const float v = X[base + static_cast<size_t>(f)];
        if (std::isfinite(v)) {
          x_norm[base + static_cast<size_t>(f)] =
              (standardize != 0)
                  ? static_cast<float>((static_cast<double>(v) - means[static_cast<size_t>(f)]) *
                                       inv_stds[static_cast<size_t>(f)])
                  : v;
        } else {
          x_norm[base + static_cast<size_t>(f)] = 0.0f;
        }
      }
    }

    // Pass 1: exact 1-NN for every minority row across all N rows.
    std::vector<int32_t> min_nn_idx;
    RunExact1NNMetal(dev, queue, pso, buf_x, min_rows, num_rows, num_features, &min_nn_idx);

    std::vector<uint8_t> maj_seen(static_cast<size_t>(num_rows), 0u);
    std::vector<int32_t> cand_maj_rows;
    cand_maj_rows.reserve(static_cast<size_t>(n_min));
    std::vector<int32_t> min_row_to_nn(static_cast<size_t>(num_rows), -1);

    for (int32_t pi = 0; pi < n_min; ++pi) {
      const int32_t p = min_rows[static_cast<size_t>(pi)];
      const int32_t q = min_nn_idx[static_cast<size_t>(pi)];
      if (q < 0) continue;
      min_row_to_nn[static_cast<size_t>(p)] = q;
      const bool q_is_pos = (y[q] > 0.5f);
      if (q_is_pos != min_is_pos) {
        if (maj_seen[static_cast<size_t>(q)] == 0u) {
          maj_seen[static_cast<size_t>(q)] = 1u;
          cand_maj_rows.push_back(q);
        }
      }
    }

    if (!cand_maj_rows.empty()) {
      // Pass 2: exact 1-NN for candidate majority points to verify mutual 1-NN.
      std::vector<int32_t> maj_nn_idx;
      RunExact1NNMetal(dev, queue, pso, buf_x, cand_maj_rows, num_rows, num_features, &maj_nn_idx);
      const int32_t n_cand = static_cast<int32_t>(cand_maj_rows.size());
      for (int32_t ci = 0; ci < n_cand; ++ci) {
        const int32_t q = cand_maj_rows[static_cast<size_t>(ci)];
        const int32_t p = maj_nn_idx[static_cast<size_t>(ci)];
        if (p < 0) continue;
        if (min_row_to_nn[static_cast<size_t>(p)] == q) {
          out_keep_mult[q] = 0u;
          if (track_exempt && fold_ids[p] != fold_ids[q] && fold_ids[p] < 255u) {
            out_exempt_fold[q] = fold_ids[p];
          }
          if (remove_mode != 0) {
            out_keep_mult[p] = 0u;
            if (track_exempt && fold_ids[p] != fold_ids[q] && fold_ids[q] < 255u) {
              out_exempt_fold[p] = fold_ids[q];
            }
          }
          ++num_links;
        }
      }
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  if (out_num_links != nullptr) {
    *out_num_links = num_links;
  }
  if (out_elapsed_ms != nullptr) {
    *out_elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  }
}

}  // namespace Falcata

#endif  // USE_METAL
