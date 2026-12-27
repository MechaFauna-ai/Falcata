/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/catset_forest.h>

#ifdef USE_METAL

#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../metal/metal_context.hpp"
#include "../catset_internal.hpp"

namespace Falcata {

using namespace CatSetInternal;  // NOLINT

namespace {

struct alignas(16) MetalCSNumHistParams {
  uint32_t nrow;
  uint32_t beg;
  uint32_t count;
  uint32_t num_active_num;
  uint32_t num_tiles;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(MetalCSNumHistParams) == 32, "MetalCSNumHistParams must be 32 bytes");

struct alignas(16) MetalCSSetMeta {
  int32_t sf;
  uint32_t vocab_size;
  uint64_t tok_base;
  uint32_t hist_offset;
  uint32_t rank_offset;
  uint32_t K;
  uint32_t pad0;
};
static_assert(sizeof(MetalCSSetMeta) == 32, "MetalCSSetMeta must be 32 bytes");

struct alignas(16) MetalCSSetHistParams {
  uint32_t nrow;
  uint32_t beg;
  uint32_t count;
  uint32_t num_active_set;
  uint32_t num_tiles;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(MetalCSSetHistParams) == 32, "MetalCSSetHistParams must be 32 bytes");

struct alignas(16) MetalCSPredNode {
  int32_t left_child;
  int32_t right_child;
  int32_t feature_idx;
  int32_t mask_word_offset;
  int32_t mask_word_count;
  uint32_t split_type;
  uint32_t default_left;
  float threshold;
  float val_hi;
  float val_lo;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(MetalCSPredNode) == 48, "MetalCSPredNode must be 48 bytes");

struct alignas(16) MetalCSTreeMeta {
  uint32_t node_offset;
  uint32_t mask_offset;
  uint32_t class_idx;
  uint32_t pad0;
};
static_assert(sizeof(MetalCSTreeMeta) == 16, "MetalCSTreeMeta must be 16 bytes");

struct alignas(16) MetalCSPredParams {
  uint32_t nrow;
  uint32_t num_num;
  uint32_t num_set;
  uint32_t num_trees;
  uint32_t n_out;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(MetalCSPredParams) == 32, "MetalCSPredParams must be 32 bytes");

static const char* const kCatSetMetalShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct MetalCSNumHistParams {
  uint nrow;
  uint beg;
  uint count;
  uint num_active_num;
  uint num_tiles;
  uint pad0;
  uint pad1;
  uint pad2;
};

struct MetalCSSetMeta {
  int sf;
  uint vocab_size;
  ulong tok_base;
  uint hist_offset;
  uint rank_offset;
  uint K;
  uint pad0;
};

struct MetalCSSetHistParams {
  uint nrow;
  uint beg;
  uint count;
  uint num_active_set;
  uint num_tiles;
  uint pad0;
  uint pad1;
  uint pad2;
};

struct MetalCSPredNode {
  int left_child;
  int right_child;
  int feature_idx;
  int mask_word_offset;
  int mask_word_count;
  uint split_type;
  uint default_left;
  float threshold;
  float val_hi;
  float val_lo;
  uint pad0;
  uint pad1;
};

struct MetalCSTreeMeta {
  uint node_offset;
  uint mask_offset;
  uint class_idx;
  uint pad0;
};

struct MetalCSPredParams {
  uint nrow;
  uint num_num;
  uint num_set;
  uint num_trees;
  uint n_out;
  uint pad0;
  uint pad1;
  uint pad2;
};

// Exact carry-propagating 64-bit integer atomic add using two 32-bit atomic_uints.
// Produces bit-exact two's-complement int64 sums identical to CPU.
inline void atomic_add_i64(device atomic_uint* dst_lo_hi, long val) {
  ulong u = as_type<ulong>(val);
  uint lo = uint(u & 0xFFFFFFFFUL);
  uint hi = uint(u >> 32);
  uint old_lo = atomic_fetch_add_explicit(&dst_lo_hi[0], lo, memory_order_relaxed);
  uint carry = (old_lo + lo < old_lo) ? 1u : 0u;
  uint hi_add = hi + carry;
  if (hi_add != 0u) {
    atomic_fetch_add_explicit(&dst_lo_hi[1], hi_add, memory_order_relaxed);
  }
}

inline void tg_atomic_add_i64(threadgroup atomic_uint* dst_lo_hi, long val) {
  ulong u = as_type<ulong>(val);
  uint lo = uint(u & 0xFFFFFFFFUL);
  uint hi = uint(u >> 32);
  uint old_lo = atomic_fetch_add_explicit(&dst_lo_hi[0], lo, memory_order_relaxed);
  uint carry = (old_lo + lo < old_lo) ? 1u : 0u;
  uint hi_add = hi + carry;
  if (hi_add != 0u) {
    atomic_fetch_add_explicit(&dst_lo_hi[1], hi_add, memory_order_relaxed);
  }
}

// 1. Numerical feature histogram kernel (bit-exact int64 qg, qh, cnt per bin [0..256]).
// Layout: out_hist[active_idx * 257 * 3 * 2] as (qg_lo, qg_hi, qh_lo, qh_hi, cnt_lo, cnt_hi).
kernel void catset_num_hist_metal(
    device const uchar* num_binned [[buffer(0)]],
    device const int* row_indices [[buffer(1)]],
    device const long* qg [[buffer(2)]],
    device const long* qh [[buffer(3)]],
    device const int* row_mult [[buffer(4)]],
    device const int* active_num [[buffer(5)]],
    device atomic_uint* out_hist [[buffer(6)]],
    constant MetalCSNumHistParams& p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]) {
  const uint tid = tid2.x;
  const uint tg_size = tg_size2.x;
  uint tile = tg_id.x;
  uint fi = tg_id.y;
  if (fi >= p.num_active_num) return;

  threadgroup atomic_uint tg_h[257 * 6];
  for (uint i = tid; i < 257u * 6u; i += tg_size) {
    atomic_store_explicit(&tg_h[i], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  int f = active_num[fi];
  device const uchar* col = num_binned + ulong(f) * ulong(p.nrow);
  uint tile_rows = (p.count + p.num_tiles - 1u) / p.num_tiles;
  uint start = tile * tile_rows;
  uint end = min(p.count, start + tile_rows);

  for (uint idx = start + tid; idx < end; idx += tg_size) {
    int r = row_indices[p.beg + idx];
    uint b = uint(col[r]);
    uint base = b * 6u;
    tg_atomic_add_i64(&tg_h[base + 0u], qg[r]);
    tg_atomic_add_i64(&tg_h[base + 2u], qh[r]);
    tg_atomic_add_i64(&tg_h[base + 4u], long(row_mult[r]));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong g_base = ulong(fi) * 257ul * 6ul;
  for (uint b = tid; b < 257u; b += tg_size) {
    uint tb = b * 6u;
    ulong cnt_u = ulong(atomic_load_explicit(&tg_h[tb + 4u], memory_order_relaxed)) |
                  (ulong(atomic_load_explicit(&tg_h[tb + 5u], memory_order_relaxed)) << 32);
    if (cnt_u != 0ul) {
      ulong g_u = ulong(atomic_load_explicit(&tg_h[tb + 0u], memory_order_relaxed)) |
                  (ulong(atomic_load_explicit(&tg_h[tb + 1u], memory_order_relaxed)) << 32);
      ulong h_u = ulong(atomic_load_explicit(&tg_h[tb + 2u], memory_order_relaxed)) |
                  (ulong(atomic_load_explicit(&tg_h[tb + 3u], memory_order_relaxed)) << 32);
      atomic_add_i64(&out_hist[g_base + ulong(tb + 0u)], as_type<long>(g_u));
      atomic_add_i64(&out_hist[g_base + ulong(tb + 2u)], as_type<long>(h_u));
      atomic_add_i64(&out_hist[g_base + ulong(tb + 4u)], as_type<long>(cnt_u));
    }
  }
}

// 2. Categorical-set token histogram kernel (bit-exact int64 tok_qg, tok_qh, tok_cnt).
kernel void catset_tok_hist_metal(
    device const long* all_offsets [[buffer(0)]],
    device const int* all_tokens [[buffer(1)]],
    device const int* row_indices [[buffer(2)]],
    device const long* qg [[buffer(3)]],
    device const long* qh [[buffer(4)]],
    device const int* row_mult [[buffer(5)]],
    device const MetalCSSetMeta* set_meta [[buffer(6)]],
    device atomic_uint* out_tok_hist [[buffer(7)]],
    constant MetalCSSetHistParams& p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]) {
  const uint tid = tid2.x;
  const uint tg_size = tg_size2.x;
  uint tile = tg_id.x;
  uint si = tg_id.y;
  if (si >= p.num_active_set) return;

  MetalCSSetMeta sm = set_meta[si];
  device const long* offs = all_offsets + ulong(sm.sf) * ulong(p.nrow + 1u);
  device const int* toks = all_tokens + sm.tok_base;
  device atomic_uint* dst = out_tok_hist + ulong(sm.hist_offset) * 6ul;

  uint tile_rows = (p.count + p.num_tiles - 1u) / p.num_tiles;
  uint start = tile * tile_rows;
  uint end = min(p.count, start + tile_rows);

  for (uint idx = start + tid; idx < end; idx += tg_size) {
    int r = row_indices[p.beg + idx];
    long g_r = qg[r];
    long h_r = qh[r];
    long c_r = long(row_mult[r]);
    long t0 = offs[r];
    long t1 = offs[r + 1];
    for (long t = t0; t < t1; ++t) {
      uint v = uint(toks[t]);
      ulong base = ulong(v) * 6ul;
      atomic_add_i64(&dst[base + 0ul], g_r);
      atomic_add_i64(&dst[base + 2ul], h_r);
      atomic_add_i64(&dst[base + 4ul], c_r);
    }
  }
}

// 3. Categorical-set two-way min-rank histogram kernel (arXiv:2009.09991).
// Output layout per set feature: desc[K * 6] followed by asc[K * 6] (starting at hist_offset * 12).
kernel void catset_rank_hist_metal(
    device const long* all_offsets [[buffer(0)]],
    device const int* all_tokens [[buffer(1)]],
    device const int* row_indices [[buffer(2)]],
    device const long* qg [[buffer(3)]],
    device const long* qh [[buffer(4)]],
    device const int* row_mult [[buffer(5)]],
    device const MetalCSSetMeta* set_meta [[buffer(6)]],
    device const int* all_rank_desc [[buffer(7)]],
    device atomic_uint* out_rank_hist [[buffer(8)]],
    constant MetalCSSetHistParams& p [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]) {
  const uint tid = tid2.x;
  const uint tg_size = tg_size2.x;
  uint tile = tg_id.x;
  uint si = tg_id.y;
  if (si >= p.num_active_set) return;

  MetalCSSetMeta sm = set_meta[si];
  int K = int(sm.K);
  if (K <= 0) return;

  device const long* offs = all_offsets + ulong(sm.sf) * ulong(p.nrow + 1u);
  device const int* toks = all_tokens + sm.tok_base;
  device const int* rank_desc = all_rank_desc + sm.rank_offset;
  device atomic_uint* dst_desc = out_rank_hist + ulong(sm.hist_offset) * 12ul;
  device atomic_uint* dst_asc = dst_desc + ulong(K) * 6ul;

  uint tile_rows = (p.count + p.num_tiles - 1u) / p.num_tiles;
  uint start = tile * tile_rows;
  uint end = min(p.count, start + tile_rows);

  for (uint idx = start + tid; idx < end; idx += tg_size) {
    int r = row_indices[p.beg + idx];
    int r_min = K;
    int r_max = -1;
    long t0 = offs[r];
    long t1 = offs[r + 1];
    for (long t = t0; t < t1; ++t) {
      int rk = rank_desc[toks[t]];
      if (rk < K) {
        if (rk < r_min) r_min = rk;
        if (rk > r_max) r_max = rk;
      }
    }
    if (r_min < K) {
      long g_r = qg[r];
      long h_r = qh[r];
      long c_r = long(row_mult[r]);
      ulong db = ulong(r_min) * 6ul;
      atomic_add_i64(&dst_desc[db + 0ul], g_r);
      atomic_add_i64(&dst_desc[db + 2ul], h_r);
      atomic_add_i64(&dst_desc[db + 4ul], c_r);
      int r_asc = (K - 1) - r_max;
      ulong ab = ulong(r_asc) * 6ul;
      atomic_add_i64(&dst_asc[ab + 0ul], g_r);
      atomic_add_i64(&dst_asc[ab + 2ul], h_r);
      atomic_add_i64(&dst_asc[ab + 4ul], c_r);
    }
  }
}

inline float2 cs_two_sum(float a, float b) {
  float s = a + b;
  float bb = s - a;
  return float2(s, (a - (s - bb)) + (b - bb));
}

inline float2 cs_df_add(float2 a, float2 b) {
  float2 s = cs_two_sum(a.x, b.x);
  s.y += a.y + b.y;
  float hi = s.x + s.y;
  return float2(hi, s.y - (hi - s.x));
}

// 4. Batch CatSetForest prediction kernel.
kernel void catset_predict_metal(
    device const float* num_data [[buffer(0)]],
    device const long* set_offsets [[buffer(1)]],
    device const int* set_tokens [[buffer(2)]],
    device const ulong* set_tok_bases [[buffer(3)]],
    device const MetalCSTreeMeta* tree_meta [[buffer(4)]],
    device const MetalCSPredNode* all_nodes [[buffer(5)]],
    device const ulong* all_masks [[buffer(6)]],
    device const float2* base_scores [[buffer(7)]],
    device float2* out_raw [[buffer(8)]],
    constant MetalCSPredParams& p [[buffer(9)]],
    uint r [[thread_position_in_grid]]) {
  if (r >= p.nrow) return;
  device const float* num_row = (p.num_num > 0u) ? (num_data + ulong(r) * ulong(p.num_num)) : nullptr;

  float2 acc[32];
  const uint n_out = min(p.n_out, 32u);
  for (uint k = 0u; k < n_out; ++k) acc[k] = base_scores[k];

  for (uint ti = 0u; ti < p.num_trees; ++ti) {
    MetalCSTreeMeta tm = tree_meta[ti];
    device const MetalCSPredNode* nodes = all_nodes + tm.node_offset;
    device const ulong* masks = all_masks + tm.mask_offset;
    int nid = 0;
    while (true) {
      MetalCSPredNode cur = nodes[nid];
      if (cur.split_type == 0u || cur.left_child < 0) {
        if (tm.class_idx < n_out) {
          acc[tm.class_idx] = cs_df_add(acc[tm.class_idx], float2(cur.val_hi, cur.val_lo));
        }
        break;
      }
      bool go_left = false;
      if (cur.split_type == 1u) {
        float x = num_row[cur.feature_idx];
        go_left = isnan(x) ? (cur.default_left != 0u) : (x <= cur.threshold);
      } else {
        uint sf = uint(cur.feature_idx);
        device const long* offs = set_offsets + ulong(sf) * ulong(p.nrow + 1u);
        device const int* toks = set_tokens + set_tok_bases[sf];
        device const ulong* words = masks + cur.mask_word_offset;
        int max_tok = cur.mask_word_count * 64;
        bool intersects = false;
        long t0 = offs[r];
        long t1 = offs[r + 1];
        for (long t = t0; t < t1; ++t) {
          int tok = toks[t];
          if (tok >= 0 && tok < max_tok && ((words[tok >> 6] >> (tok & 63)) & 1ul) != 0ul) {
            intersects = true;
            break;
          }
        }
        go_left = !intersects;
      }
      nid = go_left ? cur.left_child : cur.right_child;
    }
  }

  device float2* dst = out_raw + ulong(r) * ulong(p.n_out);
  for (uint k = 0u; k < n_out; ++k) dst[k] = acc[k];
}
)MSL";

inline void SplitDoubleToF2CS(double d, float* hi, float* lo) {
  const float h = static_cast<float>(d);
  const float l = static_cast<float>(d - static_cast<double>(h));
  *hi = h;
  *lo = l;
}

inline int64_t ReadU32PairAsI64(const uint32_t* p) {
  const uint64_t u = static_cast<uint64_t>(p[0]) | (static_cast<uint64_t>(p[1]) << 32);
  int64_t out = 0;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

inline void CheckCSCmd(id<MTLCommandBuffer> cmd, const char* ctx) {
  if (cmd.status != MTLCommandBufferStatusCompleted) {
    const char* err_msg = (cmd.error != nil && cmd.error.localizedDescription != nil)
                              ? [cmd.error.localizedDescription UTF8String]
                              : "unknown Metal execution error";
    Log::Fatal("%s: Metal command buffer failed: %s", ctx, err_msg);
  }
}

}  // namespace

void FitCatSetForestMetal(const float* num_data,
                          int64_t nrow,
                          int32_t num_num,
                          const std::vector<std::vector<int64_t>>& dedup_offsets,
                          const std::vector<std::vector<int32_t>>& dedup_tokens,
                          const std::vector<int32_t>& vocab_sizes,
                          const std::vector<std::vector<double>>& num_bin_edges,
                          const std::vector<uint8_t>& num_binned_col_major,
                          const std::vector<int32_t>& num_bins_per_col,
                          const double* label,
                          const std::vector<double>& weights,
                          const CatSetConfig& cfg,
                          CatSetForestModel* model) {
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("FitCatSetForestMetal: Metal device is not available.");
  }

  const int32_t num_set = static_cast<int32_t>(vocab_sizes.size());
  const int32_t n_out = (cfg.objective == static_cast<int32_t>(CatSetObjective::kMulticlass))
                            ? cfg.num_class
                            : 1;
  const int32_t n_threads = (cfg.num_threads > 0) ? cfg.num_threads : std::max(1, OMP_NUM_THREADS());
  (void)n_threads;

  std::vector<CatSetColumnView> dedup_views(static_cast<size_t>(num_set));
  for (int32_t c = 0; c < num_set; ++c) {
    dedup_views[static_cast<size_t>(c)] = CatSetColumnView{
        dedup_offsets[static_cast<size_t>(c)].data(),
        dedup_tokens[static_cast<size_t>(c)].data(),
        vocab_sizes[static_cast<size_t>(c)]};
  }

  std::vector<double> raw_preds;
  ComputeBaseScoresAndInitPreds(label, weights, nrow, cfg, &model->base_scores, &raw_preds);

  std::vector<double> eff_grad(static_cast<size_t>(nrow));
  std::vector<double> eff_hess(static_cast<size_t>(nrow));
  GradHessQuant qgh;

  // Flatten CSR set columns once for Metal upload.
  std::vector<int64_t> flat_offsets(static_cast<size_t>(num_set) * static_cast<size_t>(nrow + 1), 0);
  std::vector<uint64_t> tok_bases(static_cast<size_t>(num_set), 0);
  uint64_t total_nnz = 0;
  for (int32_t sf = 0; sf < num_set; ++sf) {
    tok_bases[static_cast<size_t>(sf)] = total_nnz;
    std::memcpy(flat_offsets.data() + static_cast<size_t>(sf) * static_cast<size_t>(nrow + 1),
                dedup_offsets[static_cast<size_t>(sf)].data(),
                static_cast<size_t>(nrow + 1) * sizeof(int64_t));
    total_nnz += static_cast<uint64_t>(dedup_tokens[static_cast<size_t>(sf)].size());
  }
  std::vector<int32_t> flat_tokens(static_cast<size_t>(std::max<uint64_t>(1, total_nnz)), 0);
  for (int32_t sf = 0; sf < num_set; ++sf) {
    if (!dedup_tokens[static_cast<size_t>(sf)].empty()) {
      std::memcpy(flat_tokens.data() + tok_bases[static_cast<size_t>(sf)],
                  dedup_tokens[static_cast<size_t>(sf)].data(),
                  dedup_tokens[static_cast<size_t>(sf)].size() * sizeof(int32_t));
    }
  }

  model->trees.clear();
  model->trees.reserve(static_cast<size_t>(cfg.num_trees) * static_cast<size_t>(n_out));
  model->feature_importances.assign(static_cast<size_t>(num_num + num_set), 0.0);
  model->num_leaves_total = 0;

  const double leaf_scale =
      (cfg.boosting_type == static_cast<int32_t>(CatSetBoostingType::kRF))
          ? (1.0 / static_cast<double>(cfg.num_trees))
          : cfg.learning_rate;

  struct NodeState {
    int32_t node_id = 0;
    int32_t begin = 0;
    int32_t count = 0;
    int64_t eff_count = 0;
    int32_t depth = 0;
    double sum_g = 0.0;
    double sum_h = 0.0;
    double gain = 0.0;
    bool evaluated = false;
    SplitCandidate best_split;
  };

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    id<MTLComputePipelineState> pso_num = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("catset_metal", kCatSetMetalShaderSource, "catset_num_hist_metal");
    id<MTLComputePipelineState> pso_tok = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("catset_metal", kCatSetMetalShaderSource, "catset_tok_hist_metal");
    id<MTLComputePipelineState> pso_rank = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("catset_metal", kCatSetMetalShaderSource, "catset_rank_hist_metal");

    uint8_t dummy_u8 = 0u;
    int64_t dummy_i64 = 0;
    id<MTLBuffer> num_bins_buf = num_binned_col_major.empty()
                                     ? [dev newBufferWithBytes:&dummy_u8 length:1 options:MTLResourceStorageModeShared]
                                     : [dev newBufferWithBytes:num_binned_col_major.data()
                                                        length:num_binned_col_major.size()
                                                       options:MTLResourceStorageModeShared];
    id<MTLBuffer> offs_buf = flat_offsets.empty()
                                 ? [dev newBufferWithBytes:&dummy_i64 length:sizeof(int64_t) options:MTLResourceStorageModeShared]
                                 : [dev newBufferWithBytes:flat_offsets.data()
                                                    length:flat_offsets.size() * sizeof(int64_t)
                                                   options:MTLResourceStorageModeShared];
    id<MTLBuffer> toks_buf = [dev newBufferWithBytes:flat_tokens.data()
                                              length:flat_tokens.size() * sizeof(int32_t)
                                             options:MTLResourceStorageModeShared];

    id<MTLBuffer> row_idx_buf = [dev newBufferWithLength:static_cast<size_t>(nrow) * sizeof(int32_t)
                                                 options:MTLResourceStorageModeShared];
    id<MTLBuffer> qg_buf = [dev newBufferWithLength:static_cast<size_t>(nrow) * sizeof(int64_t)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> qh_buf = [dev newBufferWithLength:static_cast<size_t>(nrow) * sizeof(int64_t)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> mult_buf = [dev newBufferWithLength:static_cast<size_t>(nrow) * sizeof(int32_t)
                                              options:MTLResourceStorageModeShared];

    const size_t max_num_hist_bytes = std::max<size_t>(4, static_cast<size_t>(std::max(1, num_num)) * 257 * 6 * sizeof(uint32_t));
    id<MTLBuffer> num_hist_buf = [dev newBufferWithLength:max_num_hist_bytes options:MTLResourceStorageModeShared];

    size_t total_vocab_sum = 0;
    for (int32_t v : vocab_sizes) total_vocab_sum += static_cast<size_t>(v);
    const size_t max_tok_hist_bytes = std::max<size_t>(4, total_vocab_sum * 6 * sizeof(uint32_t));
    const size_t max_rank_hist_bytes = std::max<size_t>(4, total_vocab_sum * 12 * sizeof(uint32_t));
    const size_t max_rank_desc_bytes = std::max<size_t>(4, total_vocab_sum * sizeof(int32_t));
    id<MTLBuffer> tok_hist_buf = [dev newBufferWithLength:max_tok_hist_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> rank_hist_buf = [dev newBufferWithLength:max_rank_hist_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> rank_desc_buf = [dev newBufferWithLength:max_rank_desc_bytes options:MTLResourceStorageModeShared];

    std::vector<int32_t> active_rows, row_mult, active_num, active_set, row_indices, row_indices_tmp;

    for (int32_t round = 0; round < cfg.num_trees; ++round) {
      std::vector<std::vector<double>> round_grads;
      std::vector<std::vector<double>> round_hess;
      ComputeRoundGradHess(label, weights, model->base_scores, raw_preds, nrow, cfg,
                           &round_grads, &round_hess);

      for (int32_t cls = 0; cls < n_out; ++cls) {
        const uint64_t tree_seed = cfg.seed ^ (static_cast<uint64_t>(round) * 0x9e3779b97f4a7c15ULL) ^
                                   (static_cast<uint64_t>(cls) * 0xbf58476d1ce4e5b9ULL);
        SampleTreeRows(nrow, cfg.boosting_type, cfg.subsample_fraction, tree_seed ^ 11ULL,
                       &active_rows, &row_mult);
        SampleTreeFeatures(num_num, num_set, cfg.colsample_fraction, tree_seed ^ 29ULL,
                           &active_num, &active_set);

        const auto& g_src = round_grads[static_cast<size_t>(cls)];
        const auto& h_src = round_hess[static_cast<size_t>(cls)];
        for (int64_t i = 0; i < nrow; ++i) {
          const double m = static_cast<double>(row_mult[static_cast<size_t>(i)]);
          eff_grad[static_cast<size_t>(i)] = g_src[static_cast<size_t>(i)] * m;
          eff_hess[static_cast<size_t>(i)] = h_src[static_cast<size_t>(i)] * m;
        }
        QuantizeGradHess(eff_grad, eff_hess, nrow, &qgh);

        std::memcpy([qg_buf contents], qgh.qg.data(), static_cast<size_t>(nrow) * sizeof(int64_t));
        std::memcpy([qh_buf contents], qgh.qh.data(), static_cast<size_t>(nrow) * sizeof(int64_t));
        std::memcpy([mult_buf contents], row_mult.data(), static_cast<size_t>(nrow) * sizeof(int32_t));

        id<MTLBuffer> active_num_buf = active_num.empty()
                                           ? [dev newBufferWithLength:4 options:MTLResourceStorageModeShared]
                                           : [dev newBufferWithBytes:active_num.data()
                                                              length:active_num.size() * sizeof(int32_t)
                                                             options:MTLResourceStorageModeShared];

        row_indices = active_rows;
        row_indices_tmp.resize(row_indices.size());

        int64_t root_qg = 0, root_qh = 0, root_cnt = 0;
        for (int32_t r : row_indices) {
          root_qg += qgh.qg[static_cast<size_t>(r)];
          root_qh += qgh.qh[static_cast<size_t>(r)];
          root_cnt += row_mult[static_cast<size_t>(r)];
        }
        const double root_g = static_cast<double>(root_qg) * qgh.inv_scale_g;
        const double root_h = static_cast<double>(root_qh) * qgh.inv_scale_h;

        CatSetTree tree;
        tree.class_idx = cls;
        CatSetNode root_node;
        root_node.split_type = static_cast<uint8_t>(CatSetSplitType::kLeaf);
        root_node.value = leaf_scale * LeafOutput(root_g, root_h, cfg.lambda_l1, cfg.lambda_l2);
        tree.nodes.push_back(root_node);

        std::vector<NodeState> open_leaves;
        NodeState root_st;
        root_st.node_id = 0;
        root_st.begin = 0;
        root_st.count = static_cast<int32_t>(row_indices.size());
        root_st.eff_count = root_cnt;
        root_st.depth = 0;
        root_st.sum_g = root_g;
        root_st.sum_h = root_h;
        root_st.gain = LeafGain(root_g, root_h, cfg.lambda_l1, cfg.lambda_l2);
        open_leaves.push_back(std::move(root_st));

        auto eval_node = [&](NodeState* ns) {
          ns->evaluated = true;
          ns->best_split = SplitCandidate{};
          if (ns->depth >= cfg.max_depth ||
              ns->eff_count < 2 * static_cast<int64_t>(cfg.min_samples_leaf) ||
              ns->count <= 0) {
            return;
          }

          std::memcpy(reinterpret_cast<int32_t*>([row_idx_buf contents]) + ns->begin,
                      row_indices.data() + ns->begin,
                      static_cast<size_t>(ns->count) * sizeof(int32_t));

          const uint32_t num_tiles = static_cast<uint32_t>(
              std::max<int32_t>(1, std::min<int32_t>(32, (ns->count + 1023) / 1024)));

          // Prepare set metadata for token histograms.
          std::vector<MetalCSSetMeta> set_meta(active_set.size());
          uint32_t tok_hist_cursor = 0;
          for (size_t si = 0; si < active_set.size(); ++si) {
            const int32_t sf = active_set[si];
            const uint32_t V = static_cast<uint32_t>(vocab_sizes[static_cast<size_t>(sf)]);
            set_meta[si] = {sf, V, tok_bases[static_cast<size_t>(sf)], tok_hist_cursor, 0u, 0u, 0u};
            tok_hist_cursor += V;
          }

          if (!active_num.empty()) {
            std::memset([num_hist_buf contents], 0, active_num.size() * 257 * 6 * sizeof(uint32_t));
          }
          if (!active_set.empty() && tok_hist_cursor > 0) {
            std::memset([tok_hist_buf contents], 0, static_cast<size_t>(tok_hist_cursor) * 6 * sizeof(uint32_t));
          }

          // Command buffer 1: numerical histograms + token histograms in parallel on Metal GPU.
          if (!active_num.empty() || !active_set.empty()) {
            @autoreleasepool {
              id<MTLCommandBuffer> cmd = [queue commandBuffer];
              id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

              if (!active_num.empty()) {
                MetalCSNumHistParams np{};
                np.nrow = static_cast<uint32_t>(nrow);
                np.beg = static_cast<uint32_t>(ns->begin);
                np.count = static_cast<uint32_t>(ns->count);
                np.num_active_num = static_cast<uint32_t>(active_num.size());
                np.num_tiles = num_tiles;
                [enc setComputePipelineState:pso_num];
                [enc setBuffer:num_bins_buf offset:0 atIndex:0];
                [enc setBuffer:row_idx_buf offset:0 atIndex:1];
                [enc setBuffer:qg_buf offset:0 atIndex:2];
                [enc setBuffer:qh_buf offset:0 atIndex:3];
                [enc setBuffer:mult_buf offset:0 atIndex:4];
                [enc setBuffer:active_num_buf offset:0 atIndex:5];
                [enc setBuffer:num_hist_buf offset:0 atIndex:6];
                [enc setBytes:&np length:sizeof(np) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(num_tiles, static_cast<NSUInteger>(active_num.size()), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
              }

              if (!active_set.empty()) {
                id<MTLBuffer> sm_buf = [dev newBufferWithBytes:set_meta.data()
                                                        length:set_meta.size() * sizeof(MetalCSSetMeta)
                                                       options:MTLResourceStorageModeShared];
                MetalCSSetHistParams sp{};
                sp.nrow = static_cast<uint32_t>(nrow);
                sp.beg = static_cast<uint32_t>(ns->begin);
                sp.count = static_cast<uint32_t>(ns->count);
                sp.num_active_set = static_cast<uint32_t>(active_set.size());
                sp.num_tiles = num_tiles;
                [enc setComputePipelineState:pso_tok];
                [enc setBuffer:offs_buf offset:0 atIndex:0];
                [enc setBuffer:toks_buf offset:0 atIndex:1];
                [enc setBuffer:row_idx_buf offset:0 atIndex:2];
                [enc setBuffer:qg_buf offset:0 atIndex:3];
                [enc setBuffer:qh_buf offset:0 atIndex:4];
                [enc setBuffer:mult_buf offset:0 atIndex:5];
                [enc setBuffer:sm_buf offset:0 atIndex:6];
                [enc setBuffer:tok_hist_buf offset:0 atIndex:7];
                [enc setBytes:&sp length:sizeof(sp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(num_tiles, static_cast<NSUInteger>(active_set.size()), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
              }

              [enc endEncoding];
              [cmd commit];
              [cmd waitUntilCompleted];
              CheckCSCmd(cmd, "FitCatSetForestMetal(hist)");
            }
          }

          // Evaluate numerical splits directly from exact int64 unified-memory histograms.
          if (!active_num.empty()) {
            const auto* nh = reinterpret_cast<const uint32_t*>([num_hist_buf contents]);
            int64_t h_qg[257], h_qh[257], h_cnt[257];
            for (size_t fi = 0; fi < active_num.size(); ++fi) {
              const int32_t f = active_num[fi];
              const int32_t nb = num_bins_per_col[static_cast<size_t>(f)];
              if (nb < 1) continue;
              const uint32_t* base = nh + fi * 257 * 6;
              for (int32_t b = 0; b <= nb; ++b) {
                h_qg[b] = ReadU32PairAsI64(base + static_cast<size_t>(b) * 6 + 0);
                h_qh[b] = ReadU32PairAsI64(base + static_cast<size_t>(b) * 6 + 2);
                h_cnt[b] = ReadU32PairAsI64(base + static_cast<size_t>(b) * 6 + 4);
              }
              EvaluateNumHistogramBestSplit(f, nb, num_bin_edges[static_cast<size_t>(f)],
                                            h_qg, h_qh, h_cnt, qgh.inv_scale_g, qgh.inv_scale_h,
                                            ns->sum_g, ns->sum_h, ns->eff_count, ns->gain,
                                            cfg, &ns->best_split);
            }
          }

          // Rank candidate tokens for each active set feature, then run two-way min-rank GPU kernel.
          if (!active_set.empty()) {
            const auto* th = reinterpret_cast<const uint32_t*>([tok_hist_buf contents]);
            std::vector<std::vector<int32_t>> all_ordered_desc(active_set.size());
            std::vector<MetalCSSetMeta> ranked_meta;
            std::vector<size_t> ranked_orig_si;
            uint32_t rank_desc_cursor = 0;
            uint32_t rank_hist_cursor = 0;
            auto* rd_dst = reinterpret_cast<int32_t*>([rank_desc_buf contents]);

            std::vector<int64_t> tok_qg_v, tok_qh_v, tok_cnt_v;
            std::vector<int32_t> rank_desc_v;
            for (size_t si = 0; si < active_set.size(); ++si) {
              const int32_t sf = active_set[si];
              const int32_t V = vocab_sizes[static_cast<size_t>(sf)];
              tok_qg_v.resize(static_cast<size_t>(V));
              tok_qh_v.resize(static_cast<size_t>(V));
              tok_cnt_v.resize(static_cast<size_t>(V));
              const uint32_t* base = th + static_cast<size_t>(set_meta[si].hist_offset) * 6;
              for (int32_t v = 0; v < V; ++v) {
                tok_qg_v[static_cast<size_t>(v)] = ReadU32PairAsI64(base + static_cast<size_t>(v) * 6 + 0);
                tok_qh_v[static_cast<size_t>(v)] = ReadU32PairAsI64(base + static_cast<size_t>(v) * 6 + 2);
                tok_cnt_v[static_cast<size_t>(v)] = ReadU32PairAsI64(base + static_cast<size_t>(v) * 6 + 4);
              }
              const uint64_t tok_seed = tree_seed ^ (static_cast<uint64_t>(ns->node_id) << 20) ^
                                        static_cast<uint64_t>(sf * 1315423911U);
              const int32_t K = RankCandidateTokens(V, tok_qg_v.data(), tok_qh_v.data(), tok_cnt_v.data(),
                                                    qgh.inv_scale_g, qgh.inv_scale_h, ns->eff_count,
                                                    cfg, tok_seed, &all_ordered_desc[si], &rank_desc_v);
              if (K <= 0) continue;

              std::memcpy(rd_dst + rank_desc_cursor, rank_desc_v.data(), static_cast<size_t>(V) * sizeof(int32_t));
              MetalCSSetMeta rm = set_meta[si];
              rm.rank_offset = rank_desc_cursor;
              rm.hist_offset = rank_hist_cursor;
              rm.K = static_cast<uint32_t>(K);
              ranked_meta.push_back(rm);
              ranked_orig_si.push_back(si);
              rank_desc_cursor += static_cast<uint32_t>(V);
              rank_hist_cursor += static_cast<uint32_t>(K);
            }

            if (!ranked_meta.empty()) {
              std::memset([rank_hist_buf contents], 0,
                          static_cast<size_t>(rank_hist_cursor) * 12 * sizeof(uint32_t));
              @autoreleasepool {
                id<MTLBuffer> rm_buf = [dev newBufferWithBytes:ranked_meta.data()
                                                        length:ranked_meta.size() * sizeof(MetalCSSetMeta)
                                                       options:MTLResourceStorageModeShared];
                MetalCSSetHistParams sp{};
                sp.nrow = static_cast<uint32_t>(nrow);
                sp.beg = static_cast<uint32_t>(ns->begin);
                sp.count = static_cast<uint32_t>(ns->count);
                sp.num_active_set = static_cast<uint32_t>(ranked_meta.size());
                sp.num_tiles = num_tiles;

                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:pso_rank];
                [enc setBuffer:offs_buf offset:0 atIndex:0];
                [enc setBuffer:toks_buf offset:0 atIndex:1];
                [enc setBuffer:row_idx_buf offset:0 atIndex:2];
                [enc setBuffer:qg_buf offset:0 atIndex:3];
                [enc setBuffer:qh_buf offset:0 atIndex:4];
                [enc setBuffer:mult_buf offset:0 atIndex:5];
                [enc setBuffer:rm_buf offset:0 atIndex:6];
                [enc setBuffer:rank_desc_buf offset:0 atIndex:7];
                [enc setBuffer:rank_hist_buf offset:0 atIndex:8];
                [enc setBytes:&sp length:sizeof(sp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(num_tiles, static_cast<NSUInteger>(ranked_meta.size()), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                CheckCSCmd(cmd, "FitCatSetForestMetal(rank)");
              }

              const auto* rh = reinterpret_cast<const uint32_t*>([rank_hist_buf contents]);
              std::vector<int64_t> desc_qg, desc_qh, desc_cnt, asc_qg, asc_qh, asc_cnt;
              for (size_t ri = 0; ri < ranked_meta.size(); ++ri) {
                const auto& rm = ranked_meta[ri];
                const int32_t K = static_cast<int32_t>(rm.K);
                desc_qg.resize(static_cast<size_t>(K));
                desc_qh.resize(static_cast<size_t>(K));
                desc_cnt.resize(static_cast<size_t>(K));
                asc_qg.resize(static_cast<size_t>(K));
                asc_qh.resize(static_cast<size_t>(K));
                asc_cnt.resize(static_cast<size_t>(K));
                const uint32_t* db = rh + static_cast<size_t>(rm.hist_offset) * 12;
                const uint32_t* ab = db + static_cast<size_t>(K) * 6;
                for (int32_t k = 0; k < K; ++k) {
                  desc_qg[static_cast<size_t>(k)] = ReadU32PairAsI64(db + static_cast<size_t>(k) * 6 + 0);
                  desc_qh[static_cast<size_t>(k)] = ReadU32PairAsI64(db + static_cast<size_t>(k) * 6 + 2);
                  desc_cnt[static_cast<size_t>(k)] = ReadU32PairAsI64(db + static_cast<size_t>(k) * 6 + 4);
                  asc_qg[static_cast<size_t>(k)] = ReadU32PairAsI64(ab + static_cast<size_t>(k) * 6 + 0);
                  asc_qh[static_cast<size_t>(k)] = ReadU32PairAsI64(ab + static_cast<size_t>(k) * 6 + 2);
                  asc_cnt[static_cast<size_t>(k)] = ReadU32PairAsI64(ab + static_cast<size_t>(k) * 6 + 4);
                }
                EvaluateCatSetRankHistograms(
                    rm.sf, K, all_ordered_desc[ranked_orig_si[ri]],
                    desc_qg.data(), desc_qh.data(), desc_cnt.data(),
                    asc_qg.data(), asc_qh.data(), asc_cnt.data(),
                    qgh.inv_scale_g, qgh.inv_scale_h,
                    ns->sum_g, ns->sum_h, ns->eff_count, ns->gain,
                    cfg, &ns->best_split);
              }
            }
          }
        };

        eval_node(&open_leaves[0]);
        int32_t num_leaves = 1;

        while (num_leaves < cfg.max_leaves) {
          int best_idx = -1;
          SplitCandidate global_best;
          for (size_t i = 0; i < open_leaves.size(); ++i) {
            if (open_leaves[i].best_split.valid) {
              if (best_idx < 0 || IsBetterSplit(open_leaves[i].best_split, global_best)) {
                best_idx = static_cast<int>(i);
                global_best = open_leaves[i].best_split;
              }
            }
          }
          if (best_idx < 0) break;

          NodeState cur = std::move(open_leaves[static_cast<size_t>(best_idx)]);
          open_leaves.erase(open_leaves.begin() + best_idx);

          const int32_t beg = cur.begin;
          const int32_t end = cur.begin + cur.count;
          int32_t l_pos = 0;
          int32_t r_pos = cur.count;
          int64_t l_qg = 0, l_qh = 0, l_cnt = 0;
          int64_t r_qg = 0, r_qh = 0, r_cnt = 0;

          int32_t mask_off = 0, mask_wc = 0;
          if (cur.best_split.split_type == static_cast<uint8_t>(CatSetSplitType::kCatSet)) {
            AppendBitsetMask(cur.best_split.selected_tokens,
                             vocab_sizes[static_cast<size_t>(cur.best_split.feature_idx)],
                             &tree.mask_words, &mask_off, &mask_wc);
            const int64_t* offs = dedup_offsets[static_cast<size_t>(cur.best_split.feature_idx)].data();
            const int32_t* toks = dedup_tokens[static_cast<size_t>(cur.best_split.feature_idx)].data();
            const uint64_t* words = tree.mask_words.data() + mask_off;
            const int32_t max_tok = mask_wc * 64;
            for (int32_t p = beg; p < end; ++p) {
              const int32_t r = row_indices[static_cast<size_t>(p)];
              bool intersects = false;
              for (int64_t t = offs[r]; t < offs[r + 1]; ++t) {
                const int32_t tok = toks[t];
                if (tok >= 0 && tok < max_tok && ((words[tok >> 6] >> (tok & 63)) & 1ULL) != 0ULL) {
                  intersects = true;
                  break;
                }
              }
              if (!intersects) {
                row_indices_tmp[static_cast<size_t>(l_pos++)] = r;
                l_qg += qgh.qg[static_cast<size_t>(r)];
                l_qh += qgh.qh[static_cast<size_t>(r)];
                l_cnt += row_mult[static_cast<size_t>(r)];
              } else {
                row_indices_tmp[static_cast<size_t>(--r_pos)] = r;
                r_qg += qgh.qg[static_cast<size_t>(r)];
                r_qh += qgh.qh[static_cast<size_t>(r)];
                r_cnt += row_mult[static_cast<size_t>(r)];
              }
            }
          } else {
            const int32_t f = cur.best_split.feature_idx;
            const int32_t b_thr = cur.best_split.num_bin_threshold;
            const int32_t nb = num_bins_per_col[static_cast<size_t>(f)];
            const uint8_t* col_bins = num_binned_col_major.data() + static_cast<size_t>(f) * static_cast<size_t>(nrow);
            for (int32_t p = beg; p < end; ++p) {
              const int32_t r = row_indices[static_cast<size_t>(p)];
              const uint8_t b = col_bins[r];
              const bool go_left = (b == static_cast<uint8_t>(nb))
                                       ? (cur.best_split.default_left != 0u)
                                       : (static_cast<int32_t>(b) <= b_thr);
              if (go_left) {
                row_indices_tmp[static_cast<size_t>(l_pos++)] = r;
                l_qg += qgh.qg[static_cast<size_t>(r)];
                l_qh += qgh.qh[static_cast<size_t>(r)];
                l_cnt += row_mult[static_cast<size_t>(r)];
              } else {
                row_indices_tmp[static_cast<size_t>(--r_pos)] = r;
                r_qg += qgh.qg[static_cast<size_t>(r)];
                r_qh += qgh.qh[static_cast<size_t>(r)];
                r_cnt += row_mult[static_cast<size_t>(r)];
              }
            }
          }

          std::reverse(row_indices_tmp.begin() + l_pos, row_indices_tmp.begin() + cur.count);
          std::copy(row_indices_tmp.begin(), row_indices_tmp.begin() + cur.count,
                    row_indices.begin() + beg);

          const int32_t left_id = static_cast<int32_t>(tree.nodes.size());
          const int32_t right_id = left_id + 1;
          const double lg = static_cast<double>(l_qg) * qgh.inv_scale_g;
          const double lh = static_cast<double>(l_qh) * qgh.inv_scale_h;
          const double rg = static_cast<double>(r_qg) * qgh.inv_scale_g;
          const double rh = static_cast<double>(r_qh) * qgh.inv_scale_h;

          CatSetNode& parent_node = tree.nodes[static_cast<size_t>(cur.node_id)];
          parent_node.left_child = left_id;
          parent_node.right_child = right_id;
          parent_node.split_type = cur.best_split.split_type;
          parent_node.default_left = cur.best_split.default_left;
          parent_node.feature_idx = cur.best_split.feature_idx;
          parent_node.threshold = cur.best_split.threshold;
          parent_node.mask_word_offset = mask_off;
          parent_node.mask_word_count = mask_wc;
          parent_node.value = cur.best_split.gain;

          const int32_t imp_idx =
              (cur.best_split.split_type == static_cast<uint8_t>(CatSetSplitType::kNumerical))
                  ? cur.best_split.feature_idx
                  : (num_num + cur.best_split.feature_idx);
          model->feature_importances[static_cast<size_t>(imp_idx)] += cur.best_split.gain;

          CatSetNode l_node;
          l_node.split_type = static_cast<uint8_t>(CatSetSplitType::kLeaf);
          l_node.value = leaf_scale * LeafOutput(lg, lh, cfg.lambda_l1, cfg.lambda_l2);
          CatSetNode r_node;
          r_node.split_type = static_cast<uint8_t>(CatSetSplitType::kLeaf);
          r_node.value = leaf_scale * LeafOutput(rg, rh, cfg.lambda_l1, cfg.lambda_l2);
          tree.nodes.push_back(l_node);
          tree.nodes.push_back(r_node);
          ++num_leaves;

          NodeState l_st;
          l_st.node_id = left_id; l_st.begin = beg; l_st.count = l_pos; l_st.eff_count = l_cnt;
          l_st.depth = cur.depth + 1; l_st.sum_g = lg; l_st.sum_h = lh;
          l_st.gain = LeafGain(lg, lh, cfg.lambda_l1, cfg.lambda_l2);

          NodeState r_st;
          r_st.node_id = right_id; r_st.begin = beg + l_pos; r_st.count = cur.count - l_pos; r_st.eff_count = r_cnt;
          r_st.depth = cur.depth + 1; r_st.sum_g = rg; r_st.sum_h = rh;
          r_st.gain = LeafGain(rg, rh, cfg.lambda_l1, cfg.lambda_l2);

          if (num_leaves < cfg.max_leaves) {
            eval_node(&l_st);
            eval_node(&r_st);
          }
          open_leaves.push_back(std::move(l_st));
          open_leaves.push_back(std::move(r_st));
        }

        if (cfg.boosting_type == static_cast<int32_t>(CatSetBoostingType::kGBDT)) {
          OMP_INIT_EX();
          #pragma omp parallel for schedule(static) num_threads(n_threads)
          for (int64_t i = 0; i < nrow; ++i) {
            OMP_LOOP_EX_BEGIN();
            const float* num_row = (num_num > 0)
                                       ? (num_data + static_cast<size_t>(i) * static_cast<size_t>(num_num))
                                       : nullptr;
            const double delta = TraverseTreeSingleRow(tree, num_row, num_num, dedup_views.data(), i);
            raw_preds[static_cast<size_t>(i) * static_cast<size_t>(n_out) + static_cast<size_t>(cls)] += delta;
            OMP_LOOP_EX_END();
          }
          OMP_THROW_EX();
        }

        model->num_leaves_total += num_leaves;
        model->trees.push_back(std::move(tree));
      }
    }
  }

  // Normalize feature importances to sum to 1.0 (matching CPU and CUDA).
  double imp_sum = 0.0;
  for (double v : model->feature_importances) imp_sum += v;
  if (imp_sum > 0.0) {
    for (double& v : model->feature_importances) v /= imp_sum;
  }
}

void PredictCatSetForestMetal(const CatSetForestModel& model,
                              const float* num_data_row_major,
                              int64_t nrow,
                              const CatSetColumnView* set_columns,
                              int32_t raw_score,
                              double* out_preds) {
  if (nrow <= 0) return;
  const int32_t n_out = (model.config.objective == static_cast<int32_t>(CatSetObjective::kMulticlass))
                            ? model.config.num_class
                            : 1;
  if (n_out > 32) {
    // Fallback to CPU for >32 classes
    const int32_t num_num = model.num_num_features;
    for (int64_t i = 0; i < nrow; ++i) {
      double* dst = out_preds + static_cast<size_t>(i) * static_cast<size_t>(n_out);
      for (int32_t k = 0; k < n_out; ++k) {
        dst[k] = (k < static_cast<int32_t>(model.base_scores.size())) ? model.base_scores[static_cast<size_t>(k)] : 0.0;
      }
      const float* num_row = (num_num > 0)
                                 ? (num_data_row_major + static_cast<size_t>(i) * static_cast<size_t>(num_num))
                                 : nullptr;
      for (const auto& tree : model.trees) {
        dst[tree.class_idx] += TraverseTreeSingleRow(tree, num_row, num_num, set_columns, i);
      }
    }
    FinalizePredictionsInPlace(model, nrow, raw_score, out_preds);
    return;
  }

  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("PredictCatSetForestMetal: Metal device is not available.");
  }

  // Pack all trees and bitset masks.
  std::vector<MetalCSTreeMeta> tmeta(model.trees.size());
  std::vector<MetalCSPredNode> all_nodes;
  std::vector<uint64_t> all_masks;
  for (size_t ti = 0; ti < model.trees.size(); ++ti) {
    const auto& tr = model.trees[ti];
    tmeta[ti].node_offset = static_cast<uint32_t>(all_nodes.size());
    tmeta[ti].mask_offset = static_cast<uint32_t>(all_masks.size());
    tmeta[ti].class_idx = static_cast<uint32_t>(tr.class_idx);
    tmeta[ti].pad0 = 0u;
    for (const auto& cur : tr.nodes) {
      MetalCSPredNode out_node{};
      out_node.left_child = cur.left_child;
      out_node.right_child = cur.right_child;
      out_node.feature_idx = cur.feature_idx;
      out_node.mask_word_offset = cur.mask_word_offset;
      out_node.mask_word_count = cur.mask_word_count;
      out_node.split_type = static_cast<uint32_t>(cur.split_type);
      out_node.default_left = static_cast<uint32_t>(cur.default_left);
      // FloatThresholdBelow for exact float32 <= double threshold comparison.
      float tf = static_cast<float>(cur.threshold);
      if (std::isfinite(cur.threshold) && static_cast<double>(tf) > cur.threshold) {
        tf = std::nextafter(tf, -std::numeric_limits<float>::infinity());
      }
      out_node.threshold = tf;
      SplitDoubleToF2CS(cur.value, &out_node.val_hi, &out_node.val_lo);
      all_nodes.push_back(out_node);
    }
    all_masks.insert(all_masks.end(), tr.mask_words.begin(), tr.mask_words.end());
  }
  if (all_nodes.empty()) all_nodes.push_back(MetalCSPredNode{});
  if (all_masks.empty()) all_masks.push_back(0ULL);

  std::vector<float> base_f2(static_cast<size_t>(n_out) * 2, 0.0f);
  for (int32_t k = 0; k < n_out; ++k) {
    const double bs = (k < static_cast<int32_t>(model.base_scores.size())) ? model.base_scores[static_cast<size_t>(k)] : 0.0;
    SplitDoubleToF2CS(bs, &base_f2[2 * k], &base_f2[2 * k + 1]);
  }

  // Flatten CSR set columns for inference.
  const int32_t num_set = model.num_set_features;
  const int32_t num_num = model.num_num_features;
  std::vector<int64_t> flat_offs(static_cast<size_t>(std::max(1, num_set)) * static_cast<size_t>(nrow + 1), 0);
  std::vector<uint64_t> tok_bases(static_cast<size_t>(std::max(1, num_set)), 0);
  uint64_t total_nnz = 0;
  for (int32_t sf = 0; sf < num_set; ++sf) {
    tok_bases[static_cast<size_t>(sf)] = total_nnz;
    std::memcpy(flat_offs.data() + static_cast<size_t>(sf) * static_cast<size_t>(nrow + 1),
                set_columns[sf].offsets, static_cast<size_t>(nrow + 1) * sizeof(int64_t));
    total_nnz += static_cast<uint64_t>(set_columns[sf].offsets[nrow]);
  }
  std::vector<int32_t> flat_toks(static_cast<size_t>(std::max<uint64_t>(1, total_nnz)), 0);
  for (int32_t sf = 0; sf < num_set; ++sf) {
    const int64_t nnz = set_columns[sf].offsets[nrow];
    if (nnz > 0) {
      std::memcpy(flat_toks.data() + tok_bases[static_cast<size_t>(sf)],
                  set_columns[sf].tokens, static_cast<size_t>(nnz) * sizeof(int32_t));
    }
  }

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("catset_metal", kCatSetMetalShaderSource, "catset_predict_metal");

    float dummy_f = 0.0f;
    id<MTLBuffer> num_buf = (num_num > 0)
                                ? [dev newBufferWithBytes:num_data_row_major
                                                   length:static_cast<size_t>(nrow) * static_cast<size_t>(num_num) * sizeof(float)
                                                  options:MTLResourceStorageModeShared]
                                : [dev newBufferWithBytes:&dummy_f length:sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> offs_buf = [dev newBufferWithBytes:flat_offs.data()
                                              length:flat_offs.size() * sizeof(int64_t)
                                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> toks_buf = [dev newBufferWithBytes:flat_toks.data()
                                              length:flat_toks.size() * sizeof(int32_t)
                                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> bases_buf = [dev newBufferWithBytes:tok_bases.data()
                                               length:tok_bases.size() * sizeof(uint64_t)
                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> tmeta_buf = tmeta.empty()
                                  ? [dev newBufferWithLength:sizeof(MetalCSTreeMeta) options:MTLResourceStorageModeShared]
                                  : [dev newBufferWithBytes:tmeta.data()
                                                     length:tmeta.size() * sizeof(MetalCSTreeMeta)
                                                    options:MTLResourceStorageModeShared];
    id<MTLBuffer> nodes_buf = [dev newBufferWithBytes:all_nodes.data()
                                               length:all_nodes.size() * sizeof(MetalCSPredNode)
                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> masks_buf = [dev newBufferWithBytes:all_masks.data()
                                               length:all_masks.size() * sizeof(uint64_t)
                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> bs_buf = [dev newBufferWithBytes:base_f2.data()
                                            length:base_f2.size() * sizeof(float)
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> out_buf = [dev newBufferWithLength:static_cast<size_t>(nrow) * static_cast<size_t>(n_out) * 2 * sizeof(float)
                                             options:MTLResourceStorageModeShared];

    MetalCSPredParams pp{static_cast<uint32_t>(nrow), static_cast<uint32_t>(num_num),
                         static_cast<uint32_t>(num_set), static_cast<uint32_t>(model.trees.size()),
                         static_cast<uint32_t>(n_out), 0u, 0u, 0u};

    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:num_buf offset:0 atIndex:0];
    [enc setBuffer:offs_buf offset:0 atIndex:1];
    [enc setBuffer:toks_buf offset:0 atIndex:2];
    [enc setBuffer:bases_buf offset:0 atIndex:3];
    [enc setBuffer:tmeta_buf offset:0 atIndex:4];
    [enc setBuffer:nodes_buf offset:0 atIndex:5];
    [enc setBuffer:masks_buf offset:0 atIndex:6];
    [enc setBuffer:bs_buf offset:0 atIndex:7];
    [enc setBuffer:out_buf offset:0 atIndex:8];
    [enc setBytes:&pp length:sizeof(pp) atIndex:9];
    const NSUInteger num_tg = (static_cast<NSUInteger>(nrow) + 255u) / 256u;
    [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    CheckCSCmd(cmd, "PredictCatSetForestMetal");

    const auto* raw = reinterpret_cast<const float*>([out_buf contents]);
    const size_t total = static_cast<size_t>(nrow) * static_cast<size_t>(n_out);
    for (size_t i = 0; i < total; ++i) {
      out_preds[i] = static_cast<double>(raw[2 * i]) + static_cast<double>(raw[2 * i + 1]);
    }
  }

  FinalizePredictionsInPlace(model, nrow, raw_score, out_preds);
}

}  // namespace Falcata

#endif  // USE_METAL
