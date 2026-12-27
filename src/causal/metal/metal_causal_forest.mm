/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/causal_forest.h>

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
#include <memory>
#include <mutex>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../metal/metal_context.hpp"
#include "../causal_split_math.hpp"

namespace Falcata {

namespace {

constexpr uint32_t kDomainHalfSampleM = 0x43464853u;  // "CFHS"
constexpr uint32_t kDomainSubsampleM = 0x43465353u;   // "CFSS"
constexpr uint32_t kDomainHonestM = 0x4346484Eu;      // "CFHN"
constexpr uint32_t kDomainColSampleM = 0x43464353u;   // "CFCS"

struct alignas(16) MetalCFHistJob {
  uint32_t row_start;
  uint32_t row_end;
  int32_t feat;
  int32_t nbins;
};
static_assert(sizeof(MetalCFHistJob) == 16, "MetalCFHistJob must be 16 bytes");

struct alignas(16) MetalCFHistParams {
  uint32_t nrow;
  uint32_t num_jobs;
  uint32_t has_weight;
  uint32_t has_arm;
};
static_assert(sizeof(MetalCFHistParams) == 16, "MetalCFHistParams must be 16 bytes");

struct alignas(16) MetalCFPredNode {
  int32_t feature;
  int32_t left;
  int32_t right;
  uint32_t default_left;
  float threshold;
  float pad0;
  float pad1;
  float pad2;
};
static_assert(sizeof(MetalCFPredNode) == 32, "MetalCFPredNode must be 32 bytes");

struct alignas(16) MetalCFPredParams {
  uint32_t nrow;
  uint32_t ncol;
  uint32_t num_trees;
  uint32_t pad0;
};
static_assert(sizeof(MetalCFPredParams) == 16, "MetalCFPredParams must be 16 bytes");

static const char* const kCFMetalShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct MetalCFHistJob {
  uint row_start;
  uint row_end;
  int feat;
  int nbins;
};

struct MetalCFHistParams {
  uint nrow;
  uint num_jobs;
  uint has_weight;
  uint has_arm;
};

struct MetalCFPredNode {
  int feature;
  int left;
  int right;
  uint default_left;
  float threshold;
  float pad0;
  float pad1;
  float pad2;
};

struct MetalCFPredParams {
  uint nrow;
  uint ncol;
  uint num_trees;
  uint pad0;
};

inline void tg_atomic_add_f32(threadgroup atomic_uint* addr, float val) {
  if (val == 0.0f) return;
  uint expected = atomic_load_explicit(addr, memory_order_relaxed);
  while (!atomic_compare_exchange_weak_explicit(
             addr, &expected, as_type<uint>(as_type<float>(expected) + val),
             memory_order_relaxed, memory_order_relaxed)) {}
}

// 1 threadgroup (256 threads) per (node, feature) job.
// Builds exact 256-bin 6-stat histograms [s1, sw, sy, sww, swy, st] in threadgroup SRAM.
kernel void cf_build_hist_metal(
    device const uchar* binned_cols [[buffer(0)]],
    device const float* y_centered [[buffer(1)]],
    device const float* w_centered [[buffer(2)]],
    device const float* sample_weight [[buffer(3)]],
    device const uchar* arm [[buffer(4)]],
    device const int* struct_rows [[buffer(5)]],
    device const MetalCFHistJob* jobs [[buffer(6)]],
    device float* hist_out [[buffer(7)]],
    constant MetalCFHistParams& p [[buffer(8)]],
    uint job_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  if (job_id >= p.num_jobs) return;
  MetalCFHistJob jb = jobs[job_id];

  threadgroup atomic_uint tg_s1[256];
  threadgroup atomic_uint tg_sw[256];
  threadgroup atomic_uint tg_sy[256];
  threadgroup atomic_uint tg_sww[256];
  threadgroup atomic_uint tg_swy[256];
  threadgroup atomic_uint tg_st[256];

  atomic_store_explicit(&tg_s1[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&tg_sw[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&tg_sy[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&tg_sww[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&tg_swy[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&tg_st[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const uchar* col = binned_cols + ulong(jb.feat) * ulong(p.nrow);
  for (uint idx = jb.row_start + tid; idx < jb.row_end; idx += 256u) {
    int r = struct_rows[idx];
    uint b = uint(col[r]);
    float wi = (p.has_weight != 0u) ? sample_weight[r] : 1.0f;
    float W = w_centered[r];
    float Y = y_centered[r];
    float A = (p.has_arm != 0u) ? float(arm[r]) : 0.0f;
    tg_atomic_add_f32(&tg_s1[b], wi);
    tg_atomic_add_f32(&tg_sw[b], wi * W);
    tg_atomic_add_f32(&tg_sy[b], wi * Y);
    tg_atomic_add_f32(&tg_sww[b], wi * W * W);
    tg_atomic_add_f32(&tg_swy[b], wi * W * Y);
    if (p.has_arm != 0u && A != 0.0f) {
      tg_atomic_add_f32(&tg_st[b], wi * A);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong out_base = (ulong(job_id) * 256ul + ulong(tid)) * 6ul;
  hist_out[out_base + 0ul] = as_type<float>(atomic_load_explicit(&tg_s1[tid], memory_order_relaxed));
  hist_out[out_base + 1ul] = as_type<float>(atomic_load_explicit(&tg_sw[tid], memory_order_relaxed));
  hist_out[out_base + 2ul] = as_type<float>(atomic_load_explicit(&tg_sy[tid], memory_order_relaxed));
  hist_out[out_base + 3ul] = as_type<float>(atomic_load_explicit(&tg_sww[tid], memory_order_relaxed));
  hist_out[out_base + 4ul] = as_type<float>(atomic_load_explicit(&tg_swy[tid], memory_order_relaxed));
  hist_out[out_base + 5ul] = as_type<float>(atomic_load_explicit(&tg_st[tid], memory_order_relaxed));
}

// 2D kernel: one thread per (tree, row) computes global leaf node index.
kernel void cf_traverse_leaf_idx_metal(
    device const float* data [[buffer(0)]],
    device const int* tree_offsets [[buffer(1)]],
    device const MetalCFPredNode* nodes [[buffer(2)]],
    device uint* out_leaf_idx [[buffer(3)]],
    constant MetalCFPredParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint t = gid.x;
  uint r = gid.y;
  if (t >= p.num_trees || r >= p.nrow) return;
  device const float* row = data + ulong(r) * ulong(p.ncol);
  int off = tree_offsets[t];
  int u = 0;
  while (true) {
    MetalCFPredNode node = nodes[off + u];
    if (node.feature < 0) break;
    float xv = row[node.feature];
    bool go_left = isnan(xv) ? (node.default_left != 0u) : (xv <= node.threshold);
    u = go_left ? node.left : node.right;
  }
  out_leaf_idx[ulong(r) * ulong(p.num_trees) + ulong(t)] = uint(off + u);
}
)MSL";

inline void CheckCFCmd(id<MTLCommandBuffer> cmd, const char* ctx) {
  if (cmd.status != MTLCommandBufferStatusCompleted) {
    const char* err_msg = (cmd.error != nil && cmd.error.localizedDescription != nil)
                              ? [cmd.error.localizedDescription UTF8String]
                              : "unknown Metal execution error";
    Log::Fatal("%s: Metal command buffer failed: %s", ctx, err_msg);
  }
}

}  // namespace

struct MetalDeviceCausalForest {
  id<MTLBuffer> tree_offsets_buf = nil;
  id<MTLBuffer> nodes_buf = nil;
};

void MetalDeviceCausalForestDeleter::operator()(MetalDeviceCausalForest* ptr) const noexcept {
  delete ptr;
}

void UploadCausalForestMetal(const CausalForestModel& model) {
  std::lock_guard<std::mutex> lock(model.sync_mutex);
  if (model.metal_forest != nullptr) return;
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("CausalForest Metal backend requested, but no Metal GPU device is available.");
  }
  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    auto mf = std::unique_ptr<MetalDeviceCausalForest, MetalDeviceCausalForestDeleter>(
        new MetalDeviceCausalForest());
    const size_t n_nodes = model.node_feature.size();
    mf->tree_offsets_buf = [dev newBufferWithBytes:model.tree_node_offsets.data()
                                            length:model.tree_node_offsets.size() * sizeof(int32_t)
                                           options:MTLResourceStorageModeShared];
    mf->nodes_buf = [dev newBufferWithLength:std::max<size_t>(1, n_nodes) * sizeof(MetalCFPredNode)
                                     options:MTLResourceStorageModeShared];
    auto* dst = reinterpret_cast<MetalCFPredNode*>([mf->nodes_buf contents]);
    for (size_t i = 0; i < n_nodes; ++i) {
      dst[i].feature = model.node_feature[i];
      dst[i].left = model.node_left[i];
      dst[i].right = model.node_right[i];
      dst[i].default_left = static_cast<uint32_t>(model.node_default_left[i]);
      dst[i].threshold = model.node_threshold[i];
      dst[i].pad0 = 0.0f;
      dst[i].pad1 = 0.0f;
      dst[i].pad2 = 0.0f;
    }
    model.metal_forest = std::move(mf);
  }
}

void FitCausalForestMetal(const CausalBinnedData& binned,
                          const double* y_centered,
                          const double* w_centered,
                          const double* sample_weight,
                          const uint8_t* arm,
                          const CausalForestConfig& cfg,
                          bool is_binary_raw,
                          bool has_binary_arm,
                          double var_w_tol,
                          CausalForestModel* model) {
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("FitCausalForestMetal: Metal device is not available.");
  }

  const int32_t T = cfg.num_trees;
  const int32_t nrow = binned.nrow;
  const int32_t ncol = binned.ncol;
  const int32_t eff_max_leaves = cfg.max_leaves;
  const int32_t nthreads = (cfg.num_threads > 0) ? cfg.num_threads : std::max(1, OMP_NUM_THREADS());
  (void)nthreads;

  const uint32_t key_lo = static_cast<uint32_t>(cfg.seed & 0xffffffffULL);
  const uint32_t key_hi = static_cast<uint32_t>(cfg.seed >> 32);
  const bool use_half_sample =
      (cfg.ci_group_size >= 2 && static_cast<int64_t>(T) >= 2LL * static_cast<int64_t>(cfg.ci_group_size));
  const double eff_sub_prob = use_half_sample
                                  ? std::min(1.0, 2.0 * cfg.subsample_fraction)
                                  : cfg.subsample_fraction;
  const uint64_t sub_thresh = (eff_sub_prob >= 1.0)
                                  ? (1ULL << 32)
                                  : static_cast<uint64_t>(eff_sub_prob * 4294967296.0);
  const uint64_t est_thresh = static_cast<uint64_t>(cfg.honest_fraction * 4294967296.0);
  const int32_t mtry = std::max<int32_t>(
      1, std::min<int32_t>(ncol, static_cast<int32_t>(std::lround(cfg.colsample_fraction * ncol))));

  struct TreeBuild {
    std::vector<int32_t> struct_rows;
    std::vector<int32_t> est_rows;
    std::vector<int32_t> tmp_rows;
    std::vector<int32_t> feature;
    std::vector<int32_t> left;
    std::vector<int32_t> right;
    std::vector<int32_t> parent;
    std::vector<int32_t> split_bin;
    std::vector<float> threshold;
    std::vector<uint8_t> default_left;
    std::vector<double> leaf_tau;
    std::vector<double> leaf_mean_w;
    std::vector<double> leaf_mean_y;
    std::vector<double> leaf_mean_ww;
    std::vector<double> leaf_mean_wy;
    std::vector<double> leaf_weight;
    std::vector<double> feat_imp;
    std::vector<CausalMath::BinStats> node_struct_stats;
    std::vector<int32_t> node_start;
    std::vector<int32_t> node_end;
    std::vector<int32_t> active_nodes;
    std::vector<int32_t> feat_pool;
    uint32_t col_step = 0u;
    int32_t num_leaves = 1;

    int32_t PushLeaf(int32_t par) {
      const int32_t id = static_cast<int32_t>(feature.size());
      feature.push_back(-1);
      left.push_back(-1);
      right.push_back(-1);
      parent.push_back(par);
      split_bin.push_back(-1);
      threshold.push_back(0.0f);
      default_left.push_back(1u);
      return id;
    }
  };

  std::vector<TreeBuild> trees(static_cast<size_t>(T));
  {
    OMP_INIT_EX();
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int32_t t = 0; t < T; ++t) {
      OMP_LOOP_EX_BEGIN();
      auto& tb = trees[static_cast<size_t>(t)];
      tb.struct_rows.reserve(static_cast<size_t>(nrow));
      if (cfg.honest != 0) tb.est_rows.reserve(static_cast<size_t>(nrow));
      const uint32_t group_id = use_half_sample ? static_cast<uint32_t>(t / cfg.ci_group_size) : 0u;

      CausalMath::BinStats root_stats;
      for (int32_t r = 0; r < nrow; ++r) {
        const double wi = (sample_weight != nullptr) ? sample_weight[r] : 1.0;
        if (!(wi > 0.0)) continue;
        if (use_half_sample) {
          const uint32_t hh = CausalMath::CFPhiloxU32(key_lo, key_hi, group_id,
                                                      static_cast<uint32_t>(r), 0u, kDomainHalfSampleM);
          if ((hh & 1u) != 0u) continue;
        }
        if (sub_thresh < (1ULL << 32)) {
          const uint32_t hs = CausalMath::CFPhiloxU32(key_lo, key_hi, static_cast<uint32_t>(t),
                                                      static_cast<uint32_t>(r), 0u, kDomainSubsampleM);
          if (static_cast<uint64_t>(hs) >= sub_thresh) continue;
        }
        if (cfg.honest != 0) {
          const uint32_t he = CausalMath::CFPhiloxU32(key_lo, key_hi, static_cast<uint32_t>(t),
                                                      static_cast<uint32_t>(r), 0u, kDomainHonestM);
          if (static_cast<uint64_t>(he) < est_thresh) {
            tb.est_rows.push_back(r);
            continue;
          }
        }
        tb.struct_rows.push_back(r);
        const double W = w_centered[r];
        const double Y = y_centered[r];
        const double A = (arm != nullptr) ? static_cast<double>(arm[r]) : 0.0;
        root_stats.s1 += wi;
        root_stats.sw += wi * W;
        root_stats.sy += wi * Y;
        root_stats.sww += wi * W * W;
        root_stats.swy += wi * W * Y;
        root_stats.st += wi * A;
      }

      tb.tmp_rows.resize(tb.struct_rows.size());
      tb.feat_imp.assign(static_cast<size_t>(ncol), 0.0);
      tb.feat_pool.resize(static_cast<size_t>(ncol));
      std::iota(tb.feat_pool.begin(), tb.feat_pool.end(), 0);
      tb.PushLeaf(-1);
      tb.node_struct_stats.push_back(root_stats);
      tb.node_start.push_back(0);
      tb.node_end.push_back(static_cast<int32_t>(tb.struct_rows.size()));
      tb.active_nodes = {0};
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    id<MTLComputePipelineState> pso_hist = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("causal_forest", kCFMetalShaderSource, "cf_build_hist_metal");

    std::vector<float> y_f32(static_cast<size_t>(nrow));
    std::vector<float> w_f32(static_cast<size_t>(nrow));
    std::vector<float> sw_f32(static_cast<size_t>(nrow), 1.0f);
    for (int32_t r = 0; r < nrow; ++r) {
      y_f32[static_cast<size_t>(r)] = static_cast<float>(y_centered[r]);
      w_f32[static_cast<size_t>(r)] = static_cast<float>(w_centered[r]);
      if (sample_weight != nullptr) sw_f32[static_cast<size_t>(r)] = static_cast<float>(sample_weight[r]);
    }
    uint8_t dummy_arm = 0u;

    id<MTLBuffer> bins_buf = [dev newBufferWithBytes:binned.binned_cols.data()
                                              length:std::max<size_t>(1, binned.binned_cols.size())
                                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> y_buf = [dev newBufferWithBytes:y_f32.data()
                                           length:static_cast<size_t>(nrow) * sizeof(float)
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> w_buf = [dev newBufferWithBytes:w_f32.data()
                                           length:static_cast<size_t>(nrow) * sizeof(float)
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> sw_buf = [dev newBufferWithBytes:sw_f32.data()
                                            length:static_cast<size_t>(nrow) * sizeof(float)
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> arm_buf = (arm != nullptr)
                                ? [dev newBufferWithBytes:arm
                                                   length:static_cast<size_t>(nrow)
                                                  options:MTLResourceStorageModeShared]
                                : [dev newBufferWithBytes:&dummy_arm
                                                   length:1
                                                  options:MTLResourceStorageModeShared];

    struct NodeJobRange {
      int32_t tree_id;
      int32_t node_id;
      CausalMath::ParentSplitInfo pinfo;
      uint32_t job_begin;
      uint32_t job_end;
    };
    struct SplitProposal {
      int32_t node_id = -1;
      int32_t best_feat = -1;
      int32_t best_bin = -1;
      uint8_t best_def_left = 1u;
      double best_gain = -1.0;
      CausalMath::BinStats left_stats;
      CausalMath::BinStats right_stats;
    };

    const size_t max_hist_jobs_per_chunk = std::max<size_t>(
        1, std::min<size_t>(16384, (ctx.MaxBufferLength() / 4) / (256 * 6 * sizeof(float))));

    for (int32_t depth = 0; depth < cfg.max_depth; ++depth) {
      std::vector<int32_t> flat_rows;
      std::vector<MetalCFHistJob> jobs;
      std::vector<NodeJobRange> node_ranges;

      for (int32_t t = 0; t < T; ++t) {
        auto& tb = trees[static_cast<size_t>(t)];
        if (tb.active_nodes.empty() || tb.num_leaves >= eff_max_leaves) continue;
        for (int32_t node_id : tb.active_nodes) {
          const CausalMath::ParentSplitInfo pinfo = CausalMath::PrepareParent(
              tb.node_struct_stats[static_cast<size_t>(node_id)],
              cfg.criterion, has_binary_arm, var_w_tol,
              static_cast<double>(cfg.min_samples_leaf),
              static_cast<double>(cfg.min_treatment_leaf));
          if (!pinfo.splittable) continue;

          for (int32_t k = 0; k < mtry; ++k) {
            const uint32_t j = k + CausalMath::CFPhiloxBounded(
                                       key_lo, key_hi, static_cast<uint32_t>(t),
                                       &tb.col_step, kDomainColSampleM, static_cast<uint32_t>(ncol - k));
            std::swap(tb.feat_pool[static_cast<size_t>(k)], tb.feat_pool[static_cast<size_t>(j)]);
          }

          const int32_t rb = tb.node_start[static_cast<size_t>(node_id)];
          const int32_t re = tb.node_end[static_cast<size_t>(node_id)];
          if (flat_rows.size() + static_cast<size_t>(re - rb) >
              static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            Log::Fatal("FitCausalForestMetal: active row batch exceeds uint32 capacity.");
          }
          const uint32_t base_r = static_cast<uint32_t>(flat_rows.size());
          flat_rows.insert(flat_rows.end(), tb.struct_rows.begin() + rb, tb.struct_rows.begin() + re);
          const uint32_t end_r = static_cast<uint32_t>(flat_rows.size());

          const uint32_t jb = static_cast<uint32_t>(jobs.size());
          for (int32_t fi = 0; fi < mtry; ++fi) {
            const int32_t f = tb.feat_pool[static_cast<size_t>(fi)];
            jobs.push_back({base_r, end_r, f, binned.feat_bin_counts[static_cast<size_t>(f)]});
          }
          node_ranges.push_back({t, node_id, pinfo, jb, static_cast<uint32_t>(jobs.size())});
        }
      }

      if (jobs.empty()) break;

      // Dispatch histogram builds in chunks respecting device maxBufferLength.
      const size_t total_jobs = jobs.size();
      std::vector<std::vector<SplitProposal>> tree_proposals(static_cast<size_t>(T));
      std::vector<SplitProposal> range_best(node_ranges.size());

      id<MTLBuffer> rows_buf = [dev newBufferWithBytes:flat_rows.data()
                                                length:std::max<size_t>(4, flat_rows.size() * sizeof(int32_t))
                                               options:MTLResourceStorageModeShared];
      if (rows_buf == nil) {
        Log::Fatal("FitCausalForestMetal: failed to allocate Metal rows buffer.");
      }

      for (size_t j_off = 0; j_off < total_jobs; ) {
        // Align chunk boundary to complete node_ranges so each node is scored cleanly.
        size_t j_lim = std::min<size_t>(total_jobs, j_off + max_hist_jobs_per_chunk);
        size_t r_begin = 0;
        while (r_begin < node_ranges.size() && node_ranges[r_begin].job_end <= j_off) ++r_begin;
        size_t r_end = r_begin;
        while (r_end < node_ranges.size() && node_ranges[r_end].job_end <= j_lim) ++r_end;
        if (r_end == r_begin) {
          // Single node has > max_hist_jobs_per_chunk features; include it whole.
          r_end = r_begin + 1;
        }
        const size_t chunk_j_begin = node_ranges[r_begin].job_begin;
        const size_t chunk_j_end = node_ranges[r_end - 1].job_end;
        const size_t chunk_jobs = chunk_j_end - chunk_j_begin;

        @autoreleasepool {
          id<MTLBuffer> jobs_buf = [dev newBufferWithBytes:jobs.data() + chunk_j_begin
                                                    length:chunk_jobs * sizeof(MetalCFHistJob)
                                                   options:MTLResourceStorageModeShared];
          const size_t hist_bytes = chunk_jobs * 256 * 6 * sizeof(float);
          id<MTLBuffer> hist_buf = [dev newBufferWithLength:hist_bytes
                                                    options:MTLResourceStorageModeShared];

          MetalCFHistParams hp{static_cast<uint32_t>(nrow), static_cast<uint32_t>(chunk_jobs),
                               sample_weight != nullptr ? 1u : 0u, arm != nullptr ? 1u : 0u};

          id<MTLCommandBuffer> cmd = [queue commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
          [enc setComputePipelineState:pso_hist];
          [enc setBuffer:bins_buf offset:0 atIndex:0];
          [enc setBuffer:y_buf offset:0 atIndex:1];
          [enc setBuffer:w_buf offset:0 atIndex:2];
          [enc setBuffer:sw_buf offset:0 atIndex:3];
          [enc setBuffer:arm_buf offset:0 atIndex:4];
          [enc setBuffer:rows_buf offset:0 atIndex:5];
          [enc setBuffer:jobs_buf offset:0 atIndex:6];
          [enc setBuffer:hist_buf offset:0 atIndex:7];
          [enc setBytes:&hp length:sizeof(hp) atIndex:8];
          [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(chunk_jobs), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          [enc endEncoding];
          [cmd commit];
          [cmd waitUntilCompleted];
          CheckCFCmd(cmd, "FitCausalForestMetal");

          const auto* hist_f = reinterpret_cast<const float*>([hist_buf contents]);

          // Score all candidate splits in exact double precision from unified memory histograms.
          OMP_INIT_EX();
          #pragma omp parallel for schedule(dynamic, 4) num_threads(nthreads)
          for (size_t ri = r_begin; ri < r_end; ++ri) {
            OMP_LOOP_EX_BEGIN();
            const auto& nr = node_ranges[ri];
            SplitProposal best;
            best.node_id = nr.node_id;

            for (uint32_t j = nr.job_begin; j < nr.job_end; ++j) {
              const auto& jb = jobs[j];
              const int32_t f = jb.feat;
              const int32_t n_bins = jb.nbins;
              const float* hbase = hist_f + static_cast<size_t>(j - chunk_j_begin) * 256 * 6;

              auto load_bin = [&](int32_t b) -> CausalMath::BinStats {
                const float* p = hbase + static_cast<size_t>(b) * 6;
                CausalMath::BinStats s;
                s.s1 = static_cast<double>(p[0]);
                s.sw = static_cast<double>(p[1]);
                s.sy = static_cast<double>(p[2]);
                s.sww = static_cast<double>(p[3]);
                s.swy = static_cast<double>(p[4]);
                s.st = static_cast<double>(p[5]);
                return s;
              };

              const CausalMath::BinStats miss_st = load_bin(kCausalMissingBin);
              CausalMath::BinStats prefix;
              for (int32_t b = 0; b < n_bins - 1; ++b) {
                prefix.Add(load_bin(b));
                const double g0 = CausalMath::ScoreSplit(
                    nr.pinfo, prefix, cfg.criterion, has_binary_arm, var_w_tol,
                    static_cast<double>(cfg.min_samples_leaf),
                    static_cast<double>(cfg.min_treatment_leaf),
                    cfg.alpha_imbalance, cfg.stabilize_splits != 0, cfg.normalization_penalty != 0);
                if (g0 > best.best_gain || (g0 > 0.0 && g0 == best.best_gain && f < best.best_feat)) {
                  best.best_gain = g0;
                  best.best_feat = f;
                  best.best_bin = b;
                  best.best_def_left = 0u;
                  best.left_stats = prefix;
                  best.right_stats = nr.pinfo.total.Sub(prefix);
                }
                if (miss_st.s1 > 0.0) {
                  CausalMath::BinStats lm = prefix;
                  lm.Add(miss_st);
                  const double g1 = CausalMath::ScoreSplit(
                      nr.pinfo, lm, cfg.criterion, has_binary_arm, var_w_tol,
                      static_cast<double>(cfg.min_samples_leaf),
                      static_cast<double>(cfg.min_treatment_leaf),
                      cfg.alpha_imbalance, cfg.stabilize_splits != 0, cfg.normalization_penalty != 0);
                  if (g1 > best.best_gain || (g1 > 0.0 && g1 == best.best_gain && f < best.best_feat)) {
                    best.best_gain = g1;
                    best.best_feat = f;
                    best.best_bin = b;
                    best.best_def_left = 1u;
                    best.left_stats = lm;
                    best.right_stats = nr.pinfo.total.Sub(lm);
                  }
                }
              }
              if (miss_st.s1 > 0.0) {
                const CausalMath::BinStats finite_all = nr.pinfo.total.Sub(miss_st);
                const double gm = CausalMath::ScoreSplit(
                    nr.pinfo, finite_all, cfg.criterion, has_binary_arm, var_w_tol,
                    static_cast<double>(cfg.min_samples_leaf),
                    static_cast<double>(cfg.min_treatment_leaf),
                    cfg.alpha_imbalance, cfg.stabilize_splits != 0, cfg.normalization_penalty != 0);
                if (gm > best.best_gain || (gm > 0.0 && gm == best.best_gain && f < best.best_feat)) {
                  best.best_gain = gm;
                  best.best_feat = f;
                  best.best_bin = n_bins - 1;
                  best.best_def_left = 0u;
                  best.left_stats = finite_all;
                  best.right_stats = miss_st;
                }
              }
            }
            range_best[ri] = best;
            OMP_LOOP_EX_END();
          }
          OMP_THROW_EX();
        }
        j_off = chunk_j_end;
      }

      for (size_t ri = 0; ri < node_ranges.size(); ++ri) {
        if (range_best[ri].best_feat >= 0 && range_best[ri].best_gain > 0.0) {
          tree_proposals[static_cast<size_t>(node_ranges[ri].tree_id)].push_back(range_best[ri]);
        }
      }

      // Apply splits and partition rows per tree in parallel.
      OMP_INIT_EX();
      #pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
      for (int32_t t = 0; t < T; ++t) {
        OMP_LOOP_EX_BEGIN();
        auto& tb = trees[static_cast<size_t>(t)];
        auto& proposals = tree_proposals[static_cast<size_t>(t)];
        if (proposals.empty()) {
          tb.active_nodes.clear();
          continue;
        }
        const int32_t budget = eff_max_leaves - tb.num_leaves;
        if (static_cast<int32_t>(proposals.size()) > budget) {
          std::stable_sort(proposals.begin(), proposals.end(),
                           [](const SplitProposal& a, const SplitProposal& b) {
                             if (a.best_gain != b.best_gain) return a.best_gain > b.best_gain;
                             return a.node_id < b.node_id;
                           });
          proposals.resize(static_cast<size_t>(budget));
        }

        std::vector<int32_t> next_active;
        next_active.reserve(proposals.size() * 2u);
        for (const auto& prop : proposals) {
          const int32_t u = prop.node_id;
          const int32_t f = prop.best_feat;
          const int32_t b = prop.best_bin;
          const uint8_t def_l = prop.best_def_left;
          const int32_t n_bins = binned.feat_bin_counts[static_cast<size_t>(f)];
          const int64_t edge_off = binned.feat_edge_offsets[static_cast<size_t>(f)];
          const float thr = (b < n_bins - 1) ? binned.feat_bin_edges[static_cast<size_t>(edge_off + b)]
                                             : std::numeric_limits<float>::max();

          const int32_t lc = tb.PushLeaf(u);
          const int32_t rc = tb.PushLeaf(u);
          tb.feature[static_cast<size_t>(u)] = f;
          tb.left[static_cast<size_t>(u)] = lc;
          tb.right[static_cast<size_t>(u)] = rc;
          tb.split_bin[static_cast<size_t>(u)] = b;
          tb.threshold[static_cast<size_t>(u)] = thr;
          tb.default_left[static_cast<size_t>(u)] = def_l;
          tb.feat_imp[static_cast<size_t>(f)] += prop.best_gain;

          const int32_t rb = tb.node_start[static_cast<size_t>(u)];
          const int32_t re = tb.node_end[static_cast<size_t>(u)];
          const uint8_t* col_bins = binned.binned_cols.data() + static_cast<size_t>(f) * static_cast<size_t>(nrow);
          int32_t l_pos = rb;
          int32_t r_pos = re;
          for (int32_t idx = rb; idx < re; ++idx) {
            const int32_t r = tb.struct_rows[static_cast<size_t>(idx)];
            const uint8_t bin = col_bins[static_cast<size_t>(r)];
            const bool go_left = (bin == kCausalMissingBin) ? (def_l != 0u) : (static_cast<int32_t>(bin) <= b);
            if (go_left) tb.tmp_rows[static_cast<size_t>(l_pos++)] = r;
            else tb.tmp_rows[static_cast<size_t>(--r_pos)] = r;
          }
          std::memcpy(tb.struct_rows.data() + rb, tb.tmp_rows.data() + rb,
                      static_cast<size_t>(re - rb) * sizeof(int32_t));

          tb.node_struct_stats.push_back(prop.left_stats);
          tb.node_struct_stats.push_back(prop.right_stats);
          tb.node_start.push_back(rb);
          tb.node_end.push_back(l_pos);
          tb.node_start.push_back(l_pos);
          tb.node_end.push_back(re);

          next_active.push_back(lc);
          next_active.push_back(rc);
          ++tb.num_leaves;
        }
        tb.active_nodes = std::move(next_active);
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    }
  }

  // Honest / in-sample leaf finalization per tree in parallel.
  OMP_INIT_EX();
  #pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
  for (int32_t t = 0; t < T; ++t) {
    OMP_LOOP_EX_BEGIN();
    auto& tb = trees[static_cast<size_t>(t)];
    if (cfg.honest != 0) {
      if (!tb.est_rows.empty()) {
        std::vector<CausalMath::BinStats> est_stats(tb.feature.size());
        for (int32_t r : tb.est_rows) {
          int32_t u = 0;
          while (tb.feature[static_cast<size_t>(u)] >= 0) {
            const int32_t f = tb.feature[static_cast<size_t>(u)];
            const uint8_t bin = binned.binned_cols[static_cast<size_t>(f) * static_cast<size_t>(nrow) +
                                                   static_cast<size_t>(r)];
            const bool go_left = (bin == kCausalMissingBin)
                                     ? (tb.default_left[static_cast<size_t>(u)] != 0u)
                                     : (static_cast<int32_t>(bin) <= tb.split_bin[static_cast<size_t>(u)]);
            u = go_left ? tb.left[static_cast<size_t>(u)] : tb.right[static_cast<size_t>(u)];
          }
          const double wi = (sample_weight != nullptr) ? sample_weight[r] : 1.0;
          const double W = w_centered[r];
          const double Y = y_centered[r];
          const double A = (arm != nullptr) ? static_cast<double>(arm[r]) : 0.0;
          auto& st = est_stats[static_cast<size_t>(u)];
          st.s1 += wi;
          st.sw += wi * W;
          st.sy += wi * Y;
          st.sww += wi * W * W;
          st.swy += wi * W * Y;
          st.st += wi * A;
        }
        CausalMath::FinalizeCausalTreeLeaves(
            est_stats.data(), is_binary_raw, has_binary_arm, var_w_tol,
            tb.feature, tb.left, tb.right, tb.parent,
            &tb.leaf_tau, &tb.leaf_mean_w, &tb.leaf_mean_y,
            &tb.leaf_mean_ww, &tb.leaf_mean_wy, &tb.leaf_weight);
      } else {
        CausalMath::FinalizeCausalTreeLeaves(
            nullptr, is_binary_raw, has_binary_arm, var_w_tol,
            tb.feature, tb.left, tb.right, tb.parent,
            &tb.leaf_tau, &tb.leaf_mean_w, &tb.leaf_mean_y,
            &tb.leaf_mean_ww, &tb.leaf_mean_wy, &tb.leaf_weight);
      }
    } else {
      CausalMath::FinalizeCausalTreeLeaves(
          tb.node_struct_stats.data(), is_binary_raw, has_binary_arm, var_w_tol,
          tb.feature, tb.left, tb.right, tb.parent,
          &tb.leaf_tau, &tb.leaf_mean_w, &tb.leaf_mean_y,
          &tb.leaf_mean_ww, &tb.leaf_mean_wy, &tb.leaf_weight);
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();

  // Pack CSR forest arrays into CausalForestModel.
  model->tree_node_offsets.resize(static_cast<size_t>(T) + 1u);
  int64_t total_nodes_i64 = 0;
  for (int32_t t = 0; t < T; ++t) {
    model->tree_node_offsets[static_cast<size_t>(t)] = static_cast<int32_t>(total_nodes_i64);
    total_nodes_i64 += static_cast<int64_t>(trees[static_cast<size_t>(t)].feature.size());
    if (total_nodes_i64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      Log::Fatal("FitCausalForestMetal: total node count exceeds INT32_MAX.");
    }
  }
  const size_t total_nodes = static_cast<size_t>(total_nodes_i64);
  model->tree_node_offsets[static_cast<size_t>(T)] = static_cast<int32_t>(total_nodes_i64);

  model->node_feature.resize(total_nodes);
  model->node_left.resize(total_nodes);
  model->node_right.resize(total_nodes);
  model->node_threshold.resize(total_nodes);
  model->node_default_left.resize(total_nodes);
  model->node_leaf_tau.resize(total_nodes);
  model->node_leaf_mean_w.resize(total_nodes);
  model->node_leaf_mean_y.resize(total_nodes);
  model->node_leaf_mean_ww.resize(total_nodes);
  model->node_leaf_mean_wy.resize(total_nodes);
  model->node_leaf_weight.resize(total_nodes);
  model->feature_importances.assign(static_cast<size_t>(ncol), 0.0);

  for (int32_t t = 0; t < T; ++t) {
    const auto& tr = trees[static_cast<size_t>(t)];
    const int32_t off = model->tree_node_offsets[static_cast<size_t>(t)];
    const size_t cnt = tr.feature.size();
    std::memcpy(model->node_feature.data() + off, tr.feature.data(), cnt * sizeof(int32_t));
    std::memcpy(model->node_left.data() + off, tr.left.data(), cnt * sizeof(int32_t));
    std::memcpy(model->node_right.data() + off, tr.right.data(), cnt * sizeof(int32_t));
    std::memcpy(model->node_threshold.data() + off, tr.threshold.data(), cnt * sizeof(float));
    std::memcpy(model->node_default_left.data() + off, tr.default_left.data(), cnt * sizeof(uint8_t));
    std::memcpy(model->node_leaf_tau.data() + off, tr.leaf_tau.data(), cnt * sizeof(double));
    std::memcpy(model->node_leaf_mean_w.data() + off, tr.leaf_mean_w.data(), cnt * sizeof(double));
    std::memcpy(model->node_leaf_mean_y.data() + off, tr.leaf_mean_y.data(), cnt * sizeof(double));
    std::memcpy(model->node_leaf_mean_ww.data() + off, tr.leaf_mean_ww.data(), cnt * sizeof(double));
    std::memcpy(model->node_leaf_mean_wy.data() + off, tr.leaf_mean_wy.data(), cnt * sizeof(double));
    std::memcpy(model->node_leaf_weight.data() + off, tr.leaf_weight.data(), cnt * sizeof(double));
    for (int32_t f = 0; f < ncol; ++f) {
      model->feature_importances[static_cast<size_t>(f)] += tr.feat_imp[static_cast<size_t>(f)];
    }
  }
  UploadCausalForestMetal(*model);
}

void PredictCausalForestMetal(const CausalForestModel& model,
                              const float* data_row_major,
                              int64_t nrow,
                              int32_t ncol,
                              int32_t aggregation_mode,
                              int32_t num_threads,
                              double* out_cate,
                              double* out_std) {
  if (nrow <= 0) return;
  UploadCausalForestMetal(model);
  auto& ctx = metal::MetalContext::Instance();

  const int32_t T = model.num_trees;
  const int32_t K = model.ci_group_size;
  const bool want_std = (out_std != nullptr);
  const bool use_blb = (want_std && K >= 2 && static_cast<int64_t>(T) >= 2LL * static_cast<int64_t>(K));
  const int32_t G = use_blb ? (T / K) : 0;
  const double inv_k = (K > 0) ? (1.0 / static_cast<double>(K)) : 0.0;
  const double inv_km1 = (K > 1) ? (1.0 / static_cast<double>(K - 1)) : 0.0;

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("causal_forest", kCFMetalShaderSource, "cf_traverse_leaf_idx_metal");

    const MetalDeviceCausalForest* mf = model.metal_forest.get();
    const size_t max_chunk_bytes = std::min<size_t>(64ULL << 20, ctx.MaxBufferLength() / 4);
    const size_t per_row_bytes =
        (static_cast<size_t>(ncol) + static_cast<size_t>(T)) * sizeof(float);
    const int64_t max_chunk_rows = std::max<int64_t>(
        1, static_cast<int64_t>(max_chunk_bytes / std::max<size_t>(per_row_bytes, 4)));

    for (int64_t start = 0; start < nrow; start += max_chunk_rows) {
      const int64_t chunk = std::min<int64_t>(max_chunk_rows, nrow - start);
      id<MTLBuffer> in_buf = [dev newBufferWithBytes:data_row_major + static_cast<size_t>(start) * static_cast<size_t>(ncol)
                                              length:static_cast<size_t>(chunk) * static_cast<size_t>(ncol) * sizeof(float)
                                             options:MTLResourceStorageModeShared];
      id<MTLBuffer> leaf_buf = [dev newBufferWithLength:static_cast<size_t>(chunk) * static_cast<size_t>(T) * sizeof(uint32_t)
                                                options:MTLResourceStorageModeShared];

      MetalCFPredParams pp{static_cast<uint32_t>(chunk), static_cast<uint32_t>(ncol),
                           static_cast<uint32_t>(T), 0u};
      id<MTLCommandBuffer> cmd = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:in_buf offset:0 atIndex:0];
      [enc setBuffer:mf->tree_offsets_buf offset:0 atIndex:1];
      [enc setBuffer:mf->nodes_buf offset:0 atIndex:2];
      [enc setBuffer:leaf_buf offset:0 atIndex:3];
      [enc setBytes:&pp length:sizeof(pp) atIndex:4];
      const NSUInteger gx = (static_cast<NSUInteger>(T) + 15u) / 16u;
      const NSUInteger gy = (static_cast<NSUInteger>(chunk) + 15u) / 16u;
      [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      CheckCFCmd(cmd, "PredictCausalForestMetal");

      const auto* leaf_idx = reinterpret_cast<const uint32_t*>([leaf_buf contents]);
      const int32_t eff_threads = (num_threads > 0) ? num_threads : std::max(1, OMP_NUM_THREADS());
      OMP_INIT_EX();
      #pragma omp parallel for schedule(static) num_threads(eff_threads)
      for (int64_t r = 0; r < chunk; ++r) {
        OMP_LOOP_EX_BEGIN();
        const uint32_t* r_leaves = leaf_idx + static_cast<size_t>(r) * static_cast<size_t>(T);
        double sum_tau = 0.0, sum_mw = 0.0, sum_my = 0.0, sum_mww = 0.0, sum_mwy = 0.0;
        int32_t valid_trees = 0;

        bool has_ref = false;
        double v_ref[4] = {0.0, 0.0, 0.0, 0.0};
        double tau_ref = 0.0;
        int32_t valid_groups = 0;
        double sum_gu[4] = {0.0, 0.0, 0.0, 0.0};
        CausalMath::Sym4x4 sum_guu, sum_W, g_uu;
        sum_guu.Reset(); sum_W.Reset(); g_uu.Reset();
        double g_u[4] = {0.0, 0.0, 0.0, 0.0};
        double sum_gtau = 0.0, sum_gtau2 = 0.0, sum_wtau = 0.0;
        double g_tau_s = 0.0, g_tau2_s = 0.0;
        int32_t g_cnt = 0;

        for (int32_t t = 0; t < T; ++t) {
          const size_t idx = static_cast<size_t>(r_leaves[t]);
          const double tau = model.node_leaf_tau[idx];
          const double mw = model.node_leaf_mean_w[idx];
          const double my = model.node_leaf_mean_y[idx];
          const double mww = model.node_leaf_mean_ww[idx];
          const double mwy = model.node_leaf_mean_wy[idx];
          const double wt = model.node_leaf_weight[idx];
          if (wt > CausalMath::kEps) {
            sum_tau += tau; sum_mw += mw; sum_my += my; sum_mww += mww; sum_mwy += mwy;
            ++valid_trees;
            if (use_blb && t < G * K) {
              if (!has_ref) {
                v_ref[0] = mw; v_ref[1] = my; v_ref[2] = mww; v_ref[3] = mwy;
                tau_ref = tau; has_ref = true;
              }
              if (aggregation_mode == kCausalAggGRF) {
                const double du[4] = {mw - v_ref[0], my - v_ref[1], mww - v_ref[2], mwy - v_ref[3]};
                for (int j = 0; j < 4; ++j) g_u[j] += du[j];
                g_uu.AddOuter(du, 1.0);
              } else {
                const double dt = tau - tau_ref;
                g_tau_s += dt; g_tau2_s += dt * dt;
              }
              ++g_cnt;
            }
          }
          if (use_blb && t < G * K && ((t + 1) % K == 0)) {
            if (g_cnt == K) {
              if (aggregation_mode == kCausalAggGRF) {
                const double g_mean[4] = {g_u[0] * inv_k, g_u[1] * inv_k, g_u[2] * inv_k, g_u[3] * inv_k};
                sum_W.AddScaled(g_uu, inv_km1);
                sum_W.AddOuter(g_mean, -static_cast<double>(K) * inv_km1);
                for (int j = 0; j < 4; ++j) sum_gu[j] += g_mean[j];
                sum_guu.AddOuter(g_mean, 1.0);
              } else {
                const double g_m = g_tau_s * inv_k;
                const double w_num = g_tau2_s - static_cast<double>(K) * g_m * g_m;
                sum_wtau += (w_num > 0.0 ? w_num : 0.0) * inv_km1;
                sum_gtau += g_m;
                sum_gtau2 += g_m * g_m;
              }
              ++valid_groups;
            }
            g_u[0] = g_u[1] = g_u[2] = g_u[3] = 0.0;
            g_uu.Reset();
            g_tau_s = g_tau2_s = 0.0;
            g_cnt = 0;
          }
        }

        double pred = CausalMath::CFNaN();
        double se = CausalMath::CFNaN();
        if (valid_trees > 0) {
          const double inv_t = 1.0 / static_cast<double>(valid_trees);
          if (aggregation_mode == kCausalAggGRF) {
            const double avg_w = sum_mw * inv_t;
            const double avg_y = sum_my * inv_t;
            const double var_w = sum_mww * inv_t - avg_w * avg_w;
            if (var_w > model.var_w_tol) {
              pred = (sum_mwy * inv_t - avg_w * avg_y) / var_w;
              if (want_std && use_blb && valid_groups >= 2) {
                const double inv_g = 1.0 / static_cast<double>(valid_groups);
                const double inv_gm1 = 1.0 / static_cast<double>(valid_groups - 1);
                const double mean_gu[4] = {sum_gu[0] * inv_g, sum_gu[1] * inv_g,
                                           sum_gu[2] * inv_g, sum_gu[3] * inv_g};
                CausalMath::Sym4x4 B;
                B.Reset();
                B.AddScaled(sum_guu, inv_gm1);
                B.AddOuter(mean_gu, -static_cast<double>(valid_groups) * inv_gm1);
                const double inv_vw = 1.0 / var_w;
                const double a[4] = {(2.0 * pred * avg_w - avg_y) * inv_vw,
                                     -avg_w * inv_vw,
                                     -pred * inv_vw,
                                     inv_vw};
                const double v_total = B.QuadForm(a);
                const double v_within = sum_W.QuadForm(a) * inv_g;
                se = std::sqrt(CausalMath::BayesDebiasVariance(v_total, v_within * inv_k, valid_groups, K));
              }
            }
          } else {
            pred = sum_tau * inv_t;
            if (want_std && use_blb && valid_groups >= 2) {
              const double inv_g = 1.0 / static_cast<double>(valid_groups);
              const double mean_g = sum_gtau * inv_g;
              const double b_num = sum_gtau2 - static_cast<double>(valid_groups) * mean_g * mean_g;
              const double v_total = (b_num > 0.0 ? b_num : 0.0) / static_cast<double>(valid_groups - 1);
              const double v_within = sum_wtau * inv_g;
              se = std::sqrt(CausalMath::BayesDebiasVariance(v_total, v_within * inv_k, valid_groups, K));
            }
          }
        }
        out_cate[start + r] = pred;
        if (want_std) out_std[start + r] = se;
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    }
  }
}

void AccumulateATEInfluenceMetal(const CausalForestModel& model,
                                 const float* data_row_major,
                                 int64_t nrow,
                                 int32_t ncol,
                                 int32_t aggregation_mode,
                                 double* out_cate_sum,
                                 int64_t* out_valid_rows,
                                 std::vector<double>* out_tree_psi_sum,
                                 std::vector<int64_t>* out_tree_valid_rows) {
  const int32_t T = model.num_trees;
  out_tree_psi_sum->assign(static_cast<size_t>(T), 0.0);
  out_tree_valid_rows->assign(static_cast<size_t>(T), 0);
  *out_cate_sum = 0.0;
  *out_valid_rows = 0;
  if (nrow <= 0) return;

  UploadCausalForestMetal(model);
  auto& ctx = metal::MetalContext::Instance();

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("causal_forest", kCFMetalShaderSource, "cf_traverse_leaf_idx_metal");

    const MetalDeviceCausalForest* mf = model.metal_forest.get();
    const size_t max_chunk_bytes = std::min<size_t>(64ULL << 20, ctx.MaxBufferLength() / 4);
    const size_t per_row_bytes =
        (static_cast<size_t>(ncol) + static_cast<size_t>(T)) * sizeof(float);
    const int64_t max_chunk_rows = std::max<int64_t>(
        1, static_cast<int64_t>(max_chunk_bytes / std::max<size_t>(per_row_bytes, 4)));

    for (int64_t start = 0; start < nrow; start += max_chunk_rows) {
      const int64_t chunk = std::min<int64_t>(max_chunk_rows, nrow - start);
      id<MTLBuffer> in_buf = [dev newBufferWithBytes:data_row_major + static_cast<size_t>(start) * static_cast<size_t>(ncol)
                                              length:static_cast<size_t>(chunk) * static_cast<size_t>(ncol) * sizeof(float)
                                             options:MTLResourceStorageModeShared];
      id<MTLBuffer> leaf_buf = [dev newBufferWithLength:static_cast<size_t>(chunk) * static_cast<size_t>(T) * sizeof(uint32_t)
                                                options:MTLResourceStorageModeShared];

      MetalCFPredParams pp{static_cast<uint32_t>(chunk), static_cast<uint32_t>(ncol),
                           static_cast<uint32_t>(T), 0u};
      id<MTLCommandBuffer> cmd = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:in_buf offset:0 atIndex:0];
      [enc setBuffer:mf->tree_offsets_buf offset:0 atIndex:1];
      [enc setBuffer:mf->nodes_buf offset:0 atIndex:2];
      [enc setBuffer:leaf_buf offset:0 atIndex:3];
      [enc setBytes:&pp length:sizeof(pp) atIndex:4];
      const NSUInteger gx = (static_cast<NSUInteger>(T) + 15u) / 16u;
      const NSUInteger gy = (static_cast<NSUInteger>(chunk) + 15u) / 16u;
      [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      CheckCFCmd(cmd, "AccumulateATEInfluenceMetal");

      const auto* leaf_idx = reinterpret_cast<const uint32_t*>([leaf_buf contents]);
      for (int64_t r = 0; r < chunk; ++r) {
        const uint32_t* r_leaves = leaf_idx + static_cast<size_t>(r) * static_cast<size_t>(T);
        double sum_tau = 0.0, sum_mw = 0.0, sum_my = 0.0, sum_mww = 0.0, sum_mwy = 0.0;
        int32_t valid_trees = 0;
        for (int32_t t = 0; t < T; ++t) {
          const size_t idx = static_cast<size_t>(r_leaves[t]);
          if (model.node_leaf_weight[idx] > CausalMath::kEps) {
            sum_tau += model.node_leaf_tau[idx];
            sum_mw += model.node_leaf_mean_w[idx];
            sum_my += model.node_leaf_mean_y[idx];
            sum_mww += model.node_leaf_mean_ww[idx];
            sum_mwy += model.node_leaf_mean_wy[idx];
            ++valid_trees;
          }
        }
        if (valid_trees == 0) continue;
        const double inv_vt = 1.0 / static_cast<double>(valid_trees);
        double pred = 0.0, avg_w = 0.0, avg_y = 0.0, var_w = 0.0;
        if (aggregation_mode == kCausalAggGRF) {
          avg_w = sum_mw * inv_vt;
          avg_y = sum_my * inv_vt;
          var_w = sum_mww * inv_vt - avg_w * avg_w;
          if (!(var_w > model.var_w_tol)) continue;
          pred = (sum_mwy * inv_vt - avg_w * avg_y) / var_w;
        } else {
          pred = sum_tau * inv_vt;
        }
        *out_cate_sum += pred;
        *out_valid_rows += 1;
        const double scale_t = static_cast<double>(T) * inv_vt;
        for (int32_t t = 0; t < T; ++t) {
          const size_t idx = static_cast<size_t>(r_leaves[t]);
          if (!(model.node_leaf_weight[idx] > CausalMath::kEps)) continue;
          double psi = 0.0;
          if (aggregation_mode == kCausalAggGRF) {
            const double mw = model.node_leaf_mean_w[idx];
            const double my = model.node_leaf_mean_y[idx];
            const double mww = model.node_leaf_mean_ww[idx];
            const double mwy = model.node_leaf_mean_wy[idx];
            const double num = (mwy - mw * avg_y - avg_w * my + avg_w * avg_y) -
                               pred * (mww - 2.0 * avg_w * mw + avg_w * avg_w);
            psi = scale_t * (num / var_w);
          } else {
            psi = scale_t * (model.node_leaf_tau[idx] - pred);
          }
          (*out_tree_psi_sum)[static_cast<size_t>(t)] += psi;
          (*out_tree_valid_rows)[static_cast<size_t>(t)] += 1;
        }
      }
    }
  }
}

}  // namespace Falcata

#endif  // USE_METAL
