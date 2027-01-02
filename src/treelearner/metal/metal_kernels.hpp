/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_METAL_METAL_KERNELS_HPP_
#define FALCATA_SRC_TREELEARNER_METAL_METAL_KERNELS_HPP_

#include <cstdint>

namespace Falcata {
namespace metal {

// Shared host/device ABI structs (naturally aligned).
struct MetalFeatMeta {
  uint32_t num_bin;
  uint32_t default_bin;
  uint32_t missing_mode;   // 0=Zero(>2), 1=NaN(>2), 2=None/<=2(def_left=1), 3=NaN<=2(def_left=0)
  uint32_t is_categorical;  // 0 or 1
  float penalty;
  uint32_t real_feat;
  int32_t monotone_type;    // -1, 0, +1
  uint32_t inner_feat;      // Dataset inner feature index
};

struct MetalHistLeafDesc {
  uint32_t begin;
  uint32_t count;
  uint32_t hist_slot;
  uint32_t buf_parity;  // 0 = indices_a/gh_a, 1 = indices_b/gh_b
};

struct MetalSubPair {
  uint32_t parent_slot;   // holds parent histogram; becomes larger child in-place
  uint32_t smaller_slot;  // holds newly built smaller child histogram
  uint32_t eval_idx_small;
  uint32_t eval_idx_large;
  uint32_t eval_mask;     // bit 0: eval smaller, bit 1: eval larger
  uint32_t pad[3];
};

struct MetalSplitLeafDesc {
  uint32_t hist_slot;
  uint32_t num_data;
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
  uint32_t leaf_id;
  uint32_t pad0;
  uint32_t pad1;
};

struct MetalSplitOut {
  float gain_hi;
  float gain_lo;
  uint32_t bin_and_flag;  // bits 0..15: threshold bin, bit 16: default_left, bit 17: valid
  uint32_t left_count;
  int64_t left_g;
  int64_t left_h;
  int64_t tot_g;
  int64_t tot_h;
};

struct MetalBestLeafOut {
  float gain_hi;
  float gain_lo;
  uint32_t bin_and_flag;
  uint32_t left_count;
  int64_t left_g;
  int64_t left_h;
  int64_t tot_g;
  int64_t tot_h;
  uint32_t best_act_idx;
  uint32_t best_feat;
};

struct MetalHistDispatchParams {
  uint32_t total_N;
  uint32_t N_pad;
  uint32_t hist_stride;       // features per leaf slot in hist buffer
  uint32_t num_active;
  uint32_t num_leaves;
  uint32_t blocks_per_task;
  uint32_t implicit_iota;     // 1 -> row = i directly without reading data_indices
  uint32_t packed_flush_iters;
  uint32_t const_hess;        // 1 -> h = 1 constant in register (skip hess loads)
  uint32_t gh_by_pos;         // 1 -> read gh/packed_gh sequentially at index i
  uint32_t pad1;
  uint32_t pad2;
};

struct MetalSparseColMeta {
  uint32_t begin;
  uint32_t end;
  uint32_t omitted_bin;
  uint32_t pad0;
};

struct MetalSparseHistLeafDesc {
  uint32_t leaf_id;
  uint32_t hist_slot;
  uint32_t pad0;
  uint32_t pad1;
  int64_t sum_g_q;
  int64_t sum_h_q;
};

struct MetalSparseHistParams {
  uint32_t num_sparse_active;
  uint32_t num_leaves;
  uint32_t num_dense_gpu;
  uint32_t hist_stride;
  uint32_t const_hess;
  uint32_t use_packed16;
  uint32_t is_unbagged_root;
  uint32_t pad0;
};

struct MetalSubByteColMeta {
  uint64_t byte_offset;
  uint8_t bit_type;        // 1 or 2
  uint8_t raw_to_bin[4];   // precomputed raw code -> inner bin index
  uint8_t num_bin;
  uint16_t pad0;
};
static_assert(sizeof(MetalSubByteColMeta) == 16, "MetalSubByteColMeta must be 16 bytes");

struct MetalSubByteHistParams {
  uint32_t num_subbyte_active;
  uint32_t num_leaves;
  uint32_t subbyte_gpu_base;
  uint32_t hist_stride;
  uint32_t const_hess;
  uint32_t use_packed16;
  uint32_t implicit_iota;
  uint32_t blocks_per_task;
};

struct MetalSplitDispatchParams {
  uint32_t num_leaves;
  uint32_t num_active;
  uint32_t hist_stride;
  uint32_t compact_active;    // 1 -> hist indexed by act_idx, 0 -> hist indexed by active_feats[act_idx]
  uint32_t min_data_in_leaf;
  uint32_t max_cat_to_onehot;
  uint32_t max_cat_threshold;
  uint32_t min_data_per_group;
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
  float cat_smooth;
  float cat_l2;
  uint32_t use_monotone;
  uint32_t use_extra_trees;
  uint32_t extra_seed;
  uint32_t tree_ctr_lo;
  uint32_t tree_ctr_hi;
  uint32_t cat_random_search;
  uint32_t defer_gain;        // 1 -> reduce_and_rescore_best_split_per_leaf computes the exact gains
  uint32_t sample_features;   // > 0: each node searches this many of the active features (node_masks)
};

// Complete & Selective Leaf-Wise Device Tree structures (1 MTLCommandBuffer per tree)
struct MetalDevLeafState {
  uint32_t begin;
  uint32_t count;
  uint32_t hist_slot;
  uint32_t depth;
  uint32_t buf_parity;   // 0 = indices_a, 1 = indices_b
  uint32_t pad0;
  float sum_g_hi;
  float sum_g_lo;
  float sum_h_hi;
  float sum_h_lo;
  float parent_out_hi;
  float parent_out_lo;
  float min_out_hi;
  float min_out_lo;
  float max_out_hi;
  float max_out_lo;
};

struct MetalDevTreeCtrl {
  uint32_t num_leaves;
  uint32_t max_leaves;
  uint32_t num_splits_recorded;
  uint32_t final_parity;
  uint32_t did_any_split;
  uint32_t root_implicit_iota;
  uint32_t early_stopped;
  uint32_t unfinished;  // leaf-wise growth by levels needs more levels
};

struct MetalDevLevelState {
  uint32_t K_compute;
  uint32_t K_sub;
  uint32_t K_eval;
  uint32_t blocks_per_task;
  uint32_t implicit_iota;
  uint32_t num_part_tasks;
  uint32_t total_tiles;
  uint32_t pad0;
};

struct MetalDevTreeConfig {
  uint32_t max_depth;
  uint32_t min_data_in_leaf;
  uint32_t num_active;
  uint32_t hist_stride;
  uint32_t total_N;
  uint32_t N_pad;
  uint32_t has_col_bins;
  uint32_t packed_flush_iters;
  uint32_t use_packed16;
  uint32_t num_active_cat;
  uint32_t max_cat_to_onehot;
  uint32_t max_cat_threshold;
  uint32_t min_data_per_group;
  uint32_t cat_random_search;
  float inv_scale_g_hi;
  float inv_scale_g_lo;
  float inv_scale_h_hi;
  float inv_scale_h_lo;
  float lambda_l1;
  float lambda_l2;
  float max_delta_step;
  float path_smooth;
  float cat_smooth;
  float cat_l2;
  float min_sum_hessian;
  float min_gain_to_split;
  uint32_t use_monotone;
  uint32_t use_extra_trees;
  uint32_t extra_seed;
  uint32_t tree_ctr_lo;
  uint32_t tree_ctr_hi;
  float monotone_penalty;
  uint32_t fuse_split;  // 1: hist_and_split_pair_i32 may replace histogram, subtraction and split search
  uint32_t sample_features;  // as MetalSplitDispatchParams::sample_features, for leaf-wise trees
  uint32_t sample_seed;
  uint32_t best_first_splits;  // > 0: leaf-wise growth level by level; the splits that the finished tree keeps
};

/*! \brief Leaf-wise growth by levels: a split that was made, whether or not the finished tree keeps it. */
struct MetalBestFirstNode {
  float key_hi;  // the smallest gain from the root to this split
  float key_lo;
  float gain_hi;
  float gain_lo;
  float out_hi;  // output of the leaf before the split
  float out_lo;
  uint32_t origin;  // the split that made the leaf * 2, + 1 for its right child
  uint32_t left;    // the splits of the children
  uint32_t right;
  uint32_t kept;
};

/*! \brief GPU rounds: the tree parameters as a buffer, because a kernel fills in the gradient scales. */
struct MetalRoundTreeParams {
  MetalDevTreeConfig cfg;
  MetalSplitDispatchParams sp;
};

/*! \brief GPU rounds: what one tree's gradient, quantization and score kernels need. */
struct MetalRoundParams {
  uint32_t num_data;
  uint32_t num_class;
  uint32_t class_id;
  uint32_t kind;          // ObjectiveFunction::DeviceGradientSpec::Kind
  uint32_t has_weight;
  uint32_t const_hess;
  uint32_t dither_seed;
  uint32_t num_blocks;
  float sigmoid;
  float negative_weight;
  float positive_weight;
  float factor;
  float rate_hi;
  float rate_lo;
  float sum_budget;       // bound of sum |q| that keeps int32 histograms from overflowing
  float param;            // ObjectiveFunction::DeviceGradientSpec::param
  uint32_t has_bag;       // rows are drawn: their list and number are in buffers
};

/*! \brief GPU rounds: how the rows of a round are drawn (SampleStrategy::DeviceSampleSpec). */
struct MetalRoundSampleParams {
  uint32_t num_data;
  uint32_t num_class;
  uint32_t num_blocks;
  uint32_t positive_below;  // bagging: a 15-bit draw below this keeps the row
  uint32_t negative_below;
  uint32_t by_label;
  uint32_t jump_factor;     // from the stream's state to where this bag starts: whole streams and the last one
  uint32_t jump_summand;
  uint32_t last_factor;
  uint32_t last_summand;
  uint32_t last_stream;
  uint32_t top_k;           // GOSS
  uint32_t other_k;
  uint32_t seed;
};

/*! \brief GPU rounds: gradient sums of a block of rows. */
struct MetalRoundBlockStats {
  float sum_g;
  float sum_g_lo;
  float sum_h;
  float sum_h_lo;
  float sum_abs_g;
  float sum_abs_h;
  float max_abs_g;
  float max_abs_h;
  float small_sum_g;
  float small_sum_h;
  uint32_t small_cnt_g;
  uint32_t small_cnt_h;
};

/*! \brief GPU rounds: gradient sums and scales of one tree, read by the host. */
struct MetalRoundTreeStats {
  float sum_g_hi;
  float sum_g_lo;
  float sum_h_hi;
  float sum_h_lo;
  float sum_abs_g;
  float sum_abs_h;
  float max_abs_g;
  float max_abs_h;
  float scale_g;
  float scale_h;
  uint32_t dither_g;
  uint32_t dither_h;
  uint32_t num_rows;  // rows that the tree is fitted to
};

struct MetalDevPartTask {
  uint32_t leaf_id;
  uint32_t right_id;
  uint32_t split_feat;
  uint32_t threshold;
  uint32_t default_bin;
  uint32_t missing_mode;
  uint32_t num_bin;
  uint32_t default_left;
  uint32_t implicit_iota;
  uint32_t begin;
  uint32_t count;
  uint32_t tile_offset;
  uint32_t num_tiles;
  uint32_t left_count;
  int64_t left_g;
  int64_t left_h;
  int64_t tot_g;
  int64_t tot_h;
  uint32_t is_categorical;
  uint32_t cat_bitset[8];
  uint32_t src_parity;
  int32_t monotone_type;
  uint32_t pad_task2;
};

struct MetalDevPartTile {
  uint32_t task_idx;
  uint32_t tile_start;
  uint32_t tile_end;
  uint32_t left_out_base;
  uint32_t right_out_base;
  uint32_t left_cnt;
  uint32_t right_cnt;
  uint32_t pad;
};

struct MetalDevSplitRecord {
  uint32_t parent_leaf;
  uint32_t split_gpu_feat;
  uint32_t threshold;
  uint32_t default_left;
  uint32_t left_count;
  uint32_t right_count;
  int64_t left_g;
  int64_t left_h;
  int64_t tot_g;
  int64_t tot_h;
};

// 16-byte aligned indirect dispatch entry (matches MTLDispatchThreadgroupsIndirectArguments)
struct MetalIndirectEntry {
  uint32_t tg_x;
  uint32_t tg_y;
  uint32_t tg_z;
  uint32_t pad;
};

// 8 indirect entries per level = 128 bytes/level:
// [0]=part_tiles, [1]=hist, [2]=reduce_partials, [3]=sub, [4]=split, [5]=argmax, [6]=cat_split, [7]=fused
static constexpr uint32_t kIndirectSlotsPerLevel = 9u;
static constexpr uint32_t kIndirectPartTiles = 0u;
static constexpr uint32_t kIndirectHist = 1u;
static constexpr uint32_t kIndirectReducePartials = 2u;
static constexpr uint32_t kIndirectSub = 3u;
static constexpr uint32_t kIndirectSplit = 4u;
static constexpr uint32_t kIndirectArgmax = 5u;
static constexpr uint32_t kIndirectCatSplit = 6u;
static constexpr uint32_t kIndirectFused = 7u;
static constexpr uint32_t kIndirectLevel = 8u;  // best-first growth: 1 while the tree still grows

inline const char* GetTreeLearnerMetalSource() {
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

struct MetalHistLeafDesc {
  uint begin;
  uint count;
  uint hist_slot;
  uint buf_parity;
};

struct MetalSubPair {
  uint parent_slot;
  uint smaller_slot;
  uint eval_idx_small;
  uint eval_idx_large;
  uint eval_mask;
  uint pad0;
  uint pad1;
  uint pad2;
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

struct MetalBestLeafOut {
  float gain_hi;
  float gain_lo;
  uint bin_and_flag;
  uint left_count;
  long left_g;
  long left_h;
  long tot_g;
  long tot_h;
  uint best_act_idx;
  uint best_feat;
};

struct MetalHistDispatchParams {
  uint total_N;
  uint N_pad;
  uint hist_stride;
  uint num_active;
  uint num_leaves;
  uint blocks_per_task;
  uint implicit_iota;
  uint packed_flush_iters;
  uint const_hess;
  uint gh_by_pos;
  uint pad1;
  uint pad2;
};

struct MetalSplitDispatchParams {
  uint num_leaves;
  uint num_active;
  uint hist_stride;
  uint compact_active;
  uint min_data_in_leaf;
  uint max_cat_to_onehot;
  uint max_cat_threshold;
  uint min_data_per_group;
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
  float cat_smooth;
  float cat_l2;
  uint use_monotone;
  uint use_extra_trees;
  uint extra_seed;
  uint tree_ctr_lo;
  uint tree_ctr_hi;
  uint cat_random_search;
  uint defer_gain;
  uint sample_features;
};

struct MetalDevLeafState {
  uint begin;
  uint count;
  uint hist_slot;
  uint depth;
  uint buf_parity;
  uint pad0;
  float sum_g_hi;
  float sum_g_lo;
  float sum_h_hi;
  float sum_h_lo;
  float parent_out_hi;
  float parent_out_lo;
  float min_out_hi;
  float min_out_lo;
  float max_out_hi;
  float max_out_lo;
};

struct MetalDevTreeCtrl {
  uint num_leaves;
  uint max_leaves;
  uint num_splits_recorded;
  uint final_parity;
  uint did_any_split;
  uint root_implicit_iota;
  uint early_stopped;
  uint unfinished;
};

struct MetalDevLevelState {
  uint K_compute;
  uint K_sub;
  uint K_eval;
  uint blocks_per_task;
  uint implicit_iota;
  uint num_part_tasks;
  uint total_tiles;
  uint pad0;
};

struct MetalDevTreeConfig {
  uint max_depth;
  uint min_data_in_leaf;
  uint num_active;
  uint hist_stride;
  uint total_N;
  uint N_pad;
  uint has_col_bins;
  uint packed_flush_iters;
  uint use_packed16;
  uint num_active_cat;
  uint max_cat_to_onehot;
  uint max_cat_threshold;
  uint min_data_per_group;
  uint cat_random_search;
  float inv_scale_g_hi;
  float inv_scale_g_lo;
  float inv_scale_h_hi;
  float inv_scale_h_lo;
  float lambda_l1;
  float lambda_l2;
  float max_delta_step;
  float path_smooth;
  float cat_smooth;
  float cat_l2;
  float min_sum_hessian;
  float min_gain_to_split;
  uint use_monotone;
  uint use_extra_trees;
  uint extra_seed;
  uint tree_ctr_lo;
  uint tree_ctr_hi;
  float monotone_penalty;
  uint fuse_split;
  uint sample_features;
  uint sample_seed;
  uint best_first_splits;
};

struct MetalBestFirstNode {
  float key_hi;
  float key_lo;
  float gain_hi;
  float gain_lo;
  float out_hi;
  float out_lo;
  uint origin;
  uint left;
  uint right;
  uint kept;
};
constant uint kNoNode = 0xFFFFFFFFu;

struct MetalDevPartTask {
  uint leaf_id;
  uint right_id;
  uint split_feat;
  uint threshold;
  uint default_bin;
  uint missing_mode;
  uint num_bin;
  uint default_left;
  uint implicit_iota;
  uint begin;
  uint count;
  uint tile_offset;
  uint num_tiles;
  uint left_count;
  long left_g;
  long left_h;
  long tot_g;
  long tot_h;
  uint is_categorical;
  uint cat_bitset[8];
  uint src_parity;
  int monotone_type;
  uint pad_task2;
};

struct MetalDevPartTile {
  uint task_idx;
  uint tile_start;
  uint tile_end;
  uint left_out_base;
  uint right_out_base;
  uint left_cnt;
  uint right_cnt;
  uint pad;
};

struct MetalDevSplitRecord {
  uint parent_leaf;
  uint split_gpu_feat;
  uint threshold;
  uint default_left;
  uint left_count;
  uint right_count;
  long left_g;
  long left_h;
  long tot_g;
  long tot_h;
};

struct MetalIndirectEntry {
  uint tg_x;
  uint tg_y;
  uint tg_z;
  uint pad;
};

constant uint kPartTileSize = 2048u;

// ============================================================================
// 0. COMPACT STRIPED-TILE GATHER (reads ONLY active col_bins!)
// ============================================================================
kernel void gather_compact_tiled_from_col(
    device const uchar* col_bins [[buffer(0)]],
    device const uint* active_feats [[buffer(1)]],
    device ulong* compact_tiled_bins [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    constant uint& N_pad [[buffer(4)]],
    constant uint& num_active [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  uint n4 = (N + 3u) >> 2;
  uint ntg_per_fg = (n4 + tg_size - 1u) / tg_size;
  uint fg = tgid / ntg_per_fg;
  uint r_blk = tgid % ntg_per_fg;
  uint r4 = r_blk * tg_size + tid;
  if (r4 >= n4) return;

  uint a0 = fg << 3;
  uint nfeat = min(8u, num_active - a0);
  ulong p0 = 0ul, p1 = 0ul, p2 = 0ul, p3 = 0ul;
  for (uint df = 0u; df < nfeat; ++df) {
    uint f = active_feats[a0 + df];
    uint v4 = ((device const uint*)(col_bins + (ulong)f * N_pad))[r4];
    uint sh = df * 8u;
    p0 |= ((ulong)(v4 & 0xFFu)) << sh;
    p1 |= ((ulong)((v4 >> 8) & 0xFFu)) << sh;
    p2 |= ((ulong)((v4 >> 16) & 0xFFu)) << sh;
    p3 |= ((ulong)(v4 >> 24)) << sh;
  }
  ulong dst_base = (ulong)fg * N_pad + (ulong)(r4 << 2);
  compact_tiled_bins[dst_base + 0ul] = p0;
  compact_tiled_bins[dst_base + 1ul] = p1;
  compact_tiled_bins[dst_base + 2ul] = p2;
  compact_tiled_bins[dst_base + 3ul] = p3;
}

kernel void gather_compact_tiled_from_tiled(
    device const uchar* tiled_bins [[buffer(0)]],
    device const uint* active_feats [[buffer(1)]],
    device ulong* compact_tiled_bins [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    constant uint& N_pad [[buffer(4)]],
    constant uint& num_active [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  uint ntg_per_fg = (N + tg_size - 1u) / tg_size;
  uint fg = tgid / ntg_per_fg;
  uint r_blk = tgid % ntg_per_fg;
  uint row = r_blk * tg_size + tid;
  if (row >= N) return;

  uint a0 = fg << 3;
  uint nfeat = min(8u, num_active - a0);
  ulong packed = 0ul;
  for (uint df = 0u; df < nfeat; ++df) {
    uint f = active_feats[a0 + df];
    uint sfg = f >> 3;
    uint sdf = f & 7u;
    uchar b = tiled_bins[((ulong)sfg * N_pad + row) * 8ul + sdf];
    packed |= ((ulong)b) << (df * 8u);
  }
  compact_tiled_bins[(ulong)fg * N_pad + row] = packed;
}

// ============================================================================
// 1A. FAST INT32 HISTOGRAM KERNELS (STRIPED-TILE SLC-COHERENT + ROOT COL)
// ============================================================================

kernel void hist_col_vec4_i32(
    device const uchar* col_bins [[buffer(0)]],
    device const int2* gh_buf [[buffer(1)]],
    device const uint* active_feats [[buffer(2)]],
    device int* out_g [[buffer(3)]],
    device int* out_h [[buffer(4)]],
    constant MetalHistDispatchParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup atomic_int tg_g[256];
  threadgroup atomic_int tg_h[256];
  if (tid < 256u) {
    atomic_store_explicit(&tg_g[tid], 0, memory_order_relaxed);
    atomic_store_explicit(&tg_h[tid], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint act_idx = tgid / p.blocks_per_task;
  uint blk = tgid % p.blocks_per_task;
  uint feat = active_feats[act_idx];
  uint n4 = p.total_N / 4u;
  uint start4 = (uint)(((ulong)blk * n4) / p.blocks_per_task);
  uint end4 = (uint)(((ulong)(blk + 1u) * n4) / p.blocks_per_task);

  device const uchar* col = col_bins + (ulong)feat * p.N_pad;
  device const uint* col4 = (device const uint*)col;
  device const int4* gh4 = (device const int4*)gh_buf;
  const bool ch = (p.const_hess != 0u);

  if (ch) {
    for (uint i = start4 + tid; i < end4; i += tg_size) {
      uint b4 = col4[i];
      int4 v0 = gh4[2u * i];
      int4 v1 = gh4[2u * i + 1u];
      atomic_fetch_add_explicit(&tg_g[b4 & 0xFFu], v0.x, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[b4 & 0xFFu], 1, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_g[(b4 >> 8) & 0xFFu], v0.z, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[(b4 >> 8) & 0xFFu], 1, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_g[(b4 >> 16) & 0xFFu], v1.x, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[(b4 >> 16) & 0xFFu], 1, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_g[b4 >> 24], v1.z, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[b4 >> 24], 1, memory_order_relaxed);
    }
  } else {
    for (uint i = start4 + tid; i < end4; i += tg_size) {
      uint b4 = col4[i];
      int4 v0 = gh4[2u * i];
      int4 v1 = gh4[2u * i + 1u];
      atomic_fetch_add_explicit(&tg_g[b4 & 0xFFu], v0.x, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[b4 & 0xFFu], v0.y, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_g[(b4 >> 8) & 0xFFu], v0.z, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[(b4 >> 8) & 0xFFu], v0.w, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_g[(b4 >> 16) & 0xFFu], v1.x, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[(b4 >> 16) & 0xFFu], v1.y, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_g[b4 >> 24], v1.z, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[b4 >> 24], v1.w, memory_order_relaxed);
    }
  }
  if (blk + 1u == p.blocks_per_task) {
    uint tail_start = n4 * 4u;
    if (tail_start + tid < p.total_N) {
      uint b = (uint)col[tail_start + tid];
      int2 gh = gh_buf[tail_start + tid];
      atomic_fetch_add_explicit(&tg_g[b], gh.x, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[b], ch ? 1 : gh.y, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < 256u) {
    ulong out_idx;
    if (p.blocks_per_task == 1u) {
      uint dst_f = (p.hist_stride == p.num_active) ? act_idx : feat;
      out_idx = (ulong)dst_f * 256ul + tid;
    } else {
      out_idx = ((ulong)act_idx * p.blocks_per_task + blk) * 256ul + tid;
    }
    out_g[out_idx] = atomic_load_explicit(&tg_g[tid], memory_order_relaxed);
    out_h[out_idx] = atomic_load_explicit(&tg_h[tid], memory_order_relaxed);
  }
}

kernel void hist_col_vec4_packed16_i32(
    device const uchar* col_bins [[buffer(0)]],
    device const uint* packed_gh [[buffer(1)]],
    device const uint* active_feats [[buffer(2)]],
    device int* out_g [[buffer(3)]],
    device int* out_h [[buffer(4)]],
    constant MetalHistDispatchParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup atomic_int tg_g[256];
  threadgroup atomic_int tg_h[256];
  if (tid < 256u) {
    atomic_store_explicit(&tg_g[tid], 0, memory_order_relaxed);
    atomic_store_explicit(&tg_h[tid], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint act_idx = tgid / p.blocks_per_task;
  uint blk = tgid % p.blocks_per_task;
  uint feat = active_feats[act_idx];
  uint n4 = p.total_N / 4u;
  uint start4 = (uint)(((ulong)blk * n4) / p.blocks_per_task);
  uint end4 = (uint)(((ulong)(blk + 1u) * n4) / p.blocks_per_task);

  device const uchar* col = col_bins + (ulong)feat * p.N_pad;
  device const uint* col4 = (device const uint*)col;
  device const uint4* p4_buf = (device const uint4*)packed_gh;
  const bool ch = (p.const_hess != 0u);

  if (ch) {
    for (uint i = start4 + tid; i < end4; i += tg_size) {
      uint b4 = col4[i];
      uint4 gh4 = p4_buf[i];
      int g0 = (int)(short)(gh4.x & 0xFFFFu);
      int g1 = (int)(short)(gh4.y & 0xFFFFu);
      int g2 = (int)(short)(gh4.z & 0xFFFFu);
      int g3 = (int)(short)(gh4.w & 0xFFFFu);
      atomic_fetch_add_explicit(&tg_g[b4 & 0xFFu], g0, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[b4 & 0xFFu], 1, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_g[(b4 >> 8) & 0xFFu], g1, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[(b4 >> 8) & 0xFFu], 1, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_g[(b4 >> 16) & 0xFFu], g2, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[(b4 >> 16) & 0xFFu], 1, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_g[b4 >> 24], g3, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[b4 >> 24], 1, memory_order_relaxed);
    }
  } else {
    for (uint i = start4 + tid; i < end4; i += tg_size) {
      uint b4 = col4[i];
      uint4 gh4 = p4_buf[i];
      int g0 = (int)(short)(gh4.x & 0xFFFFu);
      int h0 = (int)((gh4.x - (uint)g0) >> 16);
      int g1 = (int)(short)(gh4.y & 0xFFFFu);
      int h1 = (int)((gh4.y - (uint)g1) >> 16);
      int g2 = (int)(short)(gh4.z & 0xFFFFu);
      int h2 = (int)((gh4.z - (uint)g2) >> 16);
      int g3 = (int)(short)(gh4.w & 0xFFFFu);
      int h3 = (int)((gh4.w - (uint)g3) >> 16);
      atomic_fetch_add_explicit(&tg_g[b4 & 0xFFu], g0, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[b4 & 0xFFu], h0, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_g[(b4 >> 8) & 0xFFu], g1, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[(b4 >> 8) & 0xFFu], h1, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_g[(b4 >> 16) & 0xFFu], g2, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[(b4 >> 16) & 0xFFu], h2, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_g[b4 >> 24], g3, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[b4 >> 24], h3, memory_order_relaxed);
    }
  }
  if (blk + 1u == p.blocks_per_task) {
    uint tail_start = n4 * 4u;
    if (tail_start + tid < p.total_N) {
      uint b = (uint)col[tail_start + tid];
      uint pk = packed_gh[tail_start + tid];
      int g = (int)(short)(pk & 0xFFFFu);
      int h = ch ? 1 : (int)((pk - (uint)g) >> 16);
      atomic_fetch_add_explicit(&tg_g[b], g, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[b], h, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 256u) {
    ulong out_idx;
    if (p.blocks_per_task == 1u) {
      uint dst_f = (p.hist_stride == p.num_active) ? act_idx : feat;
      out_idx = (ulong)dst_f * 256ul + tid;
    } else {
      out_idx = ((ulong)act_idx * p.blocks_per_task + blk) * 256ul + tid;
    }
    out_g[out_idx] = atomic_load_explicit(&tg_g[tid], memory_order_relaxed);
    out_h[out_idx] = atomic_load_explicit(&tg_h[tid], memory_order_relaxed);
  }
}

kernel void hist_col_indexed_i32(
    device const uchar* col_bins [[buffer(0)]],
    device const int2* gh_buf [[buffer(1)]],
    device const int* data_indices [[buffer(2)]],
    device const uint* active_feats [[buffer(3)]],
    device const MetalHistLeafDesc* leaves [[buffer(4)]],
    device int* out_g [[buffer(5)]],
    device int* out_h [[buffer(6)]],
    constant MetalHistDispatchParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup atomic_int tg_g[256];
  threadgroup atomic_int tg_h[256];
  if (tid < 256u) {
    atomic_store_explicit(&tg_g[tid], 0, memory_order_relaxed);
    atomic_store_explicit(&tg_h[tid], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint act_idx = tgid / p.blocks_per_task;
  uint blk = tgid % p.blocks_per_task;
  uint feat = active_feats[act_idx];
  MetalHistLeafDesc ld = leaves[0];
  uint start = ld.begin + (uint)(((ulong)blk * ld.count) / p.blocks_per_task);
  uint end = ld.begin + (uint)(((ulong)(blk + 1u) * ld.count) / p.blocks_per_task);
  device const uchar* col = col_bins + (ulong)feat * p.N_pad;

  const bool ch = (p.const_hess != 0u);
  const bool by_pos = (p.gh_by_pos != 0u);
  for (uint i = start + tid; i < end; i += tg_size) {
    uint row = (uint)data_indices[i];
    uint b = (uint)col[row];
    int2 gh = by_pos ? gh_buf[i] : gh_buf[row];
    atomic_fetch_add_explicit(&tg_g[b], gh.x, memory_order_relaxed);
    atomic_fetch_add_explicit(&tg_h[b], ch ? 1 : gh.y, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < 256u) {
    ulong out_idx;
    if (p.blocks_per_task == 1u) {
      uint dst_f = (p.hist_stride == p.num_active) ? act_idx : feat;
      out_idx = ((ulong)ld.hist_slot * p.hist_stride + dst_f) * 256ul + tid;
    } else {
      out_idx = ((ulong)act_idx * p.blocks_per_task + blk) * 256ul + tid;
    }
    out_g[out_idx] = atomic_load_explicit(&tg_g[tid], memory_order_relaxed);
    out_h[out_idx] = atomic_load_explicit(&tg_h[tid], memory_order_relaxed);
  }
}

// Striped-tile 8-feat contiguous kernel (fg OUTER, leaf INNER -> SLC hot!).
// If p.num_leaves == 0, reads K/blocks_per_task/implicit_iota from lstate (Complete Device Tree).
// Rows whose bin is the feature's most common one do not touch the histogram: XOR with the common bins turns
// them into zero bytes, and often eight of them into one zero word. Integer sums are exact, so the common bin is
// what the other bins leave of the rows' total.
inline void hist_add_uncommon4(threadgroup atomic_int* tg_g, threadgroup atomic_int* tg_h, uint word, int2 gh) {
  while (word != 0u) {
    const uint shift = ctz(word) & 24u;
    const uint slot = shift * 32u + ((word >> shift) & 0xFFu);
    atomic_fetch_add_explicit(&tg_g[slot], gh.x, memory_order_relaxed);
    atomic_fetch_add_explicit(&tg_h[slot], gh.y, memory_order_relaxed);
    word &= ~(0xFFu << shift);
  }
}

inline void hist_tiled_skip_common(
    device const ulong* tile_fg, device const int2* gh_buf, device const int* data_indices,
    uint start, uint end, bool impl_iota, bool by_pos, uint2 common, uint nfeat, uint tid, uint tg_size,
    threadgroup atomic_int* tg_g, threadgroup atomic_int* tg_h)
{
  const uint2 used = uint2(nfeat >= 4u ? ~0u : ((1u << (nfeat * 8u)) - 1u),
                           nfeat >= 8u ? ~0u : (nfeat > 4u ? ((1u << ((nfeat - 4u) * 8u)) - 1u) : 0u));
  int2 total = int2(0);
  for (uint i = start + tid; i < end; i += tg_size) {
    const uint row = impl_iota ? i : (uint)data_indices[i];
    const int2 gh = gh_buf[by_pos ? i : row];
    total += gh;
    const uint2 x = (as_type<uint2>(tile_fg[row]) ^ common) & used;
    hist_add_uncommon4(tg_g, tg_h, x.x, gh);
    hist_add_uncommon4(tg_g + 1024, tg_h + 1024, x.y, gh);
  }
  total = simd_sum(total);
  if (simd_is_first()) {
    // Slot 0 of each feature, its common bin, is still zero: collect the total in those of features 0..nfeat.
    for (uint df = 0u; df < nfeat; ++df) {
      atomic_fetch_add_explicit(&tg_g[df * 256u], total.x, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[df * 256u], total.y, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint df = 0u; df < nfeat; ++df) {
    int2 others = int2(0);
    for (uint k = tid; k < 256u; k += tg_size) {
      if (k == 0u) continue;
      others += int2(atomic_load_explicit(&tg_g[df * 256u + k], memory_order_relaxed),
                     atomic_load_explicit(&tg_h[df * 256u + k], memory_order_relaxed));
    }
    others = simd_sum(others);
    if (simd_is_first()) {
      atomic_fetch_sub_explicit(&tg_g[df * 256u], others.x, memory_order_relaxed);
      atomic_fetch_sub_explicit(&tg_h[df * 256u], others.y, memory_order_relaxed);
    }
  }
}

// Zeroes the threadgroup's histograms and adds rows [start, end) of one tile of up to 8 features. Returns each
// feature's most common bin as a byte, or zeros: bin b of feature f is at f * 256 + (b ^ common byte f).
inline uint2 hist_tiled_accumulate(
    device const ulong* tile_fg, device const int2* gh_buf, device const int* data_indices,
    device const uint* common_bins, device const uint* active_feats, constant MetalHistDispatchParams& p,
    uint a0, uint nfeat, uint start, uint end, uint impl_iota, uint tid, uint tg_size,
    threadgroup atomic_int* tg_g, threadgroup atomic_int* tg_h)
{
  for (uint k = tid; k < 2048u; k += tg_size) {
    atomic_store_explicit(&tg_g[k], 0, memory_order_relaxed);
    atomic_store_explicit(&tg_h[k], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint2 common = uint2(0u);
  bool skips = false;
  for (uint df = 0u; df < nfeat; ++df) {
    const uint c = common_bins[active_feats[a0 + df]];
    common[df >> 2] |= (c & 0xFFu) << ((df & 3u) * 8u);
    skips = skips || (c >= 0x100u);
  }
  if (skips) {
    hist_tiled_skip_common(tile_fg, gh_buf, data_indices, start, end, impl_iota != 0u, p.gh_by_pos != 0u,
                           common, nfeat, tid, tg_size, tg_g, tg_h);
  }
  const bool ch = (p.const_hess != 0u);
  const bool by_pos = (p.gh_by_pos != 0u);

  uint stride2 = tg_size * 2u;
  uint i = start + tid;
  if (skips) {
    // done above
  } else if (ch) {
    for (; i + tg_size < end; i += stride2) {
      uint row0 = (impl_iota != 0u) ? i : (uint)data_indices[i];
      uint row1 = (impl_iota != 0u) ? (i + tg_size) : (uint)data_indices[i + tg_size];
      int2 gh0 = by_pos ? gh_buf[i] : gh_buf[row0];
      int2 gh1 = by_pos ? gh_buf[i + tg_size] : gh_buf[row1];
      ulong b8_0 = tile_fg[row0];
      ulong b8_1 = tile_fg[row1];
      if (nfeat == 8u) {
        for (uint df = 0u; df < 8u; ++df) {
          uint b0 = df * 256u + (uint)((b8_0 >> (df * 8u)) & 0xFFUL);
          atomic_fetch_add_explicit(&tg_g[b0], gh0.x, memory_order_relaxed);
          atomic_fetch_add_explicit(&tg_h[b0], 1, memory_order_relaxed);
          uint b1 = df * 256u + (uint)((b8_1 >> (df * 8u)) & 0xFFUL);
          atomic_fetch_add_explicit(&tg_g[b1], gh1.x, memory_order_relaxed);
          atomic_fetch_add_explicit(&tg_h[b1], 1, memory_order_relaxed);
        }
      } else {
        for (uint df = 0u; df < nfeat; ++df) {
          uint b0 = df * 256u + (uint)((b8_0 >> (df * 8u)) & 0xFFUL);
          atomic_fetch_add_explicit(&tg_g[b0], gh0.x, memory_order_relaxed);
          atomic_fetch_add_explicit(&tg_h[b0], 1, memory_order_relaxed);
          uint b1 = df * 256u + (uint)((b8_1 >> (df * 8u)) & 0xFFUL);
          atomic_fetch_add_explicit(&tg_g[b1], gh1.x, memory_order_relaxed);
          atomic_fetch_add_explicit(&tg_h[b1], 1, memory_order_relaxed);
        }
      }
    }
    if (i < end) {
      uint row = (impl_iota != 0u) ? i : (uint)data_indices[i];
      int2 gh = by_pos ? gh_buf[i] : gh_buf[row];
      ulong b8 = tile_fg[row];
      for (uint df = 0u; df < nfeat; ++df) {
        uint b = df * 256u + (uint)((b8 >> (df * 8u)) & 0xFFUL);
        atomic_fetch_add_explicit(&tg_g[b], gh.x, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[b], 1, memory_order_relaxed);
      }
    }
  } else {
    for (; i + tg_size < end; i += stride2) {
      uint row0 = (impl_iota != 0u) ? i : (uint)data_indices[i];
      uint row1 = (impl_iota != 0u) ? (i + tg_size) : (uint)data_indices[i + tg_size];
      int2 gh0 = by_pos ? gh_buf[i] : gh_buf[row0];
      int2 gh1 = by_pos ? gh_buf[i + tg_size] : gh_buf[row1];
      ulong b8_0 = tile_fg[row0];
      ulong b8_1 = tile_fg[row1];
      if (nfeat == 8u) {
        for (uint df = 0u; df < 8u; ++df) {
          uint b0 = df * 256u + (uint)((b8_0 >> (df * 8u)) & 0xFFUL);
          atomic_fetch_add_explicit(&tg_g[b0], gh0.x, memory_order_relaxed);
          atomic_fetch_add_explicit(&tg_h[b0], gh0.y, memory_order_relaxed);
          uint b1 = df * 256u + (uint)((b8_1 >> (df * 8u)) & 0xFFUL);
          atomic_fetch_add_explicit(&tg_g[b1], gh1.x, memory_order_relaxed);
          atomic_fetch_add_explicit(&tg_h[b1], gh1.y, memory_order_relaxed);
        }
      } else {
        for (uint df = 0u; df < nfeat; ++df) {
          uint b0 = df * 256u + (uint)((b8_0 >> (df * 8u)) & 0xFFUL);
          atomic_fetch_add_explicit(&tg_g[b0], gh0.x, memory_order_relaxed);
          atomic_fetch_add_explicit(&tg_h[b0], gh0.y, memory_order_relaxed);
          uint b1 = df * 256u + (uint)((b8_1 >> (df * 8u)) & 0xFFUL);
          atomic_fetch_add_explicit(&tg_g[b1], gh1.x, memory_order_relaxed);
          atomic_fetch_add_explicit(&tg_h[b1], gh1.y, memory_order_relaxed);
        }
      }
    }
    if (i < end) {
      uint row = (impl_iota != 0u) ? i : (uint)data_indices[i];
      int2 gh = by_pos ? gh_buf[i] : gh_buf[row];
      ulong b8 = tile_fg[row];
      for (uint df = 0u; df < nfeat; ++df) {
        uint b = df * 256u + (uint)((b8 >> (df * 8u)) & 0xFFUL);
        atomic_fetch_add_explicit(&tg_g[b], gh.x, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[b], gh.y, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  return skips ? common : uint2(0u);
}

kernel void hist_tiled_8feat_i32(
    device const ulong* tiled_bins [[buffer(0)]],
    device const int2* gh_buf [[buffer(1)]],
    device const int* data_indices [[buffer(2)]],
    device const MetalHistLeafDesc* leaves [[buffer(3)]],
    device int* hist_g [[buffer(4)]],
    device int* hist_h [[buffer(5)]],
    device int* partial_g [[buffer(6)]],
    device int* partial_h [[buffer(7)]],
    device const MetalDevLevelState* lstate [[buffer(8)]],
    constant MetalHistDispatchParams& p [[buffer(9)]],
    device const uint* common_bins [[buffer(10)]],
    device const uint* active_feats [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup atomic_int tg_g[8 * 256];
  threadgroup atomic_int tg_h[8 * 256];
  uint K = (p.num_leaves > 0u) ? p.num_leaves : lstate->K_compute;
  uint B = (p.num_leaves > 0u) ? p.blocks_per_task : lstate->blocks_per_task;
  uint impl_iota = (p.num_leaves > 0u) ? p.implicit_iota : lstate->implicit_iota;
  if (K == 0u || B == 0u) return;

  uint tg_task = tgid / B;
  uint blk = tgid % B;
  uint fg = tg_task / K;
  uint leaf_idx = tg_task % K;
  uint a0 = fg * 8u;
  if (a0 >= p.num_active) return;
  uint nfeat = min(8u, p.num_active - a0);

  MetalHistLeafDesc ld = leaves[leaf_idx];
  uint start = ld.begin + (uint)(((ulong)blk * ld.count) / B);
  uint end = ld.begin + (uint)(((ulong)(blk + 1u) * ld.count) / B);
  device const ulong* tile_fg = tiled_bins + (ulong)fg * p.N_pad;
  const uint2 common = hist_tiled_accumulate(tile_fg, gh_buf, data_indices, common_bins, active_feats, p,
                                             a0, nfeat, start, end, impl_iota, tid, tg_size, tg_g, tg_h);

  device int* out_g = (B == 1u) ? hist_g : partial_g;
  device int* out_h = (B == 1u) ? hist_h : partial_h;
  if (tid < 256u) {
    for (uint df = 0u; df < nfeat; ++df) {
      const uint slot = df * 256u + (tid ^ ((common[df >> 2] >> ((df & 3u) * 8u)) & 0xFFu));
      int vg = atomic_load_explicit(&tg_g[slot], memory_order_relaxed);
      int vh = atomic_load_explicit(&tg_h[slot], memory_order_relaxed);
      ulong base_out;
      if (B == 1u) {
        base_out = ((ulong)ld.hist_slot * p.hist_stride + (a0 + df)) * 256ul + tid;
      } else {
        uint task_feat = leaf_idx * p.num_active + (a0 + df);
        base_out = ((ulong)task_feat * B + blk) * 256ul + tid;
      }
      out_g[base_out] = vg;
      out_h[base_out] = vh;
    }
  }
}

kernel void hist_tiled_8feat_packed16_i32(
    device const ulong* tiled_bins [[buffer(0)]],
    device const uint* packed_gh [[buffer(1)]],
    device const int* data_indices [[buffer(2)]],
    device const MetalHistLeafDesc* leaves [[buffer(3)]],
    device int* hist_g [[buffer(4)]],
    device int* hist_h [[buffer(5)]],
    device int* partial_g [[buffer(6)]],
    device int* partial_h [[buffer(7)]],
    device const MetalDevLevelState* lstate [[buffer(8)]],
    constant MetalHistDispatchParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup atomic_int tg_g[8 * 256];
  threadgroup atomic_int tg_h[8 * 256];
  for (uint k = tid; k < 2048u; k += tg_size) {
    atomic_store_explicit(&tg_g[k], 0, memory_order_relaxed);
    atomic_store_explicit(&tg_h[k], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint K = (p.num_leaves > 0u) ? p.num_leaves : lstate->K_compute;
  uint B = (p.num_leaves > 0u) ? p.blocks_per_task : lstate->blocks_per_task;
  uint impl_iota = (p.num_leaves > 0u) ? p.implicit_iota : lstate->implicit_iota;
  if (K == 0u || B == 0u) return;

  uint tg_task = tgid / B;
  uint blk = tgid % B;
  uint fg = tg_task / K;
  uint leaf_idx = tg_task % K;
  uint a0 = fg * 8u;
  if (a0 >= p.num_active) return;
  uint nfeat = min(8u, p.num_active - a0);

  MetalHistLeafDesc ld = leaves[leaf_idx];
  uint start = ld.begin + (uint)(((ulong)blk * ld.count) / B);
  uint end = ld.begin + (uint)(((ulong)(blk + 1u) * ld.count) / B);

  device const ulong* tile_fg = tiled_bins + (ulong)fg * p.N_pad;
  const bool ch = (p.const_hess != 0u);
  const bool by_pos = (p.gh_by_pos != 0u);

  uint stride2 = tg_size * 2u;
  uint i = start + tid;
  for (; i + tg_size < end; i += stride2) {
    uint row0 = (impl_iota != 0u) ? i : (uint)data_indices[i];
    uint row1 = (impl_iota != 0u) ? (i + tg_size) : (uint)data_indices[i + tg_size];
    uint pk0 = by_pos ? packed_gh[i] : packed_gh[row0];
    uint pk1 = by_pos ? packed_gh[i + tg_size] : packed_gh[row1];
    int g0 = (int)(short)(pk0 & 0xFFFFu);
    int g1 = (int)(short)(pk1 & 0xFFFFu);
    int h0 = ch ? 1 : (int)((pk0 - (uint)g0) >> 16);
    int h1 = ch ? 1 : (int)((pk1 - (uint)g1) >> 16);
    ulong b8_0 = tile_fg[row0];
    ulong b8_1 = tile_fg[row1];
    if (nfeat == 8u) {
      for (uint df = 0u; df < 8u; ++df) {
        uint b0 = df * 256u + (uint)((b8_0 >> (df * 8u)) & 0xFFUL);
        atomic_fetch_add_explicit(&tg_g[b0], g0, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[b0], h0, memory_order_relaxed);
        uint b1 = df * 256u + (uint)((b8_1 >> (df * 8u)) & 0xFFUL);
        atomic_fetch_add_explicit(&tg_g[b1], g1, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[b1], h1, memory_order_relaxed);
      }
    } else {
      for (uint df = 0u; df < nfeat; ++df) {
        uint b0 = df * 256u + (uint)((b8_0 >> (df * 8u)) & 0xFFUL);
        atomic_fetch_add_explicit(&tg_g[b0], g0, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[b0], h0, memory_order_relaxed);
        uint b1 = df * 256u + (uint)((b8_1 >> (df * 8u)) & 0xFFUL);
        atomic_fetch_add_explicit(&tg_g[b1], g1, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[b1], h1, memory_order_relaxed);
      }
    }
  }
  if (i < end) {
    uint row = (impl_iota != 0u) ? i : (uint)data_indices[i];
    uint pk = by_pos ? packed_gh[i] : packed_gh[row];
    int g = (int)(short)(pk & 0xFFFFu);
    int h = ch ? 1 : (int)((pk - (uint)g) >> 16);
    ulong b8 = tile_fg[row];
    for (uint df = 0u; df < nfeat; ++df) {
      uint b = df * 256u + (uint)((b8 >> (df * 8u)) & 0xFFUL);
      atomic_fetch_add_explicit(&tg_g[b], g, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[b], h, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device int* out_g = (B == 1u) ? hist_g : partial_g;
  device int* out_h = (B == 1u) ? hist_h : partial_h;
  if (tid < 256u) {
    for (uint df = 0u; df < nfeat; ++df) {
      int vg = atomic_load_explicit(&tg_g[df * 256u + tid], memory_order_relaxed);
      int vh = atomic_load_explicit(&tg_h[df * 256u + tid], memory_order_relaxed);
      ulong base_out;
      if (B == 1u) {
        base_out = ((ulong)ld.hist_slot * p.hist_stride + (a0 + df)) * 256ul + tid;
      } else {
        uint task_feat = leaf_idx * p.num_active + (a0 + df);
        base_out = ((ulong)task_feat * B + blk) * 256ul + tid;
      }
      out_g[base_out] = vg;
      out_h[base_out] = vh;
    }
  }
}

// Striped-tile 8-feat non-contiguous gather kernel (when 0.65 <= feature_fraction < 1.0)
kernel void hist_tiled_gather_8feat_i32(
    device const uchar* tiled_bins [[buffer(0)]],
    device const int2* gh_buf [[buffer(1)]],
    device const int* data_indices [[buffer(2)]],
    device const uint* active_feats [[buffer(3)]],
    device const MetalHistLeafDesc* leaves [[buffer(4)]],
    device int* hist_g [[buffer(5)]],
    device int* hist_h [[buffer(6)]],
    device int* partial_g [[buffer(7)]],
    device int* partial_h [[buffer(8)]],
    device const MetalDevLevelState* lstate [[buffer(9)]],
    constant MetalHistDispatchParams& p [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup atomic_int tg_g[8 * 256];
  threadgroup atomic_int tg_h[8 * 256];
  for (uint k = tid; k < 2048u; k += tg_size) {
    atomic_store_explicit(&tg_g[k], 0, memory_order_relaxed);
    atomic_store_explicit(&tg_h[k], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint K = (p.num_leaves > 0u) ? p.num_leaves : lstate->K_compute;
  uint B = (p.num_leaves > 0u) ? p.blocks_per_task : lstate->blocks_per_task;
  uint impl_iota = (p.num_leaves > 0u) ? p.implicit_iota : lstate->implicit_iota;
  if (K == 0u || B == 0u) return;

  uint tg_task = tgid / B;
  uint blk = tgid % B;
  uint fg = tg_task / K;
  uint leaf_idx = tg_task % K;
  uint a0 = fg * 8u;
  if (a0 >= p.num_active) return;
  uint nfeat = min(8u, p.num_active - a0);

  uint feats_local[8];
  for (uint df = 0u; df < nfeat; ++df) {
    feats_local[df] = active_feats[a0 + df];
  }

  MetalHistLeafDesc ld = leaves[leaf_idx];
  uint start = ld.begin + (uint)(((ulong)blk * ld.count) / B);
  uint end = ld.begin + (uint)(((ulong)(blk + 1u) * ld.count) / B);

  const bool ch = (p.const_hess != 0u);
  const bool by_pos = (p.gh_by_pos != 0u);
  for (uint i = start + tid; i < end; i += tg_size) {
    uint row = (impl_iota != 0u) ? i : (uint)data_indices[i];
    int2 gh = by_pos ? gh_buf[i] : gh_buf[row];
    int g = gh.x;
    int h = ch ? 1 : gh.y;
    for (uint df = 0u; df < nfeat; ++df) {
      uint f = feats_local[df];
      uint sfg = f >> 3;
      uint sdf = f & 7u;
      uint b = df * 256u + (uint)tiled_bins[((ulong)sfg * p.N_pad + row) * 8ul + sdf];
      atomic_fetch_add_explicit(&tg_g[b], g, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[b], h, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device int* out_g = (B == 1u) ? hist_g : partial_g;
  device int* out_h = (B == 1u) ? hist_h : partial_h;
  if (tid < 256u) {
    for (uint df = 0u; df < nfeat; ++df) {
      int vg = atomic_load_explicit(&tg_g[df * 256u + tid], memory_order_relaxed);
      int vh = atomic_load_explicit(&tg_h[df * 256u + tid], memory_order_relaxed);
      ulong base_out;
      if (B == 1u) {
        uint dst_f = (p.hist_stride == p.num_active) ? (a0 + df) : feats_local[df];
        base_out = ((ulong)ld.hist_slot * p.hist_stride + dst_f) * 256ul + tid;
      } else {
        uint task_feat = leaf_idx * p.num_active + (a0 + df);
        base_out = ((ulong)task_feat * B + blk) * 256ul + tid;
      }
      out_g[base_out] = vg;
      out_h[base_out] = vh;
    }
  }
}

kernel void reduce_partials_i32(
    device const int* partial_g [[buffer(0)]],
    device const int* partial_h [[buffer(1)]],
    device const uint* active_feats [[buffer(2)]],
    device const MetalHistLeafDesc* leaves [[buffer(3)]],
    device int* hist_g [[buffer(4)]],
    device int* hist_h [[buffer(5)]],
    device const MetalDevLevelState* lstate [[buffer(6)]],
    constant MetalHistDispatchParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  uint B = (p.num_leaves > 0u) ? p.blocks_per_task : lstate->blocks_per_task;
  if (B <= 1u) return;
  uint leaf_idx = tgid / p.num_active;
  uint act_idx = tgid % p.num_active;
  uint dst_f = (p.hist_stride == p.num_active) ? act_idx : active_feats[act_idx];
  uint slot = leaves[leaf_idx].hist_slot;
  int sg = 0;
  int sh = 0;
  ulong base = (ulong)tgid * B * 256ul + tid;
  for (uint b = 0u; b < B; ++b) {
    sg += partial_g[base + (ulong)b * 256ul];
    sh += partial_h[base + (ulong)b * 256ul];
  }
  ulong out_idx = ((ulong)slot * p.hist_stride + dst_f) * 256ul + tid;
  hist_g[out_idx] = sg;
  hist_h[out_idx] = sh;
}

// Vectorized 128-bit int4 subtraction (64 threads/TG -> 4 bins/thread)
kernel void hist_subtract_i32(
    device int* hist_g [[buffer(0)]],
    device int* hist_h [[buffer(1)]],
    device const uint* active_feats [[buffer(2)]],
    device const MetalSubPair* pairs [[buffer(3)]],
    constant uint& num_active [[buffer(4)]],
    constant uint& hist_stride [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  if (tid >= 64u) return;
  uint pair_idx = tgid / num_active;
  uint act_idx = tgid % num_active;
  uint dst_f = (hist_stride == num_active) ? act_idx : active_feats[act_idx];
  MetalSubPair sp = pairs[pair_idx];
  ulong p_base = ((ulong)sp.parent_slot * hist_stride + dst_f) * 64ul + tid;
  ulong s_base = ((ulong)sp.smaller_slot * hist_stride + dst_f) * 64ul + tid;
  device int4* pg4 = (device int4*)hist_g;
  device int4* ph4 = (device int4*)hist_h;
  pg4[p_base] -= pg4[s_base];
  ph4[p_base] -= ph4[s_base];
}

// ============================================================================
// 1B. INT64 HISTOGRAM KERNELS (fallback for > 2M rows, striped-tile layout)
// ============================================================================
inline void atomic_add_i64_tg(threadgroup atomic_uint* lo_arr,
                              threadgroup atomic_uint* hi_arr,
                              uint idx, int val) {
  uint uval = as_type<uint>(val);
  uint prev = atomic_fetch_add_explicit(&lo_arr[idx], uval, memory_order_relaxed);
  uint carry = (prev + uval < prev) ? 1u : 0u;
  uint hi_add = ((val < 0) ? 0xFFFFFFFFu : 0u) + carry;
  if (hi_add != 0u) {
    atomic_fetch_add_explicit(&hi_arr[idx], hi_add, memory_order_relaxed);
  }
}

kernel void hist_col_vec4_long(
    device const uchar* col_bins [[buffer(0)]],
    device const int2* gh_buf [[buffer(1)]],
    device const uint* active_feats [[buffer(2)]],
    device long* out_g [[buffer(3)]],
    device long* out_h [[buffer(4)]],
    constant MetalHistDispatchParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup atomic_uint tg_g_lo[256];
  threadgroup atomic_uint tg_g_hi[256];
  threadgroup atomic_uint tg_h_lo[256];
  threadgroup atomic_uint tg_h_hi[256];
  if (tid < 256u) {
    atomic_store_explicit(&tg_g_lo[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_g_hi[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_h_lo[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_h_hi[tid], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint act_idx = tgid / p.blocks_per_task;
  uint blk = tgid % p.blocks_per_task;
  uint feat = active_feats[act_idx];
  uint n4 = p.total_N / 4u;
  uint start4 = (uint)(((ulong)blk * n4) / p.blocks_per_task);
  uint end4 = (uint)(((ulong)(blk + 1u) * n4) / p.blocks_per_task);
  device const uchar* col = col_bins + (ulong)feat * p.N_pad;
  device const uint* col4 = (device const uint*)col;
  device const int4* gh4 = (device const int4*)gh_buf;
  const bool ch = (p.const_hess != 0u);

  for (uint i = start4 + tid; i < end4; i += tg_size) {
    uint b4 = col4[i];
    int4 v0 = gh4[2u * i];
    int4 v1 = gh4[2u * i + 1u];
    atomic_add_i64_tg(tg_g_lo, tg_g_hi, b4 & 0xFFu, v0.x);
    atomic_add_i64_tg(tg_h_lo, tg_h_hi, b4 & 0xFFu, ch ? 1 : v0.y);
    atomic_add_i64_tg(tg_g_lo, tg_g_hi, (b4 >> 8) & 0xFFu, v0.z);
    atomic_add_i64_tg(tg_h_lo, tg_h_hi, (b4 >> 8) & 0xFFu, ch ? 1 : v0.w);
    atomic_add_i64_tg(tg_g_lo, tg_g_hi, (b4 >> 16) & 0xFFu, v1.x);
    atomic_add_i64_tg(tg_h_lo, tg_h_hi, (b4 >> 16) & 0xFFu, ch ? 1 : v1.y);
    atomic_add_i64_tg(tg_g_lo, tg_g_hi, b4 >> 24, v1.z);
    atomic_add_i64_tg(tg_h_lo, tg_h_hi, b4 >> 24, ch ? 1 : v1.w);
  }
  if (blk + 1u == p.blocks_per_task) {
    uint tail_start = n4 * 4u;
    uint i = tail_start + tid;
    if (i < p.total_N) {
      uint b = (uint)col[i];
      int2 gh = gh_buf[i];
      atomic_add_i64_tg(tg_g_lo, tg_g_hi, b, gh.x);
      atomic_add_i64_tg(tg_h_lo, tg_h_hi, b, ch ? 1 : gh.y);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 256u) {
    ulong out_idx;
    if (p.blocks_per_task == 1u) {
      uint dst_f = (p.hist_stride == p.num_active) ? act_idx : feat;
      out_idx = (ulong)dst_f * 256ul + tid;
    } else {
      out_idx = ((ulong)act_idx * p.blocks_per_task + blk) * 256ul + tid;
    }
    uint glo = atomic_load_explicit(&tg_g_lo[tid], memory_order_relaxed);
    uint ghi = atomic_load_explicit(&tg_g_hi[tid], memory_order_relaxed);
    uint hlo = atomic_load_explicit(&tg_h_lo[tid], memory_order_relaxed);
    uint hhi = atomic_load_explicit(&tg_h_hi[tid], memory_order_relaxed);
    out_g[out_idx] = (long)(((ulong)ghi << 32) | (ulong)glo);
    out_h[out_idx] = (long)(((ulong)hhi << 32) | (ulong)hlo);
  }
}

kernel void hist_tiled_8feat_long(
    device const uchar* tiled_bins [[buffer(0)]],
    device const int2* gh_buf [[buffer(1)]],
    device const int* data_indices [[buffer(2)]],
    device const uint* active_feats [[buffer(3)]],
    device const MetalHistLeafDesc* leaves [[buffer(4)]],
    device long* out_g [[buffer(5)]],
    device long* out_h [[buffer(6)]],
    constant MetalHistDispatchParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  // 4 features per pass * 256 bins * 4 atomic_uint (lo/hi g/h) = 16 KB TG memory,
  // zero flush barriers, full 64-bit exact two's-complement accumulation!
  threadgroup atomic_uint tg_g_lo[4 * 256];
  threadgroup atomic_uint tg_g_hi[4 * 256];
  threadgroup atomic_uint tg_h_lo[4 * 256];
  threadgroup atomic_uint tg_h_hi[4 * 256];

  uint K = p.num_leaves;
  uint tg_task = tgid / p.blocks_per_task;
  uint blk = tgid % p.blocks_per_task;
  uint fg = tg_task / K;
  uint leaf_idx = tg_task % K;
  uint a0 = fg * 8u;
  uint nfeat = min(8u, p.num_active - a0);
  bool contig = (p.hist_stride == p.num_active);
  const bool ch = (p.const_hess != 0u);
  uint feats_local[8];
  for (uint df = 0u; df < nfeat; ++df) {
    feats_local[df] = contig ? (a0 + df) : active_feats[a0 + df];
  }

  MetalHistLeafDesc ld = leaves[leaf_idx];
  uint start = ld.begin + (uint)(((ulong)blk * ld.count) / p.blocks_per_task);
  uint end = ld.begin + (uint)(((ulong)(blk + 1u) * ld.count) / p.blocks_per_task);

  for (uint pass = 0u; pass < 2u; ++pass) {
    uint df_start = pass * 4u;
    if (df_start >= nfeat) break;
    uint df_cnt = min(4u, nfeat - df_start);
    for (uint k = tid; k < df_cnt * 256u; k += tg_size) {
      atomic_store_explicit(&tg_g_lo[k], 0u, memory_order_relaxed);
      atomic_store_explicit(&tg_g_hi[k], 0u, memory_order_relaxed);
      atomic_store_explicit(&tg_h_lo[k], 0u, memory_order_relaxed);
      atomic_store_explicit(&tg_h_hi[k], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = start + tid; i < end; i += tg_size) {
      uint row = (p.implicit_iota != 0u) ? i : (uint)data_indices[i];
      int2 gh = gh_buf[row];
      int hv = ch ? 1 : gh.y;
      if (contig) {
        ulong b8 = ((device const ulong*)tiled_bins)[(ulong)fg * p.N_pad + row];
        for (uint d = 0u; d < df_cnt; ++d) {
          uint df = df_start + d;
          uint b = d * 256u + (uint)((b8 >> (df * 8u)) & 0xFFUL);
          atomic_add_i64_tg(tg_g_lo, tg_g_hi, b, gh.x);
          atomic_add_i64_tg(tg_h_lo, tg_h_hi, b, hv);
        }
      } else {
        for (uint d = 0u; d < df_cnt; ++d) {
          uint df = df_start + d;
          uint f = feats_local[df];
          uint b = d * 256u + (uint)tiled_bins[((ulong)(f >> 3) * p.N_pad + row) * 8ul + (f & 7u)];
          atomic_add_i64_tg(tg_g_lo, tg_g_hi, b, gh.x);
          atomic_add_i64_tg(tg_h_lo, tg_h_hi, b, hv);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256u) {
      for (uint d = 0u; d < df_cnt; ++d) {
        uint df = df_start + d;
        ulong base_out;
        if (p.blocks_per_task == 1u) {
          uint dst_f = contig ? (a0 + df) : feats_local[df];
          base_out = ((ulong)ld.hist_slot * p.hist_stride + dst_f) * 256ul + tid;
        } else {
          uint task_feat = leaf_idx * p.num_active + (a0 + df);
          base_out = ((ulong)task_feat * p.blocks_per_task + blk) * 256ul + tid;
        }
        uint idx = d * 256u + tid;
        uint glo = atomic_load_explicit(&tg_g_lo[idx], memory_order_relaxed);
        uint ghi = atomic_load_explicit(&tg_g_hi[idx], memory_order_relaxed);
        uint hlo = atomic_load_explicit(&tg_h_lo[idx], memory_order_relaxed);
        uint hhi = atomic_load_explicit(&tg_h_hi[idx], memory_order_relaxed);
        out_g[base_out] = (long)(((ulong)ghi << 32) | (ulong)glo);
        out_h[base_out] = (long)(((ulong)hhi << 32) | (ulong)hlo);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void reduce_partials_long(
    device const long* partial_g [[buffer(0)]],
    device const long* partial_h [[buffer(1)]],
    device const uint* active_feats [[buffer(2)]],
    device const MetalHistLeafDesc* leaves [[buffer(3)]],
    device long* hist_g [[buffer(4)]],
    device long* hist_h [[buffer(5)]],
    constant MetalHistDispatchParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  uint leaf_idx = tgid / p.num_active;
  uint act_idx = tgid % p.num_active;
  uint dst_f = (p.hist_stride == p.num_active) ? act_idx : active_feats[act_idx];
  uint slot = leaves[leaf_idx].hist_slot;
  long sg = 0L;
  long sh = 0L;
  ulong base = (ulong)tgid * p.blocks_per_task * 256ul + tid;
  for (uint b = 0u; b < p.blocks_per_task; ++b) {
    sg += partial_g[base + (ulong)b * 256ul];
    sh += partial_h[base + (ulong)b * 256ul];
  }
  ulong out_idx = ((ulong)slot * p.hist_stride + dst_f) * 256ul + tid;
  hist_g[out_idx] = sg;
  hist_h[out_idx] = sh;
}

kernel void hist_subtract_long(
    device long* hist_g [[buffer(0)]],
    device long* hist_h [[buffer(1)]],
    device const uint* active_feats [[buffer(2)]],
    device const MetalSubPair* pairs [[buffer(3)]],
    constant uint& num_active [[buffer(4)]],
    constant uint& hist_stride [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  uint pair_idx = tgid / num_active;
  uint act_idx = tgid % num_active;
  uint dst_f = (hist_stride == num_active) ? act_idx : active_feats[act_idx];
  MetalSubPair sp = pairs[pair_idx];
  ulong p_idx = ((ulong)sp.parent_slot * hist_stride + dst_f) * 256ul + tid;
  ulong s_idx = ((ulong)sp.smaller_slot * hist_stride + dst_f) * 256ul + tid;
  hist_g[p_idx] -= hist_g[s_idx];
  hist_h[p_idx] -= hist_h[s_idx];
}

// ============================================================================
// 2. DOUBLE-DOUBLE + SIMDGROUP SPLIT FINDER + PER-LEAF ARGMAX REDUCTION
// ============================================================================

struct dd {
  float hi;
  float lo;
};

inline dd dd_make(float x) {
  return {x, 0.0f};
}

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

// Round a non-negative double-double to uint with ~48-bit precision (exact across all int32 row counts).
inline uint round_dd_nonneg(dd x) {
  if (x.hi <= 0.0f && (x.hi + x.lo) <= 0.0f) return 0u;
  long hi_i = (long)x.hi;
  float rem = (x.hi - (float)hi_i) + x.lo;
  long r = hi_i + (long)floor(rem + 0.5f);
  return (r > 0L) ? (uint)r : 0u;
}

inline bool dd_gt(dd a, dd b) {
  return (a.hi > b.hi) || (a.hi == b.hi && a.lo > b.lo);
}

inline bool dd_ge(dd a, dd b) {
  return (a.hi > b.hi) || (a.hi == b.hi && a.lo >= b.lo);
}

inline dd dd_min(dd a, dd b) {
  return dd_gt(a, b) ? b : a;
}

inline dd dd_max(dd a, dd b) {
  return dd_gt(a, b) ? a : b;
}

inline dd dd_clamp(dd x, dd lo, dd hi) {
  if (dd_gt(lo, x)) return lo;
  if (dd_gt(x, hi)) return hi;
  return x;
}

inline dd dd_neg(dd a) {
  return {-a.hi, -a.lo};
}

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

inline dd dd_leaf_gain(dd sum_g, dd sum_h, float l1, float l2,
                        float max_delta, float path_smooth,
                        uint cnt, dd parent_out) {
  if (max_delta <= 0.0f && path_smooth <= 1e-15f) {
    dd g = (l1 > 0.0f) ? dd_threshold_l1(sum_g, l1) : sum_g;
    dd denom = dd_add(sum_h, dd_make(l2));
    if (denom.hi <= 0.0f) denom = {1e-15f, 0.0f};
    return dd_div(dd_mul(g, g), denom);
  }
  dd out = dd_leaf_output(sum_g, sum_h, l1, l2, max_delta, path_smooth, cnt, parent_out);
  return dd_leaf_gain_given_output(sum_g, sum_h, l1, l2, out);
}

// What a split gains over its parent. Differences within the rounding error of the two terms are none: a step limit,
// for one, can give both children the output of their parent, and the sign of what is left then means nothing.
inline dd net_split_gain(dd raw, dd shift) {
  const dd net = dd_sub(raw, shift);
  if (abs(net.hi) <= 0x1p-42f * abs(shift.hi)) return {0.0f, 0.0f};
  return net;
}

inline long sg_shuffle_up_long(long v, ushort delta) {
  return as_type<long>(simd_shuffle_up(as_type<uint2>(v), delta));
}

inline long sg_shuffle_long(long v, ushort lane) {
  return as_type<long>(simd_shuffle(as_type<uint2>(v), lane));
}

inline float f32_threshold_l1(float s, float l1) {
  float ab = abs(s) - l1;
  return (ab > 0.0f) ? ((s < 0.0f) ? -ab : ab) : 0.0f;
}

inline float f32_leaf_output(float sum_g, float sum_h, float l1, float l2,
                             float max_delta, float path_smooth,
                             uint cnt, float parent_out) {
  float g = (l1 > 0.0f) ? f32_threshold_l1(sum_g, l1) : sum_g;
  float denom = max(sum_h + l2, 1e-15f);
  float ret = -g / denom;
  if (max_delta > 0.0f) {
    ret = clamp(ret, -max_delta, max_delta);
  }
  if (path_smooth > 1e-15f) {
    float ratio = (float)cnt / path_smooth;
    ret = (ret * ratio + parent_out) / (ratio + 1.0f);
  }
  return ret;
}

inline float f32_leaf_gain_given_output(float sum_g, float sum_h, float l1, float l2, float out) {
  float g = (l1 > 0.0f) ? f32_threshold_l1(sum_g, l1) : sum_g;
  float denom = max(sum_h + l2, 1e-15f);
  return -(2.0f * g * out + denom * out * out);
}

inline float f32_leaf_gain(float sum_g, float sum_h, float l1, float l2,
                           float max_delta, float path_smooth,
                           uint cnt, float parent_out) {
  float g = (l1 > 0.0f) ? f32_threshold_l1(sum_g, l1) : sum_g;
  float denom = max(sum_h + l2, 1e-15f);
  if (max_delta <= 0.0f && path_smooth <= 1e-15f) {
    return (g * g) / denom;
  }
  float ret = f32_leaf_output(sum_g, sum_h, l1, l2, max_delta, path_smooth, cnt, parent_out);
  return -(2.0f * g * ret + denom * ret * ret);
}

inline float compute_mono_penalty(uint depth, float penalization) {
  if (penalization <= 0.0f) return 1.0f;
  const float kEps = 1e-15f;
  if (penalization >= (float)(depth + 1u)) return kEps;
  if (penalization <= 1.0f) return 1.0f - penalization * exp2(-(float)depth) + kEps;
  return 1.0f - exp2(penalization - 1.0f - (float)depth) + kEps;
}

inline ulong splitmix64_gpu(ulong x) {
  ulong z = x + 0x9e3779b97f4a7c15ul;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ul;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebul;
  return z ^ (z >> 31);
}

inline uint extra_trees_rand_bin(uint extra_seed, uint tree_ctr_lo, uint tree_ctr_hi,
                                 uint leaf_id, uint inner_feat, uint upper_bound) {
  if (upper_bound <= 1u) return 0u;
  ulong tc = ((ulong)tree_ctr_hi << 32) | (ulong)tree_ctr_lo;
  ulong h = (ulong)extra_seed * 0x9e3779b97f4a7c15ul;
  h ^= tc * 0xbf58476d1ce4e5b9ul;
  h ^= (ulong)(leaf_id + 1u) * 0x94d049bb133111ebul;
  h ^= (ulong)(inner_feat + 1u) * 0xd6e8feb86659fd93ul;
  ulong r = splitmix64_gpu(h);
  return (uint)(r % (ulong)upper_bound);
}

// Tie-break order matching CPU FeatureHistogram::FindBestThresholdNumericalDispatch:
// - default_left=true (dl=1) runs first (strict '>' to replace), so dl=1 beats dl=0.
// - Within REVERSE=true (dl=1, or missing_mode==3 where CPU scans REVERSE=true), highest bin wins.
// - Within REVERSE=false (dl=0 && missing_mode<=1), lowest bin wins.
inline bool numerical_split_tie_better(uint cand_bin, uint cand_dl,
                                       uint best_bin, uint best_dl,
                                       uint missing_mode) {
  if (cand_dl != best_dl) return cand_dl > best_dl;
  bool reverse_scan = (cand_dl != 0u) || (missing_mode == 3u);
  return reverse_scan ? (cand_bin > best_bin) : (cand_bin < best_bin);
}

inline void eval_numerical_split_sg_i32(
    thread int* g,
    thread int* h,
    MetalFeatMeta fm,
    MetalSplitLeafDesc ld,
    constant MetalSplitDispatchParams& p,
    uint lane,
    device MetalSplitOut* out_ptr)
{
  int lg = 0, lh = 0;
  for (uint k = 0u; k < 8u; ++k) {
    uint b = lane * 8u + k;
    if (b >= fm.num_bin) {
      g[k] = 0;
      h[k] = 0;
    }
    lg += g[k];
    lh += h[k];
  }

  int ex_g = simd_prefix_exclusive_sum(lg);
  int ex_h = simd_prefix_exclusive_sum(lh);
  long tot_g_i = (long)simd_shuffle(ex_g + lg, 31u);
  long tot_h_i = (long)simd_shuffle(ex_h + lh, 31u);

  float inv_g_f = p.inv_scale_g_hi;
  float inv_h_f = p.inv_scale_h_hi;
  dd cnt_factor_dd = (tot_h_i > 0L)
      ? dd_div(dd_from_long((long)ld.num_data), dd_from_long(tot_h_i))
      : dd{0.0f, 0.0f};

  uint special_bin = (fm.missing_mode == 0u) ? fm.default_bin : (fm.num_bin - 1u);
  ushort sp_lane = (ushort)(special_bin >> 3);
  uint sp_k = special_bin & 7u;
  int sp_g_cand = 0, sp_h_cand = 0;
  if (lane == sp_lane) {
    sp_g_cand = g[sp_k];
    sp_h_cand = h[sp_k];
  }
  long sp_g = (long)simd_shuffle(sp_g_cand, sp_lane);
  long sp_h = (long)simd_shuffle(sp_h_cand, sp_lane);

  const bool l2_only = (p.lambda_l1 <= 0.0f && p.max_delta_step <= 0.0f && p.path_smooth <= 1e-15f);
  const float par_out_f = ld.parent_out_hi;
  const bool use_mc = (p.use_monotone != 0u);
  const dd min_out = {ld.min_out_hi, ld.min_out_lo};
  const dd max_out = {ld.max_out_hi, ld.max_out_lo};
  if (use_mc && dd_gt(min_out, max_out)) {
    if (lane == 0u) {
      *out_ptr = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, tot_g_i, tot_h_i};
    }
    return;
  }
  const float min_f = ld.min_out_hi;
  const float max_f = ld.max_out_hi;
  const dd inv_g_mc = {p.inv_scale_g_hi, p.inv_scale_g_lo};
  const dd inv_h_mc = {p.inv_scale_h_hi, p.inv_scale_h_lo};
  const dd par_out_mc = {ld.parent_out_hi, ld.parent_out_lo};
  const bool use_et = (p.use_extra_trees != 0u);
  const uint rand_bin = use_et
      ? extra_trees_rand_bin(p.extra_seed, p.tree_ctr_lo, p.tree_ctr_hi,
                             ld.leaf_id, fm.inner_feat, (fm.num_bin > 2u) ? (fm.num_bin - 2u) : 1u)
      : 0u;

  float best_gain = -1e30f;
  uint best_bin = 0u;
  uint best_def_left = (fm.missing_mode != 3u) ? 1u : 0u;
  uint best_lcnt = 0u;
  long best_lg = 0L;
  long best_lh = 0L;
  bool any_found = false;

  long run_g = (long)ex_g;
  long run_h = (long)ex_h;

  for (uint k = 0u; k < 8u; ++k) {
    run_g += (long)g[k];
    run_h += (long)h[k];
    uint bin = lane * 8u + k;
    if (bin + 1u >= fm.num_bin) continue;
    if (use_et && bin != rand_bin) continue;

    // Evaluate both directions for missing_mode <= 1 even when the missing bin is empty,
    // because reverse (right-rounded) and forward (left-rounded) counts can differ at half-row ties.
    uint num_dirs = (fm.missing_mode <= 1u) ? 2u : 1u;
    for (uint dir = 0u; dir < num_dirs; ++dir) {
      bool def_left = (fm.missing_mode <= 1u) ? (dir == 0u) : (fm.missing_mode == 2u);
      long lg_cand = run_g;
      long lh_cand = run_h;

      if (fm.missing_mode == 0u) {
        if (def_left) {
          if (bin + 1u == fm.default_bin) continue;
          if (bin < fm.default_bin) {
            lg_cand += sp_g;
            lh_cand += sp_h;
          }
        } else {
          if (bin == fm.default_bin) continue;
          if (bin > fm.default_bin) {
            lg_cand -= sp_g;
            lh_cand -= sp_h;
          }
        }
      } else if (fm.missing_mode == 1u) {
        if (def_left ? (bin + 2u >= fm.num_bin) : (bin + 1u >= fm.num_bin)) continue;
        if (def_left) {
          lg_cand += sp_g;
          lh_cand += sp_h;
        }
      } else if (fm.missing_mode == 3u) {
        if (bin + 1u >= fm.num_bin) continue;
      }

      long rg_cand = tot_g_i - lg_cand;
      long rh_cand = tot_h_i - lh_cand;
      uint lcnt_cand, rcnt_cand;
      // Match CPU scan direction: REVERSE (right-rounded) for def_left or missing_mode==3.
      if (def_left || fm.missing_mode == 3u) {
        rcnt_cand = round_dd_nonneg(dd_mul(dd_from_long(rh_cand), cnt_factor_dd));
        lcnt_cand = (ld.num_data > rcnt_cand) ? (ld.num_data - rcnt_cand) : 0u;
      } else {
        lcnt_cand = round_dd_nonneg(dd_mul(dd_from_long(lh_cand), cnt_factor_dd));
        rcnt_cand = (ld.num_data > lcnt_cand) ? (ld.num_data - lcnt_cand) : 0u;
      }
      if (lcnt_cand < p.min_data_in_leaf || rcnt_cand < p.min_data_in_leaf) continue;
      float lh_f = (float)lh_cand * inv_h_f + 1e-15f;
      float rh_f = (float)rh_cand * inv_h_f + 1e-15f;
      if (lh_f < p.min_sum_hessian || rh_f < p.min_sum_hessian) continue;

      float lg_f = (float)lg_cand * inv_g_f;
      float rg_f = (float)rg_cand * inv_g_f;
      float raw_gain;
      if (use_mc) {
        float lout_f, rout_f;
        if (fm.monotone_type != 0) {
          // Exact dd check using integer-subtracted right sums prevents both false
          // rejections (catastrophic f32 cancellation) and false acceptances that
          // would discard valid runner-up splits at lane-0 verification.
          dd lg_d = dd_mul(dd_from_long(lg_cand), inv_g_mc);
          dd lh_d = dd_add(dd_mul(dd_from_long(lh_cand), inv_h_mc), {0.0f, 1e-15f});
          dd rg_d = dd_mul(dd_from_long(rg_cand), inv_g_mc);
          dd rh_d = dd_add(dd_mul(dd_from_long(rh_cand), inv_h_mc), {0.0f, 1e-15f});
          dd lout_d = dd_clamp(
              dd_leaf_output(lg_d, lh_d, p.lambda_l1, p.lambda_l2,
                             p.max_delta_step, p.path_smooth, lcnt_cand, par_out_mc),
              min_out, max_out);
          dd rout_d = dd_clamp(
              dd_leaf_output(rg_d, rh_d, p.lambda_l1, p.lambda_l2,
                             p.max_delta_step, p.path_smooth, rcnt_cand, par_out_mc),
              min_out, max_out);
          if ((fm.monotone_type > 0 && dd_gt(lout_d, rout_d)) ||
              (fm.monotone_type < 0 && dd_gt(rout_d, lout_d))) {
            continue;
          }
          lout_f = lout_d.hi;
          rout_f = rout_d.hi;
        } else {
          lout_f = clamp(f32_leaf_output(lg_f, lh_f, p.lambda_l1, p.lambda_l2,
                                         p.max_delta_step, p.path_smooth, lcnt_cand, par_out_f),
                         min_f, max_f);
          rout_f = clamp(f32_leaf_output(rg_f, rh_f, p.lambda_l1, p.lambda_l2,
                                         p.max_delta_step, p.path_smooth, rcnt_cand, par_out_f),
                         min_f, max_f);
        }
        raw_gain = f32_leaf_gain_given_output(lg_f, lh_f, p.lambda_l1, p.lambda_l2, lout_f) +
                   f32_leaf_gain_given_output(rg_f, rh_f, p.lambda_l1, p.lambda_l2, rout_f);
        if (isnan(raw_gain)) continue;
      } else {
        if (l2_only) {
          raw_gain = (lg_f * lg_f) / max(lh_f + p.lambda_l2, 1e-15f) +
                     (rg_f * rg_f) / max(rh_f + p.lambda_l2, 1e-15f);
        } else {
          raw_gain = f32_leaf_gain(lg_f, lh_f, p.lambda_l1, p.lambda_l2,
                                   p.max_delta_step, p.path_smooth, lcnt_cand, par_out_f) +
                     f32_leaf_gain(rg_f, rh_f, p.lambda_l1, p.lambda_l2,
                                   p.max_delta_step, p.path_smooth, rcnt_cand, par_out_f);
        }
      }

      uint dl_u = def_left ? 1u : 0u;
      bool take = false;
      if (!any_found || raw_gain > best_gain) {
        take = true;
      } else if (raw_gain == best_gain) {
        if (numerical_split_tie_better(bin, dl_u, best_bin, best_def_left, fm.missing_mode)) take = true;
      }
      if (take) {
        any_found = true;
        best_gain = raw_gain;
        best_bin = bin;
        best_def_left = dl_u;
        best_lcnt = lcnt_cand;
        best_lg = lg_cand;
        best_lh = lh_cand;
      }
    }
  }

  for (ushort mask = 16u; mask >= 1u; mask >>= 1) {
    float og = simd_shuffle_xor(best_gain, mask);
    uint ob = simd_shuffle_xor(best_bin, mask);
    uint odl = simd_shuffle_xor(best_def_left, mask);
    uint ocnt = simd_shuffle_xor(best_lcnt, mask);
    long olg = as_type<long>(simd_shuffle_xor(as_type<uint2>(best_lg), mask));
    long olh = as_type<long>(simd_shuffle_xor(as_type<uint2>(best_lh), mask));
    uint oany = simd_shuffle_xor(any_found ? 1u : 0u, mask);
    if (oany != 0u) {
      bool take = false;
      if (!any_found || og > best_gain) {
        take = true;
      } else if (og == best_gain) {
        if (numerical_split_tie_better(ob, odl, best_bin, best_def_left, fm.missing_mode)) take = true;
      }
      if (take) {
        any_found = true;
        best_gain = og;
        best_bin = ob;
        best_def_left = odl;
        best_lcnt = ocnt;
        best_lg = olg;
        best_lh = olh;
      }
    }
  }

  if (lane == 0u) {
    if (any_found) {
      dd inv_g = {p.inv_scale_g_hi, p.inv_scale_g_lo};
      dd inv_h = {p.inv_scale_h_hi, p.inv_scale_h_lo};
      dd tot_g_d = dd_mul(dd_from_long(tot_g_i), inv_g);
      dd tot_h_eff = dd_add(dd_mul(dd_from_long(tot_h_i), inv_h), {0.0f, 2e-15f});
      dd parent_out = {ld.parent_out_hi, ld.parent_out_lo};
      dd min_gain_shift = dd_add(
          dd_leaf_gain(tot_g_d, tot_h_eff, p.lambda_l1, p.lambda_l2,
                       p.max_delta_step, p.path_smooth, ld.num_data, parent_out),
          dd_make(p.min_gain_to_split));
      dd lg_d = dd_mul(dd_from_long(best_lg), inv_g);
      dd lh_d = dd_add(dd_mul(dd_from_long(best_lh), inv_h), {0.0f, 1e-15f});
      dd rg_d = dd_mul(dd_from_long(tot_g_i - best_lg), inv_g);
      dd rh_d = dd_add(dd_mul(dd_from_long(tot_h_i - best_lh), inv_h), {0.0f, 1e-15f});
      uint rcnt_win = ld.num_data - best_lcnt;
      dd gain_raw;
      if (use_mc) {
        dd lout_d = dd_clamp(
            dd_leaf_output(lg_d, lh_d, p.lambda_l1, p.lambda_l2,
                           p.max_delta_step, p.path_smooth, best_lcnt, parent_out),
            min_out, max_out);
        dd rout_d = dd_clamp(
            dd_leaf_output(rg_d, rh_d, p.lambda_l1, p.lambda_l2,
                           p.max_delta_step, p.path_smooth, rcnt_win, parent_out),
            min_out, max_out);
        if ((fm.monotone_type > 0 && dd_gt(lout_d, rout_d)) ||
            (fm.monotone_type < 0 && dd_gt(rout_d, lout_d))) {
          *out_ptr = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, tot_g_i, tot_h_i};
          return;
        }
        gain_raw = dd_add(
            dd_leaf_gain_given_output(lg_d, lh_d, p.lambda_l1, p.lambda_l2, lout_d),
            dd_leaf_gain_given_output(rg_d, rh_d, p.lambda_l1, p.lambda_l2, rout_d));
      } else {
        gain_raw = dd_add(
            dd_leaf_gain(lg_d, lh_d, p.lambda_l1, p.lambda_l2,
                         p.max_delta_step, p.path_smooth, best_lcnt, parent_out),
            dd_leaf_gain(rg_d, rh_d, p.lambda_l1, p.lambda_l2,
                         p.max_delta_step, p.path_smooth, rcnt_win, parent_out));
      }
      dd net_gain = net_split_gain(gain_raw, min_gain_shift);
      dd pen = dd_mul(net_gain, dd_make(fm.penalty));
      if (use_mc && fm.monotone_type != 0) {
        pen = dd_mul(pen, dd_make(ld.mono_penalty));
      }
      uint bf = (best_bin & 0xFFFFu) | ((best_def_left & 1u) << 16) | (1u << 17);
      *out_ptr = {pen.hi, pen.lo, bf, best_lcnt, best_lg, best_lh, tot_g_i, tot_h_i};
    } else {
      *out_ptr = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, tot_g_i, tot_h_i};
    }
  }
}

// eval_numerical_split_sg_i32 for the common case: no monotone constraints, extra trees or path
// smoothing. Same results, much less work per bin: every partial sum of an int32 histogram fits in an
// int (the quantization bounds sum_i |q_i|), and the exact row count is only computed for the winner
// and for bins that are close to min_data_in_leaf.
inline uint exact_scan_count(int q_hess, dd cnt_factor) {
  return round_dd_nonneg(dd_mul(dd_from_long((long)q_hess), cnt_factor));
}

// MetalSplitOut::bin_and_flag: gain_hi is the single-precision gain before the parent's gain and penalties
constant uint kSplitGainDeferred = 1u << 18;

inline dd exact_split_gain(MetalSplitLeafDesc ld, constant MetalSplitDispatchParams& p, long left_g, long left_h,
                           long tot_g, long tot_h, uint left_count, float penalty) {
  const float l2 = p.lambda_l2;
  const dd inv_g_d = {p.inv_scale_g_hi, p.inv_scale_g_lo};
  const dd inv_h_d = {p.inv_scale_h_hi, p.inv_scale_h_lo};
  const dd parent_out = {ld.parent_out_hi, ld.parent_out_lo};
  const dd tot_g_d = dd_mul(dd_from_long(tot_g), inv_g_d);
  const dd tot_h_d = dd_add(dd_mul(dd_from_long(tot_h), inv_h_d), {0.0f, 2e-15f});
  const dd shift = dd_add(
      dd_leaf_gain(tot_g_d, tot_h_d, p.lambda_l1, l2, p.max_delta_step, 0.0f, ld.num_data, parent_out),
      dd_make(p.min_gain_to_split));
  const dd lg_d = dd_mul(dd_from_long(left_g), inv_g_d);
  const dd lh_d = dd_add(dd_mul(dd_from_long(left_h), inv_h_d), {0.0f, 1e-15f});
  const dd rg_d = dd_mul(dd_from_long(tot_g - left_g), inv_g_d);
  const dd rh_d = dd_add(dd_mul(dd_from_long(tot_h - left_h), inv_h_d), {0.0f, 1e-15f});
  const dd raw = dd_add(
      dd_leaf_gain(lg_d, lh_d, p.lambda_l1, l2, p.max_delta_step, 0.0f, left_count, parent_out),
      dd_leaf_gain(rg_d, rh_d, p.lambda_l1, l2, p.max_delta_step, 0.0f, ld.num_data - left_count, parent_out));
  return dd_mul(net_split_gain(raw, shift), dd_make(penalty));
}

inline void eval_numerical_split_fast_sg_i32(
    thread int* g,
    thread int* h,
    MetalFeatMeta fm,
    MetalSplitLeafDesc ld,
    constant MetalSplitDispatchParams& p,
    uint lane,
    device MetalSplitOut* out_ptr)
{
  const uint nb = fm.num_bin;
  const uint mode = fm.missing_mode;
  int lg = 0, lh = 0;
  uint nz_mask = 0u;
  for (uint k = 0u; k < 8u; ++k) {
    const bool used = lane * 8u + k < nb;
    g[k] = used ? g[k] : 0;
    h[k] = used ? h[k] : 0;
    if (g[k] != 0 || h[k] != 0) nz_mask |= (1u << k);
    lg += g[k];
    lh += h[k];
  }
  const uint next_nz0 = simd_shuffle_down(nz_mask & 1u, 1u);
  const uint next_mask = (nz_mask >> 1) | ((lane < 31u ? next_nz0 : 0u) << 7);
  int run_g = simd_prefix_exclusive_sum(lg);
  int run_h = simd_prefix_exclusive_sum(lh);
  const int tot_g = simd_shuffle(run_g + lg, 31u);
  const int tot_h = simd_shuffle(run_h + lh, 31u);

  int sp_g = 0, sp_h = 0;
  if (mode <= 1u) {
    const uint special_bin = (mode == 0u) ? fm.default_bin : (nb - 1u);
    const ushort sp_lane = (ushort)(special_bin >> 3);
    const uint sp_k = special_bin & 7u;
    sp_g = simd_shuffle(lane == sp_lane ? g[sp_k] : 0, sp_lane);
    sp_h = simd_shuffle(lane == sp_lane ? h[sp_k] : 0, sp_lane);
  }

  const float inv_g = p.inv_scale_g_hi;
  const float inv_h = p.inv_scale_h_hi;
  const float l2 = p.lambda_l2;
  const bool l2_only = (p.lambda_l1 <= 0.0f && p.max_delta_step <= 0.0f);
  const float n_f = (float)ld.num_data;
  const float cnt_f = (tot_h > 0) ? n_f / (float)tot_h : 0.0f;
  const float min_cnt = (float)p.min_data_in_leaf + 2.0f;
  // Sums of a constant Hessian are row counts. Other leaves estimate the count from the Hessian's share.
  const bool unit_hess = tot_h == (int)ld.num_data;
  const dd factor = (unit_hess || tot_h <= 0)
                        ? dd{0.0f, 0.0f}
                        : dd_div(dd_from_long((long)ld.num_data), dd_from_long((long)tot_h));

  // (gain, key): the key orders ties as numerical_split_tie_better does.
  float best_gain = -INFINITY;
  uint best_key = 0u;
  int best_lg = 0;
  int best_lh = 0;
  // When Hessians are unit counts and the missing/default bin is empty, dir == 0 (default_left=true, dl=1) matches
  // dir == 1 on all interior bins (including exact_scan_count) and strictly dominates on tie-break key.
  const bool sp_empty = (sp_g == 0 && sp_h == 0);
  const bool collapse_dirs =
      unit_hess && sp_empty &&
      ((mode == 1u && (p.min_sum_hessian > 1e-14f || p.min_data_in_leaf > 0u)) ||
       (mode == 0u && fm.default_bin + 1u < nb));
  const uint num_dirs = (mode <= 1u && !collapse_dirs) ? 2u : 1u;

  if (mode == 0u || (nz_mask | next_mask) != 0u) {
    for (uint k = 0u; k < 8u; ++k) {
      run_g += g[k];
      run_h += h[k];
      const uint bin = lane * 8u + k;
      if (bin + 1u >= nb) break;
      const bool nz_cur = ((nz_mask >> k) & 1u) != 0u;
      const bool nz_next = ((next_mask >> k) & 1u) != 0u;
      for (uint dir = 0u; dir < num_dirs; ++dir) {
        const bool def_left = (mode <= 1u) ? (dir == 0u) : (mode == 2u);
        const bool from_right = def_left || mode == 3u;
        // Skip empty-bin plateaus that have identical (cg, ch) to a strictly better tie-break bin.
        if (from_right) {
          if (!nz_next && !(mode == 0u && bin + 2u == fm.default_bin)) continue;
        } else {
          if (!nz_cur && !(mode == 0u && bin == fm.default_bin + 1u)) continue;
        }
        int cg = run_g;
        int ch = run_h;
        if (mode == 0u) {
          if (def_left) {
            if (bin + 1u == fm.default_bin) continue;
            if (bin < fm.default_bin) {
              cg += sp_g;
              ch += sp_h;
            }
          } else {
            if (bin == fm.default_bin) continue;
            if (bin > fm.default_bin) {
              cg -= sp_g;
              ch -= sp_h;
            }
          }
        } else if (mode == 1u && def_left) {
          if (bin + 2u >= nb) continue;
          cg += sp_g;
          ch += sp_h;
        }
        const int dh = tot_h - ch;
        if (ch <= 0 || dh <= 0) continue;
        const float lh_f = (float)ch * inv_h + 1e-15f;
        const float rh_f = (float)dh * inv_h + 1e-15f;
        if (lh_f < p.min_sum_hessian || rh_f < p.min_sum_hessian) continue;
        const float scan_cnt = (float)(from_right ? dh : ch) * cnt_f;
        const float slack = min_cnt + scan_cnt * 1e-5f;
        if (!(scan_cnt > slack && n_f - scan_cnt > slack)) {
          const uint scan = unit_hess ? (uint)(from_right ? dh : ch) : exact_scan_count(from_right ? dh : ch, factor);
          const uint other = (ld.num_data > scan) ? (ld.num_data - scan) : 0u;
          if (scan < p.min_data_in_leaf || other < p.min_data_in_leaf) continue;
        }
        const float lg_f = (float)cg * inv_g;
        const float rg_f = (float)(tot_g - cg) * inv_g;
        float gain;
        if (l2_only) {
          gain = (lg_f * lg_f) / max(lh_f + l2, 1e-15f) + (rg_f * rg_f) / max(rh_f + l2, 1e-15f);
        } else {
          gain = f32_leaf_gain(lg_f, lh_f, p.lambda_l1, l2, p.max_delta_step, 0.0f, 0u, 0.0f) +
                 f32_leaf_gain(rg_f, rh_f, p.lambda_l1, l2, p.max_delta_step, 0.0f, 0u, 0.0f);
        }
        const uint dl = def_left ? 1u : 0u;
        const uint key = (1u << 30) | (dl << 16) | (from_right ? bin : (0xFFFFu - bin));
        if (gain > best_gain || (gain == best_gain && key > best_key)) {
          best_gain = gain;
          best_key = key;
          best_lg = cg;
          best_lh = ch;
        }
      }
    }
  }

  const float top_gain = simd_max(best_gain);
  const uint top_key = simd_max(best_gain == top_gain ? best_key : 0u);
  if (top_key == 0u) {
    if (lane == 0u) *out_ptr = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, (long)tot_g, (long)tot_h};
    return;
  }
  // Keys are unique per bin and direction, so exactly one lane holds the winner.
  if (best_gain != top_gain || best_key != top_key) return;

  const uint best_dl = (top_key >> 16) & 1u;
  const bool from_right = (best_dl != 0u) || mode == 3u;
  const uint best_bin = from_right ? (top_key & 0xFFFFu) : (0xFFFFu - (top_key & 0xFFFFu));
  const int scan_h = from_right ? tot_h - best_lh : best_lh;
  const uint scan = unit_hess ? (uint)scan_h : exact_scan_count(scan_h, factor);
  const uint other = (ld.num_data > scan) ? (ld.num_data - scan) : 0u;
  const uint best_lcnt = from_right ? other : scan;

  const uint bf = best_bin | (best_dl << 16) | (1u << 17);
  if (p.defer_gain != 0u) {
    *out_ptr = {top_gain, 0.0f, bf | kSplitGainDeferred, best_lcnt,
                (long)best_lg, (long)best_lh, (long)tot_g, (long)tot_h};
    return;
  }
  const dd pen = exact_split_gain(ld, p, best_lg, best_lh, tot_g, tot_h, best_lcnt, fm.penalty);
  *out_ptr = {pen.hi, pen.lo, bf, best_lcnt, (long)best_lg, (long)best_lh, (long)tot_g, (long)tot_h};
}

inline bool fast_split_eval(constant MetalSplitDispatchParams& p) {
  return p.use_monotone == 0u && p.use_extra_trees == 0u && p.path_smooth <= 1e-15f;
}

kernel void split_find_numerical_simdgroup_i32(
    device const int* hist_g [[buffer(0)]],
    device const int* hist_h [[buffer(1)]],
    device const uint* active_feats [[buffer(2)]],
    device const MetalFeatMeta* feat_meta [[buffer(3)]],
    device const MetalSplitLeafDesc* leaves [[buffer(4)]],
    device MetalSplitOut* out_splits [[buffer(5)]],
    device const MetalDevLevelState* lstate [[buffer(6)]],
    constant MetalSplitDispatchParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  uint K = (p.num_leaves > 0u) ? p.num_leaves : lstate->K_eval;
  uint sg_per_tg = tg_size >> 5;
  uint sg_in_tg = tid >> 5;
  uint lane = tid & 31u;
  uint lf = tgid * sg_per_tg + sg_in_tg;
  if (lf >= K * p.num_active) return;

  uint leaf_idx = lf / p.num_active;
  uint act_idx = lf % p.num_active;
  uint feat = active_feats[act_idx];
  MetalFeatMeta fm = feat_meta[feat];
  if (fm.is_categorical != 0u || fm.num_bin <= 1u) {
    if (lane == 0u) {
      out_splits[lf] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, 0L, 0L};
    }
    return;
  }

  MetalSplitLeafDesc ld = leaves[leaf_idx];
  uint hist_f = (p.compact_active != 0u) ? act_idx : feat;
  ulong hb4 = ((ulong)ld.hist_slot * p.hist_stride + hist_f) * 64ul + lane * 2ul;

  int4 gv0 = ((device const int4*)hist_g)[hb4];
  int4 gv1 = ((device const int4*)hist_g)[hb4 + 1ul];
  int4 hv0 = ((device const int4*)hist_h)[hb4];
  int4 hv1 = ((device const int4*)hist_h)[hb4 + 1ul];

  int g[8] = {gv0.x, gv0.y, gv0.z, gv0.w, gv1.x, gv1.y, gv1.z, gv1.w};
  int h[8] = {hv0.x, hv0.y, hv0.z, hv0.w, hv1.x, hv1.y, hv1.z, hv1.w};
  if (fast_split_eval(p)) {
    eval_numerical_split_fast_sg_i32(g, h, fm, ld, p, lane, &out_splits[lf]);
  } else {
    eval_numerical_split_sg_i32(g, h, fm, ld, p, lane, &out_splits[lf]);
  }
}

// feature_fraction_bynode: a bit per active feature for each leaf that is searched on this level
inline uint node_mask_words(uint num_active) {
  return (num_active + 31u) >> 5;
}

inline bool node_has_feature(device const atomic_uint* node_masks, uint sample_features, uint num_active,
                             uint eval_idx, uint act_idx) {
  if (sample_features == 0u) return true;
  const uint word = atomic_load_explicit(&node_masks[eval_idx * node_mask_words(num_active) + (act_idx >> 5)],
                                         memory_order_relaxed);
  return ((word >> (act_idx & 31u)) & 1u) != 0u;
}

inline uint hash_mix(uint x) {
  x = (x ^ (x >> 16)) * 0x7FEB352Du;
  x = (x ^ (x >> 15)) * 0x846CA68Bu;
  return x ^ (x >> 16);
}

// Draws k of the n active features without replacement (Floyd's algorithm) from a hash of the seed, the tree and the
// node, so that neither the order nor the batches in which nodes are grown matter. Every draw depends on the ones
// before, so this is for one thread.
inline void draw_node_features(device atomic_uint* node_masks, uint eval_idx, uint n, uint k,
                               uint seed, uint tree, uint node) {
  const uint words = node_mask_words(n);
  device atomic_uint* mask = node_masks + eval_idx * words;
  // More than half: draw the features to leave out.
  const bool invert = k > n / 2u;
  const uint draws = invert ? n - k : k;
  for (uint w = 0u; w < words; ++w) {
    atomic_store_explicit(&mask[w], invert ? ~0u : 0u, memory_order_relaxed);
  }
  const uint state = hash_mix(hash_mix(hash_mix(seed + 0x9E3779B9u) ^ tree) ^ node);
  for (uint j = n - draws; j < n; ++j) {
    uint pick = mulhi(hash_mix(state + (j + 1u) * 0x9E3779B9u), j + 1u);
    const uint word = atomic_load_explicit(&mask[pick >> 5], memory_order_relaxed);
    if ((((invert ? ~word : word) >> (pick & 31u)) & 1u) != 0u) pick = j;
    atomic_fetch_xor_explicit(&mask[pick >> 5], 1u << (pick & 31u), memory_order_relaxed);
  }
}

// The name of a child node for draw_node_features: its path from the root (0)
inline uint child_name(uint parent, bool right) {
  return hash_mix(parent + (right ? 0xBB67AE85u : 0x6A09E667u));
}

// One threadgroup per leaf of the level (or the root)
kernel void sample_node_features(
    device const MetalSplitLeafDesc* leaves [[buffer(0)]],
    device atomic_uint* node_masks [[buffer(1)]],
    constant MetalSplitDispatchParams& p [[buffer(2)]],
    constant uint& seed [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  if (tid != 0u) return;
  draw_node_features(node_masks, tgid, p.num_active, p.sample_features, seed, p.tree_ctr_lo, leaves[tgid].pad0);
}

kernel void hist_sub_and_split_pair_i32(
    device int* hist_g [[buffer(0)]],
    device int* hist_h [[buffer(1)]],
    device const uint* active_feats [[buffer(2)]],
    device const MetalFeatMeta* feat_meta [[buffer(3)]],
    device const MetalSubPair* pairs [[buffer(4)]],
    device const MetalSplitLeafDesc* leaves [[buffer(5)]],
    device MetalSplitOut* out_splits [[buffer(6)]],
    device const MetalDevLevelState* lstate [[buffer(7)]],
    constant MetalSplitDispatchParams& p [[buffer(8)]],
    constant uint& is_last_level [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  uint K_sub = lstate->K_sub;
  uint sg_per_tg = tg_size >> 5;
  uint sg_in_tg = tid >> 5;
  uint lane = tid & 31u;
  uint lf = tgid * sg_per_tg + sg_in_tg;
  if (lf >= K_sub * p.num_active) return;

  uint pair_idx = lf / p.num_active;
  uint act_idx = lf % p.num_active;
  MetalSubPair sp = pairs[pair_idx];
  if (sp.eval_mask == 0u) return;

  uint feat = active_feats[act_idx];
  MetalFeatMeta fm = feat_meta[feat];
  uint hist_f = (p.compact_active != 0u) ? act_idx : feat;

  if (fm.is_categorical != 0u || fm.num_bin <= 1u) {
    if ((sp.eval_mask & 2u) != 0u && fm.is_categorical != 0u) {
      ulong sb4 = ((ulong)sp.smaller_slot * p.hist_stride + hist_f) * 64ul + lane * 2ul;
      ulong pb4 = ((ulong)sp.parent_slot * p.hist_stride + hist_f) * 64ul + lane * 2ul;
      device int4* hg4 = (device int4*)hist_g;
      device int4* hh4 = (device int4*)hist_h;
      hg4[pb4] -= hg4[sb4];
      hg4[pb4 + 1ul] -= hg4[sb4 + 1ul];
      hh4[pb4] -= hh4[sb4];
      hh4[pb4 + 1ul] -= hh4[sb4 + 1ul];
    }
    if (lane == 0u) {
      if ((sp.eval_mask & 1u) != 0u) {
        out_splits[(ulong)sp.eval_idx_small * p.num_active + act_idx] =
            {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, 0L, 0L};
      }
      if ((sp.eval_mask & 2u) != 0u) {
        out_splits[(ulong)sp.eval_idx_large * p.num_active + act_idx] =
            {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, 0L, 0L};
      }
    }
    return;
  }

  ulong sb4 = ((ulong)sp.smaller_slot * p.hist_stride + hist_f) * 64ul + lane * 2ul;
  int4 sg0 = ((device const int4*)hist_g)[sb4];
  int4 sg1 = ((device const int4*)hist_g)[sb4 + 1ul];
  int4 sh0 = ((device const int4*)hist_h)[sb4];
  int4 sh1 = ((device const int4*)hist_h)[sb4 + 1ul];

  int4 lg0 = int4(0), lg1 = int4(0), lh0 = int4(0), lh1 = int4(0);
  if ((sp.eval_mask & 2u) != 0u) {
    ulong pb4 = ((ulong)sp.parent_slot * p.hist_stride + hist_f) * 64ul + lane * 2ul;
    lg0 = ((device const int4*)hist_g)[pb4] - sg0;
    lg1 = ((device const int4*)hist_g)[pb4 + 1ul] - sg1;
    lh0 = ((device const int4*)hist_h)[pb4] - sh0;
    lh1 = ((device const int4*)hist_h)[pb4 + 1ul] - sh1;
    if (is_last_level == 0u) {
      ((device int4*)hist_g)[pb4] = lg0;
      ((device int4*)hist_g)[pb4 + 1ul] = lg1;
      ((device int4*)hist_h)[pb4] = lh0;
      ((device int4*)hist_h)[pb4 + 1ul] = lh1;
    }
  }

  const bool fast = fast_split_eval(p);
  if ((sp.eval_mask & 1u) != 0u) {
    int g[8] = {sg0.x, sg0.y, sg0.z, sg0.w, sg1.x, sg1.y, sg1.z, sg1.w};
    int h[8] = {sh0.x, sh0.y, sh0.z, sh0.w, sh1.x, sh1.y, sh1.z, sh1.w};
    MetalSplitLeafDesc ld_s = leaves[sp.eval_idx_small];
    device MetalSplitOut* out_small = &out_splits[(ulong)sp.eval_idx_small * p.num_active + act_idx];
    if (fast) {
      eval_numerical_split_fast_sg_i32(g, h, fm, ld_s, p, lane, out_small);
    } else {
      eval_numerical_split_sg_i32(g, h, fm, ld_s, p, lane, out_small);
    }
  }
  if ((sp.eval_mask & 2u) != 0u) {
    int g[8] = {lg0.x, lg0.y, lg0.z, lg0.w, lg1.x, lg1.y, lg1.z, lg1.w};
    int h[8] = {lh0.x, lh0.y, lh0.z, lh0.w, lh1.x, lh1.y, lh1.z, lh1.w};
    MetalSplitLeafDesc ld_l = leaves[sp.eval_idx_large];
    device MetalSplitOut* out_large = &out_splits[(ulong)sp.eval_idx_large * p.num_active + act_idx];
    if (fast) {
      eval_numerical_split_fast_sg_i32(g, h, fm, ld_l, p, lane, out_large);
    } else {
      eval_numerical_split_sg_i32(g, h, fm, ld_l, p, lane, out_large);
    }
  }
}

// hist_tiled_8feat_i32, the sibling subtraction and the numerical split search of both children in one pass: the
// smaller child's histogram is used while it is in threadgroup memory. On the last level nothing is written back.
// For pairs whose histogram takes one threadgroup per tile (MetalDevTreeConfig::fuse_split).
kernel void hist_and_split_pair_i32(
    device const ulong* tiled_bins [[buffer(0)]],
    device const int2* gh_buf [[buffer(1)]],
    device const int* data_indices [[buffer(2)]],
    device const MetalHistLeafDesc* hist_leaves [[buffer(3)]],
    device int* hist_g [[buffer(4)]],
    device int* hist_h [[buffer(5)]],
    device const MetalFeatMeta* feat_meta [[buffer(6)]],
    device const MetalSubPair* pairs [[buffer(7)]],
    device const MetalDevLevelState* lstate [[buffer(8)]],
    constant MetalHistDispatchParams& p [[buffer(9)]],
    device const uint* common_bins [[buffer(10)]],
    device const uint* active_feats [[buffer(11)]],
    device const MetalSplitLeafDesc* leaves [[buffer(12)]],
    device MetalSplitOut* out_splits [[buffer(13)]],
    constant MetalSplitDispatchParams& sp [[buffer(14)]],
    constant uint& is_last_level [[buffer(15)]],
    device const atomic_uint* node_masks [[buffer(16)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup atomic_int tg_g[8 * 256];
  threadgroup atomic_int tg_h[8 * 256];
  const uint K = lstate->K_compute;
  if (K == 0u) return;
  const uint fg = tgid / K;
  const uint a0 = fg * 8u;
  if (a0 >= p.num_active) return;
  const uint nfeat = min(8u, p.num_active - a0);
  const MetalHistLeafDesc ld = hist_leaves[tgid % K];
  const MetalSubPair pair = pairs[tgid % K];
  const uint2 common = hist_tiled_accumulate(
      tiled_bins + (ulong)fg * p.N_pad, gh_buf, data_indices, common_bins, active_feats, p,
      a0, nfeat, ld.begin, ld.begin + ld.count, lstate->implicit_iota, tid, tg_size, tg_g, tg_h);

  // One simdgroup of 32 lanes, with 8 bins each, per feature
  const uint lane = tid & 31u;
  for (uint df = tid >> 5; df < nfeat; df += tg_size >> 5) {
    const uint act_idx = a0 + df;
    const uint feat = active_feats[act_idx];
    const MetalFeatMeta fm = feat_meta[feat];
    const uint hist_f = (sp.compact_active != 0u) ? act_idx : feat;
    const uint flip = (common[df >> 2] >> ((df & 3u) * 8u)) & 0xFFu;
    int4 sg[2];
    int4 sh[2];
    for (uint k = 0u; k < 8u; ++k) {
      const uint slot = df * 256u + ((lane * 8u + k) ^ flip);
      sg[k >> 2][k & 3u] = atomic_load_explicit(&tg_g[slot], memory_order_relaxed);
      sh[k >> 2][k & 3u] = atomic_load_explicit(&tg_h[slot], memory_order_relaxed);
    }
    const bool categorical = fm.is_categorical != 0u;
    const bool store = is_last_level == 0u || categorical;  // the categorical search reads device memory
    const bool has_small = (pair.eval_mask & 1u) != 0u;
    const bool has_large = (pair.eval_mask & 2u) != 0u;
    device int4* hg4 = (device int4*)hist_g;
    device int4* hh4 = (device int4*)hist_h;
    if (store && has_small) {
      const ulong sb4 = ((ulong)pair.smaller_slot * p.hist_stride + hist_f) * 64ul + lane * 2ul;
      hg4[sb4] = sg[0];
      hg4[sb4 + 1ul] = sg[1];
      hh4[sb4] = sh[0];
      hh4[sb4 + 1ul] = sh[1];
    }
    int4 lg[2] = {int4(0), int4(0)};
    int4 lh[2] = {int4(0), int4(0)};
    if (has_large) {
      const ulong pb4 = ((ulong)pair.parent_slot * p.hist_stride + hist_f) * 64ul + lane * 2ul;
      lg[0] = hg4[pb4] - sg[0];
      lg[1] = hg4[pb4 + 1ul] - sg[1];
      lh[0] = hh4[pb4] - sh[0];
      lh[1] = hh4[pb4 + 1ul] - sh[1];
      if (store) {
        hg4[pb4] = lg[0];
        hg4[pb4 + 1ul] = lg[1];
        hh4[pb4] = lh[0];
        hh4[pb4 + 1ul] = lh[1];
      }
    }
    for (uint child = 0u; child < 2u; ++child) {
      if (child == 0u ? !has_small : !has_large) continue;
      const uint eval_idx = (child == 0u) ? pair.eval_idx_small : pair.eval_idx_large;
      device MetalSplitOut* out = &out_splits[(ulong)eval_idx * p.num_active + act_idx];
      if (categorical || fm.num_bin <= 1u || !node_has_feature(node_masks, sp.sample_features, sp.num_active, eval_idx, act_idx)) {
        if (lane == 0u) *out = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, 0L, 0L};
        continue;
      }
      int g[8];
      int h[8];
      for (uint k = 0u; k < 8u; ++k) {
        g[k] = (child == 0u) ? sg[k >> 2][k & 3u] : lg[k >> 2][k & 3u];
        h[k] = (child == 0u) ? sh[k >> 2][k & 3u] : lh[k >> 2][k & 3u];
      }
      eval_numerical_split_fast_sg_i32(g, h, fm, leaves[eval_idx], sp, lane, out);
    }
  }
}

kernel void split_find_numerical_simdgroup_long(
    device const long* hist_g [[buffer(0)]],
    device const long* hist_h [[buffer(1)]],
    device const uint* active_feats [[buffer(2)]],
    device const MetalFeatMeta* feat_meta [[buffer(3)]],
    device const MetalSplitLeafDesc* leaves [[buffer(4)]],
    device MetalSplitOut* out_splits [[buffer(5)]],
    constant MetalSplitDispatchParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  uint sg_per_tg = tg_size >> 5;
  uint sg_in_tg = tid >> 5;
  uint lane = tid & 31u;
  uint lf = tgid * sg_per_tg + sg_in_tg;
  if (lf >= p.num_leaves * p.num_active) return;

  uint leaf_idx = lf / p.num_active;
  uint act_idx = lf % p.num_active;
  uint feat = active_feats[act_idx];
  MetalFeatMeta fm = feat_meta[feat];
  if (fm.is_categorical != 0u || fm.num_bin <= 1u) {
    if (lane == 0u) {
      out_splits[lf] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, 0L, 0L};
    }
    return;
  }

  MetalSplitLeafDesc ld = leaves[leaf_idx];
  uint hist_f = (p.compact_active != 0u) ? act_idx : feat;
  ulong hist_base = ((ulong)ld.hist_slot * p.hist_stride + hist_f) * 256ul + lane * 8u;

  long g[8], h[8];
  long lg = 0L, lh = 0L;
  for (uint k = 0u; k < 8u; ++k) {
    uint b = lane * 8u + k;
    if (b < fm.num_bin) {
      g[k] = hist_g[hist_base + k];
      h[k] = hist_h[hist_base + k];
    } else {
      g[k] = 0L;
      h[k] = 0L;
    }
    lg += g[k];
    lh += h[k];
  }

  long incl_g = lg;
  long incl_h = lh;
  for (ushort d = 1u; d <= 16u; d <<= 1) {
    long up_g = sg_shuffle_up_long(incl_g, d);
    long up_h = sg_shuffle_up_long(incl_h, d);
    if (lane >= d) {
      incl_g += up_g;
      incl_h += up_h;
    }
  }
  long ex_g = incl_g - lg;
  long ex_h = incl_h - lh;
  long tot_g_i = sg_shuffle_long(incl_g, 31u);
  long tot_h_i = sg_shuffle_long(incl_h, 31u);

  dd inv_g = {p.inv_scale_g_hi, p.inv_scale_g_lo};
  dd inv_h = {p.inv_scale_h_hi, p.inv_scale_h_lo};
  dd tot_g_d = dd_mul(dd_from_long(tot_g_i), inv_g);
  dd tot_h_d = dd_mul(dd_from_long(tot_h_i), inv_h);
  dd tot_h_eff = dd_add(tot_h_d, {0.0f, 2e-15f});
  dd parent_out = {ld.parent_out_hi, ld.parent_out_lo};

  const bool use_mc = (p.use_monotone != 0u);
  const dd min_out = {ld.min_out_hi, ld.min_out_lo};
  const dd max_out = {ld.max_out_hi, ld.max_out_lo};
  if (use_mc && dd_gt(min_out, max_out)) {
    if (lane == 0u) {
      out_splits[lf] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, tot_g_i, tot_h_i};
    }
    return;
  }
  const bool use_et = (p.use_extra_trees != 0u);
  const uint rand_bin = use_et
      ? extra_trees_rand_bin(p.extra_seed, p.tree_ctr_lo, p.tree_ctr_hi,
                             ld.leaf_id, fm.inner_feat, (fm.num_bin > 2u) ? (fm.num_bin - 2u) : 1u)
      : 0u;

  dd cnt_factor_dd = (tot_h_i > 0L)
      ? dd_div(dd_from_long((long)ld.num_data), dd_from_long(tot_h_i))
      : dd{0.0f, 0.0f};

  uint special_bin = (fm.missing_mode == 0u) ? fm.default_bin : (fm.num_bin - 1u);
  ushort sp_lane = (ushort)(special_bin >> 3);
  uint sp_k = special_bin & 7u;
  long sp_g_cand = 0L, sp_h_cand = 0L;
  if (lane == sp_lane) {
    sp_g_cand = g[sp_k];
    sp_h_cand = h[sp_k];
  }
  long sp_g = sg_shuffle_long(sp_g_cand, sp_lane);
  long sp_h = sg_shuffle_long(sp_h_cand, sp_lane);

  dd min_gain_shift = dd_add(
      dd_leaf_gain(tot_g_d, tot_h_eff, p.lambda_l1, p.lambda_l2,
                   p.max_delta_step, p.path_smooth, ld.num_data, parent_out),
      dd_make(p.min_gain_to_split));
  dd min_h_dd = dd_make(p.min_sum_hessian);

  dd best_gain = {-1e30f, 0.0f};
  uint best_bin = 0u;
  uint best_def_left = (fm.missing_mode != 3u) ? 1u : 0u;
  uint best_lcnt = 0u;
  long best_lg = 0L;
  long best_lh = 0L;
  bool any_found = false;

  long run_g = ex_g;
  long run_h = ex_h;

  for (uint k = 0u; k < 8u; ++k) {
    run_g += g[k];
    run_h += h[k];
    uint bin = lane * 8u + k;
    if (bin + 1u >= fm.num_bin) continue;
    if (use_et && bin != rand_bin) continue;

    uint num_dirs = (fm.missing_mode <= 1u) ? 2u : 1u;
    for (uint dir = 0u; dir < num_dirs; ++dir) {
      bool def_left = (fm.missing_mode <= 1u) ? (dir == 0u) : (fm.missing_mode == 2u);
      long lg_cand = run_g;
      long lh_cand = run_h;

      if (fm.missing_mode == 0u) {
        if (def_left) {
          if (bin + 1u == fm.default_bin) continue;
          if (bin < fm.default_bin) {
            lg_cand += sp_g;
            lh_cand += sp_h;
          }
        } else {
          if (bin == fm.default_bin) continue;
          if (bin > fm.default_bin) {
            lg_cand -= sp_g;
            lh_cand -= sp_h;
          }
        }
      } else if (fm.missing_mode == 1u) {
        if (def_left ? (bin + 2u >= fm.num_bin) : (bin + 1u >= fm.num_bin)) continue;
        if (def_left) {
          lg_cand += sp_g;
          lh_cand += sp_h;
        }
      } else if (fm.missing_mode == 3u) {
        if (bin + 1u >= fm.num_bin) continue;
      }

      long rg_cand = tot_g_i - lg_cand;
      long rh_cand = tot_h_i - lh_cand;
      uint lcnt_cand, rcnt_cand;
      // Match CPU scan direction: REVERSE (right-rounded) for def_left or missing_mode==3.
      if (def_left || fm.missing_mode == 3u) {
        rcnt_cand = round_dd_nonneg(dd_mul(dd_from_long(rh_cand), cnt_factor_dd));
        lcnt_cand = (ld.num_data > rcnt_cand) ? (ld.num_data - rcnt_cand) : 0u;
      } else {
        lcnt_cand = round_dd_nonneg(dd_mul(dd_from_long(lh_cand), cnt_factor_dd));
        rcnt_cand = (ld.num_data > lcnt_cand) ? (ld.num_data - lcnt_cand) : 0u;
      }
      if (lcnt_cand < p.min_data_in_leaf || rcnt_cand < p.min_data_in_leaf) continue;
      dd lh_d = dd_add(dd_mul(dd_from_long(lh_cand), inv_h), {0.0f, 1e-15f});
      dd rh_d = dd_add(dd_mul(dd_from_long(rh_cand), inv_h), {0.0f, 1e-15f});
      if (!dd_ge(lh_d, min_h_dd) || !dd_ge(rh_d, min_h_dd)) continue;

      dd lg_d = dd_mul(dd_from_long(lg_cand), inv_g);
      dd rg_d = dd_mul(dd_from_long(rg_cand), inv_g);
      dd gain_raw;
      if (use_mc) {
        dd lout_d = dd_clamp(
            dd_leaf_output(lg_d, lh_d, p.lambda_l1, p.lambda_l2,
                           p.max_delta_step, p.path_smooth, lcnt_cand, parent_out),
            min_out, max_out);
        dd rout_d = dd_clamp(
            dd_leaf_output(rg_d, rh_d, p.lambda_l1, p.lambda_l2,
                           p.max_delta_step, p.path_smooth, rcnt_cand, parent_out),
            min_out, max_out);
        if ((fm.monotone_type > 0 && dd_gt(lout_d, rout_d)) ||
            (fm.monotone_type < 0 && dd_gt(rout_d, lout_d))) {
          continue;
        }
        gain_raw = dd_add(
            dd_leaf_gain_given_output(lg_d, lh_d, p.lambda_l1, p.lambda_l2, lout_d),
            dd_leaf_gain_given_output(rg_d, rh_d, p.lambda_l1, p.lambda_l2, rout_d));
      } else {
        gain_raw = dd_add(
            dd_leaf_gain(lg_d, lh_d, p.lambda_l1, p.lambda_l2,
                         p.max_delta_step, p.path_smooth, lcnt_cand, parent_out),
            dd_leaf_gain(rg_d, rh_d, p.lambda_l1, p.lambda_l2,
                         p.max_delta_step, p.path_smooth, rcnt_cand, parent_out));
      }
      dd net_gain = net_split_gain(gain_raw, min_gain_shift);
      if (isnan(net_gain.hi)) continue;

      uint dl_u = def_left ? 1u : 0u;
      bool take = false;
      if (!any_found || dd_gt(net_gain, best_gain)) {
        take = true;
      } else if (net_gain.hi == best_gain.hi && net_gain.lo == best_gain.lo) {
        if (numerical_split_tie_better(bin, dl_u, best_bin, best_def_left, fm.missing_mode)) take = true;
      }
      if (take) {
        any_found = true;
        best_gain = net_gain;
        best_bin = bin;
        best_def_left = dl_u;
        best_lcnt = lcnt_cand;
        best_lg = lg_cand;
        best_lh = lh_cand;
      }
    }
  }

  for (ushort mask = 16u; mask >= 1u; mask >>= 1) {
    float og_hi = simd_shuffle_xor(best_gain.hi, mask);
    float og_lo = simd_shuffle_xor(best_gain.lo, mask);
    uint ob = simd_shuffle_xor(best_bin, mask);
    uint odl = simd_shuffle_xor(best_def_left, mask);
    uint ocnt = simd_shuffle_xor(best_lcnt, mask);
    long olg = as_type<long>(simd_shuffle_xor(as_type<uint2>(best_lg), mask));
    long olh = as_type<long>(simd_shuffle_xor(as_type<uint2>(best_lh), mask));
    uint oany = simd_shuffle_xor(any_found ? 1u : 0u, mask);
    if (oany != 0u) {
      dd og = {og_hi, og_lo};
      bool take = false;
      if (!any_found || dd_gt(og, best_gain)) {
        take = true;
      } else if (og.hi == best_gain.hi && og.lo == best_gain.lo) {
        if (numerical_split_tie_better(ob, odl, best_bin, best_def_left, fm.missing_mode)) take = true;
      }
      if (take) {
        any_found = true;
        best_gain = og;
        best_bin = ob;
        best_def_left = odl;
        best_lcnt = ocnt;
        best_lg = olg;
        best_lh = olh;
      }
    }
  }

  if (lane == 0u) {
    if (any_found) {
      dd pen = dd_mul(best_gain, dd_make(fm.penalty));
      if (use_mc && fm.monotone_type != 0) {
        pen = dd_mul(pen, dd_make(ld.mono_penalty));
      }
      uint bf = (best_bin & 0xFFFFu) | ((best_def_left & 1u) << 16) | (1u << 17);
      out_splits[lf] = {pen.hi, pen.lo, bf, best_lcnt, best_lg, best_lh, tot_g_i, tot_h_i};
    } else {
      out_splits[lf] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, tot_g_i, tot_h_i};
    }
  }
}

kernel void split_find_categorical_i32(
    device const int* hist_g [[buffer(0)]],
    device const int* hist_h [[buffer(1)]],
    device const uint* active_feats [[buffer(2)]],
    device const uint* cat_act_indices [[buffer(3)]],
    device const MetalFeatMeta* feat_meta [[buffer(4)]],
    device const MetalSplitLeafDesc* leaves [[buffer(5)]],
    device MetalSplitOut* out_splits [[buffer(6)]],
    device uint* out_cat_bitsets [[buffer(7)]],
    device const MetalDevLevelState* lstate [[buffer(8)]],
    constant MetalSplitDispatchParams& p [[buffer(9)]],
    constant uint& num_active_cat [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup int tg_sg_sum_g[8];
  threadgroup int tg_sg_sum_h[8];
  threadgroup uint tg_sg_cnt[8];
  threadgroup float tg_oh_gain[8];
  threadgroup uint tg_oh_bin[8];
  threadgroup long tg_oh_lg[8];
  threadgroup long tg_oh_lh[8];
  threadgroup uint tg_oh_cnt[8];
  threadgroup uint tg_oh_any[8];
  threadgroup uint tg_act_bin[256];
  threadgroup float tg_ctr[256];
  threadgroup int tg_orig_g[256];
  threadgroup int tg_orig_h[256];
  threadgroup float tg_d1_gain;
  threadgroup uint tg_d1_k;
  threadgroup uint tg_d1_lcnt;
  threadgroup long tg_d1_lg;
  threadgroup long tg_d1_lh;
  threadgroup uint tg_d1_any;

  uint K = (p.num_leaves > 0u) ? p.num_leaves : lstate->K_eval;
  if (num_active_cat == 0u || tgid >= K * num_active_cat) return;

  uint leaf_idx = tgid / num_active_cat;
  uint cat_idx = tgid % num_active_cat;
  uint act_idx = cat_act_indices[cat_idx];
  uint feat = active_feats[act_idx];
  uint lf = leaf_idx * p.num_active + act_idx;
  MetalFeatMeta fm = feat_meta[feat];
  if (fm.is_categorical == 0u || fm.num_bin <= 1u) {
    if (tid == 0u) {
      out_splits[lf] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, 0L, 0L};
    }
    return;
  }

  MetalSplitLeafDesc ld = leaves[leaf_idx];
  uint hist_f = (p.compact_active != 0u) ? act_idx : feat;
  ulong hist_base = ((ulong)ld.hist_slot * p.hist_stride + hist_f) * 256ul;

  int g_b = (tid < fm.num_bin) ? hist_g[hist_base + tid] : 0;
  int h_b = (tid < fm.num_bin) ? hist_h[hist_base + tid] : 0;

  uint lane = tid & 31u;
  uint sg = tid >> 5;
  uint nsg = tg_size >> 5;

  int sg_g = simd_sum(g_b);
  int sg_h = simd_sum(h_b);
  if (lane == 0u) {
    tg_sg_sum_g[sg] = sg_g;
    tg_sg_sum_h[sg] = sg_h;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    int tg = 0, th = 0;
    for (uint s = 0u; s < nsg; ++s) {
      tg += tg_sg_sum_g[s];
      th += tg_sg_sum_h[s];
    }
    tg_sg_sum_g[0] = tg;
    tg_sg_sum_h[0] = th;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  long tot_g_i = (long)tg_sg_sum_g[0];
  long tot_h_i = (long)tg_sg_sum_h[0];
  float inv_g_f = p.inv_scale_g_hi;
  float inv_h_f = p.inv_scale_h_hi;
  float tot_g_f = (float)tot_g_i * inv_g_f;
  float tot_h_raw_f = (float)tot_h_i * inv_h_f;
  float tot_h_eff_f = tot_h_raw_f + 1e-15f;
  dd cnt_factor_dd = (tot_h_i > 0L)
      ? dd_div(dd_from_long((long)ld.num_data), dd_from_long(tot_h_i))
      : dd{0.0f, 0.0f};

  float g_f = (float)g_b * inv_g_f;
  float h_f = (float)h_b * inv_h_f;
  uint cnt_b = 0u;
  if (tid >= 1u && tid < fm.num_bin) {
    cnt_b = round_dd_nonneg(dd_mul(dd_from_long((long)h_b), cnt_factor_dd));
  }

  const bool use_onehot = (fm.num_bin <= p.max_cat_to_onehot);
  const float par_out_f = ld.parent_out_hi;
  const bool l2_only = (p.lambda_l1 <= 0.0f && p.max_delta_step <= 0.0f && p.path_smooth <= 1e-15f);
  const bool use_mc = (p.use_monotone != 0u);
  const dd min_out = {ld.min_out_hi, ld.min_out_lo};
  const dd max_out = {ld.max_out_hi, ld.max_out_lo};
  if (use_mc && dd_gt(min_out, max_out)) {
    if (tid == 0u) {
      out_splits[lf] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, tot_g_i, tot_h_i};
    }
    return;
  }
  const float min_f = ld.min_out_hi;
  const float max_f = ld.max_out_hi;
  const bool use_et = (p.use_extra_trees != 0u);

  if (use_onehot) {
    uint rand_oh_bin = 1u;
    if (use_et && fm.num_bin > 1u) {
      rand_oh_bin = 1u + extra_trees_rand_bin(p.extra_seed, p.tree_ctr_lo, p.tree_ctr_hi,
                                              ld.leaf_id, fm.inner_feat, fm.num_bin - 1u);
    }
    bool valid = (tid >= 1u && tid < fm.num_bin) && (!use_et || tid == rand_oh_bin);
    float raw_gain = -1e30f;
    if (valid) {
      uint other_cnt = (ld.num_data > cnt_b) ? (ld.num_data - cnt_b) : 0u;
      float lh_f = h_f + 1e-15f;
      float rh_f = tot_h_eff_f - lh_f;
      if (cnt_b < p.min_data_in_leaf || h_f < p.min_sum_hessian ||
          other_cnt < p.min_data_in_leaf || rh_f < p.min_sum_hessian) {
        valid = false;
      } else {
        float rg_f = tot_g_f - g_f;
        if (use_mc) {
          float lout_f = clamp(f32_leaf_output(g_f, lh_f, p.lambda_l1, p.lambda_l2,
                                               p.max_delta_step, p.path_smooth, cnt_b, par_out_f),
                               min_f, max_f);
          float rout_f = clamp(f32_leaf_output(rg_f, rh_f, p.lambda_l1, p.lambda_l2,
                                               p.max_delta_step, p.path_smooth, other_cnt, par_out_f),
                               min_f, max_f);
          raw_gain = f32_leaf_gain_given_output(g_f, lh_f, p.lambda_l1, p.lambda_l2, lout_f) +
                     f32_leaf_gain_given_output(rg_f, rh_f, p.lambda_l1, p.lambda_l2, rout_f);
        } else if (l2_only) {
          raw_gain = (g_f * g_f) / max(lh_f + p.lambda_l2, 1e-15f) +
                     (rg_f * rg_f) / max(rh_f + p.lambda_l2, 1e-15f);
        } else {
          raw_gain = f32_leaf_gain(g_f, lh_f, p.lambda_l1, p.lambda_l2,
                                   p.max_delta_step, p.path_smooth, cnt_b, par_out_f) +
                     f32_leaf_gain(rg_f, rh_f, p.lambda_l1, p.lambda_l2,
                                   p.max_delta_step, p.path_smooth, other_cnt, par_out_f);
        }
      }
    }

    float best_g = valid ? raw_gain : -1e30f;
    uint best_b = tid;
    long best_lg = (long)g_b;
    long best_lh = (long)h_b;
    uint best_c = cnt_b;
    bool any = valid;

    for (ushort mask = 16u; mask >= 1u; mask >>= 1) {
      float og = simd_shuffle_xor(best_g, mask);
      uint ob = simd_shuffle_xor(best_b, mask);
      long olg = as_type<long>(simd_shuffle_xor(as_type<uint2>(best_lg), mask));
      long olh = as_type<long>(simd_shuffle_xor(as_type<uint2>(best_lh), mask));
      uint oc = simd_shuffle_xor(best_c, mask);
      uint oany = simd_shuffle_xor(any ? 1u : 0u, mask);
      if (oany != 0u) {
        bool take = !any || og > best_g || (og == best_g && ob < best_b);
        if (take) {
          any = true;
          best_g = og;
          best_b = ob;
          best_lg = olg;
          best_lh = olh;
          best_c = oc;
        }
      }
    }
    if (lane == 0u) {
      tg_oh_gain[sg] = best_g;
      tg_oh_bin[sg] = best_b;
      tg_oh_lg[sg] = best_lg;
      tg_oh_lh[sg] = best_lh;
      tg_oh_cnt[sg] = best_c;
      tg_oh_any[sg] = any ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
      bool gany = false;
      float gg = -1e30f;
      uint gb = 0u;
      long glg = 0L, glh = 0L;
      uint gc = 0u;
      for (uint s = 0u; s < nsg; ++s) {
        if (tg_oh_any[s] == 0u) continue;
        float og = tg_oh_gain[s];
        uint ob = tg_oh_bin[s];
        if (!gany || og > gg || (og == gg && ob < gb)) {
          gany = true;
          gg = og;
          gb = ob;
          glg = tg_oh_lg[s];
          glh = tg_oh_lh[s];
          gc = tg_oh_cnt[s];
        }
      }
      if (gany) {
        dd inv_g = {p.inv_scale_g_hi, p.inv_scale_g_lo};
        dd inv_h = {p.inv_scale_h_hi, p.inv_scale_h_lo};
        dd tot_g_d = dd_mul(dd_from_long(tot_g_i), inv_g);
        dd tot_h_eff = dd_add(dd_mul(dd_from_long(tot_h_i), inv_h), {0.0f, 2e-15f});
        dd parent_out = {ld.parent_out_hi, ld.parent_out_lo};
        dd gain_shift;
        if (p.path_smooth > 1e-15f) {
          gain_shift = dd_leaf_gain_given_output(tot_g_d, tot_h_eff, p.lambda_l1, p.lambda_l2, parent_out);
        } else {
          gain_shift = dd_leaf_gain(tot_g_d, tot_h_eff, p.lambda_l1, p.lambda_l2,
                                    p.max_delta_step, 0.0f, ld.num_data, {0.0f, 0.0f});
        }
        dd min_gain_shift = dd_add(gain_shift, dd_make(p.min_gain_to_split));

        dd lg_d = dd_mul(dd_from_long(glg), inv_g);
        dd lh_d = dd_add(dd_mul(dd_from_long(glh), inv_h), {0.0f, 1e-15f});
        dd rg_d = dd_sub(tot_g_d, lg_d);
        dd rh_d = dd_sub(tot_h_eff, lh_d);
        uint rcnt = ld.num_data - gc;
        dd gain_raw;
        if (use_mc) {
          dd lout_d = dd_clamp(
              dd_leaf_output(lg_d, lh_d, p.lambda_l1, p.lambda_l2,
                             p.max_delta_step, p.path_smooth, gc, parent_out),
              min_out, max_out);
          dd rout_d = dd_clamp(
              dd_leaf_output(rg_d, rh_d, p.lambda_l1, p.lambda_l2,
                             p.max_delta_step, p.path_smooth, rcnt, parent_out),
              min_out, max_out);
          gain_raw = dd_add(
              dd_leaf_gain_given_output(lg_d, lh_d, p.lambda_l1, p.lambda_l2, lout_d),
              dd_leaf_gain_given_output(rg_d, rh_d, p.lambda_l1, p.lambda_l2, rout_d));
        } else {
          gain_raw = dd_add(
              dd_leaf_gain(lg_d, lh_d, p.lambda_l1, p.lambda_l2,
                           p.max_delta_step, p.path_smooth, gc, parent_out),
              dd_leaf_gain(rg_d, rh_d, p.lambda_l1, p.lambda_l2,
                           p.max_delta_step, p.path_smooth, rcnt, parent_out));
        }
        dd net_gain = net_split_gain(gain_raw, min_gain_shift);
        if (!isnan(net_gain.hi) && (net_gain.hi > 0.0f || (net_gain.hi == 0.0f && net_gain.lo > 0.0f))) {
          dd pen = dd_mul(net_gain, dd_make(fm.penalty));
          ulong bs_base = (ulong)tgid * 8ul;
          for (uint w = 0u; w < 8u; ++w) {
            out_cat_bitsets[bs_base + w] = (w == (gb >> 5)) ? (1u << (gb & 31u)) : 0u;
          }
          uint bf = (cat_idx & 0xFFFFu) | (1u << 17);
          out_splits[lf] = {pen.hi, pen.lo, bf, gc, glg, glh, tot_g_i, tot_h_i};
          return;
        }
      }
      out_splits[lf] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, tot_g_i, tot_h_i};
    }
    return;
  }

  // !use_onehot: filter active categories (cnt_b >= cat_smooth) & bitonic sort by CTR
  bool active = (tid >= 1u && tid < fm.num_bin && (float)cnt_b >= p.cat_smooth);
  uint act_cnt_sg = simd_sum(active ? 1u : 0u);
  if (lane == 0u) tg_sg_cnt[sg] = act_cnt_sg;
  tg_orig_g[tid] = g_b;
  tg_orig_h[tid] = h_b;
  tg_act_bin[tid] = ((active ? 1u : 0u) << 8) | tid;
  tg_ctr[tid] = active ? (g_f / (h_f + p.cat_smooth)) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint ub = 0u;
    for (uint s = 0u; s < nsg; ++s) ub += tg_sg_cnt[s];
    tg_sg_cnt[0] = ub;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint used_bin = tg_sg_cnt[0];
  if (used_bin == 0u || (used_bin == 1u && p.cat_random_search == 0u)) {
    if (tid == 0u) {
      out_splits[lf] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, tot_g_i, tot_h_i};
    }
    return;
  }

  // Random categorical search (cat_random_search > 0, #1239): 256-thread parallel SplitMix64 + Knuth Algorithm S.
  if (p.cat_random_search > 0u) {
    uint max_num_cat = min(p.max_cat_threshold, (used_bin + 1u) >> 1);
    if (max_num_cat == 0u) {
      if (tid == 0u) {
        out_splits[lf] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, tot_g_i, tot_h_i};
      }
      return;
    }
    // Compact active bin indices in ascending order into tg_act_bin[0..used_bin-1].
    if (tid == 0u) {
      uint cpos = 0u;
      for (uint b = 1u; b < fm.num_bin; ++b) {
        if ((tg_act_bin[b] >> 8) != 0u) {
          tg_act_bin[cpos++] = b;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong node_seed = (ulong(p.extra_seed) << 32) ^
                      (ulong(p.tree_ctr_hi) << 32 | ulong(p.tree_ctr_lo)) ^
                      (ulong(ld.leaf_id) * 0x9E3779B97F4A7C15ul) ^
                      (ulong(fm.inner_feat) * 0xBF58476D1CE4E5B9ul) ^
                      0x6C62272E07BB0142ul;
    // Mix node_seed once via SplitMix64.
    {
      node_seed += 0x9E3779B97F4A7C15ul;
      ulong z = (node_seed ^ (node_seed >> 30)) * 0xBF58476D1CE4E5B9ul;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
      node_seed = z ^ (z >> 31);
    }

    float l2_cat = p.lambda_l2 + p.cat_l2;
    float best_g = -1e30f;
    uint best_trial = 0xFFFFFFFFu;
    uint best_lcnt = 0u;
    long best_lg = 0L;
    long best_lh = 0L;
    bool any = false;

    for (uint trial = tid; trial < p.cat_random_search; trial += 256u) {
      ulong st = node_seed ^ ((ulong(trial) + 1ul) * 0x9E3779B97F4A7C15ul);
      st += 0x9E3779B97F4A7C15ul;
      ulong z0 = (st ^ (st >> 30)) * 0xBF58476D1CE4E5B9ul;
      z0 = (z0 ^ (z0 >> 27)) * 0x94D049BB133111EBul;
      uint subset_size = 1u + uint((z0 ^ (z0 >> 31)) % ulong(max_num_cat));

      long run_g = 0L;
      long run_h = 0L;
      uint rem = subset_size;
      for (uint k = 0u; k < used_bin && rem > 0u; ++k) {
        st += 0x9E3779B97F4A7C15ul;
        ulong zk = (st ^ (st >> 30)) * 0xBF58476D1CE4E5B9ul;
        zk = (zk ^ (zk >> 27)) * 0x94D049BB133111EBul;
        if (((zk ^ (zk >> 31)) % ulong(used_bin - k)) < ulong(rem)) {
          uint b = tg_act_bin[k];
          run_g += (long)tg_orig_g[b];
          run_h += (long)tg_orig_h[b];
          --rem;
        }
      }
      uint run_cnt = round_dd_nonneg(dd_mul(dd_from_long(run_h), cnt_factor_dd));
      if (run_cnt < p.min_data_in_leaf || run_cnt < p.min_data_per_group || run_cnt >= ld.num_data) {
        continue;
      }
      uint rcnt = ld.num_data - run_cnt;
      if (rcnt < p.min_data_in_leaf || rcnt < p.min_data_per_group) {
        continue;
      }
      float lh_f = (float)run_h * inv_h_f + 1e-15f;
      if (lh_f < p.min_sum_hessian) continue;
      float rh_f = tot_h_eff_f - lh_f;
      if (rh_f < p.min_sum_hessian) continue;

      float lg_f = (float)run_g * inv_g_f;
      float rg_f = tot_g_f - lg_f;
      float raw_gain;
      if (use_mc) {
        float lout_f = clamp(f32_leaf_output(lg_f, lh_f, p.lambda_l1, l2_cat,
                                             p.max_delta_step, p.path_smooth, run_cnt, par_out_f),
                             min_f, max_f);
        float rout_f = clamp(f32_leaf_output(rg_f, rh_f, p.lambda_l1, l2_cat,
                                             p.max_delta_step, p.path_smooth, rcnt, par_out_f),
                             min_f, max_f);
        raw_gain = f32_leaf_gain_given_output(lg_f, lh_f, p.lambda_l1, l2_cat, lout_f) +
                   f32_leaf_gain_given_output(rg_f, rh_f, p.lambda_l1, l2_cat, rout_f);
      } else if (l2_only) {
        raw_gain = (lg_f * lg_f) / max(lh_f + l2_cat, 1e-15f) +
                   (rg_f * rg_f) / max(rh_f + l2_cat, 1e-15f);
      } else {
        raw_gain = f32_leaf_gain(lg_f, lh_f, p.lambda_l1, l2_cat,
                                 p.max_delta_step, p.path_smooth, run_cnt, par_out_f) +
                   f32_leaf_gain(rg_f, rh_f, p.lambda_l1, l2_cat,
                                 p.max_delta_step, p.path_smooth, rcnt, par_out_f);
      }
      if (!isnan(raw_gain) && (!any || raw_gain > best_g || (raw_gain == best_g && trial < best_trial))) {
        any = true;
        best_g = raw_gain;
        best_trial = trial;
        best_lcnt = run_cnt;
        best_lg = run_g;
        best_lh = run_h;
      }
    }

    // Reduce across 256 threads reusing tg_oh_* (8-entry per-simdgroup + final lane 0).
    uint win_lane = lane;
    float win_g = best_g;
    uint win_tr = best_trial;
    bool win_any = any;
    for (uint off = 16u; off > 0u; off >>= 1) {
      float og = simd_shuffle_down(win_g, off);
      uint otr = simd_shuffle_down(win_tr, off);
      uint oany = simd_shuffle_down(win_any ? 1u : 0u, off);
      uint ol = simd_shuffle_down(win_lane, off);
      if (oany != 0u && (!win_any || og > win_g || (og == win_g && otr < win_tr))) {
        win_any = true;
        win_g = og;
        win_tr = otr;
        win_lane = ol;
      }
    }
    uint sg_win_lane = simd_broadcast_first(win_lane);
    if (lane == sg_win_lane) {
      tg_oh_gain[sg] = best_g;
      tg_oh_bin[sg] = best_trial;
      tg_oh_cnt[sg] = best_lcnt;
      tg_oh_lg[sg] = best_lg;
      tg_oh_lh[sg] = best_lh;
      tg_oh_any[sg] = any ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
      bool gany = false;
      float gg = -1e30f;
      uint gtr = 0xFFFFFFFFu;
      uint gc = 0u;
      long glg = 0L;
      long glh = 0L;
      for (uint s = 0u; s < nsg; ++s) {
        if (tg_oh_any[s] == 0u) continue;
        float og = tg_oh_gain[s];
        uint otr = tg_oh_bin[s];
        if (!gany || og > gg || (og == gg && otr < gtr)) {
          gany = true;
          gg = og;
          gtr = otr;
          gc = tg_oh_cnt[s];
          glg = tg_oh_lg[s];
          glh = tg_oh_lh[s];
        }
      }
      if (gany) {
        dd inv_g = {p.inv_scale_g_hi, p.inv_scale_g_lo};
        dd inv_h = {p.inv_scale_h_hi, p.inv_scale_h_lo};
        dd tot_g_d = dd_mul(dd_from_long(tot_g_i), inv_g);
        dd tot_h_eff = dd_add(dd_mul(dd_from_long(tot_h_i), inv_h), {0.0f, 2e-15f});
        dd parent_out = {ld.parent_out_hi, ld.parent_out_lo};
        dd gain_shift;
        if (p.path_smooth > 1e-15f) {
          gain_shift = dd_leaf_gain_given_output(tot_g_d, tot_h_eff, p.lambda_l1, p.lambda_l2, parent_out);
        } else {
          gain_shift = dd_leaf_gain(tot_g_d, tot_h_eff, p.lambda_l1, p.lambda_l2,
                                    p.max_delta_step, 0.0f, ld.num_data, {0.0f, 0.0f});
        }
        dd min_gain_shift = dd_add(gain_shift, dd_make(p.min_gain_to_split));

        dd lg_d = dd_mul(dd_from_long(glg), inv_g);
        dd lh_d = dd_add(dd_mul(dd_from_long(glh), inv_h), {0.0f, 1e-15f});
        dd rg_d = dd_mul(dd_from_long(tot_g_i - glg), inv_g);
        dd rh_d = dd_add(dd_mul(dd_from_long(tot_h_i - glh), inv_h), {0.0f, 1e-15f});
        uint rcnt = ld.num_data - gc;
        dd gain_raw;
        if (use_mc) {
          dd lout_d = dd_clamp(
              dd_leaf_output(lg_d, lh_d, p.lambda_l1, l2_cat,
                             p.max_delta_step, p.path_smooth, gc, parent_out),
              min_out, max_out);
          dd rout_d = dd_clamp(
              dd_leaf_output(rg_d, rh_d, p.lambda_l1, l2_cat,
                             p.max_delta_step, p.path_smooth, rcnt, parent_out),
              min_out, max_out);
          gain_raw = dd_add(
              dd_leaf_gain_given_output(lg_d, lh_d, p.lambda_l1, l2_cat, lout_d),
              dd_leaf_gain_given_output(rg_d, rh_d, p.lambda_l1, l2_cat, rout_d));
        } else {
          gain_raw = dd_add(
              dd_leaf_gain(lg_d, lh_d, p.lambda_l1, l2_cat,
                           p.max_delta_step, p.path_smooth, gc, parent_out),
              dd_leaf_gain(rg_d, rh_d, p.lambda_l1, l2_cat,
                           p.max_delta_step, p.path_smooth, rcnt, parent_out));
        }
        dd net_gain = net_split_gain(gain_raw, min_gain_shift);
        if (!isnan(net_gain.hi) && (net_gain.hi > 0.0f || (net_gain.hi == 0.0f && net_gain.lo > 0.0f))) {
          dd pen = dd_mul(net_gain, dd_make(fm.penalty));
          uint bs[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
          ulong st = node_seed ^ ((ulong(gtr) + 1ul) * 0x9E3779B97F4A7C15ul);
          st += 0x9E3779B97F4A7C15ul;
          ulong z0 = (st ^ (st >> 30)) * 0xBF58476D1CE4E5B9ul;
          z0 = (z0 ^ (z0 >> 27)) * 0x94D049BB133111EBul;
          uint rem = 1u + uint((z0 ^ (z0 >> 31)) % ulong(max_num_cat));
          for (uint k = 0u; k < used_bin && rem > 0u; ++k) {
            st += 0x9E3779B97F4A7C15ul;
            ulong zk = (st ^ (st >> 30)) * 0xBF58476D1CE4E5B9ul;
            zk = (zk ^ (zk >> 27)) * 0x94D049BB133111EBul;
            if (((zk ^ (zk >> 31)) % ulong(used_bin - k)) < ulong(rem)) {
              uint b = tg_act_bin[k];
              bs[b >> 5] |= (1u << (b & 31u));
              --rem;
            }
          }
          ulong bs_base = (ulong)tgid * 8ul;
          for (uint w = 0u; w < 8u; ++w) {
            out_cat_bitsets[bs_base + w] = bs[w];
          }
          uint bf = (cat_idx & 0xFFFFu) | (1u << 17);
          out_splits[lf] = {pen.hi, pen.lo, bf, gc, glg, glh, tot_g_i, tot_h_i};
          return;
        }
      }
      out_splits[lf] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, tot_g_i, tot_h_i};
    }
    return;
  }

  // Dynamic bitonic sort size (next power of 2 >= fm.num_bin) with simdgroup barriers for j < 32
  uint sort_n = 2u;
  while (sort_n < fm.num_bin && sort_n < 256u) {
    sort_n <<= 1;
  }
  for (uint k = 2u; k <= sort_n; k <<= 1) {
    for (uint j = k >> 1; j >= 1u; j >>= 1) {
      if (tid < sort_n) {
        uint ixj = tid ^ j;
        if (ixj > tid) {
          bool dir_asc = ((tid & k) == 0u);
          uint ab_i = tg_act_bin[tid];
          float ctr_i = tg_ctr[tid];
          uint ab_j = tg_act_bin[ixj];
          float ctr_j = tg_ctr[ixj];

          bool act_i = (ab_i >> 8) != 0u;
          bool act_j = (ab_j >> 8) != 0u;
          uint bin_i = ab_i & 0xFFu;
          uint bin_j = ab_j & 0xFFu;

          bool less = false;
          if (act_i != act_j) {
            less = act_i;
          } else if (!act_i) {
            less = (bin_i < bin_j);
          } else if (isnan(ctr_i) || isnan(ctr_j)) {
            less = (isnan(ctr_i) && isnan(ctr_j)) ? (bin_i < bin_j) : (!isnan(ctr_i));
          } else {
            less = (ctr_i < ctr_j) || (ctr_i == ctr_j && bin_i < bin_j);
          }

          if (dir_asc ? !less : less) {
            tg_act_bin[tid] = ab_j;
            tg_ctr[tid] = ctr_j;
            tg_act_bin[ixj] = ab_i;
            tg_ctr[ixj] = ctr_i;
          }
        }
      }
      if (j < 32u && (j > 1u || k < 32u)) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
      } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  uint max_num_cat = min(p.max_cat_threshold, (used_bin + 1u) >> 1);
  uint scan_limit = min(used_bin, max_num_cat);
  if (scan_limit == 0u) {
    if (tid == 0u) {
      out_splits[lf] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, tot_g_i, tot_h_i};
    }
    return;
  }

  uint max_cat_thr = (scan_limit > 1u) ? (scan_limit - 1u) : 0u;
  uint rand_cat_k = (use_et && max_cat_thr > 0u)
      ? extra_trees_rand_bin(p.extra_seed, p.tree_ctr_lo, p.tree_ctr_hi,
                             ld.leaf_id, fm.inner_feat, max_cat_thr)
      : 0u;

  // Threads 0 (dir=+1) and 1 (dir=-1) scan up to scan_limit (<= 32 default) in parallel
  if (tid <= 1u) {
    float l2_cat = p.lambda_l2 + p.cat_l2;
    uint last_accepted_cnt = 0u;
    long run_g = 0L;
    long run_h = 0L;

    float best_g = -1e30f;
    uint best_k = 0u;
    uint best_lcnt = 0u;
    long best_lg = 0L;
    long best_lh = 0L;
    bool any = false;

    for (uint i = 0u; i < scan_limit; ++i) {
      uint sorted_pos = (tid == 0u) ? i : (used_bin - 1u - i);
      uint bin = tg_act_bin[sorted_pos] & 0xFFu;
      int gb = tg_orig_g[bin];
      int hb = tg_orig_h[bin];

      run_g += (long)gb;
      run_h += (long)hb;
      uint run_cnt = round_dd_nonneg(dd_mul(dd_from_long(run_h), cnt_factor_dd));

      float lh_f = (float)run_h * inv_h_f + 1e-15f;
      if (run_cnt < p.min_data_in_leaf || lh_f < p.min_sum_hessian) {
        continue;
      }
      if (run_cnt >= ld.num_data) break;
      uint rcnt = ld.num_data - run_cnt;
      if (rcnt < p.min_data_in_leaf || rcnt < p.min_data_per_group) {
        break;
      }
      float rh_f = tot_h_eff_f - lh_f;
      if (rh_f < p.min_sum_hessian) {
        break;
      }
      if (run_cnt < last_accepted_cnt + p.min_data_per_group) {
        continue;
      }
      last_accepted_cnt = run_cnt;
      if (use_et && i != rand_cat_k) {
        continue;
      }

      float lg_f = (float)run_g * inv_g_f;
      float rg_f = tot_g_f - lg_f;
      float raw_gain;
      if (use_mc) {
        float lout_f = clamp(f32_leaf_output(lg_f, lh_f, p.lambda_l1, l2_cat,
                                             p.max_delta_step, p.path_smooth, run_cnt, par_out_f),
                             min_f, max_f);
        float rout_f = clamp(f32_leaf_output(rg_f, rh_f, p.lambda_l1, l2_cat,
                                             p.max_delta_step, p.path_smooth, rcnt, par_out_f),
                             min_f, max_f);
        raw_gain = f32_leaf_gain_given_output(lg_f, lh_f, p.lambda_l1, l2_cat, lout_f) +
                   f32_leaf_gain_given_output(rg_f, rh_f, p.lambda_l1, l2_cat, rout_f);
      } else if (l2_only) {
        raw_gain = (lg_f * lg_f) / max(lh_f + l2_cat, 1e-15f) +
                   (rg_f * rg_f) / max(rh_f + l2_cat, 1e-15f);
      } else {
        raw_gain = f32_leaf_gain(lg_f, lh_f, p.lambda_l1, l2_cat,
                                 p.max_delta_step, p.path_smooth, run_cnt, par_out_f) +
                   f32_leaf_gain(rg_f, rh_f, p.lambda_l1, l2_cat,
                                 p.max_delta_step, p.path_smooth, rcnt, par_out_f);
      }
      if (!any || raw_gain > best_g) {
        any = true;
        best_g = raw_gain;
        best_k = i;
        best_lcnt = run_cnt;
        best_lg = run_g;
        best_lh = run_h;
      }
    }

    if (tid == 1u) {
      tg_d1_gain = best_g;
      tg_d1_k = best_k;
      tg_d1_lcnt = best_lcnt;
      tg_d1_lg = best_lg;
      tg_d1_lh = best_lh;
      tg_d1_any = any ? 1u : 0u;
    } else {
      tg_oh_gain[0] = best_g;
      tg_oh_bin[0] = best_k;
      tg_oh_cnt[0] = best_lcnt;
      tg_oh_lg[0] = best_lg;
      tg_oh_lh[0] = best_lh;
      tg_oh_any[0] = any ? 1u : 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    bool any = (tg_oh_any[0] != 0u);
    float best_g = tg_oh_gain[0];
    uint best_k = tg_oh_bin[0];
    uint best_lcnt = tg_oh_cnt[0];
    long best_lg = tg_oh_lg[0];
    long best_lh = tg_oh_lh[0];
    int best_dir = 1;

    if (tg_d1_any != 0u && (!any || tg_d1_gain > best_g)) {
      any = true;
      best_g = tg_d1_gain;
      best_k = tg_d1_k;
      best_lcnt = tg_d1_lcnt;
      best_lg = tg_d1_lg;
      best_lh = tg_d1_lh;
      best_dir = -1;
    }

    if (any) {
      float l2_cat = p.lambda_l2 + p.cat_l2;
      dd inv_g = {p.inv_scale_g_hi, p.inv_scale_g_lo};
      dd inv_h = {p.inv_scale_h_hi, p.inv_scale_h_lo};
      dd tot_g_d = dd_mul(dd_from_long(tot_g_i), inv_g);
      dd tot_h_eff = dd_add(dd_mul(dd_from_long(tot_h_i), inv_h), {0.0f, 2e-15f});
      dd parent_out = {ld.parent_out_hi, ld.parent_out_lo};
      dd gain_shift;
      if (p.path_smooth > 1e-15f) {
        gain_shift = dd_leaf_gain_given_output(tot_g_d, tot_h_eff, p.lambda_l1, p.lambda_l2, parent_out);
      } else {
        gain_shift = dd_leaf_gain(tot_g_d, tot_h_eff, p.lambda_l1, p.lambda_l2,
                                  p.max_delta_step, 0.0f, ld.num_data, {0.0f, 0.0f});
      }
      dd min_gain_shift = dd_add(gain_shift, dd_make(p.min_gain_to_split));

      dd lg_d = dd_mul(dd_from_long(best_lg), inv_g);
      dd lh_d = dd_add(dd_mul(dd_from_long(best_lh), inv_h), {0.0f, 1e-15f});
      dd rg_d = dd_mul(dd_from_long(tot_g_i - best_lg), inv_g);
      dd rh_d = dd_add(dd_mul(dd_from_long(tot_h_i - best_lh), inv_h), {0.0f, 1e-15f});
      uint rcnt = ld.num_data - best_lcnt;
      dd gain_raw;
      if (use_mc) {
        dd lout_d = dd_clamp(
            dd_leaf_output(lg_d, lh_d, p.lambda_l1, l2_cat,
                           p.max_delta_step, p.path_smooth, best_lcnt, parent_out),
            min_out, max_out);
        dd rout_d = dd_clamp(
            dd_leaf_output(rg_d, rh_d, p.lambda_l1, l2_cat,
                           p.max_delta_step, p.path_smooth, rcnt, parent_out),
            min_out, max_out);
        gain_raw = dd_add(
            dd_leaf_gain_given_output(lg_d, lh_d, p.lambda_l1, l2_cat, lout_d),
            dd_leaf_gain_given_output(rg_d, rh_d, p.lambda_l1, l2_cat, rout_d));
      } else {
        gain_raw = dd_add(
            dd_leaf_gain(lg_d, lh_d, p.lambda_l1, l2_cat,
                         p.max_delta_step, p.path_smooth, best_lcnt, parent_out),
            dd_leaf_gain(rg_d, rh_d, p.lambda_l1, l2_cat,
                         p.max_delta_step, p.path_smooth, rcnt, parent_out));
      }
      dd net_gain = net_split_gain(gain_raw, min_gain_shift);
      if (!isnan(net_gain.hi) && (net_gain.hi > 0.0f || (net_gain.hi == 0.0f && net_gain.lo > 0.0f))) {
        dd pen = dd_mul(net_gain, dd_make(fm.penalty));
        uint bs[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        for (uint i = 0u; i <= best_k; ++i) {
          uint pos = (best_dir == 1) ? i : (used_bin - 1u - i);
          uint b = tg_act_bin[pos] & 0xFFu;
          bs[b >> 5] |= (1u << (b & 31u));
        }
        ulong bs_base = (ulong)tgid * 8ul;
        for (uint w = 0u; w < 8u; ++w) {
          out_cat_bitsets[bs_base + w] = bs[w];
        }
        uint bf = (cat_idx & 0xFFFFu) | (1u << 17);
        out_splits[lf] = {pen.hi, pen.lo, bf, best_lcnt, best_lg, best_lh, tot_g_i, tot_h_i};
        return;
      }
    }
    out_splits[lf] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, tot_g_i, tot_h_i};
  }
}

kernel void reduce_best_split_per_leaf(
    device const MetalSplitOut* in_splits [[buffer(0)]],
    device const uint* active_feats [[buffer(1)]],
    device const MetalFeatMeta* feat_meta [[buffer(2)]],
    device MetalBestLeafOut* out_best [[buffer(3)]],
    constant uint& num_active [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup float sg_ghi[4];
  threadgroup float sg_glo[4];
  threadgroup uint sg_act[4];
  threadgroup uint sg_rf[4];
  threadgroup uint sg_valid[4];

  device const MetalSplitOut* row = in_splits + (ulong)tgid * num_active;

  dd best_g = {-1e30f, 0.0f};
  uint best_a = 0u;
  uint best_rf = 0xFFFFFFFFu;
  bool found = false;

  for (uint a = tid; a < num_active; a += tg_size) {
    MetalSplitOut so = row[a];
    if ((so.bin_and_flag & (1u << 17)) == 0u) continue;
    uint feat = active_feats[a];
    MetalFeatMeta fm = feat_meta[feat];
    dd g = {so.gain_hi, so.gain_lo};
    if (isnan(g.hi) || (g.hi < 0.0f) || (g.hi == 0.0f && g.lo <= 0.0f)) continue;
    uint rf = fm.real_feat;
    bool take = !found || dd_gt(g, best_g) ||
                (g.hi == best_g.hi && g.lo == best_g.lo && rf < best_rf);
    if (take) {
      found = true;
      best_g = g;
      best_a = a;
      best_rf = rf;
    }
  }

  for (ushort mask = 16u; mask >= 1u; mask >>= 1) {
    float og_hi = simd_shuffle_xor(best_g.hi, mask);
    float og_lo = simd_shuffle_xor(best_g.lo, mask);
    uint oa = simd_shuffle_xor(best_a, mask);
    uint orf = simd_shuffle_xor(best_rf, mask);
    uint of = simd_shuffle_xor(found ? 1u : 0u, mask);
    if (of != 0u) {
      dd og = {og_hi, og_lo};
      bool take = !found || dd_gt(og, best_g) ||
                  (og.hi == best_g.hi && og.lo == best_g.lo && orf < best_rf);
      if (take) {
        found = true;
        best_g = og;
        best_a = oa;
        best_rf = orf;
      }
    }
  }

  if (tg_size <= 32u) {
    if (tid == 0u) {
      if (found) {
        MetalSplitOut win = row[best_a];
        out_best[tgid] = {win.gain_hi, win.gain_lo, win.bin_and_flag, win.left_count,
                          win.left_g, win.left_h, win.tot_g, win.tot_h, best_a, active_feats[best_a]};
      } else {
        out_best[tgid] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, 0L, 0L, 0u, 0u};
      }
    }
    return;
  }

  uint lane = tid & 31u;
  uint sg = tid >> 5;
  if (lane == 0u) {
    sg_ghi[sg] = best_g.hi;
    sg_glo[sg] = best_g.lo;
    sg_act[sg] = best_a;
    sg_rf[sg] = best_rf;
    sg_valid[sg] = found ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    bool gfound = false;
    dd gg = {-1e30f, 0.0f};
    uint ga = 0u;
    uint grf = 0xFFFFFFFFu;
    uint nsg = tg_size >> 5;
    for (uint s = 0u; s < nsg; ++s) {
      if (sg_valid[s] == 0u) continue;
      dd og = {sg_ghi[s], sg_glo[s]};
      uint orf = sg_rf[s];
      bool take = !gfound || dd_gt(og, gg) ||
                  (og.hi == gg.hi && og.lo == gg.lo && orf < grf);
      if (take) {
        gfound = true;
        gg = og;
        ga = sg_act[s];
        grf = orf;
      }
    }
    if (gfound) {
      MetalSplitOut win = row[ga];
      out_best[tgid] = {win.gain_hi, win.gain_lo, win.bin_and_flag, win.left_count,
                        win.left_g, win.left_h, win.tot_g, win.tot_h, ga, active_feats[ga]};
    } else {
      out_best[tgid] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, 0L, 0L, 0u, 0u};
    }
  }
}

kernel void reduce_and_rescore_best_split_per_leaf(
    device const MetalSplitOut* in_splits [[buffer(0)]],
    device const uint* active_feats [[buffer(1)]],
    device const MetalFeatMeta* feat_meta [[buffer(2)]],
    device MetalBestLeafOut* out_best [[buffer(3)]],
    constant uint& num_active [[buffer(4)]],
    device const MetalSplitLeafDesc* leaves [[buffer(5)]],
    constant MetalSplitDispatchParams& p [[buffer(6)]],
    device const atomic_uint* node_masks [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup float sg_ghi[4];
  threadgroup float sg_glo[4];
  threadgroup uint sg_act[4];
  threadgroup uint sg_rf[4];
  threadgroup uint sg_valid[4];

  device const MetalSplitOut* row = in_splits + (ulong)tgid * num_active;

  dd best_g = {-1e30f, 0.0f};
  uint best_a = 0u;
  uint best_rf = 0xFFFFFFFFu;
  bool found = false;

  // Single-simdgroup fast path (num_active <= 32): zero barriers, single read of row[tid].
  if (tg_size <= 32u) {
    const bool in_range = tid < num_active;
    const uint bf = in_range ? row[tid].bin_and_flag : 0u;
    const bool allowed = in_range && ((bf & (1u << 17)) != 0u) &&
                         node_has_feature(node_masks, p.sample_features, p.num_active, tgid, tid);
    const bool deferred = allowed && ((bf & kSplitGainDeferred) != 0u);
    const float g_hi = allowed ? row[tid].gain_hi : -INFINITY;
    const float top = simd_max(deferred ? g_hi : -INFINITY);
    const float survives = top * (1.0f - 4e-6f);
    if (allowed && (!deferred || g_hi >= survives)) {
      const MetalSplitOut so = row[tid];
      const uint feat = active_feats[tid];
      const MetalFeatMeta fm = feat_meta[feat];
      dd g = {so.gain_hi, so.gain_lo};
      if (deferred) {
        g = exact_split_gain(leaves[tgid], p, so.left_g, so.left_h, so.tot_g, so.tot_h, so.left_count, fm.penalty);
      }
      if (!isnan(g.hi) && (g.hi > 0.0f || (g.hi == 0.0f && g.lo > 0.0f))) {
        found = true;
        best_g = g;
        best_a = tid;
        best_rf = fm.real_feat;
      }
    }
    for (ushort mask = 16u; mask >= 1u; mask >>= 1) {
      float og_hi = simd_shuffle_xor(best_g.hi, mask);
      float og_lo = simd_shuffle_xor(best_g.lo, mask);
      uint oa = simd_shuffle_xor(best_a, mask);
      uint orf = simd_shuffle_xor(best_rf, mask);
      uint of = simd_shuffle_xor(found ? 1u : 0u, mask);
      if (of != 0u) {
        dd og = {og_hi, og_lo};
        bool take = !found || dd_gt(og, best_g) ||
                    (og.hi == best_g.hi && og.lo == best_g.lo && orf < best_rf);
        if (take) {
          found = true;
          best_g = og;
          best_a = oa;
          best_rf = orf;
        }
      }
    }
    if (tid == 0u) {
      if (found) {
        MetalSplitOut win = row[best_a];
        out_best[tgid] = {best_g.hi, best_g.lo, win.bin_and_flag & ~kSplitGainDeferred, win.left_count,
                          win.left_g, win.left_h, win.tot_g, win.tot_h, best_a, active_feats[best_a]};
      } else {
        out_best[tgid] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, 0L, 0L, 0u, 0u};
      }
    }
    return;
  }

  // Single-precision gains are sums of two positive terms with a relative error below 1e-6, so the best split is
  // among those this close to the largest.
  float top = -INFINITY;
  for (uint a = tid; a < num_active; a += tg_size) {
    if ((row[a].bin_and_flag & kSplitGainDeferred) != 0u && node_has_feature(node_masks, p.sample_features, p.num_active, tgid, a)) top = max(top, row[a].gain_hi);
  }
  top = simd_max(top);
  if ((tid & 31u) == 0u) sg_ghi[tid >> 5] = top;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 0u; s < (tg_size >> 5); ++s) top = max(top, sg_ghi[s]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float survives = top * (1.0f - 4e-6f);
  const MetalSplitLeafDesc ld = leaves[tgid];

  for (uint a = tid; a < num_active; a += tg_size) {
    const uint bf = row[a].bin_and_flag;
    if ((bf & (1u << 17)) == 0u || !node_has_feature(node_masks, p.sample_features, p.num_active, tgid, a)) continue;
    const bool deferred = (bf & kSplitGainDeferred) != 0u;
    if (deferred && row[a].gain_hi < survives) continue;
    MetalSplitOut so = row[a];
    uint feat = active_feats[a];
    MetalFeatMeta fm = feat_meta[feat];
    dd g = {so.gain_hi, so.gain_lo};
    if (deferred) {
      g = exact_split_gain(ld, p, so.left_g, so.left_h, so.tot_g, so.tot_h, so.left_count, fm.penalty);
    }
    if (isnan(g.hi) || (g.hi < 0.0f) || (g.hi == 0.0f && g.lo <= 0.0f)) continue;
    uint rf = fm.real_feat;
    bool take = !found || dd_gt(g, best_g) ||
                (g.hi == best_g.hi && g.lo == best_g.lo && rf < best_rf);
    if (take) {
      found = true;
      best_g = g;
      best_a = a;
      best_rf = rf;
    }
  }

  for (ushort mask = 16u; mask >= 1u; mask >>= 1) {
    float og_hi = simd_shuffle_xor(best_g.hi, mask);
    float og_lo = simd_shuffle_xor(best_g.lo, mask);
    uint oa = simd_shuffle_xor(best_a, mask);
    uint orf = simd_shuffle_xor(best_rf, mask);
    uint of = simd_shuffle_xor(found ? 1u : 0u, mask);
    if (of != 0u) {
      dd og = {og_hi, og_lo};
      bool take = !found || dd_gt(og, best_g) ||
                  (og.hi == best_g.hi && og.lo == best_g.lo && orf < best_rf);
      if (take) {
        found = true;
        best_g = og;
        best_a = oa;
        best_rf = orf;
      }
    }
  }

  uint lane = tid & 31u;
  uint sg = tid >> 5;
  if (lane == 0u) {
    sg_ghi[sg] = best_g.hi;
    sg_glo[sg] = best_g.lo;
    sg_act[sg] = best_a;
    sg_rf[sg] = best_rf;
    sg_valid[sg] = found ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    bool gfound = false;
    dd gg = {-1e30f, 0.0f};
    uint ga = 0u;
    uint grf = 0xFFFFFFFFu;
    uint nsg = tg_size >> 5;
    for (uint s = 0u; s < nsg; ++s) {
      if (sg_valid[s] == 0u) continue;
      dd og = {sg_ghi[s], sg_glo[s]};
      uint orf = sg_rf[s];
      bool take = !gfound || dd_gt(og, gg) ||
                  (og.hi == gg.hi && og.lo == gg.lo && orf < grf);
      if (take) {
        gfound = true;
        gg = og;
        ga = sg_act[s];
        grf = orf;
      }
    }
    if (gfound) {
      MetalSplitOut win = row[ga];
      out_best[tgid] = {gg.hi, gg.lo, win.bin_and_flag & ~kSplitGainDeferred, win.left_count,
                        win.left_g, win.left_h, win.tot_g, win.tot_h, ga, active_feats[ga]};
    } else {
      out_best[tgid] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, 0L, 0L, 0u, 0u};
    }
  }
}

// ============================================================================
// 3. COMPLETE DEVICE TREE KERNELS (PING-PONG LEVEL PARTITION + ADVANCE)
// ============================================================================

inline bool dev_go_left(uint bin, uint threshold, uint num_bin, uint default_bin,
                        uint missing_mode, uint default_left,
                        uint is_categorical, thread const uint* cat_bs) {
  if (is_categorical != 0u) {
    return ((cat_bs[bin >> 5] >> (bin & 31u)) & 1u) != 0u;
  }
  if (missing_mode == 0u && bin == default_bin) return default_left != 0u;
  if ((missing_mode == 1u || missing_mode == 3u) && bin + 1u == num_bin) return default_left != 0u;
  return bin <= threshold;
}

// 1 threadgroup of 256 threads per level: filters valid splits, enforces num_leaves cap,
// builds partition tasks & 2048-row tiles, writes indirect args for part_count/part_scatter.
// In-place exclusive prefix sum of v[0..n) by a threadgroup of 256 threads; returns the total to every thread.
inline uint tg_exclusive_scan(threadgroup uint* v, uint n, threadgroup uint* sg_sums, uint tid, uint tg_size) {
  const uint sg = tid >> 5;
  const uint num_sg = tg_size >> 5;
  uint run = 0u;
  for (uint base = 0u; base < n; base += tg_size) {
    const uint i = base + tid;
    const uint x = (i < n) ? v[i] : 0u;
    const uint before = simd_prefix_exclusive_sum(x);
    const uint sum = simd_sum(x);
    if ((tid & 31u) == 0u) sg_sums[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint offset = run;
    for (uint j = 0u; j < num_sg; ++j) {
      if (j < sg) offset += sg_sums[j];
      run += sg_sums[j];
    }
    if (i < n) v[i] = offset + before;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  return run;
}

// Index of the last entry of the ascending v[0..n) that is <= x. Entries that own no range repeat the next offset,
// so they are never the last one.
inline uint tg_owner_of(threadgroup const uint* v, uint n, uint x) {
  uint lo = 0u;
  uint hi = n;
  while (lo + 1u < hi) {
    const uint mid = (lo + hi) >> 1;
    if (v[mid] <= x) lo = mid;
    else hi = mid;
  }
  return lo;
}

// One level has at most this many leaves (kMaxCompleteDeviceTreeDepth and kMaxSelectiveDeviceTreeLeaves on the
// host): the arrays below are
// threadgroup memory, which ends at 32 KB.
constant uint kMaxLevelLeaves = 2048u;

kernel void dev_part_plan_level(
    device const MetalBestLeafOut* best_out [[buffer(0)]],
    device const MetalFeatMeta* feat_meta [[buffer(1)]],
    device const uint* frontier_ids [[buffer(2)]],
    device const MetalDevLeafState* leaf_state [[buffer(3)]],
    device const MetalDevTreeCtrl* ctrl [[buffer(4)]],
    device MetalDevLevelState* lstate [[buffer(5)]],
    device MetalDevPartTask* part_tasks [[buffer(6)]],
    device MetalDevPartTile* part_tiles [[buffer(7)]],
    device MetalIndirectEntry* cur_indirect [[buffer(8)]],
    device const uint* split_cat_bitsets [[buffer(9)]],
    constant MetalDevTreeConfig& cfg [[buffer(10)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{  threadgroup float tg_ghi[kMaxLevelLeaves];
  threadgroup float tg_glo[kMaxLevelLeaves];
  threadgroup uint tg_scan[kMaxLevelLeaves];
  threadgroup ushort tg_task_idx[kMaxLevelLeaves];  // 0xFFFF: this leaf does not split
  threadgroup uint tg_sg[8];

  const uint rem_splits = (ctrl->max_leaves > ctrl->num_leaves) ? (ctrl->max_leaves - ctrl->num_leaves) : 0u;
  const uint base_right = ctrl->num_leaves;
  const uint impl_iota0 = lstate->implicit_iota;
  const uint Ke = (rem_splits > 0u) ? min(lstate->K_eval, kMaxLevelLeaves) : 0u;

  // 1. Leaves that can split
  for (uint k = tid; k < Ke; k += tg_size) {
    const MetalBestLeafOut blo = best_out[k];
    bool valid = (blo.bin_and_flag & (1u << 17)) != 0u && !isnan(blo.gain_hi) && blo.gain_hi >= 0.0f &&
                 !(blo.gain_hi == 0.0f && blo.gain_lo <= 0.0f);
    if (valid) {
      const MetalDevLeafState st = leaf_state[frontier_ids[k]];
      valid = st.depth < cfg.max_depth && st.count >= 2u * cfg.min_data_in_leaf &&
              blo.left_count != 0u && blo.left_count < st.count;
    }
    tg_ghi[k] = blo.gain_hi;
    tg_glo[k] = blo.gain_lo;
    tg_scan[k] = valid ? 1u : 0u;
    tg_task_idx[k] = valid ? 0u : 0xFFFFu;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint ntasks = tg_exclusive_scan(tg_scan, Ke, tg_sg, tid, tg_size);

  // 2. More of them than the tree may still grow: the best ones
  if (ntasks > rem_splits) {
    for (uint k = tid; k < Ke; k += tg_size) {
      uint keep = 0u;
      if (tg_task_idx[k] != 0xFFFFu) {
        const dd gk = {tg_ghi[k], tg_glo[k]};
        const uint lid = frontier_ids[k];
        uint rank = 0u;
        for (uint j = 0u; j < Ke; ++j) {
          if (tg_task_idx[j] == 0xFFFFu) continue;
          const dd gj = {tg_ghi[j], tg_glo[j]};
          if (dd_gt(gj, gk) || (gj.hi == gk.hi && gj.lo == gk.lo && frontier_ids[j] < lid)) ++rank;
        }
        keep = (rank < rem_splits) ? 1u : 0u;
      }
      tg_scan[k] = keep;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = tid; k < Ke; k += tg_size) {
      if (tg_scan[k] == 0u) tg_task_idx[k] = 0xFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ntasks = tg_exclusive_scan(tg_scan, Ke, tg_sg, tid, tg_size);
  }

  // 3. Number the tasks and their tiles
  for (uint k = tid; k < Ke; k += tg_size) {
    uint tiles = 0u;
    if (tg_task_idx[k] != 0xFFFFu) {
      tg_task_idx[k] = (ushort)tg_scan[k];
      tiles = (leaf_state[frontier_ids[k]].count + kPartTileSize - 1u) / kPartTileSize;
    }
    tg_scan[k] = tiles;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint tot_tiles = tg_exclusive_scan(tg_scan, Ke, tg_sg, tid, tg_size);
  if (tid == 0u) {
    lstate->num_part_tasks = ntasks;
    lstate->total_tiles = tot_tiles;
    cur_indirect[0] = {tot_tiles, 1u, 1u, 0u};  // kIndirectPartTiles
  }

  for (uint k = tid; k < Ke; k += tg_size) {
    if (tg_task_idx[k] == 0xFFFFu) continue;
    const uint task_i = tg_task_idx[k];
    const uint lid = frontier_ids[k];
    MetalBestLeafOut blo = best_out[k];
    MetalDevLeafState st = leaf_state[lid];
    MetalFeatMeta fm = feat_meta[blo.best_feat];
    uint ntiles = (st.count + kPartTileSize - 1u) / kPartTileSize;

    MetalDevPartTask t{};
    t.leaf_id = lid;
    t.right_id = base_right + task_i;
    t.split_feat = blo.best_feat;
    t.threshold = blo.bin_and_flag & 0xFFFFu;
    t.default_bin = fm.default_bin;
    t.missing_mode = fm.missing_mode;
    t.num_bin = fm.num_bin;
    t.default_left = (blo.bin_and_flag >> 16) & 1u;
    t.implicit_iota = (st.depth == 0u) ? impl_iota0 : 0u;
    t.begin = st.begin;
    t.count = st.count;
    t.tile_offset = tg_scan[k];
    t.num_tiles = ntiles;
    t.left_count = 0u;
    t.left_g = blo.left_g;
    t.left_h = blo.left_h;
    t.tot_g = blo.tot_g;
    t.tot_h = blo.tot_h;
    t.is_categorical = fm.is_categorical;
    if (fm.is_categorical != 0u) {
      uint cat_idx = blo.bin_and_flag & 0xFFFFu;
      ulong bs_base = ((ulong)k * cfg.num_active_cat + cat_idx) * 8ul;
      for (uint w = 0u; w < 8u; ++w) {
        t.cat_bitset[w] = split_cat_bitsets[bs_base + w];
      }
    } else {
      for (uint w = 0u; w < 8u; ++w) {
        t.cat_bitset[w] = 0u;
      }
    }
    t.src_parity = st.buf_parity;
    t.monotone_type = fm.monotone_type;
    t.pad_task2 = 0u;
    part_tasks[task_i] = t;
  }

  for (uint ti = tid; ti < tot_tiles; ti += tg_size) {
    const uint k = tg_owner_of(tg_scan, Ke, ti);
    const MetalDevLeafState st = leaf_state[frontier_ids[k]];
    const uint ts = st.begin + (ti - tg_scan[k]) * kPartTileSize;
    part_tiles[ti] = {tg_task_idx[k], ts, min(st.begin + st.count, ts + kPartTileSize), 0u, 0u, 0u, 0u, 0u};
  }
}

// Leaf-wise growth by levels. A tree that always splits its best leaf ends up with the splits whose smallest gain on
// the path from the root (the key) is among the best_first_splits largest. So a leaf can be given up as soon as that
// many known splits have larger keys, and every level needs to split only the leaves that remain: this kernel marks
// the others as unsplittable. Keys tie where a split has a larger gain than one above it. Ties count as remaining,
// and dev_finish_best_first picks the right ones in the end; only if that makes too many splits is the true order
// followed here as well.
inline bool bf_before(float4 a, float4 b) {  // {gain, leaf}: the larger gain, then the smaller leaf
  return a.x > b.x || (a.x == b.x && (a.y > b.y || (a.y == b.y && as_type<uint>(a.z) < as_type<uint>(b.z))));
}

template <typename Heap>
inline void bf_push(Heap heap, thread uint& size, float4 x) {
  uint i = size++;
  while (i > 0u) {
    const uint up = (i - 1u) >> 1;
    if (!bf_before(x, heap[up])) break;
    heap[i] = heap[up];
    i = up;
  }
  heap[i] = x;
}

template <typename Heap>
inline float4 bf_pop(Heap heap, thread uint& size) {
  const float4 top = heap[0];
  const float4 x = heap[--size];
  uint i = 0u;
  while (2u * i + 1u < size) {
    uint c = 2u * i + 1u;
    if (c + 1u < size && bf_before(heap[c + 1u], heap[c])) ++c;
    if (!bf_before(heap[c], x)) break;
    heap[i] = heap[c];
    i = c;
  }
  heap[i] = x;
  return top;
}

constant uint kBestFirstOpenLeaf = 0x80000000u;

// Levels after the last one of a best-first tree are not even planned: they have to be empty from the start.
kernel void dev_clear_levels(
    device MetalDevLevelState* lstate [[buffer(0)]],
    device MetalIndirectEntry* indirect [[buffer(1)]],
    constant uint& slots_per_level [[buffer(2)]],
    uint level [[thread_position_in_grid]])
{
  if (level > 0u) lstate[level] = {0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u};  // the host writes the first
  for (uint s = 0u; s < slots_per_level; ++s) indirect[level * slots_per_level + s] = {0u, 1u, 1u, 0u};
}

kernel void dev_select_best_first(
    device MetalBestLeafOut* best_out [[buffer(0)]],
    device const uint* frontier_ids [[buffer(1)]],
    device const MetalDevLeafState* leaf_state [[buffer(2)]],
    device const MetalDevTreeCtrl* ctrl [[buffer(3)]],
    device const MetalDevLevelState* lstate [[buffer(4)]],
    device MetalBestFirstNode* bf_splits [[buffer(5)]],
    device MetalBestFirstNode* bf_leaves [[buffer(6)]],
    device float4* heap [[buffer(7)]],
    constant MetalDevTreeConfig& cfg [[buffer(8)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup float2 tg_key[kMaxLevelLeaves];
  threadgroup uchar tg_open[kMaxLevelLeaves];
  threadgroup uint tg_sg[8];
  const uint Ke = min(lstate->K_eval, kMaxLevelLeaves);
  if (Ke == 0u) return;
  const uint num_splits = ctrl->num_splits_recorded;
  const uint budget = cfg.best_first_splits;

  uint open = 0u;
  for (uint k = tid; k < Ke; k += tg_size) {
    const MetalBestLeafOut blo = best_out[k];
    const uint lid = frontier_ids[k];
    const MetalDevLeafState st = leaf_state[lid];
    const bool valid = (blo.bin_and_flag & (1u << 17)) != 0u && !isnan(blo.gain_hi) && blo.gain_hi >= 0.0f &&
                       !(blo.gain_hi == 0.0f && blo.gain_lo <= 0.0f) && st.depth < cfg.max_depth &&
                       st.count >= 2u * cfg.min_data_in_leaf && blo.left_count != 0u && blo.left_count < st.count;
    const dd gain = {blo.gain_hi, blo.gain_lo};
    MetalBestFirstNode leaf = (num_splits == 0u)
        ? MetalBestFirstNode{blo.gain_hi, blo.gain_lo, 0.0f, 0.0f, 0.0f, 0.0f, kNoNode, kNoNode, kNoNode, 0u}
        : bf_leaves[lid];
    const dd above = {leaf.key_hi, leaf.key_lo};
    const dd key = dd_gt(above, gain) ? gain : above;
    leaf.key_hi = key.hi;
    leaf.key_lo = key.lo;
    leaf.gain_hi = blo.gain_hi;
    leaf.gain_lo = blo.gain_lo;
    bf_leaves[lid] = leaf;
    tg_key[k] = float2(key.hi, key.lo);
    tg_open[k] = valid ? 1u : 0u;
    open += valid ? 1u : 0u;
  }
  open = simd_sum(open);
  if ((tid & 31u) == 0u) tg_sg[tid >> 5] = open;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint num_open = 0u;
  for (uint j = 0u; j < (tg_size >> 5); ++j) num_open += tg_sg[j];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (num_splits + num_open <= budget) return;

  uint kept = 0u;
  for (uint k = tid; k < Ke; k += tg_size) {
    bool keep = tg_open[k] != 0u;
    if (keep) {
      const dd key = {tg_key[k].x, tg_key[k].y};
      uint rank = 0u;
      for (uint j = 0u; j < Ke; ++j) {
        if (tg_open[j] != 0u && dd_gt({tg_key[j].x, tg_key[j].y}, key)) ++rank;
      }
      for (uint j = 0u; j < num_splits && rank < budget; ++j) {
        if (dd_gt({bf_splits[j].key_hi, bf_splits[j].key_lo}, key)) ++rank;
      }
      keep = rank < budget;
    }
    if (!keep) best_out[k].bin_and_flag = 0u;
    kept += keep ? 1u : 0u;
  }
  kept = simd_sum(kept);
  if ((tid & 31u) == 0u) tg_sg[tid >> 5] = kept;
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  uint num_kept = 0u;
  for (uint j = 0u; j < (tg_size >> 5); ++j) num_kept += tg_sg[j];
  if (num_kept <= budget && num_splits + num_kept <= 4u * budget) return;

  // Follow the true order: what is reached within the budget. Leaves are numbered as they are reached. Until then
  // the children of a split that are in this level are linked as open leaves.
  for (uint k = tid; k < Ke; k += tg_size) {
    const uint origin = bf_leaves[frontier_ids[k]].origin;
    if ((best_out[k].bin_and_flag & (1u << 17)) != 0u && origin != kNoNode) {
      if ((origin & 1u) != 0u) bf_splits[origin >> 1].right = k | kBestFirstOpenLeaf;
      else bf_splits[origin >> 1].left = k | kBestFirstOpenLeaf;
    }
    tg_open[k] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (tid == 0u && num_splits > 0u) {
    uint size = 0u;
    uint next_leaf = 1u;
    bf_push(heap, size, float4(bf_splits[0].gain_hi, bf_splits[0].gain_lo, as_type<float>(0u), as_type<float>(0u)));
    for (uint popped = 0u; popped < budget && size > 0u; ++popped) {
      const float4 top = bf_pop(heap, size);
      const uint at = as_type<uint>(top.w);
      const uint leaf = as_type<uint>(top.z);
      const uint right_leaf = next_leaf++;
      if ((at & kBestFirstOpenLeaf) != 0u) {
        tg_open[at & ~kBestFirstOpenLeaf] = 1u;
        continue;
      }
      const uint child[2] = {bf_splits[at].left, bf_splits[at].right};
      for (uint c = 0u; c < 2u; ++c) {
        if (child[c] == kNoNode) continue;
        const bool is_open = (child[c] & kBestFirstOpenLeaf) != 0u;
        const uint k = child[c] & ~kBestFirstOpenLeaf;
        const float2 gain = is_open ? float2(best_out[k].gain_hi, best_out[k].gain_lo)
                                    : float2(bf_splits[k].gain_hi, bf_splits[k].gain_lo);
        bf_push(heap, size, float4(gain, as_type<float>(c == 0u ? leaf : right_leaf), as_type<float>(child[c])));
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  for (uint k = tid; k < Ke; k += tg_size) {
    const uint origin = bf_leaves[frontier_ids[k]].origin;
    if (origin != kNoNode && (best_out[k].bin_and_flag & (1u << 17)) != 0u) {
      if ((origin & 1u) != 0u) bf_splits[origin >> 1].right = kNoNode;
      else bf_splits[origin >> 1].left = kNoNode;
    }
    if (tg_open[k] == 0u) best_out[k].bin_and_flag = 0u;
  }
}

// The finished tree of leaf-wise growth by levels: makes the splits again in the order of a tree that always splits
// its best leaf, and numbers the leaves accordingly. Every leaf that was grown stays in leaf_state, with the output of
// the finished leaf that it is a part of. Does nothing but say so if the tree needs more levels.
kernel void dev_finish_best_first(
    device const MetalDevSplitRecord* grown [[buffer(0)]],
    device const uint* grown_cat_bitsets [[buffer(1)]],
    device MetalBestFirstNode* bf_splits [[buffer(2)]],
    device const MetalBestFirstNode* bf_leaves [[buffer(3)]],
    device MetalDevLeafState* leaf_state [[buffer(4)]],
    device MetalDevTreeCtrl* ctrl [[buffer(5)]],
    device const MetalDevLevelState* next_lstate [[buffer(6)]],
    device MetalDevSplitRecord* split_records [[buffer(7)]],
    device uint* cat_bitsets [[buffer(8)]],
    device float4* heap [[buffer(9)]],
    constant MetalDevTreeConfig& cfg [[buffer(10)]],
    constant uint& is_last_level [[buffer(11)]],
    device float2* leaf_out [[buffer(12)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  const bool unfinished = is_last_level == 0u && next_lstate->K_eval > 0u;
  const uint num_splits = ctrl->num_splits_recorded;
  const uint num_leaves = ctrl->num_leaves;
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0u) ctrl->unfinished = unfinished ? 1u : 0u;
  if (unfinished || num_splits == 0u) return;
  if (tid == 0u) {
    uint size = 0u;
    uint kept = 0u;
    bf_push(heap, size, float4(bf_splits[0].gain_hi, bf_splits[0].gain_lo, as_type<float>(0u), as_type<float>(0u)));
    while (kept < cfg.best_first_splits && size > 0u) {
      const float4 top = bf_pop(heap, size);
      const uint at = as_type<uint>(top.w);
      const uint leaf = as_type<uint>(top.z);
      MetalDevSplitRecord record = grown[at];
      record.parent_leaf = leaf;
      split_records[kept] = record;
      if (cfg.num_active_cat > 0u) {
        for (uint w = 0u; w < 8u; ++w) cat_bitsets[kept * 8u + w] = grown_cat_bitsets[at * 8u + w];
      }
      ++kept;
      bf_splits[at].kept = 1u;
      const uint child[2] = {bf_splits[at].left, bf_splits[at].right};
      for (uint c = 0u; c < 2u; ++c) {
        // Output of the child as a finished leaf; written again further down if the child's own split is kept
        const uint grown_leaf = (c == 0u) ? grown[at].parent_leaf : at + 1u;
        leaf_out[c == 0u ? leaf : kept] =
            (child[c] == kNoNode) ? float2(leaf_state[grown_leaf].parent_out_hi, leaf_state[grown_leaf].parent_out_lo)
                                  : float2(bf_splits[child[c]].out_hi, bf_splits[child[c]].out_lo);
        if (child[c] == kNoNode) continue;
        bf_push(heap, size, float4(bf_splits[child[c]].gain_hi, bf_splits[child[c]].gain_lo,
                                   as_type<float>(c == 0u ? leaf : kept), as_type<float>(child[c])));
      }
    }
    ctrl->num_splits_recorded = kept;
    // Splits below a finished leaf: its output. Splits come after the ones above them.
    for (uint s = 1u; s < num_splits; ++s) {
      const uint above = bf_splits[s].origin >> 1;
      if (bf_splits[above].kept == 0u) {
        bf_splits[s].out_hi = bf_splits[above].out_hi;
        bf_splits[s].out_lo = bf_splits[above].out_lo;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_device);
  for (uint l = tid; l < num_leaves; l += tg_size) {
    const uint above = bf_leaves[l].origin >> 1;
    if (bf_splits[above].kept == 0u) {
      leaf_state[l].parent_out_hi = bf_splits[above].out_hi;
      leaf_state[l].parent_out_lo = bf_splits[above].out_lo;
    }
  }
}

kernel void dev_part_count_level(
    device const uchar* col_bins [[buffer(0)]],
    device const uchar* tiled_bins [[buffer(1)]],
    device const int* src_indices [[buffer(2)]],
    device const MetalDevPartTask* part_tasks [[buffer(3)]],
    device MetalDevPartTile* part_tiles [[buffer(4)]],
    device uint* part_bitmask [[buffer(5)]],
    constant MetalDevTreeConfig& cfg [[buffer(6)]],
    constant uint& skip_bitmask [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup uint sg_l[8];

  MetalDevPartTile tile = part_tiles[tgid];
  MetalDevPartTask task = part_tasks[tile.task_idx];

  uint cat_bs[8];
  if (task.is_categorical != 0u) {
    for (uint w = 0u; w < 8u; ++w) cat_bs[w] = task.cat_bitset[w];
  }

  uint lc = 0u;
  device const uchar* col = col_bins + (ulong)task.split_feat * cfg.N_pad;
  uint sfg = task.split_feat >> 3;
  uint sdf = task.split_feat & 7u;
  uint lane = tid & 31u;
  uint sg = tid >> 5;
  uint step = 0u;
  const bool write_bm = (skip_bitmask == 0u);

  for (uint base = tile.tile_start; base < tile.tile_end; base += tg_size, ++step) {
    uint i = base + tid;
    bool valid = (i < tile.tile_end);
    bool gl = false;
    if (valid) {
      uint row = (task.implicit_iota != 0u) ? i : (uint)src_indices[i];
      uint bin = (cfg.has_col_bins != 0u)
                     ? (uint)col[row]
                     : (uint)tiled_bins[((ulong)sfg * cfg.N_pad + row) * 8ul + sdf];
      gl = dev_go_left(bin, task.threshold, task.num_bin,
                       task.default_bin, task.missing_mode, task.default_left,
                       task.is_categorical, cat_bs);
    }
    if (write_bm) {
      uint mask = (uint)static_cast<simd_vote::vote_t>(simd_ballot(gl));
      if (lane == 0u) {
        part_bitmask[(ulong)tgid * 64ul + step * 8ul + sg] = mask;
      }
    }
    lc += gl ? 1u : 0u;
  }

  uint sl = simd_sum(lc);
  if (lane == 0u) {
    sg_l[sg] = sl;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint tl = 0u;
    uint nsg = tg_size >> 5;
    for (uint s = 0u; s < nsg; ++s) {
      tl += sg_l[s];
    }
    uint tot = tile.tile_end - tile.tile_start;
    part_tiles[tgid].left_cnt = tl;
    part_tiles[tgid].right_cnt = tot - tl;
  }
}

kernel void dev_part_scan_and_advance(
    device const MetalDevLevelState* cur_lstate [[buffer(0)]],
    device MetalDevPartTask* part_tasks [[buffer(1)]],
    device MetalDevPartTile* part_tiles [[buffer(2)]],
    device MetalDevLeafState* leaf_state [[buffer(3)]],
    device MetalDevTreeCtrl* ctrl [[buffer(4)]],
    device MetalDevSplitRecord* split_records [[buffer(5)]],
    device uint* next_frontier [[buffer(6)]],
    device MetalHistLeafDesc* next_hist_leaves [[buffer(7)]],
    device MetalSubPair* next_sub_pairs [[buffer(8)]],
    device MetalSplitLeafDesc* next_split_leaves [[buffer(9)]],
    device MetalDevLevelState* next_lstate [[buffer(10)]],
    device MetalIndirectEntry* next_indirect [[buffer(11)]],
    device uint* dev_tree_cat_bitsets [[buffer(12)]],
    constant MetalDevTreeConfig& cfg [[buffer(13)]],
    constant uint& cur_depth [[buffer(14)]],
    device MetalBestFirstNode* bf_splits [[buffer(15)]],
    device MetalBestFirstNode* bf_leaves [[buffer(16)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup uint tg_right_id[kMaxLevelLeaves];
  threadgroup uint tg_scan[kMaxLevelLeaves];
  threadgroup uint tg_sg[8];
  threadgroup uint tg_free[kMaxLevelLeaves];
  threadgroup ushort tg_free_slots[kMaxLevelLeaves];

  uint ntasks = cur_lstate->num_part_tasks;
  if (ntasks == 0u) {
    if (tid == 0u && cur_depth + 1u < cfg.max_depth) {
      *next_lstate = {0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u};
      for (uint s = 0u; s < 9u; ++s) {
        next_indirect[s] = {0u, 1u, 1u, 0u};
      }
    }
    return;
  }

  // Phase 1: prefix sum of the left counts over the tiles of all tasks. A task's own prefix is the difference to
  // its first tile; its rows that go right are the other rows before the tile.
  const uint num_tiles = cur_lstate->total_tiles;
  uint total_left = 0u;
  for (uint base = 0u; base < num_tiles; base += tg_size) {
    const uint ti = base + tid;
    const uint lc = (ti < num_tiles) ? part_tiles[ti].left_cnt : 0u;
    const uint before = simd_prefix_exclusive_sum(lc);
    const uint sum = simd_sum(lc);
    const uint sg = tid >> 5;
    if ((tid & 31u) == 0u) tg_sg[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint offset = total_left;
    for (uint j = 0u; j < (tg_size >> 5); ++j) {
      if (j < sg) offset += tg_sg[j];
      total_left += tg_sg[j];
    }
    if (ti < num_tiles) part_tiles[ti].pad = offset + before;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  for (uint ti = tid; ti < num_tiles; ti += tg_size) {
    const MetalDevPartTile tile = part_tiles[ti];
    const uint begin = part_tasks[tile.task_idx].begin;
    const uint left = tile.pad - part_tiles[part_tasks[tile.task_idx].tile_offset].pad;
    part_tiles[ti].left_out_base = begin + left;
    part_tiles[ti].right_out_base = (tile.tile_start - begin) - left;
  }

  // Phase 2A: number the splits. The plan never has more tasks than the tree may still grow.
  const uint dst_parity = (cur_depth + 1u) & 1u;
  const uint first_right = ctrl->num_leaves;
  const uint first_rec = ctrl->num_splits_recorded;
  for (uint s = tid; s < ntasks; s += tg_size) {
    const uint first_tile = part_tasks[s].tile_offset;
    const uint next_tile = first_tile + part_tasks[s].num_tiles;
    const uint lc = ((next_tile < num_tiles) ? part_tiles[next_tile].pad : total_left) - part_tiles[first_tile].pad;
    part_tasks[s].left_count = lc;
    const bool splits = lc != 0u && lc != part_tasks[s].count;
    if (!splits) leaf_state[part_tasks[s].leaf_id].buf_parity = dst_parity;
    tg_scan[s] = splits ? 1u : 0u;
    tg_right_id[s] = splits ? 0u : 0xFFFFFFFFu;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  const uint num_new = tg_exclusive_scan(tg_scan, ntasks, tg_sg, tid, tg_size);
  if (tid == 0u && num_new > 0u) {
    ctrl->num_leaves = first_right + num_new;
    ctrl->num_splits_recorded = first_rec + num_new;
    ctrl->did_any_split = 1u;
    ctrl->final_parity = dst_parity;
  }

  // Leaf-wise growth gives up leaves that cannot make it into the finished tree, and with them their histograms:
  // the smaller children take slots that no leaf of this level needs. There are twice as many as kept splits.
  const bool best_first = cfg.best_first_splits > 0u;
  if (best_first) {
    const uint num_slots = min(2u * (cfg.best_first_splits + 1u), kMaxLevelLeaves);
    for (uint i = tid; i < num_slots; i += tg_size) tg_free[i] = 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tid; s < ntasks; s += tg_size) {
      if (tg_right_id[s] != 0xFFFFFFFFu) tg_free[leaf_state[part_tasks[s].leaf_id].hist_slot] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint num_free = tg_exclusive_scan(tg_free, num_slots, tg_sg, tid, tg_size);
    for (uint i = tid; i < num_slots; i += tg_size) {
      const uint next = (i + 1u < num_slots) ? tg_free[i + 1u] : num_free;
      if (next != tg_free[i]) tg_free_slots[tg_free[i]] = (ushort)i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Phase 2B: All 256 threads compute dd_leaf_output, monotone bounds, split_records,
  // and leaf_state in parallel (eliminating Thread-0 serial dd_div bottleneck at depth 8-10).
  dd inv_g = {cfg.inv_scale_g_hi, cfg.inv_scale_g_lo};
  dd inv_h = {cfg.inv_scale_h_hi, cfg.inv_scale_h_lo};

  for (uint s = tid; s < ntasks; s += tg_size) {
    if (tg_right_id[s] == 0xFFFFFFFFu) continue;
    const uint actual_right = first_right + tg_scan[s];
    const uint rec_idx = first_rec + tg_scan[s];
    tg_right_id[s] = actual_right;
    part_tasks[s].right_id = actual_right;
    MetalDevPartTask t = part_tasks[s];
    uint lc = t.left_count;
    uint rc = t.count - lc;
    uint lid = t.leaf_id;

    split_records[rec_idx] = {lid, t.split_feat, t.threshold, t.default_left,
                              lc, rc, t.left_g, t.left_h, t.tot_g, t.tot_h};
    if (t.is_categorical != 0u) {
      ulong bs_out = (ulong)rec_idx * 8ul;
      for (uint w = 0u; w < 8u; ++w) {
        dev_tree_cat_bitsets[bs_out + w] = t.cat_bitset[w];
      }
    }

    MetalDevLeafState pst = leaf_state[lid];
    uint parent_slot = pst.hist_slot;
    uint child_depth = pst.depth + 1u;

    dd tot_g_d = dd_mul(dd_from_long(t.tot_g), inv_g);
    dd tot_h_eff = dd_add(dd_mul(dd_from_long(t.tot_h), inv_h), {0.0f, 2e-15f});
    dd lg_d = dd_mul(dd_from_long(t.left_g), inv_g);
    dd lh_eff = dd_add(dd_mul(dd_from_long(t.left_h), inv_h), {0.0f, 1e-15f});
    dd rg_d = dd_sub(tot_g_d, lg_d);
    dd rh_eff = dd_sub(tot_h_eff, lh_eff);
    dd par_out = {pst.parent_out_hi, pst.parent_out_lo};

    float eff_l2 = (t.is_categorical != 0u && t.num_bin > cfg.max_cat_to_onehot)
                       ? (cfg.lambda_l2 + cfg.cat_l2) : cfg.lambda_l2;
    dd l_out = dd_leaf_output(lg_d, lh_eff, cfg.lambda_l1, eff_l2,
                              cfg.max_delta_step, cfg.path_smooth, lc, par_out);
    dd r_out = dd_leaf_output(rg_d, rh_eff, cfg.lambda_l1, eff_l2,
                              cfg.max_delta_step, cfg.path_smooth, rc, par_out);

    dd l_min = {pst.min_out_hi, pst.min_out_lo};
    dd l_max = {pst.max_out_hi, pst.max_out_lo};
    dd r_min = l_min;
    dd r_max = l_max;
    if (cfg.use_monotone != 0u) {
      l_out = dd_clamp(l_out, l_min, l_max);
      r_out = dd_clamp(r_out, r_min, r_max);
      if (t.is_categorical == 0u && t.monotone_type != 0) {
        if ((t.monotone_type > 0 && dd_gt(l_out, r_out)) ||
            (t.monotone_type < 0 && dd_gt(r_out, l_out))) {
          dd avg = dd_clamp(dd_mul(dd_add(l_out, r_out), {0.5f, 0.0f}), l_min, l_max);
          l_out = avg;
          r_out = avg;
        }
        dd mid = dd_mul(dd_add(l_out, r_out), {0.5f, 0.0f});
        if (t.monotone_type > 0) {
          l_max = dd_min(l_max, mid);
          r_min = dd_max(r_min, mid);
        } else {
          l_min = dd_max(l_min, mid);
          r_max = dd_min(r_max, mid);
        }
      }
    }

    const uint new_slot = best_first ? (uint)tg_free_slots[tg_scan[s]] : actual_right;
    uint l_slot = (lc < rc) ? new_slot : parent_slot;
    uint r_slot = (lc < rc) ? parent_slot : new_slot;

    if (best_first) {
      MetalBestFirstNode node = bf_leaves[lid];
      node.out_hi = pst.parent_out_hi;
      node.out_lo = pst.parent_out_lo;
      node.left = node.right = kNoNode;
      node.kept = 0u;
      bf_splits[rec_idx] = node;
      MetalBestFirstNode child = node;
      child.origin = rec_idx * 2u;
      bf_leaves[lid] = child;
      child.origin = rec_idx * 2u + 1u;
      bf_leaves[actual_right] = child;
    }

    leaf_state[lid] = {t.begin, lc, l_slot, child_depth, dst_parity, child_name(pst.pad0, false),
                       lg_d.hi, lg_d.lo, lh_eff.hi, lh_eff.lo, l_out.hi, l_out.lo,
                       l_min.hi, l_min.lo, l_max.hi, l_max.lo};
    leaf_state[actual_right] = {t.begin + lc, rc, r_slot, child_depth, dst_parity, child_name(pst.pad0, true),
                                rg_d.hi, rg_d.lo, rh_eff.hi, rh_eff.lo, r_out.hi, r_out.lo,
                                r_min.hi, r_min.lo, r_max.hi, r_max.lo};
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  if (best_first) {
    for (uint s = tid; s < ntasks; s += tg_size) {
      if (tg_right_id[s] == 0xFFFFFFFFu) continue;
      const uint rec_idx = first_rec + tg_scan[s];
      const uint origin = bf_splits[rec_idx].origin;
      if (origin == kNoNode) continue;
      if ((origin & 1u) != 0u) bf_splits[origin >> 1].right = rec_idx;
      else bf_splits[origin >> 1].left = rec_idx;
    }
  }

  // Phase 2C: next level's histogram, subtraction and split descriptors. A pair of children needs one histogram
  // and one subtraction if either child can split again, and one evaluation per child that can.
  if (cur_depth + 1u >= cfg.max_depth) return;
  const uint child_depth = cur_depth + 1u;
  const float child_mpen = (cfg.use_monotone != 0u) ? compute_mono_penalty(child_depth, cfg.monotone_penalty) : 1.0f;
  const uint min_count = 2u * cfg.min_data_in_leaf;
  uint rows = 0u;
  for (uint s = tid; s < ntasks; s += tg_size) {
    uint needs = 0u;  // histograms | evaluations << 16
    if (tg_right_id[s] != 0xFFFFFFFFu) {
      const uint lc = part_tasks[s].left_count;
      const uint rc = part_tasks[s].count - lc;
      const uint evals = (lc >= min_count ? 1u : 0u) + (rc >= min_count ? 1u : 0u);
      if (evals > 0u) {
        needs = 1u | (evals << 16);
        rows += min(lc, rc);
      }
    }
    tg_scan[s] = needs;
  }
  rows = simd_sum(rows);
  if ((tid & 31u) == 0u) tg_sg[tid >> 5] = rows;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint next_comp_rows = 0u;
  for (uint j = 0u; j < (tg_size >> 5); ++j) next_comp_rows += tg_sg[j];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint needs_total = tg_exclusive_scan(tg_scan, ntasks, tg_sg, tid, tg_size);
  const uint next_comp = needs_total & 0xFFFFu;
  const uint next_eval = needs_total >> 16;

  for (uint s = tid; s < ntasks; s += tg_size) {
    const uint actual_right = tg_right_id[s];
    if (actual_right == 0xFFFFFFFFu) continue;
    const uint lid = part_tasks[s].leaf_id;
    const uint lc = part_tasks[s].left_count;
    const uint rc = part_tasks[s].count - lc;
    const uint ids[2] = {(lc < rc) ? lid : actual_right, (lc < rc) ? actual_right : lid};  // smaller, larger
    const bool ok[2] = {min(lc, rc) >= min_count, max(lc, rc) >= min_count};
    if (!ok[0] && !ok[1]) continue;
    const uint comp = tg_scan[s] & 0xFFFFu;
    const uint eval = tg_scan[s] >> 16;
    const MetalDevLeafState st[2] = {leaf_state[ids[0]], leaf_state[ids[1]]};
    next_hist_leaves[comp] = {st[0].begin, st[0].count, st[0].hist_slot, dst_parity};
    next_sub_pairs[comp] = {st[1].hist_slot, st[0].hist_slot, ok[0] ? eval : 0u, ok[1] ? eval + (ok[0] ? 1u : 0u) : 0u,
                            (ok[0] ? 1u : 0u) | (ok[1] ? 2u : 0u), 0u, 0u, 0u};
    uint at = eval;
    for (uint c = 0u; c < 2u; ++c) {
      if (!ok[c]) continue;
      next_frontier[at] = ids[c];
      next_split_leaves[at] = {st[c].hist_slot, st[c].count, st[c].sum_g_hi, st[c].sum_g_lo,
                               st[c].sum_h_hi, st[c].sum_h_lo, st[c].parent_out_hi, st[c].parent_out_lo,
                               st[c].min_out_hi, st[c].min_out_lo, st[c].max_out_hi, st[c].max_out_lo,
                               child_mpen, ids[c], st[c].pad0, 0u};
      ++at;
    }
  }
  if (tid != 0u) return;

  const uint fgroups = (cfg.num_active + 7u) / 8u;
  const uint tasks = next_comp * fgroups;
  uint B_next = 1u;
  if (next_comp > 0u && tasks < 64u && next_comp_rows > 32768u) {
    const uint b_cap = min(16u, 32u / next_comp);
    B_next = max(1u, min(b_cap, 160u / max(1u, tasks)));
  }
  *next_lstate = {next_comp, next_comp, next_eval, B_next, 0u, 0u, 0u, 0u};
  next_indirect[0] = {0u, 1u, 1u, 0u};
  next_indirect[8] = {(next_eval > 0u) ? 1u : 0u, 1u, 1u, 0u};
  // Histograms that one threadgroup builds alone never need to leave its memory: one kernel does all three steps.
  const bool fused = cfg.fuse_split != 0u && B_next == 1u;
  next_indirect[7] = {fused ? next_comp * fgroups : 0u, 1u, 1u, 0u};
  next_indirect[1] = {fused ? 0u : next_comp * fgroups * B_next, 1u, 1u, 0u};
  next_indirect[2] = {(B_next > 1u && next_comp > 0u) ? (next_comp * cfg.num_active) : 0u, 1u, 1u, 0u};
  next_indirect[3] = {(next_comp > 0u && !fused) ? ((next_comp * cfg.num_active + 3u) / 4u) : 0u, 1u, 1u, 0u};
  next_indirect[4] = {(next_eval > 0u) ? ((next_eval * cfg.num_active + 3u) / 4u) : 0u, 1u, 1u, 0u};
  next_indirect[5] = {next_eval, 1u, 1u, 0u};
  next_indirect[6] = {next_eval * cfg.num_active_cat, 1u, 1u, 0u};
}

kernel void dev_part_scatter_level(
    device const uint* part_bitmask [[buffer(0)]],
    device const int* src_indices [[buffer(1)]],
    device int* dst_indices [[buffer(2)]],
    device const int2* src_gh [[buffer(3)]],
    device int2* dst_gh [[buffer(4)]],
    device const uint* src_packed [[buffer(5)]],
    device uint* dst_packed [[buffer(6)]],
    device const MetalDevPartTask* part_tasks [[buffer(7)]],
    device const MetalDevPartTile* part_tiles [[buffer(8)]],
    constant MetalDevTreeConfig& cfg [[buffer(9)]],
    constant uint& skip_gh_scatter [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup uint sg_tot[2][8];

  MetalDevPartTile tile = part_tiles[tgid];
  MetalDevPartTask task = part_tasks[tile.task_idx];

  uint cur_lbase = tile.left_out_base;
  uint cur_rbase = task.begin + task.left_count + tile.right_out_base;

  uint lane = tid & 31u;
  uint sg = tid >> 5;
  uint nsg = tg_size >> 5;
  const bool up16 = (cfg.use_packed16 != 0u);
  const bool do_gh = (skip_gh_scatter == 0u);
  uint step = 0u;

  for (uint base = tile.tile_start; base < tile.tile_end; base += tg_size, ++step) {
    uint i = base + tid;
    bool valid = (i < tile.tile_end);
    uint mask = part_bitmask[(ulong)tgid * 64ul + step * 8ul + sg];
    bool gl = valid && (((mask >> lane) & 1u) != 0u);
    uint pex_l = popcount(mask & ((1u << lane) - 1u));
    uint s_l = popcount(mask);
    uint cur_buf = step & 1u;
    if (lane == 0u) {
      sg_tot[cur_buf][sg] = s_l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint my_sg_off = 0u;
    uint step_l_tot = 0u;
    for (uint j = 0u; j < nsg; ++j) {
      uint v = sg_tot[cur_buf][j];
      if (j < sg) my_sg_off += v;
      step_l_tot += v;
    }
    uint active_cnt = min(tg_size, tile.tile_end - base);
    if (valid) {
      uint row = (task.implicit_iota != 0u) ? i : (uint)src_indices[i];
      uint l_rank = my_sg_off + pex_l;
      uint out_pos = gl ? (cur_lbase + l_rank) : (cur_rbase + (tid - l_rank));
      dst_indices[out_pos] = (int)row;
      if (do_gh) {
        if (up16) {
          dst_packed[out_pos] = src_packed[i];
        } else {
          dst_gh[out_pos] = src_gh[i];
        }
      }
    }
    cur_lbase += step_l_tot;
    cur_rbase += (active_cnt - step_l_tot);
  }
}

kernel void dev_sync_terminal_indices(
    device int* indices_a [[buffer(0)]],
    device int* indices_b [[buffer(1)]],
    device const MetalDevLeafState* leaf_state [[buffer(2)]],
    device const MetalDevTreeCtrl* ctrl [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  if (ctrl->did_any_split == 0u || tgid >= ctrl->num_leaves) return;
  MetalDevLeafState st = leaf_state[tgid];
  uint fp = ctrl->final_parity;
  if (st.buf_parity == fp || st.count == 0u) return;
  device const int* src = (st.buf_parity == 0u) ? indices_a : indices_b;
  device int* dst = (fp == 0u) ? indices_a : indices_b;
  uint end = st.begin + st.count;
  for (uint i = st.begin + tid; i < end; i += tg_size) {
    dst[i] = src[i];
  }
}

// ============================================================================
// 4. SELECTIVE LEAF-WISE DEVICE TREE KERNELS (1 CB PER LEAF-WISE TREE)
// ============================================================================

kernel void hist_tiled_8feat_lw_i32(
    device const ulong* tiled_bins [[buffer(0)]],
    device const int2* gh_a [[buffer(1)]],
    device const int2* gh_b [[buffer(2)]],
    device const int* indices_a [[buffer(3)]],
    device const int* indices_b [[buffer(4)]],
    device const MetalHistLeafDesc* leaves [[buffer(5)]],
    device int* hist_g [[buffer(6)]],
    device int* hist_h [[buffer(7)]],
    device int* partial_g [[buffer(8)]],
    device int* partial_h [[buffer(9)]],
    device const MetalDevLevelState* lstate [[buffer(10)]],
    constant MetalHistDispatchParams& p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup atomic_int tg_g[8 * 256];
  threadgroup atomic_int tg_h[8 * 256];
  for (uint k = tid; k < 2048u; k += tg_size) {
    atomic_store_explicit(&tg_g[k], 0, memory_order_relaxed);
    atomic_store_explicit(&tg_h[k], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint K = lstate->K_compute;
  uint B = lstate->blocks_per_task;
  if (K == 0u || B == 0u) return;

  uint tg_task = tgid / B;
  uint blk = tgid % B;
  uint fg = tg_task / K;
  uint leaf_idx = tg_task % K;
  uint a0 = fg * 8u;
  if (a0 >= p.num_active) return;
  uint nfeat = min(8u, p.num_active - a0);

  MetalHistLeafDesc ld = leaves[leaf_idx];
  device const int* data_indices = (ld.buf_parity == 0u) ? indices_a : indices_b;
  device const int2* gh_buf = (ld.buf_parity == 0u) ? gh_a : gh_b;
  uint start = ld.begin + (uint)(((ulong)blk * ld.count) / B);
  uint end = ld.begin + (uint)(((ulong)(blk + 1u) * ld.count) / B);
  device const ulong* tile_fg = tiled_bins + (ulong)fg * p.N_pad;
  const bool ch = (p.const_hess != 0u);

  uint stride2 = tg_size * 2u;
  uint i = start + tid;
  if (ch) {
    for (; i + tg_size < end; i += stride2) {
      uint row0 = (uint)data_indices[i];
      uint row1 = (uint)data_indices[i + tg_size];
      int2 gh0 = gh_buf[i];
      int2 gh1 = gh_buf[i + tg_size];
      ulong b8_0 = tile_fg[row0];
      ulong b8_1 = tile_fg[row1];
      if (nfeat == 8u) {
        for (uint df = 0u; df < 8u; ++df) {
          uint b0 = df * 256u + (uint)((b8_0 >> (df * 8u)) & 0xFFu);
          atomic_fetch_add_explicit(&tg_g[b0], gh0.x, memory_order_relaxed);
          atomic_fetch_add_explicit(&tg_h[b0], 1, memory_order_relaxed);
          uint b1 = df * 256u + (uint)((b8_1 >> (df * 8u)) & 0xFFu);
          atomic_fetch_add_explicit(&tg_g[b1], gh1.x, memory_order_relaxed);
          atomic_fetch_add_explicit(&tg_h[b1], 1, memory_order_relaxed);
        }
      } else {
        for (uint df = 0u; df < nfeat; ++df) {
          uint b0 = df * 256u + (uint)((b8_0 >> (df * 8u)) & 0xFFu);
          atomic_fetch_add_explicit(&tg_g[b0], gh0.x, memory_order_relaxed);
          atomic_fetch_add_explicit(&tg_h[b0], 1, memory_order_relaxed);
          uint b1 = df * 256u + (uint)((b8_1 >> (df * 8u)) & 0xFFu);
          atomic_fetch_add_explicit(&tg_g[b1], gh1.x, memory_order_relaxed);
          atomic_fetch_add_explicit(&tg_h[b1], 1, memory_order_relaxed);
        }
      }
    }
    if (i < end) {
      uint row = (uint)data_indices[i];
      int2 gh = gh_buf[i];
      ulong b8 = tile_fg[row];
      for (uint df = 0u; df < nfeat; ++df) {
        uint b = df * 256u + (uint)((b8 >> (df * 8u)) & 0xFFu);
        atomic_fetch_add_explicit(&tg_g[b], gh.x, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[b], 1, memory_order_relaxed);
      }
    }
  } else {
    for (; i + tg_size < end; i += stride2) {
      uint row0 = (uint)data_indices[i];
      uint row1 = (uint)data_indices[i + tg_size];
      int2 gh0 = gh_buf[i];
      int2 gh1 = gh_buf[i + tg_size];
      ulong b8_0 = tile_fg[row0];
      ulong b8_1 = tile_fg[row1];
      if (nfeat == 8u) {
        for (uint df = 0u; df < 8u; ++df) {
          uint b0 = df * 256u + (uint)((b8_0 >> (df * 8u)) & 0xFFu);
          atomic_fetch_add_explicit(&tg_g[b0], gh0.x, memory_order_relaxed);
          atomic_fetch_add_explicit(&tg_h[b0], gh0.y, memory_order_relaxed);
          uint b1 = df * 256u + (uint)((b8_1 >> (df * 8u)) & 0xFFu);
          atomic_fetch_add_explicit(&tg_g[b1], gh1.x, memory_order_relaxed);
          atomic_fetch_add_explicit(&tg_h[b1], gh1.y, memory_order_relaxed);
        }
      } else {
        for (uint df = 0u; df < nfeat; ++df) {
          uint b0 = df * 256u + (uint)((b8_0 >> (df * 8u)) & 0xFFu);
          atomic_fetch_add_explicit(&tg_g[b0], gh0.x, memory_order_relaxed);
          atomic_fetch_add_explicit(&tg_h[b0], gh0.y, memory_order_relaxed);
          uint b1 = df * 256u + (uint)((b8_1 >> (df * 8u)) & 0xFFu);
          atomic_fetch_add_explicit(&tg_g[b1], gh1.x, memory_order_relaxed);
          atomic_fetch_add_explicit(&tg_h[b1], gh1.y, memory_order_relaxed);
        }
      }
    }
    if (i < end) {
      uint row = (uint)data_indices[i];
      int2 gh = gh_buf[i];
      ulong b8 = tile_fg[row];
      for (uint df = 0u; df < nfeat; ++df) {
        uint b = df * 256u + (uint)((b8 >> (df * 8u)) & 0xFFu);
        atomic_fetch_add_explicit(&tg_g[b], gh.x, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[b], gh.y, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device int* out_g = (B == 1u) ? hist_g : partial_g;
  device int* out_h = (B == 1u) ? hist_h : partial_h;
  if (tid < 256u) {
    for (uint df = 0u; df < nfeat; ++df) {
      int vg = atomic_load_explicit(&tg_g[df * 256u + tid], memory_order_relaxed);
      int vh = atomic_load_explicit(&tg_h[df * 256u + tid], memory_order_relaxed);
      ulong base_out;
      if (B == 1u) {
        base_out = ((ulong)ld.hist_slot * p.hist_stride + (a0 + df)) * 256ul + tid;
      } else {
        uint task_feat = leaf_idx * p.num_active + (a0 + df);
        base_out = ((ulong)task_feat * B + blk) * 256ul + tid;
      }
      out_g[base_out] = vg;
      out_h[base_out] = vh;
    }
  }
}

kernel void hist_tiled_8feat_p16_lw_i32(
    device const ulong* tiled_bins [[buffer(0)]],
    device const uint* packed_a [[buffer(1)]],
    device const uint* packed_b [[buffer(2)]],
    device const int* indices_a [[buffer(3)]],
    device const int* indices_b [[buffer(4)]],
    device const MetalHistLeafDesc* leaves [[buffer(5)]],
    device int* hist_g [[buffer(6)]],
    device int* hist_h [[buffer(7)]],
    device int* partial_g [[buffer(8)]],
    device int* partial_h [[buffer(9)]],
    device const MetalDevLevelState* lstate [[buffer(10)]],
    constant MetalHistDispatchParams& p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup atomic_int tg_g[8 * 256];
  threadgroup atomic_int tg_h[8 * 256];
  for (uint k = tid; k < 2048u; k += tg_size) {
    atomic_store_explicit(&tg_g[k], 0, memory_order_relaxed);
    atomic_store_explicit(&tg_h[k], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint K = lstate->K_compute;
  uint B = lstate->blocks_per_task;
  if (K == 0u || B == 0u) return;

  uint tg_task = tgid / B;
  uint blk = tgid % B;
  uint fg = tg_task / K;
  uint leaf_idx = tg_task % K;
  uint a0 = fg * 8u;
  if (a0 >= p.num_active) return;
  uint nfeat = min(8u, p.num_active - a0);

  MetalHistLeafDesc ld = leaves[leaf_idx];
  device const int* data_indices = (ld.buf_parity == 0u) ? indices_a : indices_b;
  device const uint* packed_gh = (ld.buf_parity == 0u) ? packed_a : packed_b;
  uint start = ld.begin + (uint)(((ulong)blk * ld.count) / B);
  uint end = ld.begin + (uint)(((ulong)(blk + 1u) * ld.count) / B);
  device const ulong* tile_fg = tiled_bins + (ulong)fg * p.N_pad;
  const bool ch = (p.const_hess != 0u);

  uint stride2 = tg_size * 2u;
  uint i = start + tid;
  for (; i + tg_size < end; i += stride2) {
    uint row0 = (uint)data_indices[i];
    uint row1 = (uint)data_indices[i + tg_size];
    uint pk0 = packed_gh[i];
    uint pk1 = packed_gh[i + tg_size];
    int g0 = (int)(short)(pk0 & 0xFFFFu);
    int g1 = (int)(short)(pk1 & 0xFFFFu);
    int h0 = ch ? 1 : (int)((pk0 - (uint)g0) >> 16);
    int h1 = ch ? 1 : (int)((pk1 - (uint)g1) >> 16);
    ulong b8_0 = tile_fg[row0];
    ulong b8_1 = tile_fg[row1];
    if (nfeat == 8u) {
      for (uint df = 0u; df < 8u; ++df) {
        uint b0 = df * 256u + (uint)((b8_0 >> (df * 8u)) & 0xFFu);
        atomic_fetch_add_explicit(&tg_g[b0], g0, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[b0], h0, memory_order_relaxed);
        uint b1 = df * 256u + (uint)((b8_1 >> (df * 8u)) & 0xFFu);
        atomic_fetch_add_explicit(&tg_g[b1], g1, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[b1], h1, memory_order_relaxed);
      }
    } else {
      for (uint df = 0u; df < nfeat; ++df) {
        uint b0 = df * 256u + (uint)((b8_0 >> (df * 8u)) & 0xFFu);
        atomic_fetch_add_explicit(&tg_g[b0], g0, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[b0], h0, memory_order_relaxed);
        uint b1 = df * 256u + (uint)((b8_1 >> (df * 8u)) & 0xFFu);
        atomic_fetch_add_explicit(&tg_g[b1], g1, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_h[b1], h1, memory_order_relaxed);
      }
    }
  }
  if (i < end) {
    uint row = (uint)data_indices[i];
    uint pk = packed_gh[i];
    int g = (int)(short)(pk & 0xFFFFu);
    int h = ch ? 1 : (int)((pk - (uint)g) >> 16);
    ulong b8 = tile_fg[row];
    for (uint df = 0u; df < nfeat; ++df) {
      uint b = df * 256u + (uint)((b8 >> (df * 8u)) & 0xFFu);
      atomic_fetch_add_explicit(&tg_g[b], g, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[b], h, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device int* out_g = (B == 1u) ? hist_g : partial_g;
  device int* out_h = (B == 1u) ? hist_h : partial_h;
  if (tid < 256u) {
    for (uint df = 0u; df < nfeat; ++df) {
      int vg = atomic_load_explicit(&tg_g[df * 256u + tid], memory_order_relaxed);
      int vh = atomic_load_explicit(&tg_h[df * 256u + tid], memory_order_relaxed);
      ulong base_out;
      if (B == 1u) {
        base_out = ((ulong)ld.hist_slot * p.hist_stride + (a0 + df)) * 256ul + tid;
      } else {
        uint task_feat = leaf_idx * p.num_active + (a0 + df);
        base_out = ((ulong)task_feat * B + blk) * 256ul + tid;
      }
      out_g[base_out] = vg;
      out_h[base_out] = vh;
    }
  }
}

kernel void hist_tiled_gather_lw_i32(
    device const uchar* tiled_bins [[buffer(0)]],
    device const int2* gh_a [[buffer(1)]],
    device const int2* gh_b [[buffer(2)]],
    device const int* indices_a [[buffer(3)]],
    device const int* indices_b [[buffer(4)]],
    device const uint* active_feats [[buffer(5)]],
    device const MetalHistLeafDesc* leaves [[buffer(6)]],
    device int* hist_g [[buffer(7)]],
    device int* hist_h [[buffer(8)]],
    device int* partial_g [[buffer(9)]],
    device int* partial_h [[buffer(10)]],
    device const MetalDevLevelState* lstate [[buffer(11)]],
    constant MetalHistDispatchParams& p [[buffer(12)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup atomic_int tg_g[8 * 256];
  threadgroup atomic_int tg_h[8 * 256];
  for (uint k = tid; k < 2048u; k += tg_size) {
    atomic_store_explicit(&tg_g[k], 0, memory_order_relaxed);
    atomic_store_explicit(&tg_h[k], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint K = lstate->K_compute;
  uint B = lstate->blocks_per_task;
  if (K == 0u || B == 0u) return;

  uint tg_task = tgid / B;
  uint blk = tgid % B;
  uint fg = tg_task / K;
  uint leaf_idx = tg_task % K;
  uint a0 = fg * 8u;
  if (a0 >= p.num_active) return;
  uint nfeat = min(8u, p.num_active - a0);

  uint feats_local[8];
  for (uint df = 0u; df < nfeat; ++df) {
    feats_local[df] = active_feats[a0 + df];
  }

  MetalHistLeafDesc ld = leaves[leaf_idx];
  device const int* data_indices = (ld.buf_parity == 0u) ? indices_a : indices_b;
  device const int2* gh_buf = (ld.buf_parity == 0u) ? gh_a : gh_b;
  uint start = ld.begin + (uint)(((ulong)blk * ld.count) / B);
  uint end = ld.begin + (uint)(((ulong)(blk + 1u) * ld.count) / B);
  const bool ch = (p.const_hess != 0u);

  for (uint i = start + tid; i < end; i += tg_size) {
    uint row = (uint)data_indices[i];
    int2 gh = gh_buf[i];
    int g = gh.x;
    int h = ch ? 1 : gh.y;
    for (uint df = 0u; df < nfeat; ++df) {
      uint f = feats_local[df];
      uint sfg = f >> 3;
      uint sdf = f & 7u;
      uint b = df * 256u + (uint)tiled_bins[((ulong)sfg * p.N_pad + row) * 8ul + sdf];
      atomic_fetch_add_explicit(&tg_g[b], g, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[b], h, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device int* out_g = (B == 1u) ? hist_g : partial_g;
  device int* out_h = (B == 1u) ? hist_h : partial_h;
  if (tid < 256u) {
    for (uint df = 0u; df < nfeat; ++df) {
      int vg = atomic_load_explicit(&tg_g[df * 256u + tid], memory_order_relaxed);
      int vh = atomic_load_explicit(&tg_h[df * 256u + tid], memory_order_relaxed);
      ulong base_out;
      if (B == 1u) {
        uint dst_f = (p.hist_stride == p.num_active) ? (a0 + df) : feats_local[df];
        base_out = ((ulong)ld.hist_slot * p.hist_stride + dst_f) * 256ul + tid;
      } else {
        uint task_feat = leaf_idx * p.num_active + (a0 + df);
        base_out = ((ulong)task_feat * B + blk) * 256ul + tid;
      }
      out_g[base_out] = vg;
      out_h[base_out] = vh;
    }
  }
}

kernel void dev_lw_pick_and_plan(
    device const MetalSplitOut* in_splits [[buffer(0)]],
    device const uint* active_feats [[buffer(1)]],
    device const uint* split_cat_bitsets [[buffer(2)]],
    device const uint* eval_leaf_ids [[buffer(3)]],
    device MetalBestLeafOut* lw_leaf_best [[buffer(4)]],
    device uint* lw_leaf_cat_bitsets [[buffer(5)]],
    device const MetalFeatMeta* feat_meta [[buffer(6)]],
    device const MetalDevLeafState* leaf_state [[buffer(7)]],
    device MetalDevTreeCtrl* ctrl [[buffer(8)]],
    device MetalDevLevelState* lstate [[buffer(9)]],
    device MetalDevPartTask* part_tasks [[buffer(10)]],
    device MetalDevPartTile* part_tiles [[buffer(11)]],
    device MetalIndirectEntry* indirect [[buffer(12)]],
    constant MetalDevTreeConfig& cfg [[buffer(13)]],
    device const atomic_uint* node_masks [[buffer(14)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  if (ctrl->early_stopped != 0u) return;

  threadgroup float sg_ghi[8];
  threadgroup float sg_glo[8];
  threadgroup uint sg_lid[8];
  threadgroup uint sg_rf[8];
  threadgroup uint sg_valid[8];
  threadgroup uint tg_ntiles;

  uint lane = tid & 31u;
  uint sg = tid >> 5;
  uint nsg = tg_size >> 5;

  // Phase 0: Fused argmax reduction of the previous step's (<= 2) newly evaluated leaves
  uint Ke = lstate->K_eval;
  for (uint e = 0u; e < Ke; ++e) {
    device const MetalSplitOut* row = in_splits + (ulong)e * cfg.num_active;
    dd bg = {-1e30f, 0.0f};
    uint best_a = 0u;
    uint brf = 0xFFFFFFFFu;
    bool found = false;
    for (uint a = tid; a < cfg.num_active; a += tg_size) {
      MetalSplitOut so = row[a];
      if ((so.bin_and_flag & (1u << 17)) == 0u ||
          !node_has_feature(node_masks, cfg.sample_features, cfg.num_active, e, a)) continue;
      uint feat = active_feats[a];
      MetalFeatMeta fm = feat_meta[feat];
      dd g = {so.gain_hi, so.gain_lo};
      if (isnan(g.hi) || (g.hi < 0.0f) || (g.hi == 0.0f && g.lo <= 0.0f)) continue;
      uint rf = fm.real_feat;
      bool take = !found || dd_gt(g, bg) ||
                  (g.hi == bg.hi && g.lo == bg.lo && rf < brf);
      if (take) {
        found = true;
        bg = g;
        best_a = a;
        brf = rf;
      }
    }
    for (ushort mask = 16u; mask >= 1u; mask >>= 1) {
      float og_hi = simd_shuffle_xor(bg.hi, mask);
      float og_lo = simd_shuffle_xor(bg.lo, mask);
      uint oa = simd_shuffle_xor(best_a, mask);
      uint orf = simd_shuffle_xor(brf, mask);
      uint of = simd_shuffle_xor(found ? 1u : 0u, mask);
      if (of != 0u) {
        dd og = {og_hi, og_lo};
        bool take = !found || dd_gt(og, bg) ||
                    (og.hi == bg.hi && og.lo == bg.lo && orf < brf);
        if (take) {
          found = true;
          bg = og;
          best_a = oa;
          brf = orf;
        }
      }
    }
    if (lane == 0u) {
      sg_ghi[sg] = bg.hi;
      sg_glo[sg] = bg.lo;
      sg_lid[sg] = best_a;
      sg_rf[sg] = brf;
      sg_valid[sg] = found ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      bool gfnd = false;
      dd gg = {-1e30f, 0.0f};
      uint ga = 0u;
      uint grf = 0xFFFFFFFFu;
      for (uint s = 0u; s < nsg; ++s) {
        if (sg_valid[s] == 0u) continue;
        dd og = {sg_ghi[s], sg_glo[s]};
        uint orf = sg_rf[s];
        bool take = !gfnd || dd_gt(og, gg) ||
                    (og.hi == gg.hi && og.lo == gg.lo && orf < grf);
        if (take) {
          gfnd = true;
          gg = og;
          ga = sg_lid[s];
          grf = orf;
        }
      }
      uint dst_leaf = eval_leaf_ids[e];
      if (gfnd) {
        MetalSplitOut win = row[ga];
        uint win_feat = active_feats[ga];
        lw_leaf_best[dst_leaf] = {win.gain_hi, win.gain_lo, win.bin_and_flag, win.left_count,
                                  win.left_g, win.left_h, win.tot_g, win.tot_h, ga, win_feat};
        if (feat_meta[win_feat].is_categorical != 0u && cfg.num_active_cat > 0u) {
          uint cat_idx = win.bin_and_flag & 0xFFFFu;
          ulong src_base = ((ulong)e * cfg.num_active_cat + cat_idx) * 8ul;
          ulong dst_base = (ulong)dst_leaf * 8ul;
          for (uint w = 0u; w < 8u; ++w) {
            lw_leaf_cat_bitsets[dst_base + w] = split_cat_bitsets[src_base + w];
          }
        }
      } else {
        lw_leaf_best[dst_leaf] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, 0L, 0L, 0u, 0u};
      }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  }

  // Phase 1: Pick global best open frontier leaf across [0 .. ctrl->num_leaves)
  uint nleaves = ctrl->num_leaves;
  bool can_split = (nleaves < ctrl->max_leaves);

  dd best_g = {-1e30f, 0.0f};
  uint best_lid = 0xFFFFFFFFu;
  bool found = false;

  if (can_split) {
    for (uint l = tid; l < nleaves; l += tg_size) {
      MetalBestLeafOut blo = lw_leaf_best[l];
      if ((blo.bin_and_flag & (1u << 17)) == 0u) continue;
      if (isnan(blo.gain_hi) || blo.gain_hi < 0.0f ||
          (blo.gain_hi == 0.0f && blo.gain_lo <= 0.0f)) continue;
      MetalDevLeafState st = leaf_state[l];
      if (cfg.max_depth > 0u && st.depth >= cfg.max_depth) continue;
      if (st.count < 2u * cfg.min_data_in_leaf) continue;
      if (blo.left_count == 0u || blo.left_count >= st.count) continue;
      dd g = {blo.gain_hi, blo.gain_lo};
      bool take = !found || dd_gt(g, best_g) ||
                  (g.hi == best_g.hi && g.lo == best_g.lo && l < best_lid);
      if (take) {
        found = true;
        best_g = g;
        best_lid = l;
      }
    }
  }

  for (ushort mask = 16u; mask >= 1u; mask >>= 1) {
    float og_hi = simd_shuffle_xor(best_g.hi, mask);
    float og_lo = simd_shuffle_xor(best_g.lo, mask);
    uint olid = simd_shuffle_xor(best_lid, mask);
    uint of = simd_shuffle_xor(found ? 1u : 0u, mask);
    if (of != 0u) {
      dd og = {og_hi, og_lo};
      bool take = !found || dd_gt(og, best_g) ||
                  (og.hi == best_g.hi && og.lo == best_g.lo && olid < best_lid);
      if (take) {
        found = true;
        best_g = og;
        best_lid = olid;
      }
    }
  }

  if (lane == 0u) {
    sg_ghi[sg] = best_g.hi;
    sg_glo[sg] = best_g.lo;
    sg_lid[sg] = best_lid;
    sg_valid[sg] = found ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    bool gfound = false;
    dd gg = {-1e30f, 0.0f};
    uint glid = 0u;
    for (uint s = 0u; s < nsg; ++s) {
      if (sg_valid[s] == 0u) continue;
      dd og = {sg_ghi[s], sg_glo[s]};
      uint olid = sg_lid[s];
      bool take = !gfound || dd_gt(og, gg) ||
                  (og.hi == gg.hi && og.lo == gg.lo && olid < glid);
      if (take) {
        gfound = true;
        gg = og;
        glid = olid;
      }
    }
    if (!gfound) {
      ctrl->early_stopped = 1u;
      *lstate = {0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u};
      for (uint s = 0u; s < 7u; ++s) {
        indirect[s] = {0u, 1u, 1u, 0u};
      }
      tg_ntiles = 0u;
    } else {
      MetalBestLeafOut blo = lw_leaf_best[glid];
      MetalDevLeafState st = leaf_state[glid];
      MetalFeatMeta fm = feat_meta[blo.best_feat];
      uint ntiles = (st.count + kPartTileSize - 1u) / kPartTileSize;

      MetalDevPartTask t{};
      t.leaf_id = glid;
      t.right_id = nleaves;
      t.split_feat = blo.best_feat;
      t.threshold = blo.bin_and_flag & 0xFFFFu;
      t.default_bin = fm.default_bin;
      t.missing_mode = fm.missing_mode;
      t.num_bin = fm.num_bin;
      t.default_left = (blo.bin_and_flag >> 16) & 1u;
      t.implicit_iota = (st.depth == 0u && ctrl->root_implicit_iota != 0u) ? 1u : 0u;
      t.begin = st.begin;
      t.count = st.count;
      t.tile_offset = 0u;
      t.num_tiles = ntiles;
      t.left_count = 0u;
      t.left_g = blo.left_g;
      t.left_h = blo.left_h;
      t.tot_g = blo.tot_g;
      t.tot_h = blo.tot_h;
      t.is_categorical = fm.is_categorical;
      if (fm.is_categorical != 0u) {
        ulong bs_base = (ulong)glid * 8ul;
        for (uint w = 0u; w < 8u; ++w) {
          t.cat_bitset[w] = lw_leaf_cat_bitsets[bs_base + w];
        }
      } else {
        for (uint w = 0u; w < 8u; ++w) {
          t.cat_bitset[w] = 0u;
        }
      }
      t.src_parity = st.buf_parity;
      t.monotone_type = fm.monotone_type;
      t.pad_task2 = 0u;
      part_tasks[0] = t;

      lstate->num_part_tasks = 1u;
      lstate->total_tiles = ntiles;
      indirect[0] = {ntiles, 1u, 1u, 0u};
      tg_ntiles = ntiles;
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  uint ntiles = tg_ntiles;
  if (ntiles == 0u) return;
  uint tbegin = part_tasks[0].begin;
  uint tcount = part_tasks[0].count;
  for (uint ti = tid; ti < ntiles; ti += tg_size) {
    uint ts = tbegin + ti * kPartTileSize;
    uint te = min(tbegin + tcount, ts + kPartTileSize);
    part_tiles[ti] = {0u, ts, te, 0u, 0u, 0u, 0u, 0u};
  }
}

kernel void dev_part_count_lw(
    device const uchar* col_bins [[buffer(0)]],
    device const uchar* tiled_bins [[buffer(1)]],
    device const int* indices_a [[buffer(2)]],
    device const int* indices_b [[buffer(3)]],
    device const MetalDevPartTask* part_tasks [[buffer(4)]],
    device MetalDevPartTile* part_tiles [[buffer(5)]],
    device uint* part_bitmask [[buffer(6)]],
    constant MetalDevTreeConfig& cfg [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup uint sg_l[8];

  MetalDevPartTile tile = part_tiles[tgid];
  MetalDevPartTask task = part_tasks[tile.task_idx];
  device const int* src_indices = (task.src_parity == 0u) ? indices_a : indices_b;

  uint cat_bs[8];
  if (task.is_categorical != 0u) {
    for (uint w = 0u; w < 8u; ++w) cat_bs[w] = task.cat_bitset[w];
  }

  uint lc = 0u;
  device const uchar* col = col_bins + (ulong)task.split_feat * cfg.N_pad;
  uint sfg = task.split_feat >> 3;
  uint sdf = task.split_feat & 7u;
  uint lane = tid & 31u;
  uint sg = tid >> 5;
  uint step = 0u;

  for (uint base = tile.tile_start; base < tile.tile_end; base += tg_size, ++step) {
    uint i = base + tid;
    bool valid = (i < tile.tile_end);
    bool gl = false;
    if (valid) {
      uint row = (task.implicit_iota != 0u) ? i : (uint)src_indices[i];
      uint bin = (cfg.has_col_bins != 0u)
                     ? (uint)col[row]
                     : (uint)tiled_bins[((ulong)sfg * cfg.N_pad + row) * 8ul + sdf];
      gl = dev_go_left(bin, task.threshold, task.num_bin,
                       task.default_bin, task.missing_mode, task.default_left,
                       task.is_categorical, cat_bs);
    }
    uint mask = (uint)static_cast<simd_vote::vote_t>(simd_ballot(gl));
    if (lane == 0u) {
      part_bitmask[(ulong)tgid * 64ul + step * 8ul + sg] = mask;
    }
    lc += gl ? 1u : 0u;
  }

  uint sl = simd_sum(lc);
  if (lane == 0u) {
    sg_l[sg] = sl;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint tl = 0u;
    uint nsg = tg_size >> 5;
    for (uint s = 0u; s < nsg; ++s) {
      tl += sg_l[s];
    }
    uint tot = tile.tile_end - tile.tile_start;
    part_tiles[tgid].left_cnt = tl;
    part_tiles[tgid].right_cnt = tot - tl;
  }
}

kernel void dev_lw_scan_and_advance(
    device MetalDevLevelState* lstate [[buffer(0)]],
    device MetalDevPartTask* part_tasks [[buffer(1)]],
    device MetalDevPartTile* part_tiles [[buffer(2)]],
    device MetalDevLeafState* leaf_state [[buffer(3)]],
    device MetalDevTreeCtrl* ctrl [[buffer(4)]],
    device MetalDevSplitRecord* split_records [[buffer(5)]],
    device MetalBestLeafOut* lw_leaf_best [[buffer(6)]],
    device MetalHistLeafDesc* next_hist_leaves [[buffer(7)]],
    device MetalSubPair* next_sub_pairs [[buffer(8)]],
    device MetalSplitLeafDesc* next_split_leaves [[buffer(9)]],
    device uint* eval_leaf_ids [[buffer(10)]],
    device MetalIndirectEntry* indirect [[buffer(11)]],
    device uint* dev_tree_cat_bitsets [[buffer(12)]],
    constant MetalDevTreeConfig& cfg [[buffer(13)]],
    device atomic_uint* node_masks [[buffer(14)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup uint tg_sg_l[8];
  threadgroup uint tg_sg_r[8];
  threadgroup uint tg_blk_l;
  threadgroup uint tg_blk_r;

  if (lstate->num_part_tasks == 0u) return;

  uint nt = part_tasks[0].num_tiles;
  uint tbegin = part_tasks[0].begin;
  if (nt == 1u) {
    if (tid == 0u) {
      uint lc = part_tiles[0].left_cnt;
      part_tiles[0].left_out_base = tbegin;
      part_tiles[0].right_out_base = 0u;
      part_tasks[0].left_count = lc;
    }
  } else {
    uint run_l = 0u;
    uint run_r = 0u;
    for (uint base = 0u; base < nt; base += tg_size) {
      uint ti = base + tid;
      uint lc = (ti < nt) ? part_tiles[ti].left_cnt : 0u;
      uint rc = (ti < nt) ? part_tiles[ti].right_cnt : 0u;

      uint pex_l = simd_prefix_exclusive_sum(lc);
      uint pex_r = simd_prefix_exclusive_sum(rc);
      uint s_l = simd_sum(lc);
      uint s_r = simd_sum(rc);
      uint lane = tid & 31u;
      uint sg = tid >> 5;
      if (lane == 0u) {
        tg_sg_l[sg] = s_l;
        tg_sg_r[sg] = s_r;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (tid == 0u) {
        uint al = 0u, ar = 0u;
        uint nsg = tg_size >> 5;
        for (uint j = 0u; j < nsg; ++j) {
          uint vl = tg_sg_l[j];
          uint vr = tg_sg_r[j];
          tg_sg_l[j] = al;
          tg_sg_r[j] = ar;
          al += vl;
          ar += vr;
        }
        tg_blk_l = al;
        tg_blk_r = ar;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (ti < nt) {
        part_tiles[ti].left_out_base = tbegin + run_l + tg_sg_l[sg] + pex_l;
        part_tiles[ti].right_out_base = run_r + tg_sg_r[sg] + pex_r;
      }
      run_l += tg_blk_l;
      run_r += tg_blk_r;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
      part_tasks[0].left_count = run_l;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid != 0u) return;

  MetalDevPartTask t = part_tasks[0];
  uint lc = t.left_count;
  uint rc = t.count - lc;
  uint lid = t.leaf_id;
  uint dst_parity = t.src_parity ^ 1u;

  if (lc == 0u || rc == 0u || ctrl->num_leaves >= ctrl->max_leaves) {
    leaf_state[lid].buf_parity = dst_parity;
    lw_leaf_best[lid] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, 0L, 0L, 0u, 0u};
    lstate->K_compute = 0u;
    lstate->K_sub = 0u;
    lstate->K_eval = 0u;
    lstate->blocks_per_task = 1u;
    for (uint s = 1u; s < 7u; ++s) {
      indirect[s] = {0u, 1u, 1u, 0u};
    }
    return;
  }

  uint actual_right = ctrl->num_leaves;
  ctrl->num_leaves = actual_right + 1u;
  part_tasks[0].right_id = actual_right;
  ctrl->did_any_split = 1u;
  ctrl->final_parity = dst_parity;

  uint rec_idx = ctrl->num_splits_recorded;
  ctrl->num_splits_recorded = rec_idx + 1u;
  split_records[rec_idx] = {lid, t.split_feat, t.threshold, t.default_left,
                            lc, rc, t.left_g, t.left_h, t.tot_g, t.tot_h};
  if (t.is_categorical != 0u) {
    ulong bs_out = (ulong)rec_idx * 8ul;
    for (uint w = 0u; w < 8u; ++w) {
      dev_tree_cat_bitsets[bs_out + w] = t.cat_bitset[w];
    }
  }

  MetalDevLeafState pst = leaf_state[lid];
  uint parent_slot = pst.hist_slot;
  uint child_depth = pst.depth + 1u;

  dd inv_g = {cfg.inv_scale_g_hi, cfg.inv_scale_g_lo};
  dd inv_h = {cfg.inv_scale_h_hi, cfg.inv_scale_h_lo};
  dd tot_g_d = dd_mul(dd_from_long(t.tot_g), inv_g);
  dd tot_h_eff = dd_add(dd_mul(dd_from_long(t.tot_h), inv_h), {0.0f, 2e-15f});
  dd lg_d = dd_mul(dd_from_long(t.left_g), inv_g);
  dd lh_eff = dd_add(dd_mul(dd_from_long(t.left_h), inv_h), {0.0f, 1e-15f});
  dd rg_d = dd_sub(tot_g_d, lg_d);
  dd rh_eff = dd_sub(tot_h_eff, lh_eff);
  dd par_out = {pst.parent_out_hi, pst.parent_out_lo};

  float eff_l2 = (t.is_categorical != 0u && t.num_bin > cfg.max_cat_to_onehot)
                     ? (cfg.lambda_l2 + cfg.cat_l2) : cfg.lambda_l2;
  dd l_out = dd_leaf_output(lg_d, lh_eff, cfg.lambda_l1, eff_l2,
                            cfg.max_delta_step, cfg.path_smooth, lc, par_out);
  dd r_out = dd_leaf_output(rg_d, rh_eff, cfg.lambda_l1, eff_l2,
                            cfg.max_delta_step, cfg.path_smooth, rc, par_out);

  dd l_min = {pst.min_out_hi, pst.min_out_lo};
  dd l_max = {pst.max_out_hi, pst.max_out_lo};
  dd r_min = l_min;
  dd r_max = l_max;
  if (cfg.use_monotone != 0u) {
    l_out = dd_clamp(l_out, l_min, l_max);
    r_out = dd_clamp(r_out, r_min, r_max);
    if (t.is_categorical == 0u && t.monotone_type != 0) {
      if ((t.monotone_type > 0 && dd_gt(l_out, r_out)) ||
          (t.monotone_type < 0 && dd_gt(r_out, l_out))) {
        dd avg = dd_clamp(dd_mul(dd_add(l_out, r_out), {0.5f, 0.0f}), l_min, l_max);
        l_out = avg;
        r_out = avg;
      }
      dd mid = dd_mul(dd_add(l_out, r_out), {0.5f, 0.0f});
      if (t.monotone_type > 0) {
        l_max = dd_min(l_max, mid);
        r_min = dd_max(r_min, mid);
      } else {
        l_min = dd_max(l_min, mid);
        r_max = dd_min(r_max, mid);
      }
    }
  }

  uint l_slot = (lc < rc) ? actual_right : parent_slot;
  uint r_slot = (lc < rc) ? parent_slot : actual_right;

  leaf_state[lid] = {t.begin, lc, l_slot, child_depth, dst_parity, child_name(pst.pad0, false),
                     lg_d.hi, lg_d.lo, lh_eff.hi, lh_eff.lo, l_out.hi, l_out.lo,
                     l_min.hi, l_min.lo, l_max.hi, l_max.lo};
  leaf_state[actual_right] = {t.begin + lc, rc, r_slot, child_depth, dst_parity, child_name(pst.pad0, true),
                              rg_d.hi, rg_d.lo, rh_eff.hi, rh_eff.lo, r_out.hi, r_out.lo,
                              r_min.hi, r_min.lo, r_max.hi, r_max.lo};

  lw_leaf_best[lid] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, 0L, 0L, 0u, 0u};
  lw_leaf_best[actual_right] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, 0L, 0L, 0u, 0u};

  uint next_comp = 0u;
  uint next_sub = 0u;
  uint next_eval = 0u;
  uint small_rows = 0u;

  if (ctrl->num_leaves < ctrl->max_leaves && (cfg.max_depth == 0u || child_depth < cfg.max_depth)) {
    uint smaller_leaf = (lc < rc) ? lid : actual_right;
    uint larger_leaf = (lc < rc) ? actual_right : lid;
    uint small_cnt = min(lc, rc);
    uint large_cnt = max(lc, rc);
    uint small_slot = actual_right;
    bool small_ok = (small_cnt >= 2u * cfg.min_data_in_leaf);
    bool large_ok = (large_cnt >= 2u * cfg.min_data_in_leaf);
    float child_mpen = (cfg.use_monotone != 0u) ? compute_mono_penalty(child_depth, cfg.monotone_penalty) : 1.0f;

    if (small_ok || large_ok) {
      MetalDevLeafState sst = leaf_state[smaller_leaf];
      MetalDevLeafState lst = leaf_state[larger_leaf];
      next_hist_leaves[0] = {sst.begin, sst.count, sst.hist_slot, dst_parity};
      next_comp = 1u;
      small_rows = sst.count;

      uint eval_mask = (small_ok ? 1u : 0u) | (large_ok ? 2u : 0u);
      uint idx_small = 0u;
      uint idx_large = small_ok ? 1u : 0u;
      next_sub_pairs[0] = {parent_slot, small_slot, idx_small, idx_large, eval_mask, 0u, 0u, 0u};
      next_sub = 1u;

      if (small_ok) {
        eval_leaf_ids[next_eval] = smaller_leaf;
        next_split_leaves[next_eval] = {sst.hist_slot, sst.count, sst.sum_g_hi, sst.sum_g_lo,
                                        sst.sum_h_hi, sst.sum_h_lo, sst.parent_out_hi, sst.parent_out_lo,
                                        sst.min_out_hi, sst.min_out_lo, sst.max_out_hi, sst.max_out_lo,
                                        child_mpen, smaller_leaf, 0u, 0u};
        if (cfg.sample_features > 0u) {
          draw_node_features(node_masks, next_eval, cfg.num_active, cfg.sample_features, cfg.sample_seed,
                             cfg.tree_ctr_lo, sst.pad0);
        }
        next_eval++;
      }
      if (large_ok) {
        eval_leaf_ids[next_eval] = larger_leaf;
        next_split_leaves[next_eval] = {lst.hist_slot, lst.count, lst.sum_g_hi, lst.sum_g_lo,
                                        lst.sum_h_hi, lst.sum_h_lo, lst.parent_out_hi, lst.parent_out_lo,
                                        lst.min_out_hi, lst.min_out_lo, lst.max_out_hi, lst.max_out_lo,
                                        child_mpen, larger_leaf, 0u, 0u};
        if (cfg.sample_features > 0u) {
          draw_node_features(node_masks, next_eval, cfg.num_active, cfg.sample_features, cfg.sample_seed,
                             cfg.tree_ctr_lo, lst.pad0);
        }
        next_eval++;
      }
    }
  }

  uint fgroups = (cfg.num_active + 7u) / 8u;
  uint B_next = 1u;
  if (next_comp > 0u) {
    if (small_rows >= 16384u) {
      B_next = max(1u, min(16u, 160u / max(1u, fgroups)));
    } else if (small_rows >= 4096u) {
      B_next = max(1u, min(8u, 80u / max(1u, fgroups)));
    } else if (small_rows >= 1024u) {
      B_next = max(1u, min(4u, 40u / max(1u, fgroups)));
    }
  }

  lstate->K_compute = next_comp;
  lstate->K_sub = next_sub;
  lstate->K_eval = next_eval;
  lstate->blocks_per_task = B_next;
  lstate->implicit_iota = 0u;
  indirect[1] = {next_comp * fgroups * B_next, 1u, 1u, 0u};
  indirect[2] = {(B_next > 1u && next_comp > 0u) ? (next_comp * cfg.num_active) : 0u, 1u, 1u, 0u};
  indirect[3] = {(next_sub > 0u) ? ((next_sub * cfg.num_active + 3u) / 4u) : 0u, 1u, 1u, 0u};
  indirect[4] = {next_comp * cfg.num_active, 1u, 1u, 0u};
  indirect[5] = {next_eval, 1u, 1u, 0u};
  indirect[6] = {next_eval * cfg.num_active_cat, 1u, 1u, 0u};
}

kernel void dev_part_scatter_lw(
    device const uint* part_bitmask [[buffer(0)]],
    device int* indices_a [[buffer(1)]],
    device int* indices_b [[buffer(2)]],
    device int2* gh_a [[buffer(3)]],
    device int2* gh_b [[buffer(4)]],
    device uint* packed_a [[buffer(5)]],
    device uint* packed_b [[buffer(6)]],
    device const MetalDevPartTask* part_tasks [[buffer(7)]],
    device const MetalDevPartTile* part_tiles [[buffer(8)]],
    constant MetalDevTreeConfig& cfg [[buffer(9)]],
    constant uint& skip_gh_scatter [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup uint sg_tot[2][8];

  MetalDevPartTile tile = part_tiles[tgid];
  MetalDevPartTask task = part_tasks[tile.task_idx];

  device const int* src_indices = (task.src_parity == 0u) ? indices_a : indices_b;
  device int* dst_indices = (task.src_parity == 0u) ? indices_b : indices_a;
  device const int2* src_gh = (task.src_parity == 0u) ? gh_a : gh_b;
  device int2* dst_gh = (task.src_parity == 0u) ? gh_b : gh_a;
  device const uint* src_packed = (task.src_parity == 0u) ? packed_a : packed_b;
  device uint* dst_packed = (task.src_parity == 0u) ? packed_b : packed_a;

  uint cur_lbase = tile.left_out_base;
  uint cur_rbase = task.begin + task.left_count + tile.right_out_base;

  uint lane = tid & 31u;
  uint sg = tid >> 5;
  uint nsg = tg_size >> 5;
  const bool up16 = (cfg.use_packed16 != 0u);
  const bool do_gh = (skip_gh_scatter == 0u);
  uint step = 0u;

  for (uint base = tile.tile_start; base < tile.tile_end; base += tg_size, ++step) {
    uint i = base + tid;
    bool valid = (i < tile.tile_end);
    uint mask = part_bitmask[(ulong)tgid * 64ul + step * 8ul + sg];
    bool gl = valid && (((mask >> lane) & 1u) != 0u);
    uint pex_l = popcount(mask & ((1u << lane) - 1u));
    uint s_l = popcount(mask);
    uint cur_buf = step & 1u;
    if (lane == 0u) {
      sg_tot[cur_buf][sg] = s_l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint my_sg_off = 0u;
    uint step_l_tot = 0u;
    for (uint j = 0u; j < nsg; ++j) {
      uint v = sg_tot[cur_buf][j];
      if (j < sg) my_sg_off += v;
      step_l_tot += v;
    }
    uint active_cnt = min(tg_size, tile.tile_end - base);
    if (valid) {
      uint row = (task.implicit_iota != 0u) ? i : (uint)src_indices[i];
      uint l_rank = my_sg_off + pex_l;
      uint out_pos = gl ? (cur_lbase + l_rank) : (cur_rbase + (tid - l_rank));
      dst_indices[out_pos] = (int)row;
      if (do_gh) {
        if (up16) {
          dst_packed[out_pos] = src_packed[i];
        } else {
          dst_gh[out_pos] = src_gh[i];
        }
      }
    }
    cur_lbase += step_l_tot;
    cur_rbase += (active_cnt - step_l_tot);
  }
}

// Fused 1-TG-per-feature smaller-child hist build + parent hist subtraction +
// dual-simdgroup numerical split evaluation directly from threadgroup SRAM!
kernel void hist_build_sub_and_split_lw_i32(
    device const uchar* col_bins [[buffer(0)]],
    device const uchar* tiled_bins [[buffer(1)]],
    device const int2* gh_a [[buffer(2)]],
    device const int2* gh_b [[buffer(3)]],
    device const uint* packed_a [[buffer(4)]],
    device const uint* packed_b [[buffer(5)]],
    device const int* indices_a [[buffer(6)]],
    device const int* indices_b [[buffer(7)]],
    device const uint* active_feats [[buffer(8)]],
    device const MetalFeatMeta* feat_meta [[buffer(9)]],
    device const MetalHistLeafDesc* hist_leaves [[buffer(10)]],
    device const MetalSubPair* sub_pairs [[buffer(11)]],
    device const MetalSplitLeafDesc* split_leaves [[buffer(12)]],
    device int* hist_g [[buffer(13)]],
    device int* hist_h [[buffer(14)]],
    device MetalSplitOut* out_splits [[buffer(15)]],
    device const MetalDevLevelState* lstate [[buffer(16)]],
    constant MetalHistDispatchParams& hp [[buffer(17)]],
    constant MetalSplitDispatchParams& sp [[buffer(18)]],
    constant uint& mode_flags [[buffer(19)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup atomic_int tg_sg[256];
  threadgroup atomic_int tg_sh[256];
  threadgroup int tg_lg[256];
  threadgroup int tg_lh[256];

  if (lstate->K_compute == 0u || tgid >= sp.num_active) return;

  atomic_store_explicit(&tg_sg[tid], 0, memory_order_relaxed);
  atomic_store_explicit(&tg_sh[tid], 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  MetalHistLeafDesc ld = hist_leaves[0];
  MetalSubPair pair = sub_pairs[0];
  uint feat = active_feats[tgid];
  uint dst_f = (sp.compact_active != 0u) ? tgid : feat;

  device const int* data_indices = (ld.buf_parity == 0u) ? indices_a : indices_b;
  const bool use_col = ((mode_flags & 1u) != 0u);
  const bool use_p16 = ((mode_flags & 2u) != 0u);
  const bool use_compact_tiled = ((mode_flags & 4u) != 0u);
  const bool ch = (hp.const_hess != 0u);

  uint start = ld.begin;
  uint end = ld.begin + ld.count;
  device const uchar* col = col_bins + (ulong)feat * hp.N_pad;
  uint tiled_f = use_compact_tiled ? tgid : feat;
  uint sfg = tiled_f >> 3;
  uint sdf = tiled_f & 7u;

  uint stride2 = tg_size * 2u;
  uint i = start + tid;
  if (use_p16) {
    device const uint* pk_buf = (ld.buf_parity == 0u) ? packed_a : packed_b;
    if (use_col) {
      for (; i + tg_size < end; i += stride2) {
        uint row0 = (uint)data_indices[i];
        uint row1 = (uint)data_indices[i + tg_size];
        uint pk0 = pk_buf[i];
        uint pk1 = pk_buf[i + tg_size];
        uint b0 = (uint)col[row0];
        uint b1 = (uint)col[row1];
        int g0 = (int)(short)(pk0 & 0xFFFFu);
        int g1 = (int)(short)(pk1 & 0xFFFFu);
        int h0 = ch ? 1 : (int)((pk0 - (uint)g0) >> 16);
        int h1 = ch ? 1 : (int)((pk1 - (uint)g1) >> 16);
        atomic_fetch_add_explicit(&tg_sg[b0], g0, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_sh[b0], h0, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_sg[b1], g1, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_sh[b1], h1, memory_order_relaxed);
      }
      if (i < end) {
        uint row = (uint)data_indices[i];
        uint pk = pk_buf[i];
        uint b = (uint)col[row];
        int g = (int)(short)(pk & 0xFFFFu);
        int h = ch ? 1 : (int)((pk - (uint)g) >> 16);
        atomic_fetch_add_explicit(&tg_sg[b], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_sh[b], h, memory_order_relaxed);
      }
    } else {
      for (; i < end; i += tg_size) {
        uint row = (uint)data_indices[i];
        uint b = (uint)tiled_bins[((ulong)sfg * hp.N_pad + row) * 8ul + sdf];
        uint pk = pk_buf[i];
        int g = (int)(short)(pk & 0xFFFFu);
        int h = ch ? 1 : (int)((pk - (uint)g) >> 16);
        atomic_fetch_add_explicit(&tg_sg[b], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_sh[b], h, memory_order_relaxed);
      }
    }
  } else {
    device const int2* gh_buf = (ld.buf_parity == 0u) ? gh_a : gh_b;
    if (use_col && ch) {
      for (; i + tg_size < end; i += stride2) {
        uint row0 = (uint)data_indices[i];
        uint row1 = (uint)data_indices[i + tg_size];
        int g0 = gh_buf[i].x;
        int g1 = gh_buf[i + tg_size].x;
        uint b0 = (uint)col[row0];
        uint b1 = (uint)col[row1];
        atomic_fetch_add_explicit(&tg_sg[b0], g0, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_sh[b0], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_sg[b1], g1, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_sh[b1], 1, memory_order_relaxed);
      }
      if (i < end) {
        uint row = (uint)data_indices[i];
        int g = gh_buf[i].x;
        uint b = (uint)col[row];
        atomic_fetch_add_explicit(&tg_sg[b], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_sh[b], 1, memory_order_relaxed);
      }
    } else if (use_col) {
      for (; i + tg_size < end; i += stride2) {
        uint row0 = (uint)data_indices[i];
        uint row1 = (uint)data_indices[i + tg_size];
        int2 gh0 = gh_buf[i];
        int2 gh1 = gh_buf[i + tg_size];
        uint b0 = (uint)col[row0];
        uint b1 = (uint)col[row1];
        atomic_fetch_add_explicit(&tg_sg[b0], gh0.x, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_sh[b0], gh0.y, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_sg[b1], gh1.x, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_sh[b1], gh1.y, memory_order_relaxed);
      }
      if (i < end) {
        uint row = (uint)data_indices[i];
        int2 gh = gh_buf[i];
        uint b = (uint)col[row];
        atomic_fetch_add_explicit(&tg_sg[b], gh.x, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_sh[b], gh.y, memory_order_relaxed);
      }
    } else {
      for (; i < end; i += tg_size) {
        uint row = (uint)data_indices[i];
        uint b = (uint)tiled_bins[((ulong)sfg * hp.N_pad + row) * 8ul + sdf];
        int2 gh = gh_buf[i];
        atomic_fetch_add_explicit(&tg_sg[b], gh.x, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_sh[b], ch ? 1 : gh.y, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  int sg_val = atomic_load_explicit(&tg_sg[tid], memory_order_relaxed);
  int sh_val = atomic_load_explicit(&tg_sh[tid], memory_order_relaxed);
  ulong small_idx = ((ulong)pair.smaller_slot * sp.hist_stride + dst_f) * 256ul + tid;
  hist_g[small_idx] = sg_val;
  hist_h[small_idx] = sh_val;

  if ((pair.eval_mask & 2u) != 0u) {
    ulong par_idx = ((ulong)pair.parent_slot * sp.hist_stride + dst_f) * 256ul + tid;
    int lg_val = hist_g[par_idx] - sg_val;
    int lh_val = hist_h[par_idx] - sh_val;
    hist_g[par_idx] = lg_val;
    hist_h[par_idx] = lh_val;
    tg_lg[tid] = lg_val;
    tg_lh[tid] = lh_val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  MetalFeatMeta fm = feat_meta[feat];
  if (fm.is_categorical != 0u || fm.num_bin <= 1u) {
    if (tid == 0u) {
      if ((pair.eval_mask & 1u) != 0u) {
        out_splits[(ulong)pair.eval_idx_small * sp.num_active + tgid] =
            {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, 0L, 0L};
      }
      if ((pair.eval_mask & 2u) != 0u) {
        out_splits[(ulong)pair.eval_idx_large * sp.num_active + tgid] =
            {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, 0L, 0L};
      }
    }
    return;
  }

  uint sg_id = tid >> 5;
  uint lane = tid & 31u;
  if (sg_id == 0u && (pair.eval_mask & 1u) != 0u) {
    int g[8];
    int h[8];
    uint base_b = lane * 8u;
    for (uint k = 0u; k < 8u; ++k) {
      g[k] = atomic_load_explicit(&tg_sg[base_b + k], memory_order_relaxed);
      h[k] = atomic_load_explicit(&tg_sh[base_b + k], memory_order_relaxed);
    }
    MetalSplitLeafDesc ld_s = split_leaves[pair.eval_idx_small];
    eval_numerical_split_sg_i32(
        g, h, fm, ld_s, sp, lane,
        &out_splits[(ulong)pair.eval_idx_small * sp.num_active + tgid]);
  } else if (sg_id == 1u && (pair.eval_mask & 2u) != 0u) {
    int g[8];
    int h[8];
    uint base_b = lane * 8u;
    for (uint k = 0u; k < 8u; ++k) {
      g[k] = tg_lg[base_b + k];
      h[k] = tg_lh[base_b + k];
    }
    MetalSplitLeafDesc ld_l = split_leaves[pair.eval_idx_large];
    eval_numerical_split_sg_i32(
        g, h, fm, ld_l, sp, lane,
        &out_splits[(ulong)pair.eval_idx_large * sp.num_active + tgid]);
  }
}

// Single-TG fused leaf-wise pick + in-place partition + advance (eliminates 3 of 4 dispatches!).
// Uses 1-pass cached tg_bm[256] (1 KiB, zero bin re-reads) when count <= 8192, and falls back
// to 2-pass bin re-read when a late skewed leaf has count > 8192.
kernel void dev_lw_pick_part_and_advance(
    device const MetalSplitOut* in_splits [[buffer(0)]],
    device const uint* active_feats [[buffer(1)]],
    device const uint* split_cat_bitsets [[buffer(2)]],
    device uint* eval_leaf_ids [[buffer(3)]],
    device MetalBestLeafOut* lw_leaf_best [[buffer(4)]],
    device uint* lw_leaf_cat_bitsets [[buffer(5)]],
    device const MetalFeatMeta* feat_meta [[buffer(6)]],
    device MetalDevLeafState* leaf_state [[buffer(7)]],
    device MetalDevTreeCtrl* ctrl [[buffer(8)]],
    device MetalDevLevelState* lstate [[buffer(9)]],
    device const uchar* col_bins [[buffer(10)]],
    device const uchar* tiled_bins [[buffer(11)]],
    device int* indices_a [[buffer(12)]],
    device int* indices_b [[buffer(13)]],
    device int2* gh_a [[buffer(14)]],
    device int2* gh_b [[buffer(15)]],
    device uint* packed_a [[buffer(16)]],
    device uint* packed_b [[buffer(17)]],
    device MetalDevSplitRecord* split_records [[buffer(18)]],
    device uint* dev_tree_cat_bitsets [[buffer(19)]],
    device MetalHistLeafDesc* next_hist_leaves [[buffer(20)]],
    device MetalSubPair* next_sub_pairs [[buffer(21)]],
    device MetalSplitLeafDesc* next_split_leaves [[buffer(22)]],
    device MetalIndirectEntry* indirect [[buffer(23)]],
    constant MetalDevTreeConfig& cfg [[buffer(24)]],
    constant uint& skip_gh_scatter [[buffer(25)]],
    device atomic_uint* node_masks [[buffer(26)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  if (ctrl->early_stopped != 0u) return;

  threadgroup float sg_ghi[8];
  threadgroup float sg_glo[8];
  threadgroup uint sg_lid[8];
  threadgroup uint sg_rf[8];
  threadgroup uint sg_valid[8];
  threadgroup uint sg_tot[2][8];
  threadgroup uint tg_bm[256];  // 1 KiB bitmask: covers up to 256 * 32 = 8192 rows in 1 pass!
  threadgroup uint tg_best_lid;
  threadgroup uint tg_found_split;
  threadgroup uint tg_total_left;
  threadgroup uint tg_cat_bs[8];

  uint lane = tid & 31u;
  uint sg = tid >> 5;
  uint nsg = tg_size >> 5;

  // Phase 0: Fused argmax reduction of the previous step's (<= 2) newly evaluated leaves
  uint Ke = lstate->K_eval;
  for (uint e = 0u; e < Ke; ++e) {
    device const MetalSplitOut* row = in_splits + (ulong)e * cfg.num_active;
    dd bg = {-1e30f, 0.0f};
    uint best_a = 0u;
    uint brf = 0xFFFFFFFFu;
    bool found = false;
    for (uint a = tid; a < cfg.num_active; a += tg_size) {
      MetalSplitOut so = row[a];
      if ((so.bin_and_flag & (1u << 17)) == 0u ||
          !node_has_feature(node_masks, cfg.sample_features, cfg.num_active, e, a)) continue;
      uint feat = active_feats[a];
      MetalFeatMeta fm = feat_meta[feat];
      dd g = {so.gain_hi, so.gain_lo};
      if (isnan(g.hi) || (g.hi < 0.0f) || (g.hi == 0.0f && g.lo <= 0.0f)) continue;
      uint rf = fm.real_feat;
      bool take = !found || dd_gt(g, bg) ||
                  (g.hi == bg.hi && g.lo == bg.lo && rf < brf);
      if (take) {
        found = true;
        bg = g;
        best_a = a;
        brf = rf;
      }
    }
    for (ushort mask = 16u; mask >= 1u; mask >>= 1) {
      float og_hi = simd_shuffle_xor(bg.hi, mask);
      float og_lo = simd_shuffle_xor(bg.lo, mask);
      uint oa = simd_shuffle_xor(best_a, mask);
      uint orf = simd_shuffle_xor(brf, mask);
      uint of = simd_shuffle_xor(found ? 1u : 0u, mask);
      if (of != 0u) {
        dd og = {og_hi, og_lo};
        bool take = !found || dd_gt(og, bg) ||
                    (og.hi == bg.hi && og.lo == bg.lo && orf < brf);
        if (take) {
          found = true;
          bg = og;
          best_a = oa;
          brf = orf;
        }
      }
    }
    if (lane == 0u) {
      sg_ghi[sg] = bg.hi;
      sg_glo[sg] = bg.lo;
      sg_lid[sg] = best_a;
      sg_rf[sg] = brf;
      sg_valid[sg] = found ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      bool gfnd = false;
      dd gg = {-1e30f, 0.0f};
      uint ga = 0u;
      uint grf = 0xFFFFFFFFu;
      for (uint s = 0u; s < nsg; ++s) {
        if (sg_valid[s] == 0u) continue;
        dd og = {sg_ghi[s], sg_glo[s]};
        uint orf = sg_rf[s];
        bool take = !gfnd || dd_gt(og, gg) ||
                    (og.hi == gg.hi && og.lo == gg.lo && orf < grf);
        if (take) {
          gfnd = true;
          gg = og;
          ga = sg_lid[s];
          grf = orf;
        }
      }
      uint dst_leaf = eval_leaf_ids[e];
      if (gfnd) {
        MetalSplitOut win = row[ga];
        uint win_feat = active_feats[ga];
        lw_leaf_best[dst_leaf] = {win.gain_hi, win.gain_lo, win.bin_and_flag, win.left_count,
                                  win.left_g, win.left_h, win.tot_g, win.tot_h, ga, win_feat};
        if (feat_meta[win_feat].is_categorical != 0u && cfg.num_active_cat > 0u) {
          uint cat_idx = win.bin_and_flag & 0xFFFFu;
          ulong src_base = ((ulong)e * cfg.num_active_cat + cat_idx) * 8ul;
          ulong dst_base = (ulong)dst_leaf * 8ul;
          for (uint w = 0u; w < 8u; ++w) {
            lw_leaf_cat_bitsets[dst_base + w] = split_cat_bitsets[src_base + w];
          }
        }
      } else {
        lw_leaf_best[dst_leaf] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, 0L, 0L, 0u, 0u};
      }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  }

  // Phase 1: Pick global best open frontier leaf across [0 .. ctrl->num_leaves)
  uint nleaves = ctrl->num_leaves;
  bool can_split = (nleaves < ctrl->max_leaves);

  dd best_g = {-1e30f, 0.0f};
  uint best_lid = 0xFFFFFFFFu;
  bool found = false;

  if (can_split) {
    for (uint l = tid; l < nleaves; l += tg_size) {
      MetalBestLeafOut blo = lw_leaf_best[l];
      if ((blo.bin_and_flag & (1u << 17)) == 0u) continue;
      if (isnan(blo.gain_hi) || blo.gain_hi < 0.0f ||
          (blo.gain_hi == 0.0f && blo.gain_lo <= 0.0f)) continue;
      MetalDevLeafState st = leaf_state[l];
      if (cfg.max_depth > 0u && st.depth >= cfg.max_depth) continue;
      if (st.count < 2u * cfg.min_data_in_leaf) continue;
      if (blo.left_count == 0u || blo.left_count >= st.count) continue;
      dd g = {blo.gain_hi, blo.gain_lo};
      bool take = !found || dd_gt(g, best_g) ||
                  (g.hi == best_g.hi && g.lo == best_g.lo && l < best_lid);
      if (take) {
        found = true;
        best_g = g;
        best_lid = l;
      }
    }
  }

  for (ushort mask = 16u; mask >= 1u; mask >>= 1) {
    float og_hi = simd_shuffle_xor(best_g.hi, mask);
    float og_lo = simd_shuffle_xor(best_g.lo, mask);
    uint olid = simd_shuffle_xor(best_lid, mask);
    uint of = simd_shuffle_xor(found ? 1u : 0u, mask);
    if (of != 0u) {
      dd og = {og_hi, og_lo};
      bool take = !found || dd_gt(og, best_g) ||
                  (og.hi == best_g.hi && og.lo == best_g.lo && olid < best_lid);
      if (take) {
        found = true;
        best_g = og;
        best_lid = olid;
      }
    }
  }

  if (lane == 0u) {
    sg_ghi[sg] = best_g.hi;
    sg_glo[sg] = best_g.lo;
    sg_lid[sg] = best_lid;
    sg_valid[sg] = found ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    bool gfound = false;
    dd gg = {-1e30f, 0.0f};
    uint glid = 0u;
    for (uint s = 0u; s < nsg; ++s) {
      if (sg_valid[s] == 0u) continue;
      dd og = {sg_ghi[s], sg_glo[s]};
      uint olid = sg_lid[s];
      bool take = !gfound || dd_gt(og, gg) ||
                  (og.hi == gg.hi && og.lo == gg.lo && olid < glid);
      if (take) {
        gfound = true;
        gg = og;
        glid = olid;
      }
    }
    if (!gfound) {
      ctrl->early_stopped = 1u;
      *lstate = {0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u};
      for (uint s = 0u; s < 7u; ++s) {
        indirect[s] = {0u, 1u, 1u, 0u};
      }
      tg_found_split = 0u;
      tg_best_lid = 0u;
    } else {
      tg_found_split = 1u;
      tg_best_lid = glid;
      ulong bs_base = (ulong)glid * 8ul;
      for (uint w = 0u; w < 8u; ++w) {
        tg_cat_bs[w] = lw_leaf_cat_bitsets[bs_base + w];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  if (tg_found_split == 0u) return;

  uint lid = tg_best_lid;
  MetalBestLeafOut blo = lw_leaf_best[lid];
  MetalDevLeafState pst = leaf_state[lid];
  MetalFeatMeta fm = feat_meta[blo.best_feat];
  uint threshold = blo.bin_and_flag & 0xFFFFu;
  uint default_left = (blo.bin_and_flag >> 16) & 1u;
  uint impl_iota = (pst.depth == 0u && ctrl->root_implicit_iota != 0u) ? 1u : 0u;

  uint cat_bs[8];
  if (fm.is_categorical != 0u) {
    for (uint w = 0u; w < 8u; ++w) cat_bs[w] = tg_cat_bs[w];
  }

  device const int* src_indices = (pst.buf_parity == 0u) ? indices_a : indices_b;
  device int* dst_indices = (pst.buf_parity == 0u) ? indices_b : indices_a;
  device const int2* src_gh = (pst.buf_parity == 0u) ? gh_a : gh_b;
  device int2* dst_gh = (pst.buf_parity == 0u) ? gh_b : gh_a;
  device const uint* src_packed = (pst.buf_parity == 0u) ? packed_a : packed_b;
  device uint* dst_packed = (pst.buf_parity == 0u) ? packed_b : packed_a;

  device const uchar* col = col_bins + (ulong)blo.best_feat * cfg.N_pad;
  uint sfg = blo.best_feat >> 3;
  uint sdf = blo.best_feat & 7u;
  uint tbegin = pst.begin;
  uint tend = pst.begin + pst.count;
  const bool use_cached_bm = (pst.count <= 8192u);

  // Phase 2A: Classify + count left rows (and cache 1-bit simd_ballot mask when count <= 8192)
  uint lc_thr = 0u;
  uint step = 0u;
  for (uint base = tbegin; base < tend; base += tg_size, ++step) {
    uint i = base + tid;
    bool valid = (i < tend);
    bool gl = false;
    if (valid) {
      uint row = (impl_iota != 0u) ? i : (uint)src_indices[i];
      uint bin = (cfg.has_col_bins != 0u)
                     ? (uint)col[row]
                     : (uint)tiled_bins[((ulong)sfg * cfg.N_pad + row) * 8ul + sdf];
      gl = dev_go_left(bin, threshold, fm.num_bin,
                       fm.default_bin, fm.missing_mode, default_left,
                       fm.is_categorical, cat_bs);
    }
    if (use_cached_bm) {
      uint mask = (uint)static_cast<simd_vote::vote_t>(simd_ballot(gl));
      if (lane == 0u) {
        tg_bm[step * 8u + sg] = mask;
      }
    }
    lc_thr += gl ? 1u : 0u;
  }
  uint sl = simd_sum(lc_thr);
  if (lane == 0u) sg_tot[0][sg] = sl;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint tl = 0u;
    for (uint s = 0u; s < nsg; ++s) tl += sg_tot[0][s];
    tg_total_left = tl;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint lc = tg_total_left;
  uint rc = pst.count - lc;
  if (lc == 0u || rc == 0u) {
    if (tid == 0u) {
      lw_leaf_best[lid] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, 0L, 0L, 0u, 0u};
      lstate->K_compute = 0u;
      lstate->K_sub = 0u;
      lstate->K_eval = 0u;
      lstate->blocks_per_task = 1u;
      for (uint s = 1u; s < 7u; ++s) {
        indirect[s] = {0u, 1u, 1u, 0u};
      }
    }
    return;
  }

  // Phase 2B: Scatter with 1-barrier ping-pong (zero bin re-reads when count <= 8192)
  uint cur_lbase = tbegin;
  uint cur_rbase = tbegin + lc;
  const bool up16 = (cfg.use_packed16 != 0u);
  const bool do_gh = (skip_gh_scatter == 0u);
  step = 0u;

  for (uint base = tbegin; base < tend; base += tg_size, ++step) {
    uint i = base + tid;
    bool valid = (i < tend);
    uint row = 0u;
    uint mask = 0u;
    bool gl = false;
    if (use_cached_bm) {
      mask = tg_bm[step * 8u + sg];
      gl = valid && (((mask >> lane) & 1u) != 0u);
      if (valid) {
        row = (impl_iota != 0u) ? i : (uint)src_indices[i];
      }
    } else {
      if (valid) {
        row = (impl_iota != 0u) ? i : (uint)src_indices[i];
        uint bin = (cfg.has_col_bins != 0u)
                       ? (uint)col[row]
                       : (uint)tiled_bins[((ulong)sfg * cfg.N_pad + row) * 8ul + sdf];
        gl = dev_go_left(bin, threshold, fm.num_bin,
                         fm.default_bin, fm.missing_mode, default_left,
                         fm.is_categorical, cat_bs);
      }
      mask = (uint)static_cast<simd_vote::vote_t>(simd_ballot(gl));
    }
    uint pex_l = popcount(mask & ((1u << lane) - 1u));
    uint s_l = popcount(mask);
    uint cur_buf = step & 1u;
    if (lane == 0u) sg_tot[cur_buf][sg] = s_l;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint my_sg_off = 0u;
    uint step_l_tot = 0u;
    for (uint j = 0u; j < nsg; ++j) {
      uint v = sg_tot[cur_buf][j];
      if (j < sg) my_sg_off += v;
      step_l_tot += v;
    }
    uint active_cnt = min(tg_size, tend - base);
    if (valid) {
      uint l_rank = my_sg_off + pex_l;
      uint out_pos = gl ? (cur_lbase + l_rank) : (cur_rbase + (tid - l_rank));
      dst_indices[out_pos] = (int)row;
      if (do_gh) {
        if (up16) {
          dst_packed[out_pos] = src_packed[i];
        } else {
          dst_gh[out_pos] = src_gh[i];
        }
      }
    }
    cur_lbase += step_l_tot;
    cur_rbase += (active_cnt - step_l_tot);
  }

  // Phase 3: Advance tree/leaf/monotone state & populate next indirect dispatches
  if (tid != 0u) return;

  uint dst_parity = pst.buf_parity ^ 1u;
  uint actual_right = ctrl->num_leaves;
  ctrl->num_leaves = actual_right + 1u;
  ctrl->did_any_split = 1u;
  ctrl->final_parity = dst_parity;

  uint rec_idx = ctrl->num_splits_recorded;
  ctrl->num_splits_recorded = rec_idx + 1u;
  split_records[rec_idx] = {lid, blo.best_feat, threshold, default_left,
                            lc, rc, blo.left_g, blo.left_h, blo.tot_g, blo.tot_h};
  if (fm.is_categorical != 0u) {
    ulong bs_out = (ulong)rec_idx * 8ul;
    for (uint w = 0u; w < 8u; ++w) {
      dev_tree_cat_bitsets[bs_out + w] = tg_cat_bs[w];
    }
  }

  uint parent_slot = pst.hist_slot;
  uint child_depth = pst.depth + 1u;

  dd inv_g = {cfg.inv_scale_g_hi, cfg.inv_scale_g_lo};
  dd inv_h = {cfg.inv_scale_h_hi, cfg.inv_scale_h_lo};
  dd tot_g_d = dd_mul(dd_from_long(blo.tot_g), inv_g);
  dd tot_h_eff = dd_add(dd_mul(dd_from_long(blo.tot_h), inv_h), {0.0f, 2e-15f});
  dd lg_d = dd_mul(dd_from_long(blo.left_g), inv_g);
  dd lh_eff = dd_add(dd_mul(dd_from_long(blo.left_h), inv_h), {0.0f, 1e-15f});
  dd rg_d = dd_sub(tot_g_d, lg_d);
  dd rh_eff = dd_sub(tot_h_eff, lh_eff);
  dd par_out = {pst.parent_out_hi, pst.parent_out_lo};

  float eff_l2 = (fm.is_categorical != 0u && fm.num_bin > cfg.max_cat_to_onehot)
                     ? (cfg.lambda_l2 + cfg.cat_l2) : cfg.lambda_l2;
  dd l_out = dd_leaf_output(lg_d, lh_eff, cfg.lambda_l1, eff_l2,
                            cfg.max_delta_step, cfg.path_smooth, lc, par_out);
  dd r_out = dd_leaf_output(rg_d, rh_eff, cfg.lambda_l1, eff_l2,
                            cfg.max_delta_step, cfg.path_smooth, rc, par_out);

  dd l_min = {pst.min_out_hi, pst.min_out_lo};
  dd l_max = {pst.max_out_hi, pst.max_out_lo};
  dd r_min = l_min;
  dd r_max = l_max;
  if (cfg.use_monotone != 0u) {
    l_out = dd_clamp(l_out, l_min, l_max);
    r_out = dd_clamp(r_out, r_min, r_max);
    if (fm.is_categorical == 0u && fm.monotone_type != 0) {
      if ((fm.monotone_type > 0 && dd_gt(l_out, r_out)) ||
          (fm.monotone_type < 0 && dd_gt(r_out, l_out))) {
        dd avg = dd_clamp(dd_mul(dd_add(l_out, r_out), {0.5f, 0.0f}), l_min, l_max);
        l_out = avg;
        r_out = avg;
      }
      dd mid = dd_mul(dd_add(l_out, r_out), {0.5f, 0.0f});
      if (fm.monotone_type > 0) {
        l_max = dd_min(l_max, mid);
        r_min = dd_max(r_min, mid);
      } else {
        l_min = dd_max(l_min, mid);
        r_max = dd_min(r_max, mid);
      }
    }
  }

  uint l_slot = (lc < rc) ? actual_right : parent_slot;
  uint r_slot = (lc < rc) ? parent_slot : actual_right;

  leaf_state[lid] = {tbegin, lc, l_slot, child_depth, dst_parity, child_name(pst.pad0, false),
                     lg_d.hi, lg_d.lo, lh_eff.hi, lh_eff.lo, l_out.hi, l_out.lo,
                     l_min.hi, l_min.lo, l_max.hi, l_max.lo};
  leaf_state[actual_right] = {tbegin + lc, rc, r_slot, child_depth, dst_parity, child_name(pst.pad0, true),
                              rg_d.hi, rg_d.lo, rh_eff.hi, rh_eff.lo, r_out.hi, r_out.lo,
                              r_min.hi, r_min.lo, r_max.hi, r_max.lo};

  lw_leaf_best[lid] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, 0L, 0L, 0u, 0u};
  lw_leaf_best[actual_right] = {-INFINITY, 0.0f, 0u, 0u, 0L, 0L, 0L, 0L, 0u, 0u};

  uint next_comp = 0u;
  uint next_sub = 0u;
  uint next_eval = 0u;
  uint small_rows = 0u;

  if (ctrl->num_leaves < ctrl->max_leaves && (cfg.max_depth == 0u || child_depth < cfg.max_depth)) {
    uint smaller_leaf = (lc < rc) ? lid : actual_right;
    uint larger_leaf = (lc < rc) ? actual_right : lid;
    uint small_cnt = min(lc, rc);
    uint large_cnt = max(lc, rc);
    uint small_slot = actual_right;
    bool small_ok = (small_cnt >= 2u * cfg.min_data_in_leaf);
    bool large_ok = (large_cnt >= 2u * cfg.min_data_in_leaf);
    float child_mpen = (cfg.use_monotone != 0u) ? compute_mono_penalty(child_depth, cfg.monotone_penalty) : 1.0f;

    if (small_ok || large_ok) {
      MetalDevLeafState sst = leaf_state[smaller_leaf];
      MetalDevLeafState lst = leaf_state[larger_leaf];
      next_hist_leaves[0] = {sst.begin, sst.count, sst.hist_slot, dst_parity};
      next_comp = 1u;
      small_rows = sst.count;

      uint eval_mask = (small_ok ? 1u : 0u) | (large_ok ? 2u : 0u);
      uint idx_small = 0u;
      uint idx_large = small_ok ? 1u : 0u;
      next_sub_pairs[0] = {parent_slot, small_slot, idx_small, idx_large, eval_mask, 0u, 0u, 0u};
      next_sub = 1u;

      if (small_ok) {
        eval_leaf_ids[next_eval] = smaller_leaf;
        next_split_leaves[next_eval] = {sst.hist_slot, sst.count, sst.sum_g_hi, sst.sum_g_lo,
                                        sst.sum_h_hi, sst.sum_h_lo, sst.parent_out_hi, sst.parent_out_lo,
                                        sst.min_out_hi, sst.min_out_lo, sst.max_out_hi, sst.max_out_lo,
                                        child_mpen, smaller_leaf, 0u, 0u};
        if (cfg.sample_features > 0u) {
          draw_node_features(node_masks, next_eval, cfg.num_active, cfg.sample_features, cfg.sample_seed,
                             cfg.tree_ctr_lo, sst.pad0);
        }
        next_eval++;
      }
      if (large_ok) {
        eval_leaf_ids[next_eval] = larger_leaf;
        next_split_leaves[next_eval] = {lst.hist_slot, lst.count, lst.sum_g_hi, lst.sum_g_lo,
                                        lst.sum_h_hi, lst.sum_h_lo, lst.parent_out_hi, lst.parent_out_lo,
                                        lst.min_out_hi, lst.min_out_lo, lst.max_out_hi, lst.max_out_lo,
                                        child_mpen, larger_leaf, 0u, 0u};
        if (cfg.sample_features > 0u) {
          draw_node_features(node_masks, next_eval, cfg.num_active, cfg.sample_features, cfg.sample_seed,
                             cfg.tree_ctr_lo, lst.pad0);
        }
        next_eval++;
      }
    }
  }

  uint fgroups = (cfg.num_active + 7u) / 8u;
  uint B_next = 1u;
  if (next_comp > 0u) {
    if (small_rows >= 16384u) {
      B_next = max(1u, min(16u, 160u / max(1u, fgroups)));
    } else if (small_rows >= 4096u) {
      B_next = max(1u, min(8u, 80u / max(1u, fgroups)));
    } else if (small_rows >= 1024u) {
      B_next = max(1u, min(4u, 40u / max(1u, fgroups)));
    }
  }

  lstate->K_compute = next_comp;
  lstate->K_sub = next_sub;
  lstate->K_eval = next_eval;
  lstate->blocks_per_task = B_next;
  lstate->implicit_iota = 0u;
  indirect[1] = {next_comp * fgroups * B_next, 1u, 1u, 0u};
  indirect[2] = {(B_next > 1u && next_comp > 0u) ? (next_comp * cfg.num_active) : 0u, 1u, 1u, 0u};
  indirect[3] = {(next_sub > 0u) ? ((next_sub * cfg.num_active + 3u) / 4u) : 0u, 1u, 1u, 0u};
  indirect[4] = {next_comp * cfg.num_active, 1u, 1u, 0u};
  indirect[5] = {next_eval, 1u, 1u, 0u};
  indirect[6] = {next_eval * cfg.num_active_cat, 1u, 1u, 0u};
}

// ============================================================================
// SPARSE COMPRESSED-COLUMN HISTOGRAM KERNELS (non-default entries + derived omitted bin)
// ============================================================================
struct MetalSparseColMeta {
  uint begin;
  uint end;
  uint omitted_bin;
  uint pad0;
};

struct MetalSparseHistLeafDesc {
  uint leaf_id;
  uint hist_slot;
  uint pad0;
  uint pad1;
  long sum_g_q;
  long sum_h_q;
};

struct MetalSparseHistParams {
  uint num_sparse_active;
  uint num_leaves;
  uint num_dense_gpu;
  uint hist_stride;
  uint const_hess;
  uint use_packed16;
  uint is_unbagged_root;
  uint pad0;
};

inline void tg_atomic_add_i64_sparse(threadgroup atomic_uint* lo,
                                     threadgroup atomic_uint* hi,
                                     long v) {
  ulong u = as_type<ulong>(v);
  uint u_lo = (uint)(u & 0xFFFFFFFFUL);
  uint u_hi = (uint)(u >> 32);
  uint old_lo = atomic_fetch_add_explicit(lo, u_lo, memory_order_relaxed);
  uint carry = ((old_lo + u_lo) < old_lo) ? 1u : 0u;
  atomic_fetch_add_explicit(hi, u_hi + carry, memory_order_relaxed);
}

kernel void hist_sparse_cols_i32(
    device const MetalSparseColMeta* col_meta [[buffer(0)]],
    device const uint* sparse_rows [[buffer(1)]],
    device const uchar* sparse_bins [[buffer(2)]],
    device const int* row_leaf_id [[buffer(3)]],
    device const int2* gh [[buffer(4)]],
    device const uint* packed_gh [[buffer(5)]],
    device const uint* sparse_active_feats [[buffer(6)]],
    device const MetalSparseHistLeafDesc* leaves [[buffer(7)]],
    device int* hist_g [[buffer(8)]],
    device int* hist_h [[buffer(9)]],
    constant MetalSparseHistParams& sp [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
  const uint act_i = tgid.x;
  const uint leaf_k = tgid.y;
  if (act_i >= sp.num_sparse_active || leaf_k >= sp.num_leaves) return;

  const uint g = sparse_active_feats[act_i];
  const MetalSparseColMeta cm = col_meta[g - sp.num_dense_gpu];
  const MetalSparseHistLeafDesc ld = leaves[leaf_k];

  threadgroup atomic_int tg_g[256];
  threadgroup atomic_int tg_h[256];
  atomic_store_explicit(&tg_g[tid], 0, memory_order_relaxed);
  atomic_store_explicit(&tg_h[tid], 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int target_leaf = (int)ld.leaf_id;
  for (uint p = cm.begin + tid; p < cm.end; p += 256u) {
    const uint row = sparse_rows[p];
    if (sp.is_unbagged_root != 0u || row_leaf_id[row] == target_leaf) {
      const uint b = (uint)sparse_bins[p];
      int gv = 0;
      int hv = 0;
      if (sp.use_packed16 != 0u) {
        const uint pk = packed_gh[row];
        gv = (int)(short)(pk & 0xFFFFu);
        hv = (int)(pk - (uint)gv) >> 16;
      } else {
        const int2 ghv = gh[row];
        gv = ghv.x;
        hv = (sp.const_hess != 0u) ? 1 : ghv.y;
      }
      atomic_fetch_add_explicit(&tg_g[b], gv, memory_order_relaxed);
      atomic_fetch_add_explicit(&tg_h[b], hv, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  int my_g = atomic_load_explicit(&tg_g[tid], memory_order_relaxed);
  int my_h = atomic_load_explicit(&tg_h[tid], memory_order_relaxed);

  // Reduce non-default totals across all 256 bins (omitted_bin slot is 0).
  const uint sg = tid >> 5;
  const uint lane = tid & 31u;
  int sg_g = simd_sum(my_g);
  int sg_h = simd_sum(my_h);
  threadgroup int tg_sg_g[8];
  threadgroup int tg_sg_h[8];
  if (lane == 0u) {
    tg_sg_g[sg] = sg_g;
    tg_sg_h[sg] = sg_h;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == cm.omitted_bin) {
    long nondef_g = 0;
    long nondef_h = 0;
    for (uint s = 0u; s < 8u; ++s) {
      nondef_g += (long)tg_sg_g[s];
      nondef_h += (long)tg_sg_h[s];
    }
    my_g = (int)(ld.sum_g_q - nondef_g);
    my_h = (int)(ld.sum_h_q - nondef_h);
  }

  const ulong out_base = ((ulong)ld.hist_slot * (ulong)sp.hist_stride + (ulong)g) * 256ul;
  hist_g[out_base + tid] = my_g;
  hist_h[out_base + tid] = my_h;
}

kernel void hist_sparse_cols_long(
    device const MetalSparseColMeta* col_meta [[buffer(0)]],
    device const uint* sparse_rows [[buffer(1)]],
    device const uchar* sparse_bins [[buffer(2)]],
    device const int* row_leaf_id [[buffer(3)]],
    device const int2* gh [[buffer(4)]],
    device const uint* sparse_active_feats [[buffer(5)]],
    device const MetalSparseHistLeafDesc* leaves [[buffer(6)]],
    device long* hist_g [[buffer(7)]],
    device long* hist_h [[buffer(8)]],
    constant MetalSparseHistParams& sp [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
  const uint act_i = tgid.x;
  const uint leaf_k = tgid.y;
  if (act_i >= sp.num_sparse_active || leaf_k >= sp.num_leaves) return;

  const uint g = sparse_active_feats[act_i];
  const MetalSparseColMeta cm = col_meta[g - sp.num_dense_gpu];
  const MetalSparseHistLeafDesc ld = leaves[leaf_k];

  threadgroup atomic_uint tg_g_lo[256];
  threadgroup atomic_uint tg_g_hi[256];
  threadgroup atomic_uint tg_h_lo[256];
  threadgroup atomic_uint tg_h_hi[256];
  atomic_store_explicit(&tg_g_lo[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&tg_g_hi[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&tg_h_lo[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&tg_h_hi[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int target_leaf = (int)ld.leaf_id;
  for (uint p = cm.begin + tid; p < cm.end; p += 256u) {
    const uint row = sparse_rows[p];
    if (sp.is_unbagged_root != 0u || row_leaf_id[row] == target_leaf) {
      const uint b = (uint)sparse_bins[p];
      const int2 ghv = gh[row];
      const long gv = (long)ghv.x;
      const long hv = (sp.const_hess != 0u) ? 1l : (long)ghv.y;
      tg_atomic_add_i64_sparse(&tg_g_lo[b], &tg_g_hi[b], gv);
      tg_atomic_add_i64_sparse(&tg_h_lo[b], &tg_h_hi[b], hv);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong g_bits = (ulong)atomic_load_explicit(&tg_g_lo[tid], memory_order_relaxed) |
                       ((ulong)atomic_load_explicit(&tg_g_hi[tid], memory_order_relaxed) << 32);
  const ulong h_bits = (ulong)atomic_load_explicit(&tg_h_lo[tid], memory_order_relaxed) |
                       ((ulong)atomic_load_explicit(&tg_h_hi[tid], memory_order_relaxed) << 32);
  long my_g = as_type<long>(g_bits);
  long my_h = as_type<long>(h_bits);

  threadgroup long tg_red_g[256];
  threadgroup long tg_red_h[256];
  tg_red_g[tid] = my_g;
  tg_red_h[tid] = my_h;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint off = 128u; off > 0u; off >>= 1) {
    if (tid < off) {
      tg_red_g[tid] += tg_red_g[tid + off];
      tg_red_h[tid] += tg_red_h[tid + off];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == cm.omitted_bin) {
    my_g = ld.sum_g_q - tg_red_g[0];
    my_h = ld.sum_h_q - tg_red_h[0];
  }

  const ulong out_base = ((ulong)ld.hist_slot * (ulong)sp.hist_stride + (ulong)g) * 256ul;
  hist_g[out_base + tid] = my_g;
  hist_h[out_base + tid] = my_h;
}

// ============================================================================
// PACKED 1-BIT & 2-BIT SUB-BYTE HISTOGRAM KERNELS (register-only, ZERO atomics!)
// ============================================================================
struct MetalSubByteColMeta {
  ulong byte_offset;
  uchar bit_type;
  uchar raw_to_bin[4];
  uchar num_bin;
  ushort pad0;
};

struct MetalSubByteHistParams {
  uint num_subbyte_active;
  uint num_leaves;
  uint subbyte_gpu_base;
  uint hist_stride;
  uint const_hess;
  uint use_packed16;
  uint implicit_iota;
  uint blocks_per_task;
};

inline void sb_load_gh_i32(device const int2* gh,
                           device const uint* packed_gh,
                           uint row,
                           uint use_packed16,
                           uint const_hess,
                           thread int& gv,
                           thread int& hv) {
  if (use_packed16 != 0u) {
    const uint pk = packed_gh[row];
    gv = (int)(short)(pk & 0xFFFFu);
    hv = (const_hess != 0u) ? 1 : ((int)(pk - (uint)gv) >> 16);
  } else {
    const int2 v = gh[row];
    gv = v.x;
    hv = (const_hess != 0u) ? 1 : v.y;
  }
}

kernel void hist_subbyte_cols_i32(
    device const MetalSubByteColMeta* col_meta [[buffer(0)]],
    device const uchar* subbyte_data [[buffer(1)]],
    device const int* data_indices [[buffer(2)]],
    device const int2* gh [[buffer(3)]],
    device const uint* packed_gh [[buffer(4)]],
    device const uint* subbyte_active_feats [[buffer(5)]],
    device const MetalHistLeafDesc* leaves [[buffer(6)]],
    device int* dst_g [[buffer(7)]],
    device int* dst_h [[buffer(8)]],
    constant MetalSubByteHistParams& sp [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
  const uint B = max(1u, sp.blocks_per_task);
  const uint act_i = tgid.x / B;
  const uint blk = tgid.x % B;
  const uint leaf_k = tgid.y;
  if (act_i >= sp.num_subbyte_active || leaf_k >= sp.num_leaves) return;

  const uint g = subbyte_active_feats[act_i];
  const MetalSubByteColMeta cm = col_meta[g - sp.subbyte_gpu_base];
  const MetalHistLeafDesc ld = leaves[leaf_k];
  device const uchar* col_ptr = subbyte_data + cm.byte_offset;

  int g_acc[4] = {0, 0, 0, 0};
  int h_acc[4] = {0, 0, 0, 0};

  const uint cnt = ld.count;
  const uint chunk = (cnt + B - 1u) / B;
  const uint i_begin = min(cnt, blk * chunk);
  const uint i_end = min(cnt, i_begin + chunk);

  if (cm.bit_type == 1u) {
    if (sp.implicit_iota != 0u && ld.begin == 0u) {
      const uint w_begin = (i_begin + 31u) >> 5;
      const uint w_end = i_end >> 5;
      const uint head_end = min(i_end, w_begin << 5);
      for (uint r = i_begin + tid; r < head_end; r += 256u) {
        int gv, hv;
        sb_load_gh_i32(gh, packed_gh, r, sp.use_packed16, sp.const_hess, gv, hv);
        const uint raw = ((uint)col_ptr[r >> 3] >> (r & 7u)) & 1u;
        if (raw == 0u) { g_acc[0] += gv; h_acc[0] += hv; }
        else { g_acc[1] += gv; h_acc[1] += hv; }
      }
      device const uint* words = reinterpret_cast<device const uint*>(col_ptr);
      for (uint wi = w_begin + tid; wi < w_end; wi += 256u) {
        const uint w = words[wi];
        const uint base = wi << 5;
        if (w == 0u) {
          for (uint bit = 0u; bit < 32u; ++bit) {
            int gv, hv;
            sb_load_gh_i32(gh, packed_gh, base + bit, sp.use_packed16, sp.const_hess, gv, hv);
            g_acc[0] += gv;
            h_acc[0] += hv;
          }
        } else if (w == 0xFFFFFFFFu) {
          for (uint bit = 0u; bit < 32u; ++bit) {
            int gv, hv;
            sb_load_gh_i32(gh, packed_gh, base + bit, sp.use_packed16, sp.const_hess, gv, hv);
            g_acc[1] += gv;
            h_acc[1] += hv;
          }
        } else {
          for (uint bit = 0u; bit < 32u; ++bit) {
            int gv, hv;
            sb_load_gh_i32(gh, packed_gh, base + bit, sp.use_packed16, sp.const_hess, gv, hv);
            const int m1 = -((int)((w >> bit) & 1u));
            const int m0 = ~m1;
            g_acc[1] += gv & m1;
            h_acc[1] += hv & m1;
            g_acc[0] += gv & m0;
            h_acc[0] += hv & m0;
          }
        }
      }
      const uint tail_start = max(head_end, w_end << 5);
      for (uint r = tail_start + tid; r < i_end; r += 256u) {
        int gv, hv;
        sb_load_gh_i32(gh, packed_gh, r, sp.use_packed16, sp.const_hess, gv, hv);
        const uint raw = ((uint)col_ptr[r >> 3] >> (r & 7u)) & 1u;
        if (raw == 0u) { g_acc[0] += gv; h_acc[0] += hv; }
        else { g_acc[1] += gv; h_acc[1] += hv; }
      }
    } else {
      for (uint i = i_begin + tid; i < i_end; i += 256u) {
        const uint row = (uint)data_indices[ld.begin + i];
        int gv, hv;
        sb_load_gh_i32(gh, packed_gh, row, sp.use_packed16, sp.const_hess, gv, hv);
        const uint raw = ((uint)col_ptr[row >> 3] >> (row & 7u)) & 1u;
        if (raw == 0u) { g_acc[0] += gv; h_acc[0] += hv; }
        else { g_acc[1] += gv; h_acc[1] += hv; }
      }
    }
  } else {
    // 2-bit packed column: 4 register bins, zero atomics.
    if (sp.implicit_iota != 0u && ld.begin == 0u) {
      for (uint r = i_begin + tid; r < i_end; r += 256u) {
        int gv, hv;
        sb_load_gh_i32(gh, packed_gh, r, sp.use_packed16, sp.const_hess, gv, hv);
        const uint raw = ((uint)col_ptr[r >> 2] >> ((r & 3u) << 1)) & 3u;
        g_acc[raw] += gv;
        h_acc[raw] += hv;
      }
    } else {
      for (uint i = i_begin + tid; i < i_end; i += 256u) {
        const uint row = (uint)data_indices[ld.begin + i];
        int gv, hv;
        sb_load_gh_i32(gh, packed_gh, row, sp.use_packed16, sp.const_hess, gv, hv);
        const uint raw = ((uint)col_ptr[row >> 2] >> ((row & 3u) << 1)) & 3u;
        g_acc[raw] += gv;
        h_acc[raw] += hv;
      }
    }
  }

  const uint n_raw = (cm.bit_type == 1u) ? 2u : 4u;
  threadgroup int tg_g[4][8];
  threadgroup int tg_h[4][8];
  for (uint k = 0u; k < n_raw; ++k) {
    const int sg = simd_sum(g_acc[k]);
    const int sh = simd_sum(h_acc[k]);
    if (simd_lane == 0u) {
      tg_g[k][simd_id] = sg;
      tg_h[k][simd_id] = sh;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    if (B == 1u) {
      const ulong out_base = ((ulong)ld.hist_slot * (ulong)sp.hist_stride + (ulong)g) * 256ul;
      for (uint b = 0u; b < (uint)cm.num_bin; ++b) {
        dst_g[out_base + b] = 0;
        dst_h[out_base + b] = 0;
      }
      for (uint k = 0u; k < n_raw; ++k) {
        int tot_g = 0;
        int tot_h = 0;
        for (uint w = 0u; w < 8u; ++w) {
          tot_g += tg_g[k][w];
          tot_h += tg_h[k][w];
        }
        const uint b = (uint)cm.raw_to_bin[k];
        if (b < (uint)cm.num_bin) {
          dst_g[out_base + b] += tot_g;
          dst_h[out_base + b] += tot_h;
        }
      }
    } else {
      const ulong pbase = (((ulong)leaf_k * (ulong)sp.num_subbyte_active + (ulong)act_i) * (ulong)B + (ulong)blk) * 4ul;
      for (uint k = 0u; k < 4u; ++k) {
        int tot_g = 0;
        int tot_h = 0;
        if (k < n_raw) {
          for (uint w = 0u; w < 8u; ++w) {
            tot_g += tg_g[k][w];
            tot_h += tg_h[k][w];
          }
        }
        dst_g[pbase + k] = tot_g;
        dst_h[pbase + k] = tot_h;
      }
    }
  }
}

kernel void reduce_subbyte_partials_i32(
    device const MetalSubByteColMeta* col_meta [[buffer(0)]],
    device const int* partial_g [[buffer(1)]],
    device const int* partial_h [[buffer(2)]],
    device const uint* subbyte_active_feats [[buffer(3)]],
    device const MetalHistLeafDesc* leaves [[buffer(4)]],
    device int* hist_g [[buffer(5)]],
    device int* hist_h [[buffer(6)]],
    constant MetalSubByteHistParams& sp [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
  const uint act_i = gid.x;
  const uint leaf_k = gid.y;
  if (act_i >= sp.num_subbyte_active || leaf_k >= sp.num_leaves) return;

  const uint g = subbyte_active_feats[act_i];
  const MetalSubByteColMeta cm = col_meta[g - sp.subbyte_gpu_base];
  const MetalHistLeafDesc ld = leaves[leaf_k];
  const uint B = max(1u, sp.blocks_per_task);
  const uint n_raw = (cm.bit_type == 1u) ? 2u : 4u;
  const ulong out_base = ((ulong)ld.hist_slot * (ulong)sp.hist_stride + (ulong)g) * 256ul;
  for (uint b = 0u; b < (uint)cm.num_bin; ++b) {
    hist_g[out_base + b] = 0;
    hist_h[out_base + b] = 0;
  }
  const ulong ptask = ((ulong)leaf_k * (ulong)sp.num_subbyte_active + (ulong)act_i) * (ulong)B * 4ul;
  for (uint k = 0u; k < n_raw; ++k) {
    int tot_g = 0;
    int tot_h = 0;
    for (uint blk = 0u; blk < B; ++blk) {
      tot_g += partial_g[ptask + (ulong)blk * 4ul + k];
      tot_h += partial_h[ptask + (ulong)blk * 4ul + k];
    }
    const uint b = (uint)cm.raw_to_bin[k];
    if (b < (uint)cm.num_bin) {
      hist_g[out_base + b] += tot_g;
      hist_h[out_base + b] += tot_h;
    }
  }
}

kernel void hist_subbyte_cols_long(
    device const MetalSubByteColMeta* col_meta [[buffer(0)]],
    device const uchar* subbyte_data [[buffer(1)]],
    device const int* data_indices [[buffer(2)]],
    device const int2* gh [[buffer(3)]],
    device const uint* subbyte_active_feats [[buffer(4)]],
    device const MetalHistLeafDesc* leaves [[buffer(5)]],
    device long* hist_g [[buffer(6)]],
    device long* hist_h [[buffer(7)]],
    constant MetalSubByteHistParams& sp [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
  const uint act_i = tgid.x;
  const uint leaf_k = tgid.y;
  if (act_i >= sp.num_subbyte_active || leaf_k >= sp.num_leaves) return;

  const uint g = subbyte_active_feats[act_i];
  const MetalSubByteColMeta cm = col_meta[g - sp.subbyte_gpu_base];
  const MetalHistLeafDesc ld = leaves[leaf_k];
  device const uchar* col_ptr = subbyte_data + cm.byte_offset;

  long g_acc[4] = {0l, 0l, 0l, 0l};
  long h_acc[4] = {0l, 0l, 0l, 0l};

  if (cm.bit_type == 1u) {
    for (uint i = tid; i < ld.count; i += 256u) {
      const uint row = (sp.implicit_iota != 0u && ld.begin == 0u) ? i : (uint)data_indices[ld.begin + i];
      const int2 v = gh[row];
      const long gv = (long)v.x;
      const long hv = (sp.const_hess != 0u) ? 1l : (long)v.y;
      const uint raw = ((uint)col_ptr[row >> 3] >> (row & 7u)) & 1u;
      if (raw == 0u) { g_acc[0] += gv; h_acc[0] += hv; }
      else { g_acc[1] += gv; h_acc[1] += hv; }
    }
  } else {
    for (uint i = tid; i < ld.count; i += 256u) {
      const uint row = (sp.implicit_iota != 0u && ld.begin == 0u) ? i : (uint)data_indices[ld.begin + i];
      const int2 v = gh[row];
      const long gv = (long)v.x;
      const long hv = (sp.const_hess != 0u) ? 1l : (long)v.y;
      const uint raw = ((uint)col_ptr[row >> 2] >> ((row & 3u) << 1)) & 3u;
      g_acc[raw] += gv;
      h_acc[raw] += hv;
    }
  }

  const uint n_raw = (cm.bit_type == 1u) ? 2u : 4u;
  threadgroup long s_g[256];
  threadgroup long s_h[256];
  const ulong out_base = ((ulong)ld.hist_slot * (ulong)sp.hist_stride + (ulong)g) * 256ul;
  if (tid == 0u) {
    for (uint b = 0u; b < (uint)cm.num_bin; ++b) {
      hist_g[out_base + b] = 0l;
      hist_h[out_base + b] = 0l;
    }
  }
  for (uint k = 0u; k < n_raw; ++k) {
    s_g[tid] = g_acc[k];
    s_h[tid] = h_acc[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1) {
      if (tid < off) {
        s_g[tid] += s_g[tid + off];
        s_h[tid] += s_h[tid + off];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
      const uint b = (uint)cm.raw_to_bin[k];
      if (b < (uint)cm.num_bin) {
        hist_g[out_base + b] += s_g[0];
        hist_h[out_base + b] += s_h[0];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ============================================================================
// 5. GPU ROUNDS: GRADIENTS, QUANTIZATION AND SCORES WITHOUT THE HOST
// ============================================================================
// Scores are double-floats (hi, lo), one plane per class. Blocks of kRoundBlockRows rows give fixed
// summation orders, so that runs repeat exactly.

struct MetalRoundTreeParams {
  MetalDevTreeConfig cfg;
  MetalSplitDispatchParams sp;
};

struct MetalRoundParams {
  uint num_data;
  uint num_class;
  uint class_id;
  uint kind;
  uint has_weight;
  uint const_hess;
  uint dither_seed;
  uint num_blocks;
  float sigmoid;
  float negative_weight;
  float positive_weight;
  float factor;
  float rate_hi;
  float rate_lo;
  float sum_budget;
  float param;
  uint has_bag;
};

struct MetalRoundSampleParams {
  uint num_data;
  uint num_class;
  uint num_blocks;
  uint positive_below;
  uint negative_below;
  uint by_label;
  uint jump_factor;
  uint jump_summand;
  uint last_factor;
  uint last_summand;
  uint last_stream;
  uint top_k;
  uint other_k;
  uint seed;
};

struct MetalRoundBlockStats {
  float sum_g;
  float sum_g_lo;
  float sum_h;
  float sum_h_lo;
  float sum_abs_g;
  float sum_abs_h;
  float max_abs_g;
  float max_abs_h;
  float small_sum_g;
  float small_sum_h;
  uint small_cnt_g;
  uint small_cnt_h;
};

struct MetalRoundTreeStats {
  float sum_g_hi;
  float sum_g_lo;
  float sum_h_hi;
  float sum_h_lo;
  float sum_abs_g;
  float sum_abs_h;
  float max_abs_g;
  float max_abs_h;
  float scale_g;
  float scale_h;
  uint dither_g;
  uint dither_h;
  uint num_rows;
};

constant uint kRoundBlockRows = 4096u;

inline float2 round_pointwise_gradient(float2 score, float label, constant MetalRoundParams& p) {
  if (p.kind == 0u) {
    return float2(dd_sub({score.x, score.y}, dd_make(label)).hi, 1.0f);
  }
  // Kinds as in ObjectiveFunction::DeviceGradientSpec, formulas as in the objectives' GetGradients
  const float c = p.param;
  switch (p.kind) {
    case 4u: {  // Huber
      const float d = dd_sub({score.x, score.y}, dd_make(label)).hi;
      return float2(clamp(d, -c, c), 1.0f);
    }
    case 5u: {  // Fair
      const float d = dd_sub({score.x, score.y}, dd_make(label)).hi;
      const float r = c / (abs(d) + c);
      return float2(d * r, r * r);
    }
    case 6u: {  // Poisson
      const float e = exp(score.x);
      return float2(e - label, e * c);
    }
    case 7u: {  // Gamma
      const float e = label * exp(-score.x);
      return float2(1.0f - e, e);
    }
    case 8u: {  // Tweedie
      const float e2 = exp((2.0f - c) * score.x);
      const float e1 = (label != 0.0f) ? label * exp((1.0f - c) * score.x) : 0.0f;
      return float2(e2 - e1, (2.0f - c) * e2 - (1.0f - c) * e1);
    }
    case 9u: {  // cross-entropy: z = 1 / (1 + exp(-score)), 1 - z without cancellation
      const float z = 1.0f / (1.0f + exp(-score.x));
      const float q = 1.0f / (1.0f + exp(score.x));
      return float2(z * (1.0f - label) - q * label, z * q);
    }
    default: break;
  }
  const bool pos = (p.kind == 3u) ? (int)label == (int)p.class_id : label > 0.0f;
  const float t = (pos ? p.sigmoid : -p.sigmoid) * score.x;
  const float a = p.sigmoid / (1.0f + exp(t));   // |response|
  const float b = p.sigmoid / (1.0f + exp(-t));  // sigmoid - |response|, without cancellation
  const float w = pos ? p.positive_weight : p.negative_weight;
  return float2((pos ? -a : a) * w, a * b * w);
}

// Sums of (g, h) pairs over one block, by a threadgroup of 256 threads in 8 simdgroups. The signed sums are
// double-floats: they cancel, and the root's leaf value and gain come from them.
struct RoundSums {
  dd g;
  dd h;
  float2 abs_sums;
  float2 maxs;
};

inline RoundSums round_sums_zero() {
  return {{0.0f, 0.0f}, {0.0f, 0.0f}, float2(0.0f), float2(0.0f)};
}

inline void round_add(thread RoundSums& s, float2 gh) {
  s.g = dd_add(s.g, dd_make(gh.x));
  s.h = dd_add(s.h, dd_make(gh.y));
  s.abs_sums += abs(gh);
  s.maxs = max(s.maxs, abs(gh));
}

inline dd round_simd_sum(dd v) {
  for (ushort step = 16u; step > 0u; step >>= 1) {
    v = dd_add(v, {simd_shuffle_xor(v.hi, step), simd_shuffle_xor(v.lo, step)});
  }
  return v;
}

inline void round_store_block(RoundSums s, uint tid, threadgroup RoundSums* tg_sums,
                              device MetalRoundBlockStats* out) {
  s.g = round_simd_sum(s.g);
  s.h = round_simd_sum(s.h);
  s.abs_sums = simd_sum(s.abs_sums);
  s.maxs = simd_max(s.maxs);
  if ((tid & 31u) == 0u) tg_sums[tid >> 5] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0u) return;
  RoundSums a = tg_sums[0];
  for (uint i = 1u; i < 8u; ++i) {
    a.g = dd_add(a.g, tg_sums[i].g);
    a.h = dd_add(a.h, tg_sums[i].h);
    a.abs_sums += tg_sums[i].abs_sums;
    a.maxs = max(a.maxs, tg_sums[i].maxs);
  }
  out->sum_g = a.g.hi;
  out->sum_g_lo = a.g.lo;
  out->sum_h = a.h.hi;
  out->sum_h_lo = a.h.lo;
  out->sum_abs_g = a.abs_sums.x;
  out->sum_abs_h = a.abs_sums.y;
  out->max_abs_g = a.maxs.x;
  out->max_abs_h = a.maxs.y;
  out->small_sum_g = 0.0f;
  out->small_sum_h = 0.0f;
  out->small_cnt_g = 0;
  out->small_cnt_h = 0;
}

kernel void round_gradients_pointwise(
    device const float2* score [[buffer(0)]],
    device const float* label [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device float2* grad [[buffer(3)]],
    device MetalRoundBlockStats* blocks [[buffer(4)]],
    constant MetalRoundParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  threadgroup RoundSums tg_sums[8];
  RoundSums s = round_sums_zero();
  const uint begin = tgid * kRoundBlockRows;
  const uint end = min(begin + kRoundBlockRows, p.num_data);
  const ulong plane = (ulong)p.class_id * p.num_data;
  for (uint i = begin + tid; i < end; i += 256u) {
    float2 gh = round_pointwise_gradient(score[plane + i], label[i], p);
    if (p.has_weight != 0u) gh = (weight[i] == 0.0f) ? float2(0.0f) : gh * weight[i];
    grad[plane + i] = gh;
    round_add(s, gh);
  }
  round_store_block(s, tid, tg_sums, &blocks[tgid]);
}

inline uint round_dither_hash(uint x) {
  x = (x ^ (x >> 16)) * 0x7FEB352Du;
  x = (x ^ (x >> 15)) * 0x846CA68Bu;
  return x ^ (x >> 16);
}

// Rows that a round is fitted to: a bit per row and a count per block of kRoundBlockRows rows, then
// round_sample_offsets and round_sample_list make the ordered list of them.
constant uint kRoundMaskWords = kRoundBlockRows / 32u;

inline void round_store_mask(threadgroup uint* tg_mask, device uint* mask, device uint* block_count, uint tid) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0u) return;
  uint count = 0u;
  for (uint w = 0u; w < kRoundMaskWords; ++w) {
    mask[w] = tg_mask[w];
    count += popcount(tg_mask[w]);
  }
  *block_count = count;
}

// The rows that BaggingSampleStrategy draws on the host: a linear congruential stream per 1024 rows, one 15-bit draw
// per row. steps[i] advances a stream by i + 1 draws.
kernel void round_sample_bagging(
    device const uint* streams [[buffer(0)]],
    device const uint2* steps [[buffer(1)]],
    device const float* label [[buffer(2)]],
    device uint* mask [[buffer(3)]],
    device uint* block_counts [[buffer(4)]],
    constant MetalRoundSampleParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  threadgroup uint tg_mask[kRoundMaskWords];
  const uint begin = tgid * kRoundBlockRows;
  for (uint at = tid; at < kRoundBlockRows; at += 256u) {
    const uint row = begin + at;
    bool keep = false;
    if (row < p.num_data) {
      const uint stream = row >> 10;
      const bool last = stream == p.last_stream;
      uint x = streams[stream] * (last ? p.last_factor : p.jump_factor) + (last ? p.last_summand : p.jump_summand);
      const uint2 step = steps[row & 1023u];
      x = x * step.x + step.y;
      const bool negative = p.by_label != 0u && !(label[row] > 0.0f);
      keep = ((x >> 16) & 0x7FFFu) < (negative ? p.negative_below : p.positive_below);
    }
    const uint bits = (uint)static_cast<simd_vote::vote_t>(simd_ballot(keep));
    if ((tid & 31u) == 0u) tg_mask[at >> 5] = bits;
  }
  round_store_mask(tg_mask, mask + (ulong)tgid * kRoundMaskWords, &block_counts[tgid], tid);
}

// GOSS as CUDAGOSSSample does it: the top_k-th largest sum of |g * h| comes from three passes over its bits
// (11, 10 and 10 of them), then other_k of the smaller rows are drawn and weighted up.
struct RoundGossState {
  uint key;       // the threshold as far as it is known
  uint target;    // rank of the threshold inside its bin
  uint above;     // rows above the bin
  uint in_bin;
};

constant uint kGossChunkRows = 16384u;

inline uint round_goss_key(device const float2* grad, uint row, constant MetalRoundSampleParams& p) {
  float sum = 0.0f;
  for (uint k = 0u; k < p.num_class; ++k) {
    const float2 v = grad[(ulong)k * p.num_data + row];
    sum += abs(v.x * v.y);
  }
  return (sum > 0.0f) ? as_type<uint>(sum) : 0u;
}

kernel void round_goss_histogram(
    device const float2* grad [[buffer(0)]],
    device uint* keys [[buffer(1)]],
    device const RoundGossState* state [[buffer(2)]],
    device atomic_uint* hist [[buffer(3)]],
    constant MetalRoundSampleParams& p [[buffer(4)]],
    constant uint& pass [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  threadgroup atomic_uint tg_hist[2048];
  const uint bins = (pass == 0u) ? 2048u : 1024u;
  const uint shift = 20u - 10u * pass;
  for (uint b = tid; b < bins; b += 256u) atomic_store_explicit(&tg_hist[b], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint begin = tgid * kGossChunkRows;
  const uint end = min(begin + kGossChunkRows, p.num_data);
  for (uint row = begin + tid; row < end; row += 256u) {
    uint key;
    if (pass == 0u) {
      key = round_goss_key(grad, row, p);
      keys[row] = key;
    } else {
      key = keys[row];
      if ((key >> (shift + 10u)) != (state->key >> (shift + 10u))) continue;
    }
    atomic_fetch_add_explicit(&tg_hist[(key >> shift) & (bins - 1u)], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint b = tid; b < bins; b += 256u) {
    const uint c = atomic_load_explicit(&tg_hist[b], memory_order_relaxed);
    if (c != 0u) atomic_fetch_add_explicit(&hist[b], c, memory_order_relaxed);
  }
}

kernel void round_goss_select(
    device RoundGossState* state [[buffer(0)]],
    device uint* hist [[buffer(1)]],
    constant MetalRoundSampleParams& p [[buffer(2)]],
    constant uint& pass [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]])
{
  if (tid == 0u) {
    const uint shift = 20u - 10u * pass;
    RoundGossState s = (pass == 0u) ? RoundGossState{0u, p.top_k, 0u, 0u} : RoundGossState(*state);
    for (uint b = (pass == 0u) ? 2048u : 1024u; b-- > 0u;) {
      const uint c = hist[b];
      if (c >= s.target) {
        s.key |= b << shift;
        s.in_bin = c;
        break;
      }
      s.target -= c;
      s.above += c;
    }
    *state = s;
  }
  threadgroup_barrier(mem_flags::mem_device);
  for (uint b = tid; b < 2048u; b += 256u) hist[b] = 0u;
}

kernel void round_sample_goss(
    device float2* grad [[buffer(0)]],
    device const uint* keys [[buffer(1)]],
    device const RoundGossState* state [[buffer(2)]],
    device uint* mask [[buffer(3)]],
    device uint* block_counts [[buffer(4)]],
    constant MetalRoundSampleParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  threadgroup uint tg_mask[kRoundMaskWords];
  const uint large = state->above + state->in_bin;
  const uint small = (p.num_data > large) ? p.num_data - large : 0u;
  const bool all = p.other_k >= small;
  const float multiply = (all || p.other_k == 0u) ? 1.0f : (float)small / (float)p.other_k;
  const uint below = (all || p.other_k == 0u) ? 0u : (uint)((float)p.other_k / (float)small * 0x1p32f);
  const uint begin = tgid * kRoundBlockRows;
  for (uint at = tid; at < kRoundBlockRows; at += 256u) {
    const uint row = begin + at;
    bool keep = false;
    if (row < p.num_data) {
      keep = keys[row] >= state->key || all;
      if (!keep && round_dither_hash(round_dither_hash(row ^ p.seed) + p.seed) < below) {
        keep = true;
        for (uint k = 0u; k < p.num_class; ++k) grad[(ulong)k * p.num_data + row] *= multiply;
      }
    }
    const uint bits = (uint)static_cast<simd_vote::vote_t>(simd_ballot(keep));
    if ((tid & 31u) == 0u) tg_mask[at >> 5] = bits;
  }
  round_store_mask(tg_mask, mask + (ulong)tgid * kRoundMaskWords, &block_counts[tgid], tid);
}

// Turns the counts into the places where the blocks' rows start.
kernel void round_sample_offsets(
    device uint* block_counts [[buffer(0)]],
    device uint* bag_count [[buffer(1)]],
    constant MetalRoundSampleParams& p [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]])
{
  if (tid != 0u) return;
  uint sum = 0u;
  for (uint b = 0u; b < p.num_blocks; ++b) {
    const uint c = block_counts[b];
    block_counts[b] = sum;
    sum += c;
  }
  *bag_count = sum;
}

kernel void round_sample_list(
    device const uint* mask [[buffer(0)]],
    device const uint* block_offsets [[buffer(1)]],
    device uint* bag_rows [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  threadgroup uint tg_before[kRoundMaskWords];
  device const uint* words = mask + (ulong)tgid * kRoundMaskWords;
  if (tid == 0u) {
    uint sum = block_offsets[tgid];
    for (uint w = 0u; w < kRoundMaskWords; ++w) {
      tg_before[w] = sum;
      sum += popcount(words[w]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint at = tid; at < kRoundBlockRows; at += 256u) {
    const uint word = words[at >> 5];
    const uint bit = 1u << (at & 31u);
    if ((word & bit) != 0u) bag_rows[tg_before[at >> 5] + popcount(word & (bit - 1u))] = tgid * kRoundBlockRows + at;
  }
}

kernel void round_gradients_softmax(
    device const float2* score [[buffer(0)]],
    device const float* label [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device float2* grad [[buffer(3)]],
    constant MetalRoundParams& p [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
  const uint K = p.num_class;
  const ulong N = p.num_data;
  uint top_k = 0u;
  for (uint k = 1u; k < K; ++k) {
    const float2 v = score[k * N + i];
    const float2 t = score[top_k * N + i];
    if (v.x > t.x || (v.x == t.x && v.y > t.y)) top_k = k;
  }
  // Differences of whole scores: a common offset may leave nothing but the low parts to tell classes apart.
  const float2 top = score[top_k * N + i];
  const auto below_top = [&](uint k) {
    const float2 v = score[k * N + i];
    return dd_sub({v.x, v.y}, {top.x, top.y}).hi;
  };
  float rest = 0.0f;  // all classes but the largest, whose term is exactly 1
  for (uint k = 0u; k < K; ++k) {
    if (k != top_k) rest += exp(below_top(k));
  }
  const float inv = 1.0f / (1.0f + rest);
  const uint y = (uint)label[i];
  const float w = (p.has_weight != 0u) ? weight[i] : 1.0f;
  for (uint k = 0u; k < K; ++k) {
    const float prob = (k == top_k) ? inv : exp(below_top(k)) * inv;
    const float other = (k == top_k) ? rest * inv : 1.0f - prob;
    grad[k * N + i] = float2((k == y) ? -other : prob, p.factor * prob * other) * w;
  }
}

kernel void round_gradient_stats(
    device const float2* grad [[buffer(0)]],
    device MetalRoundBlockStats* blocks [[buffer(1)]],
    constant MetalRoundParams& p [[buffer(2)]],
    device const uint* bag_rows [[buffer(3)]],
    device const uint* bag_count [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  threadgroup RoundSums tg_sums[8];
  RoundSums s = round_sums_zero();
  device const float2* plane = grad + (ulong)p.class_id * p.num_data;
  const uint begin = tgid * kRoundBlockRows;
  const uint end = min(begin + kRoundBlockRows, (p.has_bag != 0u) ? *bag_count : p.num_data);
  for (uint i = begin + tid; i < end; i += 256u) {
    round_add(s, plane[(p.has_bag != 0u) ? bag_rows[i] : i]);
  }
  round_store_block(s, tid, tg_sums, &blocks[tgid]);
}

// Scale of one of the two columns, as MetalTreeLearner::PrepareTreeGradients picks it on the host.
inline float round_scale(float sum_abs, float max_abs, uint n, float budget, thread uint& dither) {
  dither = 0u;
  if (!(sum_abs > 0.0f) || !isfinite(sum_abs)) return 1.0f;
  const float mean = sum_abs / (float)n;
  // 12 significant bits, as ShortScale() on the host
  const float scale = as_type<float>(as_type<uint>(min(budget / sum_abs, 65536.0f / mean)) & 0xFFFFF000u);
  dither = (scale * mean < 256.0f || max_abs > 16.0f * mean) ? 1u : 0u;
  return scale;
}

kernel void round_sum_gradients(
    device const MetalRoundBlockStats* blocks [[buffer(0)]],
    device float* sum_abs [[buffer(1)]],
    constant MetalRoundParams& p [[buffer(2)]])
{
  dd sum = {0.0f, 0.0f};
  for (uint b = 0u; b < p.num_blocks; ++b) sum = dd_add(sum, dd_make(blocks[b].sum_abs_g));
  *sum_abs = sum.hi;
}

kernel void round_begin_tree(
    device const MetalRoundBlockStats* blocks [[buffer(0)]],
    device MetalRoundTreeStats* stats [[buffer(1)]],
    device MetalRoundTreeParams* params [[buffer(2)]],
    device MetalSplitLeafDesc* split_leaves [[buffer(3)]],
    device MetalDevLeafState* leaf_state [[buffer(4)]],
    constant MetalRoundParams& p [[buffer(5)]],
    device const uint* bag_count [[buffer(6)]],
    device MetalHistLeafDesc* hist_leaves [[buffer(7)]],
    uint tid [[thread_position_in_threadgroup]])
{
  threadgroup dd tg_g[256];
  threadgroup dd tg_h[256];
  threadgroup float4 tg_m[256];
  dd sg = {0.0f, 0.0f};
  dd sh = {0.0f, 0.0f};
  float4 m = float4(0.0f);  // sum_abs_g, sum_abs_h, max_abs_g, max_abs_h
  for (uint b = tid; b < p.num_blocks; b += 256u) {
    MetalRoundBlockStats s = blocks[b];
    sg = dd_add(sg, {s.sum_g, s.sum_g_lo});
    sh = dd_add(sh, {s.sum_h, s.sum_h_lo});
    m.xy += float2(s.sum_abs_g, s.sum_abs_h);
    m.zw = max(m.zw, float2(s.max_abs_g, s.max_abs_h));
  }
  tg_g[tid] = sg;
  tg_h[tid] = sh;
  tg_m[tid] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0u) return;
  const uint used = min(p.num_blocks, 256u);
  for (uint i = 1u; i < used; ++i) {
    sg = dd_add(sg, tg_g[i]);
    sh = dd_add(sh, tg_h[i]);
    m.xy += tg_m[i].xy;
    m.zw = max(m.zw, tg_m[i].zw);
  }
  const uint n = (p.has_bag != 0u) ? *bag_count : p.num_data;
  const float budget = (p.has_bag != 0u) ? max(1.0f, (float)(0x7F000000u - n)) : p.sum_budget;
  uint dither_g, dither_h;
  const float scale_g = round_scale(m.x, m.z, n, budget, dither_g);
  float scale_h = round_scale(m.y, m.w, n, budget, dither_h);
  if (p.const_hess != 0u) {
    scale_h = 1.0f;
    dither_h = 0u;
  }
  *stats = {sg.hi, sg.lo, sh.hi, sh.lo, m.x, m.y, m.z, m.w, scale_g, scale_h, dither_g, dither_h, n};
  const dd inv_g = dd_div(dd_make(1.0f), dd_make(scale_g));
  const dd inv_h = dd_div(dd_make(1.0f), dd_make(scale_h));
  params->cfg.inv_scale_g_hi = inv_g.hi;
  params->cfg.inv_scale_g_lo = inv_g.lo;
  params->cfg.inv_scale_h_hi = inv_h.hi;
  params->cfg.inv_scale_h_lo = inv_h.lo;
  params->sp.inv_scale_g_hi = inv_g.hi;
  params->sp.inv_scale_g_lo = inv_g.lo;
  params->sp.inv_scale_h_hi = inv_h.hi;
  params->sp.inv_scale_h_lo = inv_h.lo;
  const dd root_out = dd_leaf_output(sg, sh, params->cfg.lambda_l1, params->cfg.lambda_l2,
                                     params->cfg.max_delta_step, 0.0f, n, {0.0f, 0.0f});
  split_leaves[0].num_data = n;
  hist_leaves[0].count = n;
  leaf_state[0].count = n;
  split_leaves[0].tot_g_hi = sg.hi;
  split_leaves[0].tot_g_lo = sg.lo;
  split_leaves[0].tot_h_hi = sh.hi;
  split_leaves[0].tot_h_lo = sh.lo;
  split_leaves[0].parent_out_hi = root_out.hi;
  split_leaves[0].parent_out_lo = root_out.lo;
  leaf_state[0].sum_g_hi = sg.hi;
  leaf_state[0].sum_g_lo = sg.lo;
  leaf_state[0].sum_h_hi = sh.hi;
  leaf_state[0].sum_h_lo = sh.lo;
  leaf_state[0].parent_out_hi = root_out.hi;
  leaf_state[0].parent_out_lo = root_out.lo;
}

kernel void round_quantize(
    device const float2* grad [[buffer(0)]],
    device int2* gh [[buffer(1)]],
    device const MetalRoundTreeStats* stats [[buffer(2)]],
    device MetalRoundBlockStats* blocks [[buffer(3)]],
    constant MetalRoundParams& p [[buffer(4)]],
    device const uint* bag_rows [[buffer(5)]],
    device int* indices [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  threadgroup float2 tg_sums[8];
  threadgroup uint2 tg_cnts[8];
  const MetalRoundTreeStats st = *stats;
  const float2 scale = float2(st.scale_g, st.scale_h);
  const bool2 dither = bool2(st.dither_g != 0u, st.dither_h != 0u);
  const float2 small = 0.01f * float2(st.max_abs_g, st.max_abs_h);
  device const float2* plane = grad + (ulong)p.class_id * p.num_data;
  const uint begin = tgid * kRoundBlockRows;
  const uint end = min(begin + kRoundBlockRows, (p.has_bag != 0u) ? st.num_rows : p.num_data);
  float2 sums = float2(0.0f);
  uint2 cnts = uint2(0u);
  for (uint i = begin + tid; i < end; i += 256u) {
    const uint row = (p.has_bag != 0u) ? bag_rows[i] : i;
    if (p.has_bag != 0u) indices[i] = (int)row;
    const float2 v = plane[row];
    const float2 x = v * scale;
    int2 q;
    if (any(dither)) {
      const uint u = round_dither_hash(row ^ p.dither_seed);
      const float2 r = float2((float)(u >> 16), (float)(u & 0xFFFFu)) * 0x1p-16f;
      q = int2(select(rint(x), floor(x + r), dither));
      const bool2 is_small = (v != 0.0f) && (abs(v) < small);
      sums += select(float2(0.0f), abs(v), is_small);
      cnts += uint2(is_small);
    } else {
      q = int2(rint(x));
    }
    if (p.const_hess != 0u) q.y = 1;
    gh[i] = q;
  }
  if (!any(dither)) return;
  const float2 ss = simd_sum(sums);
  const uint2 sc = simd_sum(cnts);
  if ((tid & 31u) == 0u) {
    tg_sums[tid >> 5] = ss;
    tg_cnts[tid >> 5] = sc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float2 a = tg_sums[0];
    uint2 c = tg_cnts[0];
    for (uint i = 1u; i < 8u; ++i) {
      a += tg_sums[i];
      c += tg_cnts[i];
    }
    blocks[tgid].small_sum_g = a.x;
    blocks[tgid].small_sum_h = a.y;
    blocks[tgid].small_cnt_g = c.x;
    blocks[tgid].small_cnt_h = c.y;
  }
}

// The finished tree as nodes, for round_add_scores_by_row. Also the output of every leaf, which leaf-wise growth by
// levels has already put there (dev_finish_best_first) because it numbers its leaves differently.
struct MetalRoundNode {
  uint feat;
  uint threshold;
  uint num_bin;
  uint default_bin;
  uint modes;  // missing_mode | default_left << 8 | is_categorical << 9
  int left;    // a node, or ~leaf
  int right;
  uint pad;
};

kernel void round_build_nodes(
    device const MetalDevSplitRecord* splits [[buffer(0)]],
    device const MetalDevLeafState* leaf_state [[buffer(1)]],
    device const MetalDevTreeCtrl* ctrl [[buffer(2)]],
    device const MetalFeatMeta* feat_meta [[buffer(3)]],
    device MetalRoundNode* nodes [[buffer(4)]],
    device float2* leaf_out [[buffer(5)]],
    device int* link [[buffer(6)]],
    constant MetalDevTreeConfig& cfg [[buffer(7)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup ushort tg_parent_leaf[4096];
  threadgroup ushort tg_link[4097];
  threadgroup ushort tg_from[4096];

  if (ctrl->unfinished != 0u) return;  // the host drops this round; the splits are not those of a tree yet
  const uint num_splits = ctrl->num_splits_recorded;
  // Parallelize node initialization and leaf_out copy across the threadgroup.
  for (uint s = tid; s < num_splits; s += tg_size) {
    const MetalDevSplitRecord r = splits[s];
    const MetalFeatMeta fm = feat_meta[r.split_gpu_feat];
    nodes[s] = {r.split_gpu_feat, r.threshold, fm.num_bin, fm.default_bin,
                fm.missing_mode | (r.default_left << 8) | ((fm.is_categorical != 0u ? 1u : 0u) << 9),
                ~(int)r.parent_leaf, ~(int)(s + 1u), 0u};
    if (num_splits <= 4096u) {
      tg_parent_leaf[s] = (ushort)r.parent_leaf;
    }
  }
  if (cfg.best_first_splits == 0u) {
    for (uint l = tid; l <= num_splits; l += tg_size) {
      leaf_out[l] = float2(leaf_state[l].parent_out_hi, leaf_state[l].parent_out_lo);
    }
  }
  if (num_splits <= 1u) return;

  if (num_splits <= 4096u) {
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    // Resolve parent->child edge indices purely in threadgroup SRAM (zero DRAM stalls).
    if (tid == 0u) {
      for (uint s = 0u; s < num_splits; ++s) {
        const uint pl = (uint)tg_parent_leaf[s];
        if (s > 0u) tg_from[s] = tg_link[pl];
        tg_link[pl] = (ushort)(s * 2u);
        tg_link[s + 1u] = (ushort)(s * 2u + 1u);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Each edge (from >> 1, from & 1) is split at most once, so patching is race-free.
    for (uint s = 1u + tid; s < num_splits; s += tg_size) {
      const uint from = (uint)tg_from[s];
      if ((from & 1u) != 0u) nodes[from >> 1].right = (int)s;
      else nodes[from >> 1].left = (int)s;
    }
  } else {
    threadgroup_barrier(mem_flags::mem_device);
    if (tid != 0u) return;
    for (uint s = 0u; s < num_splits; ++s) {
      const uint pl = splits[s].parent_leaf;
      if (s > 0u) {
        const int from = link[pl];
        if ((from & 1) != 0) nodes[from >> 1].right = (int)s;
        else nodes[from >> 1].left = (int)s;
      }
      link[pl] = (int)(s * 2u);
      link[s + 1u] = (int)(s * 2u + 1u);
    }
  }
}

// Adds the outputs of a tree by sending every row through it: more steps than round_add_scores, which goes leaf by
// leaf, but memory is read and written in order.
kernel void round_add_scores_by_row(
    device const float2* score_in [[buffer(0)]],
    device float2* score_out [[buffer(1)]],
    device const uchar* col_bins [[buffer(2)]],
    device const MetalRoundNode* nodes [[buffer(3)]],
    device const float2* leaf_out [[buffer(4)]],
    device const uint* cat_bitsets [[buffer(5)]],
    device const MetalDevTreeCtrl* ctrl [[buffer(6)]],
    constant MetalRoundParams& p [[buffer(7)]],
    constant uint& n_pad [[buffer(8)]],
    uint row [[thread_position_in_grid]])
{
  const float2 v = score_in[(ulong)p.class_id * p.num_data + row];
  dd s = {v.x, v.y};
  if (ctrl->did_any_split != 0u && ctrl->unfinished == 0u) {
    int at = 0;
    // No path is longer than the number of splits; without the bound, damaged links would hang the GPU.
    for (uint step = 0u; at >= 0 && step < ctrl->num_splits_recorded; ++step) {
      const MetalRoundNode node = nodes[at];
      const uint bin = col_bins[(ulong)node.feat * n_pad + row];
      bool left;
      if ((node.modes >> 9) != 0u) {
        left = ((cat_bitsets[(uint)at * 8u + (bin >> 5)] >> (bin & 31u)) & 1u) != 0u;
      } else {
        const uint mode = node.modes & 0xFFu;
        const bool missing = (mode == 0u && bin == node.default_bin) ||
                             ((mode == 1u || mode == 3u) && bin + 1u == node.num_bin);
        left = missing ? ((node.modes >> 8) & 1u) != 0u : bin <= node.threshold;
      }
      at = left ? node.left : node.right;
    }
    const float2 out = (at < 0) ? leaf_out[~at] : float2(0.0f);
    s = dd_add(s, dd_mul({out.x, out.y}, {p.rate_hi, p.rate_lo}));
  }
  score_out[(ulong)p.class_id * p.num_data + row] = float2(s.hi, s.lo);
}

// Cuts the rows of the finished leaves into tiles for round_add_scores.
kernel void round_plan_scores(
    device const MetalDevLeafState* leaf_state [[buffer(0)]],
    device const MetalDevTreeCtrl* ctrl [[buffer(1)]],
    device MetalDevPartTile* tiles [[buffer(2)]],
    device MetalIndirectEntry* indirect [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup uint tg_first[2u * kMaxLevelLeaves];
  threadgroup uint tg_sg[8];
  const uint num_leaves = (ctrl->unfinished != 0u) ? 0u : min(ctrl->num_leaves, 2u * kMaxLevelLeaves);
  for (uint l = tid; l < num_leaves; l += tg_size) {
    tg_first[l] = (leaf_state[l].count + kPartTileSize - 1u) / kPartTileSize;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint total = tg_exclusive_scan(tg_first, num_leaves, tg_sg, tid, tg_size);
  if (tid == 0u) indirect[0] = {total, 1u, 1u, 0u};
  for (uint t = tid; t < total; t += tg_size) {
    const uint l = tg_owner_of(tg_first, num_leaves, t);
    const uint leaf_begin = leaf_state[l].begin;
    const uint begin = leaf_begin + (t - tg_first[l]) * kPartTileSize;
    tiles[t] = {l, begin, min(begin + kPartTileSize, leaf_begin + leaf_state[l].count), 0u, 0u, 0u, 0u, 0u};
  }
}

kernel void round_add_scores(
    device const float2* score_in [[buffer(0)]],
    device float2* score_out [[buffer(1)]],
    device const int* indices_a [[buffer(2)]],
    device const int* indices_b [[buffer(3)]],
    device const MetalDevLeafState* leaf_state [[buffer(4)]],
    device const MetalDevTreeCtrl* ctrl [[buffer(5)]],
    device const MetalDevPartTile* tiles [[buffer(6)]],
    constant MetalRoundParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  const MetalDevPartTile tile = tiles[tgid];
  const MetalDevLeafState st = leaf_state[tile.task_idx];
  const bool split = ctrl->did_any_split != 0u;
  const dd add = split ? dd_mul({st.parent_out_hi, st.parent_out_lo}, {p.rate_hi, p.rate_lo}) : dd{0.0f, 0.0f};
  device const int* indices = (st.buf_parity == 0u) ? indices_a : indices_b;
  const ulong plane = (ulong)p.class_id * p.num_data;
  for (uint i = tile.tile_start + tid; i < tile.tile_end; i += tg_size) {
    const ulong row = plane + (split ? (uint)indices[i] : i);
    const float2 v = score_in[row];
    const dd s = dd_add({v.x, v.y}, add);
    score_out[row] = float2(s.hi, s.lo);
  }
}
)MSL";
}

}  // namespace metal
}  // namespace Falcata

#endif  // FALCATA_SRC_TREELEARNER_METAL_METAL_KERNELS_HPP_
