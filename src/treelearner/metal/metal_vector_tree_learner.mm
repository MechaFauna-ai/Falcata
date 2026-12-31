/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "metal_vector_tree_learner.hpp"

#ifdef USE_METAL

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <Falcata/bin.h>
#include <Falcata/objective_function.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "../../metal/metal_context.hpp"
#include "../serial_vector_leaf.hpp"
#include "metal_leaf_ops.hpp"

namespace Falcata {

namespace {

constexpr const char* kMetalVecLibKey = "falcata_vector_treelearner_v4";
constexpr uint32_t kMaxVecK = 16u;
constexpr uint32_t kVecPartTileSize = 2048u;
constexpr uint32_t kVecSmallPartLimit = 8192u;
constexpr uint32_t kMaxVecHistBlocks = 32u;
constexpr int kMaxVecDeviceLeaves = 256;
constexpr data_size_t kMaxVecI32Rows = 2000000;
constexpr size_t kMaxVecHistBytes = 256ULL * 1024ULL * 1024ULL;

// ============================================================================
// Shared Host/Device ABI Structs (naturally aligned, verified via static_assert)
// ============================================================================

struct MetalVecFeatMeta {
  uint32_t num_bin;
  uint32_t default_bin;
  uint32_t missing_type;    // 0 = None, 1 = Zero, 2 = NaN
  uint32_t is_categorical;  // 0 or 1
  float penalty;
  uint32_t inner_feat;
  uint32_t real_feat;
  uint32_t pad0;
};
static_assert(sizeof(MetalVecFeatMeta) == 32, "MetalVecFeatMeta size mismatch");

struct MetalVecLeafState {
  uint32_t begin;
  uint32_t count;
  uint32_t hist_slot;
  uint32_t depth;
  uint32_t buf_parity;     // 0 = indices_a/gh_a, 1 = indices_b/gh_b
  uint32_t implicit_iota;  // 1 only for unbagged root before first split
  uint32_t pad0;
  uint32_t pad1;
  int64_t sum_h_q;
  int64_t sum_g_q[kMaxVecK];
};
static_assert(sizeof(MetalVecLeafState) == 168, "MetalVecLeafState size mismatch");

struct MetalVecFeatSplit {
  float gain_hi;
  float gain_lo;
  uint32_t valid;
  uint32_t threshold;
  uint32_t default_left;
  uint32_t is_categorical;
  uint32_t is_one_hot;
  uint32_t inner_feat;
  uint32_t gpu_feat;
  uint32_t left_count;
  int64_t left_h_q;
  int64_t left_g_q[kMaxVecK];
  uint32_t cat_bitset[8];
};
static_assert(sizeof(MetalVecFeatSplit) == 208, "MetalVecFeatSplit size mismatch");

struct MetalVecSplitRecord {
  uint32_t parent_leaf;
  uint32_t right_leaf;
  uint32_t split_gpu_feat;
  uint32_t split_inner_feat;
  uint32_t threshold;
  uint32_t default_left;
  uint32_t is_categorical;
  uint32_t is_one_hot;
  uint32_t left_count;
  uint32_t right_count;
  float gain_hi;
  float gain_lo;
  int64_t left_h_q;
  int64_t right_h_q;
  int64_t left_g_q[kMaxVecK];
  int64_t right_g_q[kMaxVecK];
  uint32_t cat_bitset[8];
};
static_assert(sizeof(MetalVecSplitRecord) == 352, "MetalVecSplitRecord size mismatch");

struct MetalVecTreeCtrl {
  uint32_t num_leaves;
  uint32_t max_leaves;
  uint32_t num_splits_recorded;
  uint32_t did_any_split;
  uint32_t early_stopped;
  uint32_t active_small_leaf;
  uint32_t active_large_leaf;
  uint32_t active_parent_slot;
  uint32_t active_small_slot;
  uint32_t active_blocks;
  uint32_t active_num_eval;
  uint32_t eval_leaf_ids[2];
  uint32_t active_do_sub;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(MetalVecTreeCtrl) == 64, "MetalVecTreeCtrl size mismatch");

struct MetalVecPartTask {
  uint32_t leaf_id;
  uint32_t right_id;
  uint32_t split_gpu_feat;
  uint32_t split_inner_feat;
  uint32_t threshold;
  uint32_t default_bin;
  uint32_t missing_type;
  uint32_t num_bin;
  uint32_t default_left;
  uint32_t is_categorical;
  uint32_t is_one_hot;
  uint32_t implicit_iota;
  uint32_t src_parity;
  uint32_t begin;
  uint32_t count;
  uint32_t num_tiles;
  float gain_hi;
  float gain_lo;
  int64_t left_h_q;
  int64_t left_g_q[kMaxVecK];
  uint32_t cat_bitset[8];
};
static_assert(sizeof(MetalVecPartTask) == 240, "MetalVecPartTask size mismatch");

struct MetalVecPartTile {
  uint32_t left_cnt;
  uint32_t right_cnt;
  uint32_t left_out_base;
  uint32_t right_out_base;
};
static_assert(sizeof(MetalVecPartTile) == 16, "MetalVecPartTile size mismatch");

struct MetalVecIndirectArgs {
  uint32_t tg_x;
  uint32_t tg_y;
  uint32_t tg_z;
  uint32_t pad;
};
static_assert(sizeof(MetalVecIndirectArgs) == 16, "MetalVecIndirectArgs size mismatch");

struct MetalVecConfig {
  uint32_t K;
  uint32_t P;  // K + 1
  uint32_t N_pad;
  uint32_t num_active;
  uint32_t num_active_num;
  uint32_t num_active_cat;
  uint32_t max_depth;
  uint32_t min_data_in_leaf;
  uint32_t max_cat_to_onehot;
  uint32_t max_cat_threshold;
  uint32_t min_data_per_group;
  uint32_t max_hist_blocks;
  float inv_scale_h_hi;
  float inv_scale_h_lo;
  float lambda_l2;
  float cat_l2;
  float cat_smooth;
  float min_sum_hessian;
  float min_gain_to_split;
  float pad0;
  float inv_scale_g_hi[kMaxVecK];
  float inv_scale_g_lo[kMaxVecK];
};
static_assert(sizeof(MetalVecConfig) == 208, "MetalVecConfig size mismatch");

inline void DoubleToDD(double x, float* hi, float* lo) {
  float h = static_cast<float>(x);
  float l = static_cast<float>(x - static_cast<double>(h));
  *hi = h;
  *lo = l;
}

inline void EnsureSharedBuffer(id<MTLDevice> dev, __strong id<MTLBuffer>& buf, size_t bytes) {
  size_t need = std::max<size_t>(bytes, 64);
  if (buf == nil || buf.length < need) {
    buf = [dev newBufferWithLength:need options:MTLResourceStorageModeShared];
    if (buf == nil) {
      Log::Fatal("MetalVectorTreeLearner: failed to allocate %zu bytes shared MTLBuffer.", need);
    }
  }
}

inline void EnsurePrivateBuffer(id<MTLDevice> dev, __strong id<MTLBuffer>& buf, size_t bytes) {
  size_t need = std::max<size_t>(bytes, 64);
  if (buf == nil || buf.length < need) {
    buf = [dev newBufferWithLength:need options:MTLResourceStorageModePrivate];
    if (buf == nil) {
      Log::Fatal("MetalVectorTreeLearner: failed to allocate %zu bytes private MTLBuffer.", need);
    }
  }
}

template <typename VAL_T, bool IS_4BIT>
void DecodeDenseColumn(const void* raw_ptr, data_size_t num_data, uint32_t min_bin,
                       uint32_t max_bin, uint32_t most_freq_bin, uint8_t* dst) {
  const VAL_T* ptr = reinterpret_cast<const VAL_T*>(raw_ptr);
  const uint32_t offset = (most_freq_bin == 0) ? 1u : 0u;
  for (data_size_t i = 0; i < num_data; ++i) {
    uint32_t raw;
    if constexpr (IS_4BIT) {
      raw = (static_cast<uint32_t>(ptr[i >> 1]) >> ((i & 1) << 2)) & 0xFu;
    } else {
      raw = static_cast<uint32_t>(ptr[i]);
    }
    if (raw >= min_bin && raw <= max_bin) {
      dst[i] = static_cast<uint8_t>(raw - min_bin + offset);
    } else {
      dst[i] = static_cast<uint8_t>(most_freq_bin);
    }
  }
}

void ExtractSingleFeatureU8(const Dataset* ds, int inner_feat, data_size_t num_data, uint8_t* dst) {
  uint8_t bit_type = 0;
  uint32_t min_bin = 0, max_bin = 0, most_freq_bin = 0;
  const void* ptr = ds->GetDenseFeatureData(inner_feat, &bit_type, &min_bin, &max_bin, &most_freq_bin);
  if (ptr != nullptr) {
    if (bit_type == 4) {
      DecodeDenseColumn<uint8_t, true>(ptr, num_data, min_bin, max_bin, most_freq_bin, dst);
      return;
    } else if (bit_type == 8) {
      DecodeDenseColumn<uint8_t, false>(ptr, num_data, min_bin, max_bin, most_freq_bin, dst);
      return;
    } else if (bit_type == 16) {
      DecodeDenseColumn<uint16_t, false>(ptr, num_data, min_bin, max_bin, most_freq_bin, dst);
      return;
    } else if (bit_type == 32) {
      DecodeDenseColumn<uint32_t, false>(ptr, num_data, min_bin, max_bin, most_freq_bin, dst);
      return;
    }
  }
  std::unique_ptr<BinIterator> iter(ds->FeatureIterator(inner_feat));
  iter->Reset(0);
  for (data_size_t i = 0; i < num_data; ++i) {
    dst[i] = static_cast<uint8_t>(iter->Get(i));
  }
}

// ============================================================================
// Metal Shading Language (MSL) Kernels for Vector-Leaf Tree Learning
// ============================================================================

const char* const kMetalVecTreeShaders = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint kMaxVecK = 16u;
constant uint kVecPartTileSize = 2048u;
constant uint kVecSmallPartLimit = 8192u;
constant float kEps = 1e-35f;

// Indirect dispatch slot assignments (9 slots):
//   0: part_count     (num_tiles if large leaf, else 0)
//   1: part_scan      (1 if large leaf, else 0)
//   2: part_scatter   (num_tiles if large leaf & non-empty, else 0)
//   3: hist_build     (num_active * B)
//   4: hist_reduce    (num_active if B > 1 and cat path, else 0)
//   5: hist_sub       (num_active if do_sub and cat path, else 0)
//   6: split_num      (num_active_num * n_eval in cat path, OR num_active_num in fused num-only path)
//   7: split_cat      (num_active_cat * n_eval)

struct MetalVecFeatMeta {
  uint num_bin;
  uint default_bin;
  uint missing_type;
  uint is_categorical;
  float penalty;
  uint inner_feat;
  uint real_feat;
  uint pad0;
};

struct MetalVecLeafState {
  uint begin;
  uint count;
  uint hist_slot;
  uint depth;
  uint buf_parity;
  uint implicit_iota;
  uint pad0;
  uint pad1;
  long sum_h_q;
  long sum_g_q[16];
};

struct MetalVecFeatSplit {
  float gain_hi;
  float gain_lo;
  uint valid;
  uint threshold;
  uint default_left;
  uint is_categorical;
  uint is_one_hot;
  uint inner_feat;
  uint gpu_feat;
  uint left_count;
  long left_h_q;
  long left_g_q[16];
  uint cat_bitset[8];
};

struct MetalVecSplitRecord {
  uint parent_leaf;
  uint right_leaf;
  uint split_gpu_feat;
  uint split_inner_feat;
  uint threshold;
  uint default_left;
  uint is_categorical;
  uint is_one_hot;
  uint left_count;
  uint right_count;
  float gain_hi;
  float gain_lo;
  long left_h_q;
  long right_h_q;
  long left_g_q[16];
  long right_g_q[16];
  uint cat_bitset[8];
};

struct MetalVecTreeCtrl {
  uint num_leaves;
  uint max_leaves;
  uint num_splits_recorded;
  uint did_any_split;
  uint early_stopped;
  uint active_small_leaf;
  uint active_large_leaf;
  uint active_parent_slot;
  uint active_small_slot;
  uint active_blocks;
  uint active_num_eval;
  uint eval_leaf_ids[2];
  uint active_do_sub;
  uint pad1;
  uint pad2;
};

struct MetalVecPartTask {
  uint leaf_id;
  uint right_id;
  uint split_gpu_feat;
  uint split_inner_feat;
  uint threshold;
  uint default_bin;
  uint missing_type;
  uint num_bin;
  uint default_left;
  uint is_categorical;
  uint is_one_hot;
  uint implicit_iota;
  uint src_parity;
  uint begin;
  uint count;
  uint num_tiles;
  float gain_hi;
  float gain_lo;
  long left_h_q;
  long left_g_q[16];
  uint cat_bitset[8];
};

struct MetalVecPartTile {
  uint left_cnt;
  uint right_cnt;
  uint left_out_base;
  uint right_out_base;
};

struct MetalVecIndirectArgs {
  uint tg_x;
  uint tg_y;
  uint tg_z;
  uint pad;
};

struct MetalVecConfig {
  uint K;
  uint P;
  uint N_pad;
  uint num_active;
  uint num_active_num;
  uint num_active_cat;
  uint max_depth;
  uint min_data_in_leaf;
  uint max_cat_to_onehot;
  uint max_cat_threshold;
  uint min_data_per_group;
  uint max_hist_blocks;
  float inv_scale_h_hi;
  float inv_scale_h_lo;
  float lambda_l2;
  float cat_l2;
  float cat_smooth;
  float min_sum_hessian;
  float min_gain_to_split;
  float pad0;
  float inv_scale_g_hi[16];
  float inv_scale_g_lo[16];
};

// ---------------- Double-double (float2) arithmetic helpers ----------------

inline float2 dd_quick_two_sum(float a, float b) {
  float s = a + b;
  float e = b - (s - a);
  return float2(s, e);
}

inline float2 dd_add(float2 a, float2 b) {
  float s = a.x + b.x;
  float v = s - a.x;
  float e = (a.x - (s - v)) + (b.x - v);
  float c = e + a.y + b.y;
  float hi = s + c;
  float lo = c - (hi - s);
  return float2(hi, lo);
}

inline float2 dd_sub(float2 a, float2 b) {
  return dd_add(a, float2(-b.x, -b.y));
}

inline float2 dd_two_prod(float a, float b) {
  float p = a * b;
  float e = fma(a, b, -p);
  return float2(p, e);
}

inline float2 dd_mul(float2 a, float2 b) {
  float2 p = dd_two_prod(a.x, b.x);
  p.y += a.x * b.y + a.y * b.x;
  return dd_quick_two_sum(p.x, p.y);
}

inline float2 dd_sqr(float2 a) {
  float2 p = dd_two_prod(a.x, a.x);
  p.y += 2.0f * a.x * a.y;
  return dd_quick_two_sum(p.x, p.y);
}

inline float2 dd_inv(float2 b) {
  float q1 = 1.0f / b.x;
  float2 r = dd_sub(float2(1.0f, 0.0f), dd_mul(b, float2(q1, 0.0f)));
  float q2 = r.x / b.x;
  return dd_quick_two_sum(q1, q2);
}

inline float2 dd_from_i64(long x) {
  long hi_i = x >> 22;
  long lo_i = x - (hi_i << 22);
  float2 hi_d = float2((float)hi_i * 4194304.0f, 0.0f);
  float2 lo_d = float2((float)lo_i, 0.0f);
  return dd_add(hi_d, lo_d);
}

inline float dd_val(float2 a) {
  return a.x + a.y;
}

inline bool dd_gt(float2 a, float2 b) {
  return (a.x > b.x) || (a.x == b.x && a.y > b.y);
}

inline int round_int_nonneg(float x) {
  return (int)(x + 0.5f);
}

inline int round_dd_nonneg(float2 x) {
  if (x.x <= 0.0f && (x.x + x.y) <= 0.0f) return 0;
  long hi_i = (long)x.x;
  float rem = (x.x - (float)hi_i) + x.y;
  long r = hi_i + (long)floor(rem + 0.5f);
  return (r > 0L) ? (int)r : 0;
}

inline bool split_is_better(float2 ga, uint fa, uint ta, float2 gb, uint fb, uint tb) {
  if (ga.x != gb.x || ga.y != gb.y) {
    return dd_gt(ga, gb);
  }
  if (fa != fb) {
    return fa < fb;
  }
  return ta < tb;
}

// Helper: commit a non-empty split (bl -> bl, rl) and schedule child hist/split indirect slots.
inline void commit_split_and_schedule(
    device MetalVecTreeCtrl* ctrl,
    device MetalVecLeafState* leaf_states,
    device MetalVecFeatSplit* leaf_best,
    device MetalVecSplitRecord* records,
    device MetalVecIndirectArgs* indirect,
    constant MetalVecConfig& cfg,
    uint bl,
    uint rl,
    uint split_gpu_feat,
    uint split_inner_feat,
    uint threshold,
    uint default_left,
    uint is_categorical,
    uint is_one_hot,
    float gain_hi,
    float gain_lo,
    long left_h_q,
    thread const long* left_g_q,
    thread const uint* cat_bitset,
    uint actual_lc,
    uint actual_rc)
{
  const MetalVecLeafState parent = leaf_states[bl];
  const uint dst_parity = 1u - parent.buf_parity;
  const uint new_depth = parent.depth + 1u;

  const uint rec_idx = ctrl->num_splits_recorded;
  ctrl->num_splits_recorded = rec_idx + 1u;
  ctrl->did_any_split = 1u;

  records[rec_idx].parent_leaf = bl;
  records[rec_idx].right_leaf = rl;
  records[rec_idx].split_gpu_feat = split_gpu_feat;
  records[rec_idx].split_inner_feat = split_inner_feat;
  records[rec_idx].threshold = threshold;
  records[rec_idx].default_left = default_left;
  records[rec_idx].is_categorical = is_categorical;
  records[rec_idx].is_one_hot = is_one_hot;
  records[rec_idx].left_count = actual_lc;
  records[rec_idx].right_count = actual_rc;
  records[rec_idx].gain_hi = gain_hi;
  records[rec_idx].gain_lo = gain_lo;
  records[rec_idx].left_h_q = left_h_q;
  records[rec_idx].right_h_q = parent.sum_h_q - left_h_q;
  for (uint k = 0u; k < cfg.K; ++k) {
    records[rec_idx].left_g_q[k] = left_g_q[k];
    records[rec_idx].right_g_q[k] = parent.sum_g_q[k] - left_g_q[k];
  }
  for (uint w = 0u; w < 8u; ++w) {
    records[rec_idx].cat_bitset[w] = cat_bitset[w];
  }

  const bool left_is_smaller = (actual_lc < actual_rc);
  const uint parent_slot = parent.hist_slot;
  const uint new_slot = rl;

  leaf_states[bl].begin = parent.begin;
  leaf_states[bl].count = actual_lc;
  leaf_states[bl].hist_slot = left_is_smaller ? new_slot : parent_slot;
  leaf_states[bl].depth = new_depth;
  leaf_states[bl].buf_parity = dst_parity;
  leaf_states[bl].implicit_iota = 0u;
  leaf_states[bl].sum_h_q = left_h_q;
  for (uint k = 0u; k < cfg.K; ++k) {
    leaf_states[bl].sum_g_q[k] = left_g_q[k];
  }

  leaf_states[rl].begin = parent.begin + actual_lc;
  leaf_states[rl].count = actual_rc;
  leaf_states[rl].hist_slot = left_is_smaller ? parent_slot : new_slot;
  leaf_states[rl].depth = new_depth;
  leaf_states[rl].buf_parity = dst_parity;
  leaf_states[rl].implicit_iota = 0u;
  leaf_states[rl].sum_h_q = parent.sum_h_q - left_h_q;
  for (uint k = 0u; k < cfg.K; ++k) {
    leaf_states[rl].sum_g_q[k] = parent.sum_g_q[k] - left_g_q[k];
  }

  leaf_best[bl].valid = 0u;
  leaf_best[bl].gain_hi = -1e38f;
  leaf_best[bl].gain_lo = 0.0f;
  leaf_best[rl].valid = 0u;
  leaf_best[rl].gain_hi = -1e38f;
  leaf_best[rl].gain_lo = 0.0f;

  ctrl->num_leaves = rl + 1u;
  ctrl->active_num_eval = 0u;
  ctrl->active_do_sub = 0u;

  if (ctrl->num_leaves >= ctrl->max_leaves) {
    return;
  }

  const uint small_leaf = left_is_smaller ? bl : rl;
  const uint large_leaf = left_is_smaller ? rl : bl;
  const uint small_cnt = left_is_smaller ? actual_lc : actual_rc;
  const uint large_cnt = left_is_smaller ? actual_rc : actual_lc;

  const bool depth_ok = (cfg.max_depth == 0u || new_depth < cfg.max_depth);
  const bool eval_small = depth_ok && (small_cnt >= 2u * cfg.min_data_in_leaf);
  const bool eval_large = depth_ok && (large_cnt >= 2u * cfg.min_data_in_leaf);

  if (!eval_small && !eval_large) {
    return;
  }

  const uint B = min(cfg.max_hist_blocks, max(1u, small_cnt / 4096u));
  ctrl->active_small_leaf = small_leaf;
  ctrl->active_large_leaf = large_leaf;
  ctrl->active_parent_slot = parent_slot;
  ctrl->active_small_slot = new_slot;
  ctrl->active_blocks = B;
  ctrl->active_do_sub = eval_large ? 1u : 0u;

  uint n_eval = 0u;
  if (eval_small) {
    ctrl->eval_leaf_ids[n_eval++] = small_leaf;
  }
  if (eval_large) {
    ctrl->eval_leaf_ids[n_eval++] = large_leaf;
  }
  ctrl->active_num_eval = n_eval;

  indirect[3].tg_x = cfg.num_active * B;
  if (cfg.num_active_cat == 0u) {
    // Pure numerical fused path: vec_reduce_sub_and_split_num handles reduce + sub + split for both children!
    indirect[4].tg_x = 0u;
    indirect[5].tg_x = 0u;
    indirect[6].tg_x = cfg.num_active_num;
    indirect[7].tg_x = 0u;
  } else {
    indirect[4].tg_x = (B > 1u) ? cfg.num_active : 0u;
    indirect[5].tg_x = eval_large ? cfg.num_active : 0u;
    indirect[6].tg_x = n_eval * cfg.num_active_num;
    indirect[7].tg_x = n_eval * cfg.num_active_cat;
  }
}

// Helper: evaluate numerical split for 1 (leaf, feature) using 256-thread SIMD prefix scan.
inline void eval_num_feature_for_leaf(
    device const int* hist_buf,
    ulong hist_off,
    uint out_idx,
    uint gpu_f,
    MetalVecFeatMeta meta,
    MetalVecLeafState lst,
    device MetalVecFeatSplit* feat_splits,
    constant MetalVecConfig& cfg,
    threadgroup int* tg_prefix_g,
    threadgroup int* tg_sg_sums,
    threadgroup int* tg_prefix_c,
    threadgroup int* tg_prefix_h,
    threadgroup float2* tg_best_g,
    threadgroup uint* tg_best_prio,
    threadgroup uint* tg_best_tid,
    threadgroup uint* tg_best_valid,
    uint tid)
{
  const uint num_bin = meta.num_bin;
  const uint K = cfg.K;
  const uint P = cfg.P;

  if (num_bin <= 1u || lst.count < 2u * cfg.min_data_in_leaf) {
    if (tid == 0u) {
      feat_splits[out_idx].valid = 0u;
      feat_splits[out_idx].gain_hi = -1e38f;
      feat_splits[out_idx].gain_lo = 0.0f;
      feat_splits[out_idx].inner_feat = meta.inner_feat;
      feat_splits[out_idx].gpu_feat = gpu_f;
    }
    return;
  }

  const float2 inv_sh = float2(cfg.inv_scale_h_hi, cfg.inv_scale_h_lo);
  const float2 parent_h_raw = dd_mul(dd_from_i64(lst.sum_h_q), inv_sh);
  const float2 sum_hessians = dd_add(parent_h_raw, float2(2.0f * kEps, 0.0f));
  const float2 cnt_factor_q_dd = (lst.sum_h_q > 0L)
      ? dd_mul(dd_from_i64((long)lst.count), dd_inv(dd_from_i64(lst.sum_h_q)))
      : float2(0.0f, 0.0f);
  (void)tg_prefix_c;
  const float2 l2_dd = float2(cfg.lambda_l2, 0.0f);
  const float2 inv_parent_denom = dd_inv(dd_add(sum_hessians, l2_dd));

  float2 parent_g[16];
  float2 parent_gain = float2(0.0f, 0.0f);
  for (uint k = 0u; k < K; ++k) {
    const float2 inv_sg = float2(cfg.inv_scale_g_hi[k], cfg.inv_scale_g_lo[k]);
    parent_g[k] = dd_mul(dd_from_i64(lst.sum_g_q[k]), inv_sg);
    parent_gain = dd_add(parent_gain, dd_mul(dd_sqr(parent_g[k]), inv_parent_denom));
  }
  const float2 min_gain_shift = dd_add(parent_gain, float2(cfg.min_gain_to_split, 0.0f));

  const bool skip_def = (meta.missing_type == 1u);
  const bool is_nan_mode = (meta.missing_type == 2u);
  const uint def_bin = meta.default_bin;
  const uint sg = tid >> 5;
  const uint lane = tid & 31u;
  const bool in_range = (tid < num_bin) && !(skip_def && tid == def_bin);

  int h_val = in_range ? hist_buf[hist_off + tid * P + 0u] : 0;

  {
    int p = simd_prefix_inclusive_sum(h_val);
    if (lane == 31u) tg_sg_sums[sg] = p;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 8u) {
      int s = tg_sg_sums[lane];
      tg_sg_sums[lane] = simd_prefix_exclusive_sum(s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg_prefix_h[tid] = p + tg_sg_sums[sg];
  }
  for (uint k = 0u; k < K; ++k) {
    int g_val = in_range ? hist_buf[hist_off + tid * P + (1u + k)] : 0;
    int p = simd_prefix_inclusive_sum(g_val);
    if (lane == 31u) tg_sg_sums[sg] = p;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 8u) {
      int s = tg_sg_sums[lane];
      tg_sg_sums[lane] = simd_prefix_exclusive_sum(s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg_prefix_g[k * 256u + tid] = p + tg_sg_sums[sg];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float2 my_gain = min_gain_shift;
  uint my_valid = 0u;
  uint my_prio = 0xFFFFFFFFu;
  uint my_thr = 0u;
  uint my_def_left = 1u;
  uint my_lc = 0u;
  long my_lh_q = 0;

  const uint b_start = num_bin - 1u - (is_nan_mode ? 1u : 0u);
  const int rev_tot_h = (b_start < num_bin) ? tg_prefix_h[b_start] : 0;

  // Pass 0: run_reverse (default_left = true)
  if (tid >= 1u && tid <= b_start && !(skip_def && tid == def_bin)) {
    const int rh_q = rev_tot_h - tg_prefix_h[tid - 1u];
    const int rc = round_dd_nonneg(dd_mul(dd_from_i64((long)rh_q), cnt_factor_q_dd));
    const int lc = (int)lst.count - rc;
    const float2 sum_rh = dd_add(dd_mul(dd_from_i64((long)rh_q), inv_sh), float2(kEps, 0.0f));
    const float2 sum_lh = dd_sub(sum_hessians, sum_rh);
    if (rc >= (int)cfg.min_data_in_leaf && lc >= (int)cfg.min_data_in_leaf &&
        dd_val(sum_rh) >= cfg.min_sum_hessian && dd_val(sum_lh) >= cfg.min_sum_hessian) {
      const float2 inv_ld = dd_inv(dd_add(sum_lh, l2_dd));
      const float2 inv_rd = dd_inv(dd_add(sum_rh, l2_dd));
      float2 cg = float2(0.0f, 0.0f);
      for (uint k = 0u; k < K; ++k) {
        const long rg_q = (long)(tg_prefix_g[k * 256u + b_start] - tg_prefix_g[k * 256u + (tid - 1u)]);
        const float2 inv_sg = float2(cfg.inv_scale_g_hi[k], cfg.inv_scale_g_lo[k]);
        const float2 rg = dd_mul(dd_from_i64(rg_q), inv_sg);
        const float2 gl = dd_sub(parent_g[k], rg);
        cg = dd_add(cg, dd_add(dd_mul(dd_sqr(gl), inv_ld), dd_mul(dd_sqr(rg), inv_rd)));
      }
      if (dd_gt(cg, my_gain)) {
        my_gain = cg;
        my_valid = 1u;
        my_prio = b_start - tid;
        my_thr = tid - 1u;
        my_def_left = 1u;
        my_lc = (uint)lc;
        my_lh_q = lst.sum_h_q - (long)rh_q;
      }
    }
  }

  // Pass 1: run_forward (default_left = false)
  if ((skip_def || is_nan_mode) && tid <= num_bin - 2u && !(skip_def && tid == def_bin)) {
    const int lh_q = tg_prefix_h[tid];
    const int lc = round_dd_nonneg(dd_mul(dd_from_i64((long)lh_q), cnt_factor_q_dd));
    const int rc = (int)lst.count - lc;
    const float2 sum_lh = dd_add(dd_mul(dd_from_i64((long)lh_q), inv_sh), float2(kEps, 0.0f));
    const float2 sum_rh = dd_sub(sum_hessians, sum_lh);
    if (lc >= (int)cfg.min_data_in_leaf && rc >= (int)cfg.min_data_in_leaf &&
        dd_val(sum_lh) >= cfg.min_sum_hessian && dd_val(sum_rh) >= cfg.min_sum_hessian) {
      const float2 inv_ld = dd_inv(dd_add(sum_lh, l2_dd));
      const float2 inv_rd = dd_inv(dd_add(sum_rh, l2_dd));
      float2 cg = float2(0.0f, 0.0f);
      for (uint k = 0u; k < K; ++k) {
        const long lg_q = (long)tg_prefix_g[k * 256u + tid];
        const float2 inv_sg = float2(cfg.inv_scale_g_hi[k], cfg.inv_scale_g_lo[k]);
        const float2 lg = dd_mul(dd_from_i64(lg_q), inv_sg);
        const float2 gr = dd_sub(parent_g[k], lg);
        cg = dd_add(cg, dd_add(dd_mul(dd_sqr(lg), inv_ld), dd_mul(dd_sqr(gr), inv_rd)));
      }
      const uint prio = 512u + tid;
      if (dd_gt(cg, my_gain) || (my_valid != 0u && cg.x == my_gain.x && cg.y == my_gain.y && prio < my_prio)) {
        my_gain = cg;
        my_valid = 1u;
        my_prio = prio;
        my_thr = tid;
        my_def_left = 0u;
        my_lc = (uint)lc;
        my_lh_q = (long)lh_q;
      }
    }
  }

  tg_best_g[tid] = my_gain;
  tg_best_prio[tid] = my_prio;
  tg_best_tid[tid] = tid;
  tg_best_valid[tid] = my_valid;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint stride = 128u; stride > 0u; stride >>= 1) {
    if (tid < stride) {
      const uint va = tg_best_valid[tid];
      const uint vb = tg_best_valid[tid + stride];
      bool take_b = false;
      if (vb != 0u) {
        if (va == 0u) {
          take_b = true;
        } else {
          float2 ga = tg_best_g[tid];
          float2 gb = tg_best_g[tid + stride];
          if (dd_gt(gb, ga) || (gb.x == ga.x && gb.y == ga.y && tg_best_prio[tid + stride] < tg_best_prio[tid])) {
            take_b = true;
          }
        }
      }
      if (take_b) {
        tg_best_g[tid] = tg_best_g[tid + stride];
        tg_best_prio[tid] = tg_best_prio[tid + stride];
        tg_best_tid[tid] = tg_best_tid[tid + stride];
        tg_best_valid[tid] = 1u;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint winner_valid = tg_best_valid[0];
  const uint winner_tid = tg_best_tid[0];

  if (winner_valid == 0u) {
    if (tid == 0u) {
      feat_splits[out_idx].valid = 0u;
      feat_splits[out_idx].gain_hi = -1e38f;
      feat_splits[out_idx].gain_lo = 0.0f;
      feat_splits[out_idx].inner_feat = meta.inner_feat;
      feat_splits[out_idx].gpu_feat = gpu_f;
    }
    return;
  }

  if (tid == winner_tid) {
    const float2 net_gain = dd_mul(dd_sub(my_gain, min_gain_shift), float2(meta.penalty, 0.0f));
    feat_splits[out_idx].gain_hi = net_gain.x;
    feat_splits[out_idx].gain_lo = net_gain.y;
    feat_splits[out_idx].valid = (dd_val(net_gain) > 0.0f) ? 1u : 0u;
    feat_splits[out_idx].threshold = my_thr;
    feat_splits[out_idx].default_left = my_def_left;
    feat_splits[out_idx].is_categorical = 0u;
    feat_splits[out_idx].is_one_hot = 0u;
    feat_splits[out_idx].inner_feat = meta.inner_feat;
    feat_splits[out_idx].gpu_feat = gpu_f;
    feat_splits[out_idx].left_count = my_lc;
    feat_splits[out_idx].left_h_q = my_lh_q;
    for (uint k = 0u; k < K; ++k) {
      long lg_q = 0;
      if (my_def_left != 0u) {
        const long rg_q = (long)(tg_prefix_g[k * 256u + b_start] - tg_prefix_g[k * 256u + (tid - 1u)]);
        lg_q = lst.sum_g_q[k] - rg_q;
      } else {
        lg_q = (long)tg_prefix_g[k * 256u + tid];
      }
      feat_splits[out_idx].left_g_q[k] = lg_q;
    }
    for (uint w = 0u; w < 8u; ++w) {
      feat_splits[out_idx].cat_bitset[w] = 0u;
    }
  }
}

// ============================================================================
// 1. MULTI-TARGET HISTOGRAM BUILD (dynamic TG memory = 256 * P * sizeof(int))
// ============================================================================
kernel void vec_hist_build(
    device const uchar* col_bins [[buffer(0)]],
    device const int* indices_a [[buffer(1)]],
    device const int* indices_b [[buffer(2)]],
    device const int* gh_a [[buffer(3)]],
    device const int* gh_b [[buffer(4)]],
    device const uint* active_feats [[buffer(5)]],
    device const MetalVecFeatMeta* feat_meta [[buffer(6)]],
    device const MetalVecLeafState* leaf_states [[buffer(7)]],
    device const MetalVecTreeCtrl* ctrl [[buffer(8)]],
    device int* hist_buf [[buffer(9)]],
    device int* partial_buf [[buffer(10)]],
    constant MetalVecConfig& cfg [[buffer(11)]],
    threadgroup atomic_int* tg_hist [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  const uint B = ctrl->active_blocks;
  if (B == 0u) return;
  const uint act_idx = tgid / B;
  const uint blk = tgid % B;
  if (act_idx >= cfg.num_active) return;

  const uint leaf_id = ctrl->active_small_leaf;
  const MetalVecLeafState lst = leaf_states[leaf_id];
  const uint gpu_f = active_feats[act_idx];
  const uint num_bin = feat_meta[gpu_f].num_bin;
  const uint P = cfg.P;
  const uint n_elems = num_bin * P;

  for (uint i = tid; i < n_elems; i += tg_size) {
    atomic_store_explicit(&tg_hist[i], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint count = lst.count;
  const uint begin = lst.begin;
  const uint start_i = (uint)(((ulong)blk * (ulong)count) / (ulong)B);
  const uint end_i = (uint)(((ulong)(blk + 1u) * (ulong)count) / (ulong)B);

  device const uchar* col = col_bins + (ulong)gpu_f * (ulong)cfg.N_pad;
  device const int* idx_buf = (lst.buf_parity == 0u) ? indices_a : indices_b;
  device const int* gh_buf = (lst.buf_parity == 0u) ? gh_a : gh_b;
  const bool iota = (lst.implicit_iota != 0u);

  for (uint i = start_i + tid; i < end_i; i += tg_size) {
    const uint pos = begin + i;
    const uint row = iota ? pos : (uint)idx_buf[pos];
    const uint b = (uint)col[row];
    const uint hbase = b * P;
    device const int* ghp = gh_buf + (ulong)pos * (ulong)P;
    for (uint c = 0u; c < P; ++c) {
      atomic_fetch_add_explicit(&tg_hist[hbase + c], ghp[c], memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (B == 1u) {
    const ulong dst_off = ((ulong)ctrl->active_small_slot * (ulong)cfg.num_active + (ulong)act_idx) * 256ul * (ulong)P;
    for (uint i = tid; i < n_elems; i += tg_size) {
      hist_buf[dst_off + i] = atomic_load_explicit(&tg_hist[i], memory_order_relaxed);
    }
  } else {
    const ulong dst_off = ((ulong)act_idx * (ulong)cfg.max_hist_blocks + (ulong)blk) * 256ul * (ulong)P;
    for (uint i = tid; i < n_elems; i += tg_size) {
      partial_buf[dst_off + i] = atomic_load_explicit(&tg_hist[i], memory_order_relaxed);
    }
  }
}

// ============================================================================
// 2. PARTIAL HISTOGRAM REDUCTION (used when categoricals are present)
// ============================================================================
kernel void vec_hist_reduce(
    device const uint* active_feats [[buffer(0)]],
    device const MetalVecFeatMeta* feat_meta [[buffer(1)]],
    device const MetalVecTreeCtrl* ctrl [[buffer(2)]],
    device const int* partial_buf [[buffer(3)]],
    device int* hist_buf [[buffer(4)]],
    constant MetalVecConfig& cfg [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  const uint act_idx = tgid;
  const uint B = ctrl->active_blocks;
  if (act_idx >= cfg.num_active || B <= 1u) return;

  const uint gpu_f = active_feats[act_idx];
  const uint num_bin = feat_meta[gpu_f].num_bin;
  const uint P = cfg.P;
  const uint n_elems = num_bin * P;
  const ulong feat_stride = 256ul * (ulong)P;
  const ulong dst_off = ((ulong)ctrl->active_small_slot * (ulong)cfg.num_active + (ulong)act_idx) * feat_stride;
  const ulong part_base = (ulong)act_idx * (ulong)cfg.max_hist_blocks * feat_stride;

  for (uint i = tid; i < n_elems; i += tg_size) {
    int sum = 0;
    for (uint blk = 0u; blk < B; ++blk) {
      sum += partial_buf[part_base + (ulong)blk * feat_stride + i];
    }
    hist_buf[dst_off + i] = sum;
  }
}

// ============================================================================
// 3. IN-PLACE SIBLING HISTOGRAM SUBTRACTION (used when categoricals are present)
// ============================================================================
kernel void vec_hist_sub(
    device const uint* active_feats [[buffer(0)]],
    device const MetalVecFeatMeta* feat_meta [[buffer(1)]],
    device const MetalVecTreeCtrl* ctrl [[buffer(2)]],
    device int* hist_buf [[buffer(3)]],
    constant MetalVecConfig& cfg [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  const uint act_idx = tgid;
  if (act_idx >= cfg.num_active) return;

  const uint gpu_f = active_feats[act_idx];
  const uint num_bin = feat_meta[gpu_f].num_bin;
  const uint P = cfg.P;
  const uint n_elems = num_bin * P;
  const ulong feat_stride = 256ul * (ulong)P;
  const ulong parent_off = ((ulong)ctrl->active_parent_slot * (ulong)cfg.num_active + (ulong)act_idx) * feat_stride;
  const ulong small_off = ((ulong)ctrl->active_small_slot * (ulong)cfg.num_active + (ulong)act_idx) * feat_stride;

  for (uint i = tid; i < n_elems; i += tg_size) {
    hist_buf[parent_off + i] -= hist_buf[small_off + i];
  }
}

// ============================================================================
// 4A. FUSED REDUCE + SUBTRACT + SPLIT FIND (pure numerical fast path: 1 dispatch!)
// ============================================================================
kernel void vec_reduce_sub_and_split_num(
    device int* hist_buf [[buffer(0)]],
    device const int* partial_buf [[buffer(1)]],
    device const uint* active_feats [[buffer(2)]],
    device const uint* num_act_indices [[buffer(3)]],
    device const MetalVecFeatMeta* feat_meta [[buffer(4)]],
    device const MetalVecLeafState* leaf_states [[buffer(5)]],
    device const MetalVecTreeCtrl* ctrl [[buffer(6)]],
    device MetalVecFeatSplit* feat_splits [[buffer(7)]],
    constant MetalVecConfig& cfg [[buffer(8)]],
    threadgroup int* tg_prefix_g [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  const uint num_i = tgid;
  if (num_i >= cfg.num_active_num || ctrl->active_num_eval == 0u) return;

  const uint act_idx = num_act_indices[num_i];
  const uint gpu_f = active_feats[act_idx];
  const MetalVecFeatMeta meta = feat_meta[gpu_f];
  const uint num_bin = meta.num_bin;
  const uint P = cfg.P;
  const uint n_elems = num_bin * P;
  const ulong feat_stride = 256ul * (ulong)P;
  const uint B = ctrl->active_blocks;
  const ulong small_off = ((ulong)ctrl->active_small_slot * (ulong)cfg.num_active + (ulong)act_idx) * feat_stride;

  // Step A: Reduce B partials into small_slot if B > 1
  if (B > 1u) {
    const ulong part_base = (ulong)act_idx * (ulong)cfg.max_hist_blocks * feat_stride;
    for (uint i = tid; i < n_elems; i += tg_size) {
      int sum = 0;
      for (uint blk = 0u; blk < B; ++blk) {
        sum += partial_buf[part_base + (ulong)blk * feat_stride + i];
      }
      hist_buf[small_off + i] = sum;
    }
  }
  // Step B: In-place subtraction parent_slot -= small_slot if large child will be evaluated
  if (ctrl->active_do_sub != 0u) {
    const ulong parent_off = ((ulong)ctrl->active_parent_slot * (ulong)cfg.num_active + (ulong)act_idx) * feat_stride;
    for (uint i = tid; i < n_elems; i += tg_size) {
      hist_buf[parent_off + i] -= hist_buf[small_off + i];
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  threadgroup int tg_sg_sums[8];
  threadgroup int tg_prefix_c[256];
  threadgroup int tg_prefix_h[256];
  threadgroup float2 tg_best_g[256];
  threadgroup uint tg_best_prio[256];
  threadgroup uint tg_best_tid[256];
  threadgroup uint tg_best_valid[256];

  // Step C: Evaluate 1 or 2 child leaves right while hist_buf is L1/L2 hot!
  const uint n_eval = ctrl->active_num_eval;
  for (uint ev = 0u; ev < n_eval; ++ev) {
    const uint leaf_id = ctrl->eval_leaf_ids[ev];
    const MetalVecLeafState lst = leaf_states[leaf_id];
    const ulong hist_off = ((ulong)lst.hist_slot * (ulong)cfg.num_active + (ulong)act_idx) * feat_stride;
    eval_num_feature_for_leaf(hist_buf, hist_off, ev * cfg.num_active + act_idx, gpu_f, meta, lst,
                              feat_splits, cfg, tg_prefix_g, tg_sg_sums, tg_prefix_c, tg_prefix_h,
                              tg_best_g, tg_best_prio, tg_best_tid, tg_best_valid, tid);
    if (ev + 1u < n_eval) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// ============================================================================
// 4B. STANDALONE NUMERICAL SPLIT FINDER (used when categoricals are present)
// ============================================================================
kernel void vec_split_find_num(
    device const int* hist_buf [[buffer(0)]],
    device const uint* active_feats [[buffer(1)]],
    device const uint* num_act_indices [[buffer(2)]],
    device const MetalVecFeatMeta* feat_meta [[buffer(3)]],
    device const MetalVecLeafState* leaf_states [[buffer(4)]],
    device const MetalVecTreeCtrl* ctrl [[buffer(5)]],
    device MetalVecFeatSplit* feat_splits [[buffer(6)]],
    constant MetalVecConfig& cfg [[buffer(7)]],
    threadgroup int* tg_prefix_g [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  const uint n_num = cfg.num_active_num;
  if (n_num == 0u) return;
  const uint eval_idx = tgid / n_num;
  const uint num_i = tgid % n_num;
  if (eval_idx >= ctrl->active_num_eval) return;

  const uint act_idx = num_act_indices[num_i];
  const uint gpu_f = active_feats[act_idx];
  const MetalVecFeatMeta meta = feat_meta[gpu_f];
  const uint leaf_id = ctrl->eval_leaf_ids[eval_idx];
  const MetalVecLeafState lst = leaf_states[leaf_id];
  const ulong hist_off = ((ulong)lst.hist_slot * (ulong)cfg.num_active + (ulong)act_idx) * 256ul * (ulong)cfg.P;

  threadgroup int tg_sg_sums[8];
  threadgroup int tg_prefix_c[256];
  threadgroup int tg_prefix_h[256];
  threadgroup float2 tg_best_g[256];
  threadgroup uint tg_best_prio[256];
  threadgroup uint tg_best_tid[256];
  threadgroup uint tg_best_valid[256];

  eval_num_feature_for_leaf(hist_buf, hist_off, eval_idx * cfg.num_active + act_idx, gpu_f, meta, lst,
                            feat_splits, cfg, tg_prefix_g, tg_sg_sums, tg_prefix_c, tg_prefix_h,
                            tg_best_g, tg_best_prio, tg_best_tid, tg_best_valid, tid);
}

// ============================================================================
// 5. CATEGORICAL VECTOR-LEAF SPLIT FINDER (One-Hot + Many-vs-Many Bitonic Sort)
// ============================================================================
kernel void vec_split_find_cat(
    device const int* hist_buf [[buffer(0)]],
    device const uint* active_feats [[buffer(1)]],
    device const uint* cat_act_indices [[buffer(2)]],
    device const MetalVecFeatMeta* feat_meta [[buffer(3)]],
    device const MetalVecLeafState* leaf_states [[buffer(4)]],
    device const MetalVecTreeCtrl* ctrl [[buffer(5)]],
    device MetalVecFeatSplit* feat_splits [[buffer(6)]],
    constant MetalVecConfig& cfg [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  const uint n_cat = cfg.num_active_cat;
  if (n_cat == 0u) return;
  const uint eval_idx = tgid / n_cat;
  const uint cat_i = tgid % n_cat;
  if (eval_idx >= ctrl->active_num_eval) return;

  const uint act_idx = cat_act_indices[cat_i];
  const uint gpu_f = active_feats[act_idx];
  const MetalVecFeatMeta meta = feat_meta[gpu_f];
  const uint leaf_id = ctrl->eval_leaf_ids[eval_idx];
  const MetalVecLeafState lst = leaf_states[leaf_id];
  const uint num_bin = meta.num_bin;
  const uint K = cfg.K;
  const uint P = cfg.P;
  const uint out_idx = eval_idx * cfg.num_active + act_idx;

  if (num_bin <= 1u || lst.count < 2u * cfg.min_data_in_leaf) {
    if (tid == 0u) {
      feat_splits[out_idx].valid = 0u;
      feat_splits[out_idx].gain_hi = -1e38f;
      feat_splits[out_idx].gain_lo = 0.0f;
      feat_splits[out_idx].inner_feat = meta.inner_feat;
      feat_splits[out_idx].gpu_feat = gpu_f;
    }
    return;
  }

  const float2 inv_sh = float2(cfg.inv_scale_h_hi, cfg.inv_scale_h_lo);
  const float2 parent_h_raw = dd_mul(dd_from_i64(lst.sum_h_q), inv_sh);
  const float2 sum_hessians = dd_add(parent_h_raw, float2(2.0f * kEps, 0.0f));
  const float2 cnt_factor_q_dd = (lst.sum_h_q > 0L)
      ? dd_mul(dd_from_i64((long)lst.count), dd_inv(dd_from_i64(lst.sum_h_q)))
      : float2(0.0f, 0.0f);
  const float cnt_factor = (dd_val(parent_h_raw) > 0.0f) ? ((float)lst.count / dd_val(parent_h_raw)) : 0.0f;
  const float2 l2_dd = float2(cfg.lambda_l2, 0.0f);
  const float2 inv_parent_denom = dd_inv(dd_add(sum_hessians, l2_dd));

  float2 parent_g[16];
  float2 parent_gain = float2(0.0f, 0.0f);
  for (uint k = 0u; k < K; ++k) {
    const float2 inv_sg = float2(cfg.inv_scale_g_hi[k], cfg.inv_scale_g_lo[k]);
    parent_g[k] = dd_mul(dd_from_i64(lst.sum_g_q[k]), inv_sg);
    parent_gain = dd_add(parent_gain, dd_mul(dd_sqr(parent_g[k]), inv_parent_denom));
  }
  const float2 min_gain_shift = dd_add(parent_gain, float2(cfg.min_gain_to_split, 0.0f));
  const ulong hist_off = ((ulong)lst.hist_slot * (ulong)cfg.num_active + (ulong)act_idx) * 256ul * (ulong)P;

  if (num_bin <= cfg.max_cat_to_onehot) {
    float2 my_gain = min_gain_shift;
    uint my_valid = 0u;
    uint my_lc = 0u;
    long my_lh_q = 0;

    if (tid >= 1u && tid < num_bin) {
      const long h_q = (long)hist_buf[hist_off + tid * P + 0u];
      const float2 hess = dd_mul(dd_from_i64(h_q), inv_sh);
      const int cnt = round_int_nonneg(dd_val(hess) * cnt_factor);
      const int other_cnt = (int)lst.count - cnt;
      const float2 sum_other_h = dd_sub(dd_sub(sum_hessians, hess), float2(kEps, 0.0f));
      if (cnt >= (int)cfg.min_data_in_leaf && dd_val(hess) >= cfg.min_sum_hessian &&
          other_cnt >= (int)cfg.min_data_in_leaf && dd_val(sum_other_h) >= cfg.min_sum_hessian) {
        const float2 inv_other = dd_inv(dd_add(sum_other_h, l2_dd));
        const float2 inv_bin = dd_inv(dd_add(dd_add(hess, float2(kEps, 0.0f)), l2_dd));
        float2 cg = float2(0.0f, 0.0f);
        for (uint k = 0u; k < K; ++k) {
          const long g_q = (long)hist_buf[hist_off + tid * P + (1u + k)];
          const float2 inv_sg = float2(cfg.inv_scale_g_hi[k], cfg.inv_scale_g_lo[k]);
          const float2 g = dd_mul(dd_from_i64(g_q), inv_sg);
          const float2 go = dd_sub(parent_g[k], g);
          cg = dd_add(cg, dd_add(dd_mul(dd_sqr(go), inv_other), dd_mul(dd_sqr(g), inv_bin)));
        }
        if (dd_gt(cg, my_gain)) {
          my_gain = cg;
          my_valid = 1u;
          my_lc = (uint)cnt;
          my_lh_q = h_q;
        }
      }
    }

    threadgroup float2 tg_g[256];
    threadgroup uint tg_v[256];
    threadgroup uint tg_b[256];
    tg_g[tid] = my_gain;
    tg_v[tid] = my_valid;
    tg_b[tid] = tid;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1) {
      if (tid < stride) {
        const uint va = tg_v[tid];
        const uint vb = tg_v[tid + stride];
        bool take_b = false;
        if (vb != 0u) {
          if (va == 0u) {
            take_b = true;
          } else if (dd_gt(tg_g[tid + stride], tg_g[tid]) ||
                     (tg_g[tid + stride].x == tg_g[tid].x && tg_g[tid + stride].y == tg_g[tid].y &&
                      tg_b[tid + stride] < tg_b[tid])) {
            take_b = true;
          }
        }
        if (take_b) {
          tg_g[tid] = tg_g[tid + stride];
          tg_v[tid] = 1u;
          tg_b[tid] = tg_b[tid + stride];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tg_v[0] == 0u) {
      if (tid == 0u) {
        feat_splits[out_idx].valid = 0u;
        feat_splits[out_idx].gain_hi = -1e38f;
        feat_splits[out_idx].gain_lo = 0.0f;
        feat_splits[out_idx].inner_feat = meta.inner_feat;
        feat_splits[out_idx].gpu_feat = gpu_f;
      }
      return;
    }

    const uint win_b = tg_b[0];
    if (tid == win_b) {
      const float2 net_gain = dd_mul(dd_sub(my_gain, min_gain_shift), float2(meta.penalty, 0.0f));
      feat_splits[out_idx].gain_hi = net_gain.x;
      feat_splits[out_idx].gain_lo = net_gain.y;
      feat_splits[out_idx].valid = (dd_val(net_gain) > 0.0f) ? 1u : 0u;
      feat_splits[out_idx].threshold = win_b;
      feat_splits[out_idx].default_left = 0u;
      feat_splits[out_idx].is_categorical = 1u;
      feat_splits[out_idx].is_one_hot = 1u;
      feat_splits[out_idx].inner_feat = meta.inner_feat;
      feat_splits[out_idx].gpu_feat = gpu_f;
      feat_splits[out_idx].left_count = my_lc;
      feat_splits[out_idx].left_h_q = my_lh_q;
      for (uint k = 0u; k < K; ++k) {
        feat_splits[out_idx].left_g_q[k] = (long)hist_buf[hist_off + win_b * P + (1u + k)];
      }
      for (uint w = 0u; w < 8u; ++w) {
        feat_splits[out_idx].cat_bitset[w] = 0u;
      }
      feat_splits[out_idx].cat_bitset[win_b >> 5] = (1u << (win_b & 31u));
    }
    return;
  }

  threadgroup float tg_keys[256];
  threadgroup uint tg_bins[256];
  threadgroup uint tg_used[256];
  threadgroup uint tg_finite[256];
  threadgroup float tg_cov[256];
  threadgroup float tg_u[16];
  threadgroup float tg_max_abs_k[16];
  threadgroup float tg_global_max_abs;
  threadgroup uint tg_finite_cnt;

  uint is_used = 0u;
  uint is_fin = 0u;
  float key = 0.0f;
  float my_v[16];
  for (uint k = 0u; k < 16u; ++k) {
    my_v[k] = 0.0f;
  }
  if (tid >= 1u && tid < num_bin) {
    const long h_q = (long)hist_buf[hist_off + tid * P + 0u];
    const float2 hess_dd = dd_mul(dd_from_i64(h_q), inv_sh);
    const float hess = dd_val(hess_dd);
    if ((float)round_int_nonneg(hess * cnt_factor) >= cfg.cat_smooth && (hess + cfg.cat_smooth) > 0.0f) {
      is_used = 1u;
      const float denom = dd_val(dd_add(hess_dd, float2(cfg.cat_smooth, 0.0f)));
      if (K <= 1u) {
        const long g_q = (long)hist_buf[hist_off + tid * P + 1u];
        const float2 inv_sg = float2(cfg.inv_scale_g_hi[0], cfg.inv_scale_g_lo[0]);
        key = dd_val(dd_mul(dd_from_i64(g_q), inv_sg)) / denom;
        is_fin = isfinite(key) ? 1u : 0u;
      } else {
        bool all_fin = true;
        for (uint k = 0u; k < K; ++k) {
          const long g_q = (long)hist_buf[hist_off + tid * P + (1u + k)];
          const float2 inv_sg = float2(cfg.inv_scale_g_hi[k], cfg.inv_scale_g_lo[k]);
          const float v = dd_val(dd_mul(dd_from_i64(g_q), inv_sg)) / denom;
          my_v[k] = v;
          if (!isfinite(v)) {
            all_fin = false;
          }
        }
        is_fin = all_fin ? 1u : 0u;
      }
    }
  }
  tg_finite[tid] = is_fin;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (K > 1u) {
    if (tid == 0u) {
      uint fcnt = 0u;
      for (uint b = 1u; b < num_bin; ++b) {
        fcnt += tg_finite[b];
      }
      tg_finite_cnt = fcnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_finite_cnt <= 1u) {
      if (is_used != 0u) {
        key = (is_fin != 0u) ? 0.0f : NAN;
      }
    } else {
      for (uint k = 0u; k < K; ++k) {
        tg_keys[tid] = (is_fin != 0u) ? my_v[k] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
          float sum = 0.0f;
          for (uint b = 1u; b < num_bin; ++b) {
            if (tg_finite[b] != 0u) {
              sum += tg_keys[b];
            }
          }
          tg_u[k] = sum / (float)tg_finite_cnt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (is_fin != 0u) {
          my_v[k] -= tg_u[k];
        }
        tg_keys[tid] = (is_fin != 0u) ? fabs(my_v[k]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
          float mx = 0.0f;
          for (uint b = 1u; b < num_bin; ++b) {
            if (tg_finite[b] != 0u && tg_keys[b] > mx) {
              mx = tg_keys[b];
            }
          }
          tg_max_abs_k[k] = mx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (tid == 0u) {
        float gmax = 0.0f;
        for (uint k = 0u; k < K; ++k) {
          if (tg_max_abs_k[k] > gmax) {
            gmax = tg_max_abs_k[k];
          }
        }
        tg_global_max_abs = gmax;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (!(tg_global_max_abs > 0.0f) || !isfinite(tg_global_max_abs)) {
        if (is_used != 0u) {
          key = (is_fin != 0u) ? 0.0f : NAN;
        }
      } else {
        const float inv_max = 1.0f / tg_global_max_abs;
        for (uint a = 0u; a < K; ++a) {
          for (uint col = a; col < K; ++col) {
            tg_keys[tid] = (is_fin != 0u) ? ((my_v[a] * inv_max) * (my_v[col] * inv_max)) : 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
              float acc = 0.0f;
              for (uint b = 1u; b < num_bin; ++b) {
                if (tg_finite[b] != 0u) {
                  acc += tg_keys[b];
                }
              }
              tg_cov[a * K + col] = acc;
              tg_cov[col * K + a] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
        }
        if (tid == 0u) {
          float max_diag = tg_cov[0];
          for (uint k = 1u; k < K; ++k) {
            if (tg_cov[k * K + k] > max_diag) {
              max_diag = tg_cov[k * K + k];
            }
          }
          if (!(max_diag > 0.0f)) {
            tg_u[0] = 1.0f;
            for (uint k = 1u; k < K; ++k) {
              tg_u[k] = 0.0f;
            }
          } else {
            uint k_max = 0u;
            const float diag_thresh = (1.0f - 1e-3f) * max_diag;
            for (uint k = 0u; k < K; ++k) {
              if (tg_cov[k * K + k] >= diag_thresh) {
                k_max = k;
                break;
              }
            }
            float u_loc[16];
            float w_loc[16];
            float norm2 = 0.0f;
            const float zero_tol = 1e-6f * max_diag;
            for (uint k = 0u; k < K; ++k) {
              const float sgn = (tg_cov[k * K + k_max] < -zero_tol) ? -1.0f : 1.0f;
              const float vv = sgn * (1.0f + 1e-3f * (float)k);
              u_loc[k] = vv;
              norm2 += vv * vv;
            }
            float inv_n = 1.0f / sqrt(norm2);
            for (uint k = 0u; k < K; ++k) {
              u_loc[k] *= inv_n;
            }
            for (uint it = 0u; it < 12u; ++it) {
              float wn2 = 0.0f;
              for (uint a = 0u; a < K; ++a) {
                float acc = 0.0f;
                for (uint b = 0u; b < K; ++b) {
                  acc += tg_cov[a * K + b] * u_loc[b];
                }
                w_loc[a] = acc;
                wn2 += acc * acc;
              }
              if (!(wn2 > 0.0f)) {
                break;
              }
              inv_n = 1.0f / sqrt(wn2);
              for (uint a = 0u; a < K; ++a) {
                u_loc[a] = w_loc[a] * inv_n;
              }
            }
            float max_abs_u = 0.0f;
            for (uint k = 0u; k < K; ++k) {
              const float av = fabs(u_loc[k]);
              if (av > max_abs_u) {
                max_abs_u = av;
              }
            }
            if (max_abs_u > 0.0f) {
              const float uthr = (1.0f - 1e-3f) * max_abs_u;
              for (uint k = 0u; k < K; ++k) {
                if (fabs(u_loc[k]) >= uthr) {
                  if (u_loc[k] < 0.0f) {
                    for (uint j = 0u; j < K; ++j) {
                      u_loc[j] = -u_loc[j];
                    }
                  }
                  break;
                }
              }
            }
            for (uint k = 0u; k < K; ++k) {
              tg_u[k] = u_loc[k];
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (is_used != 0u) {
          if (is_fin != 0u) {
            float proj = 0.0f;
            for (uint k = 0u; k < K; ++k) {
              proj += my_v[k] * tg_u[k];
            }
            key = proj;
          } else {
            key = NAN;
          }
        }
      }
    }
  }
  tg_keys[tid] = key;
  tg_bins[tid] = tid;
  tg_used[tid] = is_used;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint size = 2u; size <= 256u; size <<= 1) {
    for (uint stride = size >> 1; stride > 0u; stride >>= 1) {
      uint ixj = tid ^ stride;
      if (ixj > tid) {
        bool ascending = ((tid & size) == 0u);
        uint ua = tg_used[tid];
        uint ub = tg_used[ixj];
        float ka = tg_keys[tid];
        float kb = tg_keys[ixj];
        uint bin_a = tg_bins[tid];
        uint bin_b = tg_bins[ixj];

        bool a_lt_b;
        if (ua != ub) {
          a_lt_b = (ua > ub);
        } else if (ua == 0u) {
          a_lt_b = (bin_a < bin_b);
        } else {
          bool na = isnan(ka);
          bool nb = isnan(kb);
          if (na != nb) {
            a_lt_b = !na;
          } else if (na && nb) {
            a_lt_b = (bin_a < bin_b);
          } else if (ka != kb) {
            a_lt_b = (ka < kb);
          } else {
            a_lt_b = (bin_a < bin_b);
          }
        }
        bool do_swap = ascending ? (!a_lt_b) : a_lt_b;
        if (do_swap) {
          tg_used[tid] = ub; tg_used[ixj] = ua;
          tg_keys[tid] = kb; tg_keys[ixj] = ka;
          tg_bins[tid] = bin_b; tg_bins[ixj] = bin_a;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  threadgroup uint tg_cnt[256];
  tg_cnt[tid] = tg_used[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 128u; s > 0u; s >>= 1) {
    if (tid < s) tg_cnt[tid] += tg_cnt[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint used_bin = tg_cnt[0];
  if (used_bin == 0u) {
    if (tid == 0u) {
      feat_splits[out_idx].valid = 0u;
      feat_splits[out_idx].gain_hi = -1e38f;
      feat_splits[out_idx].gain_lo = 0.0f;
      feat_splits[out_idx].inner_feat = meta.inner_feat;
      feat_splits[out_idx].gpu_feat = gpu_f;
    }
    return;
  }

  const uint num_cat_thr = min(used_bin, min(cfg.max_cat_threshold, (used_bin + 1u) / 2u));
  const float2 cat_l2_dd = float2(cfg.lambda_l2 + cfg.cat_l2, 0.0f);

  threadgroup float2 dir_gain[2];
  threadgroup int dir_best_j[2];
  threadgroup uint dir_best_lc[2];
  threadgroup long dir_best_lh_q[2];
  threadgroup long dir_best_lg_q[2][16];

  if (tid < 2u) {
    const uint dir = tid;
    float2 best_g = min_gain_shift;
    int best_j = -1;
    uint best_lc = 0u;
    long best_lh_q = 0;
    long best_lg_q[16];
    long acc_lh_q = 0;
    long acc_lg_q[16];
    for (uint k = 0u; k < K; ++k) {
      acc_lg_q[k] = 0;
      best_lg_q[k] = 0;
    }
    int last_accepted_lc = 0;

    for (uint j = 0u; j < num_cat_thr; ++j) {
      const uint b = (dir == 0u) ? tg_bins[j] : tg_bins[used_bin - 1u - j];
      const long h_q = (long)hist_buf[hist_off + b * P + 0u];
      acc_lh_q += h_q;
      const int lc = round_dd_nonneg(dd_mul(dd_from_i64(acc_lh_q), cnt_factor_q_dd));
      for (uint k = 0u; k < K; ++k) {
        acc_lg_q[k] += (long)hist_buf[hist_off + b * P + (1u + k)];
      }
      const float2 sum_lh = dd_add(dd_mul(dd_from_i64(acc_lh_q), inv_sh), float2(kEps, 0.0f));
      if (lc < (int)cfg.min_data_in_leaf || dd_val(sum_lh) < cfg.min_sum_hessian) {
        continue;
      }
      const int rc = (int)lst.count - lc;
      if (rc < (int)cfg.min_data_in_leaf || rc < (int)cfg.min_data_per_group) {
        break;
      }
      const float2 sum_rh = dd_sub(sum_hessians, sum_lh);
      if (dd_val(sum_rh) < cfg.min_sum_hessian) {
        break;
      }
      if (lc - last_accepted_lc < (int)cfg.min_data_per_group) {
        continue;
      }
      last_accepted_lc = lc;
      const float2 inv_ld = dd_inv(dd_add(sum_lh, cat_l2_dd));
      const float2 inv_rd = dd_inv(dd_add(sum_rh, cat_l2_dd));
      float2 cg = float2(0.0f, 0.0f);
      for (uint k = 0u; k < K; ++k) {
        const float2 inv_sg = float2(cfg.inv_scale_g_hi[k], cfg.inv_scale_g_lo[k]);
        const float2 gl = dd_mul(dd_from_i64(acc_lg_q[k]), inv_sg);
        const float2 gr = dd_sub(parent_g[k], gl);
        cg = dd_add(cg, dd_add(dd_mul(dd_sqr(gl), inv_ld), dd_mul(dd_sqr(gr), inv_rd)));
      }
      if (dd_gt(cg, best_g)) {
        best_g = cg;
        best_j = (int)j;
        best_lc = (uint)lc;
        best_lh_q = acc_lh_q;
        for (uint k = 0u; k < K; ++k) {
          best_lg_q[k] = acc_lg_q[k];
        }
      }
    }
    dir_gain[dir] = best_g;
    dir_best_j[dir] = best_j;
    dir_best_lc[dir] = best_lc;
    dir_best_lh_q[dir] = best_lh_q;
    for (uint k = 0u; k < K; ++k) {
      dir_best_lg_q[dir][k] = best_lg_q[k];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    int win_dir = -1;
    if (dir_best_j[0] >= 0 && dir_best_j[1] >= 0) {
      win_dir = dd_gt(dir_gain[1], dir_gain[0]) ? 1 : 0;
    } else if (dir_best_j[0] >= 0) {
      win_dir = 0;
    } else if (dir_best_j[1] >= 0) {
      win_dir = 1;
    }

    if (win_dir < 0) {
      feat_splits[out_idx].valid = 0u;
      feat_splits[out_idx].gain_hi = -1e38f;
      feat_splits[out_idx].gain_lo = 0.0f;
      feat_splits[out_idx].inner_feat = meta.inner_feat;
      feat_splits[out_idx].gpu_feat = gpu_f;
      return;
    }

    const float2 net_gain = dd_mul(dd_sub(dir_gain[win_dir], min_gain_shift), float2(meta.penalty, 0.0f));
    feat_splits[out_idx].gain_hi = net_gain.x;
    feat_splits[out_idx].gain_lo = net_gain.y;
    feat_splits[out_idx].valid = (dd_val(net_gain) > 0.0f) ? 1u : 0u;
    feat_splits[out_idx].threshold = 0u;
    feat_splits[out_idx].default_left = 0u;
    feat_splits[out_idx].is_categorical = 1u;
    feat_splits[out_idx].is_one_hot = 0u;
    feat_splits[out_idx].inner_feat = meta.inner_feat;
    feat_splits[out_idx].gpu_feat = gpu_f;
    feat_splits[out_idx].left_count = dir_best_lc[win_dir];
    feat_splits[out_idx].left_h_q = dir_best_lh_q[win_dir];
    for (uint k = 0u; k < K; ++k) {
      feat_splits[out_idx].left_g_q[k] = dir_best_lg_q[win_dir][k];
    }
    uint bits[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    const int bj = dir_best_j[win_dir];
    for (int j = 0; j <= bj; ++j) {
      const uint b = (win_dir == 0) ? tg_bins[j] : tg_bins[used_bin - 1u - (uint)j];
      bits[b >> 5] |= (1u << (b & 31u));
    }
    for (uint w = 0u; w < 8u; ++w) {
      feat_splits[out_idx].cat_bitset[w] = bits[w];
    }
  }
}

// ============================================================================
// 6. FUSED REDUCE BEST + PICK LEAF + SMALL-LEAF IN-TG PARTITION & COMMIT!
// ============================================================================
kernel void vec_lw_reduce_pick_and_part(
    device const uchar* col_bins [[buffer(0)]],
    device int* indices_a [[buffer(1)]],
    device int* indices_b [[buffer(2)]],
    device int* gh_a [[buffer(3)]],
    device int* gh_b [[buffer(4)]],
    device const MetalVecFeatSplit* feat_splits [[buffer(5)]],
    device MetalVecTreeCtrl* ctrl [[buffer(6)]],
    device MetalVecLeafState* leaf_states [[buffer(7)]],
    device MetalVecFeatSplit* leaf_best [[buffer(8)]],
    device const MetalVecFeatMeta* feat_meta [[buffer(9)]],
    device MetalVecPartTask* part_task [[buffer(10)]],
    device MetalVecSplitRecord* records [[buffer(11)]],
    device MetalVecIndirectArgs* indirect [[buffer(12)]],
    constant MetalVecConfig& cfg [[buffer(13)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup float2 tg_g[256];
  threadgroup uint tg_v[256];
  threadgroup uint tg_inner[256];
  threadgroup uint tg_thr[256];
  threadgroup uint tg_idx[256];

  // Phase A: Reduce feat_splits for each evaluated leaf (0, 1, or 2 leaves)
  const uint n_eval = ctrl->active_num_eval;
  for (uint ev = 0u; ev < n_eval; ++ev) {
    const uint leaf_id = ctrl->eval_leaf_ids[ev];
    const uint base = ev * cfg.num_active;

    uint my_valid = 0u;
    uint my_idx = 0u;
    float2 my_gain = float2(-1e38f, 0.0f);
    uint my_inner = 0xFFFFFFFFu;
    uint my_thr = 0xFFFFFFFFu;

    for (uint a = tid; a < cfg.num_active; a += tg_size) {
      const MetalVecFeatSplit sp = feat_splits[base + a];
      if (sp.valid != 0u) {
        const float2 cg = float2(sp.gain_hi, sp.gain_lo);
        if (dd_val(cg) > 0.0f) {
          if (my_valid == 0u || split_is_better(cg, sp.inner_feat, sp.threshold, my_gain, my_inner, my_thr)) {
            my_valid = 1u;
            my_idx = a;
            my_gain = cg;
            my_inner = sp.inner_feat;
            my_thr = sp.threshold;
          }
        }
      }
    }

    tg_g[tid] = my_gain;
    tg_v[tid] = my_valid;
    tg_inner[tid] = my_inner;
    tg_thr[tid] = my_thr;
    tg_idx[tid] = my_idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128u; s > 0u; s >>= 1) {
      if (tid < s) {
        const uint va = tg_v[tid];
        const uint vb = tg_v[tid + s];
        if (vb != 0u &&
            (va == 0u || split_is_better(tg_g[tid + s], tg_inner[tid + s], tg_thr[tid + s],
                                         tg_g[tid], tg_inner[tid], tg_thr[tid]))) {
          tg_g[tid] = tg_g[tid + s];
          tg_v[tid] = 1u;
          tg_inner[tid] = tg_inner[tid + s];
          tg_thr[tid] = tg_thr[tid + s];
          tg_idx[tid] = tg_idx[tid + s];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
      if (tg_v[0] != 0u) {
        leaf_best[leaf_id] = feat_splits[base + tg_idx[0]];
      } else {
        leaf_best[leaf_id].valid = 0u;
        leaf_best[leaf_id].gain_hi = -1e38f;
        leaf_best[leaf_id].gain_lo = 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  }

  // Phase B: Thread 0 clears indirect args, picks best leaf, decides small-in-TG vs large-multi-TG
  threadgroup int tg_best_leaf;
  threadgroup uint tg_small_mode;
  if (tid == 0u) {
    ctrl->active_num_eval = 0u;
    for (uint i = 0u; i < 8u; ++i) {
      indirect[i].tg_x = 0u;
      indirect[i].tg_y = 1u;
      indirect[i].tg_z = 1u;
      indirect[i].pad = 0u;
    }

    int best_leaf = -1;
    if (ctrl->early_stopped == 0u && ctrl->num_leaves < ctrl->max_leaves) {
      float2 best_gain = float2(0.0f, 0.0f);
      const uint nl = ctrl->num_leaves;
      for (uint l = 0u; l < nl; ++l) {
        if (leaf_best[l].valid != 0u) {
          const float2 cg = float2(leaf_best[l].gain_hi, leaf_best[l].gain_lo);
          if (dd_val(cg) > 0.0f && (best_leaf < 0 || dd_gt(cg, best_gain))) {
            best_leaf = (int)l;
            best_gain = cg;
          }
        }
      }
      if (best_leaf < 0) {
        ctrl->early_stopped = 1u;
      }
    }
    tg_best_leaf = best_leaf;
    tg_small_mode = 0u;

    if (best_leaf >= 0) {
      const uint bl = (uint)best_leaf;
      const MetalVecLeafState lst = leaf_states[bl];
      if (lst.count <= kVecSmallPartLimit) {
        tg_small_mode = 1u;
      } else {
        const MetalVecFeatSplit sp = leaf_best[bl];
        const MetalVecFeatMeta fm = feat_meta[sp.gpu_feat];
        const uint num_tiles = (lst.count + kVecPartTileSize - 1u) / kVecPartTileSize;
        part_task->leaf_id = bl;
        part_task->right_id = ctrl->num_leaves;
        part_task->split_gpu_feat = sp.gpu_feat;
        part_task->split_inner_feat = sp.inner_feat;
        part_task->threshold = sp.threshold;
        part_task->default_bin = fm.default_bin;
        part_task->missing_type = fm.missing_type;
        part_task->num_bin = fm.num_bin;
        part_task->default_left = sp.default_left;
        part_task->is_categorical = sp.is_categorical;
        part_task->is_one_hot = sp.is_one_hot;
        part_task->implicit_iota = lst.implicit_iota;
        part_task->src_parity = lst.buf_parity;
        part_task->begin = lst.begin;
        part_task->count = lst.count;
        part_task->num_tiles = num_tiles;
        part_task->gain_hi = sp.gain_hi;
        part_task->gain_lo = sp.gain_lo;
        part_task->left_h_q = sp.left_h_q;
        for (uint k = 0u; k < kMaxVecK; ++k) {
          part_task->left_g_q[k] = sp.left_g_q[k];
        }
        for (uint w = 0u; w < 8u; ++w) {
          part_task->cat_bitset[w] = sp.cat_bitset[w];
        }
        indirect[0].tg_x = num_tiles;
        indirect[1].tg_x = 1u;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  if (tg_small_mode == 0u) {
    return;
  }

  // Phase C: Single-TG fast partition (count + scatter + commit) for count <= kVecSmallPartLimit (8192)!
  const uint bl = (uint)tg_best_leaf;
  const uint rl = ctrl->num_leaves;
  const MetalVecLeafState lst = leaf_states[bl];
  const MetalVecFeatSplit sp = leaf_best[bl];
  const MetalVecFeatMeta fm = feat_meta[sp.gpu_feat];

  const uint begin = lst.begin;
  const uint count = lst.count;
  const bool iota = (lst.implicit_iota != 0u);
  const uint P = cfg.P;
  device const uchar* col = col_bins + (ulong)sp.gpu_feat * (ulong)cfg.N_pad;
  device const int* idx_src = (lst.buf_parity == 0u) ? indices_a : indices_b;
  device int* idx_dst = (lst.buf_parity == 0u) ? indices_b : indices_a;
  device const int* gh_src = (lst.buf_parity == 0u) ? gh_a : gh_b;
  device int* gh_dst = (lst.buf_parity == 0u) ? gh_b : gh_a;

  const bool is_cat = (sp.is_categorical != 0u);
  const uint thr = sp.threshold;
  const uint def_bin = fm.default_bin;
  const uint mtype = fm.missing_type;
  const uint nan_bin = fm.num_bin - 1u;
  const bool def_left = (sp.default_left != 0u);
  uint cat_bits[8];
  for (uint w = 0u; w < 8u; ++w) {
    cat_bits[w] = sp.cat_bitset[w];
  }

  // Pass 1: Record bitmasks in TG memory (max 32 strides * 8 simdgroups = 256 uints)
  threadgroup uint tg_masks[256];
  threadgroup uint tg_sg_totals[8];
  threadgroup uint tg_total_left;

  const uint sg = tid >> 5;
  const uint lane = tid & 31u;
  const uint n_strides = (count + 255u) >> 8;
  uint my_left = 0u;

  for (uint s = 0u; s < n_strides; ++s) {
    const uint local_i = s * 256u + tid;
    bool gl = false;
    if (local_i < count) {
      const uint pos = begin + local_i;
      const uint row = iota ? pos : (uint)idx_src[pos];
      const uint b = (uint)col[row];
      if (is_cat) {
        gl = ((cat_bits[b >> 5] >> (b & 31u)) & 1u) != 0u;
      } else {
        if (mtype == 1u && b == def_bin) {
          gl = def_left;
        } else if (mtype == 2u && b == nan_bin) {
          gl = def_left;
        } else {
          gl = (b <= thr);
        }
      }
    }
    const uint mask = (uint)static_cast<simd_vote::vote_t>(simd_ballot(gl));
    if (lane == 0u) {
      tg_masks[s * 8u + sg] = mask;
      my_left += popcount(mask);
    }
  }
  if (lane == 0u) {
    tg_sg_totals[sg] = my_left;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint tl = 0u;
    for (uint g = 0u; g < 8u; ++g) tl += tg_sg_totals[g];
    tg_total_left = tl;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_left = tg_total_left;
  const uint total_right = count - total_left;
  if (total_left == 0u || total_right == 0u) {
    if (tid == 0u) {
      leaf_best[bl].valid = 0u;
      leaf_best[bl].gain_hi = -1e38f;
      leaf_best[bl].gain_lo = 0.0f;
    }
    return;
  }

  // Pass 2: Order-preserving scatter directly from tg_masks
  uint cur_l = begin;
  uint cur_r = begin + total_left;
  const uint low_bits = (lane == 0u) ? 0u : ((1u << lane) - 1u);
  threadgroup uint sg_l[8];
  threadgroup uint sg_r[8];

  for (uint s = 0u; s < n_strides; ++s) {
    const uint local_i = s * 256u + tid;
    const bool valid = (local_i < count);
    const uint mask = tg_masks[s * 8u + sg];
    const bool gl = valid && (((mask >> lane) & 1u) != 0u);
    const bool gr = valid && !gl;

    const uint l_mask = (uint)static_cast<simd_vote::vote_t>(simd_ballot(gl));
    const uint r_mask = (uint)static_cast<simd_vote::vote_t>(simd_ballot(gr));
    const uint lane_l = popcount(l_mask & low_bits);
    const uint lane_r = popcount(r_mask & low_bits);

    if (lane == 0u) {
      sg_l[sg] = popcount(l_mask);
      sg_r[sg] = popcount(r_mask);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_l_off = 0u;
    uint sg_r_off = 0u;
    uint tot_l = 0u;
    uint tot_r = 0u;
    for (uint g = 0u; g < 8u; ++g) {
      if (g < sg) {
        sg_l_off += sg_l[g];
        sg_r_off += sg_r[g];
      }
      tot_l += sg_l[g];
      tot_r += sg_r[g];
    }

    if (valid) {
      const uint pos = begin + local_i;
      const int row = iota ? (int)pos : idx_src[pos];
      const uint dst_pos = gl ? (cur_l + sg_l_off + lane_l) : (cur_r + sg_r_off + lane_r);
      idx_dst[dst_pos] = row;
      device const int* ghs = gh_src + (ulong)pos * (ulong)P;
      device int* ghd = gh_dst + (ulong)dst_pos * (ulong)P;
      for (uint c = 0u; c < P; ++c) {
        ghd[c] = ghs[c];
      }
    }
    cur_l += tot_l;
    cur_r += tot_r;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    long lg_copy[16];
    for (uint k = 0u; k < cfg.K; ++k) lg_copy[k] = sp.left_g_q[k];
    commit_split_and_schedule(ctrl, leaf_states, leaf_best, records, indirect, cfg,
                              bl, rl, sp.gpu_feat, sp.inner_feat, sp.threshold, sp.default_left,
                              sp.is_categorical, sp.is_one_hot, sp.gain_hi, sp.gain_lo,
                              sp.left_h_q, lg_copy, cat_bits, total_left, total_right);
  }
}

// ============================================================================
// 7. LARGE-LEAF PARTITION COUNT + BITMASK RECORDING (2048 rows/tile)
// ============================================================================
kernel void vec_part_count(
    device const uchar* col_bins [[buffer(0)]],
    device const int* indices_a [[buffer(1)]],
    device const int* indices_b [[buffer(2)]],
    device const MetalVecPartTask* task [[buffer(3)]],
    device MetalVecPartTile* tiles [[buffer(4)]],
    device uint* bitmask [[buffer(5)]],
    constant MetalVecConfig& cfg [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  const uint tile_id = tgid;
  if (tile_id >= task->num_tiles) return;

  const uint tile_start = tile_id * kVecPartTileSize;
  const uint tile_end = min(task->count, tile_start + kVecPartTileSize);
  const uint tile_len = tile_end - tile_start;
  const uint begin = task->begin;
  const bool iota = (task->implicit_iota != 0u);
  device const int* idx_src = (task->src_parity == 0u) ? indices_a : indices_b;
  device const uchar* col = col_bins + (ulong)task->split_gpu_feat * (ulong)cfg.N_pad;

  const bool is_cat = (task->is_categorical != 0u);
  const uint thr = task->threshold;
  const uint def_bin = task->default_bin;
  const uint mtype = task->missing_type;
  const uint nan_bin = task->num_bin - 1u;
  const bool def_left = (task->default_left != 0u);
  uint cat_bits[8];
  if (is_cat) {
    for (uint w = 0u; w < 8u; ++w) {
      cat_bits[w] = task->cat_bitset[w];
    }
  }

  const uint sg = tid >> 5;
  const uint lane = tid & 31u;
  uint my_left = 0u;

  for (uint s = 0u; s < 8u; ++s) {
    const uint local_i = tile_start + s * 256u + tid;
    bool gl = false;
    if (local_i < tile_end) {
      const uint pos = begin + local_i;
      const uint row = iota ? pos : (uint)idx_src[pos];
      const uint b = (uint)col[row];
      if (is_cat) {
        gl = ((cat_bits[b >> 5] >> (b & 31u)) & 1u) != 0u;
      } else {
        if (mtype == 1u && b == def_bin) {
          gl = def_left;
        } else if (mtype == 2u && b == nan_bin) {
          gl = def_left;
        } else {
          gl = (b <= thr);
        }
      }
    }
    const uint mask = (uint)static_cast<simd_vote::vote_t>(simd_ballot(gl));
    if (lane == 0u) {
      bitmask[tile_id * 64u + s * 8u + sg] = mask;
      my_left += popcount(mask);
    }
  }

  threadgroup uint sg_totals[8];
  if (lane == 0u) {
    sg_totals[sg] = my_left;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint total_l = 0u;
    for (uint g = 0u; g < 8u; ++g) {
      total_l += sg_totals[g];
    }
    tiles[tile_id].left_cnt = total_l;
    tiles[tile_id].right_cnt = tile_len - total_l;
  }
}

// ============================================================================
// 8. LARGE-LEAF PARTITION TILE SCAN, COMMIT SPLIT & SCHEDULE CHILD HIST/SPLIT
// ============================================================================
kernel void vec_part_scan_and_commit(
    device MetalVecTreeCtrl* ctrl [[buffer(0)]],
    device MetalVecLeafState* leaf_states [[buffer(1)]],
    device MetalVecFeatSplit* leaf_best [[buffer(2)]],
    device const MetalVecPartTask* task [[buffer(3)]],
    device MetalVecPartTile* tiles [[buffer(4)]],
    device MetalVecSplitRecord* records [[buffer(5)]],
    device MetalVecIndirectArgs* indirect [[buffer(6)]],
    constant MetalVecConfig& cfg [[buffer(7)]],
    uint tid [[thread_position_in_threadgroup]])
{
  const uint n_tiles = task->num_tiles;
  if (n_tiles == 0u) return;

  threadgroup uint tg_l[256];
  threadgroup uint tg_r[256];
  threadgroup uint tg_sg_l[8];
  threadgroup uint tg_sg_r[8];

  const uint sg = tid >> 5;
  const uint lane = tid & 31u;
  uint run_l = 0u;
  uint run_r = 0u;

  for (uint base = 0u; base < n_tiles; base += 256u) {
    const uint idx = base + tid;
    const uint lc = (idx < n_tiles) ? tiles[idx].left_cnt : 0u;
    const uint rc = (idx < n_tiles) ? tiles[idx].right_cnt : 0u;

    uint pex_l = simd_prefix_exclusive_sum(lc);
    uint pex_r = simd_prefix_exclusive_sum(rc);
    uint sum_l = simd_sum(lc);
    uint sum_r = simd_sum(rc);
    if (lane == 0u) {
      tg_sg_l[sg] = sum_l;
      tg_sg_r[sg] = sum_r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane < 8u) {
      uint sl = tg_sg_l[lane];
      uint sr = tg_sg_r[lane];
      tg_sg_l[lane] = simd_prefix_exclusive_sum(sl);
      tg_sg_r[lane] = simd_prefix_exclusive_sum(sr);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (idx < n_tiles) {
      tg_l[tid] = run_l + tg_sg_l[sg] + pex_l;
      tg_r[tid] = run_r + tg_sg_r[sg] + pex_r;
      tiles[idx].left_out_base = tg_l[tid];
      tiles[idx].right_out_base = tg_r[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint last_in_chunk = min(255u, n_tiles - 1u - base);
    run_l = tg_l[last_in_chunk] + tiles[base + last_in_chunk].left_cnt;
    run_r = tg_r[last_in_chunk] + tiles[base + last_in_chunk].right_cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid != 0u) return;

  const uint actual_lc = run_l;
  const uint actual_rc = run_r;
  const uint bl = task->leaf_id;
  const uint rl = task->right_id;

  if (actual_lc == 0u || actual_rc == 0u) {
    leaf_best[bl].valid = 0u;
    leaf_best[bl].gain_hi = -1e38f;
    leaf_best[bl].gain_lo = 0.0f;
    return;
  }

  // Slot 2 = part_scatter (ALWAYS run for non-empty large-leaf split)
  indirect[2].tg_x = n_tiles;

  long lg_copy[16];
  for (uint k = 0u; k < cfg.K; ++k) lg_copy[k] = task->left_g_q[k];
  uint cat_copy[8];
  for (uint w = 0u; w < 8u; ++w) cat_copy[w] = task->cat_bitset[w];

  commit_split_and_schedule(ctrl, leaf_states, leaf_best, records, indirect, cfg,
                            bl, rl, task->split_gpu_feat, task->split_inner_feat,
                            task->threshold, task->default_left, task->is_categorical,
                            task->is_one_hot, task->gain_hi, task->gain_lo,
                            task->left_h_q, lg_copy, cat_copy, actual_lc, actual_rc);
}

// ============================================================================
// 9. LARGE-LEAF PARTITION SCATTER (order-preserving, permutes indices + gh)
// ============================================================================
kernel void vec_part_scatter(
    device int* indices_a [[buffer(0)]],
    device int* indices_b [[buffer(1)]],
    device int* gh_a [[buffer(2)]],
    device int* gh_b [[buffer(3)]],
    device const MetalVecPartTask* task [[buffer(4)]],
    device const MetalVecPartTile* tiles [[buffer(5)]],
    device const uint* bitmask [[buffer(6)]],
    constant MetalVecConfig& cfg [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  const uint tile_id = tgid;
  if (tile_id >= task->num_tiles) return;

  const uint tile_start = tile_id * kVecPartTileSize;
  const uint tile_end = min(task->count, tile_start + kVecPartTileSize);
  const uint begin = task->begin;
  const bool iota = (task->implicit_iota != 0u);
  const uint P = cfg.P;

  device const int* idx_src = (task->src_parity == 0u) ? indices_a : indices_b;
  device int* idx_dst = (task->src_parity == 0u) ? indices_b : indices_a;
  device const int* gh_src = (task->src_parity == 0u) ? gh_a : gh_b;
  device int* gh_dst = (task->src_parity == 0u) ? gh_b : gh_a;

  const uint last_t = task->num_tiles - 1u;
  const uint total_left = tiles[last_t].left_out_base + tiles[last_t].left_cnt;

  uint cur_l = begin + tiles[tile_id].left_out_base;
  uint cur_r = begin + total_left + tiles[tile_id].right_out_base;

  const uint sg = tid >> 5;
  const uint lane = tid & 31u;
  const uint low_bits = (lane == 0u) ? 0u : ((1u << lane) - 1u);

  threadgroup uint sg_l[8];
  threadgroup uint sg_r[8];

  for (uint s = 0u; s < 8u; ++s) {
    const uint local_i = tile_start + s * 256u + tid;
    const bool valid = (local_i < tile_end);
    const uint mask = bitmask[tile_id * 64u + s * 8u + sg];
    const bool gl = valid && (((mask >> lane) & 1u) != 0u);
    const bool gr = valid && !gl;

    const uint l_mask = (uint)static_cast<simd_vote::vote_t>(simd_ballot(gl));
    const uint r_mask = (uint)static_cast<simd_vote::vote_t>(simd_ballot(gr));
    const uint lane_l = popcount(l_mask & low_bits);
    const uint lane_r = popcount(r_mask & low_bits);

    if (lane == 0u) {
      sg_l[sg] = popcount(l_mask);
      sg_r[sg] = popcount(r_mask);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_l_off = 0u;
    uint sg_r_off = 0u;
    uint tot_l = 0u;
    uint tot_r = 0u;
    for (uint g = 0u; g < 8u; ++g) {
      if (g < sg) {
        sg_l_off += sg_l[g];
        sg_r_off += sg_r[g];
      }
      tot_l += sg_l[g];
      tot_r += sg_r[g];
    }

    if (valid) {
      const uint pos = begin + local_i;
      const int row = iota ? (int)pos : idx_src[pos];
      const uint dst_pos = gl ? (cur_l + sg_l_off + lane_l) : (cur_r + sg_r_off + lane_r);
      idx_dst[dst_pos] = row;
      device const int* ghs = gh_src + (ulong)pos * (ulong)P;
      device int* ghd = gh_dst + (ulong)dst_pos * (ulong)P;
      for (uint c = 0u; c < P; ++c) {
        ghd[c] = ghs[c];
      }
    }
    cur_l += tot_l;
    cur_r += tot_r;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ============================================================================
// 10. SYNC TERMINAL INDICES (unify all leaves into indices_a for host reads)
// ============================================================================
kernel void vec_sync_terminal_indices(
    device const MetalVecTreeCtrl* ctrl [[buffer(0)]],
    device const MetalVecLeafState* leaf_states [[buffer(1)]],
    device int* indices_a [[buffer(2)]],
    device const int* indices_b [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  if (ctrl->did_any_split == 0u || tgid >= ctrl->num_leaves) return;
  const MetalVecLeafState lst = leaf_states[tgid];
  if (lst.buf_parity == 0u) return;
  const uint begin = lst.begin;
  const uint cnt = lst.count;
  for (uint i = tid; i < cnt; i += tg_size) {
    indices_a[begin + i] = indices_b[begin + i];
  }
}

// ============================================================================
// 11. SEGMENTED FULL-TARGET LEAF REFIT REDUCTION (dd precision, deterministic)
// ============================================================================
struct MetalVecRefitParams {
  uint num_leaves;
  uint full_targets;
  uint stride;
  uint single_implicit;
  uint g_base_elem;
  uint h_base_elem;
  uint pad0;
  uint pad1;
};

kernel void vec_refit_full_leaves(
    device const float* full_g [[buffer(0)]],
    device const float* full_h [[buffer(1)]],
    device const int* indices_a [[buffer(2)]],
    device const uint2* leaf_ranges [[buffer(3)]],
    device float4* out_sums [[buffer(4)]],
    constant MetalVecRefitParams& rp [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
  const uint t = tgid.x;
  const uint leaf = tgid.y;
  const uint num_leaves = rp.num_leaves;
  const uint full_targets = rp.full_targets;
  const uint stride = rp.stride;
  const uint single_implicit = rp.single_implicit;
  if (t >= full_targets || leaf >= num_leaves) return;

  const uint begin = leaf_ranges[leaf].x;
  const uint cnt = leaf_ranges[leaf].y;
  device const float* g_plane = full_g + (ulong)rp.g_base_elem + (ulong)t * (ulong)stride;
  device const float* h_plane = full_h + (ulong)rp.h_base_elem + (ulong)t * (ulong)stride;

  float2 sg = float2(0.0f, 0.0f);
  float2 sh = float2(0.0f, 0.0f);
  if (single_implicit != 0u) {
    for (uint j = tid; j < cnt; j += 256u) {
      sg = dd_add(sg, float2(g_plane[j], 0.0f));
      sh = dd_add(sh, float2(h_plane[j], 0.0f));
    }
  } else {
    device const int* idx = indices_a + begin;
    for (uint j = tid; j < cnt; j += 256u) {
      const uint row = (uint)idx[j];
      sg = dd_add(sg, float2(g_plane[row], 0.0f));
      sh = dd_add(sh, float2(h_plane[row], 0.0f));
    }
  }

  threadgroup float2 tg_g[256];
  threadgroup float2 tg_h[256];
  tg_g[tid] = sg;
  tg_h[tid] = sh;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint off = 128u; off > 0u; off >>= 1) {
    if (tid < off) {
      tg_g[tid] = dd_add(tg_g[tid], tg_g[tid + off]);
      tg_h[tid] = dd_add(tg_h[tid], tg_h[tid + off]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    out_sums[(ulong)leaf * (ulong)full_targets + (ulong)t] =
        float4(tg_g[0].x, tg_g[0].y, tg_h[0].x, tg_h[0].y);
  }
}
)MSL";

}  // namespace

struct MetalVectorTreeLearner::MetalBuffers {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;

  id<MTLComputePipelineState> pso_hist_build = nil;
  id<MTLComputePipelineState> pso_hist_reduce = nil;
  id<MTLComputePipelineState> pso_hist_sub = nil;
  id<MTLComputePipelineState> pso_reduce_sub_split_num = nil;
  id<MTLComputePipelineState> pso_split_num = nil;
  id<MTLComputePipelineState> pso_split_cat = nil;
  id<MTLComputePipelineState> pso_reduce_pick_part = nil;
  id<MTLComputePipelineState> pso_part_count = nil;
  id<MTLComputePipelineState> pso_part_scan = nil;
  id<MTLComputePipelineState> pso_part_scatter = nil;
  id<MTLComputePipelineState> pso_sync_indices = nil;
  id<MTLComputePipelineState> pso_refit_full_leaves = nil;

  id<MTLBuffer> col_bins = nil;
  id<MTLBuffer> feat_meta = nil;
  id<MTLBuffer> active_feats = nil;
  id<MTLBuffer> num_act_indices = nil;
  id<MTLBuffer> cat_act_indices = nil;
  id<MTLBuffer> indices_a = nil;
  id<MTLBuffer> indices_b = nil;
  id<MTLBuffer> gh_a = nil;
  id<MTLBuffer> gh_b = nil;
  id<MTLBuffer> hist_buf = nil;
  id<MTLBuffer> partial_buf = nil;
  id<MTLBuffer> feat_splits = nil;
  id<MTLBuffer> leaf_best = nil;
  id<MTLBuffer> leaf_states = nil;
  id<MTLBuffer> ctrl = nil;
  id<MTLBuffer> part_task = nil;
  id<MTLBuffer> part_tiles = nil;
  id<MTLBuffer> part_bitmask = nil;
  id<MTLBuffer> split_records = nil;
  id<MTLBuffer> indirect_args = nil;
  id<MTLBuffer> refit_g = nil;
  id<MTLBuffer> refit_h = nil;
  id<MTLBuffer> refit_sums = nil;

  data_size_t* indices_a_ptr = nullptr;
  int32_t* gh_a_ptr = nullptr;

  MetalBuffers() {
    auto& ctx = metal::MetalContext::Instance();
    if (!ctx.IsAvailable()) {
      Log::Fatal("MetalVectorTreeLearner requested, but no Metal device is available.");
    }
    dev = (__bridge id<MTLDevice>)ctx.device();
    queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    auto get_pso = [&](const char* name) {
      return (__bridge id<MTLComputePipelineState>)ctx.GetOrCreatePipeline(
          kMetalVecLibKey, kMetalVecTreeShaders, name);
    };
    pso_hist_build = get_pso("vec_hist_build");
    pso_hist_reduce = get_pso("vec_hist_reduce");
    pso_hist_sub = get_pso("vec_hist_sub");
    pso_reduce_sub_split_num = get_pso("vec_reduce_sub_and_split_num");
    pso_split_num = get_pso("vec_split_find_num");
    pso_split_cat = get_pso("vec_split_find_cat");
    pso_reduce_pick_part = get_pso("vec_lw_reduce_pick_and_part");
    pso_part_count = get_pso("vec_part_count");
    pso_part_scan = get_pso("vec_part_scan_and_commit");
    pso_part_scatter = get_pso("vec_part_scatter");
    pso_sync_indices = get_pso("vec_sync_terminal_indices");
    pso_refit_full_leaves = get_pso("vec_refit_full_leaves");
  }
};

MetalVectorTreeLearner::MetalVectorTreeLearner(const Config* config)
    : SerialTreeLearner(config), metal_(new MetalBuffers()) {}

MetalVectorTreeLearner::~MetalVectorTreeLearner() = default;

void MetalVectorTreeLearner::Init(const Dataset* train_data, bool is_constant_hessian) {
  SerialTreeLearner::Init(train_data, is_constant_hessian);
  is_constant_hessian_ = is_constant_hessian;
  used_data_indices_ = nullptr;
  used_data_count_ = num_data_;
  ExtractDatasetToMetal();
}

void MetalVectorTreeLearner::ResetIsConstantHessian(bool is_constant_hessian) {
  SerialTreeLearner::ResetIsConstantHessian(is_constant_hessian);
  is_constant_hessian_ = is_constant_hessian;
}

void MetalVectorTreeLearner::ResetTrainingData(const Dataset* train_data,
                                               bool is_constant_hessian) {
  SerialTreeLearner::ResetTrainingData(train_data, is_constant_hessian);
  is_constant_hessian_ = is_constant_hessian;
  used_data_indices_ = nullptr;
  used_data_count_ = num_data_;
  ExtractDatasetToMetal();
}

void MetalVectorTreeLearner::ResetTrainingDataInner(const Dataset* train_data,
                                                    bool is_constant_hessian,
                                                    bool reset_multi_val_bin) {
  SerialTreeLearner::ResetTrainingDataInner(train_data, is_constant_hessian, reset_multi_val_bin);
  is_constant_hessian_ = is_constant_hessian;
  used_data_indices_ = nullptr;
  used_data_count_ = num_data_;
  ExtractDatasetToMetal();
}

void MetalVectorTreeLearner::ResetConfig(const Config* config) {
  SerialTreeLearner::ResetConfig(config);
}

void MetalVectorTreeLearner::SetBaggingData(const Dataset* subset,
                                            const data_size_t* used_indices,
                                            data_size_t num_data) {
  SerialTreeLearner::SetBaggingData(subset, used_indices, num_data);
  if (subset != nullptr) {
    // Base SetBaggingData already calls virtual ResetTrainingDataInner -> ExtractDatasetToMetal().
    used_data_indices_ = nullptr;
    used_data_count_ = num_data_;
  } else {
    used_data_indices_ = used_indices;
    used_data_count_ = num_data;
  }
}

void MetalVectorTreeLearner::ExtractDatasetToMetal() {
  feat_to_gpu_.assign(static_cast<size_t>(num_features_), -1);
  gpu_to_feat_.clear();
  has_wide_features_ = false;

  for (int f = 0; f < num_features_; ++f) {
    const BinMapper* bm = train_data_->FeatureBinMapper(f);
    const int nb = bm->num_bin();
    if (nb <= 1) {
      continue;
    }
    if (nb <= 256) {
      feat_to_gpu_[static_cast<size_t>(f)] = static_cast<int32_t>(gpu_to_feat_.size());
      gpu_to_feat_.push_back(f);
    } else {
      has_wide_features_ = true;
    }
  }
  gpu_num_features_ = static_cast<uint32_t>(gpu_to_feat_.size());
  n_pad_ = static_cast<uint32_t>((static_cast<size_t>(num_data_) + 15ULL) & ~15ULL);

  if (gpu_num_features_ == 0 || num_data_ <= 0) {
    return;
  }

  @autoreleasepool {
    const size_t col_bytes = static_cast<size_t>(gpu_num_features_) * static_cast<size_t>(n_pad_);
    EnsureSharedBuffer(metal_->dev, metal_->col_bins, col_bytes);
    uint8_t* col_ptr = reinterpret_cast<uint8_t*>(metal_->col_bins.contents);

    const int nthreads = std::max(1, OMP_NUM_THREADS());
#pragma omp parallel for num_threads(nthreads) schedule(static) if (gpu_num_features_ >= 2 && num_data_ >= 1024)
    for (uint32_t gf = 0; gf < gpu_num_features_; ++gf) {
      const int inner_f = gpu_to_feat_[gf];
      uint8_t* dst = col_ptr + static_cast<size_t>(gf) * static_cast<size_t>(n_pad_);
      ExtractSingleFeatureU8(train_data_, inner_f, num_data_, dst);
      if (static_cast<data_size_t>(n_pad_) > num_data_) {
        std::memset(dst + num_data_, 0, static_cast<size_t>(n_pad_) - static_cast<size_t>(num_data_));
      }
    }

    EnsureSharedBuffer(metal_->dev, metal_->feat_meta,
                       static_cast<size_t>(gpu_num_features_) * sizeof(MetalVecFeatMeta));
    auto* fm = reinterpret_cast<MetalVecFeatMeta*>(metal_->feat_meta.contents);
    for (uint32_t gf = 0; gf < gpu_num_features_; ++gf) {
      const int inner_f = gpu_to_feat_[gf];
      const int real_f = train_data_->RealFeatureIndex(inner_f);
      const BinMapper* bm = train_data_->FeatureBinMapper(inner_f);
      fm[gf].num_bin = static_cast<uint32_t>(bm->num_bin());
      fm[gf].default_bin = bm->GetDefaultBin();
      const MissingType mt = bm->missing_type();
      fm[gf].missing_type = (mt == MissingType::Zero) ? 1u : ((mt == MissingType::NaN) ? 2u : 0u);
      fm[gf].is_categorical = (bm->bin_type() == BinType::CategoricalBin) ? 1u : 0u;
      const double pen = (!config_->feature_contri.empty() &&
                          static_cast<size_t>(real_f) < config_->feature_contri.size())
                             ? config_->feature_contri[static_cast<size_t>(real_f)]
                             : 1.0;
      fm[gf].penalty = static_cast<float>(pen);
      fm[gf].inner_feat = static_cast<uint32_t>(inner_f);
      fm[gf].real_feat = static_cast<uint32_t>(real_f);
      fm[gf].pad0 = 0u;
    }

    const size_t idx_bytes = static_cast<size_t>(std::max<data_size_t>(1, num_data_)) * sizeof(data_size_t);
    EnsureSharedBuffer(metal_->dev, metal_->indices_a, idx_bytes);
    EnsurePrivateBuffer(metal_->dev, metal_->indices_b, idx_bytes);
    metal_->indices_a_ptr = reinterpret_cast<data_size_t*>(metal_->indices_a.contents);
  }
}

void MetalVectorTreeLearner::EnsureRootIndicesMaterialized() const {
  if (!root_implicit_iota_) {
    return;
  }
  const data_size_t n = leaf_count_.empty() ? num_data_ : leaf_count_[0];
  data_size_t* dst = metal_->indices_a_ptr;
  const int nthreads = std::max(1, OMP_NUM_THREADS());
#pragma omp parallel for num_threads(nthreads) schedule(static, 4096) if (n >= 16384)
  for (data_size_t i = 0; i < n; ++i) {
    dst[i] = i;
  }
  root_implicit_iota_ = false;
}

void MetalVectorTreeLearner::RefitFullVectorLeavesMetal(
    Tree* tree,
    const score_t* full_gradients,
    const score_t* full_hessians,
    int full_targets) const {
  const int num_leaves = tree->num_leaves();
  const size_t stride = static_cast<size_t>(num_data_);
  const double l1 = config_->lambda_l1;
  const double l2 = config_->lambda_l2;
  const double max_delta = config_->max_delta_step;
  const double min_denom = std::max(
      vector_leaf_cpu::RefitMinSumHessian(config_, LabelMetadata().label_missing() != nullptr),
      static_cast<double>(kEpsilon));
  const int num_threads = std::max(1, OMP_NUM_THREADS());
  const size_t total_jobs = static_cast<size_t>(num_leaves) * static_cast<size_t>(full_targets);

  const bool single_implicit = (num_leaves == 1 && root_implicit_iota_);
  const data_size_t* indices = metal_->indices_a_ptr;

  auto finalize_leaf_output = [&](data_size_t cnt, double sum_g, double sum_h) -> double {
    double out = 0.0;
    if (cnt > 0 && sum_h > 0.0) {
      double reg_g = sum_g;
      if (l1 > 0.0) {
        if (reg_g > l1) {
          reg_g -= l1;
        } else if (reg_g < -l1) {
          reg_g += l1;
        } else {
          reg_g = 0.0;
        }
      }
      const double denom = std::max(sum_h + l2, min_denom);
      out = -reg_g / denom;
      if (max_delta > 0.0) {
        if (out > max_delta) {
          out = max_delta;
        } else if (out < -max_delta) {
          out = -max_delta;
        }
      }
    }
    return out;
  };

  auto compute_cpu_pair = [&](int leaf, int t, double* out_sg, double* out_sh) {
    const data_size_t cnt = leaf_count_[static_cast<size_t>(leaf)];
    const score_t* g_plane = full_gradients + static_cast<size_t>(t) * stride;
    const score_t* h_plane = full_hessians + static_cast<size_t>(t) * stride;
    double sum_g = 0.0;
    double sum_h = 0.0;
    if (single_implicit) {
      for (data_size_t row = 0; row < cnt; ++row) {
        sum_g += static_cast<double>(g_plane[row]);
        sum_h += static_cast<double>(h_plane[row]);
      }
    } else {
      const data_size_t* idx = indices + leaf_begin_[static_cast<size_t>(leaf)];
      for (data_size_t j = 0; j < cnt; ++j) {
        const data_size_t row = idx[j];
        sum_g += static_cast<double>(g_plane[row]);
        sum_h += static_cast<double>(h_plane[row]);
      }
    }
    *out_sg = sum_g;
    *out_sh = sum_h;
  };

  size_t total_rows = 0;
  for (int leaf = 0; leaf < num_leaves; ++leaf) {
    total_rows += static_cast<size_t>(std::max<data_size_t>(0, leaf_count_[static_cast<size_t>(leaf)]));
  }

  const bool use_metal_refit =
      (sizeof(score_t) == sizeof(float)) &&
      num_leaves > 0 && num_leaves <= kMaxVecDeviceLeaves &&
      full_targets > 0 && total_rows > 0 && stride > 0 &&
      (total_rows * static_cast<size_t>(full_targets) >= 65536ULL) &&
      (metal_->pso_refit_full_leaves != nil) &&
      (single_implicit || metal_->indices_a != nil);

  if (use_metal_refit) {
    bool gpu_ok = true;
    std::vector<double> out_vals(total_jobs, 0.0);
    struct LeafRangeU32 {
      uint32_t begin;
      uint32_t count;
    };
    std::vector<LeafRangeU32> ranges(static_cast<size_t>(num_leaves));
    for (int leaf = 0; leaf < num_leaves; ++leaf) {
      ranges[static_cast<size_t>(leaf)].begin = static_cast<uint32_t>(leaf_begin_[static_cast<size_t>(leaf)]);
      ranges[static_cast<size_t>(leaf)].count = static_cast<uint32_t>(leaf_count_[static_cast<size_t>(leaf)]);
    }

    struct RefitParamsHost {
      uint32_t num_leaves;
      uint32_t full_targets;
      uint32_t stride;
      uint32_t single_implicit;
      uint32_t g_base_elem;
      uint32_t h_base_elem;
      uint32_t pad0;
      uint32_t pad1;
    };

    const size_t plane_bytes = stride * sizeof(float);
    const size_t total_plane_bytes = static_cast<size_t>(full_targets) * plane_bytes;
    const long raw_page = sysconf(_SC_PAGESIZE);
    const size_t page_size = (raw_page > 0) ? static_cast<size_t>(raw_page) : 16384ULL;
    const bool page_pow2 = (page_size >= sizeof(float)) && ((page_size & (page_size - 1ULL)) == 0ULL);

    // Determine interior target range [t_first_nc, t_last_nc) whose gradient and Hessian planes lie
    // strictly inside page-aligned slices of the caller's buffers, enabling zero-copy UMA access.
    int t_first_nc = full_targets;
    int t_last_nc = 0;
    const uintptr_t g_addr = reinterpret_cast<uintptr_t>(full_gradients);
    const uintptr_t h_addr = reinterpret_cast<uintptr_t>(full_hessians);
    uintptr_t g_aligned_start = 0, g_aligned_end = 0;
    uintptr_t h_aligned_start = 0, h_aligned_end = 0;
    if (page_pow2 && total_plane_bytes >= 2ULL * page_size) {
      g_aligned_start = (g_addr + page_size - 1ULL) & ~(page_size - 1ULL);
      g_aligned_end = (g_addr + total_plane_bytes) & ~(page_size - 1ULL);
      h_aligned_start = (h_addr + page_size - 1ULL) & ~(page_size - 1ULL);
      h_aligned_end = (h_addr + total_plane_bytes) & ~(page_size - 1ULL);
      if (g_aligned_end > g_aligned_start && h_aligned_end > h_aligned_start) {
        int lo = 0;
        while (lo < full_targets) {
          const uintptr_t gp = g_addr + static_cast<size_t>(lo) * plane_bytes;
          const uintptr_t hp = h_addr + static_cast<size_t>(lo) * plane_bytes;
          if (gp >= g_aligned_start && hp >= h_aligned_start) break;
          ++lo;
        }
        int hi = full_targets;
        while (hi > lo) {
          const uintptr_t gp_end = g_addr + static_cast<size_t>(hi) * plane_bytes;
          const uintptr_t hp_end = h_addr + static_cast<size_t>(hi) * plane_bytes;
          if (gp_end <= g_aligned_end && hp_end <= h_aligned_end) break;
          --hi;
        }
        if (hi > lo) {
          t_first_nc = lo;
          t_last_nc = hi;
        }
      }
    }

    auto dispatch_refit_chunk = [&](id<MTLBuffer> g_buf, id<MTLBuffer> h_buf,
                                    int t0, int ct, uint32_t g_base_elem, uint32_t h_base_elem) -> bool {
      const size_t sums_bytes = static_cast<size_t>(num_leaves) * static_cast<size_t>(ct) * 4ULL * sizeof(float);
      EnsureSharedBuffer(metal_->dev, metal_->refit_sums, sums_bytes);
      const RefitParamsHost rp{
          static_cast<uint32_t>(num_leaves),
          static_cast<uint32_t>(ct),
          static_cast<uint32_t>(stride),
          single_implicit ? 1u : 0u,
          g_base_elem,
          h_base_elem,
          0u,
          0u};
      id<MTLCommandBuffer> cb = [metal_->queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
      if (cb == nil || enc == nil) return false;
      [enc setComputePipelineState:metal_->pso_refit_full_leaves];
      [enc setBuffer:g_buf offset:0 atIndex:0];
      [enc setBuffer:h_buf offset:0 atIndex:1];
      [enc setBuffer:(metal_->indices_a != nil ? metal_->indices_a : metal_->refit_sums) offset:0 atIndex:2];
      [enc setBytes:ranges.data() length:ranges.size() * sizeof(LeafRangeU32) atIndex:3];
      [enc setBuffer:metal_->refit_sums offset:0 atIndex:4];
      [enc setBytes:&rp length:sizeof(rp) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(ct),
                                            static_cast<NSUInteger>(num_leaves), 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if ([cb status] != MTLCommandBufferStatusCompleted) return false;

      const float* sums_ptr = reinterpret_cast<const float*>(metal_->refit_sums.contents);
      for (int leaf = 0; leaf < num_leaves; ++leaf) {
        const data_size_t cnt = leaf_count_[static_cast<size_t>(leaf)];
        for (int dt = 0; dt < ct; ++dt) {
          const size_t s_off = (static_cast<size_t>(leaf) * static_cast<size_t>(ct) +
                                static_cast<size_t>(dt)) * 4ULL;
          double sum_g = static_cast<double>(sums_ptr[s_off + 0]) + static_cast<double>(sums_ptr[s_off + 1]);
          double sum_h = static_cast<double>(sums_ptr[s_off + 2]) + static_cast<double>(sums_ptr[s_off + 3]);
          if (!std::isfinite(sum_g) || !std::isfinite(sum_h)) {
            compute_cpu_pair(leaf, t0 + dt, &sum_g, &sum_h);
          }
          out_vals[static_cast<size_t>(leaf) * static_cast<size_t>(full_targets) +
                   static_cast<size_t>(t0 + dt)] = finalize_leaf_output(cnt, sum_g, sum_h);
        }
      }
      return true;
    };

    auto run_staged_range = [&](int t_begin, int t_end) -> bool {
      constexpr size_t kMaxStageBytes = 32ULL << 20;
      const int max_chunk_t = std::max(1, static_cast<int>(kMaxStageBytes / std::max<size_t>(1, plane_bytes)));
      for (int t0 = t_begin; t0 < t_end; t0 += max_chunk_t) {
        const int ct = std::min(max_chunk_t, t_end - t0);
        const size_t chunk_bytes = static_cast<size_t>(ct) * plane_bytes;
        EnsureSharedBuffer(metal_->dev, metal_->refit_g, chunk_bytes);
        EnsureSharedBuffer(metal_->dev, metal_->refit_h, chunk_bytes);
        std::memcpy(metal_->refit_g.contents,
                    full_gradients + static_cast<size_t>(t0) * stride,
                    chunk_bytes);
        std::memcpy(metal_->refit_h.contents,
                    full_hessians + static_cast<size_t>(t0) * stride,
                    chunk_bytes);
        if (!dispatch_refit_chunk(metal_->refit_g, metal_->refit_h, t0, ct, 0u, 0u)) {
          return false;
        }
      }
      return true;
    };

    @autoreleasepool {
      if (t_last_nc > t_first_nc) {
        // Compute the 0..2 page-straddling head/tail targets directly on CPU (zero memcpy).
        for (int t = 0; t < t_first_nc; ++t) {
          for (int leaf = 0; leaf < num_leaves; ++leaf) {
            double sg = 0.0, sh = 0.0;
            compute_cpu_pair(leaf, t, &sg, &sh);
            out_vals[static_cast<size_t>(leaf) * static_cast<size_t>(full_targets) +
                     static_cast<size_t>(t)] = finalize_leaf_output(leaf_count_[static_cast<size_t>(leaf)], sg, sh);
          }
        }
        for (int t = t_last_nc; t < full_targets; ++t) {
          for (int leaf = 0; leaf < num_leaves; ++leaf) {
            double sg = 0.0, sh = 0.0;
            compute_cpu_pair(leaf, t, &sg, &sh);
            out_vals[static_cast<size_t>(leaf) * static_cast<size_t>(full_targets) +
                     static_cast<size_t>(t)] = finalize_leaf_output(leaf_count_[static_cast<size_t>(leaf)], sg, sh);
          }
        }

        const size_t dev_max_buf = static_cast<size_t>([metal_->dev maxBufferLength]);
        const size_t nc_cap = (dev_max_buf > 2ULL * page_size) ? (dev_max_buf - 2ULL * page_size) : (32ULL << 20);
        const int max_nc_t = std::max(1, static_cast<int>(nc_cap / std::max<size_t>(1, plane_bytes)));
        for (int t0 = t_first_nc; t0 < t_last_nc; t0 += max_nc_t) {
          const int ct = std::min(max_nc_t, t_last_nc - t0);
          const uintptr_t g_sub_lo = g_addr + static_cast<size_t>(t0) * plane_bytes;
          const uintptr_t g_sub_hi = g_addr + static_cast<size_t>(t0 + ct) * plane_bytes;
          const uintptr_t g_page_lo = g_sub_lo & ~(page_size - 1ULL);
          const uintptr_t g_page_hi = (g_sub_hi + page_size - 1ULL) & ~(page_size - 1ULL);

          const uintptr_t h_sub_lo = h_addr + static_cast<size_t>(t0) * plane_bytes;
          const uintptr_t h_sub_hi = h_addr + static_cast<size_t>(t0 + ct) * plane_bytes;
          const uintptr_t h_page_lo = h_sub_lo & ~(page_size - 1ULL);
          const uintptr_t h_page_hi = (h_sub_hi + page_size - 1ULL) & ~(page_size - 1ULL);

          id<MTLBuffer> g_nc = nil;
          id<MTLBuffer> h_nc = nil;
          if (g_page_lo >= g_aligned_start && g_page_hi <= g_aligned_end &&
              h_page_lo >= h_aligned_start && h_page_hi <= h_aligned_end &&
              g_page_hi > g_page_lo && h_page_hi > h_page_lo) {
            g_nc = [metal_->dev newBufferWithBytesNoCopy:reinterpret_cast<void*>(g_page_lo)
                                                  length:static_cast<NSUInteger>(g_page_hi - g_page_lo)
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
            h_nc = [metal_->dev newBufferWithBytesNoCopy:reinterpret_cast<void*>(h_page_lo)
                                                  length:static_cast<NSUInteger>(h_page_hi - h_page_lo)
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
          }
          if (g_nc != nil && h_nc != nil) {
            const uint32_t g_off = static_cast<uint32_t>((g_sub_lo - g_page_lo) / sizeof(float));
            const uint32_t h_off = static_cast<uint32_t>((h_sub_lo - h_page_lo) / sizeof(float));
            if (!dispatch_refit_chunk(g_nc, h_nc, t0, ct, g_off, h_off)) {
              gpu_ok = false;
              break;
            }
          } else {
            if (!run_staged_range(t0, t0 + ct)) {
              gpu_ok = false;
              break;
            }
          }
        }
      } else {
        gpu_ok = run_staged_range(0, full_targets);
      }
    }

    if (gpu_ok) {
      for (int leaf = 0; leaf < num_leaves; ++leaf) {
        for (int t = 0; t < full_targets; ++t) {
          tree->SetLeafOutput(leaf, t,
                              out_vals[static_cast<size_t>(leaf) * static_cast<size_t>(full_targets) +
                                       static_cast<size_t>(t)]);
        }
      }
      return;
    }
    Log::Warning("MetalVectorTreeLearner: GPU full-target leaf refit failed; falling back to CPU.");
  }

  std::vector<double> out_vals(total_jobs, 0.0);
#pragma omp parallel for num_threads(num_threads) schedule(static) if (total_jobs >= 4 && num_data_ >= 256)
  for (int64_t job = 0; job < static_cast<int64_t>(total_jobs); ++job) {
    const int leaf = static_cast<int>(job / static_cast<int64_t>(full_targets));
    const int t = static_cast<int>(job % static_cast<int64_t>(full_targets));
    double sum_g = 0.0;
    double sum_h = 0.0;
    compute_cpu_pair(leaf, t, &sum_g, &sum_h);
    out_vals[static_cast<size_t>(job)] = finalize_leaf_output(leaf_count_[static_cast<size_t>(leaf)], sum_g, sum_h);
  }

  for (int leaf = 0; leaf < num_leaves; ++leaf) {
    for (int t = 0; t < full_targets; ++t) {
      tree->SetLeafOutput(leaf, t,
                          out_vals[static_cast<size_t>(leaf) * static_cast<size_t>(full_targets) +
                                   static_cast<size_t>(t)]);
    }
  }
}

Tree* MetalVectorTreeLearner::Train(const score_t* gradients, const score_t* hessians,
                                    bool is_first_tree) {
  (void)is_first_tree;
  const vector_leaf_cpu::VectorLeafPlan plan =
      vector_leaf_cpu::ResolvePlan(config_, LabelMetadata(), trainable_targets_);
  const int T = plan.full_targets;
  const int K = plan.sketch_targets;
  CHECK_GT(T, 1);
  CHECK_GE(K, 2);
  CHECK_LE(K, 16);
  if (plan.labels_differ) {
    Log::Fatal("tree_mode=vector_leaf with %s is not supported with device_type=metal yet. Use tree_mode=scalar, or "
               "device_type=cpu.",
               LabelMetadata().label_missing() != nullptr ? "labels missing in different rows for different targets"
                                                          : ("objective=" + config_->objective).c_str());
  }

  const data_size_t n_used = (used_data_indices_ != nullptr) ? used_data_count_ : num_data_;
  const int max_leaves = config_->num_leaves;
  const uint32_t root_blocks =
      (n_used > 0)
          ? std::min(kMaxVecHistBlocks, std::max<uint32_t>(1u, static_cast<uint32_t>(n_used) / 4096u))
          : 1u;

  const bool can_use_gpu_static =
      !has_wide_features_ &&
      gpu_num_features_ > 0 &&
      n_used > 0 &&
      n_used <= kMaxVecI32Rows &&
      max_leaves >= 2 &&
      max_leaves <= kMaxVecDeviceLeaves;

  if (!can_use_gpu_static) {
    if (!warned_cpu_fallback_ && n_used > 0 && gpu_num_features_ > 0) {
      warned_cpu_fallback_ = true;
      const char* reason = has_wide_features_
                               ? "features with >256 bins"
                               : (n_used > kMaxVecI32Rows
                                      ? "row count > 2M"
                                      : (max_leaves > kMaxVecDeviceLeaves
                                             ? "num_leaves > 256"
                                             : "num_leaves < 2"));
      Log::Warning("MetalVectorTreeLearner: falling back to CPU vector-leaf learner (%s).", reason);
    }
    last_tree_used_cpu_fallback_ = true;
    return SerialTreeLearner::TrainVectorLeaf(gradients, hessians);
  }

  if (has_next_tree_feature_sample_) {
    col_sampler_.SetByTreeSample(next_tree_feature_sample_);
    has_next_tree_feature_sample_ = false;
  } else {
    col_sampler_.ResetByTree();
  }

  const auto& feat_used = col_sampler_.is_feature_used_bytree();
  std::vector<uint32_t> active_gpu_feats;
  std::vector<uint32_t> num_act_indices;
  std::vector<uint32_t> cat_act_indices;
  active_gpu_feats.reserve(gpu_num_features_);
  for (int f = 0; f < num_features_; ++f) {
    if (feat_used[static_cast<size_t>(f)] != 0) {
      const int32_t gf = feat_to_gpu_[static_cast<size_t>(f)];
      if (gf >= 0) {
        const uint32_t act_idx = static_cast<uint32_t>(active_gpu_feats.size());
        active_gpu_feats.push_back(static_cast<uint32_t>(gf));
        if (train_data_->FeatureBinMapper(f)->bin_type() == BinType::CategoricalBin) {
          cat_act_indices.push_back(act_idx);
        } else {
          num_act_indices.push_back(act_idx);
        }
      }
    }
  }

  const uint32_t num_active = static_cast<uint32_t>(active_gpu_feats.size());
  const size_t per_slot_feat_bytes = 256ULL * static_cast<size_t>(K + 1) * sizeof(int32_t);
  const size_t est_hist_bytes =
      static_cast<size_t>(std::max(1, max_leaves)) *
      static_cast<size_t>(num_active) * per_slot_feat_bytes;
  const size_t est_partial_bytes =
      static_cast<size_t>(num_active) *
      static_cast<size_t>(root_blocks) * per_slot_feat_bytes;
  if (est_hist_bytes + est_partial_bytes > kMaxVecHistBytes) {
    if (!warned_cpu_fallback_) {
      warned_cpu_fallback_ = true;
      Log::Warning("MetalVectorTreeLearner: falling back to CPU vector-leaf learner "
                   "(histogram + partial buffer exceeds 256 MiB for %u sampled features).",
                   num_active);
    }
    // Preserve already-sampled ColSampler positions so CPU fallback does not consume an extra RNG draw
    // and maps identically through valid_feature_indices_ even under EFB bundling or feature masks.
    SetNextTreeFeatureSample(col_sampler_.used_feature_indices());
    last_tree_used_cpu_fallback_ = true;
    return SerialTreeLearner::TrainVectorLeaf(gradients, hessians);
  }
  last_tree_used_cpu_fallback_ = false;

  std::unique_ptr<Tree> tree(new Tree(max_leaves, false, false, T));

  const bool has_bag = (used_data_indices_ != nullptr);
  leaf_begin_.assign(static_cast<size_t>(max_leaves), 0);
  leaf_count_.assign(static_cast<size_t>(max_leaves), 0);
  leaf_begin_[0] = 0;
  leaf_count_[0] = n_used;
  root_implicit_iota_ = !has_bag;
  if (has_bag) {
    std::memcpy(metal_->indices_a_ptr, used_data_indices_,
                static_cast<size_t>(n_used) * sizeof(data_size_t));
  }

  if (num_active == 0) {
    if (plan.needs_full_refit ||
        (config_->use_quantized_grad && config_->quant_train_renew_leaf)) {
      RefitFullVectorLeavesMetal(tree.get(), gradients, hessians, T);
      tree->RecomputeInternalValuesFromLeaves();
    }
    return tree.release();
  }

  {
    auto* fm = reinterpret_cast<MetalVecFeatMeta*>(metal_->feat_meta.contents);
    const bool has_contri = !config_->feature_contri.empty();
    for (uint32_t gf = 0; gf < gpu_num_features_; ++gf) {
      const int real_f = static_cast<int>(fm[gf].real_feat);
      fm[gf].penalty = (has_contri && static_cast<size_t>(real_f) < config_->feature_contri.size())
                           ? static_cast<float>(config_->feature_contri[static_cast<size_t>(real_f)])
                           : 1.0f;
    }
  }

  if (plan.sketch_method == vector_leaf_cpu::SketchMethod::kTopK && root_implicit_iota_) {
    EnsureRootIndicesMaterialized();
  }
  const data_size_t* root_idx_for_sketch = has_bag ? used_data_indices_ : metal_->indices_a_ptr;

  std::vector<score_t> sketch_hess_buf;
  std::vector<score_t> sketch_grad_buf;
  std::vector<double> plane_scales;
  std::vector<int> plane_hessian;
  const score_t* sketch_grad = nullptr;
  const score_t* shared_hess = nullptr;
  const uint64_t saved_sketch_iter = vec_sketch_iter_;
  vector_leaf_cpu::PrepareSketch(plan, config_, gradients, hessians,
                                 root_idx_for_sketch, n_used, num_data_,
                                 &vec_sketch_iter_, &sketch_hess_buf, &sketch_grad_buf,
                                 &plane_scales, &plane_hessian,
                                 &sketch_grad, &shared_hess);

  quant_hessian_ridge_ = 0.0;
  if (config_->use_quantized_grad && num_data_ > 0) {
    if (cpu_quantizer_ == nullptr) {
      ConfigureCpuQuantizer(is_constant_hessian_, /*preserve_state=*/false);
    }
    const bool is_bagged = (n_used < num_data_);
    const bool const_hess =
        !plan.varying_hessian && is_constant_hessian_ &&
        train_data_->metadata().weights() == nullptr;
    const size_t stride = static_cast<size_t>(num_data_);
    cpu_quant_gradients_.resize(static_cast<size_t>(K) * stride);
    cpu_quant_hessians_.resize(stride);
    for (int k = 0; k < K; ++k) {
      cpu_quantizer_->DiscretizePlane(
          num_data_,
          sketch_grad + static_cast<size_t>(k) * stride,
          shared_hess,
          is_bagged ? root_idx_for_sketch : nullptr,
          is_bagged ? n_used : 0,
          const_hess,
          /*copy_hess=*/(k > 0),
          cpu_quant_gradients_.data() + static_cast<size_t>(k) * stride,
          (k == 0) ? cpu_quant_hessians_.data() : nullptr,
          /*ef_slot_id=*/k);
    }
    sketch_grad = cpu_quant_gradients_.data();
    shared_hess = cpu_quant_hessians_.data();
    quant_hessian_ridge_ = ComputeCpuQuantHessianRidge(is_bagged, const_hess);
  }

  const size_t data_stride = static_cast<size_t>(num_data_);
  const uint32_t P = static_cast<uint32_t>(K + 1);
  const int nthreads = std::max(1, OMP_NUM_THREADS());

  double max_abs_g[kMaxVecK] = {};
  double sum_abs_g[kMaxVecK] = {};
  double max_abs_h = 0.0;
  double sum_abs_h = 0.0;
  double first_h = static_cast<double>(shared_hess[has_bag ? used_data_indices_[0] : 0]);
  bool all_h_equal = (first_h > 0.0);

  std::vector<double> t_sum_h(static_cast<size_t>(nthreads), 0.0);
  std::vector<double> t_max_h(static_cast<size_t>(nthreads), 0.0);
  std::vector<uint8_t> t_eq_h(static_cast<size_t>(nthreads), 1u);
  std::vector<double> t_sum_g(static_cast<size_t>(nthreads) * kMaxVecK, 0.0);
  std::vector<double> t_max_g(static_cast<size_t>(nthreads) * kMaxVecK, 0.0);

#pragma omp parallel num_threads(nthreads) if (n_used >= 2048)
  {
    const int tid = omp_get_thread_num();
    const int nt = omp_get_num_threads();
    const data_size_t s = static_cast<data_size_t>((static_cast<int64_t>(tid) * n_used) / nt);
    const data_size_t e = static_cast<data_size_t>((static_cast<int64_t>(tid + 1) * n_used) / nt);
    double lh_sum = 0.0, lh_max = 0.0;
    bool leq = all_h_equal;
    double lg_sum[kMaxVecK] = {};
    double lg_max[kMaxVecK] = {};

    for (data_size_t i = s; i < e; ++i) {
      const data_size_t row = has_bag ? used_data_indices_[i] : i;
      const double h = static_cast<double>(shared_hess[row]);
      const double ah = std::fabs(h);
      lh_sum += ah;
      if (ah > lh_max) lh_max = ah;
      if (leq && h != first_h) leq = false;
      for (int k = 0; k < K; ++k) {
        const double ag = std::fabs(static_cast<double>(
            sketch_grad[static_cast<size_t>(k) * data_stride + static_cast<size_t>(row)]));
        lg_sum[k] += ag;
        if (ag > lg_max[k]) lg_max[k] = ag;
      }
    }
    t_sum_h[static_cast<size_t>(tid)] = lh_sum;
    t_max_h[static_cast<size_t>(tid)] = lh_max;
    t_eq_h[static_cast<size_t>(tid)] = leq ? 1u : 0u;
    for (int k = 0; k < K; ++k) {
      t_sum_g[static_cast<size_t>(tid) * kMaxVecK + static_cast<size_t>(k)] = lg_sum[k];
      t_max_g[static_cast<size_t>(tid) * kMaxVecK + static_cast<size_t>(k)] = lg_max[k];
    }
  }
  for (int t = 0; t < nthreads; ++t) {
    sum_abs_h += t_sum_h[static_cast<size_t>(t)];
    if (t_max_h[static_cast<size_t>(t)] > max_abs_h) max_abs_h = t_max_h[static_cast<size_t>(t)];
    if (t_eq_h[static_cast<size_t>(t)] == 0u) all_h_equal = false;
    for (int k = 0; k < K; ++k) {
      sum_abs_g[k] += t_sum_g[static_cast<size_t>(t) * kMaxVecK + static_cast<size_t>(k)];
      const double mg = t_max_g[static_cast<size_t>(t) * kMaxVecK + static_cast<size_t>(k)];
      if (mg > max_abs_g[k]) max_abs_g[k] = mg;
    }
  }

  constexpr double kSafeI32Budget = 1.9e9;
  constexpr double kMaxSingleRowQ = 5.0e8;
  const double row_budget = std::max(1.0, kSafeI32Budget - 0.5 * static_cast<double>(n_used));

  double scale_h = 1.0;
  double inv_scale_h = 1.0;
  if (all_h_equal && first_h > 0.0) {
    scale_h = 1.0 / first_h;
    inv_scale_h = first_h;
  } else if (sum_abs_h > 0.0 && max_abs_h > 0.0) {
    scale_h = std::min(row_budget / sum_abs_h, kMaxSingleRowQ / max_abs_h);
    inv_scale_h = 1.0 / scale_h;
  }

  double scale_g[kMaxVecK] = {};
  double inv_scale_g[kMaxVecK] = {};
  for (int k = 0; k < K; ++k) {
    if (sum_abs_g[k] > 0.0 && max_abs_g[k] > 0.0) {
      scale_g[k] = std::min(row_budget / sum_abs_g[k], kMaxSingleRowQ / max_abs_g[k]);
      inv_scale_g[k] = 1.0 / scale_g[k];
    } else {
      scale_g[k] = 1.0;
      inv_scale_g[k] = 1.0;
    }
  }

  int64_t root_sum_h_q = 0;
  int64_t root_sum_g_q[kMaxVecK] = {};
  const uint32_t max_tiles = static_cast<uint32_t>((static_cast<size_t>(n_used) + kVecPartTileSize - 1ULL) / kVecPartTileSize);
  const uint32_t num_active_num = static_cast<uint32_t>(num_act_indices.size());
  const uint32_t num_active_cat = static_cast<uint32_t>(cat_act_indices.size());
  const double eff_lambda_l2 = config_->lambda_l2 + quant_hessian_ridge_;

  // Guard GPU float32/double-double split-gain arithmetic (dd_sqr, dd_mul, dd_inv) against
  // float overflow/underflow for extreme target/Hessian scales (e.g., +/-1e17 targets).
  // Power-of-2 gradient normalization keeps |sum_g * g_norm| in [1, 2) with zero rounding error;
  // if Hessians, cross-target dynamic range, or scaled min_gain_to_split still exceed safe float32
  // range, fall back cleanly to CPU fp64 TrainVectorLeaf without double-advancing RNG state.
  double max_sum_abs_g = 0.0;
  bool numeric_safe = std::isfinite(sum_abs_h) && std::isfinite(max_abs_h) &&
                      std::isfinite(inv_scale_h) && std::isfinite(eff_lambda_l2) &&
                      sum_abs_h <= 1.0e28 && (sum_abs_h == 0.0 || sum_abs_h >= 1.0e-28) &&
                      inv_scale_h <= 1.0e28 && inv_scale_h >= 1.0e-28 &&
                      eff_lambda_l2 <= 1.0e28 && config_->cat_l2 <= 1.0e28 &&
                      config_->cat_smooth <= 1.0e28;
  for (int k = 0; k < K; ++k) {
    if (!std::isfinite(sum_abs_g[k]) || !std::isfinite(max_abs_g[k]) || !std::isfinite(inv_scale_g[k])) {
      numeric_safe = false;
    }
    if (sum_abs_g[k] > max_sum_abs_g) {
      max_sum_abs_g = sum_abs_g[k];
    }
  }

  double g_norm = 1.0;
  if (numeric_safe && max_sum_abs_g > 0.0) {
    const double min_denom_est = std::max(eff_lambda_l2 + config_->min_sum_hessian_in_leaf, 1.0e-15);
    const bool need_norm = (max_sum_abs_g > 1.0e9) || (max_sum_abs_g < 1.0e-9) ||
                           ((max_sum_abs_g * max_sum_abs_g) / min_denom_est > 1.0e24);
    if (need_norm) {
      g_norm = std::ldexp(1.0, -std::ilogb(max_sum_abs_g));
    }
    const double g_norm_sq = g_norm * g_norm;
    const double scaled_min_gain = config_->min_gain_to_split * g_norm_sq;
    const double max_norm_g = max_sum_abs_g * g_norm;
    if (!std::isfinite(g_norm) || g_norm <= 0.0 || !std::isfinite(g_norm_sq) || g_norm_sq <= 0.0 ||
        !std::isfinite(scaled_min_gain) ||
        (config_->min_gain_to_split > 0.0 && (scaled_min_gain < 1.0e-28 || scaled_min_gain > 1.0e28)) ||
        (max_norm_g * max_norm_g) / min_denom_est > 1.0e28) {
      numeric_safe = false;
    }
    for (int k = 0; k < K && numeric_safe; ++k) {
      if (sum_abs_g[k] > 0.0) {
        const double inv_sg_norm = inv_scale_g[k] * g_norm;
        if (!std::isfinite(inv_sg_norm) || inv_sg_norm < 1.0e-28 || inv_sg_norm > 1.0e28) {
          numeric_safe = false;
        }
      }
    }
  }

  if (!numeric_safe) {
    if (!warned_cpu_fallback_) {
      warned_cpu_fallback_ = true;
      Log::Warning("MetalVectorTreeLearner: falling back to CPU vector-leaf learner "
                   "(gradient/hessian scale outside safe GPU float32 split-gain range).");
    }
    // Preserve already-sampled features and sketch iteration counter so CPU fallback does not
    // consume an extra RNG draw.
    SetNextTreeFeatureSample(col_sampler_.used_feature_indices());
    vec_sketch_iter_ = saved_sketch_iter;
    last_tree_used_cpu_fallback_ = true;
    return SerialTreeLearner::TrainVectorLeaf(gradients, hessians);
  }
  const double g_norm_sq = g_norm * g_norm;

  @autoreleasepool {
    const size_t gh_bytes = static_cast<size_t>(n_used) * static_cast<size_t>(P) * sizeof(int32_t);
    EnsureSharedBuffer(metal_->dev, metal_->gh_a, gh_bytes);
    EnsurePrivateBuffer(metal_->dev, metal_->gh_b, gh_bytes);
    metal_->gh_a_ptr = reinterpret_cast<int32_t*>(metal_->gh_a.contents);

    EnsureSharedBuffer(metal_->dev, metal_->active_feats, static_cast<size_t>(num_active) * sizeof(uint32_t));
    std::memcpy(metal_->active_feats.contents, active_gpu_feats.data(),
                static_cast<size_t>(num_active) * sizeof(uint32_t));
    EnsureSharedBuffer(metal_->dev, metal_->num_act_indices,
                       static_cast<size_t>(std::max<uint32_t>(1u, num_active_num)) * sizeof(uint32_t));
    if (num_active_num > 0) {
      std::memcpy(metal_->num_act_indices.contents, num_act_indices.data(),
                  static_cast<size_t>(num_active_num) * sizeof(uint32_t));
    }
    EnsureSharedBuffer(metal_->dev, metal_->cat_act_indices,
                       static_cast<size_t>(std::max<uint32_t>(1u, num_active_cat)) * sizeof(uint32_t));
    if (num_active_cat > 0) {
      std::memcpy(metal_->cat_act_indices.contents, cat_act_indices.data(),
                  static_cast<size_t>(num_active_cat) * sizeof(uint32_t));
    }

    const size_t hist_bytes =
        static_cast<size_t>(max_leaves) * static_cast<size_t>(num_active) * 256ULL * static_cast<size_t>(P) * sizeof(int32_t);
    const size_t partial_bytes =
        static_cast<size_t>(num_active) * static_cast<size_t>(root_blocks) * 256ULL * static_cast<size_t>(P) * sizeof(int32_t);
    EnsurePrivateBuffer(metal_->dev, metal_->hist_buf, hist_bytes);
    EnsurePrivateBuffer(metal_->dev, metal_->partial_buf, partial_bytes);
    EnsurePrivateBuffer(metal_->dev, metal_->feat_splits, 2ULL * static_cast<size_t>(num_active) * sizeof(MetalVecFeatSplit));
    EnsureSharedBuffer(metal_->dev, metal_->leaf_best, static_cast<size_t>(max_leaves) * sizeof(MetalVecFeatSplit));
    EnsureSharedBuffer(metal_->dev, metal_->leaf_states, static_cast<size_t>(max_leaves) * sizeof(MetalVecLeafState));
    EnsureSharedBuffer(metal_->dev, metal_->ctrl, sizeof(MetalVecTreeCtrl));
    EnsurePrivateBuffer(metal_->dev, metal_->part_task, sizeof(MetalVecPartTask));
    EnsurePrivateBuffer(metal_->dev, metal_->part_tiles, static_cast<size_t>(std::max<uint32_t>(1u, max_tiles)) * sizeof(MetalVecPartTile));
    EnsurePrivateBuffer(metal_->dev, metal_->part_bitmask, static_cast<size_t>(std::max<uint32_t>(1u, max_tiles)) * 64ULL * sizeof(uint32_t));
    EnsureSharedBuffer(metal_->dev, metal_->split_records, static_cast<size_t>(max_leaves) * sizeof(MetalVecSplitRecord));
    EnsurePrivateBuffer(metal_->dev, metal_->indirect_args, 8ULL * sizeof(MetalVecIndirectArgs));

    int32_t* gh_dst = metal_->gh_a_ptr;
    std::vector<int64_t> t_qh(static_cast<size_t>(nthreads), 0);
    std::vector<int64_t> t_qg(static_cast<size_t>(nthreads) * kMaxVecK, 0);

#pragma omp parallel num_threads(nthreads) if (n_used >= 2048)
    {
      const int tid = omp_get_thread_num();
      const int nt = omp_get_num_threads();
      const data_size_t s = static_cast<data_size_t>((static_cast<int64_t>(tid) * n_used) / nt);
      const data_size_t e = static_cast<data_size_t>((static_cast<int64_t>(tid + 1) * n_used) / nt);
      int64_t l_qh = 0;
      int64_t l_qg[kMaxVecK] = {};
      for (data_size_t i = s; i < e; ++i) {
        const data_size_t row = has_bag ? used_data_indices_[i] : i;
        int32_t* out = gh_dst + static_cast<size_t>(i) * static_cast<size_t>(P);
        const double hs = static_cast<double>(shared_hess[row]) * scale_h;
        const int32_t qh = all_h_equal ? 1 : static_cast<int32_t>(hs >= 0.0 ? (hs + 0.5) : (hs - 0.5));
        out[0] = qh;
        l_qh += qh;
        for (int k = 0; k < K; ++k) {
          const double gs = static_cast<double>(
              sketch_grad[static_cast<size_t>(k) * data_stride + static_cast<size_t>(row)]) * scale_g[k];
          const int32_t qg = static_cast<int32_t>(gs >= 0.0 ? (gs + 0.5) : (gs - 0.5));
          out[1 + k] = qg;
          l_qg[k] += qg;
        }
      }
      t_qh[static_cast<size_t>(tid)] = l_qh;
      for (int k = 0; k < K; ++k) {
        t_qg[static_cast<size_t>(tid) * kMaxVecK + static_cast<size_t>(k)] = l_qg[k];
      }
    }
    for (int t = 0; t < nthreads; ++t) {
      root_sum_h_q += t_qh[static_cast<size_t>(t)];
      for (int k = 0; k < K; ++k) {
        root_sum_g_q[k] += t_qg[static_cast<size_t>(t) * kMaxVecK + static_cast<size_t>(k)];
      }
    }

    auto* lst = reinterpret_cast<MetalVecLeafState*>(metal_->leaf_states.contents);
    std::memset(lst, 0, sizeof(MetalVecLeafState));
    lst[0].begin = 0u;
    lst[0].count = static_cast<uint32_t>(n_used);
    lst[0].hist_slot = 0u;
    lst[0].depth = 0u;
    lst[0].buf_parity = 0u;
    lst[0].implicit_iota = root_implicit_iota_ ? 1u : 0u;
    lst[0].sum_h_q = root_sum_h_q;
    for (int k = 0; k < K; ++k) {
      lst[0].sum_g_q[k] = root_sum_g_q[k];
    }

    auto* lb = reinterpret_cast<MetalVecFeatSplit*>(metal_->leaf_best.contents);
    lb[0].valid = 0u;
    lb[0].gain_hi = -1e38f;
    lb[0].gain_lo = 0.0f;

    auto* ctrl = reinterpret_cast<MetalVecTreeCtrl*>(metal_->ctrl.contents);
    std::memset(ctrl, 0, sizeof(MetalVecTreeCtrl));
    ctrl->num_leaves = 1u;
    ctrl->max_leaves = static_cast<uint32_t>(max_leaves);
    ctrl->active_small_leaf = 0u;
    ctrl->active_small_slot = 0u;
    ctrl->active_blocks = root_blocks;
    ctrl->active_num_eval = 1u;
    ctrl->eval_leaf_ids[0] = 0u;
    ctrl->active_do_sub = 0u;

    MetalVecConfig vcfg{};
    vcfg.K = static_cast<uint32_t>(K);
    vcfg.P = P;
    vcfg.N_pad = n_pad_;
    vcfg.num_active = num_active;
    vcfg.num_active_num = num_active_num;
    vcfg.num_active_cat = num_active_cat;
    vcfg.max_depth = static_cast<uint32_t>(std::max(0, config_->max_depth));
    vcfg.min_data_in_leaf = static_cast<uint32_t>(std::max(1, config_->min_data_in_leaf));
    vcfg.max_cat_to_onehot = static_cast<uint32_t>(std::max(0, config_->max_cat_to_onehot));
    vcfg.max_cat_threshold = static_cast<uint32_t>(std::max(1, config_->max_cat_threshold));
    vcfg.min_data_per_group = static_cast<uint32_t>(std::max(1, config_->min_data_per_group));
    vcfg.max_hist_blocks = root_blocks;
    DoubleToDD(inv_scale_h, &vcfg.inv_scale_h_hi, &vcfg.inv_scale_h_lo);
    vcfg.lambda_l2 = static_cast<float>(eff_lambda_l2);
    vcfg.cat_l2 = static_cast<float>(config_->cat_l2);
    vcfg.cat_smooth = static_cast<float>(config_->cat_smooth);
    vcfg.min_sum_hessian = static_cast<float>(config_->min_sum_hessian_in_leaf);
    vcfg.min_gain_to_split = static_cast<float>(config_->min_gain_to_split * g_norm_sq);
    for (int k = 0; k < K; ++k) {
      DoubleToDD(inv_scale_g[k] * g_norm, &vcfg.inv_scale_g_hi[k], &vcfg.inv_scale_g_lo[k]);
    }

    id<MTLCommandBuffer> cb = [metal_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    const NSUInteger tg_hist_bytes = static_cast<NSUInteger>(256u * P * sizeof(int32_t));
    const NSUInteger tg_prefix_g_bytes = static_cast<NSUInteger>(256u * static_cast<uint32_t>(K) * sizeof(int32_t));

    const bool root_splittable = (n_used >= 2 * config_->min_data_in_leaf);
    if (root_splittable) {
      // --- Root Step: build root histogram + evaluate splits ---
      [enc setComputePipelineState:metal_->pso_hist_build];
      [enc setBuffer:metal_->col_bins offset:0 atIndex:0];
      [enc setBuffer:metal_->indices_a offset:0 atIndex:1];
      [enc setBuffer:metal_->indices_b offset:0 atIndex:2];
      [enc setBuffer:metal_->gh_a offset:0 atIndex:3];
      [enc setBuffer:metal_->gh_b offset:0 atIndex:4];
      [enc setBuffer:metal_->active_feats offset:0 atIndex:5];
      [enc setBuffer:metal_->feat_meta offset:0 atIndex:6];
      [enc setBuffer:metal_->leaf_states offset:0 atIndex:7];
      [enc setBuffer:metal_->ctrl offset:0 atIndex:8];
      [enc setBuffer:metal_->hist_buf offset:0 atIndex:9];
      [enc setBuffer:metal_->partial_buf offset:0 atIndex:10];
      [enc setBytes:&vcfg length:sizeof(vcfg) atIndex:11];
      [enc setThreadgroupMemoryLength:tg_hist_bytes atIndex:0];
      [enc dispatchThreadgroups:MTLSizeMake(num_active * root_blocks, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      if (num_active_cat == 0u) {
        [enc setComputePipelineState:metal_->pso_reduce_sub_split_num];
        [enc setBuffer:metal_->hist_buf offset:0 atIndex:0];
        [enc setBuffer:metal_->partial_buf offset:0 atIndex:1];
        [enc setBuffer:metal_->active_feats offset:0 atIndex:2];
        [enc setBuffer:metal_->num_act_indices offset:0 atIndex:3];
        [enc setBuffer:metal_->feat_meta offset:0 atIndex:4];
        [enc setBuffer:metal_->leaf_states offset:0 atIndex:5];
        [enc setBuffer:metal_->ctrl offset:0 atIndex:6];
        [enc setBuffer:metal_->feat_splits offset:0 atIndex:7];
        [enc setBytes:&vcfg length:sizeof(vcfg) atIndex:8];
        [enc setThreadgroupMemoryLength:tg_prefix_g_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(num_active_num, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      } else {
        if (root_blocks > 1u) {
          [enc setComputePipelineState:metal_->pso_hist_reduce];
          [enc setBuffer:metal_->active_feats offset:0 atIndex:0];
          [enc setBuffer:metal_->feat_meta offset:0 atIndex:1];
          [enc setBuffer:metal_->ctrl offset:0 atIndex:2];
          [enc setBuffer:metal_->partial_buf offset:0 atIndex:3];
          [enc setBuffer:metal_->hist_buf offset:0 atIndex:4];
          [enc setBytes:&vcfg length:sizeof(vcfg) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(num_active, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (num_active_num > 0u) {
          [enc setComputePipelineState:metal_->pso_split_num];
          [enc setBuffer:metal_->hist_buf offset:0 atIndex:0];
          [enc setBuffer:metal_->active_feats offset:0 atIndex:1];
          [enc setBuffer:metal_->num_act_indices offset:0 atIndex:2];
          [enc setBuffer:metal_->feat_meta offset:0 atIndex:3];
          [enc setBuffer:metal_->leaf_states offset:0 atIndex:4];
          [enc setBuffer:metal_->ctrl offset:0 atIndex:5];
          [enc setBuffer:metal_->feat_splits offset:0 atIndex:6];
          [enc setBytes:&vcfg length:sizeof(vcfg) atIndex:7];
          [enc setThreadgroupMemoryLength:tg_prefix_g_bytes atIndex:0];
          [enc dispatchThreadgroups:MTLSizeMake(num_active_num, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc setComputePipelineState:metal_->pso_split_cat];
        [enc setBuffer:metal_->hist_buf offset:0 atIndex:0];
        [enc setBuffer:metal_->active_feats offset:0 atIndex:1];
        [enc setBuffer:metal_->cat_act_indices offset:0 atIndex:2];
        [enc setBuffer:metal_->feat_meta offset:0 atIndex:3];
        [enc setBuffer:metal_->leaf_states offset:0 atIndex:4];
        [enc setBuffer:metal_->ctrl offset:0 atIndex:5];
        [enc setBuffer:metal_->feat_splits offset:0 atIndex:6];
        [enc setBytes:&vcfg length:sizeof(vcfg) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(num_active_cat, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }

      // --- Selective Leaf-Wise Split Loop (fused reduce+pick+small-part & fused reduce+sub+split) ---
      const int num_steps = (max_leaves - 1) + 2;
      for (int step = 0; step < num_steps; ++step) {
        // 1. Fused reduce feat_splits -> leaf_best, pick best leaf, and partition in-TG if count <= 8192!
        [enc setComputePipelineState:metal_->pso_reduce_pick_part];
        [enc setBuffer:metal_->col_bins offset:0 atIndex:0];
        [enc setBuffer:metal_->indices_a offset:0 atIndex:1];
        [enc setBuffer:metal_->indices_b offset:0 atIndex:2];
        [enc setBuffer:metal_->gh_a offset:0 atIndex:3];
        [enc setBuffer:metal_->gh_b offset:0 atIndex:4];
        [enc setBuffer:metal_->feat_splits offset:0 atIndex:5];
        [enc setBuffer:metal_->ctrl offset:0 atIndex:6];
        [enc setBuffer:metal_->leaf_states offset:0 atIndex:7];
        [enc setBuffer:metal_->leaf_best offset:0 atIndex:8];
        [enc setBuffer:metal_->feat_meta offset:0 atIndex:9];
        [enc setBuffer:metal_->part_task offset:0 atIndex:10];
        [enc setBuffer:metal_->split_records offset:0 atIndex:11];
        [enc setBuffer:metal_->indirect_args offset:0 atIndex:12];
        [enc setBytes:&vcfg length:sizeof(vcfg) atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 2-4. Large-leaf multi-TG partition (skipped via 0-TG indirect dispatch when count <= 8192!)
        if (n_used > static_cast<data_size_t>(kVecSmallPartLimit)) {
          [enc setComputePipelineState:metal_->pso_part_count];
          [enc setBuffer:metal_->col_bins offset:0 atIndex:0];
          [enc setBuffer:metal_->indices_a offset:0 atIndex:1];
          [enc setBuffer:metal_->indices_b offset:0 atIndex:2];
          [enc setBuffer:metal_->part_task offset:0 atIndex:3];
          [enc setBuffer:metal_->part_tiles offset:0 atIndex:4];
          [enc setBuffer:metal_->part_bitmask offset:0 atIndex:5];
          [enc setBytes:&vcfg length:sizeof(vcfg) atIndex:6];
          [enc dispatchThreadgroupsWithIndirectBuffer:metal_->indirect_args
                                 indirectBufferOffset:0 * sizeof(MetalVecIndirectArgs)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

          [enc setComputePipelineState:metal_->pso_part_scan];
          [enc setBuffer:metal_->ctrl offset:0 atIndex:0];
          [enc setBuffer:metal_->leaf_states offset:0 atIndex:1];
          [enc setBuffer:metal_->leaf_best offset:0 atIndex:2];
          [enc setBuffer:metal_->part_task offset:0 atIndex:3];
          [enc setBuffer:metal_->part_tiles offset:0 atIndex:4];
          [enc setBuffer:metal_->split_records offset:0 atIndex:5];
          [enc setBuffer:metal_->indirect_args offset:0 atIndex:6];
          [enc setBytes:&vcfg length:sizeof(vcfg) atIndex:7];
          [enc dispatchThreadgroupsWithIndirectBuffer:metal_->indirect_args
                                 indirectBufferOffset:1 * sizeof(MetalVecIndirectArgs)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

          [enc setComputePipelineState:metal_->pso_part_scatter];
          [enc setBuffer:metal_->indices_a offset:0 atIndex:0];
          [enc setBuffer:metal_->indices_b offset:0 atIndex:1];
          [enc setBuffer:metal_->gh_a offset:0 atIndex:2];
          [enc setBuffer:metal_->gh_b offset:0 atIndex:3];
          [enc setBuffer:metal_->part_task offset:0 atIndex:4];
          [enc setBuffer:metal_->part_tiles offset:0 atIndex:5];
          [enc setBuffer:metal_->part_bitmask offset:0 atIndex:6];
          [enc setBytes:&vcfg length:sizeof(vcfg) atIndex:7];
          [enc dispatchThreadgroupsWithIndirectBuffer:metal_->indirect_args
                                 indirectBufferOffset:2 * sizeof(MetalVecIndirectArgs)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 5. Build smaller child histogram (indirect slot 3)
        [enc setComputePipelineState:metal_->pso_hist_build];
        [enc setBuffer:metal_->col_bins offset:0 atIndex:0];
        [enc setBuffer:metal_->indices_a offset:0 atIndex:1];
        [enc setBuffer:metal_->indices_b offset:0 atIndex:2];
        [enc setBuffer:metal_->gh_a offset:0 atIndex:3];
        [enc setBuffer:metal_->gh_b offset:0 atIndex:4];
        [enc setBuffer:metal_->active_feats offset:0 atIndex:5];
        [enc setBuffer:metal_->feat_meta offset:0 atIndex:6];
        [enc setBuffer:metal_->leaf_states offset:0 atIndex:7];
        [enc setBuffer:metal_->ctrl offset:0 atIndex:8];
        [enc setBuffer:metal_->hist_buf offset:0 atIndex:9];
        [enc setBuffer:metal_->partial_buf offset:0 atIndex:10];
        [enc setBytes:&vcfg length:sizeof(vcfg) atIndex:11];
        [enc setThreadgroupMemoryLength:tg_hist_bytes atIndex:0];
        [enc dispatchThreadgroupsWithIndirectBuffer:metal_->indirect_args
                               indirectBufferOffset:3 * sizeof(MetalVecIndirectArgs)
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (num_active_cat == 0u) {
          // 6. Fused reduce + subtract + split eval for BOTH children in 1 dispatch (indirect slot 6)!
          [enc setComputePipelineState:metal_->pso_reduce_sub_split_num];
          [enc setBuffer:metal_->hist_buf offset:0 atIndex:0];
          [enc setBuffer:metal_->partial_buf offset:0 atIndex:1];
          [enc setBuffer:metal_->active_feats offset:0 atIndex:2];
          [enc setBuffer:metal_->num_act_indices offset:0 atIndex:3];
          [enc setBuffer:metal_->feat_meta offset:0 atIndex:4];
          [enc setBuffer:metal_->leaf_states offset:0 atIndex:5];
          [enc setBuffer:metal_->ctrl offset:0 atIndex:6];
          [enc setBuffer:metal_->feat_splits offset:0 atIndex:7];
          [enc setBytes:&vcfg length:sizeof(vcfg) atIndex:8];
          [enc setThreadgroupMemoryLength:tg_prefix_g_bytes atIndex:0];
          [enc dispatchThreadgroupsWithIndirectBuffer:metal_->indirect_args
                                 indirectBufferOffset:6 * sizeof(MetalVecIndirectArgs)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
          // Categorical + numerical path
          [enc setComputePipelineState:metal_->pso_hist_reduce];
          [enc setBuffer:metal_->active_feats offset:0 atIndex:0];
          [enc setBuffer:metal_->feat_meta offset:0 atIndex:1];
          [enc setBuffer:metal_->ctrl offset:0 atIndex:2];
          [enc setBuffer:metal_->partial_buf offset:0 atIndex:3];
          [enc setBuffer:metal_->hist_buf offset:0 atIndex:4];
          [enc setBytes:&vcfg length:sizeof(vcfg) atIndex:5];
          [enc dispatchThreadgroupsWithIndirectBuffer:metal_->indirect_args
                                 indirectBufferOffset:4 * sizeof(MetalVecIndirectArgs)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

          [enc setComputePipelineState:metal_->pso_hist_sub];
          [enc setBuffer:metal_->active_feats offset:0 atIndex:0];
          [enc setBuffer:metal_->feat_meta offset:0 atIndex:1];
          [enc setBuffer:metal_->ctrl offset:0 atIndex:2];
          [enc setBuffer:metal_->hist_buf offset:0 atIndex:3];
          [enc setBytes:&vcfg length:sizeof(vcfg) atIndex:4];
          [enc dispatchThreadgroupsWithIndirectBuffer:metal_->indirect_args
                                 indirectBufferOffset:5 * sizeof(MetalVecIndirectArgs)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

          if (num_active_num > 0u) {
            [enc setComputePipelineState:metal_->pso_split_num];
            [enc setBuffer:metal_->hist_buf offset:0 atIndex:0];
            [enc setBuffer:metal_->active_feats offset:0 atIndex:1];
            [enc setBuffer:metal_->num_act_indices offset:0 atIndex:2];
            [enc setBuffer:metal_->feat_meta offset:0 atIndex:3];
            [enc setBuffer:metal_->leaf_states offset:0 atIndex:4];
            [enc setBuffer:metal_->ctrl offset:0 atIndex:5];
            [enc setBuffer:metal_->feat_splits offset:0 atIndex:6];
            [enc setBytes:&vcfg length:sizeof(vcfg) atIndex:7];
            [enc setThreadgroupMemoryLength:tg_prefix_g_bytes atIndex:0];
            [enc dispatchThreadgroupsWithIndirectBuffer:metal_->indirect_args
                                   indirectBufferOffset:6 * sizeof(MetalVecIndirectArgs)
                                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }

          [enc setComputePipelineState:metal_->pso_split_cat];
          [enc setBuffer:metal_->hist_buf offset:0 atIndex:0];
          [enc setBuffer:metal_->active_feats offset:0 atIndex:1];
          [enc setBuffer:metal_->cat_act_indices offset:0 atIndex:2];
          [enc setBuffer:metal_->feat_meta offset:0 atIndex:3];
          [enc setBuffer:metal_->leaf_states offset:0 atIndex:4];
          [enc setBuffer:metal_->ctrl offset:0 atIndex:5];
          [enc setBuffer:metal_->feat_splits offset:0 atIndex:6];
          [enc setBytes:&vcfg length:sizeof(vcfg) atIndex:7];
          [enc dispatchThreadgroupsWithIndirectBuffer:metal_->indirect_args
                                 indirectBufferOffset:7 * sizeof(MetalVecIndirectArgs)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      }

      // Unify all leaf row indices back into indices_a
      [enc setComputePipelineState:metal_->pso_sync_indices];
      [enc setBuffer:metal_->ctrl offset:0 atIndex:0];
      [enc setBuffer:metal_->leaf_states offset:0 atIndex:1];
      [enc setBuffer:metal_->indices_a offset:0 atIndex:2];
      [enc setBuffer:metal_->indices_b offset:0 atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(max_leaves), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] == MTLCommandBufferStatusError) {
      NSError* err = [cb error];
      Log::Fatal("MetalVectorTreeLearner: GPU command buffer failed: %s",
                 err ? [[err localizedDescription] UTF8String] : "unknown error");
    }

    const uint32_t num_splits = ctrl->num_splits_recorded;
    if (num_splits == 0u) {
      const double root_h = static_cast<double>(root_sum_h_q) * inv_scale_h;
      if (!plan.needs_full_refit) {
        for (int t = 0; t < T; ++t) {
          const double sg = static_cast<double>(root_sum_g_q[t]) * inv_scale_g[t];
          tree->SetLeafOutput(0, t, -sg / (root_h + eff_lambda_l2));
        }
      }
    } else {
      root_implicit_iota_ = false;
      const auto* recs = reinterpret_cast<const MetalVecSplitRecord*>(metal_->split_records.contents);
      for (uint32_t s = 0; s < num_splits; ++s) {
        const MetalVecSplitRecord& r = recs[s];
        const int inner_f = static_cast<int>(r.split_inner_feat);
        const int real_f = train_data_->RealFeatureIndex(inner_f);
        const BinMapper* mapper = train_data_->FeatureBinMapper(inner_f);
        const MissingType mt = mapper->missing_type();

        const double lh = std::max(0.0, static_cast<double>(r.left_h_q) * inv_scale_h);
        const double rh = std::max(0.0, static_cast<double>(r.right_h_q) * inv_scale_h);
        const double leaf_l2 = (r.is_categorical != 0u && r.is_one_hot == 0u)
                                   ? (eff_lambda_l2 + config_->cat_l2)
                                   : eff_lambda_l2;
        const double lg0 = static_cast<double>(r.left_g_q[0]) * inv_scale_g[0];
        const double rg0 = static_cast<double>(r.right_g_q[0]) * inv_scale_g[0];
        const double left_out0 = -lg0 / (lh + leaf_l2);
        const double right_out0 = -rg0 / (rh + leaf_l2);
        const double net_gain_norm = static_cast<double>(r.gain_hi) + static_cast<double>(r.gain_lo);
        const float reported_gain = static_cast<float>((net_gain_norm / g_norm_sq) + config_->min_gain_to_split);

        int right_leaf = -1;
        if (r.is_categorical == 0u) {
          const double thr_double = train_data_->RealThreshold(inner_f, r.threshold);
          right_leaf = tree->Split(static_cast<int>(r.parent_leaf), inner_f, real_f,
                                   r.threshold, thr_double, left_out0, right_out0,
                                   static_cast<int>(r.left_count), static_cast<int>(r.right_count),
                                   lh, rh, reported_gain, mt, r.default_left != 0u);
        } else {
          std::vector<uint32_t> cat_bins;
          const int nb = mapper->num_bin();
          for (int b = 0; b < nb; ++b) {
            if (((r.cat_bitset[b >> 5] >> (b & 31)) & 1u) != 0u) {
              cat_bins.push_back(static_cast<uint32_t>(b));
            }
          }
          std::vector<uint32_t> cat_bitset_inner =
              Common::ConstructBitset(cat_bins.data(), static_cast<int>(cat_bins.size()));
          std::vector<int> threshold_int(cat_bins.size());
          for (size_t i = 0; i < cat_bins.size(); ++i) {
            threshold_int[i] = static_cast<int>(train_data_->RealThreshold(inner_f, cat_bins[i]));
          }
          std::vector<uint32_t> cat_bitset =
              Common::ConstructBitset(threshold_int.data(), static_cast<int>(threshold_int.size()));
          right_leaf = tree->SplitCategorical(
              static_cast<int>(r.parent_leaf), inner_f, real_f,
              cat_bitset_inner.data(), static_cast<int>(cat_bitset_inner.size()),
              cat_bitset.data(), static_cast<int>(cat_bitset.size()),
              left_out0, right_out0,
              static_cast<int>(r.left_count), static_cast<int>(r.right_count),
              lh, rh, reported_gain, mt);
        }
        CHECK_EQ(right_leaf, static_cast<int>(r.right_leaf));

        if (!plan.needs_full_refit) {
          for (int t = 0; t < T; ++t) {
            const double lg = static_cast<double>(r.left_g_q[t]) * inv_scale_g[t];
            const double rg = static_cast<double>(r.right_g_q[t]) * inv_scale_g[t];
            tree->SetLeafOutput(static_cast<int>(r.parent_leaf), t, -lg / (lh + leaf_l2));
            tree->SetLeafOutput(right_leaf, t, -rg / (rh + leaf_l2));
          }
        }
      }

      const int final_leaves = tree->num_leaves();
      for (int l = 0; l < final_leaves; ++l) {
        leaf_begin_[static_cast<size_t>(l)] = static_cast<data_size_t>(lst[l].begin);
        leaf_count_[static_cast<size_t>(l)] = static_cast<data_size_t>(lst[l].count);
      }
    }
  }

  if (plan.needs_full_refit ||
      (config_->use_quantized_grad && config_->quant_train_renew_leaf)) {
    RefitFullVectorLeavesMetal(tree.get(), gradients, hessians, T);
    tree->RecomputeInternalValuesFromLeaves();
  }
  return tree.release();
}

void MetalVectorTreeLearner::AddPredictionToScore(const Tree* tree, double* out_score) const {
  if (last_tree_used_cpu_fallback_) {
    SerialTreeLearner::AddPredictionToScore(tree, out_score);
    return;
  }
  const int num_leaves = tree->num_leaves();
  if (num_leaves <= 1) {
    return;
  }
  const int leaf_dim = tree->leaf_value_dim();
  const size_t plane_stride = static_cast<size_t>(num_data_);
  const data_size_t* indices = metal_->indices_a_ptr;
  const int num_threads = std::max(1, OMP_NUM_THREADS());

#pragma omp parallel for num_threads(num_threads) schedule(static) if (num_leaves >= 4 && num_data_ >= 1024)
  for (int i = 0; i < num_leaves; ++i) {
    const data_size_t cnt = leaf_count_[static_cast<size_t>(i)];
    if (cnt <= 0) {
      continue;
    }
    const data_size_t* idx = indices + leaf_begin_[static_cast<size_t>(i)];
    const double* leaf_vec = tree->LeafOutputVector(i);
    for (int t = 0; t < leaf_dim; ++t) {
      const double val = leaf_vec[t];
      if (val != 0.0) {
        double* plane = out_score + static_cast<size_t>(t) * plane_stride;
        constexpr data_size_t kPrefetchDist = 16;
        const data_size_t pf_end = (cnt > kPrefetchDist) ? (cnt - kPrefetchDist) : 0;
        data_size_t j = 0;
        for (; j < pf_end; ++j) {
          PREFETCH_T0(plane + idx[j + kPrefetchDist]);
          plane[idx[j]] += val;
        }
        for (; j < cnt; ++j) {
          plane[idx[j]] += val;
        }
      }
    }
  }
}

void MetalVectorTreeLearner::RenewTreeOutputVector(Tree* tree, const ObjectiveFunction* obj,
                                                   const double* train_score) const {
  if (tree->is_linear()) {
    CheckObjectiveFitsLinearTrees(obj);
  }
  if (last_tree_used_cpu_fallback_) {
    SerialTreeLearner::RenewTreeOutputVector(tree, obj, train_score);
    return;
  }
  if (obj == nullptr || !obj->IsRenewTreeOutput() || tree->leaf_value_dim() <= 1) {
    return;
  }
  if (root_implicit_iota_) {
    EnsureRootIndicesMaterialized();
  }
  const int dim = tree->leaf_value_dim();
  const int num_leaves = tree->num_leaves();
  const size_t stride = static_cast<size_t>(num_data_);
  const int total_jobs = num_leaves * dim;
  const data_size_t* indices = metal_->indices_a_ptr;

  // Native Metal GPU multi-quantile leaf renewal (#1239).
  const char* oname = obj->GetName();
  // the kernel does not know about missing labels: the objective renews on the host
  const bool masked_labels = train_data_ != nullptr && LabelMetadata().label_missing() != nullptr;
  if (masked_labels) {
    static std::once_flag warn_once;
    std::call_once(warn_once, []() {
      Log::Warning("Metal multi_quantile leaf renewal with missing (NaN) labels runs on the CPU.");
    });
  }
  if (!masked_labels && oname != nullptr && std::strcmp(oname, "multi_quantile") == 0 &&
      train_score != nullptr && train_data_ != nullptr &&
      config_->boosting != std::string("rf") && !config_->reg_sqrt &&
      static_cast<int>(config_->quantile_alpha.size()) == dim) {
    const label_t* labels = train_data_->metadata().label();
    const label_t* weights = train_data_->metadata().weights();
    if (labels != nullptr) {
      if (leaf_ops_ == nullptr) {
        leaf_ops_.reset(new metal::MetalLeafOps());
      }
      std::vector<double> renewed_gpu;
      if (leaf_ops_->RenewLeafQuantiles(
              indices, leaf_begin_, leaf_count_, num_leaves, dim,
              config_->quantile_alpha.data(), /*is_mape=*/false,
              labels, weights, train_score, num_data_, nullptr, num_data_, &renewed_gpu,
              /*filter_nonpositive_weights=*/true)) {
        for (int leaf = 0; leaf < num_leaves; ++leaf) {
          if (leaf_count_[static_cast<size_t>(leaf)] <= 0) continue;
          for (int t = 0; t < dim; ++t) {
            tree->SetLeafOutput(leaf, t,
                                renewed_gpu[static_cast<size_t>(leaf) * static_cast<size_t>(dim) +
                                            static_cast<size_t>(t)]);
          }
        }
        return;
      }
    }
  }

  std::vector<double> renewed(static_cast<size_t>(total_jobs), 0.0);
  const int num_threads = std::max(1, OMP_NUM_THREADS());

#pragma omp parallel for num_threads(num_threads) schedule(static) if (total_jobs >= 4 && num_data_ >= 256)
  for (int job = 0; job < total_jobs; ++job) {
    const int leaf = job / dim;
    const int t = job % dim;
    const data_size_t cnt = leaf_count_[static_cast<size_t>(leaf)];
    if (cnt <= 0) {
      renewed[static_cast<size_t>(job)] = tree->LeafOutput(leaf, t);
      continue;
    }
    const data_size_t* idx = indices + leaf_begin_[static_cast<size_t>(leaf)];
    const double* score_ptr = train_score + static_cast<size_t>(t) * stride;
    auto residual_getter = [score_ptr](const label_t* label, int row) {
      return static_cast<double>(label[row]) - score_ptr[row];
    };
    renewed[static_cast<size_t>(job)] = obj->RenewTreeOutputForClass(
        t, tree->LeafOutput(leaf, t), residual_getter, idx, nullptr, cnt);
  }
  for (int leaf = 0; leaf < num_leaves; ++leaf) {
    for (int t = 0; t < dim; ++t) {
      tree->SetLeafOutput(leaf, t,
                          renewed[static_cast<size_t>(leaf) * static_cast<size_t>(dim) +
                                  static_cast<size_t>(t)]);
    }
  }
}

}  // namespace Falcata

#endif  // USE_METAL
