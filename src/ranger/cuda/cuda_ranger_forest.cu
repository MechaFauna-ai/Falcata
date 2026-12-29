/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include <Falcata/ranger_forest.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "../geurts_math.hpp"
#include "../ranger_internal.hpp"
#include "../ranger_math.hpp"
#include "cuda_ranger_buffer.hpp"

namespace Falcata {
namespace {

using cuda_ull_t = unsigned long long;  // NOLINT(runtime/int)
using ranger_detail::CudaBuf;

struct ActiveNodeDev {
  int32_t b;
  int32_t tree_id;
  int32_t nid;
  int32_t start;
  int32_t end;
  uint64_t key;  // see SampleCandidateFeatures
};

struct NodeStatDev {
  int32_t total_inbag_cnt;
  int32_t can_split;
  double parent_w;
  double parent_sy;
  double parent_sy2;
  double parent_slogy;
  double parent_slog1my;
  double mean_y;
  double parent_var_s;
  double parent_beta_ll;
  double parent_pois;
  double parent_gini_s;
  double parent_sigma2;
};

struct CandSplitDev {
  double score;
  double imp_gain;
  int32_t feat_id;
  uint8_t bin_thr;
  uint8_t default_left;
  uint8_t is_cat;
  uint8_t varies;       // the feature is not constant in the node
  uint8_t next_bin;     // next occupied bin of the node, or missing
  uint8_t has_missing;  // the feature has missing values in the node
  uint8_t child_const;  // bit 0: feat_id constant in left child; bit 1: in right child
  uint64_t cat_mask[4];
};

struct RangerParentConstDev {
  int32_t parent_orig;
  int32_t extra_feat;
};

// Propagate parent known-constant bitsets to children on device and set any split feature made constant.
__global__ void RangerCopyConstKernel(
    const uint32_t* src_bits,
    const int32_t* src_cnt,
    const RangerParentConstDev* parent_info,
    int32_t n_children,
    int32_t const_words,
    uint32_t* dst_bits,
    int32_t* dst_cnt) {
  const int32_t cid = static_cast<int32_t>(blockIdx.x);
  if (cid >= n_children) return;
  const RangerParentConstDev info = parent_info[cid];
  const uint32_t* src = src_bits + static_cast<size_t>(info.parent_orig) * static_cast<size_t>(const_words);
  uint32_t* dst = dst_bits + static_cast<size_t>(cid) * static_cast<size_t>(const_words);
  for (int32_t w = static_cast<int32_t>(threadIdx.x); w < const_words; w += static_cast<int32_t>(blockDim.x)) {
    dst[w] = src[w];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int32_t cnt = src_cnt[info.parent_orig];
    const int32_t ef = info.extra_feat;
    if (ef >= 0) {
      const uint32_t mask = 1u << (ef & 31);
      if ((dst[ef >> 5] & mask) == 0u) {
        dst[ef >> 5] |= mask;
        ++cnt;
      }
    }
    dst_cnt[cid] = cnt;
  }
}

// Device-side Round 0 uniform candidate generation for sklearn_rules (one 128-thread block per node).
// Preserves exact candidate set (Round 0 tie-breaks by feat_id, independent of slot order).
__global__ void RangerDrawRound0Kernel(
    const ActiveNodeDev* spl_nodes,
    const int32_t* spl_orig_idx,
    const uint32_t* d_const_bits,
    const int32_t* d_const_cnt,
    const int32_t* d_always_list,
    int32_t n_always,
    const int32_t* d_non_always_pool,
    int32_t pool_n,
    int32_t total_pool,
    int32_t pool_feistel_bits,
    int32_t n_spl,
    int32_t n_features,
    int32_t total_feats,
    int32_t mtry,
    int32_t air_mode,
    int32_t const_words,
    int32_t cands_stride,
    int32_t* d_cands,
    int32_t* d_cursor,
    int32_t* d_max_width) {
  const int32_t i = static_cast<int32_t>(blockIdx.x);
  if (i >= n_spl) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t nt = static_cast<int32_t>(blockDim.x);
  if (tid == 0) d_cursor[i] = mtry;
  const int32_t orig = spl_orig_idx[i];
  if (d_const_cnt[orig] >= total_feats) return;

  __shared__ int32_t s_cnt;
  if (tid == 0) s_cnt = 0;
  __syncthreads();

  const uint32_t* cbits = d_const_bits + static_cast<size_t>(orig) * static_cast<size_t>(const_words);
  int32_t* dst = d_cands + static_cast<size_t>(i) * static_cast<size_t>(cands_stride);
  const auto push_if_active = [cbits, dst](int32_t fid) {
    if (((cbits[fid >> 5] >> (fid & 31)) & 1u) == 0u) {
      const int32_t pos = atomicAdd(&s_cnt, 1);
      dst[pos] = fid;
    }
  };

  for (int32_t a = tid; a < n_always; a += nt) {
    const int32_t f = d_always_list[a];
    push_if_active(f);
    if (air_mode != 0) push_if_active(f + n_features);
  }
  if (total_pool > 0 && mtry > 0) {
    if (mtry >= total_pool) {
      for (int32_t s = tid; s < pool_n; s += nt) {
        const int32_t f = d_non_always_pool[s];
        push_if_active(f);
        if (air_mode != 0) push_if_active(f + n_features);
      }
    } else {
      const uint64_t key = spl_nodes[i].key;
      const int32_t rot = (total_pool <= 32) ? 0 : UniformBijectionRotation(key, total_pool);
      for (int32_t k = tid; k < mtry; k += nt) {
        const int32_t slot = UniformBijectionPermuteWithRot(key, k, total_pool, pool_feistel_bits, rot);
        const int32_t fid = (slot < pool_n) ? d_non_always_pool[slot]
                                            : (d_non_always_pool[slot - pool_n] + n_features);
        push_if_active(fid);
      }
    }
  }
  __syncthreads();
  if (tid == 0 && s_cnt > 0) atomicMax(d_max_width, s_cnt);
}

// Device-side retry candidate generation for open sklearn_rules nodes (one 128-thread block per node).
// Strictly preserves permutation order so first_only reduction picks the exact first varying feature.
__global__ void RangerDrawOpenKernel(
    const ActiveNodeDev* spl_nodes,
    const int32_t* spl_orig_idx,
    const int32_t* d_open_idx,
    const uint32_t* d_const_bits,
    const int32_t* d_const_cnt,
    const int32_t* d_non_always_pool,
    int32_t pool_n,
    int32_t total_pool,
    int32_t pool_feistel_bits,
    int32_t n_open,
    int32_t n_features,
    int32_t total_feats,
    int32_t const_words,
    int32_t cap_width,
    ActiveNodeDev* d_open_nodes,
    int32_t* d_open_orig,
    int32_t* d_cursor,
    int32_t* d_cands,
    int32_t* d_max_width) {
  const int32_t oi = static_cast<int32_t>(blockIdx.x);
  if (oi >= n_open) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  constexpr int32_t kBlock = 128;

  const int32_t node_i = d_open_idx[oi];
  const ActiveNodeDev node = spl_nodes[node_i];
  const int32_t orig = spl_orig_idx[node_i];
  if (tid == 0) {
    d_open_nodes[oi] = node;
    d_open_orig[oi] = orig;
  }
  if (d_const_cnt[orig] >= total_feats) {
    if (tid == 0) d_cursor[node_i] = total_pool;
    return;
  }
  int32_t k_base = d_cursor[node_i];
  if (k_base >= total_pool) return;

  const uint32_t* cbits = d_const_bits + static_cast<size_t>(orig) * static_cast<size_t>(const_words);
  int32_t* dst = d_cands + static_cast<size_t>(oi) * static_cast<size_t>(cap_width);
  const int32_t rot = (total_pool <= 32) ? 0 : UniformBijectionRotation(node.key, total_pool);

  __shared__ int32_t s_fids[kBlock];
  __shared__ int32_t s_keep[kBlock];
  __shared__ int32_t s_written;
  __shared__ int32_t s_next_k;
  if (tid == 0) {
    s_written = 0;
    s_next_k = k_base;
  }
  __syncthreads();

  while (s_next_k < total_pool && s_written < cap_width) {
    const int32_t k = s_next_k + tid;
    int32_t fid = -1;
    int32_t keep = 0;
    if (k < total_pool) {
      const int32_t slot = UniformBijectionPermuteWithRot(node.key, k, total_pool, pool_feistel_bits, rot);
      fid = (slot < pool_n) ? d_non_always_pool[slot]
                            : (d_non_always_pool[slot - pool_n] + n_features);
      keep = (((cbits[fid >> 5] >> (fid & 31)) & 1u) == 0u) ? 1 : 0;
    }
    s_fids[tid] = fid;
    s_keep[tid] = keep;
    __syncthreads();
    if (tid == 0) {
      int32_t w = s_written;
      const int32_t rem = total_pool - s_next_k;
      const int32_t lim = (rem < kBlock) ? rem : kBlock;
      int32_t consumed = lim;
      for (int32_t j = 0; j < lim; ++j) {
        if (s_keep[j] != 0) {
          dst[w++] = s_fids[j];
          if (w == cap_width) {
            consumed = j + 1;
            break;
          }
        }
      }
      s_next_k += consumed;
      s_written = w;
    }
    __syncthreads();
  }
  if (tid == 0) {
    d_cursor[node_i] = s_next_k;
    if (s_written > 0) atomicMax(d_max_width, s_written);
  }
}

__host__ inline double ComputeFixedPointScaleHost(double max_abs_val, int64_t max_total_weight) {
  const double bound = std::max(max_abs_val, 1e-12) * static_cast<double>(std::max<int64_t>(1, max_total_weight));
  int exp_val = 0;
  std::frexp(bound, &exp_val);
  // Keep |sum| * scale < 2^56 (safely inside signed int64_t range +/- 2^63).
  int shift = 56 - exp_val;
  if (shift > 40) shift = 40;
  if (shift < -40) shift = -40;
  return std::ldexp(1.0, shift);
}

__device__ __forceinline__ bool CatBitsetTestDev(const uint64_t* words, uint8_t b) {
  return ((words[b >> 6] >> (b & 63)) & 1ULL) != 0ULL;
}

__device__ __forceinline__ void CatBitsetSetDev(uint64_t* words, uint8_t b) {
  words[b >> 6] |= (1ULL << (b & 63));
}

// Compute exact parent sufficient statistics for every active node in the current level.
__global__ void RangerComputeNodeStatsKernel(
    const ActiveNodeDev* active,
    int32_t n_active,
    int32_t n_rows,
    int32_t num_classes,
    int32_t is_reg,
    int32_t split_rule,
    int32_t min_node_size,
    int32_t min_bucket,
    int32_t sklearn_rules,
    int32_t depth,
    int32_t max_depth,
    const int32_t* d_row_idx,
    const uint16_t* d_inbag,
    const float* d_y,
    const double* d_y_log,
    const double* d_y_log1m,
    const double* d_class_w,
    NodeStatDev* d_stats,
    double* d_node_cls) {
  const int32_t s = static_cast<int32_t>(blockIdx.x);
  if (s >= n_active) return;
  const ActiveNodeDev node = active[s];
  const int32_t st = node.start;
  const int32_t en = node.end;
  const size_t b_off = static_cast<size_t>(node.b) * static_cast<size_t>(n_rows);
  const int32_t* rows_b = d_row_idx + b_off;
  const uint16_t* inbag_b = d_inbag + b_off;

  const auto large_enough = [=](int32_t total_cnt) {
    const int32_t rows = en - st;
    return rows >= 2 && (sklearn_rules != 0 ? (rows >= min_node_size && rows / 2 >= min_bucket) : total_cnt > min_node_size);
  };

  __shared__ double s_buf0[256];
  __shared__ double s_buf1[256];
  __shared__ double s_buf2[256];
  __shared__ double s_buf3[256];
  __shared__ double s_buf4[256];
  __shared__ int32_t s_cnt[256];
  __shared__ float s_lo[256];
  __shared__ float s_hi[256];

  if (is_reg != 0) {
    float lo = FLT_MAX;
    float hi = -FLT_MAX;
    double tw = 0.0, tsy = 0.0, tsy2 = 0.0, tslogy = 0.0, tslog1my = 0.0;
    int32_t tcnt = 0;
    for (int32_t i = st + static_cast<int32_t>(threadIdx.x); i < en; i += static_cast<int32_t>(blockDim.x)) {
      const int32_t r = rows_b[i];
      const int32_t mult = static_cast<int32_t>(inbag_b[r]);
      tcnt += mult;
      const double w = static_cast<double>(mult);
      const double yv = static_cast<double>(d_y[r]);
      lo = fminf(lo, d_y[r]);
      hi = fmaxf(hi, d_y[r]);
      tw += w;
      tsy += w * yv;
      tsy2 += w * yv * yv;
      if (split_rule == kRangerSplitBeta) {
        tslogy += w * d_y_log[r];
        tslog1my += w * d_y_log1m[r];
      }
    }
    s_buf0[threadIdx.x] = tw;
    s_buf1[threadIdx.x] = tsy;
    s_buf2[threadIdx.x] = tsy2;
    s_buf3[threadIdx.x] = tslogy;
    s_buf4[threadIdx.x] = tslog1my;
    s_cnt[threadIdx.x] = tcnt;
    s_lo[threadIdx.x] = lo;
    s_hi[threadIdx.x] = hi;
    __syncthreads();
    for (uint32_t stride = blockDim.x >> 1; stride > 0u; stride >>= 1) {
      if (threadIdx.x < stride) {
        s_lo[threadIdx.x] = fminf(s_lo[threadIdx.x], s_lo[threadIdx.x + stride]);
        s_hi[threadIdx.x] = fmaxf(s_hi[threadIdx.x], s_hi[threadIdx.x + stride]);
        s_buf0[threadIdx.x] += s_buf0[threadIdx.x + stride];
        s_buf1[threadIdx.x] += s_buf1[threadIdx.x + stride];
        s_buf2[threadIdx.x] += s_buf2[threadIdx.x + stride];
        s_buf3[threadIdx.x] += s_buf3[threadIdx.x + stride];
        s_buf4[threadIdx.x] += s_buf4[threadIdx.x + stride];
        s_cnt[threadIdx.x] += s_cnt[threadIdx.x + stride];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      NodeStatDev st_out{};
      const double pw = s_buf0[0];
      const double psy = s_buf1[0];
      const double psy2 = s_buf2[0];
      const double pslogy = s_buf3[0];
      const double pslog1my = s_buf4[0];
      const int32_t total_cnt = s_cnt[0];
      const double mean_y = (pw > 0.0) ? (psy / pw) : 0.0;
      const double var = (pw > 0.0) ? (psy2 / pw - mean_y * mean_y) : 0.0;
      // Rounding leaves some variance in a constant node, which would then be split without a gain.
      const bool pure = sklearn_rules != 0 ? (s_lo[0] >= s_hi[0]) : (var <= 1e-12);
      st_out.total_inbag_cnt = total_cnt;
      st_out.parent_w = pw;
      st_out.parent_sy = psy;
      st_out.parent_sy2 = psy2;
      st_out.parent_slogy = pslogy;
      st_out.parent_slog1my = pslog1my;
      st_out.mean_y = mean_y;
      st_out.parent_var_s = (pw > 0.0) ? (psy * psy / pw) : 0.0;
      st_out.parent_beta_ll = (split_rule == kRangerSplitBeta)
                                  ? RFBetaNodeLogLikelihood(pw, psy, psy2, pslogy, pslog1my)
                                  : 0.0;
      st_out.parent_pois = (split_rule == kRangerSplitPoisson) ? RFPoissonNodeTerm(pw, psy) : 0.0;
      st_out.parent_gini_s = 0.0;
      st_out.parent_sigma2 = (pw > 1.0) ? fmax(1e-12, (psy2 - psy * psy / pw) / (pw - 1.0)) : 0.0;
      st_out.can_split = (!pure && depth < max_depth && large_enough(total_cnt)) ? 1 : 0;
      d_stats[s] = st_out;
    }
  } else {
    double* cls_dst = d_node_cls + static_cast<size_t>(s) * static_cast<size_t>(num_classes);
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < num_classes; c += static_cast<int32_t>(blockDim.x)) {
      cls_dst[c] = 0.0;
    }
    int32_t tcnt = 0;
    double tw = 0.0;
    for (int32_t i = st + static_cast<int32_t>(threadIdx.x); i < en; i += static_cast<int32_t>(blockDim.x)) {
      const int32_t r = rows_b[i];
      const int32_t mult = static_cast<int32_t>(inbag_b[r]);
      tcnt += mult;
      const int32_t c = static_cast<int32_t>(d_y[r]);
      if (c >= 0 && c < num_classes) {
        tw += static_cast<double>(mult) * d_class_w[c];
      }
    }
    s_cnt[threadIdx.x] = tcnt;
    s_buf0[threadIdx.x] = tw;
    __syncthreads();
    for (uint32_t stride = blockDim.x >> 1; stride > 0u; stride >>= 1) {
      if (threadIdx.x < stride) {
        s_cnt[threadIdx.x] += s_cnt[threadIdx.x + stride];
        s_buf0[threadIdx.x] += s_buf0[threadIdx.x + stride];
      }
      __syncthreads();
    }

    // Per-class weighted sums via deterministic block reduction per class.
    for (int32_t c = 0; c < num_classes; ++c) {
      double tc = 0.0;
      const double cw = d_class_w[c];
      for (int32_t i = st + static_cast<int32_t>(threadIdx.x); i < en; i += static_cast<int32_t>(blockDim.x)) {
        const int32_t r = rows_b[i];
        if (static_cast<int32_t>(d_y[r]) == c) {
          tc += static_cast<double>(inbag_b[r]) * cw;
        }
      }
      s_buf1[threadIdx.x] = tc;
      __syncthreads();
      for (uint32_t stride = blockDim.x >> 1; stride > 0u; stride >>= 1) {
        if (threadIdx.x < stride) {
          s_buf1[threadIdx.x] += s_buf1[threadIdx.x + stride];
        }
        __syncthreads();
      }
      if (threadIdx.x == 0) {
        cls_dst[c] = s_buf1[0];
      }
      __syncthreads();
    }

    if (threadIdx.x == 0) {
      NodeStatDev st_out{};
      const double pw = s_buf0[0];
      const int32_t total_cnt = s_cnt[0];
      int32_t non_zero = 0;
      double sq = 0.0;
      for (int32_t c = 0; c < num_classes; ++c) {
        if (cls_dst[c] > 0.0) ++non_zero;
        sq += cls_dst[c] * cls_dst[c];
      }
      const bool pure = (non_zero <= 1);
      st_out.total_inbag_cnt = total_cnt;
      st_out.parent_w = pw;
      st_out.parent_gini_s = (pw > 0.0) ? (sq / pw) : 0.0;
      st_out.can_split = (!pure && depth < max_depth && large_enough(total_cnt)) ? 1 : 0;
      d_stats[s] = st_out;
    }
  }
}

// One block per (candidate feature ck, splittable node s_idx) — O(mtry * |node|) work!
template <bool IS_REG>
__global__ void RangerHistAndSplitKernel(
    const ActiveNodeDev* spl_nodes,
    const int32_t* spl_orig_idx,
    const NodeStatDev* d_stats,
    const double* d_node_cls,
    const int32_t* d_cands,
    int32_t n_spl,
    int32_t max_cands,
    int32_t cands_stride,
    int32_t n_rows,
    int32_t n_features,
    int32_t num_classes,
    int32_t split_rule,
    int32_t sklearn_rules,
    int32_t min_bucket,
    const double* d_min_weight,  // smallest weight of a child, per tree of the batch
    int32_t num_random_splits,
    double alpha,
    double minprop,
    int32_t respect_unordered_factors,
    uint32_t seed,
    int32_t feistel_bits,
    double scale_y,
    double scale_y2,
    double scale_logy,
    double scale_log1my,
    double scale_cw,
    const uint8_t* d_bins,
    const int32_t* d_num_bins,
    const uint8_t* d_is_cat,
    const int32_t* d_row_idx,
    const uint16_t* d_inbag,
    const float* d_y,
    const double* d_y_log,
    const double* d_y_log1m,
    const double* d_class_w,
    const uint32_t* d_const_bits,
    int32_t const_words,
    CandSplitDev* d_cand_out) {
  const int32_t ck = static_cast<int32_t>(blockIdx.x);
  const int32_t s_idx = static_cast<int32_t>(blockIdx.y);
  if (s_idx >= n_spl || ck >= max_cands) return;

  const int32_t out_idx = s_idx * max_cands + ck;
  const int32_t feat_id = d_cands[s_idx * cands_stride + ck];
  const int32_t orig_s = spl_orig_idx[s_idx];
  if (feat_id < 0 ||
      (d_const_bits != nullptr &&
       ((d_const_bits[static_cast<size_t>(orig_s) * static_cast<size_t>(const_words) + (feat_id >> 5)] >>
         (feat_id & 31)) & 1u) != 0u)) {
    if (threadIdx.x == 0) {
      d_cand_out[out_idx].score = -1e300;
      d_cand_out[out_idx].imp_gain = 0.0;
      d_cand_out[out_idx].feat_id = -1;
      d_cand_out[out_idx].varies = 0u;
      d_cand_out[out_idx].child_const = 0u;
    }
    return;
  }

  const bool is_shadow = (feat_id >= n_features);
  const int32_t real_f = is_shadow ? (feat_id - n_features) : feat_id;
  const int32_t nbins = d_num_bins[real_f];
  if (nbins <= 1 && sklearn_rules == 0) {
    if (threadIdx.x == 0) {
      d_cand_out[out_idx].score = -1e300;
      d_cand_out[out_idx].imp_gain = 0.0;
      d_cand_out[out_idx].feat_id = -1;
      d_cand_out[out_idx].varies = 0u;
      d_cand_out[out_idx].child_const = 0u;
    }
    return;
  }

  const ActiveNodeDev node = spl_nodes[s_idx];
  const NodeStatDev pstat = d_stats[orig_s];
  const size_t b_off = static_cast<size_t>(node.b) * static_cast<size_t>(n_rows);
  const int32_t* rows_b = d_row_idx + b_off;
  const uint16_t* inbag_b = d_inbag + b_off;
  const uint8_t* col_bins = d_bins + static_cast<size_t>(real_f) * static_cast<size_t>(n_rows);
  const uint32_t air_perm_seed = seed ^ (static_cast<uint32_t>(node.tree_id + 1) * 0x9E3779B9u);
  const bool is_cat_order = (d_is_cat[real_f] != 0u && respect_unordered_factors == kRangerFactorOrder);

  // Shared-memory 256-bin histogram (bin 255 = missing).
  // 256 * 16 * 8 = 32 KiB max when classification C <= 16; tiled in chunks of 16 for C > 16!
  __shared__ cuda_ull_t s_w_u[256];
  __shared__ double s_w[256];
  __shared__ int32_t s_rows[256];  // training rows per bin, for min_bucket > 1
  const int32_t node_rows = node.end - node.start;
  if (min_bucket > 1) {
    s_rows[threadIdx.x] = 0;
    __syncthreads();
    for (int32_t i = node.start + static_cast<int32_t>(threadIdx.x); i < node.end;
         i += static_cast<int32_t>(blockDim.x)) {
      const int32_t r = rows_b[i];
      const int32_t src_r = is_shadow
                                ? RFFeistelPermute(r, n_rows, feistel_bits, air_perm_seed, static_cast<uint32_t>(real_f))
                                : r;
      atomicAdd(&s_rows[col_bins[src_r]], 1);
    }
    __syncthreads();
  }
  const double min_score = RFMinSplitScore(split_rule, sklearn_rules != 0);
  // Whether a split with these weights and this many rows on the left is allowed.
  const double min_weight = d_min_weight[node.b];
  const auto sizes_ok = [=](double lw, double rw, int32_t l_rows) {
    if (sklearn_rules == 0) return lw >= 1.0 && rw >= 1.0;
    return lw > 0.0 && rw > 0.0 && lw >= min_weight && rw >= min_weight && (min_bucket <= 1 || (l_rows >= min_bucket && node_rows - l_rows >= min_bucket));
  };

  if constexpr (IS_REG) {
    __shared__ cuda_ull_t s_sy_u[256];
    __shared__ cuda_ull_t s_sy2_u[256];
    __shared__ cuda_ull_t s_slogy_u[256];
    __shared__ cuda_ull_t s_slog1my_u[256];
    __shared__ double s_sy[256];
    __shared__ double s_sy2[256];
    __shared__ double s_slogy[256];
    __shared__ double s_slog1my[256];

    s_w_u[threadIdx.x] = 0ULL;
    s_sy_u[threadIdx.x] = 0ULL;
    if (split_rule == kRangerSplitBeta) {
      s_sy2_u[threadIdx.x] = 0ULL;
      s_slogy_u[threadIdx.x] = 0ULL;
      s_slog1my_u[threadIdx.x] = 0ULL;
    }
    __syncthreads();

    for (int32_t i = node.start + static_cast<int32_t>(threadIdx.x); i < node.end;
         i += static_cast<int32_t>(blockDim.x)) {
      const int32_t r = rows_b[i];
      const int32_t src_r = is_shadow
                                ? RFFeistelPermute(r, n_rows, feistel_bits, air_perm_seed, static_cast<uint32_t>(real_f))
                                : r;
      const uint8_t bin = col_bins[src_r];
      const uint32_t mult = static_cast<uint32_t>(inbag_b[r]);
      const double w = static_cast<double>(mult);
      const double yv = static_cast<double>(d_y[r]);
      atomicAdd(&s_w_u[bin], static_cast<cuda_ull_t>(mult));
      const int64_t qsy = static_cast<int64_t>(llrint(w * yv * scale_y));
      atomicAdd(&s_sy_u[bin], static_cast<cuda_ull_t>(qsy));
      if (split_rule == kRangerSplitBeta) {
        const int64_t qsy2 = static_cast<int64_t>(llrint(w * yv * yv * scale_y2));
        const int64_t qsl = static_cast<int64_t>(llrint(w * d_y_log[r] * scale_logy));
        const int64_t qsl1 = static_cast<int64_t>(llrint(w * d_y_log1m[r] * scale_log1my));
        atomicAdd(&s_sy2_u[bin], static_cast<cuda_ull_t>(qsy2));
        atomicAdd(&s_slogy_u[bin], static_cast<cuda_ull_t>(qsl));
        atomicAdd(&s_slog1my_u[bin], static_cast<cuda_ull_t>(qsl1));
      }
    }
    __syncthreads();

    s_w[threadIdx.x] = static_cast<double>(s_w_u[threadIdx.x]);
    s_sy[threadIdx.x] = static_cast<double>(static_cast<int64_t>(s_sy_u[threadIdx.x])) / scale_y;
    if (split_rule == kRangerSplitBeta) {
      s_sy2[threadIdx.x] = static_cast<double>(static_cast<int64_t>(s_sy2_u[threadIdx.x])) / scale_y2;
      s_slogy[threadIdx.x] = static_cast<double>(static_cast<int64_t>(s_slogy_u[threadIdx.x])) / scale_logy;
      s_slog1my[threadIdx.x] = static_cast<double>(static_cast<int64_t>(s_slog1my_u[threadIdx.x])) / scale_log1my;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
      CandSplitDev best{};
      best.score = -1e300;
      best.imp_gain = 0.0;
      best.feat_id = -1;

      int32_t order_bins[255];
      double order_keys[255];
      int32_t n_act = 0;
      for (int32_t b = 0; b < nbins; ++b) {
        if (s_w[b] > 0.0) {
          order_bins[n_act] = b;
          order_keys[n_act] = is_cat_order ? (s_sy[b] / s_w[b]) : static_cast<double>(b);
          ++n_act;
        }
      }
      if (is_cat_order && n_act > 1) {
        for (int32_t i = 1; i < n_act; ++i) {
          const double ki = order_keys[i];
          const int32_t bi = order_bins[i];
          int32_t j = i - 1;
          while (j >= 0 && (order_keys[j] > ki || (order_keys[j] == ki && order_bins[j] > bi))) {
            order_keys[j + 1] = order_keys[j];
            order_bins[j + 1] = order_bins[j];
            --j;
          }
          order_keys[j + 1] = ki;
          order_bins[j + 1] = bi;
        }
      }
      // scikit-learn also separates the rows with a value from those without one.
      const bool split_missing =
          sklearn_rules != 0 && n_act >= 1 && s_w[kRangerMissingBin] > 0.0 && split_rule != kRangerSplitMaxstat;
      if (n_act <= 1 && !split_missing) {
        d_cand_out[out_idx] = best;
        return;
      }
      best.varies = 1u;
      best.has_missing = (s_w[kRangerMissingBin] > 0.0) ? 1u : 0u;
      const auto child_const_bits = [&](int32_t pos, bool m_left) -> uint8_t {
        uint8_t cc = 0u;
        const bool hm = (best.has_missing != 0u);
        if (pos == 0 && !(hm && m_left)) cc |= 1u;
        if ((pos == n_act - 2 && !(hm && !m_left)) || pos == n_act - 1) cc |= 2u;
        return cc;
      };

      // Extra-trees random cutpoint selection matching CPU Philox draws.
      uint8_t et_mask[255];
      if (split_rule == kRangerSplitExtraTrees) {
        for (int32_t i = 0; i < n_act; ++i) et_mask[i] = 0u;
        if (n_act == 1) et_mask[0] = 1u;
        const int32_t n_rs = (n_act == 1) ? 0 : ((num_random_splits > 1) ? num_random_splits : 1);
        for (int32_t k = 0; k < n_rs; ++k) {
          const uint32_t u = RFCutBits(sklearn_rules, node.key, node.tree_id, feat_id, k, seed);
          et_mask[static_cast<int32_t>(u % static_cast<uint32_t>(n_act - 1))] = 1u;
        }
      }

      const double miss_w = s_w[kRangerMissingBin];
      const double miss_sy = s_sy[kRangerMissingBin];
      const double miss_sy2 = (split_rule == kRangerSplitBeta) ? s_sy2[kRangerMissingBin] : 0.0;
      const double miss_slogy = (split_rule == kRangerSplitBeta) ? s_slogy[kRangerMissingBin] : 0.0;
      const double miss_slog1my = (split_rule == kRangerSplitBeta) ? s_slog1my[kRangerMissingBin] : 0.0;
      const int32_t n_miss_dirs = (miss_w > 0.0) ? 2 : 1;

      // Exact quantized parent sums for tie-consistent gain evaluation.
      double pw_eff = miss_w;
      double psy_eff = miss_sy;
      double psy2_eff = miss_sy2;
      double pslogy_eff = miss_slogy;
      double pslog1my_eff = miss_slog1my;
      for (int32_t i = 0; i < n_act; ++i) {
        const int32_t b = order_bins[i];
        pw_eff += s_w[b];
        psy_eff += s_sy[b];
        if (split_rule == kRangerSplitBeta) {
          psy2_eff += s_sy2[b];
          pslogy_eff += s_slogy[b];
          pslog1my_eff += s_slog1my[b];
        }
      }
      const double parent_var_s = (pw_eff > 0.0) ? (psy_eff * psy_eff / pw_eff) : 0.0;
      const double parent_mean = (pw_eff > 0.0) ? (psy_eff / pw_eff) : 0.0;
      const double parent_beta_ll = (split_rule == kRangerSplitBeta)
                                        ? RFBetaNodeLogLikelihood(pw_eff, psy_eff, psy2_eff, pslogy_eff, pslog1my_eff)
                                        : 0.0;
      const double parent_pois = (split_rule == kRangerSplitPoisson) ? RFPoissonNodeTerm(pw_eff, psy_eff) : 0.0;
      const double maxstat_thresh = (alpha > 0.0 && alpha < 1.0) ? (-log(alpha)) : 0.0;

      double acc_w = 0.0, acc_sy = 0.0, acc_sy2 = 0.0, acc_slogy = 0.0, acc_slog1my = 0.0;
      double feat_max_t = -1.0;
      double feat_p_first = 1.0;
      double feat_p_last = 0.0;
      int32_t feat_best_pos = -1;
      uint8_t feat_best_def_left = 1u;
      double feat_best_imp = 0.0;
      int32_t acc_rows = 0;

      for (int32_t pos = 0; pos < n_act - 1 + (split_missing ? 1 : 0); ++pos) {
        const int32_t b = order_bins[pos];
        acc_w += s_w[b];
        if (min_bucket > 1) acc_rows += s_rows[b];
        acc_sy += s_sy[b];
        if (split_rule == kRangerSplitBeta) {
          acc_sy2 += s_sy2[b];
          acc_slogy += s_slogy[b];
          acc_slog1my += s_slog1my[b];
        }
        if (split_rule == kRangerSplitExtraTrees && et_mask[pos] == 0u) continue;

        for (int32_t md = 0; md < (pos == n_act - 1 ? 1 : n_miss_dirs); ++md) {
          const bool m_left = (md == 1);
          const double lw = acc_w + (m_left ? miss_w : 0.0);
          const double rw = pos == n_act - 1 ? miss_w : pw_eff - lw;
          if (!sizes_ok(lw, rw, acc_rows + ((m_left && min_bucket > 1) ? s_rows[kRangerMissingBin] : 0))) continue;

          if (split_rule == kRangerSplitMaxstat) {
            const double prop = lw / pw_eff;
            if (prop < minprop || prop > 1.0 - minprop) continue;
            const double lsy = acc_sy + (m_left ? miss_sy : 0.0);
            const double centered = lsy - lw * parent_mean;
            const double denom = sqrt(pstat.parent_sigma2 * (lw * rw / pw_eff));
            if (!(denom > 1e-12)) continue;
            const double t_stat = fabs(centered) / denom;
            if (prop < feat_p_first) feat_p_first = prop;
            if (prop > feat_p_last) feat_p_last = prop;
            if (t_stat > feat_max_t) {
              feat_max_t = t_stat;
              feat_best_pos = pos;
              feat_best_def_left = m_left ? 1u : 0u;
              const double rsy = psy_eff - lsy;
              feat_best_imp = (lsy * lsy / lw + rsy * rsy / rw) - parent_var_s;
            }
            continue;
          }

          const double lsy = acc_sy + (m_left ? miss_sy : 0.0);
          const double rsy = psy_eff - lsy;
          const double var_gain = (lsy * lsy / lw + rsy * rsy / rw) - parent_var_s;
          double cand_score = -1e300;
          double cand_imp = 0.0;
          if (split_rule == kRangerSplitBeta) {
            const double lsy2 = acc_sy2 + (m_left ? miss_sy2 : 0.0);
            const double lslogy = acc_slogy + (m_left ? miss_slogy : 0.0);
            const double lslog1my = acc_slog1my + (m_left ? miss_slog1my : 0.0);
            const double ll_l = RFBetaNodeLogLikelihood(lw, lsy, lsy2, lslogy, lslog1my);
            const double ll_r = RFBetaNodeLogLikelihood(rw, rsy, psy2_eff - lsy2,
                                                 pslogy_eff - lslogy, pslog1my_eff - lslog1my);
            if (ll_l > -1e200 && ll_r > -1e200) {
              cand_score = (ll_l + ll_r) - parent_beta_ll;
              cand_imp = (cand_score > 0.0) ? cand_score : 0.0;
            }
          } else if (split_rule == kRangerSplitPoisson) {
            cand_score = RFPoissonNodeTerm(lw, lsy) + RFPoissonNodeTerm(rw, rsy) - parent_pois;
            cand_imp = (cand_score > 0.0) ? cand_score : 0.0;
          } else {
            cand_score = var_gain;
            cand_imp = (var_gain > 0.0) ? var_gain : 0.0;
          }

          if (cand_score > min_score && cand_score > best.score) {
            best.score = cand_score;
            best.imp_gain = cand_imp;
            best.feat_id = feat_id;
            best.default_left = m_left ? 1u : 0u;
            best.is_cat = is_cat_order ? 1u : 0u;
            best.bin_thr = static_cast<uint8_t>(order_bins[pos]);
            best.next_bin = (pos + 1 < n_act) ? static_cast<uint8_t>(order_bins[pos + 1]) : kRangerMissingBin;
            best.child_const = child_const_bits(pos, m_left);
            if (is_cat_order) {
              for (int k = 0; k < 4; ++k) best.cat_mask[k] = 0ULL;
              for (int32_t k = 0; k <= pos; ++k) {
                CatBitsetSetDev(best.cat_mask, static_cast<uint8_t>(order_bins[k]));
              }
            }
          }
        }
      }

      if (split_rule == kRangerSplitMaxstat && feat_best_pos >= 0 && feat_max_t > 0.0) {
        const double neg_log_p = RFMaxstatNegLogP(feat_max_t, feat_p_first, feat_p_last);
        if (neg_log_p >= maxstat_thresh) {
          best.score = neg_log_p;
          best.imp_gain = (feat_best_imp > 0.0) ? feat_best_imp : 0.0;
          best.feat_id = feat_id;
          best.default_left = feat_best_def_left;
          best.is_cat = is_cat_order ? 1u : 0u;
          best.bin_thr = static_cast<uint8_t>(order_bins[feat_best_pos]);
          best.next_bin =
              (feat_best_pos + 1 < n_act) ? static_cast<uint8_t>(order_bins[feat_best_pos + 1]) : kRangerMissingBin;
          best.child_const = child_const_bits(feat_best_pos, feat_best_def_left != 0u);
          if (is_cat_order) {
            for (int k = 0; k < 4; ++k) best.cat_mask[k] = 0ULL;
            for (int32_t k = 0; k <= feat_best_pos; ++k) {
              CatBitsetSetDev(best.cat_mask, static_cast<uint8_t>(order_bins[k]));
            }
          }
        }
      }
      d_cand_out[out_idx] = best;
    }
  } else {
    // Classification / Probability: tile classes in chunks of 8 in SMEM (16 KiB) -> arbitrary C, < 36 KiB total SMEM!
    constexpr int32_t kTileC = 8;
    __shared__ cuda_ull_t s_cls_u[256 * kTileC];
    __shared__ double s_l_sq_m0[256];
    __shared__ double s_r_sq_m0[256];
    __shared__ double s_l_sq_m1[256];
    __shared__ double s_r_sq_m1[256];
    __shared__ double s_cat_key_num[256];
    __shared__ int32_t s_order_bins[256];
    __shared__ int32_t s_n_act;
    // Also hold class 0 & 1 histograms for binary Hellinger.
    __shared__ double s_c0[256];
    __shared__ double s_c1[256];

    s_w_u[threadIdx.x] = 0ULL;
    s_l_sq_m0[threadIdx.x] = 0.0;
    s_r_sq_m0[threadIdx.x] = 0.0;
    s_l_sq_m1[threadIdx.x] = 0.0;
    s_r_sq_m1[threadIdx.x] = 0.0;
    s_cat_key_num[threadIdx.x] = 0.0;
    __syncthreads();

    // Pass 0: bin total weights (+ weighted class index for categorical ordering if needed).
    for (int32_t i = node.start + static_cast<int32_t>(threadIdx.x); i < node.end;
         i += static_cast<int32_t>(blockDim.x)) {
      const int32_t r = rows_b[i];
      const int32_t c = static_cast<int32_t>(d_y[r]);
      if (c < 0 || c >= num_classes) continue;
      const int32_t src_r = is_shadow
                                ? RFFeistelPermute(r, n_rows, feistel_bits, air_perm_seed, static_cast<uint32_t>(real_f))
                                : r;
      const uint8_t bin = col_bins[src_r];
      const double w = static_cast<double>(inbag_b[r]) * d_class_w[c];
      const int64_t qw = static_cast<int64_t>(llrint(w * scale_cw));
      atomicAdd(&s_w_u[bin], static_cast<cuda_ull_t>(qw));
    }
    __syncthreads();
    s_w[threadIdx.x] = static_cast<double>(static_cast<int64_t>(s_w_u[threadIdx.x])) / scale_cw;
    __syncthreads();

    // For unordered categoricals, compute ordering key before tiling classes.
    if (is_cat_order) {
      for (int32_t c_base = 0; c_base < num_classes; c_base += kTileC) {
        const int32_t c_end = (c_base + kTileC < num_classes) ? (c_base + kTileC) : num_classes;
        const int32_t tile_n = c_end - c_base;
        for (int32_t k = static_cast<int32_t>(threadIdx.x); k < 256 * tile_n; k += static_cast<int32_t>(blockDim.x)) {
          s_cls_u[k] = 0ULL;
        }
        __syncthreads();
        for (int32_t i = node.start + static_cast<int32_t>(threadIdx.x); i < node.end;
             i += static_cast<int32_t>(blockDim.x)) {
          const int32_t r = rows_b[i];
          const int32_t c = static_cast<int32_t>(d_y[r]);
          if (c < c_base || c >= c_end) continue;
          const int32_t src_r = is_shadow
                                    ? RFFeistelPermute(r, n_rows, feistel_bits, air_perm_seed, static_cast<uint32_t>(real_f))
                                    : r;
          const uint8_t bin = col_bins[src_r];
          const int64_t qw = static_cast<int64_t>(llrint(static_cast<double>(inbag_b[r]) * d_class_w[c] * scale_cw));
          atomicAdd(&s_cls_u[static_cast<int32_t>(bin) * tile_n + (c - c_base)], static_cast<cuda_ull_t>(qw));
        }
        __syncthreads();
        double acc_num = 0.0;
        for (int32_t lc = 0; lc < tile_n; ++lc) {
          const int32_t c = c_base + lc;
          const double val = static_cast<double>(static_cast<int64_t>(s_cls_u[threadIdx.x * tile_n + lc])) / scale_cw;
          acc_num += static_cast<double>(c) * val;
        }
        s_cat_key_num[threadIdx.x] += acc_num;
        __syncthreads();
      }
    }

    if (threadIdx.x == 0) {
      double order_keys[255];
      int32_t n_act = 0;
      for (int32_t b = 0; b < nbins; ++b) {
        if (s_w[b] > 0.0) {
          s_order_bins[n_act] = b;
          order_keys[n_act] = is_cat_order ? (s_cat_key_num[b] / s_w[b]) : static_cast<double>(b);
          ++n_act;
        }
      }
      if (is_cat_order && n_act > 1) {
        for (int32_t i = 1; i < n_act; ++i) {
          const double ki = order_keys[i];
          const int32_t bi = s_order_bins[i];
          int32_t j = i - 1;
          while (j >= 0 && (order_keys[j] > ki || (order_keys[j] == ki && s_order_bins[j] > bi))) {
            order_keys[j + 1] = order_keys[j];
            s_order_bins[j + 1] = s_order_bins[j];
            --j;
          }
          order_keys[j + 1] = ki;
          s_order_bins[j + 1] = bi;
        }
      }
      s_n_act = n_act;
    }
    __syncthreads();

    const int32_t n_act = s_n_act;
    const bool split_missing = sklearn_rules != 0 && n_act >= 1 && s_w[kRangerMissingBin] > 0.0;
    if (n_act <= 1 && !split_missing) {
      if (threadIdx.x == 0) {
        d_cand_out[out_idx].score = -1e300;
        d_cand_out[out_idx].imp_gain = 0.0;
        d_cand_out[out_idx].feat_id = -1;
        d_cand_out[out_idx].varies = 0u;
        d_cand_out[out_idx].child_const = 0u;
      }
      return;
    }

    // Tile across classes in chunks of 16: accumulate prefix sum-of-squares for every cut position!
    const double* parent_cls = d_node_cls + static_cast<size_t>(orig_s) * static_cast<size_t>(num_classes);
    for (int32_t c_base = 0; c_base < num_classes; c_base += kTileC) {
      const int32_t c_end = (c_base + kTileC < num_classes) ? (c_base + kTileC) : num_classes;
      const int32_t tile_n = c_end - c_base;
      for (int32_t k = static_cast<int32_t>(threadIdx.x); k < 256 * tile_n; k += static_cast<int32_t>(blockDim.x)) {
        s_cls_u[k] = 0ULL;
      }
      __syncthreads();
      for (int32_t i = node.start + static_cast<int32_t>(threadIdx.x); i < node.end;
           i += static_cast<int32_t>(blockDim.x)) {
        const int32_t r = rows_b[i];
        const int32_t c = static_cast<int32_t>(d_y[r]);
        if (c < c_base || c >= c_end) continue;
        const int32_t src_r = is_shadow
                                  ? RFFeistelPermute(r, n_rows, feistel_bits, air_perm_seed, static_cast<uint32_t>(real_f))
                                  : r;
        const uint8_t bin = col_bins[src_r];
        const int64_t qw = static_cast<int64_t>(llrint(static_cast<double>(inbag_b[r]) * d_class_w[c] * scale_cw));
        atomicAdd(&s_cls_u[static_cast<int32_t>(bin) * tile_n + (c - c_base)], static_cast<cuda_ull_t>(qw));
      }
      __syncthreads();

      if (c_base == 0 && num_classes == 2 && split_rule == kRangerSplitHellinger) {
        s_c0[threadIdx.x] = static_cast<double>(static_cast<int64_t>(s_cls_u[threadIdx.x * 2])) / scale_cw;
        s_c1[threadIdx.x] = static_cast<double>(static_cast<int64_t>(s_cls_u[threadIdx.x * 2 + 1])) / scale_cw;
      }

      if (threadIdx.x == 0) {
        for (int32_t lc = 0; lc < tile_n; ++lc) {
          const int32_t c = c_base + lc;
          const double miss_c =
              static_cast<double>(static_cast<int64_t>(s_cls_u[kRangerMissingBin * tile_n + lc])) / scale_cw;
          double pc = miss_c;
          for (int32_t pos = 0; pos < n_act; ++pos) {
            pc += static_cast<double>(static_cast<int64_t>(s_cls_u[s_order_bins[pos] * tile_n + lc])) / scale_cw;
          }
          double acc_c = 0.0;
          for (int32_t pos = 0; pos < n_act - 1 + (split_missing ? 1 : 0); ++pos) {
            acc_c += static_cast<double>(static_cast<int64_t>(s_cls_u[s_order_bins[pos] * tile_n + lc])) / scale_cw;
            const double rc0 = pc - acc_c;
            s_l_sq_m0[pos] += acc_c * acc_c;
            s_r_sq_m0[pos] += rc0 * rc0;
            const double lc1 = acc_c + miss_c;
            const double rc1 = pc - lc1;
            s_l_sq_m1[pos] += lc1 * lc1;
            s_r_sq_m1[pos] += rc1 * rc1;
          }
          (void)parent_cls[c];
        }
      }
      __syncthreads();
    }

    if (threadIdx.x == 0) {
      CandSplitDev best{};
      best.score = -1e300;
      best.imp_gain = 0.0;
      best.feat_id = -1;
      best.varies = 1u;
      best.has_missing = (s_w[kRangerMissingBin] > 0.0) ? 1u : 0u;

      uint8_t et_mask[255];
      if (split_rule == kRangerSplitExtraTrees) {
        for (int32_t i = 0; i < n_act; ++i) et_mask[i] = 0u;
        if (n_act == 1) et_mask[0] = 1u;
        const int32_t n_rs = (n_act == 1) ? 0 : ((num_random_splits > 1) ? num_random_splits : 1);
        for (int32_t k = 0; k < n_rs; ++k) {
          const uint32_t u = RFCutBits(sklearn_rules, node.key, node.tree_id, feat_id, k, seed);
          et_mask[static_cast<int32_t>(u % static_cast<uint32_t>(n_act - 1))] = 1u;
        }
      }

      const double miss_w = s_w[kRangerMissingBin];
      const int32_t n_miss_dirs = (miss_w > 0.0) ? 2 : 1;
      double pw_eff = miss_w;
      for (int32_t pos = 0; pos < n_act; ++pos) pw_eff += s_w[s_order_bins[pos]];
      const double parent_gini_s = pstat.parent_gini_s;

      double acc_w = 0.0;
      double acc_c0 = 0.0;
      double acc_c1 = 0.0;
      int32_t acc_rows = 0;
      for (int32_t pos = 0; pos < n_act - 1 + (split_missing ? 1 : 0); ++pos) {
        const int32_t b = s_order_bins[pos];
        acc_w += s_w[b];
        if (min_bucket > 1) acc_rows += s_rows[b];
        if (num_classes == 2 && split_rule == kRangerSplitHellinger) {
          acc_c0 += s_c0[b];
          acc_c1 += s_c1[b];
        }
        if (split_rule == kRangerSplitExtraTrees && et_mask[pos] == 0u) continue;

        for (int32_t md = 0; md < (pos == n_act - 1 ? 1 : n_miss_dirs); ++md) {
          const bool m_left = (md == 1);
          const double lw = acc_w + (m_left ? miss_w : 0.0);
          const double rw = pos == n_act - 1 ? miss_w : pw_eff - lw;
          if (!sizes_ok(lw, rw, acc_rows + ((m_left && min_bucket > 1) ? s_rows[kRangerMissingBin] : 0))) continue;

          const double l_sq = m_left ? s_l_sq_m1[pos] : s_l_sq_m0[pos];
          const double r_sq = m_left ? s_r_sq_m1[pos] : s_r_sq_m0[pos];
          const double gini_gain = (l_sq / lw + r_sq / rw) - parent_gini_s;

          double cand_score = gini_gain;
          double cand_imp = (gini_gain > 0.0) ? gini_gain : 0.0;
          if (split_rule == kRangerSplitHellinger && num_classes == 2) {
            const double l0 = acc_c0 + (m_left ? s_c0[kRangerMissingBin] : 0.0);
            const double l1 = acc_c1 + (m_left ? s_c1[kRangerMissingBin] : 0.0);
            cand_score = RFHellingerScore(l0, l1, parent_cls[0], parent_cls[1]);
          }

          if (cand_score > min_score && cand_score > best.score) {
            best.score = cand_score;
            best.imp_gain = cand_imp;
            best.feat_id = feat_id;
            best.default_left = m_left ? 1u : 0u;
            best.is_cat = is_cat_order ? 1u : 0u;
            best.bin_thr = static_cast<uint8_t>(b);
            best.next_bin = (pos + 1 < n_act) ? static_cast<uint8_t>(s_order_bins[pos + 1]) : kRangerMissingBin;
            {
              const bool hm = (best.has_missing != 0u);
              uint8_t cc = 0u;
              if (pos == 0 && !(hm && m_left)) cc |= 1u;
              if ((pos == n_act - 2 && !(hm && !m_left)) || pos == n_act - 1) cc |= 2u;
              best.child_const = cc;
            }
            if (is_cat_order) {
              for (int k = 0; k < 4; ++k) best.cat_mask[k] = 0ULL;
              for (int32_t k = 0; k <= pos; ++k) {
                CatBitsetSetDev(best.cat_mask, static_cast<uint8_t>(s_order_bins[k]));
              }
            }
          }
        }
      }
      d_cand_out[out_idx] = best;
    }
  }
}

// Deterministic reduction across candidates for each splittable node; updates device known-constant bitsets in-place.
__global__ void RangerReduceBestSplitKernel(
    const CandSplitDev* d_cand_out,
    const int32_t* d_cands,
    const int32_t* d_orig_idx,
    int32_t n_spl,
    int32_t max_cands,
    int32_t cands_stride,
    int32_t first_only,  // take the first candidate that varies in the node instead of the best one
    int32_t const_words,
    uint32_t* d_const_bits,
    int32_t* d_const_cnt,
    CandSplitDev* d_best_split) {
  const int32_t s_idx = static_cast<int32_t>(blockIdx.x);
  if (s_idx >= n_spl || threadIdx.x != 0) return;
  const int32_t base = s_idx * max_cands;
  const int32_t cand_base = s_idx * cands_stride;
  uint32_t* cbits = (d_const_bits != nullptr)
                        ? (d_const_bits + static_cast<size_t>(d_orig_idx[s_idx]) * static_cast<size_t>(const_words))
                        : nullptr;
  int32_t ccnt = (d_const_cnt != nullptr) ? d_const_cnt[d_orig_idx[s_idx]] : 0;
  CandSplitDev best{};
  best.score = -1e300;
  best.imp_gain = 0.0;
  best.feat_id = -1;
  bool first_found = false;
  for (int32_t ck = 0; ck < max_cands; ++ck) {
    const CandSplitDev c = d_cand_out[base + ck];
    if (cbits != nullptr && c.varies == 0u) {
      const int32_t fid = d_cands[cand_base + ck];
      if (fid >= 0) {
        const uint32_t mask = 1u << (fid & 31);
        if ((cbits[fid >> 5] & mask) == 0u) {
          cbits[fid >> 5] |= mask;
          ++ccnt;
        }
      }
    }
    if (first_only != 0) {
      if (!first_found && c.varies != 0u) {
        best = c;
        first_found = true;
        if (cbits == nullptr) break;
      }
      continue;
    }
    const uint8_t varies = best.varies | c.varies;
    best.varies = varies;
    if (c.feat_id >= 0 &&
        (c.score > best.score ||
         (c.score == best.score && (best.feat_id < 0 || c.feat_id < best.feat_id)))) {
      best = c;
      best.varies = varies;
    }
  }
  if (d_const_cnt != nullptr) d_const_cnt[d_orig_idx[s_idx]] = ccnt;
  d_best_split[s_idx] = best;
}

// Deterministic 2-pass block partition of each split node's slice [start, end) in d_row_idx.
__global__ void RangerPartitionNodeKernel(
    const ActiveNodeDev* spl_nodes,
    const CandSplitDev* d_best_split,
    int32_t n_spl,
    int32_t n_rows,
    int32_t n_features,
    uint32_t seed,
    int32_t feistel_bits,
    const uint8_t* d_bins,
    int32_t* d_row_idx,
    int32_t* d_row_tmp,
    int32_t* d_mid) {
  const int32_t s_idx = static_cast<int32_t>(blockIdx.x);
  if (s_idx >= n_spl) return;
  const CandSplitDev best = d_best_split[s_idx];
  const ActiveNodeDev node = spl_nodes[s_idx];
  const int32_t len = node.end - node.start;
  if (best.feat_id < 0 || len <= 1) {
    if (threadIdx.x == 0) d_mid[s_idx] = -1;
    return;
  }

  const bool is_shadow = (best.feat_id >= n_features);
  const int32_t real_f = is_shadow ? (best.feat_id - n_features) : best.feat_id;
  const uint8_t* col_bins = d_bins + static_cast<size_t>(real_f) * static_cast<size_t>(n_rows);
  const uint32_t air_perm_seed = seed ^ (static_cast<uint32_t>(node.tree_id + 1) * 0x9E3779B9u);

  const size_t b_off = static_cast<size_t>(node.b) * static_cast<size_t>(n_rows);
  int32_t* rows_in = d_row_idx + b_off + node.start;
  int32_t* rows_tmp = d_row_tmp + b_off + node.start;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t nt = static_cast<int32_t>(blockDim.x);
  const int32_t chunk = (len + nt - 1) / nt;
  const int32_t c_start = tid * chunk;
  const int32_t c_end = (c_start + chunk < len) ? (c_start + chunk) : len;

  auto row_goes_left = [&](int32_t r) -> bool {
    const int32_t src_r = is_shadow
                              ? RFFeistelPermute(r, n_rows, feistel_bits, air_perm_seed, static_cast<uint32_t>(real_f))
                              : r;
    const uint8_t b = col_bins[src_r];
    if (b == kRangerMissingBin) return best.default_left != 0u;
    if (best.is_cat != 0u) return CatBitsetTestDev(best.cat_mask, b);
    return b <= best.bin_thr;
  };

  int32_t my_left = 0;
  int32_t my_right = 0;
  for (int32_t i = c_start; i < c_end; ++i) {
    if (row_goes_left(rows_in[i])) {
      ++my_left;
    } else {
      ++my_right;
    }
  }

  __shared__ int32_t s_left[256];
  __shared__ int32_t s_right[256];
  __shared__ int32_t s_total_left;
  s_left[tid] = my_left;
  s_right[tid] = my_right;
  __syncthreads();

  if (tid == 0) {
    int32_t acc_l = 0;
    int32_t acc_r = 0;
    for (int32_t t = 0; t < nt; ++t) {
      const int32_t vl = s_left[t];
      const int32_t vr = s_right[t];
      s_left[t] = acc_l;
      s_right[t] = acc_r;
      acc_l += vl;
      acc_r += vr;
    }
    s_total_left = acc_l;
  }
  __syncthreads();

  const int32_t total_left = s_total_left;
  if (total_left <= 0 || total_left >= len) {
    if (tid == 0) d_mid[s_idx] = -1;
    return;
  }

  int32_t l_pos = s_left[tid];
  int32_t r_pos = total_left + s_right[tid];
  for (int32_t i = c_start; i < c_end; ++i) {
    const int32_t r = rows_in[i];
    if (row_goes_left(r)) {
      rows_tmp[l_pos++] = r;
    } else {
      rows_tmp[r_pos++] = r;
    }
  }
  __syncthreads();

  for (int32_t i = tid; i < len; i += nt) {
    rows_in[i] = rows_tmp[i];
  }
  if (tid == 0) {
    d_mid[s_idx] = node.start + total_left;
  }
}

}  // namespace

std::unique_ptr<RangerForestModel> FitRangerForestCUDA(const RangerFitInput& input,
                                                       const RangerParams& given_params) {
  if (input.x == nullptr || input.y == nullptr || input.n_rows <= 0 || input.n_features <= 0) {
    Log::Fatal("FitRangerForestCUDA: x, y must be non-null and n_rows, n_features > 0.");
  }
  if (given_params.split_rule == kRangerSplitGeurts) {
    return ranger_detail::FitGeurtsForestCUDA(input, given_params);
  }
  const RangerParams params = ranger_detail::ResolveRangerParams(input, given_params);

  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    Log::Fatal("FitRangerForestCUDA: no usable CUDA device found.");
  }
  const int dev_id = (params.gpu_device_id >= 0 && params.gpu_device_id < dev_count) ? params.gpu_device_id : 0;
  RF_CUDA_CHECK(cudaSetDevice(dev_id));

  const int32_t n = input.n_rows;
  const int32_t P = input.n_features;
  const int32_t T = std::max(1, params.num_trees);
  const int32_t C = (params.task_type == kRangerTaskRegression) ? 1 : std::max(2, input.num_classes);
  const bool is_reg = (params.task_type == kRangerTaskRegression);
  const int32_t n_threads = (params.num_threads > 0) ? params.num_threads : OMP_NUM_THREADS();
  const int32_t mtry = (params.mtry > 0) ? params.mtry
                                         : std::max<int32_t>(1, static_cast<int32_t>(std::sqrt(static_cast<double>(P))));
  const bool air_mode = (params.importance_mode == kRangerImpImpurityCorrected);
  const bool sklearn_rules = params.sklearn_rules != 0;
  const int32_t depth_cap = sklearn_rules ? std::numeric_limits<int32_t>::max() - 1 : ranger_detail::kMaxDepthCap;
  const int32_t max_depth = (params.max_depth > 0) ? std::min(params.max_depth, depth_cap) : depth_cap;
  const int32_t min_bucket = std::max(1, params.min_bucket);
  const int32_t min_node_size = std::max(1, params.min_node_size);
  const int32_t feistel_bits = RFComputeFeistelBits(n);

  ranger_detail::BinnedRangerData binned = ranger_detail::BinForForest(input, params, n_threads);

  std::vector<double> class_w(static_cast<size_t>(C), 1.0);
  double max_cw = 1.0;
  if (input.class_weights != nullptr && !is_reg) {
    for (int32_t c = 0; c < C; ++c) {
      class_w[static_cast<size_t>(c)] = std::max(0.0, input.class_weights[c]);
      max_cw = std::max(max_cw, class_w[static_cast<size_t>(c)]);
    }
  }

  std::vector<double> y_log, y_log1m;
  double max_abs_y = 1.0;
  double max_abs_y2 = 1.0;
  double max_abs_logy = 1.0;
  double max_abs_log1my = 1.0;
  if (is_reg) {
    for (int32_t r = 0; r < n; ++r) {
      if (std::isfinite(input.y[r]) && (!sklearn_rules || ranger_detail::CanDraw(input, params, r))) {
        const double ay = std::fabs(static_cast<double>(input.y[r]));
        if (ay > max_abs_y) max_abs_y = ay;
      }
    }
    max_abs_y2 = max_abs_y * max_abs_y;
    if (params.split_rule == kRangerSplitBeta) {
      y_log.resize(static_cast<size_t>(n));
      y_log1m.resize(static_cast<size_t>(n));
      for (int32_t r = 0; r < n; ++r) {
        const double yv = std::max(1e-6, std::min(1.0 - 1e-6, static_cast<double>(input.y[r])));
        y_log[static_cast<size_t>(r)] = std::log(yv);
        y_log1m[static_cast<size_t>(r)] = std::log1p(-yv);
        max_abs_logy = std::max(max_abs_logy, std::fabs(y_log[static_cast<size_t>(r)]));
        max_abs_log1my = std::max(max_abs_log1my, std::fabs(y_log1m[static_cast<size_t>(r)]));
      }
    }
  }

  const int64_t max_total_w = static_cast<int64_t>(n) * 16LL;
  const double scale_y = ComputeFixedPointScaleHost(max_abs_y, max_total_w);
  const double scale_y2 = ComputeFixedPointScaleHost(max_abs_y2, max_total_w);
  const double scale_logy = ComputeFixedPointScaleHost(max_abs_logy, max_total_w);
  const double scale_log1my = ComputeFixedPointScaleHost(max_abs_log1my, max_total_w);
  const double scale_cw = ComputeFixedPointScaleHost(max_cw, max_total_w);

  std::vector<uint8_t> always_mask(static_cast<size_t>(P), 0u);
  std::vector<int32_t> always_list;
  if (input.always_split_vars != nullptr && input.n_always_split > 0) {
    for (int32_t i = 0; i < input.n_always_split; ++i) {
      const int32_t f = input.always_split_vars[i];
      if (f >= 0 && f < P && always_mask[static_cast<size_t>(f)] == 0u) {
        always_mask[static_cast<size_t>(f)] = 1u;
        always_list.push_back(f);
      }
    }
  }
  std::vector<int32_t> non_always_pool;
  non_always_pool.reserve(static_cast<size_t>(P));
  for (int32_t f = 0; f < P; ++f) {
    if (always_mask[static_cast<size_t>(f)] == 0u) non_always_pool.push_back(f);
  }

  // Upload shared binned matrix and metadata ONCE to GPU!
  CudaBuf<uint8_t> d_bins;
  CudaBuf<int32_t> d_num_bins;
  CudaBuf<uint8_t> d_is_cat;
  CudaBuf<float> d_y;
  CudaBuf<double> d_y_log, d_y_log1m, d_class_w;
  d_bins.Upload(binned.bins.data(), binned.bins.size());
  d_num_bins.Upload(binned.num_bins.data(), binned.num_bins.size());
  d_is_cat.Upload(binned.is_categorical.data(), binned.is_categorical.size());
  d_y.Upload(input.y, static_cast<size_t>(n));
  if (!y_log.empty()) {
    d_y_log.Upload(y_log.data(), y_log.size());
    d_y_log1m.Upload(y_log1m.data(), y_log1m.size());
  }
  d_class_w.Upload(class_w.data(), class_w.size());

  auto model = std::make_unique<RangerForestModel>();
  model->params = params;
  model->n_rows = n;
  model->n_features = P;
  model->num_classes = C;
  model->used_cuda = true;
  model->num_bins = binned.num_bins;
  model->bin_offsets = binned.bin_offsets;
  model->bin_bounds = binned.bin_bounds;
  model->is_categorical = binned.is_categorical;
  model->trees.resize(static_cast<size_t>(T));

  std::vector<uint16_t> inbag_all(static_cast<size_t>(n) * static_cast<size_t>(T), 0u);
  std::vector<double> imp_real(static_cast<size_t>(P), 0.0);
  std::vector<double> imp_shadow(static_cast<size_t>(P), 0.0);
  std::vector<std::vector<double>> tree_imp;  // the normalized importances of scikit-learn need them per tree
  if (sklearn_rules) tree_imp.assign(static_cast<size_t>(T), std::vector<double>(static_cast<size_t>(P), 0.0));

  // Batch trees to maximize SM occupancy while bounding per-batch row and device bitset buffers to <= 256 MiB.
  const int32_t total_feats = air_mode ? (2 * P) : P;
  const int32_t const_words = sklearn_rules ? ((total_feats + 31) / 32) : 0;
  int32_t max_b_by_mem = std::max<int32_t>(1, static_cast<int32_t>((32 * 1024 * 1024) / std::max<int32_t>(1, n)));
  if (sklearn_rules && const_words > 0) {
    // Both current level (<= n/2 splittable parents) and next level (<= n children) coexist during copy: budget 2 * n.
    const size_t bytes_per_tree =
        std::max<size_t>(1, static_cast<size_t>(std::max(1, n)) * 2u * static_cast<size_t>(const_words) * sizeof(uint32_t));
    const int32_t max_b_by_const =
        std::max<int32_t>(1, static_cast<int32_t>((256ULL * 1024ULL * 1024ULL) / bytes_per_tree));
    max_b_by_mem = std::min(max_b_by_mem, max_b_by_const);
  }
  const int32_t batch_size = std::min<int32_t>(T, std::min<int32_t>(64, max_b_by_mem));

  CudaBuf<uint16_t> d_inbag;
  CudaBuf<int32_t> d_row_idx;
  CudaBuf<int32_t> d_row_tmp;
  CudaBuf<ActiveNodeDev> d_active;
  CudaBuf<ActiveNodeDev> d_spl_nodes;
  CudaBuf<int32_t> d_spl_orig_idx;
  CudaBuf<NodeStatDev> d_stats;
  CudaBuf<double> d_node_cls;
  CudaBuf<int32_t> d_cands;
  CudaBuf<CandSplitDev> d_cand_out;
  CudaBuf<CandSplitDev> d_best_split;
  CudaBuf<int32_t> d_mid;
  CudaBuf<ActiveNodeDev> d_open_nodes;
  CudaBuf<int32_t> d_open_orig;
  CudaBuf<CandSplitDev> d_open_best;
  CudaBuf<double> d_min_weight;
  CudaBuf<uint32_t> d_const_cur, d_const_next;
  CudaBuf<int32_t> d_cnt_cur, d_cnt_next;
  CudaBuf<RangerParentConstDev> d_parent_const;
  CudaBuf<int32_t> d_always_list_dev, d_non_always_pool_dev;
  CudaBuf<int32_t> d_cursor, d_open_idx, d_max_width;

  const int32_t pool_n = static_cast<int32_t>(non_always_pool.size());
  const int32_t total_pool = air_mode ? (2 * pool_n) : pool_n;
  const int32_t pool_feistel_bits = RFComputeFeistelBits(total_pool);
  const bool uniform_select = (input.split_select_weights == nullptr);
  const int32_t max_cands =
      std::max<int32_t>(1, (air_mode ? 2 : 1) * static_cast<int32_t>(always_list.size()) +
                               std::min<int32_t>(mtry, total_pool));
  if (sklearn_rules && uniform_select) {
    if (!always_list.empty()) d_always_list_dev.Upload(always_list.data(), always_list.size());
    if (!non_always_pool.empty()) d_non_always_pool_dev.Upload(non_always_pool.data(), non_always_pool.size());
    d_max_width.Alloc(1);
  }

  std::vector<uint16_t> h_inbag_batch;
  std::vector<int32_t> h_row_idx_batch;

  auto add_node = [&](RangerTree* tree) -> int32_t {
    const int32_t id = static_cast<int32_t>(tree->left_child.size());
    tree->left_child.push_back(-1);
    tree->right_child.push_back(-1);
    tree->split_feature.push_back(-1);
    tree->split_threshold.push_back(0.0);
    tree->split_bin.push_back(0u);
    tree->default_left.push_back(1u);
    tree->is_cat_split.push_back(0u);
    tree->cat_mask_offset.push_back(-1);
    tree->leaf_count.push_back(0);
    for (int32_t c = 0; c < C; ++c) tree->node_values.push_back(0.0);
    return id;
  };

  for (int32_t t0 = 0; t0 < T; t0 += batch_size) {
    const int32_t B = std::min<int32_t>(batch_size, T - t0);
    h_inbag_batch.assign(static_cast<size_t>(B) * static_cast<size_t>(n), 0u);
    h_row_idx_batch.assign(static_cast<size_t>(B) * static_cast<size_t>(n), 0);

    std::vector<int32_t> root_len(static_cast<size_t>(B), 0);
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int32_t b = 0; b < B; ++b) {
      std::vector<uint16_t> t_inbag;
      std::vector<int32_t> t_rows;
      ranger_detail::SampleTreeRows(input, params, t0 + b, &t_inbag, &t_rows);
      std::memcpy(h_inbag_batch.data() + static_cast<size_t>(b) * static_cast<size_t>(n),
                  t_inbag.data(), static_cast<size_t>(n) * sizeof(uint16_t));
      if (!t_rows.empty()) {
        std::memcpy(h_row_idx_batch.data() + static_cast<size_t>(b) * static_cast<size_t>(n),
                    t_rows.data(), t_rows.size() * sizeof(int32_t));
      }
      root_len[static_cast<size_t>(b)] = static_cast<int32_t>(t_rows.size());
      for (int32_t r = 0; r < n; ++r) {
        inbag_all[static_cast<size_t>(r) * static_cast<size_t>(T) + static_cast<size_t>(t0 + b)] =
            t_inbag[static_cast<size_t>(r)];
      }
    }

    d_inbag.Upload(h_inbag_batch.data(), h_inbag_batch.size());
    d_row_idx.Upload(h_row_idx_batch.data(), h_row_idx_batch.size());
    d_row_tmp.Alloc(h_row_idx_batch.size());

    std::vector<ActiveNodeDev> active;
    active.reserve(static_cast<size_t>(B));
    for (int32_t b = 0; b < B; ++b) {
      const int32_t root_id = add_node(&model->trees[static_cast<size_t>(t0 + b)]);
      active.push_back(ActiveNodeDev{b, t0 + b, root_id, 0, root_len[static_cast<size_t>(b)],
                                    sklearn_rules ? GeurtsRootKey(params.seed, t0 + b) : 0u});
    }
    if (sklearn_rules) {
      d_const_cur.Alloc(active.size() * static_cast<size_t>(const_words));
      d_cnt_cur.Alloc(active.size());
      RF_CUDA_CHECK(cudaMemsetAsync(d_const_cur.ptr, 0,
                                    active.size() * static_cast<size_t>(const_words) * sizeof(uint32_t), nullptr));
      RF_CUDA_CHECK(cudaMemsetAsync(d_cnt_cur.ptr, 0, active.size() * sizeof(int32_t), nullptr));
    }

    std::vector<std::vector<std::pair<int32_t, std::pair<int32_t, int32_t>>>> quant_leaf_ranges(static_cast<size_t>(B));

    for (int32_t depth = 0; depth <= max_depth && !active.empty(); ++depth) {
      const int32_t n_act = static_cast<int32_t>(active.size());
      d_active.Upload(active.data(), active.size());
      d_stats.Alloc(active.size());
      if (!is_reg) {
        d_node_cls.Alloc(active.size() * static_cast<size_t>(C));
      }

      RangerComputeNodeStatsKernel<<<n_act, 256>>>(
          d_active.ptr, n_act, n, C, is_reg ? 1 : 0, params.split_rule, min_node_size,
          min_bucket, params.sklearn_rules, depth, max_depth, d_row_idx.ptr, d_inbag.ptr, d_y.ptr, d_y_log.ptr, d_y_log1m.ptr,
          d_class_w.ptr, d_stats.ptr, d_node_cls.ptr);
      RF_CUDA_CHECK(cudaGetLastError());

      std::vector<NodeStatDev> h_stats(active.size());
      RF_CUDA_CHECK(cudaMemcpy(h_stats.data(), d_stats.ptr, active.size() * sizeof(NodeStatDev), cudaMemcpyDeviceToHost));
      if (depth == 0) {  // the roots, in the order of the batch
        std::vector<double> min_weight(h_stats.size());
        for (size_t b = 0; b < h_stats.size(); ++b) {
          min_weight[b] = RFMinChildWeight(params.min_weight_fraction, h_stats[b].parent_w);
        }
        d_min_weight.Upload(min_weight.data(), min_weight.size());
      }
      std::vector<double> h_node_cls;
      if (!is_reg) {
        h_node_cls.resize(active.size() * static_cast<size_t>(C));
        RF_CUDA_CHECK(cudaMemcpy(h_node_cls.data(), d_node_cls.ptr, h_node_cls.size() * sizeof(double), cudaMemcpyDeviceToHost));
      }

      std::vector<ActiveNodeDev> spl_nodes;
      std::vector<int32_t> spl_orig_idx;
      spl_nodes.reserve(active.size());
      spl_orig_idx.reserve(active.size());

      for (int32_t s = 0; s < n_act; ++s) {
        const ActiveNodeDev& node = active[static_cast<size_t>(s)];
        const NodeStatDev& st = h_stats[static_cast<size_t>(s)];
        RangerTree& tree = model->trees[static_cast<size_t>(node.tree_id)];
        tree.leaf_count[static_cast<size_t>(node.nid)] = st.total_inbag_cnt;
        if (is_reg) {
          tree.node_values[static_cast<size_t>(node.nid)] = st.mean_y;
        } else {
          const double inv_w = (st.parent_w > 0.0) ? (1.0 / st.parent_w) : (1.0 / static_cast<double>(C));
          for (int32_t c = 0; c < C; ++c) {
            const double sum = h_node_cls[static_cast<size_t>(s) * static_cast<size_t>(C) + static_cast<size_t>(c)];
            double share = (st.parent_w > 0.0) ? sum * inv_w : inv_w;
            if (sklearn_rules && st.parent_w > 0.0) share = sum / st.parent_w;  // rounded as on the CPU
            tree.node_values[static_cast<size_t>(node.nid) * static_cast<size_t>(C) + static_cast<size_t>(c)] = share;
          }
        }
        if (st.can_split != 0) {
          spl_nodes.push_back(node);
          spl_orig_idx.push_back(s);
        } else if (params.quantreg != 0 && is_reg) {
          quant_leaf_ranges[static_cast<size_t>(node.b)].push_back({node.nid, {node.start, node.end}});
        }
      }

      if (spl_nodes.empty()) break;

      // Chunk splittable nodes so gridDim.y <= 4096 and candidate buffers stay bounded.
      constexpr int32_t kMaxChunk = 4096;
      std::vector<ActiveNodeDev> next_active;
      next_active.reserve(spl_nodes.size() * 2);
      std::vector<RangerParentConstDev> next_parent_const;
      if (sklearn_rules) next_parent_const.reserve(spl_nodes.size() * 2);

      const auto search = [&](const ActiveNodeDev* nodes, const int32_t* orig_idx, int32_t n_nodes, int32_t n_cands,
                              int32_t cands_stride, bool first_only, CandSplitDev* out, bool check_const_in_hist) {
        const dim3 grid_hist(static_cast<uint32_t>(n_cands), static_cast<uint32_t>(n_nodes), 1u);
        const auto kernel = is_reg ? RangerHistAndSplitKernel<true> : RangerHistAndSplitKernel<false>;
        kernel<<<grid_hist, 256>>>(
            nodes, orig_idx, d_stats.ptr, d_node_cls.ptr, d_cands.ptr,
            n_nodes, n_cands, cands_stride, n, P, C, params.split_rule, params.sklearn_rules, min_bucket,
            d_min_weight.ptr, params.num_random_splits,
            params.alpha, params.minprop, params.respect_unordered_factors, params.seed, feistel_bits,
            scale_y, scale_y2, scale_logy, scale_log1my, scale_cw,
            d_bins.ptr, d_num_bins.ptr, d_is_cat.ptr, d_row_idx.ptr, d_inbag.ptr,
            d_y.ptr, d_y_log.ptr, d_y_log1m.ptr, d_class_w.ptr,
            check_const_in_hist ? d_const_cur.ptr : nullptr, const_words, d_cand_out.ptr);
        RF_CUDA_CHECK(cudaGetLastError());
        RangerReduceBestSplitKernel<<<n_nodes, 1>>>(
            d_cand_out.ptr, d_cands.ptr, orig_idx, n_nodes, n_cands, cands_stride, first_only ? 1 : 0,
            const_words, sklearn_rules ? d_const_cur.ptr : nullptr, sklearn_rules ? d_cnt_cur.ptr : nullptr, out);
        RF_CUDA_CHECK(cudaGetLastError());
      };

      for (int32_t c0 = 0; c0 < static_cast<int32_t>(spl_nodes.size()); c0 += kMaxChunk) {
        const int32_t n_spl = std::min<int32_t>(kMaxChunk, static_cast<int32_t>(spl_nodes.size()) - c0);
        std::vector<CandSplitDev> h_best(static_cast<size_t>(n_spl));
        for (auto& b_out : h_best) {
          b_out = CandSplitDev{};
          b_out.score = -1e300;
          b_out.feat_id = -1;
        }
        bool best_on_device = false;

        d_spl_nodes.Upload(spl_nodes.data() + c0, static_cast<size_t>(n_spl));
        d_spl_orig_idx.Upload(spl_orig_idx.data() + c0, static_cast<size_t>(n_spl));
        d_best_split.Alloc(static_cast<size_t>(n_spl));
        d_mid.Alloc(static_cast<size_t>(n_spl));

        if (!sklearn_rules || !uniform_select) {
          // Non-sklearn_rules or weighted split_select_weights: draw bounded slices on host; when sklearn_rules,
          // RangerHistAndSplitKernel skips known-constant features in O(1) on device and RangerReduceBestSplitKernel
          // updates d_const_cur in-place without D2H candidate-flag transfers.
          std::vector<int32_t> h_cands(static_cast<size_t>(n_spl) * static_cast<size_t>(max_cands), -1);
          #pragma omp parallel num_threads(n_threads) if (n_spl >= 64)
          {
            std::vector<int32_t> local_cands;
            local_cands.reserve(static_cast<size_t>(max_cands));
            #pragma omp for schedule(static)
            for (int32_t i = 0; i < n_spl; ++i) {
              const ActiveNodeDev& node = spl_nodes[static_cast<size_t>(c0 + i)];
              ranger_detail::SampleCandidateFeatures(input, params, node.tree_id, node.key, mtry, air_mode,
                                                     always_mask, always_list, non_always_pool, &local_cands);
              const int32_t cnt = std::min<int32_t>(max_cands, static_cast<int32_t>(local_cands.size()));
              for (int32_t k = 0; k < cnt; ++k) {
                h_cands[static_cast<size_t>(i) * static_cast<size_t>(max_cands) + static_cast<size_t>(k)] =
                    local_cands[static_cast<size_t>(k)];
              }
            }
          }
          d_cands.Upload(h_cands.data(), h_cands.size());
          d_cand_out.Alloc(h_cands.size());
          search(d_spl_nodes.ptr, d_spl_orig_idx.ptr, n_spl, max_cands, max_cands, false, d_best_split.ptr,
                 sklearn_rules);
          RF_CUDA_CHECK(cudaMemcpy(h_best.data(), d_best_split.ptr, h_best.size() * sizeof(CandSplitDev),
                                   cudaMemcpyDeviceToHost));
          best_on_device = true;

          if (sklearn_rules && mtry < total_pool) {
            std::vector<int32_t> open;
            for (int32_t i = 0; i < n_spl; ++i) {
              if (h_best[static_cast<size_t>(i)].varies == 0u) open.push_back(i);
            }
            const bool any_open = !open.empty();
            for (int32_t skip = mtry, width = mtry; !open.empty() && skip < total_pool; skip += width, width *= 2) {
              const int32_t n_open = static_cast<int32_t>(open.size());
              width = std::max(1, std::min({width, total_pool - skip, (1 << 22) / n_open}));
              std::vector<int32_t> more(static_cast<size_t>(n_open) * static_cast<size_t>(width), -1);
              std::vector<ActiveNodeDev> open_nodes(static_cast<size_t>(n_open));
              std::vector<int32_t> open_orig(static_cast<size_t>(n_open));
              #pragma omp parallel num_threads(n_threads) if (n_open >= 64)
              {
                std::vector<int32_t> local_cands;
                #pragma omp for schedule(static)
                for (int32_t i = 0; i < n_open; ++i) {
                  const size_t src = static_cast<size_t>(c0 + open[static_cast<size_t>(i)]);
                  open_nodes[static_cast<size_t>(i)] = spl_nodes[src];
                  open_orig[static_cast<size_t>(i)] = spl_orig_idx[src];
                  ranger_detail::SampleCandidateFeatures(input, params, spl_nodes[src].tree_id, spl_nodes[src].key,
                                                         width, air_mode, always_mask, always_list, non_always_pool,
                                                         &local_cands, skip);
                  std::copy(local_cands.begin(), local_cands.end(),
                            more.begin() + static_cast<size_t>(i) * static_cast<size_t>(width));
                }
              }
              d_open_nodes.Upload(open_nodes.data(), open_nodes.size());
              d_open_orig.Upload(open_orig.data(), open_orig.size());
              d_cands.Upload(more.data(), more.size());
              d_cand_out.Alloc(more.size());
              d_open_best.Alloc(open.size());
              search(d_open_nodes.ptr, d_open_orig.ptr, n_open, width, width, true, d_open_best.ptr, true);
              std::vector<CandSplitDev> h_open(open.size());
              RF_CUDA_CHECK(cudaMemcpy(h_open.data(), d_open_best.ptr, h_open.size() * sizeof(CandSplitDev),
                                       cudaMemcpyDeviceToHost));
              std::vector<int32_t> still_open;
              for (int32_t i = 0; i < n_open; ++i) {
                const int32_t node_i = open[static_cast<size_t>(i)];
                if (h_open[static_cast<size_t>(i)].varies != 0u) {
                  h_best[static_cast<size_t>(node_i)] = h_open[static_cast<size_t>(i)];
                } else {
                  still_open.push_back(node_i);
                }
              }
              open.swap(still_open);
            }
            if (any_open) best_on_device = false;
          }
        } else {
          // sklearn_rules + uniform feature selection: draw candidates, skip known-constant features, and update
          // d_const_cur / d_cnt_cur entirely on the device (zero D2H candidate-flag transfers, zero H2D cand uploads).
          const size_t round0_slots = static_cast<size_t>(n_spl) * static_cast<size_t>(max_cands);
          d_cands.Alloc(round0_slots);
          d_cursor.Alloc(static_cast<size_t>(n_spl));
          RF_CUDA_CHECK(cudaMemsetAsync(d_cands.ptr, 0xFF, round0_slots * sizeof(int32_t), nullptr));
          RF_CUDA_CHECK(cudaMemsetAsync(d_max_width.ptr, 0, sizeof(int32_t), nullptr));
          RangerDrawRound0Kernel<<<static_cast<uint32_t>(n_spl), 128>>>(
              d_spl_nodes.ptr, d_spl_orig_idx.ptr, d_const_cur.ptr, d_cnt_cur.ptr,
              d_always_list_dev.ptr, static_cast<int32_t>(always_list.size()),
              d_non_always_pool_dev.ptr, pool_n, total_pool, pool_feistel_bits,
              n_spl, P, total_feats, mtry, air_mode ? 1 : 0, const_words, max_cands,
              d_cands.ptr, d_cursor.ptr, d_max_width.ptr);
          RF_CUDA_CHECK(cudaGetLastError());
          int32_t round0_width = 0;
          RF_CUDA_CHECK(cudaMemcpy(&round0_width, d_max_width.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost));

          if (round0_width > 0) {
            d_cand_out.Alloc(static_cast<size_t>(n_spl) * static_cast<size_t>(round0_width));
            search(d_spl_nodes.ptr, d_spl_orig_idx.ptr, n_spl, round0_width, max_cands, false, d_best_split.ptr, false);
            RF_CUDA_CHECK(cudaMemcpy(h_best.data(), d_best_split.ptr, h_best.size() * sizeof(CandSplitDev),
                                     cudaMemcpyDeviceToHost));
            best_on_device = true;
          }

          if (mtry < total_pool) {
            std::vector<int32_t> open;
            for (int32_t i = 0; i < n_spl; ++i) {
              if (h_best[static_cast<size_t>(i)].varies == 0u) open.push_back(i);
            }
            bool any_updated = false;
            for (int32_t width = mtry; !open.empty(); width = std::min(width * 2, total_pool)) {
              const int32_t n_open = static_cast<int32_t>(open.size());
              const int32_t cap_width = std::max(1, std::min(width, (1 << 22) / n_open));
              const size_t open_slots = static_cast<size_t>(n_open) * static_cast<size_t>(cap_width);
              d_open_idx.Upload(open.data(), open.size());
              d_open_nodes.Alloc(static_cast<size_t>(n_open));
              d_open_orig.Alloc(static_cast<size_t>(n_open));
              d_cands.Alloc(open_slots);
              RF_CUDA_CHECK(cudaMemsetAsync(d_cands.ptr, 0xFF, open_slots * sizeof(int32_t), nullptr));
              RF_CUDA_CHECK(cudaMemsetAsync(d_max_width.ptr, 0, sizeof(int32_t), nullptr));
              RangerDrawOpenKernel<<<static_cast<uint32_t>(n_open), 128>>>(
                  d_spl_nodes.ptr, d_spl_orig_idx.ptr, d_open_idx.ptr, d_const_cur.ptr, d_cnt_cur.ptr,
                  d_non_always_pool_dev.ptr, pool_n, total_pool, pool_feistel_bits,
                  n_open, P, total_feats, const_words, cap_width,
                  d_open_nodes.ptr, d_open_orig.ptr, d_cursor.ptr, d_cands.ptr, d_max_width.ptr);
              RF_CUDA_CHECK(cudaGetLastError());
              int32_t actual_width = 0;
              RF_CUDA_CHECK(cudaMemcpy(&actual_width, d_max_width.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost));
              if (actual_width <= 0) break;

              d_cand_out.Alloc(static_cast<size_t>(n_open) * static_cast<size_t>(actual_width));
              d_open_best.Alloc(static_cast<size_t>(n_open));
              search(d_open_nodes.ptr, d_open_orig.ptr, n_open, actual_width, cap_width, true, d_open_best.ptr, false);
              std::vector<CandSplitDev> h_open(static_cast<size_t>(n_open));
              RF_CUDA_CHECK(cudaMemcpy(h_open.data(), d_open_best.ptr, h_open.size() * sizeof(CandSplitDev),
                                       cudaMemcpyDeviceToHost));

              std::vector<int32_t> still_open;
              for (int32_t oi = 0; oi < n_open; ++oi) {
                const int32_t node_i = open[static_cast<size_t>(oi)];
                if (h_open[static_cast<size_t>(oi)].varies != 0u) {
                  h_best[static_cast<size_t>(node_i)] = h_open[static_cast<size_t>(oi)];
                  any_updated = true;
                } else {
                  still_open.push_back(node_i);
                }
              }
              open.swap(still_open);
            }
            if (any_updated) best_on_device = false;
          }
        }

        bool any_split = false;
        for (int32_t i = 0; i < n_spl; ++i) {
          if (h_best[static_cast<size_t>(i)].feat_id >= 0) {
            any_split = true;
            break;
          }
        }
        std::vector<int32_t> h_mid(static_cast<size_t>(n_spl), -1);
        if (any_split) {
          if (!best_on_device) d_best_split.Upload(h_best.data(), h_best.size());
          RangerPartitionNodeKernel<<<n_spl, 256>>>(
              d_spl_nodes.ptr, d_best_split.ptr, n_spl, n, P, params.seed, feistel_bits,
              d_bins.ptr, d_row_idx.ptr, d_row_tmp.ptr, d_mid.ptr);
          RF_CUDA_CHECK(cudaGetLastError());
          RF_CUDA_CHECK(cudaMemcpy(h_mid.data(), d_mid.ptr, h_mid.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        }

        for (int32_t i = 0; i < n_spl; ++i) {
          const ActiveNodeDev& node = spl_nodes[static_cast<size_t>(c0 + i)];
          const CandSplitDev& best = h_best[static_cast<size_t>(i)];
          const int32_t mid = h_mid[static_cast<size_t>(i)];
          if (best.feat_id < 0 || mid <= node.start || mid >= node.end) {
            if (params.quantreg != 0 && is_reg) {
              quant_leaf_ranges[static_cast<size_t>(node.b)].push_back({node.nid, {node.start, node.end}});
            }
            continue;
          }

          const bool best_shadow = (best.feat_id >= P);
          const int32_t best_real_f = best_shadow ? (best.feat_id - P) : best.feat_id;
          if (best_shadow) {
            imp_shadow[static_cast<size_t>(best_real_f)] += best.imp_gain;
          } else {
            imp_real[static_cast<size_t>(best_real_f)] += best.imp_gain;
            if (sklearn_rules) tree_imp[static_cast<size_t>(node.tree_id)][static_cast<size_t>(best_real_f)] += best.imp_gain;
          }

          RangerTree& tree = model->trees[static_cast<size_t>(node.tree_id)];
          const int32_t left_id = add_node(&tree);
          const int32_t right_id = add_node(&tree);
          tree.left_child[static_cast<size_t>(node.nid)] = left_id;
          tree.right_child[static_cast<size_t>(node.nid)] = right_id;
          tree.split_feature[static_cast<size_t>(node.nid)] = best_real_f;
          tree.split_bin[static_cast<size_t>(node.nid)] = best.bin_thr;
          tree.default_left[static_cast<size_t>(node.nid)] = ranger_detail::MissingSide(
              params, best.has_missing != 0u, best.default_left, mid - node.start, node.end - mid);
          tree.is_cat_split[static_cast<size_t>(node.nid)] = best.is_cat;
          if (best.is_cat != 0u) {
            const int32_t m_off = static_cast<int32_t>(tree.cat_bitsets.size());
            tree.cat_mask_offset[static_cast<size_t>(node.nid)] = m_off;
            for (int k = 0; k < 4; ++k) tree.cat_bitsets.push_back(best.cat_mask[k]);
            tree.split_threshold[static_cast<size_t>(node.nid)] = 0.0;
          } else {
            binned.SetNumericSplit(best_real_f, best.bin_thr, best.next_bin, node.nid, &tree);
          }

          const auto child_key = [&](int32_t id, bool right) {
            return sklearn_rules ? GeurtsChildKey(node.key, right) : static_cast<uint64_t>(id);
          };
          next_active.push_back(ActiveNodeDev{node.b, node.tree_id, left_id, node.start, mid,
                                              child_key(left_id, false)});
          next_active.push_back(ActiveNodeDev{node.b, node.tree_id, right_id, mid, node.end,
                                              child_key(right_id, true)});
          if (sklearn_rules) {
            const int32_t parent_orig = spl_orig_idx[static_cast<size_t>(c0 + i)];
            next_parent_const.push_back(
                RangerParentConstDev{parent_orig, (best.child_const & 1u) != 0u ? best.feat_id : -1});
            next_parent_const.push_back(
                RangerParentConstDev{parent_orig, (best.child_const & 2u) != 0u ? best.feat_id : -1});
          }
        }
      }

      if (sklearn_rules && !next_active.empty()) {
        const size_t n_next = next_active.size();
        d_parent_const.Upload(next_parent_const.data(), n_next);
        d_const_next.Alloc(n_next * static_cast<size_t>(const_words));
        d_cnt_next.Alloc(n_next);
        RangerCopyConstKernel<<<static_cast<uint32_t>(n_next), 128>>>(
            d_const_cur.ptr, d_cnt_cur.ptr, d_parent_const.ptr, static_cast<int32_t>(n_next), const_words,
            d_const_next.ptr, d_cnt_next.ptr);
        RF_CUDA_CHECK(cudaGetLastError());
        std::swap(d_const_cur.ptr, d_const_next.ptr);
        std::swap(d_const_cur.count, d_const_next.count);
        std::swap(d_cnt_cur.ptr, d_cnt_next.ptr);
        std::swap(d_cnt_cur.count, d_cnt_next.count);
      }
      active = std::move(next_active);
    }

    // Populate quantile regression leaf observation tables if quantreg == 1.
    if (params.quantreg != 0 && is_reg) {
      RF_CUDA_CHECK(cudaMemcpy(h_row_idx_batch.data(), d_row_idx.ptr,
                               h_row_idx_batch.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
      for (int32_t b = 0; b < B; ++b) {
        RangerTree& tree = model->trees[static_cast<size_t>(t0 + b)];
        const int32_t n_nodes = static_cast<int32_t>(tree.left_child.size());
        std::vector<std::pair<int32_t, int32_t>> node_range(static_cast<size_t>(n_nodes), {0, 0});
        for (const auto& kv : quant_leaf_ranges[static_cast<size_t>(b)]) {
          node_range[static_cast<size_t>(kv.first)] = kv.second;
        }
        const int32_t* rows_b = h_row_idx_batch.data() + static_cast<size_t>(b) * static_cast<size_t>(n);
        const uint16_t* inbag_b = h_inbag_batch.data() + static_cast<size_t>(b) * static_cast<size_t>(n);
        tree.leaf_y_offsets.assign(static_cast<size_t>(n_nodes) + 1, 0);
        for (int32_t nid = 0; nid < n_nodes; ++nid) {
          const auto rg = node_range[static_cast<size_t>(nid)];
          for (int32_t i = rg.first; i < rg.second; ++i) {
            const int32_t r = rows_b[i];
            tree.leaf_y_vals.push_back(input.y[r]);
            tree.leaf_y_weights.push_back(static_cast<float>(inbag_b[r]));
          }
          tree.leaf_y_offsets[static_cast<size_t>(nid) + 1] = static_cast<int32_t>(tree.leaf_y_vals.size());
        }
      }
    }
  }

  model->importance_raw.assign(static_cast<size_t>(P), 0.0);
  model->importance_normalized.assign(static_cast<size_t>(P), 0.0);
  if (params.importance_mode == kRangerImpImpurity || params.importance_mode == kRangerImpImpurityCorrected) {
    const double inv_t = 1.0 / static_cast<double>(T);
    double total = 0.0;
    for (int32_t f = 0; f < P; ++f) {
      const double raw_val = air_mode ? ((imp_real[static_cast<size_t>(f)] - imp_shadow[static_cast<size_t>(f)]) * inv_t)
                                      : (imp_real[static_cast<size_t>(f)] * inv_t);
      model->importance_raw[static_cast<size_t>(f)] = raw_val;
      if (raw_val > 0.0) total += raw_val;
    }
    for (int32_t f = 0; f < P; ++f) {
      model->importance_normalized[static_cast<size_t>(f)] =
          (total > 0.0) ? (model->importance_raw[static_cast<size_t>(f)] / total) : 0.0;
    }
    if (sklearn_rules && !air_mode) ranger_detail::AverageTreeImportances(tree_imp, &model->importance_normalized);
  }

  ranger_detail::ComputeOOBAndPermImportance(input, params, binned, inbag_all, model.get());

  if (params.keep_inbag != 0) {
    model->inbag_counts = std::move(inbag_all);
  }
  return model;
}

}  // namespace Falcata

#endif  // USE_CUDA
