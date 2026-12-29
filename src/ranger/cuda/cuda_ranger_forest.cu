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

__device__ __forceinline__ double WarpSumDouble(double val) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
  }
  return val;
}

__device__ __forceinline__ int64_t WarpSumInt64(int64_t val) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
  }
  return val;
}

__device__ __forceinline__ int32_t WarpSumInt(int32_t val) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
  }
  return val;
}

__device__ __forceinline__ float WarpMinFloat(float val) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fminf(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset));
  }
  return val;
}

__device__ __forceinline__ float WarpMaxFloat(float val) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset));
  }
  return val;
}

__device__ __forceinline__ double WarpInclusiveScanDouble(double val) {
  const int lane = static_cast<int>(threadIdx.x & 31);
  #pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const double other = __shfl_up_sync(0xFFFFFFFFu, val, offset);
    if (lane >= offset) val += other;
  }
  return val;
}

__device__ __forceinline__ int32_t WarpInclusiveScanInt(int32_t val) {
  const int lane = static_cast<int>(threadIdx.x & 31);
  #pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int32_t other = __shfl_up_sync(0xFFFFFFFFu, val, offset);
    if (lane >= offset) val += other;
  }
  return val;
}

__device__ __forceinline__ int64_t WarpInclusiveScanInt64(int64_t val) {
  const int lane = static_cast<int>(threadIdx.x & 31);
  #pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int64_t other = __shfl_up_sync(0xFFFFFFFFu, val, offset);
    if (lane >= offset) val += other;
  }
  return val;
}

__device__ __forceinline__ double BlockInclusiveScan256Double(double val, double* s_warp_totals, double* out_total) {
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  val = WarpInclusiveScanDouble(val);
  if (lane == 31) s_warp_totals[warp] = val;
  __syncthreads();
  if (warp == 0) {
    double wt = (lane < 8) ? s_warp_totals[lane] : 0.0;
    wt = WarpInclusiveScanDouble(wt);
    if (lane < 8) s_warp_totals[lane] = wt;
  }
  __syncthreads();
  if (warp > 0) val += s_warp_totals[warp - 1];
  if (out_total != nullptr) *out_total = s_warp_totals[7];
  __syncthreads();
  return val;
}

__device__ __forceinline__ int32_t BlockInclusiveScan256Int(int32_t val, int32_t* s_warp_totals, int32_t* out_total) {
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  val = WarpInclusiveScanInt(val);
  if (lane == 31) s_warp_totals[warp] = val;
  __syncthreads();
  if (warp == 0) {
    int32_t wt = (lane < 8) ? s_warp_totals[lane] : 0;
    wt = WarpInclusiveScanInt(wt);
    if (lane < 8) s_warp_totals[lane] = wt;
  }
  __syncthreads();
  if (warp > 0) val += s_warp_totals[warp - 1];
  if (out_total != nullptr) *out_total = s_warp_totals[7];
  __syncthreads();
  return val;
}

__device__ __forceinline__ int32_t BlockSuffixMin256Int(int32_t val, int32_t* s_warp_min) {
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  #pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int32_t other = __shfl_down_sync(0xFFFFFFFFu, val, offset);
    if (lane + offset < 32) val = min(val, other);
  }
  if (lane == 0) s_warp_min[warp] = val;
  __syncthreads();
  for (int w = warp + 1; w < 8; ++w) {
    val = min(val, s_warp_min[w]);
  }
  __syncthreads();
  return val;
}

__device__ __forceinline__ void WarpReduceBestCut(double& bs, double& bimp, uint32_t& bpack, int32_t& bhave) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const double os = __shfl_xor_sync(0xFFFFFFFFu, bs, offset);
    const double oimp = __shfl_xor_sync(0xFFFFFFFFu, bimp, offset);
    const uint32_t opack = __shfl_xor_sync(0xFFFFFFFFu, bpack, offset);
    const int32_t ohave = __shfl_xor_sync(0xFFFFFFFFu, bhave, offset);
    if (ohave != 0 && (bhave == 0 || os > bs || (os == bs && opack < bpack))) {
      bs = os;
      bimp = oimp;
      bpack = opack;
      bhave = ohave;
    }
  }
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

    // Per-class weighted sums: single-pass exact integer multiplicity histogram for num_classes <= 64
    // (avoids num_classes separate row scans and preserves arbitrary small/large class weights without quantization).
    if (num_classes <= 64) {
      __shared__ cuda_ull_t s_cls_cnt[64];
      if (threadIdx.x < static_cast<uint32_t>(num_classes)) {
        s_cls_cnt[threadIdx.x] = 0ULL;
      }
      __syncthreads();
      for (int32_t i = st + static_cast<int32_t>(threadIdx.x); i < en; i += static_cast<int32_t>(blockDim.x)) {
        const int32_t r = rows_b[i];
        const int32_t c = static_cast<int32_t>(d_y[r]);
        if (c >= 0 && c < num_classes) {
          atomicAdd(&s_cls_cnt[c], static_cast<cuda_ull_t>(inbag_b[r]));
        }
      }
      __syncthreads();
      if (threadIdx.x < static_cast<uint32_t>(num_classes)) {
        cls_dst[threadIdx.x] = static_cast<double>(s_cls_cnt[threadIdx.x]) * d_class_w[threadIdx.x];
      }
      __syncthreads();
    } else {
      // Deterministic block reduction per class for > 64 classes.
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

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (tid < nbins || tid == kRangerMissingBin) {
      s_w_u[tid] = 0ULL;
      s_sy_u[tid] = 0ULL;
      if (split_rule == kRangerSplitBeta) {
        s_sy2_u[tid] = 0ULL;
        s_slogy_u[tid] = 0ULL;
        s_slog1my_u[tid] = 0ULL;
      }
    }
    __syncthreads();

    if (nbins == 2 && split_rule != kRangerSplitBeta) {
      // Binary feature fast path: register accumulation + single warp reduction eliminates 256-way SMEM atomic
      // serialization on one-hot / indicator columns.
      int64_t lw0 = 0, lw1 = 0, lwm = 0;
      int64_t lsy0 = 0, lsy1 = 0, lsym = 0;
      for (int32_t i = node.start + tid; i < node.end; i += static_cast<int32_t>(blockDim.x)) {
        const int32_t r = rows_b[i];
        const int32_t src_r =
            is_shadow ? RFFeistelPermute(r, n_rows, feistel_bits, air_perm_seed, static_cast<uint32_t>(real_f)) : r;
        const uint8_t bin = col_bins[src_r];
        const int64_t mult = static_cast<int64_t>(inbag_b[r]);
        const int64_t qsy = static_cast<int64_t>(llrint(static_cast<double>(mult) * static_cast<double>(d_y[r]) * scale_y));
        if (bin == 0u) {
          lw0 += mult;
          lsy0 += qsy;
        } else if (bin == 1u) {
          lw1 += mult;
          lsy1 += qsy;
        } else {
          lwm += mult;
          lsym += qsy;
        }
      }
      lw0 = WarpSumInt64(lw0);
      lw1 = WarpSumInt64(lw1);
      lwm = WarpSumInt64(lwm);
      lsy0 = WarpSumInt64(lsy0);
      lsy1 = WarpSumInt64(lsy1);
      lsym = WarpSumInt64(lsym);
      if ((tid & 31) == 0) {
        if (lw0 != 0) {
          atomicAdd(&s_w_u[0], static_cast<cuda_ull_t>(lw0));
          atomicAdd(&s_sy_u[0], static_cast<cuda_ull_t>(lsy0));
        }
        if (lw1 != 0) {
          atomicAdd(&s_w_u[1], static_cast<cuda_ull_t>(lw1));
          atomicAdd(&s_sy_u[1], static_cast<cuda_ull_t>(lsy1));
        }
        if (lwm != 0) {
          atomicAdd(&s_w_u[kRangerMissingBin], static_cast<cuda_ull_t>(lwm));
          atomicAdd(&s_sy_u[kRangerMissingBin], static_cast<cuda_ull_t>(lsym));
        }
      }
    } else {
      for (int32_t i = node.start + tid; i < node.end; i += static_cast<int32_t>(blockDim.x)) {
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
    }
    __syncthreads();

    if (tid < nbins || tid == kRangerMissingBin) {
      s_w[tid] = static_cast<double>(s_w_u[tid]);
      s_sy[tid] = static_cast<double>(static_cast<int64_t>(s_sy_u[tid])) / scale_y;
      if (split_rule == kRangerSplitBeta) {
        s_sy2[tid] = static_cast<double>(static_cast<int64_t>(s_sy2_u[tid])) / scale_y2;
        s_slogy[tid] = static_cast<double>(static_cast<int64_t>(s_slogy_u[tid])) / scale_logy;
        s_slog1my[tid] = static_cast<double>(static_cast<int64_t>(s_slog1my_u[tid])) / scale_log1my;
      }
    } else {
      s_w[tid] = 0.0;
      s_sy[tid] = 0.0;
    }
    __syncthreads();

    // Parallel 256-thread scan & scoring for standard ordered regression rules (variance / extratrees / poisson).
    if (!is_cat_order && split_rule != kRangerSplitBeta && split_rule != kRangerSplitMaxstat) {
      __shared__ double s_warp_d[8];
      __shared__ int32_t s_warp_i[8];
      __shared__ double s_red_s[8];
      __shared__ double s_red_imp[8];
      __shared__ uint32_t s_red_pack[8];
      __shared__ int32_t s_red_have[8];
      __shared__ uint8_t s_et_mask[256];
      __shared__ uint8_t s_first_occ;
      __shared__ uint8_t s_last_occ;

      const double bin_w = (tid < nbins) ? s_w[tid] : 0.0;
      const double bin_sy = (tid < nbins) ? s_sy[tid] : 0.0;
      const int32_t occ = (tid < nbins && bin_w > 0.0) ? 1 : 0;
      int32_t n_act = 0;
      const int32_t rank = BlockInclusiveScan256Int(occ, s_warp_i, &n_act);
      if (occ != 0) {
        if (rank == 1) s_first_occ = static_cast<uint8_t>(tid);
        if (rank == n_act) s_last_occ = static_cast<uint8_t>(tid);
      }
      const double miss_w = s_w[kRangerMissingBin];
      const bool has_miss = (miss_w > 0.0);
      const bool split_missing = (sklearn_rules != 0 && n_act >= 1 && has_miss);
      if (n_act <= 1 && !split_missing) {
        if (tid == 0) {
          CandSplitDev empty{};
          empty.score = -1e300;
          empty.imp_gain = 0.0;
          empty.feat_id = -1;
          empty.varies = 0u;
          d_cand_out[out_idx] = empty;
        }
        return;
      }

      if (split_rule == kRangerSplitExtraTrees) {
        s_et_mask[tid] = 0u;
        __syncthreads();
        if (tid == 0) {
          if (n_act == 1) {
            s_et_mask[0] = 1u;
          } else {
            const int32_t n_rs = (num_random_splits > 1) ? num_random_splits : 1;
            for (int32_t k = 0; k < n_rs; ++k) {
              const uint32_t u = RFCutBits(sklearn_rules != 0, node.key, node.tree_id, feat_id, k, seed);
              s_et_mask[static_cast<int32_t>(u % static_cast<uint32_t>(n_act - 1))] = 1u;
            }
          }
        }
        __syncthreads();
      }

      double total_valid_w = 0.0;
      const double pref_w = BlockInclusiveScan256Double(bin_w, s_warp_d, &total_valid_w);
      const double pw_eff = total_valid_w + miss_w;
      double total_valid_sy = 0.0;
      const double pref_sy = BlockInclusiveScan256Double(bin_sy, s_warp_d, &total_valid_sy);
      const double miss_sy = s_sy[kRangerMissingBin];
      const double psy_eff = total_valid_sy + miss_sy;
      int32_t pref_rows = 0;
      if (min_bucket > 1) {
        pref_rows = BlockInclusiveScan256Int((tid < nbins) ? s_rows[tid] : 0, s_warp_i, nullptr);
      }
      const int32_t next_act_idx =
          BlockSuffixMin256Int((tid + 1 < nbins && s_w[tid + 1] > 0.0) ? (tid + 1) : 256, s_warp_i);

      const double parent_var_s = (pw_eff > 0.0) ? (psy_eff * psy_eff / pw_eff) : 0.0;
      const double parent_pois = (split_rule == kRangerSplitPoisson) ? RFPoissonNodeTerm(pw_eff, psy_eff) : 0.0;
      const int32_t pos = rank - 1;
      const bool is_cut =
          (occ != 0) && (pos < n_act - 1 + (split_missing ? 1 : 0)) &&
          (split_rule != kRangerSplitExtraTrees || s_et_mask[pos] != 0u);
      const uint8_t nb_out = (next_act_idx < nbins) ? static_cast<uint8_t>(next_act_idx) : kRangerMissingBin;

      double bs = -1e300;
      double bimp = 0.0;
      uint32_t bpack = 0xFFFFFFFFu;
      int32_t bhave = 0;
      if (is_cut) {
        const int32_t n_miss_dirs = has_miss ? 2 : 1;
        const int32_t md_lim = (pos == n_act - 1) ? 1 : n_miss_dirs;
        for (int32_t md = 0; md < md_lim; ++md) {
          const bool m_left = (md == 1);
          const double lw = pref_w + (m_left ? miss_w : 0.0);
          const double rw = (pos == n_act - 1) ? miss_w : (pw_eff - lw);
          const int32_t l_rows = pref_rows + ((m_left && min_bucket > 1) ? s_rows[kRangerMissingBin] : 0);
          if (!sizes_ok(lw, rw, l_rows)) continue;
          const double lsy = pref_sy + (m_left ? miss_sy : 0.0);
          const double rsy = psy_eff - lsy;
          double cand_score = -1e300;
          double cand_imp = 0.0;
          if (split_rule == kRangerSplitPoisson) {
            cand_score = RFPoissonNodeTerm(lw, lsy) + RFPoissonNodeTerm(rw, rsy) - parent_pois;
            cand_imp = (cand_score > 0.0) ? cand_score : 0.0;
          } else {
            const double var_gain = (lsy * lsy / lw + rsy * rsy / rw) - parent_var_s;
            cand_score = var_gain;
            cand_imp = (var_gain > 0.0) ? var_gain : 0.0;
          }
          if (cand_score > min_score && (bhave == 0 || cand_score > bs)) {
            bs = cand_score;
            bimp = cand_imp;
            bpack = (static_cast<uint32_t>(tid) << 9) | (static_cast<uint32_t>(m_left ? 1u : 0u) << 8) |
                    static_cast<uint32_t>(nb_out);
            bhave = 1;
          }
        }
      }

      WarpReduceBestCut(bs, bimp, bpack, bhave);
      const int warp = tid >> 5;
      const int lane = tid & 31;
      if (lane == 0) {
        s_red_s[warp] = bs;
        s_red_imp[warp] = bimp;
        s_red_pack[warp] = bpack;
        s_red_have[warp] = bhave;
      }
      __syncthreads();
      if (tid == 0) {
        CandSplitDev best{};
        best.score = -1e300;
        best.imp_gain = 0.0;
        best.feat_id = -1;
        best.varies = 1u;
        best.has_missing = has_miss ? 1u : 0u;
        uint32_t win_pack = 0xFFFFFFFFu;
        int32_t win_have = 0;
        for (int w = 0; w < 8; ++w) {
          if (s_red_have[w] != 0 &&
              (win_have == 0 || s_red_s[w] > best.score ||
               (s_red_s[w] == best.score && s_red_pack[w] < win_pack))) {
            best.score = s_red_s[w];
            best.imp_gain = s_red_imp[w];
            win_pack = s_red_pack[w];
            win_have = 1;
          }
        }
        if (win_have != 0) {
          best.feat_id = feat_id;
          best.bin_thr = static_cast<uint8_t>((win_pack >> 9) & 0xFFu);
          best.default_left = static_cast<uint8_t>((win_pack >> 8) & 1u);
          best.next_bin = static_cast<uint8_t>(win_pack & 0xFFu);
          best.is_cat = 0u;
          uint8_t cc = 0u;
          if (best.bin_thr == s_first_occ && !(has_miss && best.default_left != 0u)) cc |= 1u;
          if (best.next_bin == kRangerMissingBin ||
              (best.next_bin == s_last_occ && !(has_miss && best.default_left == 0u))) {
            cc |= 2u;
          }
          best.child_const = cc;
        }
        d_cand_out[out_idx] = best;
      }
      return;
    }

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
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    // Fast path for non-cat-order with num_classes <= 8 (covers binary, covtype 7-class, etc.):
    // single pass over rows (no Pass 0), zero only nbins + missing slots, register-accumulate binary features,
    // and run parallel 256-thread prefix sum + split evaluation instead of serial thread-0 scanning.
    if (!is_cat_order && num_classes <= kTileC) {
      __shared__ double s_warp_d[8];
      __shared__ int32_t s_warp_i[8];
      __shared__ double s_red_s[8];
      __shared__ double s_red_imp[8];
      __shared__ uint32_t s_red_pack[8];
      __shared__ int32_t s_red_have[8];
      __shared__ uint8_t s_et_mask[256];

      if (tid < nbins || tid == kRangerMissingBin) {
        for (int32_t c = 0; c < num_classes; ++c) {
          s_cls_u[tid * num_classes + c] = 0ULL;
        }
      }
      __syncthreads();

      if (nbins == 2) {
        // Binary feature fast path: accumulate exact integer multiplicities in registers + 1 warp-reduce per class
        // (eliminates 256-way SMEM atomic serialization and preserves arbitrary class weights without quantization).
        int64_t r0[kTileC];
        int64_t r1[kTileC];
        int64_t rm[kTileC];
        #pragma unroll
        for (int32_t c = 0; c < kTileC; ++c) {
          r0[c] = 0;
          r1[c] = 0;
          rm[c] = 0;
        }
        for (int32_t i = node.start + tid; i < node.end; i += static_cast<int32_t>(blockDim.x)) {
          const int32_t r = rows_b[i];
          const int32_t c = static_cast<int32_t>(d_y[r]);
          if (c < 0 || c >= num_classes) continue;
          const int32_t src_r =
              is_shadow ? RFFeistelPermute(r, n_rows, feistel_bits, air_perm_seed, static_cast<uint32_t>(real_f)) : r;
          const uint8_t bin = col_bins[src_r];
          const int64_t mult = static_cast<int64_t>(inbag_b[r]);
          if (bin == 0u) {
            r0[c] += mult;
          } else if (bin == 1u) {
            r1[c] += mult;
          } else {
            rm[c] += mult;
          }
        }
        for (int32_t c = 0; c < num_classes; ++c) {
          const int64_t s0 = WarpSumInt64(r0[c]);
          const int64_t s1 = WarpSumInt64(r1[c]);
          const int64_t sm = WarpSumInt64(rm[c]);
          if ((tid & 31) == 0) {
            if (s0 != 0) atomicAdd(&s_cls_u[0 * num_classes + c], static_cast<cuda_ull_t>(s0));
            if (s1 != 0) atomicAdd(&s_cls_u[1 * num_classes + c], static_cast<cuda_ull_t>(s1));
            if (sm != 0) atomicAdd(&s_cls_u[kRangerMissingBin * num_classes + c], static_cast<cuda_ull_t>(sm));
          }
        }
      } else {
        for (int32_t i = node.start + tid; i < node.end; i += static_cast<int32_t>(blockDim.x)) {
          const int32_t r = rows_b[i];
          const int32_t c = static_cast<int32_t>(d_y[r]);
          if (c < 0 || c >= num_classes) continue;
          const int32_t src_r =
              is_shadow ? RFFeistelPermute(r, n_rows, feistel_bits, air_perm_seed, static_cast<uint32_t>(real_f)) : r;
          const uint8_t bin = col_bins[src_r];
          atomicAdd(&s_cls_u[static_cast<int32_t>(bin) * num_classes + c], static_cast<cuda_ull_t>(inbag_b[r]));
        }
      }
      __syncthreads();

      double bin_w = 0.0;
      if (tid < nbins || tid == kRangerMissingBin) {
        for (int32_t c = 0; c < num_classes; ++c) {
          bin_w += static_cast<double>(s_cls_u[tid * num_classes + c]) * d_class_w[c];
        }
      }
      s_w[tid] = bin_w;
      __syncthreads();

      __shared__ uint8_t s_first_occ_c;
      __shared__ uint8_t s_last_occ_c;
      const double act_w = (tid < nbins) ? bin_w : 0.0;
      const int32_t occ = (tid < nbins && act_w > 0.0) ? 1 : 0;
      int32_t n_act = 0;
      const int32_t rank = BlockInclusiveScan256Int(occ, s_warp_i, &n_act);
      if (occ != 0) {
        if (rank == 1) s_first_occ_c = static_cast<uint8_t>(tid);
        if (rank == n_act) s_last_occ_c = static_cast<uint8_t>(tid);
      }
      const double miss_w = s_w[kRangerMissingBin];
      const bool has_miss = (miss_w > 0.0);
      const bool split_missing = (sklearn_rules != 0 && n_act >= 1 && has_miss);
      if (n_act <= 1 && !split_missing) {
        if (tid == 0) {
          CandSplitDev empty{};
          empty.score = -1e300;
          empty.imp_gain = 0.0;
          empty.feat_id = -1;
          empty.varies = 0u;
          d_cand_out[out_idx] = empty;
        }
        return;
      }

      if (split_rule == kRangerSplitExtraTrees) {
        s_et_mask[tid] = 0u;
        __syncthreads();
        if (tid == 0) {
          if (n_act == 1) {
            s_et_mask[0] = 1u;
          } else {
            const int32_t n_rs = (num_random_splits > 1) ? num_random_splits : 1;
            for (int32_t k = 0; k < n_rs; ++k) {
              const uint32_t u = RFCutBits(sklearn_rules != 0, node.key, node.tree_id, feat_id, k, seed);
              s_et_mask[static_cast<int32_t>(u % static_cast<uint32_t>(n_act - 1))] = 1u;
            }
          }
        }
        __syncthreads();
      }

      double total_valid_w = 0.0;
      const double pref_w = BlockInclusiveScan256Double(act_w, s_warp_d, &total_valid_w);
      const double pw_eff = total_valid_w + miss_w;
      int32_t pref_rows = 0;
      if (min_bucket > 1) {
        pref_rows = BlockInclusiveScan256Int((tid < nbins) ? s_rows[tid] : 0, s_warp_i, nullptr);
      }
      const int32_t next_act_idx =
          BlockSuffixMin256Int((tid + 1 < nbins && s_w[tid + 1] > 0.0) ? (tid + 1) : 256, s_warp_i);

      double l_sq_m0 = 0.0, r_sq_m0 = 0.0, l_sq_m1 = 0.0, r_sq_m1 = 0.0;
      double lc0_h = 0.0, lc1_h = 0.0, miss_c0_h = 0.0, miss_c1_h = 0.0;
      for (int32_t c = 0; c < num_classes; ++c) {
        const double cw = d_class_w[c];
        const double bin_c = (tid < nbins) ? (static_cast<double>(s_cls_u[tid * num_classes + c]) * cw) : 0.0;
        const double miss_c = static_cast<double>(s_cls_u[kRangerMissingBin * num_classes + c]) * cw;
        double valid_c = 0.0;
        const double pref_c = BlockInclusiveScan256Double(bin_c, s_warp_d, &valid_c);
        const double pc = valid_c + miss_c;
        const double rc0 = pc - pref_c;
        l_sq_m0 += pref_c * pref_c;
        r_sq_m0 += rc0 * rc0;
        if (has_miss) {
          const double lc1 = pref_c + miss_c;
          const double rc1 = pc - lc1;
          l_sq_m1 += lc1 * lc1;
          r_sq_m1 += rc1 * rc1;
        }
        if (split_rule == kRangerSplitHellinger && num_classes == 2) {
          if (c == 0) {
            lc0_h = pref_c;
            miss_c0_h = miss_c;
          } else {
            lc1_h = pref_c;
            miss_c1_h = miss_c;
          }
        }
      }

      const double* parent_cls = d_node_cls + static_cast<size_t>(orig_s) * static_cast<size_t>(num_classes);
      const double parent_gini_s = pstat.parent_gini_s;
      const int32_t pos = rank - 1;
      const bool is_cut =
          (occ != 0) && (pos < n_act - 1 + (split_missing ? 1 : 0)) &&
          (split_rule != kRangerSplitExtraTrees || s_et_mask[pos] != 0u);
      const uint8_t nb_out = (next_act_idx < nbins) ? static_cast<uint8_t>(next_act_idx) : kRangerMissingBin;

      double bs = -1e300;
      double bimp = 0.0;
      uint32_t bpack = 0xFFFFFFFFu;
      int32_t bhave = 0;
      if (is_cut) {
        const int32_t n_miss_dirs = has_miss ? 2 : 1;
        const int32_t md_lim = (pos == n_act - 1) ? 1 : n_miss_dirs;
        for (int32_t md = 0; md < md_lim; ++md) {
          const bool m_left = (md == 1);
          const double lw = pref_w + (m_left ? miss_w : 0.0);
          const double rw = (pos == n_act - 1) ? miss_w : (pw_eff - lw);
          const int32_t l_rows = pref_rows + ((m_left && min_bucket > 1) ? s_rows[kRangerMissingBin] : 0);
          if (!sizes_ok(lw, rw, l_rows)) continue;
          const double l_sq = m_left ? l_sq_m1 : l_sq_m0;
          const double r_sq = m_left ? r_sq_m1 : r_sq_m0;
          const double gini_gain = (l_sq / lw + r_sq / rw) - parent_gini_s;
          double cand_score = gini_gain;
          const double cand_imp = (gini_gain > 0.0) ? gini_gain : 0.0;
          if (split_rule == kRangerSplitHellinger && num_classes == 2) {
            const double l0 = lc0_h + (m_left ? miss_c0_h : 0.0);
            const double l1 = lc1_h + (m_left ? miss_c1_h : 0.0);
            cand_score = RFHellingerScore(l0, l1, parent_cls[0], parent_cls[1]);
          }
          if (cand_score > min_score && (bhave == 0 || cand_score > bs)) {
            bs = cand_score;
            bimp = cand_imp;
            bpack = (static_cast<uint32_t>(tid) << 9) | (static_cast<uint32_t>(m_left ? 1u : 0u) << 8) |
                    static_cast<uint32_t>(nb_out);
            bhave = 1;
          }
        }
      }

      WarpReduceBestCut(bs, bimp, bpack, bhave);
      const int warp = tid >> 5;
      const int lane = tid & 31;
      if (lane == 0) {
        s_red_s[warp] = bs;
        s_red_imp[warp] = bimp;
        s_red_pack[warp] = bpack;
        s_red_have[warp] = bhave;
      }
      __syncthreads();
      if (tid == 0) {
        CandSplitDev best{};
        best.score = -1e300;
        best.imp_gain = 0.0;
        best.feat_id = -1;
        best.varies = 1u;
        best.has_missing = has_miss ? 1u : 0u;
        uint32_t win_pack = 0xFFFFFFFFu;
        int32_t win_have = 0;
        for (int w = 0; w < 8; ++w) {
          if (s_red_have[w] != 0 &&
              (win_have == 0 || s_red_s[w] > best.score ||
               (s_red_s[w] == best.score && s_red_pack[w] < win_pack))) {
            best.score = s_red_s[w];
            best.imp_gain = s_red_imp[w];
            win_pack = s_red_pack[w];
            win_have = 1;
          }
        }
        if (win_have != 0) {
          best.feat_id = feat_id;
          best.bin_thr = static_cast<uint8_t>((win_pack >> 9) & 0xFFu);
          best.default_left = static_cast<uint8_t>((win_pack >> 8) & 1u);
          best.next_bin = static_cast<uint8_t>(win_pack & 0xFFu);
          best.is_cat = 0u;
          uint8_t cc = 0u;
          if (best.bin_thr == s_first_occ_c && !(has_miss && best.default_left != 0u)) cc |= 1u;
          if (best.next_bin == kRangerMissingBin ||
              (best.next_bin == s_last_occ_c && !(has_miss && best.default_left == 0u))) {
            cc |= 2u;
          }
          best.child_const = cc;
        }
        d_cand_out[out_idx] = best;
      }
      return;
    }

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

// Device-side candidate feature generation for large-node uniform selection (avoids host loops & H2D copies).
__global__ void RangerFillCandsKernel(
    const ActiveNodeDev* spl_nodes,
    const int32_t* d_always_list,
    int32_t n_always,
    const int32_t* d_non_always_pool,
    int32_t pool_n,
    int32_t total_pool,
    int32_t pool_feistel_bits,
    int32_t n_spl,
    int32_t n_features,
    int32_t mtry,
    int32_t skip,
    int32_t max_cands,
    int32_t air_mode,
    int32_t sklearn_rules,
    uint32_t seed,
    int32_t* d_cands) {
  const int32_t i = static_cast<int32_t>(blockIdx.x);
  if (i >= n_spl) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t nt = static_cast<int32_t>(blockDim.x);
  int32_t* dst = d_cands + static_cast<size_t>(i) * static_cast<size_t>(max_cands);
  const int32_t always_slots = (skip == 0) ? (n_always * (air_mode != 0 ? 2 : 1)) : 0;
  if (skip == 0) {
    for (int32_t a = tid; a < n_always; a += nt) {
      const int32_t f = d_always_list[a];
      if (air_mode != 0) {
        if (2 * a < max_cands) dst[2 * a] = f;
        if (2 * a + 1 < max_cands) dst[2 * a + 1] = f + n_features;
      } else {
        if (a < max_cands) dst[a] = f;
      }
    }
  }
  const int32_t k_draw = (skip < total_pool) ? min(mtry, total_pool - skip) : 0;
  if (k_draw > 0) {
    if (k_draw >= total_pool) {
      for (int32_t s = tid; s < pool_n; s += nt) {
        const int32_t f = d_non_always_pool[s];
        if (air_mode != 0) {
          const int32_t idx = always_slots + 2 * s;
          if (idx < max_cands) dst[idx] = f;
          if (idx + 1 < max_cands) dst[idx + 1] = f + n_features;
        } else {
          const int32_t idx = always_slots + s;
          if (idx < max_cands) dst[idx] = f;
        }
      }
    } else {
      const ActiveNodeDev node = spl_nodes[i];
      const uint64_t draw_key =
          (sklearn_rules != 0)
              ? node.key
              : GeurtsMix(GeurtsRootKey(seed, node.tree_id) ^
                          ((node.key + 1ull) * 0x9FB21C651E98DF25ull));
      const int32_t rot = (total_pool <= 32) ? 0 : UniformBijectionRotation(draw_key, total_pool);
      for (int32_t off = tid; off < k_draw; off += nt) {
        const int32_t idx = always_slots + off;
        if (idx >= max_cands) break;
        const int32_t slot = UniformBijectionPermuteWithRot(draw_key, skip + off, total_pool, pool_feistel_bits, rot);
        dst[idx] = (slot < pool_n) ? d_non_always_pool[slot]
                                   : (d_non_always_pool[slot - pool_n] + n_features);
      }
    }
  }
  const int32_t written = always_slots + k_draw;
  for (int32_t pos = written + tid; pos < max_cands; pos += nt) {
    dst[pos] = -1;
  }
}

// ===========================================================================
// Device-side Warp Subtree Grower for small deep nodes (len <= 64 rows).
// One 32-thread warp owns an entire small root node and grows its complete
// subtree to leaves in registers + ~1.7 KiB/warp shared memory, eliminating
// 256-bin histogram zeroing/scans and per-level host round-trips on deep trees.
// ===========================================================================
constexpr int32_t kSmallSubtreeMaxRows = 64;
constexpr int32_t kSubtreeWarpsPerBlock = 4;

struct SmallRootDev {
  int32_t b;
  int32_t tree_id;
  int32_t nid;
  int32_t start;
  int32_t end;
  int32_t depth;
  uint64_t key;
};

struct SubNodeOutDev {
  int32_t left_slot;      // compacted output slot in [0, total_used), or -1 for leaf
  int32_t right_slot;     // compacted output slot in [0, total_used), or -1 for leaf
  int32_t split_feature;  // -1 for leaf
  int32_t leaf_count;     // total_inbag_cnt
  int32_t n_left;         // training rows sent left (for MissingSide)
  int32_t n_right;        // training rows sent right
  double imp_gain;
  double mean_y;          // regression prediction
  uint8_t bin_thr;
  uint8_t next_bin;
  uint8_t default_left;
  uint8_t has_missing;
};

struct WarpSubtreeSmem {
  int32_t rows[64];
  uint16_t mult[64];
  float y[64];
  int32_t cls[64];
  double w[64];
  // Pushing larger child first bounds DFS stack height to <= log2(64) + 1 = 7 frames (16 gives ample headroom).
  int8_t stk_start[16];
  int8_t stk_end[16];
  int32_t stk_depth[16];
  int32_t stk_slot[16];
  uint64_t stk_key[16];
};

__device__ __forceinline__ void WarpBitonicSort32Asc(uint32_t& key, int lane) {
  #pragma unroll
  for (int size = 2; size <= 32; size <<= 1) {
    const bool dir = ((lane & size) != 0);
    #pragma unroll
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, key, stride);
      const bool up = ((lane & stride) == 0) ^ dir;
      if (up ? (key > other) : (key < other)) key = other;
    }
  }
}

__device__ __forceinline__ void WarpBitonicSort32Desc(uint32_t& key, int lane) {
  #pragma unroll
  for (int size = 2; size <= 32; size <<= 1) {
    const bool dir = ((lane & size) != 0);
    #pragma unroll
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, key, stride);
      const bool up = ((lane & stride) == 0) ^ dir;
      if (up ? (key < other) : (key > other)) key = other;
    }
  }
}

__device__ __forceinline__ void WarpBitonicMerge32Asc(uint32_t& key, int lane) {
  #pragma unroll
  for (int stride = 16; stride > 0; stride >>= 1) {
    const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, key, stride);
    const bool up = ((lane & stride) == 0);
    if (up ? (key > other) : (key < other)) key = other;
  }
}

struct WarpFeatSplit {
  double score;
  double imp_gain;
  int32_t feat_id;
  uint8_t bin_thr;
  uint8_t next_bin;
  uint8_t default_left;
  uint8_t has_missing;
  uint8_t varies;
};

// Compute per-tree min child weight on GPU when min_weight_fraction > 0 (avoids extra CPU pass over sampled rows).
__global__ void RangerComputeRootMinWeightKernel(
    const int32_t* d_root_len,
    int32_t B,
    int32_t n_rows,
    int32_t num_classes,
    int32_t is_reg,
    double min_weight_fraction,
    const int32_t* d_row_idx,
    const uint16_t* d_inbag,
    const float* d_y,
    const double* d_class_w,
    double* d_min_weight) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= B) return;
  const int32_t len = d_root_len[b];
  const size_t b_off = static_cast<size_t>(b) * static_cast<size_t>(n_rows);
  const int32_t* rows_b = d_row_idx + b_off;
  const uint16_t* inbag_b = d_inbag + b_off;
  __shared__ double s_w[256];
  double tw = 0.0;
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < len; i += static_cast<int32_t>(blockDim.x)) {
    const int32_t r = rows_b[i];
    const double mult = static_cast<double>(inbag_b[r]);
    if (is_reg != 0) {
      tw += mult;
    } else {
      const int32_t c = static_cast<int32_t>(d_y[r]);
      if (c >= 0 && c < num_classes) tw += mult * d_class_w[c];
    }
  }
  s_w[threadIdx.x] = tw;
  __syncthreads();
  for (uint32_t stride = blockDim.x >> 1; stride > 0u; stride >>= 1) {
    if (threadIdx.x < stride) s_w[threadIdx.x] += s_w[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    d_min_weight[b] = RFMinChildWeight(min_weight_fraction, s_w[0]);
  }
}

// Evaluate one feature on a node with n <= 32 rows entirely in warp registers (0 shared-memory writes).
template <bool IS_REG>
__device__ WarpFeatSplit EvalFeatureWarp32(
    const WarpSubtreeSmem& sm,
    int32_t st,
    int32_t n,
    int32_t feat_id,
    int32_t n_rows,
    int32_t num_classes,
    int32_t split_rule,
    int32_t sklearn_rules,
    int32_t min_bucket,
    double min_weight,
    double min_score,
    int32_t num_random_splits,
    uint32_t seed,
    int32_t tree_id,
    uint64_t node_key,
    double parent_w,
    double parent_sy,
    double parent_var_s,
    double parent_pois,
    double parent_gini_s,
    const double* d_class_w,
    const uint8_t* col_bins) {
  const int lane = static_cast<int>(threadIdx.x & 31);
  WarpFeatSplit out{};
  out.score = -1e300;
  out.imp_gain = 0.0;
  out.feat_id = -1;
  out.bin_thr = 0u;
  out.next_bin = kRangerMissingBin;
  out.default_left = 1u;
  out.has_missing = 0u;
  out.varies = 0u;

  // Exclude zero-weight rows (e.g. ranger rules with zero class weight or invalid label) so occupied bins match h_w[b] > 0.
  const bool row_active = (lane < n) && (sm.w[st + lane] > 0.0);
  const uint8_t b = row_active ? col_bins[sm.rows[st + lane]] : kRangerMissingBin;
  const uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, row_active);
  const uint32_t miss_mask = __ballot_sync(0xFFFFFFFFu, row_active && b == kRangerMissingBin);
  const uint32_t valid_mask = active_mask & ~miss_mask;
  if (valid_mask == 0u) return out;
  const int first_valid = __ffs(valid_mask) - 1;
  const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(b), first_valid);
  const uint32_t diff_mask =
      __ballot_sync(0xFFFFFFFFu, row_active && b != kRangerMissingBin && static_cast<uint32_t>(b) != b0);
  const bool has_miss = (miss_mask != 0u);
  const bool split_missing = (sklearn_rules != 0 && has_miss);
  if (diff_mask == 0u && !split_missing) return out;

  out.varies = 1u;
  out.has_missing = has_miss ? 1u : 0u;

  uint32_t key = row_active ? ((static_cast<uint32_t>(b) << 6) | static_cast<uint32_t>(lane)) : 0xFFFFFFFFu;
  WarpBitonicSort32Asc(key, lane);

  const int32_t n_pos = __popc(active_mask);
  const int32_t n_miss = __popc(miss_mask);
  const int32_t n_valid = n_pos - n_miss;
  const uint32_t sbin = (lane < n_pos) ? (key >> 6) : 256u;
  const int32_t sloc = static_cast<int32_t>(key & 63u);
  uint32_t next_sbin = __shfl_down_sync(0xFFFFFFFFu, sbin, 1);
  if (lane == 31) next_sbin = 256u;

  const bool is_boundary = (lane < n_valid) && (lane == n_valid - 1 || sbin < next_sbin);
  const uint32_t bmask = __ballot_sync(0xFFFFFFFFu, is_boundary);
  const int32_t n_act = __popc(bmask);
  const int32_t pos = __popc(bmask & ((1u << lane) - 1u));

  bool is_cut = is_boundary && ((lane < n_valid - 1) || split_missing);
  if (split_rule == kRangerSplitExtraTrees) {
    uint32_t et_mask = 0u;
    if (n_act == 1) {
      et_mask = 1u;
    } else {
      const int32_t n_rs = (num_random_splits > 1) ? num_random_splits : 1;
      for (int32_t k = 0; k < n_rs; ++k) {
        const uint32_t u = RFCutBits(sklearn_rules != 0, node_key, tree_id, feat_id, k, seed);
        et_mask |= (1u << (u % static_cast<uint32_t>(n_act - 1)));
      }
    }
    is_cut = is_cut && (((et_mask >> pos) & 1u) != 0u);
  }

  const double my_w = (lane < n_pos) ? sm.w[st + sloc] : 0.0;
  const double pref_w = WarpInclusiveScanDouble(my_w);
  const double miss_w = has_miss ? WarpSumDouble((lane >= n_valid && lane < n_pos) ? my_w : 0.0) : 0.0;

  const auto sizes_ok = [&](double lw, double rw, int32_t l_rows) -> bool {
    if (sklearn_rules == 0) return lw >= 1.0 && rw >= 1.0;
    return lw > 0.0 && rw > 0.0 && lw >= min_weight && rw >= min_weight &&
           (min_bucket <= 1 || (l_rows >= min_bucket && n - l_rows >= min_bucket));
  };

  double bs = -1e300;
  double bimp = 0.0;
  uint32_t bpack = 0xFFFFFFFFu;
  int32_t bhave = 0;
  const int32_t n_miss_dirs = has_miss ? 2 : 1;
  const uint8_t nb_out = (lane < n_valid - 1) ? static_cast<uint8_t>(next_sbin) : kRangerMissingBin;

  if constexpr (IS_REG) {
    const double my_sy = (lane < n_pos) ? (my_w * static_cast<double>(sm.y[st + sloc])) : 0.0;
    const double pref_sy = WarpInclusiveScanDouble(my_sy);
    const double miss_sy = has_miss ? WarpSumDouble((lane >= n_valid && lane < n_pos) ? my_sy : 0.0) : 0.0;

    if (is_cut) {
      const int32_t md_lim = (lane == n_valid - 1) ? 1 : n_miss_dirs;
      for (int32_t md = 0; md < md_lim; ++md) {
        const bool m_left = (md == 1);
        const double lw = pref_w + (m_left ? miss_w : 0.0);
        const double rw = (lane == n_valid - 1) ? miss_w : (parent_w - lw);
        const int32_t l_rows = (lane + 1) + (m_left ? n_miss : 0);
        if (!sizes_ok(lw, rw, l_rows)) continue;
        const double lsy = pref_sy + (m_left ? miss_sy : 0.0);
        const double rsy = parent_sy - lsy;
        double cand_score = -1e300;
        double cand_imp = 0.0;
        if (split_rule == kRangerSplitPoisson) {
          cand_score = RFPoissonNodeTerm(lw, lsy) + RFPoissonNodeTerm(rw, rsy) - parent_pois;
          cand_imp = (cand_score > 0.0) ? cand_score : 0.0;
        } else {
          const double var_gain = (lsy * lsy / lw + rsy * rsy / rw) - parent_var_s;
          cand_score = var_gain;
          cand_imp = (var_gain > 0.0) ? var_gain : 0.0;
        }
        if (cand_score > min_score && (bhave == 0 || cand_score > bs)) {
          bs = cand_score;
          bimp = cand_imp;
          bpack = (sbin << 9) | (static_cast<uint32_t>(m_left ? 1u : 0u) << 8) | static_cast<uint32_t>(nb_out);
          bhave = 1;
        }
      }
    }
  } else {
    // Accumulate exact integer multiplicities per present class so class sums are order-independent and >= 0.
    const int32_t my_c = (lane < n_pos) ? sm.cls[st + sloc] : -1;
    const int64_t my_m = (lane < n_pos) ? static_cast<int64_t>(sm.mult[st + sloc]) : 0;
    double l_sq_m0 = 0.0, r_sq_m0 = 0.0, l_sq_m1 = 0.0, r_sq_m1 = 0.0;
    double l_c0 = 0.0, l_c1 = 0.0, miss_c0 = 0.0, miss_c1 = 0.0, p_c0 = 0.0, p_c1 = 0.0;

    uint32_t rem = (n_pos == 32) ? 0xFFFFFFFFu : ((1u << n_pos) - 1u);
    while (rem != 0u) {
      const int fl = __ffs(rem) - 1;
      const int32_t c = __shfl_sync(0xFFFFFFFFu, my_c, fl);
      const uint32_t same = __ballot_sync(0xFFFFFFFFu, lane < n_pos && my_c == c);
      rem &= ~same;
      if (c < 0) continue;
      const double cw = d_class_w[c];
      const int64_t qm_lane = (lane < n_pos && my_c == c) ? my_m : 0;
      const int64_t qpref = WarpInclusiveScanInt64(qm_lane);
      const int64_t qpc = __shfl_sync(0xFFFFFFFFu, qpref, n_pos - 1);
      const int64_t qvc = __shfl_sync(0xFFFFFFFFu, qpref, n_valid - 1);
      const int64_t qmc = has_miss ? (qpc - qvc) : 0;
      const double lc0 = static_cast<double>(qpref) * cw;
      const double rc0 = static_cast<double>(qpc - qpref) * cw;
      l_sq_m0 += lc0 * lc0;
      r_sq_m0 += rc0 * rc0;
      if (has_miss) {
        const double lc1 = static_cast<double>(qpref + qmc) * cw;
        const double rc1 = static_cast<double>(qpc - qpref - qmc) * cw;
        l_sq_m1 += lc1 * lc1;
        r_sq_m1 += rc1 * rc1;
      }
      if (split_rule == kRangerSplitHellinger && num_classes == 2) {
        const double pc = static_cast<double>(qpc) * cw;
        const double mc = static_cast<double>(qmc) * cw;
        if (c == 0) {
          l_c0 = lc0;
          miss_c0 = mc;
          p_c0 = pc;
        } else if (c == 1) {
          l_c1 = lc0;
          miss_c1 = mc;
          p_c1 = pc;
        }
      }
    }

    if (is_cut) {
      const int32_t md_lim = (lane == n_valid - 1) ? 1 : n_miss_dirs;
      for (int32_t md = 0; md < md_lim; ++md) {
        const bool m_left = (md == 1);
        const double lw = pref_w + (m_left ? miss_w : 0.0);
        const double rw = (lane == n_valid - 1) ? miss_w : (parent_w - lw);
        const int32_t l_rows = (lane + 1) + (m_left ? n_miss : 0);
        if (!sizes_ok(lw, rw, l_rows)) continue;
        const double l_sq = m_left ? l_sq_m1 : l_sq_m0;
        const double r_sq = m_left ? r_sq_m1 : r_sq_m0;
        const double gini_gain = (l_sq / lw + r_sq / rw) - parent_gini_s;
        double cand_score = gini_gain;
        const double cand_imp = (gini_gain > 0.0) ? gini_gain : 0.0;
        if (split_rule == kRangerSplitHellinger && num_classes == 2) {
          const double l0 = l_c0 + (m_left ? miss_c0 : 0.0);
          const double l1 = l_c1 + (m_left ? miss_c1 : 0.0);
          cand_score = RFHellingerScore(l0, l1, p_c0, p_c1);
        }
        if (cand_score > min_score && (bhave == 0 || cand_score > bs)) {
          bs = cand_score;
          bimp = cand_imp;
          bpack = (sbin << 9) | (static_cast<uint32_t>(m_left ? 1u : 0u) << 8) | static_cast<uint32_t>(nb_out);
          bhave = 1;
        }
      }
    }
  }

  WarpReduceBestCut(bs, bimp, bpack, bhave);
  if (bhave != 0) {
    out.score = bs;
    out.imp_gain = bimp;
    out.feat_id = feat_id;
    out.bin_thr = static_cast<uint8_t>((bpack >> 9) & 0xFFu);
    out.default_left = static_cast<uint8_t>((bpack >> 8) & 1u);
    out.next_bin = static_cast<uint8_t>(bpack & 0xFFu);
  }
  return out;
}

// Evaluate one feature on a node with 33 <= n <= 64 rows in warp registers (64-element bitonic sort, 0 SMEM writes).
template <bool IS_REG>
__device__ WarpFeatSplit EvalFeatureWarp64(
    const WarpSubtreeSmem& sm,
    int32_t st,
    int32_t n,
    int32_t feat_id,
    int32_t n_rows,
    int32_t num_classes,
    int32_t split_rule,
    int32_t sklearn_rules,
    int32_t min_bucket,
    double min_weight,
    double min_score,
    int32_t num_random_splits,
    uint32_t seed,
    int32_t tree_id,
    uint64_t node_key,
    double parent_w,
    double parent_sy,
    double parent_var_s,
    double parent_pois,
    double parent_gini_s,
    const double* d_class_w,
    const uint8_t* col_bins) {
  const int lane = static_cast<int>(threadIdx.x & 31);
  WarpFeatSplit out{};
  out.score = -1e300;
  out.imp_gain = 0.0;
  out.feat_id = -1;
  out.bin_thr = 0u;
  out.next_bin = kRangerMissingBin;
  out.default_left = 1u;
  out.has_missing = 0u;
  out.varies = 0u;

  const bool act0 = (sm.w[st + lane] > 0.0);
  const bool act1 = (lane + 32 < n) && (sm.w[st + lane + 32] > 0.0);
  const uint8_t b0 = act0 ? col_bins[sm.rows[st + lane]] : kRangerMissingBin;
  const uint8_t b1 = act1 ? col_bins[sm.rows[st + lane + 32]] : kRangerMissingBin;
  const uint32_t active0 = __ballot_sync(0xFFFFFFFFu, act0);
  const uint32_t active1 = __ballot_sync(0xFFFFFFFFu, act1);
  const uint32_t miss0 = __ballot_sync(0xFFFFFFFFu, act0 && b0 == kRangerMissingBin);
  const uint32_t miss1 = __ballot_sync(0xFFFFFFFFu, act1 && b1 == kRangerMissingBin);
  const uint32_t valid0 = active0 & ~miss0;
  const uint32_t valid1 = active1 & ~miss1;
  if ((valid0 | valid1) == 0u) return out;
  const uint32_t first_b = (valid0 != 0u)
                               ? __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(b0), __ffs(valid0) - 1)
                               : __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(b1), __ffs(valid1) - 1);
  const uint32_t diff0 = __ballot_sync(0xFFFFFFFFu, act0 && b0 != kRangerMissingBin && static_cast<uint32_t>(b0) != first_b);
  const uint32_t diff1 = __ballot_sync(0xFFFFFFFFu, act1 && b1 != kRangerMissingBin && static_cast<uint32_t>(b1) != first_b);
  const bool has_miss = ((miss0 | miss1) != 0u);
  const bool split_missing = (sklearn_rules != 0 && has_miss);
  if ((diff0 | diff1) == 0u && !split_missing) return out;

  out.varies = 1u;
  out.has_missing = has_miss ? 1u : 0u;

  uint32_t k0 = act0 ? ((static_cast<uint32_t>(b0) << 6) | static_cast<uint32_t>(lane)) : 0xFFFFFFFFu;
  uint32_t k1 = act1 ? ((static_cast<uint32_t>(b1) << 6) | static_cast<uint32_t>(lane + 32)) : 0xFFFFFFFFu;
  WarpBitonicSort32Asc(k0, lane);
  WarpBitonicSort32Desc(k1, lane);
  if (k0 > k1) {
    const uint32_t tmp = k0;
    k0 = k1;
    k1 = tmp;
  }
  WarpBitonicMerge32Asc(k0, lane);
  WarpBitonicMerge32Asc(k1, lane);

  const int32_t n_pos = __popc(active0) + __popc(active1);
  const int32_t n_miss = __popc(miss0) + __popc(miss1);
  const int32_t n_valid = n_pos - n_miss;
  const bool pos0_ok = (lane < n_pos);
  const bool pos1_ok = (lane + 32 < n_pos);
  const uint32_t sbin0 = pos0_ok ? (k0 >> 6) : 256u;
  const int32_t sloc0 = static_cast<int32_t>(k0 & 63u);
  const uint32_t sbin1 = pos1_ok ? (k1 >> 6) : 256u;
  const int32_t sloc1 = static_cast<int32_t>(k1 & 63u);

  const uint32_t sbin1_lane0 = __shfl_sync(0xFFFFFFFFu, sbin1, 0);
  uint32_t next_sbin0 = __shfl_down_sync(0xFFFFFFFFu, sbin0, 1);
  if (lane == 31) next_sbin0 = sbin1_lane0;
  uint32_t next_sbin1 = __shfl_down_sync(0xFFFFFFFFu, sbin1, 1);
  if (lane == 31) next_sbin1 = 256u;

  const bool is_b0 = (lane < n_valid) && (lane == n_valid - 1 || sbin0 < next_sbin0);
  const bool is_b1 = (lane + 32 < n_valid) && (lane + 32 == n_valid - 1 || sbin1 < next_sbin1);
  const uint32_t bm0 = __ballot_sync(0xFFFFFFFFu, is_b0);
  const uint32_t bm1 = __ballot_sync(0xFFFFFFFFu, is_b1);
  const int32_t n_act = __popc(bm0) + __popc(bm1);
  const int32_t pos0 = __popc(bm0 & ((1u << lane) - 1u));
  const int32_t pos1 = __popc(bm0) + __popc(bm1 & ((1u << lane) - 1u));

  bool is_cut0 = is_b0 && ((lane < n_valid - 1) || split_missing);
  bool is_cut1 = is_b1 && ((lane + 32 < n_valid - 1) || split_missing);
  if (split_rule == kRangerSplitExtraTrees) {
    uint64_t et_mask = 0ULL;
    if (n_act == 1) {
      et_mask = 1ULL;
    } else {
      const int32_t n_rs = (num_random_splits > 1) ? num_random_splits : 1;
      for (int32_t k = 0; k < n_rs; ++k) {
        const uint32_t u = RFCutBits(sklearn_rules != 0, node_key, tree_id, feat_id, k, seed);
        et_mask |= (1ULL << (u % static_cast<uint32_t>(n_act - 1)));
      }
    }
    is_cut0 = is_cut0 && (((et_mask >> pos0) & 1ULL) != 0ULL);
    is_cut1 = is_cut1 && (((et_mask >> pos1) & 1ULL) != 0ULL);
  }

  const double w0 = pos0_ok ? sm.w[st + sloc0] : 0.0;
  const double w1 = pos1_ok ? sm.w[st + sloc1] : 0.0;
  const double pref_w0 = WarpInclusiveScanDouble(w0);
  const double base_w = __shfl_sync(0xFFFFFFFFu, pref_w0, 31);
  const double pref_w1 = base_w + WarpInclusiveScanDouble(w1);
  const int32_t vend = n_valid - 1;
  const double miss_w =
      has_miss ? WarpSumDouble(((pos0_ok && lane >= n_valid) ? w0 : 0.0) +
                               ((pos1_ok && lane + 32 >= n_valid) ? w1 : 0.0))
               : 0.0;

  const auto sizes_ok = [&](double lw, double rw, int32_t l_rows) -> bool {
    if (sklearn_rules == 0) return lw >= 1.0 && rw >= 1.0;
    return lw > 0.0 && rw > 0.0 && lw >= min_weight && rw >= min_weight &&
           (min_bucket <= 1 || (l_rows >= min_bucket && n - l_rows >= min_bucket));
  };

  double bs = -1e300;
  double bimp = 0.0;
  uint32_t bpack = 0xFFFFFFFFu;
  int32_t bhave = 0;
  const int32_t n_miss_dirs = has_miss ? 2 : 1;

  if constexpr (IS_REG) {
    const double sy0 = pos0_ok ? (w0 * static_cast<double>(sm.y[st + sloc0])) : 0.0;
    const double sy1 = pos1_ok ? (w1 * static_cast<double>(sm.y[st + sloc1])) : 0.0;
    const double pref_sy0 = WarpInclusiveScanDouble(sy0);
    const double base_sy = __shfl_sync(0xFFFFFFFFu, pref_sy0, 31);
    const double pref_sy1 = base_sy + WarpInclusiveScanDouble(sy1);
    const double miss_sy =
        has_miss ? WarpSumDouble(((pos0_ok && lane >= n_valid) ? sy0 : 0.0) +
                                 ((pos1_ok && lane + 32 >= n_valid) ? sy1 : 0.0))
                 : 0.0;

    const auto eval_half = [&](bool cut, int32_t idx, uint32_t sb, uint32_t nsb, double pw, double psy) {
      if (!cut) return;
      const uint8_t nb_out = (idx < n_valid - 1) ? static_cast<uint8_t>(nsb) : kRangerMissingBin;
      const int32_t md_lim = (idx == n_valid - 1) ? 1 : n_miss_dirs;
      for (int32_t md = 0; md < md_lim; ++md) {
        const bool m_left = (md == 1);
        const double lw = pw + (m_left ? miss_w : 0.0);
        const double rw = (idx == n_valid - 1) ? miss_w : (parent_w - lw);
        const int32_t l_rows = (idx + 1) + (m_left ? n_miss : 0);
        if (!sizes_ok(lw, rw, l_rows)) continue;
        const double lsy = psy + (m_left ? miss_sy : 0.0);
        const double rsy = parent_sy - lsy;
        double cand_score = -1e300;
        double cand_imp = 0.0;
        if (split_rule == kRangerSplitPoisson) {
          cand_score = RFPoissonNodeTerm(lw, lsy) + RFPoissonNodeTerm(rw, rsy) - parent_pois;
          cand_imp = (cand_score > 0.0) ? cand_score : 0.0;
        } else {
          const double var_gain = (lsy * lsy / lw + rsy * rsy / rw) - parent_var_s;
          cand_score = var_gain;
          cand_imp = (var_gain > 0.0) ? var_gain : 0.0;
        }
        const uint32_t pack = (sb << 9) | (static_cast<uint32_t>(m_left ? 1u : 0u) << 8) | static_cast<uint32_t>(nb_out);
        if (cand_score > min_score && (bhave == 0 || cand_score > bs || (cand_score == bs && pack < bpack))) {
          bs = cand_score;
          bimp = cand_imp;
          bpack = pack;
          bhave = 1;
        }
      }
    };
    eval_half(is_cut0, lane, sbin0, next_sbin0, pref_w0, pref_sy0);
    eval_half(is_cut1, lane + 32, sbin1, next_sbin1, pref_w1, pref_sy1);
  } else {
    // Accumulate exact integer multiplicities per present class so class sums are order-independent and >= 0.
    const int32_t c0 = pos0_ok ? sm.cls[st + sloc0] : -1;
    const int32_t c1 = pos1_ok ? sm.cls[st + sloc1] : -1;
    const int64_t m0_q = pos0_ok ? static_cast<int64_t>(sm.mult[st + sloc0]) : 0;
    const int64_t m1_q = pos1_ok ? static_cast<int64_t>(sm.mult[st + sloc1]) : 0;
    double l_sq0_m0 = 0.0, r_sq0_m0 = 0.0, l_sq0_m1 = 0.0, r_sq0_m1 = 0.0;
    double l_sq1_m0 = 0.0, r_sq1_m0 = 0.0, l_sq1_m1 = 0.0, r_sq1_m1 = 0.0;
    double lc0_h0 = 0.0, lc1_h0 = 0.0, lc0_h1 = 0.0, lc1_h1 = 0.0;
    double miss_c0 = 0.0, miss_c1 = 0.0, p_c0 = 0.0, p_c1 = 0.0;

    uint64_t rem = (n_pos == 64) ? ~0ULL : ((1ULL << n_pos) - 1ULL);
    const int32_t pend = n_pos - 1;
    while (rem != 0ULL) {
      const int fl = __ffsll(static_cast<long long>(rem)) - 1;  // NOLINT(runtime/int)
      const int32_t c = (fl < 32) ? __shfl_sync(0xFFFFFFFFu, c0, fl)
                                  : __shfl_sync(0xFFFFFFFFu, c1, fl - 32);
      const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, pos0_ok && c0 == c);
      const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, pos1_ok && c1 == c);
      rem &= ~(static_cast<uint64_t>(m0) | (static_cast<uint64_t>(m1) << 32));
      if (c < 0) continue;
      const double cw = d_class_w[c];
      const int64_t qv0 = (pos0_ok && c0 == c) ? m0_q : 0;
      const int64_t qv1 = (pos1_ok && c1 == c) ? m1_q : 0;
      const int64_t qpc0 = WarpInclusiveScanInt64(qv0);
      const int64_t qbase = __shfl_sync(0xFFFFFFFFu, qpc0, 31);
      const int64_t qpc1 = qbase + WarpInclusiveScanInt64(qv1);
      const int64_t qpc = (pend < 32) ? __shfl_sync(0xFFFFFFFFu, qpc0, pend)
                                      : __shfl_sync(0xFFFFFFFFu, qpc1, pend - 32);
      const int64_t qvc = (vend < 32) ? __shfl_sync(0xFFFFFFFFu, qpc0, vend)
                                      : __shfl_sync(0xFFFFFFFFu, qpc1, vend - 32);
      const int64_t qmc = has_miss ? (qpc - qvc) : 0;
      const double pc0 = static_cast<double>(qpc0) * cw;
      const double pc1 = static_cast<double>(qpc1) * cw;
      const double rc0_h0 = static_cast<double>(qpc - qpc0) * cw;
      const double rc0_h1 = static_cast<double>(qpc - qpc1) * cw;
      l_sq0_m0 += pc0 * pc0;
      r_sq0_m0 += rc0_h0 * rc0_h0;
      l_sq1_m0 += pc1 * pc1;
      r_sq1_m0 += rc0_h1 * rc0_h1;
      if (has_miss) {
        const double l1_h0 = static_cast<double>(qpc0 + qmc) * cw;
        const double r1_h0 = static_cast<double>(qpc - qpc0 - qmc) * cw;
        const double l1_h1 = static_cast<double>(qpc1 + qmc) * cw;
        const double r1_h1 = static_cast<double>(qpc - qpc1 - qmc) * cw;
        l_sq0_m1 += l1_h0 * l1_h0;
        r_sq0_m1 += r1_h0 * r1_h0;
        l_sq1_m1 += l1_h1 * l1_h1;
        r_sq1_m1 += r1_h1 * r1_h1;
      }
      if (split_rule == kRangerSplitHellinger && num_classes == 2) {
        const double pc = static_cast<double>(qpc) * cw;
        const double mc = static_cast<double>(qmc) * cw;
        if (c == 0) {
          lc0_h0 = pc0;
          lc0_h1 = pc1;
          miss_c0 = mc;
          p_c0 = pc;
        } else if (c == 1) {
          lc1_h0 = pc0;
          lc1_h1 = pc1;
          miss_c1 = mc;
          p_c1 = pc;
        }
      }
    }

    const auto eval_half = [&](bool cut, int32_t idx, uint32_t sb, uint32_t nsb, double pw,
                               double lsq0, double rsq0, double lsq1, double rsq1, double hc0, double hc1) {
      if (!cut) return;
      const uint8_t nb_out = (idx < n_valid - 1) ? static_cast<uint8_t>(nsb) : kRangerMissingBin;
      const int32_t md_lim = (idx == n_valid - 1) ? 1 : n_miss_dirs;
      for (int32_t md = 0; md < md_lim; ++md) {
        const bool m_left = (md == 1);
        const double lw = pw + (m_left ? miss_w : 0.0);
        const double rw = (idx == n_valid - 1) ? miss_w : (parent_w - lw);
        const int32_t l_rows = (idx + 1) + (m_left ? n_miss : 0);
        if (!sizes_ok(lw, rw, l_rows)) continue;
        const double l_sq = m_left ? lsq1 : lsq0;
        const double r_sq = m_left ? rsq1 : rsq0;
        const double gini_gain = (l_sq / lw + r_sq / rw) - parent_gini_s;
        double cand_score = gini_gain;
        const double cand_imp = (gini_gain > 0.0) ? gini_gain : 0.0;
        if (split_rule == kRangerSplitHellinger && num_classes == 2) {
          const double l0 = hc0 + (m_left ? miss_c0 : 0.0);
          const double l1 = hc1 + (m_left ? miss_c1 : 0.0);
          cand_score = RFHellingerScore(l0, l1, p_c0, p_c1);
        }
        const uint32_t pack = (sb << 9) | (static_cast<uint32_t>(m_left ? 1u : 0u) << 8) | static_cast<uint32_t>(nb_out);
        if (cand_score > min_score && (bhave == 0 || cand_score > bs || (cand_score == bs && pack < bpack))) {
          bs = cand_score;
          bimp = cand_imp;
          bpack = pack;
          bhave = 1;
        }
      }
    };
    eval_half(is_cut0, lane, sbin0, next_sbin0, pref_w0, l_sq0_m0, r_sq0_m0, l_sq0_m1, r_sq0_m1, lc0_h0, lc1_h0);
    eval_half(is_cut1, lane + 32, sbin1, next_sbin1, pref_w1, l_sq1_m0, r_sq1_m0, l_sq1_m1, r_sq1_m1, lc0_h1, lc1_h1);
  }

  WarpReduceBestCut(bs, bimp, bpack, bhave);
  if (bhave != 0) {
    out.score = bs;
    out.imp_gain = bimp;
    out.feat_id = feat_id;
    out.bin_thr = static_cast<uint8_t>((bpack >> 9) & 0xFFu);
    out.default_left = static_cast<uint8_t>((bpack >> 8) & 1u);
    out.next_bin = static_cast<uint8_t>(bpack & 0xFFu);
  }
  return out;
}

template <bool IS_REG>
__global__ void RangerSmallSubtreeKernel(
    const SmallRootDev* d_roots,
    int32_t n_roots,
    int32_t n_rows,
    int32_t n_features,
    int32_t num_classes,
    int32_t split_rule,
    int32_t sklearn_rules,
    int32_t min_node_size,
    int32_t min_bucket,
    int32_t max_depth,
    int32_t mtry,
    int32_t num_random_splits,
    uint32_t seed,
    const int32_t* d_always_list,
    int32_t n_always,
    const int32_t* d_non_always_pool,
    int32_t pool_n,
    int32_t pool_feistel_bits,
    const double* d_min_weight,
    const uint8_t* d_bins,
    const int32_t* d_num_bins,
    const int32_t* d_row_idx,
    const uint16_t* d_inbag,
    const float* d_y,
    const double* d_class_w,
    SubNodeOutDev* d_sub_out,
    double* d_sub_cls,
    int32_t* d_global_node_cnt) {
  __shared__ WarpSubtreeSmem sm_all[kSubtreeWarpsPerBlock];
  const int warp_in_blk = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int32_t root_idx = static_cast<int32_t>(blockIdx.x) * kSubtreeWarpsPerBlock + warp_in_blk;
  if (root_idx >= n_roots) return;

  const SmallRootDev root = d_roots[root_idx];
  const int32_t root_len = root.end - root.start;
  if (root_len <= 0) {
    if constexpr (!IS_REG) {
      double* cls_dst = d_sub_cls + static_cast<size_t>(root_idx) * static_cast<size_t>(num_classes);
      const double unif = 1.0 / static_cast<double>(num_classes);
      for (int32_t c = lane; c < num_classes; c += 32) cls_dst[c] = unif;
    }
    if (lane == 0) {
      SubNodeOutDev empty{};
      empty.left_slot = -1;
      empty.right_slot = -1;
      empty.split_feature = -1;
      d_sub_out[root_idx] = empty;
    }
    return;
  }

  WarpSubtreeSmem& sm = sm_all[warp_in_blk];
  const size_t b_off = static_cast<size_t>(root.b) * static_cast<size_t>(n_rows);
  const int32_t* rows_b = d_row_idx + b_off + root.start;
  const uint16_t* inbag_b = d_inbag + b_off;

  for (int32_t i = lane; i < root_len; i += 32) {
    const int32_t r = rows_b[i];
    const uint16_t m = inbag_b[r];
    sm.rows[i] = r;
    sm.mult[i] = m;
    if constexpr (IS_REG) {
      sm.y[i] = d_y[r];
      sm.w[i] = static_cast<double>(m);
    } else {
      const int32_t c = static_cast<int32_t>(d_y[r]);
      sm.cls[i] = (c >= 0 && c < num_classes) ? c : -1;
      sm.w[i] = (sm.cls[i] >= 0) ? (static_cast<double>(m) * d_class_w[sm.cls[i]]) : 0.0;
    }
  }
  __syncwarp();

  const double min_weight = d_min_weight[root.b];
  const double min_score = RFMinSplitScore(split_rule, sklearn_rules != 0);

  int32_t stk_top = 0;
  int32_t local_child_seq = 1;
  if (lane == 0) {
    sm.stk_start[0] = 0;
    sm.stk_end[0] = static_cast<int8_t>(root_len);
    sm.stk_depth[0] = root.depth;
    sm.stk_slot[0] = root_idx;
    sm.stk_key[0] = root.key;
  }
  stk_top = 1;
  __syncwarp();

  while (stk_top > 0) {
    --stk_top;
    const int32_t st = static_cast<int32_t>(sm.stk_start[stk_top]);
    const int32_t en = static_cast<int32_t>(sm.stk_end[stk_top]);
    const int32_t depth = sm.stk_depth[stk_top];
    const int32_t out_slot = sm.stk_slot[stk_top];
    const uint64_t cur_key = sm.stk_key[stk_top];
    const int32_t n = en - st;

    // 1. Compute parent stats in warp registers.
    int32_t l_cnt = 0;
    double l_w = 0.0;
    double l_sy = 0.0;
    double l_sy2 = 0.0;
    float l_lo = FLT_MAX;
    float l_hi = -FLT_MAX;
    for (int32_t j = lane; j < n; j += 32) {
      l_cnt += static_cast<int32_t>(sm.mult[st + j]);
      const double wv = sm.w[st + j];
      l_w += wv;
      if constexpr (IS_REG) {
        const float yf = sm.y[st + j];
        const double yd = static_cast<double>(yf);
        l_lo = fminf(l_lo, yf);
        l_hi = fmaxf(l_hi, yf);
        l_sy += wv * yd;
        l_sy2 += wv * yd * yd;
      }
    }
    const int32_t total_cnt = WarpSumInt(l_cnt);
    const double parent_w = WarpSumDouble(l_w);
    double parent_sy = 0.0;
    double mean_y = 0.0;
    double parent_var_s = 0.0;
    double parent_pois = 0.0;
    double parent_gini_s = 0.0;
    bool pure = true;

    if constexpr (IS_REG) {
      parent_sy = WarpSumDouble(l_sy);
      const double parent_sy2 = WarpSumDouble(l_sy2);
      const float lo = WarpMinFloat(l_lo);
      const float hi = WarpMaxFloat(l_hi);
      mean_y = (parent_w > 0.0) ? (parent_sy / parent_w) : 0.0;
      const double var = (parent_w > 0.0) ? (parent_sy2 / parent_w - mean_y * mean_y) : 0.0;
      pure = (sklearn_rules != 0) ? (lo >= hi) : (var <= 1e-12);
      parent_var_s = (parent_w > 0.0) ? (parent_sy * parent_sy / parent_w) : 0.0;
      parent_pois = (split_rule == kRangerSplitPoisson) ? RFPoissonNodeTerm(parent_w, parent_sy) : 0.0;
    } else {
      double* cls_dst = d_sub_cls + static_cast<size_t>(out_slot) * static_cast<size_t>(num_classes);
      const double def_val = (parent_w > 0.0) ? 0.0 : (1.0 / static_cast<double>(num_classes));
      for (int32_t c = lane; c < num_classes; c += 32) cls_dst[c] = def_val;
      __syncwarp();  // ensure all lanes finish default-filling cls_dst before lane 0 writes observed classes
      const double inv_w = (parent_w > 0.0) ? (1.0 / parent_w) : 0.0;
      const bool has1 = (lane + 32 < n);
      const int32_t c0 = (lane < n) ? sm.cls[st + lane] : -1;
      const int32_t c1 = has1 ? sm.cls[st + lane + 32] : -1;
      const int64_t m0_q = (lane < n) ? static_cast<int64_t>(sm.mult[st + lane]) : 0;
      const int64_t m1_q = has1 ? static_cast<int64_t>(sm.mult[st + lane + 32]) : 0;
      uint64_t rem = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
      int32_t non_zero = 0;
      double sq_sum = 0.0;
      while (rem != 0ULL) {
        const int fl = __ffsll(static_cast<long long>(rem)) - 1;  // NOLINT(runtime/int)
        const int32_t c = (fl < 32) ? __shfl_sync(0xFFFFFFFFu, c0, fl)
                                    : __shfl_sync(0xFFFFFFFFu, c1, fl - 32);
        const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, lane < n && c0 == c);
        const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, has1 && c1 == c);
        rem &= ~(static_cast<uint64_t>(m0) | (static_cast<uint64_t>(m1) << 32));
        if (c < 0) continue;
        const int64_t qsum = WarpSumInt64(((lane < n && c0 == c) ? m0_q : 0) + ((has1 && c1 == c) ? m1_q : 0));
        const double cw = static_cast<double>(qsum) * d_class_w[c];
        if (cw > 0.0) ++non_zero;
        sq_sum += cw * cw;
        if (lane == 0 && parent_w > 0.0) {
          cls_dst[c] = (sklearn_rules != 0) ? (cw / parent_w) : (cw * inv_w);
        }
      }
      pure = (non_zero <= 1);
      parent_gini_s = (parent_w > 0.0) ? (sq_sum / parent_w) : 0.0;
    }

    const bool large_enough =
        (n >= 2) && (sklearn_rules != 0 ? (n >= min_node_size && n / 2 >= min_bucket) : (total_cnt > min_node_size));
    const bool can_split = (!pure && depth < max_depth && large_enough &&
                            (sklearn_rules == 0 || parent_w >= 2.0 * min_weight));

    WarpFeatSplit best{};
    best.score = -1e300;
    best.imp_gain = 0.0;
    best.feat_id = -1;
    best.bin_thr = 0u;
    best.next_bin = kRangerMissingBin;
    best.default_left = 1u;
    best.has_missing = 0u;
    best.varies = 0u;

    if (can_split) {
      bool varies = false;
      const auto try_feat = [&](int32_t f, bool first_only) {
        if (d_num_bins[f] <= 1 && sklearn_rules == 0) return;
        const uint8_t* col_bins = d_bins + static_cast<size_t>(f) * static_cast<size_t>(n_rows);
        const WarpFeatSplit cand =
            (n <= 32)
                ? EvalFeatureWarp32<IS_REG>(sm, st, n, f, n_rows, num_classes, split_rule, sklearn_rules,
                                            min_bucket, min_weight, min_score, num_random_splits, seed,
                                            root.tree_id, cur_key, parent_w, parent_sy, parent_var_s,
                                            parent_pois, parent_gini_s, d_class_w, col_bins)
                : EvalFeatureWarp64<IS_REG>(sm, st, n, f, n_rows, num_classes, split_rule, sklearn_rules,
                                            min_bucket, min_weight, min_score, num_random_splits, seed,
                                            root.tree_id, cur_key, parent_w, parent_sy, parent_var_s,
                                            parent_pois, parent_gini_s, d_class_w, col_bins);
        if (cand.varies != 0u) {
          varies = true;
          if (first_only) {
            best = cand;
          } else if (cand.feat_id >= 0 &&
                     (cand.score > best.score ||
                      (cand.score == best.score && (best.feat_id < 0 || cand.feat_id < best.feat_id)))) {
            best = cand;
          }
        }
      };

      for (int32_t a = 0; a < n_always; ++a) {
        try_feat(d_always_list[a], false);
      }
      if (pool_n > 0 && mtry > 0) {
        if (mtry >= pool_n) {
          for (int32_t s = 0; s < pool_n; ++s) {
            try_feat((d_non_always_pool != nullptr) ? d_non_always_pool[s] : s, false);
          }
        } else {
          const uint64_t draw_key =
              (sklearn_rules != 0)
                  ? cur_key
                  : GeurtsMix(GeurtsRootKey(seed, root.tree_id) ^
                              ((cur_key + 1ull) * 0x9FB21C651E98DF25ull));
          const int32_t rot = (pool_n <= 32) ? 0 : UniformBijectionRotation(draw_key, pool_n);
          for (int32_t k = 0; k < pool_n && (k < mtry || (sklearn_rules != 0 && !varies)); ++k) {
            const int32_t slot = UniformBijectionPermuteWithRot(draw_key, k, pool_n, pool_feistel_bits, rot);
            const int32_t f = (d_non_always_pool != nullptr) ? d_non_always_pool[slot] : slot;
            try_feat(f, k >= mtry);
          }
        }
      }
    }

    int32_t n_left = 0;
    int32_t n_right = 0;
    int32_t left_slot = -1;
    int32_t right_slot = -1;
    if (best.feat_id >= 0) {
      const uint8_t* col_bins = d_bins + static_cast<size_t>(best.feat_id) * static_cast<size_t>(n_rows);
      const bool has0 = (lane < n);
      const bool has1 = (lane + 32 < n);
      const int32_t r0 = has0 ? sm.rows[st + lane] : 0;
      const int32_t r1 = has1 ? sm.rows[st + lane + 32] : 0;
      const uint16_t m0 = has0 ? sm.mult[st + lane] : 0u;
      const uint16_t m1 = has1 ? sm.mult[st + lane + 32] : 0u;
      const float y0 = (IS_REG && has0) ? sm.y[st + lane] : 0.0f;
      const float y1 = (IS_REG && has1) ? sm.y[st + lane + 32] : 0.0f;
      const int32_t c0 = (!IS_REG && has0) ? sm.cls[st + lane] : -1;
      const int32_t c1 = (!IS_REG && has1) ? sm.cls[st + lane + 32] : -1;
      const double w0 = has0 ? sm.w[st + lane] : 0.0;
      const double w1 = has1 ? sm.w[st + lane + 32] : 0.0;

      const uint8_t b0 = has0 ? col_bins[r0] : kRangerMissingBin;
      const uint8_t b1 = has1 ? col_bins[r1] : kRangerMissingBin;
      const bool gl0 = has0 && ((b0 == kRangerMissingBin) ? (best.default_left != 0u) : (b0 <= best.bin_thr));
      const bool gl1 = has1 && ((b1 == kRangerMissingBin) ? (best.default_left != 0u) : (b1 <= best.bin_thr));
      const uint32_t lm0 = __ballot_sync(0xFFFFFFFFu, gl0);
      const uint32_t lm1 = __ballot_sync(0xFFFFFFFFu, gl1);
      const int32_t nl0 = __popc(lm0);
      n_left = nl0 + __popc(lm1);
      n_right = n - n_left;

      if (n_left > 0 && n_right > 0) {
        __syncwarp();
        if (has0) {
          const int32_t lb0 = __popc(lm0 & ((1u << lane) - 1u));
          const int32_t dst0 = st + (gl0 ? lb0 : (n_left + (lane - lb0)));
          sm.rows[dst0] = r0;
          sm.mult[dst0] = m0;
          if constexpr (IS_REG) sm.y[dst0] = y0;
          else sm.cls[dst0] = c0;
          sm.w[dst0] = w0;
        }
        if (has1) {
          const int32_t lb1 = nl0 + __popc(lm1 & ((1u << lane) - 1u));
          const int32_t dst1 = st + (gl1 ? lb1 : (n_left + (lane + 32 - lb1)));
          sm.rows[dst1] = r1;
          sm.mult[dst1] = m1;
          if constexpr (IS_REG) sm.y[dst1] = y1;
          else sm.cls[dst1] = c1;
          sm.w[dst1] = w1;
        }
        __syncwarp();

        int32_t pair_base = 0;
        if (lane == 0) pair_base = atomicAdd(d_global_node_cnt, 2);
        pair_base = __shfl_sync(0xFFFFFFFFu, pair_base, 0);
        left_slot = pair_base;
        right_slot = pair_base + 1;
        const int32_t l_seq = local_child_seq++;
        const int32_t r_seq = local_child_seq++;
        // Under ranger rules (sklearn_rules == 0), set bit 31 so subtree descendant keys never collide with
        // ordinary 32-bit node IDs in either SampleCandidateFeatures or RFCutBits (which reads low 32 bits).
        const auto ranger_sub_key = [&](int32_t seq) -> uint64_t {
          const uint64_t h = GeurtsMix((static_cast<uint64_t>(root.nid) << 32) ^
                                       (static_cast<uint64_t>(seq) * 0x9E3779B97F4A7C15ull) ^
                                       0xD1B54A32D192ED03ull);
          return 0x80000000ULL | (static_cast<uint32_t>(h) & 0x7FFFFFFFu);
        };
        const uint64_t l_key = (sklearn_rules != 0) ? GeurtsChildKey(cur_key, false) : ranger_sub_key(l_seq);
        const uint64_t r_key = (sklearn_rules != 0) ? GeurtsChildKey(cur_key, true) : ranger_sub_key(r_seq);
        const int32_t mid = st + n_left;
        // Push larger child first so DFS stack height is strictly <= log2(64) + 1 = 7.
        if (lane == 0) {
          if (n_left >= n_right) {
            sm.stk_start[stk_top] = static_cast<int8_t>(st);
            sm.stk_end[stk_top] = static_cast<int8_t>(mid);
            sm.stk_depth[stk_top] = depth + 1;
            sm.stk_slot[stk_top] = left_slot;
            sm.stk_key[stk_top] = l_key;
            sm.stk_start[stk_top + 1] = static_cast<int8_t>(mid);
            sm.stk_end[stk_top + 1] = static_cast<int8_t>(en);
            sm.stk_depth[stk_top + 1] = depth + 1;
            sm.stk_slot[stk_top + 1] = right_slot;
            sm.stk_key[stk_top + 1] = r_key;
          } else {
            sm.stk_start[stk_top] = static_cast<int8_t>(mid);
            sm.stk_end[stk_top] = static_cast<int8_t>(en);
            sm.stk_depth[stk_top] = depth + 1;
            sm.stk_slot[stk_top] = right_slot;
            sm.stk_key[stk_top] = r_key;
            sm.stk_start[stk_top + 1] = static_cast<int8_t>(st);
            sm.stk_end[stk_top + 1] = static_cast<int8_t>(mid);
            sm.stk_depth[stk_top + 1] = depth + 1;
            sm.stk_slot[stk_top + 1] = left_slot;
            sm.stk_key[stk_top + 1] = l_key;
          }
        }
        stk_top += 2;
        __syncwarp();
      } else {
        best.feat_id = -1;
      }
    }

    if (lane == 0) {
      SubNodeOutDev node_out{};
      node_out.left_slot = left_slot;
      node_out.right_slot = right_slot;
      node_out.split_feature = best.feat_id;
      node_out.leaf_count = total_cnt;
      node_out.n_left = n_left;
      node_out.n_right = n_right;
      node_out.imp_gain = (best.feat_id >= 0) ? best.imp_gain : 0.0;
      node_out.mean_y = mean_y;
      node_out.bin_thr = best.bin_thr;
      node_out.next_bin = best.next_bin;
      node_out.default_left = best.default_left;
      node_out.has_missing = best.has_missing;
      d_sub_out[out_slot] = node_out;
    }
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
  const int32_t batch_size = std::min<int32_t>(T, std::min<int32_t>(128, max_b_by_mem));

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
  CudaBuf<int32_t> d_root_len;
  CudaBuf<uint32_t> d_const_cur, d_const_next;
  CudaBuf<int32_t> d_cnt_cur, d_cnt_next;
  CudaBuf<RangerParentConstDev> d_parent_const;
  CudaBuf<int32_t> d_always_list_dev, d_non_always_pool_dev;
  CudaBuf<int32_t> d_cursor, d_open_idx, d_max_width;
  CudaBuf<SmallRootDev> d_small_roots;
  CudaBuf<SubNodeOutDev> d_sub_out;
  CudaBuf<double> d_sub_cls;
  CudaBuf<int32_t> d_sub_node_cnt;
  const bool want_impurity_imp =
      (params.importance_mode == kRangerImpImpurity || params.importance_mode == kRangerImpImpurityCorrected);

  const int32_t pool_n = static_cast<int32_t>(non_always_pool.size());
  const int32_t total_pool = air_mode ? (2 * pool_n) : pool_n;
  const int32_t pool_feistel_bits = RFComputeFeistelBits(total_pool);
  const bool uniform_select = (input.split_select_weights == nullptr);
  bool has_cat_order = false;
  if (params.respect_unordered_factors == kRangerFactorOrder) {
    for (int32_t f = 0; f < P; ++f) {
      if (binned.is_categorical[static_cast<size_t>(f)] != 0u) {
        has_cat_order = true;
        break;
      }
    }
  }
  const bool split_rule_supports_warp =
      (params.split_rule == kRangerSplitVariance || params.split_rule == kRangerSplitGini ||
       params.split_rule == kRangerSplitExtraTrees || params.split_rule == kRangerSplitHellinger ||
       params.split_rule == kRangerSplitPoisson);
  const bool use_small_subtree =
      uniform_select && !air_mode && params.quantreg == 0 && !has_cat_order && split_rule_supports_warp && C <= 64;
  const int32_t max_cands =
      std::max<int32_t>(1, (air_mode ? 2 : 1) * static_cast<int32_t>(always_list.size()) +
                               std::min<int32_t>(mtry, total_pool));
  if (uniform_select) {
    if (!always_list.empty()) d_always_list_dev.Upload(always_list.data(), always_list.size());
    if (!non_always_pool.empty()) d_non_always_pool_dev.Upload(non_always_pool.data(), non_always_pool.size());
    if (sklearn_rules) d_max_width.Alloc(1);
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
    d_min_weight.Alloc(static_cast<size_t>(B));
    if (params.min_weight_fraction > 0.0) {
      d_root_len.Upload(root_len.data(), root_len.size());
      RangerComputeRootMinWeightKernel<<<static_cast<uint32_t>(B), 256>>>(
          d_root_len.ptr, B, n, C, is_reg ? 1 : 0, params.min_weight_fraction,
          d_row_idx.ptr, d_inbag.ptr, d_y.ptr, d_class_w.ptr, d_min_weight.ptr);
      RF_CUDA_CHECK(cudaGetLastError());
    } else {
      RF_CUDA_CHECK(cudaMemsetAsync(d_min_weight.ptr, 0, static_cast<size_t>(B) * sizeof(double), nullptr));
    }

    std::vector<ActiveNodeDev> active;
    active.reserve(static_cast<size_t>(B));
    std::vector<SmallRootDev> pending_small_roots;
    for (int32_t b = 0; b < B; ++b) {
      const int32_t root_id = add_node(&model->trees[static_cast<size_t>(t0 + b)]);
      const uint64_t rkey = sklearn_rules ? GeurtsRootKey(params.seed, t0 + b) : 0u;
      if (use_small_subtree && root_len[static_cast<size_t>(b)] <= kSmallSubtreeMaxRows) {
        pending_small_roots.push_back(
            SmallRootDev{b, t0 + b, root_id, 0, root_len[static_cast<size_t>(b)], 0, rkey});
      } else {
        active.push_back(ActiveNodeDev{b, t0 + b, root_id, 0, root_len[static_cast<size_t>(b)], rkey});
      }
    }
    if (sklearn_rules && !active.empty()) {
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
        const size_t n_cand_slots = static_cast<size_t>(n_spl) * static_cast<size_t>(max_cands);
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
          if (uniform_select) {
            // Non-sklearn_rules with uniform feature selection: generate candidates directly on device.
            d_cands.Alloc(n_cand_slots);
            RangerFillCandsKernel<<<static_cast<uint32_t>(n_spl), 128>>>(
                d_spl_nodes.ptr, d_always_list_dev.ptr, static_cast<int32_t>(always_list.size()),
                d_non_always_pool_dev.ptr, pool_n, total_pool, pool_feistel_bits,
                n_spl, P, mtry, 0, max_cands, air_mode ? 1 : 0, params.sklearn_rules, params.seed, d_cands.ptr);
            RF_CUDA_CHECK(cudaGetLastError());
          } else {
            // Weighted split_select_weights: draw bounded slices on host; when sklearn_rules,
            // RangerHistAndSplitKernel skips known-constant features in O(1) on device and RangerReduceBestSplitKernel
            // updates d_const_cur in-place without D2H candidate-flag transfers.
            std::vector<int32_t> h_cands(n_cand_slots, -1);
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
          }
          d_cand_out.Alloc(n_cand_slots);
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
          d_cands.Alloc(n_cand_slots);
          d_cursor.Alloc(static_cast<size_t>(n_spl));
          RF_CUDA_CHECK(cudaMemsetAsync(d_cands.ptr, 0xFF, n_cand_slots * sizeof(int32_t), nullptr));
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
          const int32_t l_len = mid - node.start;
          const int32_t r_len = node.end - mid;
          const uint64_t l_key = child_key(left_id, false);
          const uint64_t r_key = child_key(right_id, true);
          const int32_t parent_orig = spl_orig_idx[static_cast<size_t>(c0 + i)];
          if (use_small_subtree && l_len <= kSmallSubtreeMaxRows) {
            pending_small_roots.push_back(
                SmallRootDev{node.b, node.tree_id, left_id, node.start, mid, depth + 1, l_key});
          } else {
            next_active.push_back(ActiveNodeDev{node.b, node.tree_id, left_id, node.start, mid, l_key});
            if (sklearn_rules) {
              next_parent_const.push_back(
                  RangerParentConstDev{parent_orig, (best.child_const & 1u) != 0u ? best.feat_id : -1});
            }
          }
          if (use_small_subtree && r_len <= kSmallSubtreeMaxRows) {
            pending_small_roots.push_back(
                SmallRootDev{node.b, node.tree_id, right_id, mid, node.end, depth + 1, r_key});
          } else {
            next_active.push_back(ActiveNodeDev{node.b, node.tree_id, right_id, mid, node.end, r_key});
            if (sklearn_rules) {
              next_parent_const.push_back(
                  RangerParentConstDev{parent_orig, (best.child_const & 2u) != 0u ? best.feat_id : -1});
            }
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

    // Grow all collected small subtrees (len <= kSmallSubtreeMaxRows) completely on the GPU in bounded chunks,
    // compacting emitted nodes on device so D2H transfers only actual emitted nodes (no worst-case padding),
    // then splice the resulting subtrees into model->trees in parallel across CPU threads.
    if (!pending_small_roots.empty()) {
      const size_t bytes_per_node =
          sizeof(SubNodeOutDev) + (is_reg ? 0u : static_cast<size_t>(C) * sizeof(double));
      const size_t max_slots_per_chunk =
          std::max<size_t>(256u, (192ULL * 1024ULL * 1024ULL) / std::max<size_t>(1u, bytes_per_node));

      std::vector<std::vector<double>> batch_imp;
      if (want_impurity_imp) {
        batch_imp.assign(static_cast<size_t>(B), std::vector<double>(static_cast<size_t>(P), 0.0));
      }
      std::vector<std::vector<int32_t>> roots_by_tree(static_cast<size_t>(B));

      d_sub_node_cnt.Alloc(1);
      size_t r0 = 0;
      while (r0 < pending_small_roots.size()) {
        size_t r1 = r0;
        size_t chunk_slots = 0;
        while (r1 < pending_small_roots.size()) {
          const int32_t len = pending_small_roots[r1].end - pending_small_roots[r1].start;
          const size_t slots = static_cast<size_t>((len <= 1) ? 1 : (2 * len - 1));
          if (r1 > r0 && chunk_slots + slots > max_slots_per_chunk) break;
          chunk_slots += slots;
          ++r1;
        }
        const int32_t n_sub = static_cast<int32_t>(r1 - r0);
        d_small_roots.Upload(pending_small_roots.data() + r0, static_cast<size_t>(n_sub));
        d_sub_out.Alloc(chunk_slots);
        if (!is_reg) d_sub_cls.Alloc(chunk_slots * static_cast<size_t>(C));
        RF_CUDA_CHECK(cudaMemcpy(d_sub_node_cnt.ptr, &n_sub, sizeof(int32_t), cudaMemcpyHostToDevice));

        const uint32_t grid_sub =
            static_cast<uint32_t>((n_sub + kSubtreeWarpsPerBlock - 1) / kSubtreeWarpsPerBlock);
        const uint32_t blk_sub = static_cast<uint32_t>(kSubtreeWarpsPerBlock * 32);
        const auto sub_kernel = is_reg ? RangerSmallSubtreeKernel<true> : RangerSmallSubtreeKernel<false>;
        sub_kernel<<<grid_sub, blk_sub>>>(
            d_small_roots.ptr, n_sub, n, P, C, params.split_rule, params.sklearn_rules,
            min_node_size, min_bucket, max_depth, mtry, params.num_random_splits, params.seed,
            d_always_list_dev.ptr, static_cast<int32_t>(always_list.size()),
            d_non_always_pool_dev.ptr, pool_n, pool_feistel_bits,
            d_min_weight.ptr, d_bins.ptr, d_num_bins.ptr, d_row_idx.ptr, d_inbag.ptr,
            d_y.ptr, d_class_w.ptr, d_sub_out.ptr, d_sub_cls.ptr, d_sub_node_cnt.ptr);
        RF_CUDA_CHECK(cudaGetLastError());

        int32_t total_used = n_sub;
        RF_CUDA_CHECK(cudaMemcpy(&total_used, d_sub_node_cnt.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost));
        const size_t used_sz = static_cast<size_t>(total_used);
        std::vector<SubNodeOutDev> h_sub_out(used_sz);
        RF_CUDA_CHECK(cudaMemcpy(h_sub_out.data(), d_sub_out.ptr, used_sz * sizeof(SubNodeOutDev),
                                 cudaMemcpyDeviceToHost));
        std::vector<double> h_sub_cls;
        if (!is_reg) {
          h_sub_cls.resize(used_sz * static_cast<size_t>(C));
          RF_CUDA_CHECK(cudaMemcpy(h_sub_cls.data(), d_sub_cls.ptr, h_sub_cls.size() * sizeof(double),
                                   cudaMemcpyDeviceToHost));
        }

        for (int32_t b = 0; b < B; ++b) roots_by_tree[static_cast<size_t>(b)].clear();
        for (int32_t idx = 0; idx < n_sub; ++idx) {
          roots_by_tree[static_cast<size_t>(pending_small_roots[r0 + static_cast<size_t>(idx)].b)].push_back(idx);
        }

        #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1) if (B >= 2)
        for (int32_t b = 0; b < B; ++b) {
          const auto& my_roots = roots_by_tree[static_cast<size_t>(b)];
          if (my_roots.empty()) continue;
          RangerTree& tree = model->trees[static_cast<size_t>(t0 + b)];
          double* imp_b = want_impurity_imp ? batch_imp[static_cast<size_t>(b)].data() : nullptr;
          std::vector<std::pair<int32_t, int32_t>> stk;  // (slot in h_sub_out, target nid in tree)
          stk.reserve(128);
          for (int32_t idx : my_roots) {
            const SmallRootDev& sr = pending_small_roots[r0 + static_cast<size_t>(idx)];
            stk.clear();
            stk.emplace_back(idx, sr.nid);
            while (!stk.empty()) {
              const auto [slot, nid] = stk.back();
              stk.pop_back();
              const SubNodeOutDev& o = h_sub_out[static_cast<size_t>(slot)];
              tree.leaf_count[static_cast<size_t>(nid)] = o.leaf_count;
              if (is_reg) {
                tree.node_values[static_cast<size_t>(nid)] = o.mean_y;
              } else {
                const double* src_cls = h_sub_cls.data() + static_cast<size_t>(slot) * static_cast<size_t>(C);
                std::memcpy(tree.node_values.data() + static_cast<size_t>(nid) * static_cast<size_t>(C),
                            src_cls, static_cast<size_t>(C) * sizeof(double));
              }
              if (o.split_feature >= 0) {
                const int32_t left_id = add_node(&tree);
                const int32_t right_id = add_node(&tree);
                tree.left_child[static_cast<size_t>(nid)] = left_id;
                tree.right_child[static_cast<size_t>(nid)] = right_id;
                tree.split_feature[static_cast<size_t>(nid)] = o.split_feature;
                tree.default_left[static_cast<size_t>(nid)] = ranger_detail::MissingSide(
                    params, o.has_missing != 0u, o.default_left, o.n_left, o.n_right);
                tree.is_cat_split[static_cast<size_t>(nid)] = 0u;
                binned.SetNumericSplit(o.split_feature, o.bin_thr, o.next_bin, nid, &tree);
                if (imp_b != nullptr) imp_b[static_cast<size_t>(o.split_feature)] += o.imp_gain;
                stk.emplace_back(o.right_slot, right_id);
                stk.emplace_back(o.left_slot, left_id);
              }
            }
          }
        }
        r0 = r1;
      }

      if (want_impurity_imp) {
        for (int32_t b = 0; b < B; ++b) {
          const auto& imp_b = batch_imp[static_cast<size_t>(b)];
          for (int32_t f = 0; f < P; ++f) {
            imp_real[static_cast<size_t>(f)] += imp_b[static_cast<size_t>(f)];
            if (sklearn_rules) tree_imp[static_cast<size_t>(t0 + b)][static_cast<size_t>(f)] += imp_b[static_cast<size_t>(f)];
          }
        }
      }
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
