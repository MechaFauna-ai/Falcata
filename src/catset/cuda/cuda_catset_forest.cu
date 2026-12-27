/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include <Falcata/catset_forest.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/utils/log.h>

#include <cub/cub.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "../catset_internal.hpp"
#include "../../boosting/predict_device_router.hpp"

namespace Falcata {

namespace {

using namespace CatSetInternal;  // NOLINT(build/namespaces)
using CudaU64 = unsigned long long;  // NOLINT(runtime/int)

constexpr int kCsBlockSize = 256;
constexpr int kCsNumHistStride = 257;  // up to 256 bins + 1 NaN sentinel bin
constexpr int kCsSharedRankMaxK = 256;
constexpr int kCsBlockRankThreads = 256;
constexpr int kCsBlockRankItems = 4;
constexpr int kCsBlockRankMaxV = kCsBlockRankThreads * kCsBlockRankItems;  // 1024

__device__ __forceinline__ void CsAtomicAddI64(int64_t* addr, int64_t val) {
  atomicAdd(reinterpret_cast<CudaU64*>(addr), static_cast<CudaU64>(val));
}

__device__ __forceinline__ uint64_t DeviceMix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

__device__ __forceinline__ double DeviceRandUniform(uint64_t* state) {
  *state = DeviceMix64(*state);
  return __dmul_rn(static_cast<double>((*state >> 11) & ((1ULL << 53) - 1)),
                   (1.0 / static_cast<double>(1ULL << 53)));
}

__device__ __forceinline__ int64_t DeviceQuantizeScoreKey(double v) {
  if (!isfinite(v)) {
    return (v > 0.0) ? INT64_MAX : INT64_MIN;
  }
  if (v == 0.0) v = 0.0;
  const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(v));
  uint64_t ordered = (bits & 0x8000000000000000ULL) ? ~bits : (bits | 0x8000000000000000ULL);
  ordered = (ordered + 0x800ULL) >> 12;
  return static_cast<int64_t>(ordered);
}

__device__ __forceinline__ double DeviceApplyL1(double sum_g, double l1) {
  if (l1 <= 0.0) return sum_g;
  if (sum_g > l1) return __dsub_rn(sum_g, l1);
  if (sum_g < -l1) return __dadd_rn(sum_g, l1);
  return 0.0;
}

__device__ __forceinline__ double DeviceLeafGain(double sum_g, double sum_h, double l1, double l2) {
  const double denom = __dadd_rn(sum_h, l2);
  if (!(denom > kCatSetEps)) return 0.0;
  const double g_eff = DeviceApplyL1(sum_g, l1);
  return __ddiv_rn(__dmul_rn(0.5, __dmul_rn(g_eff, g_eff)), denom);
}

struct DeviceNodeEvalInfo {
  double sum_g;
  double sum_h;
  double gain;
  int64_t eff_count;
};

struct DeviceNodeEvalBatch {
  DeviceNodeEvalInfo nodes[2];
};

struct DeviceNumSplit {
  int64_t gain_key;
  double gain;
  int32_t feature_idx;
  int32_t num_bin_threshold;
  uint8_t valid;
  uint8_t default_left;
  uint16_t pad;
  int32_t pad2;
};

__device__ __forceinline__ bool DeviceIsBetterNumSplit(const DeviceNumSplit& cand, const DeviceNumSplit& cur) {
  if (cand.valid == 0u) return false;
  if (cur.valid == 0u) return true;
  if (cand.gain_key != cur.gain_key) return cand.gain_key > cur.gain_key;
  if (cand.feature_idx != cur.feature_idx) return cand.feature_idx < cur.feature_idx;
  if (cand.num_bin_threshold != cur.num_bin_threshold) {
    return cand.num_bin_threshold < cur.num_bin_threshold;
  }
  return cand.default_left > cur.default_left;
}

struct DeviceTokScore {
  int64_t score_key;
  int32_t tok;
  int32_t active;
};

struct DeviceTokScoreCmp {
  __device__ __forceinline__ bool operator()(const DeviceTokScore& a, const DeviceTokScore& b) const {
    if (a.active != b.active) return a.active > b.active;
    if (a.score_key != b.score_key) return a.score_key > b.score_key;
    return a.tok < b.tok;
  }
};

struct DeviceSetSplit {
  int64_t gain_key;
  double gain;
  int32_t best_k;
  int32_t K;
  int32_t set_feature_idx;
  uint8_t valid;
  uint8_t dir;
  uint16_t pad;
};

// Evaluate numerical histogram splits on GPU (bit-identical to CPU EvaluateNumHistogramBestSplit).
__global__ void CatSetEvalNumHistKernel(
    const int32_t B,
    const int32_t n_act_num,
    const int32_t* __restrict__ active_num,
    const int32_t* __restrict__ num_bins_per_col,
    const int64_t* __restrict__ hist_qg_all,
    const int64_t* __restrict__ hist_qh_all,
    const int64_t* __restrict__ hist_cnt_all,
    const double inv_scale_g,
    const double inv_scale_h,
    const DeviceNodeEvalBatch node_batch,
    const int32_t min_samples_leaf,
    const double min_sum_hessian_leaf,
    const double lambda_l1,
    const double lambda_l2,
    const double min_gain_to_split,
    DeviceNumSplit* __restrict__ out_splits) {
  const int32_t s = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  const int32_t b = static_cast<int32_t>(blockIdx.y);
  if (b >= B || s >= n_act_num) return;

  DeviceNumSplit best{};
  best.valid = 0u;
  best.gain_key = INT64_MIN;
  best.gain = -INFINITY;
  best.feature_idx = -1;
  best.num_bin_threshold = -1;
  best.default_left = 1u;

  const int32_t f = active_num[s];
  const int32_t n_bins = num_bins_per_col[f];
  const size_t base = (static_cast<size_t>(b) * static_cast<size_t>(n_act_num) + static_cast<size_t>(s)) *
                      static_cast<size_t>(kCsNumHistStride);
  const int64_t* hist_qg = hist_qg_all + base;
  const int64_t* hist_qh = hist_qh_all + base;
  const int64_t* hist_cnt = hist_cnt_all + base;

  if (n_bins >= 1) {
    const double nan_g = __dmul_rn(static_cast<double>(hist_qg[n_bins]), inv_scale_g);
    const double nan_h = __dmul_rn(static_cast<double>(hist_qh[n_bins]), inv_scale_h);
    const int64_t nan_c = hist_cnt[n_bins];
    if (n_bins >= 2 || nan_c != 0) {
      const DeviceNodeEvalInfo& ni = node_batch.nodes[b];
      const int num_sweeps = (nan_c > 0) ? 2 : 1;
      for (int sw = 0; sw < num_sweeps; ++sw) {
        const uint8_t def_left = (sw == 0) ? 1u : 0u;
        double lg = (def_left != 0u) ? nan_g : 0.0;
        double lh = (def_left != 0u) ? nan_h : 0.0;
        int64_t lc = (def_left != 0u) ? nan_c : 0;
        const int32_t max_b = (def_left == 0u && nan_c > 0) ? n_bins : (n_bins - 1);
        for (int32_t bin = 0; bin < max_b; ++bin) {
          lg = __dadd_rn(lg, __dmul_rn(static_cast<double>(hist_qg[bin]), inv_scale_g));
          lh = __dadd_rn(lh, __dmul_rn(static_cast<double>(hist_qh[bin]), inv_scale_h));
          lc += hist_cnt[bin];
          const int64_t rc = ni.eff_count - lc;
          const double rh = __dsub_rn(ni.sum_h, lh);
          if (lc < min_samples_leaf || rc < min_samples_leaf ||
              lh < min_sum_hessian_leaf || rh < min_sum_hessian_leaf) {
            continue;
          }
          const double rg = __dsub_rn(ni.sum_g, lg);
          const double gain = __dsub_rn(
              __dadd_rn(DeviceLeafGain(lg, lh, lambda_l1, lambda_l2),
                        DeviceLeafGain(rg, rh, lambda_l1, lambda_l2)),
              ni.gain);
          if (gain > min_gain_to_split && isfinite(gain)) {
            DeviceNumSplit cand{};
            cand.valid = 1u;
            cand.default_left = def_left;
            cand.feature_idx = f;
            cand.num_bin_threshold = bin;
            cand.gain = gain;
            cand.gain_key = DeviceQuantizeScoreKey(gain);
            if (DeviceIsBetterNumSplit(cand, best)) {
              best = cand;
            }
          }
        }
      }
    }
  }
  out_splits[static_cast<size_t>(b) * static_cast<size_t>(n_act_num) + static_cast<size_t>(s)] = best;
}

__global__ void CatSetReduceBestNumSplitKernel(
    const int32_t n_act_num,
    const DeviceNumSplit* __restrict__ in_splits,
    DeviceNumSplit* __restrict__ out_best) {
  constexpr int kRedThreads = 128;
  __shared__ DeviceNumSplit s_best[kRedThreads];
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const DeviceNumSplit* row = in_splits + static_cast<size_t>(b) * static_cast<size_t>(n_act_num);

  DeviceNumSplit best{};
  best.valid = 0u;
  best.gain_key = INT64_MIN;
  best.gain = -INFINITY;
  best.feature_idx = -1;
  best.num_bin_threshold = -1;
  best.default_left = 1u;
  for (int32_t s = tid; s < n_act_num; s += kRedThreads) {
    const DeviceNumSplit cand = row[s];
    if (DeviceIsBetterNumSplit(cand, best)) {
      best = cand;
    }
  }
  s_best[tid] = best;
  __syncthreads();
  for (int off = kRedThreads >> 1; off > 0; off >>= 1) {
    if (tid < off && DeviceIsBetterNumSplit(s_best[tid + off], s_best[tid])) {
      s_best[tid] = s_best[tid + off];
    }
    __syncthreads();
  }
  if (tid == 0) {
    out_best[b] = s_best[0];
  }
}

// Single-block candidate token filter + Fisher score + deterministic descending sort for V <= 1024.
// Exact bit-for-bit match with CPU RankCandidateTokens.
__global__ void CatSetRankTokensSmallKernel(
    const int32_t V,
    const int64_t* __restrict__ tok_stats,
    const double inv_scale_g,
    const double inv_scale_h,
    const int64_t min_cnt,
    const double lambda_l2,
    const int32_t sample_items,
    const double item_sampling_ratio,
    const uint64_t seed_key,
    int32_t* __restrict__ out_K,
    int32_t* __restrict__ out_ordered_desc,
    int32_t* __restrict__ out_rank_desc) {
  using BlockReduceT = cub::BlockReduce<int32_t, kCsBlockRankThreads>;
  using BlockSortT = cub::BlockMergeSort<DeviceTokScore, kCsBlockRankThreads, kCsBlockRankItems>;

  __shared__ union {
    typename BlockReduceT::TempStorage reduce;
    typename BlockSortT::TempStorage sort;
  } temp_storage;
  __shared__ uint8_t s_keep[kCsBlockRankMaxV];
  __shared__ int32_t s_K;

  const int tid = static_cast<int>(threadIdx.x);
  const int64_t* tok_qg = tok_stats;
  const int64_t* tok_qh = tok_qg + V;
  const int64_t* tok_cnt = tok_qh + V;

  if (sample_items != 0) {
    if (tid == 0) {
      uint64_t rng = DeviceMix64(seed_key);
      for (int32_t v = 0; v < V; ++v) {
        if (tok_cnt[v] < min_cnt) {
          s_keep[v] = 0u;
        } else {
          s_keep[v] = (DeviceRandUniform(&rng) < item_sampling_ratio) ? 1u : 0u;
        }
      }
    }
    __syncthreads();
  }

  DeviceTokScore items[kCsBlockRankItems];
  int32_t local_active = 0;
#pragma unroll
  for (int it = 0; it < kCsBlockRankItems; ++it) {
    const int32_t v = tid * kCsBlockRankItems + it;
    if (v < V) {
      const bool keep = (sample_items != 0) ? (s_keep[v] != 0u) : (tok_cnt[v] >= min_cnt);
      if (keep) {
        const double tg = __dmul_rn(static_cast<double>(tok_qg[v]), inv_scale_g);
        const double th = __dmul_rn(static_cast<double>(tok_qh[v]), inv_scale_h);
        const double denom = __dadd_rn(__dadd_rn(th, lambda_l2), kCatSetEps);
        const double score = __ddiv_rn(-tg, denom);
        items[it] = DeviceTokScore{DeviceQuantizeScoreKey(score), v, 1};
        ++local_active;
      } else {
        items[it] = DeviceTokScore{INT64_MIN, v, 0};
      }
    } else {
      items[it] = DeviceTokScore{INT64_MIN, V + v, 0};
    }
  }

  const int32_t total_K = BlockReduceT(temp_storage.reduce).Sum(local_active);
  if (tid == 0) {
    s_K = total_K;
    *out_K = total_K;
  }
  __syncthreads();
  const int32_t K = s_K;

  for (int32_t v = tid; v < V; v += kCsBlockRankThreads) {
    out_rank_desc[v] = K;
  }
  if (K == 0) {
    return;
  }

  BlockSortT(temp_storage.sort).Sort(items, DeviceTokScoreCmp{});
  __syncthreads();

#pragma unroll
  for (int it = 0; it < kCsBlockRankItems; ++it) {
    const int32_t r = tid * kCsBlockRankItems + it;
    if (r < K) {
      const int32_t tok = items[it].tok;
      out_ordered_desc[r] = tok;
      out_rank_desc[tok] = r;
    }
  }
}

__device__ __forceinline__ uint64_t ScoreKeyToDescRadixKey(int64_t score_key) {
  return ~(static_cast<uint64_t>(score_key) ^ 0x8000000000000000ULL);
}

// Large-vocab (V > 1024) step 1: parallel frequency-threshold filter (preserves ascending token order).
__global__ void CatSetFlagMinCntKernel(
    const int32_t V,
    const int64_t* __restrict__ tok_cnt,
    const int64_t min_cnt,
    uint8_t* __restrict__ out_flags,
    int32_t* __restrict__ out_ids) {
  const int32_t stride = static_cast<int32_t>(gridDim.x) * static_cast<int32_t>(blockDim.x);
  for (int32_t v = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                   static_cast<int32_t>(threadIdx.x);
       v < V;
       v += stride) {
    out_ids[v] = v;
    out_flags[v] = (tok_cnt[v] >= min_cnt) ? 1u : 0u;
  }
}

// Large-vocab (V > 1024) optional item_sampling_ratio < 1.0: runs chained Mix64 ONLY over the
// qual_K frequency-qualified tokens (exact CPU sampling order, avoiding scanning filtered tokens).
__global__ void CatSetSampleQualFlagsKernel(
    const int32_t qual_K,
    const double item_sampling_ratio,
    const uint64_t seed_key,
    uint8_t* __restrict__ out_flags) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  uint64_t rng = DeviceMix64(seed_key);
  for (int32_t q = 0; q < qual_K; ++q) {
    out_flags[q] = (DeviceRandUniform(&rng) < item_sampling_ratio) ? 1u : 0u;
  }
}

// Large-vocab (V > 1024) step 2: compute Fisher scores in parallel ONLY for the K surviving tokens.
__global__ void CatSetComputeSelectedScoresKernel(
    const int32_t K,
    const int32_t V,
    const int32_t* __restrict__ sel_ids,
    const int64_t* __restrict__ tok_stats,
    const double inv_scale_g,
    const double inv_scale_h,
    const double lambda_l2,
    uint64_t* __restrict__ out_keys) {
  const int32_t r = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (r >= K) return;
  const int32_t v = sel_ids[r];
  const int64_t* tok_qg = tok_stats;
  const int64_t* tok_qh = tok_qg + V;
  const double tg = __dmul_rn(static_cast<double>(tok_qg[v]), inv_scale_g);
  const double th = __dmul_rn(static_cast<double>(tok_qh[v]), inv_scale_h);
  const double denom = __dadd_rn(__dadd_rn(th, lambda_l2), kCatSetEps);
  const double score = __ddiv_rn(-tg, denom);
  out_keys[r] = ScoreKeyToDescRadixKey(DeviceQuantizeScoreKey(score));
}

__global__ void CatSetFillRankDescKernel(
    const int32_t V,
    const int32_t K,
    int32_t* __restrict__ rank_desc) {
  const int32_t v = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (v < V) {
    rank_desc[v] = K;
  }
}

__global__ void CatSetScatterRankDescKernel(
    const int32_t K,
    const int32_t* __restrict__ ordered_desc,
    int32_t* __restrict__ rank_desc) {
  const int32_t r = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (r < K) {
    rank_desc[ordered_desc[r]] = r;
  }
}

// Evaluate all 2K nested prefix masks on GPU (bit-identical to CPU EvaluateCatSetRankHistograms).
// Launched with 1 block of 2 threads (tid 0 = descending prefix, tid 1 = ascending prefix).
__global__ void CatSetEvalRankHistKernel(
    const int32_t set_feature_idx,
    const int32_t* __restrict__ d_K_ptr,
    const int64_t* __restrict__ rank_hist,
    const double inv_scale_g,
    const double inv_scale_h,
    const double node_g,
    const double node_h,
    const int64_t node_cnt,
    const double parent_gain,
    const int32_t min_samples_leaf,
    const double min_sum_hessian_leaf,
    const double lambda_l1,
    const double lambda_l2,
    const double min_gain_to_split,
    const int32_t max_selected_items,
    DeviceSetSplit* __restrict__ out_split) {
  __shared__ int64_t s_key[2];
  __shared__ double s_gain[2];
  __shared__ int32_t s_best_k[2];

  const int dir = static_cast<int>(threadIdx.x);
  const int32_t K = *d_K_ptr;
  if (K <= 0) {
    if (dir == 0) {
      DeviceSetSplit res{};
      res.valid = 0u;
      res.gain_key = INT64_MIN;
      res.gain = -INFINITY;
      res.best_k = -1;
      res.K = 0;
      res.set_feature_idx = set_feature_idx;
      res.dir = 0u;
      *out_split = res;
    }
    return;
  }

  const int32_t max_k = (max_selected_items > 0 && max_selected_items < K) ? max_selected_items : K;
  const int64_t* h_qg = rank_hist + (dir == 0 ? 0 : 3) * static_cast<size_t>(K);
  const int64_t* h_qh = h_qg + K;
  const int64_t* h_cnt = h_qh + K;

  double rg = 0.0;
  double rh = 0.0;
  int64_t rc = 0;
  int32_t best_k = -1;
  double best_dir_gain = -INFINITY;
  int64_t best_dir_key = INT64_MIN;

  for (int32_t k = 0; k < max_k; ++k) {
    rg = __dadd_rn(rg, __dmul_rn(static_cast<double>(h_qg[k]), inv_scale_g));
    rh = __dadd_rn(rh, __dmul_rn(static_cast<double>(h_qh[k]), inv_scale_h));
    rc += h_cnt[k];
    const int64_t lc = node_cnt - rc;
    const double lh = __dsub_rn(node_h, rh);
    if (lc < min_samples_leaf || rc < min_samples_leaf ||
        lh < min_sum_hessian_leaf || rh < min_sum_hessian_leaf) {
      continue;
    }
    const double lg = __dsub_rn(node_g, rg);
    const double gain = __dsub_rn(
        __dadd_rn(DeviceLeafGain(lg, lh, lambda_l1, lambda_l2),
                  DeviceLeafGain(rg, rh, lambda_l1, lambda_l2)),
        parent_gain);
    if (gain > min_gain_to_split && isfinite(gain)) {
      const int64_t gk = DeviceQuantizeScoreKey(gain);
      if (gk > best_dir_key) {
        best_dir_key = gk;
        best_dir_gain = gain;
        best_k = k;
      }
    }
  }

  s_key[dir] = best_dir_key;
  s_gain[dir] = best_dir_gain;
  s_best_k[dir] = best_k;
  __syncthreads();

  if (dir == 0) {
    DeviceSetSplit res{};
    res.set_feature_idx = set_feature_idx;
    res.K = K;
    const bool v0 = (s_best_k[0] >= 0);
    const bool v1 = (s_best_k[1] >= 0);
    if (!v0 && !v1) {
      res.valid = 0u;
      res.gain_key = INT64_MIN;
      res.gain = -INFINITY;
      res.best_k = -1;
      res.dir = 0u;
    } else if (v0 && (!v1 || s_key[0] > s_key[1] || (s_key[0] == s_key[1] && s_best_k[0] <= s_best_k[1]))) {
      res.valid = 1u;
      res.gain_key = s_key[0];
      res.gain = s_gain[0];
      res.best_k = s_best_k[0];
      res.dir = 0u;
    } else {
      res.valid = 1u;
      res.gain_key = s_key[1];
      res.gain = s_gain[1];
      res.best_k = s_best_k[1];
      res.dir = 1u;
    }
    *out_split = res;
  }
}

// Batched numerical 256-bin + NaN-bin histogram across all active numerical columns.
// Uses a grid-stride feature loop so datasets with > 65535 numerical columns work cleanly.
__global__ void CatSetNumHistKernel(
    const int32_t* __restrict__ node_rows,
    const int32_t count,
    const int64_t nrow,
    const int32_t n_act_num,
    const uint8_t* __restrict__ num_bins_col_major,
    const int32_t* __restrict__ active_num,
    const int64_t* __restrict__ qg,
    const int64_t* __restrict__ qh,
    const int32_t* __restrict__ row_mult,
    int64_t* __restrict__ out_qg,
    int64_t* __restrict__ out_qh,
    int64_t* __restrict__ out_cnt) {
  __shared__ int64_t s_qg[kCsNumHistStride];
  __shared__ int64_t s_qh[kCsNumHistStride];
  __shared__ int64_t s_cnt[kCsNumHistStride];

  const int32_t stride = static_cast<int32_t>(gridDim.x) * kCsBlockSize;
  for (int f_slot = static_cast<int>(blockIdx.y); f_slot < n_act_num; f_slot += static_cast<int>(gridDim.y)) {
    const int32_t f = active_num[f_slot];
    const uint8_t* col_bins = num_bins_col_major + static_cast<size_t>(f) * static_cast<size_t>(nrow);

    for (int b = static_cast<int>(threadIdx.x); b < kCsNumHistStride; b += kCsBlockSize) {
      s_qg[b] = 0;
      s_qh[b] = 0;
      s_cnt[b] = 0;
    }
    __syncthreads();

    for (int32_t i = static_cast<int32_t>(blockIdx.x) * kCsBlockSize + static_cast<int32_t>(threadIdx.x);
         i < count;
         i += stride) {
      const int32_t r = __ldg(node_rows + i);
      const uint8_t b = __ldg(col_bins + r);
      CsAtomicAddI64(&s_qg[b], __ldg(qg + r));
      CsAtomicAddI64(&s_qh[b], __ldg(qh + r));
      CsAtomicAddI64(&s_cnt[b], static_cast<int64_t>(__ldg(row_mult + r)));
    }
    __syncthreads();

    const size_t base = static_cast<size_t>(f_slot) * static_cast<size_t>(kCsNumHistStride);
    for (int b = static_cast<int>(threadIdx.x); b < kCsNumHistStride; b += kCsBlockSize) {
      if (s_cnt[b] != 0) {
        CsAtomicAddI64(out_qg + base + b, s_qg[b]);
        CsAtomicAddI64(out_qh + base + b, s_qh[b]);
        CsAtomicAddI64(out_cnt + base + b, s_cnt[b]);
      }
    }
    __syncthreads();
  }
}

// Accumulate per-token (qg, qh, cnt) statistics for one categorical-set feature over node rows.
// When vocab_size <= 256, accumulates in shared memory first to eliminate global atomic contention.
template <bool USE_SHARED>
__global__ void CatSetTokenStatsKernel(
    const int32_t* __restrict__ node_rows,
    const int32_t count,
    const int32_t vocab_size,
    const int64_t* __restrict__ offsets,
    const int32_t* __restrict__ tokens,
    const int64_t* __restrict__ qg,
    const int64_t* __restrict__ qh,
    const int32_t* __restrict__ row_mult,
    int64_t* __restrict__ out_tok) {
  __shared__ int64_t s_tok[USE_SHARED ? (3 * kCsSharedRankMaxK) : 1];
  if (USE_SHARED) {
    const int tot = 3 * vocab_size;
    for (int idx = static_cast<int>(threadIdx.x); idx < tot; idx += kCsBlockSize) {
      s_tok[idx] = 0;
    }
    __syncthreads();
  }

  int64_t* tok_qg = USE_SHARED ? s_tok : out_tok;
  int64_t* tok_qh = tok_qg + vocab_size;
  int64_t* tok_cnt = tok_qh + vocab_size;

  const int32_t stride = static_cast<int32_t>(gridDim.x) * kCsBlockSize;
  for (int32_t i = static_cast<int32_t>(blockIdx.x) * kCsBlockSize + static_cast<int32_t>(threadIdx.x);
       i < count;
       i += stride) {
    const int32_t r = __ldg(node_rows + i);
    const int64_t beg = __ldg(offsets + r);
    const int64_t end = __ldg(offsets + r + 1);
    if (beg >= end) continue;
    const int64_t g_r = __ldg(qg + r);
    const int64_t h_r = __ldg(qh + r);
    const int64_t c_r = static_cast<int64_t>(__ldg(row_mult + r));
    for (int64_t p = beg; p < end; ++p) {
      const int32_t v = __ldg(tokens + p);
      CsAtomicAddI64(tok_qg + v, g_r);
      CsAtomicAddI64(tok_qh + v, h_r);
      CsAtomicAddI64(tok_cnt + v, c_r);
    }
  }

  if (USE_SHARED) {
    __syncthreads();
    const int tot = 3 * vocab_size;
    for (int idx = static_cast<int>(threadIdx.x); idx < tot; idx += kCsBlockSize) {
      if (s_tok[idx] != 0) {
        CsAtomicAddI64(out_tok + idx, s_tok[idx]);
      }
    }
  }
}

// Single-pass min-rank (desc) & max-rank (asc) 1D histogram reduction for arXiv:2009.09991.
// Layout of out_hist (length 6 * K):
//   [0..K-1]=desc_qg, [K..2K-1]=desc_qh, [2K..3K-1]=desc_cnt,
//   [3K..4K-1]=asc_qg, [4K..5K-1]=asc_qh, [5K..6K-1]=asc_cnt.
// Dynamically selects shared-memory accumulation whenever runtime K <= kCsSharedRankMaxK,
// even for large-vocabulary columns whose active candidate count K is small.
__global__ void CatSetMinMaxRankHistKernel(
    const int32_t* __restrict__ node_rows,
    const int32_t count,
    const int64_t* __restrict__ offsets,
    const int32_t* __restrict__ tokens,
    const int32_t* __restrict__ rank_desc,
    const int32_t* __restrict__ d_K_ptr,
    const int64_t* __restrict__ qg,
    const int64_t* __restrict__ qh,
    const int32_t* __restrict__ row_mult,
    int64_t* __restrict__ out_hist) {
  const int32_t K = *d_K_ptr;
  if (K <= 0) return;
  const bool use_shared = (K <= kCsSharedRankMaxK);
  __shared__ int64_t s_hist[6 * kCsSharedRankMaxK];
  if (use_shared) {
    const int tot = 6 * K;
    for (int idx = static_cast<int>(threadIdx.x); idx < tot; idx += kCsBlockSize) {
      s_hist[idx] = 0;
    }
    __syncthreads();
  }

  int64_t* h_dqg = use_shared ? s_hist : out_hist;
  int64_t* h_dqh = h_dqg + K;
  int64_t* h_dcnt = h_dqh + K;
  int64_t* h_aqg = h_dcnt + K;
  int64_t* h_aqh = h_aqg + K;
  int64_t* h_acnt = h_aqh + K;

  const int32_t stride = static_cast<int32_t>(gridDim.x) * kCsBlockSize;
  for (int32_t i = static_cast<int32_t>(blockIdx.x) * kCsBlockSize + static_cast<int32_t>(threadIdx.x);
       i < count;
       i += stride) {
    const int32_t r = __ldg(node_rows + i);
    const int64_t beg = __ldg(offsets + r);
    const int64_t end = __ldg(offsets + r + 1);
    if (beg >= end) continue;
    int32_t r_min = K;
    int32_t r_max = -1;
    for (int64_t p = beg; p < end; ++p) {
      const int32_t rk = __ldg(rank_desc + __ldg(tokens + p));
      if (rk < K) {
        if (rk < r_min) r_min = rk;
        if (rk > r_max) r_max = rk;
      }
    }
    if (r_min < K) {
      const int64_t g_r = __ldg(qg + r);
      const int64_t h_r = __ldg(qh + r);
      const int64_t c_r = static_cast<int64_t>(__ldg(row_mult + r));
      CsAtomicAddI64(h_dqg + r_min, g_r);
      CsAtomicAddI64(h_dqh + r_min, h_r);
      CsAtomicAddI64(h_dcnt + r_min, c_r);
      const int32_t r_asc = (K - 1) - r_max;
      CsAtomicAddI64(h_aqg + r_asc, g_r);
      CsAtomicAddI64(h_aqh + r_asc, h_r);
      CsAtomicAddI64(h_acnt + r_asc, c_r);
    }
  }

  if (use_shared) {
    __syncthreads();
    const int tot = 6 * K;
    for (int idx = static_cast<int>(threadIdx.x); idx < tot; idx += kCsBlockSize) {
      if (s_hist[idx] != 0) {
        CsAtomicAddI64(out_hist + idx, s_hist[idx]);
      }
    }
  }
}

// Evaluate winning split mask on node rows and compute deterministic child stats + block counts.
template <bool IS_CATSET>
__global__ void CatSetPartitionEvalKernel(
    const int32_t* __restrict__ node_rows,
    const int32_t count,
    const uint8_t* __restrict__ num_col_bins,
    const int32_t num_nbins,
    const int32_t num_bin_thr,
    const uint8_t default_left,
    const int64_t* __restrict__ set_offsets,
    const int32_t* __restrict__ set_tokens,
    const uint64_t* __restrict__ mask_words,
    const int32_t mask_word_count,
    const int64_t* __restrict__ qg,
    const int64_t* __restrict__ qh,
    const int32_t* __restrict__ row_mult,
    uint8_t* __restrict__ go_left,
    int32_t* __restrict__ block_lcnt,
    int32_t* __restrict__ block_rcnt,
    int64_t* __restrict__ child_stats) {
  __shared__ int32_t s_lu[kCsBlockSize];
  __shared__ int32_t s_ru[kCsBlockSize];
  __shared__ int64_t s_lqg[kCsBlockSize];
  __shared__ int64_t s_lqh[kCsBlockSize];
  __shared__ int64_t s_lcnt[kCsBlockSize];
  __shared__ int64_t s_rqg[kCsBlockSize];
  __shared__ int64_t s_rqh[kCsBlockSize];
  __shared__ int64_t s_rcnt[kCsBlockSize];

  const int32_t i = static_cast<int32_t>(blockIdx.x) * kCsBlockSize + static_cast<int32_t>(threadIdx.x);
  int32_t lu = 0, ru = 0;
  int64_t lqg = 0, lqh = 0, lc = 0, rqg = 0, rqh = 0, rc = 0;
  if (i < count) {
    const int32_t r = __ldg(node_rows + i);
    bool is_left = true;
    if (IS_CATSET) {
      const int64_t beg = __ldg(set_offsets + r);
      const int64_t end = __ldg(set_offsets + r + 1);
      const int64_t max_tok = static_cast<int64_t>(mask_word_count) * 64LL;
      bool intersects = false;
      for (int64_t p = beg; p < end; ++p) {
        const int32_t tok = __ldg(set_tokens + p);
        if (tok >= 0 && static_cast<int64_t>(tok) < max_tok) {
          if (((__ldg(mask_words + (tok >> 6)) >> (tok & 63)) & 1ULL) != 0ULL) {
            intersects = true;
            break;
          }
        }
      }
      is_left = !intersects;
    } else {
      const uint8_t b = __ldg(num_col_bins + r);
      is_left = (b == static_cast<uint8_t>(num_nbins))
                    ? (default_left != 0u)
                    : (static_cast<int32_t>(b) <= num_bin_thr);
    }
    go_left[i] = is_left ? 1u : 0u;
    const int64_t g_r = __ldg(qg + r);
    const int64_t h_r = __ldg(qh + r);
    const int64_t c_r = static_cast<int64_t>(__ldg(row_mult + r));
    if (is_left) {
      lu = 1;
      lqg = g_r;
      lqh = h_r;
      lc = c_r;
    } else {
      ru = 1;
      rqg = g_r;
      rqh = h_r;
      rc = c_r;
    }
  }
  const int tid = static_cast<int>(threadIdx.x);
  s_lu[tid] = lu;
  s_ru[tid] = ru;
  s_lqg[tid] = lqg;
  s_lqh[tid] = lqh;
  s_lcnt[tid] = lc;
  s_rqg[tid] = rqg;
  s_rqh[tid] = rqh;
  s_rcnt[tid] = rc;
  __syncthreads();

  for (int off = kCsBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      s_lu[tid] += s_lu[tid + off];
      s_ru[tid] += s_ru[tid + off];
      s_lqg[tid] += s_lqg[tid + off];
      s_lqh[tid] += s_lqh[tid + off];
      s_lcnt[tid] += s_lcnt[tid + off];
      s_rqg[tid] += s_rqg[tid + off];
      s_rqh[tid] += s_rqh[tid + off];
      s_rcnt[tid] += s_rcnt[tid + off];
    }
    __syncthreads();
  }
  if (tid == 0) {
    block_lcnt[blockIdx.x] = s_lu[0];
    block_rcnt[blockIdx.x] = s_ru[0];
    CsAtomicAddI64(child_stats + 0, s_lqg[0]);
    CsAtomicAddI64(child_stats + 1, s_lqh[0]);
    CsAtomicAddI64(child_stats + 2, s_lcnt[0]);
    CsAtomicAddI64(child_stats + 3, s_rqg[0]);
    CsAtomicAddI64(child_stats + 4, s_rqh[0]);
    CsAtomicAddI64(child_stats + 5, s_rcnt[0]);
  }
}

__global__ void CatSetScatterKernel(
    const int32_t* __restrict__ in_rows,
    const int32_t count,
    const uint8_t* __restrict__ go_left,
    const int32_t* __restrict__ block_loff,
    const int32_t* __restrict__ block_roff,
    const int32_t total_left,
    int32_t* __restrict__ out_rows) {
  __shared__ int32_t s_ls[kCsBlockSize];
  __shared__ int32_t s_rs[kCsBlockSize];
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t i = static_cast<int32_t>(blockIdx.x) * kCsBlockSize + tid;
  const bool valid = (i < count);
  const bool is_left = valid && (go_left[i] != 0u);
  s_ls[tid] = is_left ? 1 : 0;
  s_rs[tid] = (valid && !is_left) ? 1 : 0;
  __syncthreads();
  for (int off = 1; off < kCsBlockSize; off <<= 1) {
    const int32_t lv = (tid >= off) ? s_ls[tid - off] : 0;
    const int32_t rv = (tid >= off) ? s_rs[tid - off] : 0;
    __syncthreads();
    s_ls[tid] += lv;
    s_rs[tid] += rv;
    __syncthreads();
  }
  if (valid) {
    const int32_t r = in_rows[i];
    if (is_left) {
      out_rows[block_loff[blockIdx.x] + s_ls[tid] - 1] = r;
    } else {
      out_rows[total_left + block_roff[blockIdx.x] + s_rs[tid] - 1] = r;
    }
  }
}

__global__ void CatSetCopySliceKernel(
    const int32_t* __restrict__ src,
    int32_t* __restrict__ dst,
    const int32_t count) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * kCsBlockSize + static_cast<int32_t>(threadIdx.x);
  if (i < count) dst[i] = src[i];
}

// Device mirror of CatSetNode for flat GPU inference across an entire forest.
struct DeviceCatSetNode {
  int32_t left_child;
  int32_t right_child;
  int32_t feature_idx;
  int32_t mask_word_offset;
  int32_t mask_word_count;
  uint8_t split_type;
  uint8_t default_left;
  uint16_t pad;
  double threshold;
  double value;
};

struct DeviceSetColPtr {
  const int64_t* offsets;
  const int32_t* tokens;
};

__device__ __forceinline__ double DeviceTraverseTree(
    const DeviceCatSetNode* __restrict__ nodes,
    const int32_t num_nodes,
    const uint64_t* __restrict__ mask_words,
    const float* __restrict__ num_row,
    const int32_t num_num,
    const DeviceSetColPtr* __restrict__ set_cols,
    const int64_t row_idx) {
  int32_t cur = 0;
  while (cur >= 0 && cur < num_nodes) {
    const DeviceCatSetNode node = nodes[cur];
    if (node.split_type == 0u || node.left_child < 0) {
      return node.value;
    }
    bool go_left = true;
    if (node.split_type == 1u) {
      const float v = (node.feature_idx >= 0 && node.feature_idx < num_num)
                          ? __ldg(num_row + node.feature_idx)
                          : nanf("");
      if (isnan(v)) {
        go_left = (node.default_left != 0u);
      } else {
        go_left = (static_cast<double>(v) <= node.threshold);
      }
    } else {
      const DeviceSetColPtr col = set_cols[node.feature_idx];
      const int64_t beg = __ldg(col.offsets + row_idx);
      const int64_t end = __ldg(col.offsets + row_idx + 1);
      const uint64_t* words = mask_words + node.mask_word_offset;
      const int64_t max_tok = static_cast<int64_t>(node.mask_word_count) * 64LL;
      bool intersects = false;
      for (int64_t p = beg; p < end; ++p) {
        const int32_t tok = __ldg(col.tokens + p);
        if (tok >= 0 && static_cast<int64_t>(tok) < max_tok) {
          if (((__ldg(words + (tok >> 6)) >> (tok & 63)) & 1ULL) != 0ULL) {
            intersects = true;
            break;
          }
        }
      }
      go_left = !intersects;
    }
    cur = go_left ? node.left_child : node.right_child;
  }
  return 0.0;
}

__global__ void CatSetPredictForestKernel(
    const int64_t nrow,
    const int32_t num_num,
    const int32_t n_out,
    const int32_t num_trees,
    const float* __restrict__ num_data,
    const DeviceSetColPtr* __restrict__ set_cols,
    const double* __restrict__ base_scores,
    const DeviceCatSetNode* __restrict__ all_nodes,
    const uint64_t* __restrict__ all_masks,
    const int32_t* __restrict__ tree_node_off,
    const int32_t* __restrict__ tree_node_cnt,
    const int32_t* __restrict__ tree_mask_off,
    const int32_t* __restrict__ tree_class_idx,
    double* __restrict__ out_preds) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kCsBlockSize + static_cast<int64_t>(threadIdx.x);
  if (row >= nrow) return;
  double* dst = out_preds + static_cast<size_t>(row) * static_cast<size_t>(n_out);
  for (int32_t k = 0; k < n_out; ++k) dst[k] = base_scores[k];
  const float* num_row = (num_num > 0)
                             ? (num_data + static_cast<size_t>(row) * static_cast<size_t>(num_num))
                             : nullptr;
  for (int32_t t = 0; t < num_trees; ++t) {
    const double val = DeviceTraverseTree(
        all_nodes + tree_node_off[t], tree_node_cnt[t], all_masks + tree_mask_off[t],
        num_row, num_num, set_cols, row);
    dst[tree_class_idx[t]] += val;
  }
}

__global__ void CatSetAddSingleTreePredKernel(
    const int64_t nrow,
    const int32_t num_num,
    const int32_t n_out,
    const int32_t cls,
    const float* __restrict__ num_data,
    const DeviceSetColPtr* __restrict__ set_cols,
    const DeviceCatSetNode* __restrict__ tree_nodes,
    const int32_t num_nodes,
    const uint64_t* __restrict__ tree_masks,
    double* __restrict__ raw_preds) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kCsBlockSize + static_cast<int64_t>(threadIdx.x);
  if (row >= nrow) return;
  const float* num_row = (num_num > 0)
                             ? (num_data + static_cast<size_t>(row) * static_cast<size_t>(num_num))
                             : nullptr;
  const double delta = DeviceTraverseTree(tree_nodes, num_nodes, tree_masks, num_row, num_num, set_cols, row);
  raw_preds[static_cast<size_t>(row) * static_cast<size_t>(n_out) + static_cast<size_t>(cls)] += delta;
}

inline DeviceCatSetNode ToDeviceNode(const CatSetNode& node) {
  DeviceCatSetNode dn{};
  dn.left_child = node.left_child;
  dn.right_child = node.right_child;
  dn.feature_idx = node.feature_idx;
  dn.mask_word_offset = node.mask_word_offset;
  dn.mask_word_count = node.mask_word_count;
  dn.split_type = node.split_type;
  dn.default_left = node.default_left;
  dn.pad = 0;
  dn.threshold = node.threshold;
  dn.value = node.value;
  return dn;
}

}  // namespace

void FitCatSetForestCUDA(const float* num_data_row_major,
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
  SetCUDADevice(cfg.gpu_device_id, __FILE__, __LINE__);
  CudaPredictorLoadedTracker::Instance().MarkLoadedIfTegra(cfg.gpu_device_id);
  cudaStream_t stream = nullptr;
  CUDASUCCESS_OR_FATAL(cudaStreamCreate(&stream));
  struct StreamGuard {
    cudaStream_t s;
    ~StreamGuard() {
      if (s != nullptr) cudaStreamDestroy(s);
    }
  } stream_guard{stream};

  const int32_t num_set = static_cast<int32_t>(vocab_sizes.size());
  const int32_t n_out = (cfg.objective == static_cast<int32_t>(CatSetObjective::kMulticlass))
                            ? cfg.num_class
                            : 1;
  int32_t max_vocab = 1;
  size_t sum_vocab = 0;
  for (int32_t v : vocab_sizes) {
    if (v > max_vocab) max_vocab = v;
    sum_vocab += static_cast<size_t>(v);
  }
  const size_t safe_sum_vocab = std::max<size_t>(1, sum_vocab);

  // Upload numerical raw + binned columns once.
  CUDAVector<uint8_t> d_num_bins;
  CUDAVector<float> d_num_raw;
  CUDAVector<int32_t> d_num_bins_per_col;
  if (num_num > 0) {
    d_num_bins.Resize(num_binned_col_major.size());
    CopyFromHostToCUDADeviceAsync<uint8_t>(
        d_num_bins.RawData(), num_binned_col_major.data(), num_binned_col_major.size(), stream, __FILE__, __LINE__);
    const size_t raw_sz = static_cast<size_t>(nrow) * static_cast<size_t>(num_num);
    d_num_raw.Resize(raw_sz);
    CopyFromHostToCUDADeviceAsync<float>(
        d_num_raw.RawData(), num_data_row_major, raw_sz, stream, __FILE__, __LINE__);
    d_num_bins_per_col.Resize(num_bins_per_col.size());
    CopyFromHostToCUDADeviceAsync<int32_t>(
        d_num_bins_per_col.RawData(), num_bins_per_col.data(), num_bins_per_col.size(), stream, __FILE__, __LINE__);
  }

  // Upload deduplicated CSR categorical-set columns once.
  std::vector<CUDAVector<int64_t>> d_set_offsets(static_cast<size_t>(num_set));
  std::vector<CUDAVector<int32_t>> d_set_tokens(static_cast<size_t>(num_set));
  std::vector<DeviceSetColPtr> h_set_ptrs(static_cast<size_t>(num_set));
  for (int32_t sf = 0; sf < num_set; ++sf) {
    const auto& offs = dedup_offsets[static_cast<size_t>(sf)];
    const auto& toks = dedup_tokens[static_cast<size_t>(sf)];
    d_set_offsets[static_cast<size_t>(sf)].Resize(offs.size());
    CopyFromHostToCUDADeviceAsync<int64_t>(
        d_set_offsets[static_cast<size_t>(sf)].RawData(), offs.data(), offs.size(), stream, __FILE__, __LINE__);
    if (!toks.empty()) {
      d_set_tokens[static_cast<size_t>(sf)].Resize(toks.size());
      CopyFromHostToCUDADeviceAsync<int32_t>(
          d_set_tokens[static_cast<size_t>(sf)].RawData(), toks.data(), toks.size(), stream, __FILE__, __LINE__);
    }
    h_set_ptrs[static_cast<size_t>(sf)] = DeviceSetColPtr{
        d_set_offsets[static_cast<size_t>(sf)].RawDataReadOnly(),
        toks.empty() ? nullptr : d_set_tokens[static_cast<size_t>(sf)].RawDataReadOnly()};
  }
  CUDAVector<DeviceSetColPtr> d_set_ptrs;
  if (num_set > 0) {
    d_set_ptrs.Resize(h_set_ptrs.size());
    CopyFromHostToCUDADeviceAsync<DeviceSetColPtr>(
        d_set_ptrs.RawData(), h_set_ptrs.data(), h_set_ptrs.size(), stream, __FILE__, __LINE__);
  }

  // Working device buffers.
  const size_t n_u = static_cast<size_t>(nrow);
  const int32_t max_blocks = std::max<int32_t>(1, static_cast<int32_t>((nrow + kCsBlockSize - 1) / kCsBlockSize));
  CUDAVector<int32_t> d_row_indices(n_u);
  CUDAVector<int32_t> d_row_indices_tmp(n_u);
  CUDAVector<uint8_t> d_go_left(n_u);
  CUDAVector<int32_t> d_block_lcnt(static_cast<size_t>(max_blocks));
  CUDAVector<int32_t> d_block_rcnt(static_cast<size_t>(max_blocks));
  CUDAVector<int64_t> d_child_stats(6);
  CUDAVector<int64_t> d_qg(n_u);
  CUDAVector<int64_t> d_qh(n_u);
  CUDAVector<int32_t> d_row_mult(n_u);

  // Batched 2-child scratch buffers (numerical split scoring, token ranking, and rank-histogram
  // split evaluation all run on GPU; only tiny winning split summaries cross PCIe).
  constexpr size_t kMaxBatchNodes = 2;
  const size_t safe_num_num = static_cast<size_t>(std::max<int32_t>(1, num_num));
  const size_t safe_num_set = static_cast<size_t>(std::max<int32_t>(1, num_set));
  CUDAVector<int32_t> d_active_num(safe_num_num);
  const size_t num_hist_per_node = safe_num_num * static_cast<size_t>(kCsNumHistStride);
  CUDAVector<int64_t> d_num_hist_qg(kMaxBatchNodes * num_hist_per_node);
  CUDAVector<int64_t> d_num_hist_qh(kMaxBatchNodes * num_hist_per_node);
  CUDAVector<int64_t> d_num_hist_cnt(kMaxBatchNodes * num_hist_per_node);
  CUDAVector<DeviceNumSplit> d_num_splits(kMaxBatchNodes * safe_num_num);
  CUDAVector<DeviceNumSplit> d_best_num_splits(kMaxBatchNodes);

  CUDAVector<int64_t> d_tok_batch(kMaxBatchNodes * 3 * safe_sum_vocab);
  CUDAVector<int32_t> d_ordered_desc_batch(kMaxBatchNodes * safe_sum_vocab);
  CUDAVector<int32_t> d_rank_desc_batch(kMaxBatchNodes * safe_sum_vocab);
  CUDAVector<int64_t> d_rank_hist_batch(kMaxBatchNodes * 6 * safe_sum_vocab);
  CUDAVector<int32_t> d_job_K(kMaxBatchNodes * safe_num_set);
  CUDAVector<int32_t> d_qual_K(kMaxBatchNodes * safe_num_set);
  CUDAVector<DeviceSetSplit> d_set_splits(kMaxBatchNodes * safe_num_set);
  CUDAVector<uint64_t> d_split_mask(static_cast<size_t>((max_vocab + 63) / 64));

  // Pre-size CUB temporary storage once for max_vocab (large-vocab ranking arrays alias the
  // inactive d_rank_hist_batch buffer to avoid extra per-vocab device memory allocations).
  CUDAVector<uint8_t> d_cub_temp;
  if (max_vocab > kCsBlockRankMaxV) {
    size_t sel_bytes = 0;
    size_t sort_bytes = 0;
    CUDASUCCESS_OR_FATAL(cub::DeviceSelect::Flagged(
        nullptr, sel_bytes, static_cast<const int32_t*>(nullptr), static_cast<const uint8_t*>(nullptr),
        static_cast<int32_t*>(nullptr), d_job_K.RawData(), max_vocab, stream));
    CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
        nullptr, sort_bytes, static_cast<const uint64_t*>(nullptr), static_cast<uint64_t*>(nullptr),
        static_cast<const int32_t*>(nullptr), static_cast<int32_t*>(nullptr), max_vocab, 0, 64, stream));
    d_cub_temp.ResizeDiscard(std::max<size_t>(1, std::max(sel_bytes, sort_bytes)));
  }

  std::vector<double> raw_preds;
  ComputeBaseScoresAndInitPreds(label, weights, nrow, cfg, &model->base_scores, &raw_preds);
  CUDAVector<double> d_raw_preds;
  CUDAVector<DeviceCatSetNode> d_tree_nodes;
  CUDAVector<uint64_t> d_tree_masks;
  if (cfg.boosting_type == static_cast<int32_t>(CatSetBoostingType::kGBDT)) {
    d_raw_preds.Resize(raw_preds.size());
    CopyFromHostToCUDADeviceAsync<double>(
        d_raw_preds.RawData(), raw_preds.data(), raw_preds.size(), stream, __FILE__, __LINE__);
  }

  // Host scratch buffers (no histogram or full token-stats D2H buffers needed).
  std::vector<double> eff_grad(n_u);
  std::vector<double> eff_hess(n_u);
  GradHessQuant qgh;
  std::vector<int32_t> active_rows;
  std::vector<int32_t> row_mult;
  std::vector<int32_t> active_num;
  std::vector<int32_t> active_set;
  std::vector<DeviceNumSplit> h_best_num(kMaxBatchNodes);
  std::vector<DeviceSetSplit> h_set_splits(kMaxBatchNodes * safe_num_set);
  std::vector<int32_t> h_qual_K(kMaxBatchNodes * safe_num_set);
  std::vector<int32_t> h_large_K(kMaxBatchNodes * safe_num_set);
  std::vector<int32_t> h_bl(static_cast<size_t>(max_blocks));
  std::vector<int32_t> h_br(static_cast<size_t>(max_blocks));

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
    SplitCandidate best_split;
  };

  for (int32_t round = 0; round < cfg.num_trees; ++round) {
    if (round > 0 && cfg.boosting_type == static_cast<int32_t>(CatSetBoostingType::kGBDT)) {
      CopyFromCUDADeviceToHostAsync<double>(
          raw_preds.data(), d_raw_preds.RawDataReadOnly(), raw_preds.size(), stream, __FILE__, __LINE__);
      SynchronizeCUDAStream(stream, __FILE__, __LINE__);
    }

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

      CopyFromHostToCUDADeviceAsync<int64_t>(d_qg.RawData(), qgh.qg.data(), n_u, stream, __FILE__, __LINE__);
      CopyFromHostToCUDADeviceAsync<int64_t>(d_qh.RawData(), qgh.qh.data(), n_u, stream, __FILE__, __LINE__);
      CopyFromHostToCUDADeviceAsync<int32_t>(d_row_mult.RawData(), row_mult.data(), n_u, stream, __FILE__, __LINE__);
      CopyFromHostToCUDADeviceAsync<int32_t>(
          d_row_indices.RawData(), active_rows.data(), active_rows.size(), stream, __FILE__, __LINE__);
      if (!active_num.empty()) {
        CopyFromHostToCUDADeviceAsync<int32_t>(
            d_active_num.RawData(), active_num.data(), active_num.size(), stream, __FILE__, __LINE__);
      }

      int64_t root_qg = 0, root_qh = 0, root_cnt = 0;
      for (int32_t r : active_rows) {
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
      root_st.count = static_cast<int32_t>(active_rows.size());
      root_st.eff_count = root_cnt;
      root_st.depth = 0;
      root_st.sum_g = root_g;
      root_st.sum_h = root_h;
      root_st.gain = LeafGain(root_g, root_h, cfg.lambda_l1, cfg.lambda_l2);
      open_leaves.push_back(std::move(root_st));

      // Batched multi-node evaluation: numerical histograms, numerical split scoring,
      // categorical-set token stats, candidate token ranking, min/max-rank histograms, and
      // prefix split evaluation all run on GPU (1 sync total for V <= 1024).
      auto eval_nodes_gpu = [&](std::vector<NodeState*> batch) {
        std::vector<NodeState*> elig;
        elig.reserve(batch.size());
        for (NodeState* ns : batch) {
          ns->best_split = SplitCandidate{};
          if (ns->depth < cfg.max_depth &&
              ns->eff_count >= 2 * static_cast<int64_t>(cfg.min_samples_leaf) &&
              ns->count > 1) {
            elig.push_back(ns);
          }
        }
        if (elig.empty()) return;

        const size_t B = elig.size();
        const size_t n_act_num = active_num.size();
        const size_t num_stride_node = n_act_num * static_cast<size_t>(kCsNumHistStride);
        const size_t total_num_bins = B * num_stride_node;
        const bool sample_items = (cfg.item_sampling_ratio < 1.0 - 1e-12);

        DeviceNodeEvalBatch node_batch{};
        for (size_t b = 0; b < B; ++b) {
          node_batch.nodes[b] = DeviceNodeEvalInfo{
              elig[b]->sum_g, elig[b]->sum_h, elig[b]->gain, elig[b]->eff_count};
        }

        // Compute per-(node, set_col) offsets inside the contiguous GPU buffers.
        struct SetJob {
          size_t b_idx;
          int32_t sf;
          int32_t V;
          size_t tok_off;
          size_t rank_off;
          size_t hist_off;
          size_t large_off;
          int64_t min_cnt;
          uint64_t tok_seed;
        };
        std::vector<SetJob> set_jobs;
        set_jobs.reserve(B * active_set.size());
        size_t cur_tok_off = 0;
        size_t cur_rank_off = 0;
        size_t cur_hist_off = 0;
        size_t total_large_V = 0;
        int32_t max_large_V = 0;
        for (size_t b = 0; b < B; ++b) {
          NodeState* ns = elig[b];
          const int64_t min_cnt = std::max<int64_t>(
              static_cast<int64_t>(cfg.min_token_count),
              static_cast<int64_t>(std::ceil(cfg.min_item_frequency * static_cast<double>(ns->eff_count))));
          for (int32_t sf : active_set) {
            const auto& col_ptr = h_set_ptrs[static_cast<size_t>(sf)];
            if (col_ptr.tokens == nullptr) continue;
            const int32_t V = vocab_sizes[static_cast<size_t>(sf)];
            size_t loff = 0;
            if (V > kCsBlockRankMaxV) {
              loff = total_large_V;
              total_large_V += static_cast<size_t>(V);
              if (V > max_large_V) max_large_V = V;
            }
            const uint64_t tok_seed = tree_seed ^ (static_cast<uint64_t>(ns->node_id) << 20) ^
                                      static_cast<uint64_t>(sf * 1315423911U);
            set_jobs.push_back(SetJob{b, sf, V, cur_tok_off, cur_rank_off, cur_hist_off, loff, min_cnt, tok_seed});
            cur_tok_off += static_cast<size_t>(3) * static_cast<size_t>(V);
            cur_rank_off += static_cast<size_t>(V);
            cur_hist_off += static_cast<size_t>(6) * static_cast<size_t>(V);
          }
        }

        // 1. Numerical histograms + GPU split evaluation + per-node best reduction.
        if (total_num_bins > 0) {
          CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_num_hist_qg.RawData(), 0, total_num_bins * sizeof(int64_t), stream));
          CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_num_hist_qh.RawData(), 0, total_num_bins * sizeof(int64_t), stream));
          CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_num_hist_cnt.RawData(), 0, total_num_bins * sizeof(int64_t), stream));
          for (size_t b = 0; b < B; ++b) {
            NodeState* ns = elig[b];
            const int32_t n_blk = std::min<int32_t>(
                64, std::max<int32_t>(1, (ns->count + kCsBlockSize - 1) / kCsBlockSize));
            const unsigned grid_y = static_cast<unsigned>(std::min<size_t>(n_act_num, 65535));
            const dim3 grid(static_cast<unsigned>(n_blk), grid_y);
            const size_t off = b * num_stride_node;
            CatSetNumHistKernel<<<grid, kCsBlockSize, 0, stream>>>(
                d_row_indices.RawDataReadOnly() + ns->begin, ns->count, nrow,
                static_cast<int32_t>(n_act_num),
                d_num_bins.RawDataReadOnly(), d_active_num.RawDataReadOnly(),
                d_qg.RawDataReadOnly(), d_qh.RawDataReadOnly(), d_row_mult.RawDataReadOnly(),
                d_num_hist_qg.RawData() + off, d_num_hist_qh.RawData() + off, d_num_hist_cnt.RawData() + off);
          }
          const dim3 eval_grid(static_cast<unsigned>((n_act_num + 63) / 64), static_cast<unsigned>(B));
          CatSetEvalNumHistKernel<<<eval_grid, 64, 0, stream>>>(
              static_cast<int32_t>(B), static_cast<int32_t>(n_act_num),
              d_active_num.RawDataReadOnly(), d_num_bins_per_col.RawDataReadOnly(),
              d_num_hist_qg.RawDataReadOnly(), d_num_hist_qh.RawDataReadOnly(), d_num_hist_cnt.RawDataReadOnly(),
              qgh.inv_scale_g, qgh.inv_scale_h, node_batch,
              cfg.min_samples_leaf, cfg.min_sum_hessian_leaf,
              cfg.lambda_l1, cfg.lambda_l2, cfg.min_gain_to_split,
              d_num_splits.RawData());
          CatSetReduceBestNumSplitKernel<<<static_cast<unsigned>(B), 128, 0, stream>>>(
              static_cast<int32_t>(n_act_num), d_num_splits.RawDataReadOnly(), d_best_num_splits.RawData());
          CUDASUCCESS_OR_FATAL(cudaGetLastError());
          CopyFromCUDADeviceToHostAsync<DeviceNumSplit>(
              h_best_num.data(), d_best_num_splits.RawDataReadOnly(), B, stream, __FILE__, __LINE__);
        }

        // 2. Categorical-set token stats + GPU candidate ranking + GPU rank histograms + GPU prefix scoring.
        if (cur_tok_off > 0) {
          CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_tok_batch.RawData(), 0, cur_tok_off * sizeof(int64_t), stream));
          for (size_t j = 0; j < set_jobs.size(); ++j) {
            const auto& jb = set_jobs[j];
            NodeState* ns = elig[jb.b_idx];
            const auto& col_ptr = h_set_ptrs[static_cast<size_t>(jb.sf)];
            const int32_t n_blk = std::min<int32_t>(
                128, std::max<int32_t>(1, (ns->count + kCsBlockSize - 1) / kCsBlockSize));
            if (jb.V <= kCsSharedRankMaxK) {
              CatSetTokenStatsKernel<true><<<n_blk, kCsBlockSize, 0, stream>>>(
                  d_row_indices.RawDataReadOnly() + ns->begin, ns->count, jb.V,
                  col_ptr.offsets, col_ptr.tokens,
                  d_qg.RawDataReadOnly(), d_qh.RawDataReadOnly(), d_row_mult.RawDataReadOnly(),
                  d_tok_batch.RawData() + jb.tok_off);
            } else {
              CatSetTokenStatsKernel<false><<<n_blk, kCsBlockSize, 0, stream>>>(
                  d_row_indices.RawDataReadOnly() + ns->begin, ns->count, jb.V,
                  col_ptr.offsets, col_ptr.tokens,
                  d_qg.RawDataReadOnly(), d_qh.RawDataReadOnly(), d_row_mult.RawDataReadOnly(),
                  d_tok_batch.RawData() + jb.tok_off);
            }
          }

          // Rank small/medium-vocab jobs (V <= 1024) purely on GPU in one block per job.
          for (size_t j = 0; j < set_jobs.size(); ++j) {
            const auto& jb = set_jobs[j];
            if (jb.V <= kCsBlockRankMaxV) {
              CatSetRankTokensSmallKernel<<<1, kCsBlockRankThreads, 0, stream>>>(
                  jb.V, d_tok_batch.RawDataReadOnly() + jb.tok_off,
                  qgh.inv_scale_g, qgh.inv_scale_h, jb.min_cnt, cfg.lambda_l2,
                  sample_items ? 1 : 0, cfg.item_sampling_ratio, jb.tok_seed,
                  d_job_K.RawData() + j,
                  d_ordered_desc_batch.RawData() + jb.rank_off,
                  d_rank_desc_batch.RawData() + jb.rank_off);
            }
          }

          // Rank large-vocab jobs (V > 1024) on GPU via CUB, aliasing the inactive
          // d_rank_hist_batch buffer (48 B/tok >= 25 B/tok needed) and batching all count readbacks.
          if (total_large_V > 0) {
            auto align16 = [](size_t off) -> size_t { return (off + 15u) & ~size_t(15u); };
            uint8_t* raw_scratch = reinterpret_cast<uint8_t*>(d_rank_hist_batch.RawData());
            size_t off_bytes = 0;
            uint64_t* s_keys_sel = reinterpret_cast<uint64_t*>(raw_scratch + off_bytes);
            off_bytes = align16(off_bytes + static_cast<size_t>(max_large_V) * sizeof(uint64_t));
            uint64_t* s_keys_sorted = reinterpret_cast<uint64_t*>(raw_scratch + off_bytes);
            off_bytes = align16(off_bytes + static_cast<size_t>(max_large_V) * sizeof(uint64_t));
            int32_t* s_ids_sel_all = reinterpret_cast<int32_t*>(raw_scratch + off_bytes);
            off_bytes = align16(off_bytes + total_large_V * sizeof(int32_t));
            int32_t* s_ids_all = reinterpret_cast<int32_t*>(raw_scratch + off_bytes);
            off_bytes = align16(off_bytes + static_cast<size_t>(max_large_V) * sizeof(int32_t));
            uint8_t* s_flags = raw_scratch + off_bytes;
            off_bytes = align16(off_bytes + static_cast<size_t>(max_large_V) * sizeof(uint8_t));
            CHECK_LE(off_bytes, d_rank_hist_batch.Size() * sizeof(int64_t));

            auto ensure_cub_temp = [&](size_t bytes) {
              const size_t need = std::max<size_t>(1, bytes);
              if (d_cub_temp.Size() < need) {
                d_cub_temp.ResizeDiscard(need);
              }
            };

            // Pass 1 (batched, no sync per job): parallel frequency-threshold filter + CUB Flagged.
            int32_t* d_pass1_K = sample_items ? d_qual_K.RawData() : d_job_K.RawData();
            for (size_t j = 0; j < set_jobs.size(); ++j) {
              const auto& jb = set_jobs[j];
              if (jb.V <= kCsBlockRankMaxV) continue;
              const int32_t v_blk = std::min<int32_t>(256, (jb.V + kCsBlockSize - 1) / kCsBlockSize);
              CatSetFlagMinCntKernel<<<v_blk, kCsBlockSize, 0, stream>>>(
                  jb.V, d_tok_batch.RawDataReadOnly() + jb.tok_off + static_cast<size_t>(2) * jb.V,
                  jb.min_cnt, s_flags, s_ids_all);
              size_t temp_bytes = 0;
              CUDASUCCESS_OR_FATAL(cub::DeviceSelect::Flagged(
                  nullptr, temp_bytes, s_ids_all, s_flags,
                  s_ids_sel_all + jb.large_off, d_pass1_K + j, jb.V, stream));
              ensure_cub_temp(temp_bytes);
              CUDASUCCESS_OR_FATAL(cub::DeviceSelect::Flagged(
                  d_cub_temp.RawData(), temp_bytes, s_ids_all, s_flags,
                  s_ids_sel_all + jb.large_off, d_pass1_K + j, jb.V, stream));
            }
            CopyFromCUDADeviceToHostAsync<int32_t>(
                h_qual_K.data(), d_pass1_K, set_jobs.size(), stream, __FILE__, __LINE__);
            SynchronizeCUDAStream(stream, __FILE__, __LINE__);

            // Optional item_sampling_ratio < 1.0: run Mix64 ONLY over qual_K qualified tokens, batched.
            if (sample_items) {
              for (size_t j = 0; j < set_jobs.size(); ++j) {
                const auto& jb = set_jobs[j];
                if (jb.V <= kCsBlockRankMaxV) continue;
                const int32_t qual_K = h_qual_K[j];
                if (qual_K <= 0) {
                  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_job_K.RawData() + j, 0, sizeof(int32_t), stream));
                  continue;
                }
                CatSetSampleQualFlagsKernel<<<1, 1, 0, stream>>>(
                    qual_K, cfg.item_sampling_ratio, jb.tok_seed, s_flags);
                size_t temp_bytes = 0;
                CUDASUCCESS_OR_FATAL(cub::DeviceSelect::Flagged(
                    nullptr, temp_bytes, s_ids_sel_all + jb.large_off, s_flags,
                    d_rank_desc_batch.RawData() + jb.rank_off, d_job_K.RawData() + j, qual_K, stream));
                ensure_cub_temp(temp_bytes);
                CUDASUCCESS_OR_FATAL(cub::DeviceSelect::Flagged(
                    d_cub_temp.RawData(), temp_bytes, s_ids_sel_all + jb.large_off, s_flags,
                    d_rank_desc_batch.RawData() + jb.rank_off, d_job_K.RawData() + j, qual_K, stream));
              }
              CopyFromCUDADeviceToHostAsync<int32_t>(
                  h_large_K.data(), d_job_K.RawDataReadOnly(), set_jobs.size(), stream, __FILE__, __LINE__);
              SynchronizeCUDAStream(stream, __FILE__, __LINE__);
            }

            // Pass 2 (batched, zero syncs): score ONLY K surviving tokens, stable radix sort, scatter ranks.
            for (size_t j = 0; j < set_jobs.size(); ++j) {
              const auto& jb = set_jobs[j];
              if (jb.V <= kCsBlockRankMaxV) continue;
              const int32_t K = sample_items ? h_large_K[j] : h_qual_K[j];
              const int32_t* d_cand_ids =
                  sample_items ? (d_rank_desc_batch.RawDataReadOnly() + jb.rank_off) : (s_ids_sel_all + jb.large_off);
              if (K > 0) {
                const int32_t k_blk = (K + kCsBlockSize - 1) / kCsBlockSize;
                CatSetComputeSelectedScoresKernel<<<k_blk, kCsBlockSize, 0, stream>>>(
                    K, jb.V, d_cand_ids, d_tok_batch.RawDataReadOnly() + jb.tok_off,
                    qgh.inv_scale_g, qgh.inv_scale_h, cfg.lambda_l2, s_keys_sel);
                size_t temp_bytes = 0;
                CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
                    nullptr, temp_bytes, s_keys_sel, s_keys_sorted,
                    d_cand_ids, d_ordered_desc_batch.RawData() + jb.rank_off,
                    K, 0, 64, stream));
                ensure_cub_temp(temp_bytes);
                CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
                    d_cub_temp.RawData(), temp_bytes, s_keys_sel, s_keys_sorted,
                    d_cand_ids, d_ordered_desc_batch.RawData() + jb.rank_off,
                    K, 0, 64, stream));
              }
              const int32_t fill_blk = (jb.V + kCsBlockSize - 1) / kCsBlockSize;
              CatSetFillRankDescKernel<<<fill_blk, kCsBlockSize, 0, stream>>>(
                  jb.V, K, d_rank_desc_batch.RawData() + jb.rank_off);
              if (K > 0) {
                const int32_t k_blk = (K + kCsBlockSize - 1) / kCsBlockSize;
                CatSetScatterRankDescKernel<<<k_blk, kCsBlockSize, 0, stream>>>(
                    K, d_ordered_desc_batch.RawDataReadOnly() + jb.rank_off,
                    d_rank_desc_batch.RawData() + jb.rank_off);
              }
            }
          }

          // Launch min/max-rank 1D histograms + GPU prefix split evaluation back-to-back on stream.
          CUDASUCCESS_OR_FATAL(cudaMemsetAsync(
              d_rank_hist_batch.RawData(), 0, cur_hist_off * sizeof(int64_t), stream));
          for (size_t j = 0; j < set_jobs.size(); ++j) {
            const auto& jb = set_jobs[j];
            NodeState* ns = elig[jb.b_idx];
            const auto& col_ptr = h_set_ptrs[static_cast<size_t>(jb.sf)];
            const int32_t n_blk = std::min<int32_t>(
                128, std::max<int32_t>(1, (ns->count + kCsBlockSize - 1) / kCsBlockSize));
            CatSetMinMaxRankHistKernel<<<n_blk, kCsBlockSize, 0, stream>>>(
                d_row_indices.RawDataReadOnly() + ns->begin, ns->count,
                col_ptr.offsets, col_ptr.tokens,
                d_rank_desc_batch.RawDataReadOnly() + jb.rank_off, d_job_K.RawDataReadOnly() + j,
                d_qg.RawDataReadOnly(), d_qh.RawDataReadOnly(), d_row_mult.RawDataReadOnly(),
                d_rank_hist_batch.RawData() + jb.hist_off);
            CatSetEvalRankHistKernel<<<1, 2, 0, stream>>>(
                jb.sf, d_job_K.RawDataReadOnly() + j, d_rank_hist_batch.RawDataReadOnly() + jb.hist_off,
                qgh.inv_scale_g, qgh.inv_scale_h, ns->sum_g, ns->sum_h, ns->eff_count, ns->gain,
                cfg.min_samples_leaf, cfg.min_sum_hessian_leaf,
                cfg.lambda_l1, cfg.lambda_l2, cfg.min_gain_to_split, cfg.max_selected_items,
                d_set_splits.RawData() + j);
          }
          CUDASUCCESS_OR_FATAL(cudaGetLastError());
          CopyFromCUDADeviceToHostAsync<DeviceSetSplit>(
              h_set_splits.data(), d_set_splits.RawDataReadOnly(), set_jobs.size(), stream, __FILE__, __LINE__);
        }

        // Single stream sync to read back ONLY the compact split winners.
        SynchronizeCUDAStream(stream, __FILE__, __LINE__);

        // Populate numerical winners for each node.
        if (total_num_bins > 0) {
          for (size_t b = 0; b < B; ++b) {
            const DeviceNumSplit& ds = h_best_num[b];
            if (ds.valid == 0u) continue;
            SplitCandidate cand;
            cand.valid = true;
            cand.split_type = static_cast<uint8_t>(CatSetSplitType::kNumerical);
            cand.default_left = ds.default_left;
            cand.feature_idx = ds.feature_idx;
            cand.num_bin_threshold = ds.num_bin_threshold;
            const auto& edges = num_bin_edges[static_cast<size_t>(ds.feature_idx)];
            cand.threshold = (ds.num_bin_threshold < static_cast<int32_t>(edges.size()))
                                 ? edges[static_cast<size_t>(ds.num_bin_threshold)]
                                 : std::numeric_limits<double>::max();
            cand.gain = ds.gain;
            cand.gain_key = ds.gain_key;
            if (IsBetterSplit(cand, elig[b]->best_split)) {
              elig[b]->best_split = std::move(cand);
            }
          }
        }

        // Compare compact CatSet winners and copy ONLY the winning split's selected tokens (if any).
        std::vector<int> win_set_job(B, -1);
        for (size_t j = 0; j < set_jobs.size(); ++j) {
          const DeviceSetSplit& ss = h_set_splits[j];
          if (ss.valid == 0u || ss.best_k < 0) continue;
          const size_t b = set_jobs[j].b_idx;
          const SplitCandidate& cur = elig[b]->best_split;
          bool better = false;
          if (!cur.valid) {
            better = true;
          } else if (ss.gain_key != cur.gain_key) {
            better = ss.gain_key > cur.gain_key;
          } else if (static_cast<uint8_t>(CatSetSplitType::kCatSet) != cur.split_type) {
            better = static_cast<uint8_t>(CatSetSplitType::kCatSet) < cur.split_type;
          } else if (ss.set_feature_idx != cur.feature_idx) {
            better = ss.set_feature_idx < cur.feature_idx;
          } else {
            better = static_cast<size_t>(ss.best_k + 1) < cur.selected_tokens.size();
          }
          if (better) {
            SplitCandidate cand;
            cand.valid = true;
            cand.split_type = static_cast<uint8_t>(CatSetSplitType::kCatSet);
            cand.default_left = 1u;
            cand.feature_idx = ss.set_feature_idx;
            cand.gain = ss.gain;
            cand.gain_key = ss.gain_key;
            cand.selected_tokens.resize(static_cast<size_t>(ss.best_k + 1));
            elig[b]->best_split = std::move(cand);
            win_set_job[b] = static_cast<int>(j);
          }
        }

        bool copied_tokens = false;
        for (size_t b = 0; b < B; ++b) {
          const int wj = win_set_job[b];
          if (wj < 0) continue;
          const auto& jb = set_jobs[static_cast<size_t>(wj)];
          const DeviceSetSplit& ss = h_set_splits[static_cast<size_t>(wj)];
          const size_t n_tok = static_cast<size_t>(ss.best_k + 1);
          const size_t src_off = (ss.dir == 0u)
                                     ? jb.rank_off
                                     : (jb.rank_off + static_cast<size_t>(ss.K - 1 - ss.best_k));
          CopyFromCUDADeviceToHostAsync<int32_t>(
              elig[b]->best_split.selected_tokens.data(),
              d_ordered_desc_batch.RawDataReadOnly() + src_off, n_tok, stream, __FILE__, __LINE__);
          copied_tokens = true;
        }
        if (copied_tokens) {
          SynchronizeCUDAStream(stream, __FILE__, __LINE__);
          for (size_t b = 0; b < B; ++b) {
            const int wj = win_set_job[b];
            if (wj >= 0 && h_set_splits[static_cast<size_t>(wj)].dir != 0u) {
              std::reverse(elig[b]->best_split.selected_tokens.begin(),
                           elig[b]->best_split.selected_tokens.end());
            }
          }
        }
      };

      eval_nodes_gpu({&open_leaves[0]});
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

        int32_t mask_off = 0, mask_wc = 0;
        const int32_t n_part_blocks = std::max<int32_t>(1, (cur.count + kCsBlockSize - 1) / kCsBlockSize);
        CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_child_stats.RawData(), 0, 6 * sizeof(int64_t), stream));

        if (cur.best_split.split_type == static_cast<uint8_t>(CatSetSplitType::kCatSet)) {
          AppendBitsetMask(cur.best_split.selected_tokens,
                           vocab_sizes[static_cast<size_t>(cur.best_split.feature_idx)],
                           &tree.mask_words, &mask_off, &mask_wc);
          if (mask_wc > 0) {
            if (d_split_mask.Size() < static_cast<size_t>(mask_wc)) {
              d_split_mask.Resize(static_cast<size_t>(mask_wc));
            }
            CopyFromHostToCUDADeviceAsync<uint64_t>(
                d_split_mask.RawData(), tree.mask_words.data() + mask_off,
                static_cast<size_t>(mask_wc), stream, __FILE__, __LINE__);
          }
          const auto& col_ptr = h_set_ptrs[static_cast<size_t>(cur.best_split.feature_idx)];
          CatSetPartitionEvalKernel<true><<<n_part_blocks, kCsBlockSize, 0, stream>>>(
              d_row_indices.RawDataReadOnly() + cur.begin, cur.count,
              nullptr, 0, 0, 1u,
              col_ptr.offsets, col_ptr.tokens,
              d_split_mask.RawDataReadOnly(), mask_wc,
              d_qg.RawDataReadOnly(), d_qh.RawDataReadOnly(), d_row_mult.RawDataReadOnly(),
              d_go_left.RawData(), d_block_lcnt.RawData(), d_block_rcnt.RawData(),
              d_child_stats.RawData());
        } else {
          const int32_t f = cur.best_split.feature_idx;
          const uint8_t* col_bins = d_num_bins.RawDataReadOnly() + static_cast<size_t>(f) * static_cast<size_t>(nrow);
          CatSetPartitionEvalKernel<false><<<n_part_blocks, kCsBlockSize, 0, stream>>>(
              d_row_indices.RawDataReadOnly() + cur.begin, cur.count,
              col_bins, num_bins_per_col[static_cast<size_t>(f)], cur.best_split.num_bin_threshold,
              cur.best_split.default_left,
              nullptr, nullptr, nullptr, 0,
              d_qg.RawDataReadOnly(), d_qh.RawDataReadOnly(), d_row_mult.RawDataReadOnly(),
              d_go_left.RawData(), d_block_lcnt.RawData(), d_block_rcnt.RawData(),
              d_child_stats.RawData());
        }

        int64_t c_stats[6] = {};
        CopyFromCUDADeviceToHostAsync<int64_t>(c_stats, d_child_stats.RawDataReadOnly(), 6, stream, __FILE__, __LINE__);
        CopyFromCUDADeviceToHostAsync<int32_t>(
            h_bl.data(), d_block_lcnt.RawDataReadOnly(), static_cast<size_t>(n_part_blocks), stream, __FILE__, __LINE__);
        CopyFromCUDADeviceToHostAsync<int32_t>(
            h_br.data(), d_block_rcnt.RawDataReadOnly(), static_cast<size_t>(n_part_blocks), stream, __FILE__, __LINE__);
        SynchronizeCUDAStream(stream, __FILE__, __LINE__);

        int32_t l_off = 0, r_off = 0;
        for (int32_t b = 0; b < n_part_blocks; ++b) {
          const int32_t cl = h_bl[static_cast<size_t>(b)];
          const int32_t cr = h_br[static_cast<size_t>(b)];
          h_bl[static_cast<size_t>(b)] = l_off;
          h_br[static_cast<size_t>(b)] = r_off;
          l_off += cl;
          r_off += cr;
        }
        CopyFromHostToCUDADeviceAsync<int32_t>(
            d_block_lcnt.RawData(), h_bl.data(), static_cast<size_t>(n_part_blocks), stream, __FILE__, __LINE__);
        CopyFromHostToCUDADeviceAsync<int32_t>(
            d_block_rcnt.RawData(), h_br.data(), static_cast<size_t>(n_part_blocks), stream, __FILE__, __LINE__);
        CatSetScatterKernel<<<n_part_blocks, kCsBlockSize, 0, stream>>>(
            d_row_indices.RawDataReadOnly() + cur.begin, cur.count,
            d_go_left.RawDataReadOnly(),
            d_block_lcnt.RawDataReadOnly(), d_block_rcnt.RawDataReadOnly(),
            l_off, d_row_indices_tmp.RawData());
        CatSetCopySliceKernel<<<n_part_blocks, kCsBlockSize, 0, stream>>>(
            d_row_indices_tmp.RawDataReadOnly(), d_row_indices.RawData() + cur.begin, cur.count);
        CUDASUCCESS_OR_FATAL(cudaGetLastError());

        const int32_t left_id = static_cast<int32_t>(tree.nodes.size());
        const int32_t right_id = left_id + 1;
        const double lg = static_cast<double>(c_stats[0]) * qgh.inv_scale_g;
        const double lh = static_cast<double>(c_stats[1]) * qgh.inv_scale_h;
        const int64_t l_cnt = c_stats[2];
        const double rg = static_cast<double>(c_stats[3]) * qgh.inv_scale_g;
        const double rh = static_cast<double>(c_stats[4]) * qgh.inv_scale_h;
        const int64_t r_cnt = c_stats[5];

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
        l_st.node_id = left_id;
        l_st.begin = cur.begin;
        l_st.count = l_off;
        l_st.eff_count = l_cnt;
        l_st.depth = cur.depth + 1;
        l_st.sum_g = lg;
        l_st.sum_h = lh;
        l_st.gain = LeafGain(lg, lh, cfg.lambda_l1, cfg.lambda_l2);

        NodeState r_st;
        r_st.node_id = right_id;
        r_st.begin = cur.begin + l_off;
        r_st.count = r_off;
        r_st.eff_count = r_cnt;
        r_st.depth = cur.depth + 1;
        r_st.sum_g = rg;
        r_st.sum_h = rh;
        r_st.gain = LeafGain(rg, rh, cfg.lambda_l1, cfg.lambda_l2);

        if (num_leaves < cfg.max_leaves) {
          eval_nodes_gpu({&l_st, &r_st});
        }
        open_leaves.push_back(std::move(l_st));
        open_leaves.push_back(std::move(r_st));
      }

      // Update GBDT running raw predictions directly on GPU.
      if (cfg.boosting_type == static_cast<int32_t>(CatSetBoostingType::kGBDT)) {
        std::vector<DeviceCatSetNode> h_dn(tree.nodes.size());
        for (size_t ni = 0; ni < tree.nodes.size(); ++ni) h_dn[ni] = ToDeviceNode(tree.nodes[ni]);
        if (d_tree_nodes.Size() < h_dn.size()) d_tree_nodes.Resize(h_dn.size());
        CopyFromHostToCUDADeviceAsync<DeviceCatSetNode>(
            d_tree_nodes.RawData(), h_dn.data(), h_dn.size(), stream, __FILE__, __LINE__);
        if (!tree.mask_words.empty()) {
          if (d_tree_masks.Size() < tree.mask_words.size()) d_tree_masks.Resize(tree.mask_words.size());
          CopyFromHostToCUDADeviceAsync<uint64_t>(
              d_tree_masks.RawData(), tree.mask_words.data(), tree.mask_words.size(), stream, __FILE__, __LINE__);
        }
        const uint32_t pred_blocks = CUDABlockCount(nrow, kCsBlockSize);
        CatSetAddSingleTreePredKernel<<<pred_blocks, kCsBlockSize, 0, stream>>>(
            nrow, num_num, n_out, cls,
            num_num > 0 ? d_num_raw.RawDataReadOnly() : nullptr,
            num_set > 0 ? d_set_ptrs.RawDataReadOnly() : nullptr,
            d_tree_nodes.RawDataReadOnly(), static_cast<int32_t>(h_dn.size()),
            tree.mask_words.empty() ? nullptr : d_tree_masks.RawDataReadOnly(),
            d_raw_preds.RawData());
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
      }

      model->num_leaves_total += num_leaves;
      model->trees.push_back(std::move(tree));
    }
  }

  SynchronizeCUDAStream(stream, __FILE__, __LINE__);

  double imp_sum = 0.0;
  for (double v : model->feature_importances) imp_sum += v;
  if (imp_sum > 0.0) {
    for (double& v : model->feature_importances) v /= imp_sum;
  }
}

void PredictCatSetForestCUDA(const CatSetForestModel& model,
                             const float* num_data_row_major,
                             int64_t nrow,
                             const CatSetColumnView* set_columns,
                             int32_t raw_score,
                             double* out_preds) {
  SetCUDADevice(model.config.gpu_device_id, __FILE__, __LINE__);
  CudaPredictorLoadedTracker::Instance().MarkLoadedIfTegra(model.config.gpu_device_id);
  cudaStream_t stream = nullptr;
  CUDASUCCESS_OR_FATAL(cudaStreamCreate(&stream));
  struct StreamGuard {
    cudaStream_t s;
    ~StreamGuard() {
      if (s != nullptr) cudaStreamDestroy(s);
    }
  } stream_guard{stream};

  const int32_t num_num = model.num_num_features;
  const int32_t num_set = model.num_set_features;
  const int32_t n_out = (model.config.objective == static_cast<int32_t>(CatSetObjective::kMulticlass))
                            ? model.config.num_class
                            : 1;
  const int32_t n_trees = static_cast<int32_t>(model.trees.size());

  // Flatten all forest trees and masks into contiguous device arrays for one-launch inference.
  std::vector<DeviceCatSetNode> all_nodes;
  std::vector<uint64_t> all_masks;
  std::vector<int32_t> tree_node_off(static_cast<size_t>(n_trees));
  std::vector<int32_t> tree_node_cnt(static_cast<size_t>(n_trees));
  std::vector<int32_t> tree_mask_off(static_cast<size_t>(n_trees));
  std::vector<int32_t> tree_class_idx(static_cast<size_t>(n_trees));
  for (int32_t t = 0; t < n_trees; ++t) {
    const auto& tr = model.trees[static_cast<size_t>(t)];
    tree_node_off[static_cast<size_t>(t)] = static_cast<int32_t>(all_nodes.size());
    tree_node_cnt[static_cast<size_t>(t)] = static_cast<int32_t>(tr.nodes.size());
    tree_mask_off[static_cast<size_t>(t)] = static_cast<int32_t>(all_masks.size());
    tree_class_idx[static_cast<size_t>(t)] = tr.class_idx;
    for (const auto& node : tr.nodes) all_nodes.push_back(ToDeviceNode(node));
    all_masks.insert(all_masks.end(), tr.mask_words.begin(), tr.mask_words.end());
  }

  CUDAVector<float> d_num;
  if (num_num > 0) {
    const size_t sz = static_cast<size_t>(nrow) * static_cast<size_t>(num_num);
    d_num.Resize(sz);
    CopyFromHostToCUDADeviceAsync<float>(d_num.RawData(), num_data_row_major, sz, stream, __FILE__, __LINE__);
  }
  std::vector<CUDAVector<int64_t>> d_offs(static_cast<size_t>(num_set));
  std::vector<CUDAVector<int32_t>> d_toks(static_cast<size_t>(num_set));
  std::vector<DeviceSetColPtr> h_ptrs(static_cast<size_t>(num_set));
  for (int32_t sf = 0; sf < num_set; ++sf) {
    const CatSetColumnView& col = set_columns[sf];
    d_offs[static_cast<size_t>(sf)].Resize(static_cast<size_t>(nrow + 1));
    CopyFromHostToCUDADeviceAsync<int64_t>(
        d_offs[static_cast<size_t>(sf)].RawData(), col.offsets, static_cast<size_t>(nrow + 1),
        stream, __FILE__, __LINE__);
    const int64_t nnz = col.offsets[nrow];
    if (nnz > 0) {
      d_toks[static_cast<size_t>(sf)].Resize(static_cast<size_t>(nnz));
      CopyFromHostToCUDADeviceAsync<int32_t>(
          d_toks[static_cast<size_t>(sf)].RawData(), col.tokens, static_cast<size_t>(nnz),
          stream, __FILE__, __LINE__);
    }
    h_ptrs[static_cast<size_t>(sf)] = DeviceSetColPtr{
        d_offs[static_cast<size_t>(sf)].RawDataReadOnly(),
        nnz > 0 ? d_toks[static_cast<size_t>(sf)].RawDataReadOnly() : nullptr};
  }
  CUDAVector<DeviceSetColPtr> d_set_ptrs;
  if (num_set > 0) {
    d_set_ptrs.Resize(h_ptrs.size());
    CopyFromHostToCUDADeviceAsync<DeviceSetColPtr>(
        d_set_ptrs.RawData(), h_ptrs.data(), h_ptrs.size(), stream, __FILE__, __LINE__);
  }

  std::vector<double> h_base(static_cast<size_t>(n_out), 0.0);
  for (int32_t k = 0; k < n_out && k < static_cast<int32_t>(model.base_scores.size()); ++k) {
    h_base[static_cast<size_t>(k)] = model.base_scores[static_cast<size_t>(k)];
  }
  CUDAVector<double> d_base(h_base.size());
  CopyFromHostToCUDADeviceAsync<double>(d_base.RawData(), h_base.data(), h_base.size(), stream, __FILE__, __LINE__);

  CUDAVector<DeviceCatSetNode> d_nodes(std::max<size_t>(1, all_nodes.size()));
  if (!all_nodes.empty()) {
    CopyFromHostToCUDADeviceAsync<DeviceCatSetNode>(
        d_nodes.RawData(), all_nodes.data(), all_nodes.size(), stream, __FILE__, __LINE__);
  }
  CUDAVector<uint64_t> d_masks(std::max<size_t>(1, all_masks.size()));
  if (!all_masks.empty()) {
    CopyFromHostToCUDADeviceAsync<uint64_t>(
        d_masks.RawData(), all_masks.data(), all_masks.size(), stream, __FILE__, __LINE__);
  }
  CUDAVector<int32_t> d_noff(std::max<size_t>(1, tree_node_off.size()));
  CUDAVector<int32_t> d_ncnt(std::max<size_t>(1, tree_node_cnt.size()));
  CUDAVector<int32_t> d_moff(std::max<size_t>(1, tree_mask_off.size()));
  CUDAVector<int32_t> d_cls(std::max<size_t>(1, tree_class_idx.size()));
  if (n_trees > 0) {
    CopyFromHostToCUDADeviceAsync<int32_t>(d_noff.RawData(), tree_node_off.data(), tree_node_off.size(), stream, __FILE__, __LINE__);
    CopyFromHostToCUDADeviceAsync<int32_t>(d_ncnt.RawData(), tree_node_cnt.data(), tree_node_cnt.size(), stream, __FILE__, __LINE__);
    CopyFromHostToCUDADeviceAsync<int32_t>(d_moff.RawData(), tree_mask_off.data(), tree_mask_off.size(), stream, __FILE__, __LINE__);
    CopyFromHostToCUDADeviceAsync<int32_t>(d_cls.RawData(), tree_class_idx.data(), tree_class_idx.size(), stream, __FILE__, __LINE__);
  }

  const size_t out_sz = static_cast<size_t>(nrow) * static_cast<size_t>(n_out);
  CUDAVector<double> d_out(out_sz);
  const uint32_t grid = CUDABlockCount(nrow, kCsBlockSize);
  CatSetPredictForestKernel<<<grid, kCsBlockSize, 0, stream>>>(
      nrow, num_num, n_out, n_trees,
      num_num > 0 ? d_num.RawDataReadOnly() : nullptr,
      num_set > 0 ? d_set_ptrs.RawDataReadOnly() : nullptr,
      d_base.RawDataReadOnly(),
      d_nodes.RawDataReadOnly(),
      all_masks.empty() ? nullptr : d_masks.RawDataReadOnly(),
      d_noff.RawDataReadOnly(), d_ncnt.RawDataReadOnly(),
      d_moff.RawDataReadOnly(), d_cls.RawDataReadOnly(),
      d_out.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  CopyFromCUDADeviceToHostAsync<double>(out_preds, d_out.RawDataReadOnly(), out_sz, stream, __FILE__, __LINE__);
  SynchronizeCUDAStream(stream, __FILE__, __LINE__);

  FinalizePredictionsInPlace(model, nrow, raw_score, out_preds);
}

}  // namespace Falcata

#endif  // USE_CUDA
