/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_wide_tree_learner.hpp"

#include <Falcata/falcata_plan.h>
#include <Falcata/network.h>
#include <Falcata/tree_split_math.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cuda_best_split_finder_common.cuh"
#include "cuda_nonquant_fixed.cuh"
#include "cuda_round_int.cuh"

namespace Falcata {

namespace {

constexpr int kWideBlock = 256;

__device__ __forceinline__ uint32_t WideDecodeBin(const uint8_t* __restrict__ col_ptr,
                                                  const WideFeatureMeta& meta,
                                                  const data_size_t row) {
  uint32_t raw = 0u;
  if (meta.bit_type == 4u) {
    const uint8_t packed = col_ptr[row >> 1];
    raw = static_cast<uint32_t>((packed >> ((row & 1) << 2)) & 0xfu);
  } else if (meta.bit_type == 8u) {
    raw = static_cast<uint32_t>(col_ptr[row]);
  } else {
    raw = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(col_ptr)[row]);
  }
  if (meta.is_single_feat != 0u) {
    if (raw == 0u) return meta.most_freq_bin;
    return (meta.most_freq_bin == 0u) ? raw : (raw - 1u);
  }
  if (raw >= meta.min_bin && raw <= meta.max_bin) {
    return raw - meta.min_bin + meta.offset;
  }
  return meta.most_freq_bin;
}

__device__ __forceinline__ double WideLeafGain(double sum_g, double sum_h, int32_t cnt,
                                               double l1, double l2, double max_delta,
                                               double path_smooth, double parent_out) {
  const double denom = sum_h + l2;
  if (!(denom > kEpsilon)) return 0.0;
  if (path_smooth > kEpsilon) {
    return SplitGainMath::LeafGain<true, true, true, double>(
        sum_g, sum_h, l1, l2, max_delta, path_smooth, static_cast<data_size_t>(cnt), parent_out);
  }
  if (max_delta > 0.0) {
    return SplitGainMath::LeafGain<true, true, false, double>(
        sum_g, sum_h, l1, l2, max_delta, 0.0, static_cast<data_size_t>(cnt), 0.0);
  }
  return SplitGainMath::LeafGain<true, false, false, double>(
      sum_g, sum_h, l1, l2, 0.0, 0.0, static_cast<data_size_t>(cnt), 0.0);
}

__device__ __forceinline__ uint32_t WideHashU32(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t h = a * 0x9E3779B1u ^ b * 0x85EBCA77u ^ c * 0xC2B2AE3Du;
  h ^= h >> 16;
  h *= 0x7FEB352Du;
  h ^= h >> 15;
  h *= 0x846CA68Bu;
  h ^= h >> 16;
  return h;
}

#ifndef SCORE_T_USE_DOUBLE
inline int WideComputeFixedExp(double absmax, data_size_t num_rows) {
  if (!(absmax > 0.0) || !std::isfinite(absmax)) {
    return 0;
  }
  int e = 0;
  std::frexp(absmax, &e);
  int lg_n = 0;
  while (lg_n < 62 && (static_cast<int64_t>(1) << lg_n) < static_cast<int64_t>(std::max<data_size_t>(num_rows, 1))) {
    ++lg_n;
  }
  return 62 - e - lg_n;
}
#endif

template <bool DETERMINISTIC>
__global__ void WideHistAndSplitKernel(
    const uint8_t* __restrict__ col_slab,
    const uint64_t* __restrict__ pair_col_offsets,
    const WideFeatureMeta* __restrict__ feat_meta,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    const data_size_t* __restrict__ data_indices,
    const int32_t* __restrict__ pair_leaf_slot,
    const int32_t* __restrict__ pair_feat,
    const data_size_t* __restrict__ active_starts,
    const data_size_t* __restrict__ active_counts,
    const double* __restrict__ active_sum_g,
    const double* __restrict__ active_sum_h,
    const double* __restrict__ active_parent_out,
    int32_t total_pairs,
    int32_t min_data_in_leaf,
    double min_sum_hessian_in_leaf,
    double min_gain_to_split,
    double lambda_l1,
    double lambda_l2,
    double max_delta_step,
    double path_smooth,
    int32_t extra_trees,
    uint32_t extra_seed,
    int nq_exp_g,
    int nq_exp_h,
    double nq_inv_g,
    double nq_inv_h,
    WideSplitCand* __restrict__ out_cands) {
  const int32_t pair_idx = static_cast<int32_t>(blockIdx.x);
  if (pair_idx >= total_pairs) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const int32_t slot = pair_leaf_slot[pair_idx];
  const int32_t feat = pair_feat[pair_idx];
  const WideFeatureMeta meta = feat_meta[feat];
  const data_size_t start = active_starts[slot];
  const data_size_t n_rows = active_counts[slot];

  if (meta.num_bin < 2u || n_rows < 2 * min_data_in_leaf || !(meta.gain_weight > 0.0)) {
    if (tid == 0) {
      out_cands[pair_idx].gain = -1e300;
      out_cands[pair_idx].valid = 0u;
    }
    return;
  }

  __shared__ int32_t s_cnt[256];
  __shared__ double s_g[256];
  __shared__ double s_h[256];
  if constexpr (DETERMINISTIC) {
#ifdef SCORE_T_USE_DOUBLE
    static_assert(!DETERMINISTIC, "WideHistAndSplitKernel<true> expects float score_t");
#else
    using cuda_ull_t = unsigned long long;  // NOLINT(runtime/int)
    cuda_ull_t* s_gq = reinterpret_cast<cuda_ull_t*>(s_g);
    cuda_ull_t* s_hq = reinterpret_cast<cuda_ull_t*>(s_h);
    s_gq[tid] = 0ULL;
    s_hq[tid] = 0ULL;
    s_cnt[tid] = 0;
    __syncthreads();

    const uint64_t col_off = (pair_col_offsets != nullptr)
                                 ? pair_col_offsets[pair_idx]
                                 : meta.col_byte_offset;
    const uint8_t* col_ptr = col_slab + col_off;

    for (data_size_t i = tid; i < n_rows; i += kWideBlock) {
      const data_size_t r = data_indices[start + i];
      const uint32_t b = WideDecodeBin(col_ptr, meta, r);
      const int64_t gq = NonquantFixedAddend(static_cast<float>(gradients[r]), nq_exp_g);
      const int64_t hq = NonquantFixedAddend(static_cast<float>(hessians[r]), nq_exp_h);
      atomicAdd(&s_gq[b], static_cast<cuda_ull_t>(gq));
      atomicAdd(&s_hq[b], static_cast<cuda_ull_t>(hq));
      atomicAdd(&s_cnt[b], 1);
    }
    __syncthreads();

    const double g_val = static_cast<double>(static_cast<int64_t>(s_gq[tid])) * nq_inv_g;
    const double h_val = static_cast<double>(static_cast<int64_t>(s_hq[tid])) * nq_inv_h;
    __syncthreads();
    s_g[tid] = g_val;
    s_h[tid] = h_val;
    __syncthreads();
#endif  // SCORE_T_USE_DOUBLE
  } else {
    s_g[tid] = 0.0;
    s_h[tid] = 0.0;
    s_cnt[tid] = 0;
    __syncthreads();

    const uint64_t col_off = (pair_col_offsets != nullptr)
                                 ? pair_col_offsets[pair_idx]
                                 : meta.col_byte_offset;
    const uint8_t* col_ptr = col_slab + col_off;

    for (data_size_t i = tid; i < n_rows; i += kWideBlock) {
      const data_size_t r = data_indices[start + i];
      const uint32_t b = WideDecodeBin(col_ptr, meta, r);
      atomicAdd(&s_g[b], static_cast<double>(gradients[r]));
      atomicAdd(&s_h[b], static_cast<double>(hessians[r]));
      atomicAdd(&s_cnt[b], 1);
    }
    __syncthreads();
  }

  if (tid != 0) return;

  const double sum_g = active_sum_g[slot];
  const double sum_h = active_sum_h[slot];
  const double sum_h_eps = sum_h + 2.0 * kEpsilon;
  const double cnt_denom = CUDACountDenominator(sum_h_eps);  // as in FeatureHistogram
  const double cnt_factor = (sum_h_eps > kEpsilon) ? (static_cast<double>(n_rows) / cnt_denom) : 0.0;
  const double parent_out = active_parent_out[slot];
  const double parent_gain = WideLeafGain(sum_g, sum_h_eps, static_cast<int32_t>(n_rows),
                                          lambda_l1, lambda_l2, max_delta_step,
                                          path_smooth, parent_out);

  const uint32_t num_bin = meta.num_bin;
  const bool has_na_bin = (meta.missing_type == 2u);
  const uint32_t max_num_bin = has_na_bin ? (num_bin - 1u) : num_bin;
  const uint32_t na_bin = num_bin - 1u;
  const int32_t na_cnt = has_na_bin ? s_cnt[na_bin] : 0;

  // Extra-trees: choose 1 random valid threshold bin between min and max occupied finite bins.
  uint32_t et_lo = 0u;
  uint32_t et_hi = (max_num_bin > 1u) ? (max_num_bin - 2u) : 0u;
  if (extra_trees != 0 && max_num_bin >= 2u) {
    uint32_t first_occ = max_num_bin;
    uint32_t last_occ = 0u;
    for (uint32_t b = 0u; b < max_num_bin; ++b) {
      if (s_cnt[b] > 0) {
        if (first_occ == max_num_bin) first_occ = b;
        last_occ = b;
      }
    }
    if (first_occ >= last_occ) {
      out_cands[pair_idx].gain = -1e300;
      out_cands[pair_idx].valid = 0u;
      return;
    }
    const uint32_t span = last_occ - first_occ;
    const uint32_t h = WideHashU32(extra_seed, static_cast<uint32_t>(slot),
                                   static_cast<uint32_t>(feat));
    et_lo = first_occ + (h % span);
    et_hi = et_lo;
  }

  WideSplitCand best;
  best.gain = -1e300;
  best.valid = 0u;
  best.inner_feat = feat;
  best.threshold = 0u;
  best.default_left = 1u;

  // the scanned side's Hessian is passed as it was summed: total - (total - rh) can differ from rh in the last bits
  auto eval_split = [&](uint32_t th, double lg, double lh, double rh, int32_t lc_eff, int32_t lc_phys, uint8_t dl) {
    const int32_t rc_eff = static_cast<int32_t>(n_rows) - lc_eff;
    const int32_t rc_phys = static_cast<int32_t>(n_rows) - lc_phys;
    if (lc_eff < min_data_in_leaf || rc_eff < min_data_in_leaf || lc_phys <= 0 || rc_phys <= 0) return;
    const double rg = sum_g - lg;
    if (lh < min_sum_hessian_in_leaf || rh < min_sum_hessian_in_leaf) return;
    const double raw_gain =
        WideLeafGain(lg, lh, lc_eff, lambda_l1, lambda_l2, max_delta_step, path_smooth, parent_out) +
        WideLeafGain(rg, rh, rc_eff, lambda_l1, lambda_l2, max_delta_step, path_smooth, parent_out) -
        parent_gain;
    const double shifted_gain = raw_gain - min_gain_to_split;
    if (shifted_gain > kZeroThreshold) {
      const double gain = shifted_gain * meta.gain_weight;
      if (best.valid == 0u || gain > best.gain) {
        best.gain = gain;
        best.left_sum_g = lg;
        best.left_sum_h = lh - kEpsilon;
        best.right_sum_g = rg;
        best.right_sum_h = sum_h_eps - lh - kEpsilon;
        best.left_cnt = lc_eff;
        best.right_cnt = rc_eff;
        best.left_phys_cnt = lc_phys;
        best.right_phys_cnt = rc_phys;
        best.inner_feat = feat;
        best.threshold = th;
        best.default_left = dl;
        best.valid = 1u;
      }
    }
  };

  if (max_num_bin >= 2u || (has_na_bin && max_num_bin >= 1u && na_cnt > 0)) {
    if (!has_na_bin && meta.missing_type != 1u) {
      // MissingType::None: scan right-to-left (default_left=1), matching FeatureHistogram and
      // CUDABestSplitFinder's reverse-scan threshold selection. The Hessian is summed twice, as the CPU does:
      // from kEpsilon for the gains, and from 0 for the row counts.
      double rg = 0.0, rh = kEpsilon, rh_raw = 0.0;
      int32_t rc_phys = 0;
      for (int32_t b = static_cast<int32_t>(max_num_bin) - 2; b >= 0; --b) {
        const uint32_t ub = static_cast<uint32_t>(b);
        const double bg = s_g[ub + 1u];
        const double bh = s_h[ub + 1u];
        rg += bg;
        rh += bh;
        rh_raw += bh;
        const int32_t rc_eff = static_cast<int32_t>(CUDARoundInt(rh_raw * cnt_factor));
        rc_phys += s_cnt[ub + 1u];
        if (ub < et_lo || ub > et_hi) continue;
        eval_split(ub, sum_g - rg, sum_h_eps - rh, rh,
                   static_cast<int32_t>(n_rows) - rc_eff,
                   static_cast<int32_t>(n_rows) - rc_phys, 1u);
      }
    } else if (has_na_bin && num_bin == 2u) {
      // one finite bin and the missing values: the CPU sums the side of the missing values
      const double rh = kEpsilon + s_h[na_bin];
      const int32_t rc_eff = static_cast<int32_t>(CUDARoundInt(s_h[na_bin] * cnt_factor));
      eval_split(0u, sum_g - s_g[na_bin], sum_h_eps - rh, rh, static_cast<int32_t>(n_rows) - rc_eff,
                 static_cast<int32_t>(n_rows) - na_cnt, 0u);
    } else if (has_na_bin) {
      // MissingType::NaN: match CUDABestSplitFinder task order (REVERSE/default_left=1 first,
      // then FORWARD/default_left=0 including b == max_num_bin - 1 for finite-vs-NaN splits).
      if (max_num_bin >= 2u) {
        double rg = 0.0, rh = kEpsilon, rh_raw = 0.0;
        int32_t rc_phys = 0;
        for (int32_t b = static_cast<int32_t>(max_num_bin) - 2; b >= 0; --b) {
          const uint32_t ub = static_cast<uint32_t>(b);
          const double bg = s_g[ub + 1u];
          const double bh = s_h[ub + 1u];
          rg += bg;
          rh += bh;
          rh_raw += bh;
          const int32_t rc_eff = static_cast<int32_t>(CUDARoundInt(rh_raw * cnt_factor));
          rc_phys += s_cnt[ub + 1u];
          if (ub < et_lo || ub > et_hi) continue;
          eval_split(ub, sum_g - rg, sum_h_eps - rh, rh,
                     static_cast<int32_t>(n_rows) - rc_eff,
                     static_cast<int32_t>(n_rows) - rc_phys, 1u);
        }
      }
      // Run FORWARD even when na_cnt == 0 so left-rounded counts match CPU at half-row ties
      // (b == max_num_bin - 1 is finite-vs-NaN and only valid when na_cnt > 0).
      {
        double lg = 0.0, lh = kEpsilon, lh_raw = 0.0;
        if (meta.offset == 1u) {
          // the CPU does not store bin 0 of this feature: it takes the parent minus all other bins, in this order
          lg = sum_g;
          lh = sum_h_eps - kEpsilon;
          lh_raw = CUDAUnpadParentHessian(sum_h_eps);
          for (uint32_t b = 1u; b < num_bin; ++b) {
            lg -= s_g[b];
            lh -= s_h[b];
            lh_raw -= s_h[b];
          }
        }
        int32_t lc_phys = 0;
        const uint32_t fwd_limit = (extra_trees != 0 && max_num_bin >= 2u)
            ? (et_hi + 1u)
            : (na_cnt > 0 ? max_num_bin : (max_num_bin > 0u ? max_num_bin - 1u : 0u));
        for (uint32_t b = 0u; b < fwd_limit; ++b) {
          const double bg = s_g[b];
          const double bh = s_h[b];
          if (b > 0u || meta.offset != 1u) {
            lg += bg;
            lh += bh;
            lh_raw += bh;
          }
          const int32_t lc_eff = static_cast<int32_t>(CUDARoundInt(lh_raw * cnt_factor));
          lc_phys += s_cnt[b];
          if (extra_trees != 0 && max_num_bin >= 2u && b < et_lo) continue;
          eval_split(b, lg, lh, sum_h_eps - lh, lc_eff, lc_phys, 0u);
        }
      }
    } else if (max_num_bin >= 2u) {
      // MissingType::Zero fallback (guarded in CanUse, retained for completeness).
      const double def_g = s_g[meta.default_bin];
      const double def_h = s_h[meta.default_bin];
      const int32_t def_phys = s_cnt[meta.default_bin];
      double lg = 0.0, lh_raw = 0.0;
      int32_t lc_phys = 0;
      for (uint32_t b = 0u; b + 1u < max_num_bin; ++b) {
        const double bg = s_g[b];
        const double bh = s_h[b];
        lg += bg;
        lh_raw += bh;
        lc_phys += s_cnt[b];
        if (b < et_lo || b > et_hi) continue;
        if (b >= meta.default_bin) {
          const double lh_eff_raw = lh_raw - def_h;
          const int32_t lc_eff = static_cast<int32_t>(CUDARoundInt(lh_eff_raw * cnt_factor));
          eval_split(b, lg - def_g, lh_eff_raw + kEpsilon, sum_h_eps - (lh_eff_raw + kEpsilon), lc_eff, lc_phys - def_phys, 0u);
        } else {
          const int32_t lc_eff = static_cast<int32_t>(CUDARoundInt(lh_raw * cnt_factor));
          eval_split(b, lg, lh_raw + kEpsilon, sum_h_eps - (lh_raw + kEpsilon), lc_eff, lc_phys, 1u);
        }
      }
      if (def_phys > 0) {
        lg = 0.0;
        lh_raw = 0.0;
        lc_phys = 0;
        for (uint32_t b = 0u; b + 1u < max_num_bin; ++b) {
          const double bg = s_g[b];
          const double bh = s_h[b];
          lg += bg;
          lh_raw += bh;
          lc_phys += s_cnt[b];
          if (b < et_lo || b > et_hi) continue;
          if (b < meta.default_bin) {
            const double lh_eff_raw = lh_raw + def_h;
            const int32_t lc_eff = static_cast<int32_t>(CUDARoundInt(lh_eff_raw * cnt_factor));
            eval_split(b, lg + def_g, lh_eff_raw + kEpsilon, sum_h_eps - (lh_eff_raw + kEpsilon), lc_eff, lc_phys + def_phys, 1u);
          } else {
            const int32_t lc_eff = static_cast<int32_t>(CUDARoundInt(lh_raw * cnt_factor));
            eval_split(b, lg, lh_raw + kEpsilon, sum_h_eps - (lh_raw + kEpsilon), lc_eff, lc_phys, 1u);
          }
        }
      }
    }
  }
  out_cands[pair_idx] = best;
}

__global__ void WideReduceBestSplitKernel(
    const WideSplitCand* __restrict__ cands,
    const int32_t* __restrict__ leaf_pair_offsets,
    int32_t num_active,
    WideSplitCand* __restrict__ out_best) {
  const int32_t slot = static_cast<int32_t>(blockIdx.x);
  if (slot >= num_active) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t p_start = leaf_pair_offsets[slot];
  const int32_t p_end = leaf_pair_offsets[slot + 1];

  WideSplitCand best;
  best.gain = -1e300;
  best.valid = 0u;
  best.inner_feat = -1;
  best.threshold = 0u;
  best.default_left = 1u;

  auto is_better = [](const WideSplitCand& a, const WideSplitCand& b) -> bool {
    if (a.valid == 0u) return false;
    if (b.valid == 0u) return true;
    if (a.gain > b.gain) return true;
    if (b.gain > a.gain) return false;
    if (a.inner_feat != b.inner_feat) return a.inner_feat < b.inner_feat;
    if (a.threshold != b.threshold) return a.threshold < b.threshold;
    return a.default_left > b.default_left;
  };

  for (int32_t p = p_start + tid; p < p_end; p += kWideBlock) {
    const WideSplitCand c = cands[p];
    if (is_better(c, best)) best = c;
  }

  __shared__ WideSplitCand s_best[kWideBlock];
  s_best[tid] = best;
  __syncthreads();

  for (int off = kWideBlock >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      if (is_better(s_best[tid + off], s_best[tid])) {
        s_best[tid] = s_best[tid + off];
      }
    }
    __syncthreads();
  }
  if (tid == 0) out_best[slot] = s_best[0];
}

__global__ void WidePartitionLeafKernel(
    const uint8_t* __restrict__ col_ptr,
    WideFeatureMeta meta,
    uint32_t threshold,
    uint8_t default_left,
    data_size_t leaf_start,
    data_size_t leaf_count,
    int32_t left_leaf_id,
    int32_t right_leaf_id,
    data_size_t* __restrict__ data_indices,
    data_size_t* __restrict__ tmp_indices,
    int32_t* __restrict__ data_to_leaf,
    int32_t* __restrict__ out_left_cnt) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uint32_t na_bin = meta.num_bin - 1u;

  auto goes_left = [&](uint32_t b) -> bool {
    if (meta.missing_type == 2u && b == na_bin) {
      return default_left != 0u;
    }
    if (meta.missing_type == 1u && b == meta.default_bin) {
      return default_left != 0u;
    }
    return b <= threshold;
  };

  __shared__ int32_t s_cnt[kWideBlock];
  int32_t local_l = 0;
  for (data_size_t i = tid; i < leaf_count; i += kWideBlock) {
    const data_size_t r = data_indices[leaf_start + i];
    if (goes_left(WideDecodeBin(col_ptr, meta, r))) ++local_l;
  }
  s_cnt[tid] = local_l;
  __syncthreads();
  for (int off = kWideBlock >> 1; off > 0; off >>= 1) {
    if (tid < off) s_cnt[tid] += s_cnt[tid + off];
    __syncthreads();
  }
  const int32_t total_left = s_cnt[0];
  if (tid == 0) *out_left_cnt = total_left;
  __syncthreads();

  __shared__ int32_t s_warp_cnt[8];
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);

  data_size_t lbase = leaf_start;
  data_size_t rbase = leaf_start + total_left;
  for (data_size_t tile = 0; tile < leaf_count; tile += kWideBlock) {
    const int32_t tile_len = static_cast<int32_t>(
        min(static_cast<data_size_t>(kWideBlock), leaf_count - tile));
    data_size_t r = 0;
    bool is_left = false;
    if (tid < tile_len) {
      r = data_indices[leaf_start + tile + tid];
      is_left = goes_left(WideDecodeBin(col_ptr, meta, r));
    }
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, (tid < tile_len) && is_left);
    if (lane == 0) s_warp_cnt[warp] = __popc(ballot);
    __syncthreads();
    if (warp == 0) {
      int32_t wc = (lane < 8) ? s_warp_cnt[lane] : 0;
      for (int off = 1; off < 8; off <<= 1) {
        const int32_t up = __shfl_up_sync(0xFFFFFFFFu, wc, off);
        if (lane >= off) wc += up;
      }
      if (lane < 8) s_warp_cnt[lane] = wc;
    }
    __syncthreads();
    const int32_t tile_left = s_warp_cnt[7];
    if (tid < tile_len) {
      const int32_t woff = (warp > 0) ? s_warp_cnt[warp - 1] : 0;
      const int32_t lrank = woff + __popc(ballot & lane_mask);
      if (is_left) {
        tmp_indices[lbase + lrank] = r;
        data_to_leaf[r] = left_leaf_id;
      } else {
        tmp_indices[rbase + (tid - lrank)] = r;
        data_to_leaf[r] = right_leaf_id;
      }
    }
    lbase += tile_left;
    rbase += (tile_len - tile_left);
    __syncthreads();
  }

  for (data_size_t i = tid; i < leaf_count; i += kWideBlock) {
    data_indices[leaf_start + i] = tmp_indices[leaf_start + i];
  }
}

__global__ void WideInitRootLeafMapKernel(const data_size_t* __restrict__ data_indices,
                                          data_size_t n_rows,
                                          int32_t* __restrict__ data_to_leaf) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * kWideBlock +
                        static_cast<data_size_t>(threadIdx.x);
  if (i < n_rows) {
    data_to_leaf[data_indices[i]] = 0;
  }
}

__global__ void WideAddPredictionToScoreKernel(const data_size_t* __restrict__ data_indices,
                                               data_size_t n_rows,
                                               const int32_t* __restrict__ data_to_leaf,
                                               const double* __restrict__ leaf_values,
                                               double* __restrict__ out_score) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * kWideBlock +
                        static_cast<data_size_t>(threadIdx.x);
  if (i < n_rows) {
    const data_size_t r = data_indices[i];
    out_score[r] += leaf_values[data_to_leaf[r]];
  }
}

}  // namespace

CUDAWideTreeLearner::CUDAWideTreeLearner(const Config* config, int gpu_device_id)
    : config_(config), gpu_device_id_(gpu_device_id) {}

CUDAWideTreeLearner::~CUDAWideTreeLearner() = default;

bool CUDAWideTreeLearner::CanUse(const Dataset* train_data, const Config* config,
                                 const ColSampler& col_sampler) {
  if (train_data == nullptr || config == nullptr) return false;
  const int nf = train_data->num_features();
  const data_size_t num_rows = train_data->num_data();
  if (nf <= 0 || num_rows <= 0) return false;
  const bool custom_bio_sampling = !config->split_select_weights.empty() ||
                                   !config->always_split_variables.empty() ||
                                   !config->feature_groups.empty() ||
                                   !config->feature_group_weights.empty();
  // Trigger in the p >> n regime (wide omics) when wide_bynode_histograms asks for it,
  // or whenever custom ranger/blockForest sampling is requested on CUDA.
  const bool wide_shape = (nf >= 1024) && ((nf > num_rows) ||
      (static_cast<uint64_t>(nf) * static_cast<uint64_t>(config->num_leaves) * 256ULL * 16ULL >
       (256ULL << 20)));
  const bool bynode_active =
      (config->wide_bynode_histograms && config->feature_fraction_bynode < 0.5) || custom_bio_sampling;
  if (!(wide_shape && bynode_active) && !custom_bio_sampling) return false;
  if (config->tree_growth == std::string("oblivious") ||
      config->tree_mode == std::string("vector_leaf") ||
      config->linear_tree ||
      config->split_axis == std::string("sparse_oblique") ||
      config->HasMonotoneConstraint() ||
      !config->forcedsplits_filename.empty() ||
      (!custom_bio_sampling && !config->interaction_constraints_vector.empty()) ||
      config->zero_as_missing ||
      config->pgbm_leaf_variance ||
      (!custom_bio_sampling && config->use_quantized_grad) ||
      config->honest ||
      config->post_prune_gamma > 0.0 ||
      config->missing_value_policy != std::string("default_direction") ||
      (!config->era_split_mode.empty() && config->era_split_mode != std::string("none")) ||
      config->cegb_penalty_split > 0.0 ||
      !config->cegb_penalty_feature_lazy.empty() ||
      !config->cegb_penalty_feature_coupled.empty() ||
      config->objective == std::string("regression_l1") ||
      config->objective == std::string("l1") ||
      config->objective == std::string("huber") ||
      config->objective == std::string("fair") ||
      config->objective == std::string("quantile") ||
      config->objective == std::string("mape")) {
    return false;
  }
  (void)col_sampler;
#ifdef SCORE_T_USE_DOUBLE
  if (FalcataPlan::FromConfig(*config).nonquant_deterministic) {
    return false;
  }
#endif
  // Require numerical features with <= 256 bins (4-bit / 8-bit / 16-bit) and no zero-as-missing bin.
  for (int f = 0; f < nf; ++f) {
    const BinMapper* bm = train_data->FeatureBinMapper(f);
    if (bm == nullptr || bm->bin_type() != BinType::NumericalBin || bm->num_bin() > 256 ||
        bm->missing_type() == MissingType::Zero) {
      return false;
    }
  }
  return true;
}

void CUDAWideTreeLearner::UpdateFeatureGainWeights(const ColSampler& col_sampler) {
  for (int f = 0; f < num_features_; ++f) {
    const int raw_f = train_data_->RealFeatureIndex(f);
    double gw = col_sampler.feature_group_gain_weight(f);
    if (!config_->feature_contri.empty() &&
        raw_f >= 0 && static_cast<size_t>(raw_f) < config_->feature_contri.size()) {
      const double fc = config_->feature_contri[static_cast<size_t>(raw_f)];
      gw *= (fc > 0.0) ? fc : 0.0;
    }
    h_feat_meta_[static_cast<size_t>(f)].gain_weight = gw;
  }
  d_feat_meta_.InitFromHostVector(h_feat_meta_);
}

void CUDAWideTreeLearner::BuildColumnStorage(const Dataset* train_data,
                                             const ColSampler& col_sampler) {
  SetCUDADevice(gpu_device_id_, __FILE__, __LINE__);
  num_data_ = train_data->num_data();
  num_features_ = train_data->num_features();
  h_feat_meta_.resize(static_cast<size_t>(num_features_));
  h_col_ptrs_.assign(static_cast<size_t>(num_features_), nullptr);
  h_col_bytes_.assign(static_cast<size_t>(num_features_), 0);
  h_owned_sparse_cols_.clear();

  std::vector<int> group_feat_cnt(static_cast<size_t>(train_data->num_feature_groups()), 0);
  for (int f = 0; f < num_features_; ++f) {
    ++group_feat_cnt[static_cast<size_t>(train_data->Feature2Group(f))];
  }

  size_t total_bytes = 0;
  for (int f = 0; f < num_features_; ++f) {
    const int g = train_data->Feature2Group(f);
    const int sub = train_data->Feature2SubFeature(f);
    const bool is_multi_val = train_data->IsMultiGroup(g);
    uint8_t bit_type = 8;
    bool is_sparse = false;
    BinIterator* bin_iter = nullptr;
    const void* col_ptr = train_data->GetColWiseData(
        g, is_multi_val ? sub : -1, &bit_type, &is_sparse, &bin_iter);

    WideFeatureMeta& meta = h_feat_meta_[static_cast<size_t>(f)];
    const BinMapper* bm = train_data->FeatureBinMapper(f);
    meta.num_bin = static_cast<uint32_t>(bm->num_bin());
    meta.min_bin = train_data->feature_min_bin(f);
    meta.max_bin = train_data->feature_max_bin(f);
    meta.most_freq_bin = bm->GetMostFreqBin();
    meta.default_bin = bm->GetDefaultBin();
    meta.offset = (meta.most_freq_bin == 0u) ? 1u : 0u;
    meta.missing_type = static_cast<uint8_t>(bm->missing_type());
    meta.is_single_feat = (is_multi_val || group_feat_cnt[static_cast<size_t>(g)] == 1) ? 1u : 0u;
    meta.pad = 0u;
    meta.gain_weight = 1.0;

    size_t cbytes = 0;
    if (col_ptr != nullptr) {
      meta.bit_type = bit_type;
      if (bit_type == 4u) {
        cbytes = (static_cast<size_t>(num_data_) + 1u) / 2u;
      } else if (bit_type == 8u) {
        cbytes = static_cast<size_t>(num_data_);
      } else {
        cbytes = static_cast<size_t>(num_data_) * sizeof(uint16_t);
      }
      h_col_ptrs_[static_cast<size_t>(f)] = reinterpret_cast<const uint8_t*>(col_ptr);
    } else {
      // Sparse column: expand into an owned compact byte buffer (small n in p >> n).
      meta.bit_type = 8u;
      cbytes = static_cast<size_t>(num_data_);
      h_owned_sparse_cols_.emplace_back(cbytes, 0u);
      auto& dst = h_owned_sparse_cols_.back();
      for (data_size_t r = 0; r < num_data_; ++r) {
        dst[static_cast<size_t>(r)] = static_cast<uint8_t>(bin_iter->RawGet(r));
      }
      h_col_ptrs_[static_cast<size_t>(f)] = dst.data();
    }
    const size_t aligned = (cbytes + 15u) & ~size_t{15};
    meta.col_byte_offset = total_bytes;
    h_col_bytes_[static_cast<size_t>(f)] = cbytes;
    total_bytes += aligned;
  }

  size_t free_vram = 0, total_vram = 0;
  CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&free_vram, &total_vram));
  size_t col_budget = std::min<size_t>(free_vram / 3, size_t{2} << 30);
  if (const char* env = std::getenv("FALCATA_WIDE_GPU_COL_BUDGET_MB"); env != nullptr) {
    const int64_t mb = std::atoll(env);
    if (mb >= 0) col_budget = static_cast<size_t>(mb) << 20;
  }

  streaming_mode_ = (total_bytes > col_budget);
  if (!streaming_mode_) {
    std::vector<uint8_t> packed(total_bytes, 0u);
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int f = 0; f < num_features_; ++f) {
      OMP_LOOP_EX_BEGIN();
      std::memcpy(packed.data() + h_feat_meta_[static_cast<size_t>(f)].col_byte_offset,
                  h_col_ptrs_[static_cast<size_t>(f)],
                  h_col_bytes_[static_cast<size_t>(f)]);
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
    d_resident_cols_.InitFromHostVector(packed);
    Log::Info("CUDAWideTreeLearner: resident column slab %.2f MiB on GPU (%d features x %d rows).",
              static_cast<double>(total_bytes) / static_cast<double>(1ULL << 20),
              num_features_, num_data_);
  } else {
    d_resident_cols_.Clear();
    Log::Info("CUDAWideTreeLearner: out-of-core chunked streaming active (%.2f MiB cols > %.2f MiB budget).",
              static_cast<double>(total_bytes) / static_cast<double>(1ULL << 20),
              static_cast<double>(col_budget) / static_cast<double>(1ULL << 20));
  }
  UpdateFeatureGainWeights(col_sampler);
}

void CUDAWideTreeLearner::Init(const Dataset* train_data, const Config* config,
                               const ColSampler& col_sampler, bool is_constant_hessian) {
  config_ = config;
  train_data_ = train_data;
  is_constant_hessian_ = is_constant_hessian;
  has_bag_ = false;
  bag_indices_ptr_ = nullptr;
  bag_num_data_ = train_data->num_data();
  BuildColumnStorage(train_data, col_sampler);

  d_gradients_.Resize(static_cast<size_t>(num_data_));
  d_hessians_.Resize(static_cast<size_t>(num_data_));
  d_data_indices_.Resize(static_cast<size_t>(num_data_));
  d_tmp_indices_.Resize(static_cast<size_t>(num_data_));
  d_data_to_leaf_.Resize(static_cast<size_t>(num_data_));
  d_part_left_cnt_.Resize(1);
  warned_host_bytree_sampling_ = false;
  if (col_sampler.has_custom_bynode_sampling() && col_sampler.need_reset_bytree()) {
    warned_host_bytree_sampling_ = true;
    Log::Warning("CUDAWideTreeLearner: per-tree custom feature_fraction sampling runs on the host CPU.");
  }
}

void CUDAWideTreeLearner::ResetConfig(const Config* config, const ColSampler& col_sampler) {
  config_ = config;
  UpdateFeatureGainWeights(col_sampler);
  if (!warned_host_bytree_sampling_ &&
      col_sampler.has_custom_bynode_sampling() && col_sampler.need_reset_bytree()) {
    warned_host_bytree_sampling_ = true;
    Log::Warning("CUDAWideTreeLearner: per-tree custom feature_fraction sampling runs on the host CPU.");
  }
}

void CUDAWideTreeLearner::SetBaggingData(const data_size_t* used_indices, data_size_t num_used) {
  bag_indices_ptr_ = used_indices;
  bag_num_data_ = num_used;
  has_bag_ = (used_indices != nullptr && num_used < num_data_);
}

void CUDAWideTreeLearner::PrepareStreamingBatch(const std::vector<int32_t>& sampled_feats,
                                                std::vector<uint64_t>* out_pair_offsets) {
  std::unordered_map<int32_t, uint64_t> feat_to_off;
  feat_to_off.reserve(sampled_feats.size() * 2);
  size_t total_bytes = 0;
  std::vector<int32_t> unique_feats;
  unique_feats.reserve(sampled_feats.size());
  for (int32_t f : sampled_feats) {
    if (feat_to_off.find(f) == feat_to_off.end()) {
      feat_to_off[f] = total_bytes;
      unique_feats.push_back(f);
      const size_t aligned = (h_col_bytes_[static_cast<size_t>(f)] + 15u) & ~size_t{15};
      total_bytes += aligned;
    }
  }
  if (h_stage_buf_.size() < total_bytes) h_stage_buf_.resize(total_bytes);
  for (int32_t f : unique_feats) {
    std::memcpy(h_stage_buf_.data() + feat_to_off[f],
                h_col_ptrs_[static_cast<size_t>(f)],
                h_col_bytes_[static_cast<size_t>(f)]);
  }
  if (d_staged_cols_.Size() < total_bytes) d_staged_cols_.Resize(total_bytes);
  if (total_bytes > 0) {
    CopyFromHostToCUDADevice<uint8_t>(d_staged_cols_.RawData(), h_stage_buf_.data(),
                                      total_bytes, __FILE__, __LINE__);
  }
  out_pair_offsets->resize(sampled_feats.size());
  for (size_t i = 0; i < sampled_feats.size(); ++i) {
    (*out_pair_offsets)[i] = feat_to_off[sampled_feats[i]];
  }
  if (d_pair_col_offsets_.Size() < out_pair_offsets->size()) {
    d_pair_col_offsets_.Resize(out_pair_offsets->size());
  }
  if (!out_pair_offsets->empty()) {
    CopyFromHostToCUDADevice<uint64_t>(d_pair_col_offsets_.RawData(), out_pair_offsets->data(),
                                       out_pair_offsets->size(), __FILE__, __LINE__);
  }
}

Tree* CUDAWideTreeLearner::Train(const score_t* gradients, const score_t* hessians,
                                 ColSampler* col_sampler, bool boosting_on_gpu,
                                 bool use_keyed_bynode, uint64_t bynode_tree_id) {
  SetCUDADevice(gpu_device_id_, __FILE__, __LINE__);
  auto tree = std::make_unique<Tree>(config_->num_leaves, !config_->interaction_constraints_vector.empty(), false);

  const data_size_t n_used = has_bag_ ? bag_num_data_ : num_data_;
  if (n_used <= 0) {
    last_num_leaves_ = 1;
    h_last_leaf_starts_.assign(1, 0);
    h_last_leaf_counts_.assign(1, 0);
    h_last_data_indices_.clear();
    tree->SetLeafOutput(0, 0.0);
    return tree.release();
  }

  // Copy gradients / hessians to device (or read directly if already on GPU).
  std::vector<score_t> h_g(static_cast<size_t>(num_data_));
  std::vector<score_t> h_h(static_cast<size_t>(num_data_));
  if (boosting_on_gpu) {
    CopyFromCUDADeviceToHost<score_t>(h_g.data(), gradients, static_cast<size_t>(num_data_), __FILE__, __LINE__);
    CopyFromCUDADeviceToHost<score_t>(h_h.data(), hessians, static_cast<size_t>(num_data_), __FILE__, __LINE__);
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_gradients_.RawData(), gradients,
                                    static_cast<size_t>(num_data_) * sizeof(score_t),
                                    cudaMemcpyDeviceToDevice));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_hessians_.RawData(), hessians,
                                    static_cast<size_t>(num_data_) * sizeof(score_t),
                                    cudaMemcpyDeviceToDevice));
  } else {
    std::memcpy(h_g.data(), gradients, static_cast<size_t>(num_data_) * sizeof(score_t));
    std::memcpy(h_h.data(), hessians, static_cast<size_t>(num_data_) * sizeof(score_t));
    CopyFromHostToCUDADevice<score_t>(d_gradients_.RawData(), gradients,
                                      static_cast<size_t>(num_data_), __FILE__, __LINE__);
    CopyFromHostToCUDADevice<score_t>(d_hessians_.RawData(), hessians,
                                      static_cast<size_t>(num_data_), __FILE__, __LINE__);
  }

  std::vector<data_size_t> init_idx(static_cast<size_t>(n_used));
  if (has_bag_) {
    cudaPointerAttributes attr{};
    const cudaError_t qerr = cudaPointerGetAttributes(&attr, bag_indices_ptr_);
    const bool is_dev = (qerr == cudaSuccess &&
                         (attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged));
    if (qerr != cudaSuccess) {
      cudaGetLastError();
    }
    if (is_dev) {
      CopyFromCUDADeviceToHost<data_size_t>(init_idx.data(), bag_indices_ptr_,
                                            static_cast<size_t>(n_used), __FILE__, __LINE__);
    } else {
      std::memcpy(init_idx.data(), bag_indices_ptr_, static_cast<size_t>(n_used) * sizeof(data_size_t));
    }
  } else {
    std::iota(init_idx.begin(), init_idx.end(), 0);
  }
  CopyFromHostToCUDADevice<data_size_t>(d_data_indices_.RawData(), init_idx.data(),
                                        static_cast<size_t>(n_used), __FILE__, __LINE__);
  WideInitRootLeafMapKernel<<<CUDABlockCount(n_used, kWideBlock), kWideBlock>>>(
      d_data_indices_.RawData(), n_used, d_data_to_leaf_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  double root_g = 0.0, root_h = 0.0;
#ifndef SCORE_T_USE_DOUBLE
  const bool want_nq_fixed = FalcataPlan::Get().nonquant_deterministic;
  double absmax_g = 0.0, absmax_h = 0.0;
  bool any_nonfin = false;
  if (want_nq_fixed) {
    for (data_size_t i = 0; i < n_used; ++i) {
      const data_size_t r = init_idx[static_cast<size_t>(i)];
      const double g = static_cast<double>(h_g[static_cast<size_t>(r)]);
      const double h = static_cast<double>(h_h[static_cast<size_t>(r)]);
      root_g += g;
      root_h += h;
      if (!std::isfinite(g) || !std::isfinite(h)) {
        any_nonfin = true;
      } else {
        absmax_g = std::max(absmax_g, std::fabs(g));
        absmax_h = std::max(absmax_h, std::fabs(h));
      }
    }
  } else {
    for (data_size_t i = 0; i < n_used; ++i) {
      const data_size_t r = init_idx[static_cast<size_t>(i)];
      root_g += static_cast<double>(h_g[static_cast<size_t>(r)]);
      root_h += static_cast<double>(h_h[static_cast<size_t>(r)]);
    }
  }
  const bool use_nq_fixed = want_nq_fixed && !any_nonfin;
  if (want_nq_fixed && any_nonfin) {
    Log::Warning("CUDAWideTreeLearner encountered non-finite gradients/hessians under "
                 "nonquant_deterministic; falling back to FP64 histogram accumulation.");
  }
  const int nq_exp_g = use_nq_fixed ? WideComputeFixedExp(absmax_g, n_used) : 0;
  const int nq_exp_h = use_nq_fixed ? WideComputeFixedExp(absmax_h, n_used) : 0;
  const double nq_inv_g = use_nq_fixed ? std::ldexp(1.0, -nq_exp_g) : 1.0;
  const double nq_inv_h = use_nq_fixed ? std::ldexp(1.0, -nq_exp_h) : 1.0;
#else
  for (data_size_t i = 0; i < n_used; ++i) {
    const data_size_t r = init_idx[static_cast<size_t>(i)];
    root_g += static_cast<double>(h_g[static_cast<size_t>(r)]);
    root_h += static_cast<double>(h_h[static_cast<size_t>(r)]);
  }
#endif

  auto calc_leaf_out = [&](double sg, double sh, int32_t cnt, double parent_out, bool use_smoothing) -> double {
    const double denom = sh + config_->lambda_l2;
    if (!(denom > kEpsilon)) return 0.0;
    if (use_smoothing && config_->path_smooth > kEpsilon && cnt > 0) {
      return SplitGainMath::CalculateLeafOutput<true, true, true, double>(
          sg, sh, config_->lambda_l1, config_->lambda_l2, config_->max_delta_step,
          config_->path_smooth, static_cast<data_size_t>(cnt), parent_out);
    }
    return SplitGainMath::CalculateLeafOutput<true, true, false, double>(
        sg, sh, config_->lambda_l1, config_->lambda_l2, config_->max_delta_step,
        0.0, static_cast<data_size_t>(cnt), 0.0);
  };

  const int max_leaves = config_->num_leaves;
  std::vector<data_size_t> leaf_starts(static_cast<size_t>(max_leaves), 0);
  std::vector<data_size_t> leaf_counts(static_cast<size_t>(max_leaves), 0);
  std::vector<double> leaf_sum_g(static_cast<size_t>(max_leaves), 0.0);
  std::vector<double> leaf_sum_h(static_cast<size_t>(max_leaves), 0.0);
  std::vector<double> leaf_parent_out(static_cast<size_t>(max_leaves), 0.0);
  std::vector<uint64_t> node_keys(static_cast<size_t>(max_leaves), 0ULL);
  std::vector<WideSplitCand> leaf_best(static_cast<size_t>(max_leaves));
  for (auto& b : leaf_best) {
    b.gain = -1e300;
    b.valid = 0u;
  }

  leaf_starts[0] = 0;
  leaf_counts[0] = n_used;
  leaf_sum_g[0] = root_g;
  leaf_sum_h[0] = root_h;
  const double root_out = calc_leaf_out(root_g, root_h, static_cast<int32_t>(n_used), 0.0, false);
  leaf_parent_out[0] = root_out;
  if (use_keyed_bynode) {
    node_keys[0] = col_sampler->level_sampling()
                       ? col_sampler->node_key(0)
                       : ColSampler::MixKey(bynode_tree_id ^ 0x3C6EF372FE94F82BULL);
  }
  tree->AsConstantTree(root_out, n_used);

  std::vector<int32_t> pending_leaves = {0};
  std::vector<int> feat_list_scratch;
  std::vector<int32_t> h_pair_leaf_slot;
  std::vector<int32_t> h_pair_feat;
  std::vector<int32_t> h_leaf_pair_offsets;
  std::vector<data_size_t> h_act_starts;
  std::vector<data_size_t> h_act_counts;
  std::vector<double> h_act_g;
  std::vector<double> h_act_h;
  std::vector<double> h_act_pout;
  std::vector<uint64_t> h_pair_offsets;

  const uint32_t tree_et_seed =
      static_cast<uint32_t>(config_->extra_seed) ^ (++extra_trees_seed_counter_ * 0x9E3779B9u);

  for (int split_idx = 0; split_idx < max_leaves - 1; ++split_idx) {
    // 1. Evaluate all newly created pending leaves (1 at root, 2 after each split) on GPU using
    //    strictly their mtry sampled features.
    if (!pending_leaves.empty()) {
      const int64_t min_data_to_split = 2 * static_cast<int64_t>(config_->min_data_in_leaf);
      const bool skip_unsplit_pair = col_sampler->has_custom_bynode_sampling();
      bool pair_splittable = !skip_unsplit_pair;
      if (skip_unsplit_pair) {
        for (int32_t lid : pending_leaves) {
          const bool depth_ok = !(config_->max_depth > 0 && tree->leaf_depth(lid) >= config_->max_depth);
          const bool count_ok = static_cast<int64_t>(leaf_counts[static_cast<size_t>(lid)]) >= min_data_to_split;
          if (depth_ok && count_ok) {
            pair_splittable = true;
            break;
          }
        }
      }
      std::vector<int32_t> eval_leaves;
      std::vector<std::vector<int>> eval_feats;
      if (pair_splittable) {
        for (int32_t lid : pending_leaves) {
          const bool depth_ok = !(config_->max_depth > 0 && tree->leaf_depth(lid) >= config_->max_depth);
          const bool count_ok = static_cast<int64_t>(leaf_counts[static_cast<size_t>(lid)]) >= min_data_to_split;
          if (!use_keyed_bynode) {
            // Unkeyed sequential sampling: standard CUDA (level_bynode_masks:off) draws for every
            // child pair, while custom bio sampling matches CPU's BeforeFindBestSplit gate above.
            col_sampler->GetByNodeFeatureList(tree.get(), lid, &feat_list_scratch, nullptr);
            if (depth_ok && count_ok) {
              eval_leaves.push_back(lid);
              eval_feats.push_back(feat_list_scratch);
            }
          } else if (depth_ok && count_ok) {
            eval_leaves.push_back(lid);
          }
        }
      }
      pending_leaves.clear();

      if (!eval_leaves.empty()) {
        const int32_t n_act = static_cast<int32_t>(eval_leaves.size());
        h_pair_leaf_slot.clear();
        h_pair_feat.clear();
        h_leaf_pair_offsets.assign(static_cast<size_t>(n_act) + 1, 0);
        h_act_starts.resize(static_cast<size_t>(n_act));
        h_act_counts.resize(static_cast<size_t>(n_act));
        h_act_g.resize(static_cast<size_t>(n_act));
        h_act_h.resize(static_cast<size_t>(n_act));
        h_act_pout.resize(static_cast<size_t>(n_act));

        for (int32_t s = 0; s < n_act; ++s) {
          const int32_t lid = eval_leaves[static_cast<size_t>(s)];
          h_act_starts[static_cast<size_t>(s)] = leaf_starts[static_cast<size_t>(lid)];
          h_act_counts[static_cast<size_t>(s)] = leaf_counts[static_cast<size_t>(lid)];
          h_act_g[static_cast<size_t>(s)] = leaf_sum_g[static_cast<size_t>(lid)];
          h_act_h[static_cast<size_t>(s)] = leaf_sum_h[static_cast<size_t>(lid)];
          h_act_pout[static_cast<size_t>(s)] = leaf_parent_out[static_cast<size_t>(lid)];
          const std::vector<int>* feats_ptr = nullptr;
          if (use_keyed_bynode) {
            col_sampler->GetByNodeKeyed(
                node_keys[static_cast<size_t>(lid)], nullptr, &feat_list_scratch,
                col_sampler->level_sampling() ? col_sampler->node_depth(lid) : 0);
            feats_ptr = &feat_list_scratch;
          } else {
            feats_ptr = &eval_feats[static_cast<size_t>(s)];
          }
          for (int f : *feats_ptr) {
            h_pair_leaf_slot.push_back(s);
            h_pair_feat.push_back(static_cast<int32_t>(f));
          }
          h_leaf_pair_offsets[static_cast<size_t>(s + 1)] =
              static_cast<int32_t>(h_pair_feat.size());
        }

        const int32_t total_pairs = static_cast<int32_t>(h_pair_feat.size());
        if (total_pairs > 0) {
          if (streaming_mode_) {
            PrepareStreamingBatch(h_pair_feat, &h_pair_offsets);
          }
          auto ensure_cap = [](auto* vec, size_t n) {
            if (vec->Size() < n) vec->Resize(n);
          };
          ensure_cap(&d_pair_leaf_slot_, static_cast<size_t>(total_pairs));
          ensure_cap(&d_pair_feat_, static_cast<size_t>(total_pairs));
          ensure_cap(&d_active_starts_, static_cast<size_t>(n_act));
          ensure_cap(&d_active_counts_, static_cast<size_t>(n_act));
          ensure_cap(&d_active_sum_g_, static_cast<size_t>(n_act));
          ensure_cap(&d_active_sum_h_, static_cast<size_t>(n_act));
          ensure_cap(&d_active_parent_out_, static_cast<size_t>(n_act));
          ensure_cap(&d_leaf_pair_offsets_, static_cast<size_t>(n_act + 1));
          ensure_cap(&d_cands_, static_cast<size_t>(total_pairs));
          ensure_cap(&d_best_, static_cast<size_t>(n_act));

          CopyFromHostToCUDADevice<int32_t>(d_pair_leaf_slot_.RawData(), h_pair_leaf_slot.data(),
                                            static_cast<size_t>(total_pairs), __FILE__, __LINE__);
          CopyFromHostToCUDADevice<int32_t>(d_pair_feat_.RawData(), h_pair_feat.data(),
                                            static_cast<size_t>(total_pairs), __FILE__, __LINE__);
          CopyFromHostToCUDADevice<data_size_t>(d_active_starts_.RawData(), h_act_starts.data(),
                                                static_cast<size_t>(n_act), __FILE__, __LINE__);
          CopyFromHostToCUDADevice<data_size_t>(d_active_counts_.RawData(), h_act_counts.data(),
                                                static_cast<size_t>(n_act), __FILE__, __LINE__);
          CopyFromHostToCUDADevice<double>(d_active_sum_g_.RawData(), h_act_g.data(),
                                           static_cast<size_t>(n_act), __FILE__, __LINE__);
          CopyFromHostToCUDADevice<double>(d_active_sum_h_.RawData(), h_act_h.data(),
                                           static_cast<size_t>(n_act), __FILE__, __LINE__);
          CopyFromHostToCUDADevice<double>(d_active_parent_out_.RawData(), h_act_pout.data(),
                                           static_cast<size_t>(n_act), __FILE__, __LINE__);
          CopyFromHostToCUDADevice<int32_t>(d_leaf_pair_offsets_.RawData(), h_leaf_pair_offsets.data(),
                                            static_cast<size_t>(n_act + 1), __FILE__, __LINE__);

          const uint8_t* slab_ptr = streaming_mode_ ? d_staged_cols_.RawData()
                                                    : d_resident_cols_.RawData();
          const uint64_t* pair_off_ptr = streaming_mode_ ? d_pair_col_offsets_.RawData() : nullptr;

#ifndef SCORE_T_USE_DOUBLE
          if (use_nq_fixed) {
            WideHistAndSplitKernel<true><<<static_cast<unsigned>(total_pairs), kWideBlock>>>(
                slab_ptr, pair_off_ptr, d_feat_meta_.RawData(),
                d_gradients_.RawData(), d_hessians_.RawData(), d_data_indices_.RawData(),
                d_pair_leaf_slot_.RawData(), d_pair_feat_.RawData(),
                d_active_starts_.RawData(), d_active_counts_.RawData(),
                d_active_sum_g_.RawData(), d_active_sum_h_.RawData(), d_active_parent_out_.RawData(),
                total_pairs, config_->min_data_in_leaf, config_->min_sum_hessian_in_leaf,
                config_->min_gain_to_split, config_->lambda_l1, config_->lambda_l2,
                config_->max_delta_step, config_->path_smooth,
                config_->extra_trees ? 1 : 0, tree_et_seed ^ static_cast<uint32_t>(split_idx),
                nq_exp_g, nq_exp_h, nq_inv_g, nq_inv_h,
                d_cands_.RawData());
          } else {
            WideHistAndSplitKernel<false><<<static_cast<unsigned>(total_pairs), kWideBlock>>>(
                slab_ptr, pair_off_ptr, d_feat_meta_.RawData(),
                d_gradients_.RawData(), d_hessians_.RawData(), d_data_indices_.RawData(),
                d_pair_leaf_slot_.RawData(), d_pair_feat_.RawData(),
                d_active_starts_.RawData(), d_active_counts_.RawData(),
                d_active_sum_g_.RawData(), d_active_sum_h_.RawData(), d_active_parent_out_.RawData(),
                total_pairs, config_->min_data_in_leaf, config_->min_sum_hessian_in_leaf,
                config_->min_gain_to_split, config_->lambda_l1, config_->lambda_l2,
                config_->max_delta_step, config_->path_smooth,
                config_->extra_trees ? 1 : 0, tree_et_seed ^ static_cast<uint32_t>(split_idx),
                0, 0, 1.0, 1.0,
                d_cands_.RawData());
          }
#else
          WideHistAndSplitKernel<false><<<static_cast<unsigned>(total_pairs), kWideBlock>>>(
              slab_ptr, pair_off_ptr, d_feat_meta_.RawData(),
              d_gradients_.RawData(), d_hessians_.RawData(), d_data_indices_.RawData(),
              d_pair_leaf_slot_.RawData(), d_pair_feat_.RawData(),
              d_active_starts_.RawData(), d_active_counts_.RawData(),
              d_active_sum_g_.RawData(), d_active_sum_h_.RawData(), d_active_parent_out_.RawData(),
              total_pairs, config_->min_data_in_leaf, config_->min_sum_hessian_in_leaf,
              config_->min_gain_to_split, config_->lambda_l1, config_->lambda_l2,
              config_->max_delta_step, config_->path_smooth,
              config_->extra_trees ? 1 : 0, tree_et_seed ^ static_cast<uint32_t>(split_idx),
              0, 0, 1.0, 1.0,
              d_cands_.RawData());
#endif
          WideReduceBestSplitKernel<<<static_cast<unsigned>(n_act), kWideBlock>>>(
              d_cands_.RawData(), d_leaf_pair_offsets_.RawData(), n_act, d_best_.RawData());
          CUDASUCCESS_OR_FATAL(cudaGetLastError());

          std::vector<WideSplitCand> h_best(static_cast<size_t>(n_act));
          CopyFromCUDADeviceToHost<WideSplitCand>(h_best.data(), d_best_.RawData(),
                                                  static_cast<size_t>(n_act), __FILE__, __LINE__);
          for (int32_t s = 0; s < n_act; ++s) {
            leaf_best[static_cast<size_t>(eval_leaves[static_cast<size_t>(s)])] =
                h_best[static_cast<size_t>(s)];
          }
        }
      }
    }

    // 2. Pick best leaf to split across all current leaves (exact best-first).
    int best_leaf = -1;
    double best_gain = -1e300;
    const int cur_num_leaves = tree->num_leaves();
    for (int l = 0; l < cur_num_leaves; ++l) {
      const auto& cand = leaf_best[static_cast<size_t>(l)];
      if (cand.valid != 0u && cand.gain > best_gain) {
        best_gain = cand.gain;
        best_leaf = l;
      }
    }
    if (best_leaf < 0) break;

    const WideSplitCand sp = leaf_best[static_cast<size_t>(best_leaf)];
    const int inner_f = sp.inner_feat;
    const int raw_f = train_data_->RealFeatureIndex(inner_f);
    const double real_thresh = train_data_->RealThreshold(inner_f, sp.threshold);
    const double parent_val = tree->LeafOutput(best_leaf);
    const double left_out = calc_leaf_out(sp.left_sum_g, sp.left_sum_h, sp.left_cnt, parent_val, true);
    const double right_out = calc_leaf_out(sp.right_sum_g, sp.right_sum_h, sp.right_cnt, parent_val, true);

    const int right_leaf = tree->Split(
        best_leaf, inner_f, raw_f, sp.threshold, real_thresh,
        left_out, right_out,
        static_cast<data_size_t>(sp.left_phys_cnt), static_cast<data_size_t>(sp.right_phys_cnt),
        sp.left_sum_h, sp.right_sum_h,
        static_cast<float>(sp.gain + config_->min_gain_to_split),
        train_data_->FeatureBinMapper(inner_f)->missing_type(),
        sp.default_left != 0u);
    col_sampler->SplitNode(best_leaf, right_leaf);
    if (use_keyed_bynode) {
      const uint64_t parent_key = node_keys[static_cast<size_t>(best_leaf)];
      node_keys[static_cast<size_t>(best_leaf)] = ColSampler::LeftChildKey(parent_key);
      node_keys[static_cast<size_t>(right_leaf)] = ColSampler::RightChildKey(parent_key);
    }

    // 3. Partition best_leaf on GPU (upload winning column alone if in streaming mode).
    const WideFeatureMeta& fmeta = h_feat_meta_[static_cast<size_t>(inner_f)];
    const uint8_t* split_col_ptr = nullptr;
    if (!streaming_mode_) {
      split_col_ptr = d_resident_cols_.RawData() + fmeta.col_byte_offset;
    } else {
      const size_t cbytes = h_col_bytes_[static_cast<size_t>(inner_f)];
      if (d_staged_cols_.Size() < cbytes) d_staged_cols_.Resize(cbytes);
      CopyFromHostToCUDADevice<uint8_t>(d_staged_cols_.RawData(),
                                        h_col_ptrs_[static_cast<size_t>(inner_f)],
                                        cbytes, __FILE__, __LINE__);
      split_col_ptr = d_staged_cols_.RawData();
    }

    const data_size_t old_start = leaf_starts[static_cast<size_t>(best_leaf)];
    const data_size_t old_count = leaf_counts[static_cast<size_t>(best_leaf)];
    WidePartitionLeafKernel<<<1, kWideBlock>>>(
        split_col_ptr, fmeta, sp.threshold, sp.default_left,
        old_start, old_count, best_leaf, right_leaf,
        d_data_indices_.RawData(), d_tmp_indices_.RawData(),
        d_data_to_leaf_.RawData(), d_part_left_cnt_.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    int32_t actual_left_cnt = 0;
    CopyFromCUDADeviceToHost<int32_t>(&actual_left_cnt, d_part_left_cnt_.RawData(), 1, __FILE__, __LINE__);

    leaf_starts[static_cast<size_t>(best_leaf)] = old_start;
    leaf_counts[static_cast<size_t>(best_leaf)] = actual_left_cnt;
    leaf_sum_g[static_cast<size_t>(best_leaf)] = sp.left_sum_g;
    leaf_sum_h[static_cast<size_t>(best_leaf)] = sp.left_sum_h;
    leaf_parent_out[static_cast<size_t>(best_leaf)] = left_out;
    leaf_best[static_cast<size_t>(best_leaf)].valid = 0u;
    leaf_best[static_cast<size_t>(best_leaf)].gain = -1e300;

    leaf_starts[static_cast<size_t>(right_leaf)] = old_start + actual_left_cnt;
    leaf_counts[static_cast<size_t>(right_leaf)] = old_count - actual_left_cnt;
    leaf_sum_g[static_cast<size_t>(right_leaf)] = sp.right_sum_g;
    leaf_sum_h[static_cast<size_t>(right_leaf)] = sp.right_sum_h;
    leaf_parent_out[static_cast<size_t>(right_leaf)] = right_out;
    leaf_best[static_cast<size_t>(right_leaf)].valid = 0u;
    leaf_best[static_cast<size_t>(right_leaf)].gain = -1e300;

    if (leaf_counts[static_cast<size_t>(best_leaf)] < leaf_counts[static_cast<size_t>(right_leaf)]) {
      pending_leaves.push_back(best_leaf);
      pending_leaves.push_back(right_leaf);
    } else {
      pending_leaves.push_back(right_leaf);
      pending_leaves.push_back(best_leaf);
    }
  }

  last_num_leaves_ = tree->num_leaves();
  h_last_leaf_starts_.assign(leaf_starts.begin(), leaf_starts.begin() + last_num_leaves_);
  h_last_leaf_counts_.assign(leaf_counts.begin(), leaf_counts.begin() + last_num_leaves_);
  h_last_data_indices_.resize(static_cast<size_t>(n_used));
  CopyFromCUDADeviceToHost<data_size_t>(h_last_data_indices_.data(), d_data_indices_.RawData(),
                                        static_cast<size_t>(n_used), __FILE__, __LINE__);
  return tree.release();
}

void CUDAWideTreeLearner::AddPredictionToScore(const Tree* tree, double* out_score,
                                               bool score_on_gpu) const {
  const int n_leaves = tree->num_leaves();
  std::vector<double> lv(static_cast<size_t>(n_leaves), 0.0);
  for (int l = 0; l < n_leaves; ++l) {
    lv[static_cast<size_t>(l)] = static_cast<double>(tree->LeafOutput(l));
  }
  const data_size_t n_used = has_bag_ ? bag_num_data_ : num_data_;
  bool out_is_device = score_on_gpu;
  if (!out_is_device && out_score != nullptr) {
    cudaPointerAttributes attr{};
    const cudaError_t qerr = cudaPointerGetAttributes(&attr, out_score);
    if (qerr == cudaSuccess &&
        (attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged)) {
      out_is_device = true;
    } else if (qerr != cudaSuccess) {
      cudaGetLastError();
    }
  }
  if (out_is_device) {
    SetCUDADevice(gpu_device_id_, __FILE__, __LINE__);
    CUDAVector<double> d_lv;
    d_lv.InitFromHostVector(lv);
    WideAddPredictionToScoreKernel<<<CUDABlockCount(n_used, kWideBlock), kWideBlock>>>(
        d_data_indices_.RawDataReadOnly(), n_used, d_data_to_leaf_.RawDataReadOnly(),
        d_lv.RawDataReadOnly(), out_score);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    SynchronizeCUDADevice(__FILE__, __LINE__);
  } else {
    for (int l = 0; l < n_leaves && l < last_num_leaves_; ++l) {
      const double v = lv[static_cast<size_t>(l)];
      const int32_t st = h_last_leaf_starts_[static_cast<size_t>(l)];
      const int32_t cnt = h_last_leaf_counts_[static_cast<size_t>(l)];
      for (int32_t i = 0; i < cnt; ++i) {
        out_score[h_last_data_indices_[static_cast<size_t>(st + i)]] += v;
      }
    }
  }
}

void LaunchRenewTreeOutputBreimanBinaryCUDA(const data_size_t* data_indices,
                                            const data_size_t* leaf_data_start,
                                            const data_size_t* leaf_num_data,
                                            const label_t* labels,
                                            const label_t* weights,
                                            const uint8_t* row_mult,
                                            int num_leaves,
                                            double safe_prior,
                                            double safe_alpha,
                                            double inv_sig,
                                            double label_w_neg,
                                            double label_w_pos,
                                            cudaStream_t stream,
                                            double* out_leaf_values);

void CUDAWideTreeLearner::RenewTreeOutputBreimanBinary(Tree* tree,
                                                       const label_t* labels,
                                                       const label_t* weights,
                                                       const uint8_t* row_mult,
                                                       const double prior,
                                                       const double alpha,
                                                       const double sigmoid,
                                                       const double label_w_neg,
                                                       const double label_w_pos,
                                                       const data_size_t total_num_data,
                                                       const data_size_t* bag_indices,
                                                       const data_size_t bag_cnt,
                                                       const uint8_t* cuda_row_mult,
                                                       const Metadata* label_metadata) const {
  if (tree == nullptr || labels == nullptr || tree->num_leaves() <= 0) {
    return;
  }
  const int n_leaves = tree->num_leaves();
  CHECK_LE(n_leaves, last_num_leaves_);
  const double safe_prior = std::min(1.0 - 1e-6, std::max(1e-6, prior));
  const double safe_alpha = std::max(0.0, alpha);
  const double inv_sig = (std::fabs(sigmoid) > kEpsilon) ? (1.0 / sigmoid) : 1.0;

  auto matches_meta = [labels, weights](const Metadata* meta) -> bool {
    return meta != nullptr && labels == meta->label() &&
           (weights == nullptr || weights == meta->weights());
  };
  const Metadata* train_meta = (train_data_ != nullptr) ? &train_data_->metadata() : nullptr;
  const Metadata* label_meta = nullptr;
  if (matches_meta(label_metadata)) {
    label_meta = label_metadata;
  } else if (matches_meta(train_meta)) {
    label_meta = train_meta;
  }
  const CUDAMetadata* cuda_meta =
      (label_meta != nullptr) ? label_meta->cuda_metadata() : nullptr;
  const label_t* d_labels = (cuda_meta != nullptr) ? cuda_meta->cuda_label() : nullptr;
  const label_t* d_weights =
      (weights != nullptr && cuda_meta != nullptr) ? cuda_meta->cuda_weights() : nullptr;
  const bool weights_ready = (weights == nullptr || d_weights != nullptr);
  const bool row_mult_ready = (row_mult == nullptr || cuda_row_mult != nullptr);

  if (d_labels != nullptr && weights_ready && row_mult_ready &&
      total_num_data == num_data_ && Network::num_machines() <= 1) {
    SetCUDADevice(gpu_device_id_, __FILE__, __LINE__);
    std::vector<data_size_t> h_starts(static_cast<size_t>(n_leaves), 0);
    std::vector<data_size_t> h_counts(static_cast<size_t>(n_leaves), 0);
    for (int l = 0; l < n_leaves; ++l) {
      h_starts[static_cast<size_t>(l)] = static_cast<data_size_t>(h_last_leaf_starts_[static_cast<size_t>(l)]);
      h_counts[static_cast<size_t>(l)] = static_cast<data_size_t>(h_last_leaf_counts_[static_cast<size_t>(l)]);
    }
    if (d_breiman_starts_.Size() < static_cast<size_t>(n_leaves)) {
      d_breiman_starts_.ResizeDiscard(static_cast<size_t>(n_leaves));
      d_breiman_counts_.ResizeDiscard(static_cast<size_t>(n_leaves));
      d_breiman_leaves_.ResizeDiscard(static_cast<size_t>(n_leaves));
    }
    CopyFromHostToCUDADevice<data_size_t>(d_breiman_starts_.RawData(), h_starts.data(),
                                          static_cast<size_t>(n_leaves), __FILE__, __LINE__);
    CopyFromHostToCUDADevice<data_size_t>(d_breiman_counts_.RawData(), h_counts.data(),
                                          static_cast<size_t>(n_leaves), __FILE__, __LINE__);
    LaunchRenewTreeOutputBreimanBinaryCUDA(
        d_data_indices_.RawDataReadOnly(),
        d_breiman_starts_.RawDataReadOnly(),
        d_breiman_counts_.RawDataReadOnly(),
        d_labels, d_weights, cuda_row_mult, n_leaves,
        safe_prior, safe_alpha, inv_sig, label_w_neg, label_w_pos,
        nullptr, d_breiman_leaves_.RawData());
    std::vector<double> h_vals(static_cast<size_t>(n_leaves), 0.0);
    CopyFromCUDADeviceToHost<double>(h_vals.data(), d_breiman_leaves_.RawDataReadOnly(),
                                     static_cast<size_t>(n_leaves), __FILE__, __LINE__);
    for (int l = 0; l < n_leaves; ++l) {
      tree->SetLeafOutput(l, h_vals[static_cast<size_t>(l)]);
    }
    return;
  }

  if (!warned_host_breiman_fallback_) {
    warned_host_breiman_fallback_ = true;
    Log::Warning("CUDAWideTreeLearner: device metadata unavailable for Breiman leaf renewal; "
                 "falling back to host reduction.");
  }

  std::vector<uint8_t> h_row_mult_fallback;
  if (row_mult == nullptr && cuda_row_mult != nullptr && total_num_data > 0) {
    h_row_mult_fallback.resize(static_cast<size_t>(total_num_data));
    CopyFromCUDADeviceToHost<uint8_t>(h_row_mult_fallback.data(), cuda_row_mult,
                                      static_cast<size_t>(total_num_data), __FILE__, __LINE__);
    row_mult = h_row_mult_fallback.data();
  }

  const data_size_t* bag_mapper = nullptr;
  if (total_num_data != num_data_ && bag_indices != nullptr) {
    CHECK_EQ(bag_cnt, num_data_);
    bag_mapper = bag_indices;
  }

  std::vector<double> sum_wy(static_cast<size_t>(n_leaves), 0.0);
  std::vector<double> sum_w(static_cast<size_t>(n_leaves), 0.0);
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int l = 0; l < n_leaves; ++l) {
    const int32_t st = h_last_leaf_starts_[static_cast<size_t>(l)];
    const int32_t cnt = h_last_leaf_counts_[static_cast<size_t>(l)];
    double l_wy = 0.0;
    double l_w = 0.0;
    for (int32_t j = 0; j < cnt; ++j) {
      const data_size_t raw_idx = h_last_data_indices_[static_cast<size_t>(st + j)];
      const data_size_t r = (bag_mapper != nullptr) ? bag_mapper[raw_idx] : raw_idx;
      const uint8_t rm = (row_mult != nullptr) ? row_mult[r] : 1u;
      if (rm == 0u) {
        continue;
      }
      const bool is_pos = (labels[r] > 0);
      double w = (weights != nullptr) ? static_cast<double>(weights[r]) : 1.0;
      if (rm > 1u) {
        w *= static_cast<double>(rm);
      }
      w *= is_pos ? label_w_pos : label_w_neg;
      if (w <= 0.0) {
        continue;
      }
      l_w += w;
      if (is_pos) {
        l_wy += w;
      }
    }
    sum_wy[static_cast<size_t>(l)] = l_wy;
    sum_w[static_cast<size_t>(l)] = l_w;
  }
  for (int l = 0; l < n_leaves; ++l) {
    const double denom = sum_w[static_cast<size_t>(l)] + safe_alpha;
    const double p_hat =
        (denom > 0.0) ? ((sum_wy[static_cast<size_t>(l)] + safe_alpha * safe_prior) / denom) : safe_prior;
    const double p_clamped = std::min(1.0 - 1e-6, std::max(1e-6, p_hat));
    tree->SetLeafOutput(l, std::log(p_clamped / (1.0 - p_clamped)) * inv_sig);
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
