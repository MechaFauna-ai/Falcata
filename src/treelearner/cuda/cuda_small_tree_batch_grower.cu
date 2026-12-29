/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_small_tree_batch_grower.hpp"

#include <Falcata/cuda/cuda_column_data.hpp>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/falcata_plan.h>
#include <Falcata/network.h>
#include <Falcata/tree_split_math.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include "cuda_nonquant_fixed.cuh"
#include "cuda_round_int.cuh"

namespace Falcata {

namespace {

constexpr int kSmallBlock = 256;
constexpr int kSmallWarps = kSmallBlock / 32;  // 8 warps per CTA

inline int SmallCtz32(uint32_t mask) {
#if defined(_MSC_VER)
  unsigned long idx = 0;  // NOLINT(runtime/int)
  _BitScanForward(&idx, mask);
  return static_cast<int>(idx);
#else
  return __builtin_ctz(mask);
#endif
}

// ---- Device column decoder (zero host pass / zero H2D transfer when CUDAColumnData is present) ----
struct DeviceColDecodeDesc {
  const uint8_t* ptr;
  uint32_t min_bin;
  uint32_t max_bin;
  uint32_t offset;
  uint32_t most_freq_bin;
  uint8_t bit_type;
  uint8_t pad[7];
};

__global__ void DecodeDeviceColsKernel(
    const DeviceColDecodeDesc* __restrict__ descs,
    int num_features,
    data_size_t num_data,
    uint8_t* __restrict__ out_cols) {
  const int f = static_cast<int>(blockIdx.x);
  if (f >= num_features) return;
  const DeviceColDecodeDesc d = descs[f];
  uint8_t* dst = out_cols + static_cast<size_t>(f) * static_cast<size_t>(num_data);
  const uint8_t* base = d.ptr;
  const uint8_t bt = d.bit_type;

  for (data_size_t r = static_cast<data_size_t>(threadIdx.x); r < num_data; r += kSmallBlock) {
    uint32_t bin = 0u;
    if (bt == 8u) {
      bin = static_cast<uint32_t>(base[r]);
    } else if (bt == kBit1ColumnBitType) {
      bin = static_cast<uint32_t>((base[r >> 3] >> (r & 7)) & 0x1u);
    } else if (bt == kBit2ColumnBitType) {
      bin = static_cast<uint32_t>((base[r >> 2] >> ((r & 3) << 1)) & 0x3u);
    } else if (bt == kNibbleColumnBitType) {
      bin = static_cast<uint32_t>((base[r >> 1] >> ((r & 1) << 2)) & 0xfu);
    } else if (bt == kSparse8ColumnBitType || bt == kSparse16ColumnBitType || bt == kSparse32ColumnBitType) {
      bin = ReadCUDASparseColumnBinByType(base, bt, r);
    } else if (bt == 16u) {
      bin = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(base)[r]);
    } else {
      bin = reinterpret_cast<const uint32_t*>(base)[r];
    }
    if (bin >= d.min_bin && bin <= d.max_bin) {
      bin = bin - d.min_bin + d.offset;
    } else {
      bin = d.most_freq_bin;
    }
    dst[r] = static_cast<uint8_t>(bin);
  }
}

// ---- Device math & RNG helpers ----

__device__ __forceinline__ uint64_t SmallMixKey(uint64_t z) {
  z += 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t SmallLeftChildKey(uint64_t parent) {
  return SmallMixKey(parent ^ 0x6A09E667F3BCC908ULL);
}

__device__ __forceinline__ uint64_t SmallRightChildKey(uint64_t parent) {
  return SmallMixKey(parent ^ 0xBB67AE8584CAA73BULL);
}

__device__ __forceinline__ double SmallLeafGain(double sum_g, double sum_h, int32_t cnt,
                                                double l1, double l2, double max_delta,
                                                double path_smooth, double parent_out) {
  const double denom = sum_h + l2;
  if (!(denom > 0.0)) return 0.0;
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

__device__ __forceinline__ double SmallLeafGainGivenOutput(double sum_g, double sum_h,
                                                           double l1, double l2, double output) {
  const double denom = sum_h + l2;
  if (!(denom > 0.0)) return 0.0;
  return SplitGainMath::LeafGainGivenOutput<true, double>(sum_g, sum_h, l1, l2, output);
}

__device__ __forceinline__ double SmallCalcLeafOutput(double sum_g, double sum_h, int32_t cnt,
                                                      double l1, double l2, double max_delta,
                                                      double path_smooth, double parent_out,
                                                      bool use_smoothing) {
  const double denom = sum_h + l2;
  if (!(denom > 0.0)) return 0.0;
  if (use_smoothing && path_smooth > kEpsilon && cnt > 0) {
    return SplitGainMath::CalculateLeafOutput<true, true, true, double>(
        sum_g, sum_h, l1, l2, max_delta, path_smooth, static_cast<data_size_t>(cnt), parent_out);
  }
  return SplitGainMath::CalculateLeafOutput<true, true, false, double>(
      sum_g, sum_h, l1, l2, max_delta, 0.0, static_cast<data_size_t>(cnt), 0.0);
}

__device__ __forceinline__ int SmallComputeFixedExpDevice(double absmax, data_size_t num_rows) {
  if (!(absmax > 0.0) || !isfinite(absmax)) {
    return 0;
  }
  int e = 0;
  frexp(absmax, &e);
  int lg_n = 0;
  const int64_t n = (num_rows > 1) ? static_cast<int64_t>(num_rows) : int64_t{1};
  while (lg_n < 62 && (int64_t{1} << lg_n) < n) {
    ++lg_n;
  }
  return 62 - e - lg_n;
}

__device__ __forceinline__ bool IsBetterCand(const CUDASmallTreeBatchGrower::SplitCand& a,
                                             const CUDASmallTreeBatchGrower::SplitCand& b) {
  if (a.valid == 0u) return false;
  if (b.valid == 0u) return true;
  if (a.gain != b.gain) return a.gain > b.gain;
  if (a.real_feat != b.real_feat) return a.real_feat < b.real_feat;
  if (a.threshold != b.threshold) return a.threshold < b.threshold;
  return a.default_left > b.default_left;
}

// ---- Warp primitives (register sort & prefix scan) ----

__device__ __forceinline__ void WarpBitonicSort32Asc(uint32_t* key, int lane) {
  uint32_t k = *key;
#pragma unroll
  for (int size = 2; size <= 32; size <<= 1) {
    const bool dir = ((lane & size) != 0);
#pragma unroll
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, k, stride);
      const bool up = ((lane & stride) == 0) ^ dir;
      if (up ? (k > other) : (k < other)) k = other;
    }
  }
  *key = k;
}

__device__ __forceinline__ void WarpBitonicSort32Desc(uint32_t* key, int lane) {
  uint32_t k = *key;
#pragma unroll
  for (int size = 2; size <= 32; size <<= 1) {
    const bool dir = ((lane & size) != 0);
#pragma unroll
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, k, stride);
      const bool up = ((lane & stride) == 0) ^ dir;
      if (up ? (k < other) : (k > other)) k = other;
    }
  }
  *key = k;
}

__device__ __forceinline__ void WarpBitonicMerge32Asc(uint32_t* key, int lane) {
  uint32_t k = *key;
#pragma unroll
  for (int stride = 16; stride > 0; stride >>= 1) {
    const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, k, stride);
    const bool up = ((lane & stride) == 0);
    if (up ? (k > other) : (k < other)) k = other;
  }
  *key = k;
}

__device__ __forceinline__ double WarpInclusiveScanDouble(double val, int lane) {
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const double up = __shfl_up_sync(0xFFFFFFFFu, val, off);
    if (lane >= off) val += up;
  }
  return val;
}

__device__ __forceinline__ int32_t WarpInclusiveScanInt32(int32_t val, int lane) {
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int32_t up = __shfl_up_sync(0xFFFFFFFFu, val, off);
    if (lane >= off) val += up;
  }
  return val;
}

struct SmallHyperParams {
  int32_t max_leaves;
  int32_t max_depth;
  int32_t min_data_in_leaf;
  int32_t min_data_per_group;
  int32_t max_cat_threshold;
  int32_t max_cat_to_onehot;
  double min_sum_hessian_in_leaf;
  double min_gain_to_split;
  double lambda_l1;
  double lambda_l2;
  double max_delta_step;
  double path_smooth;
  double cat_smooth;
  double cat_l2;
};

// Tie-break key within a single numerical feature matching FeatureHistogram scan order:
// REVERSE (default_left=1) runs high-to-low bin first (larger threshold wins on tie);
// FORWARD (default_left=0) runs low-to-high bin second (smaller threshold wins on tie).
__device__ __forceinline__ uint32_t NumThresholdTieKey(uint8_t dl, uint32_t th) {
  return (static_cast<uint32_t>(dl) << 9) | (dl ? th : (511u - th));
}

__device__ __forceinline__ void WarpReduceBestNumSplit(
    bool has_cand, double gain, uint32_t tie_key,
    uint32_t th, uint8_t dl,
    double lg, double lh_eps, int32_t lc_eff, int32_t lc_phys,
    double sum_g, double sum_h_eps, int32_t n_rows,
    double parent_out, int32_t inner_feat, int32_t real_feat,
    const SmallHyperParams& hp,
    CUDASmallTreeBatchGrower::SplitCand* out_best, int lane) {
  int best_lane = has_cand ? lane : -1;
  double bg = has_cand ? gain : -1e300;
  uint32_t btk = has_cand ? tie_key : 0u;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const int ol = __shfl_down_sync(0xFFFFFFFFu, best_lane, off);
    const double og = __shfl_down_sync(0xFFFFFFFFu, bg, off);
    const uint32_t otk = __shfl_down_sync(0xFFFFFFFFu, btk, off);
    if (ol >= 0 && (best_lane < 0 || og > bg || (og == bg && otk > btk))) {
      best_lane = ol;
      bg = og;
      btk = otk;
    }
  }
  const int win = __shfl_sync(0xFFFFFFFFu, best_lane, 0);
  if (win < 0) return;

  const uint32_t w_th = __shfl_sync(0xFFFFFFFFu, th, win);
  const uint32_t w_dl = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(dl), win);
  const double w_lg = __shfl_sync(0xFFFFFFFFu, lg, win);
  const double w_lh = __shfl_sync(0xFFFFFFFFu, lh_eps, win);
  const int32_t w_lce = __shfl_sync(0xFFFFFFFFu, lc_eff, win);
  const int32_t w_lcp = __shfl_sync(0xFFFFFFFFu, lc_phys, win);
  const double w_gain = __shfl_sync(0xFFFFFFFFu, bg, 0);

  if (lane == 0) {
    CUDASmallTreeBatchGrower::SplitCand cand;
    cand.valid = 1u;
    cand.gain = w_gain;
    cand.left_sum_g = w_lg;
    cand.left_sum_h = w_lh - kEpsilon;
    cand.right_sum_g = sum_g - w_lg;
    cand.right_sum_h = (sum_h_eps - w_lh) - kEpsilon;
    cand.left_eff_cnt = w_lce;
    cand.right_eff_cnt = n_rows - w_lce;
    cand.left_phys_cnt = w_lcp;
    cand.right_phys_cnt = n_rows - w_lcp;
    cand.left_out = SmallCalcLeafOutput(
        cand.left_sum_g, w_lh, w_lce,
        hp.lambda_l1, hp.lambda_l2, hp.max_delta_step, hp.path_smooth, parent_out, true);
    cand.right_out = SmallCalcLeafOutput(
        cand.right_sum_g, sum_h_eps - w_lh, n_rows - w_lce,
        hp.lambda_l1, hp.lambda_l2, hp.max_delta_step, hp.path_smooth, parent_out, true);
    cand.inner_feat = inner_feat;
    cand.real_feat = real_feat;
    cand.threshold = w_th;
    cand.default_left = static_cast<uint8_t>(w_dl);
    cand.is_categorical = 0u;
    cand.pad = 0u;
    if (IsBetterCand(cand, *out_best)) {
      *out_best = cand;
    }
  }
}

// ---- Fast Path A: Numerical feature (MissingType::None or NaN), 2 <= n <= 32, 100% warp registers ----
__device__ void EvalNumFeatureWarp32(
    const uint8_t* __restrict__ col_ptr,
    const CUDASmallTreeBatchGrower::FeatMeta& meta,
    int32_t inner_feat,
    const data_size_t* __restrict__ s_node_rows,
    const double* __restrict__ s_node_g,
    const double* __restrict__ s_node_h,
    int32_t n_rows,
    double sum_g,
    double sum_h_eps,
    double cnt_factor,
    double parent_out,
    double parent_gain,
    const SmallHyperParams& hp,
    CUDASmallTreeBatchGrower::SplitCand* warp_best,
    int lane) {
  if (meta.num_bin < 2u || !(meta.gain_weight > 0.0)) return;
  const bool has_na_bin = (meta.missing_type == 2u);
  const uint32_t na_bin = static_cast<uint32_t>(meta.num_bin) - 1u;

  const bool active = (lane < n_rows);
  const uint32_t raw_b = active ? static_cast<uint32_t>(col_ptr[s_node_rows[lane]]) : 256u;

  const uint32_t na_mask = __ballot_sync(0xFFFFFFFFu, active && has_na_bin && raw_b == na_bin);
  const int32_t na_cnt = __popc(na_mask);
  const int32_t n_fin = n_rows - na_cnt;
  if (n_fin <= 0) return;

  const uint32_t fin_mask = __ballot_sync(0xFFFFFFFFu, active && (!has_na_bin || raw_b != na_bin));
  const int first_fin = __ffs(fin_mask) - 1;
  const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, raw_b, first_fin);
  const uint32_t diff_mask =
      __ballot_sync(0xFFFFFFFFu, active && (!has_na_bin || raw_b != na_bin) && raw_b != b0);
  if (diff_mask == 0u && na_cnt == 0) return;

  uint32_t key = active ? ((raw_b << 5) | static_cast<uint32_t>(lane)) : 0xFFFFFFFFu;
  WarpBitonicSort32Asc(&key, lane);

  const uint32_t sbin = (lane < n_rows) ? (key >> 5) : 256u;
  const int32_t sloc = static_cast<int32_t>(key & 31u);
  const double mg = (lane < n_rows) ? s_node_g[sloc] : 0.0;
  const double mh = (lane < n_rows) ? s_node_h[sloc] : 0.0;

  const double pg = WarpInclusiveScanDouble(mg, lane);
  const double ph = WarpInclusiveScanDouble(mh, lane);
  uint32_t next_sbin = __shfl_down_sync(0xFFFFFFFFu, sbin, 1);
  if (lane == 31) next_sbin = 256u;

  const bool is_fin_boundary = (lane < n_fin) && (lane == n_fin - 1 || sbin < next_sbin);
  const uint32_t bmask = __ballot_sync(0xFFFFFFFFu, is_fin_boundary);
  const uint32_t below = bmask & ((lane == 0) ? 0u : ((1u << lane) - 1u));
  const int prev_b = (below == 0u) ? -1 : (31 - static_cast<int>(__clz(static_cast<int>(below))));
  const int prev_b_idx = (prev_b >= 0) ? prev_b : 0;
  const double shfl_pg = __shfl_sync(0xFFFFFFFFu, pg, prev_b_idx);
  const double shfl_ph = __shfl_sync(0xFFFFFFFFu, ph, prev_b_idx);
  const double prev_pg = (prev_b >= 0) ? shfl_pg : 0.0;
  const double prev_ph = (prev_b >= 0) ? shfl_ph : 0.0;
  const double bin_g = is_fin_boundary ? (pg - prev_pg) : 0.0;
  const double bin_h = is_fin_boundary ? (ph - prev_ph) : 0.0;
  const int32_t bin_eff = (is_fin_boundary && (bin_g != 0.0 || bin_h != 0.0))
                              ? static_cast<int32_t>(CUDARoundInt(bin_h * cnt_factor))
                              : 0;
  const int32_t pref_eff = WarpInclusiveScanInt32(bin_eff, lane);

  const double fin_tot_g = __shfl_sync(0xFFFFFFFFu, pg, n_fin - 1);
  const double fin_tot_h = __shfl_sync(0xFFFFFFFFu, ph, n_fin - 1);
  const int32_t fin_tot_eff = __shfl_sync(0xFFFFFFFFu, pref_eff, n_fin - 1);

  // When most_freq_bin == 0 (offset == 1), FeatureHistogram derives bin 0's effective count as
  // n_rows - sum_{b >= 1} RoundInt(h_b * cnt_factor) in forward scans.
  int32_t fwd_eff_delta = 0;
  if (has_na_bin && na_cnt > 0 && meta.mfb_is_zero != 0u) {
    const uint32_t bin0_bmask = __ballot_sync(0xFFFFFFFFu, is_fin_boundary && sbin == 0u);
    const int b0_lane = (bin0_bmask != 0u) ? (__ffs(bin0_bmask) - 1) : 0;
    const int32_t shfl_b0_eff = __shfl_sync(0xFFFFFFFFu, bin_eff, b0_lane);
    const int32_t bin0_eff_rounded = (bin0_bmask != 0u) ? shfl_b0_eff : 0;
    const int32_t non_zero_fin_eff = fin_tot_eff - bin0_eff_rounded;
    const double na_g = sum_g - fin_tot_g;
    const double na_h = (sum_h_eps - 2.0 * kEpsilon) - fin_tot_h;
    const int32_t na_eff = (na_g != 0.0 || na_h != 0.0)
                               ? static_cast<int32_t>(CUDARoundInt(na_h * cnt_factor))
                               : 0;
    const int32_t bin0_eff_true = n_rows - (non_zero_fin_eff + na_eff);
    fwd_eff_delta = bin0_eff_true - bin0_eff_rounded;
  }

  bool best_ok = false;
  double best_g = -1e300;
  uint32_t best_tk = 0u;
  uint32_t best_th = 0u;
  uint8_t best_dl = 1u;
  double best_lg = 0.0;
  double best_lh = 0.0;
  int32_t best_lce = 0;
  int32_t best_lcp = 0;

  auto try_eval = [&](uint32_t th, uint8_t dl, double lg, double lh_eps, int32_t lc_eff, int32_t lc_phys) {
    const int32_t rc_eff = n_rows - lc_eff;
    const int32_t rc_phys = n_rows - lc_phys;
    if (lc_eff < hp.min_data_in_leaf || rc_eff < hp.min_data_in_leaf || lc_phys <= 0 || rc_phys <= 0) return;
    const double rg = sum_g - lg;
    const double rh_eps = sum_h_eps - lh_eps;
    if (lh_eps < hp.min_sum_hessian_in_leaf || rh_eps < hp.min_sum_hessian_in_leaf) return;
    const double raw_gain =
        SmallLeafGain(lg, lh_eps, lc_eff, hp.lambda_l1, hp.lambda_l2, hp.max_delta_step, hp.path_smooth, parent_out) +
        SmallLeafGain(rg, rh_eps, rc_eff, hp.lambda_l1, hp.lambda_l2, hp.max_delta_step, hp.path_smooth, parent_out) -
        parent_gain;
    const double shifted = raw_gain - hp.min_gain_to_split;
    if (shifted > 0.0) {
      const double gain = shifted * meta.gain_weight;
      const uint32_t tk = NumThresholdTieKey(dl, th);
      if (!best_ok || gain > best_g || (gain == best_g && tk > best_tk)) {
        best_ok = true;
        best_g = gain;
        best_tk = tk;
        best_th = th;
        best_dl = dl;
        best_lg = lg;
        best_lh = lh_eps;
        best_lce = lc_eff;
        best_lcp = lc_phys;
      }
    }
  };

  // Pass 1a: Leading reverse NaN-left split when bin 0 is empty and NaNs exist (all NaNs left, all finite right).
  if (lane == 0 && has_na_bin && na_cnt > 0 && sbin > 0u) {
    const double rh_eps = fin_tot_h + kEpsilon;
    try_eval(sbin - 1u, 1u, sum_g - fin_tot_g, sum_h_eps - rh_eps, n_rows - fin_tot_eff, na_cnt);
  }

  // Pass 1b: REVERSE (default_left = 1), strictly interior finite boundaries (lane < n_fin - 1).
  if (is_fin_boundary && lane < n_fin - 1) {
    const uint32_t th = next_sbin - 1u;
    const double rg = fin_tot_g - pg;
    const double rh_eps = (fin_tot_h - ph) + kEpsilon;
    const int32_t rc_eff = fin_tot_eff - pref_eff;
    const int32_t rc_phys = n_fin - (lane + 1);
    try_eval(th, 1u, sum_g - rg, sum_h_eps - rh_eps, n_rows - rc_eff, n_rows - rc_phys);
  }

  // Pass 2: FORWARD (default_left = 0), only when NaN rows exist (includes finite-vs-NaN at lane == n_fin - 1).
  if (has_na_bin && na_cnt > 0 && is_fin_boundary) {
    try_eval(sbin, 0u, pg, ph + kEpsilon, pref_eff + fwd_eff_delta, lane + 1);
  }

  WarpReduceBestNumSplit(
      best_ok, best_g, best_tk, best_th, best_dl,
      best_lg, best_lh, best_lce, best_lcp,
      sum_g, sum_h_eps, n_rows, parent_out, inner_feat, meta.real_feature,
      hp, warp_best, lane);
}

// ---- Fast Path B: Numerical feature (MissingType::None or NaN), 32 < n <= 64, 100% warp registers ----
__device__ void EvalNumFeatureWarp64(
    const uint8_t* __restrict__ col_ptr,
    const CUDASmallTreeBatchGrower::FeatMeta& meta,
    int32_t inner_feat,
    const data_size_t* __restrict__ s_node_rows,
    const double* __restrict__ s_node_g,
    const double* __restrict__ s_node_h,
    int32_t n_rows,
    double sum_g,
    double sum_h_eps,
    double cnt_factor,
    double parent_out,
    double parent_gain,
    const SmallHyperParams& hp,
    CUDASmallTreeBatchGrower::SplitCand* warp_best,
    int lane) {
  if (meta.num_bin < 2u || !(meta.gain_weight > 0.0)) return;
  const bool has_na_bin = (meta.missing_type == 2u);
  const uint32_t na_bin = static_cast<uint32_t>(meta.num_bin) - 1u;

  const bool act1 = (lane + 32 < n_rows);
  const uint32_t rb0 = static_cast<uint32_t>(col_ptr[s_node_rows[lane]]);
  const uint32_t rb1 = act1 ? static_cast<uint32_t>(col_ptr[s_node_rows[lane + 32]]) : 256u;

  const uint32_t na_m0 = __ballot_sync(0xFFFFFFFFu, has_na_bin && rb0 == na_bin);
  const uint32_t na_m1 = __ballot_sync(0xFFFFFFFFu, act1 && has_na_bin && rb1 == na_bin);
  const int32_t na_cnt = __popc(na_m0) + __popc(na_m1);
  const int32_t n_fin = n_rows - na_cnt;
  if (n_fin <= 0) return;

  const uint32_t fm0 = __ballot_sync(0xFFFFFFFFu, !has_na_bin || rb0 != na_bin);
  const uint32_t fm1 = __ballot_sync(0xFFFFFFFFu, act1 && (!has_na_bin || rb1 != na_bin));
  uint32_t b0_ref = 0u;
  if (fm0 != 0u) {
    b0_ref = __shfl_sync(0xFFFFFFFFu, rb0, __ffs(fm0) - 1);
  } else {
    b0_ref = __shfl_sync(0xFFFFFFFFu, rb1, __ffs(fm1) - 1);
  }
  const uint32_t dm0 = __ballot_sync(0xFFFFFFFFu, (!has_na_bin || rb0 != na_bin) && rb0 != b0_ref);
  const uint32_t dm1 = __ballot_sync(0xFFFFFFFFu, act1 && (!has_na_bin || rb1 != na_bin) && rb1 != b0_ref);
  if ((dm0 | dm1) == 0u && na_cnt == 0) return;

  // 64-element warp bitonic sort in registers.
  uint32_t k0 = (rb0 << 6) | static_cast<uint32_t>(lane);
  uint32_t k1 = act1 ? ((rb1 << 6) | static_cast<uint32_t>(lane + 32)) : 0xFFFFFFFFu;
  WarpBitonicSort32Asc(&k0, lane);
  WarpBitonicSort32Desc(&k1, lane);
  if (k0 > k1) {
    const uint32_t tmp = k0;
    k0 = k1;
    k1 = tmp;
  }
  WarpBitonicMerge32Asc(&k0, lane);
  WarpBitonicMerge32Asc(&k1, lane);

  const uint32_t sb0 = k0 >> 6;
  const int32_t sl0 = static_cast<int32_t>(k0 & 63u);
  const uint32_t sb1 = (lane + 32 < n_rows) ? (k1 >> 6) : 256u;
  const int32_t sl1 = static_cast<int32_t>(k1 & 63u);

  const double mg0 = s_node_g[sl0];
  const double mh0 = s_node_h[sl0];
  const double mg1 = (lane + 32 < n_rows) ? s_node_g[sl1] : 0.0;
  const double mh1 = (lane + 32 < n_rows) ? s_node_h[sl1] : 0.0;

  const double pg0 = WarpInclusiveScanDouble(mg0, lane);
  const double ph0 = WarpInclusiveScanDouble(mh0, lane);
  const double tot_g0 = __shfl_sync(0xFFFFFFFFu, pg0, 31);
  const double tot_h0 = __shfl_sync(0xFFFFFFFFu, ph0, 31);
  const double pg1 = tot_g0 + WarpInclusiveScanDouble(mg1, lane);
  const double ph1 = tot_h0 + WarpInclusiveScanDouble(mh1, lane);

  uint32_t next_sb0 = __shfl_down_sync(0xFFFFFFFFu, sb0, 1);
  const uint32_t sb1_lane0 = __shfl_sync(0xFFFFFFFFu, sb1, 0);
  if (lane == 31) next_sb0 = sb1_lane0;
  uint32_t next_sb1 = __shfl_down_sync(0xFFFFFFFFu, sb1, 1);
  if (lane == 31) next_sb1 = 256u;

  const bool is_fb0 = (lane < n_fin) && (lane == n_fin - 1 || sb0 < next_sb0);
  const bool is_fb1 = (lane + 32 < n_fin) && (lane + 32 == n_fin - 1 || sb1 < next_sb1);

  const uint32_t bm0 = __ballot_sync(0xFFFFFFFFu, is_fb0);
  const uint32_t bm1 = __ballot_sync(0xFFFFFFFFu, is_fb1);

  // Per-bin (g, h) & exact RoundInt(bin_h * cnt_factor) for half 0.
  const uint32_t below0 = bm0 & ((lane == 0) ? 0u : ((1u << lane) - 1u));
  const int pb0 = (below0 == 0u) ? -1 : (31 - static_cast<int>(__clz(static_cast<int>(below0))));
  const int pb0_idx = (pb0 >= 0) ? pb0 : 0;
  const double shfl_pg0 = __shfl_sync(0xFFFFFFFFu, pg0, pb0_idx);
  const double shfl_ph0 = __shfl_sync(0xFFFFFFFFu, ph0, pb0_idx);
  const double ppg0 = (pb0 >= 0) ? shfl_pg0 : 0.0;
  const double pph0 = (pb0 >= 0) ? shfl_ph0 : 0.0;
  const double bg0 = is_fb0 ? (pg0 - ppg0) : 0.0;
  const double bh0 = is_fb0 ? (ph0 - pph0) : 0.0;
  const int32_t be0 = (is_fb0 && (bg0 != 0.0 || bh0 != 0.0))
                          ? static_cast<int32_t>(CUDARoundInt(bh0 * cnt_factor))
                          : 0;
  const int32_t pe0 = WarpInclusiveScanInt32(be0, lane);
  const int32_t tot_e0 = __shfl_sync(0xFFFFFFFFu, pe0, 31);

  // Per-bin (g, h) & exact RoundInt(bin_h * cnt_factor) for half 1.
  const uint32_t below1 = bm1 & ((lane == 0) ? 0u : ((1u << lane) - 1u));
  const int pb1 = (below1 == 0u) ? -1 : (31 - static_cast<int>(__clz(static_cast<int>(below1))));
  const int last_bm0 = (bm0 == 0u) ? -1 : (31 - static_cast<int>(__clz(static_cast<int>(bm0))));
  const int last_bm0_idx = (last_bm0 >= 0) ? last_bm0 : 0;
  const int pb1_idx = (pb1 >= 0) ? pb1 : 0;
  const double shfl_pg1_0 = __shfl_sync(0xFFFFFFFFu, pg0, last_bm0_idx);
  const double shfl_ph1_0 = __shfl_sync(0xFFFFFFFFu, ph0, last_bm0_idx);
  const double shfl_pg1_1 = __shfl_sync(0xFFFFFFFFu, pg1, pb1_idx);
  const double shfl_ph1_1 = __shfl_sync(0xFFFFFFFFu, ph1, pb1_idx);
  const double ppg1_from_0 = (last_bm0 >= 0) ? shfl_pg1_0 : 0.0;
  const double pph1_from_0 = (last_bm0 >= 0) ? shfl_ph1_0 : 0.0;
  const double ppg1_from_1 = (pb1 >= 0) ? shfl_pg1_1 : 0.0;
  const double pph1_from_1 = (pb1 >= 0) ? shfl_ph1_1 : 0.0;
  const double ppg1 = (pb1 >= 0) ? ppg1_from_1 : ppg1_from_0;
  const double pph1 = (pb1 >= 0) ? pph1_from_1 : pph1_from_0;
  const double bg1 = is_fb1 ? (pg1 - ppg1) : 0.0;
  const double bh1 = is_fb1 ? (ph1 - pph1) : 0.0;
  const int32_t be1 = (is_fb1 && (bg1 != 0.0 || bh1 != 0.0))
                          ? static_cast<int32_t>(CUDARoundInt(bh1 * cnt_factor))
                          : 0;
  const int32_t pe1 = tot_e0 + WarpInclusiveScanInt32(be1, lane);

  double fin_tot_g, fin_tot_h;
  int32_t fin_tot_eff;
  if (n_fin <= 32) {
    fin_tot_g = __shfl_sync(0xFFFFFFFFu, pg0, n_fin - 1);
    fin_tot_h = __shfl_sync(0xFFFFFFFFu, ph0, n_fin - 1);
    fin_tot_eff = __shfl_sync(0xFFFFFFFFu, pe0, n_fin - 1);
  } else {
    fin_tot_g = __shfl_sync(0xFFFFFFFFu, pg1, n_fin - 33);
    fin_tot_h = __shfl_sync(0xFFFFFFFFu, ph1, n_fin - 33);
    fin_tot_eff = __shfl_sync(0xFFFFFFFFu, pe1, n_fin - 33);
  }

  // mfb_is_zero forward-scan correction for bin 0 effective count.
  int32_t fwd_eff_delta = 0;
  if (has_na_bin && na_cnt > 0 && meta.mfb_is_zero != 0u) {
    const uint32_t b0_m0 = __ballot_sync(0xFFFFFFFFu, is_fb0 && sb0 == 0u);
    const uint32_t b0_m1 = __ballot_sync(0xFFFFFFFFu, is_fb1 && sb1 == 0u);
    const int idx0 = (b0_m0 != 0u) ? (__ffs(b0_m0) - 1) : 0;
    const int idx1 = (b0_m1 != 0u) ? (__ffs(b0_m1) - 1) : 0;
    const int32_t shfl0 = __shfl_sync(0xFFFFFFFFu, be0, idx0);
    const int32_t shfl1 = __shfl_sync(0xFFFFFFFFu, be1, idx1);
    const int32_t bin0_eff_rounded = (b0_m0 != 0u) ? shfl0 : ((b0_m1 != 0u) ? shfl1 : 0);
    const int32_t non_zero_fin_eff = fin_tot_eff - bin0_eff_rounded;
    const double na_g = sum_g - fin_tot_g;
    const double na_h = (sum_h_eps - 2.0 * kEpsilon) - fin_tot_h;
    const int32_t na_eff = (na_g != 0.0 || na_h != 0.0)
                               ? static_cast<int32_t>(CUDARoundInt(na_h * cnt_factor))
                               : 0;
    const int32_t bin0_eff_true = n_rows - (non_zero_fin_eff + na_eff);
    fwd_eff_delta = bin0_eff_true - bin0_eff_rounded;
  }

  bool best_ok = false;
  double best_g = -1e300;
  uint32_t best_tk = 0u;
  uint32_t best_th = 0u;
  uint8_t best_dl = 1u;
  double best_lg = 0.0;
  double best_lh = 0.0;
  int32_t best_lce = 0;
  int32_t best_lcp = 0;

  auto try_eval = [&](uint32_t th, uint8_t dl, double lg, double lh_eps, int32_t lc_eff, int32_t lc_phys) {
    const int32_t rc_eff = n_rows - lc_eff;
    const int32_t rc_phys = n_rows - lc_phys;
    if (lc_eff < hp.min_data_in_leaf || rc_eff < hp.min_data_in_leaf || lc_phys <= 0 || rc_phys <= 0) return;
    const double rg = sum_g - lg;
    const double rh_eps = sum_h_eps - lh_eps;
    if (lh_eps < hp.min_sum_hessian_in_leaf || rh_eps < hp.min_sum_hessian_in_leaf) return;
    const double raw_gain =
        SmallLeafGain(lg, lh_eps, lc_eff, hp.lambda_l1, hp.lambda_l2, hp.max_delta_step, hp.path_smooth, parent_out) +
        SmallLeafGain(rg, rh_eps, rc_eff, hp.lambda_l1, hp.lambda_l2, hp.max_delta_step, hp.path_smooth, parent_out) -
        parent_gain;
    const double shifted = raw_gain - hp.min_gain_to_split;
    if (shifted > 0.0) {
      const double gain = shifted * meta.gain_weight;
      const uint32_t tk = NumThresholdTieKey(dl, th);
      if (!best_ok || gain > best_g || (gain == best_g && tk > best_tk)) {
        best_ok = true;
        best_g = gain;
        best_tk = tk;
        best_th = th;
        best_dl = dl;
        best_lg = lg;
        best_lh = lh_eps;
        best_lce = lc_eff;
        best_lcp = lc_phys;
      }
    }
  };

  // Pass 1a: Leading reverse NaN-left split when bin 0 is empty and NaNs exist.
  if (lane == 0 && has_na_bin && na_cnt > 0 && sb0 > 0u) {
    const double rh_eps = fin_tot_h + kEpsilon;
    try_eval(sb0 - 1u, 1u, sum_g - fin_tot_g, sum_h_eps - rh_eps, n_rows - fin_tot_eff, na_cnt);
  }

  auto eval_slot = [&](int32_t pos, bool is_fb, uint32_t sb, uint32_t nsb, double pg, double ph, int32_t pe) {
    if (!is_fb) return;
    if (pos < n_fin - 1) {
      const uint32_t th = nsb - 1u;
      const double rg = fin_tot_g - pg;
      const double rh_eps = (fin_tot_h - ph) + kEpsilon;
      const int32_t rc_eff = fin_tot_eff - pe;
      const int32_t rc_phys = n_fin - (pos + 1);
      try_eval(th, 1u, sum_g - rg, sum_h_eps - rh_eps, n_rows - rc_eff, n_rows - rc_phys);
    }
    if (has_na_bin && na_cnt > 0) {
      try_eval(sb, 0u, pg, ph + kEpsilon, pe + fwd_eff_delta, pos + 1);
    }
  };

  eval_slot(lane, is_fb0, sb0, next_sb0, pg0, ph0, pe0);
  eval_slot(lane + 32, is_fb1, sb1, next_sb1, pg1, ph1, pe1);

  WarpReduceBestNumSplit(
      best_ok, best_g, best_tk, best_th, best_dl,
      best_lg, best_lh, best_lce, best_lcp,
      sum_g, sum_h_eps, n_rows, parent_out, inner_feat, meta.real_feature,
      hp, warp_best, lane);
}

// ---- Path C: Block-wide 256-bin shared-memory histogram + 256-thread parallel split scan ----
template <bool DETERMINISTIC, bool HAS_CAT>
__device__ void EvalFeatureHistBlock(
    const uint8_t* __restrict__ col_ptr,
    const CUDASmallTreeBatchGrower::FeatMeta& meta,
    int32_t inner_feat,
    const data_size_t* __restrict__ rows_b,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    data_size_t start,
    int32_t n_rows,
    double sum_g,
    double sum_h_eps,
    double cnt_factor,
    double parent_out,
    double parent_gain,
    int nq_exp_g,
    int nq_exp_h,
    double nq_inv_g,
    double nq_inv_h,
    const SmallHyperParams& hp,
    double* s_g,
    double* s_h,
    int32_t* s_cnt,
    double* s_cat_ctr,
    uint16_t* s_cat_bins,
    CUDASmallTreeBatchGrower::SplitCand* s_block_best,
    int tid) {
  if (meta.num_bin < 2u || !(meta.gain_weight > 0.0)) return;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  if constexpr (DETERMINISTIC) {
#ifdef SCORE_T_USE_DOUBLE
    static_assert(!DETERMINISTIC, "EvalFeatureHistBlock<true> expects float score_t");
#else
    using cuda_ull_t = unsigned long long;  // NOLINT(runtime/int)
    cuda_ull_t* s_gq = reinterpret_cast<cuda_ull_t*>(s_g);
    cuda_ull_t* s_hq = reinterpret_cast<cuda_ull_t*>(s_h);
    s_gq[tid] = 0ULL;
    s_hq[tid] = 0ULL;
    s_cnt[tid] = 0;
    __syncthreads();

    for (int32_t i = tid; i < n_rows; i += kSmallBlock) {
      const data_size_t r = rows_b[start + i];
      const uint32_t b = static_cast<uint32_t>(col_ptr[r]);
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
#endif
  } else {
    s_g[tid] = 0.0;
    s_h[tid] = 0.0;
    s_cnt[tid] = 0;
    __syncthreads();

    for (int32_t i = tid; i < n_rows; i += kSmallBlock) {
      const data_size_t r = rows_b[start + i];
      const uint32_t b = static_cast<uint32_t>(col_ptr[r]);
      atomicAdd(&s_g[b], static_cast<double>(gradients[r]));
      atomicAdd(&s_h[b], static_cast<double>(hessians[r]));
      atomicAdd(&s_cnt[b], 1);
    }
    __syncthreads();
  }

  if (meta.is_categorical == 0u) {
    const uint32_t num_bin = static_cast<uint32_t>(meta.num_bin);
    const bool has_na_bin = (meta.missing_type == 2u);
    const uint32_t max_num_bin = has_na_bin ? (num_bin - 1u) : num_bin;
    const uint32_t na_bin = num_bin - 1u;
    const int32_t na_cnt = has_na_bin ? s_cnt[na_bin] : 0;
    const double na_g = has_na_bin ? s_g[na_bin] : 0.0;
    const double na_h = has_na_bin ? s_h[na_bin] : 0.0;
    const uint32_t ub = static_cast<uint32_t>(tid);

    if (max_num_bin < 2u && !(has_na_bin && max_num_bin >= 1u && na_cnt > 0)) {
      return;
    }

    const bool in_fin = (ub < max_num_bin);
    const double my_g = in_fin ? s_g[tid] : 0.0;
    const double my_h = in_fin ? s_h[tid] : 0.0;
    const int32_t my_c = in_fin ? s_cnt[tid] : 0;
    const int32_t my_e = (in_fin && (my_g != 0.0 || my_h != 0.0))
                             ? static_cast<int32_t>(CUDARoundInt(my_h * cnt_factor))
                             : 0;
    const int32_t next_c = (ub + 1u < max_num_bin) ? s_cnt[ub + 1u] : 0;
    const int32_t bin0_eff_rounded = (s_g[0] != 0.0 || s_h[0] != 0.0)
                                         ? static_cast<int32_t>(CUDARoundInt(s_h[0] * cnt_factor))
                                         : 0;

    // MissingType::Zero default-bin stats.
    const uint32_t def_b = static_cast<uint32_t>(meta.default_bin);
    const bool is_zero_miss = (meta.missing_type == 1u);
    const double def_g = (is_zero_miss && def_b < max_num_bin) ? s_g[def_b] : 0.0;
    const double def_h = (is_zero_miss && def_b < max_num_bin) ? s_h[def_b] : 0.0;
    const int32_t def_c = (is_zero_miss && def_b < max_num_bin) ? s_cnt[def_b] : 0;
    const int32_t def_e = (is_zero_miss && def_b < max_num_bin && (def_g != 0.0 || def_h != 0.0))
                              ? static_cast<int32_t>(CUDARoundInt(def_h * cnt_factor))
                              : 0;

    __shared__ double sw_g[kSmallWarps];
    __shared__ double sw_h[kSmallWarps];
    __shared__ int32_t sw_e[kSmallWarps];
    __shared__ int32_t sw_c[kSmallWarps];
    __shared__ uint32_t s_red_tk[kSmallBlock];

    double wg = WarpInclusiveScanDouble(my_g, lane);
    double wh = WarpInclusiveScanDouble(my_h, lane);
    int32_t we = WarpInclusiveScanInt32(my_e, lane);
    int32_t wc = WarpInclusiveScanInt32(my_c, lane);

    if (lane == 31) {
      sw_g[warp] = wg;
      sw_h[warp] = wh;
      sw_e[warp] = we;
      sw_c[warp] = wc;
    }
    __syncthreads();

    if (warp == 0) {
      double tg = (lane < kSmallWarps) ? sw_g[lane] : 0.0;
      double th = (lane < kSmallWarps) ? sw_h[lane] : 0.0;
      int32_t te = (lane < kSmallWarps) ? sw_e[lane] : 0;
      int32_t tc = (lane < kSmallWarps) ? sw_c[lane] : 0;
#pragma unroll
      for (int off = 1; off < kSmallWarps; off <<= 1) {
        const double ug = __shfl_up_sync(0xFFFFFFFFu, tg, off);
        const double uh = __shfl_up_sync(0xFFFFFFFFu, th, off);
        const int32_t up_e = __shfl_up_sync(0xFFFFFFFFu, te, off);
        const int32_t uc = __shfl_up_sync(0xFFFFFFFFu, tc, off);
        if (lane >= off) {
          tg += ug;
          th += uh;
          te += up_e;
          tc += uc;
        }
      }
      if (lane < kSmallWarps) {
        sw_g[lane] = tg;
        sw_h[lane] = th;
        sw_e[lane] = te;
        sw_c[lane] = tc;
      }
    }
    __syncthreads();

    const double woff_g = (warp > 0) ? sw_g[warp - 1] : 0.0;
    const double woff_h = (warp > 0) ? sw_h[warp - 1] : 0.0;
    const int32_t woff_e = (warp > 0) ? sw_e[warp - 1] : 0;
    const int32_t woff_c = (warp > 0) ? sw_c[warp - 1] : 0;
    const double pg = wg + woff_g;
    const double ph = wh + woff_h;
    const int32_t pe = we + woff_e;
    const int32_t pc = wc + woff_c;

    const double fin_tot_g = sw_g[kSmallWarps - 1];
    const double fin_tot_h = sw_h[kSmallWarps - 1];
    const int32_t fin_tot_e = sw_e[kSmallWarps - 1];
    const int32_t fin_tot_c = sw_c[kSmallWarps - 1];

    // mfb_is_zero forward-scan correction for bin 0 effective count.
    int32_t fwd_eff_delta = 0;
    if (meta.mfb_is_zero != 0u && (has_na_bin || (is_zero_miss && def_b != 0u))) {
      const int32_t non_zero_fin_eff = fin_tot_e - bin0_eff_rounded;
      const int32_t na_eff = (has_na_bin && na_cnt > 0 && (na_g != 0.0 || na_h != 0.0))
                                 ? static_cast<int32_t>(CUDARoundInt(na_h * cnt_factor))
                                 : 0;
      const int32_t bin0_eff_true = n_rows - (non_zero_fin_eff + na_eff);
      fwd_eff_delta = bin0_eff_true - bin0_eff_rounded;
    }

    bool my_ok = false;
    double my_gain = -1e300;
    uint32_t my_tk = 0u;
    uint8_t my_dl = 1u;
    double my_lg = 0.0;
    double my_lh = 0.0;
    int32_t my_lce = 0;
    int32_t my_lcp = 0;

    auto eval_local = [&](uint8_t dl, double lg, double lh_eps, int32_t lc_eff, int32_t lc_phys) {
      const int32_t rc_eff = n_rows - lc_eff;
      const int32_t rc_phys = n_rows - lc_phys;
      if (lc_eff < hp.min_data_in_leaf || rc_eff < hp.min_data_in_leaf || lc_phys <= 0 || rc_phys <= 0) return;
      const double rg = sum_g - lg;
      const double rh_eps = sum_h_eps - lh_eps;
      if (lh_eps < hp.min_sum_hessian_in_leaf || rh_eps < hp.min_sum_hessian_in_leaf) return;
      const double raw_gain =
          SmallLeafGain(lg, lh_eps, lc_eff, hp.lambda_l1, hp.lambda_l2, hp.max_delta_step, hp.path_smooth,
                        parent_out) +
          SmallLeafGain(rg, rh_eps, rc_eff, hp.lambda_l1, hp.lambda_l2, hp.max_delta_step, hp.path_smooth,
                        parent_out) -
          parent_gain;
      const double shifted = raw_gain - hp.min_gain_to_split;
      if (shifted > 0.0) {
        const double gain = shifted * meta.gain_weight;
        const uint32_t tk = NumThresholdTieKey(dl, ub);
        if (!my_ok || gain > my_gain || (gain == my_gain && tk > my_tk)) {
          my_ok = true;
          my_gain = gain;
          my_tk = tk;
          my_dl = dl;
          my_lg = lg;
          my_lh = lh_eps;
          my_lce = lc_eff;
          my_lcp = lc_phys;
        }
      }
    };

    if (!has_na_bin && !is_zero_miss) {
      // MissingType::None: reverse scan (default_left = 1). Skip empty bin b+1!
      if (max_num_bin >= 2u && ub + 1u < max_num_bin && next_c > 0) {
        const double rg = fin_tot_g - pg;
        const double rh_eps = (fin_tot_h - ph) + kEpsilon;
        const int32_t rc_eff = fin_tot_e - pe;
        const int32_t rc_phys = fin_tot_c - pc;
        eval_local(1u, sum_g - rg, sum_h_eps - rh_eps, n_rows - rc_eff, n_rows - rc_phys);
      }
    } else if (has_na_bin) {
      // MissingType::NaN: Pass 1 reverse (dl=1), Pass 2 forward (dl=0, includes finite-vs-NaN at max_num_bin-1).
      if (max_num_bin >= 2u && ub + 1u < max_num_bin && next_c > 0) {
        const double rg = fin_tot_g - pg;
        const double rh_eps = (fin_tot_h - ph) + kEpsilon;
        const int32_t rc_eff = fin_tot_e - pe;
        const int32_t rc_phys = fin_tot_c - pc;
        eval_local(1u, sum_g - rg, sum_h_eps - rh_eps, n_rows - rc_eff, n_rows - rc_phys);
      }
      if (na_cnt > 0 && in_fin && my_c > 0) {
        eval_local(0u, pg, ph + kEpsilon, pe + fwd_eff_delta, pc);
      }
    } else if (max_num_bin >= 2u && ub + 1u < max_num_bin) {
      // MissingType::Zero: Pass 1 reverse (def_b -> left, dl=1), Pass 2 forward (def_b -> right, dl=0).
      const bool def_on_right = (def_b > ub);
      const double rg = (fin_tot_g - pg) - (def_on_right ? def_g : 0.0);
      const double rh_eps = ((fin_tot_h - ph) - (def_on_right ? def_h : 0.0)) + kEpsilon;
      const int32_t rc_eff = (fin_tot_e - pe) - (def_on_right ? def_e : 0);
      const int32_t rc_phys = (fin_tot_c - pc) - (def_on_right ? def_c : 0);
      eval_local(1u, sum_g - rg, sum_h_eps - rh_eps, n_rows - rc_eff, n_rows - rc_phys);

      if (def_c > 0) {
        const bool def_on_left = (def_b <= ub);
        const double lg = pg - (def_on_left ? def_g : 0.0);
        const double lh_eps = (ph - (def_on_left ? def_h : 0.0)) + kEpsilon;
        const int32_t lc_eff = (pe + fwd_eff_delta) - (def_on_left ? def_e : 0);
        const int32_t lc_phys = pc - (def_on_left ? def_c : 0);
        eval_local(0u, lg, lh_eps, lc_eff, lc_phys);
      }
    }

    // Parallel block reduction across 256 threads to find winning bin.
    s_g[tid] = my_ok ? my_gain : -1e300;
    s_cnt[tid] = my_ok ? tid : -1;
    s_red_tk[tid] = my_ok ? my_tk : 0u;
    __syncthreads();

    for (int off = kSmallBlock >> 1; off > 0; off >>= 1) {
      if (tid < off) {
        const int32_t ol = s_cnt[tid + off];
        const double og = s_g[tid + off];
        const uint32_t otk = s_red_tk[tid + off];
        const int32_t ml = s_cnt[tid];
        const double mg = s_g[tid];
        const uint32_t mtk = s_red_tk[tid];
        if (ol >= 0 && (ml < 0 || og > mg || (og == mg && otk > mtk))) {
          s_cnt[tid] = ol;
          s_g[tid] = og;
          s_red_tk[tid] = otk;
        }
      }
      __syncthreads();
    }

    const int32_t win_tid = s_cnt[0];
    if (win_tid >= 0 && tid == win_tid) {
      CUDASmallTreeBatchGrower::SplitCand best;
      best.valid = 1u;
      best.gain = my_gain;
      best.left_sum_g = my_lg;
      best.left_sum_h = my_lh - kEpsilon;
      best.right_sum_g = sum_g - my_lg;
      best.right_sum_h = (sum_h_eps - my_lh) - kEpsilon;
      best.left_eff_cnt = my_lce;
      best.right_eff_cnt = n_rows - my_lce;
      best.left_phys_cnt = my_lcp;
      best.right_phys_cnt = n_rows - my_lcp;
      best.left_out = SmallCalcLeafOutput(
          my_lg, my_lh, my_lce, hp.lambda_l1, hp.lambda_l2, hp.max_delta_step, hp.path_smooth, parent_out, true);
      best.right_out = SmallCalcLeafOutput(
          best.right_sum_g, sum_h_eps - my_lh, best.right_eff_cnt, hp.lambda_l1, hp.lambda_l2, hp.max_delta_step,
          hp.path_smooth, parent_out, true);
      best.inner_feat = inner_feat;
      best.real_feat = meta.real_feature;
      best.threshold = ub;
      best.default_left = my_dl;
      best.is_categorical = 0u;
      best.pad = 0u;
      if (IsBetterCand(best, *s_block_best)) {
        *s_block_best = best;
      }
    }
    __syncthreads();
    return;
  }

  if constexpr (HAS_CAT) {
    if (tid == 0) {
      CUDASmallTreeBatchGrower::SplitCand best;
      best.valid = 0u;
      best.gain = -1e300;
      best.inner_feat = inner_feat;
      best.real_feat = meta.real_feature;
      best.threshold = 0u;
      best.default_left = 0u;
      best.is_categorical = 1u;

      // ---- Categorical feature (exact FeatureHistogram::FindBestThresholdCategoricalInner) ----
      const uint32_t num_bin = static_cast<uint32_t>(meta.num_bin);
      const double cat_parent_gain =
          (hp.path_smooth > kEpsilon)
              ? SmallLeafGainGivenOutput(sum_g, sum_h_eps, hp.lambda_l1, hp.lambda_l2, parent_out)
              : SmallLeafGain(sum_g, sum_h_eps, n_rows, hp.lambda_l1, hp.lambda_l2, hp.max_delta_step, 0.0, 0.0);
      const bool use_onehot = (static_cast<int32_t>(num_bin) <= hp.max_cat_to_onehot);
      const double l2_cat = use_onehot ? hp.lambda_l2 : (hp.lambda_l2 + hp.cat_l2);

      if (use_onehot) {
        for (uint32_t b = 1u; b < num_bin; ++b) {
          const int32_t l_phys = s_cnt[b];
          const int32_t r_phys = n_rows - l_phys;
          if (l_phys <= 0 || r_phys <= 0) continue;
          const double bg = s_g[b];
          const double bh = s_h[b];
          const int32_t lc_eff = static_cast<int32_t>(CUDARoundInt(bh * cnt_factor));
          const int32_t rc_eff = n_rows - lc_eff;
          if (lc_eff < hp.min_data_in_leaf || rc_eff < hp.min_data_in_leaf) continue;
          const double lh_eps = bh + kEpsilon;
          const double rh_eps = sum_h_eps - lh_eps;
          if (bh < hp.min_sum_hessian_in_leaf || (sum_h_eps - bh - kEpsilon) < hp.min_sum_hessian_in_leaf) continue;
          const double rg = sum_g - bg;
          const double raw_gain =
              SmallLeafGain(rg, rh_eps, rc_eff, hp.lambda_l1, l2_cat, hp.max_delta_step, hp.path_smooth, parent_out) +
              SmallLeafGain(bg, lh_eps, lc_eff, hp.lambda_l1, l2_cat, hp.max_delta_step, hp.path_smooth, parent_out) -
              cat_parent_gain;
          const double shifted = raw_gain - hp.min_gain_to_split;
          if (shifted > 0.0) {
            const double gain = shifted * meta.gain_weight;
            if (best.valid == 0u || gain > best.gain) {
              best.valid = 1u;
              best.gain = gain;
              best.left_sum_g = bg;
              best.left_sum_h = bh;
              best.right_sum_g = rg;
              best.right_sum_h = rh_eps - kEpsilon;
              best.left_eff_cnt = lc_eff;
              best.right_eff_cnt = rc_eff;
              best.left_phys_cnt = l_phys;
              best.right_phys_cnt = r_phys;
              best.left_out = SmallCalcLeafOutput(
                  bg, lh_eps, lc_eff, hp.lambda_l1, l2_cat, hp.max_delta_step, hp.path_smooth, parent_out, true);
              best.right_out = SmallCalcLeafOutput(
                  rg, rh_eps, rc_eff, hp.lambda_l1, l2_cat, hp.max_delta_step, hp.path_smooth, parent_out, true);
              best.threshold = b;
              best.default_left = 0u;
              for (int w = 0; w < 8; ++w) best.cat_bits[w] = 0u;
              best.cat_bits[b >> 5] = (1u << (b & 31u));
            }
          }
        }
      } else {
        double* ctr_vals = s_cat_ctr;
        uint16_t* ctr_bins = s_cat_bins;
        int used_bin = 0;
        for (uint32_t b = 1u; b < num_bin; ++b) {
          const double bh = s_h[b];
          if (s_cnt[b] > 0 && static_cast<double>(CUDARoundInt(bh * cnt_factor)) >= hp.cat_smooth) {
            ctr_vals[used_bin] = s_g[b] / (bh + hp.cat_smooth);
            ctr_bins[used_bin] = static_cast<uint16_t>(b);
            ++used_bin;
          }
        }
        for (int i = 1; i < used_bin; ++i) {
          const double kv = ctr_vals[i];
          const uint16_t kb = ctr_bins[i];
          const bool kv_nan = isnan(kv);
          int j = i - 1;
          while (j >= 0) {
            const double jv = ctr_vals[j];
            const bool jv_nan = isnan(jv);
            bool swap_it = false;
            if (jv_nan && !kv_nan) {
              swap_it = true;
            } else if (!jv_nan && !kv_nan) {
              swap_it = (jv > kv) || (jv == kv && ctr_bins[j] > kb);
            }
            if (!swap_it) break;
            ctr_vals[j + 1] = jv;
            ctr_bins[j + 1] = ctr_bins[j];
            --j;
          }
          ctr_vals[j + 1] = kv;
          ctr_bins[j + 1] = kb;
        }

        const int max_num_cat = min(hp.max_cat_threshold, (used_bin + 1) / 2);
        const int scan_limit = min(used_bin, max_num_cat);
        int best_cat_len = -1;
        int best_cat_dir = 1;
        const int dirs[2] = {1, -1};
        const int starts[2] = {0, used_bin - 1};
        for (int pass = 0; pass < 2; ++pass) {
          const int dir = dirs[pass];
          int pos = starts[pass];
          int32_t cnt_cur_group = 0;
          double lg = 0.0, lh = kEpsilon;
          int32_t lc_eff = 0, lc_phys = 0;
          for (int i = 0; i < scan_limit; ++i) {
            const uint32_t b = ctr_bins[pos];
            pos += dir;
            const double bg = s_g[b];
            const double bh = s_h[b];
            const int32_t cnt = static_cast<int32_t>(CUDARoundInt(bh * cnt_factor));
            lg += bg;
            lh += bh;
            lc_eff += cnt;
            lc_phys += s_cnt[b];
            cnt_cur_group += cnt;

            if (lc_eff < hp.min_data_in_leaf || lh < hp.min_sum_hessian_in_leaf) continue;
            const int32_t rc_eff = n_rows - lc_eff;
            if (rc_eff < hp.min_data_in_leaf || rc_eff < hp.min_data_per_group) break;
            const double rh = sum_h_eps - lh;
            if (rh < hp.min_sum_hessian_in_leaf) break;
            if (cnt_cur_group < hp.min_data_per_group) continue;
            cnt_cur_group = 0;
            const int32_t rc_phys = n_rows - lc_phys;
            if (lc_phys <= 0 || rc_phys <= 0) continue;

            const double rg = sum_g - lg;
            const double raw_gain =
                SmallLeafGain(lg, lh, lc_eff, hp.lambda_l1, l2_cat, hp.max_delta_step, hp.path_smooth, parent_out) +
                SmallLeafGain(rg, rh, rc_eff, hp.lambda_l1, l2_cat, hp.max_delta_step, hp.path_smooth, parent_out) -
                cat_parent_gain;
            const double shifted = raw_gain - hp.min_gain_to_split;
            if (shifted > 0.0) {
              const double gain = shifted * meta.gain_weight;
              if (best.valid == 0u || gain > best.gain) {
                best.valid = 1u;
                best.gain = gain;
                best.left_sum_g = lg;
                best.left_sum_h = lh - kEpsilon;
                best.right_sum_g = rg;
                best.right_sum_h = rh - kEpsilon;
                best.left_eff_cnt = lc_eff;
                best.right_eff_cnt = rc_eff;
                best.left_phys_cnt = lc_phys;
                best.right_phys_cnt = rc_phys;
                best.left_out = SmallCalcLeafOutput(
                    lg, lh, lc_eff, hp.lambda_l1, l2_cat, hp.max_delta_step, hp.path_smooth, parent_out, true);
                best.right_out = SmallCalcLeafOutput(
                    rg, rh, rc_eff, hp.lambda_l1, l2_cat, hp.max_delta_step, hp.path_smooth, parent_out, true);
                best.threshold = static_cast<uint32_t>(i);
                best.default_left = 0u;
                best_cat_len = i + 1;
                best_cat_dir = dir;
              }
            }
          }
        }
        if (best_cat_len > 0) {
          for (int w = 0; w < 8; ++w) best.cat_bits[w] = 0u;
          for (int i = 0; i < best_cat_len; ++i) {
            const uint32_t b = (best_cat_dir == 1) ? ctr_bins[i] : ctr_bins[used_bin - 1 - i];
            best.cat_bits[b >> 5] |= (1u << (b & 31u));
          }
        }
      }

      if (IsBetterCand(best, *s_block_best)) {
        *s_block_best = best;
      }
    }
    __syncthreads();
  }
}

// ---- Main Batched Small-Tree Kernel: 1 CTA = 1 complete tree, ZERO host syncs ----
template <bool DETERMINISTIC, bool HAS_CAT>
__global__ void GrowSmallTreesBatchKernel(
    const uint8_t* __restrict__ d_cols,
    const CUDASmallTreeBatchGrower::FeatMeta* __restrict__ d_feat_meta,
    const CUDASmallTreeBatchGrower::Job* __restrict__ d_jobs,
    const int32_t* __restrict__ d_cands,
    int32_t batch_size,
    data_size_t num_data,
    int32_t num_cands,
    int32_t num_sampled,
    int32_t sample_mode,
    uint64_t seed_mix,
    SmallHyperParams hp,
    data_size_t* __restrict__ d_rows,
    data_size_t* __restrict__ d_rows_tmp,
    data_size_t* __restrict__ d_leaf_start,
    data_size_t* __restrict__ d_leaf_cnt,
    int32_t* __restrict__ d_leaf_depth,
    double* __restrict__ d_leaf_sum_g,
    double* __restrict__ d_leaf_sum_h,
    double* __restrict__ d_leaf_out,
    uint64_t* __restrict__ d_leaf_key,
    double* __restrict__ d_leaf_best_gain,
    CUDASmallTreeBatchGrower::SplitCand* __restrict__ d_leaf_best,
    CUDASmallTreeBatchGrower::RecordedSplit* __restrict__ d_out_splits,
    int32_t* __restrict__ d_out_num_splits,
    double* __restrict__ d_out_root_val) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= batch_size) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const CUDASmallTreeBatchGrower::Job job = d_jobs[b];
  const data_size_t n_root = job.bag_cnt;
  if (n_root <= 0) {
    if (tid == 0) {
      d_out_num_splits[b] = 0;
      d_out_root_val[b] = 0.0;
    }
    return;
  }

  const size_t row_off = static_cast<size_t>(b) * static_cast<size_t>(num_data);
  const size_t leaf_off = static_cast<size_t>(b) * static_cast<size_t>(hp.max_leaves);
  const size_t split_off = static_cast<size_t>(b) * static_cast<size_t>(hp.max_leaves - 1);

  data_size_t* rows_b = d_rows + row_off;
  data_size_t* rows_tmp_b = d_rows_tmp + row_off;
  data_size_t* leaf_start = d_leaf_start + leaf_off;
  data_size_t* leaf_cnt = d_leaf_cnt + leaf_off;
  int32_t* leaf_depth = d_leaf_depth + leaf_off;
  double* leaf_sum_g = d_leaf_sum_g + leaf_off;
  double* leaf_sum_h = d_leaf_sum_h + leaf_off;
  double* leaf_out = d_leaf_out + leaf_off;
  uint64_t* leaf_key = d_leaf_key + leaf_off;
  double* leaf_best_gain = d_leaf_best_gain + leaf_off;
  CUDASmallTreeBatchGrower::SplitCand* leaf_best = d_leaf_best + leaf_off;
  CUDASmallTreeBatchGrower::RecordedSplit* out_splits = d_out_splits + split_off;
  const int32_t* tree_cands = d_cands + job.cand_offset;

  __shared__ double s_g[256];
  __shared__ double s_h[256];
  __shared__ int32_t s_cnt[256];
  __shared__ double s_cat_ctr[HAS_CAT ? 256 : 1];
  __shared__ uint16_t s_cat_bins[HAS_CAT ? 256 : 1];
  __shared__ uint32_t s_bits[CUDASmallTreeBatchGrower::kMaxSmallFeatures / 32];
  __shared__ int16_t s_sampled_feats[CUDASmallTreeBatchGrower::kMaxSmallFeatures];
  __shared__ data_size_t s_node_rows[64];
  __shared__ double s_node_g[64];
  __shared__ double s_node_h[64];
  __shared__ CUDASmallTreeBatchGrower::SplitCand s_warp_best[kSmallWarps];
  __shared__ CUDASmallTreeBatchGrower::SplitCand s_block_best;
  __shared__ int32_t s_warp_scan[kSmallWarps];
  __shared__ int32_t s_mtry;
  __shared__ int32_t s_has_slow;
  __shared__ int32_t s_pending_cnt;
  __shared__ int32_t s_pending_leaf[2];
  __shared__ int32_t s_cur_num_leaves;
  __shared__ int32_t s_num_splits;
  __shared__ int32_t s_best_leaf;
  __shared__ int32_t s_nq_exp_g;
  __shared__ int32_t s_nq_exp_h;
  __shared__ double s_nq_inv_g;
  __shared__ double s_nq_inv_h;

  // Step 1: Initialize root rows + deterministic block reduction for (root_g, root_h, absmax).
  double loc_g = 0.0, loc_h = 0.0, loc_mg = 0.0, loc_mh = 0.0;
  for (data_size_t i = tid; i < n_root; i += kSmallBlock) {
    const data_size_t r = (job.bag != nullptr) ? job.bag[i] : i;
    rows_b[i] = r;
    const double g = static_cast<double>(job.gradients[r]);
    const double h = static_cast<double>(job.hessians[r]);
    loc_g += g;
    loc_h += h;
    loc_mg = fmax(loc_mg, fabs(g));
    loc_mh = fmax(loc_mh, fabs(h));
  }
  s_g[tid] = loc_g;
  s_h[tid] = loc_h;
  __syncthreads();
  for (int off = kSmallBlock >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      s_g[tid] += s_g[tid + off];
      s_h[tid] += s_h[tid + off];
    }
    __syncthreads();
  }
  const double root_g_f = s_g[0];
  const double root_h_f = s_h[0];
  __syncthreads();

  if (num_cands <= 0 || sample_mode == 0) {
    if (tid == 0) {
      d_out_root_val[b] = SmallCalcLeafOutput(
          root_g_f, root_h_f, n_root,
          hp.lambda_l1, hp.lambda_l2, hp.max_delta_step, hp.path_smooth, 0.0, false);
      d_out_num_splits[b] = 0;
    }
    return;
  }

  if constexpr (DETERMINISTIC) {
    s_g[tid] = loc_mg;
    s_h[tid] = loc_mh;
    __syncthreads();
    for (int off = kSmallBlock >> 1; off > 0; off >>= 1) {
      if (tid < off) {
        s_g[tid] = fmax(s_g[tid], s_g[tid + off]);
        s_h[tid] = fmax(s_h[tid], s_h[tid + off]);
      }
      __syncthreads();
    }
    if (tid == 0) {
      const int eg = SmallComputeFixedExpDevice(s_g[0], n_root);
      const int eh = SmallComputeFixedExpDevice(s_h[0], n_root);
      s_nq_exp_g = eg;
      s_nq_exp_h = eh;
      s_nq_inv_g = ldexp(1.0, -eg);
      s_nq_inv_h = ldexp(1.0, -eh);
    }
    __syncthreads();
  } else if (tid == 0) {
    s_nq_exp_g = 0;
    s_nq_exp_h = 0;
    s_nq_inv_g = 1.0;
    s_nq_inv_h = 1.0;
  }

  if (tid == 0) {
    leaf_start[0] = 0;
    leaf_cnt[0] = n_root;
    leaf_depth[0] = 0;
    leaf_sum_g[0] = root_g_f;
    leaf_sum_h[0] = root_h_f;
    const double r_out = SmallCalcLeafOutput(
        root_g_f, root_h_f, n_root,
        hp.lambda_l1, hp.lambda_l2, hp.max_delta_step, hp.path_smooth, 0.0, false);
    leaf_out[0] = r_out;
    leaf_key[0] = SmallMixKey(job.bynode_tree_id ^ 0x3C6EF372FE94F82BULL);
    leaf_best[0].valid = 0u;
    leaf_best[0].gain = -1e300;
    leaf_best_gain[0] = -1e300;
    d_out_root_val[b] = r_out;
    s_pending_cnt = 1;
    s_pending_leaf[0] = 0;
    s_cur_num_leaves = 1;
    s_num_splits = 0;
  }
  __syncthreads();

  const int cand_words = (num_cands + 31) >> 5;

  // Step 2: Best-first leaf-wise growth loop (entirely on GPU).
  for (int split_idx = 0; split_idx < hp.max_leaves - 1; ++split_idx) {
    const int n_pend = s_pending_cnt;
    for (int p = 0; p < n_pend; ++p) {
      const int32_t lid = s_pending_leaf[p];
      const data_size_t l_start = leaf_start[lid];
      const int32_t l_cnt = static_cast<int32_t>(leaf_cnt[lid]);
      const int32_t l_depth = leaf_depth[lid];
      const double l_sum_g = leaf_sum_g[lid];
      const double l_sum_h = leaf_sum_h[lid];
      const double l_pout = leaf_out[lid];
      const uint64_t l_key = leaf_key[lid];

      const bool depth_ok = (hp.max_depth <= 0) || (l_depth < hp.max_depth);
      const bool cnt_ok = (l_cnt >= 2 * hp.min_data_in_leaf) && (l_cnt >= 2);
      const double l_sum_h_eps = l_sum_h + 2.0 * kEpsilon;
      const bool hess_ok = (l_sum_h > 0.0);

      if (!(depth_ok && cnt_ok && hess_ok)) {
        if (tid == 0) {
          leaf_best[lid].valid = 0u;
          leaf_best[lid].gain = -1e300;
          leaf_best_gain[lid] = -1e300;
        }
        __syncthreads();
        continue;
      }

      // Draw exact ColSampler::GetByNodeKeyed feature sample into s_sampled_feats[0..mtry-1].
      for (int w = tid; w < cand_words; w += kSmallBlock) {
        uint32_t bits = 0u;
        if (sample_mode == 1) {
          const int left = num_cands - (w << 5);
          bits = (left >= 32) ? 0xFFFFFFFFu : ((1u << left) - 1u);
        }
        s_bits[w] = bits;
      }
      __syncthreads();

      if (tid == 0 && (sample_mode == 2 || sample_mode == 3)) {
        uint32_t x = static_cast<uint32_t>(SmallMixKey(seed_mix ^ l_key) >> 32);
        if (sample_mode == 2) {
          int taken = 0;
          for (int i = 0; i < num_cands && taken < num_sampled; ++i) {
            x = 214013u * x + 2531011u;
            const uint64_t r = static_cast<uint64_t>((x >> 16) & 0x7FFFu);
            if (r * static_cast<uint64_t>(num_cands - i) < (static_cast<uint64_t>(num_sampled - taken) << 15)) {
              s_bits[i >> 5] |= (1u << (i & 31));
              ++taken;
            }
          }
        } else {
          for (int r = num_cands - num_sampled; r < num_cands; ++r) {
            x = 214013u * x + 2531011u;
            const int v = static_cast<int>(x & 0x7FFFFFFFu) % (r + 1);
            const int pick = ((s_bits[v >> 5] >> (v & 31)) & 1u) ? r : v;
            s_bits[pick >> 5] |= (1u << (pick & 31));
          }
        }
      }
      __syncthreads();

      int32_t mtry_base = 0;
      const uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
      for (int tile = 0; tile < num_cands; tile += kSmallBlock) {
        const int idx = tile + tid;
        const bool picked = (idx < num_cands) && (((s_bits[idx >> 5] >> (idx & 31)) & 1u) != 0u);
        const uint32_t bal = __ballot_sync(0xFFFFFFFFu, picked);
        if (lane == 0) s_warp_scan[warp] = __popc(bal);
        __syncthreads();
        if (warp == 0) {
          int32_t wc = (lane < kSmallWarps) ? s_warp_scan[lane] : 0;
#pragma unroll
          for (int off = 1; off < kSmallWarps; off <<= 1) {
            const int32_t up = __shfl_up_sync(0xFFFFFFFFu, wc, off);
            if (lane >= off) wc += up;
          }
          if (lane < kSmallWarps) s_warp_scan[lane] = wc;
        }
        __syncthreads();
        if (picked) {
          const int32_t woff = (warp > 0) ? s_warp_scan[warp - 1] : 0;
          const int32_t out_pos = mtry_base + woff + __popc(bal & lane_mask);
          s_sampled_feats[out_pos] = static_cast<int16_t>(tree_cands[idx]);
        }
        mtry_base += s_warp_scan[kSmallWarps - 1];
        __syncthreads();
      }
      if (tid == 0) {
        s_mtry = mtry_base;
        s_block_best.valid = 0u;
        s_block_best.gain = -1e300;
        s_has_slow = 0;
      }
      __syncthreads();

      const int32_t mtry = s_mtry;
      if (mtry <= 0) {
        if (tid == 0) {
          leaf_best[lid].valid = 0u;
          leaf_best[lid].gain = -1e300;
          leaf_best_gain[lid] = -1e300;
        }
        __syncthreads();
        continue;
      }

      const double cnt_factor = static_cast<double>(l_cnt) / l_sum_h_eps;
      const double parent_gain = SmallLeafGain(
          l_sum_g, l_sum_h_eps, l_cnt,
          hp.lambda_l1, hp.lambda_l2, hp.max_delta_step, hp.path_smooth, l_pout);

      if (l_cnt <= 64) {
        if (tid < l_cnt) {
          const data_size_t r = rows_b[l_start + tid];
          s_node_rows[tid] = r;
          s_node_g[tid] = static_cast<double>(job.gradients[r]);
          s_node_h[tid] = static_cast<double>(job.hessians[r]);
        }
        if (lane == 0) {
          s_warp_best[warp].valid = 0u;
          s_warp_best[warp].gain = -1e300;
        }
        __syncthreads();

        int local_slow = 0;
        for (int fi = warp; fi < mtry; fi += kSmallWarps) {
          const int32_t inner_f = static_cast<int32_t>(s_sampled_feats[fi]);
          const CUDASmallTreeBatchGrower::FeatMeta meta = d_feat_meta[inner_f];
          if (meta.is_categorical == 0u && meta.missing_type != 1u) {
            const uint8_t* col_ptr = d_cols + static_cast<size_t>(inner_f) * static_cast<size_t>(num_data);
            if (l_cnt <= 32) {
              EvalNumFeatureWarp32(
                  col_ptr, meta, inner_f, s_node_rows, s_node_g, s_node_h, l_cnt,
                  l_sum_g, l_sum_h_eps, cnt_factor, l_pout, parent_gain,
                  hp, &s_warp_best[warp], lane);
            } else {
              EvalNumFeatureWarp64(
                  col_ptr, meta, inner_f, s_node_rows, s_node_g, s_node_h, l_cnt,
                  l_sum_g, l_sum_h_eps, cnt_factor, l_pout, parent_gain,
                  hp, &s_warp_best[warp], lane);
            }
          } else {
            local_slow = 1;
          }
        }
        if (lane == 0 && local_slow != 0) {
          atomicOr(&s_has_slow, 1);
        }
        __syncthreads();

        if (tid == 0) {
          for (int w = 0; w < kSmallWarps; ++w) {
            if (IsBetterCand(s_warp_best[w], s_block_best)) {
              s_block_best = s_warp_best[w];
            }
          }
        }
        __syncthreads();

        if (s_has_slow != 0) {
          for (int fi = 0; fi < mtry; ++fi) {
            const int32_t inner_f = static_cast<int32_t>(s_sampled_feats[fi]);
            const CUDASmallTreeBatchGrower::FeatMeta meta = d_feat_meta[inner_f];
            if (meta.is_categorical != 0u || meta.missing_type == 1u) {
              const uint8_t* col_ptr = d_cols + static_cast<size_t>(inner_f) * static_cast<size_t>(num_data);
              EvalFeatureHistBlock<DETERMINISTIC, HAS_CAT>(
                  col_ptr, meta, inner_f, rows_b, job.gradients, job.hessians,
                  l_start, l_cnt, l_sum_g, l_sum_h_eps, cnt_factor, l_pout, parent_gain,
                  s_nq_exp_g, s_nq_exp_h, s_nq_inv_g, s_nq_inv_h,
                  hp, s_g, s_h, s_cnt, s_cat_ctr, s_cat_bins, &s_block_best, tid);
            }
          }
        }
      } else {
        for (int fi = 0; fi < mtry; ++fi) {
          const int32_t inner_f = static_cast<int32_t>(s_sampled_feats[fi]);
          const CUDASmallTreeBatchGrower::FeatMeta meta = d_feat_meta[inner_f];
          const uint8_t* col_ptr = d_cols + static_cast<size_t>(inner_f) * static_cast<size_t>(num_data);
          EvalFeatureHistBlock<DETERMINISTIC, HAS_CAT>(
              col_ptr, meta, inner_f, rows_b, job.gradients, job.hessians,
              l_start, l_cnt, l_sum_g, l_sum_h_eps, cnt_factor, l_pout, parent_gain,
              s_nq_exp_g, s_nq_exp_h, s_nq_inv_g, s_nq_inv_h,
              hp, s_g, s_h, s_cnt, s_cat_ctr, s_cat_bins, &s_block_best, tid);
        }
      }

      if (tid == 0) {
        leaf_best[lid] = s_block_best;
        leaf_best_gain[lid] = (s_block_best.valid != 0u) ? s_block_best.gain : -1e300;
      }
      __syncthreads();
    }

    // 2b. Select best leaf across 0..cur_num_leaves-1 via compact contiguous leaf_best_gain.
    const int32_t cur_leaves = s_cur_num_leaves;
    double loc_best_g = -1e300;
    int32_t loc_best_l = -1;
    for (int32_t l = tid; l < cur_leaves; l += kSmallBlock) {
      const double g = leaf_best_gain[l];
      if (g > -1e299) {
        if (loc_best_l < 0 || g > loc_best_g || (g == loc_best_g && l < loc_best_l)) {
          loc_best_g = g;
          loc_best_l = l;
        }
      }
    }
    s_g[tid] = loc_best_g;
    s_cnt[tid] = loc_best_l;
    __syncthreads();
    for (int off = kSmallBlock >> 1; off > 0; off >>= 1) {
      if (tid < off) {
        const int32_t ol = s_cnt[tid + off];
        const double og = s_g[tid + off];
        const int32_t ml = s_cnt[tid];
        const double mg = s_g[tid];
        if (ol >= 0 && (ml < 0 || og > mg || (og == mg && ol < ml))) {
          s_cnt[tid] = ol;
          s_g[tid] = og;
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      s_best_leaf = s_cnt[0];
    }
    __syncthreads();

    const int32_t best_leaf = s_best_leaf;
    if (best_leaf < 0) break;

    // 2c. Partition best_leaf rows on GPU using warp-ballot scan.
    const CUDASmallTreeBatchGrower::SplitCand sp = leaf_best[best_leaf];
    const CUDASmallTreeBatchGrower::FeatMeta fmeta = d_feat_meta[sp.inner_feat];
    const uint8_t* split_col = d_cols + static_cast<size_t>(sp.inner_feat) * static_cast<size_t>(num_data);
    const data_size_t old_start = leaf_start[best_leaf];
    const int32_t old_cnt = static_cast<int32_t>(leaf_cnt[best_leaf]);
    const uint32_t na_bin = static_cast<uint32_t>(fmeta.num_bin) - 1u;

    auto goes_left = [&](uint32_t bin_val) -> bool {
      if (sp.is_categorical != 0u) {
        return ((sp.cat_bits[bin_val >> 5] >> (bin_val & 31u)) & 1u) != 0u;
      }
      if (fmeta.missing_type == 2u && bin_val == na_bin) {
        return sp.default_left != 0u;
      }
      if (fmeta.missing_type == 1u && bin_val == static_cast<uint32_t>(fmeta.default_bin)) {
        return sp.default_left != 0u;
      }
      return bin_val <= sp.threshold;
    };

    const uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
    int32_t total_left = sp.left_phys_cnt;

    if (old_cnt <= kSmallBlock) {
      data_size_t r = 0;
      bool is_l = false;
      if (tid < old_cnt) {
        r = rows_b[old_start + tid];
        is_l = goes_left(static_cast<uint32_t>(split_col[r]));
      }
      const uint32_t bal = __ballot_sync(0xFFFFFFFFu, (tid < old_cnt) && is_l);
      if (lane == 0) s_warp_scan[warp] = __popc(bal);
      __syncthreads();
      if (warp == 0) {
        int32_t wc = (lane < kSmallWarps) ? s_warp_scan[lane] : 0;
#pragma unroll
        for (int off = 1; off < kSmallWarps; off <<= 1) {
          const int32_t up = __shfl_up_sync(0xFFFFFFFFu, wc, off);
          if (lane >= off) wc += up;
        }
        if (lane < kSmallWarps) s_warp_scan[lane] = wc;
      }
      __syncthreads();
      total_left = s_warp_scan[kSmallWarps - 1];
      if (tid < old_cnt) {
        const int32_t woff = (warp > 0) ? s_warp_scan[warp - 1] : 0;
        const int32_t l_pos = woff + __popc(bal & lane_mask);
        if (is_l) {
          rows_tmp_b[old_start + l_pos] = r;
        } else {
          const int32_t r_pos = tid - l_pos;
          rows_tmp_b[old_start + total_left + r_pos] = r;
        }
      }
      __syncthreads();
      if (tid < old_cnt) {
        rows_b[old_start + tid] = rows_tmp_b[old_start + tid];
      }
      __syncthreads();
    } else {
      data_size_t lbase = old_start;
      data_size_t rbase = old_start + total_left;
      for (int32_t tile = 0; tile < old_cnt; tile += kSmallBlock) {
        const int32_t tile_len = min(kSmallBlock, old_cnt - tile);
        data_size_t r = 0;
        bool is_l = false;
        if (tid < tile_len) {
          r = rows_b[old_start + tile + tid];
          is_l = goes_left(static_cast<uint32_t>(split_col[r]));
        }
        const uint32_t bal = __ballot_sync(0xFFFFFFFFu, (tid < tile_len) && is_l);
        if (lane == 0) s_warp_scan[warp] = __popc(bal);
        __syncthreads();
        if (warp == 0) {
          int32_t wc = (lane < kSmallWarps) ? s_warp_scan[lane] : 0;
#pragma unroll
          for (int off = 1; off < kSmallWarps; off <<= 1) {
            const int32_t up = __shfl_up_sync(0xFFFFFFFFu, wc, off);
            if (lane >= off) wc += up;
          }
          if (lane < kSmallWarps) s_warp_scan[lane] = wc;
        }
        __syncthreads();
        const int32_t tile_left = s_warp_scan[kSmallWarps - 1];
        if (tid < tile_len) {
          const int32_t woff = (warp > 0) ? s_warp_scan[warp - 1] : 0;
          const int32_t l_pos = woff + __popc(bal & lane_mask);
          if (is_l) {
            rows_tmp_b[lbase + l_pos] = r;
          } else {
            const int32_t r_pos = tid - l_pos;
            rows_tmp_b[rbase + r_pos] = r;
          }
        }
        lbase += tile_left;
        rbase += (tile_len - tile_left);
        __syncthreads();
      }
      for (int32_t i = tid; i < old_cnt; i += kSmallBlock) {
        rows_b[old_start + i] = rows_tmp_b[old_start + i];
      }
      __syncthreads();
    }

    // 2d. Record split & update child leaf state.
    if (tid == 0) {
      const int32_t right_leaf = cur_leaves;
      CUDASmallTreeBatchGrower::RecordedSplit rec;
      rec.left_out = sp.left_out;
      rec.right_out = sp.right_out;
      rec.left_sum_h = sp.left_sum_h;
      rec.right_sum_h = sp.right_sum_h;
      rec.true_gain = static_cast<float>(sp.gain + hp.min_gain_to_split);
      rec.leaf_id = best_leaf;
      rec.inner_feat = sp.inner_feat;
      rec.left_phys_cnt = total_left;
      rec.right_phys_cnt = old_cnt - total_left;
      rec.threshold = sp.threshold;
      rec.default_left = sp.default_left;
      rec.is_categorical = sp.is_categorical;
      rec.pad[0] = 0u;
      rec.pad[1] = 0u;
      if (sp.is_categorical != 0u) {
        for (int w = 0; w < 8; ++w) rec.cat_bits[w] = sp.cat_bits[w];
      }
      out_splits[split_idx] = rec;

      const int32_t p_depth = leaf_depth[best_leaf];
      const uint64_t p_key = leaf_key[best_leaf];

      leaf_start[best_leaf] = old_start;
      leaf_cnt[best_leaf] = total_left;
      leaf_depth[best_leaf] = p_depth + 1;
      leaf_sum_g[best_leaf] = sp.left_sum_g;
      leaf_sum_h[best_leaf] = sp.left_sum_h;
      leaf_out[best_leaf] = sp.left_out;
      leaf_key[best_leaf] = SmallLeftChildKey(p_key);
      leaf_best[best_leaf].valid = 0u;
      leaf_best[best_leaf].gain = -1e300;
      leaf_best_gain[best_leaf] = -1e300;

      leaf_start[right_leaf] = old_start + total_left;
      leaf_cnt[right_leaf] = old_cnt - total_left;
      leaf_depth[right_leaf] = p_depth + 1;
      leaf_sum_g[right_leaf] = sp.right_sum_g;
      leaf_sum_h[right_leaf] = sp.right_sum_h;
      leaf_out[right_leaf] = sp.right_out;
      leaf_key[right_leaf] = SmallRightChildKey(p_key);
      leaf_best[right_leaf].valid = 0u;
      leaf_best[right_leaf].gain = -1e300;
      leaf_best_gain[right_leaf] = -1e300;

      s_pending_leaf[0] = best_leaf;
      s_pending_leaf[1] = right_leaf;
      s_pending_cnt = 2;
      s_cur_num_leaves = right_leaf + 1;
      s_num_splits = split_idx + 1;
    }
    __syncthreads();
  }

  if (tid == 0) {
    d_out_num_splits[b] = s_num_splits;
  }
}

}  // namespace

// ---- Host Implementation ----

CUDASmallTreeBatchGrower::CUDASmallTreeBatchGrower(
    const Config* config, const Dataset* train_data,
    const ColSampler& col_sampler, const int gpu_device_id)
    : config_(config), train_data_(train_data), gpu_device_id_(gpu_device_id) {
  InitColumns(train_data, col_sampler);
}

CUDASmallTreeBatchGrower::~CUDASmallTreeBatchGrower() = default;

bool CUDASmallTreeBatchGrower::CanUse(const Dataset* train_data, const Config* config,
                                      const ColSampler& col_sampler) {
  if (train_data == nullptr || config == nullptr) return false;
  if (std::getenv("FALCATA_TEST_FOREST_OOM_GROUP") != nullptr) return false;

  const data_size_t num_data = train_data->num_data();
  const int num_features = train_data->num_features();
  if (num_data <= 0 || num_data > kMaxSmallRows) return false;
  if (num_features <= 0 || num_features > kMaxSmallFeatures) return false;
  if (config->num_leaves < 2 || config->num_leaves > kMaxSmallLeaves) return false;
  // Target small-node deep RF trees or bynode-sampled RF trees; leave shallow full-feature
  // trees (e.g., num_leaves=31, bynode=1.0) on the existing count-histogram / multi-slot path.
  if (!(config->feature_fraction_bynode < 1.0 || config->num_leaves >= 64)) return false;

  // Guard against wide-mtry x large-n regimes where full histogram subtraction wins.
  const int bytree_est = ColSampler::GetCnt(static_cast<size_t>(num_features), config->feature_fraction);
  const int mtry_est = ColSampler::GetCnt(static_cast<size_t>(bytree_est), config->feature_fraction_bynode);
  if (num_data > 2048 && mtry_est > 256) return false;

  const FalcataPlan& plan = FalcataPlan::Get();
  if (!plan.level_bynode_masks) return false;
  if (config->num_gpu > 1 || Network::num_machines() > 1) return false;
  if (config->ResolvedCudaPrecision() == CudaPrecision::kFP32) return false;
  if (config->tree_growth != std::string("leaf_wise") ||
      config->tree_mode == std::string("vector_leaf") ||
      config->linear_tree ||
      config->honest ||
      config->pgbm_leaf_variance ||
      config->extra_trees ||
      config->split_axis != std::string("axis_aligned") ||
      config->HasMonotoneConstraint() ||
      !config->forcedsplits_filename.empty() ||
      !config->interaction_constraints_vector.empty() ||
      col_sampler.has_custom_bynode_sampling() ||
      col_sampler.level_sampling() ||
      config->missing_value_policy != std::string("default_direction") ||
      (!config->era_split_mode.empty() && config->era_split_mode != std::string("none")) ||
      config->cegb_tradeoff < 1.0f ||
      config->cegb_penalty_split > 0.0f ||
      !config->cegb_penalty_feature_coupled.empty() ||
      !config->cegb_penalty_feature_lazy.empty() ||
      config->post_prune_gamma > 0.0 ||
      config->use_quantized_grad ||
      config->ResolvedQuantMode() != QuantMode::kNone ||
      config->cat_random_search > 0) {
    return false;
  }

#ifdef SCORE_T_USE_DOUBLE
  if (FalcataPlan::FromConfig(*config).nonquant_deterministic) {
    return false;
  }
#endif

  for (int f = 0; f < num_features; ++f) {
    const BinMapper* bm = train_data->FeatureBinMapper(f);
    if (bm == nullptr || bm->num_bin() > 256) return false;
    if (bm->bin_type() != BinType::NumericalBin && bm->bin_type() != BinType::CategoricalBin) {
      return false;
    }
  }
  return true;
}

void CUDASmallTreeBatchGrower::InitColumns(const Dataset* train_data, const ColSampler& col_sampler) {
  SetCUDADevice(gpu_device_id_, __FILE__, __LINE__);
  num_data_ = train_data->num_data();
  num_features_ = train_data->num_features();

  bool decoded_on_device = false;
  if (train_data->has_cuda_column_data() && train_data->cuda_column_data()->has_original_column_view()) {
    const CUDAColumnData* ccd = train_data->cuda_column_data();
    std::vector<DeviceColDecodeDesc> h_descs(static_cast<size_t>(num_features_));
    bool all_ok = true;
    for (int f = 0; f < num_features_; ++f) {
      const int col = ccd->feature_to_column(f);
      const uint8_t* ptr = (col >= 0 && col < ccd->num_columns()) ? ccd->OriginalColumnPointer(col) : nullptr;
      const uint8_t bt = (ptr != nullptr) ? ccd->original_column_bit_type(col) : 0u;
      const bool bt_ok = (bt == 8u || bt == 16u || bt == 32u ||
                          bt == kBit1ColumnBitType || bt == kBit2ColumnBitType ||
                          bt == kNibbleColumnBitType || IsSparseColumnBitType(bt));
      if (ptr == nullptr || !bt_ok) {
        all_ok = false;
        break;
      }
      DeviceColDecodeDesc& d = h_descs[static_cast<size_t>(f)];
      d.ptr = ptr;
      d.min_bin = ccd->feature_min_bin(f);
      d.max_bin = ccd->feature_max_bin(f);
      d.offset = ccd->feature_offset(f);
      d.most_freq_bin = ccd->feature_most_freq_bin(f);
      d.bit_type = bt;
      std::memset(d.pad, 0, sizeof(d.pad));
    }
    if (all_ok) {
      CUDAVector<DeviceColDecodeDesc> d_descs;
      d_descs.InitFromHostVector(h_descs);
      d_cols_.ResizeDiscard(static_cast<size_t>(num_features_) * static_cast<size_t>(num_data_));
      DecodeDeviceColsKernel<<<static_cast<unsigned>(num_features_), kSmallBlock>>>(
          d_descs.RawData(), num_features_, num_data_, d_cols_.RawData());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      decoded_on_device = true;
    }
  }

  if (!decoded_on_device) {
    std::vector<uint8_t> h_cols(static_cast<size_t>(num_features_) * static_cast<size_t>(num_data_), 0u);
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int f = 0; f < num_features_; ++f) {
      std::unique_ptr<BinIterator> iter(train_data->FeatureIterator(f));
      iter->Reset(0);
      uint8_t* dst = h_cols.data() + static_cast<size_t>(f) * static_cast<size_t>(num_data_);
      for (data_size_t r = 0; r < num_data_; ++r) {
        dst[r] = static_cast<uint8_t>(iter->Get(r));
      }
    }
    d_cols_.InitFromHostVector(h_cols);
  }

  h_feat_meta_.resize(static_cast<size_t>(num_features_));
  has_categorical_ = false;
  for (int f = 0; f < num_features_; ++f) {
    const BinMapper* bm = train_data->FeatureBinMapper(f);
    FeatMeta& m = h_feat_meta_[static_cast<size_t>(f)];
    m.real_feature = train_data->RealFeatureIndex(f);
    m.num_bin = static_cast<uint16_t>(bm->num_bin());
    m.default_bin = static_cast<uint16_t>(bm->GetDefaultBin());
    const MissingType mt = bm->missing_type();
    m.missing_type = (mt == MissingType::NaN) ? 2u : ((mt == MissingType::Zero) ? 1u : 0u);
    m.is_categorical = (bm->bin_type() == BinType::CategoricalBin) ? 1u : 0u;
    m.mfb_is_zero = (bm->GetMostFreqBin() == 0u) ? 1u : 0u;
    if (m.is_categorical != 0u) has_categorical_ = true;
    std::memset(m.pad, 0, sizeof(m.pad));
    m.gain_weight = 1.0;
  }
  UpdateFeatureMeta(col_sampler);
}

void CUDASmallTreeBatchGrower::UpdateFeatureMeta(const ColSampler& col_sampler) {
  SetCUDADevice(gpu_device_id_, __FILE__, __LINE__);
  for (int f = 0; f < num_features_; ++f) {
    const int raw_f = h_feat_meta_[static_cast<size_t>(f)].real_feature;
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

void CUDASmallTreeBatchGrower::ResetConfig(const Config* config, const ColSampler& col_sampler) {
  config_ = config;
  UpdateFeatureMeta(col_sampler);
}

void CUDASmallTreeBatchGrower::ReleaseBatchScratch() {
  SetCUDADevice(gpu_device_id_, __FILE__, __LINE__);
  cap_batch_ = 0;
  cap_leaves_ = 0;
  d_jobs_.Clear();
  d_cands_.Clear();
  d_rows_.Clear();
  d_rows_tmp_.Clear();
  d_leaf_start_.Clear();
  d_leaf_cnt_.Clear();
  d_leaf_depth_.Clear();
  d_leaf_sum_g_.Clear();
  d_leaf_sum_h_.Clear();
  d_leaf_out_.Clear();
  d_leaf_key_.Clear();
  d_leaf_best_gain_.Clear();
  d_leaf_best_.Clear();
  d_out_splits_.Clear();
  d_out_num_splits_.Clear();
  d_out_root_val_.Clear();
}

void CUDASmallTreeBatchGrower::EnsureBatchCapacity(const int batch_size, const int max_leaves) {
  if (batch_size <= cap_batch_ && max_leaves <= cap_leaves_) return;
  const int new_batch = std::max(cap_batch_, batch_size);
  const int new_leaves = std::max(cap_leaves_, max_leaves);
  const size_t B = static_cast<size_t>(new_batch);
  const size_t L = static_cast<size_t>(new_leaves);
  const size_t S = static_cast<size_t>(new_leaves - 1);
  const size_t N = static_cast<size_t>(num_data_);

  // Commit cap_batch_ / cap_leaves_ ONLY after every ResizeDiscard succeeds so an OOM leaves
  // the grower in a clean, recoverable state (and ResizeDiscard avoids transient 2x peak memory).
  try {
    d_jobs_.ResizeDiscard(B);
    d_rows_.ResizeDiscard(B * N);
    d_rows_tmp_.ResizeDiscard(B * N);
    d_leaf_start_.ResizeDiscard(B * L);
    d_leaf_cnt_.ResizeDiscard(B * L);
    d_leaf_depth_.ResizeDiscard(B * L);
    d_leaf_sum_g_.ResizeDiscard(B * L);
    d_leaf_sum_h_.ResizeDiscard(B * L);
    d_leaf_out_.ResizeDiscard(B * L);
    d_leaf_key_.ResizeDiscard(B * L);
    d_leaf_best_gain_.ResizeDiscard(B * L);
    d_leaf_best_.ResizeDiscard(B * L);
    d_out_splits_.ResizeDiscard(B * S);
    d_out_num_splits_.ResizeDiscard(B);
    d_out_root_val_.ResizeDiscard(B);
  } catch (...) {
    cap_batch_ = 0;
    cap_leaves_ = 0;
    throw;
  }
  cap_batch_ = new_batch;
  cap_leaves_ = new_leaves;
}

void CUDASmallTreeBatchGrower::TrainBatch(
    const std::vector<Job>& jobs,
    const std::vector<int32_t>& flat_candidates,
    const ColSampler::KeyedNodeSample& sample_shape,
    std::vector<std::unique_ptr<Tree>>* trees) {
  const int B = static_cast<int>(jobs.size());
  trees->clear();
  trees->resize(static_cast<size_t>(B));
  if (B == 0) return;

  SetCUDADevice(gpu_device_id_, __FILE__, __LINE__);
  data_size_t max_bag = 2;
  for (const Job& jb : jobs) {
    if (jb.bag_cnt > max_bag) max_bag = jb.bag_cnt;
  }
  const int max_leaves = std::min<int>(config_->num_leaves, static_cast<int>(max_bag));
  const int max_splits = max_leaves - 1;
  EnsureBatchCapacity(B, max_leaves);

  CopyFromHostToCUDADevice<Job>(d_jobs_.RawData(), jobs.data(), static_cast<size_t>(B), __FILE__, __LINE__);
  if (!flat_candidates.empty()) {
    if (d_cands_.Size() < flat_candidates.size()) {
      d_cands_.ResizeDiscard(flat_candidates.size());
    }
    CopyFromHostToCUDADevice<int32_t>(
        d_cands_.RawData(), flat_candidates.data(), flat_candidates.size(), __FILE__, __LINE__);
  }

  SmallHyperParams hp;
  hp.max_leaves = max_leaves;
  hp.max_depth = config_->max_depth;
  hp.min_data_in_leaf = config_->min_data_in_leaf;
  hp.min_data_per_group = config_->min_data_per_group;
  hp.max_cat_threshold = config_->max_cat_threshold;
  hp.max_cat_to_onehot = config_->max_cat_to_onehot;
  hp.min_sum_hessian_in_leaf = config_->min_sum_hessian_in_leaf;
  hp.min_gain_to_split = config_->min_gain_to_split;
  hp.lambda_l1 = config_->lambda_l1;
  hp.lambda_l2 = config_->lambda_l2;
  hp.max_delta_step = config_->max_delta_step;
  hp.path_smooth = config_->path_smooth;
  hp.cat_smooth = config_->cat_smooth;
  hp.cat_l2 = config_->cat_l2;

  const auto t_launch = std::chrono::steady_clock::now();
  const bool use_nq_fixed = FalcataPlan::FromConfig(*config_).nonquant_deterministic;
  auto launch = [&](auto det_tag, auto cat_tag) {
    constexpr bool kDet = decltype(det_tag)::value;
    constexpr bool kCat = decltype(cat_tag)::value;
    GrowSmallTreesBatchKernel<kDet, kCat><<<static_cast<unsigned>(B), kSmallBlock>>>(
        d_cols_.RawData(), d_feat_meta_.RawData(), d_jobs_.RawData(),
        d_cands_.RawData(), B, num_data_,
        sample_shape.num_candidates, sample_shape.num_sampled, sample_shape.mode,
        sample_shape.seed_mix, hp,
        d_rows_.RawData(), d_rows_tmp_.RawData(),
        d_leaf_start_.RawData(), d_leaf_cnt_.RawData(), d_leaf_depth_.RawData(),
        d_leaf_sum_g_.RawData(), d_leaf_sum_h_.RawData(), d_leaf_out_.RawData(),
        d_leaf_key_.RawData(), d_leaf_best_gain_.RawData(), d_leaf_best_.RawData(),
        d_out_splits_.RawData(), d_out_num_splits_.RawData(), d_out_root_val_.RawData());
  };
#ifndef SCORE_T_USE_DOUBLE
  if (use_nq_fixed) {
    if (has_categorical_) {
      launch(std::true_type{}, std::true_type{});
    } else {
      launch(std::true_type{}, std::false_type{});
    }
  } else {
    if (has_categorical_) {
      launch(std::false_type{}, std::true_type{});
    } else {
      launch(std::false_type{}, std::false_type{});
    }
  }
#else
  (void)use_nq_fixed;
  if (has_categorical_) {
    launch(std::false_type{}, std::true_type{});
  } else {
    launch(std::false_type{}, std::false_type{});
  }
#endif
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  h_out_num_splits_.resize(static_cast<size_t>(B));
  h_out_root_val_.resize(static_cast<size_t>(B));
  h_out_splits_.resize(static_cast<size_t>(B) * static_cast<size_t>(max_splits));

  CopyFromCUDADeviceToHost<int32_t>(
      h_out_num_splits_.data(), d_out_num_splits_.RawData(), static_cast<size_t>(B), __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<double>(
      h_out_root_val_.data(), d_out_root_val_.RawData(), static_cast<size_t>(B), __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<RecordedSplit>(
      h_out_splits_.data(), d_out_splits_.RawData(),
      static_cast<size_t>(B) * static_cast<size_t>(max_splits), __FILE__, __LINE__);
  const auto t_d2h = std::chrono::steady_clock::now();

  // Materialize exact-sized host Trees in parallel (allocating n_splits + 1 leaves, not max_leaves).
  std::vector<std::unique_ptr<Tree>> host_trees(static_cast<size_t>(B));
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(dynamic, 4) if (B >= 8)
  for (int b = 0; b < B; ++b) {
    const int32_t n_splits = h_out_num_splits_[static_cast<size_t>(b)];
    const int tree_cap = std::max<int>(2, n_splits + 1);
    std::unique_ptr<Tree> tree(new Tree(tree_cap, false, false));
    tree->AsConstantTree(h_out_root_val_[static_cast<size_t>(b)], jobs[static_cast<size_t>(b)].bag_cnt);
    const RecordedSplit* sp_base = h_out_splits_.data() + static_cast<size_t>(b) * static_cast<size_t>(max_splits);
    std::vector<uint32_t> cat_bins;
    std::vector<int> cat_real;
    for (int32_t s = 0; s < n_splits; ++s) {
      const RecordedSplit& sp = sp_base[s];
      const int inner_f = sp.inner_feat;
      const int real_f = train_data_->RealFeatureIndex(inner_f);
      const MissingType mt = train_data_->FeatureBinMapper(inner_f)->missing_type();
      if (sp.is_categorical == 0u) {
        const double real_thresh = train_data_->RealThreshold(inner_f, sp.threshold);
        tree->Split(
            sp.leaf_id, inner_f, real_f, sp.threshold, real_thresh,
            sp.left_out, sp.right_out,
            static_cast<data_size_t>(sp.left_phys_cnt), static_cast<data_size_t>(sp.right_phys_cnt),
            sp.left_sum_h, sp.right_sum_h,
            sp.true_gain, mt, sp.default_left != 0u);
      } else {
        cat_bins.clear();
        for (int w = 0; w < 8; ++w) {
          uint32_t bits = sp.cat_bits[w];
          while (bits != 0u) {
            const int bit = SmallCtz32(bits);
            cat_bins.push_back(static_cast<uint32_t>((w << 5) + bit));
            bits &= bits - 1u;
          }
        }
        std::vector<uint32_t> bitset_inner =
            Common::ConstructBitset(cat_bins.data(), static_cast<int>(cat_bins.size()));
        cat_real.resize(cat_bins.size());
        for (size_t i = 0; i < cat_bins.size(); ++i) {
          cat_real[i] = static_cast<int>(train_data_->RealThreshold(inner_f, cat_bins[i]));
        }
        std::vector<uint32_t> bitset_real =
            Common::ConstructBitset(cat_real.data(), static_cast<int>(cat_real.size()));
        tree->SplitCategorical(
            sp.leaf_id, inner_f, real_f,
            bitset_inner.data(), static_cast<int>(bitset_inner.size()),
            bitset_real.data(), static_cast<int>(bitset_real.size()),
            sp.left_out, sp.right_out,
            static_cast<data_size_t>(sp.left_phys_cnt), static_cast<data_size_t>(sp.right_phys_cnt),
            sp.left_sum_h, sp.right_sum_h,
            sp.true_gain, mt);
      }
    }
    host_trees[static_cast<size_t>(b)] = std::move(tree);
  }

  // Wrap all B trees as GPU-scorable CUDATrees with ONE batched H2D leaf-value upload into leaf_arena_
  // (zero per-tree cudaMalloc, 100% GPU scoring via oob_node_table on train & validation sets).
  constexpr size_t kAlign = CUDATreeLeafArena::kAlignElems;
  size_t total_aligned = 0;
  for (int b = 0; b < B; ++b) {
    const size_t nl = static_cast<size_t>(host_trees[static_cast<size_t>(b)]->num_leaves());
    total_aligned += (nl + kAlign - 1) & ~(kAlign - 1);
  }
  leaf_arena_.EnsureCapacity(total_aligned);
  auto batch_alloc = leaf_arena_.Allocate(total_aligned);
  h_leaf_pack_.assign(total_aligned, 0.0);
  std::vector<double*> dev_ptrs(static_cast<size_t>(B), nullptr);
  size_t cursor = 0;
  for (int b = 0; b < B; ++b) {
    const Tree& t = *host_trees[static_cast<size_t>(b)];
    const size_t nl = static_cast<size_t>(t.num_leaves());
    if (nl > 0) {
      for (size_t l = 0; l < nl; ++l) {
        h_leaf_pack_[cursor + l] = t.LeafOutput(static_cast<int>(l));
      }
      dev_ptrs[static_cast<size_t>(b)] = batch_alloc.first + cursor;
      cursor += (nl + kAlign - 1) & ~(kAlign - 1);
    }
  }
  if (total_aligned > 0) {
    CopyFromHostToCUDADevice<double>(
        batch_alloc.first, h_leaf_pack_.data(), total_aligned, __FILE__, __LINE__);
  }
  for (int b = 0; b < B; ++b) {
    (*trees)[static_cast<size_t>(b)].reset(
        new CUDATree(std::move(*host_trees[static_cast<size_t>(b)]), dev_ptrs[static_cast<size_t>(b)],
                     batch_alloc.second));
  }

  if (FalcataDebug().diag) {
    const auto t_end = std::chrono::steady_clock::now();
    fprintf(stderr, "[small-batch-diag] B=%d gpu+d2h=%.2f ms host_tree+leaf_h2d=%.2f ms\n", B,
            std::chrono::duration<double, std::milli>(t_d2h - t_launch).count(),
            std::chrono::duration<double, std::milli>(t_end - t_d2h).count());
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
