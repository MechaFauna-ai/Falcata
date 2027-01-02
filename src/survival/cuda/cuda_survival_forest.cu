/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/survival_forest.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "../survival_split_math.hpp"
#include "../../boosting/predict_device_router.hpp"

namespace Falcata {

struct CUDADeviceSurvivalForest {
  int32_t device_id = 0;
  CUDAVector<int32_t> tree_node_offsets;
  CUDAVector<int32_t> node_feature;
  CUDAVector<int32_t> node_left;
  CUDAVector<int32_t> node_right;
  CUDAVector<float> node_threshold;
  CUDAVector<uint8_t> node_default_left;
  CUDAVector<int32_t> node_leaf_id;
  CUDAVector<double> leaf_mortality;
  CUDAVector<float> leaf_chf;
  CUDAVector<float> leaf_surv;
};

void CUDADeviceSurvivalForestDeleter::operator()(CUDADeviceSurvivalForest* ptr) const noexcept {
  if (ptr == nullptr) return;
  int prev_dev = -1;
  bool switched = false;
  if (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != ptr->device_id) {
    if (cudaSetDevice(ptr->device_id) == cudaSuccess) {
      switched = true;
    }
  }
  delete ptr;
  if (switched && prev_dev >= 0) {
    (void)cudaSetDevice(prev_dev);
  }
}

namespace {

constexpr int kSFBlock = 256;
constexpr int64_t kMaxPairBlocksPerLaunch = 262144;
// A log-rank node is scored group by group if it has at least this many rows per active event group, and row by row
// otherwise. The two cost about the same at 2; group by group is up to 2x slower at 1 (distinct times, no censoring).
constexpr int64_t kRowsPerActiveGroup = 3;

struct ScopedSFDeviceGuard {
  int prev_dev = -1;
  bool switched = false;
  explicit ScopedSFDeviceGuard(int target_dev) {
    int cur = -1;
    if (cudaGetDevice(&cur) == cudaSuccess) {
      prev_dev = cur;
    }
    if (cur != target_dev) {
      CUDASUCCESS_OR_FATAL(cudaSetDevice(target_dev));
      switched = true;
    }
    CudaPredictorLoadedTracker::Instance().MarkLoadedIfTegra(target_dev);
  }
  ~ScopedSFDeviceGuard() noexcept {
    if (switched && prev_dev >= 0) {
      (void)cudaSetDevice(prev_dev);
    }
  }
};

struct DeviceSplitCand {
  double score;
  int32_t feat;
  int32_t bin;
  uint8_t def_left;
};

struct DeviceSplitJob {
  int64_t start;
  int64_t end;
  int32_t feat;
  int32_t split_bin;
  uint8_t def_left;
};

struct DeviceSplitChildStats {
  int32_t n_left;
  double w_left;
  double ev_left;
  double w_right;
  double ev_right;
};

template <typename T>
__device__ __forceinline__ T SFBlockInclusiveScan(T v, int tid, T* s_warp) {
  const int lane = tid & 31;
  const int warp = tid >> 5;
  for (int off = 1; off < 32; off <<= 1) {
    const T up = __shfl_up_sync(0xFFFFFFFFu, v, off);
    if (lane >= off) v += up;
  }
  if (lane == 31) s_warp[warp] = v;
  __syncthreads();
  if (warp == 0) {
    T wv = (lane < 8) ? s_warp[lane] : static_cast<T>(0);
    for (int off = 1; off < 8; off <<= 1) {
      const T up = __shfl_up_sync(0xFFFFFFFFu, wv, off);
      if (lane >= off) wv += up;
    }
    if (lane < 8) s_warp[lane] = wv;
  }
  __syncthreads();
  if (warp > 0) v += s_warp[warp - 1];
  __syncthreads();
  return v;
}

// Histograms add 64-bit integers, because the order of atomic additions varies between runs and only integer sums
// don't depend on it. A node's terms are multiplied by a power of two chosen so that their absolute values, which add
// up to at most bound, stay below 2^62. Sums that are compared with a tight tolerance also add up the remainders of
// that rounding, in units of 2^-30: equal rows round alike, so their errors would add up instead of cancelling.
__device__ __forceinline__ int SFFixedPointShift(double bound) {
  return 61 - max(-900, min(900, ilogb(bound)));
}

__device__ __forceinline__ void SFAtomicAdd(int64_t* address, int64_t value) {
  atomicAdd(reinterpret_cast<unsigned long long*>(address), static_cast<unsigned long long>(value));  // NOLINT
}

struct SFFixedPoint {
  int64_t high;
  int32_t low;
};

__device__ __forceinline__ SFFixedPoint SFToFixedPoint(double scaled) {
  const int64_t high = llrint(scaled);
  return {high, static_cast<int32_t>(rint((scaled - static_cast<double>(high)) * 0x1p30))};
}

__device__ __forceinline__ double SFFromFixedPoint(int64_t high, int64_t low, double inv_scale) {
  return static_cast<double>(high) * inv_scale + static_cast<double>(low) * (inv_scale * 0x1p-30);
}

// Weight and event weight of a node from the same fixed-point sums as the left children, so that the right children,
// total minus left, have no error of their own. The last bin is the one of missing values: its thread has the totals.
struct SFTotals {
  double w, ev;
};

__device__ __forceinline__ SFTotals SFBroadcastTotals(double pref_w, double pref_ev, int32_t tid, int64_t* s_warp) {
  static_assert(kSurvivalMissingBin == kSFBlock - 1, "the last thread must have the bin of missing values");
  double* s_total = reinterpret_cast<double*>(s_warp);
  __syncthreads();
  if (tid == kSFBlock - 1) {
    s_total[0] = pref_w;
    s_total[1] = pref_ev;
  }
  __syncthreads();
  const SFTotals totals = {s_total[0], s_total[1]};
  __syncthreads();
  return totals;
}

// Replaces each coefficient of a node's rows by the fixed-point value of (row weight * coefficient), stored in the
// same 8 bytes. All candidate features of the node then add the same integers.
__device__ __forceinline__ void SFFixedPointRowTerms(
    const double* __restrict__ weight, const SurvivalRowMult* __restrict__ struct_rows,
    int64_t start, int64_t n_rows, int32_t tid, double scale, double* __restrict__ row_coef,
    int32_t* __restrict__ row_low = nullptr) {
  for (int64_t p = start + tid; p < start + n_rows; p += kSFBlock) {
    const SurvivalRowMult rm = struct_rows[p];
    const double w = weight[rm.desc_row] * static_cast<double>(rm.mult);
    const SFFixedPoint term = SFToFixedPoint(w * row_coef[p] * scale);
    row_coef[p] = __longlong_as_double(term.high);
    if (row_low != nullptr) row_low[p] = term.low;
  }
}

__device__ __forceinline__ int32_t SFBlockInclusiveMaxInt32(int32_t v, int tid, int32_t* s_warp) {
  const int lane = tid & 31;
  const int warp = tid >> 5;
  for (int off = 1; off < 32; off <<= 1) {
    const int32_t up = __shfl_up_sync(0xFFFFFFFFu, v, off);
    if (lane >= off && up > v) v = up;
  }
  if (lane == 31) s_warp[warp] = v;
  __syncthreads();
  if (warp == 0) {
    int32_t wv = (lane < 8) ? s_warp[lane] : -1;
    for (int off = 1; off < 8; off <<= 1) {
      const int32_t up = __shfl_up_sync(0xFFFFFFFFu, wv, off);
      if (lane >= off && up > wv) wv = up;
    }
    if (lane < 8) s_warp[lane] = wv;
  }
  __syncthreads();
  if (warp > 0) {
    const int32_t prev = s_warp[warp - 1];
    if (prev > v) v = prev;
  }
  __syncthreads();
  return v;
}

template <typename T>
__device__ __forceinline__ void SFBlockSegmentedInclusiveScan(
    T v, int32_t h, int tid, T* s_warp_v, int32_t* s_warp_h, T* out_v, int32_t* out_h) {
  const int lane = tid & 31;
  const int warp = tid >> 5;
  for (int off = 1; off < 32; off <<= 1) {
    const T up_v = __shfl_up_sync(0xFFFFFFFFu, v, off);
    const int32_t up_h = __shfl_up_sync(0xFFFFFFFFu, h, off);
    if (lane >= off && h == 0) {
      v += up_v;
      h = up_h;
    }
  }
  if (lane == 31) {
    s_warp_v[warp] = v;
    s_warp_h[warp] = h;
  }
  __syncthreads();
  if (warp == 0) {
    T wv = (lane < 8) ? s_warp_v[lane] : static_cast<T>(0);
    int32_t wh = (lane < 8) ? s_warp_h[lane] : 1;
    for (int off = 1; off < 8; off <<= 1) {
      const T up_v = __shfl_up_sync(0xFFFFFFFFu, wv, off);
      const int32_t up_h = __shfl_up_sync(0xFFFFFFFFu, wh, off);
      if (lane >= off && wh == 0) {
        wv += up_v;
        wh = up_h;
      }
    }
    if (lane < 8) {
      s_warp_v[lane] = wv;
      s_warp_h[lane] = wh;
    }
  }
  __syncthreads();
  if (warp > 0 && h == 0) {
    v += s_warp_v[warp - 1];
    h = s_warp_h[warp - 1];
  }
  __syncthreads();
  *out_v = v;
  *out_h = h;
}

// Per-node parallel precomputation for exact Mantel-Haenszel Log-Rank and Gehan-Breslow scoring.
// Runs ONCE per active node (256 threads/block) and is shared across all mtry candidate features:
//   - row_u_coef[p] = w_p * (tw_g * e_p - H_p) in fixed point, so U(b) = sum_{x<=b} row_u_coef[p]
//     (row_u_low: the remainders)
//   - row_s_coef[p] = w_p * (tw_g * e_p + H_p) in fixed point, so S(b) = sum_{x<=b} row_s_coef[p]
//   - node_term_bound[a] >= the sum of the absolute terms of either, which sets their fixed-point scale
//   - row_wdf[p]    = tw_g^2 * fpc_g * d_g at active event-group ends (0 elsewhere)
//   - row_inv_Y[p]  = 1 / Y_g at active event-group ends (0 elsewhere)
//   - active_ends[start + g] = offset within the node of the g-th active event-group end, and
//     node_num_active[a] = how many there are
__global__ void PrecomputeLogRankNodeStatsKernel(
    const int32_t* __restrict__ time_group,
    const uint8_t* __restrict__ event,
    const double* __restrict__ weight,
    const SurvivalRowMult* __restrict__ struct_rows,
    const int64_t* __restrict__ node_starts,
    const int64_t* __restrict__ node_ends,
    const double* __restrict__ node_w_totals,
    int32_t criterion,
    double* __restrict__ row_u_coef,
    int32_t* __restrict__ row_u_low,
    double* __restrict__ row_s_coef,
    double* __restrict__ row_wdf,
    double* __restrict__ row_inv_Y,
    int32_t* __restrict__ active_ends,
    int32_t* __restrict__ node_num_active,
    double* __restrict__ node_term_bound) {
  const int32_t a = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t start = node_starts[a];
  const int64_t end = node_ends[a];
  const int64_t n_rows = end - start;
  const double node_w_total = node_w_totals[a];
  if (n_rows < 2 || !(node_w_total > SurvivalMath::kEps)) {
    if (tid == 0) {
      node_num_active[a] = 0;
      node_term_bound[a] = 0.0;
    }
    return;
  }

  __shared__ int32_t s_tg[kSFBlock + 1];
  __shared__ double s_tw_rev[kSFBlock];
  __shared__ double s_dwarp[8];
  __shared__ int64_t s_lwarp[8];
  __shared__ int32_t s_iwarp[8];

  // Pass 1: forward parallel tile scan over descending-time rows using segmented event
  // accumulation (no prefix subtraction, so censored-only groups have exact zero event weight).
  double Y_carry = 0.0;
  int64_t n_carry = 0;
  double ev_carry = 0.0;
  int64_t ev_cnt_carry = 0;
  int32_t num_active = 0;

  for (int64_t tile = 0; tile < n_rows; tile += kSFBlock) {
    const int32_t tile_len = static_cast<int32_t>(
        min(static_cast<int64_t>(kSFBlock), n_rows - tile));
    double w_i = 0.0;
    double evw_i = 0.0;
    int64_t ev_cnt_i = 0;
    int64_t mult_i = 0;
    if (tid < tile_len) {
      const SurvivalRowMult rm = struct_rows[start + tile + tid];
      s_tg[tid] = time_group[rm.desc_row];
      w_i = weight[rm.desc_row] * static_cast<double>(rm.mult);
      if (event[rm.desc_row] != 0u) {
        evw_i = w_i;
        ev_cnt_i = 1;
      }
      mult_i = static_cast<int64_t>(rm.mult);
    }
    if (tid == 0) {
      s_tg[tile_len] = (tile + tile_len < n_rows)
                           ? time_group[struct_rows[start + tile + tile_len].desc_row]
                           : -1;
    }
    __syncthreads();

    const bool is_end = (tid < tile_len) &&
                        ((tile + tid + 1 == n_rows) || (s_tg[tid] != s_tg[tid + 1]));
    const int32_t is_head =
        (tid >= tile_len) ? 1 : ((tid > 0 && s_tg[tid] != s_tg[tid - 1]) ? 1 : 0);

    const double y_pref = SFBlockInclusiveScan<double>(w_i, tid, s_dwarp);
    const int64_t n_pref = SFBlockInclusiveScan<int64_t>(mult_i, tid, s_lwarp);
    double seg_ev = 0.0;
    int32_t seg_has_head = 0;
    SFBlockSegmentedInclusiveScan<double>(evw_i, is_head, tid, s_dwarp, s_iwarp,
                                          &seg_ev, &seg_has_head);
    int64_t seg_ev_cnt = 0;
    int32_t seg_cnt_head = 0;
    SFBlockSegmentedInclusiveScan<int64_t>(ev_cnt_i, is_head, tid, s_lwarp, s_iwarp,
                                           &seg_ev_cnt, &seg_cnt_head);

    bool is_active = false;
    if (tid < tile_len) {
      const int64_t p = start + tile + tid;
      if (is_end) {
        const int64_t ev_cnt_k = (seg_cnt_head != 0) ? seg_ev_cnt : (ev_cnt_carry + seg_ev_cnt);
        const double d_k = (ev_cnt_k > 0)
                               ? ((seg_has_head != 0) ? seg_ev : (ev_carry + seg_ev))
                               : 0.0;
        const double y_here = Y_carry + y_pref;
        const int64_t n_here = n_carry + n_pref;
        const int32_t n_here_i32 = (n_here > static_cast<int64_t>(INT32_MAX))
                                       ? INT32_MAX
                                       : static_cast<int32_t>(n_here);
        const double fpc = (d_k > 0.0) ? SurvivalMath::ComputeLogRankFPC(y_here, d_k, n_here_i32) : 0.0;
        if (d_k > 0.0 && fpc > 0.0 && y_here > SurvivalMath::kEps) {
          const double tw = (criterion == kSurvivalCriterionBreslow)
                                ? (y_here / node_w_total)
                                : 1.0;
          const double inv_Y = 1.0 / y_here;
          row_u_coef[p] = tw * d_k * inv_Y;
          row_s_coef[p] = tw;
          row_wdf[p] = tw * tw * fpc * d_k;
          is_active = true;
          row_inv_Y[p] = inv_Y;
        } else {
          row_u_coef[p] = 0.0;
          row_s_coef[p] = 0.0;
          row_wdf[p] = 0.0;
          row_inv_Y[p] = 0.0;
        }
      } else {
        row_u_coef[p] = 0.0;
        row_s_coef[p] = 0.0;
        row_wdf[p] = 0.0;
        row_inv_Y[p] = 0.0;
      }
    }

    const int32_t active_pref = SFBlockInclusiveScan<int32_t>(is_active ? 1 : 0, tid, s_iwarp);
    if (is_active) {
      active_ends[start + num_active + active_pref - 1] = static_cast<int32_t>(tile + tid);
    }

    // Broadcast tile totals and unfinished trailing-group carries via shared memory.
    if (tid == tile_len - 1) {
      s_dwarp[0] = y_pref;
      s_lwarp[0] = n_pref;
      s_dwarp[1] = is_end ? 0.0 : ((seg_has_head != 0) ? seg_ev : (ev_carry + seg_ev));
      s_lwarp[1] = is_end ? 0LL : ((seg_cnt_head != 0) ? seg_ev_cnt : (ev_cnt_carry + seg_ev_cnt));
      s_iwarp[0] = active_pref;
    }
    __syncthreads();
    Y_carry += s_dwarp[0];
    n_carry += s_lwarp[0];
    ev_carry = s_dwarp[1];
    ev_cnt_carry = s_lwarp[1];
    num_active += s_iwarp[0];
    __syncthreads();
  }
  if (tid == 0) node_num_active[a] = num_active;

  // Pass 2: backward parallel tile scan to compute cumulative H[p] and broadcast grp_tw to every
  // row in each time group, producing exact linear row coefficients row_u_coef and row_s_coef.
  double H_carry = 0.0;
  double tw_carry = 0.0;
  const int64_t num_tiles = (n_rows + kSFBlock - 1) / kSFBlock;

  for (int64_t t_idx = num_tiles - 1; t_idx >= 0; --t_idx) {
    const int64_t tile = t_idx * kSFBlock;
    const int32_t tile_len = static_cast<int32_t>(
        min(static_cast<int64_t>(kSFBlock), n_rows - tile));
    // Reversed index r = 0..tile_len-1 corresponds to row p = start + tile + (tile_len - 1 - r).
    double h_rev = 0.0;
    double tw_rev = 0.0;
    bool is_end_rev = false;
    if (tid < tile_len) {
      const int64_t p = start + tile + (tile_len - 1 - tid);
      s_tg[tid] = time_group[struct_rows[p].desc_row];
      h_rev = row_u_coef[p];
      tw_rev = row_s_coef[p];
    }
    if (tid == 0) {
      s_tg[tile_len] = (tile + tile_len < n_rows)
                           ? time_group[struct_rows[start + tile + tile_len].desc_row]
                           : -1;
    }
    __syncthreads();

    if (tid < tile_len) {
      // In forward order, p is a group end iff p == end - 1 or tg(p) != tg(p + 1).
      // In reverse order, p + 1 is at rev index tid - 1 (or tile_len for tid == 0).
      const int32_t next_fwd_tg = (tid == 0) ? s_tg[tile_len] : s_tg[tid - 1];
      is_end_rev = (tid == 0 && (tile + tile_len == n_rows)) || (s_tg[tid] != next_fwd_tg);
    }
    const double h_suf = SFBlockInclusiveScan<double>(h_rev, tid, s_dwarp);
    const int32_t nearest_end = SFBlockInclusiveMaxInt32(is_end_rev ? tid : -1, tid, s_iwarp);
    s_tw_rev[tid] = tw_rev;
    __syncthreads();

    if (tid < tile_len) {
      const int64_t p = start + tile + (tile_len - 1 - tid);
      const double my_H = H_carry + h_suf;
      const double my_tw = (nearest_end >= 0) ? s_tw_rev[nearest_end] : tw_carry;
      const double ev_term = (event[struct_rows[p].desc_row] != 0u) ? my_tw : 0.0;
      row_u_coef[p] = ev_term - my_H;
      row_s_coef[p] = ev_term + my_H;
    }

    if (tid == tile_len - 1) {
      s_dwarp[0] = h_suf;
      s_dwarp[1] = (nearest_end >= 0) ? s_tw_rev[nearest_end] : tw_carry;
    }
    __syncthreads();
    H_carry += s_dwarp[0];
    tw_carry = s_dwarp[1];
    __syncthreads();
  }

  // tw_g <= 1 and H_p <= H_carry, which is now the sum over all groups.
  const double term_bound = node_w_total * (1.0 + H_carry);
  if (tid == 0) node_term_bound[a] = term_bound;
  const double scale = ldexp(1.0, SFFixedPointShift(term_bound));
  SFFixedPointRowTerms(weight, struct_rows, start, n_rows, tid, scale, row_u_coef, row_u_low);
  SFFixedPointRowTerms(weight, struct_rows, start, n_rows, tid, scale, row_s_coef);
}

// Fast exact Mantel-Haenszel Log-Rank and Gehan-Breslow split scorer across (active_node, feature_slot).
// Uses O(n/256) parallel integer SMEM histograms + prefix scans for U(b), S(b), w_L(b), ev_L(b),
// and the exact quadratic variance V(b) over the node's active event groups, in one of two ways:
//   - at least kRowsPerActiveGroup rows per active group (tied times): between two group ends, add the rows to a
//     cumulative at-risk histogram in parallel, then one prefix scan per group, O(n/256 + groups)
//   - otherwise: a division-free, branch-uniform sweep over all rows, O(n)
// Both visit the same groups in the same order and count at-risk weight in integers, so V(b) is bit-identical.
template <bool kUnweighted>
__global__ void ScoreExactLogRankKernel(
    const uint8_t* __restrict__ binned_cols,
    int32_t nrow,
    const uint8_t* __restrict__ event,
    const double* __restrict__ weight,
    const int32_t* __restrict__ feat_bin_counts,
    const SurvivalRowMult* __restrict__ struct_rows,
    const int64_t* __restrict__ row_u_coef,
    const int32_t* __restrict__ row_u_low,
    const int64_t* __restrict__ row_s_coef,
    const double* __restrict__ row_wdf,
    const double* __restrict__ row_inv_Y,
    const int32_t* __restrict__ active_ends,
    const int32_t* __restrict__ node_num_active,
    const double* __restrict__ node_term_bound,
    const int64_t* __restrict__ node_starts,
    const int64_t* __restrict__ node_ends,
    const double* __restrict__ node_w_totals,
    const double* __restrict__ node_ev_totals,
    const int32_t* __restrict__ sampled_feats,
    const double* __restrict__ feat_weight,
    int32_t mtry,
    int64_t pair_offset,
    int64_t total_pairs,
    double min_samples_leaf,
    double min_events_leaf,
    DeviceSplitCand* __restrict__ out_cands) {
  const int64_t pair_idx = pair_offset + static_cast<int64_t>(blockIdx.x);
  if (pair_idx >= total_pairs) return;
  const int32_t a = static_cast<int32_t>(pair_idx / static_cast<int64_t>(mtry));
  const int32_t feat = sampled_feats[pair_idx];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const double fw = feat_weight[feat];

  const int64_t start = node_starts[a];
  const int64_t end = node_ends[a];
  const int64_t n_rows = end - start;
  const int32_t nbins = feat_bin_counts[feat];
  const double node_w_total = node_w_totals[a];
  const double node_ev_total = node_ev_totals[a];

  if (nbins < 2 || n_rows < 2 || !(fw > 0.0) ||
      !SurvivalMath::MeetsMinBound(node_w_total, 2.0 * min_samples_leaf) ||
      !SurvivalMath::MeetsMinBound(node_ev_total, 2.0 * min_events_leaf)) {
    if (tid == 0) {
      out_cands[pair_idx] = {-1.0, -1, -1, 1u};
    }
    return;
  }

  const int32_t n_splits = nbins - 1;
  const uint8_t* col = binned_cols + static_cast<size_t>(feat) * static_cast<size_t>(nrow);

  // Row weights in fixed point: the row multiplicity itself without weights.
  const int w_shift = kUnweighted ? 0 : SFFixedPointShift(node_w_total);
  const double w_scale = ldexp(1.0, w_shift);
  const double w_inv = ldexp(1.0, -w_shift);
  const double term_inv = ldexp(1.0, -SFFixedPointShift(node_term_bound[a]));
  const auto fixed_weight = [&](const SurvivalRowMult& rm) -> SFFixedPoint {
    if (kUnweighted) return {static_cast<int64_t>(rm.mult), 0};
    return SFToFixedPoint(weight[rm.desc_row] * static_cast<double>(rm.mult) * w_scale);
  };

  // Shared histograms for O(n/256) U(b), S(b), w_L(b), ev_L(b) + NaN detection.
  __shared__ int64_t s_w[256];
  __shared__ int64_t s_ev[256];
  __shared__ int64_t s_wu[256];
  __shared__ int64_t s_ws[256];
  __shared__ int64_t s_u_low[256];
  __shared__ int64_t s_w_low[kUnweighted ? 1 : 256];
  __shared__ int64_t s_ev_low[kUnweighted ? 1 : 256];
  __shared__ int32_t s_cnt[256];
  __shared__ int64_t s_lwarp[8];

  s_w[tid] = 0;
  s_ev[tid] = 0;
  s_wu[tid] = 0;
  s_ws[tid] = 0;
  s_u_low[tid] = 0;
  if constexpr (!kUnweighted) {
    s_w_low[tid] = 0;
    s_ev_low[tid] = 0;
  }
  s_cnt[tid] = 0;
  __syncthreads();

  for (int64_t i = tid; i < n_rows; i += kSFBlock) {
    const int64_t p = start + i;
    const SurvivalRowMult rm = struct_rows[p];
    const uint8_t bin_r = col[rm.desc_row];
    const SFFixedPoint w_r = fixed_weight(rm);
    SFAtomicAdd(&s_w[bin_r], w_r.high);
    if (event[rm.desc_row] != 0u) SFAtomicAdd(&s_ev[bin_r], w_r.high);
    if constexpr (!kUnweighted) {
      SFAtomicAdd(&s_w_low[bin_r], w_r.low);
      if (event[rm.desc_row] != 0u) SFAtomicAdd(&s_ev_low[bin_r], w_r.low);
    }
    SFAtomicAdd(&s_wu[bin_r], row_u_coef[p]);
    SFAtomicAdd(&s_u_low[bin_r], row_u_low[p]);
    SFAtomicAdd(&s_ws[bin_r], row_s_coef[p]);
    atomicAdd(&s_cnt[bin_r], 1);
  }
  __syncthreads();

  const bool has_nan = (s_cnt[kSurvivalMissingBin] > 0);
  const int64_t nan_wu = s_wu[kSurvivalMissingBin];
  const int64_t nan_u_low = s_u_low[kSurvivalMissingBin];
  const int64_t nan_ws = s_ws[kSurvivalMissingBin];
  const bool eval_bin = (tid < n_splits) && (tid == 0 || s_cnt[tid] > 0);

  int64_t w_low = 0;
  int64_t ev_low = 0;
  int64_t nan_w_low = 0;
  int64_t nan_ev_low = 0;
  if constexpr (!kUnweighted) {
    nan_w_low = s_w_low[kSurvivalMissingBin];
    nan_ev_low = s_ev_low[kSurvivalMissingBin];
    w_low = SFBlockInclusiveScan<int64_t>(s_w_low[tid], tid, s_lwarp);
    ev_low = SFBlockInclusiveScan<int64_t>(s_ev_low[tid], tid, s_lwarp);
  }
  const double nan_w = SFFromFixedPoint(s_w[kSurvivalMissingBin], nan_w_low, w_inv);
  const double nan_ev = SFFromFixedPoint(s_ev[kSurvivalMissingBin], nan_ev_low, w_inv);
  const double pref_w = SFFromFixedPoint(SFBlockInclusiveScan<int64_t>(s_w[tid], tid, s_lwarp), w_low, w_inv);
  const double pref_ev = SFFromFixedPoint(SFBlockInclusiveScan<int64_t>(s_ev[tid], tid, s_lwarp), ev_low, w_inv);
  const SFTotals totals = SFBroadcastTotals(pref_w, pref_ev, tid, s_lwarp);
  const double total_w = totals.w;
  const double total_ev = totals.ev;
  const int64_t pref_wu = SFBlockInclusiveScan<int64_t>(s_wu[tid], tid, s_lwarp);
  const int64_t pref_u_low = SFBlockInclusiveScan<int64_t>(s_u_low[tid], tid, s_lwarp);
  const int64_t pref_ws = SFBlockInclusiveScan<int64_t>(s_ws[tid], tid, s_lwarp);
  const double U_dr = SFFromFixedPoint(pref_wu, pref_u_low, term_inv);
  const double S_dr = static_cast<double>(pref_ws) * term_inv;
  const double U_dl = SFFromFixedPoint(pref_wu + nan_wu, pref_u_low + nan_u_low, term_inv);
  const double S_dl = static_cast<double>(pref_ws + nan_ws) * term_inv;

  // Reuse SMEM for tiled division-free variance V_dr / V_dl accumulation.
  __shared__ uint8_t s_bin[kSFBlock];
  __shared__ int32_t s_mult[kSFBlock];
  int64_t* s_tw = s_w;
  double* s_wdf = reinterpret_cast<double*>(s_wu);
  double* s_invY = reinterpret_cast<double*>(s_ws);

  int32_t Y_L_i = 0;
  int64_t Y_L_w = 0;
  int64_t Y_nan_w = 0;
  double V_dr = 0.0;
  double V_dl = 0.0;

  const int32_t num_active = node_num_active[a];
  if (static_cast<int64_t>(num_active) * kRowsPerActiveGroup <= n_rows) {
    int32_t* s_iwarp = reinterpret_cast<int32_t*>(s_lwarp);
    s_mult[tid] = 0;
    s_tw[tid] = 0;
    __syncthreads();

    int64_t seg_begin = 0;
    for (int32_t g = 0; g < num_active; ++g) {
      const int64_t group_end = active_ends[start + g];
      for (int64_t i = seg_begin + tid; i <= group_end; i += kSFBlock) {
        const SurvivalRowMult rm = struct_rows[start + i];
        const uint8_t bin_r = col[rm.desc_row];
        if (kUnweighted) {
          atomicAdd(&s_mult[bin_r], rm.mult);
        } else {
          SFAtomicAdd(&s_tw[bin_r], fixed_weight(rm).high);
        }
      }
      __syncthreads();
      seg_begin = group_end + 1;

      // The scan synchronizes after every thread has read the histogram.
      int64_t y_l = 0;
      if (kUnweighted) {
        Y_nan_w = s_mult[kSurvivalMissingBin];
        y_l = SFBlockInclusiveScan<int32_t>(s_mult[tid], tid, s_iwarp);
      } else {
        Y_nan_w = s_tw[kSurvivalMissingBin];
        y_l = SFBlockInclusiveScan<int64_t>(s_tw[tid], tid, s_lwarp);
      }
      if (eval_bin) {
        const double wdf = row_wdf[start + group_end];
        const double inv_y = row_inv_Y[start + group_end];
        const double r_dr = fmin(1.0, fmax(0.0, static_cast<double>(y_l) * w_inv * inv_y));
        V_dr += wdf * r_dr * (1.0 - r_dr);
        if (has_nan) {
          const double r_dl = fmin(1.0, fmax(0.0, static_cast<double>(y_l + Y_nan_w) * w_inv * inv_y));
          V_dl += wdf * r_dl * (1.0 - r_dl);
        }
      }
    }
  } else if (!has_nan) {
    for (int64_t tile = 0; tile < n_rows; tile += kSFBlock) {
      const int32_t tile_len = static_cast<int32_t>(
          min(static_cast<int64_t>(kSFBlock), n_rows - tile));
      if (tid < tile_len) {
        const int64_t p = start + tile + tid;
        const SurvivalRowMult rm = struct_rows[p];
        s_bin[tid] = col[rm.desc_row];
        if (kUnweighted) {
          s_mult[tid] = rm.mult;
        } else {
          s_tw[tid] = fixed_weight(rm).high;
        }
        s_wdf[tid] = row_wdf[p];
        s_invY[tid] = row_inv_Y[p];
      }
      __syncthreads();

      for (int32_t j = 0; j < tile_len; ++j) {
        if (eval_bin && static_cast<int32_t>(s_bin[j]) <= tid) {
          if (kUnweighted) {
            Y_L_i += s_mult[j];
          } else {
            Y_L_w += s_tw[j];
          }
        }
        const double wdf = s_wdf[j];
        if (wdf > 0.0 && eval_bin) {
          const double y_lf = kUnweighted ? static_cast<double>(Y_L_i) : (static_cast<double>(Y_L_w) * w_inv);
          const double ratio = fmin(1.0, fmax(0.0, y_lf * s_invY[j]));
          V_dr += wdf * ratio * (1.0 - ratio);
        }
      }
      __syncthreads();
    }
  } else {
    for (int64_t tile = 0; tile < n_rows; tile += kSFBlock) {
      const int32_t tile_len = static_cast<int32_t>(
          min(static_cast<int64_t>(kSFBlock), n_rows - tile));
      if (tid < tile_len) {
        const int64_t p = start + tile + tid;
        const SurvivalRowMult rm = struct_rows[p];
        s_bin[tid] = col[rm.desc_row];
        if (kUnweighted) {
          s_mult[tid] = rm.mult;
        } else {
          s_tw[tid] = fixed_weight(rm).high;
        }
        s_wdf[tid] = row_wdf[p];
        s_invY[tid] = row_inv_Y[p];
      }
      __syncthreads();

      for (int32_t j = 0; j < tile_len; ++j) {
        const uint8_t bin_r = s_bin[j];
        if (bin_r == kSurvivalMissingBin) {
          Y_nan_w += kUnweighted ? static_cast<int64_t>(s_mult[j]) : s_tw[j];
        } else if (eval_bin && static_cast<int32_t>(bin_r) <= tid) {
          if (kUnweighted) {
            Y_L_i += s_mult[j];
          } else {
            Y_L_w += s_tw[j];
          }
        }
        const double wdf = s_wdf[j];
        if (wdf > 0.0 && eval_bin) {
          const int64_t y_l = kUnweighted ? static_cast<int64_t>(Y_L_i) : Y_L_w;
          const double inv_y = s_invY[j];
          const double r_dr = fmin(1.0, fmax(0.0, static_cast<double>(y_l) * w_inv * inv_y));
          V_dr += wdf * r_dr * (1.0 - r_dr);
          const double r_dl = fmin(1.0, fmax(0.0, static_cast<double>(y_l + Y_nan_w) * w_inv * inv_y));
          V_dl += wdf * r_dl * (1.0 - r_dl);
        }
      }
      __syncthreads();
    }
  }

  double best_sc = -1.0;
  int32_t best_bin = -1;
  uint8_t best_dl = 1u;
  if (eval_bin) {
    {
      const double raw_sc = SurvivalMath::FinalizeLogRankScore(
          U_dr, V_dr, S_dr, pref_w, total_w - pref_w, pref_ev, total_ev - pref_ev,
          min_samples_leaf, min_events_leaf);
      const double sc = (raw_sc > 0.0) ? (raw_sc * fw) : -1.0;
      const uint8_t dl = has_nan ? 0u : 1u;
      if (SurvivalMath::IsBetterSplit(sc, feat, tid, dl,
                                      best_sc, (best_bin >= 0) ? feat : -1, best_bin, best_dl)) {
        best_sc = sc;
        best_bin = tid;
        best_dl = dl;
      }
    }
    if (has_nan) {
      const double w_l = pref_w + nan_w;
      const double e_l = pref_ev + nan_ev;
      const double raw_sc = SurvivalMath::FinalizeLogRankScore(
          U_dl, V_dl, S_dl, w_l, total_w - w_l, e_l, total_ev - e_l,
          min_samples_leaf, min_events_leaf);
      const double sc = (raw_sc > 0.0) ? (raw_sc * fw) : -1.0;
      if (SurvivalMath::IsBetterSplit(sc, feat, tid, 1u,
                                      best_sc, (best_bin >= 0) ? feat : -1, best_bin, best_dl)) {
        best_sc = sc;
        best_bin = tid;
        best_dl = 1u;
      }
    }
  }

  __shared__ double s_best_sc[kSFBlock];
  __shared__ int32_t s_best_bin[kSFBlock];
  __shared__ uint8_t s_best_dl[kSFBlock];
  s_best_sc[tid] = best_sc;
  s_best_bin[tid] = best_bin;
  s_best_dl[tid] = best_dl;
  __syncthreads();

  for (int off = kSFBlock >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      const double osc = s_best_sc[tid + off];
      const int32_t obin = s_best_bin[tid + off];
      const uint8_t odl = s_best_dl[tid + off];
      const int32_t ofeat = (obin >= 0) ? feat : -1;
      const int32_t cfeat = (s_best_bin[tid] >= 0) ? feat : -1;
      if (ofeat >= 0 &&
          SurvivalMath::IsBetterSplit(osc, ofeat, obin, odl,
                                      s_best_sc[tid], cfeat, s_best_bin[tid], s_best_dl[tid])) {
        s_best_sc[tid] = osc;
        s_best_bin[tid] = obin;
        s_best_dl[tid] = odl;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    if (s_best_bin[0] >= 0) {
      out_cands[pair_idx] = {s_best_sc[0], feat, s_best_bin[0], s_best_dl[0]};
    } else {
      out_cands[pair_idx] = {-1.0, -1, -1, 1u};
    }
  }
}

// Parallel 256-thread Martingale residual computation: centered m_i, unbiased finite-sample
// variance S^2_m, and sum_i w_i |m_i| across all active nodes simultaneously.
__global__ void ComputeNodeMartingaleResidualsKernel(
    const int32_t* __restrict__ time_group,
    const uint8_t* __restrict__ event,
    const double* __restrict__ weight,
    const SurvivalRowMult* __restrict__ struct_rows,
    const int64_t* __restrict__ node_starts,
    const int64_t* __restrict__ node_ends,
    const double* __restrict__ node_w_totals,
    double* __restrict__ out_row_m,
    double* __restrict__ out_node_var_m,
    double* __restrict__ out_node_abs_scale) {
  const int32_t a = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const int64_t start = node_starts[a];
  const int64_t end = node_ends[a];
  const int64_t n_rows = end - start;
  const double node_w_total = node_w_totals[a];
  if (n_rows < 2 || !(node_w_total > SurvivalMath::kEps)) {
    if (tid == 0) {
      out_node_var_m[a] = 0.0;
      out_node_abs_scale[a] = 0.0;
    }
    return;
  }

  __shared__ int32_t s_tg[kSFBlock + 1];
  __shared__ double s_red1[kSFBlock];
  __shared__ double s_red2[kSFBlock];
  __shared__ double s_dwarp[8];
  __shared__ int64_t s_lwarp[8];
  __shared__ int32_t s_iwarp[8];

  // Pass 1: forward parallel tile scan using segmented event accumulation (no prefix subtraction)
  // to compute d_k / Y_running at each time-group end.
  double Y_carry = 0.0;
  int64_t n_carry = 0;
  double ev_carry = 0.0;
  int64_t ev_cnt_carry = 0;

  for (int64_t tile = 0; tile < n_rows; tile += kSFBlock) {
    const int32_t tile_len = static_cast<int32_t>(
        min(static_cast<int64_t>(kSFBlock), n_rows - tile));
    double w_i = 0.0;
    double evw_i = 0.0;
    int64_t ev_cnt_i = 0;
    int64_t mult_i = 0;
    if (tid < tile_len) {
      const SurvivalRowMult rm = struct_rows[start + tile + tid];
      s_tg[tid] = time_group[rm.desc_row];
      w_i = weight[rm.desc_row] * static_cast<double>(rm.mult);
      if (event[rm.desc_row] != 0u) {
        evw_i = w_i;
        ev_cnt_i = 1;
      }
      mult_i = static_cast<int64_t>(rm.mult);
    }
    if (tid == 0) {
      s_tg[tile_len] = (tile + tile_len < n_rows)
                           ? time_group[struct_rows[start + tile + tile_len].desc_row]
                           : -1;
    }
    __syncthreads();

    const bool is_end = (tid < tile_len) &&
                        ((tile + tid + 1 == n_rows) || (s_tg[tid] != s_tg[tid + 1]));
    const int32_t is_head =
        (tid >= tile_len) ? 1 : ((tid > 0 && s_tg[tid] != s_tg[tid - 1]) ? 1 : 0);

    const double y_pref = SFBlockInclusiveScan<double>(w_i, tid, s_dwarp);
    const int64_t n_pref = SFBlockInclusiveScan<int64_t>(mult_i, tid, s_lwarp);
    double seg_ev = 0.0;
    int32_t seg_has_head = 0;
    SFBlockSegmentedInclusiveScan<double>(evw_i, is_head, tid, s_dwarp, s_iwarp,
                                          &seg_ev, &seg_has_head);
    int64_t seg_ev_cnt = 0;
    int32_t seg_cnt_head = 0;
    SFBlockSegmentedInclusiveScan<int64_t>(ev_cnt_i, is_head, tid, s_lwarp, s_iwarp,
                                           &seg_ev_cnt, &seg_cnt_head);

    if (tid < tile_len) {
      double h_inc = 0.0;
      if (is_end) {
        const int64_t ev_cnt_k = (seg_cnt_head != 0) ? seg_ev_cnt : (ev_cnt_carry + seg_ev_cnt);
        const double d_k = (ev_cnt_k > 0)
                               ? ((seg_has_head != 0) ? seg_ev : (ev_carry + seg_ev))
                               : 0.0;
        const double y_here = Y_carry + y_pref;
        if (d_k > 0.0 && y_here > SurvivalMath::kEps) {
          h_inc = d_k / y_here;
        }
      }
      out_row_m[start + tile + tid] = h_inc;
    }

    if (tid == tile_len - 1) {
      s_dwarp[0] = y_pref;
      s_lwarp[0] = n_pref;
      s_dwarp[1] = is_end ? 0.0 : ((seg_has_head != 0) ? seg_ev : (ev_carry + seg_ev));
      s_lwarp[1] = is_end ? 0LL : ((seg_cnt_head != 0) ? seg_ev_cnt : (ev_cnt_carry + seg_ev_cnt));
    }
    __syncthreads();
    Y_carry += s_dwarp[0];
    n_carry += s_lwarp[0];
    ev_carry = s_dwarp[1];
    ev_cnt_carry = s_lwarp[1];
    __syncthreads();
  }

  const int64_t n_total_mult = n_carry;
  if (n_total_mult < 2) {
    if (tid == 0) {
      out_node_var_m[a] = 0.0;
      out_node_abs_scale[a] = 0.0;
    }
    return;
  }

  // Pass 2: backward parallel suffix sum of out_row_m (since h_inc is non-zero only at each
  // time-group end, the suffix sum is automatically constant across all tied rows of each group!)
  // plus parallel accumulation of sum_wm.
  double H_carry = 0.0;
  double local_sum_wm = 0.0;
  const int64_t num_tiles = (n_rows + kSFBlock - 1) / kSFBlock;

  for (int64_t t_idx = num_tiles - 1; t_idx >= 0; --t_idx) {
    const int64_t tile = t_idx * kSFBlock;
    const int32_t tile_len = static_cast<int32_t>(
        min(static_cast<int64_t>(kSFBlock), n_rows - tile));
    double h_rev = 0.0;
    if (tid < tile_len) {
      const int64_t p = start + tile + (tile_len - 1 - tid);
      h_rev = out_row_m[p];
    }
    const double h_suf = SFBlockInclusiveScan<double>(h_rev, tid, s_dwarp);
    if (tid < tile_len) {
      const int64_t p = start + tile + (tile_len - 1 - tid);
      const SurvivalRowMult rm = struct_rows[p];
      const double cum_H = H_carry + h_suf;
      const double ev = (event[rm.desc_row] != 0u) ? 1.0 : 0.0;
      const double m = ev - cum_H;
      out_row_m[p] = m;
      const double w = weight[rm.desc_row] * static_cast<double>(rm.mult);
      local_sum_wm += w * m;
    }
    if (tid == tile_len - 1) {
      s_dwarp[0] = h_suf;
    }
    __syncthreads();
    H_carry += s_dwarp[0];
    __syncthreads();
  }

  s_red1[tid] = local_sum_wm;
  __syncthreads();
  for (int off = kSFBlock >> 1; off > 0; off >>= 1) {
    if (tid < off) s_red1[tid] += s_red1[tid + off];
    __syncthreads();
  }
  const double m_bar = s_red1[0] / node_w_total;
  __syncthreads();

  // Pass 3: 100% parallel centering + variance & abs_scale reduction.
  double local_wm2 = 0.0;
  double local_abs = 0.0;
  for (int64_t p = tid; p < n_rows; p += kSFBlock) {
    const double mc = out_row_m[start + p] - m_bar;
    out_row_m[start + p] = mc;
    const SurvivalRowMult rm = struct_rows[start + p];
    const double w = weight[rm.desc_row] * static_cast<double>(rm.mult);
    local_wm2 += w * mc * mc;
    local_abs += w * fabs(mc);
  }
  s_red1[tid] = local_wm2;
  s_red2[tid] = local_abs;
  __syncthreads();
  for (int off = kSFBlock >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      s_red1[tid] += s_red1[tid + off];
      s_red2[tid] += s_red2[tid + off];
    }
    __syncthreads();
  }
  const double abs_scale = s_red2[0];
  SFFixedPointRowTerms(weight, struct_rows, start, n_rows, tid, ldexp(1.0, SFFixedPointShift(abs_scale)), out_row_m);
  if (tid == 0) {
    const double denom = node_w_total * (1.0 - 1.0 / static_cast<double>(n_total_mult));
    out_node_var_m[a] = (denom > SurvivalMath::kEps) ? (s_red1[0] / denom) : 0.0;
    out_node_abs_scale[a] = abs_scale;
  }
}

// Left sums of a linear split statistic (logrank_score, maxstat, cindex) for the split after bin tid.
struct SFLinearSums {
  double pref_w, pref_ev, pref_m;  // bins <= tid
  double nan_w, nan_ev;            // rows with a missing value
  double total_w, total_ev;        // all rows
  double pref_nan_m;               // bins <= tid and missing values
  bool has_nan;
  bool eval_bin;
};

__device__ __forceinline__ SFLinearSums SFLinearHistogram(
    const uint8_t* __restrict__ col, const uint8_t* __restrict__ event, const double* __restrict__ weight,
    const SurvivalRowMult* __restrict__ struct_rows, const int64_t* __restrict__ row_terms,
    int64_t start, int64_t n_rows, int32_t n_splits, int32_t tid, double node_w_total, double term_bound,
    int64_t* s_w, int64_t* s_ev, int64_t* s_m, int64_t* s_w_low, int64_t* s_ev_low, int32_t* s_cnt,
    int64_t* s_lwarp) {
  const int w_shift = SFFixedPointShift(node_w_total);
  const double w_scale = ldexp(1.0, w_shift);
  s_w[tid] = 0;
  s_ev[tid] = 0;
  s_m[tid] = 0;
  s_w_low[tid] = 0;
  s_ev_low[tid] = 0;
  s_cnt[tid] = 0;
  __syncthreads();

  for (int64_t p = start + tid; p < start + n_rows; p += kSFBlock) {
    const SurvivalRowMult rm = struct_rows[p];
    const uint8_t bin_r = col[rm.desc_row];
    const SFFixedPoint w = SFToFixedPoint(weight[rm.desc_row] * static_cast<double>(rm.mult) * w_scale);
    const bool is_event = event[rm.desc_row] != 0u;
    SFAtomicAdd(&s_w[bin_r], w.high);
    if (is_event) SFAtomicAdd(&s_ev[bin_r], w.high);
    if (w.low != 0) {  // never without weights
      SFAtomicAdd(&s_w_low[bin_r], w.low);
      if (is_event) SFAtomicAdd(&s_ev_low[bin_r], w.low);
    }
    SFAtomicAdd(&s_m[bin_r], row_terms[p]);
    atomicAdd(&s_cnt[bin_r], 1);
  }
  __syncthreads();

  const double w_inv = ldexp(1.0, -w_shift);
  const double m_inv = ldexp(1.0, -SFFixedPointShift(term_bound));
  SFLinearSums out;
  out.has_nan = (s_cnt[kSurvivalMissingBin] > 0);
  out.eval_bin = (tid < n_splits) && (tid == 0 || s_cnt[tid] > 0);
  out.nan_w = SFFromFixedPoint(s_w[kSurvivalMissingBin], s_w_low[kSurvivalMissingBin], w_inv);
  out.nan_ev = SFFromFixedPoint(s_ev[kSurvivalMissingBin], s_ev_low[kSurvivalMissingBin], w_inv);
  const int64_t nan_m = s_m[kSurvivalMissingBin];
  const int64_t w_low = SFBlockInclusiveScan<int64_t>(s_w_low[tid], tid, s_lwarp);
  const int64_t ev_low = SFBlockInclusiveScan<int64_t>(s_ev_low[tid], tid, s_lwarp);
  out.pref_w = SFFromFixedPoint(SFBlockInclusiveScan<int64_t>(s_w[tid], tid, s_lwarp), w_low, w_inv);
  out.pref_ev = SFFromFixedPoint(SFBlockInclusiveScan<int64_t>(s_ev[tid], tid, s_lwarp), ev_low, w_inv);
  const SFTotals totals = SFBroadcastTotals(out.pref_w, out.pref_ev, tid, s_lwarp);
  out.total_w = totals.w;
  out.total_ev = totals.ev;
  const int64_t pref_m = SFBlockInclusiveScan<int64_t>(s_m[tid], tid, s_lwarp);
  out.pref_m = static_cast<double>(pref_m) * m_inv;
  out.pref_nan_m = static_cast<double>(pref_m + nan_m) * m_inv;
  return out;
}

// Fully parallel 256-thread histogram build + parallel prefix scan + parallel split scorer for
// logrank_score (replaces O(256 * n_rows) serial per-thread scan with O(n_rows / 256) work).
__global__ void ScoreLogRankScoreKernel(
    const uint8_t* __restrict__ binned_cols,
    int32_t nrow,
    const uint8_t* __restrict__ event,
    const double* __restrict__ weight,
    const int32_t* __restrict__ feat_bin_counts,
    const SurvivalRowMult* __restrict__ struct_rows,
    const int64_t* __restrict__ row_m,
    const int64_t* __restrict__ node_starts,
    const int64_t* __restrict__ node_ends,
    const double* __restrict__ node_w_totals,
    const double* __restrict__ node_ev_totals,
    const double* __restrict__ node_var_m,
    const double* __restrict__ node_abs_scale,
    const int32_t* __restrict__ sampled_feats,
    const double* __restrict__ feat_weight,
    int32_t mtry,
    int64_t pair_offset,
    int64_t total_pairs,
    double min_samples_leaf,
    double min_events_leaf,
    DeviceSplitCand* __restrict__ out_cands) {
  const int64_t pair_idx = pair_offset + static_cast<int64_t>(blockIdx.x);
  if (pair_idx >= total_pairs) return;
  const int32_t a = static_cast<int32_t>(pair_idx / static_cast<int64_t>(mtry));
  const int32_t feat = sampled_feats[pair_idx];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const double fw = feat_weight[feat];

  const int64_t start = node_starts[a];
  const int64_t end = node_ends[a];
  const int64_t n_rows = end - start;
  const int32_t nbins = feat_bin_counts[feat];
  const double node_w_total = node_w_totals[a];
  const double node_ev_total = node_ev_totals[a];
  const double parent_var_m = node_var_m[a];
  const double m_abs_scale = node_abs_scale[a];

  if (nbins < 2 || n_rows < 2 || !(parent_var_m > SurvivalMath::kEps) || !(fw > 0.0) ||
      !SurvivalMath::MeetsMinBound(node_w_total, 2.0 * min_samples_leaf) ||
      !SurvivalMath::MeetsMinBound(node_ev_total, 2.0 * min_events_leaf)) {
    if (tid == 0) out_cands[pair_idx] = {-1.0, -1, -1, 1u};
    return;
  }

  __shared__ int64_t s_w[256];
  __shared__ int64_t s_ev[256];
  __shared__ int64_t s_wm[256];
  __shared__ int64_t s_w_low[256];
  __shared__ int64_t s_ev_low[256];
  __shared__ int32_t s_cnt[256];
  __shared__ int64_t s_lwarp[8];
  __shared__ double s_best_sc[kSFBlock];
  __shared__ int32_t s_best_bin[kSFBlock];
  __shared__ uint8_t s_best_dl[kSFBlock];

  const uint8_t* col = binned_cols + static_cast<size_t>(feat) * static_cast<size_t>(nrow);
  const SFLinearSums sums = SFLinearHistogram(
      col, event, weight, struct_rows, row_m, start, n_rows, nbins - 1, tid, node_w_total, m_abs_scale,
      s_w, s_ev, s_wm, s_w_low, s_ev_low, s_cnt, s_lwarp);
  const bool has_nan = sums.has_nan;
  const bool eval_bin = sums.eval_bin;
  const double nan_w = sums.nan_w;
  const double nan_ev = sums.nan_ev;
  const double total_w = sums.total_w;
  const double total_ev = sums.total_ev;
  const double pref_w = sums.pref_w;
  const double pref_ev = sums.pref_ev;
  const double pref_wm = sums.pref_m;

  double best_sc = -1.0;
  int32_t best_bin = -1;
  uint8_t best_dl = 1u;

  if (eval_bin) {
    {
      const double raw_sc = SurvivalMath::FinalizeLogRankScoreStat(
          pref_wm, m_abs_scale, pref_w, total_w - pref_w, node_w_total, parent_var_m,
          pref_ev, total_ev - pref_ev, min_samples_leaf, min_events_leaf);
      const double sc = (raw_sc > 0.0) ? (raw_sc * fw) : -1.0;
      const uint8_t dl = has_nan ? 0u : 1u;
      if (SurvivalMath::IsBetterSplit(sc, feat, tid, dl,
                                      best_sc, (best_bin >= 0) ? feat : -1, best_bin, best_dl)) {
        best_sc = sc;
        best_bin = tid;
        best_dl = dl;
      }
    }
    if (has_nan) {
      const double w_l = pref_w + nan_w;
      const double e_l = pref_ev + nan_ev;
      const double wm_l = sums.pref_nan_m;
      const double raw_sc = SurvivalMath::FinalizeLogRankScoreStat(
          wm_l, m_abs_scale, w_l, total_w - w_l, node_w_total, parent_var_m,
          e_l, total_ev - e_l, min_samples_leaf, min_events_leaf);
      const double sc = (raw_sc > 0.0) ? (raw_sc * fw) : -1.0;
      if (SurvivalMath::IsBetterSplit(sc, feat, tid, 1u,
                                      best_sc, (best_bin >= 0) ? feat : -1, best_bin, best_dl)) {
        best_sc = sc;
        best_bin = tid;
        best_dl = 1u;
      }
    }
  }

  s_best_sc[tid] = best_sc;
  s_best_bin[tid] = best_bin;
  s_best_dl[tid] = best_dl;
  __syncthreads();

  for (int off = kSFBlock >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      const double osc = s_best_sc[tid + off];
      const int32_t obin = s_best_bin[tid + off];
      const uint8_t odl = s_best_dl[tid + off];
      const int32_t ofeat = (obin >= 0) ? feat : -1;
      const int32_t cfeat = (s_best_bin[tid] >= 0) ? feat : -1;
      if (ofeat >= 0 &&
          SurvivalMath::IsBetterSplit(osc, ofeat, obin, odl,
                                      s_best_sc[tid], cfeat, s_best_bin[tid], s_best_dl[tid])) {
        s_best_sc[tid] = osc;
        s_best_bin[tid] = obin;
        s_best_dl[tid] = odl;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    if (s_best_bin[0] >= 0) {
      out_cands[pair_idx] = {s_best_sc[0], feat, s_best_bin[0], s_best_dl[0]};
    } else {
      out_cands[pair_idx] = {-1.0, -1, -1, 1u};
    }
  }
}

// Parallel 256-thread O(N) exact Harrell's C-index linear row scores c_i = delta_i * A_i - B_i,
// total comparable pair weight C_total, and sum_i w_i |c_i| across all active nodes.
__global__ void ComputeNodeCIndexScoresKernel(
    const int32_t* __restrict__ time_group,
    const uint8_t* __restrict__ event,
    const double* __restrict__ weight,
    const SurvivalRowMult* __restrict__ struct_rows,
    const int64_t* __restrict__ node_starts,
    const int64_t* __restrict__ node_ends,
    double* __restrict__ out_row_c,
    double* __restrict__ row_a_tmp,
    double* __restrict__ out_node_c_total,
    double* __restrict__ out_node_abs_scale) {
  const int32_t a = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t start = node_starts[a];
  const int64_t end = node_ends[a];
  const int64_t n_rows = end - start;
  if (n_rows < 2) {
    if (tid == 0) {
      out_node_c_total[a] = 0.0;
      out_node_abs_scale[a] = 0.0;
    }
    return;
  }

  __shared__ int32_t s_tg[kSFBlock + 1];
  __shared__ double s_d_rev[kSFBlock];
  __shared__ double s_a_rev[kSFBlock];
  __shared__ double s_red[kSFBlock];
  __shared__ double s_dwarp[8];
  __shared__ int64_t s_lwarp[8];
  __shared__ int32_t s_iwarp[8];

  // Pass 1 (forward descending-time): compute group event weight d_k and A_ev = Y_here - d_k.
  double Y_carry = 0.0;
  double ev_carry = 0.0;
  int64_t ev_cnt_carry = 0;
  double local_c_total = 0.0;

  for (int64_t tile = 0; tile < n_rows; tile += kSFBlock) {
    const int32_t tile_len = static_cast<int32_t>(
        min(static_cast<int64_t>(kSFBlock), n_rows - tile));
    double w_i = 0.0;
    double evw_i = 0.0;
    int64_t ev_cnt_i = 0;
    if (tid < tile_len) {
      const SurvivalRowMult rm = struct_rows[start + tile + tid];
      s_tg[tid] = time_group[rm.desc_row];
      w_i = weight[rm.desc_row] * static_cast<double>(rm.mult);
      if (event[rm.desc_row] != 0u) {
        evw_i = w_i;
        ev_cnt_i = 1;
      }
    }
    if (tid == 0) {
      s_tg[tile_len] = (tile + tile_len < n_rows)
                           ? time_group[struct_rows[start + tile + tile_len].desc_row]
                           : -1;
    }
    __syncthreads();

    const bool is_end = (tid < tile_len) &&
                        ((tile + tid + 1 == n_rows) || (s_tg[tid] != s_tg[tid + 1]));
    const int32_t is_head =
        (tid >= tile_len) ? 1 : ((tid > 0 && s_tg[tid] != s_tg[tid - 1]) ? 1 : 0);

    const double y_pref = SFBlockInclusiveScan<double>(w_i, tid, s_dwarp);
    double seg_ev = 0.0;
    int32_t seg_has_head = 0;
    SFBlockSegmentedInclusiveScan<double>(evw_i, is_head, tid, s_dwarp, s_iwarp,
                                          &seg_ev, &seg_has_head);
    int64_t seg_ev_cnt = 0;
    int32_t seg_cnt_head = 0;
    SFBlockSegmentedInclusiveScan<int64_t>(ev_cnt_i, is_head, tid, s_lwarp, s_iwarp,
                                           &seg_ev_cnt, &seg_cnt_head);

    if (tid < tile_len) {
      const int64_t p = start + tile + tid;
      if (is_end) {
        const int64_t ev_cnt_k = (seg_cnt_head != 0) ? seg_ev_cnt : (ev_cnt_carry + seg_ev_cnt);
        const double d_k = (ev_cnt_k > 0)
                               ? ((seg_has_head != 0) ? seg_ev : (ev_carry + seg_ev))
                               : 0.0;
        const double y_here = Y_carry + y_pref;
        const double a_ev = fmax(0.0, y_here - d_k);
        local_c_total += d_k * a_ev;
        out_row_c[p] = d_k;
        row_a_tmp[p] = a_ev;
      } else {
        out_row_c[p] = 0.0;
        row_a_tmp[p] = 0.0;
      }
    }

    if (tid == tile_len - 1) {
      s_dwarp[0] = y_pref;
      s_dwarp[1] = is_end ? 0.0 : ((seg_has_head != 0) ? seg_ev : (ev_carry + seg_ev));
      s_lwarp[1] = is_end ? 0LL : ((seg_cnt_head != 0) ? seg_ev_cnt : (ev_cnt_carry + seg_ev_cnt));
    }
    __syncthreads();
    Y_carry += s_dwarp[0];
    ev_carry = s_dwarp[1];
    ev_cnt_carry = s_lwarp[1];
    __syncthreads();
  }

  s_red[tid] = local_c_total;
  __syncthreads();
  for (int off = kSFBlock >> 1; off > 0; off >>= 1) {
    if (tid < off) s_red[tid] += s_red[tid + off];
    __syncthreads();
  }
  const double c_total = s_red[0];
  __syncthreads();
  if (!(c_total > SurvivalMath::kEps)) {
    if (tid == 0) {
      out_node_c_total[a] = 0.0;
      out_node_abs_scale[a] = 0.0;
    }
    return;
  }

  // Pass 2 (backward ascending-time): suffix scan of d_k gives E_{<=g}, and nearest_end broadcasts
  // (d_k, A_ev) across every row in group g.
  double E_carry = 0.0;
  double d_carry = 0.0;
  double a_carry = 0.0;
  double local_abs = 0.0;
  const int64_t num_tiles = (n_rows + kSFBlock - 1) / kSFBlock;

  for (int64_t t_idx = num_tiles - 1; t_idx >= 0; --t_idx) {
    const int64_t tile = t_idx * kSFBlock;
    const int32_t tile_len = static_cast<int32_t>(
        min(static_cast<int64_t>(kSFBlock), n_rows - tile));
    double d_rev = 0.0;
    double a_rev = 0.0;
    bool is_end_rev = false;
    if (tid < tile_len) {
      const int64_t p = start + tile + (tile_len - 1 - tid);
      s_tg[tid] = time_group[struct_rows[p].desc_row];
      d_rev = out_row_c[p];
      a_rev = row_a_tmp[p];
    }
    if (tid == 0) {
      s_tg[tile_len] = (tile + tile_len < n_rows)
                           ? time_group[struct_rows[start + tile + tile_len].desc_row]
                           : -1;
    }
    __syncthreads();

    if (tid < tile_len) {
      const int32_t next_fwd_tg = (tid == 0) ? s_tg[tile_len] : s_tg[tid - 1];
      is_end_rev = (tid == 0 && (tile + tile_len == n_rows)) || (s_tg[tid] != next_fwd_tg);
    }
    const double e_suf = SFBlockInclusiveScan<double>(d_rev, tid, s_dwarp);
    const int32_t nearest_end = SFBlockInclusiveMaxInt32(is_end_rev ? tid : -1, tid, s_iwarp);
    s_d_rev[tid] = d_rev;
    s_a_rev[tid] = a_rev;
    __syncthreads();

    if (tid < tile_len) {
      const int64_t p = start + tile + (tile_len - 1 - tid);
      const SurvivalRowMult rm = struct_rows[p];
      const double e_le = E_carry + e_suf;
      const double my_d = (nearest_end >= 0) ? s_d_rev[nearest_end] : d_carry;
      const double my_a = (nearest_end >= 0) ? s_a_rev[nearest_end] : a_carry;
      const bool is_ev = (event[rm.desc_row] != 0u);
      const double ci = is_ev ? (my_a - (e_le - my_d)) : (-e_le);
      out_row_c[p] = ci;
      const double w = weight[rm.desc_row] * static_cast<double>(rm.mult);
      local_abs += w * fabs(ci);
    }

    if (tid == tile_len - 1) {
      s_dwarp[0] = e_suf;
      s_dwarp[1] = (nearest_end >= 0) ? s_d_rev[nearest_end] : d_carry;
      s_dwarp[2] = (nearest_end >= 0) ? s_a_rev[nearest_end] : a_carry;
    }
    __syncthreads();
    E_carry += s_dwarp[0];
    d_carry = s_dwarp[1];
    a_carry = s_dwarp[2];
    __syncthreads();
  }

  s_red[tid] = local_abs;
  __syncthreads();
  for (int off = kSFBlock >> 1; off > 0; off >>= 1) {
    if (tid < off) s_red[tid] += s_red[tid + off];
    __syncthreads();
  }
  const double abs_scale = s_red[0];
  SFFixedPointRowTerms(weight, struct_rows, start, n_rows, tid, ldexp(1.0, SFFixedPointShift(abs_scale)), out_row_c);
  if (tid == 0) {
    out_node_c_total[a] = c_total;
    out_node_abs_scale[a] = abs_scale;
  }
}

// Parallel 256-thread O(N/256) histogram + split scorer for exact Harrell's C-index splitting.
__global__ void ScoreCIndexKernel(
    const uint8_t* __restrict__ binned_cols,
    int32_t nrow,
    const uint8_t* __restrict__ event,
    const double* __restrict__ weight,
    const int32_t* __restrict__ feat_bin_counts,
    const SurvivalRowMult* __restrict__ struct_rows,
    const int64_t* __restrict__ row_c,
    const int64_t* __restrict__ node_starts,
    const int64_t* __restrict__ node_ends,
    const double* __restrict__ node_w_totals,
    const double* __restrict__ node_ev_totals,
    const double* __restrict__ node_c_total,
    const double* __restrict__ node_abs_scale,
    const int32_t* __restrict__ sampled_feats,
    const double* __restrict__ feat_weight,
    int32_t mtry,
    int64_t pair_offset,
    int64_t total_pairs,
    double min_samples_leaf,
    double min_events_leaf,
    DeviceSplitCand* __restrict__ out_cands) {
  const int64_t pair_idx = pair_offset + static_cast<int64_t>(blockIdx.x);
  if (pair_idx >= total_pairs) return;
  const int32_t a = static_cast<int32_t>(pair_idx / static_cast<int64_t>(mtry));
  const int32_t feat = sampled_feats[pair_idx];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const double fw = feat_weight[feat];

  const int64_t start = node_starts[a];
  const int64_t end = node_ends[a];
  const int64_t n_rows = end - start;
  const int32_t nbins = feat_bin_counts[feat];
  const double node_w_total = node_w_totals[a];
  const double node_ev_total = node_ev_totals[a];
  const double c_total = node_c_total[a];
  const double c_abs_scale = node_abs_scale[a];

  if (nbins < 2 || n_rows < 2 || !(c_total > SurvivalMath::kEps) || !(fw > 0.0) ||
      !SurvivalMath::MeetsMinBound(node_w_total, 2.0 * min_samples_leaf) ||
      !SurvivalMath::MeetsMinBound(node_ev_total, 2.0 * min_events_leaf)) {
    if (tid == 0) out_cands[pair_idx] = {-1.0, -1, -1, 1u};
    return;
  }

  __shared__ int64_t s_w[256];
  __shared__ int64_t s_ev[256];
  __shared__ int64_t s_wc[256];
  __shared__ int64_t s_w_low[256];
  __shared__ int64_t s_ev_low[256];
  __shared__ int32_t s_cnt[256];
  __shared__ int64_t s_lwarp[8];
  __shared__ double s_best_sc[kSFBlock];
  __shared__ int32_t s_best_bin[kSFBlock];
  __shared__ uint8_t s_best_dl[kSFBlock];

  const uint8_t* col = binned_cols + static_cast<size_t>(feat) * static_cast<size_t>(nrow);
  const SFLinearSums sums = SFLinearHistogram(
      col, event, weight, struct_rows, row_c, start, n_rows, nbins - 1, tid, node_w_total, c_abs_scale,
      s_w, s_ev, s_wc, s_w_low, s_ev_low, s_cnt, s_lwarp);
  const bool has_nan = sums.has_nan;
  const bool eval_bin = sums.eval_bin;
  const double nan_w = sums.nan_w;
  const double nan_ev = sums.nan_ev;
  const double total_w = sums.total_w;
  const double total_ev = sums.total_ev;
  const double pref_w = sums.pref_w;
  const double pref_ev = sums.pref_ev;
  const double pref_wc = sums.pref_m;

  double best_sc = -1.0;
  int32_t best_bin = -1;
  uint8_t best_dl = 1u;

  if (eval_bin) {
    {
      const double raw_sc = SurvivalMath::FinalizeCIndexScore(
          pref_wc, c_abs_scale, c_total, pref_w, total_w - pref_w,
          pref_ev, total_ev - pref_ev, min_samples_leaf, min_events_leaf);
      const double sc = (raw_sc > 0.0) ? (raw_sc * fw) : -1.0;
      const uint8_t dl = has_nan ? 0u : 1u;
      if (SurvivalMath::IsBetterSplit(sc, feat, tid, dl,
                                      best_sc, (best_bin >= 0) ? feat : -1, best_bin, best_dl)) {
        best_sc = sc;
        best_bin = tid;
        best_dl = dl;
      }
    }
    if (has_nan) {
      const double w_l = pref_w + nan_w;
      const double e_l = pref_ev + nan_ev;
      const double wc_l = sums.pref_nan_m;
      const double raw_sc = SurvivalMath::FinalizeCIndexScore(
          wc_l, c_abs_scale, c_total, w_l, total_w - w_l,
          e_l, total_ev - e_l, min_samples_leaf, min_events_leaf);
      const double sc = (raw_sc > 0.0) ? (raw_sc * fw) : -1.0;
      if (SurvivalMath::IsBetterSplit(sc, feat, tid, 1u,
                                      best_sc, (best_bin >= 0) ? feat : -1, best_bin, best_dl)) {
        best_sc = sc;
        best_bin = tid;
        best_dl = 1u;
      }
    }
  }

  s_best_sc[tid] = best_sc;
  s_best_bin[tid] = best_bin;
  s_best_dl[tid] = best_dl;
  __syncthreads();

  for (int off = kSFBlock >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      const double osc = s_best_sc[tid + off];
      const int32_t obin = s_best_bin[tid + off];
      const uint8_t odl = s_best_dl[tid + off];
      const int32_t ofeat = (obin >= 0) ? feat : -1;
      const int32_t cfeat = (s_best_bin[tid] >= 0) ? feat : -1;
      if (ofeat >= 0 &&
          SurvivalMath::IsBetterSplit(osc, ofeat, obin, odl,
                                      s_best_sc[tid], cfeat, s_best_bin[tid], s_best_dl[tid])) {
        s_best_sc[tid] = osc;
        s_best_bin[tid] = obin;
        s_best_dl[tid] = odl;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    if (s_best_bin[0] >= 0) {
      out_cands[pair_idx] = {s_best_sc[0], feat, s_best_bin[0], s_best_dl[0]};
    } else {
      out_cands[pair_idx] = {-1.0, -1, -1, 1u};
    }
  }
}

// Parallel 256-thread maximally selected rank statistics (Wright et al., 2017) split scorer.
__global__ void ScoreMaxstatKernel(
    const uint8_t* __restrict__ binned_cols,
    int32_t nrow,
    const uint8_t* __restrict__ event,
    const double* __restrict__ weight,
    const int32_t* __restrict__ feat_bin_counts,
    const SurvivalRowMult* __restrict__ struct_rows,
    const int64_t* __restrict__ row_m,
    const int64_t* __restrict__ node_starts,
    const int64_t* __restrict__ node_ends,
    const double* __restrict__ node_w_totals,
    const double* __restrict__ node_ev_totals,
    const double* __restrict__ node_var_m,
    const double* __restrict__ node_abs_scale,
    const int32_t* __restrict__ sampled_feats,
    const double* __restrict__ feat_weight,
    int32_t mtry,
    int64_t pair_offset,
    int64_t total_pairs,
    double min_samples_leaf,
    double min_events_leaf,
    double minprop,
    double min_neg_log_p,
    DeviceSplitCand* __restrict__ out_cands) {
  const int64_t pair_idx = pair_offset + static_cast<int64_t>(blockIdx.x);
  if (pair_idx >= total_pairs) return;
  const int32_t a = static_cast<int32_t>(pair_idx / static_cast<int64_t>(mtry));
  const int32_t feat = sampled_feats[pair_idx];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const double fw = feat_weight[feat];

  const int64_t start = node_starts[a];
  const int64_t end = node_ends[a];
  const int64_t n_rows = end - start;
  const int32_t nbins = feat_bin_counts[feat];
  const double node_w_total = node_w_totals[a];
  const double node_ev_total = node_ev_totals[a];
  const double parent_var_m = node_var_m[a];
  const double m_abs_scale = node_abs_scale[a];

  if (nbins < 2 || n_rows < 2 || !(parent_var_m > SurvivalMath::kEps) ||
      !(node_w_total > SurvivalMath::kEps) || !(fw > 0.0) ||
      !SurvivalMath::MeetsMinBound(node_w_total, 2.0 * min_samples_leaf) ||
      !SurvivalMath::MeetsMinBound(node_ev_total, 2.0 * min_events_leaf)) {
    if (tid == 0) out_cands[pair_idx] = {-1.0, -1, -1, 1u};
    return;
  }

  __shared__ int64_t s_w[256];
  __shared__ int64_t s_ev[256];
  __shared__ int64_t s_wm[256];
  __shared__ int64_t s_w_low[256];
  __shared__ int64_t s_ev_low[256];
  __shared__ int32_t s_cnt[256];
  __shared__ int64_t s_lwarp[8];
  __shared__ double s_best_z[kSFBlock];
  __shared__ int32_t s_best_bin[kSFBlock];
  __shared__ uint8_t s_best_dl[kSFBlock];
  __shared__ int32_t s_cuts[kSFBlock];
  __shared__ double s_eps1[kSFBlock];
  __shared__ double s_eps2[kSFBlock];

  const uint8_t* col = binned_cols + static_cast<size_t>(feat) * static_cast<size_t>(nrow);
  const SFLinearSums sums = SFLinearHistogram(
      col, event, weight, struct_rows, row_m, start, n_rows, nbins - 1, tid, node_w_total, m_abs_scale,
      s_w, s_ev, s_wm, s_w_low, s_ev_low, s_cnt, s_lwarp);
  const bool has_nan = sums.has_nan;
  const bool eval_bin = sums.eval_bin;
  const double nan_w = sums.nan_w;
  const double nan_ev = sums.nan_ev;
  const double total_w = sums.total_w;
  const double total_ev = sums.total_ev;
  const double pref_w = sums.pref_w;
  const double pref_ev = sums.pref_ev;
  const double pref_wm = sums.pref_m;
  const double prop_lo = minprop * (1.0 - SurvivalMath::kMinLeafRelSlack);
  const double prop_hi = (1.0 - minprop) * (1.0 + SurvivalMath::kMinLeafRelSlack);

  double best_z = -1.0;
  int32_t best_bin = -1;
  uint8_t best_dl = 1u;
  int32_t local_cuts = 0;
  double local_eps1 = 1.0;
  double local_eps2 = 0.0;

  if (eval_bin) {
    {
      const double prop = pref_w / node_w_total;
      if (prop >= prop_lo && prop <= prop_hi) {
        const double z = SurvivalMath::FinalizeLogRankScoreStat(
            pref_wm, m_abs_scale, pref_w, total_w - pref_w, node_w_total, parent_var_m,
            pref_ev, total_ev - pref_ev, min_samples_leaf, min_events_leaf);
        if (z > 0.0) {
          ++local_cuts;
          if (prop < local_eps1) local_eps1 = prop;
          if (prop > local_eps2) local_eps2 = prop;
          const uint8_t dl = has_nan ? 0u : 1u;
          if (SurvivalMath::IsBetterSplit(z, feat, tid, dl,
                                          best_z, (best_bin >= 0) ? feat : -1, best_bin, best_dl)) {
            best_z = z;
            best_bin = tid;
            best_dl = dl;
          }
        }
      }
    }
    if (has_nan) {
      const double w_l = pref_w + nan_w;
      const double prop = w_l / node_w_total;
      if (prop >= prop_lo && prop <= prop_hi) {
        const double e_l = pref_ev + nan_ev;
        const double wm_l = sums.pref_nan_m;
        const double z = SurvivalMath::FinalizeLogRankScoreStat(
            wm_l, m_abs_scale, w_l, total_w - w_l, node_w_total, parent_var_m,
            e_l, total_ev - e_l, min_samples_leaf, min_events_leaf);
        if (z > 0.0) {
          ++local_cuts;
          if (prop < local_eps1) local_eps1 = prop;
          if (prop > local_eps2) local_eps2 = prop;
          if (SurvivalMath::IsBetterSplit(z, feat, tid, 1u,
                                          best_z, (best_bin >= 0) ? feat : -1, best_bin, best_dl)) {
            best_z = z;
            best_bin = tid;
            best_dl = 1u;
          }
        }
      }
    }
  }

  s_best_z[tid] = best_z;
  s_best_bin[tid] = best_bin;
  s_best_dl[tid] = best_dl;
  s_cuts[tid] = local_cuts;
  s_eps1[tid] = local_eps1;
  s_eps2[tid] = local_eps2;
  __syncthreads();

  for (int off = kSFBlock >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      const double oz = s_best_z[tid + off];
      const int32_t obin = s_best_bin[tid + off];
      const uint8_t odl = s_best_dl[tid + off];
      const int32_t ofeat = (obin >= 0) ? feat : -1;
      const int32_t cfeat = (s_best_bin[tid] >= 0) ? feat : -1;
      if (ofeat >= 0 &&
          SurvivalMath::IsBetterSplit(oz, ofeat, obin, odl,
                                      s_best_z[tid], cfeat, s_best_bin[tid], s_best_dl[tid])) {
        s_best_z[tid] = oz;
        s_best_bin[tid] = obin;
        s_best_dl[tid] = odl;
      }
      s_cuts[tid] += s_cuts[tid + off];
      if (s_eps1[tid + off] < s_eps1[tid]) s_eps1[tid] = s_eps1[tid + off];
      if (s_eps2[tid + off] > s_eps2[tid]) s_eps2[tid] = s_eps2[tid + off];
    }
    __syncthreads();
  }
  if (tid == 0) {
    if (s_best_bin[0] >= 0 && s_cuts[0] > 0) {
      const double nlp = SurvivalMath::ComputeMaxstatNegLogPValue(
          s_best_z[0], s_eps1[0], s_eps2[0], s_cuts[0]);
      if (nlp > SurvivalMath::kNullNumeratorRelTol &&
          nlp >= min_neg_log_p * (1.0 - SurvivalMath::kMinLeafRelSlack)) {
        out_cands[pair_idx] = {nlp * fw, feat, s_best_bin[0], s_best_dl[0]};
      } else {
        out_cands[pair_idx] = {-1.0, -1, -1, 1u};
      }
    } else {
      out_cands[pair_idx] = {-1.0, -1, -1, 1u};
    }
  }
}

__global__ void ReduceBestSplitPerNodeKernel(const DeviceSplitCand* __restrict__ cands,
                                             int32_t num_active,
                                             int32_t mtry,
                                             DeviceSplitCand* __restrict__ out_best) {
  const int32_t a = static_cast<int32_t>(blockIdx.x);
  if (a >= num_active) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  DeviceSplitCand best = {-1.0, -1, -1, 1u};
  const int64_t base = static_cast<int64_t>(a) * static_cast<int64_t>(mtry);
  for (int64_t k = tid; k < static_cast<int64_t>(mtry); k += kSFBlock) {
    const DeviceSplitCand c = cands[base + k];
    if (c.feat >= 0 &&
        SurvivalMath::IsBetterSplit(c.score, c.feat, c.bin, c.def_left,
                                    best.score, best.feat, best.bin, best.def_left)) {
      best = c;
    }
  }

  __shared__ DeviceSplitCand s_best[kSFBlock];
  s_best[tid] = best;
  __syncthreads();

  for (int off = kSFBlock >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      const DeviceSplitCand o = s_best[tid + off];
      if (o.feat >= 0 &&
          SurvivalMath::IsBetterSplit(o.score, o.feat, o.bin, o.def_left,
                                      s_best[tid].score, s_best[tid].feat,
                                      s_best[tid].bin, s_best[tid].def_left)) {
        s_best[tid] = o;
      }
    }
    __syncthreads();
  }
  if (tid == 0) out_best[a] = s_best[0];
}

__global__ void StablePartitionNodesKernel(const uint8_t* __restrict__ binned_cols,
                                           int32_t nrow,
                                           const double* __restrict__ weight,
                                           const uint8_t* __restrict__ event,
                                           const DeviceSplitJob* __restrict__ jobs,
                                           int32_t num_jobs,
                                           SurvivalRowMult* __restrict__ struct_rows,
                                           SurvivalRowMult* __restrict__ tmp_rows,
                                           DeviceSplitChildStats* __restrict__ out_stats) {
  const int32_t j = static_cast<int32_t>(blockIdx.x);
  if (j >= num_jobs) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const DeviceSplitJob job = jobs[j];
  const int64_t start = job.start;
  const int64_t n_rows = job.end - start;
  const uint8_t* col = binned_cols + static_cast<size_t>(job.feat) * static_cast<size_t>(nrow);

  __shared__ int32_t s_scan[kSFBlock];
  __shared__ double s_lw[kSFBlock];
  __shared__ double s_lev[kSFBlock];
  __shared__ double s_rw[kSFBlock];
  __shared__ double s_rev[kSFBlock];

  int32_t local_lcnt = 0;
  double lw = 0.0, lev = 0.0, rw = 0.0, rev = 0.0;
  for (int64_t i = tid; i < n_rows; i += kSFBlock) {
    const SurvivalRowMult rm = struct_rows[start + i];
    const uint8_t bin = col[rm.desc_row];
    const bool go_left = (bin == kSurvivalMissingBin)
        ? (job.def_left != 0u)
        : (static_cast<int32_t>(bin) <= job.split_bin);
    const double w = weight[rm.desc_row] * static_cast<double>(rm.mult);
    const double ev = (event[rm.desc_row] != 0u) ? w : 0.0;
    if (go_left) {
      ++local_lcnt;
      lw += w;
      lev += ev;
    } else {
      rw += w;
      rev += ev;
    }
  }
  s_scan[tid] = local_lcnt;
  s_lw[tid] = lw;
  s_lev[tid] = lev;
  s_rw[tid] = rw;
  s_rev[tid] = rev;
  __syncthreads();

  for (int off = kSFBlock >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      s_scan[tid] += s_scan[tid + off];
      s_lw[tid] += s_lw[tid + off];
      s_lev[tid] += s_lev[tid + off];
      s_rw[tid] += s_rw[tid + off];
      s_rev[tid] += s_rev[tid + off];
    }
    __syncthreads();
  }
  const int32_t total_left = s_scan[0];
  if (tid == 0) {
    out_stats[j] = {total_left, s_lw[0], s_lev[0], s_rw[0], s_rev[0]};
  }
  __syncthreads();

  // Warp-ballot stable partition scan: 2 syncs per 256-row tile instead of 16 Hillis-Steele syncs.
  __shared__ int32_t s_warp_cnt[8];
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);

  int64_t left_base = start;
  int64_t right_base = start + static_cast<int64_t>(total_left);
  for (int64_t tile = 0; tile < n_rows; tile += kSFBlock) {
    const int32_t tile_len = static_cast<int32_t>(
        min(static_cast<int64_t>(kSFBlock), n_rows - tile));
    SurvivalRowMult rm = {0, 0};
    bool is_left = false;
    if (tid < tile_len) {
      rm = struct_rows[start + tile + tid];
      const uint8_t bin = col[rm.desc_row];
      is_left = (bin == kSurvivalMissingBin)
                    ? (job.def_left != 0u)
                    : (static_cast<int32_t>(bin) <= job.split_bin);
    }
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, (tid < tile_len) && is_left);
    if (lane == 0) {
      s_warp_cnt[warp] = __popc(ballot);
    }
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
      const int32_t warp_off = (warp > 0) ? s_warp_cnt[warp - 1] : 0;
      const int32_t lrank = warp_off + __popc(ballot & lane_mask);
      if (is_left) {
        tmp_rows[left_base + lrank] = rm;
      } else {
        tmp_rows[right_base + (tid - lrank)] = rm;
      }
    }
    left_base += tile_left;
    right_base += (tile_len - tile_left);
    __syncthreads();
  }

  for (int64_t i = tid; i < n_rows; i += kSFBlock) {
    struct_rows[start + i] = tmp_rows[start + i];
  }
}

__global__ void PredictRiskKernel(const float* __restrict__ data_row_major,
                                  int64_t nrow,
                                  int32_t ncol,
                                  int32_t num_trees,
                                  const int32_t* __restrict__ tree_node_offsets,
                                  const int32_t* __restrict__ node_feature,
                                  const int32_t* __restrict__ node_left,
                                  const int32_t* __restrict__ node_right,
                                  const float* __restrict__ node_threshold,
                                  const uint8_t* __restrict__ node_default_left,
                                  const int32_t* __restrict__ node_leaf_id,
                                  const double* __restrict__ leaf_mortality,
                                  double* __restrict__ out_risk) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kSFBlock) +
                    static_cast<int64_t>(threadIdx.x);
  if (r >= nrow) return;

  const float* row = data_row_major + static_cast<size_t>(r) * static_cast<size_t>(ncol);
  double sum_risk = 0.0;
  for (int32_t t = 0; t < num_trees; ++t) {
    const int32_t base = tree_node_offsets[t];
    int32_t node = 0;
    while (true) {
      const int32_t g = base + node;
      const int32_t f = node_feature[g];
      if (f < 0) {
        sum_risk += leaf_mortality[node_leaf_id[g]];
        break;
      }
      const float v = row[f];
      const bool go_left = isnan(v) ? (node_default_left[g] != 0u) : (v <= node_threshold[g]);
      node = go_left ? node_left[g] : node_right[g];
    }
  }
  out_risk[r] = sum_risk * (1.0 / static_cast<double>(num_trees));
}

__global__ void PredictCurveKernel(const float* __restrict__ data_row_major,
                                   int64_t nrow,
                                   int32_t ncol,
                                   int32_t num_trees,
                                   int32_t num_times,
                                   const int32_t* __restrict__ tree_node_offsets,
                                   const int32_t* __restrict__ node_feature,
                                   const int32_t* __restrict__ node_left,
                                   const int32_t* __restrict__ node_right,
                                   const float* __restrict__ node_threshold,
                                   const uint8_t* __restrict__ node_default_left,
                                   const int32_t* __restrict__ node_leaf_id,
                                   const float* __restrict__ leaf_table,
                                   double* __restrict__ out_curve) {
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  if (r >= nrow) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const float* row = data_row_major + static_cast<size_t>(r) * static_cast<size_t>(ncol);
  double* dst = out_curve + static_cast<size_t>(r) * static_cast<size_t>(num_times);

  for (int32_t m = tid; m < num_times; m += kSFBlock) {
    dst[m] = 0.0;
  }
  __syncthreads();

  __shared__ int32_t s_leaf_ids[kSFBlock];

  for (int32_t t_base = 0; t_base < num_trees; t_base += kSFBlock) {
    const int32_t t_len = min(kSFBlock, num_trees - t_base);
    if (tid < t_len) {
      const int32_t base = tree_node_offsets[t_base + tid];
      int32_t node = 0;
      while (true) {
        const int32_t g = base + node;
        const int32_t f = node_feature[g];
        if (f < 0) {
          s_leaf_ids[tid] = node_leaf_id[g];
          break;
        }
        const float v = row[f];
        const bool go_left = isnan(v) ? (node_default_left[g] != 0u) : (v <= node_threshold[g]);
        node = go_left ? node_left[g] : node_right[g];
      }
    }
    __syncthreads();

    for (int32_t m = tid; m < num_times; m += kSFBlock) {
      double acc = dst[m];
      for (int32_t k = 0; k < t_len; ++k) {
        const size_t idx = static_cast<size_t>(s_leaf_ids[k]) * static_cast<size_t>(num_times) +
                           static_cast<size_t>(m);
        acc += static_cast<double>(leaf_table[idx]);
      }
      dst[m] = acc;
    }
    __syncthreads();
  }

  const double inv_T = 1.0 / static_cast<double>(num_trees);
  for (int32_t m = tid; m < num_times; m += kSFBlock) {
    dst[m] *= inv_T;
  }
}

void EnsureDeviceSurvivalForestUploaded(const SurvivalForestModel& model) {
  std::lock_guard<std::mutex> lock(model.sync_mutex);
  if (model.device_forest != nullptr) return;
  ScopedSFDeviceGuard dev_guard(model.device_id);
  auto df = std::unique_ptr<CUDADeviceSurvivalForest, CUDADeviceSurvivalForestDeleter>(
      new CUDADeviceSurvivalForest());
  df->device_id = model.device_id;
  df->tree_node_offsets.InitFromHostVector(model.tree_node_offsets);
  df->node_feature.InitFromHostVector(model.node_feature);
  df->node_left.InitFromHostVector(model.node_left);
  df->node_right.InitFromHostVector(model.node_right);
  df->node_threshold.InitFromHostVector(model.node_threshold);
  df->node_default_left.InitFromHostVector(model.node_default_left);
  df->node_leaf_id.InitFromHostVector(model.node_leaf_id);
  df->leaf_mortality.InitFromHostVector(model.leaf_mortality);
  df->leaf_chf.InitFromHostVector(model.leaf_chf);
  df->leaf_surv.InitFromHostVector(model.leaf_surv);
  model.device_forest = std::move(df);
}

}  // namespace

void FitSurvivalForestCUDA(const SurvivalBinnedData& binned,
                           const SurvivalForestConfig& cfg,
                           int32_t num_threads,
                           SurvivalForestModel* model,
                           std::vector<int32_t>* out_tree_attempts) {
  ScopedSFDeviceGuard dev_guard(cfg.gpu_device_id);
  const int32_t nrow = binned.nrow;
  const int32_t ncol = binned.ncol;
  const int32_t T = cfg.num_trees;
  SurvivalBlockPlan block_plan;
  BuildSurvivalBlockPlan(cfg, ncol, &block_plan);
  const int32_t mtry = block_plan.total_mtry;

  const uint32_t key_lo = static_cast<uint32_t>(cfg.seed & 0xFFFFFFFFULL);
  const uint32_t key_hi = static_cast<uint32_t>(cfg.seed >> 32);
  const double min_samples_leaf = static_cast<double>(cfg.min_samples_leaf);
  const double min_events_leaf = static_cast<double>(cfg.min_events_leaf);
  const double maxstat_min_nlp =
      (cfg.maxstat_alpha < 1.0) ? -std::log(cfg.maxstat_alpha) : 0.0;

  out_tree_attempts->assign(static_cast<size_t>(T), 0);

  // Upload shared read-only training dataset arrays once across all tree batches.
  CUDAVector<uint8_t> d_binned_cols;
  CUDAVector<int32_t> d_feat_bin_counts;
  CUDAVector<int32_t> d_time_group;
  CUDAVector<uint8_t> d_event;
  CUDAVector<double> d_weight;
  CUDAVector<double> d_feat_weight;

  d_binned_cols.InitFromHostVector(binned.binned_cols);
  d_feat_bin_counts.InitFromHostVector(binned.feat_bin_counts);
  d_time_group.InitFromHostVector(binned.time_group);
  d_event.InitFromHostVector(binned.event);
  d_weight.InitFromHostVector(binned.weight);
  d_feat_weight.InitFromHostVector(block_plan.feat_weight);

  // Scale batch size with available free VRAM (target min(1 GiB, free_vram / 4), capped at
  // free_vram / 2 for multi-tree batches, minimum 1 tree) and grow per-level buffers monotonically
  // on demand so unused levels never over-allocate while eliminating per-level malloc churn.
  const bool is_lrs = (cfg.criterion == kSurvivalCriterionLogRankScore ||
                       cfg.criterion == kSurvivalCriterionMaxstat);
  const bool is_cindex = (cfg.criterion == kSurvivalCriterionCIndex);
  const bool is_linear_node = is_lrs || is_cindex;
  const int64_t depth_cap_i64 =
      (cfg.max_depth >= 30) ? static_cast<int64_t>(cfg.max_leaves)
                            : (1LL << std::max<int32_t>(0, cfg.max_depth - 1));
  const int32_t max_active_per_tree = static_cast<int32_t>(std::max<int64_t>(
      1LL, std::min<int64_t>(static_cast<int64_t>(cfg.max_leaves),
                             std::min<int64_t>(static_cast<int64_t>(nrow), depth_cap_i64))));
  const size_t row_aux_doubles = is_lrs ? 1u : (is_cindex ? 2u : 4u);
  const size_t row_bytes_per_tree =
      static_cast<size_t>(nrow) * (2u * sizeof(SurvivalRowMult) + row_aux_doubles * sizeof(double) +
                                   (is_linear_node ? 0u : 2u * sizeof(int32_t)));
  const size_t cand_bytes_per_tree =
      static_cast<size_t>(max_active_per_tree) * static_cast<size_t>(mtry) *
      (sizeof(DeviceSplitCand) + sizeof(int32_t));
  const size_t node_double_arrays = is_linear_node ? 4u : 3u;
  const size_t node_int_arrays = is_linear_node ? 0u : 1u;
  const size_t node_bytes_per_tree =
      static_cast<size_t>(max_active_per_tree) *
      (2u * sizeof(int64_t) + node_double_arrays * sizeof(double) + node_int_arrays * sizeof(int32_t) +
       sizeof(DeviceSplitCand) +
       sizeof(DeviceSplitJob) + sizeof(DeviceSplitChildStats));
  const size_t bytes_per_tree =
      std::max<size_t>(1, row_bytes_per_tree + cand_bytes_per_tree + node_bytes_per_tree);
  size_t free_vram = 0, total_vram = 0;
  CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&free_vram, &total_vram));
  const size_t safe_vram_cap = free_vram / 2;
  const size_t target_budget = std::min<size_t>(1ULL << 30, free_vram / 4);
  const size_t batch_budget = std::min<size_t>(
      safe_vram_cap, std::max<size_t>(target_budget, std::min<size_t>(128ULL << 20, safe_vram_cap)));
  const int32_t max_batch = std::max<int32_t>(
      1, std::min<int32_t>(T, std::min<int32_t>(128, static_cast<int32_t>(batch_budget / bytes_per_tree))));

  const size_t max_batch_rows = static_cast<size_t>(max_batch) * static_cast<size_t>(nrow);

  CUDAVector<SurvivalRowMult> d_struct_rows(max_batch_rows);
  CUDAVector<SurvivalRowMult> d_tmp_rows(max_batch_rows);
  CUDAVector<double> d_row_m;
  CUDAVector<double> d_row_aux;
  CUDAVector<double> d_row_u_coef;
  CUDAVector<int32_t> d_row_u_low;
  CUDAVector<double> d_row_s_coef;
  CUDAVector<double> d_row_wdf;
  CUDAVector<double> d_row_inv_Y;
  CUDAVector<int32_t> d_active_ends;
  CUDAVector<int32_t> d_node_num_active;
  if (is_lrs) {
    d_row_m.Resize(max_batch_rows);
  } else if (is_cindex) {
    d_row_m.Resize(max_batch_rows);
    d_row_aux.Resize(max_batch_rows);
  } else {
    d_row_u_coef.Resize(max_batch_rows);
    d_row_u_low.Resize(max_batch_rows);
    d_row_s_coef.Resize(max_batch_rows);
    d_row_wdf.Resize(max_batch_rows);
    d_row_inv_Y.Resize(max_batch_rows);
    d_active_ends.Resize(max_batch_rows);
  }
  CUDAVector<int64_t> d_starts;
  CUDAVector<int64_t> d_ends;
  CUDAVector<double> d_node_w;
  CUDAVector<double> d_node_ev;
  CUDAVector<double> d_node_var_m;
  CUDAVector<double> d_node_abs_scale;
  CUDAVector<int32_t> d_sampled_feats;
  CUDAVector<DeviceSplitCand> d_cands;
  CUDAVector<DeviceSplitCand> d_best;
  CUDAVector<DeviceSplitJob> d_jobs;
  CUDAVector<DeviceSplitChildStats> d_child_stats;
  auto ensure_capacity = [](auto* vec, size_t needed) {
    if (needed > vec->Size()) {
      vec->Resize(needed);
    }
  };

  model->tree_node_offsets.clear();
  model->tree_node_offsets.reserve(static_cast<size_t>(T) + 1);
  model->tree_node_offsets.push_back(0);
  model->node_feature.clear();
  model->node_left.clear();
  model->node_right.clear();
  model->node_threshold.clear();
  model->node_default_left.clear();
  model->node_leaf_id.clear();
  model->leaf_mortality.clear();
  model->leaf_chf.clear();
  model->leaf_surv.clear();
  model->num_leaves_total = 0;

  int64_t global_nodes_64 = 0;
  int64_t global_leaves_64 = 0;

  struct HostActiveNode {
    int32_t batch_idx;
    int32_t local_node_id;
    int64_t start;
    int64_t end;
    double w_total;
    double ev_total;
  };

  struct HostTreeBuild {
    std::vector<int32_t> feat;
    std::vector<int32_t> left;
    std::vector<int32_t> right;
    std::vector<float> thresh;
    std::vector<uint8_t> def_left;
    std::vector<int32_t> split_bin;
    std::vector<int32_t> leaf_local_id;
    int32_t num_leaves = 0;
    int32_t current_leaves = 1;
    std::vector<float> leaf_chf;
    std::vector<float> leaf_surv;
    std::vector<double> leaf_mort;
    std::vector<std::pair<int32_t, double>> split_scores;  // (feature, score)
    int32_t AddLeaf() {
      const int32_t id = static_cast<int32_t>(feat.size());
      feat.push_back(-1);
      left.push_back(-1);
      right.push_back(-1);
      thresh.push_back(0.0f);
      def_left.push_back(1u);
      split_bin.push_back(-1);
      leaf_local_id.push_back(-1);
      return id;
    }
  };

  std::vector<std::pair<uint32_t, int32_t>> feat_scratch;

  for (int64_t tree_base64 = 0; tree_base64 < static_cast<int64_t>(T); tree_base64 += max_batch) {
    const int32_t tree_base = static_cast<int32_t>(tree_base64);
    const int32_t B = static_cast<int32_t>(
        std::min<int64_t>(static_cast<int64_t>(max_batch), static_cast<int64_t>(T) - tree_base64));

    // 1. Sample B trees identically to CPU (strict disjointness in honest mode, bounded retries)
    // and upload compact descending-time struct_rows to GPU.
    std::vector<std::vector<SurvivalRowMult>> batch_struct(static_cast<size_t>(B));
    std::vector<std::vector<SurvivalRowMult>> batch_est(static_cast<size_t>(B));
    std::vector<double> root_w(static_cast<size_t>(B), 0.0);
    std::vector<double> root_ev(static_cast<size_t>(B), 0.0);

    (void)num_threads;
    OMP_INIT_EX();
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int32_t b = 0; b < B; ++b) {
      OMP_LOOP_EX_BEGIN();
      const int32_t tid_tree = tree_base + b;
      SampleTreeRowsDeterministic(binned, cfg, tid_tree,
                                  &batch_struct[static_cast<size_t>(b)],
                                  &batch_est[static_cast<size_t>(b)],
                                  nullptr,
                                  &(*out_tree_attempts)[static_cast<size_t>(tid_tree)]);
      double rw = 0.0;
      double rev = 0.0;
      for (const auto& rm : batch_struct[static_cast<size_t>(b)]) {
        const double w = binned.weight[static_cast<size_t>(rm.desc_row)] *
                         static_cast<double>(rm.mult);
        rw += w;
        if (binned.event[static_cast<size_t>(rm.desc_row)] != 0u) rev += w;
      }
      root_w[static_cast<size_t>(b)] = rw;
      root_ev[static_cast<size_t>(b)] = rev;
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();

    // Pack struct_rows contiguously across the B trees.
    std::vector<int64_t> tree_row_offsets(static_cast<size_t>(B) + 1, 0);
    for (int32_t b = 0; b < B; ++b) {
      tree_row_offsets[static_cast<size_t>(b + 1)] =
          tree_row_offsets[static_cast<size_t>(b)] +
          static_cast<int64_t>(batch_struct[static_cast<size_t>(b)].size());
    }
    const size_t total_batch_rows = static_cast<size_t>(tree_row_offsets[static_cast<size_t>(B)]);
    std::vector<SurvivalRowMult> h_struct_flat(total_batch_rows);
    for (int32_t b = 0; b < B; ++b) {
      const auto& sr = batch_struct[static_cast<size_t>(b)];
      if (!sr.empty()) {
        std::memcpy(h_struct_flat.data() + tree_row_offsets[static_cast<size_t>(b)],
                    sr.data(), sr.size() * sizeof(SurvivalRowMult));
      }
    }
    if (total_batch_rows > 0) {
      CopyFromHostToCUDADevice<SurvivalRowMult>(
          d_struct_rows.RawData(), h_struct_flat.data(), total_batch_rows, __FILE__, __LINE__);
    }

    std::vector<HostTreeBuild> batch_trees(static_cast<size_t>(B));
    std::vector<HostActiveNode> cur_level;
    cur_level.reserve(static_cast<size_t>(B));
    for (int32_t b = 0; b < B; ++b) {
      const int32_t root_id = batch_trees[static_cast<size_t>(b)].AddLeaf();
      cur_level.push_back({b, root_id, tree_row_offsets[static_cast<size_t>(b)],
                           tree_row_offsets[static_cast<size_t>(b + 1)],
                           root_w[static_cast<size_t>(b)], root_ev[static_cast<size_t>(b)]});
    }

    // 2. Grow all B trees level-by-level on GPU.
    for (int32_t depth = 0; depth < cfg.max_depth && !cur_level.empty(); ++depth) {
      const int32_t num_act = static_cast<int32_t>(cur_level.size());
      std::vector<int64_t> h_starts(static_cast<size_t>(num_act));
      std::vector<int64_t> h_ends(static_cast<size_t>(num_act));
      std::vector<double> h_w(static_cast<size_t>(num_act));
      std::vector<double> h_ev(static_cast<size_t>(num_act));
      std::vector<int32_t> h_sampled_feats(static_cast<size_t>(num_act) * static_cast<size_t>(mtry));

      if (num_act >= 64 && num_threads > 1) {
        OMP_INIT_EX();
        #pragma omp parallel num_threads(num_threads)
        {
          std::vector<std::pair<uint32_t, int32_t>> local_scratch;
          #pragma omp for schedule(static)
          for (int32_t a = 0; a < num_act; ++a) {
            OMP_LOOP_EX_BEGIN();
            const auto& an = cur_level[static_cast<size_t>(a)];
            h_starts[static_cast<size_t>(a)] = an.start;
            h_ends[static_cast<size_t>(a)] = an.end;
            h_w[static_cast<size_t>(a)] = an.w_total;
            h_ev[static_cast<size_t>(a)] = an.ev_total;
            SampleNodeFeaturesDeterministic(
                key_lo, key_hi, tree_base + an.batch_idx, an.local_node_id, block_plan,
                h_sampled_feats.data() + static_cast<size_t>(a) * static_cast<size_t>(mtry),
                &local_scratch);
            OMP_LOOP_EX_END();
          }
        }
        OMP_THROW_EX();
      } else {
        for (int32_t a = 0; a < num_act; ++a) {
          const auto& an = cur_level[static_cast<size_t>(a)];
          h_starts[static_cast<size_t>(a)] = an.start;
          h_ends[static_cast<size_t>(a)] = an.end;
          h_w[static_cast<size_t>(a)] = an.w_total;
          h_ev[static_cast<size_t>(a)] = an.ev_total;
          SampleNodeFeaturesDeterministic(
              key_lo, key_hi, tree_base + an.batch_idx, an.local_node_id, block_plan,
              h_sampled_feats.data() + static_cast<size_t>(a) * static_cast<size_t>(mtry),
              &feat_scratch);
        }
      }

      const size_t n_act_sz = static_cast<size_t>(num_act);
      const int64_t total_pairs = static_cast<int64_t>(num_act) * static_cast<int64_t>(mtry);
      const size_t n_pairs_sz = static_cast<size_t>(total_pairs);
      ensure_capacity(&d_starts, n_act_sz);
      ensure_capacity(&d_ends, n_act_sz);
      ensure_capacity(&d_node_w, n_act_sz);
      ensure_capacity(&d_node_ev, n_act_sz);
      ensure_capacity(&d_node_abs_scale, n_act_sz);
      if (is_linear_node) {
        ensure_capacity(&d_node_var_m, n_act_sz);
      } else {
        ensure_capacity(&d_node_num_active, n_act_sz);
      }
      ensure_capacity(&d_sampled_feats, n_pairs_sz);
      ensure_capacity(&d_cands, n_pairs_sz);
      ensure_capacity(&d_best, n_act_sz);
      ensure_capacity(&d_jobs, n_act_sz);
      ensure_capacity(&d_child_stats, n_act_sz);
      CopyFromHostToCUDADevice<int64_t>(d_starts.RawData(), h_starts.data(), n_act_sz, __FILE__, __LINE__);
      CopyFromHostToCUDADevice<int64_t>(d_ends.RawData(), h_ends.data(), n_act_sz, __FILE__, __LINE__);
      CopyFromHostToCUDADevice<double>(d_node_w.RawData(), h_w.data(), n_act_sz, __FILE__, __LINE__);
      CopyFromHostToCUDADevice<double>(d_node_ev.RawData(), h_ev.data(), n_act_sz, __FILE__, __LINE__);
      CopyFromHostToCUDADevice<int32_t>(d_sampled_feats.RawData(), h_sampled_feats.data(), n_pairs_sz, __FILE__, __LINE__);

      if (is_lrs) {
        ComputeNodeMartingaleResidualsKernel<<<static_cast<unsigned>(num_act), kSFBlock>>>(
            d_time_group.RawData(), d_event.RawData(), d_weight.RawData(),
            d_struct_rows.RawData(), d_starts.RawData(), d_ends.RawData(),
            d_node_w.RawData(), d_row_m.RawData(),
            d_node_var_m.RawData(), d_node_abs_scale.RawData());
        for (int64_t off = 0; off < total_pairs; off += kMaxPairBlocksPerLaunch) {
          const int64_t chunk = std::min<int64_t>(kMaxPairBlocksPerLaunch, total_pairs - off);
          if (cfg.criterion == kSurvivalCriterionLogRankScore) {
            ScoreLogRankScoreKernel<<<static_cast<unsigned>(chunk), kSFBlock>>>(
                d_binned_cols.RawData(), nrow, d_event.RawData(), d_weight.RawData(),
                d_feat_bin_counts.RawData(), d_struct_rows.RawData(),
                reinterpret_cast<const int64_t*>(d_row_m.RawData()),
                d_starts.RawData(), d_ends.RawData(), d_node_w.RawData(), d_node_ev.RawData(),
                d_node_var_m.RawData(), d_node_abs_scale.RawData(),
                d_sampled_feats.RawData(), d_feat_weight.RawData(), mtry, off, total_pairs,
                min_samples_leaf, min_events_leaf, d_cands.RawData());
          } else {
            ScoreMaxstatKernel<<<static_cast<unsigned>(chunk), kSFBlock>>>(
                d_binned_cols.RawData(), nrow, d_event.RawData(), d_weight.RawData(),
                d_feat_bin_counts.RawData(), d_struct_rows.RawData(),
                reinterpret_cast<const int64_t*>(d_row_m.RawData()),
                d_starts.RawData(), d_ends.RawData(), d_node_w.RawData(), d_node_ev.RawData(),
                d_node_var_m.RawData(), d_node_abs_scale.RawData(),
                d_sampled_feats.RawData(), d_feat_weight.RawData(), mtry, off, total_pairs,
                min_samples_leaf, min_events_leaf, cfg.maxstat_minprop, maxstat_min_nlp,
                d_cands.RawData());
          }
        }
      } else if (is_cindex) {
        ComputeNodeCIndexScoresKernel<<<static_cast<unsigned>(num_act), kSFBlock>>>(
            d_time_group.RawData(), d_event.RawData(), d_weight.RawData(),
            d_struct_rows.RawData(), d_starts.RawData(), d_ends.RawData(),
            d_row_m.RawData(), d_row_aux.RawData(),
            d_node_var_m.RawData(), d_node_abs_scale.RawData());
        for (int64_t off = 0; off < total_pairs; off += kMaxPairBlocksPerLaunch) {
          const int64_t chunk = std::min<int64_t>(kMaxPairBlocksPerLaunch, total_pairs - off);
          ScoreCIndexKernel<<<static_cast<unsigned>(chunk), kSFBlock>>>(
              d_binned_cols.RawData(), nrow, d_event.RawData(), d_weight.RawData(),
              d_feat_bin_counts.RawData(), d_struct_rows.RawData(),
                reinterpret_cast<const int64_t*>(d_row_m.RawData()),
              d_starts.RawData(), d_ends.RawData(), d_node_w.RawData(), d_node_ev.RawData(),
              d_node_var_m.RawData(), d_node_abs_scale.RawData(),
              d_sampled_feats.RawData(), d_feat_weight.RawData(), mtry, off, total_pairs,
              min_samples_leaf, min_events_leaf, d_cands.RawData());
        }
      } else {
        PrecomputeLogRankNodeStatsKernel<<<static_cast<unsigned>(num_act), kSFBlock>>>(
            d_time_group.RawData(), d_event.RawData(), d_weight.RawData(),
            d_struct_rows.RawData(), d_starts.RawData(), d_ends.RawData(),
            d_node_w.RawData(), cfg.criterion,
            d_row_u_coef.RawData(), d_row_u_low.RawData(), d_row_s_coef.RawData(),
            d_row_wdf.RawData(), d_row_inv_Y.RawData(),
            d_active_ends.RawData(), d_node_num_active.RawData(), d_node_abs_scale.RawData());
        for (int64_t off = 0; off < total_pairs; off += kMaxPairBlocksPerLaunch) {
          const int64_t chunk = std::min<int64_t>(kMaxPairBlocksPerLaunch, total_pairs - off);
          if (binned.is_unweighted) {
            ScoreExactLogRankKernel<true><<<static_cast<unsigned>(chunk), kSFBlock>>>(
                d_binned_cols.RawData(), nrow, d_event.RawData(), d_weight.RawData(),
                d_feat_bin_counts.RawData(), d_struct_rows.RawData(),
                reinterpret_cast<const int64_t*>(d_row_u_coef.RawData()), d_row_u_low.RawData(),
                reinterpret_cast<const int64_t*>(d_row_s_coef.RawData()),
                d_row_wdf.RawData(), d_row_inv_Y.RawData(),
                d_active_ends.RawData(), d_node_num_active.RawData(), d_node_abs_scale.RawData(),
                d_starts.RawData(), d_ends.RawData(), d_node_w.RawData(), d_node_ev.RawData(),
                d_sampled_feats.RawData(), d_feat_weight.RawData(), mtry, off, total_pairs,
                min_samples_leaf, min_events_leaf, d_cands.RawData());
          } else {
            ScoreExactLogRankKernel<false><<<static_cast<unsigned>(chunk), kSFBlock>>>(
                d_binned_cols.RawData(), nrow, d_event.RawData(), d_weight.RawData(),
                d_feat_bin_counts.RawData(), d_struct_rows.RawData(),
                reinterpret_cast<const int64_t*>(d_row_u_coef.RawData()), d_row_u_low.RawData(),
                reinterpret_cast<const int64_t*>(d_row_s_coef.RawData()),
                d_row_wdf.RawData(), d_row_inv_Y.RawData(),
                d_active_ends.RawData(), d_node_num_active.RawData(), d_node_abs_scale.RawData(),
                d_starts.RawData(), d_ends.RawData(), d_node_w.RawData(), d_node_ev.RawData(),
                d_sampled_feats.RawData(), d_feat_weight.RawData(), mtry, off, total_pairs,
                min_samples_leaf, min_events_leaf, d_cands.RawData());
          }
        }
      }

      ReduceBestSplitPerNodeKernel<<<static_cast<unsigned>(num_act), kSFBlock>>>(
          d_cands.RawData(), num_act, mtry, d_best.RawData());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());

      std::vector<DeviceSplitCand> h_best(static_cast<size_t>(num_act));
      CopyFromCUDADeviceToHost<DeviceSplitCand>(h_best.data(), d_best.RawData(), h_best.size(),
                                                __FILE__, __LINE__);

      std::vector<std::vector<int32_t>> per_tree_valid(static_cast<size_t>(B));
      for (int32_t a = 0; a < num_act; ++a) {
        if (h_best[static_cast<size_t>(a)].feat >= 0) {
          per_tree_valid[static_cast<size_t>(cur_level[static_cast<size_t>(a)].batch_idx)]
              .push_back(a);
        }
      }

      std::vector<int32_t> chosen_active;
      chosen_active.reserve(static_cast<size_t>(num_act));
      for (int32_t b = 0; b < B; ++b) {
        auto& v = per_tree_valid[static_cast<size_t>(b)];
        if (v.empty()) continue;
        const int32_t rem = cfg.max_leaves - batch_trees[static_cast<size_t>(b)].current_leaves;
        if (rem <= 0) continue;
        if (static_cast<int32_t>(v.size()) > rem) {
          std::stable_sort(v.begin(), v.end(), [&](int32_t ia, int32_t ib) {
            const uint64_t qa = SurvivalMath::QuantizePositiveScore(h_best[static_cast<size_t>(ia)].score);
            const uint64_t qb = SurvivalMath::QuantizePositiveScore(h_best[static_cast<size_t>(ib)].score);
            if (qa != qb) return qa > qb;
            return cur_level[static_cast<size_t>(ia)].local_node_id <
                   cur_level[static_cast<size_t>(ib)].local_node_id;
          });
          v.resize(static_cast<size_t>(rem));
          std::sort(v.begin(), v.end());
        }
        for (int32_t a : v) chosen_active.push_back(a);
      }

      if (chosen_active.empty()) break;

      const int32_t num_jobs = static_cast<int32_t>(chosen_active.size());
      std::vector<DeviceSplitJob> h_jobs(static_cast<size_t>(num_jobs));
      std::vector<std::pair<int32_t, int32_t>> child_ids(static_cast<size_t>(num_jobs));

      for (int32_t j = 0; j < num_jobs; ++j) {
        const int32_t a = chosen_active[static_cast<size_t>(j)];
        const auto& an = cur_level[static_cast<size_t>(a)];
        const auto& sc = h_best[static_cast<size_t>(a)];
        auto& tr = batch_trees[static_cast<size_t>(an.batch_idx)];
        const int32_t left_id = tr.AddLeaf();
        const int32_t right_id = tr.AddLeaf();
        const int64_t edge_off = binned.feat_edge_offsets[static_cast<size_t>(sc.feat)];

        tr.feat[static_cast<size_t>(an.local_node_id)] = sc.feat;
        tr.left[static_cast<size_t>(an.local_node_id)] = left_id;
        tr.right[static_cast<size_t>(an.local_node_id)] = right_id;
        tr.thresh[static_cast<size_t>(an.local_node_id)] =
            binned.feat_bin_edges[static_cast<size_t>(edge_off + sc.bin)];
        tr.def_left[static_cast<size_t>(an.local_node_id)] = sc.def_left;
        tr.split_bin[static_cast<size_t>(an.local_node_id)] = sc.bin;
        ++tr.current_leaves;
        tr.split_scores.emplace_back(sc.feat, sc.score);

        h_jobs[static_cast<size_t>(j)] = {an.start, an.end, sc.feat, sc.bin, sc.def_left};
        child_ids[static_cast<size_t>(j)] = {left_id, right_id};
      }

      CopyFromHostToCUDADevice<DeviceSplitJob>(
          d_jobs.RawData(), h_jobs.data(), static_cast<size_t>(num_jobs), __FILE__, __LINE__);
      StablePartitionNodesKernel<<<static_cast<unsigned>(num_jobs), kSFBlock>>>(
          d_binned_cols.RawData(), nrow, d_weight.RawData(), d_event.RawData(),
          d_jobs.RawData(), num_jobs, d_struct_rows.RawData(), d_tmp_rows.RawData(),
          d_child_stats.RawData());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());

      std::vector<DeviceSplitChildStats> h_child_stats(static_cast<size_t>(num_jobs));
      CopyFromCUDADeviceToHost<DeviceSplitChildStats>(
          h_child_stats.data(), d_child_stats.RawData(), h_child_stats.size(), __FILE__, __LINE__);

      std::vector<HostActiveNode> next_level;
      next_level.reserve(static_cast<size_t>(num_jobs) * 2);
      for (int32_t j = 0; j < num_jobs; ++j) {
        const int32_t a = chosen_active[static_cast<size_t>(j)];
        const auto& an = cur_level[static_cast<size_t>(a)];
        const auto& cs = h_child_stats[static_cast<size_t>(j)];
        const int64_t mid = an.start + static_cast<int64_t>(cs.n_left);
        next_level.push_back({an.batch_idx, child_ids[static_cast<size_t>(j)].first,
                              an.start, mid, cs.w_left, cs.ev_left});
        next_level.push_back({an.batch_idx, child_ids[static_cast<size_t>(j)].second,
                              mid, an.end, cs.w_right, cs.ev_right});
      }
      cur_level.swap(next_level);
    }

    // 3. Populate exact uncoarsened per-leaf Nelson-Aalen CHF and Kaplan-Meier curves
    // with strict ancestor backoff (identical to CPU, zero FP64 atomic nondeterminism).
    {
      OMP_INIT_EX();
      #pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
      for (int32_t b = 0; b < B; ++b) {
        OMP_LOOP_EX_BEGIN();
        auto& tr = batch_trees[static_cast<size_t>(b)];
        const size_t nn = tr.feat.size();
        int32_t lcnt = 0;
        for (size_t u = 0; u < nn; ++u) {
          if (tr.feat[u] < 0) tr.leaf_local_id[u] = lcnt++;
        }
        tr.num_leaves = lcnt;
        const auto& leaf_src = (cfg.honest != 0)
            ? batch_est[static_cast<size_t>(b)]
            : batch_struct[static_cast<size_t>(b)];
        PopulateTreeLeafCurvesWithAncestorBackoff(
            binned, tr.feat, tr.split_bin, tr.def_left, tr.left, tr.right,
            tr.leaf_local_id, lcnt, leaf_src, &tr.leaf_chf, &tr.leaf_surv, &tr.leaf_mort);
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    }

    // 4. Checked 64-bit append into model CSR arrays.
    for (int32_t b = 0; b < B; ++b) {
      const auto& tr = batch_trees[static_cast<size_t>(b)];
      const int64_t nn = static_cast<int64_t>(tr.feat.size());
      if (global_nodes_64 + nn > std::numeric_limits<int32_t>::max() ||
          global_leaves_64 + tr.num_leaves > std::numeric_limits<int32_t>::max()) {
        Log::Fatal("FitSurvivalForestCUDA: forest exceeds int32 node/leaf CSR capacity.");
      }
      const int32_t global_leaf_off = static_cast<int32_t>(global_leaves_64);
      // In tree order, so that the sum does not depend on how many trees fit into a batch.
      for (const auto& split : tr.split_scores) {
        model->feature_importances[static_cast<size_t>(split.first)] += split.second;
      }
      model->node_feature.insert(model->node_feature.end(), tr.feat.begin(), tr.feat.end());
      model->node_left.insert(model->node_left.end(), tr.left.begin(), tr.left.end());
      model->node_right.insert(model->node_right.end(), tr.right.begin(), tr.right.end());
      model->node_threshold.insert(model->node_threshold.end(), tr.thresh.begin(), tr.thresh.end());
      model->node_default_left.insert(model->node_default_left.end(),
                                      tr.def_left.begin(), tr.def_left.end());
      for (size_t u = 0; u < tr.feat.size(); ++u) {
        model->node_leaf_id.push_back(
            (tr.leaf_local_id[u] >= 0) ? (global_leaf_off + tr.leaf_local_id[u]) : -1);
      }
      model->leaf_mortality.insert(model->leaf_mortality.end(),
                                   tr.leaf_mort.begin(), tr.leaf_mort.end());
      model->leaf_chf.insert(model->leaf_chf.end(), tr.leaf_chf.begin(), tr.leaf_chf.end());
      model->leaf_surv.insert(model->leaf_surv.end(), tr.leaf_surv.begin(), tr.leaf_surv.end());
      global_nodes_64 += nn;
      global_leaves_64 += tr.num_leaves;
      model->tree_node_offsets.push_back(static_cast<int32_t>(global_nodes_64));
    }
    model->num_leaves_total = static_cast<int32_t>(global_leaves_64);
  }
}

void PredictSurvivalForestRiskCUDA(const SurvivalForestModel& model,
                                   const float* data_row_major,
                                   int64_t nrow,
                                   int32_t ncol,
                                   double* out_risk) {
  EnsureDeviceSurvivalForestUploaded(model);
  ScopedSFDeviceGuard dev_guard(model.device_id);
  const auto& df = *model.device_forest;

  const int64_t max_chunk = std::max<int64_t>(
      1, std::min<int64_t>(nrow, (64LL << 20) / std::max<int64_t>(1, static_cast<int64_t>(ncol) * sizeof(float))));
  CUDAVector<float> d_x(static_cast<size_t>(max_chunk) * static_cast<size_t>(ncol));
  CUDAVector<double> d_out(static_cast<size_t>(max_chunk));

  for (int64_t off = 0; off < nrow; off += max_chunk) {
    const int64_t chunk = std::min<int64_t>(max_chunk, nrow - off);
    CopyFromHostToCUDADevice<float>(
        d_x.RawData(), data_row_major + static_cast<size_t>(off) * static_cast<size_t>(ncol),
        static_cast<size_t>(chunk) * static_cast<size_t>(ncol), __FILE__, __LINE__);
    const uint32_t blocks = CUDABlockCount(chunk, kSFBlock);
    PredictRiskKernel<<<blocks, kSFBlock>>>(
        d_x.RawData(), chunk, ncol, model.num_trees,
        df.tree_node_offsets.RawData(), df.node_feature.RawData(),
        df.node_left.RawData(), df.node_right.RawData(),
        df.node_threshold.RawData(), df.node_default_left.RawData(),
        df.node_leaf_id.RawData(), df.leaf_mortality.RawData(), d_out.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    CopyFromCUDADeviceToHost<double>(
        out_risk + off, d_out.RawData(), static_cast<size_t>(chunk), __FILE__, __LINE__);
  }
}

void PredictSurvivalForestCurveCUDA(const SurvivalForestModel& model,
                                    const float* data_row_major,
                                    int64_t nrow,
                                    int32_t ncol,
                                    bool survival_mode,
                                    double* out_curve) {
  EnsureDeviceSurvivalForestUploaded(model);
  ScopedSFDeviceGuard dev_guard(model.device_id);
  const auto& df = *model.device_forest;
  const int32_t M = model.num_times;

  const size_t row_bytes = static_cast<size_t>(ncol) * sizeof(float) +
                           static_cast<size_t>(M) * sizeof(double);
  const int64_t max_chunk = std::max<int64_t>(
      1, std::min<int64_t>(nrow, std::min<int64_t>(65535, static_cast<int64_t>((64ULL << 20) / std::max<size_t>(1, row_bytes)))));
  CUDAVector<float> d_x(static_cast<size_t>(max_chunk) * static_cast<size_t>(ncol));
  CUDAVector<double> d_out(static_cast<size_t>(max_chunk) * static_cast<size_t>(M));
  const float* d_table = survival_mode ? df.leaf_surv.RawData() : df.leaf_chf.RawData();

  for (int64_t off = 0; off < nrow; off += max_chunk) {
    const int64_t chunk = std::min<int64_t>(max_chunk, nrow - off);
    CopyFromHostToCUDADevice<float>(
        d_x.RawData(), data_row_major + static_cast<size_t>(off) * static_cast<size_t>(ncol),
        static_cast<size_t>(chunk) * static_cast<size_t>(ncol), __FILE__, __LINE__);
    PredictCurveKernel<<<static_cast<unsigned>(chunk), kSFBlock>>>(
        d_x.RawData(), chunk, ncol, model.num_trees, M,
        df.tree_node_offsets.RawData(), df.node_feature.RawData(),
        df.node_left.RawData(), df.node_right.RawData(),
        df.node_threshold.RawData(), df.node_default_left.RawData(),
        df.node_leaf_id.RawData(), d_table, d_out.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    CopyFromCUDADeviceToHost<double>(
        out_curve + static_cast<size_t>(off) * static_cast<size_t>(M),
        d_out.RawData(), static_cast<size_t>(chunk) * static_cast<size_t>(M), __FILE__, __LINE__);
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
