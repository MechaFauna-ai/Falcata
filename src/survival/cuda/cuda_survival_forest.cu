/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/survival_forest.h>
#include <Falcata/utils/log.h>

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
  }
  ~ScopedSFDeviceGuard() noexcept {
    if (switched && prev_dev >= 0) {
      (void)cudaSetDevice(prev_dev);
    }
  }
};

struct DeviceRowMult {
  int32_t desc_row;
  int32_t mult;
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

// Draw bootstrap multiplicities for B trees simultaneously (exact-N draw, bit-identical to CPU).
__global__ void BootstrapDrawBatchedKernel(int32_t nrow,
                                           const int32_t* __restrict__ orig_to_desc,
                                           const double* __restrict__ weight,
                                           uint32_t key_lo,
                                           uint32_t key_hi,
                                           int32_t tree_base,
                                           int32_t* __restrict__ out_mult) {
  const int32_t b = static_cast<int32_t>(blockIdx.y);
  const int32_t k = static_cast<int32_t>(blockIdx.x) * kSFBlock + static_cast<int32_t>(threadIdx.x);
  if (k >= nrow) return;
  const uint32_t h = SurvivalMath::SFPhiloxU32(
      key_lo, key_hi, static_cast<uint32_t>(tree_base + b),
      static_cast<uint32_t>(k), 0u, SurvivalMath::kDomainBootstrap);
  const int32_t orig = static_cast<int32_t>(
      SurvivalMath::SFMapRange(h, static_cast<uint32_t>(nrow)));
  const int32_t d = orig_to_desc[orig];
  if (weight[d] > 0.0) {
    atomicAdd(&out_mult[static_cast<size_t>(b) * static_cast<size_t>(nrow) +
                        static_cast<size_t>(d)], 1);
  }
}

// Draw subsampling indicators for B trees simultaneously (bit-identical to CPU).
__global__ void SubsampleDrawBatchedKernel(int32_t nrow,
                                           const int32_t* __restrict__ desc_to_orig,
                                           const double* __restrict__ weight,
                                           uint32_t key_lo,
                                           uint32_t key_hi,
                                           int32_t tree_base,
                                           uint64_t sub_thresh,
                                           int32_t* __restrict__ out_mult) {
  const int32_t b = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(blockIdx.x) * kSFBlock + static_cast<int32_t>(threadIdx.x);
  if (d >= nrow) return;
  int32_t m = 0;
  if (weight[d] > 0.0) {
    if (sub_thresh >= (1ULL << 32)) {
      m = 1;
    } else {
      const int32_t orig = desc_to_orig[d];
      const uint32_t hs = SurvivalMath::SFPhiloxU32(
          key_lo, key_hi, static_cast<uint32_t>(tree_base + b),
          static_cast<uint32_t>(orig), 0u, SurvivalMath::kDomainSubsample);
      if (static_cast<uint64_t>(hs) < sub_thresh) m = 1;
    }
  }
  out_mult[static_cast<size_t>(b) * static_cast<size_t>(nrow) + static_cast<size_t>(d)] = m;
}

// Order-preserving compaction of sampled rows per tree (1 block per tree, strictly descending time order).
__global__ void CompactSampledRowsKernel(int32_t nrow,
                                         const int32_t* __restrict__ mult_all,
                                         const int32_t* __restrict__ desc_to_orig,
                                         const double* __restrict__ weight,
                                         const uint8_t* __restrict__ event,
                                         uint32_t key_lo,
                                         uint32_t key_hi,
                                         int32_t tree_base,
                                         int32_t honest,
                                         uint64_t est_thresh,
                                         DeviceRowMult* __restrict__ out_struct_rows,
                                         DeviceRowMult* __restrict__ out_est_rows,
                                         int32_t* __restrict__ out_counts,
                                         double* __restrict__ out_root_we) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const size_t base = static_cast<size_t>(b) * static_cast<size_t>(nrow);
  const int32_t* mult = mult_all + base;
  DeviceRowMult* dst_s = out_struct_rows + base;
  DeviceRowMult* dst_e = (honest != 0) ? (out_est_rows + base) : nullptr;

  __shared__ int32_t s_scan_s[kSFBlock];
  __shared__ int32_t s_scan_e[kSFBlock];
  __shared__ double s_w[kSFBlock];
  __shared__ double s_ev[kSFBlock];

  int32_t off_s = 0;
  int32_t off_e = 0;
  double local_w = 0.0;
  double local_ev = 0.0;

  for (int32_t tile = 0; tile < nrow; tile += kSFBlock) {
    const int32_t d = tile + tid;
    int32_t m = 0;
    int32_t is_s = 0;
    int32_t is_e = 0;
    if (d < nrow) {
      m = mult[d];
      if (m > 0) {
        if (honest != 0) {
          const int32_t orig = desc_to_orig[d];
          const uint32_t he = SurvivalMath::SFPhiloxU32(
              key_lo, key_hi, static_cast<uint32_t>(tree_base + b),
              static_cast<uint32_t>(orig), 0u, SurvivalMath::kDomainHonest);
          if (static_cast<uint64_t>(he) < est_thresh) {
            is_e = 1;
          } else {
            is_s = 1;
          }
        } else {
          is_s = 1;
        }
      }
    }
    if (is_s != 0) {
      const double w = weight[d] * static_cast<double>(m);
      local_w += w;
      if (event[d] != 0u) local_ev += w;
    }
    s_scan_s[tid] = is_s;
    s_scan_e[tid] = is_e;
    __syncthreads();

    // Inclusive Hillis-Steele scan across 256 threads.
    for (int stride = 1; stride < kSFBlock; stride <<= 1) {
      int32_t vs = s_scan_s[tid];
      int32_t ve = s_scan_e[tid];
      if (tid >= stride) {
        vs += s_scan_s[tid - stride];
        ve += s_scan_e[tid - stride];
      }
      __syncthreads();
      s_scan_s[tid] = vs;
      s_scan_e[tid] = ve;
      __syncthreads();
    }

    const int32_t pos_s = s_scan_s[tid] - is_s;
    const int32_t pos_e = s_scan_e[tid] - is_e;
    if (is_s != 0) {
      dst_s[off_s + pos_s] = {d, m};
    } else if (is_e != 0 && dst_e != nullptr) {
      dst_e[off_e + pos_e] = {d, m};
    }
    off_s += s_scan_s[kSFBlock - 1];
    off_e += s_scan_e[kSFBlock - 1];
    __syncthreads();
  }

  // Fallback if small-N honest/subsample left struct_rows empty: include all positive-weight rows.
  if (off_s == 0) {
    local_w = 0.0;
    local_ev = 0.0;
    for (int32_t tile = 0; tile < nrow; tile += kSFBlock) {
      const int32_t d = tile + tid;
      const int32_t is_s = (d < nrow && weight[d] > 0.0) ? 1 : 0;
      if (is_s != 0) {
        local_w += weight[d];
        if (event[d] != 0u) local_ev += weight[d];
      }
      s_scan_s[tid] = is_s;
      __syncthreads();
      for (int stride = 1; stride < kSFBlock; stride <<= 1) {
        int32_t vs = s_scan_s[tid];
        if (tid >= stride) vs += s_scan_s[tid - stride];
        __syncthreads();
        s_scan_s[tid] = vs;
        __syncthreads();
      }
      if (is_s != 0) {
        dst_s[off_s + s_scan_s[tid] - 1] = {d, 1};
      }
      off_s += s_scan_s[kSFBlock - 1];
      __syncthreads();
    }
  }

  s_w[tid] = local_w;
  s_ev[tid] = local_ev;
  __syncthreads();
  for (int off = kSFBlock >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      s_w[tid] += s_w[tid + off];
      s_ev[tid] += s_ev[tid + off];
    }
    __syncthreads();
  }
  if (tid == 0) {
    out_counts[2 * b] = off_s;
    out_counts[2 * b + 1] = off_e;
    out_root_we[2 * b] = s_w[0];
    out_root_we[2 * b + 1] = s_ev[0];
  }
}

// Exact Mantel-Haenszel Log-Rank and Gehan-Breslow split scorer across (active_node, feature_slot) pairs.
// Each block has 256 threads: thread b evaluates candidate split threshold bin b in parallel
// as the block streams tiles of 256 descending-time rows through shared memory.
// Template parameter kUnweighted uses exact int32 registers in the per-row loop for full RTX throughput.
template <bool kUnweighted>
__global__ void ScoreExactLogRankKernel(
    const uint8_t* __restrict__ binned_cols,
    int32_t nrow,
    const int32_t* __restrict__ time_group,
    const uint8_t* __restrict__ event,
    const double* __restrict__ weight,
    const int32_t* __restrict__ feat_bin_counts,
    const DeviceRowMult* __restrict__ struct_rows,
    const int64_t* __restrict__ node_starts,
    const int64_t* __restrict__ node_ends,
    const double* __restrict__ node_w_totals,
    const double* __restrict__ node_ev_totals,
    const int32_t* __restrict__ sampled_feats,
    int32_t mtry,
    int64_t pair_offset,
    int64_t total_pairs,
    int32_t criterion,
    double min_samples_leaf,
    double min_events_leaf,
    DeviceSplitCand* __restrict__ out_cands) {
  const int64_t pair_idx = pair_offset + static_cast<int64_t>(blockIdx.x);
  if (pair_idx >= total_pairs) return;
  const int32_t a = static_cast<int32_t>(pair_idx / static_cast<int64_t>(mtry));
  const int32_t feat = sampled_feats[pair_idx];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const int64_t start = node_starts[a];
  const int64_t end = node_ends[a];
  const int32_t n_rows = static_cast<int32_t>(end - start);
  const int32_t nbins = feat_bin_counts[feat];
  const double node_w_total = node_w_totals[a];
  const double node_ev_total = node_ev_totals[a];

  if (nbins < 2 || n_rows < 2 ||
      node_w_total < 2.0 * min_samples_leaf ||
      node_ev_total < 2.0 * min_events_leaf) {
    if (tid == 0) {
      out_cands[pair_idx] = {-1.0, -1, -1, 1u};
    }
    return;
  }

  const int32_t n_splits = nbins - 1;
  const uint8_t* col = binned_cols + static_cast<size_t>(feat) * static_cast<size_t>(nrow);

  __shared__ uint8_t s_bin[kSFBlock];
  __shared__ int32_t s_tg[kSFBlock];
  __shared__ uint8_t s_ev[kSFBlock];
  __shared__ int32_t s_mult[kSFBlock];
  __shared__ double s_w[kSFBlock];
  __shared__ int32_t s_has_nan;

  if (tid == 0) s_has_nan = 0;
  __syncthreads();

  // Quick cooperative scan to detect if this node has any missing values in feat.
  for (int32_t i = tid; i < n_rows; i += kSFBlock) {
    const int32_t r = struct_rows[start + i].desc_row;
    if (col[r] == kSurvivalMissingBin) {
      s_has_nan = 1;
      break;
    }
  }
  __syncthreads();
  const bool has_nan = (s_has_nan != 0);

  // Uniform parent accumulators (identical across all 256 threads).
  double Y_total = 0.0;
  int32_t n_total = 0;
  double d_cur = 0.0;
  double Y_nan = 0.0;
  double d_nan_cur = 0.0;
  double ev_nan_tot = 0.0;
  int32_t cur_tg = -1;

  // Per-thread candidate split accumulators for bin b = tid.
  int32_t Y_L_i = 0;
  int32_t d_L_i = 0;
  int32_t ev_L_i = 0;
  double Y_L_d = 0.0;
  double d_L_d = 0.0;
  double ev_L_d = 0.0;

  double U_dr = 0.0, V_dr = 0.0;
  double U_dl = 0.0, V_dl = 0.0;
  const bool active_bin = (tid < n_splits);

  auto flush_group = [&]() {
    if (d_cur > 0.0) {
      const double fpc = SurvivalMath::ComputeLogRankFPC(Y_total, d_cur, n_total);
      if (fpc > 0.0 && active_bin) {
        const double tw = (criterion == kSurvivalCriterionBreslow)
            ? (Y_total / node_w_total)
            : 1.0;
        const double tw2 = tw * tw;
        const double inv_Y = 1.0 / Y_total;
        const double y_lf = kUnweighted ? static_cast<double>(Y_L_i) : Y_L_d;
        const double d_lf = kUnweighted ? static_cast<double>(d_L_i) : d_L_d;
        const double p = y_lf * inv_Y;
        U_dr += tw * (d_lf - p * d_cur);
        V_dr += tw2 * p * (1.0 - p) * fpc * d_cur;
        if (has_nan) {
          const double p_l = (y_lf + Y_nan) * inv_Y;
          U_dl += tw * ((d_lf + d_nan_cur) - p_l * d_cur);
          V_dl += tw2 * p_l * (1.0 - p_l) * fpc * d_cur;
        }
      }
      d_cur = 0.0;
      d_nan_cur = 0.0;
      d_L_i = 0;
      d_L_d = 0.0;
    }
  };

  for (int32_t tile = 0; tile < n_rows; tile += kSFBlock) {
    const int32_t tile_len = min(kSFBlock, n_rows - tile);
    if (tid < tile_len) {
      const DeviceRowMult rm = struct_rows[start + tile + tid];
      s_bin[tid] = col[rm.desc_row];
      s_tg[tid] = time_group[rm.desc_row];
      s_ev[tid] = event[rm.desc_row];
      s_mult[tid] = rm.mult;
      if (!kUnweighted) {
        s_w[tid] = weight[rm.desc_row] * static_cast<double>(rm.mult);
      }
    }
    __syncthreads();

    for (int32_t j = 0; j < tile_len; ++j) {
      const int32_t tg = s_tg[j];
      if ((tile + j) > 0 && tg != cur_tg) {
        flush_group();
      }
      cur_tg = tg;
      const uint8_t bin_r = s_bin[j];
      const uint8_t ev_r = s_ev[j];
      const int32_t m_r = s_mult[j];
      const double w_r = kUnweighted ? static_cast<double>(m_r) : s_w[j];
      Y_total += w_r;
      n_total += m_r;
      if (ev_r != 0u) d_cur += w_r;
      if (bin_r == kSurvivalMissingBin) {
        Y_nan += w_r;
        if (ev_r != 0u) {
          d_nan_cur += w_r;
          ev_nan_tot += w_r;
        }
      } else if (active_bin && static_cast<int32_t>(bin_r) <= tid) {
        if (kUnweighted) {
          Y_L_i += m_r;
          if (ev_r != 0u) {
            d_L_i += m_r;
            ev_L_i += m_r;
          }
        } else {
          Y_L_d += w_r;
          if (ev_r != 0u) {
            d_L_d += w_r;
            ev_L_d += w_r;
          }
        }
      }
    }
    __syncthreads();
  }
  flush_group();

  // Evaluate candidate split at thread tid.
  double best_sc = -1.0;
  int32_t best_bin = -1;
  uint8_t best_dl = 1u;
  if (active_bin) {
    const double pref_w = kUnweighted ? static_cast<double>(Y_L_i) : Y_L_d;
    const double pref_ev = kUnweighted ? static_cast<double>(ev_L_i) : ev_L_d;
    {
      const double sc = SurvivalMath::FinalizeLogRankScore(
          U_dr, V_dr, pref_w, node_w_total - pref_w, pref_ev, node_ev_total - pref_ev,
          min_samples_leaf, min_events_leaf);
      const uint8_t dl = has_nan ? 0u : 1u;
      if (SurvivalMath::IsBetterSplit(sc, feat, tid, dl,
                                      best_sc, (best_bin >= 0) ? feat : -1, best_bin, best_dl)) {
        best_sc = sc;
        best_bin = tid;
        best_dl = dl;
      }
    }
    if (has_nan) {
      const double w_l = pref_w + Y_nan;
      const double e_l = pref_ev + ev_nan_tot;
      const double sc = SurvivalMath::FinalizeLogRankScore(
          U_dl, V_dl, w_l, node_w_total - w_l, e_l, node_ev_total - e_l,
          min_samples_leaf, min_events_leaf);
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

// Compute per-row exact Martingale residuals m_i = E_i - H_S(T_i) for logrank_score (1 block per active node).
// Uses zero extra scratch beyond d_row_m[start..end) by storing per-group hazard jump d_k / Y_k
// at each time-group's first row in Pass 1 (descending time) and accumulating cum_H in Pass 2 (ascending time).
__global__ void ComputeNodeMartingaleResidualsKernel(
    const int32_t* __restrict__ time_group,
    const uint8_t* __restrict__ event,
    const double* __restrict__ weight,
    const DeviceRowMult* __restrict__ struct_rows,
    const int64_t* __restrict__ node_starts,
    const int64_t* __restrict__ node_ends,
    const double* __restrict__ node_w_totals,
    double* __restrict__ out_row_m,
    double* __restrict__ out_node_var_m) {
  const int32_t a = static_cast<int32_t>(blockIdx.x);
  if (threadIdx.x != 0) return;

  const int64_t start = node_starts[a];
  const int64_t end = node_ends[a];
  const int32_t n_rows = static_cast<int32_t>(end - start);
  const double node_w_total = node_w_totals[a];
  if (n_rows < 2 || !(node_w_total > SurvivalMath::kEps)) {
    out_node_var_m[a] = 0.0;
    return;
  }

  // Pass 1: descending time order -> compute Y_k, d_k per time group and store d_k / Y_k at group end - 1.
  double Y_running = 0.0;
  int32_t i = 0;
  while (i < n_rows) {
    const int32_t tg = time_group[struct_rows[start + i].desc_row];
    int32_t g_end = i;
    double d_k = 0.0;
    while (g_end < n_rows && time_group[struct_rows[start + g_end].desc_row] == tg) {
      const DeviceRowMult rm = struct_rows[start + g_end];
      const double w = weight[rm.desc_row] * static_cast<double>(rm.mult);
      Y_running += w;
      if (event[rm.desc_row] != 0u) d_k += w;
      out_row_m[start + g_end] = 0.0;
      ++g_end;
    }
    if (d_k > 0.0 && Y_running > SurvivalMath::kEps) {
      out_row_m[start + g_end - 1] = d_k / Y_running;
    }
    i = g_end;
  }

  // Pass 2: ascending time order (reverse scan) -> accumulate cum_H and write m_i = ev_i - cum_H.
  double cum_H = 0.0;
  double sum_wm2 = 0.0;
  int32_t pos = n_rows - 1;
  while (pos >= 0) {
    const int32_t tg = time_group[struct_rows[start + pos].desc_row];
    cum_H += out_row_m[start + pos];
    while (pos >= 0 && time_group[struct_rows[start + pos].desc_row] == tg) {
      const DeviceRowMult rm = struct_rows[start + pos];
      const double ev = (event[rm.desc_row] != 0u) ? 1.0 : 0.0;
      const double m = ev - cum_H;
      out_row_m[start + pos] = m;
      const double w = weight[rm.desc_row] * static_cast<double>(rm.mult);
      sum_wm2 += w * m * m;
      --pos;
    }
  }
  out_node_var_m[a] = sum_wm2 / node_w_total;
}

// Fast 1D 256-bin shared-memory histogram split scorer for logrank_score across (active_node, feat_slot) pairs.
__global__ void ScoreLogRankScoreKernel(
    const uint8_t* __restrict__ binned_cols,
    int32_t nrow,
    const uint8_t* __restrict__ event,
    const double* __restrict__ weight,
    const int32_t* __restrict__ feat_bin_counts,
    const DeviceRowMult* __restrict__ struct_rows,
    const double* __restrict__ row_m,
    const int64_t* __restrict__ node_starts,
    const int64_t* __restrict__ node_ends,
    const double* __restrict__ node_w_totals,
    const double* __restrict__ node_ev_totals,
    const double* __restrict__ node_var_m,
    const int32_t* __restrict__ sampled_feats,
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

  const int64_t start = node_starts[a];
  const int64_t end = node_ends[a];
  const int32_t n_rows = static_cast<int32_t>(end - start);
  const int32_t nbins = feat_bin_counts[feat];
  const double node_w_total = node_w_totals[a];
  const double node_ev_total = node_ev_totals[a];
  const double parent_var_m = node_var_m[a];

  if (nbins < 2 || n_rows < 2 || !(parent_var_m > SurvivalMath::kEps) ||
      node_w_total < 2.0 * min_samples_leaf ||
      node_ev_total < 2.0 * min_events_leaf) {
    if (tid == 0) out_cands[pair_idx] = {-1.0, -1, -1, 1u};
    return;
  }

  __shared__ double s_w[256];
  __shared__ double s_ev[256];
  __shared__ double s_wm[256];
  __shared__ int32_t s_has_nan;

  s_w[tid] = 0.0;
  s_ev[tid] = 0.0;
  s_wm[tid] = 0.0;
  if (tid == 0) s_has_nan = 0;
  __syncthreads();

  const uint8_t* col = binned_cols + static_cast<size_t>(feat) * static_cast<size_t>(nrow);
  for (int32_t i = tid; i < n_rows; i += kSFBlock) {
    const DeviceRowMult rm = struct_rows[start + i];
    const double w = weight[rm.desc_row] * static_cast<double>(rm.mult);
    const double ev = (event[rm.desc_row] != 0u) ? w : 0.0;
    const double wm = w * row_m[start + i];
    const uint8_t bin = col[rm.desc_row];
    if (bin == kSurvivalMissingBin) s_has_nan = 1;
    atomicAdd(&s_w[bin], w);
    if (ev > 0.0) atomicAdd(&s_ev[bin], ev);
    atomicAdd(&s_wm[bin], wm);
  }
  __syncthreads();

  if (tid == 0) {
    const bool has_nan = (s_has_nan != 0);
    const double nan_w = s_w[kSurvivalMissingBin];
    const double nan_ev = s_ev[kSurvivalMissingBin];
    const double nan_wm = s_wm[kSurvivalMissingBin];
    const int32_t n_splits = nbins - 1;

    double pref_w = 0.0, pref_ev = 0.0, pref_wm = 0.0;
    double best_sc = -1.0;
    int32_t best_bin = -1;
    uint8_t best_dl = 1u;

    for (int32_t b = 0; b < n_splits; ++b) {
      pref_w += s_w[b];
      pref_ev += s_ev[b];
      pref_wm += s_wm[b];
      {
        const double sc = SurvivalMath::FinalizeLogRankScoreStat(
            pref_wm, pref_w, node_w_total - pref_w, node_w_total, parent_var_m,
            pref_ev, node_ev_total - pref_ev, min_samples_leaf, min_events_leaf);
        const uint8_t dl = has_nan ? 0u : 1u;
        if (SurvivalMath::IsBetterSplit(sc, feat, b, dl,
                                        best_sc, (best_bin >= 0) ? feat : -1, best_bin, best_dl)) {
          best_sc = sc;
          best_bin = b;
          best_dl = dl;
        }
      }
      if (has_nan) {
        const double w_l = pref_w + nan_w;
        const double e_l = pref_ev + nan_ev;
        const double wm_l = pref_wm + nan_wm;
        const double sc = SurvivalMath::FinalizeLogRankScoreStat(
            wm_l, w_l, node_w_total - w_l, node_w_total, parent_var_m,
            e_l, node_ev_total - e_l, min_samples_leaf, min_events_leaf);
        if (SurvivalMath::IsBetterSplit(sc, feat, b, 1u,
                                        best_sc, (best_bin >= 0) ? feat : -1, best_bin, best_dl)) {
          best_sc = sc;
          best_bin = b;
          best_dl = 1u;
        }
      }
    }
    if (best_bin >= 0) {
      out_cands[pair_idx] = {best_sc, feat, best_bin, best_dl};
    } else {
      out_cands[pair_idx] = {-1.0, -1, -1, 1u};
    }
  }
}

// Reduce mtry feature candidates down to 1 best candidate per active node on GPU.
__global__ void ReduceBestSplitPerNodeKernel(const DeviceSplitCand* __restrict__ cands,
                                             int32_t num_active,
                                             int32_t mtry,
                                             DeviceSplitCand* __restrict__ out_best) {
  const int32_t a = static_cast<int32_t>(blockIdx.x);
  if (a >= num_active) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  DeviceSplitCand best = {-1.0, -1, -1, 1u};
  const int64_t base = static_cast<int64_t>(a) * static_cast<int64_t>(mtry);
  for (int32_t k = tid; k < mtry; k += kSFBlock) {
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

// Order-preserving (stable) GPU partition kernel: 1 block per split node.
// Preserves descending time order strictly across every depth with zero atomics.
__global__ void StablePartitionNodesKernel(const uint8_t* __restrict__ binned_cols,
                                           int32_t nrow,
                                           const double* __restrict__ weight,
                                           const uint8_t* __restrict__ event,
                                           const DeviceSplitJob* __restrict__ jobs,
                                           int32_t num_jobs,
                                           DeviceRowMult* __restrict__ struct_rows,
                                           DeviceRowMult* __restrict__ tmp_rows,
                                           DeviceSplitChildStats* __restrict__ out_stats) {
  const int32_t j = static_cast<int32_t>(blockIdx.x);
  if (j >= num_jobs) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const DeviceSplitJob job = jobs[j];
  const int64_t start = job.start;
  const int32_t n_rows = static_cast<int32_t>(job.end - start);
  const uint8_t* col = binned_cols + static_cast<size_t>(job.feat) * static_cast<size_t>(nrow);

  __shared__ int32_t s_scan[kSFBlock];
  __shared__ double s_lw[kSFBlock];
  __shared__ double s_lev[kSFBlock];
  __shared__ double s_rw[kSFBlock];
  __shared__ double s_rev[kSFBlock];

  // Pass 1: count total left rows and child weights/events.
  int32_t local_lcnt = 0;
  double lw = 0.0, lev = 0.0, rw = 0.0, rev = 0.0;
  for (int32_t i = tid; i < n_rows; i += kSFBlock) {
    const DeviceRowMult rm = struct_rows[start + i];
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

  // Pass 2: stable scatter into tmp_rows[start .. end) preserving descending time order.
  int64_t left_base = start;
  int64_t right_base = start + static_cast<int64_t>(total_left);
  for (int32_t tile = 0; tile < n_rows; tile += kSFBlock) {
    const int32_t tile_len = min(kSFBlock, n_rows - tile);
    DeviceRowMult rm = {0, 0};
    int32_t is_left = 0;
    if (tid < tile_len) {
      rm = struct_rows[start + tile + tid];
      const uint8_t bin = col[rm.desc_row];
      is_left = ((bin == kSurvivalMissingBin)
                     ? (job.def_left != 0u)
                     : (static_cast<int32_t>(bin) <= job.split_bin)) ? 1 : 0;
    }
    s_scan[tid] = is_left;
    __syncthreads();

    for (int stride = 1; stride < kSFBlock; stride <<= 1) {
      int32_t v = s_scan[tid];
      if (tid >= stride) v += s_scan[tid - stride];
      __syncthreads();
      s_scan[tid] = v;
      __syncthreads();
    }
    const int32_t tile_left = s_scan[kSFBlock - 1];
    if (tid < tile_len) {
      const int32_t lrank = s_scan[tid] - is_left;
      if (is_left != 0) {
        tmp_rows[left_base + lrank] = rm;
      } else {
        tmp_rows[right_base + (tid - lrank)] = rm;
      }
    }
    left_base += tile_left;
    right_base += (tile_len - tile_left);
    __syncthreads();
  }

  // Pass 3: copy back to struct_rows[start .. end).
  for (int32_t i = tid; i < n_rows; i += kSFBlock) {
    struct_rows[start + i] = tmp_rows[start + i];
  }
}

// Route rows down a batch of B trees on GPU and accumulate per-leaf (d_bin, Y_diff, leaf_w).
__global__ void PopulateLeafCountsBatchedKernel(
    const uint8_t* __restrict__ binned_cols,
    int32_t nrow,
    const double* __restrict__ weight,
    const int32_t* __restrict__ risk_grid_bin,
    const int32_t* __restrict__ event_grid_bin,
    const DeviceRowMult* __restrict__ rows_all,
    const int32_t* __restrict__ row_counts,
    int32_t count_stride,
    int32_t count_offset,
    const int32_t* __restrict__ tree_node_offsets,
    const int32_t* __restrict__ node_feature,
    const int32_t* __restrict__ node_split_bin,
    const uint8_t* __restrict__ node_default_left,
    const int32_t* __restrict__ node_left,
    const int32_t* __restrict__ node_right,
    const int32_t* __restrict__ node_leaf_id,
    int32_t num_times,
    double* __restrict__ out_leaf_d,
    double* __restrict__ out_leaf_Y_diff,
    double* __restrict__ out_leaf_w) {
  const int32_t b = static_cast<int32_t>(blockIdx.y);
  const int32_t n_rows = row_counts[b * count_stride + count_offset];
  const int32_t i = static_cast<int32_t>(blockIdx.x) * kSFBlock + static_cast<int32_t>(threadIdx.x);
  if (i >= n_rows) return;

  const DeviceRowMult rm = rows_all[static_cast<size_t>(b) * static_cast<size_t>(nrow) +
                                    static_cast<size_t>(i)];
  const int32_t r = rm.desc_row;
  const double w = weight[r] * static_cast<double>(rm.mult);
  if (!(w > 0.0)) return;

  const int32_t base = tree_node_offsets[b];
  int32_t node = 0;
  while (true) {
    const int32_t g = base + node;
    const int32_t f = node_feature[g];
    if (f < 0) {
      const int32_t lid = node_leaf_id[g];
      atomicAdd(&out_leaf_w[lid], w);
      const size_t lbase = static_cast<size_t>(lid) * static_cast<size_t>(num_times);
      const int32_t rbin = risk_grid_bin[r];
      const int32_t ebin = event_grid_bin[r];
      if (rbin >= 0) atomicAdd(&out_leaf_Y_diff[lbase + static_cast<size_t>(rbin)], w);
      if (ebin >= 0) atomicAdd(&out_leaf_d[lbase + static_cast<size_t>(ebin)], w);
      break;
    }
    const uint8_t bin = binned_cols[static_cast<size_t>(f) * static_cast<size_t>(nrow) +
                                    static_cast<size_t>(r)];
    const bool go_left = (bin == kSurvivalMissingBin)
        ? (node_default_left[g] != 0u)
        : (static_cast<int32_t>(bin) <= node_split_bin[g]);
    node = go_left ? node_left[g] : node_right[g];
  }
}

// Compute exact FP64 suffix sums in-place on scratch Y_diff buffer before FinalizeLeafCurvesExactKernel.
__global__ void SuffixSumLeafYKernel(int32_t num_leaves,
                                     int32_t num_times,
                                     double* __restrict__ Y_buf) {
  const int32_t l = static_cast<int32_t>(blockIdx.x) * kSFBlock + static_cast<int32_t>(threadIdx.x);
  if (l >= num_leaves) return;
  const size_t base = static_cast<size_t>(l) * static_cast<size_t>(num_times);
  double running = 0.0;
  for (int32_t m = num_times - 1; m >= 0; --m) {
    running += Y_buf[base + m];
    Y_buf[base + m] = running;
  }
}

__global__ void FinalizeLeafCurvesExactKernel(int32_t num_leaves,
                                              int32_t num_times,
                                              const double* __restrict__ primary_d,
                                              const double* __restrict__ primary_Y,
                                              const double* __restrict__ primary_w,
                                              const double* __restrict__ fallback_d,
                                              const double* __restrict__ fallback_Y,
                                              const double* __restrict__ fallback_w,
                                              const float* __restrict__ root_chf,
                                              const float* __restrict__ root_surv,
                                              double root_mortality,
                                              float* __restrict__ out_chf,
                                              float* __restrict__ out_surv,
                                              double* __restrict__ out_mortality) {
  const int32_t l = static_cast<int32_t>(blockIdx.x) * kSFBlock + static_cast<int32_t>(threadIdx.x);
  if (l >= num_leaves) return;

  const size_t base = static_cast<size_t>(l) * static_cast<size_t>(num_times);
  const double* d_src = nullptr;
  const double* y_src = nullptr;
  if (primary_w[l] > SurvivalMath::kEps) {
    d_src = primary_d + base;
    y_src = primary_Y + base;
  } else if (fallback_w != nullptr && fallback_w[l] > SurvivalMath::kEps) {
    d_src = fallback_d + base;
    y_src = fallback_Y + base;
  }

  if (d_src == nullptr) {
    for (int32_t m = 0; m < num_times; ++m) {
      out_chf[base + m] = root_chf[m];
      out_surv[base + m] = root_surv[m];
    }
    out_mortality[l] = root_mortality;
    return;
  }

  double cum_h = 0.0;
  double surv = 1.0;
  double mort = 0.0;
  for (int32_t m = 0; m < num_times; ++m) {
    const double Y = y_src[m];
    const double d = d_src[m];
    if (Y > SurvivalMath::kEps && d > 0.0) {
      double ratio = d / Y;
      if (ratio > 1.0) ratio = 1.0;
      if (ratio < 0.0) ratio = 0.0;
      cum_h += d / Y;
      surv *= (1.0 - ratio);
      if (surv < 0.0) surv = 0.0;
    }
    const float hf = static_cast<float>(cum_h);
    const float sf = static_cast<float>(surv);
    out_chf[base + m] = hf;
    out_surv[base + m] = sf;
    mort += static_cast<double>(hf);
  }
  out_mortality[l] = mort;
}

// GPU scalar mortality prediction kernel (1 thread per row).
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
  out_risk[r] = sum_risk / static_cast<double>(num_trees);
}

// GPU CHF / Survival curve prediction kernel (1 block per row: cooperatively traverses trees in chunks
// of 256, caching leaf IDs in shared memory, then cooperatively accumulates curve bins in parallel).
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

int32_t ResolveMtryCUDA(int32_t ncol, double colsample_fraction) {
  if (colsample_fraction <= 0.0) {
    const int32_t sq = static_cast<int32_t>(std::ceil(std::sqrt(static_cast<double>(ncol))));
    return std::max<int32_t>(1, std::min<int32_t>(ncol, sq));
  }
  const int32_t m = static_cast<int32_t>(
      std::ceil(colsample_fraction * static_cast<double>(ncol)));
  return std::max<int32_t>(1, std::min<int32_t>(ncol, m));
}

void SampleNodeFeaturesHost(uint32_t key_lo, uint32_t key_hi,
                            int32_t tree_id, int32_t node_id,
                            int32_t ncol, int32_t mtry,
                            int32_t* out_ptr,
                            std::vector<std::pair<uint32_t, int32_t>>* scratch) {
  if (mtry >= ncol) {
    for (int32_t f = 0; f < ncol; ++f) out_ptr[f] = f;
    return;
  }
  scratch->resize(static_cast<size_t>(ncol));
  for (int32_t f = 0; f < ncol; ++f) {
    const uint32_t h = SurvivalMath::SFPhiloxU32(
        key_lo, key_hi,
        static_cast<uint32_t>(tree_id),
        static_cast<uint32_t>(node_id),
        static_cast<uint32_t>(f),
        SurvivalMath::kDomainColSample);
    (*scratch)[static_cast<size_t>(f)] = {h, f};
  }
  std::nth_element(scratch->begin(), scratch->begin() + mtry, scratch->end());
  for (int32_t i = 0; i < mtry; ++i) {
    out_ptr[i] = (*scratch)[static_cast<size_t>(i)].second;
  }
  std::sort(out_ptr, out_ptr + mtry);
}

}  // namespace

void FitSurvivalForestCUDA(const SurvivalBinnedData& binned,
                           const SurvivalForestConfig& cfg,
                           SurvivalForestModel* model) {
  ScopedSFDeviceGuard dev_guard(cfg.gpu_device_id);
  const int32_t nrow = binned.nrow;
  const int32_t ncol = binned.ncol;
  const int32_t M = binned.num_times;
  const int32_t T = cfg.num_trees;
  const int32_t mtry = ResolveMtryCUDA(ncol, cfg.colsample_fraction);

  const uint32_t key_lo = static_cast<uint32_t>(cfg.seed & 0xFFFFFFFFULL);
  const uint32_t key_hi = static_cast<uint32_t>(cfg.seed >> 32);
  const uint64_t sub_thresh = (cfg.subsample_fraction >= 1.0)
      ? (1ULL << 32)
      : static_cast<uint64_t>(std::floor(cfg.subsample_fraction * 4294967296.0));
  const uint64_t est_thresh = static_cast<uint64_t>(std::floor(cfg.honest_fraction * 4294967296.0));
  const double min_samples_leaf = static_cast<double>(cfg.min_samples_leaf);
  const double min_events_leaf = static_cast<double>(cfg.min_events_leaf);

  // Upload shared read-only training dataset arrays once across all tree batches.
  CUDAVector<uint8_t> d_binned_cols;
  CUDAVector<int32_t> d_feat_bin_counts;
  CUDAVector<int32_t> d_time_group;
  CUDAVector<uint8_t> d_event;
  CUDAVector<double> d_weight;
  CUDAVector<int32_t> d_orig_to_desc;
  CUDAVector<int32_t> d_desc_to_orig;
  CUDAVector<int32_t> d_risk_grid_bin;
  CUDAVector<int32_t> d_event_grid_bin;
  CUDAVector<float> d_root_chf;
  CUDAVector<float> d_root_surv;

  d_binned_cols.InitFromHostVector(binned.binned_cols);
  d_feat_bin_counts.InitFromHostVector(binned.feat_bin_counts);
  d_time_group.InitFromHostVector(binned.time_group);
  d_event.InitFromHostVector(binned.event);
  d_weight.InitFromHostVector(binned.weight);
  d_orig_to_desc.InitFromHostVector(binned.orig_to_desc);
  d_desc_to_orig.InitFromHostVector(binned.desc_to_orig);
  d_risk_grid_bin.InitFromHostVector(binned.risk_grid_bin);
  d_event_grid_bin.InitFromHostVector(binned.event_grid_bin);
  d_root_chf.InitFromHostVector(binned.root_chf);
  d_root_surv.InitFromHostVector(binned.root_surv);

  // Choose batch size B keeping device working buffers modest (~128 MB max).
  const size_t bytes_per_tree_row = sizeof(int32_t) +
      static_cast<size_t>(2 + (cfg.honest != 0 ? 1 : 0)) * sizeof(DeviceRowMult) +
      static_cast<size_t>(cfg.criterion == kSurvivalCriterionLogRankScore ? sizeof(double) : 0);
  const size_t bytes_per_tree = std::max<size_t>(1, static_cast<size_t>(nrow) * bytes_per_tree_row);
  const int32_t max_batch = std::max<int32_t>(
      1, std::min<int32_t>(T, std::min<int32_t>(64, static_cast<int32_t>((128ULL << 20) / bytes_per_tree))));

  // Persistent per-batch device buffers.
  CUDAVector<int32_t> d_mult(static_cast<size_t>(max_batch) * static_cast<size_t>(nrow));
  CUDAVector<DeviceRowMult> d_struct_rows(static_cast<size_t>(max_batch) * static_cast<size_t>(nrow));
  CUDAVector<DeviceRowMult> d_tmp_rows(static_cast<size_t>(max_batch) * static_cast<size_t>(nrow));
  CUDAVector<DeviceRowMult> d_est_rows;
  if (cfg.honest != 0) {
    d_est_rows.Resize(static_cast<size_t>(max_batch) * static_cast<size_t>(nrow));
  }
  CUDAVector<double> d_row_m;
  if (cfg.criterion == kSurvivalCriterionLogRankScore) {
    d_row_m.Resize(static_cast<size_t>(max_batch) * static_cast<size_t>(nrow));
  }
  CUDAVector<int32_t> d_counts(static_cast<size_t>(max_batch) * 2);
  CUDAVector<double> d_root_we(static_cast<size_t>(max_batch) * 2);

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
    std::vector<int32_t> leaf_id;
    int32_t current_leaves = 1;
    int32_t AddLeaf() {
      const int32_t id = static_cast<int32_t>(feat.size());
      feat.push_back(-1);
      left.push_back(-1);
      right.push_back(-1);
      thresh.push_back(0.0f);
      def_left.push_back(1u);
      split_bin.push_back(-1);
      leaf_id.push_back(-1);
      return id;
    }
  };

  std::vector<std::pair<uint32_t, int32_t>> feat_scratch;

  for (int32_t tree_base = 0; tree_base < T; tree_base += max_batch) {
    const int32_t B = std::min<int32_t>(max_batch, T - tree_base);

    // 1. Batched sampling & order-preserving compaction on GPU.
    CUDASUCCESS_OR_FATAL(cudaMemset(
        d_mult.RawData(), 0, static_cast<size_t>(B) * static_cast<size_t>(nrow) * sizeof(int32_t)));
    const dim3 sample_grid(static_cast<unsigned>((nrow + kSFBlock - 1) / kSFBlock),
                           static_cast<unsigned>(B));
    if (cfg.bootstrap != 0) {
      BootstrapDrawBatchedKernel<<<sample_grid, kSFBlock>>>(
          nrow, d_orig_to_desc.RawData(), d_weight.RawData(),
          key_lo, key_hi, tree_base, d_mult.RawData());
    } else {
      SubsampleDrawBatchedKernel<<<sample_grid, kSFBlock>>>(
          nrow, d_desc_to_orig.RawData(), d_weight.RawData(),
          key_lo, key_hi, tree_base, sub_thresh, d_mult.RawData());
    }
    CompactSampledRowsKernel<<<static_cast<unsigned>(B), kSFBlock>>>(
        nrow, d_mult.RawData(), d_desc_to_orig.RawData(),
        d_weight.RawData(), d_event.RawData(),
        key_lo, key_hi, tree_base, cfg.honest, est_thresh,
        d_struct_rows.RawData(),
        (cfg.honest != 0) ? d_est_rows.RawData() : nullptr,
        d_counts.RawData(), d_root_we.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    std::vector<int32_t> h_counts(static_cast<size_t>(B) * 2);
    std::vector<double> h_root_we(static_cast<size_t>(B) * 2);
    CopyFromCUDADeviceToHost<int32_t>(h_counts.data(), d_counts.RawData(), h_counts.size(),
                                      __FILE__, __LINE__);
    CopyFromCUDADeviceToHost<double>(h_root_we.data(), d_root_we.RawData(), h_root_we.size(),
                                     __FILE__, __LINE__);

    std::vector<HostTreeBuild> batch_trees(static_cast<size_t>(B));
    std::vector<HostActiveNode> cur_level;
    cur_level.reserve(static_cast<size_t>(B));
    for (int32_t b = 0; b < B; ++b) {
      const int32_t root_id = batch_trees[static_cast<size_t>(b)].AddLeaf();
      const int64_t row_off = static_cast<int64_t>(b) * static_cast<int64_t>(nrow);
      cur_level.push_back({b, root_id, row_off, row_off + h_counts[static_cast<size_t>(2 * b)],
                           h_root_we[static_cast<size_t>(2 * b)],
                           h_root_we[static_cast<size_t>(2 * b + 1)]});
    }

    // 2. Grow all B trees level-by-level on GPU.
    for (int32_t depth = 0; depth < cfg.max_depth && !cur_level.empty(); ++depth) {
      const int32_t num_act = static_cast<int32_t>(cur_level.size());
      std::vector<int64_t> h_starts(static_cast<size_t>(num_act));
      std::vector<int64_t> h_ends(static_cast<size_t>(num_act));
      std::vector<double> h_w(static_cast<size_t>(num_act));
      std::vector<double> h_ev(static_cast<size_t>(num_act));
      std::vector<int32_t> h_sampled_feats(static_cast<size_t>(num_act) * static_cast<size_t>(mtry));

      for (int32_t a = 0; a < num_act; ++a) {
        const auto& an = cur_level[static_cast<size_t>(a)];
        h_starts[static_cast<size_t>(a)] = an.start;
        h_ends[static_cast<size_t>(a)] = an.end;
        h_w[static_cast<size_t>(a)] = an.w_total;
        h_ev[static_cast<size_t>(a)] = an.ev_total;
        SampleNodeFeaturesHost(
            key_lo, key_hi, tree_base + an.batch_idx, an.local_node_id, ncol, mtry,
            h_sampled_feats.data() + static_cast<size_t>(a) * static_cast<size_t>(mtry),
            &feat_scratch);
      }

      CUDAVector<int64_t> d_starts;
      CUDAVector<int64_t> d_ends;
      CUDAVector<double> d_node_w;
      CUDAVector<double> d_node_ev;
      CUDAVector<int32_t> d_sampled_feats;
      d_starts.InitFromHostVector(h_starts);
      d_ends.InitFromHostVector(h_ends);
      d_node_w.InitFromHostVector(h_w);
      d_node_ev.InitFromHostVector(h_ev);
      d_sampled_feats.InitFromHostVector(h_sampled_feats);

      const int64_t total_pairs = static_cast<int64_t>(num_act) * static_cast<int64_t>(mtry);
      CUDAVector<DeviceSplitCand> d_cands(static_cast<size_t>(total_pairs));
      CUDAVector<DeviceSplitCand> d_best(static_cast<size_t>(num_act));

      if (cfg.criterion == kSurvivalCriterionLogRankScore) {
        CUDAVector<double> d_node_var_m(static_cast<size_t>(num_act));
        ComputeNodeMartingaleResidualsKernel<<<static_cast<unsigned>(num_act), 1>>>(
            d_time_group.RawData(), d_event.RawData(), d_weight.RawData(),
            d_struct_rows.RawData(), d_starts.RawData(), d_ends.RawData(),
            d_node_w.RawData(), d_row_m.RawData(), d_node_var_m.RawData());
        for (int64_t off = 0; off < total_pairs; off += kMaxPairBlocksPerLaunch) {
          const int64_t chunk = std::min<int64_t>(kMaxPairBlocksPerLaunch, total_pairs - off);
          ScoreLogRankScoreKernel<<<static_cast<unsigned>(chunk), kSFBlock>>>(
              d_binned_cols.RawData(), nrow, d_event.RawData(), d_weight.RawData(),
              d_feat_bin_counts.RawData(), d_struct_rows.RawData(), d_row_m.RawData(),
              d_starts.RawData(), d_ends.RawData(), d_node_w.RawData(), d_node_ev.RawData(),
              d_node_var_m.RawData(), d_sampled_feats.RawData(), mtry, off, total_pairs,
              min_samples_leaf, min_events_leaf, d_cands.RawData());
        }
      } else {
        for (int64_t off = 0; off < total_pairs; off += kMaxPairBlocksPerLaunch) {
          const int64_t chunk = std::min<int64_t>(kMaxPairBlocksPerLaunch, total_pairs - off);
          if (binned.is_unweighted) {
            ScoreExactLogRankKernel<true><<<static_cast<unsigned>(chunk), kSFBlock>>>(
                d_binned_cols.RawData(), nrow, d_time_group.RawData(), d_event.RawData(),
                d_weight.RawData(), d_feat_bin_counts.RawData(), d_struct_rows.RawData(),
                d_starts.RawData(), d_ends.RawData(), d_node_w.RawData(), d_node_ev.RawData(),
                d_sampled_feats.RawData(), mtry, off, total_pairs, cfg.criterion,
                min_samples_leaf, min_events_leaf, d_cands.RawData());
          } else {
            ScoreExactLogRankKernel<false><<<static_cast<unsigned>(chunk), kSFBlock>>>(
                d_binned_cols.RawData(), nrow, d_time_group.RawData(), d_event.RawData(),
                d_weight.RawData(), d_feat_bin_counts.RawData(), d_struct_rows.RawData(),
                d_starts.RawData(), d_ends.RawData(), d_node_w.RawData(), d_node_ev.RawData(),
                d_sampled_feats.RawData(), mtry, off, total_pairs, cfg.criterion,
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

      // Group valid splits per tree in the batch to enforce max_leaves identically to CPU.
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
            const double sa = h_best[static_cast<size_t>(ia)].score;
            const double sb = h_best[static_cast<size_t>(ib)].score;
            const double scale = std::max<double>(1.0, std::max<double>(sa, sb));
            if (std::fabs(sa - sb) > 1e-12 * scale) return sa > sb;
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
        model->feature_importances[static_cast<size_t>(sc.feat)] += sc.score;

        h_jobs[static_cast<size_t>(j)] = {an.start, an.end, sc.feat, sc.bin, sc.def_left};
        child_ids[static_cast<size_t>(j)] = {left_id, right_id};
      }

      CUDAVector<DeviceSplitJob> d_jobs;
      d_jobs.InitFromHostVector(h_jobs);
      CUDAVector<DeviceSplitChildStats> d_child_stats(static_cast<size_t>(num_jobs));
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

    // 3. Assign dense batch-local leaf IDs and pack batch tree topology for GPU leaf population.
    std::vector<int32_t> b_tree_offsets(static_cast<size_t>(B) + 1, 0);
    int32_t b_nodes_total = 0;
    int32_t b_leaves_total = 0;
    for (int32_t b = 0; b < B; ++b) {
      b_tree_offsets[static_cast<size_t>(b)] = b_nodes_total;
      auto& tr = batch_trees[static_cast<size_t>(b)];
      const size_t nn = tr.feat.size();
      for (size_t u = 0; u < nn; ++u) {
        if (tr.feat[u] < 0) {
          tr.leaf_id[u] = b_leaves_total++;
        }
      }
      b_nodes_total += static_cast<int32_t>(nn);
    }
    b_tree_offsets[static_cast<size_t>(B)] = b_nodes_total;

    std::vector<int32_t> b_feat(static_cast<size_t>(b_nodes_total));
    std::vector<int32_t> b_split_bin(static_cast<size_t>(b_nodes_total));
    std::vector<uint8_t> b_def_left(static_cast<size_t>(b_nodes_total));
    std::vector<int32_t> b_left(static_cast<size_t>(b_nodes_total));
    std::vector<int32_t> b_right(static_cast<size_t>(b_nodes_total));
    std::vector<int32_t> b_leaf_id(static_cast<size_t>(b_nodes_total));
    for (int32_t b = 0; b < B; ++b) {
      const auto& tr = batch_trees[static_cast<size_t>(b)];
      const int32_t off = b_tree_offsets[static_cast<size_t>(b)];
      const size_t nn = tr.feat.size();
      std::memcpy(b_feat.data() + off, tr.feat.data(), nn * sizeof(int32_t));
      std::memcpy(b_split_bin.data() + off, tr.split_bin.data(), nn * sizeof(int32_t));
      std::memcpy(b_def_left.data() + off, tr.def_left.data(), nn * sizeof(uint8_t));
      std::memcpy(b_left.data() + off, tr.left.data(), nn * sizeof(int32_t));
      std::memcpy(b_right.data() + off, tr.right.data(), nn * sizeof(int32_t));
      std::memcpy(b_leaf_id.data() + off, tr.leaf_id.data(), nn * sizeof(int32_t));
    }

    CUDAVector<int32_t> d_b_offsets;
    CUDAVector<int32_t> d_b_feat;
    CUDAVector<int32_t> d_b_sbin;
    CUDAVector<uint8_t> d_b_dl;
    CUDAVector<int32_t> d_b_left;
    CUDAVector<int32_t> d_b_right;
    CUDAVector<int32_t> d_b_lid;
    d_b_offsets.InitFromHostVector(b_tree_offsets);
    d_b_feat.InitFromHostVector(b_feat);
    d_b_sbin.InitFromHostVector(b_split_bin);
    d_b_dl.InitFromHostVector(b_def_left);
    d_b_left.InitFromHostVector(b_left);
    d_b_right.InitFromHostVector(b_right);
    d_b_lid.InitFromHostVector(b_leaf_id);

    const size_t leaf_grid_sz = static_cast<size_t>(b_leaves_total) * static_cast<size_t>(M);
    CUDAVector<double> d_p_d(leaf_grid_sz);
    CUDAVector<double> d_p_Y(leaf_grid_sz);
    CUDAVector<double> d_p_w(static_cast<size_t>(b_leaves_total));
    CUDASUCCESS_OR_FATAL(cudaMemset(d_p_d.RawData(), 0, leaf_grid_sz * sizeof(double)));
    CUDASUCCESS_OR_FATAL(cudaMemset(d_p_Y.RawData(), 0, leaf_grid_sz * sizeof(double)));
    CUDASUCCESS_OR_FATAL(cudaMemset(d_p_w.RawData(), 0,
                                    static_cast<size_t>(b_leaves_total) * sizeof(double)));

    CUDAVector<double> d_fb_d;
    CUDAVector<double> d_fb_Y;
    CUDAVector<double> d_fb_w;

    const dim3 pop_grid(static_cast<unsigned>((nrow + kSFBlock - 1) / kSFBlock),
                        static_cast<unsigned>(B));
    if (cfg.honest != 0) {
      d_fb_d.Resize(leaf_grid_sz);
      d_fb_Y.Resize(leaf_grid_sz);
      d_fb_w.Resize(static_cast<size_t>(b_leaves_total));
      CUDASUCCESS_OR_FATAL(cudaMemset(d_fb_d.RawData(), 0, leaf_grid_sz * sizeof(double)));
      CUDASUCCESS_OR_FATAL(cudaMemset(d_fb_Y.RawData(), 0, leaf_grid_sz * sizeof(double)));
      CUDASUCCESS_OR_FATAL(cudaMemset(d_fb_w.RawData(), 0,
                                      static_cast<size_t>(b_leaves_total) * sizeof(double)));
      PopulateLeafCountsBatchedKernel<<<pop_grid, kSFBlock>>>(
          d_binned_cols.RawData(), nrow, d_weight.RawData(),
          d_risk_grid_bin.RawData(), d_event_grid_bin.RawData(),
          d_est_rows.RawData(), d_counts.RawData(), 2, 1,
          d_b_offsets.RawData(), d_b_feat.RawData(), d_b_sbin.RawData(),
          d_b_dl.RawData(), d_b_left.RawData(), d_b_right.RawData(), d_b_lid.RawData(),
          M, d_p_d.RawData(), d_p_Y.RawData(), d_p_w.RawData());
      PopulateLeafCountsBatchedKernel<<<pop_grid, kSFBlock>>>(
          d_binned_cols.RawData(), nrow, d_weight.RawData(),
          d_risk_grid_bin.RawData(), d_event_grid_bin.RawData(),
          d_struct_rows.RawData(), d_counts.RawData(), 2, 0,
          d_b_offsets.RawData(), d_b_feat.RawData(), d_b_sbin.RawData(),
          d_b_dl.RawData(), d_b_left.RawData(), d_b_right.RawData(), d_b_lid.RawData(),
          M, d_fb_d.RawData(), d_fb_Y.RawData(), d_fb_w.RawData());
    } else {
      PopulateLeafCountsBatchedKernel<<<pop_grid, kSFBlock>>>(
          d_binned_cols.RawData(), nrow, d_weight.RawData(),
          d_risk_grid_bin.RawData(), d_event_grid_bin.RawData(),
          d_struct_rows.RawData(), d_counts.RawData(), 2, 0,
          d_b_offsets.RawData(), d_b_feat.RawData(), d_b_sbin.RawData(),
          d_b_dl.RawData(), d_b_left.RawData(), d_b_right.RawData(), d_b_lid.RawData(),
          M, d_p_d.RawData(), d_p_Y.RawData(), d_p_w.RawData());
    }

    const unsigned leaf_blocks = static_cast<unsigned>((b_leaves_total + kSFBlock - 1) / kSFBlock);
    SuffixSumLeafYKernel<<<leaf_blocks, kSFBlock>>>(b_leaves_total, M, d_p_Y.RawData());
    if (cfg.honest != 0) {
      SuffixSumLeafYKernel<<<leaf_blocks, kSFBlock>>>(b_leaves_total, M, d_fb_Y.RawData());
    }

    CUDAVector<float> d_leaf_chf(leaf_grid_sz);
    CUDAVector<float> d_leaf_surv(leaf_grid_sz);
    CUDAVector<double> d_leaf_mort(static_cast<size_t>(b_leaves_total));
    FinalizeLeafCurvesExactKernel<<<leaf_blocks, kSFBlock>>>(
        b_leaves_total, M,
        d_p_d.RawData(), d_p_Y.RawData(), d_p_w.RawData(),
        (cfg.honest != 0) ? d_fb_d.RawData() : nullptr,
        (cfg.honest != 0) ? d_fb_Y.RawData() : nullptr,
        (cfg.honest != 0) ? d_fb_w.RawData() : nullptr,
        d_root_chf.RawData(), d_root_surv.RawData(), binned.root_mortality,
        d_leaf_chf.RawData(), d_leaf_surv.RawData(), d_leaf_mort.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    std::vector<float> h_leaf_chf(leaf_grid_sz);
    std::vector<float> h_leaf_surv(leaf_grid_sz);
    std::vector<double> h_leaf_mort(static_cast<size_t>(b_leaves_total));
    CopyFromCUDADeviceToHost<float>(h_leaf_chf.data(), d_leaf_chf.RawData(), leaf_grid_sz,
                                    __FILE__, __LINE__);
    CopyFromCUDADeviceToHost<float>(h_leaf_surv.data(), d_leaf_surv.RawData(), leaf_grid_sz,
                                    __FILE__, __LINE__);
    CopyFromCUDADeviceToHost<double>(h_leaf_mort.data(), d_leaf_mort.RawData(),
                                     static_cast<size_t>(b_leaves_total), __FILE__, __LINE__);

    // Append batch trees and leaf curves into model.
    const int32_t global_leaf_off = model->num_leaves_total;
    for (int32_t b = 0; b < B; ++b) {
      const auto& tr = batch_trees[static_cast<size_t>(b)];
      const size_t nn = tr.feat.size();
      model->node_feature.insert(model->node_feature.end(), tr.feat.begin(), tr.feat.end());
      model->node_left.insert(model->node_left.end(), tr.left.begin(), tr.left.end());
      model->node_right.insert(model->node_right.end(), tr.right.begin(), tr.right.end());
      model->node_threshold.insert(model->node_threshold.end(), tr.thresh.begin(), tr.thresh.end());
      model->node_default_left.insert(model->node_default_left.end(),
                                      tr.def_left.begin(), tr.def_left.end());
      for (size_t u = 0; u < nn; ++u) {
        model->node_leaf_id.push_back(
            (tr.leaf_id[u] >= 0) ? (global_leaf_off + tr.leaf_id[u]) : -1);
      }
      model->tree_node_offsets.push_back(static_cast<int32_t>(model->node_feature.size()));
    }
    model->leaf_mortality.insert(model->leaf_mortality.end(),
                                 h_leaf_mort.begin(), h_leaf_mort.end());
    model->leaf_chf.insert(model->leaf_chf.end(), h_leaf_chf.begin(), h_leaf_chf.end());
    model->leaf_surv.insert(model->leaf_surv.end(), h_leaf_surv.begin(), h_leaf_surv.end());
    model->num_leaves_total += b_leaves_total;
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

  // Chunk large prediction matrices so VRAM stays bounded.
  const int64_t max_chunk = std::max<int64_t>(
      1, std::min<int64_t>(nrow, (64LL << 20) / std::max<int64_t>(1, static_cast<int64_t>(ncol) * sizeof(float))));
  CUDAVector<float> d_x(static_cast<size_t>(max_chunk) * static_cast<size_t>(ncol));
  CUDAVector<double> d_out(static_cast<size_t>(max_chunk));

  for (int64_t off = 0; off < nrow; off += max_chunk) {
    const int64_t chunk = std::min<int64_t>(max_chunk, nrow - off);
    CopyFromHostToCUDADevice<float>(
        d_x.RawData(), data_row_major + static_cast<size_t>(off) * static_cast<size_t>(ncol),
        static_cast<size_t>(chunk) * static_cast<size_t>(ncol), __FILE__, __LINE__);
    const unsigned blocks = static_cast<unsigned>((chunk + kSFBlock - 1) / kSFBlock);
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
