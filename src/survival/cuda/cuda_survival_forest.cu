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

// Exact Mantel-Haenszel Log-Rank and Gehan-Breslow split scorer across (active_node, feature_slot) pairs.
// Uses atomicExch for race-free NaN detection, int64 loop variables to prevent overflow,
// and exact int32 registers for unweighted data.
template <bool kUnweighted>
__global__ void ScoreExactLogRankKernel(
    const uint8_t* __restrict__ binned_cols,
    int32_t nrow,
    const int32_t* __restrict__ time_group,
    const uint8_t* __restrict__ event,
    const double* __restrict__ weight,
    const int32_t* __restrict__ feat_bin_counts,
    const SurvivalRowMult* __restrict__ struct_rows,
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
  const int64_t n_rows = end - start;
  const int32_t nbins = feat_bin_counts[feat];
  const double node_w_total = node_w_totals[a];
  const double node_ev_total = node_ev_totals[a];

  if (nbins < 2 || n_rows < 2 ||
      !SurvivalMath::MeetsMinBound(node_w_total, 2.0 * min_samples_leaf) ||
      !SurvivalMath::MeetsMinBound(node_ev_total, 2.0 * min_events_leaf)) {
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

  for (int64_t i = tid; i < n_rows; i += kSFBlock) {
    const int32_t r = struct_rows[start + i].desc_row;
    if (col[r] == kSurvivalMissingBin) {
      atomicExch(&s_has_nan, 1);
      break;
    }
  }
  __syncthreads();
  const bool has_nan = (s_has_nan != 0);

  double Y_total = 0.0;
  int32_t n_total = 0;
  double d_cur = 0.0;
  double Y_nan = 0.0;
  double d_nan_cur = 0.0;
  double ev_nan_tot = 0.0;
  int32_t cur_tg = -1;

  int32_t Y_L_i = 0;
  int32_t d_L_i = 0;
  int32_t ev_L_i = 0;
  double Y_L_d = 0.0;
  double d_L_d = 0.0;
  double ev_L_d = 0.0;

  double U_dr = 0.0, V_dr = 0.0, S_dr = 0.0;
  double U_dl = 0.0, V_dl = 0.0, S_dl = 0.0;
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
        const double exp_d = p * d_cur;
        U_dr += tw * (d_lf - exp_d);
        S_dr += tw * (d_lf + exp_d);
        V_dr += tw2 * p * (1.0 - p) * fpc * d_cur;
        if (has_nan) {
          const double p_l = (y_lf + Y_nan) * inv_Y;
          const double d_l = d_lf + d_nan_cur;
          const double exp_dl = p_l * d_cur;
          U_dl += tw * (d_l - exp_dl);
          S_dl += tw * (d_l + exp_dl);
          V_dl += tw2 * p_l * (1.0 - p_l) * fpc * d_cur;
        }
      }
      d_cur = 0.0;
      d_nan_cur = 0.0;
      d_L_i = 0;
      d_L_d = 0.0;
    }
  };

  for (int64_t tile = 0; tile < n_rows; tile += kSFBlock) {
    const int32_t tile_len = static_cast<int32_t>(
        min(static_cast<int64_t>(kSFBlock), n_rows - tile));
    if (tid < tile_len) {
      const SurvivalRowMult rm = struct_rows[start + tile + tid];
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

  double best_sc = -1.0;
  int32_t best_bin = -1;
  uint8_t best_dl = 1u;
  if (active_bin) {
    const double pref_w = kUnweighted ? static_cast<double>(Y_L_i) : Y_L_d;
    const double pref_ev = kUnweighted ? static_cast<double>(ev_L_i) : ev_L_d;
    {
      const double sc = SurvivalMath::FinalizeLogRankScore(
          U_dr, V_dr, S_dr, pref_w, node_w_total - pref_w, pref_ev, node_ev_total - pref_ev,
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
          U_dl, V_dl, S_dl, w_l, node_w_total - w_l, e_l, node_ev_total - e_l,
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

// Compute explicitly centered Martingale residuals m_i, unbiased finite-sample variance S^2_m,
// and sum_i w_i |m_i| on GPU (bit-identical addition order to CPU).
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
  if (threadIdx.x != 0) return;

  const int64_t start = node_starts[a];
  const int64_t end = node_ends[a];
  const int64_t n_rows = end - start;
  const double node_w_total = node_w_totals[a];
  if (n_rows < 2 || !(node_w_total > SurvivalMath::kEps)) {
    out_node_var_m[a] = 0.0;
    out_node_abs_scale[a] = 0.0;
    return;
  }

  double Y_running = 0.0;
  int64_t n_total_mult = 0;
  int64_t i = 0;
  while (i < n_rows) {
    const int32_t tg = time_group[struct_rows[start + i].desc_row];
    int64_t g_end = i;
    double d_k = 0.0;
    while (g_end < n_rows && time_group[struct_rows[start + g_end].desc_row] == tg) {
      const SurvivalRowMult rm = struct_rows[start + g_end];
      const double w = weight[rm.desc_row] * static_cast<double>(rm.mult);
      Y_running += w;
      n_total_mult += static_cast<int64_t>(rm.mult);
      if (event[rm.desc_row] != 0u) d_k += w;
      out_row_m[start + g_end] = 0.0;
      ++g_end;
    }
    if (d_k > 0.0 && Y_running > SurvivalMath::kEps) {
      out_row_m[start + g_end - 1] = d_k / Y_running;
    }
    i = g_end;
  }
  if (n_total_mult < 2) {
    out_node_var_m[a] = 0.0;
    out_node_abs_scale[a] = 0.0;
    return;
  }

  double cum_H = 0.0;
  double sum_wm = 0.0;
  int64_t pos = n_rows - 1;
  while (pos >= 0) {
    const int32_t tg = time_group[struct_rows[start + pos].desc_row];
    cum_H += out_row_m[start + pos];
    int64_t g_start = pos;
    while (g_start > 0 && time_group[struct_rows[start + g_start - 1].desc_row] == tg) {
      --g_start;
    }
    for (int64_t p = g_start; p <= pos; ++p) {
      const SurvivalRowMult rm = struct_rows[start + p];
      const double ev = (event[rm.desc_row] != 0u) ? 1.0 : 0.0;
      const double m = ev - cum_H;
      out_row_m[start + p] = m;
      const double w = weight[rm.desc_row] * static_cast<double>(rm.mult);
      sum_wm += w * m;
    }
    pos = g_start - 1;
  }
  const double m_bar = sum_wm / node_w_total;

  double sum_wm2 = 0.0;
  double abs_scale = 0.0;
  for (int64_t p = 0; p < n_rows; ++p) {
    const double mc = out_row_m[start + p] - m_bar;
    out_row_m[start + p] = mc;
    const SurvivalRowMult rm = struct_rows[start + p];
    const double w = weight[rm.desc_row] * static_cast<double>(rm.mult);
    sum_wm2 += w * mc * mc;
    abs_scale += w * fabs(mc);
  }
  const double denom = node_w_total * (1.0 - 1.0 / static_cast<double>(n_total_mult));
  out_node_var_m[a] = (denom > SurvivalMath::kEps) ? (sum_wm2 / denom) : 0.0;
  out_node_abs_scale[a] = abs_scale;
}

// 100% deterministic, atomic-free, race-free 256-bin histogram scorer for logrank_score.
// Thread tid owns bin tid (0..254 finite, 255 = NaN) and accumulates rows in strictly ascending
// order — bit-for-bit identical addition order to CPU ScoreFeatureLogRankScoreCPU.
__global__ void ScoreLogRankScoreKernel(
    const uint8_t* __restrict__ binned_cols,
    int32_t nrow,
    const uint8_t* __restrict__ event,
    const double* __restrict__ weight,
    const int32_t* __restrict__ feat_bin_counts,
    const SurvivalRowMult* __restrict__ struct_rows,
    const double* __restrict__ row_m,
    const int64_t* __restrict__ node_starts,
    const int64_t* __restrict__ node_ends,
    const double* __restrict__ node_w_totals,
    const double* __restrict__ node_ev_totals,
    const double* __restrict__ node_var_m,
    const double* __restrict__ node_abs_scale,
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
  const int64_t n_rows = end - start;
  const int32_t nbins = feat_bin_counts[feat];
  const double node_w_total = node_w_totals[a];
  const double node_ev_total = node_ev_totals[a];
  const double parent_var_m = node_var_m[a];
  const double m_abs_scale = node_abs_scale[a];

  if (nbins < 2 || n_rows < 2 || !(parent_var_m > SurvivalMath::kEps) ||
      !SurvivalMath::MeetsMinBound(node_w_total, 2.0 * min_samples_leaf) ||
      !SurvivalMath::MeetsMinBound(node_ev_total, 2.0 * min_events_leaf)) {
    if (tid == 0) out_cands[pair_idx] = {-1.0, -1, -1, 1u};
    return;
  }

  __shared__ uint8_t s_tbin[kSFBlock];
  __shared__ double s_tw[kSFBlock];
  __shared__ double s_tev[kSFBlock];
  __shared__ double s_twm[kSFBlock];

  __shared__ double s_w[256];
  __shared__ double s_ev[256];
  __shared__ double s_wm[256];
  __shared__ int32_t s_cnt[256];

  double my_w = 0.0;
  double my_ev = 0.0;
  double my_wm = 0.0;
  int32_t my_cnt = 0;

  const uint8_t* col = binned_cols + static_cast<size_t>(feat) * static_cast<size_t>(nrow);
  const bool need_bin = (tid < nbins || tid == kSurvivalMissingBin);

  for (int64_t tile = 0; tile < n_rows; tile += kSFBlock) {
    const int32_t tile_len = static_cast<int32_t>(
        min(static_cast<int64_t>(kSFBlock), n_rows - tile));
    if (tid < tile_len) {
      const SurvivalRowMult rm = struct_rows[start + tile + tid];
      const double w = weight[rm.desc_row] * static_cast<double>(rm.mult);
      s_tbin[tid] = col[rm.desc_row];
      s_tw[tid] = w;
      s_tev[tid] = (event[rm.desc_row] != 0u) ? w : 0.0;
      s_twm[tid] = w * row_m[start + tile + tid];
    }
    __syncthreads();

    if (need_bin) {
      for (int32_t j = 0; j < tile_len; ++j) {
        if (static_cast<int32_t>(s_tbin[j]) == tid) {
          my_w += s_tw[j];
          my_ev += s_tev[j];
          my_wm += s_twm[j];
          ++my_cnt;
        }
      }
    }
    __syncthreads();
  }

  s_w[tid] = my_w;
  s_ev[tid] = my_ev;
  s_wm[tid] = my_wm;
  s_cnt[tid] = my_cnt;
  __syncthreads();

  if (tid == 0) {
    const bool has_nan = (s_cnt[kSurvivalMissingBin] > 0);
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
            pref_wm, m_abs_scale, pref_w, node_w_total - pref_w, node_w_total, parent_var_m,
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
            wm_l, m_abs_scale, w_l, node_w_total - w_l, node_w_total, parent_var_m,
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

  int64_t left_base = start;
  int64_t right_base = start + static_cast<int64_t>(total_left);
  for (int64_t tile = 0; tile < n_rows; tile += kSFBlock) {
    const int32_t tile_len = static_cast<int32_t>(
        min(static_cast<int64_t>(kSFBlock), n_rows - tile));
    SurvivalRowMult rm = {0, 0};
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
  out_risk[r] = sum_risk / static_cast<double>(num_trees);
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
                           int32_t num_threads,
                           SurvivalForestModel* model,
                           std::vector<int32_t>* out_tree_attempts) {
  ScopedSFDeviceGuard dev_guard(cfg.gpu_device_id);
  const int32_t nrow = binned.nrow;
  const int32_t ncol = binned.ncol;
  const int32_t T = cfg.num_trees;
  const int32_t mtry = ResolveMtryCUDA(ncol, cfg.colsample_fraction);

  const uint32_t key_lo = static_cast<uint32_t>(cfg.seed & 0xFFFFFFFFULL);
  const uint32_t key_hi = static_cast<uint32_t>(cfg.seed >> 32);
  const double min_samples_leaf = static_cast<double>(cfg.min_samples_leaf);
  const double min_events_leaf = static_cast<double>(cfg.min_events_leaf);

  out_tree_attempts->assign(static_cast<size_t>(T), 0);

  // Upload shared read-only training dataset arrays once across all tree batches.
  CUDAVector<uint8_t> d_binned_cols;
  CUDAVector<int32_t> d_feat_bin_counts;
  CUDAVector<int32_t> d_time_group;
  CUDAVector<uint8_t> d_event;
  CUDAVector<double> d_weight;

  d_binned_cols.InitFromHostVector(binned.binned_cols);
  d_feat_bin_counts.InitFromHostVector(binned.feat_bin_counts);
  d_time_group.InitFromHostVector(binned.time_group);
  d_event.InitFromHostVector(binned.event);
  d_weight.InitFromHostVector(binned.weight);

  // Account for row buffers AND candidate/feature buffers in the 128 MiB batch budget.
  const size_t row_bytes_per_tree =
      static_cast<size_t>(nrow) *
      (2 * sizeof(SurvivalRowMult) +
       static_cast<size_t>(cfg.criterion == kSurvivalCriterionLogRankScore ? sizeof(double) : 0));
  const size_t cand_bytes_per_tree =
      static_cast<size_t>(cfg.max_leaves) * static_cast<size_t>(mtry) *
      (sizeof(DeviceSplitCand) + sizeof(int32_t));
  const size_t bytes_per_tree = std::max<size_t>(1, row_bytes_per_tree + cand_bytes_per_tree);
  const int32_t max_batch = std::max<int32_t>(
      1, std::min<int32_t>(T, std::min<int32_t>(64, static_cast<int32_t>((128ULL << 20) / bytes_per_tree))));

  CUDAVector<SurvivalRowMult> d_struct_rows(static_cast<size_t>(max_batch) * static_cast<size_t>(nrow));
  CUDAVector<SurvivalRowMult> d_tmp_rows(static_cast<size_t>(max_batch) * static_cast<size_t>(nrow));
  CUDAVector<double> d_row_m;
  if (cfg.criterion == kSurvivalCriterionLogRankScore) {
    d_row_m.Resize(static_cast<size_t>(max_batch) * static_cast<size_t>(nrow));
  }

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

  for (int32_t tree_base = 0; tree_base < T; tree_base += max_batch) {
    const int32_t B = std::min<int32_t>(max_batch, T - tree_base);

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
        CUDAVector<double> d_node_abs_scale(static_cast<size_t>(num_act));
        ComputeNodeMartingaleResidualsKernel<<<static_cast<unsigned>(num_act), 1>>>(
            d_time_group.RawData(), d_event.RawData(), d_weight.RawData(),
            d_struct_rows.RawData(), d_starts.RawData(), d_ends.RawData(),
            d_node_w.RawData(), d_row_m.RawData(),
            d_node_var_m.RawData(), d_node_abs_scale.RawData());
        for (int64_t off = 0; off < total_pairs; off += kMaxPairBlocksPerLaunch) {
          const int64_t chunk = std::min<int64_t>(kMaxPairBlocksPerLaunch, total_pairs - off);
          ScoreLogRankScoreKernel<<<static_cast<unsigned>(chunk), kSFBlock>>>(
              d_binned_cols.RawData(), nrow, d_event.RawData(), d_weight.RawData(),
              d_feat_bin_counts.RawData(), d_struct_rows.RawData(), d_row_m.RawData(),
              d_starts.RawData(), d_ends.RawData(), d_node_w.RawData(), d_node_ev.RawData(),
              d_node_var_m.RawData(), d_node_abs_scale.RawData(),
              d_sampled_feats.RawData(), mtry, off, total_pairs,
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
