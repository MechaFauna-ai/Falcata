/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/cuda/vector_cudahost.h>
#include <Falcata/fit_many.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "../fit_many_math.hpp"

namespace Falcata {

namespace {

inline uint8_t LookupBinHost(double val, const double* bounds, int32_t n_bounds) {
  if (!std::isfinite(val)) return kFitManyMissingBin;
  if (n_bounds <= 0) return 0u;
  int32_t lo = 0;
  int32_t hi = n_bounds;
  while (lo < hi) {
    const int32_t mid = lo + ((hi - lo) >> 1);
    if (val <= bounds[mid]) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  return static_cast<uint8_t>(lo);
}

// Per-slot metadata uploaded to GPU when a model enters a slot.
struct SlotMetaDev {
  int32_t model_idx;
  int32_t task;
  uint32_t seed;
  uint32_t perm_seed;
  int32_t mask_start;
  int32_t n_avail;
  int32_t mtry;
  int32_t exclude_feat;
  int32_t tree_id;
  int32_t done;
  int32_t active_this_round;
  double base_score;
  double oob_imp_sum;
};

__device__ __forceinline__ double ComputeFixedPointScale(double max_abs, int32_t n_rows) {
  const double bound = max_abs * static_cast<double>(n_rows > 0 ? n_rows : 1);
  if (!(bound > 1e-30)) {
    return 1.0;
  }
  int exp2_val = 0;
  frexp(bound, &exp2_val);
  int shift = 58 - exp2_val;
  if (shift > 500) shift = 500;
  if (shift < -500) shift = -500;
  return ldexp(1.0, shift);
}

__global__ void FitManyInitTreeAndGradsKernel(
    const SlotMetaDev* slots,
    const float* d_slot_y,
    const float* d_slot_w,
    int32_t has_weights,
    int32_t n_rows,
    int32_t feistel_bits,
    int32_t learner_type,
    double subsample,
    int32_t bootstrap,
    int32_t heap_size,
    const double* d_pred,
    double* d_grad,
    double* d_hess,
    uint8_t* d_inbag,
    int32_t* d_node_id,
    double* d_node_g,
    double* d_node_h,
    int32_t* d_node_cnt,
    int32_t* d_node_feat,
    double* d_node_val,
    double* d_slot_scale_g,
    double* d_slot_scale_h) {
  const int32_t s = static_cast<int32_t>(blockIdx.x);
  const SlotMetaDev meta = slots[s];
  if (meta.done != 0) return;

  const size_t h_off = static_cast<size_t>(s) * static_cast<size_t>(heap_size);
  for (int32_t nid = static_cast<int32_t>(threadIdx.x); nid < heap_size; nid += static_cast<int32_t>(blockDim.x)) {
    d_node_g[h_off + nid] = 0.0;
    d_node_h[h_off + nid] = 0.0;
    d_node_cnt[h_off + nid] = 0;
    d_node_feat[h_off + nid] = -1;
    d_node_val[h_off + nid] = 0.0;
  }

  const size_t r_off = static_cast<size_t>(s) * static_cast<size_t>(n_rows);
  const float* y_s = d_slot_y + r_off;
  const float* w_s = (has_weights != 0) ? (d_slot_w + r_off) : nullptr;
  const double* pred_s = d_pred + r_off;
  double* grad_s = d_grad + r_off;
  double* hess_s = d_hess + r_off;
  uint8_t* inbag_s = d_inbag + r_off;
  int32_t* nid_s = d_node_id + r_off;

  const bool is_gbdt = (learner_type == kFitManyLearnerGBDT);
  double t_g = 0.0;
  double t_h = 0.0;
  double t_max_g = 0.0;
  double t_max_h = 0.0;
  int32_t t_cnt = 0;

  for (int32_t r = static_cast<int32_t>(threadIdx.x); r < n_rows; r += static_cast<int32_t>(blockDim.x)) {
    const double bw = (w_s != nullptr) ? static_cast<double>(w_s[r]) : 1.0;
    const float yf = y_s[r];
    const bool valid_row = (bw > 0.0) && isfinite(yf);
    const uint8_t mult = valid_row
                             ? FMSampleRowMult(r, n_rows, feistel_bits, subsample, bootstrap, meta.seed, meta.tree_id)
                             : 0u;
    inbag_s[r] = mult;
    nid_s[r] = 0;
    if (mult > 0u) {
      const double w_eff = bw * static_cast<double>(mult);
      const double yv = static_cast<double>(yf);
      double g = 0.0;
      double h = 0.0;
      if (is_gbdt) {
        if (meta.task == kFitManyTaskBinary) {
          const double p = FMSigmoid(pred_s[r]);
          g = (p - yv) * w_eff;
          const double hh = p * (1.0 - p);
          h = (hh > 1e-12 ? hh : 1e-12) * w_eff;
        } else {
          g = (pred_s[r] - yv) * w_eff;
          h = w_eff;
        }
      } else {
        g = -yv * w_eff;
        h = w_eff;
      }
      grad_s[r] = g;
      hess_s[r] = h;
      t_g += g;
      t_h += h;
      const double ag = fabs(g);
      const double ah = fabs(h);
      if (ag > t_max_g) t_max_g = ag;
      if (ah > t_max_h) t_max_h = ah;
      t_cnt += static_cast<int32_t>(mult);
    } else {
      grad_s[r] = 0.0;
      hess_s[r] = 0.0;
    }
  }

  __shared__ double s_g[256];
  __shared__ double s_h[256];
  __shared__ double s_mg[256];
  __shared__ double s_mh[256];
  __shared__ int32_t s_c[256];
  s_g[threadIdx.x] = t_g;
  s_h[threadIdx.x] = t_h;
  s_mg[threadIdx.x] = t_max_g;
  s_mh[threadIdx.x] = t_max_h;
  s_c[threadIdx.x] = t_cnt;
  __syncthreads();
  for (uint32_t stride = blockDim.x >> 1; stride > 0u; stride >>= 1) {
    if (threadIdx.x < stride) {
      s_g[threadIdx.x] += s_g[threadIdx.x + stride];
      s_h[threadIdx.x] += s_h[threadIdx.x + stride];
      if (s_mg[threadIdx.x + stride] > s_mg[threadIdx.x]) s_mg[threadIdx.x] = s_mg[threadIdx.x + stride];
      if (s_mh[threadIdx.x + stride] > s_mh[threadIdx.x]) s_mh[threadIdx.x] = s_mh[threadIdx.x + stride];
      s_c[threadIdx.x] += s_c[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    d_node_g[h_off] = s_g[0];
    d_node_h[h_off] = s_h[0];
    d_node_cnt[h_off] = s_c[0];
    d_slot_scale_g[s] = ComputeFixedPointScale(s_mg[0], n_rows);
    d_slot_scale_h[s] = ComputeFixedPointScale(s_mh[0], n_rows);
  }
}

// One block per (local_n, slot s): exact Efraimidis-Spirakis top-mtry weighted feature selection matching CPU.
__global__ void FitManySelectWeightedFeatsKernel(
    const SlotMetaDev* slots,
    const int32_t* d_mask_indices,
    int32_t use_csr_mask,
    const double* d_feature_weights,
    int32_t n_feat_out,
    int32_t lvl_start,
    int32_t n_lvl_nodes,
    int32_t max_mtry,
    int32_t heap_size,
    int32_t min_child_samples,
    const double* d_node_h,
    const int32_t* d_node_cnt,
    int32_t* d_sampled_feats) {
  const int32_t local_n = static_cast<int32_t>(blockIdx.x);
  const int32_t s = static_cast<int32_t>(blockIdx.y);
  const int32_t base_out = (s * n_lvl_nodes + local_n) * max_mtry;
  const SlotMetaDev meta = slots[s];
  const int32_t nid = lvl_start + local_n;
  const size_t h_off = static_cast<size_t>(s) * static_cast<size_t>(heap_size) + static_cast<size_t>(nid);

  if (meta.done != 0 || d_node_cnt[h_off] < 2 * min_child_samples || !(d_node_h[h_off] > 1e-12)) {
    for (int32_t k = static_cast<int32_t>(threadIdx.x); k < max_mtry; k += static_cast<int32_t>(blockDim.x)) {
      d_sampled_feats[base_out + k] = -1;
    }
    return;
  }

  __shared__ double s_min_k[256];
  __shared__ int32_t s_min_f[256];
  __shared__ double s_prev_k;
  __shared__ int32_t s_prev_f;
  if (threadIdx.x == 0) {
    s_prev_k = -1.0;
    s_prev_f = -1;
  }
  __syncthreads();

  for (int32_t k = 0; k < max_mtry; ++k) {
    if (k >= meta.mtry) {
      if (threadIdx.x == 0) d_sampled_feats[base_out + k] = -1;
      continue;
    }
    const double prev_k = s_prev_k;
    const int32_t prev_f = s_prev_f;
    double best_k = 1e300;
    int32_t best_f = -1;
    for (int32_t ai = static_cast<int32_t>(threadIdx.x); ai < meta.n_avail; ai += static_cast<int32_t>(blockDim.x)) {
      const int32_t feat_idx = (use_csr_mask != 0)
                                   ? d_mask_indices[meta.mask_start + ai]
                                   : ((meta.exclude_feat >= 0 && ai >= meta.exclude_feat) ? (ai + 1) : ai);
      const double w = (feat_idx >= 0 && feat_idx < n_feat_out) ? d_feature_weights[feat_idx] : 0.0;
      if (!(w > 0.0)) continue;
      const double key = FMWeightedFeatKey(feat_idx, w, meta.seed, meta.tree_id, nid);
      if (prev_f >= 0 && (key < prev_k || (key == prev_k && feat_idx <= prev_f))) continue;
      if (key < best_k || (key == best_k && (best_f < 0 || feat_idx < best_f))) {
        best_k = key;
        best_f = feat_idx;
      }
    }
    s_min_k[threadIdx.x] = best_k;
    s_min_f[threadIdx.x] = best_f;
    __syncthreads();
    for (uint32_t stride = blockDim.x >> 1; stride > 0u; stride >>= 1) {
      if (threadIdx.x < stride) {
        const double ok = s_min_k[threadIdx.x + stride];
        const int32_t of = s_min_f[threadIdx.x + stride];
        const double ck_v = s_min_k[threadIdx.x];
        const int32_t cf_v = s_min_f[threadIdx.x];
        if (of >= 0 && (cf_v < 0 || ok < ck_v || (ok == ck_v && of < cf_v))) {
          s_min_k[threadIdx.x] = ok;
          s_min_f[threadIdx.x] = of;
        }
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      d_sampled_feats[base_out + k] = s_min_f[0];
      if (s_min_f[0] >= 0) {
        s_prev_k = s_min_k[0];
        s_prev_f = s_min_f[0];
      } else {
        s_prev_k = 1e300;
        s_prev_f = 2147483647;
      }
    }
    __syncthreads();
  }
}

// One block per (slot s, level-relative node local_n, candidate feature ck).
__global__ void FitManyBuildHistAndSplitKernel(
    const SlotMetaDev* slots,
    const uint8_t* d_bins,
    const int32_t* d_num_bins,
    const int32_t* d_mask_indices,
    int32_t use_csr_mask,
    const int32_t* d_sampled_feats,
    int32_t n_rows,
    int32_t n_features,
    int32_t feistel_bits,
    int32_t lvl_start,
    int32_t n_lvl_nodes,
    int32_t max_mtry,
    int32_t heap_size,
    int32_t min_child_samples,
    double reg_lambda,
    double min_split_gain,
    int32_t learner_type,
    const double* d_grad,
    const double* d_hess,
    const double* d_slot_scale_g,
    const double* d_slot_scale_h,
    const uint8_t* d_inbag,
    const int32_t* d_node_id,
    const double* d_node_g,
    const double* d_node_h,
    const int32_t* d_node_cnt,
    FMCandSplit* d_cand_splits) {
  const int32_t ck = static_cast<int32_t>(blockIdx.x);
  const int32_t local_n = static_cast<int32_t>(blockIdx.y);
  const int32_t s = static_cast<int32_t>(blockIdx.z);
  const int32_t out_idx = (s * n_lvl_nodes + local_n) * max_mtry + ck;

  const SlotMetaDev meta = slots[s];
  if (meta.done != 0 || ck >= meta.mtry) {
    if (threadIdx.x == 0) {
      d_cand_splits[out_idx].gain = -1.0;
      d_cand_splits[out_idx].feat_out = -1;
    }
    return;
  }

  const int32_t nid = lvl_start + local_n;
  const size_t h_off = static_cast<size_t>(s) * static_cast<size_t>(heap_size) + static_cast<size_t>(nid);
  const int32_t parent_cnt = d_node_cnt[h_off];
  const double parent_h = d_node_h[h_off];
  if (parent_cnt < 2 * min_child_samples || !(parent_h > 1e-12)) {
    if (threadIdx.x == 0) {
      d_cand_splits[out_idx].gain = -1.0;
      d_cand_splits[out_idx].feat_out = -1;
    }
    return;
  }

  int32_t feat_out = 0;
  if (d_sampled_feats != nullptr) {
    feat_out = d_sampled_feats[out_idx];
    if (feat_out < 0) {
      if (threadIdx.x == 0) {
        d_cand_splits[out_idx].gain = -1.0;
        d_cand_splits[out_idx].feat_out = -1;
      }
      return;
    }
  } else {
    const int32_t slot_idx = FMSampleNodeFeatureSlot(ck, meta.n_avail, meta.mtry, meta.seed, meta.tree_id, nid);
    if (use_csr_mask != 0) {
      feat_out = d_mask_indices[meta.mask_start + slot_idx];
    } else {
      feat_out = (meta.exclude_feat >= 0 && slot_idx >= meta.exclude_feat) ? (slot_idx + 1) : slot_idx;
    }
  }
  const bool is_perm = (feat_out >= n_features);
  const int32_t real_f = is_perm ? (feat_out - n_features) : feat_out;
  const int32_t nbins = d_num_bins[real_f];
  if (nbins <= 1) {
    if (threadIdx.x == 0) {
      d_cand_splits[out_idx].gain = -1.0;
      d_cand_splits[out_idx].feat_out = -1;
    }
    return;
  }

  // Fixed-point int64 atomic accumulation in SMEM guarantees exact associativity & commutativity
  // across batch sizes, warp schedules, and GPU architectures (zero tie-break drift) and uses
  // native 64-bit integer SMEM atomics instead of CAS-emulated FP64 atomics.
  using fm_ull_t = unsigned long long;  // NOLINT(runtime/int)
  __shared__ union {
    fm_ull_t u[256];
    double d[256];
  } s_g, s_h;
  __shared__ uint32_t s_cnt[256];
  // Bin 255 holds missing rows in the exact same 256-slot shared histogram!
  s_g.u[threadIdx.x] = 0ULL;
  s_h.u[threadIdx.x] = 0ULL;
  s_cnt[threadIdx.x] = 0u;
  __syncthreads();

  const double scale_g = d_slot_scale_g[s];
  const double scale_h = d_slot_scale_h[s];
  const size_t r_off = static_cast<size_t>(s) * static_cast<size_t>(n_rows);
  const double* grad_s = d_grad + r_off;
  const double* hess_s = d_hess + r_off;
  const uint8_t* inbag_s = d_inbag + r_off;
  const int32_t* nid_s = d_node_id + r_off;
  const uint8_t* col_bins = d_bins + static_cast<size_t>(real_f) * static_cast<size_t>(n_rows);

  for (int32_t r = static_cast<int32_t>(threadIdx.x); r < n_rows; r += static_cast<int32_t>(blockDim.x)) {
    const uint8_t m = inbag_s[r];
    if (m == 0u || nid_s[r] != nid) continue;
    const int32_t src_r = is_perm ? FMFeistelPermute(r, n_rows, feistel_bits, meta.perm_seed,
                                                     static_cast<uint32_t>(real_f))
                                  : r;
    const uint8_t b = col_bins[src_r];
    const int64_t qg = static_cast<int64_t>(llrint(grad_s[r] * scale_g));
    const int64_t qh = static_cast<int64_t>(llrint(hess_s[r] * scale_h));
    atomicAdd(&s_g.u[b], static_cast<fm_ull_t>(qg));
    atomicAdd(&s_h.u[b], static_cast<fm_ull_t>(qh));
    atomicAdd(&s_cnt[b], static_cast<uint32_t>(m));
  }
  __syncthreads();

  const double inv_scale_g = 1.0 / scale_g;
  const double inv_scale_h = 1.0 / scale_h;
  const double bin_g = static_cast<double>(static_cast<int64_t>(s_g.u[threadIdx.x])) * inv_scale_g;
  const double bin_h = static_cast<double>(static_cast<int64_t>(s_h.u[threadIdx.x])) * inv_scale_h;
  __syncthreads();
  s_g.d[threadIdx.x] = bin_g;
  s_h.d[threadIdx.x] = bin_h;
  __syncthreads();

  if (threadIdx.x == 0) {
    // Recompute exact quantized parent totals from the bins so two features with identical
    // row partitions always produce bit-identical gains regardless of ordering.
    double pg_eff = s_g.d[kFitManyMissingBin];
    double ph_eff = s_h.d[kFitManyMissingBin];
    for (int32_t b = 0; b < nbins; ++b) {
      pg_eff += s_g.d[b];
      ph_eff += s_h.d[b];
    }
    d_cand_splits[out_idx] = FMEvalHistBestSplit(
        s_g.d, s_h.d, s_cnt, nbins,
        s_g.d[kFitManyMissingBin], s_h.d[kFitManyMissingBin], s_cnt[kFitManyMissingBin],
        pg_eff, ph_eff, parent_cnt,
        min_child_samples, reg_lambda, min_split_gain,
        feat_out, learner_type, meta.seed, meta.tree_id, nid);
  }
}

__global__ void FitManySelectBestSplitKernel(
    const SlotMetaDev* slots,
    const FMCandSplit* d_cand_splits,
    int32_t lvl_start,
    int32_t n_lvl_nodes,
    int32_t max_mtry,
    int32_t heap_size,
    int32_t n_feat_out,
    double min_split_gain,
    double* d_node_g,
    double* d_node_h,
    int32_t* d_node_cnt,
    int32_t* d_node_feat,
    uint8_t* d_node_thr,
    uint8_t* d_node_def_left,
    double* d_slot_imp_gain_raw,
    double* d_slot_imp_split) {
  const int32_t s = static_cast<int32_t>(blockIdx.x);
  const SlotMetaDev meta = slots[s];
  if (meta.done != 0 || threadIdx.x != 0) return;

  const size_t h_off = static_cast<size_t>(s) * static_cast<size_t>(heap_size);
  const size_t imp_base = static_cast<size_t>(s) * static_cast<size_t>(n_feat_out);

  // Process level nodes sequentially per slot so importance accumulation is 100% deterministic.
  for (int32_t local_n = 0; local_n < n_lvl_nodes; ++local_n) {
    const int32_t nid = lvl_start + local_n;
    const int32_t base = (s * n_lvl_nodes + local_n) * max_mtry;
    FMCandSplit best;
    best.gain = -1.0;
    best.feat_out = -1;
    best.bin_thr = 0u;
    best.default_left = 1u;
    best.left_g = 0.0;
    best.left_h = 0.0;
    best.left_cnt = 0;

    for (int32_t ck = 0; ck < meta.mtry; ++ck) {
      const FMCandSplit c = d_cand_splits[base + ck];
      if (c.feat_out >= 0 &&
          (c.gain > best.gain ||
           (c.gain == best.gain && c.gain > min_split_gain &&
            (best.feat_out < 0 || c.feat_out < best.feat_out)))) {
        best = c;
      }
    }
    if (best.feat_out >= 0 && best.gain > min_split_gain) {
      d_node_feat[h_off + nid] = best.feat_out;
      d_node_thr[h_off + nid] = best.bin_thr;
      d_node_def_left[h_off + nid] = best.default_left;
      const int32_t left_id = 2 * nid + 1;
      const int32_t right_id = 2 * nid + 2;
      d_node_g[h_off + left_id] = best.left_g;
      d_node_h[h_off + left_id] = best.left_h;
      d_node_cnt[h_off + left_id] = best.left_cnt;
      d_node_g[h_off + right_id] = d_node_g[h_off + nid] - best.left_g;
      d_node_h[h_off + right_id] = d_node_h[h_off + nid] - best.left_h;
      d_node_cnt[h_off + right_id] = d_node_cnt[h_off + nid] - best.left_cnt;

      const size_t imp_idx = imp_base + static_cast<size_t>(best.feat_out);
      d_slot_imp_gain_raw[imp_idx] += best.gain;
      d_slot_imp_split[imp_idx] += 1.0;
    }
  }
}

__global__ void FitManyPartitionRowsKernel(
    const SlotMetaDev* slots,
    const uint8_t* d_bins,
    int32_t n_rows,
    int32_t n_features,
    int32_t feistel_bits,
    int32_t heap_size,
    const int32_t* d_node_feat,
    const uint8_t* d_node_thr,
    const uint8_t* d_node_def_left,
    int32_t* d_node_id) {
  const int32_t s = static_cast<int32_t>(blockIdx.x);
  const SlotMetaDev meta = slots[s];
  if (meta.done != 0) return;

  const size_t h_off = static_cast<size_t>(s) * static_cast<size_t>(heap_size);
  const size_t r_off = static_cast<size_t>(s) * static_cast<size_t>(n_rows);
  int32_t* nid_s = d_node_id + r_off;

  for (int32_t r = static_cast<int32_t>(threadIdx.x); r < n_rows; r += static_cast<int32_t>(blockDim.x)) {
    const int32_t nid = nid_s[r];
    const int32_t f_out = d_node_feat[h_off + nid];
    if (f_out < 0) continue;
    const bool is_perm = (f_out >= n_features);
    const int32_t real_f = is_perm ? (f_out - n_features) : f_out;
    const int32_t src_r = is_perm ? FMFeistelPermute(r, n_rows, feistel_bits, meta.perm_seed,
                                                     static_cast<uint32_t>(real_f))
                                  : r;
    const uint8_t b = d_bins[static_cast<size_t>(real_f) * static_cast<size_t>(n_rows) + static_cast<size_t>(src_r)];
    const bool go_left = (b == kFitManyMissingBin) ? (d_node_def_left[h_off + nid] != 0u)
                                                   : (b <= d_node_thr[h_off + nid]);
    nid_s[r] = go_left ? (2 * nid + 1) : (2 * nid + 2);
  }
}

__global__ void FitManyApplyLeavesAndOOBKernel(
    SlotMetaDev* slots,
    const float* d_slot_y,
    const float* d_slot_w,
    int32_t has_weights,
    int32_t n_rows,
    int32_t heap_size,
    int32_t learner_type,
    int32_t n_estimators,
    double learning_rate,
    double reg_lambda,
    int32_t es_win,
    int32_t track_oob,
    int32_t track_rf_train,
    const double* d_node_g,
    const double* d_node_h,
    const int32_t* d_node_cnt,
    const int32_t* d_node_feat,
    double* d_node_val,
    const uint8_t* d_inbag,
    const int32_t* d_node_id,
    double* d_pred,
    double* d_oob_sum,
    int32_t* d_oob_cnt,
    double* d_rf_train_sum,
    double* d_oob_ring) {
  const int32_t s = static_cast<int32_t>(blockIdx.x);
  SlotMetaDev meta = slots[s];
  if (meta.done != 0) {
    if (threadIdx.x == 0) {
      meta.active_this_round = 0;
      slots[s] = meta;
    }
    return;
  }

  const bool is_gbdt = (learner_type == kFitManyLearnerGBDT);
  const double step_scale = is_gbdt ? learning_rate : 1.0;
  const double leaf_lambda = is_gbdt ? reg_lambda : 0.0;
  const size_t h_off = static_cast<size_t>(s) * static_cast<size_t>(heap_size);

  for (int32_t nid = static_cast<int32_t>(threadIdx.x); nid < heap_size; nid += static_cast<int32_t>(blockDim.x)) {
    if (d_node_feat[h_off + nid] < 0 && d_node_cnt[h_off + nid] > 0) {
      const double denom = d_node_h[h_off + nid] + leaf_lambda;
      d_node_val[h_off + nid] = (denom > 1e-12) ? (-step_scale * d_node_g[h_off + nid] / denom) : 0.0;
    } else {
      d_node_val[h_off + nid] = 0.0;
    }
  }
  __syncthreads();

  const size_t r_off = static_cast<size_t>(s) * static_cast<size_t>(n_rows);
  const float* y_s = d_slot_y + r_off;
  const float* w_s = (has_weights != 0) ? (d_slot_w + r_off) : nullptr;
  const uint8_t* inbag_s = d_inbag + r_off;
  const int32_t* nid_s = d_node_id + r_off;
  double* pred_s = d_pred + r_off;

  double t_imp_num = 0.0;
  double t_imp_w = 0.0;

  for (int32_t r = static_cast<int32_t>(threadIdx.x); r < n_rows; r += static_cast<int32_t>(blockDim.x)) {
    const double lv = d_node_val[h_off + nid_s[r]];
    const double bw = (w_s != nullptr) ? static_cast<double>(w_s[r]) : 1.0;
    const float yf = y_s[r];
    const bool is_oob = (inbag_s[r] == 0u) && (bw > 0.0) && isfinite(yf);
    if (is_gbdt) {
      const double prev = pred_s[r];
      const double next = prev + lv;
      pred_s[r] = next;
      if (es_win > 0 && is_oob) {
        const double yv = static_cast<double>(yf);
        double l_prev, l_next;
        if (meta.task == kFitManyTaskBinary) {
          l_prev = FMBinaryLoglossPoint(prev, yv);
          l_next = FMBinaryLoglossPoint(next, yv);
        } else {
          const double d0 = yv - prev;
          const double d1 = yv - next;
          l_prev = d0 * d0;
          l_next = d1 * d1;
        }
        t_imp_num += bw * (l_prev - l_next);
        t_imp_w += bw;
      }
    } else {
      if (track_rf_train != 0) {
        d_rf_train_sum[r_off + r] += lv;
      }
      if (track_oob != 0 && is_oob) {
        d_oob_sum[r_off + r] += lv;
        d_oob_cnt[r_off + r] += 1;
      }
    }
  }

  if (es_win > 0) {
    __shared__ double s_num[256];
    __shared__ double s_w[256];
    s_num[threadIdx.x] = t_imp_num;
    s_w[threadIdx.x] = t_imp_w;
    __syncthreads();
    for (uint32_t stride = blockDim.x >> 1; stride > 0u; stride >>= 1) {
      if (threadIdx.x < stride) {
        s_num[threadIdx.x] += s_num[threadIdx.x + stride];
        s_w[threadIdx.x] += s_w[threadIdx.x + stride];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      const int32_t tid = meta.tree_id;
      // a tree that left no row out has no improvement to measure: it still takes its place in the window
      const double imp = s_w[0] > 0.0 ? s_num[0] / s_w[0] : 0.0;
      const int32_t ring_idx = tid % es_win;
      double* ring_s = d_oob_ring + static_cast<size_t>(s) * static_cast<size_t>(es_win);
      if (tid >= es_win) {
        meta.oob_imp_sum -= ring_s[ring_idx];
      }
      ring_s[ring_idx] = imp;
      meta.oob_imp_sum += imp;
      if (s_w[0] > 0.0 && tid + 1 >= es_win && (meta.oob_imp_sum / static_cast<double>(es_win)) <= 0.0) {
        meta.done = 1;
      }
      meta.tree_id = tid + 1;
      meta.active_this_round = 1;
      if (meta.tree_id >= n_estimators) {
        meta.done = 1;
      }
      slots[s] = meta;
    }
  } else if (threadIdx.x == 0) {
    meta.tree_id += 1;
    meta.active_this_round = 1;
    if (meta.tree_id >= n_estimators) {
      meta.done = 1;
    }
    slots[s] = meta;
  }
}

__global__ void FitManyScoreTestTreeKernel(
    const SlotMetaDev* slots,
    const uint8_t* d_test_bins,
    int32_t n_test,
    int32_t n_features,
    int32_t heap_size,
    const int32_t* d_node_feat,
    const uint8_t* d_node_thr,
    const uint8_t* d_node_def_left,
    const double* d_node_val,
    double* d_test_pred) {
  const int32_t s = static_cast<int32_t>(blockIdx.x);
  const SlotMetaDev meta = slots[s];
  if (meta.model_idx < 0 || meta.active_this_round == 0) return;

  const size_t h_off = static_cast<size_t>(s) * static_cast<size_t>(heap_size);
  double* dst = d_test_pred + static_cast<size_t>(s) * static_cast<size_t>(n_test);
  for (int32_t r = static_cast<int32_t>(threadIdx.x); r < n_test; r += static_cast<int32_t>(blockDim.x)) {
    int32_t nid = 0;
    while (nid < heap_size) {
      const int32_t f_out = d_node_feat[h_off + nid];
      if (f_out < 0) break;
      const int32_t real_f = (f_out >= n_features) ? (f_out - n_features) : f_out;
      const uint8_t b = d_test_bins[static_cast<size_t>(real_f) * static_cast<size_t>(n_test) + static_cast<size_t>(r)];
      const bool go_left = (b == kFitManyMissingBin) ? (d_node_def_left[h_off + nid] != 0u)
                                                     : (b <= d_node_thr[h_off + nid]);
      nid = go_left ? (2 * nid + 1) : (2 * nid + 2);
    }
    dst[r] += d_node_val[h_off + nid];
  }
}

}  // namespace

void RunFitManyCUDA(const FitManyBinnedMatrix& binned,
                    const FitManyBatchInput& input,
                    const FitManyParams& params,
                    FitManyOutput* output) {
  if (output == nullptr) {
    Log::Fatal("RunFitManyCUDA: output cannot be null.");
  }
  const int32_t n_rows = binned.n_rows;
  const int32_t n_features = binned.n_features;
  const int32_t n_models = input.n_models;
  const int32_t n_feat_out = (input.n_features_out > 0) ? input.n_features_out : n_features;
  if (n_models <= 0) {
    return;
  }
  if (input.y == nullptr) {
    Log::Fatal("RunFitManyCUDA: y cannot be null.");
  }

  CUDASUCCESS_OR_FATAL(cudaSetDevice(params.gpu_device_id));
  size_t free_mem_start = 0;
  size_t total_mem = 0;
  CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&free_mem_start, &total_mem));

  const int32_t max_depth = std::max(1, std::min(params.max_depth, 10));
  const int32_t heap_size = (1 << (max_depth + 1)) - 1;
  const int32_t max_lvl_nodes = 1 << (max_depth - 1);
  const int32_t feistel_bits = FMComputeFeistelBits(n_rows);
  const bool is_gbdt = (params.learner_type == kFitManyLearnerGBDT);
  const int32_t es_win = (is_gbdt && params.early_stopping_window > 0 &&
                          (params.subsample < 1.0 || params.bootstrap != 0))
                             ? params.early_stopping_window
                             : 0;
  const int32_t use_csr = (input.feature_mask_indptr != nullptr && input.feature_mask_indices != nullptr) ? 1 : 0;
  const int32_t has_weights = (input.row_weights_mode != 0 && input.row_weights != nullptr) ? 1 : 0;
  const int32_t n_test = (input.x_test != nullptr && input.n_test > 0 && output->out_test_preds != nullptr)
                             ? input.n_test
                             : 0;

  // Determine max mtry across all models to size candidate split buffer.
  int32_t max_mtry = 1;
  for (int32_t t = 0; t < n_models; ++t) {
    int32_t n_avail = n_features;
    if (use_csr != 0) {
      n_avail = input.feature_mask_indptr[t + 1] - input.feature_mask_indptr[t];
    } else if (input.exclude_feature != nullptr && input.exclude_feature[t] >= 0) {
      n_avail = n_features - 1;
    }
    max_mtry = std::max(max_mtry, FMResolveMtry(params.max_features, n_avail));
  }

  // Choose active slot count B automatically to saturate GPU while keeping VRAM modest.
  const size_t bytes_per_slot =
      static_cast<size_t>(n_rows) * (4 + 4 + 8 + 8 + 8 + 1 + 4 + 16) +
      static_cast<size_t>(max_lvl_nodes) * static_cast<size_t>(max_mtry) * sizeof(FMCandSplit) +
      static_cast<size_t>(n_feat_out) * 16 +
      static_cast<size_t>(n_test) * 8 +
      static_cast<size_t>(heap_size) * 40;
  const size_t vram_budget = std::min<size_t>(free_mem_start / 3, static_cast<size_t>(2ULL << 30));
  int32_t auto_slots = static_cast<int32_t>(std::max<size_t>(1, vram_budget / std::max<size_t>(bytes_per_slot, 1)));
  // Cap active slots cleanly (256 for small N saturates RTX 5090; lower for large N).
  auto_slots = std::min<int32_t>(auto_slots, n_rows <= 4096 ? 256 : 64);
  if (params.max_active_slots > 0) {
    auto_slots = std::min<int32_t>(auto_slots, params.max_active_slots);
  }
  const int32_t B = std::max<int32_t>(1, std::min<int32_t>(n_models, auto_slots));

  // Upload immutable binned matrix ONCE.
  CUDAVector<uint8_t> d_bins;
  d_bins.InitFromHostVector(binned.bins);
  CUDAVector<int32_t> d_num_bins;
  d_num_bins.InitFromHostVector(binned.num_bins);

  CUDAVector<int32_t> d_mask_indices;
  if (use_csr != 0) {
    const int32_t total_nnz = input.feature_mask_indptr[n_models];
    if (total_nnz > 0) {
      d_mask_indices.Resize(static_cast<size_t>(total_nnz));
      CopyFromHostToCUDADevice<int32_t>(d_mask_indices.RawData(), input.feature_mask_indices,
                                        static_cast<size_t>(total_nnz), __FILE__, __LINE__);
    }
  }

  const int32_t has_feat_weights = (input.feature_weights != nullptr) ? 1 : 0;
  CUDAVector<double> d_feature_weights;
  CUDAVector<int32_t> d_sampled_feats;
  if (has_feat_weights != 0) {
    d_feature_weights.Resize(static_cast<size_t>(n_feat_out));
    CopyFromHostToCUDADevice<double>(d_feature_weights.RawData(), input.feature_weights,
                                     static_cast<size_t>(n_feat_out), __FILE__, __LINE__);
    d_sampled_feats.Resize(static_cast<size_t>(B) * static_cast<size_t>(max_lvl_nodes) *
                           static_cast<size_t>(max_mtry));
  }

  // Optional binned test matrix uploaded ONCE.
  CUDAVector<uint8_t> d_test_bins;
  if (n_test > 0) {
    std::vector<uint8_t> h_test_bins(static_cast<size_t>(n_features) * static_cast<size_t>(n_test));
    const int32_t n_thr = (params.num_threads > 0) ? params.num_threads : OMP_NUM_THREADS();
    #pragma omp parallel for num_threads(n_thr) schedule(static)
    for (int32_t f = 0; f < n_features; ++f) {
      const double* bounds = binned.bin_bounds.data() + binned.bin_offsets[static_cast<size_t>(f)];
      const int32_t n_bounds = binned.bin_offsets[static_cast<size_t>(f) + 1] - binned.bin_offsets[static_cast<size_t>(f)];
      uint8_t* dst = h_test_bins.data() + static_cast<size_t>(f) * static_cast<size_t>(n_test);
      for (int32_t r = 0; r < n_test; ++r) {
        const float v = input.x_test[static_cast<size_t>(r) * static_cast<size_t>(n_features) + static_cast<size_t>(f)];
        dst[static_cast<size_t>(r)] = LookupBinHost(static_cast<double>(v), bounds, n_bounds);
      }
    }
    d_test_bins.InitFromHostVector(h_test_bins);
  }

  // Allocate slot-pool device buffers.
  const size_t bn = static_cast<size_t>(B) * static_cast<size_t>(n_rows);
  const size_t bh = static_cast<size_t>(B) * static_cast<size_t>(heap_size);
  const size_t bf = static_cast<size_t>(B) * static_cast<size_t>(n_feat_out);

  CUDAVector<SlotMetaDev> d_slots(static_cast<size_t>(B));
  CUDAVector<double> d_slot_scale_g(static_cast<size_t>(B));
  CUDAVector<double> d_slot_scale_h(static_cast<size_t>(B));
  CUDAVector<float> d_slot_y(bn);
  CUDAVector<float> d_slot_w(has_weights != 0 ? bn : 1);
  CUDAVector<double> d_pred(bn);
  CUDAVector<double> d_grad(bn);
  CUDAVector<double> d_hess(bn);
  CUDAVector<uint8_t> d_inbag(bn);
  CUDAVector<int32_t> d_node_id(bn);
  CUDAVector<double> d_node_g(bh);
  CUDAVector<double> d_node_h(bh);
  CUDAVector<int32_t> d_node_cnt(bh);
  CUDAVector<int32_t> d_node_feat(bh);
  CUDAVector<uint8_t> d_node_thr(bh);
  CUDAVector<uint8_t> d_node_def_left(bh);
  CUDAVector<double> d_node_val(bh);
  CUDAVector<FMCandSplit> d_cand_splits(static_cast<size_t>(B) * static_cast<size_t>(max_lvl_nodes) *
                                        static_cast<size_t>(max_mtry));
  CUDAVector<double> d_slot_imp_gain_raw(bf);
  CUDAVector<double> d_slot_imp_split(bf);
  CUDAVector<double> d_oob_ring(es_win > 0 ? (static_cast<size_t>(B) * static_cast<size_t>(es_win)) : 1);

  const int32_t track_oob = (!is_gbdt && output->out_oob_preds != nullptr) ? 1 : 0;
  const int32_t track_rf_train = (!is_gbdt && output->out_train_preds != nullptr) ? 1 : 0;
  CUDAVector<double> d_oob_sum(track_oob != 0 ? bn : 1);
  CUDAVector<int32_t> d_oob_cnt(track_oob != 0 ? bn : 1);
  CUDAVector<double> d_rf_train_sum(track_rf_train != 0 ? bn : 1);
  CUDAVector<double> d_test_pred(n_test > 0 ? (static_cast<size_t>(B) * static_cast<size_t>(n_test)) : 1);

  // Measure peak VRAM usage after all device buffers are allocated.
  size_t free_mem_peak = 0;
  CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&free_mem_peak, &total_mem));
  if (output->out_peak_gpu_mb != nullptr) {
    const size_t used_bytes = (free_mem_start > free_mem_peak) ? (free_mem_start - free_mem_peak) : 0;
    *output->out_peak_gpu_mb = static_cast<double>(used_bytes) / (1024.0 * 1024.0);
  }

  std::vector<SlotMetaDev> h_slots(static_cast<size_t>(B));
  std::vector<double> h_imp_g(static_cast<size_t>(n_feat_out));
  std::vector<double> h_imp_s(static_cast<size_t>(n_feat_out));
  std::vector<double> h_pred_buf(static_cast<size_t>(n_rows));
  std::vector<int32_t> h_cnt_buf(track_oob != 0 ? static_cast<size_t>(n_rows) : 1);
  std::vector<double> h_test_buf(n_test > 0 ? static_cast<size_t>(n_test) : 1);
  std::vector<double> h_zeros_feat(static_cast<size_t>(n_feat_out), 0.0);
  std::vector<double> h_init_pred(static_cast<size_t>(n_rows), 0.0);
  std::vector<double> h_init_test(n_test > 0 ? static_cast<size_t>(n_test) : 1, 0.0);

  std::vector<std::vector<FitManyTree>> kept_per_model;
  std::vector<double> kept_base_scores;
  std::vector<int32_t> kept_task_types;
  std::vector<int32_t> h_tree_feat;
  std::vector<uint8_t> h_tree_thr;
  std::vector<uint8_t> h_tree_def;
  std::vector<double> h_tree_val;
  std::vector<int32_t> h_tree_cnt;
  if (params.keep_models != 0) {
    kept_per_model.resize(static_cast<size_t>(n_models));
    kept_base_scores.assign(static_cast<size_t>(n_models), 0.0);
    kept_task_types.assign(static_cast<size_t>(n_models), kFitManyTaskRegression);
    h_tree_feat.resize(bh);
    h_tree_thr.resize(bh);
    h_tree_def.resize(bh);
    h_tree_val.resize(bh);
    h_tree_cnt.resize(bh);
  }

  auto load_model_into_slot = [&](int32_t s, int32_t t) {
    SlotMetaDev m;
    m.model_idx = t;
    m.task = (input.task_types != nullptr) ? input.task_types[t] : kFitManyTaskRegression;
    m.seed = (input.seeds != nullptr) ? input.seeds[t] : static_cast<uint32_t>(42 + t);
    m.perm_seed = (input.perm_seeds != nullptr) ? input.perm_seeds[t] : (m.seed ^ 0x9E3779B9u);
    if (use_csr != 0) {
      m.mask_start = input.feature_mask_indptr[t];
      m.n_avail = input.feature_mask_indptr[t + 1] - m.mask_start;
      m.exclude_feat = -1;
    } else {
      m.mask_start = 0;
      m.exclude_feat = (input.exclude_feature != nullptr) ? input.exclude_feature[t] : -1;
      m.n_avail = (m.exclude_feat >= 0) ? (n_features - 1) : n_features;
    }
    m.mtry = FMResolveMtry(params.max_features, m.n_avail);
    m.tree_id = 0;
    m.done = 0;
    m.active_this_round = 0;
    m.oob_imp_sum = 0.0;

    const float* y_t = input.y + static_cast<size_t>(t) * static_cast<size_t>(n_rows);
    const float* w_t = nullptr;
    if (input.row_weights_mode == 1 && input.row_weights != nullptr) {
      w_t = input.row_weights;
    } else if (input.row_weights_mode == 2 && input.row_weights != nullptr) {
      w_t = input.row_weights + static_cast<size_t>(t) * static_cast<size_t>(n_rows);
    }

    double sum_w = 0.0;
    double sum_wy = 0.0;
    for (int32_t r = 0; r < n_rows; ++r) {
      const double w = (w_t != nullptr) ? static_cast<double>(w_t[r]) : 1.0;
      if (w > 0.0 && std::isfinite(y_t[r])) {
        sum_w += w;
        sum_wy += w * static_cast<double>(y_t[r]);
      }
    }
    double base = 0.0;
    if (is_gbdt && sum_w > 0.0) {
      const double mean_y = sum_wy / sum_w;
      if (m.task == kFitManyTaskBinary) {
        const double p = std::max(1e-7, std::min(1.0 - 1e-7, mean_y));
        base = std::log(p / (1.0 - p));
      } else {
        base = mean_y;
      }
    }
    m.base_score = base;
    h_slots[static_cast<size_t>(s)] = m;

    if (params.keep_models != 0) {
      kept_base_scores[static_cast<size_t>(t)] = base;
      kept_task_types[static_cast<size_t>(t)] = m.task;
    }

    const size_t r_off = static_cast<size_t>(s) * static_cast<size_t>(n_rows);
    CopyFromHostToCUDADevice<float>(d_slot_y.RawData() + r_off, y_t, static_cast<size_t>(n_rows), __FILE__, __LINE__);
    if (has_weights != 0) {
      CopyFromHostToCUDADevice<float>(d_slot_w.RawData() + r_off, w_t, static_cast<size_t>(n_rows), __FILE__, __LINE__);
    }
    std::fill(h_init_pred.begin(), h_init_pred.end(), base);
    CopyFromHostToCUDADevice<double>(d_pred.RawData() + r_off, h_init_pred.data(),
                                     static_cast<size_t>(n_rows), __FILE__, __LINE__);
    const size_t imp_off = static_cast<size_t>(s) * static_cast<size_t>(n_feat_out);
    CopyFromHostToCUDADevice<double>(d_slot_imp_gain_raw.RawData() + imp_off, h_zeros_feat.data(),
                                     static_cast<size_t>(n_feat_out), __FILE__, __LINE__);
    CopyFromHostToCUDADevice<double>(d_slot_imp_split.RawData() + imp_off, h_zeros_feat.data(),
                                     static_cast<size_t>(n_feat_out), __FILE__, __LINE__);
    if (track_oob != 0) {
      CUDASUCCESS_OR_FATAL(cudaMemset(d_oob_sum.RawData() + r_off, 0, static_cast<size_t>(n_rows) * sizeof(double)));
      CUDASUCCESS_OR_FATAL(cudaMemset(d_oob_cnt.RawData() + r_off, 0, static_cast<size_t>(n_rows) * sizeof(int32_t)));
    }
    if (track_rf_train != 0) {
      CUDASUCCESS_OR_FATAL(cudaMemset(d_rf_train_sum.RawData() + r_off, 0,
                                      static_cast<size_t>(n_rows) * sizeof(double)));
    }
    if (n_test > 0) {
      std::fill(h_init_test.begin(), h_init_test.end(), is_gbdt ? base : 0.0);
      CopyFromHostToCUDADevice<double>(d_test_pred.RawData() + static_cast<size_t>(s) * static_cast<size_t>(n_test),
                                       h_init_test.data(), static_cast<size_t>(n_test), __FILE__, __LINE__);
    }
  };

  auto retire_slot = [&](int32_t s) {
    const SlotMetaDev& m = h_slots[static_cast<size_t>(s)];
    const int32_t t = m.model_idx;
    if (t < 0) return;
    if (output->n_iters != nullptr) {
      output->n_iters[t] = m.tree_id;
    }
    const size_t s_imp = static_cast<size_t>(s) * static_cast<size_t>(n_feat_out);
    CopyFromCUDADeviceToHost<double>(h_imp_g.data(), d_slot_imp_gain_raw.RawData() + s_imp,
                                     static_cast<size_t>(n_feat_out), __FILE__, __LINE__);
    CopyFromCUDADeviceToHost<double>(h_imp_s.data(), d_slot_imp_split.RawData() + s_imp,
                                     static_cast<size_t>(n_feat_out), __FILE__, __LINE__);
    double total_g = 0.0;
    for (int32_t f = 0; f < n_feat_out; ++f) total_g += h_imp_g[static_cast<size_t>(f)];
    const size_t t_imp = static_cast<size_t>(t) * static_cast<size_t>(n_feat_out);
    for (int32_t f = 0; f < n_feat_out; ++f) {
      if (output->importances_gain_raw != nullptr) {
        output->importances_gain_raw[t_imp + static_cast<size_t>(f)] = h_imp_g[static_cast<size_t>(f)];
      }
      if (output->importances_gain != nullptr) {
        output->importances_gain[t_imp + static_cast<size_t>(f)] =
            (total_g > 0.0) ? (h_imp_g[static_cast<size_t>(f)] / total_g) : 0.0;
      }
      if (output->importances_split != nullptr) {
        output->importances_split[t_imp + static_cast<size_t>(f)] = h_imp_s[static_cast<size_t>(f)];
      }
    }
    const size_t r_off = static_cast<size_t>(s) * static_cast<size_t>(n_rows);
    const double inv_t = (m.tree_id > 0) ? (1.0 / static_cast<double>(m.tree_id)) : 1.0;
    if (output->out_train_preds != nullptr) {
      double* dst = output->out_train_preds + static_cast<size_t>(t) * static_cast<size_t>(n_rows);
      if (is_gbdt) {
        CopyFromCUDADeviceToHost<double>(h_pred_buf.data(), d_pred.RawData() + r_off,
                                         static_cast<size_t>(n_rows), __FILE__, __LINE__);
        for (int32_t r = 0; r < n_rows; ++r) {
          dst[r] = (m.task == kFitManyTaskBinary) ? FMSigmoid(h_pred_buf[static_cast<size_t>(r)])
                                                  : h_pred_buf[static_cast<size_t>(r)];
        }
      } else {
        CopyFromCUDADeviceToHost<double>(h_pred_buf.data(), d_rf_train_sum.RawData() + r_off,
                                         static_cast<size_t>(n_rows), __FILE__, __LINE__);
        for (int32_t r = 0; r < n_rows; ++r) {
          dst[r] = h_pred_buf[static_cast<size_t>(r)] * inv_t;
        }
      }
    }
    if (output->out_oob_preds != nullptr) {
      double* dst = output->out_oob_preds + static_cast<size_t>(t) * static_cast<size_t>(n_rows);
      if (is_gbdt) {
        CopyFromCUDADeviceToHost<double>(h_pred_buf.data(), d_pred.RawData() + r_off,
                                         static_cast<size_t>(n_rows), __FILE__, __LINE__);
        for (int32_t r = 0; r < n_rows; ++r) {
          dst[r] = (m.task == kFitManyTaskBinary) ? FMSigmoid(h_pred_buf[static_cast<size_t>(r)])
                                                  : h_pred_buf[static_cast<size_t>(r)];
        }
      } else {
        CopyFromCUDADeviceToHost<double>(h_pred_buf.data(), d_oob_sum.RawData() + r_off,
                                         static_cast<size_t>(n_rows), __FILE__, __LINE__);
        CopyFromCUDADeviceToHost<int32_t>(h_cnt_buf.data(), d_oob_cnt.RawData() + r_off,
                                          static_cast<size_t>(n_rows), __FILE__, __LINE__);
        for (int32_t r = 0; r < n_rows; ++r) {
          const int32_t c = h_cnt_buf[static_cast<size_t>(r)];
          dst[r] = (c > 0) ? (h_pred_buf[static_cast<size_t>(r)] / static_cast<double>(c))
                           : std::numeric_limits<double>::quiet_NaN();
        }
      }
    }
    if (n_test > 0) {
      double* dst = output->out_test_preds + static_cast<size_t>(t) * static_cast<size_t>(n_test);
      CopyFromCUDADeviceToHost<double>(h_test_buf.data(),
                                       d_test_pred.RawData() + static_cast<size_t>(s) * static_cast<size_t>(n_test),
                                       static_cast<size_t>(n_test), __FILE__, __LINE__);
      for (int32_t r = 0; r < n_test; ++r) {
        if (is_gbdt) {
          dst[r] = (m.task == kFitManyTaskBinary) ? FMSigmoid(h_test_buf[static_cast<size_t>(r)])
                                                  : h_test_buf[static_cast<size_t>(r)];
        } else {
          dst[r] = h_test_buf[static_cast<size_t>(r)] * inv_t;
        }
      }
    }
  };

  // Seed initial B slots.
  int32_t next_model = 0;
  int32_t active_count = 0;
  for (int32_t s = 0; s < B; ++s) {
    if (next_model < n_models) {
      load_model_into_slot(s, next_model++);
      ++active_count;
    } else {
      h_slots[static_cast<size_t>(s)].model_idx = -1;
      h_slots[static_cast<size_t>(s)].done = 1;
      h_slots[static_cast<size_t>(s)].active_this_round = 0;
    }
  }
  CopyFromHostToCUDADevice<SlotMetaDev>(d_slots.RawData(), h_slots.data(), static_cast<size_t>(B), __FILE__, __LINE__);

  // Main batched slot-pool training loop (zero per-model host launches!).
  int32_t rounds_since_check = 0;
  const int32_t check_every = (es_win > 0 || params.keep_models != 0) ? 1 : params.n_estimators;

  while (active_count > 0) {
    // 1. Init gradients, subsample/bootstrap multiplicities & root stats for all B slots.
    FitManyInitTreeAndGradsKernel<<<B, 256>>>(
        d_slots.RawData(), d_slot_y.RawData(), d_slot_w.RawData(), has_weights,
        n_rows, feistel_bits, params.learner_type, params.subsample, params.bootstrap,
        heap_size, d_pred.RawData(), d_grad.RawData(), d_hess.RawData(),
        d_inbag.RawData(), d_node_id.RawData(),
        d_node_g.RawData(), d_node_h.RawData(), d_node_cnt.RawData(),
        d_node_feat.RawData(), d_node_val.RawData(),
        d_slot_scale_g.RawData(), d_slot_scale_h.RawData());

    // 2. Grow one depth level across all B slots simultaneously.
    for (int32_t d = 0; d < max_depth; ++d) {
      const int32_t lvl_start = (1 << d) - 1;
      const int32_t n_lvl_nodes = 1 << d;
      if (has_feat_weights != 0) {
        dim3 sel_grid(static_cast<uint32_t>(n_lvl_nodes), static_cast<uint32_t>(B), 1u);
        FitManySelectWeightedFeatsKernel<<<sel_grid, 256>>>(
            d_slots.RawData(), use_csr != 0 ? d_mask_indices.RawData() : nullptr, use_csr,
            d_feature_weights.RawData(), n_feat_out, lvl_start, n_lvl_nodes, max_mtry,
            heap_size, params.min_child_samples, d_node_h.RawData(), d_node_cnt.RawData(),
            d_sampled_feats.RawData());
      }
      dim3 hist_grid(static_cast<uint32_t>(max_mtry), static_cast<uint32_t>(n_lvl_nodes), static_cast<uint32_t>(B));
      FitManyBuildHistAndSplitKernel<<<hist_grid, 256>>>(
          d_slots.RawData(), d_bins.RawData(), d_num_bins.RawData(),
          use_csr != 0 ? d_mask_indices.RawData() : nullptr, use_csr,
          has_feat_weights != 0 ? d_sampled_feats.RawData() : nullptr,
          n_rows, n_features, feistel_bits, lvl_start, n_lvl_nodes, max_mtry, heap_size,
          params.min_child_samples, params.reg_lambda, params.min_split_gain, params.learner_type,
          d_grad.RawData(), d_hess.RawData(), d_slot_scale_g.RawData(), d_slot_scale_h.RawData(),
          d_inbag.RawData(), d_node_id.RawData(),
          d_node_g.RawData(), d_node_h.RawData(), d_node_cnt.RawData(), d_cand_splits.RawData());

      FitManySelectBestSplitKernel<<<B, 1>>>(
          d_slots.RawData(), d_cand_splits.RawData(), lvl_start, n_lvl_nodes, max_mtry,
          heap_size, n_feat_out, params.min_split_gain,
          d_node_g.RawData(), d_node_h.RawData(), d_node_cnt.RawData(),
          d_node_feat.RawData(), d_node_thr.RawData(), d_node_def_left.RawData(),
          d_slot_imp_gain_raw.RawData(), d_slot_imp_split.RawData());

      FitManyPartitionRowsKernel<<<B, 256>>>(
          d_slots.RawData(), d_bins.RawData(), n_rows, n_features, feistel_bits, heap_size,
          d_node_feat.RawData(), d_node_thr.RawData(), d_node_def_left.RawData(), d_node_id.RawData());
    }

    // 3. Apply leaf values + update OOB predictions & OOB early-stopping windows.
    FitManyApplyLeavesAndOOBKernel<<<B, 256>>>(
        d_slots.RawData(), d_slot_y.RawData(), d_slot_w.RawData(), has_weights,
        n_rows, heap_size, params.learner_type, params.n_estimators,
        params.learning_rate, params.reg_lambda, es_win, track_oob, track_rf_train,
        d_node_g.RawData(), d_node_h.RawData(), d_node_cnt.RawData(),
        d_node_feat.RawData(), d_node_val.RawData(),
        d_inbag.RawData(), d_node_id.RawData(),
        d_pred.RawData(), d_oob_sum.RawData(), d_oob_cnt.RawData(),
        d_rf_train_sum.RawData(), d_oob_ring.RawData());

    // 4. Optional streaming test prediction for this tree across all active slots.
    if (n_test > 0) {
      FitManyScoreTestTreeKernel<<<B, 256>>>(
          d_slots.RawData(), d_test_bins.RawData(), n_test, n_features, heap_size,
          d_node_feat.RawData(), d_node_thr.RawData(), d_node_def_left.RawData(),
          d_node_val.RawData(), d_test_pred.RawData());
    }

    // 5. Optional tree snapshot when keep_models == 1.
    if (params.keep_models != 0) {
      CopyFromCUDADeviceToHost<int32_t>(h_tree_feat.data(), d_node_feat.RawData(), bh, __FILE__, __LINE__);
      CopyFromCUDADeviceToHost<uint8_t>(h_tree_thr.data(), d_node_thr.RawData(), bh, __FILE__, __LINE__);
      CopyFromCUDADeviceToHost<uint8_t>(h_tree_def.data(), d_node_def_left.RawData(), bh, __FILE__, __LINE__);
      CopyFromCUDADeviceToHost<double>(h_tree_val.data(), d_node_val.RawData(), bh, __FILE__, __LINE__);
      CopyFromCUDADeviceToHost<int32_t>(h_tree_cnt.data(), d_node_cnt.RawData(), bh, __FILE__, __LINE__);
      for (int32_t s = 0; s < B; ++s) {
        if (h_slots[static_cast<size_t>(s)].done == 0 && h_slots[static_cast<size_t>(s)].model_idx >= 0) {
          const int32_t t = h_slots[static_cast<size_t>(s)].model_idx;
          const size_t h_off = static_cast<size_t>(s) * static_cast<size_t>(heap_size);
          FitManyTree tree;
          tree.max_depth = max_depth;
          tree.feature.assign(h_tree_feat.begin() + h_off, h_tree_feat.begin() + h_off + heap_size);
          tree.bin_thr.assign(h_tree_thr.begin() + h_off, h_tree_thr.begin() + h_off + heap_size);
          tree.default_left.assign(h_tree_def.begin() + h_off, h_tree_def.begin() + h_off + heap_size);
          tree.value.assign(h_tree_val.begin() + h_off, h_tree_val.begin() + h_off + heap_size);
          tree.leaf_count.assign(h_tree_cnt.begin() + h_off, h_tree_cnt.begin() + h_off + heap_size);
          tree.split_threshold.assign(static_cast<size_t>(heap_size), 0.0);
          for (int32_t nid = 0; nid < heap_size; ++nid) {
            const int32_t f_out = tree.feature[static_cast<size_t>(nid)];
            if (f_out >= 0) {
              const int32_t real_f = (f_out >= n_features) ? (f_out - n_features) : f_out;
              const int32_t off = binned.bin_offsets[static_cast<size_t>(real_f)];
              const int32_t n_b = binned.bin_offsets[static_cast<size_t>(real_f) + 1] - off;
              const int32_t b = static_cast<int32_t>(tree.bin_thr[static_cast<size_t>(nid)]);
              tree.split_threshold[static_cast<size_t>(nid)] =
                  (b < n_b) ? binned.bin_bounds[static_cast<size_t>(off + b)] : 0.0;
            }
          }
          kept_per_model[static_cast<size_t>(t)].push_back(std::move(tree));
        }
      }
    }

    ++rounds_since_check;
    if (rounds_since_check >= check_every) {
      rounds_since_check = 0;
      CopyFromCUDADeviceToHost<SlotMetaDev>(h_slots.data(), d_slots.RawData(),
                                            static_cast<size_t>(B), __FILE__, __LINE__);
      bool reloaded_any = false;
      active_count = 0;
      for (int32_t s = 0; s < B; ++s) {
        if (h_slots[static_cast<size_t>(s)].model_idx >= 0 && h_slots[static_cast<size_t>(s)].done != 0) {
          retire_slot(s);
          if (next_model < n_models) {
            load_model_into_slot(s, next_model++);
            reloaded_any = true;
            ++active_count;
          } else {
            h_slots[static_cast<size_t>(s)].model_idx = -1;
            h_slots[static_cast<size_t>(s)].done = 1;
            reloaded_any = true;
          }
        } else if (h_slots[static_cast<size_t>(s)].model_idx >= 0) {
          ++active_count;
        }
      }
      if (reloaded_any) {
        CopyFromHostToCUDADevice<SlotMetaDev>(d_slots.RawData(), h_slots.data(),
                                              static_cast<size_t>(B), __FILE__, __LINE__);
      }
    }
  }

  if (params.keep_models != 0) {
    auto mset = std::make_unique<FitManyModelSet>();
    mset->n_models = n_models;
    mset->n_features = n_features;
    mset->learner_type = params.learner_type;
    mset->task_types = std::move(kept_task_types);
    mset->base_scores = std::move(kept_base_scores);
    mset->tree_offsets.assign(static_cast<size_t>(n_models) + 1, 0);
    int32_t total_trees = 0;
    for (int32_t t = 0; t < n_models; ++t) {
      mset->tree_offsets[static_cast<size_t>(t)] = total_trees;
      total_trees += static_cast<int32_t>(kept_per_model[static_cast<size_t>(t)].size());
    }
    mset->tree_offsets[static_cast<size_t>(n_models)] = total_trees;
    mset->trees.reserve(static_cast<size_t>(total_trees));
    for (int32_t t = 0; t < n_models; ++t) {
      for (auto& tr : kept_per_model[static_cast<size_t>(t)]) {
        mset->trees.push_back(std::move(tr));
      }
    }
    output->kept_models = std::move(mset);
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
