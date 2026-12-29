/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_utils.hu>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "../ensemble_group_blend.hpp"
#include "cuda_ensemble_common.cuh"
#include "cuda_ensemble_selector.hpp"

namespace Falcata {
namespace {

using cuda_ensemble_detail::AtomicAddDouble;
using cuda_ensemble_detail::AtomicMaxNonNegDouble;
using cuda_ensemble_detail::BlockReduceSum;
using cuda_ensemble_detail::DeviceInputView;
using cuda_ensemble_detail::DeviceOutputView;
using cuda_ensemble_detail::kBlockThreads;
using cuda_ensemble_detail::ResolveEnsembleCudaDevice;
using cuda_ensemble_detail::RunValidationGPU;
using cuda_ensemble_detail::ScopedCudaDevice;
using cuda_ensemble_detail::ScopedDeviceBuf;
using cuda_ensemble_detail::ValidationStatsDev;

// Gather first positive-weight row per fold as reference values ref[f, c] (zero cancellation on constant/shifted cols).
__global__ void GatherFoldMemberRefsKernel(const double* __restrict__ X,
                                           int64_t M,
                                           const int* __restrict__ col_idx,
                                           int C,
                                           const int64_t* __restrict__ first_row_of_fold,
                                           int n_folds,
                                           double* __restrict__ ref_fc) {
  const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_folds * C) return;
  const int f = idx / C;
  const int c = idx % C;
  const int64_t r = first_row_of_fold[f];
  ref_fc[idx] = (r >= 0) ? X[r * M + static_cast<int64_t>(col_idx[c])] : 0.0;
}

// Pass 1 (pass == 0): accumulate weighted shift sum_w*(x - ref) and max_abs per (fold, active_col),
// using per-fold weight normalization inv_fold_max_w[f] so held-out fold weights never perturb training folds
// and extreme weights (up to ~5e307) cannot overflow products.
// Pass 2 (pass == 1): accumulate weighted residual sum_w*(x - mean1) and sum_w*(x - mean1)^2 per (fold, active_col).
// 2-D grid: blockIdx.y = column tile (32 cols per block), blockIdx.x = row blocks -> coalesced global reads!
__global__ void MemberMomentsTiledKernel(const double* __restrict__ X,
                                         const double* __restrict__ sw,
                                         const uint8_t* __restrict__ fold_ids,
                                         const int* __restrict__ fold_slot,
                                         const double* __restrict__ fold_max_w,
                                         int64_t n_rows,
                                         int64_t M,
                                         const int* __restrict__ col_idx,
                                         int C,
                                         int n_folds,
                                         const double* __restrict__ center_fc,
                                         int pass,
                                         double* __restrict__ out_sd_fc,
                                         double* __restrict__ out_sdd_fc,
                                         double* __restrict__ out_max_abs_fc) {
  // 8 warps x 32 lanes: lane covers column within tile, warp strides rows.
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int num_warps = blockDim.x >> 5;
  const int c = static_cast<int>(blockIdx.y) * 32 + lane;
  const int col_m = (c < C) ? col_idx[c] : 0;

  // Fast register-only path for small fold counts (n_folds <= 8): ZERO atomics in the row loop!
  if (n_folds <= 8) {
    double acc_sd[8];
    double acc_aux[8];
    double ref[8];
    double mw[8];
    for (int f = 0; f < n_folds; ++f) {
      acc_sd[f] = 0.0;
      acc_aux[f] = 0.0;
      ref[f] = (c < C) ? center_fc[f * C + c] : 0.0;
      mw[f] = fold_max_w[f];
    }
    const int64_t r_start = static_cast<int64_t>(blockIdx.x) * num_warps + wid;
    const int64_t r_step = static_cast<int64_t>(gridDim.x) * num_warps;
    for (int64_t i = r_start; i < n_rows; i += r_step) {
      const double w_raw = (sw != nullptr) ? sw[i] : 1.0;
      if (w_raw <= 0.0) continue;
      const int f = (fold_ids != nullptr) ? fold_slot[fold_ids[i]] : 0;
      if (c < C) {
        const double w = w_raw / mw[f];
        const double v = X[i * M + col_m];
        const double d = v - ref[f];
        const double wd = w * d;
        acc_sd[f] += wd;
        if (pass == 0) {
          const double av = fabs(v);
          if (av > acc_aux[f]) acc_aux[f] = av;
        } else {
          acc_aux[f] += wd * d;
        }
      }
    }
    __shared__ double s_sd[8][32];
    __shared__ double s_aux[8][32];
    for (int f = 0; f < n_folds; ++f) {
      s_sd[wid][lane] = acc_sd[f];
      s_aux[wid][lane] = acc_aux[f];
      __syncthreads();
      if (wid == 0 && c < C) {
        double tot_sd = 0.0;
        double tot_aux = 0.0;
        for (int w = 0; w < num_warps; ++w) {
          tot_sd += s_sd[w][lane];
          if (pass == 0) {
            if (s_aux[w][lane] > tot_aux) tot_aux = s_aux[w][lane];
          } else {
            tot_aux += s_aux[w][lane];
          }
        }
        if (tot_sd != 0.0) AtomicAddDouble(&out_sd_fc[f * C + c], tot_sd);
        if (pass == 0) {
          if (tot_aux > 0.0) AtomicMaxNonNegDouble(&out_max_abs_fc[f * C + c], tot_aux);
        } else {
          if (tot_aux != 0.0) AtomicAddDouble(&out_sdd_fc[f * C + c], tot_aux);
        }
      }
      __syncthreads();
    }
    return;
  }

  // Multi-fold path: when n_folds <= 16, accumulate per-block in shared memory [n_folds][32] (zero global contention!).
  // For n_folds > 16, flush warp sums directly via atomics.
  extern __shared__ double smem_dyn[];
  const bool use_smem = (n_folds <= 16);
  double* sm_sd = smem_dyn;
  double* sm_aux = smem_dyn + n_folds * 32;
  if (use_smem) {
    for (int idx = threadIdx.x; idx < n_folds * 32; idx += blockDim.x) {
      sm_sd[idx] = 0.0;
      sm_aux[idx] = 0.0;
    }
    __syncthreads();
  }

  const int64_t r_start = static_cast<int64_t>(blockIdx.x) * num_warps + wid;
  const int64_t r_step = static_cast<int64_t>(gridDim.x) * num_warps;
  for (int64_t i = r_start; i < n_rows; i += r_step) {
    const double w_raw = (sw != nullptr) ? sw[i] : 1.0;
    if (w_raw <= 0.0) continue;
    const int f = (fold_ids != nullptr) ? fold_slot[fold_ids[i]] : 0;
    if (c < C) {
      const double w = w_raw / fold_max_w[f];
      const double v = X[i * M + col_m];
      const double d = v - center_fc[f * C + c];
      const double wd = w * d;
      if (use_smem) {
        AtomicAddDouble(&sm_sd[f * 32 + lane], wd);
        if (pass == 0) {
          AtomicMaxNonNegDouble(&sm_aux[f * 32 + lane], fabs(v));
        } else {
          AtomicAddDouble(&sm_aux[f * 32 + lane], wd * d);
        }
      } else {
        AtomicAddDouble(&out_sd_fc[f * C + c], wd);
        if (pass == 0) {
          AtomicMaxNonNegDouble(&out_max_abs_fc[f * C + c], fabs(v));
        } else {
          AtomicAddDouble(&out_sdd_fc[f * C + c], wd * d);
        }
      }
    }
  }
  if (use_smem) {
    __syncthreads();
    for (int idx = threadIdx.x; idx < n_folds * 32; idx += blockDim.x) {
      const int f = idx >> 5;
      const int ln = idx & 31;
      const int cc = static_cast<int>(blockIdx.y) * 32 + ln;
      if (cc < C) {
        const double sd_v = sm_sd[idx];
        const double aux_v = sm_aux[idx];
        if (sd_v != 0.0) AtomicAddDouble(&out_sd_fc[f * C + cc], sd_v);
        if (pass == 0) {
          if (aux_v > 0.0) AtomicMaxNonNegDouble(&out_max_abs_fc[f * C + cc], aux_v);
        } else {
          if (aux_v != 0.0) AtomicAddDouble(&out_sdd_fc[f * C + cc], aux_v);
        }
      }
    }
  }
}

// Compute first-row group mean reference ref[s, g] for either:
//  - !standardize_members: slots are folds f in [0, n_folds), using coef[0], center[0]
//  - standardize_members:  slots are splits s in [0, n_splits), using coef[s], center[s]
__global__ void GatherGroupRefsKernel(const double* __restrict__ X,
                                      int64_t M,
                                      const int* __restrict__ col_idx,
                                      const int* __restrict__ group_begin,
                                      int A,
                                      int C,
                                      const double* __restrict__ coef_sc,
                                      const double* __restrict__ center_sc,
                                      const int64_t* __restrict__ first_row_of_slot,
                                      int n_slots,
                                      int per_split_coef,
                                      double* __restrict__ ref_sg) {
  const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_slots * A) return;
  const int slot = idx / A;
  const int g = idx % A;
  const int64_t r = first_row_of_slot[slot];
  if (r < 0) {
    ref_sg[idx] = 0.0;
    return;
  }
  const int cs = (per_split_coef != 0) ? slot : 0;
  const double* a = coef_sc + cs * C;
  const double* m = center_sc + cs * C;
  const double* row = X + r * M;
  double acc = 0.0;
  for (int c = group_begin[g]; c < group_begin[g + 1]; ++c) {
    acc += a[c] * (row[col_idx[c]] - m[c]);
  }
  ref_sg[idx] = acc;
}

// Group moments kernel:
// When per_split_coef == 0 (!standardize_members):
//   each row contributes to its own fold slot f = fold_slot[fold_ids[i]], using coef[0], center[0].
// When per_split_coef == 1 (standardize_members):
//   each row contributes to every split s in [0, n_splits) with s != skip_split (where skip_split = f + 1 if fold_ids else -1).
// Grid: blockIdx.y = group g in [0, A), blockIdx.x = row blocks.
__global__ void GroupMomentsKernel(const double* __restrict__ X,
                                   const double* __restrict__ sw,
                                   const uint8_t* __restrict__ fold_ids,
                                   const int* __restrict__ fold_slot,
                                   const double* __restrict__ slot_max_w,
                                   int64_t n_rows,
                                   int64_t M,
                                   const int* __restrict__ col_idx,
                                   const int* __restrict__ group_begin,
                                   int C,
                                   int A,
                                   const double* __restrict__ coef_sc,
                                   const double* __restrict__ center_sc,
                                   int n_slots,
                                   int per_split_coef,
                                   const double* __restrict__ ref_sg,
                                   int pass,
                                   double* __restrict__ out_sd_sg,
                                   double* __restrict__ out_sdd_sg) {
  const int g = static_cast<int>(blockIdx.y);
  if (g >= A) return;
  const int c0 = group_begin[g];
  const int c1 = group_begin[g + 1];

  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  // Fast register-only path for n_slots <= 8: zero shared-memory atomics per row and single read of X per row!
  if (n_slots <= 8) {
    double loc_sd[8];
    double loc_sdd[8];
    double ref_loc[8];
    double mw[8];
    for (int s = 0; s < n_slots; ++s) {
      loc_sd[s] = 0.0;
      loc_sdd[s] = 0.0;
      ref_loc[s] = ref_sg[s * A + g];
      mw[s] = slot_max_w[s];
    }
    if (per_split_coef == 0) {
      const double* a0 = coef_sc;
      const double* m0 = center_sc;
      for (int64_t i = tid; i < n_rows; i += stride) {
        const double w_raw = (sw != nullptr) ? sw[i] : 1.0;
        if (w_raw <= 0.0) continue;
        const int f = (fold_ids != nullptr) ? fold_slot[fold_ids[i]] : 0;
        const double w = w_raw / mw[f];
        const double* row = X + i * M;
        double u = 0.0;
        for (int c = c0; c < c1; ++c) {
          u += a0[c] * (row[col_idx[c]] - m0[c]);
        }
        const double d = u - ref_loc[f];
        const double wd = w * d;
        loc_sd[f] += wd;
        if (pass != 0) loc_sdd[f] += wd * d;
      }
    } else {
      for (int64_t i = tid; i < n_rows; i += stride) {
        const double w_raw = (sw != nullptr) ? sw[i] : 1.0;
        if (w_raw <= 0.0) continue;
        const int skip = (fold_ids != nullptr) ? (fold_slot[fold_ids[i]] + 1) : -1;
        const double* row = X + i * M;
        double u_s[8];
        for (int s = 0; s < n_slots; ++s) u_s[s] = 0.0;
        // Read each member element ONCE per row and accumulate into all active splits!
        for (int c = c0; c < c1; ++c) {
          const double v = row[col_idx[c]];
          for (int s = 0; s < n_slots; ++s) {
            if (s != skip) {
              u_s[s] += coef_sc[s * C + c] * (v - center_sc[s * C + c]);
            }
          }
        }
        for (int s = 0; s < n_slots; ++s) {
          if (s == skip) continue;
          const double w = w_raw / mw[s];
          const double d = u_s[s] - ref_loc[s];
          const double wd = w * d;
          loc_sd[s] += wd;
          if (pass != 0) loc_sdd[s] += wd * d;
        }
      }
    }
    __shared__ double s_red[8];
    for (int s = 0; s < n_slots; ++s) {
      const double b_sd = BlockReduceSum(loc_sd[s], s_red);
      if (threadIdx.x == 0 && b_sd != 0.0) AtomicAddDouble(&out_sd_sg[s * A + g], b_sd);
      if (pass != 0) {
        __syncthreads();
        const double b_sdd = BlockReduceSum(loc_sdd[s], s_red);
        if (threadIdx.x == 0 && b_sdd != 0.0) AtomicAddDouble(&out_sdd_sg[s * A + g], b_sdd);
      }
      __syncthreads();
    }
    return;
  }

  extern __shared__ double smem[];
  const bool use_smem = (n_slots <= 64);
  double* sm_sd = smem;
  double* sm_sdd = smem + n_slots;
  if (use_smem) {
    for (int s = threadIdx.x; s < n_slots; s += blockDim.x) {
      sm_sd[s] = 0.0;
      if (pass != 0) sm_sdd[s] = 0.0;
    }
    __syncthreads();
  }

  if (per_split_coef == 0) {
    const double* a0 = coef_sc;
    const double* m0 = center_sc;
    for (int64_t i = tid; i < n_rows; i += stride) {
      const double w_raw = (sw != nullptr) ? sw[i] : 1.0;
      if (w_raw <= 0.0) continue;
      const int f = (fold_ids != nullptr) ? fold_slot[fold_ids[i]] : 0;
      const double w = w_raw / slot_max_w[f];
      const double* row = X + i * M;
      double u = 0.0;
      for (int c = c0; c < c1; ++c) {
        u += a0[c] * (row[col_idx[c]] - m0[c]);
      }
      const double d = u - ref_sg[f * A + g];
      const double wd = w * d;
      if (use_smem) {
        AtomicAddDouble(&sm_sd[f], wd);
        if (pass != 0) AtomicAddDouble(&sm_sdd[f], wd * d);
      } else {
        AtomicAddDouble(&out_sd_sg[f * A + g], wd);
        if (pass != 0) AtomicAddDouble(&out_sdd_sg[f * A + g], wd * d);
      }
    }
  } else {
    for (int64_t i = tid; i < n_rows; i += stride) {
      const double w_raw = (sw != nullptr) ? sw[i] : 1.0;
      if (w_raw <= 0.0) continue;
      const int skip = (fold_ids != nullptr) ? (fold_slot[fold_ids[i]] + 1) : -1;
      const double* row = X + i * M;
      for (int s = 0; s < n_slots; ++s) {
        if (s == skip) continue;
        const double w = w_raw / slot_max_w[s];
        const double* a = coef_sc + s * C;
        const double* m = center_sc + s * C;
        double u = 0.0;
        for (int c = c0; c < c1; ++c) {
          u += a[c] * (row[col_idx[c]] - m[c]);
        }
        const double d = u - ref_sg[s * A + g];
        const double wd = w * d;
        if (use_smem) {
          AtomicAddDouble(&sm_sd[s], wd);
          if (pass != 0) AtomicAddDouble(&sm_sdd[s], wd * d);
        } else {
          AtomicAddDouble(&out_sd_sg[s * A + g], wd);
          if (pass != 0) AtomicAddDouble(&out_sdd_sg[s * A + g], wd * d);
        }
      }
    }
  }

  if (use_smem) {
    __syncthreads();
    for (int s = threadIdx.x; s < n_slots; s += blockDim.x) {
      if (sm_sd[s] != 0.0) AtomicAddDouble(&out_sd_sg[s * A + g], sm_sd[s]);
      if (pass != 0 && sm_sdd[s] != 0.0) AtomicAddDouble(&out_sdd_sg[s * A + g], sm_sdd[s]);
    }
  }
}

__global__ void GroupBlendPredictAndLossKernel(const double* __restrict__ X,
                                               const double* __restrict__ y,
                                               const double* __restrict__ sw,
                                               const uint8_t* __restrict__ fold_ids,
                                               const int* __restrict__ fold_slot,
                                               int64_t n_rows,
                                               int64_t M,
                                               const int* __restrict__ col_idx,
                                               int C,
                                               const double* __restrict__ flat_sc,
                                               const double* __restrict__ bias_s,
                                               double max_weight,
                                               double* __restrict__ out_pred,
                                               double* __restrict__ out_loss_weight) {
  __shared__ double s_loss[8];
  __shared__ double s_w[8];

  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int num_warps = blockDim.x >> 5;
  double loc_loss = 0.0;
  double loc_w = 0.0;

  if (C >= 16) {
    // Warp-per-row: 32 lanes coalesce row[col_idx[c]] across columns at full HBM bandwidth!
    const int64_t w_global = static_cast<int64_t>(blockIdx.x) * num_warps + wid;
    const int64_t w_stride = static_cast<int64_t>(gridDim.x) * num_warps;
    for (int64_t i = w_global; i < n_rows; i += w_stride) {
      const int s = (fold_ids != nullptr) ? (fold_slot[fold_ids[i]] + 1) : 0;
      const double* row = X + i * M;
      const double* w = flat_sc + s * C;
      double part = 0.0;
      for (int c = lane; c < C; c += 32) {
        part += row[col_idx[c]] * w[c];
      }
      const double acc = bias_s[s] + cuda_ensemble_detail::WarpReduceSum(part);
      if (lane == 0) {
        if (out_pred != nullptr) out_pred[i] = acc;
        if (y != nullptr && out_loss_weight != nullptr) {
          const double wi = ((sw != nullptr) ? sw[i] : 1.0) / max_weight;
          const double diff = acc - y[i];
          if (wi > 0.0) loc_loss += wi * diff * diff;
          loc_w += wi;
        }
      }
    }
  } else {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = tid; i < n_rows; i += stride) {
      const int s = (fold_ids != nullptr) ? (fold_slot[fold_ids[i]] + 1) : 0;
      const double* row = X + i * M;
      const double* w = flat_sc + s * C;
      double acc = bias_s[s];
      for (int c = 0; c < C; ++c) {
        acc += row[col_idx[c]] * w[c];
      }
      if (out_pred != nullptr) out_pred[i] = acc;
      if (y != nullptr && out_loss_weight != nullptr) {
        const double wi = ((sw != nullptr) ? sw[i] : 1.0) / max_weight;
        const double diff = acc - y[i];
        if (wi > 0.0) loc_loss += wi * diff * diff;
        loc_w += wi;
      }
    }
  }

  if (y != nullptr && out_loss_weight != nullptr) {
    const double bl = BlockReduceSum(loc_loss, s_loss);
    const double bw = BlockReduceSum(loc_w, s_w);
    if (threadIdx.x == 0) {
      AtomicAddDouble(&out_loss_weight[0], bl);
      AtomicAddDouble(&out_loss_weight[1], bw);
    }
  }
}

}  // namespace

void FitGroupBalancedBlendCUDA(
    const double* oof_raw,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_candidates,
    const int* member_candidates,
    const int* member_groups,
    const double* member_weights,
    int num_members,
    const double* group_weights,
    int num_groups,
    bool standardize_members,
    bool standardize_groups,
    int device_id,
    double* out_weights,
    double* out_intercept,
    double* out_oof_pred,
    double* out_oof_loss) {
  static const char* kName = "FLC_EnsembleFitGroupBalancedBlendCUDA";
  CHECK_NOTNULL(oof_raw);
  CHECK_NOTNULL(member_candidates);
  CHECK_NOTNULL(member_groups);
  CHECK_NOTNULL(out_weights);
  CHECK_NOTNULL(out_intercept);
  if (n_rows <= 0 || n_candidates <= 0 || num_members <= 0 || num_groups <= 0) {
    Log::Fatal("%s: n_rows (%" PRId64 "), n_candidates (%d), num_members (%d) and num_groups (%d) must be > 0",
               kName, n_rows, n_candidates, num_members, num_groups);
  }
  const size_t M = static_cast<size_t>(n_candidates);
  const size_t G = static_cast<size_t>(num_groups);

  // 1. Validate group/member mapping on host (tiny O(M + G)).
  std::vector<int> group_of(M, -2);
  std::vector<double> share(M, 0.0);
  std::vector<int> group_size(G, 0);
  std::vector<double> group_sum(G, 0.0);
  for (int m = 0; m < num_members; ++m) {
    const int c = member_candidates[m];
    const int g = member_groups[m];
    if (c < 0 || c >= n_candidates) {
      Log::Fatal("%s: member_candidates[%d]=%d is not a candidate in [0, %d)", kName, m, c, n_candidates);
    }
    if (g < -1 || g >= num_groups) {
      Log::Fatal("%s: member_groups[%d]=%d must be -1 (excluded) or in [0, %d)", kName, m, g, num_groups);
    }
    if (group_of[static_cast<size_t>(c)] != -2) {
      Log::Fatal("%s: candidate %d is listed more than once", kName, c);
    }
    group_of[static_cast<size_t>(c)] = g;
    const double mw = member_weights != nullptr ? member_weights[m] : 1.0;
    if (!std::isfinite(mw) || mw < 0.0) {
      Log::Fatal("%s: member_weights[%d] must be finite and >= 0", kName, m);
    }
    if (g < 0) continue;
    share[static_cast<size_t>(c)] = mw;
    group_sum[static_cast<size_t>(g)] += mw;
    ++group_size[static_cast<size_t>(g)];
  }
  for (size_t j = 0; j < M; ++j) {
    if (group_of[j] == -2) {
      Log::Fatal("%s: candidate %d has no group; assign it or exclude it with group -1", kName, static_cast<int>(j));
    }
  }
  std::vector<double> mass(G, 1.0);
  double mass_sum = 0.0;
  for (size_t g = 0; g < G; ++g) {
    if (group_size[g] == 0) Log::Fatal("%s: group %d has no members", kName, static_cast<int>(g));
    if (group_weights != nullptr) mass[g] = group_weights[g];
    if (!std::isfinite(mass[g]) || mass[g] < 0.0) {
      Log::Fatal("%s: group_weights[%d] must be finite and >= 0", kName, static_cast<int>(g));
    }
    if (mass[g] > 0.0 && !(group_sum[g] > 0.0 && std::isfinite(group_sum[g]))) {
      Log::Fatal("%s: the member weights of group %d must have a finite sum > 0", kName, static_cast<int>(g));
    }
    mass_sum += mass[g];
  }
  if (!(mass_sum > 0.0) || !std::isfinite(mass_sum)) {
    Log::Fatal("%s: group_weights must have a finite sum > 0", kName);
  }

  // 2. Resolve CUDA device and bind inputs (zero-copy for device pointers, upload for host pointers).
  const int dev = ResolveEnsembleCudaDevice(
      kName, device_id,
      {{oof_raw, "oof_raw"}, {y, "y"}, {sample_weight, "sample_weight"},
       {fold_ids, "fold_ids"}, {out_oof_pred, "out_oof_pred"}});
  ScopedCudaDevice dev_guard(dev);
  CheckCUDADeviceSupportsThisBuild(dev);

  DeviceInputView<double> d_X, d_y, d_sw;
  DeviceInputView<uint8_t> d_fids;
  DeviceOutputView<double> d_oof_pred;
  d_X.Bind(kName, oof_raw, static_cast<size_t>(n_rows) * M, "oof_raw");
  d_y.Bind(kName, y, static_cast<size_t>(n_rows), "y");
  d_sw.Bind(kName, sample_weight, static_cast<size_t>(n_rows), "sample_weight");
  d_fids.Bind(kName, fold_ids, static_cast<size_t>(n_rows), "fold_ids");
  d_oof_pred.Bind(kName, out_oof_pred, static_cast<size_t>(n_rows), "out_oof_pred");

  // 3. Validate all inputs and discover folds in one GPU pass.
  const ValidationStatsDev stats = RunValidationGPU(
      kName, d_X.ptr, d_y.ptr, d_sw.ptr, d_fids.ptr, n_rows, static_cast<int64_t>(M),
      /*check_x=*/true, /*check_soft=*/false, /*n_classes=*/0, nullptr);
  const double max_weight = (sample_weight != nullptr && stats.max_w > 0.0) ? stats.max_w : 1.0;

  // Compact active candidates ordered by group.
  std::vector<int> col;
  std::vector<size_t> col_group, group_id;
  std::vector<int> group_begin(1, 0);
  std::vector<double> col_share;
  std::vector<std::vector<int>> group_cols(G);
  for (size_t j = 0; j < M; ++j) {
    if (group_of[j] >= 0 && share[j] > 0.0) group_cols[static_cast<size_t>(group_of[j])].push_back(static_cast<int>(j));
  }
  for (size_t g = 0; g < G; ++g) {
    if (mass[g] <= 0.0) continue;
    for (const int j : group_cols[g]) {
      col.push_back(j);
      col_group.push_back(group_id.size());
      col_share.push_back(share[static_cast<size_t>(j)] / group_sum[g]);
    }
    group_id.push_back(g);
    group_begin.push_back(static_cast<int>(col.size()));
  }
  const size_t C = col.size();
  const size_t A = group_id.size();

  // Map fold IDs to compact slots 0..n_folds-1.
  std::vector<int> fold_slot(256, 0);
  std::vector<int> slot_fold;
  std::vector<double> fold_w;
  std::vector<double> fold_max_w;
  std::vector<int64_t> fold_first_row;
  if (fold_ids != nullptr) {
    for (int f = 0; f < 256; ++f) {
      if (stats.seen_folds[f] == 0u) continue;
      fold_slot[static_cast<size_t>(f)] = static_cast<int>(slot_fold.size());
      slot_fold.push_back(f);
      fold_w.push_back(stats.fold_weight[f]);
      fold_max_w.push_back(stats.fold_max_w[f] > 0.0 ? stats.fold_max_w[f] : 1.0);
      fold_first_row.push_back(stats.fold_first_row[f] != ULLONG_MAX ? static_cast<int64_t>(stats.fold_first_row[f]) : -1);
    }
  } else {
    slot_fold.push_back(-1);
    fold_w.push_back(stats.fold_weight[0]);
    fold_max_w.push_back(stats.fold_max_w[0] > 0.0 ? stats.fold_max_w[0] : 1.0);
    fold_first_row.push_back(stats.fold_first_row[0] != ULLONG_MAX ? static_cast<int64_t>(stats.fold_first_row[0]) : -1);
  }
  const int n_folds = static_cast<int>(slot_fold.size());
  const int n_splits = (fold_ids != nullptr) ? (n_folds + 1) : 1;
  const size_t S = static_cast<size_t>(n_splits);

  if (fold_ids != nullptr) {
    for (int f = 0; f < n_folds; ++f) {
      double train_w = 0.0;
      for (int o = 0; o < n_folds; ++o) {
        if (o != f) train_w += fold_w[static_cast<size_t>(o)];
      }
      if (!(train_w > 0.0)) {
        Log::Fatal("%s: fold %d has no training rows with positive weight", kName, slot_fold[static_cast<size_t>(f)]);
      }
    }
  }

  // Upload tiny metadata tables to device.
  ScopedDeviceBuf d_col, d_group_begin, d_fold_slot;
  d_col.Allocate(C * sizeof(int));
  d_group_begin.Allocate(group_begin.size() * sizeof(int));
  d_fold_slot.Allocate(256 * sizeof(int));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(d_col.ptr, col.data(), C * sizeof(int), cudaMemcpyHostToDevice));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(d_group_begin.ptr, group_begin.data(), group_begin.size() * sizeof(int), cudaMemcpyHostToDevice));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(d_fold_slot.ptr, fold_slot.data(), 256 * sizeof(int), cudaMemcpyHostToDevice));

  // Merge per-fold moments into split moments using relative fold weights per split so extreme weights never overflow.
  const auto merge_split_moments = [&](const std::vector<detail::BlendMoments>& by_fold, size_t n_cols) {
    std::vector<detail::BlendMoments> out(S, detail::BlendMoments(n_cols));
    for (size_t s = 0; s < S; ++s) {
      double max_fw = 0.0;
      for (int f = 0; f < n_folds; ++f) {
        if (f != static_cast<int>(s) - 1 && by_fold[static_cast<size_t>(f)].weight > max_fw) {
          max_fw = by_fold[static_cast<size_t>(f)].weight;
        }
      }
      const double scale = (max_fw > 0.0) ? (1.0 / max_fw) : 1.0;
      for (int f = 0; f < n_folds; ++f) {
        if (f == static_cast<int>(s) - 1) continue;
        const auto& src = by_fold[static_cast<size_t>(f)];
        if (src.weight <= 0.0) continue;
        detail::BlendMoments scaled(n_cols);
        scaled.weight = src.weight * scale;
        scaled.mean = src.mean;
        scaled.max_abs = src.max_abs;
        for (size_t j = 0; j < n_cols; ++j) {
          scaled.m2[j] = src.m2[j] * scale;
        }
        out[s].Merge(scaled);
      }
    }
    return out;
  };

  const double kEps = std::numeric_limits<double>::epsilon();
  int n_constant = 0;
  const auto inverse_std = [&](double m2, double weight, double noise, double magnitude, int split) {
    const double sd = std::sqrt(m2 / weight);
    if (!std::isfinite(sd)) Log::Fatal("%s: predictions are too large to standardize", kName);
    if (sd <= noise) {
      if (magnitude > 0.0 && magnitude < 1e-140) Log::Fatal("%s: predictions are too small to standardize", kName);
      if (split == 0) ++n_constant;
      return 0.0;
    }
    const double inv = 1.0 / sd;
    if (!std::isfinite(inv)) Log::Fatal("%s: predictions are too small to standardize", kName);
    return inv;
  };

  std::vector<std::vector<double>> coef(S, col_share);
  std::vector<std::vector<double>> center(S, std::vector<double>(C, 0.0));
  std::vector<std::vector<double>> term_scale(S, std::vector<double>(A, 0.0));

  // 4. Member moments on GPU (2 coalesced passes over X, zero N*M host copy!).
  if (standardize_members || standardize_groups) {
    ScopedDeviceBuf d_fold_mw, d_first_row, d_center_fc, d_sd_fc, d_sdd_fc, d_max_abs_fc;
    d_fold_mw.Allocate(static_cast<size_t>(n_folds) * sizeof(double));
    d_first_row.Allocate(static_cast<size_t>(n_folds) * sizeof(int64_t));
    d_center_fc.Allocate(static_cast<size_t>(n_folds) * C * sizeof(double));
    d_sd_fc.Allocate(static_cast<size_t>(n_folds) * C * sizeof(double));
    d_sdd_fc.Allocate(static_cast<size_t>(n_folds) * C * sizeof(double));
    d_max_abs_fc.Allocate(static_cast<size_t>(n_folds) * C * sizeof(double));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_fold_mw.ptr, fold_max_w.data(), fold_max_w.size() * sizeof(double), cudaMemcpyHostToDevice));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_first_row.ptr, fold_first_row.data(), fold_first_row.size() * sizeof(int64_t), cudaMemcpyHostToDevice));

    // Gather fold reference values ref[f, c].
    const int n_fc = n_folds * static_cast<int>(C);
    GatherFoldMemberRefsKernel<<<(n_fc + 255) / 256, 256>>>(
        d_X.ptr, static_cast<int64_t>(M), d_col.As<int>(), static_cast<int>(C),
        d_first_row.As<int64_t>(), n_folds, d_center_fc.As<double>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    const unsigned int col_tiles = static_cast<unsigned int>((C + 31) / 32);
    const unsigned int row_blocks = static_cast<unsigned int>(
        std::min<int64_t>((n_rows + 7) / 8, std::max<int64_t>(1, 512 / std::max<unsigned int>(1u, col_tiles))));
    const dim3 grid(row_blocks, col_tiles);
    const size_t smem_bytes = (n_folds > 8 && n_folds <= 16) ? static_cast<size_t>(n_folds) * 32 * 2 * sizeof(double) : 0;

    // Pass 1: mean estimate & max_abs.
    CUDASUCCESS_OR_FATAL(cudaMemset(d_sd_fc.ptr, 0, static_cast<size_t>(n_fc) * sizeof(double)));
    CUDASUCCESS_OR_FATAL(cudaMemset(d_max_abs_fc.ptr, 0, static_cast<size_t>(n_fc) * sizeof(double)));
    MemberMomentsTiledKernel<<<grid, kBlockThreads, smem_bytes>>>(
        d_X.ptr, d_sw.ptr, d_fids.ptr, d_fold_slot.As<int>(), d_fold_mw.As<double>(),
        n_rows, static_cast<int64_t>(M), d_col.As<int>(), static_cast<int>(C), n_folds,
        d_center_fc.As<double>(), /*pass=*/0,
        d_sd_fc.As<double>(), d_sdd_fc.As<double>(), d_max_abs_fc.As<double>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    std::vector<double> h_ref(static_cast<size_t>(n_fc)), h_sd1(static_cast<size_t>(n_fc)), h_max_abs(static_cast<size_t>(n_fc));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(h_ref.data(), d_center_fc.ptr, h_ref.size() * sizeof(double), cudaMemcpyDeviceToHost));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(h_sd1.data(), d_sd_fc.ptr, h_sd1.size() * sizeof(double), cudaMemcpyDeviceToHost));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(h_max_abs.data(), d_max_abs_fc.ptr, h_max_abs.size() * sizeof(double), cudaMemcpyDeviceToHost));

    std::vector<double> h_mean1(static_cast<size_t>(n_fc), 0.0);
    for (int f = 0; f < n_folds; ++f) {
      const double w_scaled = fold_w[static_cast<size_t>(f)] / fold_max_w[static_cast<size_t>(f)];
      for (size_t c = 0; c < C; ++c) {
        const size_t idx = static_cast<size_t>(f) * C + c;
        h_mean1[idx] = (w_scaled > 0.0) ? (h_ref[idx] + h_sd1[idx] / w_scaled) : 0.0;
      }
    }
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_center_fc.ptr, h_mean1.data(), h_mean1.size() * sizeof(double), cudaMemcpyHostToDevice));

    // Pass 2: exact centered m2 & residual shift around mean1.
    CUDASUCCESS_OR_FATAL(cudaMemset(d_sd_fc.ptr, 0, static_cast<size_t>(n_fc) * sizeof(double)));
    CUDASUCCESS_OR_FATAL(cudaMemset(d_sdd_fc.ptr, 0, static_cast<size_t>(n_fc) * sizeof(double)));
    MemberMomentsTiledKernel<<<grid, kBlockThreads, smem_bytes>>>(
        d_X.ptr, d_sw.ptr, d_fids.ptr, d_fold_slot.As<int>(), d_fold_mw.As<double>(),
        n_rows, static_cast<int64_t>(M), d_col.As<int>(), static_cast<int>(C), n_folds,
        d_center_fc.As<double>(), /*pass=*/1,
        d_sd_fc.As<double>(), d_sdd_fc.As<double>(), d_max_abs_fc.As<double>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    std::vector<double> h_sd2(static_cast<size_t>(n_fc)), h_sdd2(static_cast<size_t>(n_fc));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(h_sd2.data(), d_sd_fc.ptr, h_sd2.size() * sizeof(double), cudaMemcpyDeviceToHost));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(h_sdd2.data(), d_sdd_fc.ptr, h_sdd2.size() * sizeof(double), cudaMemcpyDeviceToHost));

    std::vector<detail::BlendMoments> by_fold(static_cast<size_t>(n_folds), detail::BlendMoments(C));
    for (int f = 0; f < n_folds; ++f) {
      auto& bm = by_fold[static_cast<size_t>(f)];
      bm.weight = fold_w[static_cast<size_t>(f)];
      const double mw = fold_max_w[static_cast<size_t>(f)];
      const double w_scaled = bm.weight / mw;
      if (w_scaled <= 0.0) continue;
      for (size_t c = 0; c < C; ++c) {
        const size_t idx = static_cast<size_t>(f) * C + c;
        const double shift = h_sd2[idx] / w_scaled;
        bm.mean[c] = h_mean1[idx] + shift;
        const double m2_scaled = h_sdd2[idx] - h_sd2[idx] * shift;
        const double m2_clamped = (m2_scaled < 0.0) ? 0.0 : m2_scaled;
        bm.m2[c] = m2_clamped * mw;
        bm.max_abs[c] = h_max_abs[idx];
      }
    }

    const auto moments = merge_split_moments(by_fold, C);
    for (size_t s = 0; s < S; ++s) {
      for (size_t c = 0; c < C; ++c) {
        if (standardize_members) {
          coef[s][c] *= inverse_std(moments[s].m2[c], moments[s].weight, 8.0 * kEps * moments[s].max_abs[c],
                                    moments[s].max_abs[c], static_cast<int>(s));
          center[s][c] = moments[s].mean[c];
        }
        term_scale[s][col_group[c]] += std::fabs(coef[s][c]) * moments[s].max_abs[c];
      }
    }
  }

  // 5. Group moments on GPU (2 passes over X, zero N*M host copy!).
  std::vector<std::vector<double>> group_mean(S, std::vector<double>(A, 0.0));
  std::vector<std::vector<double>> group_scale(S, std::vector<double>(A, 1.0));
  if (standardize_groups) {
    const int n_slots = standardize_members ? n_splits : n_folds;
    const int per_split_coef = standardize_members ? 1 : 0;

    std::vector<double> flat_coef(S * C), flat_center(S * C);
    for (size_t s = 0; s < S; ++s) {
      std::copy(coef[s].begin(), coef[s].end(), flat_coef.data() + s * C);
      std::copy(center[s].begin(), center[s].end(), flat_center.data() + s * C);
    }

    std::vector<double> slot_w(static_cast<size_t>(n_slots), 0.0);
    std::vector<double> slot_max_w(static_cast<size_t>(n_slots), 1.0);
    std::vector<int64_t> slot_first_row(static_cast<size_t>(n_slots), -1);
    if (!standardize_members) {
      for (int f = 0; f < n_folds; ++f) {
        slot_w[static_cast<size_t>(f)] = fold_w[static_cast<size_t>(f)];
        slot_max_w[static_cast<size_t>(f)] = fold_max_w[static_cast<size_t>(f)];
        slot_first_row[static_cast<size_t>(f)] = fold_first_row[static_cast<size_t>(f)];
      }
    } else {
      for (int s = 0; s < n_splits; ++s) {
        double sw_tot = 0.0;
        double smw = 0.0;
        int64_t first_r = -1;
        for (int f = 0; f < n_folds; ++f) {
          if (f == s - 1) continue;
          if (fold_w[static_cast<size_t>(f)] > 0.0) {
            sw_tot += fold_w[static_cast<size_t>(f)];
            if (fold_max_w[static_cast<size_t>(f)] > smw) smw = fold_max_w[static_cast<size_t>(f)];
            if (fold_first_row[static_cast<size_t>(f)] >= 0 &&
                (first_r < 0 || fold_first_row[static_cast<size_t>(f)] < first_r)) {
              first_r = fold_first_row[static_cast<size_t>(f)];
            }
          }
        }
        slot_w[static_cast<size_t>(s)] = sw_tot;
        slot_max_w[static_cast<size_t>(s)] = (smw > 0.0) ? smw : 1.0;
        slot_first_row[static_cast<size_t>(s)] = first_r;
      }
    }

    const int n_sa = n_slots * static_cast<int>(A);
    ScopedDeviceBuf d_coef, d_center, d_slot_mw, d_slot_first, d_ref_sg, d_sd_sg, d_sdd_sg;
    d_coef.Allocate(flat_coef.size() * sizeof(double));
    d_center.Allocate(flat_center.size() * sizeof(double));
    d_slot_mw.Allocate(slot_max_w.size() * sizeof(double));
    d_slot_first.Allocate(slot_first_row.size() * sizeof(int64_t));
    d_ref_sg.Allocate(static_cast<size_t>(n_sa) * sizeof(double));
    d_sd_sg.Allocate(static_cast<size_t>(n_sa) * sizeof(double));
    d_sdd_sg.Allocate(static_cast<size_t>(n_sa) * sizeof(double));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_coef.ptr, flat_coef.data(), flat_coef.size() * sizeof(double), cudaMemcpyHostToDevice));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_center.ptr, flat_center.data(), flat_center.size() * sizeof(double), cudaMemcpyHostToDevice));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_slot_mw.ptr, slot_max_w.data(), slot_max_w.size() * sizeof(double), cudaMemcpyHostToDevice));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_slot_first.ptr, slot_first_row.data(), slot_first_row.size() * sizeof(int64_t), cudaMemcpyHostToDevice));

    GatherGroupRefsKernel<<<(n_sa + 255) / 256, 256>>>(
        d_X.ptr, static_cast<int64_t>(M), d_col.As<int>(), d_group_begin.As<int>(),
        static_cast<int>(A), static_cast<int>(C), d_coef.As<double>(), d_center.As<double>(),
        d_slot_first.As<int64_t>(), n_slots, per_split_coef, d_ref_sg.As<double>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    const unsigned int row_blocks = static_cast<unsigned int>(
        std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads,
                          std::max<int64_t>(1, 1024 / std::max<size_t>(1, A))));
    const dim3 grid(row_blocks, static_cast<unsigned int>(A));
    const size_t smem_p1 = (n_slots > 8 && n_slots <= 64) ? static_cast<size_t>(n_slots) * sizeof(double) : 0;
    const size_t smem_p2 = (n_slots > 8 && n_slots <= 64) ? static_cast<size_t>(n_slots) * 2 * sizeof(double) : 0;

    // Pass 1: mean estimate.
    CUDASUCCESS_OR_FATAL(cudaMemset(d_sd_sg.ptr, 0, static_cast<size_t>(n_sa) * sizeof(double)));
    GroupMomentsKernel<<<grid, kBlockThreads, smem_p1>>>(
        d_X.ptr, d_sw.ptr, d_fids.ptr, d_fold_slot.As<int>(), d_slot_mw.As<double>(),
        n_rows, static_cast<int64_t>(M), d_col.As<int>(), d_group_begin.As<int>(),
        static_cast<int>(C), static_cast<int>(A), d_coef.As<double>(), d_center.As<double>(),
        n_slots, per_split_coef, d_ref_sg.As<double>(), /*pass=*/0,
        d_sd_sg.As<double>(), d_sdd_sg.As<double>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    std::vector<double> h_ref(static_cast<size_t>(n_sa)), h_sd1(static_cast<size_t>(n_sa));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(h_ref.data(), d_ref_sg.ptr, h_ref.size() * sizeof(double), cudaMemcpyDeviceToHost));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(h_sd1.data(), d_sd_sg.ptr, h_sd1.size() * sizeof(double), cudaMemcpyDeviceToHost));

    std::vector<double> h_mean1(static_cast<size_t>(n_sa), 0.0);
    for (int sl = 0; sl < n_slots; ++sl) {
      const double w_scaled = slot_w[static_cast<size_t>(sl)] / slot_max_w[static_cast<size_t>(sl)];
      for (size_t g = 0; g < A; ++g) {
        const size_t idx = static_cast<size_t>(sl) * A + g;
        h_mean1[idx] = (w_scaled > 0.0) ? (h_ref[idx] + h_sd1[idx] / w_scaled) : 0.0;
      }
    }
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_ref_sg.ptr, h_mean1.data(), h_mean1.size() * sizeof(double), cudaMemcpyHostToDevice));

    // Pass 2: exact centered m2 & residual shift around mean1.
    CUDASUCCESS_OR_FATAL(cudaMemset(d_sd_sg.ptr, 0, static_cast<size_t>(n_sa) * sizeof(double)));
    CUDASUCCESS_OR_FATAL(cudaMemset(d_sdd_sg.ptr, 0, static_cast<size_t>(n_sa) * sizeof(double)));
    GroupMomentsKernel<<<grid, kBlockThreads, smem_p2>>>(
        d_X.ptr, d_sw.ptr, d_fids.ptr, d_fold_slot.As<int>(), d_slot_mw.As<double>(),
        n_rows, static_cast<int64_t>(M), d_col.As<int>(), d_group_begin.As<int>(),
        static_cast<int>(C), static_cast<int>(A), d_coef.As<double>(), d_center.As<double>(),
        n_slots, per_split_coef, d_ref_sg.As<double>(), /*pass=*/1,
        d_sd_sg.As<double>(), d_sdd_sg.As<double>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    std::vector<double> h_sd2(static_cast<size_t>(n_sa)), h_sdd2(static_cast<size_t>(n_sa));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(h_sd2.data(), d_sd_sg.ptr, h_sd2.size() * sizeof(double), cudaMemcpyDeviceToHost));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(h_sdd2.data(), d_sdd_sg.ptr, h_sdd2.size() * sizeof(double), cudaMemcpyDeviceToHost));

    std::vector<detail::BlendMoments> slot_moments(static_cast<size_t>(n_slots), detail::BlendMoments(A));
    for (int sl = 0; sl < n_slots; ++sl) {
      auto& bm = slot_moments[static_cast<size_t>(sl)];
      bm.weight = slot_w[static_cast<size_t>(sl)];
      const double mw = slot_max_w[static_cast<size_t>(sl)];
      const double w_scaled = bm.weight / mw;
      if (w_scaled <= 0.0) continue;
      for (size_t g = 0; g < A; ++g) {
        const size_t idx = static_cast<size_t>(sl) * A + g;
        const double shift = h_sd2[idx] / w_scaled;
        bm.mean[g] = h_mean1[idx] + shift;
        const double m2_scaled = h_sdd2[idx] - h_sd2[idx] * shift;
        const double m2_clamped = (m2_scaled < 0.0) ? 0.0 : m2_scaled;
        bm.m2[g] = m2_clamped * mw;
      }
    }

    const std::vector<detail::BlendMoments> moments =
        standardize_members ? std::move(slot_moments) : merge_split_moments(slot_moments, A);
    for (size_t s = 0; s < S; ++s) {
      for (size_t g = 0; g < A; ++g) {
        const double terms = static_cast<double>(group_begin[g + 1] - group_begin[g]) + 7.0;
        const double noise =
            standardize_members
                ? kEps * (terms + static_cast<double>(detail::kBlendChunkRows) + 4.0 * term_scale[s][g])
                : kEps * terms * term_scale[s][g];
        group_mean[s][g] = moments[s].mean[g];
        group_scale[s][g] = inverse_std(moments[s].m2[g], moments[s].weight, noise, term_scale[s][g],
                                        static_cast<int>(s));
      }
    }
  }

  // 6. Flatten to one weight per candidate and one bias per split.
  std::vector<double> flat_sc(S * C, 0.0);
  std::vector<double> bias(S, 0.0);
  for (size_t s = 0; s < S; ++s) {
    for (size_t g = 0; g < A; ++g) {
      const double scale = mass[group_id[g]] / mass_sum * group_scale[s][g];
      double offset = group_mean[s][g];
      for (int c = group_begin[g]; c < group_begin[g + 1]; ++c) {
        const size_t cu = static_cast<size_t>(c);
        flat_sc[s * C + cu] = scale * coef[s][cu];
        offset += coef[s][cu] * center[s][cu];
        if (!std::isfinite(flat_sc[s * C + cu])) Log::Fatal("%s: a flattened weight is not finite", kName);
      }
      bias[s] -= scale * offset;
    }
    bias[s] += 0.0;
    if (!std::isfinite(bias[s])) Log::Fatal("%s: the flattened intercept is not finite", kName);
  }
  if (n_constant > 0) {
    Log::Warning("%s: %d constant column(s) or group mean(s) cannot be standardized and contribute 0; "
                 "their mass is not given to the others", kName, n_constant);
  }

  // 7. Held-out predictions & weighted RMSE loss on GPU (zero D2H copy when out_oof_pred is null or on device!).
  if (out_oof_pred != nullptr || (out_oof_loss != nullptr && y != nullptr)) {
    ScopedDeviceBuf d_flat, d_bias, d_lw;
    d_flat.Allocate(flat_sc.size() * sizeof(double));
    d_bias.Allocate(bias.size() * sizeof(double));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_flat.ptr, flat_sc.data(), flat_sc.size() * sizeof(double), cudaMemcpyHostToDevice));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_bias.ptr, bias.data(), bias.size() * sizeof(double), cudaMemcpyHostToDevice));
    double* d_lw_ptr = nullptr;
    if (out_oof_loss != nullptr && y != nullptr) {
      d_lw.Allocate(2 * sizeof(double));
      CUDASUCCESS_OR_FATAL(cudaMemset(d_lw.ptr, 0, 2 * sizeof(double)));
      d_lw_ptr = d_lw.As<double>();
    }
    const unsigned int pred_grid = static_cast<unsigned int>(
        std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 4096LL));
    GroupBlendPredictAndLossKernel<<<pred_grid, kBlockThreads>>>(
        d_X.ptr, d_y.ptr, d_sw.ptr, d_fids.ptr, d_fold_slot.As<int>(),
        n_rows, static_cast<int64_t>(M), d_col.As<int>(), static_cast<int>(C),
        d_flat.As<double>(), d_bias.As<double>(), max_weight,
        d_oof_pred.ptr, d_lw_ptr);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    if (d_lw_ptr != nullptr) {
      double h_lw[2] = {0.0, 0.0};
      CUDASUCCESS_OR_FATAL(cudaMemcpy(h_lw, d_lw_ptr, sizeof(h_lw), cudaMemcpyDeviceToHost));
      *out_oof_loss = std::sqrt(h_lw[0] / h_lw[1]);
    }
    d_oof_pred.CopyBackIfHost();
    SynchronizeCUDADevice(__FILE__, __LINE__);
  }
  if (out_oof_loss != nullptr && y == nullptr) {
    *out_oof_loss = std::numeric_limits<double>::quiet_NaN();
  }

  std::fill(out_weights, out_weights + M, 0.0);
  for (size_t c = 0; c < C; ++c) {
    out_weights[static_cast<size_t>(col[c])] = flat_sc[c];
  }
  *out_intercept = bias[0];
}

}  // namespace Falcata

#endif  // USE_CUDA
