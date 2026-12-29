/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#include "../ensemble_selector.hpp"
#include "cuda_ensemble_common.cuh"
#include "cuda_ensemble_selector.hpp"

namespace Falcata {
namespace {

using cuda_ensemble_detail::AtomicAddDouble;
using cuda_ensemble_detail::BlockReduceSum;
using cuda_ensemble_detail::CudaUll;
using cuda_ensemble_detail::DeviceInputView;
using cuda_ensemble_detail::kBlockThreads;
using cuda_ensemble_detail::ResolveEnsembleCudaDevice;
using cuda_ensemble_detail::RunValidationGPU;
using cuda_ensemble_detail::ScopedCudaDevice;
using cuda_ensemble_detail::ScopedDeviceBuf;
using cuda_ensemble_detail::ValidationStatsDev;

constexpr int kFastMaxClasses = 64;

__device__ __forceinline__ bool RowMatchesFoldFilter(const uint8_t* fids,
                                                     int64_t i,
                                                     int target_fold,
                                                     int only_fold) {
  if (target_fold < 0 || fids == nullptr) return true;
  const int f = static_cast<int>(fids[i]);
  return (only_fold != 0) ? (f == target_fold) : (f != target_fold);
}

__device__ __forceinline__ double ClassShareLogLossDev(const double* z, int C, int yc) {
  double max_pos = 0.0;
  for (int c = 0; c < C; ++c) {
    if (z[c] > max_pos) max_pos = z[c];
  }
  double p = 1.0 / static_cast<double>(C);
  if (max_pos > 0.0) {
    double sum = 0.0;
    for (int c = 0; c < C; ++c) {
      if (z[c] > 0.0) sum += z[c] / max_pos;
    }
    p = (z[yc] > 0.0) ? ((z[yc] / max_pos) / sum) : 0.0;
  }
  return -log(p > 1e-15 ? p : 1e-15);
}

// ============================================================================
// Multiclass Temperature Calibration Kernels
// ============================================================================

__global__ void MulticlassTempLossKernel(const double* __restrict__ logits,
                                         const int* __restrict__ y_cls,
                                         const double* __restrict__ sw,
                                         const uint8_t* __restrict__ fids,
                                         int64_t n_rows,
                                         int C,
                                         int target_fold,
                                         int only_fold,
                                         double s,
                                         double* __restrict__ out_stats,
                                         int* __restrict__ out_inf_flag) {
  __shared__ double s_l[8];
  __shared__ double s_w[8];
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  double loc_l = 0.0;
  double loc_w = 0.0;
  int loc_inf = 0;
  for (int64_t i = tid; i < n_rows; i += stride) {
    if (!RowMatchesFoldFilter(fids, i, target_fold, only_fold)) continue;
    const double wi = (sw != nullptr) ? sw[i] : 1.0;
    if (wi == 0.0) continue;
    const double* row = logits + i * static_cast<int64_t>(C);
    double z_max = row[0];
    for (int c = 1; c < C; ++c) {
      if (row[c] > z_max) z_max = row[c];
    }
    double sum_exp = 0.0;
    for (int c = 0; c < C; ++c) {
      const double dc = row[c] - z_max;
      sum_exp += isfinite(dc) ? exp(s * dc) : 0.0;
    }
    const double dy = row[y_cls[i]] - z_max;
    if (!isfinite(dy) || !isfinite(s * dy)) {
      loc_inf = 1;
      continue;
    }
    loc_l += wi * (log(sum_exp) - s * dy);
    loc_w += wi;
  }
  const double bl = BlockReduceSum(loc_l, s_l);
  const double bw = BlockReduceSum(loc_w, s_w);
  if (threadIdx.x == 0) {
    AtomicAddDouble(&out_stats[0], bl);
    AtomicAddDouble(&out_stats[1], bw);
  }
  if (loc_inf != 0) atomicExch(out_inf_flag, 1);
}

__global__ void MulticlassTempGradHessKernel(const double* __restrict__ logits,
                                             const int* __restrict__ y_cls,
                                             const double* __restrict__ sw,
                                             const uint8_t* __restrict__ fids,
                                             int64_t n_rows,
                                             int C,
                                             int target_fold,
                                             double s,
                                             double* __restrict__ out_stats,
                                             int* __restrict__ out_bad_flag) {
  __shared__ double s_g[8];
  __shared__ double s_h[8];
  __shared__ double s_w[8];
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  double loc_g = 0.0;
  double loc_h = 0.0;
  double loc_w = 0.0;
  int loc_bad = 0;
  for (int64_t i = tid; i < n_rows; i += stride) {
    if (!RowMatchesFoldFilter(fids, i, target_fold, /*only_fold=*/0)) continue;
    const double wi = (sw != nullptr) ? sw[i] : 1.0;
    if (wi == 0.0) continue;
    const double* row = logits + i * static_cast<int64_t>(C);
    double z_max = row[0];
    for (int c = 1; c < C; ++c) {
      if (row[c] > z_max) z_max = row[c];
    }
    const double dy = row[y_cls[i]] - z_max;
    if (!isfinite(dy)) {
      loc_bad = 1;
      continue;
    }
    double sum_exp = 0.0;
    for (int c = 0; c < C; ++c) {
      const double dc = row[c] - z_max;
      if (isfinite(dc)) sum_exp += exp(s * dc);
    }
    const double inv_se = 1.0 / sum_exp;
    double mu = 0.0;
    for (int c = 0; c < C; ++c) {
      const double dc = row[c] - z_max;
      if (isfinite(dc)) {
        const double pc = exp(s * dc) * inv_se;
        if (pc > 0.0) mu += pc * dc;
      }
    }
    double var = 0.0;
    for (int c = 0; c < C; ++c) {
      const double dc = row[c] - z_max;
      if (isfinite(dc)) {
        const double pc = exp(s * dc) * inv_se;
        if (pc > 0.0) {
          const double diff = dc - mu;
          var += pc * diff * diff;
        }
      }
    }
    loc_g += wi * (mu - dy);
    loc_h += wi * var;
    loc_w += wi;
  }
  const double bg = BlockReduceSum(loc_g, s_g);
  const double bh = BlockReduceSum(loc_h, s_h);
  const double bw = BlockReduceSum(loc_w, s_w);
  if (threadIdx.x == 0) {
    AtomicAddDouble(&out_stats[0], bg);
    AtomicAddDouble(&out_stats[1], bh);
    AtomicAddDouble(&out_stats[2], bw);
  }
  if (loc_bad != 0) atomicExch(out_bad_flag, 1);
}

double EvalMulticlassTempLossGPU(const double* d_logits,
                                 const int* d_y_cls,
                                 const double* d_sw,
                                 const uint8_t* d_fids,
                                 int64_t n_rows,
                                 int C,
                                 int target_fold,
                                 bool only_fold,
                                 double s,
                                 double* d_stats,
                                 int* d_flag,
                                 double* out_w_sum = nullptr) {
  CUDASUCCESS_OR_FATAL(cudaMemset(d_stats, 0, 2 * sizeof(double)));
  CUDASUCCESS_OR_FATAL(cudaMemset(d_flag, 0, sizeof(int)));
  const unsigned int grid = static_cast<unsigned int>(
      std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 2048LL));
  MulticlassTempLossKernel<<<grid, kBlockThreads>>>(
      d_logits, d_y_cls, d_sw, d_fids, n_rows, C, target_fold, only_fold ? 1 : 0, s, d_stats, d_flag);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  double h_stats[2] = {0.0, 0.0};
  int h_flag = 0;
  CUDASUCCESS_OR_FATAL(cudaMemcpy(h_stats, d_stats, sizeof(h_stats), cudaMemcpyDeviceToHost));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(&h_flag, d_flag, sizeof(int), cudaMemcpyDeviceToHost));
  if (out_w_sum != nullptr) *out_w_sum = h_stats[1];
  if (h_flag != 0 || !(h_stats[1] > 0.0)) return std::numeric_limits<double>::infinity();
  return h_stats[0] / h_stats[1];
}

double FitMulticlassInvTempGPU(const double* d_logits,
                               const int* d_y_cls,
                               const double* d_sw,
                               const uint8_t* d_fids,
                               int64_t n_rows,
                               int C,
                               int excl_fold,
                               double s_lo,
                               double s_hi,
                               double s_init,
                               int max_iter,
                               double tol,
                               double* d_stats,
                               int* d_flag) {
  double s = std::max(s_lo, std::min(s_hi, s_init));
  double cur_loss = EvalMulticlassTempLossGPU(
      d_logits, d_y_cls, d_sw, d_fids, n_rows, C, excl_fold, /*only_fold=*/false, s, d_stats, d_flag);
  const unsigned int grid = static_cast<unsigned int>(
      std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 2048LL));
  for (int it = 0; it < max_iter; ++it) {
    CUDASUCCESS_OR_FATAL(cudaMemset(d_stats, 0, 3 * sizeof(double)));
    CUDASUCCESS_OR_FATAL(cudaMemset(d_flag, 0, sizeof(int)));
    MulticlassTempGradHessKernel<<<grid, kBlockThreads>>>(
        d_logits, d_y_cls, d_sw, d_fids, n_rows, C, excl_fold, s, d_stats, d_flag);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    double h_stats[3] = {0.0, 0.0, 0.0};
    int h_bad = 0;
    CUDASUCCESS_OR_FATAL(cudaMemcpy(h_stats, d_stats, sizeof(h_stats), cudaMemcpyDeviceToHost));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(&h_bad, d_flag, sizeof(int), cudaMemcpyDeviceToHost));
    if (h_bad != 0) return s;
    const double w_sum = h_stats[2];
    if (!(w_sum > 0.0)) break;
    const double grad = h_stats[0] / w_sum;
    const double hess = h_stats[1] / w_sum;
    if (!std::isfinite(grad) || !std::isfinite(hess)) break;
    if (std::fabs(grad) <= tol) break;
    if ((s <= s_lo + 1e-15 && grad >= 0.0) || (s >= s_hi - 1e-15 && grad <= 0.0)) break;

    const double denom = std::max(hess, 1e-8);
    double step = -grad / denom;
    if (step > 2.0) step = 2.0;
    else if (step < -2.0) step = -2.0;

    double alpha = 1.0;
    bool accepted = false;
    for (int ls = 0; ls < 25; ++ls) {
      const double s_try = std::max(s_lo, std::min(s_hi, s + alpha * step));
      const double ds = s_try - s;
      if (std::fabs(ds) <= 1e-15) break;
      const double next_loss = EvalMulticlassTempLossGPU(
          d_logits, d_y_cls, d_sw, d_fids, n_rows, C, excl_fold, /*only_fold=*/false, s_try, d_stats, d_flag);
      if (std::isfinite(next_loss) && next_loss <= cur_loss + 1e-12) {
        s = s_try;
        cur_loss = next_loss;
        accepted = true;
        if (std::fabs(ds) <= tol) return s;
        break;
      }
      alpha *= 0.5;
    }
    if (!accepted) break;
  }
  return s;
}

void FitMulticlassTemperatureOnDevice(const double* d_logits,
                                      const int* d_y_cls,
                                      const double* d_sw,
                                      const uint8_t* d_fids,
                                      const ValidationStatsDev& stats,
                                      int64_t n_rows,
                                      int n_classes,
                                      double min_temperature,
                                      double max_temperature,
                                      double min_rel_improve,
                                      int max_iter,
                                      double tol,
                                      double* out_temperature,
                                      double* out_raw_cv_loss,
                                      double* out_cal_cv_loss,
                                      int* out_applied) {
  const double eff_min_t = (min_temperature > 0.0) ? min_temperature : 0.25;
  const double eff_max_t = (max_temperature > 0.0) ? max_temperature : 4.0;
  const double eff_min_rel = (min_rel_improve >= 0.0) ? min_rel_improve : 1e-4;
  const int eff_max_iter = (max_iter > 0) ? max_iter : 50;
  const double eff_tol = (tol > 0.0) ? tol : 1e-8;
  const double s_lo = 1.0 / eff_max_t;
  const double s_hi = 1.0 / eff_min_t;

  ScopedDeviceBuf d_stats, d_flag;
  d_stats.Allocate(3 * sizeof(double));
  d_flag.Allocate(sizeof(int));

  std::vector<int> uniq_folds;
  std::vector<double> fold_w;
  if (d_fids != nullptr) {
    for (int f = 0; f < 256; ++f) {
      if (stats.seen_folds[f] != 0u) {
        uniq_folds.push_back(f);
        fold_w.push_back(stats.fold_weight[f]);
      }
    }
  }
  size_t usable = 0;
  for (size_t fi = 0; fi < uniq_folds.size(); ++fi) {
    double tr_w = 0.0;
    for (size_t fj = 0; fj < uniq_folds.size(); ++fj) {
      if (fj != fi) tr_w += fold_w[fj];
    }
    if (fold_w[fi] > 0.0 && tr_w > 0.0) ++usable;
  }

  if (d_fids == nullptr || uniq_folds.size() < 2 || usable < 2) {
    const double raw_loss = EvalMulticlassTempLossGPU(
        d_logits, d_y_cls, d_sw, nullptr, n_rows, n_classes, -1, false, 1.0,
        d_stats.As<double>(), d_flag.As<int>());
    *out_temperature = 1.0;
    if (out_raw_cv_loss != nullptr) *out_raw_cv_loss = raw_loss;
    if (out_cal_cv_loss != nullptr) *out_cal_cv_loss = raw_loss;
    if (out_applied != nullptr) *out_applied = 0;
    return;
  }

  double sum_raw = 0.0, sum_cal = 0.0, sum_vw = 0.0, mean_s = 0.0;
  int n_ok = 0;
  for (size_t fi = 0; fi < uniq_folds.size(); ++fi) {
    double tr_w = 0.0;
    for (size_t fj = 0; fj < uniq_folds.size(); ++fj) {
      if (fj != fi) tr_w += fold_w[fj];
    }
    if (!(tr_w > 0.0) || !(fold_w[fi] > 0.0)) continue;
    const int fval = uniq_folds[fi];
    const double sf = FitMulticlassInvTempGPU(
        d_logits, d_y_cls, d_sw, d_fids, n_rows, n_classes, fval, s_lo, s_hi, 1.0,
        eff_max_iter, eff_tol, d_stats.As<double>(), d_flag.As<int>());
    double vw_raw = 0.0, vw_cal = 0.0;
    const double l_raw = EvalMulticlassTempLossGPU(
        d_logits, d_y_cls, d_sw, d_fids, n_rows, n_classes, fval, true, 1.0,
        d_stats.As<double>(), d_flag.As<int>(), &vw_raw);
    const double l_cal = EvalMulticlassTempLossGPU(
        d_logits, d_y_cls, d_sw, d_fids, n_rows, n_classes, fval, true, sf,
        d_stats.As<double>(), d_flag.As<int>(), &vw_cal);
    sum_raw += l_raw * vw_raw;
    sum_cal += l_cal * vw_cal;
    sum_vw += vw_cal;
    mean_s += sf;
    ++n_ok;
  }

  const double raw_cv = (sum_vw > 0.0) ? (sum_raw / sum_vw) : std::numeric_limits<double>::infinity();
  const double cal_cv = (sum_vw > 0.0) ? (sum_cal / sum_vw) : std::numeric_limits<double>::infinity();
  const bool apply = (n_ok >= 2) && std::isfinite(raw_cv) && std::isfinite(cal_cv) &&
                     (cal_cv < raw_cv) && ((raw_cv - cal_cv) >= eff_min_rel * std::max(raw_cv, 1e-12));

  double out_t = 1.0;
  if (apply) {
    const double s_init = mean_s / static_cast<double>(n_ok);
    const double s_fin = FitMulticlassInvTempGPU(
        d_logits, d_y_cls, d_sw, nullptr, n_rows, n_classes, -1, s_lo, s_hi, s_init,
        eff_max_iter, eff_tol, d_stats.As<double>(), d_flag.As<int>());
    out_t = 1.0 / s_fin;
  }
  *out_temperature = out_t;
  if (out_raw_cv_loss != nullptr) *out_raw_cv_loss = raw_cv;
  if (out_cal_cv_loss != nullptr) *out_cal_cv_loss = cal_cv;
  if (out_applied != nullptr) *out_applied = apply ? 1 : 0;
}

// ============================================================================
// Multiclass Softmax & Class-Shares Kernels
// ============================================================================

__global__ void MulticlassEvalObjKernel(const double* __restrict__ X,
                                        const int* __restrict__ y_cls,
                                        const double* __restrict__ sw,
                                        const uint8_t* __restrict__ fids,
                                        int64_t n_rows,
                                        int M,
                                        int C,
                                        int target_fold,
                                        int only_fold,
                                        int fit_intercept,
                                        int class_shares,
                                        const double* __restrict__ w,
                                        const double* __restrict__ b,
                                        double* __restrict__ out_lw) {
  __shared__ double s_l[8];
  __shared__ double s_w[8];
  const int64_t row_stride = static_cast<int64_t>(M) * C;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  double loc_l = 0.0;
  double loc_w = 0.0;
  for (int64_t i = tid; i < n_rows; i += stride) {
    if (!RowMatchesFoldFilter(fids, i, target_fold, only_fold)) continue;
    const double wi = (sw != nullptr) ? sw[i] : 1.0;
    if (wi == 0.0) continue;
    const double* row = X + i * row_stride;
    const int yc = y_cls[i];
    if (C <= kFastMaxClasses) {
      double z[kFastMaxClasses];
      double max_z = -1e308;
      for (int c = 0; c < C; ++c) {
        double acc = (fit_intercept != 0) ? b[c] : 0.0;
        for (int m = 0; m < M; ++m) {
          const double wm = w[m];
          if (wm != 0.0) acc += wm * row[m * C + c];
        }
        z[c] = acc;
        if (acc > max_z) max_z = acc;
      }
      if (class_shares != 0) {
        loc_l += wi * ClassShareLogLossDev(z, C, yc);
      } else {
        double sum_exp = 0.0;
        for (int c = 0; c < C; ++c) sum_exp += exp(z[c] - max_z);
        loc_l += wi * ((max_z - z[yc]) + log(sum_exp));
      }
    } else if (class_shares != 0) {
      double max_pos = 0.0;
      double z_yc = 0.0;
      for (int c = 0; c < C; ++c) {
        double acc = (fit_intercept != 0) ? b[c] : 0.0;
        for (int m = 0; m < M; ++m) {
          const double wm = w[m];
          if (wm != 0.0) acc += wm * row[m * C + c];
        }
        if (acc > max_pos) max_pos = acc;
        if (c == yc) z_yc = acc;
      }
      double p = 1.0 / static_cast<double>(C);
      if (max_pos > 0.0) {
        double sum = 0.0;
        for (int c = 0; c < C; ++c) {
          double acc = (fit_intercept != 0) ? b[c] : 0.0;
          for (int m = 0; m < M; ++m) {
            const double wm = w[m];
            if (wm != 0.0) acc += wm * row[m * C + c];
          }
          if (acc > 0.0) sum += acc / max_pos;
        }
        p = (z_yc > 0.0) ? ((z_yc / max_pos) / sum) : 0.0;
      }
      loc_l += wi * (-log(p > 1e-15 ? p : 1e-15));
    } else {
      double max_z = -1e308;
      double z_yc = 0.0;
      for (int c = 0; c < C; ++c) {
        double acc = (fit_intercept != 0) ? b[c] : 0.0;
        for (int m = 0; m < M; ++m) {
          const double wm = w[m];
          if (wm != 0.0) acc += wm * row[m * C + c];
        }
        if (acc > max_z) max_z = acc;
        if (c == yc) z_yc = acc;
      }
      double sum_exp = 0.0;
      for (int c = 0; c < C; ++c) {
        double acc = (fit_intercept != 0) ? b[c] : 0.0;
        for (int m = 0; m < M; ++m) {
          const double wm = w[m];
          if (wm != 0.0) acc += wm * row[m * C + c];
        }
        sum_exp += exp(acc - max_z);
      }
      loc_l += wi * ((max_z - z_yc) + log(sum_exp));
    }
    loc_w += wi;
  }
  const double bl = BlockReduceSum(loc_l, s_l);
  const double bw = BlockReduceSum(loc_w, s_w);
  if (threadIdx.x == 0) {
    AtomicAddDouble(&out_lw[0], bl);
    AtomicAddDouble(&out_lw[1], bw);
  }
}

// Accumulate gw[M], H[M*M], gb[C], Hb[C] for softmax multinomial logistic.
// When C <= 64 and M <= 64, uses register arrays and block-shared reduction.
// Handles arbitrary M and C cleanly using per-row device scratch buffer when M > 64.
__global__ void MulticlassSoftmaxGradHessKernel(const double* __restrict__ X,
                                                const int* __restrict__ y_cls,
                                                const double* __restrict__ sw,
                                                const uint8_t* __restrict__ fids,
                                                int64_t n_rows,
                                                int M,
                                                int C,
                                                int skip_fold,
                                                int fit_intercept,
                                                const double* __restrict__ w,
                                                const double* __restrict__ b,
                                                double* __restrict__ scratch_large,
                                                double* __restrict__ out_gw,
                                                double* __restrict__ out_H,
                                                double* __restrict__ out_gb,
                                                double* __restrict__ out_Hb) {
  const int64_t row_stride = static_cast<int64_t>(M) * C;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  constexpr int kMaxRegM = 64;

  // Dynamic shared memory holds block-level accumulators for gw[M], H[M*M] (when M <= 32), gb[C], Hb[C] (when C <= 64).
  extern __shared__ double smem[];
  const bool use_sm_w = (M <= 32);
  const bool use_sm_b = (fit_intercept != 0 && C <= kFastMaxClasses);
  double* sm_gw = smem;
  double* sm_H = sm_gw + (use_sm_w ? M : 0);
  double* sm_gb = sm_H + (use_sm_w ? M * M : 0);
  double* sm_Hb = sm_gb + (use_sm_b ? C : 0);
  const int sm_total = (use_sm_w ? (M + M * M) : 0) + (use_sm_b ? (2 * C) : 0);
  for (int k = threadIdx.x; k < sm_total; k += blockDim.x) smem[k] = 0.0;
  if (sm_total > 0) __syncthreads();

  for (int64_t i = tid; i < n_rows; i += stride) {
    if (!RowMatchesFoldFilter(fids, i, skip_fold, /*only_fold=*/0)) continue;
    const double wi = (sw != nullptr) ? sw[i] : 1.0;
    if (wi == 0.0) continue;
    const double* row = X + i * row_stride;
    const int yc = y_cls[i];

    if (C <= kFastMaxClasses && M <= kMaxRegM) {
      double z[kFastMaxClasses];
      double p[kFastMaxClasses];
      double mu[kMaxRegM];
      double dx[kMaxRegM];
      double max_z = -1e308;
      for (int c = 0; c < C; ++c) {
        double acc = (fit_intercept != 0) ? b[c] : 0.0;
        for (int m = 0; m < M; ++m) {
          const double wm = w[m];
          if (wm != 0.0) acc += wm * row[m * C + c];
        }
        z[c] = acc;
        if (acc > max_z) max_z = acc;
      }
      double sum_exp = 0.0;
      for (int c = 0; c < C; ++c) {
        p[c] = exp(z[c] - max_z);
        sum_exp += p[c];
      }
      const double inv_se = 1.0 / sum_exp;
      for (int c = 0; c < C; ++c) p[c] *= inv_se;

      for (int m = 0; m < M; ++m) {
        const double* rm = row + m * C;
        double mum = 0.0;
        for (int c = 0; c < C; ++c) mum += p[c] * rm[c];
        mu[m] = mum;
        const double gval = wi * (mum - rm[yc]);
        AtomicAddDouble(use_sm_w ? &sm_gw[m] : &out_gw[m], gval);
      }
      for (int c = 0; c < C; ++c) {
        const double pc = p[c];
        if (fit_intercept != 0) {
          const double gbv = wi * (pc - (c == yc ? 1.0 : 0.0));
          const double hbv = wi * pc * (1.0 - pc);
          AtomicAddDouble(use_sm_b ? &sm_gb[c] : &out_gb[c], gbv);
          AtomicAddDouble(use_sm_b ? &sm_Hb[c] : &out_Hb[c], hbv);
        }
        const double wpc = wi * pc;
        for (int m = 0; m < M; ++m) dx[m] = row[m * C + c] - mu[m];
        for (int m1 = 0; m1 < M; ++m1) {
          const double v1 = wpc * dx[m1];
          double* Hm1 = (use_sm_w ? sm_H : out_H) + m1 * M;
          for (int m2 = m1; m2 < M; ++m2) {
            AtomicAddDouble(&Hm1[m2], v1 * dx[m2]);
          }
        }
      }
    } else {
      // Exact centered O(C * M^2) fallback for arbitrary M > 64 or C > 64 using per-thread device scratch.
      const int64_t t_stride = static_cast<int64_t>(C) + 2 * static_cast<int64_t>(M);
      double* p = scratch_large + tid * t_stride;
      double* mu = p + C;
      double* dx = mu + M;
      double max_z = -INFINITY;
      for (int c = 0; c < C; ++c) {
        double acc = (fit_intercept != 0) ? b[c] : 0.0;
        for (int m = 0; m < M; ++m) {
          const double wm = w[m];
          if (wm != 0.0) acc += wm * row[m * C + c];
        }
        p[c] = acc;
        if (acc > max_z) max_z = acc;
      }
      double sum_exp = 0.0;
      for (int c = 0; c < C; ++c) {
        const double e = exp(p[c] - max_z);
        p[c] = e;
        sum_exp += e;
      }
      const double inv_se = 1.0 / sum_exp;
      for (int c = 0; c < C; ++c) p[c] *= inv_se;
      for (int m = 0; m < M; ++m) {
        double mum = 0.0;
        const double* rm = row + m * C;
        for (int c = 0; c < C; ++c) mum += p[c] * rm[c];
        mu[m] = mum;
        AtomicAddDouble(use_sm_w ? &sm_gw[m] : &out_gw[m], wi * (mum - rm[yc]));
      }
      for (int c = 0; c < C; ++c) {
        const double pc = p[c];
        if (fit_intercept != 0) {
          AtomicAddDouble(use_sm_b ? &sm_gb[c] : &out_gb[c], wi * (pc - (c == yc ? 1.0 : 0.0)));
          AtomicAddDouble(use_sm_b ? &sm_Hb[c] : &out_Hb[c], wi * pc * (1.0 - pc));
        }
        const double wpc = wi * pc;
        for (int m = 0; m < M; ++m) dx[m] = row[m * C + c] - mu[m];
        for (int m1 = 0; m1 < M; ++m1) {
          const double v1 = wpc * dx[m1];
          double* Hm1 = (use_sm_w ? sm_H : out_H) + m1 * M;
          for (int m2 = m1; m2 < M; ++m2) {
            AtomicAddDouble(&Hm1[m2], v1 * dx[m2]);
          }
        }
      }
    }
  }

  if (sm_total > 0) {
    __syncthreads();
    if (use_sm_w) {
      for (int m = threadIdx.x; m < M; m += blockDim.x) {
        if (sm_gw[m] != 0.0) AtomicAddDouble(&out_gw[m], sm_gw[m]);
      }
      for (int idx = threadIdx.x; idx < M * M; idx += blockDim.x) {
        if (sm_H[idx] != 0.0) AtomicAddDouble(&out_H[idx], sm_H[idx]);
      }
    }
    if (use_sm_b) {
      for (int c = threadIdx.x; c < C; c += blockDim.x) {
        if (sm_gb[c] != 0.0) AtomicAddDouble(&out_gb[c], sm_gb[c]);
        if (sm_Hb[c] != 0.0) AtomicAddDouble(&out_Hb[c], sm_Hb[c]);
      }
    }
  }
}

// Class-shares loss + optional derivatives matching FitClassShareWeightsCore.
// Layout of out_stats: [0]=loss, [1..1+M)=grad_w, [1+M..1+M+M*M)=hess_w, [..+C)=grad_b, [..+C)=hess_b.
__global__ void MulticlassClassShareEvalKernel(const double* __restrict__ X,
                                               const int* __restrict__ y_cls,
                                               const double* __restrict__ sw,
                                               const uint8_t* __restrict__ fids,
                                               int64_t n_rows,
                                               int M,
                                               int C,
                                               int skip_fold,
                                               int fit_intercept,
                                               int derivatives,
                                               const double* __restrict__ w,
                                               const double* __restrict__ b,
                                               double* __restrict__ out_stats) {
  __shared__ double s_loss[8];
  const int64_t row_stride = static_cast<int64_t>(M) * C;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int grad_w_off = 1;
  const int hess_w_off = grad_w_off + M;
  const int grad_b_off = hess_w_off + M * M;
  const int hess_b_off = grad_b_off + C;
  constexpr int kMaxRegM = 64;

  double loc_loss = 0.0;
  for (int64_t i = tid; i < n_rows; i += stride) {
    if (!RowMatchesFoldFilter(fids, i, skip_fold, /*only_fold=*/0)) continue;
    const double wi = (sw != nullptr) ? sw[i] : 1.0;
    if (wi == 0.0) continue;
    const double* row = X + i * row_stride;
    const int yc = y_cls[i];

    if (C <= kFastMaxClasses && M <= kMaxRegM) {
      double z[kFastMaxClasses];
      for (int c = 0; c < C; ++c) {
        double acc = (fit_intercept != 0) ? b[c] : 0.0;
        for (int m = 0; m < M; ++m) {
          const double wm = w[m];
          if (wm != 0.0) acc += wm * row[m * C + c];
        }
        z[c] = acc;
      }
      loc_loss += wi * ClassShareLogLossDev(z, C, yc);
      if (derivatives == 0) continue;

      double best_share = z[yc];
      for (int m = 0; m < M; ++m) {
        const double rm = row[m * C + yc];
        if (rm > best_share) best_share = rm;
      }
      if (best_share <= 0.0) continue;

      double sum = 0.0;
      for (int c = 0; c < C; ++c) {
        if (z[c] > 0.0) sum += z[c];
      }
      const double inv_sum = 1.0 / (sum > 1e-15 ? sum : 1e-15);
      const double inv_hit = (z[yc] < 0.0) ? 0.0 : (1.0 / (z[yc] > 1e-15 ? z[yc] : 1e-15));
      double share_sum[kMaxRegM];
      double hit[kMaxRegM];
      for (int m = 0; m < M; ++m) share_sum[m] = 0.0;
      for (int c = 0; c < C; ++c) {
        if (z[c] < 0.0) continue;
        for (int m = 0; m < M; ++m) share_sum[m] += row[m * C + c];
        AtomicAddDouble(&out_stats[grad_b_off + c], wi * inv_sum);
      }
      for (int m = 0; m < M; ++m) hit[m] = row[m * C + yc] * inv_hit;
      for (int m = 0; m < M; ++m) {
        AtomicAddDouble(&out_stats[grad_w_off + m], wi * (share_sum[m] * inv_sum - hit[m]));
        for (int m2 = m; m2 < M; ++m2) {
          AtomicAddDouble(&out_stats[hess_w_off + m * M + m2], wi * hit[m] * hit[m2]);
        }
      }
      AtomicAddDouble(&out_stats[grad_b_off + yc], -wi * inv_hit);
      AtomicAddDouble(&out_stats[hess_b_off + yc], wi * inv_hit * inv_hit);
    } else {
      // Arbitrary M or C fallback.
      double max_pos = 0.0;
      double z_yc = 0.0;
      double sum_pos = 0.0;
      for (int c = 0; c < C; ++c) {
        double acc = (fit_intercept != 0) ? b[c] : 0.0;
        for (int m = 0; m < M; ++m) {
          const double wm = w[m];
          if (wm != 0.0) acc += wm * row[m * C + c];
        }
        if (acc > max_pos) max_pos = acc;
        if (acc > 0.0) sum_pos += acc;
        if (c == yc) z_yc = acc;
      }
      double p = 1.0 / static_cast<double>(C);
      if (max_pos > 0.0) {
        double sum_n = 0.0;
        for (int c = 0; c < C; ++c) {
          double acc = (fit_intercept != 0) ? b[c] : 0.0;
          for (int m = 0; m < M; ++m) {
            const double wm = w[m];
            if (wm != 0.0) acc += wm * row[m * C + c];
          }
          if (acc > 0.0) sum_n += acc / max_pos;
        }
        p = (z_yc > 0.0) ? ((z_yc / max_pos) / sum_n) : 0.0;
      }
      loc_loss += wi * (-log(p > 1e-15 ? p : 1e-15));
      if (derivatives == 0) continue;

      double best_share = z_yc;
      for (int m = 0; m < M; ++m) {
        const double rm = row[m * C + yc];
        if (rm > best_share) best_share = rm;
      }
      if (best_share <= 0.0) continue;
      const double inv_sum = 1.0 / (sum_pos > 1e-15 ? sum_pos : 1e-15);
      const double inv_hit = (z_yc < 0.0) ? 0.0 : (1.0 / (z_yc > 1e-15 ? z_yc : 1e-15));
      for (int c = 0; c < C; ++c) {
        double acc = (fit_intercept != 0) ? b[c] : 0.0;
        for (int m = 0; m < M; ++m) {
          const double wm = w[m];
          if (wm != 0.0) acc += wm * row[m * C + c];
        }
        if (acc < 0.0) continue;
        AtomicAddDouble(&out_stats[grad_b_off + c], wi * inv_sum);
        for (int m = 0; m < M; ++m) {
          AtomicAddDouble(&out_stats[grad_w_off + m], wi * row[m * C + c] * inv_sum);
        }
      }
      for (int m = 0; m < M; ++m) {
        const double hm = row[m * C + yc] * inv_hit;
        AtomicAddDouble(&out_stats[grad_w_off + m], -wi * hm);
        for (int m2 = m; m2 < M; ++m2) {
          const double hm2 = row[m2 * C + yc] * inv_hit;
          AtomicAddDouble(&out_stats[hess_w_off + m * M + m2], wi * hm * hm2);
        }
      }
      AtomicAddDouble(&out_stats[grad_b_off + yc], -wi * inv_hit);
      AtomicAddDouble(&out_stats[hess_b_off + yc], wi * inv_hit * inv_hit);
    }
  }
  const double bl = BlockReduceSum(loc_loss, s_loss);
  if (threadIdx.x == 0) {
    AtomicAddDouble(&out_stats[0], bl);
  }
}

// Compute blended OOF logits (N, C) directly on GPU using per-fold weights/intercepts.
__global__ void MulticlassBuildOOFLogitsKernel(const double* __restrict__ X,
                                               const uint8_t* __restrict__ fids,
                                               const int* __restrict__ fold_slot,
                                               int64_t n_rows,
                                               int M,
                                               int C,
                                               int fit_intercept,
                                               const double* __restrict__ fold_w_fm,
                                               const double* __restrict__ fold_b_fc,
                                               double* __restrict__ out_logits) {
  const int64_t total = n_rows * static_cast<int64_t>(C);
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t row_stride = static_cast<int64_t>(M) * C;
  for (int64_t idx = tid; idx < total; idx += stride) {
    const int64_t i = idx / C;
    const int c = static_cast<int>(idx - i * C);
    const int f = (fids != nullptr) ? fold_slot[fids[i]] : 0;
    const double* wm = fold_w_fm + f * M;
    const double* bc = fold_b_fc + f * C;
    const double* row = X + i * row_stride;
    double acc = (fit_intercept != 0) ? bc[c] : 0.0;
    for (int m = 0; m < M; ++m) {
      if (wm[m] != 0.0) acc += wm[m] * row[m * C + c];
    }
    out_logits[idx] = acc;
  }
}

void FitMulticlassNonNegativeLogisticCoreCUDA(
    const double* d_X,
    const int* d_y_cls,
    const double* d_sw,
    const uint8_t* d_fids,
    int64_t n_rows,
    int skip_fold,
    double sum_w,
    int n_models,
    int n_classes,
    double alpha,
    bool fit_intercept,
    bool simplex,
    int max_iter,
    double tol,
    const double* init_w,
    const double* init_b,
    double* out_weights,
    double* out_class_intercepts) {
  const size_t M = static_cast<size_t>(n_models);
  const size_t C = static_cast<size_t>(n_classes);
  const double w0_target = 1.0 / static_cast<double>(M);
  const double alpha_b = std::max(alpha, 1e-4);
  const double inv_w = 1.0 / sum_w;

  std::vector<double> w(M, w0_target);
  std::vector<double> b(C, 0.0);
  if (init_w != nullptr) {
    for (size_t m = 0; m < M; ++m) w[m] = std::max(0.0, init_w[m]);
    if (simplex) detail::ProjectSimplex(&w);
  }
  if (fit_intercept && init_b != nullptr) {
    double b_mean = 0.0;
    for (size_t c = 0; c < C; ++c) {
      b[c] = init_b[c];
      b_mean += b[c];
    }
    b_mean /= static_cast<double>(C);
    for (size_t c = 0; c < C; ++c) b[c] -= b_mean;
  }

  ScopedDeviceBuf d_w, d_b, d_lw, d_gw, d_H, d_gb, d_Hb;
  d_w.Allocate(M * sizeof(double));
  d_b.Allocate(C * sizeof(double));
  d_lw.Allocate(2 * sizeof(double));
  d_gw.Allocate(M * sizeof(double));
  d_H.Allocate(M * M * sizeof(double));
  d_gb.Allocate(C * sizeof(double));
  d_Hb.Allocate(C * sizeof(double));

  const unsigned int grid = static_cast<unsigned int>(
      std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 1024LL));
  const bool use_sm_w = (n_models <= 32);
  const bool use_sm_b = (fit_intercept && n_classes <= kFastMaxClasses);
  const size_t smem_gh = ((use_sm_w ? (M + M * M) : 0) + (use_sm_b ? (2 * C) : 0)) * sizeof(double);

  auto eval_obj = [&](const std::vector<double>& cw, const std::vector<double>& cb) -> double {
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_w.ptr, cw.data(), M * sizeof(double), cudaMemcpyHostToDevice));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_b.ptr, cb.data(), C * sizeof(double), cudaMemcpyHostToDevice));
    CUDASUCCESS_OR_FATAL(cudaMemset(d_lw.ptr, 0, 2 * sizeof(double)));
    MulticlassEvalObjKernel<<<grid, kBlockThreads>>>(
        d_X, d_y_cls, d_sw, d_fids, n_rows, n_models, n_classes, skip_fold, /*only_fold=*/0,
        fit_intercept ? 1 : 0, /*class_shares=*/0, d_w.As<double>(), d_b.As<double>(), d_lw.As<double>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    double h_lw[2] = {0.0, 0.0};
    CUDASUCCESS_OR_FATAL(cudaMemcpy(h_lw, d_lw.ptr, sizeof(h_lw), cudaMemcpyDeviceToHost));
    double loss = h_lw[0] * inv_w;
    double reg_w = 0.0;
    for (size_t m = 0; m < M; ++m) {
      const double d = cw[m] - w0_target;
      reg_w += d * d;
    }
    loss += 0.5 * alpha * reg_w;
    if (fit_intercept) {
      double reg_b = 0.0;
      for (size_t c = 0; c < C; ++c) reg_b += cb[c] * cb[c];
      loss += 0.5 * alpha_b * reg_b;
    }
    return loss;
  };

  double cur_obj = eval_obj(w, b);
  std::vector<double> gw(M), H(M * M), gb(C), Hb(C);
  std::vector<double> dw(M), db(C), w_try(M), b_try(C);
  ScopedDeviceBuf d_scratch_large;
  unsigned int gh_grid = grid;
  if (n_models > 64 || n_classes > 64) {
    gh_grid = std::min<unsigned int>(grid, 16u);
    const size_t total_threads = static_cast<size_t>(gh_grid) * static_cast<size_t>(kBlockThreads);
    const size_t per_thread = static_cast<size_t>(n_classes) + 2 * static_cast<size_t>(n_models);
    d_scratch_large.Allocate(total_threads * per_thread * sizeof(double));
  }

  for (int it = 0; it < max_iter; ++it) {
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_w.ptr, w.data(), M * sizeof(double), cudaMemcpyHostToDevice));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_b.ptr, b.data(), C * sizeof(double), cudaMemcpyHostToDevice));
    CUDASUCCESS_OR_FATAL(cudaMemset(d_gw.ptr, 0, M * sizeof(double)));
    CUDASUCCESS_OR_FATAL(cudaMemset(d_H.ptr, 0, M * M * sizeof(double)));
    if (fit_intercept) {
      CUDASUCCESS_OR_FATAL(cudaMemset(d_gb.ptr, 0, C * sizeof(double)));
      CUDASUCCESS_OR_FATAL(cudaMemset(d_Hb.ptr, 0, C * sizeof(double)));
    }
    MulticlassSoftmaxGradHessKernel<<<gh_grid, kBlockThreads, smem_gh>>>(
        d_X, d_y_cls, d_sw, d_fids, n_rows, n_models, n_classes, skip_fold,
        fit_intercept ? 1 : 0, d_w.As<double>(), d_b.As<double>(),
        d_scratch_large.As<double>(),
        d_gw.As<double>(), d_H.As<double>(), d_gb.As<double>(), d_Hb.As<double>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    CUDASUCCESS_OR_FATAL(cudaMemcpy(gw.data(), d_gw.ptr, M * sizeof(double), cudaMemcpyDeviceToHost));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(H.data(), d_H.ptr, M * M * sizeof(double), cudaMemcpyDeviceToHost));
    if (fit_intercept) {
      CUDASUCCESS_OR_FATAL(cudaMemcpy(gb.data(), d_gb.ptr, C * sizeof(double), cudaMemcpyDeviceToHost));
      CUDASUCCESS_OR_FATAL(cudaMemcpy(Hb.data(), d_Hb.ptr, C * sizeof(double), cudaMemcpyDeviceToHost));
    }

    for (size_t m = 0; m < M; ++m) {
      gw[m] = gw[m] * inv_w + alpha * (w[m] - w0_target);
      for (size_t m2 = m; m2 < M; ++m2) {
        const double v = H[m * M + m2] * inv_w;
        H[m * M + m2] = v;
        H[m2 * M + m] = v;
      }
      H[m * M + m] += alpha + 1e-6;
    }
    if (fit_intercept) {
      for (size_t c = 0; c < C; ++c) {
        gb[c] = gb[c] * inv_w + alpha_b * b[c];
        Hb[c] = Hb[c] * inv_w + alpha_b + 1e-6;
      }
    }

    std::fill(dw.begin(), dw.end(), 0.0);
    if (!simplex) {
      std::vector<size_t> free_idx;
      free_idx.reserve(M);
      for (size_t m = 0; m < M; ++m) {
        if (w[m] > 0.0 || gw[m] < 0.0) free_idx.push_back(m);
      }
      const size_t F = free_idx.size();
      if (F > 0) {
        std::vector<double> Hf(F * F), rhs(F), sol(F);
        for (size_t a = 0; a < F; ++a) {
          rhs[a] = -gw[free_idx[a]];
          for (size_t b_i = 0; b_i < F; ++b_i) {
            Hf[a * F + b_i] = H[free_idx[a] * M + free_idx[b_i]];
          }
        }
        if (detail::SolveCholeskySPD(Hf, F, rhs, &sol)) {
          for (size_t a = 0; a < F; ++a) dw[free_idx[a]] = sol[a];
        } else {
          for (size_t a = 0; a < F; ++a) {
            dw[free_idx[a]] = -gw[free_idx[a]] / std::max(H[free_idx[a] * M + free_idx[a]], 1e-6);
          }
        }
      }
    } else {
      double avg_diag = 0.0;
      for (size_t m = 0; m < M; ++m) avg_diag += H[m * M + m];
      const double step_diag = 1.0 / std::max(avg_diag / static_cast<double>(M), 1e-6);
      for (size_t m = 0; m < M; ++m) dw[m] = -gw[m] * step_diag;
    }

    std::fill(db.begin(), db.end(), 0.0);
    if (fit_intercept) {
      double db_mean = 0.0;
      for (size_t c = 0; c < C; ++c) {
        db[c] = -gb[c] / Hb[c];
        db_mean += db[c];
      }
      db_mean /= static_cast<double>(C);
      for (size_t c = 0; c < C; ++c) db[c] -= db_mean;
    }

    double step = 1.0;
    bool accepted = false;
    double max_delta = 0.0;
    for (int ls = 0; ls < 25; ++ls) {
      if (simplex) {
        for (size_t m = 0; m < M; ++m) w_try[m] = w[m] + step * dw[m];
        detail::ProjectSimplex(&w_try);
      } else {
        for (size_t m = 0; m < M; ++m) w_try[m] = std::max(0.0, w[m] + step * dw[m]);
      }
      if (fit_intercept) {
        double bm = 0.0;
        for (size_t c = 0; c < C; ++c) {
          b_try[c] = b[c] + step * db[c];
          bm += b_try[c];
        }
        bm /= static_cast<double>(C);
        for (size_t c = 0; c < C; ++c) b_try[c] -= bm;
      }
      const double next_obj = eval_obj(w_try, b_try);
      if (next_obj <= cur_obj + 1e-12) {
        max_delta = 0.0;
        for (size_t m = 0; m < M; ++m) max_delta = std::max(max_delta, std::fabs(w_try[m] - w[m]));
        if (fit_intercept) {
          for (size_t c = 0; c < C; ++c) max_delta = std::max(max_delta, std::fabs(b_try[c] - b[c]));
        }
        w.swap(w_try);
        if (fit_intercept) b.swap(b_try);
        cur_obj = next_obj;
        accepted = true;
        break;
      }
      step *= 0.5;
    }
    if (!accepted || max_delta <= tol) break;
  }

  double w_sum = 0.0;
  for (size_t m = 0; m < M; ++m) w_sum += w[m];
  const double prune_thr = std::max(1e-12, 1e-6 * w_sum);
  double kept_sum = 0.0;
  for (size_t m = 0; m < M; ++m) {
    if (w[m] < prune_thr) w[m] = 0.0;
    kept_sum += w[m];
  }
  if (simplex && kept_sum > 0.0) {
    for (size_t m = 0; m < M; ++m) w[m] /= kept_sum;
  }
  for (size_t m = 0; m < M; ++m) out_weights[m] = w[m];
  if (out_class_intercepts != nullptr) {
    for (size_t c = 0; c < C; ++c) out_class_intercepts[c] = fit_intercept ? b[c] : 0.0;
  }
}

void FitClassShareWeightsCoreCUDA(
    const double* d_X,
    const int* d_y_cls,
    const double* d_sw,
    const uint8_t* d_fids,
    int64_t n_rows,
    int skip_fold,
    double sum_w,
    int64_t used_rows,
    int n_models,
    int n_classes,
    double alpha,
    bool fit_intercept,
    int max_iter,
    double tol,
    const double* init_w,
    const double* init_b,
    double* out_weights,
    double* out_class_intercepts) {
  const size_t M = static_cast<size_t>(n_models);
  const size_t C = static_cast<size_t>(n_classes);
  const double equal = 1.0 / static_cast<double>(M);
  const double alpha_b = std::max(alpha, 1e-4);
  static constexpr double kMinIntercept = 1e-12;
  auto rescale = [](std::vector<double>* wv, std::vector<double>* bv) {
    double sum = 0.0;
    for (double x : *wv) sum += x;
    if (!(sum > 1e-300) || !std::isfinite(sum)) return false;
    for (double& x : *wv) x /= sum;
    for (double& x : *bv) x = std::max(x / sum, kMinIntercept);
    return true;
  };
  std::vector<double> w(M, equal);
  std::vector<double> b(fit_intercept ? C : 0, 0.01 / static_cast<double>(C));
  if (init_w != nullptr) {
    std::vector<double> w0(init_w, init_w + M), b0(b);
    if (fit_intercept && init_b != nullptr) std::copy_n(init_b, C, b0.begin());
    if (rescale(&w0, &b0)) {
      w.swap(w0);
      b.swap(b0);
    }
  }
  const double extra_row = 1.0 / static_cast<double>(std::max<int64_t>(1, used_rows));
  const size_t grad_w = 1, hess_w = grad_w + M, grad_b = hess_w + M * M, hess_b = grad_b + C, stats_sz = hess_b + C;

  ScopedDeviceBuf d_w, d_b, d_stats;
  d_w.Allocate(M * sizeof(double));
  d_b.Allocate(C * sizeof(double));
  d_stats.Allocate(stats_sz * sizeof(double));
  std::vector<double> total(stats_sz, 0.0);
  std::vector<double> b_pad(C, 0.0);
  const unsigned int grid = static_cast<unsigned int>(
      std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 1024LL));

  auto evaluate = [&](const std::vector<double>& cw, const std::vector<double>& cb, bool derivatives) {
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_w.ptr, cw.data(), M * sizeof(double), cudaMemcpyHostToDevice));
    if (fit_intercept) {
      std::copy(cb.begin(), cb.end(), b_pad.begin());
      CUDASUCCESS_OR_FATAL(cudaMemcpy(d_b.ptr, b_pad.data(), C * sizeof(double), cudaMemcpyHostToDevice));
    }
    const size_t n_clear = derivatives ? stats_sz : 1;
    CUDASUCCESS_OR_FATAL(cudaMemset(d_stats.ptr, 0, n_clear * sizeof(double)));
    MulticlassClassShareEvalKernel<<<grid, kBlockThreads>>>(
        d_X, d_y_cls, d_sw, d_fids, n_rows, n_models, n_classes, skip_fold,
        fit_intercept ? 1 : 0, derivatives ? 1 : 0,
        d_w.As<double>(), d_b.As<double>(), d_stats.As<double>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    CUDASUCCESS_OR_FATAL(cudaMemcpy(total.data(), d_stats.ptr, n_clear * sizeof(double), cudaMemcpyDeviceToHost));
    for (size_t k = 0; k < n_clear; ++k) total[k] /= sum_w;
    double reg_w = 0.0, reg_b = 0.0;
    for (double v : cw) reg_w += (v - equal) * (v - equal);
    double sum_b = 0.0, sum_log_b = 0.0;
    for (double v : cb) {
      reg_b += v * v;
      sum_b += v;
      sum_log_b += std::log(v);
    }
    const double extra_loss = extra_row * (std::log(1.0 + sum_b) - sum_log_b / static_cast<double>(C));
    return total[0] + 0.5 * alpha * reg_w + 0.5 * alpha_b * reg_b + extra_loss;
  };

  std::vector<double> dw(M), db(b.size()), gw(M), gb(b.size()), reg_grad_b(b.size()), w_try, b_try;
  auto try_line_search = [&](const std::vector<double>& dir_w, const std::vector<double>& dir_b,
                             double cur_obj, int max_ls, double* out_obj) {
    double step = 1.0;
    for (int ls = 0; ls < max_ls; ++ls, step *= 0.5) {
      w_try = w;
      b_try = b;
      for (size_t m = 0; m < M; ++m) w_try[m] = std::max(0.0, w[m] + step * dir_w[m]);
      if (*std::max_element(w_try.begin(), w_try.end()) <= 0.0) w_try = w;
      for (size_t c = 0; c < b.size(); ++c) b_try[c] = std::max(0.1 * b[c], b[c] + step * dir_b[c]);
      if (rescale(&w_try, &b_try)) {
        const double cand_obj = evaluate(w_try, b_try, false);
        if (std::isfinite(cand_obj) && cand_obj < cur_obj) {
          *out_obj = cand_obj;
          return true;
        }
      }
    }
    return false;
  };

  for (int it = 0; it < max_iter && (M > 1 || fit_intercept); ++it) {
    const double cur_obj = evaluate(w, b, true);
    std::fill(dw.begin(), dw.end(), 0.0);
    std::fill(gw.begin(), gw.end(), 0.0);
    const double sum_b = std::accumulate(b.begin(), b.end(), 0.0);
    for (size_t c = 0; c < b.size(); ++c) {
      const double extra_hit = 1.0 / b[c];
      reg_grad_b[c] = alpha_b * b[c] + extra_row * (1.0 / (1.0 + sum_b) - extra_hit / static_cast<double>(C));
      gb[c] = total[grad_b + c] + reg_grad_b[c];
      const double hess = total[hess_b + c] + alpha_b + extra_row * extra_hit * extra_hit / static_cast<double>(C);
      db[c] = -gb[c] / hess;
    }
    if (M > 1) {
      double along_scale = 0.0;
      for (double v : w) along_scale += alpha * (v - equal) * v;
      for (size_t c = 0; c < b.size(); ++c) along_scale += reg_grad_b[c] * b[c];
      std::vector<size_t> free_idx;
      std::vector<double> rhs;
      for (size_t m = 0; m < M; ++m) {
        const double g = total[grad_w + m] + alpha * (w[m] - equal) - along_scale;
        gw[m] = g;
        if (w[m] > 0.0 || g < 0.0) {
          free_idx.push_back(m);
          rhs.push_back(-g);
        }
      }
      const size_t F = free_idx.size();
      std::vector<double> Hf(F * F), sol(F);
      for (size_t r = 0; r < F; ++r) {
        for (size_t c = r; c < F; ++c) {
          Hf[r * F + c] = Hf[c * F + r] = total[hess_w + free_idx[r] * M + free_idx[c]];
        }
        Hf[r * F + r] += alpha + 1e-6;
      }
      if (!detail::SolveCholeskySPD(Hf, F, rhs, &sol)) {
        for (size_t r = 0; r < F; ++r) sol[r] = rhs[r] / Hf[r * F + r];
      }
      for (size_t r = 0; r < F; ++r) dw[free_idx[r]] = sol[r];
    }
    double next_obj = cur_obj;
    bool accepted = try_line_search(dw, db, cur_obj, 40, &next_obj);
    if (!accepted) {
      std::vector<double> sd_w(M, 0.0), sd_b(b.size(), 0.0);
      double max_dir = 0.0;
      if (M > 1) {
        for (size_t m = 0; m < M; ++m) {
          if (w[m] > 0.0 || gw[m] < 0.0) {
            sd_w[m] = -gw[m];
            max_dir = std::max(max_dir, std::fabs(sd_w[m]));
          }
        }
      }
      for (size_t c = 0; c < b.size(); ++c) {
        sd_b[c] = -b[c] * gb[c];
        max_dir = std::max(max_dir, std::fabs(sd_b[c]) / std::max(b[c], kMinIntercept));
      }
      if (max_dir > 0.0 && std::isfinite(max_dir)) {
        for (double& v : sd_w) v /= max_dir;
        for (double& v : sd_b) v /= max_dir;
        accepted = try_line_search(sd_w, sd_b, cur_obj, 40, &next_obj);
      }
    }
    if (!accepted) break;
    double max_delta = 0.0;
    for (size_t m = 0; m < M; ++m) max_delta = std::max(max_delta, std::fabs(w_try[m] - w[m]));
    for (size_t c = 0; c < b.size(); ++c) {
      const double denom = std::max(kMinIntercept, std::max(b[c], b_try[c]));
      max_delta = std::max(max_delta, std::fabs(b_try[c] - b[c]) / denom);
    }
    w.swap(w_try);
    b.swap(b_try);
    if (max_delta <= tol) break;
  }
  {
    std::vector<double> w_pruned = w;
    std::vector<double> b_pruned = b;
    bool changed = false;
    for (double& v : w_pruned) {
      if (v > 0.0 && v < 1e-6) {
        v = 0.0;
        changed = true;
      }
    }
    if (changed && rescale(&w_pruned, &b_pruned)) {
      const double obj_before = evaluate(w, b, false);
      const double obj_after = evaluate(w_pruned, b_pruned, false);
      if (std::isfinite(obj_after) && obj_after <= obj_before + 1e-9) {
        w.swap(w_pruned);
        b.swap(b_pruned);
      }
    }
  }
  std::copy(w.begin(), w.end(), out_weights);
  if (out_class_intercepts != nullptr) {
    std::fill_n(out_class_intercepts, C, 0.0);
    std::copy(b.begin(), b.end(), out_class_intercepts);
  }
}

__global__ void CountPosWeightRowsKernel(const double* __restrict__ sw,
                                         const uint8_t* __restrict__ fids,
                                         int64_t n_rows,
                                         CudaUll* __restrict__ fold_pos_cnt) {
  __shared__ CudaUll s_cnt[256];
  s_cnt[threadIdx.x] = 0ULL;
  __syncthreads();
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < n_rows; i += stride) {
    const double wi = (sw != nullptr) ? sw[i] : 1.0;
    if (wi > 0.0) {
      const int f = (fids != nullptr) ? static_cast<int>(fids[i]) : 0;
      atomicAdd(&s_cnt[f], 1ULL);
    }
  }
  __syncthreads();
  if (s_cnt[threadIdx.x] > 0ULL) {
    atomicAdd(&fold_pos_cnt[threadIdx.x], s_cnt[threadIdx.x]);
  }
}

void SelectMulticlassWeightsOnDevice(
    const double* d_X,
    const int* d_y_cls,
    const double* d_sw,
    const uint8_t* d_fids,
    const ValidationStatsDev& stats,
    int64_t n_rows,
    int n_models,
    int n_classes,
    bool simplex,
    const double* alphas,
    int num_alphas,
    bool fit_intercept,
    int max_iter,
    double tol,
    bool class_shares,
    double* out_weights,
    double* out_class_intercepts,
    double* out_best_alpha,
    double* out_cv_loss,
    double* d_oof_logits_out) {
  const size_t M = static_cast<size_t>(n_models);
  const size_t C = static_cast<size_t>(n_classes);
  const int eff_max_iter = (max_iter > 0) ? max_iter : 200;
  const double eff_tol = (tol > 0.0) ? tol : 1e-8;
  const double total_w = stats.sum_w;

  // Count positive-weight rows per fold if class_shares needs used_rows.
  std::vector<int64_t> fold_pos_cnt(256, 0);
  int64_t total_pos_rows = n_rows;
  if (class_shares) {
    ScopedDeviceBuf d_cnt;
    d_cnt.Allocate(256 * sizeof(CudaUll));
    CUDASUCCESS_OR_FATAL(cudaMemset(d_cnt.ptr, 0, 256 * sizeof(CudaUll)));
    const unsigned int g = static_cast<unsigned int>(
        std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 1024LL));
    CountPosWeightRowsKernel<<<g, kBlockThreads>>>(d_sw, d_fids, n_rows, d_cnt.As<CudaUll>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    CudaUll h_cnt[256];
    CUDASUCCESS_OR_FATAL(cudaMemcpy(h_cnt, d_cnt.ptr, sizeof(h_cnt), cudaMemcpyDeviceToHost));
    total_pos_rows = 0;
    for (int f = 0; f < 256; ++f) {
      fold_pos_cnt[static_cast<size_t>(f)] = static_cast<int64_t>(h_cnt[f]);
      total_pos_rows += static_cast<int64_t>(h_cnt[f]);
    }
  }

  ScopedDeviceBuf d_w, d_b, d_lw;
  d_w.Allocate(M * sizeof(double));
  d_b.Allocate(C * sizeof(double));
  d_lw.Allocate(2 * sizeof(double));
  const unsigned int grid = static_cast<unsigned int>(
      std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 1024LL));

  double chosen_alpha = alphas[0];
  double best_cv = std::numeric_limits<double>::infinity();
  bool final_solved = false;

  std::vector<int> uniq_folds;
  std::vector<double> fold_w;
  int fold_slot[256];
  std::fill(fold_slot, fold_slot + 256, 0);
  if (d_fids != nullptr) {
    for (int f = 0; f < 256; ++f) {
      if (stats.seen_folds[f] != 0u) {
        fold_slot[f] = static_cast<int>(uniq_folds.size());
        uniq_folds.push_back(f);
        fold_w.push_back(stats.fold_weight[f]);
      }
    }
  }

  if (d_fids != nullptr && uniq_folds.size() >= 2) {
    const size_t F = uniq_folds.size();
    std::vector<int> alpha_order(static_cast<size_t>(num_alphas));
    std::iota(alpha_order.begin(), alpha_order.end(), 0);
    std::stable_sort(alpha_order.begin(), alpha_order.end(),
                     [alphas](int a, int b) { return alphas[a] > alphas[b]; });

    std::vector<double> fold_alpha_loss(F * static_cast<size_t>(num_alphas), 0.0);
    std::vector<double> fold_alpha_w(F * static_cast<size_t>(num_alphas), 0.0);
    std::vector<uint8_t> fold_solved(F, 0u);
    std::vector<double> saved_w(F * static_cast<size_t>(num_alphas) * M, 0.0);
    std::vector<double> saved_b(F * static_cast<size_t>(num_alphas) * C, 0.0);

    for (size_t fi = 0; fi < F; ++fi) {
      const int fval = uniq_folds[fi];
      double tr_w = 0.0;
      for (size_t fj = 0; fj < F; ++fj) {
        if (fj != fi) tr_w += fold_w[fj];
      }
      if (!(tr_w > 0.0) || stats.fold_count[fval] == 0ULL) continue;
      fold_solved[fi] = 1u;
      std::vector<double> w_cur(M, 1.0 / static_cast<double>(M));
      std::vector<double> b_cur(C, 0.0);
      bool has_warm = false;
      const int64_t used_tr_rows = total_pos_rows - fold_pos_cnt[static_cast<size_t>(fval)];
      for (int ord = 0; ord < num_alphas; ++ord) {
        const int ai = alpha_order[static_cast<size_t>(ord)];
        if (class_shares) {
          FitClassShareWeightsCoreCUDA(
              d_X, d_y_cls, d_sw, d_fids, n_rows, fval, tr_w, used_tr_rows, n_models, n_classes,
              alphas[ai], fit_intercept, eff_max_iter, eff_tol,
              has_warm ? w_cur.data() : nullptr, has_warm ? b_cur.data() : nullptr,
              w_cur.data(), b_cur.data());
        } else {
          FitMulticlassNonNegativeLogisticCoreCUDA(
              d_X, d_y_cls, d_sw, d_fids, n_rows, fval, tr_w, n_models, n_classes,
              alphas[ai], fit_intercept, simplex, eff_max_iter, eff_tol,
              has_warm ? w_cur.data() : nullptr, has_warm ? b_cur.data() : nullptr,
              w_cur.data(), b_cur.data());
        }
        has_warm = true;
        std::copy_n(w_cur.data(), M,
                    saved_w.data() + (fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)) * M);
        std::copy_n(b_cur.data(), C,
                    saved_b.data() + (fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)) * C);

        // Evaluate held-out fold loss on GPU.
        CUDASUCCESS_OR_FATAL(cudaMemcpy(d_w.ptr, w_cur.data(), M * sizeof(double), cudaMemcpyHostToDevice));
        CUDASUCCESS_OR_FATAL(cudaMemcpy(d_b.ptr, b_cur.data(), C * sizeof(double), cudaMemcpyHostToDevice));
        CUDASUCCESS_OR_FATAL(cudaMemset(d_lw.ptr, 0, 2 * sizeof(double)));
        MulticlassEvalObjKernel<<<grid, kBlockThreads>>>(
            d_X, d_y_cls, d_sw, d_fids, n_rows, n_models, n_classes, fval, /*only_fold=*/1,
            fit_intercept ? 1 : 0, class_shares ? 1 : 0, d_w.As<double>(), d_b.As<double>(), d_lw.As<double>());
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
        double h_lw[2] = {0.0, 0.0};
        CUDASUCCESS_OR_FATAL(cudaMemcpy(h_lw, d_lw.ptr, sizeof(h_lw), cudaMemcpyDeviceToHost));
        fold_alpha_loss[fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)] = h_lw[0];
        fold_alpha_w[fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)] = h_lw[1];
      }
    }

    int best_ai = 0;
    bool any_valid_cv = false;
    for (int ai = 0; ai < num_alphas; ++ai) {
      double sl = 0.0, sw = 0.0;
      for (size_t fi = 0; fi < F; ++fi) {
        sl += fold_alpha_loss[fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)];
        sw += fold_alpha_w[fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)];
      }
      if (sw > 0.0) {
        const double loss_a = sl / sw;
        if (std::isfinite(loss_a) && loss_a < best_cv) {
          best_cv = loss_a;
          chosen_alpha = alphas[ai];
          best_ai = ai;
          any_valid_cv = true;
        }
      }
    }
    if (!any_valid_cv) {
      Log::Fatal("FLC_SelectMulticlassEnsembleWeightsCVCalibratedExCUDA: no usable CV folds with positive train and valid weight");
    }

    int solved_cnt = 0;
    for (size_t fi = 0; fi < F; ++fi) solved_cnt += (fold_solved[fi] != 0u) ? 1 : 0;
    std::vector<double> warm_w(M, 0.0), warm_b(C, 0.0);
    const double inv_solved = 1.0 / static_cast<double>(std::max(1, solved_cnt));
    for (size_t fi = 0; fi < F; ++fi) {
      if (fold_solved[fi] == 0u) continue;
      const double* sw_src = saved_w.data() + (fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(best_ai)) * M;
      const double* sb_src = saved_b.data() + (fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(best_ai)) * C;
      for (size_t m = 0; m < M; ++m) warm_w[m] += sw_src[m] * inv_solved;
      for (size_t c = 0; c < C; ++c) warm_b[c] += sb_src[c] * inv_solved;
    }

    std::vector<double> cb_final(C, 0.0);
    if (class_shares) {
      FitClassShareWeightsCoreCUDA(
          d_X, d_y_cls, d_sw, nullptr, n_rows, -1, total_w, total_pos_rows, n_models, n_classes,
          chosen_alpha, fit_intercept, eff_max_iter, eff_tol,
          warm_w.data(), warm_b.data(), out_weights, cb_final.data());
    } else {
      FitMulticlassNonNegativeLogisticCoreCUDA(
          d_X, d_y_cls, d_sw, nullptr, n_rows, -1, total_w, n_models, n_classes,
          chosen_alpha, fit_intercept, simplex, eff_max_iter, eff_tol,
          warm_w.data(), warm_b.data(), out_weights, fit_intercept ? cb_final.data() : nullptr);
    }
    if (out_class_intercepts != nullptr) std::copy_n(cb_final.data(), C, out_class_intercepts);

    if (d_oof_logits_out != nullptr) {
      std::vector<double> h_fw(F * M), h_fb(F * C);
      for (size_t fi = 0; fi < F; ++fi) {
        const double* wf = (fold_solved[fi] != 0u)
                               ? (saved_w.data() + (fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(best_ai)) * M)
                               : out_weights;
        const double* bf = (fold_solved[fi] != 0u)
                               ? (saved_b.data() + (fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(best_ai)) * C)
                               : cb_final.data();
        std::copy_n(wf, M, h_fw.data() + fi * M);
        std::copy_n(bf, C, h_fb.data() + fi * C);
      }
      ScopedDeviceBuf d_fw, d_fb, d_fslot;
      d_fw.Allocate(h_fw.size() * sizeof(double));
      d_fb.Allocate(h_fb.size() * sizeof(double));
      d_fslot.Allocate(256 * sizeof(int));
      CUDASUCCESS_OR_FATAL(cudaMemcpy(d_fw.ptr, h_fw.data(), h_fw.size() * sizeof(double), cudaMemcpyHostToDevice));
      CUDASUCCESS_OR_FATAL(cudaMemcpy(d_fb.ptr, h_fb.data(), h_fb.size() * sizeof(double), cudaMemcpyHostToDevice));
      CUDASUCCESS_OR_FATAL(cudaMemcpy(d_fslot.ptr, fold_slot, 256 * sizeof(int), cudaMemcpyHostToDevice));
      const int64_t total_nc = n_rows * static_cast<int64_t>(C);
      const unsigned int lg = static_cast<unsigned int>(
          std::min<int64_t>((total_nc + kBlockThreads - 1) / kBlockThreads, 4096LL));
      MulticlassBuildOOFLogitsKernel<<<lg, kBlockThreads>>>(
          d_X, d_fids, d_fslot.As<int>(), n_rows, n_models, n_classes, fit_intercept ? 1 : 0,
          d_fw.As<double>(), d_fb.As<double>(), d_oof_logits_out);
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
    }
    final_solved = true;
  }

  if (!final_solved) {
    std::vector<double> cb_local(C, 0.0);
    if (class_shares) {
      FitClassShareWeightsCoreCUDA(
          d_X, d_y_cls, d_sw, nullptr, n_rows, -1, total_w, total_pos_rows, n_models, n_classes,
          chosen_alpha, fit_intercept, eff_max_iter, eff_tol, nullptr, nullptr, out_weights, cb_local.data());
    } else {
      FitMulticlassNonNegativeLogisticCoreCUDA(
          d_X, d_y_cls, d_sw, nullptr, n_rows, -1, total_w, n_models, n_classes,
          chosen_alpha, fit_intercept, simplex, eff_max_iter, eff_tol, nullptr, nullptr,
          out_weights, fit_intercept ? cb_local.data() : nullptr);
    }
    if (out_class_intercepts != nullptr) std::copy_n(cb_local.data(), C, out_class_intercepts);

    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_w.ptr, out_weights, M * sizeof(double), cudaMemcpyHostToDevice));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_b.ptr, cb_local.data(), C * sizeof(double), cudaMemcpyHostToDevice));
    CUDASUCCESS_OR_FATAL(cudaMemset(d_lw.ptr, 0, 2 * sizeof(double)));
    MulticlassEvalObjKernel<<<grid, kBlockThreads>>>(
        d_X, d_y_cls, d_sw, nullptr, n_rows, n_models, n_classes, -1, 0,
        fit_intercept ? 1 : 0, class_shares ? 1 : 0, d_w.As<double>(), d_b.As<double>(), d_lw.As<double>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    double h_lw[2] = {0.0, 0.0};
    CUDASUCCESS_OR_FATAL(cudaMemcpy(h_lw, d_lw.ptr, sizeof(h_lw), cudaMemcpyDeviceToHost));
    best_cv = h_lw[0] / total_w;

    if (d_oof_logits_out != nullptr) {
      const int64_t total_nc = n_rows * static_cast<int64_t>(C);
      const unsigned int lg = static_cast<unsigned int>(
          std::min<int64_t>((total_nc + kBlockThreads - 1) / kBlockThreads, 4096LL));
      MulticlassBuildOOFLogitsKernel<<<lg, kBlockThreads>>>(
          d_X, nullptr, nullptr, n_rows, n_models, n_classes, fit_intercept ? 1 : 0,
          d_w.As<double>(), d_b.As<double>(), d_oof_logits_out);
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
    }
  }

  if (!std::isfinite(best_cv)) {
    Log::Fatal("FLC_SelectMulticlassEnsembleWeightsCVCalibratedExCUDA: numerical failure produced non-finite loss");
  }
  if (out_best_alpha != nullptr) *out_best_alpha = chosen_alpha;
  if (out_cv_loss != nullptr) *out_cv_loss = best_cv;
}

}  // namespace

void FitMulticlassTemperatureCVCUDA(
    const double* logits,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_classes,
    double min_temperature,
    double max_temperature,
    double min_rel_improve,
    int max_iter,
    double tol,
    int device_id,
    double* out_temperature,
    double* out_raw_cv_loss,
    double* out_cal_cv_loss,
    int* out_applied) {
  static const char* kName = "FLC_FitMulticlassTemperatureCVCUDA";
  CHECK_NOTNULL(logits);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(out_temperature);
  if (n_rows <= 0 || n_classes < 2) {
    Log::Fatal("%s: invalid dims n_rows=%" PRId64 ", n_classes=%d", kName, n_rows, n_classes);
  }
  const double eff_min_t = (min_temperature > 0.0) ? min_temperature : 0.25;
  const double eff_max_t = (max_temperature > 0.0) ? max_temperature : 4.0;
  if (!std::isfinite(eff_min_t) || !std::isfinite(eff_max_t) || !(eff_min_t > 0.0) || eff_min_t > eff_max_t) {
    Log::Fatal("%s: invalid temperature bounds [%g, %g]", kName, min_temperature, max_temperature);
  }
  const double eff_min_rel = (min_rel_improve >= 0.0) ? min_rel_improve : 1e-4;
  if (!std::isfinite(eff_min_rel)) {
    Log::Fatal("%s: min_rel_improve must be finite", kName);
  }

  const int dev = ResolveEnsembleCudaDevice(
      kName, device_id,
      {{logits, "logits"}, {y, "y"}, {sample_weight, "sample_weight"}, {fold_ids, "fold_ids"}});
  ScopedCudaDevice dev_guard(dev);
  CheckCUDADeviceSupportsThisBuild(dev);

  DeviceInputView<double> d_logits, d_y, d_sw;
  DeviceInputView<uint8_t> d_fids;
  d_logits.Bind(kName, logits, static_cast<size_t>(n_rows) * static_cast<size_t>(n_classes), "logits");
  d_y.Bind(kName, y, static_cast<size_t>(n_rows), "y");
  d_sw.Bind(kName, sample_weight, static_cast<size_t>(n_rows), "sample_weight");
  d_fids.Bind(kName, fold_ids, static_cast<size_t>(n_rows), "fold_ids");

  ScopedDeviceBuf d_y_cls;
  d_y_cls.Allocate(static_cast<size_t>(n_rows) * sizeof(int));
  const ValidationStatsDev stats = RunValidationGPU(
      kName, d_logits.ptr, d_y.ptr, d_sw.ptr, d_fids.ptr, n_rows, static_cast<int64_t>(n_classes),
      /*check_x=*/true, /*check_soft=*/false, n_classes, d_y_cls.As<int>());

  FitMulticlassTemperatureOnDevice(
      d_logits.ptr, d_y_cls.As<int>(), d_sw.ptr, d_fids.ptr, stats, n_rows, n_classes,
      eff_min_t, eff_max_t, eff_min_rel, max_iter, tol,
      out_temperature, out_raw_cv_loss, out_cal_cv_loss, out_applied);
}

void SelectMulticlassEnsembleWeightsCVCalibratedExCUDA(
    const double* X,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_models,
    int n_classes,
    bool simplex,
    const double* alphas,
    int num_alphas,
    bool fit_intercept,
    bool calibrate_temperature,
    double min_temperature,
    double max_temperature,
    double min_rel_improve,
    int max_iter,
    double tol,
    int forest_shares,
    double min_rel_softmax_gain,
    int device_id,
    double* out_weights,
    double* out_class_intercepts,
    double* out_best_alpha,
    double* out_cv_loss,
    double* out_temperature,
    int* out_temp_applied,
    int* out_class_shares) {
  static const char* kName = "FLC_SelectMulticlassEnsembleWeightsCVCalibratedExCUDA";
  CHECK_NOTNULL(X);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(alphas);
  CHECK_NOTNULL(out_weights);
  if (n_rows <= 0 || n_models <= 0 || n_classes < 2 || num_alphas <= 0) {
    Log::Fatal("%s: invalid dims n_rows=%" PRId64 ", n_models=%d, n_classes=%d, num_alphas=%d",
               kName, n_rows, n_models, n_classes, num_alphas);
  }
  for (int ai = 0; ai < num_alphas; ++ai) {
    if (!std::isfinite(alphas[ai]) || alphas[ai] < 0.0) {
      Log::Fatal("%s: alphas[%d] (%g) must be finite and >= 0", kName, ai, alphas[ai]);
    }
  }
  if (forest_shares != 0) {
    if (out_class_shares == nullptr) {
      Log::Fatal("%s: out_class_shares must not be null with forest_shares.", kName);
    }
    if (!std::isfinite(min_rel_softmax_gain) || !(min_rel_softmax_gain < 1.0)) {
      Log::Fatal("%s: min_rel_softmax_gain (%g) must be finite and below 1.", kName, min_rel_softmax_gain);
    }
  }
  if (calibrate_temperature) {
    const double eff_min_t = (min_temperature > 0.0) ? min_temperature : 0.25;
    const double eff_max_t = (max_temperature > 0.0) ? max_temperature : 4.0;
    if (!std::isfinite(eff_min_t) || !std::isfinite(eff_max_t) || !(eff_min_t > 0.0) || eff_min_t > eff_max_t) {
      Log::Fatal("%s: invalid temperature bounds [%g, %g]", kName, min_temperature, max_temperature);
    }
    const double eff_min_rel = (min_rel_improve >= 0.0) ? min_rel_improve : 1e-4;
    if (!std::isfinite(eff_min_rel)) {
      Log::Fatal("%s: min_rel_improve must be finite", kName);
    }
  }

  const int dev = ResolveEnsembleCudaDevice(
      kName, device_id,
      {{X, "X"}, {y, "y"}, {sample_weight, "sample_weight"}, {fold_ids, "fold_ids"}});
  ScopedCudaDevice dev_guard(dev);
  CheckCUDADeviceSupportsThisBuild(dev);

  const int64_t row_stride = static_cast<int64_t>(n_models) * n_classes;
  DeviceInputView<double> d_X, d_y, d_sw;
  DeviceInputView<uint8_t> d_fids;
  d_X.Bind(kName, X, static_cast<size_t>(n_rows) * static_cast<size_t>(row_stride), "X");
  d_y.Bind(kName, y, static_cast<size_t>(n_rows), "y");
  d_sw.Bind(kName, sample_weight, static_cast<size_t>(n_rows), "sample_weight");
  d_fids.Bind(kName, fold_ids, static_cast<size_t>(n_rows), "fold_ids");

  ScopedDeviceBuf d_y_cls;
  d_y_cls.Allocate(static_cast<size_t>(n_rows) * sizeof(int));
  const ValidationStatsDev stats = RunValidationGPU(
      kName, d_X.ptr, d_y.ptr, d_sw.ptr, d_fids.ptr, n_rows, row_stride,
      /*check_x=*/true, /*check_soft=*/false, n_classes, d_y_cls.As<int>());

  auto run_softmax_calibrated = [&](double* w_dst, double* b_dst, double* alpha_dst, double* loss_dst,
                                    double* temp_dst, int* applied_dst) {
    ScopedDeviceBuf d_oof_logits;
    if (calibrate_temperature) {
      d_oof_logits.Allocate(static_cast<size_t>(n_rows) * static_cast<size_t>(n_classes) * sizeof(double));
    }
    double cv_loss = 0.0;
    SelectMulticlassWeightsOnDevice(
        d_X.ptr, d_y_cls.As<int>(), d_sw.ptr, d_fids.ptr, stats, n_rows, n_models, n_classes,
        simplex, alphas, num_alphas, fit_intercept, max_iter, tol, /*class_shares=*/false,
        w_dst, b_dst, alpha_dst, &cv_loss,
        calibrate_temperature ? d_oof_logits.As<double>() : nullptr);

    double temp = 1.0;
    int applied = 0;
    if (calibrate_temperature) {
      double raw_t_cv = cv_loss, cal_t_cv = cv_loss;
      FitMulticlassTemperatureOnDevice(
          d_oof_logits.As<double>(), d_y_cls.As<int>(), d_sw.ptr, d_fids.ptr, stats,
          n_rows, n_classes, min_temperature, max_temperature, min_rel_improve,
          50, tol, &temp, &raw_t_cv, &cal_t_cv, &applied);
      if (applied != 0 && std::isfinite(temp) && temp > 0.0) {
        const double inv_t = 1.0 / temp;
        for (int m = 0; m < n_models; ++m) w_dst[m] *= inv_t;
        if (b_dst != nullptr) {
          for (int c = 0; c < n_classes; ++c) b_dst[c] *= inv_t;
        }
        cv_loss = cal_t_cv;
      }
    }
    if (loss_dst != nullptr) *loss_dst = cv_loss;
    if (temp_dst != nullptr) *temp_dst = temp;
    if (applied_dst != nullptr) *applied_dst = applied;
  };

  if (forest_shares == 0) {
    run_softmax_calibrated(out_weights, out_class_intercepts, out_best_alpha, out_cv_loss,
                           out_temperature, out_temp_applied);
    if (out_class_shares != nullptr) *out_class_shares = 0;
    return;
  }

  // forest_shares != 0: compare class_shares vs softmax out-of-fold.
  int pos_folds = 0;
  if (d_fids.ptr != nullptr) {
    for (int f = 0; f < 256; ++f) {
      if (stats.seen_folds[f] != 0u && stats.fold_weight[f] > 0.0) ++pos_folds;
    }
  }
  const bool has_cv = (pos_folds >= 2);
  double share_alpha = 0.0;
  double share_loss = 0.0;
  SelectMulticlassWeightsOnDevice(
      d_X.ptr, d_y_cls.As<int>(), d_sw.ptr, has_cv ? d_fids.ptr : nullptr, stats,
      n_rows, n_models, n_classes, simplex, alphas, num_alphas, fit_intercept, max_iter, tol,
      /*class_shares=*/true, out_weights, out_class_intercepts, &share_alpha, &share_loss, nullptr);

  const double eff_gain = (min_rel_softmax_gain < 0.0) ? 0.005 : min_rel_softmax_gain;
  if (has_cv) {
    std::vector<double> w_sm(static_cast<size_t>(n_models));
    std::vector<double> b_sm(static_cast<size_t>(n_classes));
    double alpha_sm = 0.0, loss_sm = 0.0, temp_sm = 1.0;
    int app_sm = 0;
    run_softmax_calibrated(w_sm.data(), b_sm.data(), &alpha_sm, &loss_sm, &temp_sm, &app_sm);
    if (loss_sm < share_loss * (1.0 - eff_gain)) {
      std::copy(w_sm.begin(), w_sm.end(), out_weights);
      if (out_class_intercepts != nullptr) std::copy(b_sm.begin(), b_sm.end(), out_class_intercepts);
      if (out_best_alpha != nullptr) *out_best_alpha = alpha_sm;
      if (out_cv_loss != nullptr) *out_cv_loss = loss_sm;
      if (out_temperature != nullptr) *out_temperature = temp_sm;
      if (out_temp_applied != nullptr) *out_temp_applied = app_sm;
      *out_class_shares = 0;
      return;
    }
  }
  if (out_best_alpha != nullptr) *out_best_alpha = share_alpha;
  if (out_cv_loss != nullptr) *out_cv_loss = share_loss;
  if (out_temperature != nullptr) *out_temperature = 1.0;
  if (out_temp_applied != nullptr) *out_temp_applied = 0;
  *out_class_shares = 1;
}

}  // namespace Falcata

#endif  // USE_CUDA
