/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_ensemble_trainer.hpp"

#include <Falcata/cuda/cuda_utils.hu>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace Falcata {

namespace {

constexpr int kEnsembleBlock = 256;

__global__ void EnsembleFillDoubleKernel(double* out, const double val, const data_size_t n) {
  const data_size_t idx = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    out[idx] = val;
  }
}

__global__ void EnsembleFillScoreKernel(score_t* out, const score_t val, const data_size_t n) {
  const data_size_t idx = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    out[idx] = val;
  }
}

__global__ void EnsembleGatherDoubleKernel(const double* __restrict__ src,
                                           const data_size_t* __restrict__ indices,
                                           const data_size_t n,
                                           double* __restrict__ out) {
  const data_size_t pos = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pos < n) {
    out[pos] = src[indices[pos]];
  }
}

__global__ void EnsembleScatterOOFKernel(const double* __restrict__ src,
                                         const data_size_t* __restrict__ indices,
                                         const data_size_t n,
                                         const int src_is_packed,
                                         const int apply_sigmoid,
                                         const double sigmoid,
                                         double* __restrict__ dst_group) {
  const data_size_t pos = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pos < n) {
    const data_size_t row = indices[pos];
    double s = (src_is_packed != 0) ? src[pos] : src[row];
    if (apply_sigmoid != 0) {
      s = 1.0 / (1.0 + exp(-sigmoid * s));
    }
    dst_group[row] = s;
  }
}

template <bool WRITE_HESS>
__global__ void EnsembleRegressionL2GradKernel(
    const double* __restrict__ scores,
    const double const_score,
    const label_t* __restrict__ labels,
    const label_t* __restrict__ data_weights,
    const uint8_t* __restrict__ row_mult,
    const data_size_t first_active_row,
    const data_size_t num_data,
    score_t* __restrict__ out_grads,
    score_t* __restrict__ out_hess) {
  const data_size_t idx = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_data) {
    return;
  }
  // For excluded rows (row_mult[idx] == 0), write the exact scaled grad/hess of first_active_row
  // so CUDAGradientDiscretizer's min/max reduction over [0, num_data) sees zero held-out leakage
  // and matches standalone GBDT::ApplyRowMultToGradients bit-for-bit.
  const bool excluded = (row_mult != nullptr && row_mult[idx] == 0u);
  const data_size_t src = excluded ? first_active_row : idx;
  const uint8_t mult = (row_mult != nullptr) ? row_mult[src] : 1u;
  const double s_val = (scores != nullptr) ? scores[src] : const_score;
  score_t g_val;
  score_t h_val;
  if (data_weights != nullptr) {
    const double dw = static_cast<double>(data_weights[src]);
    g_val = static_cast<score_t>((s_val - static_cast<double>(labels[src])) * dw);
    h_val = static_cast<score_t>(dw);
  } else {
    g_val = static_cast<score_t>(s_val - static_cast<double>(labels[src]));
    h_val = static_cast<score_t>(1.0f);
  }
  if (mult > 1u) {
    const float mf = static_cast<float>(mult);
    g_val = static_cast<score_t>(g_val * mf);
    h_val = static_cast<score_t>(h_val * mf);
  }
  out_grads[idx] = g_val;
  if constexpr (WRITE_HESS) {
    out_hess[idx] = h_val;
  }
}

__device__ __forceinline__ void EnsembleFocalGradHess(
    const double score, const int label, const double sigmoid,
    const double gamma_pos, const double gamma_neg, const double pos_margin,
    double* out_g, double* out_h) {
  const bool is_pos = (label > 0);
  const double gamma = is_pos ? gamma_pos : ((gamma_neg > 0.0) ? gamma_neg : gamma_pos);
  const double x = is_pos ? (sigmoid * score - pos_margin) : (-sigmoid * score);
  double pt, qt, log_pt;
  if (x >= 0.0) {
    const double emx = exp(-x);
    const double inv = 1.0 / (1.0 + emx);
    pt = inv;
    qt = emx * inv;
    log_pt = -log1p(emx);
  } else {
    const double ex = exp(x);
    const double inv = 1.0 / (1.0 + ex);
    pt = ex * inv;
    qt = inv;
    log_pt = x - log1p(ex);
  }
  if (gamma == 0.0) {
    *out_g = -static_cast<double>(label) * sigmoid * qt;
    *out_h = sigmoid * sigmoid * pt * qt;
    return;
  }
  const double qg = (gamma == 1.0) ? qt : (gamma == 2.0 ? qt * qt : pow(qt, gamma));
  *out_g = static_cast<double>(label) * sigmoid * qg * (gamma * pt * log_pt - qt);
  const double h_exact = sigmoid * sigmoid * pt * qg *
      (gamma * (qt - gamma * pt) * log_pt + (2.0 * gamma + 1.0) * qt);
  const double h_gn = sigmoid * sigmoid * pt * qg * qt;
  *out_h = (h_exact > h_gn) ? h_exact : h_gn;
}

template <bool USE_FOCAL>
__global__ void EnsembleBinaryGradKernel(
    const double* __restrict__ scores,
    const double const_score,
    const label_t* __restrict__ labels,
    const label_t* __restrict__ data_weights,
    const uint8_t* __restrict__ row_mult,
    const data_size_t first_active_row,
    const double sigmoid,
    const double label_w_neg,
    const double label_w_pos,
    const double focal_gamma,
    const double asl_gamma_neg,
    const double binary_pos_margin,
    const data_size_t num_data,
    score_t* __restrict__ out_grads,
    score_t* __restrict__ out_hess) {
  const data_size_t idx = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_data) {
    return;
  }
  const bool excluded = (row_mult != nullptr && row_mult[idx] == 0u);
  const data_size_t src = excluded ? first_active_row : idx;
  const uint8_t mult = (row_mult != nullptr) ? row_mult[src] : 1u;
  const int is_pos = (labels[src] > 0) ? 1 : 0;
  const int label = is_pos ? 1 : -1;
  const double lw = is_pos ? label_w_pos : label_w_neg;
  const bool use_lw = (label_w_neg != 1.0 || label_w_pos != 1.0);
  const double s_val = (scores != nullptr) ? scores[src] : const_score;

  score_t g_val;
  score_t h_val;
  if constexpr (USE_FOCAL) {
    double g = 0.0;
    double h = 0.0;
    EnsembleFocalGradHess(s_val, label, sigmoid, focal_gamma, asl_gamma_neg, binary_pos_margin, &g, &h);
    double w = use_lw ? lw : 1.0;
    if (data_weights != nullptr) {
      w *= static_cast<double>(data_weights[src]);
    }
    g_val = static_cast<score_t>(g * w);
    h_val = static_cast<score_t>(h * w);
  } else {
    const double response = -label * sigmoid / (1.0f + exp(label * sigmoid * s_val));
    const double abs_response = fabs(response);
    if (data_weights == nullptr) {
      if (use_lw) {
        g_val = static_cast<score_t>(response * lw);
        h_val = static_cast<score_t>(abs_response * (sigmoid - abs_response) * lw);
      } else {
        g_val = static_cast<score_t>(response);
        h_val = static_cast<score_t>(abs_response * (sigmoid - abs_response));
      }
    } else {
      const double dw = static_cast<double>(data_weights[src]);
      if (use_lw) {
        g_val = static_cast<score_t>(response * lw * dw);
        h_val = static_cast<score_t>(abs_response * (sigmoid - abs_response) * lw * dw);
      } else {
        g_val = static_cast<score_t>(response * dw);
        h_val = static_cast<score_t>(abs_response * (sigmoid - abs_response) * dw);
      }
    }
  }
  if (mult > 1u) {
    const float mf = static_cast<float>(mult);
    g_val = static_cast<score_t>(g_val * mf);
    h_val = static_cast<score_t>(h_val * mf);
  }
  out_grads[idx] = g_val;
  out_hess[idx] = h_val;
}

__global__ void EnsembleValidLossSumKernel(
    const double* __restrict__ scores,
    const label_t* __restrict__ labels,
    const label_t* __restrict__ data_weights,
    const data_size_t* __restrict__ valid_indices,
    const data_size_t num_valid,
    const int metric_kind,
    const double sigmoid,
    const double focal_gamma,
    const double focal_alpha,
    const double score_offset,
    double* __restrict__ out_sum_loss) {
  __shared__ double s_sum[kEnsembleBlock / 32];
  double acc = 0.0;
  const bool is_cal_logloss = (metric_kind == static_cast<int>(EnsembleValidMetricKind::kBinaryLoglossCalibrated));
  const bool is_logloss = (metric_kind == static_cast<int>(EnsembleValidMetricKind::kBinaryLogloss)) || is_cal_logloss;
  const bool is_cal_focal = (metric_kind == static_cast<int>(EnsembleValidMetricKind::kBinaryFocalCalibrated));
  const bool is_focal = (metric_kind == static_cast<int>(EnsembleValidMetricKind::kBinaryFocal)) || is_cal_focal;
  for (data_size_t pos = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       pos < num_valid;
       pos += static_cast<data_size_t>(gridDim.x) * blockDim.x) {
    const data_size_t row = valid_indices[pos];
    const double w = (data_weights != nullptr) ? static_cast<double>(data_weights[row]) : 1.0;
    const double s = scores[row];
    if (is_logloss) {
      const double s_eff = is_cal_logloss ? (s + score_offset) : s;
      const bool is_pos = (labels[row] > 0);
      const double prob = 1.0 / (1.0 + exp(-sigmoid * s_eff));
      const double pt = is_pos ? prob : (1.0 - prob);
      const double pt_safe = (pt > static_cast<double>(kEpsilon)) ? pt : static_cast<double>(kEpsilon);
      acc += w * (-log(pt_safe));
    } else if (is_focal) {
      const double s_eff = is_cal_focal ? (s + score_offset) : s;
      const bool is_pos = (labels[row] > 0);
      const double prob = 1.0 / (1.0 + exp(-sigmoid * s_eff));
      const double pt = is_pos ? prob : (1.0 - prob);
      const double qt = 1.0 - pt;
      const double pt_safe = (pt > static_cast<double>(kEpsilon)) ? pt : static_cast<double>(kEpsilon);
      const double mod = (focal_gamma == 0.0) ? 1.0 :
                         (focal_gamma == 1.0 ? qt : (focal_gamma == 2.0 ? qt * qt : pow(qt, focal_gamma)));
      const double alpha_w = (focal_alpha >= 0.0) ? (is_pos ? focal_alpha : (1.0 - focal_alpha)) : 1.0;
      acc += w * (-alpha_w * mod * log(pt_safe));
    } else {
      const double diff = s - static_cast<double>(labels[row]);
      acc += w * diff * diff;
    }
  }
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) {
    s_sum[warp] = acc;
  }
  __syncthreads();
  if (warp == 0) {
    double v = (lane < (kEnsembleBlock / 32)) ? s_sum[lane] : 0.0;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0) {
      atomicAdd(out_sum_loss, v);
    }
  }
}

}  // namespace

__global__ void EnsembleAddScalarDoubleKernel(double* out, double delta, data_size_t n) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] += delta;
  }
}

__global__ void EnsembleScaleDoubleKernel(double* out, double scale, data_size_t n) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = (scale == 0.0) ? 0.0 : (out[i] * scale);
  }
}

void EnsembleLaunchFillDouble(double* out, const double val, const data_size_t n, cudaStream_t stream) {
  if (n <= 0) {
    return;
  }
  const int blocks = CUDABlockCount(n, kEnsembleBlock);
  EnsembleFillDoubleKernel<<<blocks, kEnsembleBlock, 0, stream>>>(out, val, n);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void EnsembleLaunchFillScore(score_t* out, const score_t val, const data_size_t n, cudaStream_t stream) {
  if (n <= 0) {
    return;
  }
  const int blocks = CUDABlockCount(n, kEnsembleBlock);
  EnsembleFillScoreKernel<<<blocks, kEnsembleBlock, 0, stream>>>(out, val, n);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void EnsembleLaunchAddScalarDouble(double* out, const double delta, const data_size_t n, cudaStream_t stream) {
  if (n <= 0 || delta == 0.0) {
    return;
  }
  const int blocks = CUDABlockCount(n, kEnsembleBlock);
  EnsembleAddScalarDoubleKernel<<<blocks, kEnsembleBlock, 0, stream>>>(out, delta, n);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void EnsembleLaunchScaleDouble(double* out, const double scale, const data_size_t n, cudaStream_t stream) {
  if (n <= 0 || scale == 1.0) {
    return;
  }
  const int blocks = CUDABlockCount(n, kEnsembleBlock);
  EnsembleScaleDoubleKernel<<<blocks, kEnsembleBlock, 0, stream>>>(out, scale, n);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void EnsembleLaunchGatherDouble(const double* src, const data_size_t* indices, const data_size_t n,
                                double* out, cudaStream_t stream) {
  if (n <= 0) {
    return;
  }
  const int blocks = CUDABlockCount(n, kEnsembleBlock);
  EnsembleGatherDoubleKernel<<<blocks, kEnsembleBlock, 0, stream>>>(src, indices, n, out);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void EnsembleLaunchScatterOOF(const double* src, const data_size_t* indices, const data_size_t n,
                              const bool src_is_packed, const bool apply_sigmoid, const double sigmoid,
                              double* dst_group, cudaStream_t stream) {
  if (n <= 0) {
    return;
  }
  const int blocks = CUDABlockCount(n, kEnsembleBlock);
  EnsembleScatterOOFKernel<<<blocks, kEnsembleBlock, 0, stream>>>(
      src, indices, n, src_is_packed ? 1 : 0, apply_sigmoid ? 1 : 0, sigmoid, dst_group);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void EnsembleLaunchRegressionL2Gradients(
    const double* scores, const label_t* labels, const label_t* data_weights,
    const uint8_t* row_mult, const data_size_t first_active_row, const data_size_t num_data,
    score_t* out_grads, score_t* out_hess, const bool write_hess, cudaStream_t stream,
    const double const_score) {
  if (num_data <= 0) {
    return;
  }
  const int blocks = CUDABlockCount(num_data, kEnsembleBlock);
  if (write_hess) {
    EnsembleRegressionL2GradKernel<true><<<blocks, kEnsembleBlock, 0, stream>>>(
        scores, const_score, labels, data_weights, row_mult, first_active_row, num_data, out_grads, out_hess);
  } else {
    EnsembleRegressionL2GradKernel<false><<<blocks, kEnsembleBlock, 0, stream>>>(
        scores, const_score, labels, data_weights, row_mult, first_active_row, num_data, out_grads, out_hess);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void EnsembleLaunchBinaryGradients(
    const double* scores, const label_t* labels, const label_t* data_weights,
    const uint8_t* row_mult, const data_size_t first_active_row,
    const double sigmoid, const double label_w_neg, const double label_w_pos, const double focal_gamma,
    const double asl_gamma_neg, const double binary_pos_margin,
    const data_size_t num_data, score_t* out_grads, score_t* out_hess, cudaStream_t stream,
    const double const_score) {
  if (num_data <= 0) {
    return;
  }
  const int blocks = CUDABlockCount(num_data, kEnsembleBlock);
  if (focal_gamma > 0.0 || asl_gamma_neg > 0.0 || binary_pos_margin > 0.0) {
    EnsembleBinaryGradKernel<true><<<blocks, kEnsembleBlock, 0, stream>>>(
        scores, const_score, labels, data_weights, row_mult, first_active_row,
        sigmoid, label_w_neg, label_w_pos, focal_gamma, asl_gamma_neg, binary_pos_margin,
        num_data, out_grads, out_hess);
  } else {
    EnsembleBinaryGradKernel<false><<<blocks, kEnsembleBlock, 0, stream>>>(
        scores, const_score, labels, data_weights, row_mult, first_active_row,
        sigmoid, label_w_neg, label_w_pos, 0.0, 0.0, 0.0,
        num_data, out_grads, out_hess);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void EnsembleLaunchValidLossSum(
    const double* scores, const label_t* labels, const label_t* data_weights,
    const data_size_t* valid_indices, const data_size_t num_valid,
    const EnsembleValidMetricKind metric_kind, const double sigmoid,
    const double focal_gamma, const double focal_alpha, const double score_offset,
    double* out_sum_loss, cudaStream_t stream, const bool zero_output) {
  if (zero_output) {
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(out_sum_loss, 0, sizeof(double), stream));
  }
  if (num_valid <= 0) {
    return;
  }
  const int blocks = std::min(512, CUDABlockCount(num_valid, kEnsembleBlock));
  EnsembleValidLossSumKernel<<<blocks, kEnsembleBlock, 0, stream>>>(
      scores, labels, data_weights, valid_indices, num_valid,
      static_cast<int>(metric_kind), sigmoid, focal_gamma, focal_alpha, score_offset, out_sum_loss);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

namespace {

__global__ void EnsembleMemberRowMultStatsKernel(
    const label_t* __restrict__ labels,
    const label_t* __restrict__ data_weights,
    const uint8_t* __restrict__ row_mult,
    const data_size_t num_data,
    const int is_binary,
    EnsembleMemberInitStats* __restrict__ out_stats) {
  static_assert(kEnsembleBlock == 256, "Second-stage warp reduction assumes 8 warps (kEnsembleBlock == 256).");
  __shared__ double s_sum_l[kEnsembleBlock / 32];
  __shared__ double s_sum_w[kEnsembleBlock / 32];
  __shared__ uint32_t s_pos[kEnsembleBlock / 32];
  __shared__ uint32_t s_neg[kEnsembleBlock / 32];
  __shared__ uint32_t s_gt1[kEnsembleBlock / 32];

  double loc_l = 0.0;
  double loc_w = 0.0;
  uint32_t loc_pos = 0u;
  uint32_t loc_neg = 0u;
  uint32_t loc_gt1 = 0u;

  for (data_size_t i = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < num_data;
       i += static_cast<data_size_t>(gridDim.x) * blockDim.x) {
    const uint8_t rm = (row_mult != nullptr) ? row_mult[i] : 1u;
    if (rm == 0u) {
      continue;
    }
    if (rm > 1u) {
      loc_gt1 = 1u;
    }
    double w = (data_weights != nullptr) ? static_cast<double>(data_weights[i]) : 1.0;
    if (rm > 1u) {
      w *= static_cast<double>(rm);
    }
    if (is_binary != 0) {
      if (labels[i] > 0) {
        ++loc_pos;
        loc_l += w;
      } else {
        ++loc_neg;
      }
    } else {
      loc_l += static_cast<double>(labels[i]) * w;
    }
    loc_w += w;
  }

  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    loc_l += __shfl_down_sync(0xffffffffu, loc_l, off);
    loc_w += __shfl_down_sync(0xffffffffu, loc_w, off);
    loc_pos += __shfl_down_sync(0xffffffffu, loc_pos, off);
    loc_neg += __shfl_down_sync(0xffffffffu, loc_neg, off);
    loc_gt1 |= __shfl_down_sync(0xffffffffu, loc_gt1, off);
  }
  if (lane == 0) {
    s_sum_l[warp] = loc_l;
    s_sum_w[warp] = loc_w;
    s_pos[warp] = loc_pos;
    s_neg[warp] = loc_neg;
    s_gt1[warp] = loc_gt1;
  }
  __syncthreads();
  if (warp == 0) {
    constexpr int kWarps = kEnsembleBlock / 32;
    double vl = (lane < kWarps) ? s_sum_l[lane] : 0.0;
    double vw = (lane < kWarps) ? s_sum_w[lane] : 0.0;
    uint32_t vp = (lane < kWarps) ? s_pos[lane] : 0u;
    uint32_t vn = (lane < kWarps) ? s_neg[lane] : 0u;
    uint32_t vg = (lane < kWarps) ? s_gt1[lane] : 0u;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      vl += __shfl_down_sync(0xffffffffu, vl, off);
      vw += __shfl_down_sync(0xffffffffu, vw, off);
      vp += __shfl_down_sync(0xffffffffu, vp, off);
      vn += __shfl_down_sync(0xffffffffu, vn, off);
      vg |= __shfl_down_sync(0xffffffffu, vg, off);
    }
    if (lane == 0) {
      atomicAdd(&out_stats->sum_l, vl);
      atomicAdd(&out_stats->sum_w, vw);
      if (vp > 0u) atomicAdd(&out_stats->cnt_pos, vp);
      if (vn > 0u) atomicAdd(&out_stats->cnt_neg, vn);
      if (vg != 0u) atomicOr(&out_stats->has_gt1, 1u);
    }
  }
}

}  // namespace

void EnsembleLaunchMemberRowMultStats(
    const label_t* labels, const label_t* data_weights, const uint8_t* row_mult,
    const data_size_t num_data, const bool is_binary,
    EnsembleMemberInitStats* out_stats, cudaStream_t stream) {
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(out_stats, 0, sizeof(EnsembleMemberInitStats), stream));
  if (num_data <= 0) {
    return;
  }
  const int blocks = std::min(512, CUDABlockCount(num_data, kEnsembleBlock));
  EnsembleMemberRowMultStatsKernel<<<blocks, kEnsembleBlock, 0, stream>>>(
      labels, data_weights, row_mult, num_data, is_binary ? 1 : 0, out_stats);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

namespace {

__global__ void EnsembleBreimanAccumLeafKernel(
    const int* __restrict__ row_to_leaf,
    const data_size_t* __restrict__ bag_indices,
    const data_size_t bag_cnt,
    const label_t* __restrict__ labels,
    const label_t* __restrict__ data_weights,
    const uint8_t* __restrict__ row_mult,
    const double label_w_neg,
    const double label_w_pos,
    const int num_leaves,
    double* __restrict__ sum_wy,
    double* __restrict__ sum_w) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= bag_cnt) {
    return;
  }
  const data_size_t row = (bag_indices != nullptr) ? __ldg(bag_indices + i) : i;
  const uint8_t rm = (row_mult != nullptr) ? __ldg(row_mult + row) : 1u;
  if (rm == 0u) {
    return;
  }
  const int leaf = (num_leaves == 1) ? 0 : __ldg(row_to_leaf + row);
  if (leaf < 0 || leaf >= num_leaves) {
    return;
  }
  const bool is_pos = (__ldg(labels + row) > 0);
  double w = (data_weights != nullptr) ? static_cast<double>(__ldg(data_weights + row)) : 1.0;
  if (rm > 1u) {
    w *= static_cast<double>(rm);
  }
  w *= is_pos ? label_w_pos : label_w_neg;
  if (w <= 0.0) {
    return;
  }
  atomicAdd(sum_w + leaf, w);
  if (is_pos) {
    atomicAdd(sum_wy + leaf, w);
  }
}

__global__ void EnsembleBreimanFinalizeLeafKernel(
    const double* __restrict__ sum_wy,
    const double* __restrict__ sum_w,
    const double safe_prior,
    const double safe_alpha,
    const double inv_sig,
    const int num_leaves,
    double* __restrict__ out_leaf_values) {
  const int leaf = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (leaf >= num_leaves) {
    return;
  }
  const double denom = sum_w[leaf] + safe_alpha;
  const double p_hat = (denom > 0.0) ? ((sum_wy[leaf] + safe_alpha * safe_prior) / denom) : safe_prior;
  const double pc = fmin(1.0 - 1e-6, fmax(1e-6, p_hat));
  out_leaf_values[leaf] = log(pc / (1.0 - pc)) * inv_sig;
}

}  // namespace

void EnsembleLaunchBreimanBinaryRFLeaves(
    const int* row_to_leaf, const data_size_t* bag_indices, const data_size_t bag_cnt,
    const label_t* labels, const label_t* data_weights, const uint8_t* row_mult,
    const double prior, const double alpha, const double sigmoid,
    const double label_w_neg, const double label_w_pos,
    const int num_leaves, double* scratch_2l, double* out_leaf_values, cudaStream_t stream) {
  if (num_leaves <= 0 || out_leaf_values == nullptr) {
    return;
  }
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(scratch_2l, 0, sizeof(double) * 2 * static_cast<size_t>(num_leaves), stream));
  double* sum_wy = scratch_2l;
  double* sum_w = scratch_2l + num_leaves;
  if (bag_cnt > 0 && (num_leaves == 1 || row_to_leaf != nullptr)) {
    const int blocks = CUDABlockCount(bag_cnt, kEnsembleBlock);
    EnsembleBreimanAccumLeafKernel<<<blocks, kEnsembleBlock, 0, stream>>>(
        row_to_leaf, bag_indices, bag_cnt, labels, data_weights, row_mult,
        label_w_neg, label_w_pos, num_leaves, sum_wy, sum_w);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }
  const double safe_prior = std::min(1.0 - 1e-6, std::max(1e-6, prior));
  const double safe_alpha = std::max(0.0, alpha);
  const double inv_sig = (std::fabs(sigmoid) > kEpsilon) ? (1.0 / sigmoid) : 1.0;
  const int leaf_blocks = CUDABlockCount(num_leaves, kEnsembleBlock);
  EnsembleBreimanFinalizeLeafKernel<<<leaf_blocks, kEnsembleBlock, 0, stream>>>(
      sum_wy, sum_w, safe_prior, safe_alpha, inv_sig, num_leaves, out_leaf_values);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

namespace {

__global__ void EnsembleRangeRowMultKernel(
    uint8_t* __restrict__ out, const data_size_t num_data,
    const data_size_t train_start, const data_size_t train_end) {
  const data_size_t idx = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_data) {
    out[idx] = (idx >= train_start && idx < train_end) ? 1u : 0u;
  }
}

__global__ void EnsembleMaskExcludedGradKernel(
    score_t* __restrict__ grads, score_t* __restrict__ hess,
    const uint8_t* __restrict__ row_mult, const data_size_t first_active_row,
    const data_size_t num_data) {
  const data_size_t idx = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_data && row_mult[idx] == 0u) {
    grads[idx] = grads[first_active_row];
    hess[idx] = hess[first_active_row];
  }
}

__global__ void EnsembleScaleMultGradKernel(
    score_t* __restrict__ grads, score_t* __restrict__ hess,
    const uint8_t* __restrict__ row_mult, const data_size_t first_active_row,
    const data_size_t num_data) {
  const data_size_t idx = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_data) {
    const uint8_t rm = row_mult[idx];
    const uint8_t mult = (rm == 0u) ? row_mult[first_active_row] : rm;
    if (mult > 1u) {
      const float mf = static_cast<float>(mult);
      grads[idx] = static_cast<score_t>(grads[idx] * mf);
      hess[idx] = static_cast<score_t>(hess[idx] * mf);
    }
  }
}

__global__ void EnsembleMulticlassGradKernel(
    const double* __restrict__ scores,
    const label_t* __restrict__ labels,
    const label_t* __restrict__ data_weights,
    const uint8_t* __restrict__ row_mult,
    const data_size_t first_active_row,
    const double factor,
    const int num_class,
    const data_size_t num_data,
    score_t* __restrict__ out_grads,
    score_t* __restrict__ out_hess) {
  const data_size_t idx = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_data) {
    return;
  }
  const size_t stride = static_cast<size_t>(num_data);
  const bool excluded = (row_mult != nullptr && row_mult[idx] == 0u);
  const data_size_t src = excluded ? first_active_row : idx;
  const uint8_t mult = (row_mult != nullptr) ? row_mult[src] : 1u;
  const int label = static_cast<int>(labels[src]);
  const double dw = (data_weights != nullptr) ? static_cast<double>(data_weights[src]) : 1.0;
  const float mf = (mult > 1u) ? static_cast<float>(mult) : 1.0f;

  // Register fast path for <= 32 classes (avoids double exp() recomputation and global scratch).
  if (num_class <= 32) {
    double s_reg[32];
    double wmax = scores[src];
    s_reg[0] = wmax;
    for (int c = 1; c < num_class; ++c) {
      const double sc = scores[static_cast<size_t>(c) * stride + src];
      s_reg[c] = sc;
      if (sc > wmax) {
        wmax = sc;
      }
    }
    double wsum = 0.0;
    for (int c = 0; c < num_class; ++c) {
      const double e = exp(s_reg[c] - wmax);
      s_reg[c] = e;
      wsum += e;
    }
    const double inv_sum = 1.0 / wsum;
    for (int c = 0; c < num_class; ++c) {
      const double p = s_reg[c] * inv_sum;
      const double g_base = (label == c) ? (p - 1.0) : p;
      const double h_base = factor * p * (1.0 - p);
      score_t gv = static_cast<score_t>(data_weights != nullptr ? (g_base * dw) : g_base);
      score_t hv = static_cast<score_t>(data_weights != nullptr ? (h_base * dw) : h_base);
      if (mult > 1u) {
        gv = static_cast<score_t>(gv * mf);
        hv = static_cast<score_t>(hv * mf);
      }
      const size_t dst = static_cast<size_t>(c) * stride + idx;
      out_grads[dst] = gv;
      out_hess[dst] = hv;
    }
    return;
  }

  // General exact FP64 softmax for > 32 classes (zero global scratch buffer).
  double wmax = scores[src];
  for (int c = 1; c < num_class; ++c) {
    const double sc = scores[static_cast<size_t>(c) * stride + src];
    if (sc > wmax) {
      wmax = sc;
    }
  }
  double wsum = 0.0;
  for (int c = 0; c < num_class; ++c) {
    wsum += exp(scores[static_cast<size_t>(c) * stride + src] - wmax);
  }
  const double inv_sum = 1.0 / wsum;
  for (int c = 0; c < num_class; ++c) {
    const double p = exp(scores[static_cast<size_t>(c) * stride + src] - wmax) * inv_sum;
    const double g_base = (label == c) ? (p - 1.0) : p;
    const double h_base = factor * p * (1.0 - p);
    score_t gv = static_cast<score_t>(data_weights != nullptr ? (g_base * dw) : g_base);
    score_t hv = static_cast<score_t>(data_weights != nullptr ? (h_base * dw) : h_base);
    if (mult > 1u) {
      gv = static_cast<score_t>(gv * mf);
      hv = static_cast<score_t>(hv * mf);
    }
    const size_t dst = static_cast<size_t>(c) * stride + idx;
    out_grads[dst] = gv;
    out_hess[dst] = hv;
  }
}

__global__ void EnsembleMulticlassValidLossSumKernel(
    const double* __restrict__ scores,
    const label_t* __restrict__ labels,
    const label_t* __restrict__ data_weights,
    const data_size_t* __restrict__ valid_indices,
    const data_size_t num_valid,
    const int num_class,
    const data_size_t num_data,
    const int is_error_metric,
    double* __restrict__ out_sum_loss) {
  __shared__ double s_sum[kEnsembleBlock / 32];
  double acc = 0.0;
  const size_t stride = static_cast<size_t>(num_data);
  for (data_size_t pos = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       pos < num_valid;
       pos += static_cast<data_size_t>(gridDim.x) * blockDim.x) {
    const data_size_t row = valid_indices[pos];
    const double w = (data_weights != nullptr) ? static_cast<double>(data_weights[row]) : 1.0;
    const int y = static_cast<int>(labels[row]);
    if (is_error_metric != 0) {
      // Match CUDAMultiErrorMetric / MultiErrorMetric exact softmax tie semantics (top_k = 1):
      // count classes with softmax probability p[c] >= p[y]; error iff count > 1 (ties count as error).
      if (y < 0 || y >= num_class) {
        acc += w;
      } else {
        double wmax = scores[row];
        for (int c = 1; c < num_class; ++c) {
          const double sc = scores[static_cast<size_t>(c) * stride + row];
          if (sc > wmax) {
            wmax = sc;
          }
        }
        double wsum = 0.0;
        for (int c = 0; c < num_class; ++c) {
          wsum += exp(scores[static_cast<size_t>(c) * stride + row] - wmax);
        }
        const double py = exp(scores[static_cast<size_t>(y) * stride + row] - wmax) / wsum;
        int num_ge = 0;
        for (int c = 0; c < num_class; ++c) {
          const double pc = exp(scores[static_cast<size_t>(c) * stride + row] - wmax) / wsum;
          if (pc >= py) {
            ++num_ge;
          }
        }
        if (num_ge > 1) {
          acc += w;
        }
      }
    } else {
      double wmax = scores[row];
      for (int c = 1; c < num_class; ++c) {
        const double sc = scores[static_cast<size_t>(c) * stride + row];
        if (sc > wmax) {
          wmax = sc;
        }
      }
      double wsum = 0.0;
      for (int c = 0; c < num_class; ++c) {
        wsum += exp(scores[static_cast<size_t>(c) * stride + row] - wmax);
      }
      const double py = (y >= 0 && y < num_class)
                            ? (exp(scores[static_cast<size_t>(y) * stride + row] - wmax) / wsum)
                            : 0.0;
      const double py_safe = (py > static_cast<double>(kEpsilon)) ? py : static_cast<double>(kEpsilon);
      acc += w * (-log(py_safe));
    }
  }
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) {
    s_sum[warp] = acc;
  }
  __syncthreads();
  if (warp == 0) {
    double v = (lane < (kEnsembleBlock / 32)) ? s_sum[lane] : 0.0;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0) {
      atomicAdd(out_sum_loss, v);
    }
  }
}

__global__ void EnsembleGatherMulticlassDoubleKernel(
    const double* __restrict__ src,
    const data_size_t* __restrict__ indices,
    const data_size_t num_valid,
    const int num_class,
    const data_size_t num_data,
    double* __restrict__ out_packed) {
  const data_size_t pos = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pos >= num_valid) {
    return;
  }
  const data_size_t row = indices[pos];
  const size_t src_stride = static_cast<size_t>(num_data);
  const size_t dst_stride = static_cast<size_t>(num_valid);
  for (int c = 0; c < num_class; ++c) {
    out_packed[static_cast<size_t>(c) * dst_stride + pos] = src[static_cast<size_t>(c) * src_stride + row];
  }
}

__global__ void EnsembleScatterMulticlassOOFKernel(
    const double* __restrict__ src,
    const data_size_t* __restrict__ indices,
    const data_size_t num_valid,
    const int num_class,
    const data_size_t num_data,
    const int src_is_packed,
    const int apply_softmax,
    double* __restrict__ dst_group) {
  const data_size_t pos = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pos >= num_valid) {
    return;
  }
  const data_size_t row = indices[pos];
  const size_t src_stride = static_cast<size_t>(src_is_packed != 0 ? num_valid : num_data);
  const data_size_t src_col = (src_is_packed != 0) ? pos : row;
  double* dst_row = dst_group + static_cast<size_t>(row) * static_cast<size_t>(num_class);

  if (apply_softmax == 0) {
    for (int c = 0; c < num_class; ++c) {
      dst_row[c] = src[static_cast<size_t>(c) * src_stride + src_col];
    }
    return;
  }
  double wmax = src[src_col];
  for (int c = 1; c < num_class; ++c) {
    const double sc = src[static_cast<size_t>(c) * src_stride + src_col];
    if (sc > wmax) {
      wmax = sc;
    }
  }
  double wsum = 0.0;
  for (int c = 0; c < num_class; ++c) {
    wsum += exp(src[static_cast<size_t>(c) * src_stride + src_col] - wmax);
  }
  const double inv_sum = 1.0 / wsum;
  for (int c = 0; c < num_class; ++c) {
    dst_row[c] = exp(src[static_cast<size_t>(c) * src_stride + src_col] - wmax) * inv_sum;
  }
}

}  // namespace

void EnsembleLaunchRangeRowMult(
    uint8_t* out, const data_size_t num_data, const data_size_t train_start, const data_size_t train_end,
    cudaStream_t stream) {
  if (num_data <= 0) {
    return;
  }
  const int blocks = CUDABlockCount(num_data, kEnsembleBlock);
  EnsembleRangeRowMultKernel<<<blocks, kEnsembleBlock, 0, stream>>>(out, num_data, train_start, train_end);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void EnsembleLaunchMaskRowMultGrad(
    score_t* grads, score_t* hess, const uint8_t* row_mult, const data_size_t first_active_row,
    const data_size_t num_data, const bool has_mult_gt1, cudaStream_t stream) {
  if (num_data <= 0 || row_mult == nullptr) {
    return;
  }
  const int blocks = CUDABlockCount(num_data, kEnsembleBlock);
  EnsembleMaskExcludedGradKernel<<<blocks, kEnsembleBlock, 0, stream>>>(
      grads, hess, row_mult, first_active_row, num_data);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  if (has_mult_gt1) {
    EnsembleScaleMultGradKernel<<<blocks, kEnsembleBlock, 0, stream>>>(
        grads, hess, row_mult, first_active_row, num_data);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }
}

void EnsembleLaunchMulticlassGradients(
    const double* scores, const label_t* labels, const label_t* data_weights,
    const uint8_t* row_mult, const data_size_t first_active_row,
    const int num_class, const data_size_t num_data,
    score_t* out_grads, score_t* out_hess, cudaStream_t stream) {
  if (num_data <= 0 || num_class < 2) {
    return;
  }
  const double factor = static_cast<double>(num_class) / static_cast<double>(num_class - 1);
  const int blocks = CUDABlockCount(num_data, kEnsembleBlock);
  EnsembleMulticlassGradKernel<<<blocks, kEnsembleBlock, 0, stream>>>(
      scores, labels, data_weights, row_mult, first_active_row, factor,
      num_class, num_data, out_grads, out_hess);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void EnsembleLaunchMulticlassValidLossSum(
    const double* scores, const label_t* labels, const label_t* data_weights,
    const data_size_t* valid_indices, const data_size_t num_valid,
    const int num_class, const data_size_t num_data, const EnsembleValidMetricKind metric_kind,
    double* out_sum_loss, cudaStream_t stream, const bool zero_output) {
  if (zero_output) {
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(out_sum_loss, 0, sizeof(double), stream));
  }
  if (num_valid <= 0 || num_class < 2) {
    return;
  }
  const int blocks = std::min(128, CUDABlockCount(num_valid, kEnsembleBlock));
  const int is_error = (metric_kind == EnsembleValidMetricKind::kMultiError) ? 1 : 0;
  EnsembleMulticlassValidLossSumKernel<<<blocks, kEnsembleBlock, 0, stream>>>(
      scores, labels, data_weights, valid_indices, num_valid,
      num_class, num_data, is_error, out_sum_loss);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void EnsembleLaunchGatherMulticlassDouble(
    const double* src, const data_size_t* indices, const data_size_t num_valid,
    const int num_class, const data_size_t num_data, double* out_packed, cudaStream_t stream) {
  if (num_valid <= 0 || num_class < 2) {
    return;
  }
  const int blocks = CUDABlockCount(num_valid, kEnsembleBlock);
  EnsembleGatherMulticlassDoubleKernel<<<blocks, kEnsembleBlock, 0, stream>>>(
      src, indices, num_valid, num_class, num_data, out_packed);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void EnsembleLaunchScatterMulticlassOOF(
    const double* src, const data_size_t* indices, const data_size_t num_valid,
    const int num_class, const data_size_t num_data, const bool src_is_packed, const bool apply_softmax,
    double* dst_group, cudaStream_t stream) {
  if (num_valid <= 0 || num_class < 2) {
    return;
  }
  const int blocks = CUDABlockCount(num_valid, kEnsembleBlock);
  EnsembleScatterMulticlassOOFKernel<<<blocks, kEnsembleBlock, 0, stream>>>(
      src, indices, num_valid, num_class, num_data,
      src_is_packed ? 1 : 0, apply_softmax ? 1 : 0, dst_group);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

}  // namespace Falcata

#endif  // USE_CUDA
