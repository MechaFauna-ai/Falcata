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
    // Round before weighting, as RegressionL2loss does on CPU and CUDA: a product in double can differ in the last bit.
    const score_t w = static_cast<score_t>(data_weights[src]);
    g_val = static_cast<score_t>(s_val - static_cast<double>(labels[src])) * w;
    h_val = w;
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

__global__ void EnsembleCrossEntropyGradKernel(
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
  const bool excluded = (row_mult != nullptr && row_mult[idx] == 0u);
  const data_size_t src = excluded ? first_active_row : idx;
  const uint8_t mult = (row_mult != nullptr) ? row_mult[src] : 1u;
  const double s = (scores != nullptr) ? scores[src] : const_score;
  const double y = static_cast<double>(labels[src]);
  double g, h;
  if (s > -37.0) {
    const double exp_tmp = exp(-s);
    const double denom = 1.0 + exp_tmp;
    g = ((1.0 - y) - y * exp_tmp) / denom;
    h = exp_tmp / (denom * denom);
  } else {
    const double exp_tmp = exp(s);
    g = exp_tmp - y;
    h = exp_tmp;
  }
  if (data_weights != nullptr) {
    const double w = static_cast<double>(data_weights[src]);
    g *= w;
    h *= w;
  }
  score_t g_val = static_cast<score_t>(g);
  score_t h_val = static_cast<score_t>(h);
  if (mult > 1u) {
    const float mf = static_cast<float>(mult);
    g_val = static_cast<score_t>(g_val * mf);
    h_val = static_cast<score_t>(h_val * mf);
  }
  out_grads[idx] = g_val;
  out_hess[idx] = h_val;
}

__global__ void EnsembleDeterministicSumDoubleKernel(
    const double* __restrict__ in_vals, const data_size_t n, double* __restrict__ out_sum);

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
    double* __restrict__ out_block_sums) {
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
    } else if (metric_kind == static_cast<int>(EnsembleValidMetricKind::kCrossEntropy)) {
      // -(y log p + (1 - y) log(1 - p)) = softplus(s) - y s
      const double softplus = (s > 0.0) ? (s + log1p(exp(-s))) : log1p(exp(s));
      acc += w * (softplus - static_cast<double>(labels[row]) * s);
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
      out_block_sums[blockIdx.x] = v;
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

void EnsembleLaunchCrossEntropyGradients(
    const double* scores, const label_t* labels, const label_t* data_weights,
    const uint8_t* row_mult, const data_size_t first_active_row,
    const data_size_t num_data, score_t* out_grads, score_t* out_hess, cudaStream_t stream,
    const double const_score) {
  if (num_data <= 0) {
    return;
  }
  const int blocks = CUDABlockCount(num_data, kEnsembleBlock);
  EnsembleCrossEntropyGradKernel<<<blocks, kEnsembleBlock, 0, stream>>>(
      scores, const_score, labels, data_weights, row_mult, first_active_row, num_data, out_grads, out_hess);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void EnsembleLaunchValidLossSum(
    const double* scores, const label_t* labels, const label_t* data_weights,
    const data_size_t* valid_indices, const data_size_t num_valid,
    const EnsembleValidMetricKind metric_kind, const double sigmoid,
    const double focal_gamma, const double focal_alpha, const double score_offset,
    double* block_sums, double* out_sum_loss, cudaStream_t stream, const bool zero_output) {
  if (zero_output) {
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(out_sum_loss, 0, sizeof(double), stream));
  }
  if (num_valid <= 0) {
    return;
  }
  const int blocks = std::min(kEnsembleSumBlocks, CUDABlockCount(num_valid, kEnsembleBlock));
  EnsembleValidLossSumKernel<<<blocks, kEnsembleBlock, 0, stream>>>(
      scores, labels, data_weights, valid_indices, num_valid,
      static_cast<int>(metric_kind), sigmoid, focal_gamma, focal_alpha, score_offset, block_sums);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  // Summed in block order: atomics would round differently from run to run, and early stopping
  // compares these sums strictly.
  EnsembleDeterministicSumDoubleKernel<<<1, kEnsembleBlock, 0, stream>>>(block_sums, blocks, out_sum_loss);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

namespace {

__global__ void EnsembleMemberRowMultStatsKernel(
    const label_t* __restrict__ labels,
    const label_t* __restrict__ data_weights,
    const uint8_t* __restrict__ row_mult,
    const data_size_t num_data,
    const int is_binary,
    ExactDoubleAccum* __restrict__ exact_sums,
    EnsembleMemberInitStats* __restrict__ out_stats) {
  static_assert(kEnsembleBlock == 256, "Second-stage warp reduction assumes 8 warps (kEnsembleBlock == 256).");
  static_assert(kEnsembleBlock >= kExactDoubleDigits, "Block size must cover ExactDoubleAccum limbs.");
  __shared__ ExactDoubleAccum s_l;
  __shared__ ExactDoubleAccum s_w;
  __shared__ uint32_t s_pos[kEnsembleBlock / 32];
  __shared__ uint32_t s_neg[kEnsembleBlock / 32];
  __shared__ uint32_t s_gt1[kEnsembleBlock / 32];

  if (threadIdx.x < static_cast<unsigned int>(kExactDoubleDigits)) {
    s_l.digits[threadIdx.x] = 0LL;
    s_w.digits[threadIdx.x] = 0LL;
  }
  if (threadIdx.x == 0u) {
    s_l.flags = 0u;
    s_l.pad = 0u;
    s_w.flags = 0u;
    s_w.pad = 0u;
  }
  __syncthreads();

  uint32_t loc_pos = 0u;
  uint32_t loc_neg = 0u;
  uint32_t loc_gt1 = 0u;

  const int64_t n64 = static_cast<int64_t>(num_data);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                     static_cast<int64_t>(threadIdx.x);
       idx < n64;
       idx += stride) {
    const data_size_t i = static_cast<data_size_t>(idx);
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
        if (w != 0.0) {
          ExactDoubleAtomicAdd(&s_l, w);
        }
      } else {
        ++loc_neg;
      }
    } else {
      const double lw = static_cast<double>(labels[i]) * w;
      if (lw != 0.0) {
        ExactDoubleAtomicAdd(&s_l, lw);
      }
    }
    if (w != 0.0) {
      ExactDoubleAtomicAdd(&s_w, w);
    }
  }

  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    loc_pos += __shfl_down_sync(0xffffffffu, loc_pos, off);
    loc_neg += __shfl_down_sync(0xffffffffu, loc_neg, off);
    loc_gt1 |= __shfl_down_sync(0xffffffffu, loc_gt1, off);
  }
  if (lane == 0) {
    s_pos[warp] = loc_pos;
    s_neg[warp] = loc_neg;
    s_gt1[warp] = loc_gt1;
  }
  __syncthreads();

  if (threadIdx.x < static_cast<unsigned int>(kExactDoubleDigits)) {
    const unsigned long long dl = static_cast<unsigned long long>(s_l.digits[threadIdx.x]);  // NOLINT(runtime/int)
    const unsigned long long dw = static_cast<unsigned long long>(s_w.digits[threadIdx.x]);  // NOLINT(runtime/int)
    if (dl != 0ULL) {
      atomicAdd(reinterpret_cast<unsigned long long*>(exact_sums[0].digits + threadIdx.x), dl);  // NOLINT(runtime/int)
    }
    if (dw != 0ULL) {
      atomicAdd(reinterpret_cast<unsigned long long*>(exact_sums[1].digits + threadIdx.x), dw);  // NOLINT(runtime/int)
    }
  }
  if (warp == 0) {
    constexpr int kWarps = kEnsembleBlock / 32;
    uint32_t vp = (lane < kWarps) ? s_pos[lane] : 0u;
    uint32_t vn = (lane < kWarps) ? s_neg[lane] : 0u;
    uint32_t vg = (lane < kWarps) ? s_gt1[lane] : 0u;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      vp += __shfl_down_sync(0xffffffffu, vp, off);
      vn += __shfl_down_sync(0xffffffffu, vn, off);
      vg |= __shfl_down_sync(0xffffffffu, vg, off);
    }
    if (lane == 0) {
      if (s_l.flags != 0u) atomicOr(&exact_sums[0].flags, s_l.flags);
      if (s_w.flags != 0u) atomicOr(&exact_sums[1].flags, s_w.flags);
      if (vp > 0u) atomicAdd(&out_stats->cnt_pos, vp);
      if (vn > 0u) atomicAdd(&out_stats->cnt_neg, vn);
      if (vg != 0u) atomicOr(&out_stats->has_gt1, 1u);
    }
  }
}

__global__ void EnsembleFinalizeMemberRowMultStatsKernel(
    const ExactDoubleAccum* __restrict__ exact_sums,
    EnsembleMemberInitStats* __restrict__ out_stats) {
  if (threadIdx.x == 0u && blockIdx.x == 0u) {
    out_stats->sum_l = ExactDoubleToDouble(exact_sums[0]);
    out_stats->sum_w = ExactDoubleToDouble(exact_sums[1]);
  }
}

}  // namespace

void EnsembleLaunchMemberRowMultStats(
    const label_t* labels, const label_t* data_weights, const uint8_t* row_mult,
    const data_size_t num_data, const bool is_binary,
    ExactDoubleAccum* exact_sums, EnsembleMemberInitStats* out_stats, cudaStream_t stream) {
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(out_stats, 0, sizeof(EnsembleMemberInitStats), stream));
  if (num_data <= 0) {
    return;
  }
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(exact_sums, 0, 2 * sizeof(ExactDoubleAccum), stream));
  const int blocks = std::min(kEnsembleSumBlocks, CUDABlockCount(num_data, kEnsembleBlock));
  EnsembleMemberRowMultStatsKernel<<<blocks, kEnsembleBlock, 0, stream>>>(
      labels, data_weights, row_mult, num_data, is_binary ? 1 : 0, exact_sums, out_stats);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  EnsembleFinalizeMemberRowMultStatsKernel<<<1, 1, 0, stream>>>(exact_sums, out_stats);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

namespace {

// Adds a finite value to a sum of kExactSumDigits digits (see ExactSumDigit).
__device__ __forceinline__ void AtomicAddExact(ExactSumDigit* digits, const double value) {
  if (value == 0.0) {
    return;
  }
  int exponent = 0;
  unsigned long long mantissa =  // NOLINT(runtime/int)
      static_cast<unsigned long long>(ldexp(frexp(fabs(value), &exponent), 53));  // NOLINT(runtime/int)
  const int zeros = __ffsll(static_cast<long long>(mantissa)) - 1;  // NOLINT(runtime/int)
  mantissa >>= zeros;
  const int position = exponent - 53 + zeros - kExactSumMinExponent;
  const int shift = position & 31;
  // value = mantissa * 2^position in three digits below 2^32; a float weight fills only the first two.
  const unsigned long long low = (mantissa & 0xffffffffULL) << shift;  // NOLINT(runtime/int)
  const unsigned long long high = (mantissa >> 32) << shift;  // NOLINT(runtime/int)
  const unsigned long long middle = (low >> 32) + (high & 0xffffffffULL);  // NOLINT(runtime/int)
  const unsigned long long parts[3] = {  // NOLINT(runtime/int)
      low & 0xffffffffULL, middle & 0xffffffffULL, (high >> 32) + (middle >> 32)};
  // atomicAdd has no signed 64-bit form; two's complement addition is the same bits.
  unsigned long long* bits = reinterpret_cast<unsigned long long*>(digits + (position >> 5));  // NOLINT(runtime/int)
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    if (parts[i] != 0ULL) {
      atomicAdd(bits + i, value < 0.0 ? 0ULL - parts[i] : parts[i]);
    }
  }
}

// Carries the digits into [0, 2^32), all but the last, which keeps the sign.
__device__ __forceinline__ void CarryExactSum(ExactSumDigit* digits) {
  for (int i = 0; i + 1 < kExactSumDigits; ++i) {
    const ExactSumDigit carry = digits[i] >> 32;
    digits[i] &= 0xffffffffLL;
    digits[i + 1] += carry;
  }
}

__device__ __forceinline__ double ExactSumValue(const ExactSumDigit* sum) {
  ExactSumDigit digits[kExactSumDigits];
  for (int i = 0; i < kExactSumDigits; ++i) {
    digits[i] = sum[i];
  }
  CarryExactSum(digits);
  const bool negative = digits[kExactSumDigits - 1] < 0;
  if (negative) {
    for (int i = 0; i < kExactSumDigits; ++i) {
      digits[i] = -digits[i];
    }
    CarryExactSum(digits);
  }
  double value = 0.0;
  for (int i = kExactSumDigits - 1; i >= 0; --i) {
    value += ldexp(static_cast<double>(digits[i]), 32 * i + kExactSumMinExponent);
  }
  return negative ? -value : value;
}

__global__ void EnsembleBreimanAccumLeafKernel(
    const int* __restrict__ row_to_leaf,
    const data_size_t* __restrict__ bag_indices,
    const data_size_t bag_cnt,
    const label_t* __restrict__ labels,
    const label_t* __restrict__ data_weights,
    const uint8_t* __restrict__ row_mult,
    const int num_leaves,
    ExactSumDigit* __restrict__ sums) {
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
  const int cls = (__ldg(labels + row) > 0) ? 1 : 0;
  double w = (data_weights != nullptr) ? static_cast<double>(__ldg(data_weights + row)) : 1.0;
  if (rm > 1u) {
    w *= static_cast<double>(rm);
  }
  if (w <= 0.0) {
    return;
  }
  // Per leaf: the negative rows' weight, then the positive rows'.
  AtomicAddExact(sums + (2 * static_cast<size_t>(leaf) + cls) * kExactSumDigits, w);
}

__global__ void EnsembleBreimanFinalizeLeafKernel(
    const ExactSumDigit* __restrict__ sums,
    const double label_w_neg,
    const double label_w_pos,
    const double safe_prior,
    const double safe_alpha,
    const double inv_sig,
    const int num_leaves,
    double* __restrict__ out_leaf_values) {
  const int leaf = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (leaf >= num_leaves) {
    return;
  }
  const ExactSumDigit* leaf_sums = sums + 2 * static_cast<size_t>(leaf) * kExactSumDigits;
  // A class whose label factor is not positive does not count.
  const double sum_neg = fmax(label_w_neg, 0.0) * ExactSumValue(leaf_sums);
  const double sum_pos = fmax(label_w_pos, 0.0) * ExactSumValue(leaf_sums + kExactSumDigits);
  const double denom = sum_neg + sum_pos + safe_alpha;
  const double p_hat = (denom > 0.0) ? ((sum_pos + safe_alpha * safe_prior) / denom) : safe_prior;
  const double pc = fmin(1.0 - 1e-6, fmax(1e-6, p_hat));
  out_leaf_values[leaf] = log(pc / (1.0 - pc)) * inv_sig;
}

}  // namespace

void EnsembleLaunchBreimanBinaryRFLeaves(
    const int* row_to_leaf, const data_size_t* bag_indices, const data_size_t bag_cnt,
    const label_t* labels, const label_t* data_weights, const uint8_t* row_mult,
    const double prior, const double alpha, const double sigmoid,
    const double label_w_neg, const double label_w_pos,
    const int num_leaves, ExactSumDigit* digits, double* out_leaf_values, cudaStream_t stream) {
  if (num_leaves <= 0 || out_leaf_values == nullptr) {
    return;
  }
  const size_t digit_bytes = sizeof(ExactSumDigit) * 2 * kExactSumDigits * static_cast<size_t>(num_leaves);
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(digits, 0, digit_bytes, stream));
  if (bag_cnt > 0 && (num_leaves == 1 || row_to_leaf != nullptr)) {
    const int blocks = CUDABlockCount(bag_cnt, kEnsembleBlock);
    EnsembleBreimanAccumLeafKernel<<<blocks, kEnsembleBlock, 0, stream>>>(
        row_to_leaf, bag_indices, bag_cnt, labels, data_weights, row_mult, num_leaves, digits);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }
  const double safe_prior = std::min(1.0 - 1e-6, std::max(1e-6, prior));
  const double safe_alpha = std::max(0.0, alpha);
  const double inv_sig = (std::fabs(sigmoid) > kEpsilon) ? (1.0 / sigmoid) : 1.0;
  const int leaf_blocks = CUDABlockCount(num_leaves, kEnsembleBlock);
  EnsembleBreimanFinalizeLeafKernel<<<leaf_blocks, kEnsembleBlock, 0, stream>>>(
      digits, label_w_neg, label_w_pos, safe_prior, safe_alpha, inv_sig, num_leaves,
      out_leaf_values);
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

template <int kNumClass>
__global__ void EnsembleMulticlassGradRegKernel(
    const double* __restrict__ scores,
    const label_t* __restrict__ labels,
    const label_t* __restrict__ data_weights,
    const uint8_t* __restrict__ row_mult,
    const data_size_t first_active_row,
    const double factor,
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

  double s_reg[kNumClass];
  double wmax = scores[src];
  s_reg[0] = wmax;
  #pragma unroll
  for (int c = 1; c < kNumClass; ++c) {
    const double sc = scores[static_cast<size_t>(c) * stride + src];
    s_reg[c] = sc;
    if (sc > wmax) {
      wmax = sc;
    }
  }
  double wsum = 0.0;
  #pragma unroll
  for (int c = 0; c < kNumClass; ++c) {
    const double e = exp(s_reg[c] - wmax);
    s_reg[c] = e;
    wsum += e;
  }
  const double inv_sum = 1.0 / wsum;
  #pragma unroll
  for (int c = 0; c < kNumClass; ++c) {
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
}

__global__ void EnsembleMulticlassGradSmemKernel(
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
  extern __shared__ double s_exp[];  // [num_class * blockDim.x], class-major for coalesced per-thread access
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

  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);
  double wmax = scores[src];
  s_exp[tid] = wmax;
  for (int c = 1; c < num_class; ++c) {
    const double sc = scores[static_cast<size_t>(c) * stride + src];
    s_exp[c * bdim + tid] = sc;
    if (sc > wmax) {
      wmax = sc;
    }
  }
  double wsum = 0.0;
  for (int c = 0; c < num_class; ++c) {
    const double e = exp(s_exp[c * bdim + tid] - wmax);
    s_exp[c * bdim + tid] = e;
    wsum += e;
  }
  const double inv_sum = 1.0 / wsum;
  for (int c = 0; c < num_class; ++c) {
    const double p = s_exp[c * bdim + tid] * inv_sum;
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

__global__ void EnsembleMulticlassGradLargeKernel(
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
  // Single-exp() FP64 softmax for C > 64: stages exact 64-bit exp(s - wmax) in the already-allocated
  // (out_grads, out_hess) planes (zero extra VRAM, zero local-memory spill, zero duplicate exp()).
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

  double wmax = scores[src];
  for (int c = 1; c < num_class; ++c) {
    const double sc = scores[static_cast<size_t>(c) * stride + src];
    if (sc > wmax) {
      wmax = sc;
    }
  }
  double wsum = 0.0;
  for (int c = 0; c < num_class; ++c) {
    const double e = exp(scores[static_cast<size_t>(c) * stride + src] - wmax);
    wsum += e;
    const size_t dst = static_cast<size_t>(c) * stride + idx;
    if constexpr (sizeof(score_t) == sizeof(double)) {
      out_grads[dst] = static_cast<score_t>(e);
    } else {
      out_grads[dst] = __int_as_float(__double2loint(e));
      out_hess[dst] = __int_as_float(__double2hiint(e));
    }
  }
  const double inv_sum = 1.0 / wsum;
  for (int c = 0; c < num_class; ++c) {
    const size_t dst = static_cast<size_t>(c) * stride + idx;
    double e = 0.0;
    if constexpr (sizeof(score_t) == sizeof(double)) {
      e = static_cast<double>(out_grads[dst]);
    } else {
      const int lo = __float_as_int(out_grads[dst]);
      const int hi = __float_as_int(out_hess[dst]);
      e = __hiloint2double(hi, lo);
    }
    const double p = e * inv_sum;
    const double g_base = (label == c) ? (p - 1.0) : p;
    const double h_base = factor * p * (1.0 - p);
    score_t gv = static_cast<score_t>(data_weights != nullptr ? (g_base * dw) : g_base);
    score_t hv = static_cast<score_t>(data_weights != nullptr ? (h_base * dw) : h_base);
    if (mult > 1u) {
      gv = static_cast<score_t>(gv * mf);
      hv = static_cast<score_t>(hv * mf);
    }
    out_grads[dst] = gv;
    out_hess[dst] = hv;
  }
}

__global__ void EnsembleMulticlassClassWeightsKernel(
    const label_t* __restrict__ labels,
    const label_t* __restrict__ data_weights,
    const uint8_t* __restrict__ row_mult,
    const data_size_t num_data,
    const int num_class,
    ExactSumDigit* __restrict__ sums) {
  const int64_t n64 = static_cast<int64_t>(num_data);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                     static_cast<int64_t>(threadIdx.x);
       idx < n64;
       idx += stride) {
    const data_size_t i = static_cast<data_size_t>(idx);
    const uint8_t rm = (row_mult != nullptr) ? row_mult[i] : 1u;
    if (rm == 0u) {
      continue;
    }
    const int lbl = static_cast<int>(labels[i]);
    if (lbl >= 0 && lbl < num_class) {
      double w = (data_weights != nullptr) ? static_cast<double>(data_weights[i]) : 1.0;
      if (rm > 1u) {
        w *= static_cast<double>(rm);
      }
      AtomicAddExact(sums + static_cast<size_t>(lbl) * kExactSumDigits, w);
    }
  }
}

__global__ void EnsembleMulticlassClassWeightsFinalizeKernel(
    const ExactSumDigit* __restrict__ sums, const int num_class,
    double* __restrict__ out_class_weights) {
  const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (c < num_class) {
    out_class_weights[c] = ExactSumValue(sums + static_cast<size_t>(c) * kExactSumDigits);
  }
}

// Strict total order on (score, local_idx) for GPU NDCG:
// - finite / +/-Inf scores sorted descending; ties (including -0.0 == +0.0) broken by ascending local_idx
//   (exact match with CPU DCGCalculator::CalDCG).
// - NaN scores are placed strictly after all non-NaN scores in ascending local_idx order (well-defined
//   strict total order required by bitonic sort and iterative top-K).
__device__ __forceinline__ bool RankingBetterValid(const double sa, const data_size_t ia,
                                                   const double sb, const data_size_t ib) {
  if (ia < 0) return false;
  if (ib < 0) return true;
  const bool nan_a = isnan(sa);
  const bool nan_b = isnan(sb);
  if (nan_a != nan_b) return !nan_a;
  if (nan_a) return ia < ib;
  if (sa != sb) return sa > sb;
  return ia < ib;
}

__global__ void EnsembleRankingNDCGWarpKernel(
    const double* __restrict__ scores,
    const label_t* __restrict__ labels,
    const RankingValidQueryMeta* __restrict__ queries,
    const data_size_t num_queries,
    const double* __restrict__ label_gain,
    const int num_label_gain,
    const double* __restrict__ discount,
    const int eval_at,
    double* __restrict__ out_query_ndcg) {
  constexpr int kWarpsPerBlock = kEnsembleBlock / 32;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const data_size_t q_idx = static_cast<data_size_t>(blockIdx.x) * kWarpsPerBlock + warp;
  if (q_idx >= num_queries) {
    return;
  }

  const RankingValidQueryMeta qm = queries[q_idx];
  if (qm.inv_max_dcg <= 0.0) {
    if (lane == 0) {
      out_query_ndcg[q_idx] = qm.weight;
    }
    return;
  }
  if (qm.count <= 0) {
    if (lane == 0) {
      out_query_ndcg[q_idx] = 0.0;
    }
    return;
  }
  double s = 0.0;
  data_size_t idx = -1;
  if (lane < qm.count) {
    s = scores[qm.start + lane];
    idx = lane;
  }
  #pragma unroll
  for (int k = 2; k <= 32; k <<= 1) {
    const bool dir_best_first = ((lane & k) == 0);
    #pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      const double other_s = __shfl_xor_sync(0xffffffffu, s, j);
      const data_size_t other_i = __shfl_xor_sync(0xffffffffu, idx, j);
      const bool is_lower_lane = ((lane & j) == 0);
      const bool self_better = RankingBetterValid(s, idx, other_s, other_i);
      const bool want_self = (is_lower_lane == dir_best_first) ? self_better : !self_better;
      if (!want_self) {
        s = other_s;
        idx = other_i;
      }
    }
  }
  const int top_k = (eval_at < qm.count) ? eval_at : static_cast<int>(qm.count);
  double my_dcg = 0.0;
  if (lane < top_k && idx >= 0) {
    const int lbl = static_cast<int>(labels[qm.start + idx]);
    if (lbl >= 0 && lbl < num_label_gain) {
      my_dcg = label_gain[lbl] * discount[lane];
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    my_dcg += __shfl_down_sync(0xffffffffu, my_dcg, off);
  }
  if (lane == 0) {
    out_query_ndcg[q_idx] = (my_dcg * qm.inv_max_dcg) * qm.weight;
  }
}

template <int kPow2, int kBlockThreads>
__global__ void EnsembleRankingNDCGBitonicKernel(
    const double* __restrict__ scores,
    const label_t* __restrict__ labels,
    const RankingValidQueryMeta* __restrict__ queries,
    const data_size_t num_queries,
    const double* __restrict__ label_gain,
    const int num_label_gain,
    const double* __restrict__ discount,
    const int eval_at,
    double* __restrict__ out_query_ndcg) {
  static_assert((kPow2 & (kPow2 - 1)) == 0 && kPow2 >= 64 && kPow2 <= 2048, "Invalid bitonic size.");
  static_assert(kBlockThreads >= 32 && kBlockThreads <= 512, "Invalid block size.");
  __shared__ double s_score[kPow2];
  __shared__ data_size_t s_idx[kPow2];
  __shared__ double s_reduce[kBlockThreads / 32];

  const data_size_t q_idx = static_cast<data_size_t>(blockIdx.x);
  if (q_idx >= num_queries) {
    return;
  }
  const RankingValidQueryMeta qm = queries[q_idx];
  const int tid = static_cast<int>(threadIdx.x);
  if (qm.inv_max_dcg <= 0.0) {
    if (tid == 0) {
      out_query_ndcg[q_idx] = qm.weight;
    }
    return;
  }
  if (qm.count <= 0) {
    if (tid == 0) {
      out_query_ndcg[q_idx] = 0.0;
    }
    return;
  }

  for (int i = tid; i < kPow2; i += kBlockThreads) {
    if (i < qm.count) {
      s_score[i] = scores[qm.start + i];
      s_idx[i] = i;
    } else {
      s_score[i] = 0.0;
      s_idx[i] = -1;
    }
  }
  __syncthreads();

  constexpr int kHalf = kPow2 >> 1;
  for (int k = 2; k <= kPow2; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int p = tid; p < kHalf; p += kBlockThreads) {
        const int block_offset = (p & ~(j - 1)) << 1;
        const int u = block_offset + (p & (j - 1));
        const int v = u + j;
        const double su = s_score[u];
        const double sv = s_score[v];
        const data_size_t iu = s_idx[u];
        const data_size_t iv = s_idx[v];
        const bool dir_best_first = ((u & k) == 0);
        const bool u_better = RankingBetterValid(su, iu, sv, iv);
        if (dir_best_first ? !u_better : u_better) {
          s_score[u] = sv;
          s_idx[u] = iv;
          s_score[v] = su;
          s_idx[v] = iu;
        }
      }
      __syncthreads();
    }
  }

  const int top_k = (eval_at < qm.count) ? eval_at : static_cast<int>(qm.count);
  double acc = 0.0;
  for (int pos = tid; pos < top_k; pos += kBlockThreads) {
    const data_size_t idx = s_idx[pos];
    if (idx >= 0) {
      const int lbl = static_cast<int>(labels[qm.start + idx]);
      if (lbl >= 0 && lbl < num_label_gain) {
        acc += label_gain[lbl] * discount[pos];
      }
    }
  }
  const int lane = tid & 31;
  const int warp = tid >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) {
    s_reduce[warp] = acc;
  }
  __syncthreads();
  if (warp == 0) {
    constexpr int kWarps = kBlockThreads / 32;
    double v = (lane < kWarps) ? s_reduce[lane] : 0.0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0) {
      out_query_ndcg[q_idx] = (v * qm.inv_max_dcg) * qm.weight;
    }
  }
}

__global__ void EnsembleRankingNDCGTopKKernel(
    const double* __restrict__ scores,
    const label_t* __restrict__ labels,
    const RankingValidQueryMeta* __restrict__ queries,
    const data_size_t num_queries,
    const double* __restrict__ label_gain,
    const int num_label_gain,
    const double* __restrict__ discount,
    const int eval_at,
    double* __restrict__ out_query_ndcg) {
  constexpr int kWarps = kEnsembleBlock / 32;
  __shared__ double s_w_score[kWarps];
  __shared__ data_size_t s_w_idx[kWarps];
  __shared__ double s_prev_score;
  __shared__ data_size_t s_prev_idx;

  const data_size_t q_idx = static_cast<data_size_t>(blockIdx.x);
  if (q_idx >= num_queries) {
    return;
  }
  const RankingValidQueryMeta qm = queries[q_idx];
  const int tid = static_cast<int>(threadIdx.x);
  if (qm.inv_max_dcg <= 0.0) {
    if (tid == 0) {
      out_query_ndcg[q_idx] = qm.weight;
    }
    return;
  }
  if (qm.count <= 0) {
    if (tid == 0) {
      out_query_ndcg[q_idx] = 0.0;
    }
    return;
  }
  const int top_k = (eval_at < qm.count) ? eval_at : static_cast<int>(qm.count);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  double q_dcg = 0.0;

  for (int pos = 0; pos < top_k; ++pos) {
    const double prev_s = (pos > 0) ? s_prev_score : 0.0;
    const data_size_t prev_i = (pos > 0) ? s_prev_idx : -1;
    double best_s = 0.0;
    data_size_t best_i = -1;
    for (data_size_t i = tid; i < qm.count; i += kEnsembleBlock) {
      const double si = scores[qm.start + i];
      if (pos > 0 && !RankingBetterValid(prev_s, prev_i, si, i)) {
        continue;
      }
      if (best_i < 0 || RankingBetterValid(si, i, best_s, best_i)) {
        best_s = si;
        best_i = i;
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const double os = __shfl_down_sync(0xffffffffu, best_s, off);
      const data_size_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
      if (RankingBetterValid(os, oi, best_s, best_i)) {
        best_s = os;
        best_i = oi;
      }
    }
    if (lane == 0) {
      s_w_score[warp] = best_s;
      s_w_idx[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
      double bs = (lane < kWarps) ? s_w_score[lane] : 0.0;
      data_size_t bi = (lane < kWarps) ? s_w_idx[lane] : -1;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const double os = __shfl_down_sync(0xffffffffu, bs, off);
        const data_size_t oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (RankingBetterValid(os, oi, bs, bi)) {
          bs = os;
          bi = oi;
        }
      }
      if (lane == 0) {
        s_prev_score = bs;
        s_prev_idx = bi;
        if (bi >= 0) {
          const int lbl = static_cast<int>(labels[qm.start + bi]);
          if (lbl >= 0 && lbl < num_label_gain) {
            q_dcg += label_gain[lbl] * discount[pos];
          }
        }
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    out_query_ndcg[q_idx] = (q_dcg * qm.inv_max_dcg) * qm.weight;
  }
}

__global__ void EnsembleDeterministicSumDoubleKernel(
    const double* __restrict__ in_vals,
    const data_size_t n,
    double* __restrict__ out_sum) {
  static_assert(kEnsembleBlock == 256, "Deterministic sum assumes 8 warps.");
  __shared__ double s_warp[kEnsembleBlock / 32];
  double acc = 0.0;
  for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < n; i += kEnsembleBlock) {
    acc += in_vals[i];
  }
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) {
    s_warp[warp] = acc;
  }
  __syncthreads();
  if (warp == 0) {
    double v = (lane < (kEnsembleBlock / 32)) ? s_warp[lane] : 0.0;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0) {
      *out_sum = v;
    }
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
    double* __restrict__ out_block_sums) {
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
      out_block_sums[blockIdx.x] = v;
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
  if (num_class <= 8) {
    const int blocks = CUDABlockCount(num_data, kEnsembleBlock);
    switch (num_class) {
      case 2:
        EnsembleMulticlassGradRegKernel<2><<<blocks, kEnsembleBlock, 0, stream>>>(
            scores, labels, data_weights, row_mult, first_active_row, factor, num_data, out_grads, out_hess);
        break;
      case 3:
        EnsembleMulticlassGradRegKernel<3><<<blocks, kEnsembleBlock, 0, stream>>>(
            scores, labels, data_weights, row_mult, first_active_row, factor, num_data, out_grads, out_hess);
        break;
      case 4:
        EnsembleMulticlassGradRegKernel<4><<<blocks, kEnsembleBlock, 0, stream>>>(
            scores, labels, data_weights, row_mult, first_active_row, factor, num_data, out_grads, out_hess);
        break;
      case 5:
        EnsembleMulticlassGradRegKernel<5><<<blocks, kEnsembleBlock, 0, stream>>>(
            scores, labels, data_weights, row_mult, first_active_row, factor, num_data, out_grads, out_hess);
        break;
      case 6:
        EnsembleMulticlassGradRegKernel<6><<<blocks, kEnsembleBlock, 0, stream>>>(
            scores, labels, data_weights, row_mult, first_active_row, factor, num_data, out_grads, out_hess);
        break;
      case 7:
        EnsembleMulticlassGradRegKernel<7><<<blocks, kEnsembleBlock, 0, stream>>>(
            scores, labels, data_weights, row_mult, first_active_row, factor, num_data, out_grads, out_hess);
        break;
      case 8:
        EnsembleMulticlassGradRegKernel<8><<<blocks, kEnsembleBlock, 0, stream>>>(
            scores, labels, data_weights, row_mult, first_active_row, factor, num_data, out_grads, out_hess);
        break;
      default:
        break;
    }
  } else if (num_class <= 64) {
    constexpr int kSmemBlock = 64;
    const int blocks = CUDABlockCount(num_data, kSmemBlock);
    const size_t smem_bytes = static_cast<size_t>(num_class) * static_cast<size_t>(kSmemBlock) * sizeof(double);
    EnsembleMulticlassGradSmemKernel<<<blocks, kSmemBlock, smem_bytes, stream>>>(
        scores, labels, data_weights, row_mult, first_active_row, factor, num_class, num_data, out_grads, out_hess);
  } else {
    const int blocks = CUDABlockCount(num_data, kEnsembleBlock);
    EnsembleMulticlassGradLargeKernel<<<blocks, kEnsembleBlock, 0, stream>>>(
        scores, labels, data_weights, row_mult, first_active_row, factor, num_class, num_data, out_grads, out_hess);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void EnsembleLaunchMulticlassClassWeights(
    const label_t* labels, const label_t* data_weights, const uint8_t* row_mult,
    const data_size_t num_data, const int num_class, ExactSumDigit* digits, double* out_class_weights, cudaStream_t stream) {
  if (num_class <= 0 || out_class_weights == nullptr) {
    return;
  }
  CUDASUCCESS_OR_FATAL(
      cudaMemsetAsync(out_class_weights, 0, sizeof(double) * static_cast<size_t>(num_class), stream));
  if (num_data <= 0) {
    return;
  }
  const size_t digit_bytes = sizeof(ExactSumDigit) * kExactSumDigits * static_cast<size_t>(num_class);
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(digits, 0, digit_bytes, stream));
  const int blocks = std::min(kEnsembleSumBlocks, CUDABlockCount(num_data, kEnsembleBlock));
  EnsembleMulticlassClassWeightsKernel<<<blocks, kEnsembleBlock, 0, stream>>>(
      labels, data_weights, row_mult, num_data, num_class, digits);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  const int finalize_blocks = CUDABlockCount(num_class, kEnsembleBlock);
  EnsembleMulticlassClassWeightsFinalizeKernel<<<finalize_blocks, kEnsembleBlock, 0, stream>>>(
      digits, num_class, out_class_weights);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void EnsembleLaunchRankingNDCGSum(
    const double* scores, const label_t* labels,
    const RankingValidQueryMeta* queries, const data_size_t num_queries,
    const double* label_gain, const int num_label_gain,
    const double* discount, const int eval_at, const data_size_t max_query_len,
    double* query_ndcg_scratch, double* out_sum_ndcg, cudaStream_t stream) {
  if (num_queries <= 0 || eval_at <= 0) {
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(out_sum_ndcg, 0, sizeof(double), stream));
    return;
  }
  if (max_query_len <= 32) {
    constexpr int kWarpsPerBlock = kEnsembleBlock / 32;
    const int blocks = CUDABlockCount(num_queries, kWarpsPerBlock);
    EnsembleRankingNDCGWarpKernel<<<blocks, kEnsembleBlock, 0, stream>>>(
        scores, labels, queries, num_queries, label_gain, num_label_gain, discount, eval_at, query_ndcg_scratch);
  } else if (max_query_len <= 64) {
    EnsembleRankingNDCGBitonicKernel<64, 32><<<num_queries, 32, 0, stream>>>(
        scores, labels, queries, num_queries, label_gain, num_label_gain, discount, eval_at, query_ndcg_scratch);
  } else if (max_query_len <= 128) {
    EnsembleRankingNDCGBitonicKernel<128, 64><<<num_queries, 64, 0, stream>>>(
        scores, labels, queries, num_queries, label_gain, num_label_gain, discount, eval_at, query_ndcg_scratch);
  } else if (max_query_len <= 256) {
    EnsembleRankingNDCGBitonicKernel<256, 128><<<num_queries, 128, 0, stream>>>(
        scores, labels, queries, num_queries, label_gain, num_label_gain, discount, eval_at, query_ndcg_scratch);
  } else if (max_query_len <= 512) {
    EnsembleRankingNDCGBitonicKernel<512, 256><<<num_queries, 256, 0, stream>>>(
        scores, labels, queries, num_queries, label_gain, num_label_gain, discount, eval_at, query_ndcg_scratch);
  } else if (max_query_len <= 1024) {
    EnsembleRankingNDCGBitonicKernel<1024, 512><<<num_queries, 512, 0, stream>>>(
        scores, labels, queries, num_queries, label_gain, num_label_gain, discount, eval_at, query_ndcg_scratch);
  } else if (max_query_len <= 2048) {
    EnsembleRankingNDCGBitonicKernel<2048, 512><<<num_queries, 512, 0, stream>>>(
        scores, labels, queries, num_queries, label_gain, num_label_gain, discount, eval_at, query_ndcg_scratch);
  } else {
    EnsembleRankingNDCGTopKKernel<<<num_queries, kEnsembleBlock, 0, stream>>>(
        scores, labels, queries, num_queries, label_gain, num_label_gain, discount, eval_at, query_ndcg_scratch);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  EnsembleDeterministicSumDoubleKernel<<<1, kEnsembleBlock, 0, stream>>>(
      query_ndcg_scratch, num_queries, out_sum_ndcg);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void EnsembleLaunchMulticlassValidLossSum(
    const double* scores, const label_t* labels, const label_t* data_weights,
    const data_size_t* valid_indices, const data_size_t num_valid,
    const int num_class, const data_size_t num_data, const EnsembleValidMetricKind metric_kind,
    double* block_sums, double* out_sum_loss, cudaStream_t stream, const bool zero_output) {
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
      num_class, num_data, is_error, block_sums);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  // Summed in block order: atomics would round differently from run to run, and early stopping
  // compares these sums strictly.
  EnsembleDeterministicSumDoubleKernel<<<1, kEnsembleBlock, 0, stream>>>(block_sums, blocks, out_sum_loss);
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
