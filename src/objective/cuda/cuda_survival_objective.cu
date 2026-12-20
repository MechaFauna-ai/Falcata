/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include "cuda_survival_objective.hpp"

#include <cub/cub.cuh>

#include <algorithm>
#include <cmath>

namespace Falcata {

namespace {

constexpr int kSurvivalBlockSize = 256;

__global__ void SurvivalExpConvertOutputKernel(const data_size_t num_data,
                                               const double* __restrict__ input,
                                               double* __restrict__ output) {
  const data_size_t idx = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_data) {
    output[idx] = exp(input[idx]);
  }
}

template <bool USE_WEIGHT>
__global__ void GetGradientsKernel_SurvivalAFT(const double* __restrict__ scores,
                                               const label_t* __restrict__ labels,
                                               const label_t* __restrict__ label_upper_bound,
                                               const label_t* __restrict__ weights,
                                               const data_size_t num_data,
                                               const AFTDistType dist,
                                               const double sigma,
                                               score_t* __restrict__ out_gradients,
                                               score_t* __restrict__ out_hessians) {
  const data_size_t idx = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_data) {
    return;
  }
  if (USE_WEIGHT) {
    const double w = static_cast<double>(weights[idx]);
    if (w == 0.0) {
      out_gradients[idx] = 0.0f;
      out_hessians[idx] = 0.0f;
      return;
    }
    double y_lo = 0.0;
    double y_hi = 0.0;
    ResolveAFTBounds(labels, label_upper_bound, idx, &y_lo, &y_hi);
    double g = 0.0;
    double h = 0.0;
    AFTGradHess(dist, sigma, y_lo, y_hi, scores[idx], &g, &h);
    out_gradients[idx] = static_cast<score_t>(g * w);
    out_hessians[idx] = static_cast<score_t>(h * w);
  } else {
    double y_lo = 0.0;
    double y_hi = 0.0;
    ResolveAFTBounds(labels, label_upper_bound, idx, &y_lo, &y_hi);
    double g = 0.0;
    double h = 0.0;
    AFTGradHess(dist, sigma, y_lo, y_hi, scores[idx], &g, &h);
    out_gradients[idx] = static_cast<score_t>(g);
    out_hessians[idx] = static_cast<score_t>(h);
  }
}

struct Double2Add {
  __host__ __device__ __forceinline__ double2 operator()(const double2& a, const double2& b) const {
    return make_double2(a.x + b.x, a.y + b.y);
  }
};

__global__ void CoxGatherExpScoreKernel(const data_size_t num_data,
                                        const double* __restrict__ scores,
                                        const double* __restrict__ d_s_max,
                                        const data_size_t* __restrict__ sort_order,
                                        const double* __restrict__ sorted_w,
                                        double* __restrict__ exp_s,
                                        double* __restrict__ rev_exp_s) {
  const data_size_t r = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= num_data) {
    return;
  }
  const data_size_t row = sort_order[r];
  const double s = scores[row];
  const double s_max = *d_s_max;
  double es = 0.0;
  if (!isfinite(s) || !isfinite(s_max)) {
    es = __longlong_as_double(0x7ff8000000000000LL);  // quiet NaN
  } else {
    const double shifted = s - s_max;
    es = (shifted < -745.0) ? 0.0 : (sorted_w[r] * exp(shifted));
  }
  exp_s[r] = es;
  rev_exp_s[num_data - 1 - r] = es;
}

__global__ void CoxEventHazardsKernel(const data_size_t num_data,
                                      const data_size_t* __restrict__ tie_first,
                                      const double* __restrict__ sorted_event_w,
                                      const double* __restrict__ rev_risk_sum,
                                      double2* __restrict__ c12_in) {
  const data_size_t r = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= num_data) {
    return;
  }
  const double ev_w = sorted_event_w[r];
  if (ev_w > 0.0) {
    const data_size_t first = tie_first[r];
    const double risk = rev_risk_sum[num_data - 1 - first];
    if (isnan(risk)) {
      c12_in[r] = make_double2(risk, risk);
    } else if (risk > 0.0) {
      const double inv = 1.0 / risk;
      c12_in[r] = make_double2(ev_w * inv, ev_w * inv * inv);
    } else {
      c12_in[r] = make_double2(0.0, 0.0);
    }
  } else {
    c12_in[r] = make_double2(0.0, 0.0);
  }
}

__global__ void CoxScatterGradHessKernel(const data_size_t num_data,
                                         const data_size_t* __restrict__ sort_order,
                                         const data_size_t* __restrict__ tie_last,
                                         const double* __restrict__ sorted_w,
                                         const double* __restrict__ exp_s,
                                         const double* __restrict__ sorted_event_w,
                                         const double2* __restrict__ c12_out,
                                         score_t* __restrict__ out_gradients,
                                         score_t* __restrict__ out_hessians) {
  const data_size_t r = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= num_data) {
    return;
  }
  const data_size_t row = sort_order[r];
  if (sorted_w[r] == 0.0) {
    out_gradients[row] = 0.0f;
    out_hessians[row] = 0.0f;
    return;
  }
  const data_size_t last = tie_last[r];
  const double es = exp_s[r];
  const double2 h12 = c12_out[last];
  const double g = es * h12.x - sorted_event_w[r];
  const double raw_h = es * h12.x - es * es * h12.y;
  const double h = isnan(raw_h) ? raw_h : ((raw_h > 1e-16) ? raw_h : 1e-16);
  out_gradients[row] = static_cast<score_t>(g);
  out_hessians[row] = static_cast<score_t>(h);
}

}  // namespace

const double* CUDASurvivalAFTLoss::ConvertOutputCUDA(const data_size_t num_data,
                                                     const double* input,
                                                     double* output) const {
  if (num_data <= 0) {
    return output;
  }
  const int num_blocks = CUDABlockCount(num_data, kSurvivalBlockSize);
  SurvivalExpConvertOutputKernel<<<num_blocks, kSurvivalBlockSize>>>(num_data, input, output);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  return output;
}

void CUDASurvivalAFTLoss::LaunchGetGradientsKernel(const double* scores,
                                                   score_t* gradients,
                                                   score_t* hessians) const {
  if (num_data_ <= 0) {
    return;
  }
  const int num_blocks = CUDABlockCount(num_data_, kSurvivalBlockSize);
  if (cuda_weights_ == nullptr) {
    GetGradientsKernel_SurvivalAFT<false><<<num_blocks, kSurvivalBlockSize>>>(
        scores, cuda_labels_, cuda_label_upper_bound_, nullptr, num_data_, dist_, scale_, gradients, hessians);
  } else {
    GetGradientsKernel_SurvivalAFT<true><<<num_blocks, kSurvivalBlockSize>>>(
        scores, cuda_labels_, cuda_label_upper_bound_, cuda_weights_, num_data_, dist_, scale_, gradients, hessians);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void CUDASurvivalCoxLoss::PrepareCUDACoxBuffers() {
  if (num_data_ <= 0) {
    return;
  }
  cuda_sort_order_.InitFromHostVector(sort_order_);
  cuda_tie_first_.InitFromHostVector(tie_first_);
  cuda_tie_last_.InitFromHostVector(tie_last_);
  cuda_sorted_w_.InitFromHostVector(sorted_w_);
  cuda_sorted_event_w_.InitFromHostVector(sorted_event_w_);

  const size_t n = static_cast<size_t>(num_data_);
  cuda_s_max_.ResizeDiscard(1);
  cuda_exp_s_.ResizeDiscard(n);
  cuda_rev_exp_s_.ResizeDiscard(n);
  cuda_rev_risk_sum_.ResizeDiscard(n);
  cuda_c12_in_.ResizeDiscard(n * 2);
  cuda_c12_out_.ResizeDiscard(n * 2);

  size_t bytes_max = 0;
  CUDASUCCESS_OR_FATAL(cub::DeviceReduce::Max(
      nullptr, bytes_max, static_cast<const double*>(nullptr), cuda_s_max_.RawData(), num_data_));
  size_t bytes_risk = 0;
  CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
      nullptr, bytes_risk, cuda_rev_exp_s_.RawData(), cuda_rev_risk_sum_.RawData(), num_data_));
  size_t bytes_haz = 0;
  CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveScan(
      nullptr, bytes_haz,
      reinterpret_cast<double2*>(cuda_c12_in_.RawData()),
      reinterpret_cast<double2*>(cuda_c12_out_.RawData()),
      Double2Add(), num_data_));
  scan_tmp_bytes_ = std::max<size_t>(1, std::max(bytes_max, std::max(bytes_risk, bytes_haz)));
  cuda_scan_tmp_.ResizeDiscard(scan_tmp_bytes_);
}

const double* CUDASurvivalCoxLoss::ConvertOutputCUDA(const data_size_t num_data,
                                                     const double* input,
                                                     double* output) const {
  if (num_data <= 0) {
    return output;
  }
  const int num_blocks = CUDABlockCount(num_data, kSurvivalBlockSize);
  SurvivalExpConvertOutputKernel<<<num_blocks, kSurvivalBlockSize>>>(num_data, input, output);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  return output;
}

void CUDASurvivalCoxLoss::LaunchGetGradientsKernel(const double* scores,
                                                   score_t* gradients,
                                                   score_t* hessians) const {
  if (num_data_ <= 0) {
    return;
  }
  size_t tmp_bytes = scan_tmp_bytes_;
  CUDASUCCESS_OR_FATAL(cub::DeviceReduce::Max(
      cuda_scan_tmp_.RawData(), tmp_bytes, scores, cuda_s_max_.RawData(), num_data_));

  const int num_blocks = CUDABlockCount(num_data_, kSurvivalBlockSize);
  CoxGatherExpScoreKernel<<<num_blocks, kSurvivalBlockSize>>>(
      num_data_, scores, cuda_s_max_.RawDataReadOnly(), cuda_sort_order_.RawDataReadOnly(),
      cuda_sorted_w_.RawDataReadOnly(), cuda_exp_s_.RawData(), cuda_rev_exp_s_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  tmp_bytes = scan_tmp_bytes_;
  CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
      cuda_scan_tmp_.RawData(), tmp_bytes,
      cuda_rev_exp_s_.RawData(), cuda_rev_risk_sum_.RawData(), num_data_));

  CoxEventHazardsKernel<<<num_blocks, kSurvivalBlockSize>>>(
      num_data_, cuda_tie_first_.RawDataReadOnly(), cuda_sorted_event_w_.RawDataReadOnly(),
      cuda_rev_risk_sum_.RawDataReadOnly(), reinterpret_cast<double2*>(cuda_c12_in_.RawData()));
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  tmp_bytes = scan_tmp_bytes_;
  CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveScan(
      cuda_scan_tmp_.RawData(), tmp_bytes,
      reinterpret_cast<double2*>(cuda_c12_in_.RawData()),
      reinterpret_cast<double2*>(cuda_c12_out_.RawData()),
      Double2Add(), num_data_));

  CoxScatterGradHessKernel<<<num_blocks, kSurvivalBlockSize>>>(
      num_data_, cuda_sort_order_.RawDataReadOnly(), cuda_tie_last_.RawDataReadOnly(),
      cuda_sorted_w_.RawDataReadOnly(), cuda_exp_s_.RawDataReadOnly(),
      cuda_sorted_event_w_.RawDataReadOnly(),
      reinterpret_cast<const double2*>(cuda_c12_out_.RawDataReadOnly()), gradients, hessians);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

}  // namespace Falcata

#endif  // USE_CUDA
