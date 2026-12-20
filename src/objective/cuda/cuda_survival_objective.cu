/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include "cuda_survival_objective.hpp"

#include <cub/cub.cuh>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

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
    const double w = sorted_w[r];
    if (w > 0.0) {
      const double shifted = s - s_max;
      es = (shifted < -745.0) ? 0.0 : (w * exp(shifted));
    }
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

constexpr int kGlobalCoxMaxBlocks = 512;
using CudaAtomicU64 = unsigned long long;  // NOLINT(runtime/int)

__global__ void CoxGlobalLocalMaxBlockKernel(const data_size_t num_data,
                                             const double* __restrict__ scores,
                                             const double* __restrict__ local_w,
                                             double* __restrict__ block_max,
                                             double* __restrict__ out_nf_flag) {
  __shared__ double s_warp[kSurvivalBlockSize / 32];
  double mx = -1.7976931348623157e308;
  bool has_any = false;
  int loc_nf = 0;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < static_cast<int64_t>(num_data);
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const double s = scores[i];
    if (!isfinite(s)) {
      loc_nf = 1;
    } else {
      const double w = (local_w != nullptr) ? local_w[i] : 1.0;
      if (w > 0.0 && (!has_any || s > mx)) {
        mx = s;
        has_any = true;
      }
    }
  }
  if (loc_nf != 0) {
    atomicExch(reinterpret_cast<CudaAtomicU64*>(out_nf_flag),
               static_cast<CudaAtomicU64>(__double_as_longlong(1.0)));
  }
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const double ov = __shfl_down_sync(0xffffffffu, mx, off);
    const int oany = __shfl_down_sync(0xffffffffu, has_any ? 1 : 0, off);
    if (oany && (!has_any || ov > mx)) {
      mx = ov;
      has_any = true;
    }
  }
  if (lane == 0) {
    s_warp[warp] = has_any ? mx : -1.7976931348623157e308;
  }
  __syncthreads();
  if (warp == 0) {
    double v = (lane < (kSurvivalBlockSize / 32)) ? s_warp[lane] : -1.7976931348623157e308;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const double ov = __shfl_down_sync(0xffffffffu, v, off);
      if (ov > v) {
        v = ov;
      }
    }
    if (lane == 0) {
      block_max[blockIdx.x] = v;
    }
  }
}

__global__ void CoxGlobalLocalMaxFinalKernel(const double* __restrict__ block_max,
                                             const int num_blocks,
                                             const double* __restrict__ nf_flag_to_nan,
                                             double* __restrict__ out_max) {
  __shared__ double s_warp[kSurvivalBlockSize / 32];
  double mx = -1.7976931348623157e308;
  bool has_any = false;
  for (int i = static_cast<int>(threadIdx.x); i < num_blocks; i += kSurvivalBlockSize) {
    const double v = block_max[i];
    if (!has_any || v > mx) {
      mx = v;
      has_any = true;
    }
  }
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const double ov = __shfl_down_sync(0xffffffffu, mx, off);
    const int oany = __shfl_down_sync(0xffffffffu, has_any ? 1 : 0, off);
    if (oany && (!has_any || ov > mx)) {
      mx = ov;
      has_any = true;
    }
  }
  if (lane == 0) {
    s_warp[warp] = has_any ? mx : -1.7976931348623157e308;
  }
  __syncthreads();
  if (warp == 0) {
    double v = (lane < (kSurvivalBlockSize / 32)) ? s_warp[lane] : -1.7976931348623157e308;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const double ov = __shfl_down_sync(0xffffffffu, v, off);
      if (ov > v) {
        v = ov;
      }
    }
    if (lane == 0) {
      if (nf_flag_to_nan != nullptr && *nf_flag_to_nan != 0.0) {
        *out_max = __longlong_as_double(0x7ff8000000000000ULL);
      } else {
        *out_max = v;
      }
    }
  }
}

__global__ void CoxSingleGPUMaxBlockKernel(const data_size_t n,
                                           const double* __restrict__ scores,
                                           const label_t* __restrict__ weights,
                                           double* __restrict__ block_max,
                                           double* __restrict__ out_nf_flag) {
  __shared__ double s_warp[kSurvivalBlockSize / 32];
  double mx = -1.7976931348623157e308;
  bool has_any = false;
  int loc_nf = 0;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < static_cast<int64_t>(n);
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const double s = scores[i];
    if (!isfinite(s)) {
      loc_nf = 1;
    } else {
      const double w = (weights != nullptr) ? static_cast<double>(weights[i]) : 1.0;
      if (w > 0.0 && (!has_any || s > mx)) {
        mx = s;
        has_any = true;
      }
    }
  }
  if (loc_nf != 0) {
    atomicExch(reinterpret_cast<CudaAtomicU64*>(out_nf_flag),
               static_cast<CudaAtomicU64>(__double_as_longlong(1.0)));
  }
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const double ov = __shfl_down_sync(0xffffffffu, mx, off);
    const int oany = __shfl_down_sync(0xffffffffu, has_any ? 1 : 0, off);
    if (oany && (!has_any || ov > mx)) {
      mx = ov;
      has_any = true;
    }
  }
  if (lane == 0) {
    s_warp[warp] = has_any ? mx : -1.7976931348623157e308;
  }
  __syncthreads();
  if (warp == 0) {
    double v = (lane < (kSurvivalBlockSize / 32)) ? s_warp[lane] : -1.7976931348623157e308;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const double ov = __shfl_down_sync(0xffffffffu, v, off);
      if (ov > v) {
        v = ov;
      }
    }
    if (lane == 0) {
      block_max[blockIdx.x] = v;
    }
  }
}

__global__ void CoxAccumLocalBucketWKernel(const data_size_t num_times,
                                           const double* __restrict__ scores,
                                           const double* __restrict__ d_s_max_nf,
                                           const data_size_t* __restrict__ bucket_starts,
                                           const data_size_t* __restrict__ bucket_rows,
                                           const double* __restrict__ local_w,
                                           double* __restrict__ out_local_W) {
  const data_size_t u = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (u >= num_times) {
    return;
  }
  if (d_s_max_nf[1] != 0.0) {
    out_local_W[u] = 0.0;
    return;
  }
  const double s_max = d_s_max_nf[0];
  const data_size_t start = bucket_starts[u];
  const data_size_t end = bucket_starts[u + 1];
  double sum_w = 0.0;
  for (data_size_t p = start; p < end; ++p) {
    const data_size_t row = bucket_rows[p];
    const double w = local_w[row];
    if (w == 0.0) {
      continue;
    }
    const double shifted = scores[row] - s_max;
    if (shifted >= -745.0) {
      sum_w += w * exp(shifted);
    }
  }
  out_local_W[u] = sum_w;
}

__global__ void CoxReverseBucketWKernel(const data_size_t num_times,
                                        const double* __restrict__ global_W,
                                        double* __restrict__ rev_W) {
  const data_size_t u = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (u < num_times) {
    rev_W[num_times - 1 - u] = global_W[u];
  }
}

__global__ void CoxBucketHazardsKernel(const data_size_t num_times,
                                       const double* __restrict__ global_event_w,
                                       const double* __restrict__ rev_R,
                                       double2* __restrict__ c12_in) {
  const data_size_t u = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (u >= num_times) {
    return;
  }
  const double dw = global_event_w[u];
  if (dw > 0.0) {
    const double risk = rev_R[num_times - 1 - u];
    if (isnan(risk)) {
      c12_in[u] = make_double2(risk, risk);
    } else if (risk > 0.0) {
      const double inv = 1.0 / risk;
      c12_in[u] = make_double2(dw * inv, dw * inv * inv);
    } else {
      c12_in[u] = make_double2(0.0, 0.0);
    }
  } else {
    c12_in[u] = make_double2(0.0, 0.0);
  }
}

__global__ void CoxGlobalScatterGradHessKernel(const data_size_t local_n,
                                               const double* __restrict__ scores,
                                               const double* __restrict__ d_s_max_nf,
                                               const data_size_t* __restrict__ local_bucket,
                                               const double* __restrict__ local_w,
                                               const double* __restrict__ local_event_w,
                                               const double2* __restrict__ bucket_c12_out,
                                               score_t* __restrict__ out_gradients,
                                               score_t* __restrict__ out_hessians) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= local_n) {
    return;
  }
  const double w = local_w[i];
  if (w == 0.0) {
    out_gradients[i] = 0.0f;
    out_hessians[i] = 0.0f;
    return;
  }
  if (d_s_max_nf[1] != 0.0) {
    const score_t qnan = __int_as_float(0x7fc00000);
    out_gradients[i] = qnan;
    out_hessians[i] = qnan;
    return;
  }
  const double shifted = scores[i] - d_s_max_nf[0];
  const double es = (shifted < -745.0) ? 0.0 : (w * exp(shifted));
  const double2 h12 = bucket_c12_out[local_bucket[i]];
  const double g = es * h12.x - local_event_w[i];
  const double raw_h = es * h12.x - es * es * h12.y;
  const double h = isnan(raw_h) ? raw_h : ((raw_h > 1e-16) ? raw_h : 1e-16);
  out_gradients[i] = static_cast<score_t>(g);
  out_hessians[i] = static_cast<score_t>(h);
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

void CUDASurvivalCoxLoss::EnsureNCCLCoxStream() const {
  if (nccl_cox_stream_ == nullptr) {
    nccl_cox_stream_ = CUDAStreamCreateNonBlocking();
  }
  if (nccl_ready_event_ == nullptr) {
    CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&nccl_ready_event_, cudaEventDisableTiming));
  }
  if (nccl_done_event_ == nullptr) {
    CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&nccl_done_event_, cudaEventDisableTiming));
  }
}

void CUDASurvivalCoxLoss::PrepareGlobalTimeGridBuffers() {
  if (!use_global_time_grid_ || num_global_times_ <= 0) {
    return;
  }
  // Reclaim single-GPU Cox buffers that are unused in global time-grid mode.
  cuda_sort_order_.Clear();
  cuda_tie_first_.Clear();
  cuda_tie_last_.Clear();
  cuda_sorted_w_.Clear();
  cuda_sorted_event_w_.Clear();
  cuda_s_max_.Clear();
  cuda_exp_s_.Clear();
  cuda_rev_exp_s_.Clear();
  cuda_rev_risk_sum_.Clear();
  cuda_c12_in_.Clear();
  cuda_c12_out_.Clear();
  cuda_scan_tmp_.Clear();
  scan_tmp_bytes_ = 0;

  cuda_local_time_bucket_.InitFromHostVector(local_time_bucket_);
  cuda_local_bucket_starts_.InitFromHostVector(local_bucket_starts_);
  cuda_local_bucket_rows_.InitFromHostVector(local_bucket_rows_);
  cuda_local_w_.InitFromHostVector(local_w_);
  cuda_local_event_w_.InitFromHostVector(local_event_w_);
  cuda_global_event_w_.InitFromHostVector(global_event_w_);

  const int blocks = std::max(1, std::min(kGlobalCoxMaxBlocks, CUDABlockCount(num_data_, kSurvivalBlockSize)));
  cuda_global_block_max_.ResizeDiscard(static_cast<size_t>(blocks));
  cuda_global_s_max_nf_.ResizeDiscard(2);

  const size_t u = static_cast<size_t>(num_global_times_);
  cuda_local_W_.ResizeDiscard(u);
  cuda_global_W_.ResizeDiscard(u);
  cuda_rev_W_.ResizeDiscard(u);
  cuda_rev_R_.ResizeDiscard(u);
  cuda_bucket_c12_in_.ResizeDiscard(u * 2);
  cuda_bucket_c12_out_.ResizeDiscard(u * 2);

  size_t bytes_risk = 0;
  CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
      nullptr, bytes_risk, cuda_rev_W_.RawData(), cuda_rev_R_.RawData(), num_global_times_));
  size_t bytes_haz = 0;
  CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveScan(
      nullptr, bytes_haz,
      reinterpret_cast<double2*>(cuda_bucket_c12_in_.RawData()),
      reinterpret_cast<double2*>(cuda_bucket_c12_out_.RawData()),
      Double2Add(), num_global_times_));
  global_scan_tmp_bytes_ = std::max<size_t>(1, std::max(bytes_risk, bytes_haz));
  cuda_global_scan_tmp_.ResizeDiscard(global_scan_tmp_bytes_);
}

void CUDASurvivalCoxLoss::LaunchGlobalBucketFinalize(const double* scores,
                                                     const double* d_s_max_nf,
                                                     const double* d_global_W,
                                                     score_t* gradients,
                                                     score_t* hessians) const {
  const int u_blocks = CUDABlockCount(num_global_times_, kSurvivalBlockSize);
  CoxReverseBucketWKernel<<<u_blocks, kSurvivalBlockSize>>>(
      num_global_times_, d_global_W, cuda_rev_W_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  size_t tmp_bytes = global_scan_tmp_bytes_;
  CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
      cuda_global_scan_tmp_.RawData(), tmp_bytes,
      cuda_rev_W_.RawData(), cuda_rev_R_.RawData(), num_global_times_));

  CoxBucketHazardsKernel<<<u_blocks, kSurvivalBlockSize>>>(
      num_global_times_, cuda_global_event_w_.RawDataReadOnly(),
      cuda_rev_R_.RawDataReadOnly(), reinterpret_cast<double2*>(cuda_bucket_c12_in_.RawData()));
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  tmp_bytes = global_scan_tmp_bytes_;
  CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveScan(
      cuda_global_scan_tmp_.RawData(), tmp_bytes,
      reinterpret_cast<double2*>(cuda_bucket_c12_in_.RawData()),
      reinterpret_cast<double2*>(cuda_bucket_c12_out_.RawData()),
      Double2Add(), num_global_times_));

  const int n_blocks = CUDABlockCount(num_data_, kSurvivalBlockSize);
  CoxGlobalScatterGradHessKernel<<<n_blocks, kSurvivalBlockSize>>>(
      num_data_, scores, d_s_max_nf,
      cuda_local_time_bucket_.RawDataReadOnly(),
      cuda_local_w_.RawDataReadOnly(),
      cuda_local_event_w_.RawDataReadOnly(),
      reinterpret_cast<const double2*>(cuda_bucket_c12_out_.RawDataReadOnly()),
      gradients, hessians);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void CUDASurvivalCoxLoss::ComputeLocalMaxAndNonFinite(const double* scores,
                                                      double* out_local_max,
                                                      double* out_local_nf) const {
  CHECK(use_global_time_grid_);
  if (num_data_ <= 0) {
    *out_local_max = -std::numeric_limits<double>::max();
    *out_local_nf = 0.0;
    return;
  }
  SetCUDAMemory<double>(cuda_global_s_max_nf_.RawData(), 0, 2, __FILE__, __LINE__);
  const int red_blocks = std::min(kGlobalCoxMaxBlocks, CUDABlockCount(num_data_, kSurvivalBlockSize));
  CoxGlobalLocalMaxBlockKernel<<<red_blocks, kSurvivalBlockSize>>>(
      num_data_, scores, cuda_local_w_.RawDataReadOnly(), cuda_global_block_max_.RawData(),
      cuda_global_s_max_nf_.RawData() + 1);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  CoxGlobalLocalMaxFinalKernel<<<1, kSurvivalBlockSize>>>(
      cuda_global_block_max_.RawDataReadOnly(), red_blocks, nullptr, cuda_global_s_max_nf_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  double h_vals[2] = {-1.7976931348623157e308, 0.0};
  CopyFromCUDADeviceToHost<double>(h_vals, cuda_global_s_max_nf_.RawDataReadOnly(), 2, __FILE__, __LINE__);
  *out_local_max = h_vals[0];
  *out_local_nf = h_vals[1];
}

void CUDASurvivalCoxLoss::ComputeLocalBucketW(const double* scores,
                                              const double global_s_max,
                                              const double global_nf,
                                              std::vector<double>* out_local_W) const {
  CHECK(use_global_time_grid_);
  const double h_vals[2] = {global_s_max, global_nf};
  CopyFromHostToCUDADevice<double>(cuda_global_s_max_nf_.RawData(), h_vals, 2, __FILE__, __LINE__);
  const int u_blocks = CUDABlockCount(num_global_times_, kSurvivalBlockSize);
  CoxAccumLocalBucketWKernel<<<u_blocks, kSurvivalBlockSize>>>(
      num_global_times_, scores, cuda_global_s_max_nf_.RawDataReadOnly(),
      cuda_local_bucket_starts_.RawDataReadOnly(), cuda_local_bucket_rows_.RawDataReadOnly(),
      cuda_local_w_.RawDataReadOnly(), cuda_local_W_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  out_local_W->resize(static_cast<size_t>(num_global_times_));
  CopyFromCUDADeviceToHost<double>(
      out_local_W->data(), cuda_local_W_.RawDataReadOnly(), static_cast<size_t>(num_global_times_), __FILE__, __LINE__);
}

void CUDASurvivalCoxLoss::FinalizeGradientsFromGlobalW(const double* scores,
                                                       const double global_s_max,
                                                       const double global_nf,
                                                       const std::vector<double>& global_W,
                                                       score_t* gradients,
                                                       score_t* hessians) const {
  CHECK(use_global_time_grid_);
  CHECK_EQ(static_cast<data_size_t>(global_W.size()), num_global_times_);
  const double h_vals[2] = {global_s_max, global_nf};
  CopyFromHostToCUDADevice<double>(cuda_global_s_max_nf_.RawData(), h_vals, 2, __FILE__, __LINE__);
  CopyFromHostToCUDADevice<double>(
      cuda_global_W_.RawData(), global_W.data(), static_cast<size_t>(num_global_times_), __FILE__, __LINE__);
  LaunchGlobalBucketFinalize(
      scores, cuda_global_s_max_nf_.RawDataReadOnly(), cuda_global_W_.RawDataReadOnly(), gradients, hessians);
}

void CUDASurvivalCoxLoss::LaunchGetGradientsKernel(const double* scores,
                                                   score_t* gradients,
                                                   score_t* hessians) const {
  if (num_data_ <= 0) {
    return;
  }
  if (use_global_time_grid_) {
    // Global NCCL Cox risk sets: 2 collectives per iteration (2-double [s_max, nf] max + U-double bucket W sum),
    // ordered via persistent non-blocking nccl_cox_stream_ and cross-stream events.
    SetCUDAMemory<double>(cuda_global_s_max_nf_.RawData(), 0, 2, __FILE__, __LINE__);
    const int red_blocks = std::min(kGlobalCoxMaxBlocks, CUDABlockCount(num_data_, kSurvivalBlockSize));
    CoxGlobalLocalMaxBlockKernel<<<red_blocks, kSurvivalBlockSize>>>(
        num_data_, scores, cuda_local_w_.RawDataReadOnly(), cuda_global_block_max_.RawData(),
        cuda_global_s_max_nf_.RawData() + 1);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    CoxGlobalLocalMaxFinalKernel<<<1, kSurvivalBlockSize>>>(
        cuda_global_block_max_.RawDataReadOnly(), red_blocks, nullptr, cuda_global_s_max_nf_.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    if (nccl_communicator_ != nullptr) {
      EnsureNCCLCoxStream();
      CUDASUCCESS_OR_FATAL(cudaEventRecord(nccl_ready_event_, nullptr));
      CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(nccl_cox_stream_, nccl_ready_event_, 0));
      NCCLAllReduce<double>(cuda_global_s_max_nf_.RawDataReadOnly(), cuda_global_s_max_nf_.RawData(),
                            2, ncclFloat64, ncclMax, nccl_communicator_, nccl_cox_stream_);
      CUDASUCCESS_OR_FATAL(cudaEventRecord(nccl_done_event_, nccl_cox_stream_));
      CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(nullptr, nccl_done_event_, 0));
    }

    const int u_blocks = CUDABlockCount(num_global_times_, kSurvivalBlockSize);
    CoxAccumLocalBucketWKernel<<<u_blocks, kSurvivalBlockSize>>>(
        num_global_times_, scores, cuda_global_s_max_nf_.RawDataReadOnly(),
        cuda_local_bucket_starts_.RawDataReadOnly(), cuda_local_bucket_rows_.RawDataReadOnly(),
        cuda_local_w_.RawDataReadOnly(), cuda_local_W_.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    const double* d_global_W = cuda_local_W_.RawDataReadOnly();
    if (nccl_communicator_ != nullptr) {
      EnsureNCCLCoxStream();
      CUDASUCCESS_OR_FATAL(cudaEventRecord(nccl_ready_event_, nullptr));
      CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(nccl_cox_stream_, nccl_ready_event_, 0));
      NCCLAllReduce<double>(cuda_local_W_.RawDataReadOnly(), cuda_global_W_.RawData(),
                            static_cast<size_t>(num_global_times_), ncclFloat64, ncclSum,
                            nccl_communicator_, nccl_cox_stream_);
      CUDASUCCESS_OR_FATAL(cudaEventRecord(nccl_done_event_, nccl_cox_stream_));
      CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(nullptr, nccl_done_event_, 0));
      d_global_W = cuda_global_W_.RawDataReadOnly();
    }

    LaunchGlobalBucketFinalize(
        scores, cuda_global_s_max_nf_.RawDataReadOnly(), d_global_W, gradients, hessians);
    return;
  }

  // Single-GPU Cox stabilization: exclude zero-weight rows from s_max while preserving NaN propagation.
  const int red_blocks = std::min(kGlobalCoxMaxBlocks, CUDABlockCount(num_data_, kSurvivalBlockSize));
  if (cuda_global_block_max_.Size() < static_cast<size_t>(red_blocks)) {
    cuda_global_block_max_.ResizeDiscard(static_cast<size_t>(red_blocks));
  }
  if (cuda_global_s_max_nf_.Size() < 2) {
    cuda_global_s_max_nf_.ResizeDiscard(2);
  }
  SetCUDAMemory<double>(cuda_global_s_max_nf_.RawData(), 0, 2, __FILE__, __LINE__);
  CoxSingleGPUMaxBlockKernel<<<red_blocks, kSurvivalBlockSize>>>(
      num_data_, scores, cuda_weights_, cuda_global_block_max_.RawData(),
      cuda_global_s_max_nf_.RawData() + 1);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  CoxGlobalLocalMaxFinalKernel<<<1, kSurvivalBlockSize>>>(
      cuda_global_block_max_.RawDataReadOnly(), red_blocks,
      cuda_global_s_max_nf_.RawDataReadOnly() + 1, cuda_s_max_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  size_t tmp_bytes = scan_tmp_bytes_;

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
