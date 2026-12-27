/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include <Falcata/cuda/cuda_algorithms.hpp>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/meta.h>

#include <cmath>
#include <cstdint>
#include <vector>

namespace Falcata {

namespace {

constexpr int kPGBMVarBlockSize = 256;

// Exact PGBM delta-method leaf variance (Sprangers et al., arXiv:2106.01682, Eq. 14).
// Unweighted:
//   mu_g = mean(g), mu_h = mean(h), H_hat = mu_h + lambda_l2 / n, r = mu_g / H_hat,
//   var = (1 / ((n - 1) * H_hat^2)) * sum_i ((g_i - mu_g) - r * (h_i - mu_h))^2.
// Weighted (g_i = w_i * g_raw, h_i = w_i * h_raw, skipping w_i <= 0):
//   W = sum w_i, W2 = sum w_i^2, mu_g = sum(g_i) / W, mu_h = sum(h_i) / W,
//   H_hat = mu_h + lambda_l2 / W, r = mu_g / H_hat,
//   var = (1 / ((W - W2 / W) * H_hat^2)) * sum_{w_i > 0} w_i * ((g_i/w_i - mu_g) - r * (h_i/w_i - mu_h))^2.
// Sum-of-squares form guarantees var >= 0 with zero cancellation and zero FP64 atomics.
__global__ void ComputePGBMLeafVarianceKernel(const score_t* __restrict__ gradients,
                                              const score_t* __restrict__ hessians,
                                              const label_t* __restrict__ weights,
                                              const data_size_t* __restrict__ data_indices,
                                              const data_size_t* __restrict__ leaf_data_start,
                                              const data_size_t* __restrict__ leaf_num_data,
                                              const int num_leaves,
                                              const double lambda_l2,
                                              double* __restrict__ out_leaf_var) {
  const int leaf = static_cast<int>(blockIdx.x);
  if (leaf >= num_leaves) {
    return;
  }
  const data_size_t cnt = leaf_num_data[leaf];
  if (cnt <= 1) {
    if (threadIdx.x == 0) {
      out_leaf_var[leaf] = 0.0;
    }
    return;
  }

  __shared__ double s_buf0[WARPSIZE];
  __shared__ double s_buf1[WARPSIZE];
  __shared__ double s_buf2[WARPSIZE];
  __shared__ double s_buf3[WARPSIZE];
  __shared__ double s_mu_g;
  __shared__ double s_mu_h;
  __shared__ double s_r;
  __shared__ double s_h_hat;
  __shared__ double s_denom_w;

  const uint32_t mask = 0xffffffffu;
  const uint32_t lane = threadIdx.x & (WARPSIZE - 1);
  const uint32_t warp_id = threadIdx.x / WARPSIZE;
  const uint32_t num_warps = blockDim.x / WARPSIZE;

  const int64_t start = static_cast<int64_t>(leaf_data_start[leaf]);
  const int64_t end = start + static_cast<int64_t>(cnt);

  // Pass 1: compute sums (sum_g, sum_h, sum_w, sum_w2).
  double sum_g = 0.0;
  double sum_h = 0.0;
  double sum_w = 0.0;
  double sum_w2 = 0.0;
  if (weights == nullptr) {
    for (int64_t p = start + static_cast<int64_t>(threadIdx.x); p < end;
         p += static_cast<int64_t>(blockDim.x)) {
      const data_size_t idx = data_indices[p];
      sum_g += static_cast<double>(gradients[idx]);
      sum_h += static_cast<double>(hessians[idx]);
    }
  } else {
    for (int64_t p = start + static_cast<int64_t>(threadIdx.x); p < end;
         p += static_cast<int64_t>(blockDim.x)) {
      const data_size_t idx = data_indices[p];
      const double w = static_cast<double>(weights[idx]);
      if (w > 0.0 && isfinite(w)) {
        sum_g += static_cast<double>(gradients[idx]);
        sum_h += static_cast<double>(hessians[idx]);
        sum_w += w;
        sum_w2 += w * w;
      }
    }
  }
  for (uint32_t off = WARPSIZE / 2; off >= 1; off >>= 1) {
    sum_g += __shfl_down_sync(mask, sum_g, off);
    sum_h += __shfl_down_sync(mask, sum_h, off);
    if (weights != nullptr) {
      sum_w += __shfl_down_sync(mask, sum_w, off);
      sum_w2 += __shfl_down_sync(mask, sum_w2, off);
    }
  }
  if (lane == 0) {
    s_buf0[warp_id] = sum_g;
    s_buf1[warp_id] = sum_h;
    if (weights != nullptr) {
      s_buf2[warp_id] = sum_w;
      s_buf3[warp_id] = sum_w2;
    }
  }
  __syncthreads();
  if (warp_id == 0) {
    sum_g = (lane < num_warps) ? s_buf0[lane] : 0.0;
    sum_h = (lane < num_warps) ? s_buf1[lane] : 0.0;
    sum_w = (weights != nullptr && lane < num_warps) ? s_buf2[lane] : 0.0;
    sum_w2 = (weights != nullptr && lane < num_warps) ? s_buf3[lane] : 0.0;
    for (uint32_t off = WARPSIZE / 2; off >= 1; off >>= 1) {
      sum_g += __shfl_down_sync(mask, sum_g, off);
      sum_h += __shfl_down_sync(mask, sum_h, off);
      if (weights != nullptr) {
        sum_w += __shfl_down_sync(mask, sum_w, off);
        sum_w2 += __shfl_down_sync(mask, sum_w2, off);
      }
    }
    if (lane == 0) {
      if (weights == nullptr) {
        sum_w = static_cast<double>(cnt);
        sum_w2 = static_cast<double>(cnt);
      }
      const double denom_w = (sum_w > 0.0) ? (sum_w - sum_w2 / sum_w) : 0.0;
      const double inv_w = (sum_w > 0.0) ? (1.0 / sum_w) : 0.0;
      const double mu_g = sum_g * inv_w;
      const double mu_h = sum_h * inv_w;
      const double h_hat = mu_h + lambda_l2 * inv_w;
      s_mu_g = mu_g;
      s_mu_h = mu_h;
      s_h_hat = h_hat;
      s_denom_w = denom_w;
      s_r = (fabs(h_hat) > kEpsilon) ? (mu_g / h_hat) : 0.0;
    }
  }
  __syncthreads();

  const double h_hat = s_h_hat;
  const double denom_w = s_denom_w;
  if (!(fabs(h_hat) > kEpsilon) || !(denom_w > kEpsilon)) {
    if (threadIdx.x == 0) {
      out_leaf_var[leaf] = 0.0;
    }
    return;
  }
  const double mu_g = s_mu_g;
  const double mu_h = s_mu_h;
  const double r = s_r;

  // Pass 2: weighted sum of squared centered delta-method deviations.
  double sum_sq = 0.0;
  if (weights == nullptr) {
    for (int64_t p = start + static_cast<int64_t>(threadIdx.x); p < end;
         p += static_cast<int64_t>(blockDim.x)) {
      const data_size_t idx = data_indices[p];
      const double dg = static_cast<double>(gradients[idx]) - mu_g;
      const double dh = static_cast<double>(hessians[idx]) - mu_h;
      const double d = dg - r * dh;
      sum_sq += d * d;
    }
  } else {
    for (int64_t p = start + static_cast<int64_t>(threadIdx.x); p < end;
         p += static_cast<int64_t>(blockDim.x)) {
      const data_size_t idx = data_indices[p];
      const double w = static_cast<double>(weights[idx]);
      if (w > 0.0 && isfinite(w)) {
        const double inv_wi = 1.0 / w;
        const double dg = static_cast<double>(gradients[idx]) * inv_wi - mu_g;
        const double dh = static_cast<double>(hessians[idx]) * inv_wi - mu_h;
        const double d = dg - r * dh;
        sum_sq += w * d * d;
      }
    }
  }
  for (uint32_t off = WARPSIZE / 2; off >= 1; off >>= 1) {
    sum_sq += __shfl_down_sync(mask, sum_sq, off);
  }
  if (lane == 0) {
    s_buf0[warp_id] = sum_sq;
  }
  __syncthreads();
  if (warp_id == 0) {
    sum_sq = (lane < num_warps) ? s_buf0[lane] : 0.0;
    for (uint32_t off = WARPSIZE / 2; off >= 1; off >>= 1) {
      sum_sq += __shfl_down_sync(mask, sum_sq, off);
    }
    if (lane == 0) {
      const double denom = denom_w * h_hat * h_hat;
      const double v = (denom > 0.0 && isfinite(sum_sq)) ? (sum_sq / denom) : 0.0;
      out_leaf_var[leaf] = (isfinite(v) && v > 0.0) ? v : 0.0;
    }
  }
}

#ifdef USE_NCCL
// Pass 1 for multi-GPU NCCL: accumulate per-leaf [sum_g, sum_h, sum_w, sum_w2] locally.
__global__ void ComputePGBMLeafPass1Kernel(const score_t* __restrict__ gradients,
                                           const score_t* __restrict__ hessians,
                                           const label_t* __restrict__ weights,
                                           const data_size_t* __restrict__ data_indices,
                                           const data_size_t* __restrict__ leaf_data_start,
                                           const data_size_t* __restrict__ leaf_num_data,
                                           const int num_leaves,
                                           double* __restrict__ out_stats4) {
  const int leaf = static_cast<int>(blockIdx.x);
  if (leaf >= num_leaves) return;
  const data_size_t cnt = leaf_num_data[leaf];
  if (cnt <= 0) {
    if (threadIdx.x == 0) {
      const size_t base = static_cast<size_t>(leaf) * 4;
      out_stats4[base + 0] = 0.0;
      out_stats4[base + 1] = 0.0;
      out_stats4[base + 2] = 0.0;
      out_stats4[base + 3] = 0.0;
    }
    return;
  }
  __shared__ double s_buf0[WARPSIZE];
  __shared__ double s_buf1[WARPSIZE];
  __shared__ double s_buf2[WARPSIZE];
  __shared__ double s_buf3[WARPSIZE];
  const uint32_t mask = 0xffffffffu;
  const uint32_t lane = threadIdx.x & (WARPSIZE - 1);
  const uint32_t warp_id = threadIdx.x / WARPSIZE;
  const uint32_t num_warps = blockDim.x / WARPSIZE;
  const int64_t start = static_cast<int64_t>(leaf_data_start[leaf]);
  const int64_t end = start + static_cast<int64_t>(cnt);
  double sum_g = 0.0, sum_h = 0.0, sum_w = 0.0, sum_w2 = 0.0;
  if (weights == nullptr) {
    for (int64_t p = start + static_cast<int64_t>(threadIdx.x); p < end;
         p += static_cast<int64_t>(blockDim.x)) {
      const data_size_t idx = data_indices[p];
      sum_g += static_cast<double>(gradients[idx]);
      sum_h += static_cast<double>(hessians[idx]);
    }
  } else {
    for (int64_t p = start + static_cast<int64_t>(threadIdx.x); p < end;
         p += static_cast<int64_t>(blockDim.x)) {
      const data_size_t idx = data_indices[p];
      const double w = static_cast<double>(weights[idx]);
      if (w > 0.0 && isfinite(w)) {
        sum_g += static_cast<double>(gradients[idx]);
        sum_h += static_cast<double>(hessians[idx]);
        sum_w += w;
        sum_w2 += w * w;
      }
    }
  }
  for (uint32_t off = WARPSIZE / 2; off >= 1; off >>= 1) {
    sum_g += __shfl_down_sync(mask, sum_g, off);
    sum_h += __shfl_down_sync(mask, sum_h, off);
    if (weights != nullptr) {
      sum_w += __shfl_down_sync(mask, sum_w, off);
      sum_w2 += __shfl_down_sync(mask, sum_w2, off);
    }
  }
  if (lane == 0) {
    s_buf0[warp_id] = sum_g;
    s_buf1[warp_id] = sum_h;
    if (weights != nullptr) {
      s_buf2[warp_id] = sum_w;
      s_buf3[warp_id] = sum_w2;
    }
  }
  __syncthreads();
  if (warp_id == 0) {
    sum_g = (lane < num_warps) ? s_buf0[lane] : 0.0;
    sum_h = (lane < num_warps) ? s_buf1[lane] : 0.0;
    sum_w = (weights != nullptr && lane < num_warps) ? s_buf2[lane] : 0.0;
    sum_w2 = (weights != nullptr && lane < num_warps) ? s_buf3[lane] : 0.0;
    for (uint32_t off = WARPSIZE / 2; off >= 1; off >>= 1) {
      sum_g += __shfl_down_sync(mask, sum_g, off);
      sum_h += __shfl_down_sync(mask, sum_h, off);
      if (weights != nullptr) {
        sum_w += __shfl_down_sync(mask, sum_w, off);
        sum_w2 += __shfl_down_sync(mask, sum_w2, off);
      }
    }
    if (lane == 0) {
      const size_t base = static_cast<size_t>(leaf) * 4;
      out_stats4[base + 0] = sum_g;
      out_stats4[base + 1] = sum_h;
      out_stats4[base + 2] = (weights == nullptr) ? static_cast<double>(cnt) : sum_w;
      out_stats4[base + 3] = (weights == nullptr) ? static_cast<double>(cnt) : sum_w2;
    }
  }
}

// Pass 2 for multi-GPU NCCL: accumulate local sum of squared centered deviations from global stats.
__global__ void ComputePGBMLeafPass2Kernel(const score_t* __restrict__ gradients,
                                           const score_t* __restrict__ hessians,
                                           const label_t* __restrict__ weights,
                                           const data_size_t* __restrict__ data_indices,
                                           const data_size_t* __restrict__ leaf_data_start,
                                           const data_size_t* __restrict__ leaf_num_data,
                                           const int num_leaves,
                                           const double lambda_l2,
                                           const double* __restrict__ global_stats4,
                                           double* __restrict__ out_sum_sq) {
  const int leaf = static_cast<int>(blockIdx.x);
  if (leaf >= num_leaves) return;
  const size_t base = static_cast<size_t>(leaf) * 4;
  const double sum_g = global_stats4[base + 0];
  const double sum_h = global_stats4[base + 1];
  const double sum_w = global_stats4[base + 2];
  const double sum_w2 = global_stats4[base + 3];
  const double denom_w = (sum_w > 0.0) ? (sum_w - sum_w2 / sum_w) : 0.0;
  const double inv_w = (sum_w > 0.0) ? (1.0 / sum_w) : 0.0;
  const double mu_g = sum_g * inv_w;
  const double mu_h = sum_h * inv_w;
  const double h_hat = mu_h + lambda_l2 * inv_w;
  const data_size_t cnt = leaf_num_data[leaf];
  if (cnt <= 0 || !(fabs(h_hat) > kEpsilon) || !(denom_w > kEpsilon)) {
    if (threadIdx.x == 0) {
      out_sum_sq[leaf] = 0.0;
    }
    return;
  }
  const double r = mu_g / h_hat;
  __shared__ double s_buf0[WARPSIZE];
  const uint32_t mask = 0xffffffffu;
  const uint32_t lane = threadIdx.x & (WARPSIZE - 1);
  const uint32_t warp_id = threadIdx.x / WARPSIZE;
  const uint32_t num_warps = blockDim.x / WARPSIZE;
  const int64_t start = static_cast<int64_t>(leaf_data_start[leaf]);
  const int64_t end = start + static_cast<int64_t>(cnt);
  double sum_sq = 0.0;
  if (weights == nullptr) {
    for (int64_t p = start + static_cast<int64_t>(threadIdx.x); p < end;
         p += static_cast<int64_t>(blockDim.x)) {
      const data_size_t idx = data_indices[p];
      const double d = (static_cast<double>(gradients[idx]) - mu_g) - r * (static_cast<double>(hessians[idx]) - mu_h);
      sum_sq += d * d;
    }
  } else {
    for (int64_t p = start + static_cast<int64_t>(threadIdx.x); p < end;
         p += static_cast<int64_t>(blockDim.x)) {
      const data_size_t idx = data_indices[p];
      const double w = static_cast<double>(weights[idx]);
      if (w > 0.0 && isfinite(w)) {
        const double inv_wi = 1.0 / w;
        const double d = (static_cast<double>(gradients[idx]) * inv_wi - mu_g) -
                         r * (static_cast<double>(hessians[idx]) * inv_wi - mu_h);
        sum_sq += w * d * d;
      }
    }
  }
  for (uint32_t off = WARPSIZE / 2; off >= 1; off >>= 1) {
    sum_sq += __shfl_down_sync(mask, sum_sq, off);
  }
  if (lane == 0) {
    s_buf0[warp_id] = sum_sq;
  }
  __syncthreads();
  if (warp_id == 0) {
    sum_sq = (lane < num_warps) ? s_buf0[lane] : 0.0;
    for (uint32_t off = WARPSIZE / 2; off >= 1; off >>= 1) {
      sum_sq += __shfl_down_sync(mask, sum_sq, off);
    }
    if (lane == 0) {
      out_sum_sq[leaf] = sum_sq;
    }
  }
}
#endif  // USE_NCCL

}  // namespace

void LaunchComputePGBMLeafVarianceCUDA(const score_t* gradients,
                                       const score_t* hessians,
                                       const label_t* weights,
                                       const data_size_t* data_indices,
                                       const data_size_t* leaf_data_start,
                                       const data_size_t* leaf_num_data,
                                       int num_leaves,
                                       double lambda_l2,
                                       cudaStream_t stream,
#ifdef USE_NCCL
                                       double* out_host_leaf_var,
                                       ncclComm_t nccl_comm) {
#else
                                       double* out_host_leaf_var) {
#endif  // USE_NCCL
  if (num_leaves <= 0) {
    return;
  }
#ifdef USE_NCCL
  if (nccl_comm != nullptr) {
    const size_t n_u = static_cast<size_t>(num_leaves);
    CUDAVector<double> d_stats4(n_u * 4);
    CUDAVector<double> d_sum_sq(n_u);
    ComputePGBMLeafPass1Kernel<<<num_leaves, kPGBMVarBlockSize, 0, stream>>>(
        gradients, hessians, weights, data_indices, leaf_data_start, leaf_num_data,
        num_leaves, d_stats4.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    NCCLAllReduce<double>(d_stats4.RawDataReadOnly(), d_stats4.RawData(), n_u * 4,
                          ncclFloat64, ncclSum, nccl_comm, stream);
    ComputePGBMLeafPass2Kernel<<<num_leaves, kPGBMVarBlockSize, 0, stream>>>(
        gradients, hessians, weights, data_indices, leaf_data_start, leaf_num_data,
        num_leaves, lambda_l2, d_stats4.RawDataReadOnly(), d_sum_sq.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    NCCLAllReduce<double>(d_sum_sq.RawDataReadOnly(), d_sum_sq.RawData(), n_u,
                          ncclFloat64, ncclSum, nccl_comm, stream);
    std::vector<double> h_stats4(n_u * 4, 0.0);
    std::vector<double> h_sum_sq(n_u, 0.0);
    CopyFromCUDADeviceToHostAsync<double>(h_stats4.data(), d_stats4.RawDataReadOnly(),
                                          n_u * 4, stream, __FILE__, __LINE__);
    CopyFromCUDADeviceToHostAsync<double>(h_sum_sq.data(), d_sum_sq.RawDataReadOnly(),
                                          n_u, stream, __FILE__, __LINE__);
    SynchronizeCUDAStream(stream, __FILE__, __LINE__);
    for (int l = 0; l < num_leaves; ++l) {
      const size_t base = static_cast<size_t>(l) * 4;
      const double sum_h = h_stats4[base + 1];
      const double sum_w = h_stats4[base + 2];
      const double sum_w2 = h_stats4[base + 3];
      const double denom_w = (sum_w > 0.0) ? (sum_w - sum_w2 / sum_w) : 0.0;
      const double inv_w = (sum_w > 0.0) ? (1.0 / sum_w) : 0.0;
      const double h_hat = sum_h * inv_w + lambda_l2 * inv_w;
      const double denom = denom_w * h_hat * h_hat;
      const double sq = h_sum_sq[static_cast<size_t>(l)];
      const double v = (denom > 0.0 && std::isfinite(sq)) ? (sq / denom) : 0.0;
      out_host_leaf_var[l] = (std::isfinite(v) && v > 0.0) ? v : 0.0;
    }
    return;
  }
#endif  // USE_NCCL
  CUDAVector<double> dev_leaf_var(static_cast<size_t>(num_leaves));
  ComputePGBMLeafVarianceKernel<<<num_leaves, kPGBMVarBlockSize, 0, stream>>>(
      gradients, hessians, weights, data_indices, leaf_data_start, leaf_num_data,
      num_leaves, lambda_l2, dev_leaf_var.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  CopyFromCUDADeviceToHostAsync<double>(out_host_leaf_var, dev_leaf_var.RawData(),
                                        static_cast<size_t>(num_leaves), stream, __FILE__, __LINE__);
  SynchronizeCUDAStream(stream, __FILE__, __LINE__);
}

}  // namespace Falcata

#endif  // USE_CUDA
