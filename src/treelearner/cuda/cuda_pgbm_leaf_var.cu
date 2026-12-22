/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include <Falcata/cuda/cuda_algorithms.hpp>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/meta.h>

#include <cstdint>
#include <vector>

namespace Falcata {

namespace {

constexpr int kPGBMVarBlockSize = 256;

// Exact PGBM delta-method leaf variance (Sprangers et al., JMLR 2021, Eq. 9):
//   mu_g = mean(g), mu_h = mean(h), H_hat = mu_h + lambda_l2 / n, r = mu_g / H_hat,
//   var = (1 / ((n - 1) * H_hat^2)) * sum_i ((g_i - mu_g) - r * (h_i - mu_h))^2.
// Sum-of-squares form guarantees var >= 0 with zero cancellation and zero FP64 atomics.
__global__ void ComputePGBMLeafVarianceKernel(const score_t* __restrict__ gradients,
                                              const score_t* __restrict__ hessians,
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
  __shared__ double s_mu_g;
  __shared__ double s_mu_h;
  __shared__ double s_r;
  __shared__ double s_h_hat;

  const uint32_t mask = 0xffffffffu;
  const uint32_t lane = threadIdx.x & (WARPSIZE - 1);
  const uint32_t warp_id = threadIdx.x / WARPSIZE;
  const uint32_t num_warps = blockDim.x / WARPSIZE;

  const int64_t start = static_cast<int64_t>(leaf_data_start[leaf]);
  const int64_t end = start + static_cast<int64_t>(cnt);

  // Pass 1: compute mean gradient and mean hessian in leaf.
  double sum_g = 0.0;
  double sum_h = 0.0;
  for (int64_t p = start + static_cast<int64_t>(threadIdx.x); p < end;
       p += static_cast<int64_t>(blockDim.x)) {
    const data_size_t idx = data_indices[p];
    sum_g += static_cast<double>(gradients[idx]);
    sum_h += static_cast<double>(hessians[idx]);
  }
  for (uint32_t off = WARPSIZE / 2; off >= 1; off >>= 1) {
    sum_g += __shfl_down_sync(mask, sum_g, off);
    sum_h += __shfl_down_sync(mask, sum_h, off);
  }
  if (lane == 0) {
    s_buf0[warp_id] = sum_g;
    s_buf1[warp_id] = sum_h;
  }
  __syncthreads();
  if (warp_id == 0) {
    sum_g = (lane < num_warps) ? s_buf0[lane] : 0.0;
    sum_h = (lane < num_warps) ? s_buf1[lane] : 0.0;
    for (uint32_t off = WARPSIZE / 2; off >= 1; off >>= 1) {
      sum_g += __shfl_down_sync(mask, sum_g, off);
      sum_h += __shfl_down_sync(mask, sum_h, off);
    }
    if (lane == 0) {
      const double inv_n = 1.0 / static_cast<double>(cnt);
      const double mu_g = sum_g * inv_n;
      const double mu_h = sum_h * inv_n;
      const double h_hat = mu_h + lambda_l2 * inv_n;
      s_mu_g = mu_g;
      s_mu_h = mu_h;
      s_h_hat = h_hat;
      s_r = (fabs(h_hat) > kEpsilon) ? (mu_g / h_hat) : 0.0;
    }
  }
  __syncthreads();

  const double h_hat = s_h_hat;
  if (!(fabs(h_hat) > kEpsilon)) {
    if (threadIdx.x == 0) {
      out_leaf_var[leaf] = 0.0;
    }
    return;
  }
  const double mu_g = s_mu_g;
  const double mu_h = s_mu_h;
  const double r = s_r;

  // Pass 2: sum of squared centered delta-method deviations ((g - mu_g) - r * (h - mu_h))^2.
  double sum_sq = 0.0;
  for (int64_t p = start + static_cast<int64_t>(threadIdx.x); p < end;
       p += static_cast<int64_t>(blockDim.x)) {
    const data_size_t idx = data_indices[p];
    const double dg = static_cast<double>(gradients[idx]) - mu_g;
    const double dh = static_cast<double>(hessians[idx]) - mu_h;
    const double d = dg - r * dh;
    sum_sq += d * d;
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
      const double denom = static_cast<double>(cnt - 1) * h_hat * h_hat;
      const double v = (denom > 0.0 && isfinite(sum_sq)) ? (sum_sq / denom) : 0.0;
      out_leaf_var[leaf] = (isfinite(v) && v > 0.0) ? v : 0.0;
    }
  }
}

}  // namespace

void LaunchComputePGBMLeafVarianceCUDA(const score_t* gradients,
                                       const score_t* hessians,
                                       const data_size_t* data_indices,
                                       const data_size_t* leaf_data_start,
                                       const data_size_t* leaf_num_data,
                                       int num_leaves,
                                       double lambda_l2,
                                       double* out_host_leaf_var) {
  if (num_leaves <= 0 || out_host_leaf_var == nullptr) {
    return;
  }
  CUDAVector<double> cuda_leaf_var(static_cast<size_t>(num_leaves));
  ComputePGBMLeafVarianceKernel<<<num_leaves, kPGBMVarBlockSize>>>(
      gradients, hessians, data_indices, leaf_data_start, leaf_num_data,
      num_leaves, lambda_l2, cuda_leaf_var.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  CopyFromCUDADeviceToHost<double>(out_host_leaf_var, cuda_leaf_var.RawData(),
                                   static_cast<size_t>(num_leaves), __FILE__, __LINE__);
}

}  // namespace Falcata

#endif  // USE_CUDA
