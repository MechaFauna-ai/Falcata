/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include "cuda_era_objective.hpp"

#include <Falcata/cuda/cuda_utils.hu>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace Falcata {

namespace {

constexpr int kWarpSize = 32;
constexpr int kMaxGridY = 32768;

__device__ __forceinline__ double BlockReduceSum(double val, double* s_buf) {
  const int tid = static_cast<int>(threadIdx.x);
  s_buf[tid] = val;
  __syncthreads();
  for (int off = CUDAEraObjective::kCombineBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      s_buf[tid] += s_buf[tid + off];
    }
    __syncthreads();
  }
  const double res = s_buf[0];
  __syncthreads();
  return res;
}

// Pass 1: deterministic per-block shifted weighted sum of scores across all targets (no FP64 atomics,
// shift by era_ref_row[k, e] prevents catastrophic cancellation on constant offset scores).
template <bool USE_WEIGHT, bool USE_REF = true>
__global__ void EraScoreSumPass1Kernel(
    const data_size_t num_data,
    const int32_t num_eras,
    const int32_t total_stats_blocks,
    const int k_offset,
    const size_t weight_stride,
    const data_size_t* __restrict__ era_rows,
    const data_size_t* __restrict__ block_starts,
    const data_size_t* __restrict__ block_ends,
    const int32_t* __restrict__ block_era,
    const uint8_t* __restrict__ era_valid,
    const data_size_t* __restrict__ era_ref_row,
    const double* __restrict__ scores,
    const label_t* __restrict__ weights,
    double* __restrict__ block_partials) {
  __shared__ double s_sum[CUDAEraObjective::kStatsBlockSize];
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int k = k_offset + static_cast<int>(blockIdx.y);
  const int32_t e = block_era[b];
  const size_t ke = static_cast<size_t>(k) * static_cast<size_t>(num_eras) + static_cast<size_t>(e);
  const size_t out_idx = static_cast<size_t>(k) * static_cast<size_t>(total_stats_blocks) + static_cast<size_t>(b);
  if (era_valid[ke] == 0u) {
    if (tid == 0) {
      block_partials[out_idx] = 0.0;
    }
    return;
  }
  const int64_t beg = static_cast<int64_t>(block_starts[b]);
  const int64_t end = static_cast<int64_t>(block_ends[b]);
  const double* scores_k = scores + static_cast<size_t>(k) * static_cast<size_t>(num_data);
  const label_t* weights_k = USE_WEIGHT ? (weights + static_cast<size_t>(k) * weight_stride) : nullptr;
  const double s_ref = USE_REF ? scores_k[__ldg(era_ref_row + ke)] : 0.0;
  double acc = 0.0;
  for (int64_t p = beg + tid; p < end; p += CUDAEraObjective::kStatsBlockSize) {
    const data_size_t row = __ldg(era_rows + p);
    const double w = USE_WEIGHT ? static_cast<double>(__ldg(weights_k + row)) : 1.0;
    acc += w * (scores_k[row] - s_ref);
  }
  s_sum[tid] = acc;
  __syncthreads();
  for (int off = CUDAEraObjective::kStatsBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) s_sum[tid] += s_sum[tid + off];
    __syncthreads();
  }
  if (tid == 0) {
    block_partials[out_idx] = s_sum[0];
  }
}

// Pass 1 combine: deterministic warp-per-(era, target) reduction of per-block score sums into era_sdelta_mean.
__global__ void EraCombineMeanKernel(
    const int num_targets,
    const int32_t num_eras,
    const int32_t total_stats_blocks,
    const int32_t* __restrict__ era_block_offsets,
    const uint8_t* __restrict__ era_valid,
    const double* __restrict__ era_wsum,
    const double* __restrict__ block_partials,
    double* __restrict__ era_smean) {
  constexpr int kWarpsPerBlock = CUDAEraObjective::kCombineBlockSize / kWarpSize;
  const size_t ke = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(kWarpsPerBlock) +
                    static_cast<size_t>(threadIdx.x / kWarpSize);
  const int lane = static_cast<int>(threadIdx.x & (kWarpSize - 1));
  const size_t total = static_cast<size_t>(num_targets) * static_cast<size_t>(num_eras);
  if (ke >= total) return;
  if (era_valid[ke] == 0u) {
    if (lane == 0) {
      era_smean[ke] = 0.0;
    }
    return;
  }
  const int k = static_cast<int>(ke / static_cast<size_t>(num_eras));
  const int32_t e = static_cast<int32_t>(ke % static_cast<size_t>(num_eras));
  const int32_t beg = era_block_offsets[e];
  const int32_t end = era_block_offsets[e + 1];
  const double* part_k = block_partials + static_cast<size_t>(k) * static_cast<size_t>(total_stats_blocks);
  double acc = 0.0;
  for (int32_t b = beg + lane; b < end; b += kWarpSize) {
    acc += part_k[b];
  }
  for (int off = kWarpSize >> 1; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) {
    era_smean[ke] = acc / era_wsum[ke];
  }
}

// Pass 2: deterministic per-block shifted centered variance & covariance with y_hat across all targets.
template <bool USE_WEIGHT, bool USE_REF = true>
__global__ void EraCenteredStatsPass2Kernel(
    const data_size_t num_data,
    const int32_t num_eras,
    const int32_t total_stats_blocks,
    const int k_offset,
    const size_t weight_stride,
    const data_size_t* __restrict__ era_rows,
    const data_size_t* __restrict__ block_starts,
    const data_size_t* __restrict__ block_ends,
    const int32_t* __restrict__ block_era,
    const uint8_t* __restrict__ era_valid,
    const data_size_t* __restrict__ era_ref_row,
    const double* __restrict__ era_sdelta_mean,
    const double* __restrict__ scores,
    const double* __restrict__ y_hat,
    const label_t* __restrict__ weights,
    double* __restrict__ block_partials) {
  __shared__ double s_ds2[CUDAEraObjective::kStatsBlockSize];
  __shared__ double s_dsy[CUDAEraObjective::kStatsBlockSize];
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int k = k_offset + static_cast<int>(blockIdx.y);
  const int32_t e = block_era[b];
  const size_t ke = static_cast<size_t>(k) * static_cast<size_t>(num_eras) + static_cast<size_t>(e);
  const size_t out_base = (static_cast<size_t>(k) * static_cast<size_t>(total_stats_blocks) + static_cast<size_t>(b)) * 2;
  if (era_valid[ke] == 0u) {
    if (tid == 0) {
      block_partials[out_base + 0] = 0.0;
      block_partials[out_base + 1] = 0.0;
    }
    return;
  }
  const int64_t beg = static_cast<int64_t>(block_starts[b]);
  const int64_t end = static_cast<int64_t>(block_ends[b]);
  const size_t row_base = static_cast<size_t>(k) * static_cast<size_t>(num_data);
  const double* scores_k = scores + row_base;
  const double* y_hat_k = y_hat + row_base;
  const label_t* weights_k = USE_WEIGHT ? (weights + static_cast<size_t>(k) * weight_stride) : nullptr;
  const double s_ref = USE_REF ? scores_k[__ldg(era_ref_row + ke)] : 0.0;
  const double dsm = era_sdelta_mean[ke];
  double acc_ds2 = 0.0;
  double acc_dsy = 0.0;
  for (int64_t p = beg + tid; p < end; p += CUDAEraObjective::kStatsBlockSize) {
    const data_size_t row = __ldg(era_rows + p);
    const double w = USE_WEIGHT ? static_cast<double>(__ldg(weights_k + row)) : 1.0;
    const double ds = (scores_k[row] - s_ref) - dsm;
    acc_ds2 += w * ds * ds;
    acc_dsy += w * ds * y_hat_k[row];
  }
  s_ds2[tid] = acc_ds2;
  s_dsy[tid] = acc_dsy;
  __syncthreads();
  for (int off = CUDAEraObjective::kStatsBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      s_ds2[tid] += s_ds2[tid + off];
      s_dsy[tid] += s_dsy[tid + off];
    }
    __syncthreads();
  }
  if (tid == 0) {
    block_partials[out_base + 0] = s_ds2[0];
    block_partials[out_base + 1] = s_dsy[0];
  }
}

// Pass 2 combine: deterministic warp-per-(era, target) reduction into per-era (var, cov).
__global__ void EraCombineVarCovKernel(
    const int num_targets,
    const int32_t num_eras,
    const int32_t total_stats_blocks,
    const int32_t* __restrict__ era_block_offsets,
    const uint8_t* __restrict__ era_valid,
    const double* __restrict__ era_wsum,
    const double* __restrict__ block_partials,
    double* __restrict__ era_vc) {
  constexpr int kWarpsPerBlock = CUDAEraObjective::kCombineBlockSize / kWarpSize;
  const size_t ke = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(kWarpsPerBlock) +
                    static_cast<size_t>(threadIdx.x / kWarpSize);
  const int lane = static_cast<int>(threadIdx.x & (kWarpSize - 1));
  const size_t total = static_cast<size_t>(num_targets) * static_cast<size_t>(num_eras);
  if (ke >= total) return;
  if (era_valid[ke] == 0u) {
    if (lane == 0) {
      era_vc[ke * 2 + 0] = 0.0;
      era_vc[ke * 2 + 1] = 0.0;
    }
    return;
  }
  const int k = static_cast<int>(ke / static_cast<size_t>(num_eras));
  const int32_t e = static_cast<int32_t>(ke % static_cast<size_t>(num_eras));
  const int32_t beg = era_block_offsets[e];
  const int32_t end = era_block_offsets[e + 1];
  const double* part_k = block_partials + static_cast<size_t>(k) * static_cast<size_t>(total_stats_blocks) * 2;
  double acc_ds2 = 0.0;
  double acc_dsy = 0.0;
  for (int32_t b = beg + lane; b < end; b += kWarpSize) {
    acc_ds2 += part_k[static_cast<size_t>(b) * 2 + 0];
    acc_dsy += part_k[static_cast<size_t>(b) * 2 + 1];
  }
  for (int off = kWarpSize >> 1; off > 0; off >>= 1) {
    acc_ds2 += __shfl_down_sync(0xffffffffu, acc_ds2, off);
    acc_dsy += __shfl_down_sync(0xffffffffu, acc_dsy, off);
  }
  if (lane == 0) {
    const double inv_we = 1.0 / era_wsum[ke];
    era_vc[ke * 2 + 0] = acc_ds2 * inv_we;
    era_vc[ke * 2 + 1] = acc_dsy * inv_we;
  }
}

// Compute packed per-era gradient/Hessian parameters on GPU (one block per target),
// matching EraObjective::ComputeEraGradParams without host synchronization.
template <bool IS_SHARPE>
__global__ void EraComputeGradParamsKernel(
    const int32_t num_eras,
    const double corr_eps,
    const double sharpe_eps,
    const double sharpe_min_weight,
    const uint8_t* __restrict__ can_train,
    const int32_t* __restrict__ num_valid_eras,
    const double* __restrict__ total_valid_weight,
    const uint8_t* __restrict__ era_valid,
    const double* __restrict__ era_wsum,
    const double* __restrict__ era_smean,
    const double* __restrict__ era_vc,
    double* __restrict__ era_params) {
  __shared__ double s_buf[CUDAEraObjective::kCombineBlockSize];
  const int k = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const size_t era_base = static_cast<size_t>(k) * static_cast<size_t>(num_eras);
  const uint8_t* valid_k = era_valid + era_base;
  const double* wsum_k = era_wsum + era_base;
  const double* smean_k = era_smean + era_base;
  const double* vc_k = era_vc + era_base * 2;
  double* params_k = era_params + era_base * 4;

  if (can_train[k] == 0u || num_valid_eras[k] <= 0) {
    for (int32_t e = tid; e < num_eras; e += blockDim.x) {
      double* ep = params_k + static_cast<size_t>(e) * 4;
      ep[0] = 0.0;
      ep[1] = 0.0;
      ep[2] = 0.0;
      ep[3] = 0.0;
    }
    return;
  }

  const double e_valid = static_cast<double>(num_valid_eras[k]);
  const double w_tot = total_valid_weight[k];

  for (int32_t e = tid; e < num_eras; e += blockDim.x) {
    double* ep = params_k + static_cast<size_t>(e) * 4;
    if (valid_k[e] == 0u) {
      ep[0] = 0.0;
      ep[1] = 0.0;
      ep[2] = 0.0;
      ep[3] = 0.0;
      continue;
    }
    const double raw_svar = vc_k[static_cast<size_t>(e) * 2 + 0];
    const double svar = (raw_svar < 0.0) ? 0.0 : raw_svar;
    const double cov = vc_k[static_cast<size_t>(e) * 2 + 1];
    const double sstd = hypot(sqrt(svar), corr_eps);
    const double inv_sstd = 1.0 / sstd;
    double r_e = cov * inv_sstd;
    if (r_e > 1.0) r_e = 1.0;
    if (r_e < -1.0) r_e = -1.0;
    ep[0] = smean_k[e];
    ep[1] = inv_sstd;
    ep[2] = r_e;
    ep[3] = 1.0;
  }

  if constexpr (IS_SHARPE) {
    // Find first valid era's correlation as shift reference so identical per-era correlations
    // yield exact mu_r == r_ref with zero rounding residual.
    __syncthreads();
    if (tid == 0) {
      double r_ref = 0.0;
      for (int32_t e = 0; e < num_eras; ++e) {
        if (valid_k[e] != 0u) {
          r_ref = params_k[static_cast<size_t>(e) * 4 + 2];
          break;
        }
      }
      s_buf[0] = r_ref;
    }
    __syncthreads();
    const double r_ref = s_buf[0];
    __syncthreads();

    double local_sum_dr = 0.0;
    for (int32_t e = tid; e < num_eras; e += blockDim.x) {
      if (valid_k[e] == 0u) continue;
      local_sum_dr += params_k[static_cast<size_t>(e) * 4 + 2] - r_ref;
    }
    const double mu_r = r_ref + BlockReduceSum(local_sum_dr, s_buf) / e_valid;
    double local_var_r = 0.0;
    for (int32_t e = tid; e < num_eras; e += blockDim.x) {
      if (valid_k[e] == 0u) continue;
      const double dr = params_k[static_cast<size_t>(e) * 4 + 2] - mu_r;
      local_var_r += dr * dr;
    }
    const double raw_var_r = BlockReduceSum(local_var_r, s_buf) / e_valid;
    const double var_r = (raw_var_r < 0.0) ? 0.0 : raw_var_r;
    const double sigma_r = hypot(sqrt(var_r), sharpe_eps);
    const double inv_sigma_r2 = 1.0 / (sigma_r * sigma_r);
    double local_sum_u = 0.0;
    for (int32_t e = tid; e < num_eras; e += blockDim.x) {
      if (valid_k[e] == 0u) continue;
      const double dr = params_k[static_cast<size_t>(e) * 4 + 2] - mu_r;
      const double raw_u = 1.0 - (mu_r * inv_sigma_r2) * dr;
      const double clamped_u = (raw_u < sharpe_min_weight) ? sharpe_min_weight : raw_u;
      params_k[static_cast<size_t>(e) * 4 + 3] = clamped_u;
      local_sum_u += clamped_u;
    }
    const double sum_u = BlockReduceSum(local_sum_u, s_buf);
    if (sum_u > 0.0) {
      const double norm_u = e_valid / sum_u;
      for (int32_t e = tid; e < num_eras; e += blockDim.x) {
        if (valid_k[e] == 0u) continue;
        params_k[static_cast<size_t>(e) * 4 + 3] *= norm_u;
      }
    } else {
      for (int32_t e = tid; e < num_eras; e += blockDim.x) {
        if (valid_k[e] == 0u) continue;
        params_k[static_cast<size_t>(e) * 4 + 3] = 1.0;
      }
    }
  }

  const double base_scale = w_tot / e_valid;
  double local_raw_hess = 0.0;
  for (int32_t e = tid; e < num_eras; e += blockDim.x) {
    if (valid_k[e] == 0u) continue;
    const double* ep = params_k + static_cast<size_t>(e) * 4;
    const double inv_sstd = ep[1];
    const double r_curv = (ep[2] < EraObjective::kCurvatureFloor) ? EraObjective::kCurvatureFloor : ep[2];
    local_raw_hess += ep[3] * base_scale * r_curv * inv_sstd * inv_sstd;
  }
  const double raw_hess_mass = BlockReduceSum(local_raw_hess, s_buf);
  const double global_norm = (raw_hess_mass > 0.0) ? (w_tot / raw_hess_mass) : 1.0;
  for (int32_t e = tid; e < num_eras; e += blockDim.x) {
    if (valid_k[e] == 0u) continue;
    params_k[static_cast<size_t>(e) * 4 + 3] *= (base_scale / wsum_k[e]) * global_norm;
  }
}

// Pass 3: write per-row correlation/Sharpe gradient and orthogonal-curvature Hessian across all targets.
template <bool USE_WEIGHT, bool USE_REF = true>
__global__ void EraWriteGradHessKernel(
    const data_size_t num_data,
    const int32_t num_eras,
    const int k_offset,
    const size_t weight_stride,
    const data_size_t* __restrict__ eras,
    const uint8_t* __restrict__ era_valid,
    const data_size_t* __restrict__ era_ref_row,
    const double* __restrict__ era_params,
    const double* __restrict__ scores,
    const double* __restrict__ y_hat,
    const label_t* __restrict__ weights,
    score_t* __restrict__ gradients,
    score_t* __restrict__ hessians) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * CUDAEraObjective::kGradBlockSize +
                        static_cast<data_size_t>(threadIdx.x);
  if (i >= num_data) return;
  const int k = k_offset + static_cast<int>(blockIdx.y);
  const size_t row_base = static_cast<size_t>(k) * static_cast<size_t>(num_data);
  const size_t out_idx = row_base + static_cast<size_t>(i);
  const int32_t e = __ldg(eras + i);
  const size_t ke = static_cast<size_t>(k) * static_cast<size_t>(num_eras) + static_cast<size_t>(e);
  if (era_valid[ke] == 0u) {
    gradients[out_idx] = 0.0f;
    hessians[out_idx] = 0.0f;
    return;
  }
  const label_t* weights_k = USE_WEIGHT ? (weights + static_cast<size_t>(k) * weight_stride) : nullptr;
  const double w = USE_WEIGHT ? static_cast<double>(__ldg(weights_k + i)) : 1.0;
  if (!(w > 0.0)) {
    gradients[out_idx] = 0.0f;
    hessians[out_idx] = 0.0f;
    return;
  }
  const double* ep = era_params + ke * 4;
  const double dsm = ep[0];
  const double inv_sstd = ep[1];
  const double r_e = ep[2];
  const double coeff = ep[3];
  const double* scores_k = scores + row_base;
  const double s_ref = USE_REF ? scores_k[__ldg(era_ref_row + ke)] : 0.0;
  const double s_norm = ((scores_k[i] - s_ref) - dsm) * inv_sstd;
  const double r_curv = fmax(r_e, EraObjective::kCurvatureFloor);
  const double g = -(coeff * inv_sstd) * w * (y_hat[out_idx] - r_e * s_norm);
  const double h = (coeff * inv_sstd) * (inv_sstd * r_curv) * w;
  gradients[out_idx] = static_cast<score_t>(g);
  hessians[out_idx] = static_cast<score_t>(h);
}

}  // namespace

void CUDAEraObjective::LaunchGetGradientsKernel(const double* scores,
                                                score_t* gradients,
                                                score_t* hessians) const {
  const int K = num_target_;
  const label_t* weights_ptr = use_per_target_weights_ ? cuda_packed_weights_.RawDataReadOnly() : cuda_weights_;
  const size_t weight_stride = use_per_target_weights_ ? static_cast<size_t>(num_data_) : static_cast<size_t>(0);
  const bool has_w = (weights_ptr != nullptr);
  constexpr int kWarpsPerBlock = kCombineBlockSize / kWarpSize;
  const size_t total_era_targets = static_cast<size_t>(K) * static_cast<size_t>(num_eras_);
  const uint32_t combine_blocks =
      static_cast<uint32_t>((total_era_targets + static_cast<size_t>(kWarpsPerBlock) - 1) /
                            static_cast<size_t>(kWarpsPerBlock));

  auto launch_pass1 = [&](const bool use_ref) {
    if (total_stats_blocks_ <= 0) return;
    for (int k0 = 0; k0 < K; k0 += kMaxGridY) {
      const int k_chunk = std::min(kMaxGridY, K - k0);
      const dim3 grid(static_cast<uint32_t>(total_stats_blocks_), static_cast<uint32_t>(k_chunk));
      if (use_ref) {
        if (has_w) {
          EraScoreSumPass1Kernel<true, true><<<grid, kStatsBlockSize>>>(
              num_data_, num_eras_, total_stats_blocks_, k0, weight_stride,
              cuda_era_rows_.RawDataReadOnly(), cuda_block_starts_.RawDataReadOnly(),
              cuda_block_ends_.RawDataReadOnly(), cuda_block_era_.RawDataReadOnly(),
              cuda_era_valid_.RawDataReadOnly(), cuda_era_ref_row_.RawDataReadOnly(),
              scores, weights_ptr, cuda_block_partials_.RawData());
        } else {
          EraScoreSumPass1Kernel<false, true><<<grid, kStatsBlockSize>>>(
              num_data_, num_eras_, total_stats_blocks_, k0, weight_stride,
              cuda_era_rows_.RawDataReadOnly(), cuda_block_starts_.RawDataReadOnly(),
              cuda_block_ends_.RawDataReadOnly(), cuda_block_era_.RawDataReadOnly(),
              cuda_era_valid_.RawDataReadOnly(), cuda_era_ref_row_.RawDataReadOnly(),
              scores, nullptr, cuda_block_partials_.RawData());
        }
      } else {
        if (has_w) {
          EraScoreSumPass1Kernel<true, false><<<grid, kStatsBlockSize>>>(
              num_data_, num_eras_, total_stats_blocks_, k0, weight_stride,
              cuda_era_rows_.RawDataReadOnly(), cuda_block_starts_.RawDataReadOnly(),
              cuda_block_ends_.RawDataReadOnly(), cuda_block_era_.RawDataReadOnly(),
              cuda_era_valid_.RawDataReadOnly(), cuda_era_ref_row_.RawDataReadOnly(),
              scores, weights_ptr, cuda_block_partials_.RawData());
        } else {
          EraScoreSumPass1Kernel<false, false><<<grid, kStatsBlockSize>>>(
              num_data_, num_eras_, total_stats_blocks_, k0, weight_stride,
              cuda_era_rows_.RawDataReadOnly(), cuda_block_starts_.RawDataReadOnly(),
              cuda_block_ends_.RawDataReadOnly(), cuda_block_era_.RawDataReadOnly(),
              cuda_era_valid_.RawDataReadOnly(), cuda_era_ref_row_.RawDataReadOnly(),
              scores, nullptr, cuda_block_partials_.RawData());
        }
      }
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  };

  auto launch_pass2 = [&](const bool use_ref) {
    if (total_stats_blocks_ <= 0) return;
    for (int k0 = 0; k0 < K; k0 += kMaxGridY) {
      const int k_chunk = std::min(kMaxGridY, K - k0);
      const dim3 grid(static_cast<uint32_t>(total_stats_blocks_), static_cast<uint32_t>(k_chunk));
      if (use_ref) {
        if (has_w) {
          EraCenteredStatsPass2Kernel<true, true><<<grid, kStatsBlockSize>>>(
              num_data_, num_eras_, total_stats_blocks_, k0, weight_stride,
              cuda_era_rows_.RawDataReadOnly(), cuda_block_starts_.RawDataReadOnly(),
              cuda_block_ends_.RawDataReadOnly(), cuda_block_era_.RawDataReadOnly(),
              cuda_era_valid_.RawDataReadOnly(), cuda_era_ref_row_.RawDataReadOnly(),
              cuda_era_smean_.RawDataReadOnly(), scores, cuda_y_hat_.RawDataReadOnly(),
              weights_ptr, cuda_block_partials_.RawData());
        } else {
          EraCenteredStatsPass2Kernel<false, true><<<grid, kStatsBlockSize>>>(
              num_data_, num_eras_, total_stats_blocks_, k0, weight_stride,
              cuda_era_rows_.RawDataReadOnly(), cuda_block_starts_.RawDataReadOnly(),
              cuda_block_ends_.RawDataReadOnly(), cuda_block_era_.RawDataReadOnly(),
              cuda_era_valid_.RawDataReadOnly(), cuda_era_ref_row_.RawDataReadOnly(),
              cuda_era_smean_.RawDataReadOnly(), scores, cuda_y_hat_.RawDataReadOnly(),
              nullptr, cuda_block_partials_.RawData());
        }
      } else {
        if (has_w) {
          EraCenteredStatsPass2Kernel<true, false><<<grid, kStatsBlockSize>>>(
              num_data_, num_eras_, total_stats_blocks_, k0, weight_stride,
              cuda_era_rows_.RawDataReadOnly(), cuda_block_starts_.RawDataReadOnly(),
              cuda_block_ends_.RawDataReadOnly(), cuda_block_era_.RawDataReadOnly(),
              cuda_era_valid_.RawDataReadOnly(), cuda_era_ref_row_.RawDataReadOnly(),
              cuda_era_smean_.RawDataReadOnly(), scores, cuda_y_hat_.RawDataReadOnly(),
              weights_ptr, cuda_block_partials_.RawData());
        } else {
          EraCenteredStatsPass2Kernel<false, false><<<grid, kStatsBlockSize>>>(
              num_data_, num_eras_, total_stats_blocks_, k0, weight_stride,
              cuda_era_rows_.RawDataReadOnly(), cuda_block_starts_.RawDataReadOnly(),
              cuda_block_ends_.RawDataReadOnly(), cuda_block_era_.RawDataReadOnly(),
              cuda_era_valid_.RawDataReadOnly(), cuda_era_ref_row_.RawDataReadOnly(),
              cuda_era_smean_.RawDataReadOnly(), scores, cuda_y_hat_.RawDataReadOnly(),
              nullptr, cuda_block_partials_.RawData());
        }
      }
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  };

  auto launch_params = [&]() {
    if (num_eras_ <= 0) return;
    if (mode_ == Mode::kEraSharpe) {
      EraComputeGradParamsKernel<true><<<static_cast<uint32_t>(K), kCombineBlockSize>>>(
          num_eras_, corr_eps_, sharpe_eps_, sharpe_min_weight_,
          cuda_can_train_.RawDataReadOnly(), cuda_num_valid_eras_.RawDataReadOnly(),
          cuda_total_valid_weight_.RawDataReadOnly(), cuda_era_valid_.RawDataReadOnly(),
          cuda_era_wsum_.RawDataReadOnly(), cuda_era_smean_.RawDataReadOnly(),
          cuda_era_vc_.RawDataReadOnly(), cuda_era_params_.RawData());
    } else {
      EraComputeGradParamsKernel<false><<<static_cast<uint32_t>(K), kCombineBlockSize>>>(
          num_eras_, corr_eps_, sharpe_eps_, sharpe_min_weight_,
          cuda_can_train_.RawDataReadOnly(), cuda_num_valid_eras_.RawDataReadOnly(),
          cuda_total_valid_weight_.RawDataReadOnly(), cuda_era_valid_.RawDataReadOnly(),
          cuda_era_wsum_.RawDataReadOnly(), cuda_era_smean_.RawDataReadOnly(),
          cuda_era_vc_.RawDataReadOnly(), cuda_era_params_.RawData());
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  };

  auto launch_pass3 = [&](const bool use_ref) {
    if (num_data_ <= 0) return;
    const uint32_t grad_blocks = CUDABlockCount(num_data_, kGradBlockSize);
    for (int k0 = 0; k0 < K; k0 += kMaxGridY) {
      const int k_chunk = std::min(kMaxGridY, K - k0);
      const dim3 grid(grad_blocks, static_cast<uint32_t>(k_chunk));
      if (use_ref) {
        if (has_w) {
          EraWriteGradHessKernel<true, true><<<grid, kGradBlockSize>>>(
              num_data_, num_eras_, k0, weight_stride, cuda_eras_,
              cuda_era_valid_.RawDataReadOnly(), cuda_era_ref_row_.RawDataReadOnly(),
              cuda_era_params_.RawDataReadOnly(), scores, cuda_y_hat_.RawDataReadOnly(),
              weights_ptr, gradients, hessians);
        } else {
          EraWriteGradHessKernel<false, true><<<grid, kGradBlockSize>>>(
              num_data_, num_eras_, k0, weight_stride, cuda_eras_,
              cuda_era_valid_.RawDataReadOnly(), cuda_era_ref_row_.RawDataReadOnly(),
              cuda_era_params_.RawDataReadOnly(), scores, cuda_y_hat_.RawDataReadOnly(),
              nullptr, gradients, hessians);
        }
      } else {
        if (has_w) {
          EraWriteGradHessKernel<true, false><<<grid, kGradBlockSize>>>(
              num_data_, num_eras_, k0, weight_stride, cuda_eras_,
              cuda_era_valid_.RawDataReadOnly(), cuda_era_ref_row_.RawDataReadOnly(),
              cuda_era_params_.RawDataReadOnly(), scores, cuda_y_hat_.RawDataReadOnly(),
              weights_ptr, gradients, hessians);
        } else {
          EraWriteGradHessKernel<false, false><<<grid, kGradBlockSize>>>(
              num_data_, num_eras_, k0, weight_stride, cuda_eras_,
              cuda_era_valid_.RawDataReadOnly(), cuda_era_ref_row_.RawDataReadOnly(),
              cuda_era_params_.RawDataReadOnly(), scores, cuda_y_hat_.RawDataReadOnly(),
              nullptr, gradients, hessians);
        }
      }
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  };

#ifdef USE_NCCL
  if (use_global_eras_ && nccl_communicator_ != nullptr) {
    // Multi-GPU data-parallel path: unshifted (s_ref = 0) per-era sums combined and all-reduced on GPU.
    launch_pass1(false);
    if (combine_blocks > 0) {
      EraCombineMeanKernel<<<combine_blocks, kCombineBlockSize>>>(
          K, num_eras_, total_stats_blocks_, cuda_era_block_offsets_.RawDataReadOnly(),
          cuda_era_valid_.RawDataReadOnly(), cuda_era_wsum_.RawDataReadOnly(),
          cuda_block_partials_.RawDataReadOnly(), cuda_era_smean_.RawData());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
    }
    NCCLAllReduce<double>(cuda_era_smean_.RawDataReadOnly(), cuda_era_smean_.RawData(),
                          total_era_targets, ncclFloat64, ncclSum, nccl_communicator_, nullptr);

    launch_pass2(false);
    if (combine_blocks > 0) {
      EraCombineVarCovKernel<<<combine_blocks, kCombineBlockSize>>>(
          K, num_eras_, total_stats_blocks_, cuda_era_block_offsets_.RawDataReadOnly(),
          cuda_era_valid_.RawDataReadOnly(), cuda_era_wsum_.RawDataReadOnly(),
          cuda_block_partials_.RawDataReadOnly(), cuda_era_vc_.RawData());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
    }
    NCCLAllReduce<double>(cuda_era_vc_.RawDataReadOnly(), cuda_era_vc_.RawData(),
                          total_era_targets * 2, ncclFloat64, ncclSum, nccl_communicator_, nullptr);

    launch_params();
    launch_pass3(false);
    return;
  }
#endif  // USE_NCCL

  if (num_data_ <= 0 || total_stats_blocks_ <= 0) return;

  // Single-GPU path: all passes and per-era reductions stay on GPU across all targets (zero host syncs).
  launch_pass1(true);
  if (combine_blocks > 0) {
    EraCombineMeanKernel<<<combine_blocks, kCombineBlockSize>>>(
        K, num_eras_, total_stats_blocks_, cuda_era_block_offsets_.RawDataReadOnly(),
        cuda_era_valid_.RawDataReadOnly(), cuda_era_wsum_.RawDataReadOnly(),
        cuda_block_partials_.RawDataReadOnly(), cuda_era_smean_.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }

  launch_pass2(true);
  if (combine_blocks > 0) {
    EraCombineVarCovKernel<<<combine_blocks, kCombineBlockSize>>>(
        K, num_eras_, total_stats_blocks_, cuda_era_block_offsets_.RawDataReadOnly(),
        cuda_era_valid_.RawDataReadOnly(), cuda_era_wsum_.RawDataReadOnly(),
        cuda_block_partials_.RawDataReadOnly(), cuda_era_vc_.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }

  launch_params();
  launch_pass3(true);
}

}  // namespace Falcata

#endif  // USE_CUDA
