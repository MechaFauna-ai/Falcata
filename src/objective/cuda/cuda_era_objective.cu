/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include "cuda_era_objective.hpp"

#include <Falcata/cuda/cuda_utils.hu>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace Falcata {

namespace {

// Pass 1: deterministic per-block shifted weighted sum of scores (no FP64 atomics,
// shift by era_ref_row[e] prevents catastrophic cancellation on constant offset scores).
template <bool USE_WEIGHT, bool USE_REF = true>
__global__ void EraScoreSumPass1Kernel(
    const data_size_t* __restrict__ era_rows,
    const data_size_t* __restrict__ block_starts,
    const data_size_t* __restrict__ block_ends,
    const int32_t* __restrict__ block_era,
    const data_size_t* __restrict__ era_ref_row,
    const double* __restrict__ scores,
    const label_t* __restrict__ weights,
    double* __restrict__ block_partials) {
  __shared__ double s_sum[CUDAEraObjective::kStatsBlockSize];
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t beg = static_cast<int64_t>(block_starts[blockIdx.x]);
  const int64_t end = static_cast<int64_t>(block_ends[blockIdx.x]);
  const double s_ref = USE_REF ? scores[__ldg(era_ref_row + block_era[blockIdx.x])] : 0.0;
  double acc = 0.0;
  for (int64_t p = beg + tid; p < end; p += CUDAEraObjective::kStatsBlockSize) {
    const data_size_t row = __ldg(era_rows + p);
    const double w = USE_WEIGHT ? static_cast<double>(__ldg(weights + row)) : 1.0;
    acc += w * (scores[row] - s_ref);
  }
  s_sum[tid] = acc;
  __syncthreads();
  for (int off = CUDAEraObjective::kStatsBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) s_sum[tid] += s_sum[tid + off];
    __syncthreads();
  }
  if (tid == 0) {
    block_partials[blockIdx.x] = s_sum[0];
  }
}

// Pass 2: deterministic per-block shifted centered variance & covariance with y_hat (no FP64 atomics).
template <bool USE_WEIGHT, bool USE_REF = true>
__global__ void EraCenteredStatsPass2Kernel(
    const data_size_t* __restrict__ era_rows,
    const data_size_t* __restrict__ block_starts,
    const data_size_t* __restrict__ block_ends,
    const int32_t* __restrict__ block_era,
    const data_size_t* __restrict__ era_ref_row,
    const double* __restrict__ era_sdelta_mean,
    const double* __restrict__ scores,
    const double* __restrict__ y_hat,
    const label_t* __restrict__ weights,
    double* __restrict__ block_partials) {
  __shared__ double s_ds2[CUDAEraObjective::kStatsBlockSize];
  __shared__ double s_dsy[CUDAEraObjective::kStatsBlockSize];
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t beg = static_cast<int64_t>(block_starts[blockIdx.x]);
  const int64_t end = static_cast<int64_t>(block_ends[blockIdx.x]);
  const int32_t e = block_era[blockIdx.x];
  const double s_ref = USE_REF ? scores[__ldg(era_ref_row + e)] : 0.0;
  const double dsm = era_sdelta_mean[e];
  double acc_ds2 = 0.0;
  double acc_dsy = 0.0;
  for (int64_t p = beg + tid; p < end; p += CUDAEraObjective::kStatsBlockSize) {
    const data_size_t row = __ldg(era_rows + p);
    const double w = USE_WEIGHT ? static_cast<double>(__ldg(weights + row)) : 1.0;
    const double ds = (scores[row] - s_ref) - dsm;
    acc_ds2 += w * ds * ds;
    acc_dsy += w * ds * y_hat[row];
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
    block_partials[static_cast<size_t>(blockIdx.x) * 2 + 0] = s_ds2[0];
    block_partials[static_cast<size_t>(blockIdx.x) * 2 + 1] = s_dsy[0];
  }
}

// Pass 3: write per-row correlation/Sharpe gradient and orthogonal-curvature Hessian.
template <bool USE_WEIGHT, bool USE_REF = true>
__global__ void EraWriteGradHessKernel(
    const data_size_t num_data,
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
  const int32_t e = __ldg(eras + i);
  if (era_valid[e] == 0u) {
    gradients[i] = 0.0f;
    hessians[i] = 0.0f;
    return;
  }
  const double w = USE_WEIGHT ? static_cast<double>(__ldg(weights + i)) : 1.0;
  if (!(w > 0.0)) {
    gradients[i] = 0.0f;
    hessians[i] = 0.0f;
    return;
  }
  const double* ep = era_params + static_cast<size_t>(e) * 4;
  const double dsm = ep[0];
  const double inv_sstd = ep[1];
  const double r_e = ep[2];
  const double coeff = ep[3];
  const double s_ref = USE_REF ? scores[__ldg(era_ref_row + e)] : 0.0;
  const double s_norm = ((scores[i] - s_ref) - dsm) * inv_sstd;
  const double r_curv = fmax(r_e, EraObjective::kCurvatureFloor);
  const double g = -(coeff * inv_sstd) * w * (y_hat[i] - r_e * s_norm);
  const double h = (coeff * inv_sstd) * (inv_sstd * r_curv) * w;
  gradients[i] = static_cast<score_t>(g);
  hessians[i] = static_cast<score_t>(h);
}

}  // namespace

void CUDAEraObjective::LaunchGetGradientsKernel(const double* scores,
                                                score_t* gradients,
                                                score_t* hessians) const {
  if (num_target_ > 1) {
    for (int k = 0; k < num_target_; ++k) {
      const size_t offset = static_cast<size_t>(k) * static_cast<size_t>(num_data_);
      static_cast<const CUDAEraObjective*>(targets_[static_cast<size_t>(k)].get())->LaunchGetGradientsKernel(
          scores + offset, gradients + offset, hessians + offset);
    }
    return;
  }
  const bool has_w = (cuda_weights_ != nullptr);
#ifdef USE_NCCL
  if (use_global_eras_ && nccl_communicator_ != nullptr) {
    // Multi-GPU data-parallel path: unshifted (s_ref = 0) per-era sums all-reduced across ranks.
    std::vector<double> era_sdelta_mean(static_cast<size_t>(num_eras_), 0.0);
    if (total_stats_blocks_ > 0) {
      if (has_w) {
        EraScoreSumPass1Kernel<true, false><<<total_stats_blocks_, kStatsBlockSize>>>(
            cuda_era_rows_.RawDataReadOnly(), cuda_block_starts_.RawDataReadOnly(),
            cuda_block_ends_.RawDataReadOnly(), cuda_block_era_.RawDataReadOnly(),
            cuda_era_ref_row_.RawDataReadOnly(), scores, cuda_weights_, cuda_block_partials_.RawData());
      } else {
        EraScoreSumPass1Kernel<false, false><<<total_stats_blocks_, kStatsBlockSize>>>(
            cuda_era_rows_.RawDataReadOnly(), cuda_block_starts_.RawDataReadOnly(),
            cuda_block_ends_.RawDataReadOnly(), cuda_block_era_.RawDataReadOnly(),
            cuda_era_ref_row_.RawDataReadOnly(), scores, nullptr, cuda_block_partials_.RawData());
      }
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      std::vector<double> h_part1(static_cast<size_t>(total_stats_blocks_));
      CopyFromCUDADeviceToHost<double>(h_part1.data(), cuda_block_partials_.RawDataReadOnly(),
                                       h_part1.size(), __FILE__, __LINE__);
      for (int32_t e = 0; e < num_eras_; ++e) {
        if (era_valid_[static_cast<size_t>(e)] == 0u) continue;
        double acc = 0.0;
        for (int32_t b = era_block_offsets_[static_cast<size_t>(e)];
             b < era_block_offsets_[static_cast<size_t>(e) + 1]; ++b) {
          acc += h_part1[static_cast<size_t>(b)];
        }
        era_sdelta_mean[static_cast<size_t>(e)] = acc / era_wsum_[static_cast<size_t>(e)];
      }
    }
    CopyFromHostToCUDADevice<double>(cuda_era_smean_.RawData(), era_sdelta_mean.data(),
                                     era_sdelta_mean.size(), __FILE__, __LINE__);
    NCCLAllReduce<double>(cuda_era_smean_.RawDataReadOnly(), cuda_era_smean_.RawData(),
                          era_sdelta_mean.size(), ncclFloat64, ncclSum, nccl_communicator_, nullptr);
    CopyFromCUDADeviceToHost<double>(era_sdelta_mean.data(), cuda_era_smean_.RawDataReadOnly(),
                                     era_sdelta_mean.size(), __FILE__, __LINE__);

    // Pass 2: centered (ds^2, ds * y_hat) summed per era and all-reduced across ranks.
    std::vector<double> era_vc(static_cast<size_t>(num_eras_) * 2, 0.0);
    if (total_stats_blocks_ > 0) {
      if (has_w) {
        EraCenteredStatsPass2Kernel<true, false><<<total_stats_blocks_, kStatsBlockSize>>>(
            cuda_era_rows_.RawDataReadOnly(), cuda_block_starts_.RawDataReadOnly(),
            cuda_block_ends_.RawDataReadOnly(), cuda_block_era_.RawDataReadOnly(),
            cuda_era_ref_row_.RawDataReadOnly(), cuda_era_smean_.RawDataReadOnly(), scores,
            cuda_y_hat_.RawDataReadOnly(), cuda_weights_, cuda_block_partials_.RawData());
      } else {
        EraCenteredStatsPass2Kernel<false, false><<<total_stats_blocks_, kStatsBlockSize>>>(
            cuda_era_rows_.RawDataReadOnly(), cuda_block_starts_.RawDataReadOnly(),
            cuda_block_ends_.RawDataReadOnly(), cuda_block_era_.RawDataReadOnly(),
            cuda_era_ref_row_.RawDataReadOnly(), cuda_era_smean_.RawDataReadOnly(), scores,
            cuda_y_hat_.RawDataReadOnly(), nullptr, cuda_block_partials_.RawData());
      }
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      std::vector<double> h_part2(static_cast<size_t>(total_stats_blocks_) * 2);
      CopyFromCUDADeviceToHost<double>(h_part2.data(), cuda_block_partials_.RawDataReadOnly(),
                                       h_part2.size(), __FILE__, __LINE__);
      for (int32_t e = 0; e < num_eras_; ++e) {
        if (era_valid_[static_cast<size_t>(e)] == 0u) continue;
        double acc_ds2 = 0.0;
        double acc_dsy = 0.0;
        for (int32_t b = era_block_offsets_[static_cast<size_t>(e)];
             b < era_block_offsets_[static_cast<size_t>(e) + 1]; ++b) {
          acc_ds2 += h_part2[static_cast<size_t>(b) * 2 + 0];
          acc_dsy += h_part2[static_cast<size_t>(b) * 2 + 1];
        }
        const double inv_we = 1.0 / era_wsum_[static_cast<size_t>(e)];
        era_vc[static_cast<size_t>(e) * 2 + 0] = acc_ds2 * inv_we;
        era_vc[static_cast<size_t>(e) * 2 + 1] = acc_dsy * inv_we;
      }
    }
    CopyFromHostToCUDADevice<double>(cuda_era_vc_.RawData(), era_vc.data(),
                                     era_vc.size(), __FILE__, __LINE__);
    NCCLAllReduce<double>(cuda_era_vc_.RawDataReadOnly(), cuda_era_vc_.RawData(),
                          era_vc.size(), ncclFloat64, ncclSum, nccl_communicator_, nullptr);
    CopyFromCUDADeviceToHost<double>(era_vc.data(), cuda_era_vc_.RawDataReadOnly(),
                                     era_vc.size(), __FILE__, __LINE__);
    std::vector<double> era_svar(static_cast<size_t>(num_eras_), 0.0);
    std::vector<double> era_cov(static_cast<size_t>(num_eras_), 0.0);
    for (int32_t e = 0; e < num_eras_; ++e) {
      era_svar[static_cast<size_t>(e)] = std::max<double>(0.0, era_vc[static_cast<size_t>(e) * 2 + 0]);
      era_cov[static_cast<size_t>(e)] = era_vc[static_cast<size_t>(e) * 2 + 1];
    }

    ComputeEraGradParams(era_sdelta_mean, era_svar, era_cov, &era_params_);
    CopyFromHostToCUDADevice<double>(cuda_era_params_.RawData(), era_params_.data(),
                                     era_params_.size(), __FILE__, __LINE__);
    if (num_data_ > 0) {
      const uint32_t grad_blocks = CUDABlockCount(num_data_, kGradBlockSize);
      if (has_w) {
        EraWriteGradHessKernel<true, false><<<grad_blocks, kGradBlockSize>>>(
            num_data_, cuda_eras_, cuda_era_valid_.RawDataReadOnly(),
            cuda_era_ref_row_.RawDataReadOnly(), cuda_era_params_.RawDataReadOnly(), scores,
            cuda_y_hat_.RawDataReadOnly(), cuda_weights_, gradients, hessians);
      } else {
        EraWriteGradHessKernel<false, false><<<grad_blocks, kGradBlockSize>>>(
            num_data_, cuda_eras_, cuda_era_valid_.RawDataReadOnly(),
            cuda_era_ref_row_.RawDataReadOnly(), cuda_era_params_.RawDataReadOnly(), scores,
            cuda_y_hat_.RawDataReadOnly(), nullptr, gradients, hessians);
      }
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
    }
    return;
  }
#endif  // USE_NCCL
  if (num_data_ <= 0 || total_stats_blocks_ <= 0) return;

  // Pass 1: per-block shifted weighted score sum -> deterministic ordered host reduction -> era_sdelta_mean.
  if (has_w) {
    EraScoreSumPass1Kernel<true><<<total_stats_blocks_, kStatsBlockSize>>>(
        cuda_era_rows_.RawDataReadOnly(), cuda_block_starts_.RawDataReadOnly(),
        cuda_block_ends_.RawDataReadOnly(), cuda_block_era_.RawDataReadOnly(),
        cuda_era_ref_row_.RawDataReadOnly(), scores, cuda_weights_, cuda_block_partials_.RawData());
  } else {
    EraScoreSumPass1Kernel<false><<<total_stats_blocks_, kStatsBlockSize>>>(
        cuda_era_rows_.RawDataReadOnly(), cuda_block_starts_.RawDataReadOnly(),
        cuda_block_ends_.RawDataReadOnly(), cuda_block_era_.RawDataReadOnly(),
        cuda_era_ref_row_.RawDataReadOnly(), scores, nullptr, cuda_block_partials_.RawData());
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  std::vector<double> h_part1(static_cast<size_t>(total_stats_blocks_));
  CopyFromCUDADeviceToHost<double>(h_part1.data(), cuda_block_partials_.RawDataReadOnly(),
                                   h_part1.size(), __FILE__, __LINE__);

  std::vector<double> era_sdelta_mean(static_cast<size_t>(num_eras_), 0.0);
  for (int32_t e = 0; e < num_eras_; ++e) {
    if (era_valid_[static_cast<size_t>(e)] == 0u) continue;
    double acc = 0.0;
    for (int32_t b = era_block_offsets_[static_cast<size_t>(e)];
         b < era_block_offsets_[static_cast<size_t>(e) + 1]; ++b) {
      acc += h_part1[static_cast<size_t>(b)];
    }
    era_sdelta_mean[static_cast<size_t>(e)] = acc / era_wsum_[static_cast<size_t>(e)];
  }
  CopyFromHostToCUDADevice<double>(cuda_era_smean_.RawData(), era_sdelta_mean.data(),
                                   era_sdelta_mean.size(), __FILE__, __LINE__);

  // Pass 2: per-block shifted centered variance & covariance -> deterministic ordered host reduction.
  if (has_w) {
    EraCenteredStatsPass2Kernel<true><<<total_stats_blocks_, kStatsBlockSize>>>(
        cuda_era_rows_.RawDataReadOnly(), cuda_block_starts_.RawDataReadOnly(),
        cuda_block_ends_.RawDataReadOnly(), cuda_block_era_.RawDataReadOnly(),
        cuda_era_ref_row_.RawDataReadOnly(), cuda_era_smean_.RawDataReadOnly(), scores,
        cuda_y_hat_.RawDataReadOnly(), cuda_weights_, cuda_block_partials_.RawData());
  } else {
    EraCenteredStatsPass2Kernel<false><<<total_stats_blocks_, kStatsBlockSize>>>(
        cuda_era_rows_.RawDataReadOnly(), cuda_block_starts_.RawDataReadOnly(),
        cuda_block_ends_.RawDataReadOnly(), cuda_block_era_.RawDataReadOnly(),
        cuda_era_ref_row_.RawDataReadOnly(), cuda_era_smean_.RawDataReadOnly(), scores,
        cuda_y_hat_.RawDataReadOnly(), nullptr, cuda_block_partials_.RawData());
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  std::vector<double> h_part2(static_cast<size_t>(total_stats_blocks_) * 2);
  CopyFromCUDADeviceToHost<double>(h_part2.data(), cuda_block_partials_.RawDataReadOnly(),
                                   h_part2.size(), __FILE__, __LINE__);

  std::vector<double> era_svar(static_cast<size_t>(num_eras_), 0.0);
  std::vector<double> era_cov(static_cast<size_t>(num_eras_), 0.0);
  for (int32_t e = 0; e < num_eras_; ++e) {
    if (era_valid_[static_cast<size_t>(e)] == 0u) continue;
    double acc_ds2 = 0.0;
    double acc_dsy = 0.0;
    for (int32_t b = era_block_offsets_[static_cast<size_t>(e)];
         b < era_block_offsets_[static_cast<size_t>(e) + 1]; ++b) {
      acc_ds2 += h_part2[static_cast<size_t>(b) * 2 + 0];
      acc_dsy += h_part2[static_cast<size_t>(b) * 2 + 1];
    }
    const double inv_we = 1.0 / era_wsum_[static_cast<size_t>(e)];
    era_svar[static_cast<size_t>(e)] = std::max<double>(0.0, acc_ds2 * inv_we);
    era_cov[static_cast<size_t>(e)] = acc_dsy * inv_we;
  }

  ComputeEraGradParams(era_sdelta_mean, era_svar, era_cov, &era_params_);
  CopyFromHostToCUDADevice<double>(cuda_era_params_.RawData(), era_params_.data(),
                                   era_params_.size(), __FILE__, __LINE__);

  // Pass 3: write gradients and Hessians on GPU.
  const uint32_t grad_blocks = CUDABlockCount(num_data_, kGradBlockSize);
  if (has_w) {
    EraWriteGradHessKernel<true><<<grad_blocks, kGradBlockSize>>>(
        num_data_, cuda_eras_, cuda_era_valid_.RawDataReadOnly(),
        cuda_era_ref_row_.RawDataReadOnly(), cuda_era_params_.RawDataReadOnly(), scores,
        cuda_y_hat_.RawDataReadOnly(), cuda_weights_, gradients, hessians);
  } else {
    EraWriteGradHessKernel<false><<<grad_blocks, kGradBlockSize>>>(
        num_data_, cuda_eras_, cuda_era_valid_.RawDataReadOnly(),
        cuda_era_ref_row_.RawDataReadOnly(), cuda_era_params_.RawDataReadOnly(), scores,
        cuda_y_hat_.RawDataReadOnly(), nullptr, gradients, hessians);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

}  // namespace Falcata

#endif  // USE_CUDA
