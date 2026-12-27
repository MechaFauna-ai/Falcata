/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include "cuda_fairgbm_objective.hpp"

#include <Falcata/cuda/cuda_algorithms.hpp>

#include <cmath>
#include <cstdint>
#include <vector>

namespace Falcata {

namespace {

__device__ __forceinline__ double DeviceStableSigmoid(const double x) {
  if (x >= 0.0) {
    const double emx = exp(-x);
    return 1.0 / (1.0 + emx);
  } else {
    const double ex = exp(x);
    return ex / (1.0 + ex);
  }
}

__device__ __forceinline__ void DeviceStableSigmoidPair(const double x, double* out_p, double* out_q) {
  if (x >= 0.0) {
    const double emx = exp(-x);
    const double inv = 1.0 / (1.0 + emx);
    *out_p = inv;
    *out_q = emx * inv;
  } else {
    const double ex = exp(x);
    const double inv = 1.0 / (1.0 + ex);
    *out_p = ex * inv;
    *out_q = inv;
  }
}

template <bool USE_WEIGHT, bool HARD_DUAL>
__global__ void FairGBMGroupStatsStage1Kernel(const double* __restrict__ scores,
                                              const label_t* __restrict__ labels,
                                              const label_t* __restrict__ weights,
                                              const data_size_t* __restrict__ group_rows,
                                              const data_size_t* __restrict__ block_starts,
                                              const data_size_t* __restrict__ block_ends,
                                              const double sigmoid,
                                              const double threshold,
                                              double* __restrict__ block_partials) {
  __shared__ double s_neg[WARPSIZE];
  __shared__ double s_pos[WARPSIZE];
  __shared__ double s_all[WARPSIZE];
  const uint32_t mask = 0xffffffffu;
  const uint32_t lane = threadIdx.x & (WARPSIZE - 1);
  const uint32_t warp_id = threadIdx.x / WARPSIZE;
  const uint32_t num_warps = blockDim.x / WARPSIZE;

  const int64_t beg = static_cast<int64_t>(block_starts[blockIdx.x]);
  const int64_t end = static_cast<int64_t>(block_ends[blockIdx.x]);
  double neg_hit = 0.0;
  double pos_miss = 0.0;
  double all_hit = 0.0;
  for (int64_t p = beg + static_cast<int64_t>(threadIdx.x); p < end;
       p += static_cast<int64_t>(blockDim.x)) {
    const data_size_t row = group_rows[p];
    const double prob = DeviceStableSigmoid(sigmoid * scores[row]);
    const double r = HARD_DUAL ? (prob >= threshold ? 1.0 : 0.0) : prob;
    const double w = USE_WEIGHT ? static_cast<double>(weights[row]) : 1.0;
    if (labels[row] > 0) {
      pos_miss += w * (1.0 - r);
    } else {
      neg_hit += w * r;
    }
    all_hit += w * r;
  }

  for (uint32_t off = WARPSIZE / 2; off >= 1; off >>= 1) {
    neg_hit += __shfl_down_sync(mask, neg_hit, off);
    pos_miss += __shfl_down_sync(mask, pos_miss, off);
    all_hit += __shfl_down_sync(mask, all_hit, off);
  }
  if (lane == 0) {
    s_neg[warp_id] = neg_hit;
    s_pos[warp_id] = pos_miss;
    s_all[warp_id] = all_hit;
  }
  __syncthreads();
  if (warp_id == 0) {
    neg_hit = (lane < num_warps) ? s_neg[lane] : 0.0;
    pos_miss = (lane < num_warps) ? s_pos[lane] : 0.0;
    all_hit = (lane < num_warps) ? s_all[lane] : 0.0;
    for (uint32_t off = WARPSIZE / 2; off >= 1; off >>= 1) {
      neg_hit += __shfl_down_sync(mask, neg_hit, off);
      pos_miss += __shfl_down_sync(mask, pos_miss, off);
      all_hit += __shfl_down_sync(mask, all_hit, off);
    }
    if (lane == 0) {
      const size_t base = static_cast<size_t>(blockIdx.x) * 3;
      block_partials[base + 0] = neg_hit;
      block_partials[base + 1] = pos_miss;
      block_partials[base + 2] = all_hit;
    }
  }
}

__global__ void FairGBMGroupStatsStage2Kernel(const double* __restrict__ block_partials,
                                              const int32_t* __restrict__ group_block_offsets,
                                              const int32_t num_groups,
                                              double* __restrict__ out_group_stats) {
  const int32_t g = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (g >= num_groups) {
    return;
  }
  const int32_t b_beg = group_block_offsets[g];
  const int32_t b_end = group_block_offsets[g + 1];
  double neg_hit = 0.0;
  double pos_miss = 0.0;
  double all_hit = 0.0;
  for (int32_t b = b_beg; b < b_end; ++b) {
    const size_t base = static_cast<size_t>(b) * 3;
    neg_hit += block_partials[base + 0];
    pos_miss += block_partials[base + 1];
    all_hit += block_partials[base + 2];
  }
  const size_t out_base = static_cast<size_t>(g) * 3;
  out_group_stats[out_base + 0] = neg_hit;
  out_group_stats[out_base + 1] = pos_miss;
  out_group_stats[out_base + 2] = all_hit;
}

template <bool USE_WEIGHT>
__global__ void FairGBMGetGradientsKernel(const double* __restrict__ scores,
                                          const label_t* __restrict__ labels,
                                          const label_t* __restrict__ weights,
                                          const data_size_t* __restrict__ groups,
                                          const double* __restrict__ primal_coeffs,
                                          const data_size_t num_data,
                                          const double sigmoid,
                                          score_t* __restrict__ gradients,
                                          score_t* __restrict__ hessians) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                      static_cast<int64_t>(threadIdx.x);
  if (idx >= static_cast<int64_t>(num_data)) {
    return;
  }
  const data_size_t i = static_cast<data_size_t>(idx);
  double prob = 0.0, q = 0.0;
  DeviceStableSigmoidPair(sigmoid * scores[i], &prob, &q);
  const int is_pos = (labels[i] > 0) ? 1 : 0;
  const size_t base = static_cast<size_t>(groups[i]) * 4 + static_cast<size_t>(is_pos) * 2;
  const double a = primal_coeffs[base];
  const double b = primal_coeffs[base + 1];
  const double w = USE_WEIGHT ? static_cast<double>(weights[i]) : 1.0;
  gradients[i] = static_cast<score_t>(w * sigmoid * (a * prob - b * q));
  hessians[i] = static_cast<score_t>(w * sigmoid * sigmoid * (a + b) * prob * q);
}

__global__ void FairGBMConvertOutputKernel(const data_size_t num_data,
                                           const double sigmoid,
                                           const double* __restrict__ input,
                                           double* __restrict__ output) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                      static_cast<int64_t>(threadIdx.x);
  if (idx < static_cast<int64_t>(num_data)) {
    output[idx] = DeviceStableSigmoid(sigmoid * input[idx]);
  }
}

}  // namespace

void CUDAFairGBMLoss::LaunchGetGradientsKernel(const double* scores,
                                               score_t* gradients,
                                               score_t* hessians) const {
  if (!need_train_) {
    return;
  }
  // 1. Fused primal gradient & Hessian kernel using CURRENT COMMITTED cuda_primal_coeffs_.
  if (num_data_ > 0) {
    const int num_blocks = CUDABlockCount(num_data_, kGradBlockSize);
    if (cuda_weights_ == nullptr) {
      FairGBMGetGradientsKernel<false><<<num_blocks, kGradBlockSize>>>(
          scores, cuda_labels_, nullptr, cuda_constraint_groups_, cuda_primal_coeffs_.RawData(),
          num_data_, sigmoid_, gradients, hessians);
    } else {
      FairGBMGetGradientsKernel<true><<<num_blocks, kGradBlockSize>>>(
          scores, cuda_labels_, cuda_weights_, cuda_constraint_groups_, cuda_primal_coeffs_.RawData(),
          num_data_, sigmoid_, gradients, hessians);
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }

  // 2. Stage dual ascent update lambda^(t+1) from current scores z^(t) (committed by OnCommitIter).
  if (multiplier_lr_ <= 0.0 || (total_stats_blocks_ <= 0 && nccl_communicator_ == nullptr)) {
    has_staged_dual_ = false;
    return;
  }
  std::vector<double> host_group_stats(static_cast<size_t>(num_groups_) * 3, 0.0);
  if (total_stats_blocks_ > 0) {
    if (cuda_weights_ == nullptr) {
      if (use_hard_dual_) {
        FairGBMGroupStatsStage1Kernel<false, true><<<total_stats_blocks_, kStatsBlockSize>>>(
            scores, cuda_labels_, nullptr, cuda_group_rows_.RawData(),
            cuda_block_starts_.RawData(), cuda_block_ends_.RawData(),
            sigmoid_, threshold_, cuda_block_partials_.RawData());
      } else {
        FairGBMGroupStatsStage1Kernel<false, false><<<total_stats_blocks_, kStatsBlockSize>>>(
            scores, cuda_labels_, nullptr, cuda_group_rows_.RawData(),
            cuda_block_starts_.RawData(), cuda_block_ends_.RawData(),
            sigmoid_, threshold_, cuda_block_partials_.RawData());
      }
    } else {
      if (use_hard_dual_) {
        FairGBMGroupStatsStage1Kernel<true, true><<<total_stats_blocks_, kStatsBlockSize>>>(
            scores, cuda_labels_, cuda_weights_, cuda_group_rows_.RawData(),
            cuda_block_starts_.RawData(), cuda_block_ends_.RawData(),
            sigmoid_, threshold_, cuda_block_partials_.RawData());
      } else {
        FairGBMGroupStatsStage1Kernel<true, false><<<total_stats_blocks_, kStatsBlockSize>>>(
            scores, cuda_labels_, cuda_weights_, cuda_group_rows_.RawData(),
            cuda_block_starts_.RawData(), cuda_block_ends_.RawData(),
            sigmoid_, threshold_, cuda_block_partials_.RawData());
      }
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    const int stage2_threads = 128;
    const int stage2_blocks = CUDABlockCount(num_groups_, stage2_threads);
    FairGBMGroupStatsStage2Kernel<<<stage2_blocks, stage2_threads>>>(
        cuda_block_partials_.RawData(), cuda_group_block_offsets_.RawData(),
        num_groups_, cuda_group_stats_.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  } else {
    CUDASUCCESS_OR_FATAL(cudaMemset(cuda_group_stats_.RawData(), 0,
                                    static_cast<size_t>(num_groups_) * 3 * sizeof(double)));
  }
#ifdef USE_NCCL
  if (nccl_communicator_ != nullptr) {
    NCCLAllReduce<double>(cuda_group_stats_.RawDataReadOnly(), cuda_group_stats_.RawData(),
                          static_cast<size_t>(num_groups_) * 3, ncclFloat64, ncclSum,
                          nccl_communicator_, nullptr);
  }
#endif  // USE_NCCL
  CopyFromCUDADeviceToHost<double>(host_group_stats.data(), cuda_group_stats_.RawData(),
                                   host_group_stats.size(), __FILE__, __LINE__);
  StageDualUpdate(host_group_stats);
}

const double* CUDAFairGBMLoss::LaunchConvertOutputCUDAKernel(const data_size_t num_data,
                                                             const double* input,
                                                             double* output) const {
  if (num_data <= 0) {
    return output;
  }
  const int num_blocks = CUDABlockCount(num_data, kGradBlockSize);
  FairGBMConvertOutputKernel<<<num_blocks, kGradBlockSize>>>(num_data, sigmoid_, input, output);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  return output;
}

}  // namespace Falcata

#endif  // USE_CUDA
