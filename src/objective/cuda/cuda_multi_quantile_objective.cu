/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_multi_quantile_objective.hpp"
#include "cuda_label_mask.hpp"
#ifdef USE_NCCL
#include "cuda_nccl_quantile_renew.hpp"
#endif  // USE_NCCL

#include <Falcata/cuda/cuda_algorithms.hpp>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/falcata_plan.h>
#include <Falcata/utils/label_mask.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace Falcata {

namespace {

constexpr int kMQGradBlockSize = 256;
constexpr int kMQRenewThreadsUnweighted = 512;
constexpr int kMQRenewThreadsWeighted = 256;

template <bool USE_WEIGHT, bool WRITE_HESS>
__global__ void GetGradientsKernel_MultiQuantile(const double* __restrict__ score,
                                                 const label_t* __restrict__ labels,
                                                 const label_t* __restrict__ weights,
                                                 const double* __restrict__ alphas,
                                                 const data_size_t num_data,
                                                 const int num_quantiles,
                                                 score_t* __restrict__ gradients,
                                                 score_t* __restrict__ hessians) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<int64_t>(num_data)) {
    return;
  }
  const size_t i = static_cast<size_t>(idx);
  const size_t n = static_cast<size_t>(num_data);
  const double y = static_cast<double>(labels[i]);
  const double w = USE_WEIGHT ? static_cast<double>(weights[i]) : 1.0;
  for (int k = static_cast<int>(blockIdx.y); k < num_quantiles; k += static_cast<int>(gridDim.y)) {
    const size_t pos = static_cast<size_t>(k) * n + i;
    gradients[pos] = PinballGradPointwise(y, score[pos], alphas[k], w);
    if (WRITE_HESS) {
      hessians[pos] = USE_WEIGHT ? static_cast<score_t>(w) : 1.0f;
    }
  }
}

// MASKED leaves out the rows whose label is missing (label_missing bit set).
template <bool USE_WEIGHT, bool MASKED>
__global__ void RenewTreeOutputCUDAKernel_MultiQuantile(
    const double* __restrict__ score_k,
    const label_t* __restrict__ label,
    const label_t* __restrict__ weight,
    const uint32_t* __restrict__ label_missing,
    double* __restrict__ residual_buffer,
    label_t* __restrict__ weight_by_leaf,
    double* __restrict__ weight_prefix_sum_buffer,
    const data_size_t* __restrict__ data_indices_in_leaf,
    const data_size_t* __restrict__ num_data_in_leaf,
    const data_size_t* __restrict__ data_start_in_leaf,
    data_size_t* __restrict__ data_indices_buffer,
    double* __restrict__ leaf_out,
    double* __restrict__ leaf_scalar_out,
    const int leaf_stride,
    const int leaf_offset,
    const double alpha) {
  const int leaf_index = static_cast<int>(blockIdx.x);
  const data_size_t data_start = data_start_in_leaf[leaf_index];
  const data_size_t num_data = num_data_in_leaf[leaf_index];
  if (num_data <= 0) {
    return;
  }
  data_size_t* data_indices_buffer_pointer = data_indices_buffer + data_start;
  const label_t* weight_by_leaf_pointer = USE_WEIGHT ? (weight_by_leaf + data_start) : nullptr;
  double* weight_prefix_sum_buffer_pointer = USE_WEIGHT ? (weight_prefix_sum_buffer + data_start) : nullptr;
  const double* residual_buffer_pointer = residual_buffer + data_start;
  data_size_t active_cnt = num_data;
  if constexpr (!USE_WEIGHT && !MASKED) {
    for (data_size_t inner = data_start + static_cast<data_size_t>(threadIdx.x);
         inner < data_start + num_data;
         inner += static_cast<data_size_t>(blockDim.x)) {
      const data_size_t row = data_indices_in_leaf[inner];
      residual_buffer[inner] = static_cast<double>(label[row]) - score_k[row];
    }
    __syncthreads();
  } else {
    // Deterministically compact the labelled, strictly positive-weight rows so the others cannot
    // pollute percentile interpolation (matching CPU MQPercentile / MQWeightedPercentile).
    constexpr int kThreads = USE_WEIGHT ? kMQRenewThreadsWeighted : kMQRenewThreadsUnweighted;
    static_assert(kThreads <= 1024, "The warp counts are summed by the lanes of one warp.");
    __shared__ data_size_t s_warp_cnt[kThreads / 32];
    __shared__ data_size_t s_chunk_total;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    data_size_t write_base = 0;
    for (data_size_t chunk_start = 0; chunk_start < num_data;
         chunk_start += static_cast<data_size_t>(kThreads)) {
      const data_size_t local_idx = chunk_start + static_cast<data_size_t>(threadIdx.x);
      bool keep = false;
      double resid = 0.0;
      label_t w = static_cast<label_t>(0);
      if (local_idx < num_data) {
        const data_size_t row = data_indices_in_leaf[data_start + local_idx];
        w = USE_WEIGHT ? weight[row] : static_cast<label_t>(1);
        if (w > static_cast<label_t>(0) &&
            !(MASKED && IsLabelMissing(label_missing, static_cast<size_t>(row)))) {
          keep = true;
          resid = static_cast<double>(label[row]) - score_k[row];
        }
      }
      const unsigned int ballot = __ballot_sync(0xffffffffu, keep);
      const data_size_t lane_off = static_cast<data_size_t>(__popc(ballot & ((1u << lane) - 1u)));
      if (lane == 0) {
        s_warp_cnt[warp] = static_cast<data_size_t>(__popc(ballot));
      }
      __syncthreads();
      if (warp == 0) {
        data_size_t val = (lane < (kThreads / 32)) ? s_warp_cnt[lane] : 0;
        #pragma unroll
        for (int off = 1; off < (kThreads / 32); off <<= 1) {
          const data_size_t prev = __shfl_up_sync(0xffffffffu, val, off);
          if (lane >= off) {
            val += prev;
          }
        }
        if (lane < (kThreads / 32)) {
          s_warp_cnt[lane] = val;
        }
        if (lane == (kThreads / 32) - 1) {
          s_chunk_total = val;
        }
      }
      __syncthreads();
      if (keep) {
        const data_size_t warp_off = (warp > 0) ? s_warp_cnt[warp - 1] : 0;
        const data_size_t dst = data_start + write_base + warp_off + lane_off;
        residual_buffer[dst] = resid;
        if (USE_WEIGHT) {
          weight_by_leaf[dst] = w;
        }
      }
      write_base += s_chunk_total;
      __syncthreads();
    }
    active_cnt = write_base;
  }
  double renew_val = 0.0;
  if (active_cnt > 0) {
    renew_val = PercentileDevice<double, data_size_t, label_t, double, USE_WEIGHT, USE_WEIGHT>(
        residual_buffer_pointer, weight_by_leaf_pointer, data_indices_buffer_pointer,
        weight_prefix_sum_buffer_pointer, alpha, active_cnt);
  }
  if (threadIdx.x == 0) {
    leaf_out[static_cast<size_t>(leaf_index) * static_cast<size_t>(leaf_stride) +
             static_cast<size_t>(leaf_offset)] = renew_val;
    if (leaf_scalar_out != nullptr) {
      leaf_scalar_out[leaf_index] = renew_val;
    }
  }
}

}  // namespace

void CUDAMultiQuantileLoss::LaunchGetGradientsKernel(const double* score,
                                                     score_t* gradients,
                                                     score_t* hessians) const {
  const int num_quantiles = static_cast<int>(alphas_.size());
  if (num_data_ <= 0 || num_quantiles <= 0) {
    return;
  }
  const int num_blocks = CUDABlockCount(num_data_, kMQGradBlockSize);
  const dim3 grid(static_cast<unsigned int>(num_blocks),
                  static_cast<unsigned int>(std::min(num_quantiles, 65535)));
  if (cuda_weights_ == nullptr) {
    const bool skip_hess = cuda_label_missing_ == nullptr && SkipConstantHessianWrite(
        hessians, static_cast<size_t>(num_data_) * static_cast<size_t>(num_quantiles));
    if (skip_hess) {
      GetGradientsKernel_MultiQuantile<false, false><<<grid, kMQGradBlockSize>>>(
          score, cuda_labels_, nullptr, cuda_alphas_.RawDataReadOnly(),
          num_data_, num_quantiles, gradients, hessians);
    } else {
      GetGradientsKernel_MultiQuantile<false, true><<<grid, kMQGradBlockSize>>>(
          score, cuda_labels_, nullptr, cuda_alphas_.RawDataReadOnly(),
          num_data_, num_quantiles, gradients, hessians);
    }
  } else {
    GetGradientsKernel_MultiQuantile<true, true><<<grid, kMQGradBlockSize>>>(
        score, cuda_labels_, cuda_weights_, cuda_alphas_.RawDataReadOnly(),
        num_data_, num_quantiles, gradients, hessians);
  }
  for (int k = 0; cuda_label_missing_ != nullptr && k < num_quantiles; ++k) {
    // one label per row, shared by all quantile planes
    const size_t plane = static_cast<size_t>(k) * static_cast<size_t>(num_data_);
    LaunchZeroMissingLabelGradients(cuda_label_missing_, 0, static_cast<size_t>(num_data_),
                                    gradients + plane, hessians + plane, nullptr);
  }
}

void CUDAMultiQuantileLoss::ZeroMissingLabelNoise(score_t* gradients) const {
  for (size_t k = 0; cuda_label_missing_ != nullptr && k < alphas_.size(); ++k) {
    score_t* plane = gradients + k * static_cast<size_t>(num_data_);
    LaunchZeroMissingLabelGradients(cuda_label_missing_, 0, static_cast<size_t>(num_data_), plane, plane, nullptr);
  }
}

void CUDAMultiQuantileLoss::LaunchRenewQuantileChannel(
    int class_id,
    const double* score_k,
    const data_size_t* data_indices_in_leaf,
    const data_size_t* num_data_in_leaf,
    const data_size_t* data_start_in_leaf,
    int num_leaves,
    int leaf_stride,
    int leaf_offset,
    double* leaf_out,
    double* leaf_scalar_out) const {
  if (num_leaves <= 0) {
    return;
  }
  CHECK(class_id >= 0 && class_id < static_cast<int>(alphas_.size()));
  const double alpha = alphas_[static_cast<size_t>(class_id)];
#ifdef USE_NCCL
  if (nccl_communicator_ != nullptr) {
    NCCLRenewTreeOutputQuantileCUDA(
        nccl_communicator_, score_k, cuda_labels_, cuda_weights_,
        /*skip_nonpositive_weights=*/true, /*zero_if_empty=*/true,
        data_indices_in_leaf, num_data_in_leaf, data_start_in_leaf,
        num_leaves, alpha, leaf_out, leaf_stride, leaf_offset, leaf_scalar_out, deterministic_,
        /*preserve_zero_row_leaves=*/false, std::max(0, nccl_gpu_rank_));
    return;
  }
#endif  // USE_NCCL
  const auto launch = [&](auto use_weight, auto masked) {
    constexpr bool kUseWeight = decltype(use_weight)::value;
    constexpr bool kMasked = decltype(masked)::value;
    constexpr int kThreads = kUseWeight ? kMQRenewThreadsWeighted : kMQRenewThreadsUnweighted;
    RenewTreeOutputCUDAKernel_MultiQuantile<kUseWeight, kMasked><<<num_leaves, kThreads>>>(
        score_k, cuda_labels_, cuda_weights_, cuda_label_missing_,
        cuda_residual_buffer_.RawData(),
        kUseWeight ? cuda_weight_by_leaf_buffer_.RawData() : nullptr,
        kUseWeight ? cuda_weights_prefix_sum_.RawData() : nullptr,
        data_indices_in_leaf, num_data_in_leaf, data_start_in_leaf,
        cuda_data_indices_buffer_.RawData(),
        leaf_out, leaf_scalar_out, leaf_stride, leaf_offset, alpha);
  };
  if (cuda_weights_ == nullptr) {
    if (cuda_label_missing_ == nullptr) {
      launch(std::false_type{}, std::false_type{});
    } else {
      launch(std::false_type{}, std::true_type{});
    }
  } else if (cuda_label_missing_ == nullptr) {
    launch(std::true_type{}, std::false_type{});
  } else {
    launch(std::true_type{}, std::true_type{});
  }
}

void CUDAMultiQuantileLoss::LaunchRenewTreeOutputCUDAKernel(
    const double* score,
    const data_size_t* data_indices_in_leaf,
    const data_size_t* num_data_in_leaf,
    const data_size_t* data_start_in_leaf,
    const int num_leaves,
    double* leaf_value) const {
  LaunchRenewQuantileChannel(0, score, data_indices_in_leaf, num_data_in_leaf,
                             data_start_in_leaf, num_leaves, 1, 0, leaf_value, nullptr);
}

void CUDAMultiQuantileLoss::RenewTreeOutputCUDAForClass(
    int class_id,
    const double* score,
    const data_size_t* data_indices_in_leaf,
    const data_size_t* num_data_in_leaf,
    const data_size_t* data_start_in_leaf,
    int num_leaves,
    double* leaf_value) const {
  // Caller passes score already offset to class_id * num_data_ (matching RenewTreeOutput).
  LaunchRenewQuantileChannel(class_id, score, data_indices_in_leaf, num_data_in_leaf,
                             data_start_in_leaf, num_leaves, 1, 0, leaf_value, nullptr);
}

void CUDAMultiQuantileLoss::RenewTreeOutputVectorCUDA(
    const double* score,
    const data_size_t* data_indices_in_leaf,
    const data_size_t* num_data_in_leaf,
    const data_size_t* data_start_in_leaf,
    int num_leaves,
    int leaf_value_dim,
    double* leaf_values_vec,
    double* leaf_value_scalar) const {
  CHECK_EQ(leaf_value_dim, static_cast<int>(alphas_.size()));
  const size_t n = static_cast<size_t>(num_data_);
  for (int k = 0; k < leaf_value_dim; ++k) {
    LaunchRenewQuantileChannel(k, score + static_cast<size_t>(k) * n,
                               data_indices_in_leaf, num_data_in_leaf, data_start_in_leaf,
                               num_leaves, leaf_value_dim, k, leaf_values_vec,
                               (k == 0) ? leaf_value_scalar : nullptr);
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
