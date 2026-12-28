/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_multi_quantile_metric.hpp"

#include <Falcata/utils/label_mask.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace Falcata {

namespace {

constexpr int kMQMetricBlock = 256;
constexpr int kMQMaxReduceBlocks = 512;

__global__ void MQDeterministicSumKernel(const double* __restrict__ block_vals,
                                         const int num_blocks,
                                         double* __restrict__ out_sum) {
  static_assert(kMQMetricBlock == 256, "Final reduction assumes 8 warps.");
  __shared__ double s_warp[kMQMetricBlock / 32];
  double acc = 0.0;
  for (int i = static_cast<int>(threadIdx.x); i < num_blocks; i += kMQMetricBlock) {
    acc += block_vals[i];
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
    double v = (lane < (kMQMetricBlock / 32)) ? s_warp[lane] : 0.0;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0) {
      *out_sum = v;
    }
  }
}

template <bool USE_WEIGHT>
__global__ void MultiQuantileBlockKernel(const double* __restrict__ score,
                                         const label_t* __restrict__ labels,
                                         const label_t* __restrict__ weights,
                                         const uint32_t* __restrict__ label_missing,
                                         const double* __restrict__ alphas,
                                         const data_size_t num_data,
                                         const int num_quantiles,
                                         double* __restrict__ block_sums) {
  __shared__ double s_warp[kMQMetricBlock / 32];
  double acc = 0.0;
  const size_t n = static_cast<size_t>(num_data);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < static_cast<int64_t>(num_data);
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const size_t i = static_cast<size_t>(idx);
    const double w = USE_WEIGHT ? static_cast<double>(weights[i]) : 1.0;
    if (w == 0.0 || IsLabelMissing(label_missing, i)) {
      continue;
    }
    const double y = static_cast<double>(labels[i]);
    double row_loss = 0.0;
    for (int k = 0; k < num_quantiles; ++k) {
      row_loss += PinballLossPointwise(y, score[static_cast<size_t>(k) * n + i], alphas[k]);
    }
    acc += w * row_loss;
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
    double v = (lane < (kMQMetricBlock / 32)) ? s_warp[lane] : 0.0;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0) {
      block_sums[blockIdx.x] = v;
    }
  }
}

}  // namespace

void CUDAMultiQuantileMetric::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAMetricInterface<MultiQuantileMetric>::Init(metadata, num_data);
  cuda_alphas_.InitFromHostVector(alphas_);
  if (num_data <= 0) {
    return;
  }
  const int num_blocks = std::min(kMQMaxReduceBlocks, CUDABlockCount(num_data, kMQMetricBlock));
  cuda_block_sums_.Resize(static_cast<size_t>(num_blocks));
  cuda_result_.Resize(1);
}

std::vector<double> CUDAMultiQuantileMetric::Eval(const double* score, const ObjectiveFunction*) const {
  if (num_data_ <= 0 || sum_weights_ <= 0.0) {
    return std::vector<double>(1, std::numeric_limits<double>::quiet_NaN());
  }
  const int num_quantiles = static_cast<int>(alphas_.size());
  const int num_blocks = std::min(kMQMaxReduceBlocks, CUDABlockCount(num_data_, kMQMetricBlock));
  if (cuda_weights_ == nullptr) {
    MultiQuantileBlockKernel<false><<<num_blocks, kMQMetricBlock>>>(
        score, cuda_labels_, nullptr, cuda_label_missing_, cuda_alphas_.RawDataReadOnly(),
        num_data_, num_quantiles, cuda_block_sums_.RawData());
  } else {
    MultiQuantileBlockKernel<true><<<num_blocks, kMQMetricBlock>>>(
        score, cuda_labels_, cuda_weights_, cuda_label_missing_, cuda_alphas_.RawDataReadOnly(),
        num_data_, num_quantiles, cuda_block_sums_.RawData());
  }
  MQDeterministicSumKernel<<<1, kMQMetricBlock>>>(
      cuda_block_sums_.RawDataReadOnly(), num_blocks, cuda_result_.RawData());
  double host_sum = 0.0;
  CopyFromCUDADeviceToHost<double>(&host_sum, cuda_result_.RawDataReadOnly(), 1, __FILE__, __LINE__);
  return std::vector<double>(1, host_sum / (sum_weights_ * static_cast<double>(num_quantiles)));
}

}  // namespace Falcata

#endif  // USE_CUDA
