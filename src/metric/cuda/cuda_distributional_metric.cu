/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_distributional_metric.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace Falcata {

namespace {

constexpr int kDistMetricBlock = 256;
constexpr int kDistMaxReduceBlocks = 512;

__global__ void DistDeterministicSumKernel(const double* __restrict__ block_vals,
                                           const int num_blocks,
                                           double* __restrict__ out_sum) {
  static_assert(kDistMetricBlock == 256, "Final reduction assumes 8 warps.");
  __shared__ double s_warp[kDistMetricBlock / 32];
  double acc = 0.0;
  for (int i = static_cast<int>(threadIdx.x); i < num_blocks; i += kDistMetricBlock) {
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
    double v = (lane < (kDistMetricBlock / 32)) ? s_warp[lane] : 0.0;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0) {
      *out_sum = v;
    }
  }
}

template <bool USE_WEIGHTS>
__global__ void DistributionalLossBlockKernel(const double* __restrict__ score,
                                              const label_t* __restrict__ labels,
                                              const label_t* __restrict__ weights,
                                              const data_size_t num_data,
                                              const int family_int,
                                              const int scoring_int,
                                              double* __restrict__ block_sums,
                                              int* __restrict__ has_nonfinite) {
  __shared__ double s_warp[kDistMetricBlock / 32];
  double acc = 0.0;
  int loc_nf = 0;
  const DistFamily family = static_cast<DistFamily>(family_int);
  const DistScoringRule scoring = static_cast<DistScoringRule>(scoring_int);
  const int n_params = DistFamilyNumParams(family);
  const size_t n = static_cast<size_t>(num_data);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < static_cast<int64_t>(num_data);
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const size_t i = static_cast<size_t>(idx);
    const double w = USE_WEIGHTS ? static_cast<double>(weights[i]) : 1.0;
    if (w == 0.0) {
      continue;
    }
    double raw[3] = {0.0, 0.0, 0.0};
    for (int c = 0; c < n_params; ++c) {
      raw[c] = score[static_cast<size_t>(c) * n + i];
    }
    const double y = static_cast<double>(labels[i]);
    const double loss = (scoring == DistScoringRule::kCRPS)
                            ? DistCRPSPointwise(family, y, raw)
                            : DistNLLPointwise(family, y, raw);
    if (!isfinite(loss)) {
      loc_nf = 1;
    } else {
      acc += w * loss;
    }
  }
  if (loc_nf) {
    atomicExch(has_nonfinite, 1);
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
    double v = (lane < (kDistMetricBlock / 32)) ? s_warp[lane] : 0.0;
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

void CUDADistributionalMetric::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAMetricInterface<DistributionalMetric>::Init(metadata, num_data);
  if (num_data <= 0) {
    return;
  }
  const int num_blocks = std::min(kDistMaxReduceBlocks, CUDABlockCount(num_data, kDistMetricBlock));
  cuda_block_sums_.Resize(static_cast<size_t>(num_blocks));
  cuda_result_.Resize(1);
  cuda_has_nonfinite_.Resize(1);
}

std::vector<double> CUDADistributionalMetric::Eval(const double* score, const ObjectiveFunction*) const {
  if (num_data_ <= 0 || sum_weights_ <= 0.0) {
    return std::vector<double>(1, std::numeric_limits<double>::quiet_NaN());
  }
  const int num_blocks = std::min(kDistMaxReduceBlocks, CUDABlockCount(num_data_, kDistMetricBlock));
  const int fam = static_cast<int>(family_);
  const int sc = static_cast<int>(scoring_rule_);
  SetCUDAMemory<int>(cuda_has_nonfinite_.RawData(), 0, 1, __FILE__, __LINE__);
  if (cuda_weights_ == nullptr) {
    DistributionalLossBlockKernel<false><<<num_blocks, kDistMetricBlock>>>(
        score, cuda_labels_, nullptr, num_data_, fam, sc, cuda_block_sums_.RawData(), cuda_has_nonfinite_.RawData());
  } else {
    DistributionalLossBlockKernel<true><<<num_blocks, kDistMetricBlock>>>(
        score, cuda_labels_, cuda_weights_, num_data_, fam, sc,
        cuda_block_sums_.RawData(), cuda_has_nonfinite_.RawData());
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  DistDeterministicSumKernel<<<1, kDistMetricBlock>>>(
      cuda_block_sums_.RawDataReadOnly(), num_blocks, cuda_result_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  int host_nf = 0;
  double host_sum = 0.0;
  CopyFromCUDADeviceToHost<int>(&host_nf, cuda_has_nonfinite_.RawDataReadOnly(), 1, __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<double>(&host_sum, cuda_result_.RawDataReadOnly(), 1, __FILE__, __LINE__);
  if (host_nf != 0 || !std::isfinite(host_sum)) {
    return std::vector<double>(1, std::numeric_limits<double>::quiet_NaN());
  }
  return std::vector<double>(1, host_sum / sum_weights_);
}

}  // namespace Falcata

#endif  // USE_CUDA
