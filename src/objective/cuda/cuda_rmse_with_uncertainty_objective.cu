/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_rmse_with_uncertainty_objective.hpp"

#include <Falcata/cuda/cuda_utils.hu>

#include <algorithm>
#include <cstdint>

namespace Falcata {

namespace {

constexpr int kUncertaintyGradBlockSize = 256;

template <bool USE_WEIGHTS>
__global__ void GetGradientsKernel_RMSEWithUncertainty(const double* __restrict__ score,
                                                       const label_t* __restrict__ labels,
                                                       const label_t* __restrict__ weights,
                                                       const data_size_t num_data,
                                                       score_t* __restrict__ gradients,
                                                       score_t* __restrict__ hessians) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<int64_t>(num_data)) {
    return;
  }
  const size_t i = static_cast<size_t>(idx);
  const size_t n = static_cast<size_t>(num_data);
  const double w = USE_WEIGHTS ? static_cast<double>(weights[i]) : 1.0;
  GaussianNLLGradHess(static_cast<double>(labels[i]),
                      score[i],
                      score[n + i],
                      w,
                      gradients + i,
                      hessians + i,
                      gradients + n + i,
                      hessians + n + i);
}

}  // namespace

void CUDARMSEWithUncertaintyLoss::LaunchGetGradientsKernel(const double* score,
                                                           score_t* gradients,
                                                           score_t* hessians) const {
  if (num_data_ <= 0) {
    return;
  }
  const int num_blocks = CUDABlockCount(num_data_, kUncertaintyGradBlockSize);
  if (cuda_weights_ == nullptr) {
    GetGradientsKernel_RMSEWithUncertainty<false><<<num_blocks, kUncertaintyGradBlockSize>>>(
        score, cuda_labels_, nullptr, num_data_, gradients, hessians);
  } else {
    GetGradientsKernel_RMSEWithUncertainty<true><<<num_blocks, kUncertaintyGradBlockSize>>>(
        score, cuda_labels_, cuda_weights_, num_data_, gradients, hessians);
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
