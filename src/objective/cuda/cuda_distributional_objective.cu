/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_distributional_objective.hpp"

#include <Falcata/cuda/cuda_utils.hu>

#include <algorithm>
#include <cstdint>

namespace Falcata {

namespace {

constexpr int kDistGradBlockSize = 256;

template <bool USE_WEIGHTS>
__global__ void GetGradientsKernel_Distributional(const double* __restrict__ score,
                                                  const label_t* __restrict__ labels,
                                                  const label_t* __restrict__ weights,
                                                  const data_size_t num_data,
                                                  const int family_int,
                                                  const int scoring_int,
                                                  const int natural_grad_int,
                                                  score_t* __restrict__ gradients,
                                                  score_t* __restrict__ hessians) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  const DistFamily family = static_cast<DistFamily>(family_int);
  const DistScoringRule scoring = static_cast<DistScoringRule>(scoring_int);
  const bool natural_grad = (natural_grad_int != 0);
  const int n_params = DistFamilyNumParams(family);
  const size_t n = static_cast<size_t>(num_data);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                     static_cast<int64_t>(threadIdx.x);
       idx < static_cast<int64_t>(num_data); idx += stride) {
    const size_t i = static_cast<size_t>(idx);
    double raw[3] = {0.0, 0.0, 0.0};
    for (int c = 0; c < n_params; ++c) {
      raw[c] = score[static_cast<size_t>(c) * n + i];
    }
    score_t g_loc[3] = {0.0f, 0.0f, 0.0f};
    score_t h_loc[3] = {0.0f, 0.0f, 0.0f};
    const double w = USE_WEIGHTS ? static_cast<double>(weights[i]) : 1.0;
    DistGradHess(family, scoring, natural_grad, static_cast<double>(labels[i]), raw, w, g_loc, h_loc);
    for (int c = 0; c < n_params; ++c) {
      gradients[static_cast<size_t>(c) * n + i] = g_loc[c];
      hessians[static_cast<size_t>(c) * n + i] = h_loc[c];
    }
  }
}

}  // namespace

void CUDADistributionalLoss::LaunchGetGradientsKernel(const double* score,
                                                      score_t* gradients,
                                                      score_t* hessians) const {
  if (num_data_ <= 0) {
    return;
  }
  const int num_blocks = std::min(CUDABlockCount(num_data_, kDistGradBlockSize), 65535);
  const int fam = static_cast<int>(family_);
  const int sc = static_cast<int>(scoring_rule_);
  const int ng = natural_grad_ ? 1 : 0;
  if (cuda_weights_ == nullptr) {
    GetGradientsKernel_Distributional<false><<<num_blocks, kDistGradBlockSize>>>(
        score, cuda_labels_, nullptr, num_data_, fam, sc, ng, gradients, hessians);
  } else {
    GetGradientsKernel_Distributional<true><<<num_blocks, kDistGradBlockSize>>>(
        score, cuda_labels_, cuda_weights_, num_data_, fam, sc, ng, gradients, hessians);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

}  // namespace Falcata

#endif  // USE_CUDA
