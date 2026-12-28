/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_multi_quantile_objective.hpp"

#include <string>
#include <vector>

namespace Falcata {

CUDAMultiQuantileLoss::CUDAMultiQuantileLoss(const Config& config)
    : CUDAObjectiveInterface<MultiQuantileLoss>(config),
      num_gpu_(config.num_gpu),
      deterministic_(config.deterministic) {
}

CUDAMultiQuantileLoss::CUDAMultiQuantileLoss(const std::vector<std::string>& strs)
    : CUDAObjectiveInterface<MultiQuantileLoss>(strs) {}

CUDAMultiQuantileLoss::~CUDAMultiQuantileLoss() {}

void CUDAMultiQuantileLoss::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAObjectiveInterface<MultiQuantileLoss>::Init(metadata, num_data);
  CheckMissingLabelsUseOneGPU(missing_, 1, num_data, num_gpu_, "multi_quantile",
                              "Every quantile shares the row's label, so drop the rows without one instead.");
  cuda_alphas_.InitFromHostVector(alphas_);
  if (num_data > 0) {
    cuda_data_indices_buffer_.Resize(static_cast<size_t>(num_data));
    cuda_residual_buffer_.Resize(static_cast<size_t>(num_data));
    if (cuda_weights_ != nullptr) {
      cuda_weights_prefix_sum_.Resize(static_cast<size_t>(num_data));
      cuda_weight_by_leaf_buffer_.Resize(static_cast<size_t>(num_data));
    }
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
