/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_distributional_objective.hpp"

#include <string>
#include <vector>

namespace Falcata {

CUDADistributionalLoss::CUDADistributionalLoss(const Config& config)
    : CUDAObjectiveInterface<DistributionalLoss>(config) {}

CUDADistributionalLoss::CUDADistributionalLoss(const std::vector<std::string>& strs)
    : CUDAObjectiveInterface<DistributionalLoss>(strs) {}

}  // namespace Falcata

#endif  // USE_CUDA
