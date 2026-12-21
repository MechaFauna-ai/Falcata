/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_rmse_with_uncertainty_objective.hpp"

#include <string>
#include <vector>

namespace Falcata {

CUDARMSEWithUncertaintyLoss::CUDARMSEWithUncertaintyLoss(const Config& config)
    : CUDAObjectiveInterface<RMSEWithUncertaintyLoss>(config) {}

CUDARMSEWithUncertaintyLoss::CUDARMSEWithUncertaintyLoss(const std::vector<std::string>& strs)
    : CUDAObjectiveInterface<RMSEWithUncertaintyLoss>(strs) {}

CUDARMSEWithUncertaintyLoss::~CUDARMSEWithUncertaintyLoss() {}

}  // namespace Falcata

#endif  // USE_CUDA
