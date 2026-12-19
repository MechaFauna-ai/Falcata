/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include "cuda_survival_objective.hpp"

#include <string>
#include <vector>

namespace Falcata {

CUDASurvivalAFTLoss::CUDASurvivalAFTLoss(const Config& config)
    : CUDAObjectiveInterface<SurvivalAFTLoss>(config) {}

CUDASurvivalAFTLoss::CUDASurvivalAFTLoss(const std::vector<std::string>& strs)
    : CUDAObjectiveInterface<SurvivalAFTLoss>(strs) {}

CUDASurvivalAFTLoss::~CUDASurvivalAFTLoss() {}

void CUDASurvivalAFTLoss::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAObjectiveInterface<SurvivalAFTLoss>::Init(metadata, num_data);
  cuda_label_upper_bound_ = (metadata.cuda_metadata() != nullptr)
      ? metadata.cuda_metadata()->cuda_label_upper_bound()
      : nullptr;
}

CUDASurvivalCoxLoss::CUDASurvivalCoxLoss(const Config& config)
    : CUDAObjectiveInterface<SurvivalCoxLoss>(config) {}

CUDASurvivalCoxLoss::CUDASurvivalCoxLoss(const std::vector<std::string>& strs)
    : CUDAObjectiveInterface<SurvivalCoxLoss>(strs) {}

CUDASurvivalCoxLoss::~CUDASurvivalCoxLoss() {}

void CUDASurvivalCoxLoss::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAObjectiveInterface<SurvivalCoxLoss>::Init(metadata, num_data);
  PrepareCUDACoxBuffers();
}

}  // namespace Falcata

#endif  // USE_CUDA
