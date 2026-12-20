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
  CHECK((metadata.label_upper_bound() == nullptr) == (cuda_label_upper_bound_ == nullptr));
}

CUDASurvivalCoxLoss::CUDASurvivalCoxLoss(const Config& config)
    : CUDAObjectiveInterface<SurvivalCoxLoss>(config) {}

CUDASurvivalCoxLoss::CUDASurvivalCoxLoss(const std::vector<std::string>& strs)
    : CUDAObjectiveInterface<SurvivalCoxLoss>(strs) {}

CUDASurvivalCoxLoss::~CUDASurvivalCoxLoss() {}

void CUDASurvivalCoxLoss::Init(const Metadata& metadata, data_size_t num_data) {
  // Initialize Cox sort/tie tables without allocating unused host scratch vectors.
  InitCoxTables(metadata, num_data);
  if (metadata.cuda_metadata() == nullptr) {
    Log::Fatal(
        "CUDA objective requires a Dataset constructed with device_type=\"cuda\". "
        "Pass device=\"cuda\" in the Dataset's params (e.g. flc.Dataset(X, y, params={\"device\": \"cuda\"})).");
  }
  cuda_labels_ = metadata.cuda_metadata()->cuda_label();
  cuda_weights_ = metadata.cuda_metadata()->cuda_weights();
  ClearPrecomputedGradMinMax();
  const_hess_filled_ptr_ = nullptr;
  const_hess_filled_count_ = 0;
  PrepareCUDACoxBuffers();
}

}  // namespace Falcata

#endif  // USE_CUDA
