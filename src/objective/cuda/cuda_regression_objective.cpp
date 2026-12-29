/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#ifdef USE_CUDA

#include "cuda_regression_objective.hpp"

#include <cmath>
#include <string>
#include <vector>

namespace Falcata {

CUDARegressionL2loss::CUDARegressionL2loss(const Config& config):
CUDARegressionObjectiveInterface<RegressionL2loss>(config) {}

CUDARegressionL2loss::CUDARegressionL2loss(const std::vector<std::string>& strs):
CUDARegressionObjectiveInterface<RegressionL2loss>(strs) {}

CUDARegressionL2loss::~CUDARegressionL2loss() {}

void CUDARegressionL2loss::Init(const Metadata& metadata, data_size_t num_data) {
  CUDARegressionObjectiveInterface<RegressionL2loss>::Init(metadata, num_data);
}

CUDAMultiRegressionL2::CUDAMultiRegressionL2(const Config& config):
CUDAObjectiveInterface<MultiRegressionL2>(config), num_gpu_(config.num_gpu) {}

CUDAMultiRegressionL2::CUDAMultiRegressionL2(const std::vector<std::string>& strs): CUDAObjectiveInterface<MultiRegressionL2>(strs) {}

CUDAMultiRegressionL2::~CUDAMultiRegressionL2() {}

void CUDAMultiRegressionL2::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAObjectiveInterface<MultiRegressionL2>::Init(metadata, num_data);
  CheckMissingLabelsUseOneGPU(missing_, num_target_, num_data, num_gpu_, "multi_regression", "Use num_gpu=1.");
}

CUDARegressionL1loss::CUDARegressionL1loss(const Config& config):
CUDAPercentileRegressionObjective<RegressionL1loss>(config) {}

CUDARegressionL1loss::CUDARegressionL1loss(const std::vector<std::string>& strs):
CUDAPercentileRegressionObjective<RegressionL1loss>(strs) {}

CUDARegressionL1loss::~CUDARegressionL1loss() {}



CUDARegressionHuberLoss::CUDARegressionHuberLoss(const Config& config):
CUDARegressionObjectiveInterface<RegressionHuberLoss>(config) {}

CUDARegressionHuberLoss::CUDARegressionHuberLoss(const std::vector<std::string>& strs):
CUDARegressionObjectiveInterface<RegressionHuberLoss>(strs) {}

CUDARegressionHuberLoss::~CUDARegressionHuberLoss() {}


CUDARegressionFairLoss::CUDARegressionFairLoss(const Config& config):
CUDARegressionObjectiveInterface<RegressionFairLoss>(config) {}

CUDARegressionFairLoss::CUDARegressionFairLoss(const std::vector<std::string>& strs):
CUDARegressionObjectiveInterface<RegressionFairLoss>(strs) {}

CUDARegressionFairLoss::~CUDARegressionFairLoss() {}


CUDARegressionPoissonLoss::CUDARegressionPoissonLoss(const Config& config):
CUDARegressionObjectiveInterface<RegressionPoissonLoss>(config),
exp_max_delta_step_(std::exp(max_delta_step_)) {}

CUDARegressionPoissonLoss::CUDARegressionPoissonLoss(const std::vector<std::string>& strs):
CUDARegressionObjectiveInterface<RegressionPoissonLoss>(strs),
exp_max_delta_step_(std::exp(max_delta_step_)) {}

CUDARegressionPoissonLoss::~CUDARegressionPoissonLoss() {}

void CUDARegressionPoissonLoss::Init(const Metadata& metadata, data_size_t num_data) {
  CUDARegressionObjectiveInterface<RegressionPoissonLoss>::Init(metadata, num_data);
  LaunchCheckLabelKernel();
  LaunchComputeExpMaxDeltaStepKernel();
}

double CUDARegressionPoissonLoss::LaunchCalcInitScoreKernel(const int class_id) const {
  return Common::SafeLog(CUDARegressionObjectiveInterface<RegressionPoissonLoss>::LaunchCalcInitScoreKernel(class_id));
}


CUDARegressionQuantileloss::CUDARegressionQuantileloss(const Config& config):
CUDAPercentileRegressionObjective<RegressionQuantileloss>(config) {}

CUDARegressionQuantileloss::CUDARegressionQuantileloss(const std::vector<std::string>& strs):
CUDAPercentileRegressionObjective<RegressionQuantileloss>(strs) {}

CUDARegressionQuantileloss::~CUDARegressionQuantileloss() {}


CUDARegressionMAPELoss::CUDARegressionMAPELoss(const Config& config):
CUDAPercentileRegressionObjective<RegressionMAPELOSS>(config) {}

CUDARegressionMAPELoss::CUDARegressionMAPELoss(const std::vector<std::string>& strs):
CUDAPercentileRegressionObjective<RegressionMAPELOSS>(strs) {}

CUDARegressionMAPELoss::~CUDARegressionMAPELoss() {}

void CUDARegressionMAPELoss::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAPercentileRegressionObjective<RegressionMAPELOSS>::Init(metadata, num_data);
  cuda_label_weight_.InitFromHostVector(this->label_weight_);
  // MAPE always computes weighted medians using label_weight_, even when dataset weights are null.
  if (this->cuda_weights_ == nullptr) {
    cuda_weights_prefix_sum_.Resize(static_cast<size_t>(num_data));
    cuda_weights_prefix_sum_buffer_.Resize(
        static_cast<size_t>(CUDABlockCount(num_data, GET_GRADIENTS_BLOCK_SIZE_REGRESSION)) + 1);
    cuda_weight_by_leaf_buffer_.Resize(static_cast<size_t>(num_data));
  }
}


CUDARegressionGammaLoss::CUDARegressionGammaLoss(const Config& config):
CUDARegressionObjectiveInterface<RegressionGammaLoss>(config) {}

CUDARegressionGammaLoss::CUDARegressionGammaLoss(const std::vector<std::string>& strs):
CUDARegressionObjectiveInterface<RegressionGammaLoss>(strs) {}

CUDARegressionGammaLoss::~CUDARegressionGammaLoss() {}

double CUDARegressionGammaLoss::LaunchCalcInitScoreKernel(const int class_id) const {
  return Common::SafeLog(CUDARegressionObjectiveInterface<RegressionGammaLoss>::LaunchCalcInitScoreKernel(class_id));
}


CUDARegressionTweedieLoss::CUDARegressionTweedieLoss(const Config& config):
CUDARegressionObjectiveInterface<RegressionTweedieLoss>(config) {}

CUDARegressionTweedieLoss::CUDARegressionTweedieLoss(const std::vector<std::string>& strs):
CUDARegressionObjectiveInterface<RegressionTweedieLoss>(strs) {}

CUDARegressionTweedieLoss::~CUDARegressionTweedieLoss() {}

double CUDARegressionTweedieLoss::LaunchCalcInitScoreKernel(const int class_id) const {
  return Common::SafeLog(CUDARegressionObjectiveInterface<RegressionTweedieLoss>::LaunchCalcInitScoreKernel(class_id));
}


CUDARegressionNegBinLoss::CUDARegressionNegBinLoss(const Config& config):
CUDARegressionObjectiveInterface<RegressionNegBinLoss>(config) {}

CUDARegressionNegBinLoss::CUDARegressionNegBinLoss(const std::vector<std::string>& strs):
CUDARegressionObjectiveInterface<RegressionNegBinLoss>(strs) {}

CUDARegressionNegBinLoss::~CUDARegressionNegBinLoss() {}

void CUDARegressionNegBinLoss::Init(const Metadata& metadata, data_size_t num_data) {
  CUDARegressionObjectiveInterface<RegressionNegBinLoss>::Init(metadata, num_data);
  if (estimate_dispersion_ && num_data > 0) {
    const int num_blocks = CUDABlockCount(num_data, GET_GRADIENTS_BLOCK_SIZE_REGRESSION);
    cuda_mle_block_buf_.Resize(static_cast<size_t>(num_blocks) * 3);
    cuda_mle_out_.Resize(3);
  }
}

void CUDARegressionNegBinLoss::SumOverShards(double* values, int count) const {
  if (nccl_communicator_ == nullptr) {
    RegressionNegBinLoss::SumOverShards(values, count);
    return;
  }
  for (int i = 0; i < count; ++i) {
    values[i] = NCCLAllReduce<double>(values[i], ncclFloat64, ncclSum, nccl_communicator_);
  }
}

double CUDARegressionNegBinLoss::LaunchCalcInitScoreKernel(const int class_id) const {
  return Common::SafeLog(CUDARegressionObjectiveInterface<RegressionNegBinLoss>::LaunchCalcInitScoreKernel(class_id));
}


}  // namespace Falcata

#endif  // USE_CUDA
