/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_CUDA_CUDA_RMSE_WITH_UNCERTAINTY_OBJECTIVE_HPP_
#define FALCATA_SRC_OBJECTIVE_CUDA_CUDA_RMSE_WITH_UNCERTAINTY_OBJECTIVE_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_objective_function.hpp>

#include <string>
#include <vector>

#include "../rmse_with_uncertainty_objective.hpp"

namespace Falcata {

/*! \brief GPU-native Gaussian NLL objective (mean + log-std) with natural-gradient Hessians. */
class CUDARMSEWithUncertaintyLoss : public CUDAObjectiveInterface<RMSEWithUncertaintyLoss> {
 public:
  explicit CUDARMSEWithUncertaintyLoss(const Config& config);

  explicit CUDARMSEWithUncertaintyLoss(const std::vector<std::string>& strs);

  ~CUDARMSEWithUncertaintyLoss() override;

 protected:
  void LaunchGetGradientsKernel(const double* score, score_t* gradients, score_t* hessians) const override;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_OBJECTIVE_CUDA_CUDA_RMSE_WITH_UNCERTAINTY_OBJECTIVE_HPP_
