/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_CUDA_CUDA_DISTRIBUTIONAL_OBJECTIVE_HPP_
#define FALCATA_SRC_OBJECTIVE_CUDA_CUDA_DISTRIBUTIONAL_OBJECTIVE_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_objective_function.hpp>

#include <string>
#include <vector>

#include "../distributional_objective.hpp"

namespace Falcata {

class CUDADistributionalLoss : public CUDAObjectiveInterface<DistributionalLoss> {
 public:
  explicit CUDADistributionalLoss(const Config& config);

  explicit CUDADistributionalLoss(const std::vector<std::string>& strs);

  ~CUDADistributionalLoss() override {}

 protected:
  void LaunchGetGradientsKernel(const double* score, score_t* gradients, score_t* hessians) const override;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_OBJECTIVE_CUDA_CUDA_DISTRIBUTIONAL_OBJECTIVE_HPP_
