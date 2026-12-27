/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_CUDA_CUDA_FAIRGBM_OBJECTIVE_HPP_
#define FALCATA_SRC_OBJECTIVE_CUDA_CUDA_FAIRGBM_OBJECTIVE_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_objective_function.hpp>

#include <string>
#include <vector>

#include "../fairgbm_objective.hpp"

namespace Falcata {

class CUDAFairGBMLoss : public CUDAObjectiveInterface<FairGBMLoss> {
 public:
  static constexpr int kStatsBlockSize = 256;
  static constexpr int kGradBlockSize = 256;

  explicit CUDAFairGBMLoss(const Config& config);

  explicit CUDAFairGBMLoss(const std::vector<std::string>& strs);

  ~CUDAFairGBMLoss() override;

  void Init(const Metadata& metadata, data_size_t num_data) override;

  void InitGlobalGroups(const Metadata& global_metadata,
                        data_size_t global_num_data,
                        const Metadata& local_metadata,
                        data_size_t local_start,
                        data_size_t local_num_data);

  bool NeedConvertOutputCUDA() const override { return true; }

  CUDAOutputTransform GetCUDAOutputTransform(double* param) const override {
    if (param != nullptr) {
      *param = sigmoid_;
    }
    return CUDAOutputTransform::kSigmoid;
  }

 protected:
  void SyncPrimalCoeffsToDevice() const override;

 private:
  void LaunchGetGradientsKernel(const double* scores, score_t* gradients, score_t* hessians) const override;

  const double* LaunchConvertOutputCUDAKernel(const data_size_t num_data,
                                              const double* input,
                                              double* output) const override;

  const data_size_t* cuda_constraint_groups_ = nullptr;
  CUDAVector<data_size_t> cuda_group_rows_;
  CUDAVector<data_size_t> cuda_block_starts_;
  CUDAVector<data_size_t> cuda_block_ends_;
  CUDAVector<int32_t> cuda_group_block_offsets_;
  int32_t total_stats_blocks_ = 0;

  mutable CUDAVector<double> cuda_block_partials_;
  mutable CUDAVector<double> cuda_group_stats_;
  mutable CUDAVector<double> cuda_primal_coeffs_;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_OBJECTIVE_CUDA_CUDA_FAIRGBM_OBJECTIVE_HPP_
