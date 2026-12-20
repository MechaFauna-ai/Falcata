/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifndef FALCATA_SRC_OBJECTIVE_CUDA_CUDA_SURVIVAL_OBJECTIVE_HPP_
#define FALCATA_SRC_OBJECTIVE_CUDA_CUDA_SURVIVAL_OBJECTIVE_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_objective_function.hpp>
#include <Falcata/cuda/cuda_utils.hu>

#include <cstdint>
#include <string>
#include <vector>

#include "../survival_objective.hpp"

namespace Falcata {

class CUDASurvivalAFTLoss : public CUDAObjectiveInterface<SurvivalAFTLoss> {
 public:
  explicit CUDASurvivalAFTLoss(const Config& config);

  explicit CUDASurvivalAFTLoss(const std::vector<std::string>& strs);

  ~CUDASurvivalAFTLoss() override;

  void Init(const Metadata& metadata, data_size_t num_data) override;

  bool NeedConvertOutputCUDA() const override { return true; }

  CUDAOutputTransform GetCUDAOutputTransform(double* /*param*/) const override {
    return CUDAOutputTransform::kExp;
  }

  const double* ConvertOutputCUDA(const data_size_t num_data, const double* input, double* output) const override;

 protected:
  void LaunchGetGradientsKernel(const double* scores, score_t* gradients, score_t* hessians) const override;

  const label_t* cuda_label_upper_bound_ = nullptr;
};

class CUDASurvivalCoxLoss : public CUDAObjectiveInterface<SurvivalCoxLoss> {
 public:
  explicit CUDASurvivalCoxLoss(const Config& config);

  explicit CUDASurvivalCoxLoss(const std::vector<std::string>& strs);

  ~CUDASurvivalCoxLoss() override;

  void Init(const Metadata& metadata, data_size_t num_data) override;

  bool NeedConvertOutputCUDA() const override { return true; }

  CUDAOutputTransform GetCUDAOutputTransform(double* /*param*/) const override {
    return CUDAOutputTransform::kExp;
  }

  const double* ConvertOutputCUDA(const data_size_t num_data, const double* input, double* output) const override;

 protected:
  void LaunchGetGradientsKernel(const double* scores, score_t* gradients, score_t* hessians) const override;

  void PrepareCUDACoxBuffers();

  CUDAVector<data_size_t> cuda_sort_order_;
  CUDAVector<data_size_t> cuda_tie_first_;
  CUDAVector<data_size_t> cuda_tie_last_;
  CUDAVector<double> cuda_sorted_w_;
  CUDAVector<double> cuda_sorted_event_w_;

  mutable CUDAVector<double> cuda_s_max_;
  mutable CUDAVector<double> cuda_exp_s_;
  mutable CUDAVector<double> cuda_rev_exp_s_;
  mutable CUDAVector<double> cuda_rev_risk_sum_;
  mutable CUDAVector<double> cuda_c12_in_;   // interleaved [c1, c2] as 2*N doubles (double2)
  mutable CUDAVector<double> cuda_c12_out_;  // interleaved [C1, C2] as 2*N doubles (double2)
  mutable CUDAVector<uint8_t> cuda_scan_tmp_;
  size_t scan_tmp_bytes_ = 0;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_OBJECTIVE_CUDA_CUDA_SURVIVAL_OBJECTIVE_HPP_
