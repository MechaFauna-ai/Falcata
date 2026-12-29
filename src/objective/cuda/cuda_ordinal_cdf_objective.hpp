/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_CUDA_CUDA_ORDINAL_CDF_OBJECTIVE_HPP_
#define FALCATA_SRC_OBJECTIVE_CUDA_CUDA_ORDINAL_CDF_OBJECTIVE_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_objective_function.hpp>
#include <Falcata/cuda/cuda_utils.hu>

#include <string>
#include <vector>

#include "../ordinal_cdf_objective.hpp"

namespace Falcata {

/*! \brief objective=ordinal_cdf on the GPU, for scalar and vector-leaf trees */
class CUDAOrdinalCDFLoss : public CUDAObjectiveInterface<OrdinalCDFLoss> {
 public:
  explicit CUDAOrdinalCDFLoss(const Config& config) : CUDAObjectiveInterface<OrdinalCDFLoss>(config) {}

  explicit CUDAOrdinalCDFLoss(const std::vector<std::string>& strs) : CUDAObjectiveInterface<OrdinalCDFLoss>(strs) {}

  ~CUDAOrdinalCDFLoss() override {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    CUDAObjectiveInterface<OrdinalCDFLoss>::Init(metadata, num_data);
  }

 private:
  void InitLabelsAndBinStatistics(const Metadata& metadata, data_size_t num_data) override;

  void LaunchGetGradientsKernel(const double* scores, score_t* gradients, score_t* hessians) const override;

  const double* LaunchConvertOutputCUDAKernel(const data_size_t num_data, const double* input,
                                              double* output) const override;

  CUDAVector<double> cuda_thresholds_;
};

/*!
 * \brief Expected value of each row of row-major device probabilities [num_rows, objective.num_outputs()].
 *        Runs on the device that holds them, on the given stream, and returns when the results are written.
 */
void OrdinalExpectedValueCUDA(const OrdinalCDFLoss& objective, const double* probabilities, int64_t num_rows,
                              double* out, cudaStream_t stream);

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_OBJECTIVE_CUDA_CUDA_ORDINAL_CDF_OBJECTIVE_HPP_
