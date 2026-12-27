/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_METRIC_CUDA_CUDA_RMSE_WITH_UNCERTAINTY_METRIC_HPP_
#define FALCATA_SRC_METRIC_CUDA_CUDA_RMSE_WITH_UNCERTAINTY_METRIC_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_metric.hpp>
#include <Falcata/cuda/cuda_utils.hu>

#include <vector>

#include "../rmse_with_uncertainty_metric.hpp"

namespace Falcata {

/*! \brief GPU-native Gaussian NLL metric for rmse_with_uncertainty (deterministic 2-stage reduction). */
class CUDARMSEWithUncertaintyMetric : public CUDAMetricInterface<RMSEWithUncertaintyMetric> {
 public:
  explicit CUDARMSEWithUncertaintyMetric(const Config& config)
      : CUDAMetricInterface<RMSEWithUncertaintyMetric>(config) {}

  ~CUDARMSEWithUncertaintyMetric() override {}

  void Init(const Metadata& metadata, data_size_t num_data) override;

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override;

 private:
  mutable CUDAVector<double> cuda_block_sums_;
  mutable CUDAVector<double> cuda_result_;
  mutable CUDAVector<int> cuda_has_nonfinite_;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_METRIC_CUDA_CUDA_RMSE_WITH_UNCERTAINTY_METRIC_HPP_
