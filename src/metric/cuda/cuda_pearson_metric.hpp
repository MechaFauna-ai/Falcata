/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_METRIC_CUDA_CUDA_PEARSON_METRIC_HPP_
#define FALCATA_SRC_METRIC_CUDA_CUDA_PEARSON_METRIC_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_metric.hpp>

#include <vector>

#include "../pearson_metric.hpp"

namespace Falcata {

/*! \brief PearsonMetric with the sums over rows taken on the device. */
class CUDAPearsonMetric : public CUDAMetricInterface<PearsonMetric> {
 public:
  explicit CUDAPearsonMetric(const Config& config);

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override;

 private:
  mutable CUDAVector<double> converted_scores_;
  mutable CUDAVector<PearsonSums> block_sums_;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_METRIC_CUDA_CUDA_PEARSON_METRIC_HPP_
