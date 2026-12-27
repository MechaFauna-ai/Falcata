/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_METRIC_CUDA_CUDA_DISTRIBUTIONAL_METRIC_HPP_
#define FALCATA_SRC_METRIC_CUDA_CUDA_DISTRIBUTIONAL_METRIC_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_metric.hpp>
#include <Falcata/cuda/cuda_utils.hu>

#include <vector>

#include "../distributional_metric.hpp"

namespace Falcata {

/*! \brief GPU-native distributional NLL / CRPS metric (deterministic 2-stage reduction). */
class CUDADistributionalMetric : public CUDAMetricInterface<DistributionalMetric> {
 public:
  explicit CUDADistributionalMetric(const Config& config, DistScoringRule rule)
      : CUDAMetricInterface<DistributionalMetric>(config) {
    SetScoringRule(rule);
  }

  ~CUDADistributionalMetric() override {}

  void Init(const Metadata& metadata, data_size_t num_data) override;

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override;

 private:
  mutable CUDAVector<double> cuda_block_sums_;
  mutable CUDAVector<double> cuda_result_;
  mutable CUDAVector<int> cuda_has_nonfinite_;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_METRIC_CUDA_CUDA_DISTRIBUTIONAL_METRIC_HPP_
