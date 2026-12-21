/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_METRIC_CUDA_CUDA_MULTI_QUANTILE_METRIC_HPP_
#define FALCATA_SRC_METRIC_CUDA_CUDA_MULTI_QUANTILE_METRIC_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_metric.hpp>
#include <Falcata/cuda/cuda_utils.hu>

#include <vector>

#include "../multi_quantile_metric.hpp"

namespace Falcata {

/*! \brief GPU-native multi-quantile pinball loss metric (deterministic 2-stage block reduction). */
class CUDAMultiQuantileMetric : public CUDAMetricInterface<MultiQuantileMetric> {
 public:
  explicit CUDAMultiQuantileMetric(const Config& config)
      : CUDAMetricInterface<MultiQuantileMetric>(config) {}

  ~CUDAMultiQuantileMetric() override {}

  void Init(const Metadata& metadata, data_size_t num_data) override;

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override;

 private:
  CUDAVector<double> cuda_alphas_;
  mutable CUDAVector<double> cuda_block_sums_;
  mutable CUDAVector<double> cuda_result_;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_METRIC_CUDA_CUDA_MULTI_QUANTILE_METRIC_HPP_
