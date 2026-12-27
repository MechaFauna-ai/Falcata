/*!
 * Copyright (c) 2022-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2022-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#ifndef FALCATA_SRC_METRIC_CUDA_CUDA_POINTWISE_METRIC_HPP_
#define FALCATA_SRC_METRIC_CUDA_CUDA_POINTWISE_METRIC_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_metric.hpp>
#include <Falcata/cuda/cuda_utils.hu>

#include <vector>

#define NUM_DATA_PER_EVAL_THREAD (1024)

namespace Falcata {

template <typename HOST_METRIC, typename CUDA_METRIC>
class CUDAPointwiseMetricInterface: public CUDAMetricInterface<HOST_METRIC> {
 public:
  explicit CUDAPointwiseMetricInterface(const Config& config): CUDAMetricInterface<HOST_METRIC>(config), num_class_(config.num_class) {}

  virtual ~CUDAPointwiseMetricInterface() {}

  void Init(const Metadata& metadata, data_size_t num_data) override;

  static constexpr bool kUseParam2 = false;

 protected:
  void LaunchEvalKernel(const double* score_convert, double* sum_loss, double* sum_weight) const;

  void LaunchEvalKernelFusedSigmoid(const double* raw_score, double sigmoid, double* sum_loss, double* sum_weight) const;

  void LaunchEvalKernelFusedExp(const double* raw_score, double* sum_loss, double* sum_weight) const;

  virtual double GetParamFromConfig() const { return 0.0; }

  virtual double GetParam2FromConfig() const { return -1.0; }

  mutable CUDAVector<double> score_convert_buffer_;
  CUDAVector<double> reduce_block_buffer_;
  CUDAVector<double> reduce_block_buffer_inner_;
  const int num_class_;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_METRIC_CUDA_CUDA_POINTWISE_METRIC_HPP_
