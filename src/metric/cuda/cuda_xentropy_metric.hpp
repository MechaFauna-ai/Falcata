/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#ifndef FALCATA_SRC_METRIC_CUDA_CUDA_XENTROPY_METRIC_HPP_
#define FALCATA_SRC_METRIC_CUDA_CUDA_XENTROPY_METRIC_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_metric.hpp>
#include <Falcata/cuda/cuda_utils.hu>

#include <vector>

#include "../xentropy_metric.hpp"

namespace Falcata {

class CUDACrossEntropyMetric : public CUDAMetricInterface<CrossEntropyMetric> {
 public:
  explicit CUDACrossEntropyMetric(const Config& config)
      : CUDAMetricInterface<CrossEntropyMetric>(config) {}
  ~CUDACrossEntropyMetric() override = default;

  void Init(const Metadata& metadata, data_size_t num_data) override;
  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override;

 private:
  mutable CUDAVector<double> score_convert_buffer_;
  mutable CUDAVector<double> reduce_block_buffer_;
  mutable CUDAVector<double> reduce_final_buffer_;
};

class CUDACrossEntropyLambdaMetric : public CUDAMetricInterface<CrossEntropyLambdaMetric> {
 public:
  explicit CUDACrossEntropyLambdaMetric(const Config& config)
      : CUDAMetricInterface<CrossEntropyLambdaMetric>(config) {}
  ~CUDACrossEntropyLambdaMetric() override = default;

  void Init(const Metadata& metadata, data_size_t num_data) override;
  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override;

 private:
  mutable CUDAVector<double> score_convert_buffer_;
  mutable CUDAVector<double> reduce_block_buffer_;
  mutable CUDAVector<double> reduce_final_buffer_;
};

class CUDAKullbackLeiblerDivergence : public CUDAMetricInterface<KullbackLeiblerDivergence> {
 public:
  explicit CUDAKullbackLeiblerDivergence(const Config& config)
      : CUDAMetricInterface<KullbackLeiblerDivergence>(config) {}
  ~CUDAKullbackLeiblerDivergence() override = default;

  void Init(const Metadata& metadata, data_size_t num_data) override;
  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override;

 private:
  mutable CUDAVector<double> score_convert_buffer_;
  mutable CUDAVector<double> reduce_block_buffer_;
  mutable CUDAVector<double> reduce_final_buffer_;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_METRIC_CUDA_CUDA_XENTROPY_METRIC_HPP_
