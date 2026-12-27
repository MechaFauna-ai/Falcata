/*!
 * Copyright (c) 2022-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2022-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#ifndef FALCATA_SRC_METRIC_CUDA_CUDA_BINARY_METRIC_HPP_
#define FALCATA_SRC_METRIC_CUDA_CUDA_BINARY_METRIC_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_metric.hpp>
#include <Falcata/cuda/cuda_utils.hu>

#include <vector>

#include "cuda_regression_metric.hpp"
#include "../binary_metric.hpp"

namespace Falcata {

template <typename HOST_METRIC, typename CUDA_METRIC>
class CUDABinaryMetricInterface: public CUDAPointwiseMetricInterface<HOST_METRIC, CUDA_METRIC> {
 public:
  explicit CUDABinaryMetricInterface(const Config& config): CUDAPointwiseMetricInterface<HOST_METRIC, CUDA_METRIC>(config) {}

  virtual ~CUDABinaryMetricInterface() {}

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override;
};

class CUDABinaryLoglossMetric: public CUDABinaryMetricInterface<BinaryLoglossMetric, CUDABinaryLoglossMetric> {
 public:
  explicit CUDABinaryLoglossMetric(const Config& config);

  virtual ~CUDABinaryLoglossMetric() {}

  __device__ static double MetricOnPointCUDA(label_t label, double score, const double /*param*/) {
    // score should have been converted to probability
    if (label <= 0) {
      if (1.0f - score > kEpsilon) {
        return -log(1.0f - score);
      }
    } else {
      if (score > kEpsilon) {
        return -log(score);
      }
    }
    return -log(kEpsilon);
  }
};

class CUDABinaryFocalMetric: public CUDABinaryMetricInterface<BinaryFocalMetric, CUDABinaryFocalMetric> {
 public:
  explicit CUDABinaryFocalMetric(const Config& config);

  virtual ~CUDABinaryFocalMetric() {}

  static constexpr bool kUseParam2 = true;

  double GetParamFromConfig() const override { return focal_gamma_; }

  double GetParam2FromConfig() const override { return focal_alpha_; }

  __device__ static double MetricOnPointCUDA(label_t label, double score, const double gamma, const double alpha) {
    const double pt = (label > 0) ? score : (1.0 - score);
    const double qt = 1.0 - pt;
    const double pt_safe = (pt > kEpsilon) ? pt : kEpsilon;
    const double mod = (gamma == 0.0) ? 1.0 : (gamma == 1.0 ? qt : (gamma == 2.0 ? qt * qt : pow(qt, gamma)));
    const double alpha_w = (alpha >= 0.0) ? ((label > 0) ? alpha : (1.0 - alpha)) : 1.0;
    return -alpha_w * mod * log(pt_safe);
  }
};

class CUDABinaryErrorMetric: public CUDABinaryMetricInterface<BinaryErrorMetric, CUDABinaryErrorMetric> {
 public:
  explicit CUDABinaryErrorMetric(const Config& config);

  virtual ~CUDABinaryErrorMetric() {}

  __device__ inline static double MetricOnPointCUDA(label_t label, double score, const double /*param*/) {
    if (score <= 0.5f) {
      return label > 0;
    } else {
      return label <= 0;
    }
  }
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_METRIC_CUDA_CUDA_BINARY_METRIC_HPP_
