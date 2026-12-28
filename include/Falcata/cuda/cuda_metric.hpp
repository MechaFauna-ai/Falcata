/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#ifndef FALCATA_INCLUDE_FALCATA_CUDA_CUDA_METRIC_HPP_
#define FALCATA_INCLUDE_FALCATA_CUDA_CUDA_METRIC_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/metric.h>

namespace Falcata {

template <typename HOST_METRIC>
class CUDAMetricInterface: public HOST_METRIC {
 public:
  explicit CUDAMetricInterface(const Config& config): HOST_METRIC(config) {
    cuda_labels_ = nullptr;
    cuda_weights_ = nullptr;
    const int gpu_device_id = config.gpu_device_id >= 0 ? config.gpu_device_id : 0;
    SetCUDADevice(gpu_device_id, __FILE__, __LINE__);
  }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    HOST_METRIC::Init(metadata, num_data);
    if (metadata.cuda_metadata() == nullptr) {
      Log::Fatal(
          "CUDA metric requires a Dataset constructed with device_type=\"cuda\". "
          "Pass device=\"cuda\" in the Dataset's params (e.g. flc.Dataset(X, y, params={\"device\": \"cuda\"})).");
    }
    cuda_labels_ = metadata.cuda_metadata()->cuda_label();
    cuda_weights_ = metadata.cuda_metadata()->cuda_weights();
    cuda_label_missing_ = metadata.cuda_metadata()->cuda_label_missing();
  }

  bool IsCUDAMetric() const { return true; }

 protected:
  const label_t* cuda_labels_;
  const label_t* cuda_weights_;
  /*! \brief Device bitmask of missing (NaN) labels, or nullptr; only the multi-target metrics read it */
  const uint32_t* cuda_label_missing_ = nullptr;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_INCLUDE_FALCATA_CUDA_CUDA_METRIC_HPP_
