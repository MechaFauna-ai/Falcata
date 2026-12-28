/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_METRIC_CUDA_CUDA_ERA_METRIC_HPP_
#define FALCATA_SRC_METRIC_CUDA_CUDA_ERA_METRIC_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_metric.hpp>

#include <cstdint>
#include <memory>
#include <vector>

#include "../era_metric.hpp"

namespace Falcata {

class CUDAEraMetricBase : public CUDAMetricInterface<EraMetricBase> {
 public:
  static constexpr int kStatsBlockSize = 256;

  explicit CUDAEraMetricBase(const Config& config, Kind kind, const char* name);

  ~CUDAEraMetricBase() override;

  void InitTarget(const Metadata& metadata, data_size_t num_data, int target, bool allow_missing,
                  const EraMetricBase* first) override;

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override;

 protected:
  std::unique_ptr<EraMetricBase> NewTarget() const override;

 private:
  int gpu_device_id_ = -1;
  CUDAVector<label_t> cuda_masked_weights_;
  std::shared_ptr<CUDAVector<data_size_t>> cuda_era_rows_;  // shared by the targets
  CUDAVector<data_size_t> cuda_block_starts_;
  CUDAVector<data_size_t> cuda_block_ends_;
  CUDAVector<int32_t> cuda_block_era_;
  CUDAVector<data_size_t> cuda_era_ref_row_;
  CUDAVector<double> cuda_y_hat_;
  std::vector<int32_t> era_block_offsets_;
  int32_t total_stats_blocks_ = 0;

  mutable CUDAVector<double> cuda_converted_scores_;
  mutable CUDAVector<double> cuda_block_partials_;
  mutable CUDAVector<double> cuda_era_smean_;
};

class CUDAEraCorrMetric : public CUDAEraMetricBase {
 public:
  explicit CUDAEraCorrMetric(const Config& config)
      : CUDAEraMetricBase(config, Kind::kEraCorr, "era_corr") {}
};

class CUDAEraSharpeMetric : public CUDAEraMetricBase {
 public:
  explicit CUDAEraSharpeMetric(const Config& config)
      : CUDAEraMetricBase(config, Kind::kEraSharpe, "era_sharpe") {}
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_METRIC_CUDA_CUDA_ERA_METRIC_HPP_
