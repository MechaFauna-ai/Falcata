/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_METRIC_CUDA_CUDA_FAIRNESS_METRIC_HPP_
#define FALCATA_SRC_METRIC_CUDA_CUDA_FAIRNESS_METRIC_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_metric.hpp>

#include <vector>

#include "../fairness_metric.hpp"

namespace Falcata {

class CUDAFairnessDisparityMetricBase : public CUDAMetricInterface<FairnessDisparityMetric> {
 public:
  static constexpr int kStatsBlockSize = 256;

  explicit CUDAFairnessDisparityMetricBase(const Config& config, MetricKind kind, const char* name);

  ~CUDAFairnessDisparityMetricBase() override;

  void Init(const Metadata& metadata, data_size_t num_data) override;

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override;

 private:
  CUDAVector<data_size_t> cuda_group_rows_;
  CUDAVector<data_size_t> cuda_block_starts_;
  CUDAVector<data_size_t> cuda_block_ends_;
  CUDAVector<int32_t> cuda_group_block_offsets_;
  int32_t total_stats_blocks_ = 0;

  mutable CUDAVector<double> cuda_converted_scores_;
  mutable CUDAVector<double> cuda_block_partials_;
  mutable CUDAVector<double> cuda_group_stats_;
};

class CUDAFPRDiffMetric : public CUDAFairnessDisparityMetricBase {
 public:
  explicit CUDAFPRDiffMetric(const Config& config)
      : CUDAFairnessDisparityMetricBase(config, MetricKind::kFPRDiff, "fpr_diff") {}
};

class CUDAFNRDiffMetric : public CUDAFairnessDisparityMetricBase {
 public:
  explicit CUDAFNRDiffMetric(const Config& config)
      : CUDAFairnessDisparityMetricBase(config, MetricKind::kFNRDiff, "fnr_diff") {}
};

class CUDAEqualizedOddsDiffMetric : public CUDAFairnessDisparityMetricBase {
 public:
  explicit CUDAEqualizedOddsDiffMetric(const Config& config)
      : CUDAFairnessDisparityMetricBase(config, MetricKind::kEqualizedOddsDiff, "equalized_odds_diff") {}
};

class CUDADemographicParityDiffMetric : public CUDAFairnessDisparityMetricBase {
 public:
  explicit CUDADemographicParityDiffMetric(const Config& config)
      : CUDAFairnessDisparityMetricBase(config, MetricKind::kDemographicParityDiff, "demographic_parity_diff") {}
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_METRIC_CUDA_CUDA_FAIRNESS_METRIC_HPP_
