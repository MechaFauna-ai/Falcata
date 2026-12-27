/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_METRIC_CUDA_CUDA_RANK_METRIC_HPP_
#define FALCATA_SRC_METRIC_CUDA_CUDA_RANK_METRIC_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_metric.hpp>
#include <Falcata/cuda/cuda_utils.hu>

#include <vector>

#include "../map_metric.hpp"
#include "../rank_metric.hpp"

namespace Falcata {

/*! \brief GPU-native NDCG@k metric (100% deterministic parity with NDCGMetric). */
class CUDANDCGMetric : public CUDAMetricInterface<NDCGMetric> {
 public:
  explicit CUDANDCGMetric(const Config& config);
  ~CUDANDCGMetric() override = default;
  void Init(const Metadata& metadata, data_size_t num_data) override;
  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override;

 private:
  CUDAVector<data_size_t> cuda_query_boundaries_;
  CUDAVector<label_t> cuda_query_weights_;
  CUDAVector<data_size_t> cuda_eval_at_;
  CUDAVector<double> cuda_label_gain_;
  CUDAVector<double> cuda_discounts_;
  CUDAVector<double> cuda_inv_max_dcgs_;  // shape [num_queries * num_eval_at]
  CUDAVector<data_size_t> cuda_small_queries_;
  std::vector<data_size_t> large_queries_;
  int num_eval_at_ = 0;
  int max_eval_at_ = 0;
  double inv_sum_query_weights_ = 0.0;

  // Deterministic per-query scratch (reused across Eval calls; zero atomicAdd).
  mutable CUDAVector<double> cuda_per_query_metric_;  // shape [num_queries * num_eval_at]
  mutable CUDAVector<double> cuda_sum_out_;
  mutable CUDAVector<int> cuda_nan_flag_;
  mutable CUDAVector<uint64_t> large_keys_in_;
  mutable CUDAVector<uint64_t> large_keys_out_;
  mutable CUDAVector<uint32_t> large_idx_in_;
  mutable CUDAVector<uint32_t> large_idx_out_;
  mutable CUDAVector<uint8_t> large_cub_temp_;
};

/*! \brief GPU-native MAP@k metric (100% deterministic parity with MapMetric). */
class CUDAMapMetric : public CUDAMetricInterface<MapMetric> {
 public:
  explicit CUDAMapMetric(const Config& config);
  ~CUDAMapMetric() override = default;
  void Init(const Metadata& metadata, data_size_t num_data) override;
  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override;

 private:
  CUDAVector<data_size_t> cuda_query_boundaries_;
  CUDAVector<label_t> cuda_query_weights_;
  CUDAVector<data_size_t> cuda_eval_at_;
  CUDAVector<data_size_t> cuda_query_num_pos_;
  CUDAVector<data_size_t> cuda_small_queries_;
  std::vector<data_size_t> large_queries_;
  int num_eval_at_ = 0;
  double inv_sum_query_weights_ = 0.0;

  mutable CUDAVector<double> cuda_per_query_metric_;  // shape [num_queries * num_eval_at]
  mutable CUDAVector<double> cuda_sum_out_;
  mutable CUDAVector<int> cuda_nan_flag_;
  mutable CUDAVector<uint64_t> large_keys_in_;
  mutable CUDAVector<uint64_t> large_keys_out_;
  mutable CUDAVector<uint32_t> large_idx_in_;
  mutable CUDAVector<uint32_t> large_idx_out_;
  mutable CUDAVector<uint8_t> large_cub_temp_;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_METRIC_CUDA_CUDA_RANK_METRIC_HPP_
