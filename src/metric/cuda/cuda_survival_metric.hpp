/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_METRIC_CUDA_CUDA_SURVIVAL_METRIC_HPP_
#define FALCATA_SRC_METRIC_CUDA_CUDA_SURVIVAL_METRIC_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_metric.hpp>
#include <Falcata/cuda/cuda_utils.hu>

#include <cstdint>
#include <vector>

#include "../survival_metric.hpp"

namespace Falcata {

struct CIndexSegCounts {
  uint32_t c0;
  uint32_t c1;
  uint32_t lg1;
};

/*! \brief GPU-native AFT negative log-likelihood metric (zero per-iteration D2H score transfers). */
class CUDAAFTNLLMetric : public CUDAMetricInterface<AFTNLLMetric> {
 public:
  explicit CUDAAFTNLLMetric(const Config& config) : CUDAMetricInterface<AFTNLLMetric>(config) {}

  ~CUDAAFTNLLMetric() override {}

  void Init(const Metadata& metadata, data_size_t num_data) override;

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override;

 private:
  const label_t* cuda_label_upper_bound_ = nullptr;
  mutable CUDAVector<double> cuda_block_sums_;
  mutable CUDAVector<double> cuda_result_;
  mutable CUDAVector<int> cuda_has_nonfinite_;
};

/*! \brief GPU-native Breslow Cox negative partial log-likelihood metric (zero per-iteration D2H score transfers). */
class CUDACoxNLLMetric : public CUDAMetricInterface<CoxNLLMetric> {
 public:
  explicit CUDACoxNLLMetric(const Config& config) : CUDAMetricInterface<CoxNLLMetric>(config) {}

  ~CUDACoxNLLMetric() override {}

  void Init(const Metadata& metadata, data_size_t num_data) override;

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override;

 private:
  CUDAVector<data_size_t> cuda_sort_order_;
  CUDAVector<data_size_t> cuda_tie_first_;
  CUDAVector<double> cuda_sorted_w_;
  CUDAVector<double> cuda_sorted_event_w_;

  mutable CUDAVector<double> cuda_block_buf_;
  mutable CUDAVector<double> cuda_s_max_;
  mutable CUDAVector<double> cuda_rev_exp_s_;
  mutable CUDAVector<double> cuda_rev_risk_sum_;
  mutable CUDAVector<double> cuda_nll_sum_;
  mutable CUDAVector<int> cuda_has_nonfinite_;
  mutable CUDAVector<uint8_t> cuda_cub_tmp_;
  size_t cub_tmp_bytes_ = 0;
};

/*! \brief GPU-native exact Harrell's C-index in O(N log N) via CUB radix sort + MSB-to-LSB wavelet dominance count. */
class CUDACIndexMetric : public CUDAMetricInterface<CIndexMetric> {
 public:
  explicit CUDACIndexMetric(const Config& config) : CUDAMetricInterface<CIndexMetric>(config) {}

  ~CUDACIndexMetric() override {}

  void Init(const Metadata& metadata, data_size_t num_data) override;

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override;

 private:
  uint64_t CountDominatedGPU(const uint64_t* sorted_meta) const;

  data_size_t active_n_ = 0;
  int num_time_bits_ = 0;
  int64_t total_comparable_ = 0;

  CUDAVector<data_size_t> cuda_asc_rows_;
  CUDAVector<uint64_t> cuda_asc_meta_;
  CUDAVector<data_size_t> cuda_desc_rows_;
  CUDAVector<uint64_t> cuda_desc_meta_;

  mutable CUDAVector<uint64_t> cuda_keys_in_;
  mutable CUDAVector<uint64_t> cuda_keys_out_;
  mutable CUDAVector<uint64_t> cuda_vals_out_;
  mutable CUDAVector<uint64_t> cuda_meta_buf_a_;
  mutable CUDAVector<uint64_t> cuda_meta_buf_b_;
  mutable CUDAVector<uint32_t> cuda_seg_a_;
  mutable CUDAVector<uint32_t> cuda_seg_b_;
  mutable CUDAVector<uint32_t> cuda_seg_zeros_;
  mutable CUDAVector<CIndexSegCounts> cuda_counts_in_;
  mutable CUDAVector<CIndexSegCounts> cuda_counts_out_;
  mutable CUDAVector<uint64_t> cuda_pair_count_;
  mutable CUDAVector<int> cuda_flags_;  // [0]=has_nonfinite, [1]=has_risk_tie
  mutable CUDAVector<uint8_t> cuda_cub_tmp_;
  size_t cub_tmp_bytes_ = 0;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_METRIC_CUDA_CUDA_SURVIVAL_METRIC_HPP_
