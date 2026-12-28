/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_METRIC_CUDA_CUDA_ORDINAL_CDF_METRIC_HPP_
#define FALCATA_SRC_METRIC_CUDA_CUDA_ORDINAL_CDF_METRIC_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_metric.hpp>
#include <Falcata/cuda/cuda_utils.hu>

#include <vector>

#include "../ordinal_cdf_metric.hpp"

namespace Falcata {

/*! \brief The ordinal_cdf and ordinal_rmse metrics on the GPU; only the final sum is copied to the host */
template <bool IS_RMSE>
class CUDAOrdinalCDFMetric : public CUDAMetricInterface<OrdinalCDFMetric<IS_RMSE>> {
 public:
  explicit CUDAOrdinalCDFMetric(const Config& config) : CUDAMetricInterface<OrdinalCDFMetric<IS_RMSE>>(config) {}

  ~CUDAOrdinalCDFMetric() override {}

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override;

 private:
  mutable CUDAVector<double> cuda_thresholds_;
  mutable std::vector<double> host_coef_;  // what cuda_coef_ holds
  mutable CUDAVector<double> cuda_coef_;
  mutable CUDAVector<double> cuda_probabilities_;
  mutable CUDAVector<double> cuda_block_sums_;
  mutable CUDAVector<double> cuda_sum_;
};

extern template class CUDAOrdinalCDFMetric<false>;
extern template class CUDAOrdinalCDFMetric<true>;

using CUDAOrdinalLogLossMetric = CUDAOrdinalCDFMetric<false>;
using CUDAOrdinalRMSEMetric = CUDAOrdinalCDFMetric<true>;

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_METRIC_CUDA_CUDA_ORDINAL_CDF_METRIC_HPP_
