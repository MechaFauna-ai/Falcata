/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_ordinal_cdf_metric.hpp"

#include <Falcata/cuda/cuda_algorithms.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace Falcata {

namespace {

constexpr int kOrdinalMetricBlockSize = 256;
constexpr int kOrdinalMetricMaxBlocks = 512;

template <bool IS_RMSE, bool USE_WEIGHT>
__global__ void OrdinalMetricBlockKernel(const double* __restrict__ score,
                                         const label_t* __restrict__ labels,
                                         const label_t* __restrict__ weights,
                                         const double* __restrict__ thresholds,
                                         const double* __restrict__ coef,
                                         const double center,
                                         const data_size_t num_data,
                                         const int num_outputs,
                                         const int num_lower,
                                         double* __restrict__ probabilities,
                                         double* __restrict__ block_sums) {
  __shared__ double shared_buffer[kOrdinalMetricBlockSize / 32];
  const size_t n = static_cast<size_t>(num_data);
  double sum = 0.0;
  for (int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; row < num_data;
       row += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const double y = static_cast<double>(labels[row]);
    double loss = 0.0;
    if (IS_RMSE) {
      double* p = probabilities + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
      OrdinalConvertRow(score + row, n, p, stride, num_outputs, num_lower);
      const double value = OrdinalExpectedValue(p, stride, coef, num_outputs, center);
      loss = (value - y) * (value - y);
    } else {
      for (int k = 0; k < num_outputs; ++k) {
        loss += OrdinalLogLoss(score[static_cast<size_t>(k) * n + row], OrdinalTarget(y, thresholds[k]));
      }
    }
    sum += USE_WEIGHT ? static_cast<double>(weights[row]) * loss : loss;
  }
  const double total = ShuffleReduceSum<double>(sum, shared_buffer, blockDim.x);
  if (threadIdx.x == 0) {
    block_sums[blockIdx.x] = total;
  }
}

__global__ void OrdinalMetricSumKernel(const double* __restrict__ block_sums, const int num_blocks,
                                       double* __restrict__ out) {
  __shared__ double shared_buffer[kOrdinalMetricBlockSize / 32];
  double sum = 0.0;
  for (int i = static_cast<int>(threadIdx.x); i < num_blocks; i += static_cast<int>(blockDim.x)) {
    sum += block_sums[i];
  }
  const double total = ShuffleReduceSum<double>(sum, shared_buffer, blockDim.x);
  if (threadIdx.x == 0) {
    *out = total;
  }
}

}  // namespace

template <bool IS_RMSE>
std::vector<double> CUDAOrdinalCDFMetric<IS_RMSE>::Eval(const double* score,
                                                        const ObjectiveFunction* objective) const {
  const data_size_t num_data = this->num_data_;
  if (num_data <= 0 || this->sum_weights_ <= 0.0) {
    return std::vector<double>(1, std::numeric_limits<double>::quiet_NaN());
  }
  const OrdinalCDFLoss* ordinal = this->RequireObjective(objective);
  if (IS_RMSE && host_coef_ != ordinal->coefficients()) {
    // new training data brings a new objective, and with it new widths, while validation metrics stay
    host_coef_ = ordinal->coefficients();
    cuda_coef_.InitFromHostVector(host_coef_);
  }
  if (cuda_sum_.Size() == 0) {
    cuda_thresholds_.InitFromHostVector(this->thresholds_);
    cuda_block_sums_.Resize(kOrdinalMetricMaxBlocks);
    cuda_sum_.Resize(1);
  }
  const int num_outputs = static_cast<int>(this->thresholds_.size());
  const int num_blocks = std::min(kOrdinalMetricMaxBlocks, CUDABlockCount(num_data, kOrdinalMetricBlockSize));
  double* probabilities = nullptr;  // scratch: one converted row per thread
  if (IS_RMSE) {
    const size_t size = static_cast<size_t>(num_blocks) * kOrdinalMetricBlockSize * static_cast<size_t>(num_outputs);
    if (cuda_probabilities_.Size() < size) {
      cuda_probabilities_.Resize(size);
    }
    probabilities = cuda_probabilities_.RawData();
  }
  const double* coef = IS_RMSE ? cuda_coef_.RawDataReadOnly() : nullptr;
  const double center = IS_RMSE ? ordinal->center() : 0.0;
  const int num_lower = IS_RMSE ? ordinal->num_lower() : 0;
  if (this->cuda_weights_ == nullptr) {
    OrdinalMetricBlockKernel<IS_RMSE, false><<<num_blocks, kOrdinalMetricBlockSize>>>(
        score, this->cuda_labels_, nullptr, cuda_thresholds_.RawDataReadOnly(), coef, center, num_data,
        num_outputs, num_lower, probabilities, cuda_block_sums_.RawData());
  } else {
    OrdinalMetricBlockKernel<IS_RMSE, true><<<num_blocks, kOrdinalMetricBlockSize>>>(
        score, this->cuda_labels_, this->cuda_weights_, cuda_thresholds_.RawDataReadOnly(), coef, center, num_data,
        num_outputs, num_lower, probabilities, cuda_block_sums_.RawData());
  }
  OrdinalMetricSumKernel<<<1, kOrdinalMetricBlockSize>>>(cuda_block_sums_.RawDataReadOnly(), num_blocks,
                                                         cuda_sum_.RawData());
  double sum = 0.0;
  CopyFromCUDADeviceToHost<double>(&sum, cuda_sum_.RawDataReadOnly(), 1, __FILE__, __LINE__);
  return std::vector<double>(1, this->Finish(sum));
}

template class CUDAOrdinalCDFMetric<false>;
template class CUDAOrdinalCDFMetric<true>;

}  // namespace Falcata

#endif  // USE_CUDA
