/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#ifdef USE_CUDA

#include "cuda_xentropy_metric.hpp"

#include <Falcata/cuda/cuda_algorithms.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace Falcata {

namespace {

constexpr int kXentMetricBlock = 256;
constexpr int kXentMaxReduceBlocks = 1024;

__device__ __forceinline__ double XentLossDevice(const label_t label, const double prob) {
  const double log_arg_epsilon = 1.0e-12;
  double a = static_cast<double>(label);
  if (prob > log_arg_epsilon) {
    a *= log(prob);
  } else {
    a *= log(log_arg_epsilon);
  }
  double b = 1.0f - label;
  if (1.0f - prob > log_arg_epsilon) {
    b *= log(1.0f - prob);
  } else {
    b *= log(log_arg_epsilon);
  }
  return -(a + b);
}

template <bool FUSED_SIGMOID, bool USE_WEIGHTS>
__global__ void XentMetricBlockKernel(const data_size_t num_data,
                                      const label_t* __restrict__ labels,
                                      const label_t* __restrict__ weights,
                                      const double* __restrict__ scores,
                                      const double sigmoid_param,
                                      double* __restrict__ block_out) {
  __shared__ double s_buf[WARPSIZE];
  double local_sum = 0.0;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
       i < static_cast<int64_t>(num_data); i += stride) {
    double p = scores[i];
    if constexpr (FUSED_SIGMOID) {
      p = 1.0 / (1.0 + exp(-sigmoid_param * p));
    }
    const double loss = XentLossDevice(labels[i], p);
    local_sum += USE_WEIGHTS ? (loss * static_cast<double>(weights[i])) : loss;
  }
  const double bsum = ShuffleReduceSum<double>(local_sum, s_buf, blockDim.x);
  if (threadIdx.x == 0) {
    block_out[blockIdx.x] = bsum;
  }
}

template <bool AUTO_SOFTPLUS, bool USE_WEIGHTS>
__global__ void XentLambdaMetricBlockKernel(const data_size_t num_data,
                                            const label_t* __restrict__ labels,
                                            const label_t* __restrict__ weights,
                                            const double* __restrict__ scores,
                                            double* __restrict__ block_out) {
  __shared__ double s_buf[WARPSIZE];
  double local_sum = 0.0;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
       i < static_cast<int64_t>(num_data); i += stride) {
    double hhat = scores[i];
    if constexpr (AUTO_SOFTPLUS) {
      hhat = fmax(hhat, 0.0) + log1p(exp(-fabs(hhat)));
    }
    const double w = USE_WEIGHTS ? static_cast<double>(weights[i]) : 1.0;
    const double prob = 1.0f - exp(-w * hhat);
    local_sum += XentLossDevice(labels[i], prob);
  }
  const double bsum = ShuffleReduceSum<double>(local_sum, s_buf, blockDim.x);
  if (threadIdx.x == 0) {
    block_out[blockIdx.x] = bsum;
  }
}

__global__ void XentMetricFinalReduceKernel(const double* __restrict__ block_out,
                                            const int num_blocks,
                                            double* __restrict__ out_sum) {
  __shared__ double s_buf[WARPSIZE];
  double local_sum = 0.0;
  for (int b = static_cast<int>(threadIdx.x); b < num_blocks; b += static_cast<int>(blockDim.x)) {
    local_sum += block_out[b];
  }
  const double total = ShuffleReduceSum<double>(local_sum, s_buf, blockDim.x);
  if (threadIdx.x == 0) {
    out_sum[0] = total;
  }
}

double EvalXentSumGPU(const data_size_t num_data,
                      const label_t* cuda_labels,
                      const label_t* cuda_weights,
                      const double* score,
                      const ObjectiveFunction* objective,
                      CUDAVector<double>* score_convert_buffer,
                      CUDAVector<double>* reduce_block_buffer,
                      CUDAVector<double>* reduce_final_buffer) {
  if (num_data <= 0) {
    return 0.0;
  }
  const int blocks = std::min(kXentMaxReduceBlocks, CUDABlockCount(num_data, kXentMetricBlock));
  bool fused_sigmoid = false;
  double sigmoid_param = 1.0;
  const double* eval_score = score;
  if (objective != nullptr) {
    const ObjectiveFunction::CUDAOutputTransform tr = objective->GetCUDAOutputTransform(&sigmoid_param);
    if (tr == ObjectiveFunction::CUDAOutputTransform::kSigmoid) {
      fused_sigmoid = true;
    } else if (tr != ObjectiveFunction::CUDAOutputTransform::kIdentity) {
      if (score_convert_buffer->Size() < static_cast<size_t>(num_data)) {
        score_convert_buffer->ResizeDiscard(static_cast<size_t>(num_data));
      }
      eval_score = objective->ConvertOutputCUDA(num_data, score, score_convert_buffer->RawData());
    }
  }
  if (fused_sigmoid) {
    if (cuda_weights != nullptr) {
      XentMetricBlockKernel<true, true><<<blocks, kXentMetricBlock>>>(
          num_data, cuda_labels, cuda_weights, eval_score, sigmoid_param, reduce_block_buffer->RawData());
    } else {
      XentMetricBlockKernel<true, false><<<blocks, kXentMetricBlock>>>(
          num_data, cuda_labels, cuda_weights, eval_score, sigmoid_param, reduce_block_buffer->RawData());
    }
  } else {
    if (cuda_weights != nullptr) {
      XentMetricBlockKernel<false, true><<<blocks, kXentMetricBlock>>>(
          num_data, cuda_labels, cuda_weights, eval_score, 0.0, reduce_block_buffer->RawData());
    } else {
      XentMetricBlockKernel<false, false><<<blocks, kXentMetricBlock>>>(
          num_data, cuda_labels, cuda_weights, eval_score, 0.0, reduce_block_buffer->RawData());
    }
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  double sum_loss = 0.0;
  if (blocks == 1) {
    CopyFromCUDADeviceToHost<double>(&sum_loss, reduce_block_buffer->RawDataReadOnly(), 1, __FILE__, __LINE__);
  } else {
    XentMetricFinalReduceKernel<<<1, kXentMetricBlock>>>(
        reduce_block_buffer->RawDataReadOnly(), blocks, reduce_final_buffer->RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    CopyFromCUDADeviceToHost<double>(&sum_loss, reduce_final_buffer->RawDataReadOnly(), 1, __FILE__, __LINE__);
  }
  return sum_loss;
}

}  // namespace

void CUDACrossEntropyMetric::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAMetricInterface<CrossEntropyMetric>::Init(metadata, num_data);
  reduce_block_buffer_.ResizeDiscard(static_cast<size_t>(kXentMaxReduceBlocks));
  reduce_final_buffer_.ResizeDiscard(1);
}

std::vector<double> CUDACrossEntropyMetric::Eval(const double* score,
                                                 const ObjectiveFunction* objective) const {
  const double sum_loss = EvalXentSumGPU(
      this->num_data_, this->cuda_labels_, this->cuda_weights_, score, objective,
      &score_convert_buffer_, &reduce_block_buffer_, &reduce_final_buffer_);
  return std::vector<double>(1, sum_loss / this->sum_weights_);
}

void CUDACrossEntropyLambdaMetric::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAMetricInterface<CrossEntropyLambdaMetric>::Init(metadata, num_data);
  reduce_block_buffer_.ResizeDiscard(static_cast<size_t>(kXentMaxReduceBlocks));
  reduce_final_buffer_.ResizeDiscard(1);
}

std::vector<double> CUDACrossEntropyLambdaMetric::Eval(const double* score,
                                                       const ObjectiveFunction* objective) const {
  if (this->num_data_ <= 0) {
    return std::vector<double>(1, std::numeric_limits<double>::quiet_NaN());
  }
  const int blocks = std::min(kXentMaxReduceBlocks, CUDABlockCount(this->num_data_, kXentMetricBlock));
  const double* eval_score = score;
  bool auto_softplus = (objective == nullptr);
  if (objective != nullptr) {
    double unused_param = 0.0;
    const ObjectiveFunction::CUDAOutputTransform tr = objective->GetCUDAOutputTransform(&unused_param);
    if (tr != ObjectiveFunction::CUDAOutputTransform::kIdentity) {
      if (score_convert_buffer_.Size() < static_cast<size_t>(this->num_data_)) {
        score_convert_buffer_.ResizeDiscard(static_cast<size_t>(this->num_data_));
      }
      eval_score = objective->ConvertOutputCUDA(this->num_data_, score, score_convert_buffer_.RawData());
    }
  }
  if (auto_softplus) {
    if (this->cuda_weights_ != nullptr) {
      XentLambdaMetricBlockKernel<true, true><<<blocks, kXentMetricBlock>>>(
          this->num_data_, this->cuda_labels_, this->cuda_weights_, eval_score, reduce_block_buffer_.RawData());
    } else {
      XentLambdaMetricBlockKernel<true, false><<<blocks, kXentMetricBlock>>>(
          this->num_data_, this->cuda_labels_, this->cuda_weights_, eval_score, reduce_block_buffer_.RawData());
    }
  } else {
    if (this->cuda_weights_ != nullptr) {
      XentLambdaMetricBlockKernel<false, true><<<blocks, kXentMetricBlock>>>(
          this->num_data_, this->cuda_labels_, this->cuda_weights_, eval_score, reduce_block_buffer_.RawData());
    } else {
      XentLambdaMetricBlockKernel<false, false><<<blocks, kXentMetricBlock>>>(
          this->num_data_, this->cuda_labels_, this->cuda_weights_, eval_score, reduce_block_buffer_.RawData());
    }
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  double sum_loss = 0.0;
  if (blocks == 1) {
    CopyFromCUDADeviceToHost<double>(&sum_loss, reduce_block_buffer_.RawDataReadOnly(), 1, __FILE__, __LINE__);
  } else {
    XentMetricFinalReduceKernel<<<1, kXentMetricBlock>>>(
        reduce_block_buffer_.RawDataReadOnly(), blocks, reduce_final_buffer_.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    CopyFromCUDADeviceToHost<double>(&sum_loss, reduce_final_buffer_.RawDataReadOnly(), 1, __FILE__, __LINE__);
  }
  return std::vector<double>(1, sum_loss / static_cast<double>(this->num_data_));
}

void CUDAKullbackLeiblerDivergence::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAMetricInterface<KullbackLeiblerDivergence>::Init(metadata, num_data);
  reduce_block_buffer_.ResizeDiscard(static_cast<size_t>(kXentMaxReduceBlocks));
  reduce_final_buffer_.ResizeDiscard(1);
}

std::vector<double> CUDAKullbackLeiblerDivergence::Eval(const double* score,
                                                        const ObjectiveFunction* objective) const {
  const double sum_loss = EvalXentSumGPU(
      this->num_data_, this->cuda_labels_, this->cuda_weights_, score, objective,
      &score_convert_buffer_, &reduce_block_buffer_, &reduce_final_buffer_);
  return std::vector<double>(1, this->presum_label_entropy_ + sum_loss / this->sum_weights_);
}

}  // namespace Falcata

#endif  // USE_CUDA
