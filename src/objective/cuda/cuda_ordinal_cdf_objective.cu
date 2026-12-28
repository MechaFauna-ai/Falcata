/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_ordinal_cdf_objective.hpp"

#include <algorithm>
#include <cstdint>

namespace Falcata {

namespace {

constexpr int kOrdinalBlockSize = 256;

template <bool USE_WEIGHT>
__global__ void GetGradientsKernel_OrdinalCDF(const double* __restrict__ score,
                                              const label_t* __restrict__ labels,
                                              const label_t* __restrict__ weights,
                                              const double* __restrict__ thresholds,
                                              const data_size_t num_data,
                                              const int num_outputs,
                                              score_t* __restrict__ gradients,
                                              score_t* __restrict__ hessians) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= static_cast<int64_t>(num_data)) {
    return;
  }
  const double y = static_cast<double>(labels[row]);
  const double w = USE_WEIGHT ? static_cast<double>(weights[row]) : 1.0;
  for (int k = static_cast<int>(blockIdx.y); k < num_outputs; k += static_cast<int>(gridDim.y)) {
    const size_t pos = static_cast<size_t>(k) * static_cast<size_t>(num_data) + static_cast<size_t>(row);
    OrdinalGradHess(score[pos], OrdinalTarget(y, thresholds[k]), w, gradients + pos, hessians + pos);
  }
}

__global__ void ConvertOutputKernel_OrdinalCDF(const double* __restrict__ input,
                                               const data_size_t num_data,
                                               const int num_outputs,
                                               const int num_lower,
                                               double* __restrict__ output) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= static_cast<int64_t>(num_data)) {
    return;
  }
  const size_t n = static_cast<size_t>(num_data);
  OrdinalConvertRow(input + row, n, output + row, n, num_outputs, num_lower);
}

__global__ void OrdinalExpectedValueKernel(const double* __restrict__ probabilities,
                                           const int64_t num_rows,
                                           const int num_outputs,
                                           const double* __restrict__ coef,
                                           const double center,
                                           double* __restrict__ out) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; row < num_rows; row += stride) {
    out[row] = OrdinalExpectedValue(probabilities + row * num_outputs, 1, coef, num_outputs, center);
  }
}

}  // namespace

void CUDAOrdinalCDFLoss::LaunchGetGradientsKernel(const double* scores, score_t* gradients,
                                                  score_t* hessians) const {
  if (num_data_ <= 0) {
    return;
  }
  const dim3 grid(static_cast<unsigned int>(CUDABlockCount(num_data_, kOrdinalBlockSize)),
                  static_cast<unsigned int>(std::min(num_outputs(), 65535)));
  if (cuda_weights_ == nullptr) {
    GetGradientsKernel_OrdinalCDF<false><<<grid, kOrdinalBlockSize>>>(
        scores, cuda_labels_, nullptr, cuda_thresholds_.RawDataReadOnly(), num_data_, num_outputs(),
        gradients, hessians);
  } else {
    GetGradientsKernel_OrdinalCDF<true><<<grid, kOrdinalBlockSize>>>(
        scores, cuda_labels_, cuda_weights_, cuda_thresholds_.RawDataReadOnly(), num_data_, num_outputs(),
        gradients, hessians);
  }
}

const double* CUDAOrdinalCDFLoss::LaunchConvertOutputCUDAKernel(const data_size_t num_data, const double* input,
                                                                double* output) const {
  if (num_data > 0) {
    ConvertOutputKernel_OrdinalCDF<<<CUDABlockCount(num_data, kOrdinalBlockSize), kOrdinalBlockSize>>>(
        input, num_data, num_outputs(), num_lower_, output);
  }
  return output;
}

void OrdinalExpectedValueCUDA(const OrdinalCDFLoss& objective, const double* probabilities, int64_t num_rows,
                              double* out, cudaStream_t stream) {
  if (num_rows <= 0) {
    return;
  }
  cudaPointerAttributes attr;
  if (cudaPointerGetAttributes(&attr, probabilities) != cudaSuccess || attr.type != cudaMemoryTypeDevice) {
    cudaGetLastError();
    Log::Fatal("The ordinal_cdf expected value got a pointer that is not CUDA device memory");
  }
  struct RestoreDevice {
    explicit RestoreDevice(int device) {
      CUDASUCCESS_OR_FATAL(cudaGetDevice(&previous));
      CUDASUCCESS_OR_FATAL(cudaSetDevice(device));
    }
    ~RestoreDevice() { cudaSetDevice(previous); }
    int previous = 0;
  } restore(attr.device);
  CUDAVector<double> coef;
  coef.Resize(objective.coefficients().size());
  // on the caller's stream, so that the kernel sees the coefficients
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(coef.RawData(), objective.coefficients().data(),
                                       objective.coefficients().size() * sizeof(double), cudaMemcpyHostToDevice,
                                       stream));
  const int64_t blocks = std::min<int64_t>((num_rows + kOrdinalBlockSize - 1) / kOrdinalBlockSize, 1 << 20);
  OrdinalExpectedValueKernel<<<static_cast<unsigned int>(blocks), kOrdinalBlockSize, 0, stream>>>(
      probabilities, num_rows, objective.num_outputs(), coef.RawDataReadOnly(), objective.center(), out);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
}

}  // namespace Falcata

#endif  // USE_CUDA
