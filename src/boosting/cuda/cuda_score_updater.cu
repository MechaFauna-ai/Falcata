/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include "cuda_score_updater.hpp"

#ifdef USE_CUDA

#include <algorithm>

namespace Falcata {

__global__ void AddScoreConstantKernel(
  const double val,
  const data_size_t num_data,
  double* score) {
  const data_size_t data_index = static_cast<data_size_t>(threadIdx.x + blockIdx.x * blockDim.x);
  if (data_index < num_data) {
    score[data_index] += val;
  }
}

void CUDAScoreUpdater::LaunchAddScoreConstantKernel(const double val, const size_t offset) {
  if (num_data_ <= 0) {
    return;
  }
  const int num_blocks = CUDABlockCount(num_data_, num_threads_per_block_);
  Log::Debug("Adding init score = %lf", val);
  AddScoreConstantKernel<<<num_blocks, num_threads_per_block_>>>(val, num_data_, cuda_score_.RawData() + offset);
}

__global__ void MultiplyScoreConstantKernel(
  const double val,
  const data_size_t num_data,
  double* score) {
  const data_size_t data_index = static_cast<data_size_t>(threadIdx.x + blockIdx.x * blockDim.x);
  if (data_index < num_data) {
    score[data_index] *= val;
  }
}

void CUDAScoreUpdater::LaunchMultiplyScoreConstantKernel(const double val, const size_t offset) {
  if (num_data_ <= 0) {
    return;
  }
  const int num_blocks = CUDABlockCount(num_data_, num_threads_per_block_);
  MultiplyScoreConstantKernel<<<num_blocks, num_threads_per_block_>>>(val, num_data_, cuda_score_.RawData() + offset);
}

// score += leaf_const + sum(coeff * raw), or the leaf's constant output when a used raw value is NaN: Tree's
// PredictionFunLinear, operation for operation. The explicit _rn intrinsics keep nvcc from contracting the
// multiply-add into an FMA, which the host evaluator does not use, so the device score is the host one bit for bit.
template <bool USE_INDICES>
__global__ void LinearTreeScoreKernel(
  const data_size_t num_rows,
  const data_size_t* __restrict__ data_indices,
  const int* __restrict__ leaf_index,
  const float* __restrict__ raw,
  const data_size_t num_data,
  const int num_leaves,
  const double* __restrict__ model,        // [leaf_const | leaf_output | coeff]
  const int* __restrict__ model_index,     // [coeff_offset (num_leaves + 1) | coeff raw slot]
  double* __restrict__ score) {
  const data_size_t row = static_cast<data_size_t>(threadIdx.x + blockIdx.x * blockDim.x);
  if (row >= num_rows) {
    return;
  }
  const data_size_t i = USE_INDICES ? data_indices[row] : row;
  const int leaf = leaf_index[i];
  const double* coeff = model + 2 * num_leaves;
  const int* slot = model_index + num_leaves + 1;
  double add_score = model[leaf];
  const int begin = model_index[leaf];
  const int end = model_index[leaf + 1];
  for (int k = begin; k < end; ++k) {
    const float feat_val = raw[static_cast<size_t>(slot[k]) * num_data + i];
    if (isnan(feat_val)) {
      score[i] += model[num_leaves + leaf];
      return;
    }
    add_score = __dadd_rn(add_score, __dmul_rn(coeff[k], static_cast<double>(feat_val)));
  }
  score[i] += add_score;
}

void CUDAScoreUpdater::LaunchLinearTreeScoreKernel(const data_size_t* data_indices, const data_size_t data_cnt,
                                                   const int num_leaves, const size_t offset) {
  if (data_cnt <= 0) {
    return;
  }
  const int threads = 256;
  const int blocks = (data_cnt + threads - 1) / threads;
  if (data_indices == nullptr) {
    LinearTreeScoreKernel<false><<<blocks, threads>>>(
      data_cnt, nullptr, cuda_linear_leaf_index_.RawData(), cuda_linear_raw_.RawData(), num_data_, num_leaves,
      cuda_linear_model_.RawData(), cuda_linear_model_index_.RawData(), cuda_score_.RawData() + offset);
  } else {
    LinearTreeScoreKernel<true><<<blocks, threads>>>(
      data_cnt, data_indices, cuda_linear_leaf_index_.RawData(), cuda_linear_raw_.RawData(), num_data_, num_leaves,
      cuda_linear_model_.RawData(), cuda_linear_model_index_.RawData(), cuda_score_.RawData() + offset);
  }
}

__global__ void FillDoubleKernel(double* out, const double val, const size_t n) {
  const size_t i = static_cast<size_t>(threadIdx.x) + static_cast<size_t>(blockIdx.x) * blockDim.x;
  if (i < n) {
    out[i] = val;
  }
}

void LaunchFillDoubleKernel(double* out, const double val, const size_t n) {
  if (n == 0) {
    return;
  }
  const int threads = 256;
  const size_t blocks = (n + threads - 1) / threads;
  FillDoubleKernel<<<static_cast<unsigned int>(blocks), threads>>>(out, val, n);
}

__global__ void NesterovLookaheadKernel(const double* __restrict__ cur_f,
                                        const double* __restrict__ prev_f,
                                        const double beta,
                                        const size_t total_size,
                                        double* __restrict__ out_g) {
  const size_t idx = static_cast<size_t>(threadIdx.x) + static_cast<size_t>(blockIdx.x) * blockDim.x;
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t i = idx; i < total_size; i += stride) {
    const double cf = cur_f[i];
    out_g[i] = cf + beta * (cf - prev_f[i]);
  }
}

void CUDAScoreUpdater::LaunchNesterovLookaheadKernel(const double* cur_f,
                                                     const double* prev_f,
                                                     const double beta,
                                                     const size_t total_size) {
  if (total_size == 0) {
    return;
  }
  const int threads = 256;
  const unsigned int blocks = static_cast<unsigned int>(std::min<size_t>((total_size + threads - 1) / threads, 65535u));
  NesterovLookaheadKernel<<<blocks, threads>>>(cur_f, prev_f, beta, total_size, cuda_score_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

__global__ void NesterovGradDotStage1Kernel(const double* __restrict__ cur_f,
                                            const double* __restrict__ prev_f,
                                            const score_t* __restrict__ gradients,
                                            const size_t total_size,
                                            const uint8_t* __restrict__ row_mult,
                                            const size_t num_data,
                                            double* __restrict__ block_out) {
  __shared__ double smem[256];
  double acc = 0.0;
  const size_t idx = static_cast<size_t>(threadIdx.x) + static_cast<size_t>(blockIdx.x) * blockDim.x;
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  if (row_mult != nullptr && num_data > 0) {
    for (size_t i = idx; i < total_size; i += stride) {
      const uint8_t m = row_mult[i % num_data];
      if (m != 0u) {
        acc += static_cast<double>(m) * static_cast<double>(gradients[i]) * (cur_f[i] - prev_f[i]);
      }
    }
  } else {
    for (size_t i = idx; i < total_size; i += stride) {
      acc += static_cast<double>(gradients[i]) * (cur_f[i] - prev_f[i]);
    }
  }
  smem[threadIdx.x] = acc;
  __syncthreads();
  for (int offset = 128; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      smem[threadIdx.x] += smem[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    block_out[blockIdx.x] = smem[0];
  }
}

__global__ void NesterovGradDotStage2Kernel(const double* __restrict__ block_in,
                                            const int num_blocks,
                                            double* __restrict__ out_dot) {
  __shared__ double smem[256];
  double acc = 0.0;
  for (int i = static_cast<int>(threadIdx.x); i < num_blocks; i += 256) {
    acc += block_in[i];
  }
  smem[threadIdx.x] = acc;
  __syncthreads();
  for (int offset = 128; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      smem[threadIdx.x] += smem[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    out_dot[0] = smem[0];
  }
}

double CUDAScoreUpdater::LaunchNesterovGradDotKernel(const double* cur_f,
                                                     const double* prev_f,
                                                     const score_t* gradients,
                                                     const size_t total_size,
                                                     const uint8_t* row_mult,
                                                     const size_t num_data) const {
  if (total_size == 0) {
    return 0.0;
  }
  const int threads = 256;
  const int num_blocks = static_cast<int>(std::min<size_t>((total_size + threads - 1) / threads, 1024u));
  if (cuda_dot_partial_.Size() < static_cast<size_t>(num_blocks)) {
    cuda_dot_partial_.Resize(static_cast<size_t>(num_blocks));
  }
  if (cuda_dot_out_.Size() < 1u) {
    cuda_dot_out_.Resize(1u);
  }
  NesterovGradDotStage1Kernel<<<num_blocks, threads>>>(cur_f, prev_f, gradients, total_size,
                                                       row_mult, num_data, cuda_dot_partial_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  NesterovGradDotStage2Kernel<<<1, threads>>>(cuda_dot_partial_.RawData(), num_blocks, cuda_dot_out_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  double result = 0.0;
  CopyFromCUDADeviceToHost<double>(&result, cuda_dot_out_.RawData(), 1u, __FILE__, __LINE__);
  return result;
}

}  // namespace Falcata

#endif  // USE_CUDA
