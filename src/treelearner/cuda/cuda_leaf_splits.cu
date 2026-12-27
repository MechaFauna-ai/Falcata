/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 * Modifications Copyright(C) 2023 Advanced Micro Devices, Inc. All rights reserved.
 */


#ifdef USE_CUDA

#include "cuda_leaf_splits.hpp"
#include <Falcata/cuda/cuda_algorithms.hpp>
#include <Falcata/falcata_plan.h>

#include "cuda_pdl_launch.hpp"

namespace Falcata {

template <bool USE_INDICES>
__global__ void CUDAInitValuesKernel1(const score_t* cuda_gradients, const score_t* cuda_hessians,
  const data_size_t num_data, const data_size_t* cuda_bagging_data_indices,
  double* cuda_sum_of_gradients, double* cuda_sum_of_hessians) {
  __shared__ double shared_mem_buffer[WARPSIZE];
  const data_size_t data_index = static_cast<data_size_t>(threadIdx.x + blockIdx.x * blockDim.x);
  double gradient = 0.0f;
  double hessian = 0.0f;
  if (data_index < num_data) {
    gradient = USE_INDICES ? cuda_gradients[cuda_bagging_data_indices[data_index]] : cuda_gradients[data_index];
    hessian = USE_INDICES ? cuda_hessians[cuda_bagging_data_indices[data_index]] : cuda_hessians[data_index];
  }
  const double block_sum_gradient = ShuffleReduceSum<double>(gradient, shared_mem_buffer, blockDim.x);
  __syncthreads();
  const double block_sum_hessian = ShuffleReduceSum<double>(hessian, shared_mem_buffer, blockDim.x);
  if (threadIdx.x == 0) {
    // += : CUDALeafSplits::InitValues zeroes both buffers (cudaMemset) before this launch
    cuda_sum_of_gradients[blockIdx.x] += block_sum_gradient;
    cuda_sum_of_hessians[blockIdx.x] += block_sum_hessian;
  }
}

// Sum of values(i), values(i + STRIDE), ... over 32 values, in the order in which lane 0 of ShuffleReduceSumWarp
// adds 32 lanes: the first additions pair values 16 apart, the last one pairs the even with the odd values.
template <int STRIDE, typename VALUES>
__device__ __forceinline__ double WarpOrderSum(const VALUES& values, const int i) {
  if constexpr (STRIDE == WARPSIZE) {
    return values(i);
  } else {
    return WarpOrderSum<2 * STRIDE>(values, i) + WarpOrderSum<2 * STRIDE>(values, i + STRIDE);
  }
}

// CUDAInitValuesKernel1 with one warp per chunk of NUM_THREADS_PER_BLOCK_LEAF_SPLITS rows (cuda_plan key
// root_sums_warp, integrated GPUs only): lane w sums the 32 rows warp w of the block version held. A shuffle
// reduction executes five fp64 additions in every lane to use 31 of the 160 results; summing in a lane executes only the 31. The order of
// the additions is the block version's, so both partials are bit-identical to its partials.
template <bool USE_INDICES>
__global__ void CUDAInitValuesChunkWarpFP64Kernel(const score_t* cuda_gradients, const score_t* cuda_hessians,
  const data_size_t num_data, const data_size_t* cuda_bagging_data_indices, const int num_chunks,
  double* cuda_sum_of_gradients, double* cuda_sum_of_hessians) {
  static_assert(NUM_THREADS_PER_BLOCK_LEAF_SPLITS == WARPSIZE * WARPSIZE, "a chunk is one warp of 32-row groups");
  const int chunk = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) / WARPSIZE);
  if (chunk >= num_chunks) {
    return;
  }
  const uint32_t lane = threadIdx.x % WARPSIZE;
  const data_size_t group_start =
    static_cast<data_size_t>(chunk) * NUM_THREADS_PER_BLOCK_LEAF_SPLITS + static_cast<data_size_t>(lane * WARPSIZE);
  const auto sum_of = [=](const score_t* values) {
    return WarpOrderSum<1>([=](const int i) -> double {
      const data_size_t data_index = group_start + i;
      if (data_index >= num_data) {
        return 0.0;
      }
      return static_cast<double>(values[USE_INDICES ? cuda_bagging_data_indices[data_index] : data_index]);
    }, 0);
  };
  const double chunk_sum_gradient = ShuffleReduceSumWarp<double>(sum_of(cuda_gradients), WARPSIZE);
  const double chunk_sum_hessian = ShuffleReduceSumWarp<double>(sum_of(cuda_hessians), WARPSIZE);
  if (lane == 0) {
    // += : see CUDAInitValuesKernel1
    cuda_sum_of_gradients[chunk] += chunk_sum_gradient;
    cuda_sum_of_hessians[chunk] += chunk_sum_hessian;
  }
}

__global__ void CUDAInitValuesKernel2(
  const double lambda_l1,
  const double lambda_l2,
  const double max_delta_step,
  const int num_blocks_to_reduce,
  double* cuda_sum_of_gradients,
  double* cuda_sum_of_hessians,
  const data_size_t num_data,
  const data_size_t* cuda_data_indices_in_leaf,
  hist_t* cuda_hist_in_leaf,
  CUDALeafSplitsStruct* cuda_struct) {
  __shared__ double shared_mem_buffer[WARPSIZE];
  double thread_sum_of_gradients = 0.0f;
  double thread_sum_of_hessians = 0.0f;
  for (int block_index = static_cast<int>(threadIdx.x); block_index < num_blocks_to_reduce; block_index += static_cast<int>(blockDim.x)) {
    thread_sum_of_gradients += cuda_sum_of_gradients[block_index];
    thread_sum_of_hessians += cuda_sum_of_hessians[block_index];
  }
  const double sum_of_gradients = ShuffleReduceSum<double>(thread_sum_of_gradients, shared_mem_buffer, blockDim.x);
  __syncthreads();
  const double sum_of_hessians = ShuffleReduceSum<double>(thread_sum_of_hessians, shared_mem_buffer, blockDim.x);
  if (threadIdx.x == 0) {
    // The host reads element [0] of BOTH partial-sum buffers as the root
    // totals (CopyRootSumsToHost / InitValues readback); without this store
    // it pairs block 0's PARTIAL gradient sum with the full hessian sum, and
    // the root leaf value (hence the root internal_value in every model)
    // comes out wrong while training itself is unaffected -- the finder uses
    // cuda_struct's totals.
    cuda_sum_of_gradients[0] = sum_of_gradients;
    cuda_sum_of_hessians[0] = sum_of_hessians;
    cuda_struct->leaf_index = 0;
    cuda_struct->sum_of_gradients = sum_of_gradients;
    cuda_struct->sum_of_hessians = sum_of_hessians;
    cuda_struct->num_data_in_leaf = num_data;
    const bool use_l1 = lambda_l1 > 0.0f;
    if (!use_l1) {
      // no smoothing on root node
      cuda_struct->gain = CUDALeafSplits::GetLeafGain<false, false>(sum_of_gradients, sum_of_hessians, lambda_l1, lambda_l2, 0.0, max_delta_step, 0, 0.0);
    } else {
      // no smoothing on root node
      cuda_struct->gain = CUDALeafSplits::GetLeafGain<true, false>(sum_of_gradients, sum_of_hessians, lambda_l1, lambda_l2, 0.0, max_delta_step, 0, 0.0);
    }
    if (!use_l1) {
      // no smoothing on root node
      cuda_struct->leaf_value =
        CUDALeafSplits::CalculateSplittedLeafOutput<false, false>(sum_of_gradients, sum_of_hessians, lambda_l1, lambda_l2, 0.0, max_delta_step, 0, 0.0);
    } else {
      // no smoothing on root node
      cuda_struct->leaf_value =
        CUDALeafSplits::CalculateSplittedLeafOutput<true, false>(sum_of_gradients, sum_of_hessians, lambda_l1, lambda_l2, 0.0, max_delta_step, 0, 0.0);
    }
    cuda_struct->data_indices_in_leaf = cuda_data_indices_in_leaf;
    cuda_struct->hist_in_leaf = cuda_hist_in_leaf;
    cuda_struct->leaf_gh_in_leaf = nullptr;
  }
}

template <bool USE_INDICES>
__global__ void CUDAInitValuesKernel3(const int16_t* cuda_gradients_and_hessians,
  const data_size_t num_data, const data_size_t* cuda_bagging_data_indices,
  double* cuda_sum_of_gradients, double* cuda_sum_of_hessians, int64_t* cuda_sum_of_hessians_hessians,
  const score_t* grad_scale_pointer, const score_t* hess_scale_pointer) {
  const score_t grad_scale = *grad_scale_pointer;
  const score_t hess_scale = *hess_scale_pointer;
  __shared__ int64_t shared_mem_buffer[WARPSIZE];
  const data_size_t data_index = static_cast<data_size_t>(threadIdx.x + blockIdx.x * blockDim.x);
  int64_t int_gradient = 0;
  int64_t int_hessian = 0;
  if (data_index < num_data) {
    int_gradient = USE_INDICES ? cuda_gradients_and_hessians[2 * cuda_bagging_data_indices[data_index] + 1] :
      cuda_gradients_and_hessians[2 * data_index + 1];
    int_hessian = USE_INDICES ? cuda_gradients_and_hessians[2 * cuda_bagging_data_indices[data_index]] :
      cuda_gradients_and_hessians[2 * data_index];
  }
  const int64_t block_sum_gradient = ShuffleReduceSum<int64_t>(int_gradient, shared_mem_buffer, blockDim.x);
  __syncthreads();
  const int64_t block_sum_hessian = ShuffleReduceSum<int64_t>(int_hessian, shared_mem_buffer, blockDim.x);
  if (threadIdx.x == 0) {
    cuda_sum_of_gradients[blockIdx.x] = block_sum_gradient * grad_scale;
    cuda_sum_of_hessians[blockIdx.x] = block_sum_hessian * hess_scale;
    cuda_sum_of_hessians_hessians[blockIdx.x] = ((block_sum_gradient << 32) | block_sum_hessian);
  }
}

// CUDAInitValuesKernel3 with one warp per chunk of NUM_THREADS_PER_BLOCK_LEAF_SPLITS rows (cuda_plan key
// root_sums_warp): lane l sums the chunk's rows l, l + warp size, ..., the rows thread l + 32 w of the block
// version held. Integer sums do not depend on the order, so every chunk writes the same three partials, through
// the same expressions, for every chunk index the block version had (empty chunks included). CUDA only.
template <bool USE_INDICES>
__global__ void CUDAInitValuesChunkWarpKernel(const int16_t* cuda_gradients_and_hessians,
  const data_size_t num_data, const data_size_t* cuda_bagging_data_indices, const int num_chunks,
  double* cuda_sum_of_gradients, double* cuda_sum_of_hessians, int64_t* cuda_sum_of_hessians_hessians,
  const score_t* grad_scale_pointer, const score_t* hess_scale_pointer) {
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next kernel of the chain may get resident
  const int chunk = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) / WARPSIZE);
  if (chunk >= num_chunks) {
    return;
  }
  const uint32_t lane = threadIdx.x % WARPSIZE;
  const score_t grad_scale = *grad_scale_pointer;
  const score_t hess_scale = *hess_scale_pointer;
  const data_size_t chunk_start = static_cast<data_size_t>(chunk) * NUM_THREADS_PER_BLOCK_LEAF_SPLITS;
  int64_t int_gradient = 0;
  int64_t int_hessian = 0;
#pragma unroll 8
  for (int k = 0; k < NUM_THREADS_PER_BLOCK_LEAF_SPLITS / WARPSIZE; ++k) {
    const data_size_t data_index = chunk_start + static_cast<data_size_t>(k * WARPSIZE + lane);
    if (data_index < num_data) {
      const data_size_t row = USE_INDICES ? cuda_bagging_data_indices[data_index] : data_index;
      int_gradient += cuda_gradients_and_hessians[2 * row + 1];
      int_hessian += cuda_gradients_and_hessians[2 * row];
    }
  }
  for (int offset = WARPSIZE / 2; offset > 0; offset >>= 1) {
    int_gradient += __shfl_down_sync(0xffffffff, int_gradient, offset);
    int_hessian += __shfl_down_sync(0xffffffff, int_hessian, offset);
  }
  if (lane == 0) {
    const int64_t block_sum_gradient = int_gradient;
    const int64_t block_sum_hessian = int_hessian;
    cuda_sum_of_gradients[chunk] = block_sum_gradient * grad_scale;
    cuda_sum_of_hessians[chunk] = block_sum_hessian * hess_scale;
    cuda_sum_of_hessians_hessians[chunk] = ((block_sum_gradient << 32) | block_sum_hessian);
  }
}

__global__ void CUDAInitValuesKernel4(
  const double lambda_l1,
  const double lambda_l2,
  const double max_delta_step,
  const int num_blocks_to_reduce,
  double* cuda_sum_of_gradients,
  double* cuda_sum_of_hessians,
  int64_t* cuda_sum_of_gradients_hessians,
  const data_size_t num_data,
  const data_size_t* cuda_data_indices_in_leaf,
  hist_t* cuda_hist_in_leaf,
  CUDALeafSplitsStruct* cuda_struct) {
  PdlWaitForProducer();  // cuda_plan key pdl_level_chain: the kernel before it on the stream is complete and visible
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next kernel of the chain may get resident
  __shared__ double shared_mem_buffer[WARPSIZE];
  double thread_sum_of_gradients = 0.0f;
  double thread_sum_of_hessians = 0.0f;
  int64_t thread_sum_of_gradients_hessians = 0;
  for (int block_index = static_cast<int>(threadIdx.x); block_index < num_blocks_to_reduce; block_index += static_cast<int>(blockDim.x)) {
    thread_sum_of_gradients += cuda_sum_of_gradients[block_index];
    thread_sum_of_hessians += cuda_sum_of_hessians[block_index];
    thread_sum_of_gradients_hessians += cuda_sum_of_gradients_hessians[block_index];
  }
  const double sum_of_gradients = ShuffleReduceSum<double>(thread_sum_of_gradients, shared_mem_buffer, blockDim.x);
  __syncthreads();
  const double sum_of_hessians = ShuffleReduceSum<double>(thread_sum_of_hessians, shared_mem_buffer, blockDim.x);
  __syncthreads();
  // Keep packed lanes integer: a double roundtrip can discard low hessian bits once |sum| exceeds 2^53.
  const int64_t sum_of_gradients_hessians = ShuffleReduceSum<int64_t>(
    thread_sum_of_gradients_hessians,
    reinterpret_cast<int64_t*>(shared_mem_buffer),
    blockDim.x);
  if (threadIdx.x == 0) {
    // The host reads element [0] of BOTH partial-sum buffers as the root
    // totals (CopyRootSumsToHost / InitValues readback); without this store
    // it pairs block 0's PARTIAL gradient sum with the full hessian sum, and
    // the root leaf value (hence the root internal_value in every model)
    // comes out wrong while training itself is unaffected -- the finder uses
    // cuda_struct's totals.
    cuda_sum_of_gradients[0] = sum_of_gradients;
    cuda_sum_of_hessians[0] = sum_of_hessians;
    cuda_struct->leaf_index = 0;
    cuda_struct->sum_of_gradients = sum_of_gradients;
    cuda_struct->sum_of_hessians = sum_of_hessians;
    cuda_struct->sum_of_gradients_hessians = sum_of_gradients_hessians;
    cuda_struct->num_data_in_leaf = num_data;
    const bool use_l1 = lambda_l1 > 0.0f;
    if (!use_l1) {
      // no smoothing on root node
      cuda_struct->gain = CUDALeafSplits::GetLeafGain<false, false>(sum_of_gradients, sum_of_hessians, lambda_l1, lambda_l2, 0.0, max_delta_step, 0, 0.0);
    } else {
      // no smoothing on root node
      cuda_struct->gain = CUDALeafSplits::GetLeafGain<true, false>(sum_of_gradients, sum_of_hessians, lambda_l1, lambda_l2, 0.0, max_delta_step, 0, 0.0);
    }
    if (!use_l1) {
      // no smoothing on root node
      cuda_struct->leaf_value =
        CUDALeafSplits::CalculateSplittedLeafOutput<false, false>(sum_of_gradients, sum_of_hessians, lambda_l1, lambda_l2, 0.0, max_delta_step, 0, 0.0);
    } else {
      // no smoothing on root node
      cuda_struct->leaf_value =
        CUDALeafSplits::CalculateSplittedLeafOutput<true, false>(sum_of_gradients, sum_of_hessians, lambda_l1, lambda_l2, 0.0, max_delta_step, 0, 0.0);
    }
    cuda_struct->data_indices_in_leaf = cuda_data_indices_in_leaf;
    cuda_struct->hist_in_leaf = cuda_hist_in_leaf;
    cuda_struct->leaf_gh_in_leaf = nullptr;
  }
}

__global__ void InitValuesEmptyKernel(CUDALeafSplitsStruct* cuda_struct) {
  PdlWaitForProducer();  // cuda_plan key pdl_level_chain: the kernel before it on the stream is complete and visible
  cuda_struct->leaf_index = -1;
  cuda_struct->sum_of_gradients = 0.0f;
  cuda_struct->sum_of_hessians = 0.0f;
  cuda_struct->num_data_in_leaf = 0;
  cuda_struct->gain = 0.0f;
  cuda_struct->leaf_value = 0.0f;
  cuda_struct->data_indices_in_leaf = nullptr;
  cuda_struct->hist_in_leaf = nullptr;
  cuda_struct->leaf_gh_in_leaf = nullptr;
}

__global__ void ReduceGradKernel(
  const int num_blocks_to_reduce,
  const double* cuda_sum_of_gradients,
  const double* cuda_sum_of_hessians,
  double* cuda_nccl_sum_buf) {
  __shared__ double shared_mem_buffer[WARPSIZE];
  double thread_sum_of_gradients = 0.0f;
  double thread_sum_of_hessians = 0.0f;
  for (int block_index = static_cast<int>(threadIdx.x); block_index < num_blocks_to_reduce; block_index += static_cast<int>(blockDim.x)) {
    thread_sum_of_gradients += cuda_sum_of_gradients[block_index];
    thread_sum_of_hessians += cuda_sum_of_hessians[block_index];
  }
  const double sum_of_gradients = ShuffleReduceSum<double>(thread_sum_of_gradients, shared_mem_buffer, blockDim.x);
  __syncthreads();
  const double sum_of_hessians = ShuffleReduceSum<double>(thread_sum_of_hessians, shared_mem_buffer, blockDim.x);
  if (threadIdx.x == 0) {
    cuda_nccl_sum_buf[0] = sum_of_gradients;
    cuda_nccl_sum_buf[1] = sum_of_hessians;
  }
}

__global__ void ReduceGradKernel(
  const int num_blocks_to_reduce,
  const double* cuda_sum_of_gradients,
  const double* cuda_sum_of_hessians,
  int64_t* cuda_sum_of_gradients_hessians,
  double* cuda_nccl_sum_buf) {
  __shared__ double shared_mem_buffer[WARPSIZE];
  double thread_sum_of_gradients = 0.0f;
  double thread_sum_of_hessians = 0.0f;
  int64_t thread_sum_of_gradients_hessians = 0;
  for (int block_index = static_cast<int>(threadIdx.x); block_index < num_blocks_to_reduce; block_index += static_cast<int>(blockDim.x)) {
    thread_sum_of_gradients += cuda_sum_of_gradients[block_index];
    thread_sum_of_hessians += cuda_sum_of_hessians[block_index];
    thread_sum_of_gradients_hessians += cuda_sum_of_gradients_hessians[block_index];
  }
  const double sum_of_gradients = ShuffleReduceSum<double>(thread_sum_of_gradients, shared_mem_buffer, blockDim.x);
  __syncthreads();
  const double sum_of_hessians = ShuffleReduceSum<double>(thread_sum_of_hessians, shared_mem_buffer, blockDim.x);
  __syncthreads();
  const int64_t sum_of_gradients_hessians = ShuffleReduceSum<int64_t>(
    thread_sum_of_gradients_hessians,
    reinterpret_cast<int64_t*>(shared_mem_buffer),
    blockDim.x);
  if (threadIdx.x == 0) {
    cuda_nccl_sum_buf[0] = sum_of_gradients;
    cuda_nccl_sum_buf[1] = sum_of_hessians;
    cuda_sum_of_gradients_hessians[0] = sum_of_gradients_hessians;
  }
}

__global__ void CUDAInitSetValuesKernel(
  const double lambda_l1,
  const double lambda_l2,
  const double max_delta_step,
  const double* cuda_nccl_sum_buf,
  double* cuda_sum_of_gradients,
  double* cuda_sum_of_hessians,
  const data_size_t num_data,
  const data_size_t* cuda_data_indices_in_leaf,
  hist_t* cuda_hist_in_leaf,
  CUDALeafSplitsStruct* cuda_struct) {
  if (threadIdx.x == 0) {
    const double sum_of_gradients = cuda_nccl_sum_buf[0];
    const double sum_of_hessians = cuda_nccl_sum_buf[1];
    cuda_sum_of_gradients[0] = sum_of_gradients;
    cuda_sum_of_hessians[0] = sum_of_hessians;
    cuda_struct->leaf_index = 0;
    cuda_struct->sum_of_gradients = sum_of_gradients;
    cuda_struct->sum_of_hessians = sum_of_hessians;
    cuda_struct->num_data_in_leaf = num_data;
    const bool use_l1 = lambda_l1 > 0.0f;
    if (!use_l1) {
      // no smoothing on root node
      cuda_struct->gain = CUDALeafSplits::GetLeafGain<false, false>(sum_of_gradients, sum_of_hessians, lambda_l1, lambda_l2, 0.0, max_delta_step, 0, 0.0);
    } else {
      // no smoothing on root node
      cuda_struct->gain = CUDALeafSplits::GetLeafGain<true, false>(sum_of_gradients, sum_of_hessians, lambda_l1, lambda_l2, 0.0, max_delta_step, 0, 0.0);
    }
    if (!use_l1) {
      // no smoothing on root node
      cuda_struct->leaf_value =
        CUDALeafSplits::CalculateSplittedLeafOutput<false, false>(sum_of_gradients, sum_of_hessians, lambda_l1, lambda_l2, 0.0, max_delta_step, 0, 0.0);
    } else {
      // no smoothing on root node
      cuda_struct->leaf_value =
        CUDALeafSplits::CalculateSplittedLeafOutput<true, false>(sum_of_gradients, sum_of_hessians, lambda_l1, lambda_l2, 0.0, max_delta_step, 0, 0.0);
    }
    cuda_struct->data_indices_in_leaf = cuda_data_indices_in_leaf;
    cuda_struct->hist_in_leaf = cuda_hist_in_leaf;
    cuda_struct->leaf_gh_in_leaf = nullptr;
  }
}

__global__ void CUDAInitSetValuesKernel(
  const double lambda_l1,
  const double lambda_l2,
  const double max_delta_step,
  const double* cuda_nccl_sum_buf,
  double* cuda_sum_of_gradients,
  double* cuda_sum_of_hessians,
  const int64_t* cuda_sum_of_gradients_hessians,
  const data_size_t num_data,
  const data_size_t* cuda_data_indices_in_leaf,
  hist_t* cuda_hist_in_leaf,
  CUDALeafSplitsStruct* cuda_struct) {
  if (threadIdx.x == 0) {
    const double sum_of_gradients = cuda_nccl_sum_buf[0];
    const double sum_of_hessians = cuda_nccl_sum_buf[1];
    const int64_t sum_of_gradients_hessians = cuda_sum_of_gradients_hessians[0];
    cuda_sum_of_gradients[0] = sum_of_gradients;
    cuda_sum_of_hessians[0] = sum_of_hessians;
    cuda_struct->leaf_index = 0;
    cuda_struct->sum_of_gradients = sum_of_gradients;
    cuda_struct->sum_of_hessians = sum_of_hessians;
    cuda_struct->sum_of_gradients_hessians = sum_of_gradients_hessians;
    cuda_struct->num_data_in_leaf = num_data;
    const bool use_l1 = lambda_l1 > 0.0f;
    if (!use_l1) {
      // no smoothing on root node
      cuda_struct->gain = CUDALeafSplits::GetLeafGain<false, false>(sum_of_gradients, sum_of_hessians, lambda_l1, lambda_l2, 0.0, max_delta_step, 0, 0.0);
    } else {
      // no smoothing on root node
      cuda_struct->gain = CUDALeafSplits::GetLeafGain<true, false>(sum_of_gradients, sum_of_hessians, lambda_l1, lambda_l2, 0.0, max_delta_step, 0, 0.0);
    }
    if (!use_l1) {
      // no smoothing on root node
      cuda_struct->leaf_value =
        CUDALeafSplits::CalculateSplittedLeafOutput<false, false>(sum_of_gradients, sum_of_hessians, lambda_l1, lambda_l2, 0.0, max_delta_step, 0, 0.0);
    } else {
      // no smoothing on root node
      cuda_struct->leaf_value =
        CUDALeafSplits::CalculateSplittedLeafOutput<true, false>(sum_of_gradients, sum_of_hessians, lambda_l1, lambda_l2, 0.0, max_delta_step, 0, 0.0);
    }
    cuda_struct->data_indices_in_leaf = cuda_data_indices_in_leaf;
    cuda_struct->hist_in_leaf = cuda_hist_in_leaf;
    cuda_struct->leaf_gh_in_leaf = nullptr;
  }
}

void CUDALeafSplits::LaunchInitValuesEmptyKernel() {
  // cuda_plan key pdl_level_chain: a programmatic dependent of the kernel before it (the other leaf's value init)
  LaunchLevelChainKernel(PdlLevelChainEnabled(), InitValuesEmptyKernel, dim3(1), dim3(1), 0, stream_,
                         cuda_struct_.RawData());
}

void CUDALeafSplits::LaunchInitValuesKernel(
  const double lambda_l1, const double lambda_l2, const double max_delta_step,
  const data_size_t* cuda_bagging_data_indices,
  const data_size_t* cuda_data_indices_in_leaf,
  const data_size_t num_used_indices,
  hist_t* cuda_hist_in_leaf) {
  // integrated GPUs (Jetson) only: a discrete GPU keeps the block kernel
  if (FalcataPlan::Get().root_sums_warp && GetCUDAHardware().integrated) {
    // one warp per chunk, eight chunks per 256-thread block
    constexpr int kChunkWarpThreads = 256;
    const int chunk_grid = (num_blocks_init_from_gradients_ * WARPSIZE + kChunkWarpThreads - 1) / kChunkWarpThreads;
    if (cuda_bagging_data_indices == nullptr) {
      CUDAInitValuesChunkWarpFP64Kernel<false><<<chunk_grid, kChunkWarpThreads, 0, stream_>>>(
        cuda_gradients_, cuda_hessians_, num_used_indices, nullptr, num_blocks_init_from_gradients_,
        cuda_sum_of_gradients_buffer_.RawData(), cuda_sum_of_hessians_buffer_.RawData());
    } else {
      CUDAInitValuesChunkWarpFP64Kernel<true><<<chunk_grid, kChunkWarpThreads, 0, stream_>>>(
        cuda_gradients_, cuda_hessians_, num_used_indices, cuda_bagging_data_indices, num_blocks_init_from_gradients_,
        cuda_sum_of_gradients_buffer_.RawData(), cuda_sum_of_hessians_buffer_.RawData());
    }
  } else if (cuda_bagging_data_indices == nullptr) {
    CUDAInitValuesKernel1<false><<<num_blocks_init_from_gradients_, NUM_THREADS_PER_BLOCK_LEAF_SPLITS, 0, stream_>>>(
      cuda_gradients_, cuda_hessians_, num_used_indices, nullptr, cuda_sum_of_gradients_buffer_.RawData(),
      cuda_sum_of_hessians_buffer_.RawData());
  } else {
    CUDAInitValuesKernel1<true><<<num_blocks_init_from_gradients_, NUM_THREADS_PER_BLOCK_LEAF_SPLITS, 0, stream_>>>(
      cuda_gradients_, cuda_hessians_, num_used_indices, cuda_bagging_data_indices, cuda_sum_of_gradients_buffer_.RawData(),
      cuda_sum_of_hessians_buffer_.RawData());
  }

  if (nccl_communicator_ != nullptr) {
    EnsureNCCLResources();
    ReduceGradKernel<<<1, NUM_THREADS_PER_BLOCK_LEAF_SPLITS, 0, stream_>>>(
      num_blocks_init_from_gradients_,
      cuda_sum_of_gradients_buffer_.RawDataReadOnly(),
      cuda_sum_of_hessians_buffer_.RawDataReadOnly(),
      cuda_nccl_sum_buf_.RawData());
    CUDASUCCESS_OR_FATAL(cudaEventRecord(nccl_ready_event_, stream_));
    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(nccl_stream_, nccl_ready_event_, 0));
    NCCLAllReduce<double>(
      cuda_nccl_sum_buf_.RawDataReadOnly(),
      cuda_nccl_sum_buf_.RawData(),
      2, ncclFloat64, ncclSum, nccl_communicator_, nccl_stream_);
    CUDASUCCESS_OR_FATAL(cudaEventRecord(nccl_done_event_, nccl_stream_));
    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(stream_, nccl_done_event_, 0));
    CUDAInitSetValuesKernel<<<1, 1, 0, stream_>>>(
      lambda_l1, lambda_l2, max_delta_step,
      cuda_nccl_sum_buf_.RawDataReadOnly(),
      cuda_sum_of_gradients_buffer_.RawData(),
      cuda_sum_of_hessians_buffer_.RawData(),
      num_used_indices,
      cuda_data_indices_in_leaf, cuda_hist_in_leaf, cuda_struct_.RawData());
  } else {
    CUDAInitValuesKernel2<<<1, NUM_THREADS_PER_BLOCK_LEAF_SPLITS, 0, stream_>>>(
      lambda_l1, lambda_l2, max_delta_step,
      num_blocks_init_from_gradients_,
      cuda_sum_of_gradients_buffer_.RawData(),
      cuda_sum_of_hessians_buffer_.RawData(),
      num_used_indices,
      cuda_data_indices_in_leaf,
      cuda_hist_in_leaf,
      cuda_struct_.RawData());
  }
  // callers read the root sums back with a synchronous D2H copy that blocks
  // until these legacy-default-stream kernels complete; no device sync needed
}

void CUDALeafSplits::LaunchInitValuesKernel(
  const double lambda_l1, const double lambda_l2, const double max_delta_step,
  const data_size_t* cuda_bagging_data_indices,
  const data_size_t* cuda_data_indices_in_leaf,
  const data_size_t num_used_indices,
  hist_t* cuda_hist_in_leaf,
  const score_t* grad_scale,
  const score_t* hess_scale,
  const bool precomputed_chunk_sums) {
  if (!precomputed_chunk_sums) {
    const bool chunk_warp = FalcataPlan::Get().root_sums_warp;
    if (chunk_warp) {
      // one warp per chunk, eight chunks per 256-thread block
      constexpr int kChunkWarpThreads = 256;
      const int chunk_grid = (num_blocks_init_from_gradients_ * WARPSIZE + kChunkWarpThreads - 1) / kChunkWarpThreads;
      if (cuda_bagging_data_indices == nullptr) {
        CUDAInitValuesChunkWarpKernel<false><<<chunk_grid, kChunkWarpThreads, 0, stream_>>>(
          reinterpret_cast<const int16_t*>(cuda_gradients_), num_used_indices, nullptr, num_blocks_init_from_gradients_,
          cuda_sum_of_gradients_buffer_.RawData(), cuda_sum_of_hessians_buffer_.RawData(),
          cuda_sum_of_gradients_hessians_buffer_.RawData(), grad_scale, hess_scale);
      } else {
        CUDAInitValuesChunkWarpKernel<true><<<chunk_grid, kChunkWarpThreads, 0, stream_>>>(
          reinterpret_cast<const int16_t*>(cuda_gradients_), num_used_indices, cuda_bagging_data_indices,
          num_blocks_init_from_gradients_, cuda_sum_of_gradients_buffer_.RawData(),
          cuda_sum_of_hessians_buffer_.RawData(), cuda_sum_of_gradients_hessians_buffer_.RawData(), grad_scale,
          hess_scale);
      }
    } else if (cuda_bagging_data_indices == nullptr) {
      CUDAInitValuesKernel3<false><<<num_blocks_init_from_gradients_, NUM_THREADS_PER_BLOCK_LEAF_SPLITS, 0, stream_>>>(
        reinterpret_cast<const int16_t*>(cuda_gradients_), num_used_indices, nullptr, cuda_sum_of_gradients_buffer_.RawData(),
        cuda_sum_of_hessians_buffer_.RawData(), cuda_sum_of_gradients_hessians_buffer_.RawData(), grad_scale, hess_scale);
    } else {
      CUDAInitValuesKernel3<true><<<num_blocks_init_from_gradients_, NUM_THREADS_PER_BLOCK_LEAF_SPLITS, 0, stream_>>>(
        reinterpret_cast<const int16_t*>(cuda_gradients_), num_used_indices, cuda_bagging_data_indices, cuda_sum_of_gradients_buffer_.RawData(),
        cuda_sum_of_hessians_buffer_.RawData(), cuda_sum_of_gradients_hessians_buffer_.RawData(), grad_scale, hess_scale);
    }
  }

  if (nccl_communicator_ != nullptr) {
    EnsureNCCLResources();
    ReduceGradKernel<<<1, NUM_THREADS_PER_BLOCK_LEAF_SPLITS, 0, stream_>>>(
      num_blocks_init_from_gradients_,
      cuda_sum_of_gradients_buffer_.RawDataReadOnly(),
      cuda_sum_of_hessians_buffer_.RawDataReadOnly(),
      cuda_sum_of_gradients_hessians_buffer_.RawData(),
      cuda_nccl_sum_buf_.RawData());
    CUDASUCCESS_OR_FATAL(cudaEventRecord(nccl_ready_event_, stream_));
    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(nccl_stream_, nccl_ready_event_, 0));
    NCCLGroupStart();
    NCCLAllReduce<double>(
      cuda_nccl_sum_buf_.RawDataReadOnly(),
      cuda_nccl_sum_buf_.RawData(),
      2, ncclFloat64, ncclSum, nccl_communicator_, nccl_stream_);
    NCCLAllReduce<int64_t>(
      cuda_sum_of_gradients_hessians_buffer_.RawDataReadOnly(),
      cuda_sum_of_gradients_hessians_buffer_.RawData(),
      1, ncclInt64, ncclSum, nccl_communicator_, nccl_stream_);
    NCCLGroupEnd();
    CUDASUCCESS_OR_FATAL(cudaEventRecord(nccl_done_event_, nccl_stream_));
    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(stream_, nccl_done_event_, 0));
    CUDAInitSetValuesKernel<<<1, 1, 0, stream_>>>(
      lambda_l1, lambda_l2, max_delta_step,
      cuda_nccl_sum_buf_.RawDataReadOnly(),
      cuda_sum_of_gradients_buffer_.RawData(),
      cuda_sum_of_hessians_buffer_.RawData(),
      cuda_sum_of_gradients_hessians_buffer_.RawDataReadOnly(),
      num_used_indices,
      cuda_data_indices_in_leaf, cuda_hist_in_leaf, cuda_struct_.RawData());
  } else {
    // cuda_plan key pdl_level_chain: a programmatic dependent of the per-chunk sums launched just before
    LaunchLevelChainKernel(PdlLevelChainEnabled(), CUDAInitValuesKernel4, dim3(1), dim3(NUM_THREADS_PER_BLOCK_LEAF_SPLITS),
      0, stream_,
      lambda_l1, lambda_l2, max_delta_step,
      num_blocks_init_from_gradients_,
      cuda_sum_of_gradients_buffer_.RawData(),
      cuda_sum_of_hessians_buffer_.RawData(),
      cuda_sum_of_gradients_hessians_buffer_.RawData(),
      num_used_indices,
      cuda_data_indices_in_leaf,
      cuda_hist_in_leaf,
      cuda_struct_.RawData());
  }
  // callers read the root sums back with a synchronous D2H copy that blocks
  // until these legacy-default-stream kernels complete; no device sync needed
}

}  // namespace Falcata

#endif  // USE_CUDA
