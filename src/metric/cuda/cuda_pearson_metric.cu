/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_pearson_metric.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace Falcata {

namespace {

constexpr int kBlockSize = 256;
constexpr int64_t kMinRowsPerBlock = kBlockSize * 16;
constexpr int64_t kMaxBlocks = 2048;  // few enough for one block to add up

__device__ __forceinline__ double Prediction(const double score, const bool square) {
  return square ? copysign(score * score, score) : score;
}

/*! \brief Adds up one value per thread of a block, in a fixed order, and lets thread 0 store the total. */
__device__ __forceinline__ void StoreBlockTotal(const PearsonSums& mine, PearsonSums* shared, PearsonSums* out) {
  const int tid = static_cast<int>(threadIdx.x);
  shared[tid] = mine;
  for (int offset = kBlockSize / 2; offset > 0; offset /= 2) {
    __syncthreads();
    if (tid < offset) {
      shared[tid].Add(shared[tid + offset]);
    }
  }
  __syncthreads();
  if (tid == 0) {
    *out = shared[0];
  }
}

/*! \brief Each block sums one fixed range of rows in a fixed order, so repeated evaluations agree exactly. */
__global__ void PearsonSumsKernel(const double* __restrict__ scores, const label_t* __restrict__ labels,
                                  const label_t* __restrict__ weights, const int64_t num_data,
                                  const int64_t rows_per_block, const bool square, const data_size_t first_row,
                                  const double offset, const double scale, const double label_center,
                                  PearsonSums* __restrict__ block_sums) {
  __shared__ PearsonSums shared[kBlockSize];
  const int64_t begin = static_cast<int64_t>(blockIdx.x) * rows_per_block;
  const int64_t end = min(begin + rows_per_block, num_data);
  const double center = Prediction(scores[first_row], square) * scale + offset;
  PearsonSums sums{};
  for (int64_t i = begin + threadIdx.x; i < end; i += kBlockSize) {
    const double w = weights == nullptr ? 1.0 : static_cast<double>(weights[i]);
    if (w > 0.0) {  // the prediction may be infinite otherwise
      sums.Add(w, Prediction(scores[i], square) * scale - center, static_cast<double>(labels[i]) - label_center);
    }
  }
  StoreBlockTotal(sums, shared, block_sums + blockIdx.x);
}

/*! \brief One block adds up the sums of all blocks. */
__global__ void PearsonTotalKernel(const PearsonSums* __restrict__ block_sums, const int num_blocks,
                                   PearsonSums* __restrict__ total) {
  __shared__ PearsonSums shared[kBlockSize];
  PearsonSums sums{};
  for (int i = static_cast<int>(threadIdx.x); i < num_blocks; i += kBlockSize) {
    sums.Add(block_sums[i]);
  }
  StoreBlockTotal(sums, shared, total);
}

}  // namespace

CUDAPearsonMetric::CUDAPearsonMetric(const Config& config) : CUDAMetricInterface<PearsonMetric>(config) {}

std::vector<double> CUDAPearsonMetric::Eval(const double* score, const ObjectiveFunction* objective) const {
  if (!(label_squares_ > 0.0)) {
    return {0.0};
  }
  // reg_sqrt with the L1 and fair objectives has no device conversion of its own
  bool square = false;
  if (objective != nullptr) {
    if (objective->NeedConvertOutputCUDA()) {
      converted_scores_.ResizeDiscard(static_cast<size_t>(num_data_));
      score = objective->ConvertOutputCUDA(num_data_, score, converted_scores_.RawData());
    } else {
      square = objective->DescribeOutputTransform().kind == ObjectiveFunction::OutputTransformKind::kRegSqrt;
    }
  }
  const int64_t num_data = num_data_;
  const int64_t rows_per_block = std::max(kMinRowsPerBlock, (num_data + kMaxBlocks - 1) / kMaxBlocks);
  const int num_blocks = static_cast<int>((num_data + rows_per_block - 1) / rows_per_block);
  block_sums_.ResizeDiscard(static_cast<size_t>(num_blocks) + 1);  // the total comes last

  return EvalAbout([&](double offset, double scale) {
    PearsonSums* block_sums = block_sums_.RawData();
    PearsonSumsKernel<<<num_blocks, kBlockSize>>>(score, cuda_labels_, cuda_weights_, num_data, rows_per_block, square,
                                                  first_row_, offset, scale, label_center_, block_sums);
    PearsonTotalKernel<<<1, kBlockSize>>>(block_sums, num_blocks, block_sums + num_blocks);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    PearsonSums total;
    CopyFromCUDADeviceToHost<PearsonSums>(&total, block_sums + num_blocks, 1, __FILE__, __LINE__);
    return total;
  });
}

}  // namespace Falcata

#endif  // USE_CUDA
