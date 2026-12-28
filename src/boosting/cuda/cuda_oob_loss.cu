/*!
 * Copyright (c) 2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include "cuda_oob_loss.hpp"

#include <Falcata/cuda/cuda_algorithms.hpp>

#include <algorithm>
#include <vector>

namespace Falcata {

namespace {
constexpr int kThreads = 256;
constexpr int kRowsPerBlock = 1024;
constexpr int kMaxGridY = 65535;
}  // namespace

// one block per (row block, target); block_weight is written for the first target alone (the weights are per row)
template <bool ROW_WEIGHT>
__global__ void OOBLossBlockKernel(const PointwiseLoss loss, const label_t* label, const label_t* weight,
                                   const double* score, const data_size_t num_data, const data_size_t* rows,
                                   const data_size_t num_rows, const double positive_factor,
                                   const double negative_factor, const int* targets, const int num_targets,
                                   double* block_loss, double* block_weight) {
  __shared__ double shared[2][kThreads / WARPSIZE];
  for (int k = static_cast<int>(blockIdx.y); k < num_targets; k += static_cast<int>(gridDim.y)) {
    const size_t offset = static_cast<size_t>(targets[k]) * static_cast<size_t>(num_data);
    double loss_sum = 0.0;
    double weight_sum = 0.0;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock + threadIdx.x;
         i < (static_cast<int64_t>(blockIdx.x) + 1) * kRowsPerBlock && i < num_rows; i += kThreads) {
      const data_size_t row = rows[i];
      const double y = static_cast<double>(label[offset + row]);
      double w = 1.0;
      if (ROW_WEIGHT) {
        w = OOBLossInputs::RowWeight(weight == nullptr ? 1.0 : static_cast<double>(weight[row]), y, positive_factor,
                                     negative_factor);
        if (w == 0.0) {
          continue;
        }
        weight_sum += w;
      }
      const double value = loss.Value(score[offset + row], y, w);
      loss_sum += (ROW_WEIGHT && !loss.WeightInLoss()) ? w * value : value;
    }
    loss_sum = ShuffleReduceSum<double>(loss_sum, shared[0], kThreads);
    if (threadIdx.x == 0) {
      block_loss[static_cast<size_t>(k) * gridDim.x + blockIdx.x] = loss_sum;
    }
    if (ROW_WEIGHT && k == 0) {
      weight_sum = ShuffleReduceSum<double>(weight_sum, shared[1], kThreads);
      if (threadIdx.x == 0) {
        block_weight[blockIdx.x] = weight_sum;
      }
    }
  }
}

// adds up the row blocks of one plane per block
__global__ void OOBLossSumKernel(const double* block_sums, const int num_blocks, double* out) {
  __shared__ double shared[kThreads / WARPSIZE];
  const double* plane = block_sums + static_cast<size_t>(blockIdx.x) * num_blocks;
  double sum = 0.0;
  for (int i = static_cast<int>(threadIdx.x); i < num_blocks; i += kThreads) {
    sum += plane[i];
  }
  sum = ShuffleReduceSum<double>(sum, shared, kThreads);
  if (threadIdx.x == 0) {
    out[blockIdx.x] = sum;
  }
}

void CUDAOOBLoss::Launch(const OOBLossInputs& in, const bool after) {
  const int num_targets = static_cast<int>(in.targets.size());
  const int num_blocks = CUDABlockCount(in.num_rows, kRowsPerBlock);
  num_targets_ = in.targets.size();
  num_rows_ = in.num_rows;
  has_row_weight_ = in.HasRowWeight();
  if (num_targets == 0 || num_blocks == 0) {
    return;
  }
  if (host_targets_ != in.targets) {
    cuda_targets_.InitFromHostVector(in.targets);
    host_targets_ = in.targets;
  }
  const size_t plane = static_cast<size_t>(num_blocks);
  if (cuda_block_sums_.Size() < (num_targets_ + 1) * plane) {
    // the size of the bag varies: leave room, so the buffer is not allocated anew every few iterations
    cuda_block_sums_.Resize((num_targets_ + 1) * (plane + plane / 4 + 1));
  }
  if (cuda_sums_.Size() < 2 * num_targets_ + 1) {
    cuda_sums_.Resize(2 * num_targets_ + 1);
  }
  double* block_loss = cuda_block_sums_.RawData();
  double* block_weight = block_loss + num_targets_ * plane;
  const dim3 grid(static_cast<unsigned int>(num_blocks), static_cast<unsigned int>(std::min(num_targets, kMaxGridY)));
  if (has_row_weight_) {
    OOBLossBlockKernel<true><<<grid, kThreads>>>(
        in.loss, in.label, in.weight, in.score, in.num_data, in.rows, in.num_rows, in.positive_factor,
        in.negative_factor, cuda_targets_.RawData(), num_targets, block_loss, block_weight);
  } else {
    OOBLossBlockKernel<false><<<grid, kThreads>>>(
        in.loss, in.label, nullptr, in.score, in.num_data, in.rows, in.num_rows, 1.0, 1.0,
        cuda_targets_.RawData(), num_targets, block_loss, block_weight);
  }
  // the weights follow the losses, in the blocks and in the sums of the second measurement
  OOBLossSumKernel<<<num_targets + (after && has_row_weight_ ? 1 : 0), kThreads>>>(
      block_loss, num_blocks, cuda_sums_.RawData() + (after ? num_targets_ : 0));
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void CUDAOOBLoss::Read(std::vector<double>* before, std::vector<double>* after, double* weight_sum) {
  before->assign(num_targets_, 0.0);
  after->assign(num_targets_, 0.0);
  *weight_sum = 0.0;
  if (num_targets_ == 0 || num_rows_ == 0) {
    return;
  }
  std::vector<double> sums(2 * num_targets_ + (has_row_weight_ ? 1 : 0));
  CopyFromCUDADeviceToHost<double>(sums.data(), cuda_sums_.RawData(), sums.size(), __FILE__, __LINE__);
  std::copy(sums.begin(), sums.begin() + num_targets_, before->begin());
  std::copy(sums.begin() + num_targets_, sums.begin() + 2 * num_targets_, after->begin());
  *weight_sum = has_row_weight_ ? sums.back() : static_cast<double>(num_rows_);
}

}  // namespace Falcata

#endif  // USE_CUDA
