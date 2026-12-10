/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_dart.hpp"

#include <Falcata/utils/log.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace Falcata {

namespace {

constexpr int kDartBlockSize = 256;

__global__ void DartPackFullLeafIdsKernel(
    const int* __restrict__ src_leaf_map,
    uint16_t* __restrict__ dst_leaf_ids,
    const data_size_t num_data) {
  const data_size_t row = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row < num_data) {
    dst_leaf_ids[row] = static_cast<uint16_t>(__ldg(src_leaf_map + row));
  }
}

__global__ void DartPackIndexedLeafIdsKernel(
    const data_size_t* __restrict__ indices,
    const data_size_t count,
    const int* __restrict__ src_leaf_map,
    uint16_t* __restrict__ dst_leaf_ids) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    const data_size_t row = __ldg(indices + i);
    dst_leaf_ids[row] = static_cast<uint16_t>(__ldg(src_leaf_map + row));
  }
}

__global__ void DartFusedAddScoresKernel(
    const uint16_t* __restrict__ all_leaf_ids,
    const data_size_t num_data,
    const int32_t* __restrict__ tree_slots,
    const int32_t* __restrict__ val_offsets,
    const double* __restrict__ packed_vals,
    const int num_trees,
    double* __restrict__ cuda_scores) {
  const data_size_t row = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= num_data) return;
  double delta = 0.0;
  for (int j = 0; j < num_trees; ++j) {
    const size_t slot = static_cast<size_t>(__ldg(tree_slots + j));
    const uint16_t leaf = __ldg(all_leaf_ids + slot * static_cast<size_t>(num_data) + row);
    delta += __ldg(packed_vals + __ldg(val_offsets + j) + leaf);
  }
  cuda_scores[row] += delta;
}

}  // namespace

void CUDADartLeafCache::Init(const data_size_t num_data, const size_t max_cache_bytes) {
  Reset();
  num_data_ = num_data;
  if (num_data_ <= 0 || max_cache_bytes == 0) {
    max_cached_trees_ = 0;
    return;
  }
  const size_t bytes_per_tree = static_cast<size_t>(num_data_) * sizeof(uint16_t);
  max_cached_trees_ = max_cache_bytes / bytes_per_tree;
}

void CUDADartLeafCache::Reset() {
  cached_.clear();
  allocated_trees_ = 0;
  d_leaf_ids_.reset();
  d_tmp_leaf_ids_.Clear();
}

bool CUDADartLeafCache::EnsureTreeCapacity(const int tree_idx, cudaStream_t stream) {
  if (tree_idx < 0 || static_cast<size_t>(tree_idx) >= max_cached_trees_) {
    return false;
  }
  const size_t need = static_cast<size_t>(tree_idx) + 1;
  if (cached_.size() < need) {
    cached_.resize(need, 0u);
  }
  if (need <= allocated_trees_) {
    return true;
  }
  size_t new_cap = std::max<size_t>(allocated_trees_ * 2, 64);
  if (new_cap < need) {
    new_cap = ((need + 63) / 64) * 64;
  }
  if (new_cap > max_cached_trees_) {
    new_cap = max_cached_trees_;
  }
  const size_t new_elems = new_cap * static_cast<size_t>(num_data_);
  std::unique_ptr<CUDAVector<uint16_t>> new_buf(new CUDAVector<uint16_t>(new_elems));
  if (allocated_trees_ > 0 && d_leaf_ids_ != nullptr) {
    const size_t old_elems = allocated_trees_ * static_cast<size_t>(num_data_);
    CopyFromCUDADeviceToCUDADeviceAsync<uint16_t>(
        new_buf->RawData(), d_leaf_ids_->RawDataReadOnly(), old_elems, stream, __FILE__, __LINE__);
  }
  if (stream != nullptr) {
    SynchronizeCUDAStream(stream, __FILE__, __LINE__);
  } else {
    SynchronizeCUDADevice(__FILE__, __LINE__);
  }
  d_leaf_ids_ = std::move(new_buf);
  allocated_trees_ = new_cap;
  return true;
}

bool CUDADartLeafCache::CaptureFromTrainingTree(
    const int tree_idx,
    const CUDATree* cuda_tree,
    const Dataset* data,
    const int* in_bag_leaf_map,
    const data_size_t* bag_indices,
    const data_size_t bag_cnt,
    cudaStream_t stream) {
  if (cuda_tree == nullptr || !CanCache(tree_idx, cuda_tree->num_leaves())) {
    return false;
  }
  if (!EnsureTreeCapacity(tree_idx, stream)) {
    return false;
  }
  uint16_t* dst = d_leaf_ids_->RawData() + static_cast<size_t>(tree_idx) * static_cast<size_t>(num_data_);
  if (cuda_tree->num_leaves() <= 1) {
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(dst, 0, static_cast<size_t>(num_data_) * sizeof(uint16_t), stream));
    cached_[static_cast<size_t>(tree_idx)] = 1u;
    return true;
  }
  if (in_bag_leaf_map != nullptr && (bag_indices == nullptr || bag_cnt == num_data_)) {
    const int blocks = std::max<int>(1, (num_data_ + kDartBlockSize - 1) / kDartBlockSize);
    DartPackFullLeafIdsKernel<<<blocks, kDartBlockSize, 0, stream>>>(in_bag_leaf_map, dst, num_data_);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    cached_[static_cast<size_t>(tree_idx)] = 1u;
    return true;
  }
  if (in_bag_leaf_map != nullptr && bag_indices != nullptr && bag_cnt > 0) {
    const int in_blocks = std::max<int>(1, (bag_cnt + kDartBlockSize - 1) / kDartBlockSize);
    DartPackIndexedLeafIdsKernel<<<in_blocks, kDartBlockSize, 0, stream>>>(
        bag_indices, bag_cnt, in_bag_leaf_map, dst);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    const data_size_t oob_cnt = num_data_ - bag_cnt;
    if (oob_cnt > 0) {
      if (d_tmp_leaf_ids_.Size() < static_cast<size_t>(num_data_)) {
        d_tmp_leaf_ids_.Resize(static_cast<size_t>(num_data_));
      }
      if (stream != nullptr) {
        SynchronizeCUDAStream(stream, __FILE__, __LINE__);
      }
      cuda_tree->LeafIndexOnDevice(data, bag_indices + bag_cnt, oob_cnt, d_tmp_leaf_ids_.RawData());
      if (stream != nullptr) {
        SynchronizeCUDADevice(__FILE__, __LINE__);
      }
      const int oob_blocks = std::max<int>(1, (oob_cnt + kDartBlockSize - 1) / kDartBlockSize);
      DartPackIndexedLeafIdsKernel<<<oob_blocks, kDartBlockSize, 0, stream>>>(
          bag_indices + bag_cnt, oob_cnt, d_tmp_leaf_ids_.RawDataReadOnly(), dst);
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
    }
    cached_[static_cast<size_t>(tree_idx)] = 1u;
    return true;
  }
  return CaptureFromTree(tree_idx, cuda_tree, data, stream);
}

bool CUDADartLeafCache::CaptureFromTree(
    const int tree_idx,
    const CUDATree* cuda_tree,
    const Dataset* data,
    cudaStream_t stream) {
  if (cuda_tree == nullptr || data == nullptr || !CanCache(tree_idx, cuda_tree->num_leaves())) {
    return false;
  }
  if (!EnsureTreeCapacity(tree_idx, stream)) {
    return false;
  }
  uint16_t* dst = d_leaf_ids_->RawData() + static_cast<size_t>(tree_idx) * static_cast<size_t>(num_data_);
  if (cuda_tree->num_leaves() <= 1) {
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(dst, 0, static_cast<size_t>(num_data_) * sizeof(uint16_t), stream));
    cached_[static_cast<size_t>(tree_idx)] = 1u;
    return true;
  }
  if (d_tmp_leaf_ids_.Size() < static_cast<size_t>(num_data_)) {
    d_tmp_leaf_ids_.Resize(static_cast<size_t>(num_data_));
  }
  if (stream != nullptr) {
    SynchronizeCUDAStream(stream, __FILE__, __LINE__);
  }
  cuda_tree->LeafIndexOnDevice(data, nullptr, num_data_, d_tmp_leaf_ids_.RawData());
  if (stream != nullptr) {
    SynchronizeCUDADevice(__FILE__, __LINE__);
  }
  const int blocks = std::max<int>(1, (num_data_ + kDartBlockSize - 1) / kDartBlockSize);
  DartPackFullLeafIdsKernel<<<blocks, kDartBlockSize, 0, stream>>>(
      d_tmp_leaf_ids_.RawDataReadOnly(), dst, num_data_);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  cached_[static_cast<size_t>(tree_idx)] = 1u;
  return true;
}

void CUDADartLeafCache::ApplyFusedScoreDelta(
    const std::vector<int>& tree_indices,
    const std::vector<const Tree*>& trees,
    double* cuda_scores,
    cudaStream_t stream) {
  const int k = static_cast<int>(tree_indices.size());
  if (k <= 0 || num_data_ <= 0 || cuda_scores == nullptr) {
    return;
  }
  std::vector<int32_t> h_slots(static_cast<size_t>(k));
  std::vector<int32_t> h_offsets(static_cast<size_t>(k));
  std::vector<double> h_vals;
  size_t total_leaves = 0;
  for (int j = 0; j < k; ++j) {
    total_leaves += static_cast<size_t>(trees[static_cast<size_t>(j)]->num_leaves());
  }
  h_vals.reserve(total_leaves);
  for (int j = 0; j < k; ++j) {
    h_slots[static_cast<size_t>(j)] = static_cast<int32_t>(tree_indices[static_cast<size_t>(j)]);
    h_offsets[static_cast<size_t>(j)] = static_cast<int32_t>(h_vals.size());
    const Tree* t = trees[static_cast<size_t>(j)];
    const int nl = t->num_leaves();
    for (int l = 0; l < nl; ++l) {
      h_vals.push_back(t->LeafOutput(l));
    }
  }
  if (d_batch_slots_.Size() < static_cast<size_t>(k)) {
    d_batch_slots_.Resize(static_cast<size_t>(k));
    d_batch_offsets_.Resize(static_cast<size_t>(k));
  }
  if (d_batch_vals_.Size() < h_vals.size()) {
    d_batch_vals_.Resize(h_vals.size());
  }
  if (stream != nullptr) {
    CopyFromHostToCUDADeviceAsync<int32_t>(
        d_batch_slots_.RawData(), h_slots.data(), static_cast<size_t>(k), stream, __FILE__, __LINE__);
    CopyFromHostToCUDADeviceAsync<int32_t>(
        d_batch_offsets_.RawData(), h_offsets.data(), static_cast<size_t>(k), stream, __FILE__, __LINE__);
    CopyFromHostToCUDADeviceAsync<double>(
        d_batch_vals_.RawData(), h_vals.data(), h_vals.size(), stream, __FILE__, __LINE__);
  } else {
    CopyFromHostToCUDADevice<int32_t>(d_batch_slots_.RawData(), h_slots.data(), static_cast<size_t>(k), __FILE__, __LINE__);
    CopyFromHostToCUDADevice<int32_t>(d_batch_offsets_.RawData(), h_offsets.data(), static_cast<size_t>(k), __FILE__, __LINE__);
    CopyFromHostToCUDADevice<double>(d_batch_vals_.RawData(), h_vals.data(), h_vals.size(), __FILE__, __LINE__);
  }
  const int blocks = std::max<int>(1, (num_data_ + kDartBlockSize - 1) / kDartBlockSize);
  DartFusedAddScoresKernel<<<blocks, kDartBlockSize, 0, stream>>>(
      d_leaf_ids_->RawDataReadOnly(),
      num_data_,
      d_batch_slots_.RawDataReadOnly(),
      d_batch_offsets_.RawDataReadOnly(),
      d_batch_vals_.RawDataReadOnly(),
      k,
      cuda_scores);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  if (stream != nullptr) {
    // Ensure async H2D from local stack vectors finishes before returning.
    SynchronizeCUDAStream(stream, __FILE__, __LINE__);
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
