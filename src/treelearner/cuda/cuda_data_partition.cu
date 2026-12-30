/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 * Modifications Copyright(C) 2023 Advanced Micro Devices, Inc. All rights reserved.
 */

#ifdef USE_CUDA

#include "cuda_data_partition.hpp"
#include "cuda_device_levels.hpp"
#include "cuda_device_levels.cuh"

#include <Falcata/cuda/cuda_algorithms.hpp>
#include <Falcata/falcata_plan.h>
#include <Falcata/tree.h>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>

#include <algorithm>
#include <vector>

#include "cuda_pdl_launch.hpp"

namespace Falcata {

// A column stored two rows per byte (kNibbleColumnBitType). Indexing it looks
// like indexing an array, so the split kernels take a reader rather than an
// element pointer and work unchanged for both.
struct Bit1ColumnReader {
  const uint8_t* data;
  __device__ __forceinline__ uint8_t operator[](const data_size_t index) const {
    return static_cast<uint8_t>((data[index >> 3] >> (index & 7)) & 0x1);
  }
};

struct Bit2ColumnReader {
  const uint8_t* data;
  __device__ __forceinline__ uint8_t operator[](const data_size_t index) const {
    return static_cast<uint8_t>((data[index >> 2] >> ((index & 3) << 1)) & 0x3);
  }
};

struct NibbleColumnReader {
  const uint8_t* data;
  __device__ __forceinline__ uint8_t operator[](const data_size_t index) const {
    return static_cast<uint8_t>((data[index >> 1] >> ((index & 1) << 2)) & 0xf);
  }
};


// Number of thread blocks assigned to each leaf in RenewDiscretizedTreeLeavesKernel.
// Shallow trees have few leaves; with 1 block/leaf the reduction launches too few
// blocks to fill the GPU. 16 blocks/leaf saturates a large SM count while keeping
// per-leaf atomic contention bounded.
#define RENEW_BLOCKS_PER_LEAF (16)

__global__ void FillDataIndicesBeforeTrainKernel(const data_size_t num_data,
  data_size_t* data_indices, int* cuda_data_index_to_leaf_index) {
  PdlWaitForProducer();  // cuda_plan key pdl_level_chain: the kernel before it on the stream is complete and visible
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next kernel of the chain may get resident
  const unsigned int data_index = threadIdx.x + blockIdx.x * blockDim.x;
  if (data_index < num_data) {
    data_indices[data_index] = data_index;
    if (cuda_data_index_to_leaf_index != nullptr) {  // cuda_plan key leaf_map_no_zero: null where the store is dead
      cuda_data_index_to_leaf_index[data_index] = 0;
    }
  }
}

__global__ void FillDataIndexToLeafIndexKernel(
  const data_size_t num_data,
  const data_size_t* data_indices,
  int* data_index_to_leaf_index) {
  PdlWaitForProducer();  // cuda_plan key pdl_level_chain: the kernel before it on the stream is complete and visible
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next kernel of the chain may get resident
  const data_size_t data_index = static_cast<data_size_t>(threadIdx.x + blockIdx.x * blockDim.x);
  if (data_index < num_data) {
    data_index_to_leaf_index[data_indices[data_index]] = 0;
  }
}

void CUDADataPartition::LaunchFillDataIndicesBeforeTrain() {
  level_partition_pending_ = false;
  pending_device_level_role_undo_ = false;  // assignment replacement or repair consumes DL role ownership  // cuda_plan key final_map_only: the main array is rewritten below
  level_shared_gaps_valid_ = false;  // cuda_plan key gap_copy_once: writes outside the batched level apply
  leaf_gh_valid_ = false;
  const data_size_t num_data_in_root = root_num_data();
  const int num_blocks = (num_data_in_root + FILL_INDICES_BLOCK_SIZE_DATA_PARTITION - 1) / FILL_INDICES_BLOCK_SIZE_DATA_PARTITION;
  // cuda_plan key pdl_level_chain: a programmatic dependent of the kernel before it (the previous tree's score update)
  LaunchLevelChainKernel(PdlLevelChainEnabled(), FillDataIndicesBeforeTrainKernel, dim3(num_blocks),
    dim3(FILL_INDICES_BLOCK_SIZE_DATA_PARTITION), 0, exec_stream_, num_data_in_root, cuda_data_indices_.RawData(),
    leaf_map_zero_dead_ ? nullptr : cuda_data_index_to_leaf_index_.RawData());
}

// cuda_plan key tree_meta_batch: the tree start's leaf window init in one kernel, the bytes the three memsets, the
// two root-count copies (from the device count, or the host's bagged count) and the hist pool pointer upload wrote
__global__ void BeforeTrainLeafInitKernel(data_size_t* leaf_num_data, data_size_t* leaf_data_start,
                                          data_size_t* leaf_data_end, const int num_leaves,
                                          const data_size_t* root_count_device, const data_size_t root_count_host,
                                          hist_t** hist_pool, hist_t* hist) {
  PdlWaitForProducer();  // cuda_plan key pdl_level_chain: the kernel before it on the stream is complete and visible
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next kernel of the chain may get resident
  const data_size_t root_count = root_count_device != nullptr ? *root_count_device : root_count_host;
  for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < num_leaves;
       i += static_cast<int>(gridDim.x * blockDim.x)) {
    leaf_num_data[i] = i == 0 ? root_count : 0;
    leaf_data_start[i] = 0;
    leaf_data_end[i] = i == 0 ? root_count : 0;
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *hist_pool = hist;
  }
}

void CUDADataPartition::LaunchBeforeTrainLeafInit() {
  const int num_blocks = std::max(1, std::min(64, (num_leaves_ + 255) / 256));
  // cuda_plan key pdl_level_chain: a programmatic dependent of the kernel before it (the index fill)
  LaunchLevelChainKernel(PdlLevelChainEnabled(), BeforeTrainLeafInitKernel, dim3(num_blocks), dim3(256), 0, exec_stream_,
    cuda_leaf_num_data_.RawData(), cuda_leaf_data_start_.RawData(), cuda_leaf_data_end_.RawData(), num_leaves_,
    use_bagging_ ? nullptr : cuda_num_data_.RawDataReadOnly(), num_used_indices_, cuda_hist_pool_.RawData(),
    cuda_hist_);
}

void CUDADataPartition::LaunchFillDataIndexToLeafIndex() {
  const data_size_t num_data_in_root = root_num_data();
  if (num_data_in_root <= 0) {
    return;
  }
  const int num_blocks = (num_data_in_root + FILL_INDICES_BLOCK_SIZE_DATA_PARTITION - 1) / FILL_INDICES_BLOCK_SIZE_DATA_PARTITION;
  // cuda_plan key pdl_level_chain: a programmatic dependent of the kernel before it (the bagged subset's scatter or
  // the gradients)
  LaunchLevelChainKernel(PdlLevelChainEnabled(), FillDataIndexToLeafIndexKernel, dim3(num_blocks),
    dim3(FILL_INDICES_BLOCK_SIZE_DATA_PARTITION), 0, exec_stream_, num_data_in_root, cuda_data_indices_.RawData(),
    cuda_data_index_to_leaf_index_.RawData());
}

__device__ __forceinline__ void PrepareOffsetAt(const unsigned int block_x,
  const data_size_t num_data_in_leaf, uint16_t* block_to_left_offset,
  data_size_t* block_to_left_offset_buffer, data_size_t* block_to_right_offset_buffer,
  const uint16_t thread_to_left_offset_cnt, uint16_t* shared_mem_buffer) {
  const unsigned int threadIdx_x = threadIdx.x;
  const unsigned int blockDim_x = blockDim.x;
  const uint16_t thread_to_left_offset = ShufflePrefixSum<uint16_t>(thread_to_left_offset_cnt, shared_mem_buffer);
  const data_size_t num_data_in_block = (block_x + 1) * blockDim_x <= num_data_in_leaf ? static_cast<data_size_t>(blockDim_x) :
    num_data_in_leaf - static_cast<data_size_t>(block_x * blockDim_x);
  if (static_cast<data_size_t>(threadIdx_x) < num_data_in_block) {
    block_to_left_offset[threadIdx_x] = thread_to_left_offset;
  }
  if (threadIdx_x == blockDim_x - 1) {
    if (num_data_in_block > 0) {
      const data_size_t data_to_left = static_cast<data_size_t>(thread_to_left_offset);
      block_to_left_offset_buffer[block_x + 1] = data_to_left;
      block_to_right_offset_buffer[block_x + 1] = num_data_in_block - data_to_left;
    } else {
      block_to_left_offset_buffer[block_x + 1] = 0;
      block_to_right_offset_buffer[block_x + 1] = 0;
    }
  }
}

__device__ __forceinline__ void PrepareOffset(const data_size_t num_data_in_leaf, uint16_t* block_to_left_offset,
  data_size_t* block_to_left_offset_buffer, data_size_t* block_to_right_offset_buffer,
  const uint16_t thread_to_left_offset_cnt, uint16_t* shared_mem_buffer) {
  PrepareOffsetAt(blockIdx.x, num_data_in_leaf, block_to_left_offset,
    block_to_left_offset_buffer, block_to_right_offset_buffer,
    thread_to_left_offset_cnt, shared_mem_buffer);
}

template <typename T>
__device__ bool CUDAFindInBitset(const uint32_t* bits, int n, T pos) {
  int i1 = pos / 32;
  if (i1 >= n) {
    return false;
  }
  int i2 = pos % 32;
  return (bits[i1] >> i2) & 1;
}



#define UpdateDataIndexToLeafIndexKernel_PARAMS \
  const BIN_TYPE column_data, \
  const data_size_t num_data_in_leaf, \
  const data_size_t* data_indices_in_leaf, \
  const uint32_t th, \
  const uint32_t t_zero_bin, \
  const uint32_t max_bin, \
  const uint32_t min_bin, \
  const int left_leaf_index, \
  const int right_leaf_index, \
  const int default_leaf_index, \
  const int missing_default_leaf_index

#define UpdateDataIndexToLeafIndex_ARGS \
  column_data, \
  num_data_in_leaf, \
  data_indices_in_leaf, th, \
  t_zero_bin, \
  max_bin, \
  min_bin, \
  left_leaf_index, \
  right_leaf_index, \
  default_leaf_index, \
  missing_default_leaf_index

namespace {
// Uniform per-launch bitflags replacing the 7-boolean template matrix (128x
// reduction: 1,024 numerical kernels -> 8 kernels across 4 BIN_TYPEs x 2
// kernels). The flag tests are launch-uniform and add no warp divergence,
// matching HybridGenBitVectorDecision below.
constexpr uint8_t kLegacySplitMinIsMax      = 1u << 0;
constexpr uint8_t kLegacySplitMissingIsZero = 1u << 1;
constexpr uint8_t kLegacySplitMissingIsNa   = 1u << 2;
constexpr uint8_t kLegacySplitMfbIsZero     = 1u << 3;
constexpr uint8_t kLegacySplitMfbIsNa       = 1u << 4;
constexpr uint8_t kLegacySplitMaxToLeft     = 1u << 5;
constexpr uint8_t kLegacySplitUseMinBin     = 1u << 6;
}  // namespace

template <typename BIN_TYPE>
__global__ void UpdateDataIndexToLeafIndexKernel(
  UpdateDataIndexToLeafIndexKernel_PARAMS,
  const uint8_t split_flags,
  int* cuda_data_index_to_leaf_index) {
  const unsigned int local_data_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (local_data_index < num_data_in_leaf) {
    const unsigned int global_data_index = data_indices_in_leaf[local_data_index];
    const uint32_t bin = static_cast<uint32_t>(column_data[global_data_index]);
    const bool min_is_max      = (split_flags & kLegacySplitMinIsMax) != 0;
    const bool missing_is_zero = (split_flags & kLegacySplitMissingIsZero) != 0;
    const bool missing_is_na   = (split_flags & kLegacySplitMissingIsNa) != 0;
    const bool mfb_is_zero     = (split_flags & kLegacySplitMfbIsZero) != 0;
    const bool mfb_is_na       = (split_flags & kLegacySplitMfbIsNa) != 0;
    const bool max_to_left     = (split_flags & kLegacySplitMaxToLeft) != 0;
    const bool use_min_bin     = (split_flags & kLegacySplitUseMinBin) != 0;
    if (!min_is_max) {
      if ((missing_is_zero && !mfb_is_zero && bin == t_zero_bin) ||
          (missing_is_na && !mfb_is_na && bin == max_bin)) {
        cuda_data_index_to_leaf_index[global_data_index] = missing_default_leaf_index;
      } else if ((use_min_bin && (bin < min_bin || bin > max_bin)) ||
                 (!use_min_bin && bin == 0)) {
        if ((missing_is_na && mfb_is_na) || (missing_is_zero && mfb_is_zero)) {
          cuda_data_index_to_leaf_index[global_data_index] = missing_default_leaf_index;
        } else {
          cuda_data_index_to_leaf_index[global_data_index] = default_leaf_index;
        }
      } else if (bin > th) {
        cuda_data_index_to_leaf_index[global_data_index] = right_leaf_index;
      } else {
        cuda_data_index_to_leaf_index[global_data_index] = left_leaf_index;
      }
    } else {
      if (missing_is_zero && !mfb_is_zero && bin == t_zero_bin) {
        cuda_data_index_to_leaf_index[global_data_index] = missing_default_leaf_index;
      } else if (bin != max_bin) {
        if ((missing_is_na && mfb_is_na) || (missing_is_zero && mfb_is_zero)) {
          cuda_data_index_to_leaf_index[global_data_index] = missing_default_leaf_index;
        } else {
          cuda_data_index_to_leaf_index[global_data_index] = default_leaf_index;
        }
      } else {
        if (missing_is_na && !mfb_is_na) {
          cuda_data_index_to_leaf_index[global_data_index] = missing_default_leaf_index;
        } else {
          if (!max_to_left) {
            cuda_data_index_to_leaf_index[global_data_index] = right_leaf_index;
          } else {
            cuda_data_index_to_leaf_index[global_data_index] = left_leaf_index;
          }
        }
      }
    }
  }
}

template <typename BIN_TYPE>
void CUDADataPartition::LaunchUpdateDataIndexToLeafIndexKernel(
  UpdateDataIndexToLeafIndexKernel_PARAMS,
  const uint8_t split_flags) {
  UpdateDataIndexToLeafIndexKernel<BIN_TYPE>
    <<<grid_dim_, block_dim_, 0, cuda_streams_[3]>>>(
      UpdateDataIndexToLeafIndex_ARGS,
      split_flags,
      cuda_data_index_to_leaf_index_.RawData());
}

#define GenDataToLeftBitVectorKernel_PARAMS \
  const BIN_TYPE column_data, \
  const data_size_t num_data_in_leaf, \
  const data_size_t* data_indices_in_leaf, \
  const uint32_t th, \
  const uint32_t t_zero_bin, \
  const uint32_t max_bin, \
  const uint32_t min_bin, \
  const uint8_t split_default_to_left, \
  const uint8_t split_missing_default_to_left

#define GenBitVector_ARGS \
  column_data, \
  num_data_in_leaf, \
  data_indices_in_leaf, \
  th, \
  t_zero_bin, \
  max_bin, \
  min_bin, \
  split_default_to_left,  \
  split_missing_default_to_left

template <typename BIN_TYPE>
__global__ void GenDataToLeftBitVectorKernel(
  GenDataToLeftBitVectorKernel_PARAMS,
  const uint8_t split_flags,
  uint16_t* block_to_left_offset,
  data_size_t* block_to_left_offset_buffer,
  data_size_t* block_to_right_offset_buffer) {
  __shared__ uint16_t shared_mem_buffer[WARPSIZE];
  uint16_t thread_to_left_offset_cnt = 0;
  const unsigned int local_data_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (local_data_index < num_data_in_leaf) {
    const unsigned int global_data_index = data_indices_in_leaf[local_data_index];
    const uint32_t bin = static_cast<uint32_t>(column_data[global_data_index]);
    const bool min_is_max      = (split_flags & kLegacySplitMinIsMax) != 0;
    const bool missing_is_zero = (split_flags & kLegacySplitMissingIsZero) != 0;
    const bool missing_is_na   = (split_flags & kLegacySplitMissingIsNa) != 0;
    const bool mfb_is_zero     = (split_flags & kLegacySplitMfbIsZero) != 0;
    const bool mfb_is_na       = (split_flags & kLegacySplitMfbIsNa) != 0;
    const bool max_to_left     = (split_flags & kLegacySplitMaxToLeft) != 0;
    const bool use_min_bin     = (split_flags & kLegacySplitUseMinBin) != 0;
    if (!min_is_max) {
      if ((missing_is_zero && !mfb_is_zero && bin == t_zero_bin) ||
          (missing_is_na && !mfb_is_na && bin == max_bin)) {
        thread_to_left_offset_cnt = split_missing_default_to_left;
      } else if ((use_min_bin && (bin < min_bin || bin > max_bin)) ||
                 (!use_min_bin && bin == 0)) {
        if ((missing_is_na && mfb_is_na) || (missing_is_zero && mfb_is_zero)) {
          thread_to_left_offset_cnt = split_missing_default_to_left;
        } else {
          thread_to_left_offset_cnt = split_default_to_left;
        }
      } else if (bin <= th) {
        thread_to_left_offset_cnt = 1;
      }
    } else {
      if (missing_is_zero && !mfb_is_zero && bin == t_zero_bin) {
        thread_to_left_offset_cnt = split_missing_default_to_left;
      } else if (bin != max_bin) {
        if ((missing_is_na && mfb_is_na) || (missing_is_zero && mfb_is_zero)) {
          thread_to_left_offset_cnt = split_missing_default_to_left;
        } else {
          thread_to_left_offset_cnt = split_default_to_left;
        }
      } else {
        if (missing_is_na && !mfb_is_na) {
          thread_to_left_offset_cnt = split_missing_default_to_left;
        } else if (max_to_left) {
          thread_to_left_offset_cnt = 1;
        }
      }
    }
  }
  __syncthreads();
  PrepareOffset(num_data_in_leaf, block_to_left_offset + blockIdx.x * blockDim.x, block_to_left_offset_buffer, block_to_right_offset_buffer,
    thread_to_left_offset_cnt, shared_mem_buffer);
}

template <typename BIN_TYPE>
void CUDADataPartition::LaunchGenDataToLeftBitVectorKernelInner(
  GenDataToLeftBitVectorKernel_PARAMS,
  const uint8_t split_flags) {
  GenDataToLeftBitVectorKernel<BIN_TYPE>
    <<<grid_dim_, block_dim_, 0, cuda_streams_[0]>>>(
      GenBitVector_ARGS,
      split_flags,
      cuda_block_to_left_offset_.RawData(),
      cuda_block_data_to_left_offset_.RawData(),
      cuda_block_data_to_right_offset_.RawData());
}

void CUDADataPartition::LaunchGenDataToLeftBitVectorKernel(
  const data_size_t num_data_in_leaf,
  const int split_feature_index,
  const uint32_t split_threshold,
  const uint8_t split_default_left,
  const data_size_t leaf_data_start,
  const int left_leaf_index,
  const int right_leaf_index) {
  const bool missing_is_zero = static_cast<bool>(cuda_column_data_->feature_missing_is_zero(split_feature_index));
  const bool missing_is_na = static_cast<bool>(cuda_column_data_->feature_missing_is_na(split_feature_index));
  const bool mfb_is_zero = static_cast<bool>(cuda_column_data_->feature_mfb_is_zero(split_feature_index));
  const bool mfb_is_na = static_cast<bool>(cuda_column_data_->feature_mfb_is_na(split_feature_index));
  const bool is_single_feature_in_column = is_single_feature_in_column_[split_feature_index];
  const uint32_t default_bin = cuda_column_data_->feature_default_bin(split_feature_index);
  const uint32_t most_freq_bin = cuda_column_data_->feature_most_freq_bin(split_feature_index);
  const uint32_t min_bin = is_single_feature_in_column ? 1 : cuda_column_data_->feature_min_bin(split_feature_index);
  const uint32_t max_bin = cuda_column_data_->feature_max_bin(split_feature_index);
  uint32_t th = split_threshold + min_bin;
  uint32_t t_zero_bin = min_bin + default_bin;
  if (most_freq_bin == 0) {
    --th;
    --t_zero_bin;
  }
  uint8_t split_default_to_left = 0;
  uint8_t split_missing_default_to_left = 0;
  int default_leaf_index = right_leaf_index;
  int missing_default_leaf_index = right_leaf_index;
  if (most_freq_bin <= split_threshold) {
    split_default_to_left = 1;
    default_leaf_index = left_leaf_index;
  }
  if (missing_is_zero || missing_is_na) {
    if (split_default_left) {
      split_missing_default_to_left = 1;
      missing_default_leaf_index = left_leaf_index;
    }
  }
  const int column_index = cuda_column_data_->feature_to_column(split_feature_index);
  const uint8_t bit_type = cuda_column_data_->column_bit_type(column_index);

  const bool max_bin_to_left = (max_bin <= th);
  const uint8_t split_flags =
      static_cast<uint8_t>(
          (min_bin >= max_bin ? kLegacySplitMinIsMax : 0u) |
          (missing_is_zero ? kLegacySplitMissingIsZero : 0u) |
          (missing_is_na ? kLegacySplitMissingIsNa : 0u) |
          (mfb_is_zero ? kLegacySplitMfbIsZero : 0u) |
          (mfb_is_na ? kLegacySplitMfbIsNa : 0u) |
          (max_bin_to_left ? kLegacySplitMaxToLeft : 0u) |
          (!is_single_feature_in_column ? kLegacySplitUseMinBin : 0u));

  const data_size_t* data_indices_in_leaf = cuda_data_indices_.RawData() + leaf_data_start;
  const void* column_data_pointer = cuda_column_data_->GetColumnData(column_index);

  if (bit_type == kBit1ColumnBitType) {
    const Bit1ColumnReader column_data{reinterpret_cast<const uint8_t*>(column_data_pointer)};
    LaunchGenDataToLeftBitVectorKernelInner<Bit1ColumnReader>(GenBitVector_ARGS, split_flags);
    LaunchUpdateDataIndexToLeafIndexKernel<Bit1ColumnReader>(UpdateDataIndexToLeafIndex_ARGS, split_flags);
  } else if (bit_type == kBit2ColumnBitType) {
    const Bit2ColumnReader column_data{reinterpret_cast<const uint8_t*>(column_data_pointer)};
    LaunchGenDataToLeftBitVectorKernelInner<Bit2ColumnReader>(GenBitVector_ARGS, split_flags);
    LaunchUpdateDataIndexToLeafIndexKernel<Bit2ColumnReader>(UpdateDataIndexToLeafIndex_ARGS, split_flags);
  } else if (bit_type == kNibbleColumnBitType) {
    // two rows per byte: hand the kernels a reader instead of a pointer
    const NibbleColumnReader column_data{reinterpret_cast<const uint8_t*>(column_data_pointer)};
    LaunchGenDataToLeftBitVectorKernelInner<NibbleColumnReader>(GenBitVector_ARGS, split_flags);
    LaunchUpdateDataIndexToLeafIndexKernel<NibbleColumnReader>(UpdateDataIndexToLeafIndex_ARGS, split_flags);
  } else if (bit_type == kSparse8ColumnBitType) {
    const CUDASparseColumnReader<uint8_t> column_data{reinterpret_cast<const uint8_t*>(column_data_pointer)};
    LaunchGenDataToLeftBitVectorKernelInner<CUDASparseColumnReader<uint8_t>>(GenBitVector_ARGS, split_flags);
    LaunchUpdateDataIndexToLeafIndexKernel<CUDASparseColumnReader<uint8_t>>(UpdateDataIndexToLeafIndex_ARGS, split_flags);
  } else if (bit_type == kSparse16ColumnBitType) {
    const CUDASparseColumnReader<uint16_t> column_data{reinterpret_cast<const uint8_t*>(column_data_pointer)};
    LaunchGenDataToLeftBitVectorKernelInner<CUDASparseColumnReader<uint16_t>>(GenBitVector_ARGS, split_flags);
    LaunchUpdateDataIndexToLeafIndexKernel<CUDASparseColumnReader<uint16_t>>(UpdateDataIndexToLeafIndex_ARGS, split_flags);
  } else if (bit_type == kSparse32ColumnBitType) {
    const CUDASparseColumnReader<uint32_t> column_data{reinterpret_cast<const uint8_t*>(column_data_pointer)};
    LaunchGenDataToLeftBitVectorKernelInner<CUDASparseColumnReader<uint32_t>>(GenBitVector_ARGS, split_flags);
    LaunchUpdateDataIndexToLeafIndexKernel<CUDASparseColumnReader<uint32_t>>(UpdateDataIndexToLeafIndex_ARGS, split_flags);
  } else if (bit_type == 8) {
    const uint8_t* column_data = reinterpret_cast<const uint8_t*>(column_data_pointer);
    LaunchGenDataToLeftBitVectorKernelInner<const uint8_t*>(GenBitVector_ARGS, split_flags);
    LaunchUpdateDataIndexToLeafIndexKernel<const uint8_t*>(UpdateDataIndexToLeafIndex_ARGS, split_flags);
  } else if (bit_type == 16) {
    const uint16_t* column_data = reinterpret_cast<const uint16_t*>(column_data_pointer);
    LaunchGenDataToLeftBitVectorKernelInner<const uint16_t*>(GenBitVector_ARGS, split_flags);
    LaunchUpdateDataIndexToLeafIndexKernel<const uint16_t*>(UpdateDataIndexToLeafIndex_ARGS, split_flags);
  } else if (bit_type == 32) {
    const uint32_t* column_data = reinterpret_cast<const uint32_t*>(column_data_pointer);
    LaunchGenDataToLeftBitVectorKernelInner<const uint32_t*>(GenBitVector_ARGS, split_flags);
    LaunchUpdateDataIndexToLeafIndexKernel<const uint32_t*>(UpdateDataIndexToLeafIndex_ARGS, split_flags);
  }
}

#undef UpdateDataIndexToLeafIndexKernel_PARAMS
#undef UpdateDataIndexToLeafIndex_ARGS
#undef GenDataToLeftBitVectorKernel_PARAMS
#undef GenBitVector_ARGS

template <typename BIN_TYPE, bool USE_MIN_BIN>
__global__ void UpdateDataIndexToLeafIndexKernel_Categorical(
  const data_size_t num_data_in_leaf, const data_size_t* data_indices_in_leaf,
  const uint32_t* bitset, const int bitset_len, const BIN_TYPE column_data,
  // values from feature
  const uint32_t max_bin, const uint32_t min_bin, const int8_t mfb_offset,
  const uint32_t most_freq_bin,
  int* cuda_data_index_to_leaf_index, const int left_leaf_index, const int right_leaf_index) {
  const unsigned int local_data_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (local_data_index < num_data_in_leaf) {
    const unsigned int global_data_index = data_indices_in_leaf[local_data_index];
    const uint32_t bin = static_cast<uint32_t>(column_data[global_data_index]);
    if ((USE_MIN_BIN && (bin < min_bin || bin > max_bin)) || (!USE_MIN_BIN && bin == 0)) {
      const bool default_to_left =
          most_freq_bin > 0 && CUDAFindInBitset(bitset, bitset_len, most_freq_bin);
      cuda_data_index_to_leaf_index[global_data_index] =
          default_to_left ? left_leaf_index : right_leaf_index;
    } else if (CUDAFindInBitset(bitset, bitset_len, bin - min_bin + mfb_offset)) {
      cuda_data_index_to_leaf_index[global_data_index] = left_leaf_index;
    } else {
      cuda_data_index_to_leaf_index[global_data_index] = right_leaf_index;
    }
  }
}

// for categorical features
template <typename BIN_TYPE, bool USE_MIN_BIN>
__global__ void GenDataToLeftBitVectorKernel_Categorical(
  const data_size_t num_data_in_leaf, const data_size_t* data_indices_in_leaf,
  const uint32_t* bitset, int bitset_len, const BIN_TYPE column_data,
  // values from feature
  const uint32_t max_bin, const uint32_t min_bin, const int8_t mfb_offset,
  const uint32_t most_freq_bin,
  uint16_t* block_to_left_offset,
  data_size_t* block_to_left_offset_buffer, data_size_t* block_to_right_offset_buffer) {
  __shared__ uint16_t shared_mem_buffer[WARPSIZE];
  uint16_t thread_to_left_offset_cnt = 0;
  const unsigned int local_data_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (local_data_index < num_data_in_leaf) {
    const unsigned int global_data_index = data_indices_in_leaf[local_data_index];
    const uint32_t bin = static_cast<uint32_t>(column_data[global_data_index]);
    if ((USE_MIN_BIN && (bin < min_bin || bin > max_bin)) || (!USE_MIN_BIN && bin == 0)) {
      if (most_freq_bin > 0 && CUDAFindInBitset(bitset, bitset_len, most_freq_bin)) {
        thread_to_left_offset_cnt = 1;
      }
    } else if (CUDAFindInBitset(bitset, bitset_len, bin - min_bin + mfb_offset)) {
      thread_to_left_offset_cnt = 1;
    }
  }
  __syncthreads();
  PrepareOffset(num_data_in_leaf, block_to_left_offset + blockIdx.x * blockDim.x, block_to_left_offset_buffer, block_to_right_offset_buffer,
    thread_to_left_offset_cnt, shared_mem_buffer);
}

#define GenBitVector_Categorical_ARGS \
  num_data_in_leaf, data_indices_in_leaf, \
  bitset, bitset_len, \
  column_data, max_bin, min_bin, mfb_offset, most_freq_bin, \
  cuda_block_to_left_offset_.RawData(), cuda_block_data_to_left_offset_.RawData(), cuda_block_data_to_right_offset_.RawData()

#define UpdateDataIndexToLeafIndex_Categorical_ARGS \
  num_data_in_leaf, data_indices_in_leaf, \
  bitset, bitset_len, \
  column_data, max_bin, min_bin, mfb_offset, most_freq_bin, \
  cuda_data_index_to_leaf_index_.RawData(), left_leaf_index, right_leaf_index

void CUDADataPartition::LaunchGenDataToLeftBitVectorCategoricalKernel(
  const data_size_t num_data_in_leaf,
  const int split_feature_index,
  const uint32_t* bitset,
  const int bitset_len,
  const uint8_t split_default_left,
  const data_size_t leaf_data_start,
  const int left_leaf_index,
  const int right_leaf_index) {
  const data_size_t* data_indices_in_leaf = cuda_data_indices_.RawData() + leaf_data_start;
  const int column_index = cuda_column_data_->feature_to_column(split_feature_index);
  const uint8_t bit_type = cuda_column_data_->column_bit_type(column_index);
  const bool is_single_feature_in_column = is_single_feature_in_column_[split_feature_index];
  const uint32_t min_bin = is_single_feature_in_column ? 1 : cuda_column_data_->feature_min_bin(split_feature_index);
  const uint32_t max_bin = cuda_column_data_->feature_max_bin(split_feature_index);
  const uint32_t most_freq_bin = cuda_column_data_->feature_most_freq_bin(split_feature_index);
  const void* column_data_pointer = cuda_column_data_->GetColumnData(column_index);
  const int8_t mfb_offset = static_cast<int8_t>(most_freq_bin == 0);
  if (bit_type == kBit1ColumnBitType) {
    const Bit1ColumnReader column_data{reinterpret_cast<const uint8_t*>(column_data_pointer)};
    if (is_single_feature_in_column) {
      GenDataToLeftBitVectorKernel_Categorical<Bit1ColumnReader, false><<<grid_dim_, block_dim_, 0, cuda_streams_[0]>>>(GenBitVector_Categorical_ARGS);
      UpdateDataIndexToLeafIndexKernel_Categorical<Bit1ColumnReader, false><<<grid_dim_, block_dim_, 0, cuda_streams_[3]>>>(UpdateDataIndexToLeafIndex_Categorical_ARGS);
    } else {
      GenDataToLeftBitVectorKernel_Categorical<Bit1ColumnReader, true><<<grid_dim_, block_dim_, 0, cuda_streams_[0]>>>(GenBitVector_Categorical_ARGS);
      UpdateDataIndexToLeafIndexKernel_Categorical<Bit1ColumnReader, true><<<grid_dim_, block_dim_, 0, cuda_streams_[3]>>>(UpdateDataIndexToLeafIndex_Categorical_ARGS);
    }
  } else if (bit_type == kBit2ColumnBitType) {
    const Bit2ColumnReader column_data{reinterpret_cast<const uint8_t*>(column_data_pointer)};
    if (is_single_feature_in_column) {
      GenDataToLeftBitVectorKernel_Categorical<Bit2ColumnReader, false><<<grid_dim_, block_dim_, 0, cuda_streams_[0]>>>(GenBitVector_Categorical_ARGS);
      UpdateDataIndexToLeafIndexKernel_Categorical<Bit2ColumnReader, false><<<grid_dim_, block_dim_, 0, cuda_streams_[3]>>>(UpdateDataIndexToLeafIndex_Categorical_ARGS);
    } else {
      GenDataToLeftBitVectorKernel_Categorical<Bit2ColumnReader, true><<<grid_dim_, block_dim_, 0, cuda_streams_[0]>>>(GenBitVector_Categorical_ARGS);
      UpdateDataIndexToLeafIndexKernel_Categorical<Bit2ColumnReader, true><<<grid_dim_, block_dim_, 0, cuda_streams_[3]>>>(UpdateDataIndexToLeafIndex_Categorical_ARGS);
    }
  } else if (bit_type == kNibbleColumnBitType) {
    const NibbleColumnReader column_data{reinterpret_cast<const uint8_t*>(column_data_pointer)};
    if (is_single_feature_in_column) {
      GenDataToLeftBitVectorKernel_Categorical<NibbleColumnReader, false><<<grid_dim_, block_dim_, 0, cuda_streams_[0]>>>(GenBitVector_Categorical_ARGS);
      UpdateDataIndexToLeafIndexKernel_Categorical<NibbleColumnReader, false><<<grid_dim_, block_dim_, 0, cuda_streams_[3]>>>(UpdateDataIndexToLeafIndex_Categorical_ARGS);
    } else {
      GenDataToLeftBitVectorKernel_Categorical<NibbleColumnReader, true><<<grid_dim_, block_dim_, 0, cuda_streams_[0]>>>(GenBitVector_Categorical_ARGS);
      UpdateDataIndexToLeafIndexKernel_Categorical<NibbleColumnReader, true><<<grid_dim_, block_dim_, 0, cuda_streams_[3]>>>(UpdateDataIndexToLeafIndex_Categorical_ARGS);
    }
  } else if (bit_type == kSparse8ColumnBitType) {
    const CUDASparseColumnReader<uint8_t> column_data{reinterpret_cast<const uint8_t*>(column_data_pointer)};
    if (is_single_feature_in_column) {
      GenDataToLeftBitVectorKernel_Categorical<CUDASparseColumnReader<uint8_t>, false><<<grid_dim_, block_dim_, 0, cuda_streams_[0]>>>(GenBitVector_Categorical_ARGS);
      UpdateDataIndexToLeafIndexKernel_Categorical<CUDASparseColumnReader<uint8_t>, false><<<grid_dim_, block_dim_, 0, cuda_streams_[3]>>>(UpdateDataIndexToLeafIndex_Categorical_ARGS);
    } else {
      GenDataToLeftBitVectorKernel_Categorical<CUDASparseColumnReader<uint8_t>, true><<<grid_dim_, block_dim_, 0, cuda_streams_[0]>>>(GenBitVector_Categorical_ARGS);
      UpdateDataIndexToLeafIndexKernel_Categorical<CUDASparseColumnReader<uint8_t>, true><<<grid_dim_, block_dim_, 0, cuda_streams_[3]>>>(UpdateDataIndexToLeafIndex_Categorical_ARGS);
    }
  } else if (bit_type == kSparse16ColumnBitType) {
    const CUDASparseColumnReader<uint16_t> column_data{reinterpret_cast<const uint8_t*>(column_data_pointer)};
    if (is_single_feature_in_column) {
      GenDataToLeftBitVectorKernel_Categorical<CUDASparseColumnReader<uint16_t>, false><<<grid_dim_, block_dim_, 0, cuda_streams_[0]>>>(GenBitVector_Categorical_ARGS);
      UpdateDataIndexToLeafIndexKernel_Categorical<CUDASparseColumnReader<uint16_t>, false><<<grid_dim_, block_dim_, 0, cuda_streams_[3]>>>(UpdateDataIndexToLeafIndex_Categorical_ARGS);
    } else {
      GenDataToLeftBitVectorKernel_Categorical<CUDASparseColumnReader<uint16_t>, true><<<grid_dim_, block_dim_, 0, cuda_streams_[0]>>>(GenBitVector_Categorical_ARGS);
      UpdateDataIndexToLeafIndexKernel_Categorical<CUDASparseColumnReader<uint16_t>, true><<<grid_dim_, block_dim_, 0, cuda_streams_[3]>>>(UpdateDataIndexToLeafIndex_Categorical_ARGS);
    }
  } else if (bit_type == kSparse32ColumnBitType) {
    const CUDASparseColumnReader<uint32_t> column_data{reinterpret_cast<const uint8_t*>(column_data_pointer)};
    if (is_single_feature_in_column) {
      GenDataToLeftBitVectorKernel_Categorical<CUDASparseColumnReader<uint32_t>, false><<<grid_dim_, block_dim_, 0, cuda_streams_[0]>>>(GenBitVector_Categorical_ARGS);
      UpdateDataIndexToLeafIndexKernel_Categorical<CUDASparseColumnReader<uint32_t>, false><<<grid_dim_, block_dim_, 0, cuda_streams_[3]>>>(UpdateDataIndexToLeafIndex_Categorical_ARGS);
    } else {
      GenDataToLeftBitVectorKernel_Categorical<CUDASparseColumnReader<uint32_t>, true><<<grid_dim_, block_dim_, 0, cuda_streams_[0]>>>(GenBitVector_Categorical_ARGS);
      UpdateDataIndexToLeafIndexKernel_Categorical<CUDASparseColumnReader<uint32_t>, true><<<grid_dim_, block_dim_, 0, cuda_streams_[3]>>>(UpdateDataIndexToLeafIndex_Categorical_ARGS);
    }
  } else if (bit_type == 8) {
    const uint8_t* column_data = reinterpret_cast<const uint8_t*>(column_data_pointer);
    if (is_single_feature_in_column) {
      GenDataToLeftBitVectorKernel_Categorical<const uint8_t*, false><<<grid_dim_, block_dim_, 0, cuda_streams_[0]>>>(GenBitVector_Categorical_ARGS);
      UpdateDataIndexToLeafIndexKernel_Categorical<const uint8_t*, false><<<grid_dim_, block_dim_, 0, cuda_streams_[3]>>>(UpdateDataIndexToLeafIndex_Categorical_ARGS);
    } else {
      GenDataToLeftBitVectorKernel_Categorical<const uint8_t*, true><<<grid_dim_, block_dim_, 0, cuda_streams_[0]>>>(GenBitVector_Categorical_ARGS);
      UpdateDataIndexToLeafIndexKernel_Categorical<const uint8_t*, true><<<grid_dim_, block_dim_, 0, cuda_streams_[3]>>>(UpdateDataIndexToLeafIndex_Categorical_ARGS);
    }
  } else if (bit_type == 16) {
    const uint16_t* column_data = reinterpret_cast<const uint16_t*>(column_data_pointer);
    if (is_single_feature_in_column) {
      GenDataToLeftBitVectorKernel_Categorical<const uint16_t*, false><<<grid_dim_, block_dim_, 0, cuda_streams_[0]>>>(GenBitVector_Categorical_ARGS);
      UpdateDataIndexToLeafIndexKernel_Categorical<const uint16_t*, false><<<grid_dim_, block_dim_, 0, cuda_streams_[3]>>>(UpdateDataIndexToLeafIndex_Categorical_ARGS);
    } else {
      GenDataToLeftBitVectorKernel_Categorical<const uint16_t*, true><<<grid_dim_, block_dim_, 0, cuda_streams_[0]>>>(GenBitVector_Categorical_ARGS);
      UpdateDataIndexToLeafIndexKernel_Categorical<const uint16_t*, true><<<grid_dim_, block_dim_, 0, cuda_streams_[3]>>>(UpdateDataIndexToLeafIndex_Categorical_ARGS);
    }
  } else if (bit_type == 32) {
    const uint32_t* column_data = reinterpret_cast<const uint32_t*>(column_data_pointer);
    if (is_single_feature_in_column) {
      GenDataToLeftBitVectorKernel_Categorical<const uint32_t*, false><<<grid_dim_, block_dim_, 0, cuda_streams_[0]>>>(GenBitVector_Categorical_ARGS);
      UpdateDataIndexToLeafIndexKernel_Categorical<const uint32_t*, false><<<grid_dim_, block_dim_, 0, cuda_streams_[3]>>>(UpdateDataIndexToLeafIndex_Categorical_ARGS);
    } else {
      GenDataToLeftBitVectorKernel_Categorical<const uint32_t*, true><<<grid_dim_, block_dim_, 0, cuda_streams_[0]>>>(GenBitVector_Categorical_ARGS);
      UpdateDataIndexToLeafIndexKernel_Categorical<const uint32_t*, true><<<grid_dim_, block_dim_, 0, cuda_streams_[3]>>>(UpdateDataIndexToLeafIndex_Categorical_ARGS);
    }
  }
}

#undef GenBitVector_Categorical_ARGS
#undef UpdateDataIndexToLeafIndex_Categorical_ARGS

__global__ void AggregateBlockOffsetKernel0(
  const int left_leaf_index,
  const int right_leaf_index,
  data_size_t* block_to_left_offset_buffer,
  data_size_t* block_to_right_offset_buffer, data_size_t* cuda_leaf_data_start,
  data_size_t* cuda_leaf_data_end, data_size_t* cuda_leaf_num_data, const data_size_t* cuda_data_indices,
  const data_size_t num_blocks) {
  __shared__ uint32_t shared_mem_buffer[WARPSIZE];
  __shared__ uint32_t to_left_total_count;
  const data_size_t num_data_in_leaf = cuda_leaf_num_data[left_leaf_index];
  const unsigned int blockDim_x = blockDim.x;
  const unsigned int threadIdx_x = threadIdx.x;
  const data_size_t num_blocks_plus_1 = num_blocks + 1;
  const uint32_t num_blocks_per_thread = (num_blocks_plus_1 + blockDim_x - 1) / blockDim_x;
  const uint32_t remain = num_blocks_plus_1 - ((num_blocks_per_thread - 1) * blockDim_x);
  const uint32_t remain_offset = remain * num_blocks_per_thread;
  uint32_t thread_start_block_index = 0;
  uint32_t thread_end_block_index = 0;
  if (threadIdx_x < remain) {
    thread_start_block_index = threadIdx_x * num_blocks_per_thread;
    thread_end_block_index = min(thread_start_block_index + num_blocks_per_thread, num_blocks_plus_1);
  } else {
    thread_start_block_index = remain_offset + (num_blocks_per_thread - 1) * (threadIdx_x - remain);
    thread_end_block_index = min(thread_start_block_index + num_blocks_per_thread - 1, num_blocks_plus_1);
  }
  if (threadIdx.x == 0) {
    block_to_right_offset_buffer[0] = 0;
  }
  __syncthreads();
  for (uint32_t block_index = thread_start_block_index + 1; block_index < thread_end_block_index; ++block_index) {
    block_to_left_offset_buffer[block_index] += block_to_left_offset_buffer[block_index - 1];
    block_to_right_offset_buffer[block_index] += block_to_right_offset_buffer[block_index - 1];
  }
  __syncthreads();
  uint32_t block_to_left_offset = 0;
  uint32_t block_to_right_offset = 0;
  if (thread_start_block_index < thread_end_block_index && thread_start_block_index > 1) {
    block_to_left_offset = block_to_left_offset_buffer[thread_start_block_index - 1];
    block_to_right_offset = block_to_right_offset_buffer[thread_start_block_index - 1];
  }
  block_to_left_offset = ShufflePrefixSum<uint32_t>(block_to_left_offset, shared_mem_buffer);
  __syncthreads();
  block_to_right_offset = ShufflePrefixSum<uint32_t>(block_to_right_offset, shared_mem_buffer);
  if (threadIdx_x == blockDim_x - 1) {
    to_left_total_count = block_to_left_offset + block_to_left_offset_buffer[num_blocks];
  }
  __syncthreads();
  const uint32_t to_left_thread_block_offset = block_to_left_offset;
  const uint32_t to_right_thread_block_offset = block_to_right_offset + to_left_total_count;
  for (uint32_t block_index = thread_start_block_index; block_index < thread_end_block_index; ++block_index) {
    block_to_left_offset_buffer[block_index] += to_left_thread_block_offset;
    block_to_right_offset_buffer[block_index] += to_right_thread_block_offset;
  }
  __syncthreads();
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    const data_size_t old_leaf_data_end = cuda_leaf_data_end[left_leaf_index];
    cuda_leaf_data_end[left_leaf_index] = cuda_leaf_data_start[left_leaf_index] + static_cast<data_size_t>(to_left_total_count);
    cuda_leaf_num_data[left_leaf_index] = static_cast<data_size_t>(to_left_total_count);
    cuda_leaf_data_start[right_leaf_index] = cuda_leaf_data_end[left_leaf_index];
    cuda_leaf_data_end[right_leaf_index] = old_leaf_data_end;
    cuda_leaf_num_data[right_leaf_index] = num_data_in_leaf - static_cast<data_size_t>(to_left_total_count);
  }
}

__global__ void AggregateBlockOffsetKernel1(
  const int left_leaf_index,
  const int right_leaf_index,
  data_size_t* block_to_left_offset_buffer,
  data_size_t* block_to_right_offset_buffer, data_size_t* cuda_leaf_data_start,
  data_size_t* cuda_leaf_data_end, data_size_t* cuda_leaf_num_data, const data_size_t* cuda_data_indices,
  const data_size_t num_blocks) {
  __shared__ uint32_t shared_mem_buffer[WARPSIZE];
  __shared__ uint32_t to_left_total_count;
  const data_size_t num_data_in_leaf = cuda_leaf_num_data[left_leaf_index];
  const unsigned int threadIdx_x = threadIdx.x;
  uint32_t block_to_left_offset = 0;
  uint32_t block_to_right_offset = 0;
  if (threadIdx_x < static_cast<unsigned int>(num_blocks)) {
    block_to_left_offset = block_to_left_offset_buffer[threadIdx_x + 1];
    block_to_right_offset = block_to_right_offset_buffer[threadIdx_x + 1];
  }
  block_to_left_offset = ShufflePrefixSum<uint32_t>(block_to_left_offset, shared_mem_buffer);
  __syncthreads();
  block_to_right_offset = ShufflePrefixSum<uint32_t>(block_to_right_offset, shared_mem_buffer);
  if (threadIdx.x == blockDim.x - 1) {
    to_left_total_count = block_to_left_offset;
  }
  __syncthreads();
  if (threadIdx_x < static_cast<unsigned int>(num_blocks)) {
    block_to_left_offset_buffer[threadIdx_x + 1] = block_to_left_offset;
    block_to_right_offset_buffer[threadIdx_x + 1] = block_to_right_offset + to_left_total_count;
  }
  if (threadIdx_x == 0) {
    block_to_right_offset_buffer[0] = to_left_total_count;
  }
  __syncthreads();
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    const data_size_t old_leaf_data_end = cuda_leaf_data_end[left_leaf_index];
    cuda_leaf_data_end[left_leaf_index] = cuda_leaf_data_start[left_leaf_index] + static_cast<data_size_t>(to_left_total_count);
    cuda_leaf_num_data[left_leaf_index] = static_cast<data_size_t>(to_left_total_count);
    cuda_leaf_data_start[right_leaf_index] = cuda_leaf_data_end[left_leaf_index];
    cuda_leaf_data_end[right_leaf_index] = old_leaf_data_end;
    cuda_leaf_num_data[right_leaf_index] = num_data_in_leaf - static_cast<data_size_t>(to_left_total_count);
  }
}

// NOTE: this template parameter selects the multi-GPU (NCCL) partition path at
// compile time. It is deliberately NOT named `USE_NCCL`: the build macro of that
// name (added by the USE_NCCL cmake option) would be preprocessor-substituted
// into the parameter, breaking compilation on NCCL-enabled builds.
template <bool USE_NCCL_REDUCE, bool USE_GRAD_DISCRETIZED>
__device__ __forceinline__ void WriteSplitTreeStructure(
  const unsigned int global_thread_index,
  const int left_leaf_index, const int right_leaf_index,
  data_size_t* cuda_leaf_data_start, data_size_t* cuda_leaf_num_data,
  const data_size_t* cuda_data_indices, const data_size_t* cuda_data_indices_main,
  const bool point_structs_at_main, const CUDASplitInfo* best_split_info,
  CUDALeafSplitsStruct* smaller_leaf_splits, CUDALeafSplitsStruct* larger_leaf_splits,
  const int num_total_bin, hist_t* cuda_hist, hist_t** cuda_hist_pool,
  double* cuda_leaf_output, int* cuda_split_info_buffer,
  const int32_t* out_leaf_gh = nullptr) {
  const unsigned int to_left_total_cnt = cuda_leaf_num_data[left_leaf_index];
  double* cuda_split_info_buffer_for_hessians = reinterpret_cast<double*>(cuda_split_info_buffer + 8);
  if (global_thread_index == 0) {
    cuda_leaf_output[left_leaf_index] = best_split_info->left_value;
  } else if (global_thread_index == 1) {
    cuda_leaf_output[right_leaf_index] = best_split_info->right_value;
  } else if (global_thread_index == 2) {
    cuda_split_info_buffer[0] = left_leaf_index;
  } else if (global_thread_index == 3) {
    cuda_split_info_buffer[1] = cuda_leaf_num_data[left_leaf_index];
  } else if (global_thread_index == 4) {
    cuda_split_info_buffer[2] = cuda_leaf_data_start[left_leaf_index];
  } else if (global_thread_index == 5) {
    cuda_split_info_buffer[3] = right_leaf_index;
  } else if (global_thread_index == 6) {
    cuda_split_info_buffer[4] = cuda_leaf_num_data[right_leaf_index];
  } else if (global_thread_index == 7) {
    cuda_split_info_buffer[5] = cuda_leaf_data_start[right_leaf_index];
  } else if (global_thread_index == 8) {
    cuda_split_info_buffer_for_hessians[0] = best_split_info->left_sum_hessians;
    cuda_split_info_buffer_for_hessians[2] = best_split_info->left_sum_gradients;
  } else if (global_thread_index == 9) {
    cuda_split_info_buffer_for_hessians[1] = best_split_info->right_sum_hessians;
    cuda_split_info_buffer_for_hessians[3] = best_split_info->right_sum_gradients;
  } else if (global_thread_index == 10 && USE_NCCL_REDUCE) {
    // Slots 16/17 are the GLOBAL child counts the host reads back into
    // global_num_data_in_leaf_. Nothing used to write them: the buffer is
    // reused across splits and never cleared, so every rank read stale
    // garbage -- independently. That desynchronised both the smaller/larger
    // choice below (ranks then all-reduce DIFFERENT leaves) and the
    // min_data_in_leaf validity gates (one rank stops growing while the other
    // continues), which is exactly how 2-GPU training deadlocked.
    // best_split_info's counts come from the ALL-REDUCED histogram, so they
    // are already global and identical on every rank.
    cuda_split_info_buffer[16] = best_split_info->left_count;
    cuda_split_info_buffer[17] = best_split_info->right_count;
  }

  // Read the counts from the split info directly rather than through the
  // buffer: the writes above land in another thread, and there is no barrier
  // between them and this read.
  bool left_is_smaller = USE_NCCL_REDUCE ?
    best_split_info->left_count < best_split_info->right_count :
    cuda_leaf_num_data[left_leaf_index] < cuda_leaf_num_data[right_leaf_index];

  if (left_is_smaller) {
    if (global_thread_index == 0) {
      hist_t* parent_hist_ptr = cuda_hist_pool[left_leaf_index];
      cuda_hist_pool[right_leaf_index] = parent_hist_ptr;
      // Histogram slots are allocated at a 2 * num_total_bin stride per leaf (see the
      // cuda_hist_ size num_total_bin * 2 * num_leaves and the right-is-smaller branch
      // below, which always uses 2 * right_leaf_index * num_total_bin). The discretized
      // path here previously used a 1x stride (right_leaf_index * num_total_bin), so a
      // left-is-smaller child could be handed a slot that collides with an existing
      // 2x-strided leaf -- its histogram then accumulated on top of that leaf's data,
      // producing phantom splits and exploded leaf outputs under use_quantized_grad.
      // Use the same 2x stride here for consistency.
      cuda_hist_pool[left_leaf_index] = cuda_hist + 2 * right_leaf_index * num_total_bin;
      smaller_leaf_splits->hist_in_leaf = cuda_hist_pool[left_leaf_index];
      larger_leaf_splits->hist_in_leaf = cuda_hist_pool[right_leaf_index];
    } else if (global_thread_index == 1) {
      smaller_leaf_splits->sum_of_gradients = best_split_info->left_sum_gradients;
      if (USE_GRAD_DISCRETIZED) {
        // The discretized best-split finder uses the int64 packed gradient/hessian
        // sum as the leaf total; it must be refreshed on split or the child inherits
        // the parent's total and the finder scores phantom (parent-remainder) splits.
        smaller_leaf_splits->sum_of_gradients_hessians = best_split_info->left_sum_of_gradients_hessians;
      }
    } else if (global_thread_index == 2) {
      smaller_leaf_splits->sum_of_hessians = best_split_info->left_sum_hessians;
    } else if (global_thread_index == 3) {
      smaller_leaf_splits->num_data_in_leaf = to_left_total_cnt;
    } else if (global_thread_index == 4) {
      smaller_leaf_splits->gain = best_split_info->left_gain;
    } else if (global_thread_index == 5) {
      smaller_leaf_splits->leaf_value = best_split_info->left_value;
    } else if (global_thread_index == 6) {
      const data_size_t left_start = cuda_leaf_data_start[left_leaf_index];
      smaller_leaf_splits->data_indices_in_leaf = point_structs_at_main ?
        cuda_data_indices_main + left_start : cuda_data_indices;
      smaller_leaf_splits->leaf_gh_in_leaf = (point_structs_at_main && out_leaf_gh != nullptr) ?
        out_leaf_gh + left_start : nullptr;
    } else if (global_thread_index == 7) {
      larger_leaf_splits->leaf_index = right_leaf_index;
    } else if (global_thread_index == 8) {
      larger_leaf_splits->sum_of_gradients = best_split_info->right_sum_gradients;
      if (USE_GRAD_DISCRETIZED) {
        larger_leaf_splits->sum_of_gradients_hessians = best_split_info->right_sum_of_gradients_hessians;
      }
    } else if (global_thread_index == 9) {
      larger_leaf_splits->sum_of_hessians = best_split_info->right_sum_hessians;
    } else if (global_thread_index == 10) {
      larger_leaf_splits->num_data_in_leaf = cuda_leaf_num_data[right_leaf_index];
    } else if (global_thread_index == 11) {
      larger_leaf_splits->gain = best_split_info->right_gain;
    } else if (global_thread_index == 12) {
      larger_leaf_splits->leaf_value = best_split_info->right_value;
    } else if (global_thread_index == 13) {
      const data_size_t right_start = cuda_leaf_data_start[right_leaf_index];
      larger_leaf_splits->data_indices_in_leaf = point_structs_at_main ?
        cuda_data_indices_main + right_start : cuda_data_indices + cuda_leaf_num_data[left_leaf_index];
      larger_leaf_splits->leaf_gh_in_leaf = (point_structs_at_main && out_leaf_gh != nullptr) ?
        out_leaf_gh + right_start : nullptr;
    } else if (global_thread_index == 14) {
      cuda_split_info_buffer[6] = left_leaf_index;
    } else if (global_thread_index == 15) {
      cuda_split_info_buffer[7] = right_leaf_index;
    } else if (global_thread_index == 16) {
      smaller_leaf_splits->leaf_index = left_leaf_index;
    }
  } else {
    if (global_thread_index == 0) {
      larger_leaf_splits->leaf_index = left_leaf_index;
    } else if (global_thread_index == 1) {
      larger_leaf_splits->sum_of_gradients = best_split_info->left_sum_gradients;
      if (USE_GRAD_DISCRETIZED) {
        larger_leaf_splits->sum_of_gradients_hessians = best_split_info->left_sum_of_gradients_hessians;
      }
    } else if (global_thread_index == 2) {
      larger_leaf_splits->sum_of_hessians = best_split_info->left_sum_hessians;
    } else if (global_thread_index == 3) {
      larger_leaf_splits->num_data_in_leaf = to_left_total_cnt;
    } else if (global_thread_index == 4) {
      larger_leaf_splits->gain = best_split_info->left_gain;
    } else if (global_thread_index == 5) {
      larger_leaf_splits->leaf_value = best_split_info->left_value;
    } else if (global_thread_index == 6) {
      const data_size_t left_start = cuda_leaf_data_start[left_leaf_index];
      larger_leaf_splits->data_indices_in_leaf = point_structs_at_main ?
        cuda_data_indices_main + left_start : cuda_data_indices;
      larger_leaf_splits->leaf_gh_in_leaf = (point_structs_at_main && out_leaf_gh != nullptr) ?
        out_leaf_gh + left_start : nullptr;
    } else if (global_thread_index == 7) {
      smaller_leaf_splits->leaf_index = right_leaf_index;
    } else if (global_thread_index == 8) {
      smaller_leaf_splits->sum_of_gradients = best_split_info->right_sum_gradients;
      if (USE_GRAD_DISCRETIZED) {
        smaller_leaf_splits->sum_of_gradients_hessians = best_split_info->right_sum_of_gradients_hessians;
      }
    } else if (global_thread_index == 9) {
      smaller_leaf_splits->sum_of_hessians = best_split_info->right_sum_hessians;
    } else if (global_thread_index == 10) {
      smaller_leaf_splits->num_data_in_leaf = cuda_leaf_num_data[right_leaf_index];
    } else if (global_thread_index == 11) {
      smaller_leaf_splits->gain = best_split_info->right_gain;
    } else if (global_thread_index == 12) {
      smaller_leaf_splits->leaf_value = best_split_info->right_value;
    } else if (global_thread_index == 13) {
      const data_size_t right_start = cuda_leaf_data_start[right_leaf_index];
      smaller_leaf_splits->data_indices_in_leaf = point_structs_at_main ?
        cuda_data_indices_main + right_start : cuda_data_indices + cuda_leaf_num_data[left_leaf_index];
      smaller_leaf_splits->leaf_gh_in_leaf = (point_structs_at_main && out_leaf_gh != nullptr) ?
        out_leaf_gh + right_start : nullptr;
    } else if (global_thread_index == 14) {
      cuda_hist_pool[right_leaf_index] = cuda_hist + 2 * right_leaf_index * num_total_bin;
      smaller_leaf_splits->hist_in_leaf = cuda_hist_pool[right_leaf_index];
    } else if (global_thread_index == 15) {
      larger_leaf_splits->hist_in_leaf = cuda_hist_pool[left_leaf_index];
    } else if (global_thread_index == 16) {
      cuda_split_info_buffer[6] = right_leaf_index;
    } else if (global_thread_index == 17) {
      cuda_split_info_buffer[7] = left_leaf_index;
    }
  }
}

template <bool USE_NCCL_REDUCE, bool USE_GRAD_DISCRETIZED>
__global__ void SplitTreeStructureKernel(const int left_leaf_index,
  const int right_leaf_index,
  data_size_t* block_to_left_offset_buffer,
  data_size_t* block_to_right_offset_buffer, data_size_t* cuda_leaf_data_start,
  data_size_t* cuda_leaf_data_end, data_size_t* cuda_leaf_num_data, const data_size_t* cuda_data_indices,
  const data_size_t* cuda_data_indices_main,
  const bool point_structs_at_main,
  const CUDASplitInfo* best_split_info,
  // for leaf splits information update
  CUDALeafSplitsStruct* smaller_leaf_splits,
  CUDALeafSplitsStruct* larger_leaf_splits,
  const int num_total_bin,
  hist_t* cuda_hist, hist_t** cuda_hist_pool,
  double* cuda_leaf_output,
  int* cuda_split_info_buffer) {
  WriteSplitTreeStructure<USE_NCCL_REDUCE, USE_GRAD_DISCRETIZED>(
    blockIdx.x * blockDim.x + threadIdx.x, left_leaf_index, right_leaf_index,
    cuda_leaf_data_start, cuda_leaf_num_data, cuda_data_indices, cuda_data_indices_main,
    point_structs_at_main, best_split_info, smaller_leaf_splits, larger_leaf_splits,
    num_total_bin, cuda_hist, cuda_hist_pool, cuda_leaf_output, cuda_split_info_buffer);
}

__global__ void SplitInnerKernel(const int left_leaf_index, const int right_leaf_index,
  const data_size_t* cuda_leaf_data_start, const data_size_t* cuda_leaf_num_data,
  const data_size_t* cuda_data_indices,
  const data_size_t* block_to_left_offset_buffer, const data_size_t* block_to_right_offset_buffer,
  const uint16_t* block_to_left_offset, data_size_t* out_data_indices_in_leaf) {
  const data_size_t leaf_num_data_offset = cuda_leaf_data_start[left_leaf_index];
  const data_size_t num_data_in_leaf = cuda_leaf_num_data[left_leaf_index] + cuda_leaf_num_data[right_leaf_index];
  const unsigned int threadIdx_x = threadIdx.x;
  const unsigned int blockDim_x = blockDim.x;
  const unsigned int global_thread_index = blockIdx.x * blockDim_x + threadIdx_x;
  const data_size_t* cuda_data_indices_in_leaf = cuda_data_indices + leaf_num_data_offset;
  const uint16_t* block_to_left_offset_ptr = block_to_left_offset + blockIdx.x * blockDim_x;
  const uint32_t to_right_block_offset = block_to_right_offset_buffer[blockIdx.x];
  const uint32_t to_left_block_offset = block_to_left_offset_buffer[blockIdx.x];
  data_size_t* left_out_data_indices_in_leaf = out_data_indices_in_leaf + to_left_block_offset;
  data_size_t* right_out_data_indices_in_leaf = out_data_indices_in_leaf + to_right_block_offset;
  if (static_cast<data_size_t>(global_thread_index) < num_data_in_leaf) {
    const uint32_t thread_to_left_offset = (threadIdx_x == 0 ? 0 : block_to_left_offset_ptr[threadIdx_x - 1]);
    const bool to_left = block_to_left_offset_ptr[threadIdx_x] > thread_to_left_offset;
    if (to_left) {
      left_out_data_indices_in_leaf[thread_to_left_offset] = cuda_data_indices_in_leaf[global_thread_index];
    } else {
      const uint32_t thread_to_right_offset = threadIdx.x - thread_to_left_offset;
      right_out_data_indices_in_leaf[thread_to_right_offset] = cuda_data_indices_in_leaf[global_thread_index];
    }
  }
}

__global__ void CopyDataIndicesKernel(
  const data_size_t num_data_in_leaf,
  const data_size_t* out_data_indices_in_leaf,
  data_size_t* cuda_data_indices) {
  const unsigned int threadIdx_x = threadIdx.x;
  const unsigned int global_thread_index = blockIdx.x * blockDim.x + threadIdx_x;
  if (global_thread_index < num_data_in_leaf) {
    cuda_data_indices[global_thread_index] = out_data_indices_in_leaf[global_thread_index];
  }
}

void CUDADataPartition::LaunchSplitInnerKernel(
  const data_size_t num_data_in_leaf,
  const CUDASplitInfo* best_split_info,
  const int left_leaf_index,
  const int right_leaf_index,
  // for leaf splits information update
  CUDALeafSplitsStruct* smaller_leaf_splits,
  CUDALeafSplitsStruct* larger_leaf_splits,
  data_size_t* left_leaf_num_data_ref,
  data_size_t* right_leaf_num_data_ref,
  data_size_t* left_leaf_start_ref,
  data_size_t* right_leaf_start_ref,
  double* left_leaf_sum_of_hessians_ref,
  double* right_leaf_sum_of_hessians_ref,
  double* left_leaf_sum_of_gradients_ref,
  double* right_leaf_sum_of_gradients_ref,
  data_size_t* global_left_leaf_num_data,
  data_size_t* global_right_leaf_num_data) {
  EnsureLevelPartitioned();  // cuda_plan key final_map_only
  level_shared_gaps_valid_ = false;  // cuda_plan key gap_copy_once: writes outside the batched level apply
  leaf_gh_valid_ = false;
  int num_blocks_final_ref = grid_dim_ - 1;
  int num_blocks_final_aligned = 1;
  while (num_blocks_final_ref > 0) {
    num_blocks_final_aligned <<= 1;
    num_blocks_final_ref >>= 1;
  }
  global_timer.Start("CUDADataPartition::AggregateBlockOffsetKernel");

  if (grid_dim_ > AGGREGATE_BLOCK_SIZE_DATA_PARTITION) {
    AggregateBlockOffsetKernel0<<<1, AGGREGATE_BLOCK_SIZE_DATA_PARTITION, 0, cuda_streams_[0]>>>(
      left_leaf_index,
      right_leaf_index,
      cuda_block_data_to_left_offset_.RawData(),
      cuda_block_data_to_right_offset_.RawData(), cuda_leaf_data_start_.RawData(), cuda_leaf_data_end_.RawData(),
      cuda_leaf_num_data_.RawData(), cuda_data_indices_.RawData(),
      grid_dim_);
  } else {
    AggregateBlockOffsetKernel1<<<1, num_blocks_final_aligned, 0, cuda_streams_[0]>>>(
      left_leaf_index,
      right_leaf_index,
      cuda_block_data_to_left_offset_.RawData(),
      cuda_block_data_to_right_offset_.RawData(), cuda_leaf_data_start_.RawData(), cuda_leaf_data_end_.RawData(),
      cuda_leaf_num_data_.RawData(), cuda_data_indices_.RawData(),
      grid_dim_);
  }
  // AggregateBlockOffsetKernel, the NCCL reduces and SplitInnerKernel below all run on cuda_streams_[0], so they are
  // ordered without host round trips; the copy below waits for the split tree structure kernel.
  global_timer.Stop("CUDADataPartition::AggregateBlockOffsetKernel");

  if (grid_dim_ > 0) {
    global_timer.Start("CUDADataPartition::SplitInnerKernel");
    SplitInnerKernel<<<grid_dim_, block_dim_, 0, cuda_streams_[0]>>>(
      left_leaf_index, right_leaf_index, cuda_leaf_data_start_.RawData(), cuda_leaf_num_data_.RawData(), cuda_data_indices_.RawData(),
      cuda_block_data_to_left_offset_.RawData(), cuda_block_data_to_right_offset_.RawData(), cuda_block_to_left_offset_.RawData(),
      cuda_out_data_indices_in_leaf_.RawData());
    global_timer.Stop("CUDADataPartition::SplitInnerKernel");
  }

  global_timer.Start("CUDADataPartition::SplitTreeStructureKernel");

  int* split_info_ptr = cuda_split_info_buffer_.RawData();
#define SPLIT_TREE_ARGS \
  left_leaf_index, right_leaf_index, \
  cuda_block_data_to_left_offset_.RawData(), \
  cuda_block_data_to_right_offset_.RawData(), cuda_leaf_data_start_.RawData(), cuda_leaf_data_end_.RawData(), \
  cuda_leaf_num_data_.RawData(), cuda_out_data_indices_in_leaf_.RawData(), \
  cuda_data_indices_.RawData(), \
  /*point_structs_at_main=*/false, \
  best_split_info, \
  smaller_leaf_splits, \
  larger_leaf_splits, \
  num_total_bin_, \
  cuda_hist_, \
  cuda_hist_pool_.RawData(), \
  cuda_leaf_output_.RawData(), split_info_ptr

  if (nccl_communicator_ != nullptr) {
    if (use_quantized_grad_) {
      SplitTreeStructureKernel<true, true><<<4, 5, 0, cuda_streams_[0]>>>(SPLIT_TREE_ARGS);
    } else {
      SplitTreeStructureKernel<true, false><<<4, 5, 0, cuda_streams_[0]>>>(SPLIT_TREE_ARGS);
    }
  } else {
    if (use_quantized_grad_) {
      SplitTreeStructureKernel<false, true><<<4, 5, 0, cuda_streams_[0]>>>(SPLIT_TREE_ARGS);
    } else {
      SplitTreeStructureKernel<false, false><<<4, 5, 0, cuda_streams_[0]>>>(SPLIT_TREE_ARGS);
    }
  }

#undef SPLIT_TREE_ARGS
  global_timer.Stop("CUDADataPartition::SplitTreeStructureKernel");
  std::vector<int> cpu_split_info_buffer(18);
  const double* cpu_sum_hessians_info = reinterpret_cast<const double*>(cpu_split_info_buffer.data() + 8);
  global_timer.Start("CUDADataPartition::CopyFromCUDADeviceToHostAsync");
  CopyFromCUDADeviceToHostAsync<int>(cpu_split_info_buffer.data(), cuda_split_info_buffer_.RawData(), 18, cuda_streams_[0], __FILE__, __LINE__);
  SynchronizeCUDADevice(__FILE__, __LINE__);
  global_timer.Stop("CUDADataPartition::CopyFromCUDADeviceToHostAsync");
  const data_size_t left_leaf_num_data = cpu_split_info_buffer[1];
  const data_size_t left_leaf_data_start = cpu_split_info_buffer[2];
  const data_size_t right_leaf_num_data = cpu_split_info_buffer[4];
  global_timer.Start("CUDADataPartition::CopyDataIndicesKernel");
  if (grid_dim_ > 0) {
    CopyDataIndicesKernel<<<grid_dim_, block_dim_, 0, cuda_streams_[2]>>>(
      left_leaf_num_data + right_leaf_num_data, cuda_out_data_indices_in_leaf_.RawData(), cuda_data_indices_.RawData() + left_leaf_data_start);
    CUDASUCCESS_OR_FATAL(cudaEventRecord(indices_copy_done_event_, cuda_streams_[2]));
  }
  global_timer.Stop("CUDADataPartition::CopyDataIndicesKernel");
  const data_size_t right_leaf_data_start = cpu_split_info_buffer[5];
  *left_leaf_num_data_ref = left_leaf_num_data;
  *left_leaf_start_ref = left_leaf_data_start;
  *right_leaf_num_data_ref = right_leaf_num_data;
  *right_leaf_start_ref = right_leaf_data_start;
  *left_leaf_sum_of_hessians_ref = cpu_sum_hessians_info[0];
  *right_leaf_sum_of_hessians_ref = cpu_sum_hessians_info[1];
  *left_leaf_sum_of_gradients_ref = cpu_sum_hessians_info[2];
  *right_leaf_sum_of_gradients_ref = cpu_sum_hessians_info[3];
  if (nccl_communicator_ != nullptr) {
    *global_left_leaf_num_data = cpu_split_info_buffer[16];
    *global_right_leaf_num_data = cpu_split_info_buffer[17];
  }
}

// ---- batched apply kernels for the hybrid level-batched growth ----
// One launch per kernel family covers ALL splits of a level. Data-parallel
// kernels use grid (max_num_blocks, num_splits) with a fixed 1024-thread block;
// blocks beyond a split's own num_blocks exit early. The results are identical
// to the per-split kernels for any block size because the partition is stable
// (per-block stable scatter + exact per-block counts), so the batched path may
// use a fixed block size where CalcBlockDim would have chosen a smaller one.
// Per-split scratch regions: the uint16 bit vector and the out-indices buffer
// use the split leaf's own [leaf_data_start, +num_data_in_leaf) window; the
// block offset buffers use [block_offset_start, +num_blocks+1).

__device__ __forceinline__ uint32_t HybridLoadBin(
  const CUDAHybridApplyDescriptor& d, const data_size_t global_data_index) {
  if (d.bit_type == 8) {
    return static_cast<uint32_t>(static_cast<const uint8_t*>(d.column_data)[global_data_index]);
  } else if (d.bit_type == 4) {
    // 4-bit packed compact source: column_data already points at this column's
    // byte of row 0; rows are packed_row_stride bytes apart, the bin is the
    // packed_shift nibble (see SetCompactPackedColumnView)
    const uint8_t packed = static_cast<const uint8_t*>(d.column_data)[
      static_cast<size_t>(global_data_index) * static_cast<size_t>(d.packed_row_stride)];
    return static_cast<uint32_t>(packed >> d.packed_shift) & 0xfu;
  } else if (d.bit_type == kStrided8ColumnBitType) {
    // 8-bit row-major source (split_packed_read8): this column's byte of row 0, rows packed_row_stride apart
    return static_cast<uint32_t>(static_cast<const uint8_t*>(d.column_data)[
      static_cast<size_t>(global_data_index) * static_cast<size_t>(d.packed_row_stride)]);
  } else if (d.bit_type == kBit1ColumnBitType) {
    const uint8_t packed = static_cast<const uint8_t*>(d.column_data)[global_data_index >> 3];
    return static_cast<uint32_t>((packed >> (global_data_index & 7)) & 0x1u);
  } else if (d.bit_type == kBit2ColumnBitType) {
    const uint8_t packed = static_cast<const uint8_t*>(d.column_data)[global_data_index >> 2];
    return static_cast<uint32_t>((packed >> ((global_data_index & 3) << 1)) & 0x3u);
  } else if (d.bit_type == kNibbleColumnBitType) {
    // flat nibble-packed column: two rows per byte, alternating nibble
    const uint8_t packed = static_cast<const uint8_t*>(d.column_data)[global_data_index >> 1];
    return static_cast<uint32_t>((packed >> ((global_data_index & 1) << 2)) & 0xf);
  } else if (d.bit_type == kSparse8ColumnBitType ||
             d.bit_type == kSparse16ColumnBitType ||
             d.bit_type == kSparse32ColumnBitType) {
    return ReadCUDASparseColumnBinByType(
        static_cast<const uint8_t*>(d.column_data), d.bit_type, global_data_index);
  } else if (d.bit_type == 16) {
    return static_cast<uint32_t>(static_cast<const uint16_t*>(d.column_data)[global_data_index]);
  } else {
    return static_cast<const uint32_t*>(d.column_data)[global_data_index];
  }
}

// runtime-branch replica of GenDataToLeftBitVectorKernel's templated decision
// (branches are block-uniform descriptor fields, so divergence-free); like the
// template, UpdateDataIndexToLeafIndexKernel and the CPU DenseBin::SplitInner,
// an out-of-range (most-frequent) bin takes the missing default only when both
// missing_is_zero and mfb_is_zero hold
__device__ __forceinline__ uint16_t HybridGenBitVectorDecision(
  const CUDAHybridApplyDescriptor& d, const uint32_t bin) {
  if (d.cat_bitset_len > 0) {
    // categorical: mirror GenDataToLeftBitVectorKernel_Categorical exactly
    if ((d.use_min_bin && (bin < d.min_bin || bin > d.max_bin)) ||
        (!d.use_min_bin && bin == 0)) {
      return d.split_default_to_left;
    }
    return CUDAFindInBitset(d.cat_bitset, d.cat_bitset_len,
                            bin - d.min_bin + static_cast<uint32_t>(d.cat_mfb_offset)) ? 1 : 0;
  }
  if (!d.min_is_max) {
    if ((d.missing_is_zero && !d.mfb_is_zero && bin == d.t_zero_bin) ||
      (d.missing_is_na && !d.mfb_is_na && bin == d.max_bin)) {
      return d.split_missing_default_to_left;
    } else if ((d.use_min_bin && (bin < d.min_bin || bin > d.max_bin)) ||
               (!d.use_min_bin && bin == 0)) {
      if ((d.missing_is_na && d.mfb_is_na) || (d.missing_is_zero && d.mfb_is_zero)) {
        return d.split_missing_default_to_left;
      } else {
        return d.split_default_to_left;
      }
    } else if (bin <= d.th) {
      return 1;
    } else {
      return 0;
    }
  } else {
    if (d.missing_is_zero && !d.mfb_is_zero && bin == d.t_zero_bin) {
      return d.split_missing_default_to_left;
    } else if (bin != d.max_bin) {
      if ((d.missing_is_na && d.mfb_is_na) || (d.missing_is_zero && d.mfb_is_zero)) {
        return d.split_missing_default_to_left;
      } else {
        return d.split_default_to_left;
      }
    } else {
      if (d.missing_is_na && !d.mfb_is_na) {
        return d.split_missing_default_to_left;
      } else if (d.max_bin_to_left) {
        return 1;
      } else {
        return 0;
      }
    }
  }
}

// One block per categorical split of the level: build the split's INNER
// bitset in its arena region from the finder's cat thresholds, then patch the
// (device-resident) descriptor's default-direction fields from on-device MFB
// membership. Mirrors LaunchGenDataToLeftBitVectorCategoricalKernel's host
// logic (including its raw-most_freq_bin membership test) without its D2H.
__global__ void HybridBuildCatBitsetArenaKernel(
  CUDAHybridApplyDescriptor* descs,
  const int* cat_desc_indices,
  const uint32_t* cat_mfb_bins) {
  CUDAHybridApplyDescriptor* d = descs + cat_desc_indices[blockIdx.x];
  uint32_t* bits = const_cast<uint32_t*>(d->cat_bitset);
  const int len = d->cat_bitset_len;
  for (int i = static_cast<int>(threadIdx.x); i < len; i += static_cast<int>(blockDim.x)) {
    bits[i] = 0;
  }
  __syncthreads();
  const CUDASplitInfo* info = d->best_split_info;
  const int n = info->num_cat_threshold;
  const uint32_t* th = info->cat_threshold;
  for (int i = static_cast<int>(threadIdx.x); i < n; i += static_cast<int>(blockDim.x)) {
    const uint32_t pos = th[i];
    if (static_cast<int>(pos >> 5) < len) {
      atomicOr(&bits[pos >> 5], 1u << (pos & 31));
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint32_t mfb = cat_mfb_bins[blockIdx.x];
    uint8_t to_left = 0;
    if (mfb > 0 && CUDAFindInBitset(bits, len, mfb)) {
      to_left = 1;
    }
    d->split_default_to_left = to_left;
    d->split_missing_default_to_left = to_left;
    d->default_leaf_index = to_left ? d->left_leaf_index : d->right_leaf_index;
    d->missing_default_leaf_index = d->default_leaf_index;
  }
}

void CUDADataPartition::LaunchBuildCatBitsetArenaKernel(
    const int num_cat_splits, const std::vector<int>& cat_desc_indices,
    const std::vector<uint32_t>& cat_mfb_bins) {
  if (cuda_cat_desc_indices_.Size() < cat_desc_indices.size()) {
    cuda_cat_desc_indices_.Resize(cat_desc_indices.size() * 2);
    cuda_cat_mfb_bins_.Resize(cat_desc_indices.size() * 2);
  }
  CopyFromHostToCUDADeviceAsync<int>(cuda_cat_desc_indices_.RawData(), cat_desc_indices.data(),
                                     cat_desc_indices.size(), cuda_streams_[0], __FILE__, __LINE__);
  CopyFromHostToCUDADeviceAsync<uint32_t>(cuda_cat_mfb_bins_.RawData(), cat_mfb_bins.data(),
                                          cat_mfb_bins.size(), cuda_streams_[0], __FILE__, __LINE__);
  HybridBuildCatBitsetArenaKernel<<<num_cat_splits, 128, 0, cuda_streams_[0]>>>(
    cuda_apply_descs_.RawData(), cuda_cat_desc_indices_.RawDataReadOnly(),
    cuda_cat_mfb_bins_.RawDataReadOnly());
}

// fused GenDataToLeftBitVector + UpdateDataIndexToLeafIndex: both derive from
// the SAME (data index, bin) load, so fusing halves the column/index reads that
// dominate the apply phase's memory traffic. The written values are identical
// to the two per-split kernels'.
// flat block id -> descriptor index: largest desc with flat_block_start <= flat
__device__ __forceinline__ int HybridFlatBlockDesc(
  const CUDAHybridApplyDescriptor* descs, const int num_split_descs, const int flat) {
  int lo = 0;
  int hi = num_split_descs - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (descs[mid].flat_block_start <= flat) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

// shared per-chunk body of the gen-bit-vector kernel: one 1024-row chunk of
// one split descriptor. data_index_to_leaf_index is NOT updated here: every
// consumer of the map is a tree-end operation (AddPredictionToScore, refit
// stats, linear trees), so the per-level 4-byte random scatter over every row
// -- one full DRAM sector per row at deep levels -- is deferred to ONE
// MaterializeLeafMapKernel pass per tree reading the final windows.
// Packed-bit chunk body: the per-row direction bits travel between the
// gen-bit and split-inner kernels as warp ballot words (1 bit/row) instead of
// a per-row uint16 running prefix -- 32x less inter-kernel traffic. The
// per-block left/right totals still land in the offset buffers for the
// aggregate kernel, unchanged.
// ROWS rows per thread (cuda_plan key apply_row_batch): the chunk is ROWS * blockDim.x rows, row r of the chunk
// handled by thread r % blockDim.x in pass r / blockDim.x, so pass k's warp w produces ballot word
// k * (blockDim.x / 32) + w -- the same rows per word, the same words and block totals as ROWS = 1 with a block of
// the full chunk. All of a thread's index loads are issued before its bin loads.
// BLOCK > 0 (cuda_plan key apply_genbit_rows): the launch's blockDim.x as a compile-time constant; 0: blockDim.x
template <int ROWS, int BLOCK = 0>
__device__ __forceinline__ void HybridGenBitChunk(
  const CUDAHybridApplyDescriptor& d,
  const unsigned int block_x,
  const data_size_t* cuda_data_indices,
  uint16_t* block_to_left_offset,
  data_size_t* block_to_left_offset_buffer,
  data_size_t* block_to_right_offset_buffer,
  uint32_t* shared_mem_buffer) {
  static_assert(BLOCK == 0 || (BLOCK >= WARPSIZE && BLOCK % WARPSIZE == 0),
                "BLOCK must be a positive multiple of WARPSIZE");
  static_assert(BLOCK == 0 || (ROWS * BLOCK) / WARPSIZE <= WARPSIZE,
                "chunk_words must fit in shared_mem_buffer[WARPSIZE]");
  const unsigned int block_dim = BLOCK > 0 ? static_cast<unsigned int>(BLOCK) : blockDim.x;
  const unsigned int chunk_rows = ROWS * block_dim;
  const unsigned int words_per_pass = block_dim / WARPSIZE;
  const unsigned int chunk_words = chunk_rows / WARPSIZE;
  const data_size_t chunk_start = static_cast<data_size_t>(block_x * chunk_rows);
  data_size_t global_data_index[ROWS];
#pragma unroll
  for (int k = 0; k < ROWS; ++k) {
    const data_size_t local_data_index = chunk_start + static_cast<data_size_t>(k * block_dim + threadIdx.x);
    global_data_index[k] = local_data_index < d.num_data_in_leaf ?
      cuda_data_indices[d.leaf_data_start + local_data_index] : -1;
  }
  uint32_t bin[ROWS];
#pragma unroll
  for (int k = 0; k < ROWS; ++k) {
    bin[k] = global_data_index[k] >= 0 ? HybridLoadBin(d, global_data_index[k]) : 0u;
  }
  const unsigned int lane = threadIdx.x & (WARPSIZE - 1);
  const unsigned int warp = threadIdx.x / WARPSIZE;
  // bit words live in the (reinterpreted) block_to_left_offset buffer: one
  // uint32 per warp-of-rows, at word index (row position / 32)
  // chunk-slot word indexing: leaf windows are not 32-aligned, so bits are
  // stored per (descriptor, block) slot -- d.block_offset_start is a unique
  // monotone per-desc slot base in both the host flat path and the graph path
  uint32_t* bit_words = reinterpret_cast<uint32_t*>(block_to_left_offset);
  uint32_t block_left = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  // Stage ballot words in shared memory so Warp 0 issues a single coalesced
  // 128-byte global store (instead of 32 uncoalesced 4-byte stores) and
  // reduces block_left via warp shuffles instead of 32 serial SMEM loads.
#pragma unroll
  for (int k = 0; k < ROWS; ++k) {
    const uint16_t to_left = global_data_index[k] >= 0 ? HybridGenBitVectorDecision(d, bin[k]) : 0;
    const uint32_t ballot = __ballot_sync(0xffffffffu, to_left != 0);
    const unsigned int word = k * words_per_pass + warp;
    if (lane == 0) {
      shared_mem_buffer[word] = ballot;
    }
  }
  __syncthreads();
  if (warp == 0) {
    uint32_t cnt = 0u;
    const size_t base = (static_cast<size_t>(d.block_offset_start) + block_x) * chunk_words;
    for (unsigned int w = lane; w < chunk_words; w += WARPSIZE) {
      const uint32_t b = shared_mem_buffer[w];
      bit_words[base + w] = b;
      cnt += static_cast<uint32_t>(__popc(b));
    }
#pragma unroll
    for (unsigned int off = WARPSIZE / 2; off > 0; off >>= 1) {
      cnt += __shfl_down_sync(0xffffffffu, cnt, off);
    }
    block_left = cnt;
  }
#else
#pragma unroll
  for (int k = 0; k < ROWS; ++k) {
    const uint16_t to_left = global_data_index[k] >= 0 ? HybridGenBitVectorDecision(d, bin[k]) : 0;
    const uint32_t ballot = __ballot_sync(0xffffffffu, to_left != 0);
    const unsigned int word = k * words_per_pass + warp;
    if (lane == 0) {
      bit_words[(static_cast<size_t>(d.block_offset_start) + block_x) * chunk_words + word] = ballot;
      // block totals for the aggregate kernel (unchanged layout)
      shared_mem_buffer[word] = static_cast<uint32_t>(__popc(ballot));
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (unsigned int w = 0; w < chunk_words; ++w) {
      block_left += shared_mem_buffer[w];
    }
  }
#endif
  if (threadIdx.x == 0) {
    const data_size_t num_data_in_block =
      (static_cast<data_size_t>(block_x) + 1) * static_cast<data_size_t>(chunk_rows) <= d.num_data_in_leaf ?
        static_cast<data_size_t>(chunk_rows) :
        d.num_data_in_leaf - static_cast<data_size_t>(block_x) * static_cast<data_size_t>(chunk_rows);
    data_size_t* left_buf = block_to_left_offset_buffer + d.block_offset_start;
    data_size_t* right_buf = block_to_right_offset_buffer + d.block_offset_start;
    if (num_data_in_block > 0) {
      left_buf[block_x + 1] = static_cast<data_size_t>(block_left);
      right_buf[block_x + 1] = num_data_in_block - static_cast<data_size_t>(block_left);
    } else {
      left_buf[block_x + 1] = 0;
      right_buf[block_x + 1] = 0;
    }
  }
}

template <int ROWS>
__global__ void HybridGenBitVectorUpdateLeafIndexBatchKernel(
  const CUDAHybridApplyDescriptor* descs,
  const data_size_t* cuda_data_indices_param,
  uint16_t* block_to_left_offset,
  data_size_t* block_to_left_offset_buffer,
  data_size_t* block_to_right_offset_buffer,
  int* cuda_data_index_to_leaf_index,
  const int num_split_descs_param,
  const int total_flat_blocks_param,
  const CUDADeviceLevelState* dls) {
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next level-chain kernel may get resident
  __shared__ uint32_t shared_mem_buffer[WARPSIZE];
  (void)cuda_data_index_to_leaf_index;
  // cuda_plan key device_levels: the level's split count and chunks from the device (the launch is worst-case)
  const int num_split_descs = dls != nullptr ? dls->live_splits : num_split_descs_param;
  const int total_flat_blocks = dls != nullptr ? dls->total_flat_blocks : total_flat_blocks_param;
  if (total_flat_blocks > 0 || dls != nullptr) {
    // host-launched flat grid: a grid-stride loop over the level's REAL chunk
    // count with binary-searched (descriptor, local block) mapping. Skewed
    // levels previously launched (largest leaf's blocks x num_splits), which
    // is mostly-empty at deep levels; the flat form launches exactly the work.
    for (int flat = static_cast<int>(blockIdx.x); flat < total_flat_blocks;
         flat += static_cast<int>(gridDim.x)) {
      const int desc_index = HybridFlatBlockDesc(descs, num_split_descs, flat);
      const CUDAHybridApplyDescriptor d = descs[desc_index];
      HybridGenBitChunk<ROWS>(d, static_cast<unsigned int>(flat - d.flat_block_start),
        cuda_data_indices_param, block_to_left_offset,
        block_to_left_offset_buffer, block_to_right_offset_buffer, shared_mem_buffer);
      __syncthreads();
    }
    return;
  }
  // 2D path (blockIdx.y = descriptor)
  const data_size_t* cuda_data_indices = cuda_data_indices_param;
  const CUDAHybridApplyDescriptor d = descs[blockIdx.y];
  if (static_cast<int>(blockIdx.x) >= d.num_blocks) {
    return;
  }
  HybridGenBitChunk<ROWS>(d, blockIdx.x, cuda_data_indices, block_to_left_offset,
    block_to_left_offset_buffer, block_to_right_offset_buffer, shared_mem_buffer);
}

// Groups the level's split descriptors by column_data pointer so HybridGenBitVectorFlatRowsKernel
// sweeps one feature column at a time across concurrent waves instead of thrashing L2 across
// all features simultaneously. Writes the descriptor order and its exclusive num_blocks prefix sum.
// Must be launched with 256 threads (8 warps, up to 8 items/thread -> 2048 splits).
__global__ void __launch_bounds__(256) BuildGenBitFeatureOrderKernel(
    const CUDAHybridApplyDescriptor* descs,
    const int num_split_descs_param,
    const CUDADeviceLevelState* dls,
    int* genbit_order,
    int* genbit_flat_prefix) {
  constexpr int kMaxSplits = CUDADataPartition::kGenBitOrderMaxSplits;
  static_assert(kMaxSplits == 2048, "256 threads x 8 items/thread covers 2048 splits");
  const int n = dls != nullptr ? dls->live_splits : num_split_descs_param;
  if (n <= 2 || n > kMaxSplits) {
    return;
  }
  int m = 1;
  while (m < n) {
    m <<= 1;
  }
  __shared__ uint64_t s_key[kMaxSplits];
  __shared__ int s_idx[kMaxSplits];
  const int tid = static_cast<int>(threadIdx.x);
  for (int i = tid; i < m; i += 256) {
    if (i < n) {
      s_key[i] = reinterpret_cast<uintptr_t>(descs[i].column_data);
      s_idx[i] = i;
    } else {
      s_key[i] = ~static_cast<uint64_t>(0);
      s_idx[i] = i;
    }
  }
  __syncthreads();
  const int half_m = m >> 1;
  for (int k = 2; k <= m; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int pair_idx = tid; pair_idx < half_m; pair_idx += 256) {
        const int low = pair_idx & (j - 1);
        const int i = ((pair_idx - low) << 1) | low;
        const int ixj = i | j;
        const bool asc = ((i & k) == 0);
        const uint64_t ki = s_key[i];
        const uint64_t kj = s_key[ixj];
        const int ii = s_idx[i];
        const int ij = s_idx[ixj];
        const bool swap = asc ? (ki > kj || (ki == kj && ii > ij))
                              : (ki < kj || (ki == kj && ii < ij));
        if (swap) {
          s_key[i] = kj;
          s_key[ixj] = ki;
          s_idx[i] = ij;
          s_idx[ixj] = ii;
        }
      }
      __syncthreads();
    }
  }
  // Parallel 256-thread exclusive prefix sum over sorted num_blocks (8 contiguous items per thread).
  constexpr int kItemsPerThread = kMaxSplits / 256;
  const int base = tid * kItemsPerThread;
  int vals[kItemsPerThread];
  int thread_sum = 0;
#pragma unroll
  for (int c = 0; c < kItemsPerThread; ++c) {
    const int idx = base + c;
    int nb = 0;
    if (idx < n) {
      const int di = s_idx[idx];
      genbit_order[idx] = di;
      nb = descs[di].num_blocks;
    }
    vals[c] = nb;
    thread_sum += nb;
  }
  // Warp-level inclusive scan of thread_sum
  const int lane = tid & 31;
  const int warp = tid >> 5;
  int w_incl = thread_sum;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, w_incl, off);
    if (lane >= off) w_incl += y;
  }
  __shared__ int s_warp_totals[8];
  if (lane == 31) {
    s_warp_totals[warp] = w_incl;
  }
  __syncthreads();
  int warp_carry = 0;
  if (warp > 0) {
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < warp) warp_carry += s_warp_totals[w];
    }
  }
  int running = warp_carry + (w_incl - thread_sum);
#pragma unroll
  for (int c = 0; c < kItemsPerThread; ++c) {
    const int idx = base + c;
    if (idx < n) {
      genbit_flat_prefix[idx] = running;
      running += vals[c];
    }
  }
}

__device__ __forceinline__ int HybridFlatBlockPrefixPos(const int* prefix, const int num_descs, const int flat) {
  int lo = 0;
  int hi = num_descs - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (prefix[mid] <= flat) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

// cuda_plan key apply_genbit_rows: the host-launched flat path of HybridGenBitVectorUpdateLeafIndexBatchKernel with
// each 1024-row chunk taken by SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION / ROWS threads whose count is a compile-time
// constant (the per-row offsets become immediates instead of per-row address registers) and that block's launch
// bound. Chunk row r stays in ballot word r / 32, bit r % 32 at any rows per thread, and each chunk's left / right
// totals are the same: bit-identical.
template <int ROWS, bool DL = false, bool ORDERED = false>
__global__ void __launch_bounds__(SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION / ROWS) HybridGenBitVectorFlatRowsKernel(
  const CUDAHybridApplyDescriptor* descs,
  const data_size_t* cuda_data_indices_param,
  uint16_t* block_to_left_offset,
  data_size_t* block_to_left_offset_buffer,
  data_size_t* block_to_right_offset_buffer,
  const int num_split_descs_param,
  const int total_flat_blocks_param,
  const CUDADeviceLevelState* dls,
  const int* genbit_order = nullptr,
  const int* genbit_flat_prefix = nullptr) {
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next level-chain kernel may get resident
  constexpr int kBlock = SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION / ROWS;
  __shared__ uint32_t shared_mem_buffer[WARPSIZE];
  // cuda_plan key device_levels: the level's split count and chunks from the device (the launch is worst-case)
  int num_split_descs = num_split_descs_param;
  int total_flat_blocks = total_flat_blocks_param;
  if constexpr (DL) {
    num_split_descs = dls->live_splits;
    total_flat_blocks = dls->total_flat_blocks;
  }
  if constexpr (ORDERED) {
    if (num_split_descs > 2 && num_split_descs <= CUDADataPartition::kGenBitOrderMaxSplits) {
      // Balanced contiguous partition over the feature-grouped flat range keeps each CTA's chunks
      // inside the same column when total_flat_blocks > gridDim.x (e.g., 92M-row airline).
      const int g = static_cast<int>(gridDim.x);
      const int q = total_flat_blocks / g;
      const int r = total_flat_blocks - q * g;
      const int bx = static_cast<int>(blockIdx.x);
      const int flat_beg = bx * q + (bx < r ? bx : r);
      const int flat_end = flat_beg + q + (bx < r ? 1 : 0);
      for (int flat = flat_beg; flat < flat_end; ++flat) {
        const int pos = HybridFlatBlockPrefixPos(genbit_flat_prefix, num_split_descs, flat);
        const int desc_index = genbit_order[pos];
        const CUDAHybridApplyDescriptor d = descs[desc_index];
        HybridGenBitChunk<ROWS, kBlock>(d, static_cast<unsigned int>(flat - genbit_flat_prefix[pos]),
          cuda_data_indices_param, block_to_left_offset,
          block_to_left_offset_buffer, block_to_right_offset_buffer, shared_mem_buffer);
        __syncthreads();
      }
      return;
    }
  } else {
    (void)genbit_order;
    (void)genbit_flat_prefix;
  }
  for (int flat = static_cast<int>(blockIdx.x); flat < total_flat_blocks; flat += static_cast<int>(gridDim.x)) {
    const int desc_index = HybridFlatBlockDesc(descs, num_split_descs, flat);
    const CUDAHybridApplyDescriptor d = descs[desc_index];
    HybridGenBitChunk<ROWS, kBlock>(d, static_cast<unsigned int>(flat - d.flat_block_start),
      cuda_data_indices_param, block_to_left_offset,
      block_to_left_offset_buffer, block_to_right_offset_buffer, shared_mem_buffer);
    __syncthreads();
  }
}

// cuda_plan key split_counts_early: the split's 18 ints FinishSplitBatch reads, written by the level's aggregate kernel
// (the producer of the children's counts and starts) instead of by the tree-structure body
// (HybridSplitTreeStructureSplit) after it: the same counts and starts (the left child keeps its parent's start, the
// right one starts after the left's rows), the same CUDASplitInfo sums, the same smaller/larger count comparison;
// single GPU only (slots 16/17 are only read under NCCL, where they carry the global counts)
__device__ __forceinline__ void HybridWriteSplitCountsMirror(int* mirror, const CUDAHybridApplyDescriptor& d,
                                                             const data_size_t left_start,
                                                             const data_size_t left_count,
                                                             const data_size_t right_count) {
  double* mirror_sums = reinterpret_cast<double*>(mirror + 8);
  const CUDASplitInfo* best_split_info = d.best_split_info;
  mirror[0] = d.left_leaf_index;
  mirror[1] = left_count;
  mirror[2] = left_start;
  mirror[3] = d.right_leaf_index;
  mirror[4] = right_count;
  mirror[5] = left_start + left_count;
  mirror_sums[0] = best_split_info->left_sum_hessians;
  mirror_sums[1] = best_split_info->right_sum_hessians;
  mirror_sums[2] = best_split_info->left_sum_gradients;
  mirror_sums[3] = best_split_info->right_sum_gradients;
  const bool left_is_smaller = left_count < right_count;
  mirror[6] = left_is_smaller ? d.left_leaf_index : d.right_leaf_index;
  mirror[7] = left_is_smaller ? d.right_leaf_index : d.left_leaf_index;
  mirror[16] = left_count;
  mirror[17] = right_count;
}

// per-split block-offset prefix sum + children leaf metadata update; one block
// per split, generalizing AggregateBlockOffsetKernel0 to arbitrary num_blocks.
// The split's region slot 0 is zeroed explicitly (a slot that held a non-zero
// value in a previous level's layout can become a region start in this one).
__global__ void HybridAggregateBlockOffsetBatchKernel(
  const CUDAHybridApplyDescriptor* descs,
  data_size_t* block_to_left_offset_buffer_base,
  data_size_t* block_to_right_offset_buffer_base,
  data_size_t* cuda_leaf_data_start,
  data_size_t* cuda_leaf_data_end,
  data_size_t* cuda_leaf_num_data,
  data_size_t* level_smaller_counts,
  int* split_info_mirror_base,
  const CUDADeviceLevelState* dls) {
  // cuda_plan key device_levels: a worst-case launch's split past the level's live splits
  if (DeviceLevelBeyondLiveSplits(dls, blockIdx.x)) {
    return;
  }
  __shared__ uint32_t shared_mem_buffer[WARPSIZE];
  __shared__ uint32_t to_left_total_count;
  const CUDAHybridApplyDescriptor d = descs[blockIdx.x];
  data_size_t* block_to_left_offset_buffer = block_to_left_offset_buffer_base + d.block_offset_start;
  data_size_t* block_to_right_offset_buffer = block_to_right_offset_buffer_base + d.block_offset_start;
  const data_size_t num_blocks = static_cast<data_size_t>(d.num_blocks);
  const data_size_t num_data_in_leaf = d.num_data_in_leaf;
  const unsigned int blockDim_x = blockDim.x;
  const unsigned int threadIdx_x = threadIdx.x;
  const data_size_t num_blocks_plus_1 = num_blocks + 1;
  const uint32_t num_blocks_per_thread = (num_blocks_plus_1 + blockDim_x - 1) / blockDim_x;
  const uint32_t remain = num_blocks_plus_1 - ((num_blocks_per_thread - 1) * blockDim_x);
  const uint32_t remain_offset = remain * num_blocks_per_thread;
  uint32_t thread_start_block_index = 0;
  uint32_t thread_end_block_index = 0;
  if (threadIdx_x < remain) {
    thread_start_block_index = threadIdx_x * num_blocks_per_thread;
    thread_end_block_index = min(thread_start_block_index + num_blocks_per_thread, num_blocks_plus_1);
  } else {
    thread_start_block_index = remain_offset + (num_blocks_per_thread - 1) * (threadIdx_x - remain);
    thread_end_block_index = min(thread_start_block_index + num_blocks_per_thread - 1, num_blocks_plus_1);
  }
  if (threadIdx.x == 0) {
    block_to_left_offset_buffer[0] = 0;
    block_to_right_offset_buffer[0] = 0;
  }
  __syncthreads();
  for (uint32_t block_index = thread_start_block_index + 1; block_index < thread_end_block_index; ++block_index) {
    block_to_left_offset_buffer[block_index] += block_to_left_offset_buffer[block_index - 1];
    block_to_right_offset_buffer[block_index] += block_to_right_offset_buffer[block_index - 1];
  }
  __syncthreads();
  uint32_t block_to_left_offset = 0;
  uint32_t block_to_right_offset = 0;
  if (thread_start_block_index < thread_end_block_index && thread_start_block_index > 1) {
    block_to_left_offset = block_to_left_offset_buffer[thread_start_block_index - 1];
    block_to_right_offset = block_to_right_offset_buffer[thread_start_block_index - 1];
  }
  block_to_left_offset = ShufflePrefixSum<uint32_t>(block_to_left_offset, shared_mem_buffer);
  __syncthreads();
  block_to_right_offset = ShufflePrefixSum<uint32_t>(block_to_right_offset, shared_mem_buffer);
  if (threadIdx_x == blockDim_x - 1) {
    to_left_total_count = block_to_left_offset + block_to_left_offset_buffer[num_blocks];
  }
  __syncthreads();
  const uint32_t to_left_thread_block_offset = block_to_left_offset;
  const uint32_t to_right_thread_block_offset = block_to_right_offset + to_left_total_count;
  for (uint32_t block_index = thread_start_block_index; block_index < thread_end_block_index; ++block_index) {
    block_to_left_offset_buffer[block_index] += to_left_thread_block_offset;
    block_to_right_offset_buffer[block_index] += to_right_thread_block_offset;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const int left_leaf_index = d.left_leaf_index;
    const int right_leaf_index = d.right_leaf_index;
    const data_size_t old_leaf_data_end = cuda_leaf_data_end[left_leaf_index];
    const data_size_t left_count = static_cast<data_size_t>(to_left_total_count);
    const data_size_t right_count = num_data_in_leaf - left_count;
    cuda_leaf_data_end[left_leaf_index] = cuda_leaf_data_start[left_leaf_index] + left_count;
    cuda_leaf_num_data[left_leaf_index] = left_count;
    cuda_leaf_data_start[right_leaf_index] = cuda_leaf_data_end[left_leaf_index];
    cuda_leaf_data_end[right_leaf_index] = old_leaf_data_end;
    cuda_leaf_num_data[right_leaf_index] = right_count;
    // actual smaller-child size of this split, consumed by the speculative
    // batched construct kernel's device row-grouping (single-sync flow)
    level_smaller_counts[blockIdx.x] = left_count < right_count ? left_count : right_count;
    if (split_info_mirror_base != nullptr) {
      HybridWriteSplitCountsMirror(split_info_mirror_base + 18 * blockIdx.x, d,
                                   cuda_leaf_data_start[left_leaf_index], left_count, right_count);
    }
  }
}

// cuda_plan key aggregate_load_first: HybridAggregateBlockOffsetBatchKernel's values with every load issued before
// any store. Each thread takes a contiguous run of at most kPerThread of the split's num_blocks + 1 entries (entry 0
// counts as 0, as the original zeroes it), loads its left and right counts into registers, forms their running sums
// there, and one block scan of the per-thread (left, right) totals packed in 64 bits gives each run its offsets (a
// split's right sums stay below 2^32, so no carry crosses into the left word); every entry is then stored once:
// left[e] = left counts 0..e summed, right[e] = right counts 0..e summed + the split's left total -- the original's
// final values (unsigned wrapping adds of the same integers in any grouping). The block is sized on the host to the
// level's largest split (a multiple of 32 threads, at most AGGREGATE_BLOCK_SIZE_DATA_PARTITION), so a deep level's
// few-entry splits do not run a full-width scan. The child leaf metadata is written from registers with the same
// values. Host-launched path only (the graph-captured aggregate keeps HybridAggregateBlockOffsetBatchKernel).
template <int kPerThread>
__global__ void __launch_bounds__(AGGREGATE_BLOCK_SIZE_DATA_PARTITION) HybridAggregateBlockOffsetLoadFirstKernel(
  const CUDAHybridApplyDescriptor* descs,
  data_size_t* block_to_left_offset_buffer_base,
  data_size_t* block_to_right_offset_buffer_base,
  data_size_t* cuda_leaf_data_start,
  data_size_t* cuda_leaf_data_end,
  data_size_t* cuda_leaf_num_data,
  data_size_t* level_smaller_counts,
  int* split_info_mirror_base,
  const CUDADeviceLevelState* dls) {
  PdlWaitForProducer();  // cuda_plan key pdl_level_chain: the gen-bit pass's block counts are complete and visible
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next level-chain kernel may get resident
  if (DeviceLevelBeyondLiveSplits(dls, blockIdx.x)) {
    return;  // cuda_plan key device_levels: a worst-case launch's block past the level's splits
  }
  __shared__ uint64_t shared_mem_buffer[WARPSIZE];
  __shared__ uint32_t totals[1];
  const CUDAHybridApplyDescriptor& d = descs[blockIdx.x];
  const int left_leaf_index = d.left_leaf_index;
  const int right_leaf_index = d.right_leaf_index;
  const data_size_t num_data_in_leaf = d.num_data_in_leaf;
  const uint32_t num_entries = static_cast<uint32_t>(d.num_blocks) + 1u;
  data_size_t* left_buf = block_to_left_offset_buffer_base + d.block_offset_start;
  data_size_t* right_buf = block_to_right_offset_buffer_base + d.block_offset_start;
  const uint32_t per_thread = (num_entries + blockDim.x - 1) / blockDim.x;  // <= kPerThread (host gate)
  const uint32_t begin = threadIdx.x * per_thread;
  uint32_t left_sum[kPerThread];
  uint32_t right_sum[kPerThread];
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    const uint32_t e = begin + static_cast<uint32_t>(j);
    const bool valid = static_cast<uint32_t>(j) < per_thread && e < num_entries && e > 0;
    left_sum[j] = valid ? static_cast<uint32_t>(left_buf[e]) : 0u;
    right_sum[j] = valid ? static_cast<uint32_t>(right_buf[e]) : 0u;
  }
  data_size_t old_left_start = 0;
  data_size_t old_left_end = 0;
  if (threadIdx.x == 0) {
    old_left_start = cuda_leaf_data_start[left_leaf_index];
    old_left_end = cuda_leaf_data_end[left_leaf_index];
  }
#pragma unroll
  for (int j = 1; j < kPerThread; ++j) {
    left_sum[j] += left_sum[j - 1];
    right_sum[j] += right_sum[j - 1];
  }
  const uint32_t left_total = left_sum[kPerThread - 1];
  const uint32_t right_total = right_sum[kPerThread - 1];
  const uint64_t inclusive = ShufflePrefixSum<uint64_t>(
    (static_cast<uint64_t>(left_total) << 32) | static_cast<uint64_t>(right_total), shared_mem_buffer);
  const uint32_t left_inclusive = static_cast<uint32_t>(inclusive >> 32);
  const uint32_t right_inclusive = static_cast<uint32_t>(inclusive);
  if (threadIdx.x == blockDim.x - 1) {
    totals[0] = left_inclusive;
  }
  __syncthreads();
  const uint32_t to_left_total_count = totals[0];
  const uint32_t left_offset = left_inclusive - left_total;
  const uint32_t right_offset = right_inclusive - right_total + to_left_total_count;
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    const uint32_t e = begin + static_cast<uint32_t>(j);
    if (static_cast<uint32_t>(j) < per_thread && e < num_entries) {
      left_buf[e] = static_cast<data_size_t>(left_sum[j] + left_offset);
      right_buf[e] = static_cast<data_size_t>(right_sum[j] + right_offset);
    }
  }
  if (threadIdx.x == 0) {
    const data_size_t left_count = static_cast<data_size_t>(to_left_total_count);
    const data_size_t right_count = num_data_in_leaf - left_count;
    const data_size_t new_left_end = old_left_start + left_count;
    cuda_leaf_data_end[left_leaf_index] = new_left_end;
    cuda_leaf_num_data[left_leaf_index] = left_count;
    cuda_leaf_data_start[right_leaf_index] = new_left_end;
    cuda_leaf_data_end[right_leaf_index] = old_left_end;
    cuda_leaf_num_data[right_leaf_index] = right_count;
    level_smaller_counts[blockIdx.x] = left_count < right_count ? left_count : right_count;
    if (split_info_mirror_base != nullptr) {
      HybridWriteSplitCountsMirror(split_info_mirror_base + 18 * blockIdx.x, d, old_left_start, left_count,
                                   right_count);
    }
  }
}

// ROWS rows per thread (cuda_plan key apply_row_batch): the same chunk -> (pass, thread) mapping as
// HybridGenBitChunk, so row r of the chunk reads bit r % 32 of word r / 32 and keeps its left / right position
// (left: lefts before it in the chunk; right: r minus that). Index loads are issued before the scan barrier.
// BLOCK > 0 (cuda_plan key apply_inner_rows): the launch's blockDim.x as a compile-time constant (the per-row offsets
// become immediates instead of per-row address registers); 0: blockDim.x
template <bool WRITE_LEAF_MAP, int ROWS, int BLOCK = 0, int GH_MODE = 0>
__device__ __forceinline__ void HybridSplitInnerChunk(
  const CUDAHybridApplyDescriptor& d,
  const unsigned int block_x,
  const data_size_t* cuda_data_indices,
  const data_size_t* block_to_left_offset_buffer_base,
  const data_size_t* block_to_right_offset_buffer_base,
  const uint16_t* block_to_left_offset,
  data_size_t* out_data_indices_in_leaf,
  int* cuda_data_index_to_leaf_index,
  uint16_t* shared_warp_scan,
  const int32_t* in_leaf_gh = nullptr,
  const int32_t* raw_quant_gh = nullptr,
  int32_t* out_leaf_gh = nullptr) {
  const data_size_t num_data_in_leaf = d.num_data_in_leaf;
  const unsigned int threadIdx_x = threadIdx.x;
  const unsigned int blockDim_x = BLOCK > 0 ? static_cast<unsigned int>(BLOCK) : blockDim.x;
  const unsigned int chunk_rows = ROWS * blockDim_x;
  const unsigned int words_per_pass = blockDim_x / WARPSIZE;
  const unsigned int chunk_words = chunk_rows / WARPSIZE;
  const data_size_t chunk_start = static_cast<data_size_t>(block_x * chunk_rows);
  const data_size_t* cuda_data_indices_in_leaf = cuda_data_indices + d.leaf_data_start;
  const uint32_t to_right_block_offset = block_to_right_offset_buffer_base[d.block_offset_start + block_x];
  const uint32_t to_left_block_offset = block_to_left_offset_buffer_base[d.block_offset_start + block_x];
  data_size_t* left_out_data_indices_in_leaf = out_data_indices_in_leaf + d.leaf_data_start + to_left_block_offset;
  data_size_t* right_out_data_indices_in_leaf = out_data_indices_in_leaf + d.leaf_data_start + to_right_block_offset;
  int32_t* left_out_leaf_gh = nullptr;
  int32_t* right_out_leaf_gh = nullptr;
  if constexpr (GH_MODE != 0) {
    left_out_leaf_gh = out_leaf_gh + d.leaf_data_start + to_left_block_offset;
    right_out_leaf_gh = out_leaf_gh + d.leaf_data_start + to_right_block_offset;
  }
  (void)left_out_leaf_gh;
  (void)right_out_leaf_gh;
  (void)in_leaf_gh;
  (void)raw_quant_gh;
  // reconstruct per-thread positions from the packed ballot words
  const uint32_t* bit_words = reinterpret_cast<const uint32_t*>(block_to_left_offset);
  const unsigned int lane = threadIdx_x & (WARPSIZE - 1);
  const unsigned int warp = threadIdx_x / WARPSIZE;
  uint32_t word[ROWS];
  data_size_t row_index[ROWS];
  // For ROWS <= 4 (256-thread blocks), preloading gh_val[ROWS] before __syncthreads() hides its load latency behind
  // the barrier while staying within 64 registers. For wider ROWS > 4 (128-thread blocks under apply_inner_rows),
  // holding 8 extra values across __syncthreads() pushes register usage to ~95 and drops occupancy, so load gh
  // on-the-fly in the scatter loop instead.
  constexpr bool kPreloadGH = (GH_MODE != 0) && (ROWS <= 4);
  constexpr int kGHBufSize = kPreloadGH ? ROWS : 1;
  int32_t gh_val[kGHBufSize];
  (void)gh_val;
#pragma unroll
  for (int k = 0; k < ROWS; ++k) {
    const unsigned int w = k * words_per_pass + warp;
    word[k] = bit_words[(static_cast<size_t>(d.block_offset_start) + block_x) * chunk_words + w];
    if (lane == 0) {
      shared_warp_scan[w] = static_cast<uint16_t>(__popc(word[k]));
    }
    const data_size_t pos = chunk_start + static_cast<data_size_t>(k * blockDim_x + threadIdx_x);
    row_index[k] = pos < num_data_in_leaf ? cuda_data_indices_in_leaf[pos] : 0;
    if constexpr (kPreloadGH && GH_MODE == 2) {
      gh_val[k] = pos < num_data_in_leaf ? __ldg(in_leaf_gh + d.leaf_data_start + pos) : 0;
    }
  }
  if constexpr (kPreloadGH && GH_MODE == 1) {
#pragma unroll
    for (int k = 0; k < ROWS; ++k) {
      const data_size_t pos = chunk_start + static_cast<data_size_t>(k * blockDim_x + threadIdx_x);
      gh_val[k] = pos < num_data_in_leaf ? __ldg(raw_quant_gh + row_index[k]) : 0;
    }
  }
  __syncthreads();
  // exclusive scan of per-warp left counts (few warps; serial per thread)
  uint32_t warp_left_base = 0;
  for (unsigned int w = 0; w < warp; ++w) {
    warp_left_base += shared_warp_scan[w];
  }
#pragma unroll
  for (int k = 0; k < ROWS; ++k) {
    if (k > 0) {
      for (unsigned int w = (k - 1) * words_per_pass + warp; w < k * words_per_pass + warp; ++w) {
        warp_left_base += shared_warp_scan[w];
      }
    }
    const unsigned int chunk_pos = k * blockDim_x + threadIdx_x;
    if (chunk_start + static_cast<data_size_t>(chunk_pos) < num_data_in_leaf) {
      const bool to_left = (word[k] >> lane) & 1u;
      const uint32_t lefts_before_in_warp = __popc(word[k] & ((1u << lane) - 1u));
      const uint32_t thread_to_left_offset = warp_left_base + lefts_before_in_warp;
      int32_t gh_k = 0;
      if constexpr (kPreloadGH) {
        gh_k = gh_val[k];
      } else if constexpr (GH_MODE == 2) {
        gh_k = __ldg(in_leaf_gh + d.leaf_data_start + chunk_start + static_cast<data_size_t>(chunk_pos));
      } else if constexpr (GH_MODE == 1) {
        gh_k = __ldg(raw_quant_gh + row_index[k]);
      }
      (void)gh_k;
      if (to_left) {
        left_out_data_indices_in_leaf[thread_to_left_offset] = row_index[k];
        if constexpr (GH_MODE != 0) {
          left_out_leaf_gh[thread_to_left_offset] = gh_k;
        }
      } else {
        const uint32_t thread_to_right_offset = chunk_pos - thread_to_left_offset;
        right_out_data_indices_in_leaf[thread_to_right_offset] = row_index[k];
        if constexpr (GH_MODE != 0) {
          right_out_leaf_gh[thread_to_right_offset] = gh_k;
        }
      }
      if (WRITE_LEAF_MAP) {
        // final level of the tree: the row index is already in a register, so
        // the map write costs one store here instead of a separate full-data
        // materialize pass re-reading every window
        cuda_data_index_to_leaf_index[row_index[k]] = to_left ? d.left_leaf_index : d.right_leaf_index;
      }
    }
  }
  __syncthreads();
}

// cuda_plan key final_map_only: the split-inner chunk's row -> leaf map write alone (no index partition): the same
// rows, bit words and values as HybridSplitInnerChunk<true, ROWS>'s map store
template <int ROWS>
__device__ __forceinline__ void HybridLeafMapChunk(
  const CUDAHybridApplyDescriptor& d,
  const unsigned int block_x,
  const data_size_t* cuda_data_indices,
  const uint16_t* block_to_left_offset,
  int* cuda_data_index_to_leaf_index) {
  const unsigned int chunk_rows = ROWS * blockDim.x;
  const unsigned int words_per_pass = blockDim.x / WARPSIZE;
  const unsigned int chunk_words = chunk_rows / WARPSIZE;
  const data_size_t chunk_start = static_cast<data_size_t>(block_x * chunk_rows);
  const data_size_t* cuda_data_indices_in_leaf = cuda_data_indices + d.leaf_data_start;
  const uint32_t* bit_words = reinterpret_cast<const uint32_t*>(block_to_left_offset);
  const unsigned int lane = threadIdx.x & (WARPSIZE - 1);
  const unsigned int warp = threadIdx.x / WARPSIZE;
#pragma unroll
  for (int k = 0; k < ROWS; ++k) {
    const data_size_t pos = chunk_start + static_cast<data_size_t>(k * blockDim.x + threadIdx.x);
    if (pos < d.num_data_in_leaf) {
      const unsigned int w = k * words_per_pass + warp;
      const uint32_t word = bit_words[(static_cast<size_t>(d.block_offset_start) + block_x) * chunk_words + w];
      const bool to_left = (word >> lane) & 1u;
      cuda_data_index_to_leaf_index[cuda_data_indices_in_leaf[pos]] = to_left ? d.left_leaf_index : d.right_leaf_index;
    }
  }
}

template <int ROWS, bool MAP_ONLY = false>
__global__ void HybridSplitInnerBatchKernel(
  const CUDAHybridApplyDescriptor* descs,
  const data_size_t* cuda_data_indices_param,
  const data_size_t* block_to_left_offset_buffer_base,
  const data_size_t* block_to_right_offset_buffer_base,
  const uint16_t* block_to_left_offset,
  data_size_t* out_data_indices_param,
  const int num_split_descs,
  const int total_flat_blocks,
  int* cuda_data_index_to_leaf_index,
  const int write_leaf_map) {
  __shared__ uint16_t shared_warp_scan[WARPSIZE];
  if (total_flat_blocks > 0) {
    // host-launched flat grid (see the gen-bit-vector kernel)
    if (MAP_ONLY) {
      // cuda_plan key final_map_only: the map alone, the child windows are not written
      for (int flat = static_cast<int>(blockIdx.x); flat < total_flat_blocks;
           flat += static_cast<int>(gridDim.x)) {
        const int desc_index = HybridFlatBlockDesc(descs, num_split_descs, flat);
        const CUDAHybridApplyDescriptor d = descs[desc_index];
        HybridLeafMapChunk<ROWS>(d, static_cast<unsigned int>(flat - d.flat_block_start),
          cuda_data_indices_param, block_to_left_offset, cuda_data_index_to_leaf_index);
      }
    } else if (write_leaf_map != 0) {
      for (int flat = static_cast<int>(blockIdx.x); flat < total_flat_blocks;
           flat += static_cast<int>(gridDim.x)) {
        const int desc_index = HybridFlatBlockDesc(descs, num_split_descs, flat);
        const CUDAHybridApplyDescriptor d = descs[desc_index];
        HybridSplitInnerChunk<true, ROWS>(d, static_cast<unsigned int>(flat - d.flat_block_start),
          cuda_data_indices_param, block_to_left_offset_buffer_base,
          block_to_right_offset_buffer_base, block_to_left_offset,
          out_data_indices_param, cuda_data_index_to_leaf_index, shared_warp_scan);
      }
    } else {
      for (int flat = static_cast<int>(blockIdx.x); flat < total_flat_blocks;
           flat += static_cast<int>(gridDim.x)) {
        const int desc_index = HybridFlatBlockDesc(descs, num_split_descs, flat);
        const CUDAHybridApplyDescriptor d = descs[desc_index];
        HybridSplitInnerChunk<false, ROWS>(d, static_cast<unsigned int>(flat - d.flat_block_start),
          cuda_data_indices_param, block_to_left_offset_buffer_base,
          block_to_right_offset_buffer_base, block_to_left_offset,
          out_data_indices_param, cuda_data_index_to_leaf_index, shared_warp_scan);
      }
    }
    return;
  }
  const data_size_t* cuda_data_indices = cuda_data_indices_param;
  data_size_t* out_data_indices_in_leaf = out_data_indices_param;
  const CUDAHybridApplyDescriptor d = descs[blockIdx.y];
  if (static_cast<int>(blockIdx.x) >= d.num_blocks) {
    return;
  }
  HybridSplitInnerChunk<false, ROWS>(d, blockIdx.x, cuda_data_indices,
    block_to_left_offset_buffer_base, block_to_right_offset_buffer_base,
    block_to_left_offset, out_data_indices_in_leaf, cuda_data_index_to_leaf_index,
    shared_warp_scan);
}

// Batched apply always points child structs at the main index array. Each
// split uses one warp, retaining the ordinary kernel's lane-to-field mapping.
// the per-split body of HybridSplitTreeStructureBatchKernel (global_thread_index in [0, 32)); also run by warp 0
// of the split's struct block in HybridSplitInnerFusedBatchKernel
template <bool USE_NCCL_REDUCE, bool USE_GRAD_DISCRETIZED>
__device__ __forceinline__ void HybridSplitTreeStructureSplit(
  const CUDAHybridApplyDescriptor& d,
  const unsigned int global_thread_index,
  data_size_t* cuda_leaf_data_start,
  data_size_t* cuda_leaf_num_data,
  const data_size_t* cuda_data_indices_main,
  const int num_total_bin,
  hist_t* cuda_hist, hist_t** cuda_hist_pool,
  double* cuda_leaf_output,
  int* cuda_split_info_buffer,
  int* split_info_mirror,
  const int32_t* out_leaf_gh = nullptr) {
  WriteSplitTreeStructure<USE_NCCL_REDUCE, USE_GRAD_DISCRETIZED>(
    global_thread_index, d.left_leaf_index, d.right_leaf_index,
    cuda_leaf_data_start, cuda_leaf_num_data, cuda_data_indices_main, cuda_data_indices_main,
    true, d.best_split_info, d.smaller_leaf_splits, d.larger_leaf_splits,
    num_total_bin, cuda_hist, cuda_hist_pool, cuda_leaf_output, cuda_split_info_buffer, out_leaf_gh);
  if (split_info_mirror != nullptr) {
    // cuda_plan key readback_fused: the split's 18 ints, written above by lanes of this warp, into the mapped host
    // staging FinishSplitBatch reads (all 32 lanes run this body; the warp barrier orders their stores)
    __syncwarp();
    if (global_thread_index < 18) {
      split_info_mirror[global_thread_index] =
        reinterpret_cast<const volatile int*>(cuda_split_info_buffer)[global_thread_index];
    }
  }
}

template <bool USE_NCCL_REDUCE, bool USE_GRAD_DISCRETIZED>
__global__ void HybridSplitTreeStructureBatchKernel(
  const CUDAHybridApplyDescriptor* descs,
  data_size_t* cuda_leaf_data_start,
  data_size_t* cuda_leaf_num_data,
  const data_size_t* cuda_data_indices_main_param,
  const int num_total_bin,
  hist_t* cuda_hist, hist_t** cuda_hist_pool,
  double* cuda_leaf_output,
  int* cuda_split_info_buffer_base,
  int* split_info_mirror_base) {
  const CUDAHybridApplyDescriptor d = descs[blockIdx.x];
  const data_size_t* cuda_data_indices_main = cuda_data_indices_main_param;
  int* cuda_split_info_buffer = cuda_split_info_buffer_base + 18 * blockIdx.x;
  int* split_info_mirror = split_info_mirror_base != nullptr ? split_info_mirror_base + 18 * blockIdx.x : nullptr;
  HybridSplitTreeStructureSplit<USE_NCCL_REDUCE, USE_GRAD_DISCRETIZED>(
    d, threadIdx.x, cuda_leaf_data_start, cuda_leaf_num_data, cuda_data_indices_main, num_total_bin,
    cuda_hist, cuda_hist_pool, cuda_leaf_output, cuda_split_info_buffer, split_info_mirror);
}

// selective grow-then-prune: rewrite the data-index-to-leaf-index entries of the
// collapsed subtree windows (blockIdx.y indexes windows; blocks beyond a window's
// own row count exit early). The window rows in the main index array are exactly
// the subtree's rows (child regions nest inside the parent region).
__global__ void CollapseLeafWindowsKernel(
  const CUDACollapseWindow* windows,
  const data_size_t* cuda_data_indices,
  int* cuda_data_index_to_leaf_index) {
  const CUDACollapseWindow w = windows[blockIdx.y];
  const data_size_t local_index = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (local_index < w.count) {
    cuda_data_index_to_leaf_index[cuda_data_indices[w.start + local_index]] = w.target_leaf;
  }
}

__global__ void UndoEmptySplitMetaKernel(
  const int left_leaf_index,
  const int right_leaf_index,
  const data_size_t orig_num_data,
  const data_size_t orig_data_start,
  const bool restore_hist_from_right,
  data_size_t* cuda_leaf_num_data,
  data_size_t* cuda_leaf_data_start,
  data_size_t* cuda_leaf_data_end,
  hist_t** cuda_hist_pool) {
  cuda_leaf_num_data[left_leaf_index] = orig_num_data;
  cuda_leaf_data_start[left_leaf_index] = orig_data_start;
  cuda_leaf_data_end[left_leaf_index] = orig_data_start + orig_num_data;
  cuda_leaf_num_data[right_leaf_index] = 0;
  cuda_leaf_data_start[right_leaf_index] = orig_data_start;
  cuda_leaf_data_end[right_leaf_index] = orig_data_start;
  if (restore_hist_from_right) {
    cuda_hist_pool[left_leaf_index] = cuda_hist_pool[right_leaf_index];
  }
}

void CUDADataPartition::UndoEmptySplit(
    const int left_leaf_index,
    const int right_leaf_index,
    const data_size_t orig_num_data,
    const data_size_t orig_data_start,
    const bool restore_hist_from_right) {
  if (indices_copy_done_event_ != nullptr) {
    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(cuda_streams_[0], indices_copy_done_event_, 0));
  }
  UndoEmptySplitMetaKernel<<<1, 1, 0, cuda_streams_[0]>>>(
      left_leaf_index,
      right_leaf_index,
      orig_num_data,
      orig_data_start,
      restore_hist_from_right,
      cuda_leaf_num_data_.RawData(),
      cuda_leaf_data_start_.RawData(),
      cuda_leaf_data_end_.RawData(),
      cuda_hist_pool_.RawData());
  if (orig_num_data > 0) {
    CollapseLeafWindows({{orig_data_start, orig_num_data, left_leaf_index}});
  }
  SynchronizeCUDAStream(cuda_streams_[0], __FILE__, __LINE__);
  if (cur_num_leaves_ > 1) {
    --cur_num_leaves_;
  }
}

void CUDADataPartition::ResetForClassicRetry() {
  pending_post_prune_new_leaves_ = 0;
  post_prune_leaf_map_active_ = false;
  pending_gap_block_dim_ = 0;
  pending_device_level_role_undo_ = false;
  level_partition_pending_ = false;
  level_shared_gaps_valid_ = false;
  leaf_gh_valid_ = false;
  cur_num_leaves_ = 1;
  if (use_bagging_) {
    RestoreBagOrder();
    if (!leaf_map_zero_dead_) {
      LaunchFillDataIndexToLeafIndex();
    }
  }
  BeforeTrain();
  if (exec_stream_ != nullptr) {
    SynchronizeCUDAStream(exec_stream_, __FILE__, __LINE__);
  } else {
    SynchronizeCUDADevice(__FILE__, __LINE__);
  }
}

void CUDADataPartition::CollapseLeafWindows(const std::vector<CUDACollapseWindow>& windows) {
  EnsureLevelPartitioned();  // cuda_plan key final_map_only
  level_shared_gaps_valid_ = false;  // cuda_plan key gap_copy_once: writes outside the batched level apply
  const int num_windows = static_cast<int>(windows.size());
  if (num_windows <= 0) {
    return;
  }
  host_collapse_windows_ = windows;
  if (cuda_collapse_windows_.Size() < windows.size()) {
    cuda_collapse_windows_.Resize(std::max(windows.size(),
      static_cast<size_t>(num_leaves_ / 2 + 2)));
  }
  // async H2D on the apply stream: ordered before the kernel below and any later
  // batched apply of the same level (same stream). The host staging buffer is
  // only rewritten after the next full sync, and a pageable async H2D returns
  // only once the data is staged, so reuse is safe.
  CopyFromHostToCUDADeviceAsync<CUDACollapseWindow>(
    cuda_collapse_windows_.RawData(), host_collapse_windows_.data(),
    windows.size(), cuda_streams_[0], __FILE__, __LINE__);
  data_size_t max_count = 0;
  for (const CUDACollapseWindow& w : windows) {
    max_count = std::max(max_count, w.count);
  }
  if (max_count <= 0) {
    return;  // multi-GPU: none of the collapsed leaves' rows are on this rank
  }
  const int max_blocks = (max_count + SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION - 1) /
    SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION;
  const dim3 grid(static_cast<unsigned int>(max_blocks), static_cast<unsigned int>(num_windows));
  CollapseLeafWindowsKernel<<<grid, SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION, 0, cuda_streams_[0]>>>(
    cuda_collapse_windows_.RawDataReadOnly(), cuda_data_indices_.RawData(),
    cuda_data_index_to_leaf_index_.RawData());
}

// HybridSplitInnerBatchKernel's host-launched flat grid with two
// more kinds of flat id. [0, num_struct_blocks): HybridSplitTreeStructureBatchKernel's body for split flat in warp 0
// (its inputs, the aggregate's child counts and starts and the level's split infos, are final before this kernel; it
// writes the tree-structure outputs nobody here reads), first so its short dependent chain overlaps the partition.
// Then the splits' chunks; then, from num_struct_blocks + total_flat_blocks on, gap_flat_blocks ROWS * blockDim.x-row
// chunks of the gap descriptors (descs + num_split_descs, flat_block_start counted from total_flat_blocks), each row
// copied from the old main array to the out buffer at the same offset (HybridCopyDataIndicesBatchKernel's copy). Gap
// ranges are disjoint from every split window, so the order of the kinds does not matter.
#define FALCATA_SPLIT_INNER_FUSED_PARAMS \
  const CUDAHybridApplyDescriptor* descs, \
  const data_size_t* cuda_data_indices, \
  const data_size_t* block_to_left_offset_buffer_base, \
  const data_size_t* block_to_right_offset_buffer_base, \
  const uint16_t* block_to_left_offset, \
  data_size_t* out_data_indices, \
  int num_split_descs, \
  int total_flat_blocks, \
  int* cuda_data_index_to_leaf_index, \
  const int write_leaf_map, \
  const bool dl_map_only, \
  int num_gap_descs, \
  int gap_flat_blocks, \
  int num_struct_blocks, \
  data_size_t* cuda_leaf_data_start, \
  data_size_t* cuda_leaf_num_data, \
  const int num_total_bin, \
  hist_t* cuda_hist, hist_t** cuda_hist_pool, \
  double* cuda_leaf_output, \
  int* cuda_split_info_buffer_base, \
  int* split_info_mirror_base, \
  const CUDADeviceLevelState* dls, \
  const CUDADeviceLevelConfig* dl_cfg, \
  const int32_t* in_leaf_gh, \
  const int32_t* raw_quant_gh, \
  int32_t* out_leaf_gh
#define FALCATA_SPLIT_INNER_FUSED_ARGS \
  descs, cuda_data_indices, block_to_left_offset_buffer_base, block_to_right_offset_buffer_base, \
  block_to_left_offset, out_data_indices, num_split_descs, total_flat_blocks, cuda_data_index_to_leaf_index, \
  write_leaf_map, dl_map_only, num_gap_descs, gap_flat_blocks, num_struct_blocks, cuda_leaf_data_start, cuda_leaf_num_data, \
  num_total_bin, cuda_hist, cuda_hist_pool, cuda_leaf_output, cuda_split_info_buffer_base, \
  split_info_mirror_base, dls, dl_cfg, in_leaf_gh, raw_quant_gh, out_leaf_gh
// DL (cuda_plan key device_levels): a device level's launch; the host-launched instantiations (DL false) compile
// without the device-count reads and the descriptors' block
// GH_MODE (cuda_plan key partition_pack_gh): 0 = disabled, 1 = level 0 (gather raw_quant_gh), 2 = level >= 1 (coalesced in_leaf_gh)
template <int ROWS, bool USE_NCCL_REDUCE, bool USE_GRAD_DISCRETIZED, int BLOCK = 0, bool DL = false, int GH_MODE = 0>
__device__ __forceinline__ void HybridSplitInnerFusedBatchBody(FALCATA_SPLIT_INNER_FUSED_PARAMS,
                                                               uint16_t* shared_warp_scan) {
  const unsigned int block_dim = BLOCK > 0 ? static_cast<unsigned int>(BLOCK) : blockDim.x;
  // cuda_plan key device_levels: the level's counts from the device (the launch is worst-case; num_struct_blocks
  // is then a flag: the tree-structure ids are the level's splits) and the split infos at the level's slab base
  if constexpr (DL) {
    num_split_descs = dls->live_splits;
    total_flat_blocks = dls->total_flat_blocks;
    num_gap_descs = dls->num_gaps;
    gap_flat_blocks = dls->gap_flat_blocks;
    num_struct_blocks = num_struct_blocks > 0 ? dls->live_splits : 0;
    cuda_split_info_buffer_base += 18 * dls->split_info_base;
  }
  const int all_flat_blocks = (DL && dl_map_only && write_leaf_map == 0)
                                ? num_struct_blocks
                                : (num_struct_blocks + total_flat_blocks + gap_flat_blocks);
  // cuda_plan key device_levels (dl_cfg != nullptr): the launch's first block (the first one resident) writes the
  // children's search descriptors (DeviceLevelPairsBlock) while the others partition: it reads only the aggregate's
  // counts and the level's split infos, and the construct after this kernel reads its output
  int id_first = static_cast<int>(blockIdx.x);
  int id_stride = static_cast<int>(gridDim.x);
  if constexpr (DL) {
    if (blockIdx.x == 0) {
      if (dl_cfg->nccl_child_counts == nullptr) {
        DeviceLevelPairsBlock(*dl_cfg, dls->levels_applied - 1);
      }
      return;
    }
    id_first -= 1;
    id_stride -= 1;
  }
  for (int id = id_first; id < all_flat_blocks; id += id_stride) {
    if (id < num_struct_blocks) {
      if (threadIdx.x < 32) {
        HybridSplitTreeStructureSplit<USE_NCCL_REDUCE, USE_GRAD_DISCRETIZED>(
          descs[id], threadIdx.x, cuda_leaf_data_start, cuda_leaf_num_data, out_data_indices, num_total_bin,
          cuda_hist, cuda_hist_pool, cuda_leaf_output, cuda_split_info_buffer_base + 18 * id,
          split_info_mirror_base != nullptr ? split_info_mirror_base + 18 * id : nullptr,
          GH_MODE != 0 ? out_leaf_gh : nullptr);
      }
      continue;
    }
    const int flat = id - num_struct_blocks;
    if (flat >= total_flat_blocks) {
      const CUDAHybridApplyDescriptor* gap_descs = descs + num_split_descs;
      const CUDAHybridApplyDescriptor& d = gap_descs[HybridFlatBlockDesc(gap_descs, num_gap_descs, flat)];
      const data_size_t leaf_data_start = d.leaf_data_start;
      const data_size_t num_data_in_leaf = d.num_data_in_leaf;
      const data_size_t chunk_start = static_cast<data_size_t>(flat - d.flat_block_start) *
        static_cast<data_size_t>(ROWS * block_dim);
      data_size_t value[ROWS];
      int32_t gh_val[ROWS];
      (void)gh_val;
#pragma unroll
      for (int k = 0; k < ROWS; ++k) {
        const data_size_t pos = chunk_start + static_cast<data_size_t>(k * block_dim + threadIdx.x);
        value[k] = pos < num_data_in_leaf ? cuda_data_indices[leaf_data_start + pos] : 0;
        if constexpr (GH_MODE == 2) {
          gh_val[k] = pos < num_data_in_leaf ? __ldg(in_leaf_gh + leaf_data_start + pos) : 0;
        }
      }
      if constexpr (GH_MODE == 1) {
#pragma unroll
        for (int k = 0; k < ROWS; ++k) {
          const data_size_t pos = chunk_start + static_cast<data_size_t>(k * block_dim + threadIdx.x);
          gh_val[k] = pos < num_data_in_leaf ? __ldg(raw_quant_gh + value[k]) : 0;
        }
      }
#pragma unroll
      for (int k = 0; k < ROWS; ++k) {
        const data_size_t pos = chunk_start + static_cast<data_size_t>(k * block_dim + threadIdx.x);
        if (pos < num_data_in_leaf) {
          if (!DL || !dl_map_only) {
            out_data_indices[leaf_data_start + pos] = value[k];
            if constexpr (GH_MODE != 0) {
              out_leaf_gh[leaf_data_start + pos] = gh_val[k];
            }
          }
          if constexpr (DL) {
            if (write_leaf_map != 0) {
              cuda_data_index_to_leaf_index[value[k]] = d.left_leaf_index;
            }
          }
        }
      }
      continue;
    }
    const int desc_index = HybridFlatBlockDesc(descs, num_split_descs, flat);
    const CUDAHybridApplyDescriptor d = descs[desc_index];
    if constexpr (DL) {
      if (dl_map_only) {
        // OLD parent rows: choose the child from the exact saved direction bit, not the future child boundary.
        HybridLeafMapChunk<ROWS>(d, static_cast<unsigned int>(flat - d.flat_block_start),
          cuda_data_indices, block_to_left_offset, cuda_data_index_to_leaf_index);
        continue;
      }
    }
    if (write_leaf_map != 0) {
      HybridSplitInnerChunk<true, ROWS, BLOCK, GH_MODE>(d, static_cast<unsigned int>(flat - d.flat_block_start),
        cuda_data_indices, block_to_left_offset_buffer_base,
        block_to_right_offset_buffer_base, block_to_left_offset,
        out_data_indices, cuda_data_index_to_leaf_index, shared_warp_scan,
        in_leaf_gh, raw_quant_gh, out_leaf_gh);
    } else {
      HybridSplitInnerChunk<false, ROWS, BLOCK, GH_MODE>(d, static_cast<unsigned int>(flat - d.flat_block_start),
        cuda_data_indices, block_to_left_offset_buffer_base,
        block_to_right_offset_buffer_base, block_to_left_offset,
        out_data_indices, cuda_data_index_to_leaf_index, shared_warp_scan,
        in_leaf_gh, raw_quant_gh, out_leaf_gh);
    }
  }
}

template <int ROWS, bool USE_NCCL_REDUCE, bool USE_GRAD_DISCRETIZED, bool DL = false, int GH_MODE = 0>
__global__ void __launch_bounds__(SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION) HybridSplitInnerFusedBatchKernel(
  FALCATA_SPLIT_INNER_FUSED_PARAMS) {
  PdlWaitForProducer();  // cuda_plan key pdl_level_chain: the aggregate's offsets are complete and visible
  __shared__ uint16_t shared_warp_scan[WARPSIZE];
  HybridSplitInnerFusedBatchBody<ROWS, USE_NCCL_REDUCE, USE_GRAD_DISCRETIZED, 0, DL, GH_MODE>(
    FALCATA_SPLIT_INNER_FUSED_ARGS, shared_warp_scan);
}

// cuda_plan key apply_inner_rows: the same kernel at twice the rows per thread (each 1024-row chunk taken by half
// as many threads), under the launch bound of that smaller block, so it keeps every row of a thread's chunk in
// flight in registers. The default build's bound (a 1024-thread block) caps it at 64 registers, which with
// apply_row_batch's 4-row, 256-thread blocks leaves fewer blocks resident than the SM's thread limit allows; the
// host takes the wider build only where the occupancy API gives it strictly more rows in flight per SM (resident
// blocks x threads x rows) at the launch's block size (ApplyRowsTakes). The chunk -> (pass, thread) mapping
// keeps ballot word r / 32 and bit r % 32 for chunk row r at any rows per thread (the gen-bit kernel's layout), and
// the same rows, positions and stores: bit-identical.
template <int ROWS, bool USE_NCCL_REDUCE, bool USE_GRAD_DISCRETIZED, bool DL = false, int GH_MODE = 0>
__global__ void __launch_bounds__(SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION / ROWS)
HybridSplitInnerFusedBatchRowsKernel(
  FALCATA_SPLIT_INNER_FUSED_PARAMS) {
  PdlWaitForProducer();  // cuda_plan key pdl_level_chain: the aggregate's offsets are complete and visible
  __shared__ uint16_t shared_warp_scan[WARPSIZE];
  HybridSplitInnerFusedBatchBody<ROWS, USE_NCCL_REDUCE, USE_GRAD_DISCRETIZED,
                                 SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION / ROWS, DL, GH_MODE>(
    FALCATA_SPLIT_INNER_FUSED_ARGS, shared_warp_scan);
}

// cuda_plan keys apply_inner_rows / apply_genbit_rows: whether the wide build (wide_rows rows per thread, wide_block
// threads) keeps strictly more rows in flight per SM than the default build (rows, block) on the current device
// (occupancy API, memoized per device, kernel and block size)
template <typename WideFn, typename BaseFn>
bool ApplyRowsTakes(const WideFn wide, const int wide_block, const int wide_rows, const BaseFn base,
                    const int block, const int rows) {
  if (wide_block < WARPSIZE || wide_block * wide_rows != block * rows) {
    return false;
  }
  int device = 0;
  CUDASUCCESS_OR_FATAL(cudaGetDevice(&device));
  struct Entry {
    int device;
    const void* kernel;
    int block;
    bool take;
  };
  static thread_local std::vector<Entry> entries;
  const void* key = reinterpret_cast<const void*>(wide);
  for (const Entry& e : entries) {
    if (e.device == device && e.kernel == key && e.block == wide_block) {
      return e.take;
    }
  }
  int wide_blocks = 0;
  int base_blocks = 0;
  CUDASUCCESS_OR_FATAL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&wide_blocks, wide, wide_block, 0));
  CUDASUCCESS_OR_FATAL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&base_blocks, base, block, 0));
  const bool take = static_cast<int64_t>(wide_blocks) * wide_block * wide_rows >
                    static_cast<int64_t>(base_blocks) * block * rows;
  entries.push_back({device, key, wide_block, take});
  return take;
}

template <int ROWS, bool USE_NCCL_REDUCE, bool USE_GRAD_DISCRETIZED, bool DL, int GH_MODE = 0>
void LaunchHybridSplitInnerFusedBatchKernelT(
  const unsigned int grid, const int block, cudaStream_t stream,
  const CUDAHybridApplyDescriptor* descs, const data_size_t* cuda_data_indices,
  const data_size_t* block_to_left_offset_buffer_base, const data_size_t* block_to_right_offset_buffer_base,
  const uint16_t* block_to_left_offset, data_size_t* out_data_indices, const int num_split_descs,
  const int total_flat_blocks, int* cuda_data_index_to_leaf_index, const int write_leaf_map,
  const bool dl_map_only,
  const int num_gap_descs, const int gap_flat_blocks, const int num_struct_blocks,
  data_size_t* cuda_leaf_data_start, data_size_t* cuda_leaf_num_data, const int num_total_bin,
  hist_t* cuda_hist, hist_t** cuda_hist_pool, double* cuda_leaf_output, int* cuda_split_info_buffer_base,
  int* split_info_mirror_base, const CUDADeviceLevelState* dls, const CUDADeviceLevelConfig* dl_cfg,
  const int32_t* in_leaf_gh, const int32_t* raw_quant_gh, int32_t* out_leaf_gh);

template <int ROWS, bool USE_NCCL_REDUCE, bool USE_GRAD_DISCRETIZED, int GH_MODE = 0>
void LaunchHybridSplitInnerFusedBatchKernel(
  const unsigned int grid, const int block, cudaStream_t stream,
  const CUDAHybridApplyDescriptor* descs, const data_size_t* cuda_data_indices,
  const data_size_t* block_to_left_offset_buffer_base, const data_size_t* block_to_right_offset_buffer_base,
  const uint16_t* block_to_left_offset, data_size_t* out_data_indices, const int num_split_descs,
  const int total_flat_blocks, int* cuda_data_index_to_leaf_index, const int write_leaf_map,
  const bool dl_map_only,
  const int num_gap_descs, const int gap_flat_blocks, const int num_struct_blocks,
  data_size_t* cuda_leaf_data_start, data_size_t* cuda_leaf_num_data, const int num_total_bin,
  hist_t* cuda_hist, hist_t** cuda_hist_pool, double* cuda_leaf_output, int* cuda_split_info_buffer_base,
  int* split_info_mirror_base, const CUDADeviceLevelState* dls, const CUDADeviceLevelConfig* dl_cfg,
  const int32_t* in_leaf_gh, const int32_t* raw_quant_gh, int32_t* out_leaf_gh) {
  if (dls != nullptr) {
    // cuda_plan key device_levels: device-driven level instantiations (single-GPU and NCCL multi-GPU)
    LaunchHybridSplitInnerFusedBatchKernelT<ROWS, USE_NCCL_REDUCE, USE_GRAD_DISCRETIZED, true, GH_MODE>(
      grid, block, stream, FALCATA_SPLIT_INNER_FUSED_ARGS);
    return;
  }
  LaunchHybridSplitInnerFusedBatchKernelT<ROWS, USE_NCCL_REDUCE, USE_GRAD_DISCRETIZED, false, GH_MODE>(
    grid, block, stream, FALCATA_SPLIT_INNER_FUSED_ARGS);
}

template <int ROWS, bool USE_NCCL_REDUCE, bool USE_GRAD_DISCRETIZED, bool DL, int GH_MODE>
void LaunchHybridSplitInnerFusedBatchKernelT(
  const unsigned int grid, const int block, cudaStream_t stream,
  const CUDAHybridApplyDescriptor* descs, const data_size_t* cuda_data_indices,
  const data_size_t* block_to_left_offset_buffer_base, const data_size_t* block_to_right_offset_buffer_base,
  const uint16_t* block_to_left_offset, data_size_t* out_data_indices, const int num_split_descs,
  const int total_flat_blocks, int* cuda_data_index_to_leaf_index, const int write_leaf_map,
  const bool dl_map_only,
  const int num_gap_descs, const int gap_flat_blocks, const int num_struct_blocks,
  data_size_t* cuda_leaf_data_start, data_size_t* cuda_leaf_num_data, const int num_total_bin,
  hist_t* cuda_hist, hist_t** cuda_hist_pool, double* cuda_leaf_output, int* cuda_split_info_buffer_base,
  int* split_info_mirror_base, const CUDADeviceLevelState* dls, const CUDADeviceLevelConfig* dl_cfg,
  const int32_t* in_leaf_gh, const int32_t* raw_quant_gh, int32_t* out_leaf_gh) {
  auto* kernel = HybridSplitInnerFusedBatchKernel<ROWS, USE_NCCL_REDUCE, USE_GRAD_DISCRETIZED, DL, GH_MODE>;
  // cuda_plan key pdl_level_chain: a programmatic dependent of the offset aggregate launched just before
  const bool pdl = PdlLevelChainEnabled();
  if constexpr (ROWS > 1) {
    // cuda_plan key apply_inner_rows: the apply_row_batch launch at twice its rows per thread
    constexpr int kWideRows = 2 * ROWS;
    auto* wide = HybridSplitInnerFusedBatchRowsKernel<kWideRows, USE_NCCL_REDUCE, USE_GRAD_DISCRETIZED, DL, GH_MODE>;
    const int wide_block = block * ROWS / kWideRows;
    // the wide build's compile-time block size must be the launch's
    if (FalcataPlan::Get().apply_inner_rows && wide_block == SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION / kWideRows &&
        ApplyRowsTakes(wide, wide_block, kWideRows, kernel, block, ROWS)) {
      LaunchLevelChainKernel(pdl, wide, dim3(grid), dim3(wide_block), 0, stream, FALCATA_SPLIT_INNER_FUSED_ARGS);
      return;
    }
  }
  LaunchLevelChainKernel(pdl, kernel, dim3(grid), dim3(block), 0, stream, FALCATA_SPLIT_INNER_FUSED_ARGS);
}
#undef FALCATA_SPLIT_INNER_FUSED_ARGS
#undef FALCATA_SPLIT_INNER_FUSED_PARAMS

// region copy at identical offsets (src and dst share the main array layout);
// used to carry terminal (non-split) leaves' regions from the old main index
// array into the out buffer before it is swapped in as the new main array
__global__ void HybridCopyDataIndicesBatchKernel(
  const CUDAHybridApplyDescriptor* descs,
  const data_size_t* src_data_indices_param,
  data_size_t* dst_data_indices_param) {
  const data_size_t* src_data_indices = src_data_indices_param;
  data_size_t* dst_data_indices = dst_data_indices_param;
  const CUDAHybridApplyDescriptor d = descs[blockIdx.y];
  if (static_cast<int>(blockIdx.x) >= d.num_blocks) {
    return;
  }
  const data_size_t local_data_index = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (local_data_index < d.num_data_in_leaf) {
    dst_data_indices[d.leaf_data_start + local_data_index] =
      src_data_indices[d.leaf_data_start + local_data_index];
  }
}

void CUDADataPartition::LaunchSplitLevelBatchedKernels(const int num_splits, const int max_num_blocks,
                                                       const int num_gaps, const int max_gap_blocks,
                                                       const int total_flat_blocks,
                                                       const int gap_flat_blocks,
                                                       const bool write_leaf_map,
                                                       const bool map_only,
                                                       const CUDADeviceLevelState* dls,
                                                       const CUDADeviceLevelConfig* dl_cfg,
                                                       const bool dl_map_only, const bool whole_joint_grid_bound,
                                                       const int joint_leaves, const bool skip_gh_scatter) {
  // Under seq_eval_score, dl_map_only runs with write_leaf_map=false (struct-only: no leaf_map scatter or index partition).
  CHECK(!dl_map_only || (dls != nullptr && !map_only));
  // cuda_plan key device_levels (dls != nullptr): the counts above are the level's worst case (grid sizing only);
  // the kernels read the live ones from dls
  const CUDAHybridApplyDescriptor* descs = cuda_apply_descs_.RawDataReadOnly();
  // flat 1D grid over the level's REAL chunk count (grid-stride in-kernel):
  // the old (largest leaf's blocks x num_splits) grid is mostly empty blocks
  // at skewed deep levels
  const unsigned int flat_grid = static_cast<unsigned int>(
    total_flat_blocks < 8192 ? total_flat_blocks : 8192);
  constexpr int block_dim = SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION;
  // out buffer of this level == new main array after the caller's swap
  data_size_t* new_main_indices = cuda_out_data_indices_in_leaf_.RawData();
  // the level is preceded by the best-split readback's device synchronize (and followed by FinishSplitBatch's,
  // or, under split_counts_early, by its aggregate-event wait), but wait on the last recorded copy event anyway so
  // a still-in-flight per-split CopyDataIndicesKernel can never race the scratch
  // (cuda_plan key device_levels: a device level runs on this stream behind the previous one, and its enqueue may be
  // captured into a graph, where an event recorded outside the capture cannot be waited on)
  if (indices_copy_done_event_ != nullptr && dls == nullptr) {
    CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(cuda_streams_[0], indices_copy_done_event_, 0));
  }
  // cuda_plan key readback_fused: the tree-structure kernel below also writes the level's split info into the mapped
  // staging FinishSplitBatch reads (requested by the caller for this level only)
  int* split_info_mirror = nullptr;
  if (split_info_mirror_requested_ && dls == nullptr) {
    split_info_mirror_requested_ = false;
    EnsurePinnedSplitInfoCapacity(static_cast<size_t>(num_splits) * 18);
    split_info_mirror = pinned_split_info_device_;
  }
  split_info_mirror_written_ = split_info_mirror != nullptr;
  // cuda_plan key split_counts_early: the aggregate kernel writes the staging instead of the tree-structure body
  // (single GPU only: slots 16/17 are the global counts under NCCL)
  int* aggregate_mirror = nullptr;
  if (split_info_early_requested_ && split_info_mirror != nullptr && nccl_communicator_ == nullptr) {
    aggregate_mirror = split_info_mirror;
    split_info_mirror = nullptr;
  }
  split_info_early_requested_ = false;
  split_info_early_written_ = aggregate_mirror != nullptr;
  // cuda_plan key apply_row_batch: each chunk of block_dim rows taken by block_dim / 4 threads of 4 rows
  constexpr int kApplyRows = 4;
  const bool apply_row_batch = FalcataPlan::Get().apply_row_batch;
  // cuda_plan key apply_genbit_rows: the flat gen-bit at twice apply_row_batch's rows per thread with a compile-time
  // block, where the occupancy API gives it strictly more rows in flight per SM than the default build
  constexpr int kGenBitWideRows = 2 * kApplyRows;
  if (flat_grid > 0) {
    if (apply_row_batch && FalcataPlan::Get().apply_genbit_rows &&
        ApplyRowsTakes(HybridGenBitVectorFlatRowsKernel<kGenBitWideRows>, block_dim / kGenBitWideRows, kGenBitWideRows,
                       HybridGenBitVectorUpdateLeafIndexBatchKernel<kApplyRows>, block_dim / kApplyRows, kApplyRows)) {
      // Activate feature-grouped gen-bit scheduling when the level's column working set exceeds 2x L2
      // cache and splits reuse features across leaves (avoids sort launch overhead on L2-resident datasets).
      const int64_t est_working_set_bytes =
        static_cast<int64_t>(num_data_) * static_cast<int64_t>(std::min(num_splits, num_features_));
      const bool use_feature_order =
        (num_splits >= 16 && num_splits <= kGenBitOrderMaxSplits) &&
        num_features_ > 0 && num_splits * 2 >= num_features_ &&
        l2_cache_bytes_ > 0 && est_working_set_bytes > static_cast<int64_t>(l2_cache_bytes_) * 2 &&
        cuda_genbit_order_.Size() >= static_cast<size_t>(kGenBitOrderMaxSplits);
      int* genbit_order_ptr = nullptr;
      int* genbit_prefix_ptr = nullptr;
      if (use_feature_order) {
        genbit_order_ptr = cuda_genbit_order_.RawData();
        genbit_prefix_ptr = cuda_genbit_flat_prefix_.RawData();
        BuildGenBitFeatureOrderKernel<<<1, 256, 0, cuda_streams_[0]>>>(
          descs, num_splits, dls, genbit_order_ptr, genbit_prefix_ptr);
        auto* genbit = dls != nullptr ? HybridGenBitVectorFlatRowsKernel<kGenBitWideRows, true, true> :
                                        HybridGenBitVectorFlatRowsKernel<kGenBitWideRows, false, true>;
        genbit<<<flat_grid, block_dim / kGenBitWideRows, 0, cuda_streams_[0]>>>(
          descs, cuda_data_indices_.RawData(), cuda_block_to_left_offset_.RawData(),
          cuda_block_data_to_left_offset_.RawData(), cuda_block_data_to_right_offset_.RawData(), num_splits,
          total_flat_blocks, dls, genbit_order_ptr, genbit_prefix_ptr);
      } else {
        auto* genbit = dls != nullptr ? HybridGenBitVectorFlatRowsKernel<kGenBitWideRows, true, false> :
                                        HybridGenBitVectorFlatRowsKernel<kGenBitWideRows, false, false>;
        genbit<<<flat_grid, block_dim / kGenBitWideRows, 0, cuda_streams_[0]>>>(
          descs, cuda_data_indices_.RawData(), cuda_block_to_left_offset_.RawData(),
          cuda_block_data_to_left_offset_.RawData(), cuda_block_data_to_right_offset_.RawData(), num_splits,
          total_flat_blocks, dls, nullptr, nullptr);
      }
    } else if (apply_row_batch) {
      HybridGenBitVectorUpdateLeafIndexBatchKernel<kApplyRows><<<flat_grid, block_dim / kApplyRows, 0, cuda_streams_[0]>>>(
        descs, cuda_data_indices_.RawData(), cuda_block_to_left_offset_.RawData(),
        cuda_block_data_to_left_offset_.RawData(), cuda_block_data_to_right_offset_.RawData(),
        cuda_data_index_to_leaf_index_.RawData(), num_splits, total_flat_blocks, dls);
    } else {
      HybridGenBitVectorUpdateLeafIndexBatchKernel<1><<<flat_grid, block_dim, 0, cuda_streams_[0]>>>(
        descs, cuda_data_indices_.RawData(), cuda_block_to_left_offset_.RawData(),
        cuda_block_data_to_left_offset_.RawData(), cuda_block_data_to_right_offset_.RawData(),
        cuda_data_index_to_leaf_index_.RawData(), num_splits, total_flat_blocks, dls);
    }
  }
  // cuda_plan key aggregate_load_first: block sized to the largest split's num_blocks + 1 entries at most
  // kAggregatePerThread per thread (a multiple of 32 threads up to AGGREGATE_BLOCK_SIZE_DATA_PARTITION); larger
  // splits keep the original kernel. The fewest entries per thread whose block covers the largest split: 3 (more
  // loads in flight, shorter add chains), else 6 (12 measured slower on the sibling lineage: more registers, half
  // the threads)
  constexpr int kAggregatePerThreadShort = 3;
  constexpr int kAggregatePerThread = 6;
  const int64_t max_entries = static_cast<int64_t>(max_num_blocks) + 1;
  if (FalcataPlan::Get().aggregate_load_first &&
      max_entries <= static_cast<int64_t>(AGGREGATE_BLOCK_SIZE_DATA_PARTITION) * kAggregatePerThread) {
    const bool short_runs =
      max_entries <= static_cast<int64_t>(AGGREGATE_BLOCK_SIZE_DATA_PARTITION) * kAggregatePerThreadShort;
    const int per_thread = short_runs ? kAggregatePerThreadShort : kAggregatePerThread;
    const int64_t needed = (max_entries + per_thread - 1) / per_thread;
    const int threads = static_cast<int>(std::min<int64_t>(AGGREGATE_BLOCK_SIZE_DATA_PARTITION,
      std::max<int64_t>(WARPSIZE, (needed + WARPSIZE - 1) / WARPSIZE * WARPSIZE)));
    const auto kernel = short_runs ? HybridAggregateBlockOffsetLoadFirstKernel<kAggregatePerThreadShort> :
                                     HybridAggregateBlockOffsetLoadFirstKernel<kAggregatePerThread>;
    // cuda_plan key pdl_level_chain: a programmatic dependent of the gen-bit kernel launched just before
    LaunchLevelChainKernel(PdlLevelChainEnabled(), kernel, dim3(num_splits), dim3(threads), 0, cuda_streams_[0],
      descs, cuda_block_data_to_left_offset_.RawData(), cuda_block_data_to_right_offset_.RawData(),
      cuda_leaf_data_start_.RawData(), cuda_leaf_data_end_.RawData(), cuda_leaf_num_data_.RawData(),
      cuda_level_smaller_counts_.RawData(), aggregate_mirror, dls);
  } else {
    HybridAggregateBlockOffsetBatchKernel<<<num_splits, AGGREGATE_BLOCK_SIZE_DATA_PARTITION, 0, cuda_streams_[0]>>>(
      descs, cuda_block_data_to_left_offset_.RawData(), cuda_block_data_to_right_offset_.RawData(),
      cuda_leaf_data_start_.RawData(), cuda_leaf_data_end_.RawData(), cuda_leaf_num_data_.RawData(),
      cuda_level_smaller_counts_.RawData(), aggregate_mirror, dls);
  }
  if (aggregate_mirror != nullptr) {
    // FinishSplitBatch waits on this instead of the device (split_counts_early)
    CUDASUCCESS_OR_FATAL(cudaEventRecord(aggregate_done_event_, cuda_streams_[0]));
  }
  // the tree-structure update and the gap copy as extra flat ids of the partition kernel. cuda_plan key
  // final_map_only (map_only): only the row -> leaf map is written, not the
  // children's index windows (no partition, no gap copy below; the caller guarantees nothing reads them), by the
  // unfused map-only split-inner kernel followed by the unfused tree-structure kernel
  const bool struct_fused = !map_only;
  const bool gap_fused = !map_only && num_gaps > 0 && gap_flat_blocks > 0;
  // cuda_plan key device_levels: only the fused tree-structure and gap ids read the device counts
  CHECK(dls == nullptr || (struct_fused && gap_fused));
  if (struct_fused || gap_fused) {
    if (dls != nullptr && write_leaf_map) {
      // Whole-tree static final apply: warm every real row's map sector before the scattered child/gap stores,
      // as the host map-only route does. Early/stump unrolls still run their complete fallback mapper afterward.
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(cuda_data_index_to_leaf_index_.RawData(), 0,
        static_cast<size_t>(num_data_) * sizeof(int), cuda_streams_[0]));
    }
    const int num_struct_blocks = struct_fused ? num_splits : 0;
    const int fused_gap_flat_blocks = gap_fused ? gap_flat_blocks : 0;
    const bool dl_struct_only = dls != nullptr && dl_map_only && !write_leaf_map;
    const int all_flat_blocks = dl_struct_only
                                  ? num_struct_blocks
                                  : (num_struct_blocks + total_flat_blocks + fused_gap_flat_blocks);
    // (cuda_plan key device_levels: one more block for the children's descriptors, dl_cfg)
    unsigned int fused_grid = static_cast<unsigned int>(all_flat_blocks < 8192 ? all_flat_blocks : 8192) +
      (dl_cfg != nullptr ? 1u : 0u);
    const int rows = apply_row_batch ? kApplyRows : 1;
    // Whole root-start growth only: selected parents and terminal gaps partition at most N rows, with
    // S + G <= cur_leaves <= num_splits (the level's static maximum). Both descriptor flat counts and
    // every base/wide fused variant use 1024-row chunks. Thus S + split_flat + gap_flat is bounded by
    // ceil(N / 1024) + 2 * num_splits - 1. Keep a positive worker grid and the separate controller CTA;
    // the existing id += gridDim.x - 1 loop still visits EVERY actual descriptor/chunk without truncation.
    // dl_cfg is a DEVICE pointer: the caller supplies this host bool, never read dl_cfg on the host.
    if (!dl_struct_only && whole_joint_grid_bound && dls != nullptr && dl_cfg != nullptr &&
        SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION == 1024 && (block_dim / rows) * rows == 1024) {
      const int64_t root_chunks = (static_cast<int64_t>(num_data_) + 1023) / 1024;
      // (joint_leaves: the level's most leaves where it exceeds its most splits, selective levels: S + G <= that)
      const int64_t level_leaves = joint_leaves > 0 ? joint_leaves : num_splits;
      const int64_t joint_workers =
        std::max<int64_t>(1, root_chunks + static_cast<int64_t>(num_splits) + level_leaves - 1);
      fused_grid = static_cast<unsigned int>(std::min<int64_t>(8192, joint_workers)) + 1u;
    }
    const bool nccl = nccl_communicator_ != nullptr;
    // cuda_plan key partition_pack_gh: scatter quantized (grad, hess) alongside data_indices into the parallel
    // ping-pong buffer (level 0 reads raw_quant_gh; level >= 1 reads coalesced in_leaf_gh). Skipped on map_only /
    // final levels where no child histogram is constructed.
    const bool do_pack_gh = cuda_raw_quant_gh_ != nullptr && !map_only && !dl_map_only && !write_leaf_map &&
      !skip_gh_scatter && use_quantized_grad_;
    const int gh_mode = !do_pack_gh ? 0 : (leaf_gh_valid_ ? 2 : 1);
    const int32_t* in_leaf_gh = gh_mode == 2 ? cuda_leaf_gh_.RawDataReadOnly() : nullptr;
    const int32_t* raw_quant_gh = gh_mode == 1 ? cuda_raw_quant_gh_ : nullptr;
    int32_t* out_leaf_gh = gh_mode != 0 ? cuda_out_leaf_gh_.RawData() : nullptr;
    auto launch = [&](auto launcher) {
      launcher(fused_grid, block_dim / rows, cuda_streams_[0], descs, cuda_data_indices_.RawData(),
               cuda_block_data_to_left_offset_.RawData(), cuda_block_data_to_right_offset_.RawData(),
               cuda_block_to_left_offset_.RawData(), new_main_indices, num_splits, total_flat_blocks,
               cuda_data_index_to_leaf_index_.RawData(), write_leaf_map ? 1 : 0, dl_map_only, num_gaps, fused_gap_flat_blocks,
               num_struct_blocks, cuda_leaf_data_start_.RawData(), cuda_leaf_num_data_.RawData(), num_total_bin_,
               cuda_hist_, cuda_hist_pool_.RawData(), cuda_leaf_output_.RawData(),
               cuda_split_info_buffer_.RawData(), split_info_mirror, dls, dl_cfg,
               in_leaf_gh, raw_quant_gh, out_leaf_gh);
    };
    auto launch_quant = [&](auto fn0, auto fn1, auto fn2) {
      if (gh_mode == 2) {
        launch(fn2);
      } else if (gh_mode == 1) {
        launch(fn1);
      } else {
        launch(fn0);
      }
    };
    if (apply_row_batch) {
      if (nccl && use_quantized_grad_) {
        launch_quant(LaunchHybridSplitInnerFusedBatchKernel<kApplyRows, true, true, 0>,
                     LaunchHybridSplitInnerFusedBatchKernel<kApplyRows, true, true, 1>,
                     LaunchHybridSplitInnerFusedBatchKernel<kApplyRows, true, true, 2>);
      } else if (nccl) {
        launch(LaunchHybridSplitInnerFusedBatchKernel<kApplyRows, true, false, 0>);
      } else if (use_quantized_grad_) {
        launch_quant(LaunchHybridSplitInnerFusedBatchKernel<kApplyRows, false, true, 0>,
                     LaunchHybridSplitInnerFusedBatchKernel<kApplyRows, false, true, 1>,
                     LaunchHybridSplitInnerFusedBatchKernel<kApplyRows, false, true, 2>);
      } else {
        launch(LaunchHybridSplitInnerFusedBatchKernel<kApplyRows, false, false, 0>);
      }
    } else {
      if (nccl && use_quantized_grad_) {
        launch_quant(LaunchHybridSplitInnerFusedBatchKernel<1, true, true, 0>,
                     LaunchHybridSplitInnerFusedBatchKernel<1, true, true, 1>,
                     LaunchHybridSplitInnerFusedBatchKernel<1, true, true, 2>);
      } else if (nccl) {
        launch(LaunchHybridSplitInnerFusedBatchKernel<1, true, false, 0>);
      } else if (use_quantized_grad_) {
        launch_quant(LaunchHybridSplitInnerFusedBatchKernel<1, false, true, 0>,
                     LaunchHybridSplitInnerFusedBatchKernel<1, false, true, 1>,
                     LaunchHybridSplitInnerFusedBatchKernel<1, false, true, 2>);
      } else {
        launch(LaunchHybridSplitInnerFusedBatchKernel<1, false, false, 0>);
      }
    }
  } else if (!map_only || write_leaf_map) {
    LaunchLevelSplitInnerKernel(num_splits, total_flat_blocks, write_leaf_map, map_only);
  }
  if (struct_fused) {
    // written by the partition kernel above
  } else if (nccl_communicator_ != nullptr && use_quantized_grad_) {
    HybridSplitTreeStructureBatchKernel<true, true><<<num_splits, 32, 0, cuda_streams_[0]>>>(
      descs, cuda_leaf_data_start_.RawData(), cuda_leaf_num_data_.RawData(),
      new_main_indices, num_total_bin_, cuda_hist_, cuda_hist_pool_.RawData(),
      cuda_leaf_output_.RawData(), cuda_split_info_buffer_.RawData(), split_info_mirror);
  } else if (nccl_communicator_ != nullptr) {
    HybridSplitTreeStructureBatchKernel<true, false><<<num_splits, 32, 0, cuda_streams_[0]>>>(
      descs, cuda_leaf_data_start_.RawData(), cuda_leaf_num_data_.RawData(),
      new_main_indices, num_total_bin_, cuda_hist_, cuda_hist_pool_.RawData(),
      cuda_leaf_output_.RawData(), cuda_split_info_buffer_.RawData(), split_info_mirror);
  } else if (use_quantized_grad_) {
    HybridSplitTreeStructureBatchKernel<false, true><<<num_splits, 32, 0, cuda_streams_[0]>>>(
      descs, cuda_leaf_data_start_.RawData(), cuda_leaf_num_data_.RawData(),
      new_main_indices, num_total_bin_, cuda_hist_, cuda_hist_pool_.RawData(),
      cuda_leaf_output_.RawData(), cuda_split_info_buffer_.RawData(), split_info_mirror);
  } else {
    HybridSplitTreeStructureBatchKernel<false, false><<<num_splits, 32, 0, cuda_streams_[0]>>>(
      descs, cuda_leaf_data_start_.RawData(), cuda_leaf_num_data_.RawData(),
      new_main_indices, num_total_bin_, cuda_hist_, cuda_hist_pool_.RawData(),
      cuda_leaf_output_.RawData(), cuda_split_info_buffer_.RawData(), split_info_mirror);
  }
  if (!map_only && !gap_fused) {
    LaunchLevelGapCopyKernel(num_splits, num_gaps, max_gap_blocks);
  }
  if (dls == nullptr) {
    // (a device level's enqueue may be captured: an event recorded inside a capture cannot be waited on outside it)
    CUDASUCCESS_OR_FATAL(cudaEventRecord(indices_copy_done_event_, cuda_streams_[0]));
  }
}

void CUDADataPartition::LaunchDeviceLevelApply(const int max_splits, const CUDADeviceLevelState* dls,
                                               const CUDADeviceLevelConfig* dl_cfg, const bool write_leaf_map,
                                               const bool dl_map_only, const bool whole_joint_grid_bound,
                                               const int joint_leaves, const bool skip_gh_scatter) {
  EnsureLevelPartitioned();  // cuda_plan key final_map_only (nothing is pending before a non-final level)
  // the level's worst case: its splits partition at most the whole root window, so their chunks number at most
  // ceil(rows / 1024) + max_splits, a split's blocks at most ceil(rows / 1024), and the gaps (at most one per split
  // and one after the last) at most the same chunks again
  // (the full row count, not the tree's in-bag rows: the grids stay the same from tree to tree)
  const data_size_t root_chunks = (num_data_ + SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION - 1) /
    SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION;
  const int max_num_blocks = static_cast<int>(root_chunks);
  const int flat_bound = static_cast<int>(root_chunks) + max_splits;
  const bool do_pack_gh = cuda_raw_quant_gh_ != nullptr && !dl_map_only && !write_leaf_map &&
    !skip_gh_scatter && use_quantized_grad_;
  LaunchSplitLevelBatchedKernels(max_splits, max_num_blocks, max_splits + 1, max_num_blocks, flat_bound,
                                 flat_bound + 1, write_leaf_map, /*map_only=*/false, dls, dl_cfg, dl_map_only, whole_joint_grid_bound,
                                 joint_leaves, skip_gh_scatter);
  // Preserve K enqueue swaps, including no-op levels. FinishDeviceLevels corrects K to applied R; only a
  // validated positive static-final map-only completion then undoes ONE more swap before publishing repair.
  cuda_data_indices_.Swap(&cuda_out_data_indices_in_leaf_);
  cuda_leaf_gh_.Swap(&cuda_out_leaf_gh_);
  leaf_gh_valid_ = do_pack_gh;
}

void CUDADataPartition::LaunchLevelSplitInnerKernel(const int num_splits, const int total_flat_blocks,
                                                    const bool write_leaf_map, const bool map_only) {
  if (total_flat_blocks <= 0) {
    return;
  }
  const CUDAHybridApplyDescriptor* descs = cuda_apply_descs_.RawDataReadOnly();
  const unsigned int flat_grid = static_cast<unsigned int>(
    total_flat_blocks < 8192 ? total_flat_blocks : 8192);
  constexpr int block_dim = SPLIT_INDICES_BLOCK_SIZE_DATA_PARTITION;
  constexpr int kApplyRows = 4;  // see LaunchSplitLevelBatchedKernels
  data_size_t* new_main_indices = cuda_out_data_indices_in_leaf_.RawData();
  if (map_only) {
    // cuda_plan key final_map_only: the map alone (no child windows). Its rows are a random subset of every 32-byte
    // sector of the map, so a scatter into lines evicted since the tree start makes L2 fetch each sector from DRAM
    // first (~60 us at 3.5M rows); a full-sector clear just before brings the lines in without reads. Every entry
    // is rewritten before the tree end reads the map: this pass covers the rows of the leaves split here, the
    // residual-leaf map pass (MaterializeHybridLeafMapSubset, early or at the tree end) every other leaf's rows,
    // and the main index array holds every row of the tree in one of those leaves' ranges (no bagging).
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(cuda_data_index_to_leaf_index_.RawData(), 0,
      cuda_data_index_to_leaf_index_.Size() * sizeof(int), cuda_streams_[0]));
    if (FalcataPlan::Get().apply_row_batch) {
      HybridSplitInnerBatchKernel<kApplyRows, true><<<flat_grid, block_dim / kApplyRows, 0, cuda_streams_[0]>>>(
        descs, cuda_data_indices_.RawData(), cuda_block_data_to_left_offset_.RawData(),
        cuda_block_data_to_right_offset_.RawData(), cuda_block_to_left_offset_.RawData(),
        new_main_indices, num_splits, total_flat_blocks, cuda_data_index_to_leaf_index_.RawData(), 1);
    } else {
      HybridSplitInnerBatchKernel<1, true><<<flat_grid, block_dim, 0, cuda_streams_[0]>>>(
        descs, cuda_data_indices_.RawData(), cuda_block_data_to_left_offset_.RawData(),
        cuda_block_data_to_right_offset_.RawData(), cuda_block_to_left_offset_.RawData(),
        new_main_indices, num_splits, total_flat_blocks, cuda_data_index_to_leaf_index_.RawData(), 1);
    }
  } else if (FalcataPlan::Get().apply_row_batch) {
    HybridSplitInnerBatchKernel<kApplyRows><<<flat_grid, block_dim / kApplyRows, 0, cuda_streams_[0]>>>(
      descs, cuda_data_indices_.RawData(), cuda_block_data_to_left_offset_.RawData(),
      cuda_block_data_to_right_offset_.RawData(), cuda_block_to_left_offset_.RawData(),
      new_main_indices, num_splits, total_flat_blocks,
      cuda_data_index_to_leaf_index_.RawData(), write_leaf_map ? 1 : 0);
  } else {
    HybridSplitInnerBatchKernel<1><<<flat_grid, block_dim, 0, cuda_streams_[0]>>>(
      descs, cuda_data_indices_.RawData(), cuda_block_data_to_left_offset_.RawData(),
      cuda_block_data_to_right_offset_.RawData(), cuda_block_to_left_offset_.RawData(),
      new_main_indices, num_splits, total_flat_blocks,
      cuda_data_index_to_leaf_index_.RawData(), write_leaf_map ? 1 : 0);
  }
}

void CUDADataPartition::LaunchLevelGapCopyKernel(const int num_splits, const int num_gaps, const int max_gap_blocks,
                                                const int saved_block_dim) {
  if (num_gaps > 0 && max_gap_blocks > 0) {
    // gap descriptors follow the split descriptors in cuda_apply_descs_; gap_copy_once can split a gap into several
    // descriptors, so their count is checked against the grid's y limit here, not only the split count
    CHECK_LE(num_gaps, 65535);
    const dim3 gap_grid(static_cast<unsigned int>(max_gap_blocks), static_cast<unsigned int>(num_gaps));
    // Descriptor num_blocks uses its creation width; a DL pending receipt passes that width explicitly.
    const int block_dim = saved_block_dim > 0 ? saved_block_dim : GapCopyBlockDim();
    HybridCopyDataIndicesBatchKernel<<<gap_grid, block_dim, 0, cuda_streams_[0]>>>(
      cuda_apply_descs_.RawDataReadOnly() + num_splits, cuda_data_indices_.RawData(),
      cuda_out_data_indices_in_leaf_.RawData());
  }
}

void CUDADataPartition::EnsureLevelPartitioned() {
  if (!level_partition_pending_) {
    if (pending_post_prune_new_leaves_ > 0) {
      const int nl = pending_post_prune_new_leaves_;
      pending_post_prune_new_leaves_ = 0;
      LaunchMergePostPrunedLeafWindows(pending_post_prune_map_, nl);
    }
    return;
  }
  // cuda_plan key final_map_only: a reader of the child windows after all -- run the level's partition now from
  // the state it left (descriptors, direction bits and block offsets are untouched since; the map is written)
  level_partition_pending_ = false;
  pending_device_level_role_undo_ = false;  // assignment replacement or repair consumes DL role ownership
  LaunchLevelSplitInnerKernel(pending_num_splits_, pending_total_flat_blocks_, false, false);
  LaunchLevelGapCopyKernel(pending_num_splits_, pending_num_gaps_, pending_max_gap_blocks_, pending_gap_block_dim_);
  pending_gap_block_dim_ = 0;
  CUDASUCCESS_OR_FATAL(cudaEventRecord(indices_copy_done_event_, cuda_streams_[0]));
  cuda_data_indices_.Swap(&cuda_out_data_indices_in_leaf_);
  cuda_leaf_gh_.Swap(&cuda_out_leaf_gh_);
  leaf_gh_valid_ = false;
  level_shared_gaps_valid_ = false;
  if (pending_post_prune_new_leaves_ > 0) {
    const int nl = pending_post_prune_new_leaves_;
    pending_post_prune_new_leaves_ = 0;
    LaunchMergePostPrunedLeafWindows(pending_post_prune_map_, nl);
  }
}

namespace {

template <bool USE_BAGGING, bool USE_SMEM>
__global__ void RemapPostPrunedLeafMapKernel(
  const data_size_t* __restrict__ used_indices,
  const int* __restrict__ old_to_new,
  const int orig_num_leaves,
  int* __restrict__ leaf_map,
  const data_size_t num_rows) {
  extern __shared__ int s_map[];
  if constexpr (USE_SMEM) {
    for (int i = static_cast<int>(threadIdx.x); i < orig_num_leaves; i += static_cast<int>(blockDim.x)) {
      s_map[i] = old_to_new[i];
    }
    __syncthreads();
  }
  const data_size_t stride = static_cast<data_size_t>(gridDim.x) * static_cast<data_size_t>(blockDim.x);
  for (data_size_t idx = static_cast<data_size_t>(blockIdx.x) * static_cast<data_size_t>(blockDim.x) +
                         static_cast<data_size_t>(threadIdx.x);
       idx < num_rows; idx += stride) {
    const data_size_t row = USE_BAGGING ? used_indices[idx] : idx;
    const int old_leaf = leaf_map[row];
    leaf_map[row] = USE_SMEM ? s_map[old_leaf] : __ldg(old_to_new + old_leaf);
  }
}

__global__ void MergePostPrunedLeafWindowsSmemKernel(
  const int* __restrict__ old_to_new,
  const int orig_num_leaves,
  const int new_num_leaves,
  data_size_t* __restrict__ leaf_data_start,
  data_size_t* __restrict__ leaf_num_data,
  data_size_t* __restrict__ leaf_data_end) {
  extern __shared__ data_size_t s_buf[];
  data_size_t* s_start = s_buf;
  data_size_t* s_count = s_buf + new_num_leaves;
  for (int nl = static_cast<int>(threadIdx.x); nl < new_num_leaves; nl += static_cast<int>(blockDim.x)) {
    s_start[nl] = INT_MAX;
    s_count[nl] = 0;
  }
  __syncthreads();
  for (int old_l = static_cast<int>(threadIdx.x); old_l < orig_num_leaves; old_l += static_cast<int>(blockDim.x)) {
    const data_size_t cnt = leaf_num_data[old_l];
    if (cnt > 0) {
      const int nl = old_to_new[old_l];
      const data_size_t st = leaf_data_start[old_l];
      atomicMin(&s_start[nl], st);
      atomicAdd(&s_count[nl], cnt);
    }
  }
  __syncthreads();
  for (int nl = static_cast<int>(threadIdx.x); nl < new_num_leaves; nl += static_cast<int>(blockDim.x)) {
    const data_size_t cnt = s_count[nl];
    const data_size_t st = cnt > 0 ? s_start[nl] : 0;
    leaf_data_start[nl] = st;
    leaf_num_data[nl] = cnt;
    leaf_data_end[nl] = st + cnt;
  }
  for (int l = new_num_leaves + static_cast<int>(threadIdx.x); l < orig_num_leaves; l += static_cast<int>(blockDim.x)) {
    leaf_data_start[l] = 0;
    leaf_num_data[l] = 0;
    leaf_data_end[l] = 0;
  }
}

__global__ void MergePostPrunedLeafWindowsGlobalInitKernel(
  const int new_num_leaves,
  data_size_t* __restrict__ new_start,
  data_size_t* __restrict__ new_count) {
  const int nl = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (nl < new_num_leaves) {
    new_start[nl] = INT_MAX;
    new_count[nl] = 0;
  }
}

__global__ void MergePostPrunedLeafWindowsGlobalAccumKernel(
  const int* __restrict__ old_to_new,
  const int orig_num_leaves,
  const data_size_t* __restrict__ leaf_data_start,
  const data_size_t* __restrict__ leaf_num_data,
  data_size_t* __restrict__ new_start,
  data_size_t* __restrict__ new_count) {
  const int old_l = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (old_l < orig_num_leaves) {
    const data_size_t cnt = leaf_num_data[old_l];
    if (cnt > 0) {
      const int nl = old_to_new[old_l];
      atomicMin(&new_start[nl], leaf_data_start[old_l]);
      atomicAdd(&new_count[nl], cnt);
    }
  }
}

__global__ void MergePostPrunedLeafWindowsGlobalWriteKernel(
  const int orig_num_leaves,
  const int new_num_leaves,
  const data_size_t* __restrict__ new_start,
  const data_size_t* __restrict__ new_count,
  data_size_t* __restrict__ leaf_data_start,
  data_size_t* __restrict__ leaf_num_data,
  data_size_t* __restrict__ leaf_data_end) {
  const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx < new_num_leaves) {
    const data_size_t cnt = new_count[idx];
    const data_size_t st = cnt > 0 ? new_start[idx] : 0;
    leaf_data_start[idx] = st;
    leaf_num_data[idx] = cnt;
    leaf_data_end[idx] = st + cnt;
  } else if (idx < orig_num_leaves) {
    leaf_data_start[idx] = 0;
    leaf_num_data[idx] = 0;
    leaf_data_end[idx] = 0;
  }
}

}  // namespace

void CUDADataPartition::UploadPostPruneMapAsync(const std::vector<int>& old_to_new_leaf) {
  const size_t n = old_to_new_leaf.size();
  if (n == 0) {
    return;
  }
  if (cuda_post_prune_map_.Size() < n) {
    cuda_post_prune_map_.Resize(n);
  }
  if (pinned_post_prune_map_cap_ < n) {
    if (pinned_post_prune_map_ != nullptr) {
      if (exec_stream_ != nullptr) {
        CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(exec_stream_));
      } else {
        SynchronizeCUDADevice(__FILE__, __LINE__);
      }
      CUDASUCCESS_OR_FATAL(FreePinnedHost(pinned_post_prune_map_));
      pinned_post_prune_map_ = nullptr;
      pinned_post_prune_map_cap_ = 0;
    }
    const size_t cap = std::max<size_t>(n, std::max<size_t>(static_cast<size_t>(num_leaves_), 256));
    CUDASUCCESS_OR_FATAL(AllocatePinnedHost(reinterpret_cast<void**>(&pinned_post_prune_map_),
                                       cap * sizeof(int)));
    pinned_post_prune_map_cap_ = cap;
  }
  std::memcpy(pinned_post_prune_map_, old_to_new_leaf.data(), n * sizeof(int));
  CopyFromHostToCUDADeviceAsync<int>(cuda_post_prune_map_.RawData(), pinned_post_prune_map_,
                                     n, exec_stream_, __FILE__, __LINE__);
}

void CUDADataPartition::LaunchMergePostPrunedLeafWindows(
  const std::vector<int>& old_to_new_leaf, const int new_num_leaves) {
  const int orig_num_leaves = static_cast<int>(old_to_new_leaf.size());
  if (orig_num_leaves <= 0 || new_num_leaves <= 0) {
    return;
  }
  UploadPostPruneMapAsync(old_to_new_leaf);
  constexpr int kMaxSmemLeaves = 4096;
  if (new_num_leaves <= kMaxSmemLeaves) {
    const size_t smem_bytes = 2 * static_cast<size_t>(new_num_leaves) * sizeof(data_size_t);
    MergePostPrunedLeafWindowsSmemKernel<<<1, 256, smem_bytes, exec_stream_>>>(
      cuda_post_prune_map_.RawDataReadOnly(), orig_num_leaves, new_num_leaves,
      cuda_leaf_data_start_.RawData(), cuda_leaf_num_data_.RawData(), cuda_leaf_data_end_.RawData());
  } else {
    if (cuda_post_prune_new_start_.Size() < static_cast<size_t>(new_num_leaves)) {
      cuda_post_prune_new_start_.Resize(static_cast<size_t>(new_num_leaves));
      cuda_post_prune_new_count_.Resize(static_cast<size_t>(new_num_leaves));
    }
    const int init_blocks = (new_num_leaves + 255) / 256;
    const int orig_blocks = (orig_num_leaves + 255) / 256;
    MergePostPrunedLeafWindowsGlobalInitKernel<<<init_blocks, 256, 0, exec_stream_>>>(
      new_num_leaves, cuda_post_prune_new_start_.RawData(), cuda_post_prune_new_count_.RawData());
    MergePostPrunedLeafWindowsGlobalAccumKernel<<<orig_blocks, 256, 0, exec_stream_>>>(
      cuda_post_prune_map_.RawDataReadOnly(), orig_num_leaves,
      cuda_leaf_data_start_.RawDataReadOnly(), cuda_leaf_num_data_.RawDataReadOnly(),
      cuda_post_prune_new_start_.RawData(), cuda_post_prune_new_count_.RawData());
    MergePostPrunedLeafWindowsGlobalWriteKernel<<<orig_blocks, 256, 0, exec_stream_>>>(
      orig_num_leaves, new_num_leaves,
      cuda_post_prune_new_start_.RawDataReadOnly(), cuda_post_prune_new_count_.RawDataReadOnly(),
      cuda_leaf_data_start_.RawData(), cuda_leaf_num_data_.RawData(), cuda_leaf_data_end_.RawData());
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  cur_num_leaves_ = new_num_leaves;
}

void CUDADataPartition::RemapPostPrunedLeaves(
  const std::vector<int>& old_to_new_leaf, const int new_num_leaves,
  const bool remap_leaf_map, const bool merge_windows_now, const bool eager_remap_leaf_map) {
  const int orig_num_leaves = static_cast<int>(old_to_new_leaf.size());
  if (orig_num_leaves <= 0 || new_num_leaves <= 0) {
    return;
  }
  const bool do_merge_now = merge_windows_now || !level_partition_pending_;
  if (merge_windows_now && level_partition_pending_) {
    pending_post_prune_new_leaves_ = 0;
    EnsureLevelPartitioned();
  }
  const bool need_upload = remap_leaf_map || do_merge_now;
  if (need_upload) {
    UploadPostPruneMapAsync(old_to_new_leaf);
  }
  if (remap_leaf_map) {
    if (!eager_remap_leaf_map) {
      // Zero-cost hot path: fold old_to_new lookup into AddPredictionToScoreMappedKernel's shared memory,
      // eliminating the full-dataset read+write pass over cuda_data_index_to_leaf_index_.
      post_prune_leaf_map_active_ = true;
      post_prune_orig_num_leaves_ = orig_num_leaves;
    } else {
      post_prune_leaf_map_active_ = false;
      const data_size_t num_rows = root_num_data();
      if (num_rows > 0) {
        constexpr int kBlock = 256;
        constexpr int kMaxBlocks = 2048;
        constexpr int kMaxSmemMap = 8192;
        const int blocks_needed = static_cast<int>((num_rows + kBlock - 1) / kBlock);
        const int num_blocks = blocks_needed < kMaxBlocks ? blocks_needed : kMaxBlocks;
        if (orig_num_leaves <= kMaxSmemMap) {
          const size_t smem_bytes = static_cast<size_t>(orig_num_leaves) * sizeof(int);
          if (use_bagging_) {
            RemapPostPrunedLeafMapKernel<true, true><<<num_blocks, kBlock, smem_bytes, exec_stream_>>>(
              used_indices_, cuda_post_prune_map_.RawDataReadOnly(), orig_num_leaves,
              cuda_data_index_to_leaf_index_.RawData(), num_rows);
          } else {
            RemapPostPrunedLeafMapKernel<false, true><<<num_blocks, kBlock, smem_bytes, exec_stream_>>>(
              nullptr, cuda_post_prune_map_.RawDataReadOnly(), orig_num_leaves,
              cuda_data_index_to_leaf_index_.RawData(), num_rows);
          }
        } else {
          if (use_bagging_) {
            RemapPostPrunedLeafMapKernel<true, false><<<num_blocks, kBlock, 0, exec_stream_>>>(
              used_indices_, cuda_post_prune_map_.RawDataReadOnly(), orig_num_leaves,
              cuda_data_index_to_leaf_index_.RawData(), num_rows);
          } else {
            RemapPostPrunedLeafMapKernel<false, false><<<num_blocks, kBlock, 0, exec_stream_>>>(
              nullptr, cuda_post_prune_map_.RawDataReadOnly(), orig_num_leaves,
              cuda_data_index_to_leaf_index_.RawData(), num_rows);
          }
        }
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
      }
    }
  } else {
    post_prune_leaf_map_active_ = false;
  }
  if (do_merge_now) {
    pending_post_prune_new_leaves_ = 0;
    constexpr int kMaxSmemLeaves = 4096;
    if (new_num_leaves <= kMaxSmemLeaves) {
      const size_t smem_bytes = 2 * static_cast<size_t>(new_num_leaves) * sizeof(data_size_t);
      MergePostPrunedLeafWindowsSmemKernel<<<1, 256, smem_bytes, exec_stream_>>>(
        cuda_post_prune_map_.RawDataReadOnly(), orig_num_leaves, new_num_leaves,
        cuda_leaf_data_start_.RawData(), cuda_leaf_num_data_.RawData(), cuda_leaf_data_end_.RawData());
    } else {
      if (cuda_post_prune_new_start_.Size() < static_cast<size_t>(new_num_leaves)) {
        cuda_post_prune_new_start_.Resize(static_cast<size_t>(new_num_leaves));
        cuda_post_prune_new_count_.Resize(static_cast<size_t>(new_num_leaves));
      }
      const int init_blocks = (new_num_leaves + 255) / 256;
      const int orig_blocks = (orig_num_leaves + 255) / 256;
      MergePostPrunedLeafWindowsGlobalInitKernel<<<init_blocks, 256, 0, exec_stream_>>>(
        new_num_leaves, cuda_post_prune_new_start_.RawData(), cuda_post_prune_new_count_.RawData());
      MergePostPrunedLeafWindowsGlobalAccumKernel<<<orig_blocks, 256, 0, exec_stream_>>>(
        cuda_post_prune_map_.RawDataReadOnly(), orig_num_leaves,
        cuda_leaf_data_start_.RawDataReadOnly(), cuda_leaf_num_data_.RawDataReadOnly(),
        cuda_post_prune_new_start_.RawData(), cuda_post_prune_new_count_.RawData());
      MergePostPrunedLeafWindowsGlobalWriteKernel<<<orig_blocks, 256, 0, exec_stream_>>>(
        orig_num_leaves, new_num_leaves,
        cuda_post_prune_new_start_.RawDataReadOnly(), cuda_post_prune_new_count_.RawDataReadOnly(),
        cuda_leaf_data_start_.RawData(), cuda_leaf_num_data_.RawData(), cuda_leaf_data_end_.RawData());
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    cur_num_leaves_ = new_num_leaves;
  } else {
    pending_post_prune_map_ = old_to_new_leaf;
    pending_post_prune_new_leaves_ = new_num_leaves;
  }
}


// One pass per tree: write the row -> leaf map from the final leaf windows
// (sequential window reads + one 4-byte scatter per row, instead of the same
// scatter at EVERY level of the batched apply). blockIdx.x = leaf (grid y holds
// at most 65535 blocks, a tree more leaves); grid-stride over the leaf's window.
__global__ void MaterializeLeafMapKernel(
  const data_size_t* cuda_data_indices,
  const data_size_t* cuda_leaf_data_start,
  const data_size_t* cuda_leaf_num_data,
  int* cuda_data_index_to_leaf_index) {
  const int leaf = static_cast<int>(blockIdx.x);
  const data_size_t start = cuda_leaf_data_start[leaf];
  const data_size_t num = cuda_leaf_num_data[leaf];
  const data_size_t stride = static_cast<data_size_t>(gridDim.y) * blockDim.x;
  for (data_size_t j = static_cast<data_size_t>(blockIdx.y) * blockDim.x + threadIdx.x;
       j < num; j += stride) {
    cuda_data_index_to_leaf_index[cuda_data_indices[start + j]] = leaf;
  }
}

__global__ void MaterializeLeafMapSubsetKernel(
  const data_size_t* cuda_data_indices,
  const data_size_t* cuda_leaf_data_start,
  const data_size_t* cuda_leaf_num_data,
  const int* leaf_list,
  int* cuda_data_index_to_leaf_index) {
  const int leaf = leaf_list[blockIdx.x];
  const data_size_t start = cuda_leaf_data_start[leaf];
  const data_size_t num = cuda_leaf_num_data[leaf];
  const data_size_t stride = static_cast<data_size_t>(gridDim.y) * blockDim.x;
  for (data_size_t j = static_cast<data_size_t>(blockIdx.y) * blockDim.x + threadIdx.x;
       j < num; j += stride) {
    cuda_data_index_to_leaf_index[cuda_data_indices[start + j]] = leaf;
  }
}

void CUDADataPartition::MaterializeHybridLeafMapSubset(const std::vector<int>& leaves) {
  if (leaves.empty()) {
    return;
  }
  global_timer.Start("CUDADataPartition::MaterializeHybridLeafMap");
  if (cuda_materialize_leaf_list_.Size() < leaves.size()) {
    cuda_materialize_leaf_list_.Resize(leaves.size());
  }
  if (exec_stream_ != nullptr) {
    TreeStartStreamScope scope(exec_stream_);
    UploadTreeStartMeta<int>(cuda_materialize_leaf_list_.RawData(), leaves.data(), leaves.size());
  } else {
    UploadTreeStartMeta<int>(cuda_materialize_leaf_list_.RawData(), leaves.data(), leaves.size());
  }
  dim3 grid(static_cast<unsigned int>(leaves.size()), 64);
  // cuda_plan key leaf_map_small_blocks: same grid, quarter-size blocks (see the key)
  const int block_dim = FalcataPlan::Get().leaf_map_small_blocks ? 256 : FILL_INDICES_BLOCK_SIZE_DATA_PARTITION;
  MaterializeLeafMapSubsetKernel<<<grid, block_dim, 0, exec_stream_>>>(
    cuda_data_indices_.RawData(), cuda_leaf_data_start_.RawData(),
    cuda_leaf_num_data_.RawData(), cuda_materialize_leaf_list_.RawData(),
    cuda_data_index_to_leaf_index_.RawData());
  // cuda_plan key async_tree_start: the map's readers (score update, refit, linear trees) are later GPU work or
  // synchronous copies, ordered behind this kernel
  if (exec_stream_ == nullptr && !AsyncTreeStart()) {
    SynchronizeCUDADevice(__FILE__, __LINE__);
  }
  global_timer.Stop("CUDADataPartition::MaterializeHybridLeafMap");
}

void CUDADataPartition::MaterializeHybridLeafMap(const int num_leaves) {
  EnsureLevelPartitioned();  // cuda_plan key final_map_only: reads every leaf's window
  if (num_leaves <= 0) {
    return;
  }
  global_timer.Start("CUDADataPartition::MaterializeHybridLeafMap");
  dim3 grid(num_leaves, 64);
  const int block_dim = FalcataPlan::Get().leaf_map_small_blocks ? 256 : FILL_INDICES_BLOCK_SIZE_DATA_PARTITION;
  MaterializeLeafMapKernel<<<grid, block_dim, 0, exec_stream_>>>(
    cuda_data_indices_.RawData(), cuda_leaf_data_start_.RawData(),
    cuda_leaf_num_data_.RawData(), cuda_data_index_to_leaf_index_.RawData());
  if (exec_stream_ == nullptr && !AsyncTreeStart()) {  // see MaterializeHybridLeafMapSubset
    SynchronizeCUDADevice(__FILE__, __LINE__);
  }
  global_timer.Stop("CUDADataPartition::MaterializeHybridLeafMap");
}

template <bool USE_BAGGING>
__global__ void AddPredictionToScoreKernel(
  const data_size_t* data_indices_in_leaf,
  const double* leaf_value, double* cuda_scores,
  const int* cuda_data_index_to_leaf_index, const data_size_t num_data) {
  PdlWaitForProducer();  // cuda_plan key pdl_level_chain: the kernel before it on the stream is complete and visible
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next kernel of the chain may get resident
  const unsigned int threadIdx_x = threadIdx.x;
  const unsigned int blockIdx_x = blockIdx.x;
  const unsigned int blockDim_x = blockDim.x;
  const data_size_t local_data_index = static_cast<data_size_t>(blockIdx_x * blockDim_x + threadIdx_x);
  if (local_data_index < num_data) {
    if (USE_BAGGING) {
      const data_size_t global_data_index = data_indices_in_leaf[local_data_index];
      const int leaf_index = cuda_data_index_to_leaf_index[global_data_index];
      const double leaf_prediction_value = leaf_value[leaf_index];
      cuda_scores[global_data_index] += leaf_prediction_value;
    } else {
      const int leaf_index = cuda_data_index_to_leaf_index[local_data_index];
      const double leaf_prediction_value = leaf_value[leaf_index];
      cuda_scores[local_data_index] += leaf_prediction_value;
    }
  }
}

// Vector-leaf train-score update: one leaf lookup feeds every target's score
// plane (planes are [target][row], plane stride == the dataset's FULL row
// count -- under bagging num_data is only the bagged count, so the stride is
// passed separately). USE_BAGGING walks the partition's index list exactly
// like the scalar kernel above. old_to_new (null unless the tree was pruned):
// the pruned tree's leaf of each leaf index the row map still holds.
template <bool USE_BAGGING>
__global__ void AddPredictionToScoreVectorKernel(
  const data_size_t* data_indices_in_leaf,
  const double* leaf_values_vec, const int leaf_value_dim,
  const int* old_to_new, double* cuda_scores,
  const int* cuda_data_index_to_leaf_index, const data_size_t num_data,
  const data_size_t score_plane_stride) {
  const data_size_t local_data_index = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (local_data_index < num_data) {
    const data_size_t data_index = USE_BAGGING ?
      data_indices_in_leaf[local_data_index] : local_data_index;
    const int map_leaf_index = cuda_data_index_to_leaf_index[data_index];
    const int leaf_index = old_to_new == nullptr ? map_leaf_index : old_to_new[map_leaf_index];
    for (int target = 0; target < leaf_value_dim; ++target) {
      cuda_scores[static_cast<size_t>(target) * score_plane_stride + data_index] +=
        leaf_values_vec[static_cast<size_t>(leaf_index) * leaf_value_dim + target];
    }
  }
}

template <bool USE_BAGGING, bool USE_SMEM>
__global__ void AddPredictionToScoreMappedKernel(
  const data_size_t* __restrict__ data_indices_in_leaf,
  const double* __restrict__ leaf_value,
  const int* __restrict__ old_to_new,
  const int orig_num_leaves,
  double* __restrict__ cuda_scores,
  const int* __restrict__ cuda_data_index_to_leaf_index,
  const data_size_t num_data) {
  PdlWaitForProducer();  // cuda_plan key pdl_level_chain: the kernel before it on the stream is complete and visible
  extern __shared__ double s_leaf_val[];
  if constexpr (USE_SMEM) {
    for (int l = static_cast<int>(threadIdx.x); l < orig_num_leaves; l += static_cast<int>(blockDim.x)) {
      s_leaf_val[l] = leaf_value[old_to_new[l]];
    }
    __syncthreads();
  }
  const data_size_t local_data_index = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (local_data_index < num_data) {
    if constexpr (USE_BAGGING) {
      const data_size_t data_index = data_indices_in_leaf[local_data_index];
      const int old_leaf = cuda_data_index_to_leaf_index[data_index];
      cuda_scores[data_index] += USE_SMEM ? s_leaf_val[old_leaf] : leaf_value[__ldg(old_to_new + old_leaf)];
    } else {
      const int old_leaf = cuda_data_index_to_leaf_index[local_data_index];
      cuda_scores[local_data_index] += USE_SMEM ? s_leaf_val[old_leaf] : leaf_value[__ldg(old_to_new + old_leaf)];
    }
  }
}

void CUDADataPartition::LaunchAddPredictionToScoreKernel(const double* leaf_value, double* cuda_scores) {
  global_timer.Start("CUDADataPartition::AddPredictionToScoreKernel");
  const data_size_t num_data_in_root = root_num_data();
  if (num_data_in_root <= 0) {
    global_timer.Stop("CUDADataPartition::AddPredictionToScoreKernel");
    return;
  }
  const int num_blocks = (num_data_in_root + FILL_INDICES_BLOCK_SIZE_DATA_PARTITION - 1) / FILL_INDICES_BLOCK_SIZE_DATA_PARTITION;
  if (!post_prune_leaf_map_active_) {
    // cuda_plan key pdl_level_chain: a programmatic dependent of the kernel before it (the leaf value shrinkage)
    LaunchLevelChainKernel(PdlLevelChainEnabled(),
      use_bagging_ ? AddPredictionToScoreKernel<true> : AddPredictionToScoreKernel<false>, dim3(num_blocks),
      dim3(FILL_INDICES_BLOCK_SIZE_DATA_PARTITION), 0, exec_stream_,
      cuda_data_indices_.RawData(), leaf_value, cuda_scores, cuda_data_index_to_leaf_index_.RawData(), num_data_in_root);
  } else {
    constexpr int kMaxSmemLeaves = 4096;
    if (post_prune_orig_num_leaves_ <= kMaxSmemLeaves) {
      const size_t smem_bytes = static_cast<size_t>(post_prune_orig_num_leaves_) * sizeof(double);
      LaunchLevelChainKernel(PdlLevelChainEnabled(),
        use_bagging_ ? AddPredictionToScoreMappedKernel<true, true> : AddPredictionToScoreMappedKernel<false, true>,
        dim3(num_blocks), dim3(FILL_INDICES_BLOCK_SIZE_DATA_PARTITION), smem_bytes, exec_stream_,
        cuda_data_indices_.RawData(), leaf_value, cuda_post_prune_map_.RawDataReadOnly(), post_prune_orig_num_leaves_,
        cuda_scores, cuda_data_index_to_leaf_index_.RawData(), num_data_in_root);
    } else {
      LaunchLevelChainKernel(PdlLevelChainEnabled(),
        use_bagging_ ? AddPredictionToScoreMappedKernel<true, false> : AddPredictionToScoreMappedKernel<false, false>,
        dim3(num_blocks), dim3(FILL_INDICES_BLOCK_SIZE_DATA_PARTITION), 0, exec_stream_,
        cuda_data_indices_.RawData(), leaf_value, cuda_post_prune_map_.RawDataReadOnly(), post_prune_orig_num_leaves_,
        cuda_scores, cuda_data_index_to_leaf_index_.RawData(), num_data_in_root);
    }
  }
  // cuda_plan key async_tree_start: the score's consumers (the next gradients, any host copy) are stream-ordered
  // behind this kernel, so the host need not wait for it
  if (exec_stream_ == nullptr && !AsyncTreeStart()) {
    SynchronizeCUDADevice(__FILE__, __LINE__);
  }
  global_timer.Stop("CUDADataPartition::AddPredictionToScoreKernel");
}

void CUDADataPartition::LaunchAddPredictionToScoreVectorKernel(
  const double* leaf_values_vec, const int leaf_value_dim, double* cuda_scores) {
  global_timer.Start("CUDADataPartition::AddPredictionToScoreKernel");
  const data_size_t num_data_in_root = root_num_data();
  if (num_data_in_root <= 0) {
    global_timer.Stop("CUDADataPartition::AddPredictionToScoreKernel");
    return;
  }
  const int num_blocks = (num_data_in_root + FILL_INDICES_BLOCK_SIZE_DATA_PARTITION - 1) / FILL_INDICES_BLOCK_SIZE_DATA_PARTITION;
  const int* old_to_new = post_prune_leaf_map_active_ ? cuda_post_prune_map_.RawDataReadOnly() : nullptr;
  if (use_bagging_) {
    AddPredictionToScoreVectorKernel<true><<<num_blocks, FILL_INDICES_BLOCK_SIZE_DATA_PARTITION, 0, exec_stream_>>>(
      cuda_data_indices_.RawData(), leaf_values_vec, leaf_value_dim, old_to_new, cuda_scores,
      cuda_data_index_to_leaf_index_.RawData(), num_data_in_root, num_data_);
  } else {
    AddPredictionToScoreVectorKernel<false><<<num_blocks, FILL_INDICES_BLOCK_SIZE_DATA_PARTITION, 0, exec_stream_>>>(
      cuda_data_indices_.RawData(), leaf_values_vec, leaf_value_dim, old_to_new, cuda_scores,
      cuda_data_index_to_leaf_index_.RawData(), num_data_in_root, num_data_);
  }
  if (exec_stream_ == nullptr && !AsyncTreeStart()) {
    SynchronizeCUDADevice(__FILE__, __LINE__);
  }
  global_timer.Stop("CUDADataPartition::AddPredictionToScoreKernel");
}

namespace {

constexpr uint8_t kSeqEvalHasMissing = 1u;
constexpr uint8_t kSeqEvalDefaultLeft = 2u;
constexpr int kSeqEvalBlockSize = 256;
constexpr int kSeqEvalMaxGrid = 2048;
constexpr int kSeqEvalSmemMaxLeaves = 1024;

__global__ void AddConstantLeafFromPtrKernel(
  const double* __restrict__ leaf_value,
  double* __restrict__ cuda_scores,
  const data_size_t num_data) {
  PdlWaitForProducer();
  PdlLaunchDependents();
  const double val = __ldg(leaf_value);
  const data_size_t stride = static_cast<data_size_t>(blockDim.x) * static_cast<data_size_t>(gridDim.x);
  for (data_size_t row = static_cast<data_size_t>(blockIdx.x) * static_cast<data_size_t>(blockDim.x) +
                         static_cast<data_size_t>(threadIdx.x);
       row < num_data; row += stride) {
    cuda_scores[row] += val;
  }
}

template <int ROW_STRIDE, bool USE_SMEM>
__global__ void __launch_bounds__(kSeqEvalBlockSize) SeqEvalAddScoreKernel(
  const uint8_t* __restrict__ row_data,
  const int row_stride,
  const CUDASeqEvalNode* __restrict__ nodes,
  const int num_nodes,
  const double* __restrict__ leaf_value,
  const int num_leaves,
  double* __restrict__ cuda_scores,
  const data_size_t num_data) {
  PdlWaitForProducer();
  PdlLaunchDependents();
  extern __shared__ __align__(16) uint8_t smem[];
  CUDASeqEvalNode* s_nodes = nullptr;
  double* s_leaf_val = nullptr;
  if constexpr (USE_SMEM) {
    s_nodes = reinterpret_cast<CUDASeqEvalNode*>(smem);
    s_leaf_val = reinterpret_cast<double*>(smem + static_cast<size_t>(num_nodes) * sizeof(CUDASeqEvalNode));
    for (int i = static_cast<int>(threadIdx.x); i < num_nodes; i += static_cast<int>(blockDim.x)) {
      reinterpret_cast<uint4*>(s_nodes)[i] = __ldg(reinterpret_cast<const uint4*>(nodes) + i);
    }
    for (int i = static_cast<int>(threadIdx.x); i < num_leaves; i += static_cast<int>(blockDim.x)) {
      s_leaf_val[i] = __ldg(leaf_value + i);
    }
    __syncthreads();
  }
  const data_size_t grid_stride = static_cast<data_size_t>(blockDim.x) * static_cast<data_size_t>(gridDim.x);
  for (data_size_t row = static_cast<data_size_t>(blockIdx.x) * static_cast<data_size_t>(blockDim.x) +
                         static_cast<data_size_t>(threadIdx.x);
       row < num_data; row += grid_stride) {
    uint32_t r4 = 0u;
    uint2 r8 = make_uint2(0u, 0u);
    uint4 r16_0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 r16_1 = make_uint4(0u, 0u, 0u, 0u);
    const uint8_t* row_ptr = nullptr;
    if constexpr (ROW_STRIDE == 4) {
      r4 = __ldg(reinterpret_cast<const uint32_t*>(row_data) + static_cast<size_t>(row));
    } else if constexpr (ROW_STRIDE == 8) {
      r8 = __ldg(reinterpret_cast<const uint2*>(row_data) + static_cast<size_t>(row));
    } else if constexpr (ROW_STRIDE == 16) {
      r16_0 = __ldg(reinterpret_cast<const uint4*>(row_data) + static_cast<size_t>(row));
    } else if constexpr (ROW_STRIDE == 32) {
      const uint4* p = reinterpret_cast<const uint4*>(row_data) + static_cast<size_t>(row) * 2u;
      r16_0 = __ldg(p);
      r16_1 = __ldg(p + 1);
    } else {
      row_ptr = row_data + static_cast<size_t>(row) * static_cast<size_t>(row_stride);
    }
    int node = 0;
    while (node >= 0) {
      CUDASeqEvalNode n;
      if constexpr (USE_SMEM) {
        n = s_nodes[node];
      } else {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(nodes + node));
        memcpy(&n, &raw, sizeof(n));
      }
      const uint32_t col = static_cast<uint32_t>(n.col);
      uint32_t raw_bin;
      if constexpr (ROW_STRIDE == 4) {
        raw_bin = (r4 >> (col << 3)) & 0xffu;
      } else if constexpr (ROW_STRIDE == 8) {
        const uint32_t w = (col & 4u) ? r8.y : r8.x;
        raw_bin = (w >> ((col & 3u) << 3)) & 0xffu;
      } else if constexpr (ROW_STRIDE == 16) {
        const uint32_t w = (col & 8u) ? ((col & 4u) ? r16_0.w : r16_0.z)
                                      : ((col & 4u) ? r16_0.y : r16_0.x);
        raw_bin = (w >> ((col & 3u) << 3)) & 0xffu;
      } else if constexpr (ROW_STRIDE == 32) {
        const uint4& rq = (col & 16u) ? r16_1 : r16_0;
        const uint32_t w = (col & 8u) ? ((col & 4u) ? rq.w : rq.z)
                                      : ((col & 4u) ? rq.y : rq.x);
        raw_bin = (w >> ((col & 3u) << 3)) & 0xffu;
      } else {
        raw_bin = static_cast<uint32_t>(__ldg(row_ptr + col));
      }
      const uint32_t min_bin = static_cast<uint32_t>(n.min_bin);
      const uint32_t max_bin = static_cast<uint32_t>(n.max_bin);
      const uint32_t bin = (raw_bin >= min_bin && raw_bin <= max_bin)
                             ? static_cast<uint32_t>(static_cast<int>(raw_bin) + static_cast<int>(n.delta))
                             : static_cast<uint32_t>(n.most_freq_bin);
      bool go_left;
      if ((n.flags & kSeqEvalHasMissing) != 0u && bin == static_cast<uint32_t>(n.missing_bin)) {
        go_left = (n.flags & kSeqEvalDefaultLeft) != 0u;
      } else {
        go_left = bin <= static_cast<uint32_t>(n.threshold);
      }
      node = go_left ? static_cast<int>(n.left_child) : static_cast<int>(n.right_child);
    }
    const int leaf = ~node;
    cuda_scores[row] += USE_SMEM ? s_leaf_val[leaf] : __ldg(leaf_value + leaf);
  }
}

template <bool USE_SMEM>
void LaunchSeqEvalDispatch(
  const int row_stride,
  const uintptr_t row_ptr_addr,
  const int num_blocks,
  const size_t smem_bytes,
  cudaStream_t stream,
  const uint8_t* row_data,
  const CUDASeqEvalNode* nodes,
  const int num_nodes,
  const double* leaf_value,
  const int num_leaves,
  double* cuda_scores,
  const data_size_t num_data) {
  const bool pdl = PdlLevelChainEnabled();
  if (row_stride == 16 && (row_ptr_addr & 15u) == 0u) {
    LaunchLevelChainKernel(pdl, SeqEvalAddScoreKernel<16, USE_SMEM>, dim3(num_blocks), dim3(kSeqEvalBlockSize),
      smem_bytes, stream, row_data, row_stride, nodes, num_nodes, leaf_value, num_leaves, cuda_scores, num_data);
  } else if (row_stride == 32 && (row_ptr_addr & 15u) == 0u) {
    LaunchLevelChainKernel(pdl, SeqEvalAddScoreKernel<32, USE_SMEM>, dim3(num_blocks), dim3(kSeqEvalBlockSize),
      smem_bytes, stream, row_data, row_stride, nodes, num_nodes, leaf_value, num_leaves, cuda_scores, num_data);
  } else if (row_stride == 8 && (row_ptr_addr & 7u) == 0u) {
    LaunchLevelChainKernel(pdl, SeqEvalAddScoreKernel<8, USE_SMEM>, dim3(num_blocks), dim3(kSeqEvalBlockSize),
      smem_bytes, stream, row_data, row_stride, nodes, num_nodes, leaf_value, num_leaves, cuda_scores, num_data);
  } else if (row_stride == 4 && (row_ptr_addr & 3u) == 0u) {
    LaunchLevelChainKernel(pdl, SeqEvalAddScoreKernel<4, USE_SMEM>, dim3(num_blocks), dim3(kSeqEvalBlockSize),
      smem_bytes, stream, row_data, row_stride, nodes, num_nodes, leaf_value, num_leaves, cuda_scores, num_data);
  } else {
    LaunchLevelChainKernel(pdl, SeqEvalAddScoreKernel<0, USE_SMEM>, dim3(num_blocks), dim3(kSeqEvalBlockSize),
      smem_bytes, stream, row_data, row_stride, nodes, num_nodes, leaf_value, num_leaves, cuda_scores, num_data);
  }
}

}  // namespace

void CUDADataPartition::ReleaseSeqEvalStagingNoThrow() noexcept {
  for (int i = 0; i < kSeqEvalStagingSlots; ++i) {
    bool slot_drained = true;
    if (seq_eval_events_[i] != nullptr) {
      if (seq_eval_event_pending_[i]) {
        const cudaError_t sync_err = cudaEventSynchronize(seq_eval_events_[i]);
        if (sync_err != cudaSuccess) {
          slot_drained = false;
          CUDA_CLEANUP_NOTHROW(sync_err);
        }
        seq_eval_event_pending_[i] = false;
      }
      CUDA_CLEANUP_NOTHROW(cudaEventDestroy(seq_eval_events_[i]));
      seq_eval_events_[i] = nullptr;
    }
    if (seq_eval_host_slots_[i] != nullptr) {
      if (slot_drained) {
        CUDA_CLEANUP_NOTHROW(FreePinnedHost(seq_eval_host_slots_[i]));
      }
      seq_eval_host_slots_[i] = nullptr;
    }
    seq_eval_host_caps_[i] = 0;
  }
  seq_eval_next_slot_ = 0;
  cuda_seq_eval_nodes_.ClearNoThrow();
}

bool CUDADataPartition::UpdateTrainScoreSeqEval(
  const Tree* tree, const CUDARowData* row_data,
  const CUDAColumnData* column_data, double* cuda_scores) {
  if (use_bagging_ || tree == nullptr || row_data == nullptr || column_data == nullptr || !tree->is_cuda_tree()) {
    return false;
  }
  const CUDATree* cuda_tree = reinterpret_cast<const CUDATree*>(tree);
  if (cuda_tree->leaf_value_dim() > 1 || cuda_tree->cuda_leaf_value() == nullptr) {
    return false;
  }
  const int num_leaves = tree->num_leaves();
  if (num_leaves <= 0 || num_leaves > 32768) {
    return false;
  }
  if (num_data_ <= 0) {
    return true;
  }
  if (num_leaves == 1) {
    global_timer.Start("CUDADataPartition::AddPredictionToScoreKernel");
    const int blocks_needed = (num_data_ + kSeqEvalBlockSize - 1) / kSeqEvalBlockSize;
    const int num_blocks = blocks_needed < kSeqEvalMaxGrid ? blocks_needed : kSeqEvalMaxGrid;
    LaunchLevelChainKernel(PdlLevelChainEnabled(), AddConstantLeafFromPtrKernel,
      dim3(num_blocks), dim3(kSeqEvalBlockSize), 0, exec_stream_,
      cuda_tree->cuda_leaf_value(), cuda_scores, num_data_);
    if (exec_stream_ == nullptr && !AsyncTreeStart()) {
      SynchronizeCUDADevice(__FILE__, __LINE__);
    }
    global_timer.Stop("CUDADataPartition::AddPredictionToScoreKernel");
    return true;
  }
  if (!tree->HasDatasetScoringMetadata()) {
    return false;
  }
  if (row_data->is_sparse() || row_data->is_4bit_packed() || row_data->subbyte_columns_only() ||
      row_data->bit_type() != 8 ||
      row_data->num_feature_partitions() != 1 || row_data->NumLargeBinPartition() != 0) {
    return false;
  }
  const uint8_t* row_data_ptr = row_data->GetBin<uint8_t>();
  const int row_stride = row_data->dense_partition_row_stride(0);
  if (row_data_ptr == nullptr || row_stride <= 0 || row_stride > 32) {
    return false;
  }
  const int num_nodes = num_leaves - 1;
  const int num_columns = column_data->num_columns();
  const int slot = seq_eval_next_slot_;
  if (seq_eval_event_pending_[slot] && seq_eval_events_[slot] != nullptr) {
    CUDASUCCESS_OR_FATAL(cudaEventSynchronize(seq_eval_events_[slot]));
    seq_eval_event_pending_[slot] = false;
  }
  if (seq_eval_host_caps_[slot] < static_cast<size_t>(num_nodes)) {
    const size_t new_cap = std::max<size_t>(static_cast<size_t>(num_nodes),
                                            std::max<size_t>(seq_eval_host_caps_[slot] * 2, 1024));
    if (seq_eval_host_slots_[slot] != nullptr) {
      CUDASUCCESS_OR_FATAL(FreePinnedHost(seq_eval_host_slots_[slot]));
      seq_eval_host_slots_[slot] = nullptr;
      seq_eval_host_caps_[slot] = 0;
    }
    CUDASUCCESS_OR_FATAL(AllocatePinnedHost(reinterpret_cast<void**>(&seq_eval_host_slots_[slot]),
                                       new_cap * sizeof(CUDASeqEvalNode)));
    seq_eval_host_caps_[slot] = new_cap;
  }
  CUDASeqEvalNode* host_nodes = seq_eval_host_slots_[slot];
  for (int node = 0; node < num_nodes; ++node) {
    if (!tree->IsNumericalSplit(node)) {
      return false;
    }
    const int feature = tree->split_feature_inner(node);
    if (feature < 0) {
      return false;
    }
    const int col = column_data->feature_to_column(feature);
    if (col < 0 || col >= num_columns || col >= row_stride || column_data->column_is_sparse(col)) {
      return false;
    }
    const int left = tree->left_child(node);
    const int right = tree->right_child(node);
    if (left < -num_leaves || left >= num_nodes || right < -num_leaves || right >= num_nodes) {
      return false;
    }
    const uint32_t min_bin = column_data->feature_min_bin(feature);
    const uint32_t max_bin = column_data->feature_max_bin(feature);
    const uint32_t offset = column_data->feature_offset(feature);
    const uint32_t most_freq_bin = column_data->feature_most_freq_bin(feature);
    const uint32_t threshold = tree->threshold_in_bin(node);
    const int8_t dt = tree->decision_type(node);
    const int8_t missing_type = Tree::GetMissingType(dt);
    const uint32_t missing_bin = missing_type == 1 ? column_data->feature_default_bin(feature)
                                                   : (missing_type == 2 ? (max_bin - min_bin + offset) : 0u);
    const int delta_i = static_cast<int>(offset) - static_cast<int>(min_bin);
    if (min_bin > 255u || max_bin > 255u || threshold > 65535u || missing_bin > 65535u ||
        most_freq_bin > 65535u || delta_i < -32768 || delta_i > 32767) {
      return false;
    }
    CUDASeqEvalNode& rec = host_nodes[node];
    rec.left_child = static_cast<int16_t>(left);
    rec.right_child = static_cast<int16_t>(right);
    rec.col = static_cast<uint8_t>(col);
    rec.min_bin = static_cast<uint8_t>(min_bin);
    rec.max_bin = static_cast<uint8_t>(max_bin);
    rec.flags = static_cast<uint8_t>(
        ((missing_type == 1 || missing_type == 2) ? kSeqEvalHasMissing : 0u) |
        (Tree::GetDecisionType(dt, kDefaultLeftMask) ? kSeqEvalDefaultLeft : 0u));
    rec.threshold = static_cast<uint16_t>(threshold);
    rec.missing_bin = static_cast<uint16_t>(missing_bin);
    rec.most_freq_bin = static_cast<uint16_t>(most_freq_bin);
    rec.delta = static_cast<int16_t>(delta_i);
  }
  global_timer.Start("CUDADataPartition::AddPredictionToScoreKernel");
  if (cuda_seq_eval_nodes_.Size() < static_cast<size_t>(num_nodes)) {
    if (cuda_seq_eval_nodes_.Size() > 0 && exec_stream_ != nullptr) {
      CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(exec_stream_));
    }
    cuda_seq_eval_nodes_.ResizeDiscard(std::max<size_t>(static_cast<size_t>(num_nodes), 1024));
  }
  if (seq_eval_events_[slot] == nullptr) {
    seq_eval_events_[slot] = CUDACreateEventWithFlagsOrFatal(cudaEventDisableTiming, __FILE__, __LINE__);
  }
  CopyFromHostToCUDADeviceAsync<CUDASeqEvalNode>(
      cuda_seq_eval_nodes_.RawData(), host_nodes, static_cast<size_t>(num_nodes), exec_stream_, __FILE__, __LINE__);
  const cudaError_t rec_err = cudaEventRecord(seq_eval_events_[slot], exec_stream_);
  if (rec_err != cudaSuccess) {
    const cudaError_t sync_err = cudaStreamSynchronize(exec_stream_);
    if (sync_err != cudaSuccess) {
      // Quarantine the pinned host slot so neither the destructor nor a retry can free or overwrite it
      // while the asynchronous H2D upload may still be reading from it.
      seq_eval_host_slots_[slot] = nullptr;
      seq_eval_host_caps_[slot] = 0;
    }
    gpuAssert(rec_err, __FILE__, __LINE__);
  }
  seq_eval_event_pending_[slot] = true;
  seq_eval_next_slot_ = (slot + 1) % kSeqEvalStagingSlots;
  const int blocks_needed = (num_data_ + kSeqEvalBlockSize - 1) / kSeqEvalBlockSize;
  const int num_blocks = blocks_needed < kSeqEvalMaxGrid ? blocks_needed : kSeqEvalMaxGrid;
  const uintptr_t row_ptr_addr = reinterpret_cast<uintptr_t>(row_data_ptr);
  if (num_leaves <= kSeqEvalSmemMaxLeaves) {
    const size_t smem_bytes = static_cast<size_t>(num_nodes) * sizeof(CUDASeqEvalNode) +
                              static_cast<size_t>(num_leaves) * sizeof(double);
    LaunchSeqEvalDispatch<true>(row_stride, row_ptr_addr, num_blocks, smem_bytes, exec_stream_,
      row_data_ptr, cuda_seq_eval_nodes_.RawDataReadOnly(), num_nodes,
      cuda_tree->cuda_leaf_value(), num_leaves, cuda_scores, num_data_);
  } else {
    LaunchSeqEvalDispatch<false>(row_stride, row_ptr_addr, num_blocks, 0, exec_stream_,
      row_data_ptr, cuda_seq_eval_nodes_.RawDataReadOnly(), num_nodes,
      cuda_tree->cuda_leaf_value(), num_leaves, cuda_scores, num_data_);
  }
  if (exec_stream_ == nullptr && !AsyncTreeStart()) {
    SynchronizeCUDADevice(__FILE__, __LINE__);
  }
  global_timer.Stop("CUDADataPartition::AddPredictionToScoreKernel");
  return true;
}

// Multi-block-per-leaf reduction: each leaf is covered by RENEW_BLOCKS_PER_LEAF
// blocks so that shallow trees (few leaves) still saturate the GPU. Blocks
// grid-stride over their leaf's data slice in a fixed order and reduce with
// ShuffleReduceSum. When DETERMINISTIC is true, each block writes its partial
// sum to a dedicated slot and SumRenewLeafPartialsKernel sums the slots in
// ascending block index order so results are bit-identical across runs. When
// DETERMINISTIC is false, blocks atomicAdd directly into the zeroed leaf buffers.
template <bool DETERMINISTIC>
__global__ void RenewDiscretizedTreeLeavesKernel(
  const score_t* gradients,
  const score_t* hessians,
  const data_size_t* data_indices,
  const data_size_t* leaf_data_start,
  const data_size_t* leaf_num_data,
  double* leaf_grad_stat_buffer,
  double* leaf_hess_stat_buffer,
  double* /*leaf_values*/) {
  __shared__ double shared_mem_buffer[WARPSIZE];
  const int leaf_index = static_cast<int>(blockIdx.x) / RENEW_BLOCKS_PER_LEAF;
  const int block_in_leaf = static_cast<int>(blockIdx.x) % RENEW_BLOCKS_PER_LEAF;
  const data_size_t* data_indices_in_leaf = data_indices + leaf_data_start[leaf_index];
  const data_size_t num_data_in_leaf = leaf_num_data[leaf_index];
  double sum_gradients = 0.0;
  double sum_hessians = 0.0;
  const data_size_t stride = static_cast<data_size_t>(blockDim.x) * RENEW_BLOCKS_PER_LEAF;
  for (data_size_t inner_data_index = static_cast<data_size_t>(threadIdx.x) +
         static_cast<data_size_t>(block_in_leaf) * static_cast<data_size_t>(blockDim.x);
       inner_data_index < num_data_in_leaf; inner_data_index += stride) {
    const data_size_t data_index = data_indices_in_leaf[inner_data_index];
    sum_gradients += static_cast<double>(gradients[data_index]);
    sum_hessians += static_cast<double>(hessians[data_index]);
  }
  sum_gradients = ShuffleReduceSum<double>(sum_gradients, shared_mem_buffer, blockDim.x);
  __syncthreads();
  sum_hessians = ShuffleReduceSum<double>(sum_hessians, shared_mem_buffer, blockDim.x);
  if (threadIdx.x == 0) {
    if constexpr (DETERMINISTIC) {
      const size_t slot = static_cast<size_t>(leaf_index) * RENEW_BLOCKS_PER_LEAF + static_cast<size_t>(block_in_leaf);
      leaf_grad_stat_buffer[slot] = sum_gradients;
      leaf_hess_stat_buffer[slot] = sum_hessians;
    } else {
      atomicAdd(leaf_grad_stat_buffer + leaf_index, sum_gradients);
      atomicAdd(leaf_hess_stat_buffer + leaf_index, sum_hessians);
    }
  }
}

__global__ void SumRenewLeafPartialsKernel(
  const int num_leaves,
  const double* __restrict__ partial_grad,
  const double* __restrict__ partial_hess,
  double* __restrict__ leaf_grad_stat_buffer,
  double* __restrict__ leaf_hess_stat_buffer) {
  const int leaf_index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (leaf_index >= num_leaves) {
    return;
  }
  const size_t base = static_cast<size_t>(leaf_index) * RENEW_BLOCKS_PER_LEAF;
  double sum_gradients = 0.0;
  double sum_hessians = 0.0;
  #pragma unroll
  for (int block_in_leaf = 0; block_in_leaf < RENEW_BLOCKS_PER_LEAF; ++block_in_leaf) {
    sum_gradients += partial_grad[base + static_cast<size_t>(block_in_leaf)];
    sum_hessians += partial_hess[base + static_cast<size_t>(block_in_leaf)];
  }
  leaf_grad_stat_buffer[leaf_index] = sum_gradients;
  leaf_hess_stat_buffer[leaf_index] = sum_hessians;
}

__global__ void GatherLeafPredKernel(const int* leaf_pred, const size_t stride, const data_size_t num_data, int* out) {
  const data_size_t row = static_cast<data_size_t>(blockIdx.x) * static_cast<data_size_t>(blockDim.x) +
                          static_cast<data_size_t>(threadIdx.x);
  if (row < num_data) {
    out[row] = leaf_pred[static_cast<size_t>(row) * stride];
  }
}

void CUDADataPartition::LaunchGatherLeafPred(const int* cuda_leaf_pred, size_t stride, data_size_t num_data) {
  const int num_blocks = (num_data + FILL_INDICES_BLOCK_SIZE_DATA_PARTITION - 1) / FILL_INDICES_BLOCK_SIZE_DATA_PARTITION;
  GatherLeafPredKernel<<<num_blocks, FILL_INDICES_BLOCK_SIZE_DATA_PARTITION, 0, nullptr>>>(
    cuda_leaf_pred, stride, num_data, cuda_data_index_to_leaf_index_.RawData());
  SynchronizeCUDAStream(nullptr, __FILE__, __LINE__);  // the refit kernels can run on another, non-blocking stream
}

void CUDADataPartition::LaunchReduceLeafGradStat(
  const score_t* gradients, const score_t* hessians,
  CUDATree* tree, double* leaf_grad_stat_buffer, double* leaf_hess_state_buffer,
  bool deterministic) const {
  const int num_leaves = tree->num_leaves();
  if (num_leaves <= 0) {
    return;
  }
  const int num_blocks = num_leaves * RENEW_BLOCKS_PER_LEAF;
  if (deterministic) {
    const size_t stride = static_cast<size_t>(num_leaves) * RENEW_BLOCKS_PER_LEAF;
    const size_t needed = 2 * stride;
    if (cuda_renew_leaf_partials_.Size() < needed) {
      if (cuda_renew_leaf_partials_.Size() > 0) {
        SynchronizeCUDAStream(exec_stream_, __FILE__, __LINE__);
      }
      const size_t alloc_elems = std::max(needed, 2 * static_cast<size_t>(num_leaves_) * RENEW_BLOCKS_PER_LEAF);
      cuda_renew_leaf_partials_.ResizeDiscard(alloc_elems);
    }
    double* partial_grad = cuda_renew_leaf_partials_.RawData();
    double* partial_hess = partial_grad + stride;
    RenewDiscretizedTreeLeavesKernel<true><<<num_blocks, FILL_INDICES_BLOCK_SIZE_DATA_PARTITION, 0, exec_stream_>>>(
      gradients,
      hessians,
      cuda_data_indices_.RawData(),
      cuda_leaf_data_start_.RawData(),
      cuda_leaf_num_data_.RawData(),
      partial_grad,
      partial_hess,
      tree->cuda_leaf_value_ref());
    constexpr int kSumPartialsBlockSize = 256;
    const int sum_blocks = (num_leaves + kSumPartialsBlockSize - 1) / kSumPartialsBlockSize;
    SumRenewLeafPartialsKernel<<<sum_blocks, kSumPartialsBlockSize, 0, exec_stream_>>>(
      num_leaves, partial_grad, partial_hess, leaf_grad_stat_buffer, leaf_hess_state_buffer);
    return;
  }
  // atomicAdd accumulation requires zeroed buffers
  SetCUDAMemoryAsync<double>(leaf_grad_stat_buffer, 0, static_cast<size_t>(num_leaves), exec_stream_, __FILE__, __LINE__);
  SetCUDAMemoryAsync<double>(leaf_hess_state_buffer, 0, static_cast<size_t>(num_leaves), exec_stream_, __FILE__, __LINE__);
  RenewDiscretizedTreeLeavesKernel<false><<<num_blocks, FILL_INDICES_BLOCK_SIZE_DATA_PARTITION, 0, exec_stream_>>>(
    gradients,
    hessians,
    cuda_data_indices_.RawData(),
    cuda_leaf_data_start_.RawData(),
    cuda_leaf_num_data_.RawData(),
    leaf_grad_stat_buffer,
    leaf_hess_state_buffer,
    tree->cuda_leaf_value_ref());
}

namespace {

__global__ void CountRowsPerLeafFromMapKernel(
    const data_size_t* used_indices,
    const int* row_to_leaf,
    const data_size_t num_used,
    const int num_leaves,
    data_size_t* leaf_num_data) {
  const data_size_t idx = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_used) {
    return;
  }
  const data_size_t row = (used_indices != nullptr) ? used_indices[idx] : idx;
  const int leaf = row_to_leaf[row];
  if (leaf >= 0 && leaf < num_leaves) {
    atomicAdd(leaf_num_data + leaf, static_cast<data_size_t>(1));
  }
}

__global__ void ScatterRowsPerLeafFromMapKernel(
    const data_size_t* used_indices,
    const int* row_to_leaf,
    const data_size_t num_used,
    const int num_leaves,
    data_size_t* leaf_write_cursor,
    data_size_t* out_indices) {
  const data_size_t idx = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_used) {
    return;
  }
  const data_size_t row = (used_indices != nullptr) ? used_indices[idx] : idx;
  const int leaf = row_to_leaf[row];
  if (leaf >= 0 && leaf < num_leaves) {
    const data_size_t pos = atomicAdd(leaf_write_cursor + leaf, static_cast<data_size_t>(1));
    out_indices[pos] = row;
  }
}

__global__ void GatherRowsAndLeavesKernel(
    const data_size_t* used_indices,
    const int* row_to_leaf,
    const data_size_t num_used,
    uint16_t* out_leaves,
    data_size_t* out_indices) {
  const data_size_t idx = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_used) {
    return;
  }
  const data_size_t row = (used_indices != nullptr) ? used_indices[idx] : idx;
  out_leaves[idx] = static_cast<uint16_t>(row_to_leaf[row]);
  out_indices[idx] = row;
}

}  // namespace

void CUDADataPartition::PartitionFromLeafMap(
    const int num_leaves,
    cudaStream_t stream,
    std::vector<data_size_t>* host_leaf_num_data,
    std::vector<data_size_t>* host_leaf_data_start,
    const bool keep_row_order) {
  CHECK_GT(num_leaves, 0);
  CHECK(!post_prune_leaf_map_active_);
  const data_size_t num_used = use_bagging_ ? num_used_indices_ : num_data_;
  const size_t n_leaves = static_cast<size_t>(num_leaves);
  if (cuda_leaf_num_data_.Size() < n_leaves) {
    cuda_leaf_num_data_.Resize(n_leaves);
  }
  if (cuda_leaf_data_start_.Size() < n_leaves) {
    cuda_leaf_data_start_.Resize(n_leaves);
  }
  if (cuda_leaf_data_end_.Size() < n_leaves) {
    cuda_leaf_data_end_.Resize(n_leaves);
  }
  if (cuda_out_data_indices_in_leaf_.Size() < static_cast<size_t>(num_used)) {
    cuda_out_data_indices_in_leaf_.Resize(static_cast<size_t>(num_used));
  }
  if (cuda_data_indices_.Size() < static_cast<size_t>(num_used)) {
    cuda_data_indices_.Resize(static_cast<size_t>(num_used));
  }
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(
      cuda_leaf_num_data_.RawData(), 0, n_leaves * sizeof(data_size_t), stream));
  const data_size_t* used_ptr = use_bagging_ ? cuda_data_indices_.RawDataReadOnly() : nullptr;
  constexpr int kBlock = 256;
  if (num_used > 0) {
    const int blocks = static_cast<int>((num_used + kBlock - 1) / kBlock);
    CountRowsPerLeafFromMapKernel<<<blocks, kBlock, 0, stream>>>(
        used_ptr, cuda_data_index_to_leaf_index_.RawDataReadOnly(),
        num_used, num_leaves, cuda_leaf_num_data_.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }
  std::vector<data_size_t> counts(n_leaves, 0);
  CopyFromCUDADeviceToHostAsync<data_size_t>(
      counts.data(), cuda_leaf_num_data_.RawDataReadOnly(), n_leaves, stream, __FILE__, __LINE__);
  SynchronizeCUDAStream(stream, __FILE__, __LINE__);
  std::vector<data_size_t> starts(n_leaves, 0);
  data_size_t offset = 0;
  for (size_t l = 0; l < n_leaves; ++l) {
    starts[l] = offset;
    offset += counts[l];
  }
  CHECK_EQ(offset, num_used);
  CopyFromHostToCUDADeviceAsync<data_size_t>(
      cuda_leaf_data_start_.RawData(), starts.data(), n_leaves, stream, __FILE__, __LINE__);
  // Initialize cuda_leaf_data_end_ to starts; scatter increments each entry to starts[l] + counts[l].
  CopyFromHostToCUDADeviceAsync<data_size_t>(
      cuda_leaf_data_end_.RawData(), starts.data(), n_leaves, stream, __FILE__, __LINE__);
  std::vector<data_size_t> ends;
  if (num_used > 0 && keep_row_order) {
    // a stable sort of the rows by leaf (the count above checked that every row has one)
    CHECK_LE(num_leaves, 1 << 16);
    int key_bits = 1;
    while ((1 << key_bits) < num_leaves) {
      ++key_bits;
    }
    const size_t n = static_cast<size_t>(num_used);
    if (cuda_leaf_sort_keys_.Size() < 2 * n) {
      cuda_leaf_sort_keys_.ResizeDiscard(2 * n);
    }
    const int blocks = static_cast<int>((num_used + kBlock - 1) / kBlock);
    GatherRowsAndLeavesKernel<<<blocks, kBlock, 0, stream>>>(
        used_ptr, cuda_data_index_to_leaf_index_.RawDataReadOnly(), num_used,
        cuda_leaf_sort_keys_.RawData(), cuda_out_data_indices_in_leaf_.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    cub::DoubleBuffer<uint16_t> keys(cuda_leaf_sort_keys_.RawData(), cuda_leaf_sort_keys_.RawData() + n);
    cub::DoubleBuffer<data_size_t> rows(cuda_out_data_indices_in_leaf_.RawData(), cuda_data_indices_.RawData());
    size_t scratch_bytes = 0;
    CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
        nullptr, scratch_bytes, keys, rows, num_used, 0, key_bits, stream));
    if (cuda_leaf_sort_scratch_.Size() < scratch_bytes) {
      cuda_leaf_sort_scratch_.ResizeDiscard(scratch_bytes);
    }
    CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
        cuda_leaf_sort_scratch_.RawData(), scratch_bytes, keys, rows, num_used, 0, key_bits, stream));
    if (rows.Current() != cuda_data_indices_.RawData()) {
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
          cuda_data_indices_.RawData(), rows.Current(), n * sizeof(data_size_t), cudaMemcpyDeviceToDevice, stream));
    }
    ends.resize(n_leaves);
    for (size_t l = 0; l < n_leaves; ++l) {
      ends[l] = starts[l] + counts[l];
    }
    CopyFromHostToCUDADeviceAsync<data_size_t>(
        cuda_leaf_data_end_.RawData(), ends.data(), n_leaves, stream, __FILE__, __LINE__);
  } else if (num_used > 0) {
    const int blocks = static_cast<int>((num_used + kBlock - 1) / kBlock);
    ScatterRowsPerLeafFromMapKernel<<<blocks, kBlock, 0, stream>>>(
        used_ptr, cuda_data_index_to_leaf_index_.RawDataReadOnly(),
        num_used, num_leaves, cuda_leaf_data_end_.RawData(),
        cuda_out_data_indices_in_leaf_.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
        cuda_data_indices_.RawData(), cuda_out_data_indices_in_leaf_.RawDataReadOnly(),
        static_cast<size_t>(num_used) * sizeof(data_size_t), cudaMemcpyDeviceToDevice, stream));
  }
  SynchronizeCUDAStream(stream, __FILE__, __LINE__);
  cur_num_leaves_ = num_leaves;
  level_partition_pending_ = false;
  pending_device_level_role_undo_ = false;
  level_shared_gaps_valid_ = false;
  leaf_gh_valid_ = false;
  if (host_leaf_num_data != nullptr) {
    if (host_leaf_num_data->size() < n_leaves) {
      host_leaf_num_data->resize(n_leaves, 0);
    }
    std::fill(host_leaf_num_data->begin(), host_leaf_num_data->end(), 0);
    std::copy(counts.begin(), counts.end(), host_leaf_num_data->begin());
  }
  if (host_leaf_data_start != nullptr) {
    if (host_leaf_data_start->size() < n_leaves) {
      host_leaf_data_start->resize(n_leaves, 0);
    }
    std::fill(host_leaf_data_start->begin(), host_leaf_data_start->end(), 0);
    std::copy(starts.begin(), starts.end(), host_leaf_data_start->begin());
  }
}

namespace {

__global__ void BuildRowMaskFlagsKernel(const data_size_t* __restrict__ data_indices,
                                        const uint8_t* __restrict__ row_mask,
                                        data_size_t num_used,
                                        uint8_t* __restrict__ out_flags) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < num_used) {
    out_flags[i] = (row_mask[data_indices[i]] != 0u) ? 1u : 0u;
  }
}

__global__ void CountActiveRowsPerLeafKernel(const data_size_t* __restrict__ data_indices,
                                             const data_size_t* __restrict__ leaf_starts,
                                             const data_size_t* __restrict__ leaf_counts,
                                             const uint8_t* __restrict__ row_mask,
                                             int num_leaves,
                                             data_size_t* __restrict__ out_counts) {
  const int leaf = static_cast<int>(blockIdx.x);
  if (leaf >= num_leaves) {
    return;
  }
  const data_size_t start = leaf_starts[leaf];
  const data_size_t cnt = leaf_counts[leaf];
  data_size_t local_cnt = 0;
  for (data_size_t i = static_cast<data_size_t>(threadIdx.x); i < cnt; i += static_cast<data_size_t>(blockDim.x)) {
    if (row_mask[data_indices[start + i]] != 0u) {
      ++local_cnt;
    }
  }
  __shared__ data_size_t smem[256];
  smem[threadIdx.x] = local_cnt;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (static_cast<int>(threadIdx.x) < stride) {
      smem[threadIdx.x] += smem[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    out_counts[leaf] = smem[0];
  }
}

}  // namespace

void CUDADataPartition::FilterPartitionByRowMask(
    const int num_leaves,
    const uint8_t* cuda_row_mult,
    CUDAVector<data_size_t>* out_indices,
    CUDAVector<data_size_t>* out_counts,
    CUDAVector<data_size_t>* out_starts,
    cudaStream_t stream) const {
  CHECK_GT(num_leaves, 0);
  CHECK_NOTNULL(cuda_row_mult);
  CHECK_NOTNULL(out_indices);
  CHECK_NOTNULL(out_counts);
  CHECK_NOTNULL(out_starts);
  const data_size_t num_used = use_bagging_ ? num_used_indices_ : num_data_;
  const size_t n_leaves = static_cast<size_t>(num_leaves);
  out_counts->Resize(n_leaves);
  out_starts->Resize(n_leaves);
  if (num_used <= 0) {
    out_indices->Resize(0);
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(out_counts->RawData(), 0, n_leaves * sizeof(data_size_t), stream));
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(out_starts->RawData(), 0, n_leaves * sizeof(data_size_t), stream));
    return;
  }
  constexpr int kBlock = 256;
  CountActiveRowsPerLeafKernel<<<num_leaves, kBlock, 0, stream>>>(
      cuda_data_indices_.RawDataReadOnly(), cuda_leaf_data_start_.RawDataReadOnly(),
      cuda_leaf_num_data_.RawDataReadOnly(), cuda_row_mult, num_leaves, out_counts->RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  CUDAVector<uint8_t> flags(static_cast<size_t>(num_used));
  const int blocks = static_cast<int>((num_used + kBlock - 1) / kBlock);
  BuildRowMaskFlagsKernel<<<blocks, kBlock, 0, stream>>>(
      cuda_data_indices_.RawDataReadOnly(), cuda_row_mult, num_used, flags.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  out_indices->Resize(static_cast<size_t>(num_used));
  CUDAVector<data_size_t> d_num_selected(1);
  size_t temp_bytes = 0;
  CUDASUCCESS_OR_FATAL(cub::DeviceSelect::Flagged(
      nullptr, temp_bytes, cuda_data_indices_.RawDataReadOnly(), flags.RawDataReadOnly(),
      out_indices->RawData(), d_num_selected.RawData(), num_used, stream));
  CUDAVector<uint8_t> temp_storage(std::max<size_t>(temp_bytes, 1));
  CUDASUCCESS_OR_FATAL(cub::DeviceSelect::Flagged(
      temp_storage.RawData(), temp_bytes, cuda_data_indices_.RawDataReadOnly(), flags.RawDataReadOnly(),
      out_indices->RawData(), d_num_selected.RawData(), num_used, stream));

  std::vector<data_size_t> host_counts(n_leaves, 0);
  CopyFromCUDADeviceToHostAsync<data_size_t>(
      host_counts.data(), out_counts->RawDataReadOnly(), n_leaves, stream, __FILE__, __LINE__);
  SynchronizeCUDAStream(stream, __FILE__, __LINE__);
  std::vector<data_size_t> host_starts(n_leaves, 0);
  data_size_t off = 0;
  for (size_t l = 0; l < n_leaves; ++l) {
    host_starts[l] = off;
    off += host_counts[l];
  }
  CopyFromHostToCUDADevice<data_size_t>(
      out_starts->RawData(), host_starts.data(), n_leaves, __FILE__, __LINE__);
}

void CUDADataPartition::SortRowIndicesInPlace(data_size_t* device_indices, const data_size_t count,
                                              cudaStream_t stream) {
  if (count <= 1) {
    return;
  }
  const size_t n = static_cast<size_t>(count);
  if (cuda_out_data_indices_in_leaf_.Size() < n) {
    cuda_out_data_indices_in_leaf_.ResizeDiscard(n);
  }
  cub::DoubleBuffer<data_size_t> keys(device_indices, cuda_out_data_indices_in_leaf_.RawData());
  size_t scratch_bytes = 0;
  CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortKeys(nullptr, scratch_bytes, keys, count, 0,
                                                      sizeof(data_size_t) * 8, stream));
  if (cuda_leaf_sort_scratch_.Size() < scratch_bytes) {
    cuda_leaf_sort_scratch_.ResizeDiscard(scratch_bytes);
  }
  CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortKeys(cuda_leaf_sort_scratch_.RawData(), scratch_bytes, keys, count, 0,
                                                      sizeof(data_size_t) * 8, stream));
  if (keys.Current() != device_indices) {
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(device_indices, keys.Current(), n * sizeof(data_size_t),
                                         cudaMemcpyDeviceToDevice, stream));
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
