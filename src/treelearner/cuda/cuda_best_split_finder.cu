/*!
 * Copyright (c) 2021 Microsoft Corporation. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 * Modifications Copyright(C) 2023 Advanced Micro Devices, Inc. All rights reserved.
 */

#ifdef USE_CUDA

#include "cuda_best_split_finder.hpp"
#include "cuda_device_levels.hpp"
#include "cuda_device_levels.cuh"

#include <Falcata/cuda/cuda_device_sm.hpp>

#include <algorithm>
#include <cfloat>
#include <cstring>
#include <type_traits>
#include <vector>

#include <Falcata/cuda/cuda_algorithms.hpp>

#include "cuda_pdl_launch.hpp"
#include "cuda_best_split_finder_common.cuh"

namespace Falcata {

// compiled in cuda_best_split_finder_level_fast.cu and cuda_best_split_finder_level_reg.cu
extern template void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLevelKernelInner<false>(
  dim3, const int*, const int*, const CUDAHybridPairDescriptor*, const score_t*, const score_t*, bool);
extern template void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLevelKernelInner<true>(
  dim3, const int*, const int*, const CUDAHybridPairDescriptor*, const score_t*, const score_t*, bool);

// compiled in cuda_best_split_finder_warp_fp64.cu and cuda_best_split_finder_warp_fp32.cu
extern template int CUDABestSplitFinder::WarpFindWideBlocksPerSM<double>() const;
extern template int CUDABestSplitFinder::WarpFindWideBlocksPerSM<float>() const;
extern template void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLevelWarpKernelInner<double>(
  unsigned int, bool, int, int, int, const int*, const CUDAHybridPairDescriptor*, int,
  const score_t*, const score_t*, bool, bool);
extern template void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLevelWarpKernelInner<float>(
  unsigned int, bool, int, int, int, const int*, const CUDAHybridPairDescriptor*, int,
  const score_t*, const score_t*, bool, bool);

// Instantiated in cuda_best_split_finder_leaf_{fast,special}_{nonquant_fp64,nonquant_fp32,discretized}.cu.
#define LaunchFindBestSplitsForLeafKernel_PARAMS \
  const CUDALeafSplitsStruct* smaller_leaf_splits, \
  const CUDALeafSplitsStruct* larger_leaf_splits, \
  const int smaller_leaf_index, \
  const int larger_leaf_index, \
  const bool is_smaller_leaf_valid, \
  const bool is_larger_leaf_valid, \
  const data_size_t global_num_data_in_smaller_leaf, \
  const data_size_t global_num_data_in_larger_leaf, \
  const double smaller_leaf_constraint_min, \
  const double smaller_leaf_constraint_max, \
  const double larger_leaf_constraint_min, \
  const double larger_leaf_constraint_max, \
  const double smaller_monotone_penalty_factor, \
  const double larger_monotone_penalty_factor

#define LaunchFindBestSplitsForLeafKernel_ARGS \
  smaller_leaf_splits, \
  larger_leaf_splits, \
  smaller_leaf_index, \
  larger_leaf_index, \
  is_smaller_leaf_valid, \
  is_larger_leaf_valid, \
  global_num_data_in_smaller_leaf, \
  global_num_data_in_larger_leaf, \
  smaller_leaf_constraint_min, \
  smaller_leaf_constraint_max, \
  larger_leaf_constraint_min, \
  larger_leaf_constraint_max, \
  smaller_monotone_penalty_factor, \
  larger_monotone_penalty_factor

#define LaunchFindBestSplitsDiscretizedForLeafKernel_PARAMS \
  const CUDALeafSplitsStruct* smaller_leaf_splits, \
  const CUDALeafSplitsStruct* larger_leaf_splits, \
  const int smaller_leaf_index, \
  const int larger_leaf_index, \
  const bool is_smaller_leaf_valid, \
  const bool is_larger_leaf_valid, \
  const score_t* grad_scale, \
  const score_t* hess_scale, \
  const uint8_t smaller_num_bits_in_histogram_bins, \
  const uint8_t larger_num_bits_in_histogram_bins, \
  const data_size_t global_num_data_in_smaller_leaf, \
  const data_size_t global_num_data_in_larger_leaf, \
  const double smaller_leaf_constraint_min, \
  const double smaller_leaf_constraint_max, \
  const double larger_leaf_constraint_min, \
  const double larger_leaf_constraint_max, \
  const double smaller_monotone_penalty_factor, \
  const double larger_monotone_penalty_factor

#define LaunchFindBestSplitsDiscretizedForLeafKernel_ARGS \
  smaller_leaf_splits, \
  larger_leaf_splits, \
  smaller_leaf_index, \
  larger_leaf_index, \
  is_smaller_leaf_valid, \
  is_larger_leaf_valid, \
  grad_scale, \
  hess_scale, \
  smaller_num_bits_in_histogram_bins, \
  larger_num_bits_in_histogram_bins, \
  global_num_data_in_smaller_leaf, \
  global_num_data_in_larger_leaf, \
  smaller_leaf_constraint_min, \
  smaller_leaf_constraint_max, \
  larger_leaf_constraint_min, \
  larger_leaf_constraint_max, \
  smaller_monotone_penalty_factor, \
  larger_monotone_penalty_factor

extern template void CUDABestSplitFinder::LaunchFindBestSplitsForLeafKernelInner<false, double>(
  LaunchFindBestSplitsForLeafKernel_PARAMS);
extern template void CUDABestSplitFinder::LaunchFindBestSplitsForLeafKernelInner<false, float>(
  LaunchFindBestSplitsForLeafKernel_PARAMS);
extern template void CUDABestSplitFinder::LaunchFindBestSplitsForLeafKernelInner<true, double>(
  LaunchFindBestSplitsForLeafKernel_PARAMS);
extern template void CUDABestSplitFinder::LaunchFindBestSplitsForLeafKernelInner<true, float>(
  LaunchFindBestSplitsForLeafKernel_PARAMS);
extern template void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLeafKernelInner<false>(
  LaunchFindBestSplitsDiscretizedForLeafKernel_PARAMS);
extern template void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLeafKernelInner<true>(
  LaunchFindBestSplitsDiscretizedForLeafKernel_PARAMS);

void CUDABestSplitFinder::LaunchFindBestSplitsForLeafKernel(LaunchFindBestSplitsForLeafKernel_PARAMS) {
  if (!is_smaller_leaf_valid && !is_larger_leaf_valid) {
    return;
  }
  const bool use_special = extra_trees_ || cat_random_search_ > 0 || missing_value_policy_ != 0 ||
                           !(lambda_l1_ <= 0.0f) || use_smoothing_ || use_monotone_constraints_;
  // Global-memory fallback stays fp64 even when cuda_precision=fp32, so route it to GAIN_T=double.
  const bool fp32_gain = !use_global_memory_ && FalcataFP32GainEnabled();
  if (!use_special) {
    if (fp32_gain) {
      LaunchFindBestSplitsForLeafKernelInner<false, float>(LaunchFindBestSplitsForLeafKernel_ARGS);
    } else {
      LaunchFindBestSplitsForLeafKernelInner<false, double>(LaunchFindBestSplitsForLeafKernel_ARGS);
    }
  } else {
    if (fp32_gain) {
      LaunchFindBestSplitsForLeafKernelInner<true, float>(LaunchFindBestSplitsForLeafKernel_ARGS);
    } else {
      LaunchFindBestSplitsForLeafKernelInner<true, double>(LaunchFindBestSplitsForLeafKernel_ARGS);
    }
  }
}

void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLeafKernel(
  LaunchFindBestSplitsDiscretizedForLeafKernel_PARAMS) {
  if (!is_smaller_leaf_valid && !is_larger_leaf_valid) {
    return;
  }
  const bool use_special = extra_trees_ || cat_random_search_ > 0 || missing_value_policy_ != 0 ||
                           !(lambda_l1_ <= 0.0f) || use_smoothing_ || use_monotone_constraints_;
  if (!use_special) {
    LaunchFindBestSplitsDiscretizedForLeafKernelInner<false>(LaunchFindBestSplitsDiscretizedForLeafKernel_ARGS);
  } else {
    LaunchFindBestSplitsDiscretizedForLeafKernelInner<true>(LaunchFindBestSplitsDiscretizedForLeafKernel_ARGS);
  }
}

#undef LaunchFindBestSplitsForLeafKernel_PARAMS
#undef LaunchFindBestSplitsForLeafKernel_ARGS
#undef LaunchFindBestSplitsDiscretizedForLeafKernel_PARAMS
#undef LaunchFindBestSplitsDiscretizedForLeafKernel_ARGS

// ----- CEGB lazy per-(feature, row) tracking kernels -----
__global__ void MarkCEGBLazyFeatureUsedKernel(
    const data_size_t* leaf_data_indices,
    const data_size_t num_data_in_leaf,
    uint32_t* feature_bitset) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                    static_cast<int64_t>(threadIdx.x);
  if (i < static_cast<int64_t>(num_data_in_leaf)) {
    const data_size_t row = (leaf_data_indices != nullptr) ? leaf_data_indices[i] : static_cast<data_size_t>(i);
    atomicOr(feature_bitset + (row >> 5), 1u << (row & 31));
  }
}

void CUDABestSplitFinder::MarkCEGBLazyFeatureUsed(
    const int inner_feature_index,
    const data_size_t* leaf_data_indices,
    const data_size_t num_data_in_leaf) {
  if (!cegb_has_lazy_ || num_data_in_leaf <= 0 || inner_feature_index < 0 ||
      inner_feature_index >= num_features_) {
    return;
  }
  uint32_t* bitset_ptr = cuda_cegb_lazy_bitset_.RawData() +
                         static_cast<size_t>(inner_feature_index) * cegb_lazy_words_per_feature_;
  const int num_blocks = CUDABlockCount(num_data_in_leaf, 256);
  MarkCEGBLazyFeatureUsedKernel<<<num_blocks, 256, 0, exec_stream_>>>(leaf_data_indices, num_data_in_leaf, bitset_ptr);
}

__global__ void RefreshLeafSplitsDataIndicesKernel(
    CUDALeafSplitsStruct* leaf_splits,
    const data_size_t* data_indices,
    const data_size_t num_data_in_leaf) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    leaf_splits->data_indices_in_leaf = data_indices;
    leaf_splits->num_data_in_leaf = num_data_in_leaf;
  }
}

void CUDABestSplitFinder::RefreshLeafSplitsDataIndices(
    CUDALeafSplitsStruct* leaf_splits,
    const data_size_t* data_indices,
    const data_size_t num_data_in_leaf) {
  RefreshLeafSplitsDataIndicesKernel<<<1, 1, 0, exec_stream_>>>(leaf_splits, data_indices, num_data_in_leaf);
}

__global__ void ComputeCEGBLazyCostKernel(
    const CUDALeafSplitsStruct* leaf_splits,
    const uint32_t* lazy_bitset,
    const size_t words_per_feature,
    const double* lazy_penalty_per_feature,
    double* out_cost) {
  const int f = static_cast<int>(blockIdx.x);
  const double penalty = lazy_penalty_per_feature[f];
  const data_size_t cnt = leaf_splits->num_data_in_leaf;
  if (penalty == 0.0 || cnt <= 0) {
    if (threadIdx.x == 0) {
      out_cost[f] = 0.0;
    }
    return;
  }
  const data_size_t* leaf_indices = leaf_splits->data_indices_in_leaf;
  const uint32_t* bitset_f = lazy_bitset + static_cast<size_t>(f) * words_per_feature;
  int64_t local_unused = 0;
  for (int64_t i = static_cast<int64_t>(threadIdx.x); i < static_cast<int64_t>(cnt);
       i += static_cast<int64_t>(blockDim.x)) {
    const data_size_t row = (leaf_indices != nullptr) ? leaf_indices[i] : static_cast<data_size_t>(i);
    local_unused += static_cast<int64_t>(((bitset_f[row >> 5] >> (row & 31)) & 1u) == 0u);
  }
  __shared__ int64_t shared_buf[WARPSIZE];
  const int64_t total_unused = ShuffleReduceSum<int64_t>(local_unused, shared_buf, blockDim.x);
  if (threadIdx.x == 0) {
    out_cost[f] = penalty * static_cast<double>(total_unused);
  }
}

void CUDABestSplitFinder::LaunchComputeCEGBLazyCostKernel(
    const CUDALeafSplitsStruct* leaf_splits,
    const data_size_t /*num_data_in_leaf*/,
    double* out_cost,
    cudaStream_t stream) {
  if (!cegb_has_lazy_ || num_features_ <= 0) {
    return;
  }
  ComputeCEGBLazyCostKernel<<<num_features_, 256, 0, stream>>>(
      leaf_splits, cuda_cegb_lazy_bitset_.RawDataReadOnly(),
      cegb_lazy_words_per_feature_, cuda_cegb_lazy_penalty_per_feature_.RawDataReadOnly(), out_cost);
}

// ----- Batched per-level find + sync (hybrid growth) -------------------------------
// FindBestSplitsForLevelKernel & FindBestSplitsForLevelThreadKernel: cuda_best_split_finder_level_nonquant.cu
// FindBestSplitsDiscretizedForLevelKernel: cuda_best_split_finder_level.cuh (level_fast.cu & level_reg.cu)
// FindBestSplitsDiscretizedForLevelWarpKernel: cuda_best_split_finder_warp.cuh (warp_fp64.cu & warp_fp32.cu)

// CUDASplitInfo::operator= with every field it copies unconditionally loaded before the first store (cuda_plan key
// sync_copy_batched). The operator's field-by-field order compiles to load, store, load, store, ...: a store to dst
// may alias the next field of src, so each load waits for the previous store's data, one global round trip per
// field (~23 in a row). Here the fields are loaded into registers first (one round trip), then stored; the
// categorical and vector-leaf slab copies run exactly as operator= runs them, from the same counts. Callers pass
// structs of two distinct split-info arrays (no overlap), so the stored values are operator='s.
struct SplitInfoFields {
  bool is_valid;
  int leaf_index;
  double gain;
  int inner_feature_index;
  uint32_t threshold;
  bool default_left;
  double left_sum_gradients;
  double left_sum_hessians;
  int64_t left_sum_of_gradients_hessians;
  data_size_t left_count;
  double left_gain;
  double left_value;
  double right_sum_gradients;
  double right_sum_hessians;
  int64_t right_sum_of_gradients_hessians;
  data_size_t right_count;
  double right_gain;
  double right_value;
  int num_cat_threshold;
  int num_vec_targets;
};

__device__ __forceinline__ SplitInfoFields LoadSplitInfoFields(const CUDASplitInfo* src) {
  SplitInfoFields f;
  f.is_valid = src->is_valid;
  f.leaf_index = src->leaf_index;
  f.gain = src->gain;
  f.inner_feature_index = src->inner_feature_index;
  f.threshold = src->threshold;
  f.default_left = src->default_left;
  f.left_sum_gradients = src->left_sum_gradients;
  f.left_sum_hessians = src->left_sum_hessians;
  f.left_sum_of_gradients_hessians = src->left_sum_of_gradients_hessians;
  f.left_count = src->left_count;
  f.left_gain = src->left_gain;
  f.left_value = src->left_value;
  f.right_sum_gradients = src->right_sum_gradients;
  f.right_sum_hessians = src->right_sum_hessians;
  f.right_sum_of_gradients_hessians = src->right_sum_of_gradients_hessians;
  f.right_count = src->right_count;
  f.right_gain = src->right_gain;
  f.right_value = src->right_value;
  f.num_cat_threshold = src->num_cat_threshold;
  f.num_vec_targets = src->num_vec_targets;
  return f;
}

// *dst = *src given f = LoadSplitInfoFields(src)
__device__ __forceinline__ void StoreSplitInfoFields(CUDASplitInfo* dst, const SplitInfoFields& f,
                                                     const CUDASplitInfo* src) {
  dst->is_valid = f.is_valid;
  dst->leaf_index = f.leaf_index;
  dst->gain = f.gain;
  dst->inner_feature_index = f.inner_feature_index;
  dst->threshold = f.threshold;
  dst->default_left = f.default_left;
  dst->left_sum_gradients = f.left_sum_gradients;
  dst->left_sum_hessians = f.left_sum_hessians;
  dst->left_sum_of_gradients_hessians = f.left_sum_of_gradients_hessians;
  dst->left_count = f.left_count;
  dst->left_gain = f.left_gain;
  dst->left_value = f.left_value;
  dst->right_sum_gradients = f.right_sum_gradients;
  dst->right_sum_hessians = f.right_sum_hessians;
  dst->right_sum_of_gradients_hessians = f.right_sum_of_gradients_hessians;
  dst->right_count = f.right_count;
  dst->right_gain = f.right_gain;
  dst->right_value = f.right_value;
  dst->num_cat_threshold = f.num_cat_threshold;
  if (f.num_cat_threshold > 0 && dst->cat_threshold != nullptr) {
    if (src->cat_threshold != nullptr) {
      for (int i = 0; i < f.num_cat_threshold; ++i) {
        dst->cat_threshold[i] = src->cat_threshold[i];
      }
      if (dst->cat_threshold_real != nullptr && src->cat_threshold_real != nullptr) {
        for (int i = 0; i < f.num_cat_threshold; ++i) {
          dst->cat_threshold_real[i] = src->cat_threshold_real[i];
        }
      }
    } else {
      dst->num_cat_threshold = 0;
    }
  }
  dst->num_vec_targets = f.num_vec_targets;
  if (f.num_vec_targets > 0 && dst->vec_payload != nullptr) {
    if (src->vec_payload != nullptr) {
      for (int i = 0; i < kNumVecPayloadFields * f.num_vec_targets; ++i) {
        dst->vec_payload[i] = src->vec_payload[i];
      }
    } else {
      dst->num_vec_targets = 0;
    }
  }
}

// sync_copy_batched's block reduction for the used-task sync when every found gain is finite: there
// OtherIsBetterWithTieBreak<double> (tolerance fmax(|a|, |b|) * 0 = 0) is "higher gain, or equal gain and lower
// index", and found beats not found. The key maps a finite gain to an unsigned integer of the same order (-0 shares
// +0's key: they compare equal), not found to 0, below every finite gain's key; the reduction is the maximum of
// (key, then lower index) in integer compares instead of a chain of fp64 compares. Found entries have distinct
// indices (distinct tasks), so the order is strict and the maximum is the original's winner; not-found entries
// all carry the same index (position 0's slot), as in the original.
__device__ __forceinline__ uint64_t FiniteGainOrderKey(const bool found, const double gain) {
  uint64_t bits = static_cast<uint64_t>(__double_as_longlong(gain));
  if (bits == 0x8000000000000000ull) bits = 0;
  const uint64_t key = (bits >> 63) != 0 ? ~bits : (bits | 0x8000000000000000ull);
  return found ? key : 0ull;
}

// blockDim.x a multiple of 32, at most 32 warps; the result is valid in thread 0
__device__ __forceinline__ uint32_t ReduceBestKeyBlock(uint64_t key, uint32_t index, uint64_t* shared_key,
                                                       uint32_t* shared_index) {
  const uint32_t lane = threadIdx.x % WARPSIZE;
  const uint32_t warp_id = threadIdx.x / WARPSIZE;
  const uint32_t num_warps = blockDim.x / WARPSIZE;
#pragma unroll
  for (uint32_t offset = WARPSIZE / 2; offset > 0; offset >>= 1) {
    const uint64_t other_key = __shfl_down_sync(0xffffffffu, key, offset);
    const uint32_t other_index = __shfl_down_sync(0xffffffffu, index, offset);
    if (other_key > key || (other_key == key && other_index < index)) {
      key = other_key;
      index = other_index;
    }
  }
  if (lane == 0) {
    shared_key[warp_id] = key;
    shared_index[warp_id] = index;
  }
  __syncthreads();
  if (warp_id == 0) {
    key = lane < num_warps ? shared_key[lane] : 0ull;
    index = lane < num_warps ? shared_index[lane] : 0xffffffffu;
#pragma unroll
    for (uint32_t offset = WARPSIZE / 2; offset > 0; offset >>= 1) {
      const uint64_t other_key = __shfl_down_sync(0xffffffffu, key, offset);
      const uint32_t other_index = __shfl_down_sync(0xffffffffu, index, offset);
      if (other_key > key || (other_key == key && other_index < index)) {
        key = other_key;
        index = other_index;
      }
    }
  }
  return index;
}

// Batched reduction over the per-pair task regions: blockIdx.x = 0 (smaller) / 1
// (larger), blockIdx.y = pair, blockIdx.z = task block (num_tasks may exceed one
// sync block for wide datasets). Each block reduces its slice of one leaf's
// 2 * num_tasks region exactly like SyncBestSplitForLeafKernel (same block size,
// same task slicing, same reduction order, hence bit-identical results) and
// writes that leaf's slot of the per-leaf best-split cache (block z writes slot
// leaf + z * num_leaves, exactly like the per-pair kernel); leaves of different
// pairs are disjoint, so no conflicts. Multi-block leaves are merged afterwards
// by SyncBestSplitForLevelKernelAllBlocks (the per-pair AllBlocks replica).
// BATCHED (cuda_plan key sync_copy_batched, host-launched flow): when every found gain of the block is finite, the
// block reduction is ReduceBestKeyBlock (the same winner: found entries have distinct slots; not-found entries tie on
// key 0 and the lowest index, thread 0's own slot, as ReduceBestGain keeps it) and thread 0 copies the winner with
// LoadSplitInfoFields / StoreSplitInfoFields; otherwise ReduceBestGain as before.
template <bool BATCHED = false>
__global__ void SyncBestSplitForLevelKernel(
  const CUDAHybridPairDescriptor* pair_descs,
  CUDASplitInfo* cuda_leaf_best_split_info,
  const SplitFindTask* tasks,
  const int8_t* is_feature_used_bytree_arg,
  const int8_t* const* node_masks,
  const CUDASplitInfo* cuda_best_split_info,
  const int num_tasks,
  const int num_leaves,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const bool gate_on_desc_counts,
  const CUDADeviceLevelState* dls) {
  // cuda_plan key device_levels: a worst-case launch's pair past the level's live pairs
  if (DeviceLevelBeyondLivePairs(dls, blockIdx.y)) {
    return;
  }
  __shared__ double shared_gain_buffer[WARPSIZE];
  __shared__ bool shared_found_buffer[WARPSIZE];
  __shared__ uint32_t shared_thread_index_buffer[WARPSIZE];
  const unsigned int pair_index = blockIdx.y;
  const bool is_larger = (blockIdx.x == 1);
  const unsigned int leaf_block_index = blockIdx.z;
  const CUDAHybridPairDescriptor* desc = pair_descs + pair_index;
  // leaf index and validity mirror the find kernel: the leaf index comes from
  // the struct (written by the batched apply kernels; equal to the host value in
  // the classic flow) and the host validity flags are combined (bitwise AND) with the on-device
  // min_data/min_hessian gates so the speculative single-sync flow needs no
  // host-side child statistics.
  const CUDALeafSplitsStruct* leaf_splits = is_larger ? desc->larger_struct : desc->smaller_struct;
  const int leaf_index = leaf_splits->leaf_index;
  if (leaf_index < 0) {
    return;
  }
  bool leaf_valid = is_larger ? (desc->larger_valid != 0) : (desc->smaller_valid != 0);
  // Under NCCL (gate_on_desc_counts) the struct's num_data_in_leaf is the
  // rank-LOCAL row count -- gating on it re-imposes min_data_in_leaf per rank
  // and silently prunes leaves that are globally splittable (a 2-rank run cut
  // trees at half size). The descriptor counts are host-written GLOBAL counts
  // there; the struct hessian sums are global either way.
  const data_size_t gate_num_data = gate_on_desc_counts ?
    (is_larger ? desc->num_data_in_larger_leaf : desc->num_data_in_smaller_leaf) :
    leaf_splits->num_data_in_leaf;
  leaf_valid = leaf_valid && gate_num_data > min_data_in_leaf &&
    leaf_splits->sum_of_hessians > min_sum_hessian_in_leaf;
  if (!leaf_valid) {
    // mirror SetInvalidLeafSplitInfoKernel of the per-pair path (block-slot
    // copies for z >= 1 stay stale, so the AllBlocks merge skips invalid leaves)
    if (threadIdx.x == 0 && leaf_block_index == 0) {
      cuda_leaf_best_split_info[leaf_index].is_valid = false;
    }
    return;
  }
  const uint32_t threadIdx_x = threadIdx.x;
  const CUDASplitInfo* pair_split_info = cuda_best_split_info +
    static_cast<size_t>(pair_index) * (2 * static_cast<size_t>(num_tasks));
  bool best_found = false;
  double best_gain = kMinScore;
  const int task_index = static_cast<int>(leaf_block_index * blockDim.x + threadIdx_x);
  const uint32_t read_index = is_larger ? static_cast<uint32_t>(task_index + num_tasks) : static_cast<uint32_t>(task_index);
  // The nothing-found default MUST name a slot of THIS role (in bounds).
  // It used to be plain 0 == (smaller role, task 0): when this role's fresh
  // search found no valid split, thread 0 then consulted the SMALLER role's
  // task-0 slot -- which is stale whenever the smaller sibling was skipped
  // (e.g. it sits at exactly min_data_in_leaf), because the find kernel
  // early-returns for invalid roles and never rewrites their slots. The
  // is_valid flag left there by an EARLIER level passed the final guard, and
  // an ancestor's candidate (tagged with tasks[0]'s feature, the lowest real
  // feature index) was resurrected as this leaf's best split: min_data
  // violations, leaf_weight != leaf_count, and unreachable leaves in the
  // serialized model. An own-role default is always safe: the slot is fresh
  // whenever this (valid) role was searched, and the mask re-check below
  // rejects tasks the compacted find skipped.
  const int safe_task_index = task_index < num_tasks ? task_index : num_tasks - 1;
  uint32_t shared_read_index = is_larger ? static_cast<uint32_t>(safe_task_index + num_tasks)
                                         : static_cast<uint32_t>(safe_task_index);
  // cuda_plan key level_bynode_masks: the find launched the leaf's own task list, so its node mask names the slots
  // written for it
  const int8_t* is_feature_used_bytree = node_masks != nullptr ? node_masks[leaf_index] : is_feature_used_bytree_arg;
  // Feature-sampled trees launch the batched find over USED tasks only, leaving
  // unused tasks' output slots stale; mask them to not-found here. This is
  // bit-identical to the per-pair reduction, where those lanes hold the
  // is_valid=false slots the (full-grid) find would have written: a not-found
  // lane never propagates its gain/read-index through ReduceBestGain.
  if (task_index < num_tasks &&
      (is_feature_used_bytree == nullptr ||
       is_feature_used_bytree[tasks[task_index].inner_feature_index])) {
    best_found = pair_split_info[read_index].is_valid;
    best_gain = pair_split_info[read_index].gain;
    shared_read_index = read_index;
  }
  bool finite_keys = false;
  if (BATCHED) {
    finite_keys = !__syncthreads_or(best_found && !isfinite(best_gain));
  } else {
    __syncthreads();
  }
  uint32_t best_read_index;
  if (BATCHED && finite_keys) {
    __shared__ uint64_t shared_key_buffer[BATCHED ? WARPSIZE : 1];
    best_read_index = ReduceBestKeyBlock(FiniteGainOrderKey(best_found, best_gain), shared_read_index,
                                         shared_key_buffer, shared_thread_index_buffer);
  } else {
    best_read_index = ReduceBestGain(best_gain, best_found, shared_read_index,
        shared_gain_buffer, shared_found_buffer, shared_thread_index_buffer);
  }
  if (threadIdx.x == 0) {
    CUDASplitInfo* cuda_split_info = cuda_leaf_best_split_info +
      static_cast<unsigned int>(leaf_index) + leaf_block_index * static_cast<unsigned int>(num_leaves);
    const int best_task_index = best_read_index >= static_cast<uint32_t>(num_tasks) ?
      static_cast<int>(best_read_index) - num_tasks : static_cast<int>(best_read_index);
    // when nothing was found the reduction returns thread 0's own lane, whose
    // slot may be stale under task compaction: re-apply the mask before reading
    const bool best_task_used = is_feature_used_bytree == nullptr ||
      is_feature_used_bytree[tasks[best_task_index].inner_feature_index];
    const CUDASplitInfo* best_split_info = pair_split_info + best_read_index;
    if (BATCHED) {
      // best_task_index is a task index whatever the slot holds: both loads in bounds
      const int best_feature = tasks[best_task_index].inner_feature_index;
      const SplitInfoFields best = LoadSplitInfoFields(best_split_info);
      if (best_task_used && best.is_valid) {
        StoreSplitInfoFields(cuda_split_info, best, best_split_info);
        cuda_split_info->inner_feature_index = best_feature;
        cuda_split_info->is_valid = true;
      } else {
        cuda_split_info->gain = kMinScore;
        cuda_split_info->is_valid = false;
      }
    } else if (best_task_used && best_split_info->is_valid) {
      *cuda_split_info = *best_split_info;
      cuda_split_info->inner_feature_index = tasks[best_task_index].inner_feature_index;
      cuda_split_info->is_valid = true;
    } else {
      cuda_split_info->gain = kMinScore;
      cuda_split_info->is_valid = false;
      cuda_split_info->inner_feature_index = -1;
    }
  }
}

// Cross-block merge for wide datasets (num_tasks > one sync block): one block per
// (leaf role, pair) sequentially folds block slots 1..num_blocks_per_leaf-1 into
// slot 0 with the exact comparison (and hence tie-break order: the LOWEST task
// block wins ties) of the per-pair SyncBestSplitForLeafKernelAllBlocks.
__global__ void SyncBestSplitForLevelKernelAllBlocks(
  const CUDAHybridPairDescriptor* pair_descs,
  CUDASplitInfo* cuda_leaf_best_split_info,
  const unsigned int num_blocks_per_leaf,
  const int num_leaves,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const bool gate_on_desc_counts,
  const CUDADeviceLevelState* dls) {
  // cuda_plan key device_levels: a worst-case launch's pair past the level's live pairs
  if (DeviceLevelBeyondLivePairs(dls, blockIdx.y)) {
    return;
  }
  const unsigned int pair_index = blockIdx.y;
  const bool is_larger = (blockIdx.x == 1);
  const CUDAHybridPairDescriptor* desc = pair_descs + pair_index;
  const CUDALeafSplitsStruct* leaf_splits = is_larger ? desc->larger_struct : desc->smaller_struct;
  const int leaf_index = leaf_splits->leaf_index;
  if (leaf_index < 0) {
    return;
  }
  bool leaf_valid = is_larger ? (desc->larger_valid != 0) : (desc->smaller_valid != 0);
  // same NCCL local-vs-global count distinction as SyncBestSplitForLevelKernel
  const data_size_t gate_num_data = gate_on_desc_counts ?
    (is_larger ? desc->num_data_in_larger_leaf : desc->num_data_in_smaller_leaf) :
    leaf_splits->num_data_in_leaf;
  leaf_valid = leaf_valid && gate_num_data > min_data_in_leaf &&
    leaf_splits->sum_of_hessians > min_sum_hessian_in_leaf;
  if (!leaf_valid) {
    // the sync kernel's block-slot copies were skipped for this leaf
    return;
  }
  CUDASplitInfo* leaf_split_info = cuda_leaf_best_split_info + leaf_index;
  for (unsigned int block_index = 1; block_index < num_blocks_per_leaf; ++block_index) {
    const unsigned int leaf_read_pos = static_cast<unsigned int>(leaf_index) +
      block_index * static_cast<unsigned int>(num_leaves);
    const CUDASplitInfo* other_split_info = cuda_leaf_best_split_info + leaf_read_pos;
    if ((other_split_info->is_valid && leaf_split_info->is_valid &&
      other_split_info->gain > leaf_split_info->gain) ||
        (!leaf_split_info->is_valid && other_split_info->is_valid)) {
      *leaf_split_info = *other_split_info;
    }
  }
}

// Used-task level sync (cuda_plan key sync_used_tasks): one block per (leaf role, pair) replaces
// SyncBestSplitForLevelKernel's blocks of NUM_TASKS_PER_SYNC_BLOCK tasks over every task plus the AllBlocks merge.
// Each thread folds the used tasks at positions threadIdx.x, threadIdx.x + blockDim.x, ... (ascending task order;
// used_task_indices == nullptr means every task) keeping the first strict maximum, then the block reduces through
// ReduceBestGain. With finite gains, OtherIsBetterWithTieBreak (fp64: no tolerance) and the merge's strict ">"
// with the lower block holding both order (gain, then lower task) strictly, and unused or not-found lanes never
// win, so the original's winner is the unique maximum of the found used tasks, which any fold order returns. A
// non-finite found gain breaks the total order, so then the block replays the original exactly: every
// 1024-task block's 32 warps (run as virtual warps, same lanes, same shuffle tree), its 32-warp reduction and
// mask, then the merge's sequential fold over blocks. Only slot leaf_index is written, with the value the
// original leaves there; the per-block slots leaf + z * num_leaves are scratch of the merge.
// The used-task reads do not depend on the leaf, so they are issued before the leaf's validity loads.
// BATCHED (cuda_plan key sync_copy_batched): the winner's slot, its validity and its task's feature index are
// loaded in one batch before any store (LoadSplitInfoFields / StoreSplitInfoFields), the same values written.
// blockDim.x: a multiple of 32, at most NUM_TASKS_PER_SYNC_BLOCK.
// cuda_plan key readback_fused: warp 0 of the block copies the leaf entry its thread 0 has just written (the whole
// struct, exactly the bytes a copy of the device array would carry) into the mapped host staging; the caller is the
// whole block, after thread 0's stores (no-op without a staging pointer)
__device__ __forceinline__ void MirrorLeafBestSplitEntry(const CUDASplitInfo* entry, CUDASplitInfo* mirror_entry) {
  static_assert(sizeof(CUDASplitInfo) % sizeof(uint64_t) == 0, "CUDASplitInfo is copied in 8-byte words");
  constexpr int kWords = static_cast<int>(sizeof(CUDASplitInfo) / sizeof(uint64_t));
  if (mirror_entry == nullptr || threadIdx.x >= WARPSIZE) {
    return;
  }
  // thread 0's stores to the entry are visible to its warp after the warp barrier
  __syncwarp();
  const volatile uint64_t* src = reinterpret_cast<const volatile uint64_t*>(entry);
  uint64_t* dst = reinterpret_cast<uint64_t*>(mirror_entry);
  for (int w = static_cast<int>(threadIdx.x); w < kWords; w += WARPSIZE) {
    dst[w] = src[w];
  }
}

template <bool BATCHED>
__device__ __forceinline__ void SyncBestSplitForLevelUsedTasksBody(
  const CUDAHybridPairDescriptor* pair_descs,
  CUDASplitInfo* cuda_leaf_best_split_info,
  const SplitFindTask* tasks,
  const int8_t* is_feature_used_bytree_arg,
  const int* used_task_indices_arg,
  const int num_used_tasks_arg,
  const int8_t* const* node_masks,
  const int* node_tasks,
  const CUDASplitInfo* cuda_best_split_info,
  const int num_tasks,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const bool gate_on_desc_counts,
  CUDASplitInfo* leaf_best_split_mirror) {
  constexpr int kReplayWarps = NUM_TASKS_PER_SYNC_BLOCK / WARPSIZE;
  __shared__ double shared_gain_buffer[kReplayWarps];
  __shared__ bool shared_found_buffer[kReplayWarps];
  __shared__ uint32_t shared_thread_index_buffer[kReplayWarps];
  const unsigned int pair_index = blockIdx.y;
  const bool is_larger = (blockIdx.x == 1);
  const CUDASplitInfo* pair_split_info = cuda_best_split_info +
    static_cast<size_t>(pair_index) * (2 * static_cast<size_t>(num_tasks));
  const uint32_t role_offset = is_larger ? static_cast<uint32_t>(num_tasks) : 0u;
  const int8_t* is_feature_used_bytree = is_feature_used_bytree_arg;
  const int* used_task_indices = used_task_indices_arg;
  int num_used_tasks = num_used_tasks_arg;
  bool node_list_empty = false;
  if (node_tasks != nullptr) {
    // cuda_plan key level_bynode_masks: the find launched each leaf's own task list (unlisted slots are stale), so
    // the fold runs over that list and the exact replay masks with the leaf's node mask; a leaf with an empty list
    // (or an invalid role, whose table entries are stale) folds nothing and is written invalid below
    const CUDAHybridPairDescriptor* node_desc = pair_descs + pair_index;
    const CUDALeafSplitsStruct* node_leaf = is_larger ? node_desc->larger_struct : node_desc->smaller_struct;
    const int node_leaf_index = node_leaf->leaf_index;
    const bool role_valid = is_larger ? (node_desc->larger_valid != 0) : (node_desc->smaller_valid != 0);
    num_used_tasks = 0;
    if (node_leaf_index >= 0 && role_valid) {
      const int* range = node_tasks + 2 * node_leaf_index;
      used_task_indices = node_tasks + range[0];
      num_used_tasks = range[1];
      is_feature_used_bytree = node_masks[node_leaf_index];
    }
    node_list_empty = num_used_tasks == 0;
  }
  bool found = false;
  bool non_finite = false;
  double gain = kMinScore;
  // a thread that finds nothing keeps the slot of position 0, which thread 0 reads and finds invalid, so a
  // reduction that finds nothing returns an invalid slot
  uint32_t read_index = role_offset +
    static_cast<uint32_t>(used_task_indices != nullptr && num_used_tasks > 0 ? used_task_indices[0] : 0);
  const CUDAHybridPairDescriptor* desc = pair_descs + pair_index;
  const CUDALeafSplitsStruct* leaf_splits;
  int leaf_index;
  bool leaf_valid;
  if (BATCHED) {
    // the fold in chunks of kFold positions per thread (pos, pos + blockDim.x, ...: the same ascending order):
    // a chunk's task-index loads, then its validity and gain loads (the gain is loaded whatever the validity, so it
    // does not wait for it), then its compares; the leaf descriptor's loads go out with the first chunk's
    constexpr int kFold = 4;
    const int stride = static_cast<int>(blockDim.x);
    uint32_t idx[kFold];
    bool valid[kFold];
    double task_gain[kFold];
    auto load_indices = [&](const int first) {
#pragma unroll
      for (int k = 0; k < kFold; ++k) {
        const int pos = first + k * stride;
        idx[k] = role_offset + static_cast<uint32_t>(
          pos < num_used_tasks ? (used_task_indices != nullptr ? used_task_indices[pos] : pos) : 0);
      }
    };
    // a leaf the descriptor marks invalid is written invalid below whatever the fold finds: its slots are not read
    // (the flag arrives with the task indices, so the slot loads wait no longer)
    bool fold_slots = true;
    auto load_slots = [&](const int first) {
#pragma unroll
      for (int k = 0; k < kFold; ++k) {
        valid[k] = false;
        task_gain[k] = 0.0;
        if (fold_slots && first + k * stride < num_used_tasks) {
          valid[k] = pair_split_info[idx[k]].is_valid;
          task_gain[k] = pair_split_info[idx[k]].gain;
        }
      }
    };
    auto fold = [&]() {
#pragma unroll
      for (int k = 0; k < kFold; ++k) {
        if (valid[k]) {
          non_finite = non_finite || !isfinite(task_gain[k]);
          if (!found || task_gain[k] > gain) {
            found = true;
            gain = task_gain[k];
            read_index = idx[k];
          }
        }
      }
    };
    const int first = static_cast<int>(threadIdx.x);
    load_indices(first);
    leaf_splits = is_larger ? desc->larger_struct : desc->smaller_struct;
    const bool desc_valid = is_larger ? (desc->larger_valid != 0) : (desc->smaller_valid != 0);
    const data_size_t desc_num_data = is_larger ? desc->num_data_in_larger_leaf : desc->num_data_in_smaller_leaf;
    fold_slots = desc_valid;
    load_slots(first);
    leaf_index = leaf_splits->leaf_index;
    // same NCCL local-vs-global count distinction as SyncBestSplitForLevelKernel
    const data_size_t gate_num_data = gate_on_desc_counts ? desc_num_data : leaf_splits->num_data_in_leaf;
    const double leaf_sum_hessians = leaf_splits->sum_of_hessians;
    fold();
    for (int next = first + kFold * stride; next < num_used_tasks; next += kFold * stride) {
      load_indices(next);
      load_slots(next);
      fold();
    }
    if (leaf_index < 0) {
      return;
    }
    leaf_valid = desc_valid && gate_num_data > min_data_in_leaf && leaf_sum_hessians > min_sum_hessian_in_leaf &&
      !node_list_empty;
  } else {
    for (int pos = static_cast<int>(threadIdx.x); pos < num_used_tasks; pos += static_cast<int>(blockDim.x)) {
      const uint32_t task_read_index = role_offset +
        static_cast<uint32_t>(used_task_indices != nullptr ? used_task_indices[pos] : pos);
      if (pair_split_info[task_read_index].is_valid) {
        const double task_gain = pair_split_info[task_read_index].gain;
        non_finite = non_finite || !isfinite(task_gain);
        if (!found || task_gain > gain) {
          found = true;
          gain = task_gain;
          read_index = task_read_index;
        }
      }
    }
    leaf_splits = is_larger ? desc->larger_struct : desc->smaller_struct;
    leaf_index = leaf_splits->leaf_index;
    if (leaf_index < 0) {
      return;
    }
    leaf_valid = is_larger ? (desc->larger_valid != 0) : (desc->smaller_valid != 0);
    // same NCCL local-vs-global count distinction as SyncBestSplitForLevelKernel
    const data_size_t gate_num_data = gate_on_desc_counts ?
      (is_larger ? desc->num_data_in_larger_leaf : desc->num_data_in_smaller_leaf) :
      leaf_splits->num_data_in_leaf;
    leaf_valid = leaf_valid && gate_num_data > min_data_in_leaf &&
      leaf_splits->sum_of_hessians > min_sum_hessian_in_leaf && !node_list_empty;
  }
  CUDASplitInfo* cuda_split_info = cuda_leaf_best_split_info + leaf_index;
  CUDASplitInfo* mirror_entry = leaf_best_split_mirror != nullptr ? leaf_best_split_mirror + leaf_index : nullptr;
  if (!leaf_valid) {
    if (threadIdx.x == 0) {
      cuda_split_info->is_valid = false;
    }
    MirrorLeafBestSplitEntry(cuda_split_info, mirror_entry);
    return;
  }
  if (!__syncthreads_or(non_finite)) {
    __shared__ uint64_t shared_key_buffer[BATCHED ? kReplayWarps : 1];
    const uint32_t best_read_index = BATCHED ?
      ReduceBestKeyBlock(FiniteGainOrderKey(found, gain), read_index, shared_key_buffer, shared_thread_index_buffer) :
      ReduceBestGain(gain, found, read_index, shared_gain_buffer, shared_found_buffer, shared_thread_index_buffer);
    if (threadIdx.x == 0) {
      const CUDASplitInfo* best_split_info = pair_split_info + best_read_index;
      if (BATCHED) {
        // best_read_index - role_offset is always a task index (a used task, or position 0's), so both loads are
        // in bounds whatever the slot holds
        const int best_feature = tasks[best_read_index - role_offset].inner_feature_index;
        const SplitInfoFields best = LoadSplitInfoFields(best_split_info);
        if (best.is_valid) {
          StoreSplitInfoFields(cuda_split_info, best, best_split_info);
          cuda_split_info->inner_feature_index = best_feature;
          cuda_split_info->is_valid = true;
        } else {
          cuda_split_info->gain = kMinScore;
          cuda_split_info->is_valid = false;
        }
      } else if (best_split_info->is_valid) {
        *cuda_split_info = *best_split_info;
        cuda_split_info->inner_feature_index = tasks[best_read_index - role_offset].inner_feature_index;
        cuda_split_info->is_valid = true;
      } else {
        cuda_split_info->gain = kMinScore;
        cuda_split_info->is_valid = false;
      }
    }
    MirrorLeafBestSplitEntry(cuda_split_info, mirror_entry);
    return;
  }
  // exact replay of SyncBestSplitForLevelKernel (blocks of NUM_TASKS_PER_SYNC_BLOCK threads: warp w, lane l holds
  // task z * NUM_TASKS_PER_SYNC_BLOCK + 32 w + l) and the AllBlocks merge; only thread 0's merge state is used
  const uint32_t lane = threadIdx.x % WARPSIZE;
  const int warp_id = static_cast<int>(threadIdx.x / WARPSIZE);
  const int num_warps = static_cast<int>(blockDim.x / WARPSIZE);
  bool merged_valid = false;
  double merged_gain = kMinScore;
  uint32_t merged_read_index = 0;
  const int num_blocks_per_leaf = (num_tasks + NUM_TASKS_PER_SYNC_BLOCK - 1) / NUM_TASKS_PER_SYNC_BLOCK;
  for (int block_index = 0; block_index < num_blocks_per_leaf; ++block_index) {
    for (int virtual_warp = warp_id; virtual_warp < kReplayWarps; virtual_warp += num_warps) {
      const int task_index = block_index * NUM_TASKS_PER_SYNC_BLOCK + virtual_warp * WARPSIZE + static_cast<int>(lane);
      const int safe_task_index = task_index < num_tasks ? task_index : num_tasks - 1;
      bool best_found = false;
      double best_gain = kMinScore;
      uint32_t shared_read_index = role_offset + static_cast<uint32_t>(safe_task_index);
      if (task_index < num_tasks &&
          (is_feature_used_bytree == nullptr ||
           is_feature_used_bytree[tasks[task_index].inner_feature_index])) {
        shared_read_index = role_offset + static_cast<uint32_t>(task_index);
        best_found = pair_split_info[shared_read_index].is_valid;
        best_gain = pair_split_info[shared_read_index].gain;
      }
      ReduceBestGainWarp(best_gain, best_found, shared_read_index, shared_gain_buffer + virtual_warp,
                         shared_found_buffer + virtual_warp, shared_thread_index_buffer + virtual_warp);
    }
    __syncthreads();
    if (warp_id == 0) {
      // ReduceBestGain's second stage with its block of kReplayWarps warps
      const bool has_warp = lane < static_cast<uint32_t>(kReplayWarps);
      const uint32_t best_read_index = ReduceBestGainBlock(
        has_warp ? shared_gain_buffer[lane] : static_cast<double>(kMinScore),
        has_warp ? shared_found_buffer[lane] : false,
        has_warp ? shared_thread_index_buffer[lane] : 0u);
      if (lane == 0) {
        const int best_task_index = static_cast<int>(best_read_index - role_offset);
        const bool best_task_used = is_feature_used_bytree == nullptr ||
          is_feature_used_bytree[tasks[best_task_index].inner_feature_index];
        const CUDASplitInfo* best_split_info = pair_split_info + best_read_index;
        const bool block_valid = best_task_used && best_split_info->is_valid;
        const double block_gain = block_valid ? best_split_info->gain : static_cast<double>(kMinScore);
        if (block_index == 0 || (block_valid && merged_valid && block_gain > merged_gain) ||
            (!merged_valid && block_valid)) {
          merged_valid = block_valid;
          merged_gain = block_gain;
          merged_read_index = best_read_index;
        }
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    if (merged_valid) {
      *cuda_split_info = pair_split_info[merged_read_index];
      cuda_split_info->inner_feature_index = tasks[merged_read_index - role_offset].inner_feature_index;
      cuda_split_info->is_valid = true;
    } else {
      cuda_split_info->gain = kMinScore;
      cuda_split_info->is_valid = false;
      cuda_split_info->inner_feature_index = -1;
    }
  }
  MirrorLeafBestSplitEntry(cuda_split_info, mirror_entry);
}

// DL (cuda_plan key device_levels): the last block runs the next prefix level's select (DeviceLevelSelectBlockFast,
// the config staged in shared memory)
template <bool BATCHED, bool DL = false>
__global__ void SyncBestSplitForLevelUsedTasksKernel(
  const CUDAHybridPairDescriptor* pair_descs,
  CUDASplitInfo* cuda_leaf_best_split_info,
  const SplitFindTask* tasks,
  const int8_t* is_feature_used_bytree_arg,
  const int* used_task_indices_arg,
  const int num_used_tasks_arg,
  const int8_t* const* node_masks,
  const int* node_tasks,
  const CUDASplitInfo* cuda_best_split_info,
  const int num_tasks,
  const data_size_t min_data_in_leaf,
  const double min_sum_hessian_in_leaf,
  const bool gate_on_desc_counts,
  CUDASplitInfo* leaf_best_split_mirror,
  const CUDADeviceLevelState* dls,
  const CUDADeviceLevelConfig* select_cfg,
  const CUDADeviceTreeGraphParams* graph_params = nullptr) {
  PdlWaitForProducer();  // cuda_plan key pdl_level_chain: the find kernel's slots are complete and visible
  if (DeviceLevelBeyondLivePairs(dls, blockIdx.y)) {
    return;  // cuda_plan key device_levels: a worst-case launch's pair past the level's live pairs
  }
  const int eff_num_used_tasks = (graph_params != nullptr && used_task_indices_arg != nullptr) ?
    graph_params->num_used_tasks : num_used_tasks_arg;
  SyncBestSplitForLevelUsedTasksBody<BATCHED>(pair_descs, cuda_leaf_best_split_info, tasks, is_feature_used_bytree_arg, used_task_indices_arg, eff_num_used_tasks, node_masks, node_tasks, cuda_best_split_info, num_tasks, min_data_in_leaf, min_sum_hessian_in_leaf, gate_on_desc_counts, leaf_best_split_mirror);
  if constexpr (DL) {
    // cuda_plan key device_levels: the last block of the level's live pairs to write its leaf entry runs the next
    // level's select (DeviceLevelSelectBlock) on every leaf's entry; each block's writes are fenced before it counts
    __shared__ int s_last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      const unsigned int expected = 2u * static_cast<unsigned int>(dls->live_pairs);
      CUDADeviceLevelState* st = select_cfg->state;
      s_last = atomicAdd(&st->sync_blocks_done, 1u) + 1u == expected ? 1 : 0;
    }
    __syncthreads();
    if (s_last != 0) {
      __threadfence();
      // read through the global pointer, every field access after a store is a reload (the compiler cannot rule
      // out aliasing); one shared copy of the config serves the whole select
      __shared__ CUDADeviceLevelConfig s_cfg;
      static_assert(sizeof(CUDADeviceLevelConfig) % sizeof(uint64_t) == 0, "the config is copied as 8-byte words");
      constexpr int kCfgWords = static_cast<int>(sizeof(CUDADeviceLevelConfig) / sizeof(uint64_t));
      for (int w = static_cast<int>(threadIdx.x); w < kCfgWords; w += static_cast<int>(blockDim.x)) {
        reinterpret_cast<uint64_t*>(&s_cfg)[w] = reinterpret_cast<const uint64_t*>(select_cfg)[w];
      }
      __syncthreads();
      DeviceLevelSelectBlockFast<kDeviceLevelMaxPairs>(s_cfg, dls->levels_applied);
      if (threadIdx.x == 0) {
        s_cfg.state->sync_blocks_done = 0;
      }
    }
  }
}

void CUDABestSplitFinder::FillDeviceTreeGraphParams(CUDADeviceTreeGraphParams* params) {
  // the warp launch's counts exactly as LaunchFindBestSplitsDiscretizedForLevelKernel takes them: 0 / 0 without a
  // warp launch, the fp32 instantiation's under cuda_plan key warp_find_fp32, block-only tasks never counted wide
  int num_narrow = 0;
  int num_wide = 0;
  ComputeWarpFindCounts(&num_narrow, &num_wide);
  const bool fp32_gain = FalcataFP32GainEnabled();
  int& split_block_cap = fp32_gain ? warp_find_split_block_cap_fp32_ : warp_find_split_block_cap_;
  if (split_block_cap < 0 && num_wide > 0) {
    int device = 0;
    CUDASUCCESS_OR_FATAL(cudaGetDevice(&device));
    const int num_sms = FalcataDeviceSMCount(device, kSMSiteFindSplitCap);
    const int blocks_per_sm = fp32_gain ? WarpFindWideBlocksPerSM<float>() : WarpFindWideBlocksPerSM<double>();
    split_block_cap = std::max(1, num_sms) * std::max(1, blocks_per_sm);
  }
  params->num_used_tasks = num_used_tasks_;
  // In quantized mode warp_num_narrow/warp_num_wide hold the warp finder's live task counts;
  // in non-quantized mode warp_num_narrow holds the live slot count of cuda_nonquant_task_order_
  // (including -1 warp-padding sentinels between direction buckets) for FindBestSplitsForLevelThreadKernel.
  if (use_quantized_grad_) {
    params->warp_num_narrow = num_narrow;
    params->warp_num_wide = num_wide;
    params->num_block_only_tasks = MixedBlockOnlyTasks();
  } else {
    params->warp_num_narrow = nonquant_task_order_used_ ? nonquant_task_order_len_ : nonquant_num_numerical_used_;
    params->warp_num_wide = 0;
    params->num_block_only_tasks = has_categorical_feature_ ? nonquant_num_cat_used_ : 0;
  }
  const double cap = static_cast<double>(split_block_cap) * FalcataPlan::Get().find_split_waves;
  params->warp_split_max_blocks = (FalcataPlan::Get().find_split_small && cap >= 4.0) ?
    static_cast<uint32_t>(std::floor(cap / 4.0)) : 0u;
  params->extra_tree_counter = active_extra_tree_counter_;
  params->hessian_ridge_quanta = hessian_ridge_quanta_;
}

void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLevelKernel(
  const CUDAHybridPairDescriptor* pair_descs,
  const int num_pairs,
  const score_t* grad_scale,
  const score_t* hess_scale,
  const bool subtract_on_fly) {
  const bool compact_tasks = num_used_tasks_ > 0 && num_used_tasks_ < num_tasks_;
  if (num_used_tasks_ == 0) {
    return;  // no usable feature this tree; the sync masks every lane not-found
  }
  const bool fp32_gain = FalcataFP32GainEnabled();
  const bool use_warp = WarpFindDiscretizedActive();
  const bool indirect = device_level_state_ != nullptr && device_tree_graph_params_ != nullptr;
  // the warp launch's order (BeforeTrain): the narrow tasks first, eight per warp, then the wide ones, one per warp
  // (find_group_direction: the order's narrow part may carry padding slots, which are not tasks)
  const int num_narrow = use_warp ? warp_find_num_narrow_used_ : 0;
  const int num_wide = use_warp ? warp_find_num_wide_used_ : 0;
  const bool run_warp = use_warp && (num_narrow > 0 || num_wide > 0);
  const bool run_block_mixed = use_warp && num_block_only_used_ > 0;
  // cuda_plan key final_level_sub_in_find: the larger children's histograms were not subtracted, so every task must
  // run in the warp kernel (FinalLevelSubInFindActive); the block kernel reads them as stored
  CHECK(!subtract_on_fly || (run_warp && !run_block_mixed));
  if (FalcataDebug().diag && num_pairs == 1) {
    // single-pair levels: each tree logs at least its root, and the warp kernel's tiers this tree
    const char* kind = !run_warp ? "block" : run_block_mixed ? "warp+block" : "warp";
    const char* tier = !run_warp ? "" : num_wide == 0 ? " (tier: few-position)" :
      num_narrow == 0 ? " (tier: wide)" : " (tier: few-position + wide)";
    Log::Info("split finder: %s kernel for this tree's quantized levels%s", kind, tier);
  }
  if (run_warp) {
    const int* task_order = warp_find_order_used_ ? cuda_warp_find_order_.RawDataReadOnly() :
                            compact_tasks ? cuda_used_task_indices_.RawDataReadOnly() : nullptr;
    const uint64_t narrow_units = static_cast<uint64_t>((num_narrow + 7) / 8);
    const uint64_t sides = static_cast<uint64_t>(num_pairs) * 2;
    const uint64_t warps_plain = (narrow_units + static_cast<uint64_t>(num_wide)) * sides;
    // cuda_plan key find_split_small: a small wide launch (its blocks times four within the device's resident
    // block capacity) runs each wide task on the four warps of one block (see the kernel's layout)
    int& split_block_cap = fp32_gain ? warp_find_split_block_cap_fp32_ : warp_find_split_block_cap_;
    if (split_block_cap < 0 && num_wide > 0) {
      int device = 0;
      CUDASUCCESS_OR_FATAL(cudaGetDevice(&device));
      const int num_sms = FalcataDeviceSMCount(device, kSMSiteFindSplitCap);
      const int blocks_per_sm = fp32_gain ? WarpFindWideBlocksPerSM<float>() : WarpFindWideBlocksPerSM<double>();
      split_block_cap = std::max(1, num_sms) * std::max(1, blocks_per_sm);
    }
    // 4 warps per wide task while the split launch (4x the blocks) fits find_split_waves waves of the capacity,
    // else one warp per task (a 2-warp tier for the launches just past that gate measured neutral: not kept)
    const double cap = static_cast<double>(split_block_cap) * FalcataPlan::Get().find_split_waves;
    const double blocks_plain = static_cast<double>((warps_plain + 3) / 4);
    const int split = FalcataPlan::Get().find_split_small && num_wide > 0 && blocks_plain * 4.0 <= cap ? 4 : 1;
    int split_for_dispatch = split;
    const uint64_t warps = split > 1 ? (((narrow_units + 3) & ~static_cast<uint64_t>(3)) +
                                        static_cast<uint64_t>(split) * static_cast<uint64_t>(num_wide)) * sides :
                                       warps_plain;
    uint64_t launch_warps = warps;
    if (indirect) {
      int bucket_nu = 0;
      int min_nu = 0;
      int bucket_w = 0;
      int min_w = 0;
      BucketWarpUnits(static_cast<int>(narrow_units), (num_tasks_ + 15) / 8, &bucket_nu, &min_nu);
      BucketWarpUnits(num_wide, num_tasks_, &bucket_w, &min_w);
      const uint64_t min_warps_plain = (static_cast<uint64_t>(min_nu) + static_cast<uint64_t>(min_w)) * sides;
      const double min_blocks_plain = static_cast<double>((min_warps_plain + 3) / 4);
      const bool may_split = FalcataPlan::Get().find_split_small && num_wide > 0 && min_blocks_plain * 4.0 <= cap;
      launch_warps = may_split ?
        (((static_cast<uint64_t>(bucket_nu) + 3) & ~static_cast<uint64_t>(3)) +
         4u * static_cast<uint64_t>(bucket_w)) * sides :
        (static_cast<uint64_t>(bucket_nu) + static_cast<uint64_t>(bucket_w)) * sides;
      CHECK_GE(launch_warps, warps);
      split_for_dispatch = may_split ? 4 : 1;
    }
    const unsigned int blocks = static_cast<unsigned int>((launch_warps + 3) / 4);
    const bool wide = num_wide != 0;
    if (fp32_gain) {
      LaunchFindBestSplitsDiscretizedForLevelWarpKernelInner<float>(
        blocks, wide, num_narrow, num_wide, split_for_dispatch, task_order, pair_descs, num_pairs,
        grad_scale, hess_scale, subtract_on_fly, indirect);
    } else {
      LaunchFindBestSplitsDiscretizedForLevelWarpKernelInner<double>(
        blocks, wide, num_narrow, num_wide, split_for_dispatch, task_order, pair_descs, num_pairs,
        grad_scale, hess_scale, subtract_on_fly, indirect);
    }
    if (!run_block_mixed) {
      return;
    }
  }
  if (run_block_mixed) {
    // Mixed warp+block dispatch: launch the block kernel ONLY over the compact list of ineligible (e.g. categorical)
    // tasks used this tree. Both kernels write disjoint slots in cuda_best_split_info_ on cuda_streams_[0]; passing
    // node_tasks = nullptr keeps per-node masking via LevelNodeMaskTable() without re-running warp-handled tasks.
    // cuda_plan key device_graph_indirect: the count changes with every feature sample, so a captured launch takes
    // its bucket (the graph key's) as the grid and the kernel bounds its blocks by the tree's own count from the graph
    // params; the list (rewritten per tree, its buffer sized for every block-only task) is read below that count only
    const dim3 block_grid(indirect ? BucketBlockTasks(num_block_only_used_, warp_find_num_block_tasks_) :
                                     num_block_only_used_, num_pairs, 2);
    CHECK_GE(static_cast<int>(block_grid.x), num_block_only_used_);
    if (extra_trees_ || cat_random_search_ > 0) {
      LaunchFindBestSplitsDiscretizedForLevelKernelInner<true>(
        block_grid, cuda_block_only_task_indices_.RawDataReadOnly(), nullptr, pair_descs, grad_scale, hess_scale,
        /*block_only_list=*/true);
    } else {
      LaunchFindBestSplitsDiscretizedForLevelKernelInner<false>(
        block_grid, cuda_block_only_task_indices_.RawDataReadOnly(), nullptr, pair_descs, grad_scale, hess_scale,
        /*block_only_list=*/true);
    }
    return;
  }
  const int grid_x = LevelNodeTaskLists() != nullptr ? LevelNodeGridX() :
                     compact_tasks ? (indirect ? BucketBlockTasks(num_used_tasks_, num_tasks_) : num_used_tasks_) :
                     num_tasks_;
  dim3 grid_dim(grid_x, num_pairs, 2);
  if (grid_dim.x == 0) {
    return;  // no leaf of the level has a task: the sync writes every leaf not-found
  }
  // Default (fast) and regularized/extra_trees variants live in separate modules
  // (cuda_best_split_finder_level_fast.cu vs cuda_best_split_finder_level_reg.cu), so a run
  // without L1/smoothing/extra_trees never loads the regularized module.
  const int* task_indices = compact_tasks ? cuda_used_task_indices_.RawDataReadOnly() : nullptr;
  const int* node_tasks = LevelNodeTaskLists();
  const bool use_reg = !(lambda_l1_ <= 0.0f) || use_smoothing_ || extra_trees_ || cat_random_search_ > 0 || missing_value_policy_ != 0;
  if (!use_reg) {
    LaunchFindBestSplitsDiscretizedForLevelKernelInner<false>(
      grid_dim, task_indices, node_tasks, pair_descs, grad_scale, hess_scale, /*block_only_list=*/false);
  } else {
    LaunchFindBestSplitsDiscretizedForLevelKernelInner<true>(
      grid_dim, task_indices, node_tasks, pair_descs, grad_scale, hess_scale, /*block_only_list=*/false);
  }
}

void CUDABestSplitFinder::LaunchSyncBestSplitForLevelKernel(
  const CUDAHybridPairDescriptor* pair_descs,
  const int num_pairs,
  const bool gate_on_desc_counts) {
  const int num_blocks_per_leaf = (num_tasks_ + NUM_TASKS_PER_SYNC_BLOCK - 1) / NUM_TASKS_PER_SYNC_BLOCK;
  const bool compact_tasks = num_used_tasks_ < num_tasks_;
  // sync_used_tasks: a feature-sampled tree (the used-task list is on the device) or a task list wider than one
  // sync block takes one block per leaf over the used tasks only, with no merge kernel
  const bool used_list = compact_tasks && num_used_tasks_ > 0;
  // cuda_plan key readback_fused: only the used-task kernel mirrors, and only into staging already allocated at its
  // full size (never reallocated after, so entries mirrored by earlier levels stay in place)
  const bool mirror_requested = leaf_mirror_requested_;
  leaf_mirror_requested_ = false;
  leaf_mirror_written_ = false;
  // cuda_plan key sync_used_narrow: a task list that fits one sync block (few features) takes the same kernel, which
  // is the only one that mirrors the leaf entries into the readback staging (readback_fused): the separate copy
  // kernel and its cross-stream hand-off of every level go
  const bool all_tasks_one_block = !compact_tasks && num_blocks_per_leaf == 1 && FalcataPlan::Get().sync_used_narrow;
  if (FalcataPlan::Get().sync_used_tasks && (used_list || all_tasks_one_block || (!compact_tasks && num_blocks_per_leaf > 1))) {
    CUDASplitInfo* leaf_mirror = nullptr;
    if (mirror_requested && pinned_leaf_best_split_info_device_ != nullptr &&
        pinned_leaf_best_split_info_size_ >= static_cast<size_t>(num_leaves_)) {
      leaf_mirror = pinned_leaf_best_split_info_device_;
    }
    leaf_mirror_written_ = leaf_mirror != nullptr;
    dim3 used_grid_dim(2, num_pairs);
    // a few hundred used tasks per leaf: 256 threads fold about two each (measured 10 us vs 14 us at 1024)
    constexpr int kSyncUsedTasksThreads = 256;
    const bool indirect = device_level_state_ != nullptr && device_tree_graph_params_ != nullptr;
    #define SyncBestSplitForLevelUsedTasksKernel_ARGS \
      pair_descs, cuda_leaf_best_split_info_.RawData(), cuda_split_find_tasks_.RawData(), \
      compact_tasks ? cuda_is_feature_used_bytree_.RawDataReadOnly() : nullptr, \
      used_list ? cuda_used_task_indices_.RawDataReadOnly() : nullptr, \
      used_list ? (indirect ? 0 : num_used_tasks_) : num_tasks_, \
      LevelNodeMaskTable(), LevelNodeTaskLists(), \
      cuda_best_split_info_.RawData(), num_tasks_, min_data_in_leaf_, min_sum_hessian_in_leaf_, gate_on_desc_counts, \
      leaf_mirror, device_level_state_, device_level_select_cfg_, \
      indirect ? device_tree_graph_params_ : nullptr
    const bool sync_copy_batched = FalcataPlan::Get().sync_copy_batched;
    // cuda_plan key pdl_level_chain: a programmatic dependent of the find kernel launched just before on this stream
    LaunchLevelChainKernel(PdlLevelChainEnabled(),
      device_level_select_cfg_ != nullptr ?
        (sync_copy_batched ? SyncBestSplitForLevelUsedTasksKernel<true, true> :
                             SyncBestSplitForLevelUsedTasksKernel<false, true>) :
        (sync_copy_batched ? SyncBestSplitForLevelUsedTasksKernel<true, false> :
                             SyncBestSplitForLevelUsedTasksKernel<false, false>),
      used_grid_dim, dim3(kSyncUsedTasksThreads), 0, cuda_streams_[0], SyncBestSplitForLevelUsedTasksKernel_ARGS);
    #undef SyncBestSplitForLevelUsedTasksKernel_ARGS
    last_sync_ran_select_ = device_level_select_cfg_ != nullptr;
    return;
  }
  last_sync_ran_select_ = false;
  dim3 grid_dim(2, num_pairs, num_blocks_per_leaf);
  const bool sync_copy_batched = FalcataPlan::Get().sync_copy_batched;
  if (sync_copy_batched) {
    SyncBestSplitForLevelKernel<true><<<grid_dim, NUM_TASKS_PER_SYNC_BLOCK, 0, cuda_streams_[0]>>>(
      pair_descs, cuda_leaf_best_split_info_.RawData(), cuda_split_find_tasks_.RawData(),
      compact_tasks ? cuda_is_feature_used_bytree_.RawDataReadOnly() : nullptr, LevelNodeMaskTable(),
      cuda_best_split_info_.RawData(),
      num_tasks_, num_leaves_, min_data_in_leaf_, min_sum_hessian_in_leaf_, gate_on_desc_counts,
      device_level_state_);
  } else {
    SyncBestSplitForLevelKernel<<<grid_dim, NUM_TASKS_PER_SYNC_BLOCK, 0, cuda_streams_[0]>>>(
      pair_descs, cuda_leaf_best_split_info_.RawData(), cuda_split_find_tasks_.RawData(),
      compact_tasks ? cuda_is_feature_used_bytree_.RawDataReadOnly() : nullptr, LevelNodeMaskTable(),
      cuda_best_split_info_.RawData(),
      num_tasks_, num_leaves_, min_data_in_leaf_, min_sum_hessian_in_leaf_, gate_on_desc_counts,
      device_level_state_);
  }
  if (num_blocks_per_leaf > 1) {
    // stream-ordered after the sync kernel above; same stream as the batched
    // find, so no extra synchronization is needed
    dim3 merge_grid_dim(2, num_pairs);
    SyncBestSplitForLevelKernelAllBlocks<<<merge_grid_dim, 1, 0, cuda_streams_[0]>>>(
      pair_descs,
      cuda_leaf_best_split_info_.RawData(),
      static_cast<unsigned int>(num_blocks_per_leaf),
      num_leaves_,
      min_data_in_leaf_,
      min_sum_hessian_in_leaf_,
      gate_on_desc_counts,
      device_level_state_);
  }
}


// ----- Forced-split support -------------------------------------------------------
// Mirrors FeatureHistogram::GatherInfoForThreshold (both numerical and one-hot
// categorical). Single-threaded so the bin accumulation order matches the CPU
// loop and results are bit-identical. Uses non-FMA IEEE-754 arithmetic for
// LeafGainGivenOutput so constant-target leaves never get a spurious +1 ULP
// split gain from nvcc FMA contraction.
__device__ __forceinline__ double ForcedLeafGainGivenOutput(
    double sum_gradients, double sum_hessians, double l1, double l2, double output) {
  const double g = (l1 > 0.0) ? SplitGainMath::ThresholdL1(sum_gradients, l1) : sum_gradients;
  const double term1 = __dmul_rn(__dmul_rn(2.0, g), output);
  const double term2 = __dmul_rn(__dmul_rn(__dadd_rn(sum_hessians, l2), output), output);
  return -__dadd_rn(term1, term2);
}

__global__ void ComputeForcedSplitKernel(
  const CUDALeafSplitsStruct* leaf_splits,
  const SplitFindTask* task,
  const uint32_t threshold,
  const data_size_t num_data,
  const double lambda_l1,
  const double lambda_l2,
  const double path_smooth,
  const double max_delta_step,
  const double min_gain_to_split,
  const bool fp32_hist,
  const score_t* grad_scale_ptr,
  const score_t* hess_scale_ptr,
  const uint8_t num_bits_in_histogram_bins,
  const double left_constraint_min,
  const double left_constraint_max,
  const double right_constraint_min,
  const double right_constraint_max,
  const int8_t monotone_type,
  CUDASplitInfo* out) {
  const bool is_quant = (grad_scale_ptr != nullptr && hess_scale_ptr != nullptr);
  const double grad_scale = is_quant ? static_cast<double>(*grad_scale_ptr) : 1.0;
  const double hess_scale = is_quant ? static_cast<double>(*hess_scale_ptr) : 1.0;
  const int64_t parent_sgh = is_quant ? leaf_splits->sum_of_gradients_hessians : 0LL;
  double sum_gradients = 0.0;
  double sum_hessians = 0.0;
  if (is_quant) {
    sum_gradients = static_cast<double>(static_cast<int32_t>(parent_sgh >> 32)) * grad_scale;
    sum_hessians = static_cast<double>(static_cast<uint32_t>(parent_sgh & 0xffffffffLL)) * hess_scale;
  } else {
    sum_gradients = leaf_splits->sum_of_gradients;
    sum_hessians = leaf_splits->sum_of_hessians;
  }
  out->num_cat_threshold = 0;
  out->inner_feature_index = task->inner_feature_index;
  if (!(sum_hessians > 0.0) || num_data <= 0 ||
      left_constraint_min > left_constraint_max ||
      right_constraint_min > right_constraint_max) {
    out->is_valid = false;
    out->gain = kMinScore;
    return;
  }
  const double parent_output = leaf_splits->leaf_value;
  const double gain_shift = ForcedLeafGainGivenOutput(
      sum_gradients, sum_hessians, lambda_l1, lambda_l2, parent_output);
  const double min_gain_shift = gain_shift + min_gain_to_split;
  const int8_t offset = static_cast<int8_t>(task->mfb_offset);
  const double cnt_factor = num_data / sum_hessians;
  const hist_t* feature_hist_f64 = leaf_splits->hist_in_leaf + (task->hist_offset << 1);
  const float* feature_hist_f32 = reinterpret_cast<const float*>(leaf_splits->hist_in_leaf) + (task->hist_offset << 1);
  const int32_t* feature_hist_q16 = reinterpret_cast<const int32_t*>(leaf_splits->hist_in_leaf) + task->hist_offset;
  const int64_t* feature_hist_q32 = reinterpret_cast<const int64_t*>(leaf_splits->hist_in_leaf) + task->hist_offset;

  if (task->is_categorical) {
    out->default_left = false;
    if (threshold >= task->num_bin || threshold == 0 ||
        static_cast<int>(threshold) < static_cast<int>(offset)) {
      out->is_valid = false;
      out->gain = kMinScore;
      return;
    }
    const int t = static_cast<int>(threshold) - static_cast<int>(offset);
    int64_t g_i = 0;
    int64_t h_i = 0;
    double grad = 0.0;
    double hess = 0.0;
    if (is_quant) {
      if (num_bits_in_histogram_bins <= 16) {
        const int32_t packed = feature_hist_q16[t];
        g_i = static_cast<int64_t>(static_cast<int16_t>(packed >> 16));
        h_i = static_cast<int64_t>(static_cast<uint16_t>(packed & 0xffff));
      } else {
        const int64_t packed = feature_hist_q32[t];
        g_i = static_cast<int64_t>(static_cast<int32_t>(packed >> 32));
        h_i = static_cast<int64_t>(static_cast<uint32_t>(packed & 0xffffffffLL));
      }
      grad = static_cast<double>(g_i) * grad_scale;
      hess = static_cast<double>(h_i) * hess_scale;
    } else if (fp32_hist) {
      const unsigned int bin_offset = static_cast<unsigned int>(t) << 1;
      grad = static_cast<double>(feature_hist_f32[bin_offset]);
      hess = static_cast<double>(feature_hist_f32[bin_offset + 1]);
    } else {
      const unsigned int bin_offset = static_cast<unsigned int>(t) << 1;
      grad = feature_hist_f64[bin_offset];
      hess = feature_hist_f64[bin_offset + 1];
    }
    const data_size_t left_count = static_cast<data_size_t>(CUDARoundInt(hess * cnt_factor));
    const data_size_t right_count = num_data - left_count;
    if (left_count <= 0 || right_count <= 0 || !(hess > 0.0) || !(sum_hessians - hess > 0.0)) {
      out->is_valid = false;
      out->gain = kMinScore;
      return;
    }
    const double sum_left_hessian = hess + kEpsilon;
    const double sum_right_hessian = sum_hessians - sum_left_hessian;
    const double sum_left_gradient = grad;
    const double sum_right_gradient = sum_gradients - sum_left_gradient;
    double left_output = CUDALeafSplits::CalculateSplittedLeafOutputReg<true>(
        sum_left_gradient, sum_left_hessian, lambda_l1, lambda_l2, path_smooth, max_delta_step,
        left_count, parent_output);
    double right_output = CUDALeafSplits::CalculateSplittedLeafOutputReg<true>(
        sum_right_gradient, sum_right_hessian, lambda_l1, lambda_l2, path_smooth, max_delta_step,
        right_count, parent_output);
    if (left_output < left_constraint_min) {
      left_output = left_constraint_min;
    } else if (left_output > left_constraint_max) {
      left_output = left_constraint_max;
    }
    if (right_output < right_constraint_min) {
      right_output = right_constraint_min;
    } else if (right_output > right_constraint_max) {
      right_output = right_constraint_max;
    }
    const double current_gain =
      ForcedLeafGainGivenOutput(
        sum_right_gradient, sum_right_hessian, lambda_l1, lambda_l2, right_output) +
      ForcedLeafGainGivenOutput(
        sum_left_gradient, sum_left_hessian, lambda_l1, lambda_l2, left_output);
    if (isnan(current_gain) || current_gain <= min_gain_shift) {
      out->is_valid = false;
      out->gain = kMinScore;
      return;
    }
    out->is_valid = true;
    out->threshold = threshold;
    out->default_left = false;
    out->num_cat_threshold = 1;
    if (out->cat_threshold != nullptr) {
      *(out->cat_threshold) = threshold;
    }
    out->gain = current_gain - min_gain_shift;
    out->left_sum_gradients = sum_left_gradient;
    out->left_sum_hessians = sum_left_hessian - kEpsilon;
    out->left_count = left_count;
    out->right_sum_gradients = sum_right_gradient;
    out->right_sum_hessians = sum_right_hessian - kEpsilon;
    out->right_count = right_count;
    if (is_quant) {
      const int64_t left_sgh =
          (static_cast<int64_t>(static_cast<int32_t>(g_i)) << 32) |
          static_cast<int64_t>(static_cast<uint32_t>(h_i));
      const int64_t parent_g_int = static_cast<int64_t>(static_cast<int32_t>(parent_sgh >> 32));
      const int64_t parent_h_int = static_cast<int64_t>(static_cast<uint32_t>(parent_sgh & 0xffffffffLL));
      const int64_t right_sgh =
          (static_cast<int64_t>(static_cast<int32_t>(parent_g_int - g_i)) << 32) |
          static_cast<int64_t>(static_cast<uint32_t>(parent_h_int - h_i));
      out->left_sum_of_gradients_hessians = left_sgh;
      out->right_sum_of_gradients_hessians = right_sgh;
    }
    out->left_value = left_output;
    out->left_gain = CUDALeafSplits::GetLeafGainGivenOutputReg<true>(
        sum_left_gradient, sum_left_hessian - kEpsilon, lambda_l1, lambda_l2, left_output);
    out->right_value = right_output;
    out->right_gain = CUDALeafSplits::GetLeafGainGivenOutputReg<true>(
        sum_right_gradient, sum_right_hessian - kEpsilon, lambda_l1, lambda_l2, right_output);
    return;
  }

  const bool use_na_as_missing = task->na_as_missing;
  const bool skip_default_bin = task->skip_default_bin;

  int64_t sum_right_g_int = 0;
  int64_t sum_right_h_int = 0;
  double sum_right_gradient = 0.0f;
  double sum_right_hessian = kEpsilon;
  data_size_t right_count = 0;
  int t = task->num_bin - 1 - offset - (use_na_as_missing ? 1 : 0);
  const int t_end = 1 - offset;
  for (; t >= t_end; --t) {
    if (static_cast<uint32_t>(t + offset) <= threshold) {
      break;
    }
    if (skip_default_bin && (t + offset) == static_cast<int>(task->default_bin)) {
      continue;
    }
    double grad = 0.0;
    double hess = 0.0;
    if (is_quant) {
      int64_t g_i = 0;
      int64_t h_i = 0;
      if (num_bits_in_histogram_bins <= 16) {
        const int32_t packed = feature_hist_q16[t];
        g_i = static_cast<int64_t>(static_cast<int16_t>(packed >> 16));
        h_i = static_cast<int64_t>(static_cast<uint16_t>(packed & 0xffff));
      } else {
        const int64_t packed = feature_hist_q32[t];
        g_i = static_cast<int64_t>(static_cast<int32_t>(packed >> 32));
        h_i = static_cast<int64_t>(static_cast<uint32_t>(packed & 0xffffffffLL));
      }
      sum_right_g_int += g_i;
      sum_right_h_int += h_i;
      grad = static_cast<double>(g_i) * grad_scale;
      hess = static_cast<double>(h_i) * hess_scale;
    } else if (fp32_hist) {
      const unsigned int bin_offset = static_cast<unsigned int>(t) << 1;
      grad = static_cast<double>(feature_hist_f32[bin_offset]);
      hess = static_cast<double>(feature_hist_f32[bin_offset + 1]);
    } else {
      const unsigned int bin_offset = static_cast<unsigned int>(t) << 1;
      grad = feature_hist_f64[bin_offset];
      hess = feature_hist_f64[bin_offset + 1];
    }
    const data_size_t cnt = static_cast<data_size_t>(CUDARoundInt(hess * cnt_factor));
    sum_right_gradient += grad;
    sum_right_hessian += hess;
    right_count += cnt;
  }
  if (is_quant) {
    sum_right_gradient = static_cast<double>(static_cast<int32_t>(sum_right_g_int)) * grad_scale;
    sum_right_hessian = static_cast<double>(static_cast<uint32_t>(sum_right_h_int)) * hess_scale + kEpsilon;
    right_count = static_cast<data_size_t>(CUDARoundInt((sum_right_hessian - kEpsilon) * cnt_factor));
  }
  const double sum_left_gradient = sum_gradients - sum_right_gradient;
  const double sum_left_hessian = sum_hessians - sum_right_hessian;
  const data_size_t left_count = num_data - right_count;
  if (left_count <= 0 || right_count <= 0 ||
      !(sum_left_hessian > kEpsilon) || !(sum_right_hessian > kEpsilon)) {
    out->is_valid = false;
    out->gain = kMinScore;
    return;
  }
  double left_output = CUDALeafSplits::CalculateSplittedLeafOutputReg<true>(
      sum_left_gradient, sum_left_hessian, lambda_l1, lambda_l2, path_smooth, max_delta_step,
      left_count, parent_output);
  double right_output = CUDALeafSplits::CalculateSplittedLeafOutputReg<true>(
      sum_right_gradient, sum_right_hessian, lambda_l1, lambda_l2, path_smooth, max_delta_step,
      right_count, parent_output);
  if (left_output < left_constraint_min) {
    left_output = left_constraint_min;
  } else if (left_output > left_constraint_max) {
    left_output = left_constraint_max;
  }
  if (right_output < right_constraint_min) {
    right_output = right_constraint_min;
  } else if (right_output > right_constraint_max) {
    right_output = right_constraint_max;
  }
  if ((monotone_type > 0 && left_output > right_output) ||
      (monotone_type < 0 && left_output < right_output)) {
    out->is_valid = false;
    out->gain = kMinScore;
    return;
  }
  const double current_gain =
    ForcedLeafGainGivenOutput(
      sum_left_gradient, sum_left_hessian, lambda_l1, lambda_l2, left_output) +
    ForcedLeafGainGivenOutput(
      sum_right_gradient, sum_right_hessian, lambda_l1, lambda_l2, right_output);
  if (isnan(current_gain) || current_gain <= min_gain_shift) {
    out->is_valid = false;
    out->gain = kMinScore;
    return;
  }
  out->is_valid = true;
  out->threshold = threshold;
  out->default_left = true;
  out->gain = current_gain - min_gain_shift;
  out->left_sum_gradients = sum_left_gradient;
  out->left_sum_hessians = sum_left_hessian - kEpsilon;
  out->left_count = left_count;
  out->right_sum_gradients = sum_right_gradient;
  out->right_sum_hessians = sum_right_hessian - kEpsilon;
  out->right_count = num_data - left_count;
  if (is_quant) {
    const int64_t right_sgh =
        (static_cast<int64_t>(static_cast<int32_t>(sum_right_g_int)) << 32) |
        static_cast<int64_t>(static_cast<uint32_t>(sum_right_h_int));
    const int64_t parent_g_int = static_cast<int64_t>(static_cast<int32_t>(parent_sgh >> 32));
    const int64_t parent_h_int = static_cast<int64_t>(static_cast<uint32_t>(parent_sgh & 0xffffffffLL));
    const int64_t left_sgh =
        (static_cast<int64_t>(static_cast<int32_t>(parent_g_int - sum_right_g_int)) << 32) |
        static_cast<int64_t>(static_cast<uint32_t>(parent_h_int - sum_right_h_int));
    out->right_sum_of_gradients_hessians = right_sgh;
    out->left_sum_of_gradients_hessians = left_sgh;
  }
  out->left_value = left_output;
  out->left_gain = CUDALeafSplits::GetLeafGainGivenOutputReg<true>(
      sum_left_gradient, sum_left_hessian - kEpsilon, lambda_l1, lambda_l2, left_output);
  out->right_value = right_output;
  out->right_gain = CUDALeafSplits::GetLeafGainGivenOutputReg<true>(
      sum_right_gradient, sum_right_hessian - kEpsilon, lambda_l1, lambda_l2, right_output);
}

__global__ void InvalidateLeafBestSplitKernel(
  const int left_leaf_index, const int right_leaf_index,
  CUDASplitInfo* cuda_leaf_best_split_info) {
  if (threadIdx.x == 0) {
    if (left_leaf_index >= 0) {
      cuda_leaf_best_split_info[left_leaf_index].is_valid = false;
      cuda_leaf_best_split_info[left_leaf_index].gain = kMinScore;
      cuda_leaf_best_split_info[left_leaf_index].inner_feature_index = -1;
    }
    if (right_leaf_index >= 0) {
      cuda_leaf_best_split_info[right_leaf_index].is_valid = false;
      cuda_leaf_best_split_info[right_leaf_index].gain = kMinScore;
      cuda_leaf_best_split_info[right_leaf_index].inner_feature_index = -1;
    }
  }
}

void CUDABestSplitFinder::LaunchComputeForcedSplitKernel(
  const CUDALeafSplitsStruct* leaf_splits,
  const SplitFindTask* device_task,
  const uint32_t threshold,
  const data_size_t num_data_in_leaf,
  const score_t* grad_scale,
  const score_t* hess_scale,
  const uint8_t num_bits_in_histogram_bins,
  const double left_constraint_min,
  const double left_constraint_max,
  const double right_constraint_min,
  const double right_constraint_max,
  const int8_t monotone_type,
  CUDASplitInfo* out) {
  ComputeForcedSplitKernel<<<1, 1, 0, exec_stream_>>>(
    leaf_splits, device_task, threshold, num_data_in_leaf,
    lambda_l1_, lambda_l2_, path_smooth_, max_delta_step_, min_gain_to_split_,
    hist_fp32_, grad_scale, hess_scale, num_bits_in_histogram_bins,
    left_constraint_min, left_constraint_max, right_constraint_min, right_constraint_max,
    monotone_type, out);
}

void CUDABestSplitFinder::LaunchInvalidateLeafBestSplitKernel(const int left_leaf_index, const int right_leaf_index) {
  InvalidateLeafBestSplitKernel<<<1, 1, 0, exec_stream_>>>(
    left_leaf_index, right_leaf_index, cuda_leaf_best_split_info_.RawData());
}

__global__ void SyncBestSplitForLeafKernel(const int smaller_leaf_index, const int larger_leaf_index,
  CUDASplitInfo* cuda_leaf_best_split_info,
  // input parameters
  const SplitFindTask* tasks,
  const CUDASplitInfo* cuda_best_split_info,
  const int num_tasks,
  const int num_tasks_aligned,
  const int num_blocks_per_leaf,
  const bool larger_only,
  const int num_leaves) {
  __shared__ double shared_gain_buffer[WARPSIZE];
  __shared__ bool shared_found_buffer[WARPSIZE];
  __shared__ uint32_t shared_thread_index_buffer[WARPSIZE];
  const uint32_t threadIdx_x = threadIdx.x;
  const uint32_t blockIdx_x = blockIdx.x;

  bool best_found = false;
  double best_gain = kMinScore;

  const bool is_smaller = (blockIdx_x < static_cast<unsigned int>(num_blocks_per_leaf) && !larger_only);
  const uint32_t leaf_block_index = (is_smaller || larger_only) ? blockIdx_x : (blockIdx_x - static_cast<unsigned int>(num_blocks_per_leaf));
  const int task_index = static_cast<int>(leaf_block_index * blockDim.x + threadIdx_x);
  const uint32_t read_index = is_smaller ? static_cast<uint32_t>(task_index) : static_cast<uint32_t>(task_index + num_tasks);
  // Same stale-slot hazard as SyncBestSplitForLevelKernel (see the comment
  // there): the nothing-found default used to be plain 0 == (smaller role,
  // task 0). When this kernel syncs the LARGER leaf and its search found no
  // valid split, a stale-valid smaller-role task-0 slot from an earlier
  // search was resurrected as the larger leaf's best split. Default to the
  // lane's OWN role and block instead: those slots are always freshly
  // written when this role was searched, and this kernel is only launched
  // over searched roles.
  const int safe_task_index = task_index < num_tasks ? task_index : num_tasks - 1;
  uint32_t shared_read_index = is_smaller ? static_cast<uint32_t>(safe_task_index)
                                          : static_cast<uint32_t>(safe_task_index + num_tasks);
  if (task_index < num_tasks) {
    best_found = cuda_best_split_info[read_index].is_valid;
    best_gain = cuda_best_split_info[read_index].gain;
    shared_read_index = read_index;
  } else {
    best_found = false;
  }

  __syncthreads();
  const uint32_t best_read_index = ReduceBestGain(best_gain, best_found, shared_read_index,
      shared_gain_buffer, shared_found_buffer, shared_thread_index_buffer);
  if (threadIdx.x == 0) {
    const int leaf_index_ref = is_smaller ? smaller_leaf_index : larger_leaf_index;
    const unsigned buffer_write_pos = static_cast<unsigned int>(leaf_index_ref) + leaf_block_index * num_leaves;
    CUDASplitInfo* cuda_split_info = cuda_leaf_best_split_info + buffer_write_pos;
    const CUDASplitInfo* best_split_info = cuda_best_split_info + best_read_index;
    if (best_split_info->is_valid) {
      *cuda_split_info = *best_split_info;
      cuda_split_info->inner_feature_index = is_smaller ? tasks[best_read_index].inner_feature_index :
        tasks[static_cast<int>(best_read_index) - num_tasks].inner_feature_index;
      cuda_split_info->is_valid = true;
    } else {
      cuda_split_info->gain = kMinScore;
      cuda_split_info->is_valid = false;
      cuda_split_info->inner_feature_index = -1;
    }
  }
}

__global__ void SyncBestSplitForLeafKernelAllBlocks(
  const int smaller_leaf_index,
  const int larger_leaf_index,
  const unsigned int num_blocks_per_leaf,
  const int num_leaves,
  CUDASplitInfo* cuda_leaf_best_split_info,
  const bool larger_only) {
  if (!larger_only) {
    if (blockIdx.x == 0) {
      CUDASplitInfo* smaller_leaf_split_info = cuda_leaf_best_split_info + smaller_leaf_index;
      for (unsigned int block_index = 1; block_index < num_blocks_per_leaf; ++block_index) {
        const unsigned int leaf_read_pos = static_cast<unsigned int>(smaller_leaf_index) + block_index * static_cast<unsigned int>(num_leaves);
        const CUDASplitInfo* other_split_info = cuda_leaf_best_split_info + leaf_read_pos;
        if ((other_split_info->is_valid && smaller_leaf_split_info->is_valid &&
          other_split_info->gain > smaller_leaf_split_info->gain) ||
            (!smaller_leaf_split_info->is_valid && other_split_info->is_valid)) {
          *smaller_leaf_split_info = *other_split_info;
        }
      }
    }
  }
  if (larger_leaf_index >= 0) {
    if (blockIdx.x == 1 || larger_only) {
      CUDASplitInfo* larger_leaf_split_info = cuda_leaf_best_split_info + larger_leaf_index;
      for (unsigned int block_index = 1; block_index < num_blocks_per_leaf; ++block_index) {
        const unsigned int leaf_read_pos = static_cast<unsigned int>(larger_leaf_index) + block_index * static_cast<unsigned int>(num_leaves);
        const CUDASplitInfo* other_split_info = cuda_leaf_best_split_info + leaf_read_pos;
        if ((other_split_info->is_valid && larger_leaf_split_info->is_valid &&
          other_split_info->gain > larger_leaf_split_info->gain) ||
            (!larger_leaf_split_info->is_valid && other_split_info->is_valid)) {
            *larger_leaf_split_info = *other_split_info;
        }
      }
    }
  }
}

__global__ void SetInvalidLeafSplitInfoKernel(
  CUDASplitInfo* cuda_leaf_best_split_info,
  const bool is_smaller_leaf_valid,
  const bool is_larger_leaf_valid,
  const int smaller_leaf_index,
  const int larger_leaf_index) {
  if (!is_smaller_leaf_valid) {
    cuda_leaf_best_split_info[smaller_leaf_index].is_valid = false;
    cuda_leaf_best_split_info[smaller_leaf_index].gain = kMinScore;
    cuda_leaf_best_split_info[smaller_leaf_index].inner_feature_index = -1;
  }
  if (!is_larger_leaf_valid && larger_leaf_index >= 0) {
    cuda_leaf_best_split_info[larger_leaf_index].is_valid = false;
    cuda_leaf_best_split_info[larger_leaf_index].gain = kMinScore;
    cuda_leaf_best_split_info[larger_leaf_index].inner_feature_index = -1;
  }
}

void CUDABestSplitFinder::LaunchSyncBestSplitForLeafKernel(
  const int host_smaller_leaf_index,
  const int host_larger_leaf_index,
  const bool is_smaller_leaf_valid,
  const bool is_larger_leaf_valid) {
  if (!is_smaller_leaf_valid || !is_larger_leaf_valid) {
    SetInvalidLeafSplitInfoKernel<<<1, 1, 0, exec_stream_>>>(
      cuda_leaf_best_split_info_.RawData(),
      is_smaller_leaf_valid, is_larger_leaf_valid,
      host_smaller_leaf_index, host_larger_leaf_index);
  }
  if (!is_smaller_leaf_valid && !is_larger_leaf_valid) {
    return;
  }
  int num_tasks = num_tasks_;
  int num_tasks_aligned = 1;
  num_tasks -= 1;
  while (num_tasks > 0) {
    num_tasks_aligned <<= 1;
    num_tasks >>= 1;
  }
  const int num_blocks_per_leaf = (num_tasks_ + NUM_TASKS_PER_SYNC_BLOCK - 1) / NUM_TASKS_PER_SYNC_BLOCK;
  if (host_larger_leaf_index >= 0 && is_smaller_leaf_valid && is_larger_leaf_valid) {
    // Reduce the two child leaves concurrently on separate streams. The smaller leaf
    // is reduced on stream 0 and the larger on stream 1; each reads only the region of
    // cuda_best_split_info_ that FindBestSplitsForLeafKernel wrote on that same stream,
    // so per-stream ordering guarantees correctness with no device sync between them.
    // This drops the full SynchronizeCUDADevice that previously separated the two
    // launches (a host<->GPU round trip per split that also serialized the two leaves
    // onto a single SM at a time). SyncBestSplitForLeafKernel was ~19% of training GPU
    // time. Output is bit-identical to the synced version (verified vs the deterministic
    // quantized path). NOTE: a single merged launch over 2*num_blocks_per_leaf blocks on
    // the default stream is NOT equivalent here -- it races with the stream-0/1 writes of
    // FindBestSplits and yields non-deterministic trees; keep the two leaves stream-local.
    SyncBestSplitForLeafKernel<<<num_blocks_per_leaf, NUM_TASKS_PER_SYNC_BLOCK, 0, cuda_streams_[0]>>>(
      host_smaller_leaf_index,
      host_larger_leaf_index,
      cuda_leaf_best_split_info_.RawData(),
      cuda_split_find_tasks_.RawData(),
      cuda_best_split_info_.RawData(),
      num_tasks_,
      num_tasks_aligned,
      num_blocks_per_leaf,
      false,
      num_leaves_);
    if (num_blocks_per_leaf > 1) {
      SyncBestSplitForLeafKernelAllBlocks<<<1, 1, 0, cuda_streams_[0]>>>(
        host_smaller_leaf_index, host_larger_leaf_index,
        num_blocks_per_leaf, num_leaves_, cuda_leaf_best_split_info_.RawData(), false);
    }
    SyncBestSplitForLeafKernel<<<num_blocks_per_leaf, NUM_TASKS_PER_SYNC_BLOCK, 0, cuda_streams_[1]>>>(
      host_smaller_leaf_index,
      host_larger_leaf_index,
      cuda_leaf_best_split_info_.RawData(),
      cuda_split_find_tasks_.RawData(),
      cuda_best_split_info_.RawData(),
      num_tasks_,
      num_tasks_aligned,
      num_blocks_per_leaf,
      true,
      num_leaves_);
    if (num_blocks_per_leaf > 1) {
      SyncBestSplitForLeafKernelAllBlocks<<<1, 1, 0, cuda_streams_[1]>>>(
        host_smaller_leaf_index, host_larger_leaf_index,
        num_blocks_per_leaf, num_leaves_, cuda_leaf_best_split_info_.RawData(), true);
    }
  } else {
    const bool larger_only = (!is_smaller_leaf_valid && is_larger_leaf_valid);
    SyncBestSplitForLeafKernel<<<num_blocks_per_leaf, NUM_TASKS_PER_SYNC_BLOCK, 0, exec_stream_>>>(
      host_smaller_leaf_index,
      host_larger_leaf_index,
      cuda_leaf_best_split_info_.RawData(),
      cuda_split_find_tasks_.RawData(),
      cuda_best_split_info_.RawData(),
      num_tasks_,
      num_tasks_aligned,
      num_blocks_per_leaf,
      larger_only,
      num_leaves_);
    if (num_blocks_per_leaf > 1) {
      SyncBestSplitForLeafKernelAllBlocks<<<1, 1, 0, exec_stream_>>>(
        host_smaller_leaf_index,
        host_larger_leaf_index,
        num_blocks_per_leaf,
        num_leaves_,
        cuda_leaf_best_split_info_.RawData(),
        larger_only);
    }
  }
}

__global__ void InvalidateLeafCandidatesKernel(
  const int* leaves, const int num, CUDASplitInfo* cuda_leaf_best_split_info) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < num) {
    cuda_leaf_best_split_info[leaves[i]].is_valid = false;
    cuda_leaf_best_split_info[leaves[i]].gain = kMinScore;
    cuda_leaf_best_split_info[leaves[i]].inner_feature_index = -1;
  }
}

void CUDABestSplitFinder::InvalidateLeafCandidates(const std::vector<int>& leaves) {
  if (leaves.empty()) {
    return;
  }
  if (cuda_invalidate_leaves_.Size() < leaves.size()) {
    cuda_invalidate_leaves_.Resize(leaves.size());
  }
  // cuda_plan key invalidate_async: no host wait (see the key); the upload and the kernel stay on exec_stream_ (or default stream)
  const bool async = exec_stream_ != nullptr || (FalcataPlan::Get().invalidate_async && AsyncTreeStart());
  if (async) {
    // the caller's list is local to it, and a pageable source is promised to be staged on return only by the
    // synchronous cudaMemcpy: the copy reads a member instead, next rewritten at the next tree's final level, after
    // Train()'s tree-end sync
    invalidate_leaves_host_.assign(leaves.begin(), leaves.end());
    CopyFromHostToCUDADeviceAsync<int>(cuda_invalidate_leaves_.RawData(), invalidate_leaves_host_.data(),
                                       invalidate_leaves_host_.size(), exec_stream_, __FILE__, __LINE__);
  } else {
    CopyFromHostToCUDADevice<int>(cuda_invalidate_leaves_.RawData(), leaves.data(),
                                  leaves.size(), __FILE__, __LINE__);
  }
  const int num = static_cast<int>(leaves.size());
  InvalidateLeafCandidatesKernel<<<(num + 255) / 256, 256, 0, exec_stream_>>>(
    cuda_invalidate_leaves_.RawDataReadOnly(), num, cuda_leaf_best_split_info_.RawData());
  if (async) {
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  } else {
    SynchronizeCUDADevice(__FILE__, __LINE__);
  }
}

// Gain ties break to the LOWER leaf index: CPU's ArgMax over
// best_split_per_leaf_ keeps the first (lowest-index) leaf on a strict-'>'
// scan, and (gain desc, leaf asc) is a total order, so the shuffle reduction
// is pairing-independent. Without the index tie-break, "keep own on tie"
// crowns whichever tied leaf happens to travel up the reduction lanes --
// observed as the #308-class cross-leaf plateau divergence.
__device__ __forceinline__ bool OtherLeafIsBetter(
    double other_gain, double gain, int other_leaf_index, int leaf_index) {
  if (leaf_index == -1) {
    return other_leaf_index != -1;
  }
  if (other_leaf_index == -1) {
    return false;
  }
  return other_gain > gain || (other_gain == gain && other_leaf_index < leaf_index);
}

static __device__ void ReduceBestGainForLeavesWarp(double gain, int leaf_index, double* out_gain, int* out_leaf_index) {
  const uint32_t mask = 0xffffffff;
  const uint32_t warpLane = threadIdx.x % warpSize;
  for (uint32_t offset = warpSize / 2; offset > 0; offset >>= 1) {
    const int other_leaf_index = __shfl_down_sync(mask, leaf_index, offset);
    const double other_gain = __shfl_down_sync(mask, gain, offset);
    if (OtherLeafIsBetter(other_gain, gain, other_leaf_index, leaf_index)) {
      gain = other_gain;
      leaf_index = other_leaf_index;
    }
  }
  if (warpLane == 0) {
    *out_gain = gain;
    *out_leaf_index = leaf_index;
  }
}

static __device__ int ReduceBestGainForLeavesBlock(double gain, int leaf_index) {
  const uint32_t mask = 0xffffffff;
  for (uint32_t offset = warpSize / 2; offset > 0; offset >>= 1) {
    const int other_leaf_index = __shfl_down_sync(mask, leaf_index, offset);
    const double other_gain = __shfl_down_sync(mask, gain, offset);
    if (OtherLeafIsBetter(other_gain, gain, other_leaf_index, leaf_index)) {
      gain = other_gain;
      leaf_index = other_leaf_index;
    }
  }
  return leaf_index;
}

static __device__ int ReduceBestGainForLeaves(double gain, int leaf_index, double* shared_gain_buffer, int* shared_leaf_index_buffer) {
  const uint32_t warpID = threadIdx.x / warpSize;
  const uint32_t warpLane = threadIdx.x % warpSize;
  const uint32_t num_warp = blockDim.x / warpSize;
  ReduceBestGainForLeavesWarp(gain, leaf_index, shared_gain_buffer + warpID, shared_leaf_index_buffer + warpID);
  __syncthreads();
  if (warpID == 0) {
    gain = warpLane < num_warp ? shared_gain_buffer[warpLane] : kMinScore;
    leaf_index = warpLane < num_warp ? shared_leaf_index_buffer[warpLane] : -1;
    leaf_index = ReduceBestGainForLeavesBlock(gain, leaf_index);
  }
  return leaf_index;
}

__global__ void FindBestFromAllSplitsKernel(const int cur_num_leaves,
  CUDASplitInfo* cuda_leaf_best_split_info,
  int* cuda_best_split_info_buffer) {
  __shared__ double gain_shared_buffer[WARPSIZE];
  __shared__ int leaf_index_shared_buffer[WARPSIZE];
  double thread_best_gain = kMinScore;
  int thread_best_leaf_index = -1;
  const int threadIdx_x = static_cast<int>(threadIdx.x);
  for (int leaf_index = threadIdx_x; leaf_index < cur_num_leaves; leaf_index += static_cast<int>(blockDim.x)) {
    const double leaf_best_gain = cuda_leaf_best_split_info[leaf_index].gain;
    // leaf_best_gain > 0.0 mirrors the CPU stop condition (serial_tree_learner.cpp:
    // "if (best_leaf_SplitInfo.gain <= 0.0) break"). Without CEGB this is a no-op
    // (valid splits always have positive gain); with CEGB the cost penalty can push
    // gains negative and such splits must not be taken.
    if (cuda_leaf_best_split_info[leaf_index].is_valid && leaf_best_gain > 0.0 && leaf_best_gain > thread_best_gain) {
      thread_best_gain = leaf_best_gain;
      thread_best_leaf_index = leaf_index;
    }
  }
  const int best_leaf_index = ReduceBestGainForLeaves(thread_best_gain, thread_best_leaf_index, gain_shared_buffer, leaf_index_shared_buffer);
  if (threadIdx_x == 0) {
    cuda_best_split_info_buffer[6] = best_leaf_index;
    if (best_leaf_index != -1) {
      cuda_leaf_best_split_info[best_leaf_index].is_valid = false;
      cuda_leaf_best_split_info[cur_num_leaves].is_valid = false;
      cuda_best_split_info_buffer[7] = cuda_leaf_best_split_info[best_leaf_index].num_cat_threshold;
    }
  }
}

__global__ void PrepareLeafBestSplitInfo(const int smaller_leaf_index, const int larger_leaf_index,
  int* cuda_best_split_info_buffer,
  const CUDASplitInfo* cuda_leaf_best_split_info) {
  const unsigned int threadIdx_x = blockIdx.x;
  if (smaller_leaf_index >= 0) {
    if (threadIdx_x == 0) {
      cuda_best_split_info_buffer[0] = cuda_leaf_best_split_info[smaller_leaf_index].inner_feature_index;
    } else if (threadIdx_x == 1) {
      cuda_best_split_info_buffer[1] = cuda_leaf_best_split_info[smaller_leaf_index].threshold;
    } else if (threadIdx_x == 2) {
      cuda_best_split_info_buffer[2] = cuda_leaf_best_split_info[smaller_leaf_index].default_left;
    }
  }
  if (larger_leaf_index >= 0) {
    if (threadIdx_x == 3) {
      cuda_best_split_info_buffer[3] = cuda_leaf_best_split_info[larger_leaf_index].inner_feature_index;
    } else if (threadIdx_x == 4) {
      cuda_best_split_info_buffer[4] = cuda_leaf_best_split_info[larger_leaf_index].threshold;
    } else if (threadIdx_x == 5) {
      cuda_best_split_info_buffer[5] = cuda_leaf_best_split_info[larger_leaf_index].default_left;
    }
  }
}

void CUDABestSplitFinder::SyncLeafBestSplitToHost(
  const int smaller_leaf_index,
  const int larger_leaf_index,
  int* smaller_leaf_best_split_feature,
  uint32_t* smaller_leaf_best_split_threshold,
  uint8_t* smaller_leaf_best_split_default_left,
  int* larger_leaf_best_split_feature,
  uint32_t* larger_leaf_best_split_threshold,
  uint8_t* larger_leaf_best_split_default_left) {
  PrepareLeafBestSplitInfo<<<6, 1, 0, cuda_streams_[0]>>>(smaller_leaf_index, larger_leaf_index,
    cuda_best_split_info_buffer_.RawData(),
    cuda_leaf_best_split_info_.RawData());
  std::vector<int> host_leaf_best_split_info_buffer(8, 0);
  SynchronizeCUDADevice(__FILE__, __LINE__);
  CopyFromCUDADeviceToHost<int>(host_leaf_best_split_info_buffer.data(), cuda_best_split_info_buffer_.RawData(), 8, __FILE__, __LINE__);
  if (smaller_leaf_index >= 0) {
    *smaller_leaf_best_split_feature = host_leaf_best_split_info_buffer[0];
    *smaller_leaf_best_split_threshold = static_cast<uint32_t>(host_leaf_best_split_info_buffer[1]);
    *smaller_leaf_best_split_default_left = static_cast<uint8_t>(host_leaf_best_split_info_buffer[2]);
  }
  if (larger_leaf_index >= 0) {
    *larger_leaf_best_split_feature = host_leaf_best_split_info_buffer[3];
    *larger_leaf_best_split_threshold = static_cast<uint32_t>(host_leaf_best_split_info_buffer[4]);
    *larger_leaf_best_split_default_left = static_cast<uint8_t>(host_leaf_best_split_info_buffer[5]);
  }
}

void CUDABestSplitFinder::EnsurePinnedLeafBestSplitCapacity(const int num_leaves) const {
  if (pinned_leaf_best_split_info_size_ >= static_cast<size_t>(num_leaves)) {
    return;
  }
  if (pinned_leaf_best_split_info_ != nullptr) {
    CUDASUCCESS_OR_FATAL(FreePinnedHost(pinned_leaf_best_split_info_));
    pinned_leaf_best_split_info_ = nullptr;
    pinned_leaf_best_split_info_device_ = nullptr;
    pinned_leaf_best_split_info_size_ = 0;
  }
  const size_t new_size = static_cast<size_t>(num_leaves_ > num_leaves ? num_leaves_ : num_leaves);
  AllocatePinnedMappedHost(reinterpret_cast<void**>(&pinned_leaf_best_split_info_),
    new_size * sizeof(CUDASplitInfo), __FILE__, __LINE__);
  pinned_leaf_best_split_info_device_ =
    static_cast<CUDASplitInfo*>(MappedHostDevicePointer(pinned_leaf_best_split_info_));
  pinned_leaf_best_split_info_size_ = new_size;
}

void CUDABestSplitFinder::ReadPrefetchedLeafBestSplits(const int num_leaves, std::vector<CUDASplitInfo>* out) const {
  out->resize(static_cast<size_t>(num_leaves));
  std::memcpy(reinterpret_cast<void*>(out->data()), pinned_leaf_best_split_info_,
    static_cast<size_t>(num_leaves) * sizeof(CUDASplitInfo));
  // the raw copy brings over device categorical-threshold pointers; scrub the
  // POINTERS so the host-side destructor never frees device memory, but KEEP
  // num_cat_threshold: the hybrid categorical apply uses the
  // count to route splits, and both ~CUDASplitInfo and operator= are
  // null-pointer-safe with a positive count
  for (CUDASplitInfo& info : *out) {
    info.cat_threshold = nullptr;
    info.cat_threshold_real = nullptr;
    info.vec_payload = nullptr;
  }
}

void CUDABestSplitFinder::PrefetchLeafBestSplitsAsync(const int num_leaves, cudaStream_t stream) const {
  EnsurePinnedLeafBestSplitCapacity(num_leaves);
  CopyFromCUDADeviceToHostAsync<CUDASplitInfo>(pinned_leaf_best_split_info_,
    cuda_leaf_best_split_info_.RawDataReadOnly(), static_cast<size_t>(num_leaves),
    stream, __FILE__, __LINE__);
}

void CUDABestSplitFinder::SyncAllLeafBestSplitsToHost(const int num_leaves, std::vector<CUDASplitInfo>* out) const {
  // synchronous D2H on exec_stream_ (or the legacy default stream).
  // Staged through a PINNED buffer: this copy runs once per level on the
  // hybrid critical path, and a pageable sync D2H pays an extra driver staging
  // round trip; the host-to-host memcpy of a few KB afterwards is negligible.
  EnsurePinnedLeafBestSplitCapacity(num_leaves);
  if (FalcataPlan::Get().readback_kernel && pinned_leaf_best_split_info_device_ != nullptr) {
    // cuda_plan key readback_kernel: a copy kernel on exec_stream_ (or default stream), then that stream's sync
    CopyFromCUDADeviceToMappedHost(pinned_leaf_best_split_info_device_, pinned_leaf_best_split_info_,
                                   cuda_leaf_best_split_info_.RawDataReadOnly(),
                                   static_cast<size_t>(num_leaves) * sizeof(CUDASplitInfo), __FILE__, __LINE__,
                                   exec_stream_);
  } else if (exec_stream_ != nullptr) {
    CopyFromCUDADeviceToHostAsync<CUDASplitInfo>(pinned_leaf_best_split_info_,
      cuda_leaf_best_split_info_.RawDataReadOnly(), static_cast<size_t>(num_leaves), exec_stream_, __FILE__, __LINE__);
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(exec_stream_));
  } else {
    CopyFromCUDADeviceToHost<CUDASplitInfo>(pinned_leaf_best_split_info_, cuda_leaf_best_split_info_.RawDataReadOnly(),
      static_cast<size_t>(num_leaves), __FILE__, __LINE__);
  }
  ReadPrefetchedLeafBestSplits(num_leaves, out);
}

void CUDABestSplitFinder::SyncLevelLeafBestSplitsToHost(const int num_leaves, const bool staging_coherent,
                                                        std::vector<CUDASplitInfo>* out) {
  const bool mirrored = leaf_mirror_written_;
  leaf_mirror_requested_ = false;
  leaf_mirror_written_ = false;
  if (!mirrored || !staging_coherent) {
    // the full copy also overwrites the entries the sync kernel mirrored, with the same bytes
    SyncAllLeafBestSplitsToHost(num_leaves, out);
    return;
  }
  // cuda_plan key readback_fused: the staging already holds every leaf's entry; synchronize exec_stream_ (or device)
  CHECK_GE(pinned_leaf_best_split_info_size_, static_cast<size_t>(num_leaves));
  if (exec_stream_ != nullptr) {
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(exec_stream_));
  } else {
    SynchronizeCUDADevice(__FILE__, __LINE__);
  }
  ReadPrefetchedLeafBestSplits(num_leaves, out);
}

void CUDABestSplitFinder::LaunchFindBestFromAllSplitsKernel(
  const int cur_num_leaves,
  const int smaller_leaf_index, const int larger_leaf_index,
  int* smaller_leaf_best_split_feature,
  uint32_t* smaller_leaf_best_split_threshold,
  uint8_t* smaller_leaf_best_split_default_left,
  int* larger_leaf_best_split_feature,
  uint32_t* larger_leaf_best_split_threshold,
  uint8_t* larger_leaf_best_split_default_left,
  int* best_leaf_index,
  int* num_cat_threshold) {
  FindBestFromAllSplitsKernel<<<1, NUM_THREADS_FIND_BEST_LEAF, 0, cuda_streams_[1]>>>(cur_num_leaves,
    cuda_leaf_best_split_info_.RawData(),
    cuda_best_split_info_buffer_.RawData());
  PrepareLeafBestSplitInfo<<<6, 1, 0, cuda_streams_[0]>>>(smaller_leaf_index, larger_leaf_index,
    cuda_best_split_info_buffer_.RawData(),
    cuda_leaf_best_split_info_.RawData());
  std::vector<int> host_leaf_best_split_info_buffer(8, 0);
  if (exec_stream_ != nullptr) {
    CopyFromCUDADeviceToHostAsync<int>(host_leaf_best_split_info_buffer.data(),
                                       cuda_best_split_info_buffer_.RawData(), 8,
                                       exec_stream_, __FILE__, __LINE__);
    SynchronizeCUDAStream(exec_stream_, __FILE__, __LINE__);
  } else {
    // the synchronous copy runs on the legacy default stream, which waits for both kernels above on the blocking
    // cuda_streams_
    CopyFromCUDADeviceToHost<int>(host_leaf_best_split_info_buffer.data(),
                                  cuda_best_split_info_buffer_.RawData(), 8, __FILE__, __LINE__);
  }
  if (smaller_leaf_index >= 0) {
    *smaller_leaf_best_split_feature = host_leaf_best_split_info_buffer[0];
    *smaller_leaf_best_split_threshold = static_cast<uint32_t>(host_leaf_best_split_info_buffer[1]);
    *smaller_leaf_best_split_default_left = static_cast<uint8_t>(host_leaf_best_split_info_buffer[2]);
  }
  if (larger_leaf_index >= 0) {
    *larger_leaf_best_split_feature = host_leaf_best_split_info_buffer[3];
    *larger_leaf_best_split_threshold = static_cast<uint32_t>(host_leaf_best_split_info_buffer[4]);
    *larger_leaf_best_split_default_left = static_cast<uint8_t>(host_leaf_best_split_info_buffer[5]);
  }
  *best_leaf_index = host_leaf_best_split_info_buffer[6];
  *num_cat_threshold = host_leaf_best_split_info_buffer[7];
}

__global__ void AllocateCatVectorsKernel(
  CUDASplitInfo* cuda_split_infos, size_t len,
  const int max_num_categories_in_split,
  const bool has_categorical_feature,
  uint32_t* cat_threshold_vec,
  int* cat_threshold_real_vec) {
  const size_t i = threadIdx.x + blockIdx.x * blockDim.x;
  if (i < len) {
    if (has_categorical_feature) {
      cuda_split_infos[i].cat_threshold = cat_threshold_vec != nullptr
          ? (cat_threshold_vec + i * max_num_categories_in_split)
          : nullptr;
      cuda_split_infos[i].cat_threshold_real = cat_threshold_real_vec != nullptr
          ? (cat_threshold_real_vec + i * max_num_categories_in_split)
          : nullptr;
      cuda_split_infos[i].num_cat_threshold = 0;
    } else {
      cuda_split_infos[i].cat_threshold = nullptr;
      cuda_split_infos[i].cat_threshold_real = nullptr;
      cuda_split_infos[i].num_cat_threshold = 0;
    }
    // the vector-leaf payload fields must never be garbage: the sync kernels'
    // wholesale struct copies read them in every mode. Vector mode reassigns
    // real slab pointers afterwards (AssignVecPayloadKernel).
    cuda_split_infos[i].vec_payload = nullptr;
    cuda_split_infos[i].num_vec_targets = 0;
  }
}

void CUDABestSplitFinder::LaunchAllocateCatVectorsKernel(
  CUDASplitInfo* cuda_split_infos, uint32_t* cat_threshold_vec, int* cat_threshold_real_vec, size_t len) {
  // A dataset whose features are all constant has no split-find tasks, so len
  // is 0 and the grid would be too. CUDA rejects a 0-block launch outright,
  // and the resulting error is sticky: it surfaces at whatever unrelated call
  // reads it next, which makes it look like that caller's bug.
  if (len == 0) {
    return;
  }
  const int num_blocks = (static_cast<int>(len) + NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER - 1) / NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER;
  AllocateCatVectorsKernel<<<num_blocks, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, exec_stream_>>>(
    cuda_split_infos, len, max_num_categories_in_split_, has_categorical_feature_, cat_threshold_vec, cat_threshold_real_vec);
}

void CUDABestSplitFinder::LaunchAllocateForcedCatVectorsKernel(
  CUDASplitInfo* cuda_split_infos, uint32_t* cat_threshold_vec, int* cat_threshold_real_vec, size_t len) {
  if (len == 0) {
    return;
  }
  const int num_blocks = (static_cast<int>(len) + NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER - 1) / NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER;
  AllocateCatVectorsKernel<<<num_blocks, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, exec_stream_>>>(
    cuda_split_infos, len, /*max_num_categories_in_split=*/1, has_categorical_feature_, cat_threshold_vec, cat_threshold_real_vec);
}

__global__ void InitCUDARandomKernel(
  const int seed,
  const int num_tasks,
  CUDARandom* cuda_randoms) {
  const int task_index = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x);
  if (task_index < num_tasks) {
    cuda_randoms[task_index].SetSeed(seed + task_index);
  }
}

void CUDABestSplitFinder::LaunchInitCUDARandomKernel() {
  // no split-find tasks means no per-task RNG state; see
  // LaunchAllocateCatVectorsKernel for why a 0-block launch must not happen
  if (cuda_randoms_.Size() == 0) {
    return;
  }
  const int num_blocks = (static_cast<int>(cuda_randoms_.Size()) +
    NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER - 1) / NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER;
  InitCUDARandomKernel<<<num_blocks, NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER, 0, exec_stream_>>>(extra_seed_,
    static_cast<int>(cuda_randoms_.Size()), cuda_randoms_.RawData());
}

}  // namespace Falcata

#endif  // USE_CUDA
