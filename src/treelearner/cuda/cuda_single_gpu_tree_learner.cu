/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 * Modifications Copyright(C) 2023 Advanced Micro Devices, Inc. All rights reserved.
 */

#ifdef USE_CUDA

#include "cuda_single_gpu_tree_learner.hpp"

#include <Falcata/cuda/cuda_algorithms.hpp>
#include <Falcata/falcata_plan.h>
#include <Falcata/utils/label_mask.h>

#include <algorithm>
#include <vector>

namespace Falcata {

// Vector-leaf plane fan-out: refresh the per-plane leaf-splits structs of both
// children from the primary structs the partition split just wrote. Plane t
// copies the primary struct of its role, then overrides the per-target
// gradient sum and mirror output from the split's vector payload and offsets
// the histogram pointer to plane t. The role's side (left vs right child) is
// identified by comparing the primary struct's leaf index against the split
// leaf (== the left child's index).
// Quantized training additionally re-packs the plane's exact integer parent
// total: the target-t gradient half comes from the payload, the hessian half
// from the role's primary struct (the hessian stream every target shares).
__device__ __forceinline__ int64_t VectorPlanePackedSum(
  const double* payload, const int num_targets, const int t, const bool is_left,
  const int64_t primary_packed) {
  const int32_t grad_int = static_cast<int32_t>(
    payload[(is_left ? kVecLeftGradInt : kVecRightGradInt) * num_targets + t]);
  return (static_cast<int64_t>(grad_int) << 32) |
         (primary_packed & 0x00000000ffffffffLL);
}

__global__ void VectorPlaneFanOutKernel(
  const CUDALeafSplitsStruct* smaller_struct,
  const CUDALeafSplitsStruct* larger_struct,
  CUDALeafSplitsStruct* planes,
  const int num_targets,
  const size_t plane_stride_entries,
  const CUDASplitInfo* split_info,
  const int left_leaf_index,
  const bool use_quantized_grad) {
  const int i = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x);
  if (i < 2 * num_targets) {
    const int role = i / num_targets;
    const int t = i % num_targets;
    const CUDALeafSplitsStruct* src = role == 0 ? smaller_struct : larger_struct;
    CUDALeafSplitsStruct s = *src;
    const bool is_left = (s.leaf_index == left_leaf_index);
    const double* payload = split_info->vec_payload;
    s.sum_of_gradients = payload[(is_left ? kVecLeftSumGradients : kVecRightSumGradients) * num_targets + t];
    s.leaf_value = payload[(is_left ? kVecLeftValue : kVecRightValue) * num_targets + t];
    if (use_quantized_grad) {
      s.sum_of_gradients_hessians = VectorPlanePackedSum(
        payload, num_targets, t, is_left, src->sum_of_gradients_hessians);
    }
    // the vector finder recomputes the parent gain from the plane sums, so the
    // scalar (target-0) gain field would be stale for t > 0; zero it
    s.gain = 0.0;
    s.hist_in_leaf = src->hist_in_leaf + static_cast<size_t>(t) * plane_stride_entries;
    planes[i] = s;
  }
}

void CUDASingleGPUTreeLearner::LaunchVectorPlaneFanOutKernel(
    const CUDASplitInfo* best_split_info, const int left_leaf_index) {
  const int num_slots = 2 * vec_num_targets_;
  VectorPlaneFanOutKernel<<<1, ((num_slots + 31) / 32) * 32>>>(
    cuda_smaller_leaf_splits_->GetCUDAStruct(),
    cuda_larger_leaf_splits_->GetCUDAStruct(),
    vec_plane_structs_.RawData(),
    vec_num_targets_,
    static_cast<size_t>(2) * num_total_bin_,
    best_split_info,
    left_leaf_index,
    config_->use_quantized_grad);
}

// Monotone constraints: the children's output bounds, per target, from the constrained outputs in the split's payload.
// The left child keeps the split leaf's index. As in the split search, a target without labels in one child does not
// tighten the other one's bounds.
struct VectorPlaneHessians {
  int8_t plane[16];  // per scored target: the plane with its own Hessian, or -1
};

__global__ void VectorSplitLeafBoundsKernel(
  const CUDASplitInfo* split_info, const int left_leaf, const int right_leaf, const int monotone_type,
  const int num_targets, const int num_scored, const VectorPlaneHessians own, VectorLeafBounds* leaf_bounds) {
  const int t = static_cast<int>(threadIdx.x);
  if (t >= num_scored) {
    return;
  }
  const double* payload = split_info->vec_payload;
  VectorLeafBounds* left = leaf_bounds + static_cast<size_t>(left_leaf) * num_targets + t;
  VectorLeafBounds* right = leaf_bounds + static_cast<size_t>(right_leaf) * num_targets + t;
  int type = monotone_type;
  if (own.plane[t] >= 0) {
    const double floor = VectorLeafReg::UnlabelledHessian(split_info->left_sum_hessians + split_info->right_sum_hessians);
    const bool left_unlabelled = payload[kVecLeftSumGradients * num_targets + own.plane[t]] <= floor;
    const bool right_unlabelled = payload[kVecRightSumGradients * num_targets + own.plane[t]] <= floor;
    type = left_unlabelled != right_unlabelled ? 0 : type;
  }
  left->Split(type, payload[kVecLeftValue * num_targets + t], payload[kVecRightValue * num_targets + t],
              left, right);
}

void CUDASingleGPUTreeLearner::LaunchVectorSplitLeafBoundsKernel(
    const CUDASplitInfo* split_info, const int left_leaf, const int right_leaf, const int monotone_type) {
  VectorPlaneHessians own;
  CHECK_LE(vec_plane_hessian_.size(), sizeof(own.plane));
  std::copy(vec_plane_hessian_.begin(), vec_plane_hessian_.end(), own.plane);
  VectorSplitLeafBoundsKernel<<<1, ((vec_num_targets_ + 31) / 32) * 32>>>(
    split_info, left_leaf, right_leaf, monotone_type, vec_num_targets_, vec_sketch_targets_, own,
    cuda_vec_leaf_bounds_.RawData());
}

// Level-batched plane fan-out: the hybrid prefix's counterpart of
// VectorPlaneFanOutKernel. Thread i covers plane t of primary slot
// s = 2 * pair + role (role 0 = smaller, 1 = larger) and writes plane slab
// entry s * T + t, the layout the batched vector find kernel reads.
__global__ void VectorLevelPlaneFanOutKernel(
  const CUDALeafSplitsStruct* slots,
  const CUDASplitInfo* const* split_infos,
  const int* left_leaf_indices,
  CUDALeafSplitsStruct* plane_slab,
  const int num_targets,
  const size_t plane_stride_entries,
  const int num_pairs,
  const bool use_quantized_grad) {
  const int i = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x);
  if (i >= num_pairs * 2 * num_targets) {
    return;
  }
  const int slot = i / num_targets;
  const int t = i - slot * num_targets;
  const int pair = slot >> 1;
  const CUDALeafSplitsStruct* src = slots + slot;
  CUDALeafSplitsStruct s = *src;
  const bool is_left = (s.leaf_index == left_leaf_indices[pair]);
  const double* payload = split_infos[pair]->vec_payload;
  s.sum_of_gradients = payload[(is_left ? kVecLeftSumGradients : kVecRightSumGradients) * num_targets + t];
  s.leaf_value = payload[(is_left ? kVecLeftValue : kVecRightValue) * num_targets + t];
  if (use_quantized_grad) {
    s.sum_of_gradients_hessians = VectorPlanePackedSum(
      payload, num_targets, t, is_left, src->sum_of_gradients_hessians);
  }
  // the vector finder recomputes the parent gain from the plane sums, so the
  // scalar (target-0) gain field would be stale for t > 0; zero it
  s.gain = 0.0;
  s.hist_in_leaf = src->hist_in_leaf + static_cast<size_t>(t) * plane_stride_entries;
  plane_slab[i] = s;
}

void CUDASingleGPUTreeLearner::LaunchVectorLevelPlaneFanOutKernel(const int num_pairs) {
  const int num_slots = num_pairs * 2 * vec_num_targets_;
  const int num_threads_per_block = 128;
  const int num_blocks = (num_slots + num_threads_per_block - 1) / num_threads_per_block;
  VectorLevelPlaneFanOutKernel<<<num_blocks, num_threads_per_block, 0, cuda_histogram_constructor_->hist_stream()>>>(
    hybrid_pair_slots_.RawDataReadOnly(),
    cuda_vec_fanout_infos_.RawDataReadOnly(),
    cuda_vec_fanout_left_leaves_.RawDataReadOnly(),
    vec_level_plane_slots_.RawData(),
    vec_num_targets_,
    static_cast<size_t>(2) * num_total_bin_,
    num_pairs,
    config_->use_quantized_grad);
}

template <bool USE_INDICES>
__global__ void VectorInitRootGradPartialKernel(
    const score_t* __restrict__ gradients,
    const data_size_t* __restrict__ indices,
    const data_size_t root_num_data,
    const data_size_t num_data,
    const int num_blocks_x,
    double* __restrict__ partial_sums) {
  __shared__ double shared_buf[WARPSIZE];
  const int plane_offset = static_cast<int>(blockIdx.y);  // 0 -> plane 1, ..., T-2 -> plane T-1
  const int plane = plane_offset + 1;
  const score_t* g_ptr = gradients + static_cast<size_t>(plane) * static_cast<size_t>(num_data);
  const data_size_t idx = static_cast<data_size_t>(threadIdx.x + blockIdx.x * blockDim.x);
  double val = 0.0;
  if (idx < root_num_data) {
    const data_size_t row = USE_INDICES ? indices[idx] : idx;
    val = static_cast<double>(g_ptr[row]);
  }
  const double block_sum = ShuffleReduceSum<double>(val, shared_buf, blockDim.x);
  if (threadIdx.x == 0) {
    partial_sums[static_cast<size_t>(plane_offset) * static_cast<size_t>(num_blocks_x) + blockIdx.x] = block_sum;
  }
}

__global__ void VectorInitRootFinalizeKernel(
    const CUDALeafSplitsStruct* __restrict__ primary_smaller,
    const CUDALeafSplitsStruct* __restrict__ primary_larger,
    const double* __restrict__ partial_sums,
    const int num_blocks_x,
    const int num_targets,
    const int sketch_targets,
    const float* __restrict__ plane_scales,
    const double lambda_l1,
    const double lambda_l2,
    const double max_delta_step,
    const double path_smooth,
    const size_t plane_hist_stride,
    CUDALeafSplitsStruct* __restrict__ planes,
    double* __restrict__ out_grad_sums) {
  __shared__ double shared_buf[WARPSIZE];
  const int t = static_cast<int>(blockIdx.x);
  if (t == 0) {
    if (threadIdx.x == 0) {
      planes[0] = *primary_smaller;
      planes[num_targets] = *primary_larger;
    }
    return;
  }
  const double* row_partials = partial_sums + static_cast<size_t>(t - 1) * static_cast<size_t>(num_blocks_x);
  double local_sum = 0.0;
  for (int b = static_cast<int>(threadIdx.x); b < num_blocks_x; b += static_cast<int>(blockDim.x)) {
    local_sum += row_partials[b];
  }
  const double sum_of_gradients = ShuffleReduceSum<double>(local_sum, shared_buf, blockDim.x);
  if (threadIdx.x == 0) {
    CUDALeafSplitsStruct s = *primary_smaller;
    const double sum_of_hessians = s.sum_of_hessians;
    s.sum_of_gradients = sum_of_gradients;
    VectorLeafReg reg{0.0, 0.0, 0.0};
    if (t < sketch_targets) {
      const double scale = (plane_scales != nullptr) ? static_cast<double>(plane_scales[t]) : 1.0;
      reg = VectorLeafReg{lambda_l1, max_delta_step, path_smooth}.ForPlane(scale);
    }
    if (reg.lambda_l1 > 0.0) {
      s.gain = CUDALeafSplits::GetLeafGain<true, false>(
          sum_of_gradients, sum_of_hessians, reg.lambda_l1, lambda_l2, 0.0, reg.max_delta_step, 0, 0.0);
      s.leaf_value = CUDALeafSplits::CalculateSplittedLeafOutput<true, false>(
          sum_of_gradients, sum_of_hessians, reg.lambda_l1, lambda_l2, 0.0, reg.max_delta_step, 0, 0.0);
    } else {
      s.gain = CUDALeafSplits::GetLeafGain<false, false>(
          sum_of_gradients, sum_of_hessians, 0.0, lambda_l2, 0.0, reg.max_delta_step, 0, 0.0);
      s.leaf_value = CUDALeafSplits::CalculateSplittedLeafOutput<false, false>(
          sum_of_gradients, sum_of_hessians, 0.0, lambda_l2, 0.0, reg.max_delta_step, 0, 0.0);
    }
    s.hist_in_leaf = primary_smaller->hist_in_leaf + static_cast<size_t>(t) * plane_hist_stride;
    planes[t] = s;
    planes[num_targets + t] = *primary_larger;
    if (out_grad_sums != nullptr) {
      out_grad_sums[t - 1] = sum_of_gradients;
    }
  }
}

void CUDASingleGPUTreeLearner::LaunchVectorInitRootPlanesKernel(
    const data_size_t* leaf_splits_init_indices,
    const data_size_t root_num_data,
    const bool copy_sums_to_host) {
  const int num_targets = vec_num_targets_;
  CHECK_GT(num_targets, 1);
  constexpr int kBlockSize = 1024;
  const int num_blocks_x = (root_num_data > 0) ? ((root_num_data + kBlockSize - 1) / kBlockSize) : 0;
  const size_t total_partials = static_cast<size_t>(num_targets - 1) * static_cast<size_t>(std::max(1, num_blocks_x));
  if (cuda_vec_root_partials_.Size() < total_partials) {
    cuda_vec_root_partials_.ResizeDiscard(total_partials);
  }
  if (copy_sums_to_host && cuda_vec_root_sums_.Size() < static_cast<size_t>(num_targets - 1)) {
    cuda_vec_root_sums_.ResizeDiscard(static_cast<size_t>(num_targets - 1));
  }
  if (num_blocks_x > 0) {
    const dim3 grid(static_cast<unsigned int>(num_blocks_x), static_cast<unsigned int>(num_targets - 1));
    if (leaf_splits_init_indices != nullptr) {
      VectorInitRootGradPartialKernel<true><<<grid, kBlockSize>>>(
          gradients_, leaf_splits_init_indices, root_num_data, num_data_, num_blocks_x,
          cuda_vec_root_partials_.RawData());
    } else {
      VectorInitRootGradPartialKernel<false><<<grid, kBlockSize>>>(
          gradients_, nullptr, root_num_data, num_data_, num_blocks_x,
          cuda_vec_root_partials_.RawData());
    }
  }
  const float* plane_scales = vec_target_weights_.empty() ? nullptr : cuda_vec_plane_scales_.RawDataReadOnly();
  VectorInitRootFinalizeKernel<<<num_targets, 256>>>(
      cuda_smaller_leaf_splits_->GetCUDAStruct(),
      cuda_larger_leaf_splits_->GetCUDAStruct(),
      cuda_vec_root_partials_.RawDataReadOnly(),
      num_blocks_x,
      num_targets,
      vec_sketch_targets_,
      plane_scales,
      config_->lambda_l1,
      config_->lambda_l2,
      VectorSearchMaxDeltaStep(config_),
      config_->path_smooth,
      static_cast<size_t>(2) * static_cast<size_t>(num_total_bin_),
      vec_plane_structs_.RawData(),
      copy_sums_to_host ? cuda_vec_root_sums_.RawData() : nullptr);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  if (copy_sums_to_host) {
    CopyFromCUDADeviceToHost<double>(
        vec_root_sum_gradients_.data() + 1,
        cuda_vec_root_sums_.RawDataReadOnly(),
        static_cast<size_t>(num_targets - 1), __FILE__, __LINE__);
    for (int t = 1; t < num_targets; ++t) {
      vec_root_sum_hessians_[t] = vec_root_sum_hessians_[0];
    }
  }
}

__global__ void ReduceLeafStatKernel_SharedMemory(
  const score_t* gradients,
  const score_t* hessians,
  const int num_leaves,
  const data_size_t num_data,
  const int* data_index_to_leaf_index,
  double* leaf_grad_stat_buffer,
  double* leaf_hess_stat_buffer,
  data_size_t* leaf_count_stat_buffer) {
  extern __shared__ double shared_mem[];
  double* shared_grad_sum = shared_mem;
  double* shared_hess_sum = shared_mem + num_leaves;
  data_size_t* shared_cnt_sum = reinterpret_cast<data_size_t*>(shared_hess_sum + num_leaves);
  const data_size_t data_index = static_cast<data_size_t>(threadIdx.x + blockIdx.x * blockDim.x);
  for (int leaf_index = static_cast<int>(threadIdx.x); leaf_index < num_leaves; leaf_index += static_cast<int>(blockDim.x)) {
    shared_grad_sum[leaf_index] = 0.0;
    shared_hess_sum[leaf_index] = 0.0;
    shared_cnt_sum[leaf_index] = 0;
  }
  __syncthreads();
  if (data_index < num_data) {
    const int leaf_index = data_index_to_leaf_index[data_index];
    if (leaf_index >= 0 && leaf_index < num_leaves) {
      atomicAdd_block(shared_grad_sum + leaf_index, gradients[data_index]);
      atomicAdd_block(shared_hess_sum + leaf_index, hessians[data_index]);
      atomicAdd_block(shared_cnt_sum + leaf_index, static_cast<data_size_t>(1));
    }
  }
  __syncthreads();
  for (int leaf_index = static_cast<int>(threadIdx.x); leaf_index < num_leaves; leaf_index += static_cast<int>(blockDim.x)) {
    atomicAdd(leaf_grad_stat_buffer + leaf_index, shared_grad_sum[leaf_index]);
    atomicAdd(leaf_hess_stat_buffer + leaf_index, shared_hess_sum[leaf_index]);
    atomicAdd(leaf_count_stat_buffer + leaf_index, shared_cnt_sum[leaf_index]);
  }
}

__global__ void ReduceLeafStatKernel_GlobalMemory(
  const score_t* gradients,
  const score_t* hessians,
  const int num_leaves,
  const data_size_t num_data,
  const int* data_index_to_leaf_index,
  double* leaf_grad_stat_buffer,
  double* leaf_hess_stat_buffer,
  data_size_t* leaf_count_stat_buffer) {
  const size_t offset = static_cast<size_t>(num_leaves) * (blockIdx.x + 1);
  double* grad_sum = leaf_grad_stat_buffer + offset;
  double* hess_sum = leaf_hess_stat_buffer + offset;
  const data_size_t data_index = static_cast<data_size_t>(threadIdx.x + blockIdx.x * blockDim.x);
  for (int leaf_index = static_cast<int>(threadIdx.x); leaf_index < num_leaves; leaf_index += static_cast<int>(blockDim.x)) {
    grad_sum[leaf_index] = 0.0;
    hess_sum[leaf_index] = 0.0;
  }
  __syncthreads();
  if (data_index < num_data) {
    const int leaf_index = data_index_to_leaf_index[data_index];
    if (leaf_index >= 0 && leaf_index < num_leaves) {
      atomicAdd_block(grad_sum + leaf_index, gradients[data_index]);
      atomicAdd_block(hess_sum + leaf_index, hessians[data_index]);
      atomicAdd(leaf_count_stat_buffer + leaf_index, static_cast<data_size_t>(1));
    }
  }
  __syncthreads();
  for (int leaf_index = static_cast<int>(threadIdx.x); leaf_index < num_leaves; leaf_index += static_cast<int>(blockDim.x)) {
    atomicAdd(leaf_grad_stat_buffer + leaf_index, grad_sum[leaf_index]);
    atomicAdd(leaf_hess_stat_buffer + leaf_index, hess_sum[leaf_index]);
  }
}

template <bool USE_L1, bool USE_SMOOTHING>
__global__ void CalcRefitLeafOutputKernel(
  const int num_leaves,
  const double* leaf_grad_stat_buffer,
  const double* leaf_hess_stat_buffer,
  const data_size_t* num_data_in_leaf,
  const int* leaf_parent,
  const int* left_child,
  const int* right_child,
  const double lambda_l1,
  const double lambda_l2,
  const double path_smooth,
  const double max_delta_step,
  const double shrinkage_rate,
  const double refit_decay_rate,
  double* leaf_value) {
  const int leaf_index = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x);
  if (leaf_index < num_leaves) {
    const double sum_gradients = leaf_grad_stat_buffer[leaf_index];
    const double sum_hessians = leaf_hess_stat_buffer[leaf_index];
    const data_size_t num_data = num_data_in_leaf[leaf_index];
    const double old_leaf_value = leaf_value[leaf_index];
    double new_leaf_value = 0.0f;
    if (!USE_SMOOTHING) {
      new_leaf_value = CUDALeafSplits::CalculateSplittedLeafOutput<false, false>(sum_gradients, sum_hessians, lambda_l1, lambda_l2, 0.0, max_delta_step, 0, 0.0);
    } else {
      const int parent = leaf_parent[leaf_index];
      if (parent >= 0) {
        const int sibliing = left_child[parent] == leaf_index ? right_child[parent] : left_child[parent];
        const double sum_gradients_of_parent = sum_gradients + leaf_grad_stat_buffer[sibliing];
        const double sum_hessians_of_parent = sum_hessians + leaf_hess_stat_buffer[sibliing];
        const data_size_t num_data_in_parent = num_data + num_data_in_leaf[sibliing];
        const double parent_output =
          CUDALeafSplits::CalculateSplittedLeafOutput<false, true>(
            sum_gradients_of_parent, sum_hessians_of_parent, lambda_l1, lambda_l2, 0.0, max_delta_step, 0, 0.0);
          new_leaf_value = CUDALeafSplits::CalculateSplittedLeafOutput<false, true>(
          sum_gradients, sum_hessians, lambda_l1, lambda_l2, path_smooth, max_delta_step, num_data_in_parent, parent_output);
      } else {
        new_leaf_value = CUDALeafSplits::CalculateSplittedLeafOutput<false, false>(sum_gradients, sum_hessians, lambda_l1, lambda_l2, 0.0, max_delta_step, 0, 0.0);
      }
    }
    if (isnan(new_leaf_value)) {
      new_leaf_value = 0.0f;
    } else {
      new_leaf_value *= shrinkage_rate;
    }
    leaf_value[leaf_index] = refit_decay_rate * old_leaf_value + (1.0f - refit_decay_rate) * new_leaf_value;
  }
}

constexpr int kRefitExactDigits = ExactSumTraits<score_t>::kDigits;
// Fits within the default 48 KiB shared-memory limit per block for both float and double score_t.
constexpr int kRefitExactSmemLeaves = (sizeof(score_t) == sizeof(float)) ? 256 : 32;

__global__ void ReduceLeafStatKernel_ExactSharedMemory(
  const score_t* gradients,
  const score_t* hessians,
  const int num_leaves,
  const data_size_t num_data,
  const int* data_index_to_leaf_index,
  ExactSumDigit* exact_grad_buffer,
  ExactSumDigit* exact_hess_buffer,
  unsigned int* nonfin_grad_buffer,
  unsigned int* nonfin_hess_buffer,
  data_size_t* leaf_count_stat_buffer) {
  extern __shared__ ExactSumDigit s_exact_raw[];
  const size_t digits_total = static_cast<size_t>(num_leaves) * kRefitExactDigits;
  ExactSumDigit* s_grad = s_exact_raw;
  ExactSumDigit* s_hess = s_grad + digits_total;
  unsigned int* s_nf_grad = reinterpret_cast<unsigned int*>(s_hess + digits_total);
  unsigned int* s_nf_hess = s_nf_grad + num_leaves;
  data_size_t* s_cnt = reinterpret_cast<data_size_t*>(s_nf_hess + num_leaves);

  for (size_t i = threadIdx.x; i < digits_total; i += blockDim.x) {
    s_grad[i] = 0;
    s_hess[i] = 0;
  }
  for (int l = static_cast<int>(threadIdx.x); l < num_leaves; l += static_cast<int>(blockDim.x)) {
    s_nf_grad[l] = 0u;
    s_nf_hess[l] = 0u;
    s_cnt[l] = 0;
  }
  __syncthreads();

  const size_t num_data_u = static_cast<size_t>(num_data);
  const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t data_index = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                           static_cast<size_t>(threadIdx.x);
       data_index < num_data_u;
       data_index += stride) {
    const int leaf_index = data_index_to_leaf_index[data_index];
    if (leaf_index >= 0 && leaf_index < num_leaves) {
      const size_t off = static_cast<size_t>(leaf_index) * kRefitExactDigits;
      AtomicAddExactOrNonFinite<score_t, true>(
          s_grad + off, s_nf_grad + leaf_index, static_cast<double>(gradients[data_index]));
      AtomicAddExactOrNonFinite<score_t, true>(
          s_hess + off, s_nf_hess + leaf_index, static_cast<double>(hessians[data_index]));
      atomicAdd_block(s_cnt + leaf_index, static_cast<data_size_t>(1));
    }
  }
  __syncthreads();

  unsigned long long* g_grad = reinterpret_cast<unsigned long long*>(exact_grad_buffer);  // NOLINT(runtime/int)
  unsigned long long* g_hess = reinterpret_cast<unsigned long long*>(exact_hess_buffer);  // NOLINT(runtime/int)
  for (size_t i = threadIdx.x; i < digits_total; i += blockDim.x) {
    const ExactSumDigit dg = s_grad[i];
    const ExactSumDigit dh = s_hess[i];
    if (dg != 0) {
      atomicAdd(g_grad + i, static_cast<unsigned long long>(dg));  // NOLINT(runtime/int)
    }
    if (dh != 0) {
      atomicAdd(g_hess + i, static_cast<unsigned long long>(dh));  // NOLINT(runtime/int)
    }
  }
  for (int l = static_cast<int>(threadIdx.x); l < num_leaves; l += static_cast<int>(blockDim.x)) {
    const unsigned int nfg = s_nf_grad[l];
    const unsigned int nfh = s_nf_hess[l];
    const data_size_t cnt = s_cnt[l];
    if (nfg != 0u) {
      atomicOr(nonfin_grad_buffer + l, nfg);
    }
    if (nfh != 0u) {
      atomicOr(nonfin_hess_buffer + l, nfh);
    }
    if (cnt != 0) {
      atomicAdd(leaf_count_stat_buffer + l, cnt);
    }
  }
}

__global__ void ReduceLeafStatKernel_ExactGlobalMemory(
  const score_t* gradients,
  const score_t* hessians,
  const int num_leaves,
  const data_size_t num_data,
  const int* data_index_to_leaf_index,
  ExactSumDigit* exact_grad_buffer,
  ExactSumDigit* exact_hess_buffer,
  unsigned int* nonfin_grad_buffer,
  unsigned int* nonfin_hess_buffer,
  data_size_t* leaf_count_stat_buffer) {
  const size_t data_index = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                            static_cast<size_t>(threadIdx.x);
  if (data_index < static_cast<size_t>(num_data)) {
    const int leaf_index = data_index_to_leaf_index[data_index];
    if (leaf_index >= 0 && leaf_index < num_leaves) {
      const size_t off = static_cast<size_t>(leaf_index) * kRefitExactDigits;
      AtomicAddExactOrNonFinite<score_t, false>(
          exact_grad_buffer + off, nonfin_grad_buffer + leaf_index, static_cast<double>(gradients[data_index]));
      AtomicAddExactOrNonFinite<score_t, false>(
          exact_hess_buffer + off, nonfin_hess_buffer + leaf_index, static_cast<double>(hessians[data_index]));
      atomicAdd(leaf_count_stat_buffer + leaf_index, static_cast<data_size_t>(1));
    }
  }
}

__global__ void FinalizeExactLeafStatKernel(
  const int num_leaves,
  const ExactSumDigit* exact_grad_buffer,
  const ExactSumDigit* exact_hess_buffer,
  const unsigned int* nonfin_grad_buffer,
  const unsigned int* nonfin_hess_buffer,
  double* leaf_grad_stat_buffer,
  double* leaf_hess_stat_buffer) {
  const int leaf_index = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x);
  if (leaf_index < num_leaves) {
    const size_t off = static_cast<size_t>(leaf_index) * kRefitExactDigits;
    leaf_grad_stat_buffer[leaf_index] =
        ExactSumValueOrNonFinite<score_t>(exact_grad_buffer + off, nonfin_grad_buffer[leaf_index]);
    leaf_hess_stat_buffer[leaf_index] =
        ExactSumValueOrNonFinite<score_t>(exact_hess_buffer + off, nonfin_hess_buffer[leaf_index]);
  }
}

void CUDASingleGPUTreeLearner::LaunchReduceLeafStatKernel(
  const score_t* gradients, const score_t* hessians, const int num_leaves, const data_size_t num_data) const {
  if (num_data <= 0 || num_leaves <= 0) {
    return;  // no refit rows: every leaf sum and count stays 0
  }
  const cudaStream_t stream = multiclass_stream_active_ ? multiclass_exec_stream_ : nullptr;
  const int num_block = (num_data + CUDA_SINGLE_GPU_TREE_LEARNER_BLOCK_SIZE - 1) / CUDA_SINGLE_GPU_TREE_LEARNER_BLOCK_SIZE;
  if (config_->deterministic) {
    const size_t digits_total = static_cast<size_t>(num_leaves) * kRefitExactDigits;
    ExactSumDigit* exact_grad = cuda_refit_exact_buffer_.RawData();
    ExactSumDigit* exact_hess = exact_grad + digits_total;
    unsigned int* nonfin_grad = cuda_refit_nonfin_buffer_.RawData();
    unsigned int* nonfin_hess = nonfin_grad + num_leaves;
    if (num_leaves <= kRefitExactSmemLeaves) {
      const int grid_blocks = std::min(num_block, 256);
      const size_t smem_bytes =
          static_cast<size_t>(num_leaves) * (2 * kRefitExactDigits * sizeof(ExactSumDigit) +
                                             2 * sizeof(unsigned int) + sizeof(data_size_t));
      ReduceLeafStatKernel_ExactSharedMemory<<<grid_blocks, CUDA_SINGLE_GPU_TREE_LEARNER_BLOCK_SIZE, smem_bytes, stream>>>(
          gradients, hessians, num_leaves, num_data, cuda_data_partition_->cuda_data_index_to_leaf_index(),
          exact_grad, exact_hess, nonfin_grad, nonfin_hess, cuda_leaf_count_stat_buffer_.RawData());
    } else {
      ReduceLeafStatKernel_ExactGlobalMemory<<<num_block, CUDA_SINGLE_GPU_TREE_LEARNER_BLOCK_SIZE, 0, stream>>>(
          gradients, hessians, num_leaves, num_data, cuda_data_partition_->cuda_data_index_to_leaf_index(),
          exact_grad, exact_hess, nonfin_grad, nonfin_hess, cuda_leaf_count_stat_buffer_.RawData());
    }
    constexpr int kFinalizeBlock = 256;
    const int finalize_blocks = (num_leaves + kFinalizeBlock - 1) / kFinalizeBlock;
    FinalizeExactLeafStatKernel<<<finalize_blocks, kFinalizeBlock, 0, stream>>>(
        num_leaves, exact_grad, exact_hess, nonfin_grad, nonfin_hess,
        cuda_leaf_gradient_stat_buffer_.RawData(), cuda_leaf_hessian_stat_buffer_.RawData());
    return;
  }
  if (num_leaves <= 2048) {
    const size_t smem_bytes =
        static_cast<size_t>(num_leaves) * (2 * sizeof(double) + sizeof(data_size_t));
    ReduceLeafStatKernel_SharedMemory<<<num_block, CUDA_SINGLE_GPU_TREE_LEARNER_BLOCK_SIZE, smem_bytes, stream>>>(
      gradients, hessians, num_leaves, num_data, cuda_data_partition_->cuda_data_index_to_leaf_index(),
      cuda_leaf_gradient_stat_buffer_.RawData(), cuda_leaf_hessian_stat_buffer_.RawData(),
      cuda_leaf_count_stat_buffer_.RawData());
  } else {
    ReduceLeafStatKernel_GlobalMemory<<<num_block, CUDA_SINGLE_GPU_TREE_LEARNER_BLOCK_SIZE, 0, stream>>>(
      gradients, hessians, num_leaves, num_data, cuda_data_partition_->cuda_data_index_to_leaf_index(),
      cuda_leaf_gradient_stat_buffer_.RawData(), cuda_leaf_hessian_stat_buffer_.RawData(),
      cuda_leaf_count_stat_buffer_.RawData());
  }
}

namespace {

constexpr int kBreimanLeafBlockSize = 256;

__global__ void RenewTreeOutputBreimanBinaryKernel(
    const data_size_t* __restrict__ data_indices,
    const data_size_t* __restrict__ leaf_data_start,
    const data_size_t* __restrict__ leaf_num_data,
    const label_t* __restrict__ labels,
    const label_t* __restrict__ weights,
    const uint8_t* __restrict__ row_mult,
    const int num_leaves,
    const double safe_prior,
    const double safe_alpha,
    const double inv_sig,
    const double label_w_neg,
    const double label_w_pos,
    double* __restrict__ out_leaf_values) {
  const int leaf = static_cast<int>(blockIdx.x);
  if (leaf >= num_leaves) {
    return;
  }
  const int64_t start = static_cast<int64_t>(leaf_data_start[leaf]);
  const int64_t end = start + static_cast<int64_t>(leaf_num_data[leaf]);
  double l_wy = 0.0;
  double l_w = 0.0;
  for (int64_t j = start + static_cast<int64_t>(threadIdx.x); j < end; j += static_cast<int64_t>(blockDim.x)) {
    const data_size_t r = data_indices[j];
    const uint8_t rm = (row_mult != nullptr) ? row_mult[r] : 1u;
    if (rm == 0u) {
      continue;
    }
    const bool is_pos = (labels[r] > 0);
    double w = (weights != nullptr) ? static_cast<double>(weights[r]) : 1.0;
    if (rm > 1u) {
      w *= static_cast<double>(rm);
    }
    w *= is_pos ? label_w_pos : label_w_neg;
    if (w <= 0.0) {
      continue;
    }
    l_w += w;
    if (is_pos) {
      l_wy += w;
    }
  }

  __shared__ double s_wy[WARPSIZE];
  __shared__ double s_w[WARPSIZE];
  const uint32_t mask = 0xffffffffu;
  const uint32_t lane = threadIdx.x & (WARPSIZE - 1);
  const uint32_t warp_id = threadIdx.x / WARPSIZE;
  const uint32_t num_warps = blockDim.x / WARPSIZE;

  for (uint32_t off = WARPSIZE / 2; off >= 1; off >>= 1) {
    l_wy += __shfl_down_sync(mask, l_wy, off);
    l_w += __shfl_down_sync(mask, l_w, off);
  }
  if (lane == 0) {
    s_wy[warp_id] = l_wy;
    s_w[warp_id] = l_w;
  }
  __syncthreads();
  if (warp_id == 0) {
    l_wy = (lane < num_warps) ? s_wy[lane] : 0.0;
    l_w = (lane < num_warps) ? s_w[lane] : 0.0;
    for (uint32_t off = WARPSIZE / 2; off >= 1; off >>= 1) {
      l_wy += __shfl_down_sync(mask, l_wy, off);
      l_w += __shfl_down_sync(mask, l_w, off);
    }
    if (lane == 0) {
      const double denom = l_w + safe_alpha;
      const double p_hat = (denom > 0.0) ? ((l_wy + safe_alpha * safe_prior) / denom) : safe_prior;
      const double p_clamped = fmin(1.0 - 1e-6, fmax(1e-6, p_hat));
      out_leaf_values[leaf] = log(p_clamped / (1.0 - p_clamped)) * inv_sig;
    }
  }
}

__global__ void AccumulateBreimanBinaryStatsKernel(
    const data_size_t* __restrict__ data_indices,
    const data_size_t* __restrict__ leaf_data_start,
    const data_size_t* __restrict__ leaf_num_data,
    const label_t* __restrict__ labels,
    const label_t* __restrict__ weights,
    const uint8_t* __restrict__ row_mult,
    const int num_leaves,
    const double label_w_neg,
    const double label_w_pos,
    double* __restrict__ out_stats) {
  const int leaf = static_cast<int>(blockIdx.x);
  if (leaf >= num_leaves) {
    return;
  }
  const int64_t start = static_cast<int64_t>(leaf_data_start[leaf]);
  const int64_t end = start + static_cast<int64_t>(leaf_num_data[leaf]);
  double l_wy = 0.0;
  double l_w = 0.0;
  for (int64_t j = start + static_cast<int64_t>(threadIdx.x); j < end; j += static_cast<int64_t>(blockDim.x)) {
    const data_size_t r = data_indices[j];
    const uint8_t rm = (row_mult != nullptr) ? row_mult[r] : 1u;
    if (rm == 0u) {
      continue;
    }
    const bool is_pos = (labels[r] > 0);
    double w = (weights != nullptr) ? static_cast<double>(weights[r]) : 1.0;
    if (rm > 1u) {
      w *= static_cast<double>(rm);
    }
    w *= is_pos ? label_w_pos : label_w_neg;
    if (w <= 0.0) {
      continue;
    }
    l_w += w;
    if (is_pos) {
      l_wy += w;
    }
  }

  __shared__ double s_wy[WARPSIZE];
  __shared__ double s_w[WARPSIZE];
  const uint32_t mask = 0xffffffffu;
  const uint32_t lane = threadIdx.x & (WARPSIZE - 1);
  const uint32_t warp_id = threadIdx.x / WARPSIZE;
  const uint32_t num_warps = blockDim.x / WARPSIZE;

  for (uint32_t off = WARPSIZE / 2; off >= 1; off >>= 1) {
    l_wy += __shfl_down_sync(mask, l_wy, off);
    l_w += __shfl_down_sync(mask, l_w, off);
  }
  if (lane == 0) {
    s_wy[warp_id] = l_wy;
    s_w[warp_id] = l_w;
  }
  __syncthreads();
  if (warp_id == 0) {
    l_wy = (lane < num_warps) ? s_wy[lane] : 0.0;
    l_w = (lane < num_warps) ? s_w[lane] : 0.0;
    for (uint32_t off = WARPSIZE / 2; off >= 1; off >>= 1) {
      l_wy += __shfl_down_sync(mask, l_wy, off);
      l_w += __shfl_down_sync(mask, l_w, off);
    }
    if (lane == 0) {
      out_stats[leaf] = l_wy;
      out_stats[num_leaves + leaf] = l_w;
    }
  }
}

__global__ void FinalizeBreimanBinaryLeavesKernel(
    const double* __restrict__ stats,
    const int num_leaves,
    const double safe_prior,
    const double safe_alpha,
    const double inv_sig,
    double* __restrict__ out_leaf_values) {
  const int leaf = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (leaf >= num_leaves) {
    return;
  }
  const double l_wy = stats[leaf];
  const double l_w = stats[num_leaves + leaf];
  const double denom = l_w + safe_alpha;
  const double p_hat = (denom > 0.0) ? ((l_wy + safe_alpha * safe_prior) / denom) : safe_prior;
  const double p_clamped = fmin(1.0 - 1e-6, fmax(1e-6, p_hat));
  out_leaf_values[leaf] = log(p_clamped / (1.0 - p_clamped)) * inv_sig;
}

}  // namespace

void LaunchAccumulateBreimanBinaryStatsCUDA(const data_size_t* data_indices,
                                            const data_size_t* leaf_data_start,
                                            const data_size_t* leaf_num_data,
                                            const label_t* labels,
                                            const label_t* weights,
                                            const uint8_t* row_mult,
                                            int num_leaves,
                                            double label_w_neg,
                                            double label_w_pos,
                                            cudaStream_t stream,
                                            double* out_stats) {
  if (num_leaves <= 0 || out_stats == nullptr) {
    return;
  }
  AccumulateBreimanBinaryStatsKernel<<<num_leaves, kBreimanLeafBlockSize, 0, stream>>>(
      data_indices, leaf_data_start, leaf_num_data, labels, weights, row_mult, num_leaves,
      label_w_neg, label_w_pos, out_stats);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void LaunchFinalizeBreimanBinaryLeavesCUDA(const double* stats,
                                           int num_leaves,
                                           double safe_prior,
                                           double safe_alpha,
                                           double inv_sig,
                                           cudaStream_t stream,
                                           double* out_leaf_values) {
  if (num_leaves <= 0 || stats == nullptr || out_leaf_values == nullptr) {
    return;
  }
  constexpr int kBlock = 128;
  const int blocks = (num_leaves + kBlock - 1) / kBlock;
  FinalizeBreimanBinaryLeavesKernel<<<blocks, kBlock, 0, stream>>>(
      stats, num_leaves, safe_prior, safe_alpha, inv_sig, out_leaf_values);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void LaunchRenewTreeOutputBreimanBinaryCUDA(const data_size_t* data_indices,
                                            const data_size_t* leaf_data_start,
                                            const data_size_t* leaf_num_data,
                                            const label_t* labels,
                                            const label_t* weights,
                                            const uint8_t* row_mult,
                                            int num_leaves,
                                            double safe_prior,
                                            double safe_alpha,
                                            double inv_sig,
                                            double label_w_neg,
                                            double label_w_pos,
                                            cudaStream_t stream,
                                            double* out_leaf_values) {
  if (num_leaves <= 0 || out_leaf_values == nullptr) {
    return;
  }
  RenewTreeOutputBreimanBinaryKernel<<<num_leaves, kBreimanLeafBlockSize, 0, stream>>>(
      data_indices, leaf_data_start, leaf_num_data, labels, weights, row_mult, num_leaves,
      safe_prior, safe_alpha, inv_sig, label_w_neg, label_w_pos, out_leaf_values);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

template <typename T, bool IS_INNER>
__global__ void CalcBitsetLenKernel(const CUDASplitInfo* best_split_info, size_t* out_len_buffer) {
  __shared__ size_t shared_mem_buffer[WARPSIZE];
  const T* vals = nullptr;
  if (IS_INNER) {
    vals = reinterpret_cast<const T*>(best_split_info->cat_threshold);
  } else {
    vals = reinterpret_cast<const T*>(best_split_info->cat_threshold_real);
  }
  const int i = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x);
  size_t len = 0;
  if (i < best_split_info->num_cat_threshold) {
    const T val = vals[i];
    if constexpr (std::is_signed<T>::value) {
      if (val >= 0) {
        len = (static_cast<size_t>(val) >> 5) + 1;
      }
    } else {
      len = (static_cast<size_t>(val) >> 5) + 1;
    }
  }
  const size_t block_max_len = ShuffleReduceMax<size_t>(len, shared_mem_buffer, blockDim.x);
  if (threadIdx.x == 0) {
    out_len_buffer[blockIdx.x] = block_max_len;
  }
}

__global__ void ReduceBlockMaxLen(size_t* out_len_buffer, const int num_blocks) {
  __shared__ size_t shared_mem_buffer[WARPSIZE];
  size_t max_len = 0;
  for (int i = static_cast<int>(threadIdx.x); i < num_blocks; i += static_cast<int>(blockDim.x)) {
    max_len = max(out_len_buffer[i], max_len);
  }
  const size_t all_max_len = ShuffleReduceMax<size_t>(max_len, shared_mem_buffer, blockDim.x);
  if (threadIdx.x == 0) {
    out_len_buffer[0] = all_max_len;
  }
}

template <typename T, bool IS_INNER>
__global__ void CUDAConstructBitsetKernel(const CUDASplitInfo* best_split_info, uint32_t* out, size_t cuda_bitset_len) {
  const T* vals = nullptr;
  if (IS_INNER) {
    vals = reinterpret_cast<const T*>(best_split_info->cat_threshold);
  } else {
    vals = reinterpret_cast<const T*>(best_split_info->cat_threshold_real);
  }
  const int i = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x);
  if (i < best_split_info->num_cat_threshold) {
    const T val = vals[i];
    if constexpr (std::is_signed<T>::value) {
      if (val < 0) {
        return;
      }
    }
    const uint32_t uval = static_cast<uint32_t>(val);
    const size_t word = static_cast<size_t>(uval >> 5);
    if (word < cuda_bitset_len) {
      atomicOr(out + word, 1u << (uval & 31u));
    }
  }
}

__global__ void SetRealThresholdKernel(
  const CUDASplitInfo* best_split_info,
  const int* categorical_bin_to_value,
  const int* categorical_bin_offsets) {
  const int num_cat_threshold = best_split_info->num_cat_threshold;
  const int* categorical_bin_to_value_ptr = categorical_bin_to_value + categorical_bin_offsets[best_split_info->inner_feature_index];
  int* cat_threshold_real = best_split_info->cat_threshold_real;
  const uint32_t* cat_threshold = best_split_info->cat_threshold;
  const int index = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x);
  if (index < num_cat_threshold) {
    cat_threshold_real[index] = categorical_bin_to_value_ptr[cat_threshold[index]];
  }
}

template <typename T, bool IS_INNER>
void CUDAConstructBitset(const CUDASplitInfo* best_split_info, const int num_cat_threshold,
                         uint32_t* out, size_t bitset_len, cudaStream_t stream) {
  const int num_blocks = (num_cat_threshold + CUDA_SINGLE_GPU_TREE_LEARNER_BLOCK_SIZE - 1) / CUDA_SINGLE_GPU_TREE_LEARNER_BLOCK_SIZE;
  // clear the bitset vector first on the active execution stream
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(out, 0, bitset_len * sizeof(uint32_t), stream));
  CUDAConstructBitsetKernel<T, IS_INNER><<<num_blocks, CUDA_SINGLE_GPU_TREE_LEARNER_BLOCK_SIZE, 0, stream>>>(
      best_split_info, out, bitset_len);
}

template <typename T, bool IS_INNER>
size_t CUDABitsetLen(const CUDASplitInfo* best_split_info, const int num_cat_threshold,
                     size_t* out_len_buffer, cudaStream_t stream) {
  const int num_blocks = (num_cat_threshold + CUDA_SINGLE_GPU_TREE_LEARNER_BLOCK_SIZE - 1) / CUDA_SINGLE_GPU_TREE_LEARNER_BLOCK_SIZE;
  CalcBitsetLenKernel<T, IS_INNER><<<num_blocks, CUDA_SINGLE_GPU_TREE_LEARNER_BLOCK_SIZE, 0, stream>>>(
      best_split_info, out_len_buffer);
  ReduceBlockMaxLen<<<1, CUDA_SINGLE_GPU_TREE_LEARNER_BLOCK_SIZE, 0, stream>>>(out_len_buffer, num_blocks);
  size_t host_max_len = 0;
  CopyFromCUDADeviceToHostAsync<size_t>(&host_max_len, out_len_buffer, 1, stream, __FILE__, __LINE__);
  SynchronizeCUDAStream(stream, __FILE__, __LINE__);
  return host_max_len;
}

// Level-batched categorical bitset construction: one block per categorical
// split builds the real-value and inner-bin bitsets into slab regions and
// writes both word lengths (the block body of BatchConstructCatBitsetsKernel and
// of the complete device tree's DeviceLevelCatBitsetsKernel).
__device__ __forceinline__ void ConstructCatBitsetsBlock(
  const CUDASplitInfo* info,
  const int inner_feature,
  const int c,
  const int* categorical_bin_to_value,
  const int* categorical_bin_offsets,
  uint32_t* bitset_slab, const int bitset_stride,
  uint32_t* bitset_inner_slab, const int bitset_inner_stride,
  uint64_t* lens_out) {
  const int n = info->num_cat_threshold;
  const uint32_t* cat_threshold = info->cat_threshold;
  int* cat_threshold_real = info->cat_threshold_real;
  const int* bin_to_value = categorical_bin_to_value + categorical_bin_offsets[inner_feature];
  uint32_t* bitset = bitset_slab + static_cast<size_t>(c) * bitset_stride;
  uint32_t* bitset_inner = bitset_inner_slab + static_cast<size_t>(c) * bitset_inner_stride;
  __shared__ uint32_t max_inner_shared;
  __shared__ uint32_t max_real_shared;
  if (threadIdx.x == 0) {
    max_inner_shared = 0;
    max_real_shared = 0;
  }
  // zero the slab regions
  for (int w = static_cast<int>(threadIdx.x); w < bitset_stride; w += static_cast<int>(blockDim.x)) {
    bitset[w] = 0;
  }
  for (int w = static_cast<int>(threadIdx.x); w < bitset_inner_stride; w += static_cast<int>(blockDim.x)) {
    bitset_inner[w] = 0;
  }
  __syncthreads();
  for (int i = static_cast<int>(threadIdx.x); i < n; i += static_cast<int>(blockDim.x)) {
    const uint32_t inner = cat_threshold[i];
    const uint32_t real = static_cast<uint32_t>(bin_to_value[inner]);
    cat_threshold_real[i] = static_cast<int>(real);
    atomicOr(bitset_inner + (inner >> 5), 1u << (inner & 31));
    atomicOr(bitset + (real >> 5), 1u << (real & 31));
    atomicMax(&max_inner_shared, inner);
    atomicMax(&max_real_shared, real);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    lens_out[2 * c] = static_cast<uint64_t>(max_real_shared / 32 + 1);
    lens_out[2 * c + 1] = static_cast<uint64_t>(max_inner_shared / 32 + 1);
  }
}

// The host level loop's categorical splits of one level (ApplyLevelBatched): replaces the per-split
// SetRealThreshold + 2x(CalcBitsetLen + ReduceBlockMaxLen + sync D2H) + 2x(memset + ConstructBitset) sequence --
// ~six launches and two blocking readbacks PER SPLIT -- with one launch per level.
__global__ void BatchConstructCatBitsetsKernel(
  const CUDASplitInfo* const* infos,
  const int* inner_features,
  const int* categorical_bin_to_value,
  const int* categorical_bin_offsets,
  uint32_t* bitset_slab, const int bitset_stride,
  uint32_t* bitset_inner_slab, const int bitset_inner_stride,
  uint64_t* lens_out) {
  const int c = static_cast<int>(blockIdx.x);
  ConstructCatBitsetsBlock(infos[c], inner_features[c], c, categorical_bin_to_value, categorical_bin_offsets,
                           bitset_slab, bitset_stride, bitset_inner_slab, bitset_inner_stride, lens_out);
}

// The complete device tree's categorical splits of one level: the select listed them (CUDADeviceLevelCatConfig);
// the grid is the level's worst case, blocks past the level's categorical splits exit. After the bitsets, the split's
// apply descriptor gets its default directions from the inner bitset, exactly as HybridBuildCatBitsetArenaKernel
// patches SplitLevelBatched's descriptors: the most frequent bin's membership (bin 0 never), read over the
// descriptor's bin-range cap (the arena region's length there; the slab's words past it are not read)
__device__ __forceinline__ void DeviceLevelCatBitsetsBody(const CUDADeviceLevelConfig& cfg) {
  const int c = static_cast<int>(blockIdx.x);
  if (c >= cfg.state->live_cat_splits) {
    return;
  }
  const CUDADeviceLevelCatConfig& cat = cfg.cat;
  const int inner_feature = cat.inner_features[c];
  const CUDASplitInfo* info = cat.infos[c];
  if (cat.bitset_slab != nullptr) {
    ConstructCatBitsetsBlock(info, inner_feature, c, cat.bin_to_value, cat.bin_offsets, cat.bitset_slab,
                             cat.bitset_stride, cat.bitset_inner_slab, cat.bitset_inner_stride, cat.lens);
  } else {
    // Selective device tree (skip_tree_record == 1): build only the inner bitset needed by partitioning and snapshot
    // the inner threshold bins into the per-record journal so host SelectiveFinalize can rebuild both bitsets for
    // surviving splits after later levels overwrite the per-leaf slab.
    const int n = info->num_cat_threshold;
    const uint32_t* cat_threshold = info->cat_threshold;
    uint32_t* bitset_inner = cat.bitset_inner_slab + static_cast<size_t>(c) * cat.bitset_inner_stride;
    for (int w = static_cast<int>(threadIdx.x); w < cat.bitset_inner_stride; w += static_cast<int>(blockDim.x)) {
      bitset_inner[w] = 0;
    }
    __syncthreads();
    uint32_t* journal_dst = (cat.cat_inner_journal != nullptr && cat.record_index != nullptr)
                                ? (cat.cat_inner_journal +
                                   static_cast<size_t>(cat.record_index[c]) * static_cast<size_t>(cat.cat_inner_stride))
                                : nullptr;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += static_cast<int>(blockDim.x)) {
      const uint32_t inner = cat_threshold[i];
      atomicOr(bitset_inner + (inner >> 5), 1u << (inner & 31));
      if (journal_dst != nullptr) {
        journal_dst[i] = inner;
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    CUDAHybridApplyDescriptor* d = cfg.apply_descs + cat.split_index[c];
    const uint32_t* bits = d->cat_bitset;
    const uint32_t mfb = cfg.feature_meta[inner_feature].most_freq_bin;
    const uint32_t word = mfb / 32;
    const uint8_t to_left = (mfb > 0 && word < static_cast<uint32_t>(d->cat_bitset_len) &&
                             ((bits[word] >> (mfb % 32)) & 1u) != 0) ? 1 : 0;
    d->split_default_to_left = to_left;
    d->split_missing_default_to_left = to_left;
    d->default_leaf_index = to_left ? d->left_leaf_index : d->right_leaf_index;
    d->missing_default_leaf_index = d->default_leaf_index;
  }
}

__global__ void DeviceLevelCatBitsetsKernel(const CUDADeviceLevelConfig cfg) {
  DeviceLevelCatBitsetsBody(cfg);
}

__global__ void DeviceLevelCatBitsetsIndirectKernel(const CUDADeviceLevelConfig* cfg_ptr) {
  DeviceLevelCatBitsetsBody(*cfg_ptr);
}

void LaunchDeviceLevelCatBitsets(const CUDADeviceLevelConfig& config, const int max_splits, cudaStream_t stream,
                                 const CUDADeviceLevelConfig* cfg_device) {
  if (cfg_device != nullptr) {
    DeviceLevelCatBitsetsIndirectKernel<<<max_splits, 128, 0, stream>>>(cfg_device);
  } else {
    DeviceLevelCatBitsetsKernel<<<max_splits, 128, 0, stream>>>(config);
  }
}

void CUDASingleGPUTreeLearner::LaunchBatchConstructCatBitsetsKernel(const int num_cat_splits) {
  const cudaStream_t stream = multiclass_exec_stream();
  BatchConstructCatBitsetsKernel<<<num_cat_splits, 128, 0, stream>>>(
    cuda_batch_cat_infos_.RawDataReadOnly(),
    cuda_batch_cat_feats_.RawDataReadOnly(),
    cuda_categorical_bin_to_value_.RawDataReadOnly(),
    cuda_categorical_bin_offsets_.RawDataReadOnly(),
    cuda_batch_cat_bitset_.RawData(), static_cast<int>(batch_cat_bitset_stride_),
    cuda_batch_cat_bitset_inner_.RawData(), static_cast<int>(batch_cat_bitset_inner_stride_),
    cuda_batch_cat_lens_.RawData());
}

void CUDASingleGPUTreeLearner::LaunchConstructBitsetForCategoricalSplitKernel(
  const CUDASplitInfo* best_split_info) {
  const cudaStream_t stream = multiclass_exec_stream();
  const int num_blocks = (num_cat_threshold_ + CUDA_SINGLE_GPU_TREE_LEARNER_BLOCK_SIZE - 1) / CUDA_SINGLE_GPU_TREE_LEARNER_BLOCK_SIZE;
  SetRealThresholdKernel<<<num_blocks, CUDA_SINGLE_GPU_TREE_LEARNER_BLOCK_SIZE, 0, stream>>>
    (best_split_info, cuda_categorical_bin_to_value_.RawDataReadOnly(), cuda_categorical_bin_offsets_.RawDataReadOnly());
  cuda_bitset_inner_len_ = CUDABitsetLen<uint32_t, true>(best_split_info, num_cat_threshold_, cuda_block_bitset_len_buffer_.RawData(), stream);
  CUDAConstructBitset<uint32_t, true>(best_split_info, num_cat_threshold_, cuda_bitset_inner_.RawData(), cuda_bitset_inner_len_, stream);
  cuda_bitset_len_ = CUDABitsetLen<int, false>(best_split_info, num_cat_threshold_, cuda_block_bitset_len_buffer_.RawData(), stream);
  CUDAConstructBitset<int, false>(best_split_info, num_cat_threshold_, cuda_bitset_.RawData(), cuda_bitset_len_, stream);
}

// quant_train_renew_leaf: each leaf's output from the full-precision gradient sums of its rows, as the CPU
// SerialTreeLearner::RenewQuantizedLeafOutputsCPU computes it (L1, max_delta_step and the cat_l2 of the split that made
// the leaf, no path smoothing, no decay). The
// tree is not shrunk yet: GBDT applies the learning rate afterwards.
__global__ void RenewLeafOutputKernel(const int num_leaves, const double* leaf_grad_stat_buffer,
                                      const double* leaf_hess_stat_buffer, const double lambda_l1,
                                      const double lambda_l2, const double* leaf_cat_l2, const double max_delta_step,
                                      double* leaf_value) {
  const int leaf_index = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x);
  if (leaf_index < num_leaves) {
    const double l2 = lambda_l2 + (leaf_cat_l2 == nullptr ? 0.0 : leaf_cat_l2[leaf_index]);
    const double output = CUDALeafSplits::CalculateSplittedLeafOutput<true, false>(
      leaf_grad_stat_buffer[leaf_index], leaf_hess_stat_buffer[leaf_index], lambda_l1, l2, 0.0,
      max_delta_step, 0, 0.0);
    // a leaf without rows (0 / 0) keeps a zero output instead of NaN
    leaf_value[leaf_index] = isnan(output) ? 0.0 : output;
  }
}

void CUDASingleGPUTreeLearner::LaunchCalcLeafValuesGivenGradStat(CUDATree* cuda_tree, const double* leaf_cat_l2) {
  const cudaStream_t stream = multiclass_stream_active_ ? multiclass_exec_stream_ : nullptr;
  const int num_block = (cuda_tree->num_leaves() + CUDA_SINGLE_GPU_TREE_LEARNER_BLOCK_SIZE - 1) /
                        CUDA_SINGLE_GPU_TREE_LEARNER_BLOCK_SIZE;
  RenewLeafOutputKernel<<<num_block, CUDA_SINGLE_GPU_TREE_LEARNER_BLOCK_SIZE, 0, stream>>>(
    cuda_tree->num_leaves(), cuda_leaf_gradient_stat_buffer_.RawData(), cuda_leaf_hessian_stat_buffer_.RawData(),
    config_->lambda_l1, config_->lambda_l2, leaf_cat_l2, config_->max_delta_step, cuda_tree->cuda_leaf_value_ref());
}

// ---- linear tree ----
// Per leaf, the h-weighted normal equations XtHX (upper triangle, row-major) and Xtg of its rows. Mirrors the CPU
// inner loop in LinearTreeLearner::CalculateLinear (float row, double accumulation, g applied before the hessian
// scaling). NaN rows are skipped (and not counted), matching the CPU HAS_NAN branch; for NaN-free data every leaf
// row is counted == leaf_count.
//
// Fixed-order reduction, so the sums (and the fitted coefficients) repeat bit for bit run to run: the rows of a leaf
// are its window of the partition's index list (cuda_leaf_data_start / cuda_leaf_num_data, contiguous per leaf after
// the tree is grown; under bagging the list holds only the bagged rows), cut into chunks of LINEAR_GRAM_CHUNK
// positions (a multiple of it for a leaf of more than LINEAR_GRAM_WIDE entries). Pass 1 (one block per chunk):
// thread (g, e) sums entry e over the chunk positions p with p % G == g in increasing p, serially in a register;
// the G group sums are then added in g order. Pass 2 (one thread per leaf entry) adds the chunk sums in chunk order.
// G depends only on the leaf's entry count; the batch size of the row staging changes nothing. A per-row double atomicAdd (the earlier kernel) summed in scheduler order instead.
//
// Entry e of a leaf with nf features (m = nf + 1 columns, the last the constant 1): e < m is Xtg[e], e >= m is XtHX
// upper-triangle element e - m. Each term is rounded as the CPU rounds it: x1 * g and (x1 * h) * x2 in double (the
// first products of two floats are exact), no FMA contraction. On sm_80+ GPUs, eligible wide leaves dispatch
// to 53-bit Ozaki II INT8 Tensor Cores (cuda_linear_gram_ozaki2.cu) with automatic fallback here on non-finite rows,
// wide intra-column exponent spans, or workspace OOM.
#define LINEAR_GRAM_CHUNK 2048
#define LINEAR_GRAM_BLOCK 256
#define LINEAR_GRAM_KMAX 8
#define LINEAR_GRAM_WIDE 1024
// per-leaf meta (int, stride LINEAR_GRAM_META): nf, feature offset, entries, partial offset, window start, window
// rows, first chunk, chunks, gram offset, chunk rows
#define LINEAR_GRAM_META 10

__device__ __forceinline__ void LinearGramDecodeEntry(const int e, const int m, int* f1, int* f2) {
  if (e < m) {
    *f1 = -1;
    *f2 = e;
    return;
  }
  int j = e - m;
  int r = 0;
  while (j >= m - r) {
    j -= m - r;
    ++r;
  }
  *f1 = r;
  *f2 = r + j;
}

__global__ void __launch_bounds__(LINEAR_GRAM_BLOCK) CalcLinearGramChunkKernel(
    const int* __restrict__ leaf_meta,
    const int* __restrict__ chunk_table,
    const data_size_t* __restrict__ data_indices,
    const float* __restrict__ raw_data,
    const data_size_t num_data_stride,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    const int* __restrict__ leaf_feat_col,
    const int stage_bytes,
    double* __restrict__ partial,
    int* __restrict__ chunk_count) {
  extern __shared__ double linear_gram_shared[];
  double* group_sum = linear_gram_shared;  // [LINEAR_GRAM_BLOCK]
  int* count_buffer = reinterpret_cast<int*>(group_sum + LINEAR_GRAM_BLOCK);  // [32]
  uint8_t* stage = reinterpret_cast<uint8_t*>(count_buffer + 32);
  const int leaf = chunk_table[2 * blockIdx.x];
  const int chunk = chunk_table[2 * blockIdx.x + 1];
  const int* meta = leaf_meta + LINEAR_GRAM_META * leaf;
  const int nf = meta[0];
  const int foff = meta[1];
  const int num_entries = meta[2];
  const int64_t poff = static_cast<int64_t>(meta[3]);
  const data_size_t leaf_start = meta[4];
  const data_size_t leaf_num = meta[5];
  const int m = nf + 1;
  const int row_stride = m | 1;  // odd: the staging stores and the entry reads hit distinct banks
  const data_size_t chunk_rows = meta[9];
  const data_size_t chunk_begin = static_cast<data_size_t>(chunk) * chunk_rows;
  const int rows = static_cast<int>(min(chunk_rows, leaf_num - chunk_begin));
  // staging batch: row ids, g, h, the NaN flag and the row's m columns
  int batch = stage_bytes / static_cast<int>(sizeof(float) * row_stride + 4 * sizeof(int));
  batch = min(batch, LINEAR_GRAM_BLOCK);
  int* row_id = reinterpret_cast<int*>(stage);
  float* g_stage = reinterpret_cast<float*>(row_id + batch);
  float* h_stage = g_stage + batch;
  int* bad = reinterpret_cast<int*>(h_stage + batch);
  float* x_stage = reinterpret_cast<float*>(bad + batch);
  const int tid = static_cast<int>(threadIdx.x);
  int num_groups;
  int slots;
  if (2 * num_entries <= LINEAR_GRAM_BLOCK) {
    num_groups = LINEAR_GRAM_BLOCK / num_entries;
    slots = num_entries;
  } else {
    num_groups = 1;
    slots = LINEAR_GRAM_BLOCK;
  }
  const int group = tid / slots;
  const int slot = tid % slots;
  const bool active = group < num_groups;
  int valid_rows = 0;
  const data_size_t* window = data_indices + leaf_start + chunk_begin;
  for (int e_base = 0; e_base < num_entries; e_base += slots * LINEAR_GRAM_KMAX) {
    double acc[LINEAR_GRAM_KMAX];
    int f1[LINEAR_GRAM_KMAX];
    int f2[LINEAR_GRAM_KMAX];
    #pragma unroll
    for (int k = 0; k < LINEAR_GRAM_KMAX; ++k) {
      acc[k] = 0.0;
      const int e = e_base + slot + k * slots;
      if (active && e < num_entries) {
        LinearGramDecodeEntry(e, m, &f1[k], &f2[k]);
      } else {
        f1[k] = -2;  // unused
        f2[k] = 0;
      }
    }
    for (int b = 0; b < rows; b += batch) {
      const int nb = min(batch, rows - b);
      __syncthreads();  // the previous batch's readers are done
      for (int r = tid; r < nb; r += LINEAR_GRAM_BLOCK) {
        const data_size_t i = window[b + r];
        row_id[r] = i;
        g_stage[r] = static_cast<float>(gradients[i]);
        h_stage[r] = static_cast<float>(hessians[i]);
        x_stage[r * row_stride + nf] = 1.0f;
      }
      __syncthreads();
      for (int idx = tid; idx < nb * nf; idx += LINEAR_GRAM_BLOCK) {
        const int f = idx / nb;
        const int r = idx - f * nb;
        const int col = leaf_feat_col[foff + f];
        x_stage[r * row_stride + f] = raw_data[static_cast<size_t>(col) * num_data_stride + row_id[r]];
      }
      __syncthreads();
      for (int r = tid; r < nb; r += LINEAR_GRAM_BLOCK) {
        int is_bad = 0;
        for (int f = 0; f < nf; ++f) {
          is_bad |= !isfinite(x_stage[r * row_stride + f]) ? 1 : 0;
        }
        bad[r] = is_bad;
        if (e_base == 0) {
          valid_rows += 1 - is_bad;
        }
      }
      __syncthreads();
      if (active) {
        // first batch row of this group: chunk position b + r with (b + r) % num_groups == group
        const int r0 = (group - b % num_groups + num_groups) % num_groups;
        for (int r = r0; r < nb; r += num_groups) {
          if (bad[r]) {
            continue;
          }
          const float* x = x_stage + r * row_stride;
          const double g = static_cast<double>(g_stage[r]);
          const double h = static_cast<double>(h_stage[r]);
          #pragma unroll
          for (int k = 0; k < LINEAR_GRAM_KMAX; ++k) {
            if (f1[k] == -1) {
              acc[k] = __dadd_rn(acc[k], __dmul_rn(static_cast<double>(x[f2[k]]), g));
            } else if (f1[k] >= 0) {
              acc[k] = __dadd_rn(acc[k], __dmul_rn(__dmul_rn(static_cast<double>(x[f1[k]]), h),
                                                   static_cast<double>(x[f2[k]])));
            }
          }
        }
      }
    }
    double* out = partial + poff + static_cast<int64_t>(chunk) * num_entries;
    if (num_groups > 1) {
      // one entry per thread (2 * num_entries <= block): add the group sums in group order
      __syncthreads();
      if (active) {
        group_sum[group * slots + slot] = acc[0];
      }
      __syncthreads();
      if (tid < num_entries) {
        double s = 0.0;
        for (int gr = 0; gr < num_groups; ++gr) {
          s = __dadd_rn(s, group_sum[gr * slots + tid]);
        }
        out[tid] = s;
      }
    } else {
      #pragma unroll
      for (int k = 0; k < LINEAR_GRAM_KMAX; ++k) {
        const int e = e_base + slot + k * slots;
        if (e < num_entries) {
          out[e] = acc[k];
        }
      }
    }
  }
  // integer count: any order gives the same sum
  valid_rows = ShuffleReduceSum<int>(valid_rows, count_buffer, LINEAR_GRAM_BLOCK);
  if (tid == 0) {
    chunk_count[blockIdx.x] = valid_rows;
  }
}

// Pass 2: entry e of leaf blockIdx.y = the sum of its chunk sums in chunk order; the leaf's row count likewise.
__global__ void CalcLinearGramFinalKernel(
    const int* __restrict__ leaf_meta,
    const double* __restrict__ partial,
    const int* __restrict__ chunk_count,
    double* __restrict__ gram,
    int* __restrict__ leaf_nonzero) {
  const int leaf = static_cast<int>(blockIdx.y);
  const int* meta = leaf_meta + LINEAR_GRAM_META * leaf;
  const int num_entries = meta[2];
  if (num_entries <= 0) {
    return;
  }
  const int64_t poff = static_cast<int64_t>(meta[3]);
  const int first_chunk = meta[6];
  const int num_chunks = meta[7];
  const int e = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  if (e == 0) {
    int n = 0;
    for (int c = 0; c < num_chunks; ++c) {
      n += chunk_count[first_chunk + c];
    }
    leaf_nonzero[leaf] = n;
  }
  if (e >= num_entries) {
    return;
  }
  double s = 0.0;
  for (int c = 0; c < num_chunks; ++c) {
    s = __dadd_rn(s, partial[poff + static_cast<int64_t>(c) * num_entries + e]);
  }
  gram[meta[8] + e] = s;
}

// score += leaf_const + sum(coeff * raw_feat); if any used feature is NaN, fall back
// to the constant leaf output. Mirrors LinearTreeLearner::AddPredictionToScoreInner.
template <bool USE_BAGGING>
__global__ void LinearAddScoreKernel(
    const data_size_t num_data,
    const data_size_t* __restrict__ data_indices,
    const int* __restrict__ data_index_to_leaf_index,
    const float* __restrict__ raw_data,
    const data_size_t num_data_stride,
    const double* __restrict__ leaf_const,
    const double* __restrict__ leaf_coeff,
    const int* __restrict__ leaf_coeff_offset,
    const int* __restrict__ leaf_coeff_col,
    const int* __restrict__ leaf_num_coeff,
    const double* __restrict__ leaf_output,
    double* __restrict__ score) {
  const data_size_t local_data_index = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (local_data_index >= num_data) {
    return;
  }
  // Under bagging num_data is the BAGGED count and the rows to score are the
  // partition's index list -- exactly what the non-linear
  // CUDADataPartition::AddPredictionToScoreKernel does. Walking 0..num_data_
  // instead scored the out-of-bag rows here too, and GBDT::UpdateScore scored
  // them a second time through its own out-of-bag pass: their score carried
  // twice the tree's contribution, so the training metric stopped matching
  // what the model predicts.
  const data_size_t i = USE_BAGGING ? data_indices[local_data_index] : local_data_index;
  const int leaf = data_index_to_leaf_index[i];
  if (leaf < 0) {
    return;
  }
  double out = leaf_const[leaf];
  const int nc = leaf_num_coeff[leaf];
  const int off = leaf_coeff_offset[leaf];
  bool nan_found = false;
  for (int k = 0; k < nc; ++k) {
    const int col = leaf_coeff_col[off + k];
    const float val = raw_data[static_cast<size_t>(col) * num_data_stride + i];
    if (!isfinite(val)) {
      nan_found = true;
      break;
    }
    out += leaf_coeff[off + k] * static_cast<double>(val);
  }
  score[i] += nan_found ? leaf_output[leaf] : out;
}

void CUDASingleGPUTreeLearner::LaunchCalcLinearGramKernel(
    const std::vector<int>& leaf_num_feat, const std::vector<int>& leaf_feat_offset,
    const std::vector<int>& leaf_feat_col, const score_t* gradients, const score_t* hessians,
    std::vector<double>* gram, std::vector<int>* gram_offset, std::vector<int>* leaf_nonzero,
    const LinearGramWindows* windows) const {
  const int num_leaves = static_cast<int>(leaf_num_feat.size());
  gram_offset->assign(num_leaves + 1, 0);
  leaf_nonzero->assign(num_leaves, 0);
  std::vector<data_size_t> leaf_start(num_leaves), leaf_num(num_leaves);
  const data_size_t* cuda_indices = cuda_data_partition_->cuda_data_indices();
  if (windows != nullptr) {
    CHECK_EQ(windows->start.size(), static_cast<size_t>(num_leaves));
    CHECK_EQ(windows->num.size(), static_cast<size_t>(num_leaves));
    leaf_start = windows->start;
    leaf_num = windows->num;
    cuda_indices = windows->cuda_indices;
  } else {
    // the leaf windows of the partition's index list. Both map-only final-level gates exclude linear trees (the host
    // level loop's map_only and the device tree's prefetch_tree_end), so nothing is pending here today; the call
    // only keeps the windows valid should a later change lift that exclusion (a no-op otherwise)
    cuda_data_partition_->EnsureLevelPartitioned();
    CopyFromCUDADeviceToHost<data_size_t>(leaf_start.data(), cuda_data_partition_->cuda_leaf_data_start(),
                                          num_leaves, __FILE__, __LINE__);
    CopyFromCUDADeviceToHost<data_size_t>(leaf_num.data(), cuda_data_partition_->cuda_leaf_num_data(),
                                          num_leaves, __FILE__, __LINE__);
    const data_size_t root_rows = cuda_data_partition_->root_num_data();
    if (FalcataVerifyEnabled()) {
      // FALCATA_VERIFY=1: the windows hold every partition row once, each in the leaf the row -> leaf map names
      std::vector<data_size_t> indices(root_rows > 0 ? root_rows : 1);
      std::vector<int> map(num_data_ > 0 ? num_data_ : 1);
      if (root_rows > 0) {
        CopyFromCUDADeviceToHost<data_size_t>(indices.data(), cuda_data_partition_->cuda_data_indices(),
                                              root_rows, __FILE__, __LINE__);
      }
      CopyFromCUDADeviceToHost<int>(map.data(), cuda_data_partition_->cuda_data_index_to_leaf_index(), num_data_,
                                    __FILE__, __LINE__);
      std::vector<uint8_t> seen(num_data_ > 0 ? num_data_ : 1, 0);
      int64_t total = 0;
      for (int leaf = 0; leaf < num_leaves; ++leaf) {
        CHECK_GE(leaf_num[leaf], 0);
        CHECK_GE(leaf_start[leaf], 0);
        CHECK_LE(static_cast<int64_t>(leaf_start[leaf]) + leaf_num[leaf], static_cast<int64_t>(root_rows));
        for (data_size_t j = 0; j < leaf_num[leaf]; ++j) {
          const data_size_t row = indices[leaf_start[leaf] + j];
          CHECK_GE(row, 0);
          CHECK_LT(row, num_data_);
          CHECK_EQ(map[row], leaf);
          CHECK_EQ(seen[row], 0);
          seen[row] = 1;
        }
        total += leaf_num[leaf];
      }
      CHECK_EQ(total, static_cast<int64_t>(root_rows));
    }
  }
  for (int leaf = 0; leaf < num_leaves; ++leaf) {
    const int m = leaf_num_feat[leaf] + 1;
    const int entries = m + m * (m + 1) / 2;
    (*gram_offset)[leaf + 1] = (*gram_offset)[leaf] + entries;
  }
  const int total_gram = (*gram_offset)[num_leaves];
  // grow-only device scratch, sized before any launch of the tree
  auto reserve = [](auto* vec, size_t n) {
    if (vec->Size() < n) {
      vec->ResizeDiscard(n);
    }
  };
  reserve(&cuda_linear_feat_col_, std::max<size_t>(leaf_feat_col.size(), 1));
  reserve(&cuda_linear_gram_, std::max<size_t>(static_cast<size_t>(total_gram), 1));
  reserve(&cuda_linear_nonzero_, std::max<size_t>(static_cast<size_t>(num_leaves), 1));
  if (!leaf_feat_col.empty()) {
    CopyFromHostToCUDADevice<int>(cuda_linear_feat_col_.RawData(), leaf_feat_col.data(), leaf_feat_col.size(),
                                  __FILE__, __LINE__);
  }

  // Dispatch eligible wide leaves to Ozaki II 53-bit INT8 Tensor Cores (sm_80+, zero external deps).
  // Any leaf with non-finite x/g/h falls back cleanly to CalcLinearGramChunkKernel below.
  const int ozaki2_mode = CUDALinearGramOzaki2Mode();
  const bool ozaki2_ok = (ozaki2_mode != 0) && CUDALinearGramOzaki2Supported(gpu_device_id_);
  const bool const_hess_hint = (windows == nullptr) && (share_state_ != nullptr) &&
                               share_state_->is_constant_hessian &&
                               (train_data_->metadata().weights() == nullptr) &&
                               (vec_num_targets_ <= 1);
  std::vector<uint8_t> leaf_handled_by_ozaki(num_leaves, 0);
  if (ozaki2_ok) {
    for (int leaf = 0; leaf < num_leaves; ++leaf) {
      const int nf = leaf_num_feat[leaf];
      if (!CUDALinearGramOzaki2Eligible(nf, leaf_num[leaf], ozaki2_mode)) {
        continue;
      }
      if (!cuda_linear_ozaki2_ws_) {
        cuda_linear_ozaki2_ws_.reset(new CUDALinearGramOzaki2Workspace());
      }
      bool leaf_has_nan = false;
      const int foff = leaf_feat_offset[leaf];
      for (int f = 0; f < nf; ++f) {
        const int col = leaf_feat_col[foff + f];
        if (col < 0 || static_cast<size_t>(col) >= linear_col_contains_nan_.size() ||
            linear_col_contains_nan_[col] != 0) {
          leaf_has_nan = true;
          break;
        }
      }
      if (LaunchCalcLinearGramOzaki2Leaf(
              gpu_device_id_, nf, leaf_num[leaf], leaf_has_nan, const_hess_hint,
              cuda_indices + leaf_start[leaf], cuda_raw_data_.RawData(), num_data_,
              gradients, hessians, cuda_linear_feat_col_.RawData() + foff,
              cuda_linear_gram_.RawData() + (*gram_offset)[leaf],
              cuda_linear_nonzero_.RawData() + leaf,
              cuda_linear_ozaki2_ws_.get())) {
        leaf_handled_by_ozaki[leaf] = 1;
      }
    }
  }

  // per-leaf meta + chunk table for remaining leaves (see CalcLinearGramChunkKernel)
  std::vector<int> meta(static_cast<size_t>(LINEAR_GRAM_META) * num_leaves, 0);
  std::vector<int> chunks;
  int64_t partial_size = 0;
  int max_entries = 0;
  int max_row_stride = 1;
  int num_fp64_leaves = 0;
  for (int leaf = 0; leaf < num_leaves; ++leaf) {
    int* lm = meta.data() + static_cast<size_t>(LINEAR_GRAM_META) * leaf;
    if (leaf_handled_by_ozaki[leaf] != 0) {
      lm[2] = -1;  // sentinel: CalcLinearGramFinalKernel skips this leaf
      continue;
    }
    ++num_fp64_leaves;
    const int nf = leaf_num_feat[leaf];
    const int m = nf + 1;
    const int entries = m + m * (m + 1) / 2;
    // wide leaves take proportionally longer chunks: the partial buffer stays about 4 bytes per row
    const int chunk_rows = LINEAR_GRAM_CHUNK * std::max(1, (entries + LINEAR_GRAM_WIDE - 1) / LINEAR_GRAM_WIDE);
    const int num_chunks = static_cast<int>((static_cast<int64_t>(leaf_num[leaf]) + chunk_rows - 1) / chunk_rows);
    lm[0] = nf;
    lm[1] = leaf_feat_offset[leaf];
    lm[2] = entries;
    lm[3] = static_cast<int>(partial_size);
    lm[4] = leaf_start[leaf];
    lm[5] = leaf_num[leaf];
    lm[6] = static_cast<int>(chunks.size() / 2);
    lm[7] = num_chunks;
    lm[8] = (*gram_offset)[leaf];
    lm[9] = chunk_rows;
    for (int c = 0; c < num_chunks; ++c) {
      chunks.push_back(leaf);
      chunks.push_back(c);
    }
    partial_size += static_cast<int64_t>(num_chunks) * entries;
    CHECK_LT(partial_size, static_cast<int64_t>(INT32_MAX));
    max_entries = std::max(max_entries, entries);
    max_row_stride = std::max(max_row_stride, m | 1);
  }
  const int num_chunk_blocks = static_cast<int>(chunks.size() / 2);
  if (num_fp64_leaves > 0) {
    reserve(&cuda_linear_meta_, meta.size());
    reserve(&cuda_linear_chunks_, std::max<size_t>(chunks.size(), 2));
    reserve(&cuda_linear_partial_, std::max<size_t>(static_cast<size_t>(partial_size), 1));
    reserve(&cuda_linear_chunk_count_, std::max<size_t>(static_cast<size_t>(num_chunk_blocks), 1));
    CopyFromHostToCUDADevice<int>(cuda_linear_meta_.RawData(), meta.data(), meta.size(), __FILE__, __LINE__);
    if (num_chunk_blocks > 0) {
      CopyFromHostToCUDADevice<int>(cuda_linear_chunks_.RawData(), chunks.data(), chunks.size(), __FILE__, __LINE__);
      // staging sized for a full batch of the widest leaf, capped so the block fits the default 48 KB
      const int fixed_bytes = LINEAR_GRAM_BLOCK * static_cast<int>(sizeof(double)) + 32 * static_cast<int>(sizeof(int));
      const int stage_bytes = std::min(48 * 1024 - fixed_bytes,
        LINEAR_GRAM_BLOCK * (static_cast<int>(sizeof(float)) * max_row_stride + 4 * static_cast<int>(sizeof(int))));
      CHECK_GE(stage_bytes, static_cast<int>(sizeof(float)) * max_row_stride + 4 * static_cast<int>(sizeof(int)));
      CalcLinearGramChunkKernel<<<num_chunk_blocks, LINEAR_GRAM_BLOCK, fixed_bytes + stage_bytes>>>(
        cuda_linear_meta_.RawData(), cuda_linear_chunks_.RawData(), cuda_indices,
        cuda_raw_data_.RawData(), num_data_, gradients, hessians, cuda_linear_feat_col_.RawData(), stage_bytes,
        cuda_linear_partial_.RawData(), cuda_linear_chunk_count_.RawData());
    }
    const dim3 grid((std::max(max_entries, 1) + LINEAR_GRAM_BLOCK - 1) / LINEAR_GRAM_BLOCK, num_leaves);
    CalcLinearGramFinalKernel<<<grid, LINEAR_GRAM_BLOCK>>>(
      cuda_linear_meta_.RawData(), cuda_linear_partial_.RawData(), cuda_linear_chunk_count_.RawData(),
      cuda_linear_gram_.RawData(), cuda_linear_nonzero_.RawData());
  }
#ifdef USE_NCCL
  if (nccl_communicator_ != nullptr) {
    NCCLGroupStart();
    if (total_gram > 0) {
      NCCLAllReduce<double>(cuda_linear_gram_.RawDataReadOnly(), cuda_linear_gram_.RawData(),
                            static_cast<size_t>(total_gram), ncclFloat64, ncclSum, nccl_communicator_, nullptr);
    }
    if (num_leaves > 0) {
      NCCLAllReduce<int32_t>(cuda_linear_nonzero_.RawDataReadOnly(), cuda_linear_nonzero_.RawData(),
                             static_cast<size_t>(num_leaves), ncclInt32, ncclSum, nccl_communicator_, nullptr);
    }
    NCCLGroupEnd();
  }
#endif
  gram->resize(std::max(total_gram, 1));
  CopyFromCUDADeviceToHost<double>(gram->data(), cuda_linear_gram_.RawData(), total_gram, __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<int>(leaf_nonzero->data(), cuda_linear_nonzero_.RawData(), num_leaves,
                                __FILE__, __LINE__);
}

void CUDASingleGPUTreeLearner::LaunchLinearAddScoreKernel(
    const int* cuda_data_index_to_leaf_index, const double* cuda_leaf_const,
    const double* cuda_leaf_coeff, const int* cuda_leaf_coeff_offset, const int* cuda_leaf_coeff_col,
    const int* leaf_num_coeff, const double* cuda_leaf_output, double* score) const {
  const data_size_t num_score_data = cuda_data_partition_->root_num_data();
  if (num_score_data <= 0) {
    return;
  }
  const int block = 256;
  const int grid = (num_score_data + block - 1) / block;
  if (cuda_data_partition_->use_bagging()) {
    LinearAddScoreKernel<true><<<grid, block>>>(
      num_score_data, cuda_data_partition_->cuda_data_indices(),
      cuda_data_index_to_leaf_index, cuda_raw_data_.RawData(), num_data_,
      cuda_leaf_const, cuda_leaf_coeff, cuda_leaf_coeff_offset, cuda_leaf_coeff_col,
      leaf_num_coeff, cuda_leaf_output, score);
  } else {
    LinearAddScoreKernel<false><<<grid, block>>>(
      num_score_data, nullptr,
      cuda_data_index_to_leaf_index, cuda_raw_data_.RawData(), num_data_,
      cuda_leaf_const, cuda_leaf_coeff, cuda_leaf_coeff_offset, cuda_leaf_coeff_col,
      leaf_num_coeff, cuda_leaf_output, score);
  }
  SynchronizeCUDADevice(__FILE__, __LINE__);
}

}  // namespace Falcata

#endif  // USE_CUDA

// Still CUDA-only: CMakeLists.txt compiles this file only for USE_CUDA builds,
// so the NCCL code below is never built without it.
namespace Falcata {

// ---- NCCL compacted histogram reduce -------------------------------------
// With feature_fraction < 1 the per-leaf histogram still spans EVERY feature's
// bins, but only the sampled features' bins are ever read. All-reducing the
// whole array therefore ships (1 - feature_fraction) of the message for
// nothing -- 90% of it at numerai's feature_fraction=0.1. These two kernels
// pack the readable bins into a contiguous staging buffer so one collective
// moves only the live data, and unpack afterwards.

__global__ void NCCLGatherBinsKernel(const hist_t* __restrict__ hist,
                                     const int* __restrict__ idx,
                                     double* __restrict__ out,
                                     const int num_bins) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_bins) return;
  const int bin = idx[i];
  out[2 * i] = hist[2 * bin];
  out[2 * i + 1] = hist[2 * bin + 1];
}

__global__ void NCCLScatterBinsKernel(const double* __restrict__ in,
                                      const int* __restrict__ idx,
                                      hist_t* __restrict__ hist,
                                      const int num_bins) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_bins) return;
  const int bin = idx[i];
  hist[2 * bin] = in[2 * i];
  hist[2 * bin + 1] = in[2 * i + 1];
}

__global__ void NCCLGatherBinsFP32Kernel(const float* __restrict__ hist,
                                         const int* __restrict__ idx,
                                         float* __restrict__ out,
                                         const int num_bins) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_bins) return;
  const int bin = idx[i];
  out[2 * i] = hist[2 * bin];
  out[2 * i + 1] = hist[2 * bin + 1];
}

__global__ void NCCLScatterBinsFP32Kernel(const float* __restrict__ in,
                                          const int* __restrict__ idx,
                                          float* __restrict__ hist,
                                          const int num_bins) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_bins) return;
  const int bin = idx[i];
  hist[2 * bin] = in[2 * i];
  hist[2 * bin + 1] = in[2 * i + 1];
}

void CUDASingleGPUTreeLearner::LaunchNCCLGatherBins(const hist_t* hist, double* out,
                                                    int num_bins, cudaStream_t stream) {
  const int block = 256;
  const int grid = (num_bins + block - 1) / block;
  NCCLGatherBinsKernel<<<grid, block, 0, stream>>>(
      hist, cuda_nccl_reduce_bin_idx_.RawData(), out, num_bins);
}

void CUDASingleGPUTreeLearner::LaunchNCCLScatterBins(const double* in, hist_t* hist,
                                                     int num_bins, cudaStream_t stream) {
  const int block = 256;
  const int grid = (num_bins + block - 1) / block;
  NCCLScatterBinsKernel<<<grid, block, 0, stream>>>(
      in, cuda_nccl_reduce_bin_idx_.RawData(), hist, num_bins);
}

void CUDASingleGPUTreeLearner::LaunchNCCLGatherBinsFP32(const float* hist, float* out,
                                                        int num_bins, cudaStream_t stream) {
  const int block = 256;
  const int grid = (num_bins + block - 1) / block;
  NCCLGatherBinsFP32Kernel<<<grid, block, 0, stream>>>(
      hist, cuda_nccl_reduce_bin_idx_.RawData(), out, num_bins);
}

void CUDASingleGPUTreeLearner::LaunchNCCLScatterBinsFP32(const float* in, float* hist,
                                                         int num_bins, cudaStream_t stream) {
  const int block = 256;
  const int grid = (num_bins + block - 1) / block;
  NCCLScatterBinsFP32Kernel<<<grid, block, 0, stream>>>(
      in, cuda_nccl_reduce_bin_idx_.RawData(), hist, num_bins);
}

}  // namespace Falcata

namespace Falcata {

// ---- level-batched NCCL histogram reduce ---------------------------------
// The classic path all-reduces ONE leaf histogram per split, so a 255-leaf
// tree pays ~254 collectives. Measured on 2x RTX 3090 that is ~190 us of
// latency each and dominates everything else -- shrinking the messages (the
// colsample-aware compaction) removed only ~20 ms of ~68 ms. Reducing a whole
// LEVEL in one collective attacks the term that actually binds.
//
// Valid pairs (construct_valid == 1, which is identical across all ranks since
// it is gated on global leaf counts and global hessian sums) are compacted via
// valid_pairs (nullptr when every pair is valid) into a contiguous staging
// buffer (optionally through the per-tree used-bin index), reduced once, and
// scattered back. Grid is (bins, valid_pairs). Histogram locations come from
// the pair descriptors' smaller_struct->hist_in_leaf -- written by the batched
// apply, and the same pointer the construct kernel writes through -- because
// the level flow does not maintain the host leaf_to_hist_index_map_.

__device__ __forceinline__ bool NCCLPairGatherZero(const CUDAHybridPairDescriptor* descs,
                                                   const int pair,
                                                   const CUDADeviceLevelState* dls) {
  if (dls != nullptr && pair >= dls->live_pairs) {
    return true;
  }
  const CUDAHybridPairDescriptor& d = descs[pair];
  return !d.construct_valid || d.smaller_struct->num_data_in_leaf <= 0;
}

__device__ __forceinline__ bool NCCLPairScatterSkip(const CUDAHybridPairDescriptor* descs,
                                                    const int pair,
                                                    const CUDADeviceLevelState* dls) {
  if (dls != nullptr && pair >= dls->live_pairs) {
    return true;
  }
  return !descs[pair].construct_valid;
}

__global__ void NCCLGatherLevelKernel(const CUDAHybridPairDescriptor* __restrict__ descs,
                                      const int* __restrict__ valid_pairs,
                                      const int* __restrict__ idx,
                                      double* __restrict__ out,
                                      const int num_bins,
                                      const CUDADeviceLevelState* __restrict__ dls) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_bins) return;
  const int slot = blockIdx.y;
  const int pair = (valid_pairs == nullptr) ? slot : valid_pairs[slot];
  double* dst = out + static_cast<size_t>(slot) * num_bins * 2;
  if (NCCLPairGatherZero(descs, pair, dls)) {
    dst[2 * i] = 0.0;
    dst[2 * i + 1] = 0.0;
    return;
  }
  const hist_t* hist = descs[pair].smaller_struct->hist_in_leaf;
  const int bin = (idx == nullptr) ? i : idx[i];
  dst[2 * i] = hist[2 * bin];
  dst[2 * i + 1] = hist[2 * bin + 1];
}

__global__ void NCCLScatterLevelKernel(const double* __restrict__ in,
                                       const int* __restrict__ valid_pairs,
                                       const int* __restrict__ idx,
                                       const CUDAHybridPairDescriptor* __restrict__ descs,
                                       const int num_bins,
                                       const CUDADeviceLevelState* __restrict__ dls) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_bins) return;
  const int slot = blockIdx.y;
  const int pair = (valid_pairs == nullptr) ? slot : valid_pairs[slot];
  if (NCCLPairScatterSkip(descs, pair, dls)) return;
  hist_t* hist = descs[pair].smaller_struct->hist_in_leaf;
  const int bin = (idx == nullptr) ? i : idx[i];
  const double* src = in + static_cast<size_t>(slot) * num_bins * 2;
  hist[2 * bin] = src[2 * i];
  hist[2 * bin + 1] = src[2 * i + 1];
}

__global__ void NCCLGatherLevelFP32Kernel(const CUDAHybridPairDescriptor* __restrict__ descs,
                                          const int* __restrict__ valid_pairs,
                                          const int* __restrict__ idx,
                                          float* __restrict__ out,
                                          const int num_bins,
                                          const CUDADeviceLevelState* __restrict__ dls) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_bins) return;
  const int slot = blockIdx.y;
  const int pair = (valid_pairs == nullptr) ? slot : valid_pairs[slot];
  float* dst = out + static_cast<size_t>(slot) * num_bins * 2;
  if (NCCLPairGatherZero(descs, pair, dls)) {
    dst[2 * i] = 0.0f;
    dst[2 * i + 1] = 0.0f;
    return;
  }
  const float* hist = reinterpret_cast<const float*>(descs[pair].smaller_struct->hist_in_leaf);
  const int bin = (idx == nullptr) ? i : idx[i];
  dst[2 * i] = hist[2 * bin];
  dst[2 * i + 1] = hist[2 * bin + 1];
}

__global__ void NCCLScatterLevelFP32Kernel(const float* __restrict__ in,
                                           const int* __restrict__ valid_pairs,
                                           const int* __restrict__ idx,
                                           const CUDAHybridPairDescriptor* __restrict__ descs,
                                           const int num_bins,
                                           const CUDADeviceLevelState* __restrict__ dls) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_bins) return;
  const int slot = blockIdx.y;
  const int pair = (valid_pairs == nullptr) ? slot : valid_pairs[slot];
  if (NCCLPairScatterSkip(descs, pair, dls)) return;
  float* hist = reinterpret_cast<float*>(descs[pair].smaller_struct->hist_in_leaf);
  const int bin = (idx == nullptr) ? i : idx[i];
  const float* src = in + static_cast<size_t>(slot) * num_bins * 2;
  hist[2 * bin] = src[2 * i];
  hist[2 * bin + 1] = src[2 * i + 1];
}

void CUDASingleGPUTreeLearner::LaunchNCCLGatherLevel(const CUDAHybridPairDescriptor* descs,
                                                     const int* valid_pairs,
                                                     const int* idx,
                                                     double* out, int num_bins, int num_valid_pairs,
                                                     cudaStream_t stream,
                                                     const CUDADeviceLevelState* dls) {
  if (num_bins <= 0 || num_valid_pairs <= 0) return;
  const int block = 256;
  dim3 grid((num_bins + block - 1) / block, num_valid_pairs);
  NCCLGatherLevelKernel<<<grid, block, 0, stream>>>(descs, valid_pairs, idx, out, num_bins, dls);
}

void CUDASingleGPUTreeLearner::LaunchNCCLScatterLevel(const double* in, const int* valid_pairs,
                                                      const int* idx,
                                                      const CUDAHybridPairDescriptor* descs,
                                                      int num_bins,
                                                      int num_valid_pairs, cudaStream_t stream,
                                                      const CUDADeviceLevelState* dls) {
  if (num_bins <= 0 || num_valid_pairs <= 0) return;
  const int block = 256;
  dim3 grid((num_bins + block - 1) / block, num_valid_pairs);
  NCCLScatterLevelKernel<<<grid, block, 0, stream>>>(in, valid_pairs, idx, descs, num_bins, dls);
}

void CUDASingleGPUTreeLearner::LaunchNCCLGatherLevelFP32(const CUDAHybridPairDescriptor* descs,
                                                         const int* valid_pairs,
                                                         const int* idx,
                                                         float* out, int num_bins, int num_valid_pairs,
                                                         cudaStream_t stream,
                                                         const CUDADeviceLevelState* dls) {
  if (num_bins <= 0 || num_valid_pairs <= 0) return;
  const int block = 256;
  dim3 grid((num_bins + block - 1) / block, num_valid_pairs);
  NCCLGatherLevelFP32Kernel<<<grid, block, 0, stream>>>(descs, valid_pairs, idx, out, num_bins, dls);
}

void CUDASingleGPUTreeLearner::LaunchNCCLScatterLevelFP32(const float* in, const int* valid_pairs,
                                                          const int* idx,
                                                          const CUDAHybridPairDescriptor* descs,
                                                          int num_bins,
                                                          int num_valid_pairs, cudaStream_t stream,
                                                          const CUDADeviceLevelState* dls) {
  if (num_bins <= 0 || num_valid_pairs <= 0) return;
  const int block = 256;
  dim3 grid((num_bins + block - 1) / block, num_valid_pairs);
  NCCLScatterLevelFP32Kernel<<<grid, block, 0, stream>>>(in, valid_pairs, idx, descs, num_bins, dls);
}

// ---- quantized level reduce ------------------------------------------------
// Integer histograms: 16-bit mode packs (int16 grad << 16 | uint16 hess) into
// one int32 per bin, 32-bit mode packs (int32 grad << 32 | uint32 hess) into
// one int64 per bin; the per-pair width is desc->smaller_num_bits (from the
// GLOBAL count table under NCCL, so every rank picks the same lane format AND
// the summed global histogram fits the width).
//
// When ALL valid pairs in the level have smaller_num_bits <= 16 (chosen under
// global N * bins < 65536 sizing):
//   - Two's-complement int32 addition across ranks is associative and
//     commutative mod 2^32, so ncclInt32 ncclSum over packed
//     (grad16 << 16) | hess16 matches single-GPU packed 32-bit atomicAdd
//     accumulation bit-for-bit (4 bytes/bin, 2x less bandwidth than ncclInt64).
//
// When any valid pair has smaller_num_bits == 32:
//   - Gather widens 16-bit pairs into int64 (grad32, hess32) lanes so one ncclInt64
//     collective serves the entire level (8 bytes/bin, exact sums).

__global__ void NCCLGatherLevelQuantKernel(const CUDAHybridPairDescriptor* __restrict__ descs,
                                           const int* __restrict__ valid_pairs,
                                           const int* __restrict__ idx,
                                           int64_t* __restrict__ out,
                                           const int num_bins,
                                           const CUDADeviceLevelState* __restrict__ dls) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_bins) return;
  const int slot = blockIdx.y;
  const int pair = (valid_pairs == nullptr) ? slot : valid_pairs[slot];
  int64_t* dst = out + static_cast<size_t>(slot) * num_bins;
  if (NCCLPairGatherZero(descs, pair, dls)) {
    dst[i] = 0;
    return;
  }
  const int bin = (idx == nullptr) ? i : idx[i];
  const hist_t* hist = descs[pair].smaller_struct->hist_in_leaf;
  if (descs[pair].smaller_num_bits <= 16) {
    const int32_t v = reinterpret_cast<const int32_t*>(hist)[bin];
    dst[i] = (static_cast<int64_t>(static_cast<int16_t>(v >> 16)) << 32) |
             static_cast<int64_t>(static_cast<uint32_t>(v & 0x0000ffff));
  } else {
    dst[i] = reinterpret_cast<const int64_t*>(hist)[bin];
  }
}

__global__ void NCCLScatterLevelQuantKernel(const int64_t* __restrict__ in,
                                            const int* __restrict__ valid_pairs,
                                            const int* __restrict__ idx,
                                            const CUDAHybridPairDescriptor* __restrict__ descs,
                                            const int num_bins,
                                            const CUDADeviceLevelState* __restrict__ dls) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_bins) return;
  const int slot = blockIdx.y;
  const int pair = (valid_pairs == nullptr) ? slot : valid_pairs[slot];
  if (NCCLPairScatterSkip(descs, pair, dls)) return;
  const int bin = (idx == nullptr) ? i : idx[i];
  hist_t* hist = descs[pair].smaller_struct->hist_in_leaf;
  const int64_t lane = in[static_cast<size_t>(slot) * num_bins + i];
  if (descs[pair].smaller_num_bits <= 16) {
    const int32_t grad = static_cast<int32_t>(lane >> 32);
    const int32_t hess = static_cast<int32_t>(lane & 0x00000000ffffffff);
    reinterpret_cast<int32_t*>(hist)[bin] =
        (static_cast<int32_t>(static_cast<uint32_t>(grad) << 16)) |
        (hess & 0x0000ffff);
  } else {
    reinterpret_cast<int64_t*>(hist)[bin] = lane;
  }
}

__global__ void NCCLGatherLevelQuant16Kernel(const CUDAHybridPairDescriptor* __restrict__ descs,
                                             const int* __restrict__ valid_pairs,
                                             const int* __restrict__ idx,
                                             int32_t* __restrict__ out,
                                             const int num_bins,
                                             const CUDADeviceLevelState* __restrict__ dls) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_bins) return;
  const int slot = blockIdx.y;
  const int pair = (valid_pairs == nullptr) ? slot : valid_pairs[slot];
  int32_t* dst = out + static_cast<size_t>(slot) * num_bins;
  if (NCCLPairGatherZero(descs, pair, dls)) {
    dst[i] = 0;
    return;
  }
  const int bin = (idx == nullptr) ? i : idx[i];
  const int32_t* hist = reinterpret_cast<const int32_t*>(descs[pair].smaller_struct->hist_in_leaf);
  dst[i] = hist[bin];
}

__global__ void NCCLScatterLevelQuant16Kernel(const int32_t* __restrict__ in,
                                              const int* __restrict__ valid_pairs,
                                              const int* __restrict__ idx,
                                              const CUDAHybridPairDescriptor* __restrict__ descs,
                                              const int num_bins,
                                              const CUDADeviceLevelState* __restrict__ dls) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_bins) return;
  const int slot = blockIdx.y;
  const int pair = (valid_pairs == nullptr) ? slot : valid_pairs[slot];
  if (NCCLPairScatterSkip(descs, pair, dls)) return;
  const int bin = (idx == nullptr) ? i : idx[i];
  int32_t* hist = reinterpret_cast<int32_t*>(descs[pair].smaller_struct->hist_in_leaf);
  hist[bin] = in[static_cast<size_t>(slot) * num_bins + i];
}

void CUDASingleGPUTreeLearner::LaunchNCCLGatherLevelQuant(const CUDAHybridPairDescriptor* descs,
                                                          const int* valid_pairs,
                                                          const int* idx, int64_t* out,
                                                          int num_bins, int num_valid_pairs,
                                                          cudaStream_t stream,
                                                          const CUDADeviceLevelState* dls) {
  if (num_bins <= 0 || num_valid_pairs <= 0) return;
  const int block = 256;
  dim3 grid((num_bins + block - 1) / block, num_valid_pairs);
  NCCLGatherLevelQuantKernel<<<grid, block, 0, stream>>>(descs, valid_pairs, idx, out, num_bins, dls);
}

void CUDASingleGPUTreeLearner::LaunchNCCLScatterLevelQuant(const int64_t* in,
                                                           const int* valid_pairs,
                                                           const int* idx,
                                                           const CUDAHybridPairDescriptor* descs,
                                                           int num_bins, int num_valid_pairs,
                                                           cudaStream_t stream,
                                                           const CUDADeviceLevelState* dls) {
  if (num_bins <= 0 || num_valid_pairs <= 0) return;
  const int block = 256;
  dim3 grid((num_bins + block - 1) / block, num_valid_pairs);
  NCCLScatterLevelQuantKernel<<<grid, block, 0, stream>>>(in, valid_pairs, idx, descs, num_bins, dls);
}

void CUDASingleGPUTreeLearner::LaunchNCCLGatherLevelQuant16(const CUDAHybridPairDescriptor* descs,
                                                            const int* valid_pairs,
                                                            const int* idx, int32_t* out,
                                                            int num_bins, int num_valid_pairs,
                                                            cudaStream_t stream,
                                                            const CUDADeviceLevelState* dls) {
  if (num_bins <= 0 || num_valid_pairs <= 0) return;
  const int block = 256;
  dim3 grid((num_bins + block - 1) / block, num_valid_pairs);
  NCCLGatherLevelQuant16Kernel<<<grid, block, 0, stream>>>(descs, valid_pairs, idx, out, num_bins, dls);
}

void CUDASingleGPUTreeLearner::LaunchNCCLScatterLevelQuant16(const int32_t* in,
                                                             const int* valid_pairs,
                                                             const int* idx,
                                                             const CUDAHybridPairDescriptor* descs,
                                                             int num_bins, int num_valid_pairs,
                                                             cudaStream_t stream,
                                                             const CUDADeviceLevelState* dls) {
  if (num_bins <= 0 || num_valid_pairs <= 0) return;
  const int block = 256;
  dim3 grid((num_bins + block - 1) / block, num_valid_pairs);
  NCCLScatterLevelQuant16Kernel<<<grid, block, 0, stream>>>(in, valid_pairs, idx, descs, num_bins, dls);
}

// ---- ReduceScatter gather/scatter (layout: [dest_rank][slot][bin]) ----------

__global__ void NCCLGatherLevelRSKernel(const CUDAHybridPairDescriptor* __restrict__ descs,
                                        const int* __restrict__ valid_pairs,
                                        const int* __restrict__ gather_idx,
                                        double* __restrict__ out,
                                        const int slice_bins,
                                        const int num_slots,
                                        const CUDADeviceLevelState* __restrict__ dls) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= slice_bins) return;
  const int slot = blockIdx.y;
  const int r = blockIdx.z;
  const int pair = (valid_pairs == nullptr) ? slot : valid_pairs[slot];
  const size_t pos = (static_cast<size_t>(r) * num_slots + slot) * slice_bins + i;
  const int bin = gather_idx[static_cast<size_t>(r) * slice_bins + i];
  if (bin < 0 || NCCLPairGatherZero(descs, pair, dls)) {
    out[2 * pos] = 0.0;
    out[2 * pos + 1] = 0.0;
    return;
  }
  const hist_t* hist = descs[pair].smaller_struct->hist_in_leaf;
  out[2 * pos] = hist[2 * bin];
  out[2 * pos + 1] = hist[2 * bin + 1];
}

__global__ void NCCLScatterLevelRSKernel(const double* __restrict__ in,
                                         const int* __restrict__ valid_pairs,
                                         const int* __restrict__ my_idx,
                                         const CUDAHybridPairDescriptor* __restrict__ descs,
                                         const int slice_bins,
                                         const int my_bins,
                                         const CUDADeviceLevelState* __restrict__ dls) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= my_bins) return;
  const int slot = blockIdx.y;
  const int pair = (valid_pairs == nullptr) ? slot : valid_pairs[slot];
  if (NCCLPairScatterSkip(descs, pair, dls)) return;
  const int bin = my_idx[i];
  if (bin < 0) return;
  hist_t* hist = descs[pair].smaller_struct->hist_in_leaf;
  const size_t pos = static_cast<size_t>(slot) * slice_bins + i;
  hist[2 * bin] = in[2 * pos];
  hist[2 * bin + 1] = in[2 * pos + 1];
}

__global__ void NCCLGatherLevelRSFP32Kernel(const CUDAHybridPairDescriptor* __restrict__ descs,
                                            const int* __restrict__ valid_pairs,
                                            const int* __restrict__ gather_idx,
                                            float* __restrict__ out,
                                            const int slice_bins,
                                            const int num_slots,
                                            const CUDADeviceLevelState* __restrict__ dls) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= slice_bins) return;
  const int slot = blockIdx.y;
  const int r = blockIdx.z;
  const int pair = (valid_pairs == nullptr) ? slot : valid_pairs[slot];
  const size_t pos = (static_cast<size_t>(r) * num_slots + slot) * slice_bins + i;
  const int bin = gather_idx[static_cast<size_t>(r) * slice_bins + i];
  if (bin < 0 || NCCLPairGatherZero(descs, pair, dls)) {
    out[2 * pos] = 0.0f;
    out[2 * pos + 1] = 0.0f;
    return;
  }
  const float* hist = reinterpret_cast<const float*>(descs[pair].smaller_struct->hist_in_leaf);
  out[2 * pos] = hist[2 * bin];
  out[2 * pos + 1] = hist[2 * bin + 1];
}

__global__ void NCCLScatterLevelRSFP32Kernel(const float* __restrict__ in,
                                             const int* __restrict__ valid_pairs,
                                             const int* __restrict__ my_idx,
                                             const CUDAHybridPairDescriptor* __restrict__ descs,
                                             const int slice_bins,
                                             const int my_bins,
                                             const CUDADeviceLevelState* __restrict__ dls) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= my_bins) return;
  const int slot = blockIdx.y;
  const int pair = (valid_pairs == nullptr) ? slot : valid_pairs[slot];
  if (NCCLPairScatterSkip(descs, pair, dls)) return;
  const int bin = my_idx[i];
  if (bin < 0) return;
  float* hist = reinterpret_cast<float*>(descs[pair].smaller_struct->hist_in_leaf);
  const size_t pos = static_cast<size_t>(slot) * slice_bins + i;
  hist[2 * bin] = in[2 * pos];
  hist[2 * bin + 1] = in[2 * pos + 1];
}

__global__ void NCCLGatherLevelRSQuantKernel(const CUDAHybridPairDescriptor* __restrict__ descs,
                                             const int* __restrict__ valid_pairs,
                                             const int* __restrict__ gather_idx,
                                             int64_t* __restrict__ out,
                                             const int slice_bins,
                                             const int num_slots,
                                             const CUDADeviceLevelState* __restrict__ dls) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= slice_bins) return;
  const int slot = blockIdx.y;
  const int r = blockIdx.z;
  const int pair = (valid_pairs == nullptr) ? slot : valid_pairs[slot];
  const size_t pos = (static_cast<size_t>(r) * num_slots + slot) * slice_bins + i;
  const int bin = gather_idx[static_cast<size_t>(r) * slice_bins + i];
  if (bin < 0 || NCCLPairGatherZero(descs, pair, dls)) {
    out[pos] = 0;
    return;
  }
  const hist_t* hist = descs[pair].smaller_struct->hist_in_leaf;
  if (descs[pair].smaller_num_bits <= 16) {
    const int32_t v = reinterpret_cast<const int32_t*>(hist)[bin];
    out[pos] = (static_cast<int64_t>(static_cast<int16_t>(v >> 16)) << 32) |
               static_cast<int64_t>(static_cast<uint32_t>(v & 0x0000ffff));
  } else {
    out[pos] = reinterpret_cast<const int64_t*>(hist)[bin];
  }
}

__global__ void NCCLScatterLevelRSQuantKernel(const int64_t* __restrict__ in,
                                              const int* __restrict__ valid_pairs,
                                              const int* __restrict__ my_idx,
                                              const CUDAHybridPairDescriptor* __restrict__ descs,
                                              const int slice_bins,
                                              const int my_bins,
                                              const CUDADeviceLevelState* __restrict__ dls) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= my_bins) return;
  const int slot = blockIdx.y;
  const int pair = (valid_pairs == nullptr) ? slot : valid_pairs[slot];
  if (NCCLPairScatterSkip(descs, pair, dls)) return;
  const int bin = my_idx[i];
  if (bin < 0) return;
  hist_t* hist = descs[pair].smaller_struct->hist_in_leaf;
  const int64_t lane = in[static_cast<size_t>(slot) * slice_bins + i];
  if (descs[pair].smaller_num_bits <= 16) {
    const int32_t grad = static_cast<int32_t>(lane >> 32);
    const int32_t hess = static_cast<int32_t>(lane & 0x00000000ffffffff);
    reinterpret_cast<int32_t*>(hist)[bin] =
        (static_cast<int32_t>(static_cast<uint32_t>(grad) << 16)) |
        (hess & 0x0000ffff);
  } else {
    reinterpret_cast<int64_t*>(hist)[bin] = lane;
  }
}

__global__ void NCCLGatherLevelRSQuant16Kernel(const CUDAHybridPairDescriptor* __restrict__ descs,
                                               const int* __restrict__ valid_pairs,
                                               const int* __restrict__ gather_idx,
                                               int32_t* __restrict__ out,
                                               const int slice_bins,
                                               const int num_slots,
                                               const CUDADeviceLevelState* __restrict__ dls) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= slice_bins) return;
  const int slot = blockIdx.y;
  const int r = blockIdx.z;
  const int pair = (valid_pairs == nullptr) ? slot : valid_pairs[slot];
  const size_t pos = (static_cast<size_t>(r) * num_slots + slot) * slice_bins + i;
  const int bin = gather_idx[static_cast<size_t>(r) * slice_bins + i];
  if (bin < 0 || NCCLPairGatherZero(descs, pair, dls)) {
    out[pos] = 0;
    return;
  }
  const int32_t* hist = reinterpret_cast<const int32_t*>(descs[pair].smaller_struct->hist_in_leaf);
  out[pos] = hist[bin];
}

__global__ void NCCLScatterLevelRSQuant16Kernel(const int32_t* __restrict__ in,
                                                const int* __restrict__ valid_pairs,
                                                const int* __restrict__ my_idx,
                                                const CUDAHybridPairDescriptor* __restrict__ descs,
                                                const int slice_bins,
                                                const int my_bins,
                                                const CUDADeviceLevelState* __restrict__ dls) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= my_bins) return;
  const int slot = blockIdx.y;
  const int pair = (valid_pairs == nullptr) ? slot : valid_pairs[slot];
  if (NCCLPairScatterSkip(descs, pair, dls)) return;
  const int bin = my_idx[i];
  if (bin < 0) return;
  int32_t* hist = reinterpret_cast<int32_t*>(descs[pair].smaller_struct->hist_in_leaf);
  hist[bin] = in[static_cast<size_t>(slot) * slice_bins + i];
}

void CUDASingleGPUTreeLearner::LaunchNCCLGatherLevelRS(const CUDAHybridPairDescriptor* descs,
                                                       const int* valid_pairs,
                                                       const int* gather_idx,
                                                       double* out, int slice_bins, int num_slots,
                                                       int num_ranks, cudaStream_t stream,
                                                       const CUDADeviceLevelState* dls) {
  if (slice_bins <= 0 || num_slots <= 0 || num_ranks <= 0) return;
  const int block = 256;
  dim3 grid((slice_bins + block - 1) / block, num_slots, num_ranks);
  NCCLGatherLevelRSKernel<<<grid, block, 0, stream>>>(
      descs, valid_pairs, gather_idx, out, slice_bins, num_slots, dls);
}

void CUDASingleGPUTreeLearner::LaunchNCCLScatterLevelRS(const double* in, const int* valid_pairs,
                                                        const int* my_idx,
                                                        const CUDAHybridPairDescriptor* descs,
                                                        int slice_bins, int my_bins, int num_slots,
                                                        cudaStream_t stream,
                                                        const CUDADeviceLevelState* dls) {
  if (my_bins <= 0 || num_slots <= 0) return;
  const int block = 256;
  dim3 grid((my_bins + block - 1) / block, num_slots);
  NCCLScatterLevelRSKernel<<<grid, block, 0, stream>>>(
      in, valid_pairs, my_idx, descs, slice_bins, my_bins, dls);
}

void CUDASingleGPUTreeLearner::LaunchNCCLGatherLevelRSFP32(const CUDAHybridPairDescriptor* descs,
                                                           const int* valid_pairs,
                                                           const int* gather_idx,
                                                           float* out, int slice_bins, int num_slots,
                                                           int num_ranks, cudaStream_t stream,
                                                           const CUDADeviceLevelState* dls) {
  if (slice_bins <= 0 || num_slots <= 0 || num_ranks <= 0) return;
  const int block = 256;
  dim3 grid((slice_bins + block - 1) / block, num_slots, num_ranks);
  NCCLGatherLevelRSFP32Kernel<<<grid, block, 0, stream>>>(
      descs, valid_pairs, gather_idx, out, slice_bins, num_slots, dls);
}

void CUDASingleGPUTreeLearner::LaunchNCCLScatterLevelRSFP32(const float* in, const int* valid_pairs,
                                                            const int* my_idx,
                                                            const CUDAHybridPairDescriptor* descs,
                                                            int slice_bins, int my_bins, int num_slots,
                                                            cudaStream_t stream,
                                                            const CUDADeviceLevelState* dls) {
  if (my_bins <= 0 || num_slots <= 0) return;
  const int block = 256;
  dim3 grid((my_bins + block - 1) / block, num_slots);
  NCCLScatterLevelRSFP32Kernel<<<grid, block, 0, stream>>>(
      in, valid_pairs, my_idx, descs, slice_bins, my_bins, dls);
}

void CUDASingleGPUTreeLearner::LaunchNCCLGatherLevelRSQuant(const CUDAHybridPairDescriptor* descs,
                                                            const int* valid_pairs,
                                                            const int* gather_idx,
                                                            int64_t* out, int slice_bins, int num_slots,
                                                            int num_ranks, cudaStream_t stream,
                                                            const CUDADeviceLevelState* dls) {
  if (slice_bins <= 0 || num_slots <= 0 || num_ranks <= 0) return;
  const int block = 256;
  dim3 grid((slice_bins + block - 1) / block, num_slots, num_ranks);
  NCCLGatherLevelRSQuantKernel<<<grid, block, 0, stream>>>(
      descs, valid_pairs, gather_idx, out, slice_bins, num_slots, dls);
}

void CUDASingleGPUTreeLearner::LaunchNCCLScatterLevelRSQuant(const int64_t* in, const int* valid_pairs,
                                                             const int* my_idx,
                                                             const CUDAHybridPairDescriptor* descs,
                                                             int slice_bins, int my_bins, int num_slots,
                                                             cudaStream_t stream,
                                                             const CUDADeviceLevelState* dls) {
  if (my_bins <= 0 || num_slots <= 0) return;
  const int block = 256;
  dim3 grid((my_bins + block - 1) / block, num_slots);
  NCCLScatterLevelRSQuantKernel<<<grid, block, 0, stream>>>(
      in, valid_pairs, my_idx, descs, slice_bins, my_bins, dls);
}

void CUDASingleGPUTreeLearner::LaunchNCCLGatherLevelRSQuant16(const CUDAHybridPairDescriptor* descs,
                                                              const int* valid_pairs,
                                                              const int* gather_idx,
                                                              int32_t* out, int slice_bins, int num_slots,
                                                              int num_ranks, cudaStream_t stream,
                                                              const CUDADeviceLevelState* dls) {
  if (slice_bins <= 0 || num_slots <= 0 || num_ranks <= 0) return;
  const int block = 256;
  dim3 grid((slice_bins + block - 1) / block, num_slots, num_ranks);
  NCCLGatherLevelRSQuant16Kernel<<<grid, block, 0, stream>>>(
      descs, valid_pairs, gather_idx, out, slice_bins, num_slots, dls);
}

void CUDASingleGPUTreeLearner::LaunchNCCLScatterLevelRSQuant16(const int32_t* in, const int* valid_pairs,
                                                               const int* my_idx,
                                                               const CUDAHybridPairDescriptor* descs,
                                                               int slice_bins, int my_bins, int num_slots,
                                                               cudaStream_t stream,
                                                               const CUDADeviceLevelState* dls) {
  if (my_bins <= 0 || num_slots <= 0) return;
  const int block = 256;
  dim3 grid((my_bins + block - 1) / block, num_slots);
  NCCLScatterLevelRSQuant16Kernel<<<grid, block, 0, stream>>>(
      in, valid_pairs, my_idx, descs, slice_bins, my_bins, dls);
}

// ---- Device-tree child-counts gather ---------------------------------------

__global__ void NCCLGatherLevelChildCountsKernel(const CUDAHybridApplyDescriptor* __restrict__ apply_descs,
                                                 const data_size_t* __restrict__ leaf_num_data,
                                                 const CUDADeviceLevelState* __restrict__ dls,
                                                 data_size_t* __restrict__ out_counts,
                                                 const int max_splits) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= max_splits) return;
  if (dls != nullptr && (dls->done != 0 || k >= dls->live_splits)) {
    out_counts[2 * k] = 0;
    out_counts[2 * k + 1] = 0;
    return;
  }
  const CUDAHybridApplyDescriptor& a = apply_descs[k];
  out_counts[2 * k] = leaf_num_data[a.left_leaf_index];
  out_counts[2 * k + 1] = leaf_num_data[a.right_leaf_index];
}

void CUDASingleGPUTreeLearner::LaunchNCCLGatherLevelChildCounts(
    const CUDAHybridApplyDescriptor* apply_descs,
    const data_size_t* leaf_num_data,
    const CUDADeviceLevelState* dls,
    data_size_t* out_counts,
    int max_splits,
    cudaStream_t stream) {
  if (max_splits <= 0) return;
  const int block = 128;
  const int grid = (max_splits + block - 1) / block;
  NCCLGatherLevelChildCountsKernel<<<grid, block, 0, stream>>>(
      apply_descs, leaf_num_data, dls, out_counts, max_splits);
}

// ---- Compact SplitInfo AllGather pack & deterministic merge ----------------

using CompactSplit = CUDASingleGPUTreeLearner::NCCLCompactSplitInfo;

__device__ __forceinline__ void PackOneSplitInfo(const CUDASplitInfo& src,
                                                 const int* __restrict__ inner_to_real_feature,
                                                 CompactSplit* dst) {
  dst->gain = src.gain;
  dst->left_sum_gradients = src.left_sum_gradients;
  dst->left_sum_hessians = src.left_sum_hessians;
  dst->left_sum_of_gradients_hessians = src.left_sum_of_gradients_hessians;
  dst->left_gain = src.left_gain;
  dst->left_value = src.left_value;
  dst->right_sum_gradients = src.right_sum_gradients;
  dst->right_sum_hessians = src.right_sum_hessians;
  dst->right_sum_of_gradients_hessians = src.right_sum_of_gradients_hessians;
  dst->right_gain = src.right_gain;
  dst->right_value = src.right_value;
  dst->leaf_index = src.leaf_index;
  dst->inner_feature_index = src.inner_feature_index;
  dst->real_feature_index = (inner_to_real_feature != nullptr && src.inner_feature_index >= 0)
                                ? inner_to_real_feature[src.inner_feature_index]
                                : src.inner_feature_index;
  dst->threshold = src.threshold;
  dst->left_count = src.left_count;
  dst->right_count = src.right_count;
  dst->is_valid = src.is_valid ? 1u : 0u;
  dst->default_left = src.default_left ? 1u : 0u;
  for (int i = 0; i < 6; ++i) dst->pad_[i] = 0u;
}

__device__ __forceinline__ void PackInvalidSplitInfo(CompactSplit* dst) {
  dst->gain = kMinScore;
  dst->left_sum_gradients = 0.0;
  dst->left_sum_hessians = 0.0;
  dst->left_sum_of_gradients_hessians = 0;
  dst->left_gain = 0.0;
  dst->left_value = 0.0;
  dst->right_sum_gradients = 0.0;
  dst->right_sum_hessians = 0.0;
  dst->right_sum_of_gradients_hessians = 0;
  dst->right_gain = 0.0;
  dst->right_value = 0.0;
  dst->leaf_index = -1;
  dst->inner_feature_index = -1;
  dst->real_feature_index = -1;
  dst->threshold = 0u;
  dst->left_count = 0;
  dst->right_count = 0;
  dst->is_valid = 0u;
  dst->default_left = 0u;
  for (int i = 0; i < 6; ++i) dst->pad_[i] = 0u;
}

__device__ __forceinline__ bool CompactSplitBeats(const CompactSplit& a, const CompactSplit& b) {
  if (!a.is_valid) return false;
  if (!b.is_valid) return true;
  if (a.gain != b.gain) return a.gain > b.gain;
  // Match CUDABestSplitFinder's canonical real-feature task priority order.
  if (a.real_feature_index != b.real_feature_index) {
    return a.real_feature_index < b.real_feature_index;
  }
  if (a.inner_feature_index != b.inner_feature_index) {
    return a.inner_feature_index < b.inner_feature_index;
  }
  return a.threshold < b.threshold;
}

__device__ __forceinline__ void UnpackOneSplitInfo(const CompactSplit& src, CUDASplitInfo* dst) {
  if (!src.is_valid) {
    dst->is_valid = false;
    dst->gain = kMinScore;
    return;
  }
  dst->is_valid = true;
  dst->leaf_index = src.leaf_index;
  dst->gain = src.gain;
  dst->inner_feature_index = src.inner_feature_index;
  dst->threshold = src.threshold;
  dst->default_left = (src.default_left != 0u);
  dst->left_sum_gradients = src.left_sum_gradients;
  dst->left_sum_hessians = src.left_sum_hessians;
  dst->left_sum_of_gradients_hessians = src.left_sum_of_gradients_hessians;
  dst->left_count = src.left_count;
  dst->left_gain = src.left_gain;
  dst->left_value = src.left_value;
  dst->right_sum_gradients = src.right_sum_gradients;
  dst->right_sum_hessians = src.right_sum_hessians;
  dst->right_sum_of_gradients_hessians = src.right_sum_of_gradients_hessians;
  dst->right_count = src.right_count;
  dst->right_gain = src.right_gain;
  dst->right_value = src.right_value;
  dst->num_cat_threshold = 0;
}

__global__ void NCCLPackLevelBestSplitsKernel(const CUDAHybridPairDescriptor* __restrict__ descs,
                                              const CUDADeviceLevelState* __restrict__ dls,
                                              const CUDASplitInfo* __restrict__ leaf_best_split_info,
                                              const int* __restrict__ inner_to_real_feature,
                                              CompactSplit* __restrict__ out_compact,
                                              const int num_pairs) {
  const int slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= 2 * num_pairs) return;
  const int pair = slot >> 1;
  const int is_larger = slot & 1;
  if (dls != nullptr && pair >= dls->live_pairs) {
    PackInvalidSplitInfo(out_compact + slot);
    return;
  }
  const int leaf = is_larger ? descs[pair].larger_leaf_index : descs[pair].smaller_leaf_index;
  if (leaf < 0) {
    PackInvalidSplitInfo(out_compact + slot);
    return;
  }
  PackOneSplitInfo(leaf_best_split_info[leaf], inner_to_real_feature, out_compact + slot);
}

__global__ void NCCLReduceLevelBestSplitsKernel(const CUDAHybridPairDescriptor* __restrict__ descs,
                                                const CUDADeviceLevelState* __restrict__ dls,
                                                const CompactSplit* __restrict__ gathered,
                                                const int num_ranks,
                                                const int num_pairs,
                                                CUDASplitInfo* __restrict__ leaf_best_split_info) {
  const int slot = blockIdx.x * blockDim.x + threadIdx.x;
  const int total_slots = 2 * num_pairs;
  if (slot >= total_slots) return;
  const int pair = slot >> 1;
  const int is_larger = slot & 1;
  if (dls != nullptr && pair >= dls->live_pairs) return;
  const int leaf = is_larger ? descs[pair].larger_leaf_index : descs[pair].smaller_leaf_index;
  if (leaf < 0) return;
  CompactSplit best = gathered[slot];
  for (int r = 1; r < num_ranks; ++r) {
    const CompactSplit cand = gathered[static_cast<size_t>(r) * total_slots + slot];
    if (CompactSplitBeats(cand, best)) {
      best = cand;
    }
  }
  UnpackOneSplitInfo(best, leaf_best_split_info + leaf);
}

__global__ void NCCLPackPairBestSplitsKernel(const int smaller_leaf,
                                             const int larger_leaf,
                                             const CUDASplitInfo* __restrict__ leaf_best_split_info,
                                             const int* __restrict__ inner_to_real_feature,
                                             CompactSplit* __restrict__ out_compact) {
  const int slot = threadIdx.x;
  if (slot >= 2) return;
  const int leaf = (slot == 0) ? smaller_leaf : larger_leaf;
  if (leaf < 0) {
    PackInvalidSplitInfo(out_compact + slot);
  } else {
    PackOneSplitInfo(leaf_best_split_info[leaf], inner_to_real_feature, out_compact + slot);
  }
}

__global__ void NCCLReducePairBestSplitsKernel(const int smaller_leaf,
                                               const int larger_leaf,
                                               const CompactSplit* __restrict__ gathered,
                                               const int num_ranks,
                                               CUDASplitInfo* __restrict__ leaf_best_split_info) {
  const int slot = threadIdx.x;
  if (slot >= 2) return;
  const int leaf = (slot == 0) ? smaller_leaf : larger_leaf;
  if (leaf < 0) return;
  CompactSplit best = gathered[slot];
  for (int r = 1; r < num_ranks; ++r) {
    const CompactSplit cand = gathered[static_cast<size_t>(r) * 2 + slot];
    if (CompactSplitBeats(cand, best)) {
      best = cand;
    }
  }
  UnpackOneSplitInfo(best, leaf_best_split_info + leaf);
}

void CUDASingleGPUTreeLearner::LaunchNCCLPackLevelBestSplits(
    const CUDAHybridPairDescriptor* descs,
    const CUDADeviceLevelState* dls,
    const CUDASplitInfo* leaf_best_split_info,
    const int* inner_to_real_feature,
    NCCLCompactSplitInfo* out_compact,
    int num_pairs,
    cudaStream_t stream) {
  if (num_pairs <= 0) return;
  const int total_slots = 2 * num_pairs;
  const int block = 128;
  const int grid = (total_slots + block - 1) / block;
  NCCLPackLevelBestSplitsKernel<<<grid, block, 0, stream>>>(
      descs, dls, leaf_best_split_info, inner_to_real_feature, out_compact, num_pairs);
}

void CUDASingleGPUTreeLearner::LaunchNCCLReduceLevelBestSplits(
    const CUDAHybridPairDescriptor* descs,
    const CUDADeviceLevelState* dls,
    const NCCLCompactSplitInfo* gathered_compact,
    int num_ranks,
    int num_pairs,
    CUDASplitInfo* leaf_best_split_info,
    cudaStream_t stream) {
  if (num_pairs <= 0 || num_ranks <= 0) return;
  const int total_slots = 2 * num_pairs;
  const int block = 128;
  const int grid = (total_slots + block - 1) / block;
  NCCLReduceLevelBestSplitsKernel<<<grid, block, 0, stream>>>(
      descs, dls, gathered_compact, num_ranks, num_pairs, leaf_best_split_info);
}

void CUDASingleGPUTreeLearner::LaunchNCCLPackPairBestSplits(
    int smaller_leaf, int larger_leaf,
    const CUDASplitInfo* leaf_best_split_info,
    const int* inner_to_real_feature,
    NCCLCompactSplitInfo* out_compact,
    cudaStream_t stream) {
  NCCLPackPairBestSplitsKernel<<<1, 32, 0, stream>>>(
      smaller_leaf, larger_leaf, leaf_best_split_info, inner_to_real_feature, out_compact);
}

void CUDASingleGPUTreeLearner::LaunchNCCLReducePairBestSplits(
    int smaller_leaf, int larger_leaf,
    const NCCLCompactSplitInfo* gathered_compact,
    int num_ranks,
    CUDASplitInfo* leaf_best_split_info,
    cudaStream_t stream) {
  if (num_ranks <= 0) return;
  NCCLReducePairBestSplitsKernel<<<1, 32, 0, stream>>>(
      smaller_leaf, larger_leaf, gathered_compact, num_ranks, leaf_best_split_info);
}


// ---- SketchBoost & multi-output vector-leaf kernels ----

// target_weights (normalized to sum 1) weight the mean; nullptr gives the plain mean.
__global__ void VectorMeanHessianKernel(const score_t* __restrict__ full_hessians,
                                        const double* __restrict__ target_weights,
                                        score_t* __restrict__ out_mean_hessian,
                                        const data_size_t num_data,
                                        const int num_targets) {
  const data_size_t row = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= num_data) {
    return;
  }
  const size_t stride = static_cast<size_t>(num_data);
  double sum_h = 0.0;
  for (int t = 0; t < num_targets; ++t) {
    const double h = static_cast<double>(full_hessians[static_cast<size_t>(t) * stride + static_cast<size_t>(row)]);
    sum_h += (target_weights == nullptr) ? h : target_weights[t] * h;
  }
  const double mean_h = (target_weights == nullptr) ? sum_h / static_cast<double>(num_targets) : sum_h;
  out_mean_hessian[row] =
      (sum_h > 0.0) ? static_cast<score_t>(fmax(static_cast<double>(kEpsilon), mean_h)) : static_cast<score_t>(0.0);
}

// One block per target t: deterministic FP64 L2 gradient energy over active (in-bag) rows.
__global__ void SketchTargetEnergyKernel(const score_t* __restrict__ full_gradients,
                                         const data_size_t* __restrict__ bag_indices,
                                         const data_size_t num_used,
                                         const data_size_t num_data,
                                         const int num_targets,
                                         double* __restrict__ out_energy) {
  __shared__ double shared_buf[WARPSIZE];
  for (int t = static_cast<int>(blockIdx.x); t < num_targets; t += static_cast<int>(gridDim.x)) {
    const score_t* g_plane = full_gradients + static_cast<size_t>(t) * static_cast<size_t>(num_data);
    double local_e = 0.0;
    for (data_size_t j = static_cast<data_size_t>(threadIdx.x); j < num_used; j += static_cast<data_size_t>(blockDim.x)) {
      const data_size_t row = (bag_indices != nullptr) ? bag_indices[j] : j;
      const double g = static_cast<double>(g_plane[row]);
      local_e += g * g;
    }
    const double block_e = ShuffleReduceSum<double>(local_e, shared_buf, blockDim.x);
    if (threadIdx.x == 0) {
      out_energy[t] = block_e;
    }
    __syncthreads();
  }
}

__global__ void SketchGatherTargetsKernel(const score_t* __restrict__ full_gradients,
                                          const int* __restrict__ selected_targets,
                                          const float* __restrict__ plane_scales,
                                          const data_size_t num_data,
                                          const int num_sketch,
                                          score_t* __restrict__ out_sketch_grad) {
  const data_size_t row = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= num_data) {
    return;
  }
  const int k = static_cast<int>(blockIdx.y);
  if (k >= num_sketch) {
    return;
  }
  const int t = selected_targets[k];
  const size_t stride = static_cast<size_t>(num_data);
  const score_t g = full_gradients[static_cast<size_t>(t) * stride + static_cast<size_t>(row)];
  out_sketch_grad[static_cast<size_t>(k) * stride + static_cast<size_t>(row)] =
      (plane_scales == nullptr) ? g : g * plane_scales[k];
}

// SketchBoost random projection: each thread owns one row and accumulates all K <= 16
// projected outputs in registers while reading each full_gradients[t, row] only ONCE.
__global__ void SketchRandomProjKernel(const score_t* __restrict__ full_gradients,
                                       const float* __restrict__ proj_matrix,
                                       const data_size_t num_data,
                                       const int num_targets,
                                       const int num_sketch,
                                       score_t* __restrict__ out_sketch_grad) {
  constexpr int kMaxSketch = 16;
  constexpr int kTileT = 64;
  __shared__ float s_proj[kTileT * kMaxSketch];

  const data_size_t row = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  const bool active = (row < num_data);
  double acc[kMaxSketch];
  #pragma unroll
  for (int k = 0; k < kMaxSketch; ++k) {
    acc[k] = 0.0;
  }

  const size_t stride = static_cast<size_t>(num_data);
  for (int t0 = 0; t0 < num_targets; t0 += kTileT) {
    const int tile_len = min(kTileT, num_targets - t0);
    const int total_elems = tile_len * num_sketch;
    for (int idx = static_cast<int>(threadIdx.x); idx < total_elems; idx += static_cast<int>(blockDim.x)) {
      const int lt = idx / num_sketch;
      const int k = idx - lt * num_sketch;
      s_proj[lt * kMaxSketch + k] = proj_matrix[static_cast<size_t>(t0 + lt) * num_sketch + k];
    }
    __syncthreads();
    if (active) {
      for (int lt = 0; lt < tile_len; ++lt) {
        const double g = static_cast<double>(
            full_gradients[static_cast<size_t>(t0 + lt) * stride + static_cast<size_t>(row)]);
        const float* p_row = s_proj + lt * kMaxSketch;
        #pragma unroll
        for (int k = 0; k < kMaxSketch; ++k) {
          if (k < num_sketch) {
            acc[k] += g * static_cast<double>(p_row[k]);
          }
        }
      }
    }
    __syncthreads();
  }

  if (active) {
    #pragma unroll
    for (int k = 0; k < kMaxSketch; ++k) {
      if (k < num_sketch) {
        out_sketch_grad[static_cast<size_t>(k) * stride + static_cast<size_t>(row)] =
            static_cast<score_t>(acc[k]);
      }
    }
  }
}

// Exact full-T Newton leaf refit on GPU: 2D grid (num_leaves, min(T, 65535)), blockDim = 256.
// Reduces unsketched FP64 gradient & exact per-target Hessian sums per (leaf, target) with zero atomics.
__global__ void VectorRefitFullLeafValuesKernel(
    const score_t* __restrict__ full_gradients,
    const score_t* __restrict__ full_hessians,
    const data_size_t* __restrict__ data_indices,
    const data_size_t* __restrict__ leaf_data_start,
    const data_size_t* __restrict__ leaf_num_data,
    const data_size_t num_data,
    const int num_leaves,
    const int num_targets,
    const double lambda_l1,
    const double lambda_l2,
    const double max_delta_step,
    const double min_sum_hessian_in_leaf,
    double* __restrict__ out_leaf_values_vec,
    double* __restrict__ out_leaf_value_scalar) {
  __shared__ double shared_g[WARPSIZE];
  __shared__ double shared_h[WARPSIZE];

  const int leaf = static_cast<int>(blockIdx.x);
  if (leaf >= num_leaves) {
    return;
  }
  const data_size_t start = leaf_data_start[leaf];
  const data_size_t cnt = leaf_num_data[leaf];
  const size_t stride = static_cast<size_t>(num_data);
  const double min_denom = fmax(min_sum_hessian_in_leaf, static_cast<double>(kEpsilon));

  for (int t = static_cast<int>(blockIdx.y); t < num_targets; t += static_cast<int>(gridDim.y)) {
    const score_t* g_plane = full_gradients + static_cast<size_t>(t) * stride;
    const score_t* h_plane = full_hessians + static_cast<size_t>(t) * stride;
    double local_g = 0.0;
    double local_h = 0.0;
    for (data_size_t j = static_cast<data_size_t>(threadIdx.x); j < cnt; j += static_cast<data_size_t>(blockDim.x)) {
      const data_size_t row = data_indices[start + j];
      local_g += static_cast<double>(g_plane[row]);
      local_h += static_cast<double>(h_plane[row]);
    }
    const double sum_g = ShuffleReduceSum<double>(local_g, shared_g, blockDim.x);
    const double sum_h = ShuffleReduceSum<double>(local_h, shared_h, blockDim.x);
    if (threadIdx.x == 0) {
      double out = 0.0;
      if (cnt > 0 && sum_h > 0.0) {
        double reg_g = sum_g;
        if (lambda_l1 > 0.0) {
          if (reg_g > lambda_l1) {
            reg_g -= lambda_l1;
          } else if (reg_g < -lambda_l1) {
            reg_g += lambda_l1;
          } else {
            reg_g = 0.0;
          }
        }
        // Damp degenerate rare-target leaves whose individual sum_h falls below
        // min_sum_hessian_in_leaf when split scoring only checked the mean Hessian.
        const double denom = fmax(sum_h + lambda_l2, min_denom);
        out = -reg_g / denom;
        if (max_delta_step > 0.0) {
          if (out > max_delta_step) {
            out = max_delta_step;
          } else if (out < -max_delta_step) {
            out = -max_delta_step;
          }
        }
      }
      out_leaf_values_vec[static_cast<size_t>(leaf) * static_cast<size_t>(num_targets) + static_cast<size_t>(t)] = out;
      if (t == 0) {
        out_leaf_value_scalar[leaf] = out;
      }
    }
    __syncthreads();
  }
}

void CUDASingleGPUTreeLearner::LaunchVectorMeanHessianKernel(
    const score_t* full_hessians, const double* target_weights, score_t* out_mean_hessian,
    const data_size_t num_data, const int num_targets) {
  if (num_data <= 0 || num_targets <= 0) return;
  const int block = 256;
  const int grid = CUDABlockCount(num_data, block);
  VectorMeanHessianKernel<<<grid, block>>>(full_hessians, target_weights, out_mean_hessian, num_data, num_targets);
}

void CUDASingleGPUTreeLearner::LaunchSketchTargetEnergyKernel(
    const score_t* full_gradients, const data_size_t* bag_indices,
    const data_size_t num_used, const data_size_t num_data, const int num_targets,
    double* out_energy) {
  if (num_targets <= 0) return;
  const int block = 256;
  const int grid = std::min(num_targets, 65535);
  SketchTargetEnergyKernel<<<grid, block>>>(full_gradients, bag_indices, num_used, num_data, num_targets, out_energy);
}

void CUDASingleGPUTreeLearner::LaunchSketchGatherTargetsKernel(
    const score_t* full_gradients, const int* selected_targets, const float* plane_scales,
    const data_size_t num_data, const int num_sketch, score_t* out_sketch_grad) {
  if (num_data <= 0 || num_sketch <= 0) return;
  const int block = 256;
  const dim3 grid(static_cast<unsigned int>(CUDABlockCount(num_data, block)),
                  static_cast<unsigned int>(num_sketch));
  SketchGatherTargetsKernel<<<grid, block>>>(full_gradients, selected_targets, plane_scales, num_data, num_sketch,
                                             out_sketch_grad);
}

void CUDASingleGPUTreeLearner::LaunchSketchRandomProjKernel(
    const score_t* full_gradients, const float* proj_matrix,
    const data_size_t num_data, const int num_targets, const int num_sketch,
    score_t* out_sketch_grad) {
  if (num_data <= 0 || num_targets <= 0 || num_sketch <= 0) return;
  const int block = 256;
  const int grid = CUDABlockCount(num_data, block);
  SketchRandomProjKernel<<<grid, block>>>(full_gradients, proj_matrix, num_data, num_targets, num_sketch,
                                          out_sketch_grad);
}

void CUDASingleGPUTreeLearner::LaunchVectorRefitFullLeafValuesKernel(
    const score_t* full_gradients, const score_t* full_hessians,
    const data_size_t* data_indices, const data_size_t* leaf_data_start,
    const data_size_t* leaf_num_data, const data_size_t num_data,
    const int num_leaves, const int num_targets,
    const double lambda_l1, const double lambda_l2, const double max_delta_step,
    const double min_sum_hessian_in_leaf,
    double* out_leaf_values_vec, double* out_leaf_value_scalar) {
  if (num_leaves <= 0 || num_targets <= 0) return;
  const int block = 256;
  const dim3 grid(static_cast<unsigned int>(num_leaves),
                  static_cast<unsigned int>(std::min(num_targets, 65535)));
  VectorRefitFullLeafValuesKernel<<<grid, block>>>(
      full_gradients, full_hessians, data_indices, leaf_data_start, leaf_num_data,
      num_data, num_leaves, num_targets, lambda_l1, lambda_l2, max_delta_step,
      min_sum_hessian_in_leaf, out_leaf_values_vec, out_leaf_value_scalar);
}

__global__ void VectorRefitFullLeafSumsKernel(
    const score_t* __restrict__ full_gradients,
    const score_t* __restrict__ full_hessians,
    const data_size_t* __restrict__ data_indices,
    const data_size_t* __restrict__ leaf_data_start,
    const data_size_t* __restrict__ leaf_num_data,
    const data_size_t num_data,
    const int num_leaves,
    const int num_targets,
    double* __restrict__ out_gh_sums) {
  __shared__ double shared_g[WARPSIZE];
  __shared__ double shared_h[WARPSIZE];
  const int leaf = static_cast<int>(blockIdx.x);
  if (leaf >= num_leaves) return;
  const data_size_t start = leaf_data_start[leaf];
  const data_size_t cnt = leaf_num_data[leaf];
  const size_t stride = static_cast<size_t>(num_data);
  for (int t = static_cast<int>(blockIdx.y); t < num_targets; t += static_cast<int>(gridDim.y)) {
    const score_t* g_plane = full_gradients + static_cast<size_t>(t) * stride;
    const score_t* h_plane = full_hessians + static_cast<size_t>(t) * stride;
    double local_g = 0.0;
    double local_h = 0.0;
    for (data_size_t j = static_cast<data_size_t>(threadIdx.x); j < cnt; j += static_cast<data_size_t>(blockDim.x)) {
      const data_size_t row = data_indices[start + j];
      local_g += static_cast<double>(g_plane[row]);
      local_h += static_cast<double>(h_plane[row]);
    }
    const double sum_g = ShuffleReduceSum<double>(local_g, shared_g, blockDim.x);
    const double sum_h = ShuffleReduceSum<double>(local_h, shared_h, blockDim.x);
    if (threadIdx.x == 0) {
      const size_t idx = (static_cast<size_t>(leaf) * static_cast<size_t>(num_targets) + static_cast<size_t>(t)) * 2;
      out_gh_sums[idx] = sum_g;
      out_gh_sums[idx + 1] = sum_h;
    }
    __syncthreads();
  }
}

__global__ void VectorRefitApplyLeafValuesKernel(
    const double* __restrict__ gh_sums,
    const data_size_t* __restrict__ global_leaf_num_data,
    const int num_leaves,
    const int num_targets,
    const double lambda_l1,
    const double lambda_l2,
    const double max_delta_step,
    const double min_sum_hessian_in_leaf,
    double* __restrict__ out_leaf_values_vec,
    double* __restrict__ out_leaf_value_scalar) {
  const size_t total = static_cast<size_t>(num_leaves) * static_cast<size_t>(num_targets);
  const size_t pos = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (pos >= total) return;
  const int leaf = static_cast<int>(pos / static_cast<size_t>(num_targets));
  const int t = static_cast<int>(pos - static_cast<size_t>(leaf) * static_cast<size_t>(num_targets));
  const data_size_t cnt = global_leaf_num_data[leaf];
  const double sum_g = gh_sums[2 * pos];
  const double sum_h = gh_sums[2 * pos + 1];
  const double min_denom = fmax(min_sum_hessian_in_leaf, static_cast<double>(kEpsilon));
  double out = 0.0;
  if (cnt > 0 && sum_h > 0.0) {
    double reg_g = sum_g;
    if (lambda_l1 > 0.0) {
      if (reg_g > lambda_l1) {
        reg_g -= lambda_l1;
      } else if (reg_g < -lambda_l1) {
        reg_g += lambda_l1;
      } else {
        reg_g = 0.0;
      }
    }
    const double denom = fmax(sum_h + lambda_l2, min_denom);
    out = -reg_g / denom;
    if (max_delta_step > 0.0) {
      if (out > max_delta_step) out = max_delta_step;
      else if (out < -max_delta_step) out = -max_delta_step;
    }
  }
  out_leaf_values_vec[pos] = out;
  if (t == 0) {
    out_leaf_value_scalar[leaf] = out;
  }
}

void CUDASingleGPUTreeLearner::LaunchVectorRefitFullLeafSumsKernel(
    const score_t* full_gradients, const score_t* full_hessians,
    const data_size_t* data_indices, const data_size_t* leaf_data_start,
    const data_size_t* leaf_num_data, const data_size_t num_data,
    const int num_leaves, const int num_targets,
    double* out_gh_sums) {
  if (num_leaves <= 0 || num_targets <= 0) return;
  const int block = 256;
  const dim3 grid(static_cast<unsigned int>(num_leaves),
                  static_cast<unsigned int>(std::min(num_targets, 65535)));
  VectorRefitFullLeafSumsKernel<<<grid, block>>>(
      full_gradients, full_hessians, data_indices, leaf_data_start, leaf_num_data,
      num_data, num_leaves, num_targets, out_gh_sums);
}

void CUDASingleGPUTreeLearner::LaunchVectorRefitApplyLeafValuesKernel(
    const double* gh_sums, const data_size_t* global_leaf_num_data,
    const int num_leaves, const int num_targets,
    const double lambda_l1, const double lambda_l2, const double max_delta_step,
    const double min_sum_hessian_in_leaf,
    double* out_leaf_values_vec, double* out_leaf_value_scalar) {
  if (num_leaves <= 0 || num_targets <= 0) return;
  const size_t total = static_cast<size_t>(num_leaves) * static_cast<size_t>(num_targets);
  const int block = 256;
  const int grid = static_cast<int>((total + block - 1) / block);
  VectorRefitApplyLeafValuesKernel<<<grid, block>>>(
      gh_sums, global_leaf_num_data, num_leaves, num_targets,
      lambda_l1, lambda_l2, max_delta_step, min_sum_hessian_in_leaf,
      out_leaf_values_vec, out_leaf_value_scalar);
}

// The root's output for each target with a Hessian plane of its own.
__global__ void VectorRootOutputKernel(CUDALeafSplitsStruct* planes, const int target, const int hessian_plane,
                                       const VectorLeafReg reg, const double lambda_l2) {
  const double floor = VectorLeafReg::UnlabelledHessian(planes[0].sum_of_hessians);
  planes[target].leaf_value = reg.OutputOrUnlabelled(
    planes[target].sum_of_gradients, planes[hessian_plane].sum_of_gradients, floor, lambda_l2, 1, 0.0);
}

void CUDASingleGPUTreeLearner::LaunchVectorRootOutputKernel(CUDALeafSplitsStruct* planes) {
  for (int k = 0; k < vec_sketch_targets_; ++k) {
    if (vec_plane_hessian_[static_cast<size_t>(k)] >= 0) {
      VectorLeafReg reg = RootReg(k);
      reg.path_smooth = 0.0;  // nothing smooths the root
      VectorRootOutputKernel<<<1, 1>>>(planes, k, vec_plane_hessian_[static_cast<size_t>(k)], reg, config_->lambda_l2);
    }
  }
}

// Rows of each leaf with a label for each target: [leaf][target], with label bits [target][row].
__global__ void VectorLeafLabelCountKernel(
    const uint32_t* __restrict__ label_missing,
    const data_size_t* __restrict__ data_indices,
    const data_size_t* __restrict__ leaf_data_start,
    const data_size_t* __restrict__ leaf_num_data,
    const data_size_t num_data,
    const int num_targets,
    data_size_t* __restrict__ out_label_count) {
  __shared__ data_size_t shared_count[WARPSIZE];
  const int leaf = static_cast<int>(blockIdx.x);
  const data_size_t start = leaf_data_start[leaf];
  const data_size_t cnt = leaf_num_data[leaf];
  for (int t = static_cast<int>(blockIdx.y); t < num_targets; t += static_cast<int>(gridDim.y)) {
    const size_t offset = static_cast<size_t>(t) * static_cast<size_t>(num_data);
    data_size_t local = 0;
    for (data_size_t j = static_cast<data_size_t>(threadIdx.x); j < cnt; j += static_cast<data_size_t>(blockDim.x)) {
      local += IsLabelMissing(label_missing, offset + static_cast<size_t>(data_indices[start + j])) ? 0 : 1;
    }
    const data_size_t labelled = ShuffleReduceSum<data_size_t>(local, shared_count, blockDim.x);
    if (threadIdx.x == 0) {
      out_label_count[static_cast<size_t>(leaf) * static_cast<size_t>(num_targets) + static_cast<size_t>(t)] = labelled;
    }
    __syncthreads();
  }
}

void CUDASingleGPUTreeLearner::LaunchVectorLeafLabelCountKernel(
    const uint32_t* label_missing, const int num_leaves, data_size_t* out_label_count) {
  const dim3 grid(static_cast<unsigned int>(num_leaves),
                  static_cast<unsigned int>(std::min(vec_full_targets_, 65535)));
  VectorLeafLabelCountKernel<<<grid, 256>>>(
      label_missing, cuda_data_partition_->cuda_data_indices(), cuda_data_partition_->cuda_leaf_data_start(),
      cuda_data_partition_->cuda_leaf_num_data(), num_data_, vec_full_targets_, out_label_count);
}

__global__ void VectorSmoothRefitKernel(const VectorLeafSmoothRefit refit, double* leaf_value_scalar) {
  const int target = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (target >= refit.num_targets) {
    return;
  }
  refit.RunTarget(target);
  if (target == 0) {
    for (int leaf = 0; leaf < refit.num_leaves; ++leaf) {
      leaf_value_scalar[leaf] = refit.leaf_output[refit.At(leaf, 0)];
    }
  }
}

void CUDASingleGPUTreeLearner::LaunchVectorSmoothRefitKernel(const VectorLeafSmoothRefit& refit,
                                                             double* leaf_value_scalar) {
  constexpr int kBlock = 64;
  VectorSmoothRefitKernel<<<(refit.num_targets + kBlock - 1) / kBlock, kBlock>>>(refit, leaf_value_scalar);
}

}  // namespace Falcata
