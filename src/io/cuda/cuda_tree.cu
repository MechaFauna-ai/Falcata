/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */


#ifdef USE_CUDA

#include <Falcata/cuda/cuda_column_data.hpp>
#include <Falcata/cuda/cuda_tree.hpp>
#include <Falcata/falcata_plan.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "../../treelearner/cuda/cuda_pdl_launch.hpp"

namespace Falcata {

namespace {

// Copy one byte range without overread/overstore. Source/destination offsets can
// be only 4/8-byte aligned for odd L. Align a shared head when possible, then use
// int4 body + exact byte tails; otherwise use the safe byte path for the range.
__device__ void CopyActiveReadbackRange(const uint8_t* src, uint8_t* dst, const size_t bytes) {
  const size_t lane = static_cast<size_t>(threadIdx.x);
  const bool same_alignment = ((reinterpret_cast<uintptr_t>(src) ^ reinterpret_cast<uintptr_t>(dst)) & 15u) == 0;
  const size_t alignment_head = same_alignment ? ((16 - (reinterpret_cast<uintptr_t>(src) & 15u)) & 15u) : bytes;
  const size_t head = alignment_head < bytes ? alignment_head : bytes;
  const size_t num16 = same_alignment ? (bytes - head) / 16 : 0;
  const size_t tail_start = head + num16 * 16;
  for (size_t i = lane; i < head; i += blockDim.x) dst[i] = src[i];
  for (size_t i = lane; i < num16; i += blockDim.x) {
    reinterpret_cast<int4*>(dst + head)[i] = reinterpret_cast<const int4*>(src + head)[i];
  }
  for (size_t i = tail_start + lane; i < bytes; i += blockDim.x) dst[i] = src[i];
}

__global__ void WholeActiveReadbackKernel(const uint8_t* slab, uint8_t* staging,
    const CUDATreePooledLayout layout, const int max_leaves, const data_size_t* exact_counts,
    const int* journal, const int max_total_splits, const size_t counts_offset) {
  // Existing controller journal protocol: [1]=total applied splits, [2]=error flags.
  // This ordinary launch follows the final apply AND tree-record join. No PDL trigger.
  const int splits = journal[1];
  if (journal[2] != 0 || splits <= 0 || splits > max_total_splits || splits >= max_leaves) return;
  const size_t n = static_cast<size_t>(splits) + 1;
  const int field = static_cast<int>(blockIdx.x);
  if (field < CUDATreePooledLayout::kNumFields) {
    const auto prefix = layout.fields[field];
    const size_t entries = prefix.leaf_entries ? n : n - 1;
    CopyActiveReadbackRange(slab + prefix.offset, staging + prefix.offset, entries * prefix.element_bytes);
  } else {
    CopyActiveReadbackRange(reinterpret_cast<const uint8_t*>(exact_counts), staging + counts_offset,
                            n * sizeof(data_size_t));
  }
}

__global__ void InitTreeRootKernel(double* leaf_value, double* leaf_weight, int* leaf_parent,
                                   int* leaf_depth, data_size_t* leaf_count,
                                   double* leaf_values_vec, const int leaf_value_dim) {
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    leaf_value[0] = 0.0;
    leaf_weight[0] = 0.0;
    leaf_parent[0] = -1;
    leaf_depth[0] = 0;
    leaf_count[0] = 0;
  }
  if (leaf_values_vec != nullptr) {
    for (int t = tid; t < leaf_value_dim; t += static_cast<int>(blockDim.x)) {
      leaf_values_vec[t] = 0.0;
    }
  }
}

}  // namespace

void CUDATree::LaunchInitTreeRootKernel(cudaStream_t init_stream) {
  const int threads = leaf_value_dim_ > 1 ? std::min(leaf_value_dim_, 256) : 1;
  InitTreeRootKernel<<<1, threads, 0, init_stream>>>(
    cuda_leaf_value_.RawData(),
    cuda_leaf_weight_.RawData(),
    cuda_leaf_parent_.RawData(),
    cuda_leaf_depth_.RawData(),
    cuda_leaf_count_.RawData(),
    leaf_value_dim_ > 1 ? cuda_leaf_values_vec_.RawData() : nullptr,
    leaf_value_dim_);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

bool CUDATree::LaunchActiveSlabReadback(void* readback_staging_device, size_t readback_staging_bytes,
    const data_size_t* exact_counts, const int* device_journal, int max_total_splits, cudaStream_t stream) const {
  if (!pooled_ || leaf_value_dim_ != 1 || max_leaves_ <= 1 || readback_staging_device == nullptr ||
      exact_counts == nullptr || device_journal == nullptr || max_total_splits <= 0 ||
      max_total_splits >= max_leaves_) return false;
  const CUDATreePooledLayout layout(max_leaves_);
  const size_t counts_offset = (layout.slab_bytes + 255) / 256 * 256;
  if (counts_offset > readback_staging_bytes ||
      static_cast<size_t>(max_leaves_) * sizeof(data_size_t) > readback_staging_bytes - counts_offset) return false;
  // One fixed small grid: one CTA for each real ToHost field and one for counts.
  // Grid-stride copies handle arbitrary L/N; no inactive tail or descriptor stores.
  WholeActiveReadbackKernel<<<CUDATreePooledLayout::kNumFields + 1, 256, 0, stream>>>(
    reinterpret_cast<const uint8_t*>(cuda_threshold_.RawDataReadOnly()),
    static_cast<uint8_t*>(readback_staging_device), layout, max_leaves_, exact_counts,
    device_journal, max_total_splits, counts_offset);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  return true;
}

// Decision-type bit helpers, used only by the kernels below. They stay in this
// translation unit: a __device__ function called across TUs would need
// relocatable device code, which the build deliberately does not use.
__device__ void SetDecisionTypeCUDA(int8_t* decision_type, bool input, int8_t mask) {
  if (input) {
    (*decision_type) |= mask;
  } else {
    (*decision_type) &= (127 - mask);
  }
}

__device__ void SetMissingTypeCUDA(int8_t* decision_type, int8_t input) {
  (*decision_type) &= 3;
  (*decision_type) |= (input << 2);
}

__device__ bool GetDecisionTypeCUDA(int8_t decision_type, int8_t mask) {
  return (decision_type & mask) > 0;
}

__device__ int8_t GetMissingTypeCUDA(int8_t decision_type) {
  return (decision_type >> 2) & 3;
}

template<typename T>
__device__ bool FindInBitsetCUDA(const uint32_t* bits, int n, T pos) {
  int i1 = pos / 32;
  if (i1 >= n) {
    return false;
  }
  int i2 = pos % 32;
  return (bits[i1] >> i2) & 1;
}

__global__ void SplitKernel(  // split information
                            const int leaf_index,
                            const int real_feature_index,
                            const double real_threshold,
                            const MissingType missing_type,
                            const CUDASplitInfo* cuda_split_info,
                            // tree structure
                            const int num_leaves,
                            int* leaf_parent,
                            int* leaf_depth,
                            int* left_child,
                            int* right_child,
                            int* split_feature_inner,
                            int* split_feature,
                            float* split_gain,
                            double* internal_weight,
                            double* internal_value,
                            data_size_t* internal_count,
                            double* leaf_weight,
                            double* leaf_value,
                            data_size_t* leaf_count,
                            int8_t* decision_type,
                            uint32_t* threshold_in_bin,
                            double* threshold) {
  const int new_node_index = num_leaves - 1;
  const int thread_index = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x);
  const int parent_index = leaf_parent[leaf_index];
  if (thread_index == 0) {
    if (parent_index >= 0) {
      // if cur node is left child
      if (left_child[parent_index] == ~leaf_index) {
        left_child[parent_index] = new_node_index;
      } else {
        right_child[parent_index] = new_node_index;
      }
    }
    left_child[new_node_index] = ~leaf_index;
    right_child[new_node_index] = ~num_leaves;
    leaf_parent[leaf_index] = new_node_index;
    leaf_parent[num_leaves] = new_node_index;
  } else if (thread_index == 1) {
    // add new node
    split_feature_inner[new_node_index] = cuda_split_info->inner_feature_index;
  } else if (thread_index == 2) {
    split_feature[new_node_index] = real_feature_index;
  } else if (thread_index == 3) {
    split_gain[new_node_index] = static_cast<float>(cuda_split_info->gain);
  } else if (thread_index == 4) {
    // save current leaf value to internal node before change
    internal_weight[new_node_index] = cuda_split_info->left_sum_hessians + cuda_split_info->right_sum_hessians;
    leaf_weight[leaf_index] = cuda_split_info->left_sum_hessians;
  } else if (thread_index == 5) {
    internal_value[new_node_index] = leaf_value[leaf_index];
    leaf_value[leaf_index] = isnan(cuda_split_info->left_value) ? 0.0f : cuda_split_info->left_value;
  } else if (thread_index == 6) {
    internal_count[new_node_index] = cuda_split_info->left_count + cuda_split_info->right_count;
  } else if (thread_index == 7) {
    leaf_count[leaf_index] = cuda_split_info->left_count;
  } else if (thread_index == 8) {
    leaf_value[num_leaves] = isnan(cuda_split_info->right_value) ? 0.0f : cuda_split_info->right_value;
  } else if (thread_index == 9) {
    leaf_weight[num_leaves] = cuda_split_info->right_sum_hessians;
  } else if (thread_index == 10) {
    leaf_count[num_leaves] = cuda_split_info->right_count;
  } else if (thread_index == 11) {
    // update leaf depth
    leaf_depth[num_leaves] = leaf_depth[leaf_index] + 1;
    leaf_depth[leaf_index]++;
  } else if (thread_index == 12) {
    decision_type[new_node_index] = 0;
    SetDecisionTypeCUDA(&decision_type[new_node_index], false, kCategoricalMask);
    SetDecisionTypeCUDA(&decision_type[new_node_index], cuda_split_info->default_left, kDefaultLeftMask);
    SetMissingTypeCUDA(&decision_type[new_node_index], static_cast<int8_t>(missing_type));
  } else if (thread_index == 13) {
    threshold_in_bin[new_node_index] = cuda_split_info->threshold;
  } else if (thread_index == 14) {
    threshold[new_node_index] = real_threshold;
  }
}

void CUDATree::LaunchSplitKernel(const int leaf_index,
                                 const int real_feature_index,
                                 const double real_threshold,
                                 const MissingType missing_type,
                                 const CUDASplitInfo* cuda_split_info) {
  SplitKernel<<<3, 5, 0, cuda_stream_>>>(
    // split information
    leaf_index,
    real_feature_index,
    real_threshold,
    missing_type,
    cuda_split_info,
    // tree structure
    num_leaves_,
    cuda_leaf_parent_.RawData(),
    cuda_leaf_depth_.RawData(),
    cuda_left_child_.RawData(),
    cuda_right_child_.RawData(),
    cuda_split_feature_inner_.RawData(),
    cuda_split_feature_.RawData(),
    cuda_split_gain_.RawData(),
    cuda_internal_weight_.RawData(),
    cuda_internal_value_.RawData(),
    cuda_internal_count_.RawData(),
    cuda_leaf_weight_.RawData(),
    cuda_leaf_value_.RawData(),
    cuda_leaf_count_.RawData(),
    cuda_decision_type_.RawData(),
    cuda_threshold_in_bin_.RawData(),
    cuda_threshold_.RawData());
}

// Batched variant of SplitKernel for the hybrid level-batched growth phase: one
// block per split (blockIdx.x indexes CUDATreeBatchSplit descriptors), threadIdx.x
// plays the role of SplitKernel's global thread index. The level's splits act on
// disjoint leaves; the only shared cells are a sibling pair's parent child-pointers,
// where the compare-then-write is race-free because node indices (>= 0) can never
// equal leaf codes (~leaf < 0).
__global__ void SplitBatchKernel(  // split information
                                 const CUDATreeBatchSplit* batch_splits,
                                 // tree structure
                                 int* leaf_parent,
                                 int* leaf_depth,
                                 int* left_child,
                                 int* right_child,
                                 int* split_feature_inner,
                                 int* split_feature,
                                 float* split_gain,
                                 double* internal_weight,
                                 double* internal_value,
                                 data_size_t* internal_count,
                                 double* leaf_weight,
                                 double* leaf_value,
                                 data_size_t* leaf_count,
                                 int8_t* decision_type,
                                 uint32_t* threshold_in_bin,
                                 double* threshold,
                                 // cuda_plan key device_levels: live split count of a device level
                                 // (nullptr on the exact-grid host launches); the device level's
                                 // grid is its worst case, so excess blocks exit here
                                 const int* live_split_count) {
  if (live_split_count != nullptr &&
      blockIdx.x >= static_cast<unsigned int>(*live_split_count)) {
    return;
  }
  const CUDATreeBatchSplit batch_split = batch_splits[blockIdx.x];
  const int leaf_index = batch_split.leaf_index;
  const int num_leaves = batch_split.num_leaves_at_split;
  const CUDASplitInfo* cuda_split_info = batch_split.split_info;
  const int new_node_index = num_leaves - 1;
  const int thread_index = static_cast<int>(threadIdx.x);
  const int parent_index = leaf_parent[leaf_index];
  if (thread_index == 0) {
    if (parent_index >= 0) {
      // if cur node is left child
      if (left_child[parent_index] == ~leaf_index) {
        left_child[parent_index] = new_node_index;
      } else {
        right_child[parent_index] = new_node_index;
      }
    }
    left_child[new_node_index] = ~leaf_index;
    right_child[new_node_index] = ~num_leaves;
    leaf_parent[leaf_index] = new_node_index;
    leaf_parent[num_leaves] = new_node_index;
  } else if (thread_index == 1) {
    // add new node
    split_feature_inner[new_node_index] = cuda_split_info->inner_feature_index;
  } else if (thread_index == 2) {
    split_feature[new_node_index] = batch_split.real_feature_index;
  } else if (thread_index == 3) {
    split_gain[new_node_index] = static_cast<float>(cuda_split_info->gain);
  } else if (thread_index == 4) {
    // save current leaf value to internal node before change
    internal_weight[new_node_index] = cuda_split_info->left_sum_hessians + cuda_split_info->right_sum_hessians;
    leaf_weight[leaf_index] = cuda_split_info->left_sum_hessians;
  } else if (thread_index == 5) {
    internal_value[new_node_index] = leaf_value[leaf_index];
    leaf_value[leaf_index] = isnan(cuda_split_info->left_value) ? 0.0f : cuda_split_info->left_value;
  } else if (thread_index == 6) {
    internal_count[new_node_index] = cuda_split_info->left_count + cuda_split_info->right_count;
  } else if (thread_index == 7) {
    leaf_count[leaf_index] = cuda_split_info->left_count;
  } else if (thread_index == 8) {
    leaf_value[num_leaves] = isnan(cuda_split_info->right_value) ? 0.0f : cuda_split_info->right_value;
  } else if (thread_index == 9) {
    leaf_weight[num_leaves] = cuda_split_info->right_sum_hessians;
  } else if (thread_index == 10) {
    leaf_count[num_leaves] = cuda_split_info->right_count;
  } else if (thread_index == 11) {
    // update leaf depth
    leaf_depth[num_leaves] = leaf_depth[leaf_index] + 1;
    leaf_depth[leaf_index]++;
  } else if (thread_index == 12) {
    decision_type[new_node_index] = 0;
    SetDecisionTypeCUDA(&decision_type[new_node_index], false, kCategoricalMask);
    SetDecisionTypeCUDA(&decision_type[new_node_index], cuda_split_info->default_left, kDefaultLeftMask);
    SetMissingTypeCUDA(&decision_type[new_node_index], static_cast<int8_t>(batch_split.missing_type));
  } else if (thread_index == 13) {
    threshold_in_bin[new_node_index] = cuda_split_info->threshold;
  } else if (thread_index == 14) {
    threshold[new_node_index] = batch_split.real_threshold;
  }
}

void CUDATree::LaunchSplitBatchKernelDevice(const int max_splits, const int* live_split_count) {
  // cuda_plan key device_levels: the level's worst-case grid on the tree stream; the select kernel wrote the batch
  // splits (hybrid_graph_batch_splits()) and the live count, blocks past it exit
  SplitBatchKernel<<<max_splits, 32, 0, cuda_stream_>>>(
    cuda_batch_splits_.RawDataReadOnly(),
    cuda_leaf_parent_.RawData(),
    cuda_leaf_depth_.RawData(),
    cuda_left_child_.RawData(),
    cuda_right_child_.RawData(),
    cuda_split_feature_inner_.RawData(),
    cuda_split_feature_.RawData(),
    cuda_split_gain_.RawData(),
    cuda_internal_weight_.RawData(),
    cuda_internal_value_.RawData(),
    cuda_internal_count_.RawData(),
    cuda_leaf_weight_.RawData(),
    cuda_leaf_value_.RawData(),
    cuda_leaf_count_.RawData(),
    cuda_decision_type_.RawData(),
    cuda_threshold_in_bin_.RawData(),
    cuda_threshold_.RawData(),
    live_split_count);
}

void CUDATree::LaunchSplitLevelKernelsDevice(const int max_splits, const int* device_counts,
                                             const CUDATreeCatLevel* cat) {
  // cuda_plan key device_levels: the level's numerical splits (device_counts[0] of them, at the front of the batch
  // descriptors), then its categorical ones (SplitLevel's launch order), each at the level's worst-case grid
  LaunchSplitBatchKernelDevice(max_splits, device_counts);
  if (cat != nullptr) {
    LaunchSplitCategoricalLevelKernel(0, max_splits, *cat, device_counts);
  }
}

void CUDATree::LaunchSplitBatchKernel(const int num_splits) {
  SplitBatchKernel<<<num_splits, 32, 0, cuda_stream_>>>(
    cuda_batch_splits_.RawDataReadOnly(),
    cuda_leaf_parent_.RawData(),
    cuda_leaf_depth_.RawData(),
    cuda_left_child_.RawData(),
    cuda_right_child_.RawData(),
    cuda_split_feature_inner_.RawData(),
    cuda_split_feature_.RawData(),
    cuda_split_gain_.RawData(),
    cuda_internal_weight_.RawData(),
    cuda_internal_value_.RawData(),
    cuda_internal_count_.RawData(),
    cuda_leaf_weight_.RawData(),
    cuda_leaf_value_.RawData(),
    cuda_leaf_count_.RawData(),
    cuda_decision_type_.RawData(),
    cuda_threshold_in_bin_.RawData(),
    cuda_threshold_.RawData(),
    nullptr);
}

__global__ void SplitCategoricalKernel(  // split information
  const int leaf_index,
  const int real_feature_index,
  const MissingType missing_type,
  const CUDASplitInfo* cuda_split_info,
  // tree structure
  const int num_leaves,
  int* leaf_parent,
  int* leaf_depth,
  int* left_child,
  int* right_child,
  int* split_feature_inner,
  int* split_feature,
  float* split_gain,
  double* internal_weight,
  double* internal_value,
  data_size_t* internal_count,
  double* leaf_weight,
  double* leaf_value,
  data_size_t* leaf_count,
  int8_t* decision_type,
  uint32_t* threshold_in_bin,
  double* threshold,
  size_t cuda_bitset_len,
  size_t cuda_bitset_inner_len,
  int num_cat,
  int* cuda_cat_boundaries,
  int* cuda_cat_boundaries_inner) {
  const int new_node_index = num_leaves - 1;
  const int thread_index = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x);
  const int parent_index = leaf_parent[leaf_index];
  if (thread_index == 0) {
    if (parent_index >= 0) {
      // if cur node is left child
      if (left_child[parent_index] == ~leaf_index) {
        left_child[parent_index] = new_node_index;
      } else {
        right_child[parent_index] = new_node_index;
      }
    }
    left_child[new_node_index] = ~leaf_index;
    right_child[new_node_index] = ~num_leaves;
    leaf_parent[leaf_index] = new_node_index;
    leaf_parent[num_leaves] = new_node_index;
  } else if (thread_index == 1) {
    // add new node
    split_feature_inner[new_node_index] = cuda_split_info->inner_feature_index;
  } else if (thread_index == 2) {
    split_feature[new_node_index] = real_feature_index;
  } else if (thread_index == 3) {
    split_gain[new_node_index] = static_cast<float>(cuda_split_info->gain);
  } else if (thread_index == 4) {
    // save current leaf value to internal node before change
    internal_weight[new_node_index] = cuda_split_info->left_sum_hessians + cuda_split_info->right_sum_hessians;
    leaf_weight[leaf_index] = cuda_split_info->left_sum_hessians;
  } else if (thread_index == 5) {
    internal_value[new_node_index] = leaf_value[leaf_index];
    leaf_value[leaf_index] = isnan(cuda_split_info->left_value) ? 0.0f : cuda_split_info->left_value;
  } else if (thread_index == 6) {
    internal_count[new_node_index] = cuda_split_info->left_count + cuda_split_info->right_count;
  } else if (thread_index == 7) {
    leaf_count[leaf_index] = cuda_split_info->left_count;
  } else if (thread_index == 8) {
    leaf_value[num_leaves] = isnan(cuda_split_info->right_value) ? 0.0f : cuda_split_info->right_value;
  } else if (thread_index == 9) {
    leaf_weight[num_leaves] = cuda_split_info->right_sum_hessians;
  } else if (thread_index == 10) {
    leaf_count[num_leaves] = cuda_split_info->right_count;
  } else if (thread_index == 11) {
    // update leaf depth
    leaf_depth[num_leaves] = leaf_depth[leaf_index] + 1;
    leaf_depth[leaf_index]++;
  } else if (thread_index == 12) {
    decision_type[new_node_index] = 0;
    SetDecisionTypeCUDA(&decision_type[new_node_index], true, kCategoricalMask);
    SetMissingTypeCUDA(&decision_type[new_node_index], static_cast<int8_t>(missing_type));
  } else if (thread_index == 13) {
    threshold_in_bin[new_node_index] = num_cat;
  } else if (thread_index == 14) {
    threshold[new_node_index] = num_cat;
  } else if (thread_index == 15) {
    if (num_cat == 0) {
      cuda_cat_boundaries[num_cat] = 0;
    }
    // int, like the CPU Tree's cat_boundaries_ and the model format;
    // ToHost copies this array verbatim.
    cuda_cat_boundaries[num_cat + 1] = cuda_cat_boundaries[num_cat] + cuda_bitset_len;
  } else if (thread_index == 16) {
    if (num_cat == 0) {
      cuda_cat_boundaries_inner[num_cat] = 0;
    }
    cuda_cat_boundaries_inner[num_cat + 1] = cuda_cat_boundaries_inner[num_cat] + cuda_bitset_inner_len;
  }
}

void CUDATree::LaunchSplitCategoricalKernel(const int leaf_index,
  const int real_feature_index,
  const MissingType missing_type,
  const CUDASplitInfo* cuda_split_info,
  size_t cuda_bitset_len,
  size_t cuda_bitset_inner_len) {
  SplitCategoricalKernel<<<3, 6, 0, cuda_stream_>>>(
    // split information
    leaf_index,
    real_feature_index,
    missing_type,
    cuda_split_info,
    // tree structure
    num_leaves_,
    cuda_leaf_parent_.RawData(),
    cuda_leaf_depth_.RawData(),
    cuda_left_child_.RawData(),
    cuda_right_child_.RawData(),
    cuda_split_feature_inner_.RawData(),
    cuda_split_feature_.RawData(),
    cuda_split_gain_.RawData(),
    cuda_internal_weight_.RawData(),
    cuda_internal_value_.RawData(),
    cuda_internal_count_.RawData(),
    cuda_leaf_weight_.RawData(),
    cuda_leaf_value_.RawData(),
    cuda_leaf_count_.RawData(),
    cuda_decision_type_.RawData(),
    cuda_threshold_in_bin_.RawData(),
    cuda_threshold_.RawData(),
    cuda_bitset_len,
    cuda_bitset_inner_len,
    num_cat_,
    cuda_cat_boundaries_.RawData(),
    cuda_cat_boundaries_inner_.RawData());
}

// CUDATree::SplitLevel: one level's categorical splits, one block per split (blockIdx.x = c, the level's
// c-th categorical split; its descriptor is batch_splits[c]). Each block records its node exactly as
// SplitCategoricalKernel does (threadIdx.x plays that kernel's thread index; num_cat = num_cat_base + c) and appends
// its two bitsets at the record's current end plus the lengths of the level's earlier categorical splits, which is
// where the per-split loop's PushBack would put them. The record's current end is boundaries[num_cat_base] (0 for the
// first categorical split of the tree), written by an earlier launch on this stream.
// The complete device tree launches it at the level's worst-case grid with device_counts = {numerical splits,
// categorical splits of the earlier levels, categorical splits of the level} (the device select's state): the
// categorical descriptors follow the numerical ones in batch_splits, num_cat_base is the second count and blocks past
// the third exit. The host level loop passes nullptr and the exact grid.
__global__ void SplitCategoricalLevelKernel(
  const CUDATreeBatchSplit* batch_splits,
  int num_cat_base,
  const int* device_counts,
  const uint32_t* bitset_slab, const size_t bitset_stride,
  const uint32_t* bitset_inner_slab, const size_t bitset_inner_stride,
  const uint64_t* lens,
  uint32_t* bitset,
  uint32_t* bitset_inner,
  int* cuda_cat_boundaries,
  int* cuda_cat_boundaries_inner,
  // tree structure
  int* leaf_parent,
  int* leaf_depth,
  int* left_child,
  int* right_child,
  int* split_feature_inner,
  int* split_feature,
  float* split_gain,
  double* internal_weight,
  double* internal_value,
  data_size_t* internal_count,
  double* leaf_weight,
  double* leaf_value,
  data_size_t* leaf_count,
  int8_t* decision_type,
  uint32_t* threshold_in_bin,
  double* threshold) {
  const int c = static_cast<int>(blockIdx.x);
  if (device_counts != nullptr) {
    if (c >= device_counts[2]) {
      return;
    }
    batch_splits += device_counts[0];
    num_cat_base = device_counts[1];
  }
  const int thread_index = static_cast<int>(threadIdx.x);
  // offsets: the lengths of the level's earlier categorical splits, summed by the block. Every block sums its own
  // prefix, O(n^2 / blockDim) loads per level for n categorical splits (n <= num_leaves / 2; trivial at the levels
  // measured, 512 splits is ~2k loads per block); a block-wide scan in one block would be the follow-up if it shows.
  __shared__ uint64_t warp_sums[2][32];
  __shared__ size_t offsets[2];
  uint64_t sum = 0;
  uint64_t sum_inner = 0;
  for (int j = thread_index; j < c; j += static_cast<int>(blockDim.x)) {
    sum += lens[2 * j];
    sum_inner += lens[2 * j + 1];
  }
  for (int delta = 16; delta > 0; delta >>= 1) {
    sum += __shfl_down_sync(0xffffffffu, sum, delta);
    sum_inner += __shfl_down_sync(0xffffffffu, sum_inner, delta);
  }
  const int lane = thread_index & 31;
  const int warp = thread_index >> 5;
  if (lane == 0) {
    warp_sums[0][warp] = sum;
    warp_sums[1][warp] = sum_inner;
  }
  __syncthreads();
  if (thread_index == 0) {
    const int num_warps = static_cast<int>((blockDim.x + 31) / 32);
    uint64_t total = 0;
    uint64_t total_inner = 0;
    for (int w = 0; w < num_warps; ++w) {
      total += warp_sums[0][w];
      total_inner += warp_sums[1][w];
    }
    const size_t base = num_cat_base == 0 ? 0 : static_cast<size_t>(cuda_cat_boundaries[num_cat_base]);
    const size_t base_inner = num_cat_base == 0 ? 0 : static_cast<size_t>(cuda_cat_boundaries_inner[num_cat_base]);
    offsets[0] = base + static_cast<size_t>(total);
    offsets[1] = base_inner + static_cast<size_t>(total_inner);
  }
  __syncthreads();
  const size_t cuda_bitset_len = static_cast<size_t>(lens[2 * c]);
  const size_t cuda_bitset_inner_len = static_cast<size_t>(lens[2 * c + 1]);
  // the append (PushBack's copies)
  const uint32_t* src = bitset_slab + static_cast<size_t>(c) * bitset_stride;
  const uint32_t* src_inner = bitset_inner_slab + static_cast<size_t>(c) * bitset_inner_stride;
  for (size_t w = static_cast<size_t>(thread_index); w < cuda_bitset_len; w += blockDim.x) {
    bitset[offsets[0] + w] = src[w];
  }
  for (size_t w = static_cast<size_t>(thread_index); w < cuda_bitset_inner_len; w += blockDim.x) {
    bitset_inner[offsets[1] + w] = src_inner[w];
  }
  // the node record (SplitCategoricalKernel)
  const CUDATreeBatchSplit batch_split = batch_splits[c];
  const int leaf_index = batch_split.leaf_index;
  const int num_leaves = batch_split.num_leaves_at_split;
  const CUDASplitInfo* cuda_split_info = batch_split.split_info;
  const int num_cat = num_cat_base + c;
  const int new_node_index = num_leaves - 1;
  if (thread_index == 0) {
    const int parent_index = leaf_parent[leaf_index];
    if (parent_index >= 0) {
      // if cur node is left child
      if (left_child[parent_index] == ~leaf_index) {
        left_child[parent_index] = new_node_index;
      } else {
        right_child[parent_index] = new_node_index;
      }
    }
    left_child[new_node_index] = ~leaf_index;
    right_child[new_node_index] = ~num_leaves;
    leaf_parent[leaf_index] = new_node_index;
    leaf_parent[num_leaves] = new_node_index;
  } else if (thread_index == 1) {
    // add new node
    split_feature_inner[new_node_index] = cuda_split_info->inner_feature_index;
  } else if (thread_index == 2) {
    split_feature[new_node_index] = batch_split.real_feature_index;
  } else if (thread_index == 3) {
    split_gain[new_node_index] = static_cast<float>(cuda_split_info->gain);
  } else if (thread_index == 4) {
    // save current leaf value to internal node before change
    internal_weight[new_node_index] = cuda_split_info->left_sum_hessians + cuda_split_info->right_sum_hessians;
    leaf_weight[leaf_index] = cuda_split_info->left_sum_hessians;
  } else if (thread_index == 5) {
    internal_value[new_node_index] = leaf_value[leaf_index];
    leaf_value[leaf_index] = isnan(cuda_split_info->left_value) ? 0.0f : cuda_split_info->left_value;
  } else if (thread_index == 6) {
    internal_count[new_node_index] = cuda_split_info->left_count + cuda_split_info->right_count;
  } else if (thread_index == 7) {
    leaf_count[leaf_index] = cuda_split_info->left_count;
  } else if (thread_index == 8) {
    leaf_value[num_leaves] = isnan(cuda_split_info->right_value) ? 0.0f : cuda_split_info->right_value;
  } else if (thread_index == 9) {
    leaf_weight[num_leaves] = cuda_split_info->right_sum_hessians;
  } else if (thread_index == 10) {
    leaf_count[num_leaves] = cuda_split_info->right_count;
  } else if (thread_index == 11) {
    // update leaf depth
    leaf_depth[num_leaves] = leaf_depth[leaf_index] + 1;
    leaf_depth[leaf_index]++;
  } else if (thread_index == 12) {
    decision_type[new_node_index] = 0;
    SetDecisionTypeCUDA(&decision_type[new_node_index], true, kCategoricalMask);
    SetMissingTypeCUDA(&decision_type[new_node_index], static_cast<int8_t>(batch_split.missing_type));
  } else if (thread_index == 13) {
    threshold_in_bin[new_node_index] = num_cat;
  } else if (thread_index == 14) {
    threshold[new_node_index] = num_cat;
  } else if (thread_index == 15) {
    if (num_cat == 0) {
      cuda_cat_boundaries[num_cat] = 0;
    }
    cuda_cat_boundaries[num_cat + 1] = offsets[0] + cuda_bitset_len;
  } else if (thread_index == 16) {
    if (num_cat == 0) {
      cuda_cat_boundaries_inner[num_cat] = 0;
    }
    cuda_cat_boundaries_inner[num_cat + 1] = offsets[1] + cuda_bitset_inner_len;
  }
}

void CUDATree::LaunchSplitCategoricalLevelKernel(const int first_split, const int num_cat_splits,
                                                 const CUDATreeCatLevel& cat, const int* device_counts) {
  SplitCategoricalLevelKernel<<<num_cat_splits, 128, 0, cuda_stream_>>>(
    cuda_batch_splits_.RawDataReadOnly() + first_split,
    num_cat_,
    device_counts,
    cat.bitset_slab, cat.bitset_stride,
    cat.bitset_inner_slab, cat.bitset_inner_stride,
    cat.lens,
    cuda_bitset_.RawData(),
    cuda_bitset_inner_.RawData(),
    cuda_cat_boundaries_.RawData(),
    cuda_cat_boundaries_inner_.RawData(),
    cuda_leaf_parent_.RawData(),
    cuda_leaf_depth_.RawData(),
    cuda_left_child_.RawData(),
    cuda_right_child_.RawData(),
    cuda_split_feature_inner_.RawData(),
    cuda_split_feature_.RawData(),
    cuda_split_gain_.RawData(),
    cuda_internal_weight_.RawData(),
    cuda_internal_value_.RawData(),
    cuda_internal_count_.RawData(),
    cuda_leaf_weight_.RawData(),
    cuda_leaf_value_.RawData(),
    cuda_leaf_count_.RawData(),
    cuda_decision_type_.RawData(),
    cuda_threshold_in_bin_.RawData(),
    cuda_threshold_.RawData());
}

// the categorical level record: ToHost's one-copy readback of the categorical record: [boundaries (num_cat + 1)]
// [inner boundaries (num_cat + 1)] [bitset words, words_bound slots] [inner bitset words, words_inner_bound slots];
// only the recorded words (boundaries[num_cat] and inner boundaries[num_cat] of them) are written
__global__ void PackCategoricalRecordKernel(const int num_cat, const int* boundaries, const int* boundaries_inner,
                                            const uint32_t* bitset, const uint32_t* bitset_inner, uint32_t* out,
                                            const size_t words_bound, const size_t words_inner_bound) {
  const size_t num_boundaries = static_cast<size_t>(num_cat) + 1;
  const size_t words = static_cast<size_t>(boundaries[num_cat]);
  const size_t words_inner = static_cast<size_t>(boundaries_inner[num_cat]);
  uint32_t* out_words = out + 2 * num_boundaries;
  uint32_t* out_words_inner = out_words + words_bound;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_boundaries; i += stride) {
    out[i] = static_cast<uint32_t>(boundaries[i]);
    out[num_boundaries + i] = static_cast<uint32_t>(boundaries_inner[i]);
  }
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < words && i < words_bound;
       i += stride) {
    out_words[i] = bitset[i];
  }
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < words_inner && i < words_inner_bound;
       i += stride) {
    out_words_inner[i] = bitset_inner[i];
  }
}

void CUDATree::LaunchPackCategoricalRecordKernel(uint32_t* out, const size_t words_bound,
                                                 const size_t words_inner_bound) {
  const size_t longest = std::max(std::max(words_bound, words_inner_bound), static_cast<size_t>(num_cat_) + 1);
  const int num_blocks = static_cast<int>(std::min<size_t>((longest + 255) / 256, 64));
  PackCategoricalRecordKernel<<<num_blocks, 256, 0, cuda_stream_>>>(
    num_cat_, cuda_cat_boundaries_.RawDataReadOnly(), cuda_cat_boundaries_inner_.RawDataReadOnly(),
    cuda_bitset_.RawDataReadOnly(), cuda_bitset_inner_.RawDataReadOnly(), out, words_bound, words_inner_bound);
}

__global__ void ShrinkageKernel(const double rate, double* cuda_leaf_value, const int num_leaves) {
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next kernel of the chain may get resident
  const int leaf_index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (leaf_index < num_leaves) {
    cuda_leaf_value[leaf_index] *= rate;
  }
}

void CUDATree::LaunchShrinkageKernel(const double rate, cudaStream_t stream) {
  const int num_threads_per_block = 1024;
  const int num_blocks = (num_leaves_ + num_threads_per_block - 1) / num_threads_per_block;
  ShrinkageKernel<<<num_blocks, num_threads_per_block, 0, stream>>>(rate, cuda_leaf_value_.RawData(), num_leaves_);
  if (leaf_value_dim_ > 1 && cuda_leaf_values_vec_.Size() > 0) {
    const int num_values = num_leaves_ * leaf_value_dim_;
    const int num_vec_blocks = (num_values + num_threads_per_block - 1) / num_threads_per_block;
    ShrinkageKernel<<<num_vec_blocks, num_threads_per_block, 0, stream>>>(rate, cuda_leaf_values_vec_.RawData(), num_values);
  }
}

__global__ void AddBiasKernel(const double val, double* cuda_leaf_value, const int num_leaves) {
  const int leaf_index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (leaf_index < num_leaves) {
    cuda_leaf_value[leaf_index] += val;
  }
}

void CUDATree::LaunchAddBiasKernel(const double val, cudaStream_t stream) {
  const int num_threads_per_block = 1024;
  const int num_blocks = (num_leaves_ + num_threads_per_block - 1) / num_threads_per_block;
  AddBiasKernel<<<num_blocks, num_threads_per_block, 0, stream>>>(val, cuda_leaf_value_.RawData(), num_leaves_);
  if (leaf_value_dim_ > 1 && cuda_leaf_values_vec_.Size() > 0) {
    const int num_values = num_leaves_ * leaf_value_dim_;
    const int num_vec_blocks = (num_values + num_threads_per_block - 1) / num_threads_per_block;
    AddBiasKernel<<<num_vec_blocks, num_threads_per_block, 0, stream>>>(val, cuda_leaf_values_vec_.RawData(), num_values);
  }
}

__global__ void SetVectorLeafValuesFromSplitKernel(
  const int left_leaf_index, const int right_leaf_index, const int leaf_value_dim,
  const CUDASplitInfo* cuda_split_info, double* cuda_leaf_values_vec) {
  const int target = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x);
  if (target < leaf_value_dim) {
    const double* payload = cuda_split_info->vec_payload;
    const double left_value = payload[kVecLeftValue * leaf_value_dim + target];
    const double right_value = payload[kVecRightValue * leaf_value_dim + target];
    cuda_leaf_values_vec[static_cast<size_t>(left_leaf_index) * leaf_value_dim + target] =
      isnan(left_value) ? 0.0 : left_value;
    cuda_leaf_values_vec[static_cast<size_t>(right_leaf_index) * leaf_value_dim + target] =
      isnan(right_value) ? 0.0 : right_value;
  }
}

// Batched form: blockIdx.y selects the split of the level's batch (its left and
// right leaf indices are the descriptor's leaf_index / num_leaves_at_split,
// exactly what SplitBatchKernel uses).
__global__ void SetVectorLeafValuesFromSplitBatchKernel(
  const CUDATreeBatchSplit* splits, const int num_splits, const int leaf_value_dim,
  double* cuda_leaf_values_vec) {
  const int split_index = static_cast<int>(blockIdx.y);
  if (split_index >= num_splits) {
    return;
  }
  const int target = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x);
  if (target < leaf_value_dim) {
    const CUDATreeBatchSplit& split = splits[split_index];
    const double* payload = split.split_info->vec_payload;
    const double left_value = payload[kVecLeftValue * leaf_value_dim + target];
    const double right_value = payload[kVecRightValue * leaf_value_dim + target];
    cuda_leaf_values_vec[static_cast<size_t>(split.leaf_index) * leaf_value_dim + target] =
      isnan(left_value) ? 0.0 : left_value;
    cuda_leaf_values_vec[static_cast<size_t>(split.num_leaves_at_split) * leaf_value_dim + target] =
      isnan(right_value) ? 0.0 : right_value;
  }
}

// The outputs a leaf held before its split become its node's: node = the tree's leaves before the split - 1. Runs before
// the kernels that overwrite the left child's outputs. splits == nullptr: one split of leaf_index whose right child is
// num_splits_or_right.
__global__ void RecordVectorInternalValuesKernel(
  const CUDATreeBatchSplit* splits, const int num_splits_or_right, const int leaf_index, const int leaf_value_dim,
  const double* cuda_leaf_values_vec, double* cuda_internal_values_vec) {
  const int split_index = static_cast<int>(blockIdx.y);
  const int target = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x);
  if (target >= leaf_value_dim || (splits != nullptr && split_index >= num_splits_or_right)) {
    return;
  }
  const int leaf = splits == nullptr ? leaf_index : splits[split_index].leaf_index;
  const int right = splits == nullptr ? num_splits_or_right : splits[split_index].num_leaves_at_split;
  cuda_internal_values_vec[static_cast<size_t>(right - 1) * leaf_value_dim + target] =
    cuda_leaf_values_vec[static_cast<size_t>(leaf) * leaf_value_dim + target];
}

void CUDATree::LaunchRecordVectorInternalValuesKernel(const CUDATreeBatchSplit* splits, const int num_splits,
                                                      const int leaf_index) {
  const int num_threads_per_block = 32;
  const dim3 grid_dim((leaf_value_dim_ + num_threads_per_block - 1) / num_threads_per_block,
                      splits == nullptr ? 1 : num_splits);
  RecordVectorInternalValuesKernel<<<grid_dim, num_threads_per_block, 0, cuda_stream_>>>(
    splits, num_splits, leaf_index, leaf_value_dim_, cuda_leaf_values_vec_.RawDataReadOnly(),
    cuda_internal_values_vec_.RawData());
}

void CUDATree::LaunchSetVectorLeafValuesFromSplitBatchKernel(const int num_splits) {
  const int num_threads_per_block = 32;
  const dim3 grid_dim((leaf_value_dim_ + num_threads_per_block - 1) / num_threads_per_block,
                      num_splits);
  SetVectorLeafValuesFromSplitBatchKernel<<<grid_dim, num_threads_per_block, 0, cuda_stream_>>>(
    cuda_batch_splits_.RawDataReadOnly(), num_splits, leaf_value_dim_,
    cuda_leaf_values_vec_.RawData());
}

void CUDATree::LaunchSetVectorLeafValuesFromSplitKernel(const int left_leaf_index,
  const int right_leaf_index, const CUDASplitInfo* cuda_split_info) {
  const int num_threads_per_block = 32;
  const int num_blocks = (leaf_value_dim_ + num_threads_per_block - 1) / num_threads_per_block;
  SetVectorLeafValuesFromSplitKernel<<<num_blocks, num_threads_per_block, 0, cuda_stream_>>>(
    left_leaf_index, right_leaf_index, leaf_value_dim_, cuda_split_info,
    cuda_leaf_values_vec_.RawData());
}

template <bool USE_INDICES, bool USE_PACKED>
__global__ void AddPredictionToScoreKernel(
  // dataset information
  const data_size_t num_data,
  uint8_t* const* cuda_data_by_column,
  const uint8_t* cuda_column_bit_type,
  const uint32_t* cuda_feature_min_bin,
  const uint32_t* cuda_feature_max_bin,
  const uint32_t* cuda_feature_offset,
  const uint32_t* cuda_feature_default_bin,
  const uint32_t* cuda_feature_most_freq_bin,
  const int* cuda_feature_to_column,
  // per-tree packed view (USE_PACKED only): per-column base pointer, per-row
  // byte stride and nibble shift into the row matrix; sparse-encoded columns
  // carry their own buffer at their real width (bit type 8/16/32)
  const uint8_t* const* cuda_packed_column_ptr,
  const int* cuda_packed_column_stride,
  const uint8_t* cuda_packed_column_shift,
  const uint8_t* cuda_packed_column_bit_type,
  const data_size_t* cuda_used_indices,
  // tree information
  const uint32_t* cuda_threshold_in_bin,
  const int8_t* cuda_decision_type,
  const int* cuda_split_feature_inner,
  const int* cuda_left_child,
  const int* cuda_right_child,
  const double* cuda_leaf_value,
  // vector-leaf outputs (nullptr in scalar mode): one traversal feeds every
  // target's score plane (plane stride == the dataset's total row count)
  const double* cuda_leaf_values_vec,
  const int leaf_value_dim,
  const data_size_t score_plane_stride,
  const uint32_t* cuda_bitset_inner,
  const int* cuda_cat_boundaries_inner,
  // output
  double* score,
  // non-null: write each row's leaf index here instead of adding to score (the linear-tree scorer)
  int* leaf_index_out) {
  const data_size_t inner_data_index = static_cast<data_size_t>(threadIdx.x + blockIdx.x * blockDim.x);
  if (inner_data_index < num_data) {
    const data_size_t data_index = USE_INDICES ? cuda_used_indices[inner_data_index] : inner_data_index;
    int node = 0;
    while (node >= 0) {
      const int split_feature_inner = cuda_split_feature_inner[node];
      const int column = cuda_feature_to_column[split_feature_inner];
      const uint32_t default_bin = cuda_feature_default_bin[split_feature_inner];
      const uint32_t most_freq_bin = cuda_feature_most_freq_bin[split_feature_inner];
      const uint32_t max_bin = cuda_feature_max_bin[split_feature_inner];
      const uint32_t min_bin = cuda_feature_min_bin[split_feature_inner];
      const uint32_t offset = cuda_feature_offset[split_feature_inner];
      const uint8_t column_bit_type = cuda_column_bit_type[column];
      // min_bin/max_bin index the RAW column, which may bundle several features;
      // default_bin, most_freq_bin and threshold_in_bin are all feature-local.
      // The row's bin is converted to feature-local below, so the NaN test needs
      // the feature-local max bin too -- comparing a converted bin against the
      // raw max_bin never matches, which routed every NaN row by value instead
      // of down the split's default direction.
      const uint32_t max_bin_local = max_bin - min_bin + offset;
      uint32_t bin = 0;
      if (USE_PACKED) {
        // the values match the classic gathered view byte for byte: the
        // gather kernel only copies these nibbles/bytes, so the bin logic
        // below is untouched.
        // Widths here are 4 (row-matrix nibble at a fixed shift, stride apart),
        // kStrided8ColumnBitType (a byte of the 8-bit row matrix, stride
        // apart), kNibbleColumnBitType (a column of the column-major nibble
        // copy, two rows per byte) or a sparse column's own 8/16/32.
        const uint8_t* base = cuda_packed_column_ptr[column];
        const uint8_t packed_bit_type = cuda_packed_column_bit_type[column];
        if (packed_bit_type == 4) {
          const size_t byte_index = static_cast<size_t>(data_index) *
            static_cast<size_t>(cuda_packed_column_stride[column]);
          bin = static_cast<uint32_t>((base[byte_index] >> cuda_packed_column_shift[column]) & 0xf);
        } else if (packed_bit_type == kStrided8ColumnBitType) {
          bin = static_cast<uint32_t>(base[static_cast<size_t>(data_index) *
                                           static_cast<size_t>(cuda_packed_column_stride[column])]);
        } else if (packed_bit_type == kBit1ColumnBitType) {
          bin = static_cast<uint32_t>((base[data_index >> 3] >> (data_index & 7)) & 0x1u);
        } else if (packed_bit_type == kBit2ColumnBitType) {
          bin = static_cast<uint32_t>((base[data_index >> 2] >> ((data_index & 3) << 1)) & 0x3u);
        } else if (packed_bit_type == kNibbleColumnBitType) {
          bin = static_cast<uint32_t>((base[data_index >> 1] >> ((data_index & 1) << 2)) & 0xf);
        } else if (packed_bit_type == kSparse8ColumnBitType ||
                   packed_bit_type == kSparse16ColumnBitType ||
                   packed_bit_type == kSparse32ColumnBitType) {
          bin = ReadCUDASparseColumnBinByType(base, packed_bit_type, data_index);
        } else if (packed_bit_type == 8) {
          bin = static_cast<uint32_t>(base[data_index]);
        } else if (packed_bit_type == 16) {
          bin = static_cast<uint32_t>((reinterpret_cast<const uint16_t*>(base))[data_index]);
        } else {
          bin = static_cast<uint32_t>((reinterpret_cast<const uint32_t*>(base))[data_index]);
        }
      } else if (column_bit_type == 8) {
        bin = static_cast<uint32_t>((reinterpret_cast<const uint8_t*>(cuda_data_by_column[column]))[data_index]);
      } else if (column_bit_type == kBit1ColumnBitType) {
        const uint8_t packed =
          (reinterpret_cast<const uint8_t*>(cuda_data_by_column[column]))[data_index >> 3];
        bin = static_cast<uint32_t>((packed >> (data_index & 7)) & 0x1u);
      } else if (column_bit_type == kBit2ColumnBitType) {
        const uint8_t packed =
          (reinterpret_cast<const uint8_t*>(cuda_data_by_column[column]))[data_index >> 2];
        bin = static_cast<uint32_t>((packed >> ((data_index & 3) << 1)) & 0x3u);
      } else if (column_bit_type == kNibbleColumnBitType) {
        // two rows per byte; see kNibbleColumnBitType
        const uint8_t packed =
          (reinterpret_cast<const uint8_t*>(cuda_data_by_column[column]))[data_index >> 1];
        bin = static_cast<uint32_t>((packed >> ((data_index & 1) << 2)) & 0xf);
      } else if (column_bit_type == kSparse8ColumnBitType ||
                 column_bit_type == kSparse16ColumnBitType ||
                 column_bit_type == kSparse32ColumnBitType) {
        bin = ReadCUDASparseColumnBinByType(cuda_data_by_column[column], column_bit_type, data_index);
      } else if (column_bit_type == 16) {
        bin = static_cast<uint32_t>((reinterpret_cast<const uint16_t*>(cuda_data_by_column[column]))[data_index]);
      } else if (column_bit_type == 32) {
        bin = static_cast<uint32_t>((reinterpret_cast<const uint32_t*>(cuda_data_by_column[column]))[data_index]);
      }
      if (bin >= min_bin && bin <= max_bin) {
        bin = bin - min_bin + offset;
      } else {
        bin = most_freq_bin;
      }
      const int8_t decision_type = cuda_decision_type[node];
      if (GetDecisionTypeCUDA(decision_type, kCategoricalMask)) {
        int cat_idx = static_cast<int>(cuda_threshold_in_bin[node]);
        if (FindInBitsetCUDA(cuda_bitset_inner + cuda_cat_boundaries_inner[cat_idx],
                             cuda_cat_boundaries_inner[cat_idx + 1] - cuda_cat_boundaries_inner[cat_idx], bin)) {
          node = cuda_left_child[node];
        } else {
          node = cuda_right_child[node];
        }
      } else {
        const uint32_t threshold_in_bin = cuda_threshold_in_bin[node];
        const int8_t missing_type = GetMissingTypeCUDA(decision_type);
        const bool default_left = ((decision_type & kDefaultLeftMask) > 0);
        if ((missing_type == 1 && bin == default_bin) || (missing_type == 2 && bin == max_bin_local)) {
          if (default_left) {
            node = cuda_left_child[node];
          } else {
            node = cuda_right_child[node];
          }
        } else {
          if (bin <= threshold_in_bin) {
            node = cuda_left_child[node];
          } else {
            node = cuda_right_child[node];
          }
        }
      }
    }
    if (leaf_index_out != nullptr) {
      leaf_index_out[data_index] = ~node;
    } else if (cuda_leaf_values_vec == nullptr) {
      score[data_index] += cuda_leaf_value[~node];
    } else {
      const int leaf = ~node;
      for (int target = 0; target < leaf_value_dim; ++target) {
        score[static_cast<size_t>(target) * score_plane_stride + data_index] +=
          cuda_leaf_values_vec[static_cast<size_t>(leaf) * leaf_value_dim + target];
      }
    }
  }
}

// cuda_plan key oob_node_table: one internal node's pre-resolved column access and routing values, packed on the host
// from the tree's host arrays and the dataset's CUDAColumnData (normal or packed per-tree view). Pre-resolving the
// device column pointer, stride, shift, and bit type eliminates 2-4 dependent per-level pointer-chase loads and removes
// EnsurePackedViewOnDevice()'s 4 synchronous H2D uploads per bagged tree. Supports numerical, categorical (inline
// <=64-bin bitsets with zero external reads, external packed bitsets for >64 bins), and vector-leaf trees in one
// unified 48-byte (3 x 16-byte vector load) node format.
struct alignas(16) CUDAScoreNode {
  // Word 0 (16 bytes): pre-resolved device column base pointer + stride + packed metadata
  uint64_t col_ptr_addr;     // reinterpret_cast<uintptr_t>(col_ptr)
  uint64_t stride_and_meta;  // low 32: col_stride; high 32: [0..7]=bit_type, [8..15]=shift, [16..23]=flags
  // Word 1 (16 bytes): feature-local bin conversion
  uint32_t min_bin;
  uint32_t max_bin;
  uint32_t delta;            // offset - min_bin: bin - min_bin + offset == bin + delta (uint32 wrap)
  uint32_t most_freq_bin;
  // Word 2 (16 bytes): decision parameters + children
  // Numerical:    param0 = missing_bin,   param1 = threshold
  // Cat inline:   param0 = bitset word 0, param1 = bitset word 1 (0 if len <= 1)
  // Cat external: param0 = bitset_offset, param1 = bitset_len (in uint32 words)
  uint32_t param0;
  uint32_t param1;
  int32_t left_child;
  int32_t right_child;
};
static_assert(sizeof(CUDAScoreNode) == 48, "CUDAScoreNode is read as three 16-byte words");
static_assert(sizeof(const uint8_t*) <= sizeof(uint64_t), "Device column pointer must fit in uint64_t");
static_assert(offsetof(CUDAScoreNode, col_ptr_addr) == 0 &&
              offsetof(CUDAScoreNode, stride_and_meta) == 8 &&
              offsetof(CUDAScoreNode, min_bin) == 16 &&
              offsetof(CUDAScoreNode, max_bin) == 20 &&
              offsetof(CUDAScoreNode, delta) == 24 &&
              offsetof(CUDAScoreNode, most_freq_bin) == 28 &&
              offsetof(CUDAScoreNode, param0) == 32 &&
              offsetof(CUDAScoreNode, param1) == 36 &&
              offsetof(CUDAScoreNode, left_child) == 40 &&
              offsetof(CUDAScoreNode, right_child) == 44,
              "CUDAScoreNode layout must match vectorized __ldg loads");
constexpr uint32_t kScoreNodeHasMissing = 1u;
constexpr uint32_t kScoreNodeDefaultLeft = 2u;
constexpr uint32_t kScoreNodeIsCat = 4u;
constexpr uint32_t kScoreNodeCatExternal = 8u;

// Unified node-table traversal for numerical, categorical, scalar, and vector-leaf trees on both
// standard per-column views and packed per-tree OOB views. Produces 100% bit-identical routing and
// score updates to AddPredictionToScoreKernel.
template <bool USE_INDICES, bool HAS_CAT, bool IS_VEC_LEAF>
__global__ void AddPredictionToScoreNodeTableKernel(
  const data_size_t num_data,
  const data_size_t* __restrict__ cuda_used_indices,
  const CUDAScoreNode* nodes,
  const uint32_t* cat_bitsets,
  const double* __restrict__ cuda_leaf_value,
  const double* __restrict__ cuda_leaf_values_vec,
  const int leaf_value_dim,
  const data_size_t score_plane_stride,
  double* __restrict__ score,
  int* __restrict__ leaf_index_out) {
  const size_t inner_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (inner_idx >= static_cast<size_t>(num_data)) {
    return;
  }
  const data_size_t data_index =
      USE_INDICES ? __ldg(cuda_used_indices + inner_idx) : static_cast<data_size_t>(inner_idx);
  int node = 0;
  while (node >= 0) {
    const uint8_t* node_bytes = reinterpret_cast<const uint8_t*>(nodes + node);
    const ulonglong2 w0 = __ldg(reinterpret_cast<const ulonglong2*>(node_bytes));
    const uint8_t* col_ptr = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(w0.x));
    const uint32_t col_stride = static_cast<uint32_t>(w0.y);
    const uint32_t col_meta = static_cast<uint32_t>(w0.y >> 32);
    const uint32_t bit_type = col_meta & 0xffu;
    // Issue the column data load before w1/w2 so DRAM latency overlaps with node metadata loads.
    uint32_t bin = 0;
    if (bit_type == 8u) {
      bin = static_cast<uint32_t>(__ldg(col_ptr + data_index));
    } else if (bit_type == kBit1ColumnBitType) {
      const uint8_t packed = __ldg(col_ptr + (data_index >> 3));
      bin = static_cast<uint32_t>((packed >> (data_index & 7)) & 0x1u);
    } else if (bit_type == kBit2ColumnBitType) {
      const uint8_t packed = __ldg(col_ptr + (data_index >> 2));
      bin = static_cast<uint32_t>((packed >> ((data_index & 3) << 1)) & 0x3u);
    } else if (bit_type == kNibbleColumnBitType) {
      const uint8_t packed = __ldg(col_ptr + (data_index >> 1));
      bin = static_cast<uint32_t>((packed >> ((data_index & 1) << 2)) & 0xfu);
    } else if (bit_type == kSparse8ColumnBitType ||
               bit_type == kSparse16ColumnBitType ||
               bit_type == kSparse32ColumnBitType) {
      bin = ReadCUDASparseColumnBinByType(col_ptr, static_cast<uint8_t>(bit_type), data_index);
    } else if (USE_INDICES && bit_type == 4u) {
      const uint32_t col_shift = (col_meta >> 8) & 0xffu;
      const size_t byte_index = static_cast<size_t>(data_index) * static_cast<size_t>(col_stride);
      bin = static_cast<uint32_t>((__ldg(col_ptr + byte_index) >> col_shift) & 0xfu);
    } else if (USE_INDICES && bit_type == kStrided8ColumnBitType) {
      const size_t byte_index = static_cast<size_t>(data_index) * static_cast<size_t>(col_stride);
      bin = static_cast<uint32_t>(__ldg(col_ptr + byte_index));
    } else if (bit_type == 16u) {
      bin = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(col_ptr) + data_index));
    } else {
      bin = __ldg(reinterpret_cast<const uint32_t*>(col_ptr) + data_index);
    }
    const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(node_bytes + 16));
    const uint4 w2 = __ldg(reinterpret_cast<const uint4*>(node_bytes + 32));
    const uint32_t min_bin = w1.x;
    const uint32_t max_bin = w1.y;
    bin = (bin >= min_bin && bin <= max_bin) ? (bin + w1.z) : w1.w;
    const uint32_t flags = (col_meta >> 16) & 0xffu;
    bool go_left;
    if constexpr (HAS_CAT) {
      if ((flags & kScoreNodeIsCat) != 0u) {
        if ((flags & kScoreNodeCatExternal) == 0u) {
          if (bin < 64u) {
            const uint32_t word = (bin < 32u) ? w2.x : w2.y;
            go_left = ((word >> (bin & 31u)) & 1u) != 0u;
          } else {
            go_left = false;
          }
        } else {
          const uint32_t word_idx = bin >> 5;
          go_left = (word_idx < w2.y) &&
                    (((__ldg(cat_bitsets + w2.x + word_idx) >> (bin & 31u)) & 1u) != 0u);
        }
      } else {
        if ((flags & kScoreNodeHasMissing) != 0u && bin == w2.x) {
          go_left = (flags & kScoreNodeDefaultLeft) != 0u;
        } else {
          go_left = bin <= w2.y;
        }
      }
    } else {
      if ((flags & kScoreNodeHasMissing) != 0u && bin == w2.x) {
        go_left = (flags & kScoreNodeDefaultLeft) != 0u;
      } else {
        go_left = bin <= w2.y;
      }
    }
    node = go_left ? static_cast<int>(w2.z) : static_cast<int>(w2.w);
  }
  const int leaf = ~node;
  if (leaf_index_out != nullptr) {
    leaf_index_out[data_index] = leaf;
    return;
  }
  if constexpr (!IS_VEC_LEAF) {
    score[data_index] += __ldg(cuda_leaf_value + leaf);
  } else {
    const double* leaf_vec = cuda_leaf_values_vec + static_cast<size_t>(leaf) * leaf_value_dim;
    for (int target = 0; target < leaf_value_dim; ++target) {
      score[static_cast<size_t>(target) * score_plane_stride + data_index] += __ldg(leaf_vec + target);
    }
  }
}

void LaunchScoreNodeTableDispatch(
    const bool use_indices,
    const bool has_cat_node,
    const bool is_vec_leaf,
    const int num_blocks,
    const int block_size,
    const data_size_t num_data,
    const data_size_t* used_data_indices,
    const CUDAScoreNode* nodes,
    const uint32_t* cat_bitsets,
    const double* cuda_leaf_value,
    const double* cuda_leaf_values_vec,
    const int leaf_value_dim,
    const data_size_t score_plane_stride,
    double* score,
    int* leaf_index_out,
    cudaStream_t stream) {
  const int key = (use_indices ? 4 : 0) | (has_cat_node ? 2 : 0) | (is_vec_leaf ? 1 : 0);
  switch (key) {
    case 0:
      AddPredictionToScoreNodeTableKernel<false, false, false><<<num_blocks, block_size, 0, stream>>>(
          num_data, nullptr, nodes, cat_bitsets, cuda_leaf_value, cuda_leaf_values_vec,
          leaf_value_dim, score_plane_stride, score, leaf_index_out);
      break;
    case 1:
      AddPredictionToScoreNodeTableKernel<false, false, true><<<num_blocks, block_size, 0, stream>>>(
          num_data, nullptr, nodes, cat_bitsets, cuda_leaf_value, cuda_leaf_values_vec,
          leaf_value_dim, score_plane_stride, score, leaf_index_out);
      break;
    case 2:
      AddPredictionToScoreNodeTableKernel<false, true, false><<<num_blocks, block_size, 0, stream>>>(
          num_data, nullptr, nodes, cat_bitsets, cuda_leaf_value, cuda_leaf_values_vec,
          leaf_value_dim, score_plane_stride, score, leaf_index_out);
      break;
    case 3:
      AddPredictionToScoreNodeTableKernel<false, true, true><<<num_blocks, block_size, 0, stream>>>(
          num_data, nullptr, nodes, cat_bitsets, cuda_leaf_value, cuda_leaf_values_vec,
          leaf_value_dim, score_plane_stride, score, leaf_index_out);
      break;
    case 4:
      AddPredictionToScoreNodeTableKernel<true, false, false><<<num_blocks, block_size, 0, stream>>>(
          num_data, used_data_indices, nodes, cat_bitsets, cuda_leaf_value, cuda_leaf_values_vec,
          leaf_value_dim, score_plane_stride, score, leaf_index_out);
      break;
    case 5:
      AddPredictionToScoreNodeTableKernel<true, false, true><<<num_blocks, block_size, 0, stream>>>(
          num_data, used_data_indices, nodes, cat_bitsets, cuda_leaf_value, cuda_leaf_values_vec,
          leaf_value_dim, score_plane_stride, score, leaf_index_out);
      break;
    case 6:
      AddPredictionToScoreNodeTableKernel<true, true, false><<<num_blocks, block_size, 0, stream>>>(
          num_data, used_data_indices, nodes, cat_bitsets, cuda_leaf_value, cuda_leaf_values_vec,
          leaf_value_dim, score_plane_stride, score, leaf_index_out);
      break;
    default:
      AddPredictionToScoreNodeTableKernel<true, true, true><<<num_blocks, block_size, 0, stream>>>(
          num_data, used_data_indices, nodes, cat_bitsets, cuda_leaf_value, cuda_leaf_values_vec,
          leaf_value_dim, score_plane_stride, score, leaf_index_out);
      break;
  }
}

struct ScopedCUDADeviceGuard {
  int prev_device = -1;
  bool switched = false;
  explicit ScopedCUDADeviceGuard(const int target_device) {
    if (target_device >= 0) {
      CUDASUCCESS_OR_FATAL(cudaGetDevice(&prev_device));
      if (prev_device != target_device) {
        SetCUDADevice(target_device, __FILE__, __LINE__);
        switched = true;
      }
    }
  }
  ~ScopedCUDADeviceGuard() {
    if (switched) {
      (void)cudaSetDevice(prev_device);
    }
  }
};

template <bool USE_INDICES>
__global__ void AddConstantLeafToScoreKernel(const data_size_t num_data, const data_size_t* cuda_used_indices,
                                             const double value, double* score) {
  const data_size_t i = static_cast<data_size_t>(threadIdx.x + blockIdx.x * blockDim.x);
  if (i < num_data) {
    score[USE_INDICES ? cuda_used_indices[i] : i] += value;
  }
}

struct ObliqueScoreColDesc {
  uint64_t col_ptr_addr;
  uint32_t col_stride;
  uint8_t bit_type;
  uint8_t col_shift;
  uint8_t has_nan_bin;
  uint8_t pad;
  uint32_t min_bin;
  uint32_t max_bin;
  uint32_t delta;
  uint32_t most_freq_bin;
  int32_t num_bin;
  uint32_t lut_offset;
  uint64_t raw_ptr_addr;
};

struct ObliqueScoreTerm {
  int32_t col_slot;
  int32_t pad;
  double weight;
  double impute;
};

struct ObliqueScoreNode {
  int32_t is_oblique;  // 1=oblique, 0=numerical, 2=categorical
  int32_t param_begin;  // oblique term start (or cat word start, or col_slot for numerical)
  int32_t param_end;    // oblique term end (or cat word count, or missing_bin for numerical)
  int32_t flags;        // for numerical: bit0=has_missing, bit1=default_left; for cat: col_slot
  uint32_t thr_bin;
  int32_t left_child;
  int32_t right_child;
  int32_t pad;
  double threshold;
};

__device__ __forceinline__ uint32_t ObliqueScoreLoadBin(const ObliqueScoreColDesc& d, const data_size_t row) {
  const uint8_t* ptr = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(d.col_ptr_addr));
  uint32_t bin = 0;
  if (d.bit_type == 8u) {
    bin = static_cast<uint32_t>(__ldg(ptr + row));
  } else if (d.bit_type == kBit1ColumnBitType) {
    const uint8_t packed = __ldg(ptr + (row >> 3));
    bin = static_cast<uint32_t>((packed >> (row & 7)) & 0x1u);
  } else if (d.bit_type == kBit2ColumnBitType) {
    const uint8_t packed = __ldg(ptr + (row >> 2));
    bin = static_cast<uint32_t>((packed >> ((row & 3) << 1)) & 0x3u);
  } else if (d.bit_type == kNibbleColumnBitType) {
    const uint8_t packed = __ldg(ptr + (row >> 1));
    bin = static_cast<uint32_t>((packed >> ((row & 1) << 2)) & 0xfu);
  } else if (d.bit_type == kSparse8ColumnBitType ||
             d.bit_type == kSparse16ColumnBitType ||
             d.bit_type == kSparse32ColumnBitType) {
    bin = ReadCUDASparseColumnBinByType(ptr, static_cast<uint8_t>(d.bit_type), row);
  } else if (d.bit_type == 4u) {
    bin = static_cast<uint32_t>((__ldg(ptr + static_cast<size_t>(row) * d.col_stride) >> d.col_shift) & 0xfu);
  } else if (d.bit_type == kStrided8ColumnBitType) {
    bin = static_cast<uint32_t>(__ldg(ptr + static_cast<size_t>(row) * d.col_stride));
  } else if (d.bit_type == 16u) {
    bin = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(ptr) + row));
  } else {
    bin = __ldg(reinterpret_cast<const uint32_t*>(ptr) + row);
  }
  bin = (bin >= d.min_bin && bin <= d.max_bin) ? (bin + d.delta) : d.most_freq_bin;
  if (bin >= static_cast<uint32_t>(d.num_bin)) {
    bin = d.most_freq_bin < static_cast<uint32_t>(d.num_bin) ? d.most_freq_bin : 0u;
  }
  return bin;
}

template <bool USE_INDICES>
__global__ void AddPredictionToScoreObliqueKernel(
    const data_size_t num_data,
    const data_size_t* __restrict__ used_indices,
    const ObliqueScoreNode* __restrict__ nodes,
    const ObliqueScoreTerm* __restrict__ terms,
    const ObliqueScoreColDesc* __restrict__ cols,
    const double* __restrict__ bin_lut,
    const uint32_t* __restrict__ cat_words,
    const double* __restrict__ leaf_values,
    double* __restrict__ score,
    int* __restrict__ leaf_index_out) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<size_t>(num_data)) {
    return;
  }
  const data_size_t row = USE_INDICES ? __ldg(used_indices + i) : static_cast<data_size_t>(i);
  int node = 0;
  while (node >= 0) {
    const ObliqueScoreNode n = nodes[node];
    bool go_left = false;
    if (n.is_oblique == 1) {
      double acc = 0.0;
      for (int k = n.param_begin; k < n.param_end; ++k) {
        const ObliqueScoreTerm t = terms[k];
        double v = t.impute;
        if (t.col_slot >= 0) {
          const ObliqueScoreColDesc cd = cols[t.col_slot];
          if (cd.raw_ptr_addr != 0ULL) {
            const double* raw_ptr = reinterpret_cast<const double*>(static_cast<uintptr_t>(cd.raw_ptr_addr));
            const double rv = __ldg(raw_ptr + row);
            if (!isnan(rv)) {
              v = rv;
            }
          } else {
            const uint32_t bin = ObliqueScoreLoadBin(cd, row);
            if (!(cd.has_nan_bin != 0u && bin == static_cast<uint32_t>(cd.num_bin - 1))) {
              v = __ldg(bin_lut + cd.lut_offset + bin);
            }
          }
        }
        acc += t.weight * v;
      }
      go_left = (acc <= n.threshold);
    } else if (n.is_oblique == 2) {
      const ObliqueScoreColDesc cd = cols[n.flags];
      const uint32_t bin = ObliqueScoreLoadBin(cd, row);
      const uint32_t word_idx = bin >> 5;
      go_left = (static_cast<int>(word_idx) < n.param_end) &&
                (((__ldg(cat_words + n.param_begin + word_idx) >> (bin & 31u)) & 1u) != 0u);
    } else {
      const ObliqueScoreColDesc cd = cols[n.param_begin];
      const uint32_t bin = ObliqueScoreLoadBin(cd, row);
      if ((n.flags & 1) != 0 && bin == static_cast<uint32_t>(n.param_end)) {
        go_left = ((n.flags & 2) != 0);
      } else {
        go_left = (bin <= n.thr_bin);
      }
    }
    node = go_left ? n.left_child : n.right_child;
  }
  const int leaf = ~node;
  if (leaf_index_out != nullptr) {
    leaf_index_out[row] = leaf;
  } else {
    score[row] += __ldg(leaf_values + leaf);
  }
}

void CUDATree::LaunchAddPredictionToScoreKernel(
  const Dataset* data,
  const data_size_t* used_data_indices,
  data_size_t num_data,
  double* score,
  int* leaf_index_out,
  cudaStream_t stream,
  CUDAColumnData::ScoreNodeStaging* score_staging) const {
  if (num_data <= 0) {
    return;
  }
  if (num_leaves_ <= 1 && !is_linear_ && leaf_index_out == nullptr) {
    // A stump has no internal node: the traversal below would read split_feature_inner[0] of an empty tree (a null
    // device pointer). Every row gets the leaf value, as Tree::AddPredictionToScore does on the host. GBDT scores
    // stumps this way when it rebuilds a score from the model (ResetTrainingData, a new validation set).
    const int num_blocks = CUDABlockCount(num_data, num_threads_per_block_add_prediction_to_score_);
    const int dim = std::max(leaf_value_dim_, 1);
    for (int target = 0; target < dim; ++target) {
      const double value = leaf_value_dim_ > 1 ? leaf_values_vec_[target] : leaf_value_[0];
      if (value == 0.0) {
        continue;
      }
      double* plane = score + static_cast<size_t>(target) * static_cast<size_t>(data->num_data());
      if (used_data_indices == nullptr) {
        AddConstantLeafToScoreKernel<false><<<num_blocks, num_threads_per_block_add_prediction_to_score_, 0, stream>>>(
          num_data, nullptr, value, plane);
      } else {
        AddConstantLeafToScoreKernel<true><<<num_blocks, num_threads_per_block_add_prediction_to_score_, 0, stream>>>(
          num_data, used_data_indices, value, plane);
      }
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    return;
  }
  const CUDAColumnData* cuda_column_data = data->cuda_column_data();
  // A launch with used_data_indices on the TRAIN data is the out-of-bag score
  // update of the tree trained this very iteration (nothing else scores a row
  // subset), so a live packed per-tree view is that tree's own view and the
  // packed kernel variant traverses it directly — no classic per-column
  // gather. Every other caller scores against a plain per-column view.
  const bool packed_serves_oob =
    cuda_column_data->packed_column_view_active() && used_data_indices != nullptr;
  if (!packed_serves_oob) {
    // This kernel may traverse ANY tree, including one grown many iterations ago
    // (DART re-scores dropped trees). Under feature_fraction the tree learner
    // publishes a per-tree compact column view: columns the current tree did not
    // sample are null, and the sampled ones point into a scratch buffer the next
    // tree overwrites. Traversing an older tree against that view dereferences a
    // null column ("an illegal memory access was encountered") or, when the
    // pointer happens to be live, silently reads another tree's bins. Put the
    // original per-column table back; the learner reinstalls its view per tree.
    // A tree still holding live device arrays is the one being grown right now,
    // so the view in force is the one it was grown under and serves it as-is.
    const bool host_structure_authoritative = cuda_split_feature_inner_.Size() == 0;
    bool view_serves_this_tree = cuda_column_data->original_column_view_active() ||
                                 (!cuda_column_data->packed_column_view_active() &&
                                  !host_structure_authoritative);
    if (!view_serves_this_tree && host_structure_authoritative &&
        !cuda_column_data->packed_column_view_active() &&
        static_cast<int>(split_feature_inner_.size()) >= num_leaves_ - 1) {
      view_serves_this_tree = true;
      for (int node = 0; node < num_leaves_ - 1; ++node) {
        if (!cuda_column_data->ColumnAvailableInCurrentView(
                cuda_column_data->feature_to_column(split_feature_inner_[node]))) {
          view_serves_this_tree = false;
          break;
        }
      }
    }
    if (!view_serves_this_tree) {
      if (!cuda_column_data->has_original_column_view()) {
        // Reaching here means an OLDER tree — DART re-scoring a dropped tree
        // whose sampled columns are no longer materialized (the freshly trained
        // tree's out-of-bag pass is served by the packed branch above).
        Log::Fatal("Scoring a previously trained tree on CUDA needs the full "
                   "per-column data, which was skipped because it would not fit "
                   "in GPU memory. This configuration (e.g. DART on a very wide "
                   "dataset) needs fewer features or device_type=cpu.");
      }
      const_cast<CUDAColumnData*>(cuda_column_data)->RestoreOriginalColumnView();
    }
  }
  const int num_blocks = CUDABlockCount(num_data, num_threads_per_block_add_prediction_to_score_);
  if (num_oblique_ > 0 && num_leaves_ > 1) {
    if (!data->has_raw()) {
      Log::Fatal("Scoring a sparse oblique tree on a Dataset requires raw feature values "
                 "(construct the Dataset with split_axis=sparse_oblique or reference=train_set).");
    }
    const int num_nodes = num_leaves_ - 1;
    std::vector<int> used_real_feats;
    std::unordered_map<int, int> real_to_slot;
    auto reg_feat = [&](int rf) -> int {
      auto it = real_to_slot.find(rf);
      if (it != real_to_slot.end()) return it->second;
      const int s = static_cast<int>(used_real_feats.size());
      real_to_slot[rf] = s;
      used_real_feats.push_back(rf);
      return s;
    };
    for (int u = 0; u < num_nodes; ++u) {
      if (!GetDecisionType(decision_type_[u], kObliqueMask)) {
        reg_feat(split_feature_[u]);
      }
    }
    for (int rf : oblique_features_) {
      reg_feat(rf);
    }

    std::vector<ObliqueScoreColDesc> h_cols(used_real_feats.size());
    std::vector<double> h_lut;
    std::vector<int> raw_upload_slots;
    std::vector<int> raw_upload_inners;
    for (size_t s = 0; s < used_real_feats.size(); ++s) {
      const int inner = data->InnerFeatureIndex(used_real_feats[s]);
      ObliqueScoreColDesc cd{};
      if (inner >= 0) {
        const int col = cuda_column_data->feature_to_column(inner);
        const uint8_t* ptr = packed_serves_oob ? cuda_column_data->packed_column_data(col)
                                               : cuda_column_data->GetColumnData(col);
        uint8_t bt = packed_serves_oob ? cuda_column_data->packed_column_bit_type(col)
                                       : cuda_column_data->column_bit_type(col);
        uint32_t stride = packed_serves_oob ? static_cast<uint32_t>(std::max(0, cuda_column_data->packed_column_stride(col))) : 0u;
        uint8_t shift = packed_serves_oob ? cuda_column_data->packed_column_shift(col) : 0u;
        if (ptr == nullptr) {
          ptr = cuda_column_data->OriginalColumnPointer(col);
          bt = cuda_column_data->original_column_bit_type(col);
          stride = 0;
          shift = 0;
        }
        const BinMapper* bm = data->FeatureBinMapper(inner);
        const int nb = bm->num_bin();
        cd.col_ptr_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
        cd.col_stride = stride;
        cd.bit_type = bt;
        cd.col_shift = shift;
        cd.has_nan_bin = (bm->missing_type() == MissingType::NaN) ? 1u : 0u;
        cd.min_bin = cuda_column_data->feature_min_bin(inner);
        cd.max_bin = cuda_column_data->feature_max_bin(inner);
        cd.delta = cuda_column_data->feature_offset(inner) - cd.min_bin;
        cd.most_freq_bin = cuda_column_data->feature_most_freq_bin(inner);
        cd.num_bin = nb;
        cd.lut_offset = static_cast<uint32_t>(h_lut.size());
        cd.raw_ptr_addr = 0ULL;
        if (data->has_raw() && bm->bin_type() == BinType::NumericalBin && data->raw_index(inner) != nullptr) {
          raw_upload_slots.push_back(static_cast<int>(s));
          raw_upload_inners.push_back(inner);
        } else {
          for (int b = 0; b < nb; ++b) {
            h_lut.push_back((cd.has_nan_bin && b == nb - 1) ? 0.0 : bm->BinRepresentativeValue(static_cast<uint32_t>(b)));
          }
        }
      }
      h_cols[s] = cd;
    }

    const size_t data_num_rows = static_cast<size_t>(data->num_data());
    CUDAVector<double> d_raw_cols;
    if (!raw_upload_slots.empty() && data_num_rows > 0) {
      d_raw_cols.Resize(raw_upload_slots.size() * data_num_rows);
      std::vector<double> widen_buf;
      for (size_t i = 0; i < raw_upload_slots.size(); ++i) {
        double* dst = d_raw_cols.RawData() + i * data_num_rows;
        const int inner = raw_upload_inners[i];
        const double* src_d = data->raw_index_double(inner);
        if (src_d != nullptr) {
          CopyFromHostToCUDADeviceAsync<double>(dst, src_d, data_num_rows, stream, __FILE__, __LINE__);
        } else {
          widen_buf.resize(data_num_rows);
          const float* src_f = data->raw_index(inner);
          for (size_t r = 0; r < data_num_rows; ++r) {
            widen_buf[r] = static_cast<double>(src_f[r]);
          }
          CopyFromHostToCUDADevice<double>(dst, widen_buf.data(), data_num_rows, __FILE__, __LINE__);
        }
        h_cols[static_cast<size_t>(raw_upload_slots[i])].raw_ptr_addr =
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst));
      }
    }

    std::vector<ObliqueScoreTerm> h_terms(oblique_features_.size());
    for (size_t k = 0; k < oblique_features_.size(); ++k) {
      const int s = real_to_slot[oblique_features_[k]];
      const bool valid_col = (h_cols[static_cast<size_t>(s)].raw_ptr_addr != 0ULL ||
                              h_cols[static_cast<size_t>(s)].col_ptr_addr != 0ULL);
      h_terms[k] = ObliqueScoreTerm{valid_col ? s : -1, 0,
                                    oblique_weights_[k], oblique_imputes_[k]};
    }
    std::vector<ObliqueScoreNode> h_nodes(static_cast<size_t>(num_nodes));
    std::vector<uint32_t> h_cats;
    for (int u = 0; u < num_nodes; ++u) {
      ObliqueScoreNode node_desc{};
      node_desc.left_child = left_child_[u];
      node_desc.right_child = right_child_[u];
      if (GetDecisionType(decision_type_[u], kObliqueMask)) {
        const int ob_idx = oblique_node_idx_[u];
        node_desc.is_oblique = 1;
        node_desc.param_begin = oblique_boundaries_[ob_idx];
        node_desc.param_end = oblique_boundaries_[ob_idx + 1];
        node_desc.threshold = threshold_[u];
      } else if (GetDecisionType(decision_type_[u], kCategoricalMask)) {
        const int ci = static_cast<int>(threshold_in_bin_[u]);
        const int b0 = cat_boundaries_inner_[ci];
        const int b1 = cat_boundaries_inner_[ci + 1];
        node_desc.is_oblique = 2;
        node_desc.param_begin = static_cast<int32_t>(h_cats.size());
        node_desc.param_end = b1 - b0;
        node_desc.flags = real_to_slot[split_feature_[u]];
        h_cats.insert(h_cats.end(), cat_threshold_inner_.begin() + b0, cat_threshold_inner_.begin() + b1);
      } else {
        const int s = real_to_slot[split_feature_[u]];
        const int inner = data->InnerFeatureIndex(split_feature_[u]);
        const BinMapper* bm = data->FeatureBinMapper(inner);
        node_desc.is_oblique = 0;
        node_desc.param_begin = s;
        node_desc.thr_bin = threshold_in_bin_[u];
        const uint8_t mt = GetMissingType(decision_type_[u]);
        node_desc.flags = (mt != MissingType::None ? 1 : 0) | (GetDecisionType(decision_type_[u], kDefaultLeftMask) ? 2 : 0);
        node_desc.param_end = (mt == MissingType::Zero) ? static_cast<int32_t>(bm->GetDefaultBin())
                       : (mt == MissingType::NaN ? static_cast<int32_t>(bm->num_bin() - 1) : -1);
      }
      h_nodes[static_cast<size_t>(u)] = node_desc;
    }

    CUDAVector<ObliqueScoreNode> d_nodes(h_nodes.size());
    CUDAVector<ObliqueScoreTerm> d_terms(std::max<size_t>(1, h_terms.size()));
    CUDAVector<ObliqueScoreColDesc> d_cols(std::max<size_t>(1, h_cols.size()));
    CUDAVector<double> d_lut(std::max<size_t>(1, h_lut.size()));
    CUDAVector<uint32_t> d_cats(std::max<size_t>(1, h_cats.size()));
    CopyFromHostToCUDADeviceAsync<ObliqueScoreNode>(d_nodes.RawData(), h_nodes.data(), h_nodes.size(), stream, __FILE__, __LINE__);
    if (!h_terms.empty()) CopyFromHostToCUDADeviceAsync<ObliqueScoreTerm>(d_terms.RawData(), h_terms.data(), h_terms.size(), stream, __FILE__, __LINE__);
    if (!h_cols.empty()) CopyFromHostToCUDADeviceAsync<ObliqueScoreColDesc>(d_cols.RawData(), h_cols.data(), h_cols.size(), stream, __FILE__, __LINE__);
    if (!h_lut.empty()) CopyFromHostToCUDADeviceAsync<double>(d_lut.RawData(), h_lut.data(), h_lut.size(), stream, __FILE__, __LINE__);
    if (!h_cats.empty()) CopyFromHostToCUDADeviceAsync<uint32_t>(d_cats.RawData(), h_cats.data(), h_cats.size(), stream, __FILE__, __LINE__);

    if (used_data_indices != nullptr) {
      AddPredictionToScoreObliqueKernel<true><<<num_blocks, num_threads_per_block_add_prediction_to_score_, 0, stream>>>(
          num_data, used_data_indices, d_nodes.RawDataReadOnly(), d_terms.RawDataReadOnly(),
          d_cols.RawDataReadOnly(), d_lut.RawDataReadOnly(), d_cats.RawDataReadOnly(),
          cuda_leaf_value_.RawDataReadOnly(), score, leaf_index_out);
    } else {
      AddPredictionToScoreObliqueKernel<false><<<num_blocks, num_threads_per_block_add_prediction_to_score_, 0, stream>>>(
          num_data, nullptr, d_nodes.RawDataReadOnly(), d_terms.RawDataReadOnly(),
          d_cols.RawDataReadOnly(), d_lut.RawDataReadOnly(), d_cats.RawDataReadOnly(),
          cuda_leaf_value_.RawDataReadOnly(), score, leaf_index_out);
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    SynchronizeCUDAStream(stream, __FILE__, __LINE__);
    return;
  }
  // ToHost() frees the per-tree GPU tree-structure arrays to bound device memory
  // across many boosting rounds, keeping only cuda_leaf_value_ (and cuda_leaf_values_vec_).
  // Stumps (num_leaves_ <= 1) have no internal nodes and never enter the traversal.
  const bool restore_tree_structure =
    num_leaves_ > 1 && cuda_split_feature_inner_.Size() == 0;
  // cuda_plan key oob_node_table: unified steady-state zero-alloc node-table path for numerical,
  // categorical, scalar, and vector-leaf trees whose structure lives on host (validation sets,
  // bagging OOB, DART re-scoring, linear-tree leaf routing). Pre-resolves device column pointers
  // and metadata directly into a persistent 4-slot pinned staging ring + reusable device scratch
  // with a single async H2D copy (zero per-tree allocations or stream syncs once warmed).
  if (restore_tree_structure && FalcataPlan::Get().oob_node_table) {
    const int num_nodes = num_leaves_ - 1;
    const size_t num_nodes_u = static_cast<size_t>(num_nodes);
    const bool is_vec_leaf = (leaf_index_out == nullptr && leaf_value_dim_ > 1);
    bool can_use_node_table =
        split_feature_inner_.size() >= num_nodes_u &&
        left_child_.size() >= num_nodes_u &&
        right_child_.size() >= num_nodes_u &&
        threshold_in_bin_.size() >= num_nodes_u &&
        decision_type_.size() >= num_nodes_u;
    if (can_use_node_table && leaf_index_out == nullptr) {
      if (is_vec_leaf) {
        can_use_node_table =
            cuda_leaf_values_vec_.Size() >= static_cast<size_t>(num_leaves_) * static_cast<size_t>(leaf_value_dim_);
      } else {
        can_use_node_table = cuda_leaf_value_.Size() >= static_cast<size_t>(num_leaves_);
      }
    }
    size_t ext_cat_words = 0;
    bool has_cat_node = false;
    if (can_use_node_table && num_cat_ > 0) {
      for (int node = 0; node < num_nodes; ++node) {
        if ((decision_type_[node] & kCategoricalMask) > 0) {
          has_cat_node = true;
          const int cat_idx = static_cast<int>(threshold_in_bin_[node]);
          if (cat_idx < 0 || cat_idx + 1 >= static_cast<int>(cat_boundaries_inner_.size())) {
            can_use_node_table = false;
            break;
          }
          const int start = cat_boundaries_inner_[cat_idx];
          const int end = cat_boundaries_inner_[cat_idx + 1];
          if (start < 0 || end < start || static_cast<size_t>(end) > cat_threshold_inner_.size()) {
            can_use_node_table = false;
            break;
          }
          const size_t len = static_cast<size_t>(end - start);
          if (len > 2) {
            if (len > std::numeric_limits<uint32_t>::max() ||
                ext_cat_words > std::numeric_limits<uint32_t>::max() - len) {
              can_use_node_table = false;
              break;
            }
            ext_cat_words += len;
          }
        }
      }
    }
    if (can_use_node_table) {
      const size_t nodes_bytes = num_nodes_u * sizeof(CUDAScoreNode);
      const size_t total_bytes = nodes_bytes + ext_cat_words * sizeof(uint32_t);
      const bool using_shared_staging = (score_staging == nullptr);
      CUDAColumnData::ScoreNodeStaging* staging =
          using_shared_staging ? cuda_column_data->score_node_staging() : score_staging;
      std::unique_lock<std::mutex> lock(staging->mutex, std::defer_lock);
      if (using_shared_staging) {
        lock.lock();
      }
      ScopedCUDADeviceGuard device_guard(cuda_column_data->gpu_device_id());
      int slot_idx = 0;
      bool slot_pinned = false;
      uint8_t* host_buf = staging->AcquireHostSlot(total_bytes, cuda_column_data->gpu_device_id(),
                                                   &slot_idx, &slot_pinned);
      CUDAScoreNode* host_nodes = reinterpret_cast<CUDAScoreNode*>(host_buf);
      uint32_t* host_cat_words =
          ext_cat_words > 0 ? reinterpret_cast<uint32_t*>(host_buf + nodes_bytes) : nullptr;
      size_t cat_word_cursor = 0;
      const int num_columns = cuda_column_data->num_columns();
      bool build_ok = true;
      for (int node = 0; node < num_nodes; ++node) {
        const int8_t decision_type = decision_type_[node];
        const bool is_cat = (decision_type & kCategoricalMask) > 0;
        if (is_cat && !has_cat_node) {
          build_ok = false;
          break;
        }
        const int feature = split_feature_inner_[node];
        if (feature < 0) {
          build_ok = false;
          break;
        }
        const int column = cuda_column_data->feature_to_column(feature);
        if (column < 0 || column >= num_columns) {
          build_ok = false;
          break;
        }
        const uint8_t* col_ptr = nullptr;
        uint8_t bit_type = 0;
        uint32_t stride = 0;
        uint8_t shift = 0;
        if (packed_serves_oob) {
          col_ptr = cuda_column_data->packed_column_data(column);
          bit_type = cuda_column_data->packed_column_bit_type(column);
          const int raw_stride = cuda_column_data->packed_column_stride(column);
          shift = cuda_column_data->packed_column_shift(column);
          if (col_ptr == nullptr || raw_stride < 0 ||
              (bit_type != 4 && bit_type != kNibbleColumnBitType && bit_type != kStrided8ColumnBitType &&
               !IsSparseColumnBitType(bit_type) &&
               bit_type != kBit1ColumnBitType && bit_type != kBit2ColumnBitType &&
               bit_type != 8 && bit_type != 16 && bit_type != 32) ||
              (bit_type == 4 && shift >= 8)) {
            build_ok = false;
            break;
          }
          stride = static_cast<uint32_t>(raw_stride);
        } else {
          col_ptr = cuda_column_data->GetColumnData(column);
          bit_type = cuda_column_data->column_bit_type(column);
          if (col_ptr == nullptr ||
              (bit_type != 8 && bit_type != kNibbleColumnBitType &&
               !IsSparseColumnBitType(bit_type) &&
               bit_type != kBit1ColumnBitType && bit_type != kBit2ColumnBitType &&
               bit_type != 16 && bit_type != 32)) {
            build_ok = false;
            break;
          }
        }
        const uint32_t min_bin = cuda_column_data->feature_min_bin(feature);
        const uint32_t max_bin = cuda_column_data->feature_max_bin(feature);
        const uint32_t offset = cuda_column_data->feature_offset(feature);
        uint32_t flags = 0;
        uint32_t param0 = 0;
        uint32_t param1 = 0;
        if (is_cat) {
          flags = kScoreNodeIsCat;
          const int cat_idx = static_cast<int>(threshold_in_bin_[node]);
          const int start = cat_boundaries_inner_[cat_idx];
          const int end = cat_boundaries_inner_[cat_idx + 1];
          const int len = end - start;
          if (len == 1) {
            param0 = cat_threshold_inner_[start];
            param1 = 0u;
          } else if (len == 2) {
            param0 = cat_threshold_inner_[start];
            param1 = cat_threshold_inner_[start + 1];
          } else if (len > 2) {
            flags |= kScoreNodeCatExternal;
            param0 = static_cast<uint32_t>(cat_word_cursor);
            param1 = static_cast<uint32_t>(len);
            std::memcpy(host_cat_words + cat_word_cursor, cat_threshold_inner_.data() + start,
                        static_cast<size_t>(len) * sizeof(uint32_t));
            cat_word_cursor += static_cast<size_t>(len);
          }
        } else {
          const int8_t missing_type = (decision_type >> 2) & 3;
          param0 = missing_type == 1 ? cuda_column_data->feature_default_bin(feature)
                                     : (missing_type == 2 ? (max_bin - min_bin + offset) : 0u);
          param1 = threshold_in_bin_[node];
          flags = ((missing_type == 1 || missing_type == 2) ? kScoreNodeHasMissing : 0u) |
                  ((decision_type & kDefaultLeftMask) > 0 ? kScoreNodeDefaultLeft : 0u);
        }
        const uint32_t col_meta = static_cast<uint32_t>(bit_type) |
                                  (static_cast<uint32_t>(shift) << 8) |
                                  (flags << 16);
        CUDAScoreNode& rec = host_nodes[node];
        rec.col_ptr_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(col_ptr));
        rec.stride_and_meta = static_cast<uint64_t>(stride) | (static_cast<uint64_t>(col_meta) << 32);
        rec.min_bin = min_bin;
        rec.max_bin = max_bin;
        rec.delta = offset - min_bin;
        rec.most_freq_bin = cuda_column_data->feature_most_freq_bin(feature);
        rec.param0 = param0;
        rec.param1 = param1;
        rec.left_child = left_child_[node];
        rec.right_child = right_child_[node];
      }
      if (build_ok) {
        uint8_t* dev_buf = staging->UploadSlotToDevice(slot_idx, total_bytes, slot_pinned, stream);
        const CUDAScoreNode* dev_nodes = reinterpret_cast<const CUDAScoreNode*>(dev_buf);
        const uint32_t* dev_cat_bitsets =
            ext_cat_words > 0 ? reinterpret_cast<const uint32_t*>(dev_buf + nodes_bytes) : nullptr;
        const double* leaf_val = leaf_index_out == nullptr && !is_vec_leaf ? cuda_leaf_value_.RawData() : nullptr;
        const double* leaf_vec = is_vec_leaf ? cuda_leaf_values_vec_.RawData() : nullptr;
        const data_size_t score_plane_stride = data->num_data();
        constexpr int kNodeTableBlockSize = 256;
        const int node_table_blocks = CUDABlockCount(num_data, kNodeTableBlockSize);
        LaunchScoreNodeTableDispatch(
            used_data_indices != nullptr, has_cat_node, is_vec_leaf,
            node_table_blocks, kNodeTableBlockSize, num_data, used_data_indices, dev_nodes, dev_cat_bitsets,
            leaf_val, leaf_vec, leaf_value_dim_, score_plane_stride, score, leaf_index_out, stream);
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
        if (using_shared_staging && stream != nullptr) {
          // Shared device_scratch must not be overwritten by another stream before this kernel finishes reading it.
          SynchronizeCUDAStream(stream, __FILE__, __LINE__);
        }
        return;
      }
    }
  }
  if (packed_serves_oob) {
    const_cast<CUDAColumnData*>(cuda_column_data)->EnsurePackedViewOnDevice();
  }
  // Same treatment for the categorical arrays, on their own trigger: the
  // selective flow builds trees on host and leaves the device copies empty,
  // and a categorical decision would dereference the null bases. The classic
  // flow keeps live device copies, so only restore what is actually missing.
  const bool restore_cat_arrays =
    num_cat_ > 0 && cuda_bitset_inner_.Size() == 0;
  if (restore_tree_structure) {
    CUDATree* self = const_cast<CUDATree*>(this);
    self->cuda_left_child_.InitFromHostVector(left_child_);
    self->cuda_right_child_.InitFromHostVector(right_child_);
    self->cuda_split_feature_inner_.InitFromHostVector(split_feature_inner_);
    self->cuda_threshold_in_bin_.InitFromHostVector(threshold_in_bin_);
    self->cuda_decision_type_.InitFromHostVector(decision_type_);
  }
  if (restore_cat_arrays) {
    CUDATree* self = const_cast<CUDATree*>(this);
    self->cuda_bitset_inner_.InitFromHostVector(cat_threshold_inner_);
    self->cuda_cat_boundaries_inner_.InitFromHostVector(cat_boundaries_inner_);
  }
  if (stream != nullptr && (restore_tree_structure || restore_cat_arrays)) {
    // InitFromHostVector copies on the legacy default stream, which does not
    // synchronize with non-blocking caller streams; drain before launching on stream.
    SynchronizeCUDAStream(nullptr, __FILE__, __LINE__);
  }
  // vector-leaf outputs (retained through ToHost) and the score plane stride:
  // score planes are laid out [target][row] over the DATASET's full row count
  const double* score_leaf_values_vec =
    leaf_value_dim_ > 1 ? cuda_leaf_values_vec_.RawData() : nullptr;
  const data_size_t score_plane_stride = data->num_data();
  if (packed_serves_oob) {
    AddPredictionToScoreKernel<true, true><<<num_blocks, num_threads_per_block_add_prediction_to_score_, 0, stream>>>(
      // dataset information
      num_data,
      cuda_column_data->cuda_data_by_column(),
      cuda_column_data->cuda_column_bit_type(),
      cuda_column_data->cuda_feature_min_bin(),
      cuda_column_data->cuda_feature_max_bin(),
      cuda_column_data->cuda_feature_offset(),
      cuda_column_data->cuda_feature_default_bin(),
      cuda_column_data->cuda_feature_most_freq_bin(),
      cuda_column_data->cuda_feature_to_column(),
      cuda_column_data->cuda_packed_column_ptr(),
      cuda_column_data->cuda_packed_column_stride(),
      cuda_column_data->cuda_packed_column_shift(),
      cuda_column_data->cuda_packed_column_bit_type(),
      used_data_indices,
      // tree information
      cuda_threshold_in_bin_.RawData(),
      cuda_decision_type_.RawData(),
      cuda_split_feature_inner_.RawData(),
      cuda_left_child_.RawData(),
      cuda_right_child_.RawData(),
      cuda_leaf_value_.RawData(),
      score_leaf_values_vec,
      leaf_value_dim_,
      score_plane_stride,
      cuda_bitset_inner_.RawDataReadOnly(),
      cuda_cat_boundaries_inner_.RawDataReadOnly(),
      // output
      score,
      leaf_index_out);
  } else if (used_data_indices == nullptr) {
    AddPredictionToScoreKernel<false, false><<<num_blocks, num_threads_per_block_add_prediction_to_score_, 0, stream>>>(
      // dataset information
      num_data,
      cuda_column_data->cuda_data_by_column(),
      cuda_column_data->cuda_column_bit_type(),
      cuda_column_data->cuda_feature_min_bin(),
      cuda_column_data->cuda_feature_max_bin(),
      cuda_column_data->cuda_feature_offset(),
      cuda_column_data->cuda_feature_default_bin(),
      cuda_column_data->cuda_feature_most_freq_bin(),
      cuda_column_data->cuda_feature_to_column(),
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      // tree information
      cuda_threshold_in_bin_.RawData(),
      cuda_decision_type_.RawData(),
      cuda_split_feature_inner_.RawData(),
      cuda_left_child_.RawData(),
      cuda_right_child_.RawData(),
      cuda_leaf_value_.RawData(),
      score_leaf_values_vec,
      leaf_value_dim_,
      score_plane_stride,
      cuda_bitset_inner_.RawDataReadOnly(),
      cuda_cat_boundaries_inner_.RawDataReadOnly(),
      // output
      score,
      leaf_index_out);
  } else {
    AddPredictionToScoreKernel<true, false><<<num_blocks, num_threads_per_block_add_prediction_to_score_, 0, stream>>>(
      // dataset information
      num_data,
      cuda_column_data->cuda_data_by_column(),
      cuda_column_data->cuda_column_bit_type(),
      cuda_column_data->cuda_feature_min_bin(),
      cuda_column_data->cuda_feature_max_bin(),
      cuda_column_data->cuda_feature_offset(),
      cuda_column_data->cuda_feature_default_bin(),
      cuda_column_data->cuda_feature_most_freq_bin(),
      cuda_column_data->cuda_feature_to_column(),
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      used_data_indices,
      // tree information
      cuda_threshold_in_bin_.RawData(),
      cuda_decision_type_.RawData(),
      cuda_split_feature_inner_.RawData(),
      cuda_left_child_.RawData(),
      cuda_right_child_.RawData(),
      cuda_leaf_value_.RawData(),
      score_leaf_values_vec,
      leaf_value_dim_,
      score_plane_stride,
      cuda_bitset_inner_.RawDataReadOnly(),
      cuda_cat_boundaries_inner_.RawDataReadOnly(),
      // output
      score,
      leaf_index_out);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  if (restore_tree_structure || restore_cat_arrays) {
    // Wait for stream before freeing temporary structure/categorical buffers.
    SynchronizeCUDAStream(stream, __FILE__, __LINE__);
  }
  if (restore_tree_structure) {
    CUDATree* self = const_cast<CUDATree*>(this);
    self->cuda_left_child_.Clear();
    self->cuda_right_child_.Clear();
    self->cuda_split_feature_inner_.Clear();
    self->cuda_threshold_in_bin_.Clear();
    self->cuda_decision_type_.Clear();
  }
  if (restore_cat_arrays) {
    // free only what THIS launch uploaded
    CUDATree* self = const_cast<CUDATree*>(this);
    self->cuda_bitset_inner_.Clear();
    self->cuda_cat_boundaries_inner_.Clear();
  }
}

namespace {

__global__ void BlendRenewedLeafOutputsKernel(double* __restrict__ new_leaf_value,
                                              const double* __restrict__ old_leaf_value,
                                              int num_leaves,
                                              double decay,
                                              double shrink) {
  const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx < num_leaves) {
    new_leaf_value[idx] = decay * old_leaf_value[idx] + (1.0 - decay) * (new_leaf_value[idx] * shrink);
  }
}

}  // namespace

void CUDATree::ZeroLeafOutputsOnDevice() {
  if (num_leaves_ <= 0) {
    return;
  }
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(
      cuda_leaf_value_.RawData(), 0, static_cast<size_t>(num_leaves_) * sizeof(double), cuda_stream_));
}

void CUDATree::BlendRenewedLeafOutputsOnDevice(const Tree* old_tree, double decay, double shrink) {
  if (num_leaves_ <= 0) {
    return;
  }
  const size_t nl = static_cast<size_t>(num_leaves_);
  const double* old_device_ptr = nullptr;
  CUDAVector<double> tmp_old_leaf;
  if (old_tree != nullptr && old_tree->is_cuda_tree()) {
    old_device_ptr = static_cast<const CUDATree*>(old_tree)->cuda_leaf_value();
  } else if (old_tree != nullptr) {
    std::vector<double> old_host(nl, 0.0);
    for (int l = 0; l < num_leaves_; ++l) {
      old_host[static_cast<size_t>(l)] = old_tree->LeafOutput(l);
    }
    tmp_old_leaf.Resize(nl);
    CopyFromHostToCUDADeviceAsync<double>(tmp_old_leaf.RawData(), old_host.data(), nl, cuda_stream_, __FILE__, __LINE__);
    old_device_ptr = tmp_old_leaf.RawDataReadOnly();
  }
  if (old_device_ptr != nullptr) {
    constexpr int kBlock = 256;
    const int blocks = (num_leaves_ + kBlock - 1) / kBlock;
    BlendRenewedLeafOutputsKernel<<<blocks, kBlock, 0, cuda_stream_>>>(
        cuda_leaf_value_.RawData(), old_device_ptr, num_leaves_, decay, shrink);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }
  SyncLeafOutputFromCUDAToHost();
}

}  // namespace Falcata

#endif  // USE_CUDA
