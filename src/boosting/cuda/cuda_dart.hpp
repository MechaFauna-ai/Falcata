/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_CUDA_CUDA_DART_HPP_
#define FALCATA_SRC_BOOSTING_CUDA_CUDA_DART_HPP_

#ifdef USE_CUDA

#include <Falcata/dataset.h>
#include <Falcata/meta.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/cuda/vector_cudahost.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <Falcata/cuda/cuda_tree.hpp>

namespace Falcata {

/*!
 * \brief GPU-resident cached leaf-ID slab for O(N) fused DART score updates.
 *
 * Instead of re-walking k dropped trees across all N rows during DART's
 * DroppingTrees(), RestoreDroppedTrees(), and Normalize() phases, caches each
 * tree's per-row leaf ID (uint16_t) in a contiguous device slab and applies
 * all k dropped trees' score deltas in a single fused GPU gather-add kernel.
 */
class CUDADartLeafCache {
 public:
  CUDADartLeafCache() = default;

  void Init(data_size_t num_data, size_t max_cache_bytes = (1ULL << 30));

  void Reset();

  void InvalidateFrom(size_t from_tree_idx);

  bool IsCached(int tree_idx) const {
    return tree_idx >= 0 && static_cast<size_t>(tree_idx) < cached_.size() &&
           cached_[static_cast<size_t>(tree_idx)] != 0u;
  }

  bool IsCached(int tree_idx, int expected_num_leaves) const {
    return IsCached(tree_idx) &&
           static_cast<size_t>(tree_idx) < cached_num_leaves_.size() &&
           cached_num_leaves_[static_cast<size_t>(tree_idx)] == expected_num_leaves;
  }

  bool CanCache(int tree_idx, int num_leaves) const {
    return num_data_ > 0 && tree_idx >= 0 && num_leaves > 0 && num_leaves <= 65535 &&
           static_cast<size_t>(tree_idx) < max_cached_trees_;
  }

  // Capture leaf IDs for a newly trained tree using the learner's in-bag leaf map
  // (zero traversal for in-bag rows) plus LeafIndexOnDevice for OOB rows if bagged.
  bool CaptureFromTrainingTree(
      int tree_idx,
      const CUDATree* cuda_tree,
      const Dataset* data,
      const int* in_bag_leaf_map,
      const data_size_t* bag_indices,
      data_size_t bag_cnt,
      cudaStream_t stream = nullptr);

  // Capture leaf IDs for all rows of `data` (e.g., validation set or fallback).
  bool CaptureFromTree(
      int tree_idx,
      const CUDATree* cuda_tree,
      const Dataset* data,
      cudaStream_t stream = nullptr);

  // Launch one fused GPU gather-add kernel that adds every listed tree's current
  // host leaf values (scaled by 1.0) into `cuda_scores[0..num_data_)`.
  // All trees in `tree_indices` must satisfy IsCached(tree_idx) == true.
  void ApplyFusedScoreDelta(
      const std::vector<int>& tree_indices,
      const std::vector<const Tree*>& trees,
      double* cuda_scores,
      cudaStream_t stream = nullptr);

  data_size_t num_data() const { return num_data_; }

 private:
  bool EnsureTreeCapacity(int tree_idx, cudaStream_t stream);

  data_size_t num_data_ = 0;
  size_t max_cached_trees_ = 0;
  size_t allocated_trees_ = 0;
  std::vector<uint8_t> cached_;
  std::vector<int> cached_num_leaves_;

  // Contiguous [allocated_trees_ x num_data_] leaf IDs.
  std::unique_ptr<CUDAVector<uint16_t>> d_leaf_ids_;
  // Scratch int32 leaf IDs for LeafIndexOnDevice (OOB / validation).
  CUDAVector<int> d_tmp_leaf_ids_;

  // Reusable staging buffers for fused batch score updates.
  CUDAVector<int32_t> d_batch_slots_;
  CUDAVector<int32_t> d_batch_offsets_;
  CUDAVector<double> d_batch_vals_;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_BOOSTING_CUDA_CUDA_DART_HPP_
