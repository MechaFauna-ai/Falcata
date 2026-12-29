/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_CUDA_CUDA_HONEST_TREE_HPP_
#define FALCATA_SRC_TREELEARNER_CUDA_CUDA_HONEST_TREE_HPP_

#ifdef USE_CUDA

#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/meta.h>
#include <Falcata/objective_function.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/cuda/vector_cudahost.h>

#include <cstdint>
#include <vector>

#include <Falcata/cuda/cuda_column_data.hpp>
#include <Falcata/cuda/cuda_tree.hpp>

namespace Falcata {

struct HonestNodeDesc {
  uint64_t col_ptr_addr;
  uint32_t col_stride;
  uint8_t bit_type;
  uint8_t col_shift;
  uint8_t flags;   // bit 0: has_missing, bit 1: default_left, bit 2: is_cat
  uint8_t pad;
  uint32_t min_bin;
  uint32_t max_bin;
  uint32_t delta;
  uint32_t most_freq_bin;
  uint32_t param0;  // numerical: missing_bin; cat: offset into cat_words
  uint32_t param1;  // numerical: threshold_in_bin; cat: len in uint32 words
  int32_t left_child;
  int32_t right_child;
};

/*!
 * \brief Native GPU honest-tree helper (Athey & Imbens 2016; TF-DF).
 *
 * Splits the active training row set on GPU into disjoint structure and
 * estimation index arrays, routes estimation rows down the frozen tree on
 * the learner's execution stream to compute unbiased regularized leaf values,
 * and caches per-estimation-row leaf IDs for fast post-shrinkage score updates.
 */
class CUDAHonestTreeHelper {
 public:
  CUDAHonestTreeHelper() = default;

  // Partition [0, num_active) (or active_indices[0..num_active)) into disjoint
  // structure_indices() and estimation_indices() on `stream`.
  // Returns true if both partitions are non-empty and honest estimation should run.
  bool SplitActiveIndices(
      const data_size_t* active_indices,
      data_size_t num_active,
      int honest_seed,
      uint64_t sep_id,
      double est_ratio,
      bool fixed_separation,
      cudaStream_t stream,
#ifdef USE_NCCL
      data_size_t row_offset = 0,
      ncclComm_t nccl_comm = nullptr);
#else
      data_size_t row_offset = 0);
#endif

  // Route estimation_indices() through `tree` on `stream`, accumulate unbiased
  // (grad, hess, count) per leaf, compute regularized honest leaf outputs
  // (with ancestor fallback for empty estimation leaves), and sync to `tree`.
  void ReestimateLeaves(
      CUDATree* tree,
      const Dataset* train_data,
      const CUDAColumnData* column_data,
      const Config* config,
      const score_t* gradients,
      const score_t* hessians,
      bool is_constant_hessian,
#ifdef USE_NCCL
      cudaStream_t stream,
      ncclComm_t nccl_comm = nullptr);
#else
      cudaStream_t stream);
#endif

  // Add post-shrinkage leaf values to `out_score` for every row in estimation_indices()
  // using cached leaf IDs from ReestimateLeaves.
  void AddEstimationPredictionToScore(
      const double* cuda_leaf_value,
      double* out_score,
      cudaStream_t stream) const;

  // Build DFS-ordered contiguous per-leaf estimation row windows for RenewTreeOutput()
  // (e.g., regression_l1 / quantile). Because leaves are ordered by tree DFS, every
  // internal ancestor subtree is also a single contiguous range within [0, num_est_) with
  // zero row duplication, and ancestors at the same depth have pairwise-disjoint ranges
  // so RenewTreeOutputCUDA can evaluate each depth safely within num_data_ scratch bounds.
  // Rows without a label for obj are left out: a leaf that has only those backs off to an ancestor.
  void BuildEstimationRenewalWindows(
      const Tree* tree,
      const ObjectiveFunction* obj,
      const data_size_t* bagging_mapper,
      cudaStream_t stream,
      std::vector<data_size_t>* out_host_sorted_indices,
      std::vector<data_size_t>* out_bucket_starts,
      std::vector<data_size_t>* out_bucket_counts,
      std::vector<int>* out_leaf_to_bucket,
      std::vector<std::vector<int>>* out_disjoint_batches,
#ifdef USE_NCCL
      ncclComm_t nccl_comm = nullptr,
#endif
      const label_t* cuda_weights = nullptr);

  // Upload one pairwise-disjoint batch of renewal buckets (indices into out_bucket_starts/counts)
  // to device buffers for RenewTreeOutputCUDA.
  void UploadRenewalBatch(
      const std::vector<int>& batch_buckets,
      const std::vector<data_size_t>& bucket_starts,
      const std::vector<data_size_t>& bucket_counts,
      cudaStream_t stream);

  const data_size_t* renewal_sorted_indices() const { return d_renew_sorted_indices_.RawDataReadOnly(); }
  const data_size_t* renewal_nonempty_starts() const { return d_renew_nonempty_starts_.RawDataReadOnly(); }
  const data_size_t* renewal_nonempty_counts() const { return d_renew_nonempty_counts_.RawDataReadOnly(); }
  double* renewal_nonempty_values() { return d_renew_nonempty_values_.RawData(); }

  const data_size_t* structure_indices() const { return d_struct_indices_.RawDataReadOnly(); }
  data_size_t num_structure() const { return num_struct_; }
  data_size_t global_num_structure() const { return global_num_struct_; }
  const data_size_t* estimation_indices() const { return d_est_indices_.RawDataReadOnly(); }
  data_size_t num_estimation() const { return num_est_; }
  data_size_t global_num_estimation() const { return global_num_est_; }
  const int32_t* estimation_leaf_ids() const { return d_est_leaf_ids_.RawDataReadOnly(); }

  void InvalidateCache() {
    fixed_cache_valid_ = false;
  }

 private:
  CUDAVector<data_size_t> d_struct_indices_;
  CUDAVector<data_size_t> d_est_indices_;
  CUDAVector<uint8_t> d_is_est_;
  CUDAVector<int32_t> d_block_struct_cnt_;
  CUDAVector<int32_t> d_block_est_cnt_;
  CUDAVector<int32_t> d_totals_;

  CUDAVector<HonestNodeDesc> d_nodes_;
  CUDAVector<uint32_t> d_cat_words_;
  CUDAVector<double> d_leaf_grad_;
  CUDAVector<double> d_leaf_hess_;
  CUDAVector<int32_t> d_leaf_cnt_;
  CUDAVector<int32_t> d_est_leaf_ids_;
  CUDAVector<int32_t> d_est_leaf_filtered_;
  CUDAVector<data_size_t> d_renew_sorted_indices_;
  CUDAVector<data_size_t> d_renew_nonempty_starts_;
  CUDAVector<data_size_t> d_renew_nonempty_counts_;
  CUDAVector<double> d_renew_nonempty_values_;

  data_size_t num_struct_ = 0;
  data_size_t num_est_ = 0;
  data_size_t global_num_struct_ = 0;
  data_size_t global_num_est_ = 0;

  // Fixed-separation unbagged cache.
  bool fixed_cache_valid_ = false;
  data_size_t cached_num_active_ = 0;
  int cached_seed_ = 0;
  double cached_ratio_ = 0.0;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_TREELEARNER_CUDA_CUDA_HONEST_TREE_HPP_
