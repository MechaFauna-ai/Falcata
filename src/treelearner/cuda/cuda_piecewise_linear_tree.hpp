/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_CUDA_CUDA_PIECEWISE_LINEAR_TREE_HPP_
#define FALCATA_SRC_TREELEARNER_CUDA_CUDA_PIECEWISE_LINEAR_TREE_HPP_

#ifdef USE_CUDA

#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/piecewise_linear_math.h>

#include <cstdint>
#include <vector>

#include "Falcata/cuda/cuda_column_data.hpp"
#include "Falcata/cuda/cuda_tree.hpp"
#include "Falcata/cuda/cuda_utils.hu"
#include "cuda_feature_parallel.hpp"
#include "../col_sampler.hpp"

namespace Falcata {

struct PLFeatureDesc {
  uint64_t col_ptr_addr = 0;
  int col_stride = 0;
  uint8_t bit_type = 8;
  uint8_t col_shift = 0;
  uint8_t missing_type = 0;  // 0: None, 1: Zero, 2: NaN
  uint8_t is_categorical = 0;
  uint32_t min_bin = 0;
  uint32_t max_bin = 0;
  uint32_t delta = 0;
  uint32_t most_freq_bin = 0;
  uint32_t missing_bin = 0;
  int num_bin = 0;
  int inner_feature = 0;
  int real_feature = 0;
  int numeric_col = -1;      // index into cuda_raw_data_ (>= 0 for numerical features, -1 for categorical)
};

/*!
 * \brief Self-contained GPU trainer for split-time Piecewise-Linear Decision Trees
 *        (GBDT-PL, Shi, Li & Li, arXiv:1802.05640).
 *
 * Uses atomic-free, bit-deterministic two-stage per-feature GPU normal-equation
 * histogram accumulation and Cholesky ridge-gain scanning over ancestor + split
 * numerical features (supporting both numerical and categorical splits and missing
 * values), emits a standard CUDATree via RebuildFromHostSplits(), and publishes
 * exact leaf windows so CUDASingleGPUTreeLearner::CalculateLinearCUDA fits the
 * final leaf linear models seamlessly.
 */
class CUDAPiecewiseLinearTreeTrainer {
 public:
  static constexpr int kBlockSize = 256;
  static constexpr int kChunkRows = 512;

  CUDAPiecewiseLinearTreeTrainer() = default;
  ~CUDAPiecewiseLinearTreeTrainer() = default;

  void Train(const Dataset* train_data,
             const CUDAColumnData* column_data,
             const float* cuda_raw_data,
             const std::vector<int>& inner_to_numeric_col,
             const Config* config,
             ColSampler* col_sampler,
             const score_t* gradients,
             const score_t* hessians,
             bool is_constant_hessian,
             const data_size_t* used_indices,
             data_size_t num_used_data,
             CUDATree* tree,
             int* cuda_data_index_to_leaf_index,
             data_size_t* out_cuda_data_indices,
             data_size_t* out_cuda_leaf_starts,
             data_size_t* out_cuda_leaf_ends,
             data_size_t* out_cuda_leaf_counts,
             std::vector<data_size_t>* out_leaf_starts,
             std::vector<data_size_t>* out_leaf_counts,
             cudaStream_t stream,
             FeatureParallelMergeState* fp_merge_state = nullptr,
             int fp_rank = 0,
#ifdef USE_NCCL
             int fp_num_ranks = 1,
             ncclComm_t nccl_comm = nullptr);
#else
             int fp_num_ranks = 1);
#endif

  void InvalidateCache() {
    cached_ds_ = nullptr;
    cached_version_ = 0;
    cached_num_data_ = -1;
    cached_num_features_ = -1;
    cached_num_numeric_ = 0;
    cached_nccl_active_ = false;
  }

 private:
  void EnsureFeatureStats(const Dataset* train_data,
                          const std::vector<int>& inner_to_numeric_col,
#ifdef USE_NCCL
                          cudaStream_t stream,
                          ncclComm_t nccl_comm);
#else
                          cudaStream_t stream);
#endif

  const Dataset* cached_ds_ = nullptr;
  uint64_t cached_version_ = 0;
  data_size_t cached_num_data_ = -1;
  int cached_num_features_ = -1;
  int cached_num_numeric_ = 0;
  bool cached_nccl_active_ = false;
  std::vector<double> host_num_mean_;
  std::vector<double> host_num_inv_std_;
  CUDAVector<double> d_num_mean_;
  CUDAVector<double> d_num_inv_std_;
  CUDAVector<double> d_nccl_stats_buf_;

  CUDAVector<data_size_t> d_indices_;
  CUDAVector<data_size_t> d_indices_tmp_;
  CUDAVector<uint32_t> d_block_left_counts_;
  CUDAVector<uint32_t> d_block_left_offsets_;
  CUDAVector<uint32_t> d_total_left_;
  CUDAVector<uint32_t> d_cat_bitset_inner_;

  CUDAVector<PLFeatureDesc> d_feat_descs_;
  CUDAVector<int> d_eval_feat_slots_;
  CUDAVector<int> d_ancestor_num_cols_;
  CUDAVector<double> d_parent_partials_;
  CUDAVector<double> d_parent_stats_;
  CUDAVector<double> d_chunk_hist_;
  CUDAVector<double> d_feat_hist_;
  CUDAVector<PLSplitCandidate> d_cand_splits_;
  CUDAVector<uint32_t> d_cat_sorted_bins_;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_TREELEARNER_CUDA_CUDA_PIECEWISE_LINEAR_TREE_HPP_
