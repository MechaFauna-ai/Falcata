/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_CUDA_CUDA_SPARSE_OBLIQUE_HPP_
#define FALCATA_SRC_TREELEARNER_CUDA_CUDA_SPARSE_OBLIQUE_HPP_

#ifdef USE_CUDA

#include <Falcata/config.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/dataset.h>

#include <cstdint>
#include <vector>

#include <Falcata/cuda/cuda_column_data.hpp>
#include <Falcata/cuda/cuda_tree.hpp>

#include "cuda_feature_parallel.hpp"
#include "../col_sampler.hpp"

namespace Falcata {

/*! \brief Pre-resolved raw numerical feature descriptor for GPU sparse oblique splits. */
struct alignas(16) ObliqueColDesc {
  uint64_t raw_ptr_addr;
  double impute;
  int32_t inner_feature;
  int32_t real_feature;
  double center;
  double scale;
};

/*! \brief One sparse oblique candidate projection (CSR slice into term arrays). */
struct ObliqueProjSpec {
  int32_t term_begin;
  int32_t term_end;
  int32_t leaf_job_idx;  // indexes into ObliqueLeafJob when batching multiple leaves
};

/*! \brief Per-leaf metadata for batched multi-leaf sparse oblique split evaluation. */
struct ObliqueLeafJob {
  data_size_t begin;
  data_size_t count;
  double parent_g;
  double parent_h;
  double parent_out;
  double parent_gain;
};

/*! \brief Best split found for one candidate projection on a leaf. */
struct ObliqueProjBest {
  double gain;
  double threshold;
  double left_g;
  double left_h;
  int32_t left_c;
  int32_t valid;
};

/*!
 * \brief Native GPU per-node sparse oblique tree trainer (TF-DF / YDF SPARSE_OBLIQUE + MHLD).
 *
 * Grows leaf-wise (best-first) trees where every node evaluates fresh sparse random
 * linear combinations and/or supervised Multi-Stratum Hellinger-weighted LDA (MHLD)
 * projections of raw numerical features alongside axis-aligned candidates.
 * Supports per-node adaptive exact/histogram switching (arXiv:2603.00326): small nodes
 * use a single-pass shared-memory bitonic-sort exact split kernel batched across child
 * leaves, while large nodes use a 128-bin shared-memory histogram (or CUB segmented
 * radix sort in explicit exact mode). Runs on any CUDA stream with bit-exact parity
 * against Tree::ObliqueDecision().
 */
class CUDASparseObliqueTrainer {
 public:
  CUDASparseObliqueTrainer() = default;
  ~CUDASparseObliqueTrainer() = default;

  CUDASparseObliqueTrainer(const CUDASparseObliqueTrainer&) = delete;
  CUDASparseObliqueTrainer& operator=(const CUDASparseObliqueTrainer&) = delete;

  void Train(const Dataset* train_data,
             const double* cuda_raw_data,
             const std::vector<int>& inner_feature_to_numeric_col,
             const Config* config,
             ColSampler* col_sampler,
             const score_t* gradients,
             const score_t* hessians,
             bool is_constant_hessian,
             const data_size_t* used_indices,
             data_size_t num_used_data,
             uint64_t tree_counter,
             CUDATree* tree,
             int* cuda_data_index_to_leaf_index,
             data_size_t* out_cuda_data_indices,
             data_size_t* out_cuda_leaf_data_start,
             data_size_t* out_cuda_leaf_data_end,
             data_size_t* out_cuda_leaf_num_data,
             std::vector<data_size_t>* out_host_leaf_data_start,
             std::vector<data_size_t>* out_host_leaf_num_data,
             cudaStream_t stream,
             FeatureParallelMergeState* fp_merge_state = nullptr,
             int fp_rank = 0,
#ifdef USE_NCCL
             int fp_num_ranks = 1,
             ncclComm_t nccl_comm = nullptr);
#else
             int fp_num_ranks = 1);
#endif

 private:
  CUDAVector<data_size_t> d_indices_;
  CUDAVector<data_size_t> d_indices_tmp_;
  CUDAVector<uint8_t> d_go_left_;
  CUDAVector<int32_t> d_block_left_cnt_;
  CUDAVector<int32_t> d_block_right_cnt_;
  CUDAVector<ObliqueColDesc> d_cols_;
  CUDAVector<ObliqueLeafJob> d_leaf_jobs_;
  CUDAVector<ObliqueProjSpec> d_projs_;
  CUDAVector<int32_t> d_term_col_;
  CUDAVector<double> d_term_weight_;
  CUDAVector<ObliqueProjBest> d_proj_best_;
  CUDAVector<double> d_child_stats_;  // [0]=lg, [1]=lh, [2]=rg, [3]=rh
  CUDAVector<int32_t> d_child_counts_;  // [0]=lc, [1]=rc
  // Deterministic zero-FP-atomic reduction scratch for root and child stats.
  CUDAVector<double> d_block_gh_stats_;
  CUDAVector<int32_t> d_block_nonfin_;
  CUDAVector<double> d_root_absmax_;
  CUDAVector<int32_t> d_root_nonfin_;
  // Reusable scratch buffers for GPU MHLD sufficient statistics and large-node exact CUB sort.
  CUDAVector<int32_t> d_mhld_slots_;
  CUDAVector<double> d_mhld_screen_scores_;
  CUDAVector<double> d_mhld_node_means_;
  CUDAVector<double> d_mhld_r_stats_;       // [0]=r_mean, [1]=r_std
  CUDAVector<double> d_mhld_block_stats_;   // deterministic per-block partial sums
  CUDAVector<double> d_mhld_node_stats_;    // reduced flat sufficient stats buffer
  CUDAVector<double> d_exact_z_in_;
  CUDAVector<double> d_exact_z_out_;
  CUDAVector<data_size_t> d_exact_row_in_;
  CUDAVector<data_size_t> d_exact_row_out_;
  CUDAVector<int32_t> d_exact_offsets_;
  CUDAVector<int32_t> d_exact_nonfinite_;
  CUDAVector<uint8_t> d_cub_temp_;
#ifdef USE_NCCL
  CUDAVector<double> d_nccl_col_stats_;
  CUDAVector<double> d_nccl_zmin_;
  CUDAVector<double> d_nccl_zmax_;
  CUDAVector<int32_t> d_nccl_nonfin_;
  CUDAVector<double> d_nccl_hist_gh_;
  CUDAVector<int64_t> d_nccl_hist_igh_;
  CUDAVector<int32_t> d_nccl_hist_c_;
  CUDAVector<double> d_nccl_hist_bmin_;
  CUDAVector<double> d_nccl_hist_bmax_;
  CUDAVector<double> d_nccl_mhld_tmp_;
  CUDAVector<double> d_nccl_exact_local_z_;
  CUDAVector<double> d_nccl_exact_local_g_;
  CUDAVector<double> d_nccl_exact_local_h_;
  CUDAVector<double> d_nccl_exact_gather_z_;
  CUDAVector<double> d_nccl_exact_gather_g_;
  CUDAVector<double> d_nccl_exact_gather_h_;
  CUDAVector<double> d_nccl_exact_trans_g_;
  CUDAVector<double> d_nccl_exact_trans_h_;
#endif
};

}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_SRC_TREELEARNER_CUDA_CUDA_SPARSE_OBLIQUE_HPP_
