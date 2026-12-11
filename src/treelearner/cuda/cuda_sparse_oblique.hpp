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

#include "../col_sampler.hpp"

namespace Falcata {

/*! \brief Pre-resolved numerical feature descriptor + LUT offset for GPU sparse oblique splits. */
struct alignas(16) ObliqueColDesc {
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
  int32_t inner_feature;
  int32_t real_feature;
  uint32_t lut_offset;
  double center;
  double scale;
};

/*! \brief One sparse oblique candidate projection (CSR slice into term arrays). */
struct ObliqueProjSpec {
  int32_t term_begin;
  int32_t term_end;
};

/*! \brief Best split found for one candidate projection on a leaf. */
struct ObliqueProjBest {
  double gain;
  double threshold_norm;
  double left_g;
  double left_h;
  int32_t left_c;
  int32_t valid;
};

/*!
 * \brief Native GPU per-node sparse oblique tree trainer (TF-DF / YDF SPARSE_OBLIQUE).
 *
 * Grows leaf-wise (best-first) trees where every node evaluates fresh sparse random
 * linear combinations of normalized numerical features alongside axis-aligned candidates
 * in a single fused GPU kernel per leaf (min/max + 128-bin shared-memory histogram + split scan).
 * Runs on any CUDA stream (standalone and concurrent Batched Ensembles #821) over the shared
 * immutable CUDAColumnData with zero dataset duplication.
 */
class CUDASparseObliqueTrainer {
 public:
  CUDASparseObliqueTrainer() = default;
  ~CUDASparseObliqueTrainer() = default;

  CUDASparseObliqueTrainer(const CUDASparseObliqueTrainer&) = delete;
  CUDASparseObliqueTrainer& operator=(const CUDASparseObliqueTrainer&) = delete;

  void Train(const Dataset* train_data,
             const CUDAColumnData* column_data,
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
             cudaStream_t stream);

 private:
  CUDAVector<data_size_t> d_indices_;
  CUDAVector<data_size_t> d_indices_tmp_;
  CUDAVector<uint8_t> d_go_left_;
  CUDAVector<int32_t> d_block_left_cnt_;
  CUDAVector<int32_t> d_block_right_cnt_;
  CUDAVector<ObliqueColDesc> d_cols_;
  CUDAVector<double> d_norm_lut_;
  CUDAVector<ObliqueProjSpec> d_projs_;
  CUDAVector<int32_t> d_term_col_;
  CUDAVector<double> d_term_weight_;
  CUDAVector<ObliqueProjBest> d_proj_best_;
  CUDAVector<double> d_child_stats_;  // [0]=lg, [1]=lh, [2]=rg, [3]=rh
  CUDAVector<int32_t> d_child_counts_;  // [0]=lc, [1]=rc
};

}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_SRC_TREELEARNER_CUDA_CUDA_SPARSE_OBLIQUE_HPP_
