/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_CUDA_CUDA_OBLIVIOUS_TREE_HPP_
#define FALCATA_SRC_TREELEARNER_CUDA_CUDA_OBLIVIOUS_TREE_HPP_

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

/*! \brief Pre-resolved per-feature column descriptor for GPU oblivious tree training. */
struct alignas(16) ObliviousFeatureDesc {
  uint64_t col_ptr_addr;
  uint32_t col_stride;
  uint8_t bit_type;
  uint8_t col_shift;
  uint8_t missing_type;  // 0=None, 1=Zero, 2=NaN
  uint8_t is_categorical;
  uint32_t min_bin;
  uint32_t max_bin;
  uint32_t delta;        // offset - min_bin
  uint32_t most_freq_bin;
  uint32_t default_bin;
  int32_t num_bin;
  int32_t inner_feature;
  int32_t real_feature;
  uint64_t hist_bin_offset;  // bin offset inside current feature chunk
};

/*! \brief Per-feature best oblivious split written by the GPU numerical split finder. */
struct ObliviousFeatureBest {
  double total_gain;
  uint32_t threshold;
  int32_t inner_feature;
  int32_t real_feature;
  uint8_t default_left;
  uint8_t valid;
  uint16_t pad;
};

/*! \brief Optional quantized gradient/hessian inputs for GPU oblivious tree training. */
struct ObliviousQuantizedGradInput {
  const uint32_t* packed_gh = nullptr;   // device array [num_data]: low 16b = int16 qh, high 16b = int16 qg
  const score_t* grad_scale_ptr = nullptr;  // device scalar dequantization multiplier for gradient sums
  const score_t* hess_scale_ptr = nullptr;  // device scalar dequantization multiplier for hessian sums
  int num_grad_quant_bins = 0;           // resolved effective quant bins (bounds |qg| and |qh|)
  double hessian_ridge_quanta = 0.0;     // extra L2 ridge in hessian quanta (matches leaf-wise finder)
  bool renew_leaf = false;               // if true, renew final non-empty leaves from exact gradients/hessians
};

/*!
 * \brief Native GPU oblivious (symmetric) tree trainer.
 *
 * Trains a depth-D oblivious tree where every internal node at depth d shares one
 * split condition (maximizing the sum of regularized split gains across all 2^d nodes
 * at depth d). Runs completely on the provided CUDA stream (supporting standalone
 * training as well as concurrent multi-stream Batched Ensembles #821) and emits a
 * standard CUDATree via RebuildFromHostSplits plus the per-row leaf assignment map.
 */
class CUDAObliviousTreeTrainer {
 public:
  CUDAObliviousTreeTrainer() = default;
  ~CUDAObliviousTreeTrainer() = default;

  CUDAObliviousTreeTrainer(const CUDAObliviousTreeTrainer&) = delete;
  CUDAObliviousTreeTrainer& operator=(const CUDAObliviousTreeTrainer&) = delete;

  /*!
   * \brief Grow an oblivious tree into \p tree and write per-row tree leaf IDs into \p cuda_data_index_to_leaf_index.
   * \param train_data Dataset metadata (bin mappers, real feature indices, thresholds).
   * \param column_data Pre-uploaded GPU column data view (immutable or slot-private view).
   * \param config Active tree configuration (tree_growth == "oblivious").
   * \param col_sampler Per-tree / per-level column sampler (ResetByTree already called).
   * \param gradients Device gradient array (length num_data).
   * \param hessians Device hessian array (length num_data, ignored when is_constant_hessian).
   * \param is_constant_hessian Whether all hessians are identically 1.0.
   * \param used_indices Optional device in-bag index array (nullptr when all rows active).
   * \param num_used_data Number of active rows (num_data when used_indices == nullptr).
   * \param tree_counter Monotonic tree index for deterministic stateless RNG (extra_trees / cat_random_search).
   * \param tree Output CUDATree (already constructed; populated via RebuildFromHostSplits).
   * \param cuda_data_index_to_leaf_index Output device leaf map (length train_data->num_data()).
   * \param stream CUDA execution stream (nullptr for default stream or slot non-blocking stream).
   */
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
             cudaStream_t stream,
             const ObliviousQuantizedGradInput* quant = nullptr);

 private:
  CUDAVector<uint16_t> d_leaf_ids_;
  CUDAVector<ObliviousFeatureDesc> d_chunk_descs_;
  CUDAVector<double> d_hist_g_;
  CUDAVector<double> d_hist_h_;
  CUDAVector<int64_t> d_hist_qg_;
  CUDAVector<int64_t> d_hist_qh_;
  CUDAVector<int32_t> d_hist_c_;
  CUDAVector<ObliviousFeatureBest> d_chunk_best_;
  CUDAVector<double> d_leaf_g_;
  CUDAVector<double> d_leaf_h_;
  CUDAVector<int64_t> d_leaf_qg_;
  CUDAVector<int64_t> d_leaf_qh_;
  CUDAVector<int32_t> d_leaf_c_;
  CUDAVector<double> d_leaf_out_;
  CUDAVector<double> d_leaf_gain_;
  CUDAVector<int32_t> d_bit_to_tree_leaf_;
  CUDAVector<uint32_t> d_cat_bitset_;
  CUDAVector<double> d_wide_gain_scratch_;
  CUDAVector<uint8_t> d_wide_valid_scratch_;
};

}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_SRC_TREELEARNER_CUDA_CUDA_OBLIVIOUS_TREE_HPP_
