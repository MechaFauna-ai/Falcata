/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_CUDA_CUDA_ERA_TREE_HPP_
#define FALCATA_SRC_TREELEARNER_CUDA_CUDA_ERA_TREE_HPP_

#ifdef USE_CUDA

#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/era_split_math.h>

#include <cstdint>
#include <vector>

#include "Falcata/cuda/cuda_column_data.hpp"
#include "Falcata/cuda/cuda_tree.hpp"
#include "Falcata/cuda/cuda_utils.hu"
#include "../col_sampler.hpp"
#include "cuda_feature_parallel.hpp"

namespace Falcata {

struct EraFeatureDesc {
  uint64_t col_ptr_addr = 0;
  int col_stride = 0;
  uint8_t bit_type = 8;
  uint8_t col_shift = 0;
  uint8_t missing_type = 0;  // 0: None, 1: Zero, 2: NaN
  int8_t monotone = 0;       // -1, 0, +1
  uint32_t min_bin = 0;
  uint32_t max_bin = 0;
  uint32_t delta = 0;
  uint32_t most_freq_bin = 0;
  uint32_t missing_bin = 0;  // Zero bin when missing_type==1, num_bin-1 when missing_type==2
  int num_bin = 0;
  int inner_feature = 0;
  int real_feature = 0;
  int hist_bin_offset = 0;
};

/*! \brief Optional quantized gradient/hessian inputs for GPU era-splitting tree training. */
struct EraQuantizedGradInput {
  const uint32_t* packed_gh = nullptr;      // device array [num_data]: low 16b = int16 qh, high 16b = int16 qg
  const score_t* grad_scale_ptr = nullptr;  // device scalar dequantization multiplier for gradient sums
  const score_t* hess_scale_ptr = nullptr;  // device scalar dequantization multiplier for hessian sums
  int num_grad_quant_bins = 0;              // resolved effective quant bins
  double hessian_ridge_quanta = 0.0;        // extra L2 ridge in hessian quanta (matches leaf-wise/oblivious)
  bool renew_leaf = false;                  // renew final non-empty leaves from exact gradients/hessians
};

/*!
 * \brief Self-contained GPU trainer for Era Splitting and Directional Era Splitting
 *        (DeLise, arXiv:2309.14496). Builds per-era histograms with zero E-fold atomic
 *        amplification (each row updates only its own era bucket), uses histogram
 *        subtraction for larger children, evaluates Boltzmann soft-min / directional
 *        agreement / mean-of-eras split criteria in registers across eras, supports
 *        quantized gradients and deterministic fixed-point integer histograms, and emits
 *        a standard CUDATree via RebuildFromHostSplits().
 */
class CUDAEraTreeTrainer {
 public:
  CUDAEraTreeTrainer() = default;
  ~CUDAEraTreeTrainer() = default;

  /*!
   * \brief Train one tree. With num_planes > 1 it is a vector-leaf tree: ``gradients`` (or quant->packed_gh, with one
   *        gradient scale per plane) holds num_planes column-major planes of num_data rows: the gradients of the
   *        targets, one per entry of own_hessian, and then Hessians of single targets. own_hessian[k] is the plane with
   *        those of target k, or -1 for ``hessians``. The caller fits the leaf values afterwards.
   * \param row_hessians vector leaves with missing labels: rows whose value is 0 do not count for min_data_in_leaf;
   *        nullptr: every row counts
   */
  void Train(const Dataset* train_data,
             const Metadata& era_metadata,
             const CUDAColumnData* column_data,
             const Config* config,
             ColSampler* col_sampler,
             const score_t* gradients,
             const score_t* hessians,
             int num_planes,
             const std::vector<int>& own_hessian,
             const score_t* row_hessians,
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
             const EraQuantizedGradInput* quant = nullptr,
             int global_num_eras = 0,
             FeatureParallelMergeState* fp_merge_state = nullptr,
             int fp_rank = 0,
#ifdef USE_NCCL
             int fp_num_ranks = 1,
             ncclComm_t nccl_comm = nullptr);
#else
             int fp_num_ranks = 1);
#endif  // USE_NCCL

  /*! \brief Recompute final leaf outputs from full-precision gradients/hessians after quantized
   *  era-split tree growth (and optional post-pruning) using a deterministic zero-atomic reduction. */
  void RenewLeafOutputs(CUDATree* tree,
                        const Config* config,
                        const score_t* gradients,
                        const score_t* hessians,
                        bool is_constant_hessian,
                        const data_size_t* cuda_data_indices,
                        const data_size_t* cuda_leaf_starts,
                        const data_size_t* cuda_leaf_counts,
#ifdef USE_NCCL
                        bool apply_monotone_bounds,
                        cudaStream_t stream,
                        ncclComm_t nccl_comm = nullptr);
#else
                        bool apply_monotone_bounds,
                        cudaStream_t stream);
#endif  // USE_NCCL

 private:
  /*! \brief Vector leaves: gradient scale (d_plane_scales_) and fixed-point exponent (d_plane_exps_) of every plane */
  void PrepareVectorPlanes(const score_t* gradients,
                           const score_t* hessians,
                           data_size_t num_data,
                           int num_planes,
                           const data_size_t* used_indices,
                           data_size_t num_used_data,
                           const EraQuantizedGradInput* quant,
                           bool use_quant,
                           bool* use_int_hist,
                           int* exp_h,
                           cudaStream_t stream);

  CUDAVector<uint16_t> d_era_bucket_;
  const Dataset* cached_era_dataset_ = nullptr;
  const data_size_t* cached_era_ptr_ = nullptr;
  uint64_t cached_era_version_ = 0;
  int cached_num_eras_ = 0;
  int cached_num_buckets_ = 0;

  CUDAVector<data_size_t> d_indices_;
  CUDAVector<data_size_t> d_indices_tmp_;
  CUDAVector<uint32_t> d_block_left_counts_;
  CUDAVector<uint32_t> d_block_left_offsets_;
  CUDAVector<uint32_t> d_total_left_;

  CUDAVector<EraFeatureDesc> d_feat_descs_;
  CUDAVector<int> d_eval_feat_slots_;
  CUDAVector<EraSplitCandidate> d_cand_splits_;

  CUDAVector<double> d_hist_g_;
  CUDAVector<double> d_hist_h_;
  CUDAVector<int64_t> d_hist_ig_;
  CUDAVector<int64_t> d_hist_ih_;
  CUDAVector<uint32_t> d_hist_c_;

  CUDAVector<double> d_root_gh_;
  CUDAVector<int64_t> d_root_igh_;
  CUDAVector<double> d_root_block_stats_;
  CUDAVector<int32_t> d_root_block_nonfin_;
  CUDAVector<double> d_root_absmax_;
  CUDAVector<int32_t> d_root_nonfin_;
  CUDAVector<int32_t> d_reduce_counts_;
  CUDAVector<double> d_plane_scales_;
  CUDAVector<int> d_plane_exps_;
  CUDAVector<int> d_own_hessian_;
  CUDAVector<double> d_plane_root_stats_;  // per plane: sum g, sum h, max |g|, max |h|
  CUDAVector<int32_t> d_plane_nonfin_;
  CUDAVector<double> d_renew_gh_;
  CUDAVector<int32_t> d_renew_cnts_;
  CUDAVector<double> d_renew_cmin_;
  CUDAVector<double> d_renew_cmax_;
  std::vector<double> last_leaf_cmin_;
  std::vector<double> last_leaf_cmax_;
};

}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_SRC_TREELEARNER_CUDA_CUDA_ERA_TREE_HPP_
