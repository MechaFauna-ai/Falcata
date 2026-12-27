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
#include <string>
#include <vector>

#include <Falcata/cuda/cuda_column_data.hpp>
#include <Falcata/cuda/cuda_tree.hpp>

#include "../col_sampler.hpp"
#include "../oblivious_cegb.hpp"
#include "cuda_feature_parallel.hpp"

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

/*! \brief Device-selected winning split for one level of whole-device oblivious tree growth. */
struct ObliviousDeviceSplit {
  double total_gain;
  uint32_t threshold;
  int32_t inner_feature;
  int32_t real_feature;
  int32_t desc_idx;
  uint8_t default_left;
  uint8_t valid;
  uint16_t pad;
};

/*! \brief Device-resident metadata for zero-sync whole-device oblivious tree growth. */
struct ObliviousWholeMeta {
  int32_t actual_depth;
  int32_t stopped;
  int32_t root_c;
  int32_t pad;
  double root_g;
  double root_h;
  double root_out;
  double root_gain;
  double grad_scale;
  double hess_scale;
  double l2_eff;
};

/*! \brief Lightweight handle passed between LaunchWholeDeviceAsync and FinalizeWholeDevice. */
struct ObliviousWholeState {
  const Dataset* train_data = nullptr;
  const Config* config = nullptr;
  int target_depth = 0;
  bool use_quant = false;
  bool renew_leaf = false;
  double l1 = 0.0;
  double l2 = 0.0;
  double max_delta = 0.0;
  double ps = 0.0;
};

/*! \brief Optional quantized gradient/hessian inputs for GPU oblivious tree training. */
struct ObliviousQuantizedGradInput {
  const uint32_t* packed_gh = nullptr;      // device array [num_data]: low 16b = int16 qh, high 16b = int16 qg
  const score_t* grad_scale_ptr = nullptr;  // device scalar dequantization multiplier for gradient sums
  const score_t* hess_scale_ptr = nullptr;  // device scalar dequantization multiplier for hessian sums
  int num_grad_quant_bins = 0;              // resolved effective quant bins (bounds |qg| and |qh|)
  double hessian_ridge_quanta = 0.0;        // extra L2 ridge in hessian quanta (matches leaf-wise finder)
  bool renew_leaf = false;                  // if true, renew final non-empty leaves from exact gradients/hessians
};

/*!
 * \brief Native GPU oblivious (symmetric) tree trainer.
 *
 * Trains a depth-D oblivious tree where every internal node at depth d shares one
 * split condition (maximizing the sum of regularized split gains across all 2^d nodes
 * at depth d). For eligible numerical oblivious trees (all candidate features numerical
 * with num_bin <= 1024, and no non-quantized feature_fraction_bynode < 1),
 * LaunchWholeDeviceAsync enqueues ALL depth levels, optional exact leaf renewal,
 * leaf-map writeback, and pinned async D2H readout copies behind one completion event
 * with ZERO host-device synchronizations during tree growth — unlocking full
 * multi-stream concurrency across multiclass classes (CUDAMulticlassTrainer) and
 * batched ensembles (CUDAEnsembleTrainer).
 */
class CUDAObliviousTreeTrainer {
 public:
  CUDAObliviousTreeTrainer() = default;
  ~CUDAObliviousTreeTrainer();

  CUDAObliviousTreeTrainer(const CUDAObliviousTreeTrainer&) = delete;
  CUDAObliviousTreeTrainer& operator=(const CUDAObliviousTreeTrainer&) = delete;

  /*!
   * \brief Grow an oblivious tree synchronously into \p tree and write per-row leaf IDs.
   *        When \p allow_whole_device is true, uses the zero-sync whole-device pipeline
   *        whenever eligible (numerical features with num_bin <= 1024 and no non-quantized
   *        feature_fraction_bynode < 1), falling back to the host-assisted path otherwise.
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
             const ObliviousQuantizedGradInput* quant = nullptr,
             bool allow_whole_device = true,
             FeatureParallelMergeState* fp_merge_state = nullptr,
             int fp_rank = 0,
#ifdef USE_NCCL
             int fp_num_ranks = 1,
             ncclComm_t nccl_comm = nullptr);
#else
             int fp_num_ranks = 1);
#endif

  /*!
   * \brief Enqueue a full numerical oblivious tree asynchronously on \p stream with ZERO
   *        host-device synchronizations. Returns false if the tree requires the host-assisted
   *        path (categorical features, num_bin > 1024, or non-quantized feature_fraction_bynode < 1).
   *        When returning true, caller must synchronize \p stream (or an event recorded on it)
   *        and then call FinalizeWholeDevice() before launching another tree on this trainer.
   */
  bool LaunchWholeDeviceAsync(const Dataset* train_data,
                              const CUDAColumnData* column_data,
                              const Config* config,
                              ColSampler* col_sampler,
                              const score_t* gradients,
                              const score_t* hessians,
                              bool is_constant_hessian,
                              const data_size_t* used_indices,
                              data_size_t num_used_data,
                              uint64_t tree_counter,
                              int* cuda_data_index_to_leaf_index,
                              cudaStream_t stream,
                              const ObliviousQuantizedGradInput* quant,
                              ObliviousWholeState* out_state);

  /*!
   * \brief Materialize \p tree from the pinned host readout after the stream/event from
   *        LaunchWholeDeviceAsync() has completed.
   */
  void FinalizeWholeDevice(const ObliviousWholeState& state,
                           CUDATree* tree,
                           cudaStream_t stream);

  void SetCEGB(const Config* config, const Dataset* train_data, bool preserve_history) {
    if (config != nullptr && config->tree_growth == std::string("oblivious") &&
        (ObliviousCEGBState::HasPenaltyConfig(config) || (preserve_history && cegb_.TrackLazyHistory()))) {
      cegb_.Configure(config, train_data, preserve_history);
    } else {
      cegb_.Reset();
    }
  }

  bool HasCEGBState() const {
    return cegb_.IsActive() || cegb_.TrackLazyHistory();
  }

  void SyncCEGBUsedFeatures(const std::vector<int>& used_real_features, bool reset_existing) {
    cegb_.SyncUsedFeatures(used_real_features, reset_existing);
  }

  ObliviousCEGBState::Snapshot SaveCEGBSnapshot() const {
    return cegb_.SaveSnapshot();
  }

  void RestoreCEGBSnapshot(const ObliviousCEGBState::Snapshot& snap) {
    cegb_.RestoreSnapshot(snap);
  }

  void ClearCEGBHistory() {
    cegb_.ClearHistory();
  }

 private:
  void EnsureWholeHostBuffers(size_t need_descs, int max_depth, int max_leaves, bool need_renew);
  void FreePinnedHostBuffers() noexcept;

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

  // Device + pinned-host buffers for zero-sync whole-device oblivious tree growth
  CUDAVector<ObliviousWholeMeta> d_whole_meta_;
  CUDAVector<ObliviousDeviceSplit> d_level_splits_;
  CUDAVector<double> d_all_level_g_;
  CUDAVector<double> d_all_level_h_;
  CUDAVector<int32_t> d_all_level_c_;
  CUDAVector<double> d_renew_g_;
  CUDAVector<double> d_renew_h_;
  CUDAVector<int32_t> d_renew_c_;

  ObliviousFeatureDesc* h_pinned_descs_ = nullptr;
  size_t h_pinned_descs_cap_ = 0;
  ObliviousWholeMeta* h_pinned_meta_ = nullptr;
  ObliviousDeviceSplit* h_pinned_splits_ = nullptr;
  int h_pinned_splits_cap_ = 0;
  double* h_pinned_all_g_ = nullptr;
  double* h_pinned_all_h_ = nullptr;
  int32_t* h_pinned_all_c_ = nullptr;
  size_t h_pinned_all_cap_ = 0;
  double* h_pinned_renew_g_ = nullptr;
  double* h_pinned_renew_h_ = nullptr;
  int32_t* h_pinned_renew_c_ = nullptr;
  size_t h_pinned_renew_cap_ = 0;

  ObliviousCEGBState cegb_;
  std::vector<data_size_t> h_cegb_used_indices_;
};

}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_SRC_TREELEARNER_CUDA_CUDA_OBLIVIOUS_TREE_HPP_
