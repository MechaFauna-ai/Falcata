/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_CUDA_CUDA_WIDE_TREE_LEARNER_HPP_
#define FALCATA_SRC_TREELEARNER_CUDA_CUDA_WIDE_TREE_LEARNER_HPP_

#ifdef USE_CUDA

#include <Falcata/config.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/dataset.h>
#include <Falcata/meta.h>
#include <Falcata/tree.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "../col_sampler.hpp"

namespace Falcata {

struct WideFeatureMeta {
  uint64_t col_byte_offset;
  uint32_t num_bin;
  uint32_t min_bin;
  uint32_t max_bin;
  uint32_t most_freq_bin;
  uint32_t default_bin;
  uint32_t offset;
  uint8_t bit_type;        // 4 (nibble), 8 (byte), 16 (uint16)
  uint8_t missing_type;    // 0=None, 1=Zero, 2=NaN
  uint8_t is_single_feat;  // 1 if single feature in its FeatureGroup
  uint8_t pad;
  double gain_weight;
};

struct WideSplitCand {
  double gain;
  double left_sum_g;
  double left_sum_h;
  double right_sum_g;
  double right_sum_h;
  int32_t left_cnt;
  int32_t right_cnt;
  int32_t left_phys_cnt;
  int32_t right_phys_cnt;
  int32_t inner_feat;
  uint32_t threshold;
  uint8_t default_left;
  uint8_t valid;
};

/*!
 * \brief Column-parallel mtry-only CUDA tree learner for ultra-wide (p >> n) omics workloads.
 *
 * Builds histograms in shared memory ONLY for the mtry features sampled at each node (cost scales
 * strictly with mtry, O(1) independent of total column width p, with zero global histogram VRAM).
 * Automatically switches to chunked host-to-GPU streaming of only the sampled mtry columns when
 * the binned column matrix exceeds the GPU column memory budget.
 */
class CUDAWideTreeLearner {
 public:
  CUDAWideTreeLearner(const Config* config, int gpu_device_id);
  ~CUDAWideTreeLearner();

  // Returns true if this dataset + config can be served by the wide column-parallel CUDA path.
  static bool CanUse(const Dataset* train_data, const Config* config, const ColSampler& col_sampler);

  void Init(const Dataset* train_data, const Config* config, const ColSampler& col_sampler,
            bool is_constant_hessian);

  void ResetConfig(const Config* config, const ColSampler& col_sampler);

  void SetBaggingData(const data_size_t* used_indices, data_size_t num_used);

  Tree* Train(const score_t* gradients, const score_t* hessians,
              ColSampler* col_sampler, bool boosting_on_gpu,
              bool use_keyed_bynode = false, uint64_t bynode_tree_id = 0);

  void AddPredictionToScore(const Tree* tree, double* out_score, bool score_on_gpu) const;

  void RenewTreeOutputBreimanBinary(Tree* tree,
                                    const label_t* labels,
                                    const label_t* weights,
                                    const uint8_t* row_mult,
                                    double prior,
                                    double alpha,
                                    double sigmoid,
                                    double label_w_neg,
                                    double label_w_pos,
                                    data_size_t total_num_data,
                                    const data_size_t* bag_indices,
                                    data_size_t bag_cnt,
                                    const uint8_t* cuda_row_mult = nullptr,
                                    const Metadata* label_metadata = nullptr) const;

  bool is_streaming_columns() const { return streaming_mode_; }

  size_t resident_col_bytes() const { return d_resident_cols_.Size(); }

  const int32_t* device_leaf_map() const { return d_data_to_leaf_.RawDataReadOnly(); }

 private:
  void BuildColumnStorage(const Dataset* train_data, const ColSampler& col_sampler);
  void UpdateFeatureGainWeights(const ColSampler& col_sampler);
  void PrepareStreamingBatch(const std::vector<int32_t>& sampled_feats,
                             std::vector<uint64_t>* out_pair_offsets);

  const Config* config_ = nullptr;
  const Dataset* train_data_ = nullptr;
  int gpu_device_id_ = 0;
  data_size_t num_data_ = 0;
  int num_features_ = 0;
  bool is_constant_hessian_ = false;
  bool streaming_mode_ = false;
  bool warned_host_bytree_sampling_ = false;
  uint32_t extra_trees_seed_counter_ = 0;

  // Bagging state (used_indices_ == nullptr means all [0..num_data_) rows).
  const data_size_t* bag_indices_ptr_ = nullptr;
  data_size_t bag_num_data_ = 0;
  bool has_bag_ = false;

  // Per-feature host metadata and host column pointers / owned sparse-expanded slices for streaming.
  std::vector<WideFeatureMeta> h_feat_meta_;
  std::vector<const uint8_t*> h_col_ptrs_;
  std::vector<size_t> h_col_bytes_;
  std::vector<std::vector<uint8_t>> h_owned_sparse_cols_;

  // GPU storage (resident mode uploads all columns once; streaming mode uploads only sampled mtry cols).
  CUDAVector<uint8_t> d_resident_cols_;
  CUDAVector<uint8_t> d_staged_cols_;
  std::vector<uint8_t> h_stage_buf_;
  CUDAVector<WideFeatureMeta> d_feat_meta_;
  CUDAVector<uint64_t> d_pair_col_offsets_;

  // Per-tree working buffers on GPU.
  CUDAVector<score_t> d_gradients_;
  CUDAVector<score_t> d_hessians_;
  CUDAVector<data_size_t> d_data_indices_;
  CUDAVector<data_size_t> d_tmp_indices_;
  CUDAVector<int32_t> d_data_to_leaf_;
  CUDAVector<double> d_leaf_values_;

  // Per-step candidate / active leaf buffers.
  CUDAVector<int32_t> d_pair_leaf_slot_;
  CUDAVector<int32_t> d_pair_feat_;
  CUDAVector<data_size_t> d_active_starts_;
  CUDAVector<data_size_t> d_active_counts_;
  CUDAVector<double> d_active_sum_g_;
  CUDAVector<double> d_active_sum_h_;
  CUDAVector<double> d_active_parent_out_;
  CUDAVector<int32_t> d_leaf_pair_offsets_;
  CUDAVector<WideSplitCand> d_cands_;
  CUDAVector<WideSplitCand> d_best_;
  CUDAVector<int32_t> d_part_left_cnt_;

  // Host mirrors of last tree's leaf assignment for CPU score update.
  std::vector<int32_t> h_last_leaf_starts_;
  std::vector<int32_t> h_last_leaf_counts_;
  std::vector<data_size_t> h_last_data_indices_;
  int last_num_leaves_ = 1;

  // Tiny per-leaf device staging buffers for GPU-native Breiman leaf renewal (O(num_leaves)).
  mutable CUDAVector<data_size_t> d_breiman_starts_;
  mutable CUDAVector<data_size_t> d_breiman_counts_;
  mutable CUDAVector<double> d_breiman_leaves_;
  mutable bool warned_host_breiman_fallback_ = false;
};

}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_SRC_TREELEARNER_CUDA_CUDA_WIDE_TREE_LEARNER_HPP_
