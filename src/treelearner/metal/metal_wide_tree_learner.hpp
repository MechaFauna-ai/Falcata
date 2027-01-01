/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_METAL_METAL_WIDE_TREE_LEARNER_HPP_
#define FALCATA_SRC_TREELEARNER_METAL_METAL_WIDE_TREE_LEARNER_HPP_

#ifdef USE_METAL

#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/meta.h>
#include <Falcata/tree.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "../col_sampler.hpp"

namespace Falcata {

namespace metal {
class MetalLeafOps;
}

struct WideMetalFeatureMeta {
  uint64_t col_byte_offset;
  uint32_t num_bin;
  uint32_t min_bin;
  uint32_t max_bin;
  uint32_t most_freq_bin;
  uint32_t default_bin;
  uint32_t offset;
  uint8_t bit_type;        // 1, 2, 4, 8, or 16
  uint8_t missing_type;    // 0=None, 1=Zero, 2=NaN
  uint8_t is_single_feat;  // 1 if single feature in its FeatureGroup
  uint8_t pad0;
  float gain_weight;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(WideMetalFeatureMeta) == 48, "WideMetalFeatureMeta must be 48 bytes");

struct WideMetalSplitCand {
  float gain_hi;
  float gain_lo;
  float left_g_hi;
  float left_g_lo;
  float left_h_hi;
  float left_h_lo;
  float right_g_hi;
  float right_g_lo;
  float right_h_hi;
  float right_h_lo;
  int32_t left_cnt;
  int32_t right_cnt;
  int32_t inner_feat;
  uint32_t threshold;
  uint8_t default_left;
  uint8_t valid;
  uint16_t pad0;
};

/*!
 * \brief Column-parallel mtry-only Apple Silicon Metal tree learner for ultra-wide (p >> n) omics workloads.
 *
 * Mirrors CUDAWideTreeLearner: builds histograms in threadgroup memory ONLY for the mtry features
 * sampled at each node (cost scales strictly with mtry, independent of total width p), supports
 * 1-bit/2-bit/4-bit/8-bit/16-bit columns natively, honors split_select_weights, always_split_variables,
 * feature_groups, and feature_group_weights, and supports both resident UMA slab and budget-capped
 * streaming via FALCATA_WIDE_GPU_COL_BUDGET_MB.
 */
class MetalWideTreeLearner {
 public:
  explicit MetalWideTreeLearner(const Config* config);
  ~MetalWideTreeLearner();

  static bool CanUse(const Dataset* train_data, const Config* config, const ColSampler& col_sampler);

  void Init(const Dataset* train_data, const Config* config, const ColSampler& col_sampler,
            bool is_constant_hessian);

  void ResetConfig(const Config* config, const ColSampler& col_sampler);

  void SetConstantHessian(bool is_constant_hessian);

  void SetBaggingData(const data_size_t* used_indices, data_size_t num_used);

  void SetLeafPartitionFromPred(const std::vector<int>& leaf_pred, int num_leaves);

  Tree* Train(const score_t* gradients, const score_t* hessians, ColSampler* col_sampler);

  void AddPredictionToScore(const Tree* tree, double* out_score) const;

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
                                    metal::MetalLeafOps* leaf_ops = nullptr) const;

  bool is_streaming_columns() const { return streaming_mode_; }

 private:
  struct MetalWideState;

  void BuildColumnStorage(const Dataset* train_data, const ColSampler& col_sampler);
  void UpdateFeatureGainWeights(const ColSampler& col_sampler);
  void StageColumnRange(const std::vector<int32_t>& sampled_feats,
                        int32_t pair_begin, int32_t pair_end,
                        std::vector<uint64_t>* out_pair_offsets);

  const Config* config_ = nullptr;
  const Dataset* train_data_ = nullptr;
  data_size_t num_data_ = 0;
  int num_features_ = 0;
  bool is_constant_hessian_ = false;
  bool streaming_mode_ = false;
  size_t max_stage_bytes_ = 64ULL << 20;
  uint32_t extra_trees_seed_counter_ = 0;

  const data_size_t* bag_indices_ptr_ = nullptr;
  data_size_t bag_num_data_ = 0;
  bool has_bag_ = false;

  std::vector<WideMetalFeatureMeta> h_feat_meta_;
  std::vector<const uint8_t*> h_col_ptrs_;
  std::vector<size_t> h_col_bytes_;
  std::vector<uint8_t> h_col_is_sparse_;

  std::vector<int32_t> h_last_leaf_starts_;
  std::vector<int32_t> h_last_leaf_counts_;
  int last_num_leaves_ = 1;

  std::unique_ptr<MetalWideState> state_;
};

}  // namespace Falcata

#endif  // USE_METAL
#endif  // FALCATA_SRC_TREELEARNER_METAL_METAL_WIDE_TREE_LEARNER_HPP_
