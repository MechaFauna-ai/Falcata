/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_METAL_METAL_OBLIVIOUS_TREE_HPP_
#define FALCATA_SRC_TREELEARNER_METAL_METAL_OBLIVIOUS_TREE_HPP_

#ifdef USE_METAL

#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/tree.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "../col_sampler.hpp"
#include "../oblivious_cegb.hpp"

namespace Falcata {

/*! \brief Read-only view of MetalTreeLearner GPU buffers and per-tree state for oblivious training. */
struct MetalObliviousContext {
  // Opaque Objective-C handles (bridged to id<MTLDevice> / id<MTLCommandQueue> / id<MTLBuffer> in .mm)
  void* device = nullptr;
  void* command_queue = nullptr;
  void* tiled_bins_buf = nullptr;
  void* col_bins_buf = nullptr;
  void* gh_buf = nullptr;
  void* packed_gh_buf = nullptr;
  void* indices_buf = nullptr;

  const uint8_t* tiled_bins_ptr = nullptr;
  const uint8_t* col_bins_ptr = nullptr;
  const int32_t* gh_ptr = nullptr;
  const uint32_t* packed_gh_ptr = nullptr;
  const data_size_t* indices_ptr = nullptr;

  const Dataset* train_data = nullptr;
  const Config* config = nullptr;
  ColSampler* col_sampler = nullptr;
  ObliviousCEGBState* oblivious_cegb = nullptr;

  const score_t* gradients = nullptr;
  const score_t* hessians = nullptr;

  data_size_t num_data = 0;
  data_size_t n_used = 0;
  uint32_t n_pad = 0;
  uint32_t gpu_num_features = 0;
  uint32_t fg_count = 0;
  bool has_col_bins = false;
  bool has_bag = false;
  bool is_constant_hessian = false;
  bool use_i32_hist = true;
  bool use_packed16 = false;
  bool gh_by_pos = false;

  double inv_scale_g = 1.0;
  double inv_scale_h = 1.0;
  double root_sum_g = 0.0;
  double root_sum_h = 0.0;
  uint64_t tree_idx = 0;

  const std::vector<int32_t>* gpu_to_feat = nullptr;
  const std::vector<int32_t>* wide_feats = nullptr;
  const std::vector<std::vector<uint32_t>>* wide_cols = nullptr;
  const std::vector<int8_t>* is_feat_used = nullptr;
  const std::vector<uint32_t>* active_gpu_feats = nullptr;
  const std::vector<uint32_t>* cat_act_indices = nullptr;
  const std::vector<int>* active_wide_feats = nullptr;

  bool profile_enabled = false;
  double* prof_gpu_cb_us = nullptr;
  uint64_t* prof_cb_count = nullptr;
};

/*!
 * \brief Native Apple Silicon Metal oblivious (symmetric) tree trainer.
 *
 * Maintains compact per-row uint16_t leaf_id[row] with ZERO row-index partitioning
 * during tree growth. Eligible numerical oblivious trees execute ALL depth levels
 * inside a single MTLCommandBuffer & single MTLComputeCommandEncoder with zero
 * host-device synchronizations during growth; categorical, wide-bin (>256),
 * feature_fraction_bynode, CEGB, and int64 (>2M rows / outlier-heavy) trees share
 * the same GPU histogram and leaf-update kernels via level-by-level hybrid scoring.
 */
class MetalObliviousTreeTrainer {
 public:
  MetalObliviousTreeTrainer();
  ~MetalObliviousTreeTrainer();

  MetalObliviousTreeTrainer(const MetalObliviousTreeTrainer&) = delete;
  MetalObliviousTreeTrainer& operator=(const MetalObliviousTreeTrainer&) = delete;

  /*! \brief Invalidate cached per-feature metadata when Dataset changes. */
  void InvalidateDatasetMeta();

  /*!
   * \brief Grow a complete symmetric oblivious tree into \p tree and populate
   *        per-row bit-path leaf IDs for fast AddPredictionToScore and lazy
   *        index materialization (RenewTreeOutput / FitByExistingTree).
   */
  void Train(const MetalObliviousContext& ctx, Tree* tree, int* out_actual_depth);

  /*! \brief Fast sequential O(N) score update using cached uint16_t leaf_ids. */
  void AddPredictionToScore(const Tree* tree, double* out_score) const;

  /*!
   * \brief Materialize contiguous per-leaf row index ranges into \p dst_indices,
   *        \p leaf_begin, and \p leaf_count for RenewTreeOutput / FitByExistingTree.
   */
  void MaterializeLeafIndices(int num_leaves,
                              data_size_t* dst_indices,
                              std::vector<data_size_t>* leaf_begin,
                              std::vector<data_size_t>* leaf_count) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace Falcata

#endif  // USE_METAL
#endif  // FALCATA_SRC_TREELEARNER_METAL_METAL_OBLIVIOUS_TREE_HPP_
