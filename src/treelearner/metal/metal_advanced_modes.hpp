/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_METAL_METAL_ADVANCED_MODES_HPP_
#define FALCATA_SRC_TREELEARNER_METAL_METAL_ADVANCED_MODES_HPP_

#ifdef USE_METAL

#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/tree.h>

#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

#include "../col_sampler.hpp"
#include "metal_kernels.hpp"

namespace Falcata {
namespace metal {

// ABI structs for Metal advanced mode compute shaders (naturally aligned).
struct MetalLocalImpParams {
  uint32_t num_leaves;
  uint32_t num_active;
  uint32_t hist_stride;
  uint32_t compact_active;
  uint32_t min_data_in_leaf;
  uint32_t is_random;
  uint32_t missing_imputation_seed;
  uint32_t use_monotone;
  uint32_t use_extra_trees;
  uint32_t extra_seed;
  uint32_t imp_tree_id_lo;
  uint32_t imp_tree_id_hi;
  uint32_t tree_ctr_lo;
  uint32_t tree_ctr_hi;
  uint32_t pad0;
  uint32_t pad1;
  float inv_scale_g_hi;
  float inv_scale_g_lo;
  float inv_scale_h_hi;
  float inv_scale_h_lo;
  float lambda_l1;
  float lambda_l2;
  float max_delta_step;
  float path_smooth;
  float min_sum_hessian;
  float min_gain_to_split;
  float pad_f0;
  float pad_f1;
};

struct MetalEraHistParams {
  uint32_t begin;
  uint32_t count;
  uint32_t N_pad;
  uint32_t num_active;
  uint32_t bin_stride;
  uint32_t num_buckets;
  uint32_t blocks_per_feat;
  uint32_t implicit_iota;
  uint32_t const_hess;
  uint32_t dst_slot;
  uint32_t pad0;
  uint32_t pad1;
};

struct MetalEraSubParams {
  uint32_t total_cells;
  uint32_t parent_slot;
  uint32_t smaller_slot;
  uint32_t pad0;
};

struct MetalEraFeatMeta {
  uint32_t num_bin;
  int32_t skip_bin;
  int32_t monotone_type;
  int32_t inner_feature;
};
static_assert(sizeof(MetalEraFeatMeta) == 16, "MetalEraFeatMeta size mismatch");
static_assert(std::is_trivially_copyable<MetalEraFeatMeta>::value, "MetalEraFeatMeta must be POD");

struct MetalEraEvalLeaf {
  uint32_t hist_slot;
  uint32_t node_count;
  float node_g_hi;
  float node_g_lo;
  float node_h_hi;
  float node_h_lo;
  float parent_out_hi;
  float parent_out_lo;
  float node_gain_hi;
  float node_gain_lo;
  float cmin_hi;
  float cmin_lo;
  float cmax_hi;
  float cmax_lo;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(MetalEraEvalLeaf) == 64, "MetalEraEvalLeaf size mismatch");
static_assert(std::is_trivially_copyable<MetalEraEvalLeaf>::value, "MetalEraEvalLeaf must be POD");

struct MetalEraScoreParams {
  uint32_t num_eval_leaves;
  uint32_t num_active;
  uint32_t bin_stride;
  uint32_t num_buckets;
  uint32_t req_min_eras;
  uint32_t mode;
  uint32_t min_data_in_leaf;
  uint32_t has_monotone;
  uint32_t use_bynode;
  uint32_t pad0;
  float inv_scale_g_hi;
  float inv_scale_g_lo;
  float inv_scale_h_hi;
  float inv_scale_h_lo;
  float lambda_l1;
  float lambda_l2;
  float max_delta_step;
  float path_smooth;
  float min_sum_hessian_hi;
  float min_sum_hessian_lo;
  float min_gain_to_split_hi;
  float min_gain_to_split_lo;
  float era_split_beta;
  float era_split_directional_power;
};
static_assert(sizeof(MetalEraScoreParams) == 96, "MetalEraScoreParams size mismatch");
static_assert(std::is_trivially_copyable<MetalEraScoreParams>::value, "MetalEraScoreParams must be POD");

struct MetalEraSplitOut {
  float primary_hi;
  float primary_lo;
  float secondary_hi;
  float secondary_lo;
  float pooled_gain_hi;
  float pooled_gain_lo;
  uint32_t threshold_bin;
  int32_t left_g_i;
  int32_t left_h_i;
  uint32_t left_count;
  int32_t default_left;
  int32_t valid;
  int32_t inner_feature;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(MetalEraSplitOut) == 64, "MetalEraSplitOut size mismatch");
static_assert(std::is_trivially_copyable<MetalEraSplitOut>::value, "MetalEraSplitOut must be POD");

struct MetalObliqueMinMaxParams {
  uint32_t begin;
  uint32_t count;
  uint32_t N_pad;
  uint32_t num_projs;
  uint32_t blocks_per_proj;
  uint32_t implicit_iota;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(MetalObliqueMinMaxParams) == 32, "MetalObliqueMinMaxParams size mismatch");
static_assert(std::is_trivially_copyable<MetalObliqueMinMaxParams>::value, "MetalObliqueMinMaxParams must be POD");

struct MetalObliqueHistParams {
  uint32_t begin;
  uint32_t count;
  uint32_t N_pad;
  uint32_t num_projs;
  uint32_t blocks_per_proj;
  uint32_t implicit_iota;
  uint32_t const_hess;
  uint32_t pad0;
};
static_assert(sizeof(MetalObliqueHistParams) == 32, "MetalObliqueHistParams size mismatch");
static_assert(std::is_trivially_copyable<MetalObliqueHistParams>::value, "MetalObliqueHistParams must be POD");

struct MetalObliqueScoreParams {
  uint32_t num_projs;
  uint32_t node_count;
  uint32_t min_data_in_leaf;
  uint32_t pad0;
  float node_g_hi;
  float node_g_lo;
  float node_h_hi;
  float node_h_lo;
  float parent_out_hi;
  float parent_out_lo;
  float node_gain_hi;
  float node_gain_lo;
  float inv_scale_g_hi;
  float inv_scale_g_lo;
  float inv_scale_h_hi;
  float inv_scale_h_lo;
  float lambda_l1;
  float lambda_l2;
  float max_delta_step;
  float path_smooth;
  float min_sum_hessian_hi;
  float min_sum_hessian_lo;
  float min_gain_to_split_hi;
  float min_gain_to_split_lo;
};
static_assert(sizeof(MetalObliqueScoreParams) == 96, "MetalObliqueScoreParams size mismatch");
static_assert(std::is_trivially_copyable<MetalObliqueScoreParams>::value, "MetalObliqueScoreParams must be POD");

struct MetalObliqueSplitOut {
  float best_gain_hi;
  float best_gain_lo;
  float left_max;
  float right_min;
  int32_t best_bin;
  uint32_t nonfin_or_zero_span;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(MetalObliqueSplitOut) == 32, "MetalObliqueSplitOut size mismatch");
static_assert(std::is_trivially_copyable<MetalObliqueSplitOut>::value, "MetalObliqueSplitOut must be POD");

/*!
 * \brief Returns Metal Shading Language (MSL) source for advanced training modes:
 *        local_imputation / random_local_imputation split finding, per-era GPU
 *        histograms & subtraction, and sparse_oblique projection minmax + hist128.
 */
const char* GetAdvancedModesMetalSource();

/*!
 * \brief Owns Metal compute pipelines and lazily allocated buffers for advanced
 *        training modes (local_imputation, era_split_mode, sparse_oblique,
 *        linear_tree) so standard Metal GBDT/RF pays zero extra memory or setup.
 */
class MetalAdvancedModes {
 public:
  MetalAdvancedModes();
  ~MetalAdvancedModes();

  MetalAdvancedModes(const MetalAdvancedModes&) = delete;
  MetalAdvancedModes& operator=(const MetalAdvancedModes&) = delete;

  /*! \brief Invalidate dataset-dependent cached GPU buffers and linear metadata. */
  void ResetDataset();

  /*! \brief Scan raw numerical columns for non-finite values (linear_tree=true). */
  void InitLinearTree(const Dataset* train_data);

  /*! \brief Fit per-leaf ridge regression models via LinearLeafSolver::SolveAndStore. old_tree: the tree that a refit
   *  replaces, else nullptr. */
  void FitLinearLeaves(Tree* tree,
                       const Dataset* train_data,
                       const Config* config,
                       const Tree* old_tree,
                       const score_t* gradients,
                       const score_t* hessians,
                       bool is_first_tree,
                       const data_size_t* indices,
                       const std::vector<data_size_t>& leaf_begin,
                       const std::vector<data_size_t>& leaf_count,
                       bool is_constant_hessian = false,
                       bool ignore_auto_max_delta_step = false) const;

  /*! \brief Add piecewise-linear leaf predictions to out_score for partitioned rows. */
  void AddLinearPredictionToScore(const Tree* tree,
                                  const Dataset* train_data,
                                  const data_size_t* indices,
                                  const std::vector<data_size_t>& leaf_begin,
                                  const std::vector<data_size_t>& leaf_count,
                                  double* out_score) const;

  /*!
   * \brief Encode split_find_local_imputation_{i32,long} on an active MTLComputeCommandEncoder.
   *        Opaque void* pointers avoid exposing Objective-C types in pure C++ headers.
   */
  void EncodeLocalImputationSplit(void* encoder_ptr,
                                  void* hist_g_buf,
                                  void* hist_h_buf,
                                  void* active_feats_buf,
                                  void* feat_meta_buf,
                                  void* split_leaves_buf,
                                  void* split_out_buf,
                                  const MetalLocalImpParams& params,
                                  bool use_i32_hist = true);

  /*!
   * \brief Train a full leaf-wise era-splitting tree using GPU per-era histogram
   *        accumulation + sibling subtraction and exact double-precision era scoring
   *        (mean, boltzmann, directional, directional_gain).
   */
  void TrainEraSplitMetal(Tree* tree,
                          const Dataset* train_data,
                          const Config* config,
                          ColSampler* col_sampler,
                          const score_t* gradients,
                          const score_t* hessians,
                          bool is_constant_hessian,
                          double root_sum_g,
                          double root_sum_h,
                          uint32_t gpu_num_features,
                          uint32_t n_pad,
                          bool has_col_bins,
                          const std::vector<int32_t>& feat_to_gpu,
                          const std::vector<int32_t>& gpu_to_feat,
                          const std::vector<int32_t>& wide_feats,
                          const std::vector<std::vector<uint32_t>>& wide_cols,
                          void* col_bins_buf,
                          const uint8_t* col_bins_ptr,
                          void* indices_a_buf,
                          data_size_t* indices_a_ptr,
                          data_size_t* scratch_indices,
                          std::vector<data_size_t>* leaf_begin,
                          std::vector<data_size_t>* leaf_count,
                          bool* root_implicit_iota,
                          bool* indices_sorted_per_leaf,
                          int* out_cur_depth);

  /*!
   * \brief Train a leaf-wise sparse oblique tree using GPU projection minmax +
   *        128-bin histograms for large nodes and exact double-precision evaluation
   *        for small/exact nodes + MHLD supervised directions.
   */
  void TrainSparseObliqueMetal(Tree* tree,
                               const Dataset* train_data,
                               const Config* config,
                               ColSampler* col_sampler,
                               uint64_t tree_counter,
                               const score_t* gradients,
                               const score_t* hessians,
                               bool is_constant_hessian,
                               double root_sum_g,
                               double root_sum_h,
                               void* indices_a_buf,
                               data_size_t* indices_a_ptr,
                               data_size_t* scratch_indices,
                               std::vector<data_size_t>* leaf_begin,
                               std::vector<data_size_t>* leaf_count,
                               bool* root_implicit_iota,
                               bool* indices_sorted_per_leaf,
                               int* out_cur_depth);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace metal
}  // namespace Falcata

#endif  // USE_METAL

#endif  // FALCATA_SRC_TREELEARNER_METAL_METAL_ADVANCED_MODES_HPP_
