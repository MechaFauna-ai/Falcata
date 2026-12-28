/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_METAL_METAL_LEAF_OPS_HPP_
#define FALCATA_SRC_TREELEARNER_METAL_METAL_LEAF_OPS_HPP_

#ifdef USE_METAL

#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/meta.h>
#include <Falcata/tree.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "../col_sampler.hpp"

namespace Falcata {
namespace metal {

/*!
 * \brief Native Metal GPU implementations for leaf-level operations, honest
 *        re-estimation, RefitTree, and piecewise-linear split-gain training
 *        (#1239).
 */
class MetalLeafOps {
 public:
  MetalLeafOps();
  ~MetalLeafOps();

  MetalLeafOps(const MetalLeafOps&) = delete;
  MetalLeafOps& operator=(const MetalLeafOps&) = delete;

  /*! \brief Invalidate dataset-cached buffers when training data changes. */
  void ResetDataset();

  /*! \brief GPU Breiman binary RF leaf renewal (returns false on fallback). */
  bool RenewBreimanBinary(const data_size_t* indices,
                          const std::vector<data_size_t>& leaf_begin,
                          const std::vector<data_size_t>& leaf_count,
                          int n_leaves,
                          data_size_t total_rows,
                          const label_t* labels,
                          const label_t* weights,
                          const uint8_t* row_mult,
                          const data_size_t* bag_mapper,
                          data_size_t data_len,
                          double label_w_neg,
                          double label_w_pos,
                          std::vector<double>* out_sum_wy,
                          std::vector<double>* out_sum_w);

  /*! \brief GPU 2-pass delta-method PGBM leaf variance (returns false on fallback). */
  bool ComputePGBMLeafVariance(const data_size_t* indices,
                               const std::vector<data_size_t>& leaf_begin,
                               const std::vector<data_size_t>& leaf_count,
                               int n_leaves,
                               data_size_t total_rows,
                               const score_t* gradients,
                               const score_t* hessians,
                               const label_t* weights,
                               data_size_t num_data,
                               double lambda_l2,
                               std::vector<double>* out_leaf_var);

  /*! \brief GPU reduction of (sum_g, sum_h) over already-partitioned leaves for RefitTree. */
  bool RefitReducePartitioned(const data_size_t* indices,
                              const std::vector<data_size_t>& leaf_begin,
                              const std::vector<data_size_t>& leaf_count,
                              int n_leaves,
                              data_size_t total_rows,
                              const score_t* gradients,
                              const score_t* hessians,
                              data_size_t num_data,
                              std::vector<double>* out_sum_g,
                              std::vector<double>* out_sum_h);

  /*!
   * \brief GPU count + reduce + stable scatter for RefitTree(old_tree, leaf_pred, ...).
   *        Writes partitioned row indices directly into out_indices and populates
   *        leaf_begin, leaf_count, out_sum_g, out_sum_h.
   */
  bool RefitPartitionAndReduceByLeafPred(const int* leaf_pred,
                                         data_size_t num_data,
                                         int n_leaves,
                                         const score_t* gradients,
                                         const score_t* hessians,
                                         data_size_t* out_indices,
                                         std::vector<data_size_t>* leaf_begin,
                                         std::vector<data_size_t>* leaf_count,
                                         std::vector<double>* out_sum_g,
                                         std::vector<double>* out_sum_h,
                                         void* out_indices_mtl_buf = nullptr);

  /*! \brief GPU exact order-preserving HonestMix64 split into struct and estimation indices. */
  bool HonestSplitIndices(const data_size_t* orig_used_indices,
                          data_size_t active_cnt,
                          uint64_t key_base,
                          uint64_t est_thresh,
                          std::vector<data_size_t>* out_struct_indices,
                          std::vector<data_size_t>* out_est_indices);

  /*!
   * \brief GPU routing of honest estimation rows using GPU col_bins + per-leaf (g, h, cnt) reduction.
   *        Returns false if the tree uses wide (>256-bin) or non-standard splits so caller falls back.
   */
  bool HonestRouteAndReduce(const Tree* tree,
                            const Dataset* train_data,
                            const void* col_bins_buf,
                            const std::vector<int>& feat_to_gpu,
                            uint32_t n_pad,
                            const data_size_t* est_indices,
                            data_size_t n_est,
                            const score_t* gradients,
                            const score_t* hessians,
                            data_size_t num_data,
                            std::vector<int>* out_est_leaf_ids,
                            std::vector<double>* out_lg,
                            std::vector<double>* out_lh,
                            std::vector<data_size_t>* out_lc);

  /*!
   * \brief GPU quantile/median leaf renewal for regression_l1, quantile, mape, multi_quantile.
   *        Handles multiple (leaf, target) jobs in one GPU pass via 8-bit IEEE-754 radix select.
   *        Returns false if unsupported or below GPU crossover so caller uses CPU path.
   */
  bool RenewLeafQuantiles(const data_size_t* indices,
                          const std::vector<data_size_t>& leaf_begin,
                          const std::vector<data_size_t>& leaf_count,
                          int n_leaves,
                          int num_targets,
                          const double* alphas,
                          bool is_mape,
                          const label_t* labels,
                          const label_t* weights,
                          const double* train_score,
                          data_size_t score_stride,
                          const data_size_t* bag_mapper,
                          data_size_t total_num_data,
                          std::vector<double>* out_values,
                          bool filter_nonpositive_weights = false);

  /*!
   * \brief Native Metal piecewise-linear split-gain (GBDT-PL, linear_split_gain=true) tree trainer.
   *        Computes normal-equation bin histograms on Metal GPU and solves exact FP64 Cholesky
   *        ridge-gain splits, writing partitioned indices directly into out_indices.
   *        Returns false if any active feature exceeds 256 bins or allocation fails.
   */
  bool TrainPiecewiseLinearMetal(const Dataset* train_data,
                                 const Config* config,
                                 ColSampler* col_sampler,
                                 const score_t* gradients,
                                 const score_t* hessians,
                                 bool is_constant_hessian,
                                 const data_size_t* used_data_indices,
                                 data_size_t used_data_count,
                                 data_size_t* out_indices,
                                 std::vector<data_size_t>* leaf_begin,
                                 std::vector<data_size_t>* leaf_count,
                                 Tree* tree,
                                 void* out_indices_mtl_buf = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace metal
}  // namespace Falcata

#endif  // USE_METAL
#endif  // FALCATA_SRC_TREELEARNER_METAL_METAL_LEAF_OPS_HPP_
