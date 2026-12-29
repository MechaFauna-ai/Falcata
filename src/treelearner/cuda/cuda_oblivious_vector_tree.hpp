/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_CUDA_CUDA_OBLIVIOUS_VECTOR_TREE_HPP_
#define FALCATA_SRC_TREELEARNER_CUDA_CUDA_OBLIVIOUS_VECTOR_TREE_HPP_

#ifdef USE_CUDA

#include <Falcata/config.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/dataset.h>

#include <cstdint>
#include <vector>

#include <Falcata/cuda/cuda_column_data.hpp>
#include <Falcata/cuda/cuda_tree.hpp>

#include "../col_sampler.hpp"
#include "../vector_leaf_reg.hpp"
#include "cuda_oblivious_tree.hpp"

namespace Falcata {

/*! \brief A feature's best split of a level, from the device search. For a numerical feature `candidate` is the threshold;
 *  for a categorical one the left side is one bin (one-hot) or a prefix of the feature's bin order, from its start
 *  (direction 0) or its end (direction 1). */
struct ObliviousVectorFeatureBest {
  double gain;
  int candidate;  // -1: no split
  int direction;
  int num_categories;
  int one_hot;
};

/*! \brief One tree's inputs for CUDAObliviousVectorTrainer. Device arrays unless noted. */
struct CUDAObliviousVectorInput {
  const score_t* gradients = nullptr;               // [plane][row]
  const score_t* hessians = nullptr;                // [row], shared by the planes
  /*! \brief quantized training: each plane's packed (int16 hessian, int16 gradient) rows and scales; else empty */
  std::vector<const uint32_t*> quantized_planes;
  const score_t* gradient_scales = nullptr;         // [plane]
  const score_t* hessian_scale = nullptr;           // [1]
  double hessian_ridge_quanta = 0.0;
  int num_planes = 0;
  const double* plane_scales = nullptr;             // host: target_weights' factor on each plane
  const data_size_t* used_indices = nullptr;        // the bag, or null for every row
  data_size_t num_used = 0;
  bool set_outputs = false;                         // the planes are the targets, and the leaves are not refitted
  uint64_t tree_index = 0;
  uint64_t root_key = 0;
};

/*!
 * \brief Grows oblivious (symmetric) multi-target vector-leaf trees on one GPU, by the rules of
 *        vector_leaf_cpu::GrowObliviousVectorTree.
 *
 * Rows and histograms stay on the device. Per level the host receives the nodes' sums and each feature's best split,
 * and sends the next level's outputs. Sums are 64-bit fixed point at a power-of-two scale per plane, so they do not
 * depend on the order of the additions, and a model does not change from run to run.
 */
class CUDAObliviousVectorTrainer {
 public:
  /*! \brief Grow `tree` (a fresh one) and write each used row's leaf to `row_to_leaf` */
  void Train(const Dataset* train_data, const CUDAColumnData* column_data, const Config* config, ColSampler* col_sampler,
             const CUDAObliviousVectorInput& input, CUDATree* tree, int* row_to_leaf);

  size_t bin_order_capacity() const { return cuda_bin_order_.Size(); }
  size_t bin_totals_capacity() const { return cuda_bin_totals_.Size(); }

 private:
  /*! \brief Dequantize the planes if need be, and choose the fixed-point scales */
  void PreparePlanes(const CUDAObliviousVectorInput& input, data_size_t num_data);
  /*! \brief The sums and row counts of `num_nodes` nodes, from the rows' current node ids */
  void SumNodes(const CUDAObliviousVectorInput& input, int num_nodes, std::vector<double>* sum_hess,
                std::vector<double>* sum_grad, std::vector<data_size_t>* count);

  const score_t* gradients_ = nullptr;
  const score_t* hessians_ = nullptr;
  data_size_t stride_ = 0;
  std::vector<double> scales_;                      // host: per plane, hessians first
  CUDAVector<double> cuda_scales_;
  CUDAVector<score_t> cuda_dequantized_;
  CUDAVector<uint32_t> cuda_plane_max_;
  CUDAVector<uint16_t> cuda_node_ids_;              // per used row, its node in path order
  CUDAVector<int64_t> cuda_node_sums_;              // [node][hessian, gradient of plane 0, ...]
  CUDAVector<int32_t> cuda_node_counts_;
  CUDAVector<double> cuda_level_values_;            // [node] hessian, gain; [node][plane] gradient, output
  CUDAVector<data_size_t> cuda_level_counts_;
  CUDAVector<ObliviousFeatureDesc> cuda_descs_;
  CUDAVector<int64_t> cuda_hists_;                  // per feature: [node][bin][hessian, gradient of plane 0, ...]
  CUDAVector<double> cuda_threshold_gains_;         // per feature: [node][bin]
  CUDAVector<uint8_t> cuda_threshold_states_;
  CUDAVector<int> cuda_bin_order_;                  // categorical features only: bins in scan order
  CUDAVector<double> cuda_bin_totals_;              // categorical features only: [bin] sort key, row count, then ratio of each plane
  CUDAVector<int2> cuda_cat_meta_;                  // categorical features only: (has_other, num_cats) per feature in chunk
  CUDAVector<ObliviousVectorFeatureBest> cuda_best_;
  CUDAVector<uint32_t> cuda_split_bits_;
  CUDAVector<int> cuda_node_to_leaf_;
};

}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_SRC_TREELEARNER_CUDA_CUDA_OBLIVIOUS_VECTOR_TREE_HPP_
