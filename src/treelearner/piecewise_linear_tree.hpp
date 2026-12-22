/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_PIECEWISE_LINEAR_TREE_HPP_
#define FALCATA_SRC_TREELEARNER_PIECEWISE_LINEAR_TREE_HPP_

#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/piecewise_linear_math.h>
#include <Falcata/tree.h>

#include <cstdint>
#include <vector>

#include "col_sampler.hpp"
#include "data_partition.hpp"

namespace Falcata {

/*!
 * \brief CPU trainer for split-time Piecewise-Linear Decision Trees (GBDT-PL,
 *        Shi, Li & Li, arXiv:1802.05640). Evaluates candidate splits using exact
 *        ridge-regularized child linear-leaf scores over ancestor + split numerical
 *        features (supporting both numerical and categorical splits and missing values),
 *        emits splits directly onto \p tree, and synchronizes \p data_partition so
 *        LinearTreeLearner::CalculateLinear fits the final leaf linear models seamlessly.
 */
class PiecewiseLinearTreeCPU {
 public:
  PiecewiseLinearTreeCPU() = default;
  ~PiecewiseLinearTreeCPU() = default;

  void Train(const Dataset* train_data,
             const Config* config,
             ColSampler* col_sampler,
             const score_t* gradients,
             const score_t* hessians,
             bool is_constant_hessian,
             DataPartition* data_partition,
             Tree* tree);

 private:
  void EnsureFeatureStats(const Dataset* train_data);

  const Dataset* cached_ds_ = nullptr;
  uint64_t cached_version_ = 0;
  std::vector<double> feat_mean_;
  std::vector<double> feat_inv_std_;
  // Unpacked per-feature bin columns [num_features][num_data] for fast cache-friendly random-access reads.
  std::vector<std::vector<uint32_t>> feat_bins_;
};

}  // namespace Falcata

#endif  // FALCATA_SRC_TREELEARNER_PIECEWISE_LINEAR_TREE_HPP_
