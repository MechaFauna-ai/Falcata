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

  void InvalidateCache() {
    cached_ds_ = nullptr;
    cached_version_ = 0;
    cached_num_data_ = -1;
    cached_num_features_ = -1;
  }

 private:
  struct CompactBinCol {
    uint8_t width = 0;  // 0: empty, 1: uint8, 2: uint16, 4: uint32
    std::vector<uint8_t> b8;
    std::vector<uint16_t> b16;
    std::vector<uint32_t> b32;
    inline bool empty() const { return width == 0; }
    inline uint32_t Get(data_size_t row) const {
      if (width == 1) return static_cast<uint32_t>(b8[static_cast<size_t>(row)]);
      if (width == 2) return static_cast<uint32_t>(b16[static_cast<size_t>(row)]);
      return b32[static_cast<size_t>(row)];
    }
  };

  void EnsureFeatureStats(const Dataset* train_data);

  const Dataset* cached_ds_ = nullptr;
  uint64_t cached_version_ = 0;
  data_size_t cached_num_data_ = -1;
  int cached_num_features_ = -1;
  std::vector<double> feat_mean_;
  std::vector<double> feat_inv_std_;
  // Compact per-feature bin columns (1/2/4 bytes per entry based on num_bin) for fast random access.
  std::vector<CompactBinCol> feat_bins_;
};

}  // namespace Falcata

#endif  // FALCATA_SRC_TREELEARNER_PIECEWISE_LINEAR_TREE_HPP_
