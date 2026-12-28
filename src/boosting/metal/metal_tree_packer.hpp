/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_BOOSTING_METAL_METAL_TREE_PACKER_HPP_
#define FALCATA_SRC_BOOSTING_METAL_METAL_TREE_PACKER_HPP_

#include <Falcata/tree.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace Falcata {

struct TreeDevicePacker {
  static int NumLeaves(const Tree& t) { return t.num_leaves_; }
  static int NumCat(const Tree& t) { return t.num_cat_; }
  static int NumOblique(const Tree& t) { return t.num_oblique_; }
  static int LeafDim(const Tree& t) { return t.leaf_value_dim_; }
  static bool IsLinear(const Tree& t) { return t.is_linear_; }
  static const std::vector<int>& SplitFeature(const Tree& t) { return t.split_feature_; }
  static const std::vector<double>& Threshold(const Tree& t) { return t.threshold_; }
  static const std::vector<int8_t>& DecisionType(const Tree& t) { return t.decision_type_; }
  static const std::vector<int>& LeftChild(const Tree& t) { return t.left_child_; }
  static const std::vector<int>& RightChild(const Tree& t) { return t.right_child_; }
  static const std::vector<int>& CatBoundaries(const Tree& t) { return t.cat_boundaries_; }
  static const std::vector<uint32_t>& CatThreshold(const Tree& t) { return t.cat_threshold_; }
  static const std::vector<int>& ObliqueBoundaries(const Tree& t) { return t.oblique_boundaries_; }
  static const std::vector<int>& ObliqueFeatures(const Tree& t) { return t.oblique_features_; }
  static const std::vector<double>& ObliqueWeights(const Tree& t) { return t.oblique_weights_; }
  static const std::vector<double>& ObliqueImputes(const Tree& t) { return t.oblique_imputes_; }
  static const std::vector<int>& ObliqueNodeIdx(const Tree& t) { return t.oblique_node_idx_; }
  static double LeafValue(const Tree& t, int leaf, int k) {
    return t.leaf_value_dim_ > 1 ? t.leaf_values_vec_[static_cast<size_t>(leaf) * t.leaf_value_dim_ + k]
                                 : t.leaf_value_[leaf];
  }
  static bool HasCounts(const Tree& t) {
    const int nl = t.num_leaves_;
    return static_cast<int>(t.leaf_count_.size()) >= nl &&
           (nl <= 1 || static_cast<int>(t.internal_count_.size()) >= nl - 1);
  }
  static int NodeCount(const Tree& t, int node) { return t.internal_count_[node]; }
  static int LeafCount(const Tree& t, int leaf) { return t.leaf_count_[leaf]; }
  static double ExpectedValue(const Tree& t) { return t.ExpectedValue(); }
};

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_METAL_METAL_TREE_PACKER_HPP_
