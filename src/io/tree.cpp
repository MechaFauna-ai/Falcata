/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/tree.h>

#include <Falcata/dataset.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/quadrature_shap.h>
#include <Falcata/utils/threading.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Falcata {

Tree::Tree(int max_leaves, bool track_branch_features, bool is_linear,
           int leaf_value_dim)
  :max_leaves_(max_leaves), track_branch_features_(track_branch_features) {
  CHECK_GT(max_leaves_, 0);
  CHECK_GT(leaf_value_dim, 0);
  CHECK_LE(max_leaves_, std::numeric_limits<int>::max() / leaf_value_dim);
  leaf_value_dim_ = leaf_value_dim;
  left_child_.resize(max_leaves_ - 1);
  right_child_.resize(max_leaves_ - 1);
  split_feature_inner_.resize(max_leaves_ - 1);
  split_feature_.resize(max_leaves_ - 1);
  threshold_in_bin_.resize(max_leaves_ - 1);
  threshold_.resize(max_leaves_ - 1);
  decision_type_.resize(max_leaves_ - 1, 0);
  split_gain_.resize(max_leaves_ - 1);
  leaf_parent_.resize(max_leaves_);
  leaf_value_.resize(max_leaves_);
  if (leaf_value_dim_ > 1) {
    leaf_values_vec_.resize(static_cast<size_t>(max_leaves_) * leaf_value_dim_);
  }
  leaf_weight_.resize(max_leaves_);
  leaf_count_.resize(max_leaves_);
  internal_value_.resize(max_leaves_ - 1);
  internal_weight_.resize(max_leaves_ - 1);
  internal_count_.resize(max_leaves_ - 1);
  leaf_depth_.resize(max_leaves_);
  if (track_branch_features_) {
    branch_features_ = std::vector<std::vector<int>>(max_leaves_);
  }
  // root is in the depth 0
  leaf_depth_[0] = 0;
  num_leaves_ = 1;
  leaf_value_[0] = 0.0f;
  leaf_weight_[0] = 0.0f;
  leaf_parent_[0] = -1;
  shrinkage_ = 1.0f;
  num_cat_ = 0;
  cat_boundaries_.push_back(0);
  cat_boundaries_inner_.push_back(0);
  num_oblique_ = 0;
  oblique_boundaries_.push_back(0);
  max_depth_ = -1;
  is_linear_ = is_linear;
  if (is_linear_) {
    leaf_coeff_.resize(max_leaves_);
    leaf_const_ = std::vector<double>(max_leaves_, 0);
    leaf_features_.resize(max_leaves_);
    leaf_features_inner_.resize(max_leaves_);
  }
  #ifdef USE_CUDA
  is_cuda_tree_ = false;
  #endif  // USE_CUDA
}

Tree::Tree(int max_leaves, bool track_branch_features, bool is_linear,
           int leaf_value_dim, DeferredHostStorageTag, int reserve_leaves)
  : max_leaves_(max_leaves), track_branch_features_(track_branch_features) {
  CHECK_GT(max_leaves_, 0);
  CHECK_GT(leaf_value_dim, 0);
  CHECK_LE(max_leaves_, std::numeric_limits<int>::max() / leaf_value_dim);
  leaf_value_dim_ = leaf_value_dim;
  const int capped_reserve = std::min(std::max(reserve_leaves, 0), max_leaves_);
  if (capped_reserve > 1) {
    const size_t n_leaves = static_cast<size_t>(capped_reserve);
    const size_t n_internal = n_leaves - 1;
    // Reserve capacity without zero-filling so ToHost() can scatter via assign()
    // with zero mallocs, zero memset(0)s, and zero shrink_to_fit()s on the
    // GPU-idle critical path.
    left_child_.reserve(n_internal);
    right_child_.reserve(n_internal);
    split_feature_inner_.reserve(n_internal);
    split_feature_.reserve(n_internal);
    threshold_in_bin_.reserve(n_internal);
    threshold_.reserve(n_internal);
    decision_type_.reserve(n_internal);
    split_gain_.reserve(n_internal);
    leaf_parent_.reserve(n_leaves);
    internal_value_.reserve(n_internal);
    internal_weight_.reserve(n_internal);
    internal_count_.reserve(n_internal);
    leaf_value_.reserve(n_leaves);
    leaf_weight_.reserve(n_leaves);
    leaf_count_.reserve(n_leaves);
    leaf_depth_.reserve(n_leaves);
    if (leaf_value_dim_ > 1) {
      leaf_values_vec_.reserve(n_leaves * static_cast<size_t>(leaf_value_dim_));
    }
  }
  leaf_depth_.assign(1, 0);
  num_leaves_ = 1;
  leaf_value_.assign(1, 0.0);
  if (leaf_value_dim_ > 1) {
    leaf_values_vec_.assign(static_cast<size_t>(leaf_value_dim_), 0.0);
  }
  if (track_branch_features_) {
    branch_features_ = std::vector<std::vector<int>>(max_leaves_);
  }
  shrinkage_ = 1.0f;
  num_cat_ = 0;
  cat_boundaries_.push_back(0);
  cat_boundaries_inner_.push_back(0);
  num_oblique_ = 0;
  oblique_boundaries_.push_back(0);
  max_depth_ = -1;
  is_linear_ = is_linear;
  if (is_linear_) {
    leaf_coeff_.resize(max_leaves_);
    leaf_const_ = std::vector<double>(max_leaves_, 0);
    leaf_features_.resize(max_leaves_);
    leaf_features_inner_.resize(max_leaves_);
  }
  #ifdef USE_CUDA
  is_cuda_tree_ = false;
  #endif  // USE_CUDA
}

int Tree::Split(int leaf, int feature, int real_feature, uint32_t threshold_bin,
                double threshold_double, double left_value, double right_value,
                int left_cnt, int right_cnt, double left_weight, double right_weight, float gain,
                MissingType missing_type, bool default_left) {
  Split(leaf, feature, real_feature, left_value, right_value, left_cnt, right_cnt, left_weight, right_weight, gain);
  int new_node_idx = num_leaves_ - 1;
  decision_type_[new_node_idx] = 0;
  SetDecisionType(&decision_type_[new_node_idx], false, kCategoricalMask);
  SetDecisionType(&decision_type_[new_node_idx], default_left, kDefaultLeftMask);
  SetMissingType(&decision_type_[new_node_idx], static_cast<int8_t>(missing_type));
  threshold_in_bin_[new_node_idx] = threshold_bin;
  threshold_[new_node_idx] = threshold_double;
  ++num_leaves_;
  return num_leaves_ - 1;
}

int Tree::SplitCategorical(int leaf, int feature, int real_feature, const uint32_t* threshold_bin, int num_threshold_bin,
                           const uint32_t* threshold, int num_threshold, double left_value, double right_value,
                           data_size_t left_cnt, data_size_t right_cnt, double left_weight, double right_weight, float gain, MissingType missing_type) {
  Split(leaf, feature, real_feature, left_value, right_value, left_cnt, right_cnt, left_weight, right_weight, gain);
  int new_node_idx = num_leaves_ - 1;
  decision_type_[new_node_idx] = 0;
  SetDecisionType(&decision_type_[new_node_idx], true, kCategoricalMask);
  SetMissingType(&decision_type_[new_node_idx], static_cast<int8_t>(missing_type));
  threshold_in_bin_[new_node_idx] = num_cat_;
  threshold_[new_node_idx] = num_cat_;
  ++num_cat_;
  if (num_threshold < 0 || cat_boundaries_.back() > std::numeric_limits<int>::max() - num_threshold ||
      num_threshold_bin < 0 || cat_boundaries_inner_.back() > std::numeric_limits<int>::max() - num_threshold_bin) {
    Log::Fatal("Categorical threshold bitset size exceeds int32 limit.");
  }
  cat_boundaries_.push_back(cat_boundaries_.back() + num_threshold);
  for (int i = 0; i < num_threshold; ++i) {
    cat_threshold_.push_back(threshold[i]);
  }
  cat_boundaries_inner_.push_back(cat_boundaries_inner_.back() + num_threshold_bin);
  for (int i = 0; i < num_threshold_bin; ++i) {
    cat_threshold_inner_.push_back(threshold_bin[i]);
  }
  ++num_leaves_;
  return num_leaves_ - 1;
}

int Tree::SplitOblique(int leaf, int primary_inner_feature, int primary_real_feature,
                       const std::vector<int>& real_features,
                       const std::vector<double>& weights,
                       const std::vector<double>& imputes,
                       double threshold_double, double left_value, double right_value,
                       data_size_t left_cnt, data_size_t right_cnt, double left_weight, double right_weight,
                       float gain) {
  CHECK_EQ(real_features.size(), weights.size());
  CHECK_EQ(real_features.size(), imputes.size());
  CHECK(!real_features.empty());
  Split(leaf, primary_inner_feature, primary_real_feature, left_value, right_value,
        left_cnt, right_cnt, left_weight, right_weight, gain);
  const int new_node_idx = num_leaves_ - 1;
  decision_type_[new_node_idx] = 0;
  SetDecisionType(&decision_type_[new_node_idx], true, kObliqueMask);
  threshold_in_bin_[new_node_idx] = static_cast<uint32_t>(num_oblique_);
  threshold_[new_node_idx] = threshold_double;
  if (static_cast<int>(oblique_node_idx_.size()) <= new_node_idx) {
    oblique_node_idx_.resize(static_cast<size_t>(new_node_idx) + 1, -1);
  }
  oblique_node_idx_[new_node_idx] = num_oblique_;
  ++num_oblique_;
  if (oblique_boundaries_.empty()) {
    oblique_boundaries_.push_back(0);
  }
  oblique_boundaries_.push_back(oblique_boundaries_.back() + static_cast<int>(real_features.size()));
  oblique_features_.insert(oblique_features_.end(), real_features.begin(), real_features.end());
  oblique_weights_.insert(oblique_weights_.end(), weights.begin(), weights.end());
  oblique_imputes_.insert(oblique_imputes_.end(), imputes.begin(), imputes.end());
  ++num_leaves_;
  return num_leaves_ - 1;
}

void Tree::RebuildObliqueNodeMap() {
  const int n_internal = std::max(0, num_leaves_ - 1);
  if (num_oblique_ <= 0 || n_internal <= 0) {
    oblique_node_idx_.clear();
    return;
  }
  oblique_node_idx_.assign(static_cast<size_t>(n_internal), -1);
  int cur = 0;
  for (int node = 0; node < n_internal; ++node) {
    if (GetDecisionType(decision_type_[node], kObliqueMask)) {
      oblique_node_idx_[node] = cur++;
    }
  }
}

int Tree::PostPrune(double min_gain, std::vector<int>* old_to_new_leaf) {
  const int orig_num_leaves = num_leaves_;
  if (orig_num_leaves <= 1 || !(min_gain > 0.0)) {
    if (old_to_new_leaf != nullptr) {
      old_to_new_leaf->resize(static_cast<size_t>(std::max(orig_num_leaves, 0)));
      for (int i = 0; i < orig_num_leaves; ++i) {
        (*old_to_new_leaf)[i] = i;
      }
    }
    return 0;
  }
  if (num_oblique_ > 0) {
    // Rebuild oblique map cleanly after any compaction below.
    if (static_cast<int>(oblique_node_idx_.size()) < orig_num_leaves - 1) {
      RebuildObliqueNodeMap();
    }
  }

  const int n_internal = orig_num_leaves - 1;
  const size_t dim = static_cast<size_t>(leaf_value_dim_);
  // a vector leaf's merged outputs come from the training-only node outputs; keep them only for this call
  std::vector<double> node_values_vec;
  node_values_vec.swap(internal_values_vec_);
  if (dim > 1 && node_values_vec.size() < static_cast<size_t>(n_internal) * dim) {
    Log::Fatal("Cannot prune a vector-leaf tree without its internal nodes' outputs (a tree loaded from a model does "
               "not have them).");
  }

  // Iterative post-order traversal from root 0 so children are always visited before parents.
  std::vector<int> post_order;
  post_order.reserve(static_cast<size_t>(n_internal));
  {
    std::vector<int> stack;
    stack.reserve(static_cast<size_t>(n_internal));
    stack.push_back(0);
    while (!stack.empty()) {
      const int u = stack.back();
      stack.pop_back();
      post_order.push_back(u);
      if (left_child_[u] >= 0) {
        stack.push_back(left_child_[u]);
      }
      if (right_child_[u] >= 0) {
        stack.push_back(right_child_[u]);
      }
    }
    std::reverse(post_order.begin(), post_order.end());
  }

  std::vector<uint8_t> pruned(static_cast<size_t>(n_internal), 0);
  int num_pruned = 0;
  for (const int u : post_order) {
    const int lc = left_child_[u];
    const int rc = right_child_[u];
    const bool left_is_leaf = (lc < 0) || (pruned[lc] != 0);
    const bool right_is_leaf = (rc < 0) || (pruned[rc] != 0);
    if (left_is_leaf && right_is_leaf && !(static_cast<double>(split_gain_[u]) >= min_gain)) {
      pruned[u] = 1;
      ++num_pruned;
    }
  }

  if (num_pruned == 0) {
    if (old_to_new_leaf != nullptr) {
      old_to_new_leaf->resize(static_cast<size_t>(orig_num_leaves));
      for (int i = 0; i < orig_num_leaves; ++i) {
        (*old_to_new_leaf)[i] = i;
      }
    }
    return 0;
  }

  InvalidateShapCache();

  // Case 1: entire tree collapses to root (single leaf).
  if (pruned[0] != 0) {
    const double root_val = internal_value_[0];
    const double root_weight = internal_weight_[0];
    const int root_count = internal_count_[0];

    num_leaves_ = 1;
    max_depth_ = 0;
    left_child_.clear();
    right_child_.clear();
    split_feature_inner_.clear();
    split_feature_.clear();
    threshold_in_bin_.clear();
    threshold_.clear();
    decision_type_.clear();
    split_gain_.clear();
    internal_value_.clear();
    internal_weight_.clear();
    internal_count_.clear();

    leaf_parent_.assign(1, -1);
    leaf_value_.assign(1, root_val);
    if (dim > 1) {
      node_values_vec.resize(dim);
      leaf_values_vec_.swap(node_values_vec);
      leaf_value_[0] = leaf_values_vec_[0];
    }
    leaf_weight_.assign(1, root_weight);
    leaf_count_.assign(1, root_count);
    leaf_depth_.assign(1, 0);

    num_cat_ = 0;
    cat_boundaries_.assign(1, 0);
    cat_boundaries_inner_.assign(1, 0);
    num_oblique_ = 0;
    oblique_boundaries_.assign(1, 0);
    oblique_features_.clear();
    oblique_weights_.clear();
    oblique_imputes_.clear();
    oblique_node_idx_.clear();
    cat_threshold_.clear();
    cat_threshold_inner_.clear();

    if (track_branch_features_) {
      branch_features_.assign(1, std::vector<int>());
    }
    if (is_linear_) {
      leaf_coeff_.assign(1, std::vector<double>());
      leaf_const_.assign(1, 0.0);
      leaf_features_.assign(1, std::vector<int>());
      leaf_features_inner_.assign(1, std::vector<int>());
    }
    if (old_to_new_leaf != nullptr) {
      old_to_new_leaf->assign(static_cast<size_t>(orig_num_leaves), 0);
    }
    return num_pruned;
  }

  // Case 2: root survives. Assign compacted internal node IDs in pre-order (root stays 0, parent < child).
  const int new_num_leaves = orig_num_leaves - num_pruned;
  const int new_n_internal = new_num_leaves - 1;

  std::vector<int> old_to_new_node(static_cast<size_t>(n_internal), -1);
  std::vector<int> surviving_nodes;
  surviving_nodes.reserve(static_cast<size_t>(new_n_internal));
  std::vector<int> node_depth(static_cast<size_t>(n_internal), 0);
  {
    std::vector<int> stack;
    stack.reserve(static_cast<size_t>(new_n_internal));
    stack.push_back(0);
    while (!stack.empty()) {
      const int u = stack.back();
      stack.pop_back();
      old_to_new_node[u] = static_cast<int>(surviving_nodes.size());
      surviving_nodes.push_back(u);
      const int rc = right_child_[u];
      const int lc = left_child_[u];
      if (rc >= 0 && pruned[rc] == 0) {
        node_depth[rc] = node_depth[u] + 1;
        stack.push_back(rc);
      }
      if (lc >= 0 && pruned[lc] == 0) {
        node_depth[lc] = node_depth[u] + 1;
        stack.push_back(lc);
      }
    }
  }
  CHECK_EQ(static_cast<int>(surviving_nodes.size()), new_n_internal);

  std::vector<int> new_left_child(static_cast<size_t>(new_n_internal));
  std::vector<int> new_right_child(static_cast<size_t>(new_n_internal));
  std::vector<int> new_split_feature_inner(static_cast<size_t>(new_n_internal));
  std::vector<int> new_split_feature(static_cast<size_t>(new_n_internal));
  std::vector<uint32_t> new_threshold_in_bin(static_cast<size_t>(new_n_internal));
  std::vector<double> new_threshold(static_cast<size_t>(new_n_internal));
  std::vector<int8_t> new_decision_type(static_cast<size_t>(new_n_internal));
  std::vector<float> new_split_gain(static_cast<size_t>(new_n_internal));
  std::vector<double> new_internal_value(static_cast<size_t>(new_n_internal));
  std::vector<double> new_internal_weight(static_cast<size_t>(new_n_internal));
  std::vector<int> new_internal_count(static_cast<size_t>(new_n_internal));

  std::vector<int> new_leaf_parent(static_cast<size_t>(new_num_leaves));
  std::vector<double> new_leaf_value(static_cast<size_t>(new_num_leaves));
  std::vector<double> new_leaf_values_vec(dim > 1 ? static_cast<size_t>(new_num_leaves) * dim : 0);
  std::vector<double> new_leaf_weight(static_cast<size_t>(new_num_leaves));
  std::vector<int> new_leaf_count(static_cast<size_t>(new_num_leaves));
  std::vector<int> new_leaf_depth(static_cast<size_t>(new_num_leaves));

  int new_num_cat = 0;
  std::vector<int> new_cat_boundaries;
  std::vector<uint32_t> new_cat_threshold;
  std::vector<int> new_cat_boundaries_inner;
  std::vector<uint32_t> new_cat_threshold_inner;
  new_cat_boundaries.push_back(0);
  new_cat_boundaries_inner.push_back(0);
  int new_num_oblique = 0;
  std::vector<int> new_oblique_boundaries(1, 0);
  std::vector<int> new_oblique_features;
  std::vector<double> new_oblique_weights;
  std::vector<double> new_oblique_imputes;
  std::vector<int> new_oblique_node_idx(static_cast<size_t>(new_n_internal), -1);

  if (old_to_new_leaf != nullptr) {
    old_to_new_leaf->assign(static_cast<size_t>(orig_num_leaves), -1);
  }

  std::vector<int> subtree_stack;
  int next_leaf = 0;
  int max_leaf_depth = 0;

  const auto map_child = [&](const int child_code, const int new_parent, const int parent_depth) -> int {
    if (child_code >= 0 && pruned[child_code] == 0) {
      return old_to_new_node[child_code];
    }
    const int nl = next_leaf++;
    const int depth = parent_depth + 1;
    if (depth > max_leaf_depth) {
      max_leaf_depth = depth;
    }
    new_leaf_parent[nl] = new_parent;
    new_leaf_depth[nl] = depth;
    if (child_code < 0) {
      const int old_leaf = ~child_code;
      new_leaf_value[nl] = leaf_value_[old_leaf];
      if (dim > 1) {
        std::copy_n(leaf_values_vec_.begin() + static_cast<size_t>(old_leaf) * dim, dim,
                    new_leaf_values_vec.begin() + static_cast<size_t>(nl) * dim);
      }
      new_leaf_weight[nl] = leaf_weight_[old_leaf];
      new_leaf_count[nl] = leaf_count_[old_leaf];
      if (old_to_new_leaf != nullptr) {
        (*old_to_new_leaf)[old_leaf] = nl;
      }
    } else {
      // Maximal pruned subtree collapses to this leaf.
      new_leaf_value[nl] = internal_value_[child_code];
      if (dim > 1) {
        std::copy_n(node_values_vec.begin() + static_cast<size_t>(child_code) * dim, dim,
                    new_leaf_values_vec.begin() + static_cast<size_t>(nl) * dim);
        new_leaf_value[nl] = new_leaf_values_vec[static_cast<size_t>(nl) * dim];
      }
      new_leaf_weight[nl] = internal_weight_[child_code];
      new_leaf_count[nl] = internal_count_[child_code];
      if (old_to_new_leaf != nullptr) {
        subtree_stack.clear();
        subtree_stack.push_back(child_code);
        while (!subtree_stack.empty()) {
          const int s = subtree_stack.back();
          subtree_stack.pop_back();
          const int sl = left_child_[s];
          const int sr = right_child_[s];
          if (sl < 0) {
            (*old_to_new_leaf)[~sl] = nl;
          } else {
            subtree_stack.push_back(sl);
          }
          if (sr < 0) {
            (*old_to_new_leaf)[~sr] = nl;
          } else {
            subtree_stack.push_back(sr);
          }
        }
      }
    }
    return ~nl;
  };

  for (int new_u = 0; new_u < new_n_internal; ++new_u) {
    const int old_u = surviving_nodes[new_u];
    const int u_depth = node_depth[old_u];
    new_left_child[new_u] = map_child(left_child_[old_u], new_u, u_depth);
    new_right_child[new_u] = map_child(right_child_[old_u], new_u, u_depth);
    new_split_feature_inner[new_u] = split_feature_inner_[old_u];
    new_split_feature[new_u] = split_feature_[old_u];
    new_decision_type[new_u] = decision_type_[old_u];
    new_split_gain[new_u] = split_gain_[old_u];
    new_internal_value[new_u] = internal_value_[old_u];
    new_internal_weight[new_u] = internal_weight_[old_u];
    new_internal_count[new_u] = internal_count_[old_u];

    if (GetDecisionType(decision_type_[old_u], kCategoricalMask)) {
      const int old_cat_idx = static_cast<int>(threshold_in_bin_[old_u]);
      const int new_cat_idx = new_num_cat++;
      new_threshold_in_bin[new_u] = static_cast<uint32_t>(new_cat_idx);
      new_threshold[new_u] = static_cast<double>(new_cat_idx);

      const int real_begin = cat_boundaries_[old_cat_idx];
      const int real_end = cat_boundaries_[old_cat_idx + 1];
      new_cat_threshold.insert(new_cat_threshold.end(),
                               cat_threshold_.begin() + real_begin,
                               cat_threshold_.begin() + real_end);
      new_cat_boundaries.push_back(static_cast<int>(new_cat_threshold.size()));

      const int inner_begin = cat_boundaries_inner_[old_cat_idx];
      const int inner_end = cat_boundaries_inner_[old_cat_idx + 1];
      new_cat_threshold_inner.insert(new_cat_threshold_inner.end(),
                                     cat_threshold_inner_.begin() + inner_begin,
                                     cat_threshold_inner_.begin() + inner_end);
      new_cat_boundaries_inner.push_back(static_cast<int>(new_cat_threshold_inner.size()));
    } else if (num_oblique_ > 0 && GetDecisionType(decision_type_[old_u], kObliqueMask)) {
      const int old_ob_idx = oblique_node_idx_[old_u];
      const int new_ob_idx = new_num_oblique++;
      new_threshold_in_bin[new_u] = static_cast<uint32_t>(new_ob_idx);
      new_threshold[new_u] = threshold_[old_u];
      new_oblique_node_idx[new_u] = new_ob_idx;
      const int ob_begin = oblique_boundaries_[old_ob_idx];
      const int ob_end = oblique_boundaries_[old_ob_idx + 1];
      new_oblique_features.insert(new_oblique_features.end(),
                                  oblique_features_.begin() + ob_begin,
                                  oblique_features_.begin() + ob_end);
      new_oblique_weights.insert(new_oblique_weights.end(),
                                 oblique_weights_.begin() + ob_begin,
                                 oblique_weights_.begin() + ob_end);
      new_oblique_imputes.insert(new_oblique_imputes.end(),
                                 oblique_imputes_.begin() + ob_begin,
                                 oblique_imputes_.begin() + ob_end);
      new_oblique_boundaries.push_back(static_cast<int>(new_oblique_features.size()));
    } else {
      new_threshold_in_bin[new_u] = threshold_in_bin_[old_u];
      new_threshold[new_u] = threshold_[old_u];
    }
  }
  CHECK_EQ(next_leaf, new_num_leaves);

  if (old_to_new_leaf != nullptr) {
    for (int i = 0; i < orig_num_leaves; ++i) {
      CHECK_GE((*old_to_new_leaf)[i], 0);
      CHECK_LT((*old_to_new_leaf)[i], new_num_leaves);
    }
  }

  num_leaves_ = new_num_leaves;
  max_depth_ = max_leaf_depth;
  left_child_.swap(new_left_child);
  right_child_.swap(new_right_child);
  split_feature_inner_.swap(new_split_feature_inner);
  split_feature_.swap(new_split_feature);
  threshold_in_bin_.swap(new_threshold_in_bin);
  threshold_.swap(new_threshold);
  decision_type_.swap(new_decision_type);
  split_gain_.swap(new_split_gain);
  internal_value_.swap(new_internal_value);
  internal_weight_.swap(new_internal_weight);
  internal_count_.swap(new_internal_count);

  leaf_parent_.swap(new_leaf_parent);
  leaf_value_.swap(new_leaf_value);
  if (dim > 1) {
    leaf_values_vec_.swap(new_leaf_values_vec);
  }
  leaf_weight_.swap(new_leaf_weight);
  leaf_count_.swap(new_leaf_count);
  leaf_depth_.swap(new_leaf_depth);
  leaf_var_.clear();

  num_cat_ = new_num_cat;
  cat_boundaries_.swap(new_cat_boundaries);
  cat_threshold_.swap(new_cat_threshold);
  cat_boundaries_inner_.swap(new_cat_boundaries_inner);
  cat_threshold_inner_.swap(new_cat_threshold_inner);
  num_oblique_ = new_num_oblique;
  oblique_boundaries_.swap(new_oblique_boundaries);
  oblique_features_.swap(new_oblique_features);
  oblique_weights_.swap(new_oblique_weights);
  oblique_imputes_.swap(new_oblique_imputes);
  if (num_oblique_ > 0) {
    oblique_node_idx_.swap(new_oblique_node_idx);
  } else {
    oblique_node_idx_.clear();
  }

  if (track_branch_features_) {
    std::vector<int> new_node_parent(static_cast<size_t>(new_n_internal), -1);
    for (int u = 0; u < new_n_internal; ++u) {
      if (left_child_[u] >= 0) {
        new_node_parent[left_child_[u]] = u;
      }
      if (right_child_[u] >= 0) {
        new_node_parent[right_child_[u]] = u;
      }
    }
    std::vector<std::vector<int>> new_branch_features(static_cast<size_t>(new_num_leaves));
    for (int nl = 0; nl < new_num_leaves; ++nl) {
      std::vector<int>& path = new_branch_features[nl];
      for (int p = leaf_parent_[nl]; p >= 0; p = new_node_parent[p]) {
        path.push_back(split_feature_[p]);
      }
      std::reverse(path.begin(), path.end());
    }
    branch_features_.swap(new_branch_features);
  }
  if (is_linear_) {
    leaf_coeff_.assign(static_cast<size_t>(new_num_leaves), std::vector<double>());
    leaf_const_.assign(static_cast<size_t>(new_num_leaves), 0.0);
    leaf_features_.assign(static_cast<size_t>(new_num_leaves), std::vector<int>());
    leaf_features_inner_.assign(static_cast<size_t>(new_num_leaves), std::vector<int>());
  }

  return num_pruned;
}

namespace {

constexpr uint8_t kDenseFlagIsCat = 1;
constexpr uint8_t kDenseFlagHasMissing = 2;
constexpr uint8_t kDenseFlagDefaultLeft = 4;

enum class DenseBitMode : uint8_t {
  k4Bit = 0,
  k8Bit = 1,
  k16Bit = 2,
  kMixed = 3,
};

enum class DenseNodeKind : uint8_t {
  kPureNumerical = 0,
  kNumericalWithMissing = 1,
  kWithCat = 2,
};

struct alignas(32) DenseScoreNode {
  const void* data;
  int32_t left_child;
  int32_t right_child;
  uint16_t min_bin;
  uint16_t bin_range;
  uint16_t most_freq_bin;
  uint16_t threshold;
  uint16_t missing_bin;
  uint8_t offset;
  uint8_t bit_kind;
  uint8_t flags;
  uint8_t pad[3];
};

static_assert(sizeof(DenseScoreNode) == 32, "DenseScoreNode must be 32 bytes");

template <DenseBitMode BIT_MODE>
inline uint32_t ReadRawDenseBin(const DenseScoreNode& n, data_size_t row) {
  if constexpr (BIT_MODE == DenseBitMode::k8Bit) {
    return static_cast<uint32_t>(static_cast<const uint8_t*>(n.data)[row]);
  } else if constexpr (BIT_MODE == DenseBitMode::k4Bit) {
    const uint8_t packed = static_cast<const uint8_t*>(n.data)[row >> 1];
    return static_cast<uint32_t>((packed >> ((row & 1) << 2)) & 0xf);
  } else if constexpr (BIT_MODE == DenseBitMode::k16Bit) {
    return static_cast<uint32_t>(static_cast<const uint16_t*>(n.data)[row]);
  } else {
    if (n.bit_kind == 8) {
      return static_cast<uint32_t>(static_cast<const uint8_t*>(n.data)[row]);
    } else if (n.bit_kind == 4) {
      const uint8_t packed = static_cast<const uint8_t*>(n.data)[row >> 1];
      return static_cast<uint32_t>((packed >> ((row & 1) << 2)) & 0xf);
    } else if (n.bit_kind == 2) {
      const uint8_t packed = static_cast<const uint8_t*>(n.data)[row >> 2];
      return static_cast<uint32_t>((packed >> ((row & 3) << 1)) & 0x3);
    } else if (n.bit_kind == 1) {
      const uint8_t packed = static_cast<const uint8_t*>(n.data)[row >> 3];
      return static_cast<uint32_t>((packed >> (row & 7)) & 0x1);
    } else {
      return static_cast<uint32_t>(static_cast<const uint16_t*>(n.data)[row]);
    }
  }
}

template <DenseBitMode BIT_MODE, DenseNodeKind NODE_KIND>
inline int StepDenseNode(const DenseScoreNode& n, data_size_t row,
                         const uint32_t* cat_thr, const int* cat_bnd) {
  const uint32_t raw = ReadRawDenseBin<BIT_MODE>(n, row);
  const uint32_t diff = raw - static_cast<uint32_t>(n.min_bin);
  const uint32_t fval = (diff <= static_cast<uint32_t>(n.bin_range))
                            ? (diff + static_cast<uint32_t>(n.offset))
                            : static_cast<uint32_t>(n.most_freq_bin);
  if constexpr (NODE_KIND == DenseNodeKind::kPureNumerical) {
    (void)cat_thr;
    (void)cat_bnd;
    return (fval <= static_cast<uint32_t>(n.threshold)) ? n.left_child : n.right_child;
  } else if constexpr (NODE_KIND == DenseNodeKind::kNumericalWithMissing) {
    (void)cat_thr;
    (void)cat_bnd;
    bool go_left = (fval <= static_cast<uint32_t>(n.threshold));
    if ((n.flags & kDenseFlagHasMissing) != 0 && fval == static_cast<uint32_t>(n.missing_bin)) {
      go_left = (n.flags & kDenseFlagDefaultLeft) != 0;
    }
    return go_left ? n.left_child : n.right_child;
  } else {
    if ((n.flags & kDenseFlagIsCat) != 0) {
      const int cat_idx = static_cast<int>(n.threshold);
      const int start = cat_bnd[cat_idx];
      const int len = cat_bnd[cat_idx + 1] - start;
      return Common::FindInBitset(cat_thr + start, static_cast<size_t>(len), fval)
                 ? n.left_child
                 : n.right_child;
    }
    bool go_left = (fval <= static_cast<uint32_t>(n.threshold));
    if ((n.flags & kDenseFlagHasMissing) != 0 && fval == static_cast<uint32_t>(n.missing_bin)) {
      go_left = (n.flags & kDenseFlagDefaultLeft) != 0;
    }
    return go_left ? n.left_child : n.right_child;
  }
}

template <DenseBitMode BIT_MODE, DenseNodeKind NODE_KIND, bool USE_INDICES>
void ScoreDenseRange(const DenseScoreNode* nodes,
                     const double* leaf_value,
                     const uint32_t* cat_thr,
                     const int* cat_bnd,
                     const data_size_t* used_data_indices,
                     data_size_t start,
                     data_size_t end,
                     double* score) {
  const DenseScoreNode root = nodes[0];
  data_size_t i = start;
  const data_size_t end4 = (end - start >= 4) ? (end - 3) : start;
  for (; i < end4; i += 4) {
    const data_size_t r0 = USE_INDICES ? used_data_indices[i] : i;
    const data_size_t r1 = USE_INDICES ? used_data_indices[i + 1] : (i + 1);
    const data_size_t r2 = USE_INDICES ? used_data_indices[i + 2] : (i + 2);
    const data_size_t r3 = USE_INDICES ? used_data_indices[i + 3] : (i + 3);
    int n0 = StepDenseNode<BIT_MODE, NODE_KIND>(root, r0, cat_thr, cat_bnd);
    int n1 = StepDenseNode<BIT_MODE, NODE_KIND>(root, r1, cat_thr, cat_bnd);
    int n2 = StepDenseNode<BIT_MODE, NODE_KIND>(root, r2, cat_thr, cat_bnd);
    int n3 = StepDenseNode<BIT_MODE, NODE_KIND>(root, r3, cat_thr, cat_bnd);
    while ((n0 | n1 | n2 | n3) >= 0) {
      n0 = StepDenseNode<BIT_MODE, NODE_KIND>(nodes[n0], r0, cat_thr, cat_bnd);
      n1 = StepDenseNode<BIT_MODE, NODE_KIND>(nodes[n1], r1, cat_thr, cat_bnd);
      n2 = StepDenseNode<BIT_MODE, NODE_KIND>(nodes[n2], r2, cat_thr, cat_bnd);
      n3 = StepDenseNode<BIT_MODE, NODE_KIND>(nodes[n3], r3, cat_thr, cat_bnd);
    }
    while ((n0 & n1 & n2 & n3) >= 0) {
      if (n0 >= 0) n0 = StepDenseNode<BIT_MODE, NODE_KIND>(nodes[n0], r0, cat_thr, cat_bnd);
      if (n1 >= 0) n1 = StepDenseNode<BIT_MODE, NODE_KIND>(nodes[n1], r1, cat_thr, cat_bnd);
      if (n2 >= 0) n2 = StepDenseNode<BIT_MODE, NODE_KIND>(nodes[n2], r2, cat_thr, cat_bnd);
      if (n3 >= 0) n3 = StepDenseNode<BIT_MODE, NODE_KIND>(nodes[n3], r3, cat_thr, cat_bnd);
    }
    score[r0] += leaf_value[~n0];
    score[r1] += leaf_value[~n1];
    score[r2] += leaf_value[~n2];
    score[r3] += leaf_value[~n3];
  }
  for (; i < end; ++i) {
    const data_size_t r0 = USE_INDICES ? used_data_indices[i] : i;
    int n0 = StepDenseNode<BIT_MODE, NODE_KIND>(root, r0, cat_thr, cat_bnd);
    while (n0 >= 0) {
      n0 = StepDenseNode<BIT_MODE, NODE_KIND>(nodes[n0], r0, cat_thr, cat_bnd);
    }
    score[r0] += leaf_value[~n0];
  }
}

template <DenseBitMode BIT_MODE, DenseNodeKind NODE_KIND, bool USE_INDICES>
void ScoreDenseParallel(const DenseScoreNode* nodes,
                        const double* leaf_value,
                        const uint32_t* cat_thr,
                        const int* cat_bnd,
                        const data_size_t* used_data_indices,
                        data_size_t num_data,
                        double* score) {
  const int num_threads = OMP_NUM_THREADS();
  constexpr data_size_t kMinRowsPerThread = 1024;
  if (num_threads <= 1 || num_data < kMinRowsPerThread * 2) {
    ScoreDenseRange<BIT_MODE, NODE_KIND, USE_INDICES>(
        nodes, leaf_value, cat_thr, cat_bnd, used_data_indices, 0, num_data, score);
    return;
  }
  const int64_t num_data_64 = static_cast<int64_t>(num_data);
  const int n_blocks = static_cast<int>(
      std::min<int64_t>(num_threads, (num_data_64 + kMinRowsPerThread - 1) / kMinRowsPerThread));
  const int64_t raw_block = (num_data_64 + n_blocks - 1) / n_blocks;
  const int64_t block_size = ((raw_block + 63) / 64) * 64;
#pragma omp parallel for num_threads(num_threads) schedule(static, 1)
  for (int b = 0; b < n_blocks; ++b) {
    const int64_t start_64 = static_cast<int64_t>(b) * block_size;
    if (start_64 < num_data_64) {
      const data_size_t start = static_cast<data_size_t>(start_64);
      const data_size_t end =
          static_cast<data_size_t>(std::min<int64_t>(num_data_64, start_64 + block_size));
      ScoreDenseRange<BIT_MODE, NODE_KIND, USE_INDICES>(
          nodes, leaf_value, cat_thr, cat_bnd, used_data_indices, start, end, score);
    }
  }
}

template <DenseNodeKind NODE_KIND, bool USE_INDICES>
void DispatchDenseBitMode(DenseBitMode bit_mode,
                          const DenseScoreNode* nodes,
                          const double* leaf_value,
                          const uint32_t* cat_thr,
                          const int* cat_bnd,
                          const data_size_t* used_data_indices,
                          data_size_t num_data,
                          double* score) {
  switch (bit_mode) {
    case DenseBitMode::k8Bit:
      ScoreDenseParallel<DenseBitMode::k8Bit, NODE_KIND, USE_INDICES>(
          nodes, leaf_value, cat_thr, cat_bnd, used_data_indices, num_data, score);
      break;
    case DenseBitMode::k4Bit:
      ScoreDenseParallel<DenseBitMode::k4Bit, NODE_KIND, USE_INDICES>(
          nodes, leaf_value, cat_thr, cat_bnd, used_data_indices, num_data, score);
      break;
    case DenseBitMode::k16Bit:
      ScoreDenseParallel<DenseBitMode::k16Bit, NODE_KIND, USE_INDICES>(
          nodes, leaf_value, cat_thr, cat_bnd, used_data_indices, num_data, score);
      break;
    case DenseBitMode::kMixed:
      ScoreDenseParallel<DenseBitMode::kMixed, NODE_KIND, USE_INDICES>(
          nodes, leaf_value, cat_thr, cat_bnd, used_data_indices, num_data, score);
      break;
  }
}

bool TryScoreDense(const Dataset* data,
                   const data_size_t* used_data_indices,
                   data_size_t num_data,
                   double* score,
                   int num_leaves,
                   const std::vector<int>& split_feature_inner,
                   const std::vector<uint32_t>& threshold_in_bin,
                   const std::vector<int8_t>& decision_type,
                   const std::vector<int>& left_child,
                   const std::vector<int>& right_child,
                   const std::vector<double>& leaf_value,
                   const std::vector<uint32_t>& cat_threshold_inner,
                   const std::vector<int>& cat_boundaries_inner) {
  const int num_nodes = num_leaves - 1;
  constexpr int kStackNodeCap = 256;
  DenseScoreNode stack_nodes[kStackNodeCap];
  std::vector<DenseScoreNode> heap_nodes;
  DenseScoreNode* nodes = stack_nodes;
  if (num_nodes > kStackNodeCap) {
    heap_nodes.resize(static_cast<size_t>(num_nodes));
    nodes = heap_nodes.data();
  }

  uint8_t seen_bits = 0;
  bool has_cat = false;
  bool has_missing = false;

  for (int node = 0; node < num_nodes; ++node) {
    const int fidx = split_feature_inner[node];
    uint8_t bit_type = 0;
    uint32_t min_bin = 0;
    uint32_t max_bin = 0;
    uint32_t most_freq_bin = 0;
    const void* ptr = data->GetDenseFeatureData(fidx, &bit_type, &min_bin, &max_bin, &most_freq_bin);
    if (ptr == nullptr ||
        (bit_type != 1 && bit_type != 2 && bit_type != 4 && bit_type != 8 && bit_type != 16)) {
      return false;
    }
    seen_bits |= bit_type;

    // Narrow min_bin, max_bin, and most_freq_bin to the backing DenseBin's VAL_T
    // (uint8_t for 1/2/4/8-bit, uint16_t for 16-bit) before computing offset, matching
    // DenseBinIterator<VAL_T, IS_4BIT>'s constructor verbatim for bit-identity.
    uint16_t min_b = 0;
    uint16_t max_b = 0;
    uint16_t mfb = 0;
    if (bit_type <= 8) {
      min_b = static_cast<uint8_t>(min_bin);
      max_b = static_cast<uint8_t>(max_bin);
      mfb = static_cast<uint8_t>(most_freq_bin);
    } else {
      min_b = static_cast<uint16_t>(min_bin);
      max_b = static_cast<uint16_t>(max_bin);
      mfb = static_cast<uint16_t>(most_freq_bin);
    }
    if (min_b > max_b) {
      return false;
    }

    DenseScoreNode& rec = nodes[node];
    rec.data = ptr;
    rec.left_child = left_child[node];
    rec.right_child = right_child[node];
    rec.min_bin = min_b;
    rec.bin_range = static_cast<uint16_t>(max_b - min_b);
    rec.most_freq_bin = mfb;
    rec.offset = (mfb == 0) ? 1 : 0;
    rec.bit_kind = bit_type;
    rec.flags = 0;
    rec.missing_bin = 0;
    rec.pad[0] = 0;
    rec.pad[1] = 0;
    rec.pad[2] = 0;

    const int8_t dt = decision_type[node];
    if (Tree::GetDecisionType(dt, kCategoricalMask)) {
      const uint32_t raw_cat_idx = threshold_in_bin[node];
      if (raw_cat_idx > 65535u ||
          static_cast<size_t>(raw_cat_idx) + 1 >= cat_boundaries_inner.size()) {
        return false;
      }
      const int start = cat_boundaries_inner[raw_cat_idx];
      const int end = cat_boundaries_inner[raw_cat_idx + 1];
      if (start < 0 || end < start || static_cast<size_t>(end) > cat_threshold_inner.size()) {
        return false;
      }
      rec.threshold = static_cast<uint16_t>(raw_cat_idx);
      rec.flags = kDenseFlagIsCat;
      has_cat = true;
    } else {
      const uint32_t thr = threshold_in_bin[node];
      if (thr > 65535u) {
        return false;
      }
      rec.threshold = static_cast<uint16_t>(thr);
      const uint8_t missing_type = static_cast<uint8_t>(Tree::GetMissingType(dt));
      const bool default_left = Tree::GetDecisionType(dt, kDefaultLeftMask);
      if (missing_type == MissingType::Zero) {
        const uint32_t default_bin = data->FeatureBinMapper(fidx)->GetDefaultBin();
        if (default_left != (default_bin <= thr)) {
          if (default_bin > 65535u) {
            return false;
          }
          rec.missing_bin = static_cast<uint16_t>(default_bin);
          rec.flags = kDenseFlagHasMissing | (default_left ? kDenseFlagDefaultLeft : 0);
          has_missing = true;
        }
      } else if (missing_type == MissingType::NaN) {
        const int num_bin = data->FeatureBinMapper(fidx)->num_bin();
        if (num_bin <= 0) {
          return false;
        }
        const uint32_t local_max_bin = static_cast<uint32_t>(num_bin - 1);
        if (default_left != (local_max_bin <= thr)) {
          if (local_max_bin > 65535u) {
            return false;
          }
          rec.missing_bin = static_cast<uint16_t>(local_max_bin);
          rec.flags = kDenseFlagHasMissing | (default_left ? kDenseFlagDefaultLeft : 0);
          has_missing = true;
        }
      }
    }
  }

  DenseBitMode bit_mode = DenseBitMode::kMixed;
  if (seen_bits == 8) {
    bit_mode = DenseBitMode::k8Bit;
  } else if (seen_bits == 4) {
    bit_mode = DenseBitMode::k4Bit;
  } else if (seen_bits == 16) {
    bit_mode = DenseBitMode::k16Bit;
  }

  const double* leaf_val_ptr = leaf_value.data();
  const uint32_t* cat_thr = cat_threshold_inner.data();
  const int* cat_bnd = cat_boundaries_inner.data();

  if (used_data_indices == nullptr) {
    if (has_cat) {
      ScoreDenseParallel<DenseBitMode::kMixed, DenseNodeKind::kWithCat, false>(
          nodes, leaf_val_ptr, cat_thr, cat_bnd, nullptr, num_data, score);
    } else if (has_missing) {
      DispatchDenseBitMode<DenseNodeKind::kNumericalWithMissing, false>(
          bit_mode, nodes, leaf_val_ptr, cat_thr, cat_bnd, nullptr, num_data, score);
    } else {
      DispatchDenseBitMode<DenseNodeKind::kPureNumerical, false>(
          bit_mode, nodes, leaf_val_ptr, cat_thr, cat_bnd, nullptr, num_data, score);
    }
  } else {
    if (has_cat) {
      ScoreDenseParallel<DenseBitMode::kMixed, DenseNodeKind::kWithCat, true>(
          nodes, leaf_val_ptr, cat_thr, cat_bnd, used_data_indices, num_data, score);
    } else if (has_missing) {
      DispatchDenseBitMode<DenseNodeKind::kNumericalWithMissing, true>(
          bit_mode, nodes, leaf_val_ptr, cat_thr, cat_bnd, used_data_indices, num_data, score);
    } else {
      DispatchDenseBitMode<DenseNodeKind::kPureNumerical, true>(
          bit_mode, nodes, leaf_val_ptr, cat_thr, cat_bnd, used_data_indices, num_data, score);
    }
  }
  return true;
}

}  // namespace

#define PredictionFun(niter, fidx_in_iter, start_pos, decision_fun, iter_idx, \
                      data_idx)                                               \
  std::vector<std::unique_ptr<BinIterator>> iter((niter));                    \
  for (int i = 0; i < (niter); ++i) {                                         \
    iter[i].reset(data->FeatureIterator((fidx_in_iter)));                     \
    iter[i]->Reset((start_pos));                                              \
  }                                                                           \
  for (data_size_t i = start; i < end; ++i) {                                 \
    int node = 0;                                                             \
    while (node >= 0) {                                                       \
      node = decision_fun(iter[(iter_idx)]->Get((data_idx)), node,            \
                          default_bins[node], max_bins[node]);                \
    }                                                                         \
    score[(data_idx)] += static_cast<double>(leaf_value_[~node]);             \
  }

#define PredictionFunVec(niter, fidx_in_iter, start_pos, decision_fun,        \
                         iter_idx, data_idx, plane_stride)                    \
  std::vector<std::unique_ptr<BinIterator>> iter((niter));                    \
  for (int i = 0; i < (niter); ++i) {                                         \
    iter[i].reset(data->FeatureIterator((fidx_in_iter)));                     \
    iter[i]->Reset((start_pos));                                              \
  }                                                                           \
  const int dim = leaf_value_dim_;                                            \
  for (data_size_t i = start; i < end; ++i) {                                 \
    int node = 0;                                                             \
    while (node >= 0) {                                                       \
      node = decision_fun(iter[(iter_idx)]->Get((data_idx)), node,            \
                          default_bins[node], max_bins[node]);                \
    }                                                                         \
    const int leaf = ~node;                                                   \
    const double* vals = leaf_values_vec_.data() +                            \
                         static_cast<size_t>(leaf) * static_cast<size_t>(dim);\
    const data_size_t row = (data_idx);                                       \
    for (int t = 0; t < dim; ++t) {                                           \
      score[static_cast<size_t>(t) * (plane_stride) + row] += vals[t];        \
    }                                                                         \
  }


#define PredictionFunLinear(niter, fidx_in_iter, start_pos, decision_fun,     \
                            iter_idx, data_idx)                               \
  std::vector<std::unique_ptr<BinIterator>> iter((niter));                    \
  for (int i = 0; i < (niter); ++i) {                                         \
    iter[i].reset(data->FeatureIterator((fidx_in_iter)));                     \
    iter[i]->Reset((start_pos));                                              \
  }                                                                           \
  for (data_size_t i = start; i < end; ++i) {                                 \
    int node = 0;                                                             \
    if (num_leaves_ > 1) {                                                    \
      while (node >= 0) {                                                     \
        node = decision_fun(iter[(iter_idx)]->Get((data_idx)), node,          \
                            default_bins[node], max_bins[node]);              \
      }                                                                       \
      node = ~node;                                                           \
    }                                                                         \
    double add_score = leaf_const_[node];                                     \
    bool nan_found = false;                                                   \
    const double* coeff_ptr = leaf_coeff_[node].data();                       \
    const float** data_ptr = feat_ptr[node].data();                           \
    for (size_t j = 0; j < leaf_features_inner_[node].size(); ++j) {          \
       float feat_val = data_ptr[j][(data_idx)];                              \
       if (!std::isfinite(feat_val)) {                                        \
          nan_found = true;                                                   \
          break;                                                              \
       }                                                                      \
       add_score += coeff_ptr[j] * feat_val;                                  \
    }                                                                         \
    if (nan_found) {                                                          \
       score[(data_idx)] += leaf_value_[node];                                \
    } else {                                                                  \
      score[(data_idx)] += add_score;                                         \
    }                                                                         \
}\


void Tree::AddPredictionToScore(const Dataset* data, data_size_t num_data, double* score) const {
  if (!is_linear_ && num_leaves_ <= 1) {
    if (num_data <= 0) {
      return;
    }
    if (leaf_value_dim_ > 1) {
      const size_t plane_stride = data != nullptr ? static_cast<size_t>(data->num_data())
                                                  : static_cast<size_t>(num_data);
      for (int t = 0; t < leaf_value_dim_; ++t) {
        const double val = LeafOutput(0, t);
        if (val != 0.0) {
          double* plane_score = score + static_cast<size_t>(t) * plane_stride;
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_data >= 1024)
          for (data_size_t i = 0; i < num_data; ++i) {
            plane_score[i] += val;
          }
        }
      }
      return;
    }
    if (leaf_value_[0] != 0.0f) {
      const double val = leaf_value_[0];
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_data >= 1024)
      for (data_size_t i = 0; i < num_data; ++i) {
        score[i] += val;
      }
    }
    return;
  }
  if (split_feature_inner_.size() < static_cast<size_t>(num_leaves_ - 1) ||
      threshold_in_bin_.size() < static_cast<size_t>(num_leaves_ - 1)) {
    Log::Fatal("Dataset scoring requires a tree with training bin metadata; use raw prediction for loaded models");
  }
  if (num_data <= 0) {
    return;
  }
  if (num_oblique_ > 0) {
    if (!data->has_raw()) {
      Log::Fatal("Scoring a sparse oblique tree on a Dataset requires raw feature values "
                 "(construct the Dataset with split_axis=sparse_oblique or reference=train_set).");
    }
    // Score oblique tree over Dataset raw numerical columns.
    std::vector<int> used_real_feats;
    std::unordered_map<int, int> real_to_slot;
    auto reg_feat = [&](int rf) {
      if (real_to_slot.find(rf) == real_to_slot.end()) {
        const int slot = static_cast<int>(used_real_feats.size());
        real_to_slot[rf] = slot;
        used_real_feats.push_back(rf);
      }
    };
    const int n_nodes = num_leaves_ - 1;
    for (int u = 0; u < n_nodes; ++u) {
      if (!GetDecisionType(decision_type_[u], kObliqueMask)) {
        reg_feat(split_feature_[u]);
      }
    }
    for (int rf : oblique_features_) {
      reg_feat(rf);
    }
    const size_t n_slots = used_real_feats.size();
    std::vector<int> slot_inner(n_slots, -1);
    std::vector<const float*> slot_raw(n_slots, nullptr);
    std::vector<const double*> slot_raw_double(n_slots, nullptr);
    std::vector<std::vector<double>> slot_bin_val(n_slots);
    std::vector<uint32_t> slot_default_bin(n_slots, 0);
    std::vector<uint32_t> slot_max_bin(n_slots, 0);
    for (size_t s = 0; s < n_slots; ++s) {
      const int inner = data->InnerFeatureIndex(used_real_feats[s]);
      slot_inner[s] = inner;
      if (inner >= 0) {
        const BinMapper* bm = data->FeatureBinMapper(inner);
        const int nb = bm->num_bin();
        slot_default_bin[s] = bm->GetDefaultBin();
        slot_max_bin[s] = static_cast<uint32_t>(nb - 1);
        if (data->has_raw() && bm->bin_type() == BinType::NumericalBin) {
          slot_raw[s] = data->raw_index(inner);
          slot_raw_double[s] = data->raw_index_double(inner);
        } else {
          slot_bin_val[s].resize(static_cast<size_t>(nb));
          for (int b = 0; b < nb; ++b) {
            if (bm->missing_type() == MissingType::NaN && b == nb - 1) {
              slot_bin_val[s][static_cast<size_t>(b)] = std::numeric_limits<double>::quiet_NaN();
            } else {
              slot_bin_val[s][static_cast<size_t>(b)] = bm->BinRepresentativeValue(static_cast<uint32_t>(b));
            }
          }
        }
      }
    }
    std::vector<int> ob_term_slot(oblique_features_.size(), -1);
    for (size_t k = 0; k < oblique_features_.size(); ++k) {
      ob_term_slot[k] = real_to_slot[oblique_features_[k]];
    }
    std::vector<int> node_slot(static_cast<size_t>(n_nodes), -1);
    for (int u = 0; u < n_nodes; ++u) {
      if (!GetDecisionType(decision_type_[u], kObliqueMask)) {
        node_slot[static_cast<size_t>(u)] = real_to_slot[split_feature_[u]];
      }
    }
    Threading::For<data_size_t>(0, num_data, 512, [&](int, data_size_t start, data_size_t end) {
      std::vector<std::unique_ptr<BinIterator>> iters(n_slots);
      for (size_t s = 0; s < n_slots; ++s) {
        if (slot_inner[s] >= 0) {
          iters[s].reset(data->FeatureIterator(slot_inner[s]));
          iters[s]->Reset(start);
        }
      }
      for (data_size_t i = start; i < end; ++i) {
        int node = 0;
        while (node >= 0) {
          if (GetDecisionType(decision_type_[node], kObliqueMask)) {
            const int ob_idx = oblique_node_idx_[node];
            const int b0 = oblique_boundaries_[ob_idx];
            const int b1 = oblique_boundaries_[ob_idx + 1];
            double acc = 0.0;
            for (int k = b0; k < b1; ++k) {
              const int s = ob_term_slot[static_cast<size_t>(k)];
              double v = oblique_imputes_[static_cast<size_t>(k)];
              if (slot_raw_double[static_cast<size_t>(s)] != nullptr) {
                const double rv = slot_raw_double[static_cast<size_t>(s)][i];
                if (!std::isnan(rv)) v = rv;
              } else if (slot_raw[static_cast<size_t>(s)] != nullptr) {
                const double rv = static_cast<double>(slot_raw[static_cast<size_t>(s)][i]);
                if (!std::isnan(rv)) v = rv;
              } else if (iters[static_cast<size_t>(s)] != nullptr) {
                const uint32_t bin = iters[static_cast<size_t>(s)]->Get(i);
                const double bv = slot_bin_val[static_cast<size_t>(s)][bin];
                if (!std::isnan(bv)) v = bv;
              }
              acc += oblique_weights_[static_cast<size_t>(k)] * v;
            }
            node = (acc <= threshold_[node]) ? left_child_[node] : right_child_[node];
          } else {
            const int s = node_slot[static_cast<size_t>(node)];
            const uint32_t bin = (iters[static_cast<size_t>(s)] != nullptr)
                                     ? iters[static_cast<size_t>(s)]->Get(i)
                                     : 0u;
            node = DecisionInner(bin, node, slot_default_bin[static_cast<size_t>(s)],
                                 slot_max_bin[static_cast<size_t>(s)]);
          }
        }
        score[i] += leaf_value_[~node];
      }
    });
    return;
  }
  if (!is_linear_ && leaf_value_dim_ == 1 &&
      TryScoreDense(data, nullptr, num_data, score, num_leaves_,
                    split_feature_inner_, threshold_in_bin_, decision_type_,
                    left_child_, right_child_, leaf_value_,
                    cat_threshold_inner_, cat_boundaries_inner_)) {
    return;
  }
  std::vector<uint32_t> default_bins(num_leaves_ - 1);
  std::vector<uint32_t> max_bins(num_leaves_ - 1);
  for (int i = 0; i < num_leaves_ - 1; ++i) {
    const int fidx = split_feature_inner_[i];
    auto bin_mapper = data->FeatureBinMapper(fidx);
    default_bins[i] = bin_mapper->GetDefaultBin();
    max_bins[i] = bin_mapper->num_bin() - 1;
  }
  if (is_linear_) {
    std::vector<std::vector<const float*>> feat_ptr(num_leaves_);
    for (int leaf_num = 0; leaf_num < num_leaves_; ++leaf_num) {
      for (int feat : leaf_features_inner_[leaf_num]) {
        feat_ptr[leaf_num].push_back(data->raw_index(feat));
      }
    }
    if (num_cat_ > 0) {
      if (data->num_features() > num_leaves_ - 1) {
        Threading::For<data_size_t>(0, num_data, 512, [this, &data, score, &default_bins, &max_bins, &feat_ptr]
        (int, data_size_t start, data_size_t end) {
          PredictionFunLinear(num_leaves_ - 1, split_feature_inner_[i], start, DecisionInner, node, i);
        });
      } else {
        Threading::For<data_size_t>(0, num_data, 512, [this, &data, score, &default_bins, &max_bins, &feat_ptr]
        (int, data_size_t start, data_size_t end) {
          PredictionFunLinear(data->num_features(), i, start, DecisionInner, split_feature_inner_[node], i);
        });
      }
    } else {
      if (data->num_features() > num_leaves_ - 1) {
        Threading::For<data_size_t>(0, num_data, 512, [this, &data, score, &default_bins, &max_bins, &feat_ptr]
        (int, data_size_t start, data_size_t end) {
          PredictionFunLinear(num_leaves_ - 1, split_feature_inner_[i], start, NumericalDecisionInner, node, i);
        });
      } else {
        Threading::For<data_size_t>(0, num_data, 512, [this, &data, score, &default_bins, &max_bins, &feat_ptr]
        (int, data_size_t start, data_size_t end) {
          PredictionFunLinear(data->num_features(), i, start, NumericalDecisionInner, split_feature_inner_[node], i);
        });
      }
    }
  } else if (leaf_value_dim_ > 1) {
    const size_t plane_stride = static_cast<size_t>(data->num_data());
    if (num_cat_ > 0) {
      if (data->num_features() > num_leaves_ - 1) {
        Threading::For<data_size_t>(0, num_data, 512, [this, &data, score, &default_bins, &max_bins, plane_stride]
        (int, data_size_t start, data_size_t end) {
          PredictionFunVec(num_leaves_ - 1, split_feature_inner_[i], start, DecisionInner, node, i, plane_stride);
        });
      } else {
        Threading::For<data_size_t>(0, num_data, 512, [this, &data, score, &default_bins, &max_bins, plane_stride]
        (int, data_size_t start, data_size_t end) {
          PredictionFunVec(data->num_features(), i, start, DecisionInner, split_feature_inner_[node], i, plane_stride);
        });
      }
    } else {
      if (data->num_features() > num_leaves_ - 1) {
        Threading::For<data_size_t>(0, num_data, 512, [this, &data, score, &default_bins, &max_bins, plane_stride]
        (int, data_size_t start, data_size_t end) {
          PredictionFunVec(num_leaves_ - 1, split_feature_inner_[i], start, NumericalDecisionInner, node, i, plane_stride);
        });
      } else {
        Threading::For<data_size_t>(0, num_data, 512, [this, &data, score, &default_bins, &max_bins, plane_stride]
        (int, data_size_t start, data_size_t end) {
          PredictionFunVec(data->num_features(), i, start, NumericalDecisionInner, split_feature_inner_[node], i, plane_stride);
        });
      }
    }
  } else {
    if (num_cat_ > 0) {
      if (data->num_features() > num_leaves_ - 1) {
        Threading::For<data_size_t>(0, num_data, 512, [this, &data, score, &default_bins, &max_bins]
        (int, data_size_t start, data_size_t end) {
          PredictionFun(num_leaves_ - 1, split_feature_inner_[i], start, DecisionInner, node, i);
        });
      } else {
        Threading::For<data_size_t>(0, num_data, 512, [this, &data, score, &default_bins, &max_bins]
        (int, data_size_t start, data_size_t end) {
          PredictionFun(data->num_features(), i, start, DecisionInner, split_feature_inner_[node], i);
        });
      }
    } else {
      if (data->num_features() > num_leaves_ - 1) {
        Threading::For<data_size_t>(0, num_data, 512, [this, &data, score, &default_bins, &max_bins]
        (int, data_size_t start, data_size_t end) {
          PredictionFun(num_leaves_ - 1, split_feature_inner_[i], start, NumericalDecisionInner, node, i);
        });
      } else {
        Threading::For<data_size_t>(0, num_data, 512, [this, &data, score, &default_bins, &max_bins]
        (int, data_size_t start, data_size_t end) {
          PredictionFun(data->num_features(), i, start, NumericalDecisionInner, split_feature_inner_[node], i);
        });
      }
    }
  }
}

std::unique_ptr<Tree> Tree::TryRebindForNumericalDataset(const Dataset* data) const {
  if (data == nullptr || num_leaves_ <= 1 || is_linear_ || num_cat_ > 0 || num_oblique_ > 0) {
    return nullptr;
  }
  const int n_nodes = num_leaves_ - 1;
  std::vector<int> new_inner(static_cast<size_t>(n_nodes), -1);
  std::vector<uint32_t> new_thr_bin(static_cast<size_t>(n_nodes), 0u);
  for (int u = 0; u < n_nodes; ++u) {
    if (!IsNumericalSplit(u) || GetDecisionType(decision_type_[u], kObliqueMask)) {
      return nullptr;
    }
    const int rf = split_feature_[u];
    if (rf < 0 || rf >= data->num_total_features()) {
      return nullptr;
    }
    const int inner = data->InnerFeatureIndex(rf);
    if (inner < 0) {
      return nullptr;
    }
    const BinMapper* bm = data->FeatureBinMapper(inner);
    if (bm == nullptr || bm->bin_type() != BinType::NumericalBin) {
      return nullptr;
    }
    const uint8_t node_mtype = GetMissingType(decision_type_[u]);
    if (node_mtype != static_cast<uint8_t>(bm->missing_type())) {
      return nullptr;
    }
    const int nb = bm->num_bin();
    const int valid_nb = (bm->missing_type() == MissingType::NaN) ? (nb - 1) : nb;
    if (valid_nb <= 0) {
      return nullptr;
    }
    const double thr = threshold_[u];
    int last_left = -1;
    for (int b = 0; b < valid_nb; ++b) {
      if (bm->missing_type() == MissingType::Zero && b == static_cast<int>(bm->GetDefaultBin())) {
        continue;  // zero bin is routed by default_left in NumericalDecisionInner
      }
      const double hi = bm->BinToValue(static_cast<uint32_t>(b));
      if (hi <= thr) {
        if (last_left + 1 != b && !(bm->missing_type() == MissingType::Zero &&
                                    last_left + 1 == static_cast<int>(bm->GetDefaultBin()) && last_left + 2 == b)) {
          return nullptr;
        }
        last_left = b;
      } else {
        const bool strictly_right = (b > 0 && bm->BinToValue(static_cast<uint32_t>(b - 1)) >= thr);
        if (!strictly_right && !(b == 0 && bm->min_val() > thr)) {
          return nullptr;  // threshold straddles this bin
        }
      }
    }
    if (last_left < 0) {
      return nullptr;  // unsigned threshold_in_bin_ cannot represent "no bin <= threshold"
    }
    new_inner[static_cast<size_t>(u)] = inner;
    new_thr_bin[static_cast<size_t>(u)] = static_cast<uint32_t>(last_left);
  }
  std::unique_ptr<Tree> rebound(new Tree(*this));
  rebound->split_feature_inner_ = std::move(new_inner);
  rebound->threshold_in_bin_ = std::move(new_thr_bin);
  return rebound;
}

void Tree::AddPredictionToScoreByRealThreshold(const Dataset* data,
                                               data_size_t num_data,
                                               double* score) const {
  if (num_data <= 0) {
    return;
  }
  if (!is_linear_ && num_leaves_ <= 1) {
    if (leaf_value_dim_ > 1) {
      const size_t plane_stride = data != nullptr ? static_cast<size_t>(data->num_data())
                                                  : static_cast<size_t>(num_data);
      for (int t = 0; t < leaf_value_dim_; ++t) {
        const double val = LeafOutput(0, t);
        if (val != 0.0) {
          double* plane_score = score + static_cast<size_t>(t) * plane_stride;
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_data >= 1024)
          for (data_size_t i = 0; i < num_data; ++i) {
            plane_score[i] += val;
          }
        }
      }
      return;
    }
    if (leaf_value_[0] != 0.0) {
      const double val = leaf_value_[0];
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_data >= 1024)
      for (data_size_t i = 0; i < num_data; ++i) {
        score[i] += val;
      }
    }
    return;
  }
  CHECK_NOTNULL(data);
  if (is_linear_ && !data->has_raw()) {
    Log::Fatal("Scoring a linear tree on a Dataset requires raw feature values "
               "(construct the Dataset with linear_tree=true or reference=train_set).");
  }
  const int n_nodes = std::max(0, num_leaves_ - 1);
  if (num_oblique_ > 0 && !data->has_raw()) {
    Log::Fatal("Scoring a sparse oblique tree on a Dataset requires raw feature values "
               "(construct the Dataset with split_axis=sparse_oblique or reference=train_set).");
  }

  std::vector<int> used_real_feats;
  std::unordered_map<int, int> real_to_slot;
  auto reg_feat = [&](int rf) -> int {
    auto it = real_to_slot.find(rf);
    if (it != real_to_slot.end()) {
      return it->second;
    }
    const int slot = static_cast<int>(used_real_feats.size());
    real_to_slot[rf] = slot;
    used_real_feats.push_back(rf);
    return slot;
  };

  std::vector<int> node_slot(static_cast<size_t>(n_nodes), -1);
  for (int u = 0; u < n_nodes; ++u) {
    if (!GetDecisionType(decision_type_[u], kObliqueMask)) {
      node_slot[static_cast<size_t>(u)] = reg_feat(split_feature_[u]);
    }
  }
  std::vector<int> ob_term_slot;
  if (num_oblique_ > 0) {
    ob_term_slot.resize(oblique_features_.size(), -1);
    for (size_t k = 0; k < oblique_features_.size(); ++k) {
      ob_term_slot[k] = reg_feat(oblique_features_[k]);
    }
  }

  const size_t n_slots = used_real_feats.size();
  std::vector<int> slot_inner(n_slots, -1);
  std::vector<const float*> slot_raw(n_slots, nullptr);
  std::vector<const double*> slot_raw_double(n_slots, nullptr);
  std::vector<std::vector<double>> slot_bin_val(n_slots);
  for (size_t s = 0; s < n_slots; ++s) {
    const int rf = used_real_feats[s];
    const int inner = (rf >= 0 && rf < data->num_total_features()) ? data->InnerFeatureIndex(rf) : -1;
    slot_inner[s] = inner;
    if (inner >= 0) {
      const BinMapper* bm = data->FeatureBinMapper(inner);
      if (data->has_raw() && bm->bin_type() == BinType::NumericalBin) {
        slot_raw[s] = data->raw_index(inner);
        slot_raw_double[s] = data->raw_index_double(inner);
      }
      if (num_oblique_ > 0 && slot_raw[s] == nullptr && slot_raw_double[s] == nullptr) {
        const int nb = bm->num_bin();
        slot_bin_val[s].resize(static_cast<size_t>(nb));
        for (int b = 0; b < nb; ++b) {
          if (bm->missing_type() == MissingType::NaN && b == nb - 1) {
            slot_bin_val[s][static_cast<size_t>(b)] = std::numeric_limits<double>::quiet_NaN();
          } else {
            slot_bin_val[s][static_cast<size_t>(b)] = bm->BinRepresentativeValue(static_cast<uint32_t>(b));
          }
        }
      }
    }
  }

  // Precompute per-node bin -> routing lookup tables using real thresholds:
  // 0 = go right, 1 = go left, 2 = threshold straddles this bin (resolve from raw value when available).
  std::vector<std::vector<uint8_t>> node_go_left(static_cast<size_t>(n_nodes));
  std::vector<uint8_t> node_const_left(static_cast<size_t>(n_nodes), 0);
  std::vector<uint8_t> node_ambiguous_fallback_left(static_cast<size_t>(n_nodes), 0);
  bool warned_dropped_split_feat = false;
  bool warned_straddling_bin_no_raw = false;
  for (int u = 0; u < n_nodes; ++u) {
    if (GetDecisionType(decision_type_[u], kObliqueMask)) {
      continue;
    }
    const int s = node_slot[static_cast<size_t>(u)];
    const int inner = slot_inner[static_cast<size_t>(s)];
    if (inner < 0) {
      if (!warned_dropped_split_feat) {
        Log::Warning("Scoring a refitted tree on a Dataset that dropped constant split feature %d; "
                     "routing assumes 0.0 for the dropped feature (pass reference=train_set to preserve bins).",
                     split_feature_[u]);
        warned_dropped_split_feat = true;
      }
      node_const_left[static_cast<size_t>(u)] = (Decision(0.0, u) == left_child_[u]) ? 1u : 0u;
      continue;
    }
    const BinMapper* bm = data->FeatureBinMapper(inner);
    const int nb = bm->num_bin();
    auto& lut = node_go_left[static_cast<size_t>(u)];
    lut.resize(static_cast<size_t>(nb), 0u);
    if (IsNumericalSplit(u)) {
      const uint8_t node_mtype = GetMissingType(decision_type_[u]);
      const bool def_left = GetDecisionType(decision_type_[u], kDefaultLeftMask);
      const double thr = threshold_[u];
      const int valid_nb = (bm->missing_type() == MissingType::NaN) ? (nb - 1) : nb;
      const bool has_raw_col = (slot_raw_double[static_cast<size_t>(s)] != nullptr ||
                                slot_raw[static_cast<size_t>(s)] != nullptr);
      for (int b = 0; b < nb; ++b) {
        uint8_t route = 0u;
        if (bm->missing_type() == MissingType::NaN && b == nb - 1) {
          route = (NumericalDecision(std::numeric_limits<double>::quiet_NaN(), u) == left_child_[u]) ? 1u : 0u;
        } else if (bm->missing_type() == MissingType::Zero && b == static_cast<int>(bm->GetDefaultBin())) {
          route = (NumericalDecision(0.0, u) == left_child_[u]) ? 1u : 0u;
        } else if (node_mtype == MissingType::Zero && b == static_cast<int>(bm->GetDefaultBin()) &&
                   bm->BinRepresentativeValue(static_cast<uint32_t>(b)) == 0.0) {
          route = def_left ? 1u : 0u;
        } else if (bm->bin_type() == BinType::NumericalBin && b < valid_nb) {
          const double hi = bm->BinToValue(static_cast<uint32_t>(b));
          if (hi <= thr) {
            route = 1u;
          } else if (b > 0 && bm->BinToValue(static_cast<uint32_t>(b - 1)) >= thr) {
            route = 0u;
          } else if (has_raw_col) {
            route = 2u;  // exact raw value will resolve this straddling bin per row
          } else {
            if (!warned_straddling_bin_no_raw) {
              Log::Warning("Scoring a refitted tree whose threshold (%.17g) on feature %d straddles a bin of an "
                           "evaluation Dataset without raw values; using bin midpoint approximation "
                           "(construct the Dataset with reference=train_set or retain raw values for exact routing).",
                           thr, split_feature_[u]);
              warned_straddling_bin_no_raw = true;
            }
            route = (NumericalDecision(bm->BinRepresentativeValue(static_cast<uint32_t>(b)), u) == left_child_[u])
                        ? 1u
                        : 0u;
          }
        } else {
          route = (NumericalDecision(bm->BinRepresentativeValue(static_cast<uint32_t>(b)), u) == left_child_[u])
                      ? 1u
                      : 0u;
        }
        lut[static_cast<size_t>(b)] = route;
      }
      node_ambiguous_fallback_left[static_cast<size_t>(u)] = def_left ? 1u : 0u;
    } else {
      for (int b = 0; b < nb; ++b) {
        // Categorical BinMapper encodes missing/unknown in bin 0 (negative sentinel in bin_2_categorical_[0]);
        // BinToValue(b) returns the exact category integer (or negative sentinel) for every bin.
        const double cat_val = (bm->bin_type() == BinType::CategoricalBin)
                                   ? bm->BinToValue(static_cast<uint32_t>(b))
                                   : bm->BinRepresentativeValue(static_cast<uint32_t>(b));
        lut[static_cast<size_t>(b)] = (CategoricalDecision(cat_val, u) == left_child_[u]) ? 1u : 0u;
      }
    }
  }

  // Linear leaf raw pointers resolved from real feature indices.
  const bool eval_linear = is_linear_ &&
                           static_cast<int>(leaf_features_.size()) >= num_leaves_ &&
                           static_cast<int>(leaf_coeff_.size()) >= num_leaves_ &&
                           static_cast<int>(leaf_const_.size()) >= num_leaves_;
  std::vector<std::vector<const float*>> lin_feat_ptrs;
  if (eval_linear) {
    lin_feat_ptrs.resize(static_cast<size_t>(num_leaves_));
    for (int leaf = 0; leaf < num_leaves_; ++leaf) {
      for (int rf : leaf_features_[static_cast<size_t>(leaf)]) {
        const int inner = (rf >= 0 && rf < data->num_total_features()) ? data->InnerFeatureIndex(rf) : -1;
        const float* ptr = (inner >= 0) ? data->raw_index(inner) : nullptr;
        lin_feat_ptrs[static_cast<size_t>(leaf)].push_back(ptr);
      }
    }
  }

  const size_t plane_stride = static_cast<size_t>(data->num_data());
  Threading::For<data_size_t>(0, num_data, 512, [&](int, data_size_t start, data_size_t end) {
    std::vector<std::unique_ptr<BinIterator>> iters(n_slots);
    for (size_t s = 0; s < n_slots; ++s) {
      if (slot_inner[s] >= 0) {
        iters[s].reset(data->FeatureIterator(slot_inner[s]));
        iters[s]->Reset(start);
      }
    }
    for (data_size_t i = start; i < end; ++i) {
      int node = (num_leaves_ > 1) ? 0 : ~0;
      while (node >= 0) {
        if (num_oblique_ > 0 && GetDecisionType(decision_type_[node], kObliqueMask)) {
          const int ob_idx = oblique_node_idx_[node];
          const int b0 = oblique_boundaries_[ob_idx];
          const int b1 = oblique_boundaries_[ob_idx + 1];
          double acc = 0.0;
          for (int k = b0; k < b1; ++k) {
            const int s = ob_term_slot[static_cast<size_t>(k)];
            double v = oblique_imputes_[static_cast<size_t>(k)];
            if (slot_raw_double[static_cast<size_t>(s)] != nullptr) {
              const double rv = slot_raw_double[static_cast<size_t>(s)][i];
              if (!std::isnan(rv)) v = rv;
            } else if (slot_raw[static_cast<size_t>(s)] != nullptr) {
              const double rv = static_cast<double>(slot_raw[static_cast<size_t>(s)][i]);
              if (!std::isnan(rv)) v = rv;
            } else if (iters[static_cast<size_t>(s)] != nullptr) {
              const uint32_t bin = iters[static_cast<size_t>(s)]->Get(i);
              const double bv = slot_bin_val[static_cast<size_t>(s)][bin];
              if (!std::isnan(bv)) v = bv;
            }
            acc += oblique_weights_[static_cast<size_t>(k)] * v;
          }
          node = (acc <= threshold_[node]) ? left_child_[node] : right_child_[node];
        } else {
          const int s = node_slot[static_cast<size_t>(node)];
          bool go_left = false;
          if (iters[static_cast<size_t>(s)] != nullptr) {
            const uint32_t bin = iters[static_cast<size_t>(s)]->Get(i);
            const auto& lut = node_go_left[static_cast<size_t>(node)];
            const uint8_t route = (bin < lut.size()) ? lut[bin] : 0u;
            if (route == 2u) {
              const double rv = (slot_raw_double[static_cast<size_t>(s)] != nullptr)
                                    ? slot_raw_double[static_cast<size_t>(s)][i]
                                    : static_cast<double>(slot_raw[static_cast<size_t>(s)][i]);
              go_left = (NumericalDecision(rv, node) == left_child_[node]);
            } else {
              go_left = (route != 0u);
            }
          } else {
            go_left = (node_const_left[static_cast<size_t>(node)] != 0u);
          }
          node = go_left ? left_child_[node] : right_child_[node];
        }
      }
      const int leaf = ~node;
      if (eval_linear) {
        double add_score = leaf_const_[static_cast<size_t>(leaf)];
        bool nan_found = false;
        const auto& coeffs = leaf_coeff_[static_cast<size_t>(leaf)];
        const auto& ptrs = lin_feat_ptrs[static_cast<size_t>(leaf)];
        for (size_t j = 0; j < coeffs.size(); ++j) {
          const float feat_val = (ptrs[j] != nullptr) ? ptrs[j][i] : 0.0f;
          if (!std::isfinite(feat_val)) {
            nan_found = true;
            break;
          }
          add_score += coeffs[j] * feat_val;
        }
        score[i] += nan_found ? leaf_value_[static_cast<size_t>(leaf)] : add_score;
      } else if (leaf_value_dim_ > 1) {
        for (int t = 0; t < leaf_value_dim_; ++t) {
          score[static_cast<size_t>(t) * plane_stride + static_cast<size_t>(i)] += LeafOutput(leaf, t);
        }
      } else {
        score[i] += leaf_value_[static_cast<size_t>(leaf)];
      }
    }
  });
}

void Tree::AddPredictionToScore(const Dataset* data,
  const data_size_t* used_data_indices,
  data_size_t num_data, double* score) const {
  if (!is_linear_ && num_leaves_ <= 1) {
    if (num_data <= 0) {
      return;
    }
    if (leaf_value_dim_ > 1) {
      CHECK_NOTNULL(data);
      const size_t plane_stride = static_cast<size_t>(data->num_data());
      for (int t = 0; t < leaf_value_dim_; ++t) {
        const double val = LeafOutput(0, t);
        if (val != 0.0) {
          double* plane_score = score + static_cast<size_t>(t) * plane_stride;
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_data >= 1024)
          for (data_size_t i = 0; i < num_data; ++i) {
            plane_score[used_data_indices[i]] += val;
          }
        }
      }
      return;
    }
    if (leaf_value_[0] != 0.0f) {
      const double val = leaf_value_[0];
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_data >= 1024)
      for (data_size_t i = 0; i < num_data; ++i) {
        score[used_data_indices[i]] += val;
      }
    }
    return;
  }
  if (split_feature_inner_.size() < static_cast<size_t>(num_leaves_ - 1) ||
      threshold_in_bin_.size() < static_cast<size_t>(num_leaves_ - 1)) {
    Log::Fatal("Dataset scoring requires a tree with training bin metadata; use raw prediction for loaded models");
  }
  if (num_data <= 0) {
    return;
  }
  if (num_oblique_ > 0) {
    if (!data->has_raw()) {
      Log::Fatal("Scoring a sparse oblique tree on a Dataset requires raw feature values "
                 "(construct the Dataset with split_axis=sparse_oblique or reference=train_set).");
    }
    std::vector<int> used_real_feats;
    std::unordered_map<int, int> real_to_slot;
    auto reg_feat = [&](int rf) {
      if (real_to_slot.find(rf) == real_to_slot.end()) {
        const int slot = static_cast<int>(used_real_feats.size());
        real_to_slot[rf] = slot;
        used_real_feats.push_back(rf);
      }
    };
    const int n_nodes = num_leaves_ - 1;
    for (int u = 0; u < n_nodes; ++u) {
      if (!GetDecisionType(decision_type_[u], kObliqueMask)) {
        reg_feat(split_feature_[u]);
      }
    }
    for (int rf : oblique_features_) {
      reg_feat(rf);
    }
    const size_t n_slots = used_real_feats.size();
    std::vector<int> slot_inner(n_slots, -1);
    std::vector<const float*> slot_raw(n_slots, nullptr);
    std::vector<const double*> slot_raw_double(n_slots, nullptr);
    std::vector<std::vector<double>> slot_bin_val(n_slots);
    std::vector<uint32_t> slot_default_bin(n_slots, 0);
    std::vector<uint32_t> slot_max_bin(n_slots, 0);
    for (size_t s = 0; s < n_slots; ++s) {
      const int inner = data->InnerFeatureIndex(used_real_feats[s]);
      slot_inner[s] = inner;
      if (inner >= 0) {
        const BinMapper* bm = data->FeatureBinMapper(inner);
        const int nb = bm->num_bin();
        slot_default_bin[s] = bm->GetDefaultBin();
        slot_max_bin[s] = static_cast<uint32_t>(nb - 1);
        if (data->has_raw() && bm->bin_type() == BinType::NumericalBin) {
          slot_raw[s] = data->raw_index(inner);
          slot_raw_double[s] = data->raw_index_double(inner);
        } else {
          slot_bin_val[s].resize(static_cast<size_t>(nb));
          for (int b = 0; b < nb; ++b) {
            if (bm->missing_type() == MissingType::NaN && b == nb - 1) {
              slot_bin_val[s][static_cast<size_t>(b)] = std::numeric_limits<double>::quiet_NaN();
            } else {
              slot_bin_val[s][static_cast<size_t>(b)] = bm->BinRepresentativeValue(static_cast<uint32_t>(b));
            }
          }
        }
      }
    }
    std::vector<int> ob_term_slot(oblique_features_.size(), -1);
    for (size_t k = 0; k < oblique_features_.size(); ++k) {
      ob_term_slot[k] = real_to_slot[oblique_features_[k]];
    }
    std::vector<int> node_slot(static_cast<size_t>(n_nodes), -1);
    for (int u = 0; u < n_nodes; ++u) {
      if (!GetDecisionType(decision_type_[u], kObliqueMask)) {
        node_slot[static_cast<size_t>(u)] = real_to_slot[split_feature_[u]];
      }
    }
    Threading::For<data_size_t>(0, num_data, 512, [&](int, data_size_t start, data_size_t end) {
      std::vector<std::unique_ptr<BinIterator>> iters(n_slots);
      for (size_t s = 0; s < n_slots; ++s) {
        if (slot_inner[s] >= 0) {
          iters[s].reset(data->FeatureIterator(slot_inner[s]));
          iters[s]->Reset(used_data_indices[start]);
        }
      }
      for (data_size_t i = start; i < end; ++i) {
        const data_size_t row = used_data_indices[i];
        int node = 0;
        while (node >= 0) {
          if (GetDecisionType(decision_type_[node], kObliqueMask)) {
            const int ob_idx = oblique_node_idx_[node];
            const int b0 = oblique_boundaries_[ob_idx];
            const int b1 = oblique_boundaries_[ob_idx + 1];
            double acc = 0.0;
            for (int k = b0; k < b1; ++k) {
              const int s = ob_term_slot[static_cast<size_t>(k)];
              double v = oblique_imputes_[static_cast<size_t>(k)];
              if (slot_raw_double[static_cast<size_t>(s)] != nullptr) {
                const double rv = slot_raw_double[static_cast<size_t>(s)][row];
                if (!std::isnan(rv)) v = rv;
              } else if (slot_raw[static_cast<size_t>(s)] != nullptr) {
                const double rv = static_cast<double>(slot_raw[static_cast<size_t>(s)][row]);
                if (!std::isnan(rv)) v = rv;
              } else if (iters[static_cast<size_t>(s)] != nullptr) {
                const uint32_t bin = iters[static_cast<size_t>(s)]->Get(row);
                const double bv = slot_bin_val[static_cast<size_t>(s)][bin];
                if (!std::isnan(bv)) v = bv;
              }
              acc += oblique_weights_[static_cast<size_t>(k)] * v;
            }
            node = (acc <= threshold_[node]) ? left_child_[node] : right_child_[node];
          } else {
            const int s = node_slot[static_cast<size_t>(node)];
            const uint32_t bin = (iters[static_cast<size_t>(s)] != nullptr)
                                     ? iters[static_cast<size_t>(s)]->Get(row)
                                     : 0u;
            node = DecisionInner(bin, node, slot_default_bin[static_cast<size_t>(s)],
                                 slot_max_bin[static_cast<size_t>(s)]);
          }
        }
        score[row] += leaf_value_[~node];
      }
    });
    return;
  }
  if (!is_linear_ && leaf_value_dim_ == 1 &&
      TryScoreDense(data, used_data_indices, num_data, score, num_leaves_,
                    split_feature_inner_, threshold_in_bin_, decision_type_,
                    left_child_, right_child_, leaf_value_,
                    cat_threshold_inner_, cat_boundaries_inner_)) {
    return;
  }
  std::vector<uint32_t> default_bins(num_leaves_ - 1);
  std::vector<uint32_t> max_bins(num_leaves_ - 1);
  for (int i = 0; i < num_leaves_ - 1; ++i) {
    const int fidx = split_feature_inner_[i];
    auto bin_mapper = data->FeatureBinMapper(fidx);
    default_bins[i] = bin_mapper->GetDefaultBin();
    max_bins[i] = bin_mapper->num_bin() - 1;
  }
  if (is_linear_) {
    std::vector<std::vector<const float*>> feat_ptr(num_leaves_);
    for (int leaf_num = 0; leaf_num < num_leaves_; ++leaf_num) {
      for (int feat : leaf_features_inner_[leaf_num]) {
        feat_ptr[leaf_num].push_back(data->raw_index(feat));
      }
    }
    if (num_cat_ > 0) {
      if (data->num_features() > num_leaves_ - 1) {
        Threading::For<data_size_t>(0, num_data, 512, [this, &data, score, used_data_indices, &default_bins, &max_bins, &feat_ptr]
        (int, data_size_t start, data_size_t end) {
          PredictionFunLinear(num_leaves_ - 1, split_feature_inner_[i], used_data_indices[start], DecisionInner,
                              node, used_data_indices[i]);
        });
      } else {
        Threading::For<data_size_t>(0, num_data, 512, [this, &data, score, used_data_indices, &default_bins, &max_bins, &feat_ptr]
        (int, data_size_t start, data_size_t end) {
          PredictionFunLinear(data->num_features(), i, used_data_indices[start], DecisionInner, split_feature_inner_[node], used_data_indices[i]);
        });
      }
    } else {
      if (data->num_features() > num_leaves_ - 1) {
        Threading::For<data_size_t>(0, num_data, 512, [this, &data, score, used_data_indices, &default_bins, &max_bins, &feat_ptr]
        (int, data_size_t start, data_size_t end) {
          PredictionFunLinear(num_leaves_ - 1, split_feature_inner_[i], used_data_indices[start], NumericalDecisionInner,
                              node, used_data_indices[i]);
        });
      } else {
        Threading::For<data_size_t>(0, num_data, 512, [this, &data, score, used_data_indices, &default_bins, &max_bins, &feat_ptr]
        (int, data_size_t start, data_size_t end) {
          PredictionFunLinear(data->num_features(), i, used_data_indices[start], NumericalDecisionInner,
                              split_feature_inner_[node], used_data_indices[i]);
        });
      }
    }
  } else if (leaf_value_dim_ > 1) {
    const size_t plane_stride = static_cast<size_t>(data->num_data());
    if (num_cat_ > 0) {
      if (data->num_features() > num_leaves_ - 1) {
        Threading::For<data_size_t>(0, num_data, 512, [this, &data, score, used_data_indices, &default_bins, &max_bins, plane_stride]
        (int, data_size_t start, data_size_t end) {
          PredictionFunVec(num_leaves_ - 1, split_feature_inner_[i], used_data_indices[start], DecisionInner, node, used_data_indices[i], plane_stride);
        });
      } else {
        Threading::For<data_size_t>(0, num_data, 512, [this, &data, score, used_data_indices, &default_bins, &max_bins, plane_stride]
        (int, data_size_t start, data_size_t end) {
          PredictionFunVec(data->num_features(), i, used_data_indices[start], DecisionInner, split_feature_inner_[node], used_data_indices[i], plane_stride);
        });
      }
    } else {
      if (data->num_features() > num_leaves_ - 1) {
        Threading::For<data_size_t>(0, num_data, 512, [this, &data, score, used_data_indices, &default_bins, &max_bins, plane_stride]
        (int, data_size_t start, data_size_t end) {
          PredictionFunVec(num_leaves_ - 1, split_feature_inner_[i], used_data_indices[start], NumericalDecisionInner, node, used_data_indices[i], plane_stride);
        });
      } else {
        Threading::For<data_size_t>(0, num_data, 512, [this, &data, score, used_data_indices, &default_bins, &max_bins, plane_stride]
        (int, data_size_t start, data_size_t end) {
          PredictionFunVec(data->num_features(), i, used_data_indices[start], NumericalDecisionInner, split_feature_inner_[node], used_data_indices[i], plane_stride);
        });
      }
    }
  } else {
    if (num_cat_ > 0) {
      if (data->num_features() > num_leaves_ - 1) {
        Threading::For<data_size_t>(0, num_data, 512, [this, &data, score, used_data_indices, &default_bins, &max_bins]
        (int, data_size_t start, data_size_t end) {
          PredictionFun(num_leaves_ - 1, split_feature_inner_[i], used_data_indices[start], DecisionInner, node, used_data_indices[i]);
        });
      } else {
        Threading::For<data_size_t>(0, num_data, 512, [this, &data, score, used_data_indices, &default_bins, &max_bins]
        (int, data_size_t start, data_size_t end) {
          PredictionFun(data->num_features(), i, used_data_indices[start], DecisionInner, split_feature_inner_[node], used_data_indices[i]);
        });
      }
    } else {
      if (data->num_features() > num_leaves_ - 1) {
        Threading::For<data_size_t>(0, num_data, 512, [this, &data, score, used_data_indices, &default_bins, &max_bins]
        (int, data_size_t start, data_size_t end) {
          PredictionFun(num_leaves_ - 1, split_feature_inner_[i], used_data_indices[start], NumericalDecisionInner, node, used_data_indices[i]);
        });
      } else {
        Threading::For<data_size_t>(0, num_data, 512, [this, &data, score, used_data_indices, &default_bins, &max_bins]
        (int, data_size_t start, data_size_t end) {
          PredictionFun(data->num_features(), i, used_data_indices[start], NumericalDecisionInner, split_feature_inner_[node], used_data_indices[i]);
        });
      }
    }
  }
}

#undef PredictionFun
#undef PredictionFunVec
#undef PredictionFunLinear

void Tree::GetLeafIndices(const Dataset* data,
                          const data_size_t* used_data_indices,
                          data_size_t num_data, int* out_leaf_indices) const {
  if (num_data <= 0) {
    return;
  }
  if (num_leaves_ <= 1) {
    std::fill(out_leaf_indices, out_leaf_indices + num_data, 0);
    return;
  }
  CHECK_NOTNULL(data);
  CHECK_NOTNULL(used_data_indices);
  CHECK_NOTNULL(out_leaf_indices);
  const int num_nodes = num_leaves_ - 1;
  std::vector<uint32_t> default_bins(static_cast<size_t>(num_nodes));
  std::vector<uint32_t> max_bins(static_cast<size_t>(num_nodes));
  for (int i = 0; i < num_nodes; ++i) {
    const int fidx = split_feature_inner_[i];
    const BinMapper* bm = data->FeatureBinMapper(fidx);
    default_bins[static_cast<size_t>(i)] = bm->GetDefaultBin();
    max_bins[static_cast<size_t>(i)] = bm->num_bin() - 1;
  }
  Threading::For<data_size_t>(0, num_data, 512,
      [this, data, used_data_indices, out_leaf_indices, num_nodes, &default_bins, &max_bins]
      (int, data_size_t start, data_size_t end) {
    std::vector<std::unique_ptr<BinIterator>> iter(static_cast<size_t>(num_nodes));
    for (int i = 0; i < num_nodes; ++i) {
      iter[static_cast<size_t>(i)].reset(data->FeatureIterator(split_feature_inner_[i]));
      iter[static_cast<size_t>(i)]->Reset(used_data_indices[start]);
    }
    for (data_size_t i = start; i < end; ++i) {
      const data_size_t row = used_data_indices[i];
      int node = 0;
      while (node >= 0) {
        const uint32_t fval = iter[static_cast<size_t>(node)]->Get(row);
        node = DecisionInner(fval, node, default_bins[static_cast<size_t>(node)],
                             max_bins[static_cast<size_t>(node)]);
      }
      out_leaf_indices[i] = ~node;
    }
  });
}

double Tree::GetUpperBoundValue() const {
  double upper_bound = leaf_value_[0];
  for (int i = 1; i < num_leaves_; ++i) {
    if (leaf_value_[i] > upper_bound) {
      upper_bound = leaf_value_[i];
    }
  }
  return upper_bound;
}

double Tree::GetLowerBoundValue() const {
  double lower_bound = leaf_value_[0];
  for (int i = 1; i < num_leaves_; ++i) {
    if (leaf_value_[i] < lower_bound) {
      lower_bound = leaf_value_[i];
    }
  }
  return lower_bound;
}

size_t Tree::EstimateTextSize() const {
  const size_t n_leaves = num_leaves_ > 0 ? static_cast<size_t>(num_leaves_) : 0;
  const size_t n_internal = num_leaves_ > 1 ? static_cast<size_t>(num_leaves_ - 1) : 0;
  const size_t dim = leaf_value_dim_ > 1 ? static_cast<size_t>(leaf_value_dim_) : 1;
  size_t est = 256;
  est += n_internal * 68;
  est += n_leaves * 24;
  est += n_leaves * dim * 22;
  if (num_cat_ > 0) {
    est += static_cast<size_t>(num_cat_ + 1) * 5 + cat_threshold_.size() * 2 + 32;
  }
  if (is_linear_) {
    est += n_leaves * 28 + 64;
    for (size_t i = 0; i < n_leaves && i < leaf_coeff_.size(); ++i) {
      est += leaf_coeff_[i].size() * 26;
    }
  }
  return est;
}

void Tree::AppendToString(std::string* out, const std::string* preformatted_shrinkage) const {
  using CommonC::AppendArrayToString;
  using CommonC::AppendIntToString;

  const size_t n_leaves = num_leaves_ > 0 ? static_cast<size_t>(num_leaves_) : 0;
  const size_t n_internal = num_leaves_ > 1 ? static_cast<size_t>(num_leaves_ - 1) : 0;

  out->append("num_leaves=");
  AppendIntToString(num_leaves_, out);
  out->append("\nnum_cat=");
  AppendIntToString(num_cat_, out);
  // Stock LightGBM ignores the oblique_* lines below and would predict wrongly without an error. It requires a
  // split_feature line, so a tree with oblique nodes names it differently, and LightGBM refuses the model.
  out->append(num_oblique_ > 0 ? "\noblique_split_feature=" : "\nsplit_feature=");
  AppendArrayToString(split_feature_, n_internal, out);
  out->append("\nsplit_gain=");
  AppendArrayToString(split_gain_, n_internal, out);
  out->append("\nthreshold=");
  AppendArrayToString<true>(threshold_, n_internal, out);
  out->append("\ndecision_type=");
  AppendArrayToString(decision_type_, n_internal, out);
  out->append("\nleft_child=");
  AppendArrayToString(left_child_, n_internal, out);
  out->append("\nright_child=");
  AppendArrayToString(right_child_, n_internal, out);
  if (leaf_value_dim_ > 1) {
    out->append("\nleaf_value_dim=");
    AppendIntToString(leaf_value_dim_, out);
  }
  out->append("\nleaf_value=");
  if (leaf_value_dim_ == 1) {
    AppendArrayToString<true>(leaf_value_, n_leaves, out);
  } else {
    AppendArrayToString<true>(leaf_values_vec_, n_leaves * static_cast<size_t>(leaf_value_dim_), out);
  }
  out->append("\nleaf_weight=");
  AppendArrayToString<true>(leaf_weight_, n_leaves, out);
  if (has_leaf_var()) {
    out->append("\nleaf_var=");
    AppendArrayToString<true>(leaf_var_, n_leaves, out);
  }
  out->append("\nleaf_count=");
  AppendArrayToString(leaf_count_, n_leaves, out);
  out->append("\ninternal_value=");
  AppendArrayToString(internal_value_, n_internal, out);
  out->append("\ninternal_weight=");
  AppendArrayToString(internal_weight_, n_internal, out);
  out->append("\ninternal_count=");
  AppendArrayToString(internal_count_, n_internal, out);
  if (num_cat_ > 0) {
    out->append("\ncat_boundaries=");
    AppendArrayToString(cat_boundaries_, static_cast<size_t>(num_cat_) + 1, out);
    out->append("\ncat_threshold=");
    AppendArrayToString(cat_threshold_, cat_threshold_.size(), out);
  }
  if (num_oblique_ > 0) {
    out->append("\nnum_oblique=");
    out->append(std::to_string(num_oblique_));
    out->append("\noblique_boundaries=");
    AppendArrayToString(oblique_boundaries_, static_cast<size_t>(num_oblique_) + 1, out);
    out->append("\noblique_features=");
    AppendArrayToString(oblique_features_, oblique_features_.size(), out);
    out->append("\noblique_weights=");
    AppendArrayToString<true>(oblique_weights_, oblique_weights_.size(), out);
    out->append("\noblique_imputes=");
    AppendArrayToString<true>(oblique_imputes_, oblique_imputes_.size(), out);
  }
  out->append(is_linear_ ? "\nis_linear=1\n" : "\nis_linear=0\n");

  if (is_linear_) {
    out->append("leaf_const=");
    AppendArrayToString<true>(leaf_const_, n_leaves, out);
    out->push_back('\n');
    std::vector<int> num_feat(n_leaves);
    for (size_t i = 0; i < n_leaves; ++i) {
      num_feat[i] = static_cast<int>(leaf_coeff_[i].size());
    }
    out->append("num_features=");
    AppendArrayToString(num_feat, n_leaves, out);
    out->append("\nleaf_features=");
    for (size_t i = 0; i < n_leaves; ++i) {
      if (num_feat[i] > 0) {
        AppendArrayToString(leaf_features_[i], leaf_features_[i].size(), out);
        out->push_back(' ');
      }
      out->push_back(' ');
    }
    out->append("\nleaf_coeff=");
    for (size_t i = 0; i < n_leaves; ++i) {
      if (num_feat[i] > 0) {
        AppendArrayToString<true>(leaf_coeff_[i], leaf_coeff_[i].size(), out);
        out->push_back(' ');
      }
      out->push_back(' ');
    }
    out->push_back('\n');
  }
  out->append("shrinkage=");
  if (preformatted_shrinkage != nullptr) {
    out->append(*preformatted_shrinkage);
  } else if (shrinkage_ == 1.0) {
    out->push_back('1');
  } else {
    std::stringstream shrink_buf;
    Common::C_stringstream(shrink_buf);
    shrink_buf << shrinkage_;
    out->append(shrink_buf.str());
  }
  out->append("\n\n");
}

std::string Tree::ToString() const {
  std::string out;
  out.reserve(EstimateTextSize());
  AppendToString(&out);
  return out;
}

std::string Tree::ToJSON() const {
  std::stringstream str_buf;
  Common::C_stringstream(str_buf);
  str_buf << std::setprecision(std::numeric_limits<double>::digits10 + 2);
  str_buf << "\"num_leaves\":" << num_leaves_ << "," << '\n';
  str_buf << "\"num_cat\":" << num_cat_ << "," << '\n';
  str_buf << "\"shrinkage\":" << shrinkage_ << "," << '\n';
  if (leaf_value_dim_ > 1) {
    str_buf << "\"leaf_value_dim\":" << leaf_value_dim_ << "," << '\n';
  }
  if (num_leaves_ == 1) {
    str_buf << "\"tree_structure\":{";
    if (leaf_value_dim_ == 1) {
      str_buf << "\"leaf_value\":" << leaf_value_[0] << ", " << '\n';
    } else {
      str_buf << "\"leaf_value\":[";
      for (int target = 0; target < leaf_value_dim_; ++target) {
        if (target > 0) str_buf << ",";
        str_buf << LeafOutput(0, target);
      }
      str_buf << "], " << '\n';
    }
    if (is_linear_) {
      str_buf << "\"leaf_count\":" << leaf_count_[0] << ", " << '\n';
      str_buf << LinearModelToJSON(0);
    } else {
      str_buf << "\"leaf_count\":" << leaf_count_[0];
    }
    str_buf << "}" << '\n';
  } else {
    str_buf << "\"tree_structure\":" << NodeToJSON(0) << '\n';
  }
  return str_buf.str();
}

std::string Tree::LinearModelToJSON(int index) const {
  std::stringstream str_buf;
  Common::C_stringstream(str_buf);
  str_buf << std::setprecision(std::numeric_limits<double>::digits10 + 2);
  str_buf << "\"leaf_const\":" << leaf_const_[index] << "," << "\n";
  int num_features = static_cast<int>(leaf_features_[index].size());
  if (num_features > 0) {
    str_buf << "\"leaf_features\":[";
    for (int i = 0; i < num_features - 1; ++i) {
      str_buf << leaf_features_[index][i] << ", ";
    }
    str_buf << leaf_features_[index][num_features - 1] << "]" << ", " << "\n";
    str_buf << "\"leaf_coeff\":[";
    for (int i = 0; i < num_features - 1; ++i) {
      str_buf << leaf_coeff_[index][i] << ", ";
    }
    str_buf << leaf_coeff_[index][num_features - 1] << "]" << "\n";
  } else {
    str_buf << "\"leaf_features\":[],\n";
    str_buf << "\"leaf_coeff\":[]\n";
  }
  return str_buf.str();
}

std::string Tree::NodeToJSON(int root) const {
  // iterative, with an explicit stack: one stack frame (and one stringstream) per level overflowed the stack on deep
  // trees -- a valid chain of 10,000 nodes crashed dump_model -- and the output is unchanged
  std::stringstream str_buf;
  Common::C_stringstream(str_buf);
  str_buf << std::setprecision(std::numeric_limits<double>::digits10 + 2);
  const auto open_node = [this, &str_buf](int index) {
    str_buf << "{" << '\n';
    str_buf << "\"split_index\":" << index << "," << '\n';
    str_buf << "\"split_feature\":" << split_feature_[index] << "," << '\n';
    str_buf << "\"split_gain\":" << Common::AvoidInf(split_gain_[index]) << "," << '\n';
    if (num_oblique_ > 0 && GetDecisionType(decision_type_[index], kObliqueMask)) {
      const int ob_idx = oblique_node_idx_[index];
      const int b0 = oblique_boundaries_[ob_idx];
      const int b1 = oblique_boundaries_[ob_idx + 1];
      str_buf << "\"threshold\":" << Common::AvoidInf(threshold_[index]) << "," << '\n';
      str_buf << "\"decision_type\":\"oblique\"," << '\n';
      str_buf << "\"oblique_features\":[";
      for (int k = b0; k < b1; ++k) {
        if (k > b0) str_buf << ",";
        str_buf << oblique_features_[k];
      }
      str_buf << "]," << '\n';
      str_buf << "\"oblique_weights\":[";
      for (int k = b0; k < b1; ++k) {
        if (k > b0) str_buf << ",";
        str_buf << Common::AvoidInf(oblique_weights_[k]);
      }
      str_buf << "]," << '\n';
      str_buf << "\"oblique_imputes\":[";
      for (int k = b0; k < b1; ++k) {
        if (k > b0) str_buf << ",";
        str_buf << Common::AvoidInf(oblique_imputes_[k]);
      }
      str_buf << "]," << '\n';
    } else if (GetDecisionType(decision_type_[index], kCategoricalMask)) {
      int cat_idx = static_cast<int>(threshold_[index]);
      std::vector<int> cats;
      for (int i = cat_boundaries_[cat_idx]; i < cat_boundaries_[cat_idx + 1]; ++i) {
        for (int j = 0; j < 32; ++j) {
          int cat = (i - cat_boundaries_[cat_idx]) * 32 + j;
          if (Common::FindInBitset(cat_threshold_.data() + cat_boundaries_[cat_idx],
                                   cat_boundaries_[cat_idx + 1] - cat_boundaries_[cat_idx], cat)) {
            cats.push_back(cat);
          }
        }
      }
      str_buf << "\"threshold\":\"" << CommonC::Join(cats, "||") << "\"," << '\n';
      str_buf << "\"decision_type\":\"==\"," << '\n';
    } else {
      str_buf << "\"threshold\":" << Common::AvoidInf(threshold_[index]) << "," << '\n';
      str_buf << "\"decision_type\":\"<=\"," << '\n';
    }
    if (GetDecisionType(decision_type_[index], kDefaultLeftMask)) {
      str_buf << "\"default_left\":true," << '\n';
    } else {
      str_buf << "\"default_left\":false," << '\n';
    }
    uint8_t missing_type = GetMissingType(decision_type_[index]);
    if (missing_type == MissingType::None) {
      str_buf << "\"missing_type\":\"None\"," << '\n';
    } else if (missing_type == MissingType::Zero) {
      str_buf << "\"missing_type\":\"Zero\"," << '\n';
    } else {
      str_buf << "\"missing_type\":\"NaN\"," << '\n';
    }
    str_buf << "\"internal_value\":" << internal_value_[index] << "," << '\n';
    str_buf << "\"internal_weight\":" << internal_weight_[index] << "," << '\n';
    str_buf << "\"internal_count\":" << internal_count_[index] << "," << '\n';
    str_buf << "\"left_child\":";
  };
  const auto write_leaf = [this, &str_buf](int index) {
    str_buf << "{" << '\n';
    str_buf << "\"leaf_index\":" << index << "," << '\n';
    if (leaf_value_dim_ == 1) {
      str_buf << "\"leaf_value\":" << leaf_value_[index] << "," << '\n';
    } else {
      str_buf << "\"leaf_value\":[";
      for (int target = 0; target < leaf_value_dim_; ++target) {
        if (target > 0) str_buf << ",";
        str_buf << LeafOutput(index, target);
      }
      str_buf << "]," << '\n';
    }
    str_buf << "\"leaf_weight\":" << leaf_weight_[index] << "," << '\n';
    if (has_leaf_var()) {
      str_buf << "\"leaf_var\":" << leaf_var_[index] << "," << '\n';
    }
    if (is_linear_) {
      str_buf << "\"leaf_count\":" << leaf_count_[index] << "," << '\n';
      str_buf << LinearModelToJSON(index);
    } else {
      str_buf << "\"leaf_count\":" << leaf_count_[index] << '\n';
    }
    str_buf << "}";
  };
  // (node, stage): 0 = not opened, 1 = left subtree written, 2 = right subtree written
  std::vector<std::pair<int, int>> stack(1, {root, 0});
  while (!stack.empty()) {
    const int node = stack.back().first;
    if (node < 0) {
      write_leaf(~node);
      stack.pop_back();
    } else if (stack.back().second == 0) {
      open_node(node);
      stack.back().second = 1;
      stack.emplace_back(left_child_[node], 0);
    } else if (stack.back().second == 1) {
      str_buf << "," << '\n' << "\"right_child\":";
      stack.back().second = 2;
      stack.emplace_back(right_child_[node], 0);
    } else {
      str_buf << '\n' << "}";
      stack.pop_back();
    }
  }
  return str_buf.str();
}

namespace {

inline int UintDigits(uint64_t v) {
  int d = 1;
  while (v >= 10) {
    v /= 10;
    ++d;
  }
  return d;
}

// Sum of decimal digit lengths for all integers in [0, count).
inline int64_t SumUintDigits(int count) {
  if (count <= 0) {
    return 0;
  }
  int64_t total = 0;
  int64_t start = 0;
  int64_t limit = 10;
  int digits = 1;
  while (start < count) {
    const int64_t end = std::min<int64_t>(count, limit);
    total += (end - start) * digits;
    start = end;
    limit *= 10;
    ++digits;
  }
  return total;
}

inline char* WriteUint(uint64_t v, char* dst) {
  char tmp[24];
  int len = 0;
  do {
    tmp[len++] = static_cast<char>('0' + (v % 10));
    v /= 10;
  } while (v != 0);
  for (int i = len - 1; i >= 0; --i) {
    *dst++ = tmp[i];
  }
  return dst;
}

inline int64_t CatThresholdFormattedLen(const uint32_t* bits, int num_words) {
  int64_t total = 0;
  bool first = true;
  for (int w_idx = 0; w_idx < num_words; ++w_idx) {
    const uint32_t w = bits[w_idx];
    if (w == 0) {
      continue;
    }
    const int base = w_idx * 32;
    for (int b = 0; b < 32; ++b) {
      if ((w >> b) & 1u) {
        if (!first) {
          total += 2;
        }
        total += UintDigits(static_cast<uint64_t>(base + b));
        first = false;
      }
    }
  }
  return total;
}

inline char* WriteCatThreshold(const uint32_t* bits, int num_words, char* dst) {
  bool first = true;
  for (int w_idx = 0; w_idx < num_words; ++w_idx) {
    const uint32_t w = bits[w_idx];
    if (w == 0) {
      continue;
    }
    const int base = w_idx * 32;
    for (int b = 0; b < 32; ++b) {
      if ((w >> b) & 1u) {
        if (!first) {
          *dst++ = '|';
          *dst++ = '|';
        }
        dst = WriteUint(static_cast<uint64_t>(base + b), dst);
        first = false;
      }
    }
  }
  return dst;
}

// Matches std::stringstream << std::setprecision(17) producing an integer literal
// (no decimal point or exponent) so json.loads() parses it as a Python int.
inline bool IsJsonIntegerDouble(double x) {
  return std::isfinite(x) && x == std::trunc(x) && std::abs(x) < 1e17;
}

}  // namespace

void Tree::GetDataFrameExportSizes(int tree_idx,
                                   int64_t* out_num_nodes,
                                   int64_t* out_node_index_buf_len,
                                   int64_t* out_cat_threshold_buf_len) const {
  CHECK_GE(tree_idx, 0);
  if (num_oblique_ > 0) {
    Log::Fatal("TreesToDataFrame does not support sparse oblique trees.");
  }
  const int tree_digits = UintDigits(static_cast<uint64_t>(tree_idx));
  if (num_leaves_ <= 1) {
    *out_num_nodes = 1;
    // "{tree_idx}-L0"
    *out_node_index_buf_len = static_cast<int64_t>(tree_digits) + 3;
    *out_cat_threshold_buf_len = 0;
    return;
  }
  const int num_splits = num_leaves_ - 1;
  const int64_t num_nodes = static_cast<int64_t>(num_leaves_) + num_splits;
  *out_num_nodes = num_nodes;
  // Each node is "{tree_idx}-S{s}" or "{tree_idx}-L{l}" (prefix "{tree_idx}-S"/"-L" has tree_digits + 2 bytes).
  *out_node_index_buf_len =
      num_nodes * (static_cast<int64_t>(tree_digits) + 2) +
      SumUintDigits(num_splits) + SumUintDigits(num_leaves_);
  int64_t cat_bytes = 0;
  if (num_cat_ > 0) {
    for (int s = 0; s < num_splits; ++s) {
      if (GetDecisionType(decision_type_[s], kCategoricalMask)) {
        const int cat_idx = static_cast<int>(threshold_[s]);
        CHECK_GE(cat_idx, 0);
        CHECK_LT(cat_idx + 1, static_cast<int>(cat_boundaries_.size()));
        const int start = cat_boundaries_[cat_idx];
        const int end = cat_boundaries_[cat_idx + 1];
        cat_bytes += CatThresholdFormattedLen(cat_threshold_.data() + start, end - start);
      }
    }
  }
  *out_cat_threshold_buf_len = cat_bytes;
}

uint32_t Tree::ExportToDataFrameColumns(int tree_idx,
                                        int64_t row_offset,
                                        int64_t node_index_byte_offset,
                                        int64_t cat_threshold_byte_offset,
                                        const TreeDataFrameBuffers& bufs) const {
  if (num_oblique_ > 0) {
    Log::Fatal("TreesToDataFrame does not support sparse oblique trees.");
  }
  if (leaf_value_dim_ > 1) {
    if (bufs.vector_leaf_values == nullptr || bufs.leaf_value_dim != leaf_value_dim_) {
      Log::Fatal(
          "TreesToDataFrame: vector-leaf model (leaf_value_dim=%d) requires FLC_BoosterTreesToDataFrameVector "
          "with matching leaf_value_dim (got %d).",
          leaf_value_dim_, bufs.leaf_value_dim);
    }
  }
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  const int32_t vec_dim = bufs.leaf_value_dim;
  char prefix_buf[24];
  char* prefix_end = WriteUint(static_cast<uint64_t>(tree_idx), prefix_buf);
  *prefix_end++ = '-';
  const size_t prefix_len = static_cast<size_t>(prefix_end - prefix_buf);

  if (num_leaves_ <= 1) {
    const int64_t r = row_offset;
    bufs.tree_index[r] = static_cast<int64_t>(tree_idx);
    bufs.node_depth[r] = 1;
    bufs.node_index_offsets[r] = node_index_byte_offset;
    char* p = bufs.node_index_buf + node_index_byte_offset;
    std::memcpy(p, prefix_buf, prefix_len);
    p += prefix_len;
    *p++ = 'L';
    *p++ = '0';
    bufs.left_child_row[r] = -1;
    bufs.right_child_row[r] = -1;
    bufs.parent_row[r] = -1;
    bufs.split_feature[r] = -1;
    bufs.split_gain[r] = kNaN;
    bufs.threshold[r] = kNaN;
    if (bufs.cat_threshold_offsets != nullptr) {
      bufs.cat_threshold_offsets[r] = cat_threshold_byte_offset;
    }
    bufs.decision_type[r] = 0;
    bufs.missing_direction[r] = 0;
    bufs.missing_type[r] = 0;
    const double val = leaf_value_[0];
    bufs.value[r] = val;
    if (bufs.vector_leaf_values != nullptr) {
      double* vdst = bufs.vector_leaf_values + r * static_cast<int64_t>(vec_dim);
      if (leaf_value_dim_ > 1) {
        std::memcpy(vdst, leaf_values_vec_.data(), static_cast<size_t>(leaf_value_dim_) * sizeof(double));
      } else {
        vdst[0] = val;
        for (int32_t t = 1; t < vec_dim; ++t) {
          vdst[t] = kNaN;
        }
      }
    }
    bufs.weight[r] = kNaN;
    bufs.count[r] = -1;
    return kTreeDataFrameFlagHasSingleNodeTree |
           kTreeDataFrameFlagAllWeightsInt |
           (IsJsonIntegerDouble(val) ? kTreeDataFrameFlagAllValuesInt : 0u);
  }

  struct Frame {
    int node;
    int32_t parent_row;
    int32_t depth;
    bool is_right;
  };
  std::vector<Frame> stack;
  stack.reserve(64);
  stack.push_back({0, -1, 1, false});

  int64_t r = row_offset;
  int64_t node_pos = node_index_byte_offset;
  int64_t cat_pos = cat_threshold_byte_offset;
  uint32_t has_flags = kTreeDataFrameFlagHasSplit;
  bool all_weights_int = true;
  bool all_values_int = true;

  while (!stack.empty()) {
    const Frame cur = stack.back();
    stack.pop_back();
    const int32_t r32 = static_cast<int32_t>(r);
    if (cur.is_right) {
      bufs.right_child_row[cur.parent_row] = r32;
    }
    bufs.tree_index[r] = static_cast<int64_t>(tree_idx);
    bufs.node_depth[r] = static_cast<int64_t>(cur.depth);
    bufs.node_index_offsets[r] = node_pos;
    char* p = bufs.node_index_buf + node_pos;
    std::memcpy(p, prefix_buf, prefix_len);
    p += prefix_len;
    bufs.parent_row[r] = cur.parent_row;

    if (cur.node >= 0) {
      const int s = cur.node;
      *p++ = 'S';
      p = WriteUint(static_cast<uint64_t>(s), p);
      node_pos = static_cast<int64_t>(p - bufs.node_index_buf);

      bufs.left_child_row[r] = r32 + 1;
      bufs.right_child_row[r] = -1;
      bufs.split_feature[r] = split_feature_[s];
      bufs.split_gain[r] = static_cast<double>(Common::AvoidInf(split_gain_[s]));
      if (bufs.cat_threshold_offsets != nullptr) {
        bufs.cat_threshold_offsets[r] = cat_pos;
      }
      const int8_t dt = decision_type_[s];
      if (GetDecisionType(dt, kCategoricalMask)) {
        has_flags |= kTreeDataFrameFlagHasCategoricalSplit;
        bufs.threshold[r] = kNaN;
        bufs.decision_type[r] = 2;
        if (bufs.cat_threshold_buf != nullptr) {
          const int cat_idx = static_cast<int>(threshold_[s]);
          const int start = cat_boundaries_[cat_idx];
          const int end = cat_boundaries_[cat_idx + 1];
          char* cat_end = WriteCatThreshold(
              cat_threshold_.data() + start, end - start,
              bufs.cat_threshold_buf + cat_pos);
          cat_pos = static_cast<int64_t>(cat_end - bufs.cat_threshold_buf);
        }
      } else {
        has_flags |= kTreeDataFrameFlagHasNumericSplit;
        bufs.threshold[r] = Common::AvoidInf(threshold_[s]);
        bufs.decision_type[r] = 1;
      }
      bufs.missing_direction[r] = GetDecisionType(dt, kDefaultLeftMask) ? 2 : 1;
      const uint8_t mtype = GetMissingType(dt);
      if (mtype == MissingType::None) {
        bufs.missing_type[r] = 1;
      } else if (mtype == MissingType::Zero) {
        bufs.missing_type[r] = 2;
      } else {
        bufs.missing_type[r] = 3;
      }
      const double val = internal_value_[s];
      const double wgt = internal_weight_[s];
      bufs.value[r] = val;
      if (bufs.vector_leaf_values != nullptr) {
        double* vdst = bufs.vector_leaf_values + r * static_cast<int64_t>(vec_dim);
        for (int32_t t = 0; t < vec_dim; ++t) {
          vdst[t] = kNaN;
        }
      }
      bufs.weight[r] = wgt;
      bufs.count[r] = static_cast<int64_t>(internal_count_[s]);
      if (all_values_int && !IsJsonIntegerDouble(val)) {
        all_values_int = false;
      }
      if (all_weights_int && !IsJsonIntegerDouble(wgt)) {
        all_weights_int = false;
      }
      // Push right first so left is visited first (pre-order DFS).
      stack.push_back({right_child_[s], r32, cur.depth + 1, true});
      stack.push_back({left_child_[s], r32, cur.depth + 1, false});
    } else {
      const int leaf = ~cur.node;
      *p++ = 'L';
      p = WriteUint(static_cast<uint64_t>(leaf), p);
      node_pos = static_cast<int64_t>(p - bufs.node_index_buf);

      bufs.left_child_row[r] = -1;
      bufs.right_child_row[r] = -1;
      bufs.split_feature[r] = -1;
      bufs.split_gain[r] = kNaN;
      bufs.threshold[r] = kNaN;
      if (bufs.cat_threshold_offsets != nullptr) {
        bufs.cat_threshold_offsets[r] = cat_pos;
      }
      bufs.decision_type[r] = 0;
      bufs.missing_direction[r] = 0;
      bufs.missing_type[r] = 0;
      const double val = leaf_value_[leaf];
      const double wgt = leaf_weight_[leaf];
      bufs.value[r] = val;
      if (bufs.vector_leaf_values != nullptr) {
        double* vdst = bufs.vector_leaf_values + r * static_cast<int64_t>(vec_dim);
        if (leaf_value_dim_ > 1) {
          std::memcpy(vdst, leaf_values_vec_.data() + static_cast<size_t>(leaf) * static_cast<size_t>(leaf_value_dim_),
                      static_cast<size_t>(leaf_value_dim_) * sizeof(double));
        } else {
          vdst[0] = val;
          for (int32_t t = 1; t < vec_dim; ++t) {
            vdst[t] = kNaN;
          }
        }
      }
      bufs.weight[r] = wgt;
      bufs.count[r] = static_cast<int64_t>(leaf_count_[leaf]);
      if (all_values_int && !IsJsonIntegerDouble(val)) {
        all_values_int = false;
      }
      if (all_weights_int && !IsJsonIntegerDouble(wgt)) {
        all_weights_int = false;
      }
    }
    ++r;
  }

  return has_flags |
         (all_weights_int ? kTreeDataFrameFlagAllWeightsInt : 0u) |
         (all_values_int ? kTreeDataFrameFlagAllValuesInt : 0u);
}

void Tree::CollectSplitThresholds(int feature_idx, std::vector<double>* out) const {
  CHECK_NOTNULL(out);
  if (num_leaves_ <= 1) {
    return;
  }
  const int num_splits = num_leaves_ - 1;
  const int* split_features = split_feature_.data();
  const int8_t* decision_types = decision_type_.data();
  const double* thresholds = threshold_.data();
  for (int s = 0; s < num_splits; ++s) {
    if (split_features[s] == feature_idx) {
      if (GetDecisionType(decision_types[s], kCategoricalMask)) {
        Log::Fatal("Cannot compute split value histogram for the categorical feature");
      }
      out->push_back(Common::AvoidInf(thresholds[s]));
    }
  }
}

namespace {

// a double as a C++ expression for the if-else export: std::stringstream
// prints infinity and NaN as "inf" and "nan", which do not compile
std::string DoubleToCppLiteral(double value) {
  if (std::isnan(value)) {
    return "std::numeric_limits<double>::quiet_NaN()";
  }
  if (std::isinf(value)) {
    return value > 0 ? "std::numeric_limits<double>::infinity()"
                     : "-std::numeric_limits<double>::infinity()";
  }
  std::stringstream str_buf;
  Common::C_stringstream(str_buf);
  str_buf << std::setprecision(std::numeric_limits<double>::digits10 + 2) << value;
  return str_buf.str();
}

}  // namespace

std::string Tree::NumericalDecisionIfElse(int node) const {
  std::stringstream str_buf;
  Common::C_stringstream(str_buf);
  str_buf << std::setprecision(std::numeric_limits<double>::digits10 + 2);
  uint8_t missing_type = GetMissingType(decision_type_[node]);
  bool default_left = GetDecisionType(decision_type_[node], kDefaultLeftMask);
  if (missing_type != MissingType::NaN) {
    str_buf << "if (std::isnan(fval)) fval = 0.0;";
  }
  // like NumericalDecision: a missing value takes the default direction, any
  // other value is compared with the threshold
  if (missing_type == MissingType::Zero) {
    if (default_left) {
      str_buf << "if (Tree::IsZero(fval) || fval <= " << DoubleToCppLiteral(threshold_[node]) << ") {";
    } else {
      str_buf << "if (!Tree::IsZero(fval) && fval <= " << DoubleToCppLiteral(threshold_[node]) << ") {";
    }
  } else if (missing_type == MissingType::NaN) {
    if (default_left) {
      str_buf << "if (std::isnan(fval) || fval <= " << DoubleToCppLiteral(threshold_[node]) << ") {";
    } else {
      str_buf << "if (!std::isnan(fval) && fval <= " << DoubleToCppLiteral(threshold_[node]) << ") {";
    }
  } else {
    str_buf << "if (fval <= " << DoubleToCppLiteral(threshold_[node]) << ") {";
  }
  return str_buf.str();
}

std::string Tree::CategoricalDecisionIfElse(int node) const {
  std::stringstream str_buf;
  Common::C_stringstream(str_buf);
  int cat_idx = static_cast<int>(threshold_[node]);
  str_buf << "if (!(fval >= std::numeric_limits<int>::min() && "
             "fval <= std::numeric_limits<int>::max())) { int_fval = -1; } "
             "else { int_fval = static_cast<int>(fval); }";
  str_buf << "if (int_fval >= 0 && int_fval < 32 * (";
  str_buf << cat_boundaries_[cat_idx + 1] - cat_boundaries_[cat_idx];
  str_buf << ") && (((cat_threshold[" << cat_boundaries_[cat_idx];
  str_buf << " + int_fval / 32] >> (int_fval & 31)) & 1))) {";
  return str_buf.str();
}

std::string Tree::ToIfElse(int index, bool predict_leaf_index) const {
  if (leaf_value_dim_ > 1) {
    Log::Fatal(
        "if-else model export does not support vector leaves (leaf_value_dim=%d). "
        "Use native Falcata prediction instead.",
        leaf_value_dim_);
  }
  if (num_oblique_ > 0) {
    Log::Fatal("if-else model export does not support sparse oblique trees (split_axis=sparse_oblique). "
               "Use native Falcata prediction instead.");
  }
  std::stringstream str_buf;
  Common::C_stringstream(str_buf);
  str_buf << std::setprecision(std::numeric_limits<double>::digits10 + 2);
  str_buf << "double PredictTree" << index;
  if (predict_leaf_index) {
    str_buf << "Leaf";
  }
  str_buf << "(const double* arr) { ";
  if (num_leaves_ <= 1) {
    str_buf << "return " << DoubleToCppLiteral(leaf_value_[0]) << ";";
  } else {
    str_buf << "const std::vector<uint32_t> cat_threshold = {";
    for (size_t i = 0; i < cat_threshold_.size(); ++i) {
      if (i != 0) {
        str_buf << ",";
      }
      str_buf << cat_threshold_[i];
    }
    str_buf << "};";
    // use this for the missing value conversion
    str_buf << "double fval = 0.0f; ";
    if (num_cat_ > 0) {
      str_buf << "int int_fval = 0; ";
    }
    str_buf << NodeToIfElse(0, predict_leaf_index);
  }
  str_buf << " }" << '\n';

  // Predict func by Map to ifelse
  str_buf << "double PredictTree" << index;
  if (predict_leaf_index) {
    str_buf << "LeafByMap";
  } else {
    str_buf << "ByMap";
  }
  str_buf << "(const std::unordered_map<int, double>& arr) { ";
  if (num_leaves_ <= 1) {
    str_buf << "return " << DoubleToCppLiteral(leaf_value_[0]) << ";";
  } else {
    str_buf << "const std::vector<uint32_t> cat_threshold = {";
    for (size_t i = 0; i < cat_threshold_.size(); ++i) {
      if (i != 0) {
        str_buf << ",";
      }
      str_buf << cat_threshold_[i];
    }
    str_buf << "};";
    // use this for the missing value conversion
    str_buf << "double fval = 0.0f; ";
    if (num_cat_ > 0) {
      str_buf << "int int_fval = 0; ";
    }
    str_buf << NodeToIfElseByMap(0, predict_leaf_index);
  }
  str_buf << " }" << '\n';

  return str_buf.str();
}

std::string Tree::NodeToIfElse(int root, bool predict_leaf_index) const {
  if (num_oblique_ > 0) {
    Log::Fatal("if-else model export does not support sparse oblique trees (split_axis=sparse_oblique). "
               "Use native Falcata prediction instead.");
  }
  // iterative for the same reason as NodeToJSON: recursion overflowed the stack on deep trees
  std::stringstream str_buf;
  Common::C_stringstream(str_buf);
  str_buf << std::setprecision(std::numeric_limits<double>::digits10 + 2);
  std::vector<std::pair<int, int>> stack(1, {root, 0});
  while (!stack.empty()) {
    const int index = stack.back().first;
    if (index < 0) {
      // leaf
      str_buf << "return ";
      if (predict_leaf_index) {
        str_buf << ~index;
      } else {
        str_buf << DoubleToCppLiteral(leaf_value_[~index]);
      }
      str_buf << ";";
      stack.pop_back();
    } else if (stack.back().second == 0) {
      // non-leaf: the test, then the left subtree
      str_buf << "fval = arr[" << split_feature_[index] << "];";
      if (GetDecisionType(decision_type_[index], kCategoricalMask) == 0) {
        str_buf << NumericalDecisionIfElse(index);
      } else {
        str_buf << CategoricalDecisionIfElse(index);
      }
      stack.back().second = 1;
      stack.emplace_back(left_child_[index], 0);
    } else if (stack.back().second == 1) {
      // right subtree
      str_buf << " } else { ";
      stack.back().second = 2;
      stack.emplace_back(right_child_[index], 0);
    } else {
      str_buf << " }";
      stack.pop_back();
    }
  }
  return str_buf.str();
}

std::string Tree::NodeToIfElseByMap(int root, bool predict_leaf_index) const {
  if (num_oblique_ > 0) {
    Log::Fatal("if-else model export does not support sparse oblique trees (split_axis=sparse_oblique). "
               "Use native Falcata prediction instead.");
  }
  // iterative for the same reason as NodeToJSON: recursion overflowed the stack on deep trees
  std::stringstream str_buf;
  Common::C_stringstream(str_buf);
  str_buf << std::setprecision(std::numeric_limits<double>::digits10 + 2);
  std::vector<std::pair<int, int>> stack(1, {root, 0});
  while (!stack.empty()) {
    const int index = stack.back().first;
    if (index < 0) {
      // leaf
      str_buf << "return ";
      if (predict_leaf_index) {
        str_buf << ~index;
      } else {
        str_buf << DoubleToCppLiteral(leaf_value_[~index]);
      }
      str_buf << ";";
      stack.pop_back();
    } else if (stack.back().second == 0) {
      // non-leaf: the test, then the left subtree
      str_buf << "fval = arr.count(" << split_feature_[index] << ") > 0 ? arr.at(" << split_feature_[index] << ") : 0.0f;";
      if (GetDecisionType(decision_type_[index], kCategoricalMask) == 0) {
        str_buf << NumericalDecisionIfElse(index);
      } else {
        str_buf << CategoricalDecisionIfElse(index);
      }
      stack.back().second = 1;
      stack.emplace_back(left_child_[index], 0);
    } else if (stack.back().second == 1) {
      // right subtree
      str_buf << " } else { ";
      stack.back().second = 2;
      stack.emplace_back(right_child_[index], 0);
    } else {
      str_buf << " }";
      stack.pop_back();
    }
  }
  return str_buf.str();
}

Tree::Tree(const char* str, size_t* used_len) {
  auto p = str;
  std::unordered_map<std::string, std::string> key_vals;
  const int max_num_line = 23;
  int read_line = 0;
  while (read_line < max_num_line) {
    if (*p == '\r' || *p == '\n' || *p == '\0') break;
    auto start = p;
    // the scans stop at NUL so a tree block without the expected '=' or
    // end-of-line stays inside the caller's NUL-terminated buffer
    while (*p != '=' && *p != '\r' && *p != '\n' && *p != '\0') ++p;
    if (*p != '=') {
      Log::Fatal("Tree model string format error: expected key=value lines");
    }
    std::string key(start, p - start);
    ++p;
    start = p;
    while (*p != '\r' && *p != '\n' && *p != '\0') ++p;
    key_vals[key] = std::string(start, p - start);
    ++read_line;
    if (*p == '\r') ++p;
    if (*p == '\n') ++p;
  }
  *used_len = p - str;

  // Text carries no depth, so a text-loaded tree has none: -1 is the "unknown"
  // value every other constructor starts from. It is set HERE rather than at
  // the end of the constructor because the constant-tree path below returns
  // early -- a 1-leaf tree would otherwise leave the member with whatever the
  // allocation held, which the FALB writer then serializes as this tree's
  // max_depth (and the TreeSHAP path length reads back).
  max_depth_ = -1;

  if (key_vals.count("num_leaves") <= 0) {
    Log::Fatal("Tree model should contain num_leaves field");
  }

  Common::Atoi(key_vals["num_leaves"].c_str(), &num_leaves_);
  if (num_leaves_ <= 0) {
    Log::Fatal("Tree model has invalid num_leaves=%d", num_leaves_);
  }

  if (key_vals.count("num_cat") <= 0) {
    Log::Fatal("Tree model should contain num_cat field");
  }

  Common::Atoi(key_vals["num_cat"].c_str(), &num_cat_);
  if (num_cat_ < 0 || num_cat_ > std::max(num_leaves_ - 1, 0)) {
    Log::Fatal("Tree model has invalid num_cat=%d for num_leaves=%d", num_cat_, num_leaves_);
  }

  leaf_value_dim_ = 1;
  if (key_vals.count("leaf_value_dim")) {
    Common::Atoi(key_vals["leaf_value_dim"].c_str(), &leaf_value_dim_);
  }
  if (leaf_value_dim_ <= 0 || num_leaves_ > std::numeric_limits<int>::max() / leaf_value_dim_) {
    Log::Fatal(
        "Tree model has invalid leaf_value_dim=%d for num_leaves=%d",
        leaf_value_dim_, num_leaves_);
  }

  if (key_vals.count("leaf_value")) {
    if (leaf_value_dim_ == 1) {
      leaf_value_ = CommonC::StringToArray<double>(key_vals["leaf_value"], num_leaves_);
    } else {
      const int num_leaf_values = num_leaves_ * leaf_value_dim_;
      leaf_values_vec_ =
          CommonC::StringToArray<double>(key_vals["leaf_value"], num_leaf_values);
      leaf_value_.resize(num_leaves_);
      for (int leaf = 0; leaf < num_leaves_; ++leaf) {
        leaf_value_[leaf] = leaf_values_vec_[static_cast<size_t>(leaf) * leaf_value_dim_];
      }
    }
  } else {
    Log::Fatal("Tree model string format error, should contain leaf_value field");
  }

  if (key_vals.count("shrinkage")) {
    CommonC::Atof(key_vals["shrinkage"].c_str(), &shrinkage_);
  } else {
    shrinkage_ = 1.0f;
  }

  if (key_vals.count("is_linear")) {
    int is_linear_int;
    Common::Atoi(key_vals["is_linear"].c_str(), &is_linear_int);
    is_linear_ = static_cast<bool>(is_linear_int);
  } else {
    is_linear_ = false;
  }
  if (leaf_value_dim_ > 1 && is_linear_) {
    Log::Fatal("Vector leaves do not support linear tree models");
  }

  // LightGBM 3.x writes a constant (1-leaf) tree with EMPTY leaf_count= and
  // leaf_weight= lines; read an empty value as "absent" like leaf_weight below
  if (key_vals.count("leaf_count") && !(num_leaves_ <= 1 && key_vals["leaf_count"].empty())) {
    leaf_count_ = CommonC::StringToArrayFast<int>(key_vals["leaf_count"], num_leaves_);
  } else {
    leaf_count_.resize(num_leaves_);
  }

  #ifdef USE_CUDA
  is_cuda_tree_ = false;
  #endif  // USE_CUDA

  if ((num_leaves_ <= 1) && !is_linear_) {
    // A constant tree has no internal nodes, so every num_leaves_-1 array is
    // legitimately empty -- but the per-LEAF arrays are num_leaves_ wide, and
    // consumers index them by leaf (ToString, the FALB writer, anything
    // reading leaf_weight). leaf_weight_ is the one this early return would
    // otherwise leave empty, making a 1-leaf tree the only Tree whose leaf
    // arrays disagree with its own leaf count.
    //
    // The field is parsed rather than merely sized because a model may carry a
    // value. An EMPTY value stays on the resize path: StringToArray requires
    // exactly as many tokens as it is asked for, and a model written before
    // this tree carried a leaf_weight has none.
    if (key_vals.count("leaf_weight") && !key_vals["leaf_weight"].empty()) {
      leaf_weight_ = CommonC::StringToArray<double>(key_vals["leaf_weight"], num_leaves_);
    } else {
      leaf_weight_.resize(num_leaves_, 0.0);
    }
    if (key_vals.count("leaf_var")) {
      const auto tokens = Common::Split(key_vals["leaf_var"].c_str(), ' ');
      if (static_cast<int>(tokens.size()) != num_leaves_) {
        Log::Fatal("Tree model string format error: leaf_var expected %d entries, got %zu",
                   num_leaves_, tokens.size());
      }
      leaf_var_.resize(static_cast<size_t>(num_leaves_));
      for (int l = 0; l < num_leaves_; ++l) {
        char* end = nullptr;
        const double val = std::strtod(tokens[static_cast<size_t>(l)].c_str(), &end);
        if (end == tokens[static_cast<size_t>(l)].c_str() || *end != '\0' || !std::isfinite(val) || val < 0.0) {
          Log::Fatal("Tree model string format error: invalid leaf_var[%d]=%s",
                     l, tokens[static_cast<size_t>(l)].c_str());
        }
        leaf_var_[static_cast<size_t>(l)] = val;
      }
    }
    return;
  }

  if (key_vals.count("left_child")) {
    left_child_ = CommonC::StringToArrayFast<int>(key_vals["left_child"], num_leaves_ - 1);
  } else {
    Log::Fatal("Tree model string format error, should contain left_child field");
  }

  if (key_vals.count("right_child")) {
    right_child_ = CommonC::StringToArrayFast<int>(key_vals["right_child"], num_leaves_ - 1);
  } else {
    Log::Fatal("Tree model string format error, should contain right_child field");
  }

  // oblique_split_feature: the name in trees with oblique nodes; files written before 1.5 use split_feature there too
  if (key_vals.count("oblique_split_feature")) {
    split_feature_ = CommonC::StringToArrayFast<int>(key_vals["oblique_split_feature"], num_leaves_ - 1);
  } else if (key_vals.count("split_feature")) {
    split_feature_ = CommonC::StringToArrayFast<int>(key_vals["split_feature"], num_leaves_ - 1);
  } else {
    Log::Fatal("Tree model string format error, should contain split_feature field");
  }

  if (key_vals.count("threshold")) {
    threshold_ = CommonC::StringToArray<double>(key_vals["threshold"], num_leaves_ - 1);
  } else {
    Log::Fatal("Tree model string format error, should contain threshold field");
  }

  if (key_vals.count("split_gain")) {
    split_gain_ = CommonC::StringToArrayFast<float>(key_vals["split_gain"], num_leaves_ - 1);
  } else {
    split_gain_.resize(num_leaves_ - 1);
  }

  if (key_vals.count("internal_count")) {
    internal_count_ = CommonC::StringToArrayFast<int>(key_vals["internal_count"], num_leaves_ - 1);
  } else {
    internal_count_.resize(num_leaves_ - 1);
  }

  if (key_vals.count("internal_value")) {
    internal_value_ = CommonC::StringToArrayFast<double>(key_vals["internal_value"], num_leaves_ - 1);
  } else {
    internal_value_.resize(num_leaves_ - 1);
  }

  if (key_vals.count("internal_weight")) {
    internal_weight_ = CommonC::StringToArrayFast<double>(key_vals["internal_weight"], num_leaves_ - 1);
  } else {
    internal_weight_.resize(num_leaves_ - 1);
  }

  if (key_vals.count("leaf_weight")) {
    leaf_weight_ = CommonC::StringToArray<double>(key_vals["leaf_weight"], num_leaves_);
  } else {
    leaf_weight_.resize(num_leaves_);
  }

  if (key_vals.count("leaf_var")) {
    const auto tokens = Common::Split(key_vals["leaf_var"].c_str(), ' ');
    if (static_cast<int>(tokens.size()) != num_leaves_) {
      Log::Fatal("Tree model string format error: leaf_var expected %d entries, got %zu",
                 num_leaves_, tokens.size());
    }
    leaf_var_.resize(static_cast<size_t>(num_leaves_));
    for (int l = 0; l < num_leaves_; ++l) {
      char* end = nullptr;
      const double val = std::strtod(tokens[static_cast<size_t>(l)].c_str(), &end);
      if (end == tokens[static_cast<size_t>(l)].c_str() || *end != '\0' || !std::isfinite(val) || val < 0.0) {
        Log::Fatal("Tree model string format error: invalid leaf_var[%d]=%s",
                   l, tokens[static_cast<size_t>(l)].c_str());
      }
      leaf_var_[static_cast<size_t>(l)] = val;
    }
  }

  if (key_vals.count("decision_type")) {
    decision_type_ = CommonC::StringToArrayFast<int8_t>(key_vals["decision_type"], num_leaves_ - 1);
  } else {
    decision_type_ = std::vector<int8_t>(num_leaves_ - 1, 0);
  }

  if (is_linear_) {
    if (key_vals.count("leaf_const")) {
      leaf_const_ = Common::StringToArray<double>(key_vals["leaf_const"], num_leaves_);
    } else {
      leaf_const_.resize(num_leaves_);
    }
    std::vector<int> num_feat;
    if (key_vals.count("num_features")) {
      num_feat = Common::StringToArrayFast<int>(key_vals["num_features"], num_leaves_);
    }
    leaf_coeff_.resize(num_leaves_);
    leaf_features_.resize(num_leaves_);
    leaf_features_inner_.resize(num_leaves_);
    if (num_feat.size() > 0) {
      int total_num_feat = 0;
      for (size_t i = 0; i < num_feat.size(); ++i) {
        if (num_feat[i] < 0 || num_feat[i] > std::numeric_limits<int>::max() - total_num_feat) {
          Log::Fatal("Tree model has invalid num_features=%d for leaf %zu", num_feat[i], i);
        }
        total_num_feat += num_feat[i];
      }
      std::vector<int> all_leaf_features;
      if (key_vals.count("leaf_features")) {
        all_leaf_features = Common::StringToArrayFast<int>(key_vals["leaf_features"], total_num_feat);
      }
      std::vector<double> all_leaf_coeff;
      if (key_vals.count("leaf_coeff")) {
        all_leaf_coeff = Common::StringToArray<double>(key_vals["leaf_coeff"], total_num_feat);
      }
      int sum_num_feat = 0;
      for (int i = 0; i < num_leaves_; ++i) {
        if (num_feat[i] > 0) {
          if (key_vals.count("leaf_features"))  {
            leaf_features_[i].assign(all_leaf_features.begin() + sum_num_feat, all_leaf_features.begin() + sum_num_feat + num_feat[i]);
          }
          if (key_vals.count("leaf_coeff")) {
            leaf_coeff_[i].assign(all_leaf_coeff.begin() + sum_num_feat, all_leaf_coeff.begin() + sum_num_feat + num_feat[i]);
          }
        }
        sum_num_feat += num_feat[i];
      }
    }
  }

  if (num_cat_ > 0) {
    if (key_vals.count("cat_boundaries")) {
      cat_boundaries_ = CommonC::StringToArrayFast<int>(key_vals["cat_boundaries"], num_cat_ + 1);
      // cat_threshold is sized by the last boundary, so check them first
      if (cat_boundaries_.empty() || cat_boundaries_.front() != 0) {
        Log::Fatal("Tree model has invalid cat_boundaries: must start at 0");
      }
      for (size_t i = 1; i < cat_boundaries_.size(); ++i) {
        if (cat_boundaries_[i] < cat_boundaries_[i - 1]) {
          Log::Fatal("Tree model has invalid cat_boundaries: must be non-decreasing");
        }
      }
    } else {
      Log::Fatal("Tree model should contain cat_boundaries field.");
    }

    if (key_vals.count("cat_threshold")) {
      cat_threshold_ = CommonC::StringToArrayFast<uint32_t>(key_vals["cat_threshold"], cat_boundaries_.back());
    } else {
      Log::Fatal("Tree model should contain cat_threshold field");
    }
  }

  num_oblique_ = 0;
  if (key_vals.count("num_oblique")) {
    Common::Atoi(key_vals["num_oblique"].c_str(), &num_oblique_);
  }
  if (num_oblique_ < 0) {
    Log::Fatal("Tree model has invalid num_oblique=%d", num_oblique_);
  }
  if (num_oblique_ > 0) {
    if (!key_vals.count("oblique_boundaries") || !key_vals.count("oblique_features") ||
        !key_vals.count("oblique_weights") || !key_vals.count("oblique_imputes")) {
      Log::Fatal("Tree model with num_oblique=%d is missing oblique split arrays.", num_oblique_);
    }
    oblique_boundaries_ = CommonC::StringToArrayFast<int>(key_vals["oblique_boundaries"], num_oblique_ + 1);
    if (oblique_boundaries_.empty() || oblique_boundaries_.front() != 0) {
      Log::Fatal("Tree model has invalid oblique_boundaries: must start at 0");
    }
    for (size_t i = 1; i < oblique_boundaries_.size(); ++i) {
      if (oblique_boundaries_[i] < oblique_boundaries_[i - 1]) {
        Log::Fatal("Tree model has invalid oblique_boundaries: must be non-decreasing");
      }
    }
    const int n_terms = oblique_boundaries_.back();
    oblique_features_ = CommonC::StringToArrayFast<int>(key_vals["oblique_features"], n_terms);
    oblique_weights_ = CommonC::StringToArrayFast<double>(key_vals["oblique_weights"], n_terms);
    oblique_imputes_ = CommonC::StringToArrayFast<double>(key_vals["oblique_imputes"], n_terms);
    RebuildObliqueNodeMap();
  }
}

namespace {

template <typename T>
std::vector<T> CopyPrefixPadded(const std::vector<T>& src, size_t count) {
  std::vector<T> dst;
  if (count == 0) {
    return dst;
  }
  const size_t n_copy = std::min(src.size(), count);
  dst.reserve(count);
  if (n_copy > 0) {
    dst.assign(src.data(), src.data() + n_copy);
  }
  if (n_copy < count) {
    dst.resize(count);
  }
  return dst;
}

}  // namespace

std::unique_ptr<Tree> Tree::Clone() const {
  std::unique_ptr<Tree> ret(new Tree());
  ret->max_leaves_ = 0;
  ret->num_leaves_ = num_leaves_;
  ret->num_cat_ = num_cat_;
  ret->leaf_value_dim_ = leaf_value_dim_;
  ret->shrinkage_ = shrinkage_;
  ret->is_linear_ = is_linear_;
  ret->max_depth_ = -1;
  ret->shap_cache_valid_ = false;
  ret->has_zero_cover_ = true;
  ret->expected_value_ = 0.0;
  ret->track_branch_features_ = false;
  #ifdef USE_CUDA
  ret->is_cuda_tree_ = false;
  #endif  // USE_CUDA

  const size_t n_leaves = num_leaves_ > 0 ? static_cast<size_t>(num_leaves_) : 0;
  const size_t n_internal = num_leaves_ > 1 ? static_cast<size_t>(num_leaves_ - 1) : 0;

  if (leaf_value_dim_ == 1) {
    ret->leaf_value_ = CopyPrefixPadded(leaf_value_, n_leaves);
  } else {
    ret->leaf_values_vec_ = CopyPrefixPadded(
        leaf_values_vec_, n_leaves * static_cast<size_t>(leaf_value_dim_));
    ret->leaf_value_.resize(n_leaves);
    for (size_t leaf = 0; leaf < n_leaves; ++leaf) {
      ret->leaf_value_[leaf] =
          ret->leaf_values_vec_[leaf * static_cast<size_t>(leaf_value_dim_)];
    }
  }
  ret->leaf_weight_ = CopyPrefixPadded(leaf_weight_, n_leaves);
  if (has_leaf_var()) {
    ret->leaf_var_ = CopyPrefixPadded(leaf_var_, n_leaves);
  }
  ret->leaf_count_ = CopyPrefixPadded(leaf_count_, n_leaves);

  if (n_internal > 0) {
    ret->left_child_ = CopyPrefixPadded(left_child_, n_internal);
    ret->right_child_ = CopyPrefixPadded(right_child_, n_internal);
    ret->split_feature_ = CopyPrefixPadded(split_feature_, n_internal);
    ret->threshold_ = CopyPrefixPadded(threshold_, n_internal);
    ret->decision_type_ = CopyPrefixPadded(decision_type_, n_internal);
    ret->split_gain_ = CopyPrefixPadded(split_gain_, n_internal);
    ret->internal_value_ = CopyPrefixPadded(internal_value_, n_internal);
    ret->internal_weight_ = CopyPrefixPadded(internal_weight_, n_internal);
    ret->internal_count_ = CopyPrefixPadded(internal_count_, n_internal);
  }

  if (is_linear_) {
    ret->leaf_const_ = CopyPrefixPadded(leaf_const_, n_leaves);
    ret->leaf_coeff_ = CopyPrefixPadded(leaf_coeff_, n_leaves);
    ret->leaf_features_ = CopyPrefixPadded(leaf_features_, n_leaves);
    // Match Tree(const char*, size_t*): reserve empty inner feature slots so
    // HasLinearMetadata() stays true on cloned linear trees.
    ret->leaf_features_inner_.resize(n_leaves);
  }

  if (num_cat_ > 0) {
    const size_t n_bounds = static_cast<size_t>(num_cat_) + 1;
    ret->cat_boundaries_ = CopyPrefixPadded(cat_boundaries_, n_bounds);
    const size_t n_thresh =
        (!ret->cat_boundaries_.empty() && ret->cat_boundaries_.back() > 0)
            ? static_cast<size_t>(ret->cat_boundaries_.back())
            : 0;
    ret->cat_threshold_ = CopyPrefixPadded(cat_threshold_, n_thresh);
  }
  ret->num_oblique_ = num_oblique_;
  if (num_oblique_ > 0) {
    const size_t n_bounds = static_cast<size_t>(num_oblique_) + 1;
    ret->oblique_boundaries_ = CopyPrefixPadded(oblique_boundaries_, n_bounds);
    const size_t n_terms =
        (!ret->oblique_boundaries_.empty() && ret->oblique_boundaries_.back() > 0)
            ? static_cast<size_t>(ret->oblique_boundaries_.back())
            : 0;
    ret->oblique_features_ = CopyPrefixPadded(oblique_features_, n_terms);
    ret->oblique_weights_ = CopyPrefixPadded(oblique_weights_, n_terms);
    ret->oblique_imputes_ = CopyPrefixPadded(oblique_imputes_, n_terms);
    ret->RebuildObliqueNodeMap();
  }

  return ret;
}

namespace {

// Exact IEEE-754 lookup table for (k / static_cast<double>(d + 1)), matching the
// denominator fractions evaluated inside Tree::UnwoundPathSum bit-for-bit.
constexpr int kMaxShapFracDepth = 64;
struct TreeShapFracTable {
  double val[kMaxShapFracDepth + 1][kMaxShapFracDepth + 1];
  constexpr TreeShapFracTable() : val{} {
    for (int d = 1; d <= kMaxShapFracDepth; ++d) {
      const double denom = static_cast<double>(d + 1);
      for (int k = 1; k <= d; ++k) {
        val[d][k] = static_cast<double>(k) / denom;
      }
    }
  }
};
constexpr TreeShapFracTable kShapFracTable{};

}  // namespace

void Tree::ExtendPathFast(PathElement* unique_path, int unique_depth,
                          double zero_fraction, double one_fraction, int feature_index,
                          bool no_zero_cover) {
  unique_path[unique_depth].feature_index = feature_index;
  unique_path[unique_depth].zero_fraction = zero_fraction;
  unique_path[unique_depth].one_fraction = one_fraction;
  unique_path[unique_depth].pweight = (unique_depth == 0 ? 1.0 : 0.0);
  const double d_plus_1 = static_cast<double>(unique_depth + 1);
  if (no_zero_cover && one_fraction == 0.0) {
    // On cold branches (one_fraction == 0) of positive-cover trees, all pweights are finite
    // (never NaN/Inf/-0.0), so adding 0.0 * pweight * (i + 1) / (d + 1) is bit-identical to no-op.
    for (int i = unique_depth - 1; i >= 0; --i) {
      unique_path[i].pweight = zero_fraction * unique_path[i].pweight * (unique_depth - i) / d_plus_1;
    }
  } else {
    for (int i = unique_depth - 1; i >= 0; --i) {
      unique_path[i + 1].pweight += one_fraction * unique_path[i].pweight * (i + 1) / d_plus_1;
      unique_path[i].pweight = zero_fraction * unique_path[i].pweight * (unique_depth - i) / d_plus_1;
    }
  }
}

void Tree::ExtendPath(PathElement *unique_path, int unique_depth,
                      double zero_fraction, double one_fraction, int feature_index) {
  ExtendPathFast(unique_path, unique_depth, zero_fraction, one_fraction, feature_index, false);
}

void Tree::UnwindPath(PathElement *unique_path, int unique_depth, int path_index) {
  const double one_fraction = unique_path[path_index].one_fraction;
  const double zero_fraction = unique_path[path_index].zero_fraction;
  const double d_plus_1 = static_cast<double>(unique_depth + 1);
  double next_one_portion = unique_path[unique_depth].pweight;

  if (one_fraction != 0) {
    for (int i = unique_depth - 1; i >= 0; --i) {
      const double tmp = unique_path[i].pweight;
      unique_path[i].pweight = next_one_portion * d_plus_1
        / static_cast<double>((i + 1) * one_fraction);
      next_one_portion = tmp - unique_path[i].pweight * zero_fraction * (unique_depth - i)
        / d_plus_1;
    }
  } else {
    // zero_fraction is 0 for a zero-cover child; the resulting NaN matches the
    // reference TreeSHAP (LightGBM), so it is not guarded here or in UnwoundPathSum
    for (int i = unique_depth - 1; i >= 0; --i) {
      unique_path[i].pweight = (unique_path[i].pweight * d_plus_1)
        / static_cast<double>(zero_fraction * (unique_depth - i));
    }
  }

  for (int i = path_index; i < unique_depth; ++i) {
    unique_path[i].feature_index = unique_path[i + 1].feature_index;
    unique_path[i].zero_fraction = unique_path[i + 1].zero_fraction;
    unique_path[i].one_fraction = unique_path[i + 1].one_fraction;
  }
}

double Tree::UnwoundPathSum(const PathElement *unique_path, int unique_depth, int path_index) {
  const double one_fraction = unique_path[path_index].one_fraction;
  const double zero_fraction = unique_path[path_index].zero_fraction;
  const double d_plus_1 = static_cast<double>(unique_depth + 1);
  double next_one_portion = unique_path[unique_depth].pweight;
  double total = 0.0;
  if (one_fraction != 0) {
    if (unique_depth <= kMaxShapFracDepth) {
      const double* fracs = kShapFracTable.val[unique_depth];
      for (int i = unique_depth - 1; i >= 0; --i) {
        const double tmp = next_one_portion * d_plus_1
          / static_cast<double>((i + 1) * one_fraction);
        total += tmp;
        next_one_portion = unique_path[i].pweight - tmp * zero_fraction * fracs[unique_depth - i];
      }
    } else {
      for (int i = unique_depth - 1; i >= 0; --i) {
        const double tmp = next_one_portion * d_plus_1
          / static_cast<double>((i + 1) * one_fraction);
        total += tmp;
        next_one_portion = unique_path[i].pweight - tmp * zero_fraction * ((unique_depth - i) / d_plus_1);
      }
    }
  } else {
    if (unique_depth <= kMaxShapFracDepth) {
      const double* fracs = kShapFracTable.val[unique_depth];
      for (int i = unique_depth - 1; i >= 0; --i) {
        total += (unique_path[i].pweight / zero_fraction) / fracs[unique_depth - i];
      }
    } else {
      for (int i = unique_depth - 1; i >= 0; --i) {
        total += (unique_path[i].pweight / zero_fraction) / ((unique_depth - i) / d_plus_1);
      }
    }
  }
  return total;
}

template <bool HasCat>
void Tree::TreeSHAPImpl(const double *feature_values, double *phi,
                        int node, int unique_depth,
                        PathElement *parent_unique_path, double parent_zero_fraction,
                        double parent_one_fraction, int parent_feature_index) const {
  // extend the unique path
  PathElement* unique_path = parent_unique_path + unique_depth;
  if (unique_depth > 0) {
    std::copy(parent_unique_path, parent_unique_path + unique_depth, unique_path);
  }
  ExtendPathFast(unique_path, unique_depth, parent_zero_fraction,
                 parent_one_fraction, parent_feature_index, !has_zero_cover_);

  // leaf node
  if (node < 0) {
    const double leaf_val = leaf_value_[~node];
    for (int i = 1; i <= unique_depth; ++i) {
      const double w = UnwoundPathSum(unique_path, unique_depth, i);
      const PathElement &el = unique_path[i];
      phi[el.feature_index] += w * (el.one_fraction - el.zero_fraction) * leaf_val;
    }

  // internal node
  } else {
    const int split_feat = split_feature_[node];
    const int left = left_child_[node];
    const int right = right_child_[node];
    const int hot_index = HasCat ? Decision(feature_values[split_feat], node)
                                 : NumericalDecision(feature_values[split_feat], node);
    const bool hot_is_left = (hot_index == left);
    const int cold_index = hot_is_left ? right : left;
    double hot_zero_fraction;
    double cold_zero_fraction;
    if (shap_cache_valid_) {
      hot_zero_fraction = hot_is_left ? left_zero_fraction_[node] : right_zero_fraction_[node];
      cold_zero_fraction = hot_is_left ? right_zero_fraction_[node] : left_zero_fraction_[node];
    } else {
      const double w = data_count(node);
      hot_zero_fraction = w > 0.0 ? (data_count(hot_index) / w) : 0.0;
      cold_zero_fraction = w > 0.0 ? (data_count(cold_index) / w) : 0.0;
    }
    double incoming_zero_fraction = 1;
    double incoming_one_fraction = 1;

    // see if we have already split on this feature,
    // if so we undo that split so we can redo it for this node
    int path_index = 0;
    for (; path_index <= unique_depth; ++path_index) {
      if (unique_path[path_index].feature_index == split_feat) break;
    }
    if (path_index != unique_depth + 1) {
      incoming_zero_fraction = unique_path[path_index].zero_fraction;
      incoming_one_fraction = unique_path[path_index].one_fraction;
      UnwindPath(unique_path, unique_depth, path_index);
      unique_depth -= 1;
    }

    const double hot_zf = hot_zero_fraction * incoming_zero_fraction;
    if (hot_zf > 0.0 || incoming_one_fraction > 0.0) {
      TreeSHAPImpl<HasCat>(feature_values, phi, hot_index, unique_depth + 1, unique_path,
                           hot_zf, incoming_one_fraction, split_feat);
    }

    const double cold_zf = cold_zero_fraction * incoming_zero_fraction;
    if (cold_zf > 0.0) {
      TreeSHAPImpl<HasCat>(feature_values, phi, cold_index, unique_depth + 1, unique_path,
                           cold_zf, 0, split_feat);
    }
  }
}

// recursive computation of SHAP values for a decision tree
void Tree::TreeSHAP(const double *feature_values, double *phi,
                    int node, int unique_depth,
                    PathElement *parent_unique_path, double parent_zero_fraction,
                    double parent_one_fraction, int parent_feature_index) const {
  if (num_cat_ > 0) {
    TreeSHAPImpl<true>(feature_values, phi, node, unique_depth, parent_unique_path,
                       parent_zero_fraction, parent_one_fraction, parent_feature_index);
  } else {
    TreeSHAPImpl<false>(feature_values, phi, node, unique_depth, parent_unique_path,
                        parent_zero_fraction, parent_one_fraction, parent_feature_index);
  }
}

template <bool HasCat>
void Tree::TreeSHAPByMapImpl(const std::unordered_map<int, double>& feature_values,
                             std::unordered_map<int, double>* phi,
                             int node, int unique_depth,
                             PathElement *parent_unique_path, double parent_zero_fraction,
                             double parent_one_fraction, int parent_feature_index) const {
  // extend the unique path
  PathElement* unique_path = parent_unique_path + unique_depth;
  if (unique_depth > 0) {
    std::copy(parent_unique_path, parent_unique_path + unique_depth, unique_path);
  }
  ExtendPathFast(unique_path, unique_depth, parent_zero_fraction,
                 parent_one_fraction, parent_feature_index, !has_zero_cover_);

  // leaf node
  if (node < 0) {
    const double leaf_val = leaf_value_[~node];
    for (int i = 1; i <= unique_depth; ++i) {
      const double w = UnwoundPathSum(unique_path, unique_depth, i);
      const PathElement &el = unique_path[i];
      (*phi)[el.feature_index] += w * (el.one_fraction - el.zero_fraction) * leaf_val;
    }

  // internal node
  } else {
    const int split_feat = split_feature_[node];
    const auto val_it = feature_values.find(split_feat);
    const double fval = (val_it != feature_values.end()) ? val_it->second : 0.0;
    const int left = left_child_[node];
    const int right = right_child_[node];
    const int hot_index = HasCat ? Decision(fval, node) : NumericalDecision(fval, node);
    const bool hot_is_left = (hot_index == left);
    const int cold_index = hot_is_left ? right : left;
    double hot_zero_fraction;
    double cold_zero_fraction;
    if (shap_cache_valid_) {
      hot_zero_fraction = hot_is_left ? left_zero_fraction_[node] : right_zero_fraction_[node];
      cold_zero_fraction = hot_is_left ? right_zero_fraction_[node] : left_zero_fraction_[node];
    } else {
      const double w = data_count(node);
      hot_zero_fraction = w > 0.0 ? (data_count(hot_index) / w) : 0.0;
      cold_zero_fraction = w > 0.0 ? (data_count(cold_index) / w) : 0.0;
    }
    double incoming_zero_fraction = 1;
    double incoming_one_fraction = 1;

    // see if we have already split on this feature,
    // if so we undo that split so we can redo it for this node
    int path_index = 0;
    for (; path_index <= unique_depth; ++path_index) {
      if (unique_path[path_index].feature_index == split_feat) break;
    }
    if (path_index != unique_depth + 1) {
      incoming_zero_fraction = unique_path[path_index].zero_fraction;
      incoming_one_fraction = unique_path[path_index].one_fraction;
      UnwindPath(unique_path, unique_depth, path_index);
      unique_depth -= 1;
    }

    const double hot_zf = hot_zero_fraction * incoming_zero_fraction;
    if (hot_zf > 0.0 || incoming_one_fraction > 0.0) {
      TreeSHAPByMapImpl<HasCat>(feature_values, phi, hot_index, unique_depth + 1, unique_path,
                                hot_zf, incoming_one_fraction, split_feat);
    }

    const double cold_zf = cold_zero_fraction * incoming_zero_fraction;
    if (cold_zf > 0.0) {
      TreeSHAPByMapImpl<HasCat>(feature_values, phi, cold_index, unique_depth + 1, unique_path,
                                cold_zf, 0, split_feat);
    }
  }
}

// recursive sparse computation of SHAP values for a decision tree
void Tree::TreeSHAPByMap(const std::unordered_map<int, double>& feature_values, std::unordered_map<int, double>* phi,
                         int node, int unique_depth,
                         PathElement *parent_unique_path, double parent_zero_fraction,
                         double parent_one_fraction, int parent_feature_index) const {
  if (num_cat_ > 0) {
    TreeSHAPByMapImpl<true>(feature_values, phi, node, unique_depth, parent_unique_path,
                            parent_zero_fraction, parent_one_fraction, parent_feature_index);
  } else {
    TreeSHAPByMapImpl<false>(feature_values, phi, node, unique_depth, parent_unique_path,
                             parent_zero_fraction, parent_one_fraction, parent_feature_index);
  }
}

namespace {

template <int NQuad>
struct QuadDFSFrame {
  int node;
  int stage;  // 0 = enter, 1 = returned from hot, 2 = returned from cold
  int feat;
  int hot_child;
  int cold_child;
  double hot_wf;
  double cold_wf;
  double old_z;
  uint8_t old_o;
  uint8_t has_old;
  double edge_z;
  uint8_t edge_o;
  double P[NQuad];
  double Q[NQuad];
  double edge_delta[NQuad];
};

template <int NQuad>
inline void ComputeQuadChildEdge(const double* t,
                                 const double* P_parent,
                                 double old_z,
                                 bool old_o_is_one,
                                 bool has_old,
                                 double new_z,
                                 bool new_o_is_one,
                                 double* P_child,
                                 double* delta_out) {
  const double num_new = new_o_is_one ? (1.0 - new_z) : (-new_z);
  if (has_old) {
    const double num_old = old_o_is_one ? (1.0 - old_z) : (-old_z);
    for (int q = 0; q < NQuad; ++q) {
      const double tq = t[q];
      const double omt = 1.0 - tq;
      const double new_g = new_o_is_one ? ((omt * new_z) + tq) : (omt * new_z);
      const double old_g = old_o_is_one ? ((omt * old_z) + tq) : (omt * old_z);
      P_child[q] = P_parent[q] * (new_g / old_g);
      delta_out[q] = (num_new / new_g) - (num_old / old_g);
    }
  } else {
    for (int q = 0; q < NQuad; ++q) {
      const double tq = t[q];
      const double omt = 1.0 - tq;
      const double new_g = new_o_is_one ? ((omt * new_z) + tq) : (omt * new_z);
      P_child[q] = P_parent[q] * new_g;
      delta_out[q] = num_new / new_g;
    }
  }
}

template <int NQuad, typename Fn>
inline void WithQuadDFSStack(int max_depth, Fn&& fn) {
  constexpr int kStackMaxDepth = 32;
  const size_t needed = static_cast<size_t>(max_depth) + 2u;
  if (max_depth <= kStackMaxDepth) {
    QuadDFSFrame<NQuad> stack_buf[kStackMaxDepth + 2];
    fn(stack_buf);
  } else if (max_depth <= 256) {
    thread_local std::vector<QuadDFSFrame<NQuad>> tl_buf;
    if (tl_buf.size() < needed) {
      tl_buf.resize(needed);
    }
    fn(tl_buf.data());
  } else {
    // Avoid permanently pinning large per-thread buffers for pathological deep chains.
    std::vector<QuadDFSFrame<NQuad>> heap_buf(needed);
    fn(heap_buf.data());
  }
}

}  // namespace

template <int NQuad, bool HasCat, bool Interactions>
void Tree::TreeSHAPQuadDenseImpl(const double* feature_values, int num_features, double* out) const {
  const double* t = QuadSHAP::HostQuadNodes<NQuad>();
  const double* w = QuadSHAP::HostQuadWeights<NQuad>();
  const size_t stride = static_cast<size_t>(num_features) + 1u;

  WithQuadDFSStack<NQuad>(max_depth_, [&](QuadDFSFrame<NQuad>* st) {
    int d = 0;
    st[0].node = 0;
    st[0].stage = 0;
    for (int q = 0; q < NQuad; ++q) {
      st[0].P[q] = 1.0;
    }

    auto accumulate_edge = [&](int cur_d) {
      const QuadDFSFrame<NQuad>& cur = st[cur_d];
      const QuadDFSFrame<NQuad>& child = st[cur_d + 1];
      const int f = cur.feat;
      double term[NQuad];
      for (int q = 0; q < NQuad; ++q) {
        term[q] = (w[q] * child.Q[q]) * cur.edge_delta[q];
      }
      const double first_order = QuadSHAP::PairwiseSumHost<NQuad>(term);
      if (!Interactions) {
        out[f] += first_order;
      } else {
        const size_t sf = static_cast<size_t>(f);
        out[sf * stride + sf] += first_order;
        for (int a = 0; a < cur_d; ++a) {
          const int af = st[a].feat;
          if (af == f) continue;
          double inter_term[NQuad];
          for (int q = 0; q < NQuad; ++q) {
            inter_term[q] = term[q] * st[a].edge_delta[q];
          }
          const double val = 0.5 * QuadSHAP::PairwiseSumHost<NQuad>(inter_term);
          const size_t saf = static_cast<size_t>(af);
          out[saf * stride + sf] += val;
          out[sf * stride + saf] += val;
          out[saf * stride + saf] -= val;
          out[sf * stride + sf] -= val;
        }
      }
      for (int q = 0; q < NQuad; ++q) {
        st[cur_d].Q[q] = st[cur_d].Q[q] + child.Q[q];
      }
    };

    while (d >= 0) {
      QuadDFSFrame<NQuad>& cur = st[d];
      if (cur.stage == 0) {
        if (cur.node < 0) {
          const double leaf_val = leaf_value_[~cur.node];
          for (int q = 0; q < NQuad; ++q) {
            cur.Q[q] = leaf_val * cur.P[q];
          }
          --d;
          continue;
        }
        const int u = cur.node;
        const int f = split_feature_[u];
        const int left = left_child_[u];
        const int right = right_child_[u];
        const int hot = HasCat ? Decision(feature_values[f], u)
                               : NumericalDecision(feature_values[f], u);
        const bool hot_is_left = (hot == left);
        const int cold = hot_is_left ? right : left;
        double hot_wf;
        double cold_wf;
        if (shap_cache_valid_) {
          hot_wf = hot_is_left ? left_zero_fraction_[u] : right_zero_fraction_[u];
          cold_wf = hot_is_left ? right_zero_fraction_[u] : left_zero_fraction_[u];
        } else {
          const double wt = data_count(u);
          hot_wf = wt > 0.0 ? (data_count(hot) / wt) : 0.0;
          cold_wf = wt > 0.0 ? (data_count(cold) / wt) : 0.0;
        }

        double old_z = 1.0;
        uint8_t old_o = 1u;
        uint8_t has_old = 0u;
        for (int k = d - 1; k >= 0; --k) {
          if (st[k].feat == f) {
            old_z = st[k].edge_z;
            old_o = st[k].edge_o;
            has_old = 1u;
            break;
          }
        }

        cur.feat = f;
        cur.hot_child = hot;
        cur.cold_child = cold;
        cur.hot_wf = hot_wf;
        cur.cold_wf = cold_wf;
        cur.old_z = old_z;
        cur.old_o = old_o;
        cur.has_old = has_old;
        for (int q = 0; q < NQuad; ++q) {
          cur.Q[q] = 0.0;
        }

        const double hot_zf = hot_wf * old_z;
        if (hot_zf > 0.0 || old_o != 0u) {
          ComputeQuadChildEdge<NQuad>(t, cur.P, old_z, old_o != 0u, has_old != 0u,
                                      hot_zf, old_o != 0u, st[d + 1].P, cur.edge_delta);
          cur.edge_z = hot_zf;
          cur.edge_o = old_o;
          cur.stage = 1;
          ++d;
          st[d].node = hot;
          st[d].stage = 0;
        } else {
          const double cold_zf = cold_wf * old_z;
          if (cold_zf > 0.0) {
            ComputeQuadChildEdge<NQuad>(t, cur.P, old_z, old_o != 0u, has_old != 0u,
                                        cold_zf, false, st[d + 1].P, cur.edge_delta);
            cur.edge_z = cold_zf;
            cur.edge_o = 0u;
            cur.stage = 2;
            ++d;
            st[d].node = cold;
            st[d].stage = 0;
          } else {
            --d;
          }
        }
      } else if (cur.stage == 1) {
        accumulate_edge(d);
        const double cold_zf = cur.cold_wf * cur.old_z;
        if (cold_zf > 0.0) {
          ComputeQuadChildEdge<NQuad>(t, cur.P, cur.old_z, cur.old_o != 0u, cur.has_old != 0u,
                                      cold_zf, false, st[d + 1].P, cur.edge_delta);
          cur.edge_z = cold_zf;
          cur.edge_o = 0u;
          cur.stage = 2;
          ++d;
          st[d].node = cur.cold_child;
          st[d].stage = 0;
        } else {
          --d;
        }
      } else {
        accumulate_edge(d);
        --d;
      }
    }
  });
}

template <int NQuad, bool HasCat>
void Tree::TreeSHAPQuadByMapImpl(const std::unordered_map<int, double>& feature_values,
                                 std::unordered_map<int, double>* phi) const {
  const double* t = QuadSHAP::HostQuadNodes<NQuad>();
  const double* w = QuadSHAP::HostQuadWeights<NQuad>();

  WithQuadDFSStack<NQuad>(max_depth_, [&](QuadDFSFrame<NQuad>* st) {
    int d = 0;
    st[0].node = 0;
    st[0].stage = 0;
    for (int q = 0; q < NQuad; ++q) {
      st[0].P[q] = 1.0;
    }

    auto accumulate_edge = [&](int cur_d) {
      const QuadDFSFrame<NQuad>& cur = st[cur_d];
      const QuadDFSFrame<NQuad>& child = st[cur_d + 1];
      double term[NQuad];
      for (int q = 0; q < NQuad; ++q) {
        term[q] = (w[q] * child.Q[q]) * cur.edge_delta[q];
      }
      (*phi)[cur.feat] += QuadSHAP::PairwiseSumHost<NQuad>(term);
      for (int q = 0; q < NQuad; ++q) {
        st[cur_d].Q[q] = st[cur_d].Q[q] + child.Q[q];
      }
    };

    while (d >= 0) {
      QuadDFSFrame<NQuad>& cur = st[d];
      if (cur.stage == 0) {
        if (cur.node < 0) {
          const double leaf_val = leaf_value_[~cur.node];
          for (int q = 0; q < NQuad; ++q) {
            cur.Q[q] = leaf_val * cur.P[q];
          }
          --d;
          continue;
        }
        const int u = cur.node;
        const int f = split_feature_[u];
        const auto val_it = feature_values.find(f);
        const double fval = (val_it != feature_values.end()) ? val_it->second : 0.0;
        const int left = left_child_[u];
        const int right = right_child_[u];
        const int hot = HasCat ? Decision(fval, u) : NumericalDecision(fval, u);
        const bool hot_is_left = (hot == left);
        const int cold = hot_is_left ? right : left;
        double hot_wf;
        double cold_wf;
        if (shap_cache_valid_) {
          hot_wf = hot_is_left ? left_zero_fraction_[u] : right_zero_fraction_[u];
          cold_wf = hot_is_left ? right_zero_fraction_[u] : left_zero_fraction_[u];
        } else {
          const double wt = data_count(u);
          hot_wf = wt > 0.0 ? (data_count(hot) / wt) : 0.0;
          cold_wf = wt > 0.0 ? (data_count(cold) / wt) : 0.0;
        }

        double old_z = 1.0;
        uint8_t old_o = 1u;
        uint8_t has_old = 0u;
        for (int k = d - 1; k >= 0; --k) {
          if (st[k].feat == f) {
            old_z = st[k].edge_z;
            old_o = st[k].edge_o;
            has_old = 1u;
            break;
          }
        }

        cur.feat = f;
        cur.hot_child = hot;
        cur.cold_child = cold;
        cur.hot_wf = hot_wf;
        cur.cold_wf = cold_wf;
        cur.old_z = old_z;
        cur.old_o = old_o;
        cur.has_old = has_old;
        for (int q = 0; q < NQuad; ++q) {
          cur.Q[q] = 0.0;
        }

        const double hot_zf = hot_wf * old_z;
        if (hot_zf > 0.0 || old_o != 0u) {
          ComputeQuadChildEdge<NQuad>(t, cur.P, old_z, old_o != 0u, has_old != 0u,
                                      hot_zf, old_o != 0u, st[d + 1].P, cur.edge_delta);
          cur.edge_z = hot_zf;
          cur.edge_o = old_o;
          cur.stage = 1;
          ++d;
          st[d].node = hot;
          st[d].stage = 0;
        } else {
          const double cold_zf = cold_wf * old_z;
          if (cold_zf > 0.0) {
            ComputeQuadChildEdge<NQuad>(t, cur.P, old_z, old_o != 0u, has_old != 0u,
                                        cold_zf, false, st[d + 1].P, cur.edge_delta);
            cur.edge_z = cold_zf;
            cur.edge_o = 0u;
            cur.stage = 2;
            ++d;
            st[d].node = cold;
            st[d].stage = 0;
          } else {
            --d;
          }
        }
      } else if (cur.stage == 1) {
        accumulate_edge(d);
        const double cold_zf = cur.cold_wf * cur.old_z;
        if (cold_zf > 0.0) {
          ComputeQuadChildEdge<NQuad>(t, cur.P, cur.old_z, cur.old_o != 0u, cur.has_old != 0u,
                                      cold_zf, false, st[d + 1].P, cur.edge_delta);
          cur.edge_z = cold_zf;
          cur.edge_o = 0u;
          cur.stage = 2;
          ++d;
          st[d].node = cur.cold_child;
          st[d].stage = 0;
        } else {
          --d;
        }
      } else {
        accumulate_edge(d);
        --d;
      }
    }
  });
}

void Tree::TreeSHAPQuadrature(const double* feature_values, double* phi) const {
  const int nq = QuadSHAP::SelectQuadOrder(max_depth_);
  if (num_cat_ > 0) {
    if (nq == 4) TreeSHAPQuadDenseImpl<4, true, false>(feature_values, 0, phi);
    else if (nq == 8) TreeSHAPQuadDenseImpl<8, true, false>(feature_values, 0, phi);
    else if (nq == 16) TreeSHAPQuadDenseImpl<16, true, false>(feature_values, 0, phi);
    else TreeSHAPQuadDenseImpl<32, true, false>(feature_values, 0, phi);
  } else {
    if (nq == 4) TreeSHAPQuadDenseImpl<4, false, false>(feature_values, 0, phi);
    else if (nq == 8) TreeSHAPQuadDenseImpl<8, false, false>(feature_values, 0, phi);
    else if (nq == 16) TreeSHAPQuadDenseImpl<16, false, false>(feature_values, 0, phi);
    else TreeSHAPQuadDenseImpl<32, false, false>(feature_values, 0, phi);
  }
}

void Tree::TreeSHAPQuadratureByMap(const std::unordered_map<int, double>& feature_values,
                                   std::unordered_map<int, double>* phi) const {
  const int nq = QuadSHAP::SelectQuadOrder(max_depth_);
  if (num_cat_ > 0) {
    if (nq == 4) TreeSHAPQuadByMapImpl<4, true>(feature_values, phi);
    else if (nq == 8) TreeSHAPQuadByMapImpl<8, true>(feature_values, phi);
    else if (nq == 16) TreeSHAPQuadByMapImpl<16, true>(feature_values, phi);
    else TreeSHAPQuadByMapImpl<32, true>(feature_values, phi);
  } else {
    if (nq == 4) TreeSHAPQuadByMapImpl<4, false>(feature_values, phi);
    else if (nq == 8) TreeSHAPQuadByMapImpl<8, false>(feature_values, phi);
    else if (nq == 16) TreeSHAPQuadByMapImpl<16, false>(feature_values, phi);
    else TreeSHAPQuadByMapImpl<32, false>(feature_values, phi);
  }
}

void Tree::TreeSHAPInteractionsQuadrature(const double* feature_values,
                                          int num_features,
                                          double* interactions) const {
  const int nq = QuadSHAP::SelectQuadOrder(max_depth_);
  if (num_cat_ > 0) {
    if (nq == 4) TreeSHAPQuadDenseImpl<4, true, true>(feature_values, num_features, interactions);
    else if (nq == 8) TreeSHAPQuadDenseImpl<8, true, true>(feature_values, num_features, interactions);
    else if (nq == 16) TreeSHAPQuadDenseImpl<16, true, true>(feature_values, num_features, interactions);
    else TreeSHAPQuadDenseImpl<32, true, true>(feature_values, num_features, interactions);
  } else {
    if (nq == 4) TreeSHAPQuadDenseImpl<4, false, true>(feature_values, num_features, interactions);
    else if (nq == 8) TreeSHAPQuadDenseImpl<8, false, true>(feature_values, num_features, interactions);
    else if (nq == 16) TreeSHAPQuadDenseImpl<16, false, true>(feature_values, num_features, interactions);
    else TreeSHAPQuadDenseImpl<32, false, true>(feature_values, num_features, interactions);
  }
}

void Tree::PartialDependenceRecursion(const int32_t* target_features,
                                      const double* grid_point,
                                      int num_target_features,
                                      double* out) const {
  if (is_linear_) {
    Log::Fatal("Partial dependence (method='recursion') is not supported for linear trees; use method='brute'.");
  }
  if (num_oblique_ > 0) {
    Log::Fatal("Partial dependence (method='recursion') is not supported for sparse oblique trees; use method='brute'.");
  }
  if (num_leaves_ <= 1) {
    if (leaf_value_dim_ == 1) {
      out[0] += leaf_value_[0];
    } else {
      for (int d = 0; d < leaf_value_dim_; ++d) {
        out[d] += leaf_values_vec_[static_cast<size_t>(d)];
      }
    }
    return;
  }

  constexpr int kStackCap = 128;
  int32_t fixed_nodes[kStackCap];
  double fixed_weights[kStackCap];
  std::vector<int32_t> dyn_nodes;
  std::vector<double> dyn_weights;
  int32_t* stk_node = fixed_nodes;
  double* stk_w = fixed_weights;
  int stk_cap = kStackCap;
  int sp = 0;

  auto push = [&](int32_t node, double w) {
    if (sp >= stk_cap) {
      const int new_cap = stk_cap * 2;
      if (dyn_nodes.empty()) {
        dyn_nodes.assign(fixed_nodes, fixed_nodes + sp);
        dyn_weights.assign(fixed_weights, fixed_weights + sp);
      }
      dyn_nodes.resize(static_cast<size_t>(new_cap));
      dyn_weights.resize(static_cast<size_t>(new_cap));
      stk_node = dyn_nodes.data();
      stk_w = dyn_weights.data();
      stk_cap = new_cap;
    }
    stk_node[sp] = node;
    stk_w[sp] = w;
    ++sp;
  };

  push(0, 1.0);
  while (sp > 0) {
    --sp;
    const int32_t u = stk_node[sp];
    const double w = stk_w[sp];
    if (u < 0) {
      const int leaf = ~u;
      if (leaf_value_dim_ == 1) {
        out[0] += w * leaf_value_[static_cast<size_t>(leaf)];
      } else {
        const size_t base = static_cast<size_t>(leaf) * static_cast<size_t>(leaf_value_dim_);
        for (int d = 0; d < leaf_value_dim_; ++d) {
          out[d] += w * leaf_values_vec_[base + static_cast<size_t>(d)];
        }
      }
      continue;
    }

    const int feat = split_feature_[static_cast<size_t>(u)];
    int matched = -1;
    for (int t = 0; t < num_target_features; ++t) {
      if (target_features[t] == feat) {
        matched = t;
        break;
      }
    }
    if (matched >= 0) {
      const double fval = grid_point[matched];
      const int child = GetDecisionType(decision_type_[static_cast<size_t>(u)], kCategoricalMask)
                            ? CategoricalDecision(fval, u)
                            : NumericalDecision(fval, u);
      push(child, w);
    } else {
      const int left = left_child_[static_cast<size_t>(u)];
      const int right = right_child_[static_cast<size_t>(u)];
      const int ic = internal_count_[static_cast<size_t>(u)];
      const int lc = (left >= 0) ? internal_count_[static_cast<size_t>(left)] : leaf_count_[static_cast<size_t>(~left)];
      const int rc =
          (right >= 0) ? internal_count_[static_cast<size_t>(right)] : leaf_count_[static_cast<size_t>(~right)];
      const double denom = static_cast<double>(ic);
      const double lf = denom > 0.0 ? (static_cast<double>(lc) / denom) : 0.0;
      const double rf = denom > 0.0 ? (static_cast<double>(rc) / denom) : 0.0;
      if (rf > 0.0) {
        push(right, w * rf);
      }
      if (lf > 0.0) {
        push(left, w * lf);
      }
    }
  }
}

double Tree::ExpectedValue() const {
  if (shap_cache_valid_) {
    return expected_value_;
  }
  if (num_leaves_ == 1) return LeafOutput(0);
  const double total_count = internal_count_[0];
  if (total_count <= 0.0) return 0.0;
  double exp_value = 0.0;
  for (int i = 0; i < num_leaves(); ++i) {
    exp_value += (leaf_count_[i] / total_count)*LeafOutput(i);
  }
  return exp_value;
}

void Tree::AddSplitGainPerTarget(size_t num_features, double* out) const {
  const int num_nodes = num_leaves_ - 1;
  if (num_nodes <= 0 ||
      std::none_of(split_gain_.begin(), split_gain_.begin() + num_nodes, [](float gain) { return gain > 0; })) {
    return;
  }
  const size_t dim = static_cast<size_t>(leaf_value_dim_);
  // Hessian sums as the node weights, or row counts for a model without them
  const auto all_positive = [this](const auto& values) {
    return values.size() >= static_cast<size_t>(num_leaves_) &&
           std::all_of(values.begin(), values.begin() + num_leaves_, [](auto v) { return v > 0; });
  };
  const bool use_weight = all_positive(leaf_weight_);
  if (!use_weight && !all_positive(leaf_count_)) {
    Log::Fatal("Gain importance per output of a vector-leaf model needs its leaf weights or counts, which this model was "
               "saved without (a FALB file needs with_stats=True and with_diagnostics=True)");
  }

  // parents before children, whatever the numbering of the nodes
  std::vector<int> order;
  order.reserve(static_cast<size_t>(num_nodes));
  order.push_back(0);
  for (size_t i = 0; i < order.size(); ++i) {
    for (const int child : {left_child_[order[i]], right_child_[order[i]]}) {
      if (child >= 0) {
        order.push_back(child);
      }
    }
  }

  std::vector<double> node_weight(static_cast<size_t>(num_nodes), 0.0);
  std::vector<double> node_value(static_cast<size_t>(num_nodes) * dim, 0.0);
  std::vector<double> share(dim, 0.0);
  const auto weight_of = [&](int child) -> double {
    if (child >= 0) {
      return node_weight[static_cast<size_t>(child)];
    }
    return use_weight ? leaf_weight_[~child] : static_cast<double>(leaf_count_[~child]);
  };
  const auto value_of = [&](int child) -> const double* {
    return child >= 0 ? node_value.data() + static_cast<size_t>(child) * dim : LeafOutputVector(~child);
  };
  for (auto it = order.rbegin(); it != order.rend(); ++it) {
    const int node = *it;
    const int left = left_child_[node];
    const int right = right_child_[node];
    const double left_fraction = weight_of(left) / (weight_of(left) + weight_of(right));
    const double* left_value = value_of(left);
    const double* right_value = value_of(right);
    double* value = node_value.data() + static_cast<size_t>(node) * dim;
    node_weight[static_cast<size_t>(node)] = weight_of(left) + weight_of(right);
    double total = 0.0;
    for (size_t t = 0; t < dim; ++t) {
      const double diff = left_value[t] - right_value[t];
      value[t] = right_value[t] + left_fraction * diff;
      share[t] = diff * diff;  // the factor w_l * w_r / (w_l + w_r) is common to all targets
      total += share[t];
    }
    const double gain = split_gain_[node];
    if (!(gain > 0)) {
      continue;
    }
    const size_t feature = static_cast<size_t>(split_feature_[node]);
    const bool has_shares = total > 0.0 && std::isfinite(total);
    for (size_t t = 0; t < dim; ++t) {
      const double part = has_shares ? share[t] / total : 1.0 / static_cast<double>(dim);
      if (part > 0.0) {
        out[t * num_features + feature] += gain * part;
      }
    }
  }
}

double Tree::MeanSplitsPerRow() const {
  const int num_split = num_leaves_ - 1;
  if (num_split <= 0) {
    return 0.0;
  }
  if (static_cast<int>(internal_count_.size()) >= num_split && internal_count_[0] > 0) {
    double through = 0.0;
    for (int i = 0; i < num_split; ++i) {
      through += internal_count_[i];
    }
    return through / internal_count_[0];
  }
  // no counts: every leaf counts once
  double depth_sum = 0.0;
  std::vector<std::pair<int, int>> stack(1, std::make_pair(0, 0));
  while (!stack.empty()) {
    const std::pair<int, int> top = stack.back();
    stack.pop_back();
    for (const int child : {left_child_[top.first], right_child_[top.first]}) {
      if (child < 0) {
        depth_sum += top.second + 1;
      } else {
        stack.emplace_back(child, top.second + 1);
      }
    }
  }
  return depth_sum / num_leaves_;
}

void Tree::CheckLoadedStructure(int num_features) const {
  if (num_leaves_ < 1) {
    Log::Fatal("Tree model has invalid num_leaves=%d", num_leaves_);
  }
  if (leaf_value_.size() < static_cast<size_t>(num_leaves_)) {
    Log::Fatal("Tree model has %zu leaf values for %d leaves", leaf_value_.size(), num_leaves_);
  }
  const int num_nodes = num_leaves_ - 1;
  if (num_nodes > 0) {
    const size_t n = static_cast<size_t>(num_nodes);
    if (left_child_.size() < n || right_child_.size() < n || split_feature_.size() < n ||
        threshold_.size() < n || decision_type_.size() < n) {
      Log::Fatal("Tree model has node arrays shorter than its %d internal nodes", num_nodes);
    }
    // Walk from the root. Every internal node except the root and every
    // leaf must be reached exactly once: that rules out cycles (which made
    // prediction loop forever and the recursive writers overflow the stack),
    // shared subtrees and out-of-range children.
    std::vector<uint8_t> node_seen(n, 0), leaf_seen(static_cast<size_t>(num_leaves_), 0);
    std::vector<int> stack(1, 0);
    node_seen[0] = 1;
    int nodes_reached = 1, leaves_reached = 0;
    while (!stack.empty()) {
      const int node = stack.back();
      stack.pop_back();
      for (const int child : {left_child_[node], right_child_[node]}) {
        if (child >= 0) {
          if (child >= num_nodes || node_seen[child]) {
            Log::Fatal("Tree model is corrupt: node %d has invalid child node %d", node, child);
          }
          node_seen[child] = 1;
          ++nodes_reached;
          stack.push_back(child);
        } else {
          const int leaf = ~child;
          if (leaf >= num_leaves_ || leaf_seen[leaf]) {
            Log::Fatal("Tree model is corrupt: node %d has invalid child leaf %d", node, leaf);
          }
          leaf_seen[leaf] = 1;
          ++leaves_reached;
        }
      }
    }
    if (nodes_reached != num_nodes || leaves_reached != num_leaves_) {
      Log::Fatal("Tree model is corrupt: %d of %d nodes and %d of %d leaves are reachable from the root",
                 nodes_reached, num_nodes, leaves_reached, num_leaves_);
    }
    for (int node = 0; node < num_nodes; ++node) {
      const int feature = split_feature_[node];
      if (feature < 0 || feature >= num_features) {
        Log::Fatal("Tree model is corrupt: node %d splits on feature %d, the model has %d features",
                   node, feature, num_features);
      }
      // the writer stores MissingType (0..2) in bits 2-3; 3 is no missing type. Prediction and the if-else code
      // read it as None while the JSON dump reports NaN, so the dump would describe a different model
      if (GetMissingType(decision_type_[node]) > MissingType::NaN) {
        Log::Fatal("Tree model is corrupt: node %d has decision_type %d, whose missing type %d is not 0, 1 or 2",
                   node, static_cast<int>(decision_type_[node]), static_cast<int>(GetMissingType(decision_type_[node])));
      }
      if (GetDecisionType(decision_type_[node], kCategoricalMask)) {
        const double t = threshold_[node];
        if (!(t >= 0.0 && t < static_cast<double>(num_cat_)) || t != std::floor(t)) {
          Log::Fatal("Tree model is corrupt: categorical node %d refers to bitset %g of %d",
                     node, t, num_cat_);
        }
      }
    }
  }
  if (num_cat_ > 0) {
    if (cat_boundaries_.size() != static_cast<size_t>(num_cat_) + 1 || cat_boundaries_.front() != 0 ||
        static_cast<size_t>(cat_boundaries_.back()) != cat_threshold_.size()) {
      Log::Fatal("Tree model has inconsistent cat_boundaries / cat_threshold");
    }
    for (size_t i = 1; i < cat_boundaries_.size(); ++i) {
      if (cat_boundaries_[i] < cat_boundaries_[i - 1]) {
        Log::Fatal("Tree model has invalid cat_boundaries: must be non-decreasing");
      }
    }
  }
  if (num_oblique_ < 0) {
    Log::Fatal("Tree model is corrupt: negative num_oblique=%d", num_oblique_);
  }
  if (num_oblique_ == 0) {
    for (int node = 0; node < num_nodes; ++node) {
      if (GetDecisionType(decision_type_[node], kObliqueMask)) {
        Log::Fatal("Tree model is corrupt: node %d has oblique decision bit set, but num_oblique=0", node);
      }
    }
  } else if (num_oblique_ > 0) {
    if (oblique_boundaries_.size() != static_cast<size_t>(num_oblique_) + 1 ||
        oblique_boundaries_.front() != 0 ||
        static_cast<size_t>(oblique_boundaries_.back()) != oblique_features_.size() ||
        oblique_weights_.size() != oblique_features_.size() ||
        oblique_imputes_.size() != oblique_features_.size()) {
      Log::Fatal("Tree model has inconsistent oblique split arrays");
    }
    for (size_t i = 1; i < oblique_boundaries_.size(); ++i) {
      if (oblique_boundaries_[i] <= oblique_boundaries_[i - 1]) {
        Log::Fatal("Tree model has invalid oblique_boundaries: each oblique split must have >= 1 term");
      }
    }
    for (const int f : oblique_features_) {
      if (f < 0 || f >= num_features) {
        Log::Fatal("Tree model is corrupt: oblique split uses feature %d, model has %d features",
                   f, num_features);
      }
    }
    int ob_node_cnt = 0;
    for (int node = 0; node < num_nodes; ++node) {
      if (GetDecisionType(decision_type_[node], kObliqueMask)) {
        if (static_cast<size_t>(node) >= oblique_node_idx_.size() ||
            oblique_node_idx_[node] < 0 || oblique_node_idx_[node] >= num_oblique_) {
          Log::Fatal("Tree model is corrupt: oblique node %d has invalid oblique_node_idx", node);
        }
        ++ob_node_cnt;
      }
    }
    if (ob_node_cnt != num_oblique_) {
      Log::Fatal("Tree model is corrupt: %d oblique nodes in decision_type, num_oblique=%d",
                 ob_node_cnt, num_oblique_);
    }
  }
  if (is_linear_) {
    if (leaf_const_.size() < static_cast<size_t>(num_leaves_) ||
        leaf_features_.size() < static_cast<size_t>(num_leaves_) ||
        leaf_coeff_.size() < static_cast<size_t>(num_leaves_)) {
      Log::Fatal("Linear tree model has leaf arrays shorter than its %d leaves", num_leaves_);
    }
    for (int leaf = 0; leaf < num_leaves_; ++leaf) {
      if (leaf_coeff_[leaf].size() < leaf_features_[leaf].size()) {
        Log::Fatal("Linear tree model is corrupt: leaf %d has fewer coefficients than features", leaf);
      }
      for (const int feature : leaf_features_[leaf]) {
        if (feature < 0 || feature >= num_features) {
          Log::Fatal("Linear tree model is corrupt: leaf %d uses feature %d, the model has %d features",
                     leaf, feature, num_features);
        }
      }
    }
  }
}

void Tree::RecomputeMaxDepth() {
  InvalidateShapCache();
  if (num_leaves_ == 1) {
    max_depth_ = 0;
    if (!leaf_value_.empty()) {
      expected_value_ = leaf_value_[0];
      has_zero_cover_ = false;
      shap_cache_valid_ = true;
    }
  } else {
    if (leaf_depth_.size() == 0) {
      RecomputeLeafDepths(0, 0);
    }
    max_depth_ = leaf_depth_[0];
    for (int i = 1; i < num_leaves(); ++i) {
      if (max_depth_ < leaf_depth_[i]) max_depth_ = leaf_depth_[i];
    }
    const int num_nodes = num_leaves_ - 1;
    if (static_cast<int>(internal_count_.size()) >= num_nodes &&
        static_cast<int>(leaf_count_.size()) >= num_leaves_ &&
        static_cast<int>(leaf_value_.size()) >= num_leaves_) {
      const double total_count = internal_count_[0];
      double exp_value = 0.0;
      if (total_count > 0.0) {
        for (int i = 0; i < num_leaves_; ++i) {
          exp_value += (leaf_count_[i] / total_count) * leaf_value_[i];
        }
      }
      expected_value_ = exp_value;
      left_zero_fraction_.resize(static_cast<size_t>(num_nodes));
      right_zero_fraction_.resize(static_cast<size_t>(num_nodes));
      bool zero_cover = false;
      for (int node = 0; node < num_nodes; ++node) {
        const int ic = internal_count_[node];
        const int lc = data_count(left_child_[node]);
        const int rc = data_count(right_child_[node]);
        const double w = static_cast<double>(ic);
        left_zero_fraction_[node] = w > 0.0 ? (lc / w) : 0.0;
        right_zero_fraction_[node] = w > 0.0 ? (rc / w) : 0.0;
        if (ic <= 0 || lc <= 0 || rc <= 0) {
          zero_cover = true;
        }
      }
      has_zero_cover_ = zero_cover;
      shap_cache_valid_ = true;
    }
  }
}

bool Tree::IsOblivious(int* out_depth,
                       std::vector<int>* out_level_nodes,
                       std::vector<int>* out_bit_to_leaf) const {
  if (num_leaves_ < 2 || is_linear_) {
    return false;
  }
  // num_leaves_ must be a power of 2: 2^D with 1 <= D <= 12.
  if ((num_leaves_ & (num_leaves_ - 1)) != 0) {
    return false;
  }
  int depth = 0;
  for (int v = num_leaves_; v > 1; v >>= 1) {
    ++depth;
  }
  if (depth < 1 || depth > 12) {
    return false;
  }
  const int num_nodes = num_leaves_ - 1;
  if (static_cast<int>(left_child_.size()) < num_nodes ||
      static_cast<int>(right_child_.size()) < num_nodes ||
      static_cast<int>(split_feature_.size()) < num_nodes ||
      static_cast<int>(decision_type_.size()) < num_nodes ||
      static_cast<int>(threshold_.size()) < num_nodes) {
    return false;
  }

  // BFS level by level, maintaining bit-path ordering.
  std::vector<int> cur_nodes(1, 0);
  std::vector<int> level_rep(static_cast<size_t>(depth), -1);
  std::vector<int> next_nodes;
  for (int d = 0; d < depth; ++d) {
    const int expected_cnt = 1 << d;
    if (static_cast<int>(cur_nodes.size()) != expected_cnt) {
      return false;
    }
    const int rep = cur_nodes[0];
    if (rep < 0 || rep >= num_nodes) {
      return false;
    }
    level_rep[static_cast<size_t>(d)] = rep;
    const int rep_feat = split_feature_[rep];
    const int8_t rep_dt = decision_type_[rep];
    const bool rep_is_cat = GetDecisionType(rep_dt, kCategoricalMask);
    uint64_t rep_thr_bits = 0;
    int rep_cat_start = 0, rep_cat_end = 0;
    if (rep_is_cat) {
      const int rep_ci = static_cast<int>(threshold_[rep]);
      if (rep_ci < 0 || rep_ci + 1 >= static_cast<int>(cat_boundaries_.size())) {
        return false;
      }
      rep_cat_start = cat_boundaries_[rep_ci];
      rep_cat_end = cat_boundaries_[rep_ci + 1];
      if (rep_cat_start < 0 || rep_cat_end < rep_cat_start ||
          static_cast<size_t>(rep_cat_end) > cat_threshold_.size()) {
        return false;
      }
    } else {
      std::memcpy(&rep_thr_bits, &threshold_[rep], sizeof(uint64_t));
    }

    next_nodes.clear();
    next_nodes.reserve(static_cast<size_t>(expected_cnt) * 2);
    for (int i = 0; i < expected_cnt; ++i) {
      const int node = cur_nodes[static_cast<size_t>(i)];
      if (node < 0 || node >= num_nodes) {
        return false;
      }
      if (split_feature_[node] != rep_feat || decision_type_[node] != rep_dt) {
        return false;
      }
      if (rep_is_cat) {
        const int ci = static_cast<int>(threshold_[node]);
        if (ci < 0 || ci + 1 >= static_cast<int>(cat_boundaries_.size())) {
          return false;
        }
        const int cs = cat_boundaries_[ci];
        const int ce = cat_boundaries_[ci + 1];
        if (ce - cs != rep_cat_end - rep_cat_start || cs < 0 ||
            static_cast<size_t>(ce) > cat_threshold_.size()) {
          return false;
        }
        for (int w = 0; w < ce - cs; ++w) {
          if (cat_threshold_[cs + w] != cat_threshold_[rep_cat_start + w]) {
            return false;
          }
        }
      } else {
        uint64_t thr_bits = 0;
        std::memcpy(&thr_bits, &threshold_[node], sizeof(uint64_t));
        if (thr_bits != rep_thr_bits) {
          return false;
        }
      }
      next_nodes.push_back(left_child_[node]);
      next_nodes.push_back(right_child_[node]);
    }
    cur_nodes.swap(next_nodes);
  }

  // After D levels, all 2^D entries in cur_nodes must be distinct leaves (~leaf_idx < 0).
  std::vector<int> bit_to_leaf(static_cast<size_t>(num_leaves_), -1);
  std::vector<uint8_t> seen(static_cast<size_t>(num_leaves_), 0);
  for (int b = 0; b < num_leaves_; ++b) {
    const int child = cur_nodes[static_cast<size_t>(b)];
    if (child >= 0) {
      return false;
    }
    const int leaf = ~child;
    if (leaf < 0 || leaf >= num_leaves_ || seen[static_cast<size_t>(leaf)]) {
      return false;
    }
    seen[static_cast<size_t>(leaf)] = 1;
    bit_to_leaf[static_cast<size_t>(b)] = leaf;
  }

  if (out_depth != nullptr) {
    *out_depth = depth;
  }
  if (out_level_nodes != nullptr) {
    *out_level_nodes = std::move(level_rep);
  }
  if (out_bit_to_leaf != nullptr) {
    *out_bit_to_leaf = std::move(bit_to_leaf);
  }
  return true;
}

}  // namespace Falcata
