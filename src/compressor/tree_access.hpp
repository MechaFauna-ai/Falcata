/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_COMPRESSOR_TREE_ACCESS_HPP_
#define FALCATA_SRC_COMPRESSOR_TREE_ACCESS_HPP_

#include <Falcata/objective_function.h>
#include <Falcata/tree.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "../boosting/gbdt.h"

namespace Falcata {
namespace Compressor {

/*! \brief Internal read/write helper giving compressors direct access to Tree arrays. */
struct TreeAccess {
  static int NumLeaves(const Tree& t) { return t.num_leaves_; }
  static int NumCat(const Tree& t) { return t.num_cat_; }
  static int NumOblique(const Tree& t) { return t.num_oblique_; }
  static bool IsLinear(const Tree& t) { return t.is_linear_; }
  static int LeafValueDim(const Tree& t) { return t.leaf_value_dim_; }
  static double Shrinkage(const Tree& t) { return t.shrinkage_; }
  static int MaxDepth(const Tree& t) { return t.max_depth_; }

  static const std::vector<int>& SplitFeature(const Tree& t) { return t.split_feature_; }
  static const std::vector<double>& Threshold(const Tree& t) { return t.threshold_; }
  static const std::vector<int8_t>& DecisionType(const Tree& t) { return t.decision_type_; }
  static const std::vector<int>& LeftChild(const Tree& t) { return t.left_child_; }
  static const std::vector<int>& RightChild(const Tree& t) { return t.right_child_; }
  static const std::vector<double>& LeafValues(const Tree& t) {
    return t.leaf_value_dim_ == 1 ? t.leaf_value_ : t.leaf_values_vec_;
  }
  static const std::vector<int>& CatBoundaries(const Tree& t) { return t.cat_boundaries_; }
  static const std::vector<uint32_t>& CatThreshold(const Tree& t) { return t.cat_threshold_; }

  static int ComputeTreeDepth(const Tree& t) {
    if (t.num_leaves_ <= 1) {
      return 0;
    }
    int max_d = 0;
    std::vector<std::pair<int, int>> st;
    st.emplace_back(0, 0);
    while (!st.empty()) {
      auto cur = st.back();
      st.pop_back();
      if (cur.first < 0) {
        if (cur.second > max_d) {
          max_d = cur.second;
        }
      } else {
        st.emplace_back(t.right_child_[cur.first], cur.second + 1);
        st.emplace_back(t.left_child_[cur.first], cur.second + 1);
      }
    }
    return max_d;
  }

  static std::unique_ptr<Tree> MakeConstantTree(double value) {
    auto tree = std::unique_ptr<Tree>(
        new Tree(2, false, false, 1, Tree::DeferredHostStorageTag{}, 0));
    tree->num_leaves_ = 1;
    tree->num_cat_ = 0;
    tree->num_oblique_ = 0;
    tree->leaf_value_dim_ = 1;
    tree->leaf_value_.assign(1, value);
    tree->leaf_weight_.assign(1, 0.0);
    tree->leaf_count_.assign(1, 0);
    tree->shrinkage_ = 1.0;
    tree->leaf_depth_.clear();
    tree->leaf_parent_.clear();
    tree->max_depth_ = -1;
    return tree;
  }

  static std::unique_ptr<Tree> MakeNumericalTree(
      int num_leaves,
      std::vector<int>&& split_feature,
      std::vector<double>&& threshold,
      std::vector<int8_t>&& decision_type,
      std::vector<int>&& left_child,
      std::vector<int>&& right_child,
      std::vector<double>&& leaf_value) {
    if (num_leaves <= 1) {
      return MakeConstantTree(leaf_value.empty() ? 0.0 : leaf_value[0]);
    }
    const int num_internal = num_leaves - 1;
    auto tree = std::unique_ptr<Tree>(
        new Tree(std::max(num_leaves, 2), false, false, 1, Tree::DeferredHostStorageTag{}, 0));
    tree->num_leaves_ = num_leaves;
    tree->num_cat_ = 0;
    tree->num_oblique_ = 0;
    tree->leaf_value_dim_ = 1;
    tree->split_feature_ = std::move(split_feature);
    tree->threshold_ = std::move(threshold);
    tree->decision_type_ = std::move(decision_type);
    tree->left_child_ = std::move(left_child);
    tree->right_child_ = std::move(right_child);
    tree->leaf_value_ = std::move(leaf_value);
    tree->split_gain_.assign(static_cast<size_t>(num_internal), 0.0f);
    tree->internal_value_.assign(static_cast<size_t>(num_internal), 0.0);
    tree->internal_weight_.assign(static_cast<size_t>(num_internal), 0.0);
    tree->internal_count_.assign(static_cast<size_t>(num_internal), 0);
    tree->leaf_weight_.assign(static_cast<size_t>(num_leaves), 0.0);
    tree->leaf_count_.assign(static_cast<size_t>(num_leaves), 0);
    tree->shrinkage_ = 1.0;
    tree->leaf_depth_.clear();
    tree->leaf_parent_.clear();
    tree->max_depth_ = -1;
    return tree;
  }
};

/*! \brief Internal helper giving compressors direct access to GBDT models & metadata. */
struct GBDTAccess {
  static const std::vector<std::unique_ptr<Tree>>& Models(const GBDT& g) {
    g.FlushLazyShrinkage();
    return g.models_;
  }
  static int MaxFeatureIdx(const GBDT& g) { return g.max_feature_idx_; }
  static int NumClass(const GBDT& g) { return g.num_class_; }
  static int NumTreePerIteration(const GBDT& g) { return g.num_tree_per_iteration_; }
  static int LeafValueDim(const GBDT& g) { return g.leaf_value_dim_; }
  static bool AverageOutput(const GBDT& g) { return g.average_output_; }
  static bool IsLinear(const GBDT& g) { return g.linear_tree_; }
  static const ObjectiveFunction* Objective(const GBDT& g) { return g.objective_function_; }
  static const std::vector<std::string>& FeatureNames(const GBDT& g) { return g.feature_names_; }

  static std::unique_ptr<GBDT> BuildFromTrees(
      const GBDT& ref,
      std::vector<std::unique_ptr<Tree>>&& trees,
      bool average_output = false) {
    std::unique_ptr<GBDT> out(new GBDT());
    out->num_data_ = 0;
    out->start_iteration_for_pred_ = 0;
    out->is_constant_hessian_ = false;
    out->need_re_bagging_ = false;
    out->balanced_bagging_ = false;
    out->label_idx_ = ref.label_idx_;
    out->max_feature_idx_ = ref.max_feature_idx_;
    out->average_output_ = average_output;
    out->feature_names_ = ref.feature_names_;
    out->monotone_constraints_ = ref.monotone_constraints_;
    out->feature_infos_ = ref.feature_infos_;
    bool any_linear = false;
    for (const auto& t : trees) {
      if (t != nullptr && t->is_linear()) {
        any_linear = true;
        break;
      }
    }
    out->linear_tree_ = any_linear;
    out->parser_config_str_ = ref.parser_config_str_;
    out->loaded_parameter_ = ref.FormatLoadedParameter();
    if (ref.cat_ctr_pool_ != nullptr) {
      out->cat_ctr_pool_ = ref.cat_ctr_pool_->Clone();
    }
    if (ref.feature_pool_ != nullptr) {
      out->feature_pool_ = ref.feature_pool_->Clone();
    }
    if (ref.oblique_pool_ != nullptr) {
      out->oblique_pool_ = ref.oblique_pool_->Clone();
    }
    out->falb_without_stats_ = true;
    out->falb_without_diagnostics_ = true;
    out->leaf_value_dim_ = 1;
    out->vector_leaf_mode_ = false;
    out->num_class_ = ref.num_class_;
    out->num_tree_per_iteration_ = ref.num_tree_per_iteration_;
    if (ref.objective_function_ != nullptr) {
      std::string obj_str = ref.objective_function_->ToString();
      out->loaded_objective_.reset(
          ObjectiveFunction::CreateObjectiveFunction(obj_str));
      out->objective_function_ = out->loaded_objective_.get();
    }
    out->models_ = std::move(trees);
    out->ResetLazyShrinkage();
    out->num_init_iteration_ =
        static_cast<int>(out->models_.size()) / std::max(1, out->num_tree_per_iteration_);
    out->num_iteration_for_pred_ = out->num_init_iteration_;
    return out;
  }

  static void ConfigureMetadata(GBDT* g,
                                int max_feature_idx,
                                int num_class,
                                int num_tree_per_iteration,
                                bool average_output,
                                const std::string& obj_str,
                                const std::vector<std::string>& feature_names) {
    if (max_feature_idx < -1) {
      Log::Fatal("Model metadata is corrupt: invalid max_feature_idx=%d.", max_feature_idx);
    }
    if (num_class <= 0 || num_tree_per_iteration <= 0) {
      Log::Fatal("Model metadata is corrupt: num_class (%d) and num_tree_per_iteration (%d) must be > 0.",
                 num_class, num_tree_per_iteration);
    }
    const size_t expected_features = static_cast<size_t>(max_feature_idx + 1);
    if (feature_names.size() != expected_features) {
      Log::Fatal("Model metadata is corrupt: got %zu feature names, expected %zu.",
                 feature_names.size(), expected_features);
    }
    g->max_feature_idx_ = max_feature_idx;
    g->num_class_ = num_class;
    g->num_tree_per_iteration_ = num_tree_per_iteration;
    g->average_output_ = average_output;
    g->feature_names_ = feature_names;
    if (g->feature_infos_.size() != expected_features) {
      g->feature_infos_.assign(expected_features, "none");
    }
    if (!obj_str.empty()) {
      g->loaded_objective_.reset(ObjectiveFunction::CreateObjectiveFunction(obj_str));
      g->objective_function_ = g->loaded_objective_.get();
    } else {
      g->loaded_objective_.reset();
      g->objective_function_ = nullptr;
    }
    g->ValidateLeafValueDimensions();
    g->num_init_iteration_ =
        static_cast<int>(g->models_.size()) / g->num_tree_per_iteration_;
    g->num_iteration_for_pred_ = g->num_init_iteration_;
  }
};

}  // namespace Compressor
}  // namespace Falcata

#endif  // FALCATA_SRC_COMPRESSOR_TREE_ACCESS_HPP_
