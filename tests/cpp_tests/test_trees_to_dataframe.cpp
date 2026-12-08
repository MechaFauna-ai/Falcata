/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/c_api_compat.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct ExportedColumns {
  int64_t num_nodes = 0;
  int64_t node_index_buf_len = 0;
  int64_t cat_threshold_buf_len = 0;
  std::vector<int64_t> tree_index;
  std::vector<int64_t> node_depth;
  std::vector<int64_t> node_index_offsets;
  std::vector<char> node_index_buf;
  std::vector<int32_t> left_child_row;
  std::vector<int32_t> right_child_row;
  std::vector<int32_t> parent_row;
  std::vector<int32_t> split_feature;
  std::vector<double> split_gain;
  std::vector<double> threshold;
  std::vector<int64_t> cat_threshold_offsets;
  std::vector<char> cat_threshold_buf;
  std::vector<int8_t> decision_type;
  std::vector<int8_t> missing_direction;
  std::vector<int8_t> missing_type;
  std::vector<double> value;
  std::vector<double> weight;
  std::vector<int64_t> count;
  uint32_t flags = 0;

  std::string NodeIndex(int64_t r) const {
    return std::string(node_index_buf.data() + node_index_offsets[r],
                       static_cast<size_t>(node_index_offsets[r + 1] - node_index_offsets[r]));
  }

  std::string CatThreshold(int64_t r) const {
    return std::string(cat_threshold_buf.data() + cat_threshold_offsets[r],
                       static_cast<size_t>(cat_threshold_offsets[r + 1] - cat_threshold_offsets[r]));
  }
};

ExportedColumns ExportBooster(BoosterHandle booster, int start_iter = 0, int num_iter = -1) {
  ExportedColumns out;
  EXPECT_EQ(0, FLC_BoosterGetTreesToDataFrameSizes(
                   booster, start_iter, num_iter,
                   &out.num_nodes, &out.node_index_buf_len, &out.cat_threshold_buf_len));
  out.tree_index.resize(static_cast<size_t>(out.num_nodes));
  out.node_depth.resize(static_cast<size_t>(out.num_nodes));
  out.node_index_offsets.resize(static_cast<size_t>(out.num_nodes) + 1);
  out.node_index_buf.resize(static_cast<size_t>(out.node_index_buf_len));
  out.left_child_row.resize(static_cast<size_t>(out.num_nodes));
  out.right_child_row.resize(static_cast<size_t>(out.num_nodes));
  out.parent_row.resize(static_cast<size_t>(out.num_nodes));
  out.split_feature.resize(static_cast<size_t>(out.num_nodes));
  out.split_gain.resize(static_cast<size_t>(out.num_nodes));
  out.threshold.resize(static_cast<size_t>(out.num_nodes));
  if (out.cat_threshold_buf_len > 0) {
    out.cat_threshold_offsets.resize(static_cast<size_t>(out.num_nodes) + 1);
    out.cat_threshold_buf.resize(static_cast<size_t>(out.cat_threshold_buf_len));
  }
  out.decision_type.resize(static_cast<size_t>(out.num_nodes));
  out.missing_direction.resize(static_cast<size_t>(out.num_nodes));
  out.missing_type.resize(static_cast<size_t>(out.num_nodes));
  out.value.resize(static_cast<size_t>(out.num_nodes));
  out.weight.resize(static_cast<size_t>(out.num_nodes));
  out.count.resize(static_cast<size_t>(out.num_nodes));

  EXPECT_EQ(0, FLC_BoosterTreesToDataFrame(
                   booster, start_iter, num_iter,
                   out.num_nodes, out.node_index_buf_len, out.cat_threshold_buf_len,
                   out.tree_index.data(), out.node_depth.data(),
                   out.node_index_offsets.data(), out.node_index_buf.data(),
                   out.left_child_row.data(), out.right_child_row.data(), out.parent_row.data(),
                   out.split_feature.data(), out.split_gain.data(), out.threshold.data(),
                   out.cat_threshold_offsets.empty() ? nullptr : out.cat_threshold_offsets.data(),
                   out.cat_threshold_buf.empty() ? nullptr : out.cat_threshold_buf.data(),
                   out.decision_type.data(), out.missing_direction.data(), out.missing_type.data(),
                   out.value.data(), out.weight.data(), out.count.data(), &out.flags));
  return out;
}

BoosterHandle LoadModelFromText(const std::string& model_str) {
  int num_iter = 0;
  BoosterHandle booster = nullptr;
  EXPECT_EQ(0, FLC_BoosterLoadModelFromString(model_str.c_str(), &num_iter, &booster));
  EXPECT_NE(booster, nullptr);
  return booster;
}

}  // namespace

TEST(TreesToDataFrameCApi, NumericMixedAndSingleLeafTrees) {
  // Tree 0: 3 leaves (2 splits: root S0 -> L0, S1; S1 -> L1, L2), integer weights.
  // Tree 1: 1-leaf constant tree (single-node tree).
  // Tree 2: 2 leaves with categorical split spanning > 32 categories (0, 2, 33).
  const std::string model =
      "tree\n"
      "version=v4\n"
      "num_class=1\n"
      "num_tree_per_iteration=1\n"
      "label_index=0\n"
      "max_feature_idx=2\n"
      "objective=regression\n"
      "feature_names=f0 f1 f2\n"
      "feature_infos=[0:10] [0:10] 0:1:2:33\n"
      "\n"
      "Tree=0\n"
      "num_leaves=3\n"
      "num_cat=0\n"
      "split_feature=0 1\n"
      "split_gain=12.5 3.25\n"
      "threshold=5.5 2.0\n"
      "decision_type=2 10\n"  // S0: default_left=1, missing=None(0); S1: default_left=1, missing=NaN(2<<2=8)
      "left_child=-1 -2\n"
      "right_child=1 -3\n"
      "leaf_value=0.1 0.2 0.3\n"
      "leaf_weight=10 4 6\n"
      "leaf_count=10 4 6\n"
      "internal_value=0.0 0.25\n"
      "internal_weight=20 10\n"
      "internal_count=20 10\n"
      "shrinkage=1\n"
      "\n"
      "Tree=1\n"
      "num_leaves=1\n"
      "num_cat=0\n"
      "leaf_value=1.5\n"
      "leaf_count=20\n"
      "shrinkage=1\n"
      "\n"
      "Tree=2\n"
      "num_leaves=2\n"
      "num_cat=1\n"
      "split_feature=2\n"
      "split_gain=7.5\n"
      "threshold=0\n"
      "decision_type=5\n"  // categorical(1) + missing=Zero(1<<2=4), default_left=0
      "left_child=-1\n"
      "right_child=-2\n"
      "leaf_value=-0.5 0.5\n"
      "leaf_weight=8 12\n"
      "leaf_count=8 12\n"
      "internal_value=0.0\n"
      "internal_weight=20\n"
      "internal_count=20\n"
      "cat_boundaries=0 2\n"
      "cat_threshold=5 2\n"  // word0: bits 0,2 => 0,2; word1: bit 1 => 33
      "shrinkage=1\n"
      "\n"
      "end of trees\n";

  BoosterHandle booster = LoadModelFromText(model);
  ExportedColumns col = ExportBooster(booster);

  // Total rows: Tree 0 (5) + Tree 1 (1) + Tree 2 (3) = 9
  ASSERT_EQ(col.num_nodes, 9);
  EXPECT_EQ(col.flags & C_API_TREES_DF_FLAG_HAS_SPLIT, C_API_TREES_DF_FLAG_HAS_SPLIT);
  EXPECT_EQ(col.flags & C_API_TREES_DF_FLAG_HAS_SINGLE_NODE_TREE,
            C_API_TREES_DF_FLAG_HAS_SINGLE_NODE_TREE);
  EXPECT_EQ(col.flags & C_API_TREES_DF_FLAG_HAS_NUMERIC_SPLIT,
            C_API_TREES_DF_FLAG_HAS_NUMERIC_SPLIT);
  EXPECT_EQ(col.flags & C_API_TREES_DF_FLAG_HAS_CATEGORICAL_SPLIT,
            C_API_TREES_DF_FLAG_HAS_CATEGORICAL_SPLIT);
  EXPECT_EQ(col.flags & C_API_TREES_DF_FLAG_ALL_WEIGHTS_INT,
            C_API_TREES_DF_FLAG_ALL_WEIGHTS_INT);
  EXPECT_EQ(col.flags & C_API_TREES_DF_FLAG_ALL_VALUES_INT, 0u);

  // Verify pre-order DFS of Tree 0: 0-S0, 0-L0, 0-S1, 0-L1, 0-L2
  EXPECT_EQ(col.NodeIndex(0), "0-S0");
  EXPECT_EQ(col.NodeIndex(1), "0-L0");
  EXPECT_EQ(col.NodeIndex(2), "0-S1");
  EXPECT_EQ(col.NodeIndex(3), "0-L1");
  EXPECT_EQ(col.NodeIndex(4), "0-L2");
  EXPECT_EQ(col.node_depth[0], 1);
  EXPECT_EQ(col.node_depth[1], 2);
  EXPECT_EQ(col.node_depth[2], 2);
  EXPECT_EQ(col.node_depth[3], 3);
  EXPECT_EQ(col.node_depth[4], 3);
  EXPECT_EQ(col.left_child_row[0], 1);
  EXPECT_EQ(col.right_child_row[0], 2);
  EXPECT_EQ(col.parent_row[0], -1);
  EXPECT_EQ(col.parent_row[1], 0);
  EXPECT_EQ(col.parent_row[2], 0);
  EXPECT_EQ(col.left_child_row[2], 3);
  EXPECT_EQ(col.right_child_row[2], 4);
  EXPECT_EQ(col.parent_row[3], 2);
  EXPECT_EQ(col.parent_row[4], 2);
  EXPECT_EQ(col.split_feature[0], 0);
  EXPECT_DOUBLE_EQ(col.split_gain[0], 12.5);
  EXPECT_DOUBLE_EQ(col.threshold[0], 5.5);
  EXPECT_EQ(col.decision_type[0], 1);      // "<="
  EXPECT_EQ(col.missing_direction[0], 2);  // "left"
  EXPECT_EQ(col.missing_type[0], 1);       // "None"
  EXPECT_EQ(col.missing_type[2], 3);       // "NaN"
  EXPECT_TRUE(std::isnan(col.split_gain[1]));
  EXPECT_TRUE(std::isnan(col.threshold[1]));
  EXPECT_EQ(col.count[0], 20);
  EXPECT_EQ(col.count[4], 6);

  // Verify Tree 1 (single-leaf tree at row 5)
  EXPECT_EQ(col.tree_index[5], 1);
  EXPECT_EQ(col.node_depth[5], 1);
  EXPECT_EQ(col.NodeIndex(5), "1-L0");
  EXPECT_EQ(col.left_child_row[5], -1);
  EXPECT_EQ(col.right_child_row[5], -1);
  EXPECT_EQ(col.parent_row[5], -1);
  EXPECT_EQ(col.split_feature[5], -1);
  EXPECT_DOUBLE_EQ(col.value[5], 1.5);
  EXPECT_TRUE(std::isnan(col.weight[5]));
  EXPECT_EQ(col.count[5], -1);

  // Verify Tree 2 (categorical split at row 6)
  EXPECT_EQ(col.tree_index[6], 2);
  EXPECT_EQ(col.NodeIndex(6), "2-S0");
  EXPECT_EQ(col.decision_type[6], 2);      // "=="
  EXPECT_EQ(col.missing_direction[6], 1);  // "right"
  EXPECT_EQ(col.missing_type[6], 2);       // "Zero"
  EXPECT_TRUE(std::isnan(col.threshold[6]));
  EXPECT_EQ(col.CatThreshold(6), "0||2||33");

  // Verify iteration slicing: start_iter=1, num_iter=1 => only Tree 1
  ExportedColumns slice = ExportBooster(booster, 1, 1);
  ASSERT_EQ(slice.num_nodes, 1);
  EXPECT_EQ(slice.tree_index[0], 1);
  EXPECT_EQ(slice.NodeIndex(0), "1-L0");
  EXPECT_EQ(slice.flags & C_API_TREES_DF_FLAG_HAS_SPLIT, 0u);
  EXPECT_EQ(slice.flags & C_API_TREES_DF_FLAG_HAS_SINGLE_NODE_TREE,
            C_API_TREES_DF_FLAG_HAS_SINGLE_NODE_TREE);

  // Verify LGBM_* compat aliases work identically
  int64_t compat_nodes = 0;
  int64_t compat_node_len = 0;
  int64_t compat_cat_len = 0;
  EXPECT_EQ(0, LGBM_BoosterGetTreesToDataFrameSizes(
                   booster, 0, -1, &compat_nodes, &compat_node_len, &compat_cat_len));
  EXPECT_EQ(compat_nodes, col.num_nodes);
  EXPECT_EQ(compat_node_len, col.node_index_buf_len);
  EXPECT_EQ(compat_cat_len, col.cat_threshold_buf_len);

  // Verify mismatched buffer sizes (both smaller and larger) fail cleanly with -1
  auto call_with_sizes = [&](int64_t n_nodes, int64_t n_node_bytes, int64_t n_cat_bytes) {
    return FLC_BoosterTreesToDataFrame(
        booster, 0, -1,
        n_nodes, n_node_bytes, n_cat_bytes,
        col.tree_index.data(), col.node_depth.data(),
        col.node_index_offsets.data(), col.node_index_buf.data(),
        col.left_child_row.data(), col.right_child_row.data(), col.parent_row.data(),
        col.split_feature.data(), col.split_gain.data(), col.threshold.data(),
        col.cat_threshold_offsets.data(), col.cat_threshold_buf.data(),
        col.decision_type.data(), col.missing_direction.data(), col.missing_type.data(),
        col.value.data(), col.weight.data(), col.count.data(), &col.flags);
  };
  EXPECT_EQ(-1, call_with_sizes(col.num_nodes - 1, col.node_index_buf_len, col.cat_threshold_buf_len));
  EXPECT_EQ(-1, call_with_sizes(col.num_nodes + 1, col.node_index_buf_len, col.cat_threshold_buf_len));
  EXPECT_EQ(-1, call_with_sizes(col.num_nodes, col.node_index_buf_len - 1, col.cat_threshold_buf_len));
  EXPECT_EQ(-1, call_with_sizes(col.num_nodes, col.node_index_buf_len + 1, col.cat_threshold_buf_len));
  EXPECT_EQ(-1, call_with_sizes(col.num_nodes, col.node_index_buf_len, col.cat_threshold_buf_len - 1));
  EXPECT_EQ(-1, call_with_sizes(col.num_nodes, col.node_index_buf_len, col.cat_threshold_buf_len + 1));

  // Verify INT_MAX num_iteration (with start_iteration=0 and start_iteration=1) clamps safely without int overflow
  ExportedColumns all_int_max = ExportBooster(booster, 0, INT_MAX);
  ASSERT_EQ(all_int_max.num_nodes, col.num_nodes);
  EXPECT_EQ(all_int_max.node_index_buf_len, col.node_index_buf_len);
  EXPECT_EQ(all_int_max.cat_threshold_buf_len, col.cat_threshold_buf_len);
  EXPECT_EQ(all_int_max.NodeIndex(0), "0-S0");
  EXPECT_EQ(all_int_max.NodeIndex(8), "2-L1");

  ExportedColumns tail_int_max = ExportBooster(booster, 1, INT_MAX);
  // Tree 1 (1 node) + Tree 2 (3 nodes) = 4 nodes
  ASSERT_EQ(tail_int_max.num_nodes, 4);
  EXPECT_EQ(tail_int_max.tree_index[0], 1);
  EXPECT_EQ(tail_int_max.NodeIndex(0), "1-L0");
  EXPECT_EQ(tail_int_max.tree_index[1], 2);
  EXPECT_EQ(tail_int_max.NodeIndex(1), "2-S0");
  EXPECT_EQ(tail_int_max.CatThreshold(1), "0||2||33");

  // Verify out-of-range start_iteration exports 0 nodes cleanly
  ExportedColumns empty_slice = ExportBooster(booster, 10, 5);
  EXPECT_EQ(empty_slice.num_nodes, 0);
  EXPECT_EQ(empty_slice.node_index_buf_len, 0);
  EXPECT_EQ(empty_slice.cat_threshold_buf_len, 0);
  EXPECT_EQ(empty_slice.flags, 0u);

  FLC_BoosterFree(booster);
}

TEST(TreesToDataFrameCApi, DeepChainTreeIterativeNoStackOverflow) {
  // Build a right-leaning chain of 2500 splits (5001 nodes, depth 2501).
  const int kSplits = 2500;
  const int kLeaves = kSplits + 1;
  std::ostringstream os;
  os << "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\n"
     << "label_index=0\nmax_feature_idx=0\nobjective=regression\n"
     << "feature_names=f0\nfeature_infos=[0:1]\n\n"
     << "Tree=0\nnum_leaves=" << kLeaves << "\nnum_cat=0\n";
  os << "split_feature=";
  for (int i = 0; i < kSplits; ++i) os << (i ? " 0" : "0");
  os << "\nsplit_gain=";
  for (int i = 0; i < kSplits; ++i) os << (i ? " 1" : "1");
  os << "\nthreshold=";
  for (int i = 0; i < kSplits; ++i) os << (i ? " 0.5" : "0.5");
  os << "\ndecision_type=";
  for (int i = 0; i < kSplits; ++i) os << (i ? " 2" : "2");
  os << "\nleft_child=";
  for (int i = 0; i < kSplits; ++i) os << (i ? " " : "") << -(i + 1);
  os << "\nright_child=";
  for (int i = 0; i < kSplits - 1; ++i) os << (i ? " " : "") << (i + 1);
  os << " " << -kLeaves;
  os << "\nleaf_value=";
  for (int i = 0; i < kLeaves; ++i) os << (i ? " 0" : "0");
  os << "\nleaf_weight=";
  for (int i = 0; i < kLeaves; ++i) os << (i ? " 1" : "1");
  os << "\nleaf_count=";
  for (int i = 0; i < kLeaves; ++i) os << (i ? " 1" : "1");
  os << "\ninternal_value=";
  for (int i = 0; i < kSplits; ++i) os << (i ? " 0" : "0");
  os << "\ninternal_weight=";
  for (int i = 0; i < kSplits; ++i) os << (i ? " 2" : "2");
  os << "\ninternal_count=";
  for (int i = 0; i < kSplits; ++i) os << (i ? " 2" : "2");
  os << "\nshrinkage=1\n\nend of trees\n";

  BoosterHandle booster = LoadModelFromText(os.str());
  ExportedColumns col = ExportBooster(booster);
  ASSERT_EQ(col.num_nodes, 2 * kLeaves - 1);
  EXPECT_EQ(col.node_depth[0], 1);
  EXPECT_EQ(col.node_depth[col.num_nodes - 1], kSplits + 1);
  EXPECT_EQ(col.NodeIndex(0), "0-S0");
  EXPECT_EQ(col.NodeIndex(col.num_nodes - 1), "0-L" + std::to_string(kSplits));
  EXPECT_EQ(col.flags & C_API_TREES_DF_FLAG_ALL_VALUES_INT, C_API_TREES_DF_FLAG_ALL_VALUES_INT);
  EXPECT_EQ(col.flags & C_API_TREES_DF_FLAG_ALL_WEIGHTS_INT, C_API_TREES_DF_FLAG_ALL_WEIGHTS_INT);
  FLC_BoosterFree(booster);
}

TEST(TreesToDataFrameCApi, VectorLeafReturnsError) {
  const std::string model =
      "tree\n"
      "version=v4\n"
      "num_class=2\n"
      "num_tree_per_iteration=1\n"
      "label_index=0\n"
      "max_feature_idx=1\n"
      "objective=multi_regression num_class:2\n"
      "feature_names=f0 f1\n"
      "feature_infos=[0:1] [0:1]\n"
      "\n"
      "Tree=0\n"
      "num_leaves=1\n"
      "num_cat=0\n"
      "leaf_value_dim=2\n"
      "leaf_value=0.1 0.2\n"
      "leaf_count=10\n"
      "shrinkage=1\n"
      "\n"
      "end of trees\n";

  BoosterHandle booster = LoadModelFromText(model);
  int64_t n = 0;
  int64_t nb = 0;
  int64_t cb = 0;
  EXPECT_EQ(-1, FLC_BoosterGetTreesToDataFrameSizes(booster, 0, -1, &n, &nb, &cb));
  FLC_BoosterFree(booster);
}
