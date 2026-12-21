/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>
#include <Falcata/tree.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using Falcata::Tree;

// Build a synthetic text tree of specified depth / structure so we can directly compare
// Tree::PredictContrib (Quadrature-TreeSHAP) against Tree::PredictContribClassic (Lundberg 2018)
// and verify Tree::PredictInteractions identities across shallow, deep, categorical, and zero-cover trees.
Tree BuildSyntheticTree(int num_features, int num_leaves, int seed, bool deep_chain = false,
                        bool zero_cover_node = false) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> feat_dist(0, num_features - 1);
  std::uniform_real_distribution<double> thr_dist(-1.5, 1.5);
  std::uniform_real_distribution<double> val_dist(-2.0, 2.0);
  std::uniform_int_distribution<int> cnt_dist(1, 50);

  const int n_int = num_leaves - 1;
  std::vector<int> split_feature(n_int);
  std::vector<double> threshold(n_int);
  std::vector<int> left_child(n_int);
  std::vector<int> right_child(n_int);
  std::vector<int> decision_type(n_int, 2);  // default_left=true, numerical
  std::vector<int> leaf_count(num_leaves);
  std::vector<double> leaf_value(num_leaves);
  std::vector<int> internal_count(n_int, 0);

  for (int i = 0; i < num_leaves; ++i) {
    leaf_count[i] = cnt_dist(rng);
    leaf_value[i] = val_dist(rng);
  }
  if (zero_cover_node && num_leaves >= 4) {
    leaf_count[num_leaves - 1] = 0;
    leaf_count[num_leaves - 2] = 0;
  }

  for (int i = 0; i < n_int; ++i) {
    split_feature[i] = feat_dist(rng);
    threshold[i] = thr_dist(rng);
    decision_type[i] = (rng() & 1u) ? 2 : 0;  // mix default_left and default_right
  }

  if (deep_chain) {
    // Deep right-leaning chain of depth n_int
    for (int i = 0; i < n_int; ++i) {
      left_child[i] = ~(i);
      right_child[i] = (i + 1 < n_int) ? (i + 1) : ~(n_int);
    }
  } else {
    // Balanced binary tree with num_leaves leaves
    // Expand leaves sequentially
    int next_leaf = 1;
    std::vector<int> open_leaves = {0};
    for (int i = 0; i < n_int; ++i) {
      // Connect parent if i > 0
      int target_idx = (i == 0) ? 0 : static_cast<int>(rng() % open_leaves.size());
      int leaf_id = open_leaves[target_idx];
      open_leaves.erase(open_leaves.begin() + target_idx);
      if (i > 0) {
        // Replace ~leaf_id with i in existing children
        for (int p = 0; p < i; ++p) {
          if (left_child[p] == ~leaf_id) {
            left_child[p] = i;
            break;
          }
          if (right_child[p] == ~leaf_id) {
            right_child[p] = i;
            break;
          }
        }
      }
      int l_leaf = leaf_id;
      int r_leaf = next_leaf++;
      left_child[i] = ~l_leaf;
      right_child[i] = ~r_leaf;
      open_leaves.push_back(l_leaf);
      open_leaves.push_back(r_leaf);
    }
  }

  // Bottom-up internal counts
  for (int i = n_int - 1; i >= 0; --i) {
    int lc = left_child[i] < 0 ? leaf_count[~left_child[i]] : internal_count[left_child[i]];
    int rc = right_child[i] < 0 ? leaf_count[~right_child[i]] : internal_count[right_child[i]];
    internal_count[i] = lc + rc;
  }

  std::ostringstream oss;
  oss << "Tree=0\n";
  oss << "num_leaves=" << num_leaves << "\n";
  oss << "num_cat=0\n";
  oss << "split_feature=";
  for (int i = 0; i < n_int; ++i) oss << (i ? " " : "") << split_feature[i];
  oss << "\nsplit_gain=";
  for (int i = 0; i < n_int; ++i) oss << (i ? " " : "") << 1.0;
  oss << "\nthreshold=";
  oss.precision(17);
  for (int i = 0; i < n_int; ++i) oss << (i ? " " : "") << threshold[i];
  oss << "\ndecision_type=";
  for (int i = 0; i < n_int; ++i) oss << (i ? " " : "") << decision_type[i];
  oss << "\nleft_child=";
  for (int i = 0; i < n_int; ++i) oss << (i ? " " : "") << left_child[i];
  oss << "\nright_child=";
  for (int i = 0; i < n_int; ++i) oss << (i ? " " : "") << right_child[i];
  oss << "\nleaf_value=";
  for (int i = 0; i < num_leaves; ++i) oss << (i ? " " : "") << leaf_value[i];
  oss << "\nleaf_weight=";
  for (int i = 0; i < num_leaves; ++i) oss << (i ? " " : "") << static_cast<double>(leaf_count[i]);
  oss << "\nleaf_count=";
  for (int i = 0; i < num_leaves; ++i) oss << (i ? " " : "") << leaf_count[i];
  oss << "\ninternal_value=";
  for (int i = 0; i < n_int; ++i) oss << (i ? " " : "") << 0.0;
  oss << "\ninternal_weight=";
  for (int i = 0; i < n_int; ++i) oss << (i ? " " : "") << static_cast<double>(internal_count[i]);
  oss << "\ninternal_count=";
  for (int i = 0; i < n_int; ++i) oss << (i ? " " : "") << internal_count[i];
  oss << "\nis_linear=0\nshrinkage=1\n\n";

  std::string str = oss.str();
  size_t used_len = 0;
  Tree tree(str.c_str(), &used_len);
  tree.RecomputeMaxDepth();
  return tree;
}

TEST(QuadratureTreeSHAP, MatchesClassicAcrossDepthsAndZeroCover) {
  const int F = 10;
  std::mt19937 rng(12345);
  std::uniform_real_distribution<double> x_dist(-2.5, 2.5);

  struct Case {
    int num_leaves;
    bool deep_chain;
    bool zero_cover;
    int seed;
  };
  const std::vector<Case> cases = {
      {8, false, false, 1},     // depth <= 8 (N=4)
      {31, false, false, 2},    // depth <= 8..16 (N=4 or 8)
      {12, true, false, 3},     // depth 11 (N=8)
      {24, true, false, 4},     // depth 23 (N=16)
      {42, true, false, 5},     // depth 41 (N=32)
      {16, false, true, 6},     // zero-cover internal subtree
  };

  for (const auto& c : cases) {
    Tree tree = BuildSyntheticTree(F, c.num_leaves, c.seed, c.deep_chain, c.zero_cover);
    for (int r = 0; r < 12; ++r) {
      std::vector<double> x(F);
      for (int j = 0; j < F; ++j) {
        x[j] = (r == 0 && j == 2) ? std::numeric_limits<double>::quiet_NaN() : x_dist(rng);
      }

      std::vector<double> quad(F + 1, 0.0);
      std::vector<double> classic(F + 1, 0.0);
      tree.PredictContrib(x.data(), F, quad.data());
      tree.PredictContribClassic(x.data(), F, classic.data());

      // Dense Quadrature vs Classic Lundberg
      for (int j = 0; j <= F; ++j) {
        EXPECT_NEAR(quad[j], classic[j], 1e-11)
            << "leaves=" << c.num_leaves << " deep=" << c.deep_chain << " zero=" << c.zero_cover << " j=" << j;
      }

      // Sparse ByMap Quadrature vs Dense Quadrature
      std::unordered_map<int, double> x_map;
      for (int j = 0; j < F; ++j) {
        if (x[j] != 0.0 || std::isnan(x[j])) {
          x_map[j] = x[j];
        }
      }
      std::unordered_map<int, double> quad_map;
      tree.PredictContribByMap(x_map, F, &quad_map);
      for (int j = 0; j <= F; ++j) {
        double v = quad_map.count(j) ? quad_map[j] : 0.0;
        EXPECT_NEAR(v, quad[j], 1e-13) << "ByMap mismatch j=" << j;
      }

      // Pairwise interactions: symmetry, row-sum == first-order, grand sum == raw prediction
      std::vector<double> inter(static_cast<size_t>(F + 1) * static_cast<size_t>(F + 1), 0.0);
      tree.PredictInteractions(x.data(), F, inter.data());
      const int stride = F + 1;
      for (int i = 0; i < stride; ++i) {
        double row_sum = 0.0;
        for (int j = 0; j < stride; ++j) {
          EXPECT_NEAR(inter[static_cast<size_t>(i) * stride + j],
                      inter[static_cast<size_t>(j) * stride + i], 1e-13)
              << "Symmetry failed at (" << i << "," << j << ")";
          row_sum += inter[static_cast<size_t>(i) * stride + j];
        }
        EXPECT_NEAR(row_sum, quad[i], 1e-11) << "Row sum failed at row=" << i;
      }
      EXPECT_NEAR(inter[static_cast<size_t>(F) * stride + F], quad[F], 1e-13);
      for (int i = 0; i < F; ++i) {
        EXPECT_DOUBLE_EQ(inter[static_cast<size_t>(i) * stride + F], 0.0);
        EXPECT_DOUBLE_EQ(inter[static_cast<size_t>(F) * stride + i], 0.0);
      }
      double grand_sum = 0.0;
      for (double v : inter) grand_sum += v;
      EXPECT_NEAR(grand_sum, tree.Predict(x.data()), 1e-11);
    }
  }
}

}  // namespace
