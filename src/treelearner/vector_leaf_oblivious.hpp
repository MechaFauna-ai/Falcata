/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * What the CPU and CUDA learners share for oblivious (symmetric) multi-target vector-leaf trees: a level's nodes, the
 * outputs and gains of its children, and the tree nodes of an applied split. The rules are those of the scalar oblivious
 * learners with each node's gain summed over the searched targets.
 */
#ifndef FALCATA_SRC_TREELEARNER_VECTOR_LEAF_OBLIVIOUS_HPP_
#define FALCATA_SRC_TREELEARNER_VECTOR_LEAF_OBLIVIOUS_HPP_

#include <Falcata/bin.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/meta.h>
#include <Falcata/tree.h>
#include <Falcata/utils/common.h>

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "col_sampler.hpp"
#include "vector_leaf_reg.hpp"

namespace Falcata {

namespace vector_leaf_cpu {

/*! \brief The nodes of one level, in the order of their paths; entry [u * num_planes + k] is node u's plane k. */
struct ObliviousVectorLevel {
  int num_nodes = 0;
  int num_planes = 0;
  std::vector<data_size_t> count;
  std::vector<double> sum_hess;
  std::vector<double> gain;
  std::vector<double> sum_grad;
  std::vector<double> output;

  void Resize(int nodes, int planes) {
    num_nodes = nodes;
    num_planes = planes;
    count.assign(static_cast<size_t>(nodes), 0);
    sum_hess.assign(static_cast<size_t>(nodes), 0.0);
    gain.assign(static_cast<size_t>(nodes), 0.0);
    sum_grad.assign(static_cast<size_t>(nodes) * static_cast<size_t>(planes), 0.0);
    output.assign(static_cast<size_t>(nodes) * static_cast<size_t>(planes), 0.0);
  }
  const double* grad(int node) const { return sum_grad.data() + static_cast<size_t>(node) * num_planes; }
  const double* out(int node) const { return output.data() + static_cast<size_t>(node) * num_planes; }
};

/*! \brief A split for every node of a level */
struct ObliviousVectorSplit {
  int inner_feature = -1;
  int real_feature = -1;
  bool is_categorical = false;
  bool use_cat_l2 = false;
  bool default_left = true;
  uint32_t threshold = 0;
  std::vector<uint32_t> cat_bins;
  double gain = kMinScore;

  bool IsBetterThan(const ObliviousVectorSplit& other) const {
    if (inner_feature < 0 || other.inner_feature < 0) {
      return inner_feature >= 0;
    }
    return gain != other.gain ? gain > other.gain : real_feature < other.real_feature;
  }
};

/*! \brief The nodes' own outputs and gains, from their sums; `parent_output` has the planes of each node's parent. */
inline void SetObliviousNodeValues(const ObliviousPlaneRegs& regs, double output_l2, double gain_l2,
                                   const std::vector<double>& parent_output, ObliviousVectorLevel* level) {
  const int K = level->num_planes;
  for (int u = 0; u < level->num_nodes; ++u) {
    double gain = 0.0;
    for (int k = 0; k < K; ++k) {
      const size_t i = static_cast<size_t>(u) * static_cast<size_t>(K) + static_cast<size_t>(k);
      const double hess = level->sum_hess[static_cast<size_t>(u)];
      const data_size_t count = level->count[static_cast<size_t>(u)];
      const VectorLeafReg reg = regs.Plane(k);
      level->output[i] = reg.NodeOutput(level->sum_grad[i], hess, output_l2, count, parent_output[i]);
      gain += reg.NodeGain(level->sum_grad[i], hess, gain_l2, count, parent_output[i]);
    }
    level->gain[static_cast<size_t>(u)] = gain;
  }
}

/*! \brief The features a level may split on. Keyed by the level's leftmost path, so that both devices draw the same ones;
 *  the custom samplings (split_select_weights, ...) draw as they do for scalar trees. */
inline void SampleObliviousLevelFeatures(const Config* config, ColSampler* col_sampler, const Tree* tree, int first_leaf,
                                         uint64_t level_key, int num_features, std::vector<int8_t>* mask) {
  if (col_sampler->has_custom_bynode_sampling()) {
    col_sampler->GetByNode(tree, first_leaf, mask);
  } else if (config->feature_fraction_bynode < 1.0) {
    mask->resize(static_cast<size_t>(num_features));
    col_sampler->GetByNodeKeyed(level_key, mask->data());
  } else {
    mask->assign(static_cast<size_t>(num_features), 1);
  }
}

/*! \brief A level split in the form the tree's nodes store it */
struct ObliviousSplitPayload {
  MissingType missing_type;
  double threshold = 0.0;
  std::vector<uint32_t> inner_bits;  // of the bins going left
  std::vector<uint32_t> real_bits;   // of the category values going left

  ObliviousSplitPayload(const Dataset* train_data, const ObliviousVectorSplit& split)
      : missing_type(train_data->FeatureBinMapper(split.inner_feature)->missing_type()) {
    if (!split.is_categorical) {
      threshold = train_data->RealThreshold(split.inner_feature, split.threshold);
      return;
    }
    inner_bits = Common::ConstructBitset(split.cat_bins.data(), static_cast<int>(split.cat_bins.size()));
    std::vector<int> categories(split.cat_bins.size());
    for (size_t i = 0; i < categories.size(); ++i) {
      categories[i] = static_cast<int>(train_data->RealThreshold(split.inner_feature, split.cat_bins[i]));
    }
    real_bits = Common::ConstructBitset(categories.data(), static_cast<int>(categories.size()));
  }
};

/*! \brief What splitting node u gained, from the children's exact sums; 0 where the node stayed whole */
inline double ObliviousAppliedGain(const ObliviousPlaneRegs& regs, double split_l2, const ObliviousVectorLevel& parent,
                                   const ObliviousVectorLevel& children, int u) {
  const size_t l = static_cast<size_t>(2 * u);
  const size_t r = l + 1;
  if (children.count[l] <= 0 || children.count[r] <= 0) {
    return 0.0;
  }
  double gain = -parent.gain[static_cast<size_t>(u)];
  for (int k = 0; k < parent.num_planes; ++k) {
    const VectorLeafReg reg = regs.Plane(k);
    gain += reg.NodeGain(children.grad(2 * u)[k], children.sum_hess[l], split_l2, children.count[l], parent.out(u)[k]) +
            reg.NodeGain(children.grad(2 * u + 1)[k], children.sum_hess[r], split_l2, children.count[r], parent.out(u)[k]);
  }
  return std::max(0.0, gain);
}

/*! \brief The outputs of every node's parent, per child: the parent_output argument of SetObliviousNodeValues */
inline std::vector<double> ObliviousParentOutputs(const ObliviousVectorLevel& parent) {
  const size_t K = static_cast<size_t>(parent.num_planes);
  std::vector<double> out(parent.output.size() * 2);
  for (size_t child = 0; child < static_cast<size_t>(parent.num_nodes) * 2; ++child) {
    std::copy_n(parent.output.begin() + static_cast<int64_t>(child / 2 * K), K,
                out.begin() + static_cast<int64_t>(child * K));
  }
  return out;
}

/*! \brief Nearest populated internal-node ancestors for empty leaves (used by RenewTreeOutputVector on CPU and CUDA).
 *  Empty when every leaf has at least one row. */
struct EmptyLeafAncestors {
  std::vector<int> leaf_slot;                           // [num_leaves]: slot into ancestor_leaves, or -1
  std::vector<std::vector<int>> ancestor_leaves;        // populated descendant leaves per unique ancestor (DFS order)
  bool empty() const { return ancestor_leaves.empty(); }
};

inline EmptyLeafAncestors FindEmptyLeafAncestors(const Tree* tree, const data_size_t* leaf_counts) {
  EmptyLeafAncestors out;
  const int num_leaves = tree->num_leaves();
  if (num_leaves <= 1) {
    return out;
  }
  bool any_empty = false;
  for (int l = 0; l < num_leaves; ++l) {
    if (leaf_counts[l] <= 0) {
      any_empty = true;
      break;
    }
  }
  if (!any_empty) {
    return out;
  }
  const int num_nodes = num_leaves - 1;
  std::vector<int> node_parent(static_cast<size_t>(num_nodes), -1);
  std::vector<int> leaf_parent(static_cast<size_t>(num_leaves), -1);
  std::vector<int> order;
  order.reserve(static_cast<size_t>(num_nodes));
  order.push_back(0);
  for (size_t i = 0; i < order.size(); ++i) {
    const int u = order[i];
    const int lc = tree->left_child(u);
    const int rc = tree->right_child(u);
    if (lc >= 0) {
      node_parent[static_cast<size_t>(lc)] = u;
      order.push_back(lc);
    } else {
      leaf_parent[static_cast<size_t>(~lc)] = u;
    }
    if (rc >= 0) {
      node_parent[static_cast<size_t>(rc)] = u;
      order.push_back(rc);
    } else {
      leaf_parent[static_cast<size_t>(~rc)] = u;
    }
  }
  std::vector<data_size_t> node_cnt(static_cast<size_t>(num_nodes), 0);
  for (int i = static_cast<int>(order.size()) - 1; i >= 0; --i) {
    const int u = order[static_cast<size_t>(i)];
    const int lc = tree->left_child(u);
    const int rc = tree->right_child(u);
    const data_size_t l_cnt = lc >= 0 ? node_cnt[static_cast<size_t>(lc)] : leaf_counts[~lc];
    const data_size_t r_cnt = rc >= 0 ? node_cnt[static_cast<size_t>(rc)] : leaf_counts[~rc];
    node_cnt[static_cast<size_t>(u)] = l_cnt + r_cnt;
  }
  out.leaf_slot.assign(static_cast<size_t>(num_leaves), -1);
  std::unordered_map<int, int> ancestor_to_slot;
  std::vector<int> unique_ancestors;
  for (int l = 0; l < num_leaves; ++l) {
    if (leaf_counts[l] > 0) {
      continue;
    }
    int u = leaf_parent[static_cast<size_t>(l)];
    while (u >= 0 && node_cnt[static_cast<size_t>(u)] <= 0) {
      u = node_parent[static_cast<size_t>(u)];
    }
    if (u >= 0) {
      auto it = ancestor_to_slot.find(u);
      int slot = -1;
      if (it == ancestor_to_slot.end()) {
        slot = static_cast<int>(unique_ancestors.size());
        ancestor_to_slot[u] = slot;
        unique_ancestors.push_back(u);
      } else {
        slot = it->second;
      }
      out.leaf_slot[static_cast<size_t>(l)] = slot;
    }
  }
  out.ancestor_leaves.resize(unique_ancestors.size());
  std::vector<int> stack;
  for (size_t a = 0; a < unique_ancestors.size(); ++a) {
    stack.clear();
    stack.push_back(unique_ancestors[a]);
    while (!stack.empty()) {
      const int u = stack.back();
      stack.pop_back();
      const int lc = tree->left_child(u);
      const int rc = tree->right_child(u);
      // push right first so left is visited first (deterministic left-to-right DFS)
      if (rc >= 0) {
        stack.push_back(rc);
      } else if (leaf_counts[~rc] > 0) {
        out.ancestor_leaves[a].push_back(~rc);
      }
      if (lc >= 0) {
        stack.push_back(lc);
      } else if (leaf_counts[~lc] > 0) {
        out.ancestor_leaves[a].push_back(~lc);
      }
    }
  }
  return out;
}

}  // namespace vector_leaf_cpu

}  // namespace Falcata

#endif  // FALCATA_SRC_TREELEARNER_VECTOR_LEAF_OBLIVIOUS_HPP_
