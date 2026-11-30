/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_FLAT_FOREST_HPP_
#define FALCATA_SRC_BOOSTING_FLAT_FOREST_HPP_

#include <Falcata/meta.h>
#include <Falcata/tree.h>
#include <Falcata/utils/common.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace Falcata {

// Compact 16-byte AoS internal split node for CPU inference.
// Four nodes fit cleanly inside one 64-byte cache line with no split-line loads.
//
// `feat_and_mode` packs `(split_feature << 2) | mode`, where `mode` encodes the
// exact IEEE-754 decision semantics of Tree::NumericalDecision for non-NaN thresholds:
//   mode 0: go_left = (v <= threshold)
//   mode 1: go_left = !(v > threshold)
//   mode 2: go_left = !(fabs(v) > kZeroThreshold) || (v <= threshold)
//   mode 3: go_left = (fabs(v) > kZeroThreshold) && (v <= threshold)
struct alignas(16) FlatNode {
  double threshold;
  uint32_t feat_and_mode;
  int16_t left;
  int16_t right;
};
static_assert(sizeof(FlatNode) == 16, "FlatNode must be 16 bytes");

enum FlatTreeKind : uint8_t {
  kFlatConst = 0,     // 1-leaf non-linear tree: constant output at leaf_values[leaf_offset]
  kFlatSimple = 1,    // pure numerical tree where every node has mode in {0, 1}
  kFlatGeneral = 2,   // pure numerical tree with at least one mode in {2, 3} (MissingType::Zero override)
  kFlatFallback = 3,  // categorical, linear, NaN threshold, >32767 leaves, or feature >= 2^30
};

struct FlatTreeMeta {
  uint32_t node_offset;
  uint32_t leaf_offset;
  uint8_t kind;
};

struct FlatForest {
  std::vector<FlatNode, Common::AlignmentAllocator<FlatNode, kAlignedSize>> nodes;
  std::vector<double> leaf_values;
  std::vector<FlatTreeMeta> trees;
  int leaf_value_dim = 1;
  int max_tree_nodes = 0;
  int tree_block_size = 32;
  // True if any tree uses fallback (linear/categorical) or any split has |threshold| <= kZeroThreshold.
  bool needs_zero_threshold_sanitize = false;
};

// Friend of Tree (like TreeDevicePacker and FALB::TreeIO) that packs trees into FlatForest
// without widening Tree's public API.
struct TreeFlatPacker {
  static constexpr int kMaxFlatLeaves = 32767;
  static constexpr int kMaxFlatFeature = (1 << 30) - 1;

  static void Build(const std::vector<std::unique_ptr<Tree>>& models, int leaf_value_dim, FlatForest* out) {
    out->nodes.clear();
    out->leaf_values.clear();
    out->trees.clear();
    out->leaf_value_dim = std::max(1, leaf_value_dim);
    out->max_tree_nodes = 0;
    out->needs_zero_threshold_sanitize = false;
    out->trees.resize(models.size());

    // Pre-size arenas in one pass to avoid reallocations.
    size_t total_nodes = 0;
    size_t total_leaves = 0;
    const size_t dim = static_cast<size_t>(out->leaf_value_dim);
    for (const auto& tptr : models) {
      if (tptr == nullptr || tptr->is_linear_ || tptr->num_leaves_ <= 0) {
        continue;
      }
      if (tptr->num_leaves_ == 1) {
        total_leaves += dim;
      } else if (tptr->num_cat_ == 0 && tptr->num_leaves_ <= kMaxFlatLeaves) {
        total_nodes += static_cast<size_t>(tptr->num_leaves_ - 1);
        total_leaves += static_cast<size_t>(tptr->num_leaves_) * dim;
      }
    }
    const size_t max_u32 = static_cast<size_t>(std::numeric_limits<uint32_t>::max());
    out->nodes.reserve(std::min(total_nodes, max_u32));
    out->leaf_values.reserve(std::min(total_leaves, max_u32));

    for (size_t t = 0; t < models.size(); ++t) {
      FlatTreeMeta& meta = out->trees[t];
      meta.node_offset = 0;
      meta.leaf_offset = 0;
      meta.kind = kFlatFallback;

      const Tree* tree = models[t].get();
      if (tree == nullptr || tree->is_linear_ || tree->num_leaves_ <= 0) {
        continue;
      }
      if (tree->leaf_value_dim_ != out->leaf_value_dim) {
        continue;
      }
      const int num_leaves = tree->num_leaves_;
      const size_t leaf_vals_needed = static_cast<size_t>(num_leaves) * dim;
      if (out->leaf_values.size() > max_u32 - leaf_vals_needed) {
        continue;
      }
      if (dim == 1) {
        if (tree->leaf_value_.size() < static_cast<size_t>(num_leaves)) {
          continue;
        }
      } else {
        if (tree->leaf_values_vec_.size() < leaf_vals_needed) {
          continue;
        }
      }

      if (num_leaves == 1) {
        meta.leaf_offset = static_cast<uint32_t>(out->leaf_values.size());
        meta.kind = kFlatConst;
        if (dim == 1) {
          out->leaf_values.push_back(tree->leaf_value_[0]);
        } else {
          out->leaf_values.insert(out->leaf_values.end(),
                                  tree->leaf_values_vec_.data(),
                                  tree->leaf_values_vec_.data() + dim);
        }
        continue;
      }

      if (tree->num_cat_ > 0 || num_leaves > kMaxFlatLeaves) {
        continue;
      }
      const int num_nodes = num_leaves - 1;
      const size_t n_nodes = static_cast<size_t>(num_nodes);
      if (out->nodes.size() > max_u32 - n_nodes) {
        continue;
      }
      if (tree->left_child_.size() < n_nodes || tree->right_child_.size() < n_nodes ||
          tree->split_feature_.size() < n_nodes || tree->threshold_.size() < n_nodes ||
          tree->decision_type_.size() < n_nodes) {
        continue;
      }

      bool eligible = true;
      bool has_zero_override = false;
      const size_t node_start = out->nodes.size();
      out->nodes.resize(node_start + n_nodes);
      FlatNode* dst = out->nodes.data() + node_start;

      for (int j = 0; j < num_nodes; ++j) {
        const int feat = tree->split_feature_[j];
        const int lc = tree->left_child_[j];
        const int rc = tree->right_child_[j];
        const double thr = tree->threshold_[j];
        const int8_t dt = tree->decision_type_[j];

        if (feat < 0 || feat > kMaxFlatFeature || std::isnan(thr) ||
            Tree::GetDecisionType(dt, kCategoricalMask) ||
            lc < -kMaxFlatLeaves - 1 || lc >= num_nodes ||
            rc < -kMaxFlatLeaves - 1 || rc >= num_nodes) {
          eligible = false;
          break;
        }

        const uint8_t missing_type = static_cast<uint8_t>(Tree::GetMissingType(dt));
        const bool default_left = Tree::GetDecisionType(dt, kDefaultLeftMask);
        uint32_t mode = 0;
        if (missing_type == MissingType::NaN) {
          mode = default_left ? 1u : 0u;
        } else if (missing_type == MissingType::Zero) {
          if (default_left && thr >= kZeroThreshold) {
            mode = 1u;
          } else if (!default_left && thr < -kZeroThreshold) {
            mode = 0u;
          } else {
            mode = default_left ? 2u : 3u;
            has_zero_override = true;
          }
        } else {
          // MissingType::None: NaN is mapped to 0.0 and compared via 0.0 <= thr.
          mode = (0.0 <= thr) ? 1u : 0u;
        }

        dst[j].threshold = thr;
        dst[j].feat_and_mode = (static_cast<uint32_t>(feat) << 2) | mode;
        dst[j].left = static_cast<int16_t>(lc);
        dst[j].right = static_cast<int16_t>(rc);
      }

      if (!eligible) {
        out->nodes.resize(node_start);
        out->needs_zero_threshold_sanitize = true;
        continue;
      }

      for (int j = 0; j < num_nodes; ++j) {
        if (std::fabs(dst[j].threshold) <= kZeroThreshold) {
          out->needs_zero_threshold_sanitize = true;
          break;
        }
      }

      meta.node_offset = static_cast<uint32_t>(node_start);
      meta.leaf_offset = static_cast<uint32_t>(out->leaf_values.size());
      meta.kind = has_zero_override ? kFlatGeneral : kFlatSimple;
      if (dim == 1) {
        out->leaf_values.insert(out->leaf_values.end(),
                                tree->leaf_value_.data(),
                                tree->leaf_value_.data() + num_leaves);
      } else {
        out->leaf_values.insert(out->leaf_values.end(),
                                tree->leaf_values_vec_.data(),
                                tree->leaf_values_vec_.data() + leaf_vals_needed);
      }
      if (num_nodes > out->max_tree_nodes) {
        out->max_tree_nodes = num_nodes;
      }
    }

    for (size_t t = 0; t < out->trees.size(); ++t) {
      if (out->trees[t].kind == kFlatFallback) {
        out->needs_zero_threshold_sanitize = true;
        break;
      }
    }

    // Choose a tree tile size so the active tree block stays comfortably inside a 32-48 KB L1d cache.
    const int bytes_per_tree = std::max(16, out->max_tree_nodes * static_cast<int>(sizeof(FlatNode)));
    int blk = 32768 / bytes_per_tree;
    blk = std::max(4, std::min(64, blk));
    blk = (blk / 4) * 4;
    out->tree_block_size = std::max(4, blk);
  }
};

namespace FlatForestEval {

inline int TraverseSimple(const FlatNode* nodes, const double* features) {
  int idx = 0;
  do {
    const FlatNode& n = nodes[idx];
    const uint32_t fm = n.feat_and_mode;
    const double v = features[fm >> 2];
    const bool go_left = (fm & 1u) ? !(v > n.threshold) : (v <= n.threshold);
    idx = go_left ? n.left : n.right;
  } while (idx >= 0);
  return ~idx;
}

inline int TraverseGeneral(const FlatNode* nodes, const double* features) {
  int idx = 0;
  do {
    const FlatNode& n = nodes[idx];
    const uint32_t fm = n.feat_and_mode;
    const double v = features[fm >> 2];
    const uint32_t mode = fm & 3u;
    bool go_left;
    if (mode <= 1u) {
      go_left = (mode == 1u) ? !(v > n.threshold) : (v <= n.threshold);
    } else if (mode == 2u) {
      go_left = !(std::fabs(v) > kZeroThreshold) || (v <= n.threshold);
    } else {
      go_left = (std::fabs(v) > kZeroThreshold) && (v <= n.threshold);
    }
    idx = go_left ? n.left : n.right;
  } while (idx >= 0);
  return ~idx;
}

// Evaluate 4 independent kFlatSimple trees on 1 row in lockstep to expose 4x pointer-chasing ILP.
inline void TraverseSimple4Trees(const FlatNode* n0, const FlatNode* n1,
                                 const FlatNode* n2, const FlatNode* n3,
                                 const double* features,
                                 int* l0, int* l1, int* l2, int* l3) {
  int i0 = 0, i1 = 0, i2 = 0, i3 = 0;
  while ((i0 | i1 | i2 | i3) >= 0) {
    const FlatNode& a = n0[i0];
    const FlatNode& b = n1[i1];
    const FlatNode& c = n2[i2];
    const FlatNode& d = n3[i3];
    const uint32_t fa = a.feat_and_mode;
    const uint32_t fb = b.feat_and_mode;
    const uint32_t fc = c.feat_and_mode;
    const uint32_t fd = d.feat_and_mode;
    const double va = features[fa >> 2];
    const double vb = features[fb >> 2];
    const double vc = features[fc >> 2];
    const double vd = features[fd >> 2];
    i0 = ((fa & 1u) ? !(va > a.threshold) : (va <= a.threshold)) ? a.left : a.right;
    i1 = ((fb & 1u) ? !(vb > b.threshold) : (vb <= b.threshold)) ? b.left : b.right;
    i2 = ((fc & 1u) ? !(vc > c.threshold) : (vc <= c.threshold)) ? c.left : c.right;
    i3 = ((fd & 1u) ? !(vd > d.threshold) : (vd <= d.threshold)) ? d.left : d.right;
  }
  while (i0 >= 0) {
    const FlatNode& a = n0[i0];
    const uint32_t fa = a.feat_and_mode;
    const double va = features[fa >> 2];
    i0 = ((fa & 1u) ? !(va > a.threshold) : (va <= a.threshold)) ? a.left : a.right;
  }
  while (i1 >= 0) {
    const FlatNode& b = n1[i1];
    const uint32_t fb = b.feat_and_mode;
    const double vb = features[fb >> 2];
    i1 = ((fb & 1u) ? !(vb > b.threshold) : (vb <= b.threshold)) ? b.left : b.right;
  }
  while (i2 >= 0) {
    const FlatNode& c = n2[i2];
    const uint32_t fc = c.feat_and_mode;
    const double vc = features[fc >> 2];
    i2 = ((fc & 1u) ? !(vc > c.threshold) : (vc <= c.threshold)) ? c.left : c.right;
  }
  while (i3 >= 0) {
    const FlatNode& d = n3[i3];
    const uint32_t fd = d.feat_and_mode;
    const double vd = features[fd >> 2];
    i3 = ((fd & 1u) ? !(vd > d.threshold) : (vd <= d.threshold)) ? d.left : d.right;
  }
  *l0 = ~i0;
  *l1 = ~i1;
  *l2 = ~i2;
  *l3 = ~i3;
}

// Evaluate 1 kFlatSimple tree across 4 rows in lockstep (all 4 rows hit the same L1d-hot tree).
inline void TraverseSimple4Rows(const FlatNode* nodes,
                                const double* f0, const double* f1,
                                const double* f2, const double* f3,
                                int* l0, int* l1, int* l2, int* l3) {
  int i0 = 0, i1 = 0, i2 = 0, i3 = 0;
  while ((i0 | i1 | i2 | i3) >= 0) {
    const FlatNode& a = nodes[i0];
    const FlatNode& b = nodes[i1];
    const FlatNode& c = nodes[i2];
    const FlatNode& d = nodes[i3];
    const uint32_t fa = a.feat_and_mode;
    const uint32_t fb = b.feat_and_mode;
    const uint32_t fc = c.feat_and_mode;
    const uint32_t fd = d.feat_and_mode;
    const double va = f0[fa >> 2];
    const double vb = f1[fb >> 2];
    const double vc = f2[fc >> 2];
    const double vd = f3[fd >> 2];
    i0 = ((fa & 1u) ? !(va > a.threshold) : (va <= a.threshold)) ? a.left : a.right;
    i1 = ((fb & 1u) ? !(vb > b.threshold) : (vb <= b.threshold)) ? b.left : b.right;
    i2 = ((fc & 1u) ? !(vc > c.threshold) : (vc <= c.threshold)) ? c.left : c.right;
    i3 = ((fd & 1u) ? !(vd > d.threshold) : (vd <= d.threshold)) ? d.left : d.right;
  }
  while (i0 >= 0) {
    const FlatNode& a = nodes[i0];
    const uint32_t fa = a.feat_and_mode;
    const double va = f0[fa >> 2];
    i0 = ((fa & 1u) ? !(va > a.threshold) : (va <= a.threshold)) ? a.left : a.right;
  }
  while (i1 >= 0) {
    const FlatNode& b = nodes[i1];
    const uint32_t fb = b.feat_and_mode;
    const double vb = f1[fb >> 2];
    i1 = ((fb & 1u) ? !(vb > b.threshold) : (vb <= b.threshold)) ? b.left : b.right;
  }
  while (i2 >= 0) {
    const FlatNode& c = nodes[i2];
    const uint32_t fc = c.feat_and_mode;
    const double vc = f2[fc >> 2];
    i2 = ((fc & 1u) ? !(vc > c.threshold) : (vc <= c.threshold)) ? c.left : c.right;
  }
  while (i3 >= 0) {
    const FlatNode& d = nodes[i3];
    const uint32_t fd = d.feat_and_mode;
    const double vd = f3[fd >> 2];
    i3 = ((fd & 1u) ? !(vd > d.threshold) : (vd <= d.threshold)) ? d.left : d.right;
  }
  *l0 = ~i0;
  *l1 = ~i1;
  *l2 = ~i2;
  *l3 = ~i3;
}

inline double EvalScalarTree(const FlatForest& ff, const std::vector<std::unique_ptr<Tree>>& models,
                             int t, const double* features) {
  const FlatTreeMeta& meta = ff.trees[t];
  if (meta.kind == kFlatSimple) {
    const int leaf = TraverseSimple(ff.nodes.data() + meta.node_offset, features);
    return ff.leaf_values[meta.leaf_offset + leaf];
  } else if (meta.kind == kFlatConst) {
    return ff.leaf_values[meta.leaf_offset];
  } else if (meta.kind == kFlatGeneral) {
    const int leaf = TraverseGeneral(ff.nodes.data() + meta.node_offset, features);
    return ff.leaf_values[meta.leaf_offset + leaf];
  }
  return models[t]->Predict(features);
}

inline const double* EvalVectorTree(const FlatForest& ff, const std::vector<std::unique_ptr<Tree>>& models,
                                    int t, const double* features) {
  const FlatTreeMeta& meta = ff.trees[t];
  if (meta.kind == kFlatSimple) {
    const int leaf = TraverseSimple(ff.nodes.data() + meta.node_offset, features);
    return ff.leaf_values.data() + meta.leaf_offset + static_cast<size_t>(leaf) * ff.leaf_value_dim;
  } else if (meta.kind == kFlatConst) {
    return ff.leaf_values.data() + meta.leaf_offset;
  } else if (meta.kind == kFlatGeneral) {
    const int leaf = TraverseGeneral(ff.nodes.data() + meta.node_offset, features);
    return ff.leaf_values.data() + meta.leaf_offset + static_cast<size_t>(leaf) * ff.leaf_value_dim;
  }
  return models[t]->PredictVector(features);
}

inline int EvalLeafIndex(const FlatForest& ff, const std::vector<std::unique_ptr<Tree>>& models,
                         int t, const double* features) {
  const FlatTreeMeta& meta = ff.trees[t];
  if (meta.kind == kFlatSimple) {
    return TraverseSimple(ff.nodes.data() + meta.node_offset, features);
  } else if (meta.kind == kFlatConst) {
    return 0;
  } else if (meta.kind == kFlatGeneral) {
    return TraverseGeneral(ff.nodes.data() + meta.node_offset, features);
  }
  return models[t]->PredictLeafIndex(features);
}

}  // namespace FlatForestEval

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_FLAT_FOREST_HPP_
