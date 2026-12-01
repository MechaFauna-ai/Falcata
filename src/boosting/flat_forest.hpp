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

constexpr float kZeroThresholdF32 = static_cast<float>(kZeroThreshold);
static_assert(static_cast<double>(kZeroThresholdF32) == kZeroThreshold,
              "kZeroThreshold must be exactly representable in float32");

// Ultra-compact 8-byte AoS internal split node for native float32 CPU inference.
// Eight nodes fit cleanly in one 64-byte cache line with zero split-line loads.
// Eligible for kFlatSimple trees with num_leaves <= 128 and split_feature <= 32767.
// `feat_and_mode` packs `(split_feature << 1) | mode`, where mode in {0, 1}.
// `child[0]` is right child, `child[1]` is left child (indexed directly by branchless go_left in {0, 1}).
struct alignas(8) FlatNodeF32Compact {
  float threshold;
  uint16_t feat_and_mode;
  int8_t child[2];
};
static_assert(sizeof(FlatNodeF32Compact) == 8, "FlatNodeF32Compact must be 8 bytes");

// 12-byte AoS internal split node for native float32 CPU inference (supports up to 32767 leaves,
// features up to 2^30 - 1, and MissingType::Zero override modes 2 and 3).
// `feat_and_mode` packs `(split_feature << 2) | mode`, matching FlatNode.
// `child[0]` is right child, `child[1]` is left child.
struct FlatNodeF32 {
  float threshold;
  uint32_t feat_and_mode;
  int16_t child[2];
};
static_assert(sizeof(FlatNodeF32) == 12, "FlatNodeF32 must be 12 bytes");

enum FlatTreeKindF32 : uint8_t {
  kFlatF32Const = 0,    // 1-leaf non-linear tree: constant output at leaf_values[leaf_offset]
  kFlatF32Compact = 1,  // pure numerical mode in {0,1}, <=128 leaves, feat <=32767 (indexed in compact_nodes)
  kFlatF32Simple = 2,   // pure numerical mode in {0,1} (indexed in nodes)
  kFlatF32General = 3,  // pure numerical with at least one mode in {2,3} (indexed in nodes)
  kFlatF32Fallback = 4,  // unsupported tree
};

// Native float32 flat forest: thresholds are exact float32 via FloatThresholdBelow while
// leaf_values remain exact double. Every split with |threshold| <= kZeroThreshold is folded
// into an exact mode-0/1 float32 threshold so raw float32 input rows need zero sanitization.
struct FlatForestF32 {
  // Trees with kind == kFlatF32Compact index into compact_nodes via meta.node_offset.
  std::vector<FlatNodeF32Compact, Common::AlignmentAllocator<FlatNodeF32Compact, kAlignedSize>> compact_nodes;
  // Trees with kind == kFlatF32Simple or kFlatF32General index into nodes via meta.node_offset.
  std::vector<FlatNodeF32, Common::AlignmentAllocator<FlatNodeF32, kAlignedSize>> nodes;
  std::vector<double> leaf_values;
  std::vector<FlatTreeMeta> trees;
  int leaf_value_dim = 1;
  int max_tree_nodes = 0;
  int tree_block_size = 32;
  // True iff every tree in the model is representable without fallback (no categorical/linear/NaN-thr/>32767 leaves).
  bool all_trees_flat = false;
};

// Friend of Tree (like TreeDevicePacker and FALB::TreeIO) that packs trees into FlatForest
// without widening Tree's public API.
struct TreeFlatPacker {
  static constexpr int kMaxFlatLeaves = 32767;
  static constexpr int kMaxFlatFeature = (1 << 30) - 1;
  static constexpr int kMaxCompactLeaves = 128;
  static constexpr int kMaxCompactFeature = (1 << 15) - 1;

  // Exact largest IEEE-754 float <= t for any non-NaN double t:
  // for every float x (finite, subnormal, +-0.0f, +-inf),
  // static_cast<double>(x) <= t iff x <= FloatThresholdBelow(t).
  // Explicit range guards avoid C++ UB on out-of-range double -> float conversions.
  static inline float FloatThresholdBelow(double t) {
    constexpr double kMaxF32 = static_cast<double>(std::numeric_limits<float>::max());
    if (t == std::numeric_limits<double>::infinity()) {
      return std::numeric_limits<float>::infinity();
    }
    if (t >= kMaxF32) {
      return std::numeric_limits<float>::max();
    }
    if (t < -kMaxF32) {
      return -std::numeric_limits<float>::infinity();
    }
    float f = static_cast<float>(t);
    if (static_cast<double>(f) > t) {
      f = std::nextafter(f, -std::numeric_limits<float>::infinity());
    }
    return f;
  }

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
            lc < -num_leaves || lc >= num_nodes ||
            rc < -num_leaves || rc >= num_nodes) {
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

  static void BuildF32(const std::vector<std::unique_ptr<Tree>>& models, int leaf_value_dim, FlatForestF32* out) {
    auto abort_unsupported = [&]() {
      out->compact_nodes.clear();
      out->nodes.clear();
      out->leaf_values.clear();
      out->trees.clear();
      out->max_tree_nodes = 0;
      out->tree_block_size = 32;
      out->all_trees_flat = false;
    };

    out->compact_nodes.clear();
    out->nodes.clear();
    out->leaf_values.clear();
    out->trees.clear();
    out->leaf_value_dim = std::max(1, leaf_value_dim);
    out->max_tree_nodes = 0;
    out->all_trees_flat = false;

    const size_t dim = static_cast<size_t>(out->leaf_value_dim);
    const size_t max_u32 = static_cast<size_t>(std::numeric_limits<uint32_t>::max());
    const float neg_below_zero_f32 =
        std::nextafter(-kZeroThresholdF32, -std::numeric_limits<float>::infinity());

    // Fast eligibility & sizing pre-pass: abort early with zero allocations if any tree is unsupported.
    size_t total_compact_nodes = 0;
    size_t total_wide_nodes = 0;
    size_t total_leaves = 0;
    for (const auto& tptr : models) {
      const Tree* tree = tptr.get();
      if (tree == nullptr || tree->is_linear_ || tree->num_leaves_ <= 0 ||
          tree->leaf_value_dim_ != out->leaf_value_dim) {
        abort_unsupported();
        return;
      }
      const int num_leaves = tree->num_leaves_;
      const size_t leaf_vals_needed = static_cast<size_t>(num_leaves) * dim;
      if (total_leaves > max_u32 - leaf_vals_needed) {
        abort_unsupported();
        return;
      }
      if (dim == 1) {
        if (tree->leaf_value_.size() < static_cast<size_t>(num_leaves)) {
          abort_unsupported();
          return;
        }
      } else {
        if (tree->leaf_values_vec_.size() < leaf_vals_needed) {
          abort_unsupported();
          return;
        }
      }
      total_leaves += leaf_vals_needed;
      if (num_leaves == 1) {
        continue;
      }
      if (tree->num_cat_ > 0 || num_leaves > kMaxFlatLeaves) {
        abort_unsupported();
        return;
      }
      const size_t n_nodes = static_cast<size_t>(num_leaves - 1);
      if (tree->left_child_.size() < n_nodes || tree->right_child_.size() < n_nodes ||
          tree->split_feature_.size() < n_nodes || tree->threshold_.size() < n_nodes ||
          tree->decision_type_.size() < n_nodes) {
        abort_unsupported();
        return;
      }
      if (num_leaves <= kMaxCompactLeaves) {
        total_compact_nodes += n_nodes;
      } else {
        total_wide_nodes += n_nodes;
      }
    }

    out->trees.resize(models.size());
    out->compact_nodes.reserve(std::min(total_compact_nodes, max_u32));
    out->nodes.reserve(std::min(total_wide_nodes, max_u32));
    out->leaf_values.reserve(total_leaves);

    int max_tree_bytes = 0;
    std::vector<FlatNodeF32> tmp_nodes;

    for (size_t t = 0; t < models.size(); ++t) {
      const Tree* tree = models[t].get();
      FlatTreeMeta& meta = out->trees[t];
      meta.node_offset = 0;
      meta.leaf_offset = 0;
      meta.kind = kFlatF32Fallback;

      const int num_leaves = tree->num_leaves_;
      const size_t leaf_vals_needed = static_cast<size_t>(num_leaves) * dim;
      if (num_leaves == 1) {
        meta.leaf_offset = static_cast<uint32_t>(out->leaf_values.size());
        meta.kind = kFlatF32Const;
        if (dim == 1) {
          out->leaf_values.push_back(tree->leaf_value_[0]);
        } else {
          out->leaf_values.insert(out->leaf_values.end(),
                                  tree->leaf_values_vec_.data(),
                                  tree->leaf_values_vec_.data() + dim);
        }
        continue;
      }

      const int num_nodes = num_leaves - 1;
      const size_t n_nodes = static_cast<size_t>(num_nodes);
      bool can_compact = (num_leaves <= kMaxCompactLeaves);
      bool has_zero_override = false;
      tmp_nodes.resize(n_nodes);

      for (int j = 0; j < num_nodes; ++j) {
        const int feat = tree->split_feature_[j];
        const int lc = tree->left_child_[j];
        const int rc = tree->right_child_[j];
        const double thr = tree->threshold_[j];
        const int8_t dt = tree->decision_type_[j];

        if (feat < 0 || feat > kMaxFlatFeature || std::isnan(thr) ||
            Tree::GetDecisionType(dt, kCategoricalMask) ||
            lc < -num_leaves || lc >= num_nodes ||
            rc < -num_leaves || rc >= num_nodes) {
          abort_unsupported();
          return;
        }
        if (feat > kMaxCompactFeature) {
          can_compact = false;
        }

        const uint8_t missing_type = static_cast<uint8_t>(Tree::GetMissingType(dt));
        const bool default_left = Tree::GetDecisionType(dt, kDefaultLeftMask);
        float thr_f32 = 0.0f;
        uint32_t mode = 0;

        if (std::fabs(thr) <= kZeroThreshold) {
          // Reference double path sanitizes |x| <= kZeroThresholdF32 to 0.0 before NumericalDecision.
          // Folding sanitization directly into the float32 threshold eliminates any input scan/copy:
          //   x < -kZeroThresholdF32 -> always left
          //   |x| <= kZeroThresholdF32 -> zero_left
          //   x > +kZeroThresholdF32 -> always right
          //   NaN -> nan_left
          const bool zero_left = (missing_type == MissingType::Zero) ? default_left : (0.0 <= thr);
          const bool nan_left = (missing_type == MissingType::None) ? (0.0 <= thr) : default_left;
          thr_f32 = zero_left ? kZeroThresholdF32 : neg_below_zero_f32;
          mode = nan_left ? 1u : 0u;
        } else {
          thr_f32 = FloatThresholdBelow(thr);
          if (missing_type == MissingType::NaN) {
            mode = default_left ? 1u : 0u;
          } else if (missing_type == MissingType::Zero) {
            if (default_left && thr > kZeroThreshold) {
              mode = 1u;
            } else if (!default_left && thr < -kZeroThreshold) {
              mode = 0u;
            } else {
              mode = default_left ? 2u : 3u;
              has_zero_override = true;
              can_compact = false;
            }
          } else {
            // MissingType::None: NaN is mapped to 0.0 and compared via 0.0 <= thr.
            mode = (0.0 <= thr) ? 1u : 0u;
          }
        }

        tmp_nodes[j].threshold = thr_f32;
        tmp_nodes[j].feat_and_mode = (static_cast<uint32_t>(feat) << 2) | mode;
        tmp_nodes[j].child[0] = static_cast<int16_t>(rc);
        tmp_nodes[j].child[1] = static_cast<int16_t>(lc);
      }

      if (can_compact) {
        if (out->compact_nodes.size() > max_u32 - n_nodes) {
          abort_unsupported();
          return;
        }
        const size_t node_start = out->compact_nodes.size();
        out->compact_nodes.resize(node_start + n_nodes);
        FlatNodeF32Compact* dst = out->compact_nodes.data() + node_start;
        for (int j = 0; j < num_nodes; ++j) {
          const FlatNodeF32& src = tmp_nodes[j];
          const uint32_t feat = src.feat_and_mode >> 2;
          const uint32_t mode = src.feat_and_mode & 1u;
          dst[j].threshold = src.threshold;
          dst[j].feat_and_mode = static_cast<uint16_t>((feat << 1) | mode);
          dst[j].child[0] = static_cast<int8_t>(src.child[0]);
          dst[j].child[1] = static_cast<int8_t>(src.child[1]);
        }
        meta.node_offset = static_cast<uint32_t>(node_start);
        meta.kind = kFlatF32Compact;
        max_tree_bytes = std::max(max_tree_bytes, num_nodes * static_cast<int>(sizeof(FlatNodeF32Compact)));
      } else {
        if (out->nodes.size() > max_u32 - n_nodes) {
          abort_unsupported();
          return;
        }
        const size_t node_start = out->nodes.size();
        out->nodes.insert(out->nodes.end(), tmp_nodes.begin(), tmp_nodes.end());
        meta.node_offset = static_cast<uint32_t>(node_start);
        meta.kind = has_zero_override ? kFlatF32General : kFlatF32Simple;
        max_tree_bytes = std::max(max_tree_bytes, num_nodes * static_cast<int>(sizeof(FlatNodeF32)));
      }

      meta.leaf_offset = static_cast<uint32_t>(out->leaf_values.size());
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

    // Choose a tree tile size so the active tree block stays comfortably inside a 32-48 KB L1d cache.
    const int bytes_per_tree = std::max(8, max_tree_bytes);
    int blk = 32768 / bytes_per_tree;
    blk = std::max(4, std::min(64, blk));
    blk = (blk / 4) * 4;
    out->tree_block_size = std::max(4, blk);
    out->all_trees_flat = true;
  }
};

#ifndef FALCATA_FLAT_ALWAYS_INLINE
#if defined(__GNUC__) || defined(__clang__)
#define FALCATA_FLAT_ALWAYS_INLINE __attribute__((always_inline)) inline
#elif defined(_MSC_VER)
#define FALCATA_FLAT_ALWAYS_INLINE __forceinline
#else
#define FALCATA_FLAT_ALWAYS_INLINE inline
#endif
#endif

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

template <typename NodeT>
struct FlatNodeF32Traits {
  static constexpr int kModeShift = 2;
};

template <>
struct FlatNodeF32Traits<FlatNodeF32Compact> {
  static constexpr int kModeShift = 1;
};

// Branchless single step for a simple float32 node (mode in {0, 1}, non-NaN threshold):
//   mode 0 -> (v <= thr)       [NaN -> 0]
//   mode 1 -> !(v > thr)       [NaN -> 1]
// Exact IEEE-754 identity: (v <= thr) | ((fm & 1u) & isnan(v)) — zero data-dependent branches.
template <typename NodeT>
FALCATA_FLAT_ALWAYS_INLINE int StepSimpleF32(const NodeT* nodes, const float* features, int idx) {
  constexpr int kShift = FlatNodeF32Traits<NodeT>::kModeShift;
  const NodeT& n = nodes[idx];
  const uint32_t fm = n.feat_and_mode;
  const float v = features[fm >> kShift];
  const uint32_t go_left = static_cast<uint32_t>(v <= n.threshold) |
                           ((fm & 1u) & static_cast<uint32_t>(std::isnan(v)));
  return n.child[go_left];
}

// Clamped branchless step: if idx < 0 (already at leaf), safely speculates on nodes[0] and keeps idx unchanged.
template <typename NodeT>
FALCATA_FLAT_ALWAYS_INLINE int StepSimpleF32Clamped(const NodeT* nodes, const float* features, int idx) {
  const int safe_idx = (idx >= 0) ? idx : 0;
  const int next = StepSimpleF32(nodes, features, safe_idx);
  return (idx >= 0) ? next : idx;
}

template <typename NodeT>
FALCATA_FLAT_ALWAYS_INLINE int TraverseSimpleF32(const NodeT* nodes, const float* features) {
  int idx = 0;
  do {
    idx = StepSimpleF32(nodes, features, idx);
  } while (idx >= 0);
  return ~idx;
}

FALCATA_FLAT_ALWAYS_INLINE int TraverseGeneralF32(const FlatNodeF32* nodes, const float* features) {
  int idx = 0;
  do {
    const FlatNodeF32& n = nodes[idx];
    const uint32_t fm = n.feat_and_mode;
    const float v = features[fm >> 2];
    const uint32_t mode = fm & 3u;
    uint32_t go_left;
    if (mode <= 1u) {
      go_left = static_cast<uint32_t>(v <= n.threshold) |
                (mode & static_cast<uint32_t>(std::isnan(v)));
    } else if (mode == 2u) {
      go_left = static_cast<uint32_t>(!(std::fabs(v) > kZeroThresholdF32) || (v <= n.threshold));
    } else {
      go_left = static_cast<uint32_t>((std::fabs(v) > kZeroThresholdF32) && (v <= n.threshold));
    }
    idx = n.child[go_left];
  } while (idx >= 0);
  return ~idx;
}

// Branchless 4-tree lockstep traversal on 1 float32 row: maintains full 4x ILP through unbalanced depths
// with zero data-dependent branches and zero drain-loop code bloat.
template <typename NodeT>
FALCATA_FLAT_ALWAYS_INLINE void TraverseSimpleF32_4Trees(const NodeT* n0, const NodeT* n1,
                                                         const NodeT* n2, const NodeT* n3,
                                                         const float* features,
                                                         int* l0, int* l1, int* l2, int* l3) {
  int i0 = StepSimpleF32(n0, features, 0);
  int i1 = StepSimpleF32(n1, features, 0);
  int i2 = StepSimpleF32(n2, features, 0);
  int i3 = StepSimpleF32(n3, features, 0);
  while ((i0 & i1 & i2 & i3) >= 0) {
    i0 = StepSimpleF32Clamped(n0, features, i0);
    i1 = StepSimpleF32Clamped(n1, features, i1);
    i2 = StepSimpleF32Clamped(n2, features, i2);
    i3 = StepSimpleF32Clamped(n3, features, i3);
  }
  *l0 = ~i0;
  *l1 = ~i1;
  *l2 = ~i2;
  *l3 = ~i3;
}

// Branchless 4-row lockstep traversal on 1 L1d-hot float32 tree: maintains full 4x ILP through unbalanced depths.
template <typename NodeT>
FALCATA_FLAT_ALWAYS_INLINE void TraverseSimpleF32_4Rows(const NodeT* nodes,
                                                        const float* f0, const float* f1,
                                                        const float* f2, const float* f3,
                                                        int* l0, int* l1, int* l2, int* l3) {
  int i0 = StepSimpleF32(nodes, f0, 0);
  int i1 = StepSimpleF32(nodes, f1, 0);
  int i2 = StepSimpleF32(nodes, f2, 0);
  int i3 = StepSimpleF32(nodes, f3, 0);
  while ((i0 & i1 & i2 & i3) >= 0) {
    i0 = StepSimpleF32Clamped(nodes, f0, i0);
    i1 = StepSimpleF32Clamped(nodes, f1, i1);
    i2 = StepSimpleF32Clamped(nodes, f2, i2);
    i3 = StepSimpleF32Clamped(nodes, f3, i3);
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

inline double EvalScalarTreeF32(const FlatForestF32& ff, int t, const float* features) {
  const FlatTreeMeta& meta = ff.trees[t];
  if (meta.kind == kFlatF32Compact) {
    const int leaf = TraverseSimpleF32(ff.compact_nodes.data() + meta.node_offset, features);
    return ff.leaf_values[meta.leaf_offset + leaf];
  } else if (meta.kind == kFlatF32Simple) {
    const int leaf = TraverseSimpleF32(ff.nodes.data() + meta.node_offset, features);
    return ff.leaf_values[meta.leaf_offset + leaf];
  } else if (meta.kind == kFlatF32Const) {
    return ff.leaf_values[meta.leaf_offset];
  } else {
    const int leaf = TraverseGeneralF32(ff.nodes.data() + meta.node_offset, features);
    return ff.leaf_values[meta.leaf_offset + leaf];
  }
}

inline const double* EvalVectorTreeF32(const FlatForestF32& ff, int t, const float* features) {
  const FlatTreeMeta& meta = ff.trees[t];
  if (meta.kind == kFlatF32Compact) {
    const int leaf = TraverseSimpleF32(ff.compact_nodes.data() + meta.node_offset, features);
    return ff.leaf_values.data() + meta.leaf_offset + static_cast<size_t>(leaf) * ff.leaf_value_dim;
  } else if (meta.kind == kFlatF32Simple) {
    const int leaf = TraverseSimpleF32(ff.nodes.data() + meta.node_offset, features);
    return ff.leaf_values.data() + meta.leaf_offset + static_cast<size_t>(leaf) * ff.leaf_value_dim;
  } else if (meta.kind == kFlatF32Const) {
    return ff.leaf_values.data() + meta.leaf_offset;
  } else {
    const int leaf = TraverseGeneralF32(ff.nodes.data() + meta.node_offset, features);
    return ff.leaf_values.data() + meta.leaf_offset + static_cast<size_t>(leaf) * ff.leaf_value_dim;
  }
}

}  // namespace FlatForestEval

#undef FALCATA_FLAT_ALWAYS_INLINE

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_FLAT_FOREST_HPP_
