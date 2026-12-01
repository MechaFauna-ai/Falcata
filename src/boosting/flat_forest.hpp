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
#include <type_traits>
#include <vector>

namespace Falcata {

// Compact 16-byte AoS internal split node for CPU inference.
// Four nodes fit cleanly inside one 64-byte cache line with no split-line loads.
//
// `payload` holds:
//   - modes 0..3 (numerical): IEEE-754 double threshold bits (read via std::memcpy)
//   - mode 4 (inline categorical): 64-bit bitmask directly (trimmed word_count <= 2)
//   - mode 5 (multi-word categorical): word_begin (low 32 bits) | (word_count << 32)
//
// `feat_and_mode` packs `(split_feature << 3) | mode`, where `mode` encodes the
// exact IEEE-754 decision semantics of Tree::NumericalDecision and Tree::CategoricalDecision:
//   mode 0: numerical, go_left = (v <= threshold)
//   mode 1: numerical, go_left = !(v > threshold)
//   mode 2: numerical, go_left = !(fabs(v) > kZeroThreshold) || (v <= threshold)
//   mode 3: numerical, go_left = (fabs(v) > kZeroThreshold) && (v <= threshold)
//   mode 4: categorical inline 64-bit bitset stored in `payload`
//   mode 5: categorical multi-word bitset stored in `cat_words[word_begin .. word_begin + word_count)`
//
// `children[0]` is right_child and `children[1]` is left_child, enabling branchless
// `idx = n.children[go_left]` indexing on x86-64 (`movswl 0xc(%reg, %go, 2)`).
struct alignas(16) FlatNode {
  uint64_t payload;
  uint32_t feat_and_mode;
  int16_t children[2];
};
static_assert(sizeof(FlatNode) == 16, "FlatNode must be 16 bytes");
static_assert(std::is_trivially_copyable<FlatNode>::value, "FlatNode must be trivially copyable");

// Compact 16-byte CSR descriptor for one leaf of a linear tree.
struct alignas(16) FlatLinearLeaf {
  double bias;          // Tree::leaf_const_[leaf]
  uint32_t term_begin;  // inclusive index into FlatForest::linear_feature / linear_coeff
  uint32_t term_end;    // exclusive index into FlatForest::linear_feature / linear_coeff
};
static_assert(sizeof(FlatLinearLeaf) == 16, "FlatLinearLeaf must be 16 bytes");
static_assert(std::is_trivially_copyable<FlatLinearLeaf>::value, "FlatLinearLeaf must be trivially copyable");

enum FlatTreeKind : uint8_t {
  kFlatConst = 0,          // 1-leaf tree with constant output at leaf_values[leaf_offset]
  kFlatSimple = 1,         // pure numerical non-linear tree where every node has mode in {0, 1}
  kFlatGeneral = 2,        // pure numerical non-linear tree with at least one mode in {2, 3}
  kFlatCatInline = 3,      // non-linear tree with mode in {0, 1, 4} (inline 64-bit cat masks only)
  kFlatCatMulti = 4,       // non-linear tree with mode in {0, 1, 5} (all cat splits in cat_words)
  kFlatCatGeneral = 5,     // non-linear tree with mode in {0..5} (zero override + categorical)
  kFlatLinearSimple = 6,   // linear tree whose internal splits all have mode in {0, 1}
  kFlatLinearGeneral = 7,  // linear tree whose internal splits have mode in {0..5}
  kFlatFallback = 8,       // NaN threshold, >32767 leaves, feature >= 2^29, 1-leaf non-empty linear, or malformed
};

struct FlatTreeMeta {
  uint32_t node_offset;
  uint32_t leaf_offset;
  uint32_t linear_offset;
  uint8_t kind;
};

struct FlatForest {
  std::vector<FlatNode, Common::AlignmentAllocator<FlatNode, kAlignedSize>> nodes;
  std::vector<double> leaf_values;
  std::vector<uint32_t> cat_words;
  std::vector<FlatLinearLeaf, Common::AlignmentAllocator<FlatLinearLeaf, kAlignedSize>> linear_leaves;
  std::vector<uint32_t> linear_feature;
  std::vector<double> linear_coeff;
  std::vector<FlatTreeMeta> trees;
  int leaf_value_dim = 1;
  int max_tree_nodes = 0;
  int max_linear_feature = -1;
  int tree_block_size = 32;
  // True if any tree uses fallback, has a linear leaf with active terms, has any split with
  // MissingType::Zero, or has a numerical split with |threshold| <= kZeroThreshold.
  bool needs_zero_threshold_sanitize = false;
};

// Friend of Tree (like TreeDevicePacker and FALB::TreeIO) that packs trees into FlatForest
// without widening Tree's public API.
struct TreeFlatPacker {
  static constexpr int kMaxFlatLeaves = 32767;
  static constexpr int kMaxFlatFeature = (1 << 29) - 1;

  static inline uint64_t DoubleToBits(double v) {
    uint64_t bits;
    std::memcpy(&bits, &v, sizeof(double));
    return bits;
  }

  static inline uint64_t PackCatSpan(uint32_t word_begin, uint32_t word_count) {
    return static_cast<uint64_t>(word_begin) | (static_cast<uint64_t>(word_count) << 32);
  }

  static void Build(const std::vector<std::unique_ptr<Tree>>& models, int leaf_value_dim, FlatForest* out) {
    out->nodes.clear();
    out->leaf_values.clear();
    out->cat_words.clear();
    out->linear_leaves.clear();
    out->linear_feature.clear();
    out->linear_coeff.clear();
    out->trees.clear();
    out->leaf_value_dim = std::max(1, leaf_value_dim);
    out->max_tree_nodes = 0;
    out->max_linear_feature = -1;
    out->needs_zero_threshold_sanitize = false;
    out->trees.resize(models.size());

    // Pre-size arenas in one pass to avoid reallocations.
    size_t total_nodes = 0;
    size_t total_leaves = 0;
    size_t total_cat_words = 0;
    size_t total_linear_leaves = 0;
    size_t total_linear_terms = 0;
    const size_t dim = static_cast<size_t>(out->leaf_value_dim);
    for (const auto& tptr : models) {
      if (tptr == nullptr || tptr->num_leaves_ <= 0 || tptr->leaf_value_dim_ != out->leaf_value_dim) {
        continue;
      }
      if (tptr->is_linear_ && dim != 1) {
        continue;
      }
      if (tptr->num_leaves_ == 1) {
        if (!tptr->is_linear_ ||
            (tptr->leaf_features_.size() >= 1 && tptr->leaf_features_[0].empty())) {
          total_leaves += dim;
        }
      } else if (tptr->num_leaves_ <= kMaxFlatLeaves) {
        total_nodes += static_cast<size_t>(tptr->num_leaves_ - 1);
        total_leaves += static_cast<size_t>(tptr->num_leaves_) * dim;
        if (tptr->num_cat_ > 0) {
          total_cat_words += tptr->cat_threshold_.size();
        }
        if (tptr->is_linear_) {
          total_linear_leaves += static_cast<size_t>(tptr->num_leaves_);
          const size_t lf_sz = std::min(static_cast<size_t>(tptr->num_leaves_), tptr->leaf_features_.size());
          for (size_t l = 0; l < lf_sz; ++l) {
            total_linear_terms += tptr->leaf_features_[l].size();
          }
        }
      }
    }
    const size_t max_u32 = static_cast<size_t>(std::numeric_limits<uint32_t>::max());
    out->nodes.reserve(std::min(total_nodes, max_u32));
    out->leaf_values.reserve(std::min(total_leaves, max_u32));
    out->cat_words.reserve(std::min(total_cat_words, max_u32));
    out->linear_leaves.reserve(std::min(total_linear_leaves, max_u32));
    out->linear_feature.reserve(std::min(total_linear_terms, max_u32));
    out->linear_coeff.reserve(std::min(total_linear_terms, max_u32));

    int max_tree_bytes = 16;

    for (size_t t = 0; t < models.size(); ++t) {
      FlatTreeMeta& meta = out->trees[t];
      meta.node_offset = 0;
      meta.leaf_offset = 0;
      meta.linear_offset = 0;
      meta.kind = kFlatFallback;

      const Tree* tree = models[t].get();
      if (tree == nullptr || tree->num_leaves_ <= 0) {
        continue;
      }
      if (tree->leaf_value_dim_ != out->leaf_value_dim) {
        continue;
      }
      const bool is_linear = tree->is_linear_;
      if (is_linear && dim != 1) {
        continue;
      }

      const int num_leaves = tree->num_leaves_;
      const size_t n_leaves = static_cast<size_t>(num_leaves);
      const size_t leaf_vals_needed = n_leaves * dim;
      if (out->leaf_values.size() > max_u32 - leaf_vals_needed) {
        continue;
      }
      if (dim == 1) {
        if (tree->leaf_value_.size() < n_leaves) {
          continue;
        }
      } else {
        if (tree->leaf_values_vec_.size() < leaf_vals_needed) {
          continue;
        }
      }
      if (is_linear) {
        if (tree->leaf_const_.size() < n_leaves ||
            tree->leaf_features_.size() < n_leaves ||
            tree->leaf_coeff_.size() < n_leaves) {
          continue;
        }
      }

      if (num_leaves == 1) {
        if (is_linear) {
          // 1-leaf linear tree with no linear terms always evaluates to leaf_const_[0].
          // 1-leaf linear tree with non-empty linear terms stays on kFlatFallback.
          if (!tree->leaf_features_[0].empty()) {
            continue;
          }
          meta.leaf_offset = static_cast<uint32_t>(out->leaf_values.size());
          meta.kind = kFlatConst;
          out->leaf_values.push_back(tree->leaf_const_[0]);
        } else {
          meta.leaf_offset = static_cast<uint32_t>(out->leaf_values.size());
          meta.kind = kFlatConst;
          if (dim == 1) {
            out->leaf_values.push_back(tree->leaf_value_[0]);
          } else {
            out->leaf_values.insert(out->leaf_values.end(),
                                    tree->leaf_values_vec_.data(),
                                    tree->leaf_values_vec_.data() + dim);
          }
        }
        continue;
      }

      if (num_leaves > kMaxFlatLeaves) {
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

      size_t tree_linear_terms = 0;
      if (is_linear) {
        if (out->linear_leaves.size() > max_u32 - n_leaves) {
          continue;
        }
        bool linear_ok = true;
        for (int l = 0; l < num_leaves; ++l) {
          const auto& feats = tree->leaf_features_[l];
          const auto& coeffs = tree->leaf_coeff_[l];
          if (coeffs.size() < feats.size()) {
            linear_ok = false;
            break;
          }
          for (int f : feats) {
            if (f < 0) {
              linear_ok = false;
              break;
            }
          }
          if (!linear_ok) {
            break;
          }
          if (feats.size() > max_u32 - tree_linear_terms) {
            linear_ok = false;
            break;
          }
          tree_linear_terms += feats.size();
        }
        if (!linear_ok || out->linear_feature.size() > max_u32 - tree_linear_terms) {
          continue;
        }
      }

      bool eligible = true;
      bool has_zero_override = false;
      bool has_cat = false;
      bool has_multiword_cat = false;
      bool tree_needs_sanitize = false;
      const size_t node_start = out->nodes.size();
      const size_t cat_word_start = out->cat_words.size();
      out->nodes.resize(node_start + n_nodes);
      FlatNode* dst = out->nodes.data() + node_start;

      for (int j = 0; j < num_nodes; ++j) {
        const int feat = tree->split_feature_[j];
        const int lc = tree->left_child_[j];
        const int rc = tree->right_child_[j];
        const double thr = tree->threshold_[j];
        const int8_t dt = tree->decision_type_[j];

        if (feat < 0 || feat > kMaxFlatFeature ||
            lc < -num_leaves || lc >= num_nodes ||
            rc < -num_leaves || rc >= num_nodes) {
          eligible = false;
          break;
        }

        const uint8_t missing_type = static_cast<uint8_t>(Tree::GetMissingType(dt));
        if (missing_type == MissingType::Zero) {
          tree_needs_sanitize = true;
        }

        const bool is_cat = Tree::GetDecisionType(dt, kCategoricalMask);
        if (is_cat) {
          if (tree->num_cat_ <= 0 || std::isnan(thr) ||
              thr < 0.0 || thr >= static_cast<double>(std::numeric_limits<int>::max())) {
            eligible = false;
            break;
          }
          const int cat_idx = static_cast<int>(thr);
          if (static_cast<size_t>(cat_idx) + 1 >= tree->cat_boundaries_.size()) {
            eligible = false;
            break;
          }
          const int b_start = tree->cat_boundaries_[cat_idx];
          const int b_end = tree->cat_boundaries_[cat_idx + 1];
          if (b_start < 0 || b_end < b_start ||
              static_cast<size_t>(b_end) > tree->cat_threshold_.size()) {
            eligible = false;
            break;
          }
          uint32_t trimmed = static_cast<uint32_t>(b_end - b_start);
          while (trimmed > 0 && tree->cat_threshold_[b_start + trimmed - 1] == 0u) {
            --trimmed;
          }
          if (trimmed <= 2u) {
            uint64_t mask = 0ULL;
            if (trimmed >= 1u) {
              mask |= static_cast<uint64_t>(tree->cat_threshold_[b_start]);
            }
            if (trimmed == 2u) {
              mask |= (static_cast<uint64_t>(tree->cat_threshold_[b_start + 1]) << 32);
            }
            dst[j].payload = mask;
            dst[j].feat_and_mode = (static_cast<uint32_t>(feat) << 3) | 4u;
          } else {
            if (out->cat_words.size() > max_u32 - trimmed) {
              eligible = false;
              break;
            }
            const uint32_t w_begin = static_cast<uint32_t>(out->cat_words.size());
            out->cat_words.insert(out->cat_words.end(),
                                  tree->cat_threshold_.data() + b_start,
                                  tree->cat_threshold_.data() + b_start + trimmed);
            dst[j].payload = PackCatSpan(w_begin, trimmed);
            dst[j].feat_and_mode = (static_cast<uint32_t>(feat) << 3) | 5u;
            has_multiword_cat = true;
          }
          has_cat = true;
        } else {
          if (std::isnan(thr)) {
            eligible = false;
            break;
          }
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
          if (std::fabs(thr) <= kZeroThreshold) {
            tree_needs_sanitize = true;
          }
          dst[j].payload = DoubleToBits(thr);
          dst[j].feat_and_mode = (static_cast<uint32_t>(feat) << 3) | mode;
        }

        dst[j].children[0] = static_cast<int16_t>(rc);
        dst[j].children[1] = static_cast<int16_t>(lc);
      }

      if (!eligible) {
        out->nodes.resize(node_start);
        out->cat_words.resize(cat_word_start);
        out->needs_zero_threshold_sanitize = true;
        continue;
      }

      // For non-linear multi-word categorical trees without zero overrides, promote any
      // inline mode-4 nodes in this tree to mode-5 (cat_words) so TraverseCatMulti runs
      // 100% branchlessly with only two node formats (numerical mode 0/1 vs cat_words mode 5).
      if (!is_linear && has_multiword_cat && !has_zero_override) {
        for (int j = 0; j < num_nodes; ++j) {
          if ((dst[j].feat_and_mode & 7u) == 4u) {
            const uint64_t mask = dst[j].payload;
            const uint32_t lo = static_cast<uint32_t>(mask);
            const uint32_t hi = static_cast<uint32_t>(mask >> 32);
            const uint32_t wc = (hi != 0u) ? 2u : ((lo != 0u) ? 1u : 0u);
            if (wc == 0u) {
              dst[j].payload = PackCatSpan(0u, 0u);
            } else {
              if (out->cat_words.size() > max_u32 - wc) {
                eligible = false;
                break;
              }
              const uint32_t w_begin = static_cast<uint32_t>(out->cat_words.size());
              out->cat_words.push_back(lo);
              if (wc == 2u) {
                out->cat_words.push_back(hi);
              }
              dst[j].payload = PackCatSpan(w_begin, wc);
            }
            dst[j].feat_and_mode = (dst[j].feat_and_mode & ~7u) | 5u;
          }
        }
        if (!eligible) {
          out->nodes.resize(node_start);
          out->cat_words.resize(cat_word_start);
          out->needs_zero_threshold_sanitize = true;
          continue;
        }
      }

      meta.node_offset = static_cast<uint32_t>(node_start);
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

      if (is_linear) {
        meta.linear_offset = static_cast<uint32_t>(out->linear_leaves.size());
        for (int l = 0; l < num_leaves; ++l) {
          const uint32_t term_begin = static_cast<uint32_t>(out->linear_feature.size());
          const auto& feats = tree->leaf_features_[l];
          const auto& coeffs = tree->leaf_coeff_[l];
          const size_t k = feats.size();
          for (size_t i = 0; i < k; ++i) {
            out->linear_feature.push_back(static_cast<uint32_t>(feats[i]));
            out->linear_coeff.push_back(coeffs[i]);
            if (feats[i] > out->max_linear_feature) {
              out->max_linear_feature = feats[i];
            }
          }
          const uint32_t term_end = static_cast<uint32_t>(out->linear_feature.size());
          out->linear_leaves.push_back(FlatLinearLeaf{tree->leaf_const_[l], term_begin, term_end});
        }
        if (tree_linear_terms > 0) {
          tree_needs_sanitize = true;
        }
        meta.kind = (has_cat || has_zero_override) ? kFlatLinearGeneral : kFlatLinearSimple;
      } else if (has_cat) {
        if (has_zero_override) {
          meta.kind = kFlatCatGeneral;
        } else if (has_multiword_cat) {
          meta.kind = kFlatCatMulti;
        } else {
          meta.kind = kFlatCatInline;
        }
      } else {
        meta.kind = has_zero_override ? kFlatGeneral : kFlatSimple;
      }

      if (tree_needs_sanitize) {
        out->needs_zero_threshold_sanitize = true;
      }
      if (num_nodes > out->max_tree_nodes) {
        out->max_tree_nodes = num_nodes;
      }
      const size_t cat_bytes = (out->cat_words.size() - cat_word_start) * sizeof(uint32_t);
      const size_t lin_bytes = is_linear
          ? n_leaves * sizeof(FlatLinearLeaf) + tree_linear_terms * (sizeof(uint32_t) + sizeof(double))
          : 0;
      const size_t t_bytes = n_nodes * sizeof(FlatNode) + cat_bytes + lin_bytes;
      if (t_bytes > static_cast<size_t>(max_tree_bytes)) {
        max_tree_bytes = static_cast<int>(std::min<size_t>(t_bytes, 65536u));
      }
    }

    for (size_t t = 0; t < out->trees.size(); ++t) {
      if (out->trees[t].kind == kFlatFallback) {
        out->needs_zero_threshold_sanitize = true;
        break;
      }
    }

    // Choose a tree tile size so the active tree block stays comfortably inside a 32-48 KB L1d cache.
    int blk = 32768 / std::max(16, max_tree_bytes);
    blk = std::max(4, std::min(64, blk));
    blk = (blk / 4) * 4;
    out->tree_block_size = std::max(4, blk);
  }
};

namespace FlatForestEval {

inline double BitsToDouble(uint64_t bits) {
  double v;
  std::memcpy(&v, &bits, sizeof(double));
  return v;
}

inline bool IsCatInlineCompatible(uint8_t kind) {
  return kind == kFlatSimple || kind == kFlatCatInline;
}

inline bool IsCatMultiCompatible(uint8_t kind) {
  return kind == kFlatSimple || kind == kFlatCatMulti;
}

inline bool IsCatGeneralCompatible(uint8_t kind) {
  return kind == kFlatSimple || kind == kFlatGeneral || kind == kFlatCatInline ||
         kind == kFlatCatMulti || kind == kFlatCatGeneral;
}

inline bool IsSimpleTraverseKind(uint8_t kind) {
  return kind == kFlatSimple || kind == kFlatLinearSimple;
}

inline bool IsCatInlineTraverseKind(uint8_t kind) {
  return kind == kFlatSimple || kind == kFlatCatInline || kind == kFlatLinearSimple;
}

inline bool IsCatMultiTraverseKind(uint8_t kind) {
  return kind == kFlatSimple || kind == kFlatCatMulti || kind == kFlatLinearSimple;
}

inline bool IsCatGeneralTraverseKind(uint8_t kind) {
  return kind == kFlatSimple || kind == kFlatGeneral || kind == kFlatCatInline ||
         kind == kFlatCatMulti || kind == kFlatCatGeneral ||
         kind == kFlatLinearSimple || kind == kFlatLinearGeneral;
}

// Branchless numerical decision for modes {0, 1}:
//   mode 0: (v <= thr)
//   mode 1: !(v > thr)
// Since (v <= thr) implies !(v > thr) in IEEE-754, le | (ngt & (fm & 1u)) is exact with zero branches.
inline uint32_t EvalNodeSimple(const FlatNode& n, uint32_t fm, double v) {
  const double thr = BitsToDouble(n.payload);
  const uint32_t le = static_cast<uint32_t>(v <= thr);
  const uint32_t ngt = static_cast<uint32_t>(!(v > thr));
  return le | (ngt & (fm & 1u));
}

// Numerical decision for modes {0, 1, 2, 3}.
inline uint32_t EvalNodeGeneral(const FlatNode& n, uint32_t fm, double v) {
  const double thr = BitsToDouble(n.payload);
  const uint32_t le = static_cast<uint32_t>(v <= thr);
  const uint32_t ngt = static_cast<uint32_t>(!(v > thr));
  const uint32_t mode = fm & 3u;
  const uint32_t simple_go = le | (ngt & mode);
  if (mode <= 1u) {
    return simple_go;
  }
  const uint32_t nonzero = static_cast<uint32_t>(std::fabs(v) > kZeroThreshold);
  return (mode == 2u) ? ((nonzero ^ 1u) | le) : (nonzero & le);
}

// Decision for modes {0, 1, 4} (numerical + inline 64-bit categorical).
// Avoids XMM<->GPR bit-mask round-trips; left/right selection remains branchless via children[go_left].
inline uint32_t EvalNodeCatInline(const FlatNode& n, uint32_t fm, double v) {
  if (fm & 4u) {
    if (v > -1.0 && v < 64.0) {
      const uint32_t cat = static_cast<uint32_t>(static_cast<int>(v));
      return static_cast<uint32_t>((n.payload >> cat) & 1ULL);
    }
    return 0u;
  }
  return EvalNodeSimple(n, fm, v);
}

// Decision for modes {0, 1, 5} (numerical + multi-word categorical in cat_words).
// Uses fast predictable range/word checks so cat_words[w_begin + word] issues immediately
// without extra critical-path masking, while children[go_left] keeps left/right branchless.
inline uint32_t EvalNodeCatMulti(const FlatNode& n, uint32_t fm, double v, const uint32_t* cat_words) {
  if (fm & 4u) {
    if (v > -1.0 && v <= static_cast<double>(std::numeric_limits<int>::max())) {
      const uint32_t cat = static_cast<uint32_t>(static_cast<int>(v));
      const uint32_t word = cat >> 5;
      const uint32_t w_begin = static_cast<uint32_t>(n.payload);
      const uint32_t w_count = static_cast<uint32_t>(n.payload >> 32);
      if (word < w_count) {
        return (cat_words[w_begin + word] >> (cat & 31u)) & 1u;
      }
    }
    return 0u;
  }
  return EvalNodeSimple(n, fm, v);
}

// General decision supporting all modes {0..5}.
inline uint32_t EvalNodeCatGeneral(const FlatNode& n, uint32_t fm, double v, const uint32_t* cat_words) {
  const uint32_t mode = fm & 7u;
  if (mode <= 1u) {
    return EvalNodeSimple(n, fm, v);
  }
  if (mode == 4u) {
    if (v > -1.0 && v < 64.0) {
      const uint32_t cat = static_cast<uint32_t>(static_cast<int>(v));
      return static_cast<uint32_t>((n.payload >> cat) & 1ULL);
    }
    return 0u;
  }
  if (mode == 5u) {
    if (v > -1.0 && v <= static_cast<double>(std::numeric_limits<int>::max())) {
      const uint32_t cat = static_cast<uint32_t>(static_cast<int>(v));
      const uint32_t word = cat >> 5;
      const uint32_t w_begin = static_cast<uint32_t>(n.payload);
      const uint32_t w_count = static_cast<uint32_t>(n.payload >> 32);
      if (word < w_count) {
        return (cat_words[w_begin + word] >> (cat & 31u)) & 1u;
      }
    }
    return 0u;
  }
  const double thr = BitsToDouble(n.payload);
  const uint32_t le = static_cast<uint32_t>(v <= thr);
  const uint32_t nonzero = static_cast<uint32_t>(std::fabs(v) > kZeroThreshold);
  return (mode == 2u) ? ((nonzero ^ 1u) | le) : (nonzero & le);
}

inline int TraverseSimple(const FlatNode* nodes, const double* features) {
  int idx = 0;
  do {
    const FlatNode& n = nodes[idx];
    const uint32_t fm = n.feat_and_mode;
    idx = n.children[EvalNodeSimple(n, fm, features[fm >> 3])];
  } while (idx >= 0);
  return ~idx;
}

inline int TraverseGeneral(const FlatNode* nodes, const double* features) {
  int idx = 0;
  do {
    const FlatNode& n = nodes[idx];
    const uint32_t fm = n.feat_and_mode;
    idx = n.children[EvalNodeGeneral(n, fm, features[fm >> 3])];
  } while (idx >= 0);
  return ~idx;
}

inline int TraverseCatInline(const FlatNode* nodes, const double* features) {
  int idx = 0;
  do {
    const FlatNode& n = nodes[idx];
    const uint32_t fm = n.feat_and_mode;
    idx = n.children[EvalNodeCatInline(n, fm, features[fm >> 3])];
  } while (idx >= 0);
  return ~idx;
}

inline int TraverseCatMulti(const FlatNode* nodes, const uint32_t* cat_words, const double* features) {
  int idx = 0;
  do {
    const FlatNode& n = nodes[idx];
    const uint32_t fm = n.feat_and_mode;
    idx = n.children[EvalNodeCatMulti(n, fm, features[fm >> 3], cat_words)];
  } while (idx >= 0);
  return ~idx;
}

inline int TraverseCatGeneral(const FlatNode* nodes, const uint32_t* cat_words, const double* features) {
  int idx = 0;
  do {
    const FlatNode& n = nodes[idx];
    const uint32_t fm = n.feat_and_mode;
    idx = n.children[EvalNodeCatGeneral(n, fm, features[fm >> 3], cat_words)];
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
    const double va = features[fa >> 3];
    const double vb = features[fb >> 3];
    const double vc = features[fc >> 3];
    const double vd = features[fd >> 3];
    i0 = a.children[EvalNodeSimple(a, fa, va)];
    i1 = b.children[EvalNodeSimple(b, fb, vb)];
    i2 = c.children[EvalNodeSimple(c, fc, vc)];
    i3 = d.children[EvalNodeSimple(d, fd, vd)];
  }
  while (i0 >= 0) {
    const FlatNode& a = n0[i0];
    const uint32_t fa = a.feat_and_mode;
    i0 = a.children[EvalNodeSimple(a, fa, features[fa >> 3])];
  }
  while (i1 >= 0) {
    const FlatNode& b = n1[i1];
    const uint32_t fb = b.feat_and_mode;
    i1 = b.children[EvalNodeSimple(b, fb, features[fb >> 3])];
  }
  while (i2 >= 0) {
    const FlatNode& c = n2[i2];
    const uint32_t fc = c.feat_and_mode;
    i2 = c.children[EvalNodeSimple(c, fc, features[fc >> 3])];
  }
  while (i3 >= 0) {
    const FlatNode& d = n3[i3];
    const uint32_t fd = d.feat_and_mode;
    i3 = d.children[EvalNodeSimple(d, fd, features[fd >> 3])];
  }
  *l0 = ~i0;
  *l1 = ~i1;
  *l2 = ~i2;
  *l3 = ~i3;
}

// Evaluate 4 inline-categorical (or simple) trees on 1 row in lockstep.
inline void TraverseCatInline4Trees(const FlatNode* n0, const FlatNode* n1,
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
    const double va = features[fa >> 3];
    const double vb = features[fb >> 3];
    const double vc = features[fc >> 3];
    const double vd = features[fd >> 3];
    i0 = a.children[EvalNodeCatInline(a, fa, va)];
    i1 = b.children[EvalNodeCatInline(b, fb, vb)];
    i2 = c.children[EvalNodeCatInline(c, fc, vc)];
    i3 = d.children[EvalNodeCatInline(d, fd, vd)];
  }
  while (i0 >= 0) {
    const FlatNode& a = n0[i0];
    const uint32_t fa = a.feat_and_mode;
    i0 = a.children[EvalNodeCatInline(a, fa, features[fa >> 3])];
  }
  while (i1 >= 0) {
    const FlatNode& b = n1[i1];
    const uint32_t fb = b.feat_and_mode;
    i1 = b.children[EvalNodeCatInline(b, fb, features[fb >> 3])];
  }
  while (i2 >= 0) {
    const FlatNode& c = n2[i2];
    const uint32_t fc = c.feat_and_mode;
    i2 = c.children[EvalNodeCatInline(c, fc, features[fc >> 3])];
  }
  while (i3 >= 0) {
    const FlatNode& d = n3[i3];
    const uint32_t fd = d.feat_and_mode;
    i3 = d.children[EvalNodeCatInline(d, fd, features[fd >> 3])];
  }
  *l0 = ~i0;
  *l1 = ~i1;
  *l2 = ~i2;
  *l3 = ~i3;
}

// Evaluate 4 multi-word categorical (or simple) trees on 1 row in lockstep.
inline void TraverseCatMulti4Trees(const FlatNode* n0, const FlatNode* n1,
                                   const FlatNode* n2, const FlatNode* n3,
                                   const uint32_t* cat_words,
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
    const double va = features[fa >> 3];
    const double vb = features[fb >> 3];
    const double vc = features[fc >> 3];
    const double vd = features[fd >> 3];
    i0 = a.children[EvalNodeCatMulti(a, fa, va, cat_words)];
    i1 = b.children[EvalNodeCatMulti(b, fb, vb, cat_words)];
    i2 = c.children[EvalNodeCatMulti(c, fc, vc, cat_words)];
    i3 = d.children[EvalNodeCatMulti(d, fd, vd, cat_words)];
  }
  while (i0 >= 0) {
    const FlatNode& a = n0[i0];
    const uint32_t fa = a.feat_and_mode;
    i0 = a.children[EvalNodeCatMulti(a, fa, features[fa >> 3], cat_words)];
  }
  while (i1 >= 0) {
    const FlatNode& b = n1[i1];
    const uint32_t fb = b.feat_and_mode;
    i1 = b.children[EvalNodeCatMulti(b, fb, features[fb >> 3], cat_words)];
  }
  while (i2 >= 0) {
    const FlatNode& c = n2[i2];
    const uint32_t fc = c.feat_and_mode;
    i2 = c.children[EvalNodeCatMulti(c, fc, features[fc >> 3], cat_words)];
  }
  while (i3 >= 0) {
    const FlatNode& d = n3[i3];
    const uint32_t fd = d.feat_and_mode;
    i3 = d.children[EvalNodeCatMulti(d, fd, features[fd >> 3], cat_words)];
  }
  *l0 = ~i0;
  *l1 = ~i1;
  *l2 = ~i2;
  *l3 = ~i3;
}

// Evaluate 4 general/categorical trees on 1 row in lockstep.
inline void TraverseCatGeneral4Trees(const FlatNode* n0, const FlatNode* n1,
                                     const FlatNode* n2, const FlatNode* n3,
                                     const uint32_t* cat_words,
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
    const double va = features[fa >> 3];
    const double vb = features[fb >> 3];
    const double vc = features[fc >> 3];
    const double vd = features[fd >> 3];
    i0 = a.children[EvalNodeCatGeneral(a, fa, va, cat_words)];
    i1 = b.children[EvalNodeCatGeneral(b, fb, vb, cat_words)];
    i2 = c.children[EvalNodeCatGeneral(c, fc, vc, cat_words)];
    i3 = d.children[EvalNodeCatGeneral(d, fd, vd, cat_words)];
  }
  while (i0 >= 0) {
    const FlatNode& a = n0[i0];
    const uint32_t fa = a.feat_and_mode;
    i0 = a.children[EvalNodeCatGeneral(a, fa, features[fa >> 3], cat_words)];
  }
  while (i1 >= 0) {
    const FlatNode& b = n1[i1];
    const uint32_t fb = b.feat_and_mode;
    i1 = b.children[EvalNodeCatGeneral(b, fb, features[fb >> 3], cat_words)];
  }
  while (i2 >= 0) {
    const FlatNode& c = n2[i2];
    const uint32_t fc = c.feat_and_mode;
    i2 = c.children[EvalNodeCatGeneral(c, fc, features[fc >> 3], cat_words)];
  }
  while (i3 >= 0) {
    const FlatNode& d = n3[i3];
    const uint32_t fd = d.feat_and_mode;
    i3 = d.children[EvalNodeCatGeneral(d, fd, features[fd >> 3], cat_words)];
  }
  *l0 = ~i0;
  *l1 = ~i1;
  *l2 = ~i2;
  *l3 = ~i3;
}

// Evaluate 1 kFlatSimple tree across 4 rows in lockstep (100% branchless inner loop).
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
    const double va = f0[fa >> 3];
    const double vb = f1[fb >> 3];
    const double vc = f2[fc >> 3];
    const double vd = f3[fd >> 3];
    i0 = a.children[EvalNodeSimple(a, fa, va)];
    i1 = b.children[EvalNodeSimple(b, fb, vb)];
    i2 = c.children[EvalNodeSimple(c, fc, vc)];
    i3 = d.children[EvalNodeSimple(d, fd, vd)];
  }
  while (i0 >= 0) {
    const FlatNode& a = nodes[i0];
    const uint32_t fa = a.feat_and_mode;
    i0 = a.children[EvalNodeSimple(a, fa, f0[fa >> 3])];
  }
  while (i1 >= 0) {
    const FlatNode& b = nodes[i1];
    const uint32_t fb = b.feat_and_mode;
    i1 = b.children[EvalNodeSimple(b, fb, f1[fb >> 3])];
  }
  while (i2 >= 0) {
    const FlatNode& c = nodes[i2];
    const uint32_t fc = c.feat_and_mode;
    i2 = c.children[EvalNodeSimple(c, fc, f2[fc >> 3])];
  }
  while (i3 >= 0) {
    const FlatNode& d = nodes[i3];
    const uint32_t fd = d.feat_and_mode;
    i3 = d.children[EvalNodeSimple(d, fd, f3[fd >> 3])];
  }
  *l0 = ~i0;
  *l1 = ~i1;
  *l2 = ~i2;
  *l3 = ~i3;
}

// Evaluate 1 kFlatGeneral tree across 4 rows in lockstep.
inline void TraverseGeneral4Rows(const FlatNode* nodes,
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
    const double va = f0[fa >> 3];
    const double vb = f1[fb >> 3];
    const double vc = f2[fc >> 3];
    const double vd = f3[fd >> 3];
    i0 = a.children[EvalNodeGeneral(a, fa, va)];
    i1 = b.children[EvalNodeGeneral(b, fb, vb)];
    i2 = c.children[EvalNodeGeneral(c, fc, vc)];
    i3 = d.children[EvalNodeGeneral(d, fd, vd)];
  }
  while (i0 >= 0) {
    const FlatNode& a = nodes[i0];
    const uint32_t fa = a.feat_and_mode;
    i0 = a.children[EvalNodeGeneral(a, fa, f0[fa >> 3])];
  }
  while (i1 >= 0) {
    const FlatNode& b = nodes[i1];
    const uint32_t fb = b.feat_and_mode;
    i1 = b.children[EvalNodeGeneral(b, fb, f1[fb >> 3])];
  }
  while (i2 >= 0) {
    const FlatNode& c = nodes[i2];
    const uint32_t fc = c.feat_and_mode;
    i2 = c.children[EvalNodeGeneral(c, fc, f2[fc >> 3])];
  }
  while (i3 >= 0) {
    const FlatNode& d = nodes[i3];
    const uint32_t fd = d.feat_and_mode;
    i3 = d.children[EvalNodeGeneral(d, fd, f3[fd >> 3])];
  }
  *l0 = ~i0;
  *l1 = ~i1;
  *l2 = ~i2;
  *l3 = ~i3;
}

// Evaluate 1 kFlatCatInline tree across 4 rows in lockstep (zero cat_words access).
#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#endif
inline void TraverseCatInline4Rows(const FlatNode* nodes,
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
    const double va = f0[fa >> 3];
    const double vb = f1[fb >> 3];
    const double vc = f2[fc >> 3];
    const double vd = f3[fd >> 3];
    i0 = a.children[EvalNodeCatInline(a, fa, va)];
    i1 = b.children[EvalNodeCatInline(b, fb, vb)];
    i2 = c.children[EvalNodeCatInline(c, fc, vc)];
    i3 = d.children[EvalNodeCatInline(d, fd, vd)];
  }
  while (i0 >= 0) {
    const FlatNode& a = nodes[i0];
    const uint32_t fa = a.feat_and_mode;
    i0 = a.children[EvalNodeCatInline(a, fa, f0[fa >> 3])];
  }
  while (i1 >= 0) {
    const FlatNode& b = nodes[i1];
    const uint32_t fb = b.feat_and_mode;
    i1 = b.children[EvalNodeCatInline(b, fb, f1[fb >> 3])];
  }
  while (i2 >= 0) {
    const FlatNode& c = nodes[i2];
    const uint32_t fc = c.feat_and_mode;
    i2 = c.children[EvalNodeCatInline(c, fc, f2[fc >> 3])];
  }
  while (i3 >= 0) {
    const FlatNode& d = nodes[i3];
    const uint32_t fd = d.feat_and_mode;
    i3 = d.children[EvalNodeCatInline(d, fd, f3[fd >> 3])];
  }
  *l0 = ~i0;
  *l1 = ~i1;
  *l2 = ~i2;
  *l3 = ~i3;
}

// Evaluate 1 kFlatCatMulti tree across 4 rows in lockstep.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#endif
inline void TraverseCatMulti4Rows(const FlatNode* nodes, const uint32_t* cat_words,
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
    const double va = f0[fa >> 3];
    const double vb = f1[fb >> 3];
    const double vc = f2[fc >> 3];
    const double vd = f3[fd >> 3];
    i0 = a.children[EvalNodeCatMulti(a, fa, va, cat_words)];
    i1 = b.children[EvalNodeCatMulti(b, fb, vb, cat_words)];
    i2 = c.children[EvalNodeCatMulti(c, fc, vc, cat_words)];
    i3 = d.children[EvalNodeCatMulti(d, fd, vd, cat_words)];
  }
  while (i0 >= 0) {
    const FlatNode& a = nodes[i0];
    const uint32_t fa = a.feat_and_mode;
    i0 = a.children[EvalNodeCatMulti(a, fa, f0[fa >> 3], cat_words)];
  }
  while (i1 >= 0) {
    const FlatNode& b = nodes[i1];
    const uint32_t fb = b.feat_and_mode;
    i1 = b.children[EvalNodeCatMulti(b, fb, f1[fb >> 3], cat_words)];
  }
  while (i2 >= 0) {
    const FlatNode& c = nodes[i2];
    const uint32_t fc = c.feat_and_mode;
    i2 = c.children[EvalNodeCatMulti(c, fc, f2[fc >> 3], cat_words)];
  }
  while (i3 >= 0) {
    const FlatNode& d = nodes[i3];
    const uint32_t fd = d.feat_and_mode;
    i3 = d.children[EvalNodeCatMulti(d, fd, f3[fd >> 3], cat_words)];
  }
  *l0 = ~i0;
  *l1 = ~i1;
  *l2 = ~i2;
  *l3 = ~i3;
}

// Evaluate 1 kFlatCatGeneral / kFlatLinearGeneral tree across 4 rows in lockstep.
inline void TraverseCatGeneral4Rows(const FlatNode* nodes, const uint32_t* cat_words,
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
    const double va = f0[fa >> 3];
    const double vb = f1[fb >> 3];
    const double vc = f2[fc >> 3];
    const double vd = f3[fd >> 3];
    i0 = a.children[EvalNodeCatGeneral(a, fa, va, cat_words)];
    i1 = b.children[EvalNodeCatGeneral(b, fb, vb, cat_words)];
    i2 = c.children[EvalNodeCatGeneral(c, fc, vc, cat_words)];
    i3 = d.children[EvalNodeCatGeneral(d, fd, vd, cat_words)];
  }
  while (i0 >= 0) {
    const FlatNode& a = nodes[i0];
    const uint32_t fa = a.feat_and_mode;
    i0 = a.children[EvalNodeCatGeneral(a, fa, f0[fa >> 3], cat_words)];
  }
  while (i1 >= 0) {
    const FlatNode& b = nodes[i1];
    const uint32_t fb = b.feat_and_mode;
    i1 = b.children[EvalNodeCatGeneral(b, fb, f1[fb >> 3], cat_words)];
  }
  while (i2 >= 0) {
    const FlatNode& c = nodes[i2];
    const uint32_t fc = c.feat_and_mode;
    i2 = c.children[EvalNodeCatGeneral(c, fc, f2[fc >> 3], cat_words)];
  }
  while (i3 >= 0) {
    const FlatNode& d = nodes[i3];
    const uint32_t fd = d.feat_and_mode;
    i3 = d.children[EvalNodeCatGeneral(d, fd, f3[fd >> 3], cat_words)];
  }
  *l0 = ~i0;
  *l1 = ~i1;
  *l2 = ~i2;
  *l3 = ~i3;
}

// Exact match to Tree::Predict linear leaf evaluation (ascending stored term order,
// separate mul/add under -ffp-contract=off, float-finiteness guard falling back to LeafOutput).
inline double EvalLinearLeaf(const FlatLinearLeaf& lf,
                             const uint32_t* linear_feature,
                             const double* linear_coeff,
                             double fallback_val,
                             const double* features) {
  double out = lf.bias;
  const uint32_t end = lf.term_end;
  for (uint32_t i = lf.term_begin; i < end; ++i) {
    const double v = features[linear_feature[i]];
    if (!std::isfinite(static_cast<float>(v))) {
      return fallback_val;
    }
    out += linear_coeff[i] * v;
  }
  return out;
}

// Fast linear leaf evaluation when caller has already verified std::isfinite(static_cast<float>(v))
// for every feature in [0, ff.max_linear_feature] on this row. 100% bit-identical to EvalLinearLeaf.
inline double EvalLinearLeafFinite(const FlatLinearLeaf& lf,
                                   const uint32_t* linear_feature,
                                   const double* linear_coeff,
                                   const double* features) {
  double out = lf.bias;
  const uint32_t end = lf.term_end;
  for (uint32_t i = lf.term_begin; i < end; ++i) {
    out += linear_coeff[i] * features[linear_feature[i]];
  }
  return out;
}

inline double EvalScalarTree(const FlatForest& ff, const std::vector<std::unique_ptr<Tree>>& models,
                             int t, const double* features) {
  const FlatTreeMeta& meta = ff.trees[t];
  switch (meta.kind) {
    case kFlatSimple: {
      const int leaf = TraverseSimple(ff.nodes.data() + meta.node_offset, features);
      return ff.leaf_values[meta.leaf_offset + leaf];
    }
    case kFlatConst:
      return ff.leaf_values[meta.leaf_offset];
    case kFlatCatInline: {
      const int leaf = TraverseCatInline(ff.nodes.data() + meta.node_offset, features);
      return ff.leaf_values[meta.leaf_offset + leaf];
    }
    case kFlatCatMulti: {
      const int leaf = TraverseCatMulti(ff.nodes.data() + meta.node_offset, ff.cat_words.data(), features);
      return ff.leaf_values[meta.leaf_offset + leaf];
    }
    case kFlatCatGeneral: {
      const int leaf = TraverseCatGeneral(ff.nodes.data() + meta.node_offset, ff.cat_words.data(), features);
      return ff.leaf_values[meta.leaf_offset + leaf];
    }
    case kFlatGeneral: {
      const int leaf = TraverseGeneral(ff.nodes.data() + meta.node_offset, features);
      return ff.leaf_values[meta.leaf_offset + leaf];
    }
    case kFlatLinearSimple: {
      const int leaf = TraverseSimple(ff.nodes.data() + meta.node_offset, features);
      return EvalLinearLeaf(ff.linear_leaves[meta.linear_offset + leaf],
                            ff.linear_feature.data(), ff.linear_coeff.data(),
                            ff.leaf_values[meta.leaf_offset + leaf], features);
    }
    case kFlatLinearGeneral: {
      const int leaf = TraverseCatGeneral(ff.nodes.data() + meta.node_offset, ff.cat_words.data(), features);
      return EvalLinearLeaf(ff.linear_leaves[meta.linear_offset + leaf],
                            ff.linear_feature.data(), ff.linear_coeff.data(),
                            ff.leaf_values[meta.leaf_offset + leaf], features);
    }
    default:
      return models[t]->Predict(features);
  }
}

inline const double* EvalVectorTree(const FlatForest& ff, const std::vector<std::unique_ptr<Tree>>& models,
                                    int t, const double* features) {
  const FlatTreeMeta& meta = ff.trees[t];
  switch (meta.kind) {
    case kFlatSimple: {
      const int leaf = TraverseSimple(ff.nodes.data() + meta.node_offset, features);
      return ff.leaf_values.data() + meta.leaf_offset + static_cast<size_t>(leaf) * ff.leaf_value_dim;
    }
    case kFlatConst:
      return ff.leaf_values.data() + meta.leaf_offset;
    case kFlatCatInline: {
      const int leaf = TraverseCatInline(ff.nodes.data() + meta.node_offset, features);
      return ff.leaf_values.data() + meta.leaf_offset + static_cast<size_t>(leaf) * ff.leaf_value_dim;
    }
    case kFlatCatMulti: {
      const int leaf = TraverseCatMulti(ff.nodes.data() + meta.node_offset, ff.cat_words.data(), features);
      return ff.leaf_values.data() + meta.leaf_offset + static_cast<size_t>(leaf) * ff.leaf_value_dim;
    }
    case kFlatCatGeneral: {
      const int leaf = TraverseCatGeneral(ff.nodes.data() + meta.node_offset, ff.cat_words.data(), features);
      return ff.leaf_values.data() + meta.leaf_offset + static_cast<size_t>(leaf) * ff.leaf_value_dim;
    }
    case kFlatGeneral: {
      const int leaf = TraverseGeneral(ff.nodes.data() + meta.node_offset, features);
      return ff.leaf_values.data() + meta.leaf_offset + static_cast<size_t>(leaf) * ff.leaf_value_dim;
    }
    default:
      return models[t]->PredictVector(features);
  }
}

inline int EvalLeafIndex(const FlatForest& ff, const std::vector<std::unique_ptr<Tree>>& models,
                         int t, const double* features) {
  const FlatTreeMeta& meta = ff.trees[t];
  switch (meta.kind) {
    case kFlatSimple:
    case kFlatLinearSimple:
      return TraverseSimple(ff.nodes.data() + meta.node_offset, features);
    case kFlatConst:
      return 0;
    case kFlatCatInline:
      return TraverseCatInline(ff.nodes.data() + meta.node_offset, features);
    case kFlatCatMulti:
      return TraverseCatMulti(ff.nodes.data() + meta.node_offset, ff.cat_words.data(), features);
    case kFlatCatGeneral:
    case kFlatLinearGeneral:
      return TraverseCatGeneral(ff.nodes.data() + meta.node_offset, ff.cat_words.data(), features);
    case kFlatGeneral:
      return TraverseGeneral(ff.nodes.data() + meta.node_offset, features);
    default:
      return models[t]->PredictLeafIndex(features);
  }
}

}  // namespace FlatForestEval

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_FLAT_FOREST_HPP_
