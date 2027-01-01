/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 *
 * FALB binary model serialization (M1 core: structure, dictionary thresholds,
 * f64 leaves, categoricals; stats/diagnostics behind flags).
 *
 * The model metadata block -- objective, num_class, feature names/infos,
 * average_output, params -- is stored VERBATIM as its existing text form. It
 * is well under 1% of a real model's bytes (the 657 MB numerai reference is
 * ~40M ASCII numbers in the TREES), and reusing the text serializer for it
 * means the "exact predict-semantics set" the roadmap enumerates cannot drift
 * from what the text path produces. All the size and load-time value is in the
 * tree arrays, which are binary structure-of-arrays here.
 */
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Falcata/utils/zlib_codec.hpp>

#include "falb.h"
#include "gbdt.h"

namespace Falcata {

namespace FALB {

/*! \brief direct access to Tree's arrays for both serialization directions. */
struct TreeIO {
  static int NumLeaves(const Tree& t) { return t.num_leaves_; }
  static int NumCat(const Tree& t) { return t.num_cat_; }
  static int NumOblique(const Tree& t) { return t.num_oblique_; }
  static const std::vector<int>& ObliqueBoundaries(const Tree& t) { return t.oblique_boundaries_; }
  static const std::vector<int>& ObliqueFeatures(const Tree& t) { return t.oblique_features_; }
  static const std::vector<double>& ObliqueWeights(const Tree& t) { return t.oblique_weights_; }
  static const std::vector<double>& ObliqueImputes(const Tree& t) { return t.oblique_imputes_; }
  static bool IsLinear(const Tree& t) { return t.is_linear_; }
  static const std::vector<double>& LeafConst(const Tree& t) { return t.leaf_const_; }
  static const std::vector<std::vector<int>>& LeafFeatures(const Tree& t) { return t.leaf_features_; }
  static const std::vector<std::vector<double>>& LeafCoeffs(const Tree& t) { return t.leaf_coeff_; }
  static double Shrinkage(const Tree& t) { return t.shrinkage_; }
  static int MaxDepth(const Tree& t) { return t.max_depth_; }

  static const std::vector<int>& SplitFeature(const Tree& t) { return t.split_feature_; }
  static const std::vector<double>& Threshold(const Tree& t) { return t.threshold_; }
  static const std::vector<int8_t>& DecisionType(const Tree& t) { return t.decision_type_; }
  static const std::vector<int>& LeftChild(const Tree& t) { return t.left_child_; }
  static const std::vector<int>& RightChild(const Tree& t) { return t.right_child_; }
  static int LeafValueDim(const Tree& t) { return t.leaf_value_dim_; }
  static const std::vector<double>& LeafValues(const Tree& t) {
    return t.leaf_value_dim_ == 1 ? t.leaf_value_ : t.leaf_values_vec_;
  }
  static const std::vector<int>& CatBoundaries(const Tree& t) { return t.cat_boundaries_; }
  static const std::vector<uint32_t>& CatThreshold(const Tree& t) { return t.cat_threshold_; }
  static const std::vector<float>& SplitGain(const Tree& t) { return t.split_gain_; }
  static const std::vector<double>& InternalValue(const Tree& t) { return t.internal_value_; }
  static const std::vector<double>& InternalWeight(const Tree& t) { return t.internal_weight_; }
  static const std::vector<int>& InternalCount(const Tree& t) { return t.internal_count_; }
  static const std::vector<double>& LeafWeight(const Tree& t) { return t.leaf_weight_; }
  static const std::vector<double>& LeafVar(const Tree& t) { return t.leaf_var_; }
  static bool HasLeafVar(const Tree& t) { return t.has_leaf_var(); }
  static const std::vector<int>& LeafCount(const Tree& t) { return t.leaf_count_; }

  /*! \brief build an empty tree shell sized for `num_leaves`; the loader then
   *  fills the arrays. Uses DeferredHostStorageTag(0) to avoid allocating and
   *  zero-filling 17 vectors that SetStructure/SetStats/SetDiagnostics replace. */
  static std::unique_ptr<Tree> MakeShell(int num_leaves, int num_cat,
                                         bool is_linear, int leaf_value_dim) {
    auto tree = std::unique_ptr<Tree>(
        new Tree(std::max(num_leaves, 2), false, is_linear, leaf_value_dim,
                 Tree::DeferredHostStorageTag{}, 0));
    tree->num_leaves_ = num_leaves;
    tree->num_cat_ = num_cat;
    return tree;
  }

  static void SetStructure(Tree* t, std::vector<int>&& split_feature,
                           std::vector<double>&& threshold,
                           std::vector<int8_t>&& decision_type,
                           std::vector<int>&& left_child,
                           std::vector<int>&& right_child,
                           std::vector<double>&& leaf_values,
                           int leaf_value_dim, double shrinkage, int max_depth) {
    t->split_feature_ = std::move(split_feature);
    t->threshold_ = std::move(threshold);
    t->decision_type_ = std::move(decision_type);
    t->left_child_ = std::move(left_child);
    t->right_child_ = std::move(right_child);
    t->leaf_value_dim_ = leaf_value_dim;
    if (leaf_value_dim == 1) {
      t->leaf_value_ = std::move(leaf_values);
      t->leaf_values_vec_.clear();
    } else {
      t->leaf_values_vec_ = std::move(leaf_values);
      t->leaf_value_.resize(t->num_leaves_);
      for (int leaf = 0; leaf < t->num_leaves_; ++leaf) {
        t->leaf_value_[leaf] =
            t->leaf_values_vec_[static_cast<size_t>(leaf) * leaf_value_dim];
      }
    }
    t->shrinkage_ = shrinkage;
    t->max_depth_ = max_depth;
  }

  static void SetCategorical(Tree* t, std::vector<int>&& cat_boundaries,
                             std::vector<uint32_t>&& cat_threshold) {
    t->cat_boundaries_ = std::move(cat_boundaries);
    t->cat_threshold_ = std::move(cat_threshold);
    // the *_inner_ arrays are the training-time (inner feature index) mirrors;
    // a deserialized predict-only tree uses the real-feature ones, exactly as
    // the text loader leaves them.
    t->cat_boundaries_inner_ = t->cat_boundaries_;
    t->cat_threshold_inner_ = t->cat_threshold_;
  }

  static void SetOblique(Tree* t, int num_oblique,
                         std::vector<int>&& oblique_boundaries,
                         std::vector<int>&& oblique_features,
                         std::vector<double>&& oblique_weights,
                         std::vector<double>&& oblique_imputes) {
    t->num_oblique_ = num_oblique;
    t->oblique_boundaries_ = std::move(oblique_boundaries);
    t->oblique_features_ = std::move(oblique_features);
    t->oblique_weights_ = std::move(oblique_weights);
    t->oblique_imputes_ = std::move(oblique_imputes);
    t->RebuildObliqueNodeMap();
  }

  static void SetLinear(Tree* t,
                        std::vector<double>&& leaf_const,
                        std::vector<std::vector<int>>&& leaf_features,
                        std::vector<std::vector<double>>&& leaf_coeffs) {
    t->is_linear_ = true;
    t->leaf_const_ = std::move(leaf_const);
    t->leaf_features_ = std::move(leaf_features);
    // Match Tree(const char*, size_t*) and Tree::Clone: leave inner indices empty so
    // HasLinearMetadata() stays true without mis-indexing pruned Datasets.
    t->leaf_features_inner_.assign(t->leaf_features_.size(), std::vector<int>());
    t->leaf_coeff_ = std::move(leaf_coeffs);
  }

  static void SetStats(Tree* t, std::vector<double>&& leaf_weight,
                       std::vector<int>&& leaf_count,
                       std::vector<double>&& internal_weight,
                       std::vector<int>&& internal_count) {
    t->leaf_weight_ = std::move(leaf_weight);
    t->leaf_count_ = std::move(leaf_count);
    t->internal_weight_ = std::move(internal_weight);
    t->internal_count_ = std::move(internal_count);
  }

  static void SetDiagnostics(Tree* t, std::vector<float>&& split_gain,
                             std::vector<double>&& internal_value) {
    t->split_gain_ = std::move(split_gain);
    t->internal_value_ = std::move(internal_value);
  }

  static void SetLeafVar(Tree* t, std::vector<double>&& leaf_var) {
    t->leaf_var_ = std::move(leaf_var);
  }

  /*! \brief text-loaded trees leave these sized-but-zero; match that so a
   *  FALB-loaded tree behaves identically when a section was omitted.
   *
   *  leaf_depth_ and leaf_parent_ are deliberately left EMPTY, exactly as the
   *  text constructor leaves them. They are lazily derived: RecomputeMaxDepth()
   *  only calls RecomputeLeafDepths() when leaf_depth_ is empty, so pre-filling
   *  it with zeros makes max_depth_ come out 0. TreeSHAP then sizes its path
   *  buffer as max_depth_ + 1 == 1 and writes a real, deeper path past the end
   *  -- silent heap corruption on any pred_contrib call. max_depth_ is set to
   *  -1 for the same reason: the value is recomputed, never trusted. */
  static void ZeroFillMissing(Tree* t) {
    const int n_node = t->num_leaves_ - 1;
    if (t->split_gain_.empty()) t->split_gain_.resize(n_node, 0.0f);
    if (t->internal_value_.empty()) t->internal_value_.resize(n_node, 0.0);
    if (t->internal_weight_.empty()) t->internal_weight_.resize(n_node, 0.0);
    if (t->internal_count_.empty()) t->internal_count_.resize(n_node, 0);
    if (t->leaf_weight_.empty()) t->leaf_weight_.resize(t->num_leaves_, 0.0);
    if (t->leaf_count_.empty()) t->leaf_count_.resize(t->num_leaves_, 0);
    // The Tree(max_leaves, ...) constructor SIZES leaf_depth_/leaf_parent_
    // (tree.cpp: leaf_depth_.resize(max_leaves_)), but the text loader leaves
    // them empty and everything downstream derives them lazily. Clearing them
    // is what makes RecomputeMaxDepth() actually recompute: it only calls
    // RecomputeLeafDepths() when leaf_depth_ is EMPTY, so a pre-sized array of
    // zeros yields max_depth_ == 0, and TreeSHAP then allocates a path buffer
    // of max_depth_+1 == 1 entries and writes a real, deeper path past its end
    // -- nondeterministic heap corruption on pred_contrib.
    t->leaf_depth_.clear();
    t->leaf_parent_.clear();
    t->max_depth_ = -1;
  }
};

namespace {

/*! \brief number of internal nodes a tree of `num_leaves` leaves has. */
inline size_t NodeCount(int num_leaves) {
  return static_cast<size_t>(std::max(0, num_leaves - 1));
}

/*! \brief per-feature dictionary of the distinct thresholds occurring in the
 *  trees. See docs/design/binary-model-format-plan.md §3.1: bin bounds are NOT
 *  in the model (feature_infos is only [min:max]), so the format carries its
 *  own codebook. Entries are the trees' own doubles copied verbatim, which
 *  makes the encoding exact by construction -- no grid to fall off, hence no
 *  whole-model raw-f64 fallback for refit or text-edited models. */
// Orders NaN after every number, all NaNs alike. std::less<double> is not a
// strict weak ordering once a NaN threshold is present (every comparison with
// it is false), which would break the sort/unique/lower_bound below and merge
// NaN with an unrelated value: a model with a NaN threshold -- it loads from
// text, where the split simply sends every value right -- would predict
// differently after a FALB round trip. Finite values keep their order, so the
// bytes of ordinary models are unchanged.
struct ThresholdLess {
  bool operator()(double a, double b) const {
    if (std::isnan(a)) return false;
    if (std::isnan(b)) return true;
    return a < b;
  }
};

struct ThresholdEquiv {
  bool operator()(double a, double b) const {
    if (std::isnan(a)) return std::isnan(b);
    return a == b;
  }
};

class ThresholdDictionary {
 public:
  void Build(const std::vector<std::unique_ptr<Tree>>& models, int start,
             int end, int num_features) {
    num_slots_ = num_features >= 0 ? static_cast<size_t>(num_features) + 1 : 0;
    std::vector<size_t> counts(num_slots_, 0);
    size_t total_raw = 0;
    for (int i = start; i < end; ++i) {
      const Tree& t = *models[i];
      const auto& feats = TreeIO::SplitFeature(t);
      const auto& thr = TreeIO::Threshold(t);
      const auto& dtype = TreeIO::DecisionType(t);
      const size_t n_node = NodeCount(TreeIO::NumLeaves(t));
      const size_t limit = std::min({n_node, feats.size(), thr.size(), dtype.size()});
      for (size_t n = 0; n < limit; ++n) {
        // categorical nodes store a cat_threshold INDEX in threshold_, not a
        // value -- it must never enter the numeric dictionary
        if ((dtype[n] & kCategoricalMask) > 0) continue;
        const int f = feats[n];
        if (f < 0 || f > num_features) continue;
        ++counts[static_cast<size_t>(f)];
        ++total_raw;
      }
    }

    std::vector<size_t> raw_offsets(num_slots_ + 1, 0);
    for (size_t f = 0; f < num_slots_; ++f) {
      raw_offsets[f + 1] = raw_offsets[f] + counts[f];
    }

    std::vector<double> raw_values(total_raw);
    std::vector<size_t> cursors(raw_offsets.begin(), raw_offsets.begin() + num_slots_);
    for (int i = start; i < end; ++i) {
      const Tree& t = *models[i];
      const auto& feats = TreeIO::SplitFeature(t);
      const auto& thr = TreeIO::Threshold(t);
      const auto& dtype = TreeIO::DecisionType(t);
      const size_t n_node = NodeCount(TreeIO::NumLeaves(t));
      const size_t limit = std::min({n_node, feats.size(), thr.size(), dtype.size()});
      for (size_t n = 0; n < limit; ++n) {
        if ((dtype[n] & kCategoricalMask) > 0) continue;
        const int f = feats[n];
        if (f < 0 || f > num_features) continue;
        raw_values[cursors[static_cast<size_t>(f)]++] = thr[n];
      }
    }

    // Sort and deduplicate each feature's thresholds in place. std::stable_sort
    // preserves scan order among ThresholdEquiv values (-0.0 vs +0.0, distinct
    // NaN bit patterns), keeping the exact same first-seen entry as std::set.
    std::vector<size_t> unique_counts(num_slots_, 0);
    [[maybe_unused]] const int n_threads = (total_raw >= 16384) ? std::max(1, OMP_NUM_THREADS()) : 1;
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 16) if (n_threads > 1)
    for (int64_t f_signed = 0; f_signed < static_cast<int64_t>(num_slots_); ++f_signed) {
      OMP_LOOP_EX_BEGIN();
      const size_t f = static_cast<size_t>(f_signed);
      const size_t lo = raw_offsets[f];
      const size_t hi = raw_offsets[f + 1];
      if (hi - lo <= 1) {
        unique_counts[f] = hi - lo;
        continue;
      }
      double* begin = raw_values.data() + lo;
      double* finish = raw_values.data() + hi;
      std::stable_sort(begin, finish, ThresholdLess{});
      double* uniq_end = std::unique(begin, finish, ThresholdEquiv{});
      unique_counts[f] = static_cast<size_t>(uniq_end - begin);
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();

    offsets_.assign(num_slots_ + 1, 0);
    max_per_feature_ = 0;
    size_t total_unique = 0;
    for (size_t f = 0; f < num_slots_; ++f) {
      total_unique += unique_counts[f];
      offsets_[f + 1] = static_cast<uint32_t>(total_unique);
      max_per_feature_ = std::max(max_per_feature_, unique_counts[f]);
    }
    values_.resize(total_unique);
    for (size_t f = 0; f < num_slots_; ++f) {
      const size_t u = unique_counts[f];
      if (u > 0) {
        std::memcpy(values_.data() + offsets_[f],
                    raw_values.data() + raw_offsets[f],
                    u * sizeof(double));
      }
    }
  }

  uint32_t IndexOf(int feature, double value) const {
    const size_t f = ThresholdFeatureIndex(feature, num_slots_);
    const double* begin = values_.data() + offsets_[f];
    const double* end = values_.data() + offsets_[f + 1];
    const double* it = std::lower_bound(begin, end, value, ThresholdLess{});
    if (it == end || ThresholdLess()(value, *it)) {
      Log::Fatal("FALB: threshold %.17g of feature %d missing from dictionary",
                 value, feature);
    }
    return static_cast<uint32_t>(it - begin);
  }

  const std::vector<uint32_t>& offsets() const { return offsets_; }
  const std::vector<double>& values() const { return values_; }
  size_t max_per_feature() const { return max_per_feature_; }

 private:
  size_t num_slots_ = 0;
  std::vector<uint32_t> offsets_;
  std::vector<double> values_;
  size_t max_per_feature_ = 0;
};

inline size_t NarrowedDTypeWidth(uint32_t dtype) {
  switch (dtype) {
    case kDTypeU8: case kDTypeI8: return 1;
    case kDTypeU16: case kDTypeI16: return 2;
    case kDTypeU32: case kDTypeI32: return 4;
    default:
      Log::Fatal("FALB: cannot write dtype %s", DTypeName(dtype));
      return 0;
  }
}

/*! \brief write `count` values narrowed to `dtype` directly into `dst`. */
template <typename SrcT>
void WriteNarrowedToPtr(char* dst, const SrcT* src, size_t count, uint32_t dtype) {
  switch (dtype) {
    case kDTypeU8:
      for (size_t i = 0; i < count; ++i) {
        const uint8_t v = static_cast<uint8_t>(src[i]);
        std::memcpy(dst + i, &v, 1);
      }
      break;
    case kDTypeU16:
      for (size_t i = 0; i < count; ++i) {
        const uint16_t v = static_cast<uint16_t>(src[i]);
        std::memcpy(dst + i * 2, &v, 2);
      }
      break;
    case kDTypeU32:
      for (size_t i = 0; i < count; ++i) {
        const uint32_t v = static_cast<uint32_t>(src[i]);
        std::memcpy(dst + i * 4, &v, 4);
      }
      break;
    case kDTypeI8:
      for (size_t i = 0; i < count; ++i) {
        const int8_t v = static_cast<int8_t>(src[i]);
        std::memcpy(dst + i, &v, 1);
      }
      break;
    case kDTypeI16:
      for (size_t i = 0; i < count; ++i) {
        const int16_t v = static_cast<int16_t>(src[i]);
        std::memcpy(dst + i * 2, &v, 2);
      }
      break;
    case kDTypeI32:
      for (size_t i = 0; i < count; ++i) {
        const int32_t v = static_cast<int32_t>(src[i]);
        std::memcpy(dst + i * 4, &v, 4);
      }
      break;
    default:
      Log::Fatal("FALB: cannot write dtype %s", DTypeName(dtype));
  }
}

/*! \brief write `count` values narrowed to `dtype`. */
template <typename SrcT>
void WriteNarrowed(ByteWriter* w, const SrcT* src, size_t count, uint32_t dtype) {
  const size_t width = NarrowedDTypeWidth(dtype);
  if (count == 0) return;
  char* dst = w->Allocate(count * width);
  WriteNarrowedToPtr(dst, src, count, dtype);
}

/*! \brief write exactly `count` items of a per-tree array, zero-filling a
 *  source vector that holds fewer.
 *
 *  The stats and diagnostics sections are laid out BY COUNT: the loader has no
 *  per-array offsets for them, it slices each tree's block out of the running
 *  totals it derives from the records' num_leaves. A tree's block is therefore
 *  num_leaves items wide (per-leaf arrays) or num_leaves-1 (per-node arrays),
 *  and a Tree's vector is NOT that width by construction -- the CPU learner
 *  leaves them at the max_leaves it reserved, and the text loader returns from
 *  a 1-leaf tree before it ever sizes leaf_weight_. The count comes from
 *  num_leaves here, never from .size().
 *
 *  Zero is the value an absent entry already has everywhere else: the text
 *  loader resizes its missing stats arrays, and ZeroFillMissing does the same
 *  for a section the writer omitted. */
template <typename T>
void WriteCounted(ByteWriter* w, const std::vector<T>& src, size_t count) {
  const size_t n = std::min(count, src.size());
  w->WriteArray(src.data(), n);
  if (n < count) {
    const size_t rem_bytes = (count - n) * sizeof(T);
    std::memset(w->Allocate(rem_bytes), 0, rem_bytes);
  }
}

/*! \brief WriteCounted through a dtype narrowing. */
template <typename SrcT>
void WriteNarrowedCounted(ByteWriter* w, const std::vector<SrcT>& src,
                          size_t count, uint32_t dtype) {
  const size_t width = NarrowedDTypeWidth(dtype);
  const size_t n = std::min(count, src.size());
  if (n > 0) {
    char* dst = w->Allocate(n * width);
    WriteNarrowedToPtr(dst, src.data(), n, dtype);
  }
  if (n < count) {
    const size_t rem_bytes = (count - n) * width;
    std::memset(w->Allocate(rem_bytes), 0, rem_bytes);
  }
}

/*! \brief a structure array must already hold everything the tree's leaf count
 *  advertises. Unlike a stats entry, a missing split feature or child has no
 *  meaningful zero, so a short array means the in-memory tree is malformed and
 *  writing it would produce a file that silently decodes as a different model. */
inline void RequireWidth(size_t have, size_t need, const char* what, int tree) {
  if (have < need) {
    Log::Fatal(
        "FALB: tree %d has %zu %s entries but its leaf count requires %zu -- "
        "refusing to write a model that cannot be read back",
        tree, have, what, need);
  }
}

/*! \brief read `count` values of `dtype` widening into DstT. */
template <typename DstT>
void ReadWidened(const ByteReader& r, uint64_t offset, size_t count,
                 uint32_t dtype, const char* where, std::vector<DstT>* out) {
  size_t width = 0;
  switch (dtype) {
    case kDTypeU8: case kDTypeI8: width = 1; break;
    case kDTypeU16: case kDTypeI16: width = 2; break;
    case kDTypeU32: case kDTypeI32: width = 4; break;
    default:
      Log::Fatal("FALB: unknown dtype %u for %s -- written by a newer Falcata?", dtype, where);
  }
  r.Require(offset, count, width, where);
  out->resize(count);
  switch (dtype) {
    case kDTypeU8: {
      const auto p = r.View<uint8_t>(offset, count, where);
      for (size_t i = 0; i < count; ++i) (*out)[i] = static_cast<DstT>(p[i]);
      break;
    }
    case kDTypeU16: {
      const auto p = r.View<uint16_t>(offset, count, where);
      for (size_t i = 0; i < count; ++i) (*out)[i] = static_cast<DstT>(p[i]);
      break;
    }
    case kDTypeU32: {
      const auto p = r.View<uint32_t>(offset, count, where);
      for (size_t i = 0; i < count; ++i) (*out)[i] = static_cast<DstT>(p[i]);
      break;
    }
    case kDTypeI8: {
      const auto p = r.View<int8_t>(offset, count, where);
      for (size_t i = 0; i < count; ++i) (*out)[i] = static_cast<DstT>(p[i]);
      break;
    }
    case kDTypeI16: {
      const auto p = r.View<int16_t>(offset, count, where);
      for (size_t i = 0; i < count; ++i) (*out)[i] = static_cast<DstT>(p[i]);
      break;
    }
    case kDTypeI32: {
      const auto p = r.View<int32_t>(offset, count, where);
      for (size_t i = 0; i < count; ++i) (*out)[i] = static_cast<DstT>(p[i]);
      break;
    }
    default:
      Log::Fatal("FALB: unknown dtype %u for %s -- written by a newer Falcata?",
                 dtype, where);
  }
}

struct SectionBuilder {
  SectionEntry entry;
  std::vector<char> payload;
  size_t shuffle_item = 0;
};

}  // namespace
}  // namespace FALB

using namespace FALB;  // NOLINT(build/namespaces)

std::string GBDT::SaveModelToBinary(int start_iteration, int num_iteration,
                                    int feature_importance_type,
                                    bool with_stats,
                                    bool with_diagnostics,
                                    bool f32_leaves,
                                    int compress_level) const {
  const int total_iters =
      (num_tree_per_iteration_ > 0) ? static_cast<int>(models_.size()) / num_tree_per_iteration_ : 0;
  if (start_iteration <= 0 && num_iteration > 0 && num_iteration < total_iters &&
      HasPrefixTreeRescaling(num_iteration)) {
    auto prefix_clone = Clone(0, num_iteration);
    return prefix_clone->SaveModelToBinary(0, -1, feature_importance_type, with_stats,
                                           with_diagnostics, f32_leaves, compress_level);
  }
  FlushLazyShrinkage();
  if (compress_level < 0 || compress_level > 9) {
    Log::Fatal("FALB: compress_level must be in [0, 9] (0 = uncompressed), got %d",
               compress_level);
  }
  // ---- tree range (mirrors SaveModelToString's slicing) ----
  int num_used_model = static_cast<int>(models_.size());
  const int total_iteration = num_used_model / num_tree_per_iteration_;
  start_iteration = std::max(start_iteration, 0);
  start_iteration = std::min(start_iteration, total_iteration);
  if (num_iteration > 0) {
    const int end_iteration = start_iteration + num_iteration;
    num_used_model = std::min(end_iteration * num_tree_per_iteration_, num_used_model);
  }
  const int start_model = start_iteration * num_tree_per_iteration_;
  const int num_trees = std::max(0, num_used_model - start_model);

  bool has_linear = false;
  bool any_leaf_var = false;
  bool all_leaf_var = (num_trees > 0);
  for (int i = start_model; i < num_used_model; ++i) {
    if (TreeIO::IsLinear(*models_[i])) {
      has_linear = true;
    }
    if (TreeIO::HasLeafVar(*models_[i])) {
      any_leaf_var = true;
    } else {
      all_leaf_var = false;
    }
  }
  if (any_leaf_var && !all_leaf_var) {
    Log::Fatal("FALB does not support saving mixed models where only some trees carry PGBM leaf_var "
               "metadata; save a homogeneous iteration range or use text format.");
  }
  const bool has_leaf_var = all_leaf_var;

  int leaf_value_dim = 1;
  if (start_model < num_used_model) {
    leaf_value_dim = TreeIO::LeafValueDim(*models_[start_model]);
    for (int i = start_model + 1; i < num_used_model; ++i) {
      if (TreeIO::LeafValueDim(*models_[i]) != leaf_value_dim) {
        Log::Fatal(
            "FALB cannot store a model that mixes leaf dimensions: tree %d "
            "has leaf_value_dim=%d, expected %d",
            i, TreeIO::LeafValueDim(*models_[i]), leaf_value_dim);
      }
    }
  }

  // ---- metadata block: the text header, verbatim, with NO tree bodies ----
  // SaveModelToString writes header, then trees, then importances/params. Ask
  // it for a slice that starts past the last iteration: num_iteration <= 0
  // means "no end bound", and start_model then equals num_used_model, so the
  // tree loop emits nothing and we get exactly the metadata the text path
  // would produce. (Passing num_iteration = 0 instead would embed the WHOLE
  // model -- <= 0 is "to the end", not "none".)
  std::string meta = SaveModelToString(total_iteration, 0, feature_importance_type);
  if (objective_function_ != nullptr) {
    // The text may name an objective that stock LightGBM refuses. LightGBM cannot read this format, and earlier Falcata
    // versions can, so the metadata keeps the objective's own string.
    const std::string key = "\nobjective=";
    const size_t pos = meta.find(key);
    if (pos != std::string::npos) {
      const size_t start = pos + key.size();
      meta.replace(start, meta.find('\n', start) - start, objective_function_->ToString());
    }
  }
  if (start_model > 0) {
    const std::string iv_key = "\npgbm_init_var=";
    const size_t pos = meta.find(iv_key);
    if (pos != std::string::npos) {
      const size_t val_start = pos + iv_key.size();
      const size_t val_end = meta.find('\n', val_start);
      if (val_end != std::string::npos) {
        meta.replace(val_start, val_end - val_start, "0");
      }
    }
  }

  if (HasForestTreeScalesForRange(start_model, num_used_model)) {
    // one entry per tree, so the header of an empty slice has none
    const size_t line_end = meta.find('\n', meta.find("\nmax_feature_idx=") + 1);
    meta.insert(line_end + 1, "merged_forest=" + ForestTreeScalesToString(start_model, num_used_model) + "\n");
  } else if (forest_scales_unknown_ && !average_output_ && num_used_model > start_model) {
    const size_t line_end = meta.find('\n', meta.find("\nmax_feature_idx=") + 1);
    meta.insert(line_end + 1, "merged_forest=unknown\n");
  } else if (HasMergedMemberTreesForRange(start_model, num_used_model)) {
    const size_t line_end = meta.find('\n', meta.find("\nmax_feature_idx=") + 1);
    meta.insert(line_end + 1, "merged_members=" + MergedMemberTreesToString(start_model, num_used_model) + "\n");
  }

  // ---- per-array sizing ----
  // Everything here scans exactly the nodes the tree HAS: a Tree's vectors may
  // be wider than num_leaves-1 (the CPU learner keeps them at the max_leaves it
  // reserved), and the slots past the end are not part of the model.
  bool any_cat = false;
  int max_feature = 0;
  int max_children_mag = 0;
  uint64_t max_cat_idx = 0;
  size_t total_nodes = 0;
  size_t total_leaves = 0;
  size_t total_leaf_values = 0;
  size_t total_cat_boundaries = 0;
  size_t total_cat_thresholds = 0;
  std::vector<size_t> tree_node_offsets(num_trees);
  std::vector<size_t> tree_leaf_offsets(num_trees);
  for (int i = start_model; i < num_used_model; ++i) {
    const int idx = i - start_model;
    const Tree& t = *models_[i];
    any_cat = any_cat || TreeIO::NumCat(t) > 0;
    const size_t n_leaf = static_cast<size_t>(std::max(0, TreeIO::NumLeaves(t)));
    const size_t n_node = NodeCount(TreeIO::NumLeaves(t));
    tree_node_offsets[idx] = total_nodes;
    tree_leaf_offsets[idx] = total_leaves;
    total_nodes += n_node;
    total_leaves += n_leaf;
    total_leaf_values += n_leaf * static_cast<size_t>(TreeIO::LeafValueDim(t));
    total_cat_boundaries += TreeIO::CatBoundaries(t).size();
    total_cat_thresholds += TreeIO::CatThreshold(t).size();
    const auto& feats = TreeIO::SplitFeature(t);
    const auto& thr = TreeIO::Threshold(t);
    const auto& dtypes = TreeIO::DecisionType(t);
    for (size_t n = 0; n < n_node && n < thr.size() && n < dtypes.size(); ++n) {
      if ((dtypes[n] & kCategoricalMask) > 0) {
        max_cat_idx = std::max(max_cat_idx, static_cast<uint64_t>(thr[n]));
      }
    }
    const auto& lc = TreeIO::LeftChild(t);
    const auto& rc = TreeIO::RightChild(t);
    for (size_t n = 0; n < n_node && n < feats.size(); ++n) {
      max_feature = std::max(max_feature, feats[n]);
    }
    for (size_t n = 0; n < n_node && n < lc.size(); ++n) {
      max_children_mag = std::max(max_children_mag, std::abs(lc[n]));
    }
    for (size_t n = 0; n < n_node && n < rc.size(); ++n) {
      max_children_mag = std::max(max_children_mag, std::abs(rc[n]));
    }
  }

  ThresholdDictionary dict;
  dict.Build(models_, start_model, num_used_model, max_feature_idx_ + 1);

  const uint32_t feat_dtype = NarrowestUnsigned(static_cast<uint64_t>(max_feature));
  // categorical nodes store their cat_threshold index in the same array
  const uint32_t thr_idx_dtype = NarrowestUnsigned(std::max<uint64_t>(
      dict.max_per_feature() == 0 ? 0 : dict.max_per_feature() - 1, max_cat_idx));
  // children are signed (leaves are encoded as ~leaf), so pick by magnitude:
  // i8 covers the common shallow tree (<=127 leaves) at half the width
  const uint32_t child_dtype = (max_children_mag <= INT8_MAX)
      ? kDTypeI8
      : ((max_children_mag <= INT16_MAX) ? kDTypeI16 : kDTypeI32);

  const bool has_cat = any_cat;

  // ---- build raw sections (compression runs in parallel below) ----
  std::vector<SectionBuilder> sections;
  sections.reserve(14);
  auto add_raw_section = [&sections](uint32_t id, uint32_t dtype,
                                     std::vector<char>&& payload,
                                     size_t shuffle_item = 0) {
    SectionBuilder sb;
    sb.entry.id = id;
    sb.entry.dtype = dtype;
    sb.entry.codec = kCodecRaw;
    sb.entry.shuffle = 0;
    sb.payload = std::move(payload);
    sb.entry.raw_len = sb.payload.size();
    sb.entry.stored_len = sb.payload.size();
    sb.shuffle_item = shuffle_item;
    sections.push_back(std::move(sb));
  };
  auto add_section = [&add_raw_section](uint32_t id, uint32_t dtype,
                                        ByteWriter&& w,
                                        size_t shuffle_item = 0) {
    add_raw_section(id, dtype, std::move(w).release(), shuffle_item);
  };

  {
    ByteWriter w;
    w.Reserve(meta.size());
    w.WriteBytes(meta.data(), meta.size());
    add_section(kSecMeta, kDTypeBytes, std::move(w), 1);
  }
  {
    ByteWriter w;
    w.Reserve(static_cast<size_t>(num_trees) * sizeof(TreeIndexRecord));
    uint64_t node_off = 0, leaf_off = 0, cb_off = 0, ct_off = 0;
    for (int i = start_model; i < num_used_model; ++i) {
      const Tree& t = *models_[i];
      TreeIndexRecord rec;
      rec.num_leaves = static_cast<uint32_t>(TreeIO::NumLeaves(t));
      rec.num_cat = static_cast<uint32_t>(TreeIO::NumCat(t));
      rec.max_depth = TreeIO::MaxDepth(t);
      rec.leaf_dim = static_cast<uint32_t>(TreeIO::LeafValueDim(t));
      rec.node_offset = node_off;
      rec.leaf_offset = leaf_off;
      rec.cat_boundary_offset = cb_off;
      rec.cat_threshold_offset = ct_off;
      rec.shrinkage = TreeIO::Shrinkage(t);
      w.Write(rec);
      // The node and leaf offsets are what the loader also derives from
      // num_leaves, so they must come from num_leaves here too. The two
      // categorical offsets are different in kind: the loader reads them back
      // out of this record, so they only have to agree with what the
      // categorical writer below emits -- which is the whole vector.
      node_off += NodeCount(TreeIO::NumLeaves(t));
      leaf_off += static_cast<uint64_t>(TreeIO::NumLeaves(t));
      cb_off += TreeIO::CatBoundaries(t).size();
      ct_off += TreeIO::CatThreshold(t).size();
    }
    add_section(kSecTreeIndex, kDTypeBytes, std::move(w), sizeof(TreeIndexRecord));
  }
  {
    // Validate every tree's array widths serially first for deterministic error reporting.
    for (int i = start_model; i < num_used_model; ++i) {
      const Tree& t = *models_[i];
      const size_t n_node = NodeCount(TreeIO::NumLeaves(t));
      RequireWidth(TreeIO::SplitFeature(t).size(), n_node, "split_feature", i);
      RequireWidth(TreeIO::Threshold(t).size(), n_node, "threshold", i);
      RequireWidth(TreeIO::DecisionType(t).size(), n_node, "decision_type", i);
      RequireWidth(TreeIO::LeftChild(t).size(), n_node, "left_child", i);
      RequireWidth(TreeIO::RightChild(t).size(), n_node, "right_child", i);
      RequireWidth(TreeIO::LeafValues(t).size(),
                   static_cast<size_t>(TreeIO::NumLeaves(t)) * TreeIO::LeafValueDim(t),
                   "leaf_value", i);
    }

    const size_t feat_width = NarrowedDTypeWidth(feat_dtype);
    const size_t thr_width = (thr_idx_dtype == kDTypeU8) ? 1 : ((thr_idx_dtype == kDTypeU16) ? 2 : 4);
    const size_t thr_shuffle_width = (thr_idx_dtype == kDTypeU64) ? 8 : thr_width;
    const size_t child_width = NarrowedDTypeWidth(child_dtype);
    const size_t lv_width = f32_leaves ? sizeof(float) : sizeof(double);

    std::vector<char> feat_buf(total_nodes * feat_width);
    std::vector<char> thr_buf(total_nodes * thr_width);
    std::vector<char> dt_buf(total_nodes);
    std::vector<char> lc_buf(total_nodes * child_width);
    std::vector<char> rc_buf(total_nodes * child_width);
    std::vector<char> lv_buf(total_leaf_values * lv_width);

    [[maybe_unused]] const int pack_threads = (total_nodes >= 16384) ? std::max(1, OMP_NUM_THREADS()) : 1;
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(pack_threads) schedule(static) if (pack_threads > 1)
    for (int idx = 0; idx < num_trees; ++idx) {
      OMP_LOOP_EX_BEGIN();
      const Tree& t = *models_[start_model + idx];
      const size_t n_node = NodeCount(TreeIO::NumLeaves(t));
      const size_t node_off = tree_node_offsets[idx];
      if (n_node > 0) {
        const auto& feats = TreeIO::SplitFeature(t);
        const auto& thr = TreeIO::Threshold(t);
        const auto& dtypes = TreeIO::DecisionType(t);
        WriteNarrowedToPtr(feat_buf.data() + node_off * feat_width,
                           feats.data(), n_node, feat_dtype);
        char* thr_dst = thr_buf.data() + node_off * thr_width;
        if (thr_idx_dtype == kDTypeU8) {
          for (size_t n = 0; n < n_node; ++n) {
            // categorical nodes carry a cat_threshold index in threshold_; store it
            // verbatim rather than through the numeric dictionary
            const uint32_t tidx = ((dtypes[n] & kCategoricalMask) > 0)
                ? static_cast<uint32_t>(thr[n])
                : dict.IndexOf(feats[n], thr[n]);
            const uint8_t v = static_cast<uint8_t>(tidx);
            std::memcpy(thr_dst + n, &v, 1);
          }
        } else if (thr_idx_dtype == kDTypeU16) {
          for (size_t n = 0; n < n_node; ++n) {
            const uint32_t tidx = ((dtypes[n] & kCategoricalMask) > 0)
                ? static_cast<uint32_t>(thr[n])
                : dict.IndexOf(feats[n], thr[n]);
            const uint16_t v = static_cast<uint16_t>(tidx);
            std::memcpy(thr_dst + n * 2, &v, 2);
          }
        } else {
          for (size_t n = 0; n < n_node; ++n) {
            const uint32_t tidx = ((dtypes[n] & kCategoricalMask) > 0)
                ? static_cast<uint32_t>(thr[n])
                : dict.IndexOf(feats[n], thr[n]);
            std::memcpy(thr_dst + n * 4, &tidx, 4);
          }
        }
        std::memcpy(dt_buf.data() + node_off, dtypes.data(), n_node);
        WriteNarrowedToPtr(lc_buf.data() + node_off * child_width,
                           TreeIO::LeftChild(t).data(), n_node, child_dtype);
        WriteNarrowedToPtr(rc_buf.data() + node_off * child_width,
                           TreeIO::RightChild(t).data(), n_node, child_dtype);
      }
      const size_t num_leaf_values =
          static_cast<size_t>(TreeIO::NumLeaves(t)) * TreeIO::LeafValueDim(t);
      if (num_leaf_values > 0) {
        const size_t lv_off =
            tree_leaf_offsets[idx] * static_cast<size_t>(TreeIO::LeafValueDim(t));
        const auto& lv = TreeIO::LeafValues(t);
        if (f32_leaves) {
          // opt-in and documented lossy (~6e-8 relative); f64 stays the default
          // so "predictions are bit-identical" remains the standard guarantee
          char* lv_dst = lv_buf.data() + lv_off * sizeof(float);
          for (size_t l = 0; l < num_leaf_values; ++l) {
            const float v = static_cast<float>(lv[l]);
            std::memcpy(lv_dst + l * sizeof(float), &v, sizeof(float));
          }
        } else {
          std::memcpy(lv_buf.data() + lv_off * sizeof(double), lv.data(),
                      num_leaf_values * sizeof(double));
        }
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();

    add_raw_section(kSecSplitFeature, feat_dtype, std::move(feat_buf), feat_width);
    add_raw_section(kSecThresholdIdx, thr_idx_dtype, std::move(thr_buf), thr_shuffle_width);
    add_raw_section(kSecDecisionType, kDTypeI8, std::move(dt_buf), 1);
    add_raw_section(kSecLeftChild, child_dtype, std::move(lc_buf), child_width);
    add_raw_section(kSecRightChild, child_dtype, std::move(rc_buf), child_width);
    add_raw_section(kSecLeafValue, f32_leaves ? kDTypeF32 : kDTypeF64, std::move(lv_buf), lv_width);
  }
  {
    ByteWriter off_w, val_w;
    off_w.Reserve(dict.offsets().size() * sizeof(uint32_t));
    val_w.Reserve(dict.values().size() * sizeof(double));
    off_w.WriteArray(dict.offsets().data(), dict.offsets().size());
    val_w.WriteArray(dict.values().data(), dict.values().size());
    add_section(kSecThresholdDictOffsets, kDTypeU32, std::move(off_w), 4);
    add_section(kSecThresholdDictValues, kDTypeF64, std::move(val_w), 8);
  }
  if (has_cat) {
    ByteWriter cb_w, ct_w;
    cb_w.Reserve(total_cat_boundaries * sizeof(uint32_t));
    ct_w.Reserve(total_cat_thresholds * sizeof(uint32_t));
    for (int i = start_model; i < num_used_model; ++i) {
      const Tree& t = *models_[i];
      // This section is addressed by the offsets stored in each record, so the
      // whole vector goes out and the offsets follow it. What the loader does
      // derive from the record is how much of the block to read back:
      // num_cat + 1 boundaries, and cat_boundaries.back() thresholds. Both
      // must therefore be THERE -- a tree that claims categorical splits it
      // does not carry would decode as the next tree's data.
      if (TreeIO::NumCat(t) > 0) {
        const size_t n_bound = static_cast<size_t>(TreeIO::NumCat(t)) + 1;
        RequireWidth(TreeIO::CatBoundaries(t).size(), n_bound, "cat_boundaries", i);
        RequireWidth(TreeIO::CatThreshold(t).size(),
                     static_cast<size_t>(TreeIO::CatBoundaries(t)[n_bound - 1]),
                     "cat_threshold", i);
      }
      WriteNarrowed(&cb_w, TreeIO::CatBoundaries(t).data(),
                    TreeIO::CatBoundaries(t).size(), kDTypeU32);
      ct_w.WriteArray(TreeIO::CatThreshold(t).data(), TreeIO::CatThreshold(t).size());
    }
    add_section(kSecCatBoundaries, kDTypeU32, std::move(cb_w), 4);
    add_section(kSecCatThreshold, kDTypeU32, std::move(ct_w), 4);
  }
  bool has_oblique = false;
  for (int i = start_model; i < num_used_model; ++i) {
    if (TreeIO::NumOblique(*models_[i]) > 0) {
      has_oblique = true;
      break;
    }
  }
  if (has_oblique) {
    ByteWriter oc_w, ob_w, of_w, ow_w, oi_w;
    for (int i = start_model; i < num_used_model; ++i) {
      const Tree& t = *models_[i];
      const uint32_t nob = static_cast<uint32_t>(std::max(0, TreeIO::NumOblique(t)));
      oc_w.Write(nob);
      if (nob > 0) {
        const auto& bnd = TreeIO::ObliqueBoundaries(t);
        const auto& feats = TreeIO::ObliqueFeatures(t);
        const auto& wts = TreeIO::ObliqueWeights(t);
        const auto& imps = TreeIO::ObliqueImputes(t);
        RequireWidth(bnd.size(), static_cast<size_t>(nob) + 1, "oblique_boundaries", i);
        const size_t n_terms = static_cast<size_t>(bnd[nob]);
        RequireWidth(feats.size(), n_terms, "oblique_features", i);
        RequireWidth(wts.size(), n_terms, "oblique_weights", i);
        RequireWidth(imps.size(), n_terms, "oblique_imputes", i);
        WriteNarrowed(&ob_w, bnd.data(), static_cast<size_t>(nob) + 1, kDTypeU32);
        WriteNarrowed(&of_w, feats.data(), n_terms, kDTypeU32);
        ow_w.WriteArray(wts.data(), n_terms);
        oi_w.WriteArray(imps.data(), n_terms);
      }
    }
    add_section(kSecObliqueTreeCounts, kDTypeU32, std::move(oc_w), 4);
    add_section(kSecObliqueBoundaries, kDTypeU32, std::move(ob_w), 4);
    add_section(kSecObliqueFeatures, kDTypeU32, std::move(of_w), 4);
    add_section(kSecObliqueWeights, kDTypeF64, std::move(ow_w), 8);
    add_section(kSecObliqueImputes, kDTypeF64, std::move(oi_w), 8);
  }
  if (has_linear) {
    ByteWriter lf_w, lc_w, ln_w, lfeat_w, lcoeff_w;
    lf_w.Reserve(static_cast<size_t>(num_trees));
    for (int i = start_model; i < num_used_model; ++i) {
      const Tree& t = *models_[i];
      const uint8_t is_lin = TreeIO::IsLinear(t) ? 1u : 0u;
      lf_w.Write(is_lin);
      if (is_lin != 0u) {
        const size_t n_leaf = static_cast<size_t>(std::max(0, TreeIO::NumLeaves(t)));
        const auto& lconsts = TreeIO::LeafConst(t);
        const auto& lfeats = TreeIO::LeafFeatures(t);
        const auto& lcoeffs = TreeIO::LeafCoeffs(t);
        RequireWidth(lconsts.size(), n_leaf, "linear leaf_const", i);
        RequireWidth(lfeats.size(), n_leaf, "linear leaf_features", i);
        RequireWidth(lcoeffs.size(), n_leaf, "linear leaf_coeff", i);
        lc_w.WriteArray(lconsts.data(), n_leaf);
        for (size_t l = 0; l < n_leaf; ++l) {
          if (lfeats[l].size() != lcoeffs[l].size()) {
            Log::Fatal("FALB: tree %d leaf %zu has mismatched linear feature/coeff sizes (%zu vs %zu)",
                       i, l, lfeats[l].size(), lcoeffs[l].size());
          }
          const uint32_t nf = static_cast<uint32_t>(lfeats[l].size());
          ln_w.Write(nf);
          if (nf > 0) {
            lfeat_w.WriteArray(lfeats[l].data(), nf);
            lcoeff_w.WriteArray(lcoeffs[l].data(), nf);
          }
        }
      }
    }
    add_section(kSecLinearTreeFlags, kDTypeU8, std::move(lf_w), 1);
    add_section(kSecLinearLeafConsts, kDTypeF64, std::move(lc_w), 8);
    add_section(kSecLinearLeafNumFeats, kDTypeU32, std::move(ln_w), 4);
    add_section(kSecLinearFeatures, kDTypeI32, std::move(lfeat_w), 4);
    add_section(kSecLinearCoeffs, kDTypeF64, std::move(lcoeff_w), 8);
  }
  if (with_stats) {
    ByteWriter w;
    w.Reserve(total_leaves * (sizeof(double) + sizeof(int32_t)) +
              total_nodes * (sizeof(double) + sizeof(int32_t)));
    for (int i = start_model; i < num_used_model; ++i) {
      const Tree& t = *models_[i];
      WriteCounted(&w, TreeIO::LeafWeight(t), TreeIO::NumLeaves(t));
    }
    for (int i = start_model; i < num_used_model; ++i) {
      const Tree& t = *models_[i];
      WriteNarrowedCounted(&w, TreeIO::LeafCount(t), TreeIO::NumLeaves(t), kDTypeI32);
    }
    for (int i = start_model; i < num_used_model; ++i) {
      const Tree& t = *models_[i];
      WriteCounted(&w, TreeIO::InternalWeight(t), NodeCount(TreeIO::NumLeaves(t)));
    }
    for (int i = start_model; i < num_used_model; ++i) {
      const Tree& t = *models_[i];
      WriteNarrowedCounted(&w, TreeIO::InternalCount(t),
                           NodeCount(TreeIO::NumLeaves(t)), kDTypeI32);
    }
    add_section(kSecStats, kDTypeBytes, std::move(w), 8);
  }
  // A model loaded from FALB without diagnostics has no real split gains:
  // writing its 0 placeholders as a diagnostics section would make the copy
  // look as if they were measured (pickle always asks for diagnostics).
  if (falb_without_diagnostics_) {
    with_diagnostics = false;
  }
  if (with_diagnostics) {
    ByteWriter w;
    w.Reserve(total_nodes * (sizeof(float) + sizeof(double)));
    for (int i = start_model; i < num_used_model; ++i) {
      const Tree& t = *models_[i];
      WriteCounted(&w, TreeIO::SplitGain(t), NodeCount(TreeIO::NumLeaves(t)));
    }
    for (int i = start_model; i < num_used_model; ++i) {
      const Tree& t = *models_[i];
      WriteCounted(&w, TreeIO::InternalValue(t), NodeCount(TreeIO::NumLeaves(t)));
    }
    add_section(kSecDiagnostics, kDTypeBytes, std::move(w), 8);
  }
  if (has_leaf_var) {
    ByteWriter w;
    w.Reserve(total_leaves * sizeof(double));
    for (int i = start_model; i < num_used_model; ++i) {
      const Tree& t = *models_[i];
      WriteCounted(&w, TreeIO::LeafVar(t), TreeIO::NumLeaves(t));
    }
    add_section(kSecLeafVar, kDTypeF64, std::move(w), 8);
  }

  // ---- parallel byte-plane shuffle + zlib compression across sections ----
  if (compress_level > 0 && !sections.empty()) {
    const int num_sec = static_cast<int>(sections.size());
    // Schedule largest sections first (LPT) so workers stay balanced while
    // keeping `sections` in its exact original order for byte-identical output.
    std::vector<int> order(num_sec);
    for (int s = 0; s < num_sec; ++s) order[s] = s;
    std::stable_sort(order.begin(), order.end(), [&sections](int a, int b) {
      return sections[a].payload.size() > sections[b].payload.size();
    });
    [[maybe_unused]] const int n_threads = std::max(1, std::min(OMP_NUM_THREADS(), num_sec));
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1) if (n_threads > 1)
    for (int idx = 0; idx < num_sec; ++idx) {
      OMP_LOOP_EX_BEGIN();
      auto& sb = sections[order[idx]];
      if (sb.payload.empty()) {
        continue;
      }
      // byte-plane shuffle first when the array has multi-byte items: it is
      // what lets the entropy coder see the near-constant high-order bytes
      std::vector<char> staged;
      const char* src = sb.payload.data();
      if (sb.shuffle_item > 1 && sb.payload.size() % sb.shuffle_item == 0) {
        staged = ShuffleBytes(sb.payload.data(), sb.payload.size() / sb.shuffle_item,
                              sb.shuffle_item);
        src = staged.data();
        sb.entry.shuffle = static_cast<uint32_t>(sb.shuffle_item);
      }
      size_t bound = ZlibCodec::CompressBound(sb.payload.size());
      if (bound == 0) {
        Log::Fatal("FALB: section size (%zu) exceeds zlib compress bound", sb.payload.size());
      }
      std::vector<char> out(bound);
      const ZlibCodec::Status rc = ZlibCodec::Compress(
          reinterpret_cast<uint8_t*>(out.data()), &bound,
          reinterpret_cast<const uint8_t*>(src), sb.payload.size(),
          compress_level);
      if (rc != ZlibCodec::Status::kOk) {
        Log::Fatal("FALB: zlib compression failed (%s)", ZlibCodec::StatusString(rc));
      }
      // keep whichever is actually smaller; a section that does not compress
      // stays raw and mmap-able
      if (bound < sb.payload.size()) {
        out.resize(bound);
        sb.payload = std::move(out);
        sb.entry.codec = kCodecZlib;
        sb.entry.stored_len = sb.payload.size();
      } else {
        sb.entry.shuffle = 0;
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }

  // ---- container ----
  uint64_t flags = kFlagNone;
  if (with_stats) flags |= kFlagHasStats;
  if (with_diagnostics) flags |= kFlagHasDiagnostics;
  if (has_cat) flags |= kFlagHasCategorical;
  if (has_linear) flags |= kFlagHasLinearTrees;
  if (has_oblique) flags |= kFlagHasOblique;
  if (has_leaf_var) flags |= kFlagHasLeafVar;

  // Pre-compute section offsets and exact final size so the container writes
  // directly into the returned std::string with zero reallocations or copies.
  const size_t header_size = 32;
  const size_t table_offset = header_size;
  size_t total_out_size = header_size + sections.size() * sizeof(SectionEntry);
  for (size_t i = 0; i < sections.size(); ++i) {
    const size_t rem = total_out_size % 8;
    if (rem != 0) total_out_size += 8 - rem;
    sections[i].entry.offset = total_out_size;
    total_out_size += sections[i].payload.size();
  }

  std::string result;
  result.reserve(total_out_size);
  auto append_pod = [&result](const auto& v) {
    result.append(reinterpret_cast<const char*>(&v), sizeof(v));
  };
  result.append(kMagic, 4);
  append_pod(static_cast<uint32_t>(kVersion));
  append_pod(flags);
  append_pod(static_cast<uint64_t>(num_trees));
  append_pod(static_cast<uint32_t>(sections.size()));
  append_pod(static_cast<uint32_t>(0));  // pad to 8-byte alignment
  CHECK_EQ(result.size(), table_offset);
  for (size_t i = 0; i < sections.size(); ++i) {
    append_pod(sections[i].entry);
  }
  for (size_t i = 0; i < sections.size(); ++i) {
    const size_t rem = result.size() % 8;
    if (rem != 0) result.append(8 - rem, '\0');
    CHECK_EQ(result.size(), static_cast<size_t>(sections[i].entry.offset));
    result.append(sections[i].payload.data(), sections[i].payload.size());
    // This section is now owned by result; release its duplicate before
    // moving on to the next section.
    std::vector<char>().swap(sections[i].payload);
  }
  return result;
}

bool GBDT::LoadModelFromBinary(const char* buffer, size_t len) {
  ByteReader r(buffer, len);
  if (len < 4 || std::memcmp(buffer, kMagic, 4) != 0) {
    Log::Fatal("FALB: not a Falcata binary model (bad magic)");
  }
  const uint32_t version = r.Read<uint32_t>(4, "version");
  if (version != kVersion) {
    Log::Fatal("FALB: model version %u, this build reads version %u", version, kVersion);
  }
  const uint64_t flags = r.Read<uint64_t>(8, "flags");
  if ((flags & ~static_cast<uint64_t>(kFlagKnownMask)) != 0) {
    Log::Fatal(
        "FALB: model requires capabilities this build does not have "
        "(unknown flag bits 0x%llx) -- written by a newer Falcata",
        static_cast<unsigned long long>(flags & ~static_cast<uint64_t>(kFlagKnownMask)));  // NOLINT(runtime/int): %llu format
  }
  const uint64_t num_trees = r.Read<uint64_t>(16, "num_trees");
  const uint32_t num_sections = r.Read<uint32_t>(24, "num_sections");
  const uint64_t table_offset = 32;
  r.Require(table_offset, num_sections, sizeof(SectionEntry), "section table");

  std::map<uint32_t, SectionEntry> sec;
  for (uint32_t i = 0; i < num_sections; ++i) {
    SectionEntry e = r.Read<SectionEntry>(table_offset + i * sizeof(SectionEntry),
                                          "section table entry");
    // validate the section's extent before anything reads through it
    r.Require(e.offset, e.stored_len, 1, "section payload");
    // the writer emits each section id once; a duplicate means a corrupted
    // table where one section masquerades as another (e.g. binary array
    // bytes served as the text metadata block)
    if (!sec.emplace(e.id, e).second) {
      Log::Fatal("FALB: corrupt model -- duplicate section id %u", e.id);
    }
  }

  auto need = [&sec](uint32_t id) -> const SectionEntry& {
    auto it = sec.find(id);
    if (it == sec.end()) Log::Fatal("FALB: corrupt model -- missing section %u", id);
    return it->second;
  };

  // Materialize sections: a raw one is viewed in place, a compressed one is
  // decoded into an owned buffer. Either way the caller gets a bounds-checked
  // reader whose offsets are SECTION-relative, so no arithmetic on file
  // offsets can escape a section.
  std::map<uint32_t, std::vector<char>> owned;
  auto decode_zlib_section = [](const SectionEntry& e, const char* stored) -> std::vector<char> {
    // raw_len comes from the file, so bound it before allocating: a hostile
    // header must not be able to ask for an arbitrary allocation. Deflate
    // expands at most 1032:1, so a larger claim is corrupt; the 1 TiB cap
    // alone still let a 4 KiB file allocate (and zero) terabytes.
    constexpr uint64_t kMaxDeflateRatio = 1032;
    const uint64_t max_raw_len =
        e.stored_len > ((1ULL << 40) - 1024) / kMaxDeflateRatio
            ? (1ULL << 40)
            : e.stored_len * kMaxDeflateRatio + 1024;
    if (e.raw_len > max_raw_len) {
      Log::Fatal("FALB: corrupt model -- section %u declares an implausible "
                 "decompressed size of %llu bytes from %llu stored bytes", e.id,
                 static_cast<unsigned long long>(e.raw_len),       // NOLINT(runtime/int): %llu format
                 static_cast<unsigned long long>(e.stored_len));  // NOLINT(runtime/int): %llu format
    }
    std::vector<char> out(static_cast<size_t>(e.raw_len));
    size_t out_len = static_cast<size_t>(e.raw_len);
    const ZlibCodec::Status rc = ZlibCodec::Decompress(
        reinterpret_cast<uint8_t*>(out.data()), &out_len,
        reinterpret_cast<const uint8_t*>(stored),
        static_cast<size_t>(e.stored_len));
    if (rc != ZlibCodec::Status::kOk || out_len != e.raw_len) {
      Log::Fatal("FALB: corrupt model -- section %u failed to decompress (%s)",
                 e.id, ZlibCodec::StatusString(rc));
    }
    if (e.shuffle > 1) {
      if (out.size() % e.shuffle != 0) {
        Log::Fatal("FALB: corrupt model -- section %u length %llu is not a "
                   "multiple of its shuffle width %u", e.id,
                   static_cast<unsigned long long>(out.size()), e.shuffle);  // NOLINT(runtime/int): %llu format
      }
      std::vector<char> flat(out.size());
      UnshuffleBytes(out.data(), out.size() / e.shuffle, e.shuffle, flat.data());
      out.swap(flat);
    }
    return out;
  };
  auto section_reader = [&](uint32_t id) -> ByteReader {
    const SectionEntry& e = need(id);
    if (e.codec == kCodecRaw) {
      return ByteReader(r.Bytes(e.offset, e.stored_len, "section"),
                        static_cast<size_t>(e.stored_len));
    }
    if (e.codec != kCodecZlib) {
      Log::Fatal("FALB: section %u uses codec %u, unsupported in this build",
                 e.id, e.codec);
    }
    auto it = owned.find(id);
    if (it == owned.end()) {
      const char* stored = r.Bytes(e.offset, e.stored_len, "section");
      it = owned.emplace(id, decode_zlib_section(e, stored)).first;
    }
    return ByteReader(it->second.data(), it->second.size());
  };

  // ---- metadata: reuse the text loader so predict semantics cannot drift ----
  ByteReader meta_r = section_reader(kSecMeta);
  std::string meta_text(meta_r.Bytes(0, meta_r.size(), "metadata"),
                        meta_r.size());
  if (!LoadModelFromString(meta_text.c_str(), meta_text.size())) {
    Log::Fatal("FALB: model metadata block failed to parse");
  }
  models_.clear();
  InvalidateFlatForest();

  // The metadata is a ZERO-tree text model, and the text loader drops the
  // parameter blob on those: it writes "tree_sizes=" with an empty value,
  // which splits into a single token, so the "tree_sizes" key never registers
  // and the loader takes its no-tree_sizes branch. The params are present in
  // the text either way, so extract them here rather than depend on that edge
  // case -- the roadmap requires the full param blob to survive a FALB round
  // trip, so that continued training / refit from a loaded booster either
  // works or refuses explicitly instead of silently losing its config.
  if (loaded_parameter_.empty()) {
    const std::string begin_tag = "\nparameters:\n";
    const std::string end_tag = "\nend of parameters";
    const size_t b = meta_text.find(begin_tag);
    if (b != std::string::npos) {
      const size_t body = b + begin_tag.size();
      const size_t e = meta_text.find(end_tag, body);
      if (e != std::string::npos) {
        loaded_parameter_ = meta_text.substr(body, e - body);
        // the text writer emits a trailing blank line before the end tag
        while (!loaded_parameter_.empty() && loaded_parameter_.back() == '\n') {
          loaded_parameter_.pop_back();
        }
        loaded_parameter_ += "\n";
      }
    }
  }

  const bool has_cat = (flags & kFlagHasCategorical) != 0;
  const bool has_linear = (flags & kFlagHasLinearTrees) != 0;
  const bool has_oblique = (flags & kFlagHasOblique) != 0;
  const bool has_stats = (flags & kFlagHasStats) != 0;
  const bool has_diag = (flags & kFlagHasDiagnostics) != 0;
  const bool has_leaf_var = (flags & kFlagHasLeafVar) != 0;

  // Decode the compact tree index first so cheap metadata/leaf_dim/num_leaves
  // checks run before allocating bulk section buffers and so categorical
  // sections are only prefetched when at least one tree actually uses them.
  ByteReader idx_r = section_reader(kSecTreeIndex);
  const auto recs =
      idx_r.View<TreeIndexRecord>(0, num_trees, "tree index");

  uint32_t leaf_value_dim = 1;
  bool any_cat_tree = false;
  uint64_t total_nodes = 0, total_leaves = 0;
  if (num_trees > 0) {
    leaf_value_dim = recs[0].leaf_dim;
    if (leaf_value_dim == 0) {
      Log::Fatal("FALB: corrupt model -- tree 0 has leaf_dim=0");
    }
    if (leaf_value_dim > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
      Log::Fatal(
          "FALB: corrupt model -- leaf_dim=%u exceeds this build's maximum %d",
          leaf_value_dim, std::numeric_limits<int>::max());
    }
    for (uint64_t i = 0; i < num_trees; ++i) {
      if (i > 0 && recs[i].leaf_dim != leaf_value_dim) {
        Log::Fatal(
            "FALB: corrupt model -- mixed leaf dimensions: tree 0 has %u but "
            "tree %llu has %u",
            leaf_value_dim, static_cast<unsigned long long>(i),  // NOLINT(runtime/int): %llu format
            recs[i].leaf_dim);
      }
      if (recs[i].num_leaves == 0) {
        Log::Fatal("FALB: corrupt model -- tree %llu has 0 leaves",
                   static_cast<unsigned long long>(i));  // NOLINT(runtime/int): %llu format
      }
      if (recs[i].num_leaves > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
        Log::Fatal("FALB: corrupt model -- tree %llu has num_leaves=%u exceeding %d",
                   static_cast<unsigned long long>(i), recs[i].num_leaves,  // NOLINT(runtime/int): %llu format
                   std::numeric_limits<int>::max());
      }
      if (recs[i].num_cat > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
        Log::Fatal("FALB: corrupt model -- tree %llu has num_cat=%u exceeding %d",
                   static_cast<unsigned long long>(i), recs[i].num_cat,  // NOLINT(runtime/int): %llu format
                   std::numeric_limits<int>::max());
      }
      if (has_cat && recs[i].num_cat > recs[i].num_leaves - 1) {
        Log::Fatal("FALB: corrupt model -- tree %llu has num_cat=%u for %u leaves",
                   static_cast<unsigned long long>(i), recs[i].num_cat,  // NOLINT(runtime/int): %llu format
                   recs[i].num_leaves);
      }
      if (recs[i].node_offset != total_nodes) {
        Log::Fatal("FALB: corrupt model -- tree %llu has node_offset=%llu, expected %llu",
                   static_cast<unsigned long long>(i),  // NOLINT(runtime/int): %llu format
                   static_cast<unsigned long long>(recs[i].node_offset),  // NOLINT(runtime/int): %llu format
                   static_cast<unsigned long long>(total_nodes));  // NOLINT(runtime/int): %llu format
      }
      if (recs[i].leaf_offset != total_leaves) {
        Log::Fatal("FALB: corrupt model -- tree %llu has leaf_offset=%llu, expected %llu",
                   static_cast<unsigned long long>(i),  // NOLINT(runtime/int): %llu format
                   static_cast<unsigned long long>(recs[i].leaf_offset),  // NOLINT(runtime/int): %llu format
                   static_cast<unsigned long long>(total_leaves));  // NOLINT(runtime/int): %llu format
      }
      if (has_cat && recs[i].num_cat > 0) {
        any_cat_tree = true;
      }
      if (!CheckedAddU64(total_nodes, recs[i].num_leaves - 1, &total_nodes) ||
          !CheckedAddU64(total_leaves, recs[i].num_leaves, &total_leaves)) {
        Log::Fatal("FALB: corrupt model -- aggregate tree counts overflow");
      }
    }
  }

  // Decompress and unshuffle all present bulk zlib sections in parallel before
  // materializing trees. Missing sections are skipped here so need(id) still
  // reports them in deterministic order below.
  {
    std::vector<uint32_t> section_ids = {
        kSecThresholdDictOffsets, kSecThresholdDictValues,
        kSecSplitFeature, kSecThresholdIdx, kSecDecisionType,
        kSecLeftChild, kSecRightChild, kSecLeafValue};
    if (any_cat_tree) {
      section_ids.push_back(kSecCatBoundaries);
      section_ids.push_back(kSecCatThreshold);
    }
    if (has_oblique) {
      section_ids.push_back(kSecObliqueTreeCounts);
      section_ids.push_back(kSecObliqueBoundaries);
      section_ids.push_back(kSecObliqueFeatures);
      section_ids.push_back(kSecObliqueWeights);
      section_ids.push_back(kSecObliqueImputes);
    }
    if (has_linear) {
      section_ids.push_back(kSecLinearTreeFlags);
      section_ids.push_back(kSecLinearLeafConsts);
      section_ids.push_back(kSecLinearLeafNumFeats);
      section_ids.push_back(kSecLinearFeatures);
      section_ids.push_back(kSecLinearCoeffs);
    }
    if (has_stats) {
      section_ids.push_back(kSecStats);
    }
    if (has_diag) {
      section_ids.push_back(kSecDiagnostics);
    }
    if (has_leaf_var) {
      section_ids.push_back(kSecLeafVar);
    }
    struct ZlibJob {
      SectionEntry entry;
      const char *stored;
    };
    std::vector<ZlibJob> jobs;
    for (uint32_t id : section_ids) {
      auto it = sec.find(id);
      if (it == sec.end() || it->second.codec != kCodecZlib ||
          owned.count(id)) {
        continue;
      }
      const SectionEntry &e = it->second;
      const char *stored = r.Bytes(e.offset, e.stored_len, "section");
      jobs.push_back(ZlibJob{e, stored});
    }
    if (jobs.size() > 1 && OMP_NUM_THREADS() > 1) {
      std::vector<std::vector<char>> decoded(jobs.size());
      OMP_INIT_EX();
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(dynamic, 1)
      for (int j = 0; j < static_cast<int>(jobs.size()); ++j) {
        OMP_LOOP_EX_BEGIN();
        decoded[j] = decode_zlib_section(jobs[j].entry, jobs[j].stored);
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
      for (size_t j = 0; j < jobs.size(); ++j) {
        owned.emplace(jobs[j].entry.id, std::move(decoded[j]));
      }
    }
  }

  // ---- threshold dictionary ----
  ByteReader doff_r = section_reader(kSecThresholdDictOffsets);
  ByteReader dval_r = section_reader(kSecThresholdDictValues);
  const size_t dict_n_off = doff_r.size() / sizeof(uint32_t);
  const size_t dict_n_val = dval_r.size() / sizeof(double);
  const auto dict_off = doff_r.View<uint32_t>(0, dict_n_off, "dict offsets");
  const auto dict_val = dval_r.View<double>(0, dict_n_val, "dict values");

  ByteReader sf_r = section_reader(kSecSplitFeature);
  ByteReader ti_r = section_reader(kSecThresholdIdx);
  ByteReader dt_r = section_reader(kSecDecisionType);
  ByteReader lc_r = section_reader(kSecLeftChild);
  ByteReader rc_r = section_reader(kSecRightChild);
  ByteReader lv_r = section_reader(kSecLeafValue);
  const SectionEntry& sf = need(kSecSplitFeature);
  const SectionEntry& ti = need(kSecThresholdIdx);
  const SectionEntry& lc = need(kSecLeftChild);
  const SectionEntry& rc = need(kSecRightChild);
  const SectionEntry& lv = need(kSecLeafValue);

  // The stats and diagnostics sections carry no per-array offsets: their whole
  // layout follows from the leaf counts above, so their length is known here.
  // Checking it up front turns a mis-sized section into one message that names
  // the cause, instead of whichever sub-array first runs off the end.
  auto check_by_count = [](const ByteReader& r, uint64_t need, const char* what) {
    if (r.size() < need) {
      Log::Fatal(
          "FALB: corrupt model -- the %s section holds %llu bytes where this "
          "model's trees need %llu. Releases through 1.0.4 wrote a short %s "
          "block for models containing constant (1-leaf) trees; that file "
          "cannot be repaired -- re-save from the model's text form.",
          what, static_cast<unsigned long long>(r.size()),  // NOLINT(runtime/int): %llu format
          static_cast<unsigned long long>(need), what);  // NOLINT(runtime/int): %llu format
    }
    if (r.size() > need) {
      // readable, but the extra bytes mean the per-tree slices are not where
      // this build computes them: say so rather than serve silent nonsense
      Log::Warning(
          "FALB: the %s section is %llu bytes where this model's trees need "
          "%llu -- the per-tree statistics may not belong to their trees.",
          what, static_cast<unsigned long long>(r.size()),  // NOLINT(runtime/int): %llu format
          static_cast<unsigned long long>(need));  // NOLINT(runtime/int): %llu format
    }
  };
  const uint64_t stats_lw_base = 0;
  uint64_t stats_lcnt_base = 0;
  uint64_t stats_iw_base = 0;
  uint64_t stats_icnt_base = 0;
  if (has_stats) {
    uint64_t lw_bytes = 0, lcnt_bytes = 0, iw_bytes = 0, icnt_bytes = 0, stats_bytes = 0;
    if (!CheckedMulU64(total_leaves, sizeof(double), &lw_bytes) ||
        !CheckedMulU64(total_leaves, sizeof(int32_t), &lcnt_bytes) ||
        !CheckedMulU64(total_nodes, sizeof(double), &iw_bytes) ||
        !CheckedMulU64(total_nodes, sizeof(int32_t), &icnt_bytes) ||
        !CheckedAddU64(stats_lw_base, lw_bytes, &stats_lcnt_base) ||
        !CheckedAddU64(stats_lcnt_base, lcnt_bytes, &stats_iw_base) ||
        !CheckedAddU64(stats_iw_base, iw_bytes, &stats_icnt_base) ||
        !CheckedAddU64(stats_icnt_base, icnt_bytes, &stats_bytes)) {
      Log::Fatal("FALB: corrupt model -- stats section size overflows");
    }
    check_by_count(section_reader(kSecStats), stats_bytes, "stats");
  }
  const uint64_t diag_sg_base = 0;
  uint64_t diag_iv_base = 0;
  if (has_diag) {
    uint64_t sg_bytes = 0, iv_bytes = 0, diagnostics_bytes = 0;
    if (!CheckedMulU64(total_nodes, sizeof(float), &sg_bytes) ||
        !CheckedMulU64(total_nodes, sizeof(double), &iv_bytes) ||
        !CheckedAddU64(diag_sg_base, sg_bytes, &diag_iv_base) ||
        !CheckedAddU64(diag_iv_base, iv_bytes, &diagnostics_bytes)) {
      Log::Fatal("FALB: corrupt model -- diagnostics section size overflows");
    }
    check_by_count(section_reader(kSecDiagnostics), diagnostics_bytes, "diagnostics");
  }

  auto elem_size = [](uint32_t d) -> size_t {
    switch (d) {
      case kDTypeU8: case kDTypeI8: return 1;
      case kDTypeU16: case kDTypeI16: return 2;
      case kDTypeU32: case kDTypeI32: case kDTypeF32: return 4;
      default: return 8;
    }
  };

  uint32_t cb_dtype = kDTypeU32;
  ByteReader cb_r(nullptr, 0);
  ByteReader ct_r(nullptr, 0);
  if (any_cat_tree) {
    cb_dtype = need(kSecCatBoundaries).dtype;
    cb_r = section_reader(kSecCatBoundaries);
    ct_r = section_reader(kSecCatThreshold);
  }
  uint64_t ob_bnd_total = 0;
  uint64_t ob_term_total = 0;
  std::vector<uint32_t> ob_counts;
  std::vector<size_t> ob_bnd_offsets;
  std::vector<size_t> ob_term_offsets;
  ByteReader ob_bnd_r(nullptr, 0), ob_feat_r(nullptr, 0), ob_wt_r(nullptr, 0), ob_imp_r(nullptr, 0);
  if (has_oblique) {
    ByteReader oc_r = section_reader(kSecObliqueTreeCounts);
    const auto oc_view = oc_r.View<uint32_t>(0, num_trees, "oblique_tree_counts");
    ob_counts.resize(num_trees);
    oc_view.CopyTo(ob_counts.data());
    ob_bnd_r = section_reader(kSecObliqueBoundaries);
    ob_feat_r = section_reader(kSecObliqueFeatures);
    ob_wt_r = section_reader(kSecObliqueWeights);
    ob_imp_r = section_reader(kSecObliqueImputes);
    ob_bnd_offsets.assign(num_trees, 0);
    ob_term_offsets.assign(num_trees, 0);
    const uint64_t max_ob_bounds = ob_bnd_r.size() / sizeof(uint32_t);
    const uint64_t max_ob_terms = std::min({
        ob_feat_r.size() / sizeof(uint32_t),
        ob_wt_r.size() / sizeof(double),
        ob_imp_r.size() / sizeof(double),
    });
    uint64_t bnd_cur = 0;
    uint64_t term_cur = 0;
    for (uint64_t ti = 0; ti < num_trees; ++ti) {
      ob_bnd_offsets[ti] = static_cast<size_t>(bnd_cur);
      ob_term_offsets[ti] = static_cast<size_t>(term_cur);
      const uint32_t nob = ob_counts[ti];
      if (nob > static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
          nob > recs[ti].num_leaves - 1) {
        Log::Fatal("FALB: corrupt model -- tree %llu has invalid oblique count %u for %u leaves",
                   static_cast<unsigned long long>(ti), nob,  // NOLINT(runtime/int): %llu format
                   recs[ti].num_leaves);
      }
      if (nob > 0) {
        const uint64_t n_bound = static_cast<uint64_t>(nob) + 1;
        if (!CheckedSliceInBounds(bnd_cur, n_bound, max_ob_bounds)) {
          Log::Fatal("FALB: corrupt model -- tree %llu oblique_boundaries exceed section size",
                     static_cast<unsigned long long>(ti));  // NOLINT(runtime/int): %llu format
        }
        const uint64_t last_b_off = ob_bnd_r.RequireSliceOffset(
            0, bnd_cur + nob, 1, max_ob_bounds, sizeof(uint32_t), "oblique_boundaries");
        const auto last_b = ob_bnd_r.View<uint32_t>(last_b_off, 1, "oblique_boundaries");
        const uint64_t n_terms = static_cast<uint64_t>(last_b[0]);
        if (!CheckedSliceInBounds(term_cur, n_terms, max_ob_terms)) {
          Log::Fatal("FALB: corrupt model -- tree %llu oblique terms exceed section size",
                     static_cast<unsigned long long>(ti));  // NOLINT(runtime/int): %llu format
        }
        bnd_cur += n_bound;
        term_cur += n_terms;
      }
    }
    ob_bnd_r.Require(0, bnd_cur, sizeof(uint32_t), "oblique_boundaries");
    ob_feat_r.Require(0, term_cur, sizeof(uint32_t), "oblique_features");
    ob_wt_r.Require(0, term_cur, sizeof(double), "oblique_weights");
    ob_imp_r.Require(0, term_cur, sizeof(double), "oblique_imputes");
    ob_bnd_total = bnd_cur;
    ob_term_total = term_cur;
  }
  uint64_t lin_leaf_total = 0;
  uint64_t lin_term_total = 0;
  std::vector<uint8_t> lin_flags;
  std::vector<size_t> lin_leaf_offsets;
  std::vector<size_t> lin_term_offsets;
  ByteReader lin_const_r(nullptr, 0), lin_nfeat_r(nullptr, 0), lin_feat_r(nullptr, 0), lin_coeff_r(nullptr, 0);
  bool any_linear_tree = false;
  if (has_linear) {
    ByteReader lf_r = section_reader(kSecLinearTreeFlags);
    const auto lf_view = lf_r.View<uint8_t>(0, num_trees, "linear_tree_flags");
    lin_flags.resize(num_trees);
    lf_view.CopyTo(lin_flags.data());
    lin_const_r = section_reader(kSecLinearLeafConsts);
    lin_nfeat_r = section_reader(kSecLinearLeafNumFeats);
    lin_feat_r = section_reader(kSecLinearFeatures);
    lin_coeff_r = section_reader(kSecLinearCoeffs);
    lin_leaf_offsets.assign(num_trees, 0);
    lin_term_offsets.assign(num_trees, 0);
    const uint64_t max_lin_leaves = std::min(
        lin_const_r.size() / sizeof(double),
        lin_nfeat_r.size() / sizeof(uint32_t));
    const uint64_t max_terms = std::min(
        lin_feat_r.size() / sizeof(int32_t),
        lin_coeff_r.size() / sizeof(double));
    uint64_t l_cur = 0;
    uint64_t t_cur = 0;
    for (uint64_t ti = 0; ti < num_trees; ++ti) {
      lin_leaf_offsets[ti] = static_cast<size_t>(l_cur);
      lin_term_offsets[ti] = static_cast<size_t>(t_cur);
      if (lin_flags[ti] > 1u) {
        Log::Fatal("FALB: corrupt model -- linear_tree_flags[%llu]=%u (expected 0 or 1)",
                   static_cast<unsigned long long>(ti), static_cast<unsigned>(lin_flags[ti]));  // NOLINT(runtime/int)
      }
      if (lin_flags[ti] != 0u) {
        any_linear_tree = true;
        if (recs[ti].leaf_dim != 1) {
          Log::Fatal("FALB: corrupt model -- linear tree %llu has leaf_dim=%u (expected 1)",
                     static_cast<unsigned long long>(ti), recs[ti].leaf_dim);  // NOLINT(runtime/int): %llu format
        }
        const uint64_t nl = static_cast<uint64_t>(recs[ti].num_leaves);
        const uint64_t nf_off = lin_nfeat_r.RequireSliceOffset(
            0, l_cur, nl, max_lin_leaves, sizeof(uint32_t), "linear_leaf_num_feats");
        const auto nf_view = lin_nfeat_r.View<uint32_t>(nf_off, nl, "linear_leaf_num_feats");
        for (uint64_t l = 0; l < nl; ++l) {
          const uint64_t nf = static_cast<uint64_t>(nf_view[static_cast<size_t>(l)]);
          if (!CheckedSliceInBounds(t_cur, nf, max_terms)) {
            Log::Fatal("FALB: corrupt model -- linear tree %llu leaf %llu term count exceeds section size",
                       static_cast<unsigned long long>(ti),  // NOLINT(runtime/int): %llu format
                       static_cast<unsigned long long>(l));  // NOLINT(runtime/int): %llu format
          }
          t_cur += nf;
        }
        l_cur += nl;
      }
    }
    lin_const_r.Require(0, l_cur, sizeof(double), "linear_leaf_consts");
    lin_feat_r.Require(0, t_cur, sizeof(int32_t), "linear_features");
    lin_coeff_r.Require(0, t_cur, sizeof(double), "linear_coeffs");
    lin_leaf_total = l_cur;
    lin_term_total = t_cur;
  }
  ByteReader st_r = has_stats ? section_reader(kSecStats) : ByteReader(nullptr, 0);
  ByteReader dg_r = has_diag ? section_reader(kSecDiagnostics) : ByteReader(nullptr, 0);
  ByteReader lvar_r = has_leaf_var ? section_reader(kSecLeafVar) : ByteReader(nullptr, 0);
  if (has_leaf_var) {
    const auto lvar_it = sec.find(kSecLeafVar);
    if (lvar_it == sec.end() || lvar_it->second.dtype != kDTypeF64) {
      Log::Fatal("FALB: corrupt model -- kSecLeafVar must have dtype kDTypeF64");
    }
    lvar_r.Require(0, total_leaves, sizeof(double), "leaf_var");
    if (lvar_r.size() != total_leaves * sizeof(double)) {
      Log::Fatal("FALB: corrupt model -- kSecLeafVar byte length %zu != expected %zu",
                 lvar_r.size(), total_leaves * sizeof(double));
    }
  }

  models_.resize(static_cast<size_t>(num_trees));
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int64_t i_signed = 0; i_signed < static_cast<int64_t>(num_trees); ++i_signed) {
    OMP_LOOP_EX_BEGIN();
    const uint64_t i = static_cast<uint64_t>(i_signed);
    const TreeIndexRecord& rec = recs[i];
    const size_t n_node = rec.num_leaves - 1;
    const size_t n_leaf = rec.num_leaves;
    if (!CheckedSliceInBounds(rec.leaf_offset, n_leaf, total_leaves)) {
      Log::Fatal(
          "FALB: corrupt model -- tree %llu leaf_value slice [%llu, +%zu) lies "
          "outside its %llu-leaf array",
          static_cast<unsigned long long>(i),  // NOLINT(runtime/int): %llu format
          static_cast<unsigned long long>(rec.leaf_offset), n_leaf,  // NOLINT(runtime/int): %llu format
          static_cast<unsigned long long>(total_leaves));  // NOLINT(runtime/int): %llu format
    }
    if (n_leaf > std::numeric_limits<size_t>::max() / rec.leaf_dim ||
        rec.leaf_offset > std::numeric_limits<uint64_t>::max() / rec.leaf_dim) {
      Log::Fatal(
          "FALB: corrupt model -- tree %llu leaf dimensions overflow "
          "(num_leaves=%zu, leaf_dim=%u, leaf_offset=%llu)",
          static_cast<unsigned long long>(i), n_leaf, rec.leaf_dim,  // NOLINT(runtime/int): %llu format
          static_cast<unsigned long long>(rec.leaf_offset));  // NOLINT(runtime/int): %llu format
    }
    const size_t n_leaf_value = n_leaf * rec.leaf_dim;
    const uint64_t leaf_value_offset = rec.leaf_offset * rec.leaf_dim;

    size_t leaf_value_element_size = 0;
    if (lv.dtype == kDTypeF32) {
      leaf_value_element_size = sizeof(float);
    } else if (lv.dtype == kDTypeF64) {
      leaf_value_element_size = sizeof(double);
    } else {
      Log::Fatal("FALB: leaf_value has dtype %s, which this build cannot read",
                 DTypeName(lv.dtype));
    }
    if (leaf_value_offset >
        std::numeric_limits<uint64_t>::max() / leaf_value_element_size) {
      Log::Fatal(
          "FALB: corrupt model -- tree %llu leaf_value byte offset overflows",
          static_cast<unsigned long long>(i));  // NOLINT(runtime/int): %llu format
    }
    const uint64_t lv_byte_offset = leaf_value_offset * leaf_value_element_size;
    lv_r.Require(lv_byte_offset, n_leaf_value, leaf_value_element_size, "leaf_value");

    auto require_nodes = [&](const ByteReader& reader, uint32_t dtype, const char* name) {
      return reader.RequireSliceOffset(0, rec.node_offset, n_node, total_nodes,
                                       elem_size(dtype), name);
    };
    const uint64_t sf_off = require_nodes(sf_r, sf.dtype, "split_feature");
    const uint64_t lc_off = require_nodes(lc_r, lc.dtype, "left_child");
    const uint64_t rc_off = require_nodes(rc_r, rc.dtype, "right_child");
    const uint64_t ti_off = require_nodes(ti_r, ti.dtype, "threshold index");
    const uint64_t dt_off = dt_r.RequireSliceOffset(
        0, rec.node_offset, n_node, total_nodes, sizeof(int8_t), "decision_type");

    std::vector<int> split_feature, left_child, right_child;
    std::vector<double> threshold(n_node);
    std::vector<int8_t> decision_type(n_node);
    std::vector<double> leaf_value(n_leaf_value);

    ReadWidened(sf_r, sf_off, n_node, sf.dtype, "split_feature", &split_feature);
    ReadWidened(lc_r, lc_off, n_node, lc.dtype, "left_child", &left_child);
    ReadWidened(rc_r, rc_off, n_node, rc.dtype, "right_child", &right_child);
    {
      const auto p = dt_r.View<int8_t>(dt_off, n_node, "decision_type");
      p.CopyTo(decision_type.data());
    }
    if (lv.dtype == kDTypeF32) {
      const auto p = lv_r.View<float>(lv_byte_offset, n_leaf_value, "leaf_value");
      for (size_t l = 0; l < n_leaf_value; ++l) {
        leaf_value[l] = static_cast<double>(p[l]);
      }
    } else if (lv.dtype == kDTypeF64) {
      const auto p = lv_r.View<double>(lv_byte_offset, n_leaf_value, "leaf_value");
      p.CopyTo(leaf_value.data());
    }
    {
      std::vector<uint32_t> tidx;
      ReadWidened(ti_r, ti_off, n_node, ti.dtype, "threshold index", &tidx);
      for (size_t n = 0; n < n_node; ++n) {
        if ((decision_type[n] & kCategoricalMask) > 0) {
          threshold[n] = static_cast<double>(tidx[n]);  // cat_threshold index
          continue;
        }
        const int f = split_feature[n];
        if (f < 0 || static_cast<size_t>(f) + 1 >= dict_n_off) {
          Log::Fatal("FALB: corrupt model -- feature %d out of dictionary range", f);
        }
        const uint64_t pos = static_cast<uint64_t>(dict_off[f]) + tidx[n];
        if (pos >= dict_off[f + 1] || pos >= dict_n_val) {
          Log::Fatal("FALB: corrupt model -- threshold index %u out of range for feature %d",
                     tidx[n], f);
        }
        threshold[n] = dict_val[pos];
      }
    }

    auto tree = TreeIO::MakeShell(static_cast<int>(rec.num_leaves),
                                 static_cast<int>(rec.num_cat), false,
                                 static_cast<int>(rec.leaf_dim));
    TreeIO::SetStructure(tree.get(), std::move(split_feature), std::move(threshold),
                         std::move(decision_type), std::move(left_child),
                         std::move(right_child), std::move(leaf_value),
                         static_cast<int>(rec.leaf_dim), rec.shrinkage, -1);

    if (has_cat && rec.num_cat > 0) {
      const size_t n_bound = static_cast<size_t>(rec.num_cat) + 1;
      if (rec.cat_boundary_offset > std::numeric_limits<uint64_t>::max() / sizeof(uint32_t) ||
          rec.cat_threshold_offset > std::numeric_limits<uint64_t>::max() / sizeof(uint32_t)) {
        Log::Fatal("FALB: corrupt model -- cat_boundary or cat_threshold byte offset overflows");
      }
      std::vector<int> cat_boundaries;
      ReadWidened(cb_r, rec.cat_boundary_offset * sizeof(uint32_t), n_bound,
                  cb_dtype, "cat_boundaries", &cat_boundaries);
      if (cat_boundaries.front() != 0) {
        Log::Fatal("FALB: corrupt model -- cat_boundaries must start at zero");
      }
      for (size_t b = 1; b < cat_boundaries.size(); ++b) {
        if (cat_boundaries[b] < cat_boundaries[b - 1]) {
          Log::Fatal("FALB: corrupt model -- cat_boundaries must be nonnegative and monotonic");
        }
      }
      const size_t n_thr = static_cast<size_t>(cat_boundaries.back());
      // View range-checks the section before the vector is sized: the last
      // boundary is a file field, and allocating first let a corrupt one ask
      // for up to 8 GiB
      const auto p = ct_r.View<uint32_t>(
          rec.cat_threshold_offset * sizeof(uint32_t), n_thr, "cat_threshold");
      std::vector<uint32_t> cat_threshold(n_thr);
      p.CopyTo(cat_threshold.data());
      TreeIO::SetCategorical(tree.get(), std::move(cat_boundaries), std::move(cat_threshold));
    }

    if (has_oblique && ob_counts[i] > 0) {
      const uint32_t nob = ob_counts[i];
      const size_t n_bound = static_cast<size_t>(nob) + 1;
      const uint64_t ob_bnd_off = ob_bnd_r.RequireSliceOffset(
          0, ob_bnd_offsets[i], n_bound, ob_bnd_total, sizeof(uint32_t), "oblique_boundaries");
      std::vector<int> ob_bnd;
      ReadWidened(ob_bnd_r, ob_bnd_off, n_bound, kDTypeU32, "oblique_boundaries", &ob_bnd);
      if (ob_bnd.empty() || ob_bnd.front() != 0) {
        Log::Fatal("FALB: corrupt model -- oblique_boundaries must start at 0");
      }
      for (size_t b = 1; b < ob_bnd.size(); ++b) {
        if (ob_bnd[b] <= ob_bnd[b - 1]) {
          Log::Fatal("FALB: corrupt model -- oblique_boundaries must be strictly increasing");
        }
      }
      const size_t n_terms = static_cast<size_t>(ob_bnd.back());
      const uint64_t ob_feat_off = ob_feat_r.RequireSliceOffset(
          0, ob_term_offsets[i], n_terms, ob_term_total, sizeof(uint32_t), "oblique_features");
      const uint64_t ob_wt_off = ob_wt_r.RequireSliceOffset(
          0, ob_term_offsets[i], n_terms, ob_term_total, sizeof(double), "oblique_weights");
      const uint64_t ob_imp_off = ob_imp_r.RequireSliceOffset(
          0, ob_term_offsets[i], n_terms, ob_term_total, sizeof(double), "oblique_imputes");
      std::vector<int> ob_feats;
      ReadWidened(ob_feat_r, ob_feat_off, n_terms, kDTypeU32, "oblique_features", &ob_feats);
      std::vector<double> ob_wts(n_terms), ob_imps(n_terms);
      ob_wt_r.View<double>(ob_wt_off, n_terms, "oblique_weights").CopyTo(ob_wts.data());
      ob_imp_r.View<double>(ob_imp_off, n_terms, "oblique_imputes").CopyTo(ob_imps.data());
      TreeIO::SetOblique(tree.get(), static_cast<int>(nob),
                         std::move(ob_bnd), std::move(ob_feats), std::move(ob_wts), std::move(ob_imps));
    }

    if (has_linear && lin_flags[i] != 0u) {
      const size_t l_off = lin_leaf_offsets[i];
      size_t t_off = lin_term_offsets[i];
      const uint64_t lc_off = lin_const_r.RequireSliceOffset(
          0, l_off, n_leaf, lin_leaf_total, sizeof(double), "linear_leaf_consts");
      const uint64_t ln_off = lin_nfeat_r.RequireSliceOffset(
          0, l_off, n_leaf, lin_leaf_total, sizeof(uint32_t), "linear_leaf_num_feats");
      std::vector<double> lconsts(n_leaf);
      lin_const_r.View<double>(lc_off, n_leaf, "linear_leaf_consts").CopyTo(lconsts.data());
      const auto nf_view = lin_nfeat_r.View<uint32_t>(ln_off, n_leaf, "linear_leaf_num_feats");
      std::vector<std::vector<int>> lfeats(n_leaf);
      std::vector<std::vector<double>> lcoeffs(n_leaf);
      for (size_t l = 0; l < n_leaf; ++l) {
        const size_t nf = static_cast<size_t>(nf_view[l]);
        if (nf > 0) {
          const uint64_t lf_off = lin_feat_r.RequireSliceOffset(
              0, t_off, nf, lin_term_total, sizeof(int32_t), "linear_features");
          const uint64_t lcf_off = lin_coeff_r.RequireSliceOffset(
              0, t_off, nf, lin_term_total, sizeof(double), "linear_coeffs");
          lfeats[l].resize(nf);
          lcoeffs[l].resize(nf);
          lin_feat_r.View<int32_t>(lf_off, nf, "linear_features").CopyTo(lfeats[l].data());
          lin_coeff_r.View<double>(lcf_off, nf, "linear_coeffs").CopyTo(lcoeffs[l].data());
          for (size_t k = 0; k < nf; ++k) {
            if (lfeats[l][k] < 0 || lfeats[l][k] > max_feature_idx_) {
              Log::Fatal("FALB: corrupt model -- linear tree %zu leaf %zu feature %d out of range [0, %d]",
                         i, l, lfeats[l][k], max_feature_idx_);
            }
          }
          t_off += nf;
        }
      }
      TreeIO::SetLinear(tree.get(), std::move(lconsts), std::move(lfeats), std::move(lcoeffs));
    }

    if (has_stats) {
      const uint64_t lw_off = st_r.RequireSliceOffset(
          stats_lw_base, rec.leaf_offset, n_leaf, total_leaves, sizeof(double), "leaf_weight");
      const uint64_t lcnt_off = st_r.RequireSliceOffset(
          stats_lcnt_base, rec.leaf_offset, n_leaf, total_leaves, sizeof(int32_t), "leaf_count");
      const uint64_t iw_off = st_r.RequireSliceOffset(
          stats_iw_base, rec.node_offset, n_node, total_nodes, sizeof(double), "internal_weight");
      const uint64_t icnt_off = st_r.RequireSliceOffset(
          stats_icnt_base, rec.node_offset, n_node, total_nodes, sizeof(int32_t), "internal_count");
      std::vector<double> leaf_weight(n_leaf), internal_weight(n_node);
      std::vector<int> leaf_count, internal_count;
      {
        const auto p = st_r.View<double>(lw_off, n_leaf, "leaf_weight");
        p.CopyTo(leaf_weight.data());
        const auto q = st_r.View<double>(iw_off, n_node, "internal_weight");
        q.CopyTo(internal_weight.data());
      }
      ReadWidened(st_r, lcnt_off, n_leaf, kDTypeI32, "leaf_count", &leaf_count);
      ReadWidened(st_r, icnt_off, n_node, kDTypeI32, "internal_count", &internal_count);
      TreeIO::SetStats(tree.get(), std::move(leaf_weight), std::move(leaf_count),
                       std::move(internal_weight), std::move(internal_count));
    }

    if (has_diag) {
      const uint64_t sg_off = dg_r.RequireSliceOffset(
          diag_sg_base, rec.node_offset, n_node, total_nodes, sizeof(float), "split_gain");
      const uint64_t iv_off = dg_r.RequireSliceOffset(
          diag_iv_base, rec.node_offset, n_node, total_nodes, sizeof(double), "internal_value");
      std::vector<float> split_gain(n_node);
      std::vector<double> internal_value(n_node);
      const auto p = dg_r.View<float>(sg_off, n_node, "split_gain");
      p.CopyTo(split_gain.data());
      const auto q = dg_r.View<double>(iv_off, n_node, "internal_value");
      q.CopyTo(internal_value.data());
      TreeIO::SetDiagnostics(tree.get(), std::move(split_gain), std::move(internal_value));
    }

    if (has_leaf_var) {
      const uint64_t lvar_off = lvar_r.RequireSliceOffset(
          0, rec.leaf_offset, n_leaf, total_leaves, sizeof(double), "leaf_var");
      std::vector<double> leaf_var(n_leaf);
      lvar_r.View<double>(lvar_off, n_leaf, "leaf_var").CopyTo(leaf_var.data());
      for (size_t l = 0; l < n_leaf; ++l) {
        if (!std::isfinite(leaf_var[l]) || leaf_var[l] < 0.0) {
          Log::Fatal("FALB: corrupt model -- tree %zu leaf_var[%zu]=%g is invalid", i, l, leaf_var[l]);
        }
      }
      TreeIO::SetLeafVar(tree.get(), std::move(leaf_var));
    }

    TreeIO::ZeroFillMissing(tree.get());
    models_[i] = std::move(tree);
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();

  ValidateLeafValueDimensions();
  linear_tree_ = any_linear_tree;
  ResetLazyShrinkage();
  InvalidateFlatForest();
  num_iteration_for_pred_ = static_cast<int>(models_.size()) / num_tree_per_iteration_;
  num_init_iteration_ = num_iteration_for_pred_;
  init_iterations_need_scoring_ = false;
  continued_from_averaged_rf_ = false;
  continued_from_init_score_ = false;
  refitted_dropped_init_score_ = false;
  boost_from_average_bias_.clear();
  shrink_factors_.clear();
  iter_ = 0;
  // TreeSHAP divides by each node's data_count, so a model saved without the
  // stats section would produce NaN/Inf contributions rather than fail. Record
  // it and refuse loudly at the point of use.
  falb_without_stats_ = !has_stats;
  // without diagnostics every split_gain is 0, and split importance counts
  // only splits with a positive gain: it would report zero for every feature
  falb_without_diagnostics_ = !has_diag;
  CheckLoadedForestTreeScales();
  return true;
}

}  // namespace Falcata
