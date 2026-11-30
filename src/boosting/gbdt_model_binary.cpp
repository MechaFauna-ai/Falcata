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

#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "falb.h"
#include "gbdt.h"

namespace Falcata {

namespace FALB {

/*! \brief direct access to Tree's arrays for both serialization directions. */
struct TreeIO {
  static int NumLeaves(const Tree& t) { return t.num_leaves_; }
  static int NumCat(const Tree& t) { return t.num_cat_; }
  static bool IsLinear(const Tree& t) { return t.is_linear_; }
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

/*! \brief per-feature dictionary of the distinct thresholds occurring in the
 *  trees. See docs/design/binary-model-format-plan.md §3.1: bin bounds are NOT
 *  in the model (feature_infos is only [min:max]), so the format carries its
 *  own codebook. Entries are the trees' own doubles copied verbatim, which
 *  makes the encoding exact by construction -- no grid to fall off, hence no
 *  whole-model raw-f64 fallback for refit or text-edited models. */
// Orders NaN after every number, all NaNs alike. std::less<double> is not a
// strict weak ordering once a NaN threshold is present (every comparison with
// it is false), and the set/map below then merge it with an unrelated value:
// a model with a NaN threshold -- it loads from text, where the split simply
// sends every value right -- predicted differently after a FALB round trip.
// Finite values keep their order, so the bytes of ordinary models are unchanged.
struct ThresholdLess {
  bool operator()(double a, double b) const {
    if (std::isnan(a)) return false;
    if (std::isnan(b)) return true;
    return a < b;
  }
};

class ThresholdDictionary {
 public:
  void Build(const std::vector<std::unique_ptr<Tree>>& models, int start,
             int end, int num_features) {
    per_feature_.assign(num_features + 1, {});
    for (int i = start; i < end; ++i) {
      const Tree& t = *models[i];
      const auto& feats = TreeIO::SplitFeature(t);
      const auto& thr = TreeIO::Threshold(t);
      const auto& dtype = TreeIO::DecisionType(t);
      const int n_node = TreeIO::NumLeaves(t) - 1;
      for (int n = 0; n < n_node; ++n) {
        // categorical nodes store a cat_threshold INDEX in threshold_, not a
        // value -- it must never enter the numeric dictionary
        if ((dtype[n] & kCategoricalMask) > 0) continue;
        const int f = feats[n];
        if (f < 0 || f > num_features) continue;
        per_feature_[f].insert(thr[n]);
      }
    }
    offsets_.assign(per_feature_.size() + 1, 0);
    for (size_t f = 0; f < per_feature_.size(); ++f) {
      for (double v : per_feature_[f]) values_.push_back(v);
      offsets_[f + 1] = static_cast<uint32_t>(values_.size());
      max_per_feature_ = std::max<size_t>(max_per_feature_, per_feature_[f].size());
    }
    // index lookup: value -> position within its feature's block
    index_.resize(per_feature_.size());
    for (size_t f = 0; f < per_feature_.size(); ++f) {
      uint32_t k = 0;
      for (double v : per_feature_[f]) index_[f][v] = k++;
    }
  }

  uint32_t IndexOf(int feature, double value) const {
    const auto& m = index_[ThresholdFeatureIndex(feature, index_.size())];
    auto it = m.find(value);
    if (it == m.end()) {
      Log::Fatal("FALB: threshold %.17g of feature %d missing from dictionary",
                 value, feature);
    }
    return it->second;
  }

  const std::vector<uint32_t>& offsets() const { return offsets_; }
  const std::vector<double>& values() const { return values_; }
  size_t max_per_feature() const { return max_per_feature_; }

 private:
  // std::map keeps a deterministic (sorted) order, so the same model always
  // produces byte-identical output
  std::vector<std::set<double, ThresholdLess>> per_feature_;
  std::vector<std::map<double, uint32_t, ThresholdLess>> index_;
  std::vector<uint32_t> offsets_;
  std::vector<double> values_;
  size_t max_per_feature_ = 0;
};

/*! \brief write `count` values narrowed to `dtype`. */
template <typename SrcT>
void WriteNarrowed(ByteWriter* w, const SrcT* src, size_t count, uint32_t dtype) {
  switch (dtype) {
    case kDTypeU8:
      for (size_t i = 0; i < count; ++i) w->Write(static_cast<uint8_t>(src[i]));
      break;
    case kDTypeU16:
      for (size_t i = 0; i < count; ++i) w->Write(static_cast<uint16_t>(src[i]));
      break;
    case kDTypeU32:
      for (size_t i = 0; i < count; ++i) w->Write(static_cast<uint32_t>(src[i]));
      break;
    case kDTypeI8:
      for (size_t i = 0; i < count; ++i) w->Write(static_cast<int8_t>(src[i]));
      break;
    case kDTypeI16:
      for (size_t i = 0; i < count; ++i) w->Write(static_cast<int16_t>(src[i]));
      break;
    case kDTypeI32:
      for (size_t i = 0; i < count; ++i) w->Write(static_cast<int32_t>(src[i]));
      break;
    default:
      Log::Fatal("FALB: cannot write dtype %s", DTypeName(dtype));
  }
}

/*! \brief number of internal nodes a tree of `num_leaves` leaves has. */
inline size_t NodeCount(int num_leaves) {
  return static_cast<size_t>(std::max(0, num_leaves - 1));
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
  for (size_t i = n; i < count; ++i) w->Write(static_cast<T>(0));
}

/*! \brief WriteCounted through a dtype narrowing. */
template <typename SrcT>
void WriteNarrowedCounted(ByteWriter* w, const std::vector<SrcT>& src,
                          size_t count, uint32_t dtype) {
  const size_t n = std::min(count, src.size());
  WriteNarrowed(w, src.data(), n, dtype);
  if (n < count) {
    const std::vector<SrcT> zeros(count - n, SrcT());
    WriteNarrowed(w, zeros.data(), zeros.size(), dtype);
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

  for (int i = start_model; i < num_used_model; ++i) {
    if (TreeIO::IsLinear(*models_[i])) {
      Log::Fatal(
          "FALB v1 cannot store linear trees (flag bit reserved). "
          "Save this model with save_model(..., format='txt') instead.");
    }
  }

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

  // ---- per-array sizing ----
  // Everything here scans exactly the nodes the tree HAS: a Tree's vectors may
  // be wider than num_leaves-1 (the CPU learner keeps them at the max_leaves it
  // reserved), and the slots past the end are not part of the model.
  bool any_cat = false;
  int max_feature = 0;
  int max_children_mag = 0;
  uint64_t max_cat_idx = 0;
  for (int i = start_model; i < num_used_model; ++i) {
    const Tree& t = *models_[i];
    any_cat = any_cat || TreeIO::NumCat(t) > 0;
    const size_t n_node = NodeCount(TreeIO::NumLeaves(t));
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

  // ---- build sections ----
  std::vector<SectionBuilder> sections;
  auto add_section = [&sections, compress_level](uint32_t id, uint32_t dtype,
                                                 ByteWriter&& w,
                                                 size_t shuffle_item = 0) {
    SectionBuilder sb;
    sb.entry.id = id;
    sb.entry.dtype = dtype;
    sb.entry.codec = kCodecRaw;
    sb.entry.shuffle = 0;
    sb.payload = std::move(w).release();
    sb.entry.raw_len = sb.payload.size();
    sb.entry.stored_len = sb.payload.size();
    if (compress_level > 0 && !sb.payload.empty()) {
      // byte-plane shuffle first when the array has multi-byte items: it is
      // what lets the entropy coder see the near-constant high-order bytes
      std::vector<char> staged;
      const char* src = sb.payload.data();
      if (shuffle_item > 1 && sb.payload.size() % shuffle_item == 0) {
        staged = ShuffleBytes(sb.payload.data(), sb.payload.size() / shuffle_item,
                              shuffle_item);
        src = staged.data();
        sb.entry.shuffle = static_cast<uint32_t>(shuffle_item);
      }
      uLongf bound = compressBound(static_cast<uLong>(sb.payload.size()));
      std::vector<char> out(bound);
      const int rc = compress2(reinterpret_cast<Bytef*>(out.data()), &bound,
                               reinterpret_cast<const Bytef*>(src),
                               static_cast<uLong>(sb.payload.size()),
                               compress_level);
      if (rc != Z_OK) Log::Fatal("FALB: zlib compression failed (%d)", rc);
      // keep whichever is actually smaller; a section that does not compress
      // stays raw and mmap-able
      if (static_cast<size_t>(bound) < sb.payload.size()) {
        out.resize(bound);
        sb.payload = std::move(out);
        sb.entry.codec = kCodecZlib;
        sb.entry.stored_len = sb.payload.size();
      } else {
        sb.entry.shuffle = 0;
      }
    }
    sections.push_back(std::move(sb));
  };

  {
    ByteWriter w;
    w.WriteBytes(meta.data(), meta.size());
    add_section(kSecMeta, kDTypeBytes, std::move(w), 1);
  }
  {
    ByteWriter w;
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
    ByteWriter feat_w, thr_w, dt_w, lc_w, rc_w, lv_w;
    for (int i = start_model; i < num_used_model; ++i) {
      const Tree& t = *models_[i];
      const size_t n_node = NodeCount(TreeIO::NumLeaves(t));
      const auto& feats = TreeIO::SplitFeature(t);
      const auto& thr = TreeIO::Threshold(t);
      const auto& dtypes = TreeIO::DecisionType(t);
      RequireWidth(feats.size(), n_node, "split_feature", i);
      RequireWidth(thr.size(), n_node, "threshold", i);
      RequireWidth(dtypes.size(), n_node, "decision_type", i);
      RequireWidth(TreeIO::LeftChild(t).size(), n_node, "left_child", i);
      RequireWidth(TreeIO::RightChild(t).size(), n_node, "right_child", i);
      RequireWidth(TreeIO::LeafValues(t).size(),
                   static_cast<size_t>(TreeIO::NumLeaves(t)) * TreeIO::LeafValueDim(t),
                   "leaf_value", i);
      WriteNarrowed(&feat_w, feats.data(), n_node, feat_dtype);
      for (size_t n = 0; n < n_node; ++n) {
        // categorical nodes carry a cat_threshold index in threshold_; store it
        // verbatim rather than through the numeric dictionary
        const uint32_t idx = ((dtypes[n] & kCategoricalMask) > 0)
            ? static_cast<uint32_t>(thr[n])
            : dict.IndexOf(feats[n], thr[n]);
        switch (thr_idx_dtype) {
          case kDTypeU8: thr_w.Write(static_cast<uint8_t>(idx)); break;
          case kDTypeU16: thr_w.Write(static_cast<uint16_t>(idx)); break;
          default: thr_w.Write(static_cast<uint32_t>(idx)); break;
        }
      }
      dt_w.WriteArray(dtypes.data(), n_node);
      WriteNarrowed(&lc_w, TreeIO::LeftChild(t).data(), n_node, child_dtype);
      WriteNarrowed(&rc_w, TreeIO::RightChild(t).data(), n_node, child_dtype);
      if (f32_leaves) {
        // opt-in and documented lossy (~6e-8 relative); f64 stays the default
        // so "predictions are bit-identical" remains the standard guarantee
        const auto& lv = TreeIO::LeafValues(t);
        const size_t num_leaf_values =
            static_cast<size_t>(TreeIO::NumLeaves(t)) * TreeIO::LeafValueDim(t);
        for (size_t l = 0; l < num_leaf_values; ++l) {
          lv_w.Write(static_cast<float>(lv[l]));
        }
      } else {
        const size_t num_leaf_values =
            static_cast<size_t>(TreeIO::NumLeaves(t)) * TreeIO::LeafValueDim(t);
        lv_w.WriteArray(TreeIO::LeafValues(t).data(), num_leaf_values);
      }
    }
    auto width = [](uint32_t d) -> size_t {
      switch (d) {
        case kDTypeU8: case kDTypeI8: return 1;
        case kDTypeU16: case kDTypeI16: return 2;
        case kDTypeU32: case kDTypeI32: case kDTypeF32: return 4;
        default: return 8;
      }
    };
    add_section(kSecSplitFeature, feat_dtype, std::move(feat_w), width(feat_dtype));
    add_section(kSecThresholdIdx, thr_idx_dtype, std::move(thr_w), width(thr_idx_dtype));
    add_section(kSecDecisionType, kDTypeI8, std::move(dt_w), 1);
    add_section(kSecLeftChild, child_dtype, std::move(lc_w), width(child_dtype));
    add_section(kSecRightChild, child_dtype, std::move(rc_w), width(child_dtype));
    add_section(kSecLeafValue, f32_leaves ? kDTypeF32 : kDTypeF64, std::move(lv_w),
                f32_leaves ? 4 : 8);
  }
  {
    ByteWriter off_w, val_w;
    off_w.WriteArray(dict.offsets().data(), dict.offsets().size());
    val_w.WriteArray(dict.values().data(), dict.values().size());
    add_section(kSecThresholdDictOffsets, kDTypeU32, std::move(off_w), 4);
    add_section(kSecThresholdDictValues, kDTypeF64, std::move(val_w), 8);
  }
  if (has_cat) {
    ByteWriter cb_w, ct_w;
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
  if (with_stats) {
    ByteWriter w;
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

  // ---- container ----
  uint64_t flags = kFlagNone;
  if (with_stats) flags |= kFlagHasStats;
  if (with_diagnostics) flags |= kFlagHasDiagnostics;
  if (has_cat) flags |= kFlagHasCategorical;

  ByteWriter out;
  out.WriteBytes(kMagic, 4);
  out.Write(static_cast<uint32_t>(kVersion));
  out.Write(flags);
  out.Write(static_cast<uint64_t>(num_trees));
  out.Write(static_cast<uint32_t>(sections.size()));
  out.Write(static_cast<uint32_t>(0));  // pad to 8-byte alignment
  const size_t table_offset = out.size();
  for (size_t i = 0; i < sections.size(); ++i) out.Write(sections[i].entry);

  for (size_t i = 0; i < sections.size(); ++i) {
    out.Align(8);  // raw sections stay 8-byte aligned so they are mmap-friendly
    sections[i].entry.offset = out.size();
    out.WriteBytes(sections[i].payload.data(), sections[i].payload.size());
    // This section is now owned by out; release its duplicate before growing
    // the container further or making the final string copy.
    std::vector<char>().swap(sections[i].payload);
    out.PatchAt(table_offset + i * sizeof(SectionEntry), sections[i].entry);
  }

  const auto& buf = out.buffer();
  return std::string(buf.data(), buf.size());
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
    uLongf out_len = static_cast<uLongf>(e.raw_len);
    const int rc = uncompress(reinterpret_cast<Bytef*>(out.data()), &out_len,
                              reinterpret_cast<const Bytef*>(stored),
                              static_cast<uLong>(e.stored_len));
    if (rc != Z_OK || out_len != e.raw_len) {
      Log::Fatal("FALB: corrupt model -- section %u failed to decompress (%d)",
                 e.id, rc);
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
  const bool has_stats = (flags & kFlagHasStats) != 0;
  const bool has_diag = (flags & kFlagHasDiagnostics) != 0;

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
      if (has_cat && recs[i].num_cat > 0) {
        any_cat_tree = true;
      }
      total_nodes += recs[i].num_leaves - 1;
      total_leaves += recs[i].num_leaves;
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
    if (has_stats) {
      section_ids.push_back(kSecStats);
    }
    if (has_diag) {
      section_ids.push_back(kSecDiagnostics);
    }
    struct ZlibJob {
      SectionEntry entry;
      const char* stored;
    };
    std::vector<ZlibJob> jobs;
    for (uint32_t id : section_ids) {
      auto it = sec.find(id);
      if (it == sec.end() || it->second.codec != kCodecZlib || owned.count(id)) {
        continue;
      }
      const SectionEntry& e = it->second;
      const char* stored = r.Bytes(e.offset, e.stored_len, "section");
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
  if (has_stats) {
    check_by_count(section_reader(kSecStats),
                   total_leaves * (sizeof(double) + sizeof(int32_t)) +
                       total_nodes * (sizeof(double) + sizeof(int32_t)),
                   "stats");
  }
  if (has_diag) {
    check_by_count(section_reader(kSecDiagnostics),
                   total_nodes * (sizeof(float) + sizeof(double)), "diagnostics");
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
  ByteReader st_r = has_stats ? section_reader(kSecStats) : ByteReader(nullptr, 0);
  ByteReader dg_r = has_diag ? section_reader(kSecDiagnostics) : ByteReader(nullptr, 0);

  models_.resize(static_cast<size_t>(num_trees));
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int64_t i_signed = 0; i_signed < static_cast<int64_t>(num_trees); ++i_signed) {
    OMP_LOOP_EX_BEGIN();
    const uint64_t i = static_cast<uint64_t>(i_signed);
    const TreeIndexRecord& rec = recs[i];
    const size_t n_node = rec.num_leaves - 1;
    const size_t n_leaf = rec.num_leaves;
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
    lv_r.Require(leaf_value_offset * leaf_value_element_size, n_leaf_value,
                 leaf_value_element_size, "leaf_value");

    auto require_nodes = [&](const ByteReader& reader, uint32_t dtype, const char* name) {
      const size_t width = elem_size(dtype);
      if (rec.node_offset > std::numeric_limits<uint64_t>::max() / width) {
        Log::Fatal("FALB: corrupt model -- %s byte offset overflows", name);
      }
      reader.Require(rec.node_offset * width, n_node, width, name);
    };
    require_nodes(sf_r, sf.dtype, "split_feature");
    require_nodes(lc_r, lc.dtype, "left_child");
    require_nodes(rc_r, rc.dtype, "right_child");
    require_nodes(ti_r, ti.dtype, "threshold index");
    dt_r.Require(rec.node_offset, n_node, sizeof(int8_t), "decision_type");

    std::vector<int> split_feature, left_child, right_child;
    std::vector<double> threshold(n_node);
    std::vector<int8_t> decision_type(n_node);
    std::vector<double> leaf_value(n_leaf_value);

    ReadWidened(sf_r, rec.node_offset * elem_size(sf.dtype), n_node,
                sf.dtype, "split_feature", &split_feature);
    ReadWidened(lc_r, rec.node_offset * elem_size(lc.dtype), n_node,
                lc.dtype, "left_child", &left_child);
    ReadWidened(rc_r, rec.node_offset * elem_size(rc.dtype), n_node,
                rc.dtype, "right_child", &right_child);
    {
      const auto p = dt_r.View<int8_t>(rec.node_offset, n_node, "decision_type");
      p.CopyTo(decision_type.data());
    }
    if (lv.dtype == kDTypeF32) {
      const auto p = lv_r.View<float>(leaf_value_offset * sizeof(float), n_leaf_value,
                                        "leaf_value");
      for (size_t l = 0; l < n_leaf_value; ++l) {
        leaf_value[l] = static_cast<double>(p[l]);
      }
    } else if (lv.dtype == kDTypeF64) {
      const auto p = lv_r.View<double>(leaf_value_offset * sizeof(double), n_leaf_value,
                                          "leaf_value");
      p.CopyTo(leaf_value.data());
    }
    {
      std::vector<uint32_t> tidx;
      ReadWidened(ti_r, rec.node_offset * elem_size(ti.dtype), n_node,
                  ti.dtype, "threshold index", &tidx);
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

    if (has_stats) {
      const uint64_t lw_base = 0;
      const uint64_t lcnt_base = lw_base + total_leaves * sizeof(double);
      const uint64_t iw_base = lcnt_base + total_leaves * sizeof(int32_t);
      const uint64_t icnt_base = iw_base + total_nodes * sizeof(double);
      std::vector<double> leaf_weight(n_leaf), internal_weight(n_node);
      std::vector<int> leaf_count, internal_count;
      {
        const auto p = st_r.View<double>(lw_base + rec.leaf_offset * sizeof(double),
                                            n_leaf, "leaf_weight");
        p.CopyTo(leaf_weight.data());
        const auto q = st_r.View<double>(iw_base + rec.node_offset * sizeof(double),
                                            n_node, "internal_weight");
        q.CopyTo(internal_weight.data());
      }
      ReadWidened(st_r, lcnt_base + rec.leaf_offset * sizeof(int32_t), n_leaf,
                  kDTypeI32, "leaf_count", &leaf_count);
      ReadWidened(st_r, icnt_base + rec.node_offset * sizeof(int32_t), n_node,
                  kDTypeI32, "internal_count", &internal_count);
      TreeIO::SetStats(tree.get(), std::move(leaf_weight), std::move(leaf_count),
                       std::move(internal_weight), std::move(internal_count));
    }

    if (has_diag) {
      const uint64_t iv_base = total_nodes * sizeof(float);
      std::vector<float> split_gain(n_node);
      std::vector<double> internal_value(n_node);
      const auto p = dg_r.View<float>(rec.node_offset * sizeof(float),
                                        n_node, "split_gain");
      p.CopyTo(split_gain.data());
      const auto q = dg_r.View<double>(iv_base + rec.node_offset * sizeof(double),
                                          n_node, "internal_value");
      q.CopyTo(internal_value.data());
      TreeIO::SetDiagnostics(tree.get(), std::move(split_gain), std::move(internal_value));
    }

    TreeIO::ZeroFillMissing(tree.get());
    models_[i] = std::move(tree);
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();

  ValidateLeafValueDimensions();
  InvalidateFlatForest();
  num_iteration_for_pred_ = static_cast<int>(models_.size()) / num_tree_per_iteration_;
  num_init_iteration_ = num_iteration_for_pred_;
  iter_ = 0;
  // TreeSHAP divides by each node's data_count, so a model saved without the
  // stats section would produce NaN/Inf contributions rather than fail. Record
  // it and refuse loudly at the point of use.
  falb_without_stats_ = !has_stats;
  // without diagnostics every split_gain is 0, and split importance counts
  // only splits with a positive gain: it would report zero for every feature
  falb_without_diagnostics_ = !has_diag;
  return true;
}

}  // namespace Falcata
