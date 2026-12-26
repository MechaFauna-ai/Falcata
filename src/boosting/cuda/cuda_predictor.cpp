/*!
 * Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
 * See LICENSE file in the project root for license information.
 */
#include "cuda_predictor.hpp"
#include <Falcata/utils/quadrature_shap.h>
#include "../../io/cuda/cuda_cat_ctr_device.hpp"
#include "../../io/cuda/cuda_feature_pool_device.hpp"
#include "../../io/cuda/cuda_oblique_device.hpp"

#ifdef USE_CUDA

#include <Falcata/c_api.h>
#include <Falcata/falcata_plan.h>
#include <Falcata/tree.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <type_traits>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace Falcata {

/*! \brief reads the tree arrays the device layout is packed from (a friend of Tree) */
struct TreeDevicePacker {
  static int NumLeaves(const Tree& t) { return t.num_leaves_; }
  static int NumCat(const Tree& t) { return t.num_cat_; }
  static int NumOblique(const Tree& t) { return t.num_oblique_; }
  static int LeafDim(const Tree& t) { return t.leaf_value_dim_; }
  static bool IsLinear(const Tree& t) { return t.is_linear_; }
  static const std::vector<int>& SplitFeature(const Tree& t) { return t.split_feature_; }
  static const std::vector<double>& Threshold(const Tree& t) { return t.threshold_; }
  static const std::vector<int8_t>& DecisionType(const Tree& t) { return t.decision_type_; }
  static const std::vector<int>& LeftChild(const Tree& t) { return t.left_child_; }
  static const std::vector<int>& RightChild(const Tree& t) { return t.right_child_; }
  static const std::vector<int>& CatBoundaries(const Tree& t) { return t.cat_boundaries_; }
  static const std::vector<uint32_t>& CatThreshold(const Tree& t) { return t.cat_threshold_; }
  static double LeafValue(const Tree& t, int leaf, int k) {
    return t.leaf_value_dim_ > 1 ? t.leaf_values_vec_[static_cast<size_t>(leaf) * t.leaf_value_dim_ + k]
                                 : t.leaf_value_[leaf];
  }
  static double LeafConst(const Tree& t, int leaf) { return t.leaf_const_[leaf]; }
  static const std::vector<double>& LeafCoeff(const Tree& t, int leaf) { return t.leaf_coeff_[leaf]; }
  static const std::vector<int>& LeafFeatures(const Tree& t, int leaf) { return t.leaf_features_[leaf]; }
  static int NodeCount(const Tree& t, int node) { return t.internal_count_[node]; }
  static int LeafCount(const Tree& t, int leaf) { return t.leaf_count_[leaf]; }
  static double ExpectedValue(const Tree& t) { return t.ExpectedValue(); }
};

namespace {

// the largest float that is not above t: for every float x, (double)x <= t exactly when x <= FloatThresholdBelow(t)
float FloatThresholdBelow(double t) {
  float f = static_cast<float>(t);
  if (static_cast<double>(f) > t) {
    f = std::nextafter(f, -std::numeric_limits<float>::infinity());
  }
  return f;
}

template <typename T>
T ThresholdFor(double t);
template <>
float ThresholdFor<float>(double t) { return FloatThresholdBelow(t); }
template <>
double ThresholdFor<double>(double t) { return t; }

template <typename T>
void SetThresholdBits(T* threshold, uint32_t bits);
template <>
void SetThresholdBits<float>(float* threshold, uint32_t bits) { std::memcpy(threshold, &bits, sizeof(bits)); }
template <>
void SetThresholdBits<double>(double* threshold, uint32_t bits) {
  // the low word on the device is __double2loint: the low 32 bits of the IEEE pattern
  const uint64_t pattern = bits;
  std::memcpy(threshold, &pattern, sizeof(pattern));
}

template <typename T>
CompactSlot<T> LeafSlot(double value);
template <>
CompactSlot<float> LeafSlot<float>(double value) {
  uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  CompactSlot<float> s;
  s.lo = static_cast<uint32_t>(bits);
  s.meta = static_cast<uint32_t>(bits >> 32);
  return s;
}
template <>
CompactSlot<double> LeafSlot<double>(double value) {
  CompactSlot<double> s;
  s.value = value;
  s.meta = 0;
  s.pad = 0;
  return s;
}

template <typename T>
CompactSlot<T> InternalSlot(T threshold, uint32_t meta);
template <>
CompactSlot<float> InternalSlot<float>(float threshold, uint32_t meta) {
  CompactSlot<float> s;
  std::memcpy(&s.lo, &threshold, sizeof(threshold));
  s.meta = meta;
  return s;
}
template <>
CompactSlot<double> InternalSlot<double>(double threshold, uint32_t meta) {
  CompactSlot<double> s;
  s.value = threshold;
  s.meta = meta;
  s.pad = 0;
  return s;
}

// a categorical node keeps its range index where the threshold would be (the low word for doubles, as ThresholdBits)
template <typename T>
void SetRangeBits(CompactSlot<T>* slot, uint32_t range);
template <>
void SetRangeBits<float>(CompactSlot<float>* slot, uint32_t range) { slot->lo = range; }
template <>
void SetRangeBits<double>(CompactSlot<double>* slot, uint32_t range) {
  const uint64_t pattern = range;
  std::memcpy(&slot->value, &pattern, sizeof(pattern));
}

template <typename T>
int64_t VectorBytes(const CUDAVector<T>& v) {
  return static_cast<int64_t>(v.Size() * sizeof(T));
}

// restores the calling thread's current device: a prediction must not move the caller's (e.g. CuPy's) device
class DeviceGuard {
 public:
  explicit DeviceGuard(int device_id) {
    Check(cudaGetDevice(&previous_));
    current_ = previous_;
    if (device_id >= 0 && device_id != previous_) {
      Check(cudaSetDevice(device_id));
      current_ = device_id;
      changed_ = true;
    }
  }
  ~DeviceGuard() {
    if (changed_) {
      cudaSetDevice(previous_);
    }
  }
  int device() const { return current_; }

 private:
  // an invalid device (e.g. gpu_device_id) is raised, after clearing the runtime's last error: left set, it would fail
  // the next unrelated CUDA call of the process
  static void Check(cudaError_t code) {
    if (code != cudaSuccess) {
      cudaGetLastError();
      CUDASUCCESS_OR_FATAL(code);
    }
  }

  int previous_ = 0;
  int current_ = 0;
  bool changed_ = false;
};



}  // namespace

/*!
 * \brief every tree of a model, packed for one device, one threshold precision and one layout: the node layout
 *        (PackedNode, with what leaf indices, feature contributions and linear leaves need) or the compact one
 *        (CompactSlot, raw scores of both default and deterministic modes); immutable once built. A model the compact
 *        layout cannot hold gives an empty compact forest (fits() is false).
 */
class CUDAPackedForest {
 public:
  CUDAPackedForest(const Boosting* boosting, bool double_thresholds, bool compact)
      : double_thresholds_(double_thresholds), compact_(compact) {
    Boosting::PredictRange all;
    all.start_iteration = 0;
    all.num_iteration = boosting->GetCurrentIteration();
    const Boosting::TreeRangeView view = boosting->TreesInRange(all);
    num_trees_ = static_cast<int>(view.trees.size());
    leaf_dim_ = view.vector_leaf ? view.num_output : 1;
    if (compact) {
      fits_ = double_thresholds ? PackCompact<double>(view, &slots_double_) : PackCompact<float>(view, &slots_float_);
    } else if (double_thresholds) {
      Pack<double>(view, &nodes_double_);
    } else {
      Pack<float>(view, &nodes_float_);
    }
  }

  bool compact() const { return compact_; }
  bool fits() const { return fits_; }
  bool has_linear() const { return has_linear_; }
  bool has_categorical() const { return has_categorical_; }

  template <typename T>
  DeviceForestView<T> View() const;

  int64_t Bytes() const {
    return VectorBytes(nodes_float_) + VectorBytes(nodes_double_) + VectorBytes(slots_float_) +
           VectorBytes(slots_double_) + VectorBytes(slot_start_) + VectorBytes(tree_root_) +
           VectorBytes(tree_leaf_begin_) + VectorBytes(leaf_values_) + VectorBytes(node_zero_frac_) +
           VectorBytes(tree_has_zero_cover_) + VectorBytes(tree_quad_order_) + VectorBytes(tree_expected_) +
           VectorBytes(cat_words_) +
           VectorBytes(cat_range_) + VectorBytes(tree_is_linear_) + VectorBytes(linear_begin_) +
           VectorBytes(linear_const_) + VectorBytes(linear_coeff_) + VectorBytes(linear_feature_);
  }

  int num_trees() const { return num_trees_; }
  int max_depth() const { return max_depth_; }
  int num_used_features() const { return num_used_features_; }

 private:
  template <typename T>
  void Pack(const Boosting::TreeRangeView& view, CUDAVector<PackedNode<T>>* device_nodes) {
    using P = TreeDevicePacker;
    std::vector<PackedNode<T>> nodes;
    std::vector<int32_t> tree_root, tree_leaf_begin;
    int64_t num_leaves_total = 0;
    std::vector<double> leaf_values;
    std::vector<double2> node_zero_frac;
    std::vector<uint8_t> tree_has_zero_cover;
    std::vector<uint8_t> tree_quad_order;
    std::vector<double> tree_expected;
    std::vector<uint32_t> cat_words;
    std::vector<int64_t> cat_range;
    std::vector<uint8_t> tree_is_linear;
    std::vector<int64_t> linear_begin(1, 0);
    std::vector<double> linear_const, linear_coeff;
    std::vector<int32_t> linear_feature;
    int max_feature = -1;
    bool fast_nan_missing = true;
    for (const Tree* tree : view.trees) {
      const Tree& t = *tree;
      if (P::NumOblique(t) > 0) {
        Log::Fatal("CUDA predictor does not yet support sparse oblique trees; pass device='cpu'.");
      }
      const int num_leaves = P::NumLeaves(t);
      const bool linear = P::IsLinear(t);
      if (P::LeafDim(t) != leaf_dim_) {
        Log::Fatal("CUDA predictor: a tree stores %d values per leaf, the model %d", P::LeafDim(t), leaf_dim_);
      }
      // children become global indices: internal nodes offset by the nodes before this tree, leaves by the leaves
      const int64_t node_base = static_cast<int64_t>(nodes.size());
      const int64_t leaf_base = num_leaves_total;
      if (node_base + num_leaves > std::numeric_limits<int32_t>::max() ||
          leaf_base + num_leaves > std::numeric_limits<int32_t>::max()) {
        Log::Fatal("CUDA predictor: the model has more than 2^31 nodes or leaves");
      }
      auto global = [node_base, leaf_base](int child) {
        return static_cast<int32_t>(child >= 0 ? node_base + child : ~(leaf_base + ~child));
      };
      tree_root.push_back(num_leaves > 1 ? static_cast<int32_t>(node_base) : static_cast<int32_t>(~leaf_base));
      tree_leaf_begin.push_back(static_cast<int32_t>(leaf_base));
      bool tree_zero_cover = false;
      int tree_depth = 0;
      if (num_leaves > 1) {
        const auto& feature = P::SplitFeature(t);
        const auto& threshold = P::Threshold(t);
        const auto& decision = P::DecisionType(t);
        const auto& left = P::LeftChild(t);
        const auto& right = P::RightChild(t);
        for (int i = 0; i < num_leaves - 1; ++i) {
          PackedNode<T> n;
          if (feature[i] < 0 || static_cast<uint32_t>(feature[i]) > kNodeFeatureMask) {
            Log::Fatal("CUDA predictor: split feature %d is outside [0, %u]", feature[i], kNodeFeatureMask);
          }
          max_feature = std::max(max_feature, feature[i]);
          n.feature_flags = static_cast<uint32_t>(feature[i]);
          n.left = global(left[i]);
          n.right = global(right[i]);
          // Tree::GetLeaf takes the categorical branch only when the tree has categorical splits at all
          const bool categorical = P::NumCat(t) > 0 && (decision[i] & kCategoricalMask);
          if (categorical) {
            const auto& boundaries = P::CatBoundaries(t);
            const auto& bits = P::CatThreshold(t);
            const int cat_idx = static_cast<int>(threshold[i]);
            const uint32_t range = static_cast<uint32_t>(cat_range.size() / 2);
            cat_range.push_back(static_cast<int64_t>(cat_words.size()));
            cat_range.push_back(boundaries[cat_idx + 1] - boundaries[cat_idx]);
            cat_words.insert(cat_words.end(), bits.begin() + boundaries[cat_idx],
                             bits.begin() + boundaries[cat_idx + 1]);
            n.threshold = T(0);
            SetThresholdBits<T>(&n.threshold, range);
            n.feature_flags |= kNodeCategorical;
          } else {
            const T thr = ThresholdFor<T>(threshold[i]);
            n.threshold = thr;
            const uint32_t missing = static_cast<uint32_t>((decision[i] >> 2) & 3);
            if (missing != MissingType::NaN || std::isnan(thr)) {
              fast_nan_missing = false;
            }
            n.feature_flags |= missing << kNodeMissingShift;
            if (decision[i] & kDefaultLeftMask) {
              n.feature_flags |= kNodeDefaultLeft;
            }
          }
          nodes.push_back(n);
          const int ic = P::NodeCount(t, i);
          const int lc = left[i] >= 0 ? P::NodeCount(t, left[i]) : P::LeafCount(t, ~left[i]);
          const int rc = right[i] >= 0 ? P::NodeCount(t, right[i]) : P::LeafCount(t, ~right[i]);
          const double w = static_cast<double>(ic);
          node_zero_frac.push_back(double2{w > 0.0 ? (static_cast<double>(lc) / w) : 0.0,
                                           w > 0.0 ? (static_cast<double>(rc) / w) : 0.0});
          if (ic <= 0 || lc <= 0 || rc <= 0) {
            tree_zero_cover = true;
          }
        }
        // Exact maximum root-to-leaf edge count for this tree and across all trees.
        std::vector<std::pair<int, int>> stack(1, std::make_pair(0, 1));
        while (!stack.empty()) {
          const auto cur = stack.back();
          stack.pop_back();
          tree_depth = std::max(tree_depth, cur.second);
          if (left[cur.first] >= 0) stack.emplace_back(left[cur.first], cur.second + 1);
          if (right[cur.first] >= 0) stack.emplace_back(right[cur.first], cur.second + 1);
        }
        max_depth_ = std::max(max_depth_, tree_depth);
      }
      num_leaves_total += num_leaves;
      for (int leaf = 0; leaf < num_leaves; ++leaf) {
        for (int k = 0; k < leaf_dim_; ++k) {
          leaf_values.push_back(P::LeafValue(t, leaf, k));
        }
        if (linear) {
          const auto& coeff = P::LeafCoeff(t, leaf);
          const auto& feats = P::LeafFeatures(t, leaf);
          linear_const.push_back(P::LeafConst(t, leaf));
          linear_coeff.insert(linear_coeff.end(), coeff.begin(), coeff.end());
          linear_feature.insert(linear_feature.end(), feats.begin(), feats.end());
        } else {
          linear_const.push_back(0.0);
        }
        linear_begin.push_back(static_cast<int64_t>(linear_coeff.size()));
      }
      tree_is_linear.push_back(linear ? 1 : 0);
      tree_has_zero_cover.push_back(tree_zero_cover ? 1 : 0);
      tree_quad_order.push_back(static_cast<uint8_t>(QuadSHAP::SelectQuadOrder(tree_depth)));
      // TreeSHAP's base value; vector-leaf trees have none (their contributions are refused before any kernel)
      tree_expected.push_back(leaf_dim_ == 1 ? P::ExpectedValue(t) : 0.0);
      has_linear_ = has_linear_ || linear;
    }
    has_categorical_ = !cat_range.empty();
    num_used_features_ = max_feature + 1;
    fast_nan_missing_ = fast_nan_missing;
    if (cat_range.size() / 2 > std::numeric_limits<uint32_t>::max()) {
      Log::Fatal("CUDA predictor: more than 2^32 categorical splits");
    }
    for (int32_t f : linear_feature) {
      if (f < 0) {
        Log::Fatal("CUDA predictor: a linear leaf uses feature %d", f);
      }
    }
    // a CUDAVector of size 0 holds no pointer; kernels never read an empty array
    if (!nodes.empty()) device_nodes->InitFromHostVector(nodes);
    if (!tree_root.empty()) {
      tree_root_.InitFromHostVector(tree_root);
      tree_leaf_begin_.InitFromHostVector(tree_leaf_begin);
    }
    if (!leaf_values.empty()) leaf_values_.InitFromHostVector(leaf_values);
    if (!node_zero_frac.empty()) node_zero_frac_.InitFromHostVector(node_zero_frac);
    if (!tree_has_zero_cover.empty()) tree_has_zero_cover_.InitFromHostVector(tree_has_zero_cover);
    if (!tree_quad_order.empty()) tree_quad_order_.InitFromHostVector(tree_quad_order);
    if (!tree_expected.empty()) tree_expected_.InitFromHostVector(tree_expected);
    if (has_categorical_) {
      if (!cat_words.empty()) cat_words_.InitFromHostVector(cat_words);
      cat_range_.InitFromHostVector(cat_range);
    }
    if (has_linear_) {
      tree_is_linear_.InitFromHostVector(tree_is_linear);
      linear_begin_.InitFromHostVector(linear_begin);
      linear_const_.InitFromHostVector(linear_const);
      if (!linear_coeff.empty()) {
        linear_coeff_.InitFromHostVector(linear_coeff);
        linear_feature_.InitFromHostVector(linear_feature);
      }
    }
  }

  // the compact layout (CompactSlot): breadth-first slots per tree, leaf values in place, categorical bitsets as in
  // Pack; false (nothing uploaded) for a model it cannot hold
  template <typename T>
  bool PackCompact(const Boosting::TreeRangeView& view, CUDAVector<CompactSlot<T>>* device_slots) {
    using P = TreeDevicePacker;
    if (leaf_dim_ != 1) {
      return false;
    }
    int max_feature = 0;
    for (const Tree* tree : view.trees) {
      if (P::IsLinear(*tree) || P::NumOblique(*tree) > 0) {
        return false;
      }
      const auto& feature = P::SplitFeature(*tree);
      for (int i = 0; i + 1 < P::NumLeaves(*tree); ++i) {
        max_feature = std::max(max_feature, feature[i]);
      }
    }
    int feature_bits = 1;
    while ((static_cast<int64_t>(1) << feature_bits) <= max_feature) {
      ++feature_bits;
    }
    if (feature_bits > 20) {
      return false;
    }
    const int64_t max_offset = (static_cast<int64_t>(1) << (26 - feature_bits)) - 1;
    std::vector<CompactSlot<T>> slots;
    std::vector<int32_t> start;
    std::vector<uint32_t> cat_words;
    std::vector<int64_t> cat_range;
    start.assign(view.trees.size(), 0);
    struct Pending {
      int child;
      int depth;
    };
    std::vector<Pending> queue;
    // output by output (tree it * K + k for every iteration of output k, then output k + 1): a block of the default
    // mode walks one output's trees, which are then contiguous; slot_start keeps the tree order
    const size_t K = static_cast<size_t>(std::max(1, view.num_tree_per_iteration));
    const size_t num_iter = view.trees.size() / K;
    if (num_iter * K != view.trees.size()) {
      return false;
    }
    bool fast_nan_missing = true;
    for (size_t order = 0; order < view.trees.size(); ++order) {
      const size_t tree_index = (order % num_iter) * K + order / num_iter;
      const Tree& t = *view.trees[tree_index];
      const int num_leaves = P::NumLeaves(t);
      if (static_cast<int64_t>(slots.size()) + 2 * num_leaves > std::numeric_limits<int32_t>::max()) {
        return false;
      }
      if (num_leaves <= 1) {
        start[tree_index] = ~static_cast<int32_t>(slots.size());
        slots.push_back(LeafSlot<T>(P::LeafValue(t, 0, 0)));
        continue;
      }
      const auto& feature = P::SplitFeature(t);
      const auto& threshold = P::Threshold(t);
      const auto& decision = P::DecisionType(t);
      const auto& left = P::LeftChild(t);
      const auto& right = P::RightChild(t);
      // breadth first: the top levels of a tree share its first cache lines, and a node's two children are adjacent
      start[tree_index] = static_cast<int32_t>(slots.size());
      queue.assign(1, Pending{0, 0});
      for (size_t head = 0; head < queue.size(); ++head) {
        const Pending cur = queue[head];
        if (cur.child < 0) {
          slots.push_back(LeafSlot<T>(P::LeafValue(t, ~cur.child, 0)));
          max_depth_ = std::max(max_depth_, cur.depth);
          continue;
        }
        const int i = cur.child;
        const int64_t offset = static_cast<int64_t>(queue.size()) - static_cast<int64_t>(head);
        if (offset > max_offset) {
          return false;
        }
        uint32_t meta = static_cast<uint32_t>(feature[i]) | (static_cast<uint32_t>(offset) << feature_bits);
        if (left[i] < 0) meta |= kSlotLeftLeaf;
        if (right[i] < 0) meta |= kSlotRightLeaf;
        CompactSlot<T> node;
        // Tree::GetLeaf takes the categorical branch only when the tree has categorical splits at all
        if (P::NumCat(t) > 0 && (decision[i] & kCategoricalMask)) {
          const auto& boundaries = P::CatBoundaries(t);
          const auto& bits = P::CatThreshold(t);
          const int cat_idx = static_cast<int>(threshold[i]);
          const uint32_t range = static_cast<uint32_t>(cat_range.size() / 2);
          cat_range.push_back(static_cast<int64_t>(cat_words.size()));
          cat_range.push_back(boundaries[cat_idx + 1] - boundaries[cat_idx]);
          cat_words.insert(cat_words.end(), bits.begin() + boundaries[cat_idx], bits.begin() + boundaries[cat_idx + 1]);
          meta |= kSlotCategorical;
          node = InternalSlot<T>(T(0), meta);
          SetRangeBits<T>(&node, range);
        } else {
          const uint32_t missing = static_cast<uint32_t>((decision[i] >> 2) & 3);
          const T thr = ThresholdFor<T>(threshold[i]);
          if (missing != MissingType::NaN || std::isnan(thr)) {
            fast_nan_missing = false;
          }
          meta |= missing << kSlotMissingShift;
          if (decision[i] & kDefaultLeftMask) meta |= kSlotDefaultLeft;
          node = InternalSlot<T>(thr, meta);
        }
        slots.push_back(node);
        queue.push_back(Pending{left[i], cur.depth + 1});
        queue.push_back(Pending{right[i], cur.depth + 1});
      }
    }
    if (cat_range.size() / 2 > std::numeric_limits<uint32_t>::max()) {
      return false;
    }
    device_slots->InitFromHostVector(slots);
    slot_start_.InitFromHostVector(start);
    has_categorical_ = !cat_range.empty();
    if (has_categorical_) {
      if (!cat_words.empty()) cat_words_.InitFromHostVector(cat_words);
      cat_range_.InitFromHostVector(cat_range);
    }
    feature_bits_ = feature_bits;
    fast_nan_missing_ = fast_nan_missing;
    return true;
  }

  template <typename T>
  DeviceForestView<T> FillView(const CUDAVector<PackedNode<T>>& nodes, const CUDAVector<CompactSlot<T>>& slots) const {
    DeviceForestView<T> v;
    v.nodes = nodes.RawData();
    v.slots = slots.Size() > 0 ? slots.RawData() : nullptr;
    v.slot_start = slot_start_.RawData();
    v.feature_bits = feature_bits_;
    v.feature_mask = feature_bits_ > 0 ? ((static_cast<uint32_t>(1) << feature_bits_) - 1u) : 0u;
    v.tree_root = tree_root_.RawData();
    v.tree_leaf_begin = tree_leaf_begin_.RawData();
    v.max_depth = max_depth_;
    v.leaf_values = leaf_values_.RawData();
    v.node_zero_frac = node_zero_frac_.RawData();
    v.tree_has_zero_cover = tree_has_zero_cover_.RawData();
    v.tree_quad_order = tree_quad_order_.RawData();
    v.tree_expected = tree_expected_.RawData();
    v.cat_words = cat_words_.RawData();
    v.cat_range = cat_range_.RawData();
    v.tree_is_linear = tree_is_linear_.RawData();
    v.linear_begin = linear_begin_.RawData();
    v.linear_const = linear_const_.RawData();
    v.linear_coeff = linear_coeff_.RawData();
    v.linear_feature = linear_feature_.RawData();
    v.leaf_dim = leaf_dim_;
    v.num_split_features = num_used_features_;
    v.has_categorical = has_categorical_;
    v.has_linear = has_linear_;
    v.fast_nan_missing = fast_nan_missing_;
    return v;
  }

  bool double_thresholds_;
  bool compact_;
  bool fits_ = true;
  int num_trees_ = 0;
  int leaf_dim_ = 1;
  int max_depth_ = 0;
  int num_used_features_ = 0;
  bool has_categorical_ = false;
  bool has_linear_ = false;
  bool fast_nan_missing_ = false;
  CUDAVector<PackedNode<float>> nodes_float_;
  CUDAVector<PackedNode<double>> nodes_double_;
  CUDAVector<CompactSlot<float>> slots_float_;
  CUDAVector<CompactSlot<double>> slots_double_;
  CUDAVector<int32_t> slot_start_;
  int feature_bits_ = 0;
  CUDAVector<int32_t> tree_root_;
  CUDAVector<int32_t> tree_leaf_begin_;
  CUDAVector<double> leaf_values_;
  CUDAVector<double2> node_zero_frac_;
  CUDAVector<uint8_t> tree_has_zero_cover_;
  CUDAVector<uint8_t> tree_quad_order_;
  CUDAVector<double> tree_expected_;
  CUDAVector<uint32_t> cat_words_;
  CUDAVector<int64_t> cat_range_;
  CUDAVector<uint8_t> tree_is_linear_;
  CUDAVector<int64_t> linear_begin_;
  CUDAVector<double> linear_const_;
  CUDAVector<double> linear_coeff_;
  CUDAVector<int32_t> linear_feature_;
};

template <>
DeviceForestView<float> CUDAPackedForest::View<float>() const { return FillView(nodes_float_, slots_float_); }
template <>
DeviceForestView<double> CUDAPackedForest::View<double>() const { return FillView(nodes_double_, slots_double_); }

class CUDAPredictor::Scratch {
 public:
  Scratch(CUDAPredictor* owner, int device) : owner_(owner), device_(device) {}
  /*!
   * \brief at least `bytes` of device memory for the work of one stream lane, valid until this object ends (the first
   *        call takes the lock). A lane's launches are ordered on its stream, so they may reuse its buffer; a buffer
   *        that has to grow is replaced only after the lane's earlier work is done.
   */
  void* Get(size_t bytes, int lane, cudaStream_t stream, int use = 0) {
    Lock();
    if (use >= 4) {
      // Track caller streams that touch persistent embedded-transform scratch so abnormal
      // cleanup drains in-flight kernels before releasing scratch_mutex_.
      RecordContribStream(stream);
    }
    std::unique_ptr<CUDAVector<char>>& buf = owner_->scratch_[std::make_tuple(device_, lane, use)];
    if (buf == nullptr) {
      buf.reset(new CUDAVector<char>());
    }
    if (buf->Size() < bytes) {
      CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
      buf->ResizeDiscard(bytes);
    }
    return buf->RawData();
  }

  /*!
   * \brief persistent device scratch for global-memory TreeSHAP path/frame buffers of one stream lane.
   *        Reuses the cached buffer without querying device memory when it already covers `max_rows`.
   *        Otherwise grows lazily up to a fraction of free memory, with OOM-safe fallback down to one warp.
   */
  void* GetContrib(int64_t max_rows, int num_tree_per_iteration, size_t warp_bytes, int lane, cudaStream_t stream,
                   int64_t* out_rows, size_t* out_bytes) {
    Lock();
    std::unique_ptr<CUDAVector<char>>& buf = owner_->scratch_[std::make_tuple(device_, lane, 3)];
    if (buf == nullptr) {
      buf.reset(new CUDAVector<char>());
    }
    const size_t K = static_cast<size_t>(std::max(1, num_tree_per_iteration));
    if (warp_bytes > std::numeric_limits<size_t>::max() / K) {
      Log::Fatal("CUDA predictor: TreeSHAP scratch size overflows size_t");
    }
    const size_t per_group = warp_bytes * K;  // bytes for one 32-row warp across all K outputs
    const int64_t max_groups = (max_rows + 31) / 32;
    // Fast path: cached buffer already covers the entire batch -> zero cudaMemGetInfo / cudaMalloc
    if (static_cast<uint64_t>(max_groups) <= buf->Size() / per_group) {
      RecordContribStream(stream);
      *out_rows = max_rows;
      *out_bytes = static_cast<size_t>(max_groups) * per_group;
      return buf->RawData();
    }
    size_t free_bytes = 0, total_bytes = 0;
    CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&free_bytes, &total_bytes));
    const size_t effective_free = free_bytes + buf->Size();
    const size_t budget = std::min<size_t>(std::max<size_t>(effective_free / 4, size_t(64) << 20), size_t(1) << 30);
    const size_t cap_groups = std::max<size_t>(1, budget / per_group);
    int64_t target_groups = static_cast<int64_t>(std::min<uint64_t>(static_cast<uint64_t>(max_groups), cap_groups));
    const size_t target_bytes = static_cast<size_t>(target_groups) * per_group;
    if (buf->Size() >= target_bytes) {
      RecordContribStream(stream);
      *out_rows = std::min<int64_t>(max_rows, target_groups * 32);
      *out_bytes = target_bytes;
      return buf->RawData();
    }
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
    // OOM-safe growth: release old storage first and halve batch size down to one warp if allocation fails
    buf->Clear();
    while (true) {
      const size_t need = static_cast<size_t>(target_groups) * per_group;
      if (buf->TryResizeDiscard(need)) {
        RecordContribStream(stream);
        *out_rows = std::min<int64_t>(max_rows, target_groups * 32);
        *out_bytes = need;
        return buf->RawData();
      }
      if (target_groups == 1) {
        Log::Fatal("CUDA predictor: out of device memory allocating %zu bytes for TreeSHAP scratch", need);
      }
      target_groups = std::max<int64_t>(1, target_groups / 2);
    }
  }

  /*! \brief a non-blocking stream of this predictor for a lane of host-input chunks, kept across calls */
  cudaStream_t Stream(int lane) {
    Lock();
    cudaStream_t& stream = owner_->streams_[std::make_pair(device_, lane)];
    if (stream == nullptr) {
      CUDASUCCESS_OR_FATAL(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
    bool seen = false;
    for (int i = 0; i < num_used_streams_; ++i) {
      if (used_streams_[i] == stream) {
        seen = true;
        break;
      }
    }
    if (!seen) {
      if (num_used_streams_ < kMaxTrackedStreams) {
        used_streams_[num_used_streams_++] = stream;
      } else {
        overflowed_ = true;
      }
    }
    streams_synced_ = false;
    return stream;
  }

  /*! \brief wait for every owned stream handed out by this Scratch; marks them synchronized on success */
  void SynchronizeStreams() {
    SyncUsedStreams(true);
    streams_synced_ = true;
  }

  ~Scratch() {
    if (lock_.owns_lock()) {
      // On abnormal exit before SynchronizeStreams(), drain every owned stream this call touched, and every stream
      // that used the persistent TreeSHAP scratch (a caller's stream on the on-device path), before releasing
      // scratch_mutex_ so the next call cannot race on shared buffers or streams.
      bool synced_contrib = false;
      if (!streams_synced_) {
        SyncUsedStreams(false);
        for (cudaStream_t st : contrib_streams_) {
          cudaStreamSynchronize(st);
        }
        synced_contrib = true;
      }
      // Cap persistently retained TreeSHAP global scratch (use == 3) at 128 MiB per lane so a one-off huge
      // deep-tree call does not pin up to 2 GiB of device memory across unrelated predictions.
      // Oblique augmented input scratch (use == 4) is bounded by chunk budget like in_buf (use == 1) and
      // released in Invalidate() / ~CUDAPredictor().
      constexpr size_t kMaxRetainedContribBytes = size_t(128) << 20;
      for (auto& kv : owner_->scratch_) {
        if (std::get<0>(kv.first) == device_ && std::get<2>(kv.first) == 3 && kv.second != nullptr &&
            kv.second->Size() > kMaxRetainedContribBytes) {
          if (!synced_contrib) {
            for (cudaStream_t st : contrib_streams_) {
              cudaStreamSynchronize(st);
            }
            synced_contrib = true;
          }
          kv.second->Clear();
        }
      }
    }
  }

 private:
  void Lock() {
    if (!lock_.owns_lock()) {
      lock_ = std::unique_lock<std::mutex>(owner_->scratch_mutex_);
    }
  }

  void RecordContribStream(cudaStream_t stream) {
    if (std::find(contrib_streams_.begin(), contrib_streams_.end(), stream) == contrib_streams_.end()) {
      contrib_streams_.push_back(stream);
    }
  }

  void SyncUsedStreams(bool fatal) {
    auto sync_one = [fatal](cudaStream_t st) {
      if (fatal) {
        CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(st));
      } else {
        cudaStreamSynchronize(st);
      }
    };
    if (!overflowed_) {
      for (int i = 0; i < num_used_streams_; ++i) {
        sync_one(used_streams_[i]);
      }
    } else {
      for (const auto& kv : owner_->streams_) {
        if (kv.first.first == device_) {
          sync_one(kv.second);
        }
      }
    }
  }

  static constexpr int kMaxTrackedStreams = 2;
  CUDAPredictor* owner_;
  int device_;
  std::unique_lock<std::mutex> lock_;
  cudaStream_t used_streams_[kMaxTrackedStreams] = {};
  int num_used_streams_ = 0;
  bool overflowed_ = false;
  bool streams_synced_ = false;
  std::vector<cudaStream_t> contrib_streams_;   // streams that used the persistent TreeSHAP scratch
};

CUDAPredictor::CUDAPredictor() {}

CUDAPredictor::~CUDAPredictor() {
  for (const auto& kv : streams_) {
    cudaStreamDestroy(kv.second);   // an error at process exit (context gone) is of no consequence
  }
}

void CUDAPredictor::Invalidate() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    forests_.clear();
    cat_ctr_pools_.clear();
    feature_pools_.clear();
    oblique_pools_.clear();
  }
  // Release cached global TreeSHAP / oblique / CatCTR / FeaturePool scratch when the model changes.
  std::lock_guard<std::mutex> scratch_lock(scratch_mutex_);
  for (auto& kv : scratch_) {
    const int use = std::get<2>(kv.first);
    if ((use == 3 || use == 4 || use == 5 || use == 6 || use == 7) && kv.second != nullptr) {
      kv.second->Clear();
    }
  }
}

bool CUDAPredictor::HasForest(int device_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (forests_.empty()) {
    return false;
  }
  int device = device_id;
  if (device < 0 && cudaGetDevice(&device) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  for (const auto& kv : forests_) {
    if (std::get<0>(kv.first) == device && kv.second != nullptr) {
      return true;
    }
  }
  return false;
}

int64_t CUDAPredictor::FreeDeviceBytes(int device_id) {
  // never fatal: -1 when the device cannot be queried (an invalid gpu_device_id, an exclusive-mode device in use, no
  // memory left for a context), with the runtime's last error cleared so that nothing is left for a later call
  int previous = 0;
  if (cudaGetDevice(&previous) != cudaSuccess) {
    cudaGetLastError();
    return -1;
  }
  const bool change = device_id >= 0 && device_id != previous;
  if (change && cudaSetDevice(device_id) != cudaSuccess) {
    cudaGetLastError();
    return -1;
  }
  size_t free_bytes = 0, total_bytes = 0;
  const cudaError_t queried = cudaMemGetInfo(&free_bytes, &total_bytes);
  if (change) {
    cudaSetDevice(previous);
  }
  if (queried != cudaSuccess) {
    cudaGetLastError();
    return -1;
  }
  return static_cast<int64_t>(free_bytes);
}


std::shared_ptr<const CUDAPackedForest> CUDAPredictor::GetForest(const Boosting* boosting, int device_id,
                                                                 bool double_thresholds, bool compact) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto& slot = forests_[std::make_tuple(device_id, double_thresholds, compact)];
  if (slot == nullptr) {
    slot = std::make_shared<const CUDAPackedForest>(boosting, double_thresholds, compact);
    // InitFromHostVector uses cudaMemcpy on stream 0, which may return early via driver staging
    // for <= 64 KB transfers; synchronize stream 0 before non-blocking predictor streams read it.
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(0));
  }
  return slot;
}

std::shared_ptr<const CUDADeviceCatCTRPool> CUDAPredictor::GetCatCTRPool(const Boosting* boosting, int device_id) {
  const EmbeddedCatCTRPool* host_pool = boosting->GetCatCTRPool();
  if (host_pool == nullptr) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  auto& slot = cat_ctr_pools_[device_id];
  if (slot == nullptr) {
    slot = std::make_shared<const CUDADeviceCatCTRPool>(*host_pool, device_id);
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(0));
  }
  return slot;
}

std::shared_ptr<const CUDADeviceFeaturePool> CUDAPredictor::GetFeaturePool(const Boosting* boosting, int device_id) {
  const EmbeddedFeaturePool* host_pool = boosting->GetFeaturePool();
  if (host_pool == nullptr) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  auto& slot = feature_pools_[device_id];
  if (slot == nullptr) {
    slot = std::make_shared<const CUDADeviceFeaturePool>(*host_pool, device_id);
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(0));
  }
  return slot;
}

std::shared_ptr<const CUDADeviceObliquePool> CUDAPredictor::GetObliquePool(const Boosting* boosting, int device_id) {
  const EmbeddedObliquePool* host_pool = boosting->GetObliquePool();
  if (host_pool == nullptr) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  auto& slot = oblique_pools_[device_id];
  if (slot == nullptr) {
    slot = std::make_shared<const CUDADeviceObliquePool>(*host_pool, device_id);
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(0));
  }
  return slot;
}

namespace {

/*! \brief what the planners read of a device, queried once per device */
struct DeviceLimits {
  int sms = 1;
  size_t max_shared = size_t(48) << 10;   // dynamic shared memory a block may opt in to
  size_t l2_bytes = 0;
};

const DeviceLimits& LimitsOf(int device) {
  static std::mutex mutex;
  static std::map<int, DeviceLimits> cache;
  std::lock_guard<std::mutex> lock(mutex);
  auto it = cache.find(device);
  if (it == cache.end()) {
    DeviceLimits limits;
    int shared = 0;
    int l2 = 0;
    CUDASUCCESS_OR_FATAL(cudaDeviceGetAttribute(&limits.sms, cudaDevAttrMultiProcessorCount, device));
    CUDASUCCESS_OR_FATAL(cudaDeviceGetAttribute(&shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    CUDASUCCESS_OR_FATAL(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device));
    limits.max_shared = static_cast<size_t>(shared);
    limits.l2_bytes = static_cast<size_t>(l2);
    it = cache.emplace(device, limits).first;
  }
  return it->second;
}

int CeilPow2(int64_t n) {
  int p = 1;
  while (p < n && p < (1 << 30)) {
    p <<= 1;
  }
  return p;
}

int FloorLog2(int64_t n) {
  int l = 0;
  while ((static_cast<int64_t>(2) << l) <= n) {
    ++l;
  }
  return l;
}

FastDiv32 MakeFastDiv32(int d) {
  FastDiv32 fd;
  if (d <= 1) {
    return fd;
  }
  int s = 1;
  while ((static_cast<uint64_t>(1) << s) < static_cast<uint64_t>(d)) {
    ++s;
  }
  // 2^(s-1) < d <= 2^s; mul = ceil(2^(31 + s) / d) < 2^32.
  // Exact for all 0 <= n <= 2^31 - 1: floor(n / d) == __umulhi(n, mul) >> (s - 1).
  const uint64_t num = (static_cast<uint64_t>(1) << (31 + s)) + static_cast<uint64_t>(d - 1);
  fd.mul = static_cast<uint32_t>(num / static_cast<uint64_t>(d));
  fd.shift = static_cast<uint8_t>(s - 1);
  return fd;
}

/*!
 * \brief The default mode's shape for one launch. The grid aims at `target` blocks (four per multiprocessor): row
 *        tiles first; when the rows alone do not fill it, each row tile's groups are cut into aligned spans. A wave
 *        holds as many groups as give about 256 tasks. Rows are staged in shared memory (up to 48 KiB) when the walks
 *        of a block read more features than staging copies, with fewer rows per block for wide rows. FALCATA_DEBUG
 *        predict_* tokens override (benchmarks; the pairwise sum is one fixed order, so no shape changes a result).
 */
PairwisePlan ChoosePairwisePlan(int device, int64_t num_row, int num_col, int num_feature,
                                int num_tree_per_iteration, int num_iteration, size_t elem, int max_depth,
                                int64_t target_blocks = 0) {
  const FalcataDebugOptions& debug = FalcataDebug();
  const DeviceLimits& limits = LimitsOf(device);
  const int K = num_tree_per_iteration;
  const int num_groups = (num_iteration + kPairwiseGroupIterations - 1) / kPairwiseGroupIterations;
  // about two full waves of 256-thread blocks
  const int64_t target = debug.predict_target_blocks > 0 ? debug.predict_target_blocks
                         : target_blocks > 0 ? target_blocks : 16 * limits.sms;
  // lanes per group: when (row, output, group) tasks alone would leave the device's lanes idle (small batches), up to
  // 8 lanes share a group's walks
  int group_lanes = 1;
  const int64_t group_tasks = std::max<int64_t>(num_row, 1) * K * std::max(num_groups, 1);
  while (group_lanes < 8 && group_tasks * group_lanes * 2 <= static_cast<int64_t>(2048) * limits.sms) {
    group_lanes *= 2;
  }
  if (debug.predict_group_lanes > 0) {
    group_lanes = 1 << FloorLog2(std::min(debug.predict_group_lanes, 8));
  }
  auto build = [&](int tile_rows, bool stage, int forced_out_chunk = 0, int forced_group_lanes = 0) {
    PairwisePlan plan;
    // one output per block by default: a block walks only that output's trees (13 outputs, fit 0204 at 100k rows:
    // 1.6x); wide staged single-row blocks may bundle several outputs to amortize staging and shrink wave-tail waste
    const int base_out_chunk = forced_out_chunk > 0 ? forced_out_chunk : 1;
    plan.out_chunk = std::min(K, debug.predict_out_chunk > 0 ? debug.predict_out_chunk : base_out_chunk);
    const int gl = forced_group_lanes > 0 && debug.predict_group_lanes <= 0 ? forced_group_lanes : group_lanes;
    plan.group_lanes = gl;
    plan.tile_rows = std::max(1, std::min(tile_rows, CeilPow2(std::max<int64_t>(num_row, 1))));
    while (plan.tile_rows > 1 && plan.tile_rows * plan.out_chunk * gl > 256) {
      plan.tile_rows /= 2;
    }
    const int pairs = plan.tile_rows * plan.out_chunk;
    const int group_cap = CeilPow2(std::max(num_groups, 1));
    const int64_t row_tiles = (std::max<int64_t>(num_row, 1) + plan.tile_rows - 1) / plan.tile_rows;
    const int64_t blocks = row_tiles * ((K + plan.out_chunk - 1) / plan.out_chunk);
    // A single tile can use a larger block to keep its entire reduction in one launch, up to 512 threads (fit 0064 at
    // 1 row: 64 groups x 8 lanes, 1.03x over 32-group spans; 1024-thread single blocks of 1000-tree models lost
    // 1.25-1.35x to 32-group spans: round 15)
    const bool single_block = blocks == 1 && static_cast<int64_t>(pairs) * group_cap * gl <= 512;
    const int wave_thread_cap = single_block ? 1024 : (plan.out_chunk % 2 != 0 && plan.out_chunk > 1 ? 288 : 256);
    plan.wave_groups = 1;
    while (plan.wave_groups * 2 * pairs * gl <= wave_thread_cap && plan.wave_groups * 2 <= group_cap) {
      plan.wave_groups *= 2;
    }
    // (Shrinking one-row blocks toward a warp when they leave SMs idle lost in 12 of the 13 matrix cells it changed,
    // down to 0.58x on 20,000 trees on the benchmark matrix.)
    if (debug.predict_wave_groups > 0) {
      plan.wave_groups = 1 << FloorLog2(std::min(debug.predict_wave_groups, 1024));
      while (plan.wave_groups > 1 && plan.wave_groups * pairs > 1024) {
        plan.wave_groups /= 2;
      }
    }
    plan.seg = std::min(plan.wave_groups, 32);
    const int thread_cap = debug.predict_threads > 0 ? std::min(1024, (debug.predict_threads + 31) / 32 * 32) : 1024;
    plan.block_threads = std::min(thread_cap,
                                  std::max(32, (pairs * plan.wave_groups * gl + 31) / 32 * 32));
    int64_t spans = blocks >= target ? 1 : (target + blocks - 1) / blocks;
    if (debug.predict_spans > 0) {
      spans = debug.predict_spans;
    }
    const int64_t per_span = (std::max(num_groups, 1) + spans - 1) / spans;
    const int base_span_groups = std::max(plan.wave_groups, CeilPow2(per_span));
    // 8 consecutive groups per task when a span holds them without shrinking the span count and without wasting a
    // large share of the last wave (e.g. 570 groups at wg=64: tg=8 runs 2 waves of 512 with 58 groups in wave 2,
    // wasting 44% of the block; tg=1 runs 9 waves of 64 at 99% active)
    bool want_tg8 = false;
    if (gl == 1 && plan.wave_groups * 8 <= base_span_groups) {
      const int span_g = std::min(base_span_groups, std::max(num_groups, 1));
      const int waves8 = (span_g + plan.wave_groups * 8 - 1) / (plan.wave_groups * 8);
      const int waves1 = (span_g + plan.wave_groups - 1) / plan.wave_groups;
      want_tg8 = waves8 * 8 * 85 <= waves1 * 100;
    }
    plan.task_groups = want_tg8 ? 8 : 1;
    if (debug.predict_task_groups > 0) {
      plan.task_groups = gl == 1 && debug.predict_task_groups > 1 ? 8 : 1;
    }
    const int unit = plan.wave_groups * plan.task_groups;   // groups per wave
    plan.span_groups = std::max(unit, CeilPow2(per_span));
    plan.num_spans = std::max(1, (num_groups + plan.span_groups - 1) / plan.span_groups);
    plan.levels = FloorLog2(plan.span_groups / (plan.seg * plan.task_groups)) + 1;
    // 8 walks in flight per thread (4 when the rows alone fill the grid gained 1.1-1.2x on synthetic 15-leaf trees but
    // lost 1.1-1.25x on the real models of the matrix at 100k rows: round 6)
    plan.ilp = debug.predict_ilp > 0 ? debug.predict_ilp : 8;
    plan.stage_rows = stage;
    plan.stage_cols = num_feature;
    plan.tile_rows_shift = static_cast<uint8_t>(FloorLog2(plan.tile_rows));
    plan.wg_shift = static_cast<uint8_t>(FloorLog2(plan.wave_groups));
    plan.seg_shift = static_cast<uint8_t>(FloorLog2(plan.seg));
    plan.gl_shift = static_cast<uint8_t>(FloorLog2(plan.group_lanes));
    plan.out_chunk_div = MakeFastDiv32(plan.out_chunk);
    const int last_kb = K > 0 ? (K - ((K - 1) / plan.out_chunk) * plan.out_chunk) : 1;
    plan.last_kb_div = MakeFastDiv32(last_kb);
    plan.stage_cols_div = MakeFastDiv32(std::max(num_col, num_feature));
    return plan;
  };
  // 8 rows per block; up to 32 when the rows alone fill the grid and the staged rows take at most 16 KiB (more rows
  // share each tree's nodes in a block; wider rows would cost occupancy; 64 lost 1.3x on 100 small trees at 1M rows)
  int tile_rows = 8;
  const int64_t staged_cols = std::max(num_col, num_feature);
  const size_t row_bytes = static_cast<size_t>(staged_cols | 1) * elem;
  const size_t stage_budget = std::min<size_t>(limits.max_shared, size_t(48) << 10);
  const int effective_depth = std::max(1, std::min(max_depth, 12));
  const bool stage_wide_output = K == 1 && row_bytes > stage_budget / 3 &&
      static_cast<int64_t>(num_iteration) * effective_depth >= 2 * staged_cols;
  if (num_row == 1 && stage_wide_output && debug.predict_stage != 0 && debug.predict_group_lanes <= 0) {
    group_lanes = std::min(group_lanes, 4);
  }
  while (tile_rows < 32 && 2 * tile_rows * row_bytes <= (size_t(16) << 10) &&
         std::max<int64_t>(num_row, 1) / (2 * tile_rows) >= target) {
    tile_rows *= 2;
  }
  if (debug.predict_tile_rows > 0) {
    tile_rows = 1 << FloorLog2(std::min(debug.predict_tile_rows, 256));
  }
  PairwisePlan plan = build(tile_rows, true);
  while (plan.tile_rows > 1 && PairwiseSharedBytes(plan, num_col, elem) > stage_budget) {
    plan = build(plan.tile_rows / 2, true);
  }
  // Two lanes per group reduce traversal latency while leaving four trees in flight per lane.
  // A staged single row uses four lanes to reduce the latency of the only row tile.
  if (stage_wide_output) {
    PairwisePlan candidate = build(plan.tile_rows, true, 1, num_row == 1 ? 4 : 2);
    if (PairwiseSharedBytes(candidate, num_col, elem) <= stage_budget) {
      plan = candidate;
    }
  }
  // wide staged rows that dropped to 1 row/block on a multi-output model: bundle outputs in one block so the wide row
  // is staged fewer times and wave_groups shrinks (smaller wave-tail waste), while keeping enough blocks to fill the
  // device without extra spans
  bool unstaged_two_lanes = false;
  if (plan.tile_rows == 1 && K > 1 && num_row > 1 && debug.predict_out_chunk <= 0 &&
      PairwiseSharedBytes(plan, num_col, elem) <= stage_budget) {
    int best_oc = 1;
    const int64_t min_blocks = target * 2 / 5;
    for (int oc = std::min(K, 16); oc >= 2; --oc) {
      if (K % oc == 0 && num_row * (K / oc) >= min_blocks) {
        best_oc = oc;
        break;
      }
    }
    if (best_oc == K) {
      PairwisePlan cand = build(1, true, best_oc);
      if (PairwiseSharedBytes(cand, num_col, elem) <= stage_budget) {
        plan = cand;
      }
    } else if (best_oc > 1) {
      // only a subset of outputs would share a staged row (e.g. 3 of 9 at 400-1k rows): unstaged tiles of 8 rows, one
      // output per block, 2 lanes per group win instead (fit 0017 at 1k rows: 624k rows/s against 506k staged with 3
      // outputs per block and 549k unstaged with 1 lane; 574k against 467k at 400 rows: round 14)
      unstaged_two_lanes = true;
    }
  }
  // staging copies every column of a row once; it pays when the block's walks read at least ~2x more features than
  // that (fit 0010, 559 trees on 6287 cols -> 1.07x stays unstaged; t1000_l63_f5000, 1000 trees on 5000 cols ->
  // 2.4x stages and gains >2x at 100k rows). When the input occupies less than half of L2, re-staging across 2 spans
  // still wins at 1x per span as long as the full model clears 2x.
  const int64_t span_trees = std::min<int64_t>(static_cast<int64_t>(plan.span_groups) * kPairwiseGroupIterations,
                                             num_iteration) * plan.out_chunk;
  const int64_t total_trees = static_cast<int64_t>(num_iteration) * plan.out_chunk;
  const bool in_l2 = static_cast<uint64_t>(num_row) <= limits.l2_bytes / 2 / row_bytes;
  const bool worth = span_trees * effective_depth >= 2 * staged_cols ||
                     (in_l2 && total_trees * effective_depth >= 2 * staged_cols &&
                      span_trees * effective_depth >= staged_cols);
  bool stage = worth && PairwiseSharedBytes(plan, num_col, elem) <= stage_budget;
  if (unstaged_two_lanes) {
    stage = false;
  }
  if (debug.predict_stage >= 0) {
    stage = debug.predict_stage == 1;
  }
  if (!stage) {
    plan = build(tile_rows, false, 0, unstaged_two_lanes ? 2 : 0);
  }
  if (PairwiseSharedBytes(plan, num_col, elem) > limits.max_shared) {
    Log::Fatal("CUDA predictor: the pairwise plan needs %zu bytes of shared memory, the device grants %zu",
               PairwiseSharedBytes(plan, num_col, elem), limits.max_shared);
  }
  return plan;
}

// the deterministic mode's kernel for a launch: row-parallel when the rows alone fill the device, else tree-parallel
// tiles; FALCATA_DEBUG predict_* tokens override (benchmarks; every kernel gives the same result)
PredictPlan ChoosePlan(int device, int64_t num_row, int num_col, int num_feature, int num_tree_per_iteration,
                       size_t elem, int num_tree) {
  const int K = num_tree_per_iteration;
  PredictPlan plan;
  plan.stage_cols = num_feature;
  const DeviceLimits& limits = LimitsOf(device);
  const int sms = limits.sms;
  const FalcataDebugOptions& debug = FalcataDebug();
  const std::string& forced = debug.predict_kernel;
  if (forced == "row") {
    plan.kernel = PredictPlan::kRow;
  } else if (forced.empty() || forced == "tile") {
    plan.kernel = PredictPlan::kTileWs;
  } else {
    Log::Fatal("FALCATA_DEBUG predict_kernel=%s: expected row or tile", forced.c_str());
  }
  // tiles of 8 rows; 4 when 8 would leave fewer than two blocks per multiprocessor (small batches).
  // Align tile_trees to one full worker pass at default ILP=2 (workers = block_threads - 32 = 224 -> 448 pairs/pass)
  // to avoid a sparse second pass (8 * 56 = 448; 4 * 112 = 448 when enough trees exist to overlap warp 0).
  plan.tile_rows = (num_row + 7) / 8 < 2 * sms ? 4 : 8;
  plan.tile_trees = (plan.tile_rows == 4 && num_tree >= 224) ? 112 : 56;
  // wide rows: staging copies every column of a row once, and pays when the walks read more features than that
  // (about eight per tree); then as many rows (8, 4, 2 or 1) as fit in 48 KiB, two blocks per multiprocessor
  // (5000 columns: 2.4x the 8-row tile read from global memory; a 559-tree model on 6287 columns gains nothing)
  const int staged_cols = std::max(num_col, num_feature);
  if (TileWsSharedBytes(plan, num_col, elem, K) > (size_t(48) << 10) &&
      static_cast<int64_t>(num_tree) * 8 >= staged_cols) {
    while (plan.tile_rows > 1 && TileWsSharedBytes(plan, num_col, elem, K) > (size_t(48) << 10)) {
      plan.tile_rows /= 2;
    }
  }
  if (debug.predict_ilp > 0) {
    plan.ilp = debug.predict_ilp;
  }
  if (debug.predict_tile_rows > 0) {
    plan.tile_rows = std::min(debug.predict_tile_rows, 256);
  }
  if (debug.predict_tile_trees > 0) {
    plan.tile_trees = std::min(debug.predict_tile_trees, 4096);
  }
  const size_t budget = std::min<size_t>(limits.max_shared, size_t(96) << 10);
  plan.stage_rows = true;
  plan.stage_rows = TileWsSharedBytes(plan, num_col, elem, K) <= budget;
  if (debug.predict_stage >= 0) {
    plan.stage_rows = debug.predict_stage == 1 && TileWsSharedBytes(plan, num_col, elem, K) <= budget;
  }
  while (TileWsSharedBytes(plan, num_col, elem, K) > budget && plan.tile_trees > 16) {
    plan.tile_trees /= 2;
  }
  if (plan.kernel == PredictPlan::kTileWs && TileWsSharedBytes(plan, num_col, elem, K) > budget) {
    // so many outputs that one block cannot hold its rows' running sums: the row kernel needs no shared memory
    if (!forced.empty()) {
      Log::Fatal("FALCATA_DEBUG predict_kernel=tile: %d outputs per row do not fit in a block's shared memory", K);
    }
    plan.kernel = PredictPlan::kRow;
  }
  return plan;
}

ContribPlan ChooseContribPlan(int device, int max_depth, int num_feature, bool interactions = false) {
  ContribPlan plan;
  const DeviceLimits& limits = LimitsOf(device);
  const size_t budget = std::min<size_t>(limits.max_shared, size_t(96) << 10);
  const int subwarp = QuadSHAP::SelectQuadOrder(max_depth);
  const int groups_per_warp = 32 / subwarp;
  const size_t stack_len = static_cast<size_t>(std::max(0, max_depth)) + 2u;
  const size_t per_row_raw = stack_len * (56u + 24u * static_cast<size_t>(subwarp));
  const size_t per_row_bytes = (per_row_raw + 15u) & ~size_t(15);
  const size_t warp_smem = static_cast<size_t>(groups_per_warp) * per_row_bytes;

  plan.block_threads = 32;
  plan.max_shared_limit = budget;
  if (warp_smem <= budget) {
    plan.smem_path = true;
    size_t used = warp_smem;
    if (!interactions && num_feature > 0 && max_depth > 0) {
      const size_t phi_b = static_cast<size_t>(groups_per_warp) * static_cast<size_t>(num_feature) * sizeof(double);
      if (used + phi_b <= budget) {
        plan.stage_phi = true;
        used += phi_b;
      }
    }
    plan.shared_bytes = used;
  } else {
    plan.smem_path = false;
    plan.stage_phi = false;
    plan.shared_bytes = 0;
  }
  return plan;
}

LeafPlan ChooseLeafPlan(int device, int64_t num_row, int num_used_features, int num_tree, size_t elem, int max_depth) {
  const DeviceLimits& limits = LimitsOf(device);
  const FalcataDebugOptions& debug = FalcataDebug();
  const int64_t target_blocks = static_cast<int64_t>(4) * limits.sms;
  // Cap staging SMEM at 36 KiB (when available) so >= 2-3 blocks/SM stay resident on modern GPUs.
  const size_t stage_budget = std::min<size_t>(limits.max_shared, size_t(36) << 10);

  LeafPlan plan;
  plan.stage_cols = std::max(0, num_used_features);
  plan.tile_rows = std::max(1, std::min(32, CeilPow2(std::max<int64_t>(num_row, 1))));
  plan.tile_trees = num_tree <= 32 ? 32 : 64;

  // If row tiles alone do not fill the GPU, shrink tile_trees (down to 32 = 128B coalesced line)
  // and tile_rows so 2D (row, tree) blocks saturate all SMs.
  auto max_blocks = [&](int tr, int tt) -> int64_t {
    const int64_t r_tiles = (std::max<int64_t>(num_row, 1) + tr - 1) / tr;
    const int64_t t_tiles = (std::max(num_tree, 1) + tt - 1) / tt;
    return r_tiles * t_tiles;
  };
  while (plan.tile_trees > 32 && max_blocks(plan.tile_rows, plan.tile_trees) < target_blocks) {
    plan.tile_trees /= 2;
  }
  while (plan.tile_rows > 8 && max_blocks(plan.tile_rows, plan.tile_trees) < target_blocks) {
    plan.tile_rows /= 2;
  }
  if (plan.tile_rows > 4 && max_blocks(plan.tile_rows, plan.tile_trees) < target_blocks / 2) {
    plan.tile_rows /= 2;
  }

  auto compute_spans = [&](LeafPlan* p) {
    const int64_t r_tiles = (std::max<int64_t>(num_row, 1) + p->tile_rows - 1) / p->tile_rows;
    const int max_t_tiles = (std::max(num_tree, 1) + p->tile_trees - 1) / p->tile_trees;
    if (r_tiles >= target_blocks || max_t_tiles <= 1) {
      p->num_tree_spans = 1;
      p->span_trees = std::max(num_tree, p->tile_trees);
    } else {
      const int64_t want_spans = (target_blocks + r_tiles - 1) / r_tiles;
      int spans = static_cast<int>(std::min<int64_t>(max_t_tiles, std::min<int64_t>(want_spans, 65535)));
      spans = std::max(1, spans);
      const int chunks_per_span = (max_t_tiles + spans - 1) / spans;
      p->span_trees = chunks_per_span * p->tile_trees;
      p->num_tree_spans = std::max(1, (num_tree + p->span_trees - 1) / p->span_trees);
    }
  };
  compute_spans(&plan);

  // Stage rows in SMEM when features <= 2048, fits in budget (shrinking tile_rows if wide),
  // and the block's tree walks reuse staged features enough to amortize the copy.
  const int effective_depth = std::max(1, std::min(max_depth, 12));
  const int64_t block_trees = std::min<int64_t>(plan.span_trees, std::max(num_tree, 1));
  const size_t row_bytes = static_cast<size_t>(plan.stage_cols | 1) * elem;
  bool want_stage = plan.stage_cols > 0 && plan.stage_cols <= 2048 &&
                    ((block_trees * effective_depth >= 2 * static_cast<int64_t>(plan.stage_cols)) ||
                     (row_bytes <= 1024 && block_trees >= 16));
  if (debug.predict_stage == 0) {
    want_stage = false;
  } else if (debug.predict_stage == 1) {
    want_stage = plan.stage_cols > 0;
  }

  if (want_stage) {
    const int saved_tile_rows = plan.tile_rows;
    const int saved_tile_trees = plan.tile_trees;
    plan.stage_rows = true;
    const int min_stage_rows = debug.predict_stage == 1 ? 1 : std::min(saved_tile_rows, 4);
    const size_t active_budget = debug.predict_stage == 1 ? limits.max_shared : stage_budget;
    while (plan.tile_rows > min_stage_rows && LeafSharedBytes(plan, elem) > active_budget) {
      plan.tile_rows /= 2;
    }
    if (LeafSharedBytes(plan, elem) > active_budget) {
      plan.stage_rows = false;
      plan.tile_rows = saved_tile_rows;
      plan.tile_trees = saved_tile_trees;
    }
    compute_spans(&plan);
  } else {
    plan.stage_rows = false;
  }

  while (plan.tile_trees > 32 && LeafSharedBytes(plan, elem) > limits.max_shared) {
    plan.tile_trees /= 2;
  }
  while (plan.tile_rows > 1 && LeafSharedBytes(plan, elem) > limits.max_shared) {
    plan.tile_rows /= 2;
  }
  compute_spans(&plan);

  const int max_useful = std::max(32, (plan.tile_rows * plan.tile_trees) / 4);
  plan.block_threads = std::min(256, (max_useful + 31) / 32 * 32);
  plan.tile_rows_shift = static_cast<uint8_t>(FloorLog2(plan.tile_rows));
  plan.stage_cols_div = MakeFastDiv32(std::max(1, plan.stage_cols));
  return plan;
}

/*! \brief what a launch needs beyond the rows: the contribution kernel's path buffers and the model's width */
struct RunContext {
  int num_feature = 0;
  int device = 0;
  int max_depth = 0;
  bool deterministic = false;
  EarlyStopConfig early_stop;
  ContribPlan contrib_plan;
  ScalarOutputConversion scalar_conv;   // fused into the raw-score kernels' epilogues (kind kNone: none)
  void* contrib_scratch = nullptr;
  int64_t contrib_rows = 0;   // rows the scratch holds path buffers for
  CUDAPredictor::Scratch* scratch = nullptr;   // the default mode's span sums
  int lane = 0;                                 // the stream lane of a chunked host input
};

EarlyStopPlan ChooseEarlyStopPlan(int device, int64_t num_row, int num_feature, int num_tree_per_iteration,
                                  int num_iteration, int round_period, size_t elem) {
  const DeviceLimits& limits = LimitsOf(device);
  const FalcataDebugOptions& debug = FalcataDebug();
  const int K = num_tree_per_iteration;
  const int stage_cols = std::max(0, num_feature);
  const size_t stage_budget = std::min<size_t>(limits.max_shared, size_t(48) << 10);
  auto align16 = [](size_t n) -> size_t { return (n + 15u) & ~size_t(15u); };

  auto make_warp_row_plan = [&]() {
    EarlyStopPlan p;
    p.kernel = EarlyStopPlan::kWarpRow;
    const int warps = num_row <= static_cast<int64_t>(limits.sms) * 4 ? 4 : 8;
    p.tile_rows = warps;
    p.block_threads = warps * 32;
    p.stage_cols = stage_cols;
    const size_t x_bytes = static_cast<size_t>(warps) * (stage_cols | 1) * elem;
    bool want_stage = stage_cols > 0 && x_bytes <= stage_budget &&
                      static_cast<int64_t>(num_iteration) * K * 4 >= stage_cols;
    if (debug.predict_stage == 0) {
      want_stage = false;
    } else if (debug.predict_stage == 1) {
      want_stage = stage_cols > 0 && x_bytes <= limits.max_shared;
    }
    p.stage_rows = want_stage;
    p.shared_bytes = want_stage ? x_bytes : 0;
    return p;
  };

  if (K > 32) {
    return make_warp_row_plan();
  }

  // Medium/large batches with K <= 32: independent warps owning w_rows <= 8 rows with class-outer loop so
  // CompactSlot accesses stay physically contiguous per class, 4 lanes share every tree, SMEM-staged features,
  // warp-local compaction, and zero __syncthreads().
  if (num_row > static_cast<int64_t>(limits.sms) * 2) {
    int w_rows = std::min(round_period, num_iteration) < 6 ? 8 : 4;
    int sub_iters = std::max(1, std::min(std::min(round_period, num_iteration), 64 / w_rows));
    auto warp_bytes_fn = [&](int wr, int si, bool stage) -> size_t {
      const size_t vals_stride = static_cast<size_t>(si) | 1u;
      const size_t vals_accs = static_cast<size_t>(wr) * (vals_stride + K) * sizeof(double);
      const size_t xb = stage && stage_cols > 0 ? static_cast<size_t>(wr) * (stage_cols | 1) * elem : 0;
      return align16(align16(vals_accs) + xb);
    };
    int warps = 4;
    bool want_stage = stage_cols > 0 &&
                      (static_cast<int64_t>(num_iteration) * K * 4 >= stage_cols ||
                       static_cast<size_t>(stage_cols) * elem <= 512);
    if (debug.predict_stage == 0) {
      want_stage = false;
    } else if (debug.predict_stage == 1) {
      want_stage = stage_cols > 0;
    }
    bool use_stage = false;
    if (want_stage) {
      const size_t budget = debug.predict_stage == 1 ? limits.max_shared : stage_budget;
      while (sub_iters > 1 && static_cast<size_t>(warps) * warp_bytes_fn(w_rows, sub_iters, true) > budget) {
        sub_iters = std::max(1, sub_iters / 2);
      }
      while (warps > 1 && static_cast<size_t>(warps) * warp_bytes_fn(w_rows, sub_iters, true) > budget) {
        warps /= 2;
      }
      while (w_rows > 1 && static_cast<size_t>(warps) * warp_bytes_fn(w_rows, sub_iters, true) > budget) {
        w_rows /= 2;
      }
      if (static_cast<size_t>(warps) * warp_bytes_fn(w_rows, sub_iters, true) <= budget) {
        use_stage = true;
      } else {
        warps = 4;
        w_rows = std::min(round_period, num_iteration) < 6 ? 8 : 4;
        sub_iters = std::max(1, std::min(std::min(round_period, num_iteration), 64 / w_rows));
      }
    }
    if (!use_stage) {
      while (sub_iters > 1 &&
             static_cast<size_t>(warps) * warp_bytes_fn(w_rows, sub_iters, false) > limits.max_shared) {
        sub_iters = std::max(1, sub_iters / 2);
      }
      while (warps > 1 && static_cast<size_t>(warps) * warp_bytes_fn(w_rows, sub_iters, false) > limits.max_shared) {
        warps /= 2;
      }
    }
    const size_t wb = warp_bytes_fn(w_rows, sub_iters, use_stage);
    if (static_cast<size_t>(warps) * wb <= limits.max_shared) {
      EarlyStopPlan p;
      p.kernel = EarlyStopPlan::kWarpGroup;
      p.tile_rows = w_rows;
      p.sub_iters = sub_iters;
      p.block_threads = warps * 32;
      p.stage_cols = stage_cols;
      p.stage_rows = use_stage;
      p.warp_smem_bytes = wb;
      p.shared_bytes = static_cast<size_t>(warps) * wb;
      return p;
    }
  }

  auto tile_shared = [&](int tr, int si, bool stage) -> size_t {
    const size_t vals_elems = static_cast<size_t>(tr) * (static_cast<size_t>(si) * K + 1);
    const size_t accs_elems = static_cast<size_t>(tr) * K;
    size_t bytes = align16((vals_elems + accs_elems) * sizeof(double));
    if (stage && stage_cols > 0) {
      bytes += static_cast<size_t>(tr) * (stage_cols | 1) * elem;
    }
    return bytes;
  };

  EarlyStopPlan plan;
  plan.kernel = EarlyStopPlan::kTile;
  plan.stage_cols = stage_cols;

  int tile_rows = K == 1 ? 32 : (K <= 8 ? 16 : 8);
  tile_rows = std::max(1, std::min(tile_rows, CeilPow2(std::max<int64_t>(num_row, 1))));
  while (tile_rows > 4 && (num_row + tile_rows - 1) / tile_rows < static_cast<int64_t>(2) * limits.sms) {
    tile_rows /= 2;
  }
  if (num_row == 1) {
    tile_rows = 1;
  }

  const int max_sub_trees = K == 1 ? 64 : std::max(K, 128);
  const int base_sub_iters = std::max(1, std::min(std::min(round_period, num_iteration), max_sub_trees / K));

  plan.tile_rows = tile_rows;
  plan.sub_iters = base_sub_iters;

  bool want_stage = stage_cols > 0 &&
                    (static_cast<int64_t>(num_iteration) * K * 4 >= stage_cols ||
                     static_cast<size_t>(stage_cols) * elem <= 512);
  if (debug.predict_stage == 0) {
    want_stage = false;
  } else if (debug.predict_stage == 1) {
    want_stage = stage_cols > 0;
  }

  // PredictTileEarlyStopKernel declares ~137 B of static __shared__ memory (s_active_rows + metadata);
  // reserve 256 B so dynamic + static shared memory stays within the 48 KiB default budget (and device max).
  constexpr size_t kTileStaticSmemBytes = 256;
  const size_t tile_max_shared =
      limits.max_shared > kTileStaticSmemBytes ? limits.max_shared - kTileStaticSmemBytes : 0;
  const size_t tile_stage_budget =
      stage_budget > kTileStaticSmemBytes ? stage_budget - kTileStaticSmemBytes : 0;

  if (want_stage) {
    const size_t budget = debug.predict_stage == 1 ? tile_max_shared : tile_stage_budget;
    while (plan.sub_iters > 1 && tile_shared(plan.tile_rows, plan.sub_iters, true) > budget) {
      plan.sub_iters = std::max(1, plan.sub_iters / 2);
    }
    while (plan.tile_rows > 1 && tile_shared(plan.tile_rows, plan.sub_iters, true) > budget) {
      plan.tile_rows /= 2;
    }
    if (tile_shared(plan.tile_rows, plan.sub_iters, true) <= budget) {
      plan.stage_rows = true;
    } else {
      plan.stage_rows = false;
      plan.tile_rows = tile_rows;
      plan.sub_iters = base_sub_iters;
    }
  } else {
    plan.stage_rows = false;
  }

  if (!plan.stage_rows) {
    while (plan.sub_iters > 1 && tile_shared(plan.tile_rows, plan.sub_iters, false) > tile_max_shared) {
      plan.sub_iters = std::max(1, plan.sub_iters / 2);
    }
    while (plan.tile_rows > 1 && tile_shared(plan.tile_rows, plan.sub_iters, false) > tile_max_shared) {
      plan.tile_rows /= 2;
    }
    if (tile_shared(plan.tile_rows, plan.sub_iters, false) > tile_max_shared) {
      return make_warp_row_plan();
    }
  }

  const int initial_pairs = plan.tile_rows * plan.sub_iters * K;
  if (initial_pairs <= 64) {
    plan.block_threads = 32;
  } else if (initial_pairs <= 192) {
    plan.block_threads = 64;
  } else if (initial_pairs <= 512) {
    plan.block_threads = 128;
  } else {
    plan.block_threads = 256;
  }
  if (plan.stage_rows && plan.tile_rows * stage_cols >= 512 && plan.block_threads < 128) {
    plan.block_threads = 128;
  }
  plan.shared_bytes = tile_shared(plan.tile_rows, plan.sub_iters, plan.stage_rows);
  return plan;
}

template <typename T>
void RunRows(const CUDAPackedForest& forest, const Boosting::TreeRangeView& view, int tree_begin,
             int num_iteration, int predict_type, const DeviceRows<T>& rows, void* out, cudaStream_t stream,
             const RunContext& ctx) {
  const DeviceForestView<T> fv = forest.View<T>();
  if (predict_type == C_API_PREDICT_LEAF_INDEX) {
    const int num_tree = num_iteration * view.num_tree_per_iteration;
    const LeafPlan plan = ChooseLeafPlan(ctx.device, rows.num_row, forest.num_used_features(), num_tree, sizeof(T),
                                         ctx.max_depth);
    LaunchPredictLeafKernel<T, T>(fv, rows, tree_begin, num_tree, plan, reinterpret_cast<int32_t*>(out), stream);
  } else if (predict_type == C_API_PREDICT_CONTRIB || predict_type == C_API_PREDICT_INTERACTIONS) {
    const bool is_inter = (predict_type == C_API_PREDICT_INTERACTIONS);
    const int64_t f1 = static_cast<int64_t>(ctx.num_feature) + 1;
    const int64_t width = static_cast<int64_t>(view.num_tree_per_iteration) * (is_inter ? (f1 * f1) : f1);
    for (int64_t r0 = 0; r0 < rows.num_row; r0 += ctx.contrib_rows) {
      DeviceRows<T> part = rows;
      part.data = rows.data + r0 * rows.row_stride;
      part.num_row = std::min<int64_t>(ctx.contrib_rows, rows.num_row - r0);
      if (is_inter) {
        LaunchPredictInteractionsKernel<T, T>(fv, part, tree_begin, num_iteration, view.num_tree_per_iteration,
                                              ctx.num_feature, ctx.contrib_plan, ctx.scalar_conv.avg_div,
                                              reinterpret_cast<double*>(out) + r0 * width, ctx.contrib_scratch, stream);
      } else {
        LaunchPredictContribKernel<T, T>(fv, part, tree_begin, num_iteration, view.num_tree_per_iteration,
                                         ctx.num_feature, ctx.contrib_plan, ctx.scalar_conv.avg_div,
                                         reinterpret_cast<double*>(out) + r0 * width, ctx.contrib_scratch, stream);
      }
    }
  } else if (view.vector_leaf) {
    // vector leaves always add in exact ascending tree order
    const DeviceLimits& limits = LimitsOf(ctx.device);
    LaunchPredictVectorKernel<T, T>(fv, rows, tree_begin, num_iteration, view.num_output, limits.sms,
                                    limits.max_shared, ctx.early_stop, reinterpret_cast<double*>(out), stream);
  } else if (ctx.early_stop.IsActive(num_iteration)) {
    EarlyStopPlan plan = ChooseEarlyStopPlan(ctx.device, rows.num_row, view.num_feature,
                                             view.num_tree_per_iteration, num_iteration,
                                             ctx.early_stop.round_period, sizeof(T));
    plan.compact = forest.compact();
    LaunchPredictEarlyStopKernel<T, T>(fv, rows, tree_begin, num_iteration, view.num_tree_per_iteration, plan,
                                       ctx.early_stop, ctx.scalar_conv, reinterpret_cast<double*>(out), stream);
  } else if (ctx.deterministic) {
    PredictPlan plan = ChoosePlan(ctx.device, rows.num_row, rows.num_col, view.num_feature,
                                  view.num_tree_per_iteration, sizeof(T),
                                  num_iteration * view.num_tree_per_iteration);
    plan.compact = forest.compact();
    LaunchPredictRawKernel<T, T>(fv, rows, tree_begin, num_iteration, view.num_tree_per_iteration, view.num_output,
                                 plan, ctx.scalar_conv, reinterpret_cast<double*>(out), stream);
  } else {
    PairwisePlan plan = ChoosePairwisePlan(ctx.device, rows.num_row, rows.num_col, view.num_feature,
                                           view.num_tree_per_iteration, num_iteration, sizeof(T), ctx.max_depth);
    plan.compact = forest.compact();
    double* partials = nullptr;
    if (plan.num_spans > 1) {
      partials = reinterpret_cast<double*>(ctx.scratch->Get(static_cast<size_t>(plan.num_spans) * rows.num_row *
                                                            view.num_tree_per_iteration * sizeof(double),
                                                            ctx.lane, stream));
    }
    LaunchPredictPairwiseKernel<T, T>(fv, rows, tree_begin, num_iteration, view.num_tree_per_iteration, plan,
                                      ctx.scalar_conv, reinterpret_cast<double*>(out), partials, stream);
  }
}

void ConvertOnHost(const Boosting* boosting, const Boosting::PredictRange& range, double* out, int64_t num_row,
                   int num_output) {
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int64_t i = 0; i < num_row; ++i) {
    boosting->ConvertRawToPrediction(out + i * num_output, range);
  }
}

bool CanConvertOnDevice(const Boosting::OutputConversion& conv, bool deterministic) {
  if (conv.kind == Boosting::OutputConversion::kHostOnly) {
    return false;
  }
  // deterministic=True requires bit-identity with host libm ConvertRawToPrediction: exact IEEE-754
  // algebraic ops (average division, reg_sqrt, row-wise quantile sorting) match bit-for-bit on device,
  // while transcendentals (exp/log1p) and row-wise butterfly reductions (kNormalize) can differ by 1 ULP
  // from host order and stay on the host in deterministic mode.
  if (deterministic &&
      (conv.uses_transcendental() ||
       (conv.is_rowwise() && conv.kind != Boosting::OutputConversion::kSortQuantiles))) {
    return false;
  }
  return true;
}

ScalarOutputConversion MakeScalarOutputConversion(const Boosting::OutputConversion& conv) {
  ScalarOutputConversion s;
  s.kind = static_cast<int>(conv.kind);
  s.param = conv.param;
  s.avg_div = conv.average_divisor > 1 ? static_cast<double>(conv.average_divisor) : 1.0;
  return s;
}

}  // namespace

void CUDAPredictor::Predict(const Boosting* boosting, const Boosting::PredictRange& range,
                            const CUDAPredictRequest& req, CUDAPredictStats* stats) {
  if (req.data_type != C_API_DTYPE_FLOAT32 && req.data_type != C_API_DTYPE_FLOAT64) {
    Log::Fatal("CUDA predictor: the input must be float32 or float64");
  }
  const bool contrib = req.predict_type == C_API_PREDICT_CONTRIB;
  const bool inter = req.predict_type == C_API_PREDICT_INTERACTIONS;
  const bool shap_mode = contrib || inter;
  if (contrib && boosting->IsLinear()) {
    Log::Fatal("Predicting SHAP feature contributions is not implemented for linear trees.");
  }
  if (inter && boosting->IsLinear()) {
    Log::Fatal("Predicting SHAP interaction values is not implemented for linear trees.");
  }
  const bool is_double = req.data_type == C_API_DTYPE_FLOAT64;
  const size_t elem = is_double ? sizeof(double) : sizeof(float);
  int device_id = req.device_id;
  if (req.on_device && req.num_row > 0 && req.data != nullptr) {
    cudaPointerAttributes attr;
    CUDASUCCESS_OR_FATAL(cudaPointerGetAttributes(&attr, req.data));
    if (attr.type != cudaMemoryTypeDevice && attr.type != cudaMemoryTypeManaged) {
      Log::Fatal("CUDA predictor: the input is not in device memory");
    }
    device_id = attr.device;
  }
  DeviceGuard guard(device_id);
  device_id = guard.device();
  const Boosting::TreeRangeView view = boosting->RangeShape(range);
  const int tree_begin = range.start_iteration * view.num_tree_per_iteration;
  const int64_t expected = boosting->NumPredictOneRow64(range.start_iteration, range.num_iteration,
                                                        req.predict_type == C_API_PREDICT_LEAF_INDEX, contrib, inter);
  const int64_t f1 = static_cast<int64_t>(view.num_feature) + 1;
  int64_t num_output = 0;
  if (req.predict_type == C_API_PREDICT_LEAF_INDEX) {
    num_output = static_cast<int64_t>(range.num_iteration) * view.num_tree_per_iteration;
  } else if (inter) {
    if (f1 > 0 && f1 > std::numeric_limits<int64_t>::max() / f1) {
      Log::Fatal("CUDA predictor: SHAP interaction matrix size overflow");
    }
    const int64_t mat = f1 * f1;
    if (view.num_tree_per_iteration > 0 && mat > std::numeric_limits<int64_t>::max() / view.num_tree_per_iteration) {
      Log::Fatal("CUDA predictor: SHAP interaction output width overflow");
    }
    num_output = static_cast<int64_t>(view.num_tree_per_iteration) * mat;
  } else if (contrib) {
    num_output = static_cast<int64_t>(view.num_tree_per_iteration) * f1;
  } else {
    num_output = static_cast<int64_t>(view.num_output);
  }
  const size_t out_elem = req.predict_type == C_API_PREDICT_LEAF_INDEX ? sizeof(int32_t) : sizeof(double);
  if (expected != num_output) {
    Log::Fatal("CUDA predictor: %" PRId64 " values per row, the model's prediction has %" PRId64,
               num_output, expected);
  }
  if (num_output > 0 && static_cast<uint64_t>(num_output) > std::numeric_limits<size_t>::max() / out_elem) {
    Log::Fatal("CUDA predictor: output row byte size overflow");
  }
  if (req.num_row > 0 && num_output > 0 &&
      static_cast<uint64_t>(req.num_row) > std::numeric_limits<size_t>::max() / (static_cast<uint64_t>(num_output) * out_elem)) {
    Log::Fatal("CUDA predictor: total output byte size overflow");
  }
  Boosting::OutputConversion conv;
  conv.kind = Boosting::OutputConversion::kNone;
  if (req.predict_type == C_API_PREDICT_NORMAL) {
    conv = boosting->DescribeOutputConversion(range);
  } else if (shap_mode) {
    conv.average_divisor = boosting->DescribeOutputConversion(range).average_divisor;
  }
  const bool need_convert = req.predict_type == C_API_PREDICT_NORMAL && !conv.is_noop();
  const bool device_convert = need_convert && CanConvertOnDevice(conv, req.deterministic);
  // elementwise conversions are fused into the raw-score kernels' epilogues; row-wise transforms (softmax,
  // class-share normalization), and vector leaves (LaunchPredictVectorKernel has no conversion epilogue: RF
  // averaging of vector leaves), keep the separate kernel
  const bool fuse_convert =
      device_convert && !conv.is_rowwise() && !view.vector_leaf;
  const bool post_device_convert = device_convert && !fuse_convert;
  const bool host_convert = need_convert && !device_convert;

  // raw scores (both default and deterministic) walk the compact layout where the model fits it; everything else
  // (vector leaves, linear leaves, leaf indices, feature contributions) uses the node layout
  const bool want_compact = !view.vector_leaf && FalcataDebug().predict_compact != 0 &&
                            (req.predict_type == C_API_PREDICT_NORMAL || req.predict_type == C_API_PREDICT_RAW_SCORE);
  std::shared_ptr<const CUDAPackedForest> forest;
  if (want_compact) {
    forest = GetForest(boosting, device_id, is_double, true);
    if (!forest->fits()) {
      forest = nullptr;
    }
  }
  if (forest == nullptr) {
    forest = GetForest(boosting, device_id, is_double, false);
  }
  stats->forest_bytes = forest->Bytes();
  std::shared_ptr<const CUDADeviceCatCTRPool> dev_cat_ctr = GetCatCTRPool(boosting, device_id);
  std::shared_ptr<const CUDADeviceFeaturePool> dev_fp = GetFeaturePool(boosting, device_id);
  std::shared_ptr<const CUDADeviceObliquePool> dev_oblique = GetObliquePool(boosting, device_id);
  const int32_t ctr_cols = (dev_cat_ctr != nullptr)
                               ? (dev_cat_ctr->num_raw_features() + dev_cat_ctr->num_ctr_features())
                               : req.num_col;
  const int32_t fp_cols = (dev_fp != nullptr)
                              ? dev_fp->total_augmented_features()
                              : ctr_cols;
  const int32_t aug_cols = (dev_oblique != nullptr)
                               ? dev_oblique->total_augmented_features()
                               : fp_cols;
  if (dev_cat_ctr != nullptr) {
    const int32_t expected_ctr_out =
        (dev_fp != nullptr) ? dev_fp->num_input_features()
                            : ((dev_oblique != nullptr) ? dev_oblique->num_raw_features() : view.num_feature);
    if (ctr_cols != expected_ctr_out) {
      Log::Fatal("CUDA predictor: embedded CatCTR augmented features (%d) does not match expected (%d)",
                 ctr_cols, expected_ctr_out);
    }
    stats->forest_bytes += dev_cat_ctr->Bytes();
  }
  if (dev_fp != nullptr) {
    const int32_t expected_fp_out = (dev_oblique != nullptr) ? dev_oblique->num_raw_features() : view.num_feature;
    if (fp_cols != expected_fp_out) {
      Log::Fatal("CUDA predictor: embedded FeaturePool augmented features (%d) does not match expected (%d)",
                 fp_cols, expected_fp_out);
    }
    stats->forest_bytes += dev_fp->Bytes();
  }
  if (dev_oblique != nullptr) {
    stats->forest_bytes += dev_oblique->Bytes();
  }
  const int range_trees = range.num_iteration * view.num_tree_per_iteration;
  if (forest->num_trees() < tree_begin + range_trees) {
    Log::Fatal("CUDA predictor: the packed model has %d trees, the prediction needs %d", forest->num_trees(),
               tree_begin + range_trees);
  }
  if (req.num_row == 0) {
    return;
  }
  RunContext ctx;
  ctx.num_feature = view.num_feature;
  ctx.device = device_id;
  ctx.max_depth = forest->max_depth();
  ctx.deterministic = req.deterministic;
  if ((req.predict_type == C_API_PREDICT_NORMAL || req.predict_type == C_API_PREDICT_RAW_SCORE) &&
      req.early_stop.IsActive(range.num_iteration)) {
    if (req.early_stop.mode == EarlyStopConfig::kBinary && view.num_output != 1) {
      Log::Fatal("Binary early stopping needs predictions to be of length one");
    }
    if (req.early_stop.mode == EarlyStopConfig::kMulticlass && view.num_output < 2) {
      Log::Fatal("Multiclass early stopping needs predictions to be of length two or larger");
    }
    ctx.early_stop = req.early_stop;
  }
  if (fuse_convert || shap_mode) {
    ctx.scalar_conv = MakeScalarOutputConversion(conv);
  }
  // released (with the scratch's lock) when the call returns, after its streams are synchronized
  Scratch scratch(this, device_id);
  ctx.scratch = &scratch;

  if (req.on_device) {
    cudaStream_t stream = req.stream;
    if (dev_cat_ctr != nullptr || dev_fp != nullptr || dev_oblique != nullptr) {
      const size_t ctr_row_bytes =
          (dev_cat_ctr != nullptr) ? (std::max<size_t>(1, static_cast<size_t>(ctr_cols)) * elem) : size_t(0);
      const size_t fp_row_bytes =
          (dev_fp != nullptr) ? (std::max<size_t>(1, static_cast<size_t>(fp_cols)) * elem) : size_t(0);
      const size_t ob_row_bytes =
          (dev_oblique != nullptr) ? (std::max<size_t>(1, static_cast<size_t>(aug_cols)) * elem) : size_t(0);
      const size_t total_aug_row_bytes = std::max<size_t>(1, ctr_row_bytes + fp_row_bytes + ob_row_bytes);
      constexpr size_t kMaxDeviceObliqueChunkBytes = size_t(128) << 20;
      int64_t dev_chunk_rows = std::max<int64_t>(
          1, std::min<int64_t>(req.num_row,
                               static_cast<int64_t>((kMaxDeviceObliqueChunkBytes - 1) / total_aug_row_bytes)));
      if (FalcataDebug().predict_chunk_rows > 0) {
        dev_chunk_rows = std::min<int64_t>(req.num_row, FalcataDebug().predict_chunk_rows);
      }
      char* ctr_buf = nullptr;
      if (dev_cat_ctr != nullptr) {
        const size_t ctr_bytes = static_cast<size_t>(dev_chunk_rows) * ctr_row_bytes + 1;
        ctr_buf = reinterpret_cast<char*>(scratch.Get(ctr_bytes, 0, stream, 5));
        stats->scratch_bytes += static_cast<int64_t>(ctr_bytes);
      }
      char* fp_buf = nullptr;
      if (dev_fp != nullptr) {
        const size_t fp_bytes = static_cast<size_t>(dev_chunk_rows) * fp_row_bytes + 1;
        fp_buf = reinterpret_cast<char*>(scratch.Get(fp_bytes, 0, stream, 6));
        stats->scratch_bytes += static_cast<int64_t>(fp_bytes);
      }
      char* aug_buf = nullptr;
      if (dev_oblique != nullptr) {
        const size_t aug_bytes = static_cast<size_t>(dev_chunk_rows) * ob_row_bytes + 1;
        aug_buf = reinterpret_cast<char*>(scratch.Get(aug_bytes, 0, stream, 4));
        stats->scratch_bytes += static_cast<int64_t>(aug_bytes);
      }
      if (shap_mode) {
        ctx.contrib_plan = ChooseContribPlan(device_id, forest->max_depth(), view.num_feature, inter);
        if (ctx.contrib_plan.smem_path) {
          ctx.contrib_rows = dev_chunk_rows;
        } else {
          size_t contrib_bytes = 0;
          ctx.contrib_scratch = scratch.GetContrib(dev_chunk_rows, view.num_tree_per_iteration,
                                                   ContribScratchWarpBytes(forest->max_depth()), 0, stream,
                                                   &ctx.contrib_rows, &contrib_bytes);
          stats->scratch_bytes += static_cast<int64_t>(contrib_bytes);
        }
      }
      int64_t n_dev_chunks = 0;
      for (int64_t r0 = 0; r0 < req.num_row; r0 += dev_chunk_rows) {
        const int64_t nr = std::min<int64_t>(dev_chunk_rows, req.num_row - r0);
        const char* src_part = reinterpret_cast<const char*>(req.data) + r0 * req.row_stride * static_cast<int64_t>(elem);
        char* out_part = reinterpret_cast<char*>(req.out) + r0 * num_output * static_cast<int64_t>(out_elem);
        const void* stage_in = src_part;
        int64_t stage_rs = req.row_stride;
        int64_t stage_cs = req.col_stride;
        if (dev_cat_ctr != nullptr) {
          LaunchEmbeddedCatCTRTransformCUDA(*dev_cat_ctr, stage_in, req.data_type, nr, stage_rs, stage_cs,
                                            ctr_buf, stream);
          stage_in = ctr_buf;
          stage_rs = ctr_cols;
          stage_cs = 1;
        }
        if (dev_fp != nullptr) {
          LaunchEmbeddedFeaturePoolTransformCUDA(*dev_fp, stage_in, req.data_type, nr, stage_rs, stage_cs,
                                                 fp_buf, stream);
          stage_in = fp_buf;
          stage_rs = fp_cols;
          stage_cs = 1;
        }
        if (dev_oblique != nullptr) {
          LaunchEmbeddedObliqueTransformCUDA(*dev_oblique, stage_in, req.data_type, nr, stage_rs, stage_cs,
                                             aug_buf, stream);
          stage_in = aug_buf;
        }
        if (is_double) {
          DeviceRows<double> rows{reinterpret_cast<const double*>(stage_in), nr, aug_cols, aug_cols, 1};
          RunRows(*forest, view, tree_begin, range.num_iteration, req.predict_type, rows, out_part, stream, ctx);
        } else {
          DeviceRows<float> rows{reinterpret_cast<const float*>(stage_in), nr, aug_cols, aug_cols, 1};
          RunRows(*forest, view, tree_begin, range.num_iteration, req.predict_type, rows, out_part, stream, ctx);
        }
        ++n_dev_chunks;
      }
      if (post_device_convert) {
        LaunchConvertOutputKernel(reinterpret_cast<double*>(req.out), req.num_row, num_output, conv, stream);
      } else if (host_convert) {
        const size_t n = static_cast<size_t>(req.num_row) * num_output;
        std::vector<double> host(n);
        CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(host.data(), req.out, n * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
        ConvertOnHost(boosting, range, host.data(), req.num_row, num_output);
        CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(req.out, host.data(), n * sizeof(double), cudaMemcpyHostToDevice, stream));
      }
      CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
      stats->num_chunks = n_dev_chunks;
      stats->chunk_rows = dev_chunk_rows;
      return;
    }
    if (shap_mode) {
      ctx.contrib_plan = ChooseContribPlan(device_id, forest->max_depth(), view.num_feature, inter);
      if (ctx.contrib_plan.smem_path) {
        ctx.contrib_rows = req.num_row;
      } else {
        size_t contrib_bytes = 0;
        ctx.contrib_scratch = scratch.GetContrib(req.num_row, view.num_tree_per_iteration,
                                                 ContribScratchWarpBytes(forest->max_depth()), 0, stream,
                                                 &ctx.contrib_rows, &contrib_bytes);
        stats->scratch_bytes += static_cast<int64_t>(contrib_bytes);
      }
    }
    if (is_double) {
      DeviceRows<double> rows{reinterpret_cast<const double*>(req.data), req.num_row, req.num_col, req.row_stride,
                              req.col_stride};
      RunRows(*forest, view, tree_begin, range.num_iteration, req.predict_type, rows, req.out, stream, ctx);
    } else {
      DeviceRows<float> rows{reinterpret_cast<const float*>(req.data), req.num_row, req.num_col, req.row_stride,
                             req.col_stride};
      RunRows(*forest, view, tree_begin, range.num_iteration, req.predict_type, rows, req.out, stream, ctx);
    }
    if (post_device_convert) {
      LaunchConvertOutputKernel(reinterpret_cast<double*>(req.out), req.num_row, num_output, conv, stream);
    } else if (host_convert) {
      // deterministic transcendentals or custom objectives: run the host's ConvertRawToPrediction
      const size_t n = static_cast<size_t>(req.num_row) * num_output;
      std::vector<double> host(n);
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(host.data(), req.out, n * sizeof(double), cudaMemcpyDeviceToHost, stream));
      CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
      ConvertOnHost(boosting, range, host.data(), req.num_row, num_output);
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(req.out, host.data(), n * sizeof(double), cudaMemcpyHostToDevice, stream));
    }
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
    stats->num_chunks = 1;
    stats->chunk_rows = req.num_row;
    return;
  }

  // host input: rows go to the device in chunks; each chunk's input and output buffers are the call's only
  // device memory beside the cached model
  const bool row_major = req.col_stride == 1 && req.row_stride == req.num_col;
  const bool col_major = req.row_stride == 1 && req.col_stride == req.num_row;
  if (!row_major && !col_major) {
    Log::Fatal("CUDA predictor: a host input must be C- or F-contiguous");
  }
  const size_t raw_in_row_bytes = std::max<size_t>(1, static_cast<size_t>(req.num_col)) * elem;
  const size_t ctr_in_row_bytes =
      (dev_cat_ctr != nullptr) ? (static_cast<size_t>(ctr_cols) * elem) : size_t(0);
  const size_t fp_in_row_bytes =
      (dev_fp != nullptr) ? (static_cast<size_t>(fp_cols) * elem) : size_t(0);
  const size_t aug_in_row_bytes =
      (dev_oblique != nullptr) ? (static_cast<size_t>(aug_cols) * elem) : size_t(0);
  const size_t row_bytes = raw_in_row_bytes + ctr_in_row_bytes + fp_in_row_bytes + aug_in_row_bytes + num_output * out_elem;
  // two chunks in flight: the next chunk is copied while the kernel runs on the current one; an input of at most
  // 32 MiB is one chunk without asking the device for its free memory
  size_t budget = size_t(32) << 20;
  if (static_cast<size_t>(req.num_row) * row_bytes > budget) {
    size_t free_bytes = 0, total_bytes = 0;
    CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&free_bytes, &total_bytes));
    budget = std::min<size_t>(std::max<size_t>(free_bytes / 8, size_t(32) << 20), size_t(512) << 20);
  }
  int64_t chunk_rows = std::max<int64_t>(1, std::min<int64_t>(req.num_row, budget / row_bytes));
  if (FalcataDebug().predict_chunk_rows > 0) {
    chunk_rows = std::min<int64_t>(req.num_row, FalcataDebug().predict_chunk_rows);
  }
  const int64_t num_chunks = (req.num_row + chunk_rows - 1) / chunk_rows;
  const int lanes = num_chunks > 1 ? 2 : 1;
  // the chunk buffers and streams are the predictor's, kept across calls (no allocation per call)
  char* in_buf[2] = {};
  char* ctr_buf[2] = {};
  char* fp_buf[2] = {};
  char* aug_buf[2] = {};
  char* out_buf[2] = {};
  cudaStream_t streams[2] = {};
  const bool out_on_device = req.out_on_device;
  if (out_on_device) {
    if (req.predict_type != C_API_PREDICT_RAW_SCORE) {
      Log::Fatal("CUDA predictor: out_on_device with host input only supports C_API_PREDICT_RAW_SCORE");
    }
    if (out_elem != sizeof(double)) {
      Log::Fatal("CUDA predictor: out_on_device requires double output elements");
    }
  }
  for (int l = 0; l < lanes; ++l) {
    streams[l] = scratch.Stream(l);
    const size_t in_bytes = static_cast<size_t>(chunk_rows) * req.num_col * elem + 1;
    in_buf[l] = reinterpret_cast<char*>(scratch.Get(in_bytes, l, streams[l], 1));
    stats->scratch_bytes += static_cast<int64_t>(in_bytes);
    if (dev_cat_ctr != nullptr) {
      const size_t ctr_bytes = static_cast<size_t>(chunk_rows) * static_cast<size_t>(ctr_cols) * elem + 1;
      ctr_buf[l] = reinterpret_cast<char*>(scratch.Get(ctr_bytes, l, streams[l], 5));
      stats->scratch_bytes += static_cast<int64_t>(ctr_bytes);
    }
    if (dev_fp != nullptr) {
      const size_t fp_bytes = static_cast<size_t>(chunk_rows) * static_cast<size_t>(fp_cols) * elem + 1;
      fp_buf[l] = reinterpret_cast<char*>(scratch.Get(fp_bytes, l, streams[l], 6));
      stats->scratch_bytes += static_cast<int64_t>(fp_bytes);
    }
    if (dev_oblique != nullptr) {
      const size_t aug_bytes = static_cast<size_t>(chunk_rows) * static_cast<size_t>(aug_cols) * elem + 1;
      aug_buf[l] = reinterpret_cast<char*>(scratch.Get(aug_bytes, l, streams[l], 4));
      stats->scratch_bytes += static_cast<int64_t>(aug_bytes);
    }
    if (!out_on_device) {
      const size_t out_bytes = static_cast<size_t>(chunk_rows) * num_output * out_elem + 1;
      out_buf[l] = reinterpret_cast<char*>(scratch.Get(out_bytes, l, streams[l], 2));
      stats->scratch_bytes += static_cast<int64_t>(out_bytes);
    }
  }
  // each lane keeps its own persistent TreeSHAP scratch buffer when global scratch is needed
  if (shap_mode) {
    ctx.contrib_plan = ChooseContribPlan(device_id, forest->max_depth(), view.num_feature, inter);
  }
  RunContext lane_ctx[2] = {ctx, ctx};
  lane_ctx[1].lane = 1;
  if (shap_mode) {
    const size_t warp_bytes = ctx.contrib_plan.smem_path ? 0 : ContribScratchWarpBytes(forest->max_depth());
    for (int l = 0; l < lanes; ++l) {
      if (ctx.contrib_plan.smem_path) {
        lane_ctx[l].contrib_rows = chunk_rows;
      } else {
        size_t contrib_bytes = 0;
        lane_ctx[l].contrib_scratch = scratch.GetContrib(chunk_rows, view.num_tree_per_iteration, warp_bytes, l,
                                                         streams[l], &lane_ctx[l].contrib_rows, &contrib_bytes);
        stats->scratch_bytes += static_cast<int64_t>(contrib_bytes);
      }
    }
  }
  stats->num_chunks = num_chunks;
  stats->chunk_rows = chunk_rows;
  const char* src = reinterpret_cast<const char*>(req.data);
  char* dst = reinterpret_cast<char*>(req.out);
  auto copy_out = [&](int64_t c) {
    if (out_on_device) {
      return;
    }
    const int l = static_cast<int>(c % lanes);
    const int64_t r0 = c * chunk_rows;
    const int64_t nr = std::min<int64_t>(chunk_rows, req.num_row - r0);
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(dst + r0 * num_output * out_elem, out_buf[l],
                                         static_cast<size_t>(nr) * num_output * out_elem, cudaMemcpyDeviceToHost,
                                         streams[l]));
  };
  for (int64_t c = 0; c < num_chunks; ++c) {
    const int l = static_cast<int>(c % lanes);
    cudaStream_t stream = streams[l];
    const int64_t r0 = c * chunk_rows;
    const int64_t nr = std::min<int64_t>(chunk_rows, req.num_row - r0);
    if (req.num_col > 0) {
      // the chunk's rows as one contiguous device block, in the input's layout
      // pageable copies (a pinned staging copy measured slower: the host memcpy into it costs more than it saves)
      if (row_major) {
        CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(in_buf[l], src + r0 * req.num_col * elem,
                                             static_cast<size_t>(nr) * req.num_col * elem, cudaMemcpyHostToDevice,
                                             stream));
      } else {
        CUDASUCCESS_OR_FATAL(cudaMemcpy2DAsync(in_buf[l], static_cast<size_t>(nr) * elem, src + r0 * elem,
                                               static_cast<size_t>(req.num_row) * elem,
                                               static_cast<size_t>(nr) * elem, req.num_col, cudaMemcpyHostToDevice,
                                               stream));
      }
    }
    const int64_t rs = row_major ? req.num_col : 1;
    const int64_t cs = row_major ? 1 : nr;
    char* chunk_out = out_on_device ? (dst + r0 * num_output * out_elem) : out_buf[l];
    const void* score_in = in_buf[l];
    int32_t score_cols = req.num_col;
    int64_t score_rs = rs;
    int64_t score_cs = cs;
    if (dev_cat_ctr != nullptr) {
      LaunchEmbeddedCatCTRTransformCUDA(*dev_cat_ctr, score_in, req.data_type, nr, score_rs, score_cs,
                                        ctr_buf[l], stream);
      score_in = ctr_buf[l];
      score_cols = ctr_cols;
      score_rs = ctr_cols;
      score_cs = 1;
    }
    if (dev_fp != nullptr) {
      LaunchEmbeddedFeaturePoolTransformCUDA(*dev_fp, score_in, req.data_type, nr, score_rs, score_cs,
                                             fp_buf[l], stream);
      score_in = fp_buf[l];
      score_cols = fp_cols;
      score_rs = fp_cols;
      score_cs = 1;
    }
    if (dev_oblique != nullptr) {
      LaunchEmbeddedObliqueTransformCUDA(*dev_oblique, score_in, req.data_type, nr, score_rs, score_cs,
                                         aug_buf[l], stream);
      score_in = aug_buf[l];
      score_cols = aug_cols;
      score_rs = aug_cols;
      score_cs = 1;
    }
    if (is_double) {
      DeviceRows<double> rows{reinterpret_cast<const double*>(score_in), nr, score_cols, score_rs, score_cs};
      RunRows(*forest, view, tree_begin, range.num_iteration, req.predict_type, rows, chunk_out, stream,
              lane_ctx[l]);
    } else {
      DeviceRows<float> rows{reinterpret_cast<const float*>(score_in), nr, score_cols, score_rs, score_cs};
      RunRows(*forest, view, tree_begin, range.num_iteration, req.predict_type, rows, chunk_out, stream,
              lane_ctx[l]);
    }
    if (post_device_convert) {
      LaunchConvertOutputKernel(reinterpret_cast<double*>(chunk_out), nr, num_output, conv, stream);
    }
    // the previous chunk's result is read back only now, so its kernel overlapped this chunk's copy
    if (c > 0) {
      copy_out(c - 1);
    }
  }
  copy_out(num_chunks - 1);
  scratch.SynchronizeStreams();
  if (host_convert) {
    if (out_on_device) {
      const size_t n = static_cast<size_t>(req.num_row) * num_output;
      std::vector<double> host(n);
      CUDASUCCESS_OR_FATAL(cudaMemcpy(host.data(), req.out, n * sizeof(double), cudaMemcpyDeviceToHost));
      ConvertOnHost(boosting, range, host.data(), req.num_row, num_output);
      CUDASUCCESS_OR_FATAL(cudaMemcpy(req.out, host.data(), n * sizeof(double), cudaMemcpyHostToDevice));
    } else {
      ConvertOnHost(boosting, range, reinterpret_cast<double*>(req.out), req.num_row, num_output);
    }
  }
}

void CUDAPredictor::PredictVirtualEnsemble(const Boosting* boosting,
                                           const std::vector<int>& endpoints,
                                           int ve_predict_type,
                                           bool raw_score,
                                           const CUDAPredictRequest& req,
                                           CUDAPredictStats* stats) {
  if (req.data_type != C_API_DTYPE_FLOAT32 && req.data_type != C_API_DTYPE_FLOAT64) {
    Log::Fatal("CUDA virtual ensemble predictor: the input must be float32 or float64");
  }
  if (ve_predict_type != C_API_VIRTUAL_ENSEMBLE_MEMBERS &&
      ve_predict_type != C_API_VIRTUAL_ENSEMBLE_TOTAL_UNCERTAINTY) {
    Log::Fatal("CUDA virtual ensemble predictor: invalid predict_type %d", ve_predict_type);
  }
  const int num_members = static_cast<int>(endpoints.size());
  if (num_members < 2) {
    Log::Fatal("CUDA virtual ensemble predictor: requires at least 2 members");
  }
  const bool is_double = req.data_type == C_API_DTYPE_FLOAT64;
  const size_t elem = is_double ? sizeof(double) : sizeof(float);
  DeviceGuard guard(req.device_id);
  const int device_id = guard.device();

  Boosting::PredictRange full_range;
  full_range.start_iteration = 0;
  full_range.num_iteration = endpoints.back();
  const Boosting::TreeRangeView view = boosting->RangeShape(full_range);
  const int num_output = view.num_output;

  Boosting::OutputConversion conv;
  conv.kind = Boosting::OutputConversion::kNone;
  if (!raw_score) {
    conv = boosting->DescribeOutputConversion(full_range);
  }
  const bool need_convert = !raw_score && !conv.is_noop();
  const bool device_convert = need_convert && CanConvertOnDevice(conv, req.deterministic);
  const bool host_convert = need_convert && !device_convert;
  const int out_width =
      Boosting::VirtualEnsembleOutputWidth(ve_predict_type, num_members, num_output, conv, raw_score);
  const Boosting::VirtualUncertaintyKind uq_kind =
      Boosting::ResolveVirtualUncertaintyKind(conv, num_output, raw_score);

  const bool want_compact = !view.vector_leaf && FalcataDebug().predict_compact != 0;
  std::shared_ptr<const CUDAPackedForest> forest;
  if (want_compact) {
    forest = GetForest(boosting, device_id, is_double, true);
    if (!forest->fits()) {
      forest = nullptr;
    }
  }
  if (forest == nullptr) {
    forest = GetForest(boosting, device_id, is_double, false);
  }
  stats->forest_bytes = forest->Bytes();

  std::shared_ptr<const CUDADeviceCatCTRPool> dev_cat_ctr = GetCatCTRPool(boosting, device_id);
  std::shared_ptr<const CUDADeviceFeaturePool> dev_fp = GetFeaturePool(boosting, device_id);
  std::shared_ptr<const CUDADeviceObliquePool> dev_oblique = GetObliquePool(boosting, device_id);
  const int32_t ctr_cols = (dev_cat_ctr != nullptr)
                               ? (dev_cat_ctr->num_raw_features() + dev_cat_ctr->num_ctr_features())
                               : req.num_col;
  const int32_t fp_cols = (dev_fp != nullptr) ? dev_fp->total_augmented_features() : ctr_cols;
  const int32_t aug_cols = (dev_oblique != nullptr) ? dev_oblique->total_augmented_features() : fp_cols;
  if (dev_cat_ctr != nullptr) stats->forest_bytes += dev_cat_ctr->Bytes();
  if (dev_fp != nullptr) stats->forest_bytes += dev_fp->Bytes();
  if (dev_oblique != nullptr) stats->forest_bytes += dev_oblique->Bytes();

  const int total_trees = endpoints.back() * view.num_tree_per_iteration;
  if (forest->num_trees() < total_trees) {
    Log::Fatal("CUDA virtual ensemble predictor: packed model has %d trees, need %d",
               forest->num_trees(), total_trees);
  }
  if (req.num_row == 0) {
    return;
  }

  const bool row_major = req.col_stride == 1 && req.row_stride == req.num_col;
  const bool col_major = req.row_stride == 1 && req.col_stride == req.num_row;
  if (!row_major && !col_major) {
    Log::Fatal("CUDA virtual ensemble predictor: host input must be C- or F-contiguous");
  }

  const size_t raw_in_row_bytes = std::max<size_t>(1, static_cast<size_t>(req.num_col)) * elem;
  const size_t ctr_in_row_bytes = (dev_cat_ctr != nullptr) ? (static_cast<size_t>(ctr_cols) * elem) : size_t(0);
  const size_t fp_in_row_bytes = (dev_fp != nullptr) ? (static_cast<size_t>(fp_cols) * elem) : size_t(0);
  const size_t aug_in_row_bytes = (dev_oblique != nullptr) ? (static_cast<size_t>(aug_cols) * elem) : size_t(0);
  const size_t seg_row_bytes = static_cast<size_t>(num_members) * static_cast<size_t>(num_output) * sizeof(double);
  const size_t out_row_bytes = static_cast<size_t>(out_width) * sizeof(double);
  const size_t row_bytes = raw_in_row_bytes + ctr_in_row_bytes + fp_in_row_bytes + aug_in_row_bytes +
                           seg_row_bytes + out_row_bytes;

  size_t budget = size_t(32) << 20;
  if (static_cast<size_t>(req.num_row) * row_bytes > budget) {
    size_t free_bytes = 0, total_bytes = 0;
    CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&free_bytes, &total_bytes));
    budget = std::min<size_t>(std::max<size_t>(free_bytes / 8, size_t(32) << 20), size_t(512) << 20);
  }
  int64_t chunk_rows = std::max<int64_t>(1, std::min<int64_t>(req.num_row, static_cast<int64_t>(budget / row_bytes)));
  if (FalcataDebug().predict_chunk_rows > 0) {
    chunk_rows = std::min<int64_t>(req.num_row, FalcataDebug().predict_chunk_rows);
  }
  const int64_t num_chunks = (req.num_row + chunk_rows - 1) / chunk_rows;
  stats->num_chunks = num_chunks;
  stats->chunk_rows = chunk_rows;

  Scratch scratch(this, device_id);
  cudaStream_t stream = scratch.Stream(0);

  const size_t in_bytes = static_cast<size_t>(chunk_rows) * static_cast<size_t>(req.num_col) * elem + 1;
  char* in_buf = reinterpret_cast<char*>(scratch.Get(in_bytes, 0, stream, 1));
  stats->scratch_bytes += static_cast<int64_t>(in_bytes);

  char* ctr_buf = nullptr;
  if (dev_cat_ctr != nullptr) {
    const size_t bytes = static_cast<size_t>(chunk_rows) * static_cast<size_t>(ctr_cols) * elem + 1;
    ctr_buf = reinterpret_cast<char*>(scratch.Get(bytes, 0, stream, 5));
    stats->scratch_bytes += static_cast<int64_t>(bytes);
  }
  char* fp_buf = nullptr;
  if (dev_fp != nullptr) {
    const size_t bytes = static_cast<size_t>(chunk_rows) * static_cast<size_t>(fp_cols) * elem + 1;
    fp_buf = reinterpret_cast<char*>(scratch.Get(bytes, 0, stream, 6));
    stats->scratch_bytes += static_cast<int64_t>(bytes);
  }
  char* aug_buf = nullptr;
  if (dev_oblique != nullptr) {
    const size_t bytes = static_cast<size_t>(chunk_rows) * static_cast<size_t>(aug_cols) * elem + 1;
    aug_buf = reinterpret_cast<char*>(scratch.Get(bytes, 0, stream, 4));
    stats->scratch_bytes += static_cast<int64_t>(bytes);
  }
  const size_t seg_bytes = static_cast<size_t>(chunk_rows) * seg_row_bytes + 1;
  double* seg_buf = reinterpret_cast<double*>(scratch.Get(seg_bytes, 0, stream, 7));
  stats->scratch_bytes += static_cast<int64_t>(seg_bytes);

  double* out_buf = nullptr;
  if (!host_convert) {
    const size_t out_bytes = static_cast<size_t>(chunk_rows) * out_row_bytes + 1;
    out_buf = reinterpret_cast<double*>(scratch.Get(out_bytes, 0, stream, 2));
    stats->scratch_bytes += static_cast<int64_t>(out_bytes);
  }

  RunContext ctx;
  ctx.num_feature = view.num_feature;
  ctx.device = device_id;
  ctx.max_depth = forest->max_depth();
  ctx.deterministic = req.deterministic;
  ctx.scratch = &scratch;
  ctx.lane = 0;

  std::vector<double> host_seg;
  if (host_convert) {
    host_seg.resize(static_cast<size_t>(chunk_rows) * static_cast<size_t>(num_members) *
                    static_cast<size_t>(num_output));
  }

  const char* src = reinterpret_cast<const char*>(req.data);
  double* dst = reinterpret_cast<double*>(req.out);

  for (int64_t c = 0; c < num_chunks; ++c) {
    const int64_t r0 = c * chunk_rows;
    const int64_t nr = std::min<int64_t>(chunk_rows, req.num_row - r0);
    if (req.num_col > 0) {
      if (row_major) {
        CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(in_buf, src + r0 * req.num_col * elem,
                                             static_cast<size_t>(nr) * static_cast<size_t>(req.num_col) * elem,
                                             cudaMemcpyHostToDevice, stream));
      } else {
        CUDASUCCESS_OR_FATAL(cudaMemcpy2DAsync(in_buf, static_cast<size_t>(nr) * elem, src + r0 * elem,
                                               static_cast<size_t>(req.num_row) * elem,
                                               static_cast<size_t>(nr) * elem, req.num_col,
                                               cudaMemcpyHostToDevice, stream));
      }
    }
    const int64_t rs = row_major ? req.num_col : 1;
    const int64_t cs = row_major ? 1 : nr;
    const void* score_in = in_buf;
    int32_t score_cols = req.num_col;
    int64_t score_rs = rs;
    int64_t score_cs = cs;
    if (dev_cat_ctr != nullptr) {
      LaunchEmbeddedCatCTRTransformCUDA(*dev_cat_ctr, score_in, req.data_type, nr, score_rs, score_cs,
                                        ctr_buf, stream);
      score_in = ctr_buf;
      score_cols = ctr_cols;
      score_rs = ctr_cols;
      score_cs = 1;
    }
    if (dev_fp != nullptr) {
      LaunchEmbeddedFeaturePoolTransformCUDA(*dev_fp, score_in, req.data_type, nr, score_rs, score_cs,
                                             fp_buf, stream);
      score_in = fp_buf;
      score_cols = fp_cols;
      score_rs = fp_cols;
      score_cs = 1;
    }
    if (dev_oblique != nullptr) {
      LaunchEmbeddedObliqueTransformCUDA(*dev_oblique, score_in, req.data_type, nr, score_rs, score_cs,
                                         aug_buf, stream);
      score_in = aug_buf;
      score_cols = aug_cols;
      score_rs = aug_cols;
      score_cs = 1;
    }

    // Single-pass forest walk: K disjoint iteration segments covering [0, endpoints.back()) once.
    const int64_t member_stride = nr * static_cast<int64_t>(num_output);
    int prev_end = 0;
    for (int m = 0; m < num_members; ++m) {
      const int seg_iters = endpoints[static_cast<size_t>(m)] - prev_end;
      const int tree_begin = prev_end * view.num_tree_per_iteration;
      double* seg_out = seg_buf + static_cast<int64_t>(m) * member_stride;
      if (is_double) {
        DeviceRows<double> rows{reinterpret_cast<const double*>(score_in), nr, score_cols, score_rs, score_cs};
        RunRows(*forest, view, tree_begin, seg_iters, C_API_PREDICT_RAW_SCORE, rows, seg_out, stream, ctx);
      } else {
        DeviceRows<float> rows{reinterpret_cast<const float*>(score_in), nr, score_cols, score_rs, score_cs};
        RunRows(*forest, view, tree_begin, seg_iters, C_API_PREDICT_RAW_SCORE, rows, seg_out, stream, ctx);
      }
      prev_end = endpoints[static_cast<size_t>(m)];
    }

    // Turn segment deltas [K][nr][C] into cumulative prefix raw scores [K][nr][C].
    LaunchVirtualEnsemblePrefixSumKernel(seg_buf, nr, num_members, num_output, stream);

    if (host_convert) {
      const size_t total_elems = static_cast<size_t>(num_members) * static_cast<size_t>(member_stride);
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(host_seg.data(), seg_buf, total_elems * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream));
      CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
      for (int m = 0; m < num_members; ++m) {
        Boosting::PredictRange range_m;
        range_m.start_iteration = 0;
        range_m.num_iteration = endpoints[static_cast<size_t>(m)];
        ConvertOnHost(boosting, range_m,
                      host_seg.data() + static_cast<size_t>(m) * static_cast<size_t>(member_stride),
                      nr, num_output);
      }
      double* chunk_dst = dst + r0 * static_cast<int64_t>(out_width);
      #pragma omp parallel num_threads(OMP_NUM_THREADS())
      {
        std::vector<double> row_members;
        if (ve_predict_type != C_API_VIRTUAL_ENSEMBLE_MEMBERS) {
          row_members.resize(static_cast<size_t>(num_members) * static_cast<size_t>(num_output));
        }
        #pragma omp for schedule(static)
        for (int64_t r = 0; r < nr; ++r) {
          if (ve_predict_type == C_API_VIRTUAL_ENSEMBLE_MEMBERS) {
            double* out_r = chunk_dst + r * static_cast<int64_t>(out_width);
            for (int m = 0; m < num_members; ++m) {
              const double* src_m = host_seg.data() +
                                    (static_cast<size_t>(m) * static_cast<size_t>(nr) + static_cast<size_t>(r)) *
                                        static_cast<size_t>(num_output);
              std::memcpy(out_r + static_cast<size_t>(m) * static_cast<size_t>(num_output),
                          src_m, static_cast<size_t>(num_output) * sizeof(double));
            }
          } else {
            for (int m = 0; m < num_members; ++m) {
              const double* src_m = host_seg.data() +
                                    (static_cast<size_t>(m) * static_cast<size_t>(nr) + static_cast<size_t>(r)) *
                                        static_cast<size_t>(num_output);
              std::memcpy(row_members.data() + static_cast<size_t>(m) * static_cast<size_t>(num_output),
                          src_m, static_cast<size_t>(num_output) * sizeof(double));
            }
            Boosting::AggregateVirtualEnsembleRow(row_members.data(), num_members, num_output, uq_kind,
                                                  chunk_dst + r * static_cast<int64_t>(out_width));
          }
        }
      }
    } else {
      if (device_convert) {
        for (int m = 0; m < num_members; ++m) {
          Boosting::OutputConversion conv_m = conv;
          if (conv.average_divisor > 0) {
            conv_m.average_divisor = (endpoints[static_cast<size_t>(m)] > 1) ? endpoints[static_cast<size_t>(m)] : 0;
          }
          LaunchConvertOutputKernel(seg_buf + static_cast<int64_t>(m) * member_stride,
                                    nr, num_output, conv_m, stream);
        }
      }
      if (ve_predict_type == C_API_VIRTUAL_ENSEMBLE_MEMBERS) {
        LaunchVirtualEnsembleTransposeKernel(seg_buf, out_buf, nr, num_members, num_output, stream);
      } else {
        LaunchVirtualEnsembleUncertaintyKernel(seg_buf, out_buf, nr, num_members, num_output, uq_kind, stream);
      }
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(dst + r0 * static_cast<int64_t>(out_width), out_buf,
                                           static_cast<size_t>(nr) * static_cast<size_t>(out_width) * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream));
      CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
    }
  }
}

void CUDAPredictor::PredictPGBM(const Boosting* boosting,
                                const Boosting::PredictRange& range,
                                double tree_correlation,
                                double init_var,
                                bool raw_score,
                                const CUDAPredictRequest& req,
                                CUDAPredictStats* stats) {
  if (req.data_type != C_API_DTYPE_FLOAT32 && req.data_type != C_API_DTYPE_FLOAT64) {
    Log::Fatal("CUDA PGBM predictor: the input must be float32 or float64");
  }
  const Boosting::TreeRangeView view = boosting->RangeShape(range);
  if (view.num_tree_per_iteration != 1 || view.num_output != 1 || view.vector_leaf) {
    Log::Fatal("CUDA PGBM predictor: only single-output scalar-leaf models are supported.");
  }
  if (!boosting->HasPGBMLeafVariance(range.start_iteration, range.num_iteration)) {
    Log::Fatal("CUDA PGBM predictor: model trees in [%d, %d) do not carry PGBM leaf variances; "
               "train with pgbm_leaf_variance=true.",
               range.start_iteration, range.start_iteration + range.num_iteration);
  }
  const int num_trees = range.num_iteration;
  const bool is_double = req.data_type == C_API_DTYPE_FLOAT64;
  const size_t elem = is_double ? sizeof(double) : sizeof(float);
  DeviceGuard guard(req.device_id);
  const int device_id = guard.device();

  Boosting::OutputConversion conv;
  conv.kind = Boosting::OutputConversion::kNone;
  if (!raw_score) {
    conv = boosting->DescribeOutputConversion(range);
    if (conv.kind == Boosting::OutputConversion::kHostOnly) {
      Log::Fatal("CUDA PGBM predictor: raw_score=false is not supported for custom or host-only output transforms; "
                 "pass raw_score=true.");
    }
  }

  if (req.num_row == 0) {
    return;
  }

  double* dst = reinterpret_cast<double*>(req.out);
  if (num_trees == 0) {
    double mu = 0.0;
    double var = init_var;
    if (!raw_score) {
      Boosting::ApplyPGBMOutputConversion(conv, &mu, &var);
    }
    for (int64_t r = 0; r < req.num_row; ++r) {
      dst[r * 2] = mu;
      dst[r * 2 + 1] = var;
    }
    return;
  }

  std::shared_ptr<const CUDAPackedForest> forest = GetForest(boosting, device_id, is_double, false);
  stats->forest_bytes = forest->Bytes();

  std::shared_ptr<const CUDADeviceCatCTRPool> dev_cat_ctr = GetCatCTRPool(boosting, device_id);
  std::shared_ptr<const CUDADeviceFeaturePool> dev_fp = GetFeaturePool(boosting, device_id);
  std::shared_ptr<const CUDADeviceObliquePool> dev_oblique = GetObliquePool(boosting, device_id);
  const int32_t ctr_cols = (dev_cat_ctr != nullptr)
                               ? (dev_cat_ctr->num_raw_features() + dev_cat_ctr->num_ctr_features())
                               : req.num_col;
  const int32_t fp_cols = (dev_fp != nullptr) ? dev_fp->total_augmented_features() : ctr_cols;
  const int32_t aug_cols = (dev_oblique != nullptr) ? dev_oblique->total_augmented_features() : fp_cols;
  if (dev_cat_ctr != nullptr) stats->forest_bytes += dev_cat_ctr->Bytes();
  if (dev_fp != nullptr) stats->forest_bytes += dev_fp->Bytes();
  if (dev_oblique != nullptr) stats->forest_bytes += dev_oblique->Bytes();

  const int tree_begin = range.start_iteration;
  if (forest->num_trees() < tree_begin + num_trees) {
    Log::Fatal("CUDA PGBM predictor: packed model has %d trees, need %d",
               forest->num_trees(), tree_begin + num_trees);
  }

  const bool row_major = req.col_stride == 1 && req.row_stride == req.num_col;
  const bool col_major = req.row_stride == 1 && req.col_stride == req.num_row;
  if (!row_major && !col_major) {
    Log::Fatal("CUDA PGBM predictor: host input must be C- or F-contiguous");
  }

  std::vector<int64_t> h_leaf_offsets;
  std::vector<double> h_leaf_values;
  std::vector<double> h_leaf_vars;
  boosting->PackPGBMLeafTables(range.start_iteration, range.num_iteration,
                               &h_leaf_offsets, &h_leaf_values, &h_leaf_vars);

  const size_t raw_in_row_bytes = std::max<size_t>(1, static_cast<size_t>(req.num_col)) * elem;
  const size_t ctr_in_row_bytes = (dev_cat_ctr != nullptr) ? (static_cast<size_t>(ctr_cols) * elem) : size_t(0);
  const size_t fp_in_row_bytes = (dev_fp != nullptr) ? (static_cast<size_t>(fp_cols) * elem) : size_t(0);
  const size_t aug_in_row_bytes = (dev_oblique != nullptr) ? (static_cast<size_t>(aug_cols) * elem) : size_t(0);
  const size_t leaf_row_bytes = static_cast<size_t>(num_trees) * sizeof(int32_t);
  const size_t out_row_bytes = 2 * sizeof(double);
  const size_t row_bytes = raw_in_row_bytes + ctr_in_row_bytes + fp_in_row_bytes + aug_in_row_bytes +
                           leaf_row_bytes + out_row_bytes;

  size_t budget = size_t(32) << 20;
  if (static_cast<size_t>(req.num_row) * row_bytes > budget) {
    size_t free_bytes = 0, total_bytes = 0;
    CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&free_bytes, &total_bytes));
    budget = std::min<size_t>(std::max<size_t>(free_bytes / 8, size_t(32) << 20), size_t(512) << 20);
  }
  int64_t chunk_rows = std::max<int64_t>(1, std::min<int64_t>(req.num_row, static_cast<int64_t>(budget / row_bytes)));
  if (FalcataDebug().predict_chunk_rows > 0) {
    chunk_rows = std::min<int64_t>(req.num_row, FalcataDebug().predict_chunk_rows);
  }
  const int64_t num_chunks = (req.num_row + chunk_rows - 1) / chunk_rows;
  stats->num_chunks = num_chunks;
  stats->chunk_rows = chunk_rows;

  Scratch scratch(this, device_id);
  cudaStream_t stream = scratch.Stream(0);

  CUDAVector<int64_t> d_leaf_offsets(h_leaf_offsets.size());
  CUDAVector<double> d_leaf_values(h_leaf_values.size());
  CUDAVector<double> d_leaf_vars(h_leaf_vars.size());
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_leaf_offsets.RawData(), h_leaf_offsets.data(),
                                       h_leaf_offsets.size() * sizeof(int64_t),
                                       cudaMemcpyHostToDevice, stream));
  if (!h_leaf_values.empty()) {
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_leaf_values.RawData(), h_leaf_values.data(),
                                         h_leaf_values.size() * sizeof(double),
                                         cudaMemcpyHostToDevice, stream));
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_leaf_vars.RawData(), h_leaf_vars.data(),
                                         h_leaf_vars.size() * sizeof(double),
                                         cudaMemcpyHostToDevice, stream));
  }

  const size_t in_bytes = static_cast<size_t>(chunk_rows) * static_cast<size_t>(req.num_col) * elem + 1;
  char* in_buf = reinterpret_cast<char*>(scratch.Get(in_bytes, 0, stream, 1));
  stats->scratch_bytes += static_cast<int64_t>(in_bytes);

  char* ctr_buf = nullptr;
  if (dev_cat_ctr != nullptr) {
    const size_t bytes = static_cast<size_t>(chunk_rows) * static_cast<size_t>(ctr_cols) * elem + 1;
    ctr_buf = reinterpret_cast<char*>(scratch.Get(bytes, 0, stream, 5));
    stats->scratch_bytes += static_cast<int64_t>(bytes);
  }
  char* fp_buf = nullptr;
  if (dev_fp != nullptr) {
    const size_t bytes = static_cast<size_t>(chunk_rows) * static_cast<size_t>(fp_cols) * elem + 1;
    fp_buf = reinterpret_cast<char*>(scratch.Get(bytes, 0, stream, 6));
    stats->scratch_bytes += static_cast<int64_t>(bytes);
  }
  char* aug_buf = nullptr;
  if (dev_oblique != nullptr) {
    const size_t bytes = static_cast<size_t>(chunk_rows) * static_cast<size_t>(aug_cols) * elem + 1;
    aug_buf = reinterpret_cast<char*>(scratch.Get(bytes, 0, stream, 4));
    stats->scratch_bytes += static_cast<int64_t>(bytes);
  }
  const size_t leaf_bytes = static_cast<size_t>(chunk_rows) * leaf_row_bytes + 1;
  int32_t* leaf_buf = reinterpret_cast<int32_t*>(scratch.Get(leaf_bytes, 0, stream, 7));
  stats->scratch_bytes += static_cast<int64_t>(leaf_bytes);

  const size_t out_bytes = static_cast<size_t>(chunk_rows) * out_row_bytes + 1;
  double* out_buf = reinterpret_cast<double*>(scratch.Get(out_bytes, 0, stream, 2));
  stats->scratch_bytes += static_cast<int64_t>(out_bytes);

  RunContext ctx;
  ctx.num_feature = view.num_feature;
  ctx.device = device_id;
  ctx.max_depth = forest->max_depth();
  ctx.deterministic = true;
  ctx.scratch = &scratch;
  ctx.lane = 0;

  const char* src = reinterpret_cast<const char*>(req.data);

  for (int64_t c = 0; c < num_chunks; ++c) {
    const int64_t r0 = c * chunk_rows;
    const int64_t nr = std::min<int64_t>(chunk_rows, req.num_row - r0);
    if (req.num_col > 0) {
      if (row_major) {
        CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(in_buf, src + r0 * req.num_col * elem,
                                             static_cast<size_t>(nr) * static_cast<size_t>(req.num_col) * elem,
                                             cudaMemcpyHostToDevice, stream));
      } else {
        CUDASUCCESS_OR_FATAL(cudaMemcpy2DAsync(in_buf, static_cast<size_t>(nr) * elem, src + r0 * elem,
                                               static_cast<size_t>(req.num_row) * elem,
                                               static_cast<size_t>(nr) * elem, req.num_col,
                                               cudaMemcpyHostToDevice, stream));
      }
    }
    const int64_t rs = row_major ? req.num_col : 1;
    const int64_t cs = row_major ? 1 : nr;
    const void* score_in = in_buf;
    int32_t score_cols = req.num_col;
    int64_t score_rs = rs;
    int64_t score_cs = cs;
    if (dev_cat_ctr != nullptr) {
      LaunchEmbeddedCatCTRTransformCUDA(*dev_cat_ctr, score_in, req.data_type, nr, score_rs, score_cs,
                                        ctr_buf, stream);
      score_in = ctr_buf;
      score_cols = ctr_cols;
      score_rs = ctr_cols;
      score_cs = 1;
    }
    if (dev_fp != nullptr) {
      LaunchEmbeddedFeaturePoolTransformCUDA(*dev_fp, score_in, req.data_type, nr, score_rs, score_cs,
                                             fp_buf, stream);
      score_in = fp_buf;
      score_cols = fp_cols;
      score_rs = fp_cols;
      score_cs = 1;
    }
    if (dev_oblique != nullptr) {
      LaunchEmbeddedObliqueTransformCUDA(*dev_oblique, score_in, req.data_type, nr, score_rs, score_cs,
                                         aug_buf, stream);
      score_in = aug_buf;
      score_cols = aug_cols;
      score_rs = aug_cols;
      score_cs = 1;
    }
    if (is_double) {
      DeviceRows<double> rows{reinterpret_cast<const double*>(score_in), nr, score_cols, score_rs, score_cs};
      RunRows(*forest, view, tree_begin, num_trees, C_API_PREDICT_LEAF_INDEX, rows, leaf_buf, stream, ctx);
    } else {
      DeviceRows<float> rows{reinterpret_cast<const float*>(score_in), nr, score_cols, score_rs, score_cs};
      RunRows(*forest, view, tree_begin, num_trees, C_API_PREDICT_LEAF_INDEX, rows, leaf_buf, stream, ctx);
    }
    LaunchPGBMPropagateKernel(leaf_buf, d_leaf_offsets.RawData(), d_leaf_values.RawData(), d_leaf_vars.RawData(),
                              nr, num_trees, tree_correlation, init_var, conv, out_buf, stream);
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(dst + r0 * 2, out_buf,
                                         static_cast<size_t>(nr) * 2 * sizeof(double),
                                         cudaMemcpyDeviceToHost, stream));
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
  }
}

namespace {

/*! \brief a job of PredictMany once its forest and plan are known */
struct PreparedJob {
  size_t index = 0;
  std::shared_ptr<const CUDAPackedForest> forest;
  int tree_begin = 0;
  int num_tree_per_iteration = 1;
  int num_output = 1;
  int num_feature = 0;
  PairwisePlan plan;
  Boosting::OutputConversion conv;
  ScalarOutputConversion scalar_conv;
  size_t shared = 0;
  bool categorical = false;
  int64_t in_offset = -1;     // host inputs: element offset of its rows in the device input buffer
  int64_t out_offset = 0;     // host inputs: double offset of its output in the device output buffer
  int64_t part_offset = 0;    // double offset of its span sums in the partials buffer
  bool post_device_convert = false;  // row-wise softmax on device after scoring
  bool host_convert = false;  // fallback to host ConvertRawToPrediction (custom/unsupported objective)
};

/*! \brief page-locked host memory that only grows (the async copies of PredictMany's tables and outputs) */
struct PinnedHostBuffer {
  char* data = nullptr;
  size_t bytes = 0;
  char* Reserve(size_t n) {
    if (n > bytes) {
      if (data != nullptr) {
        CUDASUCCESS_OR_FATAL(cudaFreeHost(data));   // no copy of this call reads it yet (reserved first)
        data = nullptr;
      }
      const size_t grown = std::max(n, 2 * bytes);
      bytes = 0;
      CUDASUCCESS_OR_FATAL(cudaMallocHost(reinterpret_cast<void**>(&data), grown));
      bytes = grown;
    }
    return data;
  }
};

/*! \brief a host input of PredictMany: copied to the device once however many jobs read it */
struct HostInput {
  std::tuple<const void*, int64_t, int32_t, int64_t, int64_t> key;   // data, rows, columns, strides
  size_t job = 0;                                                    // index into the prepared jobs
};

/*!
 * \brief A device's buffers, stream and host-side lists for PredictMany, kept across calls (grow only) so that a
 *        call allocates nothing once the batch shape has been seen; one call at a time per device. Never freed: the
 *        process ends with them (no teardown order issue).
 */
struct BatchScratch {
  std::mutex mutex;
  cudaStream_t stream = nullptr;
  CUDAVector<char> in, out, part, tables;
  PinnedHostBuffer host_tables, host_out;
  std::vector<PreparedJob> prepared;
  std::vector<size_t> solo, order;
  std::vector<HostInput> inputs;
  std::vector<double*> out_of;
  std::vector<DeviceRows<float>> rows_float;
  std::vector<DeviceRows<double>> rows_double;
  std::vector<double> convert;
};

BatchScratch& BatchScratchOf(int device) {
  static std::mutex mutex;
  static auto* cache = new std::map<int, std::unique_ptr<BatchScratch>>();
  std::lock_guard<std::mutex> lock(mutex);
  std::unique_ptr<BatchScratch>& slot = (*cache)[device];
  if (slot == nullptr) {
    slot.reset(new BatchScratch());
    CUDASUCCESS_OR_FATAL(cudaStreamCreateWithFlags(&slot->stream, cudaStreamNonBlocking));
  }
  return *slot;
}

void GrowTo(CUDAVector<char>* buf, size_t bytes) {
  if (buf->Size() < bytes) {
    buf->ResizeDiscard(bytes);
  }
}

/*! \brief the shared-memory class of a launch: jobs of one class run together (a launch reserves its largest) */
int SharedClass(size_t bytes) {
  int c = 0;
  while ((size_t(4096) << c) < bytes) {
    ++c;
  }
  return c;
}

/*!
 * \brief the launch a job joins: layout, staging, categorical kernel, shared-memory class, groups per task and
 *        threads per block. A launch runs every block with its largest job's threads and reserves its largest shared
 *        memory, so jobs of other block sizes would hold idle threads for the whole block.
 */
std::tuple<bool, bool, bool, int, int, int> LaunchKey(const PreparedJob& p) {
  return std::make_tuple(p.plan.compact, p.plan.stage_rows, p.categorical, SharedClass(p.shared), p.plan.task_groups,
                         p.plan.block_threads);
}

template <typename T>
void LaunchJobs(const std::vector<PreparedJob>& prepared, const std::vector<CUDAPredictJob>& jobs,
                const DeviceRows<T>* rows_of, double* const* out_of, double* partials, cudaStream_t stream,
                CUDAVector<char>* tables, PinnedHostBuffer* host_tables, std::vector<size_t>* order) {
  order->resize(prepared.size());
  for (size_t i = 0; i < prepared.size(); ++i) {
    (*order)[i] = i;
  }
  std::stable_sort(order->begin(), order->end(),
                   [&](size_t a, size_t b) { return LaunchKey(prepared[a]) < LaunchKey(prepared[b]); });
  const size_t table_bytes = prepared.size() * sizeof(PairwiseJob<T>);
  GrowTo(tables, table_bytes + 1);
  PairwiseJob<T>* host = reinterpret_cast<PairwiseJob<T>*>(host_tables->Reserve(table_bytes + 1));
  size_t begin = 0;
  while (begin < order->size()) {
    size_t end = begin + 1;
    while (end < order->size() && LaunchKey(prepared[(*order)[end]]) == LaunchKey(prepared[(*order)[begin]])) {
      ++end;
    }
    PairwiseJob<T>* table = host + begin;
    int64_t blocks = 0, cells = 0;
    size_t shared = 0;
    bool categorical = false;
    for (size_t t = begin; t < end; ++t) {
      const size_t i = (*order)[t];
      const PreparedJob& p = prepared[i];
      PairwiseJob<T>& job = table[t - begin];
      job = PairwiseJob<T>();
      job.forest = p.forest->View<T>();
      job.rows = rows_of[i];
      job.tree_begin = p.tree_begin;
      job.num_iteration = jobs[p.index].range.num_iteration;
      job.num_tree_per_iteration = p.num_tree_per_iteration;
      job.plan = p.plan;
      job.conv = p.scalar_conv;
      job.out = out_of[i];
      job.partials = p.plan.num_spans > 1 ? partials + p.part_offset : nullptr;
      job.block_begin = blocks;
      job.cell_begin = cells;
      blocks += ((job.rows.num_row + p.plan.tile_rows - 1) / p.plan.tile_rows) * p.plan.num_spans *
                ((p.num_tree_per_iteration + p.plan.out_chunk - 1) / p.plan.out_chunk);
      cells += job.rows.num_row * p.num_tree_per_iteration;
      shared = std::max(shared, p.shared);
      categorical = categorical || p.categorical;
    }
    const size_t count = end - begin;
    PairwiseJob<T>* device_table = reinterpret_cast<PairwiseJob<T>*>(tables->RawData()) + begin;
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(device_table, table, count * sizeof(PairwiseJob<T>), cudaMemcpyHostToDevice,
                                         stream));
    const PreparedJob& first = prepared[(*order)[begin]];
    LaunchPredictPairwiseJobs<T>(table, static_cast<int>(count), device_table, categorical, first.plan.compact,
                                 first.plan.stage_rows, shared, stream);
    begin = end;
  }
}

}  // namespace

void CUDAPredictor::PredictMany(const std::vector<CUDAPredictJob>& jobs, const CUDAPredictRequest& common,
                                CUDAPredictStats* stats) {
  if (common.data_type != C_API_DTYPE_FLOAT32 && common.data_type != C_API_DTYPE_FLOAT64) {
    Log::Fatal("CUDA predictor: the input must be float32 or float64");
  }
  if (common.predict_type != C_API_PREDICT_NORMAL && common.predict_type != C_API_PREDICT_RAW_SCORE) {
    Log::Fatal("CUDA predictor: a batch of models predicts normal or raw scores only");
  }
  const bool is_double = common.data_type == C_API_DTYPE_FLOAT64;
  const size_t elem = is_double ? sizeof(double) : sizeof(float);
  int device_id = common.device_id;
  if (common.on_device) {
    device_id = -1;
    for (const CUDAPredictJob& job : jobs) {
      if (job.num_row == 0 || job.data == nullptr) {
        continue;
      }
      cudaPointerAttributes attr;
      CUDASUCCESS_OR_FATAL(cudaPointerGetAttributes(&attr, job.data));
      if (attr.type != cudaMemoryTypeDevice && attr.type != cudaMemoryTypeManaged) {
        Log::Fatal("CUDA predictor: an input of the batch is not in device memory");
      }
      if (device_id >= 0 && attr.device != device_id) {
        Log::Fatal("CUDA predictor: the inputs of a batch must be on one device (%d and %d)", device_id, attr.device);
      }
      device_id = attr.device;
    }
  }
  DeviceGuard guard(device_id);
  device_id = guard.device();
  BatchScratch& scratch = BatchScratchOf(device_id);
  std::lock_guard<std::mutex> scratch_lock(scratch.mutex);
  // which jobs batch: the default mode, scalar leaves, no linear leaves; the others go through Predict one by one
  std::vector<PreparedJob>& prepared = scratch.prepared;
  std::vector<size_t>& solo = scratch.solo;
  prepared.clear();
  solo.clear();
  for (size_t i = 0; i < jobs.size(); ++i) {
    const CUDAPredictJob& job = jobs[i];
    const Boosting::TreeRangeView view = job.boosting->RangeShape(job.range);
    const int expected = job.boosting->NumPredictOneRow(job.range.start_iteration, job.range.num_iteration, false,
                                                        false);
    if (expected != view.num_output) {
      Log::Fatal("CUDA predictor: %d values per row, the model's prediction has %d", view.num_output, expected);
    }
    if (job.num_row == 0) {
      continue;
    }
    if (common.deterministic || view.vector_leaf || job.range.num_iteration == 0 ||
        job.boosting->GetCatCTRPool() != nullptr ||
        job.boosting->GetFeaturePool() != nullptr ||
        job.boosting->GetObliquePool() != nullptr ||
        job.early_stop.IsActive(job.range.num_iteration)) {
      solo.push_back(i);
      continue;
    }
    std::shared_ptr<const CUDAPackedForest> forest;
    if (FalcataDebug().predict_compact != 0) {
      forest = job.predictor->GetForest(job.boosting, device_id, is_double, true);
      if (!forest->fits()) {
        forest = nullptr;
      }
    }
    if (forest == nullptr) {
      forest = job.predictor->GetForest(job.boosting, device_id, is_double, false);
    }
    if (forest->has_linear()) {
      solo.push_back(i);
      continue;
    }
    PreparedJob p;
    p.index = i;
    p.forest = forest;
    p.num_tree_per_iteration = view.num_tree_per_iteration;
    p.num_output = view.num_output;
    p.num_feature = view.num_feature;
    p.tree_begin = job.range.start_iteration * view.num_tree_per_iteration;
    if (forest->num_trees() < p.tree_begin + job.range.num_iteration * view.num_tree_per_iteration) {
      Log::Fatal("CUDA predictor: the packed model has %d trees, the prediction needs %d", forest->num_trees(),
                 p.tree_begin + job.range.num_iteration * view.num_tree_per_iteration);
    }
    p.categorical = forest->has_categorical();
    if (common.predict_type == C_API_PREDICT_NORMAL) {
      p.conv = job.boosting->DescribeOutputConversion(job.range);
      if (!p.conv.is_noop()) {
        // deterministic=false is safe here because deterministic jobs route through Predict individually above.
        if (CanConvertOnDevice(p.conv, false)) {
          if (!p.conv.is_rowwise()) {
            p.scalar_conv = MakeScalarOutputConversion(p.conv);
          } else {
            p.post_device_convert = true;
          }
        } else {
          p.host_convert = true;
        }
      }
    }
    stats->forest_bytes += forest->Bytes();
    prepared.push_back(p);
  }
  // each job's plan is its own predict's: spans sized for the device as if the job ran alone. A batch-wide target
  // (spans sized so that every block of the batch did about the same rows x trees) gave each job 1-2 spans, and the
  // jobs whose trees are deep or wide left a tail: predict_many ran 1.07-1.45x slower than a loop of predict calls
  // on 500-row jobs of 32-99 real models, and 0.85-1.06x of the loop with each job's own plan.
  for (PreparedJob& p : prepared) {
    const CUDAPredictJob& job = jobs[p.index];
    p.plan = ChoosePairwisePlan(device_id, job.num_row, job.num_col, p.num_feature, p.num_tree_per_iteration,
                                job.range.num_iteration, elem, p.forest->max_depth());
    p.plan.compact = p.forest->compact();
    p.plan.ilp = 8;   // the batched kernel is built for 8 walks in flight
    p.shared = PairwiseSharedBytes(p.plan, job.num_col, elem);
  }
  // device buffers: host inputs (one copy per distinct input), host outputs, span sums
  cudaStream_t stream = common.on_device ? common.stream : scratch.stream;
  std::vector<HostInput>& inputs = scratch.inputs;
  inputs.clear();
  int64_t in_elems = 0, out_elems = 0, part_elems = 0;
  for (size_t i = 0; i < prepared.size(); ++i) {
    PreparedJob& p = prepared[i];
    const CUDAPredictJob& job = jobs[p.index];
    if (!common.on_device) {
      const bool row_major = job.col_stride == 1 && job.row_stride == job.num_col;
      const bool col_major = job.row_stride == 1 && job.col_stride == job.num_row;
      if (!row_major && !col_major) {
        Log::Fatal("CUDA predictor: a host input must be C- or F-contiguous");
      }
      HostInput input;
      input.key = std::make_tuple(job.data, job.num_row, job.num_col, job.row_stride, job.col_stride);
      input.job = i;
      inputs.push_back(input);
      p.out_offset = out_elems;
      out_elems += job.num_row * p.num_output;
    }
    if (p.plan.num_spans > 1) {
      p.part_offset = part_elems;
      part_elems += static_cast<int64_t>(p.plan.num_spans) * job.num_row * p.num_tree_per_iteration;
    }
  }
  // one device copy per distinct host input: equal keys are adjacent once sorted (stable: the first job copies)
  std::stable_sort(inputs.begin(), inputs.end(),
                   [](const HostInput& a, const HostInput& b) { return a.key < b.key; });
  for (size_t i = 0; i < inputs.size(); ++i) {
    PreparedJob& p = prepared[inputs[i].job];
    if (i > 0 && inputs[i].key == inputs[i - 1].key) {
      p.in_offset = prepared[inputs[i - 1].job].in_offset;
      continue;
    }
    p.in_offset = in_elems;
    in_elems += jobs[p.index].num_row * jobs[p.index].num_col;
  }
  CUDAVector<char>& in_buf = scratch.in;
  CUDAVector<char>& out_buf = scratch.out;
  CUDAVector<char>& part_buf = scratch.part;
  CUDAVector<char>& tables = scratch.tables;
  if (in_elems > 0) GrowTo(&in_buf, static_cast<size_t>(in_elems) * elem);
  if (out_elems > 0) GrowTo(&out_buf, static_cast<size_t>(out_elems) * sizeof(double));
  if (part_elems > 0) GrowTo(&part_buf, static_cast<size_t>(part_elems) * sizeof(double));
  stats->scratch_bytes = VectorBytes(in_buf) + VectorBytes(out_buf) + VectorBytes(part_buf);
  stats->num_chunks = 1;
  stats->chunk_rows = 0;
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (i > 0 && inputs[i].key == inputs[i - 1].key) {
      continue;
    }
    const PreparedJob& p = prepared[inputs[i].job];
    const CUDAPredictJob& job = jobs[p.index];
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(in_buf.RawData() + p.in_offset * elem, job.data,
                                         static_cast<size_t>(job.num_row) * job.num_col * elem,
                                         cudaMemcpyHostToDevice, stream));
  }
  std::vector<double*>& out_of = scratch.out_of;
  out_of.resize(prepared.size());
  for (size_t i = 0; i < prepared.size(); ++i) {
    const PreparedJob& p = prepared[i];
    out_of[i] = common.on_device ? reinterpret_cast<double*>(jobs[p.index].out)
                                 : reinterpret_cast<double*>(out_buf.RawData()) + p.out_offset;
  }
  double* partials = reinterpret_cast<double*>(part_buf.RawData());
  auto rows_for = [&](auto tag, std::vector<DeviceRows<decltype(tag)>>* rows) {
    using T = decltype(tag);
    rows->resize(prepared.size());
    for (size_t i = 0; i < prepared.size(); ++i) {
      const CUDAPredictJob& job = jobs[prepared[i].index];
      DeviceRows<T>& r = (*rows)[i];
      r.num_row = job.num_row;
      r.num_col = job.num_col;
      if (common.on_device) {
        r.data = reinterpret_cast<const T*>(job.data);
        r.row_stride = job.row_stride;
        r.col_stride = job.col_stride;
      } else {
        r.data = reinterpret_cast<const T*>(in_buf.RawData()) + prepared[i].in_offset;
        const bool row_major = job.col_stride == 1 && job.row_stride == job.num_col;
        r.row_stride = row_major ? job.num_col : 1;
        r.col_stride = row_major ? 1 : job.num_row;
      }
    }
  };
  if (!prepared.empty()) {
    if (is_double) {
      rows_for(0.0, &scratch.rows_double);
      LaunchJobs<double>(prepared, jobs, scratch.rows_double.data(), out_of.data(), partials, stream, &tables,
                         &scratch.host_tables, &scratch.order);
    } else {
      rows_for(0.0f, &scratch.rows_float);
      LaunchJobs<float>(prepared, jobs, scratch.rows_float.data(), out_of.data(), partials, stream, &tables,
                        &scratch.host_tables, &scratch.order);
    }
    if (common.predict_type == C_API_PREDICT_NORMAL) {
      for (size_t i = 0; i < prepared.size(); ++i) {
        const PreparedJob& p = prepared[i];
        if (!p.post_device_convert) {
          continue;
        }
        const CUDAPredictJob& job = jobs[p.index];
        LaunchConvertOutputKernel(out_of[i], job.num_row, p.num_output, p.conv, stream);
      }
    }
  }
  // host outputs: one copy of the whole output buffer (page-locked), then each job's part on the host
  const double* host_out = nullptr;
  if (!common.on_device && out_elems > 0) {
    const size_t bytes = static_cast<size_t>(out_elems) * sizeof(double);
    host_out = reinterpret_cast<const double*>(scratch.host_out.Reserve(bytes));
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(scratch.host_out.data, out_buf.RawData(), bytes, cudaMemcpyDeviceToHost,
                                         stream));
  }
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
  if (host_out != nullptr) {
    for (const PreparedJob& p : prepared) {
      const CUDAPredictJob& job = jobs[p.index];
      std::memcpy(job.out, host_out + p.out_offset, static_cast<size_t>(job.num_row) * p.num_output * sizeof(double));
    }
  }
  if (common.predict_type == C_API_PREDICT_NORMAL) {
    for (const PreparedJob& p : prepared) {
      if (!p.host_convert) {
        continue;
      }
      const CUDAPredictJob& job = jobs[p.index];
      const size_t n = static_cast<size_t>(job.num_row) * p.num_output;
      if (common.on_device) {
        std::vector<double>& host = scratch.convert;
        host.resize(n);
        CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(host.data(), job.out, n * sizeof(double), cudaMemcpyDeviceToHost,
                                             stream));
        CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
        ConvertOnHost(job.boosting, job.range, host.data(), job.num_row, p.num_output);
        CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(job.out, host.data(), n * sizeof(double), cudaMemcpyHostToDevice,
                                             stream));
        CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
      } else {
        ConvertOnHost(job.boosting, job.range, reinterpret_cast<double*>(job.out), job.num_row, p.num_output);
      }
    }
  }
  for (size_t i : solo) {
    const CUDAPredictJob& job = jobs[i];
    CUDAPredictRequest r = common;
    r.data = job.data;
    r.num_row = job.num_row;
    r.num_col = job.num_col;
    r.row_stride = job.row_stride;
    r.col_stride = job.col_stride;
    r.out = job.out;
    r.device_id = device_id;
    r.early_stop = job.early_stop;
    CUDAPredictStats s;
    job.predictor->Predict(job.boosting, job.range, r, &s);
    stats->scratch_bytes = std::max(stats->scratch_bytes, s.scratch_bytes);
  }
}

void CUDAPredictor::PartialDependence(const Boosting* boosting,
                                      const Boosting::PredictRange& range,
                                      const int32_t* target_features,
                                      int32_t num_target_features,
                                      const double* grid_values,
                                      int32_t num_grid_points,
                                      const void* data,
                                      int data_type,
                                      int64_t num_row,
                                      int32_t num_col,
                                      int64_t row_stride,
                                      int64_t col_stride,
                                      const double* sample_weight,
                                      int method,
                                      bool raw_score,
                                      int device_id,
                                      double* out) {
  const Boosting::TreeRangeView view = boosting->RangeShape(range);
  const int num_output = view.num_output;
  const size_t out_elems = static_cast<size_t>(num_grid_points) * static_cast<size_t>(num_output);
  if (num_grid_points <= 0) {
    return;
  }
  if (range.num_iteration <= 0) {
    std::memset(out, 0, out_elems * sizeof(double));
    return;
  }

  // Check GPU kernel eligibility; fall back transparently to CPU for exotic models/conversions.
  const bool has_embed = (boosting->GetCatCTRPool() != nullptr ||
                          boosting->GetFeaturePool() != nullptr ||
                          boosting->GetObliquePool() != nullptr);
  const bool brute = (method == C_API_PDP_METHOD_BRUTE);

  Boosting::OutputConversion conv;
  conv.kind = Boosting::OutputConversion::kNone;
  if (brute && !raw_score) {
    conv = boosting->DescribeOutputConversion(range);
  } else {
    conv.average_divisor = boosting->DescribeOutputConversion(range).average_divisor;
  }

  const bool rowwise_conv = (brute && !raw_score && conv.is_rowwise());
  const bool unsupported_conv =
      (brute && !raw_score &&
       (conv.kind == Boosting::OutputConversion::kHostOnly ||
        (rowwise_conv && conv.kind != Boosting::OutputConversion::kSoftmax &&
         conv.kind != Boosting::OutputConversion::kNormalize)));
  const bool unsupported_shape =
      (num_target_features > 8 || (brute && num_output > 64) || boosting->IsLinear() || has_embed ||
       (brute && data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) || unsupported_conv);

  if (unsupported_shape) {
    if (brute) {
      boosting->PartialDependenceBrute(target_features, num_target_features, grid_values, num_grid_points, data,
                                       data_type, num_row, num_col, row_stride, col_stride, sample_weight, raw_score,
                                       range, out);
    } else {
      boosting->PartialDependenceRecursion(target_features, num_target_features, grid_values, num_grid_points, range,
                                           out);
    }
    return;
  }

  DeviceGuard guard(device_id);
  const int dev = guard.device();
  // Always pack with double thresholds so double-precision grid_values never lose precision.
  std::shared_ptr<const CUDAPackedForest> forest = GetForest(boosting, dev, /*double_thresholds=*/true, false);
  if (!brute && forest->max_depth() >= 63) {
    boosting->PartialDependenceRecursion(target_features, num_target_features, grid_values, num_grid_points, range,
                                         out);
    return;
  }
  const int tree_begin = range.start_iteration * view.num_tree_per_iteration;
  const DeviceForestView<double> fv = forest->View<double>();

  Scratch scratch(this, dev);
  cudaStream_t stream = scratch.Stream(0);

  CUDAVector<int32_t> d_tf(static_cast<size_t>(num_target_features));
  CUDAVector<double> d_grid(static_cast<size_t>(num_grid_points) * static_cast<size_t>(num_target_features));
  CUDAVector<double> d_out(out_elems);
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_tf.RawData(), target_features,
                                       static_cast<size_t>(num_target_features) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_grid.RawData(), grid_values,
                                       static_cast<size_t>(num_grid_points) *
                                           static_cast<size_t>(num_target_features) * sizeof(double),
                                       cudaMemcpyHostToDevice, stream));

  if (!brute) {
    const double avg_div = conv.average_divisor > 1 ? static_cast<double>(conv.average_divisor) : 1.0;
    LaunchPredictPDPRecursionKernel(fv, tree_begin, range.num_iteration, view.num_tree_per_iteration,
                                    d_tf.RawData(), num_target_features, d_grid.RawData(), num_grid_points,
                                    avg_div, d_out.RawData(), stream);
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(out, d_out.RawData(), out_elems * sizeof(double),
                                         cudaMemcpyDeviceToHost, stream));
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
    return;
  }

  // Brute method: validate weights, zero d_out, stream X in chunks so huge datasets never OOM.
  if (num_row <= 0) {
    std::memset(out, 0, out_elems * sizeof(double));
    return;
  }
  double total_weight = 0.0;
  if (sample_weight != nullptr) {
    for (int64_t r = 0; r < num_row; ++r) {
      const double w = sample_weight[r];
      if (!std::isfinite(w) || w < 0.0) {
        Log::Fatal("Partial dependence: sample_weight must be finite and non-negative.");
      }
      total_weight += w;
    }
    if (!(total_weight > 0.0)) {
      Log::Fatal("Partial dependence: sum of sample_weight must be positive.");
    }
  } else {
    total_weight = static_cast<double>(num_row);
  }

  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_out.RawData(), 0, out_elems * sizeof(double), stream));

  const bool is_double = (data_type == C_API_DTYPE_FLOAT64);
  const size_t elem = is_double ? sizeof(double) : sizeof(float);
  const bool row_major = (col_stride == 1 && row_stride == num_col);
  const bool col_major = (row_stride == 1 && col_stride == num_row);
  if (!row_major && !col_major) {
    Log::Fatal("CUDA partial dependence: host input must be C- or F-contiguous.");
  }

  const size_t row_bytes = std::max<size_t>(1, static_cast<size_t>(num_col)) * elem;
  constexpr size_t kMaxChunkBytes = size_t(128) << 20;
  int64_t chunk_rows = std::max<int64_t>(1, std::min<int64_t>(num_row, static_cast<int64_t>(kMaxChunkBytes / row_bytes)));
  if (col_major) {
    // Transpose column-major slices on host into contiguous row-major staging chunks.
    chunk_rows = std::min<int64_t>(chunk_rows, num_row);
  }

  CUDAVector<char> d_chunk(static_cast<size_t>(chunk_rows) * row_bytes);
  CUDAVector<double> d_w;
  if (sample_weight != nullptr) {
    d_w.Resize(static_cast<size_t>(chunk_rows));
  }
  std::vector<char> host_stage;
  if (col_major) {
    host_stage.resize(static_cast<size_t>(chunk_rows) * row_bytes);
  }

  const bool apply_convert = (!raw_score && !conv.is_noop());
  const ScalarOutputConversion scalar_conv = MakeScalarOutputConversion(conv);

  for (int64_t r0 = 0; r0 < num_row; r0 += chunk_rows) {
    const int64_t nr = std::min<int64_t>(chunk_rows, num_row - r0);
    const void* src_ptr = nullptr;
    if (row_major) {
      src_ptr = reinterpret_cast<const char*>(data) + r0 * static_cast<int64_t>(row_bytes);
    } else {
      if (is_double) {
        const double* src = reinterpret_cast<const double*>(data);
        double* dst = reinterpret_cast<double*>(host_stage.data());
        for (int64_t r = 0; r < nr; ++r) {
          for (int32_t c = 0; c < num_col; ++c) {
            dst[r * num_col + c] = src[(r0 + r) + static_cast<int64_t>(c) * col_stride];
          }
        }
      } else {
        const float* src = reinterpret_cast<const float*>(data);
        float* dst = reinterpret_cast<float*>(host_stage.data());
        for (int64_t r = 0; r < nr; ++r) {
          for (int32_t c = 0; c < num_col; ++c) {
            dst[r * num_col + c] = src[(r0 + r) + static_cast<int64_t>(c) * col_stride];
          }
        }
      }
      src_ptr = host_stage.data();
    }

    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_chunk.RawData(), src_ptr, static_cast<size_t>(nr) * row_bytes,
                                         cudaMemcpyHostToDevice, stream));
    const double* d_w_ptr = nullptr;
    if (sample_weight != nullptr) {
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_w.RawData(), sample_weight + r0, static_cast<size_t>(nr) * sizeof(double),
                                           cudaMemcpyHostToDevice, stream));
      d_w_ptr = d_w.RawData();
    }

    if (is_double) {
      DeviceRows<double> rows{reinterpret_cast<const double*>(d_chunk.RawData()), nr, num_col, num_col, 1};
      LaunchPredictPDPBruteKernel<double>(fv, rows, tree_begin, range.num_iteration, view.num_tree_per_iteration,
                                          d_tf.RawData(), num_target_features, d_grid.RawData(), num_grid_points,
                                          d_w_ptr, apply_convert, rowwise_conv, scalar_conv, d_out.RawData(), stream);
    } else {
      DeviceRows<float> rows{reinterpret_cast<const float*>(d_chunk.RawData()), nr, num_col, num_col, 1};
      LaunchPredictPDPBruteKernel<float>(fv, rows, tree_begin, range.num_iteration, view.num_tree_per_iteration,
                                         d_tf.RawData(), num_target_features, d_grid.RawData(), num_grid_points,
                                         d_w_ptr, apply_convert, rowwise_conv, scalar_conv, d_out.RawData(), stream);
    }
    if (col_major) {
      // Wait before reusing host_stage on the next chunk.
      CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
    }
  }

  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(out, d_out.RawData(), out_elems * sizeof(double),
                                       cudaMemcpyDeviceToHost, stream));
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
  for (size_t idx = 0; idx < out_elems; ++idx) {
    out[idx] /= total_weight;
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
