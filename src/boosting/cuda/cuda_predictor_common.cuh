/*!
 * Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
 * See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_CUDA_CUDA_PREDICTOR_COMMON_CUH_
#define FALCATA_SRC_BOOSTING_CUDA_CUDA_PREDICTOR_COMMON_CUH_

#include "cuda_predictor.hpp"

#ifdef USE_CUDA

#include <cstdint>

namespace Falcata {

void LaunchPairwiseCombineKernel(const double* partials, int64_t cells, int num_spans, double* out,
                                 cudaStream_t stream);

namespace cuda_predictor_detail {

constexpr int kRowBlockSize = 256;
constexpr int kCombineBlockSize = 128;
constexpr int kMissingZero = 1;   // MissingType::Zero
constexpr int kMissingNaN = 2;    // MissingType::NaN

__device__ __forceinline__ int FastDiv(int n, const FastDiv32& fd) {
  return static_cast<int>(__umulhi(static_cast<uint32_t>(n), fd.mul) >> fd.shift);
}

inline size_t CombineSharedBytes(int max_spans) {
  int levels = 1;
  while ((static_cast<uint64_t>(1) << levels) <= static_cast<uint64_t>(max_spans) && levels < 31) {
    ++levels;
  }
  return static_cast<size_t>(levels) * kCombineBlockSize * sizeof(double);
}

__device__ __forceinline__ uint32_t ThresholdBits(float t) { return __float_as_uint(t); }
__device__ __forceinline__ uint32_t ThresholdBits(double t) { return static_cast<uint32_t>(__double2loint(t)); }

// RowPairFunctionFromDenseMatrix keeps a value only if |x| > kZeroThreshold (1e-35f) or x is NaN: the CPU predictor
// sees every other value as 0
__device__ __forceinline__ float SnapZero(float x) { return fabsf(x) <= 1e-35f ? 0.0f : x; }
__device__ __forceinline__ double SnapZero(double x) {
  return fabs(x) <= static_cast<double>(1e-35f) ? 0.0 : x;
}

/*! \brief reads features of one row from global memory */
template <typename TIn>
struct GlobalRow {
  const TIn* base;
  int32_t num_col;
  int64_t col_stride;
  __device__ __forceinline__ TIn operator()(uint32_t feature) const {
    // with predict_disable_shape_check a model feature past the input's columns is 0, as in the CPU buffer
    if (feature >= static_cast<uint32_t>(num_col)) {
      return TIn(0);
    }
    const TIn v = col_stride == 1 ? __ldg(base + feature) : __ldg(base + static_cast<int64_t>(feature) * col_stride);
    return SnapZero(v);
  }
};

/*! \brief reads features of one row staged in shared memory over at least the model's features (no bounds check) */
template <typename TIn>
struct StagedRow {
  const TIn* base;
  __device__ __forceinline__ TIn operator()(uint32_t feature) const { return base[feature]; }
};

// Tree::CategoricalDecision on the double value
template <typename TThr>
__device__ __forceinline__ int CategoricalNext(const PackedNode<TThr>& node, double v,
                                               const DeviceForestView<TThr>& forest) {
  if (!(v >= -2147483648.0 && v <= 2147483647.0)) {
    return node.right;
  }
  const int iv = static_cast<int>(v);
  if (iv < 0) {
    return node.right;
  }
  const uint32_t range = ThresholdBits(node.threshold);
  const int64_t word_begin = forest.cat_range[2 * static_cast<int64_t>(range)];
  const int64_t word_count = forest.cat_range[2 * static_cast<int64_t>(range) + 1];
  const int64_t word = iv / 32;
  if (word < word_count && ((forest.cat_words[word_begin + word] >> (iv % 32)) & 1u)) {
    return node.left;
  }
  return node.right;
}

// Tree::NumericalDecision; x is already zero-snapped, so IsZero(x) is x == 0
template <typename TIn, typename TThr>
__device__ __forceinline__ int NumericalNext(const PackedNode<TThr>& node, TIn x) {
  const uint32_t ff = node.feature_flags;
  const int missing = static_cast<int>((ff >> kNodeMissingShift) & 3u);
  if (isnan(x)) {
    if (missing == kMissingNaN || missing == kMissingZero) {
      return (ff & kNodeDefaultLeft) ? node.left : node.right;
    }
    x = TIn(0);
  } else if (missing == kMissingZero && x == TIn(0)) {
    return (ff & kNodeDefaultLeft) ? node.left : node.right;
  }
  return x <= node.threshold ? node.left : node.right;
}

template <typename TIn, typename TThr, bool HAS_CAT, typename Row>
__device__ __forceinline__ int Step(const DeviceForestView<TThr>& forest, const Row& row, int node) {
  const PackedNode<TThr> n = forest.nodes[node];
  const TIn x = row(n.feature_flags & kNodeFeatureMask);
  if (HAS_CAT && (n.feature_flags & kNodeCategorical)) {
    return CategoricalNext(n, static_cast<double>(x), forest);
  }
  return NumericalNext<TIn, TThr>(n, x);
}

/*! \brief the global leaf the row reaches in a tree */
template <typename TIn, typename TThr, bool HAS_CAT, typename Row>
__device__ __forceinline__ int FindLeaf(const DeviceForestView<TThr>& forest, const Row& row, int tree) {
  int node = forest.tree_root[tree];
  while (node >= 0) {
    node = Step<TIn, TThr, HAS_CAT>(forest, row, node);
  }
  return ~node;
}

// Tree::Predict for a linear tree: const + sum coeff_i * x_i in order, or the leaf value when an input is not finite
template <typename TIn, typename TThr, typename Row>
__device__ __forceinline__ double LinearLeafValue(const DeviceForestView<TThr>& forest, const Row& row, int leaf) {
  double out = forest.linear_const[leaf];
  const int64_t end = forest.linear_begin[leaf + 1];
  for (int64_t i = forest.linear_begin[leaf]; i < end; ++i) {
    const double v = static_cast<double>(row(static_cast<uint32_t>(forest.linear_feature[i])));
    if (!isfinite(static_cast<float>(v))) {
      return forest.leaf_values[leaf];
    }
    out = __dadd_rn(out, __dmul_rn(forest.linear_coeff[i], v));
  }
  return out;
}

template <typename TIn, typename TThr, bool HAS_LINEAR, typename Row>
__device__ __forceinline__ double LeafValue(const DeviceForestView<TThr>& forest, const Row& row, int tree, int leaf) {
  if (HAS_LINEAR && forest.tree_is_linear[tree]) {
    return LinearLeafValue<TIn, TThr>(forest, row, leaf);
  }
  return forest.leaf_values[leaf];
}

// ---- the compact layout (CompactSlot): the walk reads one slot per level, and the slot that reaches a leaf is its value

__device__ __forceinline__ float SlotThreshold(const CompactSlot<float>& s) { return __uint_as_float(s.lo); }
__device__ __forceinline__ double SlotThreshold(const CompactSlot<double>& s) { return s.value; }
__device__ __forceinline__ uint32_t SlotRange(const CompactSlot<float>& s) { return s.lo; }
__device__ __forceinline__ uint32_t SlotRange(const CompactSlot<double>& s) {
  return static_cast<uint32_t>(__double2loint(s.value));
}
__device__ __forceinline__ double SlotValue(const CompactSlot<float>& s) {
  return __hiloint2double(static_cast<int>(s.meta), static_cast<int>(s.lo));
}
__device__ __forceinline__ double SlotValue(const CompactSlot<double>& s) { return s.value; }

__device__ __forceinline__ CompactSlot<float> LoadSlot(const CompactSlot<float>* slots, uint32_t pos) {
  const uint2 u = __ldg(reinterpret_cast<const uint2*>(slots + pos));
  CompactSlot<float> s;
  s.lo = u.x;
  s.meta = u.y;
  return s;
}
__device__ __forceinline__ CompactSlot<double> LoadSlot(const CompactSlot<double>* slots, uint32_t pos) {
  const uint4 u = __ldg(reinterpret_cast<const uint4*>(slots + pos));
  CompactSlot<double> s;
  s.value = __hiloint2double(static_cast<int>(u.y), static_cast<int>(u.x));
  s.meta = u.z;
  s.pad = u.w;
  return s;
}

// Tree::NumericalDecision as a direction (x is zero-snapped)
template <typename TIn, typename TThr>
__device__ __forceinline__ bool GoesLeft(TIn x, TThr threshold, uint32_t meta, bool fast_nan) {
  if (fast_nan) {
    // MissingType::NaN with non-NaN threshold: IEEE unordered/ordered compare handles NaN in one instruction
    return (meta & kSlotDefaultLeft) ? !(x > threshold) : (x <= threshold);
  }
  const int missing = static_cast<int>((meta >> kSlotMissingShift) & 3u);
  if (isnan(x)) {
    if (missing == kMissingNaN || missing == kMissingZero) {
      return (meta & kSlotDefaultLeft) != 0;
    }
    x = TIn(0);
  } else if (missing == kMissingZero && x == TIn(0)) {
    return (meta & kSlotDefaultLeft) != 0;
  }
  return x <= threshold;
}

// Tree::CategoricalDecision as a direction
template <typename TThr>
__device__ __forceinline__ bool CategoryGoesLeft(uint32_t range, double v, const DeviceForestView<TThr>& forest) {
  if (!(v >= -2147483648.0 && v <= 2147483647.0)) {
    return false;
  }
  const int iv = static_cast<int>(v);
  if (iv < 0) {
    return false;
  }
  const int64_t word_begin = forest.cat_range[2 * static_cast<int64_t>(range)];
  const int64_t word_count = forest.cat_range[2 * static_cast<int64_t>(range) + 1];
  const int64_t word = iv / 32;
  return word < word_count && ((forest.cat_words[word_begin + word] >> (iv % 32)) & 1u);
}

// one level from slot `pos` (an internal node): returns the child's slot; *leaf tells whether that child is a leaf
template <typename TIn, typename TThr, bool HAS_CAT, typename Row>
__device__ __forceinline__ uint32_t SlotStep(const DeviceForestView<TThr>& forest, const Row& row, uint32_t pos,
                                             bool* leaf) {
  const CompactSlot<TThr> s = LoadSlot(forest.slots, pos);
  const uint32_t meta = s.meta;
  const uint32_t low = meta & kSlotLowMask;
  const TIn x = row(low & forest.feature_mask);
  bool left;
  if (HAS_CAT && (meta & kSlotCategorical)) {
    left = CategoryGoesLeft(SlotRange(s), static_cast<double>(x), forest);
  } else {
    left = GoesLeft<TIn, TThr>(x, SlotThreshold(s), meta, forest.fast_nan_missing);
  }
  *leaf = (meta & (left ? kSlotLeftLeaf : kSlotRightLeaf)) != 0;
  return pos + (low >> forest.feature_bits) + (left ? 0u : 1u);
}

// adds element `index` (0-based, in order) to a binary-counter stack of aligned subtree sums (entry l at stack[l*stride])
__device__ __forceinline__ void PairwisePush(double* stack, int stride, unsigned index, double x) {
  int level = 0;
  while ((index >> level) & 1u) {
    x = __dadd_rn(stack[level * stride], x);
    ++level;
  }
  stack[level * stride] = x;
}

// the root of the aligned tree over the `count` elements pushed (missing ones count as 0.0, which changes nothing)
__device__ __forceinline__ double PairwiseFinish(const double* stack, int stride, unsigned count) {
  double acc = 0.0;
  bool have = false;
  for (int level = 0; (count >> level) != 0u; ++level) {
    if ((count >> level) & 1u) {
      acc = have ? __dadd_rn(stack[level * stride], acc) : stack[level * stride];
      have = true;
    }
  }
  return acc;
}

inline unsigned int Blocks(int64_t n, int per_block) {
  return static_cast<unsigned int>((n + per_block - 1) / per_block);
}

}  // namespace cuda_predictor_detail

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_BOOSTING_CUDA_CUDA_PREDICTOR_COMMON_CUH_
