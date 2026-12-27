/*!
 * Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
 * See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_CUDA_CUDA_PREDICTOR_COMMON_CUH_
#define FALCATA_SRC_BOOSTING_CUDA_CUDA_PREDICTOR_COMMON_CUH_

#include "cuda_predictor.hpp"

#ifdef USE_CUDA

#include <cstddef>
#include <cstdint>

namespace Falcata {

void LaunchPairwiseCombineKernel(const double* partials, int64_t cells, int num_spans,
                                 const ScalarOutputConversion& conv, double* out, cudaStream_t stream);

void LaunchScalarConvertKernel(double* out, int64_t n, const ScalarOutputConversion& conv, cudaStream_t stream);

namespace cuda_predictor_detail {

template <typename TIn, typename TThr, bool HAS_CAT>
void LaunchPredictPairwiseByCat(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                                int num_iteration, int num_tree_per_iteration, const PairwisePlan& plan,
                                const ScalarOutputConversion& conv, double* out, double* partials,
                                cudaStream_t stream);

template <typename TIn, typename TThr, bool HAS_CAT>
void LaunchPredictEarlyStopByCat(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                                 int num_iteration, int num_tree_per_iteration, const EarlyStopPlan& plan,
                                 const EarlyStopConfig& early_stop, const ScalarOutputConversion& conv, double* out,
                                 cudaStream_t stream);

template <typename TIn, typename TThr, bool HAS_CAT>
void LaunchPredictVectorByCat(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                              int num_tree, int num_output, int sms, size_t max_shared,
                              const EarlyStopConfig& early_stop, double* out, cudaStream_t stream);

__device__ __forceinline__ void ComputeFastDiv32(int d, uint32_t* out_mul, uint8_t* out_shift) {
  if (d <= 1) {
    *out_mul = 0u;
    *out_shift = 0u;
    return;
  }
  const int s = 32 - __clz(static_cast<unsigned>(d - 1));
  const uint64_t num = (1ULL << (31 + s)) + static_cast<uint64_t>(d - 1);
  *out_mul = static_cast<uint32_t>(num / static_cast<uint64_t>(d));
  *out_shift = static_cast<uint8_t>(s - 1);
}

__device__ __forceinline__ void UpdateTop2(double v, double* top1, double* top2) {
  if (v > *top1) {
    *top2 = *top1;
    *top1 = v;
  } else if (v > *top2) {
    *top2 = v;
  }
}

__device__ __forceinline__ void WarpTop2Reduce(double top1, double top2, double* out_top1, double* out_top2) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const double o1 = __shfl_down_sync(0xffffffffu, top1, offset);
    const double o2 = __shfl_down_sync(0xffffffffu, top2, offset);
    if (o1 > top1) {
      top2 = (top1 > o2) ? top1 : o2;
      top1 = o1;
    } else if (o1 > top2) {
      top2 = o1;
    }
  }
  *out_top1 = top1;
  *out_top2 = top2;
}

// Exact CPU multiclass early-stop parity (src/boosting/prediction_early_stop.cpp), including NaN propagation:
// - if pred[0] is NaN: largest stays NaN forever -> never stops;
// - if pred[1] is NaN: second stays NaN unless some pred[i] > pred[0] (i.e. g1 > pred[0]) replaces largest;
// - NaN at pred[i >= 2] fails both > checks and is ignored (already skipped by UpdateTop2).
__device__ __forceinline__ int MulticlassWarpShouldStop(double g1, double g2, double p0, double p1,
                                                        double margin_threshold) {
  if (isnan(p0) || (isnan(p1) && !(g1 > p0))) {
    return 0;
  }
  return (__dsub_rn(g1, g2) > margin_threshold) ? 1 : 0;
}

__host__ __device__ __forceinline__ bool HasScalarConversion(const ScalarOutputConversion& conv) {
  return conv.kind != Boosting::OutputConversion::kNone || conv.avg_div > 1.0;
}

__device__ __forceinline__ double ApplyScalarOutputConversion(double x, const ScalarOutputConversion& conv) {
  if (conv.avg_div > 1.0) {
    x = __ddiv_rn(x, conv.avg_div);
  }
  switch (conv.kind) {
    case Boosting::OutputConversion::kNone:
      break;
    case Boosting::OutputConversion::kSigmoid:
      x = 1.0 / (1.0 + exp(-conv.param * x));
      break;
    case Boosting::OutputConversion::kExp:
      x = exp(x);
      break;
    case Boosting::OutputConversion::kRegSqrt: {
      const double sign = static_cast<double>((x > 0.0) - (x < 0.0));
      x = __dmul_rn(__dmul_rn(sign, x), x);
      break;
    }
    case Boosting::OutputConversion::kSoftplus:
      x = (x < 0.0 ? 0.0 : x) + log1p(exp(-fabs(x)));
      break;
    default:
      break;
  }
  return x;
}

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

// RowPairFunctionFromDenseMatrix keeps a value only if |x| > kZeroThreshold (1e-35f) or x is NaN: the CPU dense
// predictor sees every other value as 0. CSR and Arrow inputs preserve tiny nonzeros except on MissingType::Zero splits
// where Tree::NumericalDecision checks IsZero(x) (|x| <= kZeroThreshold).
__device__ __forceinline__ bool IsZeroVal(float x) { return fabsf(x) <= 1e-35f; }
__device__ __forceinline__ bool IsZeroVal(double x) {
  // Exact IEEE-754 integer check avoids 1/64-rate FP64 DSETP on consumer GPUs:
  // NaN has |bits| > 0x7ff0000000000000ULL so it never tests as zero.
  const uint64_t zero_bits = static_cast<uint64_t>(__double_as_longlong(static_cast<double>(1e-35f)));
  const uint64_t ax = static_cast<uint64_t>(__double_as_longlong(x)) & 0x7fffffffffffffffULL;
  return ax <= zero_bits;
}
__device__ __forceinline__ float SnapZero(float x) { return IsZeroVal(x) ? 0.0f : x; }
__device__ __forceinline__ double SnapZero(double x) { return IsZeroVal(x) ? 0.0 : x; }
template <typename T>
__device__ __forceinline__ T MaybeSnapZero(T x, bool snap_zero) {
  return snap_zero ? SnapZero(x) : x;
}

/*! \brief reads features of one row from global memory */
template <typename TIn>
struct GlobalRow {
  const TIn* base;
  int32_t num_col;
  int64_t col_stride;
  bool snap_zero = true;
  __device__ __forceinline__ TIn operator()(uint32_t feature) const {
    // with predict_disable_shape_check a model feature past the input's columns is 0, as in the CPU buffer
    if (feature >= static_cast<uint32_t>(num_col)) {
      return TIn(0);
    }
    const TIn v = col_stride == 1 ? __ldg(base + feature) : __ldg(base + static_cast<int64_t>(feature) * col_stride);
    return MaybeSnapZero(v, snap_zero);
  }
};

/*! \brief reads features of one row staged in shared memory over at least the model's features (no bounds check) */
template <typename TIn>
struct StagedRow {
  const TIn* base;
  __device__ __forceinline__ TIn operator()(uint32_t feature) const { return base[feature]; }
};

static_assert(sizeof(PackedNode<float>) == 16 && alignof(PackedNode<float>) == 16,
              "PackedNode<float> must be 16 bytes and 16-byte aligned");
static_assert(offsetof(PackedNode<float>, threshold) == 0 && offsetof(PackedNode<float>, feature_flags) == 4 &&
                  offsetof(PackedNode<float>, left) == 8 && offsetof(PackedNode<float>, right) == 12,
              "PackedNode<float> layout mismatch");
static_assert(sizeof(PackedNode<double>) == 24 && alignof(PackedNode<double>) == 8,
              "PackedNode<double> must be 24 bytes and 8-byte aligned");
static_assert(offsetof(PackedNode<double>, threshold) == 0 && offsetof(PackedNode<double>, feature_flags) == 8 &&
                  offsetof(PackedNode<double>, left) == 12 && offsetof(PackedNode<double>, right) == 16,
              "PackedNode<double> layout mismatch");

__device__ __forceinline__ PackedNode<float> LoadPackedNode(const PackedNode<float>* nodes, int idx) {
  const uint4 u = __ldg(reinterpret_cast<const uint4*>(nodes + idx));
  PackedNode<float> n;
  n.threshold = __uint_as_float(u.x);
  n.feature_flags = u.y;
  n.left = static_cast<int32_t>(u.z);
  n.right = static_cast<int32_t>(u.w);
  return n;
}

__device__ __forceinline__ PackedNode<double> LoadPackedNode(const PackedNode<double>* nodes, int idx) {
  const PackedNode<double>* p = nodes + idx;
  PackedNode<double> n;
  n.threshold = __ldg(&p->threshold);
  const uint2 fl = __ldg(reinterpret_cast<const uint2*>(&p->feature_flags));
  n.feature_flags = fl.x;
  n.left = static_cast<int32_t>(fl.y);
  n.right = __ldg(&p->right);
  return n;
}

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
  const int64_t word_begin = __ldg(forest.cat_range + 2 * static_cast<int64_t>(range));
  const int64_t word_count = __ldg(forest.cat_range + 2 * static_cast<int64_t>(range) + 1);
  const uint32_t uiv = static_cast<uint32_t>(iv);
  const int64_t word = static_cast<int64_t>(uiv >> 5);
  if (word < word_count && ((__ldg(forest.cat_words + word_begin + word) >> (uiv & 31u)) & 1u)) {
    return node.left;
  }
  return node.right;
}

// Maps any non-NaN IEEE-754 double bit pattern u (with a = u & 0x7fffffffffffffffULL) to an order-preserving
// int64_t where both +0.0 and -0.0 map to 0. Avoids 1/64-rate FP64 DSETP instructions on consumer GPUs.
__device__ __forceinline__ int64_t DoubleBitsToOrderedInt64(uint64_t u, uint64_t a) {
  const uint64_t sign_mask = 0ULL - (u >> 63);
  return static_cast<int64_t>((a ^ sign_mask) - sign_mask);
}

// Tree::NumericalDecision; x is already zero-snapped, so IsZero(x) is x == 0
template <typename TIn, typename TThr, bool FAST_NAN = false>
__device__ __forceinline__ int NumericalNext(const PackedNode<TThr>& node, TIn x) {
  const uint32_t ff = node.feature_flags;
  if constexpr (sizeof(TIn) == 8 && sizeof(TThr) == 8) {
    constexpr uint64_t kAbsMask = 0x7fffffffffffffffULL;
    constexpr uint64_t kInfBits = 0x7ff0000000000000ULL;
    uint64_t ux = static_cast<uint64_t>(__double_as_longlong(x));
    uint64_t ax = ux & kAbsMask;
    if (FAST_NAN) {
      if (ax > kInfBits) {
        return (ff & kNodeDefaultLeft) ? node.left : node.right;
      }
      const uint64_t ut = static_cast<uint64_t>(__double_as_longlong(node.threshold));
      const uint64_t at = ut & kAbsMask;
      return DoubleBitsToOrderedInt64(ux, ax) <= DoubleBitsToOrderedInt64(ut, at) ? node.left : node.right;
    }
    const int missing = static_cast<int>((ff >> kNodeMissingShift) & 3u);
    if (ax > kInfBits) {
      if (missing == kMissingNaN || missing == kMissingZero) {
        return (ff & kNodeDefaultLeft) ? node.left : node.right;
      }
      ux = 0ULL;
      ax = 0ULL;
    } else if (missing == kMissingZero &&
               ax <= static_cast<uint64_t>(__double_as_longlong(static_cast<double>(1e-35f)))) {
      return (ff & kNodeDefaultLeft) ? node.left : node.right;
    }
    const uint64_t ut = static_cast<uint64_t>(__double_as_longlong(node.threshold));
    const uint64_t at = ut & kAbsMask;
    if (at > kInfBits) {
      return node.right;
    }
    return DoubleBitsToOrderedInt64(ux, ax) <= DoubleBitsToOrderedInt64(ut, at) ? node.left : node.right;
  } else {
    if (FAST_NAN) {
      // MissingType::NaN with non-NaN threshold: IEEE ordered/unordered compare handles NaN in one instruction
      const bool go_left = (ff & kNodeDefaultLeft) ? !(x > node.threshold) : (x <= node.threshold);
      return go_left ? node.left : node.right;
    }
    const int missing = static_cast<int>((ff >> kNodeMissingShift) & 3u);
    if (isnan(x)) {
      if (missing == kMissingNaN || missing == kMissingZero) {
        return (ff & kNodeDefaultLeft) ? node.left : node.right;
      }
      x = TIn(0);
    } else if (missing == kMissingZero && IsZeroVal(x)) {
      return (ff & kNodeDefaultLeft) ? node.left : node.right;
    }
    return x <= node.threshold ? node.left : node.right;
  }
}

// Tree::ObliqueDecision on the row: sum_k w_k * (isnan(x[f_k]) ? impute_k : x[f_k]) <= thr_double
template <typename TIn, typename TThr, typename Row>
__device__ __forceinline__ int ObliqueNext(const PackedNode<TThr>& node, const Row& row,
                                           const DeviceForestView<TThr>& forest) {
  const uint32_t ob_idx = ThresholdBits(node.threshold);
  const int64_t start = __ldg(forest.oblique_begin + ob_idx);
  const int64_t end = __ldg(forest.oblique_begin + ob_idx + 1);
  double acc = 0.0;
  for (int64_t k = start; k < end; ++k) {
    const int32_t feat = __ldg(forest.oblique_feature + k);
    double v = static_cast<double>(row(static_cast<uint32_t>(feat)));
    if (isnan(v)) {
      v = __ldg(forest.oblique_impute + k);
    }
    acc = __dadd_rn(acc, __dmul_rn(__ldg(forest.oblique_weight + k), v));
  }
  const double thr = __ldg(forest.oblique_threshold + ob_idx);
  return (acc <= thr) ? node.left : node.right;
}

template <typename TIn, typename TThr, bool HAS_CAT, bool FAST_NAN = false, typename Row>
__device__ __forceinline__ int Step(const DeviceForestView<TThr>& forest, const Row& row, int node) {
  const PackedNode<TThr> n = LoadPackedNode(forest.nodes, node);
  if (forest.has_oblique && (n.feature_flags & kNodeOblique)) {
    return ObliqueNext<TIn, TThr>(n, row, forest);
  }
  const TIn x = row(n.feature_flags & kNodeFeatureMask);
  if constexpr (HAS_CAT) {
    if (n.feature_flags & kNodeCategorical) {
      return CategoricalNext(n, static_cast<double>(x), forest);
    }
  }
  return NumericalNext<TIn, TThr, FAST_NAN>(n, x);
}

/*! \brief the global leaf the row reaches in a tree */
template <typename TIn, typename TThr, bool HAS_CAT, typename Row>
__device__ __forceinline__ int FindLeaf(const DeviceForestView<TThr>& forest, const Row& row, int tree) {
  int node = __ldg(forest.tree_root + tree);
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

// Runtime-checked linear leaf lookup used on non-compact paths to avoid duplicating every
// non-compact kernel across HAS_LINEAR={false,true}. forest.has_linear is uniform per launch.
template <typename TIn, typename TThr, typename Row>
__device__ __forceinline__ double LeafValueRuntime(const DeviceForestView<TThr>& forest, const Row& row, int tree,
                                                   int leaf) {
  if (forest.has_linear && forest.tree_is_linear[tree]) {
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
  } else if (missing == kMissingZero && IsZeroVal(x)) {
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
  if constexpr (HAS_CAT) {
    if (meta & kSlotCategorical) {
      left = CategoryGoesLeft(SlotRange(s), static_cast<double>(x), forest);
    } else {
      left = GoesLeft<TIn, TThr>(x, SlotThreshold(s), meta, forest.fast_nan_missing);
    }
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
