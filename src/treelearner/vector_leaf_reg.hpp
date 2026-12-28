/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * Regularized vector-leaf split math shared by the CPU and CUDA vector-leaf learners: the per-target leaf gain and
 * output under lambda_l1, max_delta_step and path_smooth, and the stateless extra_trees draw. One definition for both
 * devices, so they cannot disagree. The unregularized searches keep their own closed-form g^2 / (h + lambda_l2) code.
 */
#ifndef FALCATA_SRC_TREELEARNER_VECTOR_LEAF_REG_HPP_
#define FALCATA_SRC_TREELEARNER_VECTOR_LEAF_REG_HPP_

#include <Falcata/config.h>
#include <Falcata/meta.h>
#include <Falcata/tree_split_math.h>

#include <cmath>
#include <cstdint>
#include <string>

namespace Falcata {

/*! \brief Whether a split's two outputs differ by more than rounding (smoothing a capped output can move it by that) */
FLC_HOSTDEV inline bool OutputsDiffer(const double left, const double right) {
  const double difference = left > right ? left - right : right - left;
  const double left_size = left < 0.0 ? -left : left;
  const double right_size = right < 0.0 ? -right : right;
  return difference > 1e-12 * (left_size > right_size ? left_size : right_size);
}

/*! \brief monotone_constraints on a vector leaf ("basic" method): one target's output bounds in a node, and the rules
 *  that keep every target monotone. The children's outputs are clipped to the node's bounds. A target whose children
 *  would still break the order of a split keeps the node's own output on both sides, so the split neither helps nor
 *  hurts it, and the other targets can still use the split. The gain compares the clipped outputs with the node's
 *  unbounded optimum, as the scalar learners do, so a target at a bound can lose by it; such a loss does not count
 *  against the split either. A split that no target gains from is no split, so with one target these are the scalar
 *  rules, which reject the split in both cases. */
struct VectorLeafBounds {
  double min;
  double max;

  FLC_HOSTDEV static VectorLeafBounds Unbounded() { return VectorLeafBounds{-kUnbounded, kUnbounded}; }

  FLC_HOSTDEV double Clip(const double output) const { return output < min ? min : (output > max ? max : output); }

  /*! \brief one target's child outputs under the constraints; false if the target keeps the node's output
   *  \param type monotone_constraints of the split's feature (0 for a categorical split). Equal outputs count as the
   *  wrong order: with lambda_l1 or path_smooth they are worse than the node's, and rounding must not decide */
  FLC_HOSTDEV bool Constrain(const int type, const double node_output, double* left, double* right) const {
    *left = Clip(*left);
    *right = Clip(*right);
    if ((type > 0 && *left > *right) || (type < 0 && *left < *right) || (type != 0 && !OutputsDiffer(*left, *right))) {
      *left = *right = Clip(node_output);
      return false;
    }
    return true;
  }

  /*! \brief the children's bounds from their constrained outputs (as BasicLeafConstraints::Update) */
  FLC_HOSTDEV void Split(const int type, const double left_output, const double right_output,
                         VectorLeafBounds* left, VectorLeafBounds* right) const {
    const VectorLeafBounds node = *this;  // left or right may be this object
    *left = node;
    *right = node;
    if (type == 0) {
      return;
    }
    const double mid = (left_output + right_output) / 2.0;
    VectorLeafBounds* lower = type > 0 ? left : right;
    VectorLeafBounds* upper = type > 0 ? right : left;
    lower->max = mid < node.max ? mid : node.max;
    upper->min = mid > node.min ? mid : node.min;
  }

  static constexpr double kUnbounded = 1.7976931348623157e308;  // std::numeric_limits<double>::max()
};

/*! \brief monotone_penalty: the factor on the gain of a split on a constrained feature, for a node at this depth, on the
 *  CPU and CUDA. As LeafConstraintsBase::ComputeMonotoneSplitGainPenalty, but exactly 1 without a penalty, so that
 *  constrained features do not win exact ties. */
inline double VectorMonotoneGainFactor(const int depth, const double penalization) {
  if (penalization <= 0.0) {
    return 1.0;
  }
  if (penalization >= depth + 1.0) {
    return kEpsilon;
  }
  if (penalization <= 1.0) {
    return 1.0 - penalization / std::pow(2.0, depth) + kEpsilon;
  }
  return 1.0 - std::pow(2.0, penalization - 1.0 - depth) + kEpsilon;
}

/*! \brief The leaf regularization of a vector-leaf tree. Every term applies to each target on its own, with the
 *  target's gradient sum, the shared hessian sum and the target's own parent output; a split's gain is the sum over
 *  the targets. lambda_l2 is an argument of the methods because sorted categorical splits add cat_l2 to it. */
struct VectorLeafReg {
  double lambda_l1;
  double max_delta_step;
  double path_smooth;

  /*! \brief The same regularization for a search plane whose gradients carry the factor `scale` (target_weights: the
   *  square root of the target's weight). With g' = scale * g the plane's gain is then exactly scale^2 times the
   *  target's own gain, and its outputs are scale times the target's. path_smooth needs no change: smoothing is linear
   *  in the outputs. */
  FLC_HOSTDEV VectorLeafReg ForPlane(const double scale) const {
    return VectorLeafReg{lambda_l1 * scale, max_delta_step * scale, path_smooth};
  }

  /*! \brief With missing labels a target has a Hessian sum of its own. At or below this floor, relative to the node's
   *  shared Hessian, the target has no label there and the sum is only rounding: it neither gains nor moves. */
  FLC_HOSTDEV static double UnlabelledHessian(const double node_hessian) { return 1e-9 * node_hessian; }
  FLC_HOSTDEV double GainOrUnlabelled(const double grad, const double hess, const double floor, const double l2,
                                      const data_size_t count, const double parent_output) const {
    return hess <= floor ? 0.0 : Gain(grad, hess, l2, count, parent_output);
  }
  FLC_HOSTDEV double OutputOrUnlabelled(const double grad, const double hess, const double floor, const double l2,
                                        const data_size_t count, const double parent_output) const {
    return hess <= floor ? (smoothing() ? parent_output : 0.0) : Output(grad, hess, l2, count, parent_output);
  }

  FLC_HOSTDEV bool smoothing() const { return path_smooth > static_cast<double>(kEpsilon); }

  FLC_HOSTDEV double Output(const double grad, const double hess, const double l2, const data_size_t count,
                            const double parent_output) const {
    return smoothing() ?
      SplitGainMath::CalculateLeafOutput<true, true, true, double>(
        grad, hess, lambda_l1, l2, max_delta_step, path_smooth, count, parent_output) :
      SplitGainMath::CalculateLeafOutput<true, true, false, double>(
        grad, hess, lambda_l1, l2, max_delta_step, 0.0, count, 0.0);
  }

  /*! \brief the branch follows the scalar learners': the closed form unless a cap or smoothing can move the output */
  FLC_HOSTDEV double Gain(const double grad, const double hess, const double l2, const data_size_t count,
                          const double parent_output) const {
    if (smoothing()) {
      return SplitGainMath::LeafGain<true, true, true, double>(
        grad, hess, lambda_l1, l2, max_delta_step, path_smooth, count, parent_output);
    }
    if (max_delta_step > 0.0) {
      return SplitGainMath::LeafGain<true, true, false, double>(
        grad, hess, lambda_l1, l2, max_delta_step, 0.0, count, 0.0);
    }
    return SplitGainMath::LeafGain<true, false, false, double>(
      grad, hess, lambda_l1, l2, 0.0, 0.0, count, 0.0);
  }

  /*! \brief one target's gain from a split under monotone constraints. A target that keeps the node's output adds
   *  node_gain, its share of what the split must beat, and so does a target that a bound makes lose or gives one output
   *  on both sides (with lambda_l1 the formula can call that a gain); *any_free is set for every other target. A target
   *  of which one child has no label (its Hessian is at most unlabelled_hess, see UnlabelledHessian; negative if no
   *  label can be missing) has no order to keep: the refit gives that child an output that fits the other one. */
  FLC_HOSTDEV double ConstrainedGain(const double left_grad, const double left_hess, const data_size_t left_count,
                                     const double right_grad, const double right_hess, const data_size_t right_count,
                                     const double l2, const double node_output, const double node_gain,
                                     const double unlabelled_hess, const VectorLeafBounds& bounds, const int type,
                                     bool* any_free) const {
    if (left_hess <= unlabelled_hess || right_hess <= unlabelled_hess) {
      const bool on_left = left_hess > unlabelled_hess;
      const double grad = on_left ? left_grad : right_grad;
      const double hess = on_left ? left_hess : right_hess;
      if (hess <= unlabelled_hess) {
        return node_gain;
      }
      const double free = Output(grad, hess, l2, on_left ? left_count : right_count, node_output);
      const double output = bounds.Clip(free);
      const double gain = SplitGainMath::LeafGainGivenOutput<true, double>(grad, hess, lambda_l1, l2, output);
      if (gain < node_gain && output != free) {
        return node_gain;
      }
      *any_free |= type == 0;  // else both children end up with this output
      return gain;
    }
    const double free_left = Output(left_grad, left_hess, l2, left_count, node_output);
    const double free_right = Output(right_grad, right_hess, l2, right_count, node_output);
    double left = free_left;
    double right = free_right;
    if (!bounds.Constrain(type, node_output, &left, &right)) {
      return node_gain;
    }
    const double gain = SplitGainMath::LeafGainGivenOutput<true, double>(left_grad, left_hess, lambda_l1, l2, left) +
                        SplitGainMath::LeafGainGivenOutput<true, double>(right_grad, right_hess, lambda_l1, l2, right);
    if ((left != free_left || right != free_right) && (gain < node_gain || !OutputsDiffer(left, right))) {
      return node_gain;
    }
    *any_free = true;
    return gain;
  }

  /*! \brief Output and Gain for a node of an oblivious level, which can be empty or carry no hessian */
  FLC_HOSTDEV double NodeOutput(const double grad, const double hess, const double l2, const data_size_t count,
                                const double parent_output) const {
    if (count <= 0) {
      return parent_output;
    }
    if (!(hess + l2 > static_cast<double>(kEpsilon))) {
      return smoothing() ? SplitGainMath::ApplyPathSmoothing<double>(0.0, path_smooth, count, parent_output) : 0.0;
    }
    return Output(grad, hess, l2, count, parent_output);
  }
  FLC_HOSTDEV double NodeGain(const double grad, const double hess, const double l2, const data_size_t count,
                              const double parent_output) const {
    return count > 0 && hess + l2 > static_cast<double>(kEpsilon) ? Gain(grad, hess, l2, count, parent_output) : 0.0;
  }

  /*! \brief the parent's gain a categorical split must beat: with smoothing the gain at the parent's actual output,
   *  otherwise its own optimum (as FeatureHistogram::FindBestThresholdCategoricalInner) */
  FLC_HOSTDEV double CategoricalParentGain(const double grad, const double hess, const double l2,
                                           const data_size_t count, const double parent_output) const {
    return smoothing() ?
      SplitGainMath::LeafGainGivenOutput<true, double>(grad, hess, lambda_l1, l2, parent_output) :
      Gain(grad, hess, l2, count, 0.0);
  }
};

/*! \brief max_delta_step as the vector-leaf split search applies it: only a value the user set. The automatic cap of
 *  classification objectives (max_delta_step=-1, the default) bounds the refitted leaves alone, so that default
 *  training keeps the closed-form search. */
inline double VectorSearchMaxDeltaStep(const Config* config) {
  return config->UserMaxDeltaStep();
}

/*! \brief path_smooth and monotone_constraints in the full-output leaf refit. Smoothing pulls every node's output
 *  toward its parent's, from the root (unsmoothed) down; the constraints bound it as during the search. One target's walk, for the CPU loop over the targets and for one device thread per target.
 *  Nodes are visited in `order`, parents before children; children are encoded as in Tree (leaf l is ~l). */
struct VectorLeafSmoothRefit {
  int num_leaves;
  int num_targets;
  const int* order;                // [num_leaves - 1]
  const int* left_child;           // [num_leaves - 1]
  const int* right_child;          // [num_leaves - 1]
  const data_size_t* node_count;   // [num_leaves - 1]
  const data_size_t* leaf_count;   // [num_leaves]
  const int* node_monotone;        // [num_leaves - 1] direction of the split's feature; nullptr: no constraints
  const double* leaf_sums;         // [leaf][target][gradient, hessian]
  // [leaf][target] labelled rows, when labels are missing; nullptr: every row of a leaf counts for every target
  const data_size_t* label_count;
  double* node_grad;               // scratch [node][target]
  double* node_hess;               // scratch [node][target]
  double* node_output;             // scratch [node][target]
  double* node_labels;             // scratch [node][target], used with label_count
  VectorLeafBounds* node_bounds;   // scratch [node][target], with constraints only
  double* leaf_output;             // [leaf][target]
  double lambda_l1;
  double lambda_l2;
  double max_delta_step;
  double path_smooth;
  double min_denominator;

  FLC_HOSTDEV size_t At(const int index, const int target) const {
    return static_cast<size_t>(index) * static_cast<size_t>(num_targets) + static_cast<size_t>(target);
  }
  FLC_HOSTDEV double Newton(const double grad, const double hess, const data_size_t count) const {
    if (count <= 0 || !(hess > 0.0)) {
      return 0.0;
    }
    const double denominator = hess + lambda_l2;
    return SplitGainMath::CalculateLeafOutput<true, true, false, double>(
      grad, denominator > min_denominator ? denominator : min_denominator, lambda_l1, 0.0, max_delta_step, 0.0,
      count, 0.0);
  }
  FLC_HOSTDEV double Grad(const int child, const int t) const {
    return child >= 0 ? node_grad[At(child, t)] : leaf_sums[2 * At(~child, t)];
  }
  FLC_HOSTDEV double Hess(const int child, const int t) const {
    return child >= 0 ? node_hess[At(child, t)] : leaf_sums[2 * At(~child, t) + 1];
  }
  /*! \brief the rows that smooth target t in this child: without a label there the target takes its parent's output */
  FLC_HOSTDEV data_size_t Count(const int child, const int t) const {
    if (label_count == nullptr) {
      return child >= 0 ? node_count[child] : leaf_count[~child];
    }
    return child >= 0 ? static_cast<data_size_t>(node_labels[At(child, t)]) : label_count[At(~child, t)];
  }
  FLC_HOSTDEV double ChildOutput(const int child, const int t, const double parent_output) const {
    if ((child >= 0 ? node_count[child] : leaf_count[~child]) <= 0) {
      return parent_output;  // an oblivious level can leave a child without rows
    }
    const data_size_t count = Count(child, t);
    const double output = Newton(Grad(child, t), Hess(child, t), count);
    return path_smooth > static_cast<double>(kEpsilon) ?
      SplitGainMath::ApplyPathSmoothing<double>(output, path_smooth, count, parent_output) : output;
  }
  FLC_HOSTDEV void SetChildOutput(const int child, const int t, const double output) const {
    if (child >= 0) {
      node_output[At(child, t)] = output;
    } else {
      leaf_output[At(~child, t)] = output;
    }
  }
  FLC_HOSTDEV void RunTarget(const int t) const {
    const int num_nodes = num_leaves - 1;
    if (num_nodes <= 0) {
      leaf_output[At(0, t)] = Newton(leaf_sums[2 * At(0, t)], leaf_sums[2 * At(0, t) + 1], Count(~0, t));
      return;
    }
    for (int i = num_nodes - 1; i >= 0; --i) {
      const int n = order[i];
      node_grad[At(n, t)] = Grad(left_child[n], t) + Grad(right_child[n], t);
      node_hess[At(n, t)] = Hess(left_child[n], t) + Hess(right_child[n], t);
      if (label_count != nullptr) {
        node_labels[At(n, t)] = static_cast<double>(Count(left_child[n], t)) + Count(right_child[n], t);
      }
    }
    node_output[At(0, t)] = Newton(node_grad[At(0, t)], node_hess[At(0, t)], Count(0, t));
    if (node_monotone != nullptr) {
      node_bounds[At(0, t)] = VectorLeafBounds::Unbounded();
    }
    for (int i = 0; i < num_nodes; ++i) {
      const int n = order[i];
      const double output = node_output[At(n, t)];
      double left = ChildOutput(left_child[n], t, output);
      double right = ChildOutput(right_child[n], t, output);
      if (node_monotone != nullptr) {
        const VectorLeafBounds& bounds = node_bounds[At(n, t)];
        // a child without labels neither blocks nor tightens the other; FitUnlabelledChildren gives it its output
        const int type = OneChildUnlabelled(n, t) ? 0 : node_monotone[n];
        VectorLeafBounds left_bounds, right_bounds;
        bounds.Constrain(type, output, &left, &right);
        bounds.Split(type, left, right, &left_bounds, &right_bounds);
        if (left_child[n] >= 0) {
          node_bounds[At(left_child[n], t)] = left_bounds;
        }
        if (right_child[n] >= 0) {
          node_bounds[At(right_child[n], t)] = right_bounds;
        }
      }
      SetChildOutput(left_child[n], t, left);
      SetChildOutput(right_child[n], t, right);
    }
    if (node_monotone != nullptr && label_count != nullptr) {
      FitUnlabelledChildren(t);
    }
  }
  FLC_HOSTDEV bool OneChildUnlabelled(const int n, const int t) const {
    return label_count != nullptr && (Count(left_child[n], t) > 0) != (Count(right_child[n], t) > 0);
  }
  /*! \brief Below a constrained split of which one child has no label of target t, all of that child's leaves take the
   *  nearest output that keeps the order: the largest (or smallest) one of the other child's leaves. It lies within the
   *  node's bounds, so the splits above hold too. */
  FLC_HOSTDEV void FitUnlabelledChildren(const int t) const {
    // the sums are no longer needed: node_grad and node_hess take the range of the outputs below each node
    for (int i = num_leaves - 2; i >= 0; --i) {
      const int n = order[i];
      double low = 0.0;
      double high = 0.0;
      bool first = true;
      const bool skip_unlabelled = node_monotone[n] != 0 && OneChildUnlabelled(n, t);
      for (int side = 0; side < 2; ++side) {
        const int child = side == 0 ? left_child[n] : right_child[n];
        if (skip_unlabelled && Count(child, t) <= 0) {
          continue;
        }
        const double child_low = child >= 0 ? node_grad[At(child, t)] : leaf_output[At(~child, t)];
        const double child_high = child >= 0 ? node_hess[At(child, t)] : leaf_output[At(~child, t)];
        low = first || child_low < low ? child_low : low;
        high = first || child_high > high ? child_high : high;
        first = false;
      }
      node_grad[At(n, t)] = low;
      node_hess[At(n, t)] = high;
    }
    // node_labels < 0 marks a node whose leaves all take node_output
    for (int i = 0; i < num_leaves - 1; ++i) {
      const int n = order[i];
      const bool fitted = node_labels[At(n, t)] < 0.0;
      if (!fitted && (node_monotone[n] == 0 || !OneChildUnlabelled(n, t))) {
        continue;
      }
      const bool left_unlabelled = !fitted && Count(left_child[n], t) <= 0;
      const int labelled = left_unlabelled ? right_child[n] : left_child[n];
      double value = node_output[At(n, t)];
      if (!fitted) {
        // increasing: the right child is not below the left one
        const bool take_high = (node_monotone[n] > 0) != left_unlabelled;
        const double* range = take_high ? node_hess : node_grad;
        value = labelled >= 0 ? range[At(labelled, t)] : leaf_output[At(~labelled, t)];
      }
      for (int side = 0; side < 2; ++side) {
        const int child = side == 0 ? left_child[n] : right_child[n];
        if (!fitted && child == labelled) {
          continue;
        }
        SetChildOutput(child, t, value);
        if (child >= 0) {
          node_labels[At(child, t)] = -1.0;
        }
      }
    }
  }
};

namespace vector_leaf_key {

/*! \brief splitmix64's finalizer (ColSampler::MixKey, callable on the device) */
FLC_HOSTDEV inline uint64_t Mix(uint64_t z) {
  z += 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

/*! \brief the key of a tree's root, from the number of trees this learner grew before it */
FLC_HOSTDEV inline uint64_t Root(const uint64_t tree_count) { return Mix(tree_count ^ 0x3C6EF372FE94F82BULL); }
/*! \brief a child's key is its parent's mixed with its side: a function of the node's path from the root */
FLC_HOSTDEV inline uint64_t Left(const uint64_t parent) { return Mix(parent ^ 0x6A09E667F3BCC908ULL); }
FLC_HOSTDEV inline uint64_t Right(const uint64_t parent) { return Mix(parent ^ 0xBB67AE8584CAA73BULL); }

/*! \brief extra_seed's share of the extra_trees draw */
FLC_HOSTDEV inline uint64_t ExtraSeed(const int extra_seed) {
  return Mix(static_cast<uint64_t>(static_cast<uint32_t>(extra_seed)) ^ 0xA54FF53A5F1D36F1ULL);
}

/*! \brief extra_trees: the one candidate in [0, n) that every target of the node searches for the feature (0 if
 *  n <= 0). A function of the seed, the node and the feature only, so the growth order, the level batching and the
 *  device cannot change it. */
FLC_HOSTDEV inline int Draw(const uint64_t extra_seed_key, const uint64_t node_key, const int real_feature,
                            const int n) {
  if (n <= 0) {
    return 0;
  }
  const uint64_t z = Mix(Mix(node_key ^ extra_seed_key) ^ static_cast<uint64_t>(static_cast<uint32_t>(real_feature)));
  return static_cast<int>(((z >> 32) * static_cast<uint64_t>(static_cast<uint32_t>(n))) >> 32);
}

/*! \brief cat_random_search: one trial's subset of the node's candidate categories, without a buffer. Its size is uniform
 *  in [1, max_size]; the i-th call of Take tells whether candidate i belongs to it, until the subset is Done, and
 *  every subset of that size is equally likely (selection sampling). */
class CategorySubset {
 public:
  FLC_HOSTDEV CategorySubset(const uint64_t extra_seed_key, const uint64_t node_key, const int real_feature,
                             const int trial, const int num_candidates, const int max_size)
      : state_(Mix(Mix(Mix(node_key ^ extra_seed_key) ^ static_cast<uint64_t>(static_cast<uint32_t>(real_feature))) ^
                   (static_cast<uint64_t>(static_cast<uint32_t>(trial)) + 0x510E527FADE682D1ULL))),
        num_left_(num_candidates), num_needed_(1) {
    num_needed_ += Next(max_size);
  }
  FLC_HOSTDEV bool Take() {
    const bool take = Next(num_left_) < num_needed_;
    --num_left_;
    num_needed_ -= take ? 1 : 0;
    return take;
  }
  /*! \brief the subset is complete */
  FLC_HOSTDEV bool Done() const { return num_needed_ == 0; }

 private:
  /*! \brief uniform in [0, n), n > 0 */
  FLC_HOSTDEV int Next(const int n) {
    state_ += 0x9E3779B97F4A7C15ULL;
    return static_cast<int>(((Mix(state_) >> 32) * static_cast<uint64_t>(static_cast<uint32_t>(n))) >> 32);
  }
  uint64_t state_;
  int num_left_;
  int num_needed_;
};

/*! \brief random_local_imputation: the uniform in [0, 1) of a node's feature, the draw of the scalar learners */
FLC_HOSTDEV inline double ImputationUniform(const int seed, const uint64_t tree_id, const int num_data,
                                            const int first_observed_bin, const int last_observed_bin,
                                            const int real_feature) {
  const uint64_t node_sig = (static_cast<uint64_t>(static_cast<uint32_t>(num_data)) << 20) ^
    (static_cast<uint64_t>(static_cast<uint32_t>(first_observed_bin + 1)) << 10) ^
    static_cast<uint64_t>(static_cast<uint32_t>(last_observed_bin + 1));
  const uint64_t x = Mix((static_cast<uint64_t>(static_cast<uint32_t>(seed)) << 32) ^
    (tree_id * 0x9E3779B97F4A7C15ULL) ^ (node_sig * 0x517CC1B727220A95ULL) ^
    static_cast<uint64_t>(static_cast<uint32_t>(real_feature)));
  return static_cast<double>(x >> 11) * (1.0 / static_cast<double>(1ULL << 53));
}

}  // namespace vector_leaf_key

/*! \brief missing_value_policy, as an integer for the kernels */
enum VectorMissingPolicy : int {
  kMissingDefaultDirection = 0,
  kMissingLocalImputation = 1,
  kMissingRandomLocalImputation = 2,
};

inline int VectorMissingPolicyOf(const std::string& policy) {
  return policy == std::string("local_imputation") ? kMissingLocalImputation :
    (policy == std::string("random_local_imputation") ? kMissingRandomLocalImputation : kMissingDefaultDirection);
}

/*! \brief Whether an option needs the general split search instead of the closed-form one. A new search option has to
 *  be listed here to have any effect on the CPU. */
inline bool VectorLeafUsesRegSearch(const Config* config) {
  return config->lambda_l1 > 0.0 || VectorSearchMaxDeltaStep(config) > 0.0 ||
         config->path_smooth > static_cast<double>(kEpsilon) || config->extra_trees || config->HasMonotoneConstraint() ||
         config->cat_random_search > 0 || VectorMissingPolicyOf(config->missing_value_policy) != kMissingDefaultDirection;
}

/*! \brief Whether an option can leave the first tree unsplit although the features carry signal (a cap that saturates
 *  both children of every split, a pruned tree, ...). Boosting then starts from the average, as with scalar trees. */
inline bool VectorLeafStumpStartsFromAverage(const Config* config) {
  return VectorLeafUsesRegSearch(config) || config->feature_fraction_bynode < 1.0 || config->post_prune_gamma > 0.0 ||
         !config->interaction_constraints_vector.empty();
}

/*! \brief local imputation: the bin that stands for a node's missing values, from its hessian per bin, which all targets
 *  share. Missing values go left at every threshold that is not below it. False if no value is observed. */
template <typename HESS>
FLC_HOSTDEV inline bool ImputedBin(const HESS& bin_hess, const int num_bin, const int missing_bin, const int policy,
                                   const int seed, const uint64_t tree_id, const int num_data, const int real_feature,
                                   const bool quantized, double* imputed_bin, double* observed_hess) {
  double sum = 0.0;
  double weighted = 0.0;
  for (int b = 0; b < num_bin; ++b) {
    if (b == missing_bin) {
      continue;
    }
    const double hess = bin_hess(b);
    sum += hess;
    weighted += static_cast<double>(b) * hess;
  }
  *observed_hess = sum;
  if (!(sum > kEpsilon)) {
    return false;
  }
  if (policy == kMissingLocalImputation) {
    // The tolerance keeps a mean that is a whole bin on that bin, whatever the rounding of the sums. The CPU adds
    // quantized hessians as float32 values, CUDA as integers, so there it covers the rounding of a float32.
    const double mean = weighted / sum;
    *imputed_bin = mean - (quantized ? 1e-9 + 2e-7 * mean : 1e-9);
    return true;
  }
  // The draw depends on the first and the last bin with rows. In a bin without rows, histogram subtraction can leave a
  // rounding error, which with very unequal row weights exceeds kEpsilon but stays far below this share of the node.
  const double empty = sum * 1e-10 > kEpsilon ? sum * 1e-10 : kEpsilon;
  int first = 0;
  while (first < num_bin && (first == missing_bin || !(bin_hess(first) > empty))) {
    ++first;
  }
  int last = num_bin - 1;
  while (last > first && (last == missing_bin || !(bin_hess(last) > empty))) {
    --last;
  }
  const double target =
    vector_leaf_key::ImputationUniform(seed, tree_id, num_data, first, last, real_feature) * sum;
  double cdf = 0.0;
  int chosen = missing_bin == 0 ? 1 : 0;
  for (int b = 0; b < num_bin; ++b) {
    if (b == missing_bin) {
      continue;
    }
    cdf += bin_hess(b);
    chosen = b;
    if (cdf >= target) {
      break;
    }
  }
  *imputed_bin = static_cast<double>(chosen);
  return true;
}

/*! \brief State bits of a threshold of an oblivious level: some node splits validly there, some node would get a child
 *  below the minimums (which rules the threshold out), and some node's outputs change */
constexpr int kObliviousValid = 1;
constexpr int kObliviousInvalid = 2;
constexpr int kObliviousMoves = 4;

/*! \brief The thresholds a numerical feature offers to an oblivious level, as in the scalar oblivious learners: a
 *  prefix of the bins goes left, with the missing values left (first direction) or right */
struct ObliviousNumericalScan {
  int num_bin;
  int default_bin;
  bool zero_missing;
  bool nan_missing;
  int num_directions;

  FLC_HOSTDEV ObliviousNumericalScan(const int num_bin, const bool zero_missing, const bool nan_missing,
                                     const uint32_t default_bin)
      : num_bin(num_bin), default_bin(static_cast<int>(default_bin)), zero_missing(zero_missing),
        nan_missing(nan_missing), num_directions(zero_missing || nan_missing ? 2 : 1) {}

  FLC_HOSTDEV static bool DefaultLeft(const int direction) { return direction == 0; }
  FLC_HOSTDEV int LastThreshold(const bool default_left) const {
    return nan_missing && default_left ? num_bin - 3 : num_bin - 2;
  }
  /*! \brief the bin of the missing values if they go left before any threshold, else -1 */
  FLC_HOSTDEV int MissingBin(const bool default_left) const {
    if (!default_left) {
      return -1;
    }
    return nan_missing ? num_bin - 1 : (zero_missing && default_bin < num_bin ? default_bin : -1);
  }
  FLC_HOSTDEV bool IsZeroBin(const int bin) const { return zero_missing && bin == default_bin; }
  /*! \brief the zero bin adds nothing to a prefix, except where it is the whole prefix */
  FLC_HOSTDEV bool IsThreshold(const int bin, const bool default_left) const {
    return !IsZeroBin(bin) || (default_left && default_bin == 0);
  }
};

/*! \brief extra_trees for an oblivious level: the scalar oblivious learners' draw in [0, num_bin - 2] */
FLC_HOSTDEV inline int ObliviousExtraThreshold(const int extra_seed, const uint64_t tree_index, const int depth,
                                               const int real_feature, const int num_bin) {
  const uint64_t key = (static_cast<uint64_t>(extra_seed) << 32) ^ (tree_index * 0x9e3779b97f4a7c15ULL) ^
                       (static_cast<uint64_t>(depth) << 20) ^ static_cast<uint64_t>(real_feature);
  return static_cast<int>(vector_leaf_key::Mix(key) % static_cast<uint64_t>(num_bin - 1));
}

/*! \brief Rows of a bin, from its hessian share of the node (the histograms carry no counts) */
FLC_HOSTDEV inline double ObliviousCountFactor(const data_size_t count, const double sum_hess) {
  return sum_hess > static_cast<double>(kEpsilon) ? static_cast<double>(count) / sum_hess : 0.0;
}
FLC_HOSTDEV inline data_size_t ObliviousBinCount(const double hess, const double count_factor) {
  const double rows = hess * count_factor + 0.5;
  return rows > 0.0 ? static_cast<data_size_t>(rows) : 0;
}

/*! \brief The regularization of each searched plane; target_weights scale the planes (VectorLeafReg::ForPlane) */
struct ObliviousPlaneRegs {
  VectorLeafReg reg;
  double scale[16];

  ObliviousPlaneRegs() = default;
  /*! \param plane_scales one factor per plane, or nullptr: every plane as it is */
  ObliviousPlaneRegs(const VectorLeafReg& reg, const double* plane_scales, const int num_planes) : reg(reg) {
    for (int k = 0; k < 16; ++k) {
      scale[k] = plane_scales != nullptr && k < num_planes ? plane_scales[k] : 1.0;
    }
  }
  FLC_HOSTDEV VectorLeafReg Plane(const int k) const { return reg.ForPlane(scale[k]); }
  /*! \brief the same without smoothing: nothing smooths the root */
  ObliviousPlaneRegs Unsmoothed() const {
    ObliviousPlaneRegs out = *this;
    out.reg.path_smooth = 0.0;
    return out;
  }
};

/*! \brief One node's gain change if a level splits it, summed over the targets. *moves: whether some target's child
 *  outputs differ; with a cap, all of them can sit at the cap and only rounding makes the gain positive. */
FLC_HOSTDEV inline double ObliviousNodeGain(const ObliviousPlaneRegs& regs, const int num_planes, const double* left_grad,
                                            const double* node_grad, const double* node_output,
                                            const double left_hess, const double right_hess, const double l2,
                                            const data_size_t left_count, const data_size_t right_count,
                                            const double node_gain, bool* moves) {
  double gain = -node_gain;
  *moves = !(regs.reg.max_delta_step > 0.0);
  for (int k = 0; k < num_planes; ++k) {
    const VectorLeafReg reg = regs.Plane(k);
    const double right_grad = node_grad[k] - left_grad[k];
    gain += reg.NodeGain(left_grad[k], left_hess, l2, left_count, node_output[k]) +
            reg.NodeGain(right_grad, right_hess, l2, right_count, node_output[k]);
    if (!*moves) {
      *moves = OutputsDiffer(reg.NodeOutput(left_grad[k], left_hess, l2, left_count, node_output[k]),
                             reg.NodeOutput(right_grad, right_hess, l2, right_count, node_output[k]));
    }
  }
  return gain;
}

}  // namespace Falcata

#endif  // FALCATA_SRC_TREELEARNER_VECTOR_LEAF_REG_HPP_
