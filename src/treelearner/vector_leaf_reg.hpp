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

#include <cstdint>

namespace Falcata {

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

  /*! \brief Whether a split's two outputs differ by more than rounding (smoothing a capped output can move it by that) */
  FLC_HOSTDEV static bool OutputsDiffer(const double left, const double right) {
    const double difference = left > right ? left - right : right - left;
    const double left_size = left < 0.0 ? -left : left;
    const double right_size = right < 0.0 ? -right : right;
    return difference > 1e-12 * (left_size > right_size ? left_size : right_size);
  }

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

/*! \brief Whether an option can leave the first tree unsplit although the features carry signal (a cap that saturates
 *  both children of every split, a pruned tree, ...). Boosting then starts from the average, as with scalar trees. */
inline bool VectorLeafStumpStartsFromAverage(const Config* config) {
  return config->lambda_l1 > 0.0 || VectorSearchMaxDeltaStep(config) > 0.0 || config->path_smooth > 0.0 ||
         config->extra_trees || config->feature_fraction_bynode < 1.0 || config->post_prune_gamma > 0.0;
}

/*! \brief path_smooth in the full-output leaf refit: every node's output is pulled toward its parent's, from the root
 *  (unsmoothed) down. One target's walk, for the CPU loop over the targets and for one device thread per target.
 *  Nodes are visited in `order`, parents before children; children are encoded as in Tree (leaf l is ~l). */
struct VectorLeafSmoothRefit {
  int num_leaves;
  int num_targets;
  const int* order;                // [num_leaves - 1]
  const int* left_child;           // [num_leaves - 1]
  const int* right_child;          // [num_leaves - 1]
  const data_size_t* node_count;   // [num_leaves - 1]
  const data_size_t* leaf_count;   // [num_leaves]
  const double* leaf_sums;         // [leaf][target][gradient, hessian]
  // [leaf][target] labelled rows, when labels are missing; nullptr: every row of a leaf counts for every target
  const data_size_t* label_count;
  double* node_grad;               // scratch [node][target]
  double* node_hess;               // scratch [node][target]
  double* node_output;             // scratch [node][target]
  double* node_labels;             // scratch [node][target], used with label_count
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
  FLC_HOSTDEV void SetChildOutput(const int child, const int t, const double parent_output) const {
    const data_size_t count = Count(child, t);
    const double output = SplitGainMath::ApplyPathSmoothing<double>(
      Newton(Grad(child, t), Hess(child, t), count), path_smooth, count, parent_output);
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
    for (int i = 0; i < num_nodes; ++i) {
      const int n = order[i];
      const double output = node_output[At(n, t)];
      SetChildOutput(left_child[n], t, output);
      SetChildOutput(right_child[n], t, output);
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

}  // namespace vector_leaf_key

}  // namespace Falcata

#endif  // FALCATA_SRC_TREELEARNER_VECTOR_LEAF_REG_HPP_
