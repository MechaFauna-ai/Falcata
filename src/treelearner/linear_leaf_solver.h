/*!
 * Copyright (c) 2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 *
 * Device-agnostic core of the linear-tree leaf fit. The per-leaf normal
 * equations (XtHX, Xtg) are accumulated per backend -- an OMP loop on CPU, a
 * CUDA kernel on GPU -- but the ridge-regularized solve, coefficient pruning,
 * and storage onto the Tree are identical, so they live here once and are
 * shared by LinearTreeLearner (CPU) and the CUDA tree learner.
 */
#ifndef FALCATA_TREELEARNER_LINEAR_LEAF_SOLVER_H_
#define FALCATA_TREELEARNER_LINEAR_LEAF_SOLVER_H_

#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/meta.h>
#include <Falcata/tree.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace Falcata {

namespace LinearLeafSolver {

// Solve coeffs = -(XtHX + lambda*I_features)^-1 * Xtg via full-pivoting LU
// (PAQ = LU) with column-major pivot tie-breaking and Higham's rank threshold
// max_pivot * eps * n. Rank counting stops at the first diagonal <= threshold
// so back-substitution never divides by a sub-threshold pivot.
//   n:          matrix dimension (num_feat + 1 >= 1)
//   xthx:       upper-triangle (row-major) of the n x n symmetric gram,
//               length n * (n + 1) / 2
//   xtg:        length n right-hand side (last entry is the constant term)
//   lambda:     ridge penalty added to diagonal entries 0 .. n-2
//   out_coeffs: length n output buffer (may alias xtg)
// Returns true on success (including finite rank-0 systems, which yield zeros).
// Returns false if n <= 0, any input is non-finite, or intermediate/output
// arithmetic overflows to non-finite; when n > 0, out_coeffs is zeroed on
// failure.
bool SolveNormalEquations(int n, const double* xthx, const double* xtg,
                          double lambda, double* out_coeffs);

// Objectives whose Hessians depend only on user sample weights (never on
// predictions), so they do not suffer score-dependent Hessian collapse and
// preserve exact unperturbed ridge fits even with weights or GOSS.
inline bool IsFixedHessianObjective(const std::string& objective) {
  return objective == "regression" || objective == "regression_l1" ||
         objective == "quantile" || objective == "mape" ||
         objective == "multi_regression" || objective == "multi_quantile";
}

// Effective step cap for stabilized linear leaves. Linear leaves always fit on
// unquantized gradients/Hessians even when histograms are quantized, so when
// max_delta_step is left at its automatic default (< 0), retain AutoStepLimit()
// under quantized training and apply the matching logit-scale limit to
// cross_entropy / cross_entropy_lambda.
inline double EffectiveLinearMaxDeltaStep(const Config& config, bool ignore_auto = false) {
  if (ignore_auto && config.max_delta_step_from_auto) {
    return 0.0;
  }
  if (std::isfinite(config.max_delta_step) && config.max_delta_step > 0.0) {
    return config.max_delta_step;
  }
  if (!config.max_delta_step_from_auto) {
    return 0.0;
  }
  const double auto_limit = config.AutoStepLimit();
  if (auto_limit > 0.0) {
    return auto_limit;
  }
  if ((config.objective == "cross_entropy" || config.objective == "cross_entropy_lambda") &&
      (config.boosting == "gbdt" || config.boosting == "dart") &&
      std::isfinite(config.learning_rate) && config.learning_rate > 0.0) {
    return std::min(std::numeric_limits<double>::max(), 1.0 / config.learning_rate);
  }
  return 0.0;
}

// Robust per-feature scale estimate (converted from P10-P90 span or observed
// finite range to N(0,1)-equivalent std, excluding synthetic zero bins outside
// [min_val, max_val]).
double FeatureRobustScale(const Dataset* train_data, int inner_feat);

// Precompute FeatureRobustScale for all inner features of train_data once per
// dataset so per-leaf solves avoid rescanning bin mappers.
void ComputeFeatureRobustScales(const Dataset* train_data, std::vector<double>* out_scales);

// Optional scale-invariant stabilization for ill-conditioned or small-Hessian
// leaf regressions (shared by CPU, CUDA, and Metal learners).
struct SolveOptions {
  // Enable centered Schur-complement standardization, unit-Hessian ridge prior
  // (when use_hessian_prior is true), complete-row min_sum_hessian guard, and
  // (when max_delta_step > 0) step-bound damping. Default false preserves raw
  // SolveNormalEquations semantics for direct callers.
  bool stabilize = false;
  // Apply the weak scale-invariant unit-Hessian prior in standardized centered
  // coordinates (true for prediction-dependent Hessian objectives; false for
  // fixed-Hessian objectives such as L2 regression even with weights or GOSS).
  bool use_hessian_prior = false;
  // Number of complete rows contributing to this leaf's normal equations.
  int leaf_count = 0;
  // Mean positive Hessian per complete row across all leaves in the tree.
  double tree_mean_h = 0.0;
  // Effective max_delta_step (> 0 caps centered intercept and standardized slope norm).
  double max_delta_step = 0.0;
  // Minimum complete-row sum of Hessians required to fit a stabilized linear
  // model on non-refit leaves when use_hessian_prior is true.
  double min_sum_hessian = 0.0;
  // Learning rate subsequently applied by Tree::Shrinkage on non-refit trees
  // (used so slopes that Shrinkage will round to zero are pruned before
  // reconstructing the uncentered intercept).
  double learning_rate = 1.0;
  // Optional precomputed per-inner-feature robust scales (length num_feature_scales).
  const double* feature_scales = nullptr;
  int num_feature_scales = 0;
  // Refit: the tree before the refit, for leaves whose normal equations cannot be solved.
  const Tree* old_tree = nullptr;
};

// Compute mean positive Hessian per complete row across all leaves in a tree
// from per-leaf total Hessian and complete-row count pairs.
inline double ComputeTreeMeanHessian(int num_leaves,
                                     const double* leaf_hessians,
                                     const int* leaf_counts) {
  double sum_h = 0.0;
  int64_t sum_cnt = 0;
  for (int leaf = 0; leaf < num_leaves; ++leaf) {
    const int cnt = leaf_counts[leaf];
    const double h = leaf_hessians[leaf];
    if (cnt > 0 && std::isfinite(h) && h > 0.0) {
      sum_h += h;
      sum_cnt += cnt;
    }
  }
  return (sum_cnt > 0) ? (sum_h / static_cast<double>(sum_cnt)) : 0.0;
}

// Solve coeffs = -(XtHX + lambda*I_features)^-1 * Xtg for one leaf, prune
// near-zero coefficients (non-refit) or blend with the old model (refit), and
// store the resulting linear model onto the tree.
//   xthx: upper-triangle (row-major) of the (num_feat+1)x(num_feat+1) gram,
//         length (num_feat+1)*(num_feat+2)/2
//   xtg:  length num_feat+1 (last entry is the constant term)
//   features_inner: num_feat inner feature indices, paired with the first
//                   num_feat coefficients
void SolveAndStore(Tree* tree, int leaf, int num_feat,
                   const double* xthx, const double* xtg,
                   const std::vector<int>& features_inner,
                   const Dataset* train_data, double lambda,
                   bool is_refit, double decay_rate, double shrinkage,
                   const std::vector<int>& old_coeff_idx,
                   const SolveOptions& options = SolveOptions());

// Whether a leaf keeps the constant output instead of a solved model.
//   min_rows: complete rows that a leaf with linear features needs. The split search only estimates row counts from the
//             Hessians when they vary, so a leaf can hold far fewer rows than min_data_in_leaf, and a linear model of a
//             handful of rows extrapolates without bounds (#1548). An intercept alone does not. A refit never asks for
//             more rows than the leaf had in training: a merged model has the parameters of its first member.
//   plain_leaves_constant: refit only, PlainLeavesKeepConstant(old_tree)
bool KeepsConstant(int num_feat, int complete_rows, int min_rows, const Tree* old_tree, int leaf,
                   bool plain_leaves_constant);

// Whether training kept the regularized constant output in the leaves without linear features (as it does on data with
// missing values) instead of solving an intercept. Asks all of them: a single solved intercept can equal the output by
// chance. A leaf of 0 does not tell the rules apart, unless all leaves are 0 because of an L1 penalty. false without an
// old_tree.
//   lambda_l1: penalty of the refit
bool PlainLeavesKeepConstant(const Tree* old_tree, double lambda_l1);

// Refit of a leaf that keeps the constant output: decays the old model and adds the step that the refit made in the
// leaf output (already decayed and shrunk). Features that the refit data lacks are dropped, so coefficients and both
// feature lists of the leaf (inner and raw) are replaced together.
//   features_inner, old_coeff_idx: see SolveAndStore
void StoreRefitConstant(Tree* tree, const Tree& old_tree, int leaf,
                        const std::vector<int>& features_inner,
                        const std::vector<int>& old_coeff_idx,
                        const Dataset* train_data, double decay_rate);

}  // namespace LinearLeafSolver

}  // namespace Falcata

#endif  // FALCATA_TREELEARNER_LINEAR_LEAF_SOLVER_H_
