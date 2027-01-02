/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "gbdt.h"
#ifdef USE_CUDA
#include "../treelearner/cuda/cuda_forest_trainer.hpp"
#endif  // USE_CUDA

#include <Falcata/falcata_plan.h>
#include <Falcata/metric.h>
#include <Falcata/network.h>
#include <Falcata/objective_function.h>
#include <Falcata/prediction_early_stop.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/openmp_wrapper.h>
#include <Falcata/sample_strategy.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <limits>
#include <memory>
#include <queue>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../treelearner/serial_vector_leaf.hpp"
#include "../treelearner/vector_leaf_reg.hpp"
#if defined(USE_CUDA) || defined(USE_METAL)
#include "../treelearner/cost_effective_gradient_boosting.hpp"
#endif  // USE_CUDA || USE_METAL

#ifdef USE_METAL
#include "metal/metal_boosting_ops.hpp"
#endif  // USE_METAL

#include <Falcata/utils/row_mult.hpp>

#ifdef USE_CUDA
#include <cuda_runtime.h>
#include <Falcata/cuda/cuda_bagging.hpp>
#include <Falcata/cuda/cuda_row_mult.hpp>
#include <Falcata/cuda/cuda_tree.hpp>
#include "../treelearner/cuda/cuda_multiclass_trainer.hpp"
#include "cuda/cuda_oob_loss.hpp"
#endif  // USE_CUDA

#ifdef USE_METAL
#include "../treelearner/metal/metal_tree_learner.hpp"
#endif  // USE_METAL

namespace Falcata {

namespace {

// Metadata accepts any multiple of #data labels (column-major, for multi-target objectives), but every objective
// other than multi_regression reads only the first #data of them: a 2-D y passed by mistake silently trained on its
// first column. Custom objectives (nullptr) get the labels through their own code and are left alone.
void CheckSingleTargetLabels(const ObjectiveFunction* objective_function, const Dataset* data, const char* what) {
  if (objective_function == nullptr || data == nullptr ||
      std::string(objective_function->GetName()) == std::string("multi_regression") ||
      std::string(objective_function->GetName()) == std::string("multi_label")) {
    return;
  }
  if (objective_function->NumPredictOneRow() > 1 &&
      (std::string(objective_function->GetName()) == std::string("era_corr") ||
       std::string(objective_function->GetName()) == std::string("era_sharpe"))) {
    return;  // the objective checks the number of labels
  }
  const size_t num_labels = data->metadata().label_size();
  const size_t num_data = static_cast<size_t>(data->num_data());
  if (num_labels != num_data) {
    Log::Fatal("The %s data has %zu labels for %zu rows; objective=%s takes one label per row "
               "(only objective=multi_regression, multi_label, era_corr and era_sharpe take num_data * num_class labels)",
               what, num_labels, num_data, objective_function->GetName());
  }
}

}  // namespace

Common::Timer global_timer;

// The per-feature parameters are indexed by the raw feature index of the training data. A wrong size used to be a
// bare CHECK, and an interaction_constraints index outside the features was read as a feature
// (Dataset::InnerFeatureIndex out of bounds in ColSampler::GetByNode).
void GBDT::CheckPerFeatureParameters(const Config& config, const Dataset& train_data) {
  const int num_features = train_data.num_total_features();
  if (!config.monotone_constraints.empty() &&
      config.monotone_constraints.size() != static_cast<size_t>(num_features)) {
    Log::Fatal("monotone_constraints has %zu values, but the training data has %d features; give one per feature",
               config.monotone_constraints.size(), num_features);
  }
  if (config.HasMonotoneConstraint()) {
    for (int inner = 0; inner < train_data.num_features(); ++inner) {
      const int real = train_data.RealFeatureIndex(inner);
      if (real >= 0 && static_cast<size_t>(real) < config.monotone_constraints.size() &&
          config.monotone_constraints[static_cast<size_t>(real)] != 0 &&
          train_data.FeatureBinMapper(inner)->bin_type() == BinType::CategoricalBin) {
        Log::Fatal("The output cannot be monotone with respect to categorical features");
      }
    }
  }
  if (!config.feature_contri.empty() && config.feature_contri.size() != static_cast<size_t>(num_features)) {
    Log::Fatal("feature_contri has %zu values, but the training data has %d features; give one per feature",
               config.feature_contri.size(), num_features);
  }
  for (const auto& constraint : config.interaction_constraints_vector) {
    for (const int feature : constraint) {
      if (feature < 0 || feature >= num_features) {
        Log::Fatal("interaction_constraints refers to feature %d, but the training data has %d features "
                   "(indices 0 to %d)", feature, num_features, num_features - 1);
      }
    }
  }
}

namespace {

struct MonotoneBoxConstraint {
  bool has_lo = false;
  bool has_hi = false;
  double lo = -std::numeric_limits<double>::infinity();
  double hi = std::numeric_limits<double>::infinity();
  bool allows_nan = true;
  bool allows_zero = true;
};

struct MonotoneCatConstraint {
  bool has_included = false;
  std::vector<uint32_t> included;
  std::vector<uint32_t> excluded;
};

struct MonotoneLeafRegion {
  int leaf = 0;
  std::unordered_map<int, MonotoneBoxConstraint> num_boxes;
  std::unordered_map<int, MonotoneCatConstraint> cat_boxes;
};

bool NumericBoxesOverlap(const MonotoneBoxConstraint& a, const MonotoneBoxConstraint& b) {
  if (a.allows_nan && b.allows_nan) {
    return true;
  }
  if (a.allows_zero && b.allows_zero) {
    return true;
  }
  // Empty finite interval (e.g. NaN-only right child with lo == +inf, or lo >= hi)
  // has no finite values in common with any box.
  const double inf = std::numeric_limits<double>::infinity();
  const bool a_has_finite =
      (!a.has_lo || a.lo < inf) && (!a.has_hi || a.hi > -inf) && (!a.has_lo || !a.has_hi || a.lo < a.hi);
  const bool b_has_finite =
      (!b.has_lo || b.lo < inf) && (!b.has_hi || b.hi > -inf) && (!b.has_lo || !b.has_hi || b.lo < b.hi);
  if (!a_has_finite || !b_has_finite) {
    return false;
  }
  // Finite intervals (lo_a, hi_a] and (lo_b, hi_b] overlap iff max(lo) < min(hi).
  if (a.has_lo && b.has_hi && !(a.lo < b.hi)) {
    return false;
  }
  if (b.has_lo && a.has_hi && !(b.lo < a.hi)) {
    return false;
  }
  return true;
}

bool CatBoxesOverlap(const MonotoneCatConstraint& a, const MonotoneCatConstraint& b) {
  const auto has_val = [](const std::vector<uint32_t>& v, uint32_t x) {
    return std::find(v.begin(), v.end(), x) != v.end();
  };
  if (a.has_included && b.has_included) {
    for (uint32_t x : a.included) {
      if (has_val(b.included, x) && !has_val(a.excluded, x) && !has_val(b.excluded, x)) {
        return true;
      }
    }
    return false;
  }
  if (a.has_included) {
    for (uint32_t x : a.included) {
      if (!has_val(a.excluded, x) && !has_val(b.excluded, x)) {
        return true;
      }
    }
    return false;
  }
  if (b.has_included) {
    for (uint32_t x : b.included) {
      if (!has_val(a.excluded, x) && !has_val(b.excluded, x)) {
        return true;
      }
    }
    return false;
  }
  // Both only exclude finite sets -> domain of unseen categories still overlaps.
  return true;
}

bool LeafRegionsOverlap(const MonotoneLeafRegion& a, const MonotoneLeafRegion& b) {
  for (const auto& kv : a.num_boxes) {
    auto it = b.num_boxes.find(kv.first);
    if (it != b.num_boxes.end() && !NumericBoxesOverlap(kv.second, it->second)) {
      return false;
    }
  }
  for (const auto& kv : a.cat_boxes) {
    auto it = b.cat_boxes.find(kv.first);
    if (it != b.cat_boxes.end() && !CatBoxesOverlap(kv.second, it->second)) {
      return false;
    }
  }
  return true;
}

void CollectSubtreeLeafRegions(
    const Tree* tree, int node, int ignore_feature,
    std::unordered_map<int, MonotoneBoxConstraint>* num_boxes,
    std::unordered_map<int, MonotoneCatConstraint>* cat_boxes,
    std::vector<MonotoneLeafRegion>* out) {
  if (node < 0) {
    MonotoneLeafRegion reg;
    reg.leaf = ~node;
    reg.num_boxes = *num_boxes;
    reg.cat_boxes = *cat_boxes;
    out->push_back(std::move(reg));
    return;
  }
  const int f = tree->split_feature(node);
  const int left = tree->left_child(node);
  const int right = tree->right_child(node);
  if (f == ignore_feature) {
    CollectSubtreeLeafRegions(tree, left, ignore_feature, num_boxes, cat_boxes, out);
    CollectSubtreeLeafRegions(tree, right, ignore_feature, num_boxes, cat_boxes, out);
    return;
  }
  if (tree->IsNumericalSplit(node)) {
    const double thr = tree->threshold(node);
    const int8_t dt = tree->decision_type(node);
    const uint8_t mtype = Tree::GetMissingType(dt);
    const bool def_left = Tree::GetDecisionType(dt, kDefaultLeftMask);
    const bool zero_goes_left = (mtype == 1) ? def_left : (0.0 <= thr);
    const bool nan_goes_left = (mtype == 2) ? def_left : zero_goes_left;

    const auto prev_it = num_boxes->find(f);
    const bool had_prev = (prev_it != num_boxes->end());
    const MonotoneBoxConstraint prev = had_prev ? prev_it->second : MonotoneBoxConstraint{};

    // Left child: x <= thr (or default_left for missing/zero)
    {
      MonotoneBoxConstraint lb = prev;
      if (!lb.has_hi || thr < lb.hi) {
        lb.hi = thr;
        lb.has_hi = true;
      }
      lb.allows_nan = lb.allows_nan && nan_goes_left;
      lb.allows_zero = lb.allows_zero && zero_goes_left;
      (*num_boxes)[f] = lb;
      CollectSubtreeLeafRegions(tree, left, ignore_feature, num_boxes, cat_boxes, out);
    }
    // Right child: x > thr (or !default_left for missing/zero)
    {
      MonotoneBoxConstraint rb = prev;
      if (!rb.has_lo || thr > rb.lo) {
        rb.lo = thr;
        rb.has_lo = true;
      }
      rb.allows_nan = rb.allows_nan && !nan_goes_left;
      rb.allows_zero = rb.allows_zero && !zero_goes_left;
      (*num_boxes)[f] = rb;
      CollectSubtreeLeafRegions(tree, right, ignore_feature, num_boxes, cat_boxes, out);
    }
    if (had_prev) {
      (*num_boxes)[f] = prev;
    } else {
      num_boxes->erase(f);
    }
  } else {
    const int cat_idx = static_cast<int>(tree->threshold(node));
    std::vector<uint32_t> cats;
    if (cat_idx >= 0) {
      const int start = tree->cat_boundaries(cat_idx);
      const int end = tree->cat_boundaries(cat_idx + 1);
      for (int w = start; w < end; ++w) {
        uint32_t bits = tree->cat_threshold(w);
        const uint32_t base = static_cast<uint32_t>(w - start) * 32u;
        while (bits != 0u) {
          const uint32_t bit = bits & (~bits + 1u);
          uint32_t off = 0u;
          uint32_t tmp = bit;
          while ((tmp >>= 1u) != 0u) ++off;
          cats.push_back(base + off);
          bits ^= bit;
        }
      }
    }
    const auto prev_it = cat_boxes->find(f);
    const bool had_prev = (prev_it != cat_boxes->end());
    const MonotoneCatConstraint prev = had_prev ? prev_it->second : MonotoneCatConstraint{};

    // Left child: category in `cats`
    {
      MonotoneCatConstraint lc = prev;
      if (!lc.has_included) {
        lc.has_included = true;
        lc.included = cats;
      } else {
        std::vector<uint32_t> inter;
        for (uint32_t x : lc.included) {
          if (std::find(cats.begin(), cats.end(), x) != cats.end()) {
            inter.push_back(x);
          }
        }
        lc.included = std::move(inter);
      }
      (*cat_boxes)[f] = std::move(lc);
      CollectSubtreeLeafRegions(tree, left, ignore_feature, num_boxes, cat_boxes, out);
    }
    // Right child: category not in `cats`
    {
      MonotoneCatConstraint rc = prev;
      rc.excluded.insert(rc.excluded.end(), cats.begin(), cats.end());
      (*cat_boxes)[f] = std::move(rc);
      CollectSubtreeLeafRegions(tree, right, ignore_feature, num_boxes, cat_boxes, out);
    }
    if (had_prev) {
      (*cat_boxes)[f] = prev;
    } else {
      cat_boxes->erase(f);
    }
  }
}

bool FeatureInfoIsCategorical(const std::string& info) {
  if (info.empty() || info == "none" || info[0] == '[') {
    return false;
  }
  return true;
}

}  // namespace

void GBDT::CheckMonotoneConstraintsForExistingTrees(
    const std::vector<std::unique_ptr<Tree>>& trees,
    const std::vector<int8_t>& existing_constraints,
    const std::vector<int8_t>& new_constraints,
    const bool warn_if_unchanged) {
  // Trees can break a constraint that they were trained with (methods intermediate and advanced with missing values, or
  // a refit), so only a changed or added constraint is a conflict.
  const auto is_unchanged = [&](size_t f) {
    return f < existing_constraints.size() && existing_constraints[f] == new_constraints[f];
  };
  std::vector<int8_t> checked_constraints(new_constraints);
  const auto skip_unchanged = [&]() {
    for (size_t f = 0; f < checked_constraints.size(); ++f) {
      if (is_unchanged(f)) {
        checked_constraints[f] = 0;
      }
    }
  };
  if (!warn_if_unchanged) {
    skip_unchanged();
  }
  if (trees.empty() ||
      std::all_of(checked_constraints.begin(), checked_constraints.end(), [](int8_t c) { return c == 0; })) {
    return;
  }
  for (size_t tree_idx = 0; tree_idx < trees.size(); ++tree_idx) {
    const Tree* tree = trees[tree_idx].get();
    if (tree == nullptr) {
      continue;
    }
    if (tree->is_linear() || tree->num_oblique() > 0) {
      for (size_t f = 0; f < checked_constraints.size(); ++f) {
        if (checked_constraints[f] != 0 && !is_unchanged(f)) {
          Log::Fatal("Existing tree %zu has linear leaves or oblique splits and was not trained under the requested "
                     "monotone_constraints; cannot continue or reset training with conflicting monotone_constraints",
                     tree_idx);
        }
      }
      continue;
    }
    const int num_leaves = tree->num_leaves();
    if (num_leaves <= 1) {
      continue;
    }
    const int num_nodes = num_leaves - 1;
    const int dim = tree->leaf_value_dim();
    std::vector<int> order(static_cast<size_t>(num_nodes), 0);
    int order_size = 1;
    order[0] = 0;
    for (int i = 0; i < order_size; ++i) {
      const int u = order[static_cast<size_t>(i)];
      const int l = tree->left_child(u);
      const int r = tree->right_child(u);
      if (l >= 0 && order_size < num_nodes) {
        order[static_cast<size_t>(order_size++)] = l;
      }
      if (r >= 0 && order_size < num_nodes) {
        order[static_cast<size_t>(order_size++)] = r;
      }
    }
    std::vector<double> node_min(static_cast<size_t>(num_nodes) * static_cast<size_t>(dim), 0.0);
    std::vector<double> node_max(static_cast<size_t>(num_nodes) * static_cast<size_t>(dim), 0.0);
    for (int i = order_size - 1; i >= 0; --i) {
      const int u = order[static_cast<size_t>(i)];
      const int l = tree->left_child(u);
      const int r = tree->right_child(u);
      const int f = tree->split_feature(u);
      const int8_t dir = (f >= 0 && static_cast<size_t>(f) < checked_constraints.size())
                             ? checked_constraints[static_cast<size_t>(f)]
                             : static_cast<int8_t>(0);
      if (dir != 0 && !tree->IsNumericalSplit(u)) {
        Log::Fatal("Existing tree %zu has a categorical split on feature %d, which cannot have "
                   "monotone_constraints[%d] = %d",
                   tree_idx, f, f, static_cast<int>(dir));
      }
      bool need_exact_overlap = false;
      for (int d = 0; d < dim; ++d) {
        const double l_min = (l < 0) ? tree->LeafOutput(~l, d)
                                     : node_min[static_cast<size_t>(l) * static_cast<size_t>(dim) + static_cast<size_t>(d)];
        const double l_max = (l < 0) ? l_min
                                     : node_max[static_cast<size_t>(l) * static_cast<size_t>(dim) + static_cast<size_t>(d)];
        const double r_min = (r < 0) ? tree->LeafOutput(~r, d)
                                     : node_min[static_cast<size_t>(r) * static_cast<size_t>(dim) + static_cast<size_t>(d)];
        const double r_max = (r < 0) ? r_min
                                     : node_max[static_cast<size_t>(r) * static_cast<size_t>(dim) + static_cast<size_t>(d)];
        node_min[static_cast<size_t>(u) * static_cast<size_t>(dim) + static_cast<size_t>(d)] = std::min(l_min, r_min);
        node_max[static_cast<size_t>(u) * static_cast<size_t>(dim) + static_cast<size_t>(d)] = std::max(l_max, r_max);
        if (dir != 0) {
          const double va = (dir > 0) ? l_max : l_min;
          const double vb = (dir > 0) ? r_min : r_max;
          const double tol = 1e-12 * std::max(std::fabs(va), std::fabs(vb));
          if ((dir > 0 && l_max > r_min + tol) || (dir < 0 && l_min < r_max - tol)) {
            need_exact_overlap = true;
          }
        }
      }
      if (need_exact_overlap) {
        std::vector<MonotoneLeafRegion> left_leaves;
        std::vector<MonotoneLeafRegion> right_leaves;
        std::unordered_map<int, MonotoneBoxConstraint> num_boxes;
        std::unordered_map<int, MonotoneCatConstraint> cat_boxes;
        CollectSubtreeLeafRegions(tree, l, f, &num_boxes, &cat_boxes, &left_leaves);
        num_boxes.clear();
        cat_boxes.clear();
        CollectSubtreeLeafRegions(tree, r, f, &num_boxes, &cat_boxes, &right_leaves);
        for (const auto& lr : left_leaves) {
          for (const auto& rr : right_leaves) {
            bool pair_violates = false;
            for (int d = 0; d < dim; ++d) {
              const double va = tree->LeafOutput(lr.leaf, d);
              const double vb = tree->LeafOutput(rr.leaf, d);
              const double tol = 1e-12 * std::max(std::fabs(va), std::fabs(vb));
              if ((dir > 0 && va > vb + tol) || (dir < 0 && va < vb - tol)) {
                pair_violates = true;
                break;
              }
            }
            if (pair_violates && LeafRegionsOverlap(lr, rr)) {
              if (is_unchanged(static_cast<size_t>(f))) {
                if (checked_constraints[static_cast<size_t>(f)] != 0) {
                  Log::Warning("Existing tree %zu violates monotone_constraints[%d] = %d, which the existing model was "
                               "trained with according to its header. Training continues",
                               tree_idx, f, static_cast<int>(dir));
                  skip_unchanged();
                }
                continue;
              }
              Log::Fatal("Existing tree %zu violates monotone_constraints[%d] = %d; cannot continue or reset training "
                         "with conflicting monotone_constraints",
                         tree_idx, f, static_cast<int>(dir));
            }
          }
        }
      }
    }
  }
}

namespace {

// Boosting divides the score-space error among iterations: on fixed training
// data the mean gradient magnitude falls as trees fit it, on every objective
// (logloss gradients are bounded by 1 but their healthy floor keeps sinking,
// so the ratio still opens up). A runaway inverts the trend -- the model
// grows confidently wrong on the very rows it trains on. A rare-class
// multiclass dataset reached 1000x its healthy training loss this way while
// every individual tree still looked plausible: huge leaf outputs also
// appear in healthy runs (near-zero hessians with lambda_l2=0), so tree
// shape cannot carry this signal, only the gradient trend can.
constexpr int kDivergenceCheckEvery = 32;
constexpr int kDivergenceWarmupIters = 64;
constexpr size_t kDivergenceSampleCap = 1 << 16;
#ifdef USE_METAL
// Iterations on the host and on the GPU share the floor that they compare with, so they must look at the same gradients.
static_assert(MetalRoundTrainer::kGradientSampleCap == kDivergenceSampleCap, "other gradients are sampled on the GPU");
#endif  // USE_METAL
constexpr double kDivergenceFactor = 50.0;

// Whether the gradients of iteration iter are checked, which serve that many iterations
bool ChecksGradientsAt(int iter, int served) {
  return iter >= kDivergenceWarmupIters && (iter + served) / kDivergenceCheckEvery != iter / kDivergenceCheckEvery;
}

// A leaf output is -sum_grad / (sum_hess + lambda): finite for every objective
// on finite gradients. A non-finite one means the boosting loop has diverged,
// and every later tree inherits the ruined score. Training that carries on
// writes a well-formed model whose predictions are inf -- checksums pass, and a
// prediction fingerprint taken from that model compares garbage against garbage
// and agrees. Stop at the first one instead.
void CheckLeafOutputsAreFinite(const Tree* tree, int iter, int tree_id) {
  const int num_leaves = tree->num_leaves();
  const int leaf_value_dim = tree->leaf_value_dim();
  for (int leaf = 0; leaf < num_leaves; ++leaf) {
    for (int target = 0; target < leaf_value_dim; ++target) {
      const double output = tree->LeafOutput(leaf, target);
      if (!std::isfinite(output)) {
        Log::Fatal(
          "Iteration %d (tree %d) produced a non-finite leaf output (leaf %d = %g). "
          "Boosting has diverged, so training stops here rather than writing a model "
          "that predicts inf. Lower learning_rate, raise min_data_in_leaf or the "
          "regularization, or check the labels for extreme values.",
          iter, tree_id, leaf, output);
      }
    }
  }
}

/*! \brief Say once that sketch_method=auto avoided random_proj because of lambda_l1 or max_delta_step: at the start of
 *         training (old_config null), or when a parameter reset makes that choice. */
void LogSketchMethodChosenForLeafLimits(const Config* old_config, const Config& config) {
  const auto chosen = [](const Config& c) {
    return c.sketch_method == "auto" && c.ResolvedSketchMethod() != "none" && c.ResolvedSketchMethod() != "random_proj";
  };
  if (chosen(config) && (old_config == nullptr || !chosen(*old_config))) {
    Log::Info("sketch_method=auto uses %s instead of random_proj, because lambda_l1 or max_delta_step is set.",
              config.ResolvedSketchMethod().c_str());
  }
}

#ifdef USE_CUDA
class ScopedGBDTCUDADeviceGuard {
 public:
  explicit ScopedGBDTCUDADeviceGuard(int target_device) : prev_device_(-1), switched_(false) {
    int cur = -1;
    if (cudaGetDevice(&cur) == cudaSuccess) {
      prev_device_ = cur;
    }
    if (cur != target_device) {
      CUDASUCCESS_OR_FATAL(cudaSetDevice(target_device));
      switched_ = true;
    }
  }
  ~ScopedGBDTCUDADeviceGuard() noexcept {
    if (switched_ && prev_device_ >= 0) {
      (void)cudaSetDevice(prev_device_);
    }
  }
  ScopedGBDTCUDADeviceGuard(const ScopedGBDTCUDADeviceGuard&) = delete;
  ScopedGBDTCUDADeviceGuard& operator=(const ScopedGBDTCUDADeviceGuard&) = delete;

 private:
  int prev_device_;
  bool switched_;
};
#endif  // USE_CUDA

bool RowMultActiveSetChanged(const uint8_t* prev_rm, const uint8_t* next_rm, data_size_t n) {
  if (prev_rm == nullptr && next_rm == nullptr) {
    return false;
  }
  for (data_size_t i = 0; i < n; ++i) {
    const bool prev_active = (prev_rm == nullptr) || (prev_rm[i] != 0u);
    const bool next_active = (next_rm == nullptr) || (next_rm[i] != 0u);
    if (prev_active != next_active) {
      return true;
    }
  }
  return false;
}

}  // namespace

void GBDT::CheckTreeOutputsAreFinite(const Tree* tree, int iter, int tree_id) {
  CheckLeafOutputsAreFinite(tree, iter, tree_id);
}

bool GBDT::DivergenceCheckDue() const {
  // whether the iterations these gradients serve (trees_per_gradient of them) include a check iteration
  return ChecksGradientsAt(iter_, config_->trees_per_gradient);
}

void GBDT::CheckGradientNormForDivergence(const score_t* gradients) {
  if (gradients == nullptr || num_data_ <= 0 || num_tree_per_iteration_ <= 0 || !DivergenceCheckDue()) {
    return;
  }
  const size_t total = static_cast<size_t>(num_data_) * NumOutputPerIteration();
  const uint8_t* row_mult =
      (data_sample_strategy_ != nullptr && data_sample_strategy_->HasRowMult())
          ? data_sample_strategy_->host_row_mult()
          : nullptr;
  const size_t n_rows = static_cast<size_t>(num_data_);
  size_t sample_count = 0;
  double sample_sum = 0.0;
#ifdef USE_CUDA
  if (boosting_on_gpu_) {
    // Device-side gradients: reduce |g| across all active elements on the GPU and
    // copy back only 16 bytes (sum + active count) so masked prefixes never blind the
    // monitor and no large D2H transfer is needed. On failure, stand down cleanly.
    const auto* cuda_updater = dynamic_cast<const CUDAScoreUpdater*>(train_score_updater_.get());
    if (cuda_updater == nullptr) {
      return;
    }
    const uint8_t* cuda_row_mult =
        (data_sample_strategy_ != nullptr && data_sample_strategy_->HasRowMult())
            ? data_sample_strategy_->cuda_row_mult()
            : nullptr;
    if (!cuda_updater->DivergenceGradAbsSum(gradients, cuda_row_mult, total, &sample_sum, &sample_count)) {
      return;
    }
  } else {
#endif  // USE_CUDA
    if (row_mult != nullptr) {
      // Sample evenly over active rows so sparse or periodic masks (e.g. odd-only rows)
      // never land exclusively on masked indices.
      size_t active_rows = 0;
      for (size_t r = 0; r < n_rows; ++r) {
        if (row_mult[r] != 0u) {
          ++active_rows;
        }
      }
      if (active_rows == 0) {
        return;
      }
      const size_t num_planes = static_cast<size_t>(NumOutputPerIteration());
      const size_t active_total = active_rows * num_planes;
      const size_t active_stride = std::max<size_t>(1, active_total / kDivergenceSampleCap);
      size_t active_idx = 0;
      for (size_t p = 0; p < num_planes; ++p) {
        const score_t* plane = gradients + p * n_rows;
        for (size_t r = 0; r < n_rows; ++r) {
          if (row_mult[r] == 0u) {
            continue;
          }
          if (active_idx % active_stride == 0) {
            sample_sum += std::fabs(static_cast<double>(plane[r]));
            ++sample_count;
          }
          ++active_idx;
        }
      }
    } else {
      const size_t stride = std::max<size_t>(1, total / kDivergenceSampleCap);
      for (size_t i = 0; i < total; i += stride) {
        sample_sum += std::fabs(static_cast<double>(gradients[i]));
        ++sample_count;
      }
    }
#ifdef USE_CUDA
  }
#endif  // USE_CUDA
  if (sample_count == 0) {
    return;
  }
  CheckMeanGradientForDivergence(sample_sum / static_cast<double>(sample_count));
}

void GBDT::CheckMeanGradientForDivergence(double mean_abs) {
  if (divergence_grad_floor_ <= 0.0) {
    divergence_grad_floor_ = mean_abs;
    return;
  }
  divergence_grad_floor_ = std::min(divergence_grad_floor_, mean_abs);
  if (mean_abs > divergence_grad_floor_ * kDivergenceFactor) {
    Log::Fatal(
      "Iteration %d: mean gradient magnitude %.3g is %.0fx the run's minimum "
      "%.3g -- the model is growing more wrong on its own training data "
      "instead of fitting it. Training stops here rather than shipping that "
      "model. Lower learning_rate, raise min_data_in_leaf or the "
      "regularization, or rebalance the labels.",
      iter_, mean_abs, kDivergenceFactor, divergence_grad_floor_);
  }
}

int FLC_config_::current_device = lgbm_device_cpu;
bool FLC_config_::pin_host_allocs = true;
int FLC_config_::current_learner = use_cpu_learner;

GBDT::GBDT()
    : iter_(0),
      train_data_(nullptr),
      config_(nullptr),
      objective_function_(nullptr),
      early_stopping_round_(0),
      early_stopping_min_delta_(0.0),
      es_first_metric_only_(false),
      max_feature_idx_(0),
      num_tree_per_iteration_(1),
      num_class_(1),
      leaf_value_dim_(1),
      vector_leaf_mode_(false),
      num_iteration_for_pred_(0),
      shrinkage_rate_(0.1f),
      num_init_iteration_(0) {
  average_output_ = false;
  tree_learner_ = nullptr;
  linear_tree_ = false;
  data_sample_strategy_.reset(nullptr);
  gradients_pointer_ = nullptr;
  hessians_pointer_ = nullptr;
  boosting_on_gpu_ = false;
}

GBDT::~GBDT() {
#ifdef USE_CUDA
  multiclass_trainer_.reset();
#endif  // USE_CUDA
#ifdef USE_METAL
  metal_multiclass_trainer_.reset();
  metal_round_trainer_.reset();
#endif  // USE_METAL
}

#ifdef USE_METAL
void GBDT::StopMetalRounds() {
  if (metal_round_trainer_ != nullptr) {
    metal_round_trainer_->DropQueued();  // gives the learner back as the last finished round left it
    metal_round_trainer_.reset();
  }
}
#endif  // USE_METAL

void GBDT::Init(const Config* config, const Dataset* train_data, const ObjectiveFunction* objective_function,
                const std::vector<const Metric*>& training_metrics) {
#ifdef USE_CUDA
  multiclass_trainer_.reset();
#endif  // USE_CUDA
#ifdef USE_METAL
  metal_multiclass_trainer_.reset();
  metal_round_trainer_.reset();
#endif  // USE_METAL
  CHECK_NOTNULL(train_data);
  config->CheckMultiGPUBoostingSupport();
  CheckSingleTargetLabels(objective_function, train_data, "training");
  vector_leaf_cpu::CheckObliviousHessians(config, train_data->metadata());
  if (config->linear_tree) {
    CheckObjectiveFitsLinearTrees(objective_function);
  }
  if (config->pgbm_leaf_variance && objective_function != nullptr && objective_function->IsRenewTreeOutput()) {
    Log::Fatal("pgbm_leaf_variance=true is not supported for renewed-leaf objective '%s' "
               "(leaf outputs replace Newton steps with residual quantiles).",
               objective_function->GetName());
  }
  train_data_ = train_data;
  train_data_field_version_ = (train_data_ != nullptr) ? train_data_->field_version() : 0;
  CheckPerFeatureParameters(*config, *train_data_);
  iter_ = 0;
  init_iterations_need_scoring_ = false;
  continued_from_averaged_rf_ = false;
  continued_from_init_score_ = false;
  refitted_dropped_init_score_ = false;
  num_iteration_for_pred_ = 0;
  FlushLazyShrinkage();
  boost_from_average_bias_.clear();
  shrink_factors_.clear();
  pgbm_init_var_ = 0.0;
  pgbm_tree_correlation_ = config->pgbm_tree_correlation;
  ResetLazyShrinkage();
  cuda_device_id_ = config->gpu_device_id >= 0 ? config->gpu_device_id : 0;
  max_feature_idx_ = 0;
  num_class_ = config->num_class;
  leaf_value_dim_ = 1;
  vector_leaf_mode_ = config->tree_mode == std::string("vector_leaf");
  config_ = std::unique_ptr<Config>(new Config(*config));
  early_stopping_round_ = config_->early_stopping_round;
  early_stopping_min_delta_ = config->early_stopping_min_delta;
  es_first_metric_only_ = config_->first_metric_only;
  shrinkage_rate_ = config_->learning_rate;
  CheckTreesPerGradient(*config_);
  CheckOOBEarlyStopping(*config_, objective_function);

  if (config_->device_type == std::string("cuda")) {
    FLC_config_::current_learner = use_cuda_learner;
    #ifdef USE_CUDA
    if (config_->device_type == std::string("cuda")) {
      const int gpu_device_id = config_->gpu_device_id >= 0 ? config_->gpu_device_id : 0;
      CUDASUCCESS_OR_FATAL(cudaSetDevice(gpu_device_id));
    }
    #endif  // USE_CUDA
  }

  // load forced_splits file
  if (!config->forcedsplits_filename.empty()) {
    std::ifstream forced_splits_file(config->forcedsplits_filename.c_str());
    if (forced_splits_file.fail()) {
      Log::Fatal("Could not open %s", config->forcedsplits_filename.c_str());
    }
    std::stringstream buffer;
    buffer << forced_splits_file.rdbuf();
    forced_splits_json_ = ParseForcedSplits(buffer.str(), config->forcedsplits_filename);
  }

  if (!models_.empty() && loaded_objective_ != nullptr && objective_function != nullptr &&
      (loaded_objective_->DescribeOutputTransform().kind == ObjectiveFunction::OutputTransformKind::kNormalize) !=
          (objective_function->DescribeOutputTransform().kind == ObjectiveFunction::OutputTransformKind::kNormalize)) {
    Log::Fatal("Cannot continue training from an input model with objective '%s' using objective '%s' "
               "(incompatible leaf output representation)",
               loaded_objective_->ToString().c_str(), objective_function->ToString().c_str());
  }
  if (!models_.empty() && loaded_objective_ != nullptr && objective_function != nullptr &&
      !loaded_objective_->HasSameOutputs(*objective_function)) {
    Log::Fatal("Cannot continue an ordinal_cdf model with another objective or other ordinal_thresholds, "
               "or another model with objective=ordinal_cdf. If the thresholds were chosen automatically, pass those of "
               "the first model as ordinal_thresholds");
  }
  if (!models_.empty()) {
    CheckMonotoneConstraintsForExistingTrees(models_, monotone_constraints_, config->monotone_constraints,
                                             /*warn_if_unchanged=*/true);
  }
  objective_function_ = objective_function;
  num_tree_per_iteration_ = num_class_;
  if (objective_function_ != nullptr) {
    num_tree_per_iteration_ = objective_function_->NumModelPerIteration();
    if (objective_function_->IsRenewTreeOutput() && config->HasMonotoneConstraint()) {
      Log::Fatal("Cannot use ``monotone_constraints`` in %s objective, please disable it.", objective_function_->GetName());
    }
  }
  if (vector_leaf_mode_ && num_tree_per_iteration_ > 1) {
    // vector-leaf multi-target training: ONE tree per iteration carrying T
    // outputs. The objective keeps producing T gradient planes; buffer and
    // score-plane sizing goes through NumOutputPerIteration().
    leaf_value_dim_ = num_tree_per_iteration_;
    num_tree_per_iteration_ = 1;
    LogSketchMethodChosenForLeafLimits(nullptr, *config_);
  }

  data_sample_strategy_.reset(SampleStrategy::CreateSampleStrategy(config_.get(), train_data_, objective_function_, num_tree_per_iteration_));
  boosting_on_gpu_ = objective_function_ != nullptr && objective_function_->IsCUDAObjective() &&
                     (!data_sample_strategy_->IsHessianChange() || data_sample_strategy_->SupportsCUDABagging());

  // Build feature neutralizer BEFORE querying GetIsConstHessian so an inactive neutralizer
  // (e.g. categorical-only dataset) does not disable constant-Hessian optimizations.
  feature_neutralizer_ = PrepareFeatureNeutralizer(train_data_, *config_, boosting_on_gpu_);
  is_constant_hessian_ = GetIsConstHessian(objective_function);

  if (!DeferTreeLearnerInit()) {
    tree_learner_ = std::unique_ptr<TreeLearner>(TreeLearner::CreateTreeLearner(config_->tree_learner, config_->device_type,
                                                                                config_.get(), boosting_on_gpu_));
    #ifdef USE_METAL
    if (shared_metal_dataset_donor_ != nullptr) {
      if (auto* metal_tl = dynamic_cast<MetalTreeLearner*>(tree_learner_.get())) {
        if (const auto* donor_tl = dynamic_cast<const MetalTreeLearner*>(shared_metal_dataset_donor_)) {
          metal_tl->EnableSharedDatasetFrom(donor_tl);
        }
      }
    }
    #endif  // USE_METAL

    // init tree learner
    if (histogram_store_ != nullptr) {
      tree_learner_->ShareHistogramStore(histogram_store_);
    }
    tree_learner_->Init(train_data_, is_constant_hessian_);
    tree_learner_->SetForcedSplit(&forced_splits_json_);
  }

  // push training metrics
  training_metrics_.clear();
  for (const auto& metric : training_metrics) {
    training_metrics_.push_back(metric);
  }
  training_metrics_.shrink_to_fit();

  #ifdef USE_CUDA
  if (config_->device_type == std::string("cuda")) {
    train_score_updater_.reset(new CUDAScoreUpdater(train_data_, NumOutputPerIteration(), boosting_on_gpu_));
  } else {
  #endif  // USE_CUDA
    train_score_updater_.reset(new ScoreUpdater(train_data_, NumOutputPerIteration()));
  #ifdef USE_CUDA
  }
  #endif  // USE_CUDA

  num_data_ = train_data_->num_data();

  // get max feature index
  max_feature_idx_ = train_data_->num_total_features() - 1;
  // get label index
  label_idx_ = train_data_->label_idx();
  // get feature names
  feature_names_ = train_data_->feature_names();
  feature_infos_ = train_data_->feature_infos();
  monotone_constraints_ = config->monotone_constraints;
  // get parser config file content
  parser_config_str_ = train_data_->parser_config_str();

  // check that forced splits does not use feature indices larger than dataset size
  CheckForcedSplitFeatures(forced_splits_json_);

  // if need bagging, create buffer
  data_sample_strategy_->ResetSampleConfig(config_.get(), true);
  if (!DeferTreeLearnerInit()) {
    ResetGradientBuffers();
  }

  class_need_train_ = std::vector<bool>(num_tree_per_iteration_, true);
  if (!vector_leaf_mode_ && objective_function_ != nullptr && objective_function_->SkipEmptyClass()) {
    CHECK_EQ(num_tree_per_iteration_, num_class_);
    for (int i = 0; i < num_class_; ++i) {
      class_need_train_[i] = objective_function_->ClassNeedTrain(i);
    }
  }

  if (config_->linear_tree) {
    linear_tree_ = true;
  }
  ResetNesterovState();
  oob_early_stopping_.set_bag_version(train_data_ != nullptr ? train_data_->field_version() : 0);
  ResetOOBEarlyStopping();
}

std::unique_ptr<FeatureNeutralizer> GBDT::PrepareFeatureNeutralizer(
    const Dataset* ds, const Config& cfg, bool use_cuda) const {
  if (ds == nullptr || !(cfg.feature_neutral_lambda > 0.0)) {
    return nullptr;
  }
  std::unique_ptr<FeatureNeutralizer> fn(new FeatureNeutralizer());
  fn->Init(ds, cfg, use_cuda);
  return fn;
}

void GBDT::RefreshFeatureNeutralizer() {
  if (config_ == nullptr || train_data_ == nullptr || !(config_->feature_neutral_lambda > 0.0)) {
    feature_neutralizer_.reset();
    return;
  }
  if (feature_neutralizer_ == nullptr ||
      !feature_neutralizer_->Matches(train_data_, *config_, boosting_on_gpu_)) {
    auto new_fn = PrepareFeatureNeutralizer(train_data_, *config_, boosting_on_gpu_);
    feature_neutralizer_ = std::move(new_fn);
  } else {
    feature_neutralizer_->SetLambda(config_->feature_neutral_lambda, config_->learning_rate);
  }
}

Json GBDT::ParseForcedSplits(const std::string& content, const std::string& filename) {
  std::string err;
  Json forced_splits = Json::parse(content, &err);
  if (!err.empty()) {
    Log::Fatal("Could not parse forced splits file %s: %s", filename.c_str(), err.c_str());
  }
  if (!forced_splits.is_object()) {
    Log::Fatal("Forced splits file %s must hold a JSON object (the root split)", filename.c_str());
  }
  return forced_splits;
}

void GBDT::CheckForcedSplitFeatures(const Json& forced_splits) const {
  if (forced_splits.is_null()) {
    return;
  }
  std::queue<Json> forced_split_nodes;
  forced_split_nodes.push(forced_splits);
  bool is_root = true;
  while (!forced_split_nodes.empty()) {
    Json node = forced_split_nodes.front();
    forced_split_nodes.pop();
    // json11 reads a missing or non-numeric value as 0: "feature": "x" (or null, or no key) forced a split on feature 0,
    // 1.7 forced feature 1, and a node without a numeric threshold was dropped without a word. A child with neither key
    // is the documented way to force nothing below a split; anything else must be a complete split.
    if (!node.is_object()) {
      Log::Fatal("Forced splits: every split must be a JSON object, got %s", node.dump().c_str());
    }
    const bool has_feature = node.object_items().count("feature") > 0;
    const bool has_threshold = node.object_items().count("threshold") > 0;
    if (!is_root && !has_feature && !has_threshold) {
      continue;
    }
    is_root = false;
    if (!has_feature || !has_threshold) {
      Log::Fatal("Forced splits: a split needs both \"feature\" and \"threshold\", got %s", node.dump().c_str());
    }
    const double feature_number = node["feature"].number_value();
    if (!node["feature"].is_number() || feature_number != std::floor(feature_number)) {
      Log::Fatal("Forced splits: \"feature\" must be an integer feature index, got %s", node["feature"].dump().c_str());
    }
    if (!node["threshold"].is_number()) {
      Log::Fatal("Forced splits: \"threshold\" must be a number, got %s", node["threshold"].dump().c_str());
    }
    if (feature_number < 0 || feature_number > max_feature_idx_) {
      Log::Fatal("Forced splits file includes feature index %.17g, but feature indices in dataset are 0 to %d",
        feature_number, max_feature_idx_);
    }
    if (node.object_items().count("left") > 0) {
      forced_split_nodes.push(node["left"]);
    }
    if (node.object_items().count("right") > 0) {
      forced_split_nodes.push(node["right"]);
    }
  }
}

void GBDT::ResetValidMetrics(int valid_idx, const std::vector<const Metric*>& valid_metrics) {
  CHECK(valid_idx >= 0 && valid_idx < static_cast<int>(valid_metrics_.size()));
  // the early-stopping state (best_iter_, best_score_, best_msg_) is sized by the metric count
  CHECK_EQ(valid_metrics.size(), valid_metrics_[valid_idx].size());
  valid_metrics_[valid_idx] = valid_metrics;
  // the rebuilt metrics may measure something else (a new objective, eval_at, ...): early stopping restarts from
  // the next evaluation instead of comparing against best scores of the old definition
  if (static_cast<size_t>(valid_idx) < best_score_.size()) {
    std::fill(best_score_[valid_idx].begin(), best_score_[valid_idx].end(), kMinScore);
    std::fill(best_iter_[valid_idx].begin(), best_iter_[valid_idx].end(), 0);
    std::fill(best_msg_[valid_idx].begin(), best_msg_[valid_idx].end(), std::string());
  }
}

void GBDT::AddModelScoresToUpdater(ScoreUpdater* updater, const Dataset* data, int start_iter, int end_iter) const {
  if (updater == nullptr || data == nullptr || start_iter >= end_iter) {
    return;
  }
  const int num_outputs = NumOutputPerIteration();
  const data_size_t n_data = data->num_data();
  std::vector<double> host_delta;
  bool any_host_delta = false;
  #ifdef USE_CUDA
  bool warned_cuda_host_fallback = false;
  #endif  // USE_CUDA
  for (int i = start_iter; i < end_iter; ++i) {
    for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
      const size_t curr_tree =
          static_cast<size_t>(i) * static_cast<size_t>(num_tree_per_iteration_) +
          static_cast<size_t>(cur_tree_id);
      const Tree* tree = models_[curr_tree].get();
      if (tree->num_leaves() <= 1 && !tree->is_linear()) {
        const int planes = std::max(tree->leaf_value_dim(), 1);
        for (int t = 0; t < planes; ++t) {
          updater->AddScore(tree->LeafOutput(0, t), cur_tree_id + t);
        }
        continue;
      }
      // Refitted initial iterations (i < num_init_iteration_) may come from a model file or another Dataset
      // with different bin mappers, so score them via real feature indices and thresholds (or rebind numerical
      // trees onto the target dataset's bins so CUDA scoring stays on GPU).
      if (i < num_init_iteration_ || !tree->HasDatasetScoringMetadata()) {
        #ifdef USE_CUDA
        if (config_ != nullptr && config_->device_type == std::string("cuda")) {
          if (auto rebound = tree->TryRebindForNumericalDataset(data)) {
            CUDATree cuda_rebound(rebound.get());
            updater->AddScore(&cuda_rebound, cur_tree_id);
            continue;
          }
          if (!warned_cuda_host_fallback) {
            warned_cuda_host_fallback = true;
            Log::Warning("Scoring refitted or foreign tree(s) with categorical/oblique/linear/dropped splits "
                         "on CPU host fallback for dataset evaluation.");
          }
        }
        #endif  // USE_CUDA
        if (!any_host_delta) {
          host_delta.assign(static_cast<size_t>(n_data) * static_cast<size_t>(num_outputs), 0.0);
          any_host_delta = true;
        }
        const size_t offset = static_cast<size_t>(cur_tree_id) * static_cast<size_t>(n_data);
        tree->AddPredictionToScoreByRealThreshold(data, n_data, host_delta.data() + offset);
      } else {
        updater->AddScore(tree, cur_tree_id);
      }
    }
  }
  if (any_host_delta) {
    updater->AddHostScoreDelta(host_delta.data(), host_delta.size());
  }
}

void GBDT::AddValidDataset(const Dataset* valid_data,
                           const std::vector<const Metric*>& valid_metrics) {
  // a model-loaded booster (or one whose Datasets were freed) has no training data to align with
  if (train_data_ == nullptr) {
    Log::Fatal("Cannot add validation data to a Booster without training data");
  }
  if (!train_data_->CheckAlign(*valid_data)) {
    Log::Fatal("Cannot add validation data, since it has different bin mappers with training data");
  }
  CheckSingleTargetLabels(objective_function_, valid_data, "validation");
  if (config_->model_shrink_rate > 0.0 && valid_data->metadata().init_score() != nullptr) {
    Log::Fatal("model_shrink_rate > 0 is not supported with validation init_score");
  }
  // for a validation dataset, we need its score and metric
  auto new_score_updater =
    #ifdef USE_CUDA
    config_->device_type == std::string("cuda") ?
    std::unique_ptr<CUDAScoreUpdater>(new CUDAScoreUpdater(valid_data, NumOutputPerIteration(),
      objective_function_ != nullptr && objective_function_->IsCUDAObjective())) :
    #endif  // USE_CUDA
    std::unique_ptr<ScoreUpdater>(new ScoreUpdater(valid_data, NumOutputPerIteration()));
  // update score
  FlushLazyShrinkage();
  if (refitted_dropped_init_score_) {
    new_score_updater->ZeroScores();
  }
  const int start_iter = init_iterations_need_scoring_ ? 0 : num_init_iteration_;
  AddModelScoresToUpdater(new_score_updater.get(), valid_data, start_iter, num_init_iteration_ + iter_);
  valid_score_updater_.push_back(std::move(new_score_updater));
  if (config_ != nullptr && config_->nesterov && nesterov_initialized_) {
    const bool valid_on_cuda = objective_function_ != nullptr && objective_function_->IsCUDAObjective();
    auto f0_valid = CreateScoreUpdater(valid_data, valid_on_cuda);
    auto g_valid = CreateScoreUpdater(valid_data, valid_on_cuda);
    auto f_prev_valid = CreateScoreUpdater(valid_data, valid_on_cuda);
    if (refitted_dropped_init_score_) {
      f0_valid->ZeroScores();
    }
    // Compute immutable baseline f0 (init_score + any pre-Nesterov trained trees)
    const int f0_end_iter = std::min(static_cast<int>(nesterov_start_model_idx_ / static_cast<size_t>(num_tree_per_iteration_)),
                                     static_cast<int>(models_.size() / static_cast<size_t>(num_tree_per_iteration_)));
    AddModelScoresToUpdater(f0_valid.get(), valid_data, start_iter, f0_end_iter);
    g_valid->CopyFrom(*valid_score_updater_.back());
    // Ensure nesterov_tree_w_ / nesterov_tree_v_ are up to date (lazy O(1) training bookkeeping)
    RecomputeNesterovTreeWeights();
    const size_t n_models = models_.size();
    const int num_outputs = NumOutputPerIteration();
    if (nesterov_tree_v_.size() == n_models && nesterov_tree_w_.size() == n_models) {
      for (size_t i = nesterov_start_model_idx_; i < n_models; ++i) {
        const double dw = nesterov_tree_v_[i] - nesterov_tree_w_[i];
        if (std::fabs(dw) > kEpsilon && nesterov_tree_applied_w_[i] > 0.0) {
          const double factor = dw / nesterov_tree_applied_w_[i];
          const int cur_tree_id = static_cast<int>(i % static_cast<size_t>(num_tree_per_iteration_));
          models_[i]->Shrinkage(factor);
          g_valid->AddScore(models_[i].get(), cur_tree_id);
          models_[i]->Shrinkage(1.0 / factor);
          if (i < static_cast<size_t>(num_outputs) && i < boost_from_average_bias_.size()) {
            const double bias = boost_from_average_bias_[i];
            if (std::fabs(bias) > kEpsilon) {
              g_valid->AddScore(-factor * bias, cur_tree_id);
            }
          }
        }
      }
    }
    f_prev_valid->CopyFrom(*valid_score_updater_.back());
    nesterov_f0_valid_.push_back(std::move(f0_valid));
    nesterov_g_valid_.push_back(std::move(g_valid));
    nesterov_f_prev_valid_.push_back(std::move(f_prev_valid));
  }
  valid_metrics_.emplace_back();
  for (const auto& metric : valid_metrics) {
    valid_metrics_.back().push_back(metric);
  }
  valid_metrics_.back().shrink_to_fit();

  if (early_stopping_round_ > 0) {
    auto num_metrics = valid_metrics.size();
    if (es_first_metric_only_) {
      num_metrics = 1;
    }
    best_iter_.emplace_back(num_metrics, 0);
    best_score_.emplace_back(num_metrics, kMinScore);
    best_msg_.emplace_back(num_metrics);
  }
}

void GBDT::CheckTreesPerGradient(const Config& config) {
  if (config.trees_per_gradient <= 1) {
    return;
  }
  if (config.boosting != std::string("gbdt")) {
    Log::Fatal("trees_per_gradient > 1 needs boosting=gbdt, got boosting=%s", config.boosting.c_str());
  }
  if (config.data_sample_strategy != std::string("bagging")) {
    Log::Fatal("trees_per_gradient > 1 is not supported with data_sample_strategy=%s",
               config.data_sample_strategy.c_str());
  }
  if (config.bagging_by_query) {
    Log::Fatal("trees_per_gradient > 1 is not supported with bagging_by_query=true");
  }
  if (config.tree_mode == std::string("vector_leaf")) {
    Log::Fatal("trees_per_gradient > 1 is not supported with tree_mode=vector_leaf");
  }
  if (config.langevin) {
    Log::Fatal("trees_per_gradient > 1 is not supported with langevin=true");
  }
  if (config.model_shrink_rate > 0.0) {
    Log::Fatal("trees_per_gradient > 1 is not supported with model_shrink_rate > 0");
  }
  // only what draws anew for every tree whatever the data holds counts: the class-wise bagging fractions act on
  // binary labels alone, and a fixed honest separation is the same for every tree
  const bool class_bagged = config.objective == std::string("binary") &&
      (config.pos_bagging_fraction < 1.0 || config.neg_bagging_fraction < 1.0);
  const bool bagged = config.bagging_freq == 1 && (config.bagging_fraction < 1.0 || class_bagged);
  if (!bagged && config.feature_fraction >= 1.0 && config.feature_fraction_bynode >= 1.0 &&
      config.feature_fraction_bylevel >= 1.0 && !config.extra_trees &&
      !(config.honest && !config.honest_fixed_separation) && config.split_axis != std::string("sparse_oblique")) {
    Log::Fatal("trees_per_gradient=%d would grow the same tree %d times: set feature_fraction < 1, "
               "bagging_freq=1 with bagging_fraction < 1, or extra_trees=true",
               config.trees_per_gradient, config.trees_per_gradient);
  }
}

void GBDT::CheckTreesPerGradientForTraining(const Config& config) const {
  CheckTreesPerGradient(config);
  if (config.trees_per_gradient > 1 && data_sample_strategy_ != nullptr && data_sample_strategy_->HasRowMult()) {
    Log::Fatal("trees_per_gradient > 1 is not supported with row_mult");
  }
  if (config.trees_per_gradient > 1 && !feature_view_datasets_.empty()) {
    Log::Fatal("trees_per_gradient > 1 is not supported with rotating feature views");
  }
}

void GBDT::CheckOOBEarlyStopping(const Config& config, const ObjectiveFunction* objective_function) const {
  if (config.oob_early_stopping_window <= 0) {
    return;
  }
  config.CheckOOBEarlyStopping();  // again: a C++ caller may have filled the Config itself
  // by name, not by NumPositiveData: a distributed worker may hold no positive row
  const bool class_bagged = !config.bagging_by_query && objective_function != nullptr &&
      std::string(objective_function->GetName()) == std::string("binary") &&
      (config.pos_bagging_fraction < 1.0 || config.neg_bagging_fraction < 1.0);
  if (config.bagging_freq <= 0 || (!class_bagged && config.bagging_fraction >= 1.0)) {
    Log::Fatal("oob_early_stopping_window > 0 needs rows left out of the trees: set bagging_freq > 0 and "
               "bagging_fraction < 1 (got bagging_freq=%d, bagging_fraction=%g)",
               config.bagging_freq, config.bagging_fraction);
  }
  if (class_bagged && Network::num_machines() > 1) {
    Log::Fatal("oob_early_stopping_window > 0 is not supported with pos_bagging_fraction / neg_bagging_fraction in "
               "distributed training: a machine without positive rows leaves none of its rows out");
  }
  if (class_bagged && (config.pos_bagging_fraction >= 1.0 || config.neg_bagging_fraction >= 1.0)) {
    Log::Fatal("oob_early_stopping_window > 0 needs left-out rows of both classes: set pos_bagging_fraction < 1 and "
               "neg_bagging_fraction < 1 (got %g and %g)", config.pos_bagging_fraction, config.neg_bagging_fraction);
  }
  if (objective_function == nullptr) {
    Log::Fatal("oob_early_stopping_window > 0 is not supported with a custom objective: its loss is not known");
  }
  PointwiseLoss loss;
  if (!objective_function->GetPointwiseLoss(&loss)) {
    Log::Fatal("oob_early_stopping_window > 0 is not supported with objective=%s: it has no loss per row and output",
               objective_function->GetName());
  }
  if (data_sample_strategy_ != nullptr && data_sample_strategy_->HasRowMult()) {
    Log::Fatal("oob_early_stopping_window > 0 is not supported with row_mult: the rows it masks would count as left out");
  }
}

void GBDT::ResetOOBEarlyStopping() {
  const bool was_enabled = oob_early_stopping_.enabled();
  oob_early_stopping_.Reset(config_->oob_early_stopping_window, num_tree_per_iteration_,
                            train_data_ != nullptr ? train_data_->field_version() : 0);
  if (!oob_early_stopping_.enabled()) {
#ifdef USE_CUDA
    cuda_oob_loss_.reset();
#endif  // USE_CUDA
    if (!was_enabled) {
      return;
    }
  }
  const bool skips_empty = !vector_leaf_mode_ && objective_function_ != nullptr && objective_function_->SkipEmptyClass();
  bool resumed = false;
  for (int k = 0; k < num_tree_per_iteration_; ++k) {
    const bool need_train = !skips_empty || objective_function_->ClassNeedTrain(k);
    resumed = resumed || (need_train && !class_need_train_[k]);
    class_need_train_[k] = need_train;
  }
  if (resumed) {
    InvalidateGradientBatch();  // it lacks the gradients of the targets that had stopped
  }
}

void GBDT::KeepStoppedTargets() {
  if (!oob_early_stopping_.enabled() || objective_function_ == nullptr) {
    return;
  }
  for (int k = 0; k < num_tree_per_iteration_; ++k) {
    if (oob_early_stopping_.stop_iterations()[k] > 0) {
      class_need_train_[k] = false;
    }
  }
}

void GBDT::RestoreOOBEarlyStopping(const OOBEarlyStopping& state) {
  oob_early_stopping_ = state;
  KeepStoppedTargets();
}

bool GBDT::IsTrainingFinished() const {
  return oob_early_stopping_.AllStopped();
}

void GBDT::FinishSkippedOutputs() {
  for (int k = 0; k < num_tree_per_iteration_; ++k) {
    if (!class_need_train_[k] && oob_early_stopping_.stop_iterations()[k] == 0) {
      oob_early_stopping_.Stop(k, GetCurrentIteration());
    }
  }
}

void GBDT::OOBLossBefore(const data_size_t* bag, data_size_t bag_cnt) {
  if (!oob_early_stopping_.enabled()) {
    return;
  }
  OOBLossInputs& in = oob_inputs_;
  in.targets.clear();
  for (int k = 0; k < num_tree_per_iteration_; ++k) {
    if (class_need_train_[k]) {
      in.targets.push_back(k);
    }
  }
  if (in.targets.empty()) {
    return;
  }
  if (!objective_function_->GetPointwiseLoss(&in.loss)) {
    Log::Fatal("oob_early_stopping_window > 0 is not supported with objective=%s", objective_function_->GetName());
  }
  in.num_data = num_data_;
  in.num_rows = bag == nullptr ? 0 : num_data_ - bag_cnt;
  in.rows = bag == nullptr ? nullptr : bag + bag_cnt;
  // class-wise bagging grows the trees on another class mix than the data: weigh the left-out rows back to it
  const bool class_bagged = !config_->bagging_by_query && objective_function_->NumPositiveData() > 0 &&
      (config_->pos_bagging_fraction < 1.0 || config_->neg_bagging_fraction < 1.0);
  auto odds = [](double fraction) { return fraction / (1.0 - fraction); };
  in.positive_factor = class_bagged ? odds(config_->pos_bagging_fraction) : 1.0;
  in.negative_factor = class_bagged ? odds(config_->neg_bagging_fraction) : 1.0;
  // a feature view stands in for the training data only to grow trees: the objective's labels and weights are not its
  const Metadata& metadata = (unviewed_train_data_ != nullptr ? unviewed_train_data_ : train_data_)->metadata();
  in.score = train_score_updater_->score();
#ifdef USE_CUDA
  if (boosting_on_gpu_) {
    in.label = metadata.cuda_metadata()->cuda_label();
    in.label_missing = metadata.cuda_metadata()->cuda_label_missing();
    in.weight = metadata.cuda_metadata()->cuda_weights();
    if (cuda_oob_loss_ == nullptr) {
      cuda_oob_loss_.reset(new CUDAOOBLoss());
    }
    cuda_oob_loss_->Launch(in, false);
    return;
  }
#endif  // USE_CUDA
  in.label = metadata.label();
  in.label_missing = metadata.label_missing();
  in.weight = metadata.weights();
  std::vector<double> weights;
  MeasureOOBLoss(in, &oob_loss_before_, &weights);
}

void GBDT::OOBLossAfter(bool dropped) {
  if (!oob_early_stopping_.enabled()) {
    return;
  }
  OOBLossInputs& in = oob_inputs_;
  FinishSkippedOutputs();
  if (in.targets.empty()) {
    return;
  }
  in.score = train_score_updater_->score();
  std::vector<double> loss_after;
  std::vector<double> weights;
#ifdef USE_CUDA
  if (boosting_on_gpu_) {
    // the trees may have been scored on other streams
    SynchronizeCUDADevice(__FILE__, __LINE__);
    cuda_oob_loss_->Launch(in, true);
    cuda_oob_loss_->Read(&oob_loss_before_, &loss_after, &weights);
  } else {
#endif  // USE_CUDA
    MeasureOOBLoss(in, &loss_after, &weights);
#ifdef USE_CUDA
  }
#endif  // USE_CUDA
  const size_t num_targets = in.targets.size();
  std::vector<double> sums(2 * num_targets);
  for (size_t i = 0; i < num_targets; ++i) {
    // of totals, so that nothing row-sized is kept: only improvements of rounding size (1e-15 of the loss) are lost
    sums[i] = dropped ? 0.0 : oob_loss_before_[i] - loss_after[i];
    sums[num_targets + i] = weights[i];
  }
  if (Network::num_machines() > 1) {
    sums = Network::GlobalSum(&sums);
  }
  bool any_stopped = false;
  for (size_t i = 0; i < num_targets; ++i) {
    const int target = in.targets[i];
    // false when the bag took every row (or every row with a label and nonzero weight)
    const bool measured = sums[num_targets + i] > 0.0;
    if (oob_early_stopping_.Add(target, GetCurrentIteration(), measured ? sums[i] / sums[num_targets + i] : 0.0,
                                measured)) {
      Log::Info("Output %d stopped at iteration %d: its last %d trees improved the out-of-bag loss by %g on average",
                target, GetCurrentIteration(), oob_early_stopping_.window(), oob_early_stopping_.WindowMean(target));
      class_need_train_[target] = false;
      any_stopped = true;
    }
  }
  if (any_stopped) {
#ifdef USE_CUDA
    // trees grown ahead hold the stopped targets too, and count them in the learner's tree counters
    DropGrownRounds();
#endif  // USE_CUDA
  }
}

void GBDT::RollbackOOBEarlyStopping() {
  if (!oob_early_stopping_.enabled()) {
    return;
  }
  const std::vector<int> resumed = oob_early_stopping_.Truncate(GetCurrentIteration());
  const bool skips_empty = objective_function_ != nullptr && objective_function_->SkipEmptyClass();
  for (const int target : resumed) {
    class_need_train_[target] = !skips_empty || objective_function_->ClassNeedTrain(target);
  }
}

void GBDT::Boosting() {
  Common::FunctionTimer fun_timer("GBDT::Boosting", global_timer);
  if (objective_function_ == nullptr) {
    Log::Fatal("No objective function provided");
  }
  // Guard against in-place Dataset metadata mutation (weights / eras changed between rounds).
  if (config_ != nullptr && config_->feature_neutral_lambda > 0.0 && train_data_ != nullptr &&
      (feature_neutralizer_ == nullptr ||
       !feature_neutralizer_->Matches(train_data_, *config_, boosting_on_gpu_))) {
    RefreshFeatureNeutralizer();
    const bool new_const_hess = GetIsConstHessian(objective_function_);
    if (new_const_hess != is_constant_hessian_) {
      is_constant_hessian_ = new_const_hess;
      if (tree_learner_ != nullptr) {
        tree_learner_->ResetIsConstantHessian(is_constant_hessian_);
      }
    }
  }
  if ((data_sample_strategy_ != nullptr &&
       (data_sample_strategy_->RowMultHasGt1() || data_sample_strategy_->IsHessianChange())) ||
      IsFeatureNeutralActive()) {
    objective_function_->InvalidateConstHessCache();
  }
  // stopped targets need no gradients. Set for every call: the objective may serve another booster too. Not with
  // langevin, which adds its noise to every plane and would pile it up in one that is not written anew
  objective_function_->SetActiveTargets(
      oob_early_stopping_.enabled() && !config_->langevin ? class_need_train_ : std::vector<bool>());
  // Keep row-count-derived objective state (e.g. is_unbalance) synced per booster (O(1) when unchanged).
  SyncObjectiveRowMult();
  // objective function will calculate gradients and hessians
  int64_t num_score = 0;
  const double* score_for_grad =
      (nesterov_use_lookahead_for_grad_ && nesterov_initialized_ && nesterov_g_train_ != nullptr)
          ? nesterov_g_train_->score()
          : GetTrainingScore(&num_score);
  if (config_->bagging_by_query && !in_refit_) {
    data_sample_strategy_->Bagging(
        iter_, tree_learner_.get(),
        gradients_pointer_ != nullptr ? gradients_pointer_ : gradients_.data(),
        hessians_pointer_ != nullptr ? hessians_pointer_ : hessians_.data());
    SyncBaggingToActiveFeatureView();
    objective_function_->
      GetGradientsWithSampledQueries(score_for_grad, data_sample_strategy_->num_sampled_queries(), data_sample_strategy_->sampled_query_indices(), gradients_pointer_, hessians_pointer_);
  } else {
    objective_function_->
      GetGradients(score_for_grad, gradients_pointer_, hessians_pointer_);
  }
  if (IsFeatureNeutralActive()) {
    #ifdef USE_CUDA
    if (boosting_on_gpu_) {
      feature_neutralizer_->ApplyCUDA(score_for_grad, gradients_pointer_, hessians_pointer_);
    } else {
    #endif  // USE_CUDA
      feature_neutralizer_->ApplyCPU(score_for_grad, gradients_pointer_, hessians_pointer_);
    #ifdef USE_CUDA
    }
    #endif  // USE_CUDA
    // Neutralization mutates hessians_pointer_ in place; invalidate any objective const-hessian
    // cache immediately so disabling neutralization on a later ResetConfig cannot reuse modified values.
    objective_function_->InvalidateConstHessCache();
  }
}

void GBDT::SetRowMult(const uint8_t* row_mult, data_size_t num_data) {
  if (train_data_ == nullptr || data_sample_strategy_ == nullptr || tree_learner_ == nullptr) {
    Log::Fatal("Cannot set row_mult on a Booster without training data");
  }
  if (row_mult != nullptr && num_data != num_data_) {
    Log::Fatal("row_mult length (%d) does not match training dataset size (%d)", num_data, num_data_);
  }
  if (vector_leaf_mode_) {
    Log::Fatal("row_mult is not supported with tree_mode=vector_leaf");
  }
  if (row_mult != nullptr && objective_function_ != nullptr &&
      std::string(objective_function_->GetName()) == std::string("survival_cox")) {
    Log::Fatal("row_mult is not supported with objective=survival_cox (partial-likelihood risk sets depend on active rows)");
  }
  if (row_mult != nullptr && objective_function_ != nullptr &&
      std::string(objective_function_->GetName()) == std::string("fairgbm")) {
    Log::Fatal("row_mult is not supported with objective=fairgbm (group fairness dual rates depend on active rows); "
               "use Dataset.subset(...) or Dataset weights instead");
  }
  if (row_mult != nullptr && objective_function_ != nullptr &&
      (std::string(objective_function_->GetName()) == std::string("era_corr") ||
       std::string(objective_function_->GetName()) == std::string("era_sharpe"))) {
    Log::Fatal("row_mult is not supported with objective=%s (per-era correlation/Sharpe depend on active rows); "
               "use Dataset.subset(...) or Dataset weights instead",
               objective_function_->GetName());
  }
  if (row_mult != nullptr && objective_function_ != nullptr &&
      std::string(objective_function_->GetName()) == std::string("ordinal_cdf")) {
    Log::Fatal("row_mult is not supported with objective=ordinal_cdf (its thresholds and interval widths come from the "
               "labels of all rows); use Dataset.subset(...) or Dataset weights instead");
  }
  if (row_mult != nullptr && config_ != nullptr && config_->feature_neutral_lambda > 0.0) {
    Log::Fatal("row_mult is not supported with feature_neutral_lambda > 0 (feature exposure projection depends on active rows); "
               "use Dataset.subset(...) or Dataset weights instead");
  }
  if (row_mult != nullptr && config_ != nullptr && config_->pgbm_leaf_variance) {
    Log::Fatal("row_mult is not supported with pgbm_leaf_variance=true (row multiplicities distort leaf variance); "
               "use Dataset weights instead");
  }
  if (row_mult != nullptr && objective_function_ != nullptr && objective_function_->IsRenewTreeOutput()) {
    bool has_gt1 = false;
    InspectRowMultCPU(row_mult, num_data, nullptr, nullptr, &has_gt1);
    if (has_gt1) {
      Log::Fatal("row_mult entries > 1 are not supported for objective '%s' (leaf outputs are renewed "
                 "from unweighted residuals); use {0, 1} masks or Dataset weights instead",
                 objective_function_->GetName());
    }
  }
  #ifdef USE_CUDA
  multiclass_trainer_.reset();
  #endif  // USE_CUDA
  if (row_mult != nullptr && config_ != nullptr && config_->trees_per_gradient > 1) {
    Log::Fatal("trees_per_gradient > 1 is not supported with row_mult");
  }
  if (row_mult != nullptr && oob_early_stopping_.enabled()) {
    Log::Fatal("row_mult is not supported with oob_early_stopping_window > 0: the rows it masks would count as left out");
  }
  InvalidateGradientBatch();
#ifdef USE_CUDA
  std::unique_ptr<ScopedGBDTCUDADeviceGuard> cuda_guard;
  if (config_ != nullptr && config_->device_type == std::string("cuda")) {
    cuda_guard.reset(new ScopedGBDTCUDADeviceGuard(cuda_device_id_));
  }
#endif  // USE_CUDA
  const uint8_t* prev_rm = data_sample_strategy_->host_row_mult();
  const bool mask_changed =
      ((prev_rm == nullptr) != (row_mult == nullptr)) ||
      (row_mult != nullptr && num_data > 0 &&
       std::memcmp(prev_rm, row_mult, static_cast<size_t>(num_data)) != 0);
  const bool active_set_changed = RowMultActiveSetChanged(prev_rm, row_mult, num_data_);
  data_sample_strategy_->SetRowMult(row_mult, num_data);
  if (mask_changed) {
    row_mult_version_ = (row_mult != nullptr) ? NextRowMultVersion() : 0;
  } else if (row_mult != nullptr && Network::num_machines() > 1) {
    // Distributed workers may change masks on a subset of shards (every worker must still pass
    // a mask or none in lockstep); advance the local version so all workers join GlobalSum.
    row_mult_version_ = NextRowMultVersion();
  }
  if (active_set_changed) {
    divergence_grad_floor_ = 0.0;
  }
  if (objective_function_ != nullptr) {
    // Changing or clearing row_mult after in-place multiplicity scaling must invalidate any
    // cached constant-hessian buffer so the next Boosting() restores unit hessians, and
    // update row-count-derived objective state (e.g. is_unbalance class weights).
    objective_function_->InvalidateConstHessCache();
    SyncObjectiveRowMult();
  }
  if (!vector_leaf_mode_ && objective_function_ != nullptr && objective_function_->SkipEmptyClass()) {
    CHECK_EQ(num_tree_per_iteration_, num_class_);
    const uint8_t* eff_mult = data_sample_strategy_->host_row_mult();
    for (int i = 0; i < num_class_; ++i) {
      class_need_train_[i] = objective_function_->ClassNeedTrainWithRowMult(i, eff_mult);
    }
    KeepStoppedTargets();
  }
  const uint8_t* eff_mult_for_quant = data_sample_strategy_->host_row_mult();
  tree_learner_->SetQuantRareClassRowMult(eff_mult_for_quant, eff_mult_for_quant != nullptr ? num_data_ : 0);
  for (auto& view_learner : feature_view_learners_) {
    if (view_learner != nullptr) {
      view_learner->SetQuantRareClassRowMult(eff_mult_for_quant, eff_mult_for_quant != nullptr ? num_data_ : 0);
    }
  }
  const bool new_const_hess = GetIsConstHessian(objective_function_);
  if (new_const_hess != is_constant_hessian_) {
#ifdef USE_METAL
    StopMetalRounds();
#endif  // USE_METAL
    is_constant_hessian_ = new_const_hess;
    tree_learner_->ResetIsConstantHessian(is_constant_hessian_);
    for (auto& view_learner : feature_view_learners_) {
      if (view_learner != nullptr) {
        view_learner->ResetIsConstantHessian(is_constant_hessian_);
      }
    }
#ifdef USE_METAL
    metal_multiclass_trainer_.reset();
#endif
  } else if (config_ != nullptr && config_->use_quantized_grad) {
    tree_learner_->ResetIsConstantHessian(is_constant_hessian_);
    for (auto& view_learner : feature_view_learners_) {
      if (view_learner != nullptr) {
        view_learner->ResetIsConstantHessian(is_constant_hessian_);
      }
    }
  }
}

namespace {
std::unique_ptr<Config> MakeFeatureViewConfig(const Config& base, size_t view_idx) {
  auto cfg = std::unique_ptr<Config>(new Config(base));
  if (view_idx > 0) {
    const uint32_t salt = static_cast<uint32_t>(view_idx) * 2654435761u;
    cfg->feature_fraction_seed = static_cast<int>(static_cast<uint32_t>(cfg->feature_fraction_seed) + salt);
    cfg->extra_seed = static_cast<int>(static_cast<uint32_t>(cfg->extra_seed) + salt);
    if (!base.honest_fixed_separation) {
      cfg->honest_seed = static_cast<int>(static_cast<uint32_t>(cfg->honest_seed) + salt);
    }
    cfg->sparse_oblique_seed = static_cast<int>(static_cast<uint32_t>(cfg->sparse_oblique_seed) + salt);
  }
  return cfg;
}
}  // namespace

const Dataset* GBDT::FeatureViewForIteration(int iter_idx) const {
  if (iter_idx < 0) {
    return train_data_;
  }
  if (static_cast<size_t>(iter_idx) < iter_birth_views_.size()) {
    const Dataset* birth = iter_birth_views_[static_cast<size_t>(iter_idx)];
    if (birth == nullptr || birth == train_data_) {
      return train_data_;
    }
    if (std::find(feature_view_datasets_.begin(), feature_view_datasets_.end(), birth) !=
        feature_view_datasets_.end()) {
      return birth;
    }
    Log::Fatal("Cannot re-score iteration %d because its rotating feature view was detached or replaced.", iter_idx);
  }
  if (feature_view_datasets_.empty()) {
    return train_data_;
  }
  return feature_view_datasets_[static_cast<size_t>(iter_idx) % feature_view_datasets_.size()];
}

void GBDT::SetFeatureViews(const std::vector<const Dataset*>& views) {
  if (views.empty()) {
    // Sync any pending bag indices onto the base tree_learner_ before clearing views
    // (protects bagging_freq > 1 when the last re-bag happened on a non-zero view).
    SyncBaggingToActiveFeatureView();
    feature_view_datasets_.clear();
    feature_view_learners_.clear();
    feature_view_configs_.clear();
    if (data_sample_strategy_ != nullptr) {
      data_sample_strategy_->SetDisableSubsetBagging(false);
    }
    return;
  }
  if (config_ != nullptr && config_->feature_neutral_lambda > 0.0) {
    Log::Fatal("Rotating feature_views cannot be combined with feature_neutral_lambda > 0.");
  }
  if (train_data_ == nullptr || config_ == nullptr || tree_learner_ == nullptr) {
    Log::Fatal("Cannot set feature views on a Booster without training data");
  }
  if (config_->trees_per_gradient > 1) {
    Log::Fatal("feature_views is not supported with trees_per_gradient > 1");
  }
  if (Network::num_machines() > 1) {
    Log::Fatal("feature_views is not supported with distributed multi-machine training");
  }
  for (size_t i = 0; i < views.size(); ++i) {
    const Dataset* ds = views[i];
    if (ds == nullptr) {
      Log::Fatal("feature_views[%zu] is null", i);
    }
    if (ds->num_data() != num_data_) {
      Log::Fatal("feature_views[%zu] row count (%d) does not match training dataset (%d)",
                 i, ds->num_data(), num_data_);
    }
#ifdef USE_CUDA
    if (config_->device_type == std::string("cuda") && ds->device_type() != std::string("cuda")) {
      Log::Fatal("feature_views[%zu] was not constructed for CUDA (device_type='%s'); pass device_type='cuda' when constructing view Datasets.",
                 i, ds->device_type().c_str());
    }
#endif  // USE_CUDA
    if (ds != train_data_ && !train_data_->CheckAlign(*ds)) {
      Log::Fatal("feature_views[%zu] has incompatible bin mappers with the training dataset; "
                 "construct every view Dataset with reference=views[0]",
                 i);
    }
  }

  std::vector<std::unique_ptr<Config>> new_configs;
  std::vector<std::unique_ptr<TreeLearner>> new_learners;
  new_configs.reserve(views.size());
  new_learners.reserve(views.size());
  for (size_t i = 0; i < views.size(); ++i) {
    const Dataset* ds = views[i];
    if (ds == train_data_) {
      new_configs.push_back(nullptr);
      new_learners.push_back(nullptr);
    } else {
      auto view_cfg = MakeFeatureViewConfig(*config_, i);
      auto learner = std::unique_ptr<TreeLearner>(TreeLearner::CreateTreeLearner(
          view_cfg->tree_learner, view_cfg->device_type, view_cfg.get(), boosting_on_gpu_));
      // before Init, which sizes the planes and the quantizer by the labels that are missing
      learner->SetLabelMetadata(&train_data_->metadata());
      if (data_sample_strategy_ != nullptr && data_sample_strategy_->host_row_mult() != nullptr) {
        learner->SetQuantRareClassRowMult(data_sample_strategy_->host_row_mult(), num_data_);
      }
      learner->Init(ds, is_constant_hessian_);
      learner->SetForcedSplit(forced_splits_json_.is_null() ? nullptr : &forced_splits_json_);
      if (!allowed_raw_mask_.empty()) {
        learner->SetAllowedFeatures(allowed_raw_mask_);
      }
      new_configs.push_back(std::move(view_cfg));
      new_learners.push_back(std::move(learner));
    }
  }

#ifdef USE_CUDA
  multiclass_trainer_.reset();
  ReleaseGrowthSlots();
#endif  // USE_CUDA
  InvalidateGradientBatch();
  if (ridge_free_configs_.count(tree_learner_.get()) > 0) {
    tree_learner_->ResetConfig(config_.get());
  }
  ridge_free_configs_.clear();
  feature_view_datasets_ = views;
  feature_view_learners_.clear();
  feature_view_configs_ = std::move(new_configs);
  feature_view_learners_ = std::move(new_learners);
  if (data_sample_strategy_ != nullptr) {
    // Detach any active subset dataset from tree_learner_ BEFORE freeing tmp_subset_
    // so an immediate ResetConfig cannot dereference freed subset memory.
    if (data_sample_strategy_->is_use_subset() && tree_learner_ != nullptr) {
      tree_learner_->SetBaggingData(nullptr, nullptr, num_data_);
    }
    data_sample_strategy_->SetDisableSubsetBagging(true);
  }
  SyncCEGBUsedFeaturesFromModels(false);
}

GBDT::ScopedFirstIterRollbackGuard::~ScopedFirstIterRollbackGuard() {
  if (!armed || owner == nullptr) {
    return;
  }
  try {
#ifdef USE_CUDA
    if (owner->multiclass_trainer_ != nullptr) {
      owner->multiclass_trainer_.reset();
    }
#endif  // USE_CUDA
    while (!owner->models_.empty()) {
      owner->PopModelTree();
    }
    owner->InvalidateFlatForest();
    if (owner->train_score_updater_ != nullptr) {
      owner->train_score_updater_->ResetToInitScore();
    }
    for (auto& score_updater : owner->valid_score_updater_) {
      if (score_updater != nullptr) {
        score_updater->ResetToInitScore();
      }
    }
    owner->boost_from_average_bias_.clear();
    owner->InvalidateGradientBatch();
    owner->pgbm_init_var_ = 0.0;
    if (nesterov_was_uninitialized && owner->nesterov_initialized_) {
      owner->ResetNesterovState();
    }
    if (owner->objective_function_ != nullptr) {
      owner->objective_function_->OnDiscardIter();
    }
    if (owner->data_sample_strategy_ != nullptr) {
      owner->data_sample_strategy_->ResetAfterFailedFirstIter();
    }
    if (owner->tree_learner_ != nullptr) {
      owner->tree_learner_->ResetAfterFailedFirstIter();
    }
    for (auto& vl : owner->feature_view_learners_) {
      if (vl != nullptr) {
        vl->ResetAfterFailedFirstIter();
      }
    }
    owner->OnFirstIterRollback();
  } catch (const std::exception& e) {
    // Destructor may run during stack unwinding; never propagate from cleanup.
    Log::Warning("Failed to complete first-iteration rollback cleanly: %s", e.what());
  } catch (...) {
    Log::Warning("Failed to complete first-iteration rollback cleanly (unknown exception).");
  }
}

void GBDT::ScopedFirstIterRollbackGuard::Arm() {
  if (!armed && owner != nullptr && owner->models_.empty()) {
    armed = true;
    nesterov_was_uninitialized = !owner->nesterov_initialized_;
  }
}

GBDT::ScopedFeatureViewGuard::ScopedFeatureViewGuard(GBDT* gbdt, int iter) : owner(gbdt) {
  if (owner == nullptr || owner->feature_view_datasets_.empty()) {
    return;
  }
  const size_t n_views = owner->feature_view_datasets_.size();
  view_idx = static_cast<size_t>(std::max(0, iter)) % n_views;
  const Dataset* target_ds = owner->feature_view_datasets_[view_idx];
  if (target_ds == nullptr || target_ds == owner->train_data_) {
    sync_cegb_on_exit = !owner->feature_view_learners_.empty();
    return;
  }
  if (target_ds->num_data() != owner->num_data_ ||
      target_ds->num_features() != owner->train_data_->num_features() ||
      target_ds->num_total_features() != owner->train_data_->num_total_features()) {
    Log::Fatal("feature_views[%zu] was mutated after attachment (rows/features no longer match train_data).",
               view_idx);
  }
  active = true;
  orig_train_data = owner->train_data_;
  owner->unviewed_train_data_ = orig_train_data;
  owner->train_data_ = target_ds;
  if (owner->train_score_updater_ != nullptr) {
    owner->train_score_updater_->SetData(target_ds);
  }
  if (view_idx < owner->feature_view_learners_.size() &&
      owner->feature_view_learners_[view_idx] != nullptr) {
    std::swap(owner->tree_learner_, owner->feature_view_learners_[view_idx]);
    swapped_learner = true;
    // the gradients come from the labels of the training data, not from those of the view
    owner->tree_learner_->SetLabelMetadata(&orig_train_data->metadata());
  }
}

GBDT::ScopedFeatureViewGuard::~ScopedFeatureViewGuard() {
  if (owner == nullptr) {
    return;
  }
  if (!active) {
    if (sync_cegb_on_exit) {
      owner->SyncCEGBUsedFeaturesFromModels(false);
    }
    return;
  }
  if (swapped_learner && view_idx < owner->feature_view_learners_.size()) {
    std::swap(owner->tree_learner_, owner->feature_view_learners_[view_idx]);
    owner->SyncCEGBUsedFeaturesFromModels(false);
  }
  owner->train_data_ = orig_train_data;
  owner->unviewed_train_data_ = nullptr;
  if (owner->train_score_updater_ != nullptr) {
    owner->train_score_updater_->SetData(orig_train_data);
  }
}

void GBDT::SyncBaggingToActiveFeatureView() {
  if (feature_view_datasets_.empty() || data_sample_strategy_ == nullptr ||
      tree_learner_ == nullptr || config_ == nullptr) {
    return;
  }
  if (config_->data_sample_strategy != std::string("bagging")) {
    return;
  }
  HandBagToTreeLearner();
}

void GBDT::HandBagToTreeLearner() {
  const data_size_t bag_cnt = data_sample_strategy_->bag_data_cnt();
  // Without a drawn bag (a Booster that is refitted before it trains) the device buffer holds uninitialized memory, and
  // the CUDA learner would use its contents as row indices.
  if (bag_cnt >= num_data_ || !data_sample_strategy_->HasDrawnBag()) {
    tree_learner_->SetBaggingData(nullptr, nullptr, num_data_);
    return;
  }
  CHECK(!data_sample_strategy_->is_use_subset());
#ifdef USE_CUDA
  if (config_->device_type == std::string("cuda")) {
    if (data_sample_strategy_->cuda_bag_data_indices().Size() >= static_cast<size_t>(bag_cnt)) {
      tree_learner_->SetBaggingData(nullptr, data_sample_strategy_->cuda_bag_data_indices().RawData(), bag_cnt);
    }
    return;
  }
#endif  // USE_CUDA
  if (data_sample_strategy_->bag_data_indices().size() >= static_cast<size_t>(bag_cnt)) {
    tree_learner_->SetBaggingData(nullptr, data_sample_strategy_->bag_data_indices().data(), bag_cnt);
  }
}

void GBDT::ApplyRowMultToGradients(score_t* gradients, score_t* hessians, bool current_bag) {
  if (data_sample_strategy_ == nullptr || !data_sample_strategy_->HasRowMult()) {
    return;
  }
  if (current_bag && data_sample_strategy_->bag_data_cnt() <= 0) {
    return;
  }
  const int num_planes = NumOutputPerIteration();
  const data_size_t first_active =
      current_bag ? data_sample_strategy_->effective_first_active() : data_sample_strategy_->first_active();
  #ifdef USE_CUDA
  if (boosting_on_gpu_) {
    CUDAApplyRowMultToGradHess(current_bag ? data_sample_strategy_->effective_cuda_row_mult()
                                           : data_sample_strategy_->cuda_row_mult(), num_data_,
                               first_active, num_planes, gradients, hessians,
                               &cuda_row_mult_fill_scratch_);
    return;
  }
  #endif  // USE_CUDA
  ApplyRowMultToGradHessCPU(current_bag ? data_sample_strategy_->effective_host_row_mult()
                                        : data_sample_strategy_->host_row_mult(), num_data_,
                            first_active, num_planes, gradients, hessians);
}

void GBDT::ValidateModelShrinkPreconditions(const Config& cfg) const {
  if (cfg.model_shrink_rate <= 0.0) {
    return;
  }
  if (objective_function_ == nullptr) {
    Log::Fatal("model_shrink_rate > 0 is not supported with custom objectives (objective=none)");
  }
  if (num_init_iteration_ > 0) {
    Log::Fatal("model_shrink_rate > 0 is not supported with continued training / init_model");
  }
  if (train_score_updater_ != nullptr && train_score_updater_->has_init_score()) {
    Log::Fatal("model_shrink_rate > 0 is not supported with external init_score");
  }
  for (const auto& valid_updater : valid_score_updater_) {
    if (valid_updater != nullptr && valid_updater->has_init_score()) {
      Log::Fatal("model_shrink_rate > 0 is not supported with validation init_score");
    }
  }
}

void GBDT::ApplyLangevinNoise(score_t* gradients) {
  if (config_ == nullptr || !config_->langevin || num_data_ <= 0) {
    return;
  }
  const double noise_std = std::sqrt(2.0 / (config_->learning_rate * config_->diffusion_temperature));
  const int num_planes = NumOutputPerIteration();
  #ifdef USE_CUDA
  if (boosting_on_gpu_) {
    const label_t* cuda_w =
        (train_data_ != nullptr && train_data_->metadata().cuda_metadata() != nullptr)
            ? train_data_->metadata().cuda_metadata()->cuda_weights()
            : nullptr;
    CUDALangevinAddNoise(num_data_, num_planes, noise_std, iter_, config_->seed, cuda_w, gradients);
    return;
  }
  #endif  // USE_CUDA
  const label_t* host_w = (train_data_ != nullptr) ? train_data_->metadata().weights() : nullptr;
  const uint32_t u_seed = static_cast<uint32_t>(config_->seed);
  const uint32_t u_iter = static_cast<uint32_t>(iter_);
  const int64_t total = static_cast<int64_t>(num_data_) * static_cast<int64_t>(num_planes);
  #ifdef USE_METAL
  if (config_->device_type == std::string("metal") &&
      metal::MetalLangevinAddNoise(num_data_, num_planes, noise_std, iter_, u_seed, host_w, gradients)) {
    return;
  }
  #endif  // USE_METAL
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int64_t idx = 0; idx < total; ++idx) {
    const int plane = static_cast<int>(idx / num_data_);
    const data_size_t row = static_cast<data_size_t>(idx - static_cast<int64_t>(plane) * num_data_);
    if (host_w != nullptr && host_w[row] == static_cast<label_t>(0.0)) {
      continue;
    }
    const RowMultU32x4 rand = RowMultPhilox10Host(
        {static_cast<uint32_t>(row), u_iter, static_cast<uint32_t>(plane), 0x4C414E47u},
        u_seed, 0x9E3779B9u);
    const double u1 = (static_cast<double>(rand.x >> 8) + 0.5) * 5.9604644775390625e-08;
    const double u2 = static_cast<double>(rand.y >> 8) * 5.9604644775390625e-08;
    const double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
    gradients[idx] += static_cast<score_t>(noise_std * z);
  }
}

namespace {

}  // namespace

void GBDT::RestoreVectorLeafLazyBias(Tree* tree, double ratio) const {
  if (boost_from_average_bias_.size() != static_cast<size_t>(leaf_value_dim_)) {
    return;
  }
  std::vector<double> delta(static_cast<size_t>(leaf_value_dim_), 0.0);
  bool any = false;
  for (int k = 0; k < leaf_value_dim_; ++k) {
    const double bias = boost_from_average_bias_[static_cast<size_t>(k)];
    if (std::fabs(bias) > kEpsilon) {
      delta[static_cast<size_t>(k)] = bias * (1.0 - ratio);
      any = true;
    }
  }
  if (any) {
    tree->AddBiasVec(delta);
  }
}

void GBDT::FlushLazyShrinkage() const {
  if (!has_pending_lazy_shrink_.load(std::memory_order_acquire)) {
    return;
  }
  MaterializeTreeScales();
}

void GBDT::MaterializeTreeScales() const {
  std::lock_guard<std::mutex> lock(instance_mutex_);
  if (!has_pending_lazy_shrink_.load(std::memory_order_relaxed)) {
    return;
  }
  const size_t n_models = models_.size();
  CHECK_EQ(tree_birth_log_scale_.size(), n_models);
  CHECK_EQ(tree_materialized_scale_.size(), n_models);
  const int num_outputs = NumOutputPerIteration();
  #ifdef USE_CUDA
  bool has_cuda_tree = false;
  for (size_t i = 0; i < n_models; ++i) {
    if (models_[i]->is_cuda_tree()) {
      has_cuda_tree = true;
      break;
    }
  }
  std::unique_ptr<ScopedGBDTCUDADeviceGuard> cuda_guard;
  if (has_cuda_tree) {
    cuda_guard.reset(new ScopedGBDTCUDADeviceGuard(cuda_device_id_));
  }
  #endif  // USE_CUDA
  std::vector<double> desired_nesterov_w;
  const bool has_nesterov_weights = ComputeDesiredNesterovWeights(n_models, &desired_nesterov_w);
  for (size_t i = 0; i < n_models; ++i) {
    double desired_scale = 1.0;
    const double log_ratio = lazy_log_scale_ - tree_birth_log_scale_[i];
    if (log_ratio != 0.0) {
      if (log_ratio > 709.0) {
        Log::Fatal("Lazy model_shrink_rate materialization overflow (log_ratio=%g).", log_ratio);
      }
      desired_scale *= std::exp(log_ratio);
    }
    if (has_nesterov_weights && i < desired_nesterov_w.size()) {
      desired_scale *= desired_nesterov_w[i];
    }
    const double cur_scale = tree_materialized_scale_[i];
    if (std::fabs(desired_scale - cur_scale) > 1e-15 * std::max(1.0, std::fabs(desired_scale))) {
      const bool has_snap = (i < tree_unscaled_snapshots_.size() && tree_unscaled_snapshots_[i] != nullptr);
      if (!has_snap) {
        if (tree_unscaled_snapshots_.size() < n_models) {
          tree_unscaled_snapshots_.resize(n_models);
        }
        tree_unscaled_snapshots_[i].reset(new Tree::LeafScaleSnapshot(models_[i]->CaptureScaleSnapshot()));
      } else {
        models_[i]->RestoreScaleSnapshot(*tree_unscaled_snapshots_[i]);
      }
      if (std::fabs(desired_scale - 1.0) > 1e-15) {
        models_[i]->Shrinkage(desired_scale);
        if (vector_leaf_mode_) {
          if (i == 0) {
            RestoreVectorLeafLazyBias(models_[i].get(), desired_scale);
          }
        } else if (i < static_cast<size_t>(num_outputs) &&
                   i < boost_from_average_bias_.size()) {
          const double bias = boost_from_average_bias_[i];
          if (std::fabs(bias) > kEpsilon) {
            models_[i]->AddBias(bias * (1.0 - desired_scale));
          }
        }
      }
      tree_materialized_scale_[i] = desired_scale;
    }
    if (nesterov_initialized_ && i >= nesterov_start_model_idx_ &&
        i < nesterov_tree_applied_w_.size() && i < desired_nesterov_w.size()) {
      nesterov_tree_applied_w_[i] = desired_nesterov_w[i];
    }
  }
  #ifdef USE_CUDA
  if (has_cuda_tree) {
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }
  #endif  // USE_CUDA
  has_pending_lazy_shrink_.store(false, std::memory_order_release);
}

std::unique_ptr<ScoreUpdater> GBDT::CreateScoreUpdater(const Dataset* data, bool on_cuda) const {
  #ifdef USE_CUDA
  if (config_ != nullptr && config_->device_type == std::string("cuda")) {
    return std::unique_ptr<ScoreUpdater>(new CUDAScoreUpdater(data, NumOutputPerIteration(), on_cuda));
  }
  #else
  (void)on_cuda;
  #endif  // USE_CUDA
  return std::unique_ptr<ScoreUpdater>(new ScoreUpdater(data, NumOutputPerIteration()));
}

void GBDT::InitNesterovBuffers() {
  // Materialize any pending model_shrink_rate factors before switching into Nesterov tracking.
  FlushLazyShrinkage();
  nesterov_f0_train_ = CreateScoreUpdater(train_data_, boosting_on_gpu_);
  nesterov_g_train_ = CreateScoreUpdater(train_data_, boosting_on_gpu_);
  nesterov_f_prev_train_ = CreateScoreUpdater(train_data_, boosting_on_gpu_);
  // Invariant: f_t = f0 + sum_{i >= nesterov_start_model_idx_} models_[i].
  // When models_.empty(), models_[0..num_outputs-1] will carry boost_from_average_bias_ in their
  // leaves, so f0 must hold ONLY metadata init_score (already set by CreateScoreUpdater), while
  // g and f_prev start at the post-BoostFromAverage train_score_updater_.
  if (!models_.empty()) {
    nesterov_f0_train_->CopyFrom(*train_score_updater_);
  }
  nesterov_g_train_->CopyFrom(*train_score_updater_);
  nesterov_f_prev_train_->CopyFrom(*train_score_updater_);

  const bool valid_on_cuda = objective_function_ != nullptr && objective_function_->IsCUDAObjective();
  nesterov_f0_valid_.clear();
  nesterov_g_valid_.clear();
  nesterov_f_prev_valid_.clear();
  nesterov_f0_valid_.reserve(valid_score_updater_.size());
  nesterov_g_valid_.reserve(valid_score_updater_.size());
  nesterov_f_prev_valid_.reserve(valid_score_updater_.size());
  for (const auto& valid_updater : valid_score_updater_) {
    auto f0_val = CreateScoreUpdater(valid_updater->data(), valid_on_cuda);
    auto g_val = CreateScoreUpdater(valid_updater->data(), valid_on_cuda);
    auto f_prev_val = CreateScoreUpdater(valid_updater->data(), valid_on_cuda);
    if (!models_.empty()) {
      f0_val->CopyFrom(*valid_updater);
    }
    g_val->CopyFrom(*valid_updater);
    f_prev_val->CopyFrom(*valid_updater);
    nesterov_f0_valid_.push_back(std::move(f0_val));
    nesterov_g_valid_.push_back(std::move(g_val));
    nesterov_f_prev_valid_.push_back(std::move(f_prev_val));
  }

  nesterov_start_model_idx_ = models_.size();
  nesterov_k_ = 0;
  nesterov_iter_betas_.clear();
  nesterov_iter_ks_.clear();
  nesterov_tree_applied_w_.assign(models_.size(), 1.0);
  nesterov_tree_w_.assign(models_.size(), 1.0);
  nesterov_tree_v_.assign(models_.size(), 1.0);
  nesterov_initialized_ = true;
}

void GBDT::ClearActiveNesterovStateNoFlush() {
  nesterov_initialized_ = false;
  nesterov_use_lookahead_for_grad_ = false;
  nesterov_k_ = 0;
  nesterov_start_model_idx_ = models_.size();
  nesterov_iter_betas_.clear();
  nesterov_iter_ks_.clear();
  nesterov_tree_applied_w_.clear();
  nesterov_tree_w_.clear();
  nesterov_tree_v_.clear();
  nesterov_f0_train_.reset();
  nesterov_g_train_.reset();
  nesterov_f_prev_train_.reset();
  nesterov_f0_valid_.clear();
  nesterov_g_valid_.clear();
  nesterov_f_prev_valid_.clear();
  nesterov_raw_grad_host_.clear();
  #ifdef USE_CUDA
  nesterov_raw_grad_cuda_.Clear();
  #endif  // USE_CUDA
}

void GBDT::ResetNesterovState() {
  FlushLazyShrinkage();
  ClearActiveNesterovStateNoFlush();
}

void GBDT::ArchiveAndResetNesterovState() {
  FlushLazyShrinkage();
  if (nesterov_initialized_ && !nesterov_iter_betas_.empty() &&
      models_.size() > nesterov_start_model_idx_ &&
      nesterov_tree_applied_w_.size() == models_.size()) {
    CompletedNesterovPhase phase;
    phase.start_model_idx = nesterov_start_model_idx_;
    phase.end_model_idx = models_.size();
    phase.iter_betas = nesterov_iter_betas_;
    phase.iter_ks = nesterov_iter_ks_;
    phase.applied_w.assign(
        nesterov_tree_applied_w_.begin() + static_cast<ptrdiff_t>(nesterov_start_model_idx_),
        nesterov_tree_applied_w_.end());
    completed_nesterov_phases_.push_back(std::move(phase));
  }
  ClearActiveNesterovStateNoFlush();
}

bool GBDT::ComputeDesiredNesterovWeights(size_t end_model,
                                         std::vector<double>* out_target_w) const {
  const size_t n_models = models_.size();
  const size_t per_iter = static_cast<size_t>(num_tree_per_iteration_);
  CHECK_LE(end_model, n_models);
  out_target_w->assign(end_model, 1.0);
  if (end_model == 0 || per_iter == 0) {
    return false;
  }
  bool any_non_unit = false;
  // 1. Completed Nesterov phases.
  for (const auto& phase : completed_nesterov_phases_) {
    if (phase.start_model_idx >= end_model) {
      continue;
    }
    if (phase.end_model_idx <= end_model) {
      for (size_t idx = phase.start_model_idx; idx < phase.end_model_idx; ++idx) {
        const double w = phase.applied_w[idx - phase.start_model_idx];
        (*out_target_w)[idx] = w;
        if (w != 1.0) {
          any_non_unit = true;
        }
      }
    } else {
      const size_t end_nest_iters = (end_model - phase.start_model_idx) / per_iter;
      CHECK_LE(end_nest_iters, phase.iter_betas.size());
      double w_next = 1.0;
      for (size_t step = end_nest_iters; step-- > 0;) {
        const double w_cur =
            (step == end_nest_iters - 1) ? 1.0 : (1.0 + phase.iter_betas[step] * w_next);
        w_next = w_cur;
        const size_t base = phase.start_model_idx + step * per_iter;
        for (size_t c = 0; c < per_iter && base + c < end_model; ++c) {
          const size_t idx = base + c;
          (*out_target_w)[idx] = w_cur;
          if (w_cur != 1.0) {
            any_non_unit = true;
          }
        }
      }
    }
  }
  // 2. Active Nesterov phase.
  if (nesterov_initialized_ && !nesterov_iter_betas_.empty()) {
    RecomputeNesterovTreeWeights();
  }
  const bool has_active_nesterov =
      nesterov_initialized_ && !nesterov_iter_betas_.empty() &&
      nesterov_tree_w_.size() == n_models;
  if (has_active_nesterov && end_model > nesterov_start_model_idx_) {
    if (end_model == n_models) {
      for (size_t idx = nesterov_start_model_idx_; idx < end_model; ++idx) {
        const double w = nesterov_tree_w_[idx];
        (*out_target_w)[idx] = w;
        if (w != 1.0) {
          any_non_unit = true;
        }
      }
    } else {
      const size_t end_nest_iters = (end_model - nesterov_start_model_idx_) / per_iter;
      CHECK_LE(end_nest_iters, nesterov_iter_betas_.size());
      double w_next = 1.0;
      for (size_t step = end_nest_iters; step-- > 0;) {
        const double w_cur =
            (step == end_nest_iters - 1) ? 1.0 : (1.0 + nesterov_iter_betas_[step] * w_next);
        w_next = w_cur;
        const size_t base = nesterov_start_model_idx_ + step * per_iter;
        for (size_t c = 0; c < per_iter && base + c < end_model; ++c) {
          const size_t idx = base + c;
          (*out_target_w)[idx] = w_cur;
          if (w_cur != 1.0) {
            any_non_unit = true;
          }
        }
      }
    }
  }
  return any_non_unit;
}

void GBDT::RebuildNesterovBaselineBuffers() {
  if (train_data_ == nullptr) {
    return;
  }
  #ifdef USE_CUDA
  std::unique_ptr<ScopedGBDTCUDADeviceGuard> cuda_guard;
  if (config_ != nullptr && config_->device_type == std::string("cuda")) {
    cuda_guard.reset(new ScopedGBDTCUDADeviceGuard(cuda_device_id_));
    RestoreTrainOriginalColumnView();
  }
  #endif  // USE_CUDA
  const size_t per_iter = static_cast<size_t>(num_tree_per_iteration_);
  const size_t init_start = static_cast<size_t>(num_init_iteration_) * per_iter;
  const int init_start_iter = init_iterations_need_scoring_ ? 0 : num_init_iteration_;
  const int nesterov_start_iter = std::min(
      static_cast<int>(nesterov_start_model_idx_ / per_iter),
      static_cast<int>(models_.size() / per_iter));
  nesterov_f0_train_ = CreateScoreUpdater(train_data_, boosting_on_gpu_);
  nesterov_g_train_ = CreateScoreUpdater(train_data_, boosting_on_gpu_);
  nesterov_f_prev_train_ = CreateScoreUpdater(train_data_, boosting_on_gpu_);
  if (refitted_dropped_init_score_) {
    nesterov_f0_train_->ZeroScores();
  }
  const Dataset* orig_train_data = nesterov_f0_train_->data();
  if (init_start_iter < num_init_iteration_) {
    const int init_end_iter = std::min(num_init_iteration_, nesterov_start_iter);
    AddModelScoresToUpdater(nesterov_f0_train_.get(), orig_train_data, init_start_iter, init_end_iter);
  }
  for (size_t i = init_start; i < nesterov_start_model_idx_ && i < models_.size(); ++i) {
    const int birth_iter = static_cast<int>(i / per_iter) - num_init_iteration_;
    const Dataset* birth_view = FeatureViewForIteration(birth_iter);
    if (birth_view != orig_train_data) {
      nesterov_f0_train_->SetData(birth_view);
    }
    nesterov_f0_train_->AddScore(models_[i].get(), static_cast<int>(i % per_iter));
    if (birth_view != orig_train_data) {
      nesterov_f0_train_->SetData(orig_train_data);
    }
  }
  const bool valid_on_cuda = objective_function_ != nullptr && objective_function_->IsCUDAObjective();
  nesterov_f0_valid_.clear();
  nesterov_g_valid_.clear();
  nesterov_f_prev_valid_.clear();
  nesterov_f0_valid_.reserve(valid_score_updater_.size());
  nesterov_g_valid_.reserve(valid_score_updater_.size());
  nesterov_f_prev_valid_.reserve(valid_score_updater_.size());
  for (const auto& valid_updater : valid_score_updater_) {
    auto f0_val = CreateScoreUpdater(valid_updater->data(), valid_on_cuda);
    auto g_val = CreateScoreUpdater(valid_updater->data(), valid_on_cuda);
    auto f_prev_val = CreateScoreUpdater(valid_updater->data(), valid_on_cuda);
    if (refitted_dropped_init_score_) {
      f0_val->ZeroScores();
    }
    AddModelScoresToUpdater(f0_val.get(), valid_updater->data(), init_start_iter, nesterov_start_iter);
    nesterov_f0_valid_.push_back(std::move(f0_val));
    nesterov_g_valid_.push_back(std::move(g_val));
    nesterov_f_prev_valid_.push_back(std::move(f_prev_val));
  }
}

void GBDT::RecomputeNesterovTreeWeights() const {
  const size_t n_models = models_.size();
  const size_t per_iter = static_cast<size_t>(num_tree_per_iteration_);
  CHECK_GE(n_models, nesterov_start_model_idx_);
  const size_t n_nesterov_iters = nesterov_iter_betas_.size();
  CHECK_EQ(nesterov_start_model_idx_ + n_nesterov_iters * per_iter, n_models);
  nesterov_tree_w_.resize(n_models, 1.0);
  nesterov_tree_v_.resize(n_models, 1.0);
  for (size_t i = 0; i < nesterov_start_model_idx_; ++i) {
    nesterov_tree_w_[i] = 1.0;
    nesterov_tree_v_[i] = 1.0;
  }
  if (n_nesterov_iters == 0) {
    return;
  }
  // Exact backward recurrence:
  //   w[M-1] = 1.0,  w[s] = 1.0 + beta[s] * w[s+1]
  //   v[M-1] = 1.0 + beta[M-1],  v[s] = 1.0 + beta[s] * v[s+1]
  double w_next = 1.0;
  double v_next = 1.0 + nesterov_iter_betas_[n_nesterov_iters - 1];
  for (size_t step = n_nesterov_iters; step-- > 0;) {
    const double w_cur = (step == n_nesterov_iters - 1) ? 1.0 : (1.0 + nesterov_iter_betas_[step] * w_next);
    const double v_cur =
        (step == n_nesterov_iters - 1) ? (1.0 + nesterov_iter_betas_[step]) : (1.0 + nesterov_iter_betas_[step] * v_next);
    w_next = w_cur;
    v_next = v_cur;
    const size_t base = nesterov_start_model_idx_ + step * per_iter;
    for (size_t c = 0; c < per_iter; ++c) {
      nesterov_tree_w_[base + c] = w_cur;
      nesterov_tree_v_[base + c] = v_cur;
    }
  }
}

void GBDT::RescoreNesterovAfterRollback() {
  has_pending_lazy_shrink_.store(true, std::memory_order_release);
  FlushLazyShrinkage();
  #ifdef USE_CUDA
  std::unique_ptr<ScopedGBDTCUDADeviceGuard> cuda_guard;
  if (config_ != nullptr && config_->device_type == std::string("cuda")) {
    cuda_guard.reset(new ScopedGBDTCUDADeviceGuard(cuda_device_id_));
    RestoreTrainOriginalColumnView();
  }
  #endif  // USE_CUDA
  RecomputeNesterovTreeWeights();
  const size_t n_models = models_.size();
  const size_t per_iter = static_cast<size_t>(num_tree_per_iteration_);
  const int num_outputs = NumOutputPerIteration();
  auto rescore_pair = [&](ScoreUpdater* f_up, const ScoreUpdater* f0_up,
                          ScoreUpdater* g_up, ScoreUpdater* f_prev_up, bool use_views) {
    if (f0_up != nullptr) {
      f_up->CopyFrom(*f0_up);
    } else {
      f_up->ResetToInitScore();
    }
    const Dataset* orig_data = f_up->data();
    // Score ONLY trees grown during the current Nesterov phase (f0 already contains init_score + pre-Nesterov trees)
    for (size_t i = nesterov_start_model_idx_; i < n_models; ++i) {
      const int c = static_cast<int>(i % per_iter);
      const Dataset* birth_view = orig_data;
      if (use_views) {
        const int birth_iter = static_cast<int>(i / per_iter) - num_init_iteration_;
        if (birth_iter >= 0) {
          birth_view = FeatureViewForIteration(birth_iter);
        }
      }
      if (birth_view != orig_data) {
        f_up->SetData(birth_view);
      }
      f_up->AddScore(models_[i].get(), c);
      if (birth_view != orig_data) {
        f_up->SetData(orig_data);
      }
    }
    if (g_up != nullptr) {
      g_up->CopyFrom(*f_up);
      const Dataset* orig_g_data = g_up->data();
      if (nesterov_tree_v_.size() == n_models && nesterov_tree_w_.size() == n_models) {
        for (size_t i = nesterov_start_model_idx_; i < n_models; ++i) {
          const double dw = nesterov_tree_v_[i] - nesterov_tree_w_[i];
          if (std::fabs(dw) > kEpsilon && nesterov_tree_applied_w_[i] > 0.0) {
            const int c = static_cast<int>(i % per_iter);
            const Dataset* birth_view = orig_g_data;
            if (use_views) {
              const int birth_iter = static_cast<int>(i / per_iter) - num_init_iteration_;
              if (birth_iter >= 0) {
                birth_view = FeatureViewForIteration(birth_iter);
              }
            }
            const bool has_snap = (i < tree_unscaled_snapshots_.size() && tree_unscaled_snapshots_[i] != nullptr);
            Tree::LeafScaleSnapshot saved_cur;
            double bias_scale = 0.0;
            if (has_snap) {
              saved_cur = models_[i]->CaptureScaleSnapshot();
              models_[i]->RestoreScaleSnapshot(*tree_unscaled_snapshots_[i]);
              models_[i]->Shrinkage(dw);
              bias_scale = dw;
            } else {
              const double factor = dw / nesterov_tree_applied_w_[i];
              saved_cur = models_[i]->CaptureScaleSnapshot();
              models_[i]->Shrinkage(factor);
              bias_scale = factor;
            }
            if (birth_view != orig_g_data) {
              g_up->SetData(birth_view);
            }
            g_up->AddScore(models_[i].get(), c);
            if (birth_view != orig_g_data) {
              g_up->SetData(orig_g_data);
            }
            models_[i]->RestoreScaleSnapshot(saved_cur);
            if (vector_leaf_mode_) {
              if (i == 0) {
                for (size_t k = 0; k < boost_from_average_bias_.size(); ++k) {
                  const double bias = boost_from_average_bias_[k];
                  if (std::fabs(bias) > kEpsilon) {
                    g_up->AddScore(-bias_scale * bias, static_cast<int>(k));
                  }
                }
              }
            } else if (i < static_cast<size_t>(num_outputs) && i < boost_from_average_bias_.size()) {
              const double bias = boost_from_average_bias_[i];
              if (std::fabs(bias) > kEpsilon) {
                g_up->AddScore(-bias_scale * bias, c);
              }
            }
          }
        }
      }
    }
    if (f_prev_up != nullptr) {
      f_prev_up->CopyFrom(*f_up);
    }
  };
  if (train_score_updater_ != nullptr) {
    rescore_pair(train_score_updater_.get(), nesterov_f0_train_.get(),
                 nesterov_g_train_.get(), nesterov_f_prev_train_.get(), /*use_views=*/true);
  }
  for (size_t v = 0; v < valid_score_updater_.size(); ++v) {
    const ScoreUpdater* f0_v = (v < nesterov_f0_valid_.size()) ? nesterov_f0_valid_[v].get() : nullptr;
    ScoreUpdater* g_v = (v < nesterov_g_valid_.size()) ? nesterov_g_valid_[v].get() : nullptr;
    ScoreUpdater* fp_v = (v < nesterov_f_prev_valid_.size()) ? nesterov_f_prev_valid_[v].get() : nullptr;
    rescore_pair(valid_score_updater_[v].get(), f0_v, g_v, fp_v, /*use_views=*/false);
  }
}

void GBDT::ScaleExistingModel(const double factor) {
  CHECK_GT(factor, 0.0);
  const int num_outputs = NumOutputPerIteration();
  for (int cur_tree_id = 0; cur_tree_id < num_outputs; ++cur_tree_id) {
    if (train_score_updater_ != nullptr) {
      train_score_updater_->MultiplyScore(factor, cur_tree_id);
    }
    for (auto& score_updater : valid_score_updater_) {
      score_updater->MultiplyScore(factor, cur_tree_id);
    }
    if (cur_tree_id < static_cast<int>(boost_from_average_bias_.size()) &&
        (vector_leaf_mode_ ? !models_.empty() : cur_tree_id < static_cast<int>(models_.size()))) {
      const double bias = boost_from_average_bias_[cur_tree_id];
      if (std::fabs(bias) > kEpsilon) {
        const double delta_bias = bias * (1.0 - factor);
        if (train_score_updater_ != nullptr) {
          train_score_updater_->AddScore(delta_bias, cur_tree_id);
        }
        for (auto& score_updater : valid_score_updater_) {
          score_updater->AddScore(delta_bias, cur_tree_id);
        }
      }
    }
  }
  if (!models_.empty() && factor != 1.0) {
    CHECK_EQ(tree_birth_log_scale_.size(), models_.size());
    lazy_log_scale_ += std::log(factor);
    has_pending_lazy_shrink_.store(true, std::memory_order_release);
  }
  InvalidateFlatForest();
}

void GBDT::ConvertAveragedToSum() {
  if (!average_output_) {
    return;
  }
  FlushLazyShrinkage();
  #ifdef USE_CUDA
  std::unique_ptr<ScopedGBDTCUDADeviceGuard> cuda_guard;
  for (const auto& tree : models_) {
    if (tree != nullptr && tree->is_cuda_tree()) {
      cuda_guard.reset(new ScopedGBDTCUDADeviceGuard(cuda_device_id_));
      break;
    }
  }
  #endif  // USE_CUDA
  const int num_iters =
      (num_tree_per_iteration_ > 0) ? static_cast<int>(models_.size()) / num_tree_per_iteration_ : 0;
  if (num_iters > 1) {
    const double inv = 1.0 / static_cast<double>(num_iters);
    for (auto& tree : models_) {
      if (tree != nullptr) {
        tree->Shrinkage(inv);
      }
    }
  }
  average_output_ = false;
  forest_tree_scales_.clear();
  InvalidateFlatForest();
  ResetLazyShrinkage();
  shrink_factors_.clear();
}

void GBDT::ApplyAffineToOutput(double scale, double bias) {
  if (!std::isfinite(scale) || !std::isfinite(bias)) {
    Log::Fatal("ApplyAffineToOutput needs a finite scale and bias, got %g and %g", scale, bias);
  }
  FlushLazyShrinkage();
  #ifdef USE_CUDA
  std::unique_ptr<ScopedGBDTCUDADeviceGuard> cuda_guard;
  for (const auto& tree : models_) {
    if (tree->is_cuda_tree()) {
      cuda_guard.reset(new ScopedGBDTCUDADeviceGuard(cuda_device_id_));
      break;
    }
  }
  #endif  // USE_CUDA
  const size_t trees_per_iter = static_cast<size_t>(num_tree_per_iteration_);
  if (scale == 0.0) {
    forest_tree_scales_.clear();
    merged_member_trees_.clear();
  }
  for (size_t i = 0; i < forest_tree_scales_.size(); ++i) {
    ForestTreeScale* tree = &forest_tree_scales_[i];
    *tree = {scale * tree->scale, scale * tree->bias + (i < trees_per_iter ? bias : 0.0)};
    if (!tree->IsValid()) {
      forest_tree_scales_.clear();
      break;
    }
  }
  for (size_t i = 0; i < merged_member_trees_.size(); ++i) {
    MergedMemberTree* tree = &merged_member_trees_[i];
    if (bias != 0.0 && i < trees_per_iter && tree->orig_shrinkage == 0.0) {
      if (IsForestMemberKind(tree->kind)) {
        tree->orig_shrinkage = 1.0;
      } else if (i < models_.size() && models_[i] != nullptr && std::isnormal(tree->scale)) {
        const double inferred = models_[i]->shrinkage() / tree->scale;
        if (std::isfinite(inferred) && inferred > 0.0) {
          tree->orig_shrinkage = inferred;
        }
      }
    }
    tree->scale *= scale;
    tree->bias = scale * tree->bias + (i < trees_per_iter ? bias : 0.0);
    if (!tree->IsValid()) {
      merged_member_trees_.clear();
      break;
    }
  }
  for (size_t i = 0; i < models_.size(); ++i) {
    models_[i]->Shrinkage(scale);
    // An averaged forest needs the bias in every tree, a sum only in the first iteration.
    if (bias != 0.0 && (average_output_ || i < trees_per_iter)) {
      models_[i]->AddBias(bias);
    }
  }
  InvalidateFlatForest();
  ResetLazyShrinkage();
  shrink_factors_.clear();
}

double GBDT::ApplyModelShrinkage() {
  if (config_ == nullptr || config_->model_shrink_rate <= 0.0 || iter_ <= 0 || models_.empty()) {
    return 1.0;
  }
  ValidateModelShrinkPreconditions(*config_);
  const double shrink_factor = (config_->model_shrink_mode == std::string("decreasing"))
      ? (1.0 - config_->model_shrink_rate / static_cast<double>(iter_))
      : (1.0 - shrinkage_rate_ * config_->model_shrink_rate);
  if (shrink_factor <= 0.0 || shrink_factor >= 1.0) {
    return 1.0;
  }
  ScaleExistingModel(shrink_factor);
  return shrink_factor;
}

void GBDT::Train(int snapshot_freq, const std::string& model_output_path) {
  Common::FunctionTimer fun_timer("GBDT::Train", global_timer);
  bool is_finished = false;
  auto start_time = std::chrono::steady_clock::now();
  for (int iter = 0; iter < config_->num_iterations && !is_finished; ++iter) {
    is_finished = TrainOneIter(nullptr, nullptr);
    if (!is_finished) {
      is_finished = EvalAndCheckEarlyStopping() || IsTrainingFinished();
    }
    auto end_time = std::chrono::steady_clock::now();
    // output used time per iteration
    Log::Info("%f seconds elapsed, finished iteration %d", std::chrono::duration<double,
              std::milli>(end_time - start_time).count() * 1e-3, iter + 1);
    if (snapshot_freq > 0
        && (iter + 1) % snapshot_freq == 0) {
      std::string snapshot_out = model_output_path + ".snapshot_iter_" + std::to_string(iter + 1);
      SaveModelToFile(0, -1, config_->saved_feature_importance_type, snapshot_out.c_str());
    }
  }
}

double ObtainAutomaticInitialScore(const ObjectiveFunction* fobj, int class_id,
                                   const uint8_t* row_mult = nullptr);

void GBDT::CheckResetObjectiveFitsTrees(const ObjectiveFunction* objective_function) const {
  if (config_->linear_tree) {
    CheckObjectiveFitsLinearTrees(objective_function);
  }
}

void GBDT::CheckRefitObjectiveFitsTrees() const {
  if (std::any_of(models_.begin(), models_.end(),
                  [](const std::unique_ptr<Tree>& tree) { return tree != nullptr && tree->is_linear(); })) {
    CheckObjectiveFitsLinearTrees(objective_function_);
  }
}

void GBDT::PrepareRefit(size_t nrow, size_t ncol) {
  CheckRefitObjectiveFitsTrees();
  FlushLazyShrinkage();
  if (nesterov_initialized_) {
    ResetNesterovState();
  }
  if (objective_function_ != nullptr) {
    objective_function_->OnResetState();
  }
  pgbm_init_var_ = 0.0;
  for (auto& m : models_) {
    if (m != nullptr) {
      m->ClearLeafVar();
    }
  }
#ifdef USE_CUDA
  multiclass_trainer_.reset();
#endif  // USE_CUDA
#ifdef USE_METAL
  metal_multiclass_trainer_.reset();
  StopMetalRounds();
#endif  // USE_METAL
  if (cat_ctr_pool_ != nullptr || feature_pool_ != nullptr || oblique_pool_ != nullptr) {
    Log::Fatal("Refitting models with an embedded CatCTR, feature, or oblique pool is not supported directly; "
               "clear the embedded pool(s), refit on transformed features, and re-attach.");
  }
  if (!feature_view_datasets_.empty()) {
    Log::Fatal("Refitting is not supported while rotating feature views are active; clear feature views first.");
  }
  if (leaf_value_dim_ > 1) {
    Log::Fatal(
        "Refitting vector-leaf models is not supported yet "
        "(leaf_value_dim=%d).",
        leaf_value_dim_);
  }
  CHECK_GT(nrow * ncol, 0);
  CHECK_EQ(static_cast<size_t>(num_data_), nrow);
  CHECK_EQ(models_.size(), ncol);
}

void GBDT::RefitTree(const int* tree_leaf_prediction, const size_t nrow, const size_t ncol) {
  PrepareRefit(nrow, ncol);
  // validate every leaf index before refitting any tree: the check used to sit inside the OpenMP loop below, where a
  // failing CHECK terminated the process, and it let negative indices through to the data partition
  for (size_t i = 0; i < nrow; ++i) {
    for (size_t model_index = 0; model_index < ncol; ++model_index) {
      const int leaf = tree_leaf_prediction[i * ncol + model_index];
      if (leaf < 0 || leaf >= models_[model_index]->num_leaves()) {
        Log::Fatal("Leaf prediction %d (row %zu, tree %zu) is outside the tree's %d leaves", leaf, i, model_index,
                   models_[model_index]->num_leaves());
      }
    }
  }

  std::vector<int> leaf_pred(num_data_);
  RefitTrees([&](const Tree* old_tree, int model_index, const score_t* grad, const score_t* hess) {
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int i = 0; i < num_data_; ++i) {
      leaf_pred[i] = tree_leaf_prediction[i * ncol + model_index];
    }
    return tree_learner_->FitByExistingTree(old_tree, leaf_pred, grad, hess);
  });
}

void GBDT::RefitTreeShared(RefitLeaves* leaves) {
  PrepareRefit(leaves->num_data, leaves->num_trees);
  if (!leaves->checked) {
    for (size_t model_index = 0; model_index < leaves->columns.size(); ++model_index) {
      const std::vector<int>& column = leaves->columns[model_index];
      const auto range = std::minmax_element(column.begin(), column.end());
      const int bad = *range.first < 0 ? *range.first : *range.second;
      if (bad < 0 || bad >= models_[model_index]->num_leaves()) {
        Log::Fatal("Leaf prediction %d (tree %zu) is outside the tree's %d leaves", bad, model_index,
                   models_[model_index]->num_leaves());
      }
    }
    leaves->checked = true;
  }
  RefitTrees([&](const Tree* old_tree, int model_index, const score_t* grad, const score_t* hess) {
    return tree_learner_->FitBySharedLeaves(old_tree, leaves, model_index, grad, hess);
  });
}

bool GBDT::CanRefitMergedMembers() const {
  if (!HasMergedMemberTrees() || num_tree_per_iteration_ <= 0) {
    return false;
  }
  if (models_.size() % static_cast<size_t>(num_tree_per_iteration_) != 0) {
    return false;
  }
  const int num_iterations = static_cast<int>(models_.size()) / num_tree_per_iteration_;
  for (int iter = 0; iter < num_iterations; ++iter) {
    const MergedMemberTree& base = merged_member_trees_[static_cast<size_t>(iter) * num_tree_per_iteration_];
    if (!base.IsValid()) {
      return false;
    }
    for (int c = 1; c < num_tree_per_iteration_; ++c) {
      const MergedMemberTree& cur = merged_member_trees_[static_cast<size_t>(iter) * num_tree_per_iteration_ + c];
      if (!cur.IsValid() || cur.member_id != base.member_id || cur.kind != base.kind) {
        return false;
      }
    }
  }
  return true;
}

std::unique_ptr<Tree> GBDT::UnscaleMergedMemberTree(int model_index) const {
  const MergedMemberTree& entry = merged_member_trees_[static_cast<size_t>(model_index)];
  std::unique_ptr<Tree> tree(new Tree(*models_[static_cast<size_t>(model_index)]));
  if (entry.bias != 0.0) {
    tree->AddBias(-entry.bias);
  }
  tree->Shrinkage(1.0 / entry.scale);
  if (IsForestMemberKind(entry.kind)) {
    tree->AddBias(0.0);  // forest trees carry unit shrinkage
  } else if (entry.orig_shrinkage > 0.0) {
    tree->SetShrinkage(entry.orig_shrinkage);
  }
  return tree;
}

void GBDT::ComputeBreimanStatsForRefit(double* out_prior, double* out_w_neg, double* out_w_pos,
                                       bool* out_const_class) const {
  if (config_ != nullptr && config_->device_type == std::string("cuda")) {
    Log::Warning("Computing Breiman binary forest refit class statistics on CPU host for merged ensemble refit.");
  }
  const label_t* labels = train_data_->metadata().label();
  const label_t* weights = train_data_->metadata().weights();
  double w_neg = 1.0;
  double w_pos = 1.0;
  double sum_pos = 0.0;
  double sum_neg = 0.0;
  double cnt_pos = 0.0;
  double cnt_neg = 0.0;
  if (labels != nullptr) {
    for (data_size_t i = 0; i < num_data_; ++i) {
      const double w = (weights != nullptr) ? static_cast<double>(weights[i]) : 1.0;
      if (labels[i] > 0) {
        cnt_pos += 1.0;
        sum_pos += w;
      } else {
        cnt_neg += 1.0;
        sum_neg += w;
      }
    }
  }
  if (Network::num_machines() > 1) {
    std::vector<double> global_stats = {sum_pos, sum_neg, cnt_pos, cnt_neg};
    global_stats = Network::GlobalSum(&global_stats);
    sum_pos = global_stats[0];
    sum_neg = global_stats[1];
    cnt_pos = global_stats[2];
    cnt_neg = global_stats[3];
  }
  if (config_->is_unbalance && cnt_pos > 0.0 && cnt_neg > 0.0) {
    if (cnt_pos > cnt_neg) {
      w_neg = cnt_pos / cnt_neg;
    } else {
      w_pos = cnt_neg / cnt_pos;
    }
  }
  w_pos *= static_cast<double>(config_->scale_pos_weight);
  const double wp_num = w_pos * sum_pos;
  const double wp_den = wp_num + w_neg * sum_neg;
  *out_w_neg = w_neg;
  *out_w_pos = w_pos;
  *out_prior = (wp_den > 0.0) ? (wp_num / wp_den) : 0.5;
  *out_const_class = (cnt_pos <= 0.0 || cnt_neg <= 0.0);
}

uint8_t GBDT::FirstTreeRebuild(const Tree& first_tree, int tree_id, bool averages, bool has_init_score,
                               bool is_dart, double* init_score, double first_tree_lr) const {
  *init_score = 0.0;
  const bool has_unit_shrinkage = std::fabs(first_tree.shrinkage() - 1.0) <= kEpsilon;
  const bool has_step = first_tree.num_leaves() > 1;
  const double expected_lr = (first_tree_lr > 0.0) ? first_tree_lr : FirstTreeLearningRate();
  // Legacy 1.4.0 DART models with AddBias reset shrinkage_ to 1 before multiplying by k/(k+1), leaving
  // shrinkage_ > expected_lr without the learning rate. New DART models keep lr * prod(k/(k+1)) <= lr.
  const bool is_legacy_dart_rescaled =
      is_dart && !has_unit_shrinkage && first_tree.shrinkage() > expected_lr + kEpsilon;
  // as BoostFromAverage: with an offset (exposure), training starts from the average on top of it
  const Metadata& metadata = train_data_->metadata();
  const bool starts_from_average = averages && (!has_init_score || metadata.init_score_is_offset());
  if (!starts_from_average && (has_init_score || has_step)) {
    // no average to start from. If training added one (Tree::AddBias), the step still needs the learning rate that this
    // took from the tree; otherwise the shrinkage of the tree is its learning rate
    return averages && (has_unit_shrinkage || is_legacy_dart_rescaled) && has_step ? 1 : 0;
  }
  if (has_init_score) {
    *init_score = objective_function_->BoostFromScoreWithOffset(tree_id, metadata.init_score(), nullptr);
    if (Network::num_machines() > 1) {
      *init_score = Network::GlobalSyncUpByMean(*init_score);
    }
  } else {
    *init_score = ObtainAutomaticInitialScore(objective_function_, tree_id);
  }
  if (!std::isfinite(*init_score)) {
    *init_score = 0.0;  // e.g. all weights are 0
  }
  if (!starts_from_average) {
    return kConstantFirstTree;
  }
  if (has_unit_shrinkage || is_legacy_dart_rescaled) {
    return 1;
  }
  if (*init_score == 0.0) {
    return 0;
  }
  return is_dart ? kRebuildKeepShrinkage : 2;
}

void GBDT::RenewRefitTreeOutputs(const Tree* old_tree, Tree* new_tree, int tree_id, double decay,
                                 const double* score_ptr,
                                 std::function<double(const label_t*, int)> residual_getter,
                                 bool allow_single_leaf,
                                 const uint8_t* host_row_mult,
                                 const uint8_t* cuda_row_mult) const {
  const int min_leaves = allow_single_leaf ? 1 : 2;
  if (objective_function_ == nullptr || !objective_function_->IsRenewTreeOutput() ||
      new_tree == nullptr || new_tree->is_linear() || new_tree->num_leaves() < min_leaves || !(decay < 1.0)) {
    return;
  }
  const int num_leaves = new_tree->num_leaves();
  const double shrink = old_tree->shrinkage();
  #ifdef USE_CUDA
  if (boosting_on_gpu_ && new_tree->is_cuda_tree()) {
    CUDATree* cuda_new_tree = static_cast<CUDATree*>(new_tree);
    cuda_new_tree->ZeroLeafOutputsOnDevice();
    tree_learner_->SetAllowEmptyLeafRenewal(true);
    tree_learner_->SetRenewalRowMask(host_row_mult, cuda_row_mult);
    tree_learner_->SetSkipRenewalHostSync(true);
    struct CUDARenewalGuard {
      TreeLearner* learner;
      ~CUDARenewalGuard() noexcept {
        learner->SetSkipRenewalHostSync(false);
        learner->SetRenewalRowMask(nullptr, nullptr);
        learner->SetAllowEmptyLeafRenewal(false);
      }
    } renewal_guard{tree_learner_.get()};
    tree_learner_->RenewTreeOutputForClass(
        tree_id, new_tree, objective_function_, residual_getter,
        num_data_, nullptr, num_data_, score_ptr);
    cuda_new_tree->BlendRenewedLeafOutputsOnDevice(old_tree, decay, shrink);
    return;
  }
  #endif  // USE_CUDA
  for (int leaf = 0; leaf < num_leaves; ++leaf) {
    new_tree->SetLeafOutput(leaf, 0.0);
  }
  tree_learner_->SetAllowEmptyLeafRenewal(true);
  tree_learner_->SetRenewalRowMask(host_row_mult, cuda_row_mult);
  struct RenewalGuard {
    TreeLearner* learner;
    ~RenewalGuard() noexcept {
      learner->SetRenewalRowMask(nullptr, nullptr);
      learner->SetAllowEmptyLeafRenewal(false);
    }
  } renewal_guard{tree_learner_.get()};
  tree_learner_->RenewTreeOutputForClass(
      tree_id, new_tree, objective_function_, residual_getter,
      num_data_, nullptr, num_data_, score_ptr);
  for (int leaf = 0; leaf < num_leaves; ++leaf) {
    const double renewed = new_tree->LeafOutput(leaf);
    new_tree->SetLeafOutput(leaf, decay * old_tree->LeafOutput(leaf) + (1.0 - decay) * (renewed * shrink));
  }
  #ifdef USE_CUDA
  if (new_tree->is_cuda_tree()) {
    static_cast<CUDATree*>(new_tree)->SyncLeafOutputFromHostToCUDA();
  }
  #endif  // USE_CUDA
}

void GBDT::RebuildFirstRefitTree(const Tree& old_tree, Tree* new_tree, double init_score, double decay,
                                 double shrinkage) {
  const double kept = decay * (1.0 - shrinkage);
  const double start = (1.0 - decay) * init_score;
  const bool has_step = old_tree.num_leaves() > 1;
  for (int leaf = 0; leaf < new_tree->num_leaves(); ++leaf) {
    const double old_output = old_tree.LeafOutput(leaf);
    const double output = has_step ? shrinkage * new_tree->LeafOutput(leaf) + kept * old_output + start
                                   : decay * old_output + start;
    new_tree->SetLeafOutput(leaf, output);
    if (!new_tree->is_linear()) {
      continue;
    }
    if (!has_step) {
      new_tree->SetLeafConst(leaf, output);
      continue;
    }
    new_tree->SetLeafConst(leaf, shrinkage * new_tree->LeafConst(leaf) + kept * old_tree.LeafConst(leaf) + start);
    std::vector<double> coeffs = new_tree->LeafCoeffs(leaf);
    const std::vector<int> features = new_tree->LeafFeatures(leaf);
    const std::vector<int> old_features = old_tree.LeafFeatures(leaf);
    const std::vector<double> old_coeffs = old_tree.LeafCoeffs(leaf);
    for (size_t i = 0; i < coeffs.size(); ++i) {
      const auto old = std::find(old_features.begin(), old_features.end(), features[i]);
      const double old_coeff = old == old_features.end() ? 0.0 : old_coeffs[old - old_features.begin()];
      coeffs[i] = shrinkage * coeffs[i] + kept * old_coeff;
    }
    new_tree->SetLeafCoeffs(leaf, coeffs);
  }
}

void GBDT::RefitMergedMembers(
    const std::function<Tree*(const Tree*, int, const score_t*, const score_t*)>& fit_by_existing_tree,
    bool ignore_dataset_init_score) {
  const int num_iterations = static_cast<int>(models_.size()) / num_tree_per_iteration_;
  auto merged_score_updater = CreateScoreUpdater(train_data_, boosting_on_gpu_);
  if (ignore_dataset_init_score) {
    merged_score_updater->ZeroScores();
  }
  const double d = config_->refit_decay_rate;
  const bool has_init_score = !ignore_dataset_init_score && train_score_updater_->has_init_score();
  bool breiman_stats_ready = false;
  double cached_breiman_prior = 0.5;
  double cached_breiman_w_neg = 1.0;
  double cached_breiman_w_pos = 1.0;
  bool cached_breiman_const_class = false;

  for (int span_start = 0; span_start < num_iterations;) {
    const int member_id = merged_member_trees_[static_cast<size_t>(span_start) * num_tree_per_iteration_].member_id;
    const MergedMemberKind kind = merged_member_trees_[static_cast<size_t>(span_start) * num_tree_per_iteration_].kind;
    int span_end = span_start + 1;
    while (span_end < num_iterations &&
           merged_member_trees_[static_cast<size_t>(span_end) * num_tree_per_iteration_].member_id == member_id) {
      ++span_end;
    }

    if (ignore_dataset_init_score) {
      train_score_updater_->ZeroScores();
    } else {
      train_score_updater_->ResetToInitScore();
    }
    if (objective_function_ != nullptr) {
      objective_function_->OnResetState();
    }

    if (IsForestMemberKind(kind)) {
      // Forest members do not receive GBDT's automatic max_delta_step cap; keep only user-set limits.
      struct ForestStepLimitGuard {
        TreeLearner* learner;
        ~ForestStepLimitGuard() noexcept {
          if (learner != nullptr) {
            learner->SetRefitIgnoreAutoMaxDeltaStep(false);
          }
        }
      } forest_step_guard{tree_learner_.get()};
      if (tree_learner_ != nullptr) {
        tree_learner_->SetRefitIgnoreAutoMaxDeltaStep(true);
      }
      const bool use_breiman =
          (kind == MergedMemberKind::kForestBreiman) && num_tree_per_iteration_ == 1 &&
          (config_->objective == std::string("binary") || config_->objective == std::string("binary_logloss")) &&
          config_->focal_gamma <= 0.0 && config_->focal_alpha < 0.0 &&
          config_->asl_gamma_neg <= 0.0 && config_->binary_pos_margin <= 0.0;
      if (use_breiman && !breiman_stats_ready) {
        ComputeBreimanStatsForRefit(&cached_breiman_prior, &cached_breiman_w_neg,
                                    &cached_breiman_w_pos, &cached_breiman_const_class);
        breiman_stats_ready = true;
      }
      const double breiman_prior = cached_breiman_prior;
      const double breiman_w_neg = cached_breiman_w_neg;
      const double breiman_w_pos = cached_breiman_w_pos;
      const bool breiman_const_class = cached_breiman_const_class;
      const bool member_boost_avg = (kind != MergedMemberKind::kForestNoAvg);
      std::vector<double> rf_init(static_cast<size_t>(num_tree_per_iteration_), 0.0);
      if (!use_breiman && objective_function_ != nullptr && !has_init_score &&
          (member_boost_avg || train_data_->num_features() == 0)) {
        for (int tree_id = 0; tree_id < num_tree_per_iteration_; ++tree_id) {
          rf_init[static_cast<size_t>(tree_id)] = ObtainAutomaticInitialScore(objective_function_, tree_id);
          if (std::fabs(rf_init[static_cast<size_t>(tree_id)]) > kEpsilon) {
            train_score_updater_->AddScore(rf_init[static_cast<size_t>(tree_id)], tree_id);
          }
        }
      }
      // All trees in a forest member share the same gradients computed around rf_init.
      Boosting();
      const label_t* labels = train_data_->metadata().label();
      const label_t* weights = train_data_->metadata().weights();
      const double sig = static_cast<double>(config_->sigmoid);
      for (int iter = span_start; iter < span_end; ++iter) {
        for (int tree_id = 0; tree_id < num_tree_per_iteration_; ++tree_id) {
          const int model_index = iter * num_tree_per_iteration_ + tree_id;
          const size_t offset = static_cast<size_t>(tree_id) * static_cast<size_t>(num_data_);
          const auto grad = gradients_pointer_ + offset;
          const auto hess = hessians_pointer_ + offset;
          const MergedMemberTree& entry = merged_member_trees_[static_cast<size_t>(model_index)];
          const std::unique_ptr<Tree> old_tree = UnscaleMergedMemberTree(model_index);
          Tree* new_tree = fit_by_existing_tree(old_tree.get(), model_index, grad, hess);
          const bool skipped_class =
              (static_cast<size_t>(tree_id) < class_need_train_.size() && !class_need_train_[tree_id]);
          if (skipped_class || (use_breiman && breiman_const_class)) {
            const double const_val =
                (objective_function_ != nullptr) ? ObtainAutomaticInitialScore(objective_function_, tree_id) : 0.0;
            for (int leaf = 0; leaf < new_tree->num_leaves(); ++leaf) {
              new_tree->SetLeafOutput(leaf, d * old_tree->LeafOutput(leaf) + (1.0 - d) * const_val);
            }
            #ifdef USE_CUDA
            if (new_tree->is_cuda_tree()) {
              static_cast<CUDATree*>(new_tree)->SyncLeafOutputFromHostToCUDA();
            }
            #endif  // USE_CUDA
          } else if (use_breiman) {
            tree_learner_->RenewTreeOutputBreimanBinary(
                new_tree, labels, weights, nullptr, breiman_prior, entry.learning_rate, sig,
                breiman_w_neg, breiman_w_pos, num_data_, nullptr, num_data_, nullptr);
            if (d != 0.0) {
              for (int leaf = 0; leaf < new_tree->num_leaves(); ++leaf) {
                const double old_out = old_tree->LeafOutput(leaf);
                const double breiman_out = new_tree->LeafOutput(leaf);
                new_tree->SetLeafOutput(leaf, d * old_out + (1.0 - d) * breiman_out);
              }
              #ifdef USE_CUDA
              if (new_tree->is_cuda_tree()) {
                static_cast<CUDATree*>(new_tree)->SyncLeafOutputFromHostToCUDA();
              }
              #endif  // USE_CUDA
            }
          } else {
            const double* score_ptr = train_score_updater_->score() + offset;
            auto residual_getter = [score_ptr](const label_t* lbl, int i) {
              return static_cast<double>(lbl[i]) - score_ptr[i];
            };
            RenewRefitTreeOutputs(old_tree.get(), new_tree, tree_id, d, score_ptr, residual_getter,
                                  /*allow_single_leaf=*/true);
            const double rf_bias = rf_init[static_cast<size_t>(tree_id)];
            if (std::fabs(rf_bias) > kEpsilon) {
              new_tree->AddBiasToLeaves((1.0 - d) * rf_bias);
            }
          }
          new_tree->Shrinkage(entry.scale);
          if (entry.bias != 0.0) {
            new_tree->AddBias(entry.bias);
          }
          if (new_tree->num_leaves() <= 1 && !new_tree->is_linear()) {
            merged_score_updater->AddScore(new_tree->LeafOutput(0), tree_id);
          } else {
            merged_score_updater->AddScore(tree_learner_.get(), new_tree, tree_id);
          }
          models_[static_cast<size_t>(model_index)].reset(new_tree);
        }
      }
    } else {
      std::vector<double> m_init_scores(static_cast<size_t>(num_tree_per_iteration_), 0.0);
      std::vector<uint8_t> m_rebuild_first(static_cast<size_t>(num_tree_per_iteration_), 0);
      if (objective_function_ != nullptr) {
        for (int tree_id = 0; tree_id < num_tree_per_iteration_; ++tree_id) {
          const int first_idx = span_start * num_tree_per_iteration_ + tree_id;
          const std::unique_ptr<Tree> first_unscaled = UnscaleMergedMemberTree(first_idx);
          const double member_lr = merged_member_trees_[static_cast<size_t>(first_idx)].learning_rate;
          double* isc = &m_init_scores[static_cast<size_t>(tree_id)];
          m_rebuild_first[static_cast<size_t>(tree_id)] = FirstTreeRebuild(
              *first_unscaled, tree_id, kind != MergedMemberKind::kGBDTNoAvg, has_init_score,
              kind == MergedMemberKind::kDART, isc, member_lr);
          if (*isc != 0.0 && m_rebuild_first[static_cast<size_t>(tree_id)] != kConstantFirstTree) {
            train_score_updater_->AddScore(*isc, tree_id);
          }
        }
      }
      const std::vector<double> kept_means = KeptMeansOfLaterTrees(m_rebuild_first, span_start, span_end, true);
      for (int iter = span_start; iter < span_end; ++iter) {
        Boosting();
        for (int tree_id = 0; tree_id < num_tree_per_iteration_; ++tree_id) {
          const int model_index = iter * num_tree_per_iteration_ + tree_id;
          const size_t offset = static_cast<size_t>(tree_id) * static_cast<size_t>(num_data_);
          const auto grad = gradients_pointer_ + offset;
          const auto hess = hessians_pointer_ + offset;
          const MergedMemberTree& entry = merged_member_trees_[static_cast<size_t>(model_index)];
          const std::unique_ptr<Tree> old_tree = UnscaleMergedMemberTree(model_index);
          Tree* new_tree = fit_by_existing_tree(old_tree.get(), model_index, grad, hess);
          const double* score_ptr = train_score_updater_->score() + offset;
          auto residual_getter = [score_ptr](const label_t* lbl, int i) {
            return static_cast<double>(lbl[i]) - score_ptr[i];
          };
          RenewRefitTreeOutputs(old_tree.get(), new_tree, tree_id, d, score_ptr, residual_getter);
          if (iter == span_start && m_rebuild_first[static_cast<size_t>(tree_id)] != 0) {
            const double init_score = m_init_scores[static_cast<size_t>(tree_id)];
            const bool rescale_step = (m_rebuild_first[static_cast<size_t>(tree_id)] == 1);
            const double member_shrinkage = (entry.learning_rate > 0.0) ? entry.learning_rate : FirstTreeLearningRate();
            RebuildFirstRefitTree(*old_tree, new_tree, init_score, d, rescale_step ? member_shrinkage : 1.0);
            #ifdef USE_CUDA
            if (new_tree->is_cuda_tree()) {
              static_cast<CUDATree*>(new_tree)->SyncLeafOutputFromHostToCUDA();
            }
            #endif  // USE_CUDA
            if (init_score != 0.0 && m_rebuild_first[static_cast<size_t>(tree_id)] != kConstantFirstTree) {
              train_score_updater_->AddScore(-init_score, tree_id);
            }
          }
          // Update this member's unscaled cumulative score before re-applying its ensemble weight and intercept.
          if (new_tree->num_leaves() <= 1 && !new_tree->is_linear()) {
            train_score_updater_->AddScore(new_tree->LeafOutput(0), tree_id);
          } else {
            train_score_updater_->AddScore(tree_learner_.get(), new_tree, tree_id);
          }
          const double kept_mean_change = KeptMeanChange(kept_means, model_index, iter == span_start);
          if (kept_mean_change != 0.0) {
            train_score_updater_->AddScore(kept_mean_change, tree_id);
          }
          new_tree->Shrinkage(entry.scale);
          if (entry.bias != 0.0) {
            new_tree->AddBias(entry.bias);
          }
          if (new_tree->num_leaves() <= 1 && !new_tree->is_linear()) {
            merged_score_updater->AddScore(new_tree->LeafOutput(0), tree_id);
          } else {
            merged_score_updater->AddScore(tree_learner_.get(), new_tree, tree_id);
          }
          models_[static_cast<size_t>(model_index)].reset(new_tree);
        }
        if (objective_function_ != nullptr) {
          objective_function_->OnCommitIter();
        }
      }
    }
    span_start = span_end;
  }
  train_score_updater_->CopyFrom(*merged_score_updater);
}

std::vector<double> GBDT::KeptMeansOfLaterTrees(const std::vector<uint8_t>& rebuild_first_tree, int begin_iteration,
                                                int end_iteration, bool of_member) const {
  std::vector<double> kept_means(models_.size(), 0.0);
  // all outputs or none: they share their gradients (softmax)
  if (std::find(rebuild_first_tree.begin(), rebuild_first_tree.end(), 2) == rebuild_first_tree.end()) {
    return kept_means;
  }
  const size_t end = static_cast<size_t>(end_iteration) * num_tree_per_iteration_;
  for (size_t i = static_cast<size_t>(begin_iteration + 1) * num_tree_per_iteration_; i < end; ++i) {
    const Tree& tree = *models_[i];
    double weighted_sum = 0.0, count = 0.0, plain_sum = 0.0;
    for (int leaf = 0; leaf < tree.num_leaves(); ++leaf) {
      weighted_sum += tree.LeafOutput(leaf) * tree.data_count(~leaf);
      count += tree.data_count(~leaf);
      plain_sum += tree.LeafOutput(leaf);
    }
    // a binary model can be saved without counts
    double mean = count > 0.0 ? weighted_sum / count : plain_sum / tree.num_leaves();
    if (of_member) {
      mean = (mean - merged_member_trees_[i].bias) / merged_member_trees_[i].scale;
    }
    kept_means[i] = config_->refit_decay_rate * mean;
  }
  return kept_means;
}

double GBDT::KeptMeanChange(const std::vector<double>& kept_means, int model_index, bool is_first_iteration) const {
  double change = -kept_means[model_index];  // the tree itself follows
  if (is_first_iteration) {
    for (size_t i = model_index + num_tree_per_iteration_; i < kept_means.size(); i += num_tree_per_iteration_) {
      change += kept_means[i];
    }
  }
  return change;
}

void GBDT::RefitTrees(
    const std::function<Tree*(const Tree*, int, const score_t*, const score_t*)>& fit_by_existing_tree) {
  int num_iterations = static_cast<int>(models_.size() / num_tree_per_iteration_);

  // Restore the full training dataset/partition before InitLinear and refitting so InitLinear
  // and ResetByLeafPred always see all num_data_ rows even when CPU subset bagging was active
  // (or was just turned off / switched to index bagging by ResetConfig before the next Bagging
  // call). Restore the active bag on exit so mid-window continued training after an in-place
  // refit keeps using the sampler's active bag.
  if (tree_learner_ != nullptr) {
    tree_learner_->SetBaggingData(nullptr, nullptr, num_data_);
  }
  struct RefitBagRestoreGuard {
    GBDT* self;
    ~RefitBagRestoreGuard() noexcept {
      try {
        if (self->data_sample_strategy_ == nullptr || self->tree_learner_ == nullptr) {
          return;
        }
        if (self->config_ != nullptr && self->config_->device_type == std::string("cuda")) {
          self->HandBagToTreeLearner();
        } else {
          self->data_sample_strategy_->SyncLearnerBag(self->tree_learner_.get());
        }
      } catch (...) {
        // Never throw during stack unwinding.
      }
    }
  } bag_restore_guard{this};

  if (linear_tree_) {
    // Refit visits every model leaf, even leaves reached by no refit rows.
    // The current training limit and largest predicted leaf can both be smaller.
    // keep room for the training limit too: InitLinear resizes the per-leaf linear workspaces, and a Booster that
    // keeps training after an in-place refit grows trees up to num_leaves (heap-buffer-overflow in CalculateLinear
    // when the refit models were smaller)
    int max_leaves = config_->num_leaves;
    for (const auto& model : models_) {
      max_leaves = std::max(max_leaves, model->num_leaves());
    }
    tree_learner_->InitLinear(train_data_, max_leaves);
  }

  // Refit evaluates gradients on every row of the refit dataset rather than drawing a query bag
  // inside GBDT::Boosting() (which would also swap CPU subset bagging back onto the learner or
  // leave out-of-bag queries with stale/zero gradients).
  struct RefitScopeGuard {
    GBDT* self;
    bool prev;
    ~RefitScopeGuard() noexcept { self->in_refit_ = prev; }
  } refit_scope_guard{this, in_refit_};
  in_refit_ = true;

  BeginRefitTrees();
  // When this booster was continued from an init_model, train_data_'s init_score holds the
  // predictions of models_[0..num_init_iteration_), which RefitTrees is replacing from scratch.
  // Zero scores instead of keeping that init_score so the initial trees are not double-counted.
  const bool ignore_dataset_init_score = continued_from_init_score_ || refitted_dropped_init_score_;
  if (ignore_dataset_init_score) {
    train_score_updater_->ZeroScores();
  } else {
    // Reset training score cleanly to init_score (or 0) so in-place refits do not accumulate on top of prior scores.
    train_score_updater_->ResetToInitScore();
  }

  // GBDT and DART refit fit leaves and compute initial scores over all rows (unmasked). Keep
  // row-count-derived objective state (e.g. is_unbalance weights) synced to full-dataset
  // statistics throughout non-RF refit so init scores, gradients, and shared objectives agree.
  const bool use_full_row_gbdt_refit =
      (config_->boosting == std::string("gbdt") || config_->boosting == std::string("dart"));
  struct GBDTRefitObjectiveScope {
    GBDT* self;
    bool active;
    ~GBDTRefitObjectiveScope() noexcept {
      if (active) {
        self->in_gbdt_refit_ = false;
      }
    }
  } gbdt_refit_scope{this, use_full_row_gbdt_refit};
  if (use_full_row_gbdt_refit) {
    in_gbdt_refit_ = true;
    SyncObjectiveRowMult();
  }

  ResetOOBEarlyStopping();
  InvalidateGradientBatch();  // refit computes its own gradients, iteration by iteration
  if (CanRefitMergedMembers() && config_->refit_decay_rate < 1.0) {
    RefitMergedMembers(fit_by_existing_tree, ignore_dataset_init_score);
    boost_from_average_bias_.clear();
    boost_from_average_iter_ = 0;
  } else {
  // Training starts from the average (BoostFromAverage) and adds that score to the first iteration's trees
  // (Tree::AddBias, which also sets their shrinkage to 1). Refit started from score 0 instead, so those trees got a
  // full, unshrunk Newton step from 0 in place of "average + learning_rate * step": far off for log-link objectives
  // (a leaf of ~mean(label) on the log scale for poisson / tweedie / gamma), and the next iteration's exp() gradients
  // overflowed to inf and NaN. Start from the refit data's average as training does, and rebuild those trees as
  // training built them. A first tree without the bias keeps the learning rate as its shrinkage and is refit as before.
  std::vector<double> init_scores(num_tree_per_iteration_, 0.0);
  std::vector<uint8_t> rebuild_first_tree(num_tree_per_iteration_, 0);
  const bool effective_has_init_score = !ignore_dataset_init_score && train_score_updater_->has_init_score();
  const bool is_gbdt_or_dart_refit =
      (config_->boosting == std::string("gbdt") || config_->boosting == std::string("dart"));
  const bool is_dart_refit = (config_->boosting == std::string("dart"));
  if (num_iterations > 0 && is_gbdt_or_dart_refit && objective_function_ != nullptr) {
    for (int tree_id = 0; tree_id < num_tree_per_iteration_; ++tree_id) {
      rebuild_first_tree[tree_id] = FirstTreeRebuild(
          *models_[tree_id], tree_id, config_->boost_from_average, effective_has_init_score, is_dart_refit,
          &init_scores[tree_id]);
      if (init_scores[tree_id] != 0.0 && rebuild_first_tree[tree_id] != kConstantFirstTree) {
        train_score_updater_->AddScore(init_scores[tree_id], tree_id);
      }
    }
  }

  const std::vector<double> kept_means = KeptMeansOfLaterTrees(rebuild_first_tree, 0, num_iterations, false);
  for (int iter = 0; iter < num_iterations; ++iter) {
    Boosting();
    for (int tree_id = 0; tree_id < num_tree_per_iteration_; ++tree_id) {
      int model_index = iter * num_tree_per_iteration_ + tree_id;
      size_t offset = static_cast<size_t>(tree_id) * num_data_;
      auto grad = gradients_pointer_ + offset;
      auto hess = hessians_pointer_ + offset;
      const std::unique_ptr<Tree> tree_to_refit = TreeToRefit(model_index);
      const Tree* old_tree = tree_to_refit != nullptr ? tree_to_refit.get() : models_[model_index].get();
      auto new_tree = fit_by_existing_tree(old_tree, model_index, grad, hess);
      if (is_gbdt_or_dart_refit) {
        const double* score_ptr = train_score_updater_->score() + offset;
        auto residual_getter = [score_ptr](const label_t* lbl, int i) {
          return static_cast<double>(lbl[i]) - score_ptr[i];
        };
        RenewRefitTreeOutputs(old_tree, new_tree, tree_id, config_->refit_decay_rate, score_ptr, residual_getter);
      }
      if (iter == 0 && rebuild_first_tree[tree_id] != 0) {
        const double init_score = init_scores[tree_id];
        // The learner blended new = d * old + (1 - d) * step with the tree's shrinkage. For an unmerged GBDT
        // first tree (shrinkage == 1), training built init + learning_rate * step, so rescale the step by
        // FirstTreeLearningRate(). For a weighted merged first tree (shrinkage != 1), keep its existing shrinkage.
        const double d = config_->refit_decay_rate;
        const bool rescale_step = (rebuild_first_tree[tree_id] == 1);
        RebuildFirstRefitTree(*old_tree, new_tree, init_score, d, rescale_step ? FirstTreeLearningRate() : 1.0);
        #ifdef USE_CUDA
        if (new_tree->is_cuda_tree()) {
          // the CUDA learner scores with the device copy of the leaf outputs
          static_cast<CUDATree*>(new_tree)->SyncLeafOutputFromHostToCUDA();
        }
        #endif  // USE_CUDA
        // the scores already hold init_score: add the tree's part on top of it
        if (init_score != 0.0 && rebuild_first_tree[tree_id] != kConstantFirstTree) {
          train_score_updater_->AddScore(-init_score, tree_id);
        }
      }
      if (!ApplyRefitTreePostProcess(old_tree, new_tree, tree_id)) {
        const double rf_bias = RefitTreeBias(tree_id);
        if (std::fabs(rf_bias) > kEpsilon) {
          new_tree->AddBiasToLeaves((1.0 - config_->refit_decay_rate) * rf_bias);
        }
      }
      FinishRefitTree(new_tree, model_index);
      if (new_tree->num_leaves() <= 1 && !new_tree->is_linear()) {
        // the CPU learner skips single-leaf trees, and without their score every later tree repeats the same step
        train_score_updater_->AddScore(new_tree->LeafOutput(0), tree_id);
      } else {
        train_score_updater_->AddScore(tree_learner_.get(), new_tree, tree_id);
      }
      const double kept_mean_change = KeptMeanChange(kept_means, model_index, iter == 0);
      if (kept_mean_change != 0.0) {
        train_score_updater_->AddScore(kept_mean_change, tree_id);
      }
      models_[model_index].reset(new_tree);
    }
    if (objective_function_ != nullptr) {
      objective_function_->OnCommitIter();
    }
  }
  if (num_iterations > 0 && is_gbdt_or_dart_refit && objective_function_ != nullptr) {
    const double d = config_->refit_decay_rate;
    std::vector<double> new_bias(static_cast<size_t>(num_tree_per_iteration_), 0.0);
    bool any_new_bias = false;
    for (int tree_id = 0; tree_id < num_tree_per_iteration_; ++tree_id) {
      const double old_b =
          (boost_from_average_iter_ == 0 && static_cast<size_t>(tree_id) < boost_from_average_bias_.size())
              ? boost_from_average_bias_[static_cast<size_t>(tree_id)]
              : 0.0;
      const double b = d * old_b + (1.0 - d) * init_scores[tree_id];
      new_bias[static_cast<size_t>(tree_id)] = b;
      if (std::fabs(b) > kEpsilon) {
        any_new_bias = true;
      }
    }
    if (any_new_bias) {
      boost_from_average_bias_ = std::move(new_bias);
    } else {
      boost_from_average_bias_.clear();
    }
    boost_from_average_iter_ = 0;
  }
  }
  if (num_init_iteration_ > 0) {
    init_iterations_need_scoring_ = true;
  }
  if (ignore_dataset_init_score) {
    refitted_dropped_init_score_ = true;
    continued_from_init_score_ = false;
  }
  for (auto& score_updater : valid_score_updater_) {
    if (ignore_dataset_init_score) {
      score_updater->ZeroScores();
    } else {
      score_updater->ResetToInitScore();
    }
    AddModelScoresToUpdater(score_updater.get(), score_updater->data(), 0, num_iterations);
  }
  FinalizeRefitTrees(num_iterations);
  InvalidateFlatForest();
  SyncCEGBUsedFeaturesFromModels(false);
  ResetLazyShrinkage();
  shrink_factors_.clear();
  OnRefitClearHistory();
}

void GBDT::SyncCEGBUsedFeaturesFromModels(bool reset_existing) {
  if (tree_learner_ == nullptr && feature_view_learners_.empty()) {
    return;
  }
  std::vector<int> used_feats;
  std::unordered_set<int> seen;
  for (const auto& tree : models_) {
    if (tree == nullptr) continue;
    const int n_splits = tree->num_leaves() - 1;
    for (int i = 0; i < n_splits; ++i) {
      const int rf = tree->split_feature(i);
      if (rf >= 0 && seen.insert(rf).second) {
        used_feats.push_back(rf);
      }
    }
  }
  if (tree_learner_ != nullptr) {
    tree_learner_->SyncCEGBUsedFeatures(used_feats, reset_existing);
  }
  for (auto& vl : feature_view_learners_) {
    if (vl != nullptr) {
      vl->SyncCEGBUsedFeatures(used_feats, reset_existing);
    }
  }
}

/* If the custom "average" is implemented it will be used in place of the label average (if enabled)
*
* An improvement to this is to have options to explicitly choose
* (i) standard average
* (ii) custom average if available
* (iii) any user defined scalar bias (e.g. using a new option "init_score" that overrides (i) and (ii) )
*
* (i) and (ii) could be selected as say "auto_init_score" = 0 or 1 etc..
*
*/
double ObtainAutomaticInitialScore(const ObjectiveFunction* fobj, int class_id,
                                   const uint8_t* row_mult) {
  double init_score = 0.0;
  if (fobj != nullptr) {
    init_score = (row_mult != nullptr) ? fobj->BoostFromScoreWithRowMult(class_id, row_mult)
                                       : fobj->BoostFromScore(class_id);
  }
  if (Network::num_machines() > 1) {
    init_score = Network::GlobalSyncUpByMean(init_score);
  }
  return init_score;
}

void GBDT::WarnNoSplitRidge() const {
  // (the metal backend's fixed point has no such term)
  if (config_->ResolvedQuantMode() != QuantMode::kFixedPoint || config_->device_type == "metal" ||
      QuantRidgeOff() || !last_tree_ridge_active_) {
    return;
  }
  // continued training that adds nothing, or a multi-output model without any split (a single-output one is
  // regrown without the term instead, see TrainTreeRidgeFallback)
  const bool has_split = ModelHasSplit();
  if (has_split ? iter_ == 0 : NumOutputPerIteration() > 1) {
    Log::Warning("Fixed-point quantized training (quant_mode=fixedpoint, also chosen by deterministic=true on cuda) "
                 "charges every split a safety term, which under very unequal class weights can be more than any "
                 "split gains. quant_mode=none trains without it");
  }
}

void GBDT::WarnNoSplit() const {
  Log::Warning("Stopped training because there are no more leaves that meet the split requirements");
  WarnNoSplitRidge();
}

const Config* GBDT::ActiveTreeConfig() const {
  // as ScopedFeatureViewGuard chooses the learner of round iter_
  if (!feature_view_configs_.empty()) {
    const size_t view = static_cast<size_t>(std::max(0, iter_)) % feature_view_configs_.size();
    if (feature_view_configs_[view] != nullptr) {
      return feature_view_configs_[view].get();
    }
  }
  return config_.get();
}

void GBDT::SetRidgeFree(bool ridge_free) {
  // quantized training, the only kind with the ridge, has no automatic limit of its own
  const Config* base = ActiveTreeConfig();
  const double limit = ridge_free && base->max_delta_step_from_auto ? base->AutoStepLimit() : 0.0;
  const auto on = ridge_free_configs_.find(tree_learner_.get());
  if (limit > 0.0) {
    if (on == ridge_free_configs_.end() || on->second->max_delta_step != limit) {
      std::unique_ptr<Config> limited(new Config(*base));
      limited->max_delta_step = limit;
      tree_learner_->ResetConfig(limited.get());
      ridge_free_configs_[tree_learner_.get()] = std::move(limited);
    }
  } else if (on != ridge_free_configs_.end()) {
    tree_learner_->ResetConfig(base);
    ridge_free_configs_.erase(on);
  }
  tree_learner_->SetQuantHessianRidgeOff(ridge_free);
}

int GBDT::RidgeRetryBudget() const {
  return (config_ != nullptr) ? FalcataPlan::FromConfig(*config_).ridge_retries : FalcataPlan::Get().ridge_retries;
}

Tree* GBDT::TrainTreeRidgeFallback(const score_t* gradients, const score_t* hessians, bool is_first_tree) {
  // rolled back to before the tree that was the first without the ridge: it is on again
  if (quant_ridge_off_from_tree_ >= static_cast<int>(models_.size())) {
    quant_ridge_off_from_tree_ = -1;
  }
  if (models_.empty()) {
    no_split_ridge_warned_ = false;
  }
  SetRidgeFree(QuantRidgeOff());
  const int retries = RidgeRetryBudget();
  const int used_before = RidgeRetriesUsed();
  bool retry_left = used_before < retries;
  if (QuantRidgeOff() || config_->ResolvedQuantMode() != QuantMode::kFixedPoint || NumOutputPerIteration() != 1 ||
      (!retry_left && no_split_ridge_warned_) || ModelHasSplit()) {
    std::unique_ptr<Tree> out(tree_learner_->Train(gradients, hessians, is_first_tree));
    last_tree_ridge_active_ = last_tree_ridge_active_ || tree_learner_->QuantHessianRidgeActive();
    return out.release();
  }
  if (Network::num_machines() > 1) {
    retry_left = Network::GlobalSyncUpByMin(retry_left ? 1 : 0) != 0;
  }
  // the second attempt is the same tree without the ridge, so it draws what the first drew; when it does not split
  // either, the first tree is kept and the learner goes on from where the first attempt left it
  std::unique_ptr<TreeLearner::DrawState> before;
  if (retry_left) {
    before = tree_learner_->SaveDrawState();
  }
  std::unique_ptr<Tree> tree(tree_learner_->Train(gradients, hessians, is_first_tree));
  bool ridge_active = tree_learner_->QuantHessianRidgeActive();
  if (Network::num_machines() > 1) {
    ridge_active = Network::GlobalSyncUpByMax(ridge_active ? 1 : 0) != 0;
  }
  last_tree_ridge_active_ = ridge_active;
  if (tree->num_leaves() > 1 || !ridge_active) {
    return tree.release();
  }
  if (retry_left) {
    const auto after = tree_learner_->SaveDrawState();
    SetRidgeFree(true);
    tree_learner_->RestoreDrawState(before.get());
    std::unique_ptr<Tree> retry(tree_learner_->Train(gradients, hessians, is_first_tree));
    if (retry->num_leaves() > 1) {
      quant_ridge_off_from_tree_ = static_cast<int>(models_.size());
      const auto on = ridge_free_configs_.find(tree_learner_.get());
      Log::Info("No split was worth more than the safety term of fixed-point quantized training; "
                "this model is grown without the term, with max_delta_step=%g",
                on != ridge_free_configs_.end() ? on->second->max_delta_step : ActiveTreeConfig()->max_delta_step);
      return retry.release();
    }
    quant_ridge_retry_attempts_ = used_before + 1;
    SetRidgeFree(false);
    tree_learner_->RestoreDrawState(after.get());
  }
  const int used_now = RidgeRetriesUsed();
  if (!no_split_ridge_warned_ && retries > 0 && used_now >= retries) {
    no_split_ridge_warned_ = true;
    Log::Warning("No split in %d trees. Fixed-point quantized training (quant_mode=fixedpoint, also chosen by "
                 "deterministic=true on cuda) charges every split a safety term; only the first %d trees of a model "
                 "without a split are also tried without it. quant_mode=none trains without it",
                 used_now, retries);
  }
  return tree.release();
}

double GBDT::BoostFromAverage(int class_id, bool update_scorer) {
  Common::FunctionTimer fun_timer("GBDT::BoostFromAverage", global_timer);
  // boosting from average label; or customized "average" if implemented for the current objective
  if (models_.empty() && objective_function_ != nullptr) {
    const bool has_init = train_score_updater_->has_init_score();
    const bool has_offset =
        has_init && train_data_ != nullptr && train_data_->metadata().init_score_is_offset();
    if (!has_init && (config_->boost_from_average || (train_data_ != nullptr && train_data_->num_features() == 0))) {
      SyncObjectiveRowMult();
      const uint8_t* row_mult = (data_sample_strategy_ != nullptr) ? data_sample_strategy_->host_row_mult() : nullptr;
      double init_score = ObtainAutomaticInitialScore(objective_function_, class_id, row_mult);
      if (std::fabs(init_score) > kEpsilon) {
        if (update_scorer) {
          train_score_updater_->AddScore(init_score, class_id);
          for (auto& score_updater : valid_score_updater_) {
            score_updater->AddScore(init_score, class_id);
          }
        }
        Log::Info("Start training from score %lf", init_score);
        return init_score;
      }
    } else if (has_offset && config_->boost_from_average) {
      const uint8_t* row_mult = (data_sample_strategy_ != nullptr) ? data_sample_strategy_->host_row_mult() : nullptr;
      double init_score = objective_function_->BoostFromScoreWithOffset(
          class_id, train_data_->metadata().init_score(), row_mult);
      if (Network::num_machines() > 1) {
        init_score = Network::GlobalSyncUpByMean(init_score);
      }
      if (std::fabs(init_score) > kEpsilon) {
        if (update_scorer) {
          train_score_updater_->AddScore(init_score, class_id);
          for (auto& score_updater : valid_score_updater_) {
            score_updater->AddScore(init_score, class_id);
          }
        }
        Log::Info("Start training from offset-adjusted score %lf", init_score);
        return init_score;
      }
    } else if (!has_init && (std::string(objective_function_->GetName()) == std::string("regression_l1")
               || std::string(objective_function_->GetName()) == std::string("quantile")
               || std::string(objective_function_->GetName()) == std::string("multi_quantile")
               || std::string(objective_function_->GetName()) == std::string("mape"))) {
      Log::Warning("Disabling boost_from_average in %s may cause the slow convergence", objective_function_->GetName());
    }
  }
  return 0.0f;
}

bool GBDT::TrainOneIter(const score_t* gradients, const score_t* hessians) {
  if (leaf_value_dim_ > 1) {
    if (gradients != nullptr || hessians != nullptr) {
      Log::Fatal("Custom objectives are not supported with vector-leaf "
                 "multi-target training.");
    }
    return VectorTrainOneIter();
  }
  Common::FunctionTimer fun_timer("GBDT::TrainOneIter", global_timer);
  if (oob_early_stopping_.enabled()) {
    if (gradients != nullptr || hessians != nullptr) {
      Log::Fatal("oob_early_stopping_window > 0 is not supported with custom gradients: their loss is not known");
    }
    CheckOOBEarlyStopping(*config_, objective_function_);  // the objective may have been replaced
    if (oob_early_stopping_.bag_version() != train_data_->field_version() && !config_->bagging_by_query &&
        (config_->pos_bagging_fraction < 1.0 || config_->neg_bagging_fraction < 1.0)) {
      // class-wise bags are drawn by label, and the current one may last for bagging_freq iterations
      Log::Fatal("oob_early_stopping_window > 0 with pos_bagging_fraction / neg_bagging_fraction does not support "
                 "changing the objective or the training Dataset's label, weight or other fields during training: "
                 "create a new Booster");
    }
    if (!models_.empty() &&
        std::none_of(class_need_train_.begin(), class_need_train_.end(), [](bool need) { return need; })) {
      FinishSkippedOutputs();  // the model has trees already: there will be no constant tree to finish them with
    }
    if (IsTrainingFinished()) {
      Log::Debug("Every output has stopped (oob_early_stopping_window): no iteration added");
      return true;
    }
  }
  // Declared before ScopedFeatureViewGuard so feature-view teardown restores train_data_
  // and train_score_updater_->data() before first-iter rollback runs.
  ScopedFirstIterRollbackGuard first_iter_guard(this);
  ScopedFeatureViewGuard feature_view_guard(this, iter_);
  const bool custom_objective = (gradients != nullptr && hessians != nullptr);
  if (custom_objective && config_->trees_per_gradient > 1) {
    Log::Fatal("trees_per_gradient > 1 is not supported with a custom objective: it would ignore the gradients passed in");
  }
  if (config_->model_shrink_rate > 0.0) {
    if (custom_objective) {
      Log::Fatal("model_shrink_rate > 0 is not supported with custom objectives (objective=none)");
    }
    ValidateModelShrinkPreconditions(*config_);
  }
  const bool use_nesterov = config_->nesterov;
  if (use_nesterov) {
    if (custom_objective) {
      Log::Fatal("nesterov=true is not supported with custom objectives (objective=none).");
    }
    if (Network::num_machines() > 1) {
      Log::Fatal("nesterov=true is not supported with distributed multi-machine training.");
    }
    if (!feature_view_datasets_.empty()) {
      Log::Fatal("nesterov=true is not supported with rotating feature_views.");
    }
  }
#ifdef USE_METAL
  if (!custom_objective) {
    ObjectiveFunction::DeviceGradientSpec spec;
    SampleStrategy::DeviceSampleSpec sample;
    const char* blocker = MetalRoundsBlocker(&spec, &sample);
    if (blocker == nullptr && TrainOneIterMetalRound(spec, sample)) {
      return false;
    }
    if (blocker != nullptr && blocker[0] != '\0' && !warned_metal_host_gradients_) {
      warned_metal_host_gradients_ = true;
      Log::Warning("device_type=metal: gradients and scores are computed on the CPU between trees because of %s. "
                   "Trees still grow on the GPU where they can.", blocker);
    }
  }
  if (metal_round_trainer_ != nullptr) {
    // This iteration runs on the host: rounds queued ahead still use the learner's buffers, and count as never drawn.
    metal_round_trainer_->DropQueued();
  }
#endif  // USE_METAL
  std::vector<double> init_scores(num_tree_per_iteration_, 0.0);
  const double applied_shrink_factor = ApplyModelShrinkage();
  // boosting first
  if (gradients == nullptr || hessians == nullptr) {
    // under trees_per_gradient > 1 the iterations of a batch share the gradients of its first
    bool fresh_gradients = gradient_batch_left_ == 0 || config_->trees_per_gradient == 1;
    if (config_->trees_per_gradient > 1 && Network::num_machines() > 1) {
      // new labels on one machine end its batch only, and the gradients can hold sums over all machines
      fresh_gradients = Network::GlobalSyncUpByMax(fresh_gradients ? 1 : 0) != 0;
    }
    if (fresh_gradients) {
      if (models_.empty()) {
        first_iter_guard.Arm();
        boost_from_average_bias_.assign(static_cast<size_t>(num_tree_per_iteration_), 0.0);
        boost_from_average_iter_ = 0;
      }
      for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
        init_scores[cur_tree_id] = BoostFromAverage(cur_tree_id, true);
        if (models_.empty()) {
          boost_from_average_bias_[cur_tree_id] = init_scores[cur_tree_id];
        }
      }
      if (models_.empty() && config_->pgbm_leaf_variance) {
        pgbm_init_var_ = 0.0;
      }
      if (use_nesterov && !nesterov_initialized_) {
        InitNesterovBuffers();
      }
      nesterov_use_lookahead_for_grad_ = use_nesterov;
      try {
        Boosting();
      } catch (...) {
        nesterov_use_lookahead_for_grad_ = false;
        throw;
      }
      nesterov_use_lookahead_for_grad_ = false;
      CheckGradientNormForDivergence(gradients_pointer_);
      // Snapshot unmodified objective gradients before GOSS/MVS/row_mult/Langevin alter them in place
      const bool need_raw_grad_snapshot =
          use_nesterov && config_->nesterov_restart && nesterov_k_ > 0 &&
          (config_->langevin || data_sample_strategy_->IsHessianChange() || data_sample_strategy_->HasRowMult());
      if (need_raw_grad_snapshot) {
        const size_t total_g = static_cast<size_t>(num_data_) * static_cast<size_t>(num_tree_per_iteration_);
        #ifdef USE_CUDA
        if (boosting_on_gpu_) {
          if (nesterov_raw_grad_cuda_.Size() < total_g) {
            nesterov_raw_grad_cuda_.Resize(total_g);
          }
          if (total_g > 0) {
            CopyFromCUDADeviceToCUDADevice<score_t>(nesterov_raw_grad_cuda_.RawData(), gradients_pointer_,
                                                    total_g, __FILE__, __LINE__);
          }
        } else {
        #endif  // USE_CUDA
          nesterov_raw_grad_host_.resize(total_g);
          if (total_g > 0) {
            std::memcpy(nesterov_raw_grad_host_.data(), gradients_pointer_, total_g * sizeof(score_t));
          }
        #ifdef USE_CUDA
        }
        #endif  // USE_CUDA
      }
      if (config_->langevin) {
        ApplyLangevinNoise(gradients_pointer_);
        objective_function_->ZeroMissingLabelNoise(gradients_pointer_);
      }
      gradient_batch_left_ = config_->trees_per_gradient;
    }
    gradients = gradients_pointer_;
    hessians = hessians_pointer_;
  } else {
    // use customized objective function
    // the check below fails unless objective=custom is provided in the parameters on Booster creation
    CHECK(objective_function_ == nullptr);
    if (models_.empty()) {
      first_iter_guard.Arm();
    }
    if (config_->use_quantized_grad) {
      // Quantized training packs each hessian into an unsigned bit field (the 16-bit packed histograms and the
      // (grad << 32) | hess root sums), so a negative one silently corrupts the sums: a contiguous run of them gave
      // a single-leaf tree where full precision splits. Built-in objectives never produce one; refuse custom ones.
      const int64_t total_size = static_cast<int64_t>(num_data_) * num_tree_per_iteration_;
      int64_t num_negative = 0;
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) reduction(+:num_negative)
      for (int64_t i = 0; i < total_size; ++i) {
        num_negative += hessians[i] < 0.0f ? 1 : 0;
      }
      if (num_negative > 0) {
        Log::Fatal("The custom objective returned %s negative hessians; quantized gradients (quant_mode=%s) need "
                   "non-negative hessians. Return non-negative hessians or set quant_mode=none.",
                   std::to_string(num_negative).c_str(), config_->quant_mode.c_str());
      }
    }
    if (data_sample_strategy_->IsHessianChange() || config_->langevin) {
      // copy customized gradients when GOSS/MVS or Langevin modifies buffers in place
      const int64_t total_size = static_cast<int64_t>(num_data_) * num_tree_per_iteration_;
      if (static_cast<int64_t>(gradients_.size()) < total_size) {
        gradients_.resize(static_cast<size_t>(total_size));
        hessians_.resize(static_cast<size_t>(total_size));
      }
      gradients_pointer_ = gradients_.data();
      hessians_pointer_ = hessians_.data();
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (int64_t i = 0; i < total_size; ++i) {
        gradients_[i] = gradients[i];
        hessians_[i] = hessians[i];
      }
      gradients = gradients_pointer_;
      hessians = hessians_pointer_;
      if (config_->langevin) {
        ApplyLangevinNoise(gradients_pointer_);
      }
    }
  }

#ifdef USE_CUDA
  // trees_per_gradient > 1: the batch's next trees share these gradients, so grow several at once. The first
  // iteration of the model stays sequential (it carries the initial score)
  if (!grown_rounds_.empty()) {
    return AddGrownRound();
  }
  // A draw that happens to take every row ends the sampler's redrawing, a state the trees grown ahead cannot
  // share. Group only where that is very unlikely: with 30 rows out of the bag in expectation, one draw takes
  // every row with probability at most exp(-30). A bound on the chance, not a guarantee of a partial bag
  const bool bag_never_full = config_->bagging_freq == 0 || config_->bagging_fraction >= 1.0 ||
      num_data_ * (1.0 - config_->bagging_fraction) >= 30.0;
  if (config_->trees_per_gradient > 1 && !custom_objective && bag_never_full &&
      models_.size() >= static_cast<size_t>(num_tree_per_iteration_) && train_data_->num_features() > 0 &&
      !(config_->ResolvedQuantMode() == QuantMode::kFixedPoint && FalcataPlan::Get().quant_ef) &&
      // the batch slots' learners keep the ridge and skip ridge retries
      !QuantRidgeOff() &&
      !(config_->ResolvedQuantMode() == QuantMode::kFixedPoint && NumOutputPerIteration() == 1 && !ModelHasSplit() &&
        RidgeRetriesUsed() < RidgeRetryBudget()) &&
      // extra_trees with quantized gradients: a slot's tree can differ from the sequential one
      !(config_->extra_trees && config_->ResolvedQuantMode() != QuantMode::kNone) &&
      Network::num_machines() == 1 && ForestGrowthUsable()) {
    const int rounds = std::min(gradient_batch_left_, config_->num_iterations - iter_);
    if (rounds >= 2 && GrowBatchRounds(rounds)) {
      return AddGrownRound();
    }
  }
#endif  // USE_CUDA

  // bagging logic
  if (!config_->bagging_by_query) {
    data_sample_strategy_->Bagging(
        iter_, tree_learner_.get(),
        (boosting_on_gpu_ || gradients_pointer_ != nullptr) ? gradients_pointer_ : gradients_.data(),
        (boosting_on_gpu_ || hessians_pointer_ != nullptr) ? hessians_pointer_ : hessians_.data());
  }
  SyncBaggingToActiveFeatureView();
  const bool is_use_subset = data_sample_strategy_->is_use_subset();
  const data_size_t bag_data_cnt = data_sample_strategy_->bag_data_cnt();
  const std::vector<data_size_t, Common::AlignmentAllocator<data_size_t, kAlignedSize>>& bag_data_indices = data_sample_strategy_->bag_data_indices();

  if (data_sample_strategy_->HasRowMult()) {
    if (custom_objective && !data_sample_strategy_->IsHessianChange()) {
      const size_t total_size = static_cast<size_t>(num_data_) * static_cast<size_t>(num_tree_per_iteration_);
      if (gradients_.size() < total_size) {
        gradients_.resize(total_size);
        hessians_.resize(total_size);
      }
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (int64_t i = 0; i < static_cast<int64_t>(total_size); ++i) {
        gradients_[i] = gradients[i];
        hessians_[i] = hessians[i];
      }
      gradients_pointer_ = gradients_.data();
      hessians_pointer_ = hessians_.data();
      gradients = gradients_pointer_;
      hessians = hessians_pointer_;
    }
    ApplyRowMultToGradients(const_cast<score_t*>(gradients), const_cast<score_t*>(hessians));
  }

  if (objective_function_ == nullptr && is_use_subset && bag_data_cnt < num_data_ && !boosting_on_gpu_ && !data_sample_strategy_->IsHessianChange()) {
    ResetGradientBuffers();
  }

  if (oob_early_stopping_.enabled()) {
    const data_size_t* bag = bag_data_cnt < num_data_ ? bag_data_indices.data() : nullptr;
#ifdef USE_CUDA
    if (bag != nullptr && boosting_on_gpu_) {
      bag = data_sample_strategy_->cuda_bag_data_indices().RawData();
    }
#endif  // USE_CUDA
    OOBLossBefore(bag, bag_data_cnt);
  }

#ifdef USE_CUDA
  if (!custom_objective && MulticlassConcurrentUsable()) {
    const bool was_first_iter = models_.empty();
    const bool done = TrainOneIterMulticlassConcurrent(gradients, hessians, &init_scores);
    if (done) {
      if (was_first_iter) {
        OOBLossAfter();  // the constant trees stay as the first iteration
        shrink_factors_.push_back(applied_shrink_factor);
      } else {
        if (applied_shrink_factor != 1.0 && !models_.empty()) {
          ScaleExistingModel(1.0 / applied_shrink_factor);
        }
        OOBLossAfter(true);
      }
    } else {
      OOBLossAfter();
      shrink_factors_.push_back(applied_shrink_factor);
    }
    first_iter_guard.Dismiss();
    return done;
  }
  if (multiclass_trainer_ != nullptr) {
    multiclass_trainer_.reset();
  }
#elif defined(USE_METAL)
  if (!custom_objective && MetalMulticlassConcurrentUsable()) {
    const bool was_first_iter = models_.empty();
    const bool done = TrainOneIterMetalMulticlassConcurrent(gradients, hessians, &init_scores);
    if (done) {
      if (was_first_iter) {
        shrink_factors_.push_back(applied_shrink_factor);
      } else if (applied_shrink_factor != 1.0 && !models_.empty()) {
        ScaleExistingModel(1.0 / applied_shrink_factor);
      }
    } else {
      shrink_factors_.push_back(applied_shrink_factor);
    }
    first_iter_guard.Dismiss();
    return done;
  }
  if (metal_multiclass_trainer_ != nullptr) {
    metal_multiclass_trainer_.reset();
  }
#else
  (void)custom_objective;
#endif  // USE_CUDA / USE_METAL

  // Under Nesterov AGB, save f_{t-1} and stage lookahead G_{t-1} into score updaters so
  // RenewTreeOutputForClass and UpdateScore compute f_t = G_{t-1} + eta * T_t natively.
  if (use_nesterov) {
    nesterov_f_prev_train_->CopyFrom(*train_score_updater_);
    train_score_updater_->CopyFrom(*nesterov_g_train_);
    for (size_t v = 0; v < valid_score_updater_.size(); ++v) {
      nesterov_f_prev_valid_[v]->CopyFrom(*valid_score_updater_[v]);
      valid_score_updater_[v]->CopyFrom(*nesterov_g_valid_[v]);
    }
  }

  // Distributed learners exchange histograms inside Train: every machine must make the same
  // grow-or-skip decision, so synchronize the bag count across all workers unconditionally
  // (even if only a subset of workers have row_mult set).
  const int64_t global_bag_data_cnt =
      Network::num_machines() > 1
          ? Network::GlobalSyncUpBySum(static_cast<int64_t>(bag_data_cnt))
          : static_cast<int64_t>(bag_data_cnt);
  bool should_continue = false;
  last_tree_ridge_active_ = false;
  for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
    const size_t offset = static_cast<size_t>(cur_tree_id) * num_data_;
    std::unique_ptr<Tree> new_tree;
    if (class_need_train_[cur_tree_id] && train_data_->num_features() > 0 &&
        global_bag_data_cnt > 0) {
      auto grad = gradients + offset;
      auto hess = hessians + offset;
      // need to copy gradients for bagging subset.
      if (is_use_subset && bag_data_cnt < num_data_ && !boosting_on_gpu_) {
        score_t* in_bag_grad = gradients_pointer_ + offset;
        score_t* in_bag_hess = hessians_pointer_ + offset;
        if (config_->trees_per_gradient > 1 || use_nesterov) {
          subset_gradients_.resize(bag_data_cnt);
          subset_hessians_.resize(bag_data_cnt);
          in_bag_grad = subset_gradients_.data();
          in_bag_hess = subset_hessians_.data();
        }
        for (int i = 0; i < bag_data_cnt; ++i) {
          in_bag_grad[i] = grad[bag_data_indices[i]];
          in_bag_hess[i] = hess[bag_data_indices[i]];
        }
        grad = in_bag_grad;
        hess = in_bag_hess;
      }
      bool is_first_tree = models_.size() < static_cast<size_t>(num_tree_per_iteration_);
      #ifdef USE_CUDA
      if (objective_function_ != nullptr) {
        ObjectiveFunction::CUDAPrecomputedGradMinMax mm;
        if (!data_sample_strategy_->HasRowMult() &&
            !data_sample_strategy_->IsHessianChange() &&
            !config_->langevin &&
            !IsFeatureNeutralActive() &&
            objective_function_->GetPrecomputedGradMinMax(cur_tree_id, &mm) &&
            mm.for_gradients == grad && mm.for_hessians == hess && mm.num_data == num_data_) {
          tree_learner_->SetPrecomputedGradMinMax(
            mm.grad_min_blocks, mm.grad_max_blocks, mm.hess_min_blocks, mm.hess_max_blocks,
            mm.for_gradients, mm.for_hessians, mm.num_data, mm.num_blocks, 0);
        } else {
          tree_learner_->SetPrecomputedGradMinMax(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0);
        }
      }
      #endif  // USE_CUDA
      if (static_cast<size_t>(cur_tree_id) < next_iter_shared_feature_samples_.size() &&
          !next_iter_shared_feature_samples_[static_cast<size_t>(cur_tree_id)].empty()) {
        tree_learner_->SetNextTreeFeatureSample(
            next_iter_shared_feature_samples_[static_cast<size_t>(cur_tree_id)]);
      }
      tree_learner_->SetNextQuantEfSlot(cur_tree_id);
      new_tree.reset(TrainTreeRidgeFallback(grad, hess, is_first_tree));
    }
    if (!new_tree) {
      new_tree.reset(new Tree(2, false, false));
    }

    if (new_tree->num_leaves() > 1) {
      should_continue = true;
      auto score_ptr = train_score_updater_->score() + offset;
      auto residual_getter = [score_ptr](const label_t* label, int i) {return static_cast<double>(label[i]) - score_ptr[i]; };
      tree_learner_->RenewTreeOutputForClass(cur_tree_id, new_tree.get(), objective_function_, residual_getter,
                                             num_data_, bag_data_indices.data(), bag_data_cnt, score_ptr);
      if (config_->pgbm_leaf_variance) {
        tree_learner_->ComputePGBMLeafVariance(new_tree.get());
      }
      // shrinkage by learning rate
      new_tree->Shrinkage(TreeShrinkage());
      // update score
      UpdateScore(new_tree.get(), cur_tree_id);
      if (std::fabs(init_scores[cur_tree_id]) > kEpsilon) {
        const double prev_shrink = new_tree->shrinkage();
        new_tree->AddBias(init_scores[cur_tree_id]);
        if (config_->boosting == std::string("dart")) {
          new_tree->SetShrinkage(prev_shrink);
        }
      }
    } else {
      // only add default score one-time
      if (models_.size() < static_cast<size_t>(num_tree_per_iteration_)) {
        const bool already_boosted_from_avg =
            config_->boost_from_average || (train_data_ != nullptr && train_data_->num_features() == 0);
        if (objective_function_ != nullptr && !already_boosted_from_avg && !train_score_updater_->has_init_score()) {
          const uint8_t* row_mult = (data_sample_strategy_ != nullptr) ? data_sample_strategy_->host_row_mult() : nullptr;
          init_scores[cur_tree_id] = ObtainAutomaticInitialScore(objective_function_, cur_tree_id, row_mult);
          if (static_cast<int>(boost_from_average_bias_.size()) < num_tree_per_iteration_) {
            boost_from_average_bias_.assign(static_cast<size_t>(num_tree_per_iteration_), 0.0);
          }
          boost_from_average_bias_[cur_tree_id] = init_scores[cur_tree_id];
          // updates scores
          train_score_updater_->AddScore(init_scores[cur_tree_id], cur_tree_id);
          for (auto& score_updater : valid_score_updater_) {
            score_updater->AddScore(init_scores[cur_tree_id], cur_tree_id);
          }
        }
        new_tree->AsConstantTree(init_scores[cur_tree_id], num_data_);
      } else {
        // extend init_scores with zeros
        new_tree->AsConstantTree(0, num_data_);
      }
      if (config_->pgbm_leaf_variance) {
        new_tree->SetLeafVar(std::vector<double>(static_cast<size_t>(new_tree->num_leaves()), 0.0));
      }
    }
    // add model
    CheckLeafOutputsAreFinite(new_tree.get(), iter_, cur_tree_id);
    PushModelTree(std::move(new_tree));
  }
  next_iter_shared_feature_samples_.clear();
  InvalidateFlatForest();

  if (!should_continue) {
    InvalidateGradientBatch();
    WarnNoSplit();
    if (models_.size() > static_cast<size_t>(num_tree_per_iteration_)) {
      for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
        PopModelTree();
      }
      if (applied_shrink_factor != 1.0) {
        ScaleExistingModel(1.0 / applied_shrink_factor);
      }
      if (use_nesterov) {
        train_score_updater_->CopyFrom(*nesterov_f_prev_train_);
        for (size_t v = 0; v < valid_score_updater_.size(); ++v) {
          valid_score_updater_[v]->CopyFrom(*nesterov_f_prev_valid_[v]);
        }
      }
      if (objective_function_ != nullptr) {
        objective_function_->OnDiscardIter();
      }
      OOBLossAfter(true);
    } else {
      // The first iteration's constant trees stay as the model's starting score. Count
      // them like any kept iteration (GetCurrentIteration counts models_): rescoring a new
      // training or validation set (ResetTrainingData, AddValidDataset) adds iter_
      // iterations, and a later update() after a parameter reset continues from here.
      if (use_nesterov) {
        ResetNesterovState();
      }
      if (objective_function_ != nullptr) {
        objective_function_->OnCommitIter();
      }
      shrink_factors_.push_back(applied_shrink_factor);
      iter_birth_views_.push_back(train_data_);
      ++iter_;
      OOBLossAfter();
    }
    first_iter_guard.Dismiss();
    return true;
  }

  if (use_nesterov) {
    // O'Donoghue-Candes (2015) adaptive gradient restart: if <grad(G_{t-1}), f_t - f_{t-1}> > 0,
    // reset momentum counter so the next lookahead stays at f_t.
    if (config_->nesterov_restart && nesterov_k_ > 0) {
      const bool used_snapshot =
          config_->langevin || data_sample_strategy_->IsHessianChange() || data_sample_strategy_->HasRowMult();
      const score_t* raw_grad_ptr = gradients_pointer_;
      if (used_snapshot) {
        #ifdef USE_CUDA
        raw_grad_ptr = boosting_on_gpu_ ? nesterov_raw_grad_cuda_.RawData() : nesterov_raw_grad_host_.data();
        #else
        raw_grad_ptr = nesterov_raw_grad_host_.data();
        #endif  // USE_CUDA
      }
      const uint8_t* nesterov_rm = nullptr;
      if (data_sample_strategy_ != nullptr && data_sample_strategy_->HasRowMult()) {
        #ifdef USE_CUDA
        nesterov_rm = boosting_on_gpu_ ? data_sample_strategy_->cuda_row_mult()
                                       : data_sample_strategy_->host_row_mult();
        #else
        nesterov_rm = data_sample_strategy_->host_row_mult();
        #endif  // USE_CUDA
      }
      double grad_dot = 0.0;
      bool metal_dot_done = false;
      #ifdef USE_METAL
      if (config_->device_type == std::string("metal") && nesterov_rm == nullptr) {
        metal_dot_done = metal::MetalNesterovGradDot(
            static_cast<int64_t>(train_score_updater_->score_size()),
            train_score_updater_->score(),
            nesterov_f_prev_train_->score(),
            raw_grad_ptr,
            &grad_dot);
      }
      #endif  // USE_METAL
      if (!metal_dot_done) {
        grad_dot = train_score_updater_->NesterovGradDot(*nesterov_f_prev_train_, raw_grad_ptr, nesterov_rm);
      }
      if (!std::isfinite(grad_dot) || grad_dot > 0.0) {
        nesterov_k_ = 0;
      }
    }
    ++nesterov_k_;
    double beta_t = 0.0;
    if (nesterov_k_ > 1) {
      if (config_->nesterov_schedule == std::string("constant")) {
        beta_t = config_->nesterov_max_momentum;
      } else {
        const double sched = static_cast<double>(nesterov_k_ - 1) / static_cast<double>(nesterov_k_ + 2);
        beta_t = std::min(config_->nesterov_max_momentum, sched);
      }
    }
    auto update_lookahead = [&](ScoreUpdater* g_upd, const ScoreUpdater& cur_f, const ScoreUpdater& prev_f) {
      #ifdef USE_METAL
      if (config_->device_type == std::string("metal") &&
          metal::MetalNesterovUpdateLookahead(
              static_cast<int64_t>(g_upd->score_size()),
              cur_f.score(),
              prev_f.score(),
              beta_t,
              g_upd->mutable_score())) {
        return;
      }
      #endif  // USE_METAL
      g_upd->NesterovUpdateLookahead(cur_f, prev_f, beta_t);
    };
    update_lookahead(nesterov_g_train_.get(), *train_score_updater_, *nesterov_f_prev_train_);
    for (size_t v = 0; v < valid_score_updater_.size(); ++v) {
      update_lookahead(nesterov_g_valid_[v].get(), *valid_score_updater_[v], *nesterov_f_prev_valid_[v]);
    }
    const bool prev_had_momentum = !nesterov_iter_betas_.empty() && nesterov_iter_betas_.back() > 0.0;
    nesterov_iter_betas_.push_back(beta_t);
    nesterov_iter_ks_.push_back(nesterov_k_);
    for (int c = 0; c < num_tree_per_iteration_; ++c) {
      nesterov_tree_applied_w_.push_back(1.0);
    }
    // O(1) bookkeeping: defer backward tree-weight reconstruction to FlushLazyShrinkage()!
    if (prev_had_momentum) {
      has_pending_lazy_shrink_.store(true, std::memory_order_release);
    }
  }

  if (objective_function_ != nullptr) {
    objective_function_->OnCommitIter();
  }
  CountBatchIteration();
  shrink_factors_.push_back(applied_shrink_factor);
  iter_birth_views_.push_back(train_data_);
  ++iter_;
  OOBLossAfter();
  first_iter_guard.Dismiss();
  return false;
}

#ifdef USE_CUDA
bool GBDT::ForestGrowthUsable(const Config* config) const {
  const FalcataPlan& plan = FalcataPlan::Get();
  const Config& judged = config != nullptr ? *config : *config_;
  const bool cegb = !(judged.cegb_tradeoff >= 1.0f && judged.cegb_penalty_split <= 0.0f &&
                      judged.cegb_penalty_feature_coupled.empty() && judged.cegb_penalty_feature_lazy.empty());
  const bool shared_stream_bynode = judged.feature_fraction_bynode < 1.0 &&
      (!plan.level_bynode_masks || !judged.interaction_constraints_vector.empty());
  // the batched forest trainer uses plain row bagging keyed by round (every round re-bags, or none does);
  // query bagging and balanced bagging use their own device samplers outside ForestGrowth
  const bool bagging = judged.bagging_freq > 0 && judged.bagging_fraction < 1.0;
  const bool keyed_bags = !judged.bagging_by_query && judged.pos_bagging_fraction >= 1.0 &&
      judged.neg_bagging_fraction >= 1.0 && (!bagging || judged.bagging_freq == 1);
  // a round's out-of-bag rows are scored after the group is grown, against the original columns (see
  // RestoreTrainOriginalColumnView); with every column in each tree's view any slot's view serves as well
  const bool oob_view = judged.feature_fraction >= 1.0 ||
      (train_data_->has_cuda_column_data() && train_data_->cuda_column_data()->has_original_column_view());
  return plan.forest_batched && feature_view_datasets_.empty() &&
         judged.device_type == std::string("cuda") && judged.num_gpu <= 1 && oob_view &&
         boosting_on_gpu_ && judged.data_sample_strategy == std::string("bagging") && !judged.linear_tree &&
         !(data_sample_strategy_ != nullptr && data_sample_strategy_->HasRowMult()) &&
         judged.forcedsplits_filename.empty() && judged.tree_mode != std::string("vector_leaf") && !cegb &&
         !shared_stream_bynode && keyed_bags && !(plan.compact_prefill && !plan.compact_prefill_dt) &&
         CUDAForestTrainer::Supports(tree_learner_.get());
}

void GBDT::RestoreTrainOriginalColumnView() const {
  if (!train_data_->has_cuda_column_data()) {
    return;
  }
  CUDAColumnData* columns = const_cast<CUDAColumnData*>(train_data_->cuda_column_data());
  if (columns->packed_column_view_active() && columns->has_original_column_view()) {
    columns->RestoreOriginalColumnView();
  }
}

bool GBDT::SameButLearningRate(const Config& a, const Config& b) {
  const auto without = [](const Config& config) {
    std::string dump = config.ToString();
    const size_t begin = dump.find("[learning_rate: ");
    if (begin != std::string::npos) {
      dump.erase(begin, dump.find('\n', begin) - begin);
    }
    return dump;
  };
  // trees_per_gradient and auto-provenance flags are not part of ToString
  return a.trees_per_gradient == b.trees_per_gradient &&
         a.quant_bins_from_auto == b.quant_bins_from_auto &&
         a.quant_train_renew_leaf_from_auto == b.quant_train_renew_leaf_from_auto &&
         without(a) == without(b);
}

void GBDT::ReleaseGrowthSlots() {
  DropGrownRounds();
  batch_trainer_.reset();
}

void GBDT::DropGrownRounds() {
  if (!grown_rounds_.empty()) {
    batch_trainer_->RewindTo(grown_rounds_.front().first_job);
    grown_rounds_.clear();
  }
}

bool GBDT::GrowBatchRounds(int rounds) {
  std::vector<int> trained;
  for (int c = 0; c < num_tree_per_iteration_; ++c) {
    if (class_need_train_[c]) {
      trained.push_back(c);
    }
  }
  const int per_round = static_cast<int>(trained.size());
  // the trees grown together: cuda_plan key forest_group, by default 8 (more gains little and costs slot memory)
  const int group = FalcataPlan::Get().forest_group > 0 ? FalcataPlan::Get().forest_group : 8;
  if (per_round == 0) {
    return false;
  }
  // Ensure any prior multiclass concurrent stream routing is disabled before borrowing tree_learner_.
  multiclass_trainer_.reset();
  rounds = std::min(rounds, std::max(2, group / per_round));
  if (batch_trainer_ == nullptr) {
    batch_trainer_.reset(new CUDAForestTrainer(config_.get(), train_data_, is_constant_hessian_, boosting_on_gpu_,
                                               tree_learner_.get()));
  }
  if (batch_trainer_->memory_low()) {
    batch_trainer_->DropSlots(std::max(per_round, batch_trainer_->num_slots() / 2));
  }
  rounds = std::min(rounds, batch_trainer_->EnsureSlots(rounds * per_round) / per_round);
  if (rounds < 2) {
    return false;
  }
  // the learner may hold the first tree's gradient range: the slots compute their own
  static_cast<CUDASingleGPUTreeLearner*>(tree_learner_.get())->SetPrecomputedGradMinMax(
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0);
  while (batch_bags_.size() < static_cast<size_t>(rounds)) {
    batch_bags_.emplace_back(new CUDAVector<data_size_t>());
  }
  std::vector<CUDAForestTrainer::Job> jobs;
  std::deque<GrownRound> grown;
  for (int r = 0; r < rounds; ++r) {
    GrownRound round;
    // the bag of iteration iter_ + r as sequential training draws it, copied (every row, in-bag first)
    data_sample_strategy_->Bagging(iter_ + r, tree_learner_.get(), gradients_.data(), hessians_.data());
    round.bag_cnt = data_sample_strategy_->bag_data_cnt();
    if (round.bag_cnt < num_data_) {
      CUDAVector<data_size_t>& copy = *batch_bags_[r];
      if (copy.Size() < static_cast<size_t>(num_data_)) {
        copy.Resize(static_cast<size_t>(num_data_));
      }
      CopyFromCUDADeviceToCUDADevice<data_size_t>(copy.RawData(),
          data_sample_strategy_->cuda_bag_data_indices().RawData(), static_cast<size_t>(num_data_), __FILE__, __LINE__);
      round.bag = copy.RawData();
    }
    round.trees.resize(num_tree_per_iteration_);
    round.slots.assign(num_tree_per_iteration_, -1);
    round.first_job = static_cast<int>(jobs.size());
    for (int k = 0; k < per_round; ++k) {
      const size_t offset = static_cast<size_t>(trained[k]) * num_data_;
      round.slots[trained[k]] = r * per_round + k;
      jobs.push_back({r * per_round + k, round.bag, round.bag_cnt, gradients_pointer_ + offset,
                      hessians_pointer_ + offset, trained[k]});
    }
    grown.push_back(std::move(round));
  }
  std::vector<std::unique_ptr<Tree>> trees;
  try {
    batch_trainer_->Train(jobs, &trees);
  } catch (...) {
    batch_trainer_->RewindTo(0);  // no iteration of a failed group is added: the next one grows them again
    throw;
  }
  size_t next = 0;
  for (GrownRound& round : grown) {
    for (const int c : trained) {
      round.trees[c] = std::move(trees[next++]);
    }
  }
  grown_rounds_ = std::move(grown);
  return true;
}

bool GBDT::AddGrownRound() {
  GrownRound round = std::move(grown_rounds_.front());
  grown_rounds_.pop_front();
  if (oob_early_stopping_.enabled()) {
    OOBLossBefore(round.bag, round.bag_cnt);
    SynchronizeCUDADevice(__FILE__, __LINE__);  // the slots add their scores on streams of their own
  }
  bool should_continue = false;
  for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
    std::unique_ptr<Tree> new_tree = std::move(round.trees[cur_tree_id]);
    if (new_tree == nullptr) {
      new_tree.reset(new Tree(2, false, false));
    }
    if (new_tree->num_leaves() > 1) {
      should_continue = true;
      // as TrainOneIter, with the tree's own learner and bag: the slot's partition still holds its leaves
      TreeLearner* const learner = batch_trainer_->learner(round.slots[cur_tree_id]);
      const size_t offset = static_cast<size_t>(cur_tree_id) * num_data_;
      auto score_ptr = train_score_updater_->score() + offset;
      auto residual_getter = [score_ptr](const label_t* label, int i) {return static_cast<double>(label[i]) - score_ptr[i]; };
      learner->RenewTreeOutputForClass(cur_tree_id, new_tree.get(), objective_function_, residual_getter, num_data_,
                                       nullptr, round.bag_cnt, score_ptr);
      new_tree->Shrinkage(TreeShrinkage());
      train_score_updater_->AddScore(learner, new_tree.get(), cur_tree_id);
      if (round.bag != nullptr && num_data_ - round.bag_cnt > 0) {
        // the view in force is the last grown tree's: the out-of-bag walk needs every column
        RestoreTrainOriginalColumnView();
        train_score_updater_->AddScore(new_tree.get(), round.bag + round.bag_cnt, num_data_ - round.bag_cnt,
                                       cur_tree_id);
      }
      for (auto& score_updater : valid_score_updater_) {
        score_updater->AddScore(new_tree.get(), cur_tree_id);
      }
    } else {
      new_tree->AsConstantTree(0, num_data_);
    }
    CheckLeafOutputsAreFinite(new_tree.get(), iter_, cur_tree_id);
    PushModelTree(std::move(new_tree));
  }
  InvalidateFlatForest();
  if (!should_continue) {
    InvalidateGradientBatch();
    WarnNoSplit();
    for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
      PopModelTree();
    }
    OOBLossAfter(true);
    return true;
  }
  CountBatchIteration();
  iter_birth_views_.push_back(train_data_);
  ++iter_;
  OOBLossAfter();
  if (iter_ >= config_->num_iterations && grown_rounds_.empty()) {
    batch_trainer_.reset();  // the planned iterations are trained: the slots' device memory back
  }
  return false;
}

bool GBDT::MulticlassConcurrentUsable() const {
  if (!FalcataPlan::Get().multiclass_concurrent || !feature_view_datasets_.empty()) {
    return false;
  }
  if (!boosting_on_gpu_ || config_ == nullptr || config_->device_type != std::string("cuda") ||
      config_->num_gpu > 1 || config_->boosting != std::string("gbdt")) {
    return false;
  }
  if (num_tree_per_iteration_ <= 1 || leaf_value_dim_ != 1 || train_data_ == nullptr ||
      train_data_->num_features() <= 0) {
    return false;
  }
  if (objective_function_ == nullptr || objective_function_->IsRenewTreeOutput()) {
    return false;
  }
  if (linear_tree_ || config_->linear_tree || !config_->forcedsplits_filename.empty() ||
      !forced_splits_json_.is_null() || config_->era_split_mode != std::string("none") ||
      config_->nesterov || config_->split_axis != std::string("axis_aligned") ||
      config_->trees_per_gradient > 1 || gradient_batch_left_ > 1 ||
      !next_iter_shared_feature_samples_.empty()) {
    return false;
  }
  if (data_sample_strategy_ == nullptr || data_sample_strategy_->is_use_subset() ||
      config_->bagging_by_query || data_sample_strategy_->IsHessianChange()) {
    return false;
  }
  const data_size_t cur_bag_cnt = data_sample_strategy_->bag_data_cnt();
  if (cur_bag_cnt != num_data_ &&
      !(cur_bag_cnt > 0 &&
        data_sample_strategy_->cuda_bag_data_indices().Size() >= static_cast<size_t>(num_data_))) {
    return false;
  }
  bool need_orig_train_col_view = (cur_bag_cnt < num_data_);
  for (const auto& vsu : valid_score_updater_) {
    if (vsu == nullptr || vsu->mutable_cuda_score() == nullptr) {
      return false;
    }
    if (vsu->num_data() > 0 && (vsu->data() == nullptr || !vsu->data()->has_cuda_column_data())) {
      return false;
    }
    if (vsu->data() == train_data_) {
      need_orig_train_col_view = true;
    }
  }
  if (need_orig_train_col_view &&
      (!FalcataPlan::Get().orig_split_view || !train_data_->has_cuda_column_data() ||
       !train_data_->cuda_column_data()->has_original_column_view())) {
    return false;
  }
  if (!config_->interaction_constraints_vector.empty() || !config_->monotone_constraints.empty()) {
    return false;
  }
  if (CostEfficientGradientBoosting::IsEnable(config_.get())) {
    return false;
  }
  if (config_->use_quantized_grad && config_->quant_train_renew_leaf &&
      config_->tree_growth != std::string("oblivious")) {
    return false;
  }
  if (!CUDAMulticlassTrainer::Supports(tree_learner_.get())) {
    return false;
  }
  int active = 0;
  for (int c = 0; c < num_tree_per_iteration_; ++c) {
    if (class_need_train_[c]) {
      ++active;
    }
  }
  if (active < 2) {
    return false;
  }
  return true;
}

bool GBDT::TrainOneIterMulticlassConcurrent(const score_t* gradients, const score_t* hessians,
                                            std::vector<double>* init_scores) {
  if (multiclass_trainer_ == nullptr) {
    multiclass_trainer_.reset(new CUDAMulticlassTrainer(
        config_.get(), train_data_, is_constant_hessian_, boosting_on_gpu_, tree_learner_.get()));
  }
  const bool is_first_iter = models_.size() < static_cast<size_t>(num_tree_per_iteration_);
  const data_size_t bag_cnt = data_sample_strategy_->bag_data_cnt();
  const data_size_t* bag_indices_dev =
      (bag_cnt < num_data_ && data_sample_strategy_->cuda_bag_data_indices().Size() >= static_cast<size_t>(num_data_))
          ? data_sample_strategy_->cuda_bag_data_indices().RawData()
          : nullptr;
  if (bag_indices_dev != nullptr || !valid_score_updater_.empty()) {
    RestoreTrainOriginalColumnView();
  }
  // Validation datasets are scored concurrently on each slot's stream inside TrainRound BEFORE AddBiasOnStream.
  const bool apply_bias_on_stream = true;
  std::vector<std::unique_ptr<Tree>> trained_trees;
  multiclass_trainer_->TrainRound(gradients, hessians, class_need_train_, is_first_iter,
                                  TreeShrinkage(), *init_scores, apply_bias_on_stream,
                                  train_score_updater_.get(), &trained_trees,
                                  bag_indices_dev, bag_cnt,
                                  valid_score_updater_.empty() ? nullptr : &valid_score_updater_);

  bool should_continue = false;
  for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
    std::unique_ptr<Tree> new_tree = std::move(trained_trees[cur_tree_id]);
    if (new_tree == nullptr) {
      new_tree.reset(new Tree(2, false, false));
    }
    if (new_tree->num_leaves() > 1) {
      should_continue = true;
      CHECK(new_tree->is_cuda_tree());
      if (is_first_iter && config_->boosting == std::string("dart") &&
          std::fabs((*init_scores)[cur_tree_id]) > kEpsilon) {
        new_tree->SetShrinkage(TreeShrinkage());
      }
    } else {
      if (is_first_iter) {
        const bool already_boosted_from_avg =
            config_->boost_from_average || (train_data_ != nullptr && train_data_->num_features() == 0);
        if (objective_function_ != nullptr && !already_boosted_from_avg && !train_score_updater_->has_init_score()) {
          (*init_scores)[cur_tree_id] = ObtainAutomaticInitialScore(
              objective_function_, cur_tree_id, data_sample_strategy_->host_row_mult());
          if (static_cast<int>(boost_from_average_bias_.size()) < num_tree_per_iteration_) {
            boost_from_average_bias_.assign(static_cast<size_t>(num_tree_per_iteration_), 0.0);
          }
          boost_from_average_bias_[cur_tree_id] = (*init_scores)[cur_tree_id];
          train_score_updater_->AddScore((*init_scores)[cur_tree_id], cur_tree_id);
          for (auto& score_updater : valid_score_updater_) {
            score_updater->AddScore((*init_scores)[cur_tree_id], cur_tree_id);
          }
        }
        new_tree->AsConstantTree((*init_scores)[cur_tree_id], num_data_);
      } else {
        new_tree->AsConstantTree(0, num_data_);
      }
    }
    CheckLeafOutputsAreFinite(new_tree.get(), iter_, cur_tree_id);
    PushModelTree(std::move(new_tree));
  }
  InvalidateFlatForest();

  if (!should_continue) {
    InvalidateGradientBatch();
    WarnNoSplit();
    if (models_.size() > static_cast<size_t>(num_tree_per_iteration_)) {
      for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
        PopModelTree();
      }
    } else {
      iter_birth_views_.push_back(train_data_);
      ++iter_;
    }
    return true;
  }

  CountBatchIteration();
  iter_birth_views_.push_back(train_data_);
  ++iter_;
  return false;
}

bool GBDT::TryTrainManyItersDecoupled(int num_iters, bool stop_on_empty_tree,
                                      int* out_completed_iters, bool* out_produced_empty) {
  // Decline speculative decoupled execution when immediate stop_on_empty_tree is requested
  // (avoids advancing RNG/counters/quant_ef residuals past an early stump stop).
  if (num_iters < 2 || stop_on_empty_tree || !MulticlassConcurrentUsable()) {
    return false;
  }
  if (objective_function_ == nullptr || !objective_function_->SupportsSingleTargetCUDAGradient()) {
    return false;
  }
  if (train_score_updater_ == nullptr || train_score_updater_->mutable_cuda_score() == nullptr) {
    return false;
  }
  if (Network::num_machines() > 1 || FalcataDebug().diag) {
    return false;
  }
  // Require all targets active so quant_ef slot indexing (discretizer % num_classes) is strictly disjoint.
  for (int c = 0; c < num_tree_per_iteration_; ++c) {
    if (!class_need_train_[c]) {
      return false;
    }
  }
  // Decoupled multi-round path runs on full rows without bagging/row_mult/shrink/langevin/grad-batching.
  const bool bagging_configured =
      config_->bagging_freq > 0 &&
      (config_->bagging_fraction < 1.0 || config_->pos_bagging_fraction < 1.0 ||
       config_->neg_bagging_fraction < 1.0);
  if (bagging_configured || data_sample_strategy_->HasRowMult() ||
      data_sample_strategy_->bag_data_cnt() != num_data_ ||
      config_->model_shrink_rate > 0.0 || config_->trees_per_gradient > 1 ||
      gradient_batch_left_ > 0 || config_->langevin || IsFeatureNeutralActive() ||
      config_->pgbm_leaf_variance) {
    return false;
  }

  Common::FunctionTimer fun_timer("GBDT::TryTrainManyItersDecoupled", global_timer);
  FlushLazyShrinkage();
  if (!valid_score_updater_.empty()) {
    RestoreTrainOriginalColumnView();
  }

  // Pre-allocate slots and decoupled grad/hess buffers BEFORE mutating any scores or running iters.
  if (multiclass_trainer_ == nullptr) {
    multiclass_trainer_.reset(new CUDAMulticlassTrainer(
        config_.get(), train_data_, is_constant_hessian_, boosting_on_gpu_, tree_learner_.get()));
  }
  if (multiclass_trainer_->PrepareDecoupledSlots(num_tree_per_iteration_) < 1) {
    return false;
  }

  const auto rebuild_scores_from_models = [&]() {
    const int start_iter = init_iterations_need_scoring_ ? 0 : num_init_iteration_;
    const int end_iter = num_init_iteration_ + iter_;
    train_score_updater_ = CreateScoreUpdater(train_data_, boosting_on_gpu_);
    if (refitted_dropped_init_score_) {
      train_score_updater_->ZeroScores();
    }
    AddModelScoresToUpdater(train_score_updater_.get(), train_data_, start_iter, end_iter);
    for (size_t v = 0; v < valid_score_updater_.size(); ++v) {
      const Dataset* vdata = valid_score_updater_[v]->data();
      valid_score_updater_[v] = CreateScoreUpdater(vdata, boosting_on_gpu_);
      if (refitted_dropped_init_score_) {
        valid_score_updater_[v]->ZeroScores();
      }
      AddModelScoresToUpdater(valid_score_updater_[v].get(), vdata, start_iter, end_iter);
    }
  };

  const auto is_divergence_check_iter = [](const int cur_iter) {
    return cur_iter >= kDivergenceWarmupIters &&
           ((cur_iter + 1) / kDivergenceCheckEvery != cur_iter / kDivergenceCheckEvery);
  };

  int completed = 0;
  bool produced_empty = false;
  const auto publish_progress = [&]() {
    if (out_completed_iters != nullptr) {
      *out_completed_iters = completed;
    }
    if (out_produced_empty != nullptr) {
      *out_produced_empty = produced_empty;
    }
  };

  while (completed < num_iters) {
    // 1. If iter 0 has boost_from_average=false & no init_score, or if the current iteration is a
    //    scheduled CheckGradientNormForDivergence check point, execute that single iteration via
    //    standard TrainOneIter so lazy stump init_scores and divergence monitoring match serial 100%.
    const bool need_serial_iter0 =
        models_.empty() && !config_->boost_from_average && !train_score_updater_->has_init_score();
    if (need_serial_iter0 || is_divergence_check_iter(iter_)) {
      produced_empty = TrainOneIter(nullptr, nullptr);
      ++completed;
      publish_progress();
      continue;
    }

    // 2. Compute maximal contiguous decoupled sub-chunk up to the next divergence-check iteration.
    int remaining = num_iters - completed;
    int sub_chunk = remaining;
    if (iter_ < kDivergenceWarmupIters) {
      // First divergence check occurs at iter == kDivergenceWarmupIters + kDivergenceCheckEvery - 1
      // (smallest iter >= kDivergenceWarmupIters where (iter + 1) % kDivergenceCheckEvery == 0).
      const int first_check =
          ((kDivergenceWarmupIters / kDivergenceCheckEvery) + 1) * kDivergenceCheckEvery - 1;
      sub_chunk = std::min(sub_chunk, first_check - iter_);
    } else {
      const int next_check =
          ((iter_ / kDivergenceCheckEvery) + 1) * kDivergenceCheckEvery - 1;
      sub_chunk = std::min(sub_chunk, next_check - iter_);
    }
    if (sub_chunk < 2) {
      produced_empty = TrainOneIter(nullptr, nullptr);
      ++completed;
      publish_progress();
      continue;
    }

    if (multiclass_trainer_ == nullptr) {
      multiclass_trainer_.reset(new CUDAMulticlassTrainer(
          config_.get(), train_data_, is_constant_hessian_, boosting_on_gpu_, tree_learner_.get()));
    }
    if (multiclass_trainer_->PrepareDecoupledSlots(num_tree_per_iteration_) < 1) {
      produced_empty = TrainOneIter(nullptr, nullptr);
      ++completed;
      publish_progress();
      continue;
    }

    std::vector<double> init_scores(static_cast<size_t>(num_tree_per_iteration_), 0.0);
    const bool is_first_iter_overall = models_.empty();
    std::vector<std::vector<std::unique_ptr<Tree>>> trees_by_iter;
    try {
      if (is_first_iter_overall) {
        boost_from_average_bias_.assign(static_cast<size_t>(num_tree_per_iteration_), 0.0);
        for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
          init_scores[static_cast<size_t>(cur_tree_id)] = BoostFromAverage(cur_tree_id, true);
          boost_from_average_bias_[static_cast<size_t>(cur_tree_id)] = init_scores[static_cast<size_t>(cur_tree_id)];
        }
      }
      multiclass_trainer_->TrainDecoupledRounds(
          sub_chunk, num_tree_per_iteration_, objective_function_, is_first_iter_overall,
          TreeShrinkage(), init_scores, train_score_updater_.get(),
          valid_score_updater_.empty() ? nullptr : &valid_score_updater_, &trees_by_iter);

      for (int r = 0; r < sub_chunk; ++r) {
        const bool is_first_iter = models_.size() < static_cast<size_t>(num_tree_per_iteration_);
        bool should_continue = false;
        auto& round_trees = trees_by_iter[static_cast<size_t>(r)];
        // Validate every tree in this round BEFORE mutating models_ so a non-finite failure never
        // leaves a partially committed target group.
        for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
          std::unique_ptr<Tree>& new_tree = round_trees[static_cast<size_t>(cur_tree_id)];
          if (new_tree == nullptr) {
            new_tree.reset(new Tree(2, false, false));
          }
          if (new_tree->num_leaves() > 1) {
            should_continue = true;
            CHECK(new_tree->is_cuda_tree());
          } else if (is_first_iter) {
            new_tree->AsConstantTree(init_scores[static_cast<size_t>(cur_tree_id)], num_data_);
          } else {
            new_tree->AsConstantTree(0, num_data_);
          }
          CheckLeafOutputsAreFinite(new_tree.get(), iter_, cur_tree_id);
        }

        if (!should_continue) {
          InvalidateGradientBatch();
          WarnNoSplit();
          if (is_first_iter) {
            for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
              PushModelTree(std::move(round_trees[static_cast<size_t>(cur_tree_id)]));
            }
            InvalidateFlatForest();
            shrink_factors_.push_back(1.0);
            iter_birth_views_.push_back(train_data_);
            ++iter_;
            objective_function_->OnCommitIter();
          }
          ++completed;
          produced_empty = true;
          publish_progress();
          continue;
        }

        for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
          PushModelTree(std::move(round_trees[static_cast<size_t>(cur_tree_id)]));
        }
        InvalidateFlatForest();
        objective_function_->OnCommitIter();
        CountBatchIteration();
        shrink_factors_.push_back(1.0);
        iter_birth_views_.push_back(train_data_);
        ++iter_;
        ++completed;
        produced_empty = false;
        publish_progress();
      }
    } catch (...) {
      // Unwind safely: release multiclass trainer (which synchronizes streams) and rebuild
      // train/valid scores strictly from the committed models_ prefix.
      multiclass_trainer_.reset();
      if (models_.empty()) {
        boost_from_average_bias_.clear();
        InvalidateGradientBatch();
        pgbm_init_var_ = 0.0;
        if (data_sample_strategy_ != nullptr) {
          data_sample_strategy_->ResetAfterFailedFirstIter();
        }
        if (tree_learner_ != nullptr) {
          tree_learner_->ResetAfterFailedFirstIter();
        }
        for (auto& vl : feature_view_learners_) {
          if (vl != nullptr) {
            vl->ResetAfterFailedFirstIter();
          }
        }
        OnFirstIterRollback();
      }
      rebuild_scores_from_models();
      publish_progress();
      throw;
    }
  }

  return true;
}
#else
bool GBDT::TryTrainManyItersDecoupled(int, bool, int*, bool*) {
  return false;
}
#endif  // USE_CUDA

#ifdef USE_METAL
const char* GBDT::MetalRoundsBlocker(ObjectiveFunction::DeviceGradientSpec* spec,
                                     SampleStrategy::DeviceSampleSpec* sample) const {
  // For comparing with, and testing, the path that computes gradients on the host
  const char* rounds_env = std::getenv("FALCATA_METAL_GPU_ROUNDS");
  if ((rounds_env != nullptr && std::string(rounds_env) == "0") || config_->device_type != std::string("metal") ||
      train_data_ == nullptr || objective_function_ == nullptr || data_sample_strategy_ == nullptr ||
      train_data_->num_features() <= 0) {
    return "";
  }
  if (config_->boosting != std::string("gbdt")) {
    // rf fits every tree to the same gradients, and so needs none of this
    return (config_->boosting == std::string("rf")) ? "" : "the boosting type";
  }
  if (leaf_value_dim_ != 1) return "the tree mode";
  if (objective_function_->IsRenewTreeOutput()) return "an objective that fits its leaf values again after each tree";
  if (Network::num_machines() > 1) return "distributed training";
  if (!feature_view_datasets_.empty()) return "rotating feature views";
  if (linear_tree_ || config_->linear_tree) return "linear_tree";
  if (!config_->forcedsplits_filename.empty() || !forced_splits_json_.is_null()) return "forced splits";
  if (config_->nesterov) return "nesterov";
  if (config_->langevin) return "langevin";
  if (config_->trees_per_gradient > 1 || gradient_batch_left_ > 1) return "trees_per_gradient";
  if (config_->model_shrink_rate > 0.0) return "model_shrink_rate";
  if (config_->pgbm_leaf_variance) return "pgbm_leaf_variance";
  if (oob_early_stopping_.enabled()) return "out-of-bag early stopping";
  if (IsFeatureNeutralActive() || config_->feature_neutral_lambda > 0.0) return "feature neutralization";
  if (!next_iter_shared_feature_samples_.empty()) return "shared feature samples";
  if (CostEfficientGradientBoosting::IsEnable(config_.get())) return "cegb penalties";
  if (data_sample_strategy_->HasRowMult()) return "row multiplicities";
  if (config_->bagging_by_query && config_->bagging_freq > 0) return "bagging_by_query";
  if (std::find(class_need_train_.begin(), class_need_train_.end(), false) != class_need_train_.end()) {
    return "a class that needs no training";
  }
  SyncObjectiveRowMult();  // another booster on the same objective may have left its class weights there
  if (!objective_function_->GetDeviceGradientSpec(spec)) return "the objective or one of its options";
  // The first iteration always runs on the host: it owns the initial scores and the constant trees.
  if (models_.size() < static_cast<size_t>(num_tree_per_iteration_)) return "";
  if (!data_sample_strategy_->GetDeviceSampleSpec(iter_, sample)) {
    return (config_->data_sample_strategy == std::string("mvs")) ? "data_sample_strategy=mvs" : "";
  }
  // Also if there is a trainer: the kind of sampling may be new, and an iteration on the host may have changed the
  // learner's columns.
  if (!MetalRoundTrainer::Supports(tree_learner_.get(), num_tree_per_iteration_, *sample)) {
    return "the tree growth settings or the kind or size of the data";
  }
  return nullptr;
}

bool GBDT::TrainOneIterMetalRound(const ObjectiveFunction::DeviceGradientSpec& spec,
                                  const SampleStrategy::DeviceSampleSpec& sample) {
  if (metal_round_trainer_ == nullptr) {
    metal_multiclass_trainer_.reset();
    metal_round_trainer_.reset(new MetalRoundTrainer(
        config_.get(), train_data_, is_constant_hessian_, num_tree_per_iteration_, tree_learner_.get()));
    Log::Debug("Boosting rounds run on the GPU: scores and gradients stay in GPU memory.");
  }
  std::vector<std::unique_ptr<Tree>> trees;
  data_size_t num_sampled = num_data_;
  const auto checks_at = [](int iter) { return ChecksGradientsAt(iter, 1); };
  const auto check_gradients = [this](double mean_abs_gradient) { CheckMeanGradientForDivergence(mean_abs_gradient); };
  if (!metal_round_trainer_->TrainRound(spec, *data_sample_strategy_, sample, iter_, TreeShrinkage(),
                                        std::max(1, config_->num_iterations - iter_), train_score_updater_.get(),
                                        checks_at, check_gradients, &trees, &num_sampled)) {
    return false;
  }
  if (sample.kind != SampleStrategy::DeviceSampleSpec::Kind::kAllRows) {
    data_sample_strategy_->OnDeviceSample(iter_, num_sampled);
  }
  for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
    std::unique_ptr<Tree>& tree = trees[static_cast<size_t>(cur_tree_id)];
    if (tree->num_leaves() > 1) {
      tree->Shrinkage(TreeShrinkage());
      for (auto& score_updater : valid_score_updater_) {
        score_updater->AddScore(tree.get(), cur_tree_id);
      }
    } else {
      tree->AsConstantTree(0, num_data_);
    }
    CheckLeafOutputsAreFinite(tree.get(), iter_, cur_tree_id);
    PushModelTree(std::move(tree));
  }
  InvalidateFlatForest();
  InvalidateGradientBatch();
  objective_function_->OnCommitIter();
  shrink_factors_.push_back(1.0);
  iter_birth_views_.push_back(train_data_);
  ++iter_;
  return true;
}

bool GBDT::MetalMulticlassConcurrentUsable() const {
  if (!feature_view_datasets_.empty()) {
    return false;
  }
  if (boosting_on_gpu_ || config_ == nullptr || config_->device_type != std::string("metal") ||
      config_->boosting != std::string("gbdt")) {
    return false;
  }
  if (num_tree_per_iteration_ <= 1 || leaf_value_dim_ != 1 || train_data_ == nullptr ||
      train_data_->num_features() <= 0) {
    return false;
  }
  if (objective_function_ == nullptr || objective_function_->IsRenewTreeOutput()) {
    return false;
  }
  if (linear_tree_ || config_->linear_tree || !config_->forcedsplits_filename.empty() ||
      !forced_splits_json_.is_null() || config_->era_split_mode != std::string("none") ||
      config_->nesterov || config_->split_axis != std::string("axis_aligned") ||
      config_->tree_growth != std::string("leaf_wise") ||
      config_->honest || config_->missing_value_policy != std::string("default_direction") ||
      config_->trees_per_gradient > 1 || gradient_batch_left_ > 1 ||
      config_->post_prune_gamma > 0.0 || config_->pgbm_leaf_variance ||
      !next_iter_shared_feature_samples_.empty()) {
    return false;
  }
  if (data_sample_strategy_ == nullptr || data_sample_strategy_->is_use_subset() ||
      data_sample_strategy_->bag_data_cnt() != num_data_ || config_->bagging_by_query ||
      config_->bagging_freq != 0 || data_sample_strategy_->IsHessianChange() ||
      data_sample_strategy_->host_row_mult() != nullptr) {
    return false;
  }
  if (!config_->interaction_constraints_vector.empty() ||
      (!config_->monotone_constraints.empty() &&
       config_->monotone_constraints_method != std::string("basic"))) {
    return false;
  }
  if (CostEfficientGradientBoosting::IsEnable(config_.get())) {
    return false;
  }
  if (config_->use_quantized_grad && config_->quant_train_renew_leaf) {
    return false;
  }
  if (!MetalMulticlassTrainer::Supports(tree_learner_.get())) {
    return false;
  }
  int active = 0;
  for (int c = 0; c < num_tree_per_iteration_; ++c) {
    if (class_need_train_[c]) {
      ++active;
    }
  }
  return active >= 2;
}

bool GBDT::TrainOneIterMetalMulticlassConcurrent(const score_t* gradients, const score_t* hessians,
                                                 std::vector<double>* init_scores) {
  if (metal_multiclass_trainer_ == nullptr) {
    metal_multiclass_trainer_.reset(new MetalMulticlassTrainer(
        config_.get(), train_data_, is_constant_hessian_, tree_learner_.get()));
  }
  const bool is_first_iter = models_.size() < static_cast<size_t>(num_tree_per_iteration_);
  const bool apply_bias_in_round = valid_score_updater_.empty();
  std::vector<std::unique_ptr<Tree>> trained_trees;
  metal_multiclass_trainer_->TrainRound(gradients, hessians, class_need_train_,
                                        shrinkage_rate_, *init_scores, apply_bias_in_round,
                                        train_score_updater_.get(), &trained_trees);

  bool should_continue = false;
  for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
    std::unique_ptr<Tree> new_tree = std::move(trained_trees[cur_tree_id]);
    if (new_tree == nullptr) {
      new_tree.reset(new Tree(2, false, false));
    }
    if (new_tree->num_leaves() > 1) {
      should_continue = true;
      if (!valid_score_updater_.empty()) {
        for (auto& score_updater : valid_score_updater_) {
          score_updater->AddScore(new_tree.get(), cur_tree_id);
        }
        if (std::fabs((*init_scores)[cur_tree_id]) > kEpsilon) {
          new_tree->AddBias((*init_scores)[cur_tree_id]);
        }
      }
      if (is_first_iter && config_->boosting == std::string("dart") &&
          std::fabs((*init_scores)[cur_tree_id]) > kEpsilon) {
        new_tree->SetShrinkage(shrinkage_rate_);
      }
    } else {
      if (is_first_iter) {
        if (objective_function_ != nullptr && !config_->boost_from_average && !train_score_updater_->has_init_score()) {
          (*init_scores)[cur_tree_id] = ObtainAutomaticInitialScore(objective_function_, cur_tree_id);
          if (static_cast<int>(boost_from_average_bias_.size()) < num_tree_per_iteration_) {
            boost_from_average_bias_.assign(static_cast<size_t>(num_tree_per_iteration_), 0.0);
          }
          boost_from_average_bias_[cur_tree_id] = (*init_scores)[cur_tree_id];
          train_score_updater_->AddScore((*init_scores)[cur_tree_id], cur_tree_id);
          for (auto& score_updater : valid_score_updater_) {
            score_updater->AddScore((*init_scores)[cur_tree_id], cur_tree_id);
          }
        }
        new_tree->AsConstantTree((*init_scores)[cur_tree_id], num_data_);
      } else {
        new_tree->AsConstantTree(0, num_data_);
      }
    }
    CheckLeafOutputsAreFinite(new_tree.get(), iter_, cur_tree_id);
    PushModelTree(std::move(new_tree));
  }
  InvalidateFlatForest();

  if (!should_continue) {
    InvalidateGradientBatch();
    Log::Warning("Stopped training because there are no more leaves that meet the split requirements");
    if (models_.size() > static_cast<size_t>(num_tree_per_iteration_)) {
      for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
        PopModelTree();
      }
      if (objective_function_ != nullptr) {
        objective_function_->OnDiscardIter();
      }
    } else {
      if (objective_function_ != nullptr) {
        objective_function_->OnCommitIter();
      }
      iter_birth_views_.push_back(train_data_);
      ++iter_;
    }
    return true;
  }

  iter_birth_views_.push_back(train_data_);
  ++iter_;
  objective_function_->OnCommitIter();
  return false;
}
#endif  // USE_METAL

bool GBDT::VectorTrainOneIter() {
  Common::FunctionTimer fun_timer("GBDT::TrainOneIter", global_timer);
  // Declared before ScopedFeatureViewGuard so feature-view teardown restores train_data_
  // and train_score_updater_->data() before first-iter rollback runs.
  ScopedFirstIterRollbackGuard first_iter_guard(this);
  ScopedFeatureViewGuard feature_view_guard(this, iter_);
  CHECK_NOTNULL(objective_function_);
  CHECK_EQ(num_tree_per_iteration_, 1);
  // The objective's T gradient planes are consumed in place: plain per-row
  // bagging is index-based on CUDA (is_use_subset is always false), so the
  // gradient buffers are never re-packed. GOSS, query bagging and balanced
  // bagging are gated off by the config layer.
  const double applied_shrink_factor = ApplyModelShrinkage();
  std::vector<double> init_scores(static_cast<size_t>(leaf_value_dim_), 0.0);
  if (models_.empty()) {
    first_iter_guard.Arm();
    boost_from_average_bias_.assign(static_cast<size_t>(leaf_value_dim_), 0.0);
    boost_from_average_iter_ = 0;
    for (int k = 0; k < leaf_value_dim_; ++k) {
      init_scores[static_cast<size_t>(k)] = BoostFromAverage(k, true);
      boost_from_average_bias_[static_cast<size_t>(k)] = init_scores[static_cast<size_t>(k)];
    }
  }
  Boosting();
  score_t* gradients = gradients_pointer_;
  const score_t* hessians = hessians_pointer_;
  CheckGradientNormForDivergence(gradients);
  if (config_->langevin) {
    ApplyLangevinNoise(gradients);
    objective_function_->ZeroMissingLabelNoise(gradients);
  }

  // bagging: draw this iteration's row subset and hand it to the tree
  // learner's data partition (every target's histogram plane reads the same
  // subset through the partition's index list)
  data_sample_strategy_->Bagging(
      iter_, tree_learner_.get(),
      gradients_pointer_ != nullptr ? gradients_pointer_ : gradients_.data(),
      hessians_pointer_ != nullptr ? hessians_pointer_ : hessians_.data());
  SyncBaggingToActiveFeatureView();
  if (tree_learner_->LabelsChangeHistogramLayout()) {
    tree_learner_->ResetTrainingData(train_data_, is_constant_hessian_);
    HandBagToTreeLearner();
  }

  std::unique_ptr<Tree> new_tree;
  if (train_data_->num_features() > 0) {
    const bool is_first_tree = models_.empty();
    #ifdef USE_CUDA
    if (objective_function_ != nullptr) {
      const int max_mm_planes = std::min(leaf_value_dim_, 16);
      ObjectiveFunction::CUDAPrecomputedGradMinMax mm0;
      const bool has_plane0 =
          !config_->langevin &&
          !IsFeatureNeutralActive() &&
          leaf_value_dim_ <= 16 &&
          objective_function_->GetPrecomputedGradMinMax(0, &mm0) &&
          mm0.for_gradients == gradients &&
          mm0.for_hessians == hessians &&
          mm0.num_data == num_data_;
      for (int t = 0; t < max_mm_planes; ++t) {
        ObjectiveFunction::CUDAPrecomputedGradMinMax mmt;
        const score_t* plane_grad = gradients + static_cast<size_t>(t) * num_data_;
        if (has_plane0 &&
            objective_function_->GetPrecomputedGradMinMax(t, &mmt) &&
            mmt.for_gradients == plane_grad &&
            mmt.num_data == num_data_ &&
            mmt.num_blocks == mm0.num_blocks) {
          tree_learner_->SetPrecomputedGradMinMax(
            mmt.grad_min_blocks, mmt.grad_max_blocks,
            mm0.hess_min_blocks, mm0.hess_max_blocks,
            plane_grad, hessians, mmt.num_data, mmt.num_blocks, t);
        } else {
          tree_learner_->SetPrecomputedGradMinMax(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, t);
        }
      }
    }
    #endif  // USE_CUDA
    tree_learner_->SetTrainableTargets(TrainableTargets(objective_function_, leaf_value_dim_));
    new_tree.reset(tree_learner_->Train(gradients, hessians, is_first_tree));
  }
  if (!new_tree) {
    new_tree.reset(new Tree(2, false, false, leaf_value_dim_));
  }

  bool should_continue = false;
  if (new_tree->num_leaves() > 1) {
    should_continue = true;
    if (objective_function_->IsRenewTreeOutput()) {
      tree_learner_->RenewTreeOutputVector(new_tree.get(), objective_function_, train_score_updater_->score());
    }
    new_tree->Shrinkage(shrinkage_rate_);
    UpdateScore(new_tree.get(), 0);
    bool has_init_bias = false;
    for (double b : init_scores) {
      if (std::fabs(b) > kEpsilon) {
        has_init_bias = true;
        break;
      }
    }
    if (has_init_bias) {
      const double prev_shrink = new_tree->shrinkage();
      new_tree->AddBiasVec(init_scores);
      if (config_->boosting == std::string("dart")) {
        new_tree->SetShrinkage(prev_shrink);
      }
    }
  } else {
    if (models_.empty() &&
        !config_->boost_from_average &&
        train_data_->num_features() > 0 &&
        !train_score_updater_->has_init_score() &&
        (std::string(objective_function_->GetName()) == std::string("multi_quantile") ||
         VectorLeafStumpStartsFromAverage(config_.get()))) {
      boost_from_average_bias_.assign(static_cast<size_t>(leaf_value_dim_), 0.0);
      for (int k = 0; k < leaf_value_dim_; ++k) {
        const double b = ObtainAutomaticInitialScore(objective_function_, k);
        init_scores[static_cast<size_t>(k)] = b;
        boost_from_average_bias_[static_cast<size_t>(k)] = b;
        if (std::fabs(b) > kEpsilon) {
          train_score_updater_->AddScore(b, k);
          for (auto& score_updater : valid_score_updater_) {
            score_updater->AddScore(b, k);
          }
        }
      }
    }
    new_tree->AsConstantTreeVec(init_scores, num_data_);
  }
  CheckLeafOutputsAreFinite(new_tree.get(), iter_, 0);
  PushModelTree(std::move(new_tree));
  InvalidateFlatForest();

  if (!should_continue) {
    InvalidateGradientBatch();
    WarnNoSplit();
    if (models_.size() > 1) {
      PopModelTree();
      if (applied_shrink_factor != 1.0) {
        ScaleExistingModel(1.0 / applied_shrink_factor);
      }
    } else {
      shrink_factors_.push_back(applied_shrink_factor);
      iter_birth_views_.push_back(train_data_);
      ++iter_;  // the kept first iteration counts, as in TrainOneIter
    }
    first_iter_guard.Dismiss();
    return true;
  }
  shrink_factors_.push_back(applied_shrink_factor);
  iter_birth_views_.push_back(train_data_);
  ++iter_;
  first_iter_guard.Dismiss();
  return false;
}

void GBDT::RollbackOneIter() {
  if (iter_ <= 0) {
    return;
  }
  if (!completed_nesterov_phases_.empty() &&
      completed_nesterov_phases_.back().end_model_idx >= models_.size()) {
    RollbackToIteration(GetCurrentIteration() - 1);
    return;
  }
  if (nesterov_initialized_ && !nesterov_iter_betas_.empty() &&
      models_.size() > nesterov_start_model_idx_) {
    // Exact Nesterov rollback: materialize, pop last iteration's trees, restore historical
    // per-tree weights from nesterov_iter_betas_, and rescore f and G cleanly.
    FlushLazyShrinkage();
    InvalidateGradientBatch();
    for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
      PopModelTree();
      if (!nesterov_tree_applied_w_.empty()) {
        nesterov_tree_applied_w_.pop_back();
      }
    }
    nesterov_iter_betas_.pop_back();
    nesterov_iter_ks_.pop_back();
    nesterov_k_ = nesterov_iter_ks_.empty() ? 0 : nesterov_iter_ks_.back();
    --iter_;
    if (iter_birth_views_.size() > static_cast<size_t>(iter_)) {
      iter_birth_views_.resize(static_cast<size_t>(iter_));
    }
    if (!shrink_factors_.empty()) {
      shrink_factors_.pop_back();
    }
    RecomputeNesterovTreeWeights();
    RescoreNesterovAfterRollback();
    if (nesterov_iter_betas_.empty()) {
      // Rolled back all the way to nesterov_start_model_idx_: clear Nesterov state so any
      // further rollback cleanly takes the standard non-Nesterov path.
      ResetNesterovState();
    }
    if (iter_ == 0 && models_.empty()) {
      boost_from_average_bias_.clear();
      shrink_factors_.clear();
      pgbm_init_var_ = 0.0;
      ResetLazyShrinkage();
    }
    if (objective_function_ != nullptr) {
      objective_function_->OnRollbackIter();
    }
    SyncQuantRidgeAfterShrink();
    ClampPredictRangeToTotalIters(GetCurrentIteration());
    InvalidateFlatForest();
    return;
  }
  if (nesterov_initialized_) {
    ResetNesterovState();
  }
  // Validate birth view BEFORE mutating any tree or score state (strong exception safety).
  const Dataset* birth_view = FeatureViewForIteration(iter_ - 1);
  InvalidateGradientBatch();
  CHECK_EQ(tree_birth_log_scale_.size(), models_.size());
  CHECK_EQ(tree_materialized_scale_.size(), models_.size());
  const int num_outputs = NumOutputPerIteration();
  // Reset score: materialize each departing tree at its current effective lazy scale
  // in O(1) before subtracting (handles consecutive rollbacks after an intermediate flush).
  for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
    const size_t curr_tree = models_.size() - static_cast<size_t>(num_tree_per_iteration_) + static_cast<size_t>(cur_tree_id);
    const double log_ratio = lazy_log_scale_ - tree_birth_log_scale_[curr_tree];
    #ifdef USE_CUDA
    std::unique_ptr<ScopedGBDTCUDADeviceGuard> cuda_guard;
    if (models_[curr_tree]->is_cuda_tree()) {
      cuda_guard.reset(new ScopedGBDTCUDADeviceGuard(cuda_device_id_));
    }
    #endif  // USE_CUDA
    const double desired_scale = (log_ratio != 0.0) ? std::exp(log_ratio) : 1.0;
    if (std::fabs(desired_scale - tree_materialized_scale_[curr_tree]) >
        1e-15 * std::max(1.0, std::fabs(desired_scale))) {
      if (curr_tree < tree_unscaled_snapshots_.size() && tree_unscaled_snapshots_[curr_tree] != nullptr) {
        models_[curr_tree]->RestoreScaleSnapshot(*tree_unscaled_snapshots_[curr_tree]);
      }
      if (std::fabs(desired_scale - 1.0) > 1e-15) {
        models_[curr_tree]->Shrinkage(desired_scale);
        if (vector_leaf_mode_) {
          if (curr_tree == 0) {
            RestoreVectorLeafLazyBias(models_[curr_tree].get(), desired_scale);
          }
        } else if (curr_tree < static_cast<size_t>(num_outputs) &&
                   curr_tree < boost_from_average_bias_.size()) {
          const double bias = boost_from_average_bias_[curr_tree];
          if (std::fabs(bias) > kEpsilon) {
            models_[curr_tree]->AddBias(bias * (1.0 - desired_scale));
          }
        }
      }
      tree_materialized_scale_[curr_tree] = desired_scale;
    }
    models_[curr_tree]->Shrinkage(-1.0);
    const Dataset* prev_updater_data = train_score_updater_->data();
    if (birth_view != prev_updater_data) {
      train_score_updater_->SetData(birth_view);
    }
    train_score_updater_->AddScore(models_[curr_tree].get(), cur_tree_id);
    if (birth_view != prev_updater_data) {
      train_score_updater_->SetData(prev_updater_data);
    }
    for (auto& score_updater : valid_score_updater_) {
      score_updater->AddScore(models_[curr_tree].get(), cur_tree_id);
    }
  }
  // remove model
  for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
    PopModelTree();
  }
  --iter_;
  if (iter_birth_views_.size() > static_cast<size_t>(iter_)) {
    iter_birth_views_.resize(static_cast<size_t>(iter_));
  }
  if (!shrink_factors_.empty()) {
    const double last_factor = shrink_factors_.back();
    shrink_factors_.pop_back();
    if (last_factor != 1.0 && last_factor > 0.0 && !models_.empty()) {
      ScaleExistingModel(1.0 / last_factor);
    }
  }
  if (iter_ == 0 && models_.empty()) {
    boost_from_average_bias_.clear();
    shrink_factors_.clear();
    pgbm_init_var_ = 0.0;
    ResetLazyShrinkage();
  }
  if (objective_function_ != nullptr) {
    objective_function_->OnRollbackIter();
  }
  SyncQuantRidgeAfterShrink();
  ClampPredictRangeToTotalIters(GetCurrentIteration());
  RollbackOOBEarlyStopping();
  InvalidateFlatForest();
  SyncCEGBUsedFeaturesFromModels(true);
}

void GBDT::RebuildScoresFromScratch() {
  #ifdef USE_CUDA
  std::unique_ptr<ScopedGBDTCUDADeviceGuard> cuda_guard;
  if (config_ != nullptr && config_->device_type == std::string("cuda")) {
    cuda_guard.reset(new ScopedGBDTCUDADeviceGuard(cuda_device_id_));
    RestoreTrainOriginalColumnView();
  }
  #endif  // USE_CUDA
  if (train_score_updater_ != nullptr) {
    if (refitted_dropped_init_score_) {
      train_score_updater_->ZeroScores();
    } else {
      train_score_updater_->ResetToInitScore();
    }
    const Dataset* orig_train_data = train_score_updater_->data();
    if (init_iterations_need_scoring_ && num_init_iteration_ > 0) {
      AddModelScoresToUpdater(train_score_updater_.get(), orig_train_data, 0, num_init_iteration_);
    }
    for (int i = 0; i < iter_; ++i) {
      const Dataset* birth_view = FeatureViewForIteration(i);
      if (birth_view != orig_train_data) {
        train_score_updater_->SetData(birth_view);
      }
      for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
        const size_t curr_tree =
            static_cast<size_t>(i + num_init_iteration_) * static_cast<size_t>(num_tree_per_iteration_) +
            static_cast<size_t>(cur_tree_id);
        train_score_updater_->AddScore(models_[curr_tree].get(), cur_tree_id);
      }
      if (birth_view != orig_train_data) {
        train_score_updater_->SetData(orig_train_data);
      }
    }
  }
  const int valid_start_iter = init_iterations_need_scoring_ ? 0 : num_init_iteration_;
  for (auto& score_updater : valid_score_updater_) {
    if (refitted_dropped_init_score_) {
      score_updater->ZeroScores();
    } else {
      score_updater->ResetToInitScore();
    }
    AddModelScoresToUpdater(score_updater.get(), score_updater->data(), valid_start_iter, num_init_iteration_ + iter_);
  }
}

bool GBDT::HasPrefixTreeRescaling(int target_iteration) const {
  if (target_iteration < 0 || num_tree_per_iteration_ <= 0) {
    return false;
  }
  const int cur_total_iter = GetCurrentIteration();
  if (target_iteration >= cur_total_iter || target_iteration < num_init_iteration_) {
    return false;
  }
  const int new_target = target_iteration - num_init_iteration_;
  for (size_t it = static_cast<size_t>(new_target); it < shrink_factors_.size(); ++it) {
    if (shrink_factors_[it] != 1.0) {
      return true;
    }
  }
  const size_t target_models =
      static_cast<size_t>(target_iteration) * static_cast<size_t>(num_tree_per_iteration_);
  if (nesterov_initialized_ && !nesterov_iter_betas_.empty() && target_models > nesterov_start_model_idx_) {
    return true;
  }
  for (const auto& phase : completed_nesterov_phases_) {
    if (phase.start_model_idx < target_models && target_models < phase.end_model_idx) {
      return true;
    }
  }
  return false;
}

bool GBDT::NeedsPrefixRollback(int target_iteration) const {
  if (target_iteration < 0 || num_tree_per_iteration_ <= 0) {
    return false;
  }
  const int cur_total_iter = GetCurrentIteration();
  if (target_iteration >= cur_total_iter || target_iteration < num_init_iteration_) {
    return false;
  }
  if (HasPrefixTreeRescaling(target_iteration)) {
    return true;
  }
  // Rolling back to or before nesterov_start_model_idx_ still requires resetting Nesterov
  // lookahead buffers so subsequent updates stay consistent.
  if (nesterov_initialized_ && !nesterov_iter_betas_.empty()) {
    return true;
  }
  if (objective_function_ != nullptr && objective_function_->HasStatefulIterHistory()) {
    return true;
  }
  return false;
}

void GBDT::ValidateRollbackPrerequisites(int target_iteration) const {
  if (target_iteration < 0) {
    Log::Fatal("RollbackToIteration: target_iteration must be >= 0, got %d", target_iteration);
  }
  const int cur_total_iter = GetCurrentIteration();
  if (target_iteration >= cur_total_iter) {
    return;
  }
  if (target_iteration < num_init_iteration_) {
    Log::Fatal("RollbackToIteration: cannot rollback to iteration %d before num_init_iteration (%d)",
               target_iteration, num_init_iteration_);
  }
  if (train_data_ != nullptr) {
    const int new_iter = target_iteration - num_init_iteration_;
    for (int i = 0; i < new_iter; ++i) {
      (void)FeatureViewForIteration(i);
    }
    const int num_outputs = NumOutputPerIteration();
    if (train_score_updater_ != nullptr) {
      train_score_updater_->ValidateResetToInitScore(num_outputs);
    }
    for (const auto& score_updater : valid_score_updater_) {
      if (score_updater != nullptr) {
        score_updater->ValidateResetToInitScore(num_outputs);
      }
    }
  }
}

void GBDT::RollbackToIteration(int target_iteration) {
  ValidateRollbackPrerequisites(target_iteration);
  const int cur_total_iter = GetCurrentIteration();
  if (target_iteration >= cur_total_iter) {
    return;
  }
  const int pop_iters = cur_total_iter - target_iteration;
  const int new_iter = (train_data_ != nullptr) ? (target_iteration - num_init_iteration_) : std::max(0, iter_ - pop_iters);
  const size_t per_iter = static_cast<size_t>(num_tree_per_iteration_);
  const size_t target_models = static_cast<size_t>(target_iteration) * per_iter;

  InvalidateGradientBatch();

  // Compute tail log-shrink to undo BEFORE popping shrink_factors_.
  double tail_log_shrink = 0.0;
  const int pop_shrink = std::min(pop_iters, static_cast<int>(shrink_factors_.size()));
  for (int i = 0; i < pop_shrink; ++i) {
    const double f = shrink_factors_[shrink_factors_.size() - 1 - static_cast<size_t>(i)];
    if (f > 0.0 && f != 1.0) {
      tail_log_shrink += std::log(f);
    }
  }

  // Pop discarded trees without flushing first so unmaterialized lazy scales retain full precision.
  for (int i = 0; i < pop_iters * num_tree_per_iteration_; ++i) {
    PopModelTree();
    if (nesterov_initialized_ && !nesterov_tree_applied_w_.empty()) {
      nesterov_tree_applied_w_.pop_back();
    }
  }
  shrink_factors_.resize(shrink_factors_.size() - static_cast<size_t>(pop_shrink));
  iter_ = new_iter;
  if (iter_birth_views_.size() > static_cast<size_t>(iter_)) {
    iter_birth_views_.resize(static_cast<size_t>(iter_));
  }
  ClampPredictRangeToTotalIters(target_iteration);

  if (tail_log_shrink != 0.0 && !models_.empty()) {
    CHECK_EQ(tree_birth_log_scale_.size(), models_.size());
    lazy_log_scale_ -= tail_log_shrink;
    has_pending_lazy_shrink_.store(true, std::memory_order_release);
  }

  // Handle active Nesterov phase.
  bool stay_in_active_nesterov = false;
  if (nesterov_initialized_) {
    if (target_models > nesterov_start_model_idx_ && !nesterov_iter_betas_.empty()) {
      const size_t new_nest_iters = (target_models - nesterov_start_model_idx_) / per_iter;
      nesterov_iter_betas_.resize(new_nest_iters);
      nesterov_iter_ks_.resize(new_nest_iters);
      nesterov_k_ = nesterov_iter_ks_.empty() ? 0 : nesterov_iter_ks_.back();
      RecomputeNesterovTreeWeights();
      has_pending_lazy_shrink_.store(true, std::memory_order_release);
      stay_in_active_nesterov = true;
    } else {
      ClearActiveNesterovStateNoFlush();
    }
  }

  // Handle completed Nesterov phases (from prior reset_parameter toggles).
  bool reactivated_completed_phase = false;
  while (!completed_nesterov_phases_.empty() &&
         completed_nesterov_phases_.back().start_model_idx >= target_models) {
    completed_nesterov_phases_.pop_back();
  }
  if (!completed_nesterov_phases_.empty()) {
    auto& phase = completed_nesterov_phases_.back();
    const bool inside_phase = (phase.start_model_idx < target_models && target_models < phase.end_model_idx);
    const bool at_phase_end = (phase.start_model_idx < target_models && target_models == phase.end_model_idx);
    if (inside_phase) {
      const size_t new_nest_iters = (target_models - phase.start_model_idx) / per_iter;
      CHECK_LE(new_nest_iters, phase.iter_betas.size());
      std::vector<double> new_applied(target_models - phase.start_model_idx, 1.0);
      double w_next = 1.0;
      for (size_t step = new_nest_iters; step-- > 0;) {
        const double w_cur =
            (step == new_nest_iters - 1) ? 1.0 : (1.0 + phase.iter_betas[step] * w_next);
        w_next = w_cur;
        const size_t base = phase.start_model_idx + step * per_iter;
        for (size_t c = 0; c < per_iter && base + c < target_models; ++c) {
          new_applied[base + c - phase.start_model_idx] = w_cur;
        }
      }
      phase.end_model_idx = target_models;
      phase.iter_betas.resize(new_nest_iters);
      phase.iter_ks.resize(new_nest_iters);
      phase.applied_w = std::move(new_applied);
      has_pending_lazy_shrink_.store(true, std::memory_order_release);
    }
    // If Nesterov is currently enabled and we rolled into an archived Nesterov phase, reactivate
    // its exact momentum sequence (betas, k, and lookahead buffers) so subsequent updates match
    // uninterrupted Nesterov training.
    if (!stay_in_active_nesterov && config_ != nullptr && config_->nesterov &&
        (inside_phase || at_phase_end)) {
      nesterov_initialized_ = true;
      nesterov_use_lookahead_for_grad_ = false;
      nesterov_start_model_idx_ = phase.start_model_idx;
      nesterov_iter_betas_ = std::move(phase.iter_betas);
      nesterov_iter_ks_ = std::move(phase.iter_ks);
      nesterov_k_ = nesterov_iter_ks_.empty() ? 0 : nesterov_iter_ks_.back();
      nesterov_tree_applied_w_.assign(target_models, 1.0);
      for (size_t rel = 0; rel < phase.applied_w.size() && phase.start_model_idx + rel < target_models; ++rel) {
        nesterov_tree_applied_w_[phase.start_model_idx + rel] = phase.applied_w[rel];
      }
      completed_nesterov_phases_.pop_back();
      RecomputeNesterovTreeWeights();
      has_pending_lazy_shrink_.store(true, std::memory_order_release);
      stay_in_active_nesterov = true;
      reactivated_completed_phase = true;
    }
  }

  // Materialize exact surviving tree scales from preserved unscaled snapshots in a single pass.
  FlushLazyShrinkage();

  if (iter_ == 0 && models_.empty()) {
    boost_from_average_bias_.clear();
    shrink_factors_.clear();
    pgbm_init_var_ = 0.0;
    ResetLazyShrinkage();
  }

  // Rebuild train/valid scores ONCE from scratch (no cumulative division blow-up, O(1) rescore).
  if (train_data_ != nullptr) {
    if (stay_in_active_nesterov) {
      if (reactivated_completed_phase) {
        RebuildNesterovBaselineBuffers();
      }
      RescoreNesterovAfterRollback();
    } else {
      RebuildScoresFromScratch();
    }
  }

  if (objective_function_ != nullptr) {
    for (int i = 0; i < pop_iters; ++i) {
      objective_function_->OnRollbackIter();
    }
  }
  if (train_data_ != nullptr) {
    SyncQuantRidgeAfterShrink();
    RollbackOOBEarlyStopping();
    SyncCEGBUsedFeaturesFromModels(true);
  } else {
    oob_early_stopping_.Truncate(target_iteration);
  }
  InvalidateFlatForest();
}

bool GBDT::EvalAndCheckEarlyStopping() {
  bool is_met_early_stopping = false;
  // print message for metric
  auto best_msg = OutputMetric(iter_);


  is_met_early_stopping = !best_msg.empty();
  if (is_met_early_stopping) {
    Log::Info("Early stopping at iteration %d, the best iteration round is %d",
              iter_, iter_ - early_stopping_round_);
    Log::Info("Output of best iteration round:\n%s", best_msg.c_str());
    const int pop_iters = std::min(early_stopping_round_, iter_);
    RollbackToIteration(GetCurrentIteration() - pop_iters);
  }
  return is_met_early_stopping;
}

void GBDT::UpdateScore(const Tree* tree, const int cur_tree_id) {
  Common::FunctionTimer fun_timer("GBDT::UpdateScore", global_timer);
  // update training score
  if (!data_sample_strategy_->is_use_subset()) {
    train_score_updater_->AddScore(tree_learner_.get(), tree, cur_tree_id);

    const data_size_t bag_data_cnt = data_sample_strategy_->bag_data_cnt();
    // we need to predict out-of-bag scores of data for boosting
    if (num_data_ - bag_data_cnt > 0) {
      #ifdef USE_CUDA
      if (config_->device_type == std::string("cuda")) {
        // The out-of-bag traversal reads the packed per-tree column view
        // directly when one is in force (see LaunchAddPredictionToScoreKernel),
        // so no per-column materialization is needed here.
        train_score_updater_->AddScore(tree, data_sample_strategy_->cuda_bag_data_indices().RawData() + bag_data_cnt, num_data_ - bag_data_cnt, cur_tree_id);
      } else {
      #endif  // USE_CUDA
        train_score_updater_->AddScore(tree, data_sample_strategy_->bag_data_indices().data() + bag_data_cnt, num_data_ - bag_data_cnt, cur_tree_id);
      #ifdef USE_CUDA
      }
      #endif  // USE_CUDA
    }

  } else {
    train_score_updater_->AddScore(tree, cur_tree_id);
  }


  // update validation score
  for (auto& score_updater : valid_score_updater_) {
    score_updater->AddScore(tree, cur_tree_id);
  }
}

#ifdef USE_CUDA
std::vector<double> GBDT::EvalOneMetric(const Metric* metric, const double* score, const data_size_t num_data) const {
#else
std::vector<double> GBDT::EvalOneMetric(const Metric* metric, const double* score, const data_size_t /*num_data*/) const {
#endif  // USE_CUDA
  #ifdef USE_CUDA
  const bool evaluation_on_cuda = metric->IsCUDAMetric();
  if ((boosting_on_gpu_ && evaluation_on_cuda) || (!boosting_on_gpu_ && !evaluation_on_cuda)) {
  #endif  // USE_CUDA
    return metric->Eval(score, objective_function_);
  #ifdef USE_CUDA
  } else if (boosting_on_gpu_ && !evaluation_on_cuda) {
    const size_t total_size = static_cast<size_t>(num_data) * static_cast<size_t>(NumOutputPerIteration());
    if (total_size > host_score_.size()) {
      host_score_.resize(total_size, 0.0f);
    }
    if (!metric_transfer_scope_active_ || metric_transferred_source_ != score ||
        metric_transferred_size_ != total_size) {
      CopyFromCUDADeviceToHost<double>(host_score_.data(), score, total_size, __FILE__, __LINE__);
      metric_transferred_source_ = score;
      metric_transferred_size_ = total_size;
    }
    return metric->Eval(host_score_.data(), objective_function_);
  } else {
    const size_t total_size = static_cast<size_t>(num_data) * static_cast<size_t>(NumOutputPerIteration());
    if (total_size > cuda_score_.Size()) {
      cuda_score_.Resize(total_size);
    }
    if (!metric_transfer_scope_active_ || metric_transferred_source_ != score ||
        metric_transferred_size_ != total_size) {
      CopyFromHostToCUDADevice<double>(cuda_score_.RawData(), score, total_size, __FILE__, __LINE__);
      metric_transferred_source_ = score;
      metric_transferred_size_ = total_size;
    }
    return metric->Eval(cuda_score_.RawData(), objective_function_);
  }
  #endif  // USE_CUDA
}

std::string GBDT::OutputMetric(int iter) {
#ifdef USE_CUDA
  MetricScoreTransferScope transfer_scope(this);
#endif  // USE_CUDA
  bool need_output = (iter % config_->metric_freq) == 0;
  std::string ret = "";
  std::stringstream msg_buf;
  std::vector<std::pair<size_t, size_t>> meet_early_stopping_pairs;
  // print training metric
  if (need_output) {
    for (auto& sub_metric : training_metrics_) {
      auto name = sub_metric->GetName();
      auto scores = EvalOneMetric(sub_metric, train_score_updater_->score(), train_score_updater_->num_data());
      for (size_t k = 0; k < name.size(); ++k) {
        std::stringstream tmp_buf;
        tmp_buf << "Iteration:" << iter
          << ", training " << name[k]
          << " : " << scores[k];
        Log::Info("%s", tmp_buf.str().c_str());
        if (early_stopping_round_ > 0) {
          msg_buf << tmp_buf.str() << '\n';
        }
      }
    }
  }
  // print validation metric
  if (need_output || early_stopping_round_ > 0) {
    for (size_t i = 0; i < valid_metrics_.size(); ++i) {
      for (size_t j = 0; j < valid_metrics_[i].size(); ++j) {
        auto test_scores = EvalOneMetric(valid_metrics_[i][j], valid_score_updater_[i]->score(), valid_score_updater_[i]->num_data());
        auto name = valid_metrics_[i][j]->GetName();
        for (size_t k = 0; k < name.size(); ++k) {
          std::stringstream tmp_buf;
          tmp_buf << "Iteration:" << iter
            << ", valid_" << i + 1 << " " << name[k]
            << " : " << test_scores[k];
          if (need_output) {
            Log::Info("%s", tmp_buf.str().c_str());
          }
          if (early_stopping_round_ > 0) {
            msg_buf << tmp_buf.str() << '\n';
          }
        }
        if (es_first_metric_only_ && j > 0) {
          continue;
        }
        if (ret.empty() && early_stopping_round_ > 0) {
          auto cur_score = valid_metrics_[i][j]->factor_to_bigger_better() * test_scores.back();
          if (cur_score - best_score_[i][j] > early_stopping_min_delta_) {
            best_score_[i][j] = cur_score;
            best_iter_[i][j] = iter;
            meet_early_stopping_pairs.emplace_back(i, j);
          } else {
            // a metric that has only been NaN (a validation set without labels) does not stop training
            const bool only_nan = std::isnan(cur_score) && best_score_[i][j] == kMinScore;
            if (!only_nan && iter - best_iter_[i][j] >= early_stopping_round_) {
              ret = best_msg_[i][j];
            }
          }
        }
      }
    }
  }
  for (auto& pair : meet_early_stopping_pairs) {
    best_msg_[pair.first][pair.second] = msg_buf.str();
  }
  return ret;
}

/*! \brief Get eval result */
std::vector<double> GBDT::GetEvalAt(int data_idx) const {
#ifdef USE_CUDA
  MetricScoreTransferScope transfer_scope(this);
#endif  // USE_CUDA
  CHECK(data_idx >= 0 && data_idx <= static_cast<int>(valid_score_updater_.size()));
  std::vector<double> ret;
  if (data_idx == 0) {
    for (auto& sub_metric : training_metrics_) {
      auto scores = EvalOneMetric(sub_metric, train_score_updater_->score(), train_score_updater_->num_data());
      for (auto score : scores) {
        ret.push_back(score);
      }
    }
  } else {
    auto used_idx = data_idx - 1;
    for (size_t j = 0; j < valid_metrics_[used_idx].size(); ++j) {
      auto test_scores = EvalOneMetric(valid_metrics_[used_idx][j], valid_score_updater_[used_idx]->score(), valid_score_updater_[used_idx]->num_data());
      for (auto score : test_scores) {
        ret.push_back(score);
      }
    }
  }
  return ret;
}

/*! \brief Get training scores result */
const double* GBDT::GetTrainingScore(int64_t* out_len) {
  *out_len = static_cast<int64_t>(train_score_updater_->num_data()) * num_class_;
  return train_score_updater_->score();
}

void GBDT::PredictContrib(const double* features, double* output) const {
  PredictContribInRange(features, output, InitializedPredictRange());
}

void GBDT::PredictContribByMap(const std::unordered_map<int, double>& features,
                               std::vector<std::unordered_map<int, double>>* output) const {
  PredictContribByMapInRange(features, output, InitializedPredictRange());
}

void GBDT::PredictContribInRange(const double* features, double* output, const PredictRange& range) const {
  FlushLazyShrinkage();
  if (leaf_value_dim_ > 1) {
    Log::Fatal("pred_contrib is not supported for vector-leaf models.");
  }
  // set zero
  const int num_features = max_feature_idx_ + 1;
  const size_t stride = static_cast<size_t>(num_features) + 1u;
  std::memset(output, 0, sizeof(double) * static_cast<size_t>(num_tree_per_iteration_) * stride);
  const int end_iteration_for_pred = range.start_iteration + range.num_iteration;
  for (int i = range.start_iteration; i < end_iteration_for_pred; ++i) {
    // predict all the trees for one iteration
    for (int k = 0; k < num_tree_per_iteration_; ++k) {
      models_[i * num_tree_per_iteration_ + k]->PredictContrib(
          features, num_features, output + static_cast<size_t>(k) * stride);
    }
  }
}

void GBDT::PredictContribByMapInRange(const std::unordered_map<int, double>& features,
                                      std::vector<std::unordered_map<int, double>>* output,
                                      const PredictRange& range) const {
  FlushLazyShrinkage();
  if (leaf_value_dim_ > 1) {
    Log::Fatal("pred_contrib is not supported for vector-leaf models.");
  }
  const int num_features = max_feature_idx_ + 1;
  const int end_iteration_for_pred = range.start_iteration + range.num_iteration;
  for (int i = range.start_iteration; i < end_iteration_for_pred; ++i) {
    // predict all the trees for one iteration
    for (int k = 0; k < num_tree_per_iteration_; ++k) {
      models_[i * num_tree_per_iteration_ + k]->PredictContribByMap(features, num_features, &((*output)[k]));
    }
  }
}

void GBDT::PredictInteractions(const double* features, double* output) const {
  PredictInteractionsInRange(features, output, InitializedPredictRange());
}

void GBDT::PredictInteractionsInRange(const double* features, double* output, const PredictRange& range) const {
  FlushLazyShrinkage();
  if (leaf_value_dim_ > 1) {
    Log::Fatal("pred_interactions is not supported for vector-leaf models.");
  }
  if (linear_tree_) {
    Log::Fatal("Predicting SHAP interaction values is not implemented for linear trees.");
  }
  const int num_features = max_feature_idx_ + 1;
  const size_t stride = static_cast<size_t>(num_features) + 1u;
  const size_t mat_elems = stride * stride;
  std::memset(output, 0, sizeof(double) * static_cast<size_t>(num_tree_per_iteration_) * mat_elems);
  const int end_iteration_for_pred = range.start_iteration + range.num_iteration;
  for (int i = range.start_iteration; i < end_iteration_for_pred; ++i) {
    for (int k = 0; k < num_tree_per_iteration_; ++k) {
      models_[i * num_tree_per_iteration_ + k]->PredictInteractions(
          features, num_features, output + static_cast<size_t>(k) * mat_elems);
    }
  }
}

void GBDT::SetAllowedFeatures(const std::vector<uint8_t>& allowed_raw_mask) {
  // Discard any speculatively pre-grown rounds built under the previous feature mask.
  InvalidateGradientBatch();
#ifdef USE_METAL
  if (metal_round_trainer_ != nullptr) {
    metal_round_trainer_->DropQueued();
  }
#endif  // USE_METAL
  allowed_raw_mask_ = allowed_raw_mask;
  if (tree_learner_ != nullptr) {
    tree_learner_->SetAllowedFeatures(allowed_raw_mask);
  }
  for (auto& view_learner : feature_view_learners_) {
    if (view_learner != nullptr) {
      view_learner->SetAllowedFeatures(allowed_raw_mask);
    }
  }
#ifdef USE_CUDA
  if (multiclass_trainer_ != nullptr) {
    multiclass_trainer_->SetAllowedFeatures(allowed_raw_mask);
  }
  if (batch_trainer_ != nullptr) {
    batch_trainer_->SetAllowedFeatures(allowed_raw_mask);
  }
#endif  // USE_CUDA
}

void GBDT::CopyValidRawScores(int valid_idx, std::vector<double>* out_scores) const {
  CHECK_NOTNULL(out_scores);
  CHECK(valid_idx >= 0 && valid_idx < static_cast<int>(valid_score_updater_.size()));
  const data_size_t num_data = valid_score_updater_[valid_idx]->num_data();
  const int64_t len = static_cast<int64_t>(num_data) * NumOutputPerIteration();
  out_scores->resize(static_cast<size_t>(len), 0.0);
  const double* raw = valid_score_updater_[valid_idx]->score();
  #ifdef USE_CUDA
  const bool valid_on_cuda =
      (config_ != nullptr && config_->device_type == std::string("cuda") &&
       objective_function_ != nullptr && objective_function_->IsCUDAObjective());
  if (valid_on_cuda || boosting_on_gpu_) {
    CopyFromCUDADeviceToHost<double>(out_scores->data(), raw, static_cast<size_t>(len), __FILE__, __LINE__);
    return;
  }
  #endif  // USE_CUDA
  std::memcpy(out_scores->data(), raw, static_cast<size_t>(len) * sizeof(double));
}

void GBDT::GetPredictAt(int data_idx, double* out_result, int64_t* out_len) {
  CHECK(data_idx >= 0 && data_idx <= static_cast<int>(valid_score_updater_.size()));

  const double* raw_scores = nullptr;
  data_size_t num_data = 0;
  if (data_idx == 0) {
    raw_scores = GetTrainingScore(out_len);
    num_data = train_score_updater_->num_data();
  } else {
    auto used_idx = data_idx - 1;
    raw_scores = valid_score_updater_[used_idx]->score();
    num_data = valid_score_updater_[used_idx]->num_data();
    *out_len = static_cast<int64_t>(num_data) * num_class_;
  }
  #ifdef USE_CUDA
  std::vector<double> host_raw_scores;
  if (boosting_on_gpu_) {
    host_raw_scores.resize(static_cast<size_t>(*out_len), 0.0);
    CopyFromCUDADeviceToHost<double>(host_raw_scores.data(), raw_scores, static_cast<size_t>(*out_len), __FILE__, __LINE__);
    raw_scores = host_raw_scores.data();
  }
  #endif  // USE_CUDA
  const int num_score_planes = NumOutputPerIteration();
  if (objective_function_ != nullptr) {
    std::vector<double> tree_pred(num_score_planes);
    std::vector<double> tmp_result(num_class_);
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) firstprivate(tree_pred, tmp_result)
    for (data_size_t i = 0; i < num_data; ++i) {
      for (int j = 0; j < num_score_planes; ++j) {
        tree_pred[j] = raw_scores[j * num_data + i];
      }
      objective_function_->ConvertOutput(tree_pred.data(), tmp_result.data());
      for (int j = 0; j < num_class_; ++j) {
        out_result[j * num_data + i] = static_cast<double>(tmp_result[j]);
      }
    }
  } else {
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (data_size_t i = 0; i < num_data; ++i) {
      for (int j = 0; j < num_score_planes; ++j) {
        out_result[j * num_data + i] = static_cast<double>(raw_scores[j * num_data + i]);
      }
    }
  }
}

double GBDT::GetUpperBoundValue() const {
  FlushLazyShrinkage();
  if (leaf_value_dim_ > 1) {
    Log::Fatal("Upper-bound queries are not defined for vector-leaf models.");
  }
  double max_value = 0.0;
  for (const auto &tree : models_) {
    max_value += tree->GetUpperBoundValue();
  }
  return max_value;
}

double GBDT::GetLowerBoundValue() const {
  FlushLazyShrinkage();
  if (leaf_value_dim_ > 1) {
    Log::Fatal("Lower-bound queries are not defined for vector-leaf models.");
  }
  double min_value = 0.0;
  for (const auto &tree : models_) {
    min_value += tree->GetLowerBoundValue();
  }
  return min_value;
}

uint64_t GBDT::NextRowMultVersion() {
  static std::atomic<uint64_t> counter{1};
  return counter.fetch_add(1, std::memory_order_relaxed);
}

void GBDT::SyncObjectiveRowMult(bool allow_cuda_row_mult) const {
  if (objective_function_ == nullptr) {
    return;
  }
  if (in_gbdt_refit_) {
    objective_function_->UpdateRowMult(nullptr, nullptr, nullptr, 0);
    return;
  }
  const uint8_t* host_rm =
      (data_sample_strategy_ != nullptr) ? data_sample_strategy_->host_row_mult() : nullptr;
  const uint8_t* cuda_rm = nullptr;
#ifdef USE_CUDA
  if (allow_cuda_row_mult && boosting_on_gpu_ && data_sample_strategy_ != nullptr) {
    cuda_rm = data_sample_strategy_->cuda_row_mult();
  }
#else
  (void)allow_cuda_row_mult;
#endif  // USE_CUDA
  objective_function_->UpdateRowMult(host_rm, cuda_rm, this, row_mult_version_);
}

double GBDT::ComputeAutomaticInitialScore(int class_id) const {
  SyncObjectiveRowMult();
  const uint8_t* row_mult = (data_sample_strategy_ != nullptr) ? data_sample_strategy_->host_row_mult() : nullptr;
  return ObtainAutomaticInitialScore(objective_function_, class_id, row_mult);
}

void GBDT::CheckResetObliviousHessians(const Dataset* train_data) const {
  if (train_data != nullptr) {
    vector_leaf_cpu::CheckObliviousHessians(ActiveResetConfig(), train_data->metadata());
  }
}

void GBDT::ValidateSingleTargetLabels(const ObjectiveFunction* objective_function,
                                      const Dataset* data, const char* what) {
  CheckSingleTargetLabels(objective_function, data, what);
}

void GBDT::ValidateResetOutputTransformCompatibility(const ObjectiveFunction* objective_function) const {
  if (models_.empty() || objective_function_ == nullptr || objective_function == nullptr) {
    return;
  }
  const auto old_t = objective_function_->DescribeOutputTransform();
  const auto new_t = objective_function->DescribeOutputTransform();
  if ((old_t.kind == ObjectiveFunction::OutputTransformKind::kNormalize) !=
      (new_t.kind == ObjectiveFunction::OutputTransformKind::kNormalize)) {
    Log::Fatal("Cannot reset objective from '%s' to '%s' on a model that already has trees "
               "(incompatible leaf output representation)",
               objective_function_->ToString().c_str(), objective_function->ToString().c_str());
  }
  if ((old_t.kind == ObjectiveFunction::OutputTransformKind::kDistributional) !=
          (new_t.kind == ObjectiveFunction::OutputTransformKind::kDistributional) ||
      (old_t.kind == ObjectiveFunction::OutputTransformKind::kDistributional &&
       old_t.param != new_t.param)) {
    Log::Fatal("Cannot reset objective from '%s' to '%s' on a model that already has trees "
               "(distributional family mismatch)",
               objective_function_->ToString().c_str(), objective_function->ToString().c_str());
  }
}

void GBDT::ResetTrainingData(const Dataset* train_data, const ObjectiveFunction* objective_function,
                             const std::vector<const Metric*>& training_metrics) {
  CheckResetObjectiveFitsTrees(objective_function);
#ifdef USE_CUDA
  multiclass_trainer_.reset();
  ReleaseGrowthSlots();
#endif  // USE_CUDA
#ifdef USE_METAL
  metal_multiclass_trainer_.reset();
  StopMetalRounds();
#endif  // USE_METAL
  InvalidateGradientBatch();
  if (cat_ctr_pool_ != nullptr || feature_pool_ != nullptr || oblique_pool_ != nullptr) {
    Log::Fatal("Continuing training on a model with an embedded CatCTR, feature, or oblique pool is not supported directly; "
               "clear the embedded pool(s), train on transformed features, and re-attach.");
  }
  if (leaf_value_dim_ > 1 && train_data != train_data_) {
    Log::Fatal(
        "Continuing training from a vector-leaf model is not supported by the "
        "T=1 plumbing milestone.");
  }
  if (train_data != train_data_ && !train_data_->CheckAlign(*train_data)) {
    Log::Fatal("Cannot reset training data, since new training data has different bin mappers");
  }
  CheckSingleTargetLabels(objective_function, train_data, "training");
  // here, before the new objective is taken and before its averages are added to the scores
  CheckResetObliviousHessians(train_data);
  if (train_data != train_data_) {
    // the new training data is scored with every trained tree below, after GBDT has already taken the new
    // objective and data: check up front that every such tree can score a Dataset (trees merged in from a loaded
    // model cannot), so the reset fails before it changes anything
    for (int i = 0; i < iter_; ++i) {
      for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
        const auto curr_tree = (i + num_init_iteration_) * num_tree_per_iteration_ + cur_tree_id;
        if (static_cast<size_t>(curr_tree) < models_.size() && !models_[curr_tree]->HasDatasetScoringMetadata()) {
          Log::Fatal("Cannot reset training data: tree %d has no training bin metadata (it was loaded or merged "
                     "from a saved model), so it cannot score the new data", curr_tree);
        }
      }
    }
  }

  // check the incoming objective before taking it: a Fatal here must leave GBDT on its previous objective (the
  // caller still owns that one, and frees the rejected one while unwinding)
  if (objective_function != nullptr) {
    CHECK_EQ(NumOutputPerIteration(), objective_function->NumModelPerIteration());
    if (objective_function->IsRenewTreeOutput() && config_->HasMonotoneConstraint()) {
      Log::Fatal("Cannot use ``monotone_constraints`` in %s objective, please disable it.", objective_function->GetName());
    }
    if (train_data == train_data_ &&
        std::string(objective_function->GetName()) == std::string("survival_cox") &&
        data_sample_strategy_ != nullptr && data_sample_strategy_->HasRowMult()) {
      Log::Fatal("Cannot switch to objective 'survival_cox' while row_mult is active; clear row_mult first");
    }
    if (train_data == train_data_ &&
        std::string(objective_function->GetName()) == std::string("fairgbm") &&
        data_sample_strategy_ != nullptr && data_sample_strategy_->HasRowMult()) {
      Log::Fatal("Cannot switch to objective 'fairgbm' while row_mult is active; clear row_mult first");
    }
    if (train_data == train_data_ &&
        (std::string(objective_function->GetName()) == std::string("era_corr") ||
         std::string(objective_function->GetName()) == std::string("era_sharpe") ||
         std::string(objective_function->GetName()) == std::string("ordinal_cdf")) &&
        data_sample_strategy_ != nullptr && data_sample_strategy_->HasRowMult()) {
      Log::Fatal("Cannot switch to objective '%s' while row_mult is active; clear row_mult first",
                 objective_function->GetName());
    }
    if (config_ != nullptr && config_->pgbm_leaf_variance && objective_function->IsRenewTreeOutput()) {
      Log::Fatal("Cannot switch to renewed-leaf objective '%s' while pgbm_leaf_variance=true.",
                 objective_function->GetName());
    }
    if (config_ != nullptr && config_->feature_neutral_lambda > 0.0 && objective_function->IsRenewTreeOutput()) {
      Log::Fatal("Cannot switch to renewed-leaf objective '%s' while feature_neutral_lambda > 0.",
                 objective_function->GetName());
    }
    if (train_data == train_data_ && config_ != nullptr && config_->pgbm_leaf_variance &&
        data_sample_strategy_ != nullptr && data_sample_strategy_->HasRowMult()) {
      Log::Fatal("Cannot use pgbm_leaf_variance=true while row_mult is active; clear row_mult first");
    }
    if (train_data == train_data_ && objective_function->IsRenewTreeOutput() &&
        data_sample_strategy_ != nullptr && data_sample_strategy_->RowMultHasGt1()) {
      Log::Fatal("Cannot switch to objective '%s' while row_mult has entries > 1 (leaf outputs are renewed "
                 "from unweighted residuals); clear row_mult or use {0, 1} masks first",
                 objective_function->GetName());
    }
    if (!models_.empty() && objective_function_ != nullptr &&
        !objective_function_->HasSameOutputs(*objective_function)) {
      Log::Fatal("Cannot switch to or from objective=ordinal_cdf, or change its ordinal_thresholds, on a model that "
                 "already has trees");
    }
    if (!models_.empty() && objective_function_ != nullptr) {
      ValidateResetOutputTransformCompatibility(objective_function);
    }
  }
  // Validate and build replacement FeatureNeutralizer BEFORE committing any training-state
  // changes so a failure (e.g. missing eras or invalid weights on train_data) leaves GBDT intact.
  #ifdef USE_CUDA
  const bool next_boosting_on_gpu =
      objective_function != nullptr && objective_function->IsCUDAObjective() &&
      (!data_sample_strategy_->IsHessianChange() || data_sample_strategy_->SupportsCUDABagging());
  #else
  const bool next_boosting_on_gpu = false;
  #endif  // USE_CUDA
  bool reuse_fn = false;
  std::unique_ptr<FeatureNeutralizer> new_fn;
  if (config_ != nullptr && config_->feature_neutral_lambda > 0.0) {
    if (feature_neutralizer_ != nullptr &&
        feature_neutralizer_->Matches(train_data, *config_, next_boosting_on_gpu)) {
      reuse_fn = true;
    } else {
      new_fn = PrepareFeatureNeutralizer(train_data, *config_, next_boosting_on_gpu);
    }
  }

  const std::string old_obj_str = (objective_function_ != nullptr) ? objective_function_->ToString() : std::string();
  const std::string new_obj_str = (objective_function != nullptr) ? objective_function->ToString() : std::string();
  const bool train_data_changed = (train_data != train_data_);
  const bool objective_spec_changed = (old_obj_str != new_obj_str);
  PointwiseLoss old_loss;
  PointwiseLoss new_loss;
  if (oob_early_stopping_.enabled() && objective_function_ != nullptr && objective_function != nullptr) {
    objective_function_->GetPointwiseLoss(&old_loss);
    objective_function->GetPointwiseLoss(&new_loss);
  }
  const bool pointwise_loss_changed = !(old_loss == new_loss);
  objective_function_ = objective_function;
  if (!reuse_fn) {
    feature_neutralizer_ = std::move(new_fn);
  } else if (feature_neutralizer_ != nullptr) {
    feature_neutralizer_->SetLambda(config_->feature_neutral_lambda, config_->learning_rate);
  }
  data_sample_strategy_->UpdateObjectiveFunction(objective_function);
  if (train_data != train_data_) {
    data_sample_strategy_->ClearRowMult();
    row_mult_version_ = 0;
    divergence_grad_floor_ = 0.0;
    if (objective_function_ != nullptr) {
      objective_function_->InvalidateConstHessCache();
    }
  }
  if (objective_function_ != nullptr) {
    SyncObjectiveRowMult();
  }
  if (!vector_leaf_mode_ && objective_function_ != nullptr && objective_function_->SkipEmptyClass()) {
    CHECK_EQ(num_tree_per_iteration_, num_class_);
    const uint8_t* eff_mult = data_sample_strategy_->host_row_mult();
    for (int i = 0; i < num_class_; ++i) {
      class_need_train_[i] = objective_function_->ClassNeedTrainWithRowMult(i, eff_mult);
    }
  } else {
    class_need_train_.assign(static_cast<size_t>(num_tree_per_iteration_), true);
  }
  const uint64_t new_field_version = (train_data != nullptr) ? train_data->field_version() : 0;
  const bool train_fields_changed = !train_data_changed && (new_field_version != train_data_field_version_);
  train_data_field_version_ = new_field_version;
  is_constant_hessian_ = GetIsConstHessian(objective_function);

  // push training metrics
  training_metrics_.clear();
  for (const auto& metric : training_metrics) {
    training_metrics_.push_back(metric);
  }
  training_metrics_.shrink_to_fit();

  #ifdef USE_CUDA
  const bool was_boosting_on_gpu = boosting_on_gpu_;
  boosting_on_gpu_ = objective_function_ != nullptr && objective_function_->IsCUDAObjective() &&
                    (!data_sample_strategy_->IsHessianChange() || data_sample_strategy_->SupportsCUDABagging());
  tree_learner_->ResetBoostingOnGPU(boosting_on_gpu_);
  if (boosting_on_gpu_ != was_boosting_on_gpu && config_->device_type == std::string("cuda")) {
    // a new objective moved boosting between the device and the host (binary <-> cross_entropy, or "none" for a
    // Python objective). The score updaters hand out the device score only while boosting on the device, and the
    // gradient buffers live where the objective writes them: switch both. A new train_data rebuilds its updater and
    // buffers below anyway.
    OnBoostingOnGPUChanged(train_data != train_data_);
  }
  #endif  // USE_CUDA

  if (train_data != train_data_) {
    feature_view_datasets_.clear();
    feature_view_learners_.clear();
    feature_view_configs_.clear();
    // Every existing tree [0..iter_-1] is re-scored on the new train_data below,
    // so keep iter_birth_views_ aligned with iter_.
    iter_birth_views_.assign(static_cast<size_t>(std::max(0, iter_)), train_data);
    if (data_sample_strategy_ != nullptr) {
      data_sample_strategy_->SetDisableSubsetBagging(false);
    }
    train_data_ = train_data;
    data_sample_strategy_->UpdateTrainingData(train_data);
    // not same training data, need reset score and others
    // create score tracker
    #ifdef USE_CUDA
    if (config_->device_type == std::string("cuda")) {
      train_score_updater_.reset(new CUDAScoreUpdater(train_data_, NumOutputPerIteration(), boosting_on_gpu_));
    } else {
    #endif  // USE_CUDA
      train_score_updater_.reset(new ScoreUpdater(train_data_, NumOutputPerIteration()));
    #ifdef USE_CUDA
    }
    #endif  // USE_CUDA

    // update score
    FlushLazyShrinkage();
    if (refitted_dropped_init_score_) {
      train_score_updater_->ZeroScores();
    }
    const int start_iter = init_iterations_need_scoring_ ? 0 : num_init_iteration_;
    AddModelScoresToUpdater(train_score_updater_.get(), train_data_, start_iter, num_init_iteration_ + iter_);

    num_data_ = train_data_->num_data();

    ResetGradientBuffers();

    max_feature_idx_ = train_data_->num_total_features() - 1;
    label_idx_ = train_data_->label_idx();
    feature_names_ = train_data_->feature_names();
    feature_infos_ = train_data_->feature_infos();
    parser_config_str_ = train_data_->parser_config_str();

    tree_learner_->ResetTrainingData(train_data, is_constant_hessian_);
    data_sample_strategy_->ResetSampleConfig(config_.get(), true);
  } else {
    if (train_fields_changed || objective_spec_changed) {
      tree_learner_->ResetTrainFieldDependentState();
      for (auto& view_learner : feature_view_learners_) {
        if (view_learner != nullptr) {
          view_learner->ResetTrainFieldDependentState();
        }
      }
    }
    tree_learner_->ResetIsConstantHessian(is_constant_hessian_);
    for (auto& view_learner : feature_view_learners_) {
      if (view_learner != nullptr) {
#ifdef USE_CUDA
        view_learner->ResetBoostingOnGPU(boosting_on_gpu_);
#endif  // USE_CUDA
        view_learner->ResetIsConstantHessian(is_constant_hessian_);
      }
    }
  }
  ValidateModelShrinkPreconditions(*config_);
  if (nesterov_initialized_ && (train_data_changed || objective_spec_changed)) {
    ArchiveAndResetNesterovState();
  }
  // new labels or weights, or another loss: the improvements measured so far say nothing about it
  if (train_data_changed) {
    oob_early_stopping_.set_bag_version(train_data_->field_version());  // the sampler was reset above
  }
  const bool fields_changed = train_data_->field_version() != oob_early_stopping_.data_version();
  if (!train_data_changed && (objective_spec_changed || fields_changed)) {
    // class-wise bagging may begin, end or draw otherwise with them: unknown until a new bag is drawn
    oob_early_stopping_.set_bag_version(std::numeric_limits<uint64_t>::max());
  }
  if (train_data_changed || objective_spec_changed || pointwise_loss_changed || fields_changed) {
    ResetOOBEarlyStopping();
  } else {
    KeepStoppedTargets();
  }
}

#ifdef USE_CUDA
void GBDT::OnBoostingOnGPUChanged(bool train_data_changes) {
  const bool objective_on_cuda = objective_function_ != nullptr && objective_function_->IsCUDAObjective();
  if (!train_data_changes) {
    auto cuda_score_updater = dynamic_cast<CUDAScoreUpdater*>(train_score_updater_.get());
    CHECK(cuda_score_updater != nullptr);
    cuda_score_updater->SetBoostingOnCUDA(boosting_on_gpu_);
    if (nesterov_f0_train_ != nullptr) {
      auto nf0 = dynamic_cast<CUDAScoreUpdater*>(nesterov_f0_train_.get());
      CHECK(nf0 != nullptr);
      nf0->SetBoostingOnCUDA(boosting_on_gpu_);
    }
    if (nesterov_g_train_ != nullptr) {
      auto ng = dynamic_cast<CUDAScoreUpdater*>(nesterov_g_train_.get());
      CHECK(ng != nullptr);
      ng->SetBoostingOnCUDA(boosting_on_gpu_);
    }
    if (nesterov_f_prev_train_ != nullptr) {
      auto nf = dynamic_cast<CUDAScoreUpdater*>(nesterov_f_prev_train_.get());
      CHECK(nf != nullptr);
      nf->SetBoostingOnCUDA(boosting_on_gpu_);
    }
    // with no objective (fobj) this may leave gradients_pointer_ on cuda_gradients_: harmless, the fobj path trains
    // on the caller's host arrays and TrainOneIter re-points the buffers under a bagging subset
    ResetGradientBuffers();
  }
  // AddValidDataset builds the validation updaters by the objective alone
  for (auto& score_updater : valid_score_updater_) {
    auto cuda_score_updater = dynamic_cast<CUDAScoreUpdater*>(score_updater.get());
    CHECK(cuda_score_updater != nullptr);
    cuda_score_updater->SetBoostingOnCUDA(objective_on_cuda);
  }
  for (auto& score_updater : nesterov_f0_valid_) {
    auto cuda_score_updater = dynamic_cast<CUDAScoreUpdater*>(score_updater.get());
    CHECK(cuda_score_updater != nullptr);
    cuda_score_updater->SetBoostingOnCUDA(objective_on_cuda);
  }
  for (auto& score_updater : nesterov_g_valid_) {
    auto cuda_score_updater = dynamic_cast<CUDAScoreUpdater*>(score_updater.get());
    CHECK(cuda_score_updater != nullptr);
    cuda_score_updater->SetBoostingOnCUDA(objective_on_cuda);
  }
  for (auto& score_updater : nesterov_f_prev_valid_) {
    auto cuda_score_updater = dynamic_cast<CUDAScoreUpdater*>(score_updater.get());
    CHECK(cuda_score_updater != nullptr);
    cuda_score_updater->SetBoostingOnCUDA(objective_on_cuda);
  }
  RefreshFeatureNeutralizer();
}
#endif  // USE_CUDA

void GBDT::ResetConfig(const Config* config) {
  auto new_config = std::unique_ptr<Config>(new Config(*config));
  new_config->CheckMultiGPUBoostingSupport();
#ifdef USE_METAL
  if (metal_round_trainer_ != nullptr) {
    metal_round_trainer_->DropQueued();
  }
#endif  // USE_METAL
  if (train_data_ != nullptr && config_ != nullptr &&
      new_config->device_type == std::string("cuda") &&
      new_config->num_gpu > 1 &&
      (config_->device_type != std::string("cuda") || config_->num_gpu <= 1)) {
    Log::Fatal("Cannot change num_gpu from %d to %d via ResetConfig; create a new Booster with num_gpu=%d.",
               config_->num_gpu, new_config->num_gpu, new_config->num_gpu);
  }
  if (new_config->feature_neutral_lambda > 0.0 &&
      data_sample_strategy_ != nullptr && data_sample_strategy_->HasRowMult()) {
    Log::Fatal("Cannot enable feature_neutral_lambda > 0 while row_mult is active; clear row_mult first.");
  }
  if (new_config->feature_neutral_lambda > 0.0 && !feature_view_datasets_.empty()) {
    Log::Fatal("Cannot enable feature_neutral_lambda > 0 while rotating feature_views are attached.");
  }
  // Prepare and validate any new FeatureNeutralizer BEFORE mutating GBDT or learner state.
  bool reuse_fn = false;
  std::unique_ptr<FeatureNeutralizer> new_fn;
  if (train_data_ != nullptr && data_sample_strategy_ != nullptr &&
      new_config->feature_neutral_lambda > 0.0) {
    #ifdef USE_CUDA
    const bool next_boosting_on_gpu =
        objective_function_ != nullptr && objective_function_->IsCUDAObjective() &&
        (!data_sample_strategy_->IsHessianChange() || data_sample_strategy_->SupportsCUDABagging());
    #else
    const bool next_boosting_on_gpu = false;
    #endif  // USE_CUDA
    if (feature_neutralizer_ != nullptr &&
        feature_neutralizer_->Matches(train_data_, *new_config, next_boosting_on_gpu)) {
      reuse_fn = true;
    } else {
      new_fn = PrepareFeatureNeutralizer(train_data_, *new_config, next_boosting_on_gpu);
    }
  }
  if (!new_config->forcedsplits_filename.empty() &&
      (tree_learner_ == nullptr || train_data_ == nullptr)) {
    Log::Fatal("forcedsplits_filename can only be changed for a booster with training data");
  }
  // Read and validate a changed forced splits file before any state changes: the tree
  // learner and the sample strategy keep a pointer to new_config, which a failure further
  // down would free (heap-use-after-free on the next update).
  const bool forced_splits_changed =
      config_.get() != nullptr && config_->forcedsplits_filename != new_config->forcedsplits_filename;
  Json new_forced_splits;
  if (forced_splits_changed && !new_config->forcedsplits_filename.empty()) {
    // Forced splits are a training-time tree-learner setting. The C API
    // rejects enabling them on a loaded model before committing its config.
    std::ifstream forced_splits_file(new_config->forcedsplits_filename.c_str());
    if (forced_splits_file.fail()) {
      Log::Fatal("Could not open %s", new_config->forcedsplits_filename.c_str());
    }
    std::stringstream buffer;
    buffer << forced_splits_file.rdbuf();
    new_forced_splits = ParseForcedSplits(buffer.str(), new_config->forcedsplits_filename);
    CheckForcedSplitFeatures(new_forced_splits);
  }
  // A model-loaded booster (the default return of train()) has no training
  // data and no tree learner; per-feature checks and learner resets only
  // apply when they exist.
  if (train_data_ != nullptr) {
    CheckPerFeatureParameters(*new_config, *train_data_);
    vector_leaf_cpu::CheckObliviousHessians(new_config.get(), train_data_->metadata());
  } else if (!new_config->monotone_constraints.empty()) {
    if (max_feature_idx_ >= 0 &&
        new_config->monotone_constraints.size() != static_cast<size_t>(max_feature_idx_ + 1)) {
      Log::Fatal("monotone_constraints has %zu values, but the model has %d features; give one per feature",
                 new_config->monotone_constraints.size(), max_feature_idx_ + 1);
    }
    if (new_config->HasMonotoneConstraint()) {
      const size_t limit = std::min(new_config->monotone_constraints.size(), feature_infos_.size());
      for (size_t f = 0; f < limit; ++f) {
        if (new_config->monotone_constraints[f] != 0 && FeatureInfoIsCategorical(feature_infos_[f])) {
          Log::Fatal("The output cannot be monotone with respect to categorical features");
        }
      }
    }
  }
  if (objective_function_ != nullptr && objective_function_->IsRenewTreeOutput() && new_config->HasMonotoneConstraint()) {
    Log::Fatal("Cannot use ``monotone_constraints`` in %s objective, please disable it.", objective_function_->GetName());
  }
  CheckMonotoneConstraintsForExistingTrees(models_, monotone_constraints_, new_config->monotone_constraints);
  ValidateModelShrinkPreconditions(*new_config);
  CheckTreesPerGradientForTraining(*new_config);
  if (train_data_ != nullptr) {
    CheckOOBEarlyStopping(*new_config, objective_function_);
  }
  if (config_ != nullptr && config_->trees_per_gradient != new_config->trees_per_gradient) {
    InvalidateGradientBatch();
  }
  early_stopping_round_ = new_config->early_stopping_round;
  shrinkage_rate_ = new_config->learning_rate;
  if (leaf_value_dim_ > 1) {
    if (new_config->tree_mode != std::string("vector_leaf")) {
      Log::Fatal("Cannot disable tree_mode=vector_leaf on an initialized multi-target vector-leaf booster.");
    }
    LogSketchMethodChosenForLeafLimits(config_.get(), *new_config);
  } else {
    if (new_config->tree_mode == std::string("vector_leaf") &&
        num_tree_per_iteration_ != 1) {
      Log::Fatal(
          "Cannot enable tree_mode=vector_leaf for a model with "
          "num_tree_per_iteration=%d; the T=1 plumbing milestone requires 1.",
          num_tree_per_iteration_);
    }
    vector_leaf_mode_ = new_config->tree_mode == std::string("vector_leaf");
  }
  // The tree learner and the sample strategy keep a pointer to the config they are reset
  // with. If a later step fails (e.g. "Cannot use bagging in GOSS" from ResetSampleConfig),
  // new_config is freed while they still point at it: re-point them at the config the
  // booster keeps (config_) before the error propagates.
#ifdef USE_CUDA
  // trees grown ahead stand under a change of the learning rate alone (their shrinkage is applied as each iteration is
  // added, and a learning rate schedule resets it every iteration); any other change drops them and their slots, before
  // the booster learner takes the new config
  const bool keep_grown = batch_trainer_ != nullptr && config_ != nullptr &&
                          SameButLearningRate(*config_, *new_config);
  if (!keep_grown) {
    ReleaseGrowthSlots();
  }
#endif  // USE_CUDA
  std::vector<std::unique_ptr<Config>> new_view_configs;
  new_view_configs.reserve(feature_view_learners_.size());
  for (size_t i = 0; i < feature_view_learners_.size(); ++i) {
    if (feature_view_learners_[i] != nullptr) {
      const Dataset* vds = feature_view_datasets_[i];
      if (vds->num_data() != num_data_ ||
          vds->num_features() != train_data_->num_features() ||
          vds->num_total_features() != train_data_->num_total_features()) {
        Log::Fatal("feature_views[%zu] was mutated after attachment (rows/features no longer match train_data).", i);
      }
      new_view_configs.push_back(MakeFeatureViewConfig(*new_config, i));
    } else {
      new_view_configs.push_back(nullptr);
    }
  }
  try {
    // If a compact bagging/GOSS subset is active and the new config enables CEGB feature penalties,
    // restore the full training Dataset on tree_learner_ BEFORE tree_learner_->ResetConfig initializes
    // CEGB state (otherwise CEGB sizes its row bitsets to the compact subset rather than num_data_).
    if (train_data_ != nullptr && tree_learner_ != nullptr && data_sample_strategy_ != nullptr &&
        data_sample_strategy_->is_use_subset() &&
        (!new_config->cegb_penalty_feature_coupled.empty() ||
         !new_config->cegb_penalty_feature_lazy.empty())) {
      tree_learner_->SetBaggingData(nullptr, nullptr, num_data_);
    }
    if (tree_learner_ != nullptr) {
      tree_learner_->ResetConfig(new_config.get());
      boosting_on_gpu_ = objective_function_ != nullptr && objective_function_->IsCUDAObjective() &&
                        (!data_sample_strategy_->IsHessianChange() || data_sample_strategy_->SupportsCUDABagging());
      tree_learner_->ResetBoostingOnGPU(boosting_on_gpu_);
    }
    for (size_t i = 0; i < feature_view_learners_.size(); ++i) {
      if (feature_view_learners_[i] != nullptr) {
        feature_view_learners_[i]->ResetConfig(new_view_configs[i].get());
        feature_view_learners_[i]->ResetBoostingOnGPU(boosting_on_gpu_);
      }
    }
#ifdef USE_CUDA
    if (multiclass_trainer_ != nullptr) {
      multiclass_trainer_->ResetConfig(new_config.get());
    }
#endif  // USE_CUDA
#ifdef USE_METAL
    if (metal_multiclass_trainer_ != nullptr) {
      metal_multiclass_trainer_->ResetConfig(new_config.get());
    }
#endif  // USE_METAL

    if (train_data_ != nullptr) {
      data_sample_strategy_->ResetSampleConfig(new_config.get(), false);
      if (data_sample_strategy_->NeedResizeGradients()) {
        // resize gradient vectors to copy the customized gradients for goss or bagging with subset
        ResetGradientBuffers();
      }
    }
#ifdef USE_CUDA
    ResetOwnGrowthSlots(new_config.get());
#endif  // USE_CUDA
  } catch (...) {
    // whatever took a config of this reset may keep pointing at it: they stay alive with the booster
    failed_reset_configs_.push_back(std::move(new_config));
    for (auto& view_config : new_view_configs) {
      failed_reset_configs_.push_back(std::move(view_config));
    }
    if (config_ != nullptr) {
      try {
        early_stopping_round_ = config_->early_stopping_round;
        shrinkage_rate_ = config_->learning_rate;
        if (tree_learner_ != nullptr) {
          tree_learner_->ResetConfig(config_.get());
        }
        for (size_t i = 0; i < feature_view_learners_.size(); ++i) {
          if (feature_view_learners_[i] != nullptr) {
            const Config* old_vcfg =
                (i < feature_view_configs_.size() && feature_view_configs_[i] != nullptr)
                    ? feature_view_configs_[i].get()
                    : config_.get();
            feature_view_learners_[i]->ResetConfig(old_vcfg);
          }
        }
        ridge_free_configs_.clear();
#ifdef USE_CUDA
        if (multiclass_trainer_ != nullptr) {
          multiclass_trainer_->ResetConfig(config_.get());
        }
#endif  // USE_CUDA
#ifdef USE_METAL
        if (metal_multiclass_trainer_ != nullptr) {
          metal_multiclass_trainer_->ResetConfig(config_.get());
        }
#endif  // USE_METAL
        if (train_data_ != nullptr) {
          data_sample_strategy_->ResetSampleConfig(config_.get(), false);
        }
      } catch (...) {
        OnFailedReset(false);
        throw;
      }
      OnFailedReset(true);
    }
    throw;
  }
  // new sampling parameters draw a new bag, by the current objective
  if (train_data_ != nullptr && config_ != nullptr &&
      oob_early_stopping_.bag_version() == std::numeric_limits<uint64_t>::max() &&
      (config_->bagging_fraction != new_config->bagging_fraction ||
       config_->bagging_freq != new_config->bagging_freq || config_->bagging_seed != new_config->bagging_seed ||
       config_->bagging_by_query != new_config->bagging_by_query ||
       config_->pos_bagging_fraction != new_config->pos_bagging_fraction ||
       config_->neg_bagging_fraction != new_config->neg_bagging_fraction)) {
    oob_early_stopping_.set_bag_version(train_data_->field_version());
  }
  if (forced_splits_changed) {
    forced_splits_json_ = std::move(new_forced_splits);
    if (tree_learner_ != nullptr) {
      tree_learner_->SetForcedSplit(forced_splits_json_.is_null() ? nullptr : &forced_splits_json_);
    }
    for (auto& view_learner : feature_view_learners_) {
      if (view_learner != nullptr) {
        view_learner->SetForcedSplit(forced_splits_json_.is_null() ? nullptr : &forced_splits_json_);
      }
    }
  }
  // the growth slots read the old config until they take the new one
  const std::unique_ptr<Config> previous_config(config_.release());
  config_.reset(new_config.release());
  monotone_constraints_ = config_->monotone_constraints;
  ridge_free_configs_.clear();  // the learners are on the new configs
  if (!config_->cegb_penalty_feature_coupled.empty() && !models_.empty()) {
    SyncCEGBUsedFeaturesFromModels(false);
  }
  if (previous_config != nullptr &&
      previous_config->pgbm_tree_correlation != config_->pgbm_tree_correlation) {
    pgbm_tree_correlation_ = config_->pgbm_tree_correlation;
  }
  if (nesterov_initialized_ &&
      (previous_config == nullptr || previous_config->nesterov != config_->nesterov)) {
    ArchiveAndResetNesterovState();
  }
  if (train_data_ != nullptr && data_sample_strategy_ != nullptr) {
    const bool was_fn_active = (feature_neutralizer_ != nullptr && feature_neutralizer_->active());
    if (!(config_->feature_neutral_lambda > 0.0)) {
      feature_neutralizer_.reset();
    } else if (!reuse_fn) {
      feature_neutralizer_ = std::move(new_fn);
    } else if (feature_neutralizer_ != nullptr) {
      feature_neutralizer_->SetLambda(config_->feature_neutral_lambda, config_->learning_rate);
    }
    if (was_fn_active && !IsFeatureNeutralActive() && objective_function_ != nullptr) {
      objective_function_->InvalidateConstHessCache();
    }
    const bool new_const_hess = GetIsConstHessian(objective_function_);
    if (new_const_hess != is_constant_hessian_) {
      is_constant_hessian_ = new_const_hess;
      if (tree_learner_ != nullptr) {
        tree_learner_->ResetIsConstantHessian(is_constant_hessian_);
      }
      for (auto& view_learner : feature_view_learners_) {
        if (view_learner != nullptr) {
          view_learner->ResetIsConstantHessian(is_constant_hessian_);
        }
      }
    }
  }
  feature_view_configs_ = std::move(new_view_configs);
  if (train_data_ != nullptr && oob_early_stopping_.window() != config_->oob_early_stopping_window) {
    ResetOOBEarlyStopping();
  }
#ifdef USE_CUDA
  if (batch_trainer_ != nullptr) {
    try {
      batch_trainer_->ResetConfig(config_.get());
    } catch (...) {
      // The reset itself holds: the slots are rebuilt by the next group. One left on the old config would outlive it.
      ReleaseGrowthSlots();  // silently: a registered logger that throws would report a reset that holds as failed
    }
  }
  if (multiclass_trainer_ != nullptr && !MulticlassConcurrentUsable()) {
    multiclass_trainer_.reset();
  }
#endif  // USE_CUDA
#ifdef USE_METAL
  if (metal_multiclass_trainer_ != nullptr && !MetalMulticlassConcurrentUsable()) {
    metal_multiclass_trainer_.reset();
  }
  if (metal_round_trainer_ != nullptr && !metal_round_trainer_->ResetConfig(config_.get())) {
    metal_round_trainer_.reset();
  }
#endif  // USE_METAL
}

void GBDT::ResetGradientBuffers() {
  InvalidateGradientBatch();
  const size_t total_size = static_cast<size_t>(num_data_) * NumOutputPerIteration();
  const bool is_use_subset = data_sample_strategy_->is_use_subset();
  const data_size_t bag_data_cnt = data_sample_strategy_->bag_data_cnt();
  if (objective_function_ != nullptr) {
    #ifdef USE_CUDA
    if (config_->device_type == std::string("cuda") && boosting_on_gpu_) {
      if (cuda_gradients_.Size() < total_size) {
        cuda_gradients_.Resize(total_size);
        cuda_hessians_.Resize(total_size);
      }
      gradients_pointer_ = cuda_gradients_.RawData();
      hessians_pointer_ = cuda_hessians_.RawData();
    } else {
    #endif  // USE_CUDA
      #ifdef USE_METAL
      if (config_->device_type == std::string("metal") &&
          metal_gradients_.Resize(total_size) && metal_hessians_.Resize(total_size)) {
        gradients_pointer_ = metal_gradients_.data();
        hessians_pointer_ = metal_hessians_.data();
      } else {
        metal_gradients_.Clear();
        metal_hessians_.Clear();
      #endif  // USE_METAL
        if (gradients_.size() < total_size) {
          gradients_.resize(total_size);
          hessians_.resize(total_size);
        }
        gradients_pointer_ = gradients_.data();
        hessians_pointer_ = hessians_.data();
      #ifdef USE_METAL
      }
      #endif  // USE_METAL
    #ifdef USE_CUDA
    }
    #endif  // USE_CUDA
  } else if (data_sample_strategy_->IsHessianChange() || (is_use_subset && bag_data_cnt < num_data_ && !boosting_on_gpu_)) {
    if (gradients_.size() < total_size) {
      gradients_.resize(total_size);
      hessians_.resize(total_size);
    }
    gradients_pointer_ = gradients_.data();
    hessians_pointer_ = hessians_.data();
  }
}

}  // namespace Falcata
