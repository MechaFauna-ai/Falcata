/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>
#include <Falcata/c_api.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "../../src/treelearner/linear_leaf_solver.h"
#include "../../src/treelearner/linear_tree_learner.h"

namespace {

class ExposedLinearTreeLearner : public Falcata::LinearTreeLearner<Falcata::SerialTreeLearner> {
 public:
  explicit ExposedLinearTreeLearner(const Falcata::Config* config)
      : Falcata::LinearTreeLearner<Falcata::SerialTreeLearner>(config) {}

  void SetLeafMapForTest(const std::vector<int>& map, int num_leaves) {
    leaf_map_ = map;
    // Build a matching data_partition_ for non-NaN leaf_count queries.
    std::vector<int> valid_map(map.size(), 0);
    for (size_t i = 0; i < map.size(); ++i) {
      valid_map[i] = (map[i] >= 0) ? map[i] : 0;
    }
    this->data_partition_->ResetByLeafPred(valid_map, num_leaves);
  }
};

// Reference scalar implementation matching the original pre-optimization
// LinearTreeLearner::CalculateLinear exact floating-point order.
template <bool HAS_NAN>
void ReferenceCalculateLinear(Falcata::Tree* tree,
                              const Falcata::Dataset* dataset,
                              const std::vector<int>& leaf_map,
                              const std::vector<int>& leaf_counts,
                              const Falcata::score_t* gradients,
                              const Falcata::score_t* hessians,
                              double linear_lambda,
                              const Falcata::Tree* old_tree,
                              double decay_rate,
                              bool deterministic,
                              int num_threads) {
  const bool is_refit = old_tree != nullptr;
  tree->SetIsLinear(true);
  const int num_leaves = tree->num_leaves();
  const int num_data = dataset->num_data();

  std::vector<std::vector<int>> leaf_features(num_leaves);
  std::vector<std::vector<int>> leaf_old_coeff_idx(num_leaves);
  std::vector<std::vector<const float*>> raw_ptrs(num_leaves);
  size_t max_num_features = 0;
  for (int i = 0; i < num_leaves; ++i) {
    std::vector<int> raw = is_refit ? tree->LeafFeatures(i) : tree->branch_features(i);
    std::sort(raw.begin(), raw.end());
    raw.erase(std::unique(raw.begin(), raw.end()), raw.end());
    for (size_t j = 0; j < raw.size(); ++j) {
      const int feat = dataset->InnerFeatureIndex(raw[j]);
      if (feat < 0) continue;
      if (dataset->FeatureBinMapper(feat)->bin_type() == Falcata::BinType::NumericalBin) {
        leaf_features[i].push_back(feat);
        leaf_old_coeff_idx[i].push_back(static_cast<int>(j));
        raw_ptrs[i].push_back(dataset->raw_index(feat));
      }
    }
    max_num_features = std::max(max_num_features, leaf_features[i].size());
  }

  std::vector<std::vector<std::vector<double>>> xthx_t(num_threads, std::vector<std::vector<double>>(num_leaves));
  std::vector<std::vector<std::vector<double>>> xtg_t(num_threads, std::vector<std::vector<double>>(num_leaves));
  std::vector<std::vector<int>> nonzero_t(num_threads, std::vector<int>(num_leaves, 0));
  for (int t = 0; t < num_threads; ++t) {
    for (int l = 0; l < num_leaves; ++l) {
      const size_t nf = leaf_features[l].size();
      xthx_t[t][l].assign((nf + 1) * (nf + 2) / 2, 0.0);
      xtg_t[t][l].assign(nf + 1, 0.0);
    }
  }

  [[maybe_unused]] const bool parallel_rows = (num_data > 1024) && !deterministic;
#pragma omp parallel num_threads(num_threads) if (parallel_rows)
  {
    std::vector<float> curr_row(max_num_features + 1);
    const int tid = omp_get_thread_num();
#pragma omp for schedule(static)
    for (int i = 0; i < num_data; ++i) {
      const int leaf_num = leaf_map[i];
      if (leaf_num < 0) continue;
      const int num_feat = static_cast<int>(leaf_features[leaf_num].size());
      bool bad = false;
      for (int f = 0; f < num_feat; ++f) {
        const float val = raw_ptrs[leaf_num][f][i];
        if constexpr (HAS_NAN) {
          if (!std::isfinite(val)) {
            bad = true;
            break;
          }
        }
        curr_row[f] = val;
      }
      if constexpr (HAS_NAN) {
        if (bad) continue;
        if (num_feat > 0) nonzero_t[tid][leaf_num] += 1;
      }
      curr_row[num_feat] = 1.0f;
      const float h = static_cast<float>(hessians[i]);
      const float g = static_cast<float>(gradients[i]);
      int j = 0;
      for (int f1 = 0; f1 < num_feat + 1; ++f1) {
        double f1_val = static_cast<double>(curr_row[f1]);
        xtg_t[tid][leaf_num][f1] += f1_val * g;
        f1_val *= h;
        for (int f2 = f1; f2 < num_feat + 1; ++f2) {
          xthx_t[tid][leaf_num][j] += f1_val * curr_row[f2];
          ++j;
        }
      }
    }
  }

  std::vector<std::vector<double>> leaf_xthx(num_leaves);
  std::vector<std::vector<double>> leaf_xtg(num_leaves);
  std::vector<int> leaf_nz(num_leaves, 0);
  double sum_h_all = 0.0;
  int64_t cnt_all = 0;
  for (int l = 0; l < num_leaves; ++l) {
    const int nf = static_cast<int>(leaf_features[l].size());
    leaf_xthx[l].assign((nf + 1) * (nf + 2) / 2, 0.0);
    leaf_xtg[l].assign(nf + 1, 0.0);
    int total_nz = 0;
    for (int t = 0; t < num_threads; ++t) {
      for (size_t j = 0; j < leaf_xthx[l].size(); ++j) leaf_xthx[l][j] += xthx_t[t][l][j];
      for (size_t j = 0; j < leaf_xtg[l].size(); ++j) leaf_xtg[l][j] += xtg_t[t][l][j];
      if constexpr (HAS_NAN) total_nz += nonzero_t[t][l];
    }
    if constexpr (!HAS_NAN) total_nz = leaf_counts[l];
    leaf_nz[l] = total_nz;
    if (total_nz > 0) {
      const double leaf_h = leaf_xthx[l].back();
      if (std::isfinite(leaf_h) && leaf_h > 0.0) {
        sum_h_all += leaf_h;
        cnt_all += total_nz;
      }
    }
  }
  const double tree_mean_h = (cnt_all > 0) ? (sum_h_all / static_cast<double>(cnt_all)) : 0.0;

  const bool plain_leaves_constant = Falcata::LinearLeafSolver::PlainLeavesKeepConstant(old_tree, 0.0);
  for (int l = 0; l < num_leaves; ++l) {
    const int nf = static_cast<int>(leaf_features[l].size());
    const int total_nz = leaf_nz[l];
    if (Falcata::LinearLeafSolver::KeepsConstant(nf, total_nz, 1, old_tree, l, plain_leaves_constant)) {
      if (is_refit) {
        Falcata::LinearLeafSolver::StoreRefitConstant(tree, *old_tree, l, leaf_features[l], leaf_old_coeff_idx[l],
                                                       dataset, decay_rate);
      } else {
        tree->SetLeafConst(l, tree->LeafOutput(l));
      }
      continue;
    }
    Falcata::LinearLeafSolver::SolveOptions solve_opts;
    solve_opts.stabilize = true;
    solve_opts.use_hessian_prior = false;
    solve_opts.leaf_count = total_nz;
    solve_opts.tree_mean_h = tree_mean_h;
    solve_opts.max_delta_step = 0.0;
    solve_opts.old_tree = old_tree;
    Falcata::LinearLeafSolver::SolveAndStore(
        tree, l, nf, leaf_xthx[l].data(), leaf_xtg[l].data(),
        leaf_features[l], dataset, linear_lambda,
        is_refit, decay_rate, tree->shrinkage(), leaf_old_coeff_idx[l],
        solve_opts);
  }
}

void AssertTreesBitIdentical(const Falcata::Tree& a, const Falcata::Tree& b) {
  ASSERT_EQ(a.num_leaves(), b.num_leaves());
  for (int l = 0; l < a.num_leaves(); ++l) {
    EXPECT_EQ(a.LeafConst(l), b.LeafConst(l)) << "leaf=" << l;
    EXPECT_EQ(a.LeafFeatures(l), b.LeafFeatures(l)) << "leaf=" << l;
    EXPECT_EQ(a.LeafFeaturesInner(l), b.LeafFeaturesInner(l)) << "leaf=" << l;
    EXPECT_EQ(a.LeafCoeffs(l), b.LeafCoeffs(l)) << "leaf=" << l;
  }
}

// Build a binary chain tree of `num_splits` splits using features `0 .. num_splits-1`
// so the deepest leaf has `num_splits` distinct branch features.
std::unique_ptr<Falcata::Tree> MakeChainTree(int num_splits) {
  auto tree = std::make_unique<Falcata::Tree>(num_splits + 1, true, true);
  int leaf_to_split = 0;
  for (int s = 0; s < num_splits; ++s) {
    const int right_leaf = tree->Split(
        leaf_to_split, s, s, 0, 0.0,
        -0.1 * (s + 1), 0.1 * (s + 1),
        10, 10, 1.0, 1.0, 1.0f,
        Falcata::MissingType::None, true);
    leaf_to_split = right_leaf;
  }
  return tree;
}

struct ThreadCountGuard {
  int saved;
  ThreadCountGuard() : saved(OMP_NUM_THREADS()) {}
  ~ThreadCountGuard() { OMP_SET_NUM_THREADS(saved); }
};

struct DatasetHandleGuard {
  DatasetHandle handle = nullptr;
  ~DatasetHandleGuard() {
    if (handle != nullptr) {
      FLC_DatasetFree(handle);
    }
  }
};

}  // namespace

TEST(LinearTreeNormalEq, ParallelReductionAndStackOverflowScratchBitIdentical) {
  // 70 features so a deep chain exercises BOTH need_heap_row (>64) and need_heap_agg (>512).
  constexpr int kRows = 2500;
  constexpr int kCols = 70;
  std::vector<double> data(kRows * kCols);
  std::vector<Falcata::score_t> grads(kRows);
  std::vector<Falcata::score_t> hess(kRows);
  for (int i = 0; i < kRows; ++i) {
    for (int f = 0; f < kCols; ++f) {
      data[i * kCols + f] = std::sin(0.13 * (i + 1) + 0.37 * (f + 1)) + 0.05 * ((i + f) % 11);
    }
    grads[i] = static_cast<Falcata::score_t>(std::cos(0.17 * (i + 1)));
    hess[i] = static_cast<Falcata::score_t>(0.5 + 0.25 * ((i % 7) + 1));
  }
  // Inject NaN and +inf into feature 2 for some rows.
  for (int i = 0; i < kRows; i += 29) {
    data[i * kCols + 2] = (i % 58 == 0) ? std::numeric_limits<double>::quiet_NaN()
                                        : std::numeric_limits<double>::infinity();
  }

  DatasetHandleGuard ds_guard;
  ASSERT_EQ(FLC_DatasetCreateFromMat(
      data.data(), C_API_DTYPE_FLOAT64, kRows, kCols, 1,
      "linear_tree=true min_data_in_bin=1 min_data_in_leaf=1 feature_pre_filter=false verbosity=-1",
      nullptr, &ds_guard.handle), 0);
  auto* dataset = static_cast<const Falcata::Dataset*>(ds_guard.handle);

  ThreadCountGuard thread_guard;
  for (int num_threads : {1, 4}) {
    OMP_SET_NUM_THREADS(num_threads);
    for (bool deterministic : {false, true}) {
      Falcata::Config config;
      config.linear_tree = true;
      config.num_leaves = kCols + 1;
      config.num_threads = num_threads;
      config.deterministic = deterministic;
      config.linear_lambda = 0.05;
      config.refit_decay_rate = 0.4;

      ExposedLinearTreeLearner learner(&config);
      learner.Init(dataset, false);

      // Test both small-width (stack path, 8 splits) and wide (heap scratch path, 68 splits)
      // on the same learner instance to exercise capacity reuse + growth.
      for (int num_splits : {8, 68}) {
        const int num_leaves = num_splits + 1;
        auto actual_tree = MakeChainTree(num_splits);
        auto ref_tree = MakeChainTree(num_splits);

        std::vector<int> leaf_map(kRows);
        std::vector<int> leaf_counts(num_leaves, 0);
        for (int i = 0; i < kRows; ++i) {
          // Leave some rows as -1 (bagged out) on the wide pass.
          if (num_splits == 68 && (i % 13 == 0)) {
            leaf_map[i] = -1;
          } else {
            // Put many rows into the deepest leaf so it has enough rows to solve,
            // and leave leaf 0 with very few rows so fallback-to-constant runs too.
            int l = (i < 2) ? 0 : (1 + (i % (num_leaves - 1)));
            if (i % 3 == 0) l = num_leaves - 1;
            leaf_map[i] = l;
            leaf_counts[l] += 1;
          }
        }
        learner.SetLeafMapForTest(leaf_map, num_leaves);

        // Pass 1: HAS_NAN = true
        learner.CalculateLinear<true>(actual_tree.get(), nullptr, grads.data(), hess.data(), false);
        ReferenceCalculateLinear<true>(
            ref_tree.get(), dataset, leaf_map, leaf_counts, grads.data(), hess.data(),
            config.linear_lambda, nullptr, config.refit_decay_rate, deterministic, num_threads);
        AssertTreesBitIdentical(*actual_tree, *ref_tree);

        // Pass 2: refit of the fitted tree
        const Falcata::Tree old_tree(*actual_tree);
        learner.CalculateLinear<true>(actual_tree.get(), &old_tree, grads.data(), hess.data(), false);
        ReferenceCalculateLinear<true>(
            ref_tree.get(), dataset, leaf_map, leaf_counts, grads.data(), hess.data(),
            config.linear_lambda, &old_tree, config.refit_decay_rate, deterministic, num_threads);
        AssertTreesBitIdentical(*actual_tree, *ref_tree);
      }
    }
  }
}

TEST(LinearTreeNormalEq, NoNanMultiThreadMatchesReference) {
  constexpr int kRows = 3000;
  constexpr int kCols = 16;
  std::vector<double> data(kRows * kCols);
  std::vector<Falcata::score_t> grads(kRows);
  std::vector<Falcata::score_t> hess(kRows);
  for (int i = 0; i < kRows; ++i) {
    for (int f = 0; f < kCols; ++f) {
      data[i * kCols + f] = std::cos(0.11 * (i + 1) + 0.29 * (f + 1));
    }
    grads[i] = static_cast<Falcata::score_t>(std::sin(0.23 * (i + 1)));
    hess[i] = static_cast<Falcata::score_t>(1.0 + 0.1 * (i % 5));
  }

  DatasetHandleGuard ds_guard;
  ASSERT_EQ(FLC_DatasetCreateFromMat(
      data.data(), C_API_DTYPE_FLOAT64, kRows, kCols, 1,
      "linear_tree=true min_data_in_bin=1 min_data_in_leaf=1 feature_pre_filter=false verbosity=-1",
      nullptr, &ds_guard.handle), 0);
  auto* dataset = static_cast<const Falcata::Dataset*>(ds_guard.handle);

  ThreadCountGuard thread_guard;
  OMP_SET_NUM_THREADS(4);

  Falcata::Config config;
  config.linear_tree = true;
  config.num_leaves = 17;
  config.num_threads = 4;
  config.deterministic = false;
  config.linear_lambda = 0.01;

  ExposedLinearTreeLearner learner(&config);
  learner.Init(dataset, false);

  auto actual_tree = MakeChainTree(12);
  auto ref_tree = MakeChainTree(12);
  const int num_leaves = actual_tree->num_leaves();
  std::vector<int> leaf_map(kRows);
  std::vector<int> leaf_counts(num_leaves, 0);
  for (int i = 0; i < kRows; ++i) {
    const int l = i % num_leaves;
    leaf_map[i] = l;
    leaf_counts[l] += 1;
  }
  learner.SetLeafMapForTest(leaf_map, num_leaves);

  learner.CalculateLinear<false>(actual_tree.get(), nullptr, grads.data(), hess.data(), false);
  ReferenceCalculateLinear<false>(
      ref_tree.get(), dataset, leaf_map, leaf_counts, grads.data(), hess.data(),
      config.linear_lambda, nullptr, config.refit_decay_rate, false, 4);
  AssertTreesBitIdentical(*actual_tree, *ref_tree);
}
