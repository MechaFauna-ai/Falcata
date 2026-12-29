/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#include <Falcata/c_api.h>
#include <Falcata/tree.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Falcata/utils/feistel_permute.hpp>

#include "../../src/boosting/gbdt.h"
#include "../../src/fit_many/fit_many_math.hpp"
#include "../../src/treelearner/vector_leaf_cat_sort.hpp"

namespace Falcata {
namespace {

// ===========================================================================
// #1373: fit_many uniform permutation (FMFeistelPermute / FMSampleNodeFeatureSlot / FMSampleRowMult)
// ===========================================================================

TEST(FitManyUniformity1373, BijectionAndRotEquivalence) {
  const std::vector<int32_t> sizes = {1, 2, 3, 4, 5, 7, 12, 16, 17, 28, 32, 33, 48, 64, 100};
  for (int32_t n : sizes) {
    const int32_t bits = FMComputeFeistelBits(n);
    for (uint32_t seed = 1u; seed <= 16u; ++seed) {
      const uint32_t tag = seed * 0x9E3779B1u + 0x12345u;
      const uint64_t key = SplitMix64Mix((static_cast<uint64_t>(seed) << 32) | static_cast<uint64_t>(tag));
      const int32_t rot = (n <= 32) ? 0 : UniformBijectionRotation(key, n);
      std::vector<int32_t> seen(static_cast<size_t>(n), 0);
      for (int32_t k = 0; k < n; ++k) {
        const int32_t p = FMFeistelPermute(k, n, bits, seed, tag);
        const int32_t p_rot = UniformBijectionPermuteWithRot(key, k, n, bits, rot);
        ASSERT_EQ(p, p_rot);
        ASSERT_GE(p, 0);
        ASSERT_LT(p, n);
        ++seen[static_cast<size_t>(p)];
      }
      for (int32_t i = 0; i < n; ++i) {
        EXPECT_EQ(seen[static_cast<size_t>(i)], 1) << "n=" << n << " seed=" << seed << " i=" << i;
      }
    }
  }
}

TEST(FitManyUniformity1373, SingletonAndPairChiSquaredUniform) {
  const std::vector<int32_t> sizes = {2, 3, 5, 12, 16, 17, 28, 32, 33, 64};
  for (int32_t n : sizes) {
    const int kTrials = (n >= 64) ? 400000 : 120000;
    std::vector<uint64_t> counts(static_cast<size_t>(n), 0ULL);
    std::vector<uint64_t> pairs(static_cast<size_t>(n) * static_cast<size_t>(n), 0ULL);
    for (int i = 0; i < kTrials; ++i) {
      const uint32_t seed = static_cast<uint32_t>(100 + (i / 1024));
      const int32_t tree_id = i % 1024;
      const int32_t node_id = (i / 17) % 15;
      const int32_t f0 = FMSampleNodeFeatureSlot(0, n, 1, seed, tree_id, node_id);
      const int32_t f1 = FMSampleNodeFeatureSlot(1, n, 2, seed, tree_id, node_id);
      ASSERT_GE(f0, 0);
      ASSERT_LT(f0, n);
      ++counts[static_cast<size_t>(f0)];
      if (n > 2) {
        ASSERT_NE(f0, f1);
        ++pairs[static_cast<size_t>(f0) * static_cast<size_t>(n) + static_cast<size_t>(f1)];
      }
    }
    const double exp1 = static_cast<double>(kTrials) / static_cast<double>(n);
    double chi1 = 0.0;
    for (int32_t a = 0; a < n; ++a) {
      const double diff = static_cast<double>(counts[static_cast<size_t>(a)]) - exp1;
      chi1 += (diff * diff) / exp1;
    }
    const double dof1 = static_cast<double>(n - 1);
    const double z1 = (chi1 - dof1) / std::sqrt(2.0 * dof1);
    EXPECT_LT(z1, 4.5) << "singleton n=" << n << " chi2/dof=" << (chi1 / dof1) << " z=" << z1;

    if (n > 2) {
      const double exp2 = static_cast<double>(kTrials) / (static_cast<double>(n) * static_cast<double>(n - 1));
      double chi2 = 0.0;
      for (int32_t a = 0; a < n; ++a) {
        for (int32_t b = 0; b < n; ++b) {
          if (a == b) continue;
          const double diff =
              static_cast<double>(pairs[static_cast<size_t>(a) * static_cast<size_t>(n) + static_cast<size_t>(b)]) -
              exp2;
          chi2 += (diff * diff) / exp2;
        }
      }
      const double dof2 = static_cast<double>(n * (n - 1) - 1);
      const double z2 = (chi2 - dof2) / std::sqrt(2.0 * dof2);
      EXPECT_LT(z2, 4.5) << "pair n=" << n << " chi2/dof=" << (chi2 / dof2) << " z=" << z2;
    }
  }
}

TEST(FitManyUniformity1373, RowSubsampleExactCountAndUniform) {
  for (int32_t n : {5, 17, 32, 33, 64}) {
    const int32_t bits = FMComputeFeistelBits(n);
    const double subsample = 0.6;
    const int32_t k_sub = static_cast<int32_t>(std::floor(subsample * static_cast<double>(n) + 1e-9));
    constexpr int kTrees = 5000;
    std::vector<uint64_t> row_hits(static_cast<size_t>(n), 0ULL);
    for (int t = 0; t < kTrees; ++t) {
      int32_t chosen = 0;
      for (int32_t r = 0; r < n; ++r) {
        const uint8_t m = FMSampleRowMult(r, n, bits, subsample, /*bootstrap=*/0, /*model_seed=*/42u, t);
        ASSERT_LE(m, 1u);
        chosen += m;
        row_hits[static_cast<size_t>(r)] += m;
      }
      ASSERT_EQ(chosen, k_sub) << "n=" << n << " t=" << t;
    }
    const double expected = static_cast<double>(kTrees) * static_cast<double>(k_sub) / static_cast<double>(n);
    double max_rel = 0.0;
    for (int32_t r = 0; r < n; ++r) {
      const double rel = std::fabs(static_cast<double>(row_hits[static_cast<size_t>(r)]) - expected) / expected;
      if (rel > max_rel) max_rel = rel;
    }
    EXPECT_LT(max_rel, 0.08) << "n=" << n << " max_rel=" << max_rel;
  }
}

// ===========================================================================
// #1329: Vector-leaf categorical sort direction (scale-invariant, non-canceling)
// ===========================================================================

TEST(VectorLeafCatSort1329, DuplicatedTargetsMatchScalar) {
  const std::vector<double> scalar = {-2.5, 0.4, 3.1, -0.7, 1.8, -1.2};
  const int C = static_cast<int>(scalar.size());
  const int K = 4;
  std::vector<double> vals(static_cast<size_t>(C * K));
  std::vector<std::pair<double, int>> bins;
  for (int i = 0; i < C; ++i) {
    bins.emplace_back(0.0, i + 1);
    for (int k = 0; k < K; ++k) {
      vals[static_cast<size_t>(i * K + k)] = scalar[static_cast<size_t>(i)];
    }
  }
  ComputeVectorCatSortKeysCPU(vals.data(), C, K, &bins);
  std::stable_sort(bins.begin(), bins.end(),
                   [](const auto& a, const auto& b) { return a.first < b.first; });
  std::vector<std::pair<double, int>> expected;
  for (int i = 0; i < C; ++i) {
    expected.emplace_back(scalar[static_cast<size_t>(i)], i + 1);
  }
  std::stable_sort(expected.begin(), expected.end(),
                   [](const auto& a, const auto& b) { return a.first < b.first; });
  for (int i = 0; i < C; ++i) {
    EXPECT_EQ(bins[static_cast<size_t>(i)].second, expected[static_cast<size_t>(i)].second);
  }
}

TEST(VectorLeafCatSort1329, SoftmaxZeroSumNonCancelingAndScaleInvariant) {
  // Zero-sum rows (softmax gradients): sum_k v_c[k] == 0 for every category c.
  const std::vector<std::vector<double>> raw = {
      {-0.70, 0.25, 0.25, 0.20},
      {0.25, -0.65, 0.20, 0.20},
      {0.20, 0.20, -0.60, 0.20},
      {0.20, 0.20, 0.25, -0.65},
      {-0.50, 0.15, 0.15, 0.20},
      {0.15, -0.45, 0.15, 0.15},
  };
  const int C = static_cast<int>(raw.size());
  const int K = 4;
  auto get_order = [&](double scale) {
    std::vector<double> vals(static_cast<size_t>(C * K));
    std::vector<std::pair<double, int>> bins;
    for (int i = 0; i < C; ++i) {
      bins.emplace_back(0.0, i + 1);
      for (int k = 0; k < K; ++k) {
        vals[static_cast<size_t>(i * K + k)] = raw[static_cast<size_t>(i)][static_cast<size_t>(k)] * scale;
      }
    }
    ComputeVectorCatSortKeysCPU(vals.data(), C, K, &bins);
    // Must not collapse to zero.
    double max_abs_key = 0.0;
    for (const auto& kv : bins) {
      max_abs_key = std::max(max_abs_key, std::fabs(kv.first));
    }
    EXPECT_GT(max_abs_key, 1e-3 * scale);
    std::stable_sort(bins.begin(), bins.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<int> order;
    for (const auto& kv : bins) order.push_back(kv.second);
    return order;
  };
  const auto base_order = get_order(1.0);
  for (double s : {0.001, 0.7, 1.1, 3.0, 5.3, 1e6}) {
    EXPECT_EQ(get_order(s), base_order) << "scale=" << s;
  }
}

TEST(VectorLeafCatSort1329, EdgeCasesZeroVarianceAndNaNIsolation) {
  // Zero variance across categories: all sort keys are 0.0 (no NaN/Inf).
  {
    const std::vector<double> vals = {1.0, -1.0, 1.0, -1.0, 1.0, -1.0};
    std::vector<std::pair<double, int>> bins = {{0.0, 1}, {0.0, 2}, {0.0, 3}};
    ComputeVectorCatSortKeysCPU(vals.data(), 3, 2, &bins);
    for (const auto& kv : bins) {
      EXPECT_EQ(kv.first, 0.0);
    }
  }
  // One NaN category must not poison finite categories.
  {
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    const std::vector<double> vals = {
        -1.0, 1.0,
        nan_v, 0.0,
        1.0, -1.0,
        0.0, 0.0,
    };
    std::vector<std::pair<double, int>> bins = {{0.0, 1}, {0.0, 2}, {0.0, 3}, {0.0, 4}};
    ComputeVectorCatSortKeysCPU(vals.data(), 4, 2, &bins);
    EXPECT_TRUE(std::isfinite(bins[0].first));
    EXPECT_TRUE(std::isnan(bins[1].first));
    EXPECT_TRUE(std::isfinite(bins[2].first));
    EXPECT_TRUE(std::isfinite(bins[3].first));
    EXPECT_LT(bins[0].first, bins[3].first);
    EXPECT_LT(bins[3].first, bins[2].first);
  }
}

// ===========================================================================
// #1352: monotone_constraints existing-tree validation
// ===========================================================================

TEST(MonotoneConstraints1352, ExistingTreeValidationScalarAndVector) {
  // Scalar tree splitting on feature 0 with left=2.0 > right=-1.0 (decreasing in feature 0).
  auto scalar_tree = std::make_unique<Tree>(4, false, false);
  scalar_tree->AsConstantTree(0.5, 100);
  scalar_tree->Split(0, 0, 0, 1, 0.5, 2.0, -1.0, 50, 50, 50.0, 50.0, 1.0f, MissingType::None, false);

  std::vector<std::unique_ptr<Tree>> trees;
  trees.push_back(std::move(scalar_tree));

  // Violates +1 constraint on feature 0 -> must throw when the constraint is new or changed.
  EXPECT_THROW(GBDT::CheckMonotoneConstraintsForExistingTrees(trees, {}, {1, 0}), std::runtime_error);
  EXPECT_THROW(GBDT::CheckMonotoneConstraintsForExistingTrees(trees, {-1, 0}, {1, 0}), std::runtime_error);
  // an unchanged constraint is not checked, even if the trees break it; a changed one beside it is
  EXPECT_NO_THROW(GBDT::CheckMonotoneConstraintsForExistingTrees(trees, {1, 0}, {1, 0}));
  EXPECT_NO_THROW(GBDT::CheckMonotoneConstraintsForExistingTrees(trees, {1, 0}, {1, 1}));
  EXPECT_THROW(GBDT::CheckMonotoneConstraintsForExistingTrees(trees, {0, 1}, {1, 1}), std::runtime_error);
  // Satisfies -1 constraint on feature 0 -> passes.
  EXPECT_NO_THROW(GBDT::CheckMonotoneConstraintsForExistingTrees(trees, {}, {-1, 0}));
  EXPECT_NO_THROW(GBDT::CheckMonotoneConstraintsForExistingTrees(trees, {-1, 0}, {-1, 0}));
  // Unconstrained or all-zero -> passes.
  EXPECT_NO_THROW(GBDT::CheckMonotoneConstraintsForExistingTrees(trees, {}, {0, 0}));

  // Non-separated monotone tree (advanced method): split on f0 <= 0.5, then f1 <= 0.5 on both sides
  // with leaves (0, 7) on left and (2, 12) on right -> monotone increasing in f0 despite max(left)=7 > min(right)=2.
  auto adv_tree = std::make_unique<Tree>(4, false, false);
  adv_tree->AsConstantTree(5.25, 100);
  const int r0 = adv_tree->Split(0, 0, 0, 1, 0.5, 3.5, 7.0, 50, 50, 50.0, 50.0, 1.0f, MissingType::None, false);
  adv_tree->Split(0, 1, 1, 1, 0.5, 0.0, 7.0, 25, 25, 25.0, 25.0, 1.0f, MissingType::None, false);
  adv_tree->Split(r0, 1, 1, 1, 0.5, 2.0, 12.0, 25, 25, 25.0, 25.0, 1.0f, MissingType::None, false);
  std::vector<std::unique_ptr<Tree>> adv_trees;
  adv_trees.push_back(std::move(adv_tree));
  EXPECT_NO_THROW(GBDT::CheckMonotoneConstraintsForExistingTrees(adv_trees, {}, {1, 0}));
  EXPECT_THROW(GBDT::CheckMonotoneConstraintsForExistingTrees(adv_trees, {}, {-1, 0}), std::runtime_error);

  // Vector-leaf tree where target 0 is increasing but target 1 is decreasing on feature 0.
  auto vec_tree = std::make_unique<Tree>(4, false, false, 2);
  vec_tree->AsConstantTree(0.0, 100);
  vec_tree->Split(0, 0, 0, 1, 0.5, -1.0, 1.0, 50, 50, 50.0, 50.0, 1.0f, MissingType::None, false);
  vec_tree->SetLeafOutput(0, 0, -1.0);
  vec_tree->SetLeafOutput(1, 0, 1.0);
  vec_tree->SetLeafOutput(0, 1, 2.0);
  vec_tree->SetLeafOutput(1, 1, -2.0);
  std::vector<std::unique_ptr<Tree>> vec_trees;
  vec_trees.push_back(std::move(vec_tree));
  // Target 1 violates +1, target 0 violates -1 -> both must throw!
  EXPECT_THROW(GBDT::CheckMonotoneConstraintsForExistingTrees(vec_trees, {}, {1}), std::runtime_error);
  EXPECT_THROW(GBDT::CheckMonotoneConstraintsForExistingTrees(vec_trees, {}, {-1}), std::runtime_error);

  // Constant stump passes any constraint.
  auto stump = std::make_unique<Tree>(2, false, false);
  stump->AsConstantTree(1.23, 100);
  std::vector<std::unique_ptr<Tree>> stump_trees;
  stump_trees.push_back(std::move(stump));
  EXPECT_NO_THROW(GBDT::CheckMonotoneConstraintsForExistingTrees(stump_trees, {}, {1, -1}));
}

TEST(MonotoneConstraints1352, MultiQuantileAllZeroAllowedViaCAPI) {
  constexpr int kRows = 64;
  std::vector<double> x(static_cast<size_t>(kRows) * 2);
  std::vector<float> y(static_cast<size_t>(kRows));
  for (int i = 0; i < kRows; ++i) {
    x[static_cast<size_t>(i) * 2 + 0] = static_cast<double>(i % 8);
    x[static_cast<size_t>(i) * 2 + 1] = static_cast<double>(i / 8);
    y[static_cast<size_t>(i)] = static_cast<float>(i % 8) - 3.5f;
  }
  DatasetHandle ds = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, kRows, 2, 1, "verbosity=-1", nullptr, &ds), 0);
  ASSERT_EQ(FLC_DatasetSetField(ds, "label", y.data(), kRows, C_API_DTYPE_FLOAT32), 0);

  BoosterHandle bst_zero = nullptr;
  const char* p_zero =
      "objective=multi_quantile quantile_alpha=0.2,0.5,0.8 num_class=3 tree_mode=vector_leaf "
      "device_type=cpu verbosity=-1 monotone_constraints=0,0";
  EXPECT_EQ(FLC_BoosterCreate(ds, p_zero, &bst_zero), 0) << FLC_GetLastError();
  if (bst_zero != nullptr) {
    int is_finished = 0;
    EXPECT_EQ(FLC_BoosterUpdateOneIter(bst_zero, &is_finished), 0) << FLC_GetLastError();
    FLC_BoosterFree(bst_zero);
  }

  BoosterHandle bst_nonzero = nullptr;
  const char* p_nonzero =
      "objective=multi_quantile quantile_alpha=0.2,0.5,0.8 num_class=3 tree_mode=vector_leaf "
      "device_type=cpu verbosity=-1 monotone_constraints=1,0";
  EXPECT_NE(FLC_BoosterCreate(ds, p_nonzero, &bst_nonzero), 0);
  if (bst_nonzero != nullptr) {
    FLC_BoosterFree(bst_nonzero);
  }
  FLC_DatasetFree(ds);
}

}  // namespace
}  // namespace Falcata
