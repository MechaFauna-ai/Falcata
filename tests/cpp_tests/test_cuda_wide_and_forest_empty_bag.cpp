/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include <gtest/gtest.h>
#include <Falcata/c_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace {

std::vector<double> TrainAndPredictCUDA(const std::vector<float>& X,
                                        const std::vector<float>& y,
                                        int nrow, int ncol,
                                        const std::string& params,
                                        int num_rounds) {
  DatasetHandle ds = nullptr;
  EXPECT_EQ(0, FLC_DatasetCreateFromMat(
      X.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1, params.c_str(), nullptr, &ds));
  EXPECT_EQ(0, FLC_DatasetSetField(ds, "label", y.data(), nrow, C_API_DTYPE_FLOAT32));
  BoosterHandle bst = nullptr;
  EXPECT_EQ(0, FLC_BoosterCreate(ds, params.c_str(), &bst));
  for (int it = 0; it < num_rounds; ++it) {
    int finished = 0;
    EXPECT_EQ(0, FLC_BoosterUpdateOneIter(bst, &finished));
    if (finished) break;
  }
  std::vector<double> preds(static_cast<size_t>(nrow), 0.0);
  int64_t out_len = 0;
  EXPECT_EQ(0, FLC_BoosterPredictForMat(
      bst, X.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1,
      C_API_PREDICT_NORMAL, 0, -1, "num_threads=2", &out_len, preds.data()));
  EXPECT_EQ(nrow, out_len);
  EXPECT_EQ(0, FLC_BoosterFree(bst));
  EXPECT_EQ(0, FLC_DatasetFree(ds));
  return preds;
}

}  // namespace

TEST(CUDAForestEmptyBagTest, BatchedMatchesSequentialWithEmptyBags) {
  // Regression for #1397: empty bags in batched CUDA RF must not advance per-tree
  // counters (bynode, extra_trees, discretizer, oblivious) or ColSampler::ResetByTree.
  constexpr int kRows = 12;
  constexpr int kCols = 8;
  std::mt19937 rng(0);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::vector<float> X(static_cast<size_t>(kRows) * static_cast<size_t>(kCols));
  std::vector<float> y(kRows, 0.0f);
  for (int r = 0; r < kRows; ++r) {
    for (int c = 0; c < kCols; ++c) {
      X[static_cast<size_t>(r) * kCols + c] = static_cast<float>(normal(rng));
    }
    y[r] = X[static_cast<size_t>(r) * kCols] + 0.2f * static_cast<float>(normal(rng));
  }

  const char* variants[] = {
      "",
      " feature_fraction=0.5",
      " feature_fraction_bynode=0.5",
      " extra_trees=true",
      " feature_fraction=0.5 feature_fraction_bylevel=0.5",
      " feature_fraction=0.5 feature_fraction_bynode=0.5 extra_trees=true",
      " tree_growth=oblivious max_depth=3 feature_fraction=0.5",
      " honest=true feature_fraction=0.5",
  };
  struct Mode {
    const char* name;
    const char* extra_cfg;
    const char* plan_off;
    const char* plan_on;
  };
  const Mode modes[] = {
      {"deterministic_default", " deterministic=true",
       "auto,forest_batched:off", "auto,forest_batched:on"},
      {"stochastic_group4", " quant_mode=stochastic",
       "auto,forest_batched:off", "auto,forest_group:4"},
      {"fixedpoint_no_ef_group4", " quant_mode=fixedpoint deterministic=true",
       "auto,quant_ef:off,device_tree:off,forest_batched:off",
       "auto,quant_ef:off,device_tree:off,forest_group:4"},
  };
  for (const auto& mode : modes) {
    for (const char* extra : variants) {
      const std::string base =
          std::string("objective=regression boosting=rf bagging_freq=1 bagging_fraction=0.12 "
                      "min_data_in_leaf=1 min_data_in_bin=1 min_sum_hessian_in_leaf=0 "
                      "num_leaves=8 verbose=-1 device_type=cuda seed=3") +
          mode.extra_cfg + extra;
      const std::vector<double> p_off = TrainAndPredictCUDA(
          X, y, kRows, kCols, base + " cuda_plan=" + mode.plan_off, 60);
      const std::vector<double> p_on = TrainAndPredictCUDA(
          X, y, kRows, kCols, base + " cuda_plan=" + mode.plan_on, 60);
      double max_diff = 0.0;
      for (int r = 0; r < kRows; ++r) {
        max_diff = std::max(max_diff, std::abs(p_off[r] - p_on[r]));
      }
      EXPECT_EQ(0.0, max_diff)
          << "Mode '" << mode.name << "' variant '" << extra << "' diverged: max_diff=" << max_diff;
    }
  }

  // Multiclass with multi-job groups and empty bags.
  std::vector<float> y_mc(kRows, 0.0f);
  for (int r = 0; r < kRows; ++r) {
    y_mc[r] = static_cast<float>(r % 3);
  }
  const std::string mc_base =
      "objective=multiclass num_class=3 boosting=rf bagging_freq=1 bagging_fraction=0.12 "
      "min_data_in_leaf=1 min_data_in_bin=1 min_sum_hessian_in_leaf=0 num_leaves=8 "
      "feature_fraction=0.5 feature_fraction_bynode=0.5 quant_mode=stochastic "
      "verbose=-1 device_type=cuda seed=3";
  DatasetHandle ds_off = nullptr, ds_on = nullptr;
  ASSERT_EQ(0, FLC_DatasetCreateFromMat(
      X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1, mc_base.c_str(), nullptr, &ds_off));
  ASSERT_EQ(0, FLC_DatasetSetField(ds_off, "label", y_mc.data(), kRows, C_API_DTYPE_FLOAT32));
  ASSERT_EQ(0, FLC_DatasetCreateFromMat(
      X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1, mc_base.c_str(), nullptr, &ds_on));
  ASSERT_EQ(0, FLC_DatasetSetField(ds_on, "label", y_mc.data(), kRows, C_API_DTYPE_FLOAT32));
  BoosterHandle b_off = nullptr, b_on = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreate(ds_off, (mc_base + " cuda_plan=auto,forest_batched:off").c_str(), &b_off));
  ASSERT_EQ(0, FLC_BoosterCreate(ds_on, (mc_base + " cuda_plan=auto,forest_group:6").c_str(), &b_on));
  for (int it = 0; it < 30; ++it) {
    int fin_off = 0, fin_on = 0;
    ASSERT_EQ(0, FLC_BoosterUpdateOneIter(b_off, &fin_off));
    ASSERT_EQ(0, FLC_BoosterUpdateOneIter(b_on, &fin_on));
  }
  std::vector<double> mc_off(static_cast<size_t>(kRows) * 3, 0.0);
  std::vector<double> mc_on(static_cast<size_t>(kRows) * 3, 0.0);
  int64_t len_off = 0, len_on = 0;
  ASSERT_EQ(0, FLC_BoosterPredictForMat(
      b_off, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
      C_API_PREDICT_NORMAL, 0, -1, "num_threads=2", &len_off, mc_off.data()));
  ASSERT_EQ(0, FLC_BoosterPredictForMat(
      b_on, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
      C_API_PREDICT_NORMAL, 0, -1, "num_threads=2", &len_on, mc_on.data()));
  ASSERT_EQ(len_off, len_on);
  for (int64_t i = 0; i < len_off; ++i) {
    EXPECT_EQ(mc_off[static_cast<size_t>(i)], mc_on[static_cast<size_t>(i)]);
  }
  EXPECT_EQ(0, FLC_BoosterFree(b_off));
  EXPECT_EQ(0, FLC_BoosterFree(b_on));
  EXPECT_EQ(0, FLC_DatasetFree(ds_off));
  EXPECT_EQ(0, FLC_DatasetFree(ds_on));
}

TEST(CUDAWideByNodeTest, MatchesStandardCUDALearner) {
  // Regression for #1398: CUDA wide_bynode_histograms=true must match standard CUDA
  // keyed per-node sampling, unkeyed leaf evaluation order, and path_smooth split math.
  constexpr int kRows = 320;
  constexpr int kCols = 1100;
  std::mt19937 rng(42);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::vector<float> X(static_cast<size_t>(kRows) * static_cast<size_t>(kCols));
  std::vector<float> y(kRows, 0.0f);
  for (int r = 0; r < kRows; ++r) {
    double acc = normal(rng);
    for (int c = 0; c < kCols; ++c) {
      const float v = static_cast<float>(normal(rng));
      X[static_cast<size_t>(r) * kCols + c] = v;
      if (c < 8) {
        acc += (2.0 - 0.2 * c) * static_cast<double>(v);
      }
    }
    y[r] = static_cast<float>(acc);
  }

  const char* variants[] = {
      " cuda_plan=auto,nonquant_deterministic:on",
      " cuda_plan=auto,level_bynode_masks:off,nonquant_deterministic:on",
      " feature_fraction_bylevel=0.5 cuda_plan=auto,nonquant_deterministic:on",
      " path_smooth=5.0 cuda_plan=auto,nonquant_deterministic:on",
      " lambda_l1=0.5 lambda_l2=2.0 max_delta_step=0.5 cuda_plan=auto,nonquant_deterministic:on",
  };
  for (const char* extra : variants) {
    const std::string base =
        std::string("objective=regression device_type=cuda quant_mode=none num_leaves=15 "
                    "min_data_in_leaf=5 feature_fraction_bynode=0.1 seed=0 num_threads=2 verbose=-1") +
        extra;
    const std::vector<double> p_wide = TrainAndPredictCUDA(
        X, y, kRows, kCols, base + " wide_bynode_histograms=true", 10);
    const std::vector<double> p_std = TrainAndPredictCUDA(
        X, y, kRows, kCols, base + " wide_bynode_histograms=false", 10);
    double max_diff = 0.0;
    for (int r = 0; r < kRows; ++r) {
      max_diff = std::max(max_diff, std::abs(p_wide[r] - p_std[r]));
    }
    EXPECT_LT(max_diff, 1e-12) << "Variant '" << extra << "' diverged: max_diff=" << max_diff;
  }
}

#endif  // USE_CUDA
