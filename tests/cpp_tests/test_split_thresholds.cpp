/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/c_api_compat.h>

#include <climits>
#include <cstdint>
#include <string>
#include <vector>

namespace {

BoosterHandle LoadModelFromText(const std::string& model_str) {
  int num_iter = 0;
  BoosterHandle booster = nullptr;
  EXPECT_EQ(0, FLC_BoosterLoadModelFromString(model_str.c_str(), &num_iter, &booster));
  EXPECT_NE(booster, nullptr);
  return booster;
}

std::vector<double> GetThresholds(BoosterHandle booster, int start_iter, int num_iter, int feature_idx) {
  int64_t out_len = -1;
  double* out_buf = reinterpret_cast<double*>(0x1);
  EXPECT_EQ(0, FLC_BoosterGetSplitThresholdsOwned(
                   booster, start_iter, num_iter, feature_idx, &out_len, &out_buf));
  std::vector<double> res;
  if (out_len > 0) {
    EXPECT_NE(out_buf, nullptr);
    res.assign(out_buf, out_buf + out_len);
  } else {
    EXPECT_EQ(out_len, 0);
    EXPECT_EQ(out_buf, nullptr);
  }
  FLC_FreeOwnedDoubleBuffer(out_buf);
  return res;
}

}  // namespace

TEST(SplitThresholdsCApi, NumericConstantAndCategoricalModels) {
  // Tree 0: 3 leaves (splits on f0=5.5, f1=2.0)
  // Tree 1: 1 leaf (constant tree, 0 splits)
  // Tree 2: 3 leaves (splits on f0=-1.25, f0=3.75)
  // Tree 3: 2 leaves (categorical split on f2)
  const std::string model =
      "tree\n"
      "version=v4\n"
      "num_class=1\n"
      "num_tree_per_iteration=1\n"
      "label_index=0\n"
      "max_feature_idx=3\n"
      "objective=regression\n"
      "feature_names=f0 f1 f2 f3\n"
      "feature_infos=[0:10] [0:10] 0:1:2 [0:10]\n"
      "\n"
      "Tree=0\n"
      "num_leaves=3\n"
      "num_cat=0\n"
      "split_feature=0 1\n"
      "split_gain=12.5 3.25\n"
      "threshold=5.5 2.0\n"
      "decision_type=2 10\n"
      "left_child=-1 -2\n"
      "right_child=1 -3\n"
      "leaf_value=0.1 0.2 0.3\n"
      "leaf_weight=10 4 6\n"
      "leaf_count=10 4 6\n"
      "internal_value=0.0 0.25\n"
      "internal_weight=20 10\n"
      "internal_count=20 10\n"
      "shrinkage=1\n"
      "\n"
      "Tree=1\n"
      "num_leaves=1\n"
      "num_cat=0\n"
      "leaf_value=1.5\n"
      "leaf_count=20\n"
      "shrinkage=1\n"
      "\n"
      "Tree=2\n"
      "num_leaves=3\n"
      "num_cat=0\n"
      "split_feature=0 0\n"
      "split_gain=4.0 1.5\n"
      "threshold=-1.25 3.75\n"
      "decision_type=2 2\n"
      "left_child=-1 -2\n"
      "right_child=1 -3\n"
      "leaf_value=0.4 0.5 0.6\n"
      "leaf_weight=5 7 8\n"
      "leaf_count=5 7 8\n"
      "internal_value=0.0 0.55\n"
      "internal_weight=20 15\n"
      "internal_count=20 15\n"
      "shrinkage=1\n"
      "\n"
      "Tree=3\n"
      "num_leaves=2\n"
      "num_cat=1\n"
      "split_feature=2\n"
      "split_gain=7.5\n"
      "threshold=0\n"
      "decision_type=5\n"
      "left_child=-1\n"
      "right_child=-2\n"
      "leaf_value=-0.5 0.5\n"
      "leaf_weight=12 8\n"
      "leaf_count=12 8\n"
      "internal_value=0.0\n"
      "internal_weight=20\n"
      "internal_count=20\n"
      "cat_boundaries=0 1\n"
      "cat_threshold=5\n"
      "shrinkage=1\n"
      "\n"
      "end of trees\n";

  BoosterHandle booster = LoadModelFromText(model);

  // All trees for f0 -> 5.5, -1.25, 3.75
  EXPECT_EQ(GetThresholds(booster, 0, -1, 0), (std::vector<double>{5.5, -1.25, 3.75}));
  EXPECT_EQ(GetThresholds(booster, 0, 0, 0), (std::vector<double>{5.5, -1.25, 3.75}));

  // Iteration range slicing
  EXPECT_EQ(GetThresholds(booster, 0, 1, 0), (std::vector<double>{5.5}));
  EXPECT_EQ(GetThresholds(booster, 0, 2, 0), (std::vector<double>{5.5}));
  EXPECT_EQ(GetThresholds(booster, 1, 1, 0), (std::vector<double>{}));  // constant tree only
  EXPECT_EQ(GetThresholds(booster, 2, 1, 0), (std::vector<double>{-1.25, 3.75}));
  EXPECT_EQ(GetThresholds(booster, 100, -1, 0), (std::vector<double>{}));
  EXPECT_EQ(GetThresholds(booster, -5, 1, 0), (std::vector<double>{5.5}));
  EXPECT_EQ(GetThresholds(booster, 0, INT_MAX, 0), (std::vector<double>{5.5, -1.25, 3.75}));
  EXPECT_EQ(GetThresholds(booster, 1, INT_MAX, 0), (std::vector<double>{-1.25, 3.75}));

  // f1 has a single split
  EXPECT_EQ(GetThresholds(booster, 0, -1, 1), (std::vector<double>{2.0}));

  // f3 unused, negative, and out-of-range feature indices return empty
  EXPECT_TRUE(GetThresholds(booster, 0, -1, 3).empty());
  EXPECT_TRUE(GetThresholds(booster, 0, -1, -1).empty());
  EXPECT_TRUE(GetThresholds(booster, 0, -1, 99).empty());

  // Categorical feature f2 is NOT split in iterations [0, 3) -> succeeds with 0 thresholds
  EXPECT_TRUE(GetThresholds(booster, 0, 3, 2).empty());

  // Categorical feature f2 IS split in Tree 3 -> returns -1 and resets outputs
  int64_t out_len = 123;
  double* out_buf = reinterpret_cast<double*>(0x1);
  EXPECT_EQ(-1, FLC_BoosterGetSplitThresholdsOwned(booster, 0, -1, 2, &out_len, &out_buf));
  EXPECT_EQ(out_len, 0);
  EXPECT_EQ(out_buf, nullptr);
  EXPECT_NE(std::string(FLC_GetLastError()).find(
                "Cannot compute split value histogram for the categorical feature"),
            std::string::npos);

  // Compat wrapper works identically
  int64_t compat_len = 0;
  double* compat_buf = nullptr;
  ASSERT_EQ(0, LGBM_BoosterGetSplitThresholdsOwned(booster, 0, -1, 1, &compat_len, &compat_buf));
  ASSERT_EQ(compat_len, 1);
  ASSERT_NE(compat_buf, nullptr);
  EXPECT_DOUBLE_EQ(compat_buf[0], 2.0);
  LGBM_FreeOwnedDoubleBuffer(compat_buf);

  EXPECT_EQ(0, FLC_BoosterFree(booster));
}

TEST(SplitThresholdsCApi, MulticlassIterationScaling) {
  // 2 classes => 2 trees per iteration; 2 iterations total (4 trees).
  const std::string model =
      "tree\n"
      "version=v4\n"
      "num_class=2\n"
      "num_tree_per_iteration=2\n"
      "label_index=0\n"
      "max_feature_idx=1\n"
      "objective=multiclass num_class:2\n"
      "feature_names=f0 f1\n"
      "feature_infos=[0:10] [0:10]\n"
      "\n"
      "Tree=0\n"
      "num_leaves=2\n"
      "num_cat=0\n"
      "split_feature=0\n"
      "split_gain=1.0\n"
      "threshold=1.5\n"
      "decision_type=2\n"
      "left_child=-1\n"
      "right_child=-2\n"
      "leaf_value=0.1 0.2\n"
      "leaf_weight=5 5\n"
      "leaf_count=5 5\n"
      "internal_value=0.0\n"
      "internal_weight=10\n"
      "internal_count=10\n"
      "shrinkage=1\n"
      "\n"
      "Tree=1\n"
      "num_leaves=2\n"
      "num_cat=0\n"
      "split_feature=0\n"
      "split_gain=1.0\n"
      "threshold=2.5\n"
      "decision_type=2\n"
      "left_child=-1\n"
      "right_child=-2\n"
      "leaf_value=0.1 0.2\n"
      "leaf_weight=5 5\n"
      "leaf_count=5 5\n"
      "internal_value=0.0\n"
      "internal_weight=10\n"
      "internal_count=10\n"
      "shrinkage=1\n"
      "\n"
      "Tree=2\n"
      "num_leaves=2\n"
      "num_cat=0\n"
      "split_feature=0\n"
      "split_gain=1.0\n"
      "threshold=3.5\n"
      "decision_type=2\n"
      "left_child=-1\n"
      "right_child=-2\n"
      "leaf_value=0.1 0.2\n"
      "leaf_weight=5 5\n"
      "leaf_count=5 5\n"
      "internal_value=0.0\n"
      "internal_weight=10\n"
      "internal_count=10\n"
      "shrinkage=1\n"
      "\n"
      "Tree=3\n"
      "num_leaves=2\n"
      "num_cat=0\n"
      "split_feature=0\n"
      "split_gain=1.0\n"
      "threshold=4.5\n"
      "decision_type=2\n"
      "left_child=-1\n"
      "right_child=-2\n"
      "leaf_value=0.1 0.2\n"
      "leaf_weight=5 5\n"
      "leaf_count=5 5\n"
      "internal_value=0.0\n"
      "internal_weight=10\n"
      "internal_count=10\n"
      "shrinkage=1\n"
      "\n"
      "end of trees\n";

  BoosterHandle booster = LoadModelFromText(model);
  EXPECT_EQ(GetThresholds(booster, 0, 1, 0), (std::vector<double>{1.5, 2.5}));
  EXPECT_EQ(GetThresholds(booster, 1, 1, 0), (std::vector<double>{3.5, 4.5}));
  EXPECT_EQ(GetThresholds(booster, 0, -1, 0), (std::vector<double>{1.5, 2.5, 3.5, 4.5}));
  EXPECT_EQ(0, FLC_BoosterFree(booster));
}

TEST(SplitThresholdsCApi, NullPointerGuardsAndFreeNull) {
  int64_t out_len = 7;
  double* out_buf = reinterpret_cast<double*>(0x1);
  EXPECT_EQ(-1, FLC_BoosterGetSplitThresholdsOwned(nullptr, 0, -1, 0, &out_len, &out_buf));
  EXPECT_EQ(out_len, 0);
  EXPECT_EQ(out_buf, nullptr);

  const std::string model =
      "tree\n"
      "version=v4\n"
      "num_class=1\n"
      "num_tree_per_iteration=1\n"
      "label_index=0\n"
      "max_feature_idx=0\n"
      "objective=regression\n"
      "feature_names=f0\n"
      "feature_infos=[0:1]\n"
      "\n"
      "Tree=0\n"
      "num_leaves=1\n"
      "num_cat=0\n"
      "leaf_value=0.0\n"
      "leaf_count=1\n"
      "shrinkage=1\n"
      "\n"
      "end of trees\n";
  BoosterHandle booster = LoadModelFromText(model);

  out_buf = reinterpret_cast<double*>(0x1);
  EXPECT_EQ(-1, FLC_BoosterGetSplitThresholdsOwned(booster, 0, -1, 0, nullptr, &out_buf));
  EXPECT_EQ(out_buf, nullptr);

  out_len = 7;
  EXPECT_EQ(-1, FLC_BoosterGetSplitThresholdsOwned(booster, 0, -1, 0, &out_len, nullptr));
  EXPECT_EQ(out_len, 0);

  FLC_FreeOwnedDoubleBuffer(nullptr);
  EXPECT_EQ(0, FLC_BoosterFree(booster));
}

TEST(SplitThresholdsCApi, InfiniteThresholdAvoidInfParity) {
  const std::string model =
      "tree\n"
      "version=v4\n"
      "num_class=1\n"
      "num_tree_per_iteration=1\n"
      "label_index=0\n"
      "max_feature_idx=0\n"
      "objective=regression\n"
      "feature_names=f0\n"
      "feature_infos=[0:10]\n"
      "\n"
      "Tree=0\n"
      "num_leaves=3\n"
      "num_cat=0\n"
      "split_feature=0 0\n"
      "split_gain=1.0 1.0\n"
      "threshold=inf -inf\n"
      "decision_type=2 2\n"
      "left_child=-1 -2\n"
      "right_child=1 -3\n"
      "leaf_value=0.1 0.2 0.3\n"
      "leaf_weight=4 3 3\n"
      "leaf_count=4 3 3\n"
      "internal_value=0.0 0.25\n"
      "internal_weight=10 6\n"
      "internal_count=10 6\n"
      "shrinkage=1\n"
      "\n"
      "end of trees\n";
  BoosterHandle booster = LoadModelFromText(model);
  EXPECT_EQ(GetThresholds(booster, 0, -1, 0), (std::vector<double>{1e300, -1e300}));
  EXPECT_EQ(0, FLC_BoosterFree(booster));
}

TEST(FeatureImportancePerOutputCApi, DividesVectorLeafGainsBetweenTheOutputs) {
  const std::string model =
      "tree\n"
      "version=v4\n"
      "num_class=2\n"
      "num_tree_per_iteration=1\n"
      "label_index=0\n"
      "max_feature_idx=2\n"
      "objective=multi_regression num_class:2\n"
      "feature_names=f0 f1 f2\n"
      "feature_infos=[0:10] [0:10] [0:10]\n"
      "\n"
      "Tree=0\n"
      "num_leaves=3\n"
      "num_cat=0\n"
      "split_feature=0 1\n"
      "split_gain=12.5 10\n"
      "threshold=5.5 2.0\n"
      "decision_type=2 2\n"
      "left_child=-1 -2\n"
      "right_child=1 -3\n"
      "leaf_value_dim=2\n"
      "leaf_value=0 0 1 3 2 1\n"
      "leaf_weight=2 1 1\n"
      "leaf_count=2 1 1\n"
      "internal_value=0 1.5\n"
      "internal_weight=4 2\n"
      "internal_count=4 2\n"
      "is_linear=0\n"
      "shrinkage=1\n"
      "\n"
      "end of trees\n";
  BoosterHandle booster = LoadModelFromText(model);

  int64_t out_len = 0;
  int num_outputs = 0;
  // the size alone
  ASSERT_EQ(0, FLC_BoosterFeatureImportancePerOutput(booster, -1, C_API_FEATURE_IMPORTANCE_GAIN, 0, &out_len,
                                                     &num_outputs, nullptr));
  EXPECT_EQ(out_len, 6);
  EXPECT_EQ(num_outputs, 2);
  std::vector<double> result(6, -1.0);
  ASSERT_EQ(0, LGBM_BoosterFeatureImportancePerOutput(booster, -1, C_API_FEATURE_IMPORTANCE_GAIN, 5, &out_len,
                                                      &num_outputs, result.data()));
  EXPECT_EQ(result, std::vector<double>(6, -1.0));  // the buffer is too small

  ASSERT_EQ(0, LGBM_BoosterFeatureImportancePerOutput(booster, -1, C_API_FEATURE_IMPORTANCE_GAIN, out_len, &out_len,
                                                      &num_outputs, result.data()));
  // f1: leaves (1, 3) and (2, 1) differ by (-1, 2), so the gain of 10 divides 1:4.
  // f0: leaf (0, 0) and the mean (1.5, 2) of the other two differ by (1.5, 2): 12.5 divides 2.25:4.
  const std::vector<double> expected = {4.5, 2.0, 0.0, 8.0, 8.0, 0.0};
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(result[i], expected[i], 1e-12) << i;
  }

  EXPECT_EQ(-1, FLC_BoosterFeatureImportancePerOutput(booster, -1, C_API_FEATURE_IMPORTANCE_SPLIT, 6, &out_len,
                                                      &num_outputs, result.data()));
  EXPECT_EQ(-1, FLC_BoosterFeatureImportancePerOutput(booster, -1, C_API_FEATURE_IMPORTANCE_SPLIT, 0, &out_len,
                                                      &num_outputs, nullptr));
  EXPECT_EQ(-1, FLC_BoosterFeatureImportancePerOutput(booster, -1, 7, 6, &out_len, &num_outputs, result.data()));
  EXPECT_EQ(-1, FLC_BoosterFeatureImportancePerOutput(nullptr, -1, C_API_FEATURE_IMPORTANCE_GAIN, 6, &out_len,
                                                      &num_outputs, result.data()));
  EXPECT_EQ(0, FLC_BoosterFree(booster));
}
