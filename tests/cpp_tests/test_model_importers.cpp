/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct BoosterGuard {
  BoosterHandle handle = nullptr;
  ~BoosterGuard() {
    if (handle != nullptr) {
      FLC_BoosterFree(handle);
    }
  }
};

std::vector<double> PredictRows(BoosterHandle handle,
                                const std::vector<float>& data,
                                int32_t nrow,
                                int32_t ncol,
                                int predict_type = C_API_PREDICT_NORMAL) {
  int64_t expected_len = 0;
  EXPECT_EQ(FLC_BoosterCalcNumPredict(handle, nrow, predict_type, 0, -1, &expected_len), 0);
  std::vector<double> out(static_cast<size_t>(expected_len), 0.0);
  int64_t out_len = 0;
  EXPECT_EQ(FLC_BoosterPredictForMat(
      handle, data.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1,
      predict_type, 0, -1, "", &out_len, out.data()), 0)
      << FLC_GetLastError();
  EXPECT_EQ(out_len, expected_len);
  return out;
}

TEST(ModelImporters, XGBoostRegressionBoundaryAndNaN) {
  // Single tree: root splits f0 < 0.5 (default_left=1),
  // left child is leaf 1.25, right child splits f1 < -0.25 (default_left=0) -> leaves -2.0, 3.5.
  // base_score = 0.5 -> constant first tree +0.5.
  const std::string json = R"({
    "version": [3, 2, 0],
    "learner": {
      "feature_names": ["feat a", "feat_b"],
      "learner_model_param": {
        "base_score": "[5E-1]",
        "num_class": "0",
        "num_feature": "2",
        "num_target": "1"
      },
      "objective": {"name": "reg:squarederror"},
      "gradient_booster": {
        "name": "gbtree",
        "model": {
          "gbtree_model_param": {"num_parallel_tree": "1"},
          "tree_info": [0],
          "trees": [{
            "base_weights": [0.0, 1.25, 0.0, -2.0, 3.5],
            "default_left": [1, 0, 0, 0, 0],
            "left_children": [1, -1, 3, -1, -1],
            "right_children": [2, -1, 4, -1, -1],
            "loss_changes": [10.0, 0.0, 5.0, 0.0, 0.0],
            "parents": [2147483647, 0, 0, 2, 2],
            "split_conditions": [0.5, 1.25, -0.25, -2.0, 3.5],
            "split_indices": [0, 0, 1, 0, 0],
            "split_type": [0, 0, 0, 0, 0],
            "sum_hessian": [100.0, 40.0, 60.0, 25.0, 35.0]
          }]
        }
      }
    }
  })";

  BoosterGuard bst;
  int n_iters = 0;
  ASSERT_EQ(FLC_BoosterCreateFromXGBoostJson(
      json.data(), static_cast<int64_t>(json.size()), nullptr, -1, &n_iters, &bst.handle), 0)
      << FLC_GetLastError();
  EXPECT_EQ(n_iters, 2);  // constant base_score tree + 1 real tree

  const float nan_f = std::numeric_limits<float>::quiet_NaN();
  const float just_below_half = std::nextafterf(0.5f, -std::numeric_limits<float>::infinity());
  // Rows:
  // 0: f0 = nextafter(0.5, -inf) -> left -> 0.5 + 1.25 = 1.75
  // 1: f0 = 0.5 (exact boundary: x < 0.5 is false -> right), f1 = -0.25 (false -> right) -> 0.5 + 3.5 = 4.0
  // 2: f0 = 1.0 (right), f1 = -0.5 (left) -> 0.5 - 2.0 = -1.5
  // 3: f0 = NaN (default_left=1 -> left) -> 0.5 + 1.25 = 1.75
  // 4: f0 = 1.0 (right), f1 = NaN (default_left=0 -> right) -> 0.5 + 3.5 = 4.0
  const std::vector<float> x = {
      just_below_half, 0.0f,
      0.5f, -0.25f,
      1.0f, -0.5f,
      nan_f, 0.0f,
      1.0f, nan_f,
  };
  const auto preds = PredictRows(bst.handle, x, 5, 2);
  ASSERT_EQ(preds.size(), 5u);
  EXPECT_DOUBLE_EQ(preds[0], 1.75);
  EXPECT_DOUBLE_EQ(preds[1], 4.0);
  EXPECT_DOUBLE_EQ(preds[2], -1.5);
  EXPECT_DOUBLE_EQ(preds[3], 1.75);
  EXPECT_DOUBLE_EQ(preds[4], 4.0);

  // Verify TreeSHAP (pred_contrib) runs cleanly (leaf_depth_/max_depth_ lazy recompute).
  const auto contribs = PredictRows(bst.handle, x, 5, 2, C_API_PREDICT_CONTRIB);
  ASSERT_EQ(contribs.size(), 15u);
  for (int r = 0; r < 5; ++r) {
    const double sum = contribs[r * 3] + contribs[r * 3 + 1] + contribs[r * 3 + 2];
    EXPECT_NEAR(sum, preds[r], 1e-10);
  }

  // Verify FALB binary round-trip preserves predictions bit-for-bit.
  int64_t bin_len = 0;
  char* bin_buf = nullptr;
  ASSERT_EQ(FLC_BoosterSaveModelToBinaryOwned(bst.handle, 0, -1, 0, 1, 1, 0, 1, &bin_len, &bin_buf), 0);
  BoosterGuard bst2;
  int n_iters2 = 0;
  ASSERT_EQ(FLC_BoosterCreateFromBinary(bin_buf, bin_len, &n_iters2, &bst2.handle), 0);
  FLC_FreeOwnedBuffer(bin_buf);
  EXPECT_EQ(n_iters2, n_iters);
  const auto preds2 = PredictRows(bst2.handle, x, 5, 2);
  EXPECT_EQ(preds, preds2);

  // Verify feature_names space replacement ("feat a" -> "feat_a").
  int out_num_feat = 0;
  size_t out_buf_len = 0;
  char name0[32], name1[32];
  char* name_ptrs[2] = {name0, name1};
  ASSERT_EQ(FLC_BoosterGetFeatureNames(bst.handle, 2, &out_num_feat, 32, &out_buf_len, name_ptrs), 0);
  EXPECT_EQ(out_num_feat, 2);
  EXPECT_STREQ(name0, "feat_a");
  EXPECT_STREQ(name1, "feat_b");
}

TEST(ModelImporters, XGBoostLogisticBaseScoreVersionClamp) {
  auto make_json = [](const std::string& version, const std::string& base_score) {
    return std::string(R"({"version":)") + version + R"(,"learner":{
      "learner_model_param":{"base_score":")" + base_score + R"(","num_class":"0","num_feature":"2"},
      "objective":{"name":"binary:logistic"},
      "gradient_booster":{"name":"gbtree","model":{
        "tree_info":[0],
        "trees":[{
          "default_left":[0],"left_children":[-1],"right_children":[-1],
          "split_conditions":[0.0],"split_indices":[0],"split_type":[0]
        }]
      }}
    }})";
  };

  const std::vector<float> x = {0.0f, 0.0f};
  {
    const std::string j = make_json("[2, 1, 4]", "[1E-8]");
    BoosterGuard bst;
    int n_iters = 0;
    ASSERT_EQ(FLC_BoosterCreateFromXGBoostJson(
        j.data(), static_cast<int64_t>(j.size()), nullptr, -1, &n_iters, &bst.handle), 0);
    const auto raw = PredictRows(bst.handle, x, 1, 2, C_API_PREDICT_RAW_SCORE);
    EXPECT_NEAR(raw[0], -18.420681, 1e-4);
  }
  {
    const std::string j = make_json("[3, 2, 0]", "[1E-8]");
    BoosterGuard bst;
    int n_iters = 0;
    ASSERT_EQ(FLC_BoosterCreateFromXGBoostJson(
        j.data(), static_cast<int64_t>(j.size()), nullptr, -1, &n_iters, &bst.handle), 0);
    const auto raw = PredictRows(bst.handle, x, 1, 2, C_API_PREDICT_RAW_SCORE);
    EXPECT_NEAR(raw[0], -13.81551, 1e-4);
  }
  {
    const std::string j = make_json("[3, 4, 1]", "[9.99999E-1]");
    BoosterGuard bst;
    int n_iters = 0;
    ASSERT_EQ(FLC_BoosterCreateFromXGBoostJson(
        j.data(), static_cast<int64_t>(j.size()), nullptr, -1, &n_iters, &bst.handle), 0);
    const auto raw = PredictRows(bst.handle, x, 1, 2, C_API_PREDICT_RAW_SCORE);
    EXPECT_NEAR(raw[0], 13.74516, 1e-3);
  }
}

TEST(ModelImporters, XGBoostMulticlassParallelAndDart) {
  // 2 classes, num_parallel_tree = 2, legacy dart layout with weight_drop.
  const std::string json = R"({
    "version": [3, 2, 0],
    "learner": {
      "learner_model_param": {
        "base_score": "[0.1, -0.2]",
        "num_class": "2",
        "num_feature": "1"
      },
      "objective": {"name": "multi:softprob"},
      "gradient_booster": {
        "name": "dart",
        "weight_drop": [0.5, 0.25, 0.5, 0.25],
        "gbtree": {
          "name": "gbtree",
          "model": {
            "gbtree_model_param": {"num_parallel_tree": "2"},
            "iteration_indptr": [0, 4],
            "tree_info": [0, 0, 1, 1],
            "trees": [
              {"default_left":[0],"left_children":[-1],"right_children":[-1],"split_conditions":[2.0],"split_indices":[0]},
              {"default_left":[0],"left_children":[-1],"right_children":[-1],"split_conditions":[4.0],"split_indices":[0]},
              {"default_left":[0],"left_children":[-1],"right_children":[-1],"split_conditions":[6.0],"split_indices":[0]},
              {"default_left":[0],"left_children":[-1],"right_children":[-1],"split_conditions":[8.0],"split_indices":[0]}
            ]
          }
        }
      }
    }
  })";

  BoosterGuard bst;
  int n_iters = 0;
  ASSERT_EQ(FLC_BoosterCreateFromXGBoostJson(
      json.data(), static_cast<int64_t>(json.size()), nullptr, -1, &n_iters, &bst.handle), 0)
      << FLC_GetLastError();
  // 1 base_score iteration + 2 parallel iterations = 3 iterations (6 trees total, 2 per iter).
  EXPECT_EQ(n_iters, 3);
  const std::vector<float> x = {0.0f};
  const auto raw = PredictRows(bst.handle, x, 1, 1, C_API_PREDICT_RAW_SCORE);
  ASSERT_EQ(raw.size(), 2u);
  // class 0: 0.1 + 2.0*0.5 + 4.0*0.25 = 2.1
  // class 1: -0.2 + 6.0*0.5 + 8.0*0.25 = 4.8
  EXPECT_NEAR(raw[0], 2.1, 1e-6);
  EXPECT_NEAR(raw[1], 4.8, 1e-6);
}

TEST(ModelImporters, XGBoostRefusals) {
  int n_iters = 0;
  BoosterHandle handle = nullptr;

  // gblinear
  const std::string gblinear = R"({"learner":{"learner_model_param":{"num_feature":"1"},"objective":{"name":"reg:squarederror"},"gradient_booster":{"name":"gblinear","model":{}}}})";
  EXPECT_NE(FLC_BoosterCreateFromXGBoostJson(gblinear.data(), static_cast<int64_t>(gblinear.size()), nullptr, -1, &n_iters, &handle), 0);
  EXPECT_NE(std::string(FLC_GetLastError()).find("gbtree"), std::string::npos);

  // native categorical split
  const std::string cat_split = R"({"learner":{"learner_model_param":{"num_feature":"1"},"objective":{"name":"reg:squarederror"},"gradient_booster":{"name":"gbtree","model":{"tree_info":[0],"trees":[{"default_left":[0,0,0],"left_children":[1,-1,-1],"right_children":[2,-1,-1],"split_conditions":[0.0,1.0,2.0],"split_indices":[0,0,0],"split_type":[1,0,0]}]}}}})";
  EXPECT_NE(FLC_BoosterCreateFromXGBoostJson(cat_split.data(), static_cast<int64_t>(cat_split.size()), nullptr, -1, &n_iters, &handle), 0);
  EXPECT_NE(std::string(FLC_GetLastError()).find("categorical"), std::string::npos);

  // unsupported objective
  const std::string bad_obj = R"({"learner":{"learner_model_param":{"num_feature":"1"},"objective":{"name":"rank:pairwise"},"gradient_booster":{"name":"gbtree","model":{"tree_info":[],"trees":[]}}}})";
  EXPECT_NE(FLC_BoosterCreateFromXGBoostJson(bad_obj.data(), static_cast<int64_t>(bad_obj.size()), nullptr, -1, &n_iters, &handle), 0);
  EXPECT_NE(std::string(FLC_GetLastError()).find("not supported"), std::string::npos);

  // weight_drop mismatch
  const std::string bad_wd = R"({"learner":{"learner_model_param":{"num_feature":"1"},"objective":{"name":"reg:squarederror"},"gradient_booster":{"name":"gbtree","model":{"weight_drop":[1.0,1.0],"tree_info":[0],"trees":[{"default_left":[0],"left_children":[-1],"right_children":[-1],"split_conditions":[0.0],"split_indices":[0]}]}}}})";
  EXPECT_NE(FLC_BoosterCreateFromXGBoostJson(bad_wd.data(), static_cast<int64_t>(bad_wd.size()), nullptr, -1, &n_iters, &handle), 0);
  EXPECT_NE(std::string(FLC_GetLastError()).find("weight_drop"), std::string::npos);

  // cycle protection
  const std::string cycle = R"({"learner":{"learner_model_param":{"num_feature":"1"},"objective":{"name":"reg:squarederror"},"gradient_booster":{"name":"gbtree","model":{"tree_info":[0],"trees":[{"default_left":[0,0],"left_children":[1,0],"right_children":[1,0],"split_conditions":[0.0,0.0],"split_indices":[0,0]}]}}}})";
  EXPECT_NE(FLC_BoosterCreateFromXGBoostJson(cycle.data(), static_cast<int64_t>(cycle.size()), nullptr, -1, &n_iters, &handle), 0);
}

TEST(ModelImporters, CatBoostObliviousScaleBiasAndNaN) {
  // Depth-2 oblivious tree:
  // bit 0: f0 > 0.5 (nan_value_treatment = AsFalse -> NaN goes bit 0 / left)
  // bit 1: f1 > -1.0 (nan_value_treatment = AsTrue -> NaN goes bit 1 / right)
  // leaves [0, 1, 2, 3] = [1.0, 2.0, 4.0, 8.0], scale = 0.5, bias = 10.0
  // Plus a depth-0 constant tree with leaf_values = [6.0] -> +3.0.
  const std::string json = R"({
    "features_info": {
      "float_features": [
        {"feature_index": 0, "flat_feature_index": 0, "feature_id": "x0", "nan_value_treatment": "AsFalse"},
        {"feature_index": 1, "flat_feature_index": 1, "feature_id": "x1", "nan_value_treatment": "AsTrue"}
      ],
      "categorical_features": []
    },
    "model_info": {
      "params": "{\"loss_function\":{\"type\":\"RMSE\"}}"
    },
    "scale_and_bias": [0.5, [10.0]],
    "oblivious_trees": [
      {
        "splits": [
          {"split_type": "FloatFeature", "float_feature_index": 0, "border": 0.5},
          {"split_type": "FloatFeature", "float_feature_index": 1, "border": -1.0}
        ],
        "leaf_values": [1.0, 2.0, 4.0, 8.0],
        "leaf_weights": [10, 20, 30, 40]
      },
      {
        "splits": [],
        "leaf_values": [6.0],
        "leaf_weights": [100]
      }
    ]
  })";

  BoosterGuard bst;
  int n_iters = 0;
  ASSERT_EQ(FLC_BoosterCreateFromCatBoostJson(
      json.data(), static_cast<int64_t>(json.size()), nullptr, -1, &n_iters, &bst.handle), 0)
      << FLC_GetLastError();
  EXPECT_EQ(n_iters, 3);  // bias tree + depth-2 tree + depth-0 tree

  const float nan_f = std::numeric_limits<float>::quiet_NaN();
  // Base constant = 10.0 + 3.0 = 13.0
  // Row 0: f0=0.5 (<=0.5 -> bit0=0), f1=-1.0 (<=-1.0 -> bit1=0) -> leaf 0 (1.0*0.5) -> 13.5
  // Row 1: f0=1.0 (bit0=1), f1=-1.0 (bit1=0) -> leaf 1 (2.0*0.5) -> 14.0
  // Row 2: f0=0.0 (bit0=0), f1=0.0 (bit1=1) -> leaf 2 (4.0*0.5) -> 15.0
  // Row 3: f0=1.0 (bit0=1), f1=0.0 (bit1=1) -> leaf 3 (8.0*0.5) -> 17.0
  // Row 4: f0=NaN (AsFalse -> bit0=0), f1=NaN (AsTrue -> bit1=1) -> leaf 2 (4.0*0.5) -> 15.0
  const std::vector<float> x = {
      0.5f, -1.0f,
      1.0f, -1.0f,
      0.0f, 0.0f,
      1.0f, 0.0f,
      nan_f, nan_f,
  };
  const auto preds = PredictRows(bst.handle, x, 5, 2);
  ASSERT_EQ(preds.size(), 5u);
  EXPECT_DOUBLE_EQ(preds[0], 13.5);
  EXPECT_DOUBLE_EQ(preds[1], 14.0);
  EXPECT_DOUBLE_EQ(preds[2], 15.0);
  EXPECT_DOUBLE_EQ(preds[3], 17.0);
  EXPECT_DOUBLE_EQ(preds[4], 15.0);

  // Verify file-loading C API matches buffer-loading C API.
  const std::string tmp_path = ::testing::TempDir() + "test_model_importers_cb.json";
  {
    std::ofstream ofs(tmp_path, std::ios::binary);
    ofs.write(json.data(), static_cast<std::streamsize>(json.size()));
    ASSERT_TRUE(ofs.good());
  }
  BoosterGuard bst_file;
  int n_iters_file = 0;
  ASSERT_EQ(FLC_BoosterCreateFromCatBoostFile(
      tmp_path.c_str(), nullptr, -1, &n_iters_file, &bst_file.handle), 0)
      << FLC_GetLastError();
  std::remove(tmp_path.c_str());
  EXPECT_EQ(n_iters_file, n_iters);
  EXPECT_EQ(PredictRows(bst_file.handle, x, 5, 2), preds);
}

TEST(ModelImporters, CatBoostRefusalsAndParallelTrees) {
  int n_iters = 0;
  BoosterHandle handle = nullptr;

  // Missing oblivious_trees
  const std::string non_oblivious = R"({"features_info":{"float_features":[{"flat_feature_index":0}]},"model_info":{"params":{"loss_function":"RMSE"}}})";
  EXPECT_NE(FLC_BoosterCreateFromCatBoostJson(non_oblivious.data(), static_cast<int64_t>(non_oblivious.size()), nullptr, -1, &n_iters, &handle), 0);
  EXPECT_NE(std::string(FLC_GetLastError()).find("oblivious"), std::string::npos);

  // Categorical features present
  const std::string cat_feat = R"({"features_info":{"float_features":[{"flat_feature_index":0}],"categorical_features":[{"flat_feature_index":1}]},"model_info":{"params":{"loss_function":"RMSE"}},"oblivious_trees":[]})";
  EXPECT_NE(FLC_BoosterCreateFromCatBoostJson(cat_feat.data(), static_cast<int64_t>(cat_feat.size()), nullptr, -1, &n_iters, &handle), 0);
  EXPECT_NE(std::string(FLC_GetLastError()).find("categorical_features"), std::string::npos);

  // Multiclass bias
  const std::string mc_bias = R"({"features_info":{"float_features":[{"flat_feature_index":0}]},"model_info":{"params":{"loss_function":"RMSE"}},"scale_and_bias":[1.0,[0.0,0.0,0.0]],"oblivious_trees":[]})";
  EXPECT_NE(FLC_BoosterCreateFromCatBoostJson(mc_bias.data(), static_cast<int64_t>(mc_bias.size()), nullptr, -1, &n_iters, &handle), 0);
  EXPECT_NE(std::string(FLC_GetLastError()).find("multiclass"), std::string::npos);

  // Parallel path (>16 trees) with 32 depth-2 oblivious trees.
  std::ostringstream oss;
  oss << R"({"features_info":{"float_features":[{"flat_feature_index":0},{"flat_feature_index":1}]},)";
  oss << R"("model_info":{"params":{"loss_function":"RMSE"}},"scale_and_bias":[1.0,[0.0]],"oblivious_trees":[)";
  for (int i = 0; i < 32; ++i) {
    if (i > 0) oss << ",";
    oss << R"({"splits":[{"split_type":"FloatFeature","float_feature_index":0,"border":0.0},)"
        << R"({"split_type":"FloatFeature","float_feature_index":1,"border":0.0}],)"
        << R"("leaf_values":[1.0,2.0,3.0,4.0],"leaf_weights":[1,1,1,1]})";
  }
  oss << "]}";
  const std::string many = oss.str();

  const char* override_names[2] = {"f0", "f1"};
  BoosterGuard bst;
  ASSERT_EQ(FLC_BoosterCreateFromCatBoostJson(
      many.data(), static_cast<int64_t>(many.size()), override_names, 2, &n_iters, &bst.handle), 0)
      << FLC_GetLastError();
  EXPECT_EQ(n_iters, 32);
  const std::vector<float> x = {1.0f, 1.0f, -1.0f, -1.0f};
  const auto preds = PredictRows(bst.handle, x, 2, 2);
  EXPECT_DOUBLE_EQ(preds[0], 32.0 * 4.0);
  EXPECT_DOUBLE_EQ(preds[1], 32.0 * 1.0);
}

TEST(ModelImporters, NullOptionalFieldsHandledWithoutSkippingNextToken) {
  // XGBoost: "version": null and "weight_drop": null followed by other fields.
  const std::string xgb_nulls = R"({
    "version": null,
    "learner": {
      "learner_model_param": {
        "base_score": "0.25",
        "num_class": "0",
        "num_feature": "1"
      },
      "objective": {"name": "reg:squarederror"},
      "gradient_booster": {
        "name": "gbtree",
        "model": {
          "weight_drop": null,
          "tree_info": [0],
          "trees": [{
            "default_left": [0],
            "left_children": [-1],
            "right_children": [-1],
            "split_conditions": [1.5],
            "split_indices": [0]
          }]
        }
      }
    }
  })";
  BoosterGuard bst;
  int n_iters = 0;
  ASSERT_EQ(FLC_BoosterCreateFromXGBoostJson(
      xgb_nulls.data(), static_cast<int64_t>(xgb_nulls.size()), nullptr, -1, &n_iters, &bst.handle), 0)
      << FLC_GetLastError();
  const std::vector<float> x = {0.0f};
  const auto preds = PredictRows(bst.handle, x, 1, 1);
  ASSERT_EQ(preds.size(), 1u);
  EXPECT_DOUBLE_EQ(preds[0], 1.75);

  // CatBoost: "loss_function": {"type": null, "extra": 1} must parse cleanly
  // (no malformed-JSON error) and fail with the unsupported-loss error instead.
  const std::string cb_null_loss = R"({
    "features_info": {"float_features": [{"flat_feature_index": 0}]},
    "model_info": {"params": {"loss_function": {"type": null, "extra": 1}}},
    "oblivious_trees": []
  })";
  BoosterHandle cb_handle = nullptr;
  EXPECT_NE(FLC_BoosterCreateFromCatBoostJson(
      cb_null_loss.data(), static_cast<int64_t>(cb_null_loss.size()), nullptr, -1, &n_iters, &cb_handle), 0);
  const std::string cb_err = FLC_GetLastError();
  EXPECT_EQ(cb_err.find("malformed JSON"), std::string::npos) << cb_err;
  EXPECT_NE(cb_err.find("loss_function '' is not supported"), std::string::npos) << cb_err;
}

TEST(ModelImporters, SafeNumericConversionsAndRejections) {
  // Huge sum_hessian (1e12) must clamp to INT_MAX without UB; huge double
  // threshold (1e100) narrows safely to +inf without float-cast-overflow UB.
  const std::string huge_counts = R"({
    "version": [3, 2, 0],
    "learner": {
      "learner_model_param": {"base_score": "0.0", "num_class": "0", "num_feature": "1"},
      "objective": {"name": "reg:squarederror"},
      "gradient_booster": {
        "name": "gbtree",
        "model": {
          "tree_info": [0],
          "trees": [{
            "default_left": [1, 0, 0],
            "left_children": [1, -1, -1],
            "right_children": [2, -1, -1],
            "split_conditions": [1e100, 2.0, 5.0],
            "split_indices": [0, 0, 0],
            "sum_hessian": [1e12, 1e12, 50.0]
          }]
        }
      }
    }
  })";
  BoosterGuard bst;
  int n_iters = 0;
  ASSERT_EQ(FLC_BoosterCreateFromXGBoostJson(
      huge_counts.data(), static_cast<int64_t>(huge_counts.size()), nullptr, -1, &n_iters, &bst.handle), 0)
      << FLC_GetLastError();

  int64_t str_len = 0;
  ASSERT_EQ(FLC_BoosterSaveModelToString(bst.handle, 0, -1, 0, 0, &str_len, nullptr), 0);
  std::string model_str(static_cast<size_t>(str_len), '\0');
  ASSERT_EQ(FLC_BoosterSaveModelToString(
      bst.handle, 0, -1, 0, str_len, &str_len, model_str.data()), 0);
  EXPECT_NE(model_str.find("internal_count=2147483647"), std::string::npos) << model_str;
  EXPECT_NE(model_str.find("leaf_count=2147483647 50"), std::string::npos) << model_str;

  // Out-of-range / non-finite integer indices must be rejected cleanly.
  BoosterHandle bad_handle = nullptr;
  const std::vector<std::string> bad_indices = {"1e12", "-1e12", "NaN", "Infinity", "2147483648.0"};
  for (const auto& idx_tok : bad_indices) {
    const std::string bad_json =
        R"({"learner":{"learner_model_param":{"num_feature":"1"},"objective":{"name":"reg:squarederror"},)"
        R"("gradient_booster":{"name":"gbtree","model":{"tree_info":[0],"trees":[{)"
        R"("default_left":[0],"left_children":[-1],"right_children":[-1],)"
        R"("split_conditions":[0.0],"split_indices":[)" + idx_tok + R"(]}]}}}})";
    EXPECT_NE(FLC_BoosterCreateFromXGBoostJson(
        bad_json.data(), static_cast<int64_t>(bad_json.size()), nullptr, -1, &n_iters, &bad_handle), 0)
        << "expected rejection for split_indices=" << idx_tok;
  }

  // Non-finite sum_hessian must be rejected cleanly.
  const std::string nan_hess =
      R"({"learner":{"learner_model_param":{"num_feature":"1"},"objective":{"name":"reg:squarederror"},)"
      R"("gradient_booster":{"name":"gbtree","model":{"tree_info":[0],"trees":[{)"
      R"("default_left":[0],"left_children":[-1],"right_children":[-1],)"
      R"("split_conditions":[0.0],"split_indices":[0],"sum_hessian":[NaN]}]}}}})";
  EXPECT_NE(FLC_BoosterCreateFromXGBoostJson(
      nan_hess.data(), static_cast<int64_t>(nan_hess.size()), nullptr, -1, &n_iters, &bad_handle), 0);
}

TEST(ModelImporters, Float32MaxRoundingBoundary) {
  // 3.4028235E38 is the shortest decimal for FLT_MAX; its parsed double is
  // slightly above FLT_MAX (3.4028234663852886e+38) but below the IEEE-754
  // round-to-nearest-even overflow threshold (0x1.ffffffp+127 ~= 3.4028235677973366e+38),
  // so it must round to FLT_MAX (matching NumPy), while 3.4028236E38 overflows to +inf.
  const float flt_max = std::numeric_limits<float>::max();
  const float below_flt_max = std::nextafterf(flt_max, -std::numeric_limits<float>::infinity());

  // 1) Threshold 3.4028235E38 rounds to FLT_MAX: x < FLT_MAX sends below_flt_max left (1.0)
  //    and flt_max itself right (2.0).
  const std::string thr_flt_max = R"({
    "version": [3, 2, 0],
    "learner": {
      "learner_model_param": {"base_score": "0.0", "num_class": "0", "num_feature": "1"},
      "objective": {"name": "reg:squarederror"},
      "gradient_booster": {
        "name": "gbtree",
        "model": {
          "tree_info": [0],
          "trees": [{
            "default_left": [0, 0, 0],
            "left_children": [1, -1, -1],
            "right_children": [2, -1, -1],
            "split_conditions": [3.4028235E38, 1.0, 2.0],
            "split_indices": [0, 0, 0]
          }]
        }
      }
    }
  })";
  {
    BoosterGuard bst;
    int n_iters = 0;
    ASSERT_EQ(FLC_BoosterCreateFromXGBoostJson(
        thr_flt_max.data(), static_cast<int64_t>(thr_flt_max.size()),
        nullptr, -1, &n_iters, &bst.handle), 0)
        << FLC_GetLastError();
    const std::vector<float> x = {below_flt_max, flt_max};
    const auto preds = PredictRows(bst.handle, x, 2, 1);
    ASSERT_EQ(preds.size(), 2u);
    EXPECT_DOUBLE_EQ(preds[0], 1.0);
    EXPECT_DOUBLE_EQ(preds[1], 2.0);
  }

  // 2) Leaf values at +/-3.4028235E38 stay finite (+/-FLT_MAX), while +/-3.4028236E38 overflow to +/-inf.
  auto make_stump = [](const std::string& leaf_tok) {
    return std::string(
        R"({"version":[3,2,0],"learner":{"learner_model_param":{"base_score":"0.0","num_class":"0","num_feature":"1"},)"
        R"("objective":{"name":"reg:squarederror"},"gradient_booster":{"name":"gbtree","model":{"tree_info":[0],)"
        R"("trees":[{"default_left":[0],"left_children":[-1],"right_children":[-1],)"
        R"("split_conditions":[)") + leaf_tok + R"(],"split_indices":[0]}]}}}})";
  };
  const std::vector<float> x0 = {0.0f};
  {
    const std::string j = make_stump("3.4028235E38");
    BoosterGuard bst;
    int n_iters = 0;
    ASSERT_EQ(FLC_BoosterCreateFromXGBoostJson(
        j.data(), static_cast<int64_t>(j.size()), nullptr, -1, &n_iters, &bst.handle), 0);
    const auto preds = PredictRows(bst.handle, x0, 1, 1);
    EXPECT_TRUE(std::isfinite(preds[0]));
    EXPECT_DOUBLE_EQ(preds[0], static_cast<double>(flt_max));
  }
  {
    const std::string j = make_stump("-3.4028235E38");
    BoosterGuard bst;
    int n_iters = 0;
    ASSERT_EQ(FLC_BoosterCreateFromXGBoostJson(
        j.data(), static_cast<int64_t>(j.size()), nullptr, -1, &n_iters, &bst.handle), 0);
    const auto preds = PredictRows(bst.handle, x0, 1, 1);
    EXPECT_TRUE(std::isfinite(preds[0]));
    EXPECT_DOUBLE_EQ(preds[0], -static_cast<double>(flt_max));
  }
  {
    const std::string j = make_stump("3.4028236E38");
    BoosterGuard bst;
    int n_iters = 0;
    ASSERT_EQ(FLC_BoosterCreateFromXGBoostJson(
        j.data(), static_cast<int64_t>(j.size()), nullptr, -1, &n_iters, &bst.handle), 0);
    const auto preds = PredictRows(bst.handle, x0, 1, 1);
    EXPECT_TRUE(std::isinf(preds[0]) && preds[0] > 0.0);
  }
  {
    const std::string j = make_stump("-3.4028236E38");
    BoosterGuard bst;
    int n_iters = 0;
    ASSERT_EQ(FLC_BoosterCreateFromXGBoostJson(
        j.data(), static_cast<int64_t>(j.size()), nullptr, -1, &n_iters, &bst.handle), 0);
    const auto preds = PredictRows(bst.handle, x0, 1, 1);
    EXPECT_TRUE(std::isinf(preds[0]) && preds[0] < 0.0);
  }
}

TEST(ModelImporters, RejectTrailingGarbageAfterRootObject) {
  int n_iters = 0;
  BoosterHandle handle = nullptr;

  const std::string xgb_valid =
      R"({"learner":{"learner_model_param":{"num_feature":"1"},"objective":{"name":"reg:squarederror"},)"
      R"("gradient_booster":{"name":"gbtree","model":{"tree_info":[0],"trees":[{)"
      R"("default_left":[0],"left_children":[-1],"right_children":[-1],)"
      R"("split_conditions":[1.0],"split_indices":[0]}]}}}})";
  const std::string xgb_trailing_ws = xgb_valid + "  \n\t ";
  {
    BoosterGuard ok;
    EXPECT_EQ(FLC_BoosterCreateFromXGBoostJson(
        xgb_trailing_ws.data(), static_cast<int64_t>(xgb_trailing_ws.size()), nullptr, -1, &n_iters, &ok.handle), 0)
        << FLC_GetLastError();
  }
  const std::string xgb_garbage = xgb_valid + "garbage";
  EXPECT_NE(FLC_BoosterCreateFromXGBoostJson(
      xgb_garbage.data(), static_cast<int64_t>(xgb_garbage.size()), nullptr, -1, &n_iters, &handle), 0);
  EXPECT_NE(std::string(FLC_GetLastError()).find("trailing"), std::string::npos);

  const std::string cb_valid =
      R"({"features_info":{"float_features":[{"flat_feature_index":0}]},)"
      R"("model_info":{"params":{"loss_function":"RMSE"}},"oblivious_trees":[]})";
  const std::string cb_trailing_ws = cb_valid + " \r\n ";
  {
    BoosterGuard ok;
    EXPECT_EQ(FLC_BoosterCreateFromCatBoostJson(
        cb_trailing_ws.data(), static_cast<int64_t>(cb_trailing_ws.size()), nullptr, -1, &n_iters, &ok.handle), 0)
        << FLC_GetLastError();
  }
  const std::string cb_garbage = cb_valid + "garbage";
  EXPECT_NE(FLC_BoosterCreateFromCatBoostJson(
      cb_garbage.data(), static_cast<int64_t>(cb_garbage.size()), nullptr, -1, &n_iters, &handle), 0);
  EXPECT_NE(std::string(FLC_GetLastError()).find("trailing"), std::string::npos);
}

}  // namespace
