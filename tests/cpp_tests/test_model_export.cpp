/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

BoosterHandle TrainSimpleModel(int n_rows, int n_feats, const std::string& params,
                               int num_rounds, std::vector<float>* out_X = nullptr) {
  std::vector<float> X(static_cast<size_t>(n_rows) * static_cast<size_t>(n_feats));
  std::vector<float> y(static_cast<size_t>(n_rows));
  uint64_t rng = 0xDEADBEEF12345678ULL;
  auto next_u = [&]() -> float {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return static_cast<float>(static_cast<double>(rng & 0xFFFFFFFFULL) / 4294967296.0 - 0.5);
  };
  for (int i = 0; i < n_rows; ++i) {
    for (int f = 0; f < n_feats; ++f) {
      X[static_cast<size_t>(i) * static_cast<size_t>(n_feats) + static_cast<size_t>(f)] = next_u();
    }
    const float x0 = X[static_cast<size_t>(i) * static_cast<size_t>(n_feats) + 0];
    const float x1 = X[static_cast<size_t>(i) * static_cast<size_t>(n_feats) + 1];
    y[static_cast<size_t>(i)] = (params.find("binary") != std::string::npos)
                                    ? ((2.0f * x0 - 1.5f * x1 > 0.0f) ? 1.0f : 0.0f)
                                    : (3.0f * x0 - 2.0f * x1 + 0.1f * next_u());
  }
  if (out_X != nullptr) {
    *out_X = X;
  }

  DatasetHandle dset = nullptr;
  std::string ds_params = "verbosity=-1 device_type=cpu";
  if (params.find("linear_tree=true") != std::string::npos) {
    ds_params += " linear_tree=true";
  }
  if (params.find("split_axis=sparse_oblique") != std::string::npos) {
    ds_params += " split_axis=sparse_oblique";
  }
  EXPECT_EQ(FLC_DatasetCreateFromMat(
                X.data(), C_API_DTYPE_FLOAT32, n_rows, n_feats, 1,
                ds_params.c_str(), nullptr, &dset),
            0);
  EXPECT_EQ(FLC_DatasetSetField(dset, "label", y.data(), n_rows, C_API_DTYPE_FLOAT32), 0);

  BoosterHandle booster = nullptr;
  EXPECT_EQ(FLC_BoosterCreate(dset, params.c_str(), &booster), 0);
  int is_finished = 0;
  for (int r = 0; r < num_rounds; ++r) {
    EXPECT_EQ(FLC_BoosterUpdateOneIter(booster, &is_finished), 0);
  }
  EXPECT_EQ(FLC_DatasetFree(dset), 0);
  return booster;
}

}  // namespace

TEST(ModelExport, TreeliteOnnxPmmlCAPI) {
  BoosterHandle booster = TrainSimpleModel(
      240, 4,
      "objective=binary device_type=cpu num_leaves=7 min_data_in_leaf=5 learning_rate=0.2 verbosity=-1 seed=7",
      5);
  ASSERT_NE(booster, nullptr);

  // 1. Treelite v4/v5 JSON (exact dump_as_json schema)
  int64_t tl_len = 0;
  char* tl_buf = nullptr;
  ASSERT_EQ(FLC_BoosterExportTreeliteJsonOwned(booster, 0, -1, 1, 0, &tl_len, &tl_buf), 0);
  ASSERT_NE(tl_buf, nullptr);
  ASSERT_GT(tl_len, 100);
  std::string tl_json(tl_buf, static_cast<size_t>(tl_len));
  FLC_FreeOwnedBuffer(tl_buf);
  EXPECT_NE(tl_json.find("\"threshold_type\":\"float64\""), std::string::npos);
  EXPECT_NE(tl_json.find("\"leaf_output_type\":\"float64\""), std::string::npos);
  EXPECT_NE(tl_json.find("\"num_feature\":4"), std::string::npos);
  EXPECT_NE(tl_json.find("\"task_type\":\"kBinaryClf\""), std::string::npos);
  EXPECT_NE(tl_json.find("\"postprocessor\":\"sigmoid\""), std::string::npos);
  EXPECT_NE(tl_json.find("\"leaf_vector_shape\":[1,1]"), std::string::npos);
  EXPECT_NE(tl_json.find("\"node_type\":\"numerical_test_node\""), std::string::npos);

  // 2. ONNX protobuf binary (explicit Sigmoid node for binary)
  int64_t onnx_len = 0;
  char* onnx_buf = nullptr;
  ASSERT_EQ(FLC_BoosterExportOnnxOwned(booster, 0, -1, "cpp_test_model", 0, &onnx_len, &onnx_buf), 0);
  ASSERT_NE(onnx_buf, nullptr);
  ASSERT_GT(onnx_len, 100);
  std::string onnx_bytes(onnx_buf, static_cast<size_t>(onnx_len));
  FLC_FreeOwnedBuffer(onnx_buf);
  EXPECT_NE(onnx_bytes.find("Falcata"), std::string::npos);
  EXPECT_NE(onnx_bytes.find("TreeEnsembleRegressor"), std::string::npos);
  EXPECT_NE(onnx_bytes.find("PostSigmoid"), std::string::npos);
  EXPECT_NE(onnx_bytes.find("ai.onnx.ml"), std::string::npos);
  EXPECT_NE(onnx_bytes.find("cpp_test_model"), std::string::npos);

  // 3. PMML 4.4 XML (explicit raw_target_0 OutputField binding)
  int64_t pmml_len = 0;
  char* pmml_buf = nullptr;
  ASSERT_EQ(FLC_BoosterExportPmmlOwned(booster, 0, -1, "cpp_test_model", 0, &pmml_len, &pmml_buf), 0);
  ASSERT_NE(pmml_buf, nullptr);
  ASSERT_GT(pmml_len, 100);
  std::string pmml_xml(pmml_buf, static_cast<size_t>(pmml_len));
  FLC_FreeOwnedBuffer(pmml_buf);
  EXPECT_NE(pmml_xml.find("<PMML version=\"4.4\""), std::string::npos);
  EXPECT_NE(pmml_xml.find("<MiningModel"), std::string::npos);
  EXPECT_NE(pmml_xml.find("feature=\"predictedValue\""), std::string::npos);
  EXPECT_NE(pmml_xml.find("<TreeModel"), std::string::npos);
  EXPECT_NE(pmml_xml.find("</PMML>"), std::string::npos);

  // 4. Null handle rejected cleanly AND clears out_len/out_buf before checking handle
  int64_t sentinel_len = 999;
  char dummy = 0;
  char* sentinel_buf = &dummy;
  EXPECT_EQ(FLC_BoosterExportOnnxOwned(nullptr, 0, -1, "m", 0, &sentinel_len, &sentinel_buf), -1);
  EXPECT_EQ(sentinel_len, 0);
  EXPECT_EQ(sentinel_buf, nullptr);

  sentinel_len = 999;
  sentinel_buf = &dummy;
  EXPECT_EQ(FLC_BoosterExportTreeliteJsonOwned(nullptr, 0, -1, 1, 0, &sentinel_len, &sentinel_buf), -1);
  EXPECT_EQ(sentinel_len, 0);
  EXPECT_EQ(sentinel_buf, nullptr);

  sentinel_len = 999;
  sentinel_buf = &dummy;
  EXPECT_EQ(FLC_BoosterExportPmmlOwned(nullptr, 0, -1, "m", 0, &sentinel_len, &sentinel_buf), -1);
  EXPECT_EQ(sentinel_len, 0);
  EXPECT_EQ(sentinel_buf, nullptr);

  EXPECT_EQ(FLC_BoosterFree(booster), 0);
}

TEST(ModelExport, LinearTreeRejectedCleanly) {
  BoosterHandle booster = TrainSimpleModel(
      200, 4,
      "objective=regression linear_tree=true device_type=cpu num_leaves=4 min_data_in_leaf=10 verbosity=-1 seed=3",
      2);
  ASSERT_NE(booster, nullptr);

  int64_t out_len = 0;
  char* out_buf = nullptr;
  EXPECT_EQ(FLC_BoosterExportTreeliteJsonOwned(booster, 0, -1, 1, 0, &out_len, &out_buf), -1);
  EXPECT_EQ(FLC_BoosterExportOnnxOwned(booster, 0, -1, "lin", 0, &out_len, &out_buf), -1);
  EXPECT_EQ(FLC_BoosterExportPmmlOwned(booster, 0, -1, "lin", 0, &out_len, &out_buf), -1);
  EXPECT_EQ(FLC_BoosterFree(booster), 0);
}

TEST(ModelExport, LightGBMTextKeepsPredictionsAndRefusesOtherModels) {
  const std::string common = " device_type=cpu num_leaves=7 min_data_in_leaf=5 verbosity=-1 seed=7";
  std::vector<float> X;
  BoosterHandle booster = TrainSimpleModel(240, 4, "objective=binary" + common, 5, &X);
  int64_t len = 0;
  char* buf = nullptr;
  char* warnings = nullptr;
  ASSERT_EQ(FLC_BoosterExportLightGBMOwned(booster, 1, 3, C_API_FEATURE_IMPORTANCE_SPLIT, &len, &buf, &warnings), 0)
      << FLC_GetLastError();
  EXPECT_STREQ(warnings, "");
  FLC_FreeOwnedBuffer(warnings);
  const std::string text(buf, static_cast<size_t>(len));
  EXPECT_EQ(buf[len], '\0');
  FLC_FreeOwnedBuffer(buf);
  EXPECT_EQ(text.compare(0, 16, "tree\nversion=v4\n"), 0);
  EXPECT_NE(text.find("\n[device_type: cpu]\n"), std::string::npos);
  EXPECT_NE(text.find("\n[num_leaves: 7]\n"), std::string::npos);
  EXPECT_EQ(text.find("\n[tree_growth: "), std::string::npos);  // not a LightGBM parameter

  BoosterHandle loaded = nullptr;
  int iterations = 0;
  ASSERT_EQ(FLC_BoosterLoadModelFromString(text.c_str(), &iterations, &loaded), 0) << FLC_GetLastError();
  EXPECT_EQ(iterations, 3);
  std::vector<double> expected(240), got(240);
  ASSERT_EQ(FLC_BoosterPredictForMat(booster, X.data(), C_API_DTYPE_FLOAT32, 240, 4, 1, C_API_PREDICT_NORMAL, 1, 3,
                                     "", &len, expected.data()), 0);
  ASSERT_EQ(FLC_BoosterPredictForMat(loaded, X.data(), C_API_DTYPE_FLOAT32, 240, 4, 1, C_API_PREDICT_NORMAL, 0, -1,
                                     "", &len, got.data()), 0);
  EXPECT_EQ(expected, got);
  EXPECT_EQ(FLC_BoosterFree(loaded), 0);
  EXPECT_EQ(FLC_BoosterFree(booster), 0);

  BoosterHandle oblique = TrainSimpleModel(240, 4, "objective=regression split_axis=sparse_oblique" + common, 3);
  len = 99;
  EXPECT_EQ(FLC_BoosterExportLightGBMOwned(oblique, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, &len, &buf, nullptr), -1);
  EXPECT_NE(std::string(FLC_GetLastError()).find("sparse oblique"), std::string::npos);
  EXPECT_EQ(len, 0);
  EXPECT_EQ(buf, nullptr);
  EXPECT_EQ(FLC_BoosterFree(oblique), 0);
}
