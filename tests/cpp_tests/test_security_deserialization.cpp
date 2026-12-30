/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

template <typename T>
void AppendPod(std::string* out, const T& val) {
  out->append(reinterpret_cast<const char*>(&val), sizeof(T));
}

struct WireAddNodeF64 {
  double threshold;
  uint32_t feat_and_dl;
  int32_t child[2];
};

std::string MakeRawAddPayload(int32_t num_features, double avg_div, const std::string& obj,
                              const std::vector<int32_t>& roots,
                              const std::vector<WireAddNodeF64>& nodes,
                              const std::vector<double>& leaves) {
  std::string out;
  const uint32_t magic = 0x44444146u;  // "FADD"
  const uint32_t version = 2u;
  const uint32_t obj_len = static_cast<uint32_t>(obj.size());
  AppendPod(&out, magic);
  AppendPod(&out, version);
  AppendPod(&out, num_features);
  AppendPod(&out, avg_div);
  AppendPod(&out, obj_len);
  out.append(obj);
  const uint64_t n_dags = roots.size();
  const uint64_t n_nodes = nodes.size();
  const uint64_t n_leaves = leaves.size();
  AppendPod(&out, n_dags);
  AppendPod(&out, n_nodes);
  AppendPod(&out, n_leaves);
  for (int32_t r : roots) AppendPod(&out, r);
  for (const auto& n : nodes) AppendPod(&out, n);
  for (double lv : leaves) AppendPod(&out, lv);
  return out;
}

}  // namespace

TEST(SecurityDeserialization, AddRejectsMultiOutputObjective982) {
  WireAddNodeF64 term{0.0, 0xFFFFFFFFu, {0, 0}};
  const std::string payload = MakeRawAddPayload(4, 1.0, "multiclass num_class:64", {0}, {term}, {0.5});
  AddModelHandle handle = nullptr;
  EXPECT_NE(0, FLC_AddDeserialize(payload.data(), static_cast<int64_t>(payload.size()), &handle));
  EXPECT_EQ(nullptr, handle);
}

TEST(SecurityDeserialization, AddRejectsSelfLoopAndMultiNodeCycle983) {
  // Self-loop: node 0 -> child[0] = 0.
  WireAddNodeF64 self_loop{0.0, 0u, {0, 1}};
  WireAddNodeF64 term{0.0, 0xFFFFFFFFu, {0, 0}};
  const std::string p_self = MakeRawAddPayload(4, 1.0, "regression", {0}, {self_loop, term}, {0.5});
  AddModelHandle handle = nullptr;
  EXPECT_NE(0, FLC_AddDeserialize(p_self.data(), static_cast<int64_t>(p_self.size()), &handle));
  EXPECT_EQ(nullptr, handle);

  // 2-node cycle: 0 -> 1 -> 0.
  WireAddNodeF64 n0{0.0, 0u, {1, 2}};
  WireAddNodeF64 n1{0.0, 0u, {0, 2}};
  const std::string p_cyc = MakeRawAddPayload(4, 1.0, "regression", {0}, {n0, n1, term}, {0.5});
  EXPECT_NE(0, FLC_AddDeserialize(p_cyc.data(), static_cast<int64_t>(p_cyc.size()), &handle));
  EXPECT_EQ(nullptr, handle);

  // Valid DAG still deserializes cleanly.
  WireAddNodeF64 valid_n0{0.0, 0u, {1, 1}};
  const std::string p_ok = MakeRawAddPayload(4, 1.0, "regression", {0}, {valid_n0, term}, {0.5});
  ASSERT_EQ(0, FLC_AddDeserialize(p_ok.data(), static_cast<int64_t>(p_ok.size()), &handle))
      << FLC_GetLastError();
  FLC_AddFree(handle);
}

TEST(SecurityDeserialization, RejectsObliqueDecisionBitWithZeroNumOblique985) {
  const std::string model =
      "tree\n"
      "version=v4\n"
      "num_class=1\n"
      "num_tree_per_iteration=1\n"
      "label_index=0\n"
      "max_feature_idx=1\n"
      "objective=regression\n"
      "feature_names=Column_0 Column_1\n"
      "feature_infos=[0:1] [0:1]\n"
      "Tree=0\n"
      "num_leaves=2\n"
      "num_cat=0\n"
      "split_feature=0\n"
      "split_gain=1\n"
      "threshold=0.5\n"
      "decision_type=18\n"
      "left_child=-1\n"
      "right_child=-2\n"
      "leaf_value=0.1 0.2\n"
      "leaf_weight=1 1\n"
      "leaf_count=1 1\n"
      "internal_value=0.15\n"
      "internal_weight=2\n"
      "internal_count=2\n"
      "is_linear=0\n"
      "shrinkage=1\n"
      "\n"
      "end of trees\n";
  BoosterHandle b = nullptr;
  int n_iter = 0;
  EXPECT_NE(0, FLC_BoosterLoadModelFromString(model.c_str(), &n_iter, &b));
  EXPECT_EQ(nullptr, b);
  EXPECT_NE(std::string(FLC_GetLastError()).find("oblique decision bit"), std::string::npos) << FLC_GetLastError();
}

namespace {

constexpr int kRows = 7;
constexpr int kOutputs = 3;

std::vector<double> EmptyForestRows() {
  return {-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0};
}

// predicts into a sentinel-filled buffer, so an unwritten slot cannot pass as 0
std::vector<double> PredictOneFeature(BoosterHandle booster, const std::vector<double>& x, int predict_type) {
  std::vector<double> out(x.size() * kOutputs, 99.0);
  int64_t len = 0;
  EXPECT_EQ(0, FLC_BoosterPredictForMat(booster, x.data(), C_API_DTYPE_FLOAT64, static_cast<int32_t>(x.size()), 1, 1,
                                        predict_type, 0, -1, "", &len, out.data()))
      << FLC_GetLastError();
  EXPECT_EQ(static_cast<int64_t>(out.size()), len);
  return out;
}

// every row of a forest without trees: raw scores 0, transformed `expected`
void ExpectEmptyForestOutputs(BoosterHandle booster, double expected) {
  const std::vector<double> rows = EmptyForestRows();
  // 7 rows take the batch path, 1 row the per-row path
  for (const int num_rows : {kRows, 1}) {
    const std::vector<double> x(rows.begin(), rows.begin() + num_rows);
    for (const double v : PredictOneFeature(booster, x, C_API_PREDICT_RAW_SCORE)) {
      EXPECT_EQ(0.0, v) << "raw, rows=" << num_rows;
    }
    for (const double v : PredictOneFeature(booster, x, C_API_PREDICT_NORMAL)) {
      EXPECT_DOUBLE_EQ(expected, v) << "normal, rows=" << num_rows;
    }
  }
}

}  // namespace

TEST(SecurityDeserialization, EmptyForestWithOneTreePerIterationFillsEveryClass) {
  const std::string model =
      "tree\n"
      "version=v4\n"
      "num_class=3\n"
      "num_tree_per_iteration=1\n"
      "label_index=0\n"
      "max_feature_idx=0\n"
      "feature_names=a\n"
      "feature_infos=none\n"
      "objective=multiclass num_class:3\n"
      "\n"
      "end of trees\n";
  BoosterHandle booster = nullptr;
  int n_iter = 0;
  ASSERT_EQ(0, FLC_BoosterLoadModelFromString(model.c_str(), &n_iter, &booster)) << FLC_GetLastError();
  EXPECT_EQ(0, n_iter);
  ExpectEmptyForestOutputs(booster, 1.0 / 3.0);
  FLC_BoosterFree(booster);
}

TEST(SecurityDeserialization, EmptyVectorLeafExportKeepsEveryTarget) {
  const std::vector<double> x = EmptyForestRows();
  // column-major, one column per target
  std::vector<float> labels;
  for (int k = 0; k < kOutputs; ++k) {
    for (const double v : x) {
      labels.push_back(static_cast<float>((k + 1) * v + k));
    }
  }
  const char* params =
      "objective=multi_regression num_class=3 tree_mode=vector_leaf num_leaves=4 "
      "min_data_in_leaf=1 min_data_in_bin=1 verbosity=-1";
  DatasetHandle data = nullptr;
  ASSERT_EQ(0, FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, kRows, 1, 1, params, nullptr, &data))
      << FLC_GetLastError();
  ASSERT_EQ(0, FLC_DatasetSetField(data, "label", labels.data(), static_cast<int>(labels.size()),
                                   C_API_DTYPE_FLOAT32))
      << FLC_GetLastError();
  BoosterHandle trained = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreate(data, params, &trained)) << FLC_GetLastError();
  for (int i = 0; i < 3; ++i) {
    int finished = 0;
    ASSERT_EQ(0, FLC_BoosterUpdateOneIter(trained, &finished)) << FLC_GetLastError();
  }
  const std::vector<double> expected = PredictOneFeature(trained, x, C_API_PREDICT_RAW_SCORE);
  EXPECT_NE(expected.front(), expected[(kRows - 1) * kOutputs]) << "the control model must split";

  // start_iteration 0 is the nonempty control, 3 is past the last tree
  for (const int start_iteration : {0, 3}) {
    int64_t len = 0;
    std::vector<char> text(1 << 16);
    ASSERT_EQ(0, FLC_BoosterSaveModelToString(trained, start_iteration, -1, 0, static_cast<int64_t>(text.size()),
                                              &len, text.data()))
        << FLC_GetLastError();
    ASSERT_LE(len, static_cast<int64_t>(text.size()));
    std::vector<char> binary(1 << 16);
    int64_t binary_len = 0;
    ASSERT_EQ(0, FLC_BoosterSaveModelToBinary(trained, start_iteration, -1, 0, 1, 0, 0, 0,
                                              static_cast<int64_t>(binary.size()), &binary_len, binary.data()))
        << FLC_GetLastError();
    ASSERT_LE(binary_len, static_cast<int64_t>(binary.size()));

    BoosterHandle from_text = nullptr;
    BoosterHandle from_binary = nullptr;
    int n_iter = -1;
    ASSERT_EQ(0, FLC_BoosterLoadModelFromString(text.data(), &n_iter, &from_text)) << FLC_GetLastError();
    EXPECT_EQ(3 - start_iteration, n_iter);
    ASSERT_EQ(0, FLC_BoosterCreateFromBinary(binary.data(), binary_len, &n_iter, &from_binary)) << FLC_GetLastError();
    EXPECT_EQ(3 - start_iteration, n_iter);
    for (BoosterHandle loaded : {from_text, from_binary}) {
      if (start_iteration == 0) {
        EXPECT_EQ(expected, PredictOneFeature(loaded, x, C_API_PREDICT_RAW_SCORE));
        EXPECT_EQ(expected, PredictOneFeature(loaded, x, C_API_PREDICT_NORMAL));
      } else {
        ExpectEmptyForestOutputs(loaded, 0.0);
      }
    }
    FLC_BoosterFree(from_text);
    FLC_BoosterFree(from_binary);
  }
  FLC_BoosterFree(trained);
  FLC_DatasetFree(data);
}

TEST(SecurityDeserialization, NonEmptyMulticlassTransformsEveryRow) {
  const std::vector<double> x = EmptyForestRows();
  const std::vector<float> labels = {0, 0, 1, 1, 2, 2, 2};
  const char* params =
      "objective=multiclass num_class=3 num_leaves=4 min_data_in_leaf=1 min_data_in_bin=1 verbosity=-1";
  DatasetHandle data = nullptr;
  ASSERT_EQ(0, FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, kRows, 1, 1, params, nullptr, &data))
      << FLC_GetLastError();
  ASSERT_EQ(0, FLC_DatasetSetField(data, "label", labels.data(), kRows, C_API_DTYPE_FLOAT32)) << FLC_GetLastError();
  BoosterHandle booster = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreate(data, params, &booster)) << FLC_GetLastError();
  for (int i = 0; i < 3; ++i) {
    int finished = 0;
    ASSERT_EQ(0, FLC_BoosterUpdateOneIter(booster, &finished)) << FLC_GetLastError();
  }
  const std::vector<double> raw = PredictOneFeature(booster, x, C_API_PREDICT_RAW_SCORE);
  const std::vector<double> prob = PredictOneFeature(booster, x, C_API_PREDICT_NORMAL);
  EXPECT_NE(raw.front(), raw[(kRows - 1) * kOutputs]) << "the control model must split";
  for (int r = 0; r < kRows; ++r) {
    double sum = 0.0;
    for (int k = 0; k < kOutputs; ++k) {
      sum += std::exp(raw[r * kOutputs + k]);
    }
    for (int k = 0; k < kOutputs; ++k) {
      EXPECT_NEAR(std::exp(raw[r * kOutputs + k]) / sum, prob[r * kOutputs + k], 1e-12) << "row " << r;
    }
  }
  FLC_BoosterFree(booster);
  FLC_DatasetFree(data);
}
