/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/c_api_compat.h>
#include <Falcata/utils/json11.h>

#include <climits>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

using json11_internal_lightgbm::Json;

struct BoosterGuard {
  BoosterHandle handle = nullptr;
  explicit BoosterGuard(BoosterHandle h = nullptr) : handle(h) {}
  ~BoosterGuard() {
    if (handle != nullptr) {
      FLC_BoosterFree(handle);
    }
  }
  BoosterGuard(const BoosterGuard&) = delete;
  BoosterGuard& operator=(const BoosterGuard&) = delete;
};

BoosterHandle LoadModelFromText(const std::string& model_str) {
  int num_iter = 0;
  BoosterHandle booster = nullptr;
  EXPECT_EQ(0, FLC_BoosterLoadModelFromString(model_str.c_str(), &num_iter, &booster));
  EXPECT_NE(booster, nullptr);
  return booster;
}

std::string SaveModelLegacy(BoosterHandle booster, int start_iter, int num_iter, int importance_type) {
  int64_t out_len = 0;
  std::vector<char> buf(64);
  EXPECT_EQ(0, FLC_BoosterSaveModelToString(
                   booster, start_iter, num_iter, importance_type,
                   static_cast<int64_t>(buf.size()), &out_len, buf.data()));
  if (out_len > static_cast<int64_t>(buf.size())) {
    buf.resize(static_cast<size_t>(out_len));
    EXPECT_EQ(0, FLC_BoosterSaveModelToString(
                     booster, start_iter, num_iter, importance_type,
                     static_cast<int64_t>(buf.size()), &out_len, buf.data()));
  }
  EXPECT_GE(out_len, 1);
  return std::string(buf.data(), static_cast<size_t>(out_len - 1));
}

std::string DumpModelLegacy(BoosterHandle booster, int start_iter, int num_iter, int importance_type) {
  int64_t out_len = 0;
  std::vector<char> buf(64);
  EXPECT_EQ(0, FLC_BoosterDumpModel(
                   booster, start_iter, num_iter, importance_type,
                   static_cast<int64_t>(buf.size()), &out_len, buf.data()));
  if (out_len > static_cast<int64_t>(buf.size())) {
    buf.resize(static_cast<size_t>(out_len));
    EXPECT_EQ(0, FLC_BoosterDumpModel(
                     booster, start_iter, num_iter, importance_type,
                     static_cast<int64_t>(buf.size()), &out_len, buf.data()));
  }
  EXPECT_GE(out_len, 1);
  return std::string(buf.data(), static_cast<size_t>(out_len - 1));
}

std::string SaveModelOwned(BoosterHandle booster, int start_iter, int num_iter, int importance_type) {
  int64_t out_len = -1;
  char* out_str = reinterpret_cast<char*>(0x1);
  EXPECT_EQ(0, FLC_BoosterSaveModelToStringOwned(
                   booster, start_iter, num_iter, importance_type, &out_len, &out_str));
  EXPECT_NE(out_str, nullptr);
  EXPECT_GE(out_len, 0);
  EXPECT_EQ(out_str[out_len], '\0');
  EXPECT_EQ(std::strlen(out_str), static_cast<size_t>(out_len));
  std::string result(out_str, static_cast<size_t>(out_len));
  FLC_FreeOwnedBuffer(out_str);
  return result;
}

std::string DumpModelOwned(BoosterHandle booster, int start_iter, int num_iter, int importance_type) {
  int64_t out_len = -1;
  char* out_str = reinterpret_cast<char*>(0x1);
  EXPECT_EQ(0, FLC_BoosterDumpModelOwned(
                   booster, start_iter, num_iter, importance_type, &out_len, &out_str));
  EXPECT_NE(out_str, nullptr);
  EXPECT_GE(out_len, 0);
  EXPECT_EQ(out_str[out_len], '\0');
  EXPECT_EQ(std::strlen(out_str), static_cast<size_t>(out_len));
  std::string result(out_str, static_cast<size_t>(out_len));
  FLC_FreeOwnedBuffer(out_str);
  return result;
}

std::string DumpSingleTreeOwned(BoosterHandle booster, int tree_index) {
  int64_t out_len = -1;
  char* out_str = reinterpret_cast<char*>(0x1);
  EXPECT_EQ(0, FLC_BoosterDumpSingleTreeOwned(booster, tree_index, &out_len, &out_str));
  EXPECT_NE(out_str, nullptr);
  EXPECT_GT(out_len, 0);
  EXPECT_EQ(out_str[out_len], '\0');
  EXPECT_EQ(std::strlen(out_str), static_cast<size_t>(out_len));
  std::string result(out_str, static_cast<size_t>(out_len));
  FLC_FreeOwnedBuffer(out_str);
  return result;
}

std::string BuildMultiTreeModel(int num_trees, int num_class = 1) {
  std::string model =
      "tree\n"
      "version=v4\n"
      "num_class=" + std::to_string(num_class) + "\n"
      "num_tree_per_iteration=" + std::to_string(num_class) + "\n"
      "label_index=0\n"
      "max_feature_idx=3\n"
      "objective=" + (num_class > 1 ? "multiclass num_class:" + std::to_string(num_class) : "regression") + "\n"
      "feature_names=f0 f1 f2 f3\n"
      "monotone_constraints=1 -1 0 0\n"
      "feature_infos=[0:10] [0:10] 0:1:2 [0:10]\n"
      "\n";
  for (int t = 0; t < num_trees; ++t) {
    model += "Tree=" + std::to_string(t) + "\n";
    if (t % 3 == 1) {
      // Single-leaf constant tree.
      model +=
          "num_leaves=1\n"
          "num_cat=0\n"
          "leaf_value=" + std::to_string(0.25 * (t + 1)) + "\n"
          "leaf_count=20\n"
          "shrinkage=0.1\n\n";
    } else if (t % 3 == 2) {
      // Categorical split tree.
      model +=
          "num_leaves=2\n"
          "num_cat=1\n"
          "split_feature=2\n"
          "split_gain=" + std::to_string(5.0 + t * 0.5) + "\n"
          "threshold=0\n"
          "decision_type=5\n"
          "left_child=-1\n"
          "right_child=-2\n"
          "leaf_value=-0.25 0.75\n"
          "leaf_weight=12 8\n"
          "leaf_count=12 8\n"
          "internal_value=0.1\n"
          "internal_weight=20\n"
          "internal_count=20\n"
          "cat_boundaries=0 1\n"
          "cat_threshold=5\n"
          "shrinkage=0.1\n\n";
    } else {
      // Numeric split tree with 3 leaves.
      model +=
          "num_leaves=3\n"
          "num_cat=0\n"
          "split_feature=0 1\n"
          "split_gain=" + std::to_string(10.0 + t) + " " + std::to_string(2.5 + t * 0.25) + "\n"
          "threshold=" + std::to_string(1.5 + t * 0.1) + " 3.25\n"
          "decision_type=2 10\n"
          "left_child=-1 -2\n"
          "right_child=1 -3\n"
          "leaf_value=0.1 0.2 0.3\n"
          "leaf_weight=10 4 6\n"
          "leaf_count=10 4 6\n"
          "internal_value=0.0 0.25\n"
          "internal_weight=20 10\n"
          "internal_count=20 10\n"
          "shrinkage=0.1\n\n";
    }
  }
  model += "end of trees\n";
  return model;
}

}  // namespace

TEST(OwnedModelDumpCApi, SaveModelAndDumpModelExactParity) {
  BoosterGuard bst(LoadModelFromText(BuildMultiTreeModel(6, 1)));

  const std::vector<std::pair<int, int>> ranges = {
      {0, -1},
      {0, 0},
      {0, 3},
      {2, 2},
      {4, 10},
      {10, -1},
  };
  for (int imp_type : {C_API_FEATURE_IMPORTANCE_SPLIT, C_API_FEATURE_IMPORTANCE_GAIN}) {
    for (const auto& range : ranges) {
      const int start_iter = range.first;
      const int num_iter = range.second;
      EXPECT_EQ(SaveModelOwned(bst.handle, start_iter, num_iter, imp_type),
                SaveModelLegacy(bst.handle, start_iter, num_iter, imp_type));
      EXPECT_EQ(DumpModelOwned(bst.handle, start_iter, num_iter, imp_type),
                DumpModelLegacy(bst.handle, start_iter, num_iter, imp_type));
    }
  }
}

TEST(OwnedModelDumpCApi, LargeModelOverOneMiBExactParity) {
  // Build a model whose text and JSON representations both comfortably exceed 1 MiB.
  const int num_trees = 4500;
  BoosterGuard bst(LoadModelFromText(BuildMultiTreeModel(num_trees, 1)));

  const std::string owned_text =
      SaveModelOwned(bst.handle, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT);
  const std::string legacy_text =
      SaveModelLegacy(bst.handle, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT);
  EXPECT_GT(owned_text.size(), static_cast<size_t>(1 << 20));
  EXPECT_EQ(owned_text, legacy_text);

  const std::string owned_json =
      DumpModelOwned(bst.handle, 0, -1, C_API_FEATURE_IMPORTANCE_GAIN);
  const std::string legacy_json =
      DumpModelLegacy(bst.handle, 0, -1, C_API_FEATURE_IMPORTANCE_GAIN);
  EXPECT_GT(owned_json.size(), static_cast<size_t>(1 << 20));
  EXPECT_EQ(owned_json, legacy_json);

  // Also check single-tree dump on a middle tree of the large forest.
  const int target_tree = 2250;
  const std::string single_json = DumpSingleTreeOwned(bst.handle, target_tree);
  EXPECT_LT(single_json.size(), static_cast<size_t>(4096));

  std::string err_full;
  std::string err_single;
  const Json full_parsed = Json::parse(owned_json, &err_full);
  const Json single_parsed = Json::parse(single_json, &err_single);
  ASSERT_TRUE(err_full.empty()) << err_full;
  ASSERT_TRUE(err_single.empty()) << err_single;
  ASSERT_EQ(single_parsed["tree_info"].array_items().size(), 1u);
  EXPECT_EQ(single_parsed["tree_info"][0], full_parsed["tree_info"][target_tree]);
}

TEST(OwnedModelDumpCApi, DumpSingleTreeMatchesFullDumpAllTreesAndMulticlass) {
  // Multiclass model with 3 classes x 2 iterations = 6 trees (numeric, constant, categorical).
  BoosterGuard bst(LoadModelFromText(BuildMultiTreeModel(6, 3)));

  const std::string full_json_str =
      DumpModelOwned(bst.handle, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT);
  std::string err;
  const Json full_json = Json::parse(full_json_str, &err);
  ASSERT_TRUE(err.empty()) << err;
  ASSERT_EQ(full_json["tree_info"].array_items().size(), 6u);

  const std::vector<std::string> shared_keys = {
      "name",
      "version",
      "num_class",
      "num_tree_per_iteration",
      "label_index",
      "max_feature_idx",
      "objective",
      "average_output",
      "feature_names",
      "monotone_constraints",
  };

  for (int tree_idx = 0; tree_idx < 6; ++tree_idx) {
    const std::string single_json_str = DumpSingleTreeOwned(bst.handle, tree_idx);
    std::string single_err;
    const Json single_json = Json::parse(single_json_str, &single_err);
    ASSERT_TRUE(single_err.empty()) << single_err;

    for (const auto& key : shared_keys) {
      EXPECT_EQ(single_json[key], full_json[key]) << "Mismatch on key " << key << " for tree " << tree_idx;
    }
    ASSERT_EQ(single_json["tree_info"].array_items().size(), 1u);
    EXPECT_EQ(single_json["tree_info"][0], full_json["tree_info"][tree_idx])
        << "Mismatch on tree_info for tree " << tree_idx;
  }
}

TEST(OwnedModelDumpCApi, DumpSingleTreeBoundsValidation) {
  BoosterGuard bst(LoadModelFromText(BuildMultiTreeModel(4, 1)));

  for (int bad_index : {-1, -100, INT_MIN, 4, 5, 1000, INT_MAX}) {
    int64_t out_len = 123;
    char* out_str = reinterpret_cast<char*>(0x1);
    EXPECT_EQ(-1, FLC_BoosterDumpSingleTreeOwned(bst.handle, bad_index, &out_len, &out_str))
        << "Expected failure for bad_index=" << bad_index;
    EXPECT_EQ(out_len, 0);
    EXPECT_EQ(out_str, nullptr);
  }
}

TEST(OwnedModelDumpCApi, EmptyModelBehavior) {
  // 0-tree model loaded from text.
  BoosterGuard bst(LoadModelFromText(BuildMultiTreeModel(0, 1)));

  EXPECT_EQ(SaveModelOwned(bst.handle, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT),
            SaveModelLegacy(bst.handle, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT));
  EXPECT_EQ(DumpModelOwned(bst.handle, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT),
            DumpModelLegacy(bst.handle, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT));

  int64_t out_len = 77;
  char* out_str = reinterpret_cast<char*>(0x1);
  EXPECT_EQ(-1, FLC_BoosterDumpSingleTreeOwned(bst.handle, 0, &out_len, &out_str));
  EXPECT_EQ(out_len, 0);
  EXPECT_EQ(out_str, nullptr);
}

TEST(OwnedModelDumpCApi, NullPointerValidationAndFreeNullSafety) {
  BoosterGuard bst(LoadModelFromText(BuildMultiTreeModel(2, 1)));

  // FLC_FreeOwnedBuffer / LGBM_FreeOwnedBuffer must safely accept nullptr.
  FLC_FreeOwnedBuffer(nullptr);
  LGBM_FreeOwnedBuffer(nullptr);

  // Null handle resets outputs.
  {
    int64_t out_len = 99;
    char* out_str = reinterpret_cast<char*>(0x1);
    EXPECT_EQ(-1, FLC_BoosterSaveModelToStringOwned(nullptr, 0, -1, 0, &out_len, &out_str));
    EXPECT_EQ(out_len, 0);
    EXPECT_EQ(out_str, nullptr);

    out_len = 99;
    out_str = reinterpret_cast<char*>(0x1);
    EXPECT_EQ(-1, FLC_BoosterDumpModelOwned(nullptr, 0, -1, 0, &out_len, &out_str));
    EXPECT_EQ(out_len, 0);
    EXPECT_EQ(out_str, nullptr);

    out_len = 99;
    out_str = reinterpret_cast<char*>(0x1);
    EXPECT_EQ(-1, FLC_BoosterDumpSingleTreeOwned(nullptr, 0, &out_len, &out_str));
    EXPECT_EQ(out_len, 0);
    EXPECT_EQ(out_str, nullptr);
  }

  // Null out_len resets out_str; null out_str resets out_len.
  {
    char* out_str = reinterpret_cast<char*>(0x1);
    EXPECT_EQ(-1, FLC_BoosterSaveModelToStringOwned(bst.handle, 0, -1, 0, nullptr, &out_str));
    EXPECT_EQ(out_str, nullptr);

    int64_t out_len = 99;
    EXPECT_EQ(-1, FLC_BoosterSaveModelToStringOwned(bst.handle, 0, -1, 0, &out_len, nullptr));
    EXPECT_EQ(out_len, 0);

    EXPECT_EQ(-1, FLC_BoosterSaveModelToStringOwned(bst.handle, 0, -1, 0, nullptr, nullptr));
  }
  {
    char* out_str = reinterpret_cast<char*>(0x1);
    EXPECT_EQ(-1, FLC_BoosterDumpModelOwned(bst.handle, 0, -1, 0, nullptr, &out_str));
    EXPECT_EQ(out_str, nullptr);

    int64_t out_len = 99;
    EXPECT_EQ(-1, FLC_BoosterDumpModelOwned(bst.handle, 0, -1, 0, &out_len, nullptr));
    EXPECT_EQ(out_len, 0);

    EXPECT_EQ(-1, FLC_BoosterDumpModelOwned(bst.handle, 0, -1, 0, nullptr, nullptr));
  }
  {
    char* out_str = reinterpret_cast<char*>(0x1);
    EXPECT_EQ(-1, FLC_BoosterDumpSingleTreeOwned(bst.handle, 0, nullptr, &out_str));
    EXPECT_EQ(out_str, nullptr);

    int64_t out_len = 99;
    EXPECT_EQ(-1, FLC_BoosterDumpSingleTreeOwned(bst.handle, 0, &out_len, nullptr));
    EXPECT_EQ(out_len, 0);

    EXPECT_EQ(-1, FLC_BoosterDumpSingleTreeOwned(bst.handle, 0, nullptr, nullptr));
  }
}

TEST(OwnedModelDumpCApi, LgbmCompatWrappers) {
  BoosterGuard bst(LoadModelFromText(BuildMultiTreeModel(3, 1)));

  int64_t text_len = 0;
  char* text_buf = nullptr;
  ASSERT_EQ(0, LGBM_BoosterSaveModelToStringOwned(bst.handle, 0, -1, 0, &text_len, &text_buf));
  ASSERT_NE(text_buf, nullptr);
  EXPECT_EQ(std::string(text_buf, static_cast<size_t>(text_len)),
            SaveModelLegacy(bst.handle, 0, -1, 0));
  LGBM_FreeOwnedBuffer(text_buf);

  int64_t dump_len = 0;
  char* dump_buf = nullptr;
  ASSERT_EQ(0, LGBM_BoosterDumpModelOwned(bst.handle, 0, -1, 1, &dump_len, &dump_buf));
  ASSERT_NE(dump_buf, nullptr);
  EXPECT_EQ(std::string(dump_buf, static_cast<size_t>(dump_len)),
            DumpModelLegacy(bst.handle, 0, -1, 1));
  LGBM_FreeOwnedBuffer(dump_buf);

  int64_t single_len = 0;
  char* single_buf = nullptr;
  ASSERT_EQ(0, LGBM_BoosterDumpSingleTreeOwned(bst.handle, 1, &single_len, &single_buf));
  ASSERT_NE(single_buf, nullptr);
  EXPECT_EQ(std::string(single_buf, static_cast<size_t>(single_len)),
            DumpSingleTreeOwned(bst.handle, 1));
  LGBM_FreeOwnedBuffer(single_buf);
}
