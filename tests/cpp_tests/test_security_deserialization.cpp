/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "../../src/boosting/falb.h"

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

TEST(SecurityDeserialization, RejectsObliqueBitWithoutPayloadAfterFalbLoad) {
  const std::string model =
      "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nlabel_index=0\n"
      "max_feature_idx=0\nobjective=regression\nfeature_names=f0\nfeature_"
      "infos=[0:1]\n"
      "Tree=0\nnum_leaves=2\nnum_cat=0\nsplit_feature=0\nsplit_gain="
      "1\nthreshold=0.5\n"
      "decision_type=0\nleft_child=-1\nright_child=-2\nleaf_value=0.1 0.2\n"
      "leaf_weight=1 1\nleaf_count=1 "
      "1\ninternal_value=0.15\ninternal_weight=2\n"
      "internal_count=2\nis_linear=0\nshrinkage=1\n\nend of trees\n";
  BoosterHandle source = nullptr;
  int source_iters = 0;
  ASSERT_EQ(
      0, FLC_BoosterLoadModelFromString(model.c_str(), &source_iters, &source))
      << FLC_GetLastError();
  int64_t binary_len = 0;
  char *binary = nullptr;
  ASSERT_EQ(0, FLC_BoosterSaveModelToBinaryOwned(source, 0, -1, 0, 0, 0, 0, 0,
                                                 &binary_len, &binary))
      << FLC_GetLastError();
  FLC_BoosterFree(source);

  uint32_t num_sections = 0;
  std::memcpy(&num_sections, binary + 24, sizeof(num_sections));
  bool changed = false;
  for (uint32_t i = 0; i < num_sections; ++i) {
    Falcata::FALB::SectionEntry entry{};
    std::memcpy(&entry, binary + 32 + i * sizeof(entry), sizeof(entry));
    if (entry.id == Falcata::FALB::kSecDecisionType) {
      ASSERT_EQ(entry.codec, Falcata::FALB::kCodecRaw);
      binary[entry.offset] |=
          16;  // kObliqueMask, with no oblique sections or count
      changed = true;
      break;
    }
  }
  ASSERT_TRUE(changed);
  BoosterHandle loaded = nullptr;
  int loaded_iters = 0;
  EXPECT_NE(0, FLC_BoosterCreateFromBinary(binary, binary_len, &loaded_iters,
                                           &loaded));
  EXPECT_EQ(nullptr, loaded);
  EXPECT_NE(std::string(FLC_GetLastError()).find("oblique decision bit"),
            std::string::npos)
      << FLC_GetLastError();
  FLC_FreeOwnedBuffer(binary);
}
