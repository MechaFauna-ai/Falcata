/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * CUDA selective growth must train the same model with and without its device levels.
 *
 * A binding leaf budget (2^max_depth > num_leaves + 1) or unlimited depth trains with selective grow-then-prune
 * growth. With device_tree and device_levels on (the default), its levels run on the device while
 * A + S <= num_leaves - 1 (dynamic R1), handing off at the first binding level (or complete). From 16 leaves
 * (selective_r3_device, on by default), the device's own selective loop takes a tree at its first binding level and
 * grows it to its leaf budget with no host hand-off. Models must match device_tree:off and device_levels:off byte
 * for byte (modulo the cuda_plan echo), and the [hybrid-diag] stderr lines verify which route ran.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/utils/json11.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <regex>
#include <sstream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "train_harness.hpp"

#ifdef USE_CUDA
#include <cuda_runtime.h>

namespace {

using json11_internal_lightgbm::Json;
using train_harness::Booster;
using train_harness::Data;
using train_harness::Dataset;
using train_harness::LogCapture;
using train_harness::ScopedSwitch;
using train_harness::StderrCapture;

constexpr const char* kOff = ",device_tree:off";
constexpr const char* kR3Off = ",selective_r3_device:off";
constexpr int kR3Leaves = 16;

bool HasCudaDevice() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

class SelectiveDevicePrefixOnCard : public testing::Test {
 protected:
  void SetUp() override {
#if CUDART_VERSION < 12040
    GTEST_SKIP() << "requires CUDA 12.4+ for selective device levels";
#endif
    if (!HasCudaDevice()) {
      GTEST_SKIP() << "no CUDA device is visible";
    }
  }
};

struct Handoff {
  int level = 0;
  std::string kind;
  int splits = 0;
  int leaves = 0;
  int frontier = 0;
  int unrolled = 0;
  int bodies = 0;

  bool operator==(const Handoff& other) const {
    return level == other.level && kind == other.kind && splits == other.splits && leaves == other.leaves &&
           frontier == other.frontier && unrolled == other.unrolled && bodies == other.bodies;
  }
};

struct DeviceR3 {
  int r1_levels = 0;
  int r3_levels = 0;
  int bodies = 0;
  int splits = 0;
};

using TreeLine = std::variant<Handoff, DeviceR3>;
using Outcome = std::variant<int, Handoff>;

int FloorLog2(int n) {
  int k = 0;
  while ((1 << (k + 1)) <= n) ++k;
  return k;
}

Data MakeData(const std::string& objective, int32_t rows = 8000, int32_t cols = 12, uint32_t seed = 7) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  Data data{rows, cols, std::vector<float>(static_cast<size_t>(rows) * cols), {}, std::vector<float>(rows)};
  for (int32_t r = 0; r < rows; ++r) {
    float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
    for (int32_t c = 0; c < cols; ++c) {
      float v = normal(rng);
      if (uniform(rng) < 0.05) v = nan;
      data.x[static_cast<size_t>(r) * cols + c] = v;
      const float clean = std::isnan(v) ? 0.0f : v;
      if (c == 0) x0 = clean;
      if (c == 1) x1 = clean;
      if (c == 2) x2 = clean;
      if (c == 3) x3 = clean;
    }
    const double z = x0 + 0.5 * x1 * x2 + 0.4 * std::sin(3.0 * x3) + 0.3 * normal(rng);
    if (objective == "multiclass") {
      data.y[r] = static_cast<float>((z >= -1.0) + (z >= 0.0) + (z >= 1.0));
    } else if (objective == "binary") {
      data.y[r] = z > 0.0 ? 1.0f : 0.0f;
    } else {
      data.y[r] = static_cast<float>(z);
    }
  }
  return data;
}

Data MakeEngageData(const std::string& objective) {
  constexpr int32_t kRows = 20000;
  constexpr int32_t kCols = 10;
  std::mt19937 rng(3);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  Data data{kRows, kCols, std::vector<float>(static_cast<size_t>(kRows) * kCols), {}, std::vector<float>(kRows)};
  for (int32_t r = 0; r < kRows; ++r) {
    float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
    for (int32_t c = 0; c < kCols; ++c) {
      const float v = normal(rng);
      data.x[static_cast<size_t>(r) * kCols + c] = v;
      if (c == 0) x0 = v;
      if (c == 1) x1 = v;
      if (c == 2) x2 = v;
      if (c == 3) x3 = v;
    }
    const double z = x0 + 0.5 * x1 * x2 + std::sin(3.0 * x3) + 0.3 * normal(rng);
    data.y[r] = objective == "binary" ? (z > 0.0 ? 1.0f : 0.0f) : static_cast<float>(z);
  }
  return data;
}

std::string Params(const std::string& objective, int leaves, int depth, const std::string& extra = "",
                   int verbose = -1) {
  std::ostringstream out;
  out << "device_type=cuda objective=" << objective << " num_leaves=" << leaves << " max_depth=" << depth;
  if (extra.find("min_data_in_leaf=") == std::string::npos) out << " min_data_in_leaf=5";
  out << " use_quantized_grad=true quant_mode=stochastic verbose=" << verbose << " seed=11";
  if (objective == "multiclass") out << " num_class=4";
  if (!extra.empty()) out << ' ' << extra;
  return out.str();
}

std::vector<TreeLine> ParseTreeLines(const std::string& diag) {
  static const std::regex kHandoff(
      R"(device_tree: selective hand-off at level (\d+) \((binding|complete)\) splits=(\d+) leaves=(\d+) )"
      R"(frontier=(\d+) unrolled=(\d+) bodies=(\d+))");
  static const std::regex kR3(
      R"(selective_r3_device: complete r1_levels=(\d+) r3_levels=(\d+) bodies=(\d+) splits=(\d+) )");
  std::vector<TreeLine> out;
  std::istringstream lines(diag);
  std::smatch m;
  for (std::string line; std::getline(lines, line);) {
    if (std::regex_search(line, m, kHandoff)) {
      out.push_back(Handoff{std::stoi(m[1]), m[2], std::stoi(m[3]), std::stoi(m[4]), std::stoi(m[5]), std::stoi(m[6]),
                            std::stoi(m[7])});
    } else if (std::regex_search(line, m, kR3)) {
      out.push_back(DeviceR3{std::stoi(m[1]), std::stoi(m[2]), std::stoi(m[3]), std::stoi(m[4])});
    }
  }
  return out;
}

std::vector<Handoff> ParseHandoffs(const std::string& diag) {
  std::vector<Handoff> out;
  for (const TreeLine& line : ParseTreeLines(diag)) {
    if (const auto* h = std::get_if<Handoff>(&line)) out.push_back(*h);
  }
  return out;
}

struct TrainResult {
  std::string model;
  std::vector<int> tree_leaves;
  std::string err;
  std::vector<TreeLine> lines;
};

TrainResult TrainDiag(const Data& data, const std::string& params, int rounds, const char* debug = "diag") {
  const ScopedSwitch sw("FALCATA_DEBUG", debug);
  StderrCapture stderr_capture;
  const Dataset ds(data, params);
  Booster booster(ds, params);
  booster.Update(rounds);
  TrainResult res;
  res.model = booster.Model();
  std::string parse_err;
  const Json dumped = Json::parse(booster.Dump(), &parse_err);
  EXPECT_TRUE(parse_err.empty()) << parse_err;
  for (const Json& tree : dumped["tree_info"].array_items()) {
    res.tree_leaves.push_back(tree["num_leaves"].int_value());
  }
  res.err = stderr_capture.Take();
  res.lines = ParseTreeLines(res.err);
  return res;
}

std::vector<Handoff> AssertSameAcrossPlans(
    const Data& data, const std::string& objective, int leaves, int depth, const std::string& extra = "",
    int rounds = 8,
    const std::vector<std::string>& plans = {"auto", std::string("auto") + kOff, "auto,device_levels:off"},
    bool engaged = true, int trained = -1, const char* debug = "diag") {
  const bool use_r3_pair = engaged && leaves >= kR3Leaves;
  std::vector<std::string> device_plans = {plans[0]};
  if (use_r3_pair) device_plans.push_back(plans[0] + kR3Off);
  std::vector<std::string> all_plans = device_plans;
  all_plans.insert(all_plans.end(), plans.begin() + 1, plans.end());

  const std::string base_params = Params(objective, leaves, depth, extra);
  std::string first_model;
  std::string first_plan;
  std::map<std::string, std::vector<TreeLine>> lines_by_plan;
  for (const std::string& plan : all_plans) {
    const TrainResult res = TrainDiag(data, base_params + " cuda_plan=" + plan, rounds, debug);
    const bool is_device = std::find(device_plans.begin(), device_plans.end(), plan) != device_plans.end();
    const size_t expected =
        (engaged && is_device) ? (trained >= 0 ? static_cast<size_t>(trained) : res.tree_leaves.size()) : 0u;
    EXPECT_EQ(res.lines.size(), expected) << "plan=" << plan << " trees=" << res.tree_leaves.size();
    if (first_model.empty()) {
      first_model = res.model;
      first_plan = plan;
    } else {
      EXPECT_EQ(res.model, first_model) << "model differs between " << first_plan << " and " << plan;
    }
    lines_by_plan[plan] = res.lines;
  }

  std::vector<Handoff> handoffs;
  const std::vector<TreeLine>& ref_lines = lines_by_plan[device_plans.back()];
  for (const TreeLine& line : ref_lines) {
    const auto* h = std::get_if<Handoff>(&line);
    EXPECT_NE(h, nullptr);
    if (h != nullptr) handoffs.push_back(*h);
  }
  if (device_plans.size() == 2) {
    std::vector<Outcome> on_device;
    for (const Handoff& h : handoffs) {
      if (h.kind == "binding") {
        on_device.emplace_back(h.level);
      } else {
        on_device.emplace_back(h);
      }
    }
    const bool concurrent_mc = (objective == "multiclass");
    std::vector<Outcome> default_outcomes;
    for (const TreeLine& line : lines_by_plan[plans[0]]) {
      if (const auto* r3 = std::get_if<DeviceR3>(&line)) {
        default_outcomes.emplace_back(r3->r1_levels);
      } else {
        const Handoff& h = std::get<Handoff>(line);
        if (concurrent_mc && h.kind == "binding") {
          default_outcomes.emplace_back(h.level);
        } else {
          default_outcomes.emplace_back(h);
        }
      }
    }
    EXPECT_EQ(default_outcomes, on_device);
    const bool any_binding =
        std::any_of(handoffs.begin(), handoffs.end(), [](const Handoff& h) { return h.kind == "binding"; });
    if (any_binding) {
      const bool any_r3 = std::any_of(lines_by_plan[plans[0]].begin(), lines_by_plan[plans[0]].end(),
                                      [](const TreeLine& line) { return std::holds_alternative<DeviceR3>(line); });
      EXPECT_TRUE(any_r3);
    }
  }
  return handoffs;
}

std::vector<std::string> GraphPlans(const std::string& graph, bool include_levels_off = true) {
  std::vector<std::string> plans = {"auto,device_level_graph:" + graph,
                                    std::string("auto") + kOff + ",device_level_graph:" + graph};
  if (include_levels_off) plans.push_back("auto,device_levels:off,device_level_graph:" + graph);
  return plans;
}

struct TempFile {
  std::string path;
  explicit TempFile(const std::string& name, const std::string& contents) {
    static std::atomic<uint64_t> counter{0};
    std::random_device rd;
    std::ostringstream fname;
    fname << testing::TempDir() << "/" << rd() << "_" << counter.fetch_add(1) << "_" << name;
    path = fname.str();
    std::ofstream out(path);
    out << contents;
    out.flush();
    EXPECT_TRUE(out.good()) << "failed to write temp fixture " << path;
  }
  ~TempFile() { std::remove(path.c_str()); }
};

TEST_F(SelectiveDevicePrefixOnCard, SameModelAcrossObjectivesAndShapes) {
  struct Shape { int leaves; int depth; const char* extra; };
  const std::vector<Shape> shapes = {
      {31, -1, ""},
      {32, -1, ""},
      {64, -1, ""},
      {63, -1, ""},
      {127, -1, ""},
      {63, 10, ""},
      {63, -1, "min_gain_to_split=2.0"},
      {63, -1, "min_data_in_leaf=150"},
      {63, -1, "bagging_fraction=0.6 bagging_freq=1"},
      {40, 7, "feature_fraction=0.7"},
  };
  for (const std::string objective : {"regression", "binary", "multiclass"}) {
    const Data data = MakeData(objective);
    for (const Shape& s : shapes) {
      SCOPED_TRACE(objective + " leaves=" + std::to_string(s.leaves) + " depth=" + std::to_string(s.depth) +
                   " extra=" + s.extra);
      AssertSameAcrossPlans(data, objective, s.leaves, s.depth, s.extra);
    }
  }
}

TEST_F(SelectiveDevicePrefixOnCard, GraphModesMatchHost) {
  const Data data = MakeData("binary");
  for (const std::string graph : {"on", "off"}) {
    SCOPED_TRACE(graph);
    AssertSameAcrossPlans(data, "binary", 63, -1, "", 12, GraphPlans(graph));
  }
}

TEST_F(SelectiveDevicePrefixOnCard, StumpHandsOffAtRoot) {
  const Data data = MakeData("regression", 2000);
  const auto lines = AssertSameAcrossPlans(data, "regression", 31, -1, "min_gain_to_split=1e9", 3,
                                           {"auto", std::string("auto") + kOff, "auto,device_levels:off"}, true, 3);
  for (const Handoff& h : lines) {
    EXPECT_EQ(h.level, 0);
    EXPECT_EQ(h.kind, "complete");
    EXPECT_EQ(h.splits, 0);
  }
}

TEST_F(SelectiveDevicePrefixOnCard, DynamicPrefixAndDeviceR3Engage) {
  struct Shape { int leaves; int depth; int static_k; };
  const std::vector<Shape> shapes = {
      {31, -1, 4}, {63, -1, 5}, {255, -1, 7}, {1024, -1, 10}, {151, 10, 7}, {40, 6, 5},
  };
  const Data data = MakeEngageData("regression");
  for (const Shape& s : shapes) {
    SCOPED_TRACE("leaves=" + std::to_string(s.leaves) + " depth=" + std::to_string(s.depth));
    const int unrolled = FloorLog2(s.leaves);
    const std::string launched = "selective device levels to the first binding level (dynamic R1): " +
                                 std::to_string(unrolled) + " unrolled";
    const bool r3 = s.leaves >= kR3Leaves;
    const std::string ref_plan = std::string("auto") + (r3 ? kR3Off : "");
    const TrainResult on = TrainDiag(data, Params("regression", s.leaves, s.depth) + " cuda_plan=" + ref_plan, 4);
    EXPECT_NE(on.err.find(launched), std::string::npos);
    ASSERT_EQ(on.lines.size(), 4u);
    ASSERT_EQ(on.tree_leaves.size(), 4u);
    std::vector<int> handoff_levels;
    for (size_t i = 0; i < on.lines.size(); ++i) {
      const auto* h = std::get_if<Handoff>(&on.lines[i]);
      ASSERT_NE(h, nullptr);
      EXPECT_GE(h->level, s.static_k);
      EXPECT_EQ(h->unrolled, unrolled);
      EXPECT_EQ(h->leaves, h->splits + 1);
      EXPECT_LE(h->leaves, std::min(1 << h->level, s.leaves));
      EXPECT_EQ(h->kind, "binding");
      EXPECT_GT(h->frontier, 0);
      EXPECT_GT(h->leaves + h->frontier, s.leaves);
      EXPECT_EQ(on.tree_leaves[i], s.leaves);
      handoff_levels.push_back(h->level);
    }
    EXPECT_EQ(on.err.find("device_levels: host fallback"), std::string::npos);
    EXPECT_EQ(on.err.find("device_tree: fallback ("), std::string::npos);

    if (r3) {
      const TrainResult def = TrainDiag(data, Params("regression", s.leaves, s.depth) + " cuda_plan=auto", 4);
      EXPECT_NE(def.err.find(launched), std::string::npos);
      ASSERT_EQ(def.lines.size(), 4u);
      for (size_t i = 0; i < def.lines.size(); ++i) {
        const auto* g = std::get_if<DeviceR3>(&def.lines[i]);
        ASSERT_NE(g, nullptr);
        EXPECT_EQ(g->r1_levels, handoff_levels[i]);
        EXPECT_EQ(g->splits + 1, on.tree_leaves[i]);
      }
      EXPECT_EQ(def.tree_leaves, on.tree_leaves);
      EXPECT_EQ(def.err.find("device_levels: host fallback"), std::string::npos);
      EXPECT_EQ(def.err.find("device_tree: fallback ("), std::string::npos);
    }

    const TrainResult off =
        TrainDiag(data, Params("regression", s.leaves, s.depth) + " cuda_plan=auto" + kOff, 4);
    EXPECT_TRUE(off.lines.empty());
    EXPECT_NE(off.err.find("device_levels: host fallback (plan_off)"), std::string::npos);
    EXPECT_EQ(off.tree_leaves, on.tree_leaves);
  }
}

TEST_F(SelectiveDevicePrefixOnCard, PartialLevelsMatchHost) {
  const Data engage = MakeEngageData("regression");
  const TrainResult on = TrainDiag(engage, Params("regression", 63, -1, "min_data_in_leaf=900") + " cuda_plan=auto", 3);
  const auto lines = ParseHandoffs(on.err);
  ASSERT_EQ(lines.size(), 3u);
  EXPECT_TRUE(std::any_of(lines.begin(), lines.end(), [](const Handoff& h) { return h.splits + 1 < (1 << h.level); }));
  const Data data = MakeData("regression");
  AssertSameAcrossPlans(data, "regression", 63, -1, "min_data_in_leaf=900");
}

TEST_F(SelectiveDevicePrefixOnCard, DeeperThanStaticLevels) {
  const Data data = MakeData("regression", 20000);
  for (const std::string graph : {"on", "off"}) {
    SCOPED_TRACE(graph);
    const auto lines = AssertSameAcrossPlans(data, "regression", 300, -1, "min_data_in_leaf=60", 6, GraphPlans(graph));
    ASSERT_FALSE(lines.empty());
    for (const Handoff& h : lines) EXPECT_EQ(h.unrolled, 8);
    EXPECT_TRUE(std::any_of(lines.begin(), lines.end(), [](const Handoff& h) { return h.level > 8; }));
    EXPECT_TRUE(std::any_of(lines.begin(), lines.end(), [](const Handoff& h) { return h.bodies > 0; }));
  }
}

TEST_F(SelectiveDevicePrefixOnCard, BodyStopsMidBody) {
  const Data data = MakeData("regression", 8000);
  const auto lines = AssertSameAcrossPlans(data, "regression", 63, -1, "min_data_in_leaf=250", 12);
  bool saw_even = false;
  bool saw_odd = false;
  int deep = 0;
  for (const Handoff& h : lines) {
    if (h.bodies > 0) {
      ++deep;
      EXPECT_EQ(h.kind, "complete");
      if ((h.level - h.unrolled) % 2 == 0) saw_even = true;
      else saw_odd = true;
    }
  }
  EXPECT_GT(deep, 0);
  EXPECT_TRUE(saw_even && saw_odd);
}

TEST_F(SelectiveDevicePrefixOnCard, PairChunksMatchHost) {
  const Data data = MakeData("regression", 20000);
  for (const std::string graph : {"on", "off"}) {
    SCOPED_TRACE(graph);
    const auto lines = AssertSameAcrossPlans(data, "regression", 300, -1, "min_data_in_leaf=60", 4, GraphPlans(graph),
                                             true, -1, "diag,vramfree=4");
    EXPECT_TRUE(std::any_of(lines.begin(), lines.end(), [](const Handoff& h) { return h.bodies > 0; }));
  }
  const Data engage = MakeEngageData("regression");
  const TrainResult res =
      TrainDiag(engage, Params("regression", 300, -1, "min_data_in_leaf=60") + " cuda_plan=auto", 1, "diag,vramfree=4");
  static const std::regex kChunks(R"(selective device levels .*?; (\d+) pair chunks)");
  std::smatch m;
  ASSERT_TRUE(std::regex_search(res.err, m, kChunks)) << res.err;
  EXPECT_GT(std::stoi(m[1]), 1);
}

TEST_F(SelectiveDevicePrefixOnCard, L1AndPathSmoothMatchHost) {
  struct Shape { int leaves; int depth; const char* extra; };
  const std::vector<Shape> shapes = {
      {63, -1, "lambda_l1=0.5"},
      {151, 10, "lambda_l1=2.0 min_data_in_leaf=40"},
      {63, -1, "path_smooth=1.0"},
      {151, 10, "path_smooth=5.0 lambda_l1=0.5"},
      {300, -1, "lambda_l1=0.5 min_data_in_leaf=60"},
  };
  for (const std::string objective : {"regression", "binary"}) {
    const Data data = MakeData(objective, 20000);
    for (const Shape& s : shapes) {
      SCOPED_TRACE(objective + " leaves=" + std::to_string(s.leaves) + " extra=" + s.extra);
      const auto lines = AssertSameAcrossPlans(data, objective, s.leaves, s.depth, s.extra, 6);
      for (const Handoff& h : lines) {
        EXPECT_TRUE(h.level >= FloorLog2(s.leaves) || h.kind == "complete");
      }
    }
  }
}

TEST_F(SelectiveDevicePrefixOnCard, RemovedPlanKeyWarnsAndIsIgnored) {
  const Data data = MakeData("regression");
  const TrainResult ref = TrainDiag(data, Params("regression", 63, -1, "", 0) + " cuda_plan=auto", 4);
  for (const std::string value : {"on", "off"}) {
    SCOPED_TRACE(value);
    LogCapture logs;
    const TrainResult res =
        TrainDiag(data, Params("regression", 63, -1, "", 0) + " cuda_plan=auto,selective_device_prefix:" + value, 4);
    EXPECT_EQ(res.lines.size(), res.tree_leaves.size());
    EXPECT_EQ(res.model, ref.model);
    EXPECT_NE(logs.text().find("cuda_plan key selective_device_prefix was removed in 1.2: ignored"), std::string::npos);
  }
}

TEST_F(SelectiveDevicePrefixOnCard, DeclinesForcedSplits) {
  const TempFile forced("selective_prefix_forced.json",
                        R"({"feature": 0, "threshold": 0.0, "left": {"feature": 1, "threshold": 0.5}})");
  const std::string extra = "forcedsplits_filename=" + forced.path;
  const Data engage = MakeEngageData("regression");
  const TrainResult on = TrainDiag(engage, Params("regression", 63, -1, extra) + " cuda_plan=auto", 2);
  EXPECT_EQ(on.err.find("selective hand-off"), std::string::npos);
  const Data data = MakeData("regression");
  AssertSameAcrossPlans(data, "regression", 63, -1, extra, 4,
                        {"auto", std::string("auto") + kOff, "auto,device_levels:off"}, false);
}

TEST_F(SelectiveDevicePrefixOnCard, ByNodeEngagesDeviceMasksAndMatchesHost) {
  for (const std::string objective : {"regression", "binary", "multiclass"}) {
    SCOPED_TRACE(objective);
    const Data data = MakeData(objective);
    AssertSameAcrossPlans(data, objective, 63, -1, "feature_fraction_bynode=0.5", 8,
                          {"auto", std::string("auto") + kOff, "auto,device_levels:off",
                           "auto,device_bynode_masks:off"},
                          true);
    AssertSameAcrossPlans(data, objective, 63, 10, "feature_fraction_bynode=0.5 feature_fraction_bylevel=0.75", 6,
                          {"auto", std::string("auto") + kOff, "auto,device_levels:off"}, true);
  }
  const Data engage = MakeEngageData("regression");
  const TrainResult on =
      TrainDiag(engage, Params("regression", 63, -1, "feature_fraction_bynode=0.5") + " cuda_plan=auto", 4);
  EXPECT_NE(on.err.find("[bynode-diag] device masks:"), std::string::npos);
  EXPECT_EQ(on.err.find("device_levels: host fallback"), std::string::npos);
  EXPECT_EQ(on.err.find("device_tree: fallback ("), std::string::npos);
  ASSERT_EQ(on.lines.size(), 4u);
  for (const TreeLine& line : on.lines) {
    EXPECT_TRUE(std::holds_alternative<DeviceR3>(line));
  }
  const TrainResult off = TrainDiag(
      engage, Params("regression", 63, -1, "feature_fraction_bynode=0.5") + " cuda_plan=auto,device_bynode_masks:off",
      2);
  EXPECT_TRUE(off.lines.empty());
  EXPECT_EQ(off.err.find("[bynode-diag] device masks:"), std::string::npos);
  EXPECT_NE(off.err.find("device_levels: host fallback (bynode_host_masks)"), std::string::npos);
}

TEST_F(SelectiveDevicePrefixOnCard, CategoricalAndCombinedByNodeEngageAndMatchHost) {
  auto make_cat_data = [](const std::string& objective, int32_t rows = 10000, uint32_t seed = 29) {
    constexpr int32_t kCats = 4;
    constexpr int32_t kNums = 10;
    constexpr int32_t kCols = kCats + kNums;
    const int cards[kCats] = {8, 33, 65, 120};
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    Data data{rows, kCols, std::vector<float>(static_cast<size_t>(rows) * kCols), {}, std::vector<float>(rows)};
    for (int32_t r = 0; r < rows; ++r) {
      double z = 0.0;
      for (int32_t c = 0; c < kCats; ++c) {
        const int v = static_cast<int>(rng() % static_cast<uint32_t>(cards[c]));
        const bool is_nan = uniform(rng) < 0.04;
        data.x[static_cast<size_t>(r) * kCols + c] = is_nan ? nan : static_cast<float>(v);
        if (!is_nan) z += 0.4 * std::sin(static_cast<double>(v + c));
      }
      for (int32_t c = 0; c < kNums; ++c) {
        const float v = normal(rng);
        data.x[static_cast<size_t>(r) * kCols + kCats + c] = v;
        if (c == 0) z += v;
        if (c == 1) z += 0.5 * v;
      }
      z += 0.3 * normal(rng);
      if (objective == "multiclass") {
        data.y[r] = static_cast<float>((z >= -0.8) + (z >= 0.0) + (z >= 0.8));
      } else if (objective == "binary") {
        data.y[r] = z > 0.0 ? 1.0f : 0.0f;
      } else {
        data.y[r] = static_cast<float>(z);
      }
    }
    return data;
  };
  for (const std::string objective : {"regression", "binary", "multiclass"}) {
    const Data data = make_cat_data(objective);
    for (const std::string& extra : {
             std::string("categorical_feature=0,1,2,3 max_cat_to_onehot=1 max_cat_threshold=32"),
             std::string("categorical_feature=0,1,2,3 max_cat_to_onehot=256"),
             std::string("categorical_feature=0,1,2,3 feature_fraction_bynode=0.5 max_cat_to_onehot=4"),
         }) {
      SCOPED_TRACE(objective + " " + extra);
      AssertSameAcrossPlans(data, objective, 63, -1, extra, 6);
    }
  }
}

TEST_F(SelectiveDevicePrefixOnCard, TrimmedLevelsMatchHost) {
  struct Shape { int leaves; int depth; const char* extra; };
  const std::vector<Shape> shapes = {
      {63, 10, "min_data_in_leaf=150"},
      {63, 10, "bagging_fraction=0.6 bagging_freq=1"},
  };
  for (const std::string objective : {"regression", "binary", "multiclass"}) {
    const Data data = MakeData(objective);
    for (const Shape& s : shapes) {
      SCOPED_TRACE(objective + " extra=" + s.extra);
      AssertSameAcrossPlans(data, objective, s.leaves, s.depth, s.extra);
    }
  }
}

TEST_F(SelectiveDevicePrefixOnCard, WideLevelOver256Splits) {
  const Data data = MakeData("regression", 100000);
  for (const std::string graph : {"on", "off"}) {
    SCOPED_TRACE(graph);
    const auto lines = AssertSameAcrossPlans(data, "regression", 1024, -1, "", 3, GraphPlans(graph));
    ASSERT_FALSE(lines.empty());
    for (const Handoff& h : lines) {
      EXPECT_GE(h.level, 10);
      EXPECT_GT(h.splits, 767);
    }
  }
}

TEST_F(SelectiveDevicePrefixOnCard, BeyondRegisterSelect) {
  const Data data = MakeData("regression", 200000);
  for (const std::string graph : {"on", "off"}) {
    SCOPED_TRACE(graph);
    const auto lines =
        AssertSameAcrossPlans(data, "regression", 4095, -1, "min_data_in_leaf=20", 2, GraphPlans(graph, false));
    ASSERT_FALSE(lines.empty());
    for (const Handoff& h : lines) EXPECT_EQ(h.unrolled, 11);
    EXPECT_TRUE(std::any_of(lines.begin(), lines.end(), [](const Handoff& h) { return h.level >= 11; }));
  }
}

}  // namespace

#else

TEST(SelectiveDevicePrefixOnCard, DeviceChecks) { GTEST_SKIP() << "built without CUDA"; }

#endif  // USE_CUDA
